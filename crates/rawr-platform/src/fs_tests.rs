use super::*;
use crate::fs_replace::{
    file_sha256, file_sha256_cancellable, replace_matching_file, replace_matching_file_with_hooks,
};
use std::sync::atomic::AtomicBool;
use std::time::Duration;

fn test_dir(label: &str) -> PathBuf {
    let seq = next_atomic_seq();
    let dir = std::env::temp_dir().join(format!(
        "rawr_platform_fs_{label}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn atomic_write_creates_overwrites_and_leaves_no_temp_files() {
    let dir = test_dir("roundtrip");
    let target = dir.join("doc.json");

    atomic_write_bytes(&target, b"version-1", Durability::Durable).unwrap();
    assert_eq!(fs::read(&target).unwrap(), b"version-1");

    atomic_write_bytes(&target, b"version-2-updated", Durability::Durable).unwrap();
    assert_eq!(fs::read(&target).unwrap(), b"version-2-updated");

    let leftover: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(leftover, vec!["doc.json".to_owned()]);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn failed_write_preserves_existing_file_and_cleans_temp() {
    let dir = test_dir("fail_preserve");
    let target = dir.join("important.json");
    atomic_write_bytes(&target, b"original-good-bytes", Durability::Durable).unwrap();

    let err = atomic_write_with(&target, Durability::Durable, |w| {
        w.write_all(b"partial-corrupt")?;
        Err(io::Error::other("simulated disk full"))
    })
    .expect_err("write error must propagate");
    assert_eq!(err.kind(), io::ErrorKind::Other);
    assert_eq!(fs::read(&target).unwrap(), b"original-good-bytes");

    let leftover: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(leftover, vec!["important.json".to_owned()]);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn atomic_create_new_and_move_no_clobber_refuse_existing_targets() {
    let dir = test_dir("no_clobber");
    let existing = dir.join("existing.bin");
    atomic_create_new_bytes(&existing, b"original-data", Durability::Durable).unwrap();
    assert_eq!(fs::read(&existing).unwrap(), b"original-data");

    let err = atomic_create_new_bytes(&existing, b"clobber-attempt", Durability::Durable)
        .expect_err("atomic_create_new_bytes must refuse existing file");
    assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(fs::read(&existing).unwrap(), b"original-data");

    let src = dir.join("src.bin");
    fs::write(&src, b"source-payload").unwrap();
    let mv_err = move_file_no_clobber(&src, &existing)
        .expect_err("move_file_no_clobber must refuse existing destination");
    assert_eq!(mv_err.kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(fs::read(&src).unwrap(), b"source-payload");
    assert_eq!(fs::read(&existing).unwrap(), b"original-data");

    let fresh = dir.join("moved.bin");
    move_file_no_clobber(&src, &fresh).unwrap();
    assert!(!src.exists());
    assert_eq!(fs::read(&fresh).unwrap(), b"source-payload");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn backup_corrupt_file_preserves_exact_original_bytes_including_invalid_utf8() {
    let dir = test_dir("corrupt_backup");
    let target = dir.join("broken.rawr.json");
    let raw_invalid_utf8 = b"\xFF\xFE\x00{ corrupt: [1, 2, ";
    fs::write(&target, raw_invalid_utf8).unwrap();

    let backup = backup_corrupt_file(&target)
        .unwrap()
        .expect("backup path should be returned");
    assert!(backup.is_file());
    assert_eq!(fs::read(&backup).unwrap(), raw_invalid_utf8);
    assert_eq!(fs::read(&target).unwrap(), raw_invalid_utf8);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn atomic_write_refuses_to_replace_existing_directory() {
    let dir = test_dir("reject_dir");
    let existing_dir = dir.join("blocked.rawr.json");
    fs::create_dir_all(&existing_dir).unwrap();
    fs::write(existing_dir.join("sentinel.txt"), b"keep").unwrap();

    let err = atomic_write_bytes(&existing_dir, b"hello", Durability::Durable)
        .expect_err("replacing an existing directory must fail");
    assert_eq!(err.kind(), io::ErrorKind::IsADirectory);
    assert!(existing_dir.is_dir());
    assert_eq!(
        fs::read(existing_dir.join("sentinel.txt")).unwrap(),
        b"keep"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn replace_matching_file_restores_and_preserves_competing_writers() {
    let dir = test_dir("replace_race");
    let target = dir.join("published.jpg");
    fs::write(&target, b"owned-v1").unwrap();
    let owned_v1_hash = file_sha256(&target).unwrap();

    // Happy path: matching owned digest replaces cleanly with zero leftover files.
    replace_matching_file(&target, b"owned-v2", owned_v1_hash).unwrap();
    assert_eq!(fs::read(&target).unwrap(), b"owned-v2");
    let owned_v2_hash = file_sha256(&target).unwrap();
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);

    // Race 1: competing writer replaces `target` right BEFORE swap -> must restore competing file!
    let t_clone = target.clone();
    let err = replace_matching_file_with_hooks(
        &target,
        owned_v2_hash,
        |w| w.write_all(b"owned-v3"),
        move || {
            fs::write(&t_clone, b"unrelated-user-photo-A").unwrap();
        },
        || {},
    )
    .expect_err("competing swap before exchange must fail");
    assert_eq!(err.into_io_error().kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(
        fs::read(&target).unwrap(),
        b"unrelated-user-photo-A",
        "unrelated competing file must be restored intact"
    );

    // Race 2: competing writer BEFORE swap AND a third party AFTER swap -> NEITHER file is lost!
    fs::write(&target, b"owned-v4").unwrap();
    let owned_v4_hash = file_sha256(&target).unwrap();
    let t_before = target.clone();
    let t_after = target.clone();
    let err = replace_matching_file_with_hooks(
        &target,
        owned_v4_hash,
        |w| w.write_all(b"owned-v5"),
        move || {
            fs::write(&t_before, b"unrelated-before-swap").unwrap();
        },
        move || {
            fs::write(&t_after, b"unrelated-after-swap").unwrap();
        },
    )
    .expect_err("double competing swap must fail");
    assert_eq!(err.into_io_error().kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(
        fs::read(&target).unwrap(),
        b"unrelated-after-swap",
        "third-party post-swap file must stay untouched at target"
    );
    let all_bytes: Vec<Vec<u8>> = fs::read_dir(&dir)
        .unwrap()
        .filter_map(Result::ok)
        .filter_map(|e| fs::read(e.path()).ok())
        .collect();
    assert!(
        all_bytes.iter().any(|b| b == b"unrelated-before-swap"),
        "displaced pre-swap file must be preserved on disk"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn atomic_write_preserving_mtime_and_cancellable_sha256() {
    let dir = test_dir("mtime_cancel");
    let target = dir.join("sidecar.rawr.json");
    let old_mtime = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    atomic_write_bytes_preserving_mtime(&target, b"{}", Durability::Durable, old_mtime).unwrap();
    let actual_mtime = fs::metadata(&target).unwrap().modified().unwrap();
    let diff = actual_mtime
        .duration_since(old_mtime)
        .or_else(|e| Ok::<Duration, ()>(e.duration()))
        .unwrap();
    assert!(
        diff <= Duration::from_secs(2),
        "preserved mtime drifted by {diff:?}"
    );

    let cancel = AtomicBool::new(true);
    assert_eq!(file_sha256_cancellable(&target, &cancel).unwrap(), None);
    cancel.store(false, Ordering::Release);
    assert_eq!(
        file_sha256_cancellable(&target, &cancel).unwrap(),
        Some(file_sha256(&target).unwrap())
    );

    let _ = fs::remove_dir_all(&dir);
}
