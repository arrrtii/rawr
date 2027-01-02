use super::*;
use release::Package;
use semver::Version;
use std::io::{Cursor, Write};

fn response(tag: &str) -> serde_json::Value {
    serde_json::json!({"tag_name":tag,"draft":false,"prerelease":false,"assets":[{
        "name":"rawr-windows-x86_64.zip","digest":format!("sha256:{}","aa".repeat(32)),
        "size":1000,"state":"uploaded","browser_download_url":"https://example.invalid/ignore"
    }],"body":"Improvements"})
}
fn parse(value: serde_json::Value) -> Option<Release> {
    release::parse(
        &serde_json::to_vec(&value).unwrap(),
        &Version::new(0, 9, 0),
        Some(Platform::Windows),
    )
    .unwrap()
}

#[test]
fn newer_stable_only_and_no_trust_in_remote_urls() {
    let next = parse(response("v0.10.0")).unwrap();
    assert_eq!(
        next.page(),
        "https://github.com/arrrtii/rawr/releases/tag/v0.10.0"
    );
    assert_eq!(next.package.unwrap().digest, [170; 32]);
    for v in ["0.9.0", "0.9.0+build.3", "v0.8.9", "v1.0.0-rc.3"] {
        assert!(parse(response(v)).is_none());
    }
    for key in ["draft", "prerelease"] {
        let mut r = response("v0.10.0");
        r[key] = true.into();
        assert!(parse(r).is_none());
    }
    let mut bad = response("0.12.0");
    bad["assets"][0]["digest"] = "sha256:foo".into();
    assert!(parse(bad).unwrap().package.is_none());
    assert!(
        release::parse(
            response("v0.12.1/../bad").to_string().as_bytes(),
            &Version::new(0, 1, 1),
            None
        )
        .is_err()
    );
    let mut absent = response("0.12.0");
    absent["assets"][0]["name"] = "rawr-linux-x86_64.tar.gz".into();
    assert!(parse(absent).unwrap().package.is_none());
}
#[test]
fn notification_waits_for_edits_and_respects_skip_and_opt_out() {
    let ctx = Context::default();
    for (automatic, skip, expected) in [
        (true, false, true),
        (true, true, false),
        (false, false, false),
    ] {
        let (send, result) = mpsc::channel();
        send.send(Ok(ResultKind::Checked(parse(response("v0.10.0")))))
            .unwrap();
        let mut updater = Updater {
            job: Some(Job {
                progress: Default::default(),
                result,
                automatic: true,
                checking: true,
                size: None,
            }),
            ..Default::default()
        };
        let mut prefs = rawr_platform::AppPreferences {
            check_for_updates: automatic,
            skipped_update: skip.then(|| "v0.10.0".to_owned()),
            ..Default::default()
        };
        updater.poll(&mut prefs, &ctx);
        assert!(updater.job.is_none());
        assert_eq!(updater.pending_prompt, expected);
        assert!(!due(prefs.last_update_check, now()));
        assert!(due(prefs.last_update_check, now() + 86400));
        assert!(due(now() + 100, now()));
    }
    super::super::tests::test_app("notify", |app, _| {
        app.updater.available = parse(response("v0.10.0"));
        app.updater.pending_prompt = true;
        app.export.open = true;
        app.show_updates(&ctx);
        assert!(!app.updater.open);
        app.export.open = false;
        let mut out = ctx.run_ui(Default::default(), |ui| app.show_updates(ui.ctx()));
        out.textures_delta.clear();
        assert!(app.updater.open && app.any_modal_open());
        app.close_top_modal();
        assert!(!app.updater.open);
    });
}
fn package(platform: Platform, bytes: &[u8]) -> Package {
    Package {
        platform,
        size: bytes.len() as u64,
        digest: hmac_sha256::Hash::hash(bytes),
    }
}
fn archive(name: &str) -> Vec<u8> {
    let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
    for file in ["rawr.exe", name] {
        zip.start_file(file, zip::write::SimpleFileOptions::default())
            .unwrap();
        zip.write_all(b"portable").unwrap();
    }
    zip.finish().unwrap().into_inner()
}
#[test]
fn verifies_and_installs_beside_existing_files_on_all_platforms() {
    let folder = tempfile::tempdir().unwrap();
    let original = folder.path().join("rawr.exe");
    std::fs::write(&original, b"original").unwrap();
    let win = archive("DirectML.dll");
    let mut tar = tar::Builder::new(flate2::write::GzEncoder::new(
        Vec::new(),
        Default::default(),
    ));
    for item in ["rawr", "libonnxruntime.so.1", "assets/icon.png"] {
        let mut header = tar::Header::new_gnu();
        header.set_size(8);
        header.set_mode(0o644);
        header.set_cksum();
        tar.append_data(
            &mut header,
            format!("rawr-linux-x86_64/{item}"),
            &b"portable"[..],
        )
        .unwrap();
    }
    let linux = tar.into_inner().unwrap().finish().unwrap();
    for (os, bytes) in [
        (Platform::Windows, win.as_slice()),
        (Platform::Linux, linux.as_slice()),
        (Platform::Mac, b"disk-image".as_slice()),
    ] {
        let install = install::stage(
            bytes,
            folder.path(),
            &package(os, bytes),
            &release::current(),
            &Progress::default(),
        )
        .unwrap();
        match os {
            Platform::Windows => {
                assert_eq!(
                    std::fs::read(install.location.join("DirectML.dll")).unwrap(),
                    b"portable"
                );
                assert!(install.location.join("rawr.exe").is_file());
            }
            Platform::Linux => {
                assert!(install.location.join("libonnxruntime.so.1").is_file());
                assert!(install.location.join("assets/icon.png").is_file());
                assert!(install.location.join("rawr").is_file());
            }
            Platform::Mac => assert_eq!(std::fs::read(install.location).unwrap(), bytes),
        }
    }
    assert_eq!(std::fs::read(original).unwrap(), b"original");
}
#[test]
fn bad_checksum_size_cancel_and_foreign_paths_leave_no_partial_install() {
    let folder = tempfile::tempdir().unwrap();
    let progress = Progress::default();
    let fail = |bytes: &[u8], p: &Package| {
        assert!(install::stage(bytes, folder.path(), p, &release::current(), &progress).is_err());
        assert_eq!(std::fs::read_dir(folder.path()).unwrap().count(), 0);
    };
    for name in ["../other.dll", "sub/filename.dll", "NUL.dll", "other.exe"] {
        let bytes = archive(name);
        fail(&bytes, &package(Platform::Windows, &bytes));
    }
    let bytes = archive("runtime.dll");
    let mut bad = package(Platform::Windows, &bytes);
    bad.digest[0] ^= 1;
    fail(&bytes, &bad);
    let valid = package(Platform::Windows, &bytes);
    fail(&bytes[..bytes.len() - 1], &valid);
    progress.cancelled.store(true, Ordering::Release);
    fail(&bytes, &valid);
}
#[test]
#[ignore = "reads GitHub and verifies the official portable package in a temporary directory"]
fn public_release_download() {
    let release = release::latest(&Version::new(0, 0, 0)).unwrap().unwrap();
    let folder = tempfile::tempdir().unwrap();
    let result = install::download(&release, folder.path(), &Progress::default()).unwrap();
    assert!(result.location.exists());
    assert!(result.location.starts_with(folder.path()));
}
