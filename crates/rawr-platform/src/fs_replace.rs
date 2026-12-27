//! SHA-256 content fingerprinting and recoverable owned-output replacement.
//!
//! Ensures automated overwrites of previously owned outputs (e.g. Publish Services and
//! confirmed existing Compose Save As targets) never silently destroy an unrelated file if
//! another process swaps the destination concurrently:
//! - Linux: kernel-atomic `renameat2(..., RENAME_EXCHANGE)`
//! - macOS: kernel-atomic `renamex_np(..., RENAME_SWAP)`
//! - Windows: `ReplaceFileW` with a unique sibling backup preserving the displaced occupant

use crate::fs::{
    AtomicWriteError, Durability, MoveNoClobberError, SameVolumeMoveError, TempFileGuard,
    atomic_create_new_with_status_mtime, create_exclusive_sibling, move_file_no_clobber,
    move_file_no_clobber_same_volume, next_atomic_seq, sync_parent_dir_durable,
};
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// The digest comes from the exact encoded payload, never a later lookup of a mutable path.
#[derive(Debug, Clone)]
pub struct PublishedFile {
    pub path: PathBuf,
    pub sha256: [u8; 32],
}

impl PublishedFile {
    pub fn from_bytes(path: &Path, bytes: &[u8]) -> Self {
        Self {
            path: path.to_owned(),
            sha256: hmac_sha256::Hash::hash(bytes),
        }
    }
}

/// Computes the SHA-256 digest of a regular file, rejecting symlinks and directories.
pub fn file_sha256(path: &Path) -> io::Result<[u8; 32]> {
    let never = AtomicBool::new(false);
    file_sha256_cancellable(path, &never)?.ok_or_else(|| io::Error::other("SHA-256 cancelled"))
}

/// Computes the SHA-256 digest of a regular file while honoring `cancel` between read chunks.
///
/// Returns `Ok(None)` when cancelled, `Ok(Some(digest))` on completion, or `Err` on I/O or
/// non-regular file errors (never conflating cancellation with a missing or changed file).
pub fn file_sha256_cancellable(path: &Path, cancel: &AtomicBool) -> io::Result<Option<[u8; 32]>> {
    if cancel.load(Ordering::Acquire) {
        return Ok(None);
    }
    if !fs::symlink_metadata(path)?.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Expected a regular file",
        ));
    }
    let mut file = File::open(path)?;
    let mut hasher = hmac_sha256::Hash::new();
    let mut buf = [0u8; 65_536];
    loop {
        if cancel.load(Ordering::Acquire) {
            return Ok(None);
        }
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(Some(hasher.finalize()))
}

struct HashingWriter<'a, W: Write> {
    inner: &'a mut W,
    hasher: hmac_sha256::Hash,
}

impl<'a, W: Write> HashingWriter<'a, W> {
    fn new(inner: &'a mut W) -> Self {
        Self {
            inner,
            hasher: hmac_sha256::Hash::new(),
        }
    }

    fn finalize(self) -> [u8; 32] {
        self.hasher.finalize()
    }
}

impl<W: Write> Write for HashingWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

pub(crate) fn unique_unused_sibling(target: &Path, suffix: &str) -> io::Result<PathBuf> {
    let pid = std::process::id();
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    for _ in 0..64 {
        let seq = next_atomic_seq();
        let mut os = target.as_os_str().to_os_string();
        os.push(format!(".{ts}.{pid}.{seq}.{suffix}"));
        let candidate = PathBuf::from(os);
        match fs::symlink_metadata(&candidate) {
            Ok(_) => continue,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(candidate),
            Err(err) => return Err(err),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        format!(
            "exhausted unique sibling recovery paths for {}",
            target.display()
        ),
    ))
}

#[cfg(target_os = "windows")]
#[allow(unsafe_code)]
fn replace_file_win32(replaced: &Path, replacement: &Path, backup: &Path) -> io::Result<()> {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;

    const REPLACEFILE_IGNORE_MERGE_ERRORS: u32 = 0x0000_0002;
    const REPLACEFILE_IGNORE_ACL_ERRORS: u32 = 0x0000_0004;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn ReplaceFileW(
            lp_replaced_file_name: *const u16,
            lp_replacement_file_name: *const u16,
            lp_backup_file_name: *const u16,
            dw_replace_flags: u32,
            lp_exclude: *mut c_void,
            lp_reserved: *mut c_void,
        ) -> i32;
    }

    let replaced_w: Vec<u16> = replaced.as_os_str().encode_wide().chain(Some(0)).collect();
    let replacement_w: Vec<u16> = replacement
        .as_os_str()
        .encode_wide()
        .chain(Some(0))
        .collect();
    let backup_w: Vec<u16> = backup.as_os_str().encode_wide().chain(Some(0)).collect();

    // SAFETY: All three UTF-16 buffers are valid, NUL-terminated, and live across the call.
    let ok = unsafe {
        ReplaceFileW(
            replaced_w.as_ptr(),
            replacement_w.as_ptr(),
            backup_w.as_ptr(),
            REPLACEFILE_IGNORE_MERGE_ERRORS | REPLACEFILE_IGNORE_ACL_ERRORS,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    if ok != 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
fn exchange_files_unix(a: &Path, b: &Path) -> io::Result<()> {
    use std::ffi::{CString, c_char, c_int, c_uint};
    use std::os::unix::ffi::OsStrExt;

    const AT_FDCWD: c_int = -100;
    const RENAME_EXCHANGE: c_uint = 2;

    unsafe extern "C" {
        fn renameat2(
            olddirfd: c_int,
            oldpath: *const c_char,
            newdirfd: c_int,
            newpath: *const c_char,
            flags: c_uint,
        ) -> c_int;
    }

    let a_c = CString::new(a.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL byte"))?;
    let b_c = CString::new(b.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL byte"))?;

    // SAFETY: Both C strings are valid, NUL-terminated, and live across the syscall.
    let rc = unsafe {
        renameat2(
            AT_FDCWD,
            a_c.as_ptr(),
            AT_FDCWD,
            b_c.as_ptr(),
            RENAME_EXCHANGE,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
fn exchange_files_unix(a: &Path, b: &Path) -> io::Result<()> {
    use std::ffi::{CString, c_char, c_int, c_uint};
    use std::os::unix::ffi::OsStrExt;

    const RENAME_SWAP: c_uint = 0x0000_0002;

    unsafe extern "C" {
        fn renamex_np(from: *const c_char, to: *const c_char, flags: c_uint) -> c_int;
    }

    let a_c = CString::new(a.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL byte"))?;
    let b_c = CString::new(b.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL byte"))?;

    // SAFETY: Both C strings are valid, NUL-terminated, and live across the syscall.
    let rc = unsafe { renamex_np(a_c.as_ptr(), b_c.as_ptr(), RENAME_SWAP) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
fn exchange_files_unix(_a: &Path, b: &Path) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        format!(
            "filesystem does not support atomic exchange replacement for {}",
            b.display()
        ),
    ))
}

fn preserve_displaced_path(target: &Path, current_displaced: &Path) -> PathBuf {
    if let Ok(named) = unique_unused_sibling(target, "displaced.bak")
        && move_file_no_clobber(current_displaced, &named).is_ok()
    {
        let _ = sync_parent_dir_durable(&named);
        return named;
    }
    let _ = sync_parent_dir_durable(current_displaced);
    current_displaced.to_path_buf()
}

/// Atomically replaces an existing regular file at `path` ONLY when its SHA-256 digest
/// matches `expected`, preserving any concurrently swapped unrelated occupant instead of
/// silently destroying it.
pub fn replace_matching_file(path: &Path, bytes: &[u8], expected: [u8; 32]) -> io::Result<()> {
    replace_matching_file_with(path, expected, |w| w.write_all(bytes))
}

/// Streaming variant of [`replace_matching_file`] for large outputs (e.g. multi-layer PSD).
pub fn replace_matching_file_with<F>(path: &Path, expected: [u8; 32], write_fn: F) -> io::Result<()>
where
    F: FnOnce(&mut dyn Write) -> io::Result<()>,
{
    replace_matching_file_with_hooks(path, expected, write_fn, || {}, || {})
        .map_err(AtomicWriteError::into_io_error)
}

pub(crate) fn replace_matching_file_with_hooks<F>(
    path: &Path,
    expected: [u8; 32],
    write_fn: F,
    before_swap: impl FnOnce(),
    after_swap: impl FnOnce(),
) -> Result<(), AtomicWriteError>
where
    F: FnOnce(&mut dyn Write) -> io::Result<()>,
{
    // 1. Pre-check regular file + expected digest before allocating temp storage.
    let pre_digest = file_sha256(path).map_err(AtomicWriteError::BeforeReplace)?;
    if pre_digest != expected {
        return Err(AtomicWriteError::BeforeReplace(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("Target file changed before replacement: {}", path.display()),
        )));
    }

    // 2. Stage and durably sync the complete replacement payload while computing its digest.
    let (tmp_path, file) =
        create_exclusive_sibling(path, "tmp").map_err(AtomicWriteError::BeforeReplace)?;
    let mut tmp_guard = TempFileGuard::new(tmp_path.clone());

    let mut writer = BufWriter::new(file);
    let mut hashing = HashingWriter::new(&mut writer);
    write_fn(&mut hashing).map_err(AtomicWriteError::BeforeReplace)?;
    let new_sha256 = hashing.finalize();
    writer.flush().map_err(AtomicWriteError::BeforeReplace)?;
    let file = writer
        .into_inner()
        .map_err(|e| AtomicWriteError::BeforeReplace(e.into_error()))?;
    file.sync_all().map_err(AtomicWriteError::BeforeReplace)?;
    drop(file);

    // 3. Revalidate target immediately prior to atomic swap.
    let check_digest = file_sha256(path).map_err(AtomicWriteError::BeforeReplace)?;
    if check_digest != expected {
        return Err(AtomicWriteError::BeforeReplace(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("Target file changed during staging: {}", path.display()),
        )));
    }

    before_swap();

    #[cfg(target_os = "windows")]
    {
        replace_matching_windows(
            path,
            &tmp_path,
            &mut tmp_guard,
            expected,
            new_sha256,
            after_swap,
        )
    }

    #[cfg(unix)]
    {
        replace_matching_unix(
            path,
            &tmp_path,
            &mut tmp_guard,
            expected,
            new_sha256,
            after_swap,
        )
    }

    #[cfg(not(any(target_os = "windows", unix)))]
    {
        let _ = (new_sha256, after_swap, &mut tmp_guard);
        Err(AtomicWriteError::BeforeReplace(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "recoverable owned-output replacement is unsupported on this platform for {}",
                path.display()
            ),
        )))
    }
}

#[cfg(target_os = "windows")]
fn replace_matching_windows(
    path: &Path,
    tmp_path: &Path,
    tmp_guard: &mut TempFileGuard,
    expected: [u8; 32],
    new_sha256: [u8; 32],
    after_swap: impl FnOnce(),
) -> Result<(), AtomicWriteError> {
    // Win32 ERROR_UNABLE_TO_MOVE_REPLACEMENT_2 (1177): original file moved to backup.
    const ERROR_UNABLE_TO_MOVE_REPLACEMENT_2: i32 = 1177;

    let backup_path =
        unique_unused_sibling(path, "replace.bak").map_err(AtomicWriteError::BeforeReplace)?;
    if let Err(err) = replace_file_win32(path, tmp_path, &backup_path) {
        if err.raw_os_error() == Some(ERROR_UNABLE_TO_MOVE_REPLACEMENT_2)
            && fs::symlink_metadata(&backup_path).is_ok()
            && let Err(rb_err) = move_file_no_clobber(&backup_path, path)
        {
            let preserved = preserve_displaced_path(path, &backup_path);
            return Err(AtomicWriteError::BeforeReplace(io::Error::other(format!(
                "ReplaceFileW failed ({err}) and restore failed ({rb_err}); original preserved at {}",
                preserved.display()
            ))));
        }
        return Err(AtomicWriteError::BeforeReplace(err));
    }

    // Replacement succeeded: `tmp_path` is now at `path` and the displaced file is at `backup_path`.
    // Disarm temp cleanup immediately; never auto-delete `backup_path` until verified.
    tmp_guard.disarm();
    after_swap();

    if file_sha256(&backup_path).ok() == Some(expected) {
        if let Err(rm_err) = fs::remove_file(&backup_path) {
            tracing::warn!(
                path = %backup_path.display(),
                "Replaced owned output, but could not remove verified backup: {rm_err}"
            );
        }
        return Ok(());
    }

    // Displaced occupant did NOT match `expected` (external swap raced with ReplaceFileW!).
    // Preserve `backup_path` and only attempt restore if `path` still holds OUR `new_sha256`.
    if file_sha256(path).ok() == Some(new_sha256)
        && let Ok(undo_bak) = unique_unused_sibling(path, "undo.bak")
        && replace_file_win32(path, &backup_path, &undo_bak).is_ok()
    {
        if file_sha256(&undo_bak).ok() == Some(new_sha256) {
            let _ = fs::remove_file(&undo_bak);
            return Err(AtomicWriteError::BeforeReplace(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!(
                    "Concurrent modification detected at {}; original occupant restored intact",
                    path.display()
                ),
            )));
        }
        let third_party = preserve_displaced_path(path, &undo_bak);
        return Err(AtomicWriteError::BeforeReplace(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!(
                "Concurrent modification detected at {}; restored prior occupant and preserved competing file at {}",
                path.display(),
                third_party.display()
            ),
        )));
    }

    let preserved = preserve_displaced_path(path, &backup_path);
    Err(AtomicWriteError::BeforeReplace(io::Error::new(
        io::ErrorKind::AlreadyExists,
        format!(
            "Concurrent modification detected at {}; displaced occupant preserved at {}",
            path.display(),
            preserved.display()
        ),
    )))
}

#[cfg(unix)]
fn replace_matching_unix(
    path: &Path,
    tmp_path: &Path,
    tmp_guard: &mut TempFileGuard,
    expected: [u8; 32],
    new_sha256: [u8; 32],
    after_swap: impl FnOnce(),
) -> Result<(), AtomicWriteError> {
    exchange_files_unix(tmp_path, path).map_err(AtomicWriteError::BeforeReplace)?;

    // CRITICAL: Disarm RAII temp cleanup IMMEDIATELY after atomic exchange — `tmp_path` now
    // holds the displaced occupant and MUST NOT be deleted unless verified to equal `expected`.
    tmp_guard.disarm();
    after_swap();

    let displaced_is_regular = fs::symlink_metadata(tmp_path)
        .map(|m| m.file_type().is_file())
        .unwrap_or(false);
    if displaced_is_regular && file_sha256(tmp_path).ok() == Some(expected) {
        if let Err(rm_err) = fs::remove_file(tmp_path) {
            tracing::warn!(
                path = %tmp_path.display(),
                "Replaced owned output, but could not remove verified displaced temp: {rm_err}"
            );
        }
        sync_parent_dir_durable(path).map_err(AtomicWriteError::AfterReplaceDurability)?;
        return Ok(());
    }

    // Displaced occupant was NOT our expected regular file (external swap, symlink, or dir!).
    // Attempt safe reverse exchange ONLY when `path` still contains our `new_sha256`.
    if file_sha256(path).ok() == Some(new_sha256) && exchange_files_unix(tmp_path, path).is_ok() {
        let swapped_is_regular = fs::symlink_metadata(tmp_path)
            .map(|m| m.file_type().is_file())
            .unwrap_or(false);
        if swapped_is_regular && file_sha256(tmp_path).ok() == Some(new_sha256) {
            let _ = fs::remove_file(tmp_path);
            let _ = sync_parent_dir_durable(path);
            return Err(AtomicWriteError::BeforeReplace(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!(
                    "Concurrent modification detected at {}; original occupant restored intact",
                    path.display()
                ),
            )));
        }
        let third_party = preserve_displaced_path(path, tmp_path);
        return Err(AtomicWriteError::BeforeReplace(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!(
                "Concurrent modification detected at {}; restored prior occupant and preserved competing entry at {}",
                path.display(),
                third_party.display()
            ),
        )));
    }

    let preserved = preserve_displaced_path(path, tmp_path);
    Err(AtomicWriteError::BeforeReplace(io::Error::new(
        io::ErrorKind::AlreadyExists,
        format!(
            "Concurrent modification detected at {}; displaced occupant preserved at {}",
            path.display(),
            preserved.display()
        ),
    )))
}

fn restore_claimed_source(claimed_src: &Path, src: &Path) -> Result<(), io::Error> {
    match move_file_no_clobber_same_volume(claimed_src, src) {
        Ok(()) | Err(SameVolumeMoveError::Fatal(MoveNoClobberError::AfterMoveDurability(_))) => {
            Ok(())
        }
        Err(restore_err) => {
            let reason = match restore_err {
                SameVolumeMoveError::CrossDevice(e) => e.to_string(),
                SameVolumeMoveError::Fatal(e) => e.to_string(),
            };
            let preserved = match unique_unused_sibling(src, "displaced.bak") {
                Ok(named)
                    if matches!(
                        move_file_no_clobber_same_volume(claimed_src, &named),
                        Ok(())
                            | Err(SameVolumeMoveError::Fatal(
                                MoveNoClobberError::AfterMoveDurability(_)
                            ))
                    ) =>
                {
                    named
                }
                _ => claimed_src.to_path_buf(),
            };
            Err(io::Error::other(format!(
                "could not restore '{}' ({reason}); preserved original source at '{}'",
                src.display(),
                preserved.display()
            )))
        }
    }
}

fn cleanup_cross_volume_failure(
    claimed_src: &Path,
    src: &Path,
    dst_with_digest: Option<(&Path, [u8; 32])>,
    primary_err: io::Error,
) -> MoveNoClobberError {
    let mut notes = Vec::new();
    if let Some((dst, expected_sha256)) = dst_with_digest {
        match file_sha256(dst) {
            Ok(actual) if actual == expected_sha256 => {
                if let Err(err) = fs::remove_file(dst)
                    && err.kind() != io::ErrorKind::NotFound
                {
                    notes.push(format!(
                        "failed to remove destination '{}': {err}",
                        dst.display()
                    ));
                }
            }
            Ok(_) => notes.push(format!(
                "destination '{}' was replaced concurrently and preserved",
                dst.display()
            )),
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => notes.push(format!(
                "could not verify destination '{}' before cleanup: {err}",
                dst.display()
            )),
        }
    }
    if let Err(err) = restore_claimed_source(claimed_src, src) {
        notes.push(err.to_string());
    }
    if notes.is_empty() {
        MoveNoClobberError::BeforeMove(primary_err)
    } else {
        MoveNoClobberError::AfterCopyOrphanedDest {
            source: primary_err,
            cleanup: io::Error::other(notes.join("; ")),
        }
    }
}

/// Cross-volume no-clobber move that exclusively claims `src` on its source volume before
/// copying, verifies SHA-256 before cleaning `dst` on failure, and never overwrites a
/// competing writer's newer file at `src` or `dst`.
pub(crate) fn move_file_no_clobber_cross_volume_with_hooks<F1, F2>(
    src: &Path,
    dst: &Path,
    after_claim_before_copy: F1,
    remove_claimed: F2,
) -> Result<(), MoveNoClobberError>
where
    F1: FnOnce(),
    F2: FnOnce(&Path) -> io::Result<()>,
{
    match fs::symlink_metadata(dst) {
        Ok(_) => {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("destination already exists: {}", dst.display()),
            )
            .into());
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(err.into()),
    }
    let src_meta = fs::symlink_metadata(src)?;
    if !src_meta.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("source is not a regular file: {}", src.display()),
        )
        .into());
    }

    let claimed_src = unique_unused_sibling(src, "movetmp")?;
    match move_file_no_clobber_same_volume(src, &claimed_src) {
        Ok(()) => {}
        Err(SameVolumeMoveError::Fatal(MoveNoClobberError::AfterMoveDurability(sync_err))) => {
            return Err(cleanup_cross_volume_failure(
                &claimed_src,
                src,
                None,
                sync_err,
            ));
        }
        Err(SameVolumeMoveError::Fatal(err)) => return Err(err),
        Err(SameVolumeMoveError::CrossDevice(err)) => return Err(err.into()),
    }

    after_claim_before_copy();

    let src_mtime = match fs::metadata(&claimed_src).and_then(|m| m.modified()) {
        Ok(m) => m,
        Err(err) => {
            return Err(cleanup_cross_volume_failure(&claimed_src, src, None, err));
        }
    };
    let mut copied_sha256 = [0u8; 32];
    if let Err(err) =
        atomic_create_new_with_status_mtime(dst, Durability::Durable, Some(src_mtime), |writer| {
            let mut src_file = File::open(&claimed_src)?;
            let mut hasher = hmac_sha256::Hash::new();
            let mut buf = [0u8; 65_536];
            loop {
                let n = src_file.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
                writer.write_all(&buf[..n])?;
            }
            copied_sha256 = hasher.finalize();
            Ok(())
        })
    {
        return Err(match err {
            AtomicWriteError::BeforeReplace(e) => {
                cleanup_cross_volume_failure(&claimed_src, src, None, e)
            }
            AtomicWriteError::AfterReplaceDurability(e) => {
                cleanup_cross_volume_failure(&claimed_src, src, Some((dst, copied_sha256)), e)
            }
        });
    }

    if let Err(rm_err) = remove_claimed(&claimed_src) {
        return Err(cleanup_cross_volume_failure(
            &claimed_src,
            src,
            Some((dst, copied_sha256)),
            rm_err,
        ));
    }
    sync_parent_dir_durable(&claimed_src).map_err(MoveNoClobberError::AfterMoveDurability)?;
    Ok(())
}
