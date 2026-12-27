//! Crash-safe atomic file persistence and corrupt-file preservation helpers.
//!
//! All sibling temp files are created exclusively (`create_new(true)`), cleaned up via
//! RAII on failure, and atomically swapped into place using native OS replacement
//! (`MoveFileExW` on Windows, `rename(2)` + parent-directory `fsync` on Unix) without ever
//! deleting, truncating, or moving the existing target aside before replacement succeeds.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(test)]
#[path = "fs_tests.rs"]
mod tests;

static ATOMIC_FS_SEQ: AtomicU64 = AtomicU64::new(0);

pub(crate) fn next_atomic_seq() -> u64 {
    ATOMIC_FS_SEQ.fetch_add(1, Ordering::Relaxed)
}

/// Durability policy for atomic file writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Durability {
    /// User-authored documents (`.rawr.json`, `.xmp`, `.rawrcomp`, preferences, templates):
    /// flushes and calls `sync_all()` on the staged file and ensures durable directory replacement.
    Durable,
    /// Disposable cache artifacts (thumbnails, map tiles, cached previews):
    /// flushes user-space buffers without forcing a disk `fsync` barrier.
    Cache,
}

/// Stage-aware error returned by [`atomic_write_with_status`] and
/// [`replace_file_atomically_with_status`] so callers can distinguish failures that occurred
/// before replacing the target from post-replacement parent-directory durability errors.
#[derive(Debug)]
pub enum AtomicWriteError {
    /// Target file was NOT replaced; any staged temp file was cleaned up.
    BeforeReplace(io::Error),
    /// Target file WAS atomically replaced on disk, but post-replacement durability
    /// confirmation (e.g. Unix parent-directory `fsync`) returned an error.
    AfterReplaceDurability(io::Error),
}

impl AtomicWriteError {
    /// Returns `true` when the target path on disk has already been replaced with the new file.
    pub fn replaced_target(&self) -> bool {
        matches!(self, Self::AfterReplaceDurability(_))
    }

    pub fn into_io_error(self) -> io::Error {
        match self {
            Self::BeforeReplace(err) | Self::AfterReplaceDurability(err) => err,
        }
    }
}

impl std::fmt::Display for AtomicWriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BeforeReplace(err) => write!(f, "{err}"),
            Self::AfterReplaceDurability(err) => {
                write!(f, "target replaced, but directory sync failed: {err}")
            }
        }
    }
}

impl std::error::Error for AtomicWriteError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::BeforeReplace(err) | Self::AfterReplaceDurability(err) => Some(err),
        }
    }
}

impl From<AtomicWriteError> for io::Error {
    fn from(value: AtomicWriteError) -> Self {
        value.into_io_error()
    }
}

pub(crate) struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    pub(crate) fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    pub(crate) fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

pub(crate) fn create_exclusive_sibling(target: &Path, suffix: &str) -> io::Result<(PathBuf, File)> {
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = ATOMIC_FS_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut os = target.as_os_str().to_os_string();
        os.push(format!(".{pid}.{seq}.{suffix}"));
        let candidate = PathBuf::from(os);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((candidate, file)),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        format!(
            "exhausted unique sibling temp path attempts for {}",
            target.display()
        ),
    ))
}

#[cfg(unix)]
fn sync_parent_dir(target: &Path) -> io::Result<()> {
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let dir = File::open(parent)?;
    match dir.sync_all() {
        Ok(()) => Ok(()),
        Err(err)
            if matches!(
                err.kind(),
                io::ErrorKind::InvalidInput | io::ErrorKind::Unsupported
            ) =>
        {
            Ok(())
        }
        Err(err) => Err(err),
    }
}

/// Flushes the parent directory entry for `target` on Unix filesystems so a prior rename
/// or link is durable before dependent metadata (such as a pointer file) is updated.
/// No-op on Windows where `MoveFileExW(..., MOVEFILE_WRITE_THROUGH)` handles durability.
pub fn sync_parent_dir_durable(target: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        sync_parent_dir(target)
    }
    #[cfg(not(unix))]
    {
        let _ = target;
        Ok(())
    }
}

#[cfg(target_os = "windows")]
#[allow(unsafe_code)]
fn move_file_win32(src: &Path, dst: &Path, flags: u32) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn MoveFileExW(
            lp_existing_file_name: *const u16,
            lp_new_file_name: *const u16,
            dw_flags: u32,
        ) -> i32;
    }

    const ERROR_ACCESS_DENIED: i32 = 5;
    const ERROR_SHARING_VIOLATION: i32 = 32;
    const BACKOFF_MS: [u64; 8] = [2, 4, 8, 12, 16, 20, 25, 30];

    let src_w: Vec<u16> = src.as_os_str().encode_wide().chain(Some(0)).collect();
    let dst_w: Vec<u16> = dst.as_os_str().encode_wide().chain(Some(0)).collect();

    for delay_ms in BACKOFF_MS
        .into_iter()
        .map(Some)
        .chain(std::iter::once(None))
    {
        // SAFETY: `src_w` and `dst_w` are valid NUL-terminated UTF-16 buffers that remain
        // alive for the full duration of the synchronous Win32 `MoveFileExW` call.
        let ok = unsafe { MoveFileExW(src_w.as_ptr(), dst_w.as_ptr(), flags) };
        if ok != 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        let transient = match err.raw_os_error() {
            Some(ERROR_SHARING_VIOLATION) => true,
            Some(ERROR_ACCESS_DENIED) => !fs::symlink_metadata(dst)
                .map(|m| m.is_dir())
                .unwrap_or(false),
            _ => false,
        };
        let Some(ms) = delay_ms.filter(|_| transient) else {
            return Err(err);
        };
        std::thread::sleep(std::time::Duration::from_millis(ms));
    }
    Err(io::Error::other("MoveFileExW retry loop terminated"))
}

#[cfg(target_os = "windows")]
fn move_file_replace_atomic(staged_tmp: &Path, target: &Path, durable: bool) -> io::Result<()> {
    const MOVEFILE_REPLACE_EXISTING: u32 = 0x0000_0001;
    const MOVEFILE_WRITE_THROUGH: u32 = 0x0000_0008;
    let flags = MOVEFILE_REPLACE_EXISTING | if durable { MOVEFILE_WRITE_THROUGH } else { 0 };
    move_file_win32(staged_tmp, target, flags)
}

#[cfg(target_os = "windows")]
fn move_file_no_clobber_win32(src: &Path, dst: &Path, durable: bool) -> io::Result<()> {
    const MOVEFILE_WRITE_THROUGH: u32 = 0x0000_0008;
    // Deliberately omit `MOVEFILE_REPLACE_EXISTING` so Windows fails with
    // `ERROR_ALREADY_EXISTS` atomically on NTFS, FAT32, exFAT, and SMB.
    let flags = if durable { MOVEFILE_WRITE_THROUGH } else { 0 };
    move_file_win32(src, dst, flags)
}

#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
fn move_file_no_clobber_unix_fallback(src: &Path, dst: &Path) -> io::Result<()> {
    use std::ffi::{CString, c_char, c_int, c_uint};
    use std::os::unix::ffi::OsStrExt;

    const AT_FDCWD: c_int = -100;
    const RENAME_NOREPLACE: c_uint = 1;

    unsafe extern "C" {
        fn renameat2(
            olddirfd: c_int,
            oldpath: *const c_char,
            newdirfd: c_int,
            newpath: *const c_char,
            flags: c_uint,
        ) -> c_int;
    }

    let src_c = CString::new(src.as_os_str().as_bytes()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "source path contains an interior NUL byte",
        )
    })?;
    let dst_c = CString::new(dst.as_os_str().as_bytes()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "destination path contains an interior NUL byte",
        )
    })?;

    // SAFETY: `src_c` and `dst_c` are valid NUL-terminated C strings alive across the syscall.
    let rc = unsafe {
        renameat2(
            AT_FDCWD,
            src_c.as_ptr(),
            AT_FDCWD,
            dst_c.as_ptr(),
            RENAME_NOREPLACE,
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
fn move_file_no_clobber_unix_fallback(src: &Path, dst: &Path) -> io::Result<()> {
    use std::ffi::{CString, c_char, c_int, c_uint};
    use std::os::unix::ffi::OsStrExt;

    const RENAME_EXCL: c_uint = 0x0000_0004;

    unsafe extern "C" {
        fn renamex_np(from: *const c_char, to: *const c_char, flags: c_uint) -> c_int;
    }

    let src_c = CString::new(src.as_os_str().as_bytes()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "source path contains an interior NUL byte",
        )
    })?;
    let dst_c = CString::new(dst.as_os_str().as_bytes()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "destination path contains an interior NUL byte",
        )
    })?;

    // SAFETY: `src_c` and `dst_c` are valid NUL-terminated C strings alive across the syscall.
    let rc = unsafe { renamex_np(src_c.as_ptr(), dst_c.as_ptr(), RENAME_EXCL) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
fn move_file_no_clobber_unix_fallback(_src: &Path, dst: &Path) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        format!(
            "filesystem does not support atomic no-clobber promotion for {}",
            dst.display()
        ),
    ))
}

fn is_cross_device_error(err: &io::Error) -> bool {
    if err.kind() == io::ErrorKind::CrossesDevices {
        return true;
    }
    #[cfg(target_os = "windows")]
    {
        // ERROR_NOT_SAME_DEVICE (17)
        if err.raw_os_error() == Some(17) {
            return true;
        }
    }
    #[cfg(unix)]
    {
        // EXDEV (18 on Linux and macOS)
        if err.raw_os_error() == Some(18) {
            return true;
        }
    }
    false
}

/// Atomically writes `bytes` to `target` using an exclusive sibling temporary file.
///
/// Creates parent directories if missing. Never deletes or truncates an existing
/// `target` before the replacement file is fully written and atomically replaced.
pub fn atomic_write_bytes(target: &Path, bytes: &[u8], durability: Durability) -> io::Result<()> {
    atomic_write_bytes_with_status(target, bytes, durability)
        .map_err(AtomicWriteError::into_io_error)
}

/// Like [`atomic_write_bytes`], preserving whether target replacement already occurred.
pub fn atomic_write_bytes_with_status(
    target: &Path,
    bytes: &[u8],
    durability: Durability,
) -> Result<(), AtomicWriteError> {
    atomic_write_with_status(target, durability, |writer| writer.write_all(bytes))
}

/// Like [`atomic_write_bytes_with_status`], preserving a specific modification timestamp on
/// the staged file after flushing and before final durability sync and promotion.
pub fn atomic_write_bytes_preserving_mtime(
    target: &Path,
    bytes: &[u8],
    durability: Durability,
    mtime: SystemTime,
) -> Result<(), AtomicWriteError> {
    atomic_write_checked(
        target,
        durability,
        Some(mtime),
        |writer| writer.write_all(bytes),
        || Ok(()),
    )
}

/// Atomically streams content into `target` through `write_fn`.
pub fn atomic_write_with<F>(target: &Path, durability: Durability, write_fn: F) -> io::Result<()>
where
    F: FnOnce(&mut BufWriter<File>) -> io::Result<()>,
{
    atomic_write_with_status(target, durability, write_fn).map_err(AtomicWriteError::into_io_error)
}

/// Like [`atomic_write_with`], distinguishing pre-replacement errors from post-replacement
/// durability confirmation errors.
pub fn atomic_write_with_status<F>(
    target: &Path,
    durability: Durability,
    write_fn: F,
) -> Result<(), AtomicWriteError>
where
    F: FnOnce(&mut BufWriter<File>) -> io::Result<()>,
{
    atomic_write_checked(target, durability, None, write_fn, || Ok(()))
}

fn atomic_write_checked(
    target: &Path,
    durability: Durability,
    preserve_mtime: Option<SystemTime>,
    write_fn: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>,
    check: impl FnOnce() -> io::Result<()>,
) -> Result<(), AtomicWriteError> {
    if let Some(parent) = target.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(AtomicWriteError::BeforeReplace)?;
    }

    let (tmp_path, file) =
        create_exclusive_sibling(target, "tmp").map_err(AtomicWriteError::BeforeReplace)?;
    let mut guard = TempFileGuard::new(tmp_path.clone());

    let mut writer = BufWriter::new(file);
    write_fn(&mut writer).map_err(AtomicWriteError::BeforeReplace)?;
    writer.flush().map_err(AtomicWriteError::BeforeReplace)?;
    let file = writer
        .into_inner()
        .map_err(|e| AtomicWriteError::BeforeReplace(e.into_error()))?;
    if let Some(mtime) = preserve_mtime {
        file.set_modified(mtime)
            .map_err(AtomicWriteError::BeforeReplace)?;
    }
    if durability == Durability::Durable {
        file.sync_all().map_err(AtomicWriteError::BeforeReplace)?;
    }
    drop(file);

    check().map_err(AtomicWriteError::BeforeReplace)?;
    match replace_file_atomically_with_status(&tmp_path, target, durability) {
        Ok(()) => {
            guard.disarm();
            Ok(())
        }
        Err(err) => {
            if err.replaced_target() {
                guard.disarm();
            }
            Err(err)
        }
    }
}

/// Atomically creates a brand-new file at `target` without ever clobbering an existing file
/// or directory and without ever exposing a partially written file at `target`.
///
/// Writes to an exclusive sibling temp file first, then promotes using kernel-atomic
/// no-clobber primitives: `MoveFileExW` (without `MOVEFILE_REPLACE_EXISTING`) on Windows,
/// or `hard_link` with `renameat2(RENAME_NOREPLACE)` / `renamex_np(RENAME_EXCL)` fallback on
/// Unix. Returns `io::ErrorKind::AlreadyExists` if any entry exists at `target` at promotion
/// time, or `io::ErrorKind::Unsupported` if the underlying filesystem lacks atomic no-clobber
/// support.
pub fn atomic_create_new_bytes(
    target: &Path,
    bytes: &[u8],
    durability: Durability,
) -> io::Result<()> {
    atomic_create_new_with(target, durability, |writer| writer.write_all(bytes))
}

/// Streaming variant of [`atomic_create_new_bytes`].
pub fn atomic_create_new_with<F>(
    target: &Path,
    durability: Durability,
    write_fn: F,
) -> io::Result<()>
where
    F: FnOnce(&mut BufWriter<File>) -> io::Result<()>,
{
    atomic_create_new_with_status_mtime(target, durability, None, write_fn)
        .map_err(AtomicWriteError::into_io_error)
}

/// Stage-aware streaming variant of [`atomic_create_new_with`] that optionally preserves
/// `preserve_mtime` and distinguishes pre-creation failures from post-creation Unix
/// parent-directory durability errors.
pub fn atomic_create_new_with_status_mtime<F>(
    target: &Path,
    durability: Durability,
    preserve_mtime: Option<SystemTime>,
    write_fn: F,
) -> Result<(), AtomicWriteError>
where
    F: FnOnce(&mut BufWriter<File>) -> io::Result<()>,
{
    if let Some(parent) = target.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(AtomicWriteError::BeforeReplace)?;
    }
    match fs::symlink_metadata(target) {
        Ok(_) => {
            return Err(AtomicWriteError::BeforeReplace(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("destination already exists: {}", target.display()),
            )));
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(AtomicWriteError::BeforeReplace(err)),
    }

    let (tmp_path, file) =
        create_exclusive_sibling(target, "newtmp").map_err(AtomicWriteError::BeforeReplace)?;
    let mut tmp_guard = TempFileGuard::new(tmp_path.clone());

    let mut writer = BufWriter::new(file);
    write_fn(&mut writer).map_err(AtomicWriteError::BeforeReplace)?;
    writer.flush().map_err(AtomicWriteError::BeforeReplace)?;
    let file = writer
        .into_inner()
        .map_err(|e| AtomicWriteError::BeforeReplace(e.into_error()))?;
    if let Some(mtime) = preserve_mtime {
        file.set_modified(mtime)
            .map_err(AtomicWriteError::BeforeReplace)?;
    }
    if durability == Durability::Durable {
        file.sync_all().map_err(AtomicWriteError::BeforeReplace)?;
    }
    drop(file);

    #[cfg(target_os = "windows")]
    {
        move_file_no_clobber_win32(&tmp_path, target, durability == Durability::Durable)
            .map_err(AtomicWriteError::BeforeReplace)?;
        tmp_guard.disarm();
        Ok(())
    }

    #[cfg(unix)]
    {
        match move_file_no_clobber_unix_fallback(&tmp_path, target) {
            Ok(()) => {
                tmp_guard.disarm();
                if durability == Durability::Durable {
                    sync_parent_dir(target).map_err(AtomicWriteError::AfterReplaceDurability)?;
                }
                Ok(())
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                Err(AtomicWriteError::BeforeReplace(err))
            }
            Err(rename_err) if is_no_clobber_rename_unsupported(&rename_err) => {
                match fs::hard_link(&tmp_path, target) {
                    Ok(()) => {
                        let _ = fs::remove_file(&tmp_path);
                        tmp_guard.disarm();
                        if durability == Durability::Durable {
                            sync_parent_dir(target)
                                .map_err(AtomicWriteError::AfterReplaceDurability)?;
                        }
                        Ok(())
                    }
                    Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                        Err(AtomicWriteError::BeforeReplace(err))
                    }
                    Err(link_err) => Err(AtomicWriteError::BeforeReplace(io::Error::new(
                        io::ErrorKind::Unsupported,
                        format!(
                            "atomic no-clobber creation failed for {} (rename: {rename_err}; hard_link: {link_err})",
                            target.display()
                        ),
                    ))),
                }
            }
            Err(rename_err) => Err(AtomicWriteError::BeforeReplace(rename_err)),
        }
    }

    #[cfg(not(any(target_os = "windows", unix)))]
    {
        fs::hard_link(&tmp_path, target).map_err(AtomicWriteError::BeforeReplace)?;
        let _ = fs::remove_file(&tmp_path);
        tmp_guard.disarm();
        Ok(())
    }
}

/// Three-state error for [`move_file_no_clobber`] so callers always distinguish clean
/// pre-move failures, completed moves whose directory sync failed, and surviving orphan
/// destination copies whose cleanup failed while the source remained intact.
#[derive(Debug, thiserror::Error)]
pub enum MoveNoClobberError {
    #[error("{0}")]
    BeforeMove(#[from] io::Error),
    #[error("file moved, but directory sync failed: {0}")]
    AfterMoveDurability(#[source] io::Error),
    #[error(
        "move failed after creating destination ({source}); source remains intact, but removing orphaned destination failed: {cleanup}"
    )]
    AfterCopyOrphanedDest {
        #[source]
        source: io::Error,
        cleanup: io::Error,
    },
}

impl MoveNoClobberError {
    pub fn kind(&self) -> io::ErrorKind {
        match self {
            Self::BeforeMove(e) | Self::AfterMoveDurability(e) => e.kind(),
            Self::AfterCopyOrphanedDest { source, .. } => source.kind(),
        }
    }
}

#[cfg(unix)]
fn is_no_clobber_rename_unsupported(err: &io::Error) -> bool {
    matches!(
        err.kind(),
        io::ErrorKind::Unsupported | io::ErrorKind::InvalidInput
    )
}

#[cfg(unix)]
fn cleanup_hardlink_dest_if_same_inode(
    dst: &Path,
    expected_dev: u64,
    expected_ino: u64,
    source: io::Error,
) -> MoveNoClobberError {
    use std::os::unix::fs::MetadataExt;

    match fs::symlink_metadata(dst) {
        Ok(meta) if meta.dev() == expected_dev && meta.ino() == expected_ino => {
            match fs::remove_file(dst) {
                Ok(()) => MoveNoClobberError::BeforeMove(source),
                Err(cleanup) => MoveNoClobberError::AfterCopyOrphanedDest { source, cleanup },
            }
        }
        Ok(_) => MoveNoClobberError::AfterCopyOrphanedDest {
            source,
            cleanup: io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!(
                    "destination '{}' was replaced concurrently and preserved",
                    dst.display()
                ),
            ),
        },
        Err(err) if err.kind() == io::ErrorKind::NotFound => MoveNoClobberError::BeforeMove(source),
        Err(cleanup) => MoveNoClobberError::AfterCopyOrphanedDest { source, cleanup },
    }
}

pub(crate) enum SameVolumeMoveError {
    CrossDevice(io::Error),
    Fatal(MoveNoClobberError),
}

pub(crate) fn move_file_no_clobber_same_volume(
    src: &Path,
    dst: &Path,
) -> Result<(), SameVolumeMoveError> {
    #[cfg(target_os = "windows")]
    {
        match move_file_no_clobber_win32(src, dst, true) {
            Ok(()) => Ok(()),
            Err(err) if is_cross_device_error(&err) => Err(SameVolumeMoveError::CrossDevice(err)),
            Err(err) => Err(SameVolumeMoveError::Fatal(err.into())),
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;

        // Prefer single-syscall kernel-atomic no-clobber rename (`renameat2(RENAME_NOREPLACE)`
        // on Linux, `renamex_np(RENAME_EXCL)` on macOS) so there is zero link/unlink race window
        // where a competing writer replacing `src` could be deleted.
        match move_file_no_clobber_unix_fallback(src, dst) {
            Ok(()) => {
                sync_parent_dir(dst).map_err(|e| {
                    SameVolumeMoveError::Fatal(MoveNoClobberError::AfterMoveDurability(e))
                })?;
                sync_parent_dir(src).map_err(|e| {
                    SameVolumeMoveError::Fatal(MoveNoClobberError::AfterMoveDurability(e))
                })?;
                return Ok(());
            }
            Err(err) if is_cross_device_error(&err) => {
                return Err(SameVolumeMoveError::CrossDevice(err));
            }
            Err(err) if !is_no_clobber_rename_unsupported(&err) => {
                return Err(SameVolumeMoveError::Fatal(err.into()));
            }
            Err(_) => {}
        }

        // Legacy/FUSE fallback lacking RENAME_NOREPLACE / RENAME_EXCL: verify `(dev, ino)`
        // before unlinking `src` or cleaning `dst` so competing writers are never deleted.
        let src_meta =
            fs::symlink_metadata(src).map_err(|e| SameVolumeMoveError::Fatal(e.into()))?;
        let (src_dev, src_ino) = (src_meta.dev(), src_meta.ino());
        match fs::hard_link(src, dst) {
            Ok(()) => {
                if let Err(sync_err) = sync_parent_dir(dst) {
                    return Err(SameVolumeMoveError::Fatal(
                        cleanup_hardlink_dest_if_same_inode(dst, src_dev, src_ino, sync_err),
                    ));
                }
                match fs::symlink_metadata(src) {
                    Ok(cur) if cur.dev() == src_dev && cur.ino() == src_ino => {}
                    Ok(_) => {
                        let busy = io::Error::other(format!(
                            "source '{}' was replaced concurrently during move",
                            src.display()
                        ));
                        return Err(SameVolumeMoveError::Fatal(
                            cleanup_hardlink_dest_if_same_inode(dst, src_dev, src_ino, busy),
                        ));
                    }
                    Err(err) => {
                        return Err(SameVolumeMoveError::Fatal(
                            cleanup_hardlink_dest_if_same_inode(dst, src_dev, src_ino, err),
                        ));
                    }
                }
                if let Err(rm_err) = fs::remove_file(src) {
                    return Err(SameVolumeMoveError::Fatal(
                        cleanup_hardlink_dest_if_same_inode(dst, src_dev, src_ino, rm_err),
                    ));
                }
                sync_parent_dir(src).map_err(|e| {
                    SameVolumeMoveError::Fatal(MoveNoClobberError::AfterMoveDurability(e))
                })?;
                Ok(())
            }
            Err(err) if is_cross_device_error(&err) => Err(SameVolumeMoveError::CrossDevice(err)),
            Err(err) => Err(SameVolumeMoveError::Fatal(err.into())),
        }
    }
    #[cfg(not(any(target_os = "windows", unix)))]
    {
        match fs::hard_link(src, dst) {
            Ok(()) => {
                if let Err(rm_err) = fs::remove_file(src) {
                    return Err(SameVolumeMoveError::Fatal(match fs::remove_file(dst) {
                        Ok(()) => MoveNoClobberError::BeforeMove(rm_err),
                        Err(cleanup) => MoveNoClobberError::AfterCopyOrphanedDest {
                            source: rm_err,
                            cleanup,
                        },
                    }));
                }
                Ok(())
            }
            Err(err) if is_cross_device_error(&err) => Err(SameVolumeMoveError::CrossDevice(err)),
            Err(err) => Err(SameVolumeMoveError::Fatal(err.into())),
        }
    }
}

/// Moves regular file `src` to `dst` strictly without replacing any existing file or
/// directory at `dst` and without exposing a partial file at `dst`, across both same-volume
/// and cross-volume filesystems, preserving the source modification timestamp on cross-volume
/// copy fallback and isolating `src` from competing writers during cross-volume copies.
pub fn move_file_no_clobber(src: &Path, dst: &Path) -> Result<(), MoveNoClobberError> {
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

    match move_file_no_clobber_same_volume(src, dst) {
        Ok(()) => Ok(()),
        Err(SameVolumeMoveError::Fatal(err)) => Err(err),
        Err(SameVolumeMoveError::CrossDevice(_)) => {
            crate::fs_replace::move_file_no_clobber_cross_volume_with_hooks(
                src,
                dst,
                || {},
                |p| fs::remove_file(p),
            )
        }
    }
}

/// Atomically replaces `target` with `staged_tmp` (which must live in the same directory)
/// using durable semantics.
///
/// Refuses directory targets upfront and fails closed on rename errors without moving
/// `target` aside or leaving `target` absent.
pub fn replace_file_atomically(staged_tmp: &Path, target: &Path) -> io::Result<()> {
    replace_file_atomically_with_durability(staged_tmp, target, Durability::Durable)
}

/// Atomically replaces `target` with `staged_tmp` (which must live in the same directory)
/// using the specified [`Durability`] policy.
pub fn replace_file_atomically_with_durability(
    staged_tmp: &Path,
    target: &Path,
    durability: Durability,
) -> io::Result<()> {
    replace_file_atomically_with_status(staged_tmp, target, durability)
        .map_err(AtomicWriteError::into_io_error)
}

/// Like [`replace_file_atomically_with_durability`], explicitly distinguishing pre-replacement
/// failures from post-replacement directory sync failures.
pub fn replace_file_atomically_with_status(
    staged_tmp: &Path,
    target: &Path,
    durability: Durability,
) -> Result<(), AtomicWriteError> {
    if let Ok(meta) = fs::symlink_metadata(target)
        && meta.file_type().is_dir()
    {
        return Err(AtomicWriteError::BeforeReplace(io::Error::new(
            io::ErrorKind::IsADirectory,
            format!("refusing to replace directory {}", target.display()),
        )));
    }

    #[cfg(target_os = "windows")]
    {
        move_file_replace_atomic(staged_tmp, target, durability == Durability::Durable)
            .map_err(AtomicWriteError::BeforeReplace)?;
    }

    #[cfg(unix)]
    {
        fs::rename(staged_tmp, target).map_err(AtomicWriteError::BeforeReplace)?;
        if durability == Durability::Durable {
            sync_parent_dir(target).map_err(AtomicWriteError::AfterReplaceDurability)?;
        }
    }

    #[cfg(not(any(target_os = "windows", unix)))]
    {
        let _ = durability;
        fs::rename(staged_tmp, target).map_err(AtomicWriteError::BeforeReplace)?;
    }

    Ok(())
}

/// Preserves an exact raw-byte copy of an unreadable/malformed regular file next to
/// `original` as `<original>.corrupt.<unix_secs>.<pid>.<seq>.bak` so original user bytes
/// (including invalid UTF-8) survive recovery.
///
/// Returns `Ok(None)` only when `original` does not exist. Fails closed on I/O errors,
/// directories, or symlinks so callers never overwrite damaged user data without a verified
/// durable backup.
pub fn backup_corrupt_file(original: &Path) -> io::Result<Option<PathBuf>> {
    let meta = match fs::symlink_metadata(original) {
        Ok(m) => m,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err),
    };
    if !meta.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "refusing to back up non-regular path {}",
                original.display()
            ),
        ));
    }
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let (backup_path, mut dst) = create_exclusive_sibling(original, &format!("corrupt.{ts}.bak"))?;
    let mut guard = TempFileGuard::new(backup_path.clone());
    let mut src = File::open(original)?;
    io::copy(&mut src, &mut dst)?;
    dst.sync_all()?;
    drop(dst);
    #[cfg(unix)]
    sync_parent_dir(&backup_path)?;
    guard.disarm();
    Ok(Some(backup_path))
}
