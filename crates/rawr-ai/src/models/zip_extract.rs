//! Hardened pure-Rust ZIP extractor for opt-in `stable-diffusion.cpp` runtime archives.
//!
//! Enforces archive-size bounds before reading into memory, strict per-component Windows/POSIX
//! path validation, normalized destination uniqueness, duplicate local-header detection,
//! per-entry and total decompression caps, staging verification, and whole-directory atomic
//! activation so interrupted or invalid archives never partially replace a live installation.

use super::AiError;
use super::download::TEMP_FILE_SEQ;
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::Ordering;
use std::time::{SystemTime, UNIX_EPOCH};

static RUNTIME_ACTIVATION_LOCK: Mutex<()> = Mutex::new(());

/// Serializes runtime version activation, pruning, and deletion across both threads
/// (via an in-process mutex) and processes (via an OS exclusive lock file adjacent to
/// `active_pointer_file`, outside `versions_root` so removing `versions_root` on Windows
/// never fails with a sharing violation).
pub(super) fn with_runtime_activation_lock<T>(
    active_pointer_file: &Path,
    f: impl FnOnce() -> Result<T, AiError>,
) -> Result<T, AiError> {
    let _in_proc = RUNTIME_ACTIVATION_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(parent) = active_pointer_file.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let lock_path = active_pointer_file.with_extension("lock");
    let lock_file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)?;
    lock_file.lock()?;
    let result = f();
    let _ = lock_file.unlock();
    result
}

const MAX_RUNTIME_ZIP_ARCHIVE_BYTES: u64 = 256 * 1024 * 1024;
const MAX_RUNTIME_ZIP_ENTRIES: usize = 2048;
const MAX_RUNTIME_ZIP_ENTRY_BYTES: u64 = 256 * 1024 * 1024;
const MAX_RUNTIME_ZIP_TOTAL_BYTES: u64 = 512 * 1024 * 1024;

fn is_windows_reserved_device_name(seg: &str) -> bool {
    let base = seg.split('.').next().unwrap_or(seg);
    matches!(
        base.to_ascii_uppercase().as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

fn validate_zip_component(entry_name: &str, seg: &str) -> Result<(), AiError> {
    if seg == ".." {
        return Err(AiError::InvalidModel(format!(
            "ZIP entry '{entry_name}' contains path traversal ('..')"
        )));
    }
    if seg.ends_with('.') || seg.ends_with(' ') {
        return Err(AiError::InvalidModel(format!(
            "ZIP entry '{entry_name}' has invalid trailing dot/space in component '{seg}'"
        )));
    }
    if seg
        .bytes()
        .any(|b| b < 0x20 || matches!(b, b':' | b'*' | b'?' | b'"' | b'<' | b'>' | b'|'))
    {
        return Err(AiError::InvalidModel(format!(
            "ZIP entry '{entry_name}' contains forbidden filesystem characters in '{seg}'"
        )));
    }
    if is_windows_reserved_device_name(seg) {
        return Err(AiError::InvalidModel(format!(
            "ZIP entry '{entry_name}' uses reserved Windows device name '{seg}'"
        )));
    }
    let mut comps = Path::new(seg).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err(AiError::InvalidModel(format!(
            "ZIP entry '{entry_name}' contains non-normal path component '{seg}'"
        ))),
    }
}

fn validate_zip_relative_path(entry_name: &str) -> Result<Option<(PathBuf, String)>, AiError> {
    if entry_name.contains('\0') {
        return Err(AiError::InvalidModel(format!(
            "ZIP entry '{entry_name}' contains a NUL byte"
        )));
    }
    let normalized = entry_name.replace('\\', "/");
    if normalized.starts_with('/') || normalized.starts_with("//") {
        return Err(AiError::InvalidModel(format!(
            "ZIP entry '{entry_name}' uses an absolute path"
        )));
    }
    if normalized.ends_with('/') {
        for seg in normalized.split('/') {
            if seg.is_empty() || seg == "." {
                continue;
            }
            validate_zip_component(entry_name, seg)?;
        }
        return Ok(None);
    }

    let mut rel = PathBuf::new();
    let mut norm_parts = Vec::new();
    for seg in normalized.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        validate_zip_component(entry_name, seg)?;
        rel.push(seg);
        norm_parts.push(seg.to_ascii_lowercase());
    }
    if rel.as_os_str().is_empty() {
        return Ok(None);
    }
    Ok(Some((rel, norm_parts.join("/"))))
}

struct DirCleanupGuard {
    path: PathBuf,
    armed: bool,
}

impl DirCleanupGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for DirCleanupGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

/// Extracts `archive_path` into a new immutable version directory inside `versions_root`,
/// runs `verify_staged` on the complete staged directory, and activates it atomically by
/// durably replacing `active_pointer_file` with the version directory basename.
///
/// Because activation is a single atomic file replacement (never two directory renames),
/// there is zero crash window where no active runtime exists, and failed extraction or
/// verification leaves any previously active version completely untouched.
pub(super) fn extract_zip_to_versioned_dir_verified<F>(
    archive_path: &Path,
    versions_root: &Path,
    active_pointer_file: &Path,
    verify_staged: F,
) -> Result<PathBuf, AiError>
where
    F: FnOnce(&Path) -> Result<(), AiError>,
{
    let archive_meta = fs::metadata(archive_path)?;
    if archive_meta.len() > MAX_RUNTIME_ZIP_ARCHIVE_BYTES {
        return Err(AiError::InvalidModel(format!(
            "ZIP archive size ({} bytes) exceeds safety limit ({MAX_RUNTIME_ZIP_ARCHIVE_BYTES} bytes)",
            archive_meta.len()
        )));
    }
    let data = fs::read(archive_path)?;
    if data.len() < 22 {
        return Err(AiError::InvalidModel("ZIP archive is truncated".to_owned()));
    }

    // Locate End of Central Directory (EOCD) record signature 0x06054b50 from the tail.
    let search_start = data.len().saturating_sub(65_557);
    let mut eocd_pos = None;
    for i in (search_start..=data.len() - 22).rev() {
        if &data[i..i + 4] == b"PK\x05\x06" {
            let comment_len = u16::from_le_bytes([data[i + 20], data[i + 21]]) as usize;
            if i.checked_add(22).and_then(|v| v.checked_add(comment_len)) == Some(data.len()) {
                eocd_pos = Some(i);
                break;
            }
        }
    }
    let eocd = eocd_pos.ok_or_else(|| {
        AiError::InvalidModel("Missing ZIP End-of-Central-Directory record".to_owned())
    })?;

    let cd_entries = u16::from_le_bytes([data[eocd + 10], data[eocd + 11]]) as usize;
    if cd_entries > MAX_RUNTIME_ZIP_ENTRIES {
        return Err(AiError::InvalidModel(format!(
            "ZIP archive entry count ({cd_entries}) exceeds safety limit ({MAX_RUNTIME_ZIP_ENTRIES})"
        )));
    }
    let cd_size = u32::from_le_bytes([
        data[eocd + 12],
        data[eocd + 13],
        data[eocd + 14],
        data[eocd + 15],
    ]) as usize;
    let cd_offset = u32::from_le_bytes([
        data[eocd + 16],
        data[eocd + 17],
        data[eocd + 18],
        data[eocd + 19],
    ]) as usize;
    let cd_end = cd_offset
        .checked_add(cd_size)
        .filter(|&end| end <= eocd)
        .ok_or_else(|| {
            AiError::InvalidModel("ZIP central directory extends past EOCD".to_owned())
        })?;

    fs::create_dir_all(versions_root)?;
    let ts_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let pid = std::process::id();
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let staging_name = format!(".staging_{ts_ms}_{pid}_{seq}");
    let version_name = format!("v_{ts_ms}_{pid}_{seq}");
    let stage_dir = versions_root.join(&staging_name);
    let final_version_dir = versions_root.join(&version_name);
    // `create_dir` fails if the staging path already exists, guaranteeing exclusivity.
    fs::create_dir(&stage_dir)?;
    let mut stage_guard = DirCleanupGuard::new(stage_dir.clone());

    let mut seen_local_offsets = HashSet::<usize>::new();
    let mut seen_dest_keys = HashSet::<String>::new();
    let mut total_written: u64 = 0;
    let mut cursor = cd_offset;

    for _ in 0..cd_entries {
        let header_end = cursor.checked_add(46).ok_or_else(|| {
            AiError::InvalidModel("ZIP central directory cursor overflow".to_owned())
        })?;
        if header_end > cd_end || &data[cursor..cursor + 4] != b"PK\x01\x02" {
            return Err(AiError::InvalidModel(
                "Malformed ZIP central directory entry".to_owned(),
            ));
        }
        let method = u16::from_le_bytes([data[cursor + 10], data[cursor + 11]]);
        let expected_crc32 = u32::from_le_bytes([
            data[cursor + 16],
            data[cursor + 17],
            data[cursor + 18],
            data[cursor + 19],
        ]);
        let comp_size = u32::from_le_bytes([
            data[cursor + 20],
            data[cursor + 21],
            data[cursor + 22],
            data[cursor + 23],
        ]) as usize;
        let expected_uncomp_size = u32::from_le_bytes([
            data[cursor + 24],
            data[cursor + 25],
            data[cursor + 26],
            data[cursor + 27],
        ]) as u64;
        let name_len = u16::from_le_bytes([data[cursor + 28], data[cursor + 29]]) as usize;
        let extra_len = u16::from_le_bytes([data[cursor + 30], data[cursor + 31]]) as usize;
        let comment_len = u16::from_le_bytes([data[cursor + 32], data[cursor + 33]]) as usize;
        let local_header_off = u32::from_le_bytes([
            data[cursor + 42],
            data[cursor + 43],
            data[cursor + 44],
            data[cursor + 45],
        ]) as usize;

        let name_end = header_end
            .checked_add(name_len)
            .ok_or_else(|| AiError::InvalidModel("ZIP entry name length overflow".to_owned()))?;
        let next_cursor = name_end
            .checked_add(extra_len)
            .and_then(|v| v.checked_add(comment_len))
            .ok_or_else(|| AiError::InvalidModel("ZIP entry offset overflow".to_owned()))?;
        if name_end > cd_end || next_cursor > cd_end {
            return Err(AiError::InvalidModel("Truncated ZIP entry name".to_owned()));
        }
        let entry_name = String::from_utf8_lossy(&data[header_end..name_end]).into_owned();
        cursor = next_cursor;

        let Some((rel, norm_key)) = validate_zip_relative_path(&entry_name)? else {
            continue;
        };

        if !seen_dest_keys.insert(norm_key) {
            return Err(AiError::InvalidModel(format!(
                "ZIP archive contains duplicate normalized destination for '{entry_name}'"
            )));
        }

        if !seen_local_offsets.insert(local_header_off) {
            return Err(AiError::InvalidModel(format!(
                "ZIP archive reuses local header offset {local_header_off} (possible zip bomb)"
            )));
        }

        let local_fixed_end = local_header_off.checked_add(30).ok_or_else(|| {
            AiError::InvalidModel("ZIP local file header offset overflow".to_owned())
        })?;
        if local_fixed_end > data.len()
            || &data[local_header_off..local_header_off + 4] != b"PK\x03\x04"
        {
            return Err(AiError::InvalidModel(
                "Malformed ZIP local file header".to_owned(),
            ));
        }
        let l_name_len =
            u16::from_le_bytes([data[local_header_off + 26], data[local_header_off + 27]]) as usize;
        let l_extra_len =
            u16::from_le_bytes([data[local_header_off + 28], data[local_header_off + 29]]) as usize;
        let data_start = local_fixed_end
            .checked_add(l_name_len)
            .and_then(|v| v.checked_add(l_extra_len))
            .ok_or_else(|| AiError::InvalidModel("ZIP local data start overflow".to_owned()))?;
        let data_end = data_start
            .checked_add(comp_size)
            .ok_or_else(|| AiError::InvalidModel("ZIP entry payload size overflow".to_owned()))?;
        if data_end > data.len() {
            return Err(AiError::InvalidModel(
                "Truncated ZIP entry payload".to_owned(),
            ));
        }

        let staged_path = stage_dir.join(&rel);
        if let Some(parent) = staged_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let entry_limit = MAX_RUNTIME_ZIP_ENTRY_BYTES
            .min(MAX_RUNTIME_ZIP_TOTAL_BYTES.saturating_sub(total_written));

        let (written, actual_crc32) = match method {
            0 => {
                let payload = &data[data_start..data_end];
                let len = payload.len() as u64;
                if len > entry_limit {
                    return Err(AiError::InvalidModel(format!(
                        "ZIP entry '{entry_name}' exceeds decompression safety limit"
                    )));
                }
                let mut crc = flate2::Crc::new();
                crc.update(payload);
                let mut f = File::create(&staged_path)?;
                f.write_all(payload)?;
                f.sync_all()?;
                (len, crc.sum())
            }
            8 => {
                let mut decoder = flate2::read::DeflateDecoder::new(&data[data_start..data_end]);
                let mut out_file = BufWriter::new(File::create(&staged_path)?);
                let mut crc = flate2::Crc::new();
                let mut buf = [0u8; 64 * 1024];
                let mut copied = 0u64;
                loop {
                    let n = decoder.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    copied = copied.saturating_add(n as u64);
                    if copied > entry_limit {
                        return Err(AiError::InvalidModel(format!(
                            "ZIP entry '{entry_name}' exceeds decompression safety limit"
                        )));
                    }
                    crc.update(&buf[..n]);
                    out_file.write_all(&buf[..n])?;
                }
                out_file.flush()?;
                let inner = out_file
                    .into_inner()
                    .map_err(|e| AiError::Io(e.into_error()))?;
                inner.sync_all()?;
                (copied, crc.sum())
            }
            other => {
                return Err(AiError::InvalidModel(format!(
                    "Unsupported ZIP compression method {other} for {entry_name}"
                )));
            }
        };
        if written != expected_uncomp_size {
            return Err(AiError::InvalidModel(format!(
                "ZIP entry '{entry_name}' uncompressed size mismatch (expected {expected_uncomp_size}, got {written})"
            )));
        }
        if actual_crc32 != expected_crc32 {
            return Err(AiError::InvalidModel(format!(
                "ZIP entry '{entry_name}' CRC-32 mismatch (expected 0x{expected_crc32:08x}, got 0x{actual_crc32:08x})"
            )));
        }
        total_written = total_written.saturating_add(written);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let fname = staged_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("");
            if matches!(fname, "sd-cli" | "sd") {
                fs::set_permissions(&staged_path, fs::Permissions::from_mode(0o755))?;
            }
        }
    }

    // Validate required staged contents BEFORE publishing the version directory.
    verify_staged(&stage_dir)?;

    // Serialize activation, parent-directory durability sync, pointer replacement, and
    // superseded-version pruning across threads and processes so concurrent installs never
    // delete each other's active version directory.
    with_runtime_activation_lock(active_pointer_file, || {
        fs::rename(&stage_dir, &final_version_dir)?;
        stage_guard.path = final_version_dir.clone();
        rawr_platform::sync_parent_dir_durable(&final_version_dir)?;

        // Activate via a single durable atomic pointer-file replacement (zero window where
        // no active version exists, even across crashes or power loss). Disarm cleanup as soon
        // as the pointer replacement occurred, even if post-replace directory sync fails.
        if let Err(err) = rawr_platform::atomic_write_bytes_with_status(
            active_pointer_file,
            version_name.as_bytes(),
            rawr_platform::Durability::Durable,
        ) {
            if err.replaced_target() {
                stage_guard.disarm();
            }
            return Err(AiError::Io(err.into_io_error()));
        }
        stage_guard.disarm();

        // Re-read the active pointer inside the activation lock and prune only superseded
        // committed `v_*` version directories that are neither `final_version_dir` nor the
        // currently active pointer target, leaving `.staging_*` untouched.
        let active_now = resolve_active_version_dir(versions_root, active_pointer_file);
        if let Ok(entries) = fs::read_dir(versions_root) {
            for entry in entries.flatten() {
                let p = entry.path();
                let is_committed_version = p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("v_"));
                if is_committed_version
                    && p != final_version_dir
                    && active_now.as_ref() != Some(&p)
                    && p.is_dir()
                {
                    let _ = fs::remove_dir_all(&p);
                }
            }
        }
        Ok(())
    })?;

    Ok(final_version_dir)
}

/// Resolves the active version directory from `active_pointer_file` inside `versions_root`,
/// rejecting any path traversal or non-normal components in the pointer file.
pub(super) fn resolve_active_version_dir(
    versions_root: &Path,
    active_pointer_file: &Path,
) -> Option<PathBuf> {
    let raw = fs::read_to_string(active_pointer_file).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut comps = Path::new(trimmed).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => {
            let dir = versions_root.join(trimmed);
            dir.is_dir().then_some(dir)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for &(name, payload) in entries {
            let local_off = out.len() as u32;
            let name_bytes = name.as_bytes();
            let len = payload.len() as u32;
            let mut crc = flate2::Crc::new();
            crc.update(payload);
            let crc32 = crc.sum();
            out.extend_from_slice(b"PK\x03\x04");
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // Stored
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&crc32.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(name_bytes);
            out.extend_from_slice(payload);

            cd.extend_from_slice(b"PK\x01\x02");
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&crc32.to_le_bytes());
            cd.extend_from_slice(&len.to_le_bytes());
            cd.extend_from_slice(&len.to_le_bytes());
            cd.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&local_off.to_le_bytes());
            cd.extend_from_slice(name_bytes);
        }
        let cd_off = out.len() as u32;
        let cd_size = cd.len() as u32;
        out.extend_from_slice(&cd);
        out.extend_from_slice(b"PK\x05\x06");
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[test]
    fn zip_extraction_rejects_windows_components_duplicates_and_preserves_live_dir_on_failure() {
        let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "rawr_zip_atomic_activate_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let versions_root = root.join("sdcpp_bin_versions");
        let pointer = root.join("sdcpp_bin.active");

        // Install initial v1 runtime atomically.
        let v1_zip = root.join("v1.zip");
        fs::write(&v1_zip, build_stored_zip(&[("sd-cli", b"live-v1")])).unwrap();
        let active_v1 =
            extract_zip_to_versioned_dir_verified(&v1_zip, &versions_root, &pointer, |_| Ok(()))
                .unwrap();
        assert_eq!(
            resolve_active_version_dir(&versions_root, &pointer).as_deref(),
            Some(active_v1.as_path())
        );

        // 1. Nested Windows drive/reserved component must be rejected without changing active pointer.
        for bad_name in ["sub/C:evil.dll", "sub/CON.exe", "sub/trailing."] {
            let zip_path = root.join("bad.zip");
            fs::write(&zip_path, build_stored_zip(&[(bad_name, b"x")])).unwrap();
            assert!(
                extract_zip_to_versioned_dir_verified(&zip_path, &versions_root, &pointer, |_| Ok(
                    ()
                ),)
                .is_err(),
                "expected {bad_name} to be rejected"
            );
            assert_eq!(
                resolve_active_version_dir(&versions_root, &pointer).as_deref(),
                Some(active_v1.as_path())
            );
            assert_eq!(fs::read(active_v1.join("sd-cli")).unwrap(), b"live-v1");
        }

        // 2. Duplicate normalized destination (case-folding collision) must be rejected.
        let dup_zip = root.join("dup.zip");
        fs::write(
            &dup_zip,
            build_stored_zip(&[("bin/sd.exe", b"one"), ("BIN/SD.EXE", b"two")]),
        )
        .unwrap();
        assert!(
            extract_zip_to_versioned_dir_verified(&dup_zip, &versions_root, &pointer, |_| Ok(()))
                .is_err()
        );
        assert_eq!(
            resolve_active_version_dir(&versions_root, &pointer).as_deref(),
            Some(active_v1.as_path())
        );

        // 3. Failed verification leaves active v1 completely untouched (no partial overwrite).
        let unverified_zip = root.join("missing_bin.zip");
        fs::write(&unverified_zip, build_stored_zip(&[("README.txt", b"hi")])).unwrap();
        let err = extract_zip_to_versioned_dir_verified(
            &unverified_zip,
            &versions_root,
            &pointer,
            |staged| {
                if !staged.join("sd-cli").is_file() {
                    return Err(AiError::InvalidModel("missing sd-cli".to_owned()));
                }
                Ok(())
            },
        );
        assert!(err.is_err());
        assert_eq!(
            resolve_active_version_dir(&versions_root, &pointer).as_deref(),
            Some(active_v1.as_path())
        );
        assert_eq!(fs::read(active_v1.join("sd-cli")).unwrap(), b"live-v1");

        // 4. Corrupt CRC-32 payload must be rejected before activation.
        let mut bad_crc_bytes = build_stored_zip(&[("sd-cli", b"corrupt-payload")]);
        // Flip one byte inside the stored payload so CRC-32 mismatches central directory.
        let payload_pos = bad_crc_bytes
            .windows(b"corrupt-payload".len())
            .position(|w| w == b"corrupt-payload")
            .unwrap();
        bad_crc_bytes[payload_pos] ^= 0xFF;
        let bad_crc_zip = root.join("bad_crc.zip");
        fs::write(&bad_crc_zip, &bad_crc_bytes).unwrap();
        assert!(
            extract_zip_to_versioned_dir_verified(&bad_crc_zip, &versions_root, &pointer, |_| Ok(
                ()
            ))
            .is_err(),
            "corrupt ZIP payload CRC-32 must be rejected"
        );
        assert_eq!(
            resolve_active_version_dir(&versions_root, &pointer).as_deref(),
            Some(active_v1.as_path())
        );

        // 5. Valid verified archive flips active pointer atomically to v2, prunes v1, and
        //    leaves any concurrent `.staging_*` directory untouched.
        let concurrent_staging = versions_root.join(".staging_concurrent_other");
        fs::create_dir_all(&concurrent_staging).unwrap();
        let good_zip = root.join("good.zip");
        fs::write(
            &good_zip,
            build_stored_zip(&[("sd-cli", b"live-v2"), ("helper.dll", b"dll-v2")]),
        )
        .unwrap();
        let active_v2 =
            extract_zip_to_versioned_dir_verified(&good_zip, &versions_root, &pointer, |staged| {
                if !staged.join("sd-cli").is_file() {
                    return Err(AiError::InvalidModel("missing sd-cli".to_owned()));
                }
                Ok(())
            })
            .unwrap();
        assert_ne!(active_v2, active_v1);
        assert_eq!(
            resolve_active_version_dir(&versions_root, &pointer).as_deref(),
            Some(active_v2.as_path())
        );
        assert_eq!(fs::read(active_v2.join("sd-cli")).unwrap(), b"live-v2");
        assert_eq!(fs::read(active_v2.join("helper.dll")).unwrap(), b"dll-v2");
        assert!(!active_v1.exists(), "superseded version should be pruned");
        assert!(
            concurrent_staging.is_dir(),
            "concurrent .staging_* directory must not be deleted during version cleanup"
        );

        let _ = fs::remove_dir_all(&root);
    }
}
