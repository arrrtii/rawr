//! Photo- and kind-owned AI enhancement cache filename validation, resolution,
//! immutable generation naming, and safe relocation helpers.
//!
//! Shared by `rawr-ai`, `rawr-catalog`, and `rawr-app` so file moves and batch renames
//! migrate `.rawrai` ownership atomically alongside `.rawr.json` sidecars.

use crate::fs::{Durability, atomic_create_new_with};
use std::fs::{self, File};
use std::io::{self, Read, Seek};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const CACHE_EXTENSION: &str = ".rawrai";
const MAX_CACHE_FILENAME_LEN: usize = 160;
static CACHE_GEN_SEQ: AtomicU64 = AtomicU64::new(0);

/// Canonicalizes `media_path` for stable cross-call ownership hashing, walking up to the
/// deepest existing ancestor when trailing directories or the target file do not exist yet
/// so pre-relocation and post-relocation paths compute identical owner stems across Windows,
/// macOS, and Linux.
pub fn canonicalize_media_identity(media_path: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(media_path) {
        return canon;
    }
    let abs = std::path::absolute(media_path).unwrap_or_else(|_| media_path.to_path_buf());
    for ancestor in abs.ancestors().skip(1) {
        if !ancestor.as_os_str().is_empty()
            && let Ok(canon_ancestor) = fs::canonicalize(ancestor)
            && let Ok(rel) = abs.strip_prefix(ancestor)
        {
            return canon_ancestor.join(rel);
        }
    }
    abs
}

/// Validates that `filename` is a safe application-generated `.rawrai` cache basename
/// containing no directory separators, drive prefixes, traversal segments, or control bytes.
pub fn validate_ai_cache_filename(filename: &str) -> io::Result<&str> {
    if filename.is_empty()
        || filename.len() > MAX_CACHE_FILENAME_LEN
        || !filename.ends_with(CACHE_EXTENSION)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Unsupported AI cache filename '{filename}'"),
        ));
    }
    let stem = &filename[..filename.len() - CACHE_EXTENSION.len()];
    if stem.is_empty()
        || stem.starts_with('.')
        || !stem
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Invalid characters in AI cache filename '{filename}'"),
        ));
    }
    let mut comps = Path::new(filename).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(filename),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("AI cache filename must be a plain basename: '{filename}'"),
        )),
    }
}

/// Resolves a validated AI cache basename strictly inside `cache_dir`, rejecting symlinks.
pub fn resolve_ai_cache_path(cache_dir: &Path, filename: &str) -> io::Result<PathBuf> {
    let valid_name = validate_ai_cache_filename(filename)?;
    let candidate = cache_dir.join(valid_name);
    if let Ok(meta) = fs::symlink_metadata(&candidate)
        && meta.file_type().is_symlink()
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "Refusing to follow symlinked AI cache entry '{}'",
                candidate.display()
            ),
        ));
    }
    Ok(candidate)
}

/// Safely deletes an application-owned `.rawrai` cache file strictly inside `cache_dir`.
pub fn delete_cached_ai_file(cache_dir: &Path, filename: &str) -> io::Result<bool> {
    let candidate = resolve_ai_cache_path(cache_dir, filename)?;
    let meta = match fs::symlink_metadata(&candidate) {
        Ok(m) => m,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(err) => return Err(err),
    };
    if !meta.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "Refusing to delete non-regular AI cache entry '{}'",
                candidate.display()
            ),
        ));
    }
    let canon_dir = fs::canonicalize(cache_dir)?;
    let canon_parent = candidate
        .parent()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "AI cache path missing parent"))
        .and_then(fs::canonicalize)?;
    if canon_parent != canon_dir {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "Refusing to delete AI cache entry outside cache directory: '{}'",
                candidate.display()
            ),
        ));
    }
    fs::remove_file(&candidate)?;
    Ok(true)
}

/// Computes the deterministic owner stem (`{kind}_{16-hex-owner-hash}`) binding a cached
/// `.rawrai` artifact to `media_path` and enhancement `kind`.
pub fn cache_owner_stem(media_path: &Path, kind: &str) -> String {
    let canonical = canonicalize_media_identity(media_path);
    let canon_str = canonical.to_string_lossy();

    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    for &b in canon_str.as_bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash ^= 0xff;
    hash = hash.wrapping_mul(FNV_PRIME);
    for &b in kind.as_bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    }

    let safe_kind: String = kind
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .map(|c| c.to_ascii_lowercase())
        .collect();
    let prefix = if safe_kind.is_empty() {
        "ai"
    } else {
        safe_kind.as_str()
    };

    format!("{prefix}_{hash:016x}")
}

/// Computes the deterministic legacy cache filename (`{kind}_{hash}.rawrai`).
pub fn cache_filename_for_media(media_path: &Path, kind: &str) -> String {
    format!("{}{CACHE_EXTENSION}", cache_owner_stem(media_path, kind))
}

/// Computes a new unique, immutable generation filename (`{kind}_{hash}_g{hex}.rawrai`)
/// bound to `media_path` and enhancement `kind`.
pub fn cache_filename_for_media_generation(media_path: &Path, kind: &str) -> String {
    let ts_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let seq = CACHE_GEN_SEQ.fetch_add(1, Ordering::Relaxed);
    format!(
        "{}_g{:012x}{:04x}{CACHE_EXTENSION}",
        cache_owner_stem(media_path, kind),
        ts_ms & 0x0000_FFFF_FFFF_FFFF,
        seq & 0xFFFF
    )
}

/// Validates that `filename` is both a safe `.rawrai` basename AND bound to `media_path`
/// and enhancement `kind` (accepting both legacy `{stem}.rawrai` and immutable generation
/// `{stem}_g{hex}.rawrai` filenames).
pub fn validate_ai_cache_ownership<'a>(
    media_path: &Path,
    kind: &str,
    filename: &'a str,
) -> io::Result<&'a str> {
    let valid_name = validate_ai_cache_filename(filename)?;
    let stem = &valid_name[..valid_name.len() - CACHE_EXTENSION.len()];
    let owner_stem = cache_owner_stem(media_path, kind);
    let matches_owner = if stem == owner_stem {
        true
    } else if let Some(gen_suffix) = stem.strip_prefix(&format!("{owner_stem}_g")) {
        !gen_suffix.is_empty() && gen_suffix.bytes().all(|b| b.is_ascii_hexdigit())
    } else {
        false
    };
    if !matches_owner {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "AI cache entry '{filename}' does not belong to {} ({kind})",
                media_path.display()
            ),
        ));
    }
    Ok(valid_name)
}

/// Resolves a validated, photo- and kind-owned AI cache basename strictly inside `cache_dir`.
pub fn resolve_owned_ai_cache_path(
    cache_dir: &Path,
    media_path: &Path,
    kind: &str,
    filename: &str,
) -> io::Result<PathBuf> {
    let valid_name = validate_ai_cache_ownership(media_path, kind, filename)?;
    resolve_ai_cache_path(cache_dir, valid_name)
}

/// Resolves and strictly verifies that an owned `.rawrai` cache file exists as a regular
/// file on disk and passes full RAWRAI container header + length validation.
pub fn validate_owned_ai_cache_file<T: serde::de::DeserializeOwned>(
    cache_dir: &Path,
    media_path: &Path,
    kind: &str,
    filename: &str,
) -> io::Result<PathBuf> {
    let path = resolve_owned_ai_cache_path(cache_dir, media_path, kind, filename)?;
    let meta = fs::symlink_metadata(&path)?;
    if !meta.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("AI cache entry '{}' is not a regular file", path.display()),
        ));
    }
    let mut file = File::open(&path)?;
    let len = file.metadata()?.len();
    read_cache_header::<T>(&mut file, len)?;
    Ok(path)
}

/// Safely deletes an application-owned, photo- and kind-owned `.rawrai` cache file.
pub fn delete_owned_ai_cache_file(
    cache_dir: &Path,
    media_path: &Path,
    kind: &str,
    filename: &str,
) -> io::Result<bool> {
    let valid_name = validate_ai_cache_ownership(media_path, kind, filename)?;
    delete_cached_ai_file(cache_dir, valid_name)
}

/// Atomically stages a newly owned generation copy of an existing `.rawrai` cache file
/// when its source photo is moved or renamed from `old_media_path` to `new_media_path`.
///
/// Leaves `old_filename` intact on disk so callers can commit the updated `.rawr.json`
/// first and only delete the superseded old generation after the sidecar persists cleanly.
/// Fails closed if `old_filename` is invalid, not owned by `old_media_path`, missing on
/// disk, or not a regular file so relocations never silently drop or break AI enhancements.
pub fn stage_migrated_ai_cache<T: serde::de::DeserializeOwned>(
    cache_dir: &Path,
    old_media_path: &Path,
    new_media_path: &Path,
    kind: &str,
    old_filename: &str,
) -> io::Result<String> {
    let old_path = resolve_owned_ai_cache_path(cache_dir, old_media_path, kind, old_filename)?;
    let meta = fs::symlink_metadata(&old_path)?;
    if !meta.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "AI cache entry '{}' is not a regular file",
                old_path.display()
            ),
        ));
    }

    let new_filename = cache_filename_for_media_generation(new_media_path, kind);
    let new_path = cache_dir.join(&new_filename);
    atomic_create_new_with(&new_path, Durability::Durable, |writer| {
        let mut src = File::open(&old_path)?;
        let len = src.metadata()?.len();
        read_cache_header::<T>(&mut src, len)?;
        src.rewind()?;
        if io::copy(&mut src, writer)? != len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "AI cache changed during migration",
            ));
        }
        Ok(())
    })?;
    Ok(new_filename)
}

pub const CACHE_MAGIC: &[u8; 8] = b"RAWRAI01";
const MAX_IMAGE_DIM: u32 = 65_536;
const MAX_META_JSON_BYTES: u32 = 16 * 1024 * 1024;

/// Validates the versioned RAWRAI container and leaves the reader at the first pixel.
/// The metadata type is supplied by the caller so platform does not depend on rawr-core.
pub fn read_cache_header<T: serde::de::DeserializeOwned>(
    reader: &mut impl Read,
    file_len: u64,
) -> io::Result<(u32, u32, T, u64)> {
    let mut magic = [0u8; 8];
    reader.read_exact(&mut magic).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Truncated cache header: {e}"),
        )
    })?;
    if &magic != CACHE_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid AI image cache magic bytes",
        ));
    }

    let width = read_u32_le(reader)?;
    let height = read_u32_le(reader)?;
    let meta_json_len = read_u32_le(reader)?;

    if width == 0 || height == 0 || width > MAX_IMAGE_DIM || height > MAX_IMAGE_DIM {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Invalid cached image dimensions: {width}x{height}"),
        ));
    }
    if meta_json_len > MAX_META_JSON_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Cached metadata length exceeds safety limit: {meta_json_len}"),
        ));
    }

    let header_and_meta = 8u64 + 4 + 4 + 4 + meta_json_len as u64 + 8;
    if header_and_meta > file_len {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "Cached AI image file is truncated before pixel payload",
        ));
    }

    let mut meta_buf = vec![0u8; meta_json_len as usize];
    reader.read_exact(&mut meta_buf)?;
    let metadata: T = serde_json::from_slice(&meta_buf).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Failed to deserialize cached PhotoMetadata: {e}"),
        )
    })?;

    let pixel_u16_count = read_u64_le(reader)?;
    let expected_u16_count = (width as u64)
        .checked_mul(height as u64)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "Cached image dimensions overflow pixel count",
            )
        })?;
    if pixel_u16_count != expected_u16_count {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Cached pixel count mismatch: header claims {pixel_u16_count}, dimensions require {expected_u16_count}"
            ),
        ));
    }

    let expected_pixel_bytes = pixel_u16_count.checked_mul(2).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "Cached pixel byte size overflow",
        )
    })?;
    let expected_total_len = header_and_meta
        .checked_add(expected_pixel_bytes)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Cached file size overflow"))?;
    if file_len != expected_total_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Cached AI image file size mismatch: got {file_len} bytes, expected {expected_total_len}"
            ),
        ));
    }

    Ok((width, height, metadata, pixel_u16_count))
}

fn read_u32_le(reader: &mut impl Read) -> io::Result<u32> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64_le(reader: &mut impl Read) -> io::Result<u64> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}
