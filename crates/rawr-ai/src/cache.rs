//! Fast non-destructive binary cache for AI-enhanced (`LinearRec2020F16`) decoded images.
//!
//! Stores denoised, inpainted, and super-resolved [`DecodedImage`] buffers with their
//! full [`PhotoMetadata`] in a compact little-endian binary container (`RAWRAI01`) using
//! atomic temp-file writes so interrupted writes never corrupt cached images.

use crate::denoise::{decoded_to_linear_rec2020, pack_linear_rec2020_f16};
use crate::models::AiError;
use rawr_core::PhotoMetadata;
use rawr_decode::{DecodedImage, DecodedPixels};
use std::borrow::Cow;
use std::fs::File;
use std::io::{self, BufReader, Read, Write};
use std::path::{Path, PathBuf};

use rawr_platform::ai_cache::{CACHE_MAGIC, read_cache_header};
const CHUNK_U16_LEN: usize = 8192;

fn map_ai_cache_io_err(err: io::Error) -> AiError {
    if err.kind() == io::ErrorKind::InvalidInput {
        AiError::InvalidModel(err.to_string())
    } else {
        AiError::Io(err)
    }
}

/// Validates that `filename` is a safe application-generated `.rawrai` cache basename
/// containing no directory separators, drive prefixes, traversal segments, or control bytes.
pub fn validate_ai_cache_filename(filename: &str) -> Result<&str, AiError> {
    rawr_platform::ai_cache::validate_ai_cache_filename(filename).map_err(map_ai_cache_io_err)
}

/// Resolves a validated AI cache basename strictly inside `cache_dir`.
pub fn resolve_ai_cache_path(cache_dir: &Path, filename: &str) -> Result<PathBuf, AiError> {
    rawr_platform::ai_cache::resolve_ai_cache_path(cache_dir, filename).map_err(map_ai_cache_io_err)
}

/// Safely deletes an application-owned `.rawrai` cache file inside `cache_dir`.
pub fn delete_cached_ai_file(cache_dir: &Path, filename: &str) -> Result<bool, AiError> {
    rawr_platform::ai_cache::delete_cached_ai_file(cache_dir, filename).map_err(map_ai_cache_io_err)
}

/// Computes the deterministic legacy cache filename (`{kind}_{hash}.rawrai`) for `media_path`
/// and enhancement `kind` (e.g. `"denoise"`, `"inpaint"`, `"sr2x"`).
pub fn cache_filename_for_media(media_path: &Path, kind: &str) -> String {
    rawr_platform::ai_cache::cache_filename_for_media(media_path, kind)
}

/// Computes a new unique, immutable generation filename (`{kind}_{hash}_g{gen}.rawrai`)
/// bound to `media_path` and enhancement `kind`.
pub fn cache_filename_for_media_generation(media_path: &Path, kind: &str) -> String {
    rawr_platform::ai_cache::cache_filename_for_media_generation(media_path, kind)
}

/// Validates that `filename` is both a safe `.rawrai` basename AND bound to `media_path`
/// and enhancement `kind` (accepting both legacy `{stem}.rawrai` and immutable generation
/// `{stem}_g{hex}.rawrai` filenames).
pub fn validate_ai_cache_ownership<'a>(
    media_path: &Path,
    kind: &str,
    filename: &'a str,
) -> Result<&'a str, AiError> {
    rawr_platform::ai_cache::validate_ai_cache_ownership(media_path, kind, filename)
        .map_err(map_ai_cache_io_err)
}

/// Resolves a validated, photo- and kind-owned AI cache basename strictly inside `cache_dir`.
pub fn resolve_owned_ai_cache_path(
    cache_dir: &Path,
    media_path: &Path,
    kind: &str,
    filename: &str,
) -> Result<PathBuf, AiError> {
    rawr_platform::ai_cache::resolve_owned_ai_cache_path(cache_dir, media_path, kind, filename)
        .map_err(map_ai_cache_io_err)
}

/// Safely deletes an application-owned, photo- and kind-owned `.rawrai` cache file inside
/// `cache_dir`. Refuses cross-photo references, invalid names, symlinks, or external paths.
pub fn delete_owned_ai_cache_file(
    cache_dir: &Path,
    media_path: &Path,
    kind: &str,
    filename: &str,
) -> Result<bool, AiError> {
    rawr_platform::ai_cache::delete_owned_ai_cache_file(cache_dir, media_path, kind, filename)
        .map_err(map_ai_cache_io_err)
}

/// Atomically persists an AI-enhanced [`DecodedImage`] to `path` in `RAWRAI01` binary format.
///
/// If `img` holds [`DecodedPixels::RawMosaic`], it is converted to [`DecodedPixels::LinearRec2020F16`]
/// before serialization. Writes to a sibling `.tmp` file first and replaces `path` atomically
/// (with Windows-safe overwrite handling).
pub fn save_enhanced_image_cache(path: &Path, img: &DecodedImage) -> Result<(), AiError> {
    if img.width == 0 || img.height == 0 {
        return Err(AiError::Io(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Cannot cache an empty image (zero width or height)",
        )));
    }

    let rgba_f16: Cow<'_, [u16]> = match &img.pixels {
        DecodedPixels::LinearRec2020F16 { rgba_f16 } => Cow::Borrowed(rgba_f16.as_slice()),
        DecodedPixels::RawMosaic { .. } => {
            let linear = decoded_to_linear_rec2020(img);
            Cow::Owned(pack_linear_rec2020_f16(&linear))
        }
    };

    let expected_u16 = (img.width as u64)
        .checked_mul(img.height as u64)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| {
            AiError::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Image dimensions overflow pixel count",
            ))
        })?;
    if rgba_f16.len() as u64 != expected_u16 {
        return Err(AiError::Io(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "RGBA16F pixel buffer length mismatch: got {}, expected {}",
                rgba_f16.len(),
                expected_u16
            ),
        )));
    }

    let meta_json = serde_json::to_vec(&img.metadata).map_err(|e| {
        AiError::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Failed to serialize PhotoMetadata: {e}"),
        ))
    })?;
    let meta_len = u32::try_from(meta_json.len()).map_err(|_| {
        AiError::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            "Serialized PhotoMetadata exceeds 4 GiB limit",
        ))
    })?;

    rawr_platform::atomic_write_with(path, rawr_platform::Durability::Durable, |writer| {
        writer.write_all(CACHE_MAGIC)?;
        writer.write_all(&img.width.to_le_bytes())?;
        writer.write_all(&img.height.to_le_bytes())?;
        writer.write_all(&meta_len.to_le_bytes())?;
        writer.write_all(&meta_json)?;
        writer.write_all(&expected_u16.to_le_bytes())?;

        let mut chunk_bytes = Vec::with_capacity(CHUNK_U16_LEN * 2);
        for chunk in rgba_f16.chunks(CHUNK_U16_LEN) {
            chunk_bytes.clear();
            for &sample in chunk {
                chunk_bytes.extend_from_slice(&sample.to_le_bytes());
            }
            writer.write_all(&chunk_bytes)?;
        }
        Ok(())
    })
    .map_err(AiError::Io)
}

/// Loads and validates a cached [`DecodedImage`] (`LinearRec2020F16` + [`PhotoMetadata`])
/// from a `RAWRAI01` binary file at `path`.
pub fn load_enhanced_image_cache(path: &Path) -> Result<DecodedImage, AiError> {
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut reader = BufReader::with_capacity(64 * 1024, file);

    let (width, height, metadata, pixel_u16_count) =
        read_cache_header::<PhotoMetadata>(&mut reader, file_len)?;
    let total_u16 = usize::try_from(pixel_u16_count).map_err(|_| {
        AiError::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            "Cached pixel count exceeds platform memory index range",
        ))
    })?;
    let mut rgba_f16 = Vec::with_capacity(total_u16);
    let mut byte_buf = vec![0u8; CHUNK_U16_LEN * 2];
    let mut remaining_u16 = total_u16;

    while remaining_u16 > 0 {
        let take_u16 = remaining_u16.min(CHUNK_U16_LEN);
        let slice = &mut byte_buf[..take_u16 * 2];
        reader.read_exact(slice)?;
        for &pair in slice.as_chunks::<2>().0 {
            rgba_f16.push(u16::from_le_bytes(pair));
        }
        remaining_u16 -= take_u16;
    }

    Ok(DecodedImage {
        width,
        height,
        pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
        metadata,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static CACHE_GEN_SEQ: AtomicU64 = AtomicU64::new(1);

    #[test]
    fn ai_cache_path_validation_rejects_traversal_and_external_deletes() {
        let seq = CACHE_GEN_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "rawr_ai_cache_boundary_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let cache_dir = root.join("ai_cache");
        fs::create_dir_all(&cache_dir).unwrap();

        let outside_raw = root.join("precious.arw");
        let outside_rawrai = root.join("outside.rawrai");
        fs::write(&outside_raw, b"original-raw-bytes").unwrap();
        fs::write(&outside_rawrai, b"outside-cache-bytes").unwrap();

        let inside_valid = cache_dir.join("denoise_0123456789abcdef.rawrai");
        fs::write(&inside_valid, b"cached-ai").unwrap();

        let abs_rawrai = outside_rawrai.to_string_lossy().into_owned();
        let invalid_names = [
            "",
            ".rawrai",
            ".hidden.rawrai",
            "../precious.arw",
            "../outside.rawrai",
            "..\\outside.rawrai",
            "sub/denoise_0123456789abcdef.rawrai",
            "sub\\denoise_0123456789abcdef.rawrai",
            "denoise_0123456789abcdef.txt",
            "C:\\Windows\\win.ini",
            "/etc/passwd",
            abs_rawrai.as_str(),
        ];

        for bad in invalid_names {
            assert!(
                resolve_ai_cache_path(&cache_dir, bad).is_err(),
                "must reject invalid cache ref '{bad}'"
            );
            assert!(
                delete_cached_ai_file(&cache_dir, bad).is_err(),
                "must refuse deleting invalid cache ref '{bad}'"
            );
        }

        // External files remain completely untouched.
        assert_eq!(fs::read(&outside_raw).unwrap(), b"original-raw-bytes");
        assert_eq!(fs::read(&outside_rawrai).unwrap(), b"outside-cache-bytes");

        // Valid owned cache basename resolves and deletes cleanly.
        assert_eq!(
            resolve_ai_cache_path(&cache_dir, "denoise_0123456789abcdef.rawrai").unwrap(),
            inside_valid
        );
        assert!(delete_cached_ai_file(&cache_dir, "denoise_0123456789abcdef.rawrai").unwrap());
        assert!(!inside_valid.exists());
        assert!(!delete_cached_ai_file(&cache_dir, "denoise_0123456789abcdef.rawrai").unwrap());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ai_cache_ownership_rejects_cross_photo_and_wrong_kind_refs_and_uses_unique_generations() {
        let seq = CACHE_GEN_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "rawr_ai_cache_ownership_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let cache_dir = root.join("ai_cache");
        fs::create_dir_all(&cache_dir).unwrap();

        let photo_a = root.join("PHOTO_A.ARW");
        let photo_b = root.join("PHOTO_B.ARW");
        fs::write(&photo_a, b"raw-a").unwrap();
        fs::write(&photo_b, b"raw-b").unwrap();

        let legacy_a = cache_filename_for_media(&photo_a, "denoise");
        let gen1_a = cache_filename_for_media_generation(&photo_a, "denoise");
        let gen2_a = cache_filename_for_media_generation(&photo_a, "denoise");
        assert_ne!(gen1_a, gen2_a, "successive generations must be distinct");

        fs::write(cache_dir.join(&legacy_a), b"legacy-a").unwrap();
        fs::write(cache_dir.join(&gen1_a), b"gen1-a").unwrap();

        // Owner photo + matching kind succeeds for both legacy and generation filenames.
        assert_eq!(
            resolve_owned_ai_cache_path(&cache_dir, &photo_a, "denoise", &legacy_a).unwrap(),
            cache_dir.join(&legacy_a)
        );
        assert_eq!(
            resolve_owned_ai_cache_path(&cache_dir, &photo_a, "denoise", &gen1_a).unwrap(),
            cache_dir.join(&gen1_a)
        );

        // Copied sidecar on Photo B must NEVER resolve or delete Photo A's cache!
        assert!(resolve_owned_ai_cache_path(&cache_dir, &photo_b, "denoise", &legacy_a).is_err());
        assert!(resolve_owned_ai_cache_path(&cache_dir, &photo_b, "denoise", &gen1_a).is_err());
        assert!(delete_owned_ai_cache_file(&cache_dir, &photo_b, "denoise", &gen1_a).is_err());
        assert!(cache_dir.join(&gen1_a).is_file());

        // Wrong kind on Photo A must also be rejected.
        assert!(resolve_owned_ai_cache_path(&cache_dir, &photo_a, "inpaint", &gen1_a).is_err());
        assert!(delete_owned_ai_cache_file(&cache_dir, &photo_a, "sr2x", &gen1_a).is_err());
        assert!(cache_dir.join(&gen1_a).is_file());

        // Owner photo + matching kind deletes cleanly.
        assert!(delete_owned_ai_cache_file(&cache_dir, &photo_a, "denoise", &gen1_a).unwrap());
        assert!(!cache_dir.join(&gen1_a).exists());

        let _ = fs::remove_dir_all(&root);
    }
}
