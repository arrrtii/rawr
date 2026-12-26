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
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const CACHE_MAGIC: &[u8; 8] = b"RAWRAI01";
const MAX_IMAGE_DIM: u32 = 65_536;
const MAX_META_JSON_BYTES: u32 = 16 * 1024 * 1024;
const CHUNK_U16_LEN: usize = 8192;

/// Computes a deterministic cache filename for a media file and AI enhancement `kind`
/// (e.g. `"denoise"`, `"inpaint"`, `"sr2x"`) using a 64-bit FNV-1a hash of the
/// canonical media path and enhancement kind.
pub fn cache_filename_for_media(media_path: &Path, kind: &str) -> String {
    let canonical = fs::canonicalize(media_path).unwrap_or_else(|_| media_path.to_path_buf());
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

    format!("{prefix}_{hash:016x}.rawrai")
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

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let tmp_path = temp_path_for(path);
    let write_res: Result<(), AiError> = (|| {
        let file = File::create(&tmp_path)?;
        let mut writer = BufWriter::with_capacity(64 * 1024, file);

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

        writer.flush()?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    replace_file_atomically(&tmp_path, path)
}

/// Loads and validates a cached [`DecodedImage`] (`LinearRec2020F16` + [`PhotoMetadata`])
/// from a `RAWRAI01` binary file at `path`.
pub fn load_enhanced_image_cache(path: &Path) -> Result<DecodedImage, AiError> {
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut reader = BufReader::with_capacity(64 * 1024, file);

    let mut magic = [0u8; 8];
    reader.read_exact(&mut magic).map_err(|e| {
        AiError::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Truncated cache header: {e}"),
        ))
    })?;
    if &magic != CACHE_MAGIC {
        return Err(AiError::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid AI image cache magic bytes",
        )));
    }

    let width = read_u32_le(&mut reader)?;
    let height = read_u32_le(&mut reader)?;
    let meta_json_len = read_u32_le(&mut reader)?;

    if width == 0 || height == 0 || width > MAX_IMAGE_DIM || height > MAX_IMAGE_DIM {
        return Err(AiError::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Invalid cached image dimensions: {width}x{height}"),
        )));
    }
    if meta_json_len > MAX_META_JSON_BYTES {
        return Err(AiError::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Cached metadata length exceeds safety limit: {meta_json_len}"),
        )));
    }

    let header_and_meta = 8u64 + 4 + 4 + 4 + meta_json_len as u64 + 8;
    if header_and_meta > file_len {
        return Err(AiError::Io(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "Cached AI image file is truncated before pixel payload",
        )));
    }

    let mut meta_buf = vec![0u8; meta_json_len as usize];
    reader.read_exact(&mut meta_buf)?;
    let metadata: PhotoMetadata = serde_json::from_slice(&meta_buf).map_err(|e| {
        AiError::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Failed to deserialize cached PhotoMetadata: {e}"),
        ))
    })?;

    let pixel_u16_count = read_u64_le(&mut reader)?;
    let expected_u16_count = (width as u64)
        .checked_mul(height as u64)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| {
            AiError::Io(io::Error::new(
                io::ErrorKind::InvalidData,
                "Cached image dimensions overflow pixel count",
            ))
        })?;
    if pixel_u16_count != expected_u16_count {
        return Err(AiError::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Cached pixel count mismatch: header claims {pixel_u16_count}, dimensions require {expected_u16_count}"
            ),
        )));
    }

    let expected_pixel_bytes = pixel_u16_count.checked_mul(2).ok_or_else(|| {
        AiError::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            "Cached pixel byte size overflow",
        ))
    })?;
    let expected_total_len = header_and_meta
        .checked_add(expected_pixel_bytes)
        .ok_or_else(|| {
            AiError::Io(io::Error::new(
                io::ErrorKind::InvalidData,
                "Cached file size overflow",
            ))
        })?;
    if file_len != expected_total_len {
        return Err(AiError::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Cached AI image file size mismatch: got {file_len} bytes, expected {expected_total_len}"
            ),
        )));
    }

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

fn read_u32_le(reader: &mut impl Read) -> Result<u32, AiError> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64_le(reader: &mut impl Read) -> Result<u64, AiError> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

static CACHE_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_path_for(final_path: &Path) -> PathBuf {
    let pid = std::process::id();
    let seq = CACHE_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut os = final_path.as_os_str().to_os_string();
    os.push(format!(".{pid}.{seq}.tmp"));
    PathBuf::from(os)
}

fn backup_path_for(final_path: &Path) -> PathBuf {
    let pid = std::process::id();
    let seq = CACHE_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut os = final_path.as_os_str().to_os_string();
    os.push(format!(".{pid}.{seq}.bak"));
    PathBuf::from(os)
}

fn replace_file_atomically(tmp_path: &Path, final_path: &Path) -> Result<(), AiError> {
    if let Err(rename_err) = fs::rename(tmp_path, final_path) {
        if final_path.exists() {
            let bak_path = backup_path_for(final_path);
            if let Err(bak_err) = fs::rename(final_path, &bak_path) {
                let _ = fs::remove_file(tmp_path);
                return Err(AiError::Io(bak_err));
            }
            match fs::rename(tmp_path, final_path) {
                Ok(()) => {
                    let _ = fs::remove_file(&bak_path);
                }
                Err(err) => {
                    let _ = fs::rename(&bak_path, final_path);
                    let _ = fs::remove_file(tmp_path);
                    return Err(AiError::Io(err));
                }
            }
        } else {
            let _ = fs::remove_file(tmp_path);
            return Err(AiError::Io(rename_err));
        }
    }
    Ok(())
}
