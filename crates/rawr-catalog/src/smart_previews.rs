//! Offline Smart Previews (high-quality JPEG darkroom proxy equivalents).
//!
//! Each original photo maps deterministically via FNV-1a to a proxy JPEG under
//! `<cache_root>/smart_previews/<hash>.jpg`. When an external drive containing the
//! master RAW files is disconnected, [`resolve_editable_path`] transparently falls
//! back to the Smart Preview so culling and non-destructive Develop edits keep working.

use crate::xmp::atomic_write;
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::{DynamicImage, ExtendedColorType, RgbImage};
use rawr_decode::{
    DecodeChain, DecodedImage, DecodedPixels, extract_embedded_preview, is_raw_file,
};
use std::path::{Path, PathBuf};

const FNV1A_64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;
const SMART_PREVIEW_JPEG_QUALITY: u8 = 92;

/// Returns the deterministic cache path `<cache_root>/smart_previews/<fnv1a_hex>.jpg`
/// for `original_path`.
pub fn smart_preview_path(cache_root: &Path, original_path: &Path) -> PathBuf {
    let normalized = original_path.to_string_lossy().replace('\\', "/");
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    let normalized = normalized.to_ascii_lowercase();
    let hash = fnv1a_64(normalized.as_bytes());
    cache_root
        .join("smart_previews")
        .join(format!("{hash:016x}.jpg"))
}

/// Returns `true` if a Smart Preview file currently exists on disk for `original_path`.
pub fn has_smart_preview(cache_root: &Path, original_path: &Path) -> bool {
    smart_preview_path(cache_root, original_path).is_file()
}

/// Deletes the Smart Preview for `original_path` if present.
/// Returns `Ok(true)` if a file was removed, or `Ok(false)` if none existed.
pub fn delete_smart_preview(cache_root: &Path, original_path: &Path) -> std::io::Result<bool> {
    let path = smart_preview_path(cache_root, original_path);
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(true),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err),
    }
}

/// Builds (or rebuilds) a high-quality JPEG Smart Preview for `original_path`,
/// resizing proportionally so its longest edge is at most `max_long_edge.clamp(512, 2560)`.
pub fn build_smart_preview(
    cache_root: &Path,
    original_path: &Path,
    max_long_edge: u32,
) -> Result<PathBuf, String> {
    if !original_path.is_file() {
        return Err(format!(
            "Original file does not exist: '{}'",
            original_path.display()
        ));
    }

    let max_edge = max_long_edge.clamp(512, 2560);
    let src = if rawr_decode::is_fits_file(original_path) {
        rawr_decode::decode_fits_preview(original_path, max_edge).map_err(|e| e.to_string())?
    } else {
        load_source_image(original_path)?
    };

    let resized = if src.width() > max_edge || src.height() > max_edge {
        src.resize(max_edge, max_edge, FilterType::Lanczos3)
    } else {
        src
    };

    let rgb = resized.to_rgb8();
    let mut encoded = Vec::with_capacity((rgb.width() as usize * rgb.height() as usize) / 4 + 4096);
    let mut encoder = JpegEncoder::new_with_quality(&mut encoded, SMART_PREVIEW_JPEG_QUALITY);
    encoder
        .encode(
            rgb.as_raw(),
            rgb.width(),
            rgb.height(),
            ExtendedColorType::Rgb8,
        )
        .map_err(|e| format!("Failed to encode Smart Preview JPEG: {e}"))?;

    let dest = smart_preview_path(cache_root, original_path);
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| {
            format!(
                "Failed to create Smart Previews directory '{}': {e}",
                parent.display()
            )
        })?;
    }
    atomic_write(&dest, &encoded)
        .map_err(|e| format!("Failed to write Smart Preview '{}': {e}", dest.display()))?;

    Ok(dest)
}

/// Resolves the best editable path for `original_path`:
/// - `Some((original_path, false))` when the master file is online on disk.
/// - `Some((smart_preview, true))` when the master file is offline but a Smart Preview exists.
/// - `None` when neither the original nor a Smart Preview is available.
pub fn resolve_editable_path(cache_root: &Path, original_path: &Path) -> Option<(PathBuf, bool)> {
    if original_path.is_file() {
        return Some((original_path.to_path_buf(), false));
    }
    let proxy = smart_preview_path(cache_root, original_path);
    if proxy.is_file() {
        return Some((proxy, true));
    }
    None
}

/// Moves an existing Smart Preview when its source photo is renamed or moved on disk.
pub(crate) fn relocate_smart_preview(cache_root: &Path, old_original: &Path, new_original: &Path) {
    let old_proxy = smart_preview_path(cache_root, old_original);
    if !old_proxy.is_file() {
        return;
    }
    let new_proxy = smart_preview_path(cache_root, new_original);
    if old_proxy == new_proxy {
        return;
    }
    if let Some(parent) = new_proxy.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Err(error) = rawr_platform::move_file_no_clobber(&old_proxy, &new_proxy) {
        tracing::warn!(%error,source=%old_proxy.display(),destination=%new_proxy.display(),"Smart Preview relocation failed");
    }
}

fn load_source_image(original_path: &Path) -> Result<DynamicImage, String> {
    if is_raw_file(original_path) {
        if let Some(preview) = extract_embedded_preview(original_path) {
            return Ok(preview);
        }
        let decoded = DecodeChain::default()
            .decode_path(original_path)
            .map_err(|e| {
                format!(
                    "Failed to decode RAW '{}' for Smart Preview: {e}",
                    original_path.display()
                )
            })?;
        return Ok(decoded_image_to_dynamic(&decoded));
    }

    match image::open(original_path) {
        Ok(img) => Ok(img),
        Err(img_err) => DecodeChain::default()
            .decode_path(original_path)
            .map(|decoded| decoded_image_to_dynamic(&decoded))
            .map_err(|decode_err| {
                format!(
                    "Failed to open '{}' for Smart Preview ({img_err}; fallback: {decode_err})",
                    original_path.display()
                )
            }),
    }
}

fn decoded_image_to_dynamic(decoded: &DecodedImage) -> DynamicImage {
    let w = decoded.width;
    let h = decoded.height;
    let mut rgb = RgbImage::new(w, h);
    let out = rgb.as_mut();

    match &decoded.pixels {
        DecodedPixels::LinearRec2020F16 { rgba_f16 } => {
            for (i, px) in out.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let base = i * 4;
                if base + 2 < rgba_f16.len() {
                    let r = f16_bits_to_f32(rgba_f16[base]);
                    let g = f16_bits_to_f32(rgba_f16[base + 1]);
                    let b = f16_bits_to_f32(rgba_f16[base + 2]);
                    let (sr, sg, sb) = rec2020_to_srgb_u8(r, g, b);
                    px[0] = sr;
                    px[1] = sg;
                    px[2] = sb;
                }
            }
        }
        DecodedPixels::RawMosaic {
            samples,
            cfa,
            black_level,
            white_level,
            wb_coeffs,
            cam_to_rec2020,
        } => {
            let wu = w as usize;
            let hu = h as usize;
            let norm_sample = |x: usize, y: usize| -> (u8, f32) {
                let c = cfa.color_at(x, y).min(2);
                let raw = f32::from(samples[y * wu + x]);
                let blk = black_level[c as usize];
                let wht = (white_level[c as usize] - blk).max(1.0);
                let val = ((raw - blk) / wht).clamp(0.0, 1.0) * wb_coeffs[c as usize];
                (c, val)
            };

            for y in 0..hu {
                for x in 0..wu {
                    let mut sums = [0.0f32; 3];
                    let mut counts = [0u32; 3];
                    let y0 = y.saturating_sub(1);
                    let y1 = (y + 1).min(hu - 1);
                    let x0 = x.saturating_sub(1);
                    let x1 = (x + 1).min(wu - 1);
                    for ny in y0..=y1 {
                        for nx in x0..=x1 {
                            let (c, v) = norm_sample(nx, ny);
                            sums[c as usize] += v;
                            counts[c as usize] += 1;
                        }
                    }
                    let cam = [
                        if counts[0] > 0 {
                            sums[0] / counts[0] as f32
                        } else {
                            0.0
                        },
                        if counts[1] > 0 {
                            sums[1] / counts[1] as f32
                        } else {
                            0.0
                        },
                        if counts[2] > 0 {
                            sums[2] / counts[2] as f32
                        } else {
                            0.0
                        },
                    ];
                    let rec = cam_to_rec2020.mul_vec(cam);
                    let (sr, sg, sb) = rec2020_to_srgb_u8(rec[0], rec[1], rec[2]);
                    let idx = (y * wu + x) * 3;
                    out[idx] = sr;
                    out[idx + 1] = sg;
                    out[idx + 2] = sb;
                }
            }
        }
    }

    DynamicImage::ImageRgb8(rgb)
}

fn rec2020_to_srgb_u8(r: f32, g: f32, b: f32) -> (u8, u8, u8) {
    // Standard linear Rec.2020 (D65) -> linear sRGB (D65) 3x3 matrix.
    let lr = 1.660_491 * r - 0.587_641 * g - 0.072_850 * b;
    let lg = -0.124_550 * r + 1.132_9 * g - 0.008_349 * b;
    let lb = -0.018_151 * r - 0.100_579 * g + 1.118_73 * b;
    (
        linear_to_srgb_u8(lr),
        linear_to_srgb_u8(lg),
        linear_to_srgb_u8(lb),
    )
}

fn linear_to_srgb_u8(v: f32) -> u8 {
    let c = v.clamp(0.0, 1.0);
    let srgb = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (srgb.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Converts IEEE-754 binary16 bits into `f32`.
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal half float
        let val = (frac as f32) * 2.0f32.powi(-24);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (frac << 13));
    }
    let f32_exp = (exp + 112) << 23;
    f32::from_bits(sign | f32_exp | (frac << 13))
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = FNV1A_64_OFFSET;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_64_PRIME);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_preview_build_resize_offline_resolve_and_delete() {
        let root =
            std::env::temp_dir().join(format!("rawr_smart_preview_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let photos = root.join("drive_a");
        let cache = root.join("cache");
        std::fs::create_dir_all(&photos).unwrap();

        let original = photos.join("LANDSCAPE_01.png");
        image::RgbImage::from_pixel(1600, 800, image::Rgb([40, 120, 200]))
            .save(&original)
            .unwrap();

        // Deterministic FNV-1a path inside cache_root/smart_previews/<16hex>.jpg
        let p1 = smart_preview_path(&cache, &original);
        let p2 = smart_preview_path(&cache, &original);
        assert_eq!(p1, p2);
        assert_eq!(
            p1.parent().and_then(|p| p.file_name()).unwrap(),
            "smart_previews"
        );
        assert_eq!(p1.extension().unwrap(), "jpg");
        assert!(!has_smart_preview(&cache, &original));

        // While online before building preview, resolve returns original (is_proxy = false).
        assert_eq!(
            resolve_editable_path(&cache, &original),
            Some((original.clone(), false))
        );

        // Build Smart Preview resized to 800px long edge preserving 2:1 aspect ratio.
        let built = build_smart_preview(&cache, &original, 800).unwrap();
        assert_eq!(built, p1);
        assert!(has_smart_preview(&cache, &original));

        let decoded_proxy = image::open(&built).unwrap();
        assert_eq!(decoded_proxy.width(), 800);
        assert_eq!(decoded_proxy.height(), 400);

        // Clamp lower bound to 512 when smaller max_long_edge is requested.
        let built_clamped = build_smart_preview(&cache, &original, 100).unwrap();
        let decoded_clamped = image::open(&built_clamped).unwrap();
        assert_eq!(decoded_clamped.width(), 512);
        assert_eq!(decoded_clamped.height(), 256);

        // Online still prefers original.
        assert_eq!(
            resolve_editable_path(&cache, &original),
            Some((original.clone(), false))
        );

        // Simulate external drive disconnect (delete original): offline Smart Preview takes over!
        std::fs::remove_file(&original).unwrap();
        assert_eq!(
            resolve_editable_path(&cache, &original),
            Some((built.clone(), true))
        );

        // Delete Smart Preview: now unresolvable.
        assert!(delete_smart_preview(&cache, &original).unwrap());
        assert!(!delete_smart_preview(&cache, &original).unwrap());
        assert!(!has_smart_preview(&cache, &original));
        assert_eq!(resolve_editable_path(&cache, &original), None);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(any(target_os = "windows", target_os = "macos"))]
    #[test]
    fn smart_preview_path_normalizes_case_and_separators() {
        let cache = Path::new("/tmp/cache");
        let a = smart_preview_path(cache, Path::new(r"C:\Shoots\Tokyo\IMG_0001.ARW"));
        let b = smart_preview_path(cache, Path::new("c:/shoots/tokyo/img_0001.arw"));
        assert_eq!(a, b);
    }
}
