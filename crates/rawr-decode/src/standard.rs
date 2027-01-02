//! Standard RGB image decoder backend (`image-rs`) converting sRGB images to Linear Rec.2020.

use crate::exif_meta::populate_exif_fallback;
use crate::{
    DecodeError, DecodedImage, DecodedPixels, MAX_DECODE_PIXELS, RawDecoder, STANDARD_EXTENSIONS,
};
use half::f16;
use rawr_color::{SRGB_TO_REC2020, srgb_to_linear};
use rawr_core::{CfaPattern, PhotoMetadata};
use rayon::prelude::*;
use std::path::Path;
use std::time::Instant;

/// Maximum single image dimension permitted by `image::Limits` (65,536 px).
const MAX_DECODE_DIMENSION: u32 = 65_536;
/// Maximum allocation permitted inside `image-rs` decoders (4 GiB, enough for 250 MP RGBA32F).
const MAX_DECODE_ALLOC_BYTES: u64 = (MAX_DECODE_PIXELS as u64) * 16;

/// Standard RGB image decoder (JPEG, PNG, 8/16-bit TIFF, WebP) converted to Linear Rec.2020.
pub struct StandardImageBackend;

impl RawDecoder for StandardImageBackend {
    fn name(&self) -> &'static str {
        "image-rs (standard)"
    }

    fn can_decode(&self, path: &Path) -> bool {
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            return false;
        };
        STANDARD_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str())
            && !crate::is_fits_file(path)
    }

    fn decode(&self, path: &Path) -> Result<DecodedImage, DecodeError> {
        let start = Instant::now();

        let mut probe_limits = image::Limits::default();
        probe_limits.max_image_width = Some(MAX_DECODE_DIMENSION);
        probe_limits.max_image_height = Some(MAX_DECODE_DIMENSION);
        probe_limits.max_alloc = Some(MAX_DECODE_ALLOC_BYTES);

        let mut probe_reader = image::ImageReader::open(path)?.with_guessed_format()?;
        probe_reader.limits(probe_limits.clone());
        let (probed_w, probed_h) = probe_reader.into_dimensions()?;

        let probed_pixels = (probed_w as usize)
            .checked_mul(probed_h as usize)
            .ok_or_else(|| DecodeError::RawDecode {
                backend: self.name(),
                message: "image dimensions overflow".to_owned(),
            })?;
        if probed_w == 0 || probed_h == 0 || probed_pixels == 0 {
            return Err(DecodeError::RawDecode {
                backend: self.name(),
                message: "image has zero pixels".to_owned(),
            });
        }
        if probed_pixels > MAX_DECODE_PIXELS {
            return Err(DecodeError::RawDecode {
                backend: self.name(),
                message: format!(
                    "image dimensions {probed_w}x{probed_h} ({probed_pixels} pixels) exceed maximum supported {MAX_DECODE_PIXELS} pixels"
                ),
            });
        }

        let mut decode_limits = probe_limits;
        decode_limits.max_image_width = Some(probed_w);
        decode_limits.max_image_height = Some(probed_h);

        let mut decode_reader = image::ImageReader::open(path)?.with_guessed_format()?;
        decode_reader.limits(decode_limits);
        let dyn_img = decode_reader.decode()?;
        let rgb_f32 = dyn_img.to_rgb32f();
        let (width, height) = rgb_f32.dimensions();
        let src = rgb_f32.as_raw();

        let pixel_count = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| DecodeError::RawDecode {
                backend: self.name(),
                message: "image dimensions overflow".to_owned(),
            })?;
        if pixel_count == 0 {
            return Err(DecodeError::RawDecode {
                backend: self.name(),
                message: "image has zero pixels".to_owned(),
            });
        }
        if pixel_count > MAX_DECODE_PIXELS {
            return Err(DecodeError::RawDecode {
                backend: self.name(),
                message: format!(
                    "image dimensions {width}x{height} ({pixel_count} pixels) exceed maximum supported {MAX_DECODE_PIXELS} pixels"
                ),
            });
        }
        let rgba_len = pixel_count
            .checked_mul(4)
            .ok_or_else(|| DecodeError::RawDecode {
                backend: self.name(),
                message: "image RGBA buffer size overflow".to_owned(),
            })?;
        let expected_src_len =
            pixel_count
                .checked_mul(3)
                .ok_or_else(|| DecodeError::RawDecode {
                    backend: self.name(),
                    message: "image RGB buffer size overflow".to_owned(),
                })?;
        if src.len() < expected_src_len {
            return Err(DecodeError::RawDecode {
                backend: self.name(),
                message: format!(
                    "truncated RGB buffer: got {} floats, expected at least {expected_src_len}",
                    src.len()
                ),
            });
        }

        let mut rgba_f16 = vec![0u16; rgba_len];
        let one_f16 = f16::from_f32(1.0).to_bits();

        // Convert sRGB-encoded pixels -> Linear sRGB -> Linear Rec.2020 in parallel.
        rgba_f16
            .par_chunks_exact_mut(4)
            .enumerate()
            .for_each(|(i, dst)| {
                let s = i * 3;
                let lin_srgb = [
                    srgb_to_linear(src[s]),
                    srgb_to_linear(src[s + 1]),
                    srgb_to_linear(src[s + 2]),
                ];
                let rec = SRGB_TO_REC2020.mul_vec(lin_srgb);
                dst[0] = f16::from_f32(rec[0].max(0.0)).to_bits();
                dst[1] = f16::from_f32(rec[1].max(0.0)).to_bits();
                dst[2] = f16::from_f32(rec[2].max(0.0)).to_bits();
                dst[3] = one_f16;
            });

        let mut metadata = PhotoMetadata {
            path: Some(path.to_path_buf()),
            display_name: path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "Untitled".to_owned()),
            make: "Standard Image".to_owned(),
            model: path
                .extension()
                .map(|e| e.to_string_lossy().to_ascii_uppercase())
                .unwrap_or_default(),
            width,
            height,
            bit_depth: 8,
            cfa_label: CfaPattern::LinearRgb.label().to_owned(),
            decoder_backend: self.name().to_owned(),
            decode_ms: start.elapsed().as_secs_f32() * 1000.0,
            ..Default::default()
        };

        populate_exif_fallback(path, &mut metadata);

        Ok(DecodedImage {
            width,
            height,
            pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
            metadata,
        })
    }
}
