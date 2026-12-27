//! Pure-Rust RAW decoding backend powered by `rawler` and embedded preview extraction.

use crate::embedded_optics;
use crate::exif_meta::{
    finalize_sensor_crop_factor, populate_extra_optics_exif, rawler_capture_date,
    rawler_capture_timestamp_unix, rawler_gps_coords,
};
use crate::{DecodeError, DecodedImage, DecodedPixels, MAX_DECODE_PIXELS, RawDecoder, is_raw_file};
use half::f16;
use rawler::decoders::{Decoder, RawDecodeParams, RawMetadata};
use rawler::imgop::xyz::Illuminant;
use rawler::rawimage::{RawImage, RawImageData, RawPhotometricInterpretation};
use rawler::rawsource::RawSource;
use rawr_color::{Mat3, SRGB_TO_REC2020, camera_to_rec2020_from_xyz_d50};
use rawr_core::{CfaPattern, Orientation, PhotoMetadata};
use rayon::prelude::*;
use std::path::Path;
use std::time::Instant;
use tracing::{debug, info};

/// Pure-Rust RAW decoder powered by `rawler` (modern mirrorless + legacy DSLR + medium format).
pub struct RawlerBackend;

impl RawDecoder for RawlerBackend {
    fn name(&self) -> &'static str {
        "rawler (pure Rust)"
    }

    fn can_decode(&self, path: &Path) -> bool {
        is_raw_file(path)
    }

    fn decode(&self, path: &Path) -> Result<DecodedImage, DecodeError> {
        let start = Instant::now();
        let raw_source = RawSource::new(path).map_err(|e| DecodeError::RawDecode {
            backend: self.name(),
            message: e.to_string(),
        })?;
        let decoder = rawler::get_decoder(&raw_source).map_err(|e| DecodeError::RawDecode {
            backend: self.name(),
            message: e.to_string(),
        })?;

        let params = RawDecodeParams::default();
        let raw_meta = decoder.raw_metadata(&raw_source, &params).ok();
        let raw_image = decoder
            .raw_image(&raw_source, &params, false)
            .map_err(|e| DecodeError::RawDecode {
                backend: self.name(),
                message: e.to_string(),
            })?;

        let mut decoded = convert_rawler_image(
            raw_image,
            raw_meta.as_ref(),
            decoder.as_ref(),
            &raw_source,
            path,
            self.name(),
        )?;
        decoded.metadata.decode_ms = start.elapsed().as_secs_f32() * 1000.0;
        info!(
            "Decoded RAW {} ({}x{}, {}) via {} in {:.1} ms",
            decoded.metadata.display_name,
            decoded.width,
            decoded.height,
            decoded.metadata.cfa_label,
            decoded.metadata.decoder_backend,
            decoded.metadata.decode_ms
        );
        Ok(decoded)
    }
}

/// Fast embedded JPEG preview extraction without decoding the full RAW sensor buffer.
/// Foundation for Phase 1's sub-15 ms culling workflow.
pub fn extract_embedded_preview(path: &Path) -> Option<image::DynamicImage> {
    let raw_source = RawSource::new(path).ok()?;
    let decoder = rawler::get_decoder(&raw_source).ok()?;
    let params = RawDecodeParams::default();

    if let Ok(Some(img)) = decoder.preview_image(&raw_source, &params) {
        return Some(img);
    }
    if let Ok(Some(img)) = decoder.full_image(&raw_source, &params) {
        return Some(img);
    }
    if let Ok(Some(img)) = decoder.thumbnail_image(&raw_source, &params) {
        return Some(img);
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_raw_crop_bounds(
    backend_name: &'static str,
    raw_width: usize,
    raw_height: usize,
    crop_x: usize,
    crop_y: usize,
    crop_w: usize,
    crop_h: usize,
    cpp: usize,
    data_len: usize,
) -> Result<usize, DecodeError> {
    let raw_err = |message: String| DecodeError::RawDecode {
        backend: backend_name,
        message,
    };

    if raw_width == 0 || raw_height == 0 || crop_w == 0 || crop_h == 0 || cpp == 0 {
        return Err(raw_err(format!(
            "invalid RAW dimensions: raw={raw_width}x{raw_height}, crop=({crop_x},{crop_y},{crop_w}x{crop_h}), cpp={cpp}"
        )));
    }

    let pixel_count = crop_w
        .checked_mul(crop_h)
        .ok_or_else(|| raw_err("RAW crop dimensions overflow".to_owned()))?;
    if pixel_count > MAX_DECODE_PIXELS {
        return Err(raw_err(format!(
            "RAW image ({crop_w}x{crop_h} = {pixel_count} pixels) exceeds maximum supported {MAX_DECODE_PIXELS} pixels"
        )));
    }

    let last_row = crop_y
        .checked_add(crop_h - 1)
        .ok_or_else(|| raw_err("RAW crop Y offset overflow".to_owned()))?;
    let required_pixels = last_row
        .checked_mul(raw_width)
        .and_then(|v| v.checked_add(crop_x))
        .and_then(|v| v.checked_add(crop_w))
        .ok_or_else(|| raw_err("RAW buffer offset overflow".to_owned()))?;
    let required_samples = required_pixels
        .checked_mul(cpp)
        .ok_or_else(|| raw_err("RAW sample buffer size overflow".to_owned()))?;

    if data_len < required_samples {
        return Err(raw_err(format!(
            "truncated RAW buffer: got {data_len} samples, need at least {required_samples}"
        )));
    }

    Ok(pixel_count)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn convert_linear_raw_to_rgba_f16(
    backend_name: &'static str,
    src_f32: &[f32],
    raw_width: usize,
    raw_height: usize,
    cpp: usize,
    crop_x: usize,
    crop_y: usize,
    crop_w: usize,
    crop_h: usize,
    bl: &[f32],
    wl: &[f32],
    wb_coeffs: [f32; 4],
    cam_to_rec2020: Mat3,
) -> Result<Vec<u16>, DecodeError> {
    let pixel_count = validate_raw_crop_bounds(
        backend_name,
        raw_width,
        raw_height,
        crop_x,
        crop_y,
        crop_w,
        crop_h,
        cpp,
        src_f32.len(),
    )?;
    let rgba_len = pixel_count
        .checked_mul(4)
        .ok_or_else(|| DecodeError::RawDecode {
            backend: backend_name,
            message: "RAW RGBA buffer size overflow".to_owned(),
        })?;
    let row_stride = crop_w
        .checked_mul(4)
        .ok_or_else(|| DecodeError::RawDecode {
            backend: backend_name,
            message: "RAW row stride overflow".to_owned(),
        })?;

    let one_f16 = f16::from_f32(1.0).to_bits();
    let mut rgba_f16 = vec![0u16; rgba_len];
    rgba_f16
        .par_chunks_exact_mut(row_stride)
        .enumerate()
        .for_each(|(row, dst_row)| {
            let sy = crop_y + row;
            for col in 0..crop_w {
                let sx = crop_x + col;
                let base = (sy * raw_width + sx) * cpp;
                let mut rgb = [0.0f32; 3];
                for c in 0..3 {
                    let ch_idx = c.min(cpp - 1);
                    let raw_v = src_f32.get(base + ch_idx).copied().unwrap_or(0.0);
                    let b = bl
                        .get(ch_idx)
                        .copied()
                        .or_else(|| bl.first().copied())
                        .unwrap_or(0.0);
                    let w = wl
                        .get(ch_idx)
                        .copied()
                        .or_else(|| wl.first().copied())
                        .unwrap_or(65535.0)
                        .max(b + 1.0);
                    rgb[c] = ((raw_v - b) / (w - b)).max(0.0) * wb_coeffs[c];
                }
                let rec = cam_to_rec2020.mul_vec(rgb);
                let d = col * 4;
                dst_row[d] = f16::from_f32(rec[0].max(0.0)).to_bits();
                dst_row[d + 1] = f16::from_f32(rec[1].max(0.0)).to_bits();
                dst_row[d + 2] = f16::from_f32(rec[2].max(0.0)).to_bits();
                dst_row[d + 3] = one_f16;
            }
        });

    Ok(rgba_f16)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn extract_mosaic_crop_samples(
    backend_name: &'static str,
    data: &RawImageData,
    raw_width: usize,
    raw_height: usize,
    crop_x: usize,
    crop_y: usize,
    crop_w: usize,
    crop_h: usize,
    white_level: [f32; 4],
) -> Result<Vec<u16>, DecodeError> {
    let data_len = match data {
        RawImageData::Integer(src) => src.len(),
        RawImageData::Float(src) => src.len(),
    };
    let pixel_count = validate_raw_crop_bounds(
        backend_name,
        raw_width,
        raw_height,
        crop_x,
        crop_y,
        crop_w,
        crop_h,
        1,
        data_len,
    )?;

    let mut samples = vec![0u16; pixel_count];
    match data {
        RawImageData::Integer(src) => {
            samples
                .par_chunks_exact_mut(crop_w)
                .enumerate()
                .for_each(|(row, dst_row)| {
                    let sy = crop_y + row;
                    let src_start = sy * raw_width + crop_x;
                    dst_row.copy_from_slice(&src[src_start..src_start + crop_w]);
                });
        }
        RawImageData::Float(src) => {
            // Scale float DNG mosaic into 16-bit unsigned integer while adjusting levels.
            let max_wl = white_level.iter().copied().fold(1.0f32, f32::max).max(1.0);
            let scale = if max_wl <= 1.5 { 65535.0 } else { 1.0 };
            samples
                .par_chunks_exact_mut(crop_w)
                .enumerate()
                .for_each(|(row, dst_row)| {
                    let sy = crop_y + row;
                    let src_start = sy * raw_width + crop_x;
                    for col in 0..crop_w {
                        let v = (src[src_start + col] * scale).clamp(0.0, 65535.0);
                        dst_row[col] = v as u16;
                    }
                });
        }
    }

    Ok(samples)
}

fn convert_rawler_image(
    raw: RawImage,
    raw_meta: Option<&RawMetadata>,
    decoder: &dyn Decoder,
    raw_source: &RawSource,
    path: &Path,
    backend_name: &'static str,
) -> Result<DecodedImage, DecodeError> {
    let cam_to_rec2020 = extract_camera_to_rec2020(&raw);
    let wb_coeffs = normalize_wb_coeffs(raw.wb_coeffs);
    let black_level = extract_channel_black_level(&raw);
    let white_level = extract_channel_white_level(&raw);

    let mut metadata = build_photo_metadata(&raw, raw_meta, path, backend_name);
    populate_extra_optics_exif(path, &mut metadata);

    // Handle already-demosaiced 3-channel RAWs (Apple ProRAW Linear DNG, Leica M Monochrom, sRAW).
    if raw.cpp >= 3 || matches!(raw.photometric, RawPhotometricInterpretation::LinearRaw) {
        let (crop_x, crop_y, crop_w, crop_h) = resolve_crop_rect(&raw, 1);
        let cpp = raw.cpp.max(1);
        let raw_data_len = match &raw.data {
            RawImageData::Integer(src) => src.len(),
            RawImageData::Float(src) => src.len(),
        };
        validate_raw_crop_bounds(
            backend_name,
            raw.width,
            raw.height,
            crop_x,
            crop_y,
            crop_w,
            crop_h,
            cpp,
            raw_data_len,
        )?;

        let src_f32 = raw.data.as_f32();
        let bl = raw.blacklevel.as_vec();
        let wl = raw.whitelevel.as_vec();
        let rgba_f16 = convert_linear_raw_to_rgba_f16(
            backend_name,
            &src_f32,
            raw.width,
            raw.height,
            cpp,
            crop_x,
            crop_y,
            crop_w,
            crop_h,
            &bl,
            &wl,
            wb_coeffs,
            cam_to_rec2020,
        )?;

        metadata.width = crop_w as u32;
        metadata.height = crop_h as u32;
        metadata.cfa_label = CfaPattern::LinearRgb.label().to_owned();
        metadata.embedded_optics = embedded_optics::extract_embedded_optics(
            decoder,
            raw_source,
            crop_w as u32,
            crop_h as u32,
        );
        finalize_sensor_crop_factor(&mut metadata);

        return Ok(DecodedImage {
            width: crop_w as u32,
            height: crop_h as u32,
            pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
            metadata,
        });
    }

    // Mosaic CFA sensor (Bayer 2x2 or Fujifilm X-Trans 6x6).
    let (cfa_raw, cfa_period) = extract_cfa_pattern(&raw);
    let (crop_x, crop_y, crop_w, crop_h) = resolve_crop_rect(&raw, cfa_period);
    let cfa = shift_cfa(&cfa_raw, crop_x, crop_y);

    let samples = extract_mosaic_crop_samples(
        backend_name,
        &raw.data,
        raw.width,
        raw.height,
        crop_x,
        crop_y,
        crop_w,
        crop_h,
        white_level,
    )?;

    // Adjust float-scaled levels if RawImageData::Float was normalized to [0, 1].
    let (final_bl, final_wl) = match &raw.data {
        RawImageData::Float(_) => {
            let max_wl = white_level.iter().copied().fold(0.0f32, f32::max);
            if max_wl <= 1.5 {
                (
                    black_level.map(|v| v * 65535.0),
                    white_level.map(|v| (v * 65535.0).max(1.0)),
                )
            } else {
                (black_level, white_level)
            }
        }
        RawImageData::Integer(_) => (black_level, white_level),
    };

    metadata.width = crop_w as u32;
    metadata.height = crop_h as u32;
    metadata.cfa_label = cfa.label().to_owned();
    metadata.embedded_optics =
        embedded_optics::extract_embedded_optics(decoder, raw_source, crop_w as u32, crop_h as u32);
    finalize_sensor_crop_factor(&mut metadata);

    debug!(
        "RAW params: wb={wb_coeffs:?}, bl={final_bl:?}, wl={final_wl:?}, crop=({crop_x},{crop_y},{crop_w}x{crop_h})"
    );

    Ok(DecodedImage {
        width: crop_w as u32,
        height: crop_h as u32,
        pixels: DecodedPixels::RawMosaic {
            samples,
            cfa,
            black_level: final_bl,
            white_level: final_wl,
            wb_coeffs,
            cam_to_rec2020,
        },
        metadata,
    })
}

fn extract_cfa_pattern(raw: &RawImage) -> (CfaPattern, usize) {
    let raw_cfa = match &raw.photometric {
        RawPhotometricInterpretation::Cfa(cfg) => &cfg.cfa,
        _ => &raw.camera.cfa,
    };

    if raw_cfa.width == 6 && raw_cfa.height == 6 {
        let mut pat = Vec::with_capacity(36);
        for y in 0..6 {
            for x in 0..6 {
                pat.push((raw_cfa.color_at(y, x) as u8).min(2));
            }
        }
        (CfaPattern::XTrans6x6(pat), 6)
    } else if raw_cfa.width == 2 && raw_cfa.height == 2 {
        let pat = [
            (raw_cfa.color_at(0, 0) as u8).min(2),
            (raw_cfa.color_at(0, 1) as u8).min(2),
            (raw_cfa.color_at(1, 0) as u8).min(2),
            (raw_cfa.color_at(1, 1) as u8).min(2),
        ];
        (CfaPattern::Bayer2x2(pat), 2)
    } else {
        (CfaPattern::RGGB, 2)
    }
}

fn shift_cfa(cfa: &CfaPattern, dx: usize, dy: usize) -> CfaPattern {
    match cfa {
        CfaPattern::Bayer2x2(p) => {
            let mut out = [0u8; 4];
            for y in 0..2 {
                for x in 0..2 {
                    out[y * 2 + x] = p[((y + dy) & 1) * 2 + ((x + dx) & 1)];
                }
            }
            CfaPattern::Bayer2x2(out)
        }
        CfaPattern::XTrans6x6(p) if p.len() == 36 => {
            let mut out = vec![0u8; 36];
            for y in 0..6 {
                for x in 0..6 {
                    out[y * 6 + x] = p[((y + dy) % 6) * 6 + ((x + dx) % 6)];
                }
            }
            CfaPattern::XTrans6x6(out)
        }
        other => other.clone(),
    }
}

fn resolve_crop_rect(raw: &RawImage, align: usize) -> (usize, usize, usize, usize) {
    let rect = raw.crop_area.or(raw.active_area);
    let align = align.max(1);
    let (mut x, mut y, mut w, mut h) = match rect {
        Some(r) if r.d.w > 0 && r.d.h > 0 => (r.p.x, r.p.y, r.d.w, r.d.h),
        _ => (0, 0, raw.width, raw.height),
    };
    // Align origin upward to a multiple of CFA period to preserve exact Bayer/X-Trans phase.
    let rem_x = x % align;
    if rem_x != 0 {
        let delta = align - rem_x;
        x = (x + delta).min(raw.width);
        w = w.saturating_sub(delta);
    }
    let rem_y = y % align;
    if rem_y != 0 {
        let delta = align - rem_y;
        y = (y + delta).min(raw.height);
        h = h.saturating_sub(delta);
    }
    w = w.min(raw.width.saturating_sub(x));
    h = h.min(raw.height.saturating_sub(y));
    // Floor dimensions to even multiples so downstream shaders stay cleanly aligned.
    w = (w / align) * align;
    h = (h / align) * align;
    if w == 0 || h == 0 {
        (0, 0, raw.width, raw.height)
    } else {
        (x, y, w, h)
    }
}

fn extract_camera_to_rec2020(raw: &RawImage) -> Mat3 {
    // Prefer D65 or D50 color matrix from `raw.color_matrix`, falling back to `raw.xyz_to_cam`.
    let preferred_flat = raw
        .color_matrix
        .get(&Illuminant::D65)
        .or_else(|| raw.color_matrix.get(&Illuminant::D50))
        .or_else(|| raw.color_matrix.values().next());

    if let Some(flat) = preferred_flat
        && flat.len() >= 9
    {
        let m = [
            [flat[0], flat[1], flat[2]],
            [flat[3], flat[4], flat[5]],
            [flat[6], flat[7], flat[8]],
        ];
        if Mat3(m).determinant().abs() > 1e-6 {
            return camera_to_rec2020_from_xyz_d50(m);
        }
    }

    let legacy = [raw.xyz_to_cam[0], raw.xyz_to_cam[1], raw.xyz_to_cam[2]];
    if Mat3(legacy).determinant().abs() > 1e-6 {
        camera_to_rec2020_from_xyz_d50(legacy)
    } else {
        SRGB_TO_REC2020
    }
}

fn normalize_wb_coeffs(wb: [f32; 4]) -> [f32; 4] {
    if !wb[0].is_finite() || !wb[1].is_finite() || !wb[2].is_finite() || wb[1] <= 1e-5 {
        return [1.0, 1.0, 1.0, 1.0];
    }
    let g = if wb[3].is_finite() && wb[3] > 1e-5 {
        0.5 * (wb[1] + wb[3])
    } else {
        wb[1]
    };
    let r = (wb[0] / g).clamp(0.25, 8.0);
    let b = (wb[2] / g).clamp(0.25, 8.0);
    [r, 1.0, b, 1.0]
}

fn extract_channel_black_level(raw: &RawImage) -> [f32; 4] {
    let arr = raw.blacklevel.as_bayer_array();
    // Map Bayer 2x2 black levels into RGB averages if 4-channel, otherwise uniform.
    let cfa = match &raw.photometric {
        RawPhotometricInterpretation::Cfa(cfg) => &cfg.cfa,
        _ => &raw.camera.cfa,
    };
    if cfa.width == 2 && cfa.height == 2 && raw.blacklevel.levels.len() == 4 {
        let mut sums = [0.0f32; 3];
        let mut counts = [0.0f32; 3];
        for (i, &val) in arr.iter().enumerate() {
            let col = (cfa.color_at(i / 2, i % 2)).min(2);
            sums[col] += val;
            counts[col] += 1.0;
        }
        [
            sums[0] / counts[0].max(1.0),
            sums[1] / counts[1].max(1.0),
            sums[2] / counts[2].max(1.0),
            sums[1] / counts[1].max(1.0),
        ]
    } else {
        let avg = arr.iter().sum::<f32>() * 0.25;
        [avg, avg, avg, avg]
    }
}

fn extract_channel_white_level(raw: &RawImage) -> [f32; 4] {
    let arr = raw.whitelevel.as_bayer_array();
    let fallback = ((1u32 << raw.bps.clamp(8, 16)) - 1) as f32;
    let valid = arr.map(|v| if v > 1.0 { v } else { fallback });
    [valid[0], valid[1], valid[2], valid[3]]
}

fn build_photo_metadata(
    raw: &RawImage,
    raw_meta: Option<&RawMetadata>,
    path: &Path,
    backend_name: &'static str,
) -> PhotoMetadata {
    let mut meta = PhotoMetadata {
        path: Some(path.to_path_buf()),
        display_name: path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "Untitled.RAW".to_owned()),
        make: if raw.clean_make.is_empty() {
            raw.make.clone()
        } else {
            raw.clean_make.clone()
        },
        model: if raw.clean_model.is_empty() {
            raw.model.clone()
        } else {
            raw.clean_model.clone()
        },
        raw_make: (!raw.make.is_empty()).then(|| raw.make.clone()),
        raw_model: (!raw.model.is_empty()).then(|| raw.model.clone()),
        width: raw.width as u32,
        height: raw.height as u32,
        bit_depth: raw.bps.clamp(8, 16) as u8,
        is_raw: true,
        orientation: map_rawler_orientation(raw.orientation),
        decoder_backend: backend_name.to_owned(),
        ..Default::default()
    };

    if let Some(rm) = raw_meta {
        let exif = &rm.exif;
        meta.lens = rm
            .lens
            .as_ref()
            .map(|l| l.lens_name.clone())
            .or_else(|| exif.lens_model.clone());
        meta.lens_make = rm
            .lens
            .as_ref()
            .map(|l| l.lens_make.clone())
            .filter(|s| !s.is_empty())
            .or_else(|| exif.lens_make.clone());
        meta.lens_mount = rm
            .lens
            .as_ref()
            .map(|l| l.mount.clone())
            .filter(|s| !s.is_empty());
        meta.lens_spec = rm
            .lens
            .as_ref()
            .map(|l| {
                [
                    l.focal_range[0].as_f32(),
                    l.focal_range[1].as_f32(),
                    l.aperture_range[0].as_f32(),
                    l.aperture_range[1].as_f32(),
                ]
            })
            .or_else(|| {
                exif.lens_spec.map(|sp| {
                    [
                        sp[0].as_f32(),
                        sp[1].as_f32(),
                        sp[2].as_f32(),
                        sp[3].as_f32(),
                    ]
                })
            });
        meta.iso = exif
            .iso_speed
            .or(exif.recommended_exposure_index)
            .or_else(|| exif.iso_speed_ratings.map(u32::from));
        meta.aperture = exif.fnumber.map(|r| r.as_f32());
        meta.focal_length_mm = exif.focal_length.map(|r| r.as_f32());
        meta.subject_distance_m = exif
            .subject_distance
            .map(|r| r.as_f32())
            .filter(|&v| v.is_finite() && v > 0.0 && v < 10_000.0);
        meta.capture_date = rawler_capture_date(rm);
        meta.capture_timestamp_unix = rawler_capture_timestamp_unix(rm);
        let (gps_lat, gps_lon) = rawler_gps_coords(rm);
        meta.gps_lat = gps_lat;
        meta.gps_lon = gps_lon;
        if let Some(ori) = exif.orientation {
            meta.orientation = Orientation::from_exif_u16(ori);
        }
    }

    meta
}

fn map_rawler_orientation(ori: rawler::Orientation) -> Orientation {
    match ori {
        rawler::Orientation::Rotate90 => Orientation::Rotate90Cw,
        rawler::Orientation::Rotate180 => Orientation::Rotate180,
        rawler::Orientation::Rotate270 => Orientation::Rotate270Cw,
        _ => Orientation::Normal,
    }
}
