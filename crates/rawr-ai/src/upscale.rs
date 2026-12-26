//! AI Super Resolution 2x upscaler (`Real-ESRGAN x2` ONNX GPU + pure-Rust Lanczos3
//! & edge-directed adaptive unsharp detail enhancement fallback).
//!
//! Converts any [`DecodedImage`] (`RawMosaic` or `LinearRec2020F16`) into scene-linear
//! Rec.2020 `f32`, upscales 2x with preserved HDR dynamic range, and outputs a
//! `LinearRec2020F16` [`DecodedImage`] with updated dimensions and `_SR2x` metadata.

use crate::denoise::{decoded_to_linear_rec2020, sanitize_f16_channel};
use crate::models::{AiError, AiModelKind, ModelManager};
use half::f16;
use rawr_core::CfaPattern;
use rawr_decode::{DecodedImage, DecodedPixels};
use rayon::prelude::*;
use std::f32::consts::PI;
use std::time::Instant;
use tracing::info;

/// Upscales a [`DecodedImage`] by exactly 2x in both width and height, returning the
/// upscaled `LinearRec2020F16` image and the active engine label.
///
/// Uses the installed `SuperResolution` ONNX model (`Real-ESRGAN x2 Compact` / `FP16`)
/// via overlapping GPU tile dispatch when available, otherwise falls back to a pure-Rust
/// anti-ringing Lanczos3 2x resampler with edge-directed adaptive detail enhancement.
pub fn super_resolution_2x(
    img: &DecodedImage,
    models: &ModelManager,
) -> Result<(DecodedImage, String), AiError> {
    let start = Instant::now();
    let w = img.width as usize;
    let h = img.height as usize;

    if w == 0 || h == 0 {
        return Err(AiError::InvalidModel(
            "Cannot upscale an image with zero width or height".to_owned(),
        ));
    }

    let out_w_u32 = img
        .width
        .checked_mul(2)
        .ok_or_else(|| AiError::Inference("Upscaled width overflows u32".to_owned()))?;
    let out_h_u32 = img
        .height
        .checked_mul(2)
        .ok_or_else(|| AiError::Inference("Upscaled height overflows u32".to_owned()))?;

    let linear = decoded_to_linear_rec2020(img);
    if linear.len() < w * h {
        return Err(AiError::Inference(
            "Decoded image pixel buffer is smaller than declared dimensions".to_owned(),
        ));
    }

    #[cfg(feature = "onnx")]
    if let Some((spec, model_path)) = models.resolve_installed(AiModelKind::SuperResolution) {
        match crate::onnx_engine::infer_super_resolution_2x(img, &linear, &spec, &model_path) {
            Ok((upscaled, label)) => return Ok((upscaled, label)),
            Err(err) => {
                tracing::warn!(
                    "ONNX Super Resolution 2x failed using {} ({err}); falling back to Lanczos3 + Edge-Adaptive SR",
                    model_path.display()
                );
            }
        }
    }

    #[cfg(not(feature = "onnx"))]
    let _ = (AiModelKind::SuperResolution, models);

    let out_w = out_w_u32 as usize;
    let out_h = out_h_u32 as usize;

    // Step 1: Separable anti-ringing Lanczos3 2x upscale in Linear Rec.2020, then release 1x source.
    let lanczos = lanczos3_upscale_2x(&linear, w, h);
    drop(linear);

    // Step 2: Fused edge-directed adaptive unsharp detail enhancement + Linear Rec.2020 f16 pack
    // (keeps peak RAM to `lanczos` + `rgba_f16` instead of 4 simultaneous buffers).
    let rgba_f16 = edge_adaptive_unsharp_to_f16(&lanczos, out_w, out_h);
    drop(lanczos);
    let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
    let engine_label = "Offline Lanczos3 + Edge-Adaptive SR 2x".to_owned();

    let metadata = build_sr_metadata(&img.metadata, out_w_u32, out_h_u32, &engine_label);

    info!(
        "Upscaled {} ({}x{} -> {}x{}) in {:.1} ms via {}",
        metadata.display_name,
        img.width,
        img.height,
        out_w_u32,
        out_h_u32,
        elapsed_ms,
        engine_label
    );

    let out_img = DecodedImage {
        width: out_w_u32,
        height: out_h_u32,
        pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
        metadata,
    };

    Ok((out_img, engine_label))
}

pub(crate) fn build_sr_metadata(
    src: &rawr_core::PhotoMetadata,
    out_w: u32,
    out_h: u32,
    engine_label: &str,
) -> rawr_core::PhotoMetadata {
    let mut metadata = src.clone();
    metadata.width = out_w;
    metadata.height = out_h;
    metadata.cfa_label = CfaPattern::LinearRgb.label().to_owned();
    if !metadata.display_name.ends_with("_SR2x") {
        if metadata.display_name.is_empty() {
            metadata.display_name = "Image_SR2x".to_owned();
        } else {
            metadata.display_name = format!("{}_SR2x", metadata.display_name);
        }
    }
    metadata.decoder_backend = if metadata.decoder_backend.is_empty() {
        engine_label.to_owned()
    } else if metadata.decoder_backend.contains(engine_label) {
        metadata.decoder_backend.clone()
    } else {
        format!("{} + {}", metadata.decoder_backend, engine_label)
    };
    metadata
}

#[inline]
fn lanczos3_weight(x: f32) -> f32 {
    let ax = x.abs();
    if ax < 1e-6 {
        1.0
    } else if ax >= 3.0 {
        0.0
    } else {
        let px = PI * ax;
        let px3 = px / 3.0;
        (px.sin() / px) * (px3.sin() / px3)
    }
}

/// Separable 2-pass Lanczos-3 2x upsampler with local-envelope anti-ringing clamp
/// so HDR highlights and dark shadows never suffer negative-lobe ringing artifacts.
fn lanczos3_upscale_2x(src: &[[f32; 3]], w: usize, h: usize) -> Vec<[f32; 3]> {
    let out_w = w * 2;
    let out_h = h * 2;

    // Pass 1: Horizontal 2x (w -> 2*w, height = h).
    let mut horiz = vec![[0.0f32; 3]; out_w * h];
    horiz
        .par_chunks_exact_mut(out_w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &src[y * w..(y + 1) * w];
            for (ox, dst) in dst_row.iter_mut().enumerate() {
                let center = (ox as f32 + 0.5) * 0.5 - 0.5;
                let base = center.floor() as isize;

                let mut accum = [0.0f32; 3];
                let mut w_sum = 0.0f32;
                let mut local_min = [f32::INFINITY; 3];
                let mut local_max = [f32::NEG_INFINITY; 3];

                for k in -2isize..=3 {
                    let sx = (base + k).clamp(0, w as isize - 1) as usize;
                    let dist = center - (base + k) as f32;
                    let wt = lanczos3_weight(dist);
                    let px = src_row[sx];
                    for c in 0..3 {
                        accum[c] += px[c] * wt;
                    }
                    w_sum += wt;
                    // Track tight 2-tap immediate neighborhood bounds for anti-ringing.
                    if k == 0 || k == 1 {
                        for c in 0..3 {
                            local_min[c] = local_min[c].min(px[c]);
                            local_max[c] = local_max[c].max(px[c]);
                        }
                    }
                }

                let inv_w = if w_sum.abs() > 1e-6 { 1.0 / w_sum } else { 1.0 };
                for c in 0..3 {
                    let v = accum[c] * inv_w;
                    // Soft anti-ringing: permit slight crispness beyond linear bounds without hard overshoot.
                    let span = (local_max[c] - local_min[c]) * 0.12;
                    let lo = (local_min[c] - span).max(0.0);
                    let hi = local_max[c] + span;
                    dst[c] = v.clamp(lo, hi);
                }
            }
        });

    // Pass 2: Vertical 2x (out_w x h -> out_w x 2*h).
    let mut out = vec![[0.0f32; 3]; out_w * out_h];
    out.par_chunks_exact_mut(out_w)
        .enumerate()
        .for_each(|(oy, dst_row)| {
            let center = (oy as f32 + 0.5) * 0.5 - 0.5;
            let base = center.floor() as isize;

            let mut taps = [(0usize, 0.0f32); 6];
            let mut w_sum = 0.0f32;
            for (idx, k) in (-2isize..=3).enumerate() {
                let sy = (base + k).clamp(0, h as isize - 1) as usize;
                let wt = lanczos3_weight(center - (base + k) as f32);
                taps[idx] = (sy * out_w, wt);
                w_sum += wt;
            }
            let inv_w = if w_sum.abs() > 1e-6 { 1.0 / w_sum } else { 1.0 };
            let r0 = taps[2].0; // k == 0
            let r1 = taps[3].0; // k == 1

            for (x, dst) in dst_row.iter_mut().enumerate() {
                let mut accum = [0.0f32; 3];
                for &(row_off, wt) in &taps {
                    let px = horiz[row_off + x];
                    accum[0] += px[0] * wt;
                    accum[1] += px[1] * wt;
                    accum[2] += px[2] * wt;
                }
                let p0 = horiz[r0 + x];
                let p1 = horiz[r1 + x];
                for c in 0..3 {
                    let lo_base = p0[c].min(p1[c]);
                    let hi_base = p0[c].max(p1[c]);
                    let span = (hi_base - lo_base) * 0.12;
                    let lo = (lo_base - span).max(0.0);
                    let hi = hi_base + span;
                    dst[c] = (accum[c] * inv_w).clamp(lo, hi);
                }
            }
        });

    out
}

/// Fused edge-directed adaptive unsharp detail enhancement and `RGBA16F` packing in Linear Rec.2020.
///
/// Boosts micro-contrast along genuine luminance edges while suppressing amplification
/// in flat noisy areas and keeping scene-linear radiance strictly non-negative and bounded,
/// packing directly into `rgba_f16` without allocating an intermediate 2x RGB `f32` buffer.
fn edge_adaptive_unsharp_to_f16(src: &[[f32; 3]], w: usize, h: usize) -> Vec<u16> {
    let mut rgba_f16 = vec![0u16; w * h * 4];
    let one_f16 = f16::from_f32(1.0).to_bits();

    rgba_f16
        .par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(h - 1);
            for x in 0..w {
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(w - 1);

                let c = src[y * w + x];
                let l = src[y * w + xm];
                let r = src[y * w + xp];
                let u = src[ym * w + x];
                let d = src[yp * w + x];
                let tl = src[ym * w + xm];
                let tr = src[ym * w + xp];
                let bl = src[yp * w + xm];
                let br = src[yp * w + xp];

                // 3x3 Gaussian blur weights [1, 2, 1; 2, 4, 2; 1, 2, 1] / 16.
                let mut blur = [0.0f32; 3];
                for ch in 0..3 {
                    blur[ch] = (4.0 * c[ch]
                        + 2.0 * (l[ch] + r[ch] + u[ch] + d[ch])
                        + (tl[ch] + tr[ch] + bl[ch] + br[ch]))
                        * (1.0 / 16.0);
                }

                // Perceptual gradient magnitude using sqrt-compressed luma so HDR & shadows scale evenly.
                let lum_f = |px: [f32; 3]| {
                    (0.2627 * px[0] + 0.6780 * px[1] + 0.0593 * px[2])
                        .max(0.0)
                        .sqrt()
                };
                let gx = lum_f(r) - lum_f(l);
                let gy = lum_f(d) - lum_f(u);
                let edge_mag = (gx * gx + gy * gy).sqrt();

                // Adaptive gain: quiet in flat regions, up to 0.35 on crisp edges.
                let edge_weight = ((edge_mag - 0.015) / 0.08).clamp(0.0, 1.0);
                let gain = 0.35 * edge_weight;

                // Keep enhanced output within a modest margin of the local 3x3 envelope.
                let dst_off = x * 4;
                for ch in 0..3 {
                    let detail = c[ch] - blur[ch];
                    let n_min = c[ch].min(l[ch]).min(r[ch]).min(u[ch]).min(d[ch]);
                    let n_max = c[ch].max(l[ch]).max(r[ch]).max(u[ch]).max(d[ch]);
                    let margin = (n_max - n_min) * 0.25;
                    let sharpened = c[ch] + gain * detail;
                    let out_v = sharpened.clamp((n_min - margin).max(0.0), n_max + margin);
                    dst_row[dst_off + ch] = sanitize_f16_channel(out_v);
                }
                dst_row[dst_off + 3] = one_f16;
            }
        });

    rgba_f16
}
