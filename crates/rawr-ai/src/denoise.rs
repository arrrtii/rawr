//! High-quality patch-based edge-preserving Non-Local Means (NLM) denoiser.
//!
//! Converts any [`DecodedImage`] (Bayer/X-Trans [`DecodedPixels::RawMosaic`] or
//! [`DecodedPixels::LinearRec2020F16`]) into scene-linear Rec.2020 `f32`, computes
//! 3x3 patch similarity inside a 7x7 search window using a variance-stabilized
//! perceptual guide domain (preserving sharp edges and fine structure while
//! suppressing shot and chroma noise), and packs the denoised Linear Rec.2020
//! image back into [`DecodedPixels::LinearRec2020F16`].

use crate::models::{AiError, DenoiseModelId, ModelManager};
use half::f16;
use rawr_color::Mat3;
use rawr_core::CfaPattern;
use rawr_decode::{DecodedImage, DecodedPixels};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use tracing::info;

const PATCH_RADIUS: usize = 1; // 3x3 patch
const SEARCH_RADIUS: usize = 3; // 7x7 search window
const PAD: usize = PATCH_RADIUS + SEARCH_RADIUS;

/// Denoises a decoded RAW or linear image in Linear Rec.2020 using a `rayon`-parallelized
/// 3x3 patch / 7x7 search-window edge-preserving Non-Local Means filter.
///
/// `strength` in `[0.0, 1.0]` controls the filtering bandwidth (`0.0` = bypass/convert only,
/// `1.0` = strong noise reduction).
pub fn denoise_decoded_image(decoded: &DecodedImage, strength: f32) -> DecodedImage {
    let start = Instant::now();
    let w = decoded.width as usize;
    let h = decoded.height as usize;
    let strength = strength.clamp(0.0, 1.0);

    let linear = decoded_to_linear_rec2020(decoded);

    let denoised = if w == 0 || h == 0 || strength <= 1e-4 {
        linear
    } else {
        nlm_denoise_linear_rec2020(linear, w, h, strength)
    };

    let rgba_f16 = pack_linear_rec2020_f16(&denoised);
    drop(denoised);
    let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;

    let mut metadata = decoded.metadata.clone();
    metadata.cfa_label = CfaPattern::LinearRgb.label().to_owned();
    metadata.decoder_backend = if metadata.decoder_backend.is_empty() {
        "AI/NLM Denoised".to_owned()
    } else if metadata.decoder_backend.contains("AI/NLM Denoised") {
        metadata.decoder_backend.clone()
    } else {
        format!("{} + AI/NLM Denoised", metadata.decoder_backend)
    };

    info!(
        "Denoised {} ({}x{}, strength={:.2}) in {:.1} ms",
        metadata.display_name, decoded.width, decoded.height, strength, elapsed_ms
    );

    DecodedImage {
        width: decoded.width,
        height: decoded.height,
        pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
        metadata,
    }
}

/// Returns `true` when `decoded` holds an un-demosaiced 2x2 Bayer CFA mosaic.
pub fn is_bayer_decoded(decoded: &DecodedImage) -> bool {
    matches!(
        decoded.pixels,
        DecodedPixels::RawMosaic {
            cfa: CfaPattern::Bayer2x2(_),
            ..
        }
    )
}

/// Parity-preserving border reflection for Bayer CFA coordinates (`x & 1` / `y & 1` invariant).
#[inline]
pub(crate) fn mirror_coord(mut idx: isize, extent: usize) -> usize {
    if extent <= 1 {
        return 0;
    }
    let period = 2 * (extent as isize - 1);
    idx = idx.abs() % period;
    if idx < extent as isize {
        idx as usize
    } else {
        (period - idx) as usize
    }
}

/// Denoises a decoded RAW or linear image using the best installed ONNX neural denoiser
/// (preferring RAW-native models like RawForge TreeNet / RawNIND / Okeinla, then legacy sRGB
/// models) when available and compiled with the `onnx` feature, gracefully falling back to
/// the built-in Non-Local Means denoiser otherwise.
pub fn denoise_decoded_image_with_models(
    decoded: &DecodedImage,
    strength: f32,
    models: &ModelManager,
) -> DecodedImage {
    let cancel = AtomicBool::new(false);
    denoise_decoded_image_with_models_progress(decoded, strength, models, &cancel, |_, _| {})
        .unwrap_or_else(|_| denoise_decoded_image(decoded, strength))
}

/// Denoises a decoded RAW or linear image with cooperative cancellation and per-tile progress
/// updates `(completed_tiles, total_tiles)` using [`DenoiseModelId::Auto`] model selection.
///
/// Returns [`AiError::Cancelled`] cleanly if `cancel` is set before completion.
pub fn denoise_decoded_image_with_models_progress(
    decoded: &DecodedImage,
    strength: f32,
    models: &ModelManager,
    cancel: &AtomicBool,
    on_progress: impl FnMut(usize, usize),
) -> Result<DecodedImage, AiError> {
    denoise_decoded_image_with_selection(
        decoded,
        strength,
        DenoiseModelId::Auto,
        models,
        cancel,
        on_progress,
    )
}

/// Denoises a decoded RAW or linear image using an explicit [`DenoiseModelId`] selection
/// (`Auto`, any RAW-native/sRGB ONNX model, or `BuiltinNlm`), with cooperative cancellation
/// and per-tile progress updates `(completed_tiles, total_tiles)`.
pub fn denoise_decoded_image_with_selection(
    decoded: &DecodedImage,
    strength: f32,
    selected: DenoiseModelId,
    models: &ModelManager,
    cancel: &AtomicBool,
    on_progress: impl FnMut(usize, usize),
) -> Result<DecodedImage, AiError> {
    if cancel.load(Ordering::Acquire) {
        return Err(AiError::Cancelled);
    }

    let is_bayer = is_bayer_decoded(decoded);

    #[cfg(feature = "onnx")]
    if strength.clamp(0.0, 1.0) > 1e-4
        && let Some((spec, model_path)) = models.resolve_denoise_model(selected, is_bayer)
    {
        if spec.requires_bayer && !is_bayer {
            return Err(AiError::InvalidModel(format!(
                "{} requires an un-demosaiced Bayer RAW photo (select TreeNet RAW or Okeinla Linear for this image)",
                spec.name
            )));
        }
        match crate::onnx_engine::infer_denoise_spec_with_progress(
            decoded,
            strength,
            &spec,
            &model_path,
            cancel,
            on_progress,
        ) {
            Ok(denoised) => return Ok(denoised),
            Err(AiError::Cancelled) => return Err(AiError::Cancelled),
            Err(err) => {
                if selected != DenoiseModelId::Auto {
                    return Err(err);
                }
                tracing::warn!(
                    "ONNX neural denoise failed using {} ({err}); falling back to built-in NLM denoiser",
                    model_path.display()
                );
            }
        }
    }

    #[cfg(not(feature = "onnx"))]
    let _ = (selected, is_bayer, models, on_progress);

    if cancel.load(Ordering::Acquire) {
        return Err(AiError::Cancelled);
    }

    Ok(denoise_decoded_image(decoded, strength))
}

/// Converts either `RawMosaic` (fast bilinear demosaic + WB + camera matrix) or
/// `LinearRec2020F16` into contiguous Linear Rec.2020 `[f32; 3]` pixels.
pub(crate) fn decoded_to_linear_rec2020(decoded: &DecodedImage) -> Vec<[f32; 3]> {
    let w = decoded.width as usize;
    let h = decoded.height as usize;
    let n = w * h;
    if n == 0 {
        return Vec::new();
    }

    match &decoded.pixels {
        DecodedPixels::LinearRec2020F16 { rgba_f16 } => {
            let mut out = vec![[0.0f32; 3]; n];
            out.par_iter_mut().enumerate().for_each(|(i, dst)| {
                let base = i * 4;
                if base + 2 < rgba_f16.len() {
                    let r = f16::from_bits(rgba_f16[base]).to_f32();
                    let g = f16::from_bits(rgba_f16[base + 1]).to_f32();
                    let b = f16::from_bits(rgba_f16[base + 2]).to_f32();
                    *dst = [
                        if r.is_finite() { r.max(0.0) } else { 0.0 },
                        if g.is_finite() { g.max(0.0) } else { 0.0 },
                        if b.is_finite() { b.max(0.0) } else { 0.0 },
                    ];
                }
            });
            out
        }
        DecodedPixels::RawMosaic {
            samples,
            cfa,
            black_level,
            white_level,
            wb_coeffs,
            cam_to_rec2020,
        } => demosaic_mosaic_to_linear_rec2020(
            samples,
            w,
            h,
            cfa,
            *black_level,
            *white_level,
            *wb_coeffs,
            cam_to_rec2020,
        ),
    }
}

/// Applies camera white balance with C1-continuous Inpaint Opposed highlight reconstruction.
///
/// When one or more RAW sensor channels reach saturation (including cameras whose effective
/// ADC ceiling sits near ~92-95% of nominal white level), multiplying a clipped Green channel
/// by high R/B white-balance gains (`wb_coeffs[0], wb_coeffs[2] > wb_coeffs[1]`) turns bright
/// highlights electric magenta. Smoothly lifting clipped non-dominant channels toward the
/// white-balanced peak eliminates magenta/cyan highlight casts while leaving unclipped
/// midtones and saturated bright colors completely untouched.
#[inline]
pub(crate) fn apply_wb_and_highlight_reconstruction(
    cam_rgb: [f32; 3],
    raw_sensor_max: [f32; 3],
    wb_coeffs: [f32; 3],
) -> [f32; 3] {
    let r_raw = cam_rgb[0].max(0.0);
    let g_raw = cam_rgb[1].max(0.0);
    let b_raw = cam_rgb[2].max(0.0);

    let mut bal = [
        r_raw * wb_coeffs[0],
        g_raw * wb_coeffs[1],
        b_raw * wb_coeffs[2],
    ];
    let max_bal = bal[0].max(bal[1]).max(bal[2]);

    let smoothstep = |v: f32| -> f32 {
        let t = ((v - 0.84) / 0.10).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };

    let sat_r = smoothstep(r_raw.max(raw_sensor_max[0]));
    let sat_g = smoothstep(g_raw.max(raw_sensor_max[1]));
    let sat_b = smoothstep(b_raw.max(raw_sensor_max[2]));

    // Lift clipped non-dominant channels smoothly toward the white-balanced peak.
    // Dominant channels already equal `max_bal`, so bright saturated colors are preserved.
    bal[0] = bal[0] * (1.0 - sat_r) + max_bal * sat_r;
    bal[1] = bal[1] * (1.0 - sat_g) + max_bal * sat_g;
    bal[2] = bal[2] * (1.0 - sat_b) + max_bal * sat_b;

    [bal[0].max(0.0), bal[1].max(0.0), bal[2].max(0.0)]
}

#[allow(clippy::too_many_arguments)]
fn demosaic_mosaic_to_linear_rec2020(
    samples: &[u16],
    w: usize,
    h: usize,
    cfa: &CfaPattern,
    black_level: [f32; 4],
    white_level: [f32; 4],
    wb_coeffs: [f32; 4],
    cam_to_rec2020: &Mat3,
) -> Vec<[f32; 3]> {
    // Normalize sensor samples into un-white-balanced [0..1] mosaic floats so demosaicing
    // and highlight clipping detection operate in true sensor space before WB gains.
    let mut norm = vec![0.0f32; w * h];
    norm.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let src_base = y * w;
            for (x, dst) in row.iter_mut().enumerate() {
                let c = (cfa.color_at(x, y) as usize).min(2);
                let bl = black_level[c];
                let wl = white_level[c].max(bl + 1.0);
                let raw_v = samples.get(src_base + x).copied().unwrap_or(0) as f32;
                *dst = ((raw_v - bl) / (wl - bl)).max(0.0);
            }
        });

    let wb3 = [wb_coeffs[0], wb_coeffs[1], wb_coeffs[2]];

    // High-quality Malvar-He-Cutler (2004) 5x5 gradient-corrected linear demosaic for
    // Bayer 2x2 sensors (matching RawForge / Adobe-class micro-detail), with 3x3 neighborhood
    // fallback for X-Trans 6x6 sensors.
    if let CfaPattern::Bayer2x2(_) = cfa {
        return demosaic_bayer_malvar2004(&norm, w, h, cfa, wb3, cam_to_rec2020);
    }

    let mut out = vec![[0.0f32; 3]; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            let iy = y as isize;
            for (x, dst) in out_row.iter_mut().enumerate() {
                let ix = x as isize;
                let center_c = (cfa.color_at(x, y) as usize).min(2);
                let center_v = norm[y * w + x];

                let accumulate = |radius: isize| -> ([f32; 3], [f32; 3], [f32; 3]) {
                    let mut sums = [0.0f32; 3];
                    let mut counts = [0.0f32; 3];
                    let mut max_raw = [0.0f32; 3];
                    let y0 = (iy - radius).max(0) as usize;
                    let y1 = (iy + radius).min((h - 1) as isize) as usize;
                    let x0 = (ix - radius).max(0) as usize;
                    let x1 = (ix + radius).min((w - 1) as isize) as usize;

                    for sy in y0..=y1 {
                        let row_off = sy * w;
                        for sx in x0..=x1 {
                            let c = (cfa.color_at(sx, sy) as usize).min(2);
                            let v = norm[row_off + sx];
                            sums[c] += v;
                            counts[c] += 1.0;
                            max_raw[c] = max_raw[c].max(v);
                        }
                    }
                    (sums, counts, max_raw)
                };

                let (mut sums, mut counts, mut max_raw) = accumulate(1);
                if counts[0] == 0.0 || counts[1] == 0.0 || counts[2] == 0.0 {
                    let (s2, c2, m2) = accumulate(2);
                    for c in 0..3 {
                        if counts[c] == 0.0 {
                            sums[c] = s2[c];
                            counts[c] = c2[c];
                            max_raw[c] = m2[c];
                        }
                    }
                }

                let mut cam_rgb = [0.0f32; 3];
                for c in 0..3 {
                    cam_rgb[c] = if c == center_c {
                        center_v
                    } else if counts[c] > 0.0 {
                        sums[c] / counts[c]
                    } else {
                        center_v
                    };
                }

                let cam_wb = apply_wb_and_highlight_reconstruction(cam_rgb, max_raw, wb3);
                let rec = cam_to_rec2020.mul_vec(cam_wb);
                *dst = [rec[0].max(0.0), rec[1].max(0.0), rec[2].max(0.0)];
            }
        });

    out
}

/// Malvar-He-Cutler (2004) 5x5 gradient-corrected linear Bayer demosaicing in sensor space,
/// followed by C1 highlight-reconstructed white balance and camera-to-Linear-Rec.2020 transform.
fn demosaic_bayer_malvar2004(
    norm: &[f32],
    w: usize,
    h: usize,
    cfa: &CfaPattern,
    wb_coeffs: [f32; 3],
    cam_to_rec2020: &Mat3,
) -> Vec<[f32; 3]> {
    let sample = |x: isize, y: isize| -> f32 {
        let sx = mirror_coord(x, w);
        let sy = mirror_coord(y, h);
        norm[sy * w + sx]
    };

    let mut out = vec![[0.0f32; 3]; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            let yi = y as isize;
            for (x, dst) in out_row.iter_mut().enumerate() {
                let xi = x as isize;
                let c = cfa.color_at(x, y);
                let center = norm[y * w + x];

                let n1 = sample(xi, yi - 1);
                let s1 = sample(xi, yi + 1);
                let w1 = sample(xi - 1, yi);
                let e1 = sample(xi + 1, yi);

                let n2 = sample(xi, yi - 2);
                let s2 = sample(xi, yi + 2);
                let w2 = sample(xi - 2, yi);
                let e2 = sample(xi + 2, yi);

                let nw = sample(xi - 1, yi - 1);
                let ne = sample(xi + 1, yi - 1);
                let sw = sample(xi - 1, yi + 1);
                let se = sample(xi + 1, yi + 1);

                let (cam_rgb, raw_max) = match c {
                    0 => {
                        // Red site: reconstruct G and B.
                        let g = (4.0 * center + 2.0 * (n1 + s1 + w1 + e1) - (n2 + s2 + w2 + e2))
                            * 0.125;
                        let b = (6.0 * center + 2.0 * (nw + ne + sw + se)
                            - 1.5 * (n2 + s2 + w2 + e2))
                            * 0.125;
                        let g_max = n1.max(s1).max(w1).max(e1);
                        let b_max = nw.max(ne).max(sw).max(se);
                        ([center, g.max(0.0), b.max(0.0)], [center, g_max, b_max])
                    }
                    2 => {
                        // Blue site: reconstruct R and G.
                        let g = (4.0 * center + 2.0 * (n1 + s1 + w1 + e1) - (n2 + s2 + w2 + e2))
                            * 0.125;
                        let r = (6.0 * center + 2.0 * (nw + ne + sw + se)
                            - 1.5 * (n2 + s2 + w2 + e2))
                            * 0.125;
                        let r_max = nw.max(ne).max(sw).max(se);
                        let g_max = n1.max(s1).max(w1).max(e1);
                        ([r.max(0.0), g.max(0.0), center], [r_max, g_max, center])
                    }
                    _ => {
                        // Green site: determine whether horizontal neighbors are R or B.
                        let horiz_is_red = cfa.color_at(x ^ 1, y) == 0;
                        let horiz = (5.0 * center + 4.0 * (w1 + e1)
                            - (w2 + e2 + nw + ne + sw + se)
                            + 0.5 * (n2 + s2))
                            * 0.125;
                        let vert = (5.0 * center + 4.0 * (n1 + s1) - (n2 + s2 + nw + ne + sw + se)
                            + 0.5 * (w2 + e2))
                            * 0.125;
                        if horiz_is_red {
                            (
                                [horiz.max(0.0), center, vert.max(0.0)],
                                [w1.max(e1), center, n1.max(s1)],
                            )
                        } else {
                            (
                                [vert.max(0.0), center, horiz.max(0.0)],
                                [n1.max(s1), center, w1.max(e1)],
                            )
                        }
                    }
                };

                let cam_wb = apply_wb_and_highlight_reconstruction(cam_rgb, raw_max, wb_coeffs);
                let rec = cam_to_rec2020.mul_vec(cam_wb);
                *dst = [rec[0].max(0.0), rec[1].max(0.0), rec[2].max(0.0)];
            }
        });

    out
}

/// Core 3x3 patch / 7x7 search-window Non-Local Means filter in Linear Rec.2020.
///
/// Patch distances are evaluated in a variance-stabilized square-root domain
/// (`sqrt(x.max(0))`), which equalizes Poisson shot noise across shadows, midtones,
/// and HDR highlights while keeping step edges razor sharp.
fn nlm_denoise_linear_rec2020(
    src: Vec<[f32; 3]>,
    w: usize,
    h: usize,
    strength: f32,
) -> Vec<[f32; 3]> {
    let pw = w + 2 * PAD;
    let ph = h + 2 * PAD;

    // Pre-pad both the linear radiance buffer and variance-stabilized perceptual guide
    // in parallel so the inner 7x7 x 3x3 patch loop executes with zero boundary branches.
    let mut pad_lin = vec![[0.0f32; 3]; pw * ph];
    let mut pad_guide = vec![[0.0f32; 3]; pw * ph];

    pad_lin
        .par_chunks_exact_mut(pw)
        .zip(pad_guide.par_chunks_exact_mut(pw))
        .enumerate()
        .for_each(|(py, (lin_row, guide_row))| {
            let sy = py.saturating_sub(PAD).min(h - 1);
            let src_row = &src[sy * w..(sy + 1) * w];
            for px in 0..pw {
                let sx = px.saturating_sub(PAD).min(w - 1);
                let lin = src_row[sx];
                lin_row[px] = lin;
                // Variance-stabilized guide: converts signal-dependent shot noise into
                // nearly homoscedastic noise across the full dynamic range.
                guide_row[px] = [
                    lin[0].max(0.0).sqrt(),
                    lin[1].max(0.0).sqrt(),
                    lin[2].max(0.0).sqrt(),
                ];
            }
        });

    // Release the unpadded source buffer before allocating the full-resolution output buffer.
    drop(src);

    // Bandwidth h scales smoothly with user strength in [0.0, 1.0].
    let h_param = 0.014 + 0.116 * strength;
    let inv_h2 = 1.0 / (h_param * h_param);
    // Average across 9 patch pixels * 3 channels = 27 components.
    let norm_patch = inv_h2 / 27.0;

    let mut out = vec![[0.0f32; 3]; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            let cy = y + PAD;
            for (x, dst) in out_row.iter_mut().enumerate() {
                let cx = x + PAD;

                let mut accum = [0.0f32; 3];
                let mut weight_sum = 0.0f32;
                let mut max_weight = 0.0f32;

                for dy in -(SEARCH_RADIUS as isize)..=(SEARCH_RADIUS as isize) {
                    let ny = (cy as isize + dy) as usize;
                    for dx in -(SEARCH_RADIUS as isize)..=(SEARCH_RADIUS as isize) {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = (cx as isize + dx) as usize;

                        // 3x3 patch squared L2 distance in variance-stabilized space.
                        let mut dist_sq = 0.0f32;
                        for py_off in -(PATCH_RADIUS as isize)..=(PATCH_RADIUS as isize) {
                            let row_c = ((cy as isize + py_off) as usize) * pw;
                            let row_n = ((ny as isize + py_off) as usize) * pw;
                            for px_off in -(PATCH_RADIUS as isize)..=(PATCH_RADIUS as isize) {
                                let pc = pad_guide[row_c + (cx as isize + px_off) as usize];
                                let pn = pad_guide[row_n + (nx as isize + px_off) as usize];
                                let dr = pc[0] - pn[0];
                                let dg = pc[1] - pn[1];
                                let db = pc[2] - pn[2];
                                dist_sq += dr * dr + dg * dg + db * db;
                            }
                        }

                        let w_ij = (-dist_sq * norm_patch).exp();
                        if w_ij > 1e-6 {
                            let neighbor_lin = pad_lin[ny * pw + nx];
                            accum[0] += w_ij * neighbor_lin[0];
                            accum[1] += w_ij * neighbor_lin[1];
                            accum[2] += w_ij * neighbor_lin[2];
                            weight_sum += w_ij;
                            if w_ij > max_weight {
                                max_weight = w_ij;
                            }
                        }
                    }
                }

                // Classic NLM center weight prevents isolated noisy spikes from dominating
                // while keeping a floor so unique fine details are never lost.
                let center_w = max_weight.clamp(0.20, 1.0);
                let center_lin = pad_lin[cy * pw + cx];
                accum[0] += center_w * center_lin[0];
                accum[1] += center_w * center_lin[1];
                accum[2] += center_w * center_lin[2];
                weight_sum += center_w;

                let inv_w = 1.0 / weight_sum.max(1e-6);
                *dst = [
                    (accum[0] * inv_w).max(0.0),
                    (accum[1] * inv_w).max(0.0),
                    (accum[2] * inv_w).max(0.0),
                ];
            }
        });

    out
}

#[inline]
pub(crate) fn sanitize_f16_channel(v: f32) -> u16 {
    let clean = if v.is_finite() {
        v.clamp(0.0, 65504.0)
    } else {
        0.0
    };
    f16::from_f32(clean).to_bits()
}

pub(crate) fn pack_linear_rec2020_f16(src: &[[f32; 3]]) -> Vec<u16> {
    let mut rgba_f16 = vec![0u16; src.len() * 4];
    let one_f16 = f16::from_f32(1.0).to_bits();

    rgba_f16
        .par_chunks_exact_mut(4)
        .zip(src.par_iter())
        .for_each(|(dst, px)| {
            dst[0] = sanitize_f16_channel(px[0]);
            dst[1] = sanitize_f16_channel(px[1]);
            dst[2] = sanitize_f16_channel(px[2]);
            dst[3] = one_f16;
        });

    rgba_f16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_linear_rec2020_f16_sanitizes_nan_and_inf() {
        let src = [
            [f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
            [-5.0, 100_000.0, 2.5],
        ];
        let packed = pack_linear_rec2020_f16(&src);
        assert_eq!(packed.len(), 8);

        for &bits in &packed {
            let val = f16::from_bits(bits);
            assert!(val.is_finite(), "expected finite f16, got {val:?}");
            assert!(
                val.to_f32() >= 0.0,
                "expected non-negative f16, got {val:?}"
            );
        }

        // Non-finite inputs map to 0.0; out-of-range finite positive clamps to 65504.0.
        assert_eq!(f16::from_bits(packed[0]).to_f32(), 0.0);
        assert_eq!(f16::from_bits(packed[1]).to_f32(), 0.0);
        assert_eq!(f16::from_bits(packed[2]).to_f32(), 0.0);
        assert_eq!(f16::from_bits(packed[3]).to_f32(), 1.0);
        assert_eq!(f16::from_bits(packed[4]).to_f32(), 0.0);
        assert_eq!(f16::from_bits(packed[5]).to_f32(), 65504.0);
        assert!((f16::from_bits(packed[6]).to_f32() - 2.5).abs() < 1e-2);
        assert_eq!(f16::from_bits(packed[7]).to_f32(), 1.0);
    }
}
