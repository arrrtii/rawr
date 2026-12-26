//! One-click AI distraction removal:
//! - **Window / Glass Reflection Removal** operating natively in scene-linear Rec.2020
//!   with multi-scale veiling-glare estimation, edge-aware Fast Guided Filter smoothing,
//!   and smooth soft-floor shadow protection (preserving HDR highlights and metadata).
//! - **Background People Removal** combining YuNet + SFace ONNX (or built-in heuristic)
//!   face detection with semantic foreground subject segmentation to isolate peripheral /
//!   distant bystanders, build feathered head-and-torso masks that never paint over the
//!   main foreground subject, and seamlessly inpaint them away.

use crate::culling::detect_faces_with_models;
use crate::denoise::{decoded_to_linear_rec2020, pack_linear_rec2020_f16};
use crate::inpaint::{InpaintResult, inpaint_object_removal};
use crate::masks::{
    AiMaskTarget, box_blur, compute_target_dims, generate_semantic_mask_with_models, smoothstep,
};
use crate::models::ModelManager;
use rawr_core::CfaPattern;
use rawr_decode::{DecodedImage, DecodedPixels};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::time::Instant;
use tracing::info;

const REFLECTION_PROXY_MAX_DIM: usize = 768;
const BYSTANDER_ANALYSIS_MAX_DIM: u32 = 640;
const BYSTANDER_MASK_DIM: u32 = 256;

/// Output mask and detection summary for automatic background bystander removal.
#[derive(Debug, Clone)]
pub struct BackgroundPeopleMask {
    pub width: u32,
    pub height: u32,
    /// Row-major `width * height` removal mask (`0` = keep, `255` = remove bystander).
    pub mask_r8: Vec<u8>,
    pub bystander_count: usize,
    pub engine_label: String,
}

/// One-click window/glass reflection removal operating natively in **Linear Rec.2020**.
///
/// Estimates the additive reflection veil `R(x, y)` (both neutral veiling haze and smooth
/// chromatic ghost reflections) across wide (`~3%`) and medium (`~1%`) spatial scales using
/// fast separable minimum filters, local saturation/gradient cues, and Fast Guided Filter
/// edge-aware smoothing so crisp transmitted scene edges and HDR highlights are preserved.
///
/// `strength` in `[0.0, 1.0]` controls reflection suppression intensity (`0.0` = bypass/convert
/// only, `1.0` = full suppression).
pub fn remove_window_reflections(decoded: &DecodedImage, strength: f32) -> DecodedImage {
    let start = Instant::now();
    let w = decoded.width as usize;
    let h = decoded.height as usize;
    let strength = strength.clamp(0.0, 1.0);

    let linear = decoded_to_linear_rec2020(decoded);

    let processed = if w == 0 || h == 0 || strength <= 1e-4 {
        linear
    } else {
        remove_reflections_linear_rec2020(&linear, w, h, strength)
    };

    let rgba_f16 = pack_linear_rec2020_f16(&processed);
    let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;

    let mut metadata = decoded.metadata.clone();
    metadata.cfa_label = CfaPattern::LinearRgb.label().to_owned();
    metadata.decoder_backend = if metadata.decoder_backend.is_empty() {
        "AI Reflection Removal".to_owned()
    } else if metadata.decoder_backend.contains("AI Reflection Removal") {
        metadata.decoder_backend.clone()
    } else {
        format!("{} + AI Reflection Removal", metadata.decoder_backend)
    };

    info!(
        "Removed window reflections on {} ({}x{}, strength={:.2}) in {:.1} ms",
        metadata.display_name, decoded.width, decoded.height, strength, elapsed_ms
    );

    DecodedImage {
        width: decoded.width,
        height: decoded.height,
        pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
        metadata,
    }
}

/// Detects background bystanders in an sRGB `RGBA16` image while protecting the main
/// foreground subject(s), returning a feathered `256x256` `R8` removal mask.
pub fn detect_background_people_mask(
    rgba16_srgb: &[u16],
    width: u32,
    height: u32,
    models: &ModelManager,
) -> BackgroundPeopleMask {
    let mask_w = BYSTANDER_MASK_DIM as usize;
    let mask_h = BYSTANDER_MASK_DIM as usize;
    let expected_len = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);

    if width == 0 || height == 0 || rgba16_srgb.len() < expected_len {
        return BackgroundPeopleMask {
            width: BYSTANDER_MASK_DIM,
            height: BYSTANDER_MASK_DIM,
            mask_r8: vec![0u8; mask_w * mask_h],
            bystander_count: 0,
            engine_label: "Background People (Empty Input)".to_owned(),
        };
    }

    // 1. Downscale RGBA16 sRGB to a clean RGB8 analysis frame (max 640px) and detect faces.
    let (sw, sh) = compute_target_dims(width, height, BYSTANDER_ANALYSIS_MAX_DIM);
    let rgb8 = downsample_rgba16_to_rgb8(rgba16_srgb, width as usize, height as usize, sw, sh);
    let (faces, face_engine) = detect_faces_with_models(&rgb8, sw as u32, sh as u32, models);

    // 2. Generate foreground subject mask (256px max edge, aspect-preserving).
    let subject_mask = generate_semantic_mask_with_models(
        rgba16_srgb,
        width,
        height,
        AiMaskTarget::Subject,
        BYSTANDER_MASK_DIM,
        models,
    );

    let engine_label = format!(
        "Background People ({face_engine} + {})",
        subject_mask.engine_label
    );

    if faces.is_empty() {
        return BackgroundPeopleMask {
            width: BYSTANDER_MASK_DIM,
            height: BYSTANDER_MASK_DIM,
            mask_r8: vec![0u8; mask_w * mask_h],
            bystander_count: 0,
            engine_label,
        };
    }

    // 3. Classify faces into background bystanders vs main foreground subject(s).
    let face_metrics: Vec<([f32; 4], f32, f32, f32)> = faces
        .iter()
        .map(|face| {
            let b = sanitize_box_uv(face.box_uv);
            let area = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
            let subj_alpha = sample_box_subject_alpha(
                &subject_mask.alpha_r8,
                subject_mask.width as usize,
                subject_mask.height as usize,
                b,
            );
            let cu = 0.5 * (b[0] + b[2]);
            let cv = 0.5 * (b[1] + b[3]);
            let dist_center = ((cu - 0.5).powi(2) + (cv - 0.5).powi(2)).sqrt();
            (b, area, subj_alpha, dist_center)
        })
        .collect();

    let mut bystander_boxes = Vec::new();
    let mut main_subject_boxes = Vec::new();

    if face_metrics.len() >= 2 {
        let max_area = face_metrics
            .iter()
            .map(|(_, area, _, _)| *area)
            .fold(0.0f32, f32::max);

        for &(box_uv, area, subj_alpha, dist_center) in &face_metrics {
            let is_much_smaller = max_area > 0.0 && area < 0.45 * max_area;
            let is_outside_main_subject = subj_alpha < 90.0 && dist_center > 0.22;
            if is_much_smaller || is_outside_main_subject {
                bystander_boxes.push(box_uv);
            } else {
                main_subject_boxes.push(box_uv);
            }
        }
    } else if let Some(&(box_uv, area, subj_alpha, _)) = face_metrics.first() {
        if area < 0.008 && subj_alpha < 80.0 {
            bystander_boxes.push(box_uv);
        } else {
            main_subject_boxes.push(box_uv);
        }
    }

    let bystander_count = bystander_boxes.len();
    if bystander_count == 0 {
        return BackgroundPeopleMask {
            width: BYSTANDER_MASK_DIM,
            height: BYSTANDER_MASK_DIM,
            mask_r8: vec![0u8; mask_w * mask_h],
            bystander_count: 0,
            engine_label,
        };
    }

    // 4. Resample subject alpha onto the 256x256 output grid and identify protected
    // foreground subject pixels so we NEVER paint over the main subject while allowing
    // disconnected bystander blobs (which saliency/human models may also mark) to be removed.
    let subj_grid = resample_alpha_u8_to_grid(
        &subject_mask.alpha_r8,
        subject_mask.width as usize,
        subject_mask.height as usize,
        mask_w,
        mask_h,
    );
    let protected_subject = build_protected_subject_map(
        &subj_grid,
        mask_w,
        mask_h,
        &main_subject_boxes,
        &bystander_boxes,
    );

    // Paint realistic head-and-torso silhouettes for each bystander.
    let mut raw_sil = vec![0.0f32; mask_w * mask_h];
    for &b in &bystander_boxes {
        paint_head_and_torso_silhouette(&mut raw_sil, mask_w, mask_h, b);
    }

    // Smooth feathered borders before clipping against protected foreground subject pixels.
    let feathered = box_blur(&raw_sil, mask_w, mask_h, 3);

    let mut mask_r8 = vec![0u8; mask_w * mask_h];
    for i in 0..(mask_w * mask_h) {
        let mut a = raw_sil[i].max(feathered[i]).clamp(0.0, 1.0);
        if a <= 1e-4 {
            continue;
        }
        let prot_alpha = protected_subject[i];
        if prot_alpha >= 170.0 {
            a = 0.0;
        } else if prot_alpha > 110.0 {
            a *= 1.0 - smoothstep(110.0, 170.0, prot_alpha);
        }
        mask_r8[i] = (a.clamp(0.0, 1.0) * 255.0).round() as u8;
    }

    BackgroundPeopleMask {
        width: BYSTANDER_MASK_DIM,
        height: BYSTANDER_MASK_DIM,
        mask_r8,
        bystander_count,
        engine_label,
    }
}

/// One-click background people removal: detects peripheral / distant bystanders and inpaints
/// them away seamlessly while preserving the main foreground subject(s).
///
/// Returns `None` without modifying the image when no background bystanders are detected.
pub fn remove_background_people(
    rgba16_srgb: &[u16],
    width: u32,
    height: u32,
    models: &ModelManager,
) -> Option<(InpaintResult, usize)> {
    let bg = detect_background_people_mask(rgba16_srgb, width, height, models);
    if bg.bystander_count == 0 || !bg.mask_r8.iter().any(|&a| a >= 16) {
        return None;
    }

    let inpaint_res = inpaint_object_removal(
        rgba16_srgb,
        width,
        height,
        &bg.mask_r8,
        bg.width,
        bg.height,
        models,
    );
    Some((inpaint_res, bg.bystander_count))
}

// ---------------------------------------------------------------------------
// Reflection Removal Internals (Linear Rec.2020 + Fast Guided Filter)
// ---------------------------------------------------------------------------

const LOG_SCALE: f32 = 12.0;

#[inline]
fn linear_to_perceptual(v: f32) -> f32 {
    let v = v.max(0.0);
    (1.0 + LOG_SCALE * v).ln() / (1.0 + LOG_SCALE).ln()
}

#[inline]
fn perceptual_to_linear(p: f32) -> f32 {
    let p = p.max(0.0);
    ((p * (1.0 + LOG_SCALE).ln()).exp() - 1.0).max(0.0) / LOG_SCALE
}

#[inline]
fn rec2020_luma(rgb: [f32; 3]) -> f32 {
    0.2627 * rgb[0] + 0.6780 * rgb[1] + 0.0593 * rgb[2]
}

fn remove_reflections_linear_rec2020(
    src: &[[f32; 3]],
    w: usize,
    h: usize,
    strength: f32,
) -> Vec<[f32; 3]> {
    // 1. Build proxy grid (capped at REFLECTION_PROXY_MAX_DIM long edge) for fast O(N)
    // multi-scale minimum filtering + Fast Guided Filter coefficient estimation.
    let long_edge = w.max(h);
    let (pw, ph, proxy_lin) = if long_edge <= REFLECTION_PROXY_MAX_DIM {
        (w, h, src.to_vec())
    } else {
        let scale = REFLECTION_PROXY_MAX_DIM as f32 / long_edge as f32;
        let pw = ((w as f32 * scale).round() as usize).max(1);
        let ph = ((h as f32 * scale).round() as usize).max(1);
        (pw, ph, downsample_linear_rgb(src, w, h, pw, ph))
    };

    let pn = pw * ph;
    let pdim = pw.max(ph);
    let r_wide = ((pdim as f32 * 0.03).round() as usize).clamp(3, 48);
    let r_med = ((pdim as f32 * 0.01).round() as usize).clamp(1, 18);

    // Perceptual log-compressed RGB channels, guide luminance, dark channel, and saturation.
    let mut g_r = vec![0.0f32; pn];
    let mut g_g = vec![0.0f32; pn];
    let mut g_b = vec![0.0f32; pn];
    let mut luma_p = vec![0.0f32; pn];
    let mut dark_p = vec![0.0f32; pn];
    let mut sat_p = vec![0.0f32; pn];

    g_r.par_iter_mut()
        .zip(g_g.par_iter_mut())
        .zip(g_b.par_iter_mut())
        .zip(luma_p.par_iter_mut())
        .zip(dark_p.par_iter_mut())
        .zip(sat_p.par_iter_mut())
        .zip(proxy_lin.par_iter())
        .for_each(|((((((pr, pg), pb), lp), dp), sp), lin)| {
            let r = linear_to_perceptual(lin[0]);
            let g = linear_to_perceptual(lin[1]);
            let b = linear_to_perceptual(lin[2]);
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            *pr = r;
            *pg = g;
            *pb = b;
            *lp = rec2020_luma([r, g, b]);
            *dp = min_c;
            *sp = (max_c - min_c) / (max_c + 0.05);
        });

    // Multi-scale local minimum (dark-channel + per-channel veiling glare floor).
    let dark_min_wide = separable_min_filter(&dark_p, pw, ph, r_wide);
    let dark_min_med = separable_min_filter(&dark_p, pw, ph, r_med);

    let ch_min_wide = [
        separable_min_filter(&g_r, pw, ph, r_wide),
        separable_min_filter(&g_g, pw, ph, r_wide),
        separable_min_filter(&g_b, pw, ph, r_wide),
    ];
    let ch_min_med = [
        separable_min_filter(&g_r, pw, ph, r_med),
        separable_min_filter(&g_g, pw, ph, r_med),
        separable_min_filter(&g_b, pw, ph, r_med),
    ];

    // 2. Local color saturation and local gradient energy cues.
    let local_sat = parallel_box_blur(&sat_p, pw, ph, r_med.max(2));
    let grad_p = compute_sobel_gradient(&luma_p, pw, ph);
    let local_grad = parallel_box_blur(&grad_p, pw, ph, r_med.max(2));

    // Estimate raw linear reflection veil per channel + glass-reflection probability map.
    let mut raw_r = vec![0.0f32; pn];
    let mut raw_g = vec![0.0f32; pn];
    let mut raw_b = vec![0.0f32; pn];
    let mut refl_prob = vec![0.0f32; pn];

    raw_r
        .par_iter_mut()
        .zip(raw_g.par_iter_mut())
        .zip(raw_b.par_iter_mut())
        .zip(refl_prob.par_iter_mut())
        .enumerate()
        .for_each(|(i, (((rr, rg), rb), prob_out))| {
            // Blend wide (~3%) and medium (~1%) local minimum floors.
            let floor_dark = 0.58 * dark_min_wide[i] + 0.42 * dark_min_med[i];

            // Three physical reflection cues:
            // (a) elevated local veiling glare floor,
            // (b) reduced local color saturation from additive glare,
            // (c) smooth low-gradient veil relative to sharp transmitted textures.
            let veil_cue = smoothstep(0.06, 0.36, floor_dark);
            let low_sat_cue = 1.0 - smoothstep(0.32, 0.82, local_sat[i]);
            let smooth_cue = 1.0 - smoothstep(0.18, 0.58, local_grad[i]);

            let prob = veil_cue * (0.38 + 0.62 * low_sat_cue) * (0.48 + 0.52 * smooth_cue);
            *prob_out = prob;

            if prob <= 1e-4 {
                *rr = 0.0;
                *rg = 0.0;
                *rb = 0.0;
                return;
            }

            // Allow smooth chromatic ghost reflections (warm lamp / blue sky tint) while
            // protecting vivid transmitted scene colors via a saturation-aware chromatic bound.
            let chroma_ghost_w = (1.0 - smoothstep(0.12, 0.35, local_sat[i])) * 0.65;
            let max_chroma_delta = 0.35 * floor_dark;

            let mut est_lin = [0.0f32; 3];
            for c in 0..3 {
                let floor_c = 0.58 * ch_min_wide[c][i] + 0.42 * ch_min_med[c][i];
                let chroma_delta = (floor_c - floor_dark).clamp(0.0, max_chroma_delta);
                let veil_p = floor_dark + chroma_ghost_w * chroma_delta;
                // Convert perceptual floor back to scene-linear Rec.2020 radiance.
                est_lin[c] = perceptual_to_linear(veil_p) * prob * 0.88;
            }

            *rr = est_lin[0];
            *rg = est_lin[1];
            *rb = est_lin[2];
        });

    // 3. Edge-aware guided smoothing of R(x, y) (Fast Guided Filter coefficients).
    let guide_r = r_med.max(3);
    let guide_eps = 0.015;
    let (mean_a_r, mean_b_r) = guided_filter_coeffs(&luma_p, &raw_r, pw, ph, guide_r, guide_eps);
    let (mean_a_g, mean_b_g) = guided_filter_coeffs(&luma_p, &raw_g, pw, ph, guide_r, guide_eps);
    let (mean_a_b, mean_b_b) = guided_filter_coeffs(&luma_p, &raw_b, pw, ph, guide_r, guide_eps);
    let smooth_prob = parallel_box_blur(&refl_prob, pw, ph, guide_r);

    // 4. Subtract strength * R(x, y) from full-resolution Linear Rec.2020 with C1 soft-floor
    // shadow protection + subtle Fresnel transmittance contrast restoration.
    let mut out = vec![[0.0f32; 3]; w * h];
    let exact_res = pw == w && ph == h;
    let sx_scale = pw as f32 / w as f32;
    let sy_scale = ph as f32 / h as f32;

    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            let src_row = &src[y * w..(y + 1) * w];
            let (py0, py1, wy0, wy1) = if exact_res {
                (y, y, 1.0f32, 0.0f32)
            } else {
                let fy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (ph - 1) as f32);
                let y0 = fy.floor() as usize;
                let y1 = (y0 + 1).min(ph - 1);
                let wy = fy - y0 as f32;
                (y0, y1, 1.0 - wy, wy)
            };
            let row0 = py0 * pw;
            let row1 = py1 * pw;

            for (x, dst) in out_row.iter_mut().enumerate() {
                let lin = src_row[x];
                let (ar, br, ag, bg, ab, bb, prob) = if exact_res {
                    let idx = row0 + x;
                    (
                        mean_a_r[idx],
                        mean_b_r[idx],
                        mean_a_g[idx],
                        mean_b_g[idx],
                        mean_a_b[idx],
                        mean_b_b[idx],
                        smooth_prob[idx],
                    )
                } else {
                    let fx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (pw - 1) as f32);
                    let x0 = fx.floor() as usize;
                    let x1 = (x0 + 1).min(pw - 1);
                    let wx1 = fx - x0 as f32;
                    let wx0 = 1.0 - wx1;

                    let w00 = wx0 * wy0;
                    let w10 = wx1 * wy0;
                    let w01 = wx0 * wy1;
                    let w11 = wx1 * wy1;
                    let i00 = row0 + x0;
                    let i10 = row0 + x1;
                    let i01 = row1 + x0;
                    let i11 = row1 + x1;

                    let bilerp = |buf: &[f32]| -> f32 {
                        buf[i00] * w00 + buf[i10] * w10 + buf[i01] * w01 + buf[i11] * w11
                    };
                    (
                        bilerp(&mean_a_r),
                        bilerp(&mean_b_r),
                        bilerp(&mean_a_g),
                        bilerp(&mean_b_g),
                        bilerp(&mean_a_b),
                        bilerp(&mean_b_b),
                        bilerp(&smooth_prob),
                    )
                };

                let lp = rec2020_luma([
                    linear_to_perceptual(lin[0]),
                    linear_to_perceptual(lin[1]),
                    linear_to_perceptual(lin[2]),
                ]);

                let r_est = [
                    (ar * lp + br).max(0.0),
                    (ag * lp + bg).max(0.0),
                    (ab * lp + bb).max(0.0),
                ];

                // Gentle Fresnel transmittance restoration (tapers smoothly on HDR speculars).
                let lin_lum = rec2020_luma(lin);
                let hdr_taper = 1.0 - smoothstep(1.2, 3.0, lin_lum);
                let fresnel_gain = 1.0 + 0.14 * strength * prob.clamp(0.0, 1.0) * hdr_taper;

                let mut res = [0.0f32; 3];
                for c in 0..3 {
                    let v = lin[c].max(0.0);
                    let sub = strength * r_est[c];
                    let cleaned = subtract_with_soft_floor(v, sub);
                    let boosted = cleaned * fresnel_gain;
                    res[c] = if boosted.is_finite() {
                        boosted.max(0.0)
                    } else {
                        v
                    };
                }
                *dst = res;
            }
        });

    out
}

/// C1-continuous soft-floor subtraction: exact linear subtraction when `sub <= 0.65 * val`,
/// smoothly rolling off asymptotically below `0.88 * val` so true shadows never crush to black.
#[inline]
fn subtract_with_soft_floor(val: f32, sub: f32) -> f32 {
    if val <= 1e-7 || sub <= 0.0 {
        return val.max(0.0);
    }
    const KNEE: f32 = 0.65;
    const MAX_FRAC: f32 = 0.88;
    const HEADROOM: f32 = MAX_FRAC - KNEE;

    let ratio = sub / val;
    let frac = if ratio <= KNEE {
        ratio
    } else {
        let excess = ratio - KNEE;
        KNEE + HEADROOM * (excess / (HEADROOM + excess))
    };
    (val * (1.0 - frac)).max(0.0)
}

fn downsample_linear_rgb(
    src: &[[f32; 3]],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<[f32; 3]> {
    let mut out = vec![[0.0f32; 3]; dst_w * dst_h];
    out.par_chunks_exact_mut(dst_w)
        .enumerate()
        .for_each(|(dy, row)| {
            let y0 = (dy * src_h) / dst_h;
            let y1 = (((dy + 1) * src_h) / dst_h).max(y0 + 1).min(src_h);
            for (dx, dst) in row.iter_mut().enumerate() {
                let x0 = (dx * src_w) / dst_w;
                let x1 = (((dx + 1) * src_w) / dst_w).max(x0 + 1).min(src_w);

                let mut sum = [0.0f32; 3];
                let mut cnt = 0.0f32;
                for sy in y0..y1 {
                    let srow = sy * src_w;
                    for sx in x0..x1 {
                        let px = src[srow + sx];
                        sum[0] += px[0];
                        sum[1] += px[1];
                        sum[2] += px[2];
                        cnt += 1.0;
                    }
                }
                let inv = 1.0 / cnt.max(1.0);
                *dst = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
            }
        });
    out
}

/// Fast O(N) separable 2D sliding-window minimum filter using monotonic deque (Lemire's algorithm),
/// parallelized across rows and transposed columns with `rayon`.
fn separable_min_filter(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }

    // Horizontal pass: w x h -> w x h
    let mut horiz = vec![0.0f32; w * h];
    horiz
        .par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &src[y * w..(y + 1) * w];
            min_filter_1d(src_row, dst_row, radius);
        });

    // Transpose (w x h -> h x w) so the vertical pass executes contiguously in L1 cache.
    let mut trans = vec![0.0f32; w * h];
    trans
        .par_chunks_exact_mut(h)
        .enumerate()
        .for_each(|(x, col_dst)| {
            for (y, dst) in col_dst.iter_mut().enumerate() {
                *dst = horiz[y * w + x];
            }
        });

    // Vertical pass on transposed buffer (h x w -> h x w).
    let mut vert_t = vec![0.0f32; w * h];
    vert_t
        .par_chunks_exact_mut(h)
        .enumerate()
        .for_each(|(x, dst_col)| {
            let src_col = &trans[x * h..(x + 1) * h];
            min_filter_1d(src_col, dst_col, radius);
        });

    // Transpose back (h x w -> w x h).
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            for (x, dst) in out_row.iter_mut().enumerate() {
                *dst = vert_t[x * h + y];
            }
        });
    out
}

/// O(N) 1D sliding-window minimum with clamped boundaries.
fn min_filter_1d(src: &[f32], dst: &mut [f32], radius: usize) {
    let len = src.len();
    if len == 0 {
        return;
    }
    let mut deque: VecDeque<usize> = VecDeque::with_capacity((2 * radius + 2).min(len + 1));
    let init_end = radius.min(len - 1);
    for (j, &v) in src.iter().enumerate().take(init_end + 1) {
        while let Some(&back) = deque.back() {
            if src[back] >= v {
                deque.pop_back();
            } else {
                break;
            }
        }
        deque.push_back(j);
    }

    for (i, out_slot) in dst.iter_mut().enumerate() {
        if i > 0 {
            let right = i + radius;
            if right < len {
                let v = src[right];
                while let Some(&back) = deque.back() {
                    if src[back] >= v {
                        deque.pop_back();
                    } else {
                        break;
                    }
                }
                deque.push_back(right);
            }
            let left = i.saturating_sub(radius);
            while let Some(&front) = deque.front() {
                if front < left {
                    deque.pop_front();
                } else {
                    break;
                }
            }
        }
        *out_slot = src[*deque.front().unwrap_or(&i)];
    }
}

/// Parallel O(N) separable box blur with clamp-to-edge boundary handling.
fn parallel_box_blur(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let r = radius as isize;
    let wi = w as isize;
    let hi = h as isize;
    let inv_win = 1.0 / (2 * radius + 1) as f32;

    let mut tmp = vec![0.0f32; w * h];
    tmp.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &src[y * w..(y + 1) * w];
            let mut sum = 0.0f32;
            for dx in -r..=r {
                sum += src_row[dx.clamp(0, wi - 1) as usize];
            }
            dst_row[0] = sum * inv_win;
            for (x, slot) in dst_row.iter_mut().enumerate().skip(1) {
                let add_x = (x as isize + r).clamp(0, wi - 1) as usize;
                let rem_x = (x as isize - r - 1).clamp(0, wi - 1) as usize;
                sum += src_row[add_x] - src_row[rem_x];
                *slot = sum * inv_win;
            }
        });

    // Transpose -> horizontal blur -> transpose back for cache-optimal parallel vertical pass.
    let mut trans = vec![0.0f32; w * h];
    trans
        .par_chunks_exact_mut(h)
        .enumerate()
        .for_each(|(x, col)| {
            for (y, dst) in col.iter_mut().enumerate() {
                *dst = tmp[y * w + x];
            }
        });

    let mut vert_t = vec![0.0f32; w * h];
    vert_t
        .par_chunks_exact_mut(h)
        .enumerate()
        .for_each(|(x, dst_col)| {
            let src_col = &trans[x * h..(x + 1) * h];
            let mut sum = 0.0f32;
            for dy in -r..=r {
                sum += src_col[dy.clamp(0, hi - 1) as usize];
            }
            dst_col[0] = sum * inv_win;
            for (y, slot) in dst_col.iter_mut().enumerate().skip(1) {
                let add_y = (y as isize + r).clamp(0, hi - 1) as usize;
                let rem_y = (y as isize - r - 1).clamp(0, hi - 1) as usize;
                sum += src_col[add_y] - src_col[rem_y];
                *slot = sum * inv_win;
            }
        });

    let mut out = vec![0.0f32; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            for (x, dst) in out_row.iter_mut().enumerate() {
                *dst = vert_t[x * h + y];
            }
        });
    out
}

/// Computes unbounded Guided Filter linear coefficients `(mean_a, mean_b)` suitable for
/// Fast Guided Filter upsampling without clipping HDR linear radiance values.
fn guided_filter_coeffs(
    guide: &[f32],
    src: &[f32],
    w: usize,
    h: usize,
    radius: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let n = w * h;
    let mean_i = parallel_box_blur(guide, w, h, radius);
    let mean_p = parallel_box_blur(src, w, h, radius);

    let mut ii = vec![0.0f32; n];
    let mut ip = vec![0.0f32; n];
    ii.par_iter_mut()
        .zip(ip.par_iter_mut())
        .enumerate()
        .for_each(|(idx, (ii_slot, ip_slot))| {
            let g = guide[idx];
            *ii_slot = g * g;
            *ip_slot = g * src[idx];
        });

    let corr_i = parallel_box_blur(&ii, w, h, radius);
    let corr_ip = parallel_box_blur(&ip, w, h, radius);

    let mut a = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    a.par_iter_mut()
        .zip(b.par_iter_mut())
        .enumerate()
        .for_each(|(idx, (a_slot, b_slot))| {
            let mi = mean_i[idx];
            let mp = mean_p[idx];
            let var_i = (corr_i[idx] - mi * mi).max(0.0);
            let cov_ip = corr_ip[idx] - mi * mp;
            let ai = cov_ip / (var_i + eps);
            *a_slot = ai;
            *b_slot = mp - ai * mi;
        });

    let mean_a = parallel_box_blur(&a, w, h, radius);
    let mean_b = parallel_box_blur(&b, w, h, radius);
    (mean_a, mean_b)
}

fn compute_sobel_gradient(luma: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut grad = vec![0.0f32; w * h];
    grad.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(h - 1);
            for (x, dst) in out_row.iter_mut().enumerate() {
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(w - 1);

                let tl = luma[ym * w + xm];
                let tc = luma[ym * w + x];
                let tr = luma[ym * w + xp];
                let ml = luma[y * w + xm];
                let mr = luma[y * w + xp];
                let bl = luma[yp * w + xm];
                let bc = luma[yp * w + x];
                let br = luma[yp * w + xp];

                let gx = (-tl + tr - 2.0 * ml + 2.0 * mr - bl + br) * 0.25;
                let gy = (-tl - 2.0 * tc - tr + bl + 2.0 * bc + br) * 0.25;
                *dst = (gx * gx + gy * gy).sqrt();
            }
        });
    grad
}

// ---------------------------------------------------------------------------
// Background People Internals
// ---------------------------------------------------------------------------

fn downsample_rgba16_to_rgb8(
    rgba16_srgb: &[u16],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; dst_w * dst_h * 3];
    let scale_u8 = 255.0 / 65535.0;

    out.par_chunks_exact_mut(dst_w * 3)
        .enumerate()
        .for_each(|(dy, row_out)| {
            let y0 = (dy * src_h) / dst_h;
            let y1 = (((dy + 1) * src_h) / dst_h).max(y0 + 1).min(src_h);
            for dx in 0..dst_w {
                let x0 = (dx * src_w) / dst_w;
                let x1 = (((dx + 1) * src_w) / dst_w).max(x0 + 1).min(src_w);

                let mut sum = [0.0f32; 3];
                let mut cnt = 0.0f32;
                for sy in y0..y1 {
                    let row_base = sy * src_w;
                    for sx in x0..x1 {
                        let base = (row_base + sx) * 4;
                        sum[0] += rgba16_srgb[base] as f32;
                        sum[1] += rgba16_srgb[base + 1] as f32;
                        sum[2] += rgba16_srgb[base + 2] as f32;
                        cnt += 1.0;
                    }
                }
                let inv = scale_u8 / cnt.max(1.0);
                let dst = dx * 3;
                row_out[dst] = (sum[0] * inv).clamp(0.0, 255.0).round() as u8;
                row_out[dst + 1] = (sum[1] * inv).clamp(0.0, 255.0).round() as u8;
                row_out[dst + 2] = (sum[2] * inv).clamp(0.0, 255.0).round() as u8;
            }
        });

    out
}

fn sanitize_box_uv(box_uv: [f32; 4]) -> [f32; 4] {
    let u0 = box_uv[0].min(box_uv[2]).clamp(0.0, 1.0);
    let v0 = box_uv[1].min(box_uv[3]).clamp(0.0, 1.0);
    let u1 = box_uv[0].max(box_uv[2]).clamp(0.0, 1.0);
    let v1 = box_uv[1].max(box_uv[3]).clamp(0.0, 1.0);
    [u0, v0, u1, v1]
}

fn sample_alpha_bilinear(alpha: &[u8], w: usize, h: usize, u: f32, v: f32) -> f32 {
    if w == 0 || h == 0 || alpha.len() < w * h {
        return 0.0;
    }
    let fx = (u.clamp(0.0, 1.0) * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (v.clamp(0.0, 1.0) * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let wx = fx - x0 as f32;
    let wy = fy - y0 as f32;
    let wx0 = 1.0 - wx;
    let wy0 = 1.0 - wy;

    alpha[y0 * w + x0] as f32 * (wx0 * wy0)
        + alpha[y0 * w + x1] as f32 * (wx * wy0)
        + alpha[y1 * w + x0] as f32 * (wx0 * wy)
        + alpha[y1 * w + x1] as f32 * (wx * wy)
}

fn sample_box_subject_alpha(alpha: &[u8], w: usize, h: usize, box_uv: [f32; 4]) -> f32 {
    let fw = box_uv[2] - box_uv[0];
    let fh = box_uv[3] - box_uv[1];
    let mut sum = 0.0f32;
    for gy in 0..3 {
        let tv = 0.25 + 0.25 * gy as f32;
        let v = box_uv[1] + tv * fh;
        for gx in 0..3 {
            let tu = 0.25 + 0.25 * gx as f32;
            let u = box_uv[0] + tu * fw;
            sum += sample_alpha_bilinear(alpha, w, h, u, v);
        }
    }
    sum / 9.0
}

fn resample_alpha_u8_to_grid(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; dst_w * dst_h];
    for y in 0..dst_h {
        let v = (y as f32 + 0.5) / dst_h as f32;
        for x in 0..dst_w {
            let u = (x as f32 + 0.5) / dst_w as f32;
            out[y * dst_w + x] = sample_alpha_bilinear(src, src_w, src_h, u, v);
        }
    }
    out
}

/// Builds a foreground-subject protection map on the `256x256` mask grid.
///
/// Any high-confidence subject component (`alpha >= 170`) that contains a main foreground face
/// (or contains no bystander face, e.g. a non-human main subject) is fully protected so the
/// bystander removal mask NEVER paints over the foreground subject. If the subject segmentation
/// model also segmented a disconnected background bystander as a separate human blob, that
/// disconnected bystander blob is excluded from protection so the bystander can be removed.
fn build_protected_subject_map(
    subj_grid: &[f32],
    w: usize,
    h: usize,
    main_subject_boxes: &[[f32; 4]],
    bystander_boxes: &[[f32; 4]],
) -> Vec<f32> {
    let n = w * h;
    let mut labels = vec![0u32; n];
    let mut next_label = 1u32;
    let mut comp_has_main = vec![false];
    let mut comp_has_bystander = vec![false];
    let mut queue = VecDeque::new();

    // Label 4-connected foreground regions where subject_alpha >= 110.
    for start in 0..n {
        if subj_grid[start] < 110.0 || labels[start] != 0 {
            continue;
        }
        let lbl = next_label;
        next_label += 1;
        comp_has_main.push(false);
        comp_has_bystander.push(false);

        labels[start] = lbl;
        queue.push_back(start);

        while let Some(cur) = queue.pop_front() {
            let cx = cur % w;
            let cy = cur / w;
            let u = (cx as f32 + 0.5) / w as f32;
            let v = (cy as f32 + 0.5) / h as f32;

            for &mb in main_subject_boxes {
                if u >= mb[0] && u <= mb[2] && v >= mb[1] && v <= mb[3] {
                    comp_has_main[lbl as usize] = true;
                }
            }
            for &bb in bystander_boxes {
                if u >= bb[0] && u <= bb[2] && v >= bb[1] && v <= bb[3] {
                    comp_has_bystander[lbl as usize] = true;
                }
            }

            let neighbors = [
                (cx > 0).then(|| cur - 1),
                (cx + 1 < w).then(|| cur + 1),
                (cy > 0).then(|| cur - w),
                (cy + 1 < h).then(|| cur + w),
            ];
            for nb in neighbors.into_iter().flatten() {
                if subj_grid[nb] >= 110.0 && labels[nb] == 0 {
                    labels[nb] = lbl;
                    queue.push_back(nb);
                }
            }
        }
    }

    let mut protected = vec![0.0f32; n];
    for i in 0..n {
        let lbl = labels[i] as usize;
        if lbl == 0 {
            continue;
        }
        let has_main = comp_has_main[lbl];
        let has_bystander = comp_has_bystander[lbl];

        if !has_bystander {
            // Pure foreground subject component (main person or non-human foreground object).
            protected[i] = subj_grid[i];
        } else if has_main {
            // Shared touching component (e.g., bystander overlapping behind main subject's shoulder):
            // protect pixels closer to a main subject face than to any bystander face.
            let u = ((i % w) as f32 + 0.5) / w as f32;
            let v = ((i / w) as f32 + 0.5) / h as f32;
            let d_main = min_normalized_face_dist(u, v, main_subject_boxes);
            let d_byst = min_normalized_face_dist(u, v, bystander_boxes);
            if d_main <= d_byst {
                protected[i] = subj_grid[i];
            }
        }
        // Else: disconnected component belonging solely to a bystander -> leave unprotected (0.0)
        // so the bystander can actually be masked and inpainted away.
    }

    // Always unconditionally protect every main foreground subject's own face & torso envelope.
    for &mb in main_subject_boxes {
        let mut main_sil = vec![0.0f32; n];
        paint_head_and_torso_silhouette(&mut main_sil, w, h, mb);
        for i in 0..n {
            if main_sil[i] > 0.35 {
                protected[i] = protected[i].max(subj_grid[i]).max(main_sil[i] * 255.0);
            }
        }
    }

    protected
}

fn min_normalized_face_dist(u: f32, v: f32, boxes: &[[f32; 4]]) -> f32 {
    boxes
        .iter()
        .map(|b| {
            let fw = (b[2] - b[0]).max(0.02);
            let fh = (b[3] - b[1]).max(0.02);
            let cx = 0.5 * (b[0] + b[2]);
            let cy = 0.5 * (b[1] + b[3]) + 0.5 * fh;
            let dx = (u - cx) / (1.2 * fw);
            let dy = (v - cy) / (2.0 * fh);
            (dx * dx + dy * dy).sqrt()
        })
        .fold(f32::INFINITY, f32::min)
}

/// Paints a smooth head-and-torso silhouette for a detected face box `[u0, v0, u1, v1]`
/// (`width * 2.4`, extending `0.35 * fh` above the head and `3.8 * fh` below the chin).
fn paint_head_and_torso_silhouette(buf: &mut [f32], w: usize, h: usize, face_box: [f32; 4]) {
    let [u0, v0, u1, v1] = face_box;
    let fw = (u1 - u0).max(0.01);
    let fh = (v1 - v0).max(0.01);
    let cx = 0.5 * (u0 + u1);

    let head_top = (v0 - 0.35 * fh).max(0.0);
    let head_bot = (v1 + 0.12 * fh).min(1.0);
    let head_cy = 0.5 * (head_top + head_bot);
    let head_rx = 0.78 * fw;
    let head_ry = (0.5 * (head_bot - head_top)).max(0.01);

    let neck_cy = v1 + 0.20 * fh;
    let neck_rx = 0.45 * fw;
    let neck_ry = 0.28 * fh;

    let torso_top = v1 + 0.22 * fh;
    let torso_bot = (v1 + 3.8 * fh).min(1.0);
    let torso_half_w = 1.2 * fw; // total width = 2.4 * fw

    let min_x = (((cx - torso_half_w - 0.03).max(0.0)) * w as f32).floor() as usize;
    let max_x = (((cx + torso_half_w + 0.03).min(1.0)) * w as f32).ceil() as usize;
    let min_y = (((head_top - 0.03).max(0.0)) * h as f32).floor() as usize;
    let max_y = (((torso_bot + 0.03).min(1.0)) * h as f32).ceil() as usize;

    for y in min_y..max_y.min(h) {
        let v = (y as f32 + 0.5) / h as f32;
        let row = y * w;
        for x in min_x..max_x.min(w) {
            let u = (x as f32 + 0.5) / w as f32;

            // 1. Head + hair oval.
            let hd = (((u - cx) / head_rx).powi(2) + ((v - head_cy) / head_ry).powi(2)).sqrt();
            let head_cov = 1.0 - smoothstep(0.88, 1.10, hd);

            // 2. Neck bridge.
            let nd = (((u - cx) / neck_rx).powi(2) + ((v - neck_cy) / neck_ry).powi(2)).sqrt();
            let neck_cov = 1.0 - smoothstep(0.85, 1.10, nd);

            // 3. Shoulders + torso rounded silhouette spanning torso_top..torso_bot.
            let torso_cov = if torso_bot > torso_top + 1e-4 {
                let t = ((v - torso_top) / (torso_bot - torso_top)).clamp(0.0, 1.0);
                // Rounded shoulder roll-in at top, slight natural taper toward waist/hips.
                let shoulder_curve = smoothstep(0.0, 0.16, t);
                let width_factor = (0.55 + 0.45 * shoulder_curve) * (1.0 - 0.10 * t);
                let cur_hw = (torso_half_w * width_factor).max(0.01);
                let dx = (u - cx).abs() / cur_hw;

                let horiz = 1.0 - smoothstep(0.88, 1.08, dx);
                let vert_top = smoothstep(torso_top - 0.10 * fh, torso_top + 0.08 * fh, v);
                let vert_bot = if torso_bot >= 0.995 {
                    1.0
                } else {
                    1.0 - smoothstep(torso_bot - 0.12 * fh, torso_bot + 0.06 * fh, v)
                };
                horiz * vert_top * vert_bot
            } else {
                0.0
            };

            let cov = head_cov.max(neck_cov).max(torso_cov);
            if cov > buf[row + x] {
                buf[row + x] = cov;
            }
        }
    }
}
