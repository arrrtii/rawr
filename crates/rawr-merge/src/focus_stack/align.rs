//! Ward MTB translation alignment and coarse-to-fine NCC focus-breathing scale compensation.

use super::FocusStackOptions;
use crate::hdr::MtbPyramid;
use crate::linear::{LinearFrame, rec2020_luminance};
use rayon::prelude::*;
use tracing::debug;

/// Maximum image dimension used for downsampled grayscale NCC focus-breathing estimation.
pub(super) const BREATHING_MAX_DIM: usize = 256;

/// Lower and upper bounds for radial focus-breathing isotropic scale search.
const BREATHING_MIN_SCALE: f32 = 0.96;
const BREATHING_MAX_SCALE: f32 = 1.04;

/// Coarse grid step for Stage 1 of the focus-breathing scale search (17 samples over `[0.96, 1.04]`).
const BREATHING_COARSE_STEP: f32 = 0.005;

/// Golden-section termination bracket width for Stage 2 refinement (`< 0.0005` precision).
const BREATHING_REFINE_TOL: f32 = 0.0004;

/// Minimum radial scale deviation from `1.0` required before applying bilinear resampling
/// (avoids unnecessary softening on perfectly matched tripod/telecentric frames).
pub(super) const BREATHING_APPLY_THRESHOLD: f32 = 0.0015;

/// Minimum NCC correlation gain over `scale = 1.0` required to accept a non-unit scale
/// (prevents flat/gradient-dominated or slight-MTB-jitter frames from triggering spurious warping).
const BREATHING_MIN_NCC_GAIN: f64 = 1.5e-3;

/// Minimum interior ROI dimension required for reliable focus-breathing NCC estimation.
const BREATHING_MIN_ROI_DIM: usize = 8;

/// Step 1: Select middle frame as geometry reference and optionally estimate Ward MTB
/// translation + coarse-to-fine NCC focus-breathing radial scale compensation.
pub(super) fn estimate_alignment(
    frames: &[LinearFrame],
    w: usize,
    h: usize,
    opts: &FocusStackOptions,
) -> (usize, Vec<(i32, i32)>, Vec<f32>) {
    let ref_idx = frames.len() / 2;
    let shifts: Vec<(i32, i32)> = if opts.align_frames {
        let ref_pyr = MtbPyramid::from_frame(&frames[ref_idx]);
        (0..frames.len())
            .map(|i| {
                if i == ref_idx {
                    (0, 0)
                } else {
                    let tgt_pyr = MtbPyramid::from_frame(&frames[i]);
                    ref_pyr.align(&tgt_pyr)
                }
            })
            .collect()
    } else {
        vec![(0, 0); frames.len()]
    };

    let scales: Vec<f32> = if opts.align_frames && opts.compensate_breathing {
        let (dw, dh, ref_small) =
            downsample_log_luma(&frames[ref_idx].rgb, w, h, BREATHING_MAX_DIM);
        (0..frames.len())
            .map(|i| {
                if i == ref_idx {
                    1.0
                } else {
                    let (_, _, tgt_small) =
                        downsample_log_luma(&frames[i].rgb, w, h, BREATHING_MAX_DIM);
                    estimate_breathing_scale(&ref_small, &tgt_small, dw, dh, w, h, shifts[i])
                }
            })
            .collect()
    } else {
        vec![1.0; frames.len()]
    };

    debug!(
        "Focus stack ref_idx={ref_idx}, align_frames={}, compensate_breathing={}, MTB shifts={shifts:?}, scales={scales:?}",
        opts.align_frames, opts.compensate_breathing
    );

    (ref_idx, shifts, scales)
}

/// Translates `rgb` by `(dx, dy)` using clamp-to-edge sampling so border pixels never go black.
/// Matches the Ward MTB convention: output `(x, y)` samples input `(x + dx, y + dy)`.
pub(super) fn shift_frame_clamped(
    rgb: &[[f32; 3]],
    w: usize,
    h: usize,
    dx: i32,
    dy: i32,
) -> Vec<[f32; 3]> {
    let max_x = (w as i32) - 1;
    let max_y = (h as i32) - 1;
    let mut out = vec![[0.0f32; 3]; w * h];

    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let sy = ((y as i32) + dy).clamp(0, max_y) as usize;
            let src_row = &rgb[sy * w..(sy + 1) * w];
            for (x, dst) in dst_row.iter_mut().enumerate() {
                let sx = ((x as i32) + dx).clamp(0, max_x) as usize;
                *dst = src_row[sx];
            }
        });

    out
}

/// Applies a single combined isotropic radial scale around the image center plus translation
/// `(dx, dy)` using `rayon`-parallel clamp-to-edge bilinear interpolation.
/// Output pixel `(x, y)` samples input at `(cx + (x - cx) * scale + dx, cy + (y - cy) * scale + dy)`.
pub(super) fn warp_frame_scale_shift_bilinear(
    rgb: &[[f32; 3]],
    w: usize,
    h: usize,
    dx: f32,
    dy: f32,
    scale: f32,
) -> Vec<[f32; 3]> {
    let cx = (w.saturating_sub(1) as f32) * 0.5;
    let cy = (h.saturating_sub(1) as f32) * 0.5;
    let max_x = (w - 1) as f32;
    let max_y = (h - 1) as f32;
    let mut out = vec![[0.0f32; 3]; w * h];

    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let sy = (cy + (y as f32 - cy) * scale + dy).clamp(0.0, max_y);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(h - 1);
            let fy = sy - y0 as f32;
            let one_fy = 1.0 - fy;

            let row0 = &rgb[y0 * w..(y0 + 1) * w];
            let row1 = &rgb[y1 * w..(y1 + 1) * w];

            for (x, dst) in dst_row.iter_mut().enumerate() {
                let sx = (cx + (x as f32 - cx) * scale + dx).clamp(0.0, max_x);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(w - 1);
                let fx = sx - x0 as f32;
                let one_fx = 1.0 - fx;

                let w00 = one_fx * one_fy;
                let w10 = fx * one_fy;
                let w01 = one_fx * fy;
                let w11 = fx * fy;

                let p00 = row0[x0];
                let p10 = row0[x1];
                let p01 = row1[x0];
                let p11 = row1[x1];

                *dst = [
                    w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0],
                    w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1],
                    w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2],
                ];
            }
        });

    out
}

/// Downsamples an RGB Linear Rec.2020 frame into a `<= max_dim` grayscale plane for NCC
/// focus-breathing estimation.
///
/// Band-limiting Gaussian smoothing is performed in **linear luminance** before log compression
/// (`ln(1 + 16 * Y)`): optical defocus conserves mean linear radiance, whereas applying `ln`
/// before smoothing would introduce a Jensen's-inequality brightness drop in sharp textured zones
/// relative to defocused zones.
pub(super) fn downsample_log_luma(
    rgb: &[[f32; 3]],
    w: usize,
    h: usize,
    max_dim: usize,
) -> (usize, usize, Vec<f32>) {
    let (dw, dh) = if w <= max_dim && h <= max_dim {
        (w, h)
    } else if w >= h {
        let dw = max_dim;
        let dh = ((h as u64 * max_dim as u64) / (w as u64)).max(1) as usize;
        (dw, dh)
    } else {
        let dh = max_dim;
        let dw = ((w as u64 * max_dim as u64) / (h as u64)).max(1) as usize;
        (dw, dh)
    };

    let mut linear_small = vec![0.0f32; dw * dh];
    if dw == w && dh == h {
        linear_small
            .par_iter_mut()
            .zip(rgb.par_iter())
            .for_each(|(dst, &px)| {
                let y = rec2020_luminance(px);
                *dst = if y.is_finite() { y.max(0.0) } else { 0.0 };
            });
    } else {
        linear_small
            .par_chunks_exact_mut(dw)
            .enumerate()
            .for_each(|(oy, dst_row)| {
                let y0 = (oy * h) / dh;
                let y1 = (((oy + 1) * h) / dh).max(y0 + 1).min(h);
                for (ox, dst) in dst_row.iter_mut().enumerate() {
                    let x0 = (ox * w) / dw;
                    let x1 = (((ox + 1) * w) / dw).max(x0 + 1).min(w);
                    let mut sum = 0.0f64;
                    let mut count = 0usize;
                    for sy in y0..y1 {
                        let src_row = &rgb[sy * w..(sy + 1) * w];
                        for &px in &src_row[x0..x1] {
                            let y = rec2020_luminance(px);
                            if y.is_finite() && y > 0.0 {
                                sum += f64::from(y);
                            }
                            count += 1;
                        }
                    }
                    *dst = (sum / count.max(1) as f64) as f32;
                }
            });
    }

    // Two passes of separable 5-tap `[1, 4, 6, 4, 1] / 16` Gaussian smoothing (`sigma ≈ 1.41px`)
    // in linear light remove sharp-vs-blurred DoF texture mismatch while conserving exact mean
    // radiance, then log-compress so specular HDR highlights cannot dominate NCC variance.
    let pass1 = smooth_gaussian_5tap(&linear_small, dw, dh);
    let mut smoothed = smooth_gaussian_5tap(&pass1, dw, dh);
    for v in &mut smoothed {
        *v = (16.0 * v.max(0.0)).ln_1p();
    }
    (dw, dh, smoothed)
}

/// Single-pass separable 5-tap `[1, 4, 6, 4, 1] / 16` Gaussian smoothing with clamp-to-edge.
fn smooth_gaussian_5tap(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let max_x = (w as isize) - 1;
    let max_y = (h as isize) - 1;

    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        let src_row = &src[y * w..(y + 1) * w];
        let dst_row = &mut tmp[y * w..(y + 1) * w];
        for (x, dst) in dst_row.iter_mut().enumerate() {
            let ix = x as isize;
            let s = |o: isize| src_row[(ix + o).clamp(0, max_x) as usize];
            *dst = 0.0625 * (s(-2) + s(2)) + 0.25 * (s(-1) + s(1)) + 0.375 * s(0);
        }
    }

    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let iy = y as isize;
        let r_m2 = &tmp[(iy - 2).clamp(0, max_y) as usize * w..];
        let r_m1 = &tmp[(iy - 1).clamp(0, max_y) as usize * w..];
        let r_0 = &tmp[y * w..];
        let r_p1 = &tmp[(iy + 1).clamp(0, max_y) as usize * w..];
        let r_p2 = &tmp[(iy + 2).clamp(0, max_y) as usize * w..];
        let dst_row = &mut out[y * w..(y + 1) * w];
        for (x, dst) in dst_row.iter_mut().enumerate() {
            *dst = 0.0625 * (r_m2[x] + r_p2[x]) + 0.25 * (r_m1[x] + r_p1[x]) + 0.375 * r_0[x];
        }
    }

    out
}

/// Estimates the optimal isotropic radial focus-breathing scale `s in [0.96, 1.04]` around the
/// image center that maximizes Zero-Mean Normalized Cross-Correlation (NCC) between `ref_small`
/// and `tgt_small` (after applying MTB shift `(dx, dy)` mapped into downsampled coordinates).
///
/// Uses a 2-stage coarse grid (`0.005` step) + golden-section refinement (`< 0.0005` precision).
/// Returns `1.0` when `|s - 1.0| <= 0.0015` or when correlation does not meaningfully improve.
pub(super) fn estimate_breathing_scale(
    ref_small: &[f32],
    tgt_small: &[f32],
    dw: usize,
    dh: usize,
    full_w: usize,
    full_h: usize,
    mtb_shift: (i32, i32),
) -> f32 {
    if dw < BREATHING_MIN_ROI_DIM || dh < BREATHING_MIN_ROI_DIM {
        return 1.0;
    }

    let dx_s = (mtb_shift.0 as f32) * (dw as f32 / full_w as f32);
    let dy_s = (mtb_shift.1 as f32) * (dh as f32 / full_h as f32);
    let cx = ((dw - 1) as f32) * 0.5;
    let cy = ((dh - 1) as f32) * 0.5;
    let max_x = (dw - 1) as f32;
    let max_y = (dh - 1) as f32;

    // Fixed interior ROI guaranteed to sample strictly in-bounds across all `s in [0.96, 1.04]`,
    // eliminating clamp-to-edge border bias during NCC evaluation.
    let valid_axis = |center: f32, max_c: f32, shift: f32| -> Option<(usize, usize)> {
        let mut lo = 0.0f32;
        let mut hi = max_c;
        for s in [BREATHING_MIN_SCALE, BREATHING_MAX_SCALE] {
            let u_lo = center - (center + shift) / s;
            let u_hi = center + (max_c - center - shift) / s;
            lo = lo.max(u_lo);
            hi = hi.min(u_hi);
        }
        let i_lo = lo.ceil().max(0.0) as usize;
        let hi_floor = hi.floor().min(max_c);
        if !hi_floor.is_finite() || hi_floor < i_lo as f32 {
            return None;
        }
        let i_hi = hi_floor as usize;
        if i_hi + 1 - i_lo < BREATHING_MIN_ROI_DIM {
            None
        } else {
            Some((i_lo, i_hi))
        }
    };

    let Some((x0, x1)) = valid_axis(cx, max_x, dx_s) else {
        return 1.0;
    };
    let Some((y0, y1)) = valid_axis(cy, max_y, dy_s) else {
        return 1.0;
    };

    let roi_w = x1 - x0 + 1;
    let roi_h = y1 - y0 + 1;
    let n = (roi_w * roi_h) as f64;

    // Precompute zero-mean reference ROI and its sum of squares once.
    let mut ref_sum = 0.0f64;
    for y in y0..=y1 {
        let row = &ref_small[y * dw..(y + 1) * dw];
        for &v in &row[x0..=x1] {
            ref_sum += f64::from(v);
        }
    }
    let ref_mean = ref_sum / n;

    let mut ref_zm = Vec::with_capacity(roi_w * roi_h);
    let mut ref_ss = 0.0f64;
    for y in y0..=y1 {
        let row = &ref_small[y * dw..(y + 1) * dw];
        for &v in &row[x0..=x1] {
            let d = f64::from(v) - ref_mean;
            ref_zm.push(d);
            ref_ss += d * d;
        }
    }
    if ref_ss <= 1e-12 {
        return 1.0;
    }

    let eval_ncc = |scale: f32| -> f64 {
        let mut sum_t = 0.0f64;
        let mut sum_t2 = 0.0f64;
        let mut sum_rt = 0.0f64;
        let mut idx = 0usize;

        for y in y0..=y1 {
            let sy = (cy + (y as f32 - cy) * scale + dy_s).clamp(0.0, max_y);
            let iy0 = sy.floor() as usize;
            let iy1 = (iy0 + 1).min(dh - 1);
            let fy = sy - iy0 as f32;
            let one_fy = 1.0 - fy;

            let row0 = &tgt_small[iy0 * dw..(iy0 + 1) * dw];
            let row1 = &tgt_small[iy1 * dw..(iy1 + 1) * dw];

            for x in x0..=x1 {
                let sx = (cx + (x as f32 - cx) * scale + dx_s).clamp(0.0, max_x);
                let ix0 = sx.floor() as usize;
                let ix1 = (ix0 + 1).min(dw - 1);
                let fx = sx - ix0 as f32;
                let one_fx = 1.0 - fx;

                let top = row0[ix0] * one_fx + row0[ix1] * fx;
                let bot = row1[ix0] * one_fx + row1[ix1] * fx;
                let t = f64::from(top * one_fy + bot * fy);

                sum_t += t;
                sum_t2 += t * t;
                sum_rt += ref_zm[idx] * t;
                idx += 1;
            }
        }

        let tgt_ss = (sum_t2 - (sum_t * sum_t) / n).max(0.0);
        if tgt_ss <= 1e-12 {
            0.0
        } else {
            sum_rt / (ref_ss * tgt_ss).sqrt()
        }
    };

    // Stage 1: Coarse grid search over `[0.96, 1.04]` in `0.005` steps (17 samples, includes `1.0`).
    let num_steps =
        ((BREATHING_MAX_SCALE - BREATHING_MIN_SCALE) / BREATHING_COARSE_STEP).round() as usize;
    let mut best_scale = 1.0f32;
    let mut best_ncc = f64::NEG_INFINITY;
    let mut base_ncc = 0.0f64;

    for step in 0..=num_steps {
        let s = if step == num_steps / 2 {
            1.0
        } else {
            (BREATHING_MIN_SCALE + step as f32 * BREATHING_COARSE_STEP)
                .clamp(BREATHING_MIN_SCALE, BREATHING_MAX_SCALE)
        };
        let score = eval_ncc(s);
        if (s - 1.0).abs() < 1e-6 {
            base_ncc = score;
        }
        if score > best_ncc {
            best_ncc = score;
            best_scale = s;
        }
    }

    // Stage 2: Golden-section refinement around the coarse winner down to `< 0.0005` precision.
    let mut lo = (best_scale - BREATHING_COARSE_STEP).max(BREATHING_MIN_SCALE);
    let mut hi = (best_scale + BREATHING_COARSE_STEP).min(BREATHING_MAX_SCALE);
    let inv_phi: f32 = 0.618_034;

    let mut c = hi - inv_phi * (hi - lo);
    let mut d = lo + inv_phi * (hi - lo);
    let mut fc = eval_ncc(c);
    let mut fd = eval_ncc(d);

    while (hi - lo) > BREATHING_REFINE_TOL {
        if fc > fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - inv_phi * (hi - lo);
            fc = eval_ncc(c);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + inv_phi * (hi - lo);
            fd = eval_ncc(d);
        }
    }

    let mid = 0.5 * (lo + hi);
    for (cand_s, cand_score) in [(c, fc), (d, fd), (mid, eval_ncc(mid))] {
        if cand_score > best_ncc {
            best_ncc = cand_score;
            best_scale = cand_s;
        }
    }

    if (best_scale - 1.0).abs() <= BREATHING_APPLY_THRESHOLD
        || best_ncc <= base_ncc + BREATHING_MIN_NCC_GAIN
    {
        1.0
    } else {
        best_scale
    }
}
