//! Sensor CFA demosaicing kernels operating on pre-calibrated floating-point mosaic planes.

use super::CalibrationError;
use super::loader::alloc_zeroed;
use rawr_color::Mat3;
use rawr_core::CfaPattern;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

/// Demosaics a calibrated, white-balanced floating-point sensor plane into Linear Rec.2020 RGB.
///
/// When `clamp_non_negative` is `true` (uncalibrated RAW frames only), intermediate and
/// output values are clamped at `0.0` to match [`crate::LinearFrame::from_decoded`].
/// Calibrated frames pass `false` to preserve signed noise residuals around zero.
pub(crate) fn demosaic_plane_to_rec2020(
    plane: &[f32],
    dims: (usize, usize),
    cfa: &CfaPattern,
    cam_to_rec2020: Mat3,
    clamp_non_negative: bool,
    cancel: &AtomicBool,
) -> Result<Vec<[f32; 3]>, CalibrationError> {
    let (w, h) = dims;
    let pixel_count = w
        .checked_mul(h)
        .ok_or(CalibrationError::AllocationFailed { bytes: usize::MAX })?;
    let mut rgb = alloc_zeroed(pixel_count, [0.0f32; 3])?;

    let finish_rgb = |rec: [f32; 3]| -> [f32; 3] {
        if clamp_non_negative {
            [rec[0].max(0.0), rec[1].max(0.0), rec[2].max(0.0)]
        } else {
            rec
        }
    };

    match cfa {
        CfaPattern::Bayer2x2(_) => {
            rgb.par_chunks_exact_mut(w)
                .enumerate()
                .try_for_each(|(y, dst_row)| {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(CalibrationError::Cancelled);
                    }
                    for (x, dst) in dst_row.iter_mut().enumerate() {
                        let cam_rgb =
                            demosaic_bayer_mhc(plane, (w, h), cfa, x, y, clamp_non_negative);
                        *dst = finish_rgb(cam_to_rec2020.mul_vec(cam_rgb));
                    }
                    Ok(())
                })?;
        }
        CfaPattern::XTrans6x6(_) => {
            rgb.par_chunks_exact_mut(w)
                .enumerate()
                .try_for_each(|(y, dst_row)| {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(CalibrationError::Cancelled);
                    }
                    for (x, dst) in dst_row.iter_mut().enumerate() {
                        let cam_rgb = demosaic_xtrans_3x3(plane, (w, h), cfa, x, y);
                        *dst = finish_rgb(cam_to_rec2020.mul_vec(cam_rgb));
                    }
                    Ok(())
                })?;
        }
        CfaPattern::LinearRgb => {
            rgb.par_chunks_exact_mut(w)
                .zip(plane.par_chunks_exact(w))
                .try_for_each(|(dst_row, src_row)| {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(CalibrationError::Cancelled);
                    }
                    for (dst, &v) in dst_row.iter_mut().zip(src_row.iter()) {
                        *dst = finish_rgb(cam_to_rec2020.mul_vec([v, v, v]));
                    }
                    Ok(())
                })?;
        }
    }

    Ok(rgb)
}

/// Parity-preserving border reflection for Bayer CFA coordinates (`x & 1` / `y & 1` invariant).
#[inline]
fn mirror_coord(mut idx: isize, extent: usize) -> usize {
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

#[inline]
fn sample_mirrored(plane: &[f32], dims: (usize, usize), x: isize, y: isize) -> f32 {
    let (w, h) = dims;
    let sx = mirror_coord(x, w);
    let sy = mirror_coord(y, h);
    plane[sy * w + sx]
}

/// Malvar-He-Cutler (2004) 5x5 gradient-corrected linear demosaicing for 2x2 Bayer CFAs.
#[inline]
fn demosaic_bayer_mhc(
    plane: &[f32],
    dims: (usize, usize),
    cfa: &CfaPattern,
    x: usize,
    y: usize,
    clamp_non_negative: bool,
) -> [f32; 3] {
    let ix = x as isize;
    let iy = y as isize;
    let s = |dx: isize, dy: isize| sample_mirrored(plane, dims, ix + dx, iy + dy);

    let c = s(0, 0);
    let t = s(0, -1);
    let b = s(0, 1);
    let l = s(-1, 0);
    let r = s(1, 0);
    let tl = s(-1, -1);
    let tr = s(1, -1);
    let bl = s(-1, 1);
    let br = s(1, 1);
    let t2 = s(0, -2);
    let b2 = s(0, 2);
    let l2 = s(-2, 0);
    let r2 = s(2, 0);

    let clamp = |v: f32| if clamp_non_negative { v.max(0.0) } else { v };
    let color = cfa.color_at(x, y);
    let mut out = [0.0f32; 3];

    if color == 1 {
        let h_color = (cfa.color_at(x ^ 1, y) as usize).min(2);
        let v_color = 2 - h_color;
        let horiz =
            (5.0 * c + 4.0 * (l + r) - (tl + tr + bl + br) - (l2 + r2) + 0.5 * (t2 + b2)) * 0.125;
        let vert =
            (5.0 * c + 4.0 * (t + b) - (tl + tr + bl + br) - (t2 + b2) + 0.5 * (l2 + r2)) * 0.125;
        out[1] = c;
        out[h_color] = clamp(horiz);
        out[v_color] = clamp(vert);
    } else {
        let self_c = (color as usize).min(2);
        let opp_c = 2 - self_c;
        let g = (4.0 * c + 2.0 * (t + b + l + r) - (t2 + b2 + l2 + r2)) * 0.125;
        let opp = (6.0 * c + 2.0 * (tl + tr + bl + br) - 1.5 * (t2 + b2 + l2 + r2)) * 0.125;
        out[self_c] = c;
        out[1] = clamp(g);
        out[opp_c] = clamp(opp);
    }

    out
}

/// Distance-weighted demosaicing for Fujifilm 6x6 X-Trans sensors (3x3 interior,
/// expanding to 5x5 at borders where a clamped 3x3 may omit a channel).
#[inline]
fn demosaic_xtrans_3x3(
    plane: &[f32],
    dims: (usize, usize),
    cfa: &CfaPattern,
    x: usize,
    y: usize,
) -> [f32; 3] {
    let (w, h) = dims;
    let center_c = (cfa.color_at(x, y) as usize).min(2);
    let ix = x as isize;
    let iy = y as isize;

    let accumulate = |radius: isize| -> ([f32; 3], [f32; 3]) {
        let mut sums = [0.0f32; 3];
        let mut weights = [0.0f32; 3];
        for dy in -radius..=radius {
            let sy = (iy + dy).clamp(0, (h as isize) - 1) as usize;
            for dx in -radius..=radius {
                let sx = (ix + dx).clamp(0, (w as isize) - 1) as usize;
                let c = (cfa.color_at(sx, sy) as usize).min(2);
                let d2 = (dx * dx + dy * dy) as f32;
                let w_dist = 1.0 / (d2 + 0.5);
                sums[c] += plane[sy * w + sx] * w_dist;
                weights[c] += w_dist;
            }
        }
        (sums, weights)
    };

    let (mut sums, mut weights) = accumulate(1);
    if weights[0] == 0.0 || weights[1] == 0.0 || weights[2] == 0.0 {
        let (s2, w2) = accumulate(2);
        for c in 0..3 {
            if weights[c] == 0.0 {
                sums[c] = s2[c];
                weights[c] = w2[c];
            }
        }
    }

    let mut out = [
        if weights[0] > 0.0 {
            sums[0] / weights[0]
        } else {
            0.0
        },
        if weights[1] > 0.0 {
            sums[1] / weights[1]
        } else {
            0.0
        },
        if weights[2] > 0.0 {
            sums[2] / weights[2]
        } else {
            0.0
        },
    ];
    out[center_c] = plane[y * w + x];
    out
}
