//! Ward (2003) Median Threshold Bitmap (MTB) luminance pyramid alignment.

use crate::linear::LinearFrame;
use rayon::prelude::*;

/// Reusable Ward (2003) luminance pyramid for Median Threshold Bitmap (MTB) alignment.
///
/// Building the reference pyramid once via [`MtbPyramid::from_frame`] avoids rebuilding it
/// for every bracket or focus-stack slice.
pub struct MtbPyramid {
    levels: Vec<LumaLevel>,
}

impl MtbPyramid {
    /// Builds a reusable MTB luminance pyramid from a [`LinearFrame`].
    pub fn from_frame(frame: &LinearFrame) -> Self {
        let luma = frame.luminance();
        Self::from_luma(&luma, frame.width, frame.height)
    }

    /// Builds a reusable MTB luminance pyramid from a precomputed luminance plane.
    pub fn from_luma(luma: &[f32], width: u32, height: u32) -> Self {
        let max_levels = mtb_pyramid_levels(width, height);
        Self {
            levels: build_luma_pyramid(luma, width, height, max_levels),
        }
    }

    /// Returns the number of pyramid levels in this pyramid.
    pub fn levels(&self) -> usize {
        self.levels.len()
    }

    /// Estimates the integer pixel shift `(dx, dy)` aligning `target` onto `self`.
    pub fn align(&self, target: &Self) -> (i32, i32) {
        align_mtb_pyramids(&self.levels, &target.levels)
    }
}

/// Estimates the integer pixel shift `(dx, dy)` between two frames using
/// Greg Ward's (2003) dynamic-depth (4–6 level) Median Threshold Bitmap (MTB) image pyramid.
///
/// Sign convention: `target(x + dx, y + dy)` aligns with `reference(x, y)`.
/// Equivalently, if the scene content in `target` was shifted by `(+dx, +dy)` relative
/// to `reference`, this function returns `(+dx, +dy)`.
pub fn estimate_mtb_shift(reference: &LinearFrame, target: &LinearFrame) -> (i32, i32) {
    if reference.width != target.width
        || reference.height != target.height
        || reference.width == 0
        || reference.height == 0
    {
        return (0, 0);
    }
    let ref_pyr = MtbPyramid::from_frame(reference);
    let tgt_pyr = MtbPyramid::from_frame(target);
    ref_pyr.align(&tgt_pyr)
}

#[inline]
pub(super) fn mtb_pyramid_levels(width: u32, height: u32) -> usize {
    let long_edge = width.max(height);
    if long_edge >= 6000 {
        6
    } else if long_edge >= 3000 {
        5
    } else {
        4
    }
}

struct LumaLevel {
    width: usize,
    height: usize,
    data: Vec<f32>,
}

struct MtbBitmaps {
    width: usize,
    height: usize,
    /// `1` where pixel luminance > median, `0` otherwise.
    tb: Vec<u8>,
    /// `1` where pixel is well separated from the median (included in XOR error), `0` if excluded.
    eb: Vec<u8>,
}

fn build_luma_pyramid(luma: &[f32], width: u32, height: u32, max_levels: usize) -> Vec<LumaLevel> {
    let mut levels = Vec::with_capacity(max_levels);
    levels.push(LumaLevel {
        width: width as usize,
        height: height as usize,
        data: luma.to_vec(),
    });

    while levels.len() < max_levels {
        let prev = levels.last().expect("pyramid has at least level 0");
        let nw = prev.width / 2;
        let nh = prev.height / 2;
        if nw < 8 || nh < 8 {
            break;
        }
        let mut next = vec![0.0f32; nw * nh];
        next.par_chunks_exact_mut(nw)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let r0 = (2 * y) * prev.width;
                let r1 = (2 * y + 1) * prev.width;
                for (x, dst) in dst_row.iter_mut().enumerate() {
                    let x0 = 2 * x;
                    *dst = 0.25
                        * (prev.data[r0 + x0]
                            + prev.data[r0 + x0 + 1]
                            + prev.data[r1 + x0]
                            + prev.data[r1 + x0 + 1]);
                }
            });
        levels.push(LumaLevel {
            width: nw,
            height: nh,
            data: next,
        });
    }

    levels
}

/// Selects a shared quantile `q` (defaulting to `0.5` for standard Ward MTB) that
/// lies strictly inside the unclipped, non-zero intensity range of BOTH frames so
/// extreme ±3 EV brackets trace the exact same iso-luminance contour.
fn select_common_mtb_quantile(ref_level: &LumaLevel, tgt_level: &LumaLevel) -> f32 {
    let bounds = |data: &[f32]| -> (f32, f32) {
        if data.is_empty() {
            return (0.0, 1.0);
        }
        let step = (data.len() / 65_536).max(1);
        let mut zeros = 0usize;
        let mut clipped = 0usize;
        let mut total = 0usize;
        for &v in data.iter().step_by(step) {
            if v <= 1e-4 {
                zeros += 1;
            } else if v >= 0.95 {
                clipped += 1;
            }
            total += 1;
        }
        let n = total.max(1) as f32;
        (zeros as f32 / n, 1.0 - clipped as f32 / n)
    };

    let (r_lo, r_hi) = bounds(&ref_level.data);
    let (t_lo, t_hi) = bounds(&tgt_level.data);
    let q_lo = r_lo.max(t_lo);
    let q_hi = r_hi.min(t_hi);

    if q_hi > q_lo + 0.16 {
        0.5f32.clamp(q_lo + 0.08, q_hi - 0.08)
    } else if q_hi > q_lo + 0.04 {
        (0.5 * (q_lo + q_hi)).clamp(0.05, 0.95)
    } else {
        0.5
    }
}

/// Fast quantile estimator using a bounded `<= 65,536`-sample strided pass instead of
/// cloning and sorting tens of millions of floats on a single thread.
fn estimate_luma_quantile(data: &[f32], quantile: f32) -> f32 {
    let n = data.len();
    if n == 0 {
        return 0.0;
    }
    const MAX_QUANTILE_SAMPLES: usize = 65_536;
    let step = (n / MAX_QUANTILE_SAMPLES).max(1);
    let mut sample: Vec<f32> = if step == 1 {
        data.to_vec()
    } else {
        data.iter().step_by(step).copied().collect()
    };
    let m = sample.len();
    let idx = ((quantile.clamp(0.02, 0.98) * (m - 1) as f32).round() as usize).min(m - 1);
    let (_, threshold_ref, _) = sample.select_nth_unstable_by(idx, f32::total_cmp);
    *threshold_ref
}

fn build_mtb(level: &LumaLevel, quantile: f32) -> MtbBitmaps {
    let n = level.data.len();
    if n == 0 {
        return MtbBitmaps {
            width: level.width,
            height: level.height,
            tb: Vec::new(),
            eb: Vec::new(),
        };
    }

    let threshold = estimate_luma_quantile(&level.data, quantile);

    let log_thr = (threshold + 1e-5).log2();
    let mut tb = vec![0u8; n];
    let mut eb = vec![0u8; n];

    let excl_ev = 0.08f32;
    let included: usize = tb
        .par_iter_mut()
        .zip(eb.par_iter_mut())
        .zip(level.data.par_iter())
        .map(|((dst_tb, dst_eb), &v)| {
            *dst_tb = u8::from(v > threshold);
            let dist = ((v + 1e-5).log2() - log_thr).abs();
            let keep = dist > excl_ev;
            *dst_eb = u8::from(keep);
            usize::from(keep)
        })
        .sum();

    // If the scene is very low contrast and too many pixels were excluded, tighten tolerance.
    if included * 10 < n {
        eb.par_iter_mut()
            .zip(level.data.par_iter())
            .for_each(|(dst_eb, &v)| {
                let dist = ((v + 1e-5).log2() - log_thr).abs();
                *dst_eb = u8::from(dist > 0.015);
            });
    }

    MtbBitmaps {
        width: level.width,
        height: level.height,
        tb,
        eb,
    }
}

fn align_mtb_pyramids(ref_pyr: &[LumaLevel], tgt_pyr: &[LumaLevel]) -> (i32, i32) {
    let num_levels = ref_pyr.len().min(tgt_pyr.len());
    if num_levels == 0 {
        return (0, 0);
    }

    let mut shift_x = 0i32;
    let mut shift_y = 0i32;

    for lvl in (0..num_levels).rev() {
        let q = select_common_mtb_quantile(&ref_pyr[lvl], &tgt_pyr[lvl]);
        let ref_mtb = build_mtb(&ref_pyr[lvl], q);
        let tgt_mtb = build_mtb(&tgt_pyr[lvl], q);

        // Double accumulated shift when descending from a coarser level.
        if lvl + 1 < num_levels {
            shift_x *= 2;
            shift_y *= 2;
        }

        // Allow wider search at the coarsest level:
        // 4 levels (radius 2) -> ±23 px, 5 levels -> ±47 px, 6 levels (radius 3) -> ±127 px.
        let radius = if lvl + 1 == num_levels {
            if num_levels >= 6 { 3 } else { 2 }
        } else {
            1
        };
        let max_sx = ((ref_mtb.width as i32) / 4).max(1);
        let max_sy = ((ref_mtb.height as i32) / 4).max(1);

        let mut best_err = f64::INFINITY;
        let mut best_dx = shift_x;
        let mut best_dy = shift_y;

        for dy in -radius..=radius {
            let cy = (shift_y + dy).clamp(-max_sy, max_sy);
            for dx in -radius..=radius {
                let cx = (shift_x + dx).clamp(-max_sx, max_sx);
                let err = mtb_xor_error(&ref_mtb, &tgt_mtb, cx, cy);
                if err < best_err
                    || ((err - best_err).abs() < 1e-12
                        && (cx * cx + cy * cy) < (best_dx * best_dx + best_dy * best_dy))
                {
                    best_err = err;
                    best_dx = cx;
                    best_dy = cy;
                }
            }
        }

        shift_x = best_dx;
        shift_y = best_dy;
    }

    (shift_x, shift_y)
}

fn mtb_xor_error(reference: &MtbBitmaps, target: &MtbBitmaps, dx: i32, dy: i32) -> f64 {
    let w = reference.width as i32;
    let h = reference.height as i32;

    let x_start = (-dx).max(0);
    let x_end = (w - dx).min(w);
    let y_start = (-dy).max(0);
    let y_end = (h - dy).min(h);

    if x_start >= x_end || y_start >= y_end {
        return 1.0;
    }

    let width = reference.width;
    let (mismatch, valid): (u64, u64) = (y_start..y_end)
        .into_par_iter()
        .map(|y| {
            let r_row = (y as usize) * width;
            let t_row = ((y + dy) as usize) * width;
            let mut row_mis = 0u64;
            let mut row_val = 0u64;
            for x in x_start..x_end {
                let ri = r_row + (x as usize);
                let ti = t_row + ((x + dx) as usize);
                let mask = reference.eb[ri] & target.eb[ti];
                row_val += u64::from(mask);
                row_mis += u64::from((reference.tb[ri] ^ target.tb[ti]) & mask);
            }
            (row_mis, row_val)
        })
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));

    if valid == 0 {
        1.0
    } else {
        (mismatch as f64) / (valid as f64)
    }
}
