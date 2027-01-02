//! TAN sky-coordinate astrophotography mosaic stitching in unbounded Linear Rec.2020.
//!
//! Projects calibrated panels with solved [`TanWcs`] metadata onto a unified
//! gnomonic celestial canvas (anchored to the first panel's pixel scale and
//! sky orientation), orders panels by overlap reachability from panel `0`,
//! robustly matches per-channel sky background offsets in overlap regions
//! while retaining signed linear signals, and feathers seams in bounded
//! `O(W * H)` memory (`16` bytes/pixel during accumulation).

mod geom;
#[cfg(test)]
mod tests;

use super::catalog::TanWcs;
use crate::LinearFrame;
use geom::{
    COORD_EPS, MIN_PROJ_W, Mat3, PanelPlan, build_overlap_order, plan_union_canvas, validate_panels,
};
use rawr_color::REC2020_TO_XYZ_D65;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use thiserror::Error;
use tracing::debug;

/// Maximum supported output mosaic pixel count (`64` megapixels).
pub const MAX_PIXELS: usize = 64_000_000;
/// Maximum supported edge length for input panels and the output mosaic canvas.
pub const MAX_EDGE: u32 = 65_535;

const MAX_PANELS: usize = 512;
const FEATHER_EPS: f64 = 1.0e-4;
const MAX_BG_SAMPLES: usize = 8192;
const MIN_BG_SAMPLES: usize = 64;
const MAD_TO_SIGMA: f32 = 1.482_602_2;
const TUKEY_C: f32 = 4.685;
const CANCEL_STRIDE: usize = 4096;

/// Typed domain errors returned by [`Mosaic`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum Error {
    #[error("astro mosaic operation cancelled")]
    Cancelled,
    #[error("astro mosaic accumulator was invalidated by an earlier cancellation")]
    Interrupted,
    #[error("at least {required} panels are required for a mosaic, got {actual}")]
    InsufficientPanels { required: usize, actual: usize },
    #[error("mosaic panel count {actual} exceeds limit of {max}")]
    TooManyPanels { max: usize, actual: usize },
    #[error("invalid WCS geometry for panel {index}: {reason}")]
    InvalidPanel { index: usize, reason: &'static str },
    #[error("mosaic sky geometry cannot be projected onto a single TAN plane: {reason}")]
    UnprojectableGeometry { reason: &'static str },
    #[error(
        "mosaic union canvas ({width}x{height}) exceeds limit ({MAX_EDGE} max edge, {MAX_PIXELS} max pixels)"
    )]
    CanvasTooLarge { width: u64, height: u64 },
    #[error("mosaic panels are disconnected: only {reachable} of {total} overlap from panel 0")]
    DisconnectedPanels { reachable: usize, total: usize },
    #[error("expected panel {expected} next in mosaic push order, got panel {actual}")]
    UnexpectedPanel { expected: usize, actual: usize },
    #[error("all mosaic panels have already been pushed")]
    AlreadyComplete,
    #[error(
        "panel {index} dimensions ({got_w}x{got_h}) do not match WCS ({expected_w}x{expected_h})"
    )]
    DimensionMismatch {
        index: usize,
        expected_w: u32,
        expected_h: u32,
        got_w: u32,
        got_h: u32,
    },
    #[error("panel {index} pixel buffer length {actual} does not match expected {expected}")]
    InvalidPixelBuffer {
        index: usize,
        expected: usize,
        actual: usize,
    },
    #[error("mosaic is incomplete: pushed {pushed} of {expected} panels")]
    IncompleteMosaic { pushed: usize, expected: usize },
    #[error("failed to allocate mosaic buffer ({bytes} bytes)")]
    AllocationFailed { bytes: usize },
}

/// Streaming TAN sky-coordinate mosaic compositor.
///
/// Feed panels one at a time in the order reported by [`Mosaic::order`] via
/// [`Mosaic::push`], then call [`Mosaic::finish`] to obtain the blended
/// [`LinearFrame`], unified output [`TanWcs`], and count of uncovered black
/// hole pixels.
pub struct Mosaic {
    output_wcs: TanWcs,
    order: Vec<usize>,
    panels: Vec<PanelPlan>,
    /// Row-major `[r_wsum, g_wsum, b_wsum, w_sum]` accumulator (`16` bytes/px).
    accum: Vec<[f32; 4]>,
    pushed_count: usize,
    interrupted: bool,
}

impl Mosaic {
    /// Validates all input TAN WCS solutions, computes the union celestial canvas
    /// anchored to `solutions[0]`'s scale and orientation, verifies overlap
    /// connectivity from panel `0`, and allocates the bounded streaming buffer.
    pub fn new(solutions: &[TanWcs], stop: &AtomicBool) -> Result<Self, Error> {
        check_cancel(stop)?;
        if solutions.len() < 2 {
            return Err(Error::InsufficientPanels {
                required: 2,
                actual: solutions.len(),
            });
        }
        if solutions.len() > MAX_PANELS {
            return Err(Error::TooManyPanels {
                max: MAX_PANELS,
                actual: solutions.len(),
            });
        }

        let validated = validate_panels(solutions, stop)?;
        let (output_wcs, quads, mut plans) = plan_union_canvas(&validated, stop)?;
        drop(validated);

        let (out_w, out_h) = (output_wcs.width as usize, output_wcs.height as usize);
        let order = build_overlap_order(&quads, &mut plans, out_w, out_h, stop)?;
        check_cancel(stop)?;
        let accum = try_alloc_vec(out_w * out_h, [0.0f32; 4])?;

        debug!(
            panels = plans.len(),
            width = output_wcs.width,
            height = output_wcs.height,
            order = ?order,
            "initialized astro TAN mosaic"
        );
        Ok(Self {
            output_wcs,
            order,
            panels: plans,
            accum,
            pushed_count: 0,
            interrupted: false,
        })
    }

    /// Returns the original solution indices ordered from panel `0` by
    /// maximum-overlap reachability so every pushed panel overlaps the
    /// already-accumulated canvas.
    #[inline]
    pub fn order(&self) -> &[usize] {
        &self.order
    }

    /// Reprojects, robustly background-matches, and feathers one panel onto
    /// the mosaic canvas. Panels must be pushed in the exact order returned by
    /// [`Mosaic::order`].
    pub fn push(
        &mut self,
        index: usize,
        image: &LinearFrame,
        stop: &AtomicBool,
    ) -> Result<(), Error> {
        check_cancel(stop)?;
        if self.interrupted {
            return Err(Error::Interrupted);
        }
        let Some(&expected) = self.order.get(self.pushed_count) else {
            return Err(Error::AlreadyComplete);
        };
        if index != expected {
            return Err(Error::UnexpectedPanel {
                expected,
                actual: index,
            });
        }

        let panel = &self.panels[index];
        if image.width != panel.width || image.height != panel.height {
            return Err(Error::DimensionMismatch {
                index,
                expected_w: panel.width,
                expected_h: panel.height,
                got_w: image.width,
                got_h: image.height,
            });
        }
        let expected_len = (panel.width as usize).saturating_mul(panel.height as usize);
        if image.rgb.len() != expected_len {
            return Err(Error::InvalidPixelBuffer {
                index,
                expected: expected_len,
                actual: image.rgb.len(),
            });
        }

        let bg_offset = if self.pushed_count == 0 {
            [0.0; 3]
        } else {
            self.estimate_background_offset(panel, image, stop)?
        };
        check_cancel(stop)?;

        let out_w = self.output_wcs.width as usize;
        let [bx0, by0, bx1, by1] = panel.canvas_bbox;
        let h = panel.out_to_panel;
        let (max_u, max_v) = (f64::from(panel.width - 1), f64::from(panel.height - 1));
        let feather_px = panel.feather_px;

        self.interrupted = true;
        self.accum[by0 * out_w..(by1 + 1) * out_w]
            .par_chunks_exact_mut(out_w)
            .enumerate()
            .try_for_each(|(dy, row)| {
                if stop.load(Ordering::Relaxed) {
                    return Err(Error::Cancelled);
                }
                let row_h = row_homography(&h, (by0 + dy) as f64);
                for (off, dst) in row[bx0..=bx1].iter_mut().enumerate() {
                    if off > 0 && off.is_multiple_of(CANCEL_STRIDE) && stop.load(Ordering::Relaxed)
                    {
                        return Err(Error::Cancelled);
                    }
                    if let Some((u, v, rgb)) =
                        sample_panel_pixel(&h, row_h, (bx0 + off) as f64, [max_u, max_v], image)
                    {
                        let w = feather_weight(u, v, max_u, max_v, feather_px);
                        dst[0] += w * (rgb[0] + bg_offset[0]);
                        dst[1] += w * (rgb[1] + bg_offset[1]);
                        dst[2] += w * (rgb[2] + bg_offset[2]);
                        dst[3] += w;
                    }
                }
                Ok(())
            })?;

        self.interrupted = false;
        self.pushed_count += 1;
        debug!(
            index,
            pushed = self.pushed_count,
            total = self.order.len(),
            bg_offset = ?bg_offset,
            "accumulated astro mosaic panel"
        );
        Ok(())
    }

    /// Normalizes the accumulated weighted mosaic into a [`LinearFrame`],
    /// returning `(frame, output_wcs, black_hole_count)`.
    pub fn finish(self, stop: &AtomicBool) -> Result<(LinearFrame, TanWcs, usize), Error> {
        check_cancel(stop)?;
        if self.interrupted {
            return Err(Error::Interrupted);
        }
        if self.pushed_count != self.order.len() {
            return Err(Error::IncompleteMosaic {
                pushed: self.pushed_count,
                expected: self.order.len(),
            });
        }

        let out_w = self.output_wcs.width as usize;
        let mut rgb = try_alloc_vec(self.accum.len(), [0.0f32; 3])?;
        let holes = rgb
            .par_chunks_exact_mut(out_w)
            .zip(self.accum.par_chunks_exact(out_w))
            .try_fold(
                || 0usize,
                |mut local_holes, (dst_row, src_row)| -> Result<usize, Error> {
                    if stop.load(Ordering::Relaxed) {
                        return Err(Error::Cancelled);
                    }
                    for (off, (dst, &acc)) in dst_row.iter_mut().zip(src_row.iter()).enumerate() {
                        if off > 0
                            && off.is_multiple_of(CANCEL_STRIDE)
                            && stop.load(Ordering::Relaxed)
                        {
                            return Err(Error::Cancelled);
                        }
                        if acc[3] > 0.0 && acc.iter().all(|v| v.is_finite()) {
                            let inv = 1.0 / acc[3];
                            let px = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
                            if is_finite_rgb(px) {
                                *dst = px;
                                continue;
                            }
                        }
                        *dst = [0.0; 3];
                        local_holes += 1;
                    }
                    Ok(local_holes)
                },
            )
            .try_reduce(|| 0usize, |a, b| Ok(a + b))?;

        debug!(
            width = self.output_wcs.width,
            height = self.output_wcs.height,
            holes,
            "finished astro TAN mosaic"
        );
        Ok((
            LinearFrame {
                width: self.output_wcs.width,
                height: self.output_wcs.height,
                rgb,
            },
            self.output_wcs,
            holes,
        ))
    }

    fn estimate_background_offset(
        &self,
        panel: &PanelPlan,
        image: &LinearFrame,
        stop: &AtomicBool,
    ) -> Result<[f32; 3], Error> {
        if panel.prior_overlaps.is_empty() {
            return Ok([0.0; 3]);
        }
        let total_area = panel
            .prior_overlaps
            .iter()
            .fold(0usize, |acc, &[x0, y0, x1, y1]| {
                acc.saturating_add((x1 - x0 + 1).saturating_mul(y1 - y0 + 1))
            });
        let mut step = ((total_area as f64 / MAX_BG_SAMPLES as f64).sqrt().ceil() as usize).max(1);
        let mut samples = Vec::with_capacity(MAX_BG_SAMPLES.min(total_area));
        loop {
            samples.clear();
            self.collect_overlap_samples(panel, image, step, &mut samples, stop)?;
            if samples.len() >= MIN_BG_SAMPLES || step == 1 {
                break;
            }
            step = (step / 2).max(1);
        }
        if samples.is_empty() {
            return Ok([0.0; 3]);
        }

        let mut lumas: Vec<f32> = samples.iter().map(|&(l, _)| l).collect();
        let med_luma = median(&mut lumas);
        for v in &mut lumas {
            *v = (*v - med_luma).abs();
        }
        let cap = med_luma + (3.5 * MAD_TO_SIGMA * median(&mut lumas)).max(1.0e-9);
        let use_filter =
            samples.iter().filter(|&&(l, _)| l <= cap).count() >= 16.min(samples.len().div_ceil(2));

        let mut diffs = Vec::with_capacity(samples.len());
        Ok(std::array::from_fn(|c| {
            diffs.clear();
            diffs.extend(
                samples
                    .iter()
                    .filter(|&&(l, _)| !use_filter || l <= cap)
                    .map(|&(_, d)| d[c]),
            );
            let loc = biweight_location(&mut diffs);
            if loc.is_finite() { loc } else { 0.0 }
        }))
    }

    fn collect_overlap_samples(
        &self,
        panel: &PanelPlan,
        image: &LinearFrame,
        step: usize,
        out: &mut Vec<(f32, [f32; 3])>,
        stop: &AtomicBool,
    ) -> Result<(), Error> {
        let out_w = self.output_wcs.width as usize;
        let bounds = [f64::from(panel.width - 1), f64::from(panel.height - 1)];
        let h = &panel.out_to_panel;
        for &[x0, y0, x1, y1] in &panel.prior_overlaps {
            for cy in (y0..=y1).step_by(step) {
                check_cancel(stop)?;
                let row_off = cy * out_w;
                let row_h = row_homography(h, cy as f64);
                for cx in (x0..=x1).step_by(step) {
                    let acc = self.accum[row_off + cx];
                    if acc[3] <= 0.0 || !acc[3].is_finite() {
                        continue;
                    }
                    let Some((_, _, panel_rgb)) =
                        sample_panel_pixel(h, row_h, cx as f64, bounds, image)
                    else {
                        continue;
                    };
                    let inv = 1.0 / acc[3];
                    let existing = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
                    let diff = [
                        existing[0] - panel_rgb[0],
                        existing[1] - panel_rgb[1],
                        existing[2] - panel_rgb[2],
                    ];
                    if is_finite_rgb(existing) && is_finite_rgb(diff) {
                        out.push((signed_luminance(existing), diff));
                        if out.len() >= MAX_BG_SAMPLES {
                            return Ok(());
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[inline]
pub(super) fn check_cancel(stop: &AtomicBool) -> Result<(), Error> {
    if stop.load(Ordering::Acquire) {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}

fn try_alloc_vec<T: Clone>(len: usize, value: T) -> Result<Vec<T>, Error> {
    let bytes = len
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(Error::AllocationFailed { bytes: usize::MAX })?;
    let mut vec = Vec::new();
    vec.try_reserve_exact(len)
        .map_err(|_| Error::AllocationFailed { bytes })?;
    vec.resize(len, value);
    Ok(vec)
}

#[inline]
fn row_homography(h: &Mat3, cy: f64) -> [f64; 3] {
    [
        h[0][1] * cy + h[0][2],
        h[1][1] * cy + h[1][2],
        h[2][1] * cy + h[2][2],
    ]
}

#[inline]
fn sample_panel_pixel(
    h: &Mat3,
    row_h: [f64; 3],
    cx: f64,
    bounds: [f64; 2],
    image: &LinearFrame,
) -> Option<(f64, f64, [f32; 3])> {
    let hw = row_h[2] + h[2][0] * cx;
    if hw <= MIN_PROJ_W {
        return None;
    }
    let inv_w = 1.0 / hw;
    let u = (row_h[0] + h[0][0] * cx) * inv_w;
    let v = (row_h[1] + h[1][0] * cx) * inv_w;
    let rim = 0.5 + COORD_EPS;
    if !(-rim..=bounds[0] + rim).contains(&u) || !(-rim..=bounds[1] + rim).contains(&v) {
        return None;
    }
    let (uc, vc) = (u.clamp(0.0, bounds[0]), v.clamp(0.0, bounds[1]));
    sample_bilinear_f64(image, uc, vc).map(|rgb| (uc, vc, rgb))
}

#[inline]
fn sample_bilinear_f64(frame: &LinearFrame, u: f64, v: f64) -> Option<[f32; 3]> {
    let (w, h) = (frame.width as usize, frame.height as usize);
    let (x0, y0) = (
        (u.floor() as usize).min(w - 1),
        (v.floor() as usize).min(h - 1),
    );
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (
        (u - x0 as f64).clamp(0.0, 1.0) as f32,
        (v - y0 as f64).clamp(0.0, 1.0) as f32,
    );
    let taps = [
        (frame.rgb[y0 * w + x0], (1.0 - fx) * (1.0 - fy)),
        (frame.rgb[y0 * w + x1], fx * (1.0 - fy)),
        (frame.rgb[y1 * w + x0], (1.0 - fx) * fy),
        (frame.rgb[y1 * w + x1], fx * fy),
    ];
    let mut out = [0.0f32; 3];
    for (p, weight) in taps {
        if weight == 0.0 {
            continue;
        }
        if !is_finite_rgb(p) {
            return None;
        }
        out[0] += p[0] * weight;
        out[1] += p[1] * weight;
        out[2] += p[2] * weight;
    }
    is_finite_rgb(out).then_some(out)
}

#[inline]
fn feather_weight(u: f64, v: f64, max_u: f64, max_v: f64, feather_px: f64) -> f32 {
    let axis = |coord: f64, max_c: f64| {
        let t = (coord.min(max_c - coord).max(0.0) / feather_px).clamp(0.0, 1.0);
        FEATHER_EPS + (1.0 - FEATHER_EPS) * (t * t * (3.0 - 2.0 * t))
    };
    (axis(u, max_u) * axis(v, max_v)) as f32
}

#[inline]
fn signed_luminance(rgb: [f32; 3]) -> f32 {
    let y = REC2020_TO_XYZ_D65.0[1];
    y[0] * rgb[0] + y[1] * rgb[1] + y[2] * rgb[2]
}

#[inline]
fn is_finite_rgb(rgb: [f32; 3]) -> bool {
    rgb[0].is_finite() && rgb[1].is_finite() && rgb[2].is_finite()
}

fn median(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mid = values.len() / 2;
    let hi = *values.select_nth_unstable_by(mid, f32::total_cmp).1;
    if !values.len().is_multiple_of(2) {
        hi
    } else {
        let lo = values[..mid]
            .iter()
            .copied()
            .max_by(f32::total_cmp)
            .unwrap_or(hi);
        0.5 * (lo + hi)
    }
}

fn biweight_location(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut loc = median(values);
    let mut devs = vec![0.0f32; values.len()];
    for _ in 0..5 {
        for (dst, &v) in devs.iter_mut().zip(values.iter()) {
            *dst = (v - loc).abs();
        }
        let scale = MAD_TO_SIGMA * median(&mut devs);
        let cutoff = TUKEY_C * scale;
        if cutoff <= 1.0e-12 {
            return loc;
        }
        let (mut sum_w, mut sum_wv) = (0.0f64, 0.0f64);
        for &v in values.iter() {
            let u = (v - loc) / cutoff;
            if u.abs() < 1.0 {
                let t = 1.0 - u * u;
                let w = f64::from(t * t);
                sum_w += w;
                sum_wv += w * f64::from(v);
            }
        }
        if sum_w <= 1.0e-12 {
            break;
        }
        let next = (sum_wv / sum_w) as f32;
        if (next - loc).abs() <= 1.0e-7 * scale.max(1.0) {
            return next;
        }
        loc = next;
    }
    loc
}
