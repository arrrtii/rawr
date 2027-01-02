//! Hot and cold pixel detection from a master dark and pre-demosaic cosmetic replacement.
//!
//! Uses a bounded-memory subsample to estimate per-channel robust noise (`1.4826 * MAD`)
//! around local same-CFA-channel neighbor medians, so smooth amp glow and thermal
//! gradients do not trigger false detections. Detected defect coordinates are stored
//! compactly as sorted `u32` pixel indices and replaced simultaneously from non-defective
//! same-channel neighbors before CFA demosaicing.

use super::CalibrationError;
use super::loader::{cfa_active_channels, check_cancel};
use rawr_core::CfaPattern;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use tracing::{debug, warn};

/// Robust sigma multiplier for automatic hot/cold pixel detection in master darks.
const COSMETIC_SIGMA: f32 = 5.5;
/// Target sample budget for robust per-channel MAD estimation (<= ~400 KiB).
const TARGET_SAMPLE_PIXELS: usize = 65_536;
/// Hard cap on stored defect indices (`<= 4 MiB` for `Vec<u32>`).
const MAX_COSMETIC_PIXELS: usize = 1_000_000;
/// Minimum parallel batch size when applying sparse cosmetic replacements.
const PAR_REPLACE_MIN: usize = 1024;
/// Relative noise floor applied when a dark frame is noiseless or quantized (`MAD == 0`).
const FITS_REL_SIGMA_FLOOR: f32 = 1e-4;

/// Compact, sorted list of defective sensor photosite indices for single-plane frames
/// (RAW Bayer/X-Trans/mono mosaics, Bayer FITS, and monochrome FITS).
#[derive(Debug, Default)]
pub(crate) struct PlaneCosmeticMap {
    indices: Vec<u32>,
}

impl PlaneCosmeticMap {
    pub(crate) fn len(&self) -> usize {
        self.indices.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Detects hot and cold pixels in a single-plane master dark using local
    /// same-CFA-channel medians and robust per-channel MAD thresholds.
    pub(crate) fn detect(
        dark: &[f32],
        dims: (usize, usize),
        cfa: &CfaPattern,
        min_sigma: Option<[f32; 3]>,
        cancel: &AtomicBool,
    ) -> Result<Self, CalibrationError> {
        check_cancel(cancel)?;
        let (w, h) = dims;
        let pixel_count = w.saturating_mul(h);
        if pixel_count < 4 || dark.len() != pixel_count {
            return Ok(Self::default());
        }

        let active = cfa_active_channels(cfa);
        let (step_x, step_y) = sample_steps(w, h);
        let mut residuals = [Vec::new(), Vec::new(), Vec::new()];
        let mut abs_vals = [Vec::new(), Vec::new(), Vec::new()];

        for y in (0..h).step_by(step_y) {
            check_cancel(cancel)?;
            for x in (0..w).step_by(step_x) {
                let Some(bg) = plane_neighbor_median(dark, dims, cfa, x, y, None) else {
                    continue;
                };
                let c = channel_index(cfa, x, y);
                let v = dark[y * w + x];
                if v.is_finite() && bg.is_finite() {
                    residuals[c].push(v - bg);
                    if min_sigma.is_none() {
                        abs_vals[c].push(v.abs());
                    }
                }
            }
        }

        let mut medians = [0.0f32; 3];
        let mut thresholds = [f32::INFINITY; 3];
        for c in 0..active {
            if residuals[c].is_empty() {
                continue;
            }
            let floor = match min_sigma {
                Some(floors) => floors[c].max(1e-6),
                None => {
                    let scale = median_in_place(&mut abs_vals[c]).max(1.0);
                    (scale * FITS_REL_SIGMA_FLOOR).max(FITS_REL_SIGMA_FLOOR)
                }
            };
            let (med, sigma) = robust_center_and_sigma(&mut residuals[c], floor);
            medians[c] = med;
            thresholds[c] = COSMETIC_SIGMA * sigma;
        }

        let max_defects = defect_cap(pixel_count);
        let found = AtomicUsize::new(0);
        let overflow = AtomicBool::new(false);

        let rows: Result<Vec<Vec<u32>>, CalibrationError> = (0..h)
            .into_par_iter()
            .map(|y| {
                if cancel.load(Ordering::Relaxed) {
                    return Err(CalibrationError::Cancelled);
                }
                if overflow.load(Ordering::Relaxed) {
                    return Ok(Vec::new());
                }
                let mut local = Vec::new();
                for x in 0..w {
                    let Some(bg) = plane_neighbor_median(dark, dims, cfa, x, y, None) else {
                        continue;
                    };
                    let c = channel_index(cfa, x, y);
                    let res = dark[y * w + x] - bg - medians[c];
                    if res.is_finite() && res.abs() > thresholds[c] {
                        let total = found.fetch_add(1, Ordering::Relaxed) + 1;
                        if total > max_defects {
                            overflow.store(true, Ordering::Relaxed);
                            local.clear();
                            return Ok(local);
                        }
                        local.push((y * w + x) as u32);
                    }
                }
                Ok(local)
            })
            .collect();
        let rows = rows?;
        check_cancel(cancel)?;

        if overflow.load(Ordering::Acquire) {
            warn!(
                width = w,
                height = h,
                cap = max_defects,
                "master dark exceeded cosmetic defect cap; skipping automatic hot/cold pixel map"
            );
            return Ok(Self::default());
        }

        let total: usize = rows.iter().map(Vec::len).sum();
        let mut indices = Vec::new();
        indices
            .try_reserve_exact(total)
            .map_err(|_| CalibrationError::AllocationFailed {
                bytes: total.saturating_mul(std::mem::size_of::<u32>()),
            })?;
        for row in rows {
            indices.extend_from_slice(&row);
        }
        debug!(
            width = w,
            height = h,
            defects = indices.len(),
            "built sensor-plane cosmetic pixel map from master dark"
        );
        Ok(Self { indices })
    }

    /// Simultaneously replaces all flagged hot/cold pixels with the median of their
    /// non-defective same-CFA-channel neighbors. Preserves signed values without clamping.
    pub(crate) fn apply(
        &self,
        plane: &mut [f32],
        dims: (usize, usize),
        cfa: &CfaPattern,
        cancel: &AtomicBool,
    ) -> Result<(), CalibrationError> {
        check_cancel(cancel)?;
        if self.indices.is_empty() {
            return Ok(());
        }
        let (w, _) = dims;
        let compute_one = |&idx: &u32| -> f32 {
            let i = idx as usize;
            let x = i % w;
            let y = i / w;
            plane_neighbor_median(plane, dims, cfa, x, y, Some(&self.indices))
                .or_else(|| plane_neighbor_median(plane, dims, cfa, x, y, None))
                .unwrap_or(plane[i])
        };

        let replacements: Vec<f32> = if self.indices.len() >= PAR_REPLACE_MIN {
            self.indices
                .par_iter()
                .map(|idx| {
                    if cancel.load(Ordering::Relaxed) {
                        Err(CalibrationError::Cancelled)
                    } else {
                        Ok(compute_one(idx))
                    }
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            let mut out = Vec::with_capacity(self.indices.len());
            for idx in &self.indices {
                out.push(compute_one(idx));
            }
            out
        };

        check_cancel(cancel)?;
        for (&idx, val) in self.indices.iter().zip(replacements) {
            if val.is_finite() {
                plane[idx as usize] = val;
            }
        }
        Ok(())
    }
}

/// Compact per-channel hot/cold pixel map for 3-channel linear-RGB master darks.
#[derive(Debug, Default)]
pub(crate) struct LinearCosmeticMap {
    channels: [Vec<u32>; 3],
}

impl LinearCosmeticMap {
    pub(crate) fn len(&self) -> usize {
        self.channels.iter().map(Vec::len).sum()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.channels.iter().all(Vec::is_empty)
    }

    /// Detects hot and cold pixels independently per RGB channel in a linear-RGB master dark.
    pub(crate) fn detect(
        dark: &[[f32; 3]],
        dims: (usize, usize),
        cancel: &AtomicBool,
    ) -> Result<Self, CalibrationError> {
        check_cancel(cancel)?;
        let (w, h) = dims;
        let pixel_count = w.saturating_mul(h);
        if pixel_count < 4 || dark.len() != pixel_count {
            return Ok(Self::default());
        }

        let (step_x, step_y) = sample_steps(w, h);
        let mut residuals = [Vec::new(), Vec::new(), Vec::new()];
        let mut abs_vals = [Vec::new(), Vec::new(), Vec::new()];

        for y in (0..h).step_by(step_y) {
            check_cancel(cancel)?;
            for x in (0..w).step_by(step_x) {
                for c in 0..3 {
                    let Some(bg) = rgb_neighbor_median(dark, dims, x, y, c, None) else {
                        continue;
                    };
                    let v = dark[y * w + x][c];
                    if v.is_finite() && bg.is_finite() {
                        residuals[c].push(v - bg);
                        abs_vals[c].push(v.abs());
                    }
                }
            }
        }

        let mut medians = [0.0f32; 3];
        let mut thresholds = [f32::INFINITY; 3];
        for c in 0..3 {
            if residuals[c].is_empty() {
                continue;
            }
            let scale = median_in_place(&mut abs_vals[c]).max(1.0);
            let floor = (scale * FITS_REL_SIGMA_FLOOR).max(FITS_REL_SIGMA_FLOOR);
            let (med, sigma) = robust_center_and_sigma(&mut residuals[c], floor);
            medians[c] = med;
            thresholds[c] = COSMETIC_SIGMA * sigma;
        }

        let max_defects = defect_cap(pixel_count);
        let found = AtomicUsize::new(0);
        let overflow = AtomicBool::new(false);

        let rows: Result<Vec<[Vec<u32>; 3]>, CalibrationError> = (0..h)
            .into_par_iter()
            .map(|y| {
                if cancel.load(Ordering::Relaxed) {
                    return Err(CalibrationError::Cancelled);
                }
                if overflow.load(Ordering::Relaxed) {
                    return Ok([Vec::new(), Vec::new(), Vec::new()]);
                }
                let mut local = [Vec::new(), Vec::new(), Vec::new()];
                for x in 0..w {
                    for c in 0..3 {
                        let Some(bg) = rgb_neighbor_median(dark, dims, x, y, c, None) else {
                            continue;
                        };
                        let res = dark[y * w + x][c] - bg - medians[c];
                        if res.is_finite() && res.abs() > thresholds[c] {
                            let total = found.fetch_add(1, Ordering::Relaxed) + 1;
                            if total > max_defects {
                                overflow.store(true, Ordering::Relaxed);
                                for list in &mut local {
                                    list.clear();
                                }
                                return Ok(local);
                            }
                            local[c].push((y * w + x) as u32);
                        }
                    }
                }
                Ok(local)
            })
            .collect();
        let rows = rows?;
        check_cancel(cancel)?;

        if overflow.load(Ordering::Acquire) {
            warn!(
                width = w,
                height = h,
                cap = max_defects,
                "linear master dark exceeded cosmetic defect cap; skipping automatic map"
            );
            return Ok(Self::default());
        }

        let mut channels = [Vec::new(), Vec::new(), Vec::new()];
        for c in 0..3 {
            let total: usize = rows.iter().map(|r| r[c].len()).sum();
            channels[c].try_reserve_exact(total).map_err(|_| {
                CalibrationError::AllocationFailed {
                    bytes: total.saturating_mul(std::mem::size_of::<u32>()),
                }
            })?;
            for row in &rows {
                channels[c].extend_from_slice(&row[c]);
            }
        }
        debug!(
            width = w,
            height = h,
            defects = channels.iter().map(Vec::len).sum::<usize>(),
            "built linear-RGB cosmetic pixel map from master dark"
        );
        Ok(Self { channels })
    }

    /// Simultaneously replaces all flagged hot/cold RGB samples per channel.
    pub(crate) fn apply(
        &self,
        rgb: &mut [[f32; 3]],
        dims: (usize, usize),
        cancel: &AtomicBool,
    ) -> Result<(), CalibrationError> {
        check_cancel(cancel)?;
        if self.is_empty() {
            return Ok(());
        }
        let (w, _) = dims;
        for (c, indices) in self.channels.iter().enumerate() {
            check_cancel(cancel)?;
            if indices.is_empty() {
                continue;
            }
            let compute_one = |&idx: &u32| -> f32 {
                let i = idx as usize;
                let x = i % w;
                let y = i / w;
                rgb_neighbor_median(rgb, dims, x, y, c, Some(indices))
                    .or_else(|| rgb_neighbor_median(rgb, dims, x, y, c, None))
                    .unwrap_or(rgb[i][c])
            };
            let replacements: Vec<f32> = if indices.len() >= PAR_REPLACE_MIN {
                indices
                    .par_iter()
                    .map(|idx| {
                        if cancel.load(Ordering::Relaxed) {
                            Err(CalibrationError::Cancelled)
                        } else {
                            Ok(compute_one(idx))
                        }
                    })
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                let mut out = Vec::with_capacity(indices.len());
                for idx in indices {
                    out.push(compute_one(idx));
                }
                out
            };
            for (&idx, val) in indices.iter().zip(replacements) {
                if val.is_finite() {
                    rgb[idx as usize][c] = val;
                }
            }
        }
        Ok(())
    }
}

fn defect_cap(pixel_count: usize) -> usize {
    if pixel_count < 256 {
        (pixel_count / 4).max(1)
    } else {
        (pixel_count / 20).min(MAX_COSMETIC_PIXELS)
    }
}

/// Computes deterministic sampling strides coprime to 6 so Bayer 2x2 and X-Trans 6x6
/// CFA phases are sampled uniformly within bounded memory.
fn sample_steps(w: usize, h: usize) -> (usize, usize) {
    let pixels = w.saturating_mul(h);
    if pixels <= TARGET_SAMPLE_PIXELS {
        return (1, 1);
    }
    let ratio = (pixels as f64 / TARGET_SAMPLE_PIXELS as f64).sqrt().ceil() as usize;
    let coprime6 = |mut s: usize, limit: usize| {
        s = s.min(limit.max(1)).max(1);
        while s > 1 && (s.is_multiple_of(2) || s.is_multiple_of(3)) {
            s -= 1;
        }
        s.max(1)
    };
    let step_x = coprime6(ratio, w / 4);
    let step_y = coprime6(ratio, h / 4);
    (step_x, step_y)
}

#[inline]
fn channel_index(cfa: &CfaPattern, x: usize, y: usize) -> usize {
    match cfa {
        CfaPattern::LinearRgb => 0,
        _ => (cfa.color_at(x, y) as usize).min(2),
    }
}

fn robust_center_and_sigma(samples: &mut [f32], min_sigma: f32) -> (f32, f32) {
    let med = median_in_place(samples);
    for v in samples.iter_mut() {
        *v = (*v - med).abs();
    }
    let mad = median_in_place(samples);
    let sigma = (1.4826 * mad).max(min_sigma);
    (med, sigma)
}

fn median_in_place(values: &mut [f32]) -> f32 {
    let n = values.len();
    if n == 0 {
        return 0.0;
    }
    let mid = n / 2;
    let (_, &mut upper, _) = values.select_nth_unstable_by(mid, f32::total_cmp);
    if n % 2 == 1 {
        upper
    } else {
        let lower = values[..mid]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        0.5 * (lower + upper)
    }
}

#[inline]
fn small_median(buf: &mut [f32]) -> f32 {
    buf.sort_by(f32::total_cmp);
    let n = buf.len();
    if n % 2 == 1 {
        buf[n / 2]
    } else {
        0.5 * (buf[n / 2 - 1] + buf[n / 2])
    }
}

#[inline]
fn plane_neighbor_median(
    plane: &[f32],
    dims: (usize, usize),
    cfa: &CfaPattern,
    x: usize,
    y: usize,
    exclude: Option<&[u32]>,
) -> Option<f32> {
    let (w, h) = dims;
    let ix = x as isize;
    let iy = y as isize;
    let iw = w as isize;
    let ih = h as isize;

    match cfa {
        CfaPattern::Bayer2x2(_) => {
            const OFFSETS: [(isize, isize); 8] = [
                (-2, -2),
                (0, -2),
                (2, -2),
                (-2, 0),
                (2, 0),
                (-2, 2),
                (0, 2),
                (2, 2),
            ];
            let mut buf = [0.0f32; 8];
            let mut count = 0usize;
            for (dx, dy) in OFFSETS {
                let nx = ix + dx;
                let ny = iy + dy;
                if nx < 0 || nx >= iw || ny < 0 || ny >= ih {
                    continue;
                }
                let idx = (ny as usize) * w + (nx as usize);
                if exclude.is_some_and(|bad| bad.binary_search(&(idx as u32)).is_ok()) {
                    continue;
                }
                buf[count] = plane[idx];
                count += 1;
            }
            (count > 0).then(|| small_median(&mut buf[..count]))
        }
        CfaPattern::LinearRgb => {
            const OFFSETS: [(isize, isize); 8] = [
                (-1, -1),
                (0, -1),
                (1, -1),
                (-1, 0),
                (1, 0),
                (-1, 1),
                (0, 1),
                (1, 1),
            ];
            let mut buf = [0.0f32; 8];
            let mut count = 0usize;
            for (dx, dy) in OFFSETS {
                let nx = ix + dx;
                let ny = iy + dy;
                if nx < 0 || nx >= iw || ny < 0 || ny >= ih {
                    continue;
                }
                let idx = (ny as usize) * w + (nx as usize);
                if exclude.is_some_and(|bad| bad.binary_search(&(idx as u32)).is_ok()) {
                    continue;
                }
                buf[count] = plane[idx];
                count += 1;
            }
            (count > 0).then(|| small_median(&mut buf[..count]))
        }
        CfaPattern::XTrans6x6(_) => {
            let center_c = cfa.color_at(x, y);
            let mut buf = [0.0f32; 24];
            let mut count = 0usize;
            for dy in -2isize..=2 {
                let ny = iy + dy;
                if ny < 0 || ny >= ih {
                    continue;
                }
                for dx in -2isize..=2 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = ix + dx;
                    if nx < 0 || nx >= iw {
                        continue;
                    }
                    let ux = nx as usize;
                    let uy = ny as usize;
                    if cfa.color_at(ux, uy) != center_c {
                        continue;
                    }
                    let idx = uy * w + ux;
                    if exclude.is_some_and(|bad| bad.binary_search(&(idx as u32)).is_ok()) {
                        continue;
                    }
                    buf[count] = plane[idx];
                    count += 1;
                }
            }
            (count > 0).then(|| small_median(&mut buf[..count]))
        }
    }
}

#[inline]
fn rgb_neighbor_median(
    rgb: &[[f32; 3]],
    dims: (usize, usize),
    x: usize,
    y: usize,
    channel: usize,
    exclude: Option<&[u32]>,
) -> Option<f32> {
    const OFFSETS: [(isize, isize); 8] = [
        (-1, -1),
        (0, -1),
        (1, -1),
        (-1, 0),
        (1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
    ];
    let (w, h) = dims;
    let ix = x as isize;
    let iy = y as isize;
    let iw = w as isize;
    let ih = h as isize;
    let mut buf = [0.0f32; 8];
    let mut count = 0usize;
    for (dx, dy) in OFFSETS {
        let nx = ix + dx;
        let ny = iy + dy;
        if nx < 0 || nx >= iw || ny < 0 || ny >= ih {
            continue;
        }
        let idx = (ny as usize) * w + (nx as usize);
        if exclude.is_some_and(|bad| bad.binary_search(&(idx as u32)).is_ok()) {
            continue;
        }
        buf[count] = rgb[idx][channel];
        count += 1;
    }
    (count > 0).then(|| small_median(&mut buf[..count]))
}
