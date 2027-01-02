//! Streaming robust registered integration with per-frame linear
//! normalization, positive weighting, high/low rejection, and diagnostic maps.

use super::sketch::RobustPixel;
use super::{
    CANCEL_STRIDE, MAX_FRAMES, MAX_PIXELS, SampleGrid, StackError, Warp, prepare_warp,
    try_alloc_vec,
};
use crate::LinearFrame;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

const MIN_SIGMA: f32 = 2.0;
const MAX_SIGMA: f32 = 6.0;
const RESCALE_RATIO_HI: f64 = 1e12;
const MIN_PLAIN_WEIGHT: f32 = 1e-30;

/// Input light frame and per-frame registration, normalization, and weighting
/// parameters for [`RobustStack::push`].
#[derive(Clone, Copy)]
pub struct Sample<'a> {
    pub frame: &'a LinearFrame,
    pub warp: Option<Warp>,
    pub sky: &'a [u8],
    pub gain: f32,
    pub offset: [f32; 3],
    pub weight: f32,
}

/// Per-pixel rejection and coverage counts returned by [`RobustStack::finish`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Maps {
    /// Count of samples rejected above the upper threshold at each pixel.
    pub high: Vec<u16>,
    /// Count of samples rejected below the lower threshold at each pixel.
    pub low: Vec<u16>,
    /// Count of accepted samples contributing to the integrated pixel value.
    pub coverage: Vec<u16>,
}

enum Storage {
    Plain {
        /// `[r_wsum, g_wsum, b_wsum, w_sum]` per pixel (16 bytes/px).
        sums: Vec<[f32; 4]>,
        /// Accepted count per pixel (2 bytes/px), moved into [`Maps::coverage`].
        coverage: Vec<u16>,
    },
    Robust(Vec<RobustPixel>),
}

/// Single-pass registered integrator with bounded O(area) memory up to
/// 512 x 64 MP frames.
///
/// - When `sigma == 0.0`, rejection is disabled and all valid samples are
///   combined using normalized weighted averaging.
/// - When `sigma` is in `2.0..=6.0`, compact luminance-sorted clusters track
///   both tails and interior dispersion for order-independent high/low
///   rejection with a `noise` floor.
pub struct RobustStack {
    w: usize,
    h: usize,
    first_row: usize,
    rows: usize,
    noise: f64,
    sigma: f64,
    frames: usize,
    weight_scale: f64,
    interrupted: bool,
    storage: Storage,
}

impl RobustStack {
    /// Creates a new streaming robust stacker for full `w x h` frames.
    ///
    /// `noise` must be finite and non-negative (in linear Rec.2020 luminance).
    /// `sigma` must be `0.0` (disable rejection) or within `2.0..=6.0`.
    pub fn new(w: u32, h: u32, noise: f32, sigma: f32) -> Result<Self, StackError> {
        Self::band(w, h, 0, h, noise, sigma)
    }

    /// Creates a banded streaming stacker covering `first_row..first_row + rows`
    /// of a full `w x h` image while allocating storage only for `w * rows`.
    pub fn band(
        w: u32,
        h: u32,
        first_row: u32,
        rows: u32,
        noise: f32,
        sigma: f32,
    ) -> Result<Self, StackError> {
        let full_pixels = u64::from(w) * u64::from(h);
        let valid_band = rows > 0 && first_row.checked_add(rows).is_some_and(|end| end <= h);
        let valid_sigma = sigma == 0.0 || (MIN_SIGMA..=MAX_SIGMA).contains(&sigma);
        if w.min(h) == 0
            || full_pixels > MAX_PIXELS
            || !valid_band
            || !noise.is_finite()
            || noise < 0.0
            || !valid_sigma
        {
            return Err(StackError::Invalid);
        }
        let band_len =
            usize::try_from(u64::from(w) * u64::from(rows)).map_err(|_| StackError::Invalid)?;
        let storage = if sigma == 0.0 {
            Storage::Plain {
                sums: try_alloc_vec(band_len, [0.0f32; 4])?,
                coverage: try_alloc_vec(band_len, 0u16)?,
            }
        } else {
            Storage::Robust(try_alloc_vec(band_len, RobustPixel::default())?)
        };
        Ok(Self {
            w: w as usize,
            h: h as usize,
            first_row: first_row as usize,
            rows: rows as usize,
            noise: f64::from(noise),
            sigma: f64::from(sigma),
            frames: 0,
            weight_scale: 0.0,
            interrupted: false,
            storage,
        })
    }

    /// Streams one frame into the stack, applying `gain * rgb + offset` before
    /// rejection and weighting accepted samples by `weight > 0`.
    pub fn push(&mut self, sample: Sample<'_>, stop: &AtomicBool) -> Result<(), StackError> {
        if self.interrupted {
            return Err(StackError::Cancelled);
        }
        let expected_len = self.w * self.h;
        if self.frames >= MAX_FRAMES
            || (sample.frame.width as usize, sample.frame.height as usize) != (self.w, self.h)
            || sample.frame.rgb.len() != expected_len
            || (!sample.sky.is_empty() && sample.sky.len() != expected_len)
            || !sample.gain.is_finite()
            || sample.gain <= 0.0
            || !sample.offset.iter().all(|v| v.is_finite())
            || !sample.weight.is_finite()
            || sample.weight <= 0.0
        {
            return Err(StackError::Invalid);
        }
        let warp = prepare_warp(sample.warp, self.w, self.h)?;
        if stop.load(Ordering::Relaxed) {
            return Err(StackError::Cancelled);
        }

        let w_norm = self.normalize_weight(sample.weight, stop)?;
        let grid = SampleGrid {
            frame: sample.frame,
            sky: sample.sky,
            warp,
            w: self.w,
            h: self.h,
        };
        let gain = sample.gain;
        let offset = sample.offset;

        let res = match &mut self.storage {
            Storage::Plain { sums, coverage } => push_plain(
                &PlainPushCtx {
                    grid: &grid,
                    first_row: self.first_row,
                    gain,
                    offset,
                    weight: w_norm,
                },
                sums,
                coverage,
                stop,
            ),
            Storage::Robust(pixels) => push_robust(
                &RobustPushCtx {
                    grid: &grid,
                    first_row: self.first_row,
                    gain,
                    offset,
                    weight: w_norm,
                    noise: self.noise,
                    sigma: self.sigma,
                },
                pixels,
                stop,
            ),
        };
        if let Err(err) = res {
            self.interrupted = true;
            return Err(err);
        }
        self.frames += 1;
        Ok(())
    }

    /// Finalizes the stack and returns the integrated [`LinearFrame`] and
    /// per-pixel rejection/coverage [`Maps`].
    pub fn finish(
        self,
        base: &LinearFrame,
        stop: &AtomicBool,
    ) -> Result<(LinearFrame, Maps), StackError> {
        if self.interrupted {
            return Err(StackError::Cancelled);
        }
        if self.frames == 0 {
            return Err(StackError::Empty);
        }
        let full_len = self.w * self.h;
        if (base.width as usize, base.height as usize) != (self.w, self.h)
            || base.rgb.len() != full_len
        {
            return Err(StackError::Invalid);
        }
        if stop.load(Ordering::Relaxed) {
            return Err(StackError::Cancelled);
        }

        let band_len = self.w * self.rows;
        let band_start = self.first_row * self.w;
        let base_band = &base.rgb[band_start..band_start + band_len];
        let mut rgb = try_alloc_vec(band_len, [0.0f32; 3])?;
        let (high, low, coverage) = match self.storage {
            Storage::Plain { sums, coverage } => {
                finish_plain(self.w, &sums, &coverage, base_band, &mut rgb, stop)?;
                let high = try_alloc_vec(band_len, 0u16)?;
                let low = try_alloc_vec(band_len, 0u16)?;
                (high, low, coverage)
            }
            Storage::Robust(pixels) => {
                let mut high = try_alloc_vec(band_len, 0u16)?;
                let mut low = try_alloc_vec(band_len, 0u16)?;
                let mut coverage = try_alloc_vec(band_len, 0u16)?;
                finish_robust(
                    RobustFinishCtx {
                        w: self.w,
                        noise: self.noise,
                        sigma: self.sigma,
                    },
                    &pixels,
                    base_band,
                    RobustFinishOut {
                        rgb: &mut rgb,
                        high: &mut high,
                        low: &mut low,
                        coverage: &mut coverage,
                    },
                    stop,
                )?;
                (high, low, coverage)
            }
        };

        Ok((
            LinearFrame {
                width: base.width,
                height: self.rows as u32,
                rgb,
            },
            Maps {
                high,
                low,
                coverage,
            },
        ))
    }

    fn normalize_weight(&mut self, weight: f32, stop: &AtomicBool) -> Result<f32, StackError> {
        let w_f64 = f64::from(weight);
        if self.weight_scale == 0.0 {
            self.weight_scale = w_f64;
            return Ok(1.0);
        }
        let ratio = w_f64 / self.weight_scale;
        if ratio > RESCALE_RATIO_HI {
            let factor = 1.0 / ratio;
            let res = match &mut self.storage {
                Storage::Plain { sums, .. } => {
                    sums.par_chunks_mut(CANCEL_STRIDE).try_for_each(|chunk| {
                        if stop.load(Ordering::Relaxed) {
                            return Err(StackError::Cancelled);
                        }
                        for s in chunk {
                            let old_w = f64::from(s[3]);
                            if old_w <= 0.0 {
                                continue;
                            }
                            let scaled_w = old_w * factor;
                            if scaled_w >= f64::from(MIN_PLAIN_WEIGHT) && scaled_w.is_finite() {
                                s[0] = (f64::from(s[0]) * factor) as f32;
                                s[1] = (f64::from(s[1]) * factor) as f32;
                                s[2] = (f64::from(s[2]) * factor) as f32;
                                s[3] = scaled_w as f32;
                            } else {
                                let r = f64::from(MIN_PLAIN_WEIGHT) / old_w;
                                s[0] = (f64::from(s[0]) * r) as f32;
                                s[1] = (f64::from(s[1]) * r) as f32;
                                s[2] = (f64::from(s[2]) * r) as f32;
                                s[3] = MIN_PLAIN_WEIGHT;
                            }
                        }
                        Ok(())
                    })
                }
                Storage::Robust(pixels) => {
                    pixels.par_chunks_mut(CANCEL_STRIDE).try_for_each(|chunk| {
                        if stop.load(Ordering::Relaxed) {
                            return Err(StackError::Cancelled);
                        }
                        for px in chunk {
                            px.rescale_weights(factor);
                        }
                        Ok(())
                    })
                }
            };
            if let Err(err) = res {
                self.interrupted = true;
                return Err(err);
            }
            self.weight_scale = w_f64;
            return Ok(1.0);
        }
        Ok((ratio as f32).max(MIN_PLAIN_WEIGHT))
    }
}

#[inline]
fn normalize_rgb(c: [f32; 3], gain: f32, offset: [f32; 3]) -> Option<[f32; 3]> {
    let out = [
        c[0] * gain + offset[0],
        c[1] * gain + offset[1],
        c[2] * gain + offset[2],
    ];
    out.iter().all(|v| v.is_finite()).then_some(out)
}

struct PlainPushCtx<'a> {
    grid: &'a SampleGrid<'a>,
    first_row: usize,
    gain: f32,
    offset: [f32; 3],
    weight: f32,
}

fn push_plain(
    ctx: &PlainPushCtx<'_>,
    sums: &mut [[f32; 4]],
    coverage: &mut [u16],
    stop: &AtomicBool,
) -> Result<(), StackError> {
    let w = ctx.grid.w;
    sums.par_chunks_mut(w)
        .zip(coverage.par_chunks_mut(w))
        .enumerate()
        .try_for_each(|(y, (sum_row, cov_row))| {
            if stop.load(Ordering::Relaxed) {
                return Err(StackError::Cancelled);
            }
            let full_y = ctx.first_row + y;
            for x in 0..w {
                if (x & (CANCEL_STRIDE - 1)) == 0 && x > 0 && stop.load(Ordering::Relaxed) {
                    return Err(StackError::Cancelled);
                }
                let Some(raw) = ctx.grid.sample(x, full_y) else {
                    continue;
                };
                let Some(norm) = normalize_rgb(raw, ctx.gain, ctx.offset) else {
                    continue;
                };
                let w_rgb = [
                    norm[0] * ctx.weight,
                    norm[1] * ctx.weight,
                    norm[2] * ctx.weight,
                ];
                let s = &mut sum_row[x];
                let next = [
                    s[0] + w_rgb[0],
                    s[1] + w_rgb[1],
                    s[2] + w_rgb[2],
                    s[3] + ctx.weight,
                ];
                if next.iter().all(|v| v.is_finite()) {
                    *s = next;
                    cov_row[x] = cov_row[x].saturating_add(1);
                }
            }
            Ok(())
        })
}

struct RobustPushCtx<'a> {
    grid: &'a SampleGrid<'a>,
    first_row: usize,
    gain: f32,
    offset: [f32; 3],
    weight: f32,
    noise: f64,
    sigma: f64,
}

fn push_robust(
    ctx: &RobustPushCtx<'_>,
    pixels: &mut [RobustPixel],
    stop: &AtomicBool,
) -> Result<(), StackError> {
    let w = ctx.grid.w;
    pixels
        .par_chunks_mut(w)
        .enumerate()
        .try_for_each(|(y, row)| {
            if stop.load(Ordering::Relaxed) {
                return Err(StackError::Cancelled);
            }
            let full_y = ctx.first_row + y;
            for (x, px) in row.iter_mut().enumerate() {
                if (x & (CANCEL_STRIDE - 1)) == 0 && x > 0 && stop.load(Ordering::Relaxed) {
                    return Err(StackError::Cancelled);
                }
                let Some(raw) = ctx.grid.sample(x, full_y) else {
                    continue;
                };
                let Some(norm) = normalize_rgb(raw, ctx.gain, ctx.offset) else {
                    continue;
                };
                px.push(norm, ctx.weight, ctx.noise, ctx.sigma);
            }
            Ok(())
        })
}

fn finish_plain(
    w: usize,
    sums: &[[f32; 4]],
    coverage: &[u16],
    base: &[[f32; 3]],
    out: &mut [[f32; 3]],
    stop: &AtomicBool,
) -> Result<(), StackError> {
    out.par_chunks_mut(w)
        .zip(sums.par_chunks(w))
        .zip(coverage.par_chunks(w))
        .zip(base.par_chunks(w))
        .try_for_each(|(((dst_row, sum_row), cov_row), base_row)| {
            if stop.load(Ordering::Relaxed) {
                return Err(StackError::Cancelled);
            }
            for x in 0..w {
                if (x & (CANCEL_STRIDE - 1)) == 0 && x > 0 && stop.load(Ordering::Relaxed) {
                    return Err(StackError::Cancelled);
                }
                let s = sum_row[x];
                dst_row[x] = if cov_row[x] > 0 && s[3] > 0.0 && s[3].is_finite() {
                    let inv = 1.0 / f64::from(s[3]);
                    [
                        (f64::from(s[0]) * inv) as f32,
                        (f64::from(s[1]) * inv) as f32,
                        (f64::from(s[2]) * inv) as f32,
                    ]
                } else {
                    base_row[x]
                };
            }
            Ok(())
        })
}

struct RobustFinishCtx {
    w: usize,
    noise: f64,
    sigma: f64,
}

struct RobustFinishOut<'a> {
    rgb: &'a mut [[f32; 3]],
    high: &'a mut [u16],
    low: &'a mut [u16],
    coverage: &'a mut [u16],
}

fn finish_robust(
    ctx: RobustFinishCtx,
    pixels: &[RobustPixel],
    base: &[[f32; 3]],
    out: RobustFinishOut<'_>,
    stop: &AtomicBool,
) -> Result<(), StackError> {
    let w = ctx.w;
    out.rgb
        .par_chunks_mut(w)
        .zip(out.high.par_chunks_mut(w))
        .zip(out.low.par_chunks_mut(w))
        .zip(out.coverage.par_chunks_mut(w))
        .zip(pixels.par_chunks(w))
        .zip(base.par_chunks(w))
        .try_for_each(
            |(((((dst_row, hi_row), lo_row), cov_row), px_row), base_row)| {
                if stop.load(Ordering::Relaxed) {
                    return Err(StackError::Cancelled);
                }
                for x in 0..w {
                    if (x & (CANCEL_STRIDE - 1)) == 0 && x > 0 && stop.load(Ordering::Relaxed) {
                        return Err(StackError::Cancelled);
                    }
                    let outcome = px_row[x].finish(base_row[x], ctx.noise, ctx.sigma);
                    dst_row[x] = outcome.rgb;
                    hi_row[x] = outcome.high;
                    lo_row[x] = outcome.low;
                    cov_row[x] = outcome.coverage;
                }
                Ok(())
            },
        )
}
