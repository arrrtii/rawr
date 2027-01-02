//! Flux-density-preserving square-drop 2x drizzle integration for deep-sky
//! registered RGB and monochrome linear frames.
//!
//! Each donor pixel `(u, v)` is shrunk around its center by linear factor
//! `pixfrac` (`0.4..=1.0`), mapped through the inverse registration warp onto
//! the `2w x 2h` reference subpixel grid, and accumulated into every
//! overlapping output pixel in proportion to its exact geometric intersection
//! area weighted by the frame weight. Uncovered output pixels (holes) are
//! counted and filled by sampling the reference frame `base`.
//!
//! Memory is bounded to a single `2w x 2h` accumulator (`16 bytes/pixel`, max
//! `64 MP` output) plus an optional coarse inverse-distortion lookup grid when
//! a nonlinear distortion model is present.

mod accumulate;
mod geometry;
#[cfg(test)]
mod tests;
mod warp;

use super::stack::Warp;
use crate::LinearFrame;
use accumulate::{PushCtx, TILE, push_band};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use thiserror::Error;
use tracing::debug;
use warp::FrameWarp;

/// Maximum permitted output pixel count (`2w * 2h <= 64 MP`).
pub const MAX_OUTPUT_PIXELS: u64 = 64_000_000;
/// Minimum allowed linear drop shrink factor (`pixfrac`).
pub const MIN_PIXFRAC: f32 = 0.4;
/// Maximum allowed linear drop shrink factor (`pixfrac`).
pub const MAX_PIXFRAC: f32 = 1.0;
/// Maximum number of frames accepted in a single drizzle session.
pub const MAX_FRAMES: usize = 1024;

const SCALE: u64 = 2;
pub(super) const CANCEL_STRIDE: usize = 4096;
const RESCALE_RATIO_HI: f64 = 1e6;
const MIN_NORM_WEIGHT: f64 = 1e-20;
const MIN_ACCUM_WEIGHT: f32 = 1e-28;

/// Typed errors returned by [`Drizzle`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum Error {
    #[error("astro drizzle cancelled")]
    Cancelled,
    #[error("no frames were pushed to astro drizzle")]
    Empty,
    #[error("invalid source dimensions ({width}x{height}) for 2x astro drizzle")]
    InvalidDimensions { width: u32, height: u32 },
    #[error(
        "2x drizzle output ({out_width}x{out_height}, {pixels} pixels) exceeds the {max_pixels}-pixel limit"
    )]
    OutputTooLarge {
        out_width: u64,
        out_height: u64,
        pixels: u64,
        max_pixels: u64,
    },
    #[error("invalid drizzle pixfrac (expected finite value in 0.4..=1.0)")]
    InvalidPixfrac,
    #[error(
        "frame dimensions ({got_w}x{got_h}) do not match drizzle source ({expected_w}x{expected_h})"
    )]
    DimensionMismatch {
        expected_w: u32,
        expected_h: u32,
        got_w: u32,
        got_h: u32,
    },
    #[error("invalid pixel buffer length: expected {expected} pixels, got {actual}")]
    InvalidPixelBuffer { expected: usize, actual: usize },
    #[error("invalid photometric gain, offset, or weight for astro drizzle")]
    InvalidPhotometry,
    #[error("invalid registration warp for astro drizzle")]
    InvalidWarp,
    #[error("maximum frame limit ({max_frames}) exceeded for astro drizzle")]
    TooManyFrames { max_frames: usize },
    #[error("insufficient memory to allocate drizzle buffer ({bytes} bytes)")]
    AllocationFailed { bytes: usize },
}

impl From<Error> for String {
    fn from(error: Error) -> Self {
        error.to_string()
    }
}

/// Streaming 2x square-drop drizzle integrator for deep-sky linear frames.
pub struct Drizzle {
    w: usize,
    h: usize,
    out_w: usize,
    out_h: usize,
    pixfrac: f64,
    frames: usize,
    weight_scale: f64,
    interrupted: bool,
    /// Per-output-pixel `[r_wsum, g_wsum, b_wsum, w_sum]` in row-major `2w x 2h`.
    accum: Vec<[f32; 4]>,
}

impl Drizzle {
    /// Creates a new 2x drizzle integrator for `w x h` source frames.
    ///
    /// Source dimensions must be non-zero with `2w * 2h <= 64_000_000`, and
    /// `pixfrac` must be finite within `0.4..=1.0`.
    pub fn new(w: u32, h: u32, pixfrac: f32) -> Result<Self, Error> {
        if w == 0 || h == 0 {
            return Err(Error::InvalidDimensions {
                width: w,
                height: h,
            });
        }
        if !pixfrac.is_finite() || !(MIN_PIXFRAC..=MAX_PIXFRAC).contains(&pixfrac) {
            return Err(Error::InvalidPixfrac);
        }
        let (out_w_u64, out_h_u64) = (u64::from(w) * SCALE, u64::from(h) * SCALE);
        let out_pixels = out_w_u64.saturating_mul(out_h_u64);
        let oversized = || Error::OutputTooLarge {
            out_width: out_w_u64,
            out_height: out_h_u64,
            pixels: out_pixels,
            max_pixels: MAX_OUTPUT_PIXELS,
        };
        if out_pixels > MAX_OUTPUT_PIXELS
            || u32::try_from(out_w_u64).is_err()
            || u32::try_from(out_h_u64).is_err()
        {
            return Err(oversized());
        }
        let out_len = usize::try_from(out_pixels).map_err(|_| oversized())?;
        let accum = try_alloc_vec(out_len, [0.0f32; 4])?;
        Ok(Self {
            w: w as usize,
            h: h as usize,
            out_w: out_w_u64 as usize,
            out_h: out_h_u64 as usize,
            pixfrac: f64::from(pixfrac),
            frames: 0,
            weight_scale: 0.0,
            interrupted: false,
            accum,
        })
    }

    /// Streams one registered frame into the 2x drizzle accumulator, applying
    /// `gain * rgb + offset` (preserving signed HDR) and weighting each drop
    /// overlap by `weight > 0`.
    pub fn push(
        &mut self,
        frame: &LinearFrame,
        warp: Option<Warp>,
        gain: f32,
        offset: [f32; 3],
        weight: f32,
        stop: &AtomicBool,
    ) -> Result<(), Error> {
        if self.interrupted {
            return Err(Error::Cancelled);
        }
        if self.frames >= MAX_FRAMES {
            return Err(Error::TooManyFrames {
                max_frames: MAX_FRAMES,
            });
        }
        self.validate_frame(frame)?;
        if !gain.is_finite()
            || gain <= 0.0
            || !offset.iter().all(|v| v.is_finite())
            || !weight.is_finite()
            || weight <= 0.0
        {
            return Err(Error::InvalidPhotometry);
        }
        check_stop(stop)?;

        let prepared = FrameWarp::prepare(warp, self.w, self.h, stop)?;
        check_stop(stop)?;
        let norm_weight = self.normalize_weight(weight, stop)?;

        let ctx = PushCtx {
            frame,
            warp: &prepared,
            w: self.w,
            h: self.h,
            out_w: self.out_w,
            half_pixfrac: 0.5 * self.pixfrac,
            gain: f64::from(gain),
            offset: offset.map(f64::from),
            weight: norm_weight,
        };
        let band_rows = TILE.min(self.out_h);
        let band_elems = band_rows * self.out_w;
        let res = self
            .accum
            .par_chunks_mut(band_elems)
            .enumerate()
            .try_for_each(|(idx, band)| push_band(&ctx, idx * band_rows, band, stop));
        if let Err(err) = res {
            self.interrupted = true;
            return Err(err);
        }

        self.frames += 1;
        debug!(
            frames = self.frames,
            out_w = self.out_w,
            out_h = self.out_h,
            has_warp = warp.is_some(),
            has_distortion = warp.is_some_and(|w| w.distortion.is_some()),
            "drizzled frame into 2x accumulator"
        );
        Ok(())
    }

    /// Finalizes the `2w x 2h` drizzled [`LinearFrame`] and returns the count
    /// of uncovered output pixels (holes) filled via reference sampling of `base`.
    pub fn finish(
        self,
        base: &LinearFrame,
        stop: &AtomicBool,
    ) -> Result<(LinearFrame, usize), Error> {
        if self.interrupted {
            return Err(Error::Cancelled);
        }
        if self.frames == 0 {
            return Err(Error::Empty);
        }
        self.validate_frame(base)?;
        check_stop(stop)?;

        let (out_w, out_h) = (self.out_w, self.out_h);
        let mut rgb = try_alloc_vec(out_w * out_h, [0.0f32; 3])?;
        let holes = rgb
            .par_chunks_mut(out_w)
            .zip(self.accum.par_chunks(out_w))
            .enumerate()
            .map(|(oy, (dst_row, acc_row))| -> Result<usize, Error> {
                check_stop(stop)?;
                let ry = 0.5 * (oy as f32 + 0.5) - 0.5;
                let mut row_holes = 0usize;
                for ox in 0..out_w {
                    if ox > 0 && ox.is_multiple_of(CANCEL_STRIDE) {
                        check_stop(stop)?;
                    }
                    let s = acc_row[ox];
                    if s[3] > 0.0 && s[3].is_finite() {
                        let inv = 1.0 / f64::from(s[3]);
                        let resolved = [
                            (f64::from(s[0]) * inv) as f32,
                            (f64::from(s[1]) * inv) as f32,
                            (f64::from(s[2]) * inv) as f32,
                        ];
                        if resolved.iter().all(|v| v.is_finite()) {
                            dst_row[ox] = resolved;
                            continue;
                        }
                    }
                    row_holes += 1;
                    dst_row[ox] =
                        sample_reference_fallback(base, 0.5 * (ox as f32 + 0.5) - 0.5, ry);
                }
                Ok(row_holes)
            })
            .try_reduce(|| 0usize, |a, b| Ok(a + b))?;

        check_stop(stop)?;
        debug!(
            frames = self.frames,
            out_w, out_h, holes, "finished 2x drizzle"
        );
        Ok((
            LinearFrame {
                width: out_w as u32,
                height: out_h as u32,
                rgb,
            },
            holes,
        ))
    }

    fn validate_frame(&self, frame: &LinearFrame) -> Result<(), Error> {
        if frame.width as usize != self.w || frame.height as usize != self.h {
            return Err(Error::DimensionMismatch {
                expected_w: self.w as u32,
                expected_h: self.h as u32,
                got_w: frame.width,
                got_h: frame.height,
            });
        }
        let expected = self.w * self.h;
        if frame.rgb.len() != expected {
            return Err(Error::InvalidPixelBuffer {
                expected,
                actual: frame.rgb.len(),
            });
        }
        Ok(())
    }

    fn normalize_weight(&mut self, weight: f32, stop: &AtomicBool) -> Result<f64, Error> {
        let w_f64 = f64::from(weight);
        if self.weight_scale == 0.0 {
            self.weight_scale = w_f64;
            return Ok(1.0);
        }
        let ratio = w_f64 / self.weight_scale;
        if ratio > RESCALE_RATIO_HI {
            let factor = 1.0 / ratio;
            let res = self
                .accum
                .par_chunks_mut(CANCEL_STRIDE)
                .try_for_each(|chunk| {
                    check_stop(stop)?;
                    for s in chunk {
                        let old_w = f64::from(s[3]);
                        if old_w <= 0.0 {
                            continue;
                        }
                        let scaled_w = old_w * factor;
                        let (scale, next_w) =
                            if scaled_w >= f64::from(MIN_ACCUM_WEIGHT) && scaled_w.is_finite() {
                                (factor, scaled_w as f32)
                            } else {
                                (f64::from(MIN_ACCUM_WEIGHT) / old_w, MIN_ACCUM_WEIGHT)
                            };
                        s[0] = (f64::from(s[0]) * scale) as f32;
                        s[1] = (f64::from(s[1]) * scale) as f32;
                        s[2] = (f64::from(s[2]) * scale) as f32;
                        s[3] = next_w;
                    }
                    Ok(())
                });
            if let Err(err) = res {
                self.interrupted = true;
                return Err(err);
            }
            self.weight_scale = w_f64;
            return Ok(1.0);
        }
        Ok(ratio.clamp(MIN_NORM_WEIGHT, RESCALE_RATIO_HI))
    }
}

/// Finite-safe signed-HDR bilinear reference sampler used only for uncovered holes.
fn sample_reference_fallback(base: &LinearFrame, rx: f32, ry: f32) -> [f32; 3] {
    let (w, h) = (base.width as usize, base.height as usize);
    let cx = rx.clamp(0.0, (w - 1) as f32);
    let cy = ry.clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (cx.floor() as usize, cy.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (f64::from(cx - x0 as f32), f64::from(cy - y0 as f32));
    let neighbors = [
        (base.rgb[y0 * w + x0], (1.0 - fx) * (1.0 - fy)),
        (base.rgb[y0 * w + x1], fx * (1.0 - fy)),
        (base.rgb[y1 * w + x0], (1.0 - fx) * fy),
        (base.rgb[y1 * w + x1], fx * fy),
    ];
    let (mut sum, mut w_sum) = ([0.0f64; 3], 0.0f64);
    for (px, weight) in neighbors {
        if weight > 0.0 && px.iter().all(|v| v.is_finite()) {
            for c in 0..3 {
                sum[c] += f64::from(px[c]) * weight;
            }
            w_sum += weight;
        }
    }
    if w_sum > 0.0 {
        let inv = 1.0 / w_sum;
        let out = sum.map(|v| (v * inv) as f32);
        if out.iter().all(|v| v.is_finite()) {
            return out;
        }
    }
    [0.0; 3]
}

pub(super) fn try_alloc_vec<T: Clone>(len: usize, value: T) -> Result<Vec<T>, Error> {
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
pub(super) fn check_stop(stop: &AtomicBool) -> Result<(), Error> {
    if stop.load(Ordering::Acquire) {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}
