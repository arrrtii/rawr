//! Scene-linear detail restoration and astronomical multiscale denoising.
//!
//! Provides two composable stages operating in-place on unbounded Linear Rec.2020
//! [`LinearFrame`] images with bounded rolling-band memory and Rayon tile parallelism:
//!
//! 1. **Bounded Regularized Richardson-Lucy Deconvolution** (`deconv`): luminance-driven
//!    separable Gaussian PSF deconvolution (`fwhm` in working pixels, `0.5..=12.0`,
//!    `0..=12` iterations) with smooth structure-support noise damping, local
//!    minimum deringing to prevent dark halos around bright stars on nebulae,
//!    mild total-variation regularization, and chromaticity-preserving RGB
//!    reconstruction that preserves signed negative sky values and HDR headroom.
//! 2. **Star- and Edge-Preserving Multiscale Wavelet Denoising** (`wavelet`): undecimated
//!    4-scale isotropic `B_3`-spline à trous wavelet shrinkage (`denoise` in
//!    `0.0..=1.0`) in linear luminance + opponent chroma `[Y, R-Y, B-Y]` space
//!    using strided local neighborhood energy and smooth 4th-order Wiener gain.

mod deconv;
mod filters;
#[cfg(test)]
mod tests;
mod wavelet;

use crate::LinearFrame;
use rawr_color::REC2020_TO_XYZ_D65;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use thiserror::Error;
use tracing::debug;

/// Minimum supported stellar Gaussian FWHM in working pixels.
pub const MIN_FWHM: f32 = 0.5;
/// Maximum supported stellar Gaussian FWHM in working pixels.
pub const MAX_FWHM: f32 = 12.0;
/// Maximum supported regularized Richardson-Lucy iteration count.
pub const MAX_ITERATIONS: u8 = 12;
/// Minimum supported wavelet denoising strength (off).
pub const MIN_DENOISE: f32 = 0.0;
/// Maximum supported wavelet denoising strength.
pub const MAX_DENOISE: f32 = 1.0;
/// Maximum supported frame width or height.
pub const MAX_DIMENSION: u32 = 65_535;
/// Maximum supported pixel count per frame.
pub const MAX_PIXELS: usize = 160_000_000;
/// Maximum finite sample magnitude accepted and emitted per linear channel.
pub const MAX_ABS_SAMPLE: f32 = 1e15;

pub(super) const TILE_SIZE: usize = 128;
/// `1 / (2 * sqrt(2 * ln(2)))`: converts Gaussian FWHM to standard deviation.
pub(super) const FWHM_TO_SIGMA: f32 = 0.424_660_9;
/// `1 / Phi^-1(0.75)`: converts median absolute deviation to Gaussian sigma.
const MAD_TO_SIGMA: f32 = 1.482_602_2;
pub(super) const NOISE_EPS: f32 = 1e-12;
const SAMPLE_GRID: usize = 64;
const VALIDATE_CHUNK: usize = 16_384;

const LUMA_W: [f32; 3] = REC2020_TO_XYZ_D65.0[1];
const INV_G_R: f32 = LUMA_W[0] / LUMA_W[1];
const INV_G_B: f32 = LUMA_W[2] / LUMA_W[1];
const B3_5: [f32; 5] = [0.0625, 0.25, 0.375, 0.25, 0.0625];

/// Typed errors returned by [`apply`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum Error {
    #[error("astro restoration cancelled")]
    Cancelled,
    #[error("invalid or oversized frame dimensions ({width}x{height})")]
    InvalidDimensions { width: u32, height: u32 },
    #[error("invalid pixel buffer length: expected {expected} pixels, got {actual}")]
    InvalidPixelBuffer { expected: usize, actual: usize },
    #[error("frame contains non-finite or out-of-range linear samples")]
    InvalidPixel,
    #[error("invalid restoration parameter: {parameter}")]
    InvalidParameter { parameter: &'static str },
}

impl From<Error> for String {
    fn from(error: Error) -> Self {
        error.to_string()
    }
}

/// Applies optional PSF-based regularized Richardson-Lucy deconvolution followed
/// by optional star- and edge-preserving multiscale wavelet denoising in-place.
///
/// - `fwhm`: stellar Gaussian FWHM in working pixels (`0.5..=12.0`).
/// - `iterations`: deconvolution iterations (`0..=12`; `0` disables deconvolution).
/// - `denoise`: multiscale wavelet denoising strength (`0.0..=1.0`; `0.0` disables denoising).
/// - `stop`: cancellation flag checked upfront and across tiles, iterations, and scales.
///
/// When `iterations == 0` and `denoise == 0.0`, this returns `Ok(())` without
/// modifying any pixel (exact bit-for-bit identity).
pub fn apply(
    frame: &mut LinearFrame,
    fwhm: f32,
    iterations: u8,
    denoise: f32,
    stop: &AtomicBool,
) -> Result<(), Error> {
    check(stop)?;
    validate_frame_header(frame)?;
    validate_parameters(fwhm, iterations, denoise)?;

    if iterations == 0 && denoise == 0.0 {
        return Ok(());
    }

    validate_pixels(frame, stop)?;

    if iterations > 0 {
        let stats = estimate_frame_stats(frame, stop)?;
        deconv::apply_deconvolution(frame, fwhm, iterations, &stats, stop)?;
    }

    if denoise > 0.0 {
        let stats = estimate_frame_stats(frame, stop)?;
        if stats.noise_ycc.iter().any(|&s| s > NOISE_EPS) {
            wavelet::apply_wavelet_denoise(frame, denoise, stats.noise_ycc, stop)?;
        }
    }

    check(stop)?;
    debug!(
        width = frame.width,
        height = frame.height,
        fwhm,
        iterations,
        denoise,
        "completed astro restoration"
    );
    Ok(())
}

#[inline]
pub(super) fn check(stop: &AtomicBool) -> Result<(), Error> {
    if stop.load(Ordering::Acquire) {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}

fn validate_frame_header(frame: &LinearFrame) -> Result<(), Error> {
    let (w, h) = (frame.width, frame.height);
    let invalid = || Error::InvalidDimensions {
        width: w,
        height: h,
    };
    if w == 0 || h == 0 || w > MAX_DIMENSION || h > MAX_DIMENSION {
        return Err(invalid());
    }
    let expected = (w as usize).checked_mul(h as usize).ok_or_else(invalid)?;
    if expected > MAX_PIXELS {
        return Err(invalid());
    }
    if frame.rgb.len() != expected {
        return Err(Error::InvalidPixelBuffer {
            expected,
            actual: frame.rgb.len(),
        });
    }
    Ok(())
}

fn validate_parameters(fwhm: f32, iterations: u8, denoise: f32) -> Result<(), Error> {
    if !fwhm.is_finite() || !(MIN_FWHM..=MAX_FWHM).contains(&fwhm) {
        return Err(Error::InvalidParameter { parameter: "fwhm" });
    }
    if iterations > MAX_ITERATIONS {
        return Err(Error::InvalidParameter {
            parameter: "iterations",
        });
    }
    if !denoise.is_finite() || !(MIN_DENOISE..=MAX_DENOISE).contains(&denoise) {
        return Err(Error::InvalidParameter {
            parameter: "denoise",
        });
    }
    Ok(())
}

fn validate_pixels(frame: &LinearFrame, stop: &AtomicBool) -> Result<(), Error> {
    frame.rgb.par_chunks(VALIDATE_CHUNK).try_for_each(|chunk| {
        check(stop)?;
        for px in chunk {
            if !px
                .iter()
                .all(|v| v.is_finite() && v.abs() <= MAX_ABS_SAMPLE)
            {
                return Err(Error::InvalidPixel);
            }
        }
        Ok(())
    })
}

#[derive(Clone, Copy)]
pub(super) struct FrameStats {
    pub ref_rgb: [f32; 3],
    pub ref_floor: f32,
    pub noise_luma: f32,
    pub noise_ycc: [f32; 3],
    pub signal_scale: f32,
}

fn estimate_frame_stats(frame: &LinearFrame, stop: &AtomicBool) -> Result<FrameStats, Error> {
    let (w, h) = (frame.width as usize, frame.height as usize);
    let step_x = w.div_ceil(SAMPLE_GRID);
    let step_y = h.div_ceil(SAMPLE_GRID);
    let cap = SAMPLE_GRID * SAMPLE_GRID;
    let interior_only = w >= 5 && h >= 5;

    let mut ch_samples: [Vec<f32>; 3] = std::array::from_fn(|_| Vec::with_capacity(cap));
    let mut luma_samples = Vec::with_capacity(cap);
    let mut w0_rgb: [Vec<f32>; 3] = std::array::from_fn(|_| Vec::with_capacity(cap));
    let mut w0_ycc: [Vec<f32>; 3] = std::array::from_fn(|_| Vec::with_capacity(cap));

    for (row, top) in (0..h).step_by(step_y).enumerate() {
        check(stop)?;
        let cell_h = step_y.min(h - top);
        for (col, left) in (0..w).step_by(step_x).enumerate() {
            let x = left + (row * 47 + col * 29) % step_x.min(w - left);
            let y = top + (col * 37 + row * 17) % cell_h;
            let rgb = frame.rgb[y * w + x];
            for c in 0..3 {
                ch_samples[c].push(rgb[c]);
            }
            luma_samples.push(signed_luminance(rgb));

            if !interior_only || (x >= 2 && x + 2 < w && y >= 2 && y + 2 < h) {
                let d_rgb = b3_detail_at(frame, x, y);
                let d_ycc = rgb_to_ycc(d_rgb);
                for c in 0..3 {
                    w0_rgb[c].push(d_rgb[c].abs());
                    w0_ycc[c].push(d_ycc[c].abs());
                }
            }
        }
    }

    let noise_rgb: [f32; 3] = std::array::from_fn(|c| robust_wavelet_sigma(&mut w0_rgb[c]));
    let noise_ycc: [f32; 3] = std::array::from_fn(|c| robust_wavelet_sigma(&mut w0_ycc[c]));
    let noise_luma = noise_ycc[0];

    let ref_rgb = std::array::from_fn(|c| {
        let s = &mut ch_samples[c];
        let p02 = percentile(s, 0.02);
        let p98 = percentile(s, 0.98);
        let min_v = s.iter().copied().fold(f32::INFINITY, f32::min);
        let span = (p98 - p02).max(0.0);
        let base = if p02 - min_v <= (4.0 * noise_rgb[c]).max(0.05 * span) {
            min_v
        } else {
            p02
        };
        (base - 3.0 * noise_rgb[c]).clamp(-MAX_ABS_SAMPLE, MAX_ABS_SAMPLE)
    });

    let p02_l = percentile(&mut luma_samples, 0.02);
    let p98_l = percentile(&mut luma_samples, 0.98);
    let signal_scale = (p98_l - p02_l).abs().max(noise_luma).max(1e-6);

    Ok(FrameStats {
        ref_rgb,
        ref_floor: signed_luminance(ref_rgb),
        noise_luma,
        noise_ycc,
        signal_scale,
    })
}

fn b3_detail_at(frame: &LinearFrame, x: usize, y: usize) -> [f32; 3] {
    let (w, h) = (frame.width as usize, frame.height as usize);
    let center = frame.rgb[y * w + x];
    let mut diff_sum = [0.0f32; 3];
    for dy in -2isize..=2 {
        let wy = B3_5[(dy + 2) as usize];
        let sy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
        let row = &frame.rgb[sy * w..(sy + 1) * w];
        for dx in -2isize..=2 {
            let weight = wy * B3_5[(dx + 2) as usize];
            let sx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
            let p = row[sx];
            for c in 0..3 {
                diff_sum[c] += weight * (p[c] - center[c]);
            }
        }
    }
    [-diff_sum[0], -diff_sum[1], -diff_sum[2]]
}

fn robust_wavelet_sigma(abs_details: &mut [f32]) -> f32 {
    if abs_details.is_empty() {
        return 0.0;
    }
    let mut mad = median(abs_details);
    if mad <= NOISE_EPS {
        let mut nonzero: Vec<f32> = abs_details
            .iter()
            .copied()
            .filter(|&v| v > NOISE_EPS)
            .collect();
        if nonzero.len() * 4 > abs_details.len() {
            mad = median(&mut nonzero);
        }
    }
    let sigma = (mad * MAD_TO_SIGMA) / wavelet::WAVELET_SIGMA[0];
    if sigma.is_finite() && sigma > NOISE_EPS {
        sigma
    } else {
        0.0
    }
}

#[derive(Clone, Copy)]
pub(super) struct TileRect {
    pub x0: usize,
    pub y0: usize,
    pub width: usize,
    pub height: usize,
}

/// Processes `frame` in parallel tiles arranged in horizontal bands using at most
/// two rolling band buffers (`2 * band_h * width` pixels) so every tile reads
/// strictly unmodified input across its overlap halo `pad`.
pub(super) fn process_tiled<F>(
    frame: &mut LinearFrame,
    pad: usize,
    stop: &AtomicBool,
    tile_fn: F,
) -> Result<(), Error>
where
    F: Fn(&LinearFrame, TileRect, &mut [[f32; 3]], &AtomicBool) -> Result<(), Error> + Sync,
{
    let (w, h) = (frame.width as usize, frame.height as usize);
    let band_h = h.min(TILE_SIZE.max(pad));
    let cols = w.div_ceil(TILE_SIZE);
    let multi_band = h > band_h;

    let mut curr_buf = vec![[0.0; 3]; band_h * w];
    let mut prev_buf = if multi_band {
        vec![[0.0; 3]; band_h * w]
    } else {
        Vec::new()
    };
    let mut prev_band: Option<(usize, usize)> = None;

    let mut band_y0 = 0usize;
    while band_y0 < h {
        check(stop)?;
        let bh = (h - band_y0).min(band_h);
        let mut rest = &mut curr_buf[..bh * w];
        let mut tile_slices = Vec::with_capacity(cols);
        for tx in 0..cols {
            let x0 = tx * TILE_SIZE;
            let tw = (w - x0).min(TILE_SIZE);
            let (head, tail) = rest.split_at_mut(bh * tw);
            rest = tail;
            tile_slices.push((
                TileRect {
                    x0,
                    y0: band_y0,
                    width: tw,
                    height: bh,
                },
                head,
            ));
        }

        {
            let readonly: &LinearFrame = &*frame;
            tile_slices
                .into_par_iter()
                .try_for_each(|(rect, out)| tile_fn(readonly, rect, out, stop))?;
        }
        check(stop)?;

        if !multi_band {
            commit_band(frame, band_y0, bh, &curr_buf);
            return Ok(());
        }
        if let Some((py0, pbh)) = prev_band {
            commit_band(frame, py0, pbh, &prev_buf);
        }
        std::mem::swap(&mut prev_buf, &mut curr_buf);
        prev_band = Some((band_y0, bh));
        band_y0 += band_h;
    }

    check(stop)?;
    if let Some((py0, pbh)) = prev_band {
        commit_band(frame, py0, pbh, &prev_buf);
    }
    Ok(())
}

fn commit_band(frame: &mut LinearFrame, band_y0: usize, bh: usize, buf: &[[f32; 3]]) {
    let w = frame.width as usize;
    let cols = w.div_ceil(TILE_SIZE);
    let mut offset = 0usize;
    for tx in 0..cols {
        let x0 = tx * TILE_SIZE;
        let tw = (w - x0).min(TILE_SIZE);
        let tile = &buf[offset..offset + bh * tw];
        offset += bh * tw;
        for dy in 0..bh {
            let dst = (band_y0 + dy) * w + x0;
            let src = dy * tw;
            frame.rgb[dst..dst + tw].copy_from_slice(&tile[src..src + tw]);
        }
    }
}

#[inline]
pub(super) fn signed_luminance(rgb: [f32; 3]) -> f32 {
    LUMA_W[0] * rgb[0] + LUMA_W[1] * rgb[1] + LUMA_W[2] * rgb[2]
}

#[inline]
pub(super) fn rgb_to_ycc(rgb: [f32; 3]) -> [f32; 3] {
    let y = signed_luminance(rgb);
    [y, rgb[0] - y, rgb[2] - y]
}

#[inline]
pub(super) fn ycc_to_rgb(ycc: [f32; 3]) -> [f32; 3] {
    let [y, c1, c2] = ycc;
    [y + c1, y - INV_G_R * c1 - INV_G_B * c2, y + c2]
}

#[inline]
pub(super) fn smoothstep(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

#[inline]
pub(super) fn sanitize_output(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(-MAX_ABS_SAMPLE, MAX_ABS_SAMPLE)
    } else {
        fallback
    }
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

fn percentile(values: &mut [f32], q: f32) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let idx = ((values.len() - 1) as f32 * q.clamp(0.0, 1.0)).round() as usize;
    *values.select_nth_unstable_by(idx, f32::total_cmp).1
}
