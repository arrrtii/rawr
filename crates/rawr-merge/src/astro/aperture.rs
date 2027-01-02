//! Circular aperture photometry and differential magnitude estimation on
//! scene-linear Rec.2020 frames.
//!
//! # Coordinate & Photometry Conventions
//! - Coordinates use zero-based native sensor pixel centers: pixel `(px, py)`
//!   is centered at `(px, py)` and spans `[px - 0.5, px + 0.5] x [py - 0.5, py + 0.5]`.
//! - Aperture integration uses exact analytical circle-square pixel overlap
//!   weights at the caller-supplied center without recentering.
//! - RGB pixels are converted to **signed** linear Rec.2020 luminance using the
//!   `Y` row of [`REC2020_TO_XYZ_D65`] without clamping negative samples, keeping
//!   zero-mean read noise and dark-subtracted sky unbiased.
//! - Local sky background is estimated from an iterative MAD sigma-clipped
//!   circular annulus outside the aperture.
//!
//! # Units & Uncertainty Limitations
//! - [`Flux::signal`] and [`Flux::uncertainty`] are in uncalibrated scene-linear
//!   Rec.2020 luminance * native pixel area.
//! - Because [`LinearFrame`] carries no calibrated sensor gain (`e-/unit`),
//!   [`Flux::uncertainty`] and the standard error returned by [`differential`]
//!   capture only local background/read-noise scatter and background-mean error;
//!   they do **not** include source Poisson shot noise and should be treated as
//!   a background-noise lower bound.

#[cfg(test)]
mod tests;

use crate::LinearFrame;
use rawr_color::REC2020_TO_XYZ_D65;
use std::f64::consts::{LN_10, PI};
use std::sync::atomic::{AtomicBool, Ordering};
use thiserror::Error;

/// Minimum valid circular aperture radius in native sensor pixels.
pub const MIN_RADIUS: f32 = 1.5;
/// Maximum valid circular aperture radius in native sensor pixels.
pub const MAX_RADIUS: f32 = 40.0;

const MAX_DIMENSION: u32 = 65_535;
const MAX_PIXELS: usize = 160_000_000;
const WEIGHT_EPS: f64 = 1e-12;
const SIGMA_CLIP_ITERS: usize = 5;
const SIGMA_CLIP_KAPPA: f64 = 3.0;
const MAD_TO_SIGMA: f64 = 1.482_602_218_505_602;
const MIN_SKY_SAMPLES: usize = 16;
const MIN_IN_BOUNDS_FRACTION: f64 = 0.5;
const MIN_USABLE_FRACTION: f64 = 0.6;
const MAG_ERR_SCALE: f64 = 2.5 / LN_10;

/// Background-subtracted circular aperture photometry result.
///
/// `signal` and `uncertainty` are in uncalibrated scene-linear Rec.2020 signed
/// luminance * native pixels. `background`, `background_sigma`, and `peak` are
/// signed linear Rec.2020 luminance per pixel.
///
/// `uncertainty` reflects local annulus background scatter and sky-mean
/// estimation error only; it excludes source Poisson shot noise because
/// [`LinearFrame`] does not provide calibrated sensor gain.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Flux {
    /// Background-subtracted integrated flux inside the circular aperture.
    pub signal: f64,
    /// Estimated background-noise standard error of `signal` (excludes shot noise).
    pub uncertainty: f64,
    /// Sigma-clipped mean local sky background per pixel.
    pub background: f64,
    /// Sample standard deviation per pixel of the sigma-clipped annulus inliers.
    pub background_sigma: f64,
    /// Exact fractional aperture area in native pixels (`pi * radius^2`).
    pub area: f64,
    /// Number of finite, unsaturated, unclipped annulus pixels used for sky.
    pub sky_samples: usize,
    /// Maximum per-pixel signed linear Rec.2020 luminance inside the aperture.
    pub peak: f64,
}

/// Errors returned by [`measure`] and [`differential`].
#[derive(Debug, Clone, Copy, PartialEq, Error)]
pub enum Error {
    #[error("aperture photometry cancelled")]
    Cancelled,
    #[error("invalid frame buffer for {width}x{height} image ({actual} pixels)")]
    InvalidFrame {
        width: u32,
        height: u32,
        actual: usize,
    },
    #[error("invalid aperture center ({x}, {y})")]
    InvalidCenter { x: f32, y: f32 },
    #[error("aperture radius {radius} px is outside valid range 1.5..=40.0 px")]
    InvalidRadius { radius: f32 },
    #[error("saturation threshold {saturation} must be finite and positive")]
    InvalidSaturation { saturation: f32 },
    #[error(
        "aperture at ({x}, {y}) with radius {radius} px is clipped by {width}x{height} frame bounds"
    )]
    OutOfBounds {
        x: f32,
        y: f32,
        radius: f32,
        width: u32,
        height: u32,
    },
    #[error("non-finite pixel inside aperture at ({x}, {y})")]
    NonFinitePixel { x: u32, y: u32 },
    #[error("saturated pixel inside aperture at ({x}, {y}): value {value} >= {threshold}")]
    Saturated {
        x: u32,
        y: u32,
        value: f32,
        threshold: f32,
    },
    #[error("local sky annulus is contaminated or unusable ({usable} of {total} pixels usable)")]
    ContaminatedBackground { usable: usize, total: usize },
    #[error("background-subtracted aperture signal {signal} is not positive")]
    NonPositiveSignal { signal: f64 },
    #[error("flux uncertainty {uncertainty} must be finite and non-negative")]
    InvalidUncertainty { uncertainty: f64 },
}

/// Measures background-subtracted circular aperture flux at the supplied
/// zero-based native sensor pixel `center` with fractional `radius` (`1.5..=40.0` px).
///
/// The supplied `center` is kept verbatim (no recentering). Rejects frames with
/// invalid buffers, out-of-range parameters, edge-clipped apertures or severely
/// clipped annuli, non-finite or saturated aperture pixels (`any channel >= saturation`
/// or `signed_luminance >= saturation`), heavily contaminated sky annuli,
/// non-positive net flux, and cancellation via `stop`.
pub fn measure(
    frame: &LinearFrame,
    center: [f32; 2],
    radius: f32,
    saturation: f32,
    stop: &AtomicBool,
) -> Result<Flux, Error> {
    check_cancel(stop)?;
    let (w, h) = validate_frame(frame)?;
    validate_params(center, radius, saturation)?;

    let cx = f64::from(center[0]);
    let cy = f64::from(center[1]);
    let r = f64::from(radius);
    if cx - r < -0.5 || cx + r > w as f64 - 0.5 || cy - r < -0.5 || cy + r > h as f64 - 0.5 {
        return Err(Error::OutOfBounds {
            x: center[0],
            y: center[1],
            radius,
            width: frame.width,
            height: frame.height,
        });
    }

    let ap = integrate_aperture(frame, [cx, cy], r, saturation, stop)?;
    let sky = estimate_annulus_sky(frame, center, radius, saturation, ap.peak, stop)?;

    let signal = ap.raw_sum - ap.area * sky.background;
    let round_eps = 64.0 * f64::EPSILON * (ap.raw_abs_sum + ap.area * sky.background.abs());
    if !signal.is_finite() || signal <= round_eps {
        return Err(Error::NonPositiveSignal { signal });
    }

    let noise_scale = (ap.weight_sq_sum + (ap.area * ap.area) / (sky.samples as f64)).sqrt();
    let uncertainty = sky.sigma * noise_scale;
    if !uncertainty.is_finite() || uncertainty < 0.0 {
        return Err(Error::InvalidUncertainty { uncertainty });
    }

    check_cancel(stop)?;
    Ok(Flux {
        signal,
        uncertainty,
        background: sky.background,
        background_sigma: sky.sigma,
        area: ap.area,
        sky_samples: sky.samples,
        peak: ap.peak,
    })
}

/// Computes differential instrumental magnitude `m_target - m_comparison` and its
/// first-order propagated standard error, both in magnitudes (`mag`).
///
/// Uses Pogson's definition:
/// `delta_mag = -2.5 * log10(target.signal / comparison.signal)`
/// (negative when `target` is brighter than `comparison`).
///
/// # Units and Limitations
/// - Returns `[delta_mag, sigma_mag]` in **magnitudes (`mag`)**.
/// - `sigma_mag = (2.5 / ln(10)) * hypot(target.uncertainty / target.signal,
///   comparison.uncertainty / comparison.signal)` propagates only the supplied
///   [`Flux::uncertainty`] values (local sky/read-noise estimates).
/// - Does **not** claim or include source Poisson shot noise (sensor gain is
///   unknown), scintillation, correlated demosaic noise, color/extinction terms,
///   or asymmetric low-SNR magnitude errors.
pub fn differential(target: &Flux, comparison: &Flux) -> Result<[f64; 2], Error> {
    validate_flux(target)?;
    validate_flux(comparison)?;

    let raw_delta = -2.5 * (target.signal.log10() - comparison.signal.log10());
    let delta_mag = if raw_delta == 0.0 { 0.0 } else { raw_delta };
    let sigma_mag = MAG_ERR_SCALE
        * (target.uncertainty / target.signal).hypot(comparison.uncertainty / comparison.signal);

    if !delta_mag.is_finite() {
        return Err(Error::NonPositiveSignal {
            signal: target.signal,
        });
    }
    if !sigma_mag.is_finite() {
        return Err(Error::InvalidUncertainty {
            uncertainty: sigma_mag,
        });
    }
    Ok([delta_mag, sigma_mag])
}

fn validate_flux(flux: &Flux) -> Result<(), Error> {
    if !flux.signal.is_finite() || flux.signal <= 0.0 {
        return Err(Error::NonPositiveSignal {
            signal: flux.signal,
        });
    }
    if !flux.uncertainty.is_finite() || flux.uncertainty < 0.0 {
        return Err(Error::InvalidUncertainty {
            uncertainty: flux.uncertainty,
        });
    }
    Ok(())
}

struct ApertureSum {
    raw_sum: f64,
    raw_abs_sum: f64,
    area: f64,
    weight_sq_sum: f64,
    peak: f64,
}

struct SkyEstimate {
    background: f64,
    sigma: f64,
    samples: usize,
}

#[inline]
fn check_cancel(stop: &AtomicBool) -> Result<(), Error> {
    if stop.load(Ordering::Acquire) {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}

fn validate_frame(frame: &LinearFrame) -> Result<(usize, usize), Error> {
    let invalid = || Error::InvalidFrame {
        width: frame.width,
        height: frame.height,
        actual: frame.rgb.len(),
    };
    if frame.width == 0
        || frame.height == 0
        || frame.width > MAX_DIMENSION
        || frame.height > MAX_DIMENSION
    {
        return Err(invalid());
    }
    let (w, h) = (frame.width as usize, frame.height as usize);
    let expected = w.checked_mul(h).ok_or_else(invalid)?;
    if expected > MAX_PIXELS || frame.rgb.len() != expected {
        return Err(invalid());
    }
    Ok((w, h))
}

fn validate_params(center: [f32; 2], radius: f32, saturation: f32) -> Result<(), Error> {
    if !center[0].is_finite() || !center[1].is_finite() {
        return Err(Error::InvalidCenter {
            x: center[0],
            y: center[1],
        });
    }
    if !radius.is_finite() || !(MIN_RADIUS..=MAX_RADIUS).contains(&radius) {
        return Err(Error::InvalidRadius { radius });
    }
    if !saturation.is_finite() || saturation <= 0.0 {
        return Err(Error::InvalidSaturation { saturation });
    }
    Ok(())
}

fn integrate_aperture(
    frame: &LinearFrame,
    [cx, cy]: [f64; 2],
    r: f64,
    saturation: f32,
    stop: &AtomicBool,
) -> Result<ApertureSum, Error> {
    let (w, h) = (frame.width as usize, frame.height as usize);
    let x0 = (cx - r - 0.5).floor().max(0.0) as usize;
    let x1 = (cx + r + 0.5).ceil().min((w - 1) as f64) as usize;
    let y0 = (cy - r - 0.5).floor().max(0.0) as usize;
    let y1 = (cy + r + 0.5).ceil().min((h - 1) as f64) as usize;
    let sat_f64 = f64::from(saturation);

    let mut raw_sum = 0.0f64;
    let mut raw_abs_sum = 0.0f64;
    let mut area = 0.0f64;
    let mut weight_sq_sum = 0.0f64;
    let mut peak = f64::NEG_INFINITY;

    for py in y0..=y1 {
        check_cancel(stop)?;
        let row = &frame.rgb[py * w..(py + 1) * w];
        let py0 = (py as f64 - 0.5) - cy;
        let py1 = (py as f64 + 0.5) - cy;
        for (offset, &rgb) in row[x0..=x1].iter().enumerate() {
            let px = x0 + offset;
            let px0 = (px as f64 - 0.5) - cx;
            let px1 = (px as f64 + 0.5) - cx;
            let weight = circle_rect_area(px0, px1, py0, py1, r);
            if weight <= WEIGHT_EPS {
                continue;
            }
            if !is_finite_rgb(rgb) {
                return Err(Error::NonFinitePixel {
                    x: px as u32,
                    y: py as u32,
                });
            }
            let luma = signed_luminance(rgb);
            if !luma.is_finite() {
                return Err(Error::NonFinitePixel {
                    x: px as u32,
                    y: py as u32,
                });
            }
            let max_ch = rgb[0].max(rgb[1]).max(rgb[2]);
            if max_ch >= saturation || luma >= sat_f64 {
                return Err(Error::Saturated {
                    x: px as u32,
                    y: py as u32,
                    value: max_ch.max(luma as f32),
                    threshold: saturation,
                });
            }
            raw_sum += weight * luma;
            raw_abs_sum += weight * luma.abs();
            area += weight;
            weight_sq_sum += weight * weight;
            peak = peak.max(luma);
        }
    }

    if !area.is_finite() || area <= 0.0 || !peak.is_finite() {
        return Err(Error::NonPositiveSignal { signal: 0.0 });
    }
    Ok(ApertureSum {
        raw_sum,
        raw_abs_sum,
        area,
        weight_sq_sum,
        peak,
    })
}

fn estimate_annulus_sky(
    frame: &LinearFrame,
    center: [f32; 2],
    radius: f32,
    saturation: f32,
    peak: f64,
    stop: &AtomicBool,
) -> Result<SkyEstimate, Error> {
    let (w, h) = (frame.width as usize, frame.height as usize);
    let cx = f64::from(center[0]);
    let cy = f64::from(center[1]);
    let r = f64::from(radius);
    let r_in = r + (0.4 * r).max(2.0);
    let r_out = r_in + (0.6 * r).max(4.0);
    let r_in_sq = r_in * r_in;
    let r_out_sq = r_out * r_out;
    let nominal_area = PI * (r_out_sq - r_in_sq);
    let sat_f64 = f64::from(saturation);

    let x0 = (cx - r_out).floor().max(0.0) as usize;
    let x1 = (cx + r_out).ceil().min((w - 1) as f64) as usize;
    let y0 = (cy - r_out).floor().max(0.0) as usize;
    let y1 = (cy + r_out).ceil().min((h - 1) as f64) as usize;

    let mut samples = Vec::with_capacity((nominal_area.ceil() as usize).min(16_384));
    let mut in_bounds = 0usize;

    for py in y0..=y1 {
        check_cancel(stop)?;
        let row = &frame.rgb[py * w..(py + 1) * w];
        let dy = py as f64 - cy;
        let dy2 = dy * dy;
        for (offset, &rgb) in row[x0..=x1].iter().enumerate() {
            let px = x0 + offset;
            let dx = px as f64 - cx;
            let d2 = dx * dx + dy2;
            if d2 < r_in_sq || d2 > r_out_sq {
                continue;
            }
            in_bounds += 1;
            if !is_finite_rgb(rgb) {
                continue;
            }
            let luma = signed_luminance(rgb);
            if !luma.is_finite() {
                continue;
            }
            let max_ch = rgb[0].max(rgb[1]).max(rgb[2]);
            if max_ch >= saturation || luma >= sat_f64 {
                continue;
            }
            samples.push(luma);
        }
    }

    let min_in_bounds =
        ((nominal_area * MIN_IN_BOUNDS_FRACTION).ceil() as usize).max(MIN_SKY_SAMPLES);
    if in_bounds < min_in_bounds {
        return Err(Error::OutOfBounds {
            x: center[0],
            y: center[1],
            radius,
            width: frame.width,
            height: frame.height,
        });
    }

    sigma_clip(&mut samples, peak);
    let min_usable =
        ((in_bounds as f64 * MIN_USABLE_FRACTION).ceil() as usize).max(MIN_SKY_SAMPLES);
    if samples.len() < min_usable {
        return Err(Error::ContaminatedBackground {
            usable: samples.len(),
            total: in_bounds,
        });
    }

    let n = samples.len();
    let med = median_f64(&mut samples);
    let background = med + samples.iter().map(|&v| v - med).sum::<f64>() / (n as f64);
    let var = if n > 1 {
        samples
            .iter()
            .map(|&v| (v - background).powi(2))
            .sum::<f64>()
            / ((n - 1) as f64)
    } else {
        0.0
    };
    let sigma = var.max(0.0).sqrt();
    if !background.is_finite() || !sigma.is_finite() {
        return Err(Error::ContaminatedBackground {
            usable: 0,
            total: in_bounds,
        });
    }

    Ok(SkyEstimate {
        background,
        sigma,
        samples: n,
    })
}

fn sigma_clip(samples: &mut Vec<f64>, peak: f64) {
    let mut devs = Vec::with_capacity(samples.len());
    for _ in 0..SIGMA_CLIP_ITERS {
        if samples.len() < MIN_SKY_SAMPLES {
            break;
        }
        let med = median_f64(samples);
        devs.clear();
        devs.extend(samples.iter().map(|&v| (v - med).abs()));
        let sigma = MAD_TO_SIGMA * median_f64(&mut devs);
        // On very quiet skies, repeated MAD clipping can chase the smooth
        // outer PSF all the way down to a single quantized sky value. Keep
        // variations below 0.01% of the star contrast in the sky estimate.
        let wing_floor = (peak - med).max(0.) * 1e-4;
        let limit = (SIGMA_CLIP_KAPPA * sigma)
            .max(wing_floor)
            .max(f64::from(f32::EPSILON) * med.abs());
        let prev = samples.len();
        samples.retain(|&v| (v - med).abs() <= limit);
        if samples.len() == prev {
            break;
        }
    }
}

fn median_f64(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mid = values.len() / 2;
    let hi = *values.select_nth_unstable_by(mid, f64::total_cmp).1;
    if values.len().is_multiple_of(2) {
        let lo = values[..mid]
            .iter()
            .copied()
            .max_by(f64::total_cmp)
            .unwrap_or(hi);
        0.5 * (lo + hi)
    } else {
        hi
    }
}

#[inline]
fn is_finite_rgb(rgb: [f32; 3]) -> bool {
    rgb[0].is_finite() && rgb[1].is_finite() && rgb[2].is_finite()
}

/// Signed linear Rec.2020 luminance (`Y` row of [`REC2020_TO_XYZ_D65`]).
/// Does not clamp negative values so dark-subtracted sky noise remains unbiased.
#[inline]
fn signed_luminance(rgb: [f32; 3]) -> f64 {
    let y = REC2020_TO_XYZ_D65.0[1];
    f64::from(y[0]) * f64::from(rgb[0])
        + f64::from(y[1]) * f64::from(rgb[1])
        + f64::from(y[2]) * f64::from(rgb[2])
}

/// Exact intersection area of disk `x^2 + y^2 <= r^2` with rectangle `[x0, x1] x [y0, y1]`.
fn circle_rect_area(x0: f64, x1: f64, y0: f64, y1: f64, r: f64) -> f64 {
    let r2 = r * r;
    let min_x = 0.0f64.max(x0).max(-x1);
    let min_y = 0.0f64.max(y0).max(-y1);
    if min_x * min_x + min_y * min_y >= r2 {
        return 0.0;
    }
    let max_x = x0.abs().max(x1.abs());
    let max_y = y0.abs().max(y1.abs());
    if max_x * max_x + max_y * max_y <= r2 {
        return (x1 - x0) * (y1 - y0);
    }

    let mut xs = [(0.0, 0.0); 2];
    let nx = split_interval_at_zero(x0, x1, &mut xs);
    let mut ys = [(0.0, 0.0); 2];
    let ny = split_interval_at_zero(y0, y1, &mut ys);

    let mut area = 0.0;
    for &(a, b) in &xs[..nx] {
        for &(c, d) in &ys[..ny] {
            area += circle_quadrant_rect_area(a, b, c, d, r, r2);
        }
    }
    area
}

#[inline]
fn split_interval_at_zero(lo: f64, hi: f64, out: &mut [(f64, f64); 2]) -> usize {
    if hi <= 0.0 {
        out[0] = (-hi, -lo);
        1
    } else if lo >= 0.0 {
        out[0] = (lo, hi);
        1
    } else {
        out[0] = (0.0, -lo);
        out[1] = (0.0, hi);
        2
    }
}

/// Exact intersection area of disk `x^2 + y^2 <= r^2` with first-quadrant
/// rectangle `[a, b] x [c, d]` where `0 <= a <= b` and `0 <= c <= d`.
#[inline]
fn circle_quadrant_rect_area(a: f64, b: f64, c: f64, d: f64, r: f64, r2: f64) -> f64 {
    if a >= b || c >= d || a * a + c * c >= r2 {
        return 0.0;
    }
    if b * b + d * d <= r2 {
        return (b - a) * (d - c);
    }
    let x_hi = (r2 - d * d).max(0.0).sqrt();
    let x_lo = (r2 - c * c).max(0.0).sqrt();
    let m1 = x_hi.clamp(a, b);
    let m2 = x_lo.clamp(m1, b);
    let rect_part = (m1 - a) * (d - c);
    let arc_part = if m2 > m1 {
        circle_antiderivative(m2, r, r2) - circle_antiderivative(m1, r, r2) - c * (m2 - m1)
    } else {
        0.0
    };
    (rect_part + arc_part).max(0.0)
}

#[inline]
fn circle_antiderivative(x: f64, r: f64, r2: f64) -> f64 {
    let y = (r2 - x * x).max(0.0).sqrt();
    let theta = (x / r).clamp(-1.0, 1.0).asin();
    0.5 * (x * y + r2 * theta)
}
