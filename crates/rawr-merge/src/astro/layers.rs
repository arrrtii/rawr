//! Scene-linear starless layer reconstruction, signed star residual extraction,
//! and lossless star recomposition for RAWr Astro.
//!
//! Operates directly on unbounded, signed Linear Rec.2020 [`LinearFrame`] data:
//! 1. **PSF-aware local star detection** (when `stars` is empty) or **seeded PSF
//!    refinement + manual mask honor** (when `stars` carries probabilities from
//!    `edit::Prepared::masks()[0]` and/or manual brush edits). Linear sky
//!    gradients cancel in opposite-pair radial profiles; azimuthal plane-fit
//!    consistency, flat-shelf and ridge vetoes, and quadratic dome subtraction
//!    protect diffuse extended nebulae and sharp hard edges.
//! 2. **Bounded, edge-conservative footprint expansion** traces 16 radial
//!    sectors up to [`MAX_STAR_RADIUS`] pixels using local per-channel planes,
//!    stopping before hard cliffs, foreground boundaries, or rising neighbors.
//! 3. **Coarse-to-fine multi-grid harmonic reconstruction** (pyramid pull-push
//!    initialization + sparse span-based Red-Black SOR Laplace relaxation)
//!    reconstructs masked star footprints while leaving unmasked background and
//!    nebula pixels bit-for-bit untouched.

mod detect;
mod footprint;
mod reconstruct;
mod sor;
#[cfg(test)]
mod tests;

use crate::{LinearFrame, fusion::MAX_PIXELS};
use rawr_color::REC2020_TO_XYZ_D65;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use thiserror::Error;
use tracing::debug;

/// Maximum supported image dimension on either axis, matching `edit::Prepared`.
const MAX_DIMENSION: u32 = u16::MAX as u32;
/// Maximum finite sample magnitude accepted before arithmetic overflow risk.
const MAX_ABS_SAMPLE: f32 = 1e30;
/// Hard cap on automatic PSF footprint expansion radius in pixels.
pub const MAX_STAR_RADIUS: usize = 24;
/// Row band height for deterministic parallel detection and SOR halos.
pub(super) const BAND_ROWS: usize = 64;

/// Errors returned by Astro starless layer reconstruction and recomposition.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum Error {
    #[error("astro layer processing cancelled")]
    Cancelled,
    #[error("invalid or oversized astro frame dimensions ({width}x{height})")]
    InvalidDimensions { width: u32, height: u32 },
    #[error("invalid {role} pixel buffer length: expected {expected} pixels, got {actual}")]
    InvalidPixelBuffer {
        role: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("{role} dimensions ({got_w}x{got_h}) do not match frame ({expected_w}x{expected_h})")]
    DimensionMismatch {
        role: &'static str,
        expected_w: u32,
        expected_h: u32,
        got_w: u32,
        got_h: u32,
    },
    #[error("invalid star mask length: expected empty or {expected} bytes, got {actual}")]
    InvalidMask { expected: usize, actual: usize },
    #[error("{role} contains non-finite or out-of-range linear samples")]
    InvalidPixel { role: &'static str },
    #[error("invalid star mix amount ({amount}): expected a finite value in 0.0..=2.0")]
    InvalidAmount { amount: f32 },
}

/// Reconstructs a starless scene-linear background frame from `frame`.
///
/// - When `stars` is empty (`&[]`), stars are detected automatically via
///   bounded PSF-aware local peak analysis and expanded into their decaying
///   wings while preserving diffuse gradients, extended nebulae, and hard edges.
/// - When `stars` has `width * height` bytes (for example `Prepared::masks()[0]`
///   with optional manual brush additions or erasures), `stars` is authoritative:
///   zeroed regions are not re-seeded (honoring manual erasures), painted
///   regions are reconstructed even without a Gaussian peak, and seeded star
///   cores receive bounded PSF-aware wing expansion.
pub fn starless(
    frame: &LinearFrame,
    stars: &[u8],
    stop: &AtomicBool,
) -> Result<LinearFrame, Error> {
    check(stop)?;
    let (w, h) = validate_frame(frame, "frame")?;
    let pixel_count = w * h;
    if !stars.is_empty() && stars.len() != pixel_count {
        return Err(Error::InvalidMask {
            expected: pixel_count,
            actual: stars.len(),
        });
    }

    let blend_alpha = detect::build_star_mask(frame, stars, w, h, stop)?;
    check(stop)?;

    let summary = reconstruct::scan_mask(&blend_alpha, w, h, stop)?;
    if summary.hole_count == 0 || summary.hole_count == pixel_count {
        return Ok(frame.clone());
    }

    let mut out = frame.clone();
    reconstruct::reconstruct_background(frame, &blend_alpha, summary, &mut out, stop)?;

    if summary.has_partial {
        reconstruct::apply_partial_blend(frame, &blend_alpha, &mut out.rgb, w, stop)?;
    }

    debug!(
        width = frame.width,
        height = frame.height,
        masked_pixels = summary.hole_count,
        used_external_mask = !stars.is_empty(),
        "reconstructed astro starless layer"
    );

    Ok(out)
}

/// Recomposes `frame` in place against `starless` with star strength `amount`.
///
/// - `amount == 0.0` produces an exact copy of `starless`.
/// - `amount == 1.0` preserves `frame` bit-for-bit (exact identity).
/// - `amount == 2.0` doubles the signed star residual (`frame + (frame - starless)`).
///
/// Accepts finite `amount` in `0.0..=2.0` and validates both buffers before
/// mutating `frame`.
pub fn mix(
    frame: &mut LinearFrame,
    starless: &LinearFrame,
    amount: f32,
    stop: &AtomicBool,
) -> Result<(), Error> {
    check(stop)?;
    if !amount.is_finite() || !(0.0..=2.0).contains(&amount) {
        return Err(Error::InvalidAmount { amount });
    }
    validate_matching_frames(frame, starless)?;
    validate_finite_rgb(&frame.rgb, "frame", stop)?;
    validate_finite_rgb(&starless.rgb, "starless", stop)?;

    if amount == 1.0 {
        return Ok(());
    }

    if amount == 0.0 {
        frame
            .rgb
            .par_chunks_mut(4096)
            .zip(starless.rgb.par_chunks(4096))
            .try_for_each(|(dst, src)| {
                check(stop)?;
                dst.copy_from_slice(src);
                Ok(())
            })?;
        return Ok(());
    }

    let a = f64::from(amount);
    frame
        .rgb
        .par_chunks_mut(4096)
        .zip(starless.rgb.par_chunks(4096))
        .try_for_each(|(dst_chunk, src_chunk)| {
            check(stop)?;
            for (dst, &s) in dst_chunk.iter_mut().zip(src_chunk) {
                *dst = [
                    (f64::from(s[0]) + a * (f64::from(dst[0]) - f64::from(s[0]))) as f32,
                    (f64::from(s[1]) + a * (f64::from(dst[1]) - f64::from(s[1]))) as f32,
                    (f64::from(s[2]) + a * (f64::from(dst[2]) - f64::from(s[2]))) as f32,
                ];
            }
            Ok(())
        })?;
    Ok(())
}

/// Computes the signed linear star residual `frame - starless`.
///
/// Negative and `> 1.0` HDR values are preserved without clamping.
pub fn residual(
    frame: &LinearFrame,
    starless: &LinearFrame,
    stop: &AtomicBool,
) -> Result<LinearFrame, Error> {
    check(stop)?;
    validate_matching_frames(frame, starless)?;

    let mut out = LinearFrame::zeros(frame.width, frame.height);
    out.rgb
        .par_chunks_mut(4096)
        .zip(frame.rgb.par_chunks(4096))
        .zip(starless.rgb.par_chunks(4096))
        .try_for_each(|((dst_chunk, frame_chunk), sl_chunk)| {
            check(stop)?;
            for ((dst, &f), &s) in dst_chunk.iter_mut().zip(frame_chunk).zip(sl_chunk) {
                if !is_valid_rgb(f) {
                    return Err(Error::InvalidPixel { role: "frame" });
                }
                if !is_valid_rgb(s) {
                    return Err(Error::InvalidPixel { role: "starless" });
                }
                *dst = [f[0] - s[0], f[1] - s[1], f[2] - s[2]];
            }
            Ok(())
        })?;
    Ok(out)
}

#[inline]
pub(super) fn check(stop: &AtomicBool) -> Result<(), Error> {
    if stop.load(Ordering::Acquire) {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}

#[inline]
pub(super) fn is_valid_rgb(rgb: [f32; 3]) -> bool {
    rgb[0].is_finite()
        && rgb[1].is_finite()
        && rgb[2].is_finite()
        && rgb[0].abs() <= MAX_ABS_SAMPLE
        && rgb[1].abs() <= MAX_ABS_SAMPLE
        && rgb[2].abs() <= MAX_ABS_SAMPLE
}

fn validate_frame(frame: &LinearFrame, role: &'static str) -> Result<(usize, usize), Error> {
    let (w, h) = (frame.width, frame.height);
    if w == 0 || h == 0 || w > MAX_DIMENSION || h > MAX_DIMENSION {
        return Err(Error::InvalidDimensions {
            width: w,
            height: h,
        });
    }
    let width = w as usize;
    let height = h as usize;
    let expected = width
        .checked_mul(height)
        .filter(|&n| n <= MAX_PIXELS)
        .ok_or(Error::InvalidDimensions {
            width: w,
            height: h,
        })?;
    if frame.rgb.len() != expected {
        return Err(Error::InvalidPixelBuffer {
            role,
            expected,
            actual: frame.rgb.len(),
        });
    }
    Ok((width, height))
}

fn validate_matching_frames(frame: &LinearFrame, starless: &LinearFrame) -> Result<(), Error> {
    let (fw, fh) = validate_frame(frame, "frame")?;
    let (sw, sh) = validate_frame(starless, "starless")?;
    if (fw, fh) != (sw, sh) {
        return Err(Error::DimensionMismatch {
            role: "starless",
            expected_w: frame.width,
            expected_h: frame.height,
            got_w: starless.width,
            got_h: starless.height,
        });
    }
    Ok(())
}

fn validate_finite_rgb(
    rgb: &[[f32; 3]],
    role: &'static str,
    stop: &AtomicBool,
) -> Result<(), Error> {
    rgb.par_chunks(4096).try_for_each(|chunk| {
        check(stop)?;
        if chunk.iter().all(|&px| is_valid_rgb(px)) {
            Ok(())
        } else {
            Err(Error::InvalidPixel { role })
        }
    })
}

/// Signed, strictly linear detection scalar blending Rec.2020 luminance and
/// channel mean so strongly colored (especially blue) stars stay detectable
/// without introducing nonlinear kinks on arbitrary signed RGB gradients.
#[inline]
pub(super) fn signed_detection_luma(rgb: [f32; 3]) -> f32 {
    let y = REC2020_TO_XYZ_D65.0[1];
    let rec_y = y[0] * rgb[0] + y[1] * rgb[1] + y[2] * rgb[2];
    let mean = (rgb[0] + rgb[1] + rgb[2]) * (1.0 / 3.0);
    0.5 * rec_y + 0.5 * mean
}

#[inline]
pub(super) fn sample_luma_in_bounds(
    luma: &[f32],
    w: usize,
    h: usize,
    x: f32,
    y: f32,
) -> Option<f32> {
    if x < 0.0 || y < 0.0 || x > (w - 1) as f32 || y > (h - 1) as f32 {
        return None;
    }
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let r0 = y0 * w;
    let r1 = y1 * w;
    let top = luma[r0 + x0] + (luma[r0 + x1] - luma[r0 + x0]) * fx;
    let bot = luma[r1 + x0] + (luma[r1 + x1] - luma[r1 + x0]) * fx;
    Some(top + (bot - top) * fy)
}

#[inline]
pub(super) fn sample_rgb_in_bounds(
    rgb: &[[f32; 3]],
    w: usize,
    h: usize,
    x: f32,
    y: f32,
) -> Option<[f32; 3]> {
    if x < 0.0 || y < 0.0 || x > (w - 1) as f32 || y > (h - 1) as f32 {
        return None;
    }
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let p00 = rgb[y0 * w + x0];
    let p10 = rgb[y0 * w + x1];
    let p01 = rgb[y1 * w + x0];
    let p11 = rgb[y1 * w + x1];
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    Some([
        p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11,
        p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11,
        p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11,
    ])
}

#[inline]
pub(super) fn add_rgb(sum: &mut [f32; 3], px: [f32; 3]) {
    sum[0] += px[0];
    sum[1] += px[1];
    sum[2] += px[2];
}

pub(super) fn median_slice(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mid = values.len() / 2;
    let (_, upper, _) = values.select_nth_unstable_by(mid, f32::total_cmp);
    let hi = *upper;
    if values.len().is_multiple_of(2) {
        let mut lo = f32::NEG_INFINITY;
        for &v in &values[..mid] {
            if v > lo {
                lo = v;
            }
        }
        0.5 * (lo + hi)
    } else {
        hi
    }
}
