//! Automatic night-landscape sky/foreground segmentation and manual horizon mask generation.
//!
//! Operates directly on unbounded Linear Rec.2020 [`crate::LinearFrame`] buffers using an
//! exposure-adaptive logarithmic tone transform so both very dark night RAW frames and bright
//! twilight frames share consistent contrast scaling.
//!
//! Pipeline overview for [`detect`]:
//! 1. **Bounded coarse feature extraction** (`features`): downsamples to a bounded working grid
//!    (longest side `<= 384` px) while recording star-suppressed RGB and per-cell sub-pixel
//!    `min2`/`max2` detail envelopes for thin branches and canopy gaps.
//! 2. **Landscape horizon inference** (`horizon`): O(W*H) dynamic programming combining
//!    two-region piecewise-linear sky / foreground fit error, multi-scale luminance and color
//!    edges, optional star evidence, and a truncated-L1 smoothness prior, with all-sky detection.
//! 3. **Non-monotonic refinement & full-resolution detail upsampling** (`refine`): recovers
//!    connected foreground protrusions (trees, branches, spires) and enclosed sky gaps (canopy
//!    openings, rock arches), protects stars from inversion, and streams native-resolution color
//!    matting over the boundary band directly into the output alpha buffer.

mod features;
mod horizon;
mod refine;
#[cfg(test)]
mod tests;
mod upsample;

use crate::LinearFrame;
use std::sync::atomic::{AtomicBool, Ordering};
use thiserror::Error;
use tracing::debug;

/// Maximum supported frame dimension on either axis.
const MAX_DIMENSION: u32 = 65_535;

/// Maximum supported pixel count per frame (bounds output allocation and working buffers).
const MAX_PIXELS: usize = 160_000_000;

/// Longest side of the bounded coarse analysis grid.
pub(super) const MAX_COARSE_DIM: usize = 384;

/// Errors returned by sky/foreground mask generation.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum SkyError {
    /// Operation was interrupted via the caller's cancellation flag.
    #[error("sky mask generation cancelled")]
    Cancelled,

    /// Frame dimensions are zero or exceed supported limits.
    #[error("invalid or oversized frame dimensions ({width}x{height})")]
    InvalidDimensions { width: u32, height: u32 },

    /// Pixel buffer length does not match `width * height`.
    #[error("invalid pixel buffer length: expected {expected} pixels, got {actual}")]
    InvalidPixelBuffer { expected: usize, actual: usize },

    /// Manual horizon parameters are non-finite.
    #[error("invalid horizon parameters: height={height}, feather={feather}")]
    InvalidHorizon { height: f32, feather: f32 },
}

/// Checks whether the caller requested cancellation.
#[inline]
pub(super) fn check_cancelled(cancel: &AtomicBool) -> Result<(), SkyError> {
    if cancel.load(Ordering::Acquire) {
        Err(SkyError::Cancelled)
    } else {
        Ok(())
    }
}

/// Validates frame dimensions and pixel buffer length using checked arithmetic.
pub(super) fn validate_frame(frame: &LinearFrame) -> Result<(usize, usize), SkyError> {
    let (w, h) = (frame.width, frame.height);
    if w == 0 || h == 0 || w > MAX_DIMENSION || h > MAX_DIMENSION {
        return Err(SkyError::InvalidDimensions {
            width: w,
            height: h,
        });
    }
    let width = w as usize;
    let height = h as usize;
    let expected = width
        .checked_mul(height)
        .ok_or(SkyError::InvalidDimensions {
            width: w,
            height: h,
        })?;
    if expected > MAX_PIXELS {
        return Err(SkyError::InvalidDimensions {
            width: w,
            height: h,
        });
    }
    if frame.rgb.len() != expected {
        return Err(SkyError::InvalidPixelBuffer {
            expected,
            actual: frame.rgb.len(),
        });
    }
    Ok((width, height))
}

/// Automatically detects a full-resolution night-landscape sky alpha mask (`0..=255`).
///
/// - `255` indicates pure sky (top row is treated as the sky side).
/// - `0` indicates pure foreground/ground.
/// - `stars` are optional detected star positions `[x, y]` in native pixel coordinates; passing
///   an empty slice disables star-position cues while preserving star-peak protection.
pub fn detect(
    frame: &LinearFrame,
    stars: &[[f32; 2]],
    cancel: &AtomicBool,
) -> Result<Vec<u8>, SkyError> {
    check_cancelled(cancel)?;
    let (w, h) = validate_frame(frame)?;

    if w == 1 && h == 1 {
        return Ok(vec![255u8]);
    }

    let (tone, coarse) = features::extract_coarse(frame, stars, cancel)?;
    let est = horizon::infer_horizon(&coarse, stars, cancel)?;

    if est.all_sky {
        check_cancelled(cancel)?;
        debug!(
            width = w,
            height = h,
            stars = stars.len(),
            "sky mask detected all-sky frame"
        );
        return Ok(vec![255u8; w * h]);
    }

    let plan = refine::build_coarse_mask(&coarse, &est, cancel)?;
    let mask = upsample::upsample_to_full_res(frame, &tone, &coarse, &plan, stars, cancel)?;

    debug!(
        width = w,
        height = h,
        coarse_w = coarse.w,
        coarse_h = coarse.h,
        stars = stars.len(),
        boundary_strength = est.boundary_strength,
        "sky mask generated"
    );

    Ok(mask)
}

/// Generates a manual horizontal sky/foreground override mask (`0..=255`).
///
/// - `height`: normalized horizon position measured from the top of the frame (`0.0..=1.0`;
///   `0.0` is all ground, `1.0` is all sky). Finite values outside `0.0..=1.0` are clamped.
/// - `feather`: smooth transition band width as a fraction of image height (`0.0..=0.2`).
///   Finite values outside `0.0..=0.2` are clamped.
/// - Non-finite parameters return [`SkyError::InvalidHorizon`].
pub fn horizon(
    frame: &LinearFrame,
    height: f32,
    feather: f32,
    cancel: &AtomicBool,
) -> Result<Vec<u8>, SkyError> {
    check_cancelled(cancel)?;
    let (w, h) = validate_frame(frame)?;

    if !height.is_finite() || !feather.is_finite() {
        return Err(SkyError::InvalidHorizon { height, feather });
    }

    horizon::generate_manual_horizon(
        w,
        h,
        height.clamp(0.0, 1.0),
        feather.clamp(0.0, 0.2),
        cancel,
    )
}
