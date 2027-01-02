//! Linear-RGB master accumulation, flat normalization, and in-place light calibration
//! for standard images, linear DNGs, and FITS frames.

use super::cosmetic::LinearCosmeticMap;
use super::loader::{alloc_zeroed, cfa_channel_name, check_cancel};
use super::{CalibrationError, FrameRole};
use crate::LinearFrame;
use rayon::prelude::*;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use tracing::warn;

/// Minimum normalized per-pixel flat gain accepted before treating a pixel as invalid/dead.
const MIN_VALID_FLAT_GAIN: f32 = 0.02;
/// Minimum channel mean required for a valid linear-RGB master flat.
const MIN_LINEAR_FLAT_MEAN: f64 = 1e-5;
/// Row chunk size used for parallel linear-RGB streaming updates and cancellation checks.
const LINEAR_CHUNK_PIXELS: usize = 4096;

/// Validates pixel buffer length and finiteness of a decoded linear-RGB frame.
pub(crate) fn validate_linear_pixels(
    rgb: &[[f32; 3]],
    expected_pixels: usize,
    role: FrameRole,
    path: &Path,
) -> Result<(), CalibrationError> {
    if rgb.len() != expected_pixels {
        return Err(CalibrationError::InvalidPixelData {
            role,
            path: path.to_path_buf(),
            reason: format!(
                "expected {expected_pixels} linear RGB pixels, got {}",
                rgb.len()
            ),
        });
    }
    let has_non_finite = rgb
        .par_chunks(LINEAR_CHUNK_PIXELS)
        .any(|chunk| chunk.iter().any(|px| !px.iter().all(|v| v.is_finite())));
    if has_non_finite {
        return Err(CalibrationError::InvalidPixelData {
            role,
            path: path.to_path_buf(),
            reason: "frame contains NaN or infinite pixel values".to_owned(),
        });
    }
    Ok(())
}

/// Streaming 3-channel running-mean accumulator (`f64` update into `f32` storage).
pub(crate) struct LinearAccumulator {
    mean: Vec<[f32; 3]>,
    count: u64,
}

impl LinearAccumulator {
    pub(crate) fn new(width: u32, height: u32) -> Result<Self, CalibrationError> {
        let len = (width as usize)
            .checked_mul(height as usize)
            .ok_or(CalibrationError::AllocationFailed { bytes: usize::MAX })?;
        let mean = alloc_zeroed(len, [0.0f32; 3])?;
        Ok(Self { mean, count: 0 })
    }

    pub(crate) fn as_slice(&self) -> &[[f32; 3]] {
        &self.mean
    }

    pub(crate) fn into_vec(self) -> Vec<[f32; 3]> {
        self.mean
    }

    pub(crate) fn push(
        &mut self,
        rgb: &[[f32; 3]],
        cancel: &AtomicBool,
    ) -> Result<(), CalibrationError> {
        self.count += 1;
        let inv_n = 1.0 / (self.count as f64);
        self.mean
            .par_chunks_mut(LINEAR_CHUNK_PIXELS)
            .zip(rgb.par_chunks(LINEAR_CHUNK_PIXELS))
            .try_for_each(|(dst_chunk, src_chunk)| {
                if cancel.load(Ordering::Relaxed) {
                    return Err(CalibrationError::Cancelled);
                }
                for (dst, src) in dst_chunk.iter_mut().zip(src_chunk.iter()) {
                    for c in 0..3 {
                        let prev = f64::from(dst[c]);
                        dst[c] = (prev + (f64::from(src[c]) - prev) * inv_n) as f32;
                    }
                }
                Ok(())
            })
    }
}

/// Bias-corrects (when `bias` is supplied), validates per RGB channel, and normalizes
/// a linear-RGB master flat in-place into per-channel inverse gains (`1.0 / normalized_flat`).
pub(crate) fn finalize_linear_flat(
    flat: &mut [[f32; 3]],
    bias: Option<&[[f32; 3]]>,
    cancel: &AtomicBool,
) -> Result<(), CalibrationError> {
    check_cancel(cancel)?;
    let total_pixels = flat.len() as u64;
    if total_pixels == 0 {
        return Err(CalibrationError::InvalidFlat {
            channel: "all",
            reason: "flat frame has zero pixels".to_owned(),
        });
    }

    if let Some(bias_buf) = bias {
        flat.par_chunks_mut(LINEAR_CHUNK_PIXELS)
            .zip(bias_buf.par_chunks(LINEAR_CHUNK_PIXELS))
            .try_for_each(|(f_chunk, b_chunk)| {
                if cancel.load(Ordering::Relaxed) {
                    return Err(CalibrationError::Cancelled);
                }
                for (f, b) in f_chunk.iter_mut().zip(b_chunk.iter()) {
                    for c in 0..3 {
                        f[c] -= b[c];
                    }
                }
                Ok(())
            })?;
    }

    // Pass 1: per-channel mean of positive finite pixels.
    let (sums, valid_counts) = flat
        .par_chunks(LINEAR_CHUNK_PIXELS)
        .map(|chunk| {
            if cancel.load(Ordering::Relaxed) {
                return Err(CalibrationError::Cancelled);
            }
            let mut s = [0.0f64; 3];
            let mut v = [0u64; 3];
            for px in chunk {
                for c in 0..3 {
                    let val = px[c];
                    if val.is_finite() && val > 0.0 {
                        s[c] += f64::from(val);
                        v[c] += 1;
                    }
                }
            }
            Ok((s, v))
        })
        .try_reduce(
            || ([0.0; 3], [0; 3]),
            |(s1, v1), (s2, v2)| {
                Ok((
                    [s1[0] + s2[0], s1[1] + s2[1], s1[2] + s2[2]],
                    [v1[0] + v2[0], v1[1] + v2[1], v1[2] + v2[2]],
                ))
            },
        )?;

    let mut means = [1.0f64; 3];
    for c in 0..3 {
        let invalid = total_pixels - valid_counts[c];
        if valid_counts[c] == 0 || invalid * 2 >= total_pixels {
            return Err(CalibrationError::InvalidFlat {
                channel: cfa_channel_name(c),
                reason: format!(
                    "{invalid} of {total_pixels} pixels are zero or negative after bias subtraction"
                ),
            });
        }
        let mean = sums[c] / (valid_counts[c] as f64);
        if !mean.is_finite() || mean < MIN_LINEAR_FLAT_MEAN {
            return Err(CalibrationError::InvalidFlat {
                channel: cfa_channel_name(c),
                reason: format!(
                    "channel mean signal ({mean:.6}) is below minimum usable flat level ({MIN_LINEAR_FLAT_MEAN:.6})"
                ),
            });
        }
        means[c] = mean;
    }

    // Pass 2: convert in-place to per-channel inverse gain, neutralizing dead/blocked pixels.
    let neutralized = flat
        .par_chunks_mut(LINEAR_CHUNK_PIXELS)
        .map(|chunk| {
            if cancel.load(Ordering::Relaxed) {
                return Err(CalibrationError::Cancelled);
            }
            let mut bad = [0u64; 3];
            for px in chunk {
                for c in 0..3 {
                    let norm = f64::from(px[c]) / means[c];
                    if norm.is_finite() && norm >= f64::from(MIN_VALID_FLAT_GAIN) {
                        px[c] = (1.0 / norm) as f32;
                    } else {
                        px[c] = 1.0;
                        bad[c] += 1;
                    }
                }
            }
            Ok(bad)
        })
        .try_reduce(
            || [0u64; 3],
            |a, b| Ok([a[0] + b[0], a[1] + b[1], a[2] + b[2]]),
        )?;

    for (c, &bad_count) in neutralized.iter().enumerate() {
        if bad_count * 2 >= total_pixels {
            return Err(CalibrationError::InvalidFlat {
                channel: cfa_channel_name(c),
                reason: format!(
                    "{bad_count} of {total_pixels} pixels fell below {:.0}% of channel mean",
                    MIN_VALID_FLAT_GAIN * 100.0
                ),
            });
        }
    }

    let total_bad: u64 = neutralized.iter().sum();
    if total_bad > 0 {
        warn!(
            neutralized_samples = total_bad,
            "neutralized invalid/dark pixels in linear-RGB master flat"
        );
    }
    Ok(())
}

/// Applies pedestal subtraction, flat-field division, and optional cosmetic hot/cold pixel
/// replacement in-place to a linear-RGB light frame. Preserves signed residuals.
pub(crate) fn calibrate_linear_frame(
    frame: &mut LinearFrame,
    pedestal: Option<&[[f32; 3]]>,
    flat_inv_gain: Option<&[[f32; 3]]>,
    cosmetic: Option<&LinearCosmeticMap>,
    cancel: &AtomicBool,
) -> Result<(), CalibrationError> {
    check_cancel(cancel)?;
    let w = frame.width as usize;
    let h = frame.height as usize;
    frame
        .rgb
        .par_chunks_exact_mut(w)
        .enumerate()
        .try_for_each(|(y, dst_row)| {
            if cancel.load(Ordering::Relaxed) {
                return Err(CalibrationError::Cancelled);
            }
            let row_start = y * w;
            let ped_row = pedestal.map(|p| &p[row_start..row_start + w]);
            let flat_row = flat_inv_gain.map(|f| &f[row_start..row_start + w]);
            for (x, px) in dst_row.iter_mut().enumerate() {
                for c in 0..3 {
                    let mut v = px[c];
                    if let Some(p) = ped_row {
                        v -= p[x][c];
                    }
                    if let Some(inv_g) = flat_row {
                        v *= inv_g[x][c];
                    }
                    px[c] = if v.is_finite() { v } else { 0.0 };
                }
            }
            Ok(())
        })?;
    if let Some(map) = cosmetic {
        map.apply(&mut frame.rgb, (w, h), cancel)?;
    }
    Ok(())
}
