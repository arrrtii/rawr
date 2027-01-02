//! RAW sensor-mosaic master accumulation, flat normalization, and pre-demosaic calibration.

use super::cosmetic::PlaneCosmeticMap;
use super::demosaic::demosaic_plane_to_rec2020;
use super::loader::{alloc_zeroed, cfa_active_channels, cfa_channel_name, check_cancel};
use super::{CalibrationError, FrameRole};
use crate::LinearFrame;
use rawr_color::Mat3;
use rawr_core::CfaPattern;
use rayon::prelude::*;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use tracing::warn;

/// Minimum normalized per-pixel flat gain accepted before treating a photosite as invalid/dead.
const MIN_VALID_FLAT_GAIN: f32 = 0.02;
/// Minimum fraction of sensor full-well span required for a channel's mean RAW flat signal.
const MIN_RAW_FLAT_MEAN_FRACTION: f32 = 1e-4;
/// Minimum channel mean required for a valid sensor-space Bayer or monochrome FITS flat.
const MIN_FITS_FLAT_MEAN: f64 = 1e-5;
/// Maximum allowed ADU drift in black level across directly subtracted frames.
const MAX_BLACK_LEVEL_DRIFT_ADU: f32 = 16.0;
/// Maximum allowed relative white-level difference across compatible RAW frames (25% allows
/// per-ISO camera white-level tables while rejecting bit-depth mismatches like 12- vs 14-bit).
const MAX_WHITE_LEVEL_REL_DIFF: f32 = 0.25;

#[derive(Debug, Clone)]
pub(crate) struct RawMetadata {
    pub(crate) cfa: CfaPattern,
    pub(crate) bit_depth: u8,
    pub(crate) black_level: [f32; 4],
    pub(crate) white_level: [f32; 4],
}

pub(crate) struct RawMosaicFrame {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) samples: Vec<u16>,
    pub(crate) cfa: CfaPattern,
    pub(crate) black_level: [f32; 4],
    pub(crate) white_level: [f32; 4],
    pub(crate) wb_coeffs: [f32; 4],
    pub(crate) cam_to_rec2020: Mat3,
}

/// Validates RAW mosaic buffer lengths, CFA integrity, and calibration scalar metadata.
pub(crate) fn validate_raw_frame(
    frame: &RawMosaicFrame,
    pixel_count: usize,
    role: FrameRole,
    path: &Path,
) -> Result<(), CalibrationError> {
    if frame.samples.len() != pixel_count {
        return Err(CalibrationError::InvalidPixelData {
            role,
            path: path.to_path_buf(),
            reason: format!(
                "expected {pixel_count} RAW mosaic samples, got {}",
                frame.samples.len()
            ),
        });
    }
    match &frame.cfa {
        CfaPattern::Bayer2x2(p) => {
            if p.iter().any(|&c| c > 2) {
                return Err(CalibrationError::InvalidPixelData {
                    role,
                    path: path.to_path_buf(),
                    reason: format!("Bayer CFA pattern contains invalid channel index: {p:?}"),
                });
            }
        }
        CfaPattern::XTrans6x6(p) => {
            if p.len() != 36 || p.iter().any(|&c| c > 2) {
                return Err(CalibrationError::InvalidPixelData {
                    role,
                    path: path.to_path_buf(),
                    reason: "X-Trans CFA pattern must contain 36 valid RGB entries".to_owned(),
                });
            }
        }
        CfaPattern::LinearRgb => {}
    }

    let active = cfa_active_channels(&frame.cfa);
    for c in 0..active {
        let bl = frame.black_level[c];
        let wl = frame.white_level[c];
        let wb = frame.wb_coeffs[c];
        if !bl.is_finite() || !wl.is_finite() || wl <= bl {
            return Err(CalibrationError::InvalidPixelData {
                role,
                path: path.to_path_buf(),
                reason: format!(
                    "invalid RAW black/white levels in channel {} (black={bl}, white={wl})",
                    cfa_channel_name(c)
                ),
            });
        }
        if !wb.is_finite() || wb < 0.0 {
            return Err(CalibrationError::InvalidPixelData {
                role,
                path: path.to_path_buf(),
                reason: format!("invalid white-balance multiplier in channel {c}: {wb}"),
            });
        }
    }
    if frame
        .cam_to_rec2020
        .0
        .iter()
        .flatten()
        .any(|v| !v.is_finite())
    {
        return Err(CalibrationError::InvalidPixelData {
            role,
            path: path.to_path_buf(),
            reason: "non-finite camera color matrix".to_owned(),
        });
    }
    Ok(())
}

/// Checks CFA, bit depth, white-level scale, and (when subtracting ADU directly) black-level
/// compatibility between two RAW sensor frames.
pub(crate) fn check_raw_compatibility(
    expected: &RawMetadata,
    actual: &RawMetadata,
    role: FrameRole,
    path: &Path,
    require_pedestal_match: bool,
) -> Result<(), CalibrationError> {
    if expected.cfa != actual.cfa {
        return Err(CalibrationError::CfaMismatch {
            role,
            path: path.to_path_buf(),
            expected: expected.cfa.label().to_owned(),
            actual: actual.cfa.label().to_owned(),
        });
    }
    if expected.bit_depth > 0 && actual.bit_depth > 0 && expected.bit_depth != actual.bit_depth {
        return Err(CalibrationError::MetadataMismatch {
            role,
            path: path.to_path_buf(),
            reason: format!(
                "sensor bit depth {}-bit differs from master {}-bit",
                actual.bit_depth, expected.bit_depth
            ),
        });
    }
    let active = cfa_active_channels(&expected.cfa);
    for c in 0..active {
        let exp_wl = expected.white_level[c];
        let act_wl = actual.white_level[c];
        let scale = exp_wl.abs().max(act_wl.abs()).max(1.0);
        if (exp_wl - act_wl).abs() > scale * MAX_WHITE_LEVEL_REL_DIFF + 1.0 {
            return Err(CalibrationError::MetadataMismatch {
                role,
                path: path.to_path_buf(),
                reason: format!(
                    "RAW white level ({act_wl:.0}) differs from master ({exp_wl:.0}) in channel {}",
                    cfa_channel_name(c)
                ),
            });
        }
        if require_pedestal_match {
            let exp_bl = expected.black_level[c];
            let act_bl = actual.black_level[c];
            let span = (exp_wl - exp_bl).max(1.0);
            let allowed = MAX_BLACK_LEVEL_DRIFT_ADU.min(span * 0.01).max(1.0);
            if (exp_bl - act_bl).abs() > allowed {
                return Err(CalibrationError::MetadataMismatch {
                    role,
                    path: path.to_path_buf(),
                    reason: format!(
                        "RAW black level ({act_bl:.1}) differs from master ({exp_bl:.1}) in channel {}",
                        cfa_channel_name(c)
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Streaming single-plane running-mean accumulator (`f64` update into `f32` storage).
pub(crate) struct RawAccumulator {
    width: usize,
    mean: Vec<f32>,
    count: u64,
}

impl RawAccumulator {
    pub(crate) fn new(width: u32, height: u32) -> Result<Self, CalibrationError> {
        let w = width as usize;
        let len = w
            .checked_mul(height as usize)
            .ok_or(CalibrationError::AllocationFailed { bytes: usize::MAX })?;
        let mean = alloc_zeroed(len, 0.0f32)?;
        Ok(Self {
            width: w,
            mean,
            count: 0,
        })
    }

    pub(crate) fn as_slice(&self) -> &[f32] {
        &self.mean
    }

    pub(crate) fn into_vec(self) -> Vec<f32> {
        self.mean
    }

    /// Accumulates raw sensor ADU samples directly into the streaming mean.
    pub(crate) fn push_raw_adu(
        &mut self,
        samples: &[u16],
        cancel: &AtomicBool,
    ) -> Result<(), CalibrationError> {
        self.count += 1;
        let inv_n = 1.0 / (self.count as f64);
        let w = self.width;
        self.mean
            .par_chunks_exact_mut(w)
            .zip(samples.par_chunks_exact(w))
            .try_for_each(|(dst_row, src_row)| {
                if cancel.load(Ordering::Relaxed) {
                    return Err(CalibrationError::Cancelled);
                }
                for (dst, &src) in dst_row.iter_mut().zip(src_row.iter()) {
                    let prev = f64::from(*dst);
                    *dst = (prev + (f64::from(src) - prev) * inv_n) as f32;
                }
                Ok(())
            })
    }

    /// Accumulates single-plane `f32` sensor samples (Bayer or monochrome FITS) into the running mean.
    pub(crate) fn push_plane_f32(
        &mut self,
        samples: &[f32],
        cancel: &AtomicBool,
    ) -> Result<(), CalibrationError> {
        self.count += 1;
        let inv_n = 1.0 / (self.count as f64);
        let w = self.width;
        self.mean
            .par_chunks_exact_mut(w)
            .zip(samples.par_chunks_exact(w))
            .try_for_each(|(dst_row, src_row)| {
                if cancel.load(Ordering::Relaxed) {
                    return Err(CalibrationError::Cancelled);
                }
                for (dst, &src) in dst_row.iter_mut().zip(src_row.iter()) {
                    let prev = f64::from(*dst);
                    *dst = (prev + (f64::from(src) - prev) * inv_n) as f32;
                }
                Ok(())
            })
    }

    /// Accumulates black-level-subtracted RAW samples (used for flats when no bias frames exist).
    pub(crate) fn push_black_subtracted(
        &mut self,
        frame: &RawMosaicFrame,
        cancel: &AtomicBool,
    ) -> Result<(), CalibrationError> {
        self.count += 1;
        let inv_n = 1.0 / (self.count as f64);
        let w = self.width;
        let cfa = &frame.cfa;
        let bl = frame.black_level;
        self.mean
            .par_chunks_exact_mut(w)
            .zip(frame.samples.par_chunks_exact(w))
            .enumerate()
            .try_for_each(|(y, (dst_row, src_row))| {
                if cancel.load(Ordering::Relaxed) {
                    return Err(CalibrationError::Cancelled);
                }
                for (x, (dst, &src)) in dst_row.iter_mut().zip(src_row.iter()).enumerate() {
                    let c = mosaic_channel(cfa, x, y);
                    let val = f64::from(src) - f64::from(bl[c]);
                    let prev = f64::from(*dst);
                    *dst = (prev + (val - prev) * inv_n) as f32;
                }
                Ok(())
            })
    }
}

struct PlaneFlatSpec<'a> {
    dims: (usize, usize),
    cfa: &'a CfaPattern,
    min_means: [f64; 3],
    channel_names: [&'static str; 3],
    unit_suffix: &'static str,
}

/// Pedestal-corrects (when `pedestal` is supplied), validates per CFA channel, and normalizes
/// a RAW master flat in-place into multiplicative inverse gains (`1.0 / normalized_flat`).
pub(crate) fn finalize_raw_flat(
    flat: &mut [f32],
    dims: (usize, usize),
    cfa: &CfaPattern,
    channel_spans: [f32; 4],
    pedestal: Option<&[f32]>,
    cancel: &AtomicBool,
) -> Result<(), CalibrationError> {
    let min_means = std::array::from_fn(|c| {
        f64::from((channel_spans[c] * MIN_RAW_FLAT_MEAN_FRACTION).max(1e-3))
    });
    finalize_plane_flat(
        flat,
        PlaneFlatSpec {
            dims,
            cfa,
            min_means,
            channel_names: ["Red", "Green", "Blue"],
            unit_suffix: " ADU",
        },
        pedestal,
        cancel,
    )
}

/// Pedestal-corrects, validates per CFA channel (or single mono plane), and normalizes
/// a Bayer or monochrome FITS master flat in-place into inverse gains.
pub(crate) fn finalize_fits_plane_flat(
    flat: &mut [f32],
    dims: (usize, usize),
    cfa: &CfaPattern,
    is_mono: bool,
    pedestal: Option<&[f32]>,
    cancel: &AtomicBool,
) -> Result<(), CalibrationError> {
    let channel_names = if is_mono {
        ["Mono", "Mono", "Mono"]
    } else {
        ["Red", "Green", "Blue"]
    };
    finalize_plane_flat(
        flat,
        PlaneFlatSpec {
            dims,
            cfa,
            min_means: [MIN_FITS_FLAT_MEAN; 3],
            channel_names,
            unit_suffix: "",
        },
        pedestal,
        cancel,
    )
}

fn finalize_plane_flat(
    flat: &mut [f32],
    spec: PlaneFlatSpec<'_>,
    pedestal: Option<&[f32]>,
    cancel: &AtomicBool,
) -> Result<(), CalibrationError> {
    check_cancel(cancel)?;
    let (w, h) = spec.dims;
    let cfa = spec.cfa;
    if let Some(ped_buf) = pedestal {
        flat.par_chunks_exact_mut(w)
            .zip(ped_buf.par_chunks_exact(w))
            .try_for_each(|(f_row, p_row)| {
                if cancel.load(Ordering::Relaxed) {
                    return Err(CalibrationError::Cancelled);
                }
                for (f, &p) in f_row.iter_mut().zip(p_row.iter()) {
                    *f -= p;
                }
                Ok(())
            })?;
    }

    let (sums, valid_counts, total_counts) = flat
        .par_chunks_exact(w)
        .enumerate()
        .map(|(y, row)| {
            if cancel.load(Ordering::Relaxed) {
                return Err(CalibrationError::Cancelled);
            }
            let mut s = [0.0f64; 3];
            let mut valid = [0u64; 3];
            let mut total = [0u64; 3];
            for (x, &v) in row.iter().enumerate() {
                let c = mosaic_channel(cfa, x, y);
                total[c] += 1;
                if v.is_finite() && v > 0.0 {
                    s[c] += f64::from(v);
                    valid[c] += 1;
                }
            }
            Ok((s, valid, total))
        })
        .try_reduce(
            || ([0.0; 3], [0; 3], [0; 3]),
            |(s1, v1, t1), (s2, v2, t2)| {
                Ok((
                    [s1[0] + s2[0], s1[1] + s2[1], s1[2] + s2[2]],
                    [v1[0] + v2[0], v1[1] + v2[1], v1[2] + v2[2]],
                    [t1[0] + t2[0], t1[1] + t2[1], t1[2] + t2[2]],
                ))
            },
        )?;

    let mut means = [1.0f64; 3];
    for c in 0..3 {
        if total_counts[c] == 0 {
            continue;
        }
        let invalid = total_counts[c] - valid_counts[c];
        if valid_counts[c] == 0 || invalid * 2 >= total_counts[c] {
            return Err(CalibrationError::InvalidFlat {
                channel: spec.channel_names[c],
                reason: format!(
                    "{invalid} of {} photosites are zero or negative after pedestal/black subtraction",
                    total_counts[c]
                ),
            });
        }
        let mean = sums[c] / (valid_counts[c] as f64);
        let min_mean = spec.min_means[c];
        if !mean.is_finite() || mean < min_mean {
            let suffix = spec.unit_suffix;
            return Err(CalibrationError::InvalidFlat {
                channel: spec.channel_names[c],
                reason: format!(
                    "channel mean signal ({mean:.6}{suffix}) is below minimum usable flat level ({min_mean:.6}{suffix})"
                ),
            });
        }
        means[c] = mean;
    }

    let neutralized = flat
        .par_chunks_exact_mut(w)
        .enumerate()
        .map(|(y, row)| {
            if cancel.load(Ordering::Relaxed) {
                return Err(CalibrationError::Cancelled);
            }
            let mut bad = [0u64; 3];
            for (x, val) in row.iter_mut().enumerate() {
                let c = mosaic_channel(cfa, x, y);
                let norm = f64::from(*val) / means[c];
                if norm.is_finite() && norm >= f64::from(MIN_VALID_FLAT_GAIN) {
                    *val = (1.0 / norm) as f32;
                } else {
                    *val = 1.0;
                    bad[c] += 1;
                }
            }
            Ok(bad)
        })
        .try_reduce(
            || [0u64; 3],
            |a, b| Ok([a[0] + b[0], a[1] + b[1], a[2] + b[2]]),
        )?;

    for c in 0..3 {
        if total_counts[c] > 0 && neutralized[c] * 2 >= total_counts[c] {
            return Err(CalibrationError::InvalidFlat {
                channel: spec.channel_names[c],
                reason: format!(
                    "{} of {} photosites fell below {:.0}% of channel mean",
                    neutralized[c],
                    total_counts[c],
                    MIN_VALID_FLAT_GAIN * 100.0
                ),
            });
        }
    }

    let total_bad: u64 = neutralized.iter().sum();
    if total_bad > 0 {
        warn!(
            width = w,
            height = h,
            neutralized_sites = total_bad,
            "neutralized invalid/dark photosites in sensor-plane master flat"
        );
    }
    Ok(())
}

/// Optional calibration masters and clamping mode applied to a RAW mosaic light frame.
pub(crate) struct RawCalibration<'a> {
    pub(crate) pedestal: Option<&'a [f32]>,
    pub(crate) flat_inv_gain: Option<&'a [f32]>,
    pub(crate) cosmetic: Option<&'a PlaneCosmeticMap>,
    pub(crate) clamp_non_negative: bool,
}

/// Applies sensor-mosaic pedestal subtraction, flat-field division, and optional cosmetic
/// hot/cold pixel correction **before** demosaicing into Linear Rec.2020.
pub(crate) fn calibrate_and_demosaic_raw(
    raw: &RawMosaicFrame,
    cal: RawCalibration<'_>,
    cancel: &AtomicBool,
) -> Result<LinearFrame, CalibrationError> {
    check_cancel(cancel)?;
    let w = raw.width as usize;
    let h = raw.height as usize;
    let pixel_count = w
        .checked_mul(h)
        .ok_or(CalibrationError::AllocationFailed { bytes: usize::MAX })?;

    let mut plane = alloc_zeroed(pixel_count, 0.0f32)?;
    let cfa = &raw.cfa;
    let bl = raw.black_level;
    let spans: [f32; 4] = std::array::from_fn(|c| (raw.white_level[c] - bl[c]).max(1.0));
    let wb = raw.wb_coeffs;

    plane
        .par_chunks_exact_mut(w)
        .enumerate()
        .try_for_each(|(y, dst_row)| {
            if cancel.load(Ordering::Relaxed) {
                return Err(CalibrationError::Cancelled);
            }
            let row_start = y * w;
            let src_row = &raw.samples[row_start..row_start + w];
            let ped_row = cal.pedestal.map(|p| &p[row_start..row_start + w]);
            let flat_row = cal.flat_inv_gain.map(|f| &f[row_start..row_start + w]);
            for x in 0..w {
                let c = mosaic_channel(cfa, x, y);
                let sample = f32::from(src_row[x]);
                let sub = match ped_row {
                    Some(p) => sample - p[x],
                    None => sample - bl[c],
                };
                let corrected = match flat_row {
                    Some(inv_g) => sub * inv_g[x],
                    None => sub,
                };
                // Uncalibrated RAW preserves legacy non-negative clamping; calibrated
                // frames retain signed noise residuals around the black point.
                let mut norm = corrected / spans[c];
                if cal.clamp_non_negative {
                    norm = norm.max(0.0);
                }
                let balanced = norm * wb[c];
                dst_row[x] = if balanced.is_finite() { balanced } else { 0.0 };
            }
            Ok(())
        })?;

    if let Some(map) = cal.cosmetic {
        map.apply(&mut plane, (w, h), cfa, cancel)?;
    }

    check_cancel(cancel)?;
    let rgb = demosaic_plane_to_rec2020(
        &plane,
        (w, h),
        cfa,
        raw.cam_to_rec2020,
        cal.clamp_non_negative,
        cancel,
    )?;

    Ok(LinearFrame {
        width: raw.width,
        height: raw.height,
        rgb,
    })
}

#[inline]
fn mosaic_channel(cfa: &CfaPattern, x: usize, y: usize) -> usize {
    match cfa {
        CfaPattern::LinearRgb => 0,
        _ => (cfa.color_at(x, y) as usize).min(2),
    }
}
