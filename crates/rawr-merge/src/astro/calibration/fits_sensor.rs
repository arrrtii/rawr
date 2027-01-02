//! Sensor-space calibration for single-plane Bayer FITS and monochrome FITS frames.
//!
//! Bayer FITS images are calibrated (dark/bias subtraction, per-CFA-channel flat division,
//! and optional hot/cold pixel correction) on the single-channel sensor plane **before**
//! demosaicing into Linear Rec.2020. Monochrome FITS images are calibrated in a single
//! plane and expanded to equal-channel `[v, v, v]` Rec.2020 pixels at the end.

use super::cosmetic::PlaneCosmeticMap;
use super::demosaic::demosaic_plane_to_rec2020;
use super::loader::{alloc_zeroed, check_cancel};
use super::{CalibrationError, FrameRole};
use crate::LinearFrame;
use rawr_color::{Mat3, SRGB_TO_REC2020};
use rawr_core::CfaPattern;
use rayon::prelude::*;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

const PLANE_CHUNK_PIXELS: usize = 8192;

pub(crate) struct FitsBayerFrame {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) samples: Vec<f32>,
    pub(crate) cfa: CfaPattern,
    pub(crate) rec2020: bool,
}

pub(crate) struct FitsMonoFrame {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) samples: Vec<f32>,
}

/// Validates single-plane FITS pixel buffer length and finiteness.
pub(crate) fn validate_plane_pixels(
    samples: &[f32],
    expected_pixels: usize,
    role: FrameRole,
    path: &Path,
) -> Result<(), CalibrationError> {
    if samples.len() != expected_pixels {
        return Err(CalibrationError::InvalidPixelData {
            role,
            path: path.to_path_buf(),
            reason: format!(
                "expected {expected_pixels} sensor-plane FITS samples, got {}",
                samples.len()
            ),
        });
    }
    let has_non_finite = samples
        .par_chunks(PLANE_CHUNK_PIXELS)
        .any(|chunk| chunk.iter().any(|v| !v.is_finite()));
    if has_non_finite {
        return Err(CalibrationError::InvalidPixelData {
            role,
            path: path.to_path_buf(),
            reason: "FITS sensor plane contains NaN or infinite pixel values".to_owned(),
        });
    }
    Ok(())
}

/// Validates a Bayer FITS CFA pattern before calibration.
pub(crate) fn validate_bayer_cfa(
    cfa: &CfaPattern,
    role: FrameRole,
    path: &Path,
) -> Result<(), CalibrationError> {
    match cfa {
        CfaPattern::Bayer2x2(p) if p.iter().all(|&c| c <= 2) => Ok(()),
        _ => Err(CalibrationError::InvalidPixelData {
            role,
            path: path.to_path_buf(),
            reason: format!("invalid Bayer FITS CFA pattern: {}", cfa.label()),
        }),
    }
}

/// Applies sensor-space pedestal subtraction, per-CFA-channel flat division, and
/// optional cosmetic hot/cold pixel correction in-place before demosaicing to Linear Rec.2020.
/// Preserves signed residuals without zero-clipping.
pub(crate) fn calibrate_and_demosaic_fits_bayer(
    mut frame: FitsBayerFrame,
    pedestal: Option<&[f32]>,
    flat_inv_gain: Option<&[f32]>,
    cosmetic: Option<&PlaneCosmeticMap>,
    cancel: &AtomicBool,
) -> Result<LinearFrame, CalibrationError> {
    check_cancel(cancel)?;
    let w = frame.width as usize;
    let h = frame.height as usize;

    apply_plane_calibration(&mut frame.samples, w, pedestal, flat_inv_gain, cancel)?;
    if let Some(map) = cosmetic {
        map.apply(&mut frame.samples, (w, h), &frame.cfa, cancel)?;
    }

    let matrix = if frame.rec2020 {
        Mat3::IDENTITY
    } else {
        SRGB_TO_REC2020
    };
    let rgb = demosaic_plane_to_rec2020(&frame.samples, (w, h), &frame.cfa, matrix, false, cancel)?;
    Ok(LinearFrame {
        width: frame.width,
        height: frame.height,
        rgb,
    })
}

/// Applies single-plane pedestal subtraction, flat division, and optional cosmetic
/// correction to a monochrome FITS frame, then expands to exact `[v, v, v]` Rec.2020 pixels.
pub(crate) fn calibrate_fits_mono(
    mut frame: FitsMonoFrame,
    pedestal: Option<&[f32]>,
    flat_inv_gain: Option<&[f32]>,
    cosmetic: Option<&PlaneCosmeticMap>,
    cancel: &AtomicBool,
) -> Result<LinearFrame, CalibrationError> {
    check_cancel(cancel)?;
    let w = frame.width as usize;
    let h = frame.height as usize;

    apply_plane_calibration(&mut frame.samples, w, pedestal, flat_inv_gain, cancel)?;
    if let Some(map) = cosmetic {
        map.apply(&mut frame.samples, (w, h), &CfaPattern::LinearRgb, cancel)?;
    }

    let mut rgb = alloc_zeroed(frame.samples.len(), [0.0f32; 3])?;
    rgb.par_chunks_mut(PLANE_CHUNK_PIXELS)
        .zip(frame.samples.par_chunks(PLANE_CHUNK_PIXELS))
        .try_for_each(|(dst_chunk, src_chunk)| {
            if cancel.load(Ordering::Relaxed) {
                return Err(CalibrationError::Cancelled);
            }
            for (dst, &v) in dst_chunk.iter_mut().zip(src_chunk.iter()) {
                *dst = [v; 3];
            }
            Ok(())
        })?;
    check_cancel(cancel)?;

    Ok(LinearFrame {
        width: frame.width,
        height: frame.height,
        rgb,
    })
}

fn apply_plane_calibration(
    samples: &mut [f32],
    w: usize,
    pedestal: Option<&[f32]>,
    flat_inv_gain: Option<&[f32]>,
    cancel: &AtomicBool,
) -> Result<(), CalibrationError> {
    if pedestal.is_none() && flat_inv_gain.is_none() {
        return Ok(());
    }
    samples
        .par_chunks_exact_mut(w)
        .enumerate()
        .try_for_each(|(y, row)| {
            if cancel.load(Ordering::Relaxed) {
                return Err(CalibrationError::Cancelled);
            }
            let row_start = y * w;
            let ped_row = pedestal.map(|p| &p[row_start..row_start + w]);
            let flat_row = flat_inv_gain.map(|f| &f[row_start..row_start + w]);
            for (x, sample) in row.iter_mut().enumerate() {
                let mut v = *sample;
                if let Some(p) = ped_row {
                    v -= p[x];
                }
                if let Some(inv_g) = flat_row {
                    v *= inv_g[x];
                }
                *sample = if v.is_finite() { v } else { 0.0 };
            }
            Ok(())
        })
}
