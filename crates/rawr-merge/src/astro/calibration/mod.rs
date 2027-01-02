//! Astrophotography calibration master construction and calibrated frame loading.
//!
//! Builds memory-bounded streaming **Master Bias**, **Master Flat Dark**, **Master Dark**,
//! and **Master Flat** frames—plus optional hot/cold pixel cosmetic maps derived from
//! master darks—and applies them to light frames in native unrotated sensor coordinates.
//!
//! Key physical invariants:
//! - Camera RAW mosaics (`DecodedPixels::RawMosaic`) and single-plane Bayer FITS frames are
//!   calibrated (and cosmetically repaired) in sensor space **before** CFA demosaicing,
//!   preventing hot-pixel interpolation halos and vignetting color shifts.
//! - Monochrome FITS frames remain single-plane throughout calibration and expand to exact
//!   equal-channel `[v, v, v]` Rec.2020 pixels at output.
//! - Master darks already include electronic bias (and flat darks include flat-exposure bias
//!   and dark current), so bias is never double-subtracted from lights or flats.
//! - Calibrated outputs retain signed noise residuals around zero without zero-clipping;
//!   uncalibrated RAW loading (`Masters::is_empty()`) preserves legacy non-negative clamping.
//! - Images are bounded to [`MAX_PIXELS`] (64 MP) before pixel allocation.

mod builder;
mod cosmetic;
mod demosaic;
mod fits_sensor;
mod linear;
mod loader;
mod mosaic;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_extended;

use crate::{LinearFrame, MergeError};
use builder::MasterBuilder;
use cosmetic::{LinearCosmeticMap, PlaneCosmeticMap};
use fits_sensor::{calibrate_and_demosaic_fits_bayer, calibrate_fits_mono};
use linear::calibrate_linear_frame;
use loader::{FrameSignature, LoadedFrame, check_cancel, load_frame_from_path};
use mosaic::{RawCalibration, calibrate_and_demosaic_raw};
use rawr_core::Orientation;
use rawr_decode::{DecodeChain, DecodeError};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use thiserror::Error;
use tracing::{debug, info};

/// Maximum pixel count permitted for astrophotography calibration and loading (64 MP).
pub const MAX_PIXELS: usize = 64_000_000;

/// Role of an input frame in calibration master building or calibrated light loading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameRole {
    Bias,
    Dark,
    FlatDark,
    Flat,
    Light,
}

impl fmt::Display for FrameRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bias => f.write_str("bias"),
            Self::Dark => f.write_str("dark"),
            Self::FlatDark => f.write_str("flat dark"),
            Self::Flat => f.write_str("flat"),
            Self::Light => f.write_str("light"),
        }
    }
}

/// Calibration file groups and options passed to [`Masters::build_groups`].
#[derive(Debug, Clone, Copy, Default)]
pub struct Groups<'a> {
    pub darks: &'a [PathBuf],
    pub flats: &'a [PathBuf],
    pub bias: &'a [PathBuf],
    pub flat_darks: &'a [PathBuf],
    pub cosmetic: bool,
}

/// Typed, actionable errors produced while building calibration masters or loading frames.
#[derive(Debug, Error)]
pub enum CalibrationError {
    #[error("astrophotography calibration cancelled")]
    Cancelled,

    #[error("invalid calibration group: {reason}")]
    InvalidGroup { reason: String },

    #[error("failed to decode {role} frame {path}: {source}")]
    Decode {
        role: FrameRole,
        path: PathBuf,
        #[source]
        source: DecodeError,
    },

    #[error("failed to convert {role} frame {path} to linear RGB: {source}")]
    Convert {
        role: FrameRole,
        path: PathBuf,
        #[source]
        source: MergeError,
    },

    #[error(
        "{role} frame {path} has invalid dimensions ({width}x{height}); expected non-zero dimensions"
    )]
    InvalidDimensions {
        role: FrameRole,
        path: PathBuf,
        width: u32,
        height: u32,
    },

    #[error(
        "{role} frame {path} ({width}x{height}, {pixels} pixels) exceeds the {max_pixels}-pixel astrophotography limit; crop or downscale the frames before stacking"
    )]
    ImageTooLarge {
        role: FrameRole,
        path: PathBuf,
        width: u32,
        height: u32,
        pixels: u64,
        max_pixels: usize,
    },

    #[error(
        "{role} frame {path} dimensions ({got_w}x{got_h}) do not match calibration masters ({expected_w}x{expected_h}); use frames captured at the same resolution"
    )]
    DimensionMismatch {
        role: FrameRole,
        path: PathBuf,
        expected_w: u32,
        expected_h: u32,
        got_w: u32,
        got_h: u32,
    },

    #[error(
        "{role} frame {path} format ({actual}) does not match calibration masters ({expected}); do not mix RAW sensor mosaics, Bayer/monochrome FITS, and demosaiced RGB frames"
    )]
    FormatMismatch {
        role: FrameRole,
        path: PathBuf,
        expected: &'static str,
        actual: &'static str,
    },

    #[error(
        "{role} frame {path} CFA pattern ({actual}) does not match calibration masters ({expected}); use frames from the same camera sensor and Bayer layout"
    )]
    CfaMismatch {
        role: FrameRole,
        path: PathBuf,
        expected: String,
        actual: String,
    },

    #[error(
        "{role} frame {path} metadata does not match calibration masters ({reason}); capture calibration and light frames with matching camera settings"
    )]
    MetadataMismatch {
        role: FrameRole,
        path: PathBuf,
        reason: String,
    },

    #[error("{role} frame {path} contains invalid pixel data ({reason})")]
    InvalidPixelData {
        role: FrameRole,
        path: PathBuf,
        reason: String,
    },

    #[error(
        "master flat is invalid in channel {channel} ({reason}); check flat exposure and bias/flat-dark frames"
    )]
    InvalidFlat {
        channel: &'static str,
        reason: String,
    },

    #[error("insufficient memory to allocate calibration buffer ({bytes} bytes)")]
    AllocationFailed { bytes: usize },
}

/// Precomputed astrophotography calibration masters (dark, flat, bias, flat dark, and optional
/// dark-derived cosmetic hot/cold pixel map).
///
/// [`Masters::default()`] is empty and loads any supported RAW, standard photo, or FITS
/// frame without calibration. When populated via [`Masters::build`] or
/// [`Masters::build_groups`], memory stays bounded to at most two full-frame buffers
/// (plus a compact sparse defect index list when cosmetic correction is enabled) regardless
/// of how many calibration frames were averaged.
#[derive(Default)]
pub struct Masters {
    inner: Option<MastersState>,
    dark_count: usize,
    flat_count: usize,
    bias_count: usize,
    flat_dark_count: usize,
}

impl fmt::Debug for Masters {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("Masters");
        s.field("dark_count", &self.dark_count)
            .field("flat_count", &self.flat_count)
            .field("bias_count", &self.bias_count)
            .field("flat_dark_count", &self.flat_dark_count);
        if let Some(state) = &self.inner {
            s.field("width", &state.signature.width)
                .field("height", &state.signature.height)
                .field("domain", &state.domain_label())
                .field("cosmetic_pixels", &state.cosmetic_pixel_count());
        } else {
            s.field("empty", &true);
        }
        s.finish()
    }
}

pub(crate) struct MastersState {
    pub(crate) signature: FrameSignature,
    pub(crate) payload: MasterPayload,
}

impl MastersState {
    fn domain_label(&self) -> &'static str {
        self.signature.domain_name()
    }

    fn cosmetic_pixel_count(&self) -> usize {
        match &self.payload {
            MasterPayload::RawMosaic { cosmetic, .. }
            | MasterPayload::FitsBayer { cosmetic, .. }
            | MasterPayload::FitsMono { cosmetic, .. } => {
                cosmetic.as_ref().map_or(0, PlaneCosmeticMap::len)
            }
            MasterPayload::LinearRgb { cosmetic, .. } => {
                cosmetic.as_ref().map_or(0, LinearCosmeticMap::len)
            }
        }
    }

    fn has_pedestal(&self) -> bool {
        match &self.payload {
            MasterPayload::RawMosaic { pedestal, .. }
            | MasterPayload::FitsBayer { pedestal, .. }
            | MasterPayload::FitsMono { pedestal, .. } => pedestal.is_some(),
            MasterPayload::LinearRgb { pedestal, .. } => pedestal.is_some(),
        }
    }
}

pub(crate) enum MasterPayload {
    RawMosaic {
        /// Subtractive ADU pedestal (master dark when present, else master bias).
        pedestal: Option<Vec<f32>>,
        /// Per-pixel inverse flat gain (`1.0 / normalized_flat`, neutral `1.0` for dead sites).
        flat_inv_gain: Option<Vec<f32>>,
        /// Optional dark-derived hot/cold photosite map applied before demosaicing.
        cosmetic: Option<PlaneCosmeticMap>,
    },
    FitsBayer {
        /// Subtractive sensor-space FITS pedestal (master dark when present, else master bias).
        pedestal: Option<Vec<f32>>,
        /// Per-pixel per-CFA-channel inverse flat gain.
        flat_inv_gain: Option<Vec<f32>>,
        /// Optional dark-derived hot/cold photosite map applied before demosaicing.
        cosmetic: Option<PlaneCosmeticMap>,
    },
    FitsMono {
        /// Subtractive monochrome FITS pedestal (master dark when present, else master bias).
        pedestal: Option<Vec<f32>>,
        /// Per-pixel monochrome inverse flat gain.
        flat_inv_gain: Option<Vec<f32>>,
        /// Optional dark-derived hot/cold pixel map.
        cosmetic: Option<PlaneCosmeticMap>,
    },
    LinearRgb {
        /// Subtractive linear RGB pedestal (master dark when present, else master bias).
        pedestal: Option<Vec<[f32; 3]>>,
        /// Per-pixel per-channel inverse flat gain.
        flat_inv_gain: Option<Vec<[f32; 3]>>,
        /// Optional dark-derived per-channel hot/cold pixel map.
        cosmetic: Option<LinearCosmeticMap>,
    },
}

impl Masters {
    /// Returns `true` when no dark, flat, bias, or flat-dark masters are configured.
    pub fn is_empty(&self) -> bool {
        self.inner.is_none()
    }

    /// Returns `true` if a master dark was built.
    pub fn has_dark(&self) -> bool {
        self.dark_count > 0
    }

    /// Returns `true` if a master flat was built.
    pub fn has_flat(&self) -> bool {
        self.flat_count > 0
    }

    /// Returns `true` if master bias frames were supplied.
    pub fn has_bias(&self) -> bool {
        self.bias_count > 0
    }

    /// Returns `true` if flat-dark frames were used to calibrate the master flat.
    pub fn has_flat_dark(&self) -> bool {
        self.flat_dark_count > 0
    }

    /// Number of dark-detected hot/cold pixels registered for cosmetic correction.
    pub fn cosmetic_pixel_count(&self) -> usize {
        self.inner
            .as_ref()
            .map_or(0, MastersState::cosmetic_pixel_count)
    }

    /// Expected native `(width, height)` for calibrated light frames, if any masters exist.
    pub fn dimensions(&self) -> Option<(u32, u32)> {
        self.inner
            .as_ref()
            .map(|s| (s.signature.width, s.signature.height))
    }

    /// Builds streaming master dark, flat, and bias calibration frames from disk paths.
    ///
    /// Frames are decoded and accumulated one at a time so memory scales with image area
    /// rather than frame count. Calls `progress(path)` as each calibration file is processed.
    pub fn build(
        darks: &[PathBuf],
        flats: &[PathBuf],
        bias: &[PathBuf],
        cancel: &AtomicBool,
        progress: impl FnMut(&Path),
    ) -> Result<Self, CalibrationError> {
        Self::build_groups(
            Groups {
                darks,
                flats,
                bias,
                flat_darks: &[],
                cosmetic: false,
            },
            cancel,
            progress,
        )
    }

    /// Builds streaming calibration masters from a [`Groups`] configuration, including
    /// optional flat darks (which take precedence over bias for flat calibration without
    /// double-subtracting bias) and optional hot/cold pixel cosmetic maps built from darks.
    pub fn build_groups(
        groups: Groups<'_>,
        cancel: &AtomicBool,
        progress: impl FnMut(&Path),
    ) -> Result<Self, CalibrationError> {
        let chain = DecodeChain::new();
        Self::build_groups_with(groups, cancel, progress, |path, role, stop| {
            load_frame_from_path(&chain, path, role, stop)
        })
    }

    /// Loads a light frame in native unrotated coordinates and applies any configured
    /// calibration masters, returning the calibrated [`LinearFrame`] and the frame's
    /// EXIF [`Orientation`].
    pub fn load(
        &self,
        path: &Path,
        cancel: &AtomicBool,
    ) -> Result<(LinearFrame, Orientation), CalibrationError> {
        let chain = DecodeChain::new();
        self.load_with(path, cancel, |p, role, stop| {
            load_frame_from_path(&chain, p, role, stop)
        })
    }

    #[cfg(test)]
    pub(crate) fn build_with<F>(
        darks: &[PathBuf],
        flats: &[PathBuf],
        bias: &[PathBuf],
        cancel: &AtomicBool,
        progress: impl FnMut(&Path),
        loader: F,
    ) -> Result<Self, CalibrationError>
    where
        F: FnMut(&Path, FrameRole, &AtomicBool) -> Result<LoadedFrame, CalibrationError>,
    {
        Self::build_groups_with(
            Groups {
                darks,
                flats,
                bias,
                flat_darks: &[],
                cosmetic: false,
            },
            cancel,
            progress,
            loader,
        )
    }

    pub(crate) fn build_groups_with<F>(
        groups: Groups<'_>,
        cancel: &AtomicBool,
        mut progress: impl FnMut(&Path),
        mut loader: F,
    ) -> Result<Self, CalibrationError>
    where
        F: FnMut(&Path, FrameRole, &AtomicBool) -> Result<LoadedFrame, CalibrationError>,
    {
        check_cancel(cancel)?;
        if !groups.flat_darks.is_empty() && groups.flats.is_empty() {
            return Err(CalibrationError::InvalidGroup {
                reason: "flat dark frames require at least one flat frame".to_owned(),
            });
        }
        if groups.darks.is_empty()
            && groups.flats.is_empty()
            && groups.bias.is_empty()
            && groups.flat_darks.is_empty()
        {
            return Ok(Self::default());
        }

        let mut builder = MasterBuilder::new();
        let use_flat_darks = !groups.flat_darks.is_empty();

        if use_flat_darks {
            // Stream flat darks + flats first and drop the flat-dark accumulator right after
            // finalizing the flat gain map so peak residency stays <= 2 full-frame buffers.
            for path in groups.flat_darks {
                check_cancel(cancel)?;
                progress(path);
                let frame = loader(path, FrameRole::FlatDark, cancel)?;
                builder.push_flat_dark(frame, path, cancel)?;
            }
            for path in groups.flats {
                check_cancel(cancel)?;
                progress(path);
                let frame = loader(path, FrameRole::Flat, cancel)?;
                builder.push_flat(frame, path, cancel)?;
            }
            builder.finalize_flat(cancel)?;

            let keep_bias_pixels = groups.darks.is_empty();
            for path in groups.bias {
                check_cancel(cancel)?;
                progress(path);
                let frame = loader(path, FrameRole::Bias, cancel)?;
                builder.push_bias(frame, path, keep_bias_pixels, false, cancel)?;
            }
        } else {
            let keep_bias_pixels = !groups.flats.is_empty() || groups.darks.is_empty();
            let bias_for_flats = !groups.flats.is_empty();
            for path in groups.bias {
                check_cancel(cancel)?;
                progress(path);
                let frame = loader(path, FrameRole::Bias, cancel)?;
                builder.push_bias(frame, path, keep_bias_pixels, bias_for_flats, cancel)?;
            }
            for path in groups.flats {
                check_cancel(cancel)?;
                progress(path);
                let frame = loader(path, FrameRole::Flat, cancel)?;
                builder.push_flat(frame, path, cancel)?;
            }
            builder.finalize_flat(cancel)?;
            if !groups.darks.is_empty() {
                builder.drop_bias_pixels();
            }
        }

        if !groups.darks.is_empty() {
            for path in groups.darks {
                check_cancel(cancel)?;
                progress(path);
                let frame = loader(path, FrameRole::Dark, cancel)?;
                builder.push_dark(frame, path, cancel)?;
            }
        }

        let state = builder.finish(groups.cosmetic, cancel)?;
        info!(
            width = state.signature.width,
            height = state.signature.height,
            domain = state.domain_label(),
            darks = groups.darks.len(),
            flats = groups.flats.len(),
            bias = groups.bias.len(),
            flat_darks = groups.flat_darks.len(),
            cosmetic_pixels = state.cosmetic_pixel_count(),
            "built astrophotography calibration masters"
        );
        Ok(Self {
            inner: Some(state),
            dark_count: groups.darks.len(),
            flat_count: groups.flats.len(),
            bias_count: groups.bias.len(),
            flat_dark_count: groups.flat_darks.len(),
        })
    }

    pub(crate) fn load_with<F>(
        &self,
        path: &Path,
        cancel: &AtomicBool,
        mut loader: F,
    ) -> Result<(LinearFrame, Orientation), CalibrationError>
    where
        F: FnMut(&Path, FrameRole, &AtomicBool) -> Result<LoadedFrame, CalibrationError>,
    {
        check_cancel(cancel)?;
        let loaded = loader(path, FrameRole::Light, cancel)?;
        check_cancel(cancel)?;

        let Some(state) = &self.inner else {
            return finish_uncalibrated(loaded, path, cancel);
        };

        state.signature.check_compatible(
            loaded.signature(),
            FrameRole::Light,
            path,
            state.has_pedestal(),
        )?;

        match (loaded, &state.payload) {
            (
                LoadedFrame::RawMosaic {
                    frame, orientation, ..
                },
                MasterPayload::RawMosaic {
                    pedestal,
                    flat_inv_gain,
                    cosmetic,
                },
            ) => {
                let linear = calibrate_and_demosaic_raw(
                    &frame,
                    RawCalibration {
                        pedestal: pedestal.as_deref(),
                        flat_inv_gain: flat_inv_gain.as_deref(),
                        cosmetic: cosmetic.as_ref(),
                        clamp_non_negative: false,
                    },
                    cancel,
                )?;
                Ok((linear, orientation))
            }
            (
                LoadedFrame::FitsBayer {
                    frame, orientation, ..
                },
                MasterPayload::FitsBayer {
                    pedestal,
                    flat_inv_gain,
                    cosmetic,
                },
            ) => {
                let linear = calibrate_and_demosaic_fits_bayer(
                    frame,
                    pedestal.as_deref(),
                    flat_inv_gain.as_deref(),
                    cosmetic.as_ref(),
                    cancel,
                )?;
                Ok((linear, orientation))
            }
            (
                LoadedFrame::FitsMono {
                    frame, orientation, ..
                },
                MasterPayload::FitsMono {
                    pedestal,
                    flat_inv_gain,
                    cosmetic,
                },
            ) => {
                let linear = calibrate_fits_mono(
                    frame,
                    pedestal.as_deref(),
                    flat_inv_gain.as_deref(),
                    cosmetic.as_ref(),
                    cancel,
                )?;
                Ok((linear, orientation))
            }
            (
                LoadedFrame::LinearRgb {
                    mut frame,
                    orientation,
                    ..
                },
                MasterPayload::LinearRgb {
                    pedestal,
                    flat_inv_gain,
                    cosmetic,
                },
            ) => {
                calibrate_linear_frame(
                    &mut frame,
                    pedestal.as_deref(),
                    flat_inv_gain.as_deref(),
                    cosmetic.as_ref(),
                    cancel,
                )?;
                Ok((frame, orientation))
            }
            _ => Err(CalibrationError::FormatMismatch {
                role: FrameRole::Light,
                path: path.to_path_buf(),
                expected: state.signature.domain_name(),
                actual: "incompatible frame",
            }),
        }
    }
}

fn finish_uncalibrated(
    loaded: LoadedFrame,
    path: &Path,
    cancel: &AtomicBool,
) -> Result<(LinearFrame, Orientation), CalibrationError> {
    match loaded {
        LoadedFrame::LinearRgb {
            frame, orientation, ..
        } => Ok((frame, orientation)),
        LoadedFrame::RawMosaic {
            frame, orientation, ..
        } => {
            debug!(path = %path.display(), "demosaicing uncalibrated RAW frame");
            let linear = calibrate_and_demosaic_raw(
                &frame,
                RawCalibration {
                    pedestal: None,
                    flat_inv_gain: None,
                    cosmetic: None,
                    clamp_non_negative: true,
                },
                cancel,
            )?;
            Ok((linear, orientation))
        }
        LoadedFrame::FitsBayer {
            frame, orientation, ..
        } => {
            debug!(path = %path.display(), "demosaicing uncalibrated Bayer FITS frame");
            let linear = calibrate_and_demosaic_fits_bayer(frame, None, None, None, cancel)?;
            Ok((linear, orientation))
        }
        LoadedFrame::FitsMono {
            frame, orientation, ..
        } => {
            let linear = calibrate_fits_mono(frame, None, None, None, cancel)?;
            Ok((linear, orientation))
        }
    }
}
