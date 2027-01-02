//! Frame decoding, pre-decode size probing (64 MP cap), signature extraction, and allocation guards.

use super::fits_sensor::{
    FitsBayerFrame, FitsMonoFrame, validate_bayer_cfa, validate_plane_pixels,
};
use super::linear::validate_linear_pixels;
use super::mosaic::{RawMetadata, RawMosaicFrame, check_raw_compatibility, validate_raw_frame};
use super::{CalibrationError, FrameRole, MAX_PIXELS};
use crate::LinearFrame;
use rawr_core::{CfaPattern, Orientation, PhotoMetadata};
use rawr_decode::{DecodeChain, DecodedImage, DecodedPixels};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

pub(super) fn cfa_active_channels(cfa: &CfaPattern) -> usize {
    match cfa {
        CfaPattern::LinearRgb => 1,
        CfaPattern::Bayer2x2(_) | CfaPattern::XTrans6x6(_) => 3,
    }
}

pub(super) fn cfa_channel_name(channel: usize) -> &'static str {
    ["Red", "Green", "Blue"][channel]
}

#[derive(Debug, Clone)]
pub(crate) enum FrameDomain {
    RawMosaic(RawMetadata),
    FitsBayer(CfaPattern),
    FitsMono,
    LinearRgb,
}

impl FrameDomain {
    pub(crate) fn label(&self) -> &'static str {
        match self {
            Self::RawMosaic(_) => "RAW mosaic",
            Self::FitsBayer(_) => "Bayer FITS",
            Self::FitsMono => "Monochrome FITS",
            Self::LinearRgb => "Linear RGB",
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct FrameSignature {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) camera_make: String,
    pub(crate) camera_model: String,
    pub(crate) domain: FrameDomain,
}

impl FrameSignature {
    pub(crate) fn domain_name(&self) -> &'static str {
        self.domain.label()
    }

    pub(crate) fn raw(&self) -> Option<&RawMetadata> {
        match &self.domain {
            FrameDomain::RawMosaic(meta) => Some(meta),
            _ => None,
        }
    }

    pub(crate) fn check_compatible(
        &self,
        other: &Self,
        role: FrameRole,
        path: &Path,
        require_pedestal_match: bool,
    ) -> Result<(), CalibrationError> {
        if self.width != other.width || self.height != other.height {
            return Err(CalibrationError::DimensionMismatch {
                role,
                path: path.to_path_buf(),
                expected_w: self.width,
                expected_h: self.height,
                got_w: other.width,
                got_h: other.height,
            });
        }
        if std::mem::discriminant(&self.domain) != std::mem::discriminant(&other.domain) {
            return Err(CalibrationError::FormatMismatch {
                role,
                path: path.to_path_buf(),
                expected: self.domain_name(),
                actual: other.domain_name(),
            });
        }
        check_camera_identity(self, other, role, path)?;
        match (&self.domain, &other.domain) {
            (FrameDomain::RawMosaic(expected_raw), FrameDomain::RawMosaic(actual_raw)) => {
                check_raw_compatibility(
                    expected_raw,
                    actual_raw,
                    role,
                    path,
                    require_pedestal_match,
                )?;
            }
            (FrameDomain::FitsBayer(expected_cfa), FrameDomain::FitsBayer(actual_cfa))
                if expected_cfa != actual_cfa =>
            {
                return Err(CalibrationError::CfaMismatch {
                    role,
                    path: path.to_path_buf(),
                    expected: expected_cfa.label().to_owned(),
                    actual: actual_cfa.label().to_owned(),
                });
            }
            _ => {}
        }
        Ok(())
    }
}

pub(crate) enum LoadedFrame {
    RawMosaic {
        frame: RawMosaicFrame,
        signature: FrameSignature,
        orientation: Orientation,
    },
    FitsBayer {
        frame: FitsBayerFrame,
        signature: FrameSignature,
        orientation: Orientation,
    },
    FitsMono {
        frame: FitsMonoFrame,
        signature: FrameSignature,
        orientation: Orientation,
    },
    LinearRgb {
        frame: LinearFrame,
        signature: FrameSignature,
        orientation: Orientation,
    },
}

impl LoadedFrame {
    pub(crate) fn signature(&self) -> &FrameSignature {
        match self {
            Self::RawMosaic { signature, .. }
            | Self::FitsBayer { signature, .. }
            | Self::FitsMono { signature, .. }
            | Self::LinearRgb { signature, .. } => signature,
        }
    }
}

pub(crate) fn check_cancel(cancel: &AtomicBool) -> Result<(), CalibrationError> {
    if cancel.load(Ordering::Acquire) {
        Err(CalibrationError::Cancelled)
    } else {
        Ok(())
    }
}

pub(crate) fn validate_dimensions(
    role: FrameRole,
    path: &Path,
    width: u32,
    height: u32,
) -> Result<usize, CalibrationError> {
    if width == 0 || height == 0 {
        return Err(CalibrationError::InvalidDimensions {
            role,
            path: path.to_path_buf(),
            width,
            height,
        });
    }
    let pixels = u64::from(width) * u64::from(height);
    if pixels > MAX_PIXELS as u64 {
        return Err(CalibrationError::ImageTooLarge {
            role,
            path: path.to_path_buf(),
            width,
            height,
            pixels,
            max_pixels: MAX_PIXELS,
        });
    }
    usize::try_from(pixels).map_err(|_| CalibrationError::ImageTooLarge {
        role,
        path: path.to_path_buf(),
        width,
        height,
        pixels,
        max_pixels: MAX_PIXELS,
    })
}

pub(crate) fn alloc_zeroed<T: Clone>(len: usize, zero: T) -> Result<Vec<T>, CalibrationError> {
    let bytes = len
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(CalibrationError::AllocationFailed { bytes: usize::MAX })?;
    let mut vec = Vec::new();
    vec.try_reserve_exact(len)
        .map_err(|_| CalibrationError::AllocationFailed { bytes })?;
    vec.resize(len, zero);
    Ok(vec)
}

pub(crate) fn load_frame_from_path(
    chain: &DecodeChain,
    path: &Path,
    role: FrameRole,
    cancel: &AtomicBool,
) -> Result<LoadedFrame, CalibrationError> {
    check_cancel(cancel)?;

    if rawr_decode::is_fits_file(path) {
        let decode_error = |source| {
            if cancel.load(Ordering::Acquire) {
                CalibrationError::Cancelled
            } else {
                CalibrationError::Decode {
                    role,
                    path: path.to_path_buf(),
                    source,
                }
            }
        };
        let reader = rawr_decode::FitsReader::open(path, cancel).map_err(decode_error)?;
        let (width, height) = reader.dimensions();
        let pixel_count = validate_dimensions(role, path, width, height)?;
        let camera_model = reader
            .camera_model()
            .unwrap_or_default()
            .trim()
            .to_lowercase();
        if let Some(cfa) = reader.bayer_pattern() {
            validate_bayer_cfa(&cfa, role, path)?;
            let rec2020 = reader.is_rec2020();
            let (_, _, samples) = reader.decode_plane(cancel).map_err(decode_error)?;
            validate_plane_pixels(&samples, pixel_count, role, path)?;
            let signature = FrameSignature {
                width,
                height,
                camera_make: String::new(),
                camera_model,
                domain: FrameDomain::FitsBayer(cfa.clone()),
            };
            return Ok(LoadedFrame::FitsBayer {
                frame: FitsBayerFrame {
                    width,
                    height,
                    samples,
                    cfa,
                    rec2020,
                },
                signature,
                orientation: Orientation::Normal,
            });
        }
        if reader.observation().is_mono() {
            let (_, _, samples) = reader.decode_plane(cancel).map_err(decode_error)?;
            validate_plane_pixels(&samples, pixel_count, role, path)?;
            let signature = FrameSignature {
                width,
                height,
                camera_make: String::new(),
                camera_model,
                domain: FrameDomain::FitsMono,
            };
            return Ok(LoadedFrame::FitsMono {
                frame: FitsMonoFrame {
                    width,
                    height,
                    samples,
                },
                signature,
                orientation: Orientation::Normal,
            });
        }
        let (_, _, rgb) = reader.decode(cancel).map_err(decode_error)?;
        validate_linear_pixels(&rgb, pixel_count, role, path)?;
        let signature = FrameSignature {
            width,
            height,
            camera_make: String::new(),
            camera_model,
            domain: FrameDomain::LinearRgb,
        };
        return Ok(LoadedFrame::LinearRgb {
            frame: LinearFrame { width, height, rgb },
            signature,
            orientation: Orientation::Normal,
        });
    }

    if rawr_decode::is_tiff_file(path) {
        let decode_error = |source| {
            if cancel.load(Ordering::Acquire) {
                CalibrationError::Cancelled
            } else {
                CalibrationError::Decode {
                    role,
                    path: path.to_path_buf(),
                    source,
                }
            }
        };
        if let Some(reader) = rawr_decode::DssLinearTiffReader::open_if_embedded(path, cancel)
            .map_err(decode_error)?
        {
            let (width, height) = reader.dimensions();
            let pixel_count = validate_dimensions(role, path, width, height)?;
            let orientation = reader.orientation();
            let (camera_make, camera_model) =
                normalized_identity_parts(reader.camera_make(), reader.camera_model());
            let (_, _, rgb) = reader
                .decode_with_max_pixels(MAX_PIXELS, cancel)
                .map_err(decode_error)?;
            validate_linear_pixels(&rgb, pixel_count, role, path)?;
            let signature = FrameSignature {
                width,
                height,
                camera_make,
                camera_model,
                domain: FrameDomain::LinearRgb,
            };
            return Ok(LoadedFrame::LinearRgb {
                frame: LinearFrame { width, height, rgb },
                signature,
                orientation,
            });
        }
    }

    probe_png_dimensions(path, role)?;
    check_cancel(cancel)?;

    let decoded = match chain.decode_path(path) {
        Ok(img) => img,
        Err(source) => {
            if cancel.load(Ordering::Acquire) {
                return Err(CalibrationError::Cancelled);
            }
            return Err(CalibrationError::Decode {
                role,
                path: path.to_path_buf(),
                source,
            });
        }
    };
    check_cancel(cancel)?;
    loaded_from_decoded(decoded, path, role)
}

pub(crate) fn loaded_from_decoded(
    decoded: DecodedImage,
    path: &Path,
    role: FrameRole,
) -> Result<LoadedFrame, CalibrationError> {
    let pixel_count = validate_dimensions(role, path, decoded.width, decoded.height)?;
    let orientation = decoded.metadata.orientation;
    let (camera_make, camera_model) = normalized_camera_identity(&decoded.metadata);

    match decoded.pixels {
        DecodedPixels::RawMosaic {
            samples,
            cfa,
            black_level,
            white_level,
            wb_coeffs,
            cam_to_rec2020,
        } => {
            let frame = RawMosaicFrame {
                width: decoded.width,
                height: decoded.height,
                samples,
                cfa: cfa.clone(),
                black_level,
                white_level,
                wb_coeffs,
                cam_to_rec2020,
            };
            validate_raw_frame(&frame, pixel_count, role, path)?;
            let signature = FrameSignature {
                width: decoded.width,
                height: decoded.height,
                camera_make,
                camera_model,
                domain: FrameDomain::RawMosaic(RawMetadata {
                    cfa,
                    bit_depth: decoded.metadata.bit_depth,
                    black_level,
                    white_level,
                }),
            };
            Ok(LoadedFrame::RawMosaic {
                frame,
                signature,
                orientation,
            })
        }
        DecodedPixels::LinearRec2020F16 { .. } => {
            let linear = LinearFrame::from_decoded(&decoded).map_err(|source| {
                CalibrationError::Convert {
                    role,
                    path: path.to_path_buf(),
                    source,
                }
            })?;
            validate_linear_pixels(&linear.rgb, pixel_count, role, path)?;
            let signature = FrameSignature {
                width: linear.width,
                height: linear.height,
                camera_make,
                camera_model,
                domain: FrameDomain::LinearRgb,
            };
            Ok(LoadedFrame::LinearRgb {
                frame: linear,
                signature,
                orientation,
            })
        }
    }
}

fn clean_identity_field(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn normalized_identity_parts(make: Option<&str>, model: Option<&str>) -> (String, String) {
    let make_clean = make.map(clean_identity_field).unwrap_or_default();
    if make_clean == "standard image" || make_clean == "fits" {
        return (String::new(), String::new());
    }
    let model_clean = model.map(clean_identity_field).unwrap_or_default();
    (make_clean, model_clean)
}

fn normalized_camera_identity(meta: &PhotoMetadata) -> (String, String) {
    if meta.make.eq_ignore_ascii_case("Standard Image") || meta.make.eq_ignore_ascii_case("FITS") {
        return (String::new(), String::new());
    }
    let make = if !meta.make.trim().is_empty() {
        clean_identity_field(&meta.make)
    } else {
        meta.raw_make
            .as_deref()
            .map(clean_identity_field)
            .unwrap_or_default()
    };
    let model = if !meta.model.trim().is_empty() {
        clean_identity_field(&meta.model)
    } else {
        meta.raw_model
            .as_deref()
            .map(clean_identity_field)
            .unwrap_or_default()
    };
    (make, model)
}

fn check_camera_identity(
    expected: &FrameSignature,
    actual: &FrameSignature,
    role: FrameRole,
    path: &Path,
) -> Result<(), CalibrationError> {
    if !expected.camera_make.is_empty()
        && !actual.camera_make.is_empty()
        && expected.camera_make != actual.camera_make
    {
        return Err(CalibrationError::MetadataMismatch {
            role,
            path: path.to_path_buf(),
            reason: format!(
                "camera make '{}' differs from master '{}'",
                actual.camera_make, expected.camera_make
            ),
        });
    }
    if !expected.camera_model.is_empty()
        && !actual.camera_model.is_empty()
        && expected.camera_model != actual.camera_model
    {
        return Err(CalibrationError::MetadataMismatch {
            role,
            path: path.to_path_buf(),
            reason: format!(
                "camera model '{}' differs from master '{}'",
                actual.camera_model, expected.camera_model
            ),
        });
    }
    Ok(())
}

/// Cheaply inspects a PNG IHDR header to reject >64 MP images before full decoding.
fn probe_png_dimensions(path: &Path, role: FrameRole) -> Result<(), CalibrationError> {
    let Ok(mut file) = File::open(path) else {
        return Ok(());
    };
    let mut header = [0u8; 24];
    if file.read_exact(&mut header).is_err() {
        return Ok(());
    }
    const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    if &header[0..8] != PNG_SIG || &header[12..16] != b"IHDR" {
        return Ok(());
    }
    let width = u32::from_be_bytes([header[16], header[17], header[18], header[19]]);
    let height = u32::from_be_bytes([header[20], header[21], header[22], header[23]]);
    let _ = validate_dimensions(role, path, width, height)?;
    Ok(())
}
