//! Astro-only linear decode path for 16-bit RGB DeepSkyStacker (DSS) classic TIFFs
//! saved with settings embedded (`ImageDescription = "Picture saved with settings embedded."`).
//!
//! DeepSkyStacker writes scene-linear 16-bit RGB pixel values into these TIFF files
//! without applying display stretch or an sRGB transfer curve. Treating them through
//! the standard `image-rs` sRGB pipeline would apply an erroneous sRGB inverse-gamma
//! curve and quantize to `f16`. This module performs conservative header detection,
//! enforces pixel and allocation bounds before decoding, and converts linear sRGB
//! `u16` samples directly to Linear Rec.2020 `f32` once.

mod header;
mod pixels;
#[cfg(test)]
mod tests;

use crate::{DecodeError, MAX_DECODE_PIXELS};
use header::DssTiffHeader;
use rawr_core::Orientation;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use thiserror::Error;
use tracing::debug;

/// File extensions recognized as TIFF files.
pub const TIFF_EXTENSIONS: [&str; 2] = ["tif", "tiff"];

/// Width, height, and row-major top-down Linear Rec.2020 `f32` pixels.
pub type DssTiffLinear = (u32, u32, Vec<[f32; 3]>);

/// Maximum single image edge permitted before pixel allocation (65,536 px).
const MAX_EDGE: u32 = 65_536;

/// Returns `true` when `path` has a `.tif` or `.tiff` extension (ASCII case-insensitive).
pub fn is_tiff_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| TIFF_EXTENSIONS.iter().any(|e| ext.eq_ignore_ascii_case(e)))
}

/// Typed errors returned while probing or decoding DeepSkyStacker embedded linear TIFFs.
#[derive(Debug, Error)]
pub enum DssTiffError {
    #[error(
        "invalid or oversized DeepSkyStacker TIFF dimensions (maximum {max_pixels} pixels, {max_edge} px edge)"
    )]
    Dimensions { max_pixels: usize, max_edge: u32 },
    #[error("unsupported or malformed DeepSkyStacker TIFF layout: {0}")]
    Layout(&'static str),
    #[error("truncated DeepSkyStacker TIFF image data")]
    Truncated,
    #[error("DeepSkyStacker TIFF image contains invalid or non-finite pixel values")]
    InvalidPixel,
    #[error("could not allocate DeepSkyStacker TIFF pixel buffer ({bytes} bytes)")]
    Allocation { bytes: usize },
    #[error("DeepSkyStacker TIFF decode cancelled")]
    Cancelled,
    #[error("DeepSkyStacker TIFF image decoder error: {0}")]
    Image(#[source] Box<image::ImageError>),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

impl From<image::ImageError> for DssTiffError {
    fn from(err: image::ImageError) -> Self {
        Self::Image(Box::new(err))
    }
}

/// An open, header-validated 16-bit RGB DeepSkyStacker classic TIFF saved with
/// settings embedded. Callers can validate their own pixel limits and camera
/// identity before allocating pixel buffers.
pub struct DssLinearTiffReader {
    path: PathBuf,
    file: File,
    file_len: u64,
    header: DssTiffHeader,
}

impl DssLinearTiffReader {
    /// Inspects `path` without decoding image pixels and returns `Ok(Some(reader))`
    /// only when it matches a classic 16-bit unsigned RGB TIFF saved by DeepSkyStacker
    /// with settings embedded.
    ///
    /// Returns `Ok(None)` for ordinary TIFFs, already-applied DeepSkyStacker TIFFs,
    /// non-16-bit or non-RGB TIFFs, BigTIFF files, and non-TIFF files.
    pub fn open_if_embedded(path: &Path, cancel: &AtomicBool) -> Result<Option<Self>, DecodeError> {
        check_cancel(cancel).map_err(|e| contextual(path, e))?;
        let pre_meta =
            std::fs::metadata(path).map_err(|e| contextual(path, DssTiffError::Io(e)))?;
        if !pre_meta.is_file() {
            return Ok(None);
        }
        let mut file = File::open(path).map_err(|e| contextual(path, DssTiffError::Io(e)))?;
        let file_len = file
            .metadata()
            .map_err(|e| contextual(path, DssTiffError::Io(e)))?
            .len();

        let Some(header) =
            header::inspect_header(&mut file, file_len, cancel).map_err(|e| contextual(path, e))?
        else {
            return Ok(None);
        };

        Ok(Some(Self {
            path: path.to_owned(),
            file,
            file_len,
            header,
        }))
    }

    /// Native unrotated `(width, height)` read from IFD0.
    pub fn dimensions(&self) -> (u32, u32) {
        (self.header.width, self.header.height)
    }

    /// EXIF/TIFF orientation read from IFD0 (defaults to [`Orientation::Normal`]).
    pub fn orientation(&self) -> Orientation {
        self.header.orientation
    }

    /// Exact matched `Software` tag string (for diagnostics/logging).
    pub fn software(&self) -> &str {
        &self.header.software
    }

    /// Optional TIFF `Make` tag string.
    pub fn camera_make(&self) -> Option<&str> {
        self.header.camera_make.as_deref()
    }

    /// Optional TIFF `Model` tag string.
    pub fn camera_model(&self) -> Option<&str> {
        self.header.camera_model.as_deref()
    }

    /// Decodes the TIFF directly into Linear Rec.2020 `f32` pixels using the
    /// crate-wide pixel cap (`250 MP`).
    pub fn decode(self, cancel: &AtomicBool) -> Result<DssTiffLinear, DecodeError> {
        self.decode_with_max_pixels(MAX_DECODE_PIXELS, cancel)
    }

    /// Decodes the TIFF directly into Linear Rec.2020 `f32` pixels while enforcing
    /// `max_pixels` (clamped to [`MAX_DECODE_PIXELS`]) before allocating pixel buffers.
    pub fn decode_with_max_pixels(
        mut self,
        max_pixels: usize,
        cancel: &AtomicBool,
    ) -> Result<DssTiffLinear, DecodeError> {
        let path = self.path.clone();
        let result = self.decode_inner(max_pixels, cancel);
        result.map_err(|e| contextual(&path, e))
    }

    fn decode_inner(
        &mut self,
        max_pixels: usize,
        cancel: &AtomicBool,
    ) -> Result<DssTiffLinear, DssTiffError> {
        check_cancel(cancel)?;
        let effective_max = max_pixels.min(MAX_DECODE_PIXELS);
        let pixel_count =
            validate_dimensions(self.header.width, self.header.height, effective_max)?;

        let use_streaming_strips = self.header.compression == 1
            && self.header.planar_config == 1
            && self.header.fill_order == 1
            && self.header.predictor == 1
            && !self.header.has_tiles
            && self.header.strip_offsets.is_some()
            && self.header.strip_byte_counts.is_some();

        debug!(
            path = %self.path.display(),
            width = self.header.width,
            height = self.header.height,
            software = %self.header.software,
            compression = self.header.compression,
            streaming = use_streaming_strips,
            "decoding DeepSkyStacker embedded 16-bit linear RGB TIFF"
        );

        let rgb = if use_streaming_strips {
            pixels::decode_uncompressed_strips(
                &mut self.file,
                self.file_len,
                &self.header,
                pixel_count,
                cancel,
            )?
        } else {
            pixels::decode_via_image_tiff(&mut self.file, &self.header, pixel_count, cancel)?
        };
        check_cancel(cancel)?;
        Ok((self.header.width, self.header.height, rgb))
    }
}

/// Convenience helper that probes and decodes a DeepSkyStacker embedded linear
/// 16-bit RGB TIFF into Linear Rec.2020 `f32`, returning `Ok(None)` if `path`
/// does not match the conservative DSS embedded signature.
pub fn decode_dss_embedded_tiff_linear(
    path: &Path,
    cancel: &AtomicBool,
) -> Result<Option<DssTiffLinear>, DecodeError> {
    let Some(reader) = DssLinearTiffReader::open_if_embedded(path, cancel)? else {
        return Ok(None);
    };
    reader.decode(cancel).map(Some)
}

fn contextual(path: &Path, source: DssTiffError) -> DecodeError {
    DecodeError::DssTiff {
        path: path.to_owned(),
        source,
    }
}

pub(super) fn check_cancel(cancel: &AtomicBool) -> Result<(), DssTiffError> {
    if cancel.load(Ordering::Acquire) {
        Err(DssTiffError::Cancelled)
    } else {
        Ok(())
    }
}

fn validate_dimensions(width: u32, height: u32, max_pixels: usize) -> Result<usize, DssTiffError> {
    if width == 0 || height == 0 || width > MAX_EDGE || height > MAX_EDGE {
        return Err(DssTiffError::Dimensions {
            max_pixels,
            max_edge: MAX_EDGE,
        });
    }
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .filter(|&n| n > 0 && n <= max_pixels)
        .ok_or(DssTiffError::Dimensions {
            max_pixels,
            max_edge: MAX_EDGE,
        })?;
    Ok(pixels)
}
