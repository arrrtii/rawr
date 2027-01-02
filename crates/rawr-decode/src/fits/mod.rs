//! Uncompressed primary FITS images. The Astro path keeps full float precision
//! and the Develop path converts to the normal linear Rec.2020 half-float format.
mod header;
mod pixels;
#[cfg(test)]
mod sensor_tests;
#[cfg(test)]
mod tests;
mod writer;

pub use writer::{FitsOutput, FitsProduct, write_fits_image, write_fits_linear};

use crate::{DecodeError, DecodedImage, DecodedPixels, QuickExif, RawDecoder};
use half::f16;
use header::Header;
use image::{DynamicImage, RgbImage};
use rawr_color::{REC2020_TO_SRGB, linear_to_srgb};
use rawr_core::{CfaPattern, PhotoMetadata};
use rayon::prelude::*;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use thiserror::Error;

pub const FITS_EXTENSIONS: [&str; 3] = ["fit", "fits", "fts"];

pub fn is_fits_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| FITS_EXTENSIONS.iter().any(|e| ext.eq_ignore_ascii_case(e)))
}

const BLOCK: usize = 2880;
const CARD: usize = 80;
const MAX_EDGE: usize = 65_536;
const MAX_PIXELS: usize = 80_000_000;

#[derive(Debug, Error)]
pub enum FitsError {
    #[error("bad or missing FITS keyword: {0}")]
    Keyword(&'static str),
    #[error("unsupported FITS layout: {0}")]
    Layout(&'static str),
    #[error("FITS header exceeds 1 MiB")]
    HeaderTooLong,
    #[error("invalid or oversized FITS dimensions (maximum 80 MP, 65536 px edge)")]
    Dimensions,
    #[error("truncated FITS image array")]
    Truncated,
    #[error("FITS image contains undefined or out-of-range pixels")]
    InvalidPixel,
    #[error("could not allocate FITS pixel buffer")]
    Allocation,
    #[error("FITS decode cancelled")]
    Cancelled,
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

fn check(cancel: &AtomicBool) -> Result<(), FitsError> {
    if cancel.load(Ordering::Acquire) {
        return Err(FitsError::Cancelled);
    }
    Ok(())
}

fn count(w: usize, h: usize) -> Result<usize, FitsError> {
    w.checked_mul(h)
        .filter(|&n| n > 0 && n <= MAX_PIXELS && w.max(h) <= MAX_EDGE)
        .ok_or(FitsError::Dimensions)
}

fn contextual(path: &Path, source: FitsError) -> DecodeError {
    DecodeError::Fits {
        path: path.to_owned(),
        source,
    }
}

pub(crate) fn quick_exif(path: &Path) -> QuickExif {
    Header::open(path, &AtomicBool::new(false))
        .map(|(_, header)| header.meta)
        .unwrap_or_default()
}

/// Width, height and top-down linear Rec.2020 pixels, without display stretching.
pub type FitsLinear = (u32, u32, Vec<[f32; 3]>);

/// A deliberately small set of non-geometric acquisition cards. Never inherit
/// dimensions, Bayer layout, WCS, scaling or checksums from a registered light.
#[derive(Clone, Debug, Default)]
pub struct FitsObservation {
    tan: Option<[f64; 8]>,
    cards: std::collections::BTreeMap<&'static str, String>,
    mono: bool,
    edited: bool,
}

impl FitsObservation {
    const KEYS: &[&str] = &[
        "OBJECT", "INSTRUME", "TELESCOP", "FILTER", "FOCALLEN", "FOCRATIO", "ISOSPEED", "GAIN",
        "OFFSET", "XBINNING", "YBINNING", "CCD-TEMP", "DATE-OBS", "EXPTIME", "EXPOSURE", "XPIXSZ",
        "YPIXSZ",
    ];

    pub fn value(&self, key: &str) -> Option<String> {
        header::value(&self.cards.get(key)?[10..])
    }

    pub fn is_mono(&self) -> bool {
        self.mono
    }
    /// Validated input TAN on the decoded top-down grid. Callers must
    /// explicitly supply an output solution after a geometric operation.
    pub fn tan(&self) -> Option<[f64; 8]> {
        self.tan
    }
    pub fn is_edited(&self) -> bool {
        self.edited
    }

    pub fn intersect(&mut self, other: &Self) {
        self.tan = None;
        self.mono &= other.mono;
        self.edited |= other.edited;
        self.cards
            .retain(|key, card| other.cards.get(key) == Some(card));
    }
}

/// An open, validated FITS primary image. Consumers can check their own
/// working-set limits or camera match before allocating the first pixel.
pub struct FitsReader {
    path: PathBuf,
    file: File,
    header: Header,
}

impl FitsReader {
    pub fn open(path: &Path, cancel: &AtomicBool) -> Result<Self, DecodeError> {
        let (file, header) = Header::open(path, cancel).map_err(|e| contextual(path, e))?;
        Ok(Self {
            path: path.to_owned(),
            file,
            header,
        })
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.header.width as u32, self.header.height as u32)
    }

    pub fn camera_model(&self) -> Option<&str> {
        self.header.meta.camera_model.as_deref()
    }

    pub fn observation(&self) -> &FitsObservation {
        &self.header.observation
    }

    /// Returns the effective sensor Bayer CFA pattern (with `XBAYROFF` / `YBAYROFF`
    /// already applied) in canonical top-down image coordinates, or `None` for
    /// monochrome and 3-plane RGB FITS images.
    pub fn bayer_pattern(&self) -> Option<CfaPattern> {
        self.header.bayer.clone()
    }

    /// Returns `true` when `COLORSPC` declares linear Rec.2020 primaries.
    pub fn is_rec2020(&self) -> bool {
        self.header.rec2020
    }

    pub fn decode(mut self, cancel: &AtomicBool) -> Result<FitsLinear, DecodeError> {
        self.read(MAX_EDGE, cancel)
    }

    /// Reads a single-plane FITS image directly into top-down `f32` sensor samples
    /// without demosaicing. Applies `BSCALE`, `BZERO`, integer range normalization,
    /// `BLANK` rejection, and `ROWORDER` flipping identically to [`Self::decode`].
    pub fn decode_plane(
        mut self,
        cancel: &AtomicBool,
    ) -> Result<(u32, u32, Vec<f32>), DecodeError> {
        pixels::read_plane(&mut self.file, &self.header, cancel)
            .map_err(|e| contextual(&self.path, e))
    }

    fn read(&mut self, max_edge: usize, cancel: &AtomicBool) -> Result<FitsLinear, DecodeError> {
        pixels::read(&mut self.file, &self.header, max_edge, cancel)
            .map_err(|e| contextual(&self.path, e))
    }
}

/// Read a primary FITS image without going through a half-float GPU buffer.
/// BSCALE and BZERO are applied in f64. Integer samples use the full unsigned
/// range of their storage type as the scene unit. Floats retain their units.
/// There is no independent min/max normalization between lights or calibration frames.
pub fn decode_fits_linear(path: &Path, cancel: &AtomicBool) -> Result<FitsLinear, DecodeError> {
    FitsReader::open(path, cancel)?.decode(cancel)
}

/// Bounded-size sRGB proxy for the catalog. Only the needed rows (and Bayer
/// neighbors) are read. The full-resolution editor never uses this code path.
pub fn decode_fits_preview(path: &Path, max_edge: u32) -> Result<DynamicImage, DecodeError> {
    let cancel = AtomicBool::new(false);
    let (w, h, pixels) =
        FitsReader::open(path, &cancel)?.read(max_edge.clamp(1, 4096) as usize, &cancel)?;
    let mut image = RgbImage::new(w, h);
    image
        .as_mut()
        .par_chunks_exact_mut(3)
        .zip(pixels.par_iter())
        .for_each(|(dst, &color)| {
            let srgb = REC2020_TO_SRGB.mul_vec(color);
            dst.copy_from_slice(&srgb.map(|v| (linear_to_srgb(v) * 255.).round() as u8));
        });
    Ok(DynamicImage::ImageRgb8(image))
}

/// Primary-image backend for the standard RAWr decode chain.
pub struct FitsBackend;

impl RawDecoder for FitsBackend {
    fn name(&self) -> &'static str {
        "FITS"
    }

    fn can_decode(&self, path: &Path) -> bool {
        is_fits_file(path)
    }

    fn decode(&self, path: &Path) -> Result<DecodedImage, DecodeError> {
        let start = Instant::now();
        let cancel = AtomicBool::new(false);
        let mut reader = FitsReader::open(path, &cancel)?;
        let (width, height, rgb) = reader.read(MAX_EDGE, &cancel)?;
        let header = reader.header;
        let mut rgba_f16 = Vec::new();
        rgba_f16
            .try_reserve_exact(rgb.len() * 4)
            .map_err(|_| contextual(path, FitsError::Allocation))?;
        rgba_f16.resize(rgb.len() * 4, f16::ONE.to_bits());
        rgba_f16
            .par_chunks_exact_mut(4)
            .zip(rgb.par_iter())
            .try_for_each(|(dst, src)| {
                for c in 0..3 {
                    let v = f16::from_f32(src[c]);
                    if !v.is_finite() {
                        return Err(contextual(path, FitsError::InvalidPixel));
                    }
                    dst[c] = v.to_bits();
                }
                Ok(())
            })?;
        let meta = header.meta;
        let metadata = PhotoMetadata {
            path: Some(path.to_owned()),
            display_name: path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            make: "FITS".to_owned(),
            model: meta.camera_model.unwrap_or_default(),
            width,
            height,
            bit_depth: header.bitpix.unsigned_abs(),
            cfa_label: header
                .bayer
                .as_ref()
                .map(CfaPattern::label)
                .unwrap_or(if header.planes == 1 {
                    "Monochrome"
                } else {
                    "Linear RGB"
                })
                .to_owned(),
            lens: meta.lens,
            focal_length_mm: meta.focal_mm,
            shutter_speed: meta.shutter,
            aperture: meta.aperture,
            iso: meta.iso,
            capture_date: meta.capture_date,
            capture_timestamp_unix: meta.capture_timestamp_unix,
            decoder_backend: self.name().to_owned(),
            decode_ms: start.elapsed().as_secs_f32() * 1000.,
            ..Default::default()
        };
        Ok(DecodedImage {
            width,
            height,
            pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
            metadata,
        })
    }
}
