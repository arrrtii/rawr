//! Multi-backend RAW and image decoder crate for `rawr`.
//!
//! Designed to support **all modern mirrorless camera RAWs** (Canon CR3, Sony ARW,
//! Nikon NEF/NRW, Fujifilm RAF Bayer & X-Trans, Olympus/OM ORF, Panasonic RW2,
//! Leica RWL/DNG, Apple ProRAW DNG, Hasselblad 3FR/FFF, Phase One IIQ) as well as
//! **older DSLR RAWs** (Canon CR2/CRW, Pentax PEF, Minolta MRW, Samsung SRW,
//! Kodak DCR/KDC, Epson ERF, Sigma X3F, Mamiya MEF, Leaf MOS) and standard RGB
//! formats (JPEG, PNG, TIFF, WebP) and astronomical FITS images.
//!
//! Decoding is abstracted behind [`RawDecoder`] so the default pure-Rust
//! [`RawlerBackend`] compiles cleanly on Windows, Linux, and macOS with zero C
//! dependencies, while an optional `libraw` feature slot is reserved for day-0
//! proprietary compression fallbacks.

mod dss_tiff;
pub mod embedded_optics;
mod exif_meta;
mod fits;
mod raw_backend;
mod standard;
mod synthetic;
#[cfg(test)]
mod tests;

pub use dss_tiff::{
    DssLinearTiffReader, DssTiffError, DssTiffLinear, TIFF_EXTENSIONS,
    decode_dss_embedded_tiff_linear, is_tiff_file,
};
pub use exif_meta::{
    QuickExif, dms_to_decimal_degrees, extract_quick_exif, normalize_exif_date,
    parse_exif_datetime_to_unix,
};
pub use fits::{
    FITS_EXTENSIONS, FitsBackend, FitsError, FitsLinear, FitsObservation, FitsOutput, FitsProduct,
    FitsReader, decode_fits_linear, decode_fits_preview, is_fits_file, write_fits_image,
    write_fits_linear,
};
pub use raw_backend::{RawlerBackend, extract_embedded_preview};
pub use standard::StandardImageBackend;
pub use synthetic::generate_synthetic_bayer_raw;

use rawr_color::Mat3;
use rawr_core::{CfaPattern, PhotoMetadata};
use std::path::Path;
use thiserror::Error;
use tracing::warn;

/// Maximum total pixel count permitted before allocating decoded image buffers (250 MP).
pub(crate) const MAX_DECODE_PIXELS: usize = 250_000_000;

/// All RAW extensions recognized by `rawr` (mirrorless, DSLR, medium format, cinema DNG).
pub const RAW_EXTENSIONS: &[&str] = &[
    "arw", "cr2", "cr3", "crw", "nef", "nrw", "raf", "orf", "ori", "rw2", "dng", "pef", "rwl",
    "srw", "3fr", "fff", "iiq", "x3f", "erf", "mef", "mos", "mrw", "kdc", "dcr", "dcs", "ari",
    "crm", "qtk", "raw",
];

/// Standard non-RAW photo extensions also supported for mixed-folder editing.
pub const STANDARD_EXTENSIONS: &[&str] = &[
    "jpg",
    "jpeg",
    "png",
    "tif",
    "tiff",
    "webp",
    FITS_EXTENSIONS[0],
    FITS_EXTENSIONS[1],
    FITS_EXTENSIONS[2],
];

/// Common video extensions recognized for mixed-folder media browsing.
pub const VIDEO_EXTENSIONS: &[&str] = &["mp4", "mov", "m4v", "avi", "mkv"];

/// Returns true if `path` has a supported RAW or standard photo extension.
pub fn is_supported_photo(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    RAW_EXTENSIONS.contains(&lower.as_str()) || STANDARD_EXTENSIONS.contains(&lower.as_str())
}

/// Returns true if `path` has a supported video extension.
pub fn is_video_file(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    VIDEO_EXTENSIONS.contains(&lower.as_str())
}

/// Returns true if `path` has a supported photo (RAW or standard) or video extension.
pub fn is_supported_media(path: &Path) -> bool {
    is_supported_photo(path) || is_video_file(path)
}

/// Returns true if `path` has a camera RAW extension.
pub fn is_raw_file(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    RAW_EXTENSIONS.contains(&lower.as_str())
}

#[derive(Debug, Error)]
pub enum DecodeError {
    #[error("file not found or unreadable: {0}")]
    Io(#[from] std::io::Error),
    #[error("unsupported or unrecognized image format: {0}")]
    UnsupportedFormat(String),
    #[error("RAW decoder error ({backend}): {message}")]
    RawDecode {
        backend: &'static str,
        message: String,
    },
    #[error("standard image decode error: {0}")]
    StandardImage(#[from] image::ImageError),
    #[error("FITS image error in {path}: {source}")]
    Fits {
        path: std::path::PathBuf,
        #[source]
        source: FitsError,
    },
    #[error("DeepSkyStacker TIFF error in {path}: {source}")]
    DssTiff {
        path: std::path::PathBuf,
        #[source]
        source: DssTiffError,
    },
}

/// GPU-ready decoded pixel payload.
#[derive(Debug, Clone)]
pub enum DecodedPixels {
    /// Lossless single-channel 12/14/16-bit sensor mosaic ready for GPU demosaicing.
    RawMosaic {
        /// Row-major `width * height` unsigned 16-bit sensor samples.
        samples: Vec<u16>,
        /// Bayer 2x2 or Fujifilm X-Trans 6x6 pattern aligned to `(0, 0)` of `samples`.
        cfa: CfaPattern,
        /// Per-channel black level `[R, G, B, G2]`.
        black_level: [f32; 4],
        /// Per-channel white saturation level `[R, G, B, G2]`.
        white_level: [f32; 4],
        /// As-shot white balance multipliers normalized so Green == 1.0 (`[R, G, B, 1.0]`).
        wb_coeffs: [f32; 4],
        /// White-balanced `Camera Linear RGB -> Linear Rec.2020 (D65)` 3x3 matrix.
        cam_to_rec2020: Mat3,
    },
    /// Already-demosaiced Linear Rec.2020 `RGBA16F` (packed as `u16` IEEE-754 half floats).
    /// Used for Apple ProRAW Linear DNGs, 3-channel raw files, and standard TIFF/PNG/JPEG.
    LinearRec2020F16 {
        /// `width * height * 4` `f16` raw bit patterns (`RGBA`).
        rgba_f16: Vec<u16>,
    },
}

/// Full decoded photo ready to upload into `rawr-gpu`.
#[derive(Debug, Clone)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub pixels: DecodedPixels,
    pub metadata: PhotoMetadata,
}

/// Pluggable decoder trait allowing seamless pure-Rust + optional FFI backend chaining.
pub trait RawDecoder: Send + Sync {
    fn name(&self) -> &'static str;
    fn can_decode(&self, path: &Path) -> bool;
    fn decode(&self, path: &Path) -> Result<DecodedImage, DecodeError>;
}

/// Ordered multi-backend decoding pipeline.
pub struct DecodeChain {
    backends: Vec<Box<dyn RawDecoder>>,
}

impl Default for DecodeChain {
    fn default() -> Self {
        Self::new()
    }
}

impl DecodeChain {
    pub fn new() -> Self {
        let backends: Vec<Box<dyn RawDecoder>> = vec![
            Box::new(RawlerBackend),
            Box::new(FitsBackend),
            Box::new(StandardImageBackend),
        ];
        Self { backends }
    }

    /// Decodes any supported RAW or standard photo by walking registered backends.
    pub fn decode_path(&self, path: &Path) -> Result<DecodedImage, DecodeError> {
        let mut last_err: Option<DecodeError> = None;
        for backend in &self.backends {
            if backend.can_decode(path) {
                match backend.decode(path) {
                    Ok(img) => return Ok(img),
                    Err(err) => {
                        warn!("Backend '{}' failed on {:?}: {err}", backend.name(), path);
                        last_err = Some(err);
                    }
                }
            }
        }
        Err(last_err.unwrap_or_else(|| DecodeError::UnsupportedFormat(path.display().to_string())))
    }
}
