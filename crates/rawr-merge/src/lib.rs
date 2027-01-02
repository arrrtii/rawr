//! Multi-frame computational photography crate for `rawr`:
//! - **HDR Bracket Merge**: Ward (2003) MTB pyramid alignment, automatic/EXIF
//!   exposure-ratio calibration, and deghosted unbounded Linear Rec.2020 radiance fusion.
//! - **Panorama Stitching**: Coarse-to-fine Normalized Cross-Correlation (NCC)
//!   alignment, exposure gain equalization, and cosine-feathered distance-transform blending.
//! - **Focus Stacking**: Ward MTB alignment, log-luminance Laplacian + Sobel focus maps,
//!   and multi-scale Laplacian pyramid fusion in unbounded Linear Rec.2020.

pub mod astro;
pub mod focus_stack;
pub mod fusion;
pub mod hdr;
pub mod linear;
pub mod pano;

pub use focus_stack::{FocusStackOptions, merge_focus_stack};
pub use hdr::{HdrMergeOptions, estimate_mtb_shift, merge_hdr_brackets};
pub use linear::{LinearFrame, rec2020_luminance};
pub use pano::{PanoramaOptions, estimate_pairwise_offset, stitch_panorama};

use thiserror::Error;

/// Errors returned by HDR merging and panorama stitching operations.
#[derive(Debug, Error)]
pub enum MergeError {
    #[error("at least {required} frames are required, got {actual}")]
    InsufficientFrames { required: usize, actual: usize },

    #[error(
        "frame {index} dimensions ({got_w}x{got_h}) do not match reference ({expected_w}x{expected_h})"
    )]
    DimensionMismatch {
        index: usize,
        expected_w: u32,
        expected_h: u32,
        got_w: u32,
        got_h: u32,
    },

    #[error("invalid exposure offsets: expected {expected}, got {actual}")]
    InvalidExposureOffsets { expected: usize, actual: usize },

    #[error("invalid pixel buffer for frame {index}: expected {expected} elements, got {actual}")]
    InvalidPixelBuffer {
        index: usize,
        expected: usize,
        actual: usize,
    },

    #[error("failed to align frames: {0}")]
    AlignmentFailed(String),
}
