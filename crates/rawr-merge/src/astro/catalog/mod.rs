//! Offline, seeded catalog astrometry and stellar photometric color calibration.
//!
//! This module operates strictly on caller-supplied local Gaia CSV extracts,
//! detected star reports ([`crate::astro::stars::Report`]), and scene-linear
//! Rec.2020 frames ([`crate::LinearFrame`]). It performs no network access,
//! owns no UI state, and writes no files.
//!
//! # Coordinate & FITS Conventions
//! - Sensor pixel coordinates `(x, y)` follow RAWr's top-down pixel-center grid
//!   where `(0.0, 0.0)` is the center of the top-left pixel.
//! - Solved [`TanWcs`] arrays follow the FITS WCS standard (Greisen & Calabretta
//!   2002; Calabretta & Greisen 2002) for gnomonic projection (`CTYPE1 = 'RA---TAN'`,
//!   `CTYPE2 = 'DEC--TAN'`, `CUNIT1 = 'deg'`, `CUNIT2 = 'deg'`, `RADESYS = 'ICRS'`,
//!   `LONPOLE = 180.0`) in RAWr's top-down row convention (`ROWORDER = 'TOP-DOWN'`):
//!   1-based FITS pixel coordinates satisfy `p1 = x + 1.0`, `p2 = y + 1.0`, `crpix`
//!   is 1-based, `crval` is `[ra_deg, dec_deg]` in degrees, and `cd` is
//!   `[[CD1_1, CD1_2], [CD2_1, CD2_2]]` in degrees per pixel.
//!
//! # Photometric Color Calibration vs. Full SPCC
//! - [`CalibrationMethod::GaiaBpRpApproximation`] derives target stellar Rec.2020
//!   color ratios from Gaia broadband `BP - RP` using an empirical effective-temperature
//!   polynomial (Mucciarelli, Bellazzini & Massari 2021) and a Planckian blackbody
//!   CIE 1931 locus (Kang et al. 2002) normalized to a solar G2V white reference
//!   (Casagrande & VandenBerg 2018). This is an offline broadband photometric
//!   approximation (comparable to PCC), **not** full spectrophotometric color
//!   calibration (SPCC), which integrates continuous Gaia XP spectra against exact
//!   sensor quantum-efficiency and optical filter curves.
//! - [`CalibrationMethod::ExplicitReferenceRgb`] calibrates directly against
//!   per-star linear reference RGB values provided in the CSV extract (for example,
//!   externally pre-computed SPCC targets for a specific camera and filter train).

mod candidates;
pub mod color;
pub mod csv;
pub mod photometry;
mod refine;
pub mod solver;
pub mod wcs;

#[cfg(test)]
mod tests;

pub use color::{
    CalibrationMethod, ColorCalibration, ColorCalibrationOptions, ColorReferenceMode, ColorSpace,
    GainNormalization, ReferenceRgbSpace, StarColorSample, WhiteReference, apply_color_calibration,
    calibrate_color, estimate_teff_from_bp_rp, planck_xy_from_teff, reference_rec2020_from_bp_rp,
};
pub use csv::{
    Catalog, CatalogFilter, CatalogLimits, CatalogLoadStats, CatalogStar, load_csv_file,
    parse_csv_reader, parse_csv_str,
};
pub use photometry::{
    MeasuredStarRgb, PhotometryOptions, PhotometrySummary, StarRejectionReason,
    measure_matched_stars,
};
pub use solver::{
    AstrometrySolution, MatchedStar, OverlayLabel, SolveOptions, SolveSeed, solve_astrometry,
};
pub use wcs::{PixelScale, SkyCoord, TanWcs};

use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use thiserror::Error;

/// Resource cap that caused catalog loading or processing to abort.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResourceLimitKind {
    FileBytes,
    LineBytes,
    Rows,
    Stars,
    NameBytes,
}

impl fmt::Display for ResourceLimitKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FileBytes => f.write_str("file size in bytes"),
            Self::LineBytes => f.write_str("CSV line length in bytes"),
            Self::Rows => f.write_str("CSV data row count"),
            Self::Stars => f.write_str("retained catalog star count"),
            Self::NameBytes => f.write_str("object name length in bytes"),
        }
    }
}

/// Typed domain errors for offline catalog loading, astrometry solving, and
/// stellar photometric color calibration.
#[derive(Debug, Error)]
pub enum CatalogError {
    #[error("astro catalog operation cancelled")]
    Cancelled,

    #[error("failed to read catalog file {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("catalog exceeded resource limit for {kind}: limit {limit}, observed {actual}")]
    ResourceLimit {
        kind: ResourceLimitKind,
        limit: u64,
        actual: u64,
    },

    #[error("catalog CSV is missing required column '{column}'")]
    MissingColumn { column: &'static str },

    #[error("catalog CSV has incomplete reference RGB column group '{group}' (expected R, G, B)")]
    IncompleteColorColumns { group: &'static str },

    #[error("malformed catalog CSV header: {reason}")]
    MalformedHeader { reason: String },

    #[error("malformed catalog CSV row {line} ({field}): {reason}")]
    MalformedRow {
        line: usize,
        field: &'static str,
        reason: String,
    },

    #[error("catalog contains no usable stars after filtering")]
    EmptyCatalog,

    #[error("invalid input parameter '{field}': {reason}")]
    InvalidInput { field: &'static str, reason: String },

    #[error("insufficient stars for {stage}: need at least {required}, found {actual}")]
    InsufficientStars {
        stage: &'static str,
        required: usize,
        actual: usize,
    },

    #[error("no reliable astrometric solution found: {reason}")]
    NoSolution { reason: String },

    #[error("rejected degenerate astrometric solution: {reason}")]
    DegenerateSolution { reason: String },

    #[error(
        "ambiguous astrometric solution: competing transform reached {competing_score_ratio:.2} of best score"
    )]
    AmbiguousSolution { competing_score_ratio: f64 },

    #[error("stellar photometric color calibration failed: {reason}")]
    ColorCalibrationFailed { reason: String },
}

#[inline]
pub(crate) fn check_cancel(cancel: &AtomicBool) -> Result<(), CatalogError> {
    if cancel.load(Ordering::Acquire) {
        return Err(CatalogError::Cancelled);
    }
    Ok(())
}
