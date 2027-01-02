//! Offline, seeded catalog astrometry solver producing a FITS standard TAN WCS.
//!
//! Combines fast orientation-preserving similarity seeding via
//! [`crate::astro::stars::register`] (for both normal and reflected parity) with a
//! wider tangent-plane triangle voter, followed by iterative spherical TAN
//! re-projection, Huber-weighted least-squares `CD` + `CRVAL` refinement, and
//! strict geometric, statistical, and ambiguity rejection.

use super::candidates::generate_candidates;
use super::csv::{Catalog, CatalogStar};
use super::refine::{RefinementOutcome, refine_and_validate};
use super::wcs::{PixelScale, SkyCoord, TanWcs, TangentFrame};
use super::{CatalogError, check_cancel};
use crate::astro::stars::{MAX_STARS, Report};
use serde::{Deserialize, Serialize};
use std::sync::atomic::AtomicBool;
use tracing::debug;

pub(super) const MAX_CANDIDATE_TRIALS: usize = 16;

/// Approximate pointing and image scale supplied by the user to seed plate solving.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SolveSeed {
    /// Approximate field center `(RA, Dec)` in degrees (ICRS).
    pub center: SkyCoord,
    /// Approximate sensor pixel scale (`arcsec/pixel` or `deg/pixel`).
    pub scale: PixelScale,
}

/// Configurable tolerances and acceptance gates for seeded astrometry solving.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SolveOptions {
    /// Allowed fractional pixel-scale deviation around `seed.scale` (default `0.15` = +/-15%).
    pub scale_tolerance: f64,
    /// Optional search cone radius in degrees around `seed.center`.
    /// When `None`, derived automatically from image diagonal and scale tolerance.
    pub search_radius_deg: Option<f64>,
    /// Final inlier matching radius in sensor pixels (default `2.5` px).
    pub match_radius_px: f64,
    /// Maximum accepted root-mean-square pixel residual over inliers (default `1.6` px).
    pub max_rms_px: f64,
    /// Minimum unique matched stars required (default `6`, hard floor `4`).
    pub min_matches: usize,
    /// Allow mirrored/reflected optical parity (`det(CD) < 0` in top-down convention; default `true`).
    pub allow_reflection: bool,
    /// Maximum accepted X/Y pixel scale aspect ratio (default `1.08`).
    pub max_aspect_ratio: f64,
    /// Maximum accepted axis orthogonality skew in degrees (default `4.0`).
    pub max_skew_deg: f64,
    /// Cap on brightest projected catalog stars used during matching (default `1024`).
    pub max_catalog_stars: usize,
}

impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            scale_tolerance: 0.15,
            search_radius_deg: None,
            match_radius_px: 2.5,
            max_rms_px: 1.6,
            min_matches: 6,
            allow_reflection: true,
            max_aspect_ratio: 1.08,
            max_skew_deg: 4.0,
            max_catalog_stars: MAX_STARS,
        }
    }
}

impl SolveOptions {
    fn validate(&self) -> Result<(), CatalogError> {
        if !self.scale_tolerance.is_finite() || !(0.01..=0.50).contains(&self.scale_tolerance) {
            return Err(CatalogError::InvalidInput {
                field: "options.scale_tolerance",
                reason: "must be finite and in [0.01, 0.50]".to_owned(),
            });
        }
        if let Some(r) = self.search_radius_deg
            && (!r.is_finite() || !(0.01..=75.0).contains(&r))
        {
            return Err(CatalogError::InvalidInput {
                field: "options.search_radius_deg",
                reason: "must be finite and in [0.01, 75.0] degrees".to_owned(),
            });
        }
        if !self.match_radius_px.is_finite() || !(0.25..=25.0).contains(&self.match_radius_px) {
            return Err(CatalogError::InvalidInput {
                field: "options.match_radius_px",
                reason: "must be finite and in [0.25, 25.0] pixels".to_owned(),
            });
        }
        if !self.max_rms_px.is_finite() || !(0.1..=20.0).contains(&self.max_rms_px) {
            return Err(CatalogError::InvalidInput {
                field: "options.max_rms_px",
                reason: "must be finite and in [0.1, 20.0] pixels".to_owned(),
            });
        }
        if self.min_matches < 4 || self.min_matches > MAX_STARS {
            return Err(CatalogError::InvalidInput {
                field: "options.min_matches",
                reason: format!("must be in 4..={MAX_STARS}"),
            });
        }
        if !self.max_aspect_ratio.is_finite() || !(1.001..=1.5).contains(&self.max_aspect_ratio) {
            return Err(CatalogError::InvalidInput {
                field: "options.max_aspect_ratio",
                reason: "must be finite and in [1.001, 1.5]".to_owned(),
            });
        }
        if !self.max_skew_deg.is_finite() || !(0.1..=20.0).contains(&self.max_skew_deg) {
            return Err(CatalogError::InvalidInput {
                field: "options.max_skew_deg",
                reason: "must be finite and in [0.1, 20.0] degrees".to_owned(),
            });
        }
        if self.max_catalog_stars < 4 || self.max_catalog_stars > 4096 {
            return Err(CatalogError::InvalidInput {
                field: "options.max_catalog_stars",
                reason: "must be in 4..=4096".to_owned(),
            });
        }
        Ok(())
    }
}

/// A verified 1-to-1 correspondence between a detected sensor star and a catalog star.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchedStar {
    /// Index into [`Report::stars`].
    pub detected_index: usize,
    /// Index into [`Catalog::stars`].
    pub catalog_index: usize,
    pub source_id: u64,
    pub name: Option<String>,
    /// Detected 0-based top-down sensor centroid `[x, y]`.
    pub pixel: [f64; 2],
    /// Catalog sky position projected through the solved WCS `[x, y]`.
    pub predicted_pixel: [f64; 2],
    pub sky: SkyCoord,
    /// Euclidean pixel residual between `pixel` and `predicted_pixel`.
    pub residual_px: f64,
    /// Great-circle angular residual on the sky in arcseconds.
    pub residual_arcsec: f64,
    pub phot_g_mean_mag: f64,
    pub bp_rp: Option<f64>,
    pub reference_rgb: Option<[f32; 3]>,
}

/// Label placement record for UI overlays in 0-based top-down sensor pixel coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverlayLabel {
    /// Human-readable label (catalog object name when present, otherwise `Gaia <source_id>`).
    pub label: String,
    /// `true` when `label` came from an explicit catalog object name column.
    pub has_catalog_name: bool,
    pub source_id: u64,
    /// 0-based top-down sensor pixel coordinates `[x, y]`.
    pub pixel: [f64; 2],
    pub sky: SkyCoord,
    pub phot_g_mean_mag: f64,
    /// `true` when this object matched a detected star in the astrometric solution.
    pub matched: bool,
}

/// Verified FITS TAN astrometric solution with residual diagnostics and overlay labels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AstrometrySolution {
    /// FITS standard TAN WCS in top-down pixel convention (`crpix`, `crval`, `cd`).
    pub wcs: TanWcs,
    /// Root-mean-square residual across matched inliers in sensor pixels.
    pub rms_px: f64,
    /// Root-mean-square residual across matched inliers in arcseconds.
    pub rms_arcsec: f64,
    /// Number of unique 1-to-1 matched inlier stars.
    pub matched_count: usize,
    /// Verified matched stars sorted brightest-first by catalog `phot_g_mean_mag`.
    pub matches: Vec<MatchedStar>,
    /// Overlay labels for matched stars (named objects first, then brightest).
    pub matched_labels: Vec<OverlayLabel>,
    /// `true` when the solved top-down WCS has reflected optical parity (`det(CD) < 0`).
    pub mirrored: bool,
    /// Solved geometric mean pixel scale in arcseconds per pixel.
    pub pixel_scale_arcsec: f64,
    /// Solved position angle in degrees East of North of image-up (`0` = North up).
    pub position_angle_deg: f64,
}

impl AstrometrySolution {
    /// Delegates to [`TanWcs::pixel_to_sky`] (0-based top-down sensor pixels).
    #[inline]
    pub fn pixel_to_sky(&self, x: f64, y: f64) -> Option<SkyCoord> {
        self.wcs.pixel_to_sky(x, y)
    }

    /// Delegates to [`TanWcs::sky_to_pixel`] (0-based top-down sensor pixels).
    #[inline]
    pub fn sky_to_pixel(&self, ra_deg: f64, dec_deg: f64) -> Option<[f64; 2]> {
        self.wcs.sky_to_pixel(ra_deg, dec_deg)
    }
}

/// Projects catalog stars falling inside the image bounds of a solved [`TanWcs`]
/// into overlay labels (useful for annotating named objects beyond matched detections).
pub fn project_catalog_overlays(
    wcs: &TanWcs,
    catalog: &Catalog,
    named_only: bool,
    max_labels: usize,
) -> Vec<OverlayLabel> {
    if max_labels == 0 {
        return Vec::new();
    }
    let w = f64::from(wcs.width);
    let h = f64::from(wcs.height);
    let mut out = Vec::new();
    for star in &catalog.stars {
        if named_only && star.name.is_none() {
            continue;
        }
        let Some([x, y]) = wcs.sky_to_pixel(star.sky.ra_deg, star.sky.dec_deg) else {
            continue;
        };
        if !(0.0..w).contains(&x) || !(0.0..h).contains(&y) {
            continue;
        }
        let (label, has_catalog_name) = format_label(star);
        out.push(OverlayLabel {
            label,
            has_catalog_name,
            source_id: star.source_id,
            pixel: [x, y],
            sky: star.sky,
            phot_g_mean_mag: star.phot_g_mean_mag,
            matched: false,
        });
    }
    out.sort_unstable_by(|a, b| {
        b.has_catalog_name
            .cmp(&a.has_catalog_name)
            .then_with(|| a.phot_g_mean_mag.total_cmp(&b.phot_g_mean_mag))
            .then_with(|| a.source_id.cmp(&b.source_id))
    });
    out.truncate(max_labels);
    out
}

/// Solves a FITS standard TAN astrometric WCS matching `report` against `catalog`
/// near `seed`, returning a verified solution or a typed rejection error.
pub fn solve_astrometry(
    report: &Report,
    catalog: &Catalog,
    seed: &SolveSeed,
    options: &SolveOptions,
    cancel: &AtomicBool,
) -> Result<AstrometrySolution, CatalogError> {
    check_cancel(cancel)?;
    validate_report(report)?;
    seed.center.validate("seed.center")?;
    options.validate()?;

    if report.stars.len() < options.min_matches {
        return Err(CatalogError::InsufficientStars {
            stage: "detected star report",
            required: options.min_matches,
            actual: report.stars.len(),
        });
    }

    let w = f64::from(report.width);
    let h = f64::from(report.height);
    let diag_px = w.hypot(h);
    let seed_scale = seed.scale.deg_per_pixel();
    let half_diag_deg = 0.5 * diag_px * seed_scale * (1.0 + options.scale_tolerance);
    let search_radius_deg = options
        .search_radius_deg
        .unwrap_or_else(|| (half_diag_deg * 1.85).clamp(half_diag_deg * 1.15, 70.0));
    if search_radius_deg > 75.0 {
        return Err(CatalogError::InvalidInput {
            field: "seed.scale",
            reason: "implied search field exceeds 75-degree gnomonic projection limit".to_owned(),
        });
    }

    let seed_frame = TangentFrame::new(seed.center);
    let pool = select_projected_catalog(
        catalog,
        seed.center,
        &seed_frame,
        search_radius_deg,
        options.max_catalog_stars,
        cancel,
    )?;
    if pool.len() < options.min_matches {
        return Err(CatalogError::InsufficientStars {
            stage: "catalog stars in seed search cone",
            required: options.min_matches,
            actual: pool.len(),
        });
    }

    let coarse_radius = (0.005 * diag_px)
        .clamp(3.0, 14.0)
        .max(options.match_radius_px * 1.8);
    let ctx = SolveContext {
        report,
        catalog,
        pool: &pool,
        seed,
        seed_frame,
        options,
        search_radius_deg,
        diag_px,
        coarse_radius,
    };

    let candidates = generate_candidates(&ctx, cancel)?;
    if candidates.is_empty() {
        return Err(CatalogError::NoSolution {
            reason: "no geometric star correspondence passed initial verification".to_owned(),
        });
    }

    let mut valid_solutions: Vec<RefinedCandidate> = Vec::new();
    let mut last_degenerate: Option<String> = None;

    for cand in candidates.into_iter().take(MAX_CANDIDATE_TRIALS) {
        check_cancel(cancel)?;
        if valid_solutions
            .iter()
            .any(|v| !wcs_distinct(&v.wcs, &cand.wcs, coarse_radius))
        {
            continue;
        }
        match refine_and_validate(&ctx, cand, cancel)? {
            RefinementOutcome::Valid(sol) => {
                if !valid_solutions
                    .iter()
                    .any(|v| !wcs_distinct(&v.wcs, &sol.wcs, options.match_radius_px * 2.0))
                {
                    valid_solutions.push(sol);
                }
            }
            RefinementOutcome::Degenerate(reason) => {
                if last_degenerate.is_none() {
                    last_degenerate = Some(reason);
                }
            }
            RefinementOutcome::Rejected => {}
        }
    }

    if valid_solutions.is_empty() {
        return match last_degenerate {
            Some(reason) => Err(CatalogError::DegenerateSolution { reason }),
            None => Err(CatalogError::NoSolution {
                reason: "no candidate passed residual, parity, and significance validation"
                    .to_owned(),
            }),
        };
    }

    valid_solutions.sort_unstable_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.rms_px.total_cmp(&b.rms_px))
    });

    let winner = &valid_solutions[0];
    for runner_up in &valid_solutions[1..] {
        if wcs_distinct(&winner.wcs, &runner_up.wcs, options.match_radius_px * 2.0) {
            let ratio = runner_up.score / winner.score.max(1.0e-12);
            if ratio >= 0.90 {
                return Err(CatalogError::AmbiguousSolution {
                    competing_score_ratio: ratio,
                });
            }
        }
    }

    let best = valid_solutions.swap_remove(0);
    debug!(
        matches = best.matches.len(),
        rms_px = best.rms_px,
        rms_arcsec = best.rms_arcsec,
        scale_arcsec = best.wcs.pixel_scale_arcsec(),
        mirrored = best.wcs.is_mirrored(),
        "solved offline catalog astrometry"
    );
    Ok(finalize_solution(best))
}

pub(super) struct ProjectedStar {
    pub catalog_index: usize,
    pub xi_deg: f64,
    pub eta_deg: f64,
    pub g_mag: f64,
    pub source_id: u64,
}

pub(super) struct SolveContext<'a> {
    pub report: &'a Report,
    pub catalog: &'a Catalog,
    pub pool: &'a [ProjectedStar],
    pub seed: &'a SolveSeed,
    pub seed_frame: TangentFrame,
    pub options: &'a SolveOptions,
    pub search_radius_deg: f64,
    pub diag_px: f64,
    pub coarse_radius: f64,
}

#[derive(Clone, Copy)]
pub(super) struct InitialCandidate {
    pub score: f64,
    pub wcs: TanWcs,
    pub mirrored: bool,
}

pub(super) struct RefinedCandidate {
    pub score: f64,
    pub wcs: TanWcs,
    pub rms_px: f64,
    pub rms_arcsec: f64,
    pub matches: Vec<MatchedStar>,
}

fn validate_report(report: &Report) -> Result<(), CatalogError> {
    if report.width == 0 || report.height == 0 || report.width.max(report.height) > 65535 {
        return Err(CatalogError::InvalidInput {
            field: "report.dimensions",
            reason: format!(
                "invalid report dimensions {}x{}",
                report.width, report.height
            ),
        });
    }
    if report.stars.len() > MAX_STARS {
        return Err(CatalogError::InvalidInput {
            field: "report.stars",
            reason: format!(
                "star count {} exceeds MAX_STARS ({MAX_STARS})",
                report.stars.len()
            ),
        });
    }
    let w = report.width as f32;
    let h = report.height as f32;
    for s in &report.stars {
        if !s.x.is_finite()
            || !s.y.is_finite()
            || !(0.0..w).contains(&s.x)
            || !(0.0..h).contains(&s.y)
            || !s.flux.is_finite()
        {
            return Err(CatalogError::InvalidInput {
                field: "report.stars",
                reason: "detected star has non-finite or out-of-bounds coordinates".to_owned(),
            });
        }
    }
    Ok(())
}

fn select_projected_catalog(
    catalog: &Catalog,
    seed_center: SkyCoord,
    frame: &TangentFrame,
    search_radius_deg: f64,
    max_stars: usize,
    cancel: &AtomicBool,
) -> Result<Vec<ProjectedStar>, CatalogError> {
    let mut pool = Vec::new();
    for (i, star) in catalog.stars.iter().enumerate() {
        if i.is_multiple_of(2048) {
            check_cancel(cancel)?;
        }
        if seed_center.angular_separation_deg(star.sky) > search_radius_deg {
            continue;
        }
        let Some([xi_deg, eta_deg]) = frame.project(star.sky) else {
            continue;
        };
        pool.push(ProjectedStar {
            catalog_index: i,
            xi_deg,
            eta_deg,
            g_mag: star.phot_g_mean_mag,
            source_id: star.source_id,
        });
    }
    pool.sort_unstable_by(|a, b| {
        a.g_mag
            .total_cmp(&b.g_mag)
            .then_with(|| a.source_id.cmp(&b.source_id))
            .then_with(|| a.catalog_index.cmp(&b.catalog_index))
    });
    pool.truncate(max_stars);
    Ok(pool)
}

fn finalize_solution(mut best: RefinedCandidate) -> AstrometrySolution {
    best.matches.sort_unstable_by(|a, b| {
        a.phot_g_mean_mag
            .total_cmp(&b.phot_g_mean_mag)
            .then_with(|| a.source_id.cmp(&b.source_id))
    });

    let mut matched_labels: Vec<OverlayLabel> = best
        .matches
        .iter()
        .map(|m| {
            let (label, has_catalog_name) = match &m.name {
                Some(name) => (name.clone(), true),
                None => (format!("Gaia {}", m.source_id), false),
            };
            OverlayLabel {
                label,
                has_catalog_name,
                source_id: m.source_id,
                pixel: m.pixel,
                sky: m.sky,
                phot_g_mean_mag: m.phot_g_mean_mag,
                matched: true,
            }
        })
        .collect();
    matched_labels.sort_unstable_by(|a, b| {
        b.has_catalog_name
            .cmp(&a.has_catalog_name)
            .then_with(|| a.phot_g_mean_mag.total_cmp(&b.phot_g_mean_mag))
            .then_with(|| a.source_id.cmp(&b.source_id))
    });

    let matched_count = best.matches.len();
    let mirrored = best.wcs.is_mirrored();
    let pixel_scale_arcsec = best.wcs.pixel_scale_arcsec();
    let position_angle_deg = best.wcs.position_angle_deg();

    AstrometrySolution {
        wcs: best.wcs,
        rms_px: best.rms_px,
        rms_arcsec: best.rms_arcsec,
        matched_count,
        matches: best.matches,
        matched_labels,
        mirrored,
        pixel_scale_arcsec,
        position_angle_deg,
    }
}

pub(super) fn wcs_distinct(a: &TanWcs, b: &TanWcs, radius_px: f64) -> bool {
    if a.is_mirrored() != b.is_mirrored() {
        return true;
    }
    let w = f64::from(a.width);
    let h = f64::from(a.height);
    let scale = a.pixel_scale_deg().max(1.0e-9);
    let thresh_deg = radius_px * scale;
    [[0.0, 0.0], [w, 0.0], [0.0, h], [w, h]]
        .iter()
        .any(
            |&[x, y]| match (a.pixel_to_sky(x, y), b.pixel_to_sky(x, y)) {
                (Some(sa), Some(sb)) => sa.angular_separation_deg(sb) > thresh_deg,
                _ => true,
            },
        )
}

fn format_label(star: &CatalogStar) -> (String, bool) {
    match &star.name {
        Some(name) => (name.clone(), true),
        None => (format!("Gaia {}", star.source_id), false),
    }
}

#[inline]
pub(super) fn mul_2x2(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}
