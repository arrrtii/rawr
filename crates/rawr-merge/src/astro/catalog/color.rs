//! Stellar photometric color calibration in scene-linear Rec.2020.
//!
//! Computes robust per-channel scene-linear Rec.2020 gains from unsaturated
//! matched stars on a [`crate::LinearFrame`], using either:
//! - [`CalibrationMethod::GaiaBpRpApproximation`]: an offline broadband
//!   approximation mapping Gaia `BP - RP` to effective temperature via
//!   Mucciarelli, Bellazzini & Massari (2021, A&A 653, A90) and to CIE 1931 ->
//!   Linear Rec.2020 via the Kang et al. (2002) Planckian locus relative to a
//!   G2V solar white reference (`BP - RP = 0.82`, Casagrande & VandenBerg 2018).
//!   **This is explicitly not full SPCC** (it does not integrate continuous Gaia
//!   XP spectrophotometric spectra against camera QE and filter curves, nor
//!   correct interstellar reddening).
//! - [`CalibrationMethod::ExplicitReferenceRgb`]: direct calibration against
//!   per-star linear reference RGB values provided in the catalog CSV.

use super::photometry::{PhotometryOptions, PhotometrySummary, measure_matched_stars};
use super::solver::AstrometrySolution;
use super::{CatalogError, check_cancel};
use crate::astro::stars::Report;
use crate::{LinearFrame, rec2020_luminance};
use rawr_color::{SRGB_TO_REC2020, XYZ_D65_TO_REC2020};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::atomic::AtomicBool;
use tracing::debug;

/// Solar (G2V) Gaia `BP - RP` color index in magnitudes (Casagrande & VandenBerg 2018).
pub const SOLAR_G2V_BP_RP: f64 = 0.82;
/// Minimum Planckian locus temperature supported by Kang et al. (2002) in Kelvin.
const MIN_PLANCK_TEFF_K: f64 = 1667.0;
/// Maximum Planckian locus temperature supported by Kang et al. (2002) in Kelvin.
const MAX_PLANCK_TEFF_K: f64 = 25_000.0;
/// Sane range for solved per-channel multiplicative gains.
const MIN_GAIN: f64 = 0.05;
const MAX_GAIN: f64 = 20.0;

/// Working RGB color space of the returned gains and offsets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColorSpace {
    /// Unbounded scene-linear Rec.2020 RGB (native [`LinearFrame`] Astro format).
    LinearRec2020,
}

/// Color space of optional explicit reference RGB columns in the input CSV.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReferenceRgbSpace {
    /// Explicit CSV reference RGB columns are already linear Rec.2020 ratios.
    #[default]
    LinearRec2020,
    /// Explicit CSV reference RGB columns are linear sRGB ratios (converted via
    /// [`rawr_color::SRGB_TO_REC2020`] before calibration).
    LinearSrgb,
}

/// Neutral white-point convention used for [`CalibrationMethod::GaiaBpRpApproximation`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub enum WhiteReference {
    /// Solar-type G2V star (`BP - RP = 0.82` mag) renders neutral `[1, 1, 1]` in Rec.2020.
    #[default]
    G2vSolar,
    /// Strict CIE D65 Rec.2020 white point without shifting G2V to achromatic white.
    D65,
    /// Custom Gaia `BP - RP` color index mapped to neutral `[1, 1, 1]` (e.g., `0.96`
    /// for an average spiral-galaxy reference).
    CustomBpRp(f64),
}

/// Requested catalog color reference source.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColorReferenceMode {
    /// Prefer explicit reference RGB columns when enough measured stars carry them;
    /// otherwise fall back to the Gaia `BP - RP` broadband approximation.
    #[default]
    Auto,
    /// Force Gaia `BP - RP` broadband Planckian approximation.
    GaiaBpRpApproximation,
    /// Require explicit reference RGB columns from the catalog CSV.
    ExplicitReferenceRgb,
}

/// Actual color calibration method executed (explicitly distinguishes broadband
/// approximation from full spectrophotometric calibration).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CalibrationMethod {
    /// Offline broadband approximation from Gaia `BP - RP` -> empirical `T_eff` ->
    /// Planckian CIE 1931 -> Linear Rec.2020. Not full SPCC.
    GaiaBpRpApproximation,
    /// Direct calibration against explicit per-star reference RGB columns from the CSV.
    ExplicitReferenceRgb,
}

impl CalibrationMethod {
    /// Returns `false`: neither offline mode performs full Gaia XP spectral
    /// convolution against sensor QE and optical filter transmission curves.
    #[inline]
    pub const fn is_full_spcc(self) -> bool {
        false
    }
}

/// Normalization applied to the solved scene-linear Rec.2020 `[R, G, B]` gains.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum GainNormalization {
    /// Anchor green channel gain at `1.0` (`[g_r, 1.0, g_b]`, standard in PCC/SPCC).
    #[default]
    GreenUnity,
    /// Scale `[g_r, g_g, g_b]` so `rec2020_luminance(rgb_gains) == 1.0`.
    PreserveLuminance,
}

/// Options controlling stellar photometric color calibration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ColorCalibrationOptions {
    pub photometry: PhotometryOptions,
    pub reference_mode: ColorReferenceMode,
    pub reference_rgb_space: ReferenceRgbSpace,
    pub white_reference: WhiteReference,
    pub normalization: GainNormalization,
    /// Minimum Gaia `BP - RP` accepted in `GaiaBpRpApproximation` (default `-0.25`).
    pub min_bp_rp: f64,
    /// Maximum Gaia `BP - RP` accepted in `GaiaBpRpApproximation` (default `2.00`,
    /// excluding heavily reddened or strong-TiO M stars where blackbody fits degrade).
    pub max_bp_rp: f64,
    /// Minimum inlier calibration stars required after robust outlier rejection
    /// (default `5`, hard floor `3`).
    pub min_stars: usize,
    /// Sigma-clipping threshold in log-ratio space (default `2.5`).
    pub sigma_clip: f64,
}

impl Default for ColorCalibrationOptions {
    fn default() -> Self {
        Self {
            photometry: PhotometryOptions::default(),
            reference_mode: ColorReferenceMode::Auto,
            reference_rgb_space: ReferenceRgbSpace::LinearRec2020,
            white_reference: WhiteReference::G2vSolar,
            normalization: GainNormalization::GreenUnity,
            min_bp_rp: -0.25,
            max_bp_rp: 2.00,
            min_stars: 5,
            sigma_clip: 2.5,
        }
    }
}

impl ColorCalibrationOptions {
    fn validate(&self) -> Result<(), CatalogError> {
        self.photometry.validate()?;
        if !self.min_bp_rp.is_finite()
            || !self.max_bp_rp.is_finite()
            || self.min_bp_rp < -0.6
            || self.max_bp_rp > 4.0
            || self.max_bp_rp <= self.min_bp_rp
        {
            return Err(CatalogError::InvalidInput {
                field: "color.bp_rp_range",
                reason: "BP-RP range must be finite with -0.6 <= min < max <= 4.0".to_owned(),
            });
        }
        if let WhiteReference::CustomBpRp(c) = self.white_reference
            && (!c.is_finite() || !(-0.4..=3.0).contains(&c))
        {
            return Err(CatalogError::InvalidInput {
                field: "color.white_reference",
                reason: "custom white reference BP-RP must be finite and in [-0.4, 3.0]".to_owned(),
            });
        }
        if self.min_stars < 3 || self.min_stars > 1024 {
            return Err(CatalogError::InvalidInput {
                field: "color.min_stars",
                reason: "must be in 3..=1024".to_owned(),
            });
        }
        if !self.sigma_clip.is_finite() || !(1.5..=6.0).contains(&self.sigma_clip) {
            return Err(CatalogError::InvalidInput {
                field: "color.sigma_clip",
                reason: "must be finite and in [1.5, 6.0]".to_owned(),
            });
        }
        Ok(())
    }
}

/// Per-star photometric color diagnostic comparing measured and reference Rec.2020 ratios.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StarColorSample {
    pub source_id: u64,
    /// Measured linear Rec.2020 ratios `[R/G, B/G]`.
    pub measured_rg_bg: [f64; 2],
    /// Reference linear Rec.2020 ratios `[R/G, B/G]`.
    pub reference_rg_bg: [f64; 2],
    /// Minimum channel SNR used to weight the star.
    pub min_snr: f64,
    /// `true` when retained after robust sigma clipping.
    pub inlier: bool,
}

/// Solved scene-linear Rec.2020 stellar photometric color calibration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColorCalibration {
    /// Working color space of `rgb_gains`, `background_rgb`, and `background_offset`.
    pub color_space: ColorSpace,
    /// Actual calibration model used (`GaiaBpRpApproximation` vs `ExplicitReferenceRgb`).
    pub method: CalibrationMethod,
    /// Explicitly `false` for this offline broadband/table backend (distinguishes
    /// from full Gaia XP spectral convolution SPCC).
    pub is_full_spcc: bool,
    pub normalization: GainNormalization,
    /// White reference used when `method == CalibrationMethod::GaiaBpRpApproximation`.
    pub white_reference: Option<WhiteReference>,
    /// Multiplicative per-channel gains `[R, G, B]` for scene-linear Rec.2020 pixels.
    pub rgb_gains: [f32; 3],
    /// Pre-calibration median sky background `[R, G, B]` in scene-linear Rec.2020.
    pub background_rgb: [f32; 3],
    /// Optional additive linear Rec.2020 offset applied **after** `rgb_gains`
    /// (`out[c] = in[c] * rgb_gains[c] + background_offset[c]`) to neutralize sky
    /// background tint while preserving scaled sky luminance.
    pub background_offset: [f32; 3],
    /// Number of inlier calibration stars contributing to the final gains.
    pub stars_used: usize,
    /// Number of candidate stars rejected by robust log-ratio outlier clipping.
    pub stars_rejected_outliers: usize,
    /// Root-mean-square residual in natural-log channel ratios `[ln(R/G), ln(B/G)]`
    /// across retained inlier stars.
    pub rms_log_ratio: [f64; 2],
    pub photometry: PhotometrySummary,
    pub samples: Vec<StarColorSample>,
}

/// Estimates stellar effective temperature `T_eff` (Kelvin) from Gaia DR3 `BP - RP`
/// using the dwarf-star empirical relation of Mucciarelli, Bellazzini & Massari
/// (2021, A&A 653, A90, Table 1) at solar metallicity (`[Fe/H] = 0`).
///
/// Assumes zero interstellar reddening (`E(BP - RP) = 0`) and solar-metallicity
/// main-sequence stars; valid primarily across `BP - RP` in `[-0.4, 3.0]`.
pub fn estimate_teff_from_bp_rp(bp_rp: f64) -> Option<f64> {
    if !bp_rp.is_finite() || !(-0.6..=4.0).contains(&bp_rp) {
        return None;
    }
    const B0: f64 = 0.4929;
    const B1: f64 = 0.5092;
    const B2: f64 = -0.0353;
    let theta = B0 + B1 * bp_rp + B2 * bp_rp * bp_rp;
    if !theta.is_finite() || theta <= 0.15 {
        return None;
    }
    let teff = (5040.0 / theta).clamp(MIN_PLANCK_TEFF_K, MAX_PLANCK_TEFF_K);
    Some(teff)
}

/// Computes CIE 1931 2-degree chromaticity `(x, y)` on the Planckian blackbody
/// locus using the cubic spline approximation of Kang et al. (2002) for
/// `1667 K <= teff_k <= 25000 K`.
pub fn planck_xy_from_teff(teff_k: f64) -> Option<[f64; 2]> {
    if !teff_k.is_finite() || !(MIN_PLANCK_TEFF_K..=MAX_PLANCK_TEFF_K).contains(&teff_k) {
        return None;
    }
    let inv_t = 1000.0 / teff_k;
    let inv_t2 = inv_t * inv_t;
    let inv_t3 = inv_t2 * inv_t;

    let x = if teff_k <= 4000.0 {
        -0.266_123_9 * inv_t3 - 0.234_358_0 * inv_t2 + 0.877_695_6 * inv_t + 0.179_910
    } else {
        -3.025_846_9 * inv_t3 + 2.107_037_9 * inv_t2 + 0.222_634_7 * inv_t + 0.240_390
    };
    let x2 = x * x;
    let x3 = x2 * x;

    let y = if teff_k <= 2222.0 {
        -1.106_381_4 * x3 - 1.348_110_20 * x2 + 2.185_558_32 * x - 0.202_196_83
    } else if teff_k <= 4000.0 {
        -0.954_947_6 * x3 - 1.374_185_93 * x2 + 2.091_370_15 * x - 0.167_488_67
    } else {
        3.081_758_0 * x3 - 5.873_386_70 * x2 + 3.751_129_97 * x - 0.370_014_83
    };

    if x.is_finite() && y.is_finite() && y > 1.0e-6 {
        Some([x, y])
    } else {
        None
    }
}

/// Estimates target scene-linear Rec.2020 color ratios `[R/G, 1.0, B/G]` from a
/// star's Gaia `BP - RP` index under the chosen [`WhiteReference`].
///
/// This is a broadband blackbody approximation (not full SPCC).
pub fn reference_rec2020_from_bp_rp(
    bp_rp: f64,
    white_reference: WhiteReference,
) -> Option<[f32; 3]> {
    let star_rgb = raw_planck_rec2020(estimate_teff_from_bp_rp(bp_rp)?)?;
    let white_rgb = match white_reference {
        WhiteReference::G2vSolar => raw_planck_rec2020(estimate_teff_from_bp_rp(SOLAR_G2V_BP_RP)?)?,
        WhiteReference::D65 => [1.0, 1.0, 1.0],
        WhiteReference::CustomBpRp(c) => raw_planck_rec2020(estimate_teff_from_bp_rp(c)?)?,
    };
    let adapted = [
        star_rgb[0] / white_rgb[0],
        star_rgb[1] / white_rgb[1],
        star_rgb[2] / white_rgb[2],
    ];
    if adapted.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return None;
    }
    Some([
        (adapted[0] / adapted[1]) as f32,
        1.0,
        (adapted[2] / adapted[1]) as f32,
    ])
}

fn raw_planck_rec2020(teff_k: f64) -> Option<[f64; 3]> {
    let [x, y] = planck_xy_from_teff(teff_k)?;
    let xyz = [x / y, 1.0, (1.0 - x - y) / y];
    let rec = XYZ_D65_TO_REC2020.mul_vec([xyz[0] as f32, xyz[1] as f32, xyz[2] as f32]);
    let rgb = [f64::from(rec[0]), f64::from(rec[1]), f64::from(rec[2])];
    if rgb.iter().all(|&v| v.is_finite() && v > 1.0e-6) {
        Some(rgb)
    } else {
        None
    }
}

/// Computes robust scene-linear Rec.2020 stellar photometric color calibration
/// gains from unsaturated matched stars on `frame`.
pub fn calibrate_color(
    frame: &LinearFrame,
    report: &Report,
    solution: &AstrometrySolution,
    options: &ColorCalibrationOptions,
    cancel: &AtomicBool,
) -> Result<ColorCalibration, CatalogError> {
    check_cancel(cancel)?;
    options.validate()?;

    let photometry = measure_matched_stars(frame, report, solution, &options.photometry, cancel)?;
    if photometry.measurements.len() < options.min_stars {
        return Err(CatalogError::InsufficientStars {
            stage: "unsaturated star photometry",
            required: options.min_stars,
            actual: photometry.measurements.len(),
        });
    }

    let explicit_candidates =
        collect_explicit_candidates(&photometry, solution, options.reference_rgb_space);
    let bp_rp_candidates = collect_bp_rp_candidates(&photometry, solution, options);

    let (method, white_reference, candidates) = match options.reference_mode {
        ColorReferenceMode::ExplicitReferenceRgb => (
            CalibrationMethod::ExplicitReferenceRgb,
            None,
            explicit_candidates,
        ),
        ColorReferenceMode::GaiaBpRpApproximation => (
            CalibrationMethod::GaiaBpRpApproximation,
            Some(options.white_reference),
            bp_rp_candidates,
        ),
        ColorReferenceMode::Auto => {
            if explicit_candidates.len() >= options.min_stars {
                (
                    CalibrationMethod::ExplicitReferenceRgb,
                    None,
                    explicit_candidates,
                )
            } else {
                (
                    CalibrationMethod::GaiaBpRpApproximation,
                    Some(options.white_reference),
                    bp_rp_candidates,
                )
            }
        }
    };

    if candidates.len() < options.min_stars {
        return Err(CatalogError::InsufficientStars {
            stage: match method {
                CalibrationMethod::ExplicitReferenceRgb => "explicit reference RGB stars",
                CalibrationMethod::GaiaBpRpApproximation => "Gaia BP-RP reference stars",
            },
            required: options.min_stars,
            actual: candidates.len(),
        });
    }

    check_cancel(cancel)?;
    solve_log_gains(method, white_reference, candidates, photometry, options)
}

/// Applies solved scene-linear Rec.2020 color gains (and optional sky background
/// neutralization) in-place to a [`LinearFrame`].
pub fn apply_color_calibration(
    frame: &mut LinearFrame,
    calibration: &ColorCalibration,
    neutralize_background: bool,
    cancel: &AtomicBool,
) -> Result<(), CatalogError> {
    check_cancel(cancel)?;
    let expected = (frame.width as usize)
        .checked_mul(frame.height as usize)
        .ok_or_else(|| CatalogError::InvalidInput {
            field: "frame.dimensions",
            reason: "frame dimensions overflow pixel count".to_owned(),
        })?;
    if expected == 0 || frame.rgb.len() != expected {
        return Err(CatalogError::InvalidInput {
            field: "frame.rgb",
            reason: "frame buffer length does not match dimensions".to_owned(),
        });
    }
    if !calibration
        .rgb_gains
        .iter()
        .all(|&g| g.is_finite() && g > 0.0)
        || !calibration.background_offset.iter().all(|v| v.is_finite())
    {
        return Err(CatalogError::InvalidInput {
            field: "calibration",
            reason: "calibration gains or offsets are invalid".to_owned(),
        });
    }

    let gains = calibration.rgb_gains;
    let offset = if neutralize_background {
        calibration.background_offset
    } else {
        [0.0; 3]
    };
    let w = frame.width as usize;

    frame
        .rgb
        .par_chunks_mut(w)
        .try_for_each(|row| -> Result<(), CatalogError> {
            check_cancel(cancel)?;
            for px in row.iter_mut() {
                for c in 0..3 {
                    let v = px[c] * gains[c] + offset[c];
                    px[c] = if v.is_finite() { v } else { 0.0 };
                }
            }
            Ok(())
        })?;
    check_cancel(cancel)
}

struct ColorCandidate {
    source_id: u64,
    measured_rg_bg: [f64; 2],
    reference_rg_bg: [f64; 2],
    log_gain: [f64; 2],
    weight: f64,
}

fn collect_explicit_candidates(
    photometry: &PhotometrySummary,
    solution: &AstrometrySolution,
    space: ReferenceRgbSpace,
) -> Vec<ColorCandidate> {
    let mut out = Vec::new();
    for m in &photometry.measurements {
        let Some(ref_rgb) = solution.matches[m.match_index].reference_rgb else {
            continue;
        };
        let rec_rgb = match space {
            ReferenceRgbSpace::LinearRec2020 => ref_rgb,
            ReferenceRgbSpace::LinearSrgb => SRGB_TO_REC2020.mul_vec(ref_rgb),
        };
        if rec_rgb.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            continue;
        }
        if let Some(cand) = make_candidate(m, rec_rgb) {
            out.push(cand);
        }
    }
    out
}

fn collect_bp_rp_candidates(
    photometry: &PhotometrySummary,
    solution: &AstrometrySolution,
    options: &ColorCalibrationOptions,
) -> Vec<ColorCandidate> {
    let mut out = Vec::new();
    for m in &photometry.measurements {
        let Some(bp_rp) = solution.matches[m.match_index].bp_rp else {
            continue;
        };
        if !(options.min_bp_rp..=options.max_bp_rp).contains(&bp_rp) {
            continue;
        }
        let Some(rec_rgb) = reference_rec2020_from_bp_rp(bp_rp, options.white_reference) else {
            continue;
        };
        if let Some(cand) = make_candidate(m, rec_rgb) {
            out.push(cand);
        }
    }
    out
}

fn make_candidate(
    m: &super::photometry::MeasuredStarRgb,
    ref_rec2020: [f32; 3],
) -> Option<ColorCandidate> {
    let m_r = m.flux_rec2020[0] / m.flux_rec2020[1];
    let m_b = m.flux_rec2020[2] / m.flux_rec2020[1];
    let t_r = f64::from(ref_rec2020[0]) / f64::from(ref_rec2020[1]);
    let t_b = f64::from(ref_rec2020[2]) / f64::from(ref_rec2020[1]);
    if m_r <= 0.0 || m_b <= 0.0 || t_r <= 0.0 || t_b <= 0.0 {
        return None;
    }
    let lr = (t_r / m_r).ln();
    let lb = (t_b / m_b).ln();
    if !lr.is_finite() || !lb.is_finite() {
        return None;
    }
    let min_snr = m.snr[0].min(m.snr[1]).min(m.snr[2]);
    Some(ColorCandidate {
        source_id: m.source_id,
        measured_rg_bg: [m_r, m_b],
        reference_rg_bg: [t_r, t_b],
        log_gain: [lr, lb],
        weight: min_snr.clamp(1.0, 50.0),
    })
}

fn solve_log_gains(
    method: CalibrationMethod,
    white_reference: Option<WhiteReference>,
    candidates: Vec<ColorCandidate>,
    photometry: PhotometrySummary,
    options: &ColorCalibrationOptions,
) -> Result<ColorCalibration, CatalogError> {
    let mut lr_vals: Vec<f64> = candidates.iter().map(|c| c.log_gain[0]).collect();
    let mut lb_vals: Vec<f64> = candidates.iter().map(|c| c.log_gain[1]).collect();
    let med_r = median_f64(&mut lr_vals);
    let med_b = median_f64(&mut lb_vals);
    let sig_r = mad_f64(&candidates, 0, med_r);
    let sig_b = mad_f64(&candidates, 1, med_b);
    let cut_r = (options.sigma_clip * sig_r).max(0.08);
    let cut_b = (options.sigma_clip * sig_b).max(0.08);

    let mut inliers = vec![false; candidates.len()];
    let mut inlier_count = 0usize;
    for (i, c) in candidates.iter().enumerate() {
        if (c.log_gain[0] - med_r).abs() <= cut_r && (c.log_gain[1] - med_b).abs() <= cut_b {
            inliers[i] = true;
            inlier_count += 1;
        }
    }
    if inlier_count < options.min_stars {
        return Err(CatalogError::ColorCalibrationFailed {
            reason: format!(
                "only {inlier_count} stars survived outlier rejection (need at least {})",
                options.min_stars
            ),
        });
    }

    // Huber-weighted refinement in log-ratio space across retained inliers.
    let mut mu = [med_r, med_b];
    let delta = [sig_r.max(0.02) * 1.5, sig_b.max(0.02) * 1.5];
    for _ in 0..4 {
        let mut num = [0.0f64; 2];
        let mut den = [0.0f64; 2];
        for (i, c) in candidates.iter().enumerate() {
            if !inliers[i] {
                continue;
            }
            for ch in 0..2 {
                let r = (c.log_gain[ch] - mu[ch]).abs();
                let huber = if r <= delta[ch] { 1.0 } else { delta[ch] / r };
                let w = c.weight * huber;
                num[ch] += w * c.log_gain[ch];
                den[ch] += w;
            }
        }
        for ch in 0..2 {
            if den[ch] > 1.0e-12 {
                mu[ch] = num[ch] / den[ch];
            }
        }
    }

    let raw_r = mu[0].exp();
    let raw_b = mu[1].exp();
    if !raw_r.is_finite()
        || !raw_b.is_finite()
        || !(MIN_GAIN..=MAX_GAIN).contains(&raw_r)
        || !(MIN_GAIN..=MAX_GAIN).contains(&raw_b)
    {
        return Err(CatalogError::ColorCalibrationFailed {
            reason: format!(
                "solved Rec.2020 channel gains ({raw_r:.3}, 1.000, {raw_b:.3}) lie outside sane range [{MIN_GAIN}, {MAX_GAIN}]"
            ),
        });
    }

    let raw_gains = [raw_r as f32, 1.0f32, raw_b as f32];
    let rgb_gains = match options.normalization {
        GainNormalization::GreenUnity => raw_gains,
        GainNormalization::PreserveLuminance => {
            let luma = rec2020_luminance(raw_gains);
            if !luma.is_finite() || luma <= 1.0e-6 {
                return Err(CatalogError::ColorCalibrationFailed {
                    reason: "invalid Rec.2020 gain luminance normalization".to_owned(),
                });
            }
            raw_gains.map(|g| g / luma)
        }
    };

    let mut sq_err = [0.0f64; 2];
    let mut samples = Vec::with_capacity(candidates.len());
    for (i, c) in candidates.iter().enumerate() {
        if inliers[i] {
            sq_err[0] += (c.log_gain[0] - mu[0]).powi(2);
            sq_err[1] += (c.log_gain[1] - mu[1]).powi(2);
        }
        samples.push(StarColorSample {
            source_id: c.source_id,
            measured_rg_bg: c.measured_rg_bg,
            reference_rg_bg: c.reference_rg_bg,
            min_snr: c.weight,
            inlier: inliers[i],
        });
    }
    let rms_log_ratio = [
        (sq_err[0] / inlier_count as f64).sqrt(),
        (sq_err[1] / inlier_count as f64).sqrt(),
    ];

    let background_rgb = photometry.median_background_rec2020;
    let bg_scaled = [
        background_rgb[0] * rgb_gains[0],
        background_rgb[1] * rgb_gains[1],
        background_rgb[2] * rgb_gains[2],
    ];
    let bg_target = rec2020_luminance(bg_scaled);
    let background_offset = [
        bg_target - bg_scaled[0],
        bg_target - bg_scaled[1],
        bg_target - bg_scaled[2],
    ];

    let stars_rejected_outliers = candidates.len() - inlier_count;
    debug!(
        ?method,
        gains = ?rgb_gains,
        stars_used = inlier_count,
        outliers = stars_rejected_outliers,
        "computed scene-linear Rec.2020 stellar photometric color calibration"
    );

    Ok(ColorCalibration {
        color_space: ColorSpace::LinearRec2020,
        method,
        is_full_spcc: method.is_full_spcc(),
        normalization: options.normalization,
        white_reference,
        rgb_gains,
        background_rgb,
        background_offset,
        stars_used: inlier_count,
        stars_rejected_outliers,
        rms_log_ratio,
        photometry,
        samples,
    })
}

fn mad_f64(candidates: &[ColorCandidate], ch: usize, med: f64) -> f64 {
    let mut dev: Vec<f64> = candidates
        .iter()
        .map(|c| (c.log_gain[ch] - med).abs())
        .collect();
    median_f64(&mut dev) * 1.4826
}

fn median_f64(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mid = values.len() / 2;
    *values.select_nth_unstable_by(mid, f64::total_cmp).1
}
