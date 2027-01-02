//! Robust unsaturated aperture RGB photometry on scene-linear Rec.2020 frames.
//!
//! Measures sky-subtracted per-channel stellar flux for astrometrically matched
//! stars while rejecting saturated/flat-topped cores, border-clipped apertures,
//! blended neighbor stars, and low-SNR detections.

use super::solver::AstrometrySolution;
use super::{CatalogError, check_cancel};
use crate::LinearFrame;
use crate::astro::stars::Report;
use serde::{Deserialize, Serialize};
use std::sync::atomic::AtomicBool;

/// Configuration for stellar aperture RGB photometry on a [`LinearFrame`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PhotometryOptions {
    /// Aperture radius expressed as a multiple of each star's FWHM (default `1.5`).
    pub aperture_fwhm_multiplier: f64,
    /// Minimum circular aperture radius in pixels (default `2.5`).
    pub min_aperture_px: f64,
    /// Maximum circular aperture radius in pixels (default `14.0`).
    pub max_aperture_px: f64,
    /// Extra clearance in pixels beyond `aperture_radius` required to have no
    /// neighboring detected star (default `4.5`).
    pub neighbor_margin_px: f64,
    /// Optional linear channel ceiling above which any aperture pixel is flagged
    /// saturated (default `Some(0.90)` for standard `[0, 1]` linear white point;
    /// set higher or `None` for unclipped HDR stacks while retaining flat-top detection).
    pub saturation_threshold: Option<f32>,
    /// Minimum per-channel aperture signal-to-noise ratio required across R, G, and B
    /// (default `8.0`).
    pub min_channel_snr: f64,
    /// Maximum star PSF elongation (major/minor axis ratio from `stars::Report`)
    /// accepted for color calibration, rejecting unresolved double stars and trails
    /// (default `1.45`).
    pub max_elongation: f32,
}

impl Default for PhotometryOptions {
    fn default() -> Self {
        Self {
            aperture_fwhm_multiplier: 1.5,
            min_aperture_px: 2.5,
            max_aperture_px: 14.0,
            neighbor_margin_px: 4.5,
            saturation_threshold: Some(0.90),
            min_channel_snr: 8.0,
            max_elongation: 1.45,
        }
    }
}

impl PhotometryOptions {
    pub(crate) fn validate(&self) -> Result<(), CatalogError> {
        if !self.aperture_fwhm_multiplier.is_finite()
            || !(0.5..=6.0).contains(&self.aperture_fwhm_multiplier)
        {
            return Err(CatalogError::InvalidInput {
                field: "photometry.aperture_fwhm_multiplier",
                reason: "must be finite and in [0.5, 6.0]".to_owned(),
            });
        }
        if !self.min_aperture_px.is_finite()
            || !self.max_aperture_px.is_finite()
            || self.min_aperture_px < 1.0
            || self.max_aperture_px < self.min_aperture_px
            || self.max_aperture_px > 32.0
        {
            return Err(CatalogError::InvalidInput {
                field: "photometry.aperture_radius",
                reason: "aperture bounds must be finite with 1.0 <= min <= max <= 32.0".to_owned(),
            });
        }
        if !self.neighbor_margin_px.is_finite() || !(0.0..=32.0).contains(&self.neighbor_margin_px)
        {
            return Err(CatalogError::InvalidInput {
                field: "photometry.neighbor_margin_px",
                reason: "must be finite and in [0.0, 32.0]".to_owned(),
            });
        }
        if let Some(sat) = self.saturation_threshold
            && (!sat.is_finite() || sat <= 0.0)
        {
            return Err(CatalogError::InvalidInput {
                field: "photometry.saturation_threshold",
                reason: "saturation threshold must be finite and positive".to_owned(),
            });
        }
        if !self.min_channel_snr.is_finite() || !(1.0..=1.0e4).contains(&self.min_channel_snr) {
            return Err(CatalogError::InvalidInput {
                field: "photometry.min_channel_snr",
                reason: "must be finite and in [1.0, 10000.0]".to_owned(),
            });
        }
        if !self.max_elongation.is_finite() || !(1.05..=5.0).contains(&self.max_elongation) {
            return Err(CatalogError::InvalidInput {
                field: "photometry.max_elongation",
                reason: "must be finite and in [1.05, 5.0]".to_owned(),
            });
        }
        Ok(())
    }
}

/// Reason a matched star was excluded from RGB aperture photometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StarRejectionReason {
    NearBorder,
    Crowded,
    Elongated,
    Saturated,
    NonFiniteSample,
    LowSnr,
}

/// Sky-subtracted linear Rec.2020 aperture photometry for a single matched star.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MeasuredStarRgb {
    /// Index into [`AstrometrySolution::matches`].
    pub match_index: usize,
    pub source_id: u64,
    /// Sky-subtracted integrated flux `[R, G, B]` in scene-linear Rec.2020.
    pub flux_rec2020: [f64; 3],
    /// Peak aperture pixel value `[R, G, B]` in scene-linear Rec.2020.
    pub peak_rec2020: [f32; 3],
    /// Robust local sky annulus estimate `[R, G, B]` in scene-linear Rec.2020.
    pub background_rec2020: [f32; 3],
    /// Estimated aperture SNR `[R, G, B]`.
    pub snr: [f64; 3],
    pub aperture_radius_px: f64,
}

/// Aggregated photometry output and per-reason rejection tallies.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhotometrySummary {
    pub measurements: Vec<MeasuredStarRgb>,
    pub total_matched: usize,
    pub rejected_border: usize,
    pub rejected_crowded: usize,
    pub rejected_elongated: usize,
    pub rejected_saturated: usize,
    pub rejected_non_finite: usize,
    pub rejected_low_snr: usize,
    /// Robust frame sky background `[R, G, B]` in scene-linear Rec.2020 derived from
    /// valid local sky annuli (or strided frame median if too few annuli survived).
    pub median_background_rec2020: [f32; 3],
}

/// Measures unsaturated, isolated, sky-subtracted linear Rec.2020 RGB fluxes for
/// every matched star in `solution`.
pub fn measure_matched_stars(
    frame: &LinearFrame,
    report: &Report,
    solution: &AstrometrySolution,
    options: &PhotometryOptions,
    cancel: &AtomicBool,
) -> Result<PhotometrySummary, CatalogError> {
    check_cancel(cancel)?;
    options.validate()?;
    validate_frame_geometry(frame, report, solution)?;

    let mut summary = PhotometrySummary {
        measurements: Vec::new(),
        total_matched: solution.matches.len(),
        rejected_border: 0,
        rejected_crowded: 0,
        rejected_elongated: 0,
        rejected_saturated: 0,
        rejected_non_finite: 0,
        rejected_low_snr: 0,
        median_background_rec2020: [0.0; 3],
    };

    let mut bg_samples = [Vec::new(), Vec::new(), Vec::new()];

    for (match_index, matched) in solution.matches.iter().enumerate() {
        if match_index.is_multiple_of(32) {
            check_cancel(cancel)?;
        }
        let Some(det) = report.stars.get(matched.detected_index) else {
            return Err(CatalogError::InvalidInput {
                field: "solution.matches",
                reason: "matched detected_index is out of range for report.stars".to_owned(),
            });
        };
        let fwhm = f64::from(det.fwhm).clamp(1.5, 12.0);
        let r_ap = (options.aperture_fwhm_multiplier * fwhm)
            .clamp(options.min_aperture_px, options.max_aperture_px);
        let x = matched.pixel[0];
        let y = matched.pixel[1];

        if is_crowded(report, matched.detected_index, x, y, r_ap, options) {
            summary.rejected_crowded += 1;
            continue;
        }
        if !det.elongation.is_finite() || det.elongation > options.max_elongation {
            summary.rejected_elongated += 1;
            continue;
        }

        match measure_single_star(frame, x, y, fwhm, r_ap, options) {
            Ok(mut m) => {
                m.match_index = match_index;
                m.source_id = matched.source_id;
                for c in 0..3 {
                    bg_samples[c].push(m.background_rec2020[c]);
                }
                summary.measurements.push(m);
            }
            Err(StarRejectionReason::NearBorder) => summary.rejected_border += 1,
            Err(StarRejectionReason::Crowded) => summary.rejected_crowded += 1,
            Err(StarRejectionReason::Elongated) => summary.rejected_elongated += 1,
            Err(StarRejectionReason::Saturated) => summary.rejected_saturated += 1,
            Err(StarRejectionReason::NonFiniteSample) => summary.rejected_non_finite += 1,
            Err(StarRejectionReason::LowSnr) => summary.rejected_low_snr += 1,
        }
    }

    check_cancel(cancel)?;
    summary.median_background_rec2020 = if bg_samples[0].len() >= 3 {
        [
            median_f32(&mut bg_samples[0]),
            median_f32(&mut bg_samples[1]),
            median_f32(&mut bg_samples[2]),
        ]
    } else {
        estimate_frame_background(frame)
    };

    Ok(summary)
}

fn validate_frame_geometry(
    frame: &LinearFrame,
    report: &Report,
    solution: &AstrometrySolution,
) -> Result<(), CatalogError> {
    let expected = (frame.width as usize)
        .checked_mul(frame.height as usize)
        .ok_or_else(|| CatalogError::InvalidInput {
            field: "frame.dimensions",
            reason: "frame dimensions overflow pixel count".to_owned(),
        })?;
    if expected == 0 || frame.rgb.len() != expected {
        return Err(CatalogError::InvalidInput {
            field: "frame.rgb",
            reason: format!(
                "frame buffer length {} does not match {}x{}",
                frame.rgb.len(),
                frame.width,
                frame.height
            ),
        });
    }
    if frame.width != report.width || frame.height != report.height {
        return Err(CatalogError::InvalidInput {
            field: "report.dimensions",
            reason: format!(
                "report dimensions {}x{} do not match frame {}x{}",
                report.width, report.height, frame.width, frame.height
            ),
        });
    }
    if frame.width != solution.wcs.width || frame.height != solution.wcs.height {
        return Err(CatalogError::InvalidInput {
            field: "solution.wcs",
            reason: format!(
                "WCS dimensions {}x{} do not match frame {}x{}",
                solution.wcs.width, solution.wcs.height, frame.width, frame.height
            ),
        });
    }
    Ok(())
}

fn is_crowded(
    report: &Report,
    self_index: usize,
    x: f64,
    y: f64,
    r_ap: f64,
    options: &PhotometryOptions,
) -> bool {
    let clearance = r_ap + options.neighbor_margin_px;
    let clearance_sq = clearance * clearance;
    for (idx, other) in report.stars.iter().enumerate() {
        if idx == self_index {
            continue;
        }
        let dx = f64::from(other.x) - x;
        if dx.abs() >= clearance {
            continue;
        }
        let dy = f64::from(other.y) - y;
        if dx * dx + dy * dy < clearance_sq {
            return true;
        }
    }
    false
}

fn measure_single_star(
    frame: &LinearFrame,
    x: f64,
    y: f64,
    fwhm: f64,
    r_ap: f64,
    options: &PhotometryOptions,
) -> Result<MeasuredStarRgb, StarRejectionReason> {
    let w = frame.width as i32;
    let h = frame.height as i32;
    let margin = r_ap + 1.0;
    if !x.is_finite()
        || !y.is_finite()
        || x < margin
        || y < margin
        || x > f64::from(w - 1) - margin
        || y > f64::from(h - 1) - margin
    {
        return Err(StarRejectionReason::NearBorder);
    }

    let r_in = (r_ap + 2.0).max(r_ap * 1.45);
    let r_out = (r_in + 4.0).max(r_in + fwhm * 1.5).min(32.0);
    let x_min = (x - r_out).floor().max(0.0) as i32;
    let x_max = (x + r_out).ceil().min(f64::from(w - 1)) as i32;
    let y_min = (y - r_out).floor().max(0.0) as i32;
    let y_max = (y + r_out).ceil().min(f64::from(h - 1)) as i32;

    let mut annulus = [Vec::new(), Vec::new(), Vec::new()];
    let mut ap_pixels: Vec<([f32; 3], f64)> = Vec::new();
    let mut peak = [f32::NEG_INFINITY; 3];

    let r_ap_outer = r_ap + 0.5;
    let r_ap_outer_sq = r_ap_outer * r_ap_outer;
    let r_in_sq = r_in * r_in;
    let r_out_sq = r_out * r_out;

    for py in y_min..=y_max {
        let dy = f64::from(py) - y;
        let row_base = (py as usize) * (frame.width as usize);
        for px in x_min..=x_max {
            let dx = f64::from(px) - x;
            let r2 = dx * dx + dy * dy;
            if r2 <= r_ap_outer_sq {
                let rgb = frame.rgb[row_base + (px as usize)];
                if !rgb.iter().all(|v| v.is_finite()) {
                    return Err(StarRejectionReason::NonFiniteSample);
                }
                if let Some(sat) = options.saturation_threshold
                    && rgb.iter().any(|&v| v >= sat)
                {
                    return Err(StarRejectionReason::Saturated);
                }
                for c in 0..3 {
                    peak[c] = peak[c].max(rgb[c]);
                }
                let weight = (r_ap_outer - r2.sqrt()).clamp(0.0, 1.0);
                if weight > 0.0 {
                    ap_pixels.push((rgb, weight));
                }
            } else if r2 >= r_in_sq && r2 <= r_out_sq {
                let rgb = frame.rgb[row_base + (px as usize)];
                if rgb.iter().all(|v| v.is_finite()) {
                    for c in 0..3 {
                        annulus[c].push(rgb[c]);
                    }
                }
            }
        }
    }

    let n_sky = annulus[0].len();
    if n_sky < 16 || ap_pixels.is_empty() {
        return Err(StarRejectionReason::NearBorder);
    }

    let mut bg = [0.0f32; 3];
    let mut sigma = [0.0f64; 3];
    for c in 0..3 {
        let (m, s) = sigma_clipped_stats(&mut annulus[c]);
        bg[c] = m;
        sigma[c] = s;
    }

    // Geometric flat-top saturation detector: on a 2D square grid, at most 4 pixels can
    // sit equidistant from any star center, so >= 5 pixels tied at the peak indicates clipping.
    for c in 0..3 {
        let peak_above_sky = f64::from(peak[c]) - f64::from(bg[c]);
        if peak[c] > 0.0 && peak_above_sky > 5.0 * sigma[c].max(1.0e-6) {
            let plateau_floor = peak[c] * (1.0 - 1.0e-4);
            let tied = ap_pixels
                .iter()
                .filter(|&&(rgb, _)| rgb[c] >= plateau_floor)
                .count();
            if tied >= 5 {
                return Err(StarRejectionReason::Saturated);
            }
        }
    }

    let mut flux = [0.0f64; 3];
    let mut area = 0.0f64;
    for &(rgb, w_px) in &ap_pixels {
        area += w_px;
        for c in 0..3 {
            flux[c] += w_px * (f64::from(rgb[c]) - f64::from(bg[c]));
        }
    }
    if area <= 0.0 || flux.iter().any(|&f| !f.is_finite() || f <= 0.0) {
        return Err(StarRejectionReason::LowSnr);
    }

    let mut snr = [0.0f64; 3];
    let noise_factor = (area * (1.0 + area / n_sky as f64)).sqrt();
    for c in 0..3 {
        let err = sigma[c] * noise_factor;
        snr[c] = if err > 1.0e-12 {
            (flux[c] / err).min(1.0e4)
        } else if flux[c] > 1.0e-7 {
            1.0e4
        } else {
            0.0
        };
        if snr[c] < options.min_channel_snr {
            return Err(StarRejectionReason::LowSnr);
        }
    }

    Ok(MeasuredStarRgb {
        match_index: 0,
        source_id: 0,
        flux_rec2020: flux,
        peak_rec2020: peak,
        background_rec2020: bg,
        snr,
        aperture_radius_px: r_ap,
    })
}

fn sigma_clipped_stats(values: &mut [f32]) -> (f32, f64) {
    let mut med = median_f32(values);
    let mut dev = vec![0.0f32; values.len()];
    for (d, &v) in dev.iter_mut().zip(values.iter()) {
        *d = (v - med).abs();
    }
    let mut sigma = f64::from(median_f32(&mut dev)) * 1.4826;
    if sigma <= 1.0e-12 {
        return (med, 0.0);
    }

    let mut sum = 0.0f64;
    let mut count = 0usize;
    let lo = f64::from(med) - 2.5 * sigma;
    let hi = f64::from(med) + 2.5 * sigma;
    for &v in values.iter() {
        let vf = f64::from(v);
        if vf >= lo && vf <= hi {
            sum += vf;
            count += 1;
        }
    }
    if count >= 8 {
        med = (sum / count as f64) as f32;
        let mut var_sum = 0.0f64;
        for &v in values.iter() {
            let vf = f64::from(v);
            if vf >= lo && vf <= hi {
                let d = vf - f64::from(med);
                var_sum += d * d;
            }
        }
        sigma = (var_sum / (count - 1) as f64).sqrt();
    }
    (med, sigma)
}

fn estimate_frame_background(frame: &LinearFrame) -> [f32; 3] {
    let stride = (frame.rgb.len() / 4096).max(1);
    let mut ch = [Vec::new(), Vec::new(), Vec::new()];
    for px in frame.rgb.iter().step_by(stride) {
        if px.iter().all(|v| v.is_finite()) {
            for c in 0..3 {
                ch[c].push(px[c]);
            }
        }
    }
    [
        median_f32(&mut ch[0]),
        median_f32(&mut ch[1]),
        median_f32(&mut ch[2]),
    ]
}

fn median_f32(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mid = values.len() / 2;
    *values.select_nth_unstable_by(mid, f32::total_cmp).1
}
