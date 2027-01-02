//! Photometric frame normalization and relative quality weighting for Astro stacking.
//!
//! Computes a linear per-frame photometric transform `output = gain * input + offset`
//! and a bounded relative stacking weight (`reference = 1.0`) from paired linear
//! previews, full-resolution star reports, an optional similarity alignment, and an
//! optional stationary sky mask.

#[cfg(test)]
mod tests;

use super::stars::{Alignment, MAX_STARS, Report, Star};
use crate::LinearFrame;
use rawr_color::REC2020_TO_XYZ_D65;
use std::sync::atomic::{AtomicBool, Ordering};
use thiserror::Error;
use tracing::debug;

const MAX_DIMENSION: u32 = 65_535;
const MAX_PIXELS: usize = 160_000_000;
const SKY_THRESHOLD: u8 = 128;
const GRID: usize = 64;
const MAX_SAMPLES: usize = GRID * GRID;
const MIN_PAIRED_SAMPLES: usize = 16;
const MIN_DENSE_SKY_SAMPLES: usize = 64;

const MIN_GAIN: f32 = 0.1;
const MAX_GAIN: f32 = 10.0;
const MIN_WEIGHT: f32 = 0.05;
const MAX_WEIGHT: f32 = 4.0;
const MAD_TO_SIGMA: f32 = 1.482_602_2;
/// `Phi^-1(0.75) * sqrt(6)` for central second-difference noise estimation.
const SECOND_DIFF_TO_SIGMA: f32 = 1.652_15;
const TUKEY_C: f32 = 4.685;
const NOISE_EPSILON: f32 = 1e-10;

/// Inputs describing one exposure for photometric normalization and weighting.
///
/// `image` is a small linear preview (possibly reduced, sharing dimensions with
/// the paired preview), while `report` holds full-resolution star and sky
/// statistics from [`super::stars::inspect`].
#[derive(Clone, Copy, Debug)]
pub struct Input<'a> {
    pub image: &'a LinearFrame,
    pub report: &'a Report,
}

/// Linear photometric transform and relative stacking weight for a donor frame.
///
/// Normalized pixels follow `output[c] = gain * input[c] + offset[c]`.
/// `weight` is relative to the reference exposure (`1.0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Correction {
    pub gain: f32,
    pub offset: [f32; 3],
    pub weight: f32,
}

impl Correction {
    /// Identity photometric transform with reference weight (`1.0`).
    pub const IDENTITY: Self = Self {
        gain: 1.0,
        offset: [0.0; 3],
        weight: 1.0,
    };

    /// Applies `gain * rgb + offset` per channel without clipping negative values.
    #[inline]
    pub fn apply(self, rgb: [f32; 3]) -> [f32; 3] {
        [
            self.gain * rgb[0] + self.offset[0],
            self.gain * rgb[1] + self.offset[1],
            self.gain * rgb[2] + self.offset[2],
        ]
    }
}

impl Default for Correction {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// Errors returned by [`estimate`].
#[derive(Debug, Clone, PartialEq, Error)]
pub enum Error {
    #[error("astro normalization cancelled")]
    Cancelled,
    #[error("invalid or oversized {role} preview dimensions ({width}x{height})")]
    InvalidDimensions {
        role: &'static str,
        width: u32,
        height: u32,
    },
    #[error("invalid {role} pixel buffer length: expected {expected} pixels, got {actual}")]
    InvalidPixelBuffer {
        role: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error(
        "donor preview dimensions ({donor_w}x{donor_h}) do not match reference ({ref_w}x{ref_h})"
    )]
    DimensionMismatch {
        ref_w: u32,
        ref_h: u32,
        donor_w: u32,
        donor_h: u32,
    },
    #[error("invalid {role} report dimensions ({width}x{height})")]
    InvalidReport {
        role: &'static str,
        width: u32,
        height: u32,
    },
    #[error("invalid sky mask length: expected empty or {expected} bytes, got {actual}")]
    InvalidSkyMask { expected: usize, actual: usize },
    #[error("invalid alignment transform")]
    InvalidAlignment,
}

/// Estimates a photometric normalization [`Correction`] and relative stacking weight
/// mapping `donor` onto `reference`.
///
/// - `reference.image` and `donor.image` must share identical preview dimensions.
/// - `reference.report`, `donor.report`, and `alignment` (if present) use full
///   original pixel coordinates; `alignment` maps reference coordinates to donor
///   coordinates via [`Alignment::map`].
/// - `sky` is either empty (entire frame is sky) or a preview-sized alpha buffer
///   (`0..=255`, sky `>= 128`) in stationary camera coordinates shared by both frames.
pub fn estimate(
    reference: Input<'_>,
    donor: Input<'_>,
    alignment: Option<&Alignment>,
    sky: &[u8],
    stop: &AtomicBool,
) -> Result<Correction, Error> {
    check(stop)?;
    let (w, h) = validate_inputs(reference, donor, alignment, sky)?;
    let map = CoordMap::new(w, h, reference.report, donor.report, alignment);

    let stars = estimate_star_gain(reference.report, donor.report, &map, sky, stop)?;
    let sky_stats = sample_sky_stats(reference.image, donor.image, &map, sky, stars.gain, stop)?;

    // If a sky mask excludes every pixel in the frame, return a safe identity correction.
    if !sky.is_empty() && sky_stats.ref_bg[0].is_empty() && sky_stats.donor_bg[0].is_empty() {
        check(stop)?;
        return Ok(Correction::IDENTITY);
    }

    let offset = compute_offset(&sky_stats, stars.gain);
    let weight = compute_weight(WeightInputs {
        reference: reference.report,
        donor: donor.report,
        alignment,
        scale: map.scale,
        gain: stars.gain,
        has_sky_mask: !sky.is_empty(),
        sky_stats: &sky_stats,
        star_summary: &stars,
    });
    check(stop)?;

    let correction = Correction {
        gain: sanitize_bounded(stars.gain, MIN_GAIN, MAX_GAIN, 1.0),
        offset: offset.map(|v| if v.is_finite() { v } else { 0.0 }),
        weight: sanitize_bounded(weight, MIN_WEIGHT, MAX_WEIGHT, 1.0),
    };
    debug!(
        gain = correction.gain,
        offset = ?correction.offset,
        weight = correction.weight,
        matched_stars = stars.matched,
        paired_sky = sky_stats.paired.len(),
        "estimated astro frame normalization"
    );
    Ok(correction)
}

#[inline]
fn check(stop: &AtomicBool) -> Result<(), Error> {
    if stop.load(Ordering::Acquire) {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}

fn validate_frame(frame: &LinearFrame, role: &'static str) -> Result<(usize, usize), Error> {
    let (w, h) = (frame.width, frame.height);
    let invalid = || Error::InvalidDimensions {
        role,
        width: w,
        height: h,
    };
    if w == 0 || h == 0 || w > MAX_DIMENSION || h > MAX_DIMENSION {
        return Err(invalid());
    }
    let (width, height) = (w as usize, h as usize);
    let expected = width.checked_mul(height).ok_or_else(invalid)?;
    if expected > MAX_PIXELS {
        return Err(invalid());
    }
    if frame.rgb.len() != expected {
        return Err(Error::InvalidPixelBuffer {
            role,
            expected,
            actual: frame.rgb.len(),
        });
    }
    Ok((width, height))
}

fn validate_inputs(
    reference: Input<'_>,
    donor: Input<'_>,
    alignment: Option<&Alignment>,
    sky: &[u8],
) -> Result<(usize, usize), Error> {
    let (rw, rh) = validate_frame(reference.image, "reference")?;
    let (dw, dh) = validate_frame(donor.image, "donor")?;
    if (rw, rh) != (dw, dh) {
        return Err(Error::DimensionMismatch {
            ref_w: reference.image.width,
            ref_h: reference.image.height,
            donor_w: donor.image.width,
            donor_h: donor.image.height,
        });
    }
    for (report, role) in [(reference.report, "reference"), (donor.report, "donor")] {
        if report.width == 0
            || report.height == 0
            || report.width > MAX_DIMENSION
            || report.height > MAX_DIMENSION
        {
            return Err(Error::InvalidReport {
                role,
                width: report.width,
                height: report.height,
            });
        }
    }
    let expected = rw * rh;
    if !sky.is_empty() && sky.len() != expected {
        return Err(Error::InvalidSkyMask {
            expected,
            actual: sky.len(),
        });
    }
    if let Some(a) = alignment {
        let area = a.a * a.a + a.b * a.b;
        if ![a.a, a.b, a.dx, a.dy, area].into_iter().all(f32::is_finite)
            || !(1e-8..1e8).contains(&area)
        {
            return Err(Error::InvalidAlignment);
        }
    }
    Ok((rw, rh))
}

#[derive(Clone, Copy)]
struct CoordMap {
    w: usize,
    h: usize,
    ref_orig: [f32; 2],
    donor_orig: [f32; 2],
    alignment: Option<Alignment>,
    scale: f32,
    area_scale: f32,
}

impl CoordMap {
    fn new(
        w: usize,
        h: usize,
        reference: &Report,
        donor: &Report,
        alignment: Option<&Alignment>,
    ) -> Self {
        let ref_orig = [reference.width as f32, reference.height as f32];
        let donor_orig = [donor.width as f32, donor.height as f32];
        let area_scale = alignment
            .map(|a| a.a * a.a + a.b * a.b)
            .unwrap_or_else(|| (donor_orig[0] / ref_orig[0]) * (donor_orig[1] / ref_orig[1]))
            .max(1e-8);
        Self {
            w,
            h,
            ref_orig,
            donor_orig,
            alignment: alignment.copied(),
            scale: area_scale.sqrt(),
            area_scale,
        }
    }

    #[inline]
    fn ref_orig_to_donor_orig(&self, x: f32, y: f32) -> [f32; 2] {
        if let Some(a) = self.alignment {
            a.map(x, y)
        } else {
            [
                (x + 0.5) * (self.donor_orig[0] / self.ref_orig[0]) - 0.5,
                (y + 0.5) * (self.donor_orig[1] / self.ref_orig[1]) - 0.5,
            ]
        }
    }

    #[inline]
    fn ref_preview_to_donor_preview(&self, x: usize, y: usize) -> [f32; 2] {
        let Some(a) = self.alignment else {
            return [x as f32, y as f32];
        };
        let (wf, hf) = (self.w as f32, self.h as f32);
        let ox = (x as f32 + 0.5) * (self.ref_orig[0] / wf) - 0.5;
        let oy = (y as f32 + 0.5) * (self.ref_orig[1] / hf) - 0.5;
        let [du, dv] = a.map(ox, oy);
        [
            (du + 0.5) * (wf / self.donor_orig[0]) - 0.5,
            (dv + 0.5) * (hf / self.donor_orig[1]) - 0.5,
        ]
    }

    #[inline]
    fn is_sky_orig(&self, x: f32, y: f32, orig: [f32; 2], sky: &[u8]) -> bool {
        if sky.is_empty() {
            return true;
        }
        let px = (x + 0.5) * (self.w as f32 / orig[0]) - 0.5;
        let py = (y + 0.5) * (self.h as f32 / orig[1]) - 0.5;
        let ix = px.round().clamp(0.0, (self.w - 1) as f32) as usize;
        let iy = py.round().clamp(0.0, (self.h - 1) as f32) as usize;
        sky[iy * self.w + ix] >= SKY_THRESHOLD
    }

    #[inline]
    fn is_sky_bilinear(&self, u: f32, v: f32, sky: &[u8]) -> bool {
        if !(u.is_finite()
            && v.is_finite()
            && u >= 0.0
            && v >= 0.0
            && u <= (self.w - 1) as f32
            && v <= (self.h - 1) as f32)
        {
            return false;
        }
        if sky.is_empty() {
            return true;
        }
        let (x0, y0) = (u.floor() as usize, v.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(self.w - 1), (y0 + 1).min(self.h - 1));
        sky[y0 * self.w + x0] >= SKY_THRESHOLD
            && sky[y0 * self.w + x1] >= SKY_THRESHOLD
            && sky[y1 * self.w + x0] >= SKY_THRESHOLD
            && sky[y1 * self.w + x1] >= SKY_THRESHOLD
    }
}

struct StarSummary {
    gain: f32,
    matched: usize,
    ref_sky_stars: usize,
    donor_sky_stars: usize,
}

fn filter_sky_stars(report: &Report, map: &CoordMap, orig: [f32; 2], sky: &[u8]) -> Vec<Star> {
    let mut stars: Vec<Star> = report
        .stars
        .iter()
        .copied()
        .filter(|s| {
            [s.x, s.y, s.flux, s.fwhm, s.elongation]
                .into_iter()
                .all(f32::is_finite)
                && s.flux > 0.0
                && s.fwhm > 0.0
                && (0.0..orig[0]).contains(&s.x)
                && (0.0..orig[1]).contains(&s.y)
                && map.is_sky_orig(s.x, s.y, orig, sky)
        })
        .collect();
    let by_flux = |a: &Star, b: &Star| {
        b.flux
            .total_cmp(&a.flux)
            .then_with(|| a.x.total_cmp(&b.x))
            .then_with(|| a.y.total_cmp(&b.y))
    };
    if stars.len() > MAX_STARS {
        stars.select_nth_unstable_by(MAX_STARS, by_flux);
        stars.truncate(MAX_STARS);
    }
    stars.sort_unstable_by(by_flux);
    stars
}

fn estimate_star_gain(
    reference: &Report,
    donor: &Report,
    map: &CoordMap,
    sky: &[u8],
    stop: &AtomicBool,
) -> Result<StarSummary, Error> {
    let ref_stars = filter_sky_stars(reference, map, map.ref_orig, sky);
    let mut donor_by_x = filter_sky_stars(donor, map, map.donor_orig, sky);
    let (ref_sky_stars, donor_sky_stars) = (ref_stars.len(), donor_by_x.len());
    if ref_stars.is_empty() || donor_by_x.is_empty() {
        return Ok(StarSummary {
            gain: 1.0,
            matched: 0,
            ref_sky_stars,
            donor_sky_stars,
        });
    }

    donor_by_x.sort_unstable_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));

    let base_r = (donor.width.max(donor.height) as f32 * 0.0008).clamp(2.0, 5.0);
    let fwhm_r = 0.75
        * (sanitize_positive(reference.fwhm) * map.scale)
            .max(sanitize_positive(donor.fwhm))
            .min(12.0);
    let rms_r = map
        .alignment
        .map_or(0.0, |a| (sanitize_positive(a.rms) * 3.0).min(8.0));
    let radius = base_r.max(fwhm_r).max(rms_r).clamp(2.0, 10.0);
    let limit_r2 = radius * radius;
    let (ref_noise, donor_noise) = (
        sanitize_positive(reference.noise),
        sanitize_positive(donor.noise),
    );

    let mut used = vec![false; donor_by_x.len()];
    let mut pairs = Vec::with_capacity(ref_sky_stars.min(donor_sky_stars));

    for (idx, r_star) in ref_stars.iter().enumerate() {
        if idx.is_multiple_of(64) {
            check(stop)?;
        }
        let [tx, ty] = map.ref_orig_to_donor_orig(r_star.x, r_star.y);
        if !tx.is_finite() || !ty.is_finite() {
            continue;
        }
        let start = donor_by_x.partition_point(|d| d.x < tx - radius);
        let (mut best_idx, mut best_r2, mut second_r2) = (None, limit_r2, f32::INFINITY);

        for (off, d_star) in donor_by_x[start..].iter().enumerate() {
            let dx = d_star.x - tx;
            if dx > radius {
                break;
            }
            let r2 = dx * dx + (d_star.y - ty).powi(2);
            if r2 >= limit_r2 {
                continue;
            }
            let cand = start + off;
            if !used[cand] && r2 < best_r2 {
                second_r2 = second_r2.min(best_r2);
                best_r2 = r2;
                best_idx = Some(cand);
            } else if r2 < second_r2 {
                second_r2 = r2;
            }
        }
        let Some(matched_idx) = best_idx else {
            continue;
        };
        if second_r2 < limit_r2 && best_r2 > 0.25 * second_r2 {
            continue;
        }
        used[matched_idx] = true;

        let d_star = donor_by_x[matched_idx];
        let ratio = (f64::from(map.area_scale) * f64::from(r_star.flux)) / f64::from(d_star.flux);
        if ratio.is_finite() && ratio > 0.0 {
            let w = pair_reliability(*r_star, d_star, ref_noise, donor_noise, best_r2 / limit_r2);
            pairs.push((ratio.ln() as f32, w));
        }
    }

    let matched = pairs.len();
    let gain = robust_gain_from_log_ratios(&mut pairs);
    Ok(StarSummary {
        gain,
        matched,
        ref_sky_stars,
        donor_sky_stars,
    })
}

fn pair_reliability(r: Star, d: Star, ref_noise: f32, donor_noise: f32, norm_r2: f32) -> f32 {
    let snr_w = |s: Star, noise: f32| {
        if noise <= NOISE_EPSILON {
            1.0
        } else {
            let snr = s.flux / (noise * s.fwhm.max(1.0).powi(2));
            (snr / (snr + 8.0)).clamp(0.1, 1.0)
        }
    };
    let s = snr_w(r, ref_noise).min(snr_w(d, donor_noise));
    let e = 1.0 / (r.elongation.max(1.0) * d.elongation.max(1.0)).sqrt();
    (s * e / (1.0 + norm_r2)).clamp(0.05, 1.0)
}

fn robust_gain_from_log_ratios(pairs: &mut [(f32, f32)]) -> f32 {
    if pairs.len() < 2 {
        return 1.0;
    }
    if pairs.len() == 2 {
        if (pairs[0].0 - pairs[1].0).abs() > 0.35 {
            return 1.0;
        }
        let (w0, w1) = (f64::from(pairs[0].1), f64::from(pairs[1].1));
        let log_g = (w0 * f64::from(pairs[0].0) + w1 * f64::from(pairs[1].0)) / (w0 + w1);
        return (log_g.exp() as f32).clamp(MIN_GAIN, MAX_GAIN);
    }

    let loc = tukey_biweight_weighted(pairs, 6, 4.0, 0.18, 1e-6);
    let inliers = pairs
        .iter()
        .filter(|&&(v, _)| (v - loc).abs() <= 0.45)
        .count();
    let mut devs: Vec<f32> = pairs.iter().map(|&(v, _)| (v - loc).abs()).collect();
    if inliers < (pairs.len() / 3).max(2) && MAD_TO_SIGMA * median(&mut devs) > 0.6 {
        return 1.0;
    }
    loc.exp().clamp(MIN_GAIN, MAX_GAIN)
}

#[derive(Clone, Copy)]
struct PairedSample {
    ref_luma: f32,
    diff: [f32; 3],
}

struct SkyStats {
    paired: Vec<PairedSample>,
    ref_bg: [Vec<f32>; 3],
    donor_bg: [Vec<f32>; 3],
    ref_img_noise: f32,
    donor_img_noise: f32,
}

struct SampleCtx<'a> {
    reference: &'a LinearFrame,
    donor: &'a LinearFrame,
    map: &'a CoordMap,
    sky: &'a [u8],
    gain: f32,
    region: [usize; 4],
}

fn sample_sky_stats(
    reference: &LinearFrame,
    donor: &LinearFrame,
    map: &CoordMap,
    sky: &[u8],
    gain: f32,
    stop: &AtomicBool,
) -> Result<SkyStats, Error> {
    let mut stats = SkyStats {
        paired: Vec::with_capacity(MAX_SAMPLES),
        ref_bg: std::array::from_fn(|_| Vec::with_capacity(MAX_SAMPLES)),
        donor_bg: std::array::from_fn(|_| Vec::with_capacity(MAX_SAMPLES)),
        ref_img_noise: 0.0,
        donor_img_noise: 0.0,
    };
    let (mut ref_diffs, mut donor_diffs) = (
        Vec::with_capacity(MAX_SAMPLES),
        Vec::with_capacity(MAX_SAMPLES),
    );

    let ctx = SampleCtx {
        reference,
        donor,
        map,
        sky,
        gain,
        region: [0, 0, map.w, map.h],
    };
    sample_region(&ctx, &mut stats, &mut ref_diffs, &mut donor_diffs, stop)?;

    if !sky.is_empty()
        && stats.paired.len() < MIN_DENSE_SKY_SAMPLES
        && (map.w > GRID || map.h > GRID)
        && let Some(bbox) = sky_bounding_box(sky, map.w, map.h)
    {
        stats.paired.clear();
        for c in 0..3 {
            stats.ref_bg[c].clear();
            stats.donor_bg[c].clear();
        }
        ref_diffs.clear();
        donor_diffs.clear();
        let dense = SampleCtx {
            region: bbox,
            ..ctx
        };
        sample_region(&dense, &mut stats, &mut ref_diffs, &mut donor_diffs, stop)?;
    }

    stats.ref_img_noise = median(&mut ref_diffs) / SECOND_DIFF_TO_SIGMA;
    stats.donor_img_noise = median(&mut donor_diffs) / SECOND_DIFF_TO_SIGMA;
    Ok(stats)
}

fn sample_region(
    ctx: &SampleCtx<'_>,
    stats: &mut SkyStats,
    ref_diffs: &mut Vec<f32>,
    donor_diffs: &mut Vec<f32>,
    stop: &AtomicBool,
) -> Result<(), Error> {
    let [x0, y0, x1, y1] = ctx.region;
    let (rw, rh) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
    if rw == 0 || rh == 0 {
        return Ok(());
    }
    let (step_x, step_y) = (rw.div_ceil(GRID), rh.div_ceil(GRID));
    let w = ctx.map.w;

    for (row, top) in (y0..y1).step_by(step_y).enumerate() {
        check(stop)?;
        let cell_h = step_y.min(y1 - top);
        for (col, left) in (x0..x1).step_by(step_x).enumerate() {
            let x = left + (row * 47 + col * 29) % step_x.min(x1 - left);
            let y = top + (col * 37 + row * 17) % cell_h;
            let idx = y * w + x;
            if !ctx.sky.is_empty() && ctx.sky[idx] < SKY_THRESHOLD {
                continue;
            }
            let horiz = (row + col).is_multiple_of(2);
            let ref_rgb = ctx.reference.rgb[idx];
            if is_finite_rgb(ref_rgb) {
                for c in 0..3 {
                    stats.ref_bg[c].push(ref_rgb[c]);
                }
                push_second_diff(ctx.reference, ctx.sky, [x, y], horiz, ref_diffs);

                let [u, v] = ctx.map.ref_preview_to_donor_preview(x, y);
                if ctx.map.is_sky_bilinear(u, v, ctx.sky) {
                    let donor_rgb = if ctx.map.alignment.is_some() {
                        ctx.donor.sample_bilinear(u, v)
                    } else {
                        ctx.donor.rgb[idx]
                    };
                    if is_finite_rgb(donor_rgb) {
                        stats.paired.push(PairedSample {
                            ref_luma: signed_luminance(ref_rgb),
                            diff: std::array::from_fn(|c| ref_rgb[c] - ctx.gain * donor_rgb[c]),
                        });
                    }
                }
            }

            let donor_raw = ctx.donor.rgb[idx];
            if is_finite_rgb(donor_raw) {
                for c in 0..3 {
                    stats.donor_bg[c].push(donor_raw[c]);
                }
                push_second_diff(ctx.donor, ctx.sky, [x, y], horiz, donor_diffs);
            }
        }
    }
    Ok(())
}

fn push_second_diff(
    frame: &LinearFrame,
    sky: &[u8],
    [x, y]: [usize; 2],
    horizontal: bool,
    out: &mut Vec<f32>,
) {
    let (w, h) = (frame.width as usize, frame.height as usize);
    let delta = if horizontal {
        if x == 0 || x + 1 >= w {
            return;
        }
        1
    } else {
        if y == 0 || y + 1 >= h {
            return;
        }
        w
    };
    let idx = y * w + x;
    if !sky.is_empty() && (sky[idx - delta] < SKY_THRESHOLD || sky[idx + delta] < SKY_THRESHOLD) {
        return;
    }
    let (a, c, b) = (
        frame.rgb[idx - delta],
        frame.rgb[idx],
        frame.rgb[idx + delta],
    );
    if is_finite_rgb(a) && is_finite_rgb(c) && is_finite_rgb(b) {
        let d = (signed_luminance(a) + signed_luminance(b) - 2.0 * signed_luminance(c)).abs();
        if d.is_finite() {
            out.push(d);
        }
    }
}

fn sky_bounding_box(sky: &[u8], w: usize, h: usize) -> Option<[usize; 4]> {
    let (mut min_x, mut min_y, mut max_x, mut max_y, mut found) = (w, h, 0, 0, false);
    for y in 0..h {
        let row = &sky[y * w..(y + 1) * w];
        let Some(left) = row.iter().position(|&a| a >= SKY_THRESHOLD) else {
            continue;
        };
        let right = row
            .iter()
            .rposition(|&a| a >= SKY_THRESHOLD)
            .unwrap_or(left);
        found = true;
        min_x = min_x.min(left);
        max_x = max_x.max(right);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    found.then_some([min_x, min_y, max_x + 1, max_y + 1])
}

fn compute_offset(stats: &SkyStats, gain: f32) -> [f32; 3] {
    if stats.paired.len() >= MIN_PAIRED_SAMPLES
        || (!stats.paired.is_empty() && stats.ref_bg[0].len() < MIN_PAIRED_SAMPLES)
    {
        let mut lumas: Vec<f32> = stats.paired.iter().map(|s| s.ref_luma).collect();
        let med_luma = median(&mut lumas);
        for v in &mut lumas {
            *v = (*v - med_luma).abs();
        }
        let mad_luma = MAD_TO_SIGMA * median(&mut lumas);
        let cap = med_luma + (3.5 * mad_luma).max(4.0 * stats.ref_img_noise).max(1e-9);
        let bg_count = stats.paired.iter().filter(|s| s.ref_luma <= cap).count();
        let filter = bg_count >= MIN_PAIRED_SAMPLES.min(stats.paired.len().div_ceil(2));

        let mut buf = Vec::with_capacity(stats.paired.len());
        return std::array::from_fn(|c| {
            buf.clear();
            buf.extend(
                stats
                    .paired
                    .iter()
                    .filter(|s| !filter || s.ref_luma <= cap)
                    .map(|s| s.diff[c]),
            );
            biweight_location(&mut buf)
        });
    }
    if !stats.ref_bg[0].is_empty() && !stats.donor_bg[0].is_empty() {
        return std::array::from_fn(|c| {
            let mut r = stats.ref_bg[c].clone();
            let mut d = stats.donor_bg[c].clone();
            robust_background(&mut r) - gain * robust_background(&mut d)
        });
    }
    [0.0; 3]
}

struct WeightInputs<'a> {
    reference: &'a Report,
    donor: &'a Report,
    alignment: Option<&'a Alignment>,
    scale: f32,
    gain: f32,
    has_sky_mask: bool,
    sky_stats: &'a SkyStats,
    star_summary: &'a StarSummary,
}

fn compute_weight(inp: WeightInputs<'_>) -> f32 {
    let (sigma_r, sigma_d) = select_noise_pair(
        inp.reference.noise,
        inp.donor.noise,
        inp.sky_stats.ref_img_noise,
        inp.sky_stats.donor_img_noise,
        inp.has_sky_mask,
    );
    let w_noise = match (sigma_r > NOISE_EPSILON, sigma_d > NOISE_EPSILON) {
        (true, true) => (sigma_r / (inp.gain * sigma_d)).powi(2).clamp(0.05, 20.0),
        (false, false) => (1.0 / inp.gain).powi(2).clamp(0.05, 20.0),
        (false, true) => (0.25 / (inp.gain * inp.gain)).clamp(0.05, 1.0),
        (true, false) => (2.0 / (inp.gain * inp.gain)).clamp(0.25, 4.0),
    };

    let fwhm_r = sanitize_positive(inp.reference.fwhm);
    let fwhm_d = sanitize_positive(inp.donor.fwhm) / inp.scale;
    let w_fwhm = if fwhm_r > 0.0 && fwhm_d > 0.0 {
        (fwhm_r.max(0.5) / fwhm_d.max(0.5))
            .powf(1.5)
            .clamp(0.2, 5.0)
    } else if fwhm_r > 0.0 {
        0.25
    } else {
        1.0
    };
    let w_elong = if fwhm_r > 0.0 && fwhm_d > 0.0 {
        (sanitize_elongation(inp.reference.elongation) / sanitize_elongation(inp.donor.elongation))
            .powf(1.5)
            .clamp(0.2, 5.0)
    } else {
        1.0
    };
    let w_count = ((inp.star_summary.donor_sky_stars as f32 + 4.0)
        / (inp.star_summary.ref_sky_stars as f32 + 4.0))
        .sqrt()
        .clamp(0.25, 4.0);
    let w_rms = inp.alignment.map_or(1.0, |a| {
        let ref_scale = if fwhm_r > 0.0 { fwhm_r.max(1.0) } else { 2.5 } * inp.scale;
        (1.0 / (1.0 + (sanitize_positive(a.rms) / ref_scale).powi(2))).clamp(0.25, 1.0)
    });

    sanitize_bounded(
        w_noise * w_fwhm * w_elong * w_count * w_rms,
        MIN_WEIGHT,
        MAX_WEIGHT,
        1.0,
    )
}

fn select_noise_pair(rep_r: f32, rep_d: f32, img_r: f32, img_d: f32, sky_mask: bool) -> (f32, f32) {
    let (rr, rd) = (sanitize_positive(rep_r), sanitize_positive(rep_d));
    let (ir, id) = (sanitize_positive(img_r), sanitize_positive(img_d));
    let (pri, sec) = if sky_mask {
        ((ir, id), (rr, rd))
    } else {
        ((rr, rd), (ir, id))
    };
    if pri.0 > NOISE_EPSILON && pri.1 > NOISE_EPSILON {
        pri
    } else if sec.0 > NOISE_EPSILON && sec.1 > NOISE_EPSILON {
        sec
    } else {
        (pri.0.max(sec.0), pri.1.max(sec.1))
    }
}

#[inline]
fn signed_luminance(rgb: [f32; 3]) -> f32 {
    let y = REC2020_TO_XYZ_D65.0[1];
    y[0] * rgb[0] + y[1] * rgb[1] + y[2] * rgb[2]
}

#[inline]
fn is_finite_rgb(rgb: [f32; 3]) -> bool {
    rgb[0].is_finite() && rgb[1].is_finite() && rgb[2].is_finite()
}

#[inline]
fn sanitize_positive(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

#[inline]
fn sanitize_elongation(v: f32) -> f32 {
    if v.is_finite() && v >= 1.0 { v } else { 1.0 }
}

#[inline]
fn sanitize_bounded(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

fn median(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mid = values.len() / 2;
    let hi = *values.select_nth_unstable_by(mid, f32::total_cmp).1;
    if values.len() % 2 == 1 {
        hi
    } else {
        let lo = values[..mid]
            .iter()
            .copied()
            .max_by(f32::total_cmp)
            .unwrap_or(hi);
        0.5 * (lo + hi)
    }
}

fn weighted_median(items: &mut [(f32, f32)]) -> f32 {
    if items.is_empty() {
        return 0.0;
    }
    items.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = items.iter().map(|&(_, w)| f64::from(w)).sum();
    if total <= 0.0 {
        return items[items.len() / 2].0;
    }
    let (half, mut acc) = (0.5 * total, 0.0);
    for (i, &(val, w)) in items.iter().enumerate() {
        acc += f64::from(w);
        if acc >= half {
            return if (acc - half).abs() <= 1e-12 * total && i + 1 < items.len() {
                0.5 * (val + items[i + 1].0)
            } else {
                val
            };
        }
    }
    items[items.len() - 1].0
}

fn tukey_biweight_weighted(
    items: &mut [(f32, f32)],
    iters: usize,
    c_mult: f32,
    min_cutoff: f32,
    tol: f32,
) -> f32 {
    if items.is_empty() {
        return 0.0;
    }
    let mut loc = weighted_median(items);
    let mut devs = vec![0.0f32; items.len()];
    for _ in 0..iters {
        for (dst, &(v, _)) in devs.iter_mut().zip(items.iter()) {
            *dst = (v - loc).abs();
        }
        let scale = MAD_TO_SIGMA * median(&mut devs);
        let cutoff = (c_mult * scale).max(min_cutoff);
        if cutoff <= 1e-12 {
            return loc;
        }
        let (mut sum_w, mut sum_wv) = (0.0f64, 0.0f64);
        for &(v, base_w) in items.iter() {
            let u = (v - loc) / cutoff;
            if u.abs() < 1.0 {
                let t = 1.0 - u * u;
                let w = f64::from(base_w) * f64::from(t * t);
                sum_w += w;
                sum_wv += w * f64::from(v);
            }
        }
        if sum_w <= 1e-12 {
            break;
        }
        let next = (sum_wv / sum_w) as f32;
        if (next - loc).abs() <= tol * scale.max(1.0) {
            return next;
        }
        loc = next;
    }
    loc
}

fn biweight_location(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut items: Vec<(f32, f32)> = values.iter().map(|&v| (v, 1.0)).collect();
    tukey_biweight_weighted(&mut items, 4, TUKEY_C, 0.0, 1e-7)
}

fn robust_background(values: &mut Vec<f32>) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let med = median(values);
    let mut devs: Vec<f32> = values.iter().map(|&v| (v - med).abs()).collect();
    let scale = MAD_TO_SIGMA * median(&mut devs);
    if scale > 1e-12 {
        let cap = med + 3.0 * scale;
        if values.iter().filter(|&&v| v <= cap).count()
            >= MIN_PAIRED_SAMPLES.min(values.len().div_ceil(2))
        {
            values.retain(|&v| v <= cap);
        }
    }
    biweight_location(values)
}
