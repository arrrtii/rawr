//! User-sampled sky gradient fitting from downsizing-invariant local apertures.
//!
//! Each user point in normalized `[0, 1]^2` image coordinates is sampled over a
//! resolution-proportional circular aperture that excludes masked foreground
//! pixels and iteratively sigma-clips bright stars and outlier pixels. The
//! centroid of surviving sky pixels is used as the sample coordinate so border
//! clipping, horizon masks, and excised stars do not bias linear gradients.
use super::{
    EditError, check,
    gradient::{Rgb, Sky, median},
    surface::{fit_plane, fit_quadratic},
};
use crate::LinearFrame;
use std::sync::atomic::AtomicBool;

/// Maximum number of user-supplied gradient sample points accepted.
pub(super) const MAX_SAMPLE_POINTS: usize = 1024;

/// Circular aperture radius as a fraction of `min(width, height)`.
const APERTURE_FRACTION: f64 = 0.05;
/// Minimum aperture radius in pixels so small synthetic images still form a neighborhood.
const MIN_APERTURE_RADIUS_PX: f64 = 1.5;
/// Above this radius in pixels, stride the aperture grid to bound work on full-res frames.
const MAX_APERTURE_GRID_RADIUS: f64 = 12.0;
/// Minimum separation in normalized coordinates for deduplicating repeated clicks.
const DUPLICATE_EPS: f64 = 1e-4;

#[derive(Clone, Copy, Debug)]
pub(super) struct NormSample {
    pub u: f64,
    pub v: f64,
    pub rgb: Rgb,
}

pub(super) fn validate_points(points: &[[f32; 2]]) -> Result<(), EditError> {
    if points.len() > MAX_SAMPLE_POINTS {
        return Err(EditError::InvalidSamples);
    }
    for &[u, v] in points {
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return Err(EditError::InvalidSamples);
        }
    }
    Ok(())
}

/// Attempt to fit a per-channel sky model from user-selected normalized points.
/// Returns `Ok(None)` when fewer than 3 usable noncollinear sky samples remain,
/// allowing the caller to fall back cleanly to the automatic sky model.
pub(super) fn fit_from_points(
    frame: &LinearFrame,
    coverage: &[u8],
    points: &[[f32; 2]],
    cancel: &AtomicBool,
) -> Result<Option<Sky>, EditError> {
    validate_points(points)?;
    if points.len() < 3 {
        return Ok(None);
    }
    let unique = deduplicate_points(points);
    if unique.len() < 3 {
        return Ok(None);
    }
    let mut samples = Vec::with_capacity(unique.len());
    for &point in &unique {
        check(cancel)?;
        if let Some(sample) = sample_aperture(frame, coverage, point, cancel)? {
            samples.push(sample);
        }
    }
    if samples.len() < 3 {
        return Ok(None);
    }
    let mut buf = Vec::with_capacity(samples.len());
    let center = std::array::from_fn(|c| {
        buf.clear();
        buf.extend(samples.iter().map(|s| s.rgb[c]));
        median(&mut buf)
    });
    let noise = Sky::estimate_noise(frame, coverage, center, cancel)?;
    let Some(plane) = fit_plane(&samples, noise, cancel)? else {
        return Ok(None);
    };
    let sky_bounds = visible_sky_bounds(frame.width as usize, frame.height as usize, coverage);
    let best = match sky_bounds {
        Some(bounds) => fit_quadratic(&samples, plane, bounds, noise, cancel)?.unwrap_or(plane),
        None => plane,
    };
    let mut sky = best.to_sky(frame.width as usize, frame.height as usize, noise);
    sky.compute_minimum(
        frame.width as usize,
        frame.height as usize,
        coverage,
        center,
        cancel,
    )?;
    Ok(Some(sky))
}

fn deduplicate_points(points: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let mut out: Vec<[f32; 2]> = Vec::with_capacity(points.len());
    for &[u, v] in points {
        let duplicate = out.iter().any(|&[ou, ov]| {
            (f64::from(u) - f64::from(ou)).abs() <= DUPLICATE_EPS
                && (f64::from(v) - f64::from(ov)).abs() <= DUPLICATE_EPS
        });
        if !duplicate {
            out.push([u, v]);
        }
    }
    out
}

fn sample_aperture(
    frame: &LinearFrame,
    coverage: &[u8],
    [u, v]: [f32; 2],
    cancel: &AtomicBool,
) -> Result<Option<NormSample>, EditError> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let cx = f64::from(u) * w as f64 - 0.5;
    let cy = f64::from(v) * h as f64 - 0.5;
    let r = (APERTURE_FRACTION * (w.min(h) as f64)).max(MIN_APERTURE_RADIUS_PX);
    let step = if r > MAX_APERTURE_GRID_RADIUS {
        (r / MAX_APERTURE_GRID_RADIUS).ceil() as usize
    } else {
        1
    };
    let mut pixels = collect_aperture_pixels(frame, coverage, [cx, cy], r, step, cancel)?;
    if step > 1 && pixels.len() < 8 {
        pixels = collect_aperture_pixels(frame, coverage, [cx, cy], r, 1, cancel)?;
    }
    if pixels.is_empty() {
        return Ok(None);
    }
    if pixels.len() >= 4 {
        sigma_clip_aperture(&mut pixels);
    }
    let inv = 1.0 / pixels.len() as f64;
    let mut sum_u = 0.0;
    let mut sum_v = 0.0;
    let mut sum_rgb = [0.0f64; 3];
    for p in &pixels {
        sum_u += p.u;
        sum_v += p.v;
        for c in 0..3 {
            sum_rgb[c] += f64::from(p.rgb[c]);
        }
    }
    Ok(Some(NormSample {
        u: sum_u * inv,
        v: sum_v * inv,
        rgb: std::array::from_fn(|c| (sum_rgb[c] * inv) as f32),
    }))
}

fn collect_aperture_pixels(
    frame: &LinearFrame,
    coverage: &[u8],
    [cx, cy]: [f64; 2],
    r: f64,
    step: usize,
    cancel: &AtomicBool,
) -> Result<Vec<NormSample>, EditError> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let x0 = (cx - r).floor().max(0.0) as usize;
    let x1 = (cx + r).ceil().min((w - 1) as f64).max(0.0) as usize;
    let y0 = (cy - r).floor().max(0.0) as usize;
    let y1 = (cy + r).ceil().min((h - 1) as f64).max(0.0) as usize;
    let x_start = x0 + ((x1 - x0) % step) / 2;
    let y_start = y0 + ((y1 - y0) % step) / 2;
    let r2 = r * r;
    let inv_w = 1.0 / w as f64;
    let inv_h = 1.0 / h as f64;
    let mut pixels = Vec::new();
    for y in (y_start..=y1).step_by(step) {
        check(cancel)?;
        let dy = y as f64 - cy;
        let dy2 = dy * dy;
        let row = y * w;
        for x in (x_start..=x1).step_by(step) {
            let dx = x as f64 - cx;
            if dx * dx + dy2 > r2 {
                continue;
            }
            let idx = row + x;
            if !coverage.is_empty() && coverage[idx] < 128 {
                continue;
            }
            let rgb = frame.rgb[idx];
            if !rgb.iter().all(|val| val.is_finite() && val.abs() <= 1e30) {
                return Err(EditError::InvalidPixel);
            }
            pixels.push(NormSample {
                u: (x as f64 + 0.5) * inv_w,
                v: (y as f64 + 0.5) * inv_h,
                rgb,
            });
        }
    }
    Ok(pixels)
}

fn sigma_clip_aperture(pixels: &mut Vec<NormSample>) {
    let min_keep = (pixels.len() / 5).max(4);
    let mut scratch = Vec::with_capacity(pixels.len());
    let mut lower = Vec::with_capacity(pixels.len());
    let mut residuals = Vec::with_capacity(pixels.len());
    for pass in 0..4 {
        // After stripping bright cores in the first two passes, remove any local
        // linear sky gradient across the aperture so a steep gradient does not
        // hide faint star wings under its own spread.
        let plane = if pass >= 2 && pixels.len() >= 12 {
            local_aperture_plane(pixels)
        } else {
            None
        };
        residuals.clear();
        for p in pixels.iter() {
            let base = match plane {
                Some(pl) => pl.eval(p.u, p.v),
                None => [0.0; 3],
            };
            residuals.push(std::array::from_fn::<f32, 3, _>(|c| p.rgb[c] - base[c]));
        }
        let mut med = [0.0f32; 3];
        let mut hi = [0.0f32; 3];
        let mut lo = [0.0f32; 3];
        for c in 0..3 {
            scratch.clear();
            scratch.extend(residuals.iter().map(|r| r[c]));
            let m = median(&mut scratch);
            med[c] = m;
            lower.clear();
            for v in &mut scratch {
                let d = *v - m;
                if d <= 0.0 {
                    lower.push(-d);
                }
                *v = d.abs();
            }
            let full_mad = median(&mut scratch);
            let lower_mad = median(&mut lower);
            let scale_ref = pixels.iter().map(|p| p.rgb[c].abs()).fold(0.0f32, f32::max);
            let floor = (scale_ref * 1e-5).max(1e-7);
            let sigma_lo = (1.4826 * full_mad).max(floor);
            let sigma_hi = (1.4826 * full_mad.min(lower_mad * 1.5)).max(floor);
            hi[c] = 2.5 * sigma_hi;
            lo[c] = 2.5 * sigma_lo;
        }
        let next_count = residuals
            .iter()
            .filter(|r| {
                (0..3).all(|c| {
                    let d = r[c] - med[c];
                    d <= hi[c] && d >= -lo[c]
                })
            })
            .count();
        if next_count == pixels.len() || next_count < min_keep {
            if pass < 2 {
                continue;
            }
            break;
        }
        let mut idx = 0usize;
        pixels.retain(|_| {
            let r = residuals[idx];
            idx += 1;
            (0..3).all(|c| {
                let d = r[c] - med[c];
                d <= hi[c] && d >= -lo[c]
            })
        });
    }
}

#[derive(Clone, Copy)]
struct LocalPlane {
    u0: f64,
    v0: f64,
    z0: [f64; 3],
    au: [f64; 3],
    av: [f64; 3],
}

impl LocalPlane {
    #[inline]
    fn eval(&self, u: f64, v: f64) -> Rgb {
        let du = u - self.u0;
        let dv = v - self.v0;
        std::array::from_fn(|c| (self.z0[c] + self.au[c] * du + self.av[c] * dv) as f32)
    }
}

fn local_aperture_plane(pixels: &[NormSample]) -> Option<LocalPlane> {
    let inv = 1.0 / pixels.len() as f64;
    let (mut u0, mut v0) = (0.0, 0.0);
    let mut z0 = [0.0f64; 3];
    for p in pixels {
        u0 += p.u;
        v0 += p.v;
        for c in 0..3 {
            z0[c] += f64::from(p.rgb[c]);
        }
    }
    u0 *= inv;
    v0 *= inv;
    for z in &mut z0 {
        *z *= inv;
    }
    let (mut suu, mut suv, mut svv) = (0.0, 0.0, 0.0);
    let (mut suz, mut svz) = ([0.0f64; 3], [0.0f64; 3]);
    for p in pixels {
        let du = p.u - u0;
        let dv = p.v - v0;
        suu += du * du;
        suv += du * dv;
        svv += dv * dv;
        for c in 0..3 {
            let dz = f64::from(p.rgb[c]) - z0[c];
            suz[c] += du * dz;
            svz[c] += dv * dz;
        }
    }
    let det = suu * svv - suv * suv;
    let trace = suu + svv;
    if det <= 1e-18 || det <= 1e-4 * trace * trace {
        return None;
    }
    let mut au = [0.0f64; 3];
    let mut av = [0.0f64; 3];
    for c in 0..3 {
        au[c] = (suz[c] * svv - svz[c] * suv) / det;
        av[c] = (svz[c] * suu - suz[c] * suv) / det;
    }
    Some(LocalPlane { u0, v0, z0, au, av })
}

fn visible_sky_bounds(width: usize, height: usize, coverage: &[u8]) -> Option<[f64; 4]> {
    if coverage.is_empty() {
        return Some([0.0, 1.0, 0.0, 1.0]);
    }
    let mut x_min = width;
    let mut x_max = 0usize;
    let mut y_min = height;
    let mut y_max = 0usize;
    for y in 0..height {
        let row = &coverage[y * width..(y + 1) * width];
        let Some(left) = row.iter().position(|&a| a >= 128) else {
            continue;
        };
        let right = row.iter().rposition(|&a| a >= 128).unwrap_or(left);
        x_min = x_min.min(left);
        x_max = x_max.max(right);
        y_min = y_min.min(y);
        y_max = y_max.max(y);
    }
    if x_min > x_max || y_min > y_max {
        return None;
    }
    Some([
        (x_min as f64 + 0.5) / width as f64,
        (x_max as f64 + 0.5) / width as f64,
        (y_min as f64 + 0.5) / height as f64,
        (y_max as f64 + 0.5) / height as f64,
    ])
}
