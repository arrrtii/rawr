//! Fit an additive, per-channel sky gradient to a bounded stratified sample.
//! A shared robust weight excludes stars and colored nebulosity from all
//! three regressions. Only allow curvature consistent with horizon glow.
use super::{EditError, check, samples};
use crate::LinearFrame;
use std::sync::atomic::AtomicBool;

pub(super) type Rgb = [f32; 3];
const GRID: usize = 64;

#[derive(Clone, Copy, Debug)]
pub(super) struct SkyRow {
    offset: Rgb,
    slope: Rgb,
}

#[derive(Clone, Debug)]
pub(super) struct Sky {
    origin: Rgb,
    dx: Rgb,
    dy: Rgb,
    dxx: Rgb,
    dxy: Rgb,
    dyy: Rgb,
    pub minimum: Rgb,
    pub noise: f32,
}

impl Sky {
    pub(super) fn from_terms(
        origin: Rgb,
        dx: Rgb,
        dy: Rgb,
        dxx: Rgb,
        dxy: Rgb,
        dyy: Rgb,
        noise: f32,
    ) -> Self {
        Self {
            origin,
            dx,
            dy,
            dxx,
            dxy,
            dyy,
            minimum: origin,
            noise,
        }
    }

    pub fn fit_samples(
        frame: &LinearFrame,
        coverage: &[u8],
        points: &[[f32; 2]],
        cancel: &AtomicBool,
    ) -> Result<Self, EditError> {
        if let Some(sky) = samples::fit_from_points(frame, coverage, points, cancel)? {
            return Ok(sky);
        }
        Self::fit(frame, coverage, cancel)
    }

    pub(super) fn estimate_noise(
        frame: &LinearFrame,
        coverage: &[u8],
        center: Rgb,
        cancel: &AtomicBool,
    ) -> Result<f32, EditError> {
        let w = frame.width as usize;
        let h = frame.height as usize;
        let mut differences = Vec::with_capacity(GRID * GRID);
        let step_x = w.div_ceil(GRID);
        let step_y = h.div_ceil(GRID);
        for (row, top) in (0..h).step_by(step_y).enumerate() {
            check(cancel)?;
            for (col, left) in (0..w).step_by(step_x).enumerate() {
                let x = left + (row * 47 + col * 29) % step_x.min(w - left);
                let y = top + (col * 37 + row * 17) % step_y.min(h - top);
                let i = y * w + x;
                if !coverage.is_empty() && coverage[i] < 128 {
                    continue;
                }
                if x > 0 && x + 1 < w && y > 0 && y + 1 < h {
                    let delta = if (row + col) % 2 == 0 { 1 } else { w };
                    if !coverage.is_empty()
                        && (coverage[i - delta] < 128 || coverage[i + delta] < 128)
                    {
                        continue;
                    }
                    let rgb = frame.rgb[i];
                    let a = frame.rgb[i - delta];
                    let b = frame.rgb[i + delta];
                    differences.push(max_abs(std::array::from_fn(|c| {
                        rgb[c] - 0.5 * (a[c] + b[c])
                    })));
                }
            }
        }
        Ok((median(&mut differences) * 0.75)
            .max(max_abs(center) * 0.0005)
            .max(1e-10))
    }

    pub fn fit(
        frame: &LinearFrame,
        coverage: &[u8],
        cancel: &AtomicBool,
    ) -> Result<Self, EditError> {
        let w = frame.width as usize;
        let h = frame.height as usize;
        let mut points = Vec::with_capacity(GRID * GRID);
        let mut differences = Vec::with_capacity(GRID * GRID);
        let step_x = w.div_ceil(GRID);
        let step_y = h.div_ceil(GRID);
        for (row, top) in (0..h).step_by(step_y).enumerate() {
            check(cancel)?;
            for (col, left) in (0..w).step_by(step_x).enumerate() {
                let x = left + (row * 47 + col * 29) % step_x.min(w - left);
                let y = top + (col * 37 + row * 17) % step_y.min(h - top);
                let i = y * w + x;
                if !coverage.is_empty() && coverage[i] < 128 {
                    continue;
                }
                let rgb = frame.rgb[i];
                points.push(Sample {
                    x: x as f64,
                    y: y as f64,
                    rgb,
                });
                if x > 0 && x + 1 < w && y > 0 && y + 1 < h {
                    // A second difference cancels linear sky gradients.
                    let delta = if (row + col) % 2 == 0 { 1 } else { w };
                    if !coverage.is_empty()
                        && (coverage[i - delta] < 128 || coverage[i + delta] < 128)
                    {
                        continue;
                    }
                    let a = frame.rgb[i - delta];
                    let b = frame.rgb[i + delta];
                    differences.push(max_abs(std::array::from_fn(|c| {
                        rgb[c] - 0.5 * (a[c] + b[c])
                    })));
                }
            }
        }
        let mut errors = Vec::with_capacity(points.len());
        let center = std::array::from_fn(|c| {
            errors.clear();
            errors.extend(points.iter().map(|p| p.rgb[c]));
            median(&mut errors)
        });
        // The channel maximum of the differenced samples gives a robust
        // noise scale. Keep a small relative floor on smooth or quantized data.
        let noise = (median(&mut differences) * 0.75)
            .max(max_abs(center) * 0.0005)
            .max(1e-10);
        let mut sky = Self {
            origin: center,
            dx: [0.; 3],
            dy: [0.; 3],
            dxx: [0.; 3],
            dxy: [0.; 3],
            dyy: [0.; 3],
            minimum: center,
            noise,
        };
        let residual = sky.optimize(&points, false, cancel)?;
        // A bright band in the middle of the image may itself be signal.
        // Allow only a convex, monotone rise towards the horizon and only
        // if it explains a substantial part of the typical plane-fit error.
        if points.len() >= 128 && residual > 2. * noise {
            let mut candidate = sky.clone();
            if candidate.optimize(&points, true, cancel)? < 0.6 * residual {
                sky = candidate;
            }
        }
        sky.compute_minimum(w, h, coverage, center, cancel)?;
        Ok(sky)
    }

    pub(super) fn compute_minimum(
        &mut self,
        w: usize,
        h: usize,
        coverage: &[u8],
        fallback: Rgb,
        cancel: &AtomicBool,
    ) -> Result<(), EditError> {
        let curved_x = self.dxx.iter().any(|&v| v > 0.0);
        let mut minimum = [f32::INFINITY; 3];
        for y in 0..h {
            check(cancel)?;
            let base = self.row(y);
            if coverage.is_empty() {
                self.update_segment_min(base, 0, w - 1, curved_x, &mut minimum);
            } else if !curved_x {
                // When the row is linear or concave in x, checking the visible
                // row endpoints suffices even when a mountain splits the row.
                let row = &coverage[y * w..(y + 1) * w];
                let Some(left) = row.iter().position(|&a| a >= 128) else {
                    continue;
                };
                let right = row.iter().rposition(|&a| a >= 128).unwrap_or(left);
                self.update_segment_min(base, left, right, false, &mut minimum);
            } else {
                let row = &coverage[y * w..(y + 1) * w];
                let mut x = 0usize;
                while x < w {
                    while x < w && row[x] < 128 {
                        x += 1;
                    }
                    if x >= w {
                        break;
                    }
                    let left = x;
                    while x + 1 < w && row[x + 1] >= 128 {
                        x += 1;
                    }
                    self.update_segment_min(base, left, x, true, &mut minimum);
                    x += 1;
                }
            }
        }
        self.minimum = if minimum[0].is_finite() {
            minimum
        } else {
            fallback
        };
        Ok(())
    }

    fn update_segment_min(
        &self,
        base: SkyRow,
        left: usize,
        right: usize,
        curved_x: bool,
        minimum: &mut Rgb,
    ) {
        let l = self.at(base, left);
        let r = self.at(base, right);
        for c in 0..3 {
            minimum[c] = minimum[c].min(l[c]).min(r[c]);
        }
        if curved_x && left + 1 < right {
            for c in 0..3 {
                if self.dxx[c] > 0.0 {
                    let xv = -base.slope[c] / (2.0 * self.dxx[c]);
                    if xv > left as f32 && xv < right as f32 {
                        let lo = (xv.floor() as usize).clamp(left, right);
                        let hi = (xv.ceil() as usize).clamp(left, right);
                        let vlo = self.at(base, lo)[c];
                        let vhi = self.at(base, hi)[c];
                        minimum[c] = minimum[c].min(vlo).min(vhi);
                    }
                }
            }
        }
    }

    fn optimize(
        &mut self,
        points: &[Sample],
        curved: bool,
        cancel: &AtomicBool,
    ) -> Result<f32, EditError> {
        let mut errors = Vec::with_capacity(points.len());
        let mut residual = 0.;
        for i in 0..=7 {
            check(cancel)?;
            errors.clear();
            errors.extend(points.iter().map(|s| self.residual(s)));
            residual = median(&mut errors);
            if i == 7 {
                break;
            }
            let cutoff = (3.5 * residual).max(4.5 * self.noise);
            let Some([origin, dx, dy, bend]) = self.refit(points, cutoff, curved) else {
                break;
            };
            self.origin = origin;
            self.dx = dx;
            self.dy = dy;
            self.dyy = bend;
        }
        Ok(residual)
    }

    fn residual(&self, sample: &Sample) -> f32 {
        let expected = self.at(self.row(sample.y as usize), sample.x as usize);
        max_abs(std::array::from_fn(|c| sample.rgb[c] - expected[c]))
    }

    fn refit(&self, points: &[Sample], cutoff: f32, curved: bool) -> Option<[Rgb; 4]> {
        let (mut n, mut x, mut y, mut xx, mut xy, mut yy) = (0., 0., 0., 0., 0., 0.);
        let (mut xq, mut yq, mut qq, mut qz) = (0., 0., 0., [0.; 3]);
        let (mut z, mut xz, mut yz) = ([0.; 3], [0.; 3], [0.; 3]);
        for p in points {
            // Tukey's biweight gives bright outliers exactly zero influence.
            let r = f64::from(self.residual(p) / cutoff);
            if r >= 1. {
                continue;
            }
            let weight = (1. - r * r).powi(2);
            n += weight;
            x += weight * p.x;
            y += weight * p.y;
            xx += weight * p.x * p.x;
            xy += weight * p.x * p.y;
            yy += weight * p.y * p.y;
            let q = p.y * p.y;
            xq += weight * p.x * q;
            yq += weight * p.y * q;
            qq += weight * q * q;
            for c in 0..3 {
                let value = f64::from(p.rgb[c]) * weight;
                z[c] += value;
                xz[c] += p.x * value;
                yz[c] += p.y * value;
                qz[c] += q * value;
            }
        }
        if n < 9. {
            return None;
        }
        let q = yy;
        xx -= x * x / n;
        xy -= x * y / n;
        yy -= y * y / n;
        let determinant = xx * yy - xy * xy;
        if determinant <= 1e-8 {
            return None;
        }
        // Residualize y² against [1,x,y] before fitting the optional
        // horizon term. This leaves the robust planar solution available
        // for channels without a well-supported monotone rise.
        xq -= x * q / n;
        yq -= y * q / n;
        let ax = (xq * yy - yq * xy) / determinant;
        let ay = (yq * xx - xq * xy) / determinant;
        let variance = qq - q * q / n - ax * xq - ay * yq;
        let mut coefficients = [[0.; 3]; 4];
        for c in 0..3 {
            let ux = xz[c] - x * z[c] / n;
            let uy = yz[c] - y * z[c] / n;
            let mut dx = (ux * yy - uy * xy) / determinant;
            let mut dy = (uy * xx - ux * xy) / determinant;
            let mut bend = 0.;
            if curved && variance > 1e-8 {
                let curvature = (qz[c] - q * z[c] / n - ax * ux - ay * uy) / variance;
                if curvature > 0. && dy - ay * curvature >= -0.02 * dy.abs() {
                    bend = curvature;
                    dx -= ax * bend;
                    dy -= ay * bend;
                }
            }
            coefficients[0][c] = ((z[c] - dx * x - dy * y - bend * q) / n) as f32;
            coefficients[1][c] = dx as f32;
            coefficients[2][c] = dy as f32;
            coefficients[3][c] = bend as f32;
        }
        Some(coefficients)
    }

    #[inline]
    pub fn row(&self, y: usize) -> SkyRow {
        let y = y as f32;
        SkyRow {
            offset: std::array::from_fn(|c| self.origin[c] + (self.dy[c] + self.dyy[c] * y) * y),
            slope: std::array::from_fn(|c| self.dx[c] + self.dxy[c] * y),
        }
    }

    #[inline]
    pub fn at(&self, base: SkyRow, x: usize) -> Rgb {
        let x = x as f32;
        std::array::from_fn(|c| (base.offset[c] + (base.slope[c] + self.dxx[c] * x) * x).max(0.))
    }
}

struct Sample {
    x: f64,
    y: f64,
    rgb: Rgb,
}

pub(super) fn max_abs([r, g, b]: Rgb) -> f32 {
    r.abs().max(g.abs()).max(b.abs())
}

pub(super) fn median(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.;
    }
    let i = values.len() / 2;
    *values.select_nth_unstable_by(i, f32::total_cmp).1
}
