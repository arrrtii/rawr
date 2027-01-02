//! Compact-source isolation followed by a low-noise diffuse signal estimate.
//! Work in local row bands with a halo so stars crossing a worker boundary
//! have exactly the same profile as any other star.
use super::{EditError, Sky, check};
use crate::{LinearFrame, rec2020_luminance};
use rayon::prelude::*;
use std::sync::atomic::AtomicBool;

const BAND: usize = 64;

pub(super) fn separate(
    frame: &LinearFrame,
    sky: &Sky,
    coverage: &[u8],
    sensitivity: f32,
    cancel: &AtomicBool,
) -> Result<[Vec<u8>; 3], EditError> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let mut signal = vec![0.; frame.rgb.len()];
    signal
        .par_chunks_mut(w)
        .enumerate()
        .try_for_each(|(y, row)| {
            check(cancel)?;
            let base = sky.row(y);
            for (x, (s, p)) in row.iter_mut().zip(&frame.rgb[y * w..]).enumerate() {
                if !p.iter().all(|v| v.is_finite() && v.abs() <= 1e30) {
                    return Err(EditError::InvalidPixel);
                }
                if !coverage.is_empty() && coverage[y * w + x] < 128 {
                    continue;
                }
                let floor = sky.at(base, x);
                let above = std::array::from_fn(|c| p[c] - floor[c]);
                // Retain narrow-band sources even when their channel contributes
                // little to Rec.2020 luminance.
                let brightest = above[0].max(above[1]).max(above[2]);
                *s = (0.45 * brightest + 0.55 * rec2020_luminance(above)).max(0.);
            }
            Ok(())
        })?;
    check(cancel)?;
    let plane = Signal {
        w,
        h,
        values: &signal,
        noise: sky.noise,
        threshold: sky.noise * (7.5 - 4.5 * sensitivity),
        radius: w.max(h).div_ceil(480).clamp(6, 14),
    };
    let mut stars = vec![0u8; signal.len()];
    stars
        .par_chunks_mut(BAND * w)
        .enumerate()
        .try_for_each(|(i, band)| plane.find_stars(band, i * BAND, cancel))?;
    check(cancel)?;
    // Remove compact flux before smoothing the diffuse mask. This prevents
    // bright stars from lifting the nebula mask in an annulus around them.
    signal
        .par_chunks_mut(w)
        .zip(stars.par_chunks(w))
        .try_for_each(|(source, coverage)| {
            check(cancel)?;
            for (value, &star) in source.iter_mut().zip(coverage) {
                *value *= f32::from(255 - star) / 255.;
            }
            Ok(())
        })?;
    let low = sky.noise * (1.65 - 0.93 * sensitivity);
    let mut nebula = vec![0u8; signal.len()];
    let mut background = vec![0u8; signal.len()];
    nebula
        .par_chunks_mut(w)
        .zip(background.par_chunks_mut(w))
        .enumerate()
        .try_for_each(|(y, (diffuse, sky))| {
            check(cancel)?;
            let index = y * w;
            let col = |x: usize| {
                signal[y.saturating_sub(1) * w + x]
                    + signal[index + x]
                    + signal[(y + 1).min(h - 1) * w + x]
            };
            let mut center = col(0);
            let mut last = center;
            for x in 0..w {
                let next = col((x + 1).min(w - 1));
                let local = (last + center + next) * (1. / 9.);
                let residual = 255 - stars[index + x];
                let weight = if coverage.is_empty() || coverage[index + x] >= 128 {
                    smooth((local - low) / (1.6 * low))
                } else {
                    0.
                };
                diffuse[x] = (f32::from(residual) * weight).round() as u8;
                sky[x] = residual - diffuse[x];
                last = center;
                center = next;
            }
            Ok(())
        })?;
    Ok([stars, nebula, background])
}

struct Signal<'a> {
    w: usize,
    h: usize,
    values: &'a [f32],
    noise: f32,
    threshold: f32,
    radius: usize,
}

impl Signal<'_> {
    fn find_stars(
        &self,
        band: &mut [u8],
        top: usize,
        cancel: &AtomicBool,
    ) -> Result<(), EditError> {
        let bottom = top + band.len() / self.w;
        let r = self.radius;
        for y in top.saturating_sub(r)..(bottom + r).min(self.h) {
            check(cancel)?;
            for x in 0..self.w {
                let value = self.values[y * self.w + x];
                if value < self.threshold || !self.is_peak(x, y, value) {
                    continue;
                }
                let sky = self.ring(x, y, r);
                let peak = value - sky;
                if peak < self.threshold {
                    continue;
                }
                // Compare falloff at half radius to the full extent. Broad
                // cloud maxima change slowly near their center and are left
                // in the diffuse component.
                let falloff = (value - self.ring(x, y, r / 2)) / peak;
                if falloff < 0.44 && sky > 0.25 * value {
                    continue;
                }
                let strength = smooth((peak / self.threshold - 1.) * 2.);
                self.paint(
                    band,
                    top,
                    [x, y],
                    (sky - 0.5 * self.noise).max(0.),
                    strength,
                );
            }
        }
        Ok(())
    }

    fn is_peak(&self, x: usize, y: usize, value: f32) -> bool {
        for v in y.saturating_sub(1)..=(y + 1).min(self.h - 1) {
            for u in x.saturating_sub(1)..=(x + 1).min(self.w - 1) {
                let other = self.values[v * self.w + u];
                if other > value || (other == value && (v, u) < (y, x)) {
                    return false;
                }
            }
        }
        true
    }

    fn ring(&self, x: usize, y: usize, r: usize) -> f32 {
        let d = (r * 7 + 5) / 10;
        let left = |offset: usize| x.saturating_sub(offset);
        let right = |offset: usize| (x + offset).min(self.w - 1);
        let top = |offset: usize| y.saturating_sub(offset) * self.w;
        let bottom = |offset: usize| (y + offset).min(self.h - 1) * self.w;
        let mut around = [
            self.values[y * self.w + left(r)],
            self.values[y * self.w + right(r)],
            self.values[top(r) + x],
            self.values[bottom(r) + x],
            self.values[top(d) + left(d)],
            self.values[top(d) + right(d)],
            self.values[bottom(d) + left(d)],
            self.values[bottom(d) + right(d)],
        ];
        around.sort_unstable_by(f32::total_cmp);
        0.5 * (around[3] + around[4])
    }

    fn paint(&self, band: &mut [u8], top: usize, [x, y]: [usize; 2], floor: f32, strength: f32) {
        let bottom = top + band.len() / self.w;
        let radius = self.radius;
        let inv_r2 = 1. / (radius * radius) as f32;
        for v in y.saturating_sub(radius).max(top)..(y + radius + 1).min(bottom) {
            let dy = v.abs_diff(y);
            for u in x.saturating_sub(radius)..(x + radius + 1).min(self.w) {
                let dx = u.abs_diff(x);
                let r2 = (dx * dx + dy * dy) as f32 * inv_r2;
                if r2 >= 1. {
                    continue;
                }
                let value = self.values[v * self.w + u];
                let flux = value - floor;
                if flux <= self.noise {
                    continue;
                }
                let falloff = smooth((1. - r2) * 2.);
                let confidence = smooth((flux / self.noise - 1.) * 0.5);
                let coverage =
                    (255. * strength * falloff * confidence * (flux / value)).round() as u8;
                let dst = &mut band[(v - top) * self.w + u];
                *dst = (*dst).max(coverage);
            }
        }
    }
}

#[inline]
fn smooth(t: f32) -> f32 {
    let x = t.clamp(0., 1.);
    x * x * (3. - 2. * x)
}
