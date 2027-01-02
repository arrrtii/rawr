//! Directional sky correction. Estimate only the component that persists along
//! a streak but changes across it. Never spatially resample the source image.
mod direction;

use super::{DeepStretch, EditError, Prepared, Rgb, background::Profile, check, light};
use crate::astro::restore::smoothstep;
use rayon::prelude::*;
use std::sync::{Arc, OnceLock, atomic::AtomicBool};

const MAX_EDGE: usize = 1120;
const MIN_EDGE: usize = 48;

#[derive(Default, Debug)]
pub(super) struct Analysis {
    sky: OnceLock<Grid>,
    auto: OnceLock<Option<Arc<Correction>>>,
}

impl Analysis {
    pub(super) fn detected_angle(&self) -> Option<f32> {
        self.auto.get()?.as_ref().map(|map| map.angle)
    }

    pub(super) fn correction(
        &self,
        source: &Prepared,
        profile: &Profile,
        settings: DeepStretch,
        stop: &AtomicBool,
    ) -> Result<Option<Arc<Correction>>, EditError> {
        if settings.walking_noise == 0. {
            return Ok(None);
        }
        let width = source.frame.width as usize;
        let height = source.frame.height as usize;
        let long = width.max(height).max(MAX_EDGE);
        let w = width * MAX_EDGE / long;
        let h = height * MAX_EDGE / long;
        if w.min(h) < MIN_EDGE {
            return Ok(None);
        }
        // Both caches belong to the fitted background. Replacing the fit
        // drops both. A cancelled calculation never publishes a partial map.
        if settings.walking_angle.is_none()
            && let Some(map) = self.auto.get()
        {
            return Ok(map.clone());
        }
        let grid = match self.sky.get() {
            Some(grid) => grid,
            None => {
                let grid = Grid::sample(source, profile, w, h, stop)?;
                self.sky.get_or_init(|| grid)
            }
        };
        let build = |angle| {
            let field = grid.directional_residual(angle, stop)?;
            Ok::<_, EditError>(Arc::new(Correction {
                angle,
                field,
                scale: [w as f32 / width as f32, h as f32 / height as f32],
            }))
        };
        if let Some(angle) = settings.walking_angle {
            return build(angle).map(Some);
        }
        let result = direction::detect(grid, stop)?.map(build).transpose()?;
        check(stop)?;
        Ok(self.auto.get_or_init(|| result).clone())
    }
}

#[derive(Debug)]
struct Grid {
    w: usize,
    h: usize,
    data: Vec<f32>,
}

impl Grid {
    fn sample(
        source: &Prepared,
        profile: &Profile,
        w: usize,
        h: usize,
        stop: &AtomicBool,
    ) -> Result<Self, EditError> {
        let width = source.frame.width as usize;
        let height = source.frame.height as usize;
        let mut data = vec![0.; w * h];
        data.par_chunks_mut(w)
            .enumerate()
            .try_for_each(|(j, row)| {
                check(stop)?;
                let y0 = j * height / h;
                let y1 = (j + 1) * height / h;
                let cy = (y0 + y1) / 2;
                let base = source.sky.row(cy);
                for (i, p) in row.iter_mut().enumerate() {
                    let x0 = i * width / w;
                    let x1 = (i + 1) * width / w;
                    let cx = (x0 + x1) / 2;
                    let sky = profile.field(source.sky.at(base, cx), cx, cy);
                    let mut sum = [0.; 3];
                    for y in y0..y1 {
                        for rgb in &source.frame.rgb[y * width + x0..y * width + x1] {
                            for c in 0..3 {
                                sum[c] += rgb[c] - sky[c];
                            }
                        }
                    }
                    let area = ((x1 - x0) * (y1 - y0)) as f32;
                    let v = light(sum) / (area * profile.sigma);
                    // Reject stellar outliers and empty stack borders instead of
                    // letting them seed lines in the correction field.
                    if v.abs() < 4. {
                        *p = v * smoothstep((4. - v.abs()) / 1.5);
                    }
                }
                Ok::<_, EditError>(())
            })?;
        let mut grid = Self { w, h, data };
        // Remove residual broad gradients. Two box passes per axis have a
        // triangular footprint and avoid measuring a brightness ramp as drift.
        let mut low = grid.data.clone();
        let mut tmp = vec![0.; w * h];
        for _ in 0..2 {
            check(stop)?;
            for y in 0..h {
                let start = y * w;
                box_line(&low[start..], &mut tmp[start..], w, 1);
            }
            check(stop)?;
            for x in 0..w {
                box_line(&tmp[x..], &mut low[x..], h, w);
            }
        }
        for (v, base) in grid.data.iter_mut().zip(low) {
            *v -= base;
        }
        check(stop)?;
        Ok(grid)
    }

    fn directional_residual(&self, angle: f32, stop: &AtomicBool) -> Result<Self, EditError> {
        let (sin, cos) = angle.to_radians().sin_cos();
        // Average along the streak, then difference against parallel lines
        // nearby. The second pass rejects structures broad across both axes.
        let mut along = self.blur([cos, sin], 5.0, stop)?;
        let across = along.blur([-sin, cos], 2.5, stop)?;
        for (v, mean) in along.data.iter_mut().zip(across.data) {
            *v = (*v - mean).clamp(-1.5, 1.5);
        }
        check(stop)?;
        Ok(along)
    }

    fn blur(&self, axis: [f32; 2], sigma: f32, stop: &AtomicBool) -> Result<Self, EditError> {
        let radius = (2.5 * sigma).ceil() as i32;
        // Precompute bilinear weights once. Consecutive taps frequently hit
        // the same grid cells, particularly near the horizontal/vertical axes.
        let mut taps: Vec<(i32, i32, f32)> = Vec::new();
        let mut norm = 0.;
        for k in -radius..=radius {
            let t = k as f32;
            let weight = (-0.5 * (t / sigma).powi(2)).exp();
            norm += weight;
            let [u, v] = axis.map(|d| d * t);
            let (x, y) = (u.floor() as i32, v.floor() as i32);
            let (dx, dy) = (u - x as f32, v - y as f32);
            for (a, b, f) in [
                (x, y, (1. - dx) * (1. - dy)),
                (x + 1, y, dx * (1. - dy)),
                (x, y + 1, (1. - dx) * dy),
                (x + 1, y + 1, dx * dy),
            ] {
                if f <= 0. {
                    continue;
                }
                if let Some(tap) = taps.iter_mut().find(|p| p.0 == a && p.1 == b) {
                    tap.2 += weight * f;
                } else {
                    taps.push((a, b, weight * f));
                }
            }
        }
        let (w, h) = (self.w, self.h);
        let mut data = vec![0.; w * h];
        data.par_chunks_mut(w)
            .enumerate()
            .try_for_each(|(y, row)| {
                check(stop)?;
                for &(dx, dy, weight) in &taps {
                    let sy = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                    let src = &self.data[sy * w..(sy + 1) * w];
                    let lo = (-dx).max(0) as usize;
                    let hi = w - dx.max(0) as usize;
                    let start = dx.max(0) as usize;
                    let f = weight / norm;
                    for out in &mut row[..lo] {
                        *out += f * src[0];
                    }
                    for (out, &v) in row[lo..hi].iter_mut().zip(&src[start..]) {
                        *out += f * v;
                    }
                    for out in &mut row[hi..] {
                        *out += f * src[w - 1];
                    }
                }
                Ok::<_, EditError>(())
            })?;
        Ok(Self { w, h, data })
    }
}

fn box_line(src: &[f32], dst: &mut [f32], len: usize, step: usize) {
    const R: usize = 6;
    let mut total = (R as f32) * src[0];
    for i in 0..=R {
        total += src[i * step];
    }
    for i in 0..len {
        dst[i * step] = total / (2 * R + 1) as f32;
        total += src[(i + R + 1).min(len - 1) * step] - src[i.saturating_sub(R) * step];
    }
}

#[derive(Debug)]
pub(super) struct Correction {
    angle: f32,
    field: Grid,
    scale: [f32; 2],
}

impl Correction {
    pub(super) fn row(&self, y: usize) -> Row<'_> {
        let grid = &self.field;
        let v = ((y as f32 + 0.5) * self.scale[1] - 0.5).clamp(0., (grid.h - 1) as f32);
        let top = (v as usize).min(grid.h - 2);
        let start = top * grid.w;
        Row {
            top: &grid.data[start..start + grid.w],
            bottom: &grid.data[start + grid.w..start + 2 * grid.w],
            dy: v - top as f32,
            scale: self.scale[0],
        }
    }
}

pub(super) struct Row<'a> {
    top: &'a [f32],
    bottom: &'a [f32],
    dy: f32,
    scale: f32,
}

impl Row<'_> {
    #[inline]
    pub(super) fn adjustment(&self, x: usize, rgb: Rgb, sky: Rgb, sigma: f32) -> f32 {
        let residual = std::array::from_fn(|c| rgb[c] - sky[c]);
        let signal = light(residual).abs() / sigma;
        if signal >= 5. {
            return 0.;
        }
        let u = ((x as f32 + 0.5) * self.scale - 0.5).clamp(0., (self.top.len() - 1) as f32);
        let i = (u as usize).min(self.top.len() - 2);
        let dx = u - i as f32;
        let a = self.top[i] + dx * (self.top[i + 1] - self.top[i]);
        let b = self.bottom[i] + dx * (self.bottom[i + 1] - self.bottom[i]);
        (a + self.dy * (b - a)) * sigma * 0.56 * smoothstep((5. - signal) / 2.5)
    }
}
