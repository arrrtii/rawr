//! Coarse-to-fine similarity registration in compressed linear luminance.
//! The fit samples a fixed budget of sites; no full-size image warps are allocated.
use super::{FusionError, check};
use crate::{LinearFrame, rec2020_luminance};
use rayon::prelude::*;
use std::sync::atomic::AtomicBool;

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Transform {
    pub shift: [f32; 2],
    pub roll: f32,
    pub stretch: f32,
}

impl Transform {
    #[inline]
    pub fn map(&self, x: f32, y: f32, center: [f32; 2]) -> [f32; 2] {
        let u = x - center[0];
        let v = y - center[1];
        [
            x + self.shift[0] + self.stretch * u - self.roll * v,
            y + self.shift[1] + self.roll * u + self.stretch * v,
        ]
    }
}

struct Level {
    w: usize,
    h: usize,
    values: Vec<f32>,
}

impl Level {
    #[inline]
    fn sample(&self, x: f32, y: f32) -> f32 {
        let i = (y as usize) * self.w + x as usize;
        let v = &self.values;
        let a = v[i] + x.fract() * (v[i + 1] - v[i]);
        let b = v[i + self.w] + x.fract() * (v[i + 1 + self.w] - v[i + self.w]);
        a + y.fract() * (b - a)
    }

    fn half(&self) -> Self {
        let w = self.w / 2;
        let h = self.h / 2;
        let mut values = vec![0.; w * h];
        values.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            let input = &self.values[2 * y * self.w..];
            for (x, v) in row.iter_mut().enumerate() {
                let i = 2 * x;
                *v = 0.25 * (input[i] + input[i + 1] + input[i + self.w] + input[i + self.w + 1]);
            }
        });
        Self { w, h, values }
    }

    fn points(&self) -> Vec<[f32; 3]> {
        // Jitter both axes by cell index. A stride times the row's pixel
        // coordinate modulo that stride gives the same offset on every row.
        let edge = self.w.max(self.h);
        let step = (edge / if edge >= 1024 { 96 } else { 55 }).max(1);
        let mut points = Vec::new();
        for (row, top) in (1..self.h - 1).step_by(step).enumerate() {
            for (col, left) in (1..self.w - 1).step_by(step).enumerate() {
                let x = left + (17 * row + 31 * col) % step.min(self.w - 1 - left);
                let y = top + (43 * col + 13 * row) % step.min(self.h - 1 - top);
                points.push([x as f32, y as f32, self.values[y * self.w + x]]);
            }
        }
        points
    }

    // Exclude gross outliers from the previous scale before subpixel fitting.
    // A passing subject can otherwise shift the best whole-frame match by a
    // pixel or more even with a very high normalized correlation.
    fn static_points(&self, points: &mut Vec<[f32; 3]>, t: Transform) {
        let center = [(self.w - 1) as f32 * 0.5, (self.h - 1) as f32 * 0.5];
        let ratio = |&[x, y, val]: &[f32; 3]| {
            let [u, v] = t.map(x, y, center);
            if u < 0.
                || v < 0.
                || u >= (self.w - 1) as f32
                || v >= (self.h - 1) as f32
                || val < 0.04
            {
                return 0.;
            }
            self.sample(u, v) / val
        };
        let mut ratios: Vec<_> = points.iter().map(ratio).filter(|v| *v > 0.).collect();
        let n = ratios.len();
        if n < 64 {
            return;
        }
        let mid = *ratios.select_nth_unstable_by(n / 2, f32::total_cmp).1;
        if ratios
            .iter()
            .filter(|&&v| (v - mid).abs() < 0.20 * mid)
            .count()
            * 2
            > points.len()
        {
            points.retain(|p| (ratio(p) - mid).abs() < 0.20 * mid);
        }
    }

    fn score(&self, points: &[[f32; 3]], t: Transform) -> f64 {
        // Normalized covariance is insensitive to the difference in exposure.
        let (mut n, mut a, mut b, mut aa, mut ab, mut bb) = (0., 0., 0., 0., 0., 0.);
        let center = [(self.w - 1) as f32 * 0.5, (self.h - 1) as f32 * 0.5];
        for &[x, y, base] in points {
            let [u, v] = t.map(x, y, center);
            if u < 0. || v < 0. || u >= (self.w - 1) as f32 || v >= (self.h - 1) as f32 {
                continue;
            }
            let p = f64::from(base);
            let q = f64::from(self.sample(u, v));
            n += 1.;
            a += p;
            b += q;
            aa += p * p;
            ab += p * q;
            bb += q * q;
        }
        let variance = (n * aa - a * a) * (n * bb - b * b);
        if n < points.len() as f64 * 0.72 || variance <= 1e-10 {
            return -1.;
        }
        (n * ab - a * b) / variance.sqrt() - (1. - n / (points.len() as f64)) * 0.025
    }
}

pub(super) struct Pyramid(Vec<Level>);

impl Pyramid {
    pub fn new(img: &LinearFrame, stop: &AtomicBool) -> Result<Self, FusionError> {
        check(stop)?;
        let w = img.width as usize;
        let h = img.height as usize;
        let values = img
            .rgb
            .par_iter()
            .map(|&v| rec2020_luminance(v).sqrt())
            .collect();
        let mut chain = vec![Level { w, h, values }];
        while let Some(last) = chain.last() {
            if last.w.max(last.h) <= 90 || last.w.min(last.h) < 44 {
                break;
            }
            check(stop)?;
            chain.push(last.half());
        }
        Ok(Self(chain))
    }

    pub fn register(
        &self,
        other: &Self,
        stop: &AtomicBool,
    ) -> Result<Option<(Transform, f32)>, FusionError> {
        let mut t = Transform::default();
        let mut score = 0.;
        for (i, (a, b)) in self.0.iter().zip(&other.0).rev().enumerate() {
            check(stop)?;
            let mut p = a.points();
            t.shift = t.shift.map(|v| v * 2.);
            score = b.score(&p, t);
            let side = a.w.max(a.h) as f32;
            let radius = if i == 0 {
                (side * 0.12).ceil().min(16.) as i32
            } else {
                2
            };
            let seed = t;
            for dy in -radius..=radius {
                check(stop)?;
                for dx in -radius..=radius {
                    let trial = Transform {
                        shift: [seed.shift[0] + dx as f32, seed.shift[1] + dy as f32],
                        ..seed
                    };
                    update(b, &p, trial, &mut t, &mut score);
                    // Coarser levels can trade a small translation for a
                    // spurious rotation or zoom. Also evaluate the exact
                    // pixel shift before discarding outliers at this level.
                    if i != 0 {
                        let translation = Transform {
                            shift: trial.shift.map(f32::round),
                            ..Default::default()
                        };
                        update(b, &p, translation, &mut t, &mut score);
                    }
                }
            }
            b.static_points(&mut p, t);
            score = b.score(&p, t);
            for step in [1., 0.5, 0.25, 0.125, 0.0625] {
                check(stop)?;
                for axis in 0..4 {
                    let seed = t;
                    for sign in [-1., 1.] {
                        let mut trial = seed;
                        match axis {
                            0 | 1 => trial.shift[axis] += sign * step,
                            2 => trial.roll += sign * 2. * step / side,
                            _ => trial.stretch += sign * 2. * step / side,
                        }
                        update(b, &p, trial, &mut t, &mut score);
                    }
                }
            }
        }
        Ok((score >= 0.65).then_some((t, score as f32)))
    }
}

fn update(level: &Level, pts: &[[f32; 3]], trial: Transform, t: &mut Transform, score: &mut f64) {
    if trial.roll.abs() > 0.074
        || trial.stretch.abs() > 0.04
        || trial.shift[0].abs() > 0.16 * level.w as f32
        || trial.shift[1].abs() > 0.16 * level.h as f32
    {
        return;
    }
    let test = level.score(pts, trial);
    if test > *score + 1e-6 {
        *score = test;
        *t = trial;
    }
}
