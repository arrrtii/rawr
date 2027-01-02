//! Robust similarity fit on downsampled developed frames. Coordinates map
//! output pixel centers to source pixel centers and survive resolution changes.
use image::RgbaImage;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Motion {
    dx: f32,
    dy: f32,
    rotation: f32,
    scale_delta: f32,
}

impl Motion {
    fn map(self, x: f32, y: f32, size: [f32; 2]) -> [f32; 2] {
        let u = (x + 0.5) - 0.5 * size[0];
        let v = (y + 0.5) - 0.5 * size[1];
        [
            x + self.dx * size[0] + self.scale_delta * u - self.rotation * v,
            y + self.dy * size[1] + self.scale_delta * v + self.rotation * u,
        ]
    }
}

fn luminance(color: &[u8; 4]) -> f32 {
    0.2126 * color[0] as f32 + 0.7152 * color[1] as f32 + 0.0722 * color[2] as f32
}

struct Probe {
    x: f32,
    y: f32,
    value: f32,
}

fn probes(base: &RgbaImage, spacing: u32) -> Vec<Probe> {
    let (w, h) = base.dimensions();
    let mut probes = Vec::new();
    for row in 0..spacing {
        for col in 0..spacing {
            // Jitter the stratified samples to avoid matching repeated texture.
            let k = row * spacing + col;
            let position = |index: u32, seed: u32, dim: u32| {
                let fraction = 0.2 + ((k * seed) % 97) as f32 / 160.;
                (((index as f32 + fraction) / spacing as f32) * dim as f32) as u32
            };
            let x = position(col, 47, w).min(w - 1);
            let y = position(row, 71, h).min(h - 1);
            probes.push(Probe {
                x: x as f32,
                y: y as f32,
                value: luminance(&base.get_pixel(x, y).0),
            });
        }
    }
    probes
}

fn read(img: &RgbaImage, [x, y]: [f32; 2]) -> Option<f32> {
    let (w, h) = img.dimensions();
    if x < 0. || y < 0. || x > (w - 1) as f32 || y > (h - 1) as f32 {
        return None;
    }
    let i = x as u32;
    let j = y as u32;
    let fx = x - i as f32;
    let fy = y - j as f32;
    let line = |r: u32| {
        let a = luminance(&img.get_pixel(i, r).0);
        let b = luminance(&img.get_pixel((i + 1).min(w - 1), r).0);
        a + fx * (b - a)
    };
    let a = line(j);
    Some(a + fy * (line((j + 1).min(h - 1)) - a))
}

fn cost(grid: &[Probe], donor: &RgbaImage, m: Motion) -> f32 {
    let size = [donor.width() as f32, donor.height() as f32];
    let mut total = 0.;
    for p in grid {
        // Cap the influence of moving subjects, highlights and water.
        total += read(donor, m.map(p.x, p.y, size)).map_or(22., |v| (p.value - v).abs().min(22.));
    }
    total / grid.len() as f32
        + 2. * (m.dx.abs() + m.dy.abs())
        + 6. * (m.rotation.abs() + m.scale_delta.abs())
}

/// Reject untextured or unrelated frames. The explicit tripod option is useful
/// when motion occupies almost all of the view and a fit cannot be verified.
pub(super) fn estimate(base: &RgbaImage, donor: &RgbaImage, stop: &AtomicBool) -> Option<Motion> {
    let (w, h) = base.dimensions();
    if w.min(h) < 24 || donor.dimensions() != base.dimensions() || stop.load(Ordering::Acquire) {
        return None;
    }
    let ratio = (144. / w.max(h) as f32).min(1.);
    let sw = (ratio * w as f32).round().max(1.) as u32;
    let sh = (ratio * h as f32).round().max(1.) as u32;
    let small = |s: &RgbaImage| image::imageops::thumbnail(s, sw, sh);
    let b = small(base);
    let d = small(donor);
    let coarse = probes(&b, 16);
    let mut best = Motion::default();
    let mut best_score = cost(&coarse, &d, best);
    let range = |size| ((size as f32 * 0.085).ceil() as i32).max(1);
    for dy in -range(sh)..=range(sh) {
        if stop.load(Ordering::Relaxed) {
            return None;
        }
        for dx in -range(sw)..=range(sw) {
            let trial = Motion {
                dx: dx as f32 / sw as f32,
                dy: dy as f32 / sh as f32,
                ..Default::default()
            };
            let score = cost(&coarse, &d, trial);
            if score < best_score {
                best = trial;
                best_score = score;
            }
        }
    }
    let fine = probes(base, 24);
    for step in [1., 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625] {
        if stop.load(Ordering::Relaxed) {
            return None;
        }
        let (points, image) = if step >= 0.5 {
            (&coarse, &d)
        } else {
            (&fine, donor)
        };
        best_score = cost(points, image, best);
        for angular in [true, false] {
            let start = best;
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let mut trial = start;
                    if angular {
                        trial.rotation += dx as f32 * 0.012 * step;
                        trial.scale_delta += dy as f32 * 0.008 * step;
                    } else {
                        trial.dx += dx as f32 * step / sw as f32;
                        trial.dy += dy as f32 * step / sh as f32;
                    }
                    let score = cost(points, image, trial);
                    if score < best_score {
                        best = trial;
                        best_score = score;
                    }
                }
            }
        }
    }

    // Validate on an independent grid. The agreement must hold across the
    // scene, not just on a single moving person or a small matching feature.
    let checks = probes(base, 31);
    let mean = checks.iter().map(|p| p.value).sum::<f32>() / checks.len() as f32;
    let contrast = checks
        .iter()
        .map(|p| (p.value - mean).abs().min(22.))
        .sum::<f32>()
        / checks.len() as f32;
    let size = [w as f32, h as f32];
    let mut counts = [0usize; 4];
    for p in &checks {
        if let Some(y) = read(donor, best.map(p.x, p.y, size))
            && (y - p.value).abs() < 15.
        {
            counts[usize::from(p.x >= size[0] * 0.5) + 2 * usize::from(p.y >= size[1] * 0.5)] += 1;
        }
    }
    let score = cost(&checks, donor, best);
    (contrast > 2.
        && score < 11.
        && score < contrast * 0.83
        && counts.iter().sum::<usize>() * 2 > checks.len()
        && counts.iter().filter(|n| **n * 10 > checks.len()).count() >= 3)
        .then_some(best)
}

/// Reproject a single frame, without pinning missing edge pixels to the
/// border. Missing samples carry zero alpha and are excluded from the blend.
pub(super) fn warp(source: &RgbaImage, motion: Motion, stop: &AtomicBool) -> Option<RgbaImage> {
    let (w, h) = source.dimensions();
    let mut aligned = RgbaImage::new(w, h);
    aligned
        .as_mut()
        .par_chunks_exact_mut(w as usize * 4)
        .enumerate()
        .try_for_each(|(y, row)| {
            if stop.load(Ordering::Relaxed) {
                return None;
            }
            for (x, pixel) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let [u, v] = motion.map(x as f32, y as f32, [w as f32, h as f32]);
                if u < 0. || v < 0. || u > (w - 1) as f32 || v > (h - 1) as f32 {
                    continue;
                }
                let i = u as u32;
                let j = v as u32;
                let dx = u - i as f32;
                let dy = v - j as f32;
                let right = (i + 1).min(w - 1);
                let bottom = (j + 1).min(h - 1);
                let a = source.get_pixel(i, j);
                let b = source.get_pixel(right, j);
                let c = source.get_pixel(i, bottom);
                let d = source.get_pixel(right, bottom);
                for k in 0..3 {
                    let top = a[k] as f32 * (1. - dx) + b[k] as f32 * dx;
                    let low = c[k] as f32 * (1. - dx) + d[k] as f32 * dx;
                    pixel[k] = (top + (low - top) * dy).round() as u8;
                }
                pixel[3] = 255;
            }
            Some(())
        })?;
    Some(aligned)
}
