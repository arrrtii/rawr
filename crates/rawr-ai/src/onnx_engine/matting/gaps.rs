//! Supply background anchors inside the silhouette before tiling. The colour
//! tests identify reliable seeds. Keep fractional coverage on a fine line
//! crossing a gap even if the network misses the line.
use super::{AiError, AtomicBool, SubMask, UNKNOWN, WorkingImage, check_cancel};
use rawr_core::{MAX_MATTE_SAMPLES, MatteBackgroundSample};
use rayon::prelude::*;

#[cfg(test)]
mod tests;

type Rgb = [u8; 3];
// Only used during seeding. Restore canonical trimap values before inference.
const GAP: u8 = 1;

fn distance(a: Rgb, b: Rgb) -> u8 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2]))
}

// A change of hue can distinguish the subject from a similarly lit backdrop
// even in deep shadow. Ignore a common offset across all three channels.
fn chroma_distance(a: Rgb, b: Rgb) -> i16 {
    let [r, g, b] = std::array::from_fn(|i| i16::from(a[i]) - i16::from(b[i]));
    r.max(g).max(b) - r.min(g).min(b)
}

fn bin([r, g, b]: Rgb) -> usize {
    (usize::from(r >> 3) << 10) | (usize::from(g >> 3) << 5) | usize::from(b >> 3)
}

/// A tile may contain both the requested correction and other delicate edges.
/// Commit only the marked area and feather its perimeter into the saved matte.
pub(super) struct Correction<'a> {
    prior: &'a [u8],
    weight: Vec<u8>,
}

impl<'a> Correction<'a> {
    pub(super) fn new(
        sub: &'a SubMask,
        w: usize,
        h: usize,
        cancel: &AtomicBool,
    ) -> Result<Option<Self>, AiError> {
        let Some(edges) = sub.subject_edges() else {
            return Ok(None);
        };
        let Some(previous) = &edges.matte else {
            return Ok(None);
        };
        let samples = &edges.settings.background_samples;
        let samples = &samples[..samples.len().min(MAX_MATTE_SAMPLES)];
        // A fresh run or a general edge-brush edit may affect the whole image.
        if !edges.settings.strokes.is_empty()
            || previous.dimensions() != (w as u32, h as u32)
            || !samples.iter().any(MatteBackgroundSample::valid)
        {
            return Ok(None);
        }
        let mut weight = vec![0u8; w * h];
        for sample in samples.iter().filter(|s| s.valid()).chain(
            previous
                .applied_samples()
                .iter()
                .filter(|s| !samples.contains(s)),
        ) {
            let (x, y, r) = circle(*sample, w, h);
            let applied = previous.applied_samples().contains(sample);
            let removed = applied && !samples.contains(sample);
            for row in y.saturating_sub(r)..=(y + r).min(h - 1) {
                check_cancel(cancel)?;
                for col in x.saturating_sub(r)..=(x + r).min(w - 1) {
                    let d2 =
                        (row.abs_diff(y).pow(2) + col.abs_diff(x).pow(2)) as f32 / (r * r) as f32;
                    // Repeated runs must not build up opacity in the feather.
                    // Removed samples need a fresh prediction across their full extent.
                    let v = if removed {
                        u8::from(d2 < 1.) * 255
                    } else if applied {
                        u8::from(d2 <= 0.75) * 255
                    } else {
                        (255. * (1. - crate::masks::smoothstep(0.75, 1., d2))).round() as u8
                    };
                    let a = &mut weight[row * w + col];
                    *a = (*a).max(v);
                }
            }
        }
        Ok(Some(Self {
            prior: previous.pixels(),
            weight,
        }))
    }

    pub(super) fn touches(&self, x: usize, y: usize, w: usize, h: usize) -> bool {
        (y..(y + super::TILE).min(h)).any(|row| {
            self.weight[row * w + x..row * w + (x + super::TILE).min(w)]
                .iter()
                .any(|&a| a != 0)
        })
    }

    pub(super) fn apply(&self, output: &mut [u8]) {
        output.par_iter_mut().enumerate().for_each(|(i, a)| {
            let w = u32::from(self.weight[i]);
            *a = ((u32::from(*a) * w + u32::from(self.prior[i]) * (255 - w) + 127) / 255) as u8;
        });
    }
}

fn circle(sample: MatteBackgroundSample, w: usize, h: usize) -> (usize, usize, usize) {
    let [u, v] = sample.point;
    let x = ((u * w as f32) as usize).min(w - 1);
    let y = ((v * h as f32) as usize).min(h - 1);
    (x, y, ((sample.radius * h as f32).round() as usize).max(1))
}

impl WorkingImage<'_> {
    fn color(&self, x: usize, y: usize) -> Rgb {
        let (sw, sh) = self.source_size;
        let x = (((x as f64 + 0.5) * sw as f64 / self.w as f64) as usize).min(sw - 1);
        let y = (((y as f64 + 0.5) * sh as f64 / self.h as f64) as usize).min(sh - 1);
        let i = (y * sw + x) * 4;
        std::array::from_fn(|c| (self.rgba[i + c] >> 8) as u8)
    }

    fn flat(&self, x: usize, y: usize, r: usize, center: Rgb, tolerance: u8) -> bool {
        x >= r
            && y >= r
            && x + r < self.w
            && y + r < self.h
            && [(x - r, y), (x + r, y), (x, y - r), (x, y + r)]
                .into_iter()
                .all(|(xx, yy)| distance(center, self.color(xx, yy)) <= tolerance)
    }

    pub(super) fn seed_gaps(
        &mut self,
        sub: &SubMask,
        cancel: &AtomicBool,
    ) -> Result<Option<Vec<u8>>, AiError> {
        self.auto_seeds(cancel)?;
        if let Some(edges) = sub.subject_edges() {
            for sample in edges
                .settings
                .background_samples
                .iter()
                .take(MAX_MATTE_SAMPLES)
            {
                if sample.valid() {
                    self.sample_background(*sample, cancel)?;
                }
            }
        }
        if !self.map.contains(&GAP) {
            return Ok(None);
        }
        let mut detail = vec![0; self.map.len()];
        detail
            .par_chunks_mut(self.w)
            .enumerate()
            .try_for_each(|(y, row)| {
                check_cancel(cancel)?;
                for (x, a) in row.iter_mut().enumerate() {
                    if self.map[y * self.w + x] == UNKNOWN {
                        *a = self.hair_alpha(x, y);
                    }
                }
                Ok::<_, AiError>(())
            })?;
        for a in &mut self.map {
            if *a == GAP {
                *a = 0;
            }
        }
        Ok(Some(detail))
    }

    // Measure against similar background samples on opposite sides, so
    // neither a step edge nor an ordinary shadow gradient creates a strand.
    fn hair_alpha(&self, x: usize, y: usize) -> u8 {
        if x == 0 || y == 0 || x + 1 == self.w || y + 1 == self.h {
            return 0;
        }
        let i = y * self.w + x;
        for (step, left, right) in [(1, x, self.w - 1 - x), (self.w, y, self.h - 1 - y)] {
            let shoulder = |dir: isize, room: usize| {
                (1..=16.min(room))
                    .map(|d| i.wrapping_add_signed(d as isize * dir))
                    .find(|&j| self.map[j] != UNKNOWN)
                    .filter(|&j| self.map[j] == GAP)
            };
            let (Some(a), Some(b)) = (
                shoulder(-(step as isize), left),
                shoulder(step as isize, right),
            ) else {
                continue;
            };
            let light = |[r, g, b]: Rgb| (f32::from(r) + 2. * f32::from(g) + f32::from(b)) * 0.25;
            let at = |p: usize| self.color(p % self.w, p / self.w);
            let (l, r) = (at(a), at(b));
            if distance(l, r) > 12 {
                continue;
            }
            let bg = (light(l) + light(r)) * 0.5;
            let value = light(at(i));
            let contrast = (value - bg).abs();
            if contrast <= 4. + (light(l) - light(r)).abs() * 0.5 {
                continue;
            }
            // Require a second pixel along the strand. Its direction can
            // differ by one pixel per row or column.
            let across = if step == 1 { self.w } else { 1 };
            let supported = [i - across, i + across].into_iter().all(|j| {
                [j - step, j, j + step]
                    .into_iter()
                    .any(|p| (light(at(p)) - bg) * (value - bg) >= 0.35 * contrast * contrast)
            });
            if supported {
                let fraction = if value < bg {
                    1. - (value / bg).powi(2)
                } else {
                    (value - bg) / (255. - bg)
                };
                return (255. * fraction * ((contrast - 4.) / 6.).min(1.)) as u8;
            }
        }
        0
    }

    // Only reconsider unknown islands surrounded by foreground. Never use a
    // colour seen in definite subject pixels, or a single specular highlight.
    fn auto_seeds(&mut self, cancel: &AtomicBool) -> Result<(), AiError> {
        if self.w < 16 || self.h < 16 || !self.map.contains(&0) || !self.map.contains(&255) {
            return Ok(());
        }
        const STEP: usize = 4;
        let mut counts = vec![[0u16; 2]; 1 << 15];
        for y in (0..self.h).step_by(STEP) {
            check_cancel(cancel)?;
            for x in (0..self.w).step_by(STEP) {
                let a = self.map[y * self.w + x];
                if a != UNKNOWN {
                    let count = &mut counts[bin(self.color(x, y))][usize::from(a == 255)];
                    *count = count.saturating_add(1);
                }
            }
        }

        // Test enclosure against the original trimap, so adjacent seeds can
        // neither block nor support each other. Keep the search radius bounded.
        let mut seeds = Vec::new();
        for y in (STEP..self.h - STEP).step_by(STEP) {
            check_cancel(cancel)?;
            for x in (STEP..self.w - STEP).step_by(STEP) {
                let i = y * self.w + x;
                if self.map[i] != UNKNOWN {
                    continue;
                }
                let color = self.color(x, y);
                let [background, foreground] = counts[bin(color)];
                if background < 8
                    || foreground != 0
                    || !self.flat(x, y, 1, color, 4)
                    || !self.flat(x, y, STEP, color, 7)
                {
                    continue;
                }
                let enclosed = [x, self.w - 1 - x, y, self.h - 1 - y]
                    .into_iter()
                    .zip([-1, 1, -(self.w as isize), self.w as isize])
                    .all(|(steps, stride)| {
                        (1..=steps.min(256))
                            .map(|d| self.map[i.wrapping_add_signed(d as isize * stride)])
                            .find(|&v| v != UNKNOWN)
                            == Some(255)
                    });
                if enclosed {
                    seeds.push(i);
                }
            }
        }
        for i in seeds {
            for j in [i - 1, i + 1, i, i - self.w, i + self.w] {
                if self.map[j] == UNKNOWN {
                    self.map[j] = GAP;
                }
            }
        }
        Ok(())
    }

    // Explicit samples can reopen even a fully opaque patch. Thin lines and
    // mixed pixels stay unknown; unrelated colours keep their original label.
    fn sample_background(
        &mut self,
        sample: MatteBackgroundSample,
        cancel: &AtomicBool,
    ) -> Result<(), AiError> {
        let (x, y, r) = circle(sample, self.w, self.h);
        let color = self.color(x, y);
        let light = color[0].max(color[1]).max(color[2]);
        for row in y.saturating_sub(r)..=(y + r).min(self.h - 1) {
            check_cancel(cancel)?;
            let dx = (r * r - row.abs_diff(y).pow(2)).isqrt();
            for col in x.saturating_sub(dx)..=(x + dx).min(self.w - 1) {
                let i = row * self.w + col;
                if self.map[i] <= GAP {
                    continue;
                }
                let pixel = self.color(col, row);
                let d = distance(color, pixel);
                let chroma = chroma_distance(color, pixel);
                if (col == x && row == y)
                    || (row.abs_diff(y).pow(2) + col.abs_diff(x).pow(2) < r * r
                        && d <= 5 + light / 20
                        && chroma <= 4 + i16::from(light / 26)
                        && self.flat(col, row, 1, pixel, 4)
                        && self.flat(col, row, 3, pixel, 6))
                {
                    self.map[i] = GAP;
                } else if d <= 12 + light / 7 && chroma <= 6 + i16::from(light / 25) {
                    self.map[i] = UNKNOWN;
                }
            }
        }
        Ok(())
    }
}
