//! Small, exposure-independent searches at painted positions after face alignment.
//! Reject flat patches, competing peaks, and motion outside the search window.
use egui::{Vec2, vec2};
use image::RgbaImage;
use rawr_ai::burst::Patch;

fn size(frame: &RgbaImage) -> Vec2 {
    vec2(frame.width() as f32, frame.height() as f32)
}

fn luminance(frame: &RgbaImage, p: Vec2) -> Option<f32> {
    let v = p - Vec2::splat(0.5);
    if v.x < 0.
        || v.y < 0.
        || v.x >= (frame.width() - 1) as f32
        || v.y >= (frame.height() - 1) as f32
    {
        return None;
    }
    let (x, y) = (v.x as u32, v.y as u32);
    let at = |i, j| {
        let [r, g, b, _] = frame.get_pixel(i, j).0;
        0.213 * r as f32 + 0.715 * g as f32 + 0.072 * b as f32
    };
    let row = |j| at(x, j) * (1. - v.x.fract()) + at(x + 1, j) * v.x.fract();
    Some(row(y) * (1. - v.y.fract()) + row(y + 1) * v.y.fract())
}

const PIXELS: usize = 49;
struct Pattern {
    base: [f32; PIXELS],
    locations: [Vec2; PIXELS],
}

impl Pattern {
    fn new(
        frame: &RgbaImage,
        target: &RgbaImage,
        patch: Patch,
        center: Vec2,
        step: f32,
    ) -> Option<Self> {
        let mut pattern = Self {
            base: [0.; PIXELS],
            locations: [Vec2::ZERO; PIXELS],
        };
        let mut mean = 0.;
        let dims = size(frame);
        for i in 0..PIXELS {
            let p = center * dims + vec2((i % 7) as f32 - 3., (i / 7) as f32 - 3.) * step;
            pattern.base[i] = luminance(frame, p)?;
            pattern.locations[i] = Vec2::from(patch.map((p / dims).into())) * size(target);
            mean += pattern.base[i] / PIXELS as f32;
        }
        let mut variance = 0.;
        for v in &mut pattern.base {
            *v -= mean;
            variance += *v * *v;
        }
        if variance < 16. * PIXELS as f32 {
            return None;
        }
        for v in &mut pattern.base {
            *v /= variance.sqrt();
        }
        Some(pattern)
    }

    fn correlation(&self, frame: &RgbaImage, offset: Vec2) -> f32 {
        let mut sum = 0.;
        let mut sum_sq = 0.;
        let mut dot = 0.;
        for (&a, &p) in self.base.iter().zip(&self.locations) {
            let Some(b) = luminance(frame, p + offset) else {
                return -1.;
            };
            sum += b;
            sum_sq += b * b;
            dot += a * b;
        }
        let variance = sum_sq - sum * sum / PIXELS as f32;
        if variance < 9. * PIXELS as f32 {
            return -1.;
        }
        (dot / variance.sqrt()).min(1.)
    }

    fn best(&self, frame: &RgbaImage, step: f32) -> Option<(Vec2, f32)> {
        let mut offset = Vec2::ZERO;
        let mut score = -1.;
        let mut candidates = [(Vec2::ZERO, -1.); 81];
        for (i, c) in candidates.iter_mut().enumerate() {
            let point = vec2((i % 9) as f32 - 4., (i / 9) as f32 - 4.) * step;
            let value = self.correlation(frame, point);
            *c = (point, value);
            if value > score {
                offset = point;
                score = value;
            }
        }
        if score < 0.52 {
            return None;
        }
        for delta in [step * 0.5, step * 0.25] {
            let center = offset;
            for x in -1..=1 {
                for y in -1..=1 {
                    let p = center + vec2(x as f32, y as f32) * delta;
                    let value = self.correlation(frame, p);
                    if value > score {
                        offset = p;
                        score = value;
                    }
                }
            }
        }
        if score < 0.80 || offset.abs().max_elem() > step * 4.25 {
            return None;
        }
        let ambiguous = candidates.into_iter().any(|(p, similarity)| {
            (p - offset).length() > step * 2.5 && similarity >= score - 0.025
        });
        (!ambiguous).then_some((offset / size(frame), score))
    }
}

pub(super) fn find(
    source: &RgbaImage,
    target: &RgbaImage,
    pose: Patch,
    center: Vec2,
    face_width: f32,
    target_width: f32,
) -> Option<(Vec2, f32)> {
    let step = (target_width * 0.014).clamp(1., 4.);
    // Widen the context around an untextured gap to include its boundaries.
    for scale in [0.02, 0.045] {
        let spacing = (face_width * scale).clamp(1.2, 10.);
        if let Some(pattern) = Pattern::new(source, target, pose, center, spacing)
            && let Some(best) = pattern.best(target, step)
        {
            return Some(best);
        }
    }
    None
}
