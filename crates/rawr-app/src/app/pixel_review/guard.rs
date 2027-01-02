//! Compare the developed result against the same image without one portrait
//! edit. A single clipped highlight or a flat patch is insufficient evidence.
use rawr_ai::PeopleMaskPart;
use rawr_core::{AiMaskSource, LocalMask};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Risk {
    Texture,
    Eyes,
    Teeth,
}

#[derive(Debug)]
pub(super) struct Finding {
    pub index: usize,
    pub risk: Risk,
    pub point: [f32; 2],
    pub percent: u32,
}

impl Finding {
    pub fn label(&self) -> String {
        match self.risk {
            Risk::Texture => tr_format!("Texture reduced by {0}%", self.percent),
            Risk::Eyes => tr_format!("Eyes lifted by {0} points", self.percent),
            Risk::Teeth => tr_format!("Teeth lifted by {0} points", self.percent),
        }
    }
}

pub(super) fn screen(m: &LocalMask) -> Option<Risk> {
    if !m.enabled || m.opacity <= 0. {
        return None;
    }
    let a = &m.adjustments;
    if a.exposure > 0.
        || a.whites > 0.
        || a.shadows > 0.
        || a.highlights > 0.
        || a.curve_midtone > 0.
    {
        for s in &m.sub_masks {
            if let Some(AiMaskSource::People { parts, .. }) = s.ai_source() {
                if parts.iter().all(|p| {
                    matches!(
                        p,
                        PeopleMaskPart::Eyes
                            | PeopleMaskPart::EyeSclera
                            | PeopleMaskPart::IrisPupil
                    )
                }) && !parts.is_empty()
                {
                    return Some(Risk::Eyes);
                }
                if parts.as_slice() == [PeopleMaskPart::Teeth] {
                    return Some(Risk::Teeth);
                }
            }
        }
    }
    (a.skin_smooth > 0. || a.texture < 0. || a.clarity < 0. || a.denoise > 0.)
        .then_some(Risk::Texture)
}

fn luma(px: &[u16], i: usize) -> f32 {
    let p = &px[4 * i..];
    (p[0] as f32 * 0.2126 + p[1] as f32 * 0.7152 + p[2] as f32 * 0.0722) / 65535.
}

fn texture(px: &[u16], i: usize, w: usize) -> f32 {
    let avg = (luma(px, i - w) + luma(px, i - 1) + luma(px, i + 1) + luma(px, i + w)) * 0.25;
    (luma(px, i) - avg).abs().min(0.10)
}

#[derive(Default)]
struct Region {
    samples: u32,
    coords: [usize; 2],
    before: f32,
    after: f32,
}
impl Region {
    fn score(&self, risk: Risk) -> Option<f32> {
        if self.samples < 16 {
            return None;
        }
        let n = self.samples as f32;
        let (before, after) = (self.before / n, self.after / n);
        match risk {
            Risk::Texture if before > 0.008 && after < before * 0.58 => Some(1. - after / before),
            Risk::Eyes | Risk::Teeth if after > 0.82 && after - before > 0.17 => {
                Some(after - before)
            }
            _ => None,
        }
    }
}

pub(super) fn measure(
    index: usize,
    risk: Risk,
    size: [usize; 2],
    without: &[u16],
    edited: &[u16],
) -> Option<Finding> {
    let [w, h] = size;
    if w < 3
        || h < 3
        || w.checked_mul(h)?.checked_mul(4)? != without.len()
        || edited.len() != without.len()
    {
        return None;
    }
    let mut best = None;
    let mut top = 0.;
    let side = (w.max(h) / 48).clamp(12, 128);
    for y0 in (1..h - 1).step_by(side) {
        for x0 in (1..w - 1).step_by(side) {
            let mut tile = Region::default();
            for y in y0..(y0 + side).min(h - 1) {
                for x in x0..(x0 + side).min(w - 1) {
                    let i = y * w + x;
                    let original = luma(without, i);
                    let current = luma(edited, i);
                    if (current - original).abs() < 0.002 {
                        continue;
                    }
                    let (a, b) = match risk {
                        Risk::Texture => (texture(without, i, w), texture(edited, i, w)),
                        _ => (original, current),
                    };
                    tile.samples += 1;
                    tile.coords[0] += x;
                    tile.coords[1] += y;
                    tile.before += a;
                    tile.after += b;
                }
            }
            if let Some(score) = tile.score(risk)
                && score > top
            {
                top = score;
                best = Some(Finding {
                    index,
                    risk,
                    point: std::array::from_fn(|i| {
                        (tile.coords[i] as f32 / tile.samples as f32 + 0.5) / size[i] as f32
                    }),
                    percent: (score * 100.).round() as u32,
                });
            }
        }
    }
    best
}
