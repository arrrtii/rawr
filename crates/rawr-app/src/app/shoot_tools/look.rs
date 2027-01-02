//! Fit bounded, editable Develop adjustments to robust display-referred measurements.
use super::{AI_MASK_DIM, Image, check_capacity};
use crate::i18n::tr;
use rawr_ai::{GeneratedMask, ModelManager};
use rawr_core::{
    AiMaskSource, EditRecipe, LocalAdjustments, LocalMask, MaskCombineOp, PeopleMaskPart,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Options {
    pub exposure: bool,
    pub contrast: bool,
    pub wb: bool,
    pub palette: bool,
    pub shadows: bool,
    pub skin: bool,
    pub separation: bool,
    pub amount: f32,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            exposure: true,
            contrast: true,
            wb: true,
            palette: true,
            shadows: true,
            skin: false,
            separation: false,
            amount: 0.8,
        }
    }
}

#[derive(Default, Clone, Copy)]
pub(super) struct Color {
    pub light: f32,
    pub warmth: f32,
    pub tint: f32,
    pub saturation: f32,
}
fn color([r, g, b]: [f32; 3]) -> Color {
    let light = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let max = r.max(g).max(b);
    Color {
        light,
        warmth: ((r + 0.04) / (b + 0.04)).log2(),
        tint: (((r + 0.04) * (b + 0.04)).sqrt() / (g + 0.04)).log2(),
        saturation: (max - r.min(g).min(b)) / (max + 0.04),
    }
}
fn normalized(px: &[u16]) -> [f32; 3] {
    [
        px[0] as f32 / 65535.,
        px[1] as f32 / 65535.,
        px[2] as f32 / 65535.,
    ]
}

#[derive(Default)]
struct Average {
    sum: [f32; 3],
    n: f32,
}
impl Average {
    fn push(&mut self, c: [f32; 3], weight: f32) {
        self.n += weight;
        for (total, sample) in self.sum.iter_mut().zip(c) {
            *total += sample * weight;
        }
    }
    fn value(&self) -> Option<Color> {
        (self.n >= 8.).then(|| color(self.sum.map(|x| x / self.n)))
    }
}

#[derive(Default)]
pub(super) struct Stats {
    pub mid: f32,
    pub range: f32,
    pub dark: f32,
    pub cast: Color,
    pub sat: f32,
    bands: [(f32, u32); 8],
    pub clips: [f32; 2],
}

impl Stats {
    pub fn from_frame(frame: &Image) -> Self {
        let mut hist = [0u32; 256];
        let mut neutral = Average::default();
        let mut out = Self::default();
        let mut count = 0u32;
        for px in frame
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .step_by((frame.pixels.len() / 4 / 180_000).max(1))
        {
            let c = normalized(px);
            let col = color(c);
            hist[(col.light * 255.).round().clamp(0., 255.) as usize] += 1;
            count += 1;
            out.sat += col.saturation;
            if (0.08..0.94).contains(&col.light) {
                neutral.push(c, (1. - col.saturation).powi(4));
            }
            if col.saturation > 0.08 {
                let [r, g, b] = c;
                let hue = (1.73205 * (g - b))
                    .atan2(2. * r - g - b)
                    .to_degrees()
                    .rem_euclid(360.);
                let k = match hue {
                    x if !(15.0..330.).contains(&x) => 0,
                    x if x < 45. => 1,
                    x if x < 90. => 2,
                    x if x < 150. => 3,
                    x if x < 210. => 4,
                    x if x < 255. => 5,
                    x if x < 300. => 6,
                    _ => 7,
                };
                out.bands[k].0 += col.saturation;
                out.bands[k].1 += 1;
            }
        }
        let percentile = |p: f32| {
            let mut n = 0;
            hist.iter()
                .position(|v| {
                    n += *v;
                    n as f32 >= p * count as f32
                })
                .unwrap_or(255) as f32
                / 255.
        };
        out.mid = percentile(0.5);
        out.dark = percentile(0.1);
        out.range = percentile(0.9) - out.dark;
        out.cast = neutral.value().unwrap_or_default();
        out.sat /= count.max(1) as f32;
        out.clips = [
            (hist[0] + hist[1]) as f32 / count.max(1) as f32,
            (hist[254] + hist[255]) as f32 / count.max(1) as f32,
        ];
        out
    }
}

struct Region {
    inside: Color,
    outside: Color,
    mask: GeneratedMask,
    source: AiMaskSource,
}
fn region(frame: &Image, source: AiMaskSource, models: &ModelManager) -> Option<Region> {
    let mask = rawr_ai::recompute_ai_masks_from_sources(
        &frame.pixels,
        frame.w,
        frame.h,
        &[&source],
        AI_MASK_DIM,
        models,
    )
    .pop()?;
    let (inside, outside) = sample(frame, &mask);
    Some(Region {
        inside: inside?,
        outside: outside?,
        mask,
        source,
    })
}
pub(super) fn sample(frame: &Image, mask: &GeneratedMask) -> (Option<Color>, Option<Color>) {
    let mut inside = Average::default();
    let mut outside = Average::default();
    let w = frame.w as usize;
    let mw = mask.width as usize;
    if mw == 0 || mask.height == 0 || mask.alpha_r8.len() != mw.saturating_mul(mask.height as usize)
    {
        return (None, None);
    }
    for (i, p) in frame
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .step_by(3)
    {
        let j = (i / w * mask.height as usize / frame.h as usize) * mw + (i % w) * mw / w;
        let a = mask.alpha_r8[j] as f32 / 255.;
        if a >= 0.65 {
            inside.push(normalized(p), a);
        } else if a < 0.15 {
            outside.push(normalized(p), 1. - a);
        }
    }
    (inside.value(), outside.value())
}

pub(super) struct Measures {
    pub stats: Stats,
    skin: Option<Region>,
    subject: Option<Region>,
}

fn ev(x: f32, y: f32) -> f32 {
    2.1 * ((x + 0.035) / (y + 0.035)).log2()
}
impl Measures {
    pub fn new(image: &Image, opts: Options, models: &ModelManager) -> Self {
        let skin = if opts.skin && !image.faces(models).is_empty() {
            region(
                image,
                AiMaskSource::People {
                    parts: vec![PeopleMaskPart::FaceSkin],
                    person_index: None,
                },
                models,
            )
        } else {
            None
        };
        let subject = if opts.separation {
            region(
                image,
                AiMaskSource::Target {
                    target_id: "subject".into(),
                },
                models,
            )
        } else {
            None
        };
        Self {
            stats: Stats::from_frame(image),
            skin,
            subject,
        }
    }
    pub fn fit(
        self,
        reference: &Self,
        opts: Options,
        recipe: &mut EditRecipe,
    ) -> Result<Vec<String>, String> {
        let mut notes = Vec::new();
        let (r, t) = (&reference.stats, &self.stats);
        let a = opts.amount;
        let global = |on: bool, value: f32, limit: f32| {
            if on {
                a * value.clamp(-limit, limit)
            } else {
                0.
            }
        };
        let exposure = global(opts.exposure, ev(r.mid, t.mid), 2.);
        let temp = global(opts.wb, (r.cast.warmth - t.cast.warmth) * 95., 35.);
        let tint = global(opts.wb, (r.cast.tint - t.cast.tint) * 160., 30.);
        let sat = global(opts.palette, (r.sat - t.sat) * 95., 32.);
        let contrast = global(
            opts.contrast,
            ((r.range + 0.05) / (t.range + 0.05)).log2() * 58.,
            40.,
        );
        let dark = global(
            opts.shadows,
            ((r.dark - r.mid) - (t.dark - t.mid)) * 130.,
            32.,
        );
        let adjust = |dst: &mut f32, delta: f32| {
            if delta.abs() > 0.05 {
                *dst = (*dst + delta).clamp(-100., 100.)
            }
        };
        if exposure.abs() > 0.001 {
            recipe.exposure = (recipe.exposure + exposure).clamp(-5., 5.);
        }
        adjust(&mut recipe.temperature, temp);
        adjust(&mut recipe.tint, tint);
        adjust(&mut recipe.contrast, contrast);
        adjust(&mut recipe.shadows, dark);
        adjust(&mut recipe.saturation, sat);
        if opts.palette {
            for (i, (&(rs, rn), &(ts, tn))) in r.bands.iter().zip(&t.bands).enumerate() {
                if rn >= 40 && tn >= 40 {
                    adjust(
                        &mut recipe.hsl.saturation[i],
                        (a * (rs / rn as f32 - ts / tn as f32) * 90. - sat).clamp(-25., 25.),
                    );
                }
            }
        }
        notes.push(format!(
            "{} {:+.2} EV   {} {:+.0}   {} {:+.0} / {:+.0}",
            tr("Exposure"),
            exposure,
            tr("Contrast"),
            contrast,
            tr("WB"),
            temp,
            tint
        ));
        let mut add = Vec::new();
        let mut layer = |name: &str, v: Region, adj: LocalAdjustments, notes: &mut Vec<String>| {
            if adj.exposure.abs() < 0.015
                && adj.temperature.abs() + adj.tint.abs() + adj.saturation.abs() < 0.8
            {
                return;
            }
            add.push(LocalMask {
                id: LocalMask::fresh_id(),
                name: name.into(),
                adjustments: adj,
                sub_masks: vec![
                    v.mask
                        .into_submask_with_source(MaskCombineOp::Add, Some(v.source)),
                ],
                ..Default::default()
            });
            notes.push(name.into());
        };
        if opts.separation {
            if let (Some(x), Some(y)) = (&reference.subject, self.subject) {
                let e = a
                    * (ev(x.inside.light, x.outside.light) - ev(y.inside.light, y.outside.light))
                        .clamp(-1., 1.);
                layer(
                    tr("Match subject brightness"),
                    y,
                    LocalAdjustments {
                        exposure: e,
                        ..Default::default()
                    },
                    &mut notes,
                );
            } else {
                notes.push(tr("No clear subject and background pair").into());
            }
        }
        if opts.skin {
            if let (Some(x), Some(y)) = (&reference.skin, self.skin) {
                let (s, d) = (x.inside, y.inside);
                let adj = LocalAdjustments {
                    temperature: (a * (s.warmth - d.warmth) * 95. - temp).clamp(-20., 20.),
                    tint: (a * (s.tint - d.tint) * 160. - tint).clamp(-20., 20.),
                    saturation: (a * (s.saturation - d.saturation) * 95. - sat).clamp(-20., 20.),
                    ..Default::default()
                };
                layer(tr("Match skin tones"), y, adj, &mut notes);
            } else {
                notes.push(tr("No face skin pair").into());
            }
        }
        check_capacity(recipe, &add)?;
        recipe.masks.extend(add);
        Ok(notes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_fit_respects_unselected_controls() {
        let m = |v| Measures {
            stats: Stats {
                mid: v,
                sat: v,
                ..Default::default()
            },
            skin: None,
            subject: None,
        };
        let mut r = EditRecipe {
            exposure: 0.5,
            ..Default::default()
        };
        let opts = Options {
            palette: false,
            shadows: false,
            ..Default::default()
        };
        m(0.1).fit(&m(0.7), opts, &mut r).unwrap();
        assert_eq!(
            r,
            EditRecipe {
                exposure: 2.1,
                ..Default::default()
            }
        );
        let before = r.clone();
        m(0.4).fit(&m(0.4), opts, &mut r).unwrap();
        assert_eq!(r, before);
    }
}
