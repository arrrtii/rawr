//! Soft source separation in the developed photograph. We model illumination
//! by sampled chromaticity, tone and position. Unknown colors can stay unassigned.
use super::{AI_MASK_DIM, MAX_SOURCES, Map, Pin, Point, View};
use crate::i18n::tr;
use egui::{Color32, ColorImage};
use rawr_color::{REC2020_TO_SRGB, SRGB_TO_REC2020, linear_to_srgb, srgb_to_linear};
use rawr_core::{LocalAdjustments, LocalMask, MaskCombineOp, SubMask};
use std::sync::atomic::{AtomicBool, Ordering};

type Rgb = [f32; 3];

pub(super) struct Frame {
    width: usize,
    height: usize,
    rgb: Vec<Rgb>,
    // Precomputed once for every pixel. A drag only evaluates distances.
    features: Vec<Rgb>,
}

fn luma([r, g, b]: Rgb) -> f32 {
    0.2627 * r + 0.6780 * g + 0.0593 * b
}

fn features(rgb: Rgb) -> Rgb {
    let [r, g, b] = rgb;
    // The small floor damps chroma noise close to black. Relative color
    // separates warm and cool patches at different reflectances.
    let norm = (r + g + b + 0.012).recip();
    [(r - b) * norm, (0.5 * (r + b) - g) * norm, luma(rgb).sqrt()]
}

struct Seed {
    center: Point,
    sample: Rgb,
    spatial: f32,
    color: f32,
    tone: f32,
}

impl Seed {
    fn new(pin: &Pin, sample: Rgb) -> Self {
        let reach = 0.025 + 0.00975 * pin.reach;
        let tolerance = 0.033 + 0.0026 * pin.spill;
        let tone = if pin.shadow.is_some() {
            0.03 + 0.0016 * pin.spill
        } else {
            0.055 + 0.005 * pin.spill
        };
        Self {
            center: pin.uv,
            sample: features(sample),
            spatial: 1. / (reach * reach),
            color: 1. / (tolerance * tolerance),
            tone: 1. / (tone * tone),
        }
    }

    fn distance(&self, uv: Point, aspect: Point, feature: Rgb) -> f32 {
        let dx = (uv[0] - self.center[0]) * aspect[0];
        let dy = (uv[1] - self.center[1]) * aspect[1];
        let a = feature[0] - self.sample[0];
        let b = feature[1] - self.sample[1];
        let c = feature[2] - self.sample[2];
        self.spatial * (dx * dx + dy * dy) + self.color * (a * a + b * b) + self.tone * c * c
    }
}

struct Layer {
    alpha: Vec<u8>,
    adjustments: LocalAdjustments,
    source: usize,
    shifted: bool,
}

impl Layer {
    fn new(pin: &Pin, sample: Rgb, index: usize, len: usize) -> Self {
        let mut temperature = pin.temperature;
        let mut tint = pin.tint;
        if pin.neutralize {
            // Invert the channel ratios from apply_wb_shift in develop.wgsl.
            let [r, g, b] = sample.map(|x| x.max(0.001).log2());
            temperature += (b - r) / 0.013;
            tint += (g - 0.5 * (r + b)) / 0.0055;
        }
        Self {
            alpha: Vec::with_capacity(len),
            adjustments: LocalAdjustments {
                exposure: pin.exposure,
                temperature: temperature.clamp(-100., 100.),
                tint: tint.clamp(-100., 100.),
                ..Default::default()
            },
            source: index,
            shifted: false,
        }
    }

    fn into_mask(self, width: usize, height: usize) -> LocalMask {
        let name = if self.shifted {
            tr_format!("Shifted shadow {0}", self.source + 1)
        } else {
            tr_format!("Mapped light {0}", self.source + 1)
        };
        LocalMask {
            id: LocalMask::fresh_id(),
            name,
            auto_group: Some("light_mapping".into()),
            adjustments: self.adjustments,
            sub_masks: vec![SubMask::Raster {
                label: tr("Light Mapping").into(),
                width: width as u32,
                height: height as u32,
                alpha_r8: self.alpha,
                op: MaskCombineOp::Add,
                source: None,
                depth_selection: None,
                subject_edges: None,
            }],
            ..Default::default()
        }
    }

    // Same white-balance and exposure multipliers as Develop. The preview
    // estimates their effect on already tone-mapped pixels, so heavy grading
    // or clipped highlights can differ from applying the actual local masks.
    fn gains(&self) -> Rgb {
        let t = self.adjustments.temperature * 0.0065;
        let g = self.adjustments.tint * 0.0055;
        let mult = [
            (t + 0.45 * g).exp2(),
            (-0.55 * g).exp2(),
            (-t + 0.45 * g).exp2(),
        ];
        let norm = self.adjustments.exposure.exp2() / luma(mult);
        mult.map(|v| v * norm - 1.)
    }
}

impl Frame {
    pub(super) fn read(w: u32, h: u32, rgba: Vec<u16>, cancel: &AtomicBool) -> Option<Self> {
        if w == 0 || h == 0 || w.max(h) > AI_MASK_DIM {
            return None;
        }
        let (width, height) = (w as usize, h as usize);
        if rgba.len() != width * height * 4 {
            return None;
        }
        let mut rgb = Vec::with_capacity(width * height);
        let mut features_out = Vec::with_capacity(rgb.capacity());
        for row in rgba.chunks_exact(width * 4) {
            if cancel.load(Ordering::Acquire) {
                return None;
            }
            for &[r, g, b, _] in row.as_chunks::<4>().0 {
                let px =
                    SRGB_TO_REC2020.mul_vec([r, g, b].map(|v| srgb_to_linear(v as f32 / 65535.)));
                rgb.push(px);
                features_out.push(features(px));
            }
        }
        Some(Self {
            width,
            height,
            rgb,
            features: features_out,
        })
    }

    pub(super) fn preview_frame(&self) -> Self {
        let stride = self.width.max(self.height).div_ceil(352);
        let width = self.width.div_ceil(stride);
        let height = self.height.div_ceil(stride);
        let mut rgb = Vec::with_capacity(width * height);
        for y in (0..self.height).step_by(stride) {
            for x in (0..self.width).step_by(stride) {
                rgb.push(self.average(
                    x..(x + stride).min(self.width),
                    y..(y + stride).min(self.height),
                ));
            }
        }
        let features = rgb.iter().map(|&px| features(px)).collect();
        Self {
            width,
            height,
            rgb,
            features,
        }
    }

    fn average(&self, xs: std::ops::Range<usize>, ys: std::ops::Range<usize>) -> Rgb {
        let count = (xs.len() * ys.len()) as f32;
        let mut sum = [0.; 3];
        for y in ys {
            for x in xs.clone() {
                let px = self.rgb[y * self.width + x];
                for i in 0..3 {
                    sum[i] += px[i];
                }
            }
        }
        sum.map(|v| v / count)
    }

    fn sample(&self, uv: Point) -> Rgb {
        let radius = self.width.max(self.height) / 300;
        let bounds = |u: f32, size: usize| {
            let at = ((u * size as f32) as usize).min(size - 1);
            at.saturating_sub(radius)..(at + radius + 1).min(size)
        };
        self.average(bounds(uv[0], self.width), bounds(uv[1], self.height))
    }

    fn layers(&self, full: &Self, map: &Map, cancel: &AtomicBool) -> Option<Vec<Layer>> {
        if map.pins.len() > MAX_SOURCES {
            return None;
        }
        let mut layers = Vec::with_capacity(map.mask_count());
        if map.pins.is_empty() {
            return Some(layers);
        }
        let mut seeds = Vec::with_capacity(map.pins.len());
        for (i, pin) in map.pins.iter().enumerate() {
            let sample = full.sample(pin.uv);
            seeds.push(Seed::new(pin, sample));
            layers.push(Layer::new(pin, sample, i, self.rgb.len()));
        }
        let (w, h) = (self.width as f32, self.height as f32);
        let aspect = [w / w.max(h), h / w.max(h)];
        for (y, row) in self.features.chunks_exact(self.width).enumerate() {
            if cancel.load(Ordering::Acquire) {
                return None;
            }
            for (x, &feature) in row.iter().enumerate() {
                let uv = [(x as f32 + 0.5) / w, (y as f32 + 0.5) / h];
                let mut weights = [0.; MAX_SOURCES];
                let mut total = 0.;
                let mut best = f32::MAX;
                for (seed, weight) in seeds.iter().zip(&mut weights) {
                    let d = seed.distance(uv, aspect, feature);
                    best = best.min(d);
                    *weight = 1. / ((d + 0.04) * (d + 0.04));
                    total += *weight;
                }
                // Relative weights prevent double exposure between overlapping
                // lights. Absolute falloff leaves unrelated surfaces unchanged.
                let gain = 255. / ((1. + best * best) * total.max(1e-12));
                for (layer, weight) in layers.iter_mut().zip(weights) {
                    layer.alpha.push((weight * gain).round() as u8);
                }
            }
        }
        for (i, pin) in map.pins.iter().enumerate() {
            if let Some(to) = pin.shadow {
                let shifted = self.translate(&layers[i], pin.uv, to, cancel)?;
                layers.push(shifted);
            }
        }
        Some(layers)
    }

    fn translate(&self, src: &Layer, from: Point, to: Point, cancel: &AtomicBool) -> Option<Layer> {
        let dx = ((to[0] - from[0]) * self.width as f32).round() as isize;
        let dy = ((to[1] - from[1]) * self.height as f32).round() as isize;
        let mut alpha = vec![0; self.rgb.len()];
        // Develop blends in linear light. Invert the *blended* lift so soft
        // edges cancel exactly wherever a shifted shadow overlaps its source.
        // With f = 2^EV, (1+a(f-1)) * (1+b(1/f-1)) = 1 for b below.
        let lift = src.adjustments.exposure.exp2();
        let inverse: [u8; 256] = std::array::from_fn(|level| {
            let a = level as f32 / 255.;
            (255. * a * lift / (1. + a * (lift - 1.))).round() as u8
        });
        for (y, row) in alpha.chunks_exact_mut(self.width).enumerate() {
            if cancel.load(Ordering::Acquire) {
                return None;
            }
            let Some(sy) = y.checked_add_signed(-dy).filter(|&v| v < self.height) else {
                continue;
            };
            for (x, a) in row.iter_mut().enumerate() {
                if let Some(sx) = x.checked_add_signed(-dx).filter(|&v| v < self.width) {
                    *a = inverse[src.alpha[sy * self.width + sx] as usize];
                }
            }
        }
        Some(Layer {
            alpha,
            adjustments: LocalAdjustments {
                exposure: -src.adjustments.exposure,
                ..Default::default()
            },
            source: src.source,
            shifted: true,
        })
    }

    pub(super) fn masks(&self, map: &Map, cancel: &AtomicBool) -> Option<Vec<LocalMask>> {
        let layers = self.layers(self, map, cancel)?;
        if layers
            .iter()
            .any(|layer| layer.alpha.iter().all(|&a| a == 0))
        {
            return None;
        }
        Some(
            layers
                .into_iter()
                .map(|layer| layer.into_mask(self.width, self.height))
                .collect(),
        )
    }

    pub(super) fn render(&self, full: &Self, map: &Map, cancel: &AtomicBool) -> Option<ColorImage> {
        let layers = if map.view == View::Original {
            Vec::new()
        } else {
            self.layers(full, map, cancel)?
        };
        let gains: Vec<_> = layers.iter().map(Layer::gains).collect();
        let lut: [u8; 4096] =
            std::array::from_fn(|i| (linear_to_srgb(i as f32 / 4095.) * 255.).round() as u8);
        let mut pixels = Vec::with_capacity(self.rgb.len());
        for (y, row) in self.rgb.chunks_exact(self.width).enumerate() {
            if cancel.load(Ordering::Acquire) {
                return None;
            }
            for (x, &rgb) in row.iter().enumerate() {
                let index = y * self.width + x;
                let mut out = rgb;
                for (layer, gain) in layers.iter().zip(&gains) {
                    let a = layer.alpha[index] as f32 / 255.;
                    if map.view == View::Coverage {
                        if map.active == layer.source {
                            let overlay = if layer.shifted {
                                [0.07, 0.5, 0.95]
                            } else {
                                [1., 0.06, 0.02]
                            };
                            for i in 0..3 {
                                out[i] += (overlay[i] - out[i]) * a * 0.48;
                            }
                        }
                    } else {
                        for i in 0..3 {
                            out[i] *= 1. + gain[i] * a;
                        }
                    }
                }
                let [r, g, b] = REC2020_TO_SRGB
                    .mul_vec(out)
                    .map(|v| lut[(v.clamp(0., 1.) * 4095.).round() as usize]);
                pixels.push(Color32::from_rgb(r, g, b));
            }
        }
        Some(ColorImage::new([self.width, self.height], pixels))
    }
}
