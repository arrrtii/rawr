//! Cross-frame registration for burst photos. All coordinates are normalized
//! to the developed, uncropped Compose base, independent of preview size.
mod detail;
mod detail_eval;
mod faces;
mod registration;

pub use detail::{
    DetailMatch, DetailMetrics, DetailRejection, align_detail, detail_sharpness,
    refine_detail_patch,
};
pub use faces::{Expression, expression, match_faces};
use image::RgbaImage;
use rawr_core::{
    ComposeLayer, ComposeLayerKind, ComposeLayerMask, LayerTransform,
    MAX_COMPOSE_DECOMPRESSED_BYTES,
};
use rayon::prelude::*;
pub use registration::{align_background, align_face};
use std::sync::Arc;

#[cfg(test)]
mod tests;

fn valid([x, y, u, v]: [f32; 4]) -> bool {
    x >= 0. && y >= 0. && u <= 1. && v <= 1. && u - x > 0.0001 && v - y > 0.0001
}

fn geometry([x, y, u, v]: [f32; 4]) -> [f32; 4] {
    [(x + u) * 0.5, (y + v) * 0.5, u - x, v - y]
}

fn sample(frame: &RgbaImage, [u, v]: [f32; 2]) -> [f32; 3] {
    let w = frame.width();
    let h = frame.height();
    let x = (u * w as f32 - 0.5).clamp(0., (w - 1) as f32);
    let y = (v * h as f32 - 0.5).clamp(0., (h - 1) as f32);
    let i = x as u32;
    let j = y as u32;
    let a = x - i as f32;
    let b = y - j as f32;
    let row = |r| {
        let p = frame.get_pixel(i, r);
        let q = frame.get_pixel((i + 1).min(w - 1), r);
        std::array::from_fn::<_, 3, _>(|k| p[k] as f32 * (1. - a) + q[k] as f32 * a)
    };
    let top = row(j);
    let bottom = row((j + 1).min(h - 1));
    std::array::from_fn(|k| top[k] * (1. - b) + bottom[k] * b)
}

fn cubic_weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    ]
}

fn sample_bicubic(frame: &RgbaImage, [u, v]: [f32; 2]) -> [f32; 3] {
    let w = frame.width() as i32;
    let h = frame.height() as i32;
    let x = (u * w as f32 - 0.5).clamp(0., (w - 1) as f32);
    let y = (v * h as f32 - 0.5).clamp(0., (h - 1) as f32);
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let wx = cubic_weights(x - ix as f32);
    let wy = cubic_weights(y - iy as f32);
    let mut out = [0.0f32; 3];
    for (dy_i, &wy_v) in wy.iter().enumerate() {
        let py = (iy + dy_i as i32 - 1).clamp(0, h - 1) as u32;
        let mut row = [0.0f32; 3];
        for (dx_i, &wx_v) in wx.iter().enumerate() {
            let px = (ix + dx_i as i32 - 1).clamp(0, w - 1) as u32;
            let p = frame.get_pixel(px, py);
            for k in 0..3 {
                row[k] += p[k] as f32 * wx_v;
            }
        }
        for k in 0..3 {
            out[k] += row[k] * wy_v;
        }
    }
    out.map(|c| c.clamp(0., 255.))
}

fn luma([r, g, b]: [f32; 3]) -> f32 {
    0.213 * r + 0.715 * g + 0.072 * b
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PatchKind {
    Face,
    Background,
    Detail,
}

/// Destination -> donor mapping around the destination rectangle center.
#[derive(Clone, Copy, Debug)]
pub struct Patch {
    area: [f32; 4],
    origin: [f32; 2],
    scale: [f32; 2],
    angle: f32,
    aspect: f32,
    bias: [f32; 3],
    kind: PatchKind,
    pub quality: f32,
}

impl Patch {
    /// Identity registration for a reconstruction in the same coordinate system.
    pub fn from_fill(area: [f32; 4]) -> Option<Self> {
        let [x, y, _, _] = geometry(area);
        valid(area).then_some(Self {
            area,
            origin: [x, y],
            scale: [1., 1.],
            angle: 0.,
            aspect: 1.,
            bias: [0.; 3],
            kind: PatchKind::Background,
            quality: 0.,
        })
    }

    /// Identity registration for a local detail patch with soft elliptical feathering.
    pub fn from_detail(area: [f32; 4]) -> Option<Self> {
        let mut patch = Self::from_fill(area)?;
        patch.kind = PatchKind::Detail;
        Some(patch)
    }

    /// Map a normalized position in the base photograph to the aligned donor.
    /// Points outside the donor are intentionally left unclamped.
    pub fn map(&self, uv: [f32; 2]) -> [f32; 2] {
        let [x, y, _, _] = geometry(self.area);
        let (sin, cos) = self.angle.sin_cos();
        let dx = (uv[0] - x) * self.scale[0];
        let dy = (uv[1] - y) * self.scale[1];
        [
            self.origin[0] + cos * dx - sin * dy / self.aspect,
            self.origin[1] + sin * dx * self.aspect + cos * dy,
        ]
    }

    fn feather(&self, [u, v]: [f32; 2]) -> u8 {
        let [x, y, w, h] = geometry(self.area);
        let dx = 2. * (u - x).abs() / w;
        let dy = 2. * (v - y).abs() / h;
        let t = match self.kind {
            PatchKind::Face | PatchKind::Detail => (1. - dx.hypot(dy)) / 0.28,
            PatchKind::Background => (1. - dx.max(dy)) / 0.12,
        }
        .clamp(0., 1.);
        (255. * t * t * (3. - 2. * t)).round() as u8
    }

    /// Sample only the donor pixels covered by the patch. A linked local mask
    /// remains independently paintable and follows later layer transforms.
    pub fn layer(&self, source: &RgbaImage, name: String) -> Option<ComposeLayer> {
        let [x, y, w, h] = geometry(self.area);
        if source.width().min(source.height()) == 0 {
            return None;
        }
        let width = (w * self.scale[0] * source.width() as f32).round().max(1.) as u32;
        let height = (h * self.scale[1] * source.height() as f32).round().max(1.) as u32;
        let count = (width as usize).checked_mul(height as usize)?;
        if count > MAX_COMPOSE_DECOMPRESSED_BYTES / 4 {
            return None;
        }
        let mut pixels = vec![0; count * 4];
        let mut mask = vec![0; count];
        pixels
            .par_chunks_exact_mut(4)
            .zip(mask.par_iter_mut())
            .enumerate()
            .for_each(|(i, (out, alpha))| {
                let uv = [
                    self.area[0] + ((i % width as usize) as f32 + 0.5) * w / width as f32,
                    self.area[1] + ((i / width as usize) as f32 + 0.5) * h / height as f32,
                ];
                let mapped = self.map(uv);
                if mapped.iter().any(|c| !(0.0..=1.0).contains(c)) {
                    return;
                }
                let rgb = if self.kind == PatchKind::Detail {
                    sample_bicubic(source, mapped)
                } else {
                    sample(source, mapped)
                };
                for k in 0..3 {
                    out[k] = (rgb[k] + self.bias[k]).round().clamp(0., 255.) as u8;
                }
                out[3] = 255;
                *alpha = self.feather(uv);
            });
        if mask.iter().all(|&a| a == 0) {
            return None;
        }
        Some(ComposeLayer {
            id: String::new(),
            name,
            transform: LayerTransform {
                offset_uv: [x - 0.5, y - 0.5],
                scale: [w, h],
                ..Default::default()
            },
            mask: Some(ComposeLayerMask::new(width, height, mask)),
            kind: ComposeLayerKind::PixelLayer {
                width,
                height,
                rgba8: Arc::new(pixels),
            },
            ..Default::default()
        })
    }
}
