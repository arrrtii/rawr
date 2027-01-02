//! Promptable bounding-box Object Selection (`MobileSAM` / `SubjectSegmentation` box-crop)
//! and dual-model multi-part Portrait/People semantic masking (`SegFormer-B5 Face Parsing`
//! with YuNet high-res face cropping + `SegFormer-B2 Human/Clothes`), each with fast,
//! edge-aware pure-Rust offline fallbacks.

mod grabcut;
mod object_select;
mod people_offline;
mod people_parts;
mod portrait;
mod recompute;

use crate::masks::smoothstep;

#[cfg(test)]
pub(crate) use object_select::prepare_object_prompt;
pub use object_select::{ObjectPromptInput, generate_object_box_mask, generate_object_prompt_mask};
#[cfg(any(feature = "onnx", test))]
pub(crate) use people_parts::people_part_class_indices;
pub use people_parts::{
    generate_people_part_mask, generate_people_parts_batch, generate_people_parts_batch_for_person,
};
pub use portrait::{
    DetectedPerson, detect_face_blemish_spots, detect_portrait_people, generate_under_eyes_mask,
    portrait_descriptor,
};
pub use rawr_core::{ObjectPromptPoint, PeopleMaskPart};
pub use recompute::{
    mask_coverage_fraction, recompute_ai_mask_from_source, recompute_ai_masks_from_sources,
    recompute_stale_ai_masks_for_recipe, union_generated_masks,
};

fn normalize_box_uv(box_uv: [f32; 4]) -> [f32; 4] {
    let u0 = box_uv[0].min(box_uv[2]).clamp(0.0, 1.0);
    let v0 = box_uv[1].min(box_uv[3]).clamp(0.0, 1.0);
    let u1 = box_uv[0].max(box_uv[2]).clamp(0.0, 1.0);
    let v1 = box_uv[1].max(box_uv[3]).clamp(0.0, 1.0);
    [u0, v0, u1, v1]
}

fn downsample_rgba16_rgb_luma(
    rgba16_srgb: &[u16],
    src_w: usize,
    src_h: usize,
    w: usize,
    h: usize,
) -> (Vec<[f32; 3]>, Vec<f32>) {
    let n = w * h;
    let mut rgb = vec![[0.0f32; 3]; n];
    let mut luma = vec![0.0f32; n];
    let inv_u16 = 1.0 / 65535.0;

    for y in 0..h {
        let y0 = (y * src_h) / h;
        let y1 = (((y + 1) * src_h) / h).max(y0 + 1).min(src_h);
        for x in 0..w {
            let x0 = (x * src_w) / w;
            let x1 = (((x + 1) * src_w) / w).max(x0 + 1).min(src_w);

            let mut sum = [0.0f32; 3];
            let mut count = 0.0f32;
            for sy in y0..y1 {
                let row_base = sy * src_w;
                for sx in x0..x1 {
                    let idx = (row_base + sx) * 4;
                    sum[0] += rgba16_srgb[idx] as f32;
                    sum[1] += rgba16_srgb[idx + 1] as f32;
                    sum[2] += rgba16_srgb[idx + 2] as f32;
                    count += 1.0;
                }
            }

            let scale = inv_u16 / count.max(1.0);
            let r = (sum[0] * scale).clamp(0.0, 1.0);
            let g = (sum[1] * scale).clamp(0.0, 1.0);
            let b = (sum[2] * scale).clamp(0.0, 1.0);
            let i = y * w + x;
            rgb[i] = [r, g, b];
            luma[i] = 0.299 * r + 0.587 * g + 0.114 * b;
        }
    }

    (rgb, luma)
}

#[derive(Clone, Copy)]
struct DiagGaussian {
    mean: [f32; 3],
    inv_var: [f32; 3],
}

impl DiagGaussian {
    fn from_samples(samples: &[[f32; 3]], min_var: f32) -> Self {
        if samples.is_empty() {
            return Self {
                mean: [0.5; 3],
                inv_var: [1.0 / min_var; 3],
            };
        }
        let inv_n = 1.0 / samples.len() as f32;
        let mut mean = [0.0f32; 3];
        for s in samples {
            mean[0] += s[0];
            mean[1] += s[1];
            mean[2] += s[2];
        }
        mean[0] *= inv_n;
        mean[1] *= inv_n;
        mean[2] *= inv_n;

        let mut var = [0.0f32; 3];
        for s in samples {
            for c in 0..3 {
                let d = s[c] - mean[c];
                var[c] += d * d;
            }
        }
        Self {
            mean,
            inv_var: [
                1.0 / (var[0] * inv_n).max(min_var),
                1.0 / (var[1] * inv_n).max(min_var),
                1.0 / (var[2] * inv_n).max(min_var),
            ],
        }
    }

    fn from_weighted(rgb: &[[f32; 3]], weights: &[f32], min_var: f32) -> Self {
        let mut w_sum = 0.0f32;
        let mut mean = [0.0f32; 3];
        for (c, &wt) in rgb.iter().zip(weights.iter()) {
            if wt > 1e-5 {
                w_sum += wt;
                mean[0] += c[0] * wt;
                mean[1] += c[1] * wt;
                mean[2] += c[2] * wt;
            }
        }
        if w_sum <= 1e-5 {
            return Self {
                mean: [0.5; 3],
                inv_var: [1.0 / min_var; 3],
            };
        }
        let inv_w = 1.0 / w_sum;
        mean[0] *= inv_w;
        mean[1] *= inv_w;
        mean[2] *= inv_w;

        let mut var = [0.0f32; 3];
        for (c, &wt) in rgb.iter().zip(weights.iter()) {
            if wt > 1e-5 {
                for ch in 0..3 {
                    let d = c[ch] - mean[ch];
                    var[ch] += wt * d * d;
                }
            }
        }
        Self {
            mean,
            inv_var: [
                1.0 / (var[0] * inv_w).max(min_var),
                1.0 / (var[1] * inv_w).max(min_var),
                1.0 / (var[2] * inv_w).max(min_var),
            ],
        }
    }

    #[inline]
    fn dist(&self, c: [f32; 3]) -> f32 {
        let mut d2 = 0.0f32;
        for ch in 0..3 {
            let d = c[ch] - self.mean[ch];
            d2 += d * d * self.inv_var[ch];
        }
        d2.sqrt()
    }
}

/// Converts sRGB `[0, 1]` to approximate YCbCr (`Y in 0..255`, `Cb/Cr in 0..255`) and soft skin probability.
#[inline]
fn skin_likelihood(rgb: [f32; 3]) -> f32 {
    let r = rgb[0] * 255.0;
    let g = rgb[1] * 255.0;
    let b = rgb[2] * 255.0;

    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    let cb = 128.0 - 0.168_736 * r - 0.331_264 * g + 0.5 * b;
    let cr = 128.0 + 0.5 * r - 0.418_688 * g - 0.081_312 * b;

    // Soft Gaussian around canonical skin chrominance cluster (Cb ~ 103, Cr ~ 152).
    let d_cb = (cb - 103.0) / 21.0;
    let d_cr = (cr - 152.0) / 19.0;
    let chroma_p = (-0.5 * (d_cb * d_cb + d_cr * d_cr)).exp();
    let luma_ok = smoothstep(28.0, 62.0, y) * (1.0 - smoothstep(240.0, 255.0, y));
    let warm_ok = smoothstep(-8.0, 14.0, r - b);

    (chroma_p * luma_ok * warm_ok).clamp(0.0, 1.0)
}
