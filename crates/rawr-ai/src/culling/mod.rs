//! Smart photo culling: Focus/Blink quality scoring, 64-bit perceptual dHash
//! duplicate grouping, and local face detection + agglomerative person clustering.

mod duplicates;
mod faces;
mod quality;
#[cfg(test)]
mod tests;

pub use duplicates::{compute_dhash64, group_visual_duplicates, hamming_distance};
#[cfg(feature = "onnx")]
pub(crate) use faces::compute_face_embedding_16_from_rgb8;
pub use faces::{DetectedFace, cluster_faces, detect_faces, detect_faces_with_models};
pub use quality::{PhotoQualityScore, evaluate_photo_quality};

fn downsample_rgb8_for_culling(
    rgb8: &[u8],
    src_w: usize,
    src_h: usize,
    max_dim: usize,
) -> (usize, usize, Vec<f32>, Vec<[f32; 3]>) {
    let long_edge = src_w.max(src_h).max(1);
    let (w, h) = if long_edge <= max_dim {
        (src_w, src_h)
    } else {
        let scale = max_dim as f32 / long_edge as f32;
        (
            ((src_w as f32 * scale).round() as usize).max(3),
            ((src_h as f32 * scale).round() as usize).max(3),
        )
    };

    let n = w * h;
    let mut rgb = vec![[0.0f32; 3]; n];
    let mut luma = vec![0.0f32; n];
    let inv_255 = 1.0 / 255.0;

    for y in 0..h {
        let y0 = (y * src_h) / h;
        let y1 = (((y + 1) * src_h) / h).max(y0 + 1).min(src_h);
        for x in 0..w {
            let x0 = (x * src_w) / w;
            let x1 = (((x + 1) * src_w) / w).max(x0 + 1).min(src_w);

            let mut sum = [0.0f32; 3];
            let mut cnt = 0.0f32;
            for sy in y0..y1 {
                let row = sy * src_w;
                for sx in x0..x1 {
                    let base = (row + sx) * 3;
                    sum[0] += rgb8[base] as f32;
                    sum[1] += rgb8[base + 1] as f32;
                    sum[2] += rgb8[base + 2] as f32;
                    cnt += 1.0;
                }
            }
            let scale = inv_255 / cnt.max(1.0);
            let r = (sum[0] * scale).clamp(0.0, 1.0);
            let g = (sum[1] * scale).clamp(0.0, 1.0);
            let b = (sum[2] * scale).clamp(0.0, 1.0);
            let idx = y * w + x;
            rgb[idx] = [r, g, b];
            luma[idx] = 0.299 * r + 0.587 * g + 0.114 * b;
        }
    }

    (w, h, luma, rgb)
}

#[inline]
fn is_skin_pixel_f32(rgb: [f32; 3]) -> bool {
    let r = rgb[0] * 255.0;
    let g = rgb[1] * 255.0;
    let b = rgb[2] * 255.0;
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    let cb = 128.0 - 0.168_736 * r - 0.331_264 * g + 0.5 * b;
    let cr = 128.0 + 0.5 * r - 0.418_688 * g - 0.081_312 * b;
    y > 42.0 && (75.0..=129.0).contains(&cb) && (131.0..=176.0).contains(&cr) && r > b + 6.0
}
