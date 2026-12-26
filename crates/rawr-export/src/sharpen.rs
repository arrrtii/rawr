//! High-precision 16-bit output sharpening (separable Gaussian unsharp mask).

use crate::OutputSharpening;
use rayon::prelude::*;

/// Parameters for output-targeted unsharp masking in normalized `[0, 1]` sRGB space.
#[derive(Debug, Clone, Copy)]
struct SharpenParams {
    sigma: f32,
    amount: f32,
    threshold: f32,
}

impl OutputSharpening {
    fn params(self) -> Option<SharpenParams> {
        match self {
            Self::None => None,
            Self::Screen => Some(SharpenParams {
                sigma: 0.75,
                amount: 0.35,
                threshold: 0.008,
            }),
            Self::GlossyPaper => Some(SharpenParams {
                sigma: 1.15,
                amount: 0.55,
                threshold: 0.006,
            }),
            Self::MattePaper => Some(SharpenParams {
                sigma: 1.55,
                amount: 0.75,
                threshold: 0.004,
            }),
        }
    }
}

/// Builds a normalized 1D Gaussian kernel for `sigma`.
fn gaussian_kernel_1d(sigma: f32) -> (usize, Vec<f32>) {
    let radius = (sigma * 3.0).ceil().max(1.0) as usize;
    let len = radius * 2 + 1;
    let mut kernel = Vec::with_capacity(len);
    let two_sigma_sq = 2.0 * sigma * sigma;
    let mut sum = 0.0f32;
    for i in 0..len {
        let d = i as f32 - radius as f32;
        let w = (-(d * d) / two_sigma_sq).exp();
        kernel.push(w);
        sum += w;
    }
    for w in &mut kernel {
        *w /= sum;
    }
    (radius, kernel)
}

/// Applies output-targeted unsharp mask in 32-bit float precision directly on
/// an interleaved `RGBA16` buffer (preserving the alpha channel untouched).
pub(crate) fn apply_output_sharpening(
    rgba16: &mut [u16],
    width: u32,
    height: u32,
    mode: OutputSharpening,
) {
    let Some(params) = mode.params() else {
        return;
    };
    let w = width as usize;
    let h = height as usize;
    let Some(expected_len) = w.checked_mul(h).and_then(|px| px.checked_mul(4)) else {
        return;
    };
    if w < 2 || h < 2 || rgba16.len() != expected_len {
        return;
    }

    let inv_max = 1.0f32 / 65535.0;
    let (radius, kernel) = gaussian_kernel_1d(params.sigma);

    // Convert RGB channels to linear-indexed f32 buffer `[r, g, b]` per pixel.
    let mut src_rgb = vec![0.0f32; w * h * 3];
    src_rgb
        .par_chunks_exact_mut(w * 3)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &rgba16[y * w * 4..(y + 1) * w * 4];
            for x in 0..w {
                let s = x * 4;
                let d = x * 3;
                dst_row[d] = src_row[s] as f32 * inv_max;
                dst_row[d + 1] = src_row[s + 1] as f32 * inv_max;
                dst_row[d + 2] = src_row[s + 2] as f32 * inv_max;
            }
        });

    // Horizontal separable Gaussian blur pass.
    let mut horiz = vec![0.0f32; w * h * 3];
    horiz
        .par_chunks_exact_mut(w * 3)
        .enumerate()
        .for_each(|(y, out_row)| {
            let in_row = &src_rgb[y * w * 3..(y + 1) * w * 3];
            for x in 0..w {
                let mut acc = [0.0f32; 3];
                for (k_idx, &weight) in kernel.iter().enumerate() {
                    let sx = (x as isize + k_idx as isize - radius as isize)
                        .clamp(0, (w - 1) as isize) as usize;
                    let base = sx * 3;
                    acc[0] += in_row[base] * weight;
                    acc[1] += in_row[base + 1] * weight;
                    acc[2] += in_row[base + 2] * weight;
                }
                let base = x * 3;
                out_row[base] = acc[0];
                out_row[base + 1] = acc[1];
                out_row[base + 2] = acc[2];
            }
        });

    // Vertical Gaussian blur + thresholded unsharp mask writeback into RGBA16.
    let amount = params.amount;
    let threshold = params.threshold;
    rgba16
        .par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let orig_row = &src_rgb[y * w * 3..(y + 1) * w * 3];
            for x in 0..w {
                let mut blur = [0.0f32; 3];
                for (k_idx, &weight) in kernel.iter().enumerate() {
                    let sy = (y as isize + k_idx as isize - radius as isize)
                        .clamp(0, (h - 1) as isize) as usize;
                    let base = (sy * w + x) * 3;
                    blur[0] += horiz[base] * weight;
                    blur[1] += horiz[base + 1] * weight;
                    blur[2] += horiz[base + 2] * weight;
                }

                let o_base = x * 3;
                let d_base = x * 4;
                for c in 0..3 {
                    let orig = orig_row[o_base + c];
                    let diff = orig - blur[c];
                    let abs_diff = diff.abs();
                    let sharpened = if abs_diff > threshold {
                        let excess = diff.signum() * (abs_diff - threshold);
                        (orig + excess * amount).clamp(0.0, 1.0)
                    } else {
                        orig
                    };
                    dst_row[d_base + c] = (sharpened * 65535.0).round() as u16;
                }
            }
        });
}
