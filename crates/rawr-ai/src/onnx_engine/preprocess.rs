//! Parallel bilinear/aspect/crop image and mask resampling helpers for ONNX inputs and outputs.

use rayon::prelude::*;

/// Bilinearly resizes an sRGB `RGBA16` image to `[1, 3, dst_h, dst_w]` normalized NCHW `f32`.
pub(super) fn resize_rgba16_to_nchw_f32(
    rgba16_srgb: &[u16],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Vec<f32> {
    let hw = dst_w * dst_h;
    let mut out = vec![0.0f32; 3 * hw];
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;
    let inv_u16 = 1.0 / 65535.0;
    let inv_std = [1.0 / std[0], 1.0 / std[1], 1.0 / std[2]];

    let (ch0, rest) = out.split_at_mut(hw);
    let (ch1, ch2) = rest.split_at_mut(hw);

    ch0.par_chunks_exact_mut(dst_w)
        .zip(ch1.par_chunks_exact_mut(dst_w))
        .zip(ch2.par_chunks_exact_mut(dst_w))
        .enumerate()
        .for_each(|(y, ((row_r, row_g), row_b))| {
            let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (src_h - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(src_h - 1);
            let wy = fy - y0 as f32;
            let wy0 = 1.0 - wy;

            let src_row0 = y0 * src_w;
            let src_row1 = y1 * src_w;

            for x in 0..dst_w {
                let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(src_w - 1);
                let wx = fx - x0 as f32;
                let wx0 = 1.0 - wx;

                let i00 = (src_row0 + x0) * 4;
                let i10 = (src_row0 + x1) * 4;
                let i01 = (src_row1 + x0) * 4;
                let i11 = (src_row1 + x1) * 4;

                let w00 = wx0 * wy0;
                let w10 = wx * wy0;
                let w01 = wx0 * wy;
                let w11 = wx * wy;

                let r = (rgba16_srgb[i00] as f32 * w00
                    + rgba16_srgb[i10] as f32 * w10
                    + rgba16_srgb[i01] as f32 * w01
                    + rgba16_srgb[i11] as f32 * w11)
                    * inv_u16;
                let g = (rgba16_srgb[i00 + 1] as f32 * w00
                    + rgba16_srgb[i10 + 1] as f32 * w10
                    + rgba16_srgb[i01 + 1] as f32 * w01
                    + rgba16_srgb[i11 + 1] as f32 * w11)
                    * inv_u16;
                let b = (rgba16_srgb[i00 + 2] as f32 * w00
                    + rgba16_srgb[i10 + 2] as f32 * w10
                    + rgba16_srgb[i01 + 2] as f32 * w01
                    + rgba16_srgb[i11 + 2] as f32 * w11)
                    * inv_u16;

                row_r[x] = (r - mean[0]) * inv_std[0];
                row_g[x] = (g - mean[1]) * inv_std[1];
                row_b[x] = (b - mean[2]) * inv_std[2];
            }
        });

    out
}

/// Resizes a binary/soft inpainting mask from `(src_w, src_h)` to `(dst_w, dst_h)`.
///
/// Uses area max-pooling whenever downsampling along either axis so thin 1–3 px strokes
/// (wires, power lines, hair strands) are never erased by bilinear averaging.
pub(super) fn resize_mask_maxpool_or_bilinear(
    src: &[f32],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    if src_w <= dst_w && src_h <= dst_h {
        return resize_f32_map_bilinear(src, src_w, src_h, dst_w, dst_h);
    }

    let mut out = vec![0.0f32; dst_w * dst_h];
    out.par_chunks_exact_mut(dst_w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let y0 = (y * src_h) / dst_h;
            let y1 = ((y + 1) * src_h).div_ceil(dst_h).max(y0 + 1).min(src_h);
            for (x, dst) in dst_row.iter_mut().enumerate() {
                let x0 = (x * src_w) / dst_w;
                let x1 = ((x + 1) * src_w).div_ceil(dst_w).max(x0 + 1).min(src_w);
                let mut max_v = 0.0f32;
                for sy in y0..y1 {
                    let row_off = sy * src_w;
                    for sx in x0..x1 {
                        let v = src[row_off + sx];
                        if v.is_finite() && v > max_v {
                            max_v = v;
                        }
                    }
                }
                *dst = max_v.clamp(0.0, 1.0);
            }
        });
    out
}

/// Bilinearly resizes a single-channel `f32` map from `(src_w, src_h)` to `(dst_w, dst_h)`.
pub(super) fn resize_f32_map_bilinear(
    src: &[f32],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    let mut out = vec![0.0f32; dst_w * dst_h];
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;

    for y in 0..dst_h {
        let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = fy - y0 as f32;
        let wy0 = 1.0 - wy;
        let r0 = y0 * src_w;
        let r1 = y1 * src_w;
        let dst_row = y * dst_w;

        for x in 0..dst_w {
            let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = fx - x0 as f32;
            let wx0 = 1.0 - wx;

            let v = src[r0 + x0] * (wx0 * wy0)
                + src[r0 + x1] * (wx * wy0)
                + src[r1 + x0] * (wx0 * wy)
                + src[r1 + x1] * (wx * wy);
            out[dst_row + x] = v.clamp(0.0, 1.0);
        }
    }

    out
}

/// Aspect-preserving resize of an sRGB `RGBA16` image so its longest edge equals
/// `max(dst_w, dst_h)` into tightly packed `[new_h, new_w, 3]` HWC `f32` in `[0.0, 255.0]`
/// (for rank-3 MobileSAM encoders that perform normalization and 1024x1024 padding in-graph).
pub(super) fn resize_rgba16_aspect_hwc_255_f32(
    rgba16_srgb: &[u16],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> (Vec<f32>, usize, usize) {
    let scale = (dst_w as f32 / src_w.max(1) as f32).min(dst_h as f32 / src_h.max(1) as f32);
    let new_w = ((src_w as f32 * scale).round() as usize).clamp(1, dst_w);
    let new_h = ((src_h as f32 * scale).round() as usize).clamp(1, dst_h);

    let mut out = vec![0.0f32; new_h * new_w * 3];
    let u16_to_255 = 255.0 / 65535.0;
    let scale_x = src_w as f32 / new_w as f32;
    let scale_y = src_h as f32 / new_h as f32;
    let max_x = (src_w.saturating_sub(1)) as f32;
    let max_y = (src_h.saturating_sub(1)) as f32;

    out.par_chunks_exact_mut(new_w * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(src_h - 1);
            let wy = fy - y0 as f32;
            let wy0 = 1.0 - wy;
            let src_row0 = y0 * src_w;
            let src_row1 = y1 * src_w;

            for x in 0..new_w {
                let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(src_w - 1);
                let wx = fx - x0 as f32;
                let wx0 = 1.0 - wx;

                let w00 = wx0 * wy0;
                let w10 = wx * wy0;
                let w01 = wx0 * wy;
                let w11 = wx * wy;

                let i00 = (src_row0 + x0) * 4;
                let i10 = (src_row0 + x1) * 4;
                let i01 = (src_row1 + x0) * 4;
                let i11 = (src_row1 + x1) * 4;

                let dst = x * 3;
                row[dst] = (rgba16_srgb[i00] as f32 * w00
                    + rgba16_srgb[i10] as f32 * w10
                    + rgba16_srgb[i01] as f32 * w01
                    + rgba16_srgb[i11] as f32 * w11)
                    * u16_to_255;
                row[dst + 1] = (rgba16_srgb[i00 + 1] as f32 * w00
                    + rgba16_srgb[i10 + 1] as f32 * w10
                    + rgba16_srgb[i01 + 1] as f32 * w01
                    + rgba16_srgb[i11 + 1] as f32 * w11)
                    * u16_to_255;
                row[dst + 2] = (rgba16_srgb[i00 + 2] as f32 * w00
                    + rgba16_srgb[i10 + 2] as f32 * w10
                    + rgba16_srgb[i01 + 2] as f32 * w01
                    + rgba16_srgb[i11 + 2] as f32 * w11)
                    * u16_to_255;
            }
        });

    (out, new_w, new_h)
}

/// Aspect-preserving resize of an sRGB `RGBA16` image so its longest edge equals `max(dst_w, dst_h)`,
/// ImageNet-normalized and zero-padded at the bottom/right into `[1, 3, dst_h, dst_w]` NCHW `f32`.
/// Returns `(nchw_data, new_w, new_h)`.
pub(super) fn resize_rgba16_aspect_pad_nchw_f32(
    rgba16_srgb: &[u16],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> (Vec<f32>, usize, usize) {
    let scale = (dst_w as f32 / src_w.max(1) as f32).min(dst_h as f32 / src_h.max(1) as f32);
    let new_w = ((src_w as f32 * scale).round() as usize).clamp(1, dst_w);
    let new_h = ((src_h as f32 * scale).round() as usize).clamp(1, dst_h);

    let hw = dst_w * dst_h;
    let mut out = vec![0.0f32; 3 * hw];
    let inv_u16 = 1.0 / 65535.0;
    let inv_std = [1.0 / std[0], 1.0 / std[1], 1.0 / std[2]];
    let scale_x = src_w as f32 / new_w as f32;
    let scale_y = src_h as f32 / new_h as f32;
    let max_x = (src_w.saturating_sub(1)) as f32;
    let max_y = (src_h.saturating_sub(1)) as f32;

    let (ch0, rest) = out.split_at_mut(hw);
    let (ch1, ch2) = rest.split_at_mut(hw);

    ch0.par_chunks_exact_mut(dst_w)
        .zip(ch1.par_chunks_exact_mut(dst_w))
        .zip(ch2.par_chunks_exact_mut(dst_w))
        .take(new_h)
        .enumerate()
        .for_each(|(y, ((row_r, row_g), row_b))| {
            let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(src_h - 1);
            let wy = fy - y0 as f32;
            let wy0 = 1.0 - wy;
            let src_row0 = y0 * src_w;
            let src_row1 = y1 * src_w;

            for x in 0..new_w {
                let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(src_w - 1);
                let wx = fx - x0 as f32;
                let wx0 = 1.0 - wx;

                let w00 = wx0 * wy0;
                let w10 = wx * wy0;
                let w01 = wx0 * wy;
                let w11 = wx * wy;

                let i00 = (src_row0 + x0) * 4;
                let i10 = (src_row0 + x1) * 4;
                let i01 = (src_row1 + x0) * 4;
                let i11 = (src_row1 + x1) * 4;

                let r = (rgba16_srgb[i00] as f32 * w00
                    + rgba16_srgb[i10] as f32 * w10
                    + rgba16_srgb[i01] as f32 * w01
                    + rgba16_srgb[i11] as f32 * w11)
                    * inv_u16;
                let g = (rgba16_srgb[i00 + 1] as f32 * w00
                    + rgba16_srgb[i10 + 1] as f32 * w10
                    + rgba16_srgb[i01 + 1] as f32 * w01
                    + rgba16_srgb[i11 + 1] as f32 * w11)
                    * inv_u16;
                let b = (rgba16_srgb[i00 + 2] as f32 * w00
                    + rgba16_srgb[i10 + 2] as f32 * w10
                    + rgba16_srgb[i01 + 2] as f32 * w01
                    + rgba16_srgb[i11 + 2] as f32 * w11)
                    * inv_u16;

                row_r[x] = (r - mean[0]) * inv_std[0];
                row_g[x] = (g - mean[1]) * inv_std[1];
                row_b[x] = (b - mean[2]) * inv_std[2];
            }
        });

    (out, new_w, new_h)
}

/// Bilinearly samples a normalized UV sub-rectangle `crop_uv = [u0, v0, u1, v1]` from an
/// sRGB `RGBA16` image directly into `[1, 3, dst_h, dst_w]` normalized NCHW `f32`.
#[allow(clippy::too_many_arguments)]
pub(super) fn resize_rgba16_crop_to_nchw_f32(
    rgba16_srgb: &[u16],
    src_w: usize,
    src_h: usize,
    crop_uv: [f32; 4],
    dst_w: usize,
    dst_h: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Vec<f32> {
    let hw = dst_w * dst_h;
    let mut out = vec![0.0f32; 3 * hw];
    let inv_u16 = 1.0 / 65535.0;
    let inv_std = [1.0 / std[0], 1.0 / std[1], 1.0 / std[2]];

    let u0 = crop_uv[0].clamp(0.0, 1.0);
    let v0 = crop_uv[1].clamp(0.0, 1.0);
    let u1 = crop_uv[2].clamp(0.0, 1.0);
    let v1 = crop_uv[3].clamp(0.0, 1.0);

    let x_start = u0 * src_w as f32;
    let y_start = v0 * src_h as f32;
    let crop_w = (u1 - u0).max(1e-5) * src_w as f32;
    let crop_h = (v1 - v0).max(1e-5) * src_h as f32;

    let scale_x = crop_w / dst_w.max(1) as f32;
    let scale_y = crop_h / dst_h.max(1) as f32;
    let max_x = (src_w.saturating_sub(1)) as f32;
    let max_y = (src_h.saturating_sub(1)) as f32;

    let (ch0, rest) = out.split_at_mut(hw);
    let (ch1, ch2) = rest.split_at_mut(hw);

    ch0.par_chunks_exact_mut(dst_w)
        .zip(ch1.par_chunks_exact_mut(dst_w))
        .zip(ch2.par_chunks_exact_mut(dst_w))
        .enumerate()
        .for_each(|(y, ((row_r, row_g), row_b))| {
            let fy = (y_start + (y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(src_h - 1);
            let wy = fy - y0 as f32;
            let wy0 = 1.0 - wy;
            let src_row0 = y0 * src_w;
            let src_row1 = y1 * src_w;

            for x in 0..dst_w {
                let fx = (x_start + (x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(src_w - 1);
                let wx = fx - x0 as f32;
                let wx0 = 1.0 - wx;

                let w00 = wx0 * wy0;
                let w10 = wx * wy0;
                let w01 = wx0 * wy;
                let w11 = wx * wy;

                let i00 = (src_row0 + x0) * 4;
                let i10 = (src_row0 + x1) * 4;
                let i01 = (src_row1 + x0) * 4;
                let i11 = (src_row1 + x1) * 4;

                let r = (rgba16_srgb[i00] as f32 * w00
                    + rgba16_srgb[i10] as f32 * w10
                    + rgba16_srgb[i01] as f32 * w01
                    + rgba16_srgb[i11] as f32 * w11)
                    * inv_u16;
                let g = (rgba16_srgb[i00 + 1] as f32 * w00
                    + rgba16_srgb[i10 + 1] as f32 * w10
                    + rgba16_srgb[i01 + 1] as f32 * w01
                    + rgba16_srgb[i11 + 1] as f32 * w11)
                    * inv_u16;
                let b = (rgba16_srgb[i00 + 2] as f32 * w00
                    + rgba16_srgb[i10 + 2] as f32 * w10
                    + rgba16_srgb[i01 + 2] as f32 * w01
                    + rgba16_srgb[i11 + 2] as f32 * w11)
                    * inv_u16;

                row_r[x] = (r - mean[0]) * inv_std[0];
                row_g[x] = (g - mean[1]) * inv_std[1];
                row_b[x] = (b - mean[2]) * inv_std[2];
            }
        });

    out
}

/// Bilinearly samples a single-channel `f32` map at normalized coordinates `(u, v) in [0, 1]`.
#[inline]
pub(super) fn sample_f32_map_bilinear(map: &[f32], w: usize, h: usize, u: f32, v: f32) -> f32 {
    if w == 0 || h == 0 || map.is_empty() {
        return 0.0;
    }
    let fx = (u * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (v * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let wx = fx - x0 as f32;
    let wy = fy - y0 as f32;
    let wx0 = 1.0 - wx;
    let wy0 = 1.0 - wy;
    let r0 = y0 * w;
    let r1 = y1 * w;
    (map[r0 + x0] * (wx0 * wy0)
        + map[r0 + x1] * (wx * wy0)
        + map[r1 + x0] * (wx0 * wy)
        + map[r1 + x1] * (wx * wy))
        .clamp(0.0, 1.0)
}

pub(super) fn resize_rgb_f32_bilinear(
    src: &[[f32; 3]],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<[f32; 3]> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    let mut out = vec![[0.0f32; 3]; dst_w * dst_h];
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;

    for y in 0..dst_h {
        let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = fy - y0 as f32;
        let wy0 = 1.0 - wy;
        let r0 = y0 * src_w;
        let r1 = y1 * src_w;
        let dst_row = y * dst_w;

        for x in 0..dst_w {
            let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = fx - x0 as f32;
            let wx0 = 1.0 - wx;

            let c00 = src[r0 + x0];
            let c10 = src[r0 + x1];
            let c01 = src[r1 + x0];
            let c11 = src[r1 + x1];
            let w00 = wx0 * wy0;
            let w10 = wx * wy0;
            let w01 = wx0 * wy;
            let w11 = wx * wy;

            out[dst_row + x] = [
                c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
                c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
                c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
            ];
        }
    }

    out
}

/// Resizes an `[f32; 3]` RGB image using exact area-box averaging whenever downsampling
/// along either axis (preventing high-resolution aliasing and dark-edge bleed on large RAW
/// ROIs), falling back to bilinear interpolation when upsampling.
pub(super) fn resize_rgb_f32_area_or_bilinear(
    src: &[[f32; 3]],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<[f32; 3]> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    if src_w <= dst_w && src_h <= dst_h {
        return resize_rgb_f32_bilinear(src, src_w, src_h, dst_w, dst_h);
    }

    let mut out = vec![[0.0f32; 3]; dst_w * dst_h];
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;

    out.par_chunks_exact_mut(dst_w)
        .enumerate()
        .for_each(|(dy, dst_row)| {
            let fy0 = dy as f32 * scale_y;
            let fy1 = (dy + 1) as f32 * scale_y;
            let y0 = (fy0.floor() as usize).min(src_h - 1);
            let y1 = (fy1.ceil() as usize).clamp(y0 + 1, src_h);

            for (dx, slot) in dst_row.iter_mut().enumerate() {
                let fx0 = dx as f32 * scale_x;
                let fx1 = (dx + 1) as f32 * scale_x;
                let x0 = (fx0.floor() as usize).min(src_w - 1);
                let x1 = (fx1.ceil() as usize).clamp(x0 + 1, src_w);

                let mut sum = [0.0f32; 3];
                let mut w_sum = 0.0f32;
                for sy in y0..y1 {
                    let wy = (((sy + 1) as f32).min(fy1) - (sy as f32).max(fy0)).max(0.0);
                    let srow = &src[sy * src_w..];
                    for (sx, &px) in srow.iter().enumerate().take(x1).skip(x0) {
                        let wx = (((sx + 1) as f32).min(fx1) - (sx as f32).max(fx0)).max(0.0);
                        let wt = wx * wy;
                        sum[0] += px[0] * wt;
                        sum[1] += px[1] * wt;
                        sum[2] += px[2] * wt;
                        w_sum += wt;
                    }
                }
                if w_sum > 1e-6 {
                    let inv = 1.0 / w_sum;
                    *slot = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
                }
            }
        });

    out
}

#[inline]
fn catmull_rom_weight(t: f32) -> f32 {
    let a = t.abs();
    if a < 1.0 {
        1.5 * a * a * a - 2.5 * a * a + 1.0
    } else if a < 2.0 {
        -0.5 * a * a * a + 2.5 * a * a - 4.0 * a + 2.0
    } else {
        0.0
    }
}

/// Parallel Catmull-Rom bicubic resampling for restoring 512px model outputs to full ROI
/// resolution without bilinear blurring.
pub(super) fn resize_rgb_f32_bicubic(
    src: &[[f32; 3]],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<[f32; 3]> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    if src_w < 2 || src_h < 2 {
        return resize_rgb_f32_bilinear(src, src_w, src_h, dst_w, dst_h);
    }

    let mut out = vec![[0.0f32; 3]; dst_w * dst_h];
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;
    let max_x = (src_w - 1) as isize;
    let max_y = (src_h - 1) as isize;

    out.par_chunks_exact_mut(dst_w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let fy = (y as f32 + 0.5) * scale_y - 0.5;
            let iy = fy.floor() as isize;
            let ty = fy - iy as f32;
            let wy = [
                catmull_rom_weight(ty + 1.0),
                catmull_rom_weight(ty),
                catmull_rom_weight(ty - 1.0),
                catmull_rom_weight(ty - 2.0),
            ];
            let ys = [
                (iy - 1).clamp(0, max_y) as usize,
                iy.clamp(0, max_y) as usize,
                (iy + 1).clamp(0, max_y) as usize,
                (iy + 2).clamp(0, max_y) as usize,
            ];

            for (x, slot) in dst_row.iter_mut().enumerate() {
                let fx = (x as f32 + 0.5) * scale_x - 0.5;
                let ix = fx.floor() as isize;
                let tx = fx - ix as f32;
                let wx = [
                    catmull_rom_weight(tx + 1.0),
                    catmull_rom_weight(tx),
                    catmull_rom_weight(tx - 1.0),
                    catmull_rom_weight(tx - 2.0),
                ];
                let xs = [
                    (ix - 1).clamp(0, max_x) as usize,
                    ix.clamp(0, max_x) as usize,
                    (ix + 1).clamp(0, max_x) as usize,
                    (ix + 2).clamp(0, max_x) as usize,
                ];

                let mut acc = [0.0f32; 3];
                for j in 0..4 {
                    let srow = &src[ys[j] * src_w..];
                    let wj = wy[j];
                    for i in 0..4 {
                        let wt = wx[i] * wj;
                        let px = srow[xs[i]];
                        acc[0] += px[0] * wt;
                        acc[1] += px[1] * wt;
                        acc[2] += px[2] * wt;
                    }
                }
                *slot = [
                    acc[0].clamp(0.0, 1.0),
                    acc[1].clamp(0.0, 1.0),
                    acc[2].clamp(0.0, 1.0),
                ];
            }
        });

    out
}

/// Circular morphological dilation of a single-channel `[0, 1]` mask by `radius` pixels.
pub(super) fn dilate_mask_disk_f32(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let r = radius as isize;
    let r2 = r * r;
    let mut offsets = Vec::new();
    for dy in -r..=r {
        for dx in -r..=r {
            if dx * dx + dy * dy <= r2 {
                offsets.push((dx, dy));
            }
        }
    }
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let yi = y as isize;
            for (x, slot) in dst_row.iter_mut().enumerate() {
                let xi = x as isize;
                let mut mx = 0.0f32;
                for &(dx, dy) in &offsets {
                    let nx = xi + dx;
                    let ny = yi + dy;
                    if nx >= 0 && ny >= 0 && nx < w as isize && ny < h as isize {
                        let v = src[ny as usize * w + nx as usize];
                        if v > mx {
                            mx = v;
                            if mx >= 0.999 {
                                break;
                            }
                        }
                    }
                }
                *slot = mx;
            }
        });
    out
}
