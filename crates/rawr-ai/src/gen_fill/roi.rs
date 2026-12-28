//! ROI bounding box computation and image/mask resampling for Generative Fill.

use rayon::prelude::*;

#[derive(Debug, Clone, Copy)]
pub(super) struct RoiBounds {
    pub(super) x0: usize,
    pub(super) y0: usize,
    pub(super) w: usize,
    pub(super) h: usize,
}

/// Computes a generous, aspect-balanced context ROI around active mask pixels.
pub(super) fn compute_generative_roi(full_mask: &[f32], w: usize, h: usize) -> Option<RoiBounds> {
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut active = 0usize;

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            if full_mask[row + x] >= 0.05 {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                active += 1;
            }
        }
    }
    if active == 0 {
        return None;
    }

    let mask_bw = max_x - min_x + 1;
    let mask_bh = max_y - min_y + 1;
    // Diffusion benefits from ample context (~0.75x mask span, min 64px, unbounded by tiny
    // fixed pixel caps so 24MP–60MP RAW photos keep full surrounding context).
    let span = mask_bw.max(mask_bh);
    let pad_x = ((mask_bw * 3) / 4).max(span / 2).max(64);
    let pad_y = ((mask_bh * 3) / 4).max(span / 2).max(64);

    let mut x0 = min_x.saturating_sub(pad_x);
    let mut y0 = min_y.saturating_sub(pad_y);
    let mut x1 = (max_x + pad_x + 1).min(w);
    let mut y1 = (max_y + pad_y + 1).min(h);
    let mut rw = x1 - x0;
    let mut rh = y1 - y0;

    // Keep ROI reasonably close to square (<= 1.6:1) whenever image bounds permit so
    // square diffusion canvases avoid anisotropic distortion.
    if rw * 10 > rh * 16 {
        let target_h = ((rw * 10) / 16).min(h);
        let extra = target_h.saturating_sub(rh);
        y0 = y0.saturating_sub(extra / 2);
        y1 = (y1 + (extra - extra / 2)).min(h);
        let shortfall = target_h.saturating_sub(y1 - y0);
        if shortfall > 0 {
            if y0 > 0 {
                y0 = y0.saturating_sub(shortfall);
            } else {
                y1 = (y1 + shortfall).min(h);
            }
        }
        rh = y1 - y0;
    } else if rh * 10 > rw * 16 {
        let target_w = ((rh * 10) / 16).min(w);
        let extra = target_w.saturating_sub(rw);
        x0 = x0.saturating_sub(extra / 2);
        x1 = (x1 + (extra - extra / 2)).min(w);
        let shortfall = target_w.saturating_sub(x1 - x0);
        if shortfall > 0 {
            if x0 > 0 {
                x0 = x0.saturating_sub(shortfall);
            } else {
                x1 = (x1 + shortfall).min(w);
            }
        }
        rw = x1 - x0;
    }

    Some(RoiBounds {
        x0,
        y0,
        w: rw.max(1),
        h: rh.max(1),
    })
}

/// Computes model input dimensions (multiples of 64, preserving aspect ratio around `target_edge`).
pub(super) fn choose_model_dimensions(
    roi_w: usize,
    roi_h: usize,
    target_edge: usize,
) -> (usize, usize) {
    let rw = roi_w.max(1) as f32;
    let rh = roi_h.max(1) as f32;
    let (mw, mh) = if rw >= rh {
        let scale = target_edge as f32 / rw;
        (target_edge as f32, (rh * scale).max(384.0))
    } else {
        let scale = target_edge as f32 / rh;
        ((rw * scale).max(384.0), target_edge as f32)
    };
    let round64 = |v: f32| -> usize { ((v / 64.0).round() as usize * 64).clamp(384, target_edge) };
    (round64(mw), round64(mh))
}

/// Bilinearly resamples an `R8` mask from `(src_w, src_h)` to `(dst_w, dst_h)` in `[0.0, 1.0]`.
pub(super) fn resample_mask_bilinear(
    mask_r8: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    let inv_255 = 1.0 / 255.0;
    if src_w == dst_w && src_h == dst_h {
        return mask_r8[..dst_w * dst_h]
            .par_iter()
            .map(|&v| v as f32 * inv_255)
            .collect();
    }
    let mut out = vec![0.0f32; dst_w * dst_h];
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;

    out.par_chunks_exact_mut(dst_w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (src_h - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(src_h - 1);
            let wy = fy - y0 as f32;
            let wy0 = 1.0 - wy;
            let r0 = y0 * src_w;
            let r1 = y1 * src_w;

            for (x, dst) in dst_row.iter_mut().enumerate() {
                let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(src_w - 1);
                let wx = fx - x0 as f32;
                let wx0 = 1.0 - wx;
                let v = mask_r8[r0 + x0] as f32 * (wx0 * wy0)
                    + mask_r8[r0 + x1] as f32 * (wx * wy0)
                    + mask_r8[r1 + x0] as f32 * (wx0 * wy)
                    + mask_r8[r1 + x1] as f32 * (wx * wy);
                *dst = (v * inv_255).clamp(0.0, 1.0);
            }
        });
    out
}

pub(super) fn resize_rgb_area_or_bilinear(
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
        return resize_rgb_bilinear(src, src_w, src_h, dst_w, dst_h);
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

pub(super) fn resize_rgb_bilinear(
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
    out.par_chunks_exact_mut(dst_w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (src_h - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(src_h - 1);
            let wy = fy - y0 as f32;
            let wy0 = 1.0 - wy;
            for (x, dst) in dst_row.iter_mut().enumerate() {
                let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(src_w - 1);
                let wx = fx - x0 as f32;
                let wx0 = 1.0 - wx;
                let p00 = src[y0 * src_w + x0];
                let p10 = src[y0 * src_w + x1];
                let p01 = src[y1 * src_w + x0];
                let p11 = src[y1 * src_w + x1];
                for c in 0..3 {
                    dst[c] = p00[c] * (wx0 * wy0)
                        + p10[c] * (wx * wy0)
                        + p01[c] * (wx0 * wy)
                        + p11[c] * (wx * wy);
                }
            }
        });
    out
}

pub(super) fn resize_mask_f32_bilinear(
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
        for x in 0..dst_w {
            let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = fx - x0 as f32;
            let wx0 = 1.0 - wx;
            out[y * dst_w + x] = (src[y0 * src_w + x0] * (wx0 * wy0)
                + src[y0 * src_w + x1] * (wx * wy0)
                + src[y1 * src_w + x0] * (wx0 * wy)
                + src[y1 * src_w + x1] * (wx * wy))
                .clamp(0.0, 1.0);
        }
    }
    out
}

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

/// Crisp Catmull-Rom bicubic resampling for restoring model output to full ROI resolution
/// without bilinear blurring.
pub(super) fn resize_rgb_bicubic(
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

            for (x, dst) in dst_row.iter_mut().enumerate() {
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
                    let row_off = ys[j] * src_w;
                    let wj = wy[j];
                    for i in 0..4 {
                        let w_ij = wx[i] * wj;
                        let px = src[row_off + xs[i]];
                        acc[0] += px[0] * w_ij;
                        acc[1] += px[1] * w_ij;
                        acc[2] += px[2] * w_ij;
                    }
                }
                *dst = [
                    acc[0].clamp(0.0, 1.0),
                    acc[1].clamp(0.0, 1.0),
                    acc[2].clamp(0.0, 1.0),
                ];
            }
        });
    out
}
