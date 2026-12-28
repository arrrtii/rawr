//! Mask resampling, adaptive composite rim dilation, sensor-grain matching, and full-res
//! feathered ROI compositing for neural and offline object removal.

use crate::masks::box_blur;
use rayon::prelude::*;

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

fn maxpool_mask_f32(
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
    out.par_chunks_exact_mut(dst_w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let y0 = (y * src_h) / dst_h;
            let y1 = ((y + 1) * src_h).div_ceil(dst_h).max(y0 + 1).min(src_h);
            for (x, slot) in dst_row.iter_mut().enumerate() {
                let x0 = (x * src_w) / dst_w;
                let x1 = ((x + 1) * src_w).div_ceil(dst_w).max(x0 + 1).min(src_w);
                let mut mx = 0.0f32;
                for sy in y0..y1 {
                    let row_off = sy * src_w;
                    for sx in x0..x1 {
                        let v = src[row_off + sx];
                        if v > mx {
                            mx = v;
                        }
                    }
                }
                *slot = mx.clamp(0.0, 1.0);
            }
        });
    out
}

fn bilinear_mask_f32(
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
            for (x, slot) in dst_row.iter_mut().enumerate() {
                let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(src_w - 1);
                let wx = fx - x0 as f32;
                let wx0 = 1.0 - wx;
                *slot = (src[r0 + x0] * (wx0 * wy0)
                    + src[r0 + x1] * (wx * wy0)
                    + src[r1 + x0] * (wx0 * wy)
                    + src[r1 + x1] * (wx * wy))
                    .clamp(0.0, 1.0);
            }
        });
    out
}

fn dilate_disk_mask_f32(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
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

/// Builds a smooth composite blend alpha map in `[0, 1]` for the ROI.
///
/// - For small masks (`sqrt(mask_bw * mask_bh) < 48`), applies zero extra dilation and a tight
///   `1..=3 px` feather so small spots and unit/live test boundaries stay tight and bit-exact.
/// - For larger objects, dilates on an aspect-preserving grid (isotropic in both X and Y so
///   rectangular ROIs never shrink vertical dilation!) strictly inside the model dilation budget.
pub(super) fn build_composite_alpha(
    roi_mask: &[f32],
    roi_w: usize,
    roi_h: usize,
    mask_bw: usize,
    mask_bh: usize,
    model_dilation_hint: Option<(usize, usize, usize)>,
) -> Vec<f32> {
    let mask_eff = ((mask_bw as f32) * (mask_bh as f32)).sqrt();

    if let Some((mw, mh, in_dil_px)) = model_dilation_hint
        && mask_eff >= 48.0
        && in_dil_px >= 4
    {
        // Aspect-preserving working grid (longest edge = max(mw, mh), e.g. 512x320 for a
        // 1.6:1 ROI) so circular disk dilation is isotropic in both X and Y.
        let target_long = mw.max(mh).max(64);
        let roi_long = roi_w.max(roi_h).max(1);
        let (gw, gh) = if roi_w >= roi_h {
            (
                target_long,
                ((roi_h * target_long) / roi_long).clamp(16, target_long),
            )
        } else {
            (
                ((roi_w * target_long) / roi_long).clamp(16, target_long),
                target_long,
            )
        };
        let feather_g = 2usize;
        let max_comp_g = in_dil_px.saturating_sub(feather_g).clamp(1, 7);
        let desired_roi_dil = (mask_eff * 0.036).round() as usize;
        let scale_to_g = (target_long as f32) / (roi_long as f32);
        let comp_dil_g =
            ((desired_roi_dil as f32 * scale_to_g).round() as usize).clamp(2, max_comp_g);

        let small_mask = maxpool_mask_f32(roi_mask, roi_w, roi_h, gw, gh);
        let dilated_g = dilate_disk_mask_f32(&small_mask, gw, gh, comp_dil_g);
        let blurred_g = box_blur(&dilated_g, gw, gh, feather_g);
        let upsampled = bilinear_mask_f32(&blurred_g, gw, gh, roi_w, roi_h);

        return upsampled
            .par_iter()
            .zip(roi_mask.par_iter())
            .map(|(&u, &orig_m)| {
                let raw = orig_m.max(u).clamp(0.0, 1.0);
                // Smoothstep on the feather rim; full 1.0 across the painted core.
                if orig_m >= 0.95 {
                    1.0
                } else {
                    raw * raw * (3.0 - 2.0 * raw)
                }
            })
            .collect();
    }

    // Compact path for small masks and offline fallback: tight 1..=3 px feather, zero dilation.
    let feather_r = (roi_w.min(roi_h) / 48).clamp(1, 3);
    let blurred = box_blur(roi_mask, roi_w, roi_h, feather_r);
    roi_mask
        .par_iter()
        .zip(blurred.par_iter())
        .map(|(&m, &b)| m.max(b).clamp(0.0, 1.0))
        .collect()
}

/// Computes a coarse-grid Dirichlet energy (macroscopic Total Variation across masked interior
/// and mask-seam edges) to rank generative object-removal candidates without bias from adjacent
/// foreground subjects or Stage 1 smudges.
///
/// - Fine photographic texture (fabric weave, stitching, grass, sensor grain) averages out inside
///   each coarse block and is not penalized.
/// - Hallucinated foreign objects inside the mask (coasters, dark clumps, replacement devices)
///   introduce high-contrast closed contours that spike interior block-to-block gradients.
/// - Wrong-color full-mask fills spike seam gradients against `orig_roi` right outside the mask.
///
/// Lower is cleaner; runs in < 0.3 ms.
pub(crate) fn coarse_dirichlet_hallucination_score(
    candidate: &[[f32; 3]],
    orig_roi: &[[f32; 3]],
    mask: &[f32],
    w: usize,
    h: usize,
) -> f64 {
    if w == 0 || h == 0 || candidate.len() < w * h || orig_roi.len() < w * h || mask.len() < w * h {
        return f64::INFINITY;
    }

    let max_dim = 32usize;
    let long = w.max(h);
    let (gw, gh) = if w >= h {
        (
            max_dim.min(w),
            ((h * max_dim) / long).clamp(4, max_dim).min(h),
        )
    } else {
        (
            ((w * max_dim) / long).clamp(4, max_dim).min(w),
            max_dim.min(h),
        )
    };

    let n = gw * gh;
    let mut grid = vec![[0.0f64; 3]; n];
    let mut in_mask = vec![false; n];

    for by in 0..gh {
        let y0 = (by * h) / gh;
        let y1 = (((by + 1) * h) / gh).max(y0 + 1).min(h);
        for bx in 0..gw {
            let x0 = (bx * w) / gw;
            let x1 = (((bx + 1) * w) / gw).max(x0 + 1).min(w);
            let mut c_sum = [0.0f64; 3];
            let mut o_sum = [0.0f64; 3];
            let mut m_sum = 0.0f64;
            let mut cnt = 0.0f64;
            for sy in y0..y1 {
                let row = sy * w;
                for sx in x0..x1 {
                    let idx = row + sx;
                    let cp = candidate[idx];
                    let op = orig_roi[idx];
                    c_sum[0] += cp[0] as f64;
                    c_sum[1] += cp[1] as f64;
                    c_sum[2] += cp[2] as f64;
                    o_sum[0] += op[0] as f64;
                    o_sum[1] += op[1] as f64;
                    o_sum[2] += op[2] as f64;
                    m_sum += mask[idx] as f64;
                    cnt += 1.0;
                }
            }
            let inv = 1.0 / cnt.max(1.0);
            let gi = by * gw + bx;
            let masked = (m_sum * inv) >= 0.45;
            in_mask[gi] = masked;
            let src = if masked { c_sum } else { o_sum };
            grid[gi] = [src[0] * inv, src[1] * inv, src[2] * inv];
        }
    }

    let mut energy = 0.0f64;
    let mut edges = 0usize;
    for by in 0..gh {
        for bx in 0..gw {
            let gi = by * gw + bx;
            if bx + 1 < gw {
                let gj = gi + 1;
                if in_mask[gi] || in_mask[gj] {
                    let dr = grid[gi][0] - grid[gj][0];
                    let dg = grid[gi][1] - grid[gj][1];
                    let db = grid[gi][2] - grid[gj][2];
                    energy += dr * dr + dg * dg + db * db;
                    edges += 1;
                }
            }
            if by + 1 < gh {
                let gj = gi + gw;
                if in_mask[gi] || in_mask[gj] {
                    let dr = grid[gi][0] - grid[gj][0];
                    let dg = grid[gi][1] - grid[gj][1];
                    let db = grid[gi][2] - grid[gj][2];
                    energy += dr * dr + dg * dg + db * db;
                    edges += 1;
                }
            }
        }
    }

    if edges > 0 {
        energy / edges as f64
    } else {
        0.0
    }
}

/// Measures local high-frequency luma noise on the unmasked ROI background and injects subtle
/// matched camera grain into the neural fill when the surrounding RAW photo is grainier than
/// the upsampled patch. Injects zero grain on clean or synthetic smooth gradients.
pub(super) fn apply_matched_sensor_grain(
    orig_roi: &[[f32; 3]],
    filled_roi: &mut [[f32; 3]],
    comp_alpha: &[f32],
    roi_w: usize,
    roi_h: usize,
) {
    if roi_w < 8 || roi_h < 8 {
        return;
    }
    let step = (roi_w.max(roi_h) / 400).clamp(1, 4);
    let luma = |p: [f32; 3]| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];

    let mut orig_hf_sq = 0.0f64;
    let mut orig_cnt = 0usize;
    let mut fill_hf_sq = 0.0f64;
    let mut fill_cnt = 0usize;

    let mut y = 1;
    while y + 1 < roi_h {
        let mut x = 1;
        while x + 1 < roi_w {
            let idx = y * roi_w + x;
            let a = comp_alpha[idx];
            if a < 0.02 {
                let c = luma(orig_roi[idx]);
                let avg = 0.25
                    * (luma(orig_roi[idx - 1])
                        + luma(orig_roi[idx + 1])
                        + luma(orig_roi[idx - roi_w])
                        + luma(orig_roi[idx + roi_w]));
                let d = (c - avg) as f64;
                orig_hf_sq += d * d;
                orig_cnt += 1;
            } else if a > 0.90 {
                let c = luma(filled_roi[idx]);
                let avg = 0.25
                    * (luma(filled_roi[idx - 1])
                        + luma(filled_roi[idx + 1])
                        + luma(filled_roi[idx - roi_w])
                        + luma(filled_roi[idx + roi_w]));
                let d = (c - avg) as f64;
                fill_hf_sq += d * d;
                fill_cnt += 1;
            }
            x += step;
        }
        y += step;
    }

    if orig_cnt < 64 || fill_cnt < 32 {
        return;
    }
    let orig_std = (orig_hf_sq / orig_cnt as f64).sqrt() as f32;
    let fill_std = (fill_hf_sq / fill_cnt as f64).sqrt() as f32;
    // Skip grain injection on clean / low-noise / synthetic images.
    if orig_std < 0.004 || orig_std <= fill_std * 1.15 {
        return;
    }
    let grain_sigma = ((orig_std - fill_std) * 0.60).clamp(0.0, 0.022);
    if grain_sigma <= 1e-4 {
        return;
    }

    filled_roi
        .par_chunks_exact_mut(roi_w)
        .enumerate()
        .for_each(|(ry, row)| {
            let mut rng = (ry as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA24B_AED4_963E_E407;
            let a_row = &comp_alpha[ry * roi_w..(ry + 1) * roi_w];
            for (rx, slot) in row.iter_mut().enumerate() {
                if a_row[rx] <= 1e-4 {
                    continue;
                }
                rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = rng;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                let u1 = ((z & 0xFFFF) as f32) / 65535.0;
                let u2 = (((z >> 16) & 0xFFFF) as f32) / 65535.0;
                let g = (u1 + u2 - 1.0) * 1.22 * grain_sigma;
                slot[0] = (slot[0] + g).clamp(0.0, 1.0);
                slot[1] = (slot[1] + g).clamp(0.0, 1.0);
                slot[2] = (slot[2] + g).clamp(0.0, 1.0);
            }
        });
}

/// Composites `filled_roi` smoothly back into the full-resolution sRGB `RGBA16` buffer
/// using `comp_alpha` (preserving alpha and leaving untouched outside pixels bit-exact).
#[allow(clippy::too_many_arguments)]
pub(super) fn composite_roi_with_alpha(
    orig_rgba16: &[u16],
    full_w: usize,
    roi_x0: usize,
    roi_y0: usize,
    roi_w: usize,
    roi_h: usize,
    filled_roi: &[[f32; 3]],
    comp_alpha: &[f32],
) -> Vec<u16> {
    let mut out = orig_rgba16.to_vec();
    let inv_u16 = 1.0 / 65535.0;

    for ry in 0..roi_h {
        let sy = roi_y0 + ry;
        let full_row = sy * full_w;
        let roi_row = ry * roi_w;
        for rx in 0..roi_w {
            let r_idx = roi_row + rx;
            let alpha = comp_alpha[r_idx].clamp(0.0, 1.0);
            if alpha <= 1e-4 {
                continue;
            }
            let sx = roi_x0 + rx;
            let dst_base = (full_row + sx) * 4;
            let orig_r = orig_rgba16[dst_base] as f32 * inv_u16;
            let orig_g = orig_rgba16[dst_base + 1] as f32 * inv_u16;
            let orig_b = orig_rgba16[dst_base + 2] as f32 * inv_u16;
            let fill = filled_roi[r_idx];
            let inv_a = 1.0 - alpha;

            out[dst_base] =
                ((orig_r * inv_a + fill[0] * alpha).clamp(0.0, 1.0) * 65535.0).round() as u16;
            out[dst_base + 1] =
                ((orig_g * inv_a + fill[1] * alpha).clamp(0.0, 1.0) * 65535.0).round() as u16;
            out[dst_base + 2] =
                ((orig_b * inv_a + fill[2] * alpha).clamp(0.0, 1.0) * 65535.0).round() as u16;
        }
    }

    out
}
