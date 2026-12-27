//! Neural object removal / inpainting (`LaMa` ONNX GPU + multi-scale offline fallback).
//!
//! Operates on developed sRGB `RGBA16` images and an `R8` removal mask (`0` = keep,
//! `255` = remove). When the `ObjectRemove` ONNX model is installed and the `onnx` feature
//! is enabled, inference runs on the padded region of interest (ROI) supporting both
//! 1-input (`[1, 3|4, H, W]`) and 2-input (`(image, mask)`) FP32/FP16 graphs. Otherwise,
//! a pure-Rust multi-scale inward-marching directional/patch + harmonic diffusion solver
//! fills the masked region smoothly with feathered boundary compositing.

use crate::masks::box_blur;
use crate::models::{AiModelKind, ModelManager};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::time::Instant;
use tracing::debug;

/// Result of an object-removal inpainting operation.
#[derive(Debug, Clone)]
pub struct InpaintResult {
    pub width: u32,
    pub height: u32,
    /// Row-major `width * height * 4` sRGB `RGBA16` output pixels (`0..=65535`).
    pub rgba16_srgb: Vec<u16>,
    pub engine_label: String,
}

/// Removes masked objects from an sRGB `RGBA16` image using either the installed
/// `ObjectRemove` ONNX model (`LaMa-512` / `LaMa-512 FP16`) or the built-in multi-scale
/// inward-marching + harmonic diffusion inpainting engine.
pub fn inpaint_object_removal(
    rgba16_srgb: &[u16],
    width: u32,
    height: u32,
    mask_r8: &[u8],
    mask_w: u32,
    mask_h: u32,
    models: &ModelManager,
) -> InpaintResult {
    let start = Instant::now();
    let w = width as usize;
    let h = height as usize;
    let expected_rgba = w.saturating_mul(h).saturating_mul(4);
    let expected_mask = (mask_w as usize).saturating_mul(mask_h as usize);

    if w == 0
        || h == 0
        || rgba16_srgb.len() < expected_rgba
        || mask_w == 0
        || mask_h == 0
        || mask_r8.len() < expected_mask
    {
        return InpaintResult {
            width,
            height,
            rgba16_srgb: rgba16_srgb.to_vec(),
            engine_label: "Offline Inpaint (Empty Input)".to_owned(),
        };
    }

    // Resample mask_r8 -> image (w x h) in [0, 1].
    let full_mask = resample_mask_bilinear(mask_r8, mask_w as usize, mask_h as usize, w, h);

    // Find bounding box of active mask pixels.
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut active_count = 0usize;

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            if full_mask[row + x] >= 0.05 {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                active_count += 1;
            }
        }
    }

    if active_count == 0 {
        return InpaintResult {
            width,
            height,
            rgba16_srgb: rgba16_srgb.to_vec(),
            engine_label: "Offline Inpaint (Empty Mask)".to_owned(),
        };
    }

    // Compute context-padded ROI around the masked region so large images remain fast
    // and pixels outside the feathered mask remain bit-exact.
    let mask_bw = max_x - min_x + 1;
    let mask_bh = max_y - min_y + 1;
    let pad_x = (mask_bw / 2).clamp(24, 160);
    let pad_y = (mask_bh / 2).clamp(24, 160);
    let mut roi_x0 = min_x.saturating_sub(pad_x);
    let mut roi_y0 = min_y.saturating_sub(pad_y);
    let mut roi_x1 = (max_x + pad_x + 1).min(w);
    let mut roi_y1 = (max_y + pad_y + 1).min(h);
    let mut roi_w = roi_x1 - roi_x0;
    let mut roi_h = roi_y1 - roi_y0;

    // Expand thin ROIs (e.g. wires, poles, hair strands) so aspect ratio stays <= 2:1
    // whenever image bounds permit, avoiding extreme anisotropic distortion in square models.
    if roi_w > roi_h * 2 {
        let target_h = roi_w.div_ceil(2).min(h);
        let extra = target_h.saturating_sub(roi_h);
        let expand_up = extra / 2;
        let expand_down = extra - expand_up;
        roi_y0 = roi_y0.saturating_sub(expand_up);
        roi_y1 = (roi_y1 + expand_down).min(h);
        let shortfall = target_h.saturating_sub(roi_y1 - roi_y0);
        if shortfall > 0 {
            if roi_y0 > 0 {
                roi_y0 = roi_y0.saturating_sub(shortfall);
            } else {
                roi_y1 = (roi_y1 + shortfall).min(h);
            }
        }
        roi_h = roi_y1 - roi_y0;
    } else if roi_h > roi_w * 2 {
        let target_w = roi_h.div_ceil(2).min(w);
        let extra = target_w.saturating_sub(roi_w);
        let expand_left = extra / 2;
        let expand_right = extra - expand_left;
        roi_x0 = roi_x0.saturating_sub(expand_left);
        roi_x1 = (roi_x1 + expand_right).min(w);
        let shortfall = target_w.saturating_sub(roi_x1 - roi_x0);
        if shortfall > 0 {
            if roi_x0 > 0 {
                roi_x0 = roi_x0.saturating_sub(shortfall);
            } else {
                roi_x1 = (roi_x1 + shortfall).min(w);
            }
        }
        roi_w = roi_x1 - roi_x0;
    }

    let mut roi_rgb = vec![[0.0f32; 3]; roi_w * roi_h];
    let mut roi_mask = vec![0.0f32; roi_w * roi_h];
    let inv_u16 = 1.0 / 65535.0;

    for ry in 0..roi_h {
        let sy = roi_y0 + ry;
        let src_row = sy * w;
        let dst_row = ry * roi_w;
        for rx in 0..roi_w {
            let sx = roi_x0 + rx;
            let s_idx = (src_row + sx) * 4;
            roi_rgb[dst_row + rx] = [
                rgba16_srgb[s_idx] as f32 * inv_u16,
                rgba16_srgb[s_idx + 1] as f32 * inv_u16,
                rgba16_srgb[s_idx + 2] as f32 * inv_u16,
            ];
            roi_mask[dst_row + rx] = full_mask[src_row + sx];
        }
    }

    // Attempt ONNX GPU inference when an ObjectRemove model is installed.
    #[cfg(feature = "onnx")]
    if let Some((spec, model_path)) = models.resolve_installed(AiModelKind::ObjectRemove) {
        match crate::onnx_engine::infer_inpaint_roi(
            &roi_rgb,
            &roi_mask,
            roi_w,
            roi_h,
            &spec,
            &model_path,
        ) {
            Ok((filled_roi, engine_label)) => {
                let out_rgba = composite_roi_feathered(
                    rgba16_srgb,
                    w,
                    roi_x0,
                    roi_y0,
                    roi_w,
                    roi_h,
                    &filled_roi,
                    &roi_mask,
                );
                debug!(
                    "Inpainted {}x{} ROI in {:.1} ms via {}",
                    roi_w,
                    roi_h,
                    start.elapsed().as_secs_f32() * 1000.0,
                    engine_label
                );
                return InpaintResult {
                    width,
                    height,
                    rgba16_srgb: out_rgba,
                    engine_label,
                };
            }
            Err(err) => {
                tracing::warn!(
                    "ONNX object removal failed using {} ({err}); falling back to offline multi-scale inpaint",
                    model_path.display()
                );
            }
        }
    }

    #[cfg(not(feature = "onnx"))]
    let _ = (AiModelKind::ObjectRemove, models);

    // Pure-Rust multi-scale inward-marching directional/patch + harmonic diffusion fallback.
    let hole: Vec<bool> = roi_mask.iter().map(|&m| m >= 0.20).collect();
    let filled_roi = multiscale_inpaint_rgb(&roi_rgb, &hole, roi_w, roi_h, 0);

    let out_rgba = composite_roi_feathered(
        rgba16_srgb,
        w,
        roi_x0,
        roi_y0,
        roi_w,
        roi_h,
        &filled_roi,
        &roi_mask,
    );

    let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
    let engine_label = "Offline Multi-Scale Directional + Harmonic Inpaint".to_owned();
    debug!(
        "Inpainted {}x{} ROI ({} masked px) in {:.1} ms via {}",
        roi_w, roi_h, active_count, elapsed_ms, engine_label
    );

    InpaintResult {
        width,
        height,
        rgba16_srgb: out_rgba,
        engine_label,
    }
}

/// Bilinearly resamples an `R8` mask from `(src_w, src_h)` to `(dst_w, dst_h)` in `[0.0, 1.0]`.
fn resample_mask_bilinear(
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

/// Multi-scale coarse-to-fine inpainting combining inward-marching directional/patch
/// synthesis with Gauss-Seidel harmonic diffusion.
fn multiscale_inpaint_rgb(
    src: &[[f32; 3]],
    hole: &[bool],
    w: usize,
    h: usize,
    depth: usize,
) -> Vec<[f32; 3]> {
    let n = w * h;
    let hole_count = hole.iter().filter(|&&b| b).count();
    if hole_count == 0 || hole_count == n {
        return src.to_vec();
    }

    let mut work = src.to_vec();

    // Recurse to a coarser scale when the ROI & hole are large enough to benefit from
    // global structural propagation.
    if depth < 4 && w >= 24 && h >= 24 && hole_count >= 48 {
        let cw = (w / 2).max(4);
        let ch = (h / 2).max(4);
        let (coarse_rgb, coarse_hole) = downsample_with_hole(src, hole, w, h, cw, ch);
        let coarse_filled = multiscale_inpaint_rgb(&coarse_rgb, &coarse_hole, cw, ch, depth + 1);

        // Upsample coarse solution to seed the hole pixels at this resolution.
        for y in 0..h {
            let fy = ((y as f32 + 0.5) * (ch as f32 / h as f32) - 0.5).clamp(0.0, (ch - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(ch - 1);
            let wy = fy - y0 as f32;
            let wy0 = 1.0 - wy;

            for x in 0..w {
                let idx = y * w + x;
                if !hole[idx] {
                    continue;
                }
                let fx =
                    ((x as f32 + 0.5) * (cw as f32 / w as f32) - 0.5).clamp(0.0, (cw - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(cw - 1);
                let wx = fx - x0 as f32;
                let wx0 = 1.0 - wx;

                let c00 = coarse_filled[y0 * cw + x0];
                let c10 = coarse_filled[y0 * cw + x1];
                let c01 = coarse_filled[y1 * cw + x0];
                let c11 = coarse_filled[y1 * cw + x1];

                for ch_i in 0..3 {
                    work[idx][ch_i] = c00[ch_i] * (wx0 * wy0)
                        + c10[ch_i] * (wx * wy0)
                        + c01[ch_i] * (wx0 * wy)
                        + c11[ch_i] * (wx * wy);
                }
            }
        }
    } else {
        // Coarsest level: inward-marching directional fill from known boundary inward.
        inward_march_fill(&mut work, hole, w, h);
    }

    // Refine with boundary-guided directional patch blending on the outer shell +
    // harmonic (Laplace) SOR diffusion so gradients continue smoothly across the mask.
    inward_directional_patch_blend(&mut work, hole, w, h, depth == 0);

    let iters = if depth == 0 { 28 } else { 36 };
    harmonic_diffusion_sor(&mut work, hole, w, h, iters);

    work
}

fn downsample_with_hole(
    src: &[[f32; 3]],
    hole: &[bool],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> (Vec<[f32; 3]>, Vec<bool>) {
    let mut dst_rgb = vec![[0.0f32; 3]; dst_w * dst_h];
    let mut dst_hole = vec![false; dst_w * dst_h];

    for dy in 0..dst_h {
        let y0 = (dy * src_h) / dst_h;
        let y1 = (((dy + 1) * src_h) / dst_h).max(y0 + 1).min(src_h);
        for dx in 0..dst_w {
            let x0 = (dx * src_w) / dst_w;
            let x1 = (((dx + 1) * src_w) / dst_w).max(x0 + 1).min(src_w);

            let mut known_sum = [0.0f32; 3];
            let mut known_cnt = 0usize;
            let mut total_cnt = 0usize;

            for sy in y0..y1 {
                let row = sy * src_w;
                for sx in x0..x1 {
                    total_cnt += 1;
                    if !hole[row + sx] {
                        let px = src[row + sx];
                        known_sum[0] += px[0];
                        known_sum[1] += px[1];
                        known_sum[2] += px[2];
                        known_cnt += 1;
                    }
                }
            }

            let d_idx = dy * dst_w + dx;
            if known_cnt > 0 && known_cnt * 2 >= total_cnt {
                let inv = 1.0 / known_cnt as f32;
                dst_rgb[d_idx] = [known_sum[0] * inv, known_sum[1] * inv, known_sum[2] * inv];
                dst_hole[d_idx] = false;
            } else {
                dst_hole[d_idx] = true;
            }
        }
    }

    (dst_rgb, dst_hole)
}

/// BFS inward-marching directional fill (Telea-inspired distance-weighted boundary propagation).
fn inward_march_fill(work: &mut [[f32; 3]], hole: &[bool], w: usize, h: usize) {
    let n = w * h;
    let mut filled: Vec<bool> = hole.iter().map(|&is_h| !is_h).collect();
    let mut dist = vec![u32::MAX; n];
    let mut queue = VecDeque::new();

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if !hole[idx] {
                dist[idx] = 0;
                continue;
            }
            let touches_known = (x > 0 && !hole[idx - 1])
                || (x + 1 < w && !hole[idx + 1])
                || (y > 0 && !hole[idx - w])
                || (y + 1 < h && !hole[idx + w]);
            if touches_known {
                dist[idx] = 1;
                queue.push_back(idx);
            }
        }
    }

    // Propagate distance rings inward so we always fill closest-to-boundary pixels first.
    let mut order = Vec::new();
    while let Some(cur) = queue.pop_front() {
        order.push(cur);
        let cx = cur % w;
        let cy = cur / w;
        let next_d = dist[cur].saturating_add(1);

        let neighbors = [
            (cx > 0).then(|| cur - 1),
            (cx + 1 < w).then(|| cur + 1),
            (cy > 0).then(|| cur - w),
            (cy + 1 < h).then(|| cur + w),
        ];
        for nb in neighbors.into_iter().flatten() {
            if hole[nb] && dist[nb] == u32::MAX {
                dist[nb] = next_d;
                queue.push_back(nb);
            }
        }
    }

    // Fill each pixel along the inward march from already-known / filled neighbors in 5x5 window.
    for idx in order {
        let cx = (idx % w) as isize;
        let cy = (idx / w) as isize;
        let mut accum = [0.0f32; 3];
        let mut w_sum = 0.0f32;

        for dy in -2isize..=2 {
            let ny = cy + dy;
            if ny < 0 || ny >= h as isize {
                continue;
            }
            for dx in -2isize..=2 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let nx = cx + dx;
                if nx < 0 || nx >= w as isize {
                    continue;
                }
                let n_idx = ny as usize * w + nx as usize;
                if filled[n_idx] {
                    let d2 = (dx * dx + dy * dy) as f32;
                    let wt = 1.0 / (d2 * d2.sqrt());
                    let px = work[n_idx];
                    accum[0] += px[0] * wt;
                    accum[1] += px[1] * wt;
                    accum[2] += px[2] * wt;
                    w_sum += wt;
                }
            }
        }

        if w_sum > 1e-6 {
            let inv = 1.0 / w_sum;
            work[idx] = [accum[0] * inv, accum[1] * inv, accum[2] * inv];
        }
        filled[idx] = true;
    }
}

/// Blends coarse initialization with directional boundary-exemplar sampling on the hole rim
/// so linear structures and smooth backgrounds carry naturally across edges.
fn inward_directional_patch_blend(
    work: &mut [[f32; 3]],
    hole: &[bool],
    w: usize,
    h: usize,
    is_finest: bool,
) {
    let blend_w = if is_finest { 0.35 } else { 0.25 };
    let mut updated = work.to_vec();

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if !hole[idx] {
                continue;
            }

            // Sample up to 8 compass rays outward to the nearest known boundary pixel.
            const DIRS: [(isize, isize); 8] = [
                (-1, 0),
                (1, 0),
                (0, -1),
                (0, 1),
                (-1, -1),
                (1, -1),
                (-1, 1),
                (1, 1),
            ];
            let max_steps = (w.max(h) / 2).clamp(8, 64) as isize;
            let mut accum = [0.0f32; 3];
            let mut w_sum = 0.0f32;

            for (dx, dy) in DIRS {
                for step in 1..=max_steps {
                    let nx = x as isize + dx * step;
                    let ny = y as isize + dy * step;
                    if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                        break;
                    }
                    let n_idx = ny as usize * w + nx as usize;
                    if !hole[n_idx] {
                        let step_len = step as f32 * ((dx * dx + dy * dy) as f32).sqrt();
                        let wt = 1.0 / (step_len * step_len + 0.5);
                        let px = work[n_idx];
                        accum[0] += px[0] * wt;
                        accum[1] += px[1] * wt;
                        accum[2] += px[2] * wt;
                        w_sum += wt;
                        break;
                    }
                }
            }

            if w_sum > 1e-6 {
                let inv = 1.0 / w_sum;
                let dir_col = [accum[0] * inv, accum[1] * inv, accum[2] * inv];
                let cur = work[idx];
                updated[idx] = [
                    cur[0] * (1.0 - blend_w) + dir_col[0] * blend_w,
                    cur[1] * (1.0 - blend_w) + dir_col[1] * blend_w,
                    cur[2] * (1.0 - blend_w) + dir_col[2] * blend_w,
                ];
            }
        }
    }

    work.copy_from_slice(&updated);
}

/// Successive Over-Relaxation (SOR) solver for harmonic (Laplace) membrane interpolation
/// inside `hole` with Dirichlet boundary conditions on `!hole`.
fn harmonic_diffusion_sor(
    work: &mut [[f32; 3]],
    hole: &[bool],
    w: usize,
    h: usize,
    iterations: usize,
) {
    let omega = 1.55f32;
    for _ in 0..iterations {
        for y in 0..h {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(h - 1);
            for x in 0..w {
                let idx = y * w + x;
                if !hole[idx] {
                    continue;
                }
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(w - 1);

                let left = work[y * w + xm];
                let right = work[y * w + xp];
                let up = work[ym * w + x];
                let down = work[yp * w + x];
                let cur = work[idx];

                for c in 0..3 {
                    let avg = 0.25 * (left[c] + right[c] + up[c] + down[c]);
                    work[idx][c] = (cur[c] + omega * (avg - cur[c])).clamp(0.0, 1.0);
                }
            }
        }
    }
}

/// Feathers the ROI mask boundary and composites `filled_roi` smoothly back into the
/// full-resolution sRGB `RGBA16` buffer (preserving alpha and untouched outside pixels).
#[allow(clippy::too_many_arguments)]
fn composite_roi_feathered(
    orig_rgba16: &[u16],
    full_w: usize,
    roi_x0: usize,
    roi_y0: usize,
    roi_w: usize,
    roi_h: usize,
    filled_roi: &[[f32; 3]],
    roi_mask: &[f32],
) -> Vec<u16> {
    let mut out = orig_rgba16.to_vec();

    // Build a smooth feathered blend mask: keep core >= 0.85 fully replaced, gently feather
    // the boundary rim over 2px so there are zero hard cutout seams.
    let feather_r = (roi_w.min(roi_h) / 48).clamp(1, 3);
    let blurred = box_blur(roi_mask, roi_w, roi_h, feather_r);
    let inv_u16 = 1.0 / 65535.0;

    for ry in 0..roi_h {
        let sy = roi_y0 + ry;
        let full_row = sy * full_w;
        let roi_row = ry * roi_w;
        for rx in 0..roi_w {
            let r_idx = roi_row + rx;
            // Core mask always replaces at full strength; rim uses feathered blur.
            let alpha = roi_mask[r_idx].max(blurred[r_idx]).clamp(0.0, 1.0);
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
