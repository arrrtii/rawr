//! Pure-Rust multi-scale inward-marching directional/patch + harmonic SOR diffusion
//! fallback used when no neural object-removal ONNX model is installed.

use std::collections::VecDeque;

/// Multi-scale coarse-to-fine inpainting combining inward-marching directional/patch
/// synthesis with Gauss-Seidel harmonic diffusion.
pub(super) fn multiscale_inpaint_rgb(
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
