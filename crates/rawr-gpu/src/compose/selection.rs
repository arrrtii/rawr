use super::blur::gaussian_blur_r8_in_place;
use super::cpu_blend::{f32_to_u8, sample_bilinear_r8};
use super::shapes::smoothstep;
use rawr_core::{ComposeLayerMask, LayerTransform};
use rayon::prelude::*;
use std::collections::VecDeque;

// ============================================================================
// Selection Engine
// ============================================================================

/// Boolean combination operation for [`SelectionState::combine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SelectionOp {
    Replace,
    Add,
    Subtract,
    Intersect,
}

/// Interactive raster selection mask with lasso, magic wand, feather, and morphology tools.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectionState {
    pub width: u32,
    pub height: u32,
    pub alpha_r8: Vec<u8>,
}

impl SelectionState {
    /// Creates an empty (all-zero) selection of dimensions `width x height`.
    pub fn empty(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            alpha_r8: vec![0; (width as usize).saturating_mul(height as usize)],
        }
    }

    /// Creates a full (all-255) selection of dimensions `width x height`.
    pub fn all(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            alpha_r8: vec![255; (width as usize).saturating_mul(height as usize)],
        }
    }

    /// Rasterizes a closed UV polygon via exact 4x-supersampled even-odd scanline fill with
    /// analytical horizontal edge anti-aliasing.
    pub fn from_lasso(width: u32, height: u32, polygon_uv: &[[f32; 2]]) -> Self {
        let mut sel = Self::empty(width, height);
        if width == 0 || height == 0 || polygon_uv.len() < 3 {
            return sel;
        }

        let w = width as usize;
        let h = height as usize;
        let wf = width as f32;
        let hf = height as f32;
        let pts: Vec<[f32; 2]> = polygon_uv.iter().map(|&[u, v]| [u * wf, v * hf]).collect();
        let n = pts.len();

        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for &[_, y] in &pts {
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        let y0 = (min_y.floor() as i32).clamp(0, h as i32) as usize;
        let y1 = (max_y.ceil() as i32).clamp(0, h as i32) as usize;

        const SUB_Y: usize = 4;
        let inv_sub = 1.0 / SUB_Y as f32;
        let mut row_cov = vec![0.0f32; w];
        let mut intersections: Vec<f32> = Vec::with_capacity(n);

        for y in y0..y1 {
            row_cov.fill(0.0);
            for sub in 0..SUB_Y {
                let sy = y as f32 + (sub as f32 + 0.5) * inv_sub;
                intersections.clear();
                for i in 0..n {
                    let a = pts[i];
                    let b = pts[(i + 1) % n];
                    if (a[1] <= sy && sy < b[1]) || (b[1] <= sy && sy < a[1]) {
                        let t = (sy - a[1]) / (b[1] - a[1]);
                        intersections.push(a[0] + t * (b[0] - a[0]));
                    }
                }
                intersections.sort_by(|a, b| a.total_cmp(b));
                for pair in intersections.as_chunks::<2>().0 {
                    let xl = pair[0].clamp(0.0, wf);
                    let xr = pair[1].clamp(0.0, wf);
                    if xr <= xl {
                        continue;
                    }
                    let ix0 = (xl.floor() as usize).min(w);
                    let ix1 = (xr.ceil() as usize).min(w);
                    for (x, cov) in row_cov.iter_mut().enumerate().take(ix1).skip(ix0) {
                        let px_l = x as f32;
                        let px_r = px_l + 1.0;
                        let overlap = (px_r.min(xr) - px_l.max(xl)).clamp(0.0, 1.0);
                        *cov += overlap * inv_sub;
                    }
                }
            }
            let row_out = &mut sel.alpha_r8[y * w..(y + 1) * w];
            for x in 0..w {
                row_out[x] = f32_to_u8(row_cov[x]);
            }
        }

        sel
    }

    /// Selects pixels matching the color at `seed_uv` within perceptual RGB `tolerance` (`0..=1`),
    /// either via 4-connected BFS flood fill (`contiguous == true`) or globally (`!contiguous`),
    /// with smooth edge falloff near the tolerance boundary.
    pub fn from_magic_wand(
        rgba8: &[u8],
        width: u32,
        height: u32,
        seed_uv: [f32; 2],
        tolerance: f32,
        contiguous: bool,
    ) -> Self {
        let mut sel = Self::empty(width, height);
        let pixel_count = (width as usize).saturating_mul(height as usize);
        if width == 0 || height == 0 || rgba8.len() < pixel_count * 4 {
            return sel;
        }

        let w = width as usize;
        let h = height as usize;
        let sx = ((seed_uv[0].clamp(0.0, 1.0) * width as f32).floor() as usize).min(w - 1);
        let sy = ((seed_uv[1].clamp(0.0, 1.0) * height as f32).floor() as usize).min(h - 1);
        let s_idx = (sy * w + sx) * 4;
        let seed_rgb = [rgba8[s_idx], rgba8[s_idx + 1], rgba8[s_idx + 2]];

        let tol = tolerance.clamp(0.0, 1.0);
        let hard = tol * 0.85;
        let soft = if tol <= 1e-6 {
            1e-5
        } else {
            (tol * 1.15).max(hard + 1e-4)
        };

        let eval_alpha = |idx: usize| -> u8 {
            let p = idx * 4;
            let dist = perceptual_rgb_distance(seed_rgb, [rgba8[p], rgba8[p + 1], rgba8[p + 2]]);
            if dist <= hard {
                255
            } else if dist >= soft {
                0
            } else {
                let t = ((soft - dist) / (soft - hard)).clamp(0.0, 1.0);
                let smooth = t * t * (3.0 - 2.0 * t);
                f32_to_u8(smooth)
            }
        };

        if contiguous {
            let mut visited = vec![false; pixel_count];
            let mut queue = VecDeque::new();
            let start = sy * w + sx;
            visited[start] = true;
            sel.alpha_r8[start] = 255;
            queue.push_back((sx, sy));

            while let Some((x, y)) = queue.pop_front() {
                let neighbors = [
                    (x.wrapping_sub(1), y),
                    (x + 1, y),
                    (x, y.wrapping_sub(1)),
                    (x, y + 1),
                ];
                for (nx, ny) in neighbors {
                    if nx >= w || ny >= h {
                        continue;
                    }
                    let n_idx = ny * w + nx;
                    if visited[n_idx] {
                        continue;
                    }
                    visited[n_idx] = true;
                    let a = eval_alpha(n_idx);
                    if a > 0 {
                        sel.alpha_r8[n_idx] = a;
                        queue.push_back((nx, ny));
                    }
                }
            }
        } else {
            sel.alpha_r8
                .par_iter_mut()
                .enumerate()
                .for_each(|(idx, out)| {
                    *out = eval_alpha(idx);
                });
        }

        sel
    }

    /// Combines `other` into `self` using `op` (`Replace`, `Add`, `Subtract`, `Intersect`).
    pub fn combine(&mut self, other: &SelectionState, op: SelectionOp) {
        if self.width == 0 || self.height == 0 {
            return;
        }
        let other_buf = if other.width == self.width && other.height == self.height {
            std::borrow::Cow::Borrowed(other.alpha_r8.as_slice())
        } else if other.width > 0
            && other.height > 0
            && other.alpha_r8.len() == (other.width as usize) * (other.height as usize)
        {
            std::borrow::Cow::Owned(resample_r8_bilinear(
                &other.alpha_r8,
                other.width,
                other.height,
                self.width,
                self.height,
            ))
        } else {
            std::borrow::Cow::Owned(vec![0u8; self.alpha_r8.len()])
        };

        for (dst, &src) in self.alpha_r8.iter_mut().zip(other_buf.iter()) {
            *dst = match op {
                SelectionOp::Replace => src,
                SelectionOp::Add => (*dst).max(src),
                SelectionOp::Subtract => dst.saturating_sub(src),
                SelectionOp::Intersect => (*dst).min(src),
            };
        }
    }

    /// Inverts all selection mask values (`255 - alpha`).
    pub fn invert(&mut self) {
        for a in &mut self.alpha_r8 {
            *a = 255 - *a;
        }
    }

    /// Softens selection edges with a fast 3-pass separable box blur approximating a Gaussian of
    /// sigma `radius_px`.
    pub fn feather(&mut self, radius_px: f32) {
        if self.width == 0 || self.height == 0 || !radius_px.is_finite() || radius_px <= 0.25 {
            return;
        }
        gaussian_blur_r8_in_place(&mut self.alpha_r8, self.width, self.height, radius_px);
    }

    /// Morphologically expands (`delta_px > 0`, dilation) or contracts (`delta_px < 0`, erosion)
    /// the selection via exact O(W*H) separable monotonic-deque sliding min/max passes.
    pub fn expand_contract(&mut self, delta_px: i32) {
        if self.width == 0 || self.height == 0 || delta_px == 0 {
            return;
        }
        let radius = delta_px.unsigned_abs() as usize;
        let dilate = delta_px > 0;
        let w = self.width as usize;
        let h = self.height as usize;
        let mut tmp = vec![0u8; w * h];

        // Horizontal 1D pass
        tmp.par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let src_row = &self.alpha_r8[y * w..(y + 1) * w];
                sliding_morph_1d(src_row, dst_row, radius, dilate);
            });

        // Vertical 1D pass (parallel across columns with per-thread scratch buffer)
        let mut cols_out = vec![0u8; w * h];
        cols_out.par_chunks_exact_mut(h).enumerate().for_each_init(
            || vec![0u8; h],
            |col_in, (x, col_dst)| {
                for y in 0..h {
                    col_in[y] = tmp[y * w + x];
                }
                sliding_morph_1d(col_in, col_dst, radius, dilate);
            },
        );
        self.alpha_r8
            .par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, dst_row)| {
                for (x, dst) in dst_row.iter_mut().enumerate() {
                    *dst = cols_out[x * h + y];
                }
            });
    }

    /// Converts this selection into a non-destructive [`ComposeLayerMask`].
    pub fn to_layer_mask(&self) -> ComposeLayerMask {
        ComposeLayerMask::new(self.width, self.height, self.alpha_r8.clone())
    }

    /// Returns `true` when no pixel in the selection has non-zero alpha.
    pub fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0 || self.alpha_r8.iter().all(|&a| a == 0)
    }

    /// Creates an anti-aliased rectangular marquee selection from `rect_uv = [x0, y0, x1, y1]`
    /// with optional Gaussian feathering.
    pub fn from_rect_marquee(width: u32, height: u32, rect_uv: [f32; 4], feather_px: f32) -> Self {
        let mut sel = Self::empty(width, height);
        if width == 0 || height == 0 {
            return sel;
        }
        let w = width as usize;
        let wf = width as f32;
        let hf = height as f32;
        let x0 = rect_uv[0].min(rect_uv[2]).clamp(0.0, 1.0) * wf;
        let x1 = rect_uv[0].max(rect_uv[2]).clamp(0.0, 1.0) * wf;
        let y0 = rect_uv[1].min(rect_uv[3]).clamp(0.0, 1.0) * hf;
        let y1 = rect_uv[1].max(rect_uv[3]).clamp(0.0, 1.0) * hf;
        if x1 <= x0 || y1 <= y0 {
            return sel;
        }

        sel.alpha_r8
            .par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, row)| {
                let py0 = y as f32;
                let cov_y = ((py0 + 1.0).min(y1) - py0.max(y0)).clamp(0.0, 1.0);
                if cov_y <= 0.0 {
                    return;
                }
                for (x, out) in row.iter_mut().enumerate() {
                    let px0 = x as f32;
                    let cov_x = ((px0 + 1.0).min(x1) - px0.max(x0)).clamp(0.0, 1.0);
                    *out = f32_to_u8(cov_x * cov_y);
                }
            });

        if feather_px > 0.25 {
            sel.feather(feather_px);
        }
        sel
    }

    /// Creates an anti-aliased elliptical marquee selection inscribed in `rect_uv = [x0, y0, x1, y1]`
    /// with optional Gaussian feathering.
    pub fn from_ellipse_marquee(
        width: u32,
        height: u32,
        rect_uv: [f32; 4],
        feather_px: f32,
    ) -> Self {
        let mut sel = Self::empty(width, height);
        if width == 0 || height == 0 {
            return sel;
        }
        let w = width as usize;
        let wf = width as f32;
        let hf = height as f32;
        let x0 = rect_uv[0].min(rect_uv[2]).clamp(0.0, 1.0) * wf;
        let x1 = rect_uv[0].max(rect_uv[2]).clamp(0.0, 1.0) * wf;
        let y0 = rect_uv[1].min(rect_uv[3]).clamp(0.0, 1.0) * hf;
        let y1 = rect_uv[1].max(rect_uv[3]).clamp(0.0, 1.0) * hf;
        let rx = (x1 - x0) * 0.5;
        let ry = (y1 - y0) * 0.5;
        if rx <= 0.25 || ry <= 0.25 {
            return sel;
        }
        let cx = (x0 + x1) * 0.5;
        let cy = (y0 + y1) * 0.5;

        sel.alpha_r8
            .par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, row)| {
                let py = y as f32 + 0.5;
                let ny = (py - cy) / ry;
                let gy = ny / ry;
                for (x, out) in row.iter_mut().enumerate() {
                    let px = x as f32 + 0.5;
                    let nx = (px - cx) / rx;
                    let f = (nx * nx + ny * ny).sqrt() - 1.0;
                    let gx = nx / rx;
                    let g = (gx * gx + gy * gy).sqrt();
                    let sd = if g > 1e-6 { f / g } else { -rx.min(ry) };
                    *out = f32_to_u8(smoothstep(0.75, -0.75, sd));
                }
            });

        if feather_px > 0.25 {
            sel.feather(feather_px);
        }
        sel
    }

    /// Selects pixels globally by perceptual color distance from `target_rgb` using a smooth
    /// `fuzziness` (`0.01..=1.0`) falloff across the whole image.
    pub fn from_color_range(
        rgba8: &[u8],
        width: u32,
        height: u32,
        target_rgb: [u8; 3],
        fuzziness: f32,
    ) -> Self {
        let mut sel = Self::empty(width, height);
        let pixel_count = (width as usize).saturating_mul(height as usize);
        if width == 0 || height == 0 || rgba8.len() < pixel_count * 4 {
            return sel;
        }
        let fuzz = fuzziness.clamp(0.01, 1.0);
        let inner = fuzz * 0.35;

        sel.alpha_r8
            .par_iter_mut()
            .enumerate()
            .for_each(|(idx, out)| {
                let p = idx * 4;
                let dist =
                    perceptual_rgb_distance(target_rgb, [rgba8[p], rgba8[p + 1], rgba8[p + 2]]);
                let a = if dist <= inner {
                    1.0
                } else if dist >= fuzz {
                    0.0
                } else {
                    smoothstep(fuzz, inner, dist)
                };
                *out = f32_to_u8(a);
            });

        sel
    }

    /// Refines selection edges: smooths jagged boundaries, shifts edge in/out, applies feathering,
    /// and sharpens edge contrast via a midpoint S-curve.
    pub fn refine_edge(
        &mut self,
        smooth_px: f32,
        feather_px: f32,
        contrast: f32,
        shift_edge_px: i32,
    ) {
        if self.width == 0 || self.height == 0 {
            return;
        }
        if smooth_px.is_finite() && smooth_px > 0.25 {
            gaussian_blur_r8_in_place(&mut self.alpha_r8, self.width, self.height, smooth_px);
        }
        if shift_edge_px != 0 {
            self.expand_contract(shift_edge_px);
        }
        if feather_px.is_finite() && feather_px > 0.25 {
            self.feather(feather_px);
        }
        if contrast.is_finite() && contrast.abs() > 1e-4 {
            let c = contrast.clamp(-1.0, 1.0);
            let gain = if c >= 0.0 {
                1.0 + c * 9.0
            } else {
                (1.0 + c).max(0.05)
            };
            self.alpha_r8.par_iter_mut().for_each(|a| {
                let v = f32::from(*a) / 255.0;
                let shaped = ((v - 0.5) * gain + 0.5).clamp(0.0, 1.0);
                // Smooth S-curve tightening for positive contrast to keep edges organic.
                let out = if c > 0.0 {
                    let s = shaped * shaped * (3.0 - 2.0 * shaped);
                    shaped * (1.0 - c * 0.5) + s * (c * 0.5)
                } else {
                    shaped
                };
                *a = f32_to_u8(out);
            });
        }
    }

    /// Pushes interior foreground colors outward onto semi-transparent fringe pixels (`mask` alpha
    /// between `0` and `255`) to eliminate background color halos on hair/foliage cutouts.
    pub fn decontaminate_edges(
        rgba8: &mut [u8],
        width: u32,
        height: u32,
        mask: &SelectionState,
        amount: f32,
    ) {
        let w = width as usize;
        let h = height as usize;
        let amt = amount.clamp(0.0, 1.0);
        if w == 0 || h == 0 || rgba8.len() != w * h * 4 || amt <= 1e-4 || mask.is_empty() {
            return;
        }
        let mask_buf = if mask.width == width && mask.height == height {
            std::borrow::Cow::Borrowed(mask.alpha_r8.as_slice())
        } else {
            std::borrow::Cow::Owned(resample_r8_bilinear(
                &mask.alpha_r8,
                mask.width,
                mask.height,
                width,
                height,
            ))
        };
        let snap = rgba8.to_vec();
        let wi = w as i32;
        let hi = h as i32;
        let search_r = 4i32;

        rgba8
            .par_chunks_exact_mut(w * 4)
            .enumerate()
            .for_each(|(y, out_row)| {
                let yi = y as i32;
                for x in 0..w {
                    let m = f32::from(mask_buf[y * w + x]) / 255.0;
                    if m <= 0.01 || m >= 0.98 {
                        continue;
                    }
                    let xi = x as i32;
                    let mut sum = [0.0f32; 3];
                    let mut w_sum = 0.0f32;

                    for dy in -search_r..=search_r {
                        let ny = yi + dy;
                        if ny < 0 || ny >= hi {
                            continue;
                        }
                        for dx in -search_r..=search_r {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let nx = xi + dx;
                            if nx < 0 || nx >= wi {
                                continue;
                            }
                            let n_idx = ny as usize * w + nx as usize;
                            let nm = f32::from(mask_buf[n_idx]) / 255.0;
                            if nm > m + 0.08 && nm >= 0.7 {
                                let d2 = (dx * dx + dy * dy) as f32;
                                let wt = (nm - m) / (d2 + 0.5);
                                let p = n_idx * 4;
                                sum[0] += f32::from(snap[p]) / 255.0 * wt;
                                sum[1] += f32::from(snap[p + 1]) / 255.0 * wt;
                                sum[2] += f32::from(snap[p + 2]) / 255.0 * wt;
                                w_sum += wt;
                            }
                        }
                    }

                    if w_sum > 1e-6 {
                        let fg = [sum[0] / w_sum, sum[1] / w_sum, sum[2] / w_sum];
                        let blend = (amt * (1.0 - m)).clamp(0.0, 1.0);
                        let px = x * 4;
                        for c in 0..3 {
                            let orig = f32::from(snap[(y * w + x) * 4 + c]) / 255.0;
                            out_row[px + c] = f32_to_u8(orig * (1.0 - blend) + fg[c] * blend);
                        }
                    }
                }
            });
    }

    /// Returns a copy of this selection transformed by `transform` via bilinear inverse mapping.
    pub fn transform(&self, transform: &LayerTransform) -> Self {
        if self.width == 0 || self.height == 0 || transform.is_identity() {
            return self.clone();
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let mut out = vec![0u8; w * h];
        out.par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, row)| {
                let dv = (y as f32 + 0.5) / self.height as f32;
                for (x, dst) in row.iter_mut().enumerate() {
                    let du = (x as f32 + 0.5) / self.width as f32;
                    let [su, sv] = transform.inverse_map_uv([du, dv]);
                    if (0.0..=1.0).contains(&su) && (0.0..=1.0).contains(&sv) {
                        *dst = f32_to_u8(sample_bilinear_r8(
                            &self.alpha_r8,
                            self.width,
                            self.height,
                            su,
                            sv,
                        ));
                    }
                }
            });
        Self {
            width: self.width,
            height: self.height,
            alpha_r8: out,
        }
    }
}

/// Morphologically dilates (`dilate == true`) or erodes (`dilate == false`) an R8 buffer
/// with support for smooth fractional `radius_px`.
pub(super) fn morph_r8_fractional(
    src: &[u8],
    width: u32,
    height: u32,
    radius_px: f32,
    dilate: bool,
) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || src.len() != w * h || !radius_px.is_finite() || radius_px <= 1e-4 {
        return src.to_vec();
    }
    let r_clamped = radius_px.clamp(0.0, 128.0);
    let r_lo = r_clamped.floor() as usize;
    let r_hi = r_clamped.ceil() as usize;
    let frac = r_clamped - r_lo as f32;

    let run_int = |r: usize| -> Vec<u8> {
        if r == 0 {
            return src.to_vec();
        }
        let mut tmp = vec![0u8; w * h];
        tmp.par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let src_row = &src[y * w..(y + 1) * w];
                sliding_morph_1d(src_row, dst_row, r, dilate);
            });
        let mut cols_t = vec![0u8; w * h];
        cols_t
            .par_chunks_exact_mut(h)
            .enumerate()
            .for_each(|(x, col_out)| {
                let mut col_in = vec![0u8; h];
                for y in 0..h {
                    col_in[y] = tmp[y * w + x];
                }
                sliding_morph_1d(&col_in, col_out, r, dilate);
            });
        let mut out = vec![0u8; w * h];
        out.par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, out_row)| {
                for (x, dst) in out_row.iter_mut().enumerate() {
                    *dst = cols_t[x * h + y];
                }
            });
        out
    };

    if r_lo == r_hi || frac <= 1e-4 {
        return run_int(r_lo);
    }
    let lo_buf = run_int(r_lo);
    let hi_buf = run_int(r_hi);
    lo_buf
        .par_iter()
        .zip(hi_buf.par_iter())
        .map(|(&a, &b)| {
            let v = f32::from(a) * (1.0 - frac) + f32::from(b) * frac;
            v.round().clamp(0.0, 255.0) as u8
        })
        .collect()
}

#[inline]
pub(super) fn perceptual_rgb_distance(a: [u8; 3], b: [u8; 3]) -> f32 {
    let dr = (f32::from(a[0]) - f32::from(b[0])) / 255.0;
    let dg = (f32::from(a[1]) - f32::from(b[1])) / 255.0;
    let db = (f32::from(a[2]) - f32::from(b[2])) / 255.0;
    let r_mean = 0.5 * (f32::from(a[0]) + f32::from(b[0])) / 255.0;
    let wr = 2.0 + r_mean;
    let wg = 4.0;
    let wb = 3.0 - r_mean;
    ((wr * dr * dr + wg * dg * dg + wb * db * db) / 9.0).sqrt()
}

fn sliding_morph_1d(src: &[u8], dst: &mut [u8], radius: usize, dilate: bool) {
    let n = src.len();
    if n == 0 {
        return;
    }
    let mut dq: VecDeque<usize> = VecDeque::with_capacity(radius * 2 + 2);
    let r = radius.min(n.saturating_sub(1));

    // Preload initial window [0..=r]
    for i in 0..=r {
        let val = src[i];
        while let Some(&back) = dq.back() {
            if (dilate && src[back] <= val) || (!dilate && src[back] >= val) {
                dq.pop_back();
            } else {
                break;
            }
        }
        dq.push_back(i);
    }

    for (i, dst_val) in dst.iter_mut().enumerate().take(n) {
        if i > 0 {
            let enter = i + r;
            if enter < n {
                let val = src[enter];
                while let Some(&back) = dq.back() {
                    if (dilate && src[back] <= val) || (!dilate && src[back] >= val) {
                        dq.pop_back();
                    } else {
                        break;
                    }
                }
                dq.push_back(enter);
            }
            if let Some(&front) = dq.front()
                && i > r
                && front < i - r
            {
                dq.pop_front();
            }
        }
        *dst_val = src[*dq.front().expect("monotonic deque non-empty")];
    }
}

pub(super) fn resample_r8_bilinear(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
    let w = dw as usize;
    let h = dh as usize;
    let mut out = vec![0u8; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let v = (y as f32 + 0.5) / dh as f32;
            for (x, dst) in row.iter_mut().enumerate() {
                let u = (x as f32 + 0.5) / dw as f32;
                *dst = f32_to_u8(sample_bilinear_r8(src, sw, sh, u, v));
            }
        });
    out
}
