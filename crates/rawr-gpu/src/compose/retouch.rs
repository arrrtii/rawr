use super::canvas::prepare_layer_mask;
use super::cpu_blend::{f32_to_u8, sample_bilinear_r8};
use super::selection::{SelectionOp, SelectionState, perceptual_rgb_distance};
use super::shapes::composite_over_rgba;
use super::smart_filters::apply_smart_filter;
use rawr_core::{BlendMode, ComposeLayer, ComposeLayerKind, RetouchStroke, SmartFilter, ToneRange};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::VecDeque;
use std::f32::consts::PI;
use std::sync::Arc;

// ============================================================================
// Pixel Retouch Engine
// ============================================================================

#[inline]
pub(super) fn point_segment_dist_uv(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len_sq = abx * abx + aby * aby;
    let t = if len_sq > 1e-12 {
        (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cx = a[0] + t * abx;
    let cy = a[1] + t * aby;
    ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt()
}

pub(super) fn polyline_distance_uv(p: [f32; 2], pts: &[[f32; 2]]) -> f32 {
    if pts.is_empty() {
        return f32::INFINITY;
    }
    if pts.len() == 1 {
        return ((p[0] - pts[0][0]).powi(2) + (p[1] - pts[0][1]).powi(2)).sqrt();
    }
    let mut best = f32::INFINITY;
    for seg in pts.windows(2) {
        best = best.min(point_segment_dist_uv(p, seg[0], seg[1]));
    }
    best
}

#[inline]
pub(super) fn brush_falloff(dist: f32, radius: f32, hardness: f32) -> f32 {
    if dist >= radius || radius <= 1e-6 {
        return 0.0;
    }
    let t = (dist / radius).clamp(0.0, 1.0);
    let inner = hardness.clamp(0.0, 0.995);
    if t <= inner {
        1.0
    } else {
        let u = (t - inner) / (1.0 - inner);
        0.5 * (1.0 + (PI * u).cos())
    }
}

#[inline]
pub(super) fn tone_range_weight(luma: f32, range: ToneRange) -> f32 {
    let l = luma.clamp(0.0, 1.0);
    match range {
        ToneRange::Shadows => (1.0 - l).powi(2),
        ToneRange::Midtones => (4.0 * l * (1.0 - l)).clamp(0.0, 1.0),
        ToneRange::Highlights => l.powi(2),
    }
}

pub(super) fn stroke_pixel_bbox(
    pts: &[[f32; 2]],
    radius_uv: f32,
    width: u32,
    height: u32,
) -> Option<(usize, usize, usize, usize)> {
    if pts.is_empty() || radius_uv <= 1e-6 || width == 0 || height == 0 {
        return None;
    }
    let mut min_u = f32::INFINITY;
    let mut max_u = f32::NEG_INFINITY;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &[u, v] in pts {
        min_u = min_u.min(u);
        max_u = max_u.max(u);
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    let x0 = (((min_u - radius_uv).clamp(0.0, 1.0)) * width as f32).floor() as usize;
    let x1 = ((((max_u + radius_uv).clamp(0.0, 1.0)) * width as f32).ceil() as usize)
        .min(width as usize);
    let y0 = (((min_v - radius_uv).clamp(0.0, 1.0)) * height as f32).floor() as usize;
    let y1 = ((((max_v + radius_uv).clamp(0.0, 1.0)) * height as f32).ceil() as usize)
        .min(height as usize);
    if x0 >= x1 || y0 >= y1 {
        None
    } else {
        Some((x0, x1, y0, y1))
    }
}

pub(super) fn sample_local_mean_rgb(
    src: &[u8],
    width: u32,
    height: u32,
    u: f32,
    v: f32,
    rad_px: i32,
) -> [f32; 3] {
    let wi = width as i32;
    let hi = height as i32;
    let cx = ((u.clamp(0.0, 1.0) * width as f32).floor() as i32).clamp(0, wi - 1);
    let cy = ((v.clamp(0.0, 1.0) * height as f32).floor() as i32).clamp(0, hi - 1);
    let step = (rad_px / 3).max(1);
    let mut sum = [0.0f32; 3];
    let mut cnt = 0.0f32;
    let mut dy = -rad_px;
    while dy <= rad_px {
        let ny = (cy + dy).clamp(0, hi - 1) as usize;
        let mut dx = -rad_px;
        while dx <= rad_px {
            let nx = (cx + dx).clamp(0, wi - 1) as usize;
            let idx = (ny * width as usize + nx) * 4;
            sum[0] += f32::from(src[idx]) / 255.0;
            sum[1] += f32::from(src[idx + 1]) / 255.0;
            sum[2] += f32::from(src[idx + 2]) / 255.0;
            cnt += 1.0;
            dx += step;
        }
        dy += step;
    }
    let inv = 1.0 / cnt.max(1.0);
    [sum[0] * inv, sum[1] * inv, sum[2] * inv]
}

#[inline]
pub(super) fn sample_selection_weight(selection: Option<&SelectionState>, u: f32, v: f32) -> f32 {
    let Some(sel) = selection else {
        return 1.0;
    };
    if sel.width == 0
        || sel.height == 0
        || sel.alpha_r8.len() != (sel.width as usize).saturating_mul(sel.height as usize)
    {
        return 1.0;
    }
    sample_bilinear_r8(&sel.alpha_r8, sel.width, sel.height, u, v)
}

pub(super) struct SubRectSnapshot {
    x0: usize,
    y0: usize,
    sub_w: usize,
    sub_h: usize,
    full_w: u32,
    full_h: u32,
    data: Vec<u8>,
}

impl SubRectSnapshot {
    pub(super) fn capture(
        full_rgba8: &[u8],
        full_w: u32,
        full_h: u32,
        x0: usize,
        x1: usize,
        y0: usize,
        y1: usize,
    ) -> Self {
        let fw = full_w as usize;
        let fh = full_h as usize;
        let cx0 = x0.min(fw.saturating_sub(1));
        let cx1 = x1.min(fw).max((cx0 + 1).min(fw));
        let cy0 = y0.min(fh.saturating_sub(1));
        let cy1 = y1.min(fh).max((cy0 + 1).min(fh));
        let sub_w = cx1 - cx0;
        let sub_h = cy1 - cy0;
        let mut data = vec![0u8; sub_w * sub_h * 4];
        let row_bytes = sub_w * 4;
        for row in 0..sub_h {
            let src_start = ((cy0 + row) * fw + cx0) * 4;
            let dst_start = row * row_bytes;
            data[dst_start..dst_start + row_bytes]
                .copy_from_slice(&full_rgba8[src_start..src_start + row_bytes]);
        }
        Self {
            x0: cx0,
            y0: cy0,
            sub_w,
            sub_h,
            full_w,
            full_h,
            data,
        }
    }

    #[inline]
    pub(super) fn pixel_at(&self, full_x: usize, full_y: usize) -> [u8; 4] {
        let lx = full_x.saturating_sub(self.x0).min(self.sub_w - 1);
        let ly = full_y.saturating_sub(self.y0).min(self.sub_h - 1);
        let p = (ly * self.sub_w + lx) * 4;
        [
            self.data[p],
            self.data[p + 1],
            self.data[p + 2],
            self.data[p + 3],
        ]
    }

    #[inline]
    pub(super) fn sample_bilinear_uv(&self, u: f32, v: f32) -> [f32; 4] {
        let wi = self.full_w as i32;
        let hi = self.full_h as i32;
        let fx = u * self.full_w as f32 - 0.5;
        let fy = v * self.full_h as f32 - 0.5;
        let ix0 = fx.floor() as i32;
        let iy0 = fy.floor() as i32;
        let tx = fx - ix0 as f32;
        let ty = fy - iy0 as f32;

        let cx0 = ix0.clamp(0, wi - 1) as usize;
        let cx1 = (ix0 + 1).clamp(0, wi - 1) as usize;
        let cy0 = iy0.clamp(0, hi - 1) as usize;
        let cy1 = (iy0 + 1).clamp(0, hi - 1) as usize;

        let p00 = self.pixel_at(cx0, cy0);
        let p10 = self.pixel_at(cx1, cy0);
        let p01 = self.pixel_at(cx0, cy1);
        let p11 = self.pixel_at(cx1, cy1);

        let mut out = [0.0f32; 4];
        for c in 0..4 {
            let top = f32::from(p00[c]) * (1.0 - tx) + f32::from(p10[c]) * tx;
            let bot = f32::from(p01[c]) * (1.0 - tx) + f32::from(p11[c]) * tx;
            out[c] = (top * (1.0 - ty) + bot * ty) / 255.0;
        }
        out
    }

    pub(super) fn sample_local_mean_rgb(&self, u: f32, v: f32, rad_px: i32) -> [f32; 3] {
        let wi = self.full_w as i32;
        let hi = self.full_h as i32;
        let cx = ((u.clamp(0.0, 1.0) * self.full_w as f32).floor() as i32).clamp(0, wi - 1);
        let cy = ((v.clamp(0.0, 1.0) * self.full_h as f32).floor() as i32).clamp(0, hi - 1);
        let step = (rad_px / 3).max(1);
        let mut sum = [0.0f32; 3];
        let mut cnt = 0.0f32;
        let mut dy = -rad_px;
        while dy <= rad_px {
            let ny = (cy + dy).clamp(0, hi - 1) as usize;
            let mut dx = -rad_px;
            while dx <= rad_px {
                let nx = (cx + dx).clamp(0, wi - 1) as usize;
                let px = self.pixel_at(nx, ny);
                sum[0] += f32::from(px[0]) / 255.0;
                sum[1] += f32::from(px[1]) / 255.0;
                sum[2] += f32::from(px[2]) / 255.0;
                cnt += 1.0;
                dx += step;
            }
            dy += step;
        }
        let inv = 1.0 / cnt.max(1.0);
        [sum[0] * inv, sum[1] * inv, sum[2] * inv]
    }
}

/// Computes the padded pixel bounding box `[sx0..sx1, sy0..sy1)` covered by shifting
/// destination pixels `[x0..x1, y0..y1)` by `shift_uv = [du, dv]`.
#[allow(clippy::too_many_arguments)]
pub(super) fn shifted_source_bbox(
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    shift_uv: [f32; 2],
    pad_px: usize,
    width: u32,
    height: u32,
) -> (usize, usize, usize, usize) {
    let w = width as usize;
    let h = height as usize;
    let u_min = (x0 as f32 + 0.5) / width as f32;
    let u_max = ((x1.saturating_sub(1)) as f32 + 0.5) / width as f32;
    let v_min = (y0 as f32 + 0.5) / height as f32;
    let v_max = ((y1.saturating_sub(1)) as f32 + 0.5) / height as f32;

    let su_min = (u_min + shift_uv[0]).clamp(0.0, 1.0);
    let su_max = (u_max + shift_uv[0]).clamp(0.0, 1.0);
    let sv_min = (v_min + shift_uv[1]).clamp(0.0, 1.0);
    let sv_max = (v_max + shift_uv[1]).clamp(0.0, 1.0);

    let pad = pad_px as isize;
    let sx0 = ((su_min * width as f32).floor() as isize - pad).clamp(0, w as isize - 1) as usize;
    let sx1 = ((su_max * width as f32).ceil() as isize + pad).clamp(sx0 as isize + 1, w as isize)
        as usize;
    let sy0 = ((sv_min * height as f32).floor() as isize - pad).clamp(0, h as isize - 1) as usize;
    let sy1 = ((sv_max * height as f32).ceil() as isize + pad).clamp(sy0 as isize + 1, h as isize)
        as usize;
    (sx0, sx1, sy0, sy1)
}

pub(super) fn mask_nonzero_bbox(
    alpha_r8: &[u8],
    width: usize,
    height: usize,
    min_val: u8,
) -> Option<(usize, usize, usize, usize)> {
    let mut x0 = width;
    let mut x1 = 0usize;
    let mut y0 = height;
    let mut y1 = 0usize;
    for y in 0..height {
        let row = &alpha_r8[y * width..(y + 1) * width];
        for (x, &a) in row.iter().enumerate() {
            if a >= min_val {
                x0 = x0.min(x);
                x1 = x1.max(x + 1);
                y0 = y0.min(y);
                y1 = y1.max(y + 1);
            }
        }
    }
    if x0 < x1 && y0 < y1 {
        Some((x0, x1, y0, y1))
    } else {
        None
    }
}

pub(super) fn stroke_effective_selection<'a>(
    stroke: &RetouchStroke,
    explicit_selection: Option<&'a SelectionState>,
) -> Option<Cow<'a, SelectionState>> {
    let Some(mask) = stroke.selection_mask.as_ref() else {
        return explicit_selection.map(Cow::Borrowed);
    };
    let Some((arc_buf, mw, mh, inv)) = prepare_layer_mask(Some(mask)) else {
        return explicit_selection.map(Cow::Borrowed);
    };
    let mut buf = (*arc_buf).clone();
    if inv {
        for b in &mut buf {
            *b = 255 - *b;
        }
    }
    let mut stroke_sel = SelectionState {
        width: mw,
        height: mh,
        alpha_r8: buf,
    };
    if let Some(ext) = explicit_selection {
        if ext.width >= mw && ext.height >= mh {
            let mut merged = ext.clone();
            merged.combine(&stroke_sel, SelectionOp::Intersect);
            return Some(Cow::Owned(merged));
        }
        stroke_sel.combine(ext, SelectionOp::Intersect);
    }
    Some(Cow::Owned(stroke_sel))
}

/// Paint Bucket flood fill tool: fills contiguous or global pixels matching the seed color within
/// perceptual `tolerance` (`0..=1`), optionally clipped by `selection`.
#[allow(clippy::too_many_arguments)]
pub fn flood_fill_rgba8(
    rgba: &mut [u8],
    width: u32,
    height: u32,
    seed_uv: [f32; 2],
    fill_rgba: [u8; 4],
    tolerance: f32,
    contiguous: bool,
    selection: Option<&SelectionState>,
) {
    let w = width as usize;
    let h = height as usize;
    let pixel_count = w.saturating_mul(h);
    if w == 0 || h == 0 || rgba.len() != pixel_count * 4 {
        return;
    }

    let sx = ((seed_uv[0].clamp(0.0, 1.0) * width as f32).floor() as usize).min(w - 1);
    let sy = ((seed_uv[1].clamp(0.0, 1.0) * height as f32).floor() as usize).min(h - 1);
    let s_idx = (sy * w + sx) * 4;
    let seed = [
        rgba[s_idx],
        rgba[s_idx + 1],
        rgba[s_idx + 2],
        rgba[s_idx + 3],
    ];

    let tol = tolerance.clamp(0.0, 1.0);
    let hard = tol * 0.85;
    let soft = if tol <= 1e-6 {
        1e-5
    } else {
        (tol * 1.15).max(hard + 1e-4)
    };

    let eval_match = |buf: &[u8], idx: usize| -> f32 {
        let p = idx * 4;
        let rgb_d = perceptual_rgb_distance(
            [seed[0], seed[1], seed[2]],
            [buf[p], buf[p + 1], buf[p + 2]],
        );
        let alpha_d = (f32::from(seed[3]) - f32::from(buf[p + 3])).abs() / 255.0;
        let dist = rgb_d.max(alpha_d);
        if dist <= hard {
            1.0
        } else if dist >= soft {
            0.0
        } else {
            let t = ((soft - dist) / (soft - hard)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        }
    };

    let mut match_mask = vec![0.0f32; pixel_count];
    if contiguous {
        let mut visited = vec![false; pixel_count];
        let mut queue = VecDeque::new();
        let start = sy * w + sx;
        visited[start] = true;
        match_mask[start] = 1.0;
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
                let w_m = eval_match(rgba, n_idx);
                if w_m > 1e-4 {
                    match_mask[n_idx] = w_m;
                    queue.push_back((nx, ny));
                }
            }
        }
    } else {
        match_mask
            .par_iter_mut()
            .enumerate()
            .for_each(|(idx, out)| {
                *out = eval_match(rgba, idx);
            });
    }

    let fill_f = [
        f32::from(fill_rgba[0]) / 255.0,
        f32::from(fill_rgba[1]) / 255.0,
        f32::from(fill_rgba[2]) / 255.0,
        f32::from(fill_rgba[3]) / 255.0,
    ];
    rgba.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, row)| {
            let v = (y as f32 + 0.5) / height as f32;
            for x in 0..w {
                let m = match_mask[y * w + x];
                if m <= 1e-5 {
                    continue;
                }
                let u = (x as f32 + 0.5) / width as f32;
                let sel_w = sample_selection_weight(selection, u, v);
                let a_s = (fill_f[3] * m * sel_w).clamp(0.0, 1.0);
                if a_s <= 1e-5 {
                    continue;
                }
                let px = x * 4;
                if a_s >= 1.0 - 1e-5 {
                    row[px..px + 4].copy_from_slice(&fill_rgba);
                } else {
                    let dst = [
                        f32::from(row[px]) / 255.0,
                        f32::from(row[px + 1]) / 255.0,
                        f32::from(row[px + 2]) / 255.0,
                        f32::from(row[px + 3]) / 255.0,
                    ];
                    let comp = composite_over_rgba(dst, [fill_f[0], fill_f[1], fill_f[2], a_s]);
                    row[px] = f32_to_u8(comp[0]);
                    row[px + 1] = f32_to_u8(comp[1]);
                    row[px + 2] = f32_to_u8(comp[2]);
                    row[px + 3] = f32_to_u8(comp[3]);
                }
            }
        });
}

/// One-Click Frequency Separation: splits `src_rgba8` into a Low-Frequency Color layer and a
/// High-Frequency `LinearLight` 50%-gray Texture layer `(orig - low) * 0.5 + 128` that
/// mathematically reconstructs the original image when composited.
pub fn build_frequency_separation_layers(
    src_rgba8: &[u8],
    width: u32,
    height: u32,
    blur_radius_px: f32,
    use_surface_blur: bool,
) -> (ComposeLayer, ComposeLayer) {
    let pixel_count = (width as usize).saturating_mul(height as usize);
    let mut low = if src_rgba8.len() == pixel_count * 4 {
        src_rgba8.to_vec()
    } else {
        let mut padded = vec![0u8; pixel_count * 4];
        let n = src_rgba8.len().min(padded.len());
        padded[..n].copy_from_slice(&src_rgba8[..n]);
        padded
    };
    let orig = low.clone();

    let radius = blur_radius_px.clamp(0.5, 128.0);
    let filter = if use_surface_blur {
        SmartFilter::SurfaceBlur {
            radius_px: radius,
            threshold: 0.12,
        }
    } else {
        SmartFilter::GaussianBlur { radius_px: radius }
    };
    apply_smart_filter(&mut low, width, height, &filter);

    let mut high = vec![0u8; pixel_count * 4];
    high.par_chunks_exact_mut(4)
        .enumerate()
        .for_each(|(i, dst)| {
            let p = i * 4;
            for c in 0..3 {
                let o = f32::from(orig[p + c]) / 255.0;
                let l = f32::from(low[p + c]) / 255.0;
                dst[c] = f32_to_u8((o - l) * 0.5 + 0.5);
            }
            dst[3] = orig[p + 3];
        });

    let low_layer = ComposeLayer {
        id: "freq_low".to_owned(),
        name: "Low Frequency (Color)".to_owned(),
        blend_mode: BlendMode::Normal,
        kind: ComposeLayerKind::PixelLayer {
            width,
            height,
            rgba8: Arc::new(low),
        },
        ..Default::default()
    };
    let high_layer = ComposeLayer {
        id: "freq_high".to_owned(),
        name: "High Frequency (Texture)".to_owned(),
        blend_mode: BlendMode::LinearLight,
        kind: ComposeLayerKind::PixelLayer {
            width,
            height,
            rgba8: Arc::new(high),
        },
        ..Default::default()
    };

    (low_layer, high_layer)
}
