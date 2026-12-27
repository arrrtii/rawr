//! Native 16-bit (`u16` / `f32`) pixel retouch engine for full-fidelity Compose exports.
//!
//! Executes all non-destructive [`RetouchStrokeKind`] operations (Dodge, Burn, Sponge,
//! CloneStamp, HealBrush, Paint, Erase, BlurBrush, SharpenBrush, SmudgeBrush, and
//! PatchTransfer) directly in `f32` / `u16` space without ever quantizing pixels through
//! an 8-bit round-trip.

use super::cpu_blend::{f32_to_u16, sample_bilinear_rgba16};
use super::retouch::{
    brush_falloff, mask_nonzero_bbox, polyline_distance_uv, sample_selection_weight,
    shifted_source_bbox, stroke_effective_selection, stroke_pixel_bbox, tone_range_weight,
};
use super::selection::{SelectionOp, SelectionState};
use rawr_core::{LayerTransform, RetouchStroke, RetouchStrokeKind};
use rayon::prelude::*;

struct SubRectSnapshot16 {
    x0: usize,
    y0: usize,
    sub_w: usize,
    sub_h: usize,
    full_w: u32,
    full_h: u32,
    data: Vec<u16>,
}

impl SubRectSnapshot16 {
    fn capture(
        full_rgba16: &[u16],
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
        let mut data = vec![0u16; sub_w * sub_h * 4];
        let row_elems = sub_w * 4;
        for row in 0..sub_h {
            let src_start = ((cy0 + row) * fw + cx0) * 4;
            let dst_start = row * row_elems;
            data[dst_start..dst_start + row_elems]
                .copy_from_slice(&full_rgba16[src_start..src_start + row_elems]);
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
    fn pixel_at(&self, full_x: usize, full_y: usize) -> [u16; 4] {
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
    fn sample_bilinear_uv(&self, u: f32, v: f32) -> [f32; 4] {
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
            out[c] = (top * (1.0 - ty) + bot * ty) / 65_535.0;
        }
        out
    }

    fn sample_local_mean_rgb(&self, u: f32, v: f32, rad_px: i32) -> [f32; 3] {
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
                sum[0] += f32::from(px[0]) / 65_535.0;
                sum[1] += f32::from(px[1]) / 65_535.0;
                sum[2] += f32::from(px[2]) / 65_535.0;
                cnt += 1.0;
                dx += step;
            }
            dy += step;
        }
        let inv = 1.0 / cnt.max(1.0);
        [sum[0] * inv, sum[1] * inv, sum[2] * inv]
    }
}

fn sample_local_mean_rgb16(
    src: &[u16],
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
            sum[0] += f32::from(src[idx]) / 65_535.0;
            sum[1] += f32::from(src[idx + 1]) / 65_535.0;
            sum[2] += f32::from(src[idx + 2]) / 65_535.0;
            cnt += 1.0;
            dx += step;
        }
        dy += step;
    }
    let inv = 1.0 / cnt.max(1.0);
    [sum[0] * inv, sum[1] * inv, sum[2] * inv]
}

pub(super) fn resample_canvas_to_layer_space_rgba16(
    canvas_rgba16: &[u16],
    canvas_dims: (u32, u32),
    layer_dims: (u32, u32),
    transform: &LayerTransform,
) -> Vec<u16> {
    let (cw, ch) = canvas_dims;
    let (lw, lh) = layer_dims;
    let w = lw as usize;
    let h = lh as usize;
    let mut out = vec![0u16; w * h * 4];
    if cw == 0 || ch == 0 || w == 0 || h == 0 {
        return out;
    }
    out.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, row)| {
            let lv = (y as f32 + 0.5) / lh as f32;
            for x in 0..w {
                let lu = (x as f32 + 0.5) / lw as f32;
                let [cu, cv] = transform.forward_map_uv([lu, lv]);
                if (0.0..=1.0).contains(&cu) && (0.0..=1.0).contains(&cv) {
                    let s = sample_bilinear_rgba16(canvas_rgba16, cw, ch, cu, cv);
                    let px = x * 4;
                    row[px] = f32_to_u16(s[0]);
                    row[px + 1] = f32_to_u16(s[1]);
                    row[px + 2] = f32_to_u16(s[2]);
                    row[px + 3] = f32_to_u16(s[3]);
                }
            }
        });
    out
}

/// Applies non-destructive pixel [`RetouchStroke`]s sequentially to a 16-bit `RGBA16` buffer
/// natively in `f32`/`u16` precision without 8-bit quantization.
pub(super) fn apply_retouch_strokes_rgba16(
    rgba16: &mut [u16],
    width: u32,
    height: u32,
    strokes: &[RetouchStroke],
    sample_source_rgba16: Option<&[u16]>,
) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba16.len() != w * h * 4 || strokes.is_empty() {
        return;
    }

    for stroke in strokes {
        let eff_sel_cow = stroke_effective_selection(stroke, None);
        let eff_selection = eff_sel_cow.as_deref();
        match &stroke.kind {
            RetouchStrokeKind::Dodge { range, exposure } => {
                let Some((x0, x1, y0, y1)) =
                    stroke_pixel_bbox(&stroke.points_uv, stroke.radius_uv, width, height)
                else {
                    continue;
                };
                let exp = exposure.clamp(0.0, 2.0);
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) / height as f32;
                    for x in x0..x1 {
                        let u = (x as f32 + 0.5) / width as f32;
                        let dist = polyline_distance_uv([u, v], &stroke.points_uv);
                        let wt = brush_falloff(dist, stroke.radius_uv, stroke.hardness)
                            * sample_selection_weight(eff_selection, u, v);
                        if wt <= 1e-5 {
                            continue;
                        }
                        let idx = (y * w + x) * 4;
                        let r = f32::from(rgba16[idx]) / 65_535.0;
                        let g = f32::from(rgba16[idx + 1]) / 65_535.0;
                        let b = f32::from(rgba16[idx + 2]) / 65_535.0;
                        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                        let k = (exp * wt * tone_range_weight(luma, *range) * 0.65).clamp(0.0, 1.0);
                        rgba16[idx] = f32_to_u16(r + (1.0 - r) * k);
                        rgba16[idx + 1] = f32_to_u16(g + (1.0 - g) * k);
                        rgba16[idx + 2] = f32_to_u16(b + (1.0 - b) * k);
                    }
                }
            }
            RetouchStrokeKind::Burn { range, exposure } => {
                let Some((x0, x1, y0, y1)) =
                    stroke_pixel_bbox(&stroke.points_uv, stroke.radius_uv, width, height)
                else {
                    continue;
                };
                let exp = exposure.clamp(0.0, 2.0);
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) / height as f32;
                    for x in x0..x1 {
                        let u = (x as f32 + 0.5) / width as f32;
                        let dist = polyline_distance_uv([u, v], &stroke.points_uv);
                        let wt = brush_falloff(dist, stroke.radius_uv, stroke.hardness)
                            * sample_selection_weight(eff_selection, u, v);
                        if wt <= 1e-5 {
                            continue;
                        }
                        let idx = (y * w + x) * 4;
                        let r = f32::from(rgba16[idx]) / 65_535.0;
                        let g = f32::from(rgba16[idx + 1]) / 65_535.0;
                        let b = f32::from(rgba16[idx + 2]) / 65_535.0;
                        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                        let k = (exp * wt * tone_range_weight(luma, *range) * 0.65).clamp(0.0, 1.0);
                        rgba16[idx] = f32_to_u16(r * (1.0 - k));
                        rgba16[idx + 1] = f32_to_u16(g * (1.0 - k));
                        rgba16[idx + 2] = f32_to_u16(b * (1.0 - k));
                    }
                }
            }
            RetouchStrokeKind::Sponge { saturate, flow } => {
                let Some((x0, x1, y0, y1)) =
                    stroke_pixel_bbox(&stroke.points_uv, stroke.radius_uv, width, height)
                else {
                    continue;
                };
                let fl = flow.clamp(0.0, 2.0);
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) / height as f32;
                    for x in x0..x1 {
                        let u = (x as f32 + 0.5) / width as f32;
                        let dist = polyline_distance_uv([u, v], &stroke.points_uv);
                        let wt = brush_falloff(dist, stroke.radius_uv, stroke.hardness)
                            * sample_selection_weight(eff_selection, u, v);
                        if wt <= 1e-5 {
                            continue;
                        }
                        let idx = (y * w + x) * 4;
                        let r = f32::from(rgba16[idx]) / 65_535.0;
                        let g = f32::from(rgba16[idx + 1]) / 65_535.0;
                        let b = f32::from(rgba16[idx + 2]) / 65_535.0;
                        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                        let k = (fl * wt * 0.85).clamp(0.0, 1.0);
                        let factor = if *saturate { 1.0 + k } else { 1.0 - k };
                        rgba16[idx] = f32_to_u16(luma + (r - luma) * factor);
                        rgba16[idx + 1] = f32_to_u16(luma + (g - luma) * factor);
                        rgba16[idx + 2] = f32_to_u16(luma + (b - luma) * factor);
                    }
                }
            }
            RetouchStrokeKind::CloneStamp { source_uv, opacity } => {
                let Some((x0, x1, y0, y1)) =
                    stroke_pixel_bbox(&stroke.points_uv, stroke.radius_uv, width, height)
                else {
                    continue;
                };
                let op = opacity.clamp(0.0, 1.0);
                let anchor = stroke.points_uv[0];
                let ext_source: Option<&[u16]> = if stroke.sample_all_layers {
                    sample_source_rgba16.filter(|ext| ext.len() == rgba16.len())
                } else {
                    None
                };
                let local_snap = if ext_source.is_none() {
                    let shift = [source_uv[0] - anchor[0], source_uv[1] - anchor[1]];
                    let (sx0, sx1, sy0, sy1) =
                        shifted_source_bbox(x0, x1, y0, y1, shift, 2, width, height);
                    Some(SubRectSnapshot16::capture(
                        rgba16, width, height, sx0, sx1, sy0, sy1,
                    ))
                } else {
                    None
                };
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) / height as f32;
                    for x in x0..x1 {
                        let u = (x as f32 + 0.5) / width as f32;
                        let dist = polyline_distance_uv([u, v], &stroke.points_uv);
                        let wt = brush_falloff(dist, stroke.radius_uv, stroke.hardness)
                            * op
                            * sample_selection_weight(eff_selection, u, v);
                        if wt <= 1e-5 {
                            continue;
                        }
                        let su = (source_uv[0] + (u - anchor[0])).clamp(0.0, 1.0);
                        let sv = (source_uv[1] + (v - anchor[1])).clamp(0.0, 1.0);
                        let s = if let Some(ext) = ext_source {
                            sample_bilinear_rgba16(ext, width, height, su, sv)
                        } else if let Some(snap) = local_snap.as_ref() {
                            snap.sample_bilinear_uv(su, sv)
                        } else {
                            continue;
                        };
                        let idx = (y * w + x) * 4;
                        let a_s = (s[3] * wt).clamp(0.0, 1.0);
                        let a_d = f32::from(rgba16[idx + 3]) / 65_535.0;
                        let out_a = a_s + a_d * (1.0 - a_s);
                        if out_a > 1e-6 {
                            for c in 0..3 {
                                let d = f32::from(rgba16[idx + c]) / 65_535.0;
                                let out_c = (s[c] * a_s + d * a_d * (1.0 - a_s)) / out_a;
                                rgba16[idx + c] = f32_to_u16(out_c);
                            }
                            rgba16[idx + 3] = f32_to_u16(out_a);
                        }
                    }
                }
            }
            RetouchStrokeKind::HealBrush { source_uv, opacity } => {
                let Some((x0, x1, y0, y1)) =
                    stroke_pixel_bbox(&stroke.points_uv, stroke.radius_uv, width, height)
                else {
                    continue;
                };
                let op = opacity.clamp(0.0, 1.0);
                let anchor = stroke.points_uv[0];
                let rad_px = ((stroke.radius_uv * width.min(height) as f32) * 0.45)
                    .round()
                    .clamp(2.0, 18.0) as i32;
                let ext_source: Option<&[u16]> = if stroke.sample_all_layers {
                    sample_source_rgba16.filter(|ext| ext.len() == rgba16.len())
                } else {
                    None
                };
                let local_snaps = if ext_source.is_none() {
                    let pad = rad_px as usize + 2;
                    let shift = [source_uv[0] - anchor[0], source_uv[1] - anchor[1]];
                    let (sx0, sx1, sy0, sy1) =
                        shifted_source_bbox(x0, x1, y0, y1, shift, pad, width, height);
                    let dx0 = x0.saturating_sub(pad);
                    let dx1 = (x1 + pad).min(w);
                    let dy0 = y0.saturating_sub(pad);
                    let dy1 = (y1 + pad).min(h);
                    Some((
                        SubRectSnapshot16::capture(rgba16, width, height, sx0, sx1, sy0, sy1),
                        SubRectSnapshot16::capture(rgba16, width, height, dx0, dx1, dy0, dy1),
                    ))
                } else {
                    None
                };
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) / height as f32;
                    for x in x0..x1 {
                        let u = (x as f32 + 0.5) / width as f32;
                        let dist = polyline_distance_uv([u, v], &stroke.points_uv);
                        let wt = brush_falloff(dist, stroke.radius_uv, stroke.hardness)
                            * op
                            * sample_selection_weight(eff_selection, u, v);
                        if wt <= 1e-5 {
                            continue;
                        }
                        let su = (source_uv[0] + (u - anchor[0])).clamp(0.0, 1.0);
                        let sv = (source_uv[1] + (v - anchor[1])).clamp(0.0, 1.0);
                        let (src_px, src_low, dst_low) = if let Some(ext) = ext_source {
                            (
                                sample_bilinear_rgba16(ext, width, height, su, sv),
                                sample_local_mean_rgb16(ext, width, height, su, sv, rad_px),
                                sample_local_mean_rgb16(ext, width, height, u, v, rad_px),
                            )
                        } else if let Some((src_snap, dst_snap)) = local_snaps.as_ref() {
                            (
                                src_snap.sample_bilinear_uv(su, sv),
                                src_snap.sample_local_mean_rgb(su, sv, rad_px),
                                dst_snap.sample_local_mean_rgb(u, v, rad_px),
                            )
                        } else {
                            continue;
                        };
                        let idx = (y * w + x) * 4;
                        let healed = [
                            (dst_low[0] + (src_px[0] - src_low[0])).clamp(0.0, 1.0),
                            (dst_low[1] + (src_px[1] - src_low[1])).clamp(0.0, 1.0),
                            (dst_low[2] + (src_px[2] - src_low[2])).clamp(0.0, 1.0),
                        ];
                        let a_s = (src_px[3] * wt).clamp(0.0, 1.0);
                        let a_d = f32::from(rgba16[idx + 3]) / 65_535.0;
                        let out_a = a_s + a_d * (1.0 - a_s);
                        if out_a > 1e-6 {
                            for c in 0..3 {
                                let d = f32::from(rgba16[idx + c]) / 65_535.0;
                                let out_c = (healed[c] * a_s + d * a_d * (1.0 - a_s)) / out_a;
                                rgba16[idx + c] = f32_to_u16(out_c);
                            }
                            rgba16[idx + 3] = f32_to_u16(out_a);
                        }
                    }
                }
            }
            RetouchStrokeKind::Paint {
                color_rgba,
                opacity,
            } => {
                let Some((x0, x1, y0, y1)) =
                    stroke_pixel_bbox(&stroke.points_uv, stroke.radius_uv, width, height)
                else {
                    continue;
                };
                let paint_a = color_rgba[3].clamp(0.0, 1.0) * opacity.clamp(0.0, 1.0);
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) / height as f32;
                    for x in x0..x1 {
                        let u = (x as f32 + 0.5) / width as f32;
                        let dist = polyline_distance_uv([u, v], &stroke.points_uv);
                        let a_s = brush_falloff(dist, stroke.radius_uv, stroke.hardness)
                            * paint_a
                            * sample_selection_weight(eff_selection, u, v);
                        if a_s <= 1e-5 {
                            continue;
                        }
                        let idx = (y * w + x) * 4;
                        let a_d = f32::from(rgba16[idx + 3]) / 65_535.0;
                        let out_a = a_s + a_d * (1.0 - a_s);
                        if out_a > 1e-6 {
                            for c in 0..3 {
                                let d = f32::from(rgba16[idx + c]) / 65_535.0;
                                let s = color_rgba[c].clamp(0.0, 1.0);
                                let out_c = (s * a_s + d * a_d * (1.0 - a_s)) / out_a;
                                rgba16[idx + c] = f32_to_u16(out_c);
                            }
                            rgba16[idx + 3] = f32_to_u16(out_a);
                        }
                    }
                }
            }
            RetouchStrokeKind::Erase { opacity } => {
                let Some((x0, x1, y0, y1)) =
                    stroke_pixel_bbox(&stroke.points_uv, stroke.radius_uv, width, height)
                else {
                    continue;
                };
                let op = opacity.clamp(0.0, 1.0);
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) / height as f32;
                    for x in x0..x1 {
                        let u = (x as f32 + 0.5) / width as f32;
                        let dist = polyline_distance_uv([u, v], &stroke.points_uv);
                        let wt = brush_falloff(dist, stroke.radius_uv, stroke.hardness)
                            * op
                            * sample_selection_weight(eff_selection, u, v);
                        if wt <= 1e-5 {
                            continue;
                        }
                        let idx = (y * w + x) * 4;
                        let a = f32::from(rgba16[idx + 3]) / 65_535.0;
                        rgba16[idx + 3] = f32_to_u16(a * (1.0 - wt));
                    }
                }
            }
            RetouchStrokeKind::BlurBrush { strength } => {
                let Some((x0, x1, y0, y1)) =
                    stroke_pixel_bbox(&stroke.points_uv, stroke.radius_uv, width, height)
                else {
                    continue;
                };
                let str_clamped = strength.clamp(0.0, 1.0);
                if str_clamped <= 1e-5 {
                    continue;
                }
                let snap = SubRectSnapshot16::capture(
                    rgba16,
                    width,
                    height,
                    x0.saturating_sub(2),
                    (x1 + 2).min(w),
                    y0.saturating_sub(2),
                    (y1 + 2).min(h),
                );
                let wi = w as i32;
                let hi = h as i32;
                const K5: [f32; 5] = [1.0, 4.0, 6.0, 4.0, 1.0];
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) / height as f32;
                    let yi = y as i32;
                    for x in x0..x1 {
                        let u = (x as f32 + 0.5) / width as f32;
                        let dist = polyline_distance_uv([u, v], &stroke.points_uv);
                        let wt = brush_falloff(dist, stroke.radius_uv, stroke.hardness)
                            * str_clamped
                            * sample_selection_weight(eff_selection, u, v);
                        if wt <= 1e-5 {
                            continue;
                        }
                        let xi = x as i32;
                        let mut acc = [0.0f32; 3];
                        for dy in -2..=2 {
                            let ny = (yi + dy).clamp(0, hi - 1) as usize;
                            let wy = K5[(dy + 2) as usize];
                            for dx in -2..=2 {
                                let nx = (xi + dx).clamp(0, wi - 1) as usize;
                                let kw = wy * K5[(dx + 2) as usize] * (1.0 / 256.0);
                                let px = snap.pixel_at(nx, ny);
                                acc[0] += f32::from(px[0]) / 65_535.0 * kw;
                                acc[1] += f32::from(px[1]) / 65_535.0 * kw;
                                acc[2] += f32::from(px[2]) / 65_535.0 * kw;
                            }
                        }
                        let orig_px = snap.pixel_at(x, y);
                        let idx = (y * w + x) * 4;
                        for c in 0..3 {
                            let orig = f32::from(orig_px[c]) / 65_535.0;
                            rgba16[idx + c] = f32_to_u16(orig * (1.0 - wt) + acc[c] * wt);
                        }
                    }
                }
            }
            RetouchStrokeKind::SharpenBrush { strength } => {
                let Some((x0, x1, y0, y1)) =
                    stroke_pixel_bbox(&stroke.points_uv, stroke.radius_uv, width, height)
                else {
                    continue;
                };
                let str_clamped = strength.clamp(0.0, 2.0);
                if str_clamped <= 1e-5 {
                    continue;
                }
                let snap = SubRectSnapshot16::capture(
                    rgba16,
                    width,
                    height,
                    x0.saturating_sub(1),
                    (x1 + 1).min(w),
                    y0.saturating_sub(1),
                    (y1 + 1).min(h),
                );
                let wi = w as i32;
                let hi = h as i32;
                const K3: [f32; 3] = [1.0, 2.0, 1.0];
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) / height as f32;
                    let yi = y as i32;
                    for x in x0..x1 {
                        let u = (x as f32 + 0.5) / width as f32;
                        let dist = polyline_distance_uv([u, v], &stroke.points_uv);
                        let wt = brush_falloff(dist, stroke.radius_uv, stroke.hardness)
                            * sample_selection_weight(eff_selection, u, v);
                        if wt <= 1e-5 {
                            continue;
                        }
                        let xi = x as i32;
                        let mut blur = [0.0f32; 3];
                        for dy in -1..=1 {
                            let ny = (yi + dy).clamp(0, hi - 1) as usize;
                            let wy = K3[(dy + 1) as usize];
                            for dx in -1..=1 {
                                let nx = (xi + dx).clamp(0, wi - 1) as usize;
                                let kw = wy * K3[(dx + 1) as usize] * (1.0 / 16.0);
                                let px = snap.pixel_at(nx, ny);
                                blur[0] += f32::from(px[0]) / 65_535.0 * kw;
                                blur[1] += f32::from(px[1]) / 65_535.0 * kw;
                                blur[2] += f32::from(px[2]) / 65_535.0 * kw;
                            }
                        }
                        let orig_px = snap.pixel_at(x, y);
                        let idx = (y * w + x) * 4;
                        let gain = 1.5 * str_clamped * wt;
                        for c in 0..3 {
                            let orig = f32::from(orig_px[c]) / 65_535.0;
                            let sharp = (orig + (orig - blur[c]) * gain).clamp(0.0, 1.0);
                            rgba16[idx + c] = f32_to_u16(sharp);
                        }
                    }
                }
            }
            RetouchStrokeKind::SmudgeBrush { strength } => {
                if stroke.points_uv.len() < 2 || stroke.radius_uv <= 1e-6 {
                    continue;
                }
                let str_clamped = strength.clamp(0.0, 1.0);
                if str_clamped <= 1e-5 {
                    continue;
                }
                let wf = width as f32;
                let hf = height as f32;
                let rad_px = (stroke.radius_uv * width.min(height) as f32)
                    .round()
                    .clamp(1.0, 96.0) as i32;
                let diam = (rad_px * 2 + 1) as usize;
                let step_px = (rad_px as f32 * 0.25).clamp(1.0, 4.0);
                let carry = (0.35 + 0.58 * str_clamped).clamp(0.0, 0.95);
                let wi = w as i32;
                let hi = h as i32;

                let mut pickup = vec![[0.0f32; 4]; diam * diam];
                let p0x = (stroke.points_uv[0][0] * wf).round() as i32;
                let p0y = (stroke.points_uv[0][1] * hf).round() as i32;
                for oy in -rad_px..=rad_px {
                    let sy = (p0y + oy).clamp(0, hi - 1) as usize;
                    for ox in -rad_px..=rad_px {
                        let sx = (p0x + ox).clamp(0, wi - 1) as usize;
                        let src_i = (sy * w + sx) * 4;
                        let bi = (oy + rad_px) as usize * diam + (ox + rad_px) as usize;
                        pickup[bi] = [
                            f32::from(rgba16[src_i]) / 65_535.0,
                            f32::from(rgba16[src_i + 1]) / 65_535.0,
                            f32::from(rgba16[src_i + 2]) / 65_535.0,
                            f32::from(rgba16[src_i + 3]) / 65_535.0,
                        ];
                    }
                }

                for seg in stroke.points_uv.windows(2) {
                    let ax = seg[0][0] * wf;
                    let ay = seg[0][1] * hf;
                    let bx = seg[1][0] * wf;
                    let by = seg[1][1] * hf;
                    let seg_len = ((bx - ax).powi(2) + (by - ay).powi(2)).sqrt();
                    let steps = (seg_len / step_px).ceil().max(1.0) as usize;
                    for s in 1..=steps {
                        let t = s as f32 / steps as f32;
                        let cx = (ax + (bx - ax) * t).round() as i32;
                        let cy = (ay + (by - ay) * t).round() as i32;
                        for oy in -rad_px..=rad_px {
                            let py = cy + oy;
                            if py < 0 || py >= hi {
                                continue;
                            }
                            let v = (py as f32 + 0.5) / hf;
                            for ox in -rad_px..=rad_px {
                                let px = cx + ox;
                                if px < 0 || px >= wi {
                                    continue;
                                }
                                let dist_px = ((ox * ox + oy * oy) as f32).sqrt();
                                if dist_px >= rad_px as f32 {
                                    continue;
                                }
                                let u = (px as f32 + 0.5) / wf;
                                let wt = brush_falloff(
                                    dist_px / width.min(height) as f32,
                                    stroke.radius_uv,
                                    stroke.hardness,
                                ) * str_clamped
                                    * sample_selection_weight(eff_selection, u, v);
                                if wt <= 1e-5 {
                                    continue;
                                }
                                let idx = (py as usize * w + px as usize) * 4;
                                let bi = (oy + rad_px) as usize * diam + (ox + rad_px) as usize;
                                let dst_orig = [
                                    f32::from(rgba16[idx]) / 65_535.0,
                                    f32::from(rgba16[idx + 1]) / 65_535.0,
                                    f32::from(rgba16[idx + 2]) / 65_535.0,
                                    f32::from(rgba16[idx + 3]) / 65_535.0,
                                ];
                                let carried = pickup[bi];
                                for c in 0..3 {
                                    let blended = dst_orig[c] * (1.0 - wt) + carried[c] * wt;
                                    rgba16[idx + c] = f32_to_u16(blended);
                                    pickup[bi][c] =
                                        carried[c] * carry + dst_orig[c] * (1.0 - carry);
                                }
                            }
                        }
                    }
                }
            }
            RetouchStrokeKind::PatchTransfer {
                lasso_uv,
                target_offset_uv,
                move_mode,
            } => {
                apply_patch_transfer_rgba16(
                    rgba16,
                    (width, height),
                    lasso_uv,
                    *target_offset_uv,
                    *move_mode,
                    eff_selection,
                );
            }
        }
    }
}

fn apply_patch_transfer_rgba16(
    rgba16: &mut [u16],
    dims: (u32, u32),
    lasso_uv: &[[f32; 2]],
    target_offset_uv: [f32; 2],
    move_mode: bool,
    eff_selection: Option<&SelectionState>,
) {
    let (width, height) = dims;
    let w = width as usize;
    let h = height as usize;
    if lasso_uv.len() < 3 {
        return;
    }
    let raw_sel = SelectionState::from_lasso(width, height, lasso_uv);
    if raw_sel.is_empty() {
        return;
    }
    let mut feathered = raw_sel.clone();
    let feather_r = (width.min(height) as f32 * 0.012).clamp(1.5, 10.0);
    feathered.feather(feather_r);
    if let Some(sel) = eff_selection {
        feathered.combine(sel, SelectionOp::Intersect);
    }

    let Some((lx0, lx1, ly0, ly1)) = mask_nonzero_bbox(&feathered.alpha_r8, w, h, 1) else {
        return;
    };

    if !move_mode {
        let dst_snap = SubRectSnapshot16::capture(rgba16, width, height, lx0, lx1, ly0, ly1);
        let (sx0, sx1, sy0, sy1) =
            shifted_source_bbox(lx0, lx1, ly0, ly1, target_offset_uv, 2, width, height);
        let src_snap = SubRectSnapshot16::capture(rgba16, width, height, sx0, sx1, sy0, sy1);

        let mut dst_sum = [0.0f64; 3];
        let mut src_sum = [0.0f64; 3];
        let mut w_sum = 0.0f64;

        for y in ly0..ly1 {
            let v = (y as f32 + 0.5) / height as f32;
            for x in lx0..lx1 {
                let m = f32::from(feathered.alpha_r8[y * w + x]) / 255.0;
                if m <= 1e-4 {
                    continue;
                }
                let u = (x as f32 + 0.5) / width as f32;
                let su = (u + target_offset_uv[0]).clamp(0.0, 1.0);
                let sv = (v + target_offset_uv[1]).clamp(0.0, 1.0);
                let s = src_snap.sample_bilinear_uv(su, sv);
                let d_px = dst_snap.pixel_at(x, y);
                let mw = f64::from(m);
                for c in 0..3 {
                    dst_sum[c] += f64::from(d_px[c]) / 65_535.0 * mw;
                    src_sum[c] += f64::from(s[c]) * mw;
                }
                w_sum += mw;
            }
        }

        let inv = 1.0 / w_sum.max(1e-6);
        let delta = [
            ((dst_sum[0] - src_sum[0]) * inv) as f32 * 0.65,
            ((dst_sum[1] - src_sum[1]) * inv) as f32 * 0.65,
            ((dst_sum[2] - src_sum[2]) * inv) as f32 * 0.65,
        ];

        for y in ly0..ly1 {
            let v = (y as f32 + 0.5) / height as f32;
            for x in lx0..lx1 {
                let m = f32::from(feathered.alpha_r8[y * w + x]) / 255.0;
                if m <= 1e-4 {
                    continue;
                }
                let u = (x as f32 + 0.5) / width as f32;
                let su = (u + target_offset_uv[0]).clamp(0.0, 1.0);
                let sv = (v + target_offset_uv[1]).clamp(0.0, 1.0);
                let s = src_snap.sample_bilinear_uv(su, sv);
                let idx = (y * w + x) * 4;
                for c in 0..3 {
                    let d = f32::from(rgba16[idx + c]) / 65_535.0;
                    let patched = (s[c] + delta[c]).clamp(0.0, 1.0);
                    rgba16[idx + c] = f32_to_u16(d * (1.0 - m) + patched * m);
                }
            }
        }
    } else {
        let (ux0, ux1, uy0, uy1) =
            if let Some((rx0, rx1, ry0, ry1)) = mask_nonzero_bbox(&raw_sel.alpha_r8, w, h, 16) {
                (lx0.min(rx0), lx1.max(rx1), ly0.min(ry0), ly1.max(ry1))
            } else {
                (lx0, lx1, ly0, ly1)
            };
        let snap = SubRectSnapshot16::capture(
            rgba16,
            width,
            height,
            ux0.saturating_sub(2),
            (ux1 + 2).min(w),
            uy0.saturating_sub(2),
            (uy1 + 2).min(h),
        );

        let dirs: [(i32, i32); 8] = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-1, -1),
            (1, -1),
            (-1, 1),
            (1, 1),
        ];
        let wi = w as i32;
        let hi = h as i32;
        let max_steps = wi.max(hi);
        for y in ly0..ly1 {
            for x in lx0..lx1 {
                let m = f32::from(feathered.alpha_r8[y * w + x]) / 255.0;
                if m <= 1e-4 {
                    continue;
                }
                let mut acc = [0.0f32; 3];
                let mut w_tot = 0.0f32;
                for &(dx, dy) in &dirs {
                    for step in 1..=max_steps {
                        let nx = x as i32 + dx * step;
                        let ny = y as i32 + dy * step;
                        if nx < 0 || ny < 0 || nx >= wi || ny >= hi {
                            break;
                        }
                        let n_idx = ny as usize * w + nx as usize;
                        if raw_sel.alpha_r8[n_idx] < 16 {
                            let dist = ((dx * dx + dy * dy) as f32).sqrt() * step as f32;
                            let wt = 1.0 / (dist * dist).max(1.0);
                            let px = snap.pixel_at(nx as usize, ny as usize);
                            acc[0] += f32::from(px[0]) / 65_535.0 * wt;
                            acc[1] += f32::from(px[1]) / 65_535.0 * wt;
                            acc[2] += f32::from(px[2]) / 65_535.0 * wt;
                            w_tot += wt;
                            break;
                        }
                    }
                }
                if w_tot > 1e-6 {
                    let idx = (y * w + x) * 4;
                    for c in 0..3 {
                        let fill = (acc[c] / w_tot).clamp(0.0, 1.0);
                        let orig = f32::from(rgba16[idx + c]) / 65_535.0;
                        rgba16[idx + c] = f32_to_u16(orig * (1.0 - m) + fill * m);
                    }
                }
            }
        }

        let off_x = (target_offset_uv[0] * width as f32).round() as i32;
        let off_y = (target_offset_uv[1] * height as f32).round() as i32;
        for sy in ly0..ly1 {
            let dy = sy as i32 + off_y;
            if dy < 0 || dy >= hi {
                continue;
            }
            for sx in lx0..lx1 {
                let dx = sx as i32 + off_x;
                if dx < 0 || dx >= wi {
                    continue;
                }
                let s_idx = sy * w + sx;
                let m = f32::from(feathered.alpha_r8[s_idx]) / 255.0;
                if m <= 1e-4 {
                    continue;
                }
                let dst_idx = (dy as usize * w + dx as usize) * 4;
                let src_px = snap.pixel_at(sx, sy);
                for c in 0..3 {
                    let d = f32::from(rgba16[dst_idx + c]) / 65_535.0;
                    let s = f32::from(src_px[c]) / 65_535.0;
                    rgba16[dst_idx + c] = f32_to_u16(d * (1.0 - m) + s * m);
                }
            }
        }
    }
}
