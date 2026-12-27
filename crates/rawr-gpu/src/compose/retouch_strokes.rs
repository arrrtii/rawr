use super::cpu_blend::{f32_to_u8, sample_bilinear_rgba8};
use super::retouch::{
    SubRectSnapshot, brush_falloff, mask_nonzero_bbox, polyline_distance_uv, sample_local_mean_rgb,
    sample_selection_weight, shifted_source_bbox, stroke_effective_selection, stroke_pixel_bbox,
    tone_range_weight,
};
use super::selection::{SelectionOp, SelectionState};
use rawr_core::{RetouchStroke, RetouchStrokeKind};

/// Applies all non-destructive pixel [`RetouchStroke`]s sequentially to `rgba8`.
pub fn apply_retouch_strokes(rgba8: &mut [u8], width: u32, height: u32, strokes: &[RetouchStroke]) {
    apply_retouch_strokes_ex(rgba8, width, height, strokes, None, None);
}

/// Applies non-destructive pixel [`RetouchStroke`]s sequentially to `rgba8` with optional
/// `sample_source_rgba` (for `sample_all_layers` Clone/Heal) and optional [`SelectionState`]
/// clipping mask (intersected per-stroke with `stroke.selection_mask` when present).
pub fn apply_retouch_strokes_ex(
    rgba8: &mut [u8],
    width: u32,
    height: u32,
    strokes: &[RetouchStroke],
    sample_source_rgba: Option<&[u8]>,
    selection: Option<&SelectionState>,
) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba8.len() != w * h * 4 || strokes.is_empty() {
        return;
    }

    for stroke in strokes {
        let eff_sel_cow = stroke_effective_selection(stroke, selection);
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
                        let r = f32::from(rgba8[idx]) / 255.0;
                        let g = f32::from(rgba8[idx + 1]) / 255.0;
                        let b = f32::from(rgba8[idx + 2]) / 255.0;
                        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                        let k = (exp * wt * tone_range_weight(luma, *range) * 0.65).clamp(0.0, 1.0);
                        rgba8[idx] = f32_to_u8(r + (1.0 - r) * k);
                        rgba8[idx + 1] = f32_to_u8(g + (1.0 - g) * k);
                        rgba8[idx + 2] = f32_to_u8(b + (1.0 - b) * k);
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
                        let r = f32::from(rgba8[idx]) / 255.0;
                        let g = f32::from(rgba8[idx + 1]) / 255.0;
                        let b = f32::from(rgba8[idx + 2]) / 255.0;
                        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                        let k = (exp * wt * tone_range_weight(luma, *range) * 0.65).clamp(0.0, 1.0);
                        rgba8[idx] = f32_to_u8(r * (1.0 - k));
                        rgba8[idx + 1] = f32_to_u8(g * (1.0 - k));
                        rgba8[idx + 2] = f32_to_u8(b * (1.0 - k));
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
                        let r = f32::from(rgba8[idx]) / 255.0;
                        let g = f32::from(rgba8[idx + 1]) / 255.0;
                        let b = f32::from(rgba8[idx + 2]) / 255.0;
                        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                        let k = (fl * wt * 0.85).clamp(0.0, 1.0);
                        let factor = if *saturate { 1.0 + k } else { 1.0 - k };
                        rgba8[idx] = f32_to_u8(luma + (r - luma) * factor);
                        rgba8[idx + 1] = f32_to_u8(luma + (g - luma) * factor);
                        rgba8[idx + 2] = f32_to_u8(luma + (b - luma) * factor);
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
                let ext_source: Option<&[u8]> = if stroke.sample_all_layers {
                    sample_source_rgba.filter(|ext| ext.len() == rgba8.len())
                } else {
                    None
                };
                let local_snap: Option<SubRectSnapshot> = if ext_source.is_none() {
                    let shift = [source_uv[0] - anchor[0], source_uv[1] - anchor[1]];
                    let (sx0, sx1, sy0, sy1) =
                        shifted_source_bbox(x0, x1, y0, y1, shift, 2, width, height);
                    Some(SubRectSnapshot::capture(
                        rgba8, width, height, sx0, sx1, sy0, sy1,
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
                            sample_bilinear_rgba8(ext, width, height, su, sv)
                        } else {
                            local_snap
                                .as_ref()
                                .expect("local snapshot captured")
                                .sample_bilinear_uv(su, sv)
                        };
                        let idx = (y * w + x) * 4;
                        let a_s = (s[3] * wt).clamp(0.0, 1.0);
                        let a_d = f32::from(rgba8[idx + 3]) / 255.0;
                        let out_a = a_s + a_d * (1.0 - a_s);
                        if out_a > 1e-6 {
                            for c in 0..3 {
                                let d = f32::from(rgba8[idx + c]) / 255.0;
                                let out_c = (s[c] * a_s + d * a_d * (1.0 - a_s)) / out_a;
                                rgba8[idx + c] = f32_to_u8(out_c);
                            }
                            rgba8[idx + 3] = f32_to_u8(out_a);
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
                let ext_source: Option<&[u8]> = if stroke.sample_all_layers {
                    sample_source_rgba.filter(|ext| ext.len() == rgba8.len())
                } else {
                    None
                };
                let local_snaps: Option<(SubRectSnapshot, SubRectSnapshot)> =
                    if ext_source.is_none() {
                        let pad = rad_px as usize + 2;
                        let shift = [source_uv[0] - anchor[0], source_uv[1] - anchor[1]];
                        let (sx0, sx1, sy0, sy1) =
                            shifted_source_bbox(x0, x1, y0, y1, shift, pad, width, height);
                        let dx0 = x0.saturating_sub(pad);
                        let dx1 = (x1 + pad).min(w);
                        let dy0 = y0.saturating_sub(pad);
                        let dy1 = (y1 + pad).min(h);
                        Some((
                            SubRectSnapshot::capture(rgba8, width, height, sx0, sx1, sy0, sy1),
                            SubRectSnapshot::capture(rgba8, width, height, dx0, dx1, dy0, dy1),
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
                                sample_bilinear_rgba8(ext, width, height, su, sv),
                                sample_local_mean_rgb(ext, width, height, su, sv, rad_px),
                                sample_local_mean_rgb(ext, width, height, u, v, rad_px),
                            )
                        } else {
                            let (src_snap, dst_snap) =
                                local_snaps.as_ref().expect("local heal snapshots captured");
                            (
                                src_snap.sample_bilinear_uv(su, sv),
                                src_snap.sample_local_mean_rgb(su, sv, rad_px),
                                dst_snap.sample_local_mean_rgb(u, v, rad_px),
                            )
                        };
                        let idx = (y * w + x) * 4;
                        let healed = [
                            (dst_low[0] + (src_px[0] - src_low[0])).clamp(0.0, 1.0),
                            (dst_low[1] + (src_px[1] - src_low[1])).clamp(0.0, 1.0),
                            (dst_low[2] + (src_px[2] - src_low[2])).clamp(0.0, 1.0),
                        ];
                        let a_s = (src_px[3] * wt).clamp(0.0, 1.0);
                        let a_d = f32::from(rgba8[idx + 3]) / 255.0;
                        let out_a = a_s + a_d * (1.0 - a_s);
                        if out_a > 1e-6 {
                            for c in 0..3 {
                                let d = f32::from(rgba8[idx + c]) / 255.0;
                                let out_c = (healed[c] * a_s + d * a_d * (1.0 - a_s)) / out_a;
                                rgba8[idx + c] = f32_to_u8(out_c);
                            }
                            rgba8[idx + 3] = f32_to_u8(out_a);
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
                        let a_d = f32::from(rgba8[idx + 3]) / 255.0;
                        let out_a = a_s + a_d * (1.0 - a_s);
                        if out_a > 1e-6 {
                            for c in 0..3 {
                                let d = f32::from(rgba8[idx + c]) / 255.0;
                                let s = color_rgba[c].clamp(0.0, 1.0);
                                let out_c = (s * a_s + d * a_d * (1.0 - a_s)) / out_a;
                                rgba8[idx + c] = f32_to_u8(out_c);
                            }
                            rgba8[idx + 3] = f32_to_u8(out_a);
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
                        let a = f32::from(rgba8[idx + 3]) / 255.0;
                        rgba8[idx + 3] = f32_to_u8(a * (1.0 - wt));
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
                let snap = SubRectSnapshot::capture(
                    rgba8,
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
                                acc[0] += f32::from(px[0]) / 255.0 * kw;
                                acc[1] += f32::from(px[1]) / 255.0 * kw;
                                acc[2] += f32::from(px[2]) / 255.0 * kw;
                            }
                        }
                        let orig_px = snap.pixel_at(x, y);
                        let idx = (y * w + x) * 4;
                        for c in 0..3 {
                            let orig = f32::from(orig_px[c]) / 255.0;
                            rgba8[idx + c] = f32_to_u8(orig * (1.0 - wt) + acc[c] * wt);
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
                let snap = SubRectSnapshot::capture(
                    rgba8,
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
                                blur[0] += f32::from(px[0]) / 255.0 * kw;
                                blur[1] += f32::from(px[1]) / 255.0 * kw;
                                blur[2] += f32::from(px[2]) / 255.0 * kw;
                            }
                        }
                        let orig_px = snap.pixel_at(x, y);
                        let idx = (y * w + x) * 4;
                        let gain = 1.5 * str_clamped * wt;
                        for c in 0..3 {
                            let orig = f32::from(orig_px[c]) / 255.0;
                            let sharp = (orig + (orig - blur[c]) * gain).clamp(0.0, 1.0);
                            rgba8[idx + c] = f32_to_u8(sharp);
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

                // Seed the circular smudge pickup buffer at the stroke's initial point.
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
                            f32::from(rgba8[src_i]) / 255.0,
                            f32::from(rgba8[src_i + 1]) / 255.0,
                            f32::from(rgba8[src_i + 2]) / 255.0,
                            f32::from(rgba8[src_i + 3]) / 255.0,
                        ];
                    }
                }

                // Walk along each segment carrying & blending the pickup buffer forward.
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
                                    f32::from(rgba8[idx]) / 255.0,
                                    f32::from(rgba8[idx + 1]) / 255.0,
                                    f32::from(rgba8[idx + 2]) / 255.0,
                                    f32::from(rgba8[idx + 3]) / 255.0,
                                ];
                                let carried = pickup[bi];
                                for c in 0..3 {
                                    let blended = dst_orig[c] * (1.0 - wt) + carried[c] * wt;
                                    rgba8[idx + c] = f32_to_u8(blended);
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
                if lasso_uv.len() < 3 {
                    continue;
                }
                let raw_sel = SelectionState::from_lasso(width, height, lasso_uv);
                if raw_sel.is_empty() {
                    continue;
                }
                let mut feathered = raw_sel.clone();
                let feather_r = (width.min(height) as f32 * 0.012).clamp(1.5, 10.0);
                feathered.feather(feather_r);
                if let Some(sel) = eff_selection {
                    feathered.combine(sel, SelectionOp::Intersect);
                }

                let Some((lx0, lx1, ly0, ly1)) = mask_nonzero_bbox(&feathered.alpha_r8, w, h, 1)
                else {
                    continue;
                };

                if !*move_mode {
                    // Patch mode: sample source shifted by +target_offset_uv with luminance matching.
                    let dst_snap =
                        SubRectSnapshot::capture(rgba8, width, height, lx0, lx1, ly0, ly1);
                    let (sx0, sx1, sy0, sy1) = shifted_source_bbox(
                        lx0,
                        lx1,
                        ly0,
                        ly1,
                        *target_offset_uv,
                        2,
                        width,
                        height,
                    );
                    let src_snap =
                        SubRectSnapshot::capture(rgba8, width, height, sx0, sx1, sy0, sy1);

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
                                dst_sum[c] += f64::from(d_px[c]) / 255.0 * mw;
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
                                let d = f32::from(rgba8[idx + c]) / 255.0;
                                let patched = (s[c] + delta[c]).clamp(0.0, 1.0);
                                rgba8[idx + c] = f32_to_u8(d * (1.0 - m) + patched * m);
                            }
                        }
                    }
                } else {
                    // Content-Aware Move mode:
                    // Snapshot only the union of `feathered` and `raw_sel` bounding boxes padded by 2px
                    // so every 8-direction boundary ray hit and moved pixel lies inside `snap`.
                    let (ux0, ux1, uy0, uy1) = if let Some((rx0, rx1, ry0, ry1)) =
                        mask_nonzero_bbox(&raw_sel.alpha_r8, w, h, 16)
                    {
                        (lx0.min(rx0), lx1.max(rx1), ly0.min(ry0), ly1.max(ry1))
                    } else {
                        (lx0, lx1, ly0, ly1)
                    };
                    let snap = SubRectSnapshot::capture(
                        rgba8,
                        width,
                        height,
                        ux0.saturating_sub(2),
                        (ux1 + 2).min(w),
                        uy0.saturating_sub(2),
                        (uy1 + 2).min(h),
                    );

                    // Step 1: Fill vacated origin (raw_sel) with 8-direction boundary interpolation.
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
                                        let dist =
                                            ((dx * dx + dy * dy) as f32).sqrt() * step as f32;
                                        let wt = 1.0 / (dist * dist).max(1.0);
                                        let px = snap.pixel_at(nx as usize, ny as usize);
                                        acc[0] += f32::from(px[0]) / 255.0 * wt;
                                        acc[1] += f32::from(px[1]) / 255.0 * wt;
                                        acc[2] += f32::from(px[2]) / 255.0 * wt;
                                        w_tot += wt;
                                        break;
                                    }
                                }
                            }
                            if w_tot > 1e-6 {
                                let idx = (y * w + x) * 4;
                                for c in 0..3 {
                                    let fill = (acc[c] / w_tot).clamp(0.0, 1.0);
                                    let orig = f32::from(rgba8[idx + c]) / 255.0;
                                    rgba8[idx + c] = f32_to_u8(orig * (1.0 - m) + fill * m);
                                }
                            }
                        }
                    }

                    // Step 2: Paste the moved lasso pixels at +target_offset_uv with feathered edges.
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
                                let d = f32::from(rgba8[dst_idx + c]) / 255.0;
                                let s = f32::from(src_px[c]) / 255.0;
                                rgba8[dst_idx + c] = f32_to_u8(d * (1.0 - m) + s * m);
                            }
                        }
                    }
                }
            }
        }
    }
}
