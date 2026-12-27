//! Image/logo and anti-aliased analytic-SDF vector text watermark rendering.

use super::glyphs::{GlyphDef, StrokeOp, glyph_def};
use super::{HorizontalAlign, VerticalAlign, WatermarkPosition, WatermarkSettings};
use crate::ExportError;
use image::imageops::{FilterType, resize};
use image::{ImageBuffer, Rgba};
use rayon::prelude::*;
use std::f32::consts::PI;

/// Computes the top-left `(x, y)` origin for a watermark box of size `(box_w, box_h)`
/// inside `(img_w, img_h)` with `margin` inset, clamped strictly inside image bounds.
fn anchor_origin(
    img_w: u32,
    img_h: u32,
    box_w: u32,
    box_h: u32,
    position: WatermarkPosition,
    margin: i32,
) -> (i32, i32) {
    let iw = img_w as i32;
    let ih = img_h as i32;
    let bw = box_w as i32;
    let bh = box_h as i32;

    let raw_x = match position.horizontal_align() {
        HorizontalAlign::Left => margin,
        HorizontalAlign::Center => (iw - bw) / 2,
        HorizontalAlign::Right => iw - bw - margin,
    };
    let raw_y = match position.vertical_align() {
        VerticalAlign::Top => margin,
        VerticalAlign::Middle => (ih - bh) / 2,
        VerticalAlign::Bottom => ih - bh - margin,
    };

    let max_x = (iw - bw).max(0);
    let max_y = (ih - bh).max(0);
    (raw_x.clamp(0, max_x), raw_y.clamp(0, max_y))
}

// ============================================================================
// Image / Logo Watermark
// ============================================================================

pub(super) fn apply_image_watermark(
    img: &mut ImageBuffer<Rgba<u16>, Vec<u16>>,
    settings: &WatermarkSettings,
) -> Result<(), ExportError> {
    let path = settings.image_path.as_ref().ok_or_else(|| {
        ExportError::Container("image watermark selected without an image_path".to_owned())
    })?;
    if path.as_os_str().is_empty() {
        return Err(ExportError::Container(
            "watermark image_path is empty".to_owned(),
        ));
    }
    if !path.exists() {
        return Err(ExportError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("watermark image not found: {}", path.display()),
        )));
    }

    let opacity = settings.opacity.clamp(0.0, 1.0);
    if opacity <= 0.0 {
        return Ok(());
    }

    let loaded = image::open(path)?;
    let logo_src = loaded.to_rgba16();
    let (src_w, src_h) = logo_src.dimensions();
    if src_w == 0 || src_h == 0 {
        return Err(ExportError::Container(
            "watermark image has zero dimensions".to_owned(),
        ));
    }

    let (img_w, img_h) = img.dimensions();
    let long_edge = img_w.max(img_h) as f32;
    let short_edge = img_w.min(img_h) as f32;
    let scale_pct = settings.scale_percent.clamp(1.0, 25.0);
    let margin_px =
        (short_edge * (settings.margin_percent.clamp(0.0, 15.0) / 100.0)).round() as i32;

    let desired_w = (long_edge * (scale_pct / 100.0)).round().max(1.0);
    let aspect = src_h as f32 / src_w as f32;
    let mut target_w = desired_w;
    let mut target_h = (desired_w * aspect).max(1.0);

    // Ensure the logo fits cleanly inside the destination image.
    let max_w = img_w as f32;
    let max_h = img_h as f32;
    if target_w > max_w || target_h > max_h {
        let fit = (max_w / target_w).min(max_h / target_h);
        target_w = (target_w * fit).max(1.0);
        target_h = (target_h * fit).max(1.0);
    }

    let final_w = (target_w.round() as u32).clamp(1, img_w);
    let final_h = (target_h.round() as u32).clamp(1, img_h);

    let resized_logo = if final_w == src_w && final_h == src_h {
        logo_src
    } else {
        resize(&logo_src, final_w, final_h, FilterType::Lanczos3)
    };

    let (ox, oy) = anchor_origin(img_w, img_h, final_w, final_h, settings.position, margin_px);
    let ox_u = ox as u32;
    let oy_u = oy as u32;

    let img_stride = img_w as usize * 4;
    let logo_raw = resized_logo.as_raw();
    let logo_stride = final_w as usize * 4;
    let dst_raw = img.as_mut();

    let inv_max = 1.0f32 / 65535.0;
    let start_row = oy_u as usize;
    let end_row = (oy_u + final_h).min(img_h) as usize;
    let copy_w = final_w.min(img_w.saturating_sub(ox_u)) as usize;

    dst_raw[start_row * img_stride..end_row * img_stride]
        .par_chunks_exact_mut(img_stride)
        .enumerate()
        .for_each(|(ly, dst_row)| {
            let src_row = &logo_raw[ly * logo_stride..(ly + 1) * logo_stride];
            for lx in 0..copy_w {
                let s = lx * 4;
                let src_a = src_row[s + 3] as f32 * inv_max * opacity;
                if src_a <= 0.0 {
                    continue;
                }
                let d = (ox_u as usize + lx) * 4;
                let inv_a = 1.0 - src_a;

                for c in 0..3 {
                    let out = src_row[s + c] as f32 * src_a + dst_row[d + c] as f32 * inv_a;
                    dst_row[d + c] = out.round().clamp(0.0, 65535.0) as u16;
                }
                let dst_a = dst_row[d + 3] as f32 * inv_max;
                let out_a = (src_a + dst_a * inv_a).clamp(0.0, 1.0);
                dst_row[d + 3] = (out_a * 65535.0).round() as u16;
            }
        });

    Ok(())
}

// ============================================================================
// Anti-Aliased Vector Stroke Sans-Serif Text Watermark (Analytic Capsule SDF)
// ============================================================================

/// Screen-space precomputed line segment for fast analytic point-to-segment SDF.
#[derive(Debug, Clone, Copy)]
struct PixelSegment {
    ax: f32,
    ay: f32,
    abx: f32,
    aby: f32,
    inv_len_sq: f32,
    radius_mul: f32,
}

impl PixelSegment {
    #[inline]
    fn new(ax: f32, ay: f32, bx: f32, by: f32, radius_mul: f32) -> Self {
        let abx = bx - ax;
        let aby = by - ay;
        let len_sq = abx * abx + aby * aby;
        let inv_len_sq = if len_sq > 1e-8 { 1.0 / len_sq } else { 0.0 };
        Self {
            ax,
            ay,
            abx,
            aby,
            inv_len_sq,
            radius_mul,
        }
    }

    /// Signed distance from `(px, py)` to this capsule with base stroke radius `stroke_r`.
    #[inline]
    fn signed_distance(&self, px: f32, py: f32, stroke_r: f32) -> f32 {
        let apx = px - self.ax;
        let apy = py - self.ay;
        let t = ((apx * self.abx + apy * self.aby) * self.inv_len_sq).clamp(0.0, 1.0);
        let dx = apx - self.abx * t;
        let dy = apy - self.aby * t;
        (dx * dx + dy * dy).sqrt() - stroke_r * self.radius_mul
    }
}

/// Positioned glyph with its tight screen-space bounding box (before stroke/shadow pad).
struct PlacedGlyph {
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
    segments: Vec<PixelSegment>,
}

impl PlacedGlyph {
    #[inline]
    fn min_signed_distance(&self, px: f32, py: f32, stroke_r: f32, pad: f32) -> f32 {
        if px < self.min_x - pad
            || px > self.max_x + pad
            || py < self.min_y - pad
            || py > self.max_y + pad
        {
            return f32::INFINITY;
        }
        let mut best = f32::INFINITY;
        for seg in &self.segments {
            let d = seg.signed_distance(px, py, stroke_r);
            if d < best {
                best = d;
            }
        }
        best
    }
}

fn expand_glyph_segments(
    def: &GlyphDef,
    origin_x: f32,
    origin_y: f32,
    glyph_h: f32,
) -> Option<PlacedGlyph> {
    if def.ops.is_empty() {
        return None;
    }

    let mut segments = Vec::with_capacity(def.ops.len() * 4);
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    let mut include_pt = |x: f32, y: f32| {
        if x < min_x {
            min_x = x;
        }
        if x > max_x {
            max_x = x;
        }
        if y < min_y {
            min_y = y;
        }
        if y > max_y {
            max_y = y;
        }
    };

    for &op in def.ops {
        match op {
            StrokeOp::Seg(x0, y0, x1, y1) => {
                let ax = origin_x + x0 * glyph_h;
                let ay = origin_y + y0 * glyph_h;
                let bx = origin_x + x1 * glyph_h;
                let by = origin_y + y1 * glyph_h;
                include_pt(ax, ay);
                include_pt(bx, by);
                segments.push(PixelSegment::new(ax, ay, bx, by, 1.0));
            }
            StrokeOp::Dot(cx, cy, mul) => {
                let x = origin_x + cx * glyph_h;
                let y = origin_y + cy * glyph_h;
                include_pt(x, y);
                segments.push(PixelSegment::new(x, y, x, y, mul));
            }
            StrokeOp::Arc {
                cx,
                cy,
                rx,
                ry,
                start_deg,
                end_deg,
            } => {
                let sweep_deg = (end_deg - start_deg).abs();
                let approx_arc_px = (rx.max(ry) * glyph_h) * (sweep_deg * PI / 180.0);
                // Adapt subdivision count so chord error is always sub-pixel at any resolution.
                let steps = ((approx_arc_px / 2.0).ceil() as usize)
                    .clamp(((sweep_deg / 18.0).ceil() as usize).max(4), 48);

                let a0 = start_deg * (PI / 180.0);
                let a1 = end_deg * (PI / 180.0);
                let mut prev_x = origin_x + (cx + rx * a0.cos()) * glyph_h;
                let mut prev_y = origin_y + (cy + ry * a0.sin()) * glyph_h;
                include_pt(prev_x, prev_y);

                for i in 1..=steps {
                    let t = i as f32 / steps as f32;
                    let ang = a0 + (a1 - a0) * t;
                    let nx = origin_x + (cx + rx * ang.cos()) * glyph_h;
                    let ny = origin_y + (cy + ry * ang.sin()) * glyph_h;
                    include_pt(nx, ny);
                    segments.push(PixelSegment::new(prev_x, prev_y, nx, ny, 1.0));
                    prev_x = nx;
                    prev_y = ny;
                }
            }
        }
    }

    if segments.is_empty() {
        return None;
    }

    Some(PlacedGlyph {
        min_x,
        max_x,
        min_y,
        max_y,
        segments,
    })
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() < 1e-6 {
        return if x < edge0 { 0.0 } else { 1.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub(super) fn apply_text_watermark(
    img: &mut ImageBuffer<Rgba<u16>, Vec<u16>>,
    settings: &WatermarkSettings,
) {
    let text = settings.text.trim();
    if text.is_empty() {
        return;
    }
    let opacity = settings.opacity.clamp(0.0, 1.0);
    if opacity <= 0.0 {
        return;
    }

    let (img_w, img_h) = img.dimensions();
    let short_edge = img_w.min(img_h) as f32;
    let scale_pct = settings.scale_percent.clamp(1.0, 25.0);
    let margin_px =
        (short_edge * (settings.margin_percent.clamp(0.0, 15.0) / 100.0)).round() as i32;

    let mut glyph_h = (short_edge * (scale_pct / 100.0)).max(6.0);
    let tracking = 0.06f32;
    let line_height = 1.42f32;

    // Measure multi-line text in normalized glyph-height units.
    let lines: Vec<&str> = text.lines().collect();
    let line_widths_norm: Vec<f32> = lines
        .iter()
        .map(|line| {
            let mut w = 0.0f32;
            let mut first = true;
            for ch in line.chars() {
                if !first {
                    w += tracking;
                }
                first = false;
                w += glyph_def(ch).advance;
            }
            w
        })
        .collect();

    let max_line_w_norm = line_widths_norm.iter().copied().fold(0.0f32, f32::max);
    if max_line_w_norm <= 0.0 {
        return;
    }

    // Account for descenders on the last line (0.24) + stroke padding.
    let total_h_norm = (lines.len().saturating_sub(1) as f32) * line_height + 1.24;

    // Fit cleanly inside the destination image (respecting available width/height).
    let avail_w = (img_w as f32 - (margin_px.max(0) as f32))
        .max(img_w as f32 * 0.5)
        .min(img_w as f32);
    let avail_h = (img_h as f32 - (margin_px.max(0) as f32))
        .max(img_h as f32 * 0.5)
        .min(img_h as f32);

    let est_stroke_pad_ratio = 0.28f32;
    let raw_w = (max_line_w_norm + est_stroke_pad_ratio) * glyph_h;
    let raw_h = (total_h_norm + est_stroke_pad_ratio) * glyph_h;
    if raw_w > avail_w || raw_h > avail_h {
        let shrink = (avail_w / raw_w).min(avail_h / raw_h);
        glyph_h = (glyph_h * shrink).max(4.0);
    }

    let stroke_r = (glyph_h * 0.052).max(0.65);
    let aa = 0.65f32;
    let (shadow_dx, shadow_dy, shadow_blur) = if settings.drop_shadow {
        (
            (glyph_h * 0.045).max(1.0),
            (glyph_h * 0.065).max(1.0),
            (glyph_h * 0.085).max(1.5),
        )
    } else {
        (0.0, 0.0, 0.0)
    };

    // Extra padding around the unpadded text box for stroke radius, AA, and shadow.
    let pad_left = (stroke_r * 1.35 + aa).ceil();
    let pad_top = (stroke_r * 1.35 + aa).ceil();
    let pad_right = (stroke_r * 1.35 + aa + shadow_dx + shadow_blur).ceil();
    let pad_bottom = (stroke_r * 1.35 + aa + shadow_dy + shadow_blur).ceil();

    let box_w = ((max_line_w_norm * glyph_h) + pad_left + pad_right)
        .ceil()
        .max(1.0)
        .min(img_w as f32) as u32;
    let box_h = ((total_h_norm * glyph_h) + pad_top + pad_bottom)
        .ceil()
        .max(1.0)
        .min(img_h as f32) as u32;

    let (origin_x_i, origin_y_i) =
        anchor_origin(img_w, img_h, box_w, box_h, settings.position, margin_px);
    let base_x = origin_x_i as f32 + pad_left;
    let base_y = origin_y_i as f32 + pad_top;

    // Build screen-space glyphs across all lines.
    let mut glyphs = Vec::new();
    let h_align = settings.position.horizontal_align();
    for (line_idx, (line, &line_w_norm)) in lines.iter().zip(line_widths_norm.iter()).enumerate() {
        let align_offset_x = match h_align {
            HorizontalAlign::Left => 0.0,
            HorizontalAlign::Center => (max_line_w_norm - line_w_norm) * 0.5 * glyph_h,
            HorizontalAlign::Right => (max_line_w_norm - line_w_norm) * glyph_h,
        };
        let mut cursor_x = base_x + align_offset_x;
        let line_y = base_y + (line_idx as f32) * line_height * glyph_h;

        let mut first = true;
        for ch in line.chars() {
            if !first {
                cursor_x += tracking * glyph_h;
            }
            first = false;
            let def = glyph_def(ch);
            if let Some(placed) = expand_glyph_segments(&def, cursor_x, line_y, glyph_h) {
                glyphs.push(placed);
            }
            cursor_x += def.advance * glyph_h;
        }
    }

    if glyphs.is_empty() {
        return;
    }

    // Compute exact tight render bounds across all placed glyphs (clamped to image bounds).
    let query_pad = stroke_r * 1.4 + aa + shadow_blur + shadow_dx.max(shadow_dy) + 1.0;
    let mut min_px = f32::INFINITY;
    let mut max_px = f32::NEG_INFINITY;
    let mut min_py = f32::INFINITY;
    let mut max_py = f32::NEG_INFINITY;
    for g in &glyphs {
        min_px = min_px.min(g.min_x - pad_left);
        max_px = max_px.max(g.max_x + pad_right);
        min_py = min_py.min(g.min_y - pad_top);
        max_py = max_py.max(g.max_y + pad_bottom);
    }

    let x0 = (min_px.floor() as i32).clamp(0, img_w as i32) as usize;
    let x1 = (max_px.ceil() as i32).clamp(0, img_w as i32) as usize;
    let y0 = (min_py.floor() as i32).clamp(0, img_h as i32) as usize;
    let y1 = (max_py.ceil() as i32).clamp(0, img_h as i32) as usize;
    if x0 >= x1 || y0 >= y1 {
        return;
    }

    // Foreground and shadow colors in normalized [0, 1] sRGB.
    let (fg_rgb, shadow_rgb, shadow_strength) = if settings.light_text {
        (
            [250.0 / 255.0, 250.0 / 255.0, 250.0 / 255.0],
            [8.0 / 255.0, 8.0 / 255.0, 12.0 / 255.0],
            0.58f32,
        )
    } else {
        (
            [20.0 / 255.0, 20.0 / 255.0, 24.0 / 255.0],
            [245.0 / 255.0, 245.0 / 255.0, 248.0 / 255.0],
            0.46f32,
        )
    };

    let drop_shadow = settings.drop_shadow;
    let stride = img_w as usize * 4;
    let inv_max = 1.0f32 / 65535.0;
    let dst_raw = img.as_mut();

    dst_raw[y0 * stride..y1 * stride]
        .par_chunks_exact_mut(stride)
        .enumerate()
        .for_each(|(row_off, dst_row)| {
            let py = (y0 + row_off) as f32 + 0.5;
            let sy = py - shadow_dy;

            for x in x0..x1 {
                let px = x as f32 + 0.5;
                let sx = px - shadow_dx;

                let mut fg_dist = f32::INFINITY;
                let mut sh_dist = f32::INFINITY;

                for g in &glyphs {
                    let df = g.min_signed_distance(px, py, stroke_r, query_pad);
                    if df < fg_dist {
                        fg_dist = df;
                    }
                    if drop_shadow {
                        let ds = g.min_signed_distance(sx, sy, stroke_r, query_pad);
                        if ds < sh_dist {
                            sh_dist = ds;
                        }
                    }
                }

                let fg_cov = 1.0 - smoothstep(-aa, aa, fg_dist);
                let sh_cov = if drop_shadow && sh_dist < shadow_blur * 2.5 {
                    let blurred = 1.0 - smoothstep(-shadow_blur * 0.4, shadow_blur * 1.35, sh_dist);
                    blurred * shadow_strength
                } else {
                    0.0
                };

                if fg_cov <= 1e-4 && sh_cov <= 1e-4 {
                    continue;
                }

                // Group-opacity Porter-Duff compositing: foreground over drop shadow,
                // scaled by overall `opacity`, then composited over destination pixel.
                let inv_fg = 1.0 - fg_cov;
                let layer_a = fg_cov + sh_cov * inv_fg;
                let final_a = (layer_a * opacity).clamp(0.0, 1.0);
                let inv_final_a = 1.0 - final_a;

                let d = x * 4;
                for c in 0..3 {
                    let layer_premul =
                        (fg_rgb[c] * fg_cov + shadow_rgb[c] * sh_cov * inv_fg) * opacity;
                    let dst_norm = dst_row[d + c] as f32 * inv_max;
                    let out = (layer_premul + dst_norm * inv_final_a).clamp(0.0, 1.0);
                    dst_row[d + c] = (out * 65535.0).round() as u16;
                }
                let dst_a = dst_row[d + 3] as f32 * inv_max;
                let out_a = (final_a + dst_a * inv_final_a).clamp(0.0, 1.0);
                dst_row[d + 3] = (out_a * 65535.0).round() as u16;
            }
        });
}
