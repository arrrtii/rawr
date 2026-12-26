//! Professional resolution-independent export watermarks (anti-aliased SDF
//! vector text and Lanczos3-scaled RGBA image/logo compositing) in 16-bit sRGB.

use crate::ExportError;
use image::imageops::{FilterType, resize};
use image::{ImageBuffer, Rgba};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f32::consts::PI;
use std::path::PathBuf;

/// Watermark rendering mode applied during export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum WatermarkMode {
    #[default]
    None,
    Text,
    Image,
}

impl WatermarkMode {
    pub const ALL: [Self; 3] = [Self::None, Self::Text, Self::Image];

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Text => "Text Watermark",
            Self::Image => "Image / Logo",
        }
    }
}

/// Nine-point anchor placement for export watermarks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum WatermarkPosition {
    TopLeft,
    TopCenter,
    TopRight,
    MiddleLeft,
    Center,
    MiddleRight,
    BottomLeft,
    BottomCenter,
    #[default]
    BottomRight,
}

impl WatermarkPosition {
    pub const ALL: [Self; 9] = [
        Self::TopLeft,
        Self::TopCenter,
        Self::TopRight,
        Self::MiddleLeft,
        Self::Center,
        Self::MiddleRight,
        Self::BottomLeft,
        Self::BottomCenter,
        Self::BottomRight,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::TopLeft => "Top Left",
            Self::TopCenter => "Top Center",
            Self::TopRight => "Top Right",
            Self::MiddleLeft => "Middle Left",
            Self::Center => "Center",
            Self::MiddleRight => "Middle Right",
            Self::BottomLeft => "Bottom Left",
            Self::BottomCenter => "Bottom Center",
            Self::BottomRight => "Bottom Right",
        }
    }

    fn horizontal_align(self) -> HorizontalAlign {
        match self {
            Self::TopLeft | Self::MiddleLeft | Self::BottomLeft => HorizontalAlign::Left,
            Self::TopCenter | Self::Center | Self::BottomCenter => HorizontalAlign::Center,
            Self::TopRight | Self::MiddleRight | Self::BottomRight => HorizontalAlign::Right,
        }
    }

    fn vertical_align(self) -> VerticalAlign {
        match self {
            Self::TopLeft | Self::TopCenter | Self::TopRight => VerticalAlign::Top,
            Self::MiddleLeft | Self::Center | Self::MiddleRight => VerticalAlign::Middle,
            Self::BottomLeft | Self::BottomCenter | Self::BottomRight => VerticalAlign::Bottom,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HorizontalAlign {
    Left,
    Center,
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VerticalAlign {
    Top,
    Middle,
    Bottom,
}

/// Serializable configuration for export watermarks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WatermarkSettings {
    pub mode: WatermarkMode,
    /// Watermark text rendered in [`WatermarkMode::Text`] (default `"© rawr"`).
    pub text: String,
    /// Path to a PNG/WebP/image logo used in [`WatermarkMode::Image`].
    pub image_path: Option<PathBuf>,
    pub position: WatermarkPosition,
    /// Overall watermark opacity in `0.05..=1.0` (default `0.65`).
    pub opacity: f32,
    /// Size percentage in `1.0..=25.0`:
    /// - Text mode: glyph cap height as a percentage of the image short edge.
    /// - Image mode: logo width as a percentage of the image long edge.
    pub scale_percent: f32,
    /// Inset from image edges as a percentage of the image short edge (`0.0..=15.0`, default `2.5`).
    pub margin_percent: f32,
    /// `true` = crisp white (`#FAFAFA`) text with dark drop shadow;
    /// `false` = charcoal (`#141418`) text with subtle light shadow.
    pub light_text: bool,
    /// Whether to render a soft offset drop shadow behind text strokes (default `true`).
    pub drop_shadow: bool,
}

impl Default for WatermarkSettings {
    fn default() -> Self {
        Self {
            mode: WatermarkMode::None,
            text: "© rawr".to_owned(),
            image_path: None,
            position: WatermarkPosition::BottomRight,
            opacity: 0.65,
            scale_percent: 3.5,
            margin_percent: 2.5,
            light_text: true,
            drop_shadow: true,
        }
    }
}

/// Applies the configured watermark directly onto a 16-bit sRGB RGBA image buffer.
pub fn apply_watermark_rgba16(
    img: &mut ImageBuffer<Rgba<u16>, Vec<u16>>,
    settings: &WatermarkSettings,
) -> Result<(), ExportError> {
    if img.width() == 0 || img.height() == 0 {
        return Ok(());
    }
    match settings.mode {
        WatermarkMode::None => Ok(()),
        WatermarkMode::Text => {
            apply_text_watermark(img, settings);
            Ok(())
        }
        WatermarkMode::Image => apply_image_watermark(img, settings),
    }
}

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

fn apply_image_watermark(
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

/// Vector stroke primitive in normalized glyph coordinates:
/// - `y = 0.0`: cap top
/// - `y = 0.34`: lowercase x-height
/// - `y = 1.0`: baseline
/// - `y = 1.24`: descender bottom
#[derive(Debug, Clone, Copy)]
enum StrokeOp {
    Seg(f32, f32, f32, f32),
    /// Elliptical arc centered at `(cx, cy)` with radii `(rx, ry)` sweeping from
    /// `start_deg` to `end_deg` (screen coordinates: 0° = +X, 90° = +Y down).
    Arc {
        cx: f32,
        cy: f32,
        rx: f32,
        ry: f32,
        start_deg: f32,
        end_deg: f32,
    },
    /// Filled dot centered at `(cx, cy)` with relative radius multiplier (e.g. `1.25`).
    Dot(f32, f32, f32),
}

struct GlyphDef {
    advance: f32,
    ops: &'static [StrokeOp],
}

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

fn apply_text_watermark(img: &mut ImageBuffer<Rgba<u16>, Vec<u16>>, settings: &WatermarkSettings) {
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

// ============================================================================
// Geometric Sans-Serif Vector Stroke Font Definition
// ============================================================================

macro_rules! seg {
    ($x0:expr, $y0:expr, $x1:expr, $y1:expr) => {
        StrokeOp::Seg($x0, $y0, $x1, $y1)
    };
}

macro_rules! arc {
    ($cx:expr, $cy:expr, $rx:expr, $ry:expr, $start_deg:expr, $end_deg:expr) => {
        StrokeOp::Arc {
            cx: $cx,
            cy: $cy,
            rx: $rx,
            ry: $ry,
            start_deg: $start_deg,
            end_deg: $end_deg,
        }
    };
}

macro_rules! dot {
    ($cx:expr, $cy:expr) => {
        StrokeOp::Dot($cx, $cy, 1.3)
    };
}

fn glyph_def(ch: char) -> GlyphDef {
    use StrokeOp::Dot;

    match ch {
        ' ' | '\t' => GlyphDef {
            advance: 0.36,
            ops: &[],
        },

        // ---------------- Uppercase A-Z ----------------
        'A' => GlyphDef {
            advance: 0.64,
            ops: &[
                seg!(0.05, 1.0, 0.32, 0.0),
                seg!(0.32, 0.0, 0.59, 1.0),
                seg!(0.14, 0.68, 0.50, 0.68),
            ],
        },
        'B' => GlyphDef {
            advance: 0.64,
            ops: &[
                seg!(0.08, 0.0, 0.08, 1.0),
                seg!(0.08, 0.0, 0.33, 0.0),
                seg!(0.08, 0.48, 0.35, 0.48),
                seg!(0.08, 1.0, 0.35, 1.0),
                arc!(0.33, 0.24, 0.21, 0.24, -90.0, 90.0),
                arc!(0.35, 0.74, 0.23, 0.26, -90.0, 90.0),
            ],
        },
        'C' => GlyphDef {
            advance: 0.66,
            ops: &[arc!(0.36, 0.50, 0.29, 0.50, 38.0, 322.0)],
        },
        'D' => GlyphDef {
            advance: 0.66,
            ops: &[
                seg!(0.08, 0.0, 0.08, 1.0),
                seg!(0.08, 0.0, 0.28, 0.0),
                seg!(0.08, 1.0, 0.28, 1.0),
                arc!(0.28, 0.50, 0.31, 0.50, -90.0, 90.0),
            ],
        },
        'E' => GlyphDef {
            advance: 0.60,
            ops: &[
                seg!(0.08, 0.0, 0.08, 1.0),
                seg!(0.08, 0.0, 0.53, 0.0),
                seg!(0.08, 0.48, 0.46, 0.48),
                seg!(0.08, 1.0, 0.54, 1.0),
            ],
        },
        'F' => GlyphDef {
            advance: 0.56,
            ops: &[
                seg!(0.08, 0.0, 0.08, 1.0),
                seg!(0.08, 0.0, 0.52, 0.0),
                seg!(0.08, 0.48, 0.44, 0.48),
            ],
        },
        'G' => GlyphDef {
            advance: 0.72,
            ops: &[
                arc!(0.36, 0.50, 0.29, 0.50, 0.0, 325.0),
                seg!(0.38, 0.52, 0.65, 0.52),
                seg!(0.65, 0.52, 0.65, 1.0),
            ],
        },
        'H' => GlyphDef {
            advance: 0.66,
            ops: &[
                seg!(0.08, 0.0, 0.08, 1.0),
                seg!(0.58, 0.0, 0.58, 1.0),
                seg!(0.08, 0.48, 0.58, 0.48),
            ],
        },
        'I' => GlyphDef {
            advance: 0.26,
            ops: &[seg!(0.13, 0.0, 0.13, 1.0)],
        },
        'J' => GlyphDef {
            advance: 0.50,
            ops: &[
                seg!(0.41, 0.0, 0.41, 0.74),
                arc!(0.23, 0.74, 0.18, 0.26, 0.0, 165.0),
            ],
        },
        'K' => GlyphDef {
            advance: 0.62,
            ops: &[
                seg!(0.08, 0.0, 0.08, 1.0),
                seg!(0.55, 0.0, 0.08, 0.54),
                seg!(0.22, 0.39, 0.57, 1.0),
            ],
        },
        'L' => GlyphDef {
            advance: 0.54,
            ops: &[seg!(0.08, 0.0, 0.08, 1.0), seg!(0.08, 1.0, 0.50, 1.0)],
        },
        'M' => GlyphDef {
            advance: 0.80,
            ops: &[
                seg!(0.08, 1.0, 0.08, 0.0),
                seg!(0.08, 0.0, 0.40, 0.76),
                seg!(0.40, 0.76, 0.72, 0.0),
                seg!(0.72, 0.0, 0.72, 1.0),
            ],
        },
        'N' => GlyphDef {
            advance: 0.66,
            ops: &[
                seg!(0.08, 1.0, 0.08, 0.0),
                seg!(0.08, 0.0, 0.58, 1.0),
                seg!(0.58, 1.0, 0.58, 0.0),
            ],
        },
        'O' => GlyphDef {
            advance: 0.72,
            ops: &[arc!(0.36, 0.50, 0.29, 0.50, 0.0, 360.0)],
        },
        'P' => GlyphDef {
            advance: 0.62,
            ops: &[
                seg!(0.08, 0.0, 0.08, 1.0),
                seg!(0.08, 0.0, 0.34, 0.0),
                seg!(0.08, 0.54, 0.34, 0.54),
                arc!(0.34, 0.27, 0.22, 0.27, -90.0, 90.0),
            ],
        },
        'Q' => GlyphDef {
            advance: 0.74,
            ops: &[
                arc!(0.36, 0.50, 0.29, 0.50, 0.0, 360.0),
                seg!(0.44, 0.76, 0.67, 1.08),
            ],
        },
        'R' => GlyphDef {
            advance: 0.64,
            ops: &[
                seg!(0.08, 0.0, 0.08, 1.0),
                seg!(0.08, 0.0, 0.34, 0.0),
                seg!(0.08, 0.54, 0.34, 0.54),
                arc!(0.34, 0.27, 0.22, 0.27, -90.0, 90.0),
                seg!(0.35, 0.54, 0.57, 1.0),
            ],
        },
        'S' => GlyphDef {
            advance: 0.64,
            ops: &[
                arc!(0.32, 0.24, 0.23, 0.24, 110.0, 335.0),
                seg!(0.241, 0.466, 0.405, 0.515),
                arc!(0.32, 0.75, 0.25, 0.25, -70.0, 155.0),
            ],
        },
        'T' => GlyphDef {
            advance: 0.60,
            ops: &[seg!(0.04, 0.0, 0.56, 0.0), seg!(0.30, 0.0, 0.30, 1.0)],
        },
        'U' => GlyphDef {
            advance: 0.66,
            ops: &[
                seg!(0.08, 0.0, 0.08, 0.70),
                seg!(0.58, 0.0, 0.58, 0.70),
                arc!(0.33, 0.70, 0.25, 0.30, 0.0, 180.0),
            ],
        },
        'V' => GlyphDef {
            advance: 0.64,
            ops: &[seg!(0.05, 0.0, 0.32, 1.0), seg!(0.32, 1.0, 0.59, 0.0)],
        },
        'W' => GlyphDef {
            advance: 0.82,
            ops: &[
                seg!(0.05, 0.0, 0.22, 1.0),
                seg!(0.22, 1.0, 0.41, 0.26),
                seg!(0.41, 0.26, 0.60, 1.0),
                seg!(0.60, 1.0, 0.77, 0.0),
            ],
        },
        'X' => GlyphDef {
            advance: 0.62,
            ops: &[seg!(0.06, 0.0, 0.56, 1.0), seg!(0.56, 0.0, 0.06, 1.0)],
        },
        'Y' => GlyphDef {
            advance: 0.60,
            ops: &[
                seg!(0.05, 0.0, 0.30, 0.52),
                seg!(0.55, 0.0, 0.30, 0.52),
                seg!(0.30, 0.52, 0.30, 1.0),
            ],
        },
        'Z' => GlyphDef {
            advance: 0.60,
            ops: &[
                seg!(0.06, 0.0, 0.54, 0.0),
                seg!(0.54, 0.0, 0.06, 1.0),
                seg!(0.06, 1.0, 0.54, 1.0),
            ],
        },

        // ---------------- Lowercase a-z ----------------
        'a' => GlyphDef {
            advance: 0.56,
            ops: &[
                arc!(0.28, 0.50, 0.20, 0.16, 200.0, 360.0),
                seg!(0.48, 0.50, 0.48, 1.0),
                seg!(0.48, 0.64, 0.24, 0.64),
                arc!(0.24, 0.82, 0.18, 0.18, 90.0, 270.0),
                seg!(0.24, 1.0, 0.33, 1.0),
                seg!(0.33, 1.0, 0.48, 0.88),
            ],
        },
        'b' => GlyphDef {
            advance: 0.60,
            ops: &[
                seg!(0.08, 0.0, 0.08, 1.0),
                arc!(0.31, 0.67, 0.23, 0.33, 0.0, 360.0),
            ],
        },
        'c' => GlyphDef {
            advance: 0.54,
            ops: &[arc!(0.31, 0.67, 0.23, 0.33, 40.0, 320.0)],
        },
        'd' => GlyphDef {
            advance: 0.60,
            ops: &[
                seg!(0.52, 0.0, 0.52, 1.0),
                arc!(0.29, 0.67, 0.23, 0.33, 0.0, 360.0),
            ],
        },
        'e' => GlyphDef {
            advance: 0.58,
            ops: &[
                seg!(0.07, 0.66, 0.53, 0.66),
                arc!(0.30, 0.67, 0.23, 0.33, 38.0, 360.0),
            ],
        },
        'f' => GlyphDef {
            advance: 0.40,
            ops: &[
                seg!(0.19, 0.16, 0.19, 1.0),
                arc!(0.31, 0.16, 0.12, 0.16, 180.0, 315.0),
                seg!(0.06, 0.36, 0.36, 0.36),
            ],
        },
        'g' => GlyphDef {
            advance: 0.58,
            ops: &[
                arc!(0.29, 0.67, 0.22, 0.33, 0.0, 360.0),
                seg!(0.51, 0.34, 0.51, 1.02),
                arc!(0.29, 1.02, 0.22, 0.22, 0.0, 165.0),
            ],
        },
        'h' => GlyphDef {
            advance: 0.56,
            ops: &[
                seg!(0.08, 0.0, 0.08, 1.0),
                arc!(0.28, 0.58, 0.20, 0.24, 180.0, 360.0),
                seg!(0.48, 0.58, 0.48, 1.0),
            ],
        },
        'i' => GlyphDef {
            advance: 0.24,
            ops: &[seg!(0.12, 0.36, 0.12, 1.0), dot!(0.12, 0.11)],
        },
        'j' => GlyphDef {
            advance: 0.28,
            ops: &[
                seg!(0.20, 0.36, 0.20, 1.04),
                arc!(0.08, 1.04, 0.12, 0.20, 0.0, 150.0),
                dot!(0.20, 0.11),
            ],
        },
        'k' => GlyphDef {
            advance: 0.54,
            ops: &[
                seg!(0.08, 0.0, 0.08, 1.0),
                seg!(0.47, 0.34, 0.08, 0.72),
                seg!(0.21, 0.60, 0.49, 1.0),
            ],
        },
        'l' => GlyphDef {
            advance: 0.24,
            ops: &[seg!(0.12, 0.0, 0.12, 1.0)],
        },
        'm' => GlyphDef {
            advance: 0.82,
            ops: &[
                seg!(0.08, 0.34, 0.08, 1.0),
                arc!(0.25, 0.56, 0.17, 0.22, 180.0, 360.0),
                seg!(0.42, 0.56, 0.42, 1.0),
                arc!(0.58, 0.56, 0.16, 0.22, 180.0, 360.0),
                seg!(0.74, 0.56, 0.74, 1.0),
            ],
        },
        'n' => GlyphDef {
            advance: 0.56,
            ops: &[
                seg!(0.08, 0.34, 0.08, 1.0),
                arc!(0.28, 0.58, 0.20, 0.24, 180.0, 360.0),
                seg!(0.48, 0.58, 0.48, 1.0),
            ],
        },
        'o' => GlyphDef {
            advance: 0.60,
            ops: &[arc!(0.30, 0.67, 0.23, 0.33, 0.0, 360.0)],
        },
        'p' => GlyphDef {
            advance: 0.60,
            ops: &[
                seg!(0.08, 0.34, 0.08, 1.24),
                arc!(0.31, 0.67, 0.23, 0.33, 0.0, 360.0),
            ],
        },
        'q' => GlyphDef {
            advance: 0.60,
            ops: &[
                seg!(0.52, 0.34, 0.52, 1.24),
                arc!(0.29, 0.67, 0.23, 0.33, 0.0, 360.0),
            ],
        },
        'r' => GlyphDef {
            advance: 0.38,
            ops: &[
                seg!(0.08, 0.34, 0.08, 1.0),
                arc!(0.26, 0.56, 0.18, 0.22, 180.0, 295.0),
            ],
        },
        's' => GlyphDef {
            advance: 0.52,
            ops: &[
                arc!(0.26, 0.51, 0.18, 0.17, 110.0, 335.0),
                seg!(0.198, 0.67, 0.328, 0.69),
                arc!(0.26, 0.83, 0.19, 0.17, -70.0, 155.0),
            ],
        },
        't' => GlyphDef {
            advance: 0.38,
            ops: &[
                seg!(0.18, 0.08, 0.18, 0.84),
                arc!(0.30, 0.84, 0.12, 0.16, 70.0, 180.0),
                seg!(0.05, 0.36, 0.34, 0.36),
            ],
        },
        'u' => GlyphDef {
            advance: 0.56,
            ops: &[
                seg!(0.08, 0.34, 0.08, 0.76),
                arc!(0.28, 0.76, 0.20, 0.24, 0.0, 180.0),
                seg!(0.48, 0.34, 0.48, 1.0),
            ],
        },
        'v' => GlyphDef {
            advance: 0.54,
            ops: &[seg!(0.06, 0.34, 0.27, 1.0), seg!(0.27, 1.0, 0.48, 0.34)],
        },
        'w' => GlyphDef {
            advance: 0.76,
            ops: &[
                seg!(0.05, 0.34, 0.20, 1.0),
                seg!(0.20, 1.0, 0.38, 0.44),
                seg!(0.38, 0.44, 0.56, 1.0),
                seg!(0.56, 1.0, 0.71, 0.34),
            ],
        },
        'x' => GlyphDef {
            advance: 0.54,
            ops: &[seg!(0.06, 0.34, 0.48, 1.0), seg!(0.48, 0.34, 0.06, 1.0)],
        },
        'y' => GlyphDef {
            advance: 0.54,
            ops: &[
                seg!(0.06, 0.34, 0.27, 0.98),
                seg!(0.48, 0.34, 0.21, 1.18),
                seg!(0.21, 1.18, 0.13, 1.24),
            ],
        },
        'z' => GlyphDef {
            advance: 0.54,
            ops: &[
                seg!(0.07, 0.34, 0.47, 0.34),
                seg!(0.47, 0.34, 0.07, 1.0),
                seg!(0.07, 1.0, 0.47, 1.0),
            ],
        },

        // ---------------- Digits 0-9 ----------------
        '0' => GlyphDef {
            advance: 0.62,
            ops: &[arc!(0.31, 0.50, 0.23, 0.50, 0.0, 360.0)],
        },
        '1' => GlyphDef {
            advance: 0.62,
            ops: &[
                seg!(0.33, 0.0, 0.33, 1.0),
                seg!(0.14, 0.18, 0.33, 0.0),
                seg!(0.14, 1.0, 0.51, 1.0),
            ],
        },
        '2' => GlyphDef {
            advance: 0.62,
            ops: &[
                arc!(0.31, 0.26, 0.23, 0.26, 195.0, 390.0),
                seg!(0.51, 0.39, 0.08, 1.0),
                seg!(0.08, 1.0, 0.54, 1.0),
            ],
        },
        '3' => GlyphDef {
            advance: 0.62,
            ops: &[
                arc!(0.30, 0.24, 0.22, 0.24, 210.0, 450.0),
                arc!(0.30, 0.74, 0.24, 0.26, -90.0, 155.0),
            ],
        },
        '4' => GlyphDef {
            advance: 0.62,
            ops: &[
                seg!(0.43, 0.0, 0.43, 1.0),
                seg!(0.43, 0.0, 0.07, 0.68),
                seg!(0.07, 0.68, 0.55, 0.68),
            ],
        },
        '5' => GlyphDef {
            advance: 0.62,
            ops: &[
                seg!(0.51, 0.0, 0.13, 0.0),
                seg!(0.13, 0.0, 0.10, 0.47),
                arc!(0.30, 0.69, 0.24, 0.31, 225.0, 505.0),
            ],
        },
        '6' => GlyphDef {
            advance: 0.62,
            ops: &[
                arc!(0.33, 0.50, 0.25, 0.50, 175.0, 325.0),
                seg!(0.08, 0.54, 0.08, 0.70),
                arc!(0.31, 0.70, 0.23, 0.30, 0.0, 360.0),
            ],
        },
        '7' => GlyphDef {
            advance: 0.62,
            ops: &[seg!(0.07, 0.0, 0.54, 0.0), seg!(0.54, 0.0, 0.22, 1.0)],
        },
        '8' => GlyphDef {
            advance: 0.62,
            ops: &[
                arc!(0.31, 0.24, 0.21, 0.24, 0.0, 360.0),
                arc!(0.31, 0.74, 0.24, 0.26, 0.0, 360.0),
            ],
        },
        '9' => GlyphDef {
            advance: 0.62,
            ops: &[
                arc!(0.31, 0.30, 0.23, 0.30, 0.0, 360.0),
                seg!(0.54, 0.30, 0.54, 0.46),
                arc!(0.29, 0.50, 0.25, 0.50, -5.0, 145.0),
            ],
        },

        // ---------------- Symbols & Punctuation ----------------
        '\u{00A9}' => GlyphDef {
            // © Copyright symbol
            advance: 0.90,
            ops: &[
                arc!(0.45, 0.50, 0.39, 0.42, 0.0, 360.0),
                arc!(0.46, 0.50, 0.19, 0.22, 42.0, 318.0),
            ],
        },
        '\u{00AE}' => GlyphDef {
            // ® Registered trademark
            advance: 0.90,
            ops: &[
                arc!(0.45, 0.50, 0.39, 0.42, 0.0, 360.0),
                seg!(0.34, 0.28, 0.34, 0.72),
                seg!(0.34, 0.28, 0.47, 0.28),
                seg!(0.34, 0.51, 0.47, 0.51),
                arc!(0.47, 0.395, 0.11, 0.115, -90.0, 90.0),
                seg!(0.46, 0.51, 0.58, 0.72),
            ],
        },
        '\u{2022}' => GlyphDef {
            // • Bullet
            advance: 0.38,
            ops: &[Dot(0.19, 0.52, 2.0)],
        },
        '!' => GlyphDef {
            advance: 0.28,
            ops: &[seg!(0.14, 0.0, 0.14, 0.70), dot!(0.14, 0.96)],
        },
        '@' => GlyphDef {
            advance: 0.88,
            ops: &[
                arc!(0.44, 0.52, 0.37, 0.46, 48.0, 382.0),
                arc!(0.43, 0.52, 0.16, 0.20, 0.0, 360.0),
                seg!(0.59, 0.34, 0.59, 0.66),
                arc!(0.69, 0.66, 0.10, 0.11, 15.0, 180.0),
            ],
        },
        '#' => GlyphDef {
            advance: 0.66,
            ops: &[
                seg!(0.24, 0.04, 0.14, 0.96),
                seg!(0.52, 0.04, 0.42, 0.96),
                seg!(0.06, 0.34, 0.60, 0.34),
                seg!(0.04, 0.66, 0.58, 0.66),
            ],
        },
        '$' => GlyphDef {
            advance: 0.64,
            ops: &[
                seg!(0.32, -0.06, 0.32, 1.08),
                arc!(0.32, 0.26, 0.22, 0.22, 110.0, 335.0),
                seg!(0.245, 0.467, 0.40, 0.52),
                arc!(0.32, 0.74, 0.24, 0.23, -70.0, 155.0),
            ],
        },
        '%' => GlyphDef {
            advance: 0.78,
            ops: &[
                seg!(0.66, 0.04, 0.12, 0.96),
                arc!(0.21, 0.22, 0.13, 0.16, 0.0, 360.0),
                arc!(0.57, 0.78, 0.13, 0.16, 0.0, 360.0),
            ],
        },
        '^' => GlyphDef {
            advance: 0.50,
            ops: &[seg!(0.07, 0.38, 0.25, 0.04), seg!(0.25, 0.04, 0.43, 0.38)],
        },
        '&' => GlyphDef {
            advance: 0.68,
            ops: &[
                arc!(0.30, 0.22, 0.16, 0.20, 110.0, 440.0),
                seg!(0.24, 0.41, 0.60, 0.98),
                seg!(0.34, 0.42, 0.13, 0.63),
                arc!(0.28, 0.76, 0.20, 0.24, 15.0, 225.0),
                seg!(0.46, 0.85, 0.60, 0.58),
            ],
        },
        '*' => GlyphDef {
            advance: 0.48,
            ops: &[
                seg!(0.24, 0.06, 0.24, 0.46),
                seg!(0.07, 0.16, 0.41, 0.36),
                seg!(0.41, 0.16, 0.07, 0.36),
            ],
        },
        '(' => GlyphDef {
            advance: 0.36,
            ops: &[arc!(0.44, 0.52, 0.30, 0.66, 130.0, 230.0)],
        },
        ')' => GlyphDef {
            advance: 0.36,
            ops: &[arc!(-0.08, 0.52, 0.30, 0.66, -50.0, 50.0)],
        },
        '-' | '\u{2013}' => GlyphDef {
            advance: 0.42,
            ops: &[seg!(0.06, 0.56, 0.36, 0.56)],
        },
        '\u{2014}' => GlyphDef {
            advance: 0.68,
            ops: &[seg!(0.06, 0.56, 0.62, 0.56)],
        },
        '_' => GlyphDef {
            advance: 0.56,
            ops: &[seg!(0.04, 1.12, 0.52, 1.12)],
        },
        '=' => GlyphDef {
            advance: 0.54,
            ops: &[seg!(0.06, 0.40, 0.48, 0.40), seg!(0.06, 0.68, 0.48, 0.68)],
        },
        '+' => GlyphDef {
            advance: 0.54,
            ops: &[seg!(0.06, 0.54, 0.48, 0.54), seg!(0.27, 0.28, 0.27, 0.80)],
        },
        '[' => GlyphDef {
            advance: 0.34,
            ops: &[
                seg!(0.28, -0.02, 0.11, -0.02),
                seg!(0.11, -0.02, 0.11, 1.12),
                seg!(0.11, 1.12, 0.28, 1.12),
            ],
        },
        ']' => GlyphDef {
            advance: 0.34,
            ops: &[
                seg!(0.06, -0.02, 0.23, -0.02),
                seg!(0.23, -0.02, 0.23, 1.12),
                seg!(0.23, 1.12, 0.06, 1.12),
            ],
        },
        '{' => GlyphDef {
            advance: 0.38,
            ops: &[
                arc!(0.32, 0.14, 0.14, 0.16, 180.0, 270.0),
                seg!(0.18, 0.14, 0.18, 0.42),
                seg!(0.18, 0.42, 0.06, 0.54),
                seg!(0.06, 0.54, 0.18, 0.66),
                seg!(0.18, 0.66, 0.18, 0.96),
                arc!(0.32, 0.96, 0.14, 0.16, 90.0, 180.0),
            ],
        },
        '}' => GlyphDef {
            advance: 0.38,
            ops: &[
                arc!(0.06, 0.14, 0.14, 0.16, -90.0, 0.0),
                seg!(0.20, 0.14, 0.20, 0.42),
                seg!(0.20, 0.42, 0.32, 0.54),
                seg!(0.32, 0.54, 0.20, 0.66),
                seg!(0.20, 0.66, 0.20, 0.96),
                arc!(0.06, 0.96, 0.14, 0.16, 0.0, 90.0),
            ],
        },
        '|' => GlyphDef {
            advance: 0.28,
            ops: &[seg!(0.14, -0.04, 0.14, 1.14)],
        },
        '\\' => GlyphDef {
            advance: 0.44,
            ops: &[seg!(0.08, 0.0, 0.36, 1.04)],
        },
        '/' => GlyphDef {
            advance: 0.44,
            ops: &[seg!(0.36, 0.0, 0.08, 1.04)],
        },
        ';' => GlyphDef {
            advance: 0.28,
            ops: &[
                dot!(0.14, 0.44),
                dot!(0.14, 0.94),
                seg!(0.15, 0.96, 0.08, 1.18),
            ],
        },
        ':' => GlyphDef {
            advance: 0.28,
            ops: &[dot!(0.14, 0.44), dot!(0.14, 0.96)],
        },
        '\'' => GlyphDef {
            advance: 0.24,
            ops: &[seg!(0.12, 0.02, 0.12, 0.28)],
        },
        '"' => GlyphDef {
            advance: 0.38,
            ops: &[seg!(0.11, 0.02, 0.11, 0.28), seg!(0.27, 0.02, 0.27, 0.28)],
        },
        ',' => GlyphDef {
            advance: 0.26,
            ops: &[dot!(0.14, 0.94), seg!(0.15, 0.96, 0.08, 1.18)],
        },
        '.' => GlyphDef {
            advance: 0.26,
            ops: &[dot!(0.13, 0.96)],
        },
        '<' => GlyphDef {
            advance: 0.54,
            ops: &[seg!(0.46, 0.24, 0.08, 0.54), seg!(0.08, 0.54, 0.46, 0.84)],
        },
        '>' => GlyphDef {
            advance: 0.54,
            ops: &[seg!(0.08, 0.24, 0.46, 0.54), seg!(0.46, 0.54, 0.08, 0.84)],
        },
        '?' => GlyphDef {
            advance: 0.54,
            ops: &[
                arc!(0.27, 0.24, 0.20, 0.24, 195.0, 425.0),
                seg!(0.36, 0.46, 0.27, 0.58),
                seg!(0.27, 0.58, 0.27, 0.72),
                dot!(0.27, 0.96),
            ],
        },
        '~' => GlyphDef {
            advance: 0.56,
            ops: &[
                arc!(0.18, 0.56, 0.12, 0.12, 180.0, 360.0),
                arc!(0.42, 0.56, 0.12, 0.12, 0.0, 180.0),
            ],
        },
        '`' => GlyphDef {
            advance: 0.30,
            ops: &[seg!(0.08, 0.04, 0.22, 0.22)],
        },

        // Clean geometric fallback box for unsupported Unicode glyphs.
        _ => GlyphDef {
            advance: 0.54,
            ops: &[
                seg!(0.08, 0.12, 0.46, 0.12),
                seg!(0.46, 0.12, 0.46, 0.96),
                seg!(0.46, 0.96, 0.08, 0.96),
                seg!(0.08, 0.96, 0.08, 0.12),
            ],
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgba};
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(1);

    fn uniform_rgba16(
        width: u32,
        height: u32,
        r: u16,
        g: u16,
        b: u16,
    ) -> ImageBuffer<Rgba<u16>, Vec<u16>> {
        let mut raw = Vec::with_capacity((width * height * 4) as usize);
        for _ in 0..(width * height) {
            raw.extend_from_slice(&[r, g, b, u16::MAX]);
        }
        ImageBuffer::from_raw(width, height, raw).unwrap()
    }

    fn region_diff_count(
        a: &ImageBuffer<Rgba<u16>, Vec<u16>>,
        b: &ImageBuffer<Rgba<u16>, Vec<u16>>,
        x0: u32,
        y0: u32,
        x1: u32,
        y1: u32,
    ) -> usize {
        let mut diff = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                if a.get_pixel(x, y) != b.get_pixel(x, y) {
                    diff += 1;
                }
            }
        }
        diff
    }

    #[test]
    fn watermark_none_leaves_buffer_byte_identical() {
        let mut img = uniform_rgba16(320, 200, 12_345, 23_456, 34_567);
        let original = img.clone();
        let settings = WatermarkSettings {
            mode: WatermarkMode::None,
            text: "© 2026 Studio".to_owned(),
            ..Default::default()
        };

        apply_watermark_rgba16(&mut img, &settings).unwrap();
        assert_eq!(img.as_raw(), original.as_raw());
    }

    #[test]
    fn watermark_text_bottom_right_and_top_left_isolation() {
        let base = uniform_rgba16(640, 400, 8_000, 10_000, 12_000);

        // BottomRight watermark modifies bottom-right quadrant, leaves top-left completely untouched.
        let mut br_img = base.clone();
        let br_settings = WatermarkSettings {
            mode: WatermarkMode::Text,
            text: "© 2026 Studio".to_owned(),
            position: WatermarkPosition::BottomRight,
            opacity: 0.75,
            scale_percent: 5.0,
            margin_percent: 3.0,
            light_text: true,
            drop_shadow: true,
            ..Default::default()
        };
        apply_watermark_rgba16(&mut br_img, &br_settings).unwrap();

        let br_changed = region_diff_count(&base, &br_img, 320, 200, 640, 400);
        let tl_changed = region_diff_count(&base, &br_img, 0, 0, 320, 200);
        assert!(
            br_changed > 200,
            "expected substantial bottom-right text pixels modified, got {br_changed}"
        );
        assert_eq!(
            tl_changed, 0,
            "expected top-left quadrant completely untouched for BottomRight watermark"
        );

        // Verify light text visibly brightened at least some pixels in bottom-right.
        let mut max_luma = 0u16;
        for y in 200..400 {
            for x in 320..640 {
                max_luma = max_luma.max(br_img.get_pixel(x, y)[0]);
            }
        }
        assert!(
            max_luma > 40_000,
            "expected bright light-text stroke pixels, max_luma={max_luma}"
        );

        // TopLeft watermark modifies top-left quadrant, leaves bottom-right completely untouched.
        let mut tl_img = base.clone();
        let tl_settings = WatermarkSettings {
            mode: WatermarkMode::Text,
            text: "© 2026 Studio".to_owned(),
            position: WatermarkPosition::TopLeft,
            opacity: 0.75,
            scale_percent: 5.0,
            margin_percent: 3.0,
            light_text: true,
            drop_shadow: true,
            ..Default::default()
        };
        apply_watermark_rgba16(&mut tl_img, &tl_settings).unwrap();

        let tl_quad_changed = region_diff_count(&base, &tl_img, 0, 0, 320, 200);
        let br_quad_changed = region_diff_count(&base, &tl_img, 320, 200, 640, 400);
        assert!(
            tl_quad_changed > 200,
            "expected substantial top-left text pixels modified, got {tl_quad_changed}"
        );
        assert_eq!(
            br_quad_changed, 0,
            "expected bottom-right quadrant completely untouched for TopLeft watermark"
        );
    }

    #[test]
    fn watermark_text_dark_style_and_full_charset_coverage() {
        let mut img = uniform_rgba16(800, 300, 60_000, 60_000, 60_000);
        let settings = WatermarkSettings {
            mode: WatermarkMode::Text,
            text: "ABCDEFGHIJKLMNOPQRSTUVWXYZ\nabcdefghijklmnopqrstuvwxyz\n0123456789 © !@#$%^&*()-_=+[]{}|;:'\",.<>/?".to_owned(),
            position: WatermarkPosition::Center,
            opacity: 0.85,
            scale_percent: 4.5,
            margin_percent: 2.0,
            light_text: false,
            drop_shadow: false,
            ..Default::default()
        };

        apply_watermark_rgba16(&mut img, &settings).unwrap();

        let mut min_r = u16::MAX;
        for px in img.pixels() {
            min_r = min_r.min(px[0]);
        }
        assert!(
            min_r < 25_000,
            "expected dark charcoal text strokes to darken bright background, min_r={min_r}"
        );
    }

    #[test]
    fn watermark_image_composites_translucent_png_at_center() {
        // Generate a translucent 32x32 RGBA PNG logo: opaque pure red center with alpha=128 (50%).
        let tmp_dir = std::env::temp_dir().join(format!(
            "rawr_watermark_logo_test_{}_{}",
            std::process::id(),
            TEST_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&tmp_dir).unwrap();
        let logo_path = tmp_dir.join("logo.png");

        let logo: ImageBuffer<Rgba<u8>, Vec<u8>> = ImageBuffer::from_fn(32, 32, |x, y| {
            // Leave a 4px fully transparent border and a semi-transparent orange/red interior.
            if (4..28).contains(&x) && (4..28).contains(&y) {
                Rgba([255, 64, 0, 128])
            } else {
                Rgba([0, 0, 0, 0])
            }
        });
        logo.save(&logo_path).unwrap();

        let base = uniform_rgba16(400, 300, 10_000, 20_000, 40_000);
        let mut img = base.clone();
        let settings = WatermarkSettings {
            mode: WatermarkMode::Image,
            image_path: Some(logo_path.clone()),
            position: WatermarkPosition::Center,
            opacity: 0.8,
            scale_percent: 20.0, // 20% of 400 = 80x80 logo at center (x: 160..240, y: 110..190)
            margin_percent: 2.5,
            ..Default::default()
        };

        apply_watermark_rgba16(&mut img, &settings).unwrap();

        // Center pixel should be visibly blended toward red/orange (R increased, B decreased).
        let center_px = img.get_pixel(200, 150);
        let base_px = base.get_pixel(200, 150);
        assert!(
            center_px[0] > base_px[0] + 15_000,
            "expected center red channel to increase significantly: base={}, got={}",
            base_px[0],
            center_px[0]
        );
        assert!(
            center_px[2] < base_px[2] - 8_000,
            "expected center blue channel to decrease from blending: base={}, got={}",
            base_px[2],
            center_px[2]
        );
        assert_eq!(center_px[3], u16::MAX);

        // Corners must be 100% untouched.
        assert_eq!(region_diff_count(&base, &img, 0, 0, 100, 100), 0);
        assert_eq!(region_diff_count(&base, &img, 300, 200, 400, 300), 0);

        // Missing or unset image_path returns a clear ExportError.
        let mut err_img = base.clone();
        let missing_settings = WatermarkSettings {
            mode: WatermarkMode::Image,
            image_path: Some(tmp_dir.join("does_not_exist.png")),
            ..Default::default()
        };
        assert!(matches!(
            apply_watermark_rgba16(&mut err_img, &missing_settings),
            Err(ExportError::Io(_))
        ));

        let unset_settings = WatermarkSettings {
            mode: WatermarkMode::Image,
            image_path: None,
            ..Default::default()
        };
        assert!(matches!(
            apply_watermark_rgba16(&mut err_img, &unset_settings),
            Err(ExportError::Container(_))
        ));

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn watermark_enum_metadata_complete() {
        assert_eq!(WatermarkMode::ALL.len(), 3);
        assert_eq!(WatermarkMode::None.label(), "None");
        assert_eq!(WatermarkMode::Text.label(), "Text Watermark");
        assert_eq!(WatermarkMode::Image.label(), "Image / Logo");

        assert_eq!(WatermarkPosition::ALL.len(), 9);
        for pos in WatermarkPosition::ALL {
            assert!(!pos.label().is_empty());
        }
    }
}
