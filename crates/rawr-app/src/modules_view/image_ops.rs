#[cfg(test)]
use super::MAX_PRINT_EXPORT_LONG_EDGE;
use super::UV_FULL;
use egui::{Rect, Vec2, pos2};
#[cfg(test)]
use rawr_catalog::ThumbnailCache;
use rawr_color::OutputColorSpace;
use rawr_export::{
    ExportFormat, ExportSettings, MetadataPolicy, OutputSharpening, RenderedImageBuffer,
    ResizeMode, WatermarkSettings, export_rendered_image,
};
use std::f32::consts::PI;
#[cfg(test)]
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_EXPORT_SEQ: AtomicU64 = AtomicU64::new(1);

#[cfg(test)]
pub(super) fn load_photo_rgba8(path: &Path, max_edge: u32) -> Result<(u32, u32, Vec<u8>), String> {
    if !path.is_file() {
        return Err(format!("Photo file not found: {}", path.display()));
    }
    let cache_dir =
        std::env::temp_dir().join(format!("rawr_modules_render_cache_{}", std::process::id()));
    let cache = ThumbnailCache::new(&cache_dir);
    let thumb = cache
        .get_or_generate(path, max_edge.clamp(64, MAX_PRINT_EXPORT_LONG_EDGE))
        .ok_or_else(|| format!("Failed to decode photo: {}", path.display()))?;
    Ok((thumb.width, thumb.height, thumb.rgba))
}

pub(super) fn encode_rgba8_to_jpeg(
    width: u32,
    height: u32,
    rgba8: &[u8],
    quality: u8,
) -> Result<Vec<u8>, String> {
    let mut rgba16_srgb = Vec::with_capacity(rgba8.len());
    for &b in rgba8 {
        rgba16_srgb.push(u16::from(b) * 257);
    }
    let buf = RenderedImageBuffer {
        width,
        height,
        rgba16_srgb,
    };
    let seq = TEMP_EXPORT_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir =
        std::env::temp_dir().join(format!("rawr_pdf_page_{}_{}", std::process::id(), seq));
    let settings = ExportSettings {
        format: ExportFormat::Jpeg,
        jpeg_quality: quality.clamp(1, 100),
        color_space: OutputColorSpace::Srgb,
        resize: ResizeMode::Original,
        sharpening: OutputSharpening::None,
        metadata_policy: MetadataPolicy::StripAll,
        output_dir: tmp_dir.clone(),
        filename_template: "page".to_owned(),
        embed_icc: false,
        watermark: WatermarkSettings::default(),
    };
    let res = export_rendered_image(&buf, "page", 1, &settings)
        .map_err(|e| tr_format!("Failed to encode page JPEG: {0}", e))
        .and_then(|written_path| {
            std::fs::read(&written_path)
                .map_err(|e| tr_format!("Failed to read encoded page JPEG: {0}", e))
        });
    let _ = std::fs::remove_dir_all(&tmp_dir);
    res
}

fn lanczos3_weight(x: f32) -> f32 {
    let ax = x.abs();
    if ax < 1e-6 {
        1.0
    } else if ax >= 3.0 {
        0.0
    } else {
        let px = PI * ax;
        let px3 = px / 3.0;
        (px.sin() / px) * (px3.sin() / px3)
    }
}

/// High-quality separable Lanczos3 resampler for RGBA8 images.
pub(super) fn resize_rgba8_lanczos3(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Vec::new();
    }
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }

    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;

    // Horizontal pass -> f32 RGBA buffer of size dw * sh
    let scale_x = src_w as f32 / dst_w as f32;
    let support_x = 3.0 * scale_x.max(1.0);
    let inv_scale_x = 1.0 / scale_x.max(1.0);

    let mut horiz = vec![[0.0f32; 4]; dw * sh];
    let mut x_taps: Vec<(usize, Vec<(usize, f32)>)> = Vec::with_capacity(dw);
    for dx in 0..dw {
        let center = (dx as f32 + 0.5) * scale_x - 0.5;
        let left = (center - support_x).floor() as isize;
        let right = (center + support_x).ceil() as isize;
        let mut weights = Vec::with_capacity((right - left + 1).max(1) as usize);
        let mut sum = 0.0f32;
        for sx in left..=right {
            let w = lanczos3_weight((sx as f32 - center) * inv_scale_x);
            if w != 0.0 {
                let clamped = sx.clamp(0, sw as isize - 1) as usize;
                weights.push((clamped, w));
                sum += w;
            }
        }
        if sum.abs() > 1e-6 {
            for (_, w) in &mut weights {
                *w /= sum;
            }
        }
        x_taps.push((dx, weights));
    }

    for y in 0..sh {
        let src_row = y * sw * 4;
        let dst_row = y * dw;
        for (dx, taps) in &x_taps {
            let mut acc = [0.0f32; 4];
            for &(sx, w) in taps {
                let idx = src_row + sx * 4;
                acc[0] += src[idx] as f32 * w;
                acc[1] += src[idx + 1] as f32 * w;
                acc[2] += src[idx + 2] as f32 * w;
                acc[3] += src[idx + 3] as f32 * w;
            }
            horiz[dst_row + *dx] = acc;
        }
    }

    // Vertical pass -> u8 RGBA buffer of size dw * dh * 4
    let scale_y = src_h as f32 / dst_h as f32;
    let support_y = 3.0 * scale_y.max(1.0);
    let inv_scale_y = 1.0 / scale_y.max(1.0);

    let mut out = vec![0u8; dw * dh * 4];
    for dy in 0..dh {
        let center = (dy as f32 + 0.5) * scale_y - 0.5;
        let top = (center - support_y).floor() as isize;
        let bottom = (center + support_y).ceil() as isize;
        let mut taps = Vec::with_capacity((bottom - top + 1).max(1) as usize);
        let mut sum = 0.0f32;
        for sy in top..=bottom {
            let w = lanczos3_weight((sy as f32 - center) * inv_scale_y);
            if w != 0.0 {
                let clamped = sy.clamp(0, sh as isize - 1) as usize;
                taps.push((clamped, w));
                sum += w;
            }
        }
        if sum.abs() > 1e-6 {
            for (_, w) in &mut taps {
                *w /= sum;
            }
        }

        let out_row = dy * dw * 4;
        for dx in 0..dw {
            let mut acc = [0.0f32; 4];
            for &(sy, w) in &taps {
                let p = horiz[sy * dw + dx];
                acc[0] += p[0] * w;
                acc[1] += p[1] * w;
                acc[2] += p[2] * w;
                acc[3] += p[3] * w;
            }
            let o = out_row + dx * 4;
            out[o] = acc[0].round().clamp(0.0, 255.0) as u8;
            out[o + 1] = acc[1].round().clamp(0.0, 255.0) as u8;
            out[o + 2] = acc[2].round().clamp(0.0, 255.0) as u8;
            out[o + 3] = acc[3].round().clamp(0.0, 255.0) as u8;
        }
    }

    out
}

pub(super) fn center_crop_to_aspect_rgba8(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    target_w: u32,
    target_h: u32,
) -> (u32, u32, Vec<u8>) {
    if src_w == 0 || src_h == 0 || target_w == 0 || target_h == 0 {
        return (src_w, src_h, src.to_vec());
    }
    let src_aspect = src_w as f32 / src_h as f32;
    let dst_aspect = target_w as f32 / target_h as f32;
    let (crop_w, crop_h) = if src_aspect > dst_aspect {
        (
            ((src_h as f32 * dst_aspect).round() as u32).clamp(1, src_w),
            src_h,
        )
    } else {
        (
            src_w,
            ((src_w as f32 / dst_aspect).round() as u32).clamp(1, src_h),
        )
    };
    let x0 = (src_w - crop_w) / 2;
    let y0 = (src_h - crop_h) / 2;
    let mut out = vec![0u8; (crop_w as usize) * (crop_h as usize) * 4];
    for y in 0..crop_h {
        let src_start = (((y0 + y) * src_w + x0) * 4) as usize;
        let dst_start = ((y * crop_w) * 4) as usize;
        let row_bytes = (crop_w * 4) as usize;
        out[dst_start..dst_start + row_bytes]
            .copy_from_slice(&src[src_start..src_start + row_bytes]);
    }
    (crop_w, crop_h, out)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn blit_rgba8(
    dst: &mut [u8],
    dst_w: u32,
    dst_h: u32,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    ox: u32,
    oy: u32,
) {
    for y in 0..src_h {
        let dy = oy + y;
        if dy >= dst_h {
            break;
        }
        let max_x = src_w.min(dst_w.saturating_sub(ox));
        let src_off = ((y * src_w) * 4) as usize;
        let dst_off = ((dy * dst_w + ox) * 4) as usize;
        let bytes = (max_x * 4) as usize;
        dst[dst_off..dst_off + bytes].copy_from_slice(&src[src_off..src_off + bytes]);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fill_rect_rgba(
    buf: &mut [u8],
    buf_w: u32,
    buf_h: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    rgba: [u8; 4],
) {
    let x1 = (x + w).min(buf_w);
    let y1 = (y + h).min(buf_h);
    for py in y.min(buf_h)..y1 {
        let row = (py * buf_w) as usize;
        for px in x.min(buf_w)..x1 {
            let idx = (row + px as usize) * 4;
            buf[idx..idx + 4].copy_from_slice(&rgba);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stroke_rect_rgba(
    buf: &mut [u8],
    buf_w: u32,
    buf_h: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    thickness: u32,
    rgba: [u8; 4],
) {
    let t = thickness.max(1);
    fill_rect_rgba(buf, buf_w, buf_h, x, y, w, t, rgba);
    fill_rect_rgba(buf, buf_w, buf_h, x, y + h.saturating_sub(t), w, t, rgba);
    fill_rect_rgba(buf, buf_w, buf_h, x, y, t, h, rgba);
    fill_rect_rgba(buf, buf_w, buf_h, x + w.saturating_sub(t), y, t, h, rgba);
}

pub(super) fn fit_dims_preserving_aspect(
    src_w: u32,
    src_h: u32,
    max_w: u32,
    max_h: u32,
) -> (u32, u32) {
    if src_w == 0 || src_h == 0 || max_w == 0 || max_h == 0 {
        return (1, 1);
    }
    let scale = (max_w as f32 / src_w as f32).min(max_h as f32 / src_h as f32);
    let w = ((src_w as f32 * scale).round() as u32).clamp(1, max_w);
    let h = ((src_h as f32 * scale).round() as u32).clamp(1, max_h);
    (w, h)
}

pub(super) fn fit_rect_preserving_aspect(bounds: Rect, content_size: Vec2) -> Rect {
    if content_size.x <= 0.0
        || content_size.y <= 0.0
        || bounds.width() <= 0.0
        || bounds.height() <= 0.0
    {
        return bounds;
    }
    let scale = (bounds.width() / content_size.x).min(bounds.height() / content_size.y);
    let fitted = content_size * scale;
    Rect::from_center_size(bounds.center(), fitted)
}

pub(super) fn cover_crop_uv(tex_size: Vec2, target_size: Vec2) -> Rect {
    if tex_size.x <= 0.0 || tex_size.y <= 0.0 || target_size.x <= 0.0 || target_size.y <= 0.0 {
        return UV_FULL;
    }
    let tex_aspect = tex_size.x / tex_size.y;
    let dst_aspect = target_size.x / target_size.y;
    if tex_aspect > dst_aspect {
        let u_span = dst_aspect / tex_aspect;
        let u0 = (1.0 - u_span) * 0.5;
        Rect::from_min_max(pos2(u0, 0.0), pos2(1.0 - u0, 1.0))
    } else {
        let v_span = tex_aspect / dst_aspect;
        let v0 = (1.0 - v_span) * 0.5;
        Rect::from_min_max(pos2(0.0, v0), pos2(1.0, 1.0 - v0))
    }
}

pub(super) fn truncate_label(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars || max_chars < 4 {
        s.to_owned()
    } else {
        let mut out: String = s.chars().take(max_chars - 3).collect();
        out.push_str("...");
        out
    }
}
