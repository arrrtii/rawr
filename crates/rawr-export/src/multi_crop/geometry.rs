//! Aspect-locked framing solver and 16-bit full-resolution buffer cropping for Multi-Crop.

use super::{
    CropRectPx, MultiCropAnchorMode, MultiCropPlan, MultiCropVariant, SmartFocalAnalysis, clamp_uv,
};
use crate::{ExportError, RenderedImageBuffer};
use rayon::prelude::*;

/// Computes the effective linked focal anchor `[u, v]` for a photo before per-variant overrides.
pub fn resolve_linked_focal_uv(
    plan: &MultiCropPlan,
    photo_key: Option<&str>,
    smart: Option<&SmartFocalAnalysis>,
) -> [f32; 2] {
    match plan.anchor_mode {
        MultiCropAnchorMode::Center => plan.photo_focal_override(photo_key).unwrap_or([0.5, 0.5]),
        MultiCropAnchorMode::LinkedFocal => clamp_uv(plan.linked_focal_uv),
        MultiCropAnchorMode::SmartSubject => {
            if let Some(manual) = plan.photo_focal_override(photo_key) {
                manual
            } else if let Some(analysis) = smart
                && analysis.confidence > 0.05
            {
                clamp_uv(analysis.focal_uv)
            } else {
                [0.5, 0.5]
            }
        }
    }
}

/// Computes the aspect-locked normalized crop rectangle `[u0, v0, u1, v1]` inside `[0, 1]`
/// for `variant` on an image of dimensions `(src_w, src_h)`.
pub fn resolve_variant_crop_uv(
    src_w: u32,
    src_h: u32,
    plan: &MultiCropPlan,
    photo_key: Option<&str>,
    variant: &MultiCropVariant,
    smart: Option<&SmartFocalAnalysis>,
) -> [f32; 4] {
    if src_w == 0 || src_h == 0 {
        return [0.0, 0.0, 1.0, 1.0];
    }

    let src_aspect = f64::from(src_w) / f64::from(src_h);
    let target_aspect = f64::from(variant.aspect_ratio());
    let (max_w_uv, max_h_uv) = if target_aspect >= src_aspect {
        (1.0, (src_aspect / target_aspect).clamp(1e-4, 1.0))
    } else {
        ((target_aspect / src_aspect).clamp(1e-4, 1.0), 1.0)
    };

    let min_w = (1.0 / f64::from(src_w)).min(max_w_uv);
    let min_h = (1.0 / f64::from(src_h)).min(max_h_uv);

    if let Some(ov) = plan.effective_variant_override(photo_key, variant) {
        let zoom = f64::from(ov.zoom);
        let box_w = (max_w_uv / zoom).clamp(min_w, 1.0);
        let box_h = (max_h_uv / zoom).clamp(min_h, 1.0);
        return clamp_crop_box(
            f64::from(ov.center_uv[0]),
            f64::from(ov.center_uv[1]),
            box_w,
            box_h,
        );
    }

    let box_w = max_w_uv.clamp(min_w, 1.0);
    let box_h = max_h_uv.clamp(min_h, 1.0);
    let anchor = resolve_linked_focal_uv(plan, photo_key, smart);
    let mut cx = f64::from(anchor[0]);
    let mut cy = f64::from(anchor[1]);

    // When SmartSubject drives framing without a manual focal override, protect portrait headroom
    // and keep detected subject/face bounds inside the crop frame whenever they fit.
    let using_auto_smart = plan.anchor_mode == MultiCropAnchorMode::SmartSubject
        && plan.photo_focal_override(photo_key).is_none();
    if using_auto_smart
        && let Some(analysis) = smart
        && analysis.confidence > 0.05
    {
        if analysis.has_face && box_h < 0.995 {
            // Natural portrait composition places faces near the upper third (~38% from top)
            // rather than dead center, leaving comfortable headroom and shoulder context.
            cy += 0.12 * box_h;
        }
        if let Some([su0, sv0, su1, sv1]) = analysis.subject_box_uv {
            let (lo_x, hi_x) = (
                f64::from(su0.min(su1)).clamp(0.0, 1.0),
                f64::from(su0.max(su1)).clamp(0.0, 1.0),
            );
            let (lo_y, hi_y) = (
                f64::from(sv0.min(sv1)).clamp(0.0, 1.0),
                f64::from(sv0.max(sv1)).clamp(0.0, 1.0),
            );
            let pad_x = (0.04 * box_w).min(0.25 * (box_w - (hi_x - lo_x)).max(0.0));
            let pad_y = if analysis.has_face {
                (0.08 * box_h).min(0.35 * (box_h - (hi_y - lo_y)).max(0.0))
            } else {
                (0.04 * box_h).min(0.25 * (box_h - (hi_y - lo_y)).max(0.0))
            };
            cx = fit_interval_center(cx, box_w, lo_x, hi_x, pad_x, false);
            cy = fit_interval_center(cy, box_h, lo_y, hi_y, pad_y, analysis.has_face);
        }
    }

    clamp_crop_box(cx, cy, box_w, box_h)
}

/// Converts a normalized crop box `[u0, v0, u1, v1]` into an exact, bounds-checked pixel rect.
pub fn crop_uv_to_px(src_w: u32, src_h: u32, crop_uv: [f32; 4]) -> CropRectPx {
    if src_w == 0 || src_h == 0 {
        return CropRectPx {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        };
    }
    let u0 = f64::from(crop_uv[0].clamp(0.0, 1.0));
    let v0 = f64::from(crop_uv[1].clamp(0.0, 1.0));
    let u1 = f64::from(crop_uv[2].clamp(u0 as f32, 1.0));
    let v1 = f64::from(crop_uv[3].clamp(v0 as f32, 1.0));

    let width = ((u1 - u0) * f64::from(src_w))
        .round()
        .clamp(1.0, f64::from(src_w)) as u32;
    let height = ((v1 - v0) * f64::from(src_h))
        .round()
        .clamp(1.0, f64::from(src_h)) as u32;
    let x = (u0 * f64::from(src_w))
        .round()
        .clamp(0.0, f64::from(src_w.saturating_sub(width))) as u32;
    let y = (v0 * f64::from(src_h))
        .round()
        .clamp(0.0, f64::from(src_h.saturating_sub(height))) as u32;

    CropRectPx {
        x,
        y,
        width,
        height,
    }
}

/// Resolves the exact full-resolution pixel rectangle for `variant` on `(src_w, src_h)`.
pub fn resolve_variant_crop_px(
    src_w: u32,
    src_h: u32,
    plan: &MultiCropPlan,
    photo_key: Option<&str>,
    variant: &MultiCropVariant,
    smart: Option<&SmartFocalAnalysis>,
) -> CropRectPx {
    let uv = resolve_variant_crop_uv(src_w, src_h, plan, photo_key, variant, smart);
    crop_uv_to_px(src_w, src_h, uv)
}

/// Crops a full-resolution 16-bit sRGB RGBA buffer to `rect` without resampling or bit-depth loss.
pub fn crop_rendered_image_buffer(
    src: &RenderedImageBuffer,
    rect: CropRectPx,
) -> Result<RenderedImageBuffer, ExportError> {
    src.validate()?;
    if rect.width == 0
        || rect.height == 0
        || rect.x.checked_add(rect.width).is_none_or(|e| e > src.width)
        || rect
            .y
            .checked_add(rect.height)
            .is_none_or(|e| e > src.height)
    {
        return Err(ExportError::InvalidBuffer {
            width: rect.width,
            height: rect.height,
            expected: (src.width as usize)
                .saturating_mul(src.height as usize)
                .saturating_mul(4),
            actual: src.rgba16_srgb.len(),
        });
    }

    if rect.x == 0 && rect.y == 0 && rect.width == src.width && rect.height == src.height {
        return Ok(src.clone());
    }

    let out_row_samples =
        (rect.width as usize)
            .checked_mul(4)
            .ok_or(ExportError::InvalidBuffer {
                width: rect.width,
                height: rect.height,
                expected: usize::MAX,
                actual: 0,
            })?;
    let total_samples =
        out_row_samples
            .checked_mul(rect.height as usize)
            .ok_or(ExportError::InvalidBuffer {
                width: rect.width,
                height: rect.height,
                expected: usize::MAX,
                actual: 0,
            })?;
    let src_row_samples = (src.width as usize) * 4;
    let src_x_offset = (rect.x as usize) * 4;
    let start_y = rect.y as usize;

    let mut out = vec![0u16; total_samples];
    out.par_chunks_exact_mut(out_row_samples)
        .enumerate()
        .for_each(|(dy, dst_row)| {
            let src_start = (start_y + dy) * src_row_samples + src_x_offset;
            dst_row.copy_from_slice(&src.rgba16_srgb[src_start..src_start + out_row_samples]);
        });

    Ok(RenderedImageBuffer {
        width: rect.width,
        height: rect.height,
        rgba16_srgb: out,
    })
}

fn clamp_crop_box(cx: f64, cy: f64, box_w: f64, box_h: f64) -> [f32; 4] {
    let u0 = (cx - 0.5 * box_w).clamp(0.0, (1.0 - box_w).max(0.0));
    let v0 = (cy - 0.5 * box_h).clamp(0.0, (1.0 - box_h).max(0.0));
    let u1 = (u0 + box_w).min(1.0);
    let v1 = (v0 + box_h).min(1.0);
    [u0 as f32, v0 as f32, u1 as f32, v1 as f32]
}

fn fit_interval_center(
    center: f64,
    span: f64,
    sub_min: f64,
    sub_max: f64,
    pad: f64,
    prefer_start: bool,
) -> f64 {
    let sub_len = (sub_max - sub_min).max(0.0);
    if sub_len + 2.0 * pad <= span {
        let min_c = sub_max + pad - 0.5 * span;
        let max_c = sub_min - pad + 0.5 * span;
        if min_c <= max_c {
            return center.clamp(min_c, max_c);
        }
        return 0.5 * (sub_min + sub_max);
    }
    if prefer_start {
        let target_start = (sub_min - pad).max(0.0);
        return target_start + 0.5 * span;
    }
    center
}
