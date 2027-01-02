use super::blur::gaussian_blur_r8_in_place;
use super::cpu_blend::{f32_to_u8, sample_bilinear_r8, sample_bilinear_rgba8};
use super::liquify::apply_liquify_mesh;
use rawr_core::{
    CanvasCropSpec, ComposeDocument, ComposeLayer, ComposeLayerKind, ComposeLayerMask,
    LayerTransform, LiquifyMesh, RetouchStroke, RetouchStrokeKind,
};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::Arc;

pub(super) fn layer_is_unmodified_passthrough(doc: &ComposeDocument, layer: &ComposeLayer) -> bool {
    matches!(
        layer.kind,
        ComposeLayerKind::SmartRawBase
            | ComposeLayerKind::PixelLayer { .. }
            | ComposeLayerKind::ImageFile { .. }
    ) && layer.liquify.as_ref().is_none_or(LiquifyMesh::is_identity)
        && layer.filters.is_empty()
        && layer.effects.is_empty()
        && !doc
            .retouch_strokes
            .iter()
            .any(|s| layer_matches_stroke(layer, s))
}

pub(super) fn prepare_raw_base_buffer<'a>(
    doc: &ComposeDocument,
    raw_base_rgba8: &'a [u8],
    width: u32,
    height: u32,
) -> Cow<'a, [u8]> {
    let expected = (width as usize).saturating_mul(height as usize) * 4;
    if raw_base_rgba8.len() == expected {
        if doc.liquify.is_identity() {
            Cow::Borrowed(raw_base_rgba8)
        } else {
            Cow::Owned(apply_liquify_mesh(
                raw_base_rgba8,
                width,
                height,
                &doc.liquify,
            ))
        }
    } else {
        let mut padded = vec![0u8; expected];
        let copy_len = raw_base_rgba8.len().min(expected);
        padded[..copy_len].copy_from_slice(&raw_base_rgba8[..copy_len]);
        if doc.liquify.is_identity() {
            Cow::Owned(padded)
        } else {
            Cow::Owned(apply_liquify_mesh(&padded, width, height, &doc.liquify))
        }
    }
}

pub(super) fn layer_matches_stroke(layer: &ComposeLayer, stroke: &RetouchStroke) -> bool {
    match &layer.kind {
        ComposeLayerKind::SmartRawBase => {
            stroke.target_layer_id.is_none()
                || stroke.target_layer_id.as_deref() == Some(layer.id.as_str())
        }
        ComposeLayerKind::ImageFile { .. } | ComposeLayerKind::PixelLayer { .. } => {
            stroke.target_layer_id.as_deref() == Some(layer.id.as_str())
        }
        _ => false,
    }
}

pub(super) fn layer_has_sample_all_strokes(doc: &ComposeDocument, layer: &ComposeLayer) -> bool {
    doc.retouch_strokes
        .iter()
        .any(|s| s.sample_all_layers && layer_matches_stroke(layer, s))
}

pub(super) fn collect_layer_retouch_strokes(
    doc: &ComposeDocument,
    layer: &ComposeLayer,
    layer_w: u32,
    layer_h: u32,
) -> Vec<RetouchStroke> {
    let is_ident = layer.transform.is_identity();
    let avg_scale =
        ((layer.transform.scale[0].abs() + layer.transform.scale[1].abs()) * 0.5).max(1e-3);

    doc.retouch_strokes
        .par_iter()
        .filter(|s| layer_matches_stroke(layer, s))
        .map(|s| {
            if is_ident {
                return s.clone();
            }
            let mut mapped = s.clone();
            mapped.points_uv = s
                .points_uv
                .iter()
                .map(|&p| layer.transform.inverse_map_uv(p))
                .collect();
            mapped.radius_uv = s.radius_uv / avg_scale;
            if let Some(mask) = s.selection_mask.as_ref()
                && let Some((buf, mw, mh, inv)) = prepare_layer_mask(Some(mask))
            {
                let lw = layer_w.max(1) as usize;
                let lh = layer_h.max(1) as usize;
                let mut local_alpha = vec![0u8; lw * lh];
                local_alpha
                    .par_chunks_exact_mut(lw)
                    .enumerate()
                    .for_each(|(y, row)| {
                        let v = (y as f32 + 0.5) / lh as f32;
                        for (x, dst) in row.iter_mut().enumerate() {
                            let u = (x as f32 + 0.5) / lw as f32;
                            let [cu, cv] = layer.transform.forward_map_uv([u, v]);
                            if (0.0..=1.0).contains(&cu) && (0.0..=1.0).contains(&cv) {
                                let raw = sample_bilinear_r8(&buf, mw, mh, cu, cv);
                                let val = if inv { 1.0 - raw } else { raw };
                                *dst = f32_to_u8(val);
                            }
                        }
                    });
                mapped.selection_mask = Some(ComposeLayerMask {
                    develop_id: None,
                    width: lw as u32,
                    height: lh as u32,
                    inverted: false,
                    feather_px: 0.0,
                    alpha_r8: Arc::new(local_alpha),
                });
            }
            match &mut mapped.kind {
                RetouchStrokeKind::CloneStamp { source_uv, .. }
                | RetouchStrokeKind::HealBrush { source_uv, .. } => {
                    *source_uv = layer.transform.inverse_map_uv(*source_uv);
                }
                RetouchStrokeKind::PatchTransfer {
                    lasso_uv,
                    target_offset_uv,
                    ..
                } => {
                    for pt in lasso_uv.iter_mut() {
                        *pt = layer.transform.inverse_map_uv(*pt);
                    }
                    let o0 = layer.transform.inverse_map_uv([0.5, 0.5]);
                    let o1 = layer
                        .transform
                        .inverse_map_uv([0.5 + target_offset_uv[0], 0.5 + target_offset_uv[1]]);
                    *target_offset_uv = [o1[0] - o0[0], o1[1] - o0[1]];
                }
                _ => {}
            }
            mapped
        })
        .collect()
}

pub(super) fn resample_canvas_to_layer_space(
    canvas_rgba8: &[u8],
    cw: u32,
    ch: u32,
    lw: u32,
    lh: u32,
    transform: &LayerTransform,
) -> Vec<u8> {
    let w = lw as usize;
    let h = lh as usize;
    let mut out = vec![0u8; w * h * 4];
    out.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, row)| {
            let sv = (y as f32 + 0.5) / lh as f32;
            for x in 0..w {
                let su = (x as f32 + 0.5) / lw as f32;
                let [du, dv] = transform.forward_map_uv([su, sv]);
                if (0.0..=1.0).contains(&du) && (0.0..=1.0).contains(&dv) {
                    let px_val = sample_bilinear_rgba8(canvas_rgba8, cw, ch, du, dv);
                    let px = x * 4;
                    row[px] = f32_to_u8(px_val[0]);
                    row[px + 1] = f32_to_u8(px_val[1]);
                    row[px + 2] = f32_to_u8(px_val[2]);
                    row[px + 3] = f32_to_u8(px_val[3]);
                }
            }
        });
    out
}

/// Returns layer indices in bottom-to-top render tree order matching `render_siblings`.
///
/// Top-level layers appear bottom-to-top, and each [`ComposeLayerKind::Group`] expands its
/// children bottom-to-top right at the group's position immediately before the group's own index
/// (so reversing this list produces exact top-to-bottom Layers panel order with each group header
/// immediately above its children, and filtering out groups yields exact PSD/compositor leaf
/// z-order).
pub fn compose_layer_tree_order_bottom_to_top(layers: &[ComposeLayer]) -> Vec<usize> {
    let group_ids: HashSet<&str> = layers
        .iter()
        .filter(|l| matches!(l.kind, ComposeLayerKind::Group { .. }))
        .map(|l| l.id.as_str())
        .collect();
    let top_level: Vec<usize> = layers
        .iter()
        .enumerate()
        .filter(|(_, l)| {
            l.parent_group_id
                .as_deref()
                .is_none_or(|pid| !group_ids.contains(pid))
        })
        .map(|(idx, _)| idx)
        .collect();

    fn visit_siblings(
        layers: &[ComposeLayer],
        siblings: &[usize],
        visited: &mut [bool],
        out: &mut Vec<usize>,
        depth: usize,
    ) {
        if depth >= 16 {
            return;
        }
        for &idx in siblings {
            if visited[idx] {
                continue;
            }
            visited[idx] = true;
            let layer = &layers[idx];
            if matches!(layer.kind, ComposeLayerKind::Group { .. }) {
                let children: Vec<usize> = layers
                    .iter()
                    .enumerate()
                    .filter(|(_, l)| l.parent_group_id.as_deref() == Some(layer.id.as_str()))
                    .map(|(c_idx, _)| c_idx)
                    .collect();
                visit_siblings(layers, &children, visited, out, depth + 1);
            }
            out.push(idx);
        }
    }

    let mut visited = vec![false; layers.len()];
    let mut out = Vec::with_capacity(layers.len());
    visit_siblings(layers, &top_level, &mut visited, &mut out, 0);
    out
}

fn canvas_crop_rect(canvas: &CanvasCropSpec) -> (f32, f32, f32, f32) {
    if let Some([a, b, c, d]) = canvas.crop_uv {
        let x0 = a.min(c).clamp(0.0, 1.0);
        let x1 = a.max(c).clamp(0.0, 1.0);
        let y0 = b.min(d).clamp(0.0, 1.0);
        let y1 = b.max(d).clamp(0.0, 1.0);
        if x1 > x0 + 1e-4 && y1 > y0 + 1e-4 {
            return (x0, y0, x1, y1);
        }
    }
    (0.0, 0.0, 1.0, 1.0)
}

/// Maps normalized `[0..1]` UV coordinates in the cropped/straightened display canvas back to
/// normalized `[0..1]` UV coordinates in the uncropped base image (`base_w x base_h`), matching
/// `apply_canvas_crop_straighten` pixel-for-pixel.
pub fn cropped_uv_to_base_uv(
    uv: [f32; 2],
    base_w: u32,
    base_h: u32,
    canvas: &CanvasCropSpec,
) -> [f32; 2] {
    if !canvas.has_geometry_transform() {
        return uv;
    }
    let (u0, v0, u1, v1) = canvas_crop_rect(canvas);
    let u = u0 + uv[0] * (u1 - u0);
    let v = v0 + uv[1] * (v1 - v0);
    if canvas.straighten_deg.abs() > 1e-4 && base_w > 0 && base_h > 0 {
        let rad = canvas.straighten_deg.to_radians();
        let cos_r = rad.cos();
        let sin_r = rad.sin();
        let src_wf = base_w as f32;
        let src_hf = base_h as f32;
        let dx_px = (u - 0.5) * src_wf;
        let dy_px = (v - 0.5) * src_hf;
        let rx_px = dx_px * cos_r + dy_px * sin_r;
        let ry_px = -dx_px * sin_r + dy_px * cos_r;
        [rx_px / src_wf + 0.5, ry_px / src_hf + 0.5]
    } else {
        [u, v]
    }
}

/// Maps normalized `[0..1]` UV coordinates in the uncropped base image (`base_w x base_h`) into
/// normalized `[0..1]` UV coordinates in the cropped/straightened display canvas. Exact inverse of
/// [`cropped_uv_to_base_uv`].
pub fn base_uv_to_cropped_uv(
    uv: [f32; 2],
    base_w: u32,
    base_h: u32,
    canvas: &CanvasCropSpec,
) -> [f32; 2] {
    if !canvas.has_geometry_transform() {
        return uv;
    }
    let (u0, v0, u1, v1) = canvas_crop_rect(canvas);
    let (u, v) = if canvas.straighten_deg.abs() > 1e-4 && base_w > 0 && base_h > 0 {
        let rad = canvas.straighten_deg.to_radians();
        let cos_r = rad.cos();
        let sin_r = rad.sin();
        let src_wf = base_w as f32;
        let src_hf = base_h as f32;
        let rx_px = (uv[0] - 0.5) * src_wf;
        let ry_px = (uv[1] - 0.5) * src_hf;
        let dx_px = rx_px * cos_r - ry_px * sin_r;
        let dy_px = rx_px * sin_r + ry_px * cos_r;
        (dx_px / src_wf + 0.5, dy_px / src_hf + 0.5)
    } else {
        (uv[0], uv[1])
    };
    [(u - u0) / (u1 - u0), (v - v0) / (v1 - v0)]
}

/// Applies non-destructive [`CanvasCropSpec`] straighten rotation, `crop_uv`, and optional
/// `canvas_size_override` to the composited RGBA8 canvas.
pub(super) fn apply_canvas_crop_straighten(
    rgba8: Vec<u8>,
    width: u32,
    height: u32,
    canvas: &CanvasCropSpec,
) -> (Vec<u8>, u32, u32) {
    if !canvas.has_geometry_transform() || width == 0 || height == 0 {
        return (rgba8, width, height);
    }

    let (u0, v0, u1, v1) = canvas_crop_rect(canvas);

    let (out_w, out_h) = match canvas.canvas_size_override {
        Some([ow, oh]) if ow > 0 && oh > 0 => (ow, oh),
        _ => (
            ((u1 - u0) * width as f32).round().max(1.0) as u32,
            ((v1 - v0) * height as f32).round().max(1.0) as u32,
        ),
    };

    let ow = out_w as usize;
    let oh = out_h as usize;

    let mut out = vec![0u8; ow * oh * 4];
    out.par_chunks_exact_mut(ow * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            let cv = (y as f32 + 0.5) / out_h as f32;
            for x in 0..ow {
                let cu = (x as f32 + 0.5) / out_w as f32;
                let [su, sv] = cropped_uv_to_base_uv([cu, cv], width, height, canvas);
                if (0.0..=1.0).contains(&su) && (0.0..=1.0).contains(&sv) {
                    let s = sample_bilinear_rgba8(&rgba8, width, height, su, sv);
                    let px = x * 4;
                    out_row[px] = f32_to_u8(s[0]);
                    out_row[px + 1] = f32_to_u8(s[1]);
                    out_row[px + 2] = f32_to_u8(s[2]);
                    out_row[px + 3] = f32_to_u8(s[3]);
                }
            }
        });

    (out, out_w, out_h)
}

#[inline]
fn sample_bilinear_rgba16(rgba16: &[u16], w: u32, h: u32, u: f32, v: f32) -> [f32; 4] {
    let wf = w as f32;
    let hf = h as f32;
    let fx = (u * wf - 0.5).clamp(0.0, (wf - 1.0).max(0.0));
    let fy = (v * hf - 0.5).clamp(0.0, (hf - 1.0).max(0.0));
    let x0 = fx.floor() as u32;
    let y0 = fy.floor() as u32;
    let x1 = (x0 + 1).min(w.saturating_sub(1));
    let y1 = (y0 + 1).min(h.saturating_sub(1));
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let read = |x: u32, y: u32| -> [f32; 4] {
        let idx = ((y as usize) * (w as usize) + (x as usize)) * 4;
        [
            f32::from(rgba16[idx]),
            f32::from(rgba16[idx + 1]),
            f32::from(rgba16[idx + 2]),
            f32::from(rgba16[idx + 3]),
        ]
    };
    let c00 = read(x0, y0);
    let c10 = read(x1, y0);
    let c01 = read(x0, y1);
    let c11 = read(x1, y1);
    let mut out = [0.0f32; 4];
    for c in 0..4 {
        let top = c00[c] + (c10[c] - c00[c]) * tx;
        let bot = c01[c] + (c11[c] - c01[c]) * tx;
        out[c] = top + (bot - top) * ty;
    }
    out
}

/// Applies non-destructive [`CanvasCropSpec`] straighten rotation, `crop_uv`, and optional
/// `canvas_size_override` directly in 16-bit RGBA precision.
pub(super) fn apply_canvas_crop_straighten_rgba16(
    rgba16: Vec<u16>,
    width: u32,
    height: u32,
    canvas: &CanvasCropSpec,
) -> (Vec<u16>, u32, u32) {
    if !canvas.has_geometry_transform() || width == 0 || height == 0 {
        return (rgba16, width, height);
    }

    let (u0, v0, u1, v1) = canvas_crop_rect(canvas);
    let (out_w, out_h) = match canvas.canvas_size_override {
        Some([ow, oh]) if ow > 0 && oh > 0 => (ow, oh),
        _ => (
            ((u1 - u0) * width as f32).round().max(1.0) as u32,
            ((v1 - v0) * height as f32).round().max(1.0) as u32,
        ),
    };

    let ow = out_w as usize;
    let oh = out_h as usize;

    let mut out = vec![0u16; ow * oh * 4];
    out.par_chunks_exact_mut(ow * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            let cv = (y as f32 + 0.5) / out_h as f32;
            for x in 0..ow {
                let cu = (x as f32 + 0.5) / out_w as f32;
                let [su, sv] = cropped_uv_to_base_uv([cu, cv], width, height, canvas);
                if (0.0..=1.0).contains(&su) && (0.0..=1.0).contains(&sv) {
                    let s = sample_bilinear_rgba16(&rgba16, width, height, su, sv);
                    let px = x * 4;
                    out_row[px] = s[0].round().clamp(0.0, 65535.0) as u16;
                    out_row[px + 1] = s[1].round().clamp(0.0, 65535.0) as u16;
                    out_row[px + 2] = s[2].round().clamp(0.0, 65535.0) as u16;
                    out_row[px + 3] = s[3].round().clamp(0.0, 65535.0) as u16;
                }
            }
        });

    (out, out_w, out_h)
}

/// Applies non-destructive [`CanvasCropSpec`] straighten rotation, `crop_uv`, and optional
/// `canvas_size_override` to an R8 layer/selection mask using the exact same pixel geometry as
/// `apply_canvas_crop_straighten`. Returns `(out_width, out_height, mask_r8)`.
pub fn apply_canvas_crop_straighten_r8(
    mask_r8: &[u8],
    width: u32,
    height: u32,
    canvas: &CanvasCropSpec,
) -> (u32, u32, Vec<u8>) {
    let expected = (width as usize).saturating_mul(height as usize);
    if !canvas.has_geometry_transform() || width == 0 || height == 0 || mask_r8.len() != expected {
        return (width, height, mask_r8.to_vec());
    }

    let (u0, v0, u1, v1) = canvas_crop_rect(canvas);
    let (out_w, out_h) = match canvas.canvas_size_override {
        Some([ow, oh]) if ow > 0 && oh > 0 => (ow, oh),
        _ => (
            ((u1 - u0) * width as f32).round().max(1.0) as u32,
            ((v1 - v0) * height as f32).round().max(1.0) as u32,
        ),
    };

    let ow = out_w as usize;
    let oh = out_h as usize;

    let mut out = vec![0u8; ow * oh];
    out.par_chunks_exact_mut(ow)
        .enumerate()
        .for_each(|(y, out_row)| {
            let cv = (y as f32 + 0.5) / out_h as f32;
            for (x, dst) in out_row.iter_mut().enumerate() {
                let cu = (x as f32 + 0.5) / out_w as f32;
                let [su, sv] = cropped_uv_to_base_uv([cu, cv], width, height, canvas);
                if (0.0..=1.0).contains(&su) && (0.0..=1.0).contains(&sv) {
                    *dst = f32_to_u8(sample_bilinear_r8(mask_r8, width, height, su, sv));
                }
            }
        });

    (out_w, out_h, out)
}

pub(super) fn prepare_layer_mask(
    mask: Option<&ComposeLayerMask>,
) -> Option<(Arc<Vec<u8>>, u32, u32, bool)> {
    let m = mask?;
    let expected = (m.width as usize).saturating_mul(m.height as usize);
    if m.width == 0 || m.height == 0 || m.alpha_r8.len() != expected {
        return None;
    }
    if !m.feather_px.is_finite() || m.feather_px <= 0.25 {
        return Some((Arc::clone(&m.alpha_r8), m.width, m.height, m.inverted));
    }
    let mut buf = (*m.alpha_r8).clone();
    gaussian_blur_r8_in_place(&mut buf, m.width, m.height, m.feather_px);
    Some((Arc::new(buf), m.width, m.height, m.inverted))
}

pub(super) fn apply_foreground_sky_harmonize(
    acc_rgba8: &mut [u8],
    sky_mask_r8: &[u8],
    mask_inverted: bool,
    tint_rgb: [f32; 3],
    strength: f32,
) {
    let k = strength.clamp(0.0, 1.0) * 0.24;
    if k <= 1e-5 {
        return;
    }
    acc_rgba8
        .par_chunks_exact_mut(4)
        .zip(sky_mask_r8.par_iter())
        .for_each(|(px, &m)| {
            let sky_m = f32::from(m) / 255.0;
            let sky_eff = if mask_inverted { 1.0 - sky_m } else { sky_m };
            let fg_weight = (1.0 - sky_eff).clamp(0.0, 1.0) * k;
            if fg_weight <= 1e-5 {
                return;
            }
            for c in 0..3 {
                let orig = f32::from(px[c]) / 255.0;
                // Gentle multiplicative + ambient tint blend preserving highlights & shadows.
                let tinted = (orig * (0.65 + 0.70 * tint_rgb[c])).clamp(0.0, 1.0);
                px[c] = f32_to_u8(orig * (1.0 - fg_weight) + tinted * fg_weight);
            }
        });
}

pub(super) fn transform_layer_to_canvas(
    src_rgba8: &[u8],
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    transform: &LayerTransform,
) -> Vec<u8> {
    let w = dw as usize;
    let h = dh as usize;
    let mut out = vec![0u8; w * h * 4];
    out.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            let dv = (y as f32 + 0.5) / dh as f32;
            for x in 0..w {
                let du = (x as f32 + 0.5) / dw as f32;
                let [su, sv] = transform.inverse_map_uv([du, dv]);
                if (0.0..=1.0).contains(&su) && (0.0..=1.0).contains(&sv) {
                    let s = sample_bilinear_rgba8(src_rgba8, sw, sh, su, sv);
                    let px = x * 4;
                    out_row[px] = f32_to_u8(s[0]);
                    out_row[px + 1] = f32_to_u8(s[1]);
                    out_row[px + 2] = f32_to_u8(s[2]);
                    out_row[px + 3] = f32_to_u8(s[3]);
                }
            }
        });
    out
}

pub(super) fn flatten_rgba8_to_rgb8(rgba8: &[u8]) -> Vec<u8> {
    let count = rgba8.len() / 4;
    let mut rgb = vec![0u8; count * 3];
    const CHUNK_PX: usize = 4096;
    rgb.par_chunks_mut(CHUNK_PX * 3)
        .zip(rgba8[..count * 4].par_chunks(CHUNK_PX * 4))
        .for_each(|(dst_chunk, src_chunk)| {
            for (dst, src) in dst_chunk
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(src_chunk.as_chunks::<4>().0)
            {
                let a = src[3];
                if a == 255 {
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                } else {
                    let af = f32::from(a) / 255.0;
                    dst[0] = f32_to_u8(f32::from(src[0]) / 255.0 * af);
                    dst[1] = f32_to_u8(f32::from(src[1]) / 255.0 * af);
                    dst[2] = f32_to_u8(f32::from(src[2]) / 255.0 * af);
                }
            }
        });
    rgb
}
