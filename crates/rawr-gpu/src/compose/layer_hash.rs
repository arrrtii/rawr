use super::canvas::layer_matches_stroke;
use rawr_core::{
    ComposeDocument, ComposeLayer, ComposeLayerKind, LayerEffects, LayerTransform, LiquifyMesh,
    RetouchStroke, RetouchStrokeKind, SkyReplacementSpec, SmartFilter, VectorShapeKind,
};
use std::collections::hash_map::DefaultHasher;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::Arc;
use std::time::UNIX_EPOCH;

#[inline]
fn hash_f32<H: Hasher>(h: &mut H, v: f32) {
    let bits = if v == 0.0 { 0u32 } else { v.to_bits() };
    bits.hash(h);
}

#[inline]
fn hash_f32_slice<H: Hasher>(h: &mut H, slice: &[f32]) {
    slice.len().hash(h);
    for &v in slice {
        hash_f32(h, v);
    }
}

fn hash_bytes_fingerprint<H: Hasher>(h: &mut H, bytes: &[u8]) {
    (bytes.as_ptr() as usize).hash(h);
    bytes.len().hash(h);
    if bytes.len() <= 65_536 {
        bytes.hash(h);
    } else {
        bytes[..64].hash(h);
        bytes[bytes.len() - 64..].hash(h);
        let step = (bytes.len() - 16) / 256;
        for i in 0..256usize {
            let off = i * step;
            bytes[off..off + 16].hash(h);
        }
    }
}

fn hash_path_metadata<H: Hasher>(h: &mut H, path: &Path) {
    path.hash(h);
    if let Ok(meta) = fs::metadata(path) {
        meta.len().hash(h);
        let mtime_nanos = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0u128, |d| d.as_nanos());
        mtime_nanos.hash(h);
    } else {
        0u64.hash(h);
    }
}

fn hash_layer_transform<H: Hasher>(h: &mut H, t: &LayerTransform) {
    hash_f32_slice(h, &t.offset_uv);
    hash_f32_slice(h, &t.scale);
    hash_f32(h, t.rotation_deg);
    t.flip_h.hash(h);
    t.flip_v.hash(h);
    hash_f32_slice(h, &t.skew);
}

fn hash_smart_filter<H: Hasher>(h: &mut H, f: &SmartFilter) {
    match *f {
        SmartFilter::GaussianBlur { radius_px } => {
            0u8.hash(h);
            hash_f32(h, radius_px);
        }
        SmartFilter::MotionBlur {
            radius_px,
            angle_deg,
        } => {
            1u8.hash(h);
            hash_f32(h, radius_px);
            hash_f32(h, angle_deg);
        }
        SmartFilter::RadialBlur {
            strength,
            center_uv,
        } => {
            2u8.hash(h);
            hash_f32(h, strength);
            hash_f32_slice(h, &center_uv);
        }
        SmartFilter::HighPass { radius_px } => {
            3u8.hash(h);
            hash_f32(h, radius_px);
        }
        SmartFilter::UnsharpMask {
            amount,
            radius_px,
            threshold,
        } => {
            4u8.hash(h);
            hash_f32(h, amount);
            hash_f32(h, radius_px);
            hash_f32(h, threshold);
        }
        SmartFilter::SurfaceBlur {
            radius_px,
            threshold,
        } => {
            5u8.hash(h);
            hash_f32(h, radius_px);
            hash_f32(h, threshold);
        }
    }
}

fn hash_layer_effects<H: Hasher>(h: &mut H, e: &LayerEffects) {
    e.drop_shadow.enabled.hash(h);
    if e.drop_shadow.enabled {
        hash_f32_slice(h, &e.drop_shadow.color_rgba);
        hash_f32_slice(h, &e.drop_shadow.offset_px);
        hash_f32(h, e.drop_shadow.blur_px);
        hash_f32(h, e.drop_shadow.spread_px);
        hash_f32(h, e.drop_shadow.opacity);
    }
    e.outer_glow.enabled.hash(h);
    if e.outer_glow.enabled {
        hash_f32_slice(h, &e.outer_glow.color_rgba);
        hash_f32(h, e.outer_glow.blur_px);
        hash_f32(h, e.outer_glow.spread_px);
        hash_f32(h, e.outer_glow.opacity);
    }
    e.inner_glow.enabled.hash(h);
    if e.inner_glow.enabled {
        hash_f32_slice(h, &e.inner_glow.color_rgba);
        hash_f32(h, e.inner_glow.blur_px);
        hash_f32(h, e.inner_glow.opacity);
    }
    e.stroke.enabled.hash(h);
    if e.stroke.enabled {
        hash_f32_slice(h, &e.stroke.color_rgba);
        hash_f32(h, e.stroke.width_px);
        hash_f32(h, e.stroke.opacity);
    }
    e.color_overlay.enabled.hash(h);
    if e.color_overlay.enabled {
        hash_f32_slice(h, &e.color_overlay.color_rgba);
        hash_f32(h, e.color_overlay.opacity);
    }
}

fn hash_liquify_mesh<H: Hasher>(h: &mut H, mesh: &LiquifyMesh) {
    if mesh.is_identity() {
        0u8.hash(h);
        return;
    }
    1u8.hash(h);
    mesh.grid_w.hash(h);
    mesh.grid_h.hash(h);
    hash_f32_slice(h, &mesh.dx);
    hash_f32_slice(h, &mesh.dy);
}

fn hash_retouch_stroke<H: Hasher>(
    h: &mut H,
    stroke: &RetouchStroke,
    pinned_arcs: &mut Vec<Arc<Vec<u8>>>,
) {
    stroke.id.hash(h);
    hash_f32(h, stroke.radius_uv);
    hash_f32(h, stroke.hardness);
    stroke.target_layer_id.hash(h);
    stroke.sample_all_layers.hash(h);
    stroke.points_uv.len().hash(h);
    for p in &stroke.points_uv {
        hash_f32_slice(h, p);
    }
    if let Some(m) = stroke.selection_mask.as_ref() {
        1u8.hash(h);
        m.width.hash(h);
        m.height.hash(h);
        m.inverted.hash(h);
        hash_f32(h, m.feather_px);
        (Arc::as_ptr(&m.alpha_r8) as usize).hash(h);
        m.alpha_r8.len().hash(h);
        pinned_arcs.push(Arc::clone(&m.alpha_r8));
    } else {
        0u8.hash(h);
    }
    match &stroke.kind {
        RetouchStrokeKind::Dodge { range, exposure } => {
            0u8.hash(h);
            range.hash(h);
            hash_f32(h, *exposure);
        }
        RetouchStrokeKind::Burn { range, exposure } => {
            1u8.hash(h);
            range.hash(h);
            hash_f32(h, *exposure);
        }
        RetouchStrokeKind::Sponge { saturate, flow } => {
            2u8.hash(h);
            saturate.hash(h);
            hash_f32(h, *flow);
        }
        RetouchStrokeKind::CloneStamp { source_uv, opacity } => {
            3u8.hash(h);
            hash_f32_slice(h, source_uv);
            hash_f32(h, *opacity);
        }
        RetouchStrokeKind::HealBrush { source_uv, opacity } => {
            4u8.hash(h);
            hash_f32_slice(h, source_uv);
            hash_f32(h, *opacity);
        }
        RetouchStrokeKind::Paint {
            color_rgba,
            opacity,
        } => {
            5u8.hash(h);
            hash_f32_slice(h, color_rgba);
            hash_f32(h, *opacity);
        }
        RetouchStrokeKind::Erase { opacity } => {
            6u8.hash(h);
            hash_f32(h, *opacity);
        }
        RetouchStrokeKind::PatchTransfer {
            lasso_uv,
            target_offset_uv,
            move_mode,
        } => {
            7u8.hash(h);
            lasso_uv.len().hash(h);
            for p in lasso_uv {
                hash_f32_slice(h, p);
            }
            hash_f32_slice(h, target_offset_uv);
            move_mode.hash(h);
        }
        RetouchStrokeKind::BlurBrush { strength } => {
            8u8.hash(h);
            hash_f32(h, *strength);
        }
        RetouchStrokeKind::SharpenBrush { strength } => {
            9u8.hash(h);
            hash_f32(h, *strength);
        }
        RetouchStrokeKind::SmudgeBrush { strength } => {
            10u8.hash(h);
            hash_f32(h, *strength);
        }
    }
}

pub(super) fn hash_sky_layer_content(layer: &ComposeLayer, spec: &SkyReplacementSpec) -> u64 {
    let mut h = DefaultHasher::new();
    7u8.hash(&mut h);
    spec.builtin_sky.hash(&mut h);
    hash_f32(&mut h, spec.horizon_shift_uv);
    hash_f32(&mut h, spec.edge_fade);
    hash_f32(&mut h, spec.foreground_match);
    hash_f32(&mut h, spec.temperature_shift);
    hash_f32(&mut h, spec.brightness);
    spec.flip_horizontal.hash(&mut h);
    if let Some(p) = spec.custom_sky_path.as_deref() {
        1u8.hash(&mut h);
        hash_path_metadata(&mut h, p);
    } else {
        0u8.hash(&mut h);
    }
    layer.filters.len().hash(&mut h);
    for f in &layer.filters {
        hash_smart_filter(&mut h, f);
    }
    if !layer.effects.is_empty() {
        1u8.hash(&mut h);
        hash_layer_effects(&mut h, &layer.effects);
        hash_f32(&mut h, layer.fill_opacity);
        hash_layer_transform(&mut h, &layer.transform);
    } else {
        0u8.hash(&mut h);
    }
    h.finish()
}

pub(super) fn hash_raster_layer_content(
    doc: &ComposeDocument,
    layer: &ComposeLayer,
    raw_base_rgba8: &[u8],
    base_revision: u64,
) -> (u64, Vec<Arc<Vec<u8>>>) {
    let mut h = DefaultHasher::new();
    let mut pinned = Vec::new();
    match &layer.kind {
        ComposeLayerKind::SmartRawBase => {
            0u8.hash(&mut h);
            base_revision.hash(&mut h);
            hash_bytes_fingerprint(&mut h, raw_base_rgba8);
            hash_liquify_mesh(&mut h, &doc.liquify);
        }
        ComposeLayerKind::ImageFile { path } => {
            1u8.hash(&mut h);
            hash_path_metadata(&mut h, path);
        }
        ComposeLayerKind::PixelLayer {
            width,
            height,
            rgba8,
        } => {
            2u8.hash(&mut h);
            width.hash(&mut h);
            height.hash(&mut h);
            (Arc::as_ptr(rgba8) as usize).hash(&mut h);
            rgba8.len().hash(&mut h);
            pinned.push(Arc::clone(rgba8));
        }
        ComposeLayerKind::SolidFill { color_rgba } => {
            3u8.hash(&mut h);
            hash_f32_slice(&mut h, color_rgba);
        }
        ComposeLayerKind::GradientFill {
            start_rgba,
            end_rgba,
            start_uv,
            end_uv,
            radial,
        } => {
            4u8.hash(&mut h);
            hash_f32_slice(&mut h, start_rgba);
            hash_f32_slice(&mut h, end_rgba);
            hash_f32_slice(&mut h, start_uv);
            hash_f32_slice(&mut h, end_uv);
            radial.hash(&mut h);
        }
        ComposeLayerKind::Text(spec) => {
            5u8.hash(&mut h);
            spec.text.hash(&mut h);
            hash_f32(&mut h, spec.font_size_px);
            hash_f32_slice(&mut h, &spec.color_rgba);
            spec.align.hash(&mut h);
            hash_f32(&mut h, spec.letter_spacing);
            hash_f32(&mut h, spec.stroke_width_px);
            hash_f32_slice(&mut h, &spec.stroke_color_rgba);
            hash_f32_slice(&mut h, &spec.shadow_offset_px);
            hash_f32_slice(&mut h, &spec.shadow_color_rgba);
            spec.font_family.hash(&mut h);
            spec.bold.hash(&mut h);
            spec.italic.hash(&mut h);
        }
        ComposeLayerKind::Shape {
            kind,
            fill_rgba,
            stroke_rgba,
            stroke_width_px,
        } => {
            6u8.hash(&mut h);
            match kind {
                VectorShapeKind::Rectangle { corner_radius_uv } => {
                    0u8.hash(&mut h);
                    hash_f32(&mut h, *corner_radius_uv);
                }
                VectorShapeKind::Ellipse => {
                    1u8.hash(&mut h);
                }
                VectorShapeKind::Line {
                    thickness_px,
                    start_uv,
                    end_uv,
                } => {
                    2u8.hash(&mut h);
                    hash_f32(&mut h, *thickness_px);
                    hash_f32_slice(&mut h, start_uv);
                    hash_f32_slice(&mut h, end_uv);
                }
                VectorShapeKind::CustomPath(vp) => {
                    3u8.hash(&mut h);
                    vp.closed.hash(&mut h);
                    vp.anchors.len().hash(&mut h);
                    for a in &vp.anchors {
                        hash_f32_slice(&mut h, &a.pos_uv);
                        hash_f32_slice(&mut h, &a.in_handle_uv);
                        hash_f32_slice(&mut h, &a.out_handle_uv);
                    }
                }
            }
            hash_f32_slice(&mut h, fill_rgba);
            hash_f32_slice(&mut h, stroke_rgba);
            hash_f32(&mut h, *stroke_width_px);
        }
        ComposeLayerKind::Adjustment(_)
        | ComposeLayerKind::SkyReplacement(_)
        | ComposeLayerKind::Group { .. } => {
            255u8.hash(&mut h);
        }
    }

    if let Some(mesh) = layer.liquify.as_ref() {
        hash_liquify_mesh(&mut h, mesh);
    } else {
        0u8.hash(&mut h);
    }

    let mut matched_strokes = 0usize;
    for s in &doc.retouch_strokes {
        if layer_matches_stroke(layer, s) {
            matched_strokes += 1;
            hash_retouch_stroke(&mut h, s, &mut pinned);
        }
    }
    matched_strokes.hash(&mut h);
    if matched_strokes > 0 && !layer.transform.is_identity() {
        hash_layer_transform(&mut h, &layer.transform);
    }

    layer.filters.len().hash(&mut h);
    for f in &layer.filters {
        hash_smart_filter(&mut h, f);
    }

    if !layer.effects.is_empty() {
        1u8.hash(&mut h);
        hash_layer_effects(&mut h, &layer.effects);
        hash_f32(&mut h, layer.fill_opacity);
        hash_layer_transform(&mut h, &layer.transform);
    } else {
        0u8.hash(&mut h);
    }

    (h.finish(), pinned)
}
