//! Full-fidelity native 16-bit (`u16` / `f32`) Compose document renderer for exports.
//!
//! Renders the complete Compose layer model — including `SmartRawBase` opacity/mask/transform/
//! Blend-If/liquify/filters/effects, Pass-Through and isolated layer groups, clipping groups,
//! all 14 adjustment layers, SmartFilters, LayerEffects, SkyReplacement + foreground
//! harmonization, and 16-bit `ImageFile` layers — without ever quantizing the 16-bit base
//! through an 8-bit round-trip.

use super::BlendLayerOptions;
use super::adjustments::apply_compose_adjustment_rgba16_with_luts;
use super::assets::{ResolvedComposeAssets, resolve_compose_assets};
use super::canvas::{
    apply_canvas_crop_straighten_rgba16, collect_layer_retouch_strokes,
    layer_has_sample_all_strokes, layer_matches_stroke,
};
use super::cpu_blend::{
    blend_pass_through_rgba16_in_place, blend_rgba16_over_rgba16_in_place, f32_to_u16,
    sample_bilinear_rgba16,
};
use super::layer_effects::apply_layer_effects_rgba16;
use super::liquify::apply_liquify_mesh_rgba16;
use super::renderer::ComposeRenderer;
use super::retouch16::{apply_retouch_strokes_rgba16, resample_canvas_to_layer_space_rgba16};
use super::shapes::render_shape_layer;
use super::sky::render_sky_replacement_layer_rgba16;
use super::smart_filters::apply_smart_filter_rgba16;
use super::text::render_text_layer;
use crate::GpuError;
use rawr_core::{
    BlendIfSettings, BlendMode, ComposeDocument, ComposeLayer, ComposeLayerKind, LayerTransform,
};
use rayon::prelude::*;
use std::collections::HashSet;

#[derive(Clone, Copy)]
struct Override16 {
    blend_mode: BlendMode,
    opacity: f32,
    clip_to_below: bool,
    blend_if_identity: bool,
}

pub(super) struct Render16Env<'a> {
    pub(super) doc: &'a ComposeDocument,
    pub(super) base_prepared16: &'a [u16],
    pub(super) assets: &'a ResolvedComposeAssets,
    pub(super) width: u32,
    pub(super) height: u32,
}

pub(super) fn rgba8_to_rgba16_exact(src: &[u8]) -> Vec<u16> {
    src.par_iter().map(|&v| u16::from(v) * 257).collect()
}

fn transform_layer_to_canvas_rgba16(
    src_rgba16: &[u16],
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    transform: &LayerTransform,
) -> Vec<u16> {
    let w = dw as usize;
    let h = dh as usize;
    let mut out = vec![0u16; w * h * 4];
    out.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            let dv = (y as f32 + 0.5) / dh as f32;
            for x in 0..w {
                let du = (x as f32 + 0.5) / dw as f32;
                let [su, sv] = transform.inverse_map_uv([du, dv]);
                if (0.0..=1.0).contains(&su) && (0.0..=1.0).contains(&sv) {
                    let s = sample_bilinear_rgba16(src_rgba16, sw, sh, su, sv);
                    let px = x * 4;
                    out_row[px] = f32_to_u16(s[0]);
                    out_row[px + 1] = f32_to_u16(s[1]);
                    out_row[px + 2] = f32_to_u16(s[2]);
                    out_row[px + 3] = f32_to_u16(s[3]);
                }
            }
        });
    out
}

fn apply_foreground_sky_harmonize_rgba16(
    acc_rgba16: &mut [u16],
    sky_mask_r8: &[u8],
    mask_inverted: bool,
    tint_rgb: [f32; 3],
    strength: f32,
) {
    let k = strength.clamp(0.0, 1.0) * 0.45;
    if k <= 1e-5 {
        return;
    }
    acc_rgba16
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
                let orig = f32::from(px[c]) / 65_535.0;
                let tinted = (orig * (0.65 + 0.70 * tint_rgb[c])).clamp(0.0, 1.0);
                px[c] = f32_to_u16(orig * (1.0 - fg_weight) + tinted * fg_weight);
            }
        });
}

fn apply_retouch_strokes_native_rgba16(
    doc: &ComposeDocument,
    layer: &ComposeLayer,
    buf16: &mut [u16],
    buf_dims: (u32, u32),
    canvas_acc16: &[u16],
    canvas_dims: (u32, u32),
) {
    let (lw, lh) = buf_dims;
    let (canvas_w, canvas_h) = canvas_dims;
    let strokes = collect_layer_retouch_strokes(doc, layer, lw, lh);
    if strokes.is_empty() {
        return;
    }
    let needs_all = layer_has_sample_all_strokes(doc, layer);
    let sample_owned = if needs_all {
        if canvas_w == lw && canvas_h == lh && layer.transform.is_identity() {
            None
        } else {
            Some(resample_canvas_to_layer_space_rgba16(
                canvas_acc16,
                (canvas_w, canvas_h),
                (lw, lh),
                &layer.transform,
            ))
        }
    } else {
        None
    };
    let sample_ref = if needs_all {
        sample_owned
            .as_deref()
            .or_else(|| (canvas_acc16.len() == buf16.len()).then_some(canvas_acc16))
    } else {
        None
    };
    apply_retouch_strokes_rgba16(buf16, lw, lh, &strokes, sample_ref);
}

fn render_solid_fill_rgba16(color_rgba: [f32; 4], width: u32, height: u32) -> Vec<u16> {
    let px = [
        f32_to_u16(color_rgba[0]),
        f32_to_u16(color_rgba[1]),
        f32_to_u16(color_rgba[2]),
        f32_to_u16(color_rgba[3]),
    ];
    let mut buf = vec![0u16; (width as usize).saturating_mul(height as usize) * 4];
    for chunk in buf.as_chunks_mut::<4>().0 {
        chunk.copy_from_slice(&px);
    }
    buf
}

fn render_gradient_fill_rgba16(
    start_rgba: [f32; 4],
    end_rgba: [f32; 4],
    start_uv: [f32; 2],
    end_uv: [f32; 2],
    radial: bool,
    dims: (u32, u32),
) -> Vec<u16> {
    let (width, height) = dims;
    let w = width as usize;
    let h = height as usize;
    let mut buf = vec![0u16; w.saturating_mul(h) * 4];
    let dx = end_uv[0] - start_uv[0];
    let dy = end_uv[1] - start_uv[1];
    let len_sq = (dx * dx + dy * dy).max(1e-6);
    let len = len_sq.sqrt();

    buf.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, row)| {
            let v = (y as f32 + 0.5) / height as f32;
            for x in 0..w {
                let u = (x as f32 + 0.5) / width as f32;
                let t = if radial {
                    (((u - start_uv[0]).powi(2) + (v - start_uv[1]).powi(2)).sqrt() / len)
                        .clamp(0.0, 1.0)
                } else {
                    (((u - start_uv[0]) * dx + (v - start_uv[1]) * dy) / len_sq).clamp(0.0, 1.0)
                };
                let px = x * 4;
                for c in 0..4 {
                    let val = start_rgba[c] + (end_rgba[c] - start_rgba[c]) * t;
                    row[px + c] = f32_to_u16(val);
                }
            }
        });
    buf
}

impl ComposeRenderer {
    pub(super) fn render_document_rgba16_impl(
        &mut self,
        doc: &ComposeDocument,
        raw_base_rgba16: Vec<u16>,
        width: u32,
        height: u32,
        strict: bool,
    ) -> Result<(u32, u32, Vec<u16>), GpuError> {
        let assets = resolve_compose_assets(doc, strict, false)?;
        Ok(self.render_document_rgba16_with_assets(doc, raw_base_rgba16, width, height, &assets))
    }

    pub(super) fn render_document_rgba16_with_assets(
        &mut self,
        doc: &ComposeDocument,
        raw_base_rgba16: Vec<u16>,
        width: u32,
        height: u32,
        assets: &ResolvedComposeAssets,
    ) -> (u32, u32, Vec<u16>) {
        let expected_len = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        if width == 0
            || height == 0
            || expected_len == 0
            || raw_base_rgba16.len() < expected_len
            || !doc.has_non_default_edits()
        {
            return (width, height, raw_base_rgba16);
        }

        self.prune_caches_to_doc(doc);

        let base_prepared16 = if doc.liquify.is_identity() {
            raw_base_rgba16[..expected_len].to_vec()
        } else {
            apply_liquify_mesh_rgba16(
                &raw_base_rgba16[..expected_len],
                width,
                height,
                &doc.liquify,
            )
        };

        let group_ids: HashSet<&str> = doc
            .layers
            .iter()
            .filter(|l| matches!(l.kind, ComposeLayerKind::Group { .. }))
            .map(|l| l.id.as_str())
            .collect();
        let top_level: Vec<usize> = doc
            .layers
            .iter()
            .enumerate()
            .filter(|(_, l)| {
                l.parent_group_id
                    .as_deref()
                    .is_none_or(|pid| !group_ids.contains(pid))
            })
            .map(|(idx, _)| idx)
            .collect();

        let env = Render16Env {
            doc,
            base_prepared16: &base_prepared16,
            assets,
            width,
            height,
        };

        let mut acc = vec![0u16; expected_len];
        let mut acc_is_empty = true;
        self.render_siblings_16(&env, &top_level, &mut acc, &mut acc_is_empty, 0);

        let (out_rgba16, out_w, out_h) =
            apply_canvas_crop_straighten_rgba16(acc, width, height, &doc.canvas);
        (out_w, out_h, out_rgba16)
    }

    fn blend_rgba16_into_acc(
        acc: &mut [u16],
        acc_is_empty: &mut bool,
        dst_dims: (u32, u32),
        src: (&[u16], u32, u32),
        opts: &BlendLayerOptions<'_>,
    ) {
        let (width, height) = dst_dims;
        let (src_rgba16, src_w, src_h) = src;
        let can_direct_seed = *acc_is_empty
            && src_w == width
            && src_h == height
            && opts.blend_mode == BlendMode::Normal
            && (opts.opacity - 1.0).abs() <= 1e-6
            && (opts.fill_opacity - 1.0).abs() <= 1e-6
            && opts.transform.is_identity()
            && opts.mask.is_none()
            && opts.blend_if.is_identity()
            && !opts.clip_to_below;
        if can_direct_seed {
            acc.copy_from_slice(&src_rgba16[..acc.len()]);
            *acc_is_empty = false;
            return;
        }
        blend_rgba16_over_rgba16_in_place(acc, width, height, src_rgba16, src_w, src_h, opts);
        *acc_is_empty = false;
    }

    fn render_siblings_16(
        &mut self,
        env: &Render16Env<'_>,
        siblings: &[usize],
        acc: &mut Vec<u16>,
        acc_is_empty: &mut bool,
        depth: usize,
    ) {
        if depth >= 16 {
            return;
        }
        let expected = (env.width as usize) * (env.height as usize) * 4;
        let mut pos = 0usize;
        while pos < siblings.len() {
            let base_idx = siblings[pos];
            let base_layer = &env.doc.layers[base_idx];

            let mut end = pos + 1;
            while end < siblings.len() && env.doc.layers[siblings[end]].clip_to_below {
                end += 1;
            }
            let has_clipped = end > pos + 1;

            let base_visible = base_layer.visible
                && base_layer.opacity > 1e-5
                && (base_layer.fill_opacity > 1e-5 || !base_layer.effects.is_empty());
            if !base_visible {
                pos = end;
                continue;
            }

            if !has_clipped {
                self.composite_item_16(env, base_layer, acc, acc_is_empty, depth, None);
            } else {
                let mut clip_acc = vec![0u16; expected];
                let mut clip_empty = true;
                let base_override = Override16 {
                    blend_mode: BlendMode::Normal,
                    opacity: 1.0,
                    clip_to_below: false,
                    blend_if_identity: true,
                };
                self.composite_item_16(
                    env,
                    base_layer,
                    &mut clip_acc,
                    &mut clip_empty,
                    depth,
                    Some(base_override),
                );
                for &c_idx in &siblings[pos + 1..end] {
                    let c_layer = &env.doc.layers[c_idx];
                    if !c_layer.visible
                        || c_layer.opacity <= 1e-5
                        || (c_layer.fill_opacity <= 1e-5 && c_layer.effects.is_empty())
                    {
                        continue;
                    }
                    self.composite_item_16(
                        env,
                        c_layer,
                        &mut clip_acc,
                        &mut clip_empty,
                        depth,
                        None,
                    );
                }
                let identity_xform = LayerTransform::default();
                let opts = BlendLayerOptions {
                    blend_mode: base_layer.blend_mode,
                    opacity: base_layer.opacity,
                    fill_opacity: 1.0,
                    clip_to_below: base_layer.clip_to_below,
                    transform: &identity_xform,
                    mask: None,
                    mask_linked: false,
                    blend_if: &base_layer.blend_if,
                };
                Self::blend_rgba16_into_acc(
                    acc,
                    acc_is_empty,
                    (env.width, env.height),
                    (&clip_acc, env.width, env.height),
                    &opts,
                );
            }
            pos = end;
        }
    }

    /// Advance the lower-layer image used by PSD adjustments and sample-all retouch
    /// using the same snapshots as the final merged preview.
    pub(super) fn accumulate_psd_layer(
        &mut self,
        env: &Render16Env<'_>,
        layer: &ComposeLayer,
        acc: &mut Vec<u16>,
        empty: &mut bool,
    ) {
        self.composite_item_16(env, layer, acc, empty, 0, None);
    }

    fn composite_item_16(
        &mut self,
        env: &Render16Env<'_>,
        layer: &ComposeLayer,
        acc: &mut Vec<u16>,
        acc_is_empty: &mut bool,
        depth: usize,
        override_blend: Option<Override16>,
    ) {
        let effective_blend = override_blend.map_or(layer.blend_mode, |o| o.blend_mode);
        let effective_opacity = override_blend.map_or(layer.opacity, |o| o.opacity);
        let effective_clip = override_blend.map_or(layer.clip_to_below, |o| o.clip_to_below);
        let identity_bif = BlendIfSettings::default();
        let bif = if override_blend.is_some_and(|o| o.blend_if_identity) {
            &identity_bif
        } else {
            &layer.blend_if
        };

        if let ComposeLayerKind::Group { pass_through, .. } = &layer.kind {
            let children: Vec<usize> = env
                .doc
                .layers
                .iter()
                .enumerate()
                .filter(|(_, l)| l.parent_group_id.as_deref() == Some(layer.id.as_str()))
                .map(|(idx, _)| idx)
                .collect();
            if children.is_empty() {
                return;
            }
            let neutral_pass_through = *pass_through
                && override_blend.is_none()
                && effective_blend == BlendMode::Normal
                && (effective_opacity - 1.0).abs() <= 1e-5
                && (layer.fill_opacity - 1.0).abs() <= 1e-5
                && layer.mask.is_none()
                && layer.effects.is_empty()
                && layer.blend_if.is_identity()
                && layer.transform.is_identity()
                && layer.filters.is_empty()
                && !effective_clip;
            let seeded_pass_through = *pass_through
                && !neutral_pass_through
                && effective_blend == BlendMode::Normal
                && layer.transform.is_identity()
                && layer.filters.is_empty()
                && layer.effects.is_empty();

            if neutral_pass_through {
                self.render_siblings_16(env, &children, acc, acc_is_empty, depth + 1);
            } else if seeded_pass_through {
                let mut group_acc = acc.clone();
                let mut grp_empty = *acc_is_empty;
                self.render_siblings_16(env, &children, &mut group_acc, &mut grp_empty, depth + 1);
                let prepared_mask = self.prepare_layer_mask_cached(&layer.id, layer.mask.as_ref());
                let mask_ref = prepared_mask
                    .as_ref()
                    .map(|(buf, mw, mh, inv)| (buf.as_slice(), *mw, *mh, *inv));
                let identity_xform = LayerTransform::default();
                let opts = BlendLayerOptions {
                    blend_mode: BlendMode::Normal,
                    opacity: effective_opacity,
                    fill_opacity: layer.fill_opacity,
                    clip_to_below: effective_clip,
                    transform: &identity_xform,
                    mask: mask_ref,
                    mask_linked: false,
                    blend_if: bif,
                };
                blend_pass_through_rgba16_in_place(acc, &group_acc, env.width, env.height, &opts);
                *acc_is_empty = false;
            } else {
                let expected = (env.width as usize) * (env.height as usize) * 4;
                let mut group_acc = vec![0u16; expected];
                let mut grp_empty = true;
                self.render_siblings_16(env, &children, &mut group_acc, &mut grp_empty, depth + 1);
                for f in &layer.filters {
                    apply_smart_filter_rgba16(&mut group_acc, env.width, env.height, f);
                }
                self.finish_and_blend_layer_16(
                    env,
                    acc,
                    acc_is_empty,
                    layer,
                    (group_acc, env.width, env.height),
                    override_blend,
                );
            }
            return;
        }

        match &layer.kind {
            ComposeLayerKind::Adjustment(adj) => {
                let mut adjusted16 = acc.clone();
                apply_compose_adjustment_rgba16_with_luts(
                    &mut adjusted16,
                    env.width,
                    env.height,
                    adj,
                    &env.assets.luts,
                );
                for f in &layer.filters {
                    apply_smart_filter_rgba16(&mut adjusted16, env.width, env.height, f);
                }
                let eff_fill = if !layer.effects.is_empty() {
                    adjusted16 = apply_layer_effects_rgba16(
                        &adjusted16,
                        env.width,
                        env.height,
                        &layer.effects,
                        layer.fill_opacity,
                    );
                    1.0
                } else {
                    layer.fill_opacity
                };
                let prepared_mask = self.prepare_layer_mask_cached(&layer.id, layer.mask.as_ref());
                let mask_ref = prepared_mask
                    .as_ref()
                    .map(|(buf, mw, mh, inv)| (buf.as_slice(), *mw, *mh, *inv));
                let identity_xform = LayerTransform::default();
                let opts = BlendLayerOptions {
                    blend_mode: effective_blend,
                    opacity: effective_opacity,
                    fill_opacity: eff_fill,
                    clip_to_below: effective_clip,
                    transform: &identity_xform,
                    mask: mask_ref,
                    mask_linked: false,
                    blend_if: bif,
                };
                Self::blend_rgba16_into_acc(
                    acc,
                    acc_is_empty,
                    (env.width, env.height),
                    (&adjusted16, env.width, env.height),
                    &opts,
                );
            }
            ComposeLayerKind::SkyReplacement(spec) => {
                let custom_sky16 = spec
                    .custom_sky_path
                    .as_ref()
                    .and_then(|p| env.assets.custom_skies16.get(p));
                let sky16 =
                    render_sky_replacement_layer_rgba16(spec, env.width, env.height, custom_sky16);
                let mut sky_buf16 = sky16.rgba16;
                for f in &layer.filters {
                    apply_smart_filter_rgba16(&mut sky_buf16, env.width, env.height, f);
                }
                let (sky_mask, inv) = self.prepare_sky_mask_cached(
                    &layer.id,
                    layer.mask.as_ref(),
                    spec,
                    env.width,
                    env.height,
                );
                if sky16.foreground_match_strength > 1e-4 && !*acc_is_empty {
                    apply_foreground_sky_harmonize_rgba16(
                        acc,
                        &sky_mask,
                        inv,
                        sky16.foreground_tint_rgb,
                        sky16.foreground_match_strength * effective_opacity,
                    );
                }
                let (final_sky16, eff_fill, eff_xform) = if !layer.effects.is_empty() {
                    let canvas_sky = if layer.transform.is_identity() {
                        sky_buf16
                    } else {
                        transform_layer_to_canvas_rgba16(
                            &sky_buf16,
                            env.width,
                            env.height,
                            env.width,
                            env.height,
                            &layer.transform,
                        )
                    };
                    let styled = apply_layer_effects_rgba16(
                        &canvas_sky,
                        env.width,
                        env.height,
                        &layer.effects,
                        layer.fill_opacity,
                    );
                    (styled, 1.0, LayerTransform::default())
                } else {
                    (sky_buf16, layer.fill_opacity, layer.transform)
                };
                let opts = BlendLayerOptions {
                    blend_mode: effective_blend,
                    opacity: effective_opacity,
                    fill_opacity: eff_fill,
                    clip_to_below: effective_clip,
                    transform: &eff_xform,
                    mask: Some((sky_mask.as_slice(), env.width, env.height, inv)),
                    mask_linked: false,
                    blend_if: bif,
                };
                Self::blend_rgba16_into_acc(
                    acc,
                    acc_is_empty,
                    (env.width, env.height),
                    (&final_sky16, env.width, env.height),
                    &opts,
                );
            }
            ComposeLayerKind::SmartRawBase => {
                let mut src16 = env.base_prepared16.to_vec();
                Self::apply_per_layer_ops_16(env, layer, &mut src16, env.width, env.height, acc);
                self.finish_and_blend_layer_16(
                    env,
                    acc,
                    acc_is_empty,
                    layer,
                    (src16, env.width, env.height),
                    override_blend,
                );
            }
            ComposeLayerKind::ImageFile { path } => {
                let Some((sw, sh, src16_ref)) = env.assets.images16.get(path) else {
                    return;
                };
                let mut src16 = src16_ref.clone();
                Self::apply_per_layer_ops_16(env, layer, &mut src16, *sw, *sh, acc);
                self.finish_and_blend_layer_16(
                    env,
                    acc,
                    acc_is_empty,
                    layer,
                    (src16, *sw, *sh),
                    override_blend,
                );
            }
            ComposeLayerKind::PixelLayer {
                width: pw,
                height: ph,
                rgba8,
            } if super::assets::valid_pixel_layer(*pw, *ph, rgba8.len()) => {
                let mut src16 = rgba8_to_rgba16_exact(rgba8);
                Self::apply_per_layer_ops_16(env, layer, &mut src16, *pw, *ph, acc);
                self.finish_and_blend_layer_16(
                    env,
                    acc,
                    acc_is_empty,
                    layer,
                    (src16, *pw, *ph),
                    override_blend,
                );
            }
            ComposeLayerKind::SolidFill { color_rgba } => {
                let mut src16 = render_solid_fill_rgba16(*color_rgba, env.width, env.height);
                for f in &layer.filters {
                    apply_smart_filter_rgba16(&mut src16, env.width, env.height, f);
                }
                self.finish_and_blend_layer_16(
                    env,
                    acc,
                    acc_is_empty,
                    layer,
                    (src16, env.width, env.height),
                    override_blend,
                );
            }
            ComposeLayerKind::GradientFill {
                start_rgba,
                end_rgba,
                start_uv,
                end_uv,
                radial,
            } => {
                let mut src16 = render_gradient_fill_rgba16(
                    *start_rgba,
                    *end_rgba,
                    *start_uv,
                    *end_uv,
                    *radial,
                    (env.width, env.height),
                );
                for f in &layer.filters {
                    apply_smart_filter_rgba16(&mut src16, env.width, env.height, f);
                }
                self.finish_and_blend_layer_16(
                    env,
                    acc,
                    acc_is_empty,
                    layer,
                    (src16, env.width, env.height),
                    override_blend,
                );
            }
            ComposeLayerKind::Shape {
                kind,
                fill_rgba,
                stroke_rgba,
                stroke_width_px,
            } => {
                // Rasterize raw vector shape directly (never through `get_or_prepare_layer_raster`)
                // so `filters` and `effects` are applied ONCE natively in 16-bit.
                let shape8 = render_shape_layer(
                    kind,
                    *fill_rgba,
                    *stroke_rgba,
                    *stroke_width_px,
                    env.width,
                    env.height,
                );
                let mut src16 = rgba8_to_rgba16_exact(&shape8);
                for f in &layer.filters {
                    apply_smart_filter_rgba16(&mut src16, env.width, env.height, f);
                }
                self.finish_and_blend_layer_16(
                    env,
                    acc,
                    acc_is_empty,
                    layer,
                    (src16, env.width, env.height),
                    override_blend,
                );
            }
            ComposeLayerKind::Text(spec) => {
                // Rasterize raw typography directly so `filters` and `effects` are applied ONCE
                // natively in 16-bit.
                let text8 = render_text_layer(spec, env.width, env.height);
                let mut src16 = rgba8_to_rgba16_exact(&text8);
                for f in &layer.filters {
                    apply_smart_filter_rgba16(&mut src16, env.width, env.height, f);
                }
                self.finish_and_blend_layer_16(
                    env,
                    acc,
                    acc_is_empty,
                    layer,
                    (src16, env.width, env.height),
                    override_blend,
                );
            }
            ComposeLayerKind::PixelLayer { .. } | ComposeLayerKind::Group { .. } => {}
        }
    }

    fn apply_per_layer_ops_16(
        env: &Render16Env<'_>,
        layer: &ComposeLayer,
        buf16: &mut Vec<u16>,
        lw: u32,
        lh: u32,
        canvas_acc16: &[u16],
    ) {
        if let Some(mesh) = &layer.liquify
            && !mesh.is_identity()
        {
            *buf16 = apply_liquify_mesh_rgba16(buf16, lw, lh, mesh);
        }
        if env
            .doc
            .retouch_strokes
            .iter()
            .any(|s| layer_matches_stroke(layer, s))
        {
            apply_retouch_strokes_native_rgba16(
                env.doc,
                layer,
                buf16,
                (lw, lh),
                canvas_acc16,
                (env.width, env.height),
            );
        }
        for f in &layer.filters {
            apply_smart_filter_rgba16(buf16, lw, lh, f);
        }
    }

    fn finish_and_blend_layer_16(
        &mut self,
        env: &Render16Env<'_>,
        acc: &mut [u16],
        acc_is_empty: &mut bool,
        layer: &ComposeLayer,
        src: (Vec<u16>, u32, u32),
        override_blend: Option<Override16>,
    ) {
        let (src16, sw, sh) = src;
        let width = env.width;
        let height = env.height;
        let effective_blend = override_blend.map_or(layer.blend_mode, |o| o.blend_mode);
        let effective_opacity = override_blend.map_or(layer.opacity, |o| o.opacity);
        let effective_clip = override_blend.map_or(layer.clip_to_below, |o| o.clip_to_below);
        let identity_bif = BlendIfSettings::default();
        let bif = if override_blend.is_some_and(|o| o.blend_if_identity) {
            &identity_bif
        } else {
            &layer.blend_if
        };

        if !layer.effects.is_empty() {
            let canvas_src = if layer.transform.is_identity() && sw == width && sh == height {
                src16
            } else {
                transform_layer_to_canvas_rgba16(&src16, sw, sh, width, height, &layer.transform)
            };
            let styled = apply_layer_effects_rgba16(
                &canvas_src,
                width,
                height,
                &layer.effects,
                layer.fill_opacity,
            );
            let (mask_opt, mask_inv) = self.prepare_full_canvas_mask_linked_cached(
                &layer.id,
                layer.mask.as_ref(),
                width,
                height,
                layer.mask_linked,
                &layer.transform,
            );
            let mask_ref = mask_opt.as_deref().map(|b| (b, width, height, mask_inv));
            let identity_xform = LayerTransform::default();
            let opts = BlendLayerOptions {
                blend_mode: effective_blend,
                opacity: effective_opacity,
                fill_opacity: 1.0,
                clip_to_below: effective_clip,
                transform: &identity_xform,
                mask: mask_ref,
                mask_linked: false,
                blend_if: bif,
            };
            Self::blend_rgba16_into_acc(
                acc,
                acc_is_empty,
                (width, height),
                (&styled, width, height),
                &opts,
            );
        } else {
            let prepared_mask = self.prepare_layer_mask_cached(&layer.id, layer.mask.as_ref());
            let mask_ref = prepared_mask
                .as_ref()
                .map(|(buf, mw, mh, inv)| (buf.as_slice(), *mw, *mh, *inv));
            let opts = BlendLayerOptions {
                blend_mode: effective_blend,
                opacity: effective_opacity,
                fill_opacity: layer.fill_opacity,
                clip_to_below: effective_clip,
                transform: &layer.transform,
                mask: mask_ref,
                mask_linked: layer.mask_linked,
                blend_if: bif,
            };
            Self::blend_rgba16_into_acc(
                acc,
                acc_is_empty,
                (width, height),
                (&src16, sw, sh),
                &opts,
            );
        }
    }
}
