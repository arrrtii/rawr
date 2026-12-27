use super::BlendLayerOptions;
use super::adjustments::apply_compose_adjustment;
use super::canvas::{
    apply_foreground_sky_harmonize, layer_has_sample_all_strokes, layer_is_unmodified_passthrough,
    transform_layer_to_canvas,
};
use super::cpu_blend::f32_to_u8;
use super::layer_effects::apply_layer_effects;
use super::renderer::ComposeRenderer;
use super::smart_filters::apply_smart_filter;
use egui_wgpu::wgpu;
use rawr_core::{
    BlendIfSettings, BlendMode, ComposeDocument, ComposeLayer, ComposeLayerKind, LayerTransform,
};
use rayon::prelude::*;
use std::collections::HashSet;

impl ComposeRenderer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_siblings(
        &mut self,
        doc: &ComposeDocument,
        siblings: &[usize],
        group_ids: &HashSet<&str>,
        acc: &mut Vec<u8>,
        gpu_resident: &mut bool,
        acc_is_empty: &mut bool,
        raw_base_rgba8: &[u8],
        base_prepared: &[u8],
        width: u32,
        height: u32,
        gpu: Option<(&wgpu::Device, &wgpu::Queue)>,
        depth: usize,
    ) {
        if depth >= 16 {
            return;
        }
        let mut pos = 0usize;

        while pos < siblings.len() {
            let base_idx = siblings[pos];
            let base_layer = &doc.layers[base_idx];

            // Collect consecutive `clip_to_below == true` siblings immediately above `base_layer`.
            let mut end = pos + 1;
            while end < siblings.len() && doc.layers[siblings[end]].clip_to_below {
                end += 1;
            }
            let has_clipped = end > pos + 1;

            let base_visible = base_layer.visible
                && base_layer.opacity > 1e-5
                && (base_layer.fill_opacity > 1e-5 || !base_layer.effects.is_empty());
            if !base_visible {
                // Hidden clipping base hides all layers clipped to it as well.
                pos = end;
                continue;
            }

            if !has_clipped {
                self.composite_item(
                    doc,
                    base_layer,
                    group_ids,
                    acc,
                    gpu_resident,
                    acc_is_empty,
                    raw_base_rgba8,
                    base_prepared,
                    width,
                    height,
                    gpu,
                    depth,
                    None,
                );
            } else {
                // Proper Clipping-Group Isolation:
                // Render `base_layer` onto a fresh transparent buffer at Normal/1.0 opacity,
                // then composite each clipped sibling onto `clip_acc` with `clip_to_below = true`
                // so every clipped layer is strictly modulated by `base_layer`'s effective alpha
                // (never leaking onto the opaque canvas below!), then composite `clip_acc` onto `acc`.
                self.flush_gpu_to_cpu(acc, gpu_resident, width, height, gpu);
                let mut clip_acc = Vec::new();
                let mut clip_gpu_res = false;
                let mut clip_empty = true;
                let base_override = CompositeOverride {
                    blend_mode: BlendMode::Normal,
                    opacity: 1.0,
                    clip_to_below: false,
                    blend_if_identity: true,
                };
                self.composite_item(
                    doc,
                    base_layer,
                    group_ids,
                    &mut clip_acc,
                    &mut clip_gpu_res,
                    &mut clip_empty,
                    raw_base_rgba8,
                    base_prepared,
                    width,
                    height,
                    gpu,
                    depth,
                    Some(base_override),
                );

                for &c_idx in &siblings[pos + 1..end] {
                    let c_layer = &doc.layers[c_idx];
                    if !c_layer.visible
                        || c_layer.opacity <= 1e-5
                        || (c_layer.fill_opacity <= 1e-5 && c_layer.effects.is_empty())
                    {
                        continue;
                    }
                    self.composite_item(
                        doc,
                        c_layer,
                        group_ids,
                        &mut clip_acc,
                        &mut clip_gpu_res,
                        &mut clip_empty,
                        raw_base_rgba8,
                        base_prepared,
                        width,
                        height,
                        gpu,
                        depth,
                        None,
                    );
                }
                self.flush_gpu_to_cpu(&mut clip_acc, &mut clip_gpu_res, width, height, gpu);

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
                self.blend_onto_acc(
                    acc,
                    gpu_resident,
                    acc_is_empty,
                    width,
                    height,
                    &clip_acc,
                    width,
                    height,
                    &opts,
                    gpu,
                );
            }

            pos = end;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn composite_item(
        &mut self,
        doc: &ComposeDocument,
        layer: &ComposeLayer,
        group_ids: &HashSet<&str>,
        acc: &mut Vec<u8>,
        gpu_resident: &mut bool,
        acc_is_empty: &mut bool,
        raw_base_rgba8: &[u8],
        base_prepared: &[u8],
        width: u32,
        height: u32,
        gpu: Option<(&wgpu::Device, &wgpu::Queue)>,
        depth: usize,
        override_blend: Option<CompositeOverride>,
    ) {
        if let ComposeLayerKind::Group { pass_through, .. } = &layer.kind {
            let children: Vec<usize> = doc
                .layers
                .iter()
                .enumerate()
                .filter(|(_, l)| l.parent_group_id.as_deref() == Some(layer.id.as_str()))
                .map(|(idx, _)| idx)
                .collect();
            if children.is_empty() {
                return;
            }

            let effective_blend = override_blend.map_or(layer.blend_mode, |o| o.blend_mode);
            let effective_opacity = override_blend.map_or(layer.opacity, |o| o.opacity);
            let effective_clip = override_blend.map_or(layer.clip_to_below, |o| o.clip_to_below);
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
                self.render_siblings(
                    doc,
                    &children,
                    group_ids,
                    acc,
                    gpu_resident,
                    acc_is_empty,
                    raw_base_rgba8,
                    base_prepared,
                    width,
                    height,
                    gpu,
                    depth + 1,
                );
            } else if seeded_pass_through {
                // Pass-Through group with opacity, mask, fill opacity, clip, or Blend-If:
                // Seed the group buffer with the underlying canvas so inner Adjustment layers
                // adjust the live stack below, then blend back pixelwise using the group's
                // effective opacity * mask * Blend-If weight.
                self.flush_gpu_to_cpu(acc, gpu_resident, width, height, gpu);
                let mut group_acc = acc.clone();
                let mut grp_gpu_res = false;
                let mut grp_empty = *acc_is_empty;
                self.render_siblings(
                    doc,
                    &children,
                    group_ids,
                    &mut group_acc,
                    &mut grp_gpu_res,
                    &mut grp_empty,
                    raw_base_rgba8,
                    base_prepared,
                    width,
                    height,
                    gpu,
                    depth + 1,
                );
                self.flush_gpu_to_cpu(&mut group_acc, &mut grp_gpu_res, width, height, gpu);

                let identity_bif = BlendIfSettings::default();
                let bif = if override_blend.is_some_and(|o| o.blend_if_identity) {
                    &identity_bif
                } else {
                    &layer.blend_if
                };
                let has_blend_if = !bif.is_identity();
                let (mask_opt, mask_inv) = self.prepare_full_canvas_mask_cached(
                    &layer.id,
                    layer.mask.as_ref(),
                    width,
                    height,
                );
                let op_mul = effective_opacity.clamp(0.0, 1.0) * layer.fill_opacity.clamp(0.0, 1.0);
                let w = width as usize;

                acc.par_chunks_exact_mut(w * 4)
                    .enumerate()
                    .for_each(|(y, dst_row)| {
                        let grp_row = &group_acc[y * w * 4..(y + 1) * w * 4];
                        let mask_row = mask_opt.as_ref().map(|m| &m[y * w..(y + 1) * w]);
                        for x in 0..w {
                            let mask_alpha = if let Some(mr) = mask_row {
                                let raw = f32::from(mr[x]) / 255.0;
                                if mask_inv { 1.0 - raw } else { raw }
                            } else {
                                1.0
                            };
                            let px = x * 4;
                            let cb = [
                                f32::from(dst_row[px]) / 255.0,
                                f32::from(dst_row[px + 1]) / 255.0,
                                f32::from(dst_row[px + 2]) / 255.0,
                            ];
                            let cs = [
                                f32::from(grp_row[px]) / 255.0,
                                f32::from(grp_row[px + 1]) / 255.0,
                                f32::from(grp_row[px + 2]) / 255.0,
                            ];
                            let blend_if_alpha = if has_blend_if {
                                bif.evaluate(cs, cb)
                            } else {
                                1.0
                            };
                            let alpha = (op_mul * mask_alpha * blend_if_alpha).clamp(0.0, 1.0);
                            if alpha <= 1e-6 {
                                continue;
                            }
                            let a_d = f32::from(dst_row[px + 3]) / 255.0;
                            let a_g = f32::from(grp_row[px + 3]) / 255.0;
                            if effective_clip {
                                if a_d > 1e-6 {
                                    for c in 0..3 {
                                        dst_row[px + c] =
                                            f32_to_u8(cb[c] * (1.0 - alpha) + cs[c] * alpha);
                                    }
                                }
                            } else {
                                let out_a = a_d * (1.0 - alpha) + a_g * alpha;
                                if out_a > 1e-6 {
                                    let wd = a_d * (1.0 - alpha);
                                    let wg = a_g * alpha;
                                    for c in 0..3 {
                                        dst_row[px + c] =
                                            f32_to_u8((cb[c] * wd + cs[c] * wg) / out_a);
                                    }
                                    dst_row[px + 3] = f32_to_u8(out_a);
                                } else {
                                    dst_row[px..px + 4].copy_from_slice(&[0, 0, 0, 0]);
                                }
                            }
                        }
                    });
                *acc_is_empty = false;
            } else {
                // Isolated group buffer.
                self.flush_gpu_to_cpu(acc, gpu_resident, width, height, gpu);
                let mut group_acc = Vec::new();
                let mut grp_gpu_res = false;
                let mut grp_empty = true;
                self.render_siblings(
                    doc,
                    &children,
                    group_ids,
                    &mut group_acc,
                    &mut grp_gpu_res,
                    &mut grp_empty,
                    raw_base_rgba8,
                    base_prepared,
                    width,
                    height,
                    gpu,
                    depth + 1,
                );
                self.flush_gpu_to_cpu(&mut group_acc, &mut grp_gpu_res, width, height, gpu);

                for f in &layer.filters {
                    apply_smart_filter(&mut group_acc, width, height, f);
                }
                let identity_bif = BlendIfSettings::default();
                let bif = if override_blend.is_some_and(|o| o.blend_if_identity) {
                    &identity_bif
                } else {
                    &layer.blend_if
                };

                if !layer.effects.is_empty() {
                    let canvas_grp = if layer.transform.is_identity() {
                        group_acc
                    } else {
                        transform_layer_to_canvas(
                            &group_acc,
                            width,
                            height,
                            width,
                            height,
                            &layer.transform,
                        )
                    };
                    let styled = apply_layer_effects(
                        &canvas_grp,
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
                    let mask_ref = mask_opt
                        .as_deref()
                        .map(|buf| (buf, width, height, mask_inv));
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
                    self.blend_onto_acc(
                        acc,
                        gpu_resident,
                        acc_is_empty,
                        width,
                        height,
                        &styled,
                        width,
                        height,
                        &opts,
                        gpu,
                    );
                } else {
                    let prepared_mask =
                        self.prepare_layer_mask_cached(&layer.id, layer.mask.as_ref());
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
                    self.blend_onto_acc(
                        acc,
                        gpu_resident,
                        acc_is_empty,
                        width,
                        height,
                        &group_acc,
                        width,
                        height,
                        &opts,
                        gpu,
                    );
                }
            }
            return;
        }

        self.composite_leaf_layer(
            doc,
            layer,
            acc,
            gpu_resident,
            acc_is_empty,
            raw_base_rgba8,
            base_prepared,
            width,
            height,
            gpu,
            override_blend,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn composite_leaf_layer(
        &mut self,
        doc: &ComposeDocument,
        layer: &ComposeLayer,
        acc: &mut Vec<u8>,
        gpu_resident: &mut bool,
        acc_is_empty: &mut bool,
        raw_base_rgba8: &[u8],
        base_prepared: &[u8],
        width: u32,
        height: u32,
        gpu: Option<(&wgpu::Device, &wgpu::Queue)>,
        override_blend: Option<CompositeOverride>,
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

        match &layer.kind {
            ComposeLayerKind::Adjustment(adj) => {
                self.flush_gpu_to_cpu(acc, gpu_resident, width, height, gpu);
                let mut adjusted = acc.clone();
                apply_compose_adjustment(&mut adjusted, width, height, adj);
                for f in &layer.filters {
                    apply_smart_filter(&mut adjusted, width, height, f);
                }
                let eff_fill = if !layer.effects.is_empty() {
                    adjusted = apply_layer_effects(
                        &adjusted,
                        width,
                        height,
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
                self.blend_onto_acc(
                    acc,
                    gpu_resident,
                    acc_is_empty,
                    width,
                    height,
                    &adjusted,
                    width,
                    height,
                    &opts,
                    gpu,
                );
            }
            ComposeLayerKind::SkyReplacement(spec) => {
                let (sky_arc, foreground_tint_rgb, foreground_match_strength) =
                    self.get_or_prepare_sky_layer(layer, spec, width, height);
                let (sky_mask, inv) = self.prepare_sky_mask_cached(
                    &layer.id,
                    layer.mask.as_ref(),
                    spec,
                    width,
                    height,
                );

                // Harmonize foreground pixels (where 1 - sky_mask > 0) toward new sky lighting.
                if foreground_match_strength > 1e-4 {
                    self.flush_gpu_to_cpu(acc, gpu_resident, width, height, gpu);
                    apply_foreground_sky_harmonize(
                        acc,
                        &sky_mask,
                        inv,
                        foreground_tint_rgb,
                        foreground_match_strength * effective_opacity.clamp(0.0, 1.0),
                    );
                }

                let (xform, eff_fill, mask_linked) = if !layer.effects.is_empty() {
                    (LayerTransform::default(), 1.0, false)
                } else {
                    (layer.transform, layer.fill_opacity, layer.mask_linked)
                };

                let opts = BlendLayerOptions {
                    blend_mode: effective_blend,
                    opacity: effective_opacity,
                    fill_opacity: eff_fill,
                    clip_to_below: effective_clip,
                    transform: &xform,
                    mask: Some((sky_mask.as_slice(), width, height, inv)),
                    mask_linked,
                    blend_if: bif,
                };
                self.blend_onto_acc(
                    acc,
                    gpu_resident,
                    acc_is_empty,
                    width,
                    height,
                    sky_arc.as_slice(),
                    width,
                    height,
                    &opts,
                    gpu,
                );
            }
            ComposeLayerKind::Group { .. } => {}
            _ => {
                // Zero-copy fast path for unmodified SmartRawBase, PixelLayer, and ImageFile layers
                // (avoids cloning `base_prepared`, `Arc<Vec<u8>>`, or `Arc<CachedImageLayer>`).
                if layer_is_unmodified_passthrough(doc, layer) {
                    let prepared_mask =
                        self.prepare_layer_mask_cached(&layer.id, layer.mask.as_ref());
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
                    match &layer.kind {
                        ComposeLayerKind::SmartRawBase => {
                            self.blend_onto_acc(
                                acc,
                                gpu_resident,
                                acc_is_empty,
                                width,
                                height,
                                base_prepared,
                                width,
                                height,
                                &opts,
                                gpu,
                            );
                            return;
                        }
                        ComposeLayerKind::PixelLayer {
                            width: pw,
                            height: ph,
                            rgba8,
                        } if super::assets::valid_pixel_layer(*pw, *ph, rgba8.len()) => {
                            self.blend_onto_acc(
                                acc,
                                gpu_resident,
                                acc_is_empty,
                                width,
                                height,
                                rgba8.as_slice(),
                                *pw,
                                *ph,
                                &opts,
                                gpu,
                            );
                            return;
                        }
                        ComposeLayerKind::ImageFile { path } => {
                            if let Some(img) = self.image_cache.get_or_load(path) {
                                self.blend_onto_acc(
                                    acc,
                                    gpu_resident,
                                    acc_is_empty,
                                    width,
                                    height,
                                    &img.rgba8,
                                    img.width,
                                    img.height,
                                    &opts,
                                    gpu,
                                );
                                return;
                            }
                        }
                        _ => {}
                    }
                }

                let needs_sample_all = layer_has_sample_all_strokes(doc, layer);
                if needs_sample_all {
                    self.flush_gpu_to_cpu(acc, gpu_resident, width, height, gpu);
                }
                let (src_arc, sw, sh) = self.get_or_prepare_layer_raster(
                    doc,
                    layer,
                    raw_base_rgba8,
                    base_prepared,
                    acc,
                    width,
                    height,
                );

                if !layer.effects.is_empty() {
                    let (mask_opt, mask_inv) = self.prepare_full_canvas_mask_linked_cached(
                        &layer.id,
                        layer.mask.as_ref(),
                        width,
                        height,
                        layer.mask_linked,
                        &layer.transform,
                    );
                    let mask_ref = mask_opt
                        .as_deref()
                        .map(|buf| (buf, width, height, mask_inv));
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
                    self.blend_onto_acc(
                        acc,
                        gpu_resident,
                        acc_is_empty,
                        width,
                        height,
                        src_arc.as_slice(),
                        width,
                        height,
                        &opts,
                        gpu,
                    );
                } else {
                    let prepared_mask =
                        self.prepare_layer_mask_cached(&layer.id, layer.mask.as_ref());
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
                    self.blend_onto_acc(
                        acc,
                        gpu_resident,
                        acc_is_empty,
                        width,
                        height,
                        src_arc.as_slice(),
                        sw,
                        sh,
                        &opts,
                        gpu,
                    );
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct CompositeOverride {
    blend_mode: BlendMode,
    opacity: f32,
    clip_to_below: bool,
    blend_if_identity: bool,
}
