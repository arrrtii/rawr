use super::adjustments::apply_compose_adjustment_with_luts;
use super::assets::resolve_compose_assets;
use super::canvas::{
    apply_canvas_crop_straighten, apply_canvas_crop_straighten_r8,
    compose_layer_tree_order_bottom_to_top, flatten_rgba8_to_rgb8, layer_is_unmodified_passthrough,
    prepare_raw_base_buffer, transform_layer_to_canvas,
};
use super::cpu_blend::f32_to_u8;
use super::layer_effects::apply_layer_effects;
use super::render16::rgba8_to_rgba16_exact;
use super::renderer::{ComposePsdLayer, ComposeRenderer};
use super::sky::render_sky_replacement_layer_rgba16;
use super::smart_filters::apply_smart_filter;
use crate::GpuError;
use rawr_core::{BlendMode, ComposeDocument, ComposeLayer, ComposeLayerKind};
use rayon::prelude::*;
use std::collections::HashMap;

fn rgba16_slice_to_rgba8(src: &[u16]) -> Vec<u8> {
    src.par_iter()
        .map(|&v| ((u32::from(v) * 255 + 32_767) / 65_535) as u8)
        .collect()
}

impl ComposeRenderer {
    /// Strict multi-layer PSD extractor for final exports.
    ///
    /// Validates every effectively-visible 3D LUT, `ImageFile` layer, and custom sky image
    /// via the same visibility-aware [`resolve_compose_assets`] resolver used by strict
    /// 16-bit flattened export, failing explicitly on missing/unreadable assets instead of
    /// silently emitting empty layers or dropping LUTs.
    pub fn try_render_layers_for_psd(
        &mut self,
        doc: &ComposeDocument,
        raw_base_rgba8: &[u8],
        width: u32,
        height: u32,
    ) -> Result<(u32, u32, Vec<ComposePsdLayer>, Vec<u8>), GpuError> {
        self.render_layers_for_psd_impl(doc, raw_base_rgba8, width, height, true)
    }

    /// Extracts per-layer full-canvas RGBA8 pixels, optional full-canvas masks, blend mode keys,
    /// visibility, opacity, fill opacity, clipping flags, and the flattened `merged_rgb8` preview
    /// ready for multi-layer PSD export, honoring tree z-order and non-destructive canvas
    /// crop/straighten geometry. Returns `(out_width, out_height, psd_layers, merged_rgb8)`.
    pub fn render_layers_for_psd(
        &mut self,
        doc: &ComposeDocument,
        raw_base_rgba8: &[u8],
        width: u32,
        height: u32,
    ) -> (u32, u32, Vec<ComposePsdLayer>, Vec<u8>) {
        self.render_layers_for_psd_impl(doc, raw_base_rgba8, width, height, false)
            .unwrap_or_else(|_| (width, height, Vec::new(), Vec::new()))
    }

    fn render_layers_for_psd_impl(
        &mut self,
        doc: &ComposeDocument,
        raw_base_rgba8: &[u8],
        width: u32,
        height: u32,
        strict: bool,
    ) -> Result<(u32, u32, Vec<ComposePsdLayer>, Vec<u8>), GpuError> {
        let pixel_count = (width as usize).saturating_mul(height as usize);
        if width == 0 || height == 0 {
            return Ok((width, height, Vec::new(), Vec::new()));
        }

        let assets = resolve_compose_assets(doc, strict, true)?;
        self.prune_caches_to_doc(doc);
        let base_prepared = prepare_raw_base_buffer(doc, raw_base_rgba8, width, height);
        let group_map: HashMap<&str, &ComposeLayer> = doc
            .layers
            .iter()
            .filter(|l| matches!(l.kind, ComposeLayerKind::Group { .. }))
            .map(|l| (l.id.as_str(), l))
            .collect();

        let prepared16 = rgba8_to_rgba16_exact(&base_prepared);
        let env = super::render16::Render16Env {
            doc,
            base_prepared16: &prepared16,
            assets: &assets,
            width,
            height,
        };
        let mut acc16 = vec![0u16; pixel_count * 4];
        let mut acc_is_empty = true;
        let mut psd_layers = Vec::with_capacity(doc.layers.len() + 1);

        for idx in compose_layer_tree_order_bottom_to_top(&doc.layers) {
            let original = &doc.layers[idx];
            // Feed the preloaded pixels to the ordinary modifier pipeline without
            // exposing an ImageFile to its preview-only disk loader.
            let mut snapshot;
            let layer = if let ComposeLayerKind::ImageFile { path } = &original.kind {
                snapshot = original.clone();
                let (w, h, pixels) = assets
                    .images16
                    .get(path)
                    .map(|(w, h, src)| (*w, *h, rgba16_slice_to_rgba8(src)))
                    .unwrap_or_else(|| (width, height, vec![0; pixel_count * 4]));
                snapshot.kind = ComposeLayerKind::PixelLayer {
                    width: w,
                    height: h,
                    rgba8: std::sync::Arc::new(pixels),
                };
                &snapshot
            } else {
                original
            };
            if matches!(layer.kind, ComposeLayerKind::Group { .. }) {
                continue;
            }
            let effective_visible = super::assets::is_effectively_visible(original, &group_map);
            match &layer.kind {
                ComposeLayerKind::Adjustment(adj) => {
                    let mut adjusted = rgba16_slice_to_rgba8(&acc16);
                    apply_compose_adjustment_with_luts(
                        &mut adjusted,
                        width,
                        height,
                        adj,
                        Some(&assets.luts),
                    );
                    for f in &layer.filters {
                        apply_smart_filter(&mut adjusted, width, height, f);
                    }
                    if !layer.effects.is_empty() {
                        adjusted = apply_layer_effects(
                            &adjusted,
                            width,
                            height,
                            &layer.effects,
                            layer.fill_opacity,
                        );
                    }
                    let (m, inv) = self.prepare_full_canvas_mask_cached(
                        &layer.id,
                        layer.mask.as_ref(),
                        width,
                        height,
                    );
                    psd_layers.push(ComposePsdLayer {
                        name: layer.name.clone(),
                        visible: effective_visible,
                        opacity: f32_to_u8(layer.opacity.clamp(0.0, 1.0)),
                        fill_opacity: if layer.effects.is_empty() {
                            f32_to_u8(layer.fill_opacity.clamp(0.0, 1.0))
                        } else {
                            255
                        },
                        clipping: layer.clip_to_below,
                        blend_mode_key: layer.blend_mode.psd_key(),
                        rgba8: adjusted,
                        mask_r8: m,
                        mask_inverted: inv,
                    });
                }
                ComposeLayerKind::SkyReplacement(spec) => {
                    let custom_sky16 = spec
                        .custom_sky_path
                        .as_ref()
                        .and_then(|p| assets.custom_skies16.get(p));
                    let sky16 =
                        render_sky_replacement_layer_rgba16(spec, width, height, custom_sky16);
                    let mut sky_rgba = rgba16_slice_to_rgba8(&sky16.rgba16);
                    for f in &layer.filters {
                        apply_smart_filter(&mut sky_rgba, width, height, f);
                    }
                    let full_sky = if !layer.effects.is_empty() {
                        let canvas_sky = if layer.transform.is_identity() {
                            sky_rgba
                        } else {
                            transform_layer_to_canvas(
                                &sky_rgba,
                                width,
                                height,
                                width,
                                height,
                                &layer.transform,
                            )
                        };
                        apply_layer_effects(
                            &canvas_sky,
                            width,
                            height,
                            &layer.effects,
                            layer.fill_opacity,
                        )
                    } else if layer.transform.is_identity() {
                        sky_rgba
                    } else {
                        transform_layer_to_canvas(
                            &sky_rgba,
                            width,
                            height,
                            width,
                            height,
                            &layer.transform,
                        )
                    };
                    let foreground_tint_rgb = sky16.foreground_tint_rgb;
                    let foreground_match_strength = sky16.foreground_match_strength;
                    let (m, inv) = self.prepare_sky_mask_cached(
                        &layer.id,
                        layer.mask.as_ref(),
                        spec,
                        width,
                        height,
                    );

                    // Emit an extra clipped Color/Tint harmonization layer when foreground_match > 0.01
                    // so exported PSDs faithfully match the harmonized preview.
                    if spec.foreground_match > 0.01 {
                        let tint_px = [
                            f32_to_u8(foreground_tint_rgb[0]),
                            f32_to_u8(foreground_tint_rgb[1]),
                            f32_to_u8(foreground_tint_rgb[2]),
                            255,
                        ];
                        let mut tint_rgba = vec![0u8; pixel_count * 4];
                        for chunk in tint_rgba.as_chunks_mut::<4>().0 {
                            chunk.copy_from_slice(&tint_px);
                        }
                        psd_layers.push(ComposePsdLayer {
                            name: format!("{} (Foreground Match)", layer.name),
                            visible: effective_visible,
                            opacity: f32_to_u8(
                                (foreground_match_strength * layer.opacity.clamp(0.0, 1.0) * 0.35)
                                    .clamp(0.0, 1.0),
                            ),
                            fill_opacity: 255,
                            clipping: true,
                            blend_mode_key: BlendMode::Color.psd_key(),
                            rgba8: tint_rgba,
                            mask_r8: Some(m.clone()),
                            mask_inverted: !inv,
                        });
                    }

                    psd_layers.push(ComposePsdLayer {
                        name: layer.name.clone(),
                        visible: effective_visible,
                        opacity: f32_to_u8(layer.opacity.clamp(0.0, 1.0)),
                        fill_opacity: if layer.effects.is_empty() {
                            f32_to_u8(layer.fill_opacity.clamp(0.0, 1.0))
                        } else {
                            255
                        },
                        clipping: layer.clip_to_below,
                        blend_mode_key: layer.blend_mode.psd_key(),
                        rgba8: full_sky,
                        mask_r8: Some(m),
                        mask_inverted: inv,
                    });
                }
                _ => {
                    let full_rgba = if !layer.effects.is_empty() {
                        let (styled_arc, _, _) = self.get_or_prepare_layer_raster(
                            doc,
                            layer,
                            raw_base_rgba8,
                            base_prepared.as_ref(),
                            &rgba16_slice_to_rgba8(&acc16),
                            width,
                            height,
                        );
                        (*styled_arc).clone()
                    } else if layer_is_unmodified_passthrough(doc, layer) {
                        match &layer.kind {
                            ComposeLayerKind::SmartRawBase => {
                                if layer.transform.is_identity() {
                                    base_prepared.as_ref().to_vec()
                                } else {
                                    transform_layer_to_canvas(
                                        base_prepared.as_ref(),
                                        width,
                                        height,
                                        width,
                                        height,
                                        &layer.transform,
                                    )
                                }
                            }
                            ComposeLayerKind::PixelLayer {
                                width: pw,
                                height: ph,
                                rgba8,
                            } if super::assets::valid_pixel_layer(*pw, *ph, rgba8.len()) => {
                                if layer.transform.is_identity() && *pw == width && *ph == height {
                                    (**rgba8).clone()
                                } else {
                                    transform_layer_to_canvas(
                                        rgba8.as_slice(),
                                        *pw,
                                        *ph,
                                        width,
                                        height,
                                        &layer.transform,
                                    )
                                }
                            }
                            _ => vec![0; pixel_count * 4],
                        }
                    } else {
                        let (src_arc, sw, sh) = self.get_or_prepare_layer_raster(
                            doc,
                            layer,
                            raw_base_rgba8,
                            base_prepared.as_ref(),
                            &rgba16_slice_to_rgba8(&acc16),
                            width,
                            height,
                        );
                        if layer.transform.is_identity() && sw == width && sh == height {
                            (*src_arc).clone()
                        } else {
                            transform_layer_to_canvas(
                                src_arc.as_slice(),
                                sw,
                                sh,
                                width,
                                height,
                                &layer.transform,
                            )
                        }
                    };
                    let (m, inv) = self.prepare_full_canvas_mask_linked_cached(
                        &layer.id,
                        layer.mask.as_ref(),
                        width,
                        height,
                        layer.mask_linked,
                        &layer.transform,
                    );
                    psd_layers.push(ComposePsdLayer {
                        name: layer.name.clone(),
                        visible: effective_visible,
                        opacity: f32_to_u8(layer.opacity.clamp(0.0, 1.0)),
                        fill_opacity: if layer.effects.is_empty() {
                            f32_to_u8(layer.fill_opacity.clamp(0.0, 1.0))
                        } else {
                            255
                        },
                        clipping: layer.clip_to_below,
                        blend_mode_key: layer.blend_mode.psd_key(),
                        rgba8: full_rgba,
                        mask_r8: m,
                        mask_inverted: inv,
                    });
                }
            }

            if effective_visible {
                self.accumulate_psd_layer(&env, original, &mut acc16, &mut acc_is_empty);
            }
        }

        drop(acc16);
        drop(prepared16);

        // Render the flattened composite preview through the unified preloaded-asset
        // 16-bit pipeline so groups, clipping masks, LUTs, custom skies, and image layers
        // match strict flattened exports without ever re-reading assets from disk.
        let (out_w, out_h, merged_rgba16) = self.render_document_rgba16_with_assets(
            doc,
            rgba8_to_rgba16_exact(raw_base_rgba8),
            width,
            height,
            &assets,
        );
        if doc.canvas.has_geometry_transform() {
            for psd_layer in &mut psd_layers {
                let (cropped_rgba, _, _) = apply_canvas_crop_straighten(
                    std::mem::take(&mut psd_layer.rgba8),
                    width,
                    height,
                    &doc.canvas,
                );
                psd_layer.rgba8 = cropped_rgba;
                if let Some(mask) = psd_layer.mask_r8.as_ref() {
                    let (_, _, cropped_mask) =
                        apply_canvas_crop_straighten_r8(mask, width, height, &doc.canvas);
                    psd_layer.mask_r8 = Some(cropped_mask);
                }
            }
        }
        let merged_rgba8 = rgba16_slice_to_rgba8(&merged_rgba16);
        let merged_rgb8 = flatten_rgba8_to_rgb8(&merged_rgba8);
        Ok((out_w, out_h, psd_layers, merged_rgb8))
    }
}
