use super::blur::gaussian_blur_r8_in_place;
use super::canvas::{
    collect_layer_retouch_strokes, layer_has_sample_all_strokes, resample_canvas_to_layer_space,
    transform_layer_to_canvas,
};
use super::cpu_blend::{f32_to_u8, sample_bilinear_r8};
use super::layer_effects::apply_layer_effects;
use super::layer_hash::{hash_raster_layer_content, hash_sky_layer_content};
use super::liquify::apply_liquify_mesh;
use super::renderer::ComposeRenderer;
use super::retouch_strokes::apply_retouch_strokes_ex;
use super::selection::resample_r8_bilinear;
use super::shapes::{render_shape_layer, smoothstep};
use super::sky::render_sky_replacement_layer;
use super::smart_filters::apply_smart_filter;
use super::text::render_text_layer;
use rawr_core::{
    ComposeDocument, ComposeLayer, ComposeLayerKind, ComposeLayerMask, LayerTransform,
    SkyReplacementSpec,
};
use rayon::prelude::*;
use std::sync::Arc;

const LAYER_CACHE_MAX_ENTRIES: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct LayerRasterCacheKey {
    pub(super) layer_id: String,
    content_hash: u64,
    width: u32,
    height: u32,
}

pub(super) struct CachedLayerRaster {
    rgba8: Arc<Vec<u8>>,
    src_width: u32,
    src_height: u32,
    /// Optional sky harmonization metadata `(foreground_tint_rgb, foreground_match_strength)`.
    sky_meta: Option<([f32; 3], f32)>,
    last_used_seq: u64,
    /// Retains source `Arc<Vec<u8>>` handles while cached so `Arc::make_mut` allocates a new
    /// buffer (new pointer) on mutation and prevents allocator address reuse.
    _pinned_arcs: Vec<Arc<Vec<u8>>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct MaskCacheKey {
    pub(super) layer_id: String,
    mask_ptr: usize,
    mask_len: usize,
    feather_bits: u32,
    inverted: bool,
    width: u32,
    height: u32,
}

pub(super) struct CachedMaskEntry {
    _source_arc: Arc<Vec<u8>>,
    feathered: Arc<Vec<u8>>,
}

impl ComposeRenderer {
    fn insert_layer_cache(&mut self, key: LayerRasterCacheKey, mut entry: CachedLayerRaster) {
        self.cache_seq = self.cache_seq.wrapping_add(1);
        entry.last_used_seq = self.cache_seq;
        // Keep at most one cached entry per layer_id.
        self.layer_cache.retain(|k, _| k.layer_id != key.layer_id);
        if self.layer_cache.len() >= LAYER_CACHE_MAX_ENTRIES
            && let Some(oldest_key) = self
                .layer_cache
                .iter()
                .min_by_key(|(_, v)| v.last_used_seq)
                .map(|(k, _)| k.clone())
        {
            self.layer_cache.remove(&oldest_key);
        }
        self.layer_cache.insert(key, entry);
    }

    pub(super) fn get_or_prepare_sky_layer(
        &mut self,
        layer: &ComposeLayer,
        spec: &SkyReplacementSpec,
        width: u32,
        height: u32,
    ) -> (Arc<Vec<u8>>, [f32; 3], f32) {
        let content_hash = hash_sky_layer_content(layer, spec);
        let key = LayerRasterCacheKey {
            layer_id: layer.id.clone(),
            content_hash,
            width,
            height,
        };
        if let Some(entry) = self.layer_cache.get_mut(&key) {
            self.cache_seq = self.cache_seq.wrapping_add(1);
            entry.last_used_seq = self.cache_seq;
            self.layer_cache_hits = self.layer_cache_hits.saturating_add(1);
            let (tint, strength) = entry.sky_meta.unwrap_or(([1.0, 1.0, 1.0], 0.0));
            return (Arc::clone(&entry.rgba8), tint, strength);
        }

        let sky = render_sky_replacement_layer(spec, width, height, Some(&mut self.image_cache));
        let mut sky_rgba = sky.rgba8;
        for f in &layer.filters {
            apply_smart_filter(&mut sky_rgba, width, height, f);
        }
        if !layer.effects.is_empty() {
            let canvas_sky = if layer.transform.is_identity() {
                sky_rgba
            } else {
                transform_layer_to_canvas(&sky_rgba, width, height, width, height, &layer.transform)
            };
            sky_rgba = apply_layer_effects(
                &canvas_sky,
                width,
                height,
                &layer.effects,
                layer.fill_opacity,
            );
        }
        let arc = Arc::new(sky_rgba);
        self.insert_layer_cache(
            key,
            CachedLayerRaster {
                rgba8: Arc::clone(&arc),
                src_width: width,
                src_height: height,
                sky_meta: Some((sky.foreground_tint_rgb, sky.foreground_match_strength)),
                last_used_seq: 0,
                _pinned_arcs: Vec::new(),
            },
        );
        (arc, sky.foreground_tint_rgb, sky.foreground_match_strength)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn get_or_prepare_layer_raster(
        &mut self,
        doc: &ComposeDocument,
        layer: &ComposeLayer,
        raw_base_rgba8: &[u8],
        base_prepared: &[u8],
        acc_canvas: &[u8],
        width: u32,
        height: u32,
    ) -> (Arc<Vec<u8>>, u32, u32) {
        // Bypass cache when strokes sample all underlying layers (`acc_canvas` can change
        // whenever any layer below changes).
        if layer_has_sample_all_strokes(doc, layer) {
            let (mut src_rgba, sw, sh) = self.prepare_raster_layer_pixels(
                doc,
                layer,
                base_prepared,
                acc_canvas,
                width,
                height,
            );
            if !layer.effects.is_empty() {
                let canvas_rgba = if layer.transform.is_identity() && sw == width && sh == height {
                    src_rgba
                } else {
                    transform_layer_to_canvas(&src_rgba, sw, sh, width, height, &layer.transform)
                };
                src_rgba = apply_layer_effects(
                    &canvas_rgba,
                    width,
                    height,
                    &layer.effects,
                    layer.fill_opacity,
                );
                return (Arc::new(src_rgba), width, height);
            }
            return (Arc::new(src_rgba), sw, sh);
        }

        let (content_hash, pinned_arcs) =
            hash_raster_layer_content(doc, layer, raw_base_rgba8, self.base_revision);
        let key = LayerRasterCacheKey {
            layer_id: layer.id.clone(),
            content_hash,
            width,
            height,
        };
        if let Some(entry) = self.layer_cache.get_mut(&key) {
            self.cache_seq = self.cache_seq.wrapping_add(1);
            entry.last_used_seq = self.cache_seq;
            self.layer_cache_hits = self.layer_cache_hits.saturating_add(1);
            return (Arc::clone(&entry.rgba8), entry.src_width, entry.src_height);
        }

        let (mut src_rgba, mut sw, mut sh) =
            self.prepare_raster_layer_pixels(doc, layer, base_prepared, acc_canvas, width, height);
        if !layer.effects.is_empty() {
            let canvas_rgba = if layer.transform.is_identity() && sw == width && sh == height {
                src_rgba
            } else {
                transform_layer_to_canvas(&src_rgba, sw, sh, width, height, &layer.transform)
            };
            src_rgba = apply_layer_effects(
                &canvas_rgba,
                width,
                height,
                &layer.effects,
                layer.fill_opacity,
            );
            sw = width;
            sh = height;
        }
        let arc = Arc::new(src_rgba);
        self.insert_layer_cache(
            key,
            CachedLayerRaster {
                rgba8: Arc::clone(&arc),
                src_width: sw,
                src_height: sh,
                sky_meta: None,
                last_used_seq: 0,
                _pinned_arcs: pinned_arcs,
            },
        );
        (arc, sw, sh)
    }

    pub(super) fn prepare_layer_mask_cached(
        &mut self,
        layer_id: &str,
        mask: Option<&ComposeLayerMask>,
    ) -> Option<(Arc<Vec<u8>>, u32, u32, bool)> {
        let Some(m) = mask else {
            self.mask_cache.retain(|k, _| k.layer_id != layer_id);
            return None;
        };
        let expected = (m.width as usize).saturating_mul(m.height as usize);
        if m.width == 0 || m.height == 0 || m.alpha_r8.len() != expected {
            self.mask_cache.retain(|k, _| k.layer_id != layer_id);
            return None;
        }
        if !m.feather_px.is_finite() || m.feather_px <= 0.25 {
            self.mask_cache.retain(|k, _| k.layer_id != layer_id);
            return Some((Arc::clone(&m.alpha_r8), m.width, m.height, m.inverted));
        }

        let feather_bits = if m.feather_px == 0.0 {
            0u32
        } else {
            m.feather_px.to_bits()
        };
        let key = MaskCacheKey {
            layer_id: layer_id.to_owned(),
            mask_ptr: Arc::as_ptr(&m.alpha_r8) as usize,
            mask_len: m.alpha_r8.len(),
            feather_bits,
            inverted: m.inverted,
            width: m.width,
            height: m.height,
        };
        if let Some(entry) = self.mask_cache.get(&key) {
            self.mask_cache_hits = self.mask_cache_hits.saturating_add(1);
            return Some((Arc::clone(&entry.feathered), m.width, m.height, m.inverted));
        }

        let mut buf = (*m.alpha_r8).clone();
        gaussian_blur_r8_in_place(&mut buf, m.width, m.height, m.feather_px);
        let feathered = Arc::new(buf);
        self.mask_cache.retain(|k, _| k.layer_id != layer_id);
        self.mask_cache.insert(
            key,
            CachedMaskEntry {
                _source_arc: Arc::clone(&m.alpha_r8),
                feathered: Arc::clone(&feathered),
            },
        );
        Some((feathered, m.width, m.height, m.inverted))
    }

    pub(super) fn prepare_full_canvas_mask_cached(
        &mut self,
        layer_id: &str,
        mask: Option<&ComposeLayerMask>,
        width: u32,
        height: u32,
    ) -> (Option<Vec<u8>>, bool) {
        let Some((buf, mw, mh, inv)) = self.prepare_layer_mask_cached(layer_id, mask) else {
            return (None, false);
        };
        let full = if mw == width && mh == height {
            (*buf).clone()
        } else {
            resample_r8_bilinear(&buf, mw, mh, width, height)
        };
        (Some(full), inv)
    }

    pub(super) fn prepare_full_canvas_mask_linked_cached(
        &mut self,
        layer_id: &str,
        mask: Option<&ComposeLayerMask>,
        width: u32,
        height: u32,
        mask_linked: bool,
        transform: &LayerTransform,
    ) -> (Option<Vec<u8>>, bool) {
        let Some((buf, mw, mh, inv)) = self.prepare_layer_mask_cached(layer_id, mask) else {
            return (None, false);
        };
        if !mask_linked || transform.is_identity() {
            let full = if mw == width && mh == height {
                (*buf).clone()
            } else {
                resample_r8_bilinear(&buf, mw, mh, width, height)
            };
            return (Some(full), inv);
        }
        let w = width as usize;
        let h = height as usize;
        let mut out = vec![0u8; w * h];
        out.par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, row)| {
                let dv = (y as f32 + 0.5) / height as f32;
                for (x, dst) in row.iter_mut().enumerate() {
                    let du = (x as f32 + 0.5) / width as f32;
                    let [su, sv] = transform.inverse_map_uv([du, dv]);
                    if (0.0..=1.0).contains(&su) && (0.0..=1.0).contains(&sv) {
                        *dst = f32_to_u8(sample_bilinear_r8(&buf, mw, mh, su, sv));
                    }
                }
            });
        (Some(out), inv)
    }

    pub(super) fn prepare_sky_mask_cached(
        &mut self,
        layer_id: &str,
        mask: Option<&ComposeLayerMask>,
        spec: &SkyReplacementSpec,
        width: u32,
        height: u32,
    ) -> (Vec<u8>, bool) {
        let min_dim = width.min(height) as f32;
        let fade_sigma = spec.edge_fade.clamp(0.0, 1.0) * (min_dim * 0.035).clamp(0.0, 24.0);
        if let (Some(mut full), inv) =
            self.prepare_full_canvas_mask_cached(layer_id, mask, width, height)
        {
            if fade_sigma > 0.25 {
                gaussian_blur_r8_in_place(&mut full, width, height, fade_sigma);
            }
            return (full, inv);
        }

        // Default procedural horizon sky mask when no explicit AI mask is attached.
        let w = width as usize;
        let h = height as usize;
        let horizon = (0.55 + spec.horizon_shift_uv).clamp(0.1, 0.92);
        let band = (0.04 + spec.edge_fade.clamp(0.0, 1.0) * 0.28).max(0.02);
        let mut out = vec![0u8; w * h];
        for y in 0..h {
            let v = (y as f32 + 0.5) / height as f32;
            let alpha = smoothstep(horizon + band * 0.5, horizon - band * 0.5, v);
            let a_u8 = f32_to_u8(alpha);
            out[y * w..(y + 1) * w].fill(a_u8);
        }
        (out, false)
    }

    fn prepare_raster_layer_pixels(
        &mut self,
        doc: &ComposeDocument,
        layer: &ComposeLayer,
        base_prepared: &[u8],
        acc_canvas: &[u8],
        width: u32,
        height: u32,
    ) -> (Vec<u8>, u32, u32) {
        let (mut src_rgba, sw, sh) =
            self.materialize_layer_source(&layer.kind, base_prepared, width, height);

        // Per-layer non-destructive Liquify warp on SmartRawBase, ImageFile, and PixelLayer.
        if matches!(
            layer.kind,
            ComposeLayerKind::SmartRawBase
                | ComposeLayerKind::ImageFile { .. }
                | ComposeLayerKind::PixelLayer { .. }
        ) && let Some(mesh) = layer.liquify.as_ref()
            && !mesh.is_identity()
        {
            src_rgba = apply_liquify_mesh(&src_rgba, sw, sh, mesh);
        }

        // Per-layer non-destructive Retouch strokes (routed by target_layer_id, inverse-mapped
        // through layer.transform so strokes and per-stroke selection masks align pixel-accurately
        // on transformed layers!).
        let strokes = collect_layer_retouch_strokes(doc, layer, sw, sh);
        if !strokes.is_empty() {
            let needs_all = strokes.iter().any(|s| s.sample_all_layers);
            let sample_owned = if needs_all {
                if sw == width && sh == height && layer.transform.is_identity() {
                    None
                } else {
                    Some(resample_canvas_to_layer_space(
                        acc_canvas,
                        width,
                        height,
                        sw,
                        sh,
                        &layer.transform,
                    ))
                }
            } else {
                None
            };
            let sample_ref = if needs_all {
                sample_owned.as_deref().or(Some(acc_canvas))
            } else {
                None
            };
            apply_retouch_strokes_ex(&mut src_rgba, sw, sh, &strokes, sample_ref, None);
        }

        for f in &layer.filters {
            apply_smart_filter(&mut src_rgba, sw, sh, f);
        }
        (src_rgba, sw, sh)
    }

    fn materialize_layer_source(
        &mut self,
        kind: &ComposeLayerKind,
        base_prepared: &[u8],
        width: u32,
        height: u32,
    ) -> (Vec<u8>, u32, u32) {
        let w = width as usize;
        let h = height as usize;
        match kind {
            ComposeLayerKind::SmartRawBase => (base_prepared.to_vec(), width, height),
            ComposeLayerKind::ImageFile { path } => {
                if let Some(img) = self.image_cache.get_or_load(path) {
                    (img.rgba8.clone(), img.width, img.height)
                } else {
                    (vec![0u8; w * h * 4], width, height)
                }
            }
            ComposeLayerKind::PixelLayer {
                width: pw,
                height: ph,
                rgba8,
            } => {
                if super::assets::valid_pixel_layer(*pw, *ph, rgba8.len()) {
                    ((**rgba8).clone(), *pw, *ph)
                } else {
                    (vec![0u8; w * h * 4], width, height)
                }
            }
            ComposeLayerKind::SolidFill { color_rgba } => {
                let px = [
                    f32_to_u8(color_rgba[0]),
                    f32_to_u8(color_rgba[1]),
                    f32_to_u8(color_rgba[2]),
                    f32_to_u8(color_rgba[3]),
                ];
                let mut buf = vec![0u8; w * h * 4];
                for chunk in buf.as_chunks_mut::<4>().0 {
                    chunk.copy_from_slice(&px);
                }
                (buf, width, height)
            }
            ComposeLayerKind::GradientFill {
                start_rgba,
                end_rgba,
                start_uv,
                end_uv,
                radial,
            } => {
                let mut buf = vec![0u8; w * h * 4];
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
                            let t = if *radial {
                                (((u - start_uv[0]).powi(2) + (v - start_uv[1]).powi(2)).sqrt()
                                    / len)
                                    .clamp(0.0, 1.0)
                            } else {
                                (((u - start_uv[0]) * dx + (v - start_uv[1]) * dy) / len_sq)
                                    .clamp(0.0, 1.0)
                            };
                            let px = x * 4;
                            for c in 0..4 {
                                let val = start_rgba[c] + (end_rgba[c] - start_rgba[c]) * t;
                                row[px + c] = f32_to_u8(val);
                            }
                        }
                    });
                (buf, width, height)
            }
            ComposeLayerKind::Text(spec) => (render_text_layer(spec, width, height), width, height),
            ComposeLayerKind::Shape {
                kind,
                fill_rgba,
                stroke_rgba,
                stroke_width_px,
            } => (
                render_shape_layer(
                    kind,
                    *fill_rgba,
                    *stroke_rgba,
                    *stroke_width_px,
                    width,
                    height,
                ),
                width,
                height,
            ),
            ComposeLayerKind::Adjustment(_)
            | ComposeLayerKind::SkyReplacement(_)
            | ComposeLayerKind::Group { .. } => (vec![0u8; w * h * 4], width, height),
        }
    }
}
