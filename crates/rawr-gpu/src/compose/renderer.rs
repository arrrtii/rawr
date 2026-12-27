use super::BlendLayerOptions;
use super::canvas::{apply_canvas_crop_straighten, flatten_rgba8_to_rgb8, prepare_raw_base_buffer};
use super::cpu_blend::blend_layer_cpu_ex;
use super::gpu_blender::ComposeGpuBlender;
use super::image_cache::ImageLayerCache;
use super::layer_cache::{CachedLayerRaster, CachedMaskEntry, LayerRasterCacheKey, MaskCacheKey};
use crate::GpuError;
use egui_wgpu::wgpu;
use rawr_core::{BlendMode, ComposeDocument, ComposeLayerKind};
use std::collections::{HashMap, HashSet};

// ============================================================================
// Full Document Compositor & Multi-Layer PSD Extractor
// ============================================================================

/// Final flattened output returned by [`ComposeRenderer::render_document`].
#[derive(Debug, Clone)]
pub struct ComposeRenderOutput {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
    pub merged_rgb8: Vec<u8>,
}

/// Extracted per-layer pixel & mask buffers ready for `rawr_export::encode_psd_multilayer_rgba8`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComposePsdLayer {
    pub name: String,
    pub visible: bool,
    pub opacity: u8,
    pub fill_opacity: u8,
    pub clipping: bool,
    pub blend_mode_key: [u8; 4],
    pub rgba8: Vec<u8>,
    pub mask_r8: Option<Vec<u8>>,
    pub mask_inverted: bool,
}

/// Full non-destructive layer compositor combining lazy GPU ping-pong blending, layer groups,
/// clipping-group isolation, layer effects, Blend-If, smart filters, per-layer liquify,
/// per-layer pixel retouch, sky replacement, Unicode typography, vector paths, canvas crop,
/// and multi-layer PSD extraction.
#[derive(Default)]
pub struct ComposeRenderer {
    gpu_blender: ComposeGpuBlender,
    gpu_readback_failed: bool,
    #[cfg(test)]
    pub(super) force_readback_failure_for_test: bool,
    pub(super) image_cache: ImageLayerCache,
    pub(super) layer_cache: HashMap<LayerRasterCacheKey, CachedLayerRaster>,
    pub(super) mask_cache: HashMap<MaskCacheKey, CachedMaskEntry>,
    pub(super) base_revision: u64,
    pub(super) cache_seq: u64,
    pub(super) layer_cache_hits: u64,
    pub(super) mask_cache_hits: u64,
}

impl ComposeRenderer {
    /// Creates a new compositor with 0 bytes of GPU VRAM allocated.
    pub fn new() -> Self {
        Self::default()
    }

    /// Lazily initializes GPU compositing resources when entering `Compose`.
    pub fn ensure_gpu_initialized(&mut self, device: &wgpu::Device) {
        self.gpu_blender.ensure_gpu_initialized(device);
    }

    /// Frees all GPU compositing pipelines, textures, and cached per-layer raster buffers immediately.
    pub fn release_gpu(&mut self) {
        self.gpu_blender.release_gpu();
        self.layer_cache.clear();
        self.mask_cache.clear();
    }

    /// Returns `true` if GPU compositing pipelines are currently allocated.
    pub fn is_gpu_initialized(&self) -> bool {
        self.gpu_blender.is_gpu_initialized()
    }

    /// Clears the bounded external image layer cache and per-layer raster/mask caches.
    pub fn clear_image_cache(&mut self) {
        self.image_cache.clear();
        self.layer_cache.clear();
        self.mask_cache.clear();
    }

    /// Cumulative number of per-layer raster cache hits across renders.
    pub fn layer_cache_hits(&self) -> u64 {
        self.layer_cache_hits
    }

    /// Cumulative number of feathered mask cache hits across renders.
    pub fn mask_cache_hits(&self) -> u64 {
        self.mask_cache_hits
    }

    /// Sets the caller-managed revision counter for the `raw_base_rgba8` buffer.
    ///
    /// Included in the `SmartRawBase` cache key so localized in-place edits to the base
    /// image immediately invalidate cached rasters without relying solely on sparse byte
    /// fingerprinting.
    pub fn set_base_revision(&mut self, revision: u64) {
        self.base_revision = revision;
    }

    /// Returns the currently configured `SmartRawBase` input revision counter.
    pub fn base_revision(&self) -> u64 {
        self.base_revision
    }

    /// Increments the `SmartRawBase` input revision counter and returns the new revision.
    pub fn bump_base_revision(&mut self) -> u64 {
        self.base_revision = self.base_revision.wrapping_add(1);
        self.base_revision
    }

    pub(super) fn prune_caches_to_doc(&mut self, doc: &ComposeDocument) {
        let active_ids: HashSet<&str> = doc.layers.iter().map(|l| l.id.as_str()).collect();
        self.layer_cache
            .retain(|k, _| active_ids.contains(k.layer_id.as_str()));
        self.mask_cache
            .retain(|k, _| active_ids.contains(k.layer_id.as_str()));
    }

    /// Renders a [`ComposeDocument`] bottom-to-top over `raw_base_rgba8`, populating both
    /// `rgba8` and flattened `merged_rgb8`.
    ///
    /// Uses [`ComposeGpuBlender`] ping-pong textures when `gpu` is `Some` (keeping consecutive
    /// raster layers on GPU with a single final readback), and the bit-consistent CPU blender when
    /// `gpu` is `None`.
    pub fn render_document(
        &mut self,
        doc: &ComposeDocument,
        raw_base_rgba8: &[u8],
        width: u32,
        height: u32,
        gpu: Option<(&wgpu::Device, &wgpu::Queue)>,
    ) -> ComposeRenderOutput {
        self.render_document_internal(doc, raw_base_rgba8, width, height, gpu, true, true)
    }

    /// Renders a [`ComposeDocument`] bottom-to-top over `raw_base_rgba8` and skips building
    /// `merged_rgb8` (`merged_rgb8: Vec::new()`), saving a full-resolution RGB8 allocation and
    /// conversion pass for callers that consume `rgba8` directly (viewport preview, RGBA export).
    pub fn render_document_rgba8(
        &mut self,
        doc: &ComposeDocument,
        raw_base_rgba8: &[u8],
        width: u32,
        height: u32,
        gpu: Option<(&wgpu::Device, &wgpu::Queue)>,
    ) -> ComposeRenderOutput {
        self.render_document_internal(doc, raw_base_rgba8, width, height, gpu, true, false)
    }

    /// Renders a [`ComposeDocument`] bottom-to-top in uncropped base-image coordinates
    /// (treating `doc.canvas` as identity so Content-Aware Fill and interactive Crop see the exact
    /// uncropped base-space composite), populating both `rgba8` and `merged_rgb8`.
    pub fn render_document_uncropped(
        &mut self,
        doc: &ComposeDocument,
        raw_base_rgba8: &[u8],
        width: u32,
        height: u32,
        gpu: Option<(&wgpu::Device, &wgpu::Queue)>,
    ) -> ComposeRenderOutput {
        self.render_document_internal(doc, raw_base_rgba8, width, height, gpu, false, true)
    }

    /// Strict full-fidelity native 16-bit Compose render for final exports.
    ///
    /// Validates every visible 3D LUT adjustment, `ImageFile` layer, and custom sky image
    /// before rendering so missing external assets fail explicitly rather than silently
    /// dropping content, then renders the full Compose layer stack natively in 16-bit
    /// (`u16` / `f32`) without ever quantizing the 16-bit base through an 8-bit round-trip.
    pub fn try_render_document_rgba16_srgb(
        &mut self,
        doc: &ComposeDocument,
        raw_base_rgba16: Vec<u16>,
        width: u32,
        height: u32,
        _gpu: Option<(&wgpu::Device, &wgpu::Queue)>,
    ) -> Result<(u32, u32, Vec<u16>), GpuError> {
        self.render_document_rgba16_impl(doc, raw_base_rgba16, width, height, true)
    }

    /// Renders a [`ComposeDocument`] onto a 16-bit sRGB RGBA base natively in 16-bit precision.
    pub fn render_document_rgba16_srgb(
        &mut self,
        doc: &ComposeDocument,
        raw_base_rgba16: Vec<u16>,
        width: u32,
        height: u32,
        _gpu: Option<(&wgpu::Device, &wgpu::Queue)>,
    ) -> (u32, u32, Vec<u16>) {
        match self.render_document_rgba16_impl(doc, raw_base_rgba16, width, height, false) {
            Ok(out) => out,
            Err(_) => (width, height, Vec::new()),
        }
    }

    /// Renders a [`ComposeDocument`] bottom-to-top in uncropped base-image coordinates while
    /// skipping `merged_rgb8` (`merged_rgb8: Vec::new()`).
    pub fn render_document_uncropped_rgba8(
        &mut self,
        doc: &ComposeDocument,
        raw_base_rgba8: &[u8],
        width: u32,
        height: u32,
        gpu: Option<(&wgpu::Device, &wgpu::Queue)>,
    ) -> ComposeRenderOutput {
        self.render_document_internal(doc, raw_base_rgba8, width, height, gpu, false, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_document_internal(
        &mut self,
        doc: &ComposeDocument,
        raw_base_rgba8: &[u8],
        width: u32,
        height: u32,
        gpu: Option<(&wgpu::Device, &wgpu::Queue)>,
        apply_canvas: bool,
        build_merged_rgb8: bool,
    ) -> ComposeRenderOutput {
        if width == 0 || height == 0 {
            return ComposeRenderOutput {
                width,
                height,
                rgba8: Vec::new(),
                merged_rgb8: Vec::new(),
            };
        }

        self.prune_caches_to_doc(doc);
        let base_prepared = prepare_raw_base_buffer(doc, raw_base_rgba8, width, height);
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

        let mut acc = Vec::new();
        let mut gpu_resident = false;
        let mut acc_is_empty = true;
        self.gpu_readback_failed = false;

        self.render_siblings(
            doc,
            &top_level,
            &group_ids,
            &mut acc,
            &mut gpu_resident,
            &mut acc_is_empty,
            raw_base_rgba8,
            base_prepared.as_ref(),
            width,
            height,
            gpu,
            0,
        );
        self.flush_gpu_to_cpu(&mut acc, &mut gpu_resident, width, height, gpu);

        // If any GPU readback failed while the authoritative canvas lived on GPU,
        // `acc` could be empty or stale; restart cleanly from base pixels on CPU so
        // rendered layers are never silently lost.
        if gpu.is_some() && self.gpu_readback_failed {
            tracing::warn!(
                width,
                height,
                "Compose GPU readback failed; re-rendering full document cleanly on CPU"
            );
            self.gpu_readback_failed = false;
            acc.clear();
            gpu_resident = false;
            acc_is_empty = true;
            self.render_siblings(
                doc,
                &top_level,
                &group_ids,
                &mut acc,
                &mut gpu_resident,
                &mut acc_is_empty,
                raw_base_rgba8,
                base_prepared.as_ref(),
                width,
                height,
                None,
                0,
            );
            ensure_acc_allocated(&mut acc, width, height);
        }

        let (final_rgba, out_w, out_h) = if apply_canvas {
            apply_canvas_crop_straighten(acc, width, height, &doc.canvas)
        } else {
            (acc, width, height)
        };
        let merged_rgb8 = if build_merged_rgb8 {
            flatten_rgba8_to_rgb8(&final_rgba)
        } else {
            Vec::new()
        };
        ComposeRenderOutput {
            width: out_w,
            height: out_h,
            rgba8: final_rgba,
            merged_rgb8,
        }
    }

    pub(super) fn flush_gpu_to_cpu(
        &mut self,
        acc: &mut Vec<u8>,
        gpu_resident: &mut bool,
        width: u32,
        height: u32,
        gpu: Option<(&wgpu::Device, &wgpu::Queue)>,
    ) {
        if *gpu_resident {
            #[cfg(test)]
            let injected_fail = self.force_readback_failure_for_test;
            #[cfg(not(test))]
            let injected_fail = false;

            if injected_fail {
                self.gpu_readback_failed = true;
            } else if let Some((device, queue)) = gpu {
                match self.gpu_blender.readback_canvas_gpu(device, queue) {
                    Ok(readback) => *acc = readback,
                    Err(err) => {
                        tracing::warn!("Compose GPU canvas readback failed: {err}");
                        self.gpu_readback_failed = true;
                    }
                }
            } else {
                self.gpu_readback_failed = true;
            }
            *gpu_resident = false;
        }
        ensure_acc_allocated(acc, width, height);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn blend_onto_acc(
        &mut self,
        acc: &mut Vec<u8>,
        gpu_resident: &mut bool,
        acc_is_empty: &mut bool,
        width: u32,
        height: u32,
        src_rgba8: &[u8],
        src_width: u32,
        src_height: u32,
        opts: &BlendLayerOptions<'_>,
        gpu: Option<(&wgpu::Device, &wgpu::Queue)>,
    ) {
        // Direct Layer 0 seed onto an all-zero canvas: upload straight into GPU `ping_tex`
        // (or copy directly into `acc` on CPU) instead of uploading zeros + running a redundant
        // blend shader pass.
        let can_direct_seed = *acc_is_empty
            && !*gpu_resident
            && src_width == width
            && src_height == height
            && opts.blend_mode == BlendMode::Normal
            && (opts.opacity - 1.0).abs() <= 1e-6
            && (opts.fill_opacity - 1.0).abs() <= 1e-6
            && opts.transform.is_identity()
            && opts.mask.is_none()
            && opts.blend_if.is_identity()
            && !opts.clip_to_below;

        if can_direct_seed {
            if let Some((device, queue)) = gpu
                && self
                    .gpu_blender
                    .upload_canvas_gpu(device, queue, src_rgba8, width, height)
                    .is_ok()
            {
                *gpu_resident = true;
                *acc_is_empty = false;
                return;
            }
            acc.resize(src_rgba8.len(), 0);
            acc.copy_from_slice(src_rgba8);
            *acc_is_empty = false;
            return;
        }

        if let Some((device, queue)) = gpu {
            let uploaded = if *gpu_resident {
                Ok(())
            } else {
                ensure_acc_allocated(acc, width, height);
                self.gpu_blender
                    .upload_canvas_gpu(device, queue, acc, width, height)
            };
            if uploaded.is_ok()
                && self
                    .gpu_blender
                    .dispatch_blend_ping_pong(device, queue, src_rgba8, src_width, src_height, opts)
                    .is_ok()
            {
                *gpu_resident = true;
                *acc_is_empty = false;
                return;
            }
            // Fallback to CPU cleanly if GPU dispatch failed.
            self.flush_gpu_to_cpu(acc, gpu_resident, width, height, gpu);
        }
        ensure_acc_allocated(acc, width, height);
        *acc = blend_layer_cpu_ex(acc, width, height, src_rgba8, src_width, src_height, opts);
        *acc_is_empty = false;
    }
}

#[inline]
pub(super) fn ensure_acc_allocated(acc: &mut Vec<u8>, width: u32, height: u32) {
    let expected = (width as usize).saturating_mul(height as usize) * 4;
    if acc.len() != expected {
        acc.clear();
        acc.resize(expected, 0);
    }
}
