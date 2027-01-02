use super::RawrApp;
use super::color_proof::{decoded_image_to_rgba16_srgb, load_matrix};
use super::develop_presets_optics::preview_recipe;
use super::types::{
    AI_MASK_DIM, ActiveWorkerGuard, AiCacheLayerKind, AiCacheLoadOutcome, DecodedPhotoBundle,
    PendingAiCacheLoad,
};
use crate::i18n::tr;
use crate::library_view::WorkspaceMode;
use egui::Context;
use rawr_ai::ModelManager;
use rawr_catalog::{SidecarPersistError, load_sidecar_checked};
use rawr_color::Lut3D;
use rawr_core::SidecarDocument;
use rawr_decode::{DecodeChain, DecodedImage, generate_synthetic_bayer_raw};
use rawr_gpu::{HeadlessGpu, OverlayOptions, RawrGpuPipeline, ViewportProxyMode};
use rawr_optics::LensDatabase;
use rawr_platform::AppPaths;
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};

/// Own the requested frame until the detector worker can read it, even if the
/// viewport has already switched photos or restored a selection overlay.
pub(super) struct MaskInput {
    snapshot: Option<rawr_gpu::MaskReadback>,
    decoded: Option<Arc<DecodedImage>>,
}

impl MaskInput {
    /// Selection coverage only exists in the GPU capture. A decoded photo
    /// would substitute an opaque rectangle if the readback failed.
    pub(super) fn coverage(snapshot: rawr_gpu::MaskReadback) -> Self {
        Self {
            snapshot: Some(snapshot),
            decoded: None,
        }
    }

    pub(super) fn finish(self) -> Option<(u32, u32, Vec<u16>)> {
        self.snapshot
            .and_then(rawr_gpu::MaskReadback::finish)
            .or_else(|| decoded_image_to_rgba16_srgb(self.decoded.as_deref()?))
    }
}

impl RawrApp {
    pub(super) fn ensure_decode(&mut self, ctx: &Context) {
        if !matches!(self.mode, WorkspaceMode::Develop | WorkspaceMode::Compose)
            || self.decoded.is_some()
            || self.pending.is_some()
        {
            return;
        }
        let Some(path) = self.selected.clone() else {
            return;
        };
        let is_video = self
            .entries
            .iter()
            .find(|e| e.path == path)
            .or_else(|| self.all.iter().find(|e| e.path == path))
            .is_some_and(|e| e.is_video);
        if is_video {
            return;
        }
        if let Some(img) = self.catalog.prefetcher().get(&path) {
            self.accept_decoded_source(img, None, false, false, ctx);
        } else {
            let (decode_target, is_proxy) = match self.catalog.resolve_editable_path(&path) {
                Some((resolved, true)) => {
                    self.status_banner = Some(tr("Editing offline Smart Preview").into());
                    (resolved, true)
                }
                Some((resolved, false)) => (resolved, false),
                None => (path, false),
            };
            self.decode(Some(decode_target), is_proxy, ctx);
        }
    }

    pub(super) fn test_raw(&mut self, ctx: &Context) {
        if !self.set_active_photo_with_selection(None, std::collections::HashSet::new(), ctx) {
            return;
        }
        self.clear_active_preset();
        self.mode = WorkspaceMode::Develop;
        self.decode(None, false, ctx);
    }

    fn decode(&mut self, path: Option<PathBuf>, is_proxy: bool, ctx: &Context) {
        let (tx, rx) = mpsc::channel();
        self.pending = Some((self.photo_session_id, rx));
        let ai_specs = self.enabled_ai_layer_specs();
        let ctx = ctx.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        rayon::spawn(move || {
            let _worker_guard = worker_guard;
            let result = match path {
                Some(p) => DecodeChain::new()
                    .decode_path(&p)
                    .map_err(|e| e.to_string()),
                None => Ok(generate_synthetic_bayer_raw(3000, 2000)),
            };
            let bundle = result.map(|img| {
                let raw_image = Arc::new(img);
                let active_ai_layer = load_first_ai_layer_from_specs(&ai_specs);
                DecodedPhotoBundle {
                    raw_image,
                    active_ai_layer,
                    is_proxy,
                }
            });
            let _ = tx.send(bundle);
            ctx.request_repaint();
        });
    }

    pub(super) fn open_in_memory_develop(&mut self, image: Arc<DecodedImage>) {
        if !self.flush_active_photo_edits_before_transition() {
            return;
        }
        self.compose.clear_session_buffers();
        self.commit();
        self.speed_edit.reset_active();
        self.tat_sample_cache = None;
        self.tat_drag_rgb = None;
        self.mode = WorkspaceMode::Develop;
        self.cancel_active_photo_async_jobs();
        self.raw_original_decoded = None;
        self.raw_original_is_proxy = false;
        self.lens_blur_depth = None;
        self.develop_state.has_lens_blur_depth = false;
        self.error = None;
        self.selected = None;
        self.sidecar = SidecarDocument::default();
        self.canvas.reset();
        self.active_object_prompt_mask_id = None;
        self.queued_object_prompt = None;
        self.develop_state.new_snapshot_name.clear();
        self.reset_version();
        self.accept_image(image);
    }

    pub(super) fn prepare_mask_input(&mut self, max_edge: u32) -> Option<MaskInput> {
        let decoded = self.decoded.clone()?;
        let snapshot = self.with_developed_frame(|p, device, queue| {
            p.begin_mask_readback(device, queue, max_edge)
        });
        Some(MaskInput {
            snapshot,
            decoded: Some(decoded),
        })
    }

    pub(super) fn with_developed_frame<T>(
        &mut self,
        read: impl FnOnce(
            &RawrGpuPipeline,
            &rawr_gpu::wgpu::Device,
            &rawr_gpu::wgpu::Queue,
        ) -> Option<T>,
    ) -> Option<T> {
        if let Some(rs) = &self.render_state {
            let mut renderer = rs.renderer.write();
            if let Some(p) = renderer.callback_resources.get_mut::<RawrGpuPipeline>() {
                if (self.gpu_dirty || self.overlays != OverlayOptions::default())
                    && self.decoded.is_some()
                {
                    p.update_develop(
                        &rs.device,
                        &rs.queue,
                        &self.recipe,
                        OverlayOptions::default(),
                    );
                    // Compose consumes the clean frame. Restoring viewport overlays
                    // here would invalidate the base and every live link each frame.
                    self.gpu_dirty = self.mode != WorkspaceMode::Compose;
                }
                return read(p, &rs.device, &rs.queue);
            }
        }
        None
    }

    pub(super) fn readback_or_fallback_rgba16(&mut self) -> Option<(u32, u32, Vec<u16>)> {
        self.with_developed_frame(RawrGpuPipeline::readback_after_rgba16_srgb)
            .or_else(|| {
                self.decoded
                    .as_deref()
                    .and_then(decoded_image_to_rgba16_srgb)
            })
    }

    #[cfg(test)]
    pub(super) fn save_ai_layer_cache(&self, kind: &str, img: &DecodedImage) -> Option<String> {
        save_ai_layer_cache_to_dir(&self.ai_cache_dir, self.selected.as_deref(), kind, img)
            .ok()
            .flatten()
    }

    /// Resolves the highest-priority enabled non-destructive AI layer (`super_res` -> `remove`
    /// -> `denoise` -> original decoded base), reusing `preloaded` when its kind wins to avoid
    /// reading the same `.rawrai` cache file twice from disk.
    fn resolve_active_ai_decoded_with_preloaded(
        &self,
        preloaded: Option<(&str, Arc<DecodedImage>)>,
    ) -> Option<Arc<DecodedImage>> {
        let layers: [(&str, bool, Option<&str>, &str); 3] = [
            (
                "super_res",
                self.sidecar.ai_enhance.super_res_enabled,
                self.sidecar.ai_enhance.super_res_cache_file.as_deref(),
                "AI Super-Res 2x",
            ),
            (
                "remove",
                self.sidecar.ai_enhance.remove_enabled,
                self.sidecar.ai_enhance.remove_cache_file.as_deref(),
                "AI Remove",
            ),
            (
                "denoise",
                self.sidecar.ai_enhance.denoise_enabled,
                self.sidecar.ai_enhance.denoise_cache_file.as_deref(),
                "AI Denoise",
            ),
        ];
        let Some(media_path) = self.selected.as_deref() else {
            return self.raw_original_decoded.clone();
        };
        for (kind, enabled, file_opt, label) in layers {
            if enabled && let Some(fname) = file_opt {
                if let Some((pre_kind, ref pre_img)) = preloaded
                    && pre_kind == kind
                {
                    return Some(Arc::clone(pre_img));
                }
                let cache_path = match rawr_ai::resolve_owned_ai_cache_path(
                    &self.ai_cache_dir,
                    media_path,
                    kind,
                    fname,
                ) {
                    Ok(p) => p,
                    Err(e) => {
                        tracing::warn!("Ignoring untrusted {label} cache reference '{fname}': {e}");
                        continue;
                    }
                };
                match rawr_ai::load_enhanced_image_cache(&cache_path) {
                    Ok(cached_img) => return Some(Arc::new(cached_img)),
                    Err(e) => {
                        tracing::warn!(
                            "Could not load cached {label} layer {}: {e}",
                            cache_path.display()
                        );
                    }
                }
            }
        }
        self.raw_original_decoded.clone()
    }

    pub(super) fn validated_ai_cache_paths_for_sidecar(
        sidecar: &SidecarDocument,
        media_path: Option<&Path>,
        ai_cache_dir: &Path,
    ) -> Result<Vec<PathBuf>, String> {
        let layers: [(&str, bool, Option<&str>); 3] = [
            (
                "super_res",
                sidecar.ai_enhance.super_res_enabled,
                sidecar.ai_enhance.super_res_cache_file.as_deref(),
            ),
            (
                "remove",
                sidecar.ai_enhance.remove_enabled,
                sidecar.ai_enhance.remove_cache_file.as_deref(),
            ),
            (
                "denoise",
                sidecar.ai_enhance.denoise_enabled,
                sidecar.ai_enhance.denoise_cache_file.as_deref(),
            ),
        ];
        let mut out = Vec::new();
        for (kind, enabled, file_opt) in layers {
            if !enabled {
                continue;
            }
            let Some(fname) = file_opt else {
                return Err(format!(
                    "AI {kind} layer is enabled in sidecar, but its cache filename is missing"
                ));
            };
            let Some(media_path) = media_path else {
                return Err(format!(
                    "Enabled AI {kind} cache reference '{fname}' requires an associated source photo path"
                ));
            };
            let path = rawr_ai::resolve_owned_ai_cache_path(ai_cache_dir, media_path, kind, fname)
                .map_err(|e| format!("Invalid AI {kind} cache reference '{fname}': {e}"))?;
            if !std::fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_file()) {
                return Err(format!(
                    "Enabled AI {kind} cache '{}' is missing or not a regular file",
                    path.display()
                ));
            }
            out.push(path);
        }
        Ok(out)
    }

    pub(super) fn enabled_ai_layer_specs(&self) -> Vec<(&'static str, PathBuf)> {
        let Some(media_path) = self.selected.as_deref() else {
            return Vec::new();
        };
        let layers: [(&'static str, bool, Option<&str>); 3] = [
            (
                "super_res",
                self.sidecar.ai_enhance.super_res_enabled,
                self.sidecar.ai_enhance.super_res_cache_file.as_deref(),
            ),
            (
                "remove",
                self.sidecar.ai_enhance.remove_enabled,
                self.sidecar.ai_enhance.remove_cache_file.as_deref(),
            ),
            (
                "denoise",
                self.sidecar.ai_enhance.denoise_enabled,
                self.sidecar.ai_enhance.denoise_cache_file.as_deref(),
            ),
        ];
        layers
            .into_iter()
            .filter_map(|(kind, enabled, file_opt)| {
                let fname = enabled.then_some(file_opt).flatten()?;
                match rawr_ai::resolve_owned_ai_cache_path(
                    &self.ai_cache_dir,
                    media_path,
                    kind,
                    fname,
                ) {
                    Ok(path) => Some((kind, path)),
                    Err(e) => {
                        tracing::warn!(
                            "Ignoring untrusted AI {kind} cache reference '{fname}': {e}"
                        );
                        None
                    }
                }
            })
            .collect()
    }

    pub(super) fn ai_layer_cache_filename(&self, kind: AiCacheLayerKind) -> Option<&str> {
        match kind {
            AiCacheLayerKind::Denoise => self.sidecar.ai_enhance.denoise_cache_file.as_deref(),
            AiCacheLayerKind::Remove => self.sidecar.ai_enhance.remove_cache_file.as_deref(),
            AiCacheLayerKind::SuperRes => self.sidecar.ai_enhance.super_res_cache_file.as_deref(),
        }
    }

    pub(super) fn clear_owned_ai_layer(&mut self, kind: AiCacheLayerKind, ctx: &Context) {
        let Some(media_path) = self.selected.clone() else {
            return;
        };
        let gate = Arc::clone(&self.batch_commit);
        let Ok(guard) = self.guard_active_save(&gate) else {
            return;
        };
        let old_fname = self.ai_layer_cache_filename(kind).map(str::to_owned);
        if let Some(ref fname) = old_fname
            && let Err(e) = rawr_ai::validate_ai_cache_ownership(&media_path, kind.as_str(), fname)
        {
            tracing::warn!(
                "Refusing to delete untrusted AI {} cache reference '{fname}': {e}",
                kind.as_str()
            );
            self.set_ai_layer_enabled_flag(kind, false);
            if self.persist_guarded_sidecar(&guard).is_err() {
                return;
            }
            self.error = Some(tr_format!(
                "Refused to remove untrusted {0} cache reference: {1}",
                tr(kind.label()),
                e
            ));
            self.request_resolve_active_ai_layer(ctx);
            return;
        }

        let prev_ai_enhance = self.sidecar.ai_enhance.clone();
        match kind {
            AiCacheLayerKind::Denoise => {
                self.sidecar.ai_enhance.denoise_cache_file = None;
                self.sidecar.ai_enhance.denoise_model = None;
                self.sidecar.ai_enhance.denoise_enabled = false;
            }
            AiCacheLayerKind::Remove => {
                self.sidecar.ai_enhance.remove_cache_file = None;
                self.sidecar.ai_enhance.remove_enabled = false;
            }
            AiCacheLayerKind::SuperRes => {
                self.sidecar.ai_enhance.super_res_cache_file = None;
                self.sidecar.ai_enhance.super_res_enabled = false;
            }
        }

        // Persist the updated sidecar BEFORE deleting the cached `.rawrai` file so a failed
        // sidecar save never leaves the on-disk sidecar pointing to a deleted cache file.
        match self.persist_guarded_sidecar(&guard) {
            Ok(()) => {
                if let Some(ref fname) = old_fname
                    && let Err(e) = rawr_ai::delete_owned_ai_cache_file(
                        &self.ai_cache_dir,
                        &media_path,
                        kind.as_str(),
                        fname,
                    )
                {
                    tracing::warn!(
                        "Cleared sidecar AI {} reference, but could not remove cache file '{fname}': {e}",
                        kind.as_str()
                    );
                }
                self.request_resolve_active_ai_layer(ctx);
                self.error = None;
                self.status_banner = Some(tr_format!("{0} layer cleared.", tr(kind.label())));
            }
            Err(SidecarPersistError::BeforeJsonCommit(_)) => {
                self.sidecar.ai_enhance = prev_ai_enhance;
            }
            Err(SidecarPersistError::AfterJsonCommit { .. }) => {
                // `.rawr.json` already cleared the layer on disk; keep `old_fname` until secondary
                // sync succeeds and keep the visible persistence error intact.
                self.request_resolve_active_ai_layer(ctx);
            }
        }
    }

    pub(super) fn set_ai_layer_enabled_flag(&mut self, kind: AiCacheLayerKind, enabled: bool) {
        match kind {
            AiCacheLayerKind::Denoise => self.sidecar.ai_enhance.denoise_enabled = enabled,
            AiCacheLayerKind::Remove => self.sidecar.ai_enhance.remove_enabled = enabled,
            AiCacheLayerKind::SuperRes => self.sidecar.ai_enhance.super_res_enabled = enabled,
        }
    }

    pub(super) fn request_resolve_active_ai_layer(&mut self, ctx: &Context) {
        let specs = self.enabled_ai_layer_specs();
        if specs.is_empty() {
            self.pending_ai_cache_load = None;
            if let Some(orig) = self.raw_original_decoded.clone() {
                self.decoded = Some(orig);
                self.bump_compose_base_revision();
                self.render_image(true);
            }
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.pending_ai_cache_load = Some(PendingAiCacheLoad {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            rx,
        });
        let ctx_bg = ctx.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        rayon::spawn(move || {
            let _worker_guard = worker_guard;
            let loaded = load_first_ai_layer_from_specs(&specs);
            let _ = tx.send(AiCacheLoadOutcome {
                toggled_kind: None,
                result: Ok(loaded),
            });
            ctx_bg.request_repaint();
        });
    }

    pub(super) fn spawn_toggle_ai_layer_on(&mut self, kind: AiCacheLayerKind, ctx: &Context) {
        let Some(media_path) = self.selected.as_deref() else {
            return;
        };
        let Some(fname) = self.ai_layer_cache_filename(kind).map(str::to_owned) else {
            return;
        };
        let cache_path = match rawr_ai::resolve_owned_ai_cache_path(
            &self.ai_cache_dir,
            media_path,
            kind.as_str(),
            &fname,
        ) {
            Ok(path) => path,
            Err(e) => {
                tracing::warn!(
                    "Refusing to toggle untrusted AI {} cache reference '{fname}': {e}",
                    kind.as_str()
                );
                self.set_ai_layer_enabled_flag(kind, false);
                self.error = Some(tr_format!(
                    "Cached {0} layer unavailable: {1}",
                    tr(kind.label()),
                    e
                ));
                return;
            }
        };
        self.set_ai_layer_enabled_flag(kind, true);
        let _ = self.try_persist();
        let specs = self.enabled_ai_layer_specs();
        let (tx, rx) = mpsc::channel();
        self.pending_ai_cache_load = Some(PendingAiCacheLoad {
            session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            rx,
        });
        let ctx_bg = ctx.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        rayon::spawn(move || {
            let _worker_guard = worker_guard;
            let result = match rawr_ai::load_enhanced_image_cache(&cache_path) {
                Ok(toggled_img) => {
                    let toggled_arc = Arc::new(toggled_img);
                    let mut winning = None;
                    for (spec_kind, spec_path) in &specs {
                        if *spec_kind == kind.as_str() {
                            winning = Some((*spec_kind, Arc::clone(&toggled_arc)));
                            break;
                        }
                        match rawr_ai::load_enhanced_image_cache(spec_path) {
                            Ok(higher_img) => {
                                winning = Some((*spec_kind, Arc::new(higher_img)));
                                break;
                            }
                            Err(e) => {
                                tracing::warn!(
                                    "Could not load cached AI {spec_kind} layer {}: {e}",
                                    spec_path.display()
                                );
                            }
                        }
                    }
                    Ok(winning.or_else(|| Some((kind.as_str(), toggled_arc))))
                }
                Err(e) => Err(e.to_string()),
            };
            let _ = tx.send(AiCacheLoadOutcome {
                toggled_kind: Some(kind),
                result,
            });
            ctx_bg.request_repaint();
        });
    }

    #[cfg(test)]
    pub(super) fn apply_resolved_ai_layer(&mut self) {
        self.apply_resolved_ai_layer_with_preloaded(None);
    }

    pub(super) fn apply_resolved_ai_layer_with_preloaded(
        &mut self,
        preloaded: Option<(&str, Arc<DecodedImage>)>,
    ) {
        if let Some(img) = self.resolve_active_ai_decoded_with_preloaded(preloaded) {
            self.decoded = Some(img);
            self.bump_compose_base_revision();
            self.render_image(true);
        }
    }

    pub(super) fn accept_decoded_source(
        &mut self,
        raw_image: Arc<DecodedImage>,
        preloaded_ai: Option<(&'static str, Arc<DecodedImage>)>,
        ai_already_resolved: bool,
        is_proxy: bool,
        ctx: &Context,
    ) {
        self.raw_original_decoded = Some(Arc::clone(&raw_image));
        self.raw_original_is_proxy = is_proxy;
        if !is_proxy && let Some(path) = &self.selected {
            let cache = self.catalog.prefetcher();
            cache.insert(path.clone(), Arc::clone(&raw_image));
            if let Some(i) = self.entries.iter().position(|e| &e.path == path) {
                let paths: Vec<_> = self.entries.iter().map(|e| e.path.clone()).collect();
                cache.prefetch_neighbors(&paths, i);
            }
        }
        let active = match preloaded_ai {
            Some((_, ai_img)) => ai_img,
            None => raw_image,
        };
        self.decoded = Some(active);
        self.bump_compose_base_revision();
        self.render_image(true);
        if !ai_already_resolved && !self.enabled_ai_layer_specs().is_empty() {
            self.request_resolve_active_ai_layer(ctx);
        }
    }

    fn accept_image(&mut self, image: Arc<DecodedImage>) {
        if let Some(path) = &self.selected {
            let cache = self.catalog.prefetcher();
            cache.insert(path.clone(), image.clone());
            if let Some(i) = self.entries.iter().position(|e| &e.path == path) {
                let paths: Vec<_> = self.entries.iter().map(|e| e.path.clone()).collect();
                cache.prefetch_neighbors(&paths, i);
            }
        }
        self.decoded = Some(image);
        self.bump_compose_base_revision();
        self.render_image(true);
    }

    pub(super) fn render_image(&mut self, upload: bool) {
        let (Some(img), Some(rs)) = (&self.decoded, &self.render_state) else {
            return;
        };
        let mut renderer = rs.renderer.write();
        let Some(p) = renderer.callback_resources.get_mut::<RawrGpuPipeline>() else {
            return;
        };
        let preview = preview_recipe(&self.recipe, &self.develop_state, self.canvas.tool);
        let recipe = preview.as_ref().unwrap_or(&self.recipe);
        if self.gpu_lut != recipe.lut_path {
            let lut = recipe.lut_path.as_deref().and_then(|path| {
                Lut3D::from_file(Path::new(path))
                    .map_err(|e| self.error = Some(e.to_string()))
                    .ok()
            });
            p.set_cube_lut(&rs.device, &rs.queue, lut.as_ref());
            self.gpu_lut.clone_from(&recipe.lut_path);
        }
        if self.gpu_dcp != recipe.dcp_path {
            let mat = recipe.dcp_path.as_deref().and_then(|path| {
                load_matrix(Path::new(path))
                    .map_err(|e| self.error = Some(e))
                    .ok()
            });
            p.set_dcp_matrix(&rs.device, &rs.queue, mat);
            self.gpu_dcp.clone_from(&recipe.dcp_path);
        }
        p.set_proxy_mode(self.viewport_proxy_mode);
        if upload {
            p.load_decoded_image(&rs.device, &rs.queue, img, recipe, self.overlays);
        } else {
            p.update_develop(&rs.device, &rs.queue, recipe, self.overlays);
        }
        if self.tat_drag_rgb.is_none() {
            self.tat_sample_cache = None;
        }
        drop(renderer);
        self.gpu_dirty = false;
        self.bump_compose_base_revision();
    }

    pub(super) fn set_viewport_proxy_mode(
        &mut self,
        mode: ViewportProxyMode,
        ctx: Option<&Context>,
    ) {
        self.viewport_proxy_mode = mode;
        if let Some(rs) = &self.render_state
            && let Some(p) = rs
                .renderer
                .write()
                .callback_resources
                .get_mut::<RawrGpuPipeline>()
        {
            p.set_proxy_mode(mode);
        }
        if mode == ViewportProxyMode::AlwaysFullRes {
            self.promote_active_proxy_to_full_res(ctx);
        }
    }

    pub(super) fn promote_active_proxy_to_full_res(&mut self, ctx: Option<&Context>) {
        let (Some(img), Some(rs)) = (&self.decoded, &self.render_state) else {
            return;
        };
        let mut renderer = rs.renderer.write();
        let Some(p) = renderer.callback_resources.get_mut::<RawrGpuPipeline>() else {
            return;
        };
        if !p.is_active_image_proxy() {
            return;
        }
        let preview = preview_recipe(&self.recipe, &self.develop_state, self.canvas.tool);
        let recipe = preview.as_ref().unwrap_or(&self.recipe);
        if self.gpu_lut != recipe.lut_path {
            let lut = recipe.lut_path.as_deref().and_then(|path| {
                Lut3D::from_file(Path::new(path))
                    .map_err(|e| self.error = Some(e.to_string()))
                    .ok()
            });
            p.set_cube_lut(&rs.device, &rs.queue, lut.as_ref());
            self.gpu_lut.clone_from(&recipe.lut_path);
        }
        if self.gpu_dcp != recipe.dcp_path {
            let mat = recipe.dcp_path.as_deref().and_then(|path| {
                load_matrix(Path::new(path))
                    .map_err(|e| self.error = Some(e))
                    .ok()
            });
            p.set_dcp_matrix(&rs.device, &rs.queue, mat);
            self.gpu_dcp.clone_from(&recipe.dcp_path);
        }
        p.set_compare_mode(&rs.device, &rs.queue, self.canvas.compare);
        p.load_decoded_image_with_proxy_limit(
            &rs.device,
            &rs.queue,
            img,
            recipe,
            self.overlays,
            None,
        );
        if self.tat_drag_rgb.is_none() {
            self.tat_sample_cache = None;
        }
        self.gpu_dirty = false;
        if let Some(c) = ctx {
            c.request_repaint();
        }
    }
}

/// Persists a generated AI layer `.rawrai` cache for disk-backed photos (`media_path: Some`).
///
/// Returns `Ok(None)` ONLY for in-memory/synthetic photos (`media_path: None`). For disk-backed
/// photos, directory or write errors return `Err` instead of collapsing into `None` so callers
/// never display a false success banner after failing to persist the generated layer.
pub(super) fn save_ai_layer_cache_to_dir(
    ai_cache_dir: &Path,
    media_path: Option<&Path>,
    kind: &str,
    img: &DecodedImage,
) -> Result<Option<String>, String> {
    let Some(media_path) = media_path else {
        return Ok(None);
    };
    std::fs::create_dir_all(ai_cache_dir)
        .map_err(|e| format!("Failed to create AI cache directory: {e}"))?;
    let fname = rawr_ai::cache_filename_for_media_generation(media_path, kind);
    let cache_path = ai_cache_dir.join(&fname);
    rawr_ai::save_enhanced_image_cache(&cache_path, img).map_err(|e| {
        format!(
            "Failed to save AI {kind} cache '{}': {e}",
            cache_path.display()
        )
    })?;
    Ok(Some(fname))
}

fn load_first_ai_layer_from_specs(
    specs: &[(&'static str, PathBuf)],
) -> Option<(&'static str, Arc<DecodedImage>)> {
    for (kind, cache_path) in specs {
        match rawr_ai::load_enhanced_image_cache(cache_path) {
            Ok(cached_img) => return Some((*kind, Arc::new(cached_img))),
            Err(e) => {
                tracing::warn!(
                    "Could not load cached AI {kind} layer {}: {e}",
                    cache_path.display()
                );
            }
        }
    }
    None
}

/// Strictly validates EVERY enabled AI enhancement layer owned by `media_path` (checking
/// non-missing filename, photo+kind ownership, and regular-file presence on disk) and loads
/// the highest-priority enabled layer. Returns `Err` if any enabled AI layer is missing,
/// invalid, or unreadable, preventing silent fallback or broken secondary layers.
pub(super) fn load_active_ai_decoded_for_sidecar_checked(
    sidecar: &SidecarDocument,
    media_path: &Path,
    ai_cache_dir: &Path,
) -> Result<Option<DecodedImage>, String> {
    let paths =
        RawrApp::validated_ai_cache_paths_for_sidecar(sidecar, Some(media_path), ai_cache_dir)?;
    crate::export_dialog::load_enabled_ai_caches(&paths)
}

/// Renders `path` strictly with its committed `.rawr.json` Develop edits (including DCP/LUT,
/// Lensfun optics, local masks, crop, spots, and any enabled AI enhance layer) via a shared lazy
/// [`HeadlessGpu`], resized to `max_edge` as 8-bit sRGB RGBA.
///
/// Final exports (Web Gallery, Slideshow MP4, Print/Book) NEVER silently fall back to Smart
/// Previews or [`rawr_catalog::ThumbnailCache`]; any missing source, corrupt sidecar, missing
/// enabled AI cache, or color/GPU failure returns an explicit `Err`.
pub(super) fn render_developed_photo_rgba8_with_gpu_strict(
    gpu_slot: &mut Option<HeadlessGpu>,
    path: &Path,
    max_edge: u32,
    ai_cache_dir: &Path,
    lens_db: &Arc<LensDatabase>,
) -> Result<(u32, u32, Vec<u8>), String> {
    let clamped_edge = max_edge.max(1);
    let loaded_sc = load_sidecar_checked(path);
    if let Some(err) = loaded_sc.rawr_json_error {
        return Err(format!("corrupt sidecar for {}: {err}", path.display()));
    }
    let sidecar = loaded_sc.doc;
    let mut recipe = sidecar.active_recipe().clone();

    let decoded = match load_active_ai_decoded_for_sidecar_checked(&sidecar, path, ai_cache_dir)? {
        Some(ai_img) => ai_img,
        None => {
            if !path.is_file() {
                return Err(format!(
                    "original photo '{}' is offline or missing; refusing Smart Preview/thumbnail fallback",
                    path.display()
                ));
            }
            DecodeChain::new()
                .decode_path(path)
                .map_err(|e| format!("decode failed for {}: {e}", path.display()))?
        }
    };

    if gpu_slot.is_none() {
        *gpu_slot = Some(
            HeadlessGpu::with_lens_db(Arc::clone(lens_db))
                .map_err(|e| format!("GPU initialization failed: {e}"))?,
        );
    }
    let Some(gpu) = gpu_slot.as_mut() else {
        return Err("GPU initialization failed".to_owned());
    };

    if recipe.dcp_path.is_none() {
        gpu.pipeline.set_dcp_matrix(&gpu.device, &gpu.queue, None);
    }
    if recipe.lut_path.is_none() {
        gpu.pipeline.set_cube_lut(&gpu.device, &gpu.queue, None);
    }
    // Auto-recompute stale synced semantic AI masks before Web/Slideshow/Print/Book render.
    if recipe.masks.iter().any(|m| m.ai_stale && m.has_ai_source()) {
        let mut base_recipe = recipe.clone();
        base_recipe.masks.clear();
        let (bw, bh, base_rgba16) = gpu
            .pipeline
            .try_render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, &decoded, &base_recipe)
            .map_err(|e| format!("base render for AI mask recompute failed: {e}"))?;
        let models_dir = AppPaths::discover()
            .map(|p| p.data_dir.join("models"))
            .unwrap_or_else(|_| PathBuf::from("models"));
        let models = ModelManager::new(models_dir);
        rawr_ai::recompute_stale_ai_masks_for_recipe(
            &base_rgba16,
            bw,
            bh,
            &mut recipe,
            AI_MASK_DIM,
            &models,
        );
    }

    let (w, h, rgba16) = gpu
        .pipeline
        .try_render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, &decoded, &recipe)
        .map_err(|e| e.to_string())?;
    let expected_len = (w as usize) * (h as usize) * 4;
    if w == 0 || h == 0 || rgba16.len() < expected_len {
        return Err(format!(
            "GPU render produced invalid dimensions {}x{} (len {})",
            w,
            h,
            rgba16.len()
        ));
    }
    let rgba8: Vec<u8> = rgba16
        .iter()
        .take(expected_len)
        .map(|&v| (v >> 8) as u8)
        .collect();
    if w > clamped_edge || h > clamped_edge {
        let scale = clamped_edge as f32 / w.max(h) as f32;
        let dst_w = ((w as f32 * scale).round() as u32).max(1);
        let dst_h = ((h as f32 * scale).round() as u32).max(1);
        let img = image::RgbaImage::from_raw(w, h, rgba8)
            .ok_or_else(|| "failed to construct RGBA image for resize".to_owned())?;
        let resized =
            image::imageops::resize(&img, dst_w, dst_h, image::imageops::FilterType::Triangle);
        Ok((dst_w, dst_h, resized.into_raw()))
    } else {
        Ok((w, h, rgba8))
    }
}
