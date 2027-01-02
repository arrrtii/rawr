use super::RawrApp;
use super::decode_gpu::{
    load_active_ai_decoded_for_sidecar_checked, render_developed_photo_rgba8_with_gpu_strict,
};
use super::types::{
    AI_MASK_DIM, ActiveWorkerGuard, PendingPublishJob, PublishJobMsg, PublishStatusSnapshot,
    WebGalleryJobMsg,
};
use crate::i18n::tr;
use egui::Context;
use rawr_ai::ModelManager;
use rawr_catalog::{
    CatalogEntry, CatalogScope, CatalogService, PublishItemStatus, compute_publish_render_hash,
    load_sidecar_checked,
};
use rawr_decode::DecodeChain;
use rawr_export::{
    ExportSettings, OutputOverwritePolicy, PublishDestinationInput, RenderedImageBuffer,
    WebGalleryPhoto, export_html_web_gallery_checked, export_rendered_image_to_path_with_policy,
    paths_refer_to_same_file, try_plan_publish_service_paths,
};
use rawr_gpu::HeadlessGpu;
use rawr_platform::AppPaths;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{SystemTime, UNIX_EPOCH};

impl RawrApp {
    pub(super) fn refresh_publish_services(&mut self) {
        let prev_counts: HashMap<i64, usize> = self
            .library_view_state
            .publish_services
            .iter()
            .map(|s| (s.id, s.pending_count))
            .collect();
        match self.catalog.list_publish_services() {
            Ok(mut services) => {
                for svc in &mut services {
                    if let Some(&prev) = prev_counts.get(&svc.id) {
                        svc.pending_count = prev;
                    }
                }
                self.library_view_state.publish_services = services;
            }
            Err(e) => self.error = Some(e.to_string()),
        }

        let prev_active = self.library_view_state.active_publish_service_id;
        let active_service_id = if let CatalogScope::PublishService(id) = self.scope {
            self.library_view_state.active_publish_service_id = Some(id);
            if prev_active != Some(id) {
                self.library_view_state.active_publish_statuses.clear();
                self.library_view_state.active_publish_pending_count = 0;
            }
            Some(id)
        } else {
            self.library_view_state.active_publish_service_id = None;
            self.library_view_state.active_publish_pending_count = 0;
            self.library_view_state.active_publish_statuses.clear();
            None
        };

        // Always cancel any superseded background publish-status refresh before early return.
        if let Some((_, prev_cancel, _)) = self.pending_publish_status_refresh.take() {
            prev_cancel.store(true, Ordering::Release);
        }

        self.publish_status_revision = self.publish_status_revision.wrapping_add(1).max(1);
        let service_ids: Vec<i64> = self
            .library_view_state
            .publish_services
            .iter()
            .map(|s| s.id)
            .collect();
        if service_ids.is_empty() && active_service_id.is_none() {
            return;
        }

        // Offload sidecar inspection and render-hash evaluation off the UI thread so every
        // catalog `refresh()` stays responsive even on large Publish Services.
        let revision = self.publish_status_revision;
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let cache_root = self.catalog.cache_root().to_path_buf();
        let ctx_bg = self.last_ctx.clone();
        let (tx, rx) = mpsc::channel();
        self.pending_publish_status_refresh = Some((revision, cancel, rx));
        rayon::spawn(move || {
            if cancel_bg.load(Ordering::Acquire) {
                return;
            }
            let mut pending_counts = Vec::with_capacity(service_ids.len());
            let mut active_statuses = HashMap::new();
            let mut active_pending_count = 0usize;
            let mut error = None;
            match CatalogService::new(&cache_root) {
                Ok(svc) => {
                    // Evaluate the active Publish Service ONCE and derive both its per-photo
                    // statuses and its sidebar pending count from the same pass.
                    if let Some(active_id) = active_service_id {
                        match svc.publish_service_statuses_cancellable(active_id, &cancel_bg) {
                            Ok(Some(statuses)) => {
                                active_statuses.reserve(statuses.len());
                                for (item, status) in statuses {
                                    if matches!(
                                        status,
                                        PublishItemStatus::NewToPublish
                                            | PublishItemStatus::ModifiedToRepublish
                                    ) {
                                        active_pending_count += 1;
                                    }
                                    active_statuses.insert(item.photo_path, status);
                                }
                                if service_ids.contains(&active_id) {
                                    pending_counts.push((active_id, active_pending_count));
                                }
                            }
                            Ok(None) => return,
                            Err(e) => {
                                error = Some(e.to_string());
                            }
                        }
                    }
                    for sid in service_ids {
                        if Some(sid) == active_service_id {
                            continue;
                        }
                        if cancel_bg.load(Ordering::Acquire) {
                            return;
                        }
                        match svc.count_publish_service_pending_cancellable(sid, &cancel_bg) {
                            Ok(Some(pending)) => pending_counts.push((sid, pending)),
                            Ok(None) => return,
                            Err(_) => {}
                        }
                    }
                }
                Err(e) => {
                    error = Some(e.to_string());
                }
            }
            if cancel_bg.load(Ordering::Acquire) {
                return;
            }
            let _ = tx.send(PublishStatusSnapshot {
                revision,
                pending_counts,
                active_service_id,
                active_statuses,
                active_pending_count,
                error,
            });
            if let Some(ctx) = ctx_bg {
                ctx.request_repaint();
            }
        });
    }

    pub(super) fn publish_service_name(&self, id: i64) -> String {
        self.library_view_state
            .publish_services
            .iter()
            .find(|s| s.id == id)
            .map(|s| s.name.clone())
            .unwrap_or_else(|| tr("Publish Service").to_owned())
    }

    pub(super) fn resolve_target_paths(&self, paths: Vec<PathBuf>) -> Vec<PathBuf> {
        if !paths.is_empty() {
            return paths;
        }
        if !self.selected_paths.is_empty() {
            let mut ordered: Vec<PathBuf> = self
                .entries
                .iter()
                .filter(|e| self.selected_paths.contains(&e.path))
                .map(|e| e.path.clone())
                .collect();
            if ordered.is_empty() {
                ordered = self.selected_paths.iter().cloned().collect();
            }
            return ordered;
        }
        self.selected.iter().cloned().collect()
    }

    pub(super) fn start_publish_service(&mut self, service_id: i64, ctx: &Context) {
        if self.pending_publish.is_some() {
            self.status_banner = Some(tr("A Publish Service job is already running.").to_owned());
            return;
        }
        let service = match self.catalog.get_publish_service(service_id) {
            Ok(Some(svc)) => svc,
            Ok(None) => {
                self.error = Some(tr("Publish Service no longer exists.").to_owned());
                self.refresh_publish_services();
                return;
            }
            Err(e) => {
                self.error = Some(tr_format!("Could not load Publish Service: {0}", e));
                return;
            }
        };
        let mut settings = serde_json::from_str::<ExportSettings>(&service.export_settings_json)
            .map_err(|e| {
                tr_format!(
                    "Publish Service \"{0}\" has invalid export settings JSON: {1}",
                    service.name,
                    e
                )
            });
        let settings = match settings {
            Ok(ref mut s) => {
                s.output_dir = service.target_dir.clone();
                s.clone()
            }
            Err(msg) => {
                self.error = Some(msg);
                return;
            }
        };

        if self.flush_pending_brush_save().is_err() {
            return;
        }
        // Start the background publish worker immediately so scanning sidecars & planning
        // destinations for large Publish Services NEVER blocks the UI thread.
        self.library_view_state.publish_running = Some((0, 0));
        self.error = None;
        self.status_banner = Some(tr_format!(
            "Preparing Publish Service \"{0}\"...",
            service.name
        ));

        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        self.pending_publish = Some(PendingPublishJob {
            cancel_flag: Arc::clone(&cancel_flag),
            rx,
            confirmed_count: 0,
            stale_count: 0,
            db_errors: Vec::new(),
        });
        let cache_root = self.catalog.cache_root().to_path_buf();
        let ai_cache_dir = self.ai_cache_dir.clone();
        let lens_db = Arc::clone(&self.lens_db);
        let service_name = service.name.clone();
        let export_settings_json = service.export_settings_json.clone();
        let ctx_bg = ctx.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);

        std::thread::Builder::new()
            .name("rawr-publish".to_owned())
            .spawn(move || {
                let _worker_guard = worker_guard;
                let mut errors = Vec::new();
                let mut cancelled = false;

                let statuses = match CatalogService::new(&cache_root)
                    .and_then(|svc| svc.publish_service_statuses(service_id))
                {
                    Ok(s) => s,
                    Err(e) => {
                        errors.push(tr_format!("Could not read Publish Service items: {0}", e));
                        let _ = tx.send(PublishJobMsg::Finished {
                            service_name,
                            cancelled: false,
                            errors,
                        });
                        ctx_bg.request_repaint();
                        return;
                    }
                };
                if statuses.is_empty() {
                    let _ = tx.send(PublishJobMsg::Finished {
                        service_name,
                        cancelled: false,
                        errors,
                    });
                    ctx_bg.request_repaint();
                    return;
                }

                let has_pending = statuses.iter().any(|(_, status)| {
                    matches!(
                        status,
                        PublishItemStatus::NewToPublish | PublishItemStatus::ModifiedToRepublish
                    )
                });
                let all_source_names: Vec<String> = statuses
                    .iter()
                    .map(|(item, _)| {
                        item.photo_path
                            .file_name()
                            .and_then(|n| n.to_str())
                            .filter(|s| !s.is_empty())
                            .unwrap_or("photo")
                            .to_owned()
                    })
                    .collect();
                let all_plan_inputs: Vec<PublishDestinationInput<'_>> = statuses
                    .iter()
                    .zip(all_source_names.iter())
                    .map(|((item, status), name)| PublishDestinationInput {
                        source_name: name,
                        source_path: &item.photo_path,
                        existing_output_path: item.published_output_path.as_deref(),
                        output_sha256: item.output_sha256,
                        is_unchanged: has_pending && *status == PublishItemStatus::UpToDate,
                    })
                    .collect();
                let all_planned_outputs =
                    match try_plan_publish_service_paths(&all_plan_inputs, &settings) {
                        Ok(paths) => paths,
                        Err(e) => {
                            errors.push(tr_format!(
                                "Failed to plan publish destinations in {0}: {1}",
                                settings.output_dir.display(),
                                e
                            ));
                            let _ = tx.send(PublishJobMsg::Finished {
                                service_name,
                                cancelled: false,
                                errors,
                            });
                            ctx_bg.request_repaint();
                            return;
                        }
                    };

                let to_publish: Vec<(PathBuf, i64, PathBuf, OutputOverwritePolicy)> = statuses
                    .into_iter()
                    .zip(all_planned_outputs)
                    .filter(|((_, status), _)| {
                        !has_pending
                            || matches!(
                                status,
                                PublishItemStatus::NewToPublish
                                    | PublishItemStatus::ModifiedToRepublish
                            )
                    })
                    .map(|((item, _), dest_path)| {
                        let policy = item.output_sha256
                            .filter(|expected| {
                                item.published_output_path.as_deref().is_some_and(|existing| {
                                    paths_refer_to_same_file(existing, &dest_path)
                                }) && rawr_platform::file_sha256(&dest_path).ok() == Some(*expected)
                            })
                            .map_or(
                                OutputOverwritePolicy::NoClobber,
                                OutputOverwritePolicy::ReplaceOwned,
                            );
                        (item.photo_path, item.item_generation, dest_path, policy)
                    })
                    .collect();

                let total = to_publish.len();
                let _ = tx.send(PublishJobMsg::Progress { done: 0, total });
                ctx_bg.request_repaint();

                if let Err(e) = std::fs::create_dir_all(&settings.output_dir) {
                    errors.push(tr_format!(
                        "Could not create publish directory {0}: {1}",
                        settings.output_dir.display(),
                        e
                    ));
                    let _ = tx.send(PublishJobMsg::Finished {
                        service_name,
                        cancelled: false,
                        errors,
                    });
                    ctx_bg.request_repaint();
                    return;
                }

                let mut gpu_slot: Option<HeadlessGpu> = None;
                let decoder = DecodeChain::new();
                for (idx, (photo_path, item_generation, dest_path, overwrite_policy)) in
                    to_publish.into_iter().enumerate()
                {
                    if cancel_flag.load(Ordering::Acquire) {
                        cancelled = true;
                        break;
                    }
                    let stem = photo_path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .filter(|s| !s.is_empty())
                        .unwrap_or("photo")
                        .to_owned();
                    // Snapshot sidecar & render hash BEFORE rendering so concurrent edits
                    // never get stamped onto an older rendered output.
                    let loaded_sc = load_sidecar_checked(&photo_path);
                    if let Some(sc_err) = loaded_sc.rawr_json_error {
                        errors.push(format!("{stem}: {sc_err}"));
                        let _ = tx.send(PublishJobMsg::Progress {
                            done: idx + 1,
                            total,
                        });
                        ctx_bg.request_repaint();
                        continue;
                    }
                    let sidecar = loaded_sc.doc;
                    let mut recipe = sidecar.active_recipe().clone();
                    let recipe_hash = compute_publish_render_hash(
                        &sidecar,
                        &settings.output_dir,
                        &export_settings_json,
                    );

                    let render_res: Result<(u32, u32, Vec<u16>), String> = (|| {
                        let decoded = match load_active_ai_decoded_for_sidecar_checked(
                            &sidecar,
                            &photo_path,
                            &ai_cache_dir,
                        )? {
                            Some(ai_img) => ai_img,
                            None => {
                                if !photo_path.is_file() {
                                    return Err(
                                        "original photo is offline/missing; refusing to publish smart-preview proxy"
                                            .to_owned(),
                                    );
                                }
                                decoder
                                    .decode_path(&photo_path)
                                    .map_err(|e| format!("decode failed: {e}"))?
                            }
                        };

                        if gpu_slot.is_none() {
                            gpu_slot = Some(
                                HeadlessGpu::with_lens_db(Arc::clone(&lens_db))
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

                        if recipe.masks.iter().any(|m| m.ai_stale && m.has_ai_source()) {
                            let mut base_recipe = recipe.clone();
                            base_recipe.masks.clear();
                            if let Ok((bw, bh, base_rgba16)) =
                                gpu.pipeline.try_render_decoded_to_rgba16_srgb(
                                    &gpu.device,
                                    &gpu.queue,
                                    &decoded,
                                    &base_recipe,
                                )
                            {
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
                        }

                        gpu.pipeline
                            .try_render_decoded_to_rgba16_srgb(
                                &gpu.device,
                                &gpu.queue,
                                &decoded,
                                &recipe,
                            )
                            .map_err(|e| e.to_string())
                    })();

                    match render_res {
                        Ok((w, h, rgba16_srgb)) => {
                            let buf = RenderedImageBuffer {
                                width: w,
                                height: h,
                                rgba16_srgb,
                            };
                            match export_rendered_image_to_path_with_policy(
                                &buf,
                                &dest_path,
                                Some(&photo_path),
                                &settings,
                                None,
                                overwrite_policy,
                            ) {
                                Ok(output) => {
                                    let published_mtime = SystemTime::now()
                                        .duration_since(UNIX_EPOCH)
                                        .map(|d| d.as_secs() as i64)
                                        .unwrap_or(0);
                                    let _ = tx.send(PublishJobMsg::PublishedItem {
                                        service_id,
                                        photo_path,
                                        item_generation,
                                        recipe_hash,
                                        output,
                                        published_mtime,
                                    });
                                }
                                Err(e) => {
                                    errors.push(format!("{stem}: {e}"));
                                }
                            }
                        }
                        Err(err) => {
                            errors.push(format!("{stem}: {err}"));
                        }
                    }

                    let _ = tx.send(PublishJobMsg::Progress {
                        done: idx + 1,
                        total,
                    });
                    ctx_bg.request_repaint();
                }

                let _ = tx.send(PublishJobMsg::Finished {
                    service_name,
                    cancelled,
                    errors,
                });
                ctx_bg.request_repaint();
            })
            .ok();
    }

    pub(super) fn open_web_gallery_dialog(&mut self) {
        self.flush_catalog_if_dirty();
        self.web_gallery_dialog.open = true;
        self.web_gallery_dialog.last_error = None;
        if !self.web_gallery_dialog.exporting {
            self.web_gallery_dialog.progress_text = None;
        }
    }

    pub(super) fn web_gallery_target_count(&self) -> usize {
        if !self.selected_paths.is_empty() {
            let selected = self
                .entries
                .iter()
                .filter(|e| !e.is_video && self.selected_paths.contains(&e.path))
                .count();
            if selected > 0 {
                return selected;
            }
            let selected_all = self
                .all
                .iter()
                .filter(|e| !e.is_video && self.selected_paths.contains(&e.path))
                .count();
            if selected_all > 0 {
                return selected_all;
            }
        }
        self.entries.iter().filter(|e| !e.is_video).count()
    }

    fn web_gallery_target_entries(&self) -> Vec<CatalogEntry> {
        if !self.selected_paths.is_empty() {
            let selected: Vec<CatalogEntry> = self
                .entries
                .iter()
                .filter(|e| !e.is_video && self.selected_paths.contains(&e.path))
                .cloned()
                .collect();
            if !selected.is_empty() {
                return selected;
            }
            let selected_all: Vec<CatalogEntry> = self
                .all
                .iter()
                .filter(|e| !e.is_video && self.selected_paths.contains(&e.path))
                .cloned()
                .collect();
            if !selected_all.is_empty() {
                return selected_all;
            }
        }
        self.entries
            .iter()
            .filter(|e| !e.is_video)
            .cloned()
            .collect()
    }

    fn build_web_gallery_exif_summary(entry: &CatalogEntry) -> Option<String> {
        let mut parts: Vec<String> = Vec::new();
        if let Some(cam) = entry
            .camera_model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            parts.push(cam.to_owned());
        }
        if let Some(lens) = entry
            .lens
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            parts.push(lens.to_owned());
        }
        if let Some(focal) = entry.focal_mm.filter(|v| v.is_finite() && *v > 0.0) {
            parts.push(format!("{focal:.0}mm"));
        }
        if let Some(ap) = entry.aperture.filter(|v| v.is_finite() && *v > 0.0) {
            parts.push(format!("f/{ap:.1}"));
        }
        if let Some(shutter) = entry
            .shutter
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            parts.push(shutter.to_owned());
        }
        if let Some(iso) = entry.iso.filter(|v| *v > 0) {
            parts.push(format!("ISO {iso}"));
        }
        if parts.is_empty() {
            None
        } else {
            Some(parts.join(" | "))
        }
    }

    pub(super) fn start_web_gallery_export(&mut self, ctx: &Context) {
        if self.web_gallery_dialog.exporting || self.web_gallery_export_rx.is_some() {
            return;
        }
        let Some(output_dir) = self
            .web_gallery_dialog
            .output_dir
            .clone()
            .filter(|p| !p.as_os_str().is_empty())
        else {
            self.web_gallery_dialog.last_error =
                Some(tr("Please choose an output folder first.").to_owned());
            return;
        };
        if let Err(message) = self.flush_pending_brush_save() {
            self.web_gallery_dialog.last_error = Some(message);
            return;
        }
        let targets = self.web_gallery_target_entries();
        if targets.is_empty() {
            self.web_gallery_dialog.last_error =
                Some(tr("No photos available to export in the current Library scope.").to_owned());
            return;
        }

        let options = self.web_gallery_dialog.options.clone();
        let total = targets.len();
        self.web_gallery_dialog.exporting = true;
        self.web_gallery_dialog.last_error = None;
        self.web_gallery_dialog.progress_text =
            Some(tr_format!("Rendering 0 of {0} photos...", total));

        let (tx, rx) = mpsc::channel();
        self.web_gallery_export_rx = Some(rx);
        let ai_cache_dir = self.ai_cache_dir.clone();
        let lens_db = Arc::clone(&self.lens_db);
        let ctx_bg = ctx.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);

        std::thread::spawn(move || {
            let _worker_guard = worker_guard;
            let protected_sources: Vec<PathBuf> = targets.iter().map(|e| e.path.clone()).collect();
            let mut gpu_slot: Option<HeadlessGpu> = None;
            let mut photos = Vec::with_capacity(total);
            for (idx, entry) in targets.into_iter().enumerate() {
                let _ = tx.send(WebGalleryJobMsg::Progress(tr_format!(
                    "Rendering photo {0} of {1}: {2}",
                    idx + 1,
                    total,
                    entry.file_name
                )));
                ctx_bg.request_repaint();

                match render_developed_photo_rgba8_with_gpu_strict(
                    &mut gpu_slot,
                    &entry.path,
                    options.full_max_edge,
                    &ai_cache_dir,
                    &lens_db,
                ) {
                    Ok((width, height, rgba8)) => {
                        let exif_summary = Self::build_web_gallery_exif_summary(&entry);
                        photos.push(WebGalleryPhoto {
                            file_name: entry.file_name,
                            title: entry.title,
                            caption: entry.caption,
                            exif_summary,
                            width,
                            height,
                            rgba8,
                        });
                    }
                    Err(err) => {
                        let _ = tx.send(WebGalleryJobMsg::Done(Err(tr_format!(
                            "Failed to render {0} for Web Gallery: {1}",
                            entry.file_name,
                            err
                        ))));
                        ctx_bg.request_repaint();
                        return;
                    }
                }
            }

            if photos.is_empty() {
                let _ = tx.send(WebGalleryJobMsg::Done(Err(tr(
                    "Could not render any photos for the web gallery.",
                )
                .to_owned())));
                ctx_bg.request_repaint();
                return;
            }

            let _ = tx.send(WebGalleryJobMsg::Progress(tr_format!(
                "Writing HTML Web Gallery ({0} photos)...",
                photos.len()
            )));
            ctx_bg.request_repaint();

            let count = photos.len();
            let result =
                export_html_web_gallery_checked(&options, &photos, &output_dir, &protected_sources)
                    .map(|index_html| (index_html, count))
                    .map_err(|e| e.to_string());
            let _ = tx.send(WebGalleryJobMsg::Done(result));
            ctx_bg.request_repaint();
        });
    }
}
