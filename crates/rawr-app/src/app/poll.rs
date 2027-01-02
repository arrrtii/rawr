use super::RawrApp;
use super::types::{
    AiCacheLoadOutcome, BulkEditOutcome, FaceDownloadMsg, FsRescanErr, FsRescanKind,
    FsRescanOutcome, FsRescanResult, GeocodeResult, ModelDownloadTarget, PreviewBuildMsg,
};
use crate::i18n::tr;
use egui::Context;
use rawr_ai::{AiError, FaceModelId};
use rawr_catalog::load_sidecar_checked;
use rawr_gpu::RawrGpuPipeline;
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

impl RawrApp {
    pub(super) fn poll(&mut self, ctx: &Context) {
        self.poll_brush_save(ctx);
        if self.pending_relocation.is_some() {
            self.poll_relocation(ctx);
            return;
        }
        if self.import_dialog.move_pending() {
            if let Some(done) = self.import_dialog.poll(ctx) {
                self.handle_import_completion(done, ctx);
            }
            ctx.request_repaint_after(Duration::from_millis(50));
            return;
        }
        self.poll_catalog_and_fs(ctx);
        self.poll_ai_and_merges(ctx);
        self.poll_compose_and_lensfun();
        self.poll_batch_and_map(ctx);
        self.poll_tether_and_video(ctx);
        self.poll_publish_and_jobs(ctx);
        self.poll_finalize(ctx);
    }

    fn poll_catalog_and_fs(&mut self, ctx: &Context) {
        self.last_ctx = Some(ctx.clone());
        if !self.fs_wake_registered {
            let ctx_wake = ctx.clone();
            self.catalog.set_fs_wake_callback(Some(Arc::new(move || {
                ctx_wake.request_repaint();
            })));
            self.fs_wake_registered = true;
        }
        for path in crate::macos_open::take_pending_paths() {
            self.open(path, ctx);
        }
        for cmd in crate::macos_menu::take_pending_commands() {
            self.handle_mac_menu_command(cmd, ctx);
        }
        self.thumbs.poll_uploads(ctx);
        if let Some(done) = self.import_dialog.poll(ctx) {
            self.handle_import_completion(done, ctx);
        }
        if self.pending_fs_rescan.is_none()
            && self.pending_bulk_edit.is_none()
            && let Some(dir) = self.catalog.active_folder().map(Path::to_path_buf)
            && self.catalog.take_fs_dirty()
        {
            let include_subfolders = self.include_subfolders;
            self.spawn_fs_rescan(dir, include_subfolders, FsRescanKind::Watcher, ctx);
        }
        let mut fs_rescan_done: Option<(u64, FsRescanResult)> = None;
        if let Some((sid, rx)) = &self.pending_fs_rescan {
            let sid = *sid;
            match rx.try_recv() {
                Ok(res) => fs_rescan_done = Some((sid, res)),
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pending_fs_rescan = None;
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((sid, done)) = fs_rescan_done {
            self.pending_fs_rescan = None;
            if sid == self.scope_session_id
                && self.catalog.active_folder() == Some(done.dir.as_path())
            {
                match done.outcome {
                    FsRescanOutcome::Scan(scan_result) => {
                        match scan_result {
                            Ok(count) => {
                                if matches!(done.kind, FsRescanKind::Subfolders { .. }) {
                                    self.error = None;
                                    self.status_banner = Some(tr_format!(
                                        "Scanned {0} photo(s) including subfolders.",
                                        count
                                    ));
                                }
                            }
                            Err(FsRescanErr::Stale) => {
                                tracing::debug!(
                                    "Discarded stale folder rescan for {} due to concurrent catalog mutation",
                                    done.dir.display()
                                );
                            }
                            Err(FsRescanErr::Other(e)) => {
                                tracing::warn!(
                                    "Background folder rescan failed for {}: {e}",
                                    done.dir.display()
                                );
                                self.error = Some(e);
                            }
                        }
                        self.subfolders = done.subfolders;
                        self.refresh();
                        if matches!(
                            done.kind,
                            FsRescanKind::Subfolders {
                                select_if_missing: true
                            }
                        ) && !self
                            .entries
                            .iter()
                            .any(|e| Some(&e.path) == self.selected.as_ref())
                        {
                            self.select(self.entries.first().map(|e| e.path.clone()), ctx);
                        }
                    }
                    FsRescanOutcome::Sync(sync_result) => match sync_result {
                        Ok(report) => {
                            self.subfolders = done.subfolders;
                            self.refresh();
                            self.error = None;
                            self.status_banner = Some(tr_format!(
                                "Synced folder: {0} added, {1} removed ({2} total).",
                                report.added,
                                report.removed,
                                report.total
                            ));
                        }
                        Err(FsRescanErr::Stale) => {
                            self.subfolders = done.subfolders;
                            self.refresh();
                            self.status_banner = Some(
                                tr("Folder sync skipped due to concurrent edits; try syncing again.")
                                    .to_owned(),
                            );
                        }
                        Err(FsRescanErr::Other(e)) => {
                            self.error = Some(tr_format!("Folder sync failed: {0}", e));
                        }
                    },
                }
            }
        }
        if self.tether_state.active || !self.pending_tether_captures.is_empty() {
            ctx.request_repaint_after(Duration::from_millis(500));
            let mut incoming: Vec<PathBuf> = self.pending_tether_captures.drain(..).collect();
            if let Some(rx) = &self.tether_rx {
                while let Ok(p) = rx.try_recv() {
                    incoming.push(p);
                }
            }
            for p in incoming {
                self.ingest_tether_capture(p, ctx);
            }
        }
        if let Some((session_id, rx)) = &self.pending {
            let sid = *session_id;
            match rx.try_recv() {
                Ok(Ok(bundle)) => {
                    self.pending = None;
                    if sid == self.photo_session_id {
                        let ai_already_resolved = bundle.active_ai_layer.is_some()
                            || self.enabled_ai_layer_specs().is_empty();
                        self.accept_decoded_source(
                            bundle.raw_image,
                            bundle.active_ai_layer,
                            ai_already_resolved,
                            bundle.is_proxy,
                            ctx,
                        );
                    }
                }
                Ok(Err(e)) => {
                    self.pending = None;
                    if sid == self.photo_session_id {
                        self.error = Some(e);
                    }
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pending = None;
                    if sid == self.photo_session_id {
                        self.error = Some(tr("Decoder stopped unexpectedly").into());
                    }
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        let mut ai_cache_load_done: Option<(u64, Option<PathBuf>, AiCacheLoadOutcome)> = None;
        if let Some(job) = &self.pending_ai_cache_load {
            match job.rx.try_recv() {
                Ok(outcome) => {
                    ai_cache_load_done = Some((job.session_id, job.target_path.clone(), outcome));
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pending_ai_cache_load = None;
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((sid, target_path, outcome)) = ai_cache_load_done {
            self.pending_ai_cache_load = None;
            if sid == self.photo_session_id && target_path == self.selected {
                match outcome.toggled_kind {
                    Some(kind) => match outcome.result {
                        Ok(preloaded) => {
                            self.set_ai_layer_enabled_flag(kind, true);
                            let saved_ok = self.try_persist().is_ok();
                            self.apply_resolved_ai_layer_with_preloaded(preloaded);
                            if saved_ok {
                                self.error = None;
                                self.status_banner =
                                    Some(tr_format!("{0} layer enabled.", tr(kind.label())));
                            }
                        }
                        Err(e) => {
                            self.set_ai_layer_enabled_flag(kind, false);
                            let _ = self.try_persist();
                            self.request_resolve_active_ai_layer(ctx);
                            self.error = Some(tr_format!(
                                "Cached {0} layer unavailable: {1}",
                                tr(kind.label()),
                                e
                            ));
                        }
                    },
                    None => match outcome.result {
                        Ok(Some((kind, img))) => {
                            self.apply_resolved_ai_layer_with_preloaded(Some((kind, img)));
                        }
                        Ok(None) => {
                            if let Some(orig) = self.raw_original_decoded.clone() {
                                self.decoded = Some(orig);
                                self.bump_compose_base_revision();
                                self.render_image(true);
                            }
                        }
                        Err(e) => {
                            tracing::warn!("Background AI cache layer load failed: {e}");
                        }
                    },
                }
            }
        }
        let mut bulk_edit_done: Option<(u64, BulkEditOutcome)> = None;
        if let Some(bulk) = &self.pending_bulk_edit {
            let sid = bulk.scope_session_id;
            match bulk.rx.try_recv() {
                Ok(outcome) => bulk_edit_done = Some((sid, outcome)),
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pending_bulk_edit = None;
                    self.batch_history.poll();
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((sid, outcome)) = bulk_edit_done {
            self.pending_bulk_edit = None;
            self.batch_history.poll();
            if sid == self.scope_session_id {
                let _ = self.catalog.take_fs_dirty();
                if let Some(sel) = self.selected.clone()
                    && outcome
                        .modified_paths
                        .iter()
                        .any(|p| super::batch_denoise::paths_match_identity(p, &sel))
                    && !self.sidecar_dirty
                    && self.sidecar_load_error.is_none()
                    && self.sidecar.active_recipe() == &self.recipe
                {
                    let loaded = load_sidecar_checked(&sel);
                    if let Some(err) = loaded.rawr_json_error {
                        let msg = err.to_string();
                        self.sidecar_load_error = Some(msg.clone());
                        self.error = Some(msg);
                    } else {
                        let reloaded = loaded.doc;
                        let recipe_changed = reloaded.active_recipe() != &self.recipe;
                        self.sidecar = reloaded;
                        if recipe_changed {
                            self.recipe = self.sidecar.active_recipe().clone();
                            self.push_history_with_label(
                                self.recipe.clone(),
                                tr("Bulk Update").to_owned(),
                            );
                            self.gpu_dirty = true;
                            self.bump_compose_base_revision();
                        }
                    }
                }
                self.refresh();
                if let Some(err) = outcome.first_error {
                    self.error = Some(err);
                }
                self.status_banner = Some(outcome.summary);
            } else {
                ctx.request_repaint();
            }
        }
    }

    fn poll_batch_and_map(&mut self, ctx: &Context) {
        self.poll_batch_denoise(ctx);
        let mut gen_fill_del_done: Option<(String, Result<(), String>)> = None;
        if let Some(rx) = &self.pending_gen_fill_delete {
            match rx.try_recv() {
                Ok(outcome) => gen_fill_del_done = Some(outcome),
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pending_gen_fill_delete = None;
                    self.start_next_model_download(ctx);
                    self.error = Some(tr("Model deletion worker stopped unexpectedly.").to_owned());
                }
                Err(mpsc::TryRecvError::Empty) => {
                    ctx.request_repaint_after(Duration::from_millis(80));
                }
            }
        }
        if let Some((name, res)) = gen_fill_del_done {
            self.pending_gen_fill_delete = None;
            self.start_next_model_download(ctx);
            self.develop_state.invalidate_model_status_cache();
            match res {
                Ok(()) => {
                    self.error = None;
                    self.status_banner = Some(tr_format!("Removed {0}.", name));
                }
                Err(e) => {
                    self.error = Some(tr_format!("Failed to delete {0}: {1}", name, e));
                }
            }
        }
        // Poll People neural face model downloads
        let mut face_dl_progress: Option<String> = None;
        let mut face_dl_done: Option<(FaceModelId, Result<PathBuf, AiError>)> = None;
        if let Some(dl) = &self.pending_face_download {
            loop {
                match dl.rx.try_recv() {
                    Ok(FaceDownloadMsg::Progress(bytes, total)) => {
                        let mb = bytes as f64 / (1024.0 * 1024.0);
                        let label = if let Some(tot) = total.filter(|&t| t > 0) {
                            let tot_mb = tot as f64 / (1024.0 * 1024.0);
                            tr_format!(
                                "Downloading {0}: {1} / {2} MB...",
                                tr(dl.id.label()),
                                format_args!("{:.1}", mb),
                                format_args!("{:.1}", tot_mb)
                            )
                        } else {
                            tr_format!(
                                "Downloading {0}: {1} MB...",
                                tr(dl.id.label()),
                                format_args!("{:.1}", mb)
                            )
                        };
                        face_dl_progress = Some(label);
                    }
                    Ok(FaceDownloadMsg::Done(res)) => {
                        face_dl_done = Some((dl.id, res));
                        break;
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        face_dl_done = Some((
                            dl.id,
                            Err(AiError::Http(
                                tr("Face model download worker stopped unexpectedly").to_owned(),
                            )),
                        ));
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                }
            }
        }
        if let Some(status) = face_dl_progress {
            self.people_state.face_download_status = Some(status);
        }
        if let Some((id, res)) = face_dl_done {
            self.pending_face_download = None;
            self.people_state.face_download_status = None;
            self.sync_face_model_status();
            self.finish_model_download(ModelDownloadTarget::Face(id), res, ctx);
        }
        // Poll live OpenStreetMap tile downloads & upload GPU textures
        while let Ok((z, x, y, color_img)) = self.osm_rx.try_recv() {
            self.osm_in_flight.remove(&(z, x, y));
            if let Some(img) = color_img {
                self.osm_failed_tiles.remove(&(z, x, y));
                if self.map_state.osm_tile_textures.len() >= 256 {
                    self.map_state
                        .osm_tile_textures
                        .retain(|&(tz, _, _), _| tz == z);
                    if self.map_state.osm_tile_textures.len() >= 256 {
                        self.map_state.osm_tile_textures.clear();
                    }
                }
                let handle = ctx.load_texture(
                    format!("osm_{z}_{x}_{y}"),
                    img,
                    egui::TextureOptions::LINEAR,
                );
                self.map_state.osm_tile_textures.insert((z, x, y), handle);
            } else {
                let now = Instant::now();
                let entry = self.osm_failed_tiles.entry((z, x, y)).or_insert((now, 0));
                entry.0 = now;
                entry.1 = entry.1.saturating_add(1);
            }
        }
        // Poll Nominatim reverse geocoding
        let mut geocode_done: Option<GeocodeResult> = None;
        if let Some(rx) = &self.pending_geocode {
            match rx.try_recv() {
                Ok(res) => geocode_done = Some(res),
                Err(mpsc::TryRecvError::Disconnected) => {
                    geocode_done = Some(Err(
                        tr("Reverse geocoding worker stopped unexpectedly").into()
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(res) = geocode_done {
            self.pending_geocode = None;
            self.map_state.reverse_geocode_busy = false;
            match res {
                Ok((path, geo)) => {
                    let place = geo.display_name.clone();
                    if self.selected.as_deref() == Some(path.as_path()) {
                        self.map_state.last_geocode_place = Some(place.clone());
                    }
                    let city = geo.city;
                    let country = geo.country;
                    let mut curate_failed = false;
                    if (city.is_some() || country.is_some())
                        && let Err(e) = self.curate(Some(&path), |c| {
                            for tag in [city.as_deref(), country.as_deref()].into_iter().flatten() {
                                let trimmed = tag.trim();
                                if !trimmed.is_empty()
                                    && !c.keywords.iter().any(|k| k.eq_ignore_ascii_case(trimmed))
                                {
                                    c.keywords.push(trimmed.to_owned());
                                }
                            }
                        })
                    {
                        curate_failed = true;
                        self.error = Some(tr_format!(
                            "Reverse geocoded {0}, but could not save keywords: {1}",
                            place,
                            e
                        ));
                    }
                    if !curate_failed {
                        self.error = None;
                        self.status_banner = Some(tr_format!("Reverse geocoded: {0}", place));
                    }
                }
                Err(e) => {
                    self.error = Some(tr_format!("Reverse geocoding failed: {0}", e));
                }
            }
        }
        // Poll background 1:1 / Standard Preview Builder
        let mut preview_progress: Option<(usize, usize)> = None;
        let mut preview_done: Option<(usize, usize, bool)> = None;
        if let Some(job) = &self.pending_preview_build {
            loop {
                match job.rx.try_recv() {
                    Ok(PreviewBuildMsg::Progress(done, total)) => {
                        preview_progress = Some((done, total));
                    }
                    Ok(PreviewBuildMsg::Done {
                        completed,
                        total,
                        cancelled,
                    }) => {
                        preview_done = Some((completed, total, cancelled));
                        break;
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        preview_done = Some((0, 0, true));
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                }
            }
        }
        if let Some(prog) = preview_progress {
            self.library_view_state.preview_build_status = Some(prog);
        }
        if let Some((completed, total, cancelled)) = preview_done {
            self.pending_preview_build = None;
            self.library_view_state.preview_build_status = None;
            if total > 0 {
                self.status_banner = Some(if cancelled {
                    tr_format!(
                        "Preview build cancelled ({0}/{1} generated).",
                        completed,
                        total
                    )
                } else {
                    tr_format!(
                        "Built standard previews for {0}/{1} photo(s).",
                        completed,
                        total
                    )
                });
            }
        }
    }

    fn poll_finalize(&mut self, ctx: &Context) {
        if let Some(rs) = &self.render_state
            && let Some(p) = rs
                .renderer
                .write()
                .callback_resources
                .get_mut::<RawrGpuPipeline>()
            && p.poll_histogram(&rs.device, false)
        {
            ctx.request_repaint();
        }
        if !self.any_ai_task_running() {
            let (cached_onnx, _) = rawr_ai::loaded_session_stats();
            if cached_onnx > 0 {
                let _evicted = rawr_ai::evict_idle_sessions(Duration::from_secs(90));
                if rawr_ai::loaded_session_stats().0 > 0 {
                    ctx.request_repaint_after(Duration::from_secs(30));
                }
            }
        }
    }

    fn any_ai_task_running(&mut self) -> bool {
        self.pending_ai.is_some()
            || self.pending_ai_commit.is_some()
            || self.compose_ai_rx.is_some()
            || self.pending_gen_fill.is_some()
            || self.compose_export_rx.is_some()
            || self.pending_people_scan.is_some()
            || self.pending_face_scan.is_some()
            || self.pending_batch_denoise.is_some()
            || self.pending_auto_update_ai_masks
            || self.pending_publish.is_some()
            || self.web_gallery_export_rx.is_some()
            || self.export.is_running()
    }
}
