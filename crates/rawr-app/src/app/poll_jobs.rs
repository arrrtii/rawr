use super::RawrApp;
use super::types::{
    DuplicateGroups, ExternalEditResult, FaceScanResult, PublishJobMsg, SmartPreviewBuildResult,
    WebGalleryJobMsg,
};
use super::ui_shortcuts_menus::open_in_os_default;
use crate::batch_dialogs::FocusCullEntry;
use crate::export_dialog::ExportJobTarget;
use crate::i18n::tr;
use egui::Context;
use rawr_export::ExportSettings;
use std::path::PathBuf;
use std::sync::{Arc, mpsc};
use std::time::Duration;

impl RawrApp {
    pub(super) fn poll_publish_and_jobs(&mut self, ctx: &Context) {
        let mut status_snap = None;
        if let Some((_rev, _cancel, rx)) = &self.pending_publish_status_refresh {
            match rx.try_recv() {
                Ok(snap) => status_snap = Some(snap),
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pending_publish_status_refresh = None;
                }
                Err(mpsc::TryRecvError::Empty) => {
                    ctx.request_repaint_after(Duration::from_millis(80));
                }
            }
        }
        if let Some(snap) = status_snap {
            self.pending_publish_status_refresh = None;
            if snap.revision == self.publish_status_revision {
                for (sid, pending) in snap.pending_counts {
                    if let Some(svc) = self
                        .library_view_state
                        .publish_services
                        .iter_mut()
                        .find(|s| s.id == sid)
                    {
                        svc.pending_count = pending;
                    }
                }
                if snap.active_service_id == self.library_view_state.active_publish_service_id
                    && snap.active_service_id.is_some()
                {
                    self.library_view_state.active_publish_statuses = snap.active_statuses;
                    self.library_view_state.active_publish_pending_count =
                        snap.active_pending_count;
                }
                if let Some(err) = snap.error {
                    self.error = Some(err);
                }
            }
        }

        let mut publish_finished: Option<(String, bool, Vec<String>)> = None;
        let mut publish_items_marked = Vec::new();
        if let Some(job) = &self.pending_publish {
            ctx.request_repaint_after(Duration::from_millis(120));
            loop {
                match job.rx.try_recv() {
                    Ok(PublishJobMsg::Progress { done, total }) => {
                        self.library_view_state.publish_running = Some((done, total));
                    }
                    Ok(PublishJobMsg::PublishedItem {
                        service_id,
                        photo_path,
                        item_generation,
                        recipe_hash,
                        output,
                        published_mtime,
                    }) => {
                        publish_items_marked.push((
                            service_id,
                            photo_path,
                            item_generation,
                            recipe_hash,
                            output,
                            published_mtime,
                        ));
                    }
                    Ok(PublishJobMsg::Finished {
                        service_name,
                        cancelled,
                        errors,
                    }) => {
                        publish_finished = Some((service_name, cancelled, errors));
                        break;
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        publish_finished = Some((
                            tr("Publish Service").to_owned(),
                            false,
                            vec![tr("Publish worker stopped unexpectedly.").to_owned()],
                        ));
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                }
            }
        }
        for (service_id, photo_path, item_generation, recipe_hash, output, published_mtime) in
            publish_items_marked
        {
            match self.catalog.mark_publish_item_published_for_generation(
                service_id,
                &photo_path,
                item_generation,
                &recipe_hash,
                &output,
                published_mtime,
            ) {
                Ok(true) => {
                    if let Some(job) = &mut self.pending_publish {
                        job.confirmed_count += 1;
                    }
                }
                Ok(false) => {
                    if let Some(job) = &mut self.pending_publish {
                        job.stale_count += 1;
                    }
                    tracing::info!(
                        service_id,
                        item_generation,
                        photo = %photo_path.display(),
                        "Skipped stale publish completion because photo membership or publish service changed"
                    );
                }
                Err(e) => {
                    let msg = tr_format!(
                        "Failed to record publish state for {0}: {1}",
                        photo_path.display(),
                        e
                    );
                    if let Some(job) = &mut self.pending_publish {
                        job.db_errors.push(msg.clone());
                    }
                    self.error = Some(msg);
                }
            }
        }
        if let Some((service_name, cancelled, mut errors)) = publish_finished {
            let (confirmed_count, stale_count, db_errors) = self
                .pending_publish
                .take()
                .map(|job| (job.confirmed_count, job.stale_count, job.db_errors))
                .unwrap_or_default();
            errors.extend(db_errors);
            self.library_view_state.publish_running = None;
            self.refresh();
            if cancelled {
                self.status_banner = Some(tr_format!(
                    "Cancelled Publish Service \"{0}\" ({1} photo(s) confirmed).",
                    service_name,
                    confirmed_count
                ));
                if let Some(preview) = errors.first() {
                    self.error = Some(tr_format!("Publish Service error: {0}", preview));
                }
            } else if errors.is_empty() {
                self.error = None;
                self.status_banner = Some(if stale_count > 0 {
                    tr_format!(
                        "Published {0} photo(s) via \"{1}\" ({2} stale item(s) skipped).",
                        confirmed_count,
                        service_name,
                        stale_count
                    )
                } else {
                    tr_format!(
                        "Published {0} photo(s) via \"{1}\".",
                        confirmed_count,
                        service_name
                    )
                });
            } else {
                let preview = errors.first().cloned().unwrap_or_default();
                self.status_banner = Some(tr_format!(
                    "Published {0} photo(s) via \"{1}\" ({2} error(s)).",
                    confirmed_count,
                    service_name,
                    errors.len()
                ));
                self.error = Some(tr_format!("Publish Service error: {0}", preview));
            }
        }
        let mut web_gallery_done: Option<Result<(PathBuf, usize), String>> = None;
        if let Some(rx) = &self.web_gallery_export_rx {
            ctx.request_repaint_after(Duration::from_millis(120));
            loop {
                match rx.try_recv() {
                    Ok(WebGalleryJobMsg::Progress(msg)) => {
                        self.web_gallery_dialog.progress_text = Some(msg);
                    }
                    Ok(WebGalleryJobMsg::Done(res)) => {
                        web_gallery_done = Some(res);
                        break;
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        web_gallery_done = Some(Err(tr(
                            "Web Gallery export worker stopped unexpectedly.",
                        )
                        .to_owned()));
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                }
            }
        }
        if let Some(res) = web_gallery_done {
            self.web_gallery_export_rx = None;
            self.web_gallery_dialog.exporting = false;
            self.web_gallery_dialog.progress_text = None;
            match res {
                Ok((index_html, count)) => {
                    self.web_gallery_dialog.last_error = None;
                    self.web_gallery_dialog.open = false;
                    self.error = None;
                    self.status_banner =
                        Some(tr_format!("Exported HTML Web Gallery ({0} photos)", count));
                    if self.web_gallery_dialog.open_in_browser
                        && let Err(e) = open_in_os_default(&index_html)
                    {
                        self.error = Some(tr_format!(
                            "Exported gallery, but could not open {0}: {1}",
                            index_html.display(),
                            e
                        ));
                    }
                }
                Err(e) => {
                    self.web_gallery_dialog.last_error = Some(e.clone());
                    self.error = Some(tr_format!("Web Gallery export failed: {0}", e));
                }
            }
        }
        // Poll offloaded background Library / Module / Export-prep / Tether shutter jobs
        let mut face_scan_done: Option<(u64, Result<FaceScanResult, String>)> = None;
        if let Some((sid, rx)) = &self.pending_face_scan {
            let sid = *sid;
            match rx.try_recv() {
                Ok(res) => face_scan_done = Some((sid, Ok(res))),
                Err(mpsc::TryRecvError::Disconnected) => {
                    face_scan_done = Some((
                        sid,
                        Err(tr("Face scan worker stopped unexpectedly").to_owned()),
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((sid, outcome)) = face_scan_done {
            self.pending_face_scan = None;
            if sid == self.scope_session_id {
                self.people_state.scanning = false;
                self.sync_face_model_status();
                match outcome {
                    Ok(res) => {
                        if let Some(engine) = res.active_engine {
                            self.people_state.face_engine_label = engine.to_owned();
                        }
                        self.people_state.clusters = res.clusters;
                        self.error = None;
                        self.status_banner = Some(tr_format!(
                            "Face scan complete: {0} face(s) in {1} cluster(s) ({2}).",
                            res.face_count,
                            self.people_state.clusters.len(),
                            tr(&self.people_state.face_engine_label)
                        ));
                    }
                    Err(e) => {
                        self.error = Some(e);
                    }
                }
            }
        }

        let mut focus_cull_done: Option<(u64, Result<Vec<FocusCullEntry>, String>)> = None;
        if let Some((sid, rx)) = &self.pending_focus_cull {
            let sid = *sid;
            match rx.try_recv() {
                Ok(res) => focus_cull_done = Some((sid, Ok(res))),
                Err(mpsc::TryRecvError::Disconnected) => {
                    focus_cull_done = Some((
                        sid,
                        Err(tr("AI focus cull worker stopped unexpectedly").to_owned()),
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((sid, outcome)) = focus_cull_done {
            self.pending_focus_cull = None;
            if sid == self.scope_session_id {
                match outcome {
                    Ok(results) => {
                        let count = results.len();
                        self.ai_cull_dialog.open_focus_results(results);
                        self.error = None;
                        self.status_banner = Some(tr_format!(
                            "AI Focus & Blink analysis complete ({0} photos).",
                            count
                        ));
                    }
                    Err(e) => self.error = Some(e),
                }
            }
        }

        let mut dup_scan_done: Option<(u64, Result<DuplicateGroups, String>)> = None;
        if let Some((sid, rx)) = &self.pending_duplicate_scan {
            let sid = *sid;
            match rx.try_recv() {
                Ok(res) => dup_scan_done = Some((sid, Ok(res))),
                Err(mpsc::TryRecvError::Disconnected) => {
                    dup_scan_done = Some((
                        sid,
                        Err(tr("Duplicate finder worker stopped unexpectedly").to_owned()),
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((sid, outcome)) = dup_scan_done {
            self.pending_duplicate_scan = None;
            if sid == self.scope_session_id {
                match outcome {
                    Ok(groups) => {
                        let group_count = groups.len();
                        self.ai_cull_dialog.open_duplicate_results(groups);
                        self.error = None;
                        self.status_banner = Some(tr_format!(
                            "Duplicate scan complete ({0} similar group(s) found).",
                            group_count
                        ));
                    }
                    Err(e) => self.error = Some(e),
                }
            }
        }

        let mut sp_done: Option<Result<SmartPreviewBuildResult, String>> = None;
        if let Some(rx) = &self.pending_smart_preview_build {
            match rx.try_recv() {
                Ok(res) => sp_done = Some(Ok(res)),
                Err(mpsc::TryRecvError::Disconnected) => {
                    sp_done = Some(Err(
                        tr("Smart Preview builder worker stopped unexpectedly").to_owned()
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(outcome) = sp_done {
            self.pending_smart_preview_build = None;
            match outcome {
                Ok(res) => {
                    let built = res.built_paths.len();
                    for path in &res.built_paths {
                        if let Err(e) = self.catalog.db().set_has_smart_preview(path, true) {
                            tracing::warn!(
                                "Failed to mark Smart Preview flag for {}: {e}",
                                path.display()
                            );
                        }
                    }
                    self.refresh();
                    if built > 0 {
                        self.error = None;
                        self.status_banner = Some(if res.failed == 0 {
                            tr_format!("Built {0} Smart Preview(s) for offline editing.", built)
                        } else {
                            tr_format!(
                                "Built {0} Smart Preview(s) ({1} skipped).",
                                built,
                                res.failed
                            )
                        });
                    } else {
                        self.error = Some(
                            tr("Failed to build Smart Previews for the selected photos.").into(),
                        );
                    }
                }
                Err(e) => self.error = Some(e),
            }
        }

        let mut ext_edit_done: Option<Result<ExternalEditResult, String>> = None;
        if let Some(rx) = &self.pending_external_edit {
            match rx.try_recv() {
                Ok(res) => ext_edit_done = Some(res),
                Err(mpsc::TryRecvError::Disconnected) => {
                    ext_edit_done = Some(Err(tr(
                        "External editor export worker stopped unexpectedly",
                    )
                    .to_owned()));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(outcome) = ext_edit_done {
            self.pending_external_edit = None;
            match outcome {
                Ok(res) => {
                    let mut warnings = Vec::new();
                    if let Err(e) = self
                        .catalog
                        .index_paths(std::slice::from_ref(&res.tif_path))
                    {
                        tracing::warn!(
                            "Failed to index external edit TIFF {}: {e}",
                            res.tif_path.display()
                        );
                        warnings.push(tr_format!("index failed: {0}", e));
                    }
                    if let Err(e) = self
                        .catalog
                        .stack_photos(&[res.tif_path.clone(), res.original_path.clone()])
                    {
                        tracing::warn!(
                            "Failed to stack external edit TIFF {}: {e}",
                            res.tif_path.display()
                        );
                        warnings.push(tr_format!("stack failed: {0}", e));
                    } else if let Err(e) = self.catalog.promote_to_stack_top(&res.tif_path) {
                        tracing::warn!(
                            "Failed to promote external edit TIFF {}: {e}",
                            res.tif_path.display()
                        );
                        warnings.push(tr_format!("stack promote failed: {0}", e));
                    }
                    if let Some(w) = res.open_warning {
                        tracing::warn!("External editor launch warning: {w}");
                        warnings.push(w);
                    }
                    self.refresh();
                    let fname = res
                        .tif_path
                        .file_name()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| res.tif_path.display().to_string());
                    if warnings.is_empty() {
                        self.error = None;
                        self.status_banner = Some(tr_format!(
                            "Created 16-bit TIFF edit copy {0} (stacked on original).",
                            fname
                        ));
                    } else {
                        let summary = warnings.join("; ");
                        self.error = Some(tr_format!("Edit In External warning: {0}", summary));
                        self.status_banner = Some(tr_format!(
                            "Created 16-bit TIFF edit copy {0} with warning.",
                            fname
                        ));
                    }
                }
                Err(e) => self.error = Some(e),
            }
        }

        let mut mod_export_done: Option<Result<String, String>> = None;
        if let Some(rx) = &self.pending_module_export {
            match rx.try_recv() {
                Ok(res) => mod_export_done = Some(res),
                Err(mpsc::TryRecvError::Disconnected) => {
                    mod_export_done = Some(Err(tr(
                        "Print/Book export worker stopped unexpectedly",
                    )
                    .to_owned()));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(outcome) = mod_export_done {
            self.pending_module_export = None;
            match outcome {
                Ok(msg) => {
                    self.error = None;
                    self.status_banner = Some(msg);
                }
                Err(e) => self.error = Some(e),
            }
        }

        let mut dng_export_done: Option<Result<PathBuf, String>> = None;
        if let Some(rx) = &self.pending_dng_export {
            match rx.try_recv() {
                Ok(res) => dng_export_done = Some(res),
                Err(mpsc::TryRecvError::Disconnected) => {
                    dng_export_done = Some(Err(tr(
                        "Enhanced DNG export worker stopped unexpectedly",
                    )
                    .to_owned()));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(outcome) = dng_export_done {
            self.pending_dng_export = None;
            match outcome {
                Ok(out_path) => {
                    self.error = None;
                    self.status_banner = Some(tr_format!(
                        "Saved Enhanced Linear DNG to {0}.",
                        out_path.display()
                    ));
                }
                Err(e) => self.error = Some(e),
            }
        }

        let mut export_prep_done: Option<(Vec<ExportJobTarget>, ExportSettings, bool)> = None;
        if let Some(prep) = &self.pending_export_prep {
            match prep.rx.try_recv() {
                Ok(jobs) => {
                    export_prep_done =
                        Some((jobs, prep.settings.clone(), prep.include_compose_layers));
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pending_export_prep = None;
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((jobs, settings, include_compose_layers)) = export_prep_done {
            self.pending_export_prep = None;
            self.export.start_export_batch_with_settings(
                jobs,
                settings,
                include_compose_layers,
                Arc::clone(&self.lens_db),
                ctx.clone(),
            );
        }

        let mut tether_shutter_done: Option<Result<(), String>> = None;
        if let Some(rx) = &self.pending_tether_shutter {
            match rx.try_recv() {
                Ok(res) => tether_shutter_done = Some(res),
                Err(mpsc::TryRecvError::Disconnected) => {
                    tether_shutter_done = Some(Err(tr(
                        "Tether shutter command worker stopped unexpectedly",
                    )
                    .to_owned()));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(outcome) = tether_shutter_done {
            self.pending_tether_shutter = None;
            match outcome {
                Ok(()) => {
                    self.tether_state.tether_status =
                        Some(tr("Triggered tether shutter command.").to_owned());
                }
                Err(e) => {
                    tracing::warn!("Tether shutter command failed: {e}");
                    self.tether_state.tether_status = Some(e.clone());
                    self.error = Some(e);
                }
            }
        }
    }
}
