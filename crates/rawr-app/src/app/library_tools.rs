use super::RawrApp;
use super::color_proof::rgba8_to_rgb8;
use super::decode_gpu::load_active_ai_decoded_for_sidecar_checked;
use super::types::{
    ActiveWorkerGuard, BULK_EDIT_ASYNC_THRESHOLD, BulkEditOutcome, ExternalEditResult,
    PendingPreviewBuild, PreviewBuildMsg, SmartPreviewBuildResult,
};
use super::ui_shortcuts_menus::open_in_os_default;
use crate::batch_dialogs::FocusCullEntry;
use crate::i18n::tr;
use crate::library_view::PainterMode;
use egui::Context;
use rawr_catalog::{CatalogFilter, CatalogScope, load_sidecar_checked};
use rawr_color::OutputColorSpace;
use rawr_core::{PhotoCuration, PickFlag};
use rawr_decode::DecodeChain;
use rawr_export::{
    ExportDestinationInput, ExportFormat, ExportSettings, MetadataPolicy, OutputSharpening,
    RenderedImageBuffer, ResizeMode, WatermarkSettings, export_rendered_image_to_path,
    extract_source_exif_bytes, try_plan_batch_export_paths,
};
use rawr_gpu::HeadlessGpu;
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};

impl RawrApp {
    pub(super) fn toggle_quick_collection_paths(&mut self, paths: &[PathBuf]) {
        if paths.is_empty() {
            return;
        }
        // If any target is not yet in the Quick Collection, add all; otherwise remove all.
        let mut any_missing = false;
        for path in paths {
            let in_qc = if self.selected.as_deref() == Some(path.as_path()) {
                self.sidecar.curation.in_quick_collection
            } else {
                self.all
                    .iter()
                    .find(|e| &e.path == path)
                    .or_else(|| self.entries.iter().find(|e| &e.path == path))
                    .map(|e| e.in_quick_collection)
                    .unwrap_or_else(|| load_sidecar_checked(path).doc.curation.in_quick_collection)
            };
            if !in_qc {
                any_missing = true;
                break;
            }
        }
        let target_state = any_missing;
        let mut updated = 0usize;
        for path in paths {
            let json_committed = if self.selected.as_deref() == Some(path.as_path()) {
                let prev = self.sidecar.curation.in_quick_collection;
                self.sidecar.curation.in_quick_collection = target_state;
                match self.try_persist_staged() {
                    Ok(()) => true,
                    Err(err) if err.json_committed() => true,
                    Err(_) => {
                        self.sidecar.curation.in_quick_collection = prev;
                        false
                    }
                }
            } else {
                match self.update_non_active_curation_guarded_staged(path, |c| {
                    c.in_quick_collection = target_state;
                }) {
                    Ok(()) => true,
                    Err(err) if err.json_committed() => {
                        self.error = Some(err.to_string());
                        true
                    }
                    Err(e) => {
                        self.error = Some(e.to_string());
                        false
                    }
                }
            };
            // Synchronize SQLite Quick Collection membership whenever `.rawr.json` committed.
            if json_committed {
                if let Err(e) = self.catalog.set_quick_collection(path, target_state) {
                    self.error = Some(e.to_string());
                } else {
                    updated += 1;
                }
            }
        }
        self.refresh();
        if updated > 0 {
            self.status_banner = Some(if target_state {
                tr_format!("Added {0} photo(s) to Quick Collection.", updated)
            } else {
                tr_format!("Removed {0} photo(s) from Quick Collection.", updated)
            });
        }
    }

    pub(super) fn clear_quick_collection(&mut self) {
        let qc_filter = CatalogFilter {
            collapse_stacks: false,
            ..Default::default()
        };
        let qc_paths: Vec<PathBuf> = match self
            .catalog
            .query_scope(&CatalogScope::QuickCollection, &qc_filter)
        {
            Ok(entries) => entries.into_iter().map(|e| e.path).collect(),
            Err(e) => {
                tracing::warn!("Failed to query Quick Collection before clearing: {e}");
                self.error = Some(tr_format!("Could not query Quick Collection: {0}", e));
                return;
            }
        };
        let mut sidecar_errors = 0usize;
        for path in &qc_paths {
            if self.selected.as_deref() == Some(path.as_path()) {
                let prev = self.sidecar.curation.in_quick_collection;
                self.sidecar.curation.in_quick_collection = false;
                let committed = match self.try_persist_staged() {
                    Ok(()) => true,
                    Err(e) if e.json_committed() => {
                        tracing::warn!(
                            "Quick Collection JSON cleared, but secondary sync failed for {}: {e}",
                            path.display()
                        );
                        sidecar_errors += 1;
                        true
                    }
                    Err(e) => {
                        self.sidecar.curation.in_quick_collection = prev;
                        tracing::warn!(
                            "Failed to clear Quick Collection sidecar flag for {}: {e}",
                            path.display()
                        );
                        sidecar_errors += 1;
                        false
                    }
                };
                if committed && let Err(e) = self.catalog.set_quick_collection(path, false) {
                    tracing::warn!(
                        "Failed to clear Quick Collection row for {}: {e}",
                        path.display()
                    );
                    sidecar_errors += 1;
                }
            } else {
                let committed = match self.update_non_active_curation_guarded_staged(path, |c| {
                    c.in_quick_collection = false;
                }) {
                    Ok(()) => true,
                    Err(e) if e.json_committed() => {
                        tracing::warn!(
                            "Quick Collection JSON cleared, but secondary sync failed for {}: {e}",
                            path.display()
                        );
                        sidecar_errors += 1;
                        true
                    }
                    Err(e) => {
                        tracing::warn!(
                            "Failed to clear Quick Collection flag for {}: {e}",
                            path.display()
                        );
                        sidecar_errors += 1;
                        false
                    }
                };
                if committed && let Err(e) = self.catalog.set_quick_collection(path, false) {
                    tracing::warn!(
                        "Failed to clear Quick Collection row for {}: {e}",
                        path.display()
                    );
                    sidecar_errors += 1;
                }
            }
        }
        if self.sidecar.curation.in_quick_collection {
            self.sidecar.curation.in_quick_collection = false;
            if let Some(sel) = self.selected.clone()
                && let Err(e) = self.try_persist()
            {
                self.sidecar.curation.in_quick_collection = true;
                tracing::warn!(
                    "Failed to clear active Quick Collection flag for {}: {e}",
                    sel.display()
                );
                sidecar_errors += 1;
            }
        }
        if sidecar_errors == 0 {
            if let Err(e) = self.catalog.clear_quick_collection() {
                tracing::warn!("Failed to clear Quick Collection in catalog DB: {e}");
                self.error = Some(e.to_string());
            }
        } else {
            self.error = Some(tr_format!(
                "Could not clear Quick Collection for {0} photo(s); SQLite rows were preserved for failed sidecars.",
                sidecar_errors
            ));
        }
        self.refresh();
        self.status_banner = Some(if sidecar_errors > 0 {
            tr_format!(
                "Partially cleared Quick Collection ({0} sidecar error(s)).",
                sidecar_errors
            )
        } else {
            tr("Cleared Quick Collection.").to_owned()
        });
    }

    pub(super) fn start_preview_build(&mut self, ctx: &Context) {
        if self.pending_preview_build.is_some() {
            return;
        }
        let targets: Vec<PathBuf> = self
            .entries
            .iter()
            .filter(|e| !e.is_video)
            .map(|e| e.path.clone())
            .collect();
        if targets.is_empty() {
            self.status_banner =
                Some(tr("No photos in current view to build previews for.").to_owned());
            return;
        }
        let total = targets.len();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        self.pending_preview_build = Some(PendingPreviewBuild {
            cancel_flag: Arc::clone(&cancel_flag),
            rx,
        });
        self.library_view_state.preview_build_status = Some((0, total));
        let thumb_cache = self.catalog.thumbnail_cache().clone();
        let ctx = ctx.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        std::thread::spawn(move || {
            let _worker_guard = worker_guard;
            let mut completed = 0usize;
            let mut cancelled = false;
            for (idx, path) in targets.into_iter().enumerate() {
                if cancel_flag.load(Ordering::Acquire) {
                    cancelled = true;
                    break;
                }
                if thumb_cache.get_or_generate(&path, 1600).is_some() {
                    completed += 1;
                }
                let _ = tx.send(PreviewBuildMsg::Progress(idx + 1, total));
                ctx.request_repaint();
            }
            let _ = tx.send(PreviewBuildMsg::Done {
                completed,
                total,
                cancelled,
            });
            ctx.request_repaint();
        });
    }

    pub(super) fn cancel_preview_build(&mut self) {
        if let Some(job) = &self.pending_preview_build {
            job.cancel_flag.store(true, Ordering::Release);
        }
    }

    pub(super) fn apply_metadata_preset_to_selection(
        &mut self,
        preset: &rawr_core::MetadataPreset,
    ) {
        let mut targets = self.ordered_selected_paths();
        if targets.is_empty()
            && let Some(sel) = &self.selected
        {
            targets.push(sel.clone());
        }
        if targets.is_empty() {
            self.status_banner = Some(tr("Select a photo to apply a metadata preset.").to_owned());
            return;
        }
        if targets.len() > BULK_EDIT_ASYNC_THRESHOLD {
            if !self.can_start_bulk_edit() {
                return;
            }
            let total = targets.len();
            let mut active_saved = 0usize;
            let mut active_error = None;
            if let Some(sel) = self.selected.clone()
                && targets.iter().any(|p| p == &sel)
            {
                preset.apply_to(&mut self.sidecar.curation);
                match self.try_persist() {
                    Ok(()) => {
                        active_saved = 1;
                    }
                    Err(e) => {
                        active_error = Some(e);
                    }
                }
                targets.retain(|p| p != &sel);
            }
            let preset = preset.clone();
            let bg_targets = targets.clone();
            self.spawn_bulk_edit(&bg_targets, total, move |svc| {
                let mut count = active_saved;
                let mut first_error = active_error;
                let mut modified_paths = Vec::with_capacity(targets.len());
                for path in targets {
                    match svc.update_curation_quick(&path, |c| {
                        preset.apply_to(c);
                    }) {
                        Ok(_) => {
                            count += 1;
                            modified_paths.push(path);
                        }
                        Err(e) => {
                            if first_error.is_none() {
                                first_error = Some(tr_format!(
                                    "Could not apply metadata preset to {0} - {1}",
                                    path.display(),
                                    e
                                ));
                            }
                        }
                    }
                }
                BulkEditOutcome {
                    summary: tr_format!(
                        "Applied metadata preset \"{0}\" to {1} photo(s).",
                        preset.name,
                        count
                    ),
                    first_error,
                    modified_paths,
                }
            });
            return;
        }
        let mut count = 0usize;
        for path in &targets {
            if self.selected.as_deref() == Some(path.as_path()) {
                preset.apply_to(&mut self.sidecar.curation);
                if self.try_persist().is_ok() {
                    count += 1;
                }
            } else if let Err(e) = self.update_non_active_curation_guarded(path, |c| {
                preset.apply_to(c);
            }) {
                self.error = Some(e);
            } else {
                count += 1;
            }
        }
        self.refresh();
        if count > 0 {
            self.status_banner = Some(tr_format!(
                "Applied metadata preset \"{0}\" to {1} photo(s).",
                preset.name,
                count
            ));
        }
    }

    pub(super) fn apply_painter_to_photo(&mut self, path: &Path) {
        match self.library_view_state.painter_mode {
            PainterMode::Off => {}
            PainterMode::Rating => {
                let rating = self.library_view_state.painter_rating.min(5);
                if self.curate(Some(path), |c| c.rating = rating).is_ok() {
                    self.status_banner = Some(tr_format!("Painted {0}-star rating.", rating));
                }
            }
            PainterMode::Flag => {
                let flag = self.library_view_state.painter_flag;
                if self.curate(Some(path), |c| c.flag = flag).is_ok() {
                    let label = match flag {
                        PickFlag::Picked => tr("Picked"),
                        PickFlag::Rejected => tr("Rejected"),
                        PickFlag::Unflagged => tr("Unflagged"),
                    };
                    self.status_banner = Some(tr_format!("Painted flag: {0}.", label));
                }
            }
            PainterMode::Label => {
                let color = self.library_view_state.painter_label;
                if self.curate(Some(path), |c| c.color_label = color).is_ok() {
                    self.status_banner = Some(tr_format!(
                        "Painted color label: {0}.",
                        tr(color.to_xmp_str().unwrap_or("None"))
                    ));
                }
            }
            PainterMode::Keyword => {
                let kw = self.library_view_state.painter_keyword.trim().to_owned();
                if kw.is_empty() {
                    self.status_banner =
                        Some(tr("Enter a keyword in the Painter bar first.").to_owned());
                    return;
                }
                if self
                    .curate(Some(path), |c| {
                        if !c.keywords.iter().any(|k| k.eq_ignore_ascii_case(&kw)) {
                            c.keywords.push(kw.clone());
                        }
                    })
                    .is_ok()
                {
                    self.status_banner = Some(tr_format!("Painted keyword \"{0}\".", kw));
                }
            }
            PainterMode::Preset => {
                let Some(preset) = self
                    .develop_state
                    .presets
                    .get(self.library_view_state.painter_preset_idx)
                    .cloned()
                else {
                    self.status_banner =
                        Some(tr("No preset selected for Painter tool.").to_owned());
                    return;
                };
                if self.selected.as_deref() == Some(path) {
                    preset.apply_to(&mut self.recipe);
                    self.push_history_with_label(
                        self.recipe.clone(),
                        tr_format!("Paint Preset: {0}", preset.name),
                    );
                    self.sidecar.active_recipe_mut().clone_from(&self.recipe);
                    self.gpu_dirty = true;
                    if self.try_persist().is_err() {
                        return;
                    }
                } else {
                    if let Err(e) = self.edit_non_active_sidecar_guarded(path, |doc| {
                        preset.apply_to(doc.active_recipe_mut());
                    }) {
                        self.error = Some(tr_format!(
                            "Could not paint preset onto {0} - {1}",
                            path.display(),
                            e
                        ));
                        return;
                    }
                    self.refresh();
                }
                self.status_banner = Some(tr_format!("Painted preset \"{0}\".", preset.name));
            }
        }
    }

    pub(super) fn move_photos_to_dest(&mut self, paths: &[PathBuf], dest: &Path, ctx: &Context) {
        self.last_ctx = Some(ctx.clone());
        self.start_relocation(super::relocation::Relocation::Move(
            paths.to_vec(),
            dest.to_owned(),
        ));
    }

    pub(super) fn apply_keyword_to_selection(&mut self, keyword: &str) {
        let trimmed = keyword.trim();
        if trimmed.is_empty() {
            return;
        }
        let mut targets = self.ordered_selected_paths();
        if targets.is_empty()
            && let Some(sel) = &self.selected
        {
            targets.push(sel.clone());
        }
        if targets.is_empty() {
            return;
        }
        if targets.len() > BULK_EDIT_ASYNC_THRESHOLD {
            if !self.can_start_bulk_edit() {
                return;
            }
            let total = targets.len();
            let mut active_saved = 0usize;
            let mut active_error = None;
            if let Some(sel) = self.selected.clone()
                && targets.iter().any(|p| p == &sel)
            {
                if !self
                    .sidecar
                    .curation
                    .keywords
                    .iter()
                    .any(|k| k.eq_ignore_ascii_case(trimmed))
                {
                    self.sidecar.curation.keywords.push(trimmed.to_owned());
                }
                match self.try_persist() {
                    Ok(()) => {
                        active_saved = 1;
                    }
                    Err(e) => {
                        active_error = Some(e);
                    }
                }
                targets.retain(|p| p != &sel);
            }
            let kw = trimmed.to_owned();
            let bg_targets = targets.clone();
            self.spawn_bulk_edit(&bg_targets, total, move |svc| {
                let mut tagged = active_saved;
                let mut first_error = active_error;
                let mut modified_paths = Vec::with_capacity(targets.len());
                for path in targets {
                    match svc.update_curation_quick(&path, |c| {
                        if !c.keywords.iter().any(|k| k.eq_ignore_ascii_case(&kw)) {
                            c.keywords.push(kw.clone());
                        }
                    }) {
                        Ok(_) => {
                            tagged += 1;
                            modified_paths.push(path);
                        }
                        Err(e) => {
                            if first_error.is_none() {
                                first_error =
                                    Some(tr_format!("Could not tag {0} - {1}", path.display(), e));
                            }
                        }
                    }
                }
                BulkEditOutcome {
                    summary: tr_format!("Tagged \"{0}\" on {1} photo(s).", kw, tagged),
                    first_error,
                    modified_paths,
                }
            });
            return;
        }
        let mut tagged = 0usize;
        for path in &targets {
            let add_kw = |c: &mut PhotoCuration| {
                if !c.keywords.iter().any(|k| k.eq_ignore_ascii_case(trimmed)) {
                    c.keywords.push(trimmed.to_owned());
                }
            };
            if self.selected.as_deref() == Some(path.as_path()) {
                add_kw(&mut self.sidecar.curation);
                if self.try_persist().is_ok() {
                    tagged += 1;
                }
            } else {
                match self.update_non_active_curation_guarded(path, add_kw) {
                    Ok(()) => tagged += 1,
                    Err(e) => self.error = Some(e),
                }
            }
        }
        self.refresh();
        if tagged > 0 {
            self.status_banner = Some(tr_format!(
                "Tagged \"{0}\" on {1} photo(s).",
                trimmed,
                tagged
            ));
        }
    }

    pub(super) fn build_smart_previews_for_paths(
        &mut self,
        requested: Vec<PathBuf>,
        ctx: &Context,
    ) {
        if self.pending_smart_preview_build.is_some() {
            self.status_banner = Some(tr("Smart Preview build is already running...").into());
            return;
        }
        let targets: Vec<PathBuf> = if !requested.is_empty() {
            requested
        } else {
            let sel = self.ordered_selected_paths();
            if !sel.is_empty() {
                sel
            } else {
                self.entries
                    .iter()
                    .filter(|e| !e.is_video)
                    .map(|e| e.path.clone())
                    .collect()
            }
        };
        if targets.is_empty() {
            self.status_banner = Some(tr("No photos selected for Smart Previews.").into());
            return;
        }
        let cache_root = self.catalog.cache_root().to_path_buf();
        let total = targets.len();
        let (tx, rx) = mpsc::channel();
        self.pending_smart_preview_build = Some(rx);
        self.status_banner = Some(tr_format!("Building {0} Smart Preview(s)...", total));
        let ctx_bg = ctx.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        std::thread::spawn(move || {
            let _worker_guard = worker_guard;
            let mut built_paths = Vec::with_capacity(targets.len());
            let mut failed = 0usize;
            for path in targets {
                match rawr_catalog::build_smart_preview(&cache_root, &path, 2560) {
                    Ok(_) => built_paths.push(path),
                    Err(e) => {
                        tracing::warn!("Smart Preview failed for {}: {e}", path.display());
                        failed += 1;
                    }
                }
            }
            let _ = tx.send(SmartPreviewBuildResult {
                built_paths,
                failed,
            });
            ctx_bg.request_repaint();
        });
    }

    pub(super) fn edit_in_external_editor(&mut self, path: PathBuf, ctx: &Context) {
        if self.pending_external_edit.is_some() {
            self.status_banner = Some(tr("External editor export is already running...").into());
            return;
        }
        let is_active = self.selected.as_deref() == Some(path.as_path());
        if is_active && let Some(err) = &self.sidecar_load_error {
            self.error = Some(err.clone());
            return;
        }
        let active_sidecar = is_active.then(|| self.sidecar.clone());
        let active_recipe = is_active.then(|| self.recipe.clone());
        let ai_cache_dir = self.ai_cache_dir.clone();
        let entry = self
            .all
            .iter()
            .find(|e| e.path == path)
            .or_else(|| self.entries.iter().find(|e| e.path == path))
            .cloned();
        let lens_db = Arc::clone(&self.lens_db);
        let (tx, rx) = mpsc::channel();
        self.pending_external_edit = Some(rx);
        self.error = None;
        self.status_banner = Some(tr("Rendering 16-bit TIFF for external editor...").into());
        let ctx_bg = ctx.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        std::thread::spawn(move || {
            let _worker_guard = worker_guard;
            let res: Result<ExternalEditResult, String> = (|| {
                let sidecar = if let Some(sc) = active_sidecar {
                    sc
                } else {
                    let checked = load_sidecar_checked(&path);
                    if let Some(err) = checked.rawr_json_error {
                        return Err(tr_format!(
                            "Could not load sidecar for {0}: {1}",
                            path.display(),
                            err
                        ));
                    }
                    checked.doc
                };
                let recipe = active_recipe.unwrap_or_else(|| sidecar.active_recipe().clone());
                let ai_decoded =
                    load_active_ai_decoded_for_sidecar_checked(&sidecar, &path, &ai_cache_dir)?;
                let decoded = match ai_decoded {
                    Some(img) => img,
                    None => {
                        if !path.is_file() {
                            return Err(tr_format!(
                                "Original photo {0} is offline or missing; refusing to create a 16-bit external edit copy from a Smart Preview.",
                                path.display()
                            ));
                        }
                        DecodeChain::new().decode_path(&path).map_err(|e| {
                            tr_format!(
                                "Could not decode {0} for external editing: {1}",
                                path.display(),
                                e
                            )
                        })?
                    }
                };
                let mut gpu = HeadlessGpu::with_lens_db(lens_db).map_err(|e| {
                    tr_format!(
                        "Could not initialize GPU for 16-bit external edit copy: {0}",
                        e
                    )
                })?;
                let (w, h, rgba16_srgb) = gpu
                    .pipeline
                    .try_render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, &decoded, &recipe)
                    .map_err(|e| {
                        tr_format!(
                            "Failed to render full-resolution 16-bit TIFF copy for external edit: {0}",
                            e
                        )
                    })?;
                let parent = path
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or_else(|| Path::new("."));
                let stem = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("photo");
                let edit_stem = format!("{stem}_Edit");
                let mut metadata = Self::build_export_metadata(
                    Some(&path),
                    entry.as_ref(),
                    &sidecar,
                    Some(&decoded),
                );
                metadata.source_exif_raw = extract_source_exif_bytes(&path);
                let settings = ExportSettings {
                    format: ExportFormat::Tiff16,
                    jpeg_quality: 95,
                    color_space: OutputColorSpace::Srgb,
                    resize: ResizeMode::Original,
                    sharpening: OutputSharpening::None,
                    metadata_policy: MetadataPolicy::KeepAll,
                    output_dir: parent.to_path_buf(),
                    filename_template: edit_stem.clone(),
                    embed_icc: true,
                    watermark: WatermarkSettings::default(),
                };
                let planned = try_plan_batch_export_paths(
                    &[ExportDestinationInput {
                        source_name: &edit_stem,
                        source_path: Some(&path),
                    }],
                    &settings,
                )
                .map_err(|e| tr_format!("Edit In External failed: {0}", e))?;
                let dest_path = planned
                    .into_iter()
                    .next()
                    .unwrap_or_else(|| parent.join(format!("{edit_stem}.tif")));
                let buf = RenderedImageBuffer {
                    width: w,
                    height: h,
                    rgba16_srgb,
                };
                let tif_path = export_rendered_image_to_path(
                    &buf,
                    &dest_path,
                    Some(&path),
                    &settings,
                    Some(&metadata),
                )
                .map_err(|e| tr_format!("Edit In External failed: {0}", e))?;
                let open_warning = open_in_os_default(&tif_path)
                    .err()
                    .map(|e| tr_format!("could not launch external editor: {0}", e));
                Ok(ExternalEditResult {
                    original_path: path,
                    tif_path,
                    open_warning,
                })
            })();
            let _ = tx.send(res);
            ctx_bg.request_repaint();
        });
    }

    pub(super) fn run_ai_focus_cull(&mut self, ctx: &Context) {
        if self.pending_focus_cull.is_some() {
            self.status_banner = Some(tr("AI Focus & Blink analysis is already running...").into());
            return;
        }
        let cache = self.catalog.thumbnail_cache().clone();
        let candidates: Vec<(PathBuf, String)> = self
            .entries
            .iter()
            .filter(|e| !e.is_video)
            .map(|e| (e.path.clone(), e.file_name.clone()))
            .collect();
        let count = candidates.len();
        let (tx, rx) = mpsc::channel();
        self.pending_focus_cull = Some((self.scope_session_id, rx));
        self.status_banner = Some(tr_format!(
            "Analyzing focus & blinks for {0} photo(s)...",
            count
        ));
        let ctx_bg = ctx.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        std::thread::spawn(move || {
            let _worker_guard = worker_guard;
            let results: Vec<FocusCullEntry> = candidates
                .par_iter()
                .filter_map(|(path, file_name)| {
                    let thumb = cache.get_or_generate(path, 384)?;
                    let rgb8 = rgba8_to_rgb8(&thumb.rgba);
                    let q = rawr_ai::evaluate_photo_quality(&rgb8, thumb.width, thumb.height);
                    Some(FocusCullEntry {
                        path: path.clone(),
                        file_name: file_name.clone(),
                        focus_score: q.focus_score,
                        is_blurry: q.is_blurry,
                        possible_blink: q.possible_blink,
                    })
                })
                .collect();
            let _ = tx.send(results);
            ctx_bg.request_repaint();
        });
    }

    pub(super) fn run_duplicate_finder(&mut self, ctx: &Context) {
        if self.pending_duplicate_scan.is_some() {
            self.status_banner = Some(tr("Duplicate scan is already running...").into());
            return;
        }
        let cache = self.catalog.thumbnail_cache().clone();
        let paths: Vec<PathBuf> = self
            .entries
            .iter()
            .filter(|e| !e.is_video)
            .map(|e| e.path.clone())
            .collect();
        let count = paths.len();
        let (tx, rx) = mpsc::channel();
        self.pending_duplicate_scan = Some((self.scope_session_id, rx));
        self.status_banner = Some(tr_format!("Scanning {0} photo(s) for duplicates...", count));
        let ctx_bg = ctx.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        std::thread::spawn(move || {
            let _worker_guard = worker_guard;
            let hashes: Vec<(PathBuf, u64)> = paths
                .par_iter()
                .filter_map(|path| {
                    let thumb = cache.get_or_generate(path, 384)?;
                    let rgb8 = rgba8_to_rgb8(&thumb.rgba);
                    let hash = rawr_ai::compute_dhash64(&rgb8, thumb.width, thumb.height);
                    Some((path.clone(), hash))
                })
                .collect();
            let groups = rawr_ai::group_visual_duplicates(&hashes, 8);
            let _ = tx.send(groups);
            ctx_bg.request_repaint();
        });
    }
}
