use super::RawrApp;
use super::types::{
    FsRescanErr, FsRescanKind, FsRescanOutcome, FsRescanResult, MAX_HISTORY_ENTRIES,
};
use crate::develop_panel::ActiveCanvasTool;
use crate::i18n::tr;
use crate::library_view::WorkspaceMode;
use egui::Context;
use rawr_ai::{DenoiseModelId, ModelTier};
use rawr_catalog::{
    CatalogEntry, CatalogFilter, CatalogScope, CatalogService, build_keyword_tree,
    load_sidecar_checked,
};
use rawr_core::{EditRecipe, SidecarDocument};
use rawr_decode::{RAW_EXTENSIONS, STANDARD_EXTENSIONS};
use rawr_gpu::RawrGpuPipeline;
use rawr_platform::AppPreferences;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::mpsc;

impl RawrApp {
    pub(super) fn start_session(
        &mut self,
        prefs: AppPreferences,
        ctx: &Context,
        initial: Option<PathBuf>,
    ) {
        self.include_subfolders = prefs.include_subfolders;
        self.thumb_size = prefs.thumb_size.clamp(140.0, 320.0);
        self.show_metadata_panel = prefs.show_metadata_panel;
        self.develop_state.solo_mode = prefs.solo_mode;
        self.auto_advance = prefs.auto_advance;
        self.show_left_panel = prefs.show_left_panel;
        self.show_right_panel = prefs.show_right_panel;
        self.show_filmstrip = prefs.show_filmstrip;
        match prefs.preferred_ai_tier.as_deref() {
            Some("standard") => {
                self.develop_state.model_manager.preferred_tier = ModelTier::Standard;
            }
            Some("nvidia_cuda") => {
                self.develop_state.model_manager.preferred_tier = ModelTier::NvidiaCuda;
            }
            _ => {}
        }
        if let Some(id_str) = prefs.preferred_denoise_model.as_deref()
            && let Some(id) = DenoiseModelId::from_str_opt(id_str)
        {
            self.develop_state.selected_denoise_model = id;
        }
        if let Some(preset_id) = prefs.default_export_preset_id.as_deref() {
            self.export.apply_preset_by_id(preset_id);
        }
        self.prefs = prefs;
        if let Some(path) =
            initial.or_else(|| self.prefs.last_folder.clone().filter(|p| p.is_dir()))
        {
            self.open(path, ctx);
        } else if self
            .config_dir
            .as_deref()
            .is_some_and(AppPreferences::is_first_launch)
        {
            self.mode = WorkspaceMode::Library;
            self.quick_start.show_guide();
        }
    }

    pub(super) fn sync_preferences_from_state(&mut self) -> bool {
        let mut next = self.prefs.clone();
        if let Some(dir) = self.catalog.active_folder() {
            next.last_folder = Some(dir.to_path_buf());
        }
        next.include_subfolders = self.include_subfolders;
        next.thumb_size = self.thumb_size.clamp(140.0, 320.0);
        next.show_metadata_panel = self.show_metadata_panel;
        next.solo_mode = self.develop_state.solo_mode;
        next.auto_advance = self.auto_advance;
        next.show_left_panel = self.show_left_panel;
        next.show_right_panel = self.show_right_panel;
        next.show_filmstrip = self.show_filmstrip;
        next.preferred_ai_tier = Some(
            match self.develop_state.model_manager.preferred_tier {
                ModelTier::Standard => "standard",
                ModelTier::NvidiaCuda => "nvidia_cuda",
            }
            .to_owned(),
        );
        next.preferred_denoise_model = Some(
            self.develop_state
                .selected_denoise_model
                .as_str()
                .to_owned(),
        );
        next.default_export_preset_id = self.export.active_preset_id.clone();
        let changed = next != self.prefs;
        self.prefs = next;
        changed
    }

    pub(super) fn save_preferences(&mut self) {
        self.sync_preferences_from_state();
        if self.prefs_load_error.is_some() {
            tracing::warn!(
                "Skipping automatic preferences save while preferences.json load error is active"
            );
            return;
        }
        if let Some(config_dir) = &self.config_dir
            && let Err(e) = self.prefs.save(config_dir)
        {
            tracing::warn!("Failed to persist preferences: {e}");
        }
    }

    pub(super) fn default_folder_scope(&self) -> CatalogScope {
        if let Some(dir) = self.catalog.active_folder() {
            if self.include_subfolders {
                CatalogScope::FolderRecursive(dir.to_path_buf())
            } else {
                CatalogScope::Folder(dir.to_path_buf())
            }
        } else {
            CatalogScope::AllPhotos
        }
    }

    pub(super) fn refresh(&mut self) {
        match self.catalog.list_albums() {
            Ok(albums) => self.albums = albums,
            Err(e) => self.error = Some(e.to_string()),
        }
        match self.catalog.list_smart_collections() {
            Ok(smart_collections) => self.smart_collections = smart_collections,
            Err(e) => self.error = Some(e.to_string()),
        }
        self.people = self.catalog.list_people().unwrap_or_default();
        match self.catalog.count_all_photos() {
            Ok(count) => self.all_indexed_count = count,
            Err(e) => self.error = Some(e.to_string()),
        }
        self.library_view_state.quick_collection_count =
            self.catalog.quick_collection_count().unwrap_or(0);
        match self.catalog.query_facets(&self.scope) {
            Ok(facets) => self.facets = facets,
            Err(e) => self.error = Some(e.to_string()),
        }
        let all_filter = CatalogFilter {
            collapse_stacks: false,
            ..Default::default()
        };
        match self.catalog.query_scope(&self.scope, &all_filter) {
            Ok(all) => self.all = all,
            Err(e) => self.error = Some(e.to_string()),
        }
        self.keyword_tree = build_keyword_tree(&self.all);
        self.filter_entries();
        self.refresh_publish_services();
        self.catalog_dirty = false;
    }

    pub(super) fn filter_entries(&mut self) {
        match self.catalog.query_scope(&self.scope, &self.filter) {
            Ok(entries) => self.entries = entries,
            Err(e) => self.error = Some(e.to_string()),
        }
        let visible_paths: HashSet<&Path> = self.entries.iter().map(|e| e.path.as_path()).collect();
        self.selected_paths
            .retain(|p| visible_paths.contains(p.as_path()));
        if self.selected_paths.is_empty()
            && let Some(sel) = &self.selected
            && visible_paths.contains(sel.as_path())
        {
            self.selected_paths.insert(sel.clone());
        }
    }

    pub(super) fn flush_catalog_if_dirty(&mut self) {
        if self.catalog_dirty {
            self.refresh();
        }
    }

    pub(super) fn bump_scope_session(&mut self) -> u64 {
        self.scope_session_id = self.scope_session_id.wrapping_add(1).max(1);
        self.pending_face_scan = None;
        self.pending_focus_cull = None;
        self.pending_duplicate_scan = None;
        self.pending_fs_rescan = None;
        self.people_state.scanning = false;
        self.scope_session_id
    }

    pub(super) fn set_scope(&mut self, scope: CatalogScope) {
        self.scope = scope;
        self.bump_scope_session();
    }

    pub(super) fn open(&mut self, path: PathBuf, ctx: &Context) {
        if self.selected.is_some() && !self.flush_active_photo_edits_before_transition() {
            return;
        }
        self.quick_start.open = false;
        self.last_ctx = Some(ctx.clone());
        let folder = path.is_dir();
        let dir = if folder {
            path.clone()
        } else {
            path.parent().unwrap_or(Path::new(".")).to_path_buf()
        };
        if let Err(e) = self.catalog.open_folder(dir.clone()) {
            self.error = Some(e.to_string());
            return;
        }
        let subfolders = CatalogService::list_subfolders(&dir);
        self.finish_open(dir, subfolders, folder, (!folder).then_some(path), ctx);
    }

    pub(super) fn finish_open(
        &mut self,
        dir: PathBuf,
        subfolders: Vec<PathBuf>,
        folder: bool,
        preferred_photo: Option<PathBuf>,
        ctx: &Context,
    ) {
        self.bump_scope_session();
        self.scope = if self.include_subfolders {
            CatalogScope::FolderRecursive(dir.clone())
        } else {
            CatalogScope::Folder(dir.clone())
        };
        self.subfolders = subfolders;
        if !self.library_view_state.filter_locked {
            self.filter = CatalogFilter::default();
        }
        self.clear_active_preset();
        self.thumbs.clear();
        self.candidate = None;
        self.survey_paths.clear();
        self.refresh();
        self.mode = if folder {
            WorkspaceMode::Library
        } else {
            WorkspaceMode::Develop
        };
        self.select(
            preferred_photo.or_else(|| self.entries.first().map(|e| e.path.clone())),
            ctx,
        );
        if self.include_subfolders {
            self.status_banner = Some(tr("Scanning subfolders...").to_owned());
            self.spawn_fs_rescan(
                dir,
                true,
                FsRescanKind::Subfolders {
                    select_if_missing: folder,
                },
                ctx,
            );
        }
        self.save_preferences();
    }

    pub(super) fn pick(&mut self, folder: bool, ctx: &Context) {
        let dlg = rfd::FileDialog::new();
        let picked = if folder {
            dlg.set_title(tr("Open photo folder")).pick_folder()
        } else {
            dlg.set_title(tr("Open RAW or photo"))
                .add_filter(
                    tr("Photos"),
                    &[RAW_EXTENSIONS, STANDARD_EXTENSIONS].concat(),
                )
                .add_filter(tr("Camera RAW"), RAW_EXTENSIONS)
                .add_filter(tr("Standard images"), STANDARD_EXTENSIONS)
                .pick_file()
        };
        if let Some(p) = picked {
            self.open(p, ctx);
        }
    }

    pub(super) fn select(&mut self, path: Option<PathBuf>, ctx: &Context) {
        let mut next_selection = HashSet::new();
        if let Some(p) = &path {
            next_selection.insert(p.clone());
        }
        if self.selected == path {
            // Reselecting the already-active photo must NEVER wipe Compose state, dirty edits,
            // or reload from disk; only synchronize the multi-selection set.
            self.pending_photo_switch = None;
            self.pending_selection_paths = None;
            self.selected_paths = next_selection;
            return;
        }
        if path
            .as_deref()
            .is_some_and(|p| self.path_busy_with_background_sidecar_writer(p))
        {
            self.error = Some(
                tr("Wait for the current bulk photo update or import to finish before selecting that photo.")
                    .to_owned(),
            );
            return;
        }
        if !self.flush_active_photo_edits_before_transition() {
            self.pending_photo_switch = Some(path);
            self.pending_selection_paths = Some(next_selection);
            return;
        }
        self.pending_photo_switch = None;
        self.pending_selection_paths = None;
        self.clear_active_preset();
        self.selected_paths = next_selection;
        self.switch_active_photo_unchecked(path, ctx);
    }

    pub(super) fn set_active_photo_with_selection(
        &mut self,
        path: Option<PathBuf>,
        next_selection: HashSet<PathBuf>,
        ctx: &Context,
    ) -> bool {
        if self.selected == path {
            self.pending_photo_switch = None;
            self.pending_selection_paths = None;
            self.selected_paths = next_selection;
            return true;
        }
        if path
            .as_deref()
            .is_some_and(|p| self.path_busy_with_background_sidecar_writer(p))
        {
            self.error = Some(
                tr("Wait for the current bulk photo update or import to finish before selecting that photo.")
                    .to_owned(),
            );
            return false;
        }
        if !self.flush_active_photo_edits_before_transition() {
            self.pending_photo_switch = Some(path);
            self.pending_selection_paths = Some(next_selection);
            return false;
        }
        self.pending_photo_switch = None;
        self.pending_selection_paths = None;
        self.selected_paths = next_selection;
        self.switch_active_photo_unchecked(path, ctx);
        true
    }

    fn bump_photo_session(&mut self) -> u64 {
        self.photo_session_id = self.photo_session_id.wrapping_add(1).max(1);
        self.photo_session_id
    }

    fn park_pending_ai_for_cleanup(&mut self) {
        if let Some(job) = self.pending_ai.take() {
            if let Some(flag) = &job.cancel_flag {
                flag.store(true, Ordering::Release);
            }
            self.stale_ai_receivers.push((job.target_path, job.rx));
        }
    }

    pub(super) fn cancel_active_photo_async_jobs(&mut self) {
        self.pending = None;
        self.pending_ai_cache_load = None;
        self.pending_people_scan = None;
        self.pending_merge = None;
        self.compose_ai_rx = None;
        if let Some(job) = self.pending_gen_fill.take() {
            job.cancel_flag.store(true, Ordering::Release);
        }
        self.compose.gen_fill_running = false;
        self.compose.gen_fill_progress = None;
        self.pending_compose_psd_import = None;
        self.park_pending_ai_for_cleanup();
        self.cleanup_pending_ai_commit();
        self.develop_state.ai_busy_label = None;
        self.develop_state.ai_can_cancel = false;
    }

    /// Synchronizes active-photo state (`selected`, `sidecar`, `recipe`, `compose`) with the
    /// committed destination on disk after a successful rename, move, or subfolder rename so
    /// migrated AI cache filenames and Compose history paths are reflected immediately in memory.
    pub(super) fn sync_active_photo_after_relocation(
        &mut self,
        old_path: PathBuf,
        new_path: PathBuf,
        loaded: rawr_catalog::LoadedSidecar,
    ) {
        self.selected = Some(new_path.clone());
        self.sidecar_dirty = false;
        self.bump_photo_session();
        self.pending = None;
        self.pending_ai_cache_load = None;
        self.sidecar = loaded.doc;
        if let Some(err) = loaded.rawr_json_error {
            let msg = err.to_string();
            self.sidecar_load_error = Some(msg.clone());
            self.error = Some(msg);
        } else {
            self.sidecar_load_error = None;
        }
        self.recipe = self.sidecar.active_recipe().clone();
        self.compose.remap_photo_path(&old_path, new_path);
    }

    pub(super) fn flush_active_photo_edits_before_transition(&mut self) -> bool {
        if self.relocation_busy() {
            return false;
        }
        if self.persist_sidecar_if_dirty().is_err() {
            return false;
        }
        if self.autosave_compose_if_dirty().is_err() {
            return false;
        }
        true
    }

    /// Explicit user-approved recovery save triggered by the error-banner "Save" action:
    /// backs up any damaged/unsupported `.rawr.json` or `.rawrcomp` before replacing it.
    pub(super) fn save_active_photo_edits_with_recovery(&mut self) -> bool {
        if (self.has_unsaved_sidecar_edits() || self.sidecar_load_error.is_some())
            && self.persist_sidecar_inner(true).is_err()
        {
            return false;
        }
        if self.compose.has_unsaved_edits() || self.compose.sidecar_load_error.is_some() {
            if self.compose.sidecar_load_error.is_some() {
                if self.save_compose_rawrcomp().is_err() {
                    return false;
                }
            } else if self.autosave_compose_if_dirty().is_err() {
                return false;
            }
        }
        true
    }

    pub(super) fn set_active_photo(&mut self, path: Option<PathBuf>, ctx: &Context) -> bool {
        if self.selected == path {
            self.pending_photo_switch = None;
            self.pending_selection_paths = None;
            return true;
        }
        if path
            .as_deref()
            .is_some_and(|p| self.path_busy_with_background_sidecar_writer(p))
        {
            self.error = Some(
                tr("Wait for the current bulk photo update or import to finish before selecting that photo.")
                    .to_owned(),
            );
            return false;
        }
        if !self.flush_active_photo_edits_before_transition() {
            self.pending_photo_switch = Some(path);
            self.pending_selection_paths = None;
            return false;
        }
        self.pending_photo_switch = None;
        self.pending_selection_paths = None;
        self.switch_active_photo_unchecked(path, ctx);
        true
    }

    /// Explicitly discards unsaved edits on the active photo and switches to `path`
    /// (synchronizing `selected_paths` cleanly so batch actions target the new selection).
    pub(crate) fn discard_unsaved_edits_and_set_active_photo(
        &mut self,
        path: Option<PathBuf>,
        ctx: &Context,
    ) {
        self.sidecar_dirty = false;
        self.sidecar_load_error = None;
        self.pending_photo_switch = None;
        let pending_sel = self.pending_selection_paths.take();
        self.compose.doc_dirty_since_save = false;
        self.compose.sidecar_load_error = None;
        if let Some(sel_set) = pending_sel {
            self.selected_paths = sel_set;
        } else {
            self.selected_paths.clear();
            if let Some(p) = &path {
                self.selected_paths.insert(p.clone());
            }
        }
        self.switch_active_photo_unchecked(path, ctx);
    }

    fn switch_active_photo_unchecked(&mut self, path: Option<PathBuf>, ctx: &Context) {
        self.compose.clear_session_buffers();
        self.bump_photo_session();
        // Dropping receivers + bumping photo_session_id makes late results harmless.
        self.cancel_active_photo_async_jobs();
        self.speed_edit.reset_active();
        self.tat_sample_cache = None;
        self.tat_drag_rgb = None;
        self.decoded = None;
        self.raw_original_decoded = None;
        self.raw_original_is_proxy = false;
        self.lens_blur_depth = None;
        self.develop_state.has_lens_blur_depth = false;
        self.selected = path;
        self.sidecar_dirty = false;
        match self.selected.as_deref().map(load_sidecar_checked) {
            Some(loaded) => {
                self.sidecar = loaded.doc;
                if let Some(load_err) = loaded.rawr_json_error {
                    let msg = load_err.to_string();
                    self.sidecar_load_error = Some(msg.clone());
                    self.error = Some(msg);
                } else {
                    self.sidecar_load_error = None;
                    self.error = None;
                }
            }
            None => {
                self.sidecar = SidecarDocument::default();
                self.sidecar_load_error = None;
                self.error = None;
            }
        }
        self.canvas.reset();
        self.active_object_prompt_mask_id = None;
        self.develop_state.new_snapshot_name.clear();
        self.bump_compose_base_revision();
        self.reset_version();
        self.ensure_decode(ctx);
    }

    pub(super) fn ordered_selected_paths(&self) -> Vec<PathBuf> {
        let mut out = Vec::with_capacity(self.selected_paths.len());
        let mut seen = HashSet::with_capacity(self.selected_paths.len());
        for entry in &self.entries {
            if self.selected_paths.contains(&entry.path) && seen.insert(entry.path.clone()) {
                out.push(entry.path.clone());
            }
        }
        for entry in &self.all {
            if self.selected_paths.contains(&entry.path) && seen.insert(entry.path.clone()) {
                out.push(entry.path.clone());
            }
        }
        if out.len() < self.selected_paths.len() {
            let mut rem: Vec<PathBuf> = self
                .selected_paths
                .iter()
                .filter(|p| !seen.contains(*p))
                .cloned()
                .collect();
            rem.sort();
            out.extend(rem);
        }
        out
    }

    fn seed_survey_paths(&mut self) {
        let all_paths: HashSet<&Path> = self.all.iter().map(|e| e.path.as_path()).collect();
        self.survey_paths
            .retain(|p| all_paths.contains(p.as_path()));
        if self.survey_paths.is_empty() {
            let selected = self.ordered_selected_paths();
            if selected.len() >= 2 {
                self.survey_paths = selected.into_iter().take(9).collect();
            } else {
                self.survey_paths = self
                    .entries
                    .iter()
                    .take(4)
                    .map(|e| e.path.clone())
                    .collect();
            }
        }
    }

    fn reset_history(&mut self, initial: EditRecipe, label: impl Into<String>) {
        self.history.reset(initial);
        self.history_labels.clear();
        self.history_labels.push(label.into());
    }

    pub(super) fn push_history_with_label(&mut self, next: EditRecipe, label: String) {
        if self.history.current() == &next {
            return;
        }
        let cursor = self.history.cursor();
        self.history.push(next);
        self.history_labels.truncate(cursor + 1);
        self.history_labels.push(label);
        if self.history_labels.len() > MAX_HISTORY_ENTRIES {
            let overflow = self.history_labels.len() - MAX_HISTORY_ENTRIES;
            self.history_labels.drain(0..overflow);
        }
        debug_assert_eq!(self.history.entries().len(), self.history_labels.len());
    }

    pub(super) fn clear_active_preset(&mut self) {
        self.active_preset_base = None;
        self.develop_state.active_preset_id = None;
        self.develop_state.preset_amount = 1.0;
    }

    pub(super) fn reset_version(&mut self) {
        self.bump_photo_session();
        self.pending_ai_cache_load = None;
        self.pending_people_scan = None;
        self.pending_merge = None;
        self.compose_ai_rx = None;
        if let Some(job) = self.pending_gen_fill.take() {
            job.cancel_flag.store(true, Ordering::Release);
        }
        self.compose.gen_fill_running = false;
        self.compose.gen_fill_progress = None;
        self.pending_compose_psd_import = None;
        self.park_pending_ai_for_cleanup();
        self.cleanup_pending_ai_commit();
        self.develop_state.ai_busy_label = None;
        self.develop_state.ai_can_cancel = false;
        self.clear_active_preset();
        self.develop_state.detected_people.clear();
        self.develop_state.selected_person = None;
        self.develop_state.hovered_person = None;
        self.develop_state.people_scanned_for_photo = false;
        self.develop_state.suite_amount = 1.0;
        self.pending_auto_update_ai_masks = false;
        self.recipe = self.sidecar.active_recipe().clone();
        self.reset_history(self.recipe.clone(), tr("Initial Open"));
        self.reset_tool();
        self.gpu_dirty = true;
        self.bump_compose_base_revision();
    }

    pub(super) fn bump_compose_base_revision(&mut self) {
        self.compose_base_revision = self.compose_base_revision.wrapping_add(1).max(1);
        self.compose.invalidate_base_revision();
    }

    pub(super) fn reset_tool(&mut self) {
        self.canvas.tool = ActiveCanvasTool::PanZoom;
        self.tat_drag_rgb = None;
        self.develop_state.selected_mask = None;
        self.develop_state.hover_preview_preset = None;
        self.overlays.selected_mask_overlay = None;
    }

    pub(super) fn set_mode(&mut self, mode: WorkspaceMode, ctx: &Context) {
        self.last_ctx = Some(ctx.clone());
        if self.mode != mode {
            let leaving_compose = self.mode == WorkspaceMode::Compose;
            if leaving_compose && self.autosave_compose_if_dirty().is_err() {
                return;
            }
            self.commit();
            self.speed_edit.reset_active();
            self.mode = mode;
            self.reset_tool();
            self.gpu_dirty = true;
            if leaving_compose {
                self.compose.release_gpu_resources();
                self.compose.status_note = Some(tr("Released Compose GPU memory").to_owned());
                self.status_banner = Some(tr("Released Compose GPU memory").to_owned());
            }
        }
        if !matches!(mode, WorkspaceMode::Develop | WorkspaceMode::Compose) {
            self.flush_catalog_if_dirty();
        }
        if mode == WorkspaceMode::Compare && self.candidate.is_none() {
            self.candidate = self
                .entries
                .iter()
                .find(|e| Some(&e.path) != self.selected.as_ref())
                .map(|e| e.path.clone());
        }
        if mode == WorkspaceMode::Survey {
            self.seed_survey_paths();
        }
        self.ensure_decode(ctx);
    }

    pub(super) fn step(&mut self, forward: bool, ctx: &Context) {
        let index = self
            .entries
            .iter()
            .position(|e| Some(&e.path) == self.selected.as_ref());
        let next = match index {
            Some(i) if forward => i + 1,
            Some(i) => i.saturating_sub(1),
            None if forward => 0,
            None => self.entries.len().saturating_sub(1),
        };
        if let Some(entry) = self.entries.get(next)
            && index != Some(next)
        {
            let path = entry.path.clone();
            self.commit();
            self.select(Some(path), ctx);
        }
    }

    pub(super) fn spawn_fs_rescan(
        &mut self,
        dir: PathBuf,
        include_subfolders: bool,
        kind: FsRescanKind,
        ctx: &Context,
    ) {
        let cache_root = self.catalog.cache_root().to_path_buf();
        let scope_sid = self.scope_session_id;
        let (tx, rx) = mpsc::channel();
        self.pending_fs_rescan = Some((scope_sid, rx));
        let ctx_bg = ctx.clone();
        std::thread::spawn(move || {
            let map_err = |e: rawr_catalog::DbError| match e {
                rawr_catalog::DbError::StaleScan => FsRescanErr::Stale,
                other => FsRescanErr::Other(other.to_string()),
            };
            let outcome = match kind {
                FsRescanKind::SyncFolder => FsRescanOutcome::Sync(
                    CatalogService::new(&cache_root)
                        .and_then(|svc| svc.sync_folder(&dir))
                        .map_err(map_err),
                ),
                FsRescanKind::Watcher | FsRescanKind::Subfolders { .. } => FsRescanOutcome::Scan(
                    CatalogService::new(&cache_root)
                        .and_then(|svc| {
                            if include_subfolders {
                                svc.scan_folder_recursive(&dir)
                            } else {
                                svc.scan_folder(&dir)
                            }
                        })
                        .map_err(map_err),
                ),
            };
            let subfolders = CatalogService::list_subfolders(&dir);
            let _ = tx.send(FsRescanResult {
                dir,
                subfolders,
                kind,
                outcome,
            });
            ctx_bg.request_repaint();
        });
    }

    pub(super) fn reload(&mut self) {
        if let Some(rs) = &self.render_state
            && let Some(p) = rs
                .renderer
                .write()
                .callback_resources
                .get_mut::<RawrGpuPipeline>()
        {
            match p.reload_shaders_from_disk(&rs.device) {
                Ok(()) => self.gpu_dirty = true,
                Err(e) => self.error = Some(e.to_string()),
            }
        }
    }

    fn sync_entry_from_sidecar(entry: &mut CatalogEntry, sidecar: &SidecarDocument) {
        let c = &sidecar.curation;
        entry.rating = c.rating;
        entry.flag = c.flag;
        entry.color_label = c.color_label;
        entry.title.clone_from(&c.title);
        entry.caption.clone_from(&c.caption);
        entry.creator.clone_from(&c.creator);
        entry.copyright.clone_from(&c.copyright);
        entry.keywords.clone_from(&c.keywords);
        entry.gps_lat = c.gps_lat;
        entry.gps_lon = c.gps_lon;
        entry.in_quick_collection = c.in_quick_collection;
        entry.is_edited =
            !sidecar.active_recipe().is_neutral() || !sidecar.virtual_copies.is_empty();
    }

    pub(super) fn sync_active_entry_in_place(&mut self, path: &Path) {
        for entry in &mut self.entries {
            if entry.path == path {
                Self::sync_entry_from_sidecar(entry, &self.sidecar);
            }
        }
        for entry in &mut self.all {
            if entry.path == path {
                Self::sync_entry_from_sidecar(entry, &self.sidecar);
            }
        }
        self.catalog_dirty = true;
    }

    pub(super) fn has_unsaved_sidecar_edits(&self) -> bool {
        self.selected.is_some()
            && (self.sidecar_dirty || self.sidecar.active_recipe() != &self.recipe)
    }

    /// Flushes uncommitted debounced recipe edits to `.rawr.json`/`.xmp` and SQLite
    /// without running a heavy full catalog `refresh()`.
    ///
    /// Stages edits onto a candidate copy and clears `self.sidecar_dirty` **only** after
    /// persistence returns `Ok(())`, refusing automatic overwrite when `sidecar_load_error`
    /// is active so failed loads/saves remain dirty and recoverable.
    pub(super) fn persist_sidecar_if_dirty(&mut self) -> Result<(), String> {
        self.persist_sidecar_inner(false)
    }

    fn persist_sidecar_inner(&mut self, allow_corrupt_recovery: bool) -> Result<(), String> {
        let Some(path) = self.selected.clone() else {
            return Ok(());
        };
        let recipe_changed = self.sidecar.active_recipe() != &self.recipe;
        if !allow_corrupt_recovery && !self.sidecar_dirty && !recipe_changed {
            return Ok(());
        }
        if !allow_corrupt_recovery && let Some(load_err) = &self.sidecar_load_error {
            self.sidecar_dirty = true;
            let msg = tr_format!(
                "Autosave paused to preserve damaged sidecar ({0}). Use Save to back up and replace, or Reset to discard edits.",
                load_err
            );
            self.error = Some(msg.clone());
            return Err(msg);
        }
        let gate = std::sync::Arc::clone(&self.batch_commit);
        let _guard = self.guard_active_save(&gate)?;
        let mut candidate = self.sidecar.clone();
        if recipe_changed {
            if candidate.active_recipe().geometry != self.recipe.geometry {
                for mask in &mut self.recipe.masks {
                    if mask.has_ai_source() {
                        mask.ai_stale = true;
                    }
                }
            }
            candidate.active_recipe_mut().clone_from(&self.recipe);
        }
        let save_res = if allow_corrupt_recovery {
            self.catalog
                .persist_sidecar_with_recovery(&path, &candidate)
        } else {
            self.catalog.persist_sidecar(&path, &candidate)
        };
        match save_res {
            Ok(()) => {
                self.sidecar = candidate;
                self.sidecar_dirty = false;
                self.sidecar_load_error = None;
                self.sync_active_entry_in_place(&path);
                Ok(())
            }
            Err(e) => {
                self.sidecar_dirty = true;
                tracing::warn!(
                    "Failed to persist uncommitted edits for {}: {e}",
                    path.display()
                );
                let msg = tr_format!("Could not save edits for {0} - {1}", path.display(), e);
                self.error = Some(msg.clone());
                Err(msg)
            }
        }
    }

    pub(super) fn persist_guarded_sidecar(
        &mut self,
        _guard: &super::batch_denoise::ActiveSaveGuard<'_>,
    ) -> Result<(), rawr_catalog::SidecarPersistError> {
        let Some(path) = self.selected.clone() else {
            return Ok(());
        };
        if let Some(load_err) = &self.sidecar_load_error {
            self.sidecar_dirty = true;
            let msg = tr_format!(
                "Autosave paused to preserve damaged sidecar ({0}). Use Save to back up and replace, or Reset to discard edits.",
                load_err
            );
            self.error = Some(msg.clone());
            return Err(rawr_catalog::SidecarPersistError::BeforeJsonCommit(
                std::io::Error::other(msg),
            ));
        }
        match self.catalog.persist_sidecar_staged(&path, &self.sidecar) {
            Ok(()) => {
                self.sidecar_dirty = false;
                self.sidecar_load_error = None;
                self.sync_active_entry_in_place(&path);
                Ok(())
            }
            Err(e) => {
                self.sidecar_dirty = true;
                let msg = tr_format!("Could not save edits for {0} - {1}", path.display(), e);
                self.error = Some(msg);
                Err(e)
            }
        }
    }

    pub(super) fn try_persist_staged(&mut self) -> Result<(), rawr_catalog::SidecarPersistError> {
        let gate = std::sync::Arc::clone(&self.batch_commit);
        let guard = self.guard_active_save(&gate).map_err(|msg| {
            rawr_catalog::SidecarPersistError::BeforeJsonCommit(std::io::Error::other(msg))
        })?;
        self.persist_guarded_sidecar(&guard)
    }

    pub(super) fn try_persist(&mut self) -> Result<(), String> {
        self.try_persist_staged().map_err(|e| e.to_string())
    }

    pub(super) fn persist(&mut self) {
        let _ = self.try_persist();
    }

    pub(super) fn commit(&mut self) {
        if self.sidecar.active_recipe() != &self.recipe {
            let label =
                rawr_core::describe_recipe_change(self.sidecar.active_recipe(), &self.recipe);
            self.commit_with_label(label);
        }
    }

    pub(super) fn commit_with_label(&mut self, label: impl Into<String>) {
        self.commit_with_label_inner(label, true);
    }

    pub(super) fn commit_with_label_preserving_preset(&mut self, label: impl Into<String>) {
        self.commit_with_label_inner(label, false);
    }

    fn commit_with_label_inner(&mut self, label: impl Into<String>, clear_preset_base: bool) {
        if self.sidecar.active_recipe() != &self.recipe {
            if self.sidecar.active_recipe().geometry != self.recipe.geometry {
                for mask in &mut self.recipe.masks {
                    if mask.has_ai_source() {
                        mask.ai_stale = true;
                    }
                }
            }
            if clear_preset_base {
                self.active_preset_base = None;
                self.develop_state.active_preset_id = None;
            }
            self.push_history_with_label(self.recipe.clone(), label.into());
            self.sidecar.active_recipe_mut().clone_from(&self.recipe);
            self.sidecar_dirty = true;
            self.bump_compose_base_revision();
            self.persist();
        }
    }

    pub(super) fn jump_to_history(&mut self, idx: usize) {
        if let Some(r) = self.history.jump_to(idx) {
            self.active_preset_base = None;
            self.develop_state.active_preset_id = None;
            self.recipe = r.clone();
            self.sidecar.active_recipe_mut().clone_from(r);
            self.reset_tool();
            self.gpu_dirty = true;
            self.bump_compose_base_revision();
            self.persist();
        }
    }

    pub(super) fn undo_redo(&mut self, redo: bool) {
        let recipe = if redo {
            self.history.redo()
        } else {
            self.history.undo()
        };
        if let Some(recipe) = recipe {
            self.active_preset_base = None;
            self.develop_state.active_preset_id = None;
            self.recipe.clone_from(recipe);
            self.sidecar.active_recipe_mut().clone_from(recipe);
            self.reset_tool();
            self.gpu_dirty = true;
            self.bump_compose_base_revision();
            self.persist();
        }
    }
}
