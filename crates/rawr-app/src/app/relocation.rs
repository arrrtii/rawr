//! One in-flight relocation owns the transition from flushed edits to committed catalog paths.
use super::RawrApp;
use super::types::ActiveWorkerGuard;
use crate::{i18n::tr, import_dialog::ImportCompletion, library_view::WorkspaceMode};
use egui::Context;
use rawr_catalog::{
    BatchRenamePreview, CatalogScope, CatalogService, FolderOrganization, IngestMode,
    LoadedSidecar, RelocationError, RelocationOutcome, execute_batch_rename, load_sidecar_checked,
};
use rawr_platform::ai_cache::canonicalize_media_identity;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::time::Duration;

pub(super) enum Relocation {
    Rename(Vec<BatchRenamePreview>),
    Move(Vec<PathBuf>, PathBuf),
    Folder(PathBuf, String),
}
struct Completion {
    outcome: RelocationOutcome,
    active: Option<LoadedSidecar>,
    subfolders: Option<Vec<PathBuf>>,
    message: String,
    pre_move_canon: HashMap<PathBuf, PathBuf>,
}

pub(super) struct PendingRelocation {
    cancel: Arc<AtomicBool>,
    scope: u64,
    rx: mpsc::Receiver<Result<Completion, RelocationError>>,
}

fn normalized_app_path_key(path: &Path) -> String {
    use std::path::Component;
    let mut stack: Vec<std::ffi::OsString> = Vec::new();
    let mut has_root = false;
    let mut prefix: Option<std::ffi::OsString> = None;
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => prefix = Some(p.as_os_str().to_os_string()),
            Component::RootDir => has_root = true,
            Component::CurDir => {}
            Component::ParentDir => {
                if let Some(last) = stack.last()
                    && last != ".."
                {
                    stack.pop();
                } else if !has_root {
                    stack.push("..".into());
                }
            }
            Component::Normal(part) => stack.push(part.to_os_string()),
        }
    }
    let mut normalized = PathBuf::new();
    if let Some(p) = prefix {
        normalized.push(p);
    }
    if has_root {
        normalized.push(std::path::MAIN_SEPARATOR_STR);
    }
    for part in stack {
        normalized.push(part);
    }
    let s = normalized.to_string_lossy().replace('\\', "/");
    if cfg!(any(target_os = "windows", target_os = "macos")) {
        s.to_ascii_lowercase()
    } else {
        s
    }
}

impl Relocation {
    fn precompute_old_canon(&self, selected: Option<&Path>) -> HashMap<PathBuf, PathBuf> {
        let mut map = HashMap::new();
        if let Some(sel) = selected {
            map.insert(sel.to_path_buf(), canonicalize_media_identity(sel));
        }
        match self {
            Self::Rename(previews) => {
                for p in previews {
                    map.insert(p.old_path.clone(), canonicalize_media_identity(&p.old_path));
                }
            }
            Self::Move(paths, _) => {
                for p in paths {
                    map.insert(p.clone(), canonicalize_media_identity(p));
                }
            }
            Self::Folder(_, _) => {}
        }
        map
    }

    fn run(
        self,
        service: &CatalogService,
        selected: Option<&Path>,
        folder: Option<&Path>,
    ) -> Result<Completion, RelocationError> {
        let pre_move_canon = self.precompute_old_canon(selected);
        let selected_canon = selected.and_then(|s| pre_move_canon.get(s).cloned());
        let (outcome, message) = match self {
            Self::Rename(previews) => {
                let result = execute_batch_rename(service, &previews)?;
                let count = result.moved_pairs.iter().filter(|(s, d)| s != d).count();
                (result, tr_format!("Renamed {0} photo(s).", count))
            }
            Self::Move(paths, dir) => {
                let result = service.move_photos_to_folder(&paths, &dir)?;
                let msg = tr_format!(
                    "Moved {0} photo(s) to {1}.",
                    result.moved_pairs.len(),
                    dir.display()
                );
                (result, msg)
            }
            Self::Folder(old, name) => {
                let result = service.rename_subfolder(&old, &name)?;
                (
                    RelocationOutcome {
                        moved_pairs: result.moved_pairs,
                        warnings: result.warnings,
                    },
                    tr_format!("Renamed subfolder to \"{0}\".", name),
                )
            }
        };
        let active = outcome
            .moved_pairs
            .iter()
            .find(|(old, _)| {
                selected == Some(old.as_path())
                    || selected
                        .is_some_and(|s| normalized_app_path_key(s) == normalized_app_path_key(old))
                    || selected_canon
                        .as_ref()
                        .is_some_and(|c| pre_move_canon.get(old) == Some(c))
            })
            .map(|(_, new)| load_sidecar_checked(new));
        Ok(Completion {
            outcome,
            active,
            subfolders: folder.map(CatalogService::list_subfolders),
            message,
            pre_move_canon,
        })
    }
}

impl RawrApp {
    pub(super) fn relocation_busy(&self) -> bool {
        self.pending_relocation.is_some() || self.import_dialog.move_pending()
    }

    /// Returns `true` when any background job is actively accessing photo files, sidecars,
    /// AI caches, exports, or SQLite photo paths (including orphaned workers tracked via
    /// [`ActiveWorkerGuard`] after receiver drops).
    pub(super) fn has_conflicting_photo_jobs(&mut self) -> bool {
        self.relocation_busy()
            || self.pending_brush_save.is_some()
            || self.import_dialog.is_running()
            || self.import_dialog.scanning
            || self.pending_batch_denoise.is_some()
            || self.pending_bulk_edit.is_some()
            || self.pending_ai.is_some()
            || self.pending_ai_commit.is_some()
            || self.pending_ai_cache_load.is_some()
            || self.pending_people_scan.is_some()
            || self.pending_preview_build.is_some()
            || self.pending_smart_preview_build.is_some()
            || self.pending_publish.is_some()
            || self.export.is_running()
            || self.pending_export_prep.is_some()
            || self.compose_export_rx.is_some()
            || self.pending_compose_psd_import.is_some()
            || self.compose_ai_rx.is_some()
            || self.pending_gen_fill.is_some()
            || self.pending_dng_export.is_some()
            || self.pending_module_export.is_some()
            || self.web_gallery_export_rx.is_some()
            || self.slideshow_export_rx.is_some()
            || self.pending_external_edit.is_some()
            || self.pending_merge.is_some()
            || self.focus_stack_rx.is_some()
            || self.pending_face_scan.is_some()
            || self.pending_focus_cull.is_some()
            || self.pending_duplicate_scan.is_some()
            || self.pending_geocode.is_some()
            || self.video_probe_rx.is_some()
            || self.video_frame_rx.is_some()
            || self.video_still_rx.is_some()
            || self.video_export_rx.is_some()
            || self.active_photo_workers.load(Ordering::Acquire) > 0
    }

    fn prepare_relocation(&mut self) -> bool {
        if self.has_conflicting_photo_jobs() {
            self.error = Some(tr("Wait for the current photo operation to finish.").to_owned());
            return false;
        }
        self.flush_active_photo_edits_before_transition()
    }

    pub(super) fn start_import(&mut self, ctx: &Context) {
        if self.import_dialog.options.mode == IngestMode::Move {
            if !self.prepare_relocation() {
                return;
            }
        } else if self.relocation_busy()
            || (self.import_dialog.will_write_sidecar_metadata()
                && (self.pending_batch_denoise.is_some()
                    || self.pending_bulk_edit.is_some()
                    || self.pending_ai.is_some()
                    || self.pending_ai_commit.is_some()))
        {
            self.error = Some(tr("Wait for the current photo operation to finish.").to_owned());
            return;
        } else if self.import_dialog.will_write_sidecar_metadata()
            && !self.flush_active_photo_edits_before_transition()
        {
            return;
        }
        self.import_dialog.options.ai_cache_dir = Some(self.ai_cache_dir.clone());
        self.import_dialog.start_ingest(
            &self.develop_state.presets,
            ctx.clone(),
            self.catalog.cache_root().to_owned(),
            self.selected.clone(),
        );
    }

    pub(super) fn start_relocation(&mut self, op: Relocation) {
        if !self.prepare_relocation() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&cancel);
        let root = self.catalog.cache_root().to_owned();
        let folder = self.catalog.active_folder().map(Path::to_owned);
        let selected = self.selected.clone();
        let ai_dir = self.ai_cache_dir.clone();
        let ctx = self.last_ctx.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        let spawn = std::thread::Builder::new()
            .name("rawr-relocation".into())
            .spawn(move || {
                let _guard = worker_guard;
                let result = (|| {
                    let mut service = CatalogService::new(&root)?;
                    service.set_ai_cache_dir(ai_dir);
                    service.set_relocation_cancel(flag);
                    op.run(&service, selected.as_deref(), folder.as_deref())
                })();
                let _ = tx.send(result);
                if let Some(ctx) = ctx {
                    ctx.request_repaint();
                }
            });
        match spawn {
            Ok(_) => {
                self.pending_relocation = Some(PendingRelocation {
                    cancel,
                    scope: self.scope_session_id,
                    rx,
                });
                if let Some(ctx) = &self.last_ctx {
                    ctx.request_repaint();
                }
            }
            Err(e) => self.error = Some(tr_format!("Could not start relocation: {0}", e)),
        }
    }

    pub(super) fn cancel_relocation(&self) {
        if let Some(job) = &self.pending_relocation {
            job.cancel.store(true, Ordering::Release);
        }
    }

    pub(super) fn poll_relocation(&mut self, ctx: &Context) {
        let Some(job) = &self.pending_relocation else {
            return;
        };
        let same_scope = job.scope == self.scope_session_id;
        let result = match job.rx.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(Duration::from_millis(50));
                return;
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                self.pending_relocation = None;
                self.error = Some(tr("Photo relocation stopped unexpectedly.").to_owned());
                return;
            }
        };
        self.pending_relocation = None;
        match result {
            Ok(done) => {
                self.error = None;
                self.remap_relocated_paths(
                    done.outcome.moved_pairs,
                    done.active,
                    &done.pre_move_canon,
                    ctx,
                );
                if same_scope && let Some(dirs) = done.subfolders {
                    self.subfolders = dirs;
                }
                self.refresh();
                if !done.outcome.warnings.is_empty() {
                    self.error = Some(done.outcome.warnings.join("; "));
                }
                self.status_banner = Some(done.message);
            }
            Err(RelocationError::Cancelled) => {
                self.status_banner = Some(tr("Relocation cancelled.").to_owned())
            }
            Err(e) => self.error = Some(tr_format!("Photo relocation failed: {0}", e)),
        }
        ctx.request_repaint();
    }

    pub(super) fn remap_relocated_paths(
        &mut self,
        pairs: Vec<(PathBuf, PathBuf)>,
        active: Option<LoadedSidecar>,
        pre_move_canon: &HashMap<PathBuf, PathBuf>,
        ctx: &Context,
    ) {
        let mut exact_map = HashMap::<PathBuf, PathBuf>::with_capacity(pairs.len());
        let mut norm_map = HashMap::<String, PathBuf>::with_capacity(pairs.len());
        let mut canon_map = HashMap::<PathBuf, PathBuf>::new();
        for (old, new) in &pairs {
            exact_map.insert(old.clone(), new.clone());
            norm_map.insert(normalized_app_path_key(old), new.clone());
            if let Some(canon) = pre_move_canon.get(old) {
                canon_map.insert(canon.clone(), new.clone());
            }
        }
        let lookup = |p: &Path| -> Option<&PathBuf> {
            exact_map
                .get(p)
                .or_else(|| norm_map.get(&normalized_app_path_key(p)))
                .or_else(|| pre_move_canon.get(p).and_then(|c| canon_map.get(c)))
        };

        // Clear invalidates pending neighbor decodes as well as both sides of any swaps.
        self.astro.remap_inputs(|path| lookup(path).cloned());
        self.catalog.prefetcher().clear();
        self.bump_scope_session();
        for (old, new) in &pairs {
            self.thumbs.invalidate(old);
            self.thumbs.invalidate(new);
        }
        if let Some(old_sel) = self.selected.clone()
            && let Some(new) = lookup(&old_sel).cloned()
        {
            self.thumbs.invalidate(&old_sel);
            let loaded = active.unwrap_or_else(|| load_sidecar_checked(&new));
            self.sync_active_photo_after_relocation(old_sel, new, loaded);
            self.ensure_decode(ctx);
        }
        for path in [
            &mut self.candidate,
            &mut self.reference_photo,
            &mut self.metadata_panel_state.loaded_path,
        ]
        .into_iter()
        .flatten()
        .chain(&mut self.survey_paths)
        {
            if let Some(new) = lookup(path) {
                path.clone_from(new);
            }
        }
        if let Some(Some(path)) = &mut self.pending_photo_switch
            && let Some(new) = lookup(path)
        {
            path.clone_from(new);
        }
        for paths in
            std::iter::once(&mut self.selected_paths).chain(&mut self.pending_selection_paths)
        {
            *paths = paths
                .drain()
                .map(|p| lookup(&p).cloned().unwrap_or(p))
                .collect();
        }
        self.bump_albums_revision();
    }

    pub(super) fn handle_import_completion(&mut self, done: ImportCompletion, ctx: &Context) {
        let moved_active = !done.moved_pairs.is_empty() && done.view.active.is_some();
        if !done.moved_pairs.is_empty() {
            let empty_canon = HashMap::new();
            self.remap_relocated_paths(done.moved_pairs, done.view.active, &empty_canon, ctx);
        } else if done.writes_sidecar_metadata
            && let Some(sel) = self.selected.clone()
            && done
                .imported_paths
                .iter()
                .any(|p| super::batch_denoise::paths_match_identity(p, &sel))
        {
            // Reconcile the already-open active photo with sidecar metadata written during
            // Add In Place / Copy import before any subsequent flush or save can overwrite it.
            let loaded = done
                .view
                .active
                .unwrap_or_else(|| load_sidecar_checked(&sel));
            self.sidecar_dirty = false;
            self.sidecar = loaded.doc;
            if let Some(err) = loaded.rawr_json_error {
                let msg = err.to_string();
                self.sidecar_load_error = Some(msg.clone());
                self.error = Some(msg);
            } else {
                self.sidecar_load_error = None;
            }
            let new_recipe = self.sidecar.active_recipe().clone();
            if self.recipe != new_recipe {
                self.recipe = new_recipe;
                self.gpu_dirty = true;
                self.bump_compose_base_revision();
            }
        }
        let preferred = if moved_active {
            self.selected.clone()
        } else {
            None
        };
        let imported_count = done.imported_paths.len();
        if imported_count > 0 {
            if let Some(album_id) = done.target_album_id {
                self.bump_albums_revision();
                if let Err(e) = self
                    .catalog
                    .add_photos_to_album(album_id, &done.imported_paths)
                {
                    self.error = Some(tr_format!("Failed to add imported photos to album: {0}", e));
                }
            }
            if !self.flush_active_photo_edits_before_transition() {
                self.refresh();
                return;
            }
            if let Some(subfolders) = done.view.subfolders {
                if done.mode != IngestMode::AddInPlace
                    && done.organization != FolderOrganization::Flat
                {
                    self.include_subfolders = true;
                }
                self.catalog.watch_indexed_folder(done.dest_dir.clone());
                self.quick_start.open = false;
                self.last_ctx = Some(ctx.clone());
                self.finish_open(done.dest_dir, subfolders, true, preferred.clone(), ctx);
                if let Some(album_id) = done.target_album_id {
                    self.set_scope(CatalogScope::Album(album_id));
                    self.refresh();
                    self.select(
                        preferred.or_else(|| done.imported_paths.first().cloned()),
                        ctx,
                    );
                }
            } else if let Some(album_id) = done.target_album_id {
                self.set_scope(CatalogScope::Album(album_id));
                self.mode = WorkspaceMode::Library;
                self.refresh();
                self.select(
                    preferred.or_else(|| done.imported_paths.first().cloned()),
                    ctx,
                );
            } else {
                self.refresh();
            }
        } else {
            self.refresh();
        }

        if !done.errors.is_empty() {
            self.error = Some(tr_format!(
                "Import finished with {0} error(s): {1}",
                done.errors.len(),
                done.errors[0]
            ));
        }
        let mut msg = tr_format!("Imported {0} photo(s)", imported_count);
        if done.skipped_duplicates > 0 {
            msg.push_str(&tr_format!(
                " ({0} duplicate(s) skipped)",
                done.skipped_duplicates
            ));
        }
        msg.push('.');
        self.status_banner = Some(msg);
    }
}
