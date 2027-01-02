use super::{
    RawrApp,
    types::{BatchDenoiseMsg, BatchDenoiseSummary},
};
use crate::i18n::tr;
use egui::Context;
use rawr_catalog::load_sidecar_checked;
use rawr_core::{PhotoCuration, SidecarDocument};
use rawr_platform::ai_cache::canonicalize_media_identity;
use std::path::Path;
use std::sync::{Mutex, MutexGuard, mpsc};

/// Proof that the UI has consumed all earlier denoise commits. Hold through
/// rollback as well as persistence, so an old reference cannot be restored later.
pub(super) struct ActiveSaveGuard<'a> {
    _lock: Option<MutexGuard<'a, ()>>,
}

impl<'a> ActiveSaveGuard<'a> {
    pub(super) fn from_option(lock: Option<MutexGuard<'a, ()>>) -> Self {
        Self { _lock: lock }
    }
}

/// Compares two photo paths by exact match first, falling back to canonical filesystem
/// identity so case/separator/relative aliases on Windows/macOS/Linux still reconcile.
pub(super) fn paths_match_identity(a: &Path, b: &Path) -> bool {
    a == b || canonicalize_media_identity(a) == canonicalize_media_identity(b)
}

impl RawrApp {
    /// Centralized eligibility gate for starting an asynchronous bulk sidecar edit.
    /// Must be called BEFORE mutating or saving the active photo.
    pub(super) fn can_start_bulk_edit(&mut self) -> bool {
        if self.relocation_busy() {
            self.error = Some(tr("Please finish moving photos before editing.").to_owned());
            return false;
        }
        if self.pending_bulk_edit.is_some() {
            self.status_banner = Some(tr("Bulk photo update already in progress...").to_owned());
            return false;
        }
        if self.pending_batch_denoise.is_some()
            || self.pending_ai.is_some()
            || self.pending_ai_commit.is_some()
            || self.import_dialog.is_running()
        {
            self.error = Some(
                tr("Wait for the current AI enhancement or import to finish before bulk editing.")
                    .to_owned(),
            );
            return false;
        }
        self.flush_pending_brush_save().is_ok()
    }

    /// Centralized eligibility gate for starting Batch AI Denoise.
    pub(super) fn can_start_batch_denoise(&mut self) -> bool {
        if self.relocation_busy()
            || self.pending_batch_denoise.is_some()
            || self.pending_bulk_edit.is_some()
            || self.pending_ai.is_some()
            || self.pending_ai_commit.is_some()
            || self.import_dialog.is_running()
        {
            self.error = Some(
                tr("Wait for the current photo operation to finish before starting Batch AI Denoise.")
                    .to_owned(),
            );
            return false;
        }
        self.flush_pending_brush_save().is_ok()
    }

    /// Centralized eligibility gate for starting single-photo cache-producing AI jobs.
    pub(super) fn can_start_single_ai_generation(&mut self) -> bool {
        if self.relocation_busy()
            || self.pending_ai.is_some()
            || self.pending_ai_commit.is_some()
            || self.pending_batch_denoise.is_some()
            || self.pending_bulk_edit.is_some()
        {
            self.error = Some(
                tr("Wait for the current AI enhancement or batch edit to finish first.").to_owned(),
            );
            return false;
        }
        true
    }

    /// Returns `true` when an in-flight background bulk sidecar edit or metadata-writing
    /// import may read-modify-write `path`'s sidecar concurrently with the UI thread.
    pub(super) fn path_busy_with_background_sidecar_writer(&self, path: &Path) -> bool {
        if self.import_dialog.writes_metadata_running() {
            return true;
        }
        if let Some(bulk) = &self.pending_bulk_edit {
            return bulk.targets.contains(&canonicalize_media_identity(path));
        }
        false
    }

    /// Non-blocking guard for active-photo saves: marks `sidecar_dirty` on transient
    /// contention so transitions block until a retry, and drains denoise commits before saving.
    pub(super) fn guard_active_save<'a>(
        &mut self,
        gate: &'a Mutex<()>,
    ) -> Result<ActiveSaveGuard<'a>, String> {
        if self.relocation_busy() {
            return Err(tr("Please finish moving photos before saving.").to_owned());
        }
        if self
            .selected
            .as_deref()
            .is_some_and(|p| self.path_busy_with_background_sidecar_writer(p))
        {
            self.sidecar_dirty = true;
            let msg =
                tr("Wait for the current bulk photo update or import to finish before saving.")
                    .to_owned();
            self.error = Some(msg.clone());
            return Err(msg);
        }
        if self.pending_batch_denoise.is_none() {
            return Ok(ActiveSaveGuard { _lock: None });
        }
        let guard = gate.try_lock().map_err(|_| {
            self.sidecar_dirty = true;
            let msg = tr("Batch Denoise is saving a photo. Please retry the save.").to_owned();
            self.error = Some(msg.clone());
            msg
        })?;
        let ctx = self.last_ctx.clone().unwrap_or_default();
        self.poll_batch_denoise(&ctx);
        Ok(ActiveSaveGuard { _lock: Some(guard) })
    }

    /// Non-blocking guard for non-active sidecar read-modify-write operations: never marks
    /// the active photo's `sidecar_dirty` on contention, while serializing against
    /// `commit_denoise_result` and blocking during relocations or bulk batches.
    pub(super) fn guard_sidecar_write<'a>(
        &mut self,
        gate: &'a Mutex<()>,
    ) -> Result<ActiveSaveGuard<'a>, String> {
        if self.relocation_busy() {
            let msg = tr("Please finish moving photos before editing.").to_owned();
            self.error = Some(msg.clone());
            return Err(msg);
        }
        self.flush_pending_brush_save()?;
        if self.pending_bulk_edit.is_some() || self.import_dialog.writes_metadata_running() {
            let msg = tr("Wait for the current bulk photo update or import to finish.").to_owned();
            self.error = Some(msg.clone());
            return Err(msg);
        }
        if self.pending_batch_denoise.is_none() {
            return Ok(ActiveSaveGuard { _lock: None });
        }
        let guard = gate.try_lock().map_err(|_| {
            let msg = tr("Batch Denoise is saving a photo. Please retry.").to_owned();
            self.error = Some(msg.clone());
            msg
        })?;
        let ctx = self.last_ctx.clone().unwrap_or_default();
        self.poll_batch_denoise(&ctx);
        Ok(ActiveSaveGuard { _lock: Some(guard) })
    }

    /// Serialized non-active curation RMW returning [`rawr_catalog::SidecarPersistError`]
    /// so callers know whether `.rawr.json` committed before any secondary `.xmp`/SQLite error.
    pub(super) fn update_non_active_curation_guarded_staged(
        &mut self,
        path: &Path,
        update: impl FnOnce(&mut PhotoCuration),
    ) -> Result<(), rawr_catalog::SidecarPersistError> {
        let gate = std::sync::Arc::clone(&self.batch_commit);
        let _guard = self.guard_sidecar_write(&gate).map_err(|msg| {
            rawr_catalog::SidecarPersistError::BeforeJsonCommit(std::io::Error::other(msg))
        })?;
        self.catalog
            .update_curation_quick_staged(path, update)
            .map(|_| ())
    }

    /// Serialized non-active curation RMW held across load -> mutate -> persist under `batch_commit`.
    pub(super) fn update_non_active_curation_guarded(
        &mut self,
        path: &Path,
        update: impl FnOnce(&mut PhotoCuration),
    ) -> Result<(), String> {
        self.update_non_active_curation_guarded_staged(path, update)
            .map_err(|e| e.to_string())
    }

    /// Serialized non-active sidecar RMW held across load -> mutate -> persist under `batch_commit`.
    pub(super) fn edit_non_active_sidecar_guarded(
        &mut self,
        path: &Path,
        mutate: impl FnOnce(&mut SidecarDocument),
    ) -> Result<(), String> {
        let gate = std::sync::Arc::clone(&self.batch_commit);
        let _guard = self.guard_sidecar_write(&gate)?;
        let loaded = load_sidecar_checked(path);
        if let Some(sc_err) = loaded.rawr_json_error {
            return Err(sc_err.to_string());
        }
        let mut doc = loaded.doc;
        mutate(&mut doc);
        self.catalog
            .persist_sidecar(path, &doc)
            .map_err(|e| e.to_string())
    }

    pub(super) fn poll_batch_denoise(&mut self, ctx: &Context) {
        // Poll Batch AI Denoise queue
        let mut commits = Vec::new();
        let mut batch_progress: Option<String> = None;
        let mut batch_done: Option<Result<BatchDenoiseSummary, String>> = None;
        if let Some(job) = &self.pending_batch_denoise {
            loop {
                match job.rx.try_recv() {
                    Ok(BatchDenoiseMsg::Progress(msg)) => {
                        batch_progress = Some(msg);
                    }
                    Ok(BatchDenoiseMsg::PhotoCommitted {
                        path,
                        ai_enhance,
                        superseded_old_cache,
                    }) => {
                        commits.push((path, ai_enhance, superseded_old_cache));
                    }
                    Ok(BatchDenoiseMsg::Done(summary)) => {
                        batch_done = Some(Ok(summary));
                        break;
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        batch_done = Some(Err(
                            tr("Batch AI Denoise worker stopped unexpectedly").to_owned()
                        ));
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                }
            }
        }
        for (path, ai, old) in commits {
            if self
                .selected
                .as_deref()
                .is_some_and(|sel| paths_match_identity(sel, &path))
            {
                // Adopt only the worker's layer. Other edits may be dirty on the UI.
                let active = &mut self.sidecar.ai_enhance;
                active.denoise_cache_file.clone_from(&ai.denoise_cache_file);
                active.denoise_model = ai.denoise_model;
                active.denoise_strength = ai.denoise_strength;
                active.denoise_enabled = ai.denoise_enabled;
                self.request_resolve_active_ai_layer(ctx);
            }
            if let Some(old) = old
                && Some(&old) != ai.denoise_cache_file.as_ref()
            {
                // Only the UI can authorize pruning after reconciliation. Recheck
                // disk ownership and do the directory lookup outside the frame.
                let cache_dir = self.ai_cache_dir.clone();
                rayon::spawn(move || {
                    let disk = rawr_catalog::load_sidecar_checked(&path);
                    if disk.rawr_json_error.is_none()
                        && disk.doc.ai_enhance.denoise_cache_file == ai.denoise_cache_file
                        && let Err(error) =
                            rawr_ai::delete_owned_ai_cache_file(&cache_dir, &path, "denoise", &old)
                    {
                        tracing::warn!(%error, photo = %path.display(), "Could not prune old denoise generation");
                    }
                });
            }
        }
        if let Some(msg) = batch_progress {
            self.set_batch_denoise_status(Some(msg));
        }
        if let Some(outcome) = batch_done {
            self.pending_batch_denoise = None;
            self.set_batch_denoise_status(None);
            match outcome {
                Ok(BatchDenoiseSummary {
                    succeeded,
                    failed,
                    cancelled,
                    first_error,
                }) => {
                    self.refresh();
                    if failed > 0 {
                        self.error = Some(first_error.unwrap_or_else(|| {
                            tr_format!("Batch AI Denoise failed on {0} photo(s).", failed)
                        }));
                    } else {
                        self.error = None;
                    }
                    self.status_banner = Some(if cancelled {
                        tr_format!("Batch AI Denoise cancelled ({0} completed).", succeeded)
                    } else if failed > 0 {
                        tr_format!(
                            "Batch AI Denoise complete: {0} denoised, {1} failed.",
                            succeeded,
                            failed
                        )
                    } else {
                        tr_format!(
                            "Batch AI Denoise complete: {0} photo(s) enhanced.",
                            succeeded
                        )
                    });
                }
                Err(e) => {
                    self.error = Some(e);
                }
            }
        }
    }
}

/// Serialize the read/modify/write with active and non-active saves. Notify the UI before
/// releasing the gate, including when JSON committed but a later sync failed.
pub(super) fn commit_denoise_result(
    gate: &Mutex<()>,
    tx: &mpsc::Sender<BatchDenoiseMsg>,
    cache_dir: &std::path::Path,
    path: &std::path::Path,
    image: &rawr_decode::DecodedImage,
    strength: f32,
) -> Result<(), String> {
    let name = rawr_ai::cache_filename_for_media_generation(path, "denoise");
    rawr_ai::save_enhanced_image_cache(&cache_dir.join(&name), image).map_err(|e| e.to_string())?;
    let mut committed = false;
    let result = (|| {
        let _guard = gate
            .lock()
            .map_err(|_| tr("Batch sidecar synchronization failed.").to_owned())?;
        let loaded = rawr_catalog::load_sidecar_checked(path);
        if let Some(e) = loaded.rawr_json_error {
            return Err(e.to_string());
        }
        let mut doc = loaded.doc;
        let old = doc.ai_enhance.denoise_cache_file.replace(name.clone());
        doc.ai_enhance.denoise_model = Some(image.metadata.decoder_backend.clone());
        doc.ai_enhance.denoise_strength = strength;
        doc.ai_enhance.denoise_enabled = true;
        let result = rawr_catalog::save_sidecar_staged(path, &doc);
        committed = result.is_ok() || result.as_ref().is_err_and(|e| e.json_committed());
        if committed {
            let _ = tx.send(BatchDenoiseMsg::PhotoCommitted {
                path: path.to_owned(),
                ai_enhance: doc.ai_enhance,
                superseded_old_cache: old.filter(|old| result.is_ok() && *old != name),
            });
        }
        result.map_err(|e| e.to_string())
    })();
    if !committed
        && let Err(error) = rawr_ai::delete_owned_ai_cache_file(cache_dir, path, "denoise", &name)
    {
        tracing::warn!(%error,photo=%path.display(),"Could not clean up uncommitted denoise generation");
    }
    result
}
