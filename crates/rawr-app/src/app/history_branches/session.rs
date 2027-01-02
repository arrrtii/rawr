//! Async store loading, live session reconciliation, atomic persistence, and preview polling
//! for History Branches.

use super::super::RawrApp;
use super::model::PhotoBranchStore;
use super::preview::{
    CompareSlot, DEFAULT_PREVIEW_EDGE, HIRES_PREVIEW_EDGE, PreviewPairRequest, PreviewWorker,
};
use super::store::{self, PendingStoreLoad, STORE_SUBDIR, StoreLoadOutcome, now_unix_secs};
use crate::i18n::tr;
use egui::{Context, TextureOptions};
use rawr_core::EditRecipe;
use std::path::PathBuf;
use std::sync::mpsc;

impl RawrApp {
    pub(super) fn history_branches_dir(&self) -> PathBuf {
        self.data_dir.join(STORE_SUBDIR)
    }

    pub(super) fn ensure_history_branches_loaded(&mut self, ctx: &Context) {
        let key = (self.photo_session_id, self.selected.clone());
        if self.history_branches.loaded_key.as_ref() == Some(&key)
            && self.history_branches.store.is_some()
        {
            return;
        }
        if let Some(pending) = &self.history_branches.pending_load
            && pending.photo_session_id == self.photo_session_id
            && Some(&pending.target_path) == self.selected.as_ref()
        {
            return;
        }

        self.history_branches.clear_photo_session_cache();
        let Some(media_path) = self.selected.clone() else {
            let store = PhotoBranchStore::from_session_history(
                tr("In-memory photo").to_owned(),
                self.history.entries(),
                &self.history_labels,
                self.history.cursor(),
                &self.sidecar,
                now_unix_secs(),
            );
            self.history_branches.loaded_key = Some(key);
            self.history_branches.store = Some(store);
            self.history_branches.bump_store_revision();
            return;
        };

        let dir = self.history_branches_dir();
        match PendingStoreLoad::spawn(
            dir,
            media_path,
            self.photo_session_id,
            &self.active_photo_workers,
            ctx,
        ) {
            Ok(loader) => self.history_branches.pending_load = Some(loader),
            Err(err) => self.history_branches.error = Some(err),
        }
    }

    pub(super) fn poll_history_branch_loader(&mut self, ctx: &Context) -> bool {
        if self.history_branches.store.is_some() {
            return true;
        }
        if let Some(loader) = self.history_branches.pending_load.take() {
            if loader.photo_session_id != self.photo_session_id
                || Some(&loader.target_path) != self.selected.as_ref()
            {
                return false;
            }
            match loader.try_recv() {
                Ok(outcome) => {
                    self.install_store_load_outcome(outcome);
                    return true;
                }
                Err(mpsc::TryRecvError::Empty) => {
                    self.history_branches.pending_load = Some(loader);
                    ctx.request_repaint_after(std::time::Duration::from_millis(50));
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.history_branches.error =
                        Some(tr("History branch loader stopped unexpectedly.").to_owned());
                }
            }
        }

        let modal =
            egui::Modal::new(egui::Id::unique("history-branches-loading")).show(ctx, |ui| {
                if let Some(err) = &self.history_branches.error {
                    ui.colored_label(ui.visuals().error_fg_color, err);
                    return ui.button(tr("Close")).clicked();
                }
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(tr("Loading history branches…"));
                });
                ui.button(tr("Cancel")).clicked()
            });
        if modal.should_close() || modal.inner {
            self.history_branches.cancel();
        }
        false
    }

    fn install_store_load_outcome(&mut self, outcome: StoreLoadOutcome) {
        let photo_name = self
            .selected
            .as_deref()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| tr("Photo").to_owned());
        let now = now_unix_secs();

        let (mut store, corrupt_notice, needs_save) = match outcome {
            StoreLoadOutcome::Missing => (
                PhotoBranchStore::from_session_history(
                    photo_name,
                    self.history.entries(),
                    &self.history_labels,
                    self.history.cursor(),
                    &self.sidecar,
                    now,
                ),
                None,
                self.history.entries().len() > 1 || !self.sidecar.virtual_copies.is_empty(),
            ),
            StoreLoadOutcome::Loaded(mut loaded) => {
                let changed = loaded.reconcile_with_session(
                    self.history.entries(),
                    &self.history_labels,
                    self.history.cursor(),
                    &self.sidecar,
                    now,
                );
                (*loaded, None, changed)
            }
            StoreLoadOutcome::Corrupt(notice) => {
                let session_only = PhotoBranchStore::from_session_history(
                    photo_name,
                    self.history.entries(),
                    &self.history_labels,
                    self.history.cursor(),
                    &self.sidecar,
                    now,
                );
                (session_only, Some(notice), false)
            }
        };

        if store.active_head_node().is_none()
            && let Some(first_id) = store.branches.first().map(|b| b.id.clone())
        {
            store.active_branch_id = first_id;
        }

        self.history_branches.loaded_key = Some((self.photo_session_id, self.selected.clone()));
        self.history_branches.store = Some(store);
        self.history_branches.corrupt_notice = corrupt_notice;
        self.history_branches.store_save_dirty = false;
        self.history_branches.bump_store_revision();
        if needs_save {
            self.queue_branch_save();
        }
    }

    pub(super) fn reconcile_loaded_branches_with_live_session(&mut self) {
        let Some(store) = self.history_branches.store.as_mut() else {
            return;
        };
        let changed = store.reconcile_with_session(
            self.history.entries(),
            &self.history_labels,
            self.history.cursor(),
            &self.sidecar,
            now_unix_secs(),
        );
        if changed {
            self.history_branches.bump_store_revision();
            if self.selected.is_some() && self.history_branches.corrupt_notice.is_none() {
                self.queue_branch_save();
            }
        }
    }

    pub(super) fn save_history_branches_store(&mut self) -> Result<(), String> {
        // A manual retry or branch action must never be overtaken by an older snapshot.
        self.poll_branch_save(true);
        if self
            .history_branches
            .loaded_key
            .as_ref()
            .and_then(|(_, p)| p.as_ref())
            != self.selected.as_ref()
        {
            return Err(tr("The active photo changed. Reopen History Branches.").into());
        }
        let Some(media_path) = self.selected.as_deref() else {
            return Ok(());
        };
        let Some(store) = self.history_branches.store.as_ref() else {
            return Ok(());
        };
        let dir = self.history_branches_dir();
        let blocked = self.history_branches.corrupt_notice.is_some();
        match store::save_photo_store(&dir, media_path, store, blocked) {
            Ok(_) => {
                self.history_branches.store_save_dirty = false;
                Ok(())
            }
            Err(err) => {
                self.history_branches.store_save_dirty = true;
                self.history_branches.error = Some(err.clone());
                Err(err)
            }
        }
    }

    pub(super) fn history_branches_apply_blocked_reason(&self) -> Option<String> {
        if self.selected.is_none() && self.decoded.is_none() {
            return Some(tr("Open a photo before modifying Develop branches.").to_owned());
        }
        if self.sidecar_load_error.is_some() {
            return Some(
                tr("Cannot apply branch edits while the photo sidecar has a load error.")
                    .to_owned(),
            );
        }
        if self.relocation_busy() {
            return Some(tr("Wait for file move or rename to finish first.").to_owned());
        }
        if let Some(sel) = self.selected.as_deref()
            && self.path_busy_with_background_sidecar_writer(sel)
        {
            return Some(tr("Wait for the active batch edit on this photo to finish.").to_owned());
        }
        None
    }

    pub(super) fn poll_history_branch_previews(&mut self, ctx: &Context) {
        let Some(worker) = self.history_branches.preview_worker.as_ref() else {
            return;
        };
        if worker.photo_session_id != self.photo_session_id {
            self.history_branches.preview_worker = None;
            self.history_branches.preview_busy = false;
            return;
        }
        let current_gen = worker.current_generation();
        let (deliveries, disconnected) = worker.poll();
        for delivery in deliveries {
            match delivery.result {
                Ok(image) => {
                    self.history_branches.preview_unavailable = None;
                    let slot = match delivery.slot {
                        CompareSlot::Left => &mut self.history_branches.left_tex,
                        CompareSlot::Right => &mut self.history_branches.right_tex,
                    };
                    let name = match delivery.slot {
                        CompareSlot::Left => "hb_compare_left",
                        CompareSlot::Right => "hb_compare_right",
                    };
                    if let Some((fp, tex)) = slot.as_mut() {
                        tex.set(image, TextureOptions::LINEAR);
                        *fp = delivery.fingerprint;
                    } else {
                        let tex = ctx.load_texture(name, image, TextureOptions::LINEAR);
                        *slot = Some((delivery.fingerprint, tex));
                    }
                }
                Err(err) => {
                    self.history_branches.preview_unavailable = Some(err);
                }
            }
            if delivery.generation == current_gen {
                let left_done = self
                    .history_branches
                    .last_requested_pair
                    .and_then(|(_, _, lf, _)| lf)
                    .is_none_or(|lf| {
                        self.history_branches
                            .left_tex
                            .as_ref()
                            .is_some_and(|(fp, _)| *fp == lf)
                    });
                let right_done = self
                    .history_branches
                    .last_requested_pair
                    .and_then(|(_, _, _, rf)| rf)
                    .is_none_or(|rf| {
                        self.history_branches
                            .right_tex
                            .as_ref()
                            .is_some_and(|(fp, _)| *fp == rf)
                    });
                if left_done && right_done {
                    self.history_branches.preview_busy = false;
                }
            }
        }
        if disconnected {
            self.history_branches.preview_worker = None;
            self.history_branches.preview_busy = false;
        } else if self.history_branches.preview_busy {
            ctx.request_repaint_after(std::time::Duration::from_millis(80));
        }
    }

    pub(super) fn request_history_branch_previews(
        &mut self,
        ctx: &Context,
        left: Option<(u64, EditRecipe)>,
        right: Option<(u64, EditRecipe)>,
    ) {
        let Some(decoded) = self.decoded.clone() else {
            return;
        };
        let max_side = ctx.input(|i| i.max_texture_side) as u32;
        let edge = if self.history_branches.draft.compare_hires {
            HIRES_PREVIEW_EDGE
        } else {
            DEFAULT_PREVIEW_EDGE
        }
        .min(max_side.max(64));

        let key = (
            self.photo_session_id,
            edge,
            left.as_ref().map(|(fp, _)| *fp),
            right.as_ref().map(|(fp, _)| *fp),
        );
        if self.history_branches.last_requested_pair == Some(key) {
            return;
        }
        if left.is_none() && right.is_none() {
            return;
        }

        if self
            .history_branches
            .preview_worker
            .as_ref()
            .is_none_or(|w| w.photo_session_id != self.photo_session_id)
        {
            let depth = self.lens_blur_depth.as_ref().map(|(_, d)| d.clone());
            match PreviewWorker::spawn(
                self.photo_session_id,
                decoded,
                self.lens_db.clone(),
                depth,
                &self.active_photo_workers,
                ctx,
            ) {
                Ok(worker) => {
                    self.history_branches.preview_worker = Some(worker);
                    self.history_branches.preview_unavailable = None;
                }
                Err(err) => {
                    self.history_branches.preview_unavailable = Some(err);
                    return;
                }
            }
        }

        let need_left = left.filter(|(fp, _)| {
            self.history_branches
                .left_tex
                .as_ref()
                .is_none_or(|(cur, _)| *cur != *fp)
        });
        let need_right = right.filter(|(fp, _)| {
            self.history_branches
                .right_tex
                .as_ref()
                .is_none_or(|(cur, _)| *cur != *fp)
        });
        self.history_branches.last_requested_pair = Some(key);
        if need_left.is_none() && need_right.is_none() {
            self.history_branches.preview_busy = false;
            return;
        }

        if let Some(worker) = &self.history_branches.preview_worker {
            let req = PreviewPairRequest {
                photo_session_id: self.photo_session_id,
                max_edge: edge,
                left: need_left,
                right: need_right,
            };
            if worker.request(req).is_some() {
                self.history_branches.preview_busy = true;
                ctx.request_repaint_after(std::time::Duration::from_millis(60));
            }
        }
    }
}
