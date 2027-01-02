//! Client Review & Approval workflow for RAWr.
//!
//! Exports self-contained offline HTML5 proofing galleries with client favorites,
//! region-specific annotations (pins & boxes), revision requests, approval decisions,
//! and an offline-downloadable feedback file; imports and cryptographically verifies
//! feedback against the exported gallery files; lets the photographer inspect annotations
//! directly on each photo, mark notes resolved, jump to Develop, and create a RAWr
//! Collection (Album) of approved photographs.

mod actions;
mod delivery;
mod store;
#[cfg(test)]
mod tests;
mod ui;
mod ui_review;
mod worker;

use super::RawrApp;
use crate::i18n::tr;
use egui::{Context, Id, TextureHandle, TextureOptions};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::time::Duration;
use store::{CorruptSessionNotice, ReviewSession};
use ui::{ExportSource, UiAction, UiDraft, UiTab, UiView};
use worker::{
    ExportJobMsg, ImportJobMsg, PendingExportJob, PendingImportJob, PendingLoadJob,
    PendingPreviewJob, PreviewJobSpec,
};

const REVIEWS_SUBDIR: &str = "client_reviews";

#[derive(Default)]
pub(super) struct ClientReview {
    open: bool,
    loaded_dir: Option<PathBuf>,
    load_job: Option<PendingLoadJob>,
    sessions: Vec<ReviewSession>,
    warnings: Vec<CorruptSessionNotice>,
    blocked_ids: HashSet<String>,
    selected_session_id: Option<String>,
    draft: UiDraft,
    next_job_id: u64,
    export_job: Option<PendingExportJob>,
    import_job: Option<PendingImportJob>,
    preview_job: Option<PendingPreviewJob>,
    preview_key: Option<(String, String)>,
    preview_texture: Option<TextureHandle>,
    preview_error: Option<String>,
    error: Option<String>,
    status: Option<String>,
}

impl Drop for ClientReview {
    fn drop(&mut self) {
        self.cancel_jobs();
    }
}

impl ClientReview {
    pub(super) fn is_open(&self) -> bool {
        self.open
    }

    pub(super) fn cancel(&mut self) {
        self.cancel_jobs();
        self.open = false;
    }

    fn cancel_jobs(&mut self) {
        if let Some(job) = self.load_job.take() {
            job.cancel.store(true, Ordering::Release);
        }
        if let Some(job) = self.export_job.take() {
            job.cancel.store(true, Ordering::Release);
        }
        if let Some(job) = self.import_job.take() {
            job.cancel.store(true, Ordering::Release);
        }
        if let Some(job) = self.preview_job.take() {
            job.cancel.store(true, Ordering::Release);
        }
        self.preview_key = None;
        self.preview_texture = None;
        self.preview_error = None;
    }

    fn alloc_job_id(&mut self) -> u64 {
        self.next_job_id = self.next_job_id.wrapping_add(1).max(1);
        self.next_job_id
    }

    fn selected_session(&self) -> Option<&ReviewSession> {
        let id = self.selected_session_id.as_deref()?;
        self.sessions.iter().find(|s| s.session_id == id)
    }

    fn install_sessions(&mut self, dir: &Path, report: store::StoreLoadReport) {
        let prev_selected = self.selected_session_id.clone();
        self.loaded_dir = Some(dir.to_path_buf());
        self.sessions = report.sessions;
        self.warnings = report.warnings;
        self.blocked_ids = report.blocked_ids;

        let next_id = prev_selected
            .filter(|id| self.sessions.iter().any(|s| s.session_id == *id))
            .or_else(|| self.sessions.first().map(|s| s.session_id.clone()));
        self.select_session_internal(next_id);
    }

    pub(super) fn select_session_internal(&mut self, id: Option<String>) {
        self.selected_session_id = id;
        self.draft.confirm_delete_session_id = None;
        self.draft.selected_annotation_id = None;
        self.draft.collection_name_edited = false;
        self.draft.collection_target_album_id = None;
        self.clear_preview();

        if let Some(session) = self.selected_session().cloned() {
            let first_photo = session.photos.first().map(|p| p.photo_id.clone());
            self.draft.selected_photo_id = first_photo.clone();
            self.sync_photographer_note_draft(first_photo.as_deref());
        } else {
            self.draft.selected_photo_id = None;
            self.draft.photographer_note_draft.clear();
        }
    }

    fn sync_photographer_note_draft(&mut self, photo_id: Option<&str>) {
        let note = photo_id
            .and_then(|pid| self.selected_session()?.reviewed_for(pid))
            .map(|r| r.photographer_note.clone())
            .unwrap_or_default();
        self.draft.photographer_note_draft = note;
    }

    fn clear_preview(&mut self) {
        if let Some(job) = self.preview_job.take() {
            job.cancel.store(true, Ordering::Release);
        }
        self.preview_key = None;
        self.preview_texture = None;
        self.preview_error = None;
    }

    fn refresh_sessions(
        &mut self,
        dir: &Path,
        ctx: &Context,
        workers: &std::sync::Arc<std::sync::atomic::AtomicUsize>,
    ) {
        self.load_job = None;
        self.loaded_dir = None;
        self.error = None;
        if matches!(dir.try_exists(), Ok(false)) {
            self.install_sessions(dir, store::StoreLoadReport::default());
            return;
        }
        match worker::spawn_load_sessions(dir.to_path_buf(), workers, ctx) {
            Ok(job) => self.load_job = Some(job),
            Err(err) => self.error = Some(err),
        }
    }

    fn sessions_ready(
        &mut self,
        dir: &Path,
        ctx: &Context,
        workers: &std::sync::Arc<std::sync::atomic::AtomicUsize>,
    ) -> bool {
        if self.loaded_dir.as_deref() == Some(dir) {
            return true;
        }
        if let Some(job) = self.load_job.take()
            && job.dir == dir
        {
            match job.rx.try_recv() {
                Ok(report) => {
                    self.install_sessions(dir, report);
                    return true;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.error =
                        Some(tr("Review session loading stopped unexpectedly.").to_owned());
                }
                Err(mpsc::TryRecvError::Empty) => {
                    ctx.request_repaint_after(Duration::from_millis(60));
                    self.load_job = Some(job);
                }
            }
        }
        let modal = egui::Modal::new(Id::unique("client-review-loading")).show(ctx, |ui| {
            if let Some(e) = &self.error {
                ui.label(e);
                if ui.button(tr("Retry")).clicked() {
                    self.refresh_sessions(dir, ctx, workers);
                }
            } else if self.load_job.is_some() {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(tr("Loading client review sessions..."));
                });
            } else {
                self.refresh_sessions(dir, ctx, workers);
            }
            ui.button(tr("Cancel")).clicked()
        });
        if modal.should_close() || modal.inner {
            self.cancel();
        }
        false
    }
}

impl RawrApp {
    pub(super) fn client_review_dir(&self) -> PathBuf {
        self.data_dir.join(REVIEWS_SUBDIR)
    }

    pub(super) fn open_client_review(&mut self, ctx: &Context) {
        if self.client_review.open || self.any_modal_open() {
            return;
        }
        self.flush_catalog_if_dirty();
        let dir = self.client_review_dir();
        if self.client_review.loaded_dir.as_deref() != Some(&dir) {
            self.client_review
                .refresh_sessions(&dir, ctx, &self.active_photo_workers);
        }

        self.client_review.open = true;
        if self.client_review.loaded_dir.is_some() {
            self.client_review.error = None;
        }
        self.client_review.status = None;

        let selected_count = self.client_review_selected_entries().len();
        let scope_count = self.client_review_scope_entries().len();
        self.client_review.draft.revision_parent_session_id = None;
        self.client_review.draft.revision_round = 1;
        self.client_review.draft.export_source = if selected_count > 0 {
            ExportSource::Selected
        } else {
            ExportSource::CurrentScope
        };

        if self
            .client_review
            .draft
            .gallery_options
            .title
            .trim()
            .is_empty()
            || self.client_review.draft.gallery_options.title == "Client Review Gallery"
        {
            let scope_label = self.filmstrip_scope_label();
            self.client_review.draft.gallery_options.title =
                actions::default_gallery_title_for_scope(
                    self.catalog.active_folder(),
                    &scope_label,
                );
        }

        self.client_review.draft.tab = if selected_count > 0 {
            UiTab::Export
        } else if !self.client_review.sessions.is_empty() || scope_count == 0 {
            UiTab::Review
        } else {
            UiTab::Export
        };

        self.sync_default_collection_name();
        ctx.request_repaint();
    }

    pub(super) fn show_client_review(&mut self, ctx: &Context) {
        if !self.client_review.open {
            if self.client_review.export_job.is_some()
                || self.client_review.import_job.is_some()
                || self.client_review.preview_job.is_some()
                || self.client_review.load_job.is_some()
            {
                self.client_review.cancel_jobs();
            }
            return;
        }

        let dir = self.client_review_dir();
        if !self
            .client_review
            .sessions_ready(&dir, ctx, &self.active_photo_workers)
        {
            return;
        }
        self.poll_client_review_jobs(ctx);
        self.sync_default_collection_name();
        self.ensure_client_review_preview(ctx);

        let selected_photo_count = self.client_review_selected_entries().len();
        let scope_photo_count = self.client_review_scope_entries().len();
        let (revision_revisions_count, revision_all_count) = self.revision_parent_photo_counts();

        let cr = &mut self.client_review;
        let active_session = cr
            .selected_session_id
            .as_deref()
            .and_then(|id| cr.sessions.iter().find(|s| s.session_id == id));
        let export_progress = cr.export_job.as_ref().map(|j| &j.progress);
        let importing_feedback = cr.import_job.is_some();

        let view = UiView {
            sessions: &cr.sessions,
            selected_session_id: cr.selected_session_id.as_deref(),
            active_session,
            albums: &self.albums,
            selected_photo_count,
            scope_photo_count,
            revision_revisions_count,
            revision_all_count,
            export_progress,
            importing_feedback,
            preview_texture: cr.preview_texture.as_ref(),
            preview_loading: cr.preview_job.is_some(),
            preview_error: cr.preview_error.as_deref(),
            warnings: &cr.warnings,
            error: cr.error.as_deref(),
            status: cr.status.as_deref(),
        };

        let action = ui::show_modal(ctx, &mut cr.draft, &view);
        self.handle_client_review_action(action, ctx);
    }

    fn revision_parent_photo_counts(&self) -> (usize, usize) {
        let Some(parent_id) = self
            .client_review
            .draft
            .revision_parent_session_id
            .as_deref()
        else {
            return (0, 0);
        };
        let Some(session) = self
            .client_review
            .sessions
            .iter()
            .find(|s| s.session_id == parent_id)
        else {
            return (0, 0);
        };
        let rev_count = session
            .photos
            .iter()
            .filter(|b| {
                session.reviewed_for(&b.photo_id).is_some_and(|r| {
                    r.association.is_verified()
                        && (r.decision
                            == rawr_export::web_gallery::ReviewDecision::RevisionRequested
                            || r.unresolved_annotation_count() > 0)
                })
            })
            .count();
        (rev_count, session.photos.len())
    }

    fn sync_default_collection_name(&mut self) {
        if self.client_review.draft.collection_name_edited {
            return;
        }
        let Some(title) = self
            .client_review
            .selected_session()
            .map(|s| s.gallery_title.clone())
        else {
            return;
        };
        let kind = self.client_review.draft.collection_kind;
        self.client_review.draft.collection_name =
            self.suggest_unique_collection_name(&title, kind);
    }

    fn handle_client_review_action(&mut self, action: UiAction, ctx: &Context) {
        match action {
            UiAction::None => {}
            UiAction::Close => self.client_review.cancel(),
            UiAction::SelectSession(id) => {
                self.client_review.select_session_internal(Some(id));
                self.client_review.draft.tab = UiTab::Review;
                self.client_review.error = None;
                self.sync_default_collection_name();
            }
            UiAction::StartNewGallery => {
                self.client_review.draft.revision_parent_session_id = None;
                self.client_review.draft.revision_round = 1;
                self.client_review.draft.export_source =
                    if !self.client_review_selected_entries().is_empty() {
                        ExportSource::Selected
                    } else {
                        ExportSource::CurrentScope
                    };
                self.client_review.draft.tab = UiTab::Export;
                self.client_review.error = None;
            }
            UiAction::ChooseOutputDir => {
                if let Some(dir) = rfd::FileDialog::new()
                    .set_title(tr("Choose Client Review Gallery Output Folder"))
                    .pick_folder()
                {
                    self.client_review.draft.output_dir = Some(dir);
                    self.client_review.error = None;
                }
            }
            UiAction::StartExport => self.start_client_review_export(ctx),
            UiAction::CancelExport => {
                if let Some(job) = self.client_review.export_job.take() {
                    job.cancel.store(true, Ordering::Release);
                    self.client_review.status =
                        Some(tr("Client review gallery export cancelled.").to_owned());
                }
            }
            UiAction::PickImportFeedback => {
                if let Some(path) = rfd::FileDialog::new()
                    .set_title(tr("Import Client Review Feedback JSON"))
                    .add_filter(tr("Client Review Feedback (JSON)"), &["json"])
                    .pick_file()
                {
                    self.start_client_review_import(path, ctx);
                }
            }
            UiAction::CancelImport => {
                if let Some(job) = self.client_review.import_job.take() {
                    job.cancel.store(true, Ordering::Release);
                    self.client_review.status = Some(tr("Feedback import cancelled.").to_owned());
                }
            }
            UiAction::SelectReviewPhoto(photo_id) => {
                self.client_review.draft.selected_photo_id = Some(photo_id.clone());
                self.client_review.draft.selected_annotation_id = None;
                self.client_review
                    .sync_photographer_note_draft(Some(&photo_id));
                self.client_review.clear_preview();
            }
            UiAction::ToggleAnnotationResolved {
                photo_id,
                annotation_id,
            } => {
                self.toggle_review_annotation_resolved(&photo_id, &annotation_id);
            }
            UiAction::SavePhotographerNote { photo_id, note } => {
                self.save_review_photographer_note(&photo_id, note);
            }
            UiAction::OpenPhotoInDevelop(path) => {
                self.open_reviewed_photo_in_develop(path, ctx);
            }
            UiAction::OpenSessionGalleryInBrowser(session_id) => {
                self.open_session_gallery_in_browser(&session_id);
            }
            UiAction::PrepareNextRound {
                session_id,
                revisions_only,
            } => {
                self.prepare_next_revision_round(&session_id, revisions_only);
            }
            UiAction::CreateOrUpdateCollection => {
                self.create_collection_from_client_review(ctx);
            }
            UiAction::CollectionSelectionChanged => {
                self.client_review.draft.collection_name_edited = false;
                self.sync_default_collection_name();
            }
            UiAction::OpenExistingAlbumInLibrary(album_id) => {
                self.open_collection_in_library(album_id, ctx);
            }
            UiAction::SyncClientMarksToCatalog => {
                self.sync_client_marks_to_catalog();
            }
            UiAction::DeleteSession(session_id) => {
                self.delete_client_review_session(&session_id);
            }
            UiAction::QuarantineCorrupt(path) => {
                let dir = self.client_review_dir();
                match store::quarantine_corrupt_file(&dir, &path) {
                    Ok(Some(backup)) => {
                        self.client_review
                            .refresh_sessions(&dir, ctx, &self.active_photo_workers);
                        self.client_review.error = None;
                        self.client_review.status = Some(tr_format!(
                            "Backed up damaged review session to {0}.",
                            backup.file_name().unwrap_or_default().to_string_lossy()
                        ));
                    }
                    Ok(None) => {
                        self.client_review
                            .refresh_sessions(&dir, ctx, &self.active_photo_workers);
                    }
                    Err(err) => self.client_review.error = Some(err),
                }
            }
            UiAction::DismissError => self.client_review.error = None,
            UiAction::DismissStatus => self.client_review.status = None,
        }
    }

    fn ensure_client_review_preview(&mut self, ctx: &Context) {
        if self.client_review.draft.tab != UiTab::Review {
            return;
        }
        let Some(session) = self.client_review.selected_session().cloned() else {
            return;
        };
        let Some(photo_id) = self.client_review.draft.selected_photo_id.clone() else {
            return;
        };
        let wanted = (session.session_id.clone(), photo_id.clone());
        if self.client_review.preview_key.as_ref() == Some(&wanted) {
            return;
        }
        let Some(binding) = session.binding_for(&photo_id).cloned() else {
            return;
        };

        self.client_review.clear_preview();
        self.client_review.preview_key = Some(wanted);
        let job_id = self.client_review.alloc_job_id();
        let spec = PreviewJobSpec {
            job_id,
            session_id: session.session_id,
            gallery_dir: session.gallery_dir,
            binding,
            thumb_cache: self.catalog.thumbnail_cache().clone(),
        };
        match worker::spawn_preview_loader(spec, &self.active_photo_workers, ctx) {
            Ok(job) => self.client_review.preview_job = Some(job),
            Err(err) => self.client_review.preview_error = Some(err),
        }
    }

    pub(super) fn poll_client_review_jobs(&mut self, ctx: &Context) {
        self.poll_export_job(ctx);
        self.poll_import_job(ctx);
        self.poll_preview_job(ctx);
    }

    fn poll_export_job(&mut self, ctx: &Context) {
        let Some(mut job) = self.client_review.export_job.take() else {
            return;
        };
        loop {
            match job.rx.try_recv() {
                Ok(ExportJobMsg::Progress { job_id, progress }) => {
                    if job_id == job.job_id {
                        job.progress = progress;
                    }
                }
                Ok(ExportJobMsg::Cancelled { job_id }) => {
                    if job_id == job.job_id {
                        self.client_review.status =
                            Some(tr("Client review gallery export cancelled.").to_owned());
                        return;
                    }
                }
                Ok(ExportJobMsg::Done {
                    job_id,
                    result: Ok(outcome),
                }) => {
                    if job_id == job.job_id {
                        self.finish_client_review_export(*outcome);
                        return;
                    }
                }
                Ok(ExportJobMsg::Done {
                    job_id,
                    result: Err(err),
                }) => {
                    if job_id == job.job_id {
                        self.client_review.error = Some(err);
                        return;
                    }
                }
                Err(mpsc::TryRecvError::Empty) => {
                    ctx.request_repaint_after(Duration::from_millis(80));
                    self.client_review.export_job = Some(job);
                    return;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.client_review.error =
                        Some(tr("Client review export worker stopped unexpectedly.").to_owned());
                    return;
                }
            }
        }
    }

    fn poll_import_job(&mut self, ctx: &Context) {
        let Some(job) = self.client_review.import_job.take() else {
            return;
        };
        loop {
            match job.rx.try_recv() {
                Ok(ImportJobMsg::Cancelled { job_id }) => {
                    if job_id == job.job_id {
                        self.client_review.status =
                            Some(tr("Feedback import cancelled.").to_owned());
                        return;
                    }
                }
                Ok(ImportJobMsg::Done {
                    job_id,
                    result: Ok(outcome),
                }) => {
                    if job_id == job.job_id {
                        self.finish_client_review_import(*outcome);
                        return;
                    }
                }
                Ok(ImportJobMsg::Done {
                    job_id,
                    result: Err(err),
                }) => {
                    if job_id == job.job_id {
                        self.client_review.error = Some(err);
                        return;
                    }
                }
                Err(mpsc::TryRecvError::Empty) => {
                    ctx.request_repaint_after(Duration::from_millis(80));
                    self.client_review.import_job = Some(job);
                    return;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.client_review.error =
                        Some(tr("Feedback import worker stopped unexpectedly.").to_owned());
                    return;
                }
            }
        }
    }

    fn poll_preview_job(&mut self, ctx: &Context) {
        let Some(job) = self.client_review.preview_job.take() else {
            return;
        };
        let expected_key = (job.session_id.clone(), job.photo_id.clone());
        if self.client_review.preview_key.as_ref() != Some(&expected_key) {
            job.cancel.store(true, Ordering::Release);
            return;
        }
        match job.rx.try_recv() {
            Ok(res) => {
                if res.job_id != job.job_id
                    || self
                        .client_review
                        .preview_key
                        .as_ref()
                        .is_none_or(|(sid, pid)| sid != &res.session_id || pid != &res.photo_id)
                {
                    return;
                }
                match res.image {
                    Ok(color_image) => {
                        let tex_name = format!(
                            "rawr_client_review_preview:{}:{}",
                            res.session_id, res.photo_id
                        );
                        self.client_review.preview_texture =
                            Some(ctx.load_texture(tex_name, color_image, TextureOptions::LINEAR));
                        self.client_review.preview_error = None;
                    }
                    Err(err) => {
                        self.client_review.preview_texture = None;
                        self.client_review.preview_error = Some(err);
                    }
                }
            }
            Err(mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(Duration::from_millis(60));
                self.client_review.preview_job = Some(job);
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                self.client_review.preview_error =
                    Some(tr("Preview loader stopped unexpectedly.").to_owned());
            }
        }
    }
}
