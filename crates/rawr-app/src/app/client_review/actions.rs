//! Photographer session actions for Client Review & Approval:
//! gallery export launch/completion, feedback import/apply, annotation resolution
//! persistence, revision round setup, and jumping directly to reviewed photos in Develop.

use super::super::RawrApp;
use super::super::ui_shortcuts_menus::open_in_os_default;
use super::store::{self, ReviewSession, now_unix_secs};
use super::ui::{ExportSource, UiTab};
use super::worker::{
    self, ExportJobOutcome, ExportJobSpec, ExportTargetEntry, FeedbackImportOutcome, ImportJobSpec,
};
use crate::i18n::tr;
use crate::library_view::WorkspaceMode;
use egui::Context;
use rawr_catalog::CatalogEntry;
use rawr_export::web_gallery::{ClientReviewOptions, ReviewDecision};
use rawr_platform::ai_cache::canonicalize_media_identity;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

impl RawrApp {
    pub(super) fn client_review_selected_entries(&self) -> Vec<CatalogEntry> {
        if !self.selected_paths.is_empty() {
            let mut ordered: Vec<CatalogEntry> = self
                .entries
                .iter()
                .filter(|e| !e.is_video && self.selected_paths.contains(&e.path))
                .cloned()
                .collect();
            if ordered.is_empty() {
                ordered = self
                    .all
                    .iter()
                    .filter(|e| !e.is_video && self.selected_paths.contains(&e.path))
                    .cloned()
                    .collect();
            }
            if !ordered.is_empty() {
                return ordered;
            }
        }
        if let Some(sel) = &self.selected
            && let Some(entry) = self
                .entries
                .iter()
                .find(|e| !e.is_video && &e.path == sel)
                .or_else(|| self.all.iter().find(|e| !e.is_video && &e.path == sel))
        {
            return vec![entry.clone()];
        }
        Vec::new()
    }

    pub(super) fn client_review_scope_entries(&self) -> Vec<CatalogEntry> {
        self.entries
            .iter()
            .filter(|e| !e.is_video)
            .cloned()
            .collect()
    }

    fn client_review_export_targets(&self) -> Vec<ExportTargetEntry> {
        match self.client_review.draft.export_source {
            ExportSource::Selected => self
                .client_review_selected_entries()
                .into_iter()
                .map(entry_to_export_target)
                .collect(),
            ExportSource::CurrentScope => self
                .client_review_scope_entries()
                .into_iter()
                .map(entry_to_export_target)
                .collect(),
            ExportSource::SessionRevisions => self.session_export_targets(true),
            ExportSource::SessionAll => self.session_export_targets(false),
        }
    }

    fn session_export_targets(&self, revisions_only: bool) -> Vec<ExportTargetEntry> {
        let Some(parent_id) = self
            .client_review
            .draft
            .revision_parent_session_id
            .as_deref()
        else {
            return Vec::new();
        };
        let Some(session) = self
            .client_review
            .sessions
            .iter()
            .find(|s| s.session_id == parent_id)
        else {
            return Vec::new();
        };
        let mut catalog_by_canon: HashMap<PathBuf, &CatalogEntry> = HashMap::new();
        for entry in self.all.iter().chain(self.entries.iter()) {
            catalog_by_canon.insert(canonicalize_media_identity(&entry.path), entry);
        }
        session
            .photos
            .iter()
            .filter(|binding| {
                if !revisions_only {
                    return true;
                }
                session.reviewed_for(&binding.photo_id).is_some_and(|rec| {
                    rec.association.is_verified()
                        && (rec.decision == ReviewDecision::RevisionRequested
                            || rec.unresolved_annotation_count() > 0)
                })
            })
            .map(|binding| {
                let canon = canonicalize_media_identity(&binding.source_path);
                if let Some(entry) = catalog_by_canon.get(&canon) {
                    entry_to_export_target((*entry).clone())
                } else {
                    ExportTargetEntry {
                        path: binding.source_path.clone(),
                        file_name: binding.file_name.clone(),
                        title: None,
                        caption: None,
                        exif_summary: None,
                    }
                }
            })
            .collect()
    }

    pub(super) fn start_client_review_export(&mut self, ctx: &Context) {
        if self.client_review.export_job.is_some() {
            return;
        }
        let Some(output_dir) = self
            .client_review
            .draft
            .output_dir
            .clone()
            .filter(|p| !p.as_os_str().is_empty())
        else {
            self.client_review.error =
                Some(tr("Choose an empty output folder for the review gallery first.").to_owned());
            return;
        };
        if let Err(msg) = self.flush_pending_brush_save() {
            self.client_review.error = Some(msg);
            return;
        }
        let targets = self.client_review_export_targets();
        if targets.is_empty() {
            self.client_review.error =
                Some(tr("No photos are available for the chosen export source.").to_owned());
            return;
        }

        let title = {
            let trimmed = self.client_review.draft.gallery_options.title.trim();
            if trimmed.is_empty() {
                tr("Client Review Gallery").to_owned()
            } else {
                trimmed.to_owned()
            }
        };

        // A revisions-only export can contain just one of the original photos.
        // Preserve the entire previous round, including its approvals and notes.
        let session_id = store::generate_unique_session_id(
            &title,
            &self.client_review.sessions,
            &self.client_review.blocked_ids,
        );
        let round = self.client_review.draft.revision_round.max(1);

        let mut gallery = self.client_review.draft.gallery_options.clone();
        gallery.title = title;
        let options = ClientReviewOptions {
            gallery,
            session_id,
            round,
            client_name: self.client_review.draft.client_name.trim().to_owned(),
            instructions: self.client_review.draft.instructions.trim().to_owned(),
            created_unix_secs: now_unix_secs(),
        };

        let job_id = self.client_review.alloc_job_id();
        let spec = ExportJobSpec {
            job_id,
            options,
            output_dir,
            targets,
            ai_cache_dir: self.ai_cache_dir.clone(),
            lens_db: std::sync::Arc::clone(&self.lens_db),
            open_in_browser: self.client_review.draft.open_in_browser,
        };
        match worker::spawn_export_worker(spec, &self.active_photo_workers, ctx) {
            Ok(job) => {
                self.client_review.export_job = Some(job);
                self.client_review.error = None;
                self.client_review.status = None;
            }
            Err(err) => self.client_review.error = Some(err),
        }
    }

    pub(super) fn finish_client_review_export(&mut self, outcome: ExportJobOutcome) {
        let dir = self.client_review_dir();
        let session = outcome.session;
        if self
            .client_review
            .sessions
            .iter()
            .any(|s| s.session_id.eq_ignore_ascii_case(&session.session_id))
        {
            self.client_review.error = Some(
                tr("A gallery with this ID already exists. The saved review is unchanged.")
                    .to_owned(),
            );
            return;
        }
        if let Err(err) = store::save_session(&dir, &session, &self.client_review.blocked_ids) {
            self.client_review.error = Some(err);
            return;
        }

        let session_id = session.session_id.clone();
        let photo_count = session.photos.len();
        let round = session.round;
        let title = session.gallery_title.clone();
        self.client_review.sessions.push(session);
        store::sort_sessions(&mut self.client_review.sessions);
        self.client_review.draft.revision_parent_session_id = None;
        self.client_review.draft.revision_round = 1;
        self.client_review.select_session_internal(Some(session_id));
        self.client_review.draft.tab = UiTab::Review;
        self.client_review.error = None;
        self.client_review.status = Some(tr_format!(
            "Exported offline review gallery \"{0}\" (Round {1}, {2} photo(s)).",
            title,
            round,
            photo_count
        ));
        self.status_banner = self.client_review.status.clone();

        if outcome.open_in_browser
            && let Err(err) = open_in_os_default(&outcome.index_html_path)
        {
            self.client_review.error = Some(tr_format!(
                "Exported gallery, but could not open {0}: {1}",
                outcome.index_html_path.display(),
                err
            ));
        }
    }

    pub(super) fn start_client_review_import(&mut self, feedback_path: PathBuf, ctx: &Context) {
        if self.client_review.import_job.is_some() {
            return;
        }
        if self.client_review.sessions.is_empty() {
            self.client_review.error = Some(
                tr("No saved Client Review sessions exist yet. Export a review gallery before importing client feedback.")
                    .to_owned(),
            );
            return;
        }
        let job_id = self.client_review.alloc_job_id();
        let spec = ImportJobSpec {
            job_id,
            feedback_path,
            sessions: self.client_review.sessions.clone(),
        };
        match worker::spawn_import_worker(spec, &self.active_photo_workers, ctx) {
            Ok(job) => {
                self.client_review.import_job = Some(job);
                self.client_review.error = None;
                self.client_review.status = Some(
                    tr("Verifying client feedback and exported gallery digests...").to_owned(),
                );
            }
            Err(err) => self.client_review.error = Some(err),
        }
    }

    pub(super) fn finish_client_review_import(&mut self, outcome: FeedbackImportOutcome) {
        let dir = self.client_review_dir();
        let Some(existing) = self
            .client_review
            .sessions
            .iter()
            .find(|s| s.session_id == outcome.session_id)
            .cloned()
        else {
            self.client_review.error = Some(
                tr("Target review session was removed before feedback import finished.").to_owned(),
            );
            return;
        };

        let mut updated = existing;
        updated.updated_unix_secs = now_unix_secs();
        updated.feedback = Some(outcome.imported);
        if let Err(err) = store::save_session(&dir, &updated, &self.client_review.blocked_ids) {
            self.client_review.error = Some(err);
            return;
        }

        let summary = updated.summary_counts();
        let sid = updated.session_id.clone();
        if let Some(slot) = self
            .client_review
            .sessions
            .iter_mut()
            .find(|s| s.session_id == sid)
        {
            *slot = updated;
        }
        store::sort_sessions(&mut self.client_review.sessions);
        self.client_review.select_session_internal(Some(sid));
        self.client_review.draft.tab = UiTab::Review;
        self.client_review.error = None;
        self.client_review.status = Some(if summary.issue_count > 0 {
            tr_format!(
                "Imported feedback: {0} approved, {1} favorites, {2} revisions, {3} note(s) ({4} verification warning(s)).",
                summary.approved,
                summary.favorites,
                summary.revision_requested,
                summary.total_annotations,
                summary.issue_count
            )
        } else {
            tr_format!(
                "Imported verified feedback: {0} approved, {1} favorites, {2} revisions, {3} note(s).",
                summary.approved,
                summary.favorites,
                summary.revision_requested,
                summary.total_annotations
            )
        });
    }

    pub(super) fn toggle_review_annotation_resolved(
        &mut self,
        photo_id: &str,
        annotation_id: &str,
    ) {
        let Some(session_id) = self.client_review.selected_session_id.clone() else {
            return;
        };
        let Some(mut candidate) = self
            .client_review
            .sessions
            .iter()
            .find(|s| s.session_id == session_id)
            .cloned()
        else {
            return;
        };
        let Some(rec) = candidate.reviewed_for_mut(photo_id) else {
            return;
        };
        if !rec.annotations.iter().any(|a| a.id == annotation_id) {
            return;
        }
        if !rec.resolved_annotations.remove(annotation_id) {
            rec.resolved_annotations.insert(annotation_id.to_owned());
        }
        candidate.updated_unix_secs = now_unix_secs();
        self.persist_updated_session(candidate, None);
    }

    pub(super) fn save_review_photographer_note(&mut self, photo_id: &str, note: String) {
        let Some(session_id) = self.client_review.selected_session_id.clone() else {
            return;
        };
        let Some(mut candidate) = self
            .client_review
            .sessions
            .iter()
            .find(|s| s.session_id == session_id)
            .cloned()
        else {
            return;
        };
        let Some(rec) = candidate.reviewed_for_mut(photo_id) else {
            return;
        };
        rec.photographer_note = note.trim().to_owned();
        candidate.updated_unix_secs = now_unix_secs();
        if self.persist_updated_session(candidate, Some(tr("Saved photographer note.").to_owned()))
        {
            self.client_review.draft.photographer_note_draft = note.trim().to_owned();
        }
    }

    pub(super) fn persist_updated_session(
        &mut self,
        updated: ReviewSession,
        success_status: Option<String>,
    ) -> bool {
        let dir = self.client_review_dir();
        if let Err(err) = store::save_session(&dir, &updated, &self.client_review.blocked_ids) {
            self.client_review.error = Some(err);
            return false;
        }
        if let Some(slot) = self
            .client_review
            .sessions
            .iter_mut()
            .find(|s| s.session_id == updated.session_id)
        {
            *slot = updated;
        }
        self.client_review.error = None;
        if let Some(msg) = success_status {
            self.client_review.status = Some(msg);
        }
        true
    }

    pub(super) fn open_reviewed_photo_in_develop(&mut self, path: PathBuf, ctx: &Context) {
        if !path.is_file() {
            self.client_review.error = Some(tr_format!(
                "Original photo is offline or missing: {0}",
                path.display()
            ));
            return;
        }
        let in_current =
            self.entries.iter().any(|e| e.path == path) || self.all.iter().any(|e| e.path == path);
        if in_current {
            let mut next_sel = HashSet::new();
            next_sel.insert(path.clone());
            if self.set_active_photo_with_selection(Some(path), next_sel, ctx) {
                self.set_mode(WorkspaceMode::Develop, ctx);
                self.client_review.cancel();
            }
        } else {
            self.open(path, ctx);
            if self.error.is_none() {
                self.client_review.cancel();
            }
        }
    }

    pub(super) fn open_session_gallery_in_browser(&mut self, session_id: &str) {
        let Some(session) = self
            .client_review
            .sessions
            .iter()
            .find(|s| s.session_id == session_id)
        else {
            return;
        };
        let index_path = session.gallery_dir.join("index.html");
        match fs::symlink_metadata(&index_path) {
            Ok(meta) if meta.file_type().is_file() => {
                let contained = fs::canonicalize(&session.gallery_dir)
                    .ok()
                    .zip(fs::canonicalize(&index_path).ok())
                    .is_some_and(|(dir, file)| file.starts_with(&dir));
                if !contained {
                    self.client_review.error = Some(
                        tr("Refused to open index.html outside the review gallery directory.")
                            .to_owned(),
                    );
                    return;
                }
                if let Err(err) = open_in_os_default(&index_path) {
                    self.client_review.error = Some(tr_format!(
                        "Could not open {0} in browser: {1}",
                        index_path.display(),
                        err
                    ));
                }
            }
            Ok(_) => {
                self.client_review.error = Some(
                    tr("Refused to open non-regular index.html entry (symlink or directory).")
                        .to_owned(),
                );
            }
            Err(_) => {
                self.client_review.error = Some(tr_format!(
                    "Gallery index.html not found in {0}.",
                    session.gallery_dir.display()
                ));
            }
        }
    }

    pub(super) fn prepare_next_revision_round(&mut self, session_id: &str, revisions_only: bool) {
        let Some(session) = self
            .client_review
            .sessions
            .iter()
            .find(|s| s.session_id == session_id)
            .cloned()
        else {
            return;
        };
        let next_round = session.round.saturating_add(1);
        self.client_review.draft.revision_parent_session_id = Some(session.session_id.clone());
        self.client_review.draft.revision_round = next_round;
        self.client_review.draft.gallery_options.title = session.gallery_title;
        self.client_review.draft.gallery_options.photographer = session.photographer;
        self.client_review.draft.client_name = session.client_name;
        if !session.instructions.is_empty() {
            self.client_review.draft.instructions = session.instructions;
        }
        self.client_review.draft.output_dir = session
            .gallery_dir
            .parent()
            .map(|parent| parent.join(format!("{}_round_{next_round}", session.session_id)));
        self.client_review.draft.export_source = if revisions_only {
            ExportSource::SessionRevisions
        } else {
            ExportSource::SessionAll
        };
        self.client_review.draft.tab = UiTab::Export;
        self.client_review.error = None;
        self.client_review.status = Some(tr_format!(
            "Prepared Round {0} export for \"{1}\". Choose or confirm the output folder.",
            next_round,
            self.client_review.draft.gallery_options.title
        ));
    }

    pub(super) fn delete_client_review_session(&mut self, session_id: &str) {
        let dir = self.client_review_dir();
        if let Err(err) = store::delete_session(&dir, session_id) {
            self.client_review.error = Some(err);
            return;
        }
        self.client_review
            .sessions
            .retain(|s| s.session_id != session_id);
        let next_selected = if self.client_review.selected_session_id.as_deref() == Some(session_id)
        {
            self.client_review
                .sessions
                .first()
                .map(|s| s.session_id.clone())
        } else {
            self.client_review.selected_session_id.clone()
        };
        self.client_review.select_session_internal(next_selected);
        self.client_review.draft.confirm_delete_session_id = None;
        self.client_review.error = None;
        self.client_review.status = Some(
            tr("Deleted saved review session record (originals and exported files untouched).")
                .to_owned(),
        );
    }
}

fn entry_to_export_target(entry: CatalogEntry) -> ExportTargetEntry {
    let exif_summary = build_exif_summary(&entry);
    ExportTargetEntry {
        path: entry.path,
        file_name: entry.file_name,
        title: entry.title,
        caption: entry.caption,
        exif_summary,
    }
}

fn build_exif_summary(entry: &CatalogEntry) -> Option<String> {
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

pub(super) fn default_gallery_title_for_scope(
    active_folder: Option<&Path>,
    scope_label: &str,
) -> String {
    if let Some(folder) = active_folder
        && let Some(name) = folder
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
    {
        return format!("{name} - Client Review");
    }
    let clean = scope_label.trim();
    if clean.is_empty() {
        tr("Client Review Gallery").to_owned()
    } else {
        format!("{clean} - Client Review")
    }
}
