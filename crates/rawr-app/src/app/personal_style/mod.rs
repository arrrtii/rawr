//! Personal Editing Intelligence: local, offline, condition-adaptive editing profiles.
//!
//! Learns named multi-genre profiles from selected photos' previous Develop edits using
//! a standardized Ridge + Gaussian RBF residual model, persists them safely in
//! `data_dir/personal_styles`, and applies predicted adjustments to the active photo
//! as normal editable Develop sliders with full Undo/Redo support.

mod actions;
mod features;
mod loading;
mod model;
mod recipe_map;
mod store;
#[cfg(test)]
mod tests;
mod ui;
mod ui_editors;
mod worker;

use super::RawrApp;
use crate::i18n::tr;
use egui::Context;
use rawr_platform::ai_cache::canonicalize_media_identity;
use recipe_map::ProfileControls;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use store::{CorruptProfileNotice, PersonalStyleProfile};
use ui::{TrainModeChoice, TrainingSource, UiAction, UiDraft, UiTab, UiView};
use worker::{
    AnalyzeMsg, AnalyzeSpec, AnalyzedPhoto, PendingAnalyzeJob, PendingTrainJob, TrainMsg,
    TrainOutcome,
};

const PROFILES_SUBDIR: &str = "personal_styles";

#[derive(Default)]
pub(super) struct PersonalStyle {
    open: bool,
    loaded_dir: Option<PathBuf>,
    loading: Option<loading::Load>,
    photo_counts: (usize, usize),
    profiles: Vec<PersonalStyleProfile>,
    warnings: Vec<CorruptProfileNotice>,
    blocked_ids: HashSet<String>,
    selected_id: Option<String>,
    working_controls: ProfileControls,
    dirty: bool,
    draft: UiDraft,
    next_job_id: u64,
    train_job: Option<PendingTrainJob>,
    analyze_job: Option<PendingAnalyzeJob>,
    current_analysis: Option<AnalyzedPhoto>,
    current_analysis_key: Option<(u64, Option<PathBuf>, bool)>,
    analyze_error: Option<String>,
    last_train_outcome: Option<TrainOutcome>,
    last_applied: Option<(u64, Option<PathBuf>, usize)>,
    error: Option<String>,
    status: Option<String>,
}

impl Drop for PersonalStyle {
    fn drop(&mut self) {
        self.cancel_jobs();
    }
}

impl PersonalStyle {
    pub(super) fn is_open(&self) -> bool {
        self.open
    }

    pub(super) fn cancel(&mut self) {
        self.cancel_jobs();
        self.open = false;
    }

    fn cancel_jobs(&mut self) {
        self.loading = None;
        if self.analyze_job.is_some() {
            self.current_analysis_key = None;
        }
        if let Some(job) = self.train_job.take() {
            job.cancel.store(true, Ordering::Release);
        }
        if let Some(job) = self.analyze_job.take() {
            job.cancel.store(true, Ordering::Release);
        }
    }

    fn alloc_job_id(&mut self) -> u64 {
        self.next_job_id = self.next_job_id.wrapping_add(1).max(1);
        self.next_job_id
    }

    fn install_profiles(&mut self, dir: &Path, report: store::StoreLoadReport) {
        let prev_selected = self.selected_id.clone();
        self.loaded_dir = Some(dir.to_path_buf());
        self.profiles = report.profiles;
        self.warnings = report.warnings;
        self.blocked_ids = report.blocked_ids;

        let next_id = prev_selected
            .filter(|id| self.profiles.iter().any(|p| p.id == *id))
            .or_else(|| self.profiles.first().map(|p| p.id.clone()));
        self.select_profile_internal(next_id);
        if !self.profiles.is_empty() {
            self.draft.tab = UiTab::Apply;
        }
    }

    fn select_profile_internal(&mut self, id: Option<String>) {
        self.selected_id = id;
        self.dirty = false;
        self.draft.confirm_delete_id = None;
        if let Some(profile) = self.selected_profile().cloned() {
            self.working_controls = profile.controls.clone();
            self.draft.sync_from_profile(&profile);
        } else {
            self.working_controls = ProfileControls::default();
            if self.draft.tab == UiTab::Edit {
                self.draft.tab = UiTab::Learn;
            }
        }
    }

    fn selected_profile(&self) -> Option<&PersonalStyleProfile> {
        let id = self.selected_id.as_deref()?;
        self.profiles.iter().find(|p| p.id == id)
    }

    fn recompute_dirty(&mut self) {
        let Some(saved) = self.selected_profile() else {
            self.dirty = false;
            return;
        };
        let name_diff = self.draft.edit_name.trim() != saved.name;
        let genre_diff = self.draft.resolved_edit_genre() != saved.genre;
        let notes_diff = self.draft.edit_notes != saved.notes;
        let controls_diff = self.working_controls != saved.controls;
        self.dirty = name_diff || genre_diff || notes_diff || controls_diff;
    }

    fn sort_profiles(&mut self) {
        self.profiles.sort_by(|a, b| {
            a.genre
                .sort_key()
                .cmp(&b.genre.sort_key())
                .then_with(|| {
                    a.name
                        .to_ascii_lowercase()
                        .cmp(&b.name.to_ascii_lowercase())
                })
                .then_with(|| a.id.cmp(&b.id))
        });
    }
}

impl RawrApp {
    pub(super) fn personal_style_dir(&self) -> PathBuf {
        self.data_dir.join(PROFILES_SUBDIR)
    }

    pub(super) fn open_personal_style(&mut self, ctx: &Context) {
        if self.personal_style.open || self.any_modal_open() {
            return;
        }
        let dir = self.personal_style_dir();
        if self.personal_style.loaded_dir.as_deref() != Some(&dir) {
            self.personal_style
                .refresh_profiles(&dir, ctx, &self.active_photo_workers);
        }
        self.personal_style.open = true;
        if self.personal_style.loaded_dir.is_some() {
            self.personal_style.error = None;
        }
        self.personal_style.status = None;

        let selected_count = self.personal_style_selected_count();
        let scope_edited_count = self.personal_style_scope_edited_count();
        self.personal_style.photo_counts = (selected_count, scope_edited_count);
        self.personal_style.draft.train_source = if selected_count >= 2 || scope_edited_count < 2 {
            TrainingSource::Selected
        } else {
            TrainingSource::EditedInScope
        };

        if self.personal_style.profiles.is_empty() {
            self.personal_style.draft.tab = UiTab::Learn;
            self.personal_style.draft.train_mode = TrainModeChoice::CreateNew;
        } else {
            self.personal_style.draft.tab = UiTab::Apply;
            if self.personal_style.selected_id.is_none() {
                let first = self.personal_style.profiles.first().map(|p| p.id.clone());
                self.personal_style.select_profile_internal(first);
            }
        }

        self.ensure_personal_style_analysis(ctx);
        ctx.request_repaint();
    }

    pub(super) fn show_personal_style(&mut self, ctx: &Context) {
        if !self.personal_style.open {
            if self.personal_style.train_job.is_some() || self.personal_style.analyze_job.is_some()
            {
                self.personal_style.cancel_jobs();
            }
            return;
        }

        let dir = self.personal_style_dir();
        if !self
            .personal_style
            .profiles_ready(&dir, ctx, &self.active_photo_workers)
        {
            return;
        }
        self.poll_personal_style_jobs(ctx);
        self.ensure_personal_style_analysis(ctx);

        let current_photo_label = self
            .personal_style
            .current_analysis
            .as_ref()
            .filter(|a| {
                a.photo_session_id == self.photo_session_id && a.target_path == self.selected
            })
            .map(|a| a.display_name.clone())
            .or_else(|| self.current_photo_display_name());
        let apply_blocked_reason = self.personal_style_apply_blocked_reason();
        let (selected_candidate_count, scope_edited_count) = self.personal_style.photo_counts;
        let can_undo_last_apply = self.can_undo_last_personal_style_apply();

        let ps = &mut self.personal_style;
        let active_profile = ps
            .profiles
            .iter()
            .find(|p| Some(&p.id) == ps.selected_id.as_ref());
        let valid_analysis = ps.current_analysis.as_ref().filter(|a| {
            a.photo_session_id == self.photo_session_id && a.target_path == self.selected
        });
        let prediction = active_profile.and_then(|p| {
            let analysis = valid_analysis?;
            Some(p.model.predict(&analysis.conditions, &ps.working_controls))
        });
        let proposed = prediction
            .as_ref()
            .map(|pred| pred.slider_preview(&self.recipe, &ps.working_controls));
        let current_conditions = ps
            .current_analysis
            .as_ref()
            .filter(|a| {
                a.photo_session_id == self.photo_session_id && a.target_path == self.selected
            })
            .map(|a| &a.conditions);
        let analyzing_current = ps.analyze_job.is_some();
        let training_progress = ps.train_job.as_ref().map(|j| &j.progress);

        let mut view = UiView {
            profiles: &ps.profiles,
            selected_id: ps.selected_id.as_deref(),
            active_profile,
            active_controls: &mut ps.working_controls,
            dirty: ps.dirty,
            current_photo_label: current_photo_label.as_deref(),
            current_conditions,
            analyzing_current,
            analyze_error: ps.analyze_error.as_deref(),
            prediction: prediction.as_ref(),
            current_recipe: &self.recipe,
            proposed_recipe: proposed.as_ref().map(|(r, n)| (r, *n)),
            apply_blocked_reason: apply_blocked_reason.as_deref(),
            can_undo_last_apply,
            training_progress,
            last_train_outcome: ps.last_train_outcome.as_ref(),
            selected_candidate_count,
            scope_edited_count,
            warnings: &ps.warnings,
            error: ps.error.as_deref(),
            status: ps.status.as_deref(),
        };

        let action = ui::show_modal(ctx, &mut ps.draft, &mut view);
        self.handle_personal_style_action(action, ctx);
    }

    fn handle_personal_style_action(&mut self, action: UiAction, ctx: &Context) {
        match action {
            UiAction::None => {}
            UiAction::Close => self.personal_style.cancel(),
            UiAction::SelectProfile(id) => {
                self.personal_style.select_profile_internal(Some(id));
                self.personal_style.error = None;
            }
            UiAction::ControlsEdited | UiAction::EditMetadataChanged => {
                self.personal_style.working_controls.sanitize();
                self.personal_style.recompute_dirty();
            }
            UiAction::ApplyToCurrentPhoto => self.apply_selected_personal_style(ctx),
            UiAction::UndoLastApply => {
                if self.can_undo_last_personal_style_apply() {
                    self.undo_redo(false);
                    self.personal_style.last_applied = None;
                    self.personal_style.status =
                        Some(tr("Reverted personal style edit.").to_owned());
                    ctx.request_repaint();
                }
            }
            UiAction::SaveProfile => self.save_selected_personal_style(),
            UiAction::RevertProfile => {
                let id = self.personal_style.selected_id.clone();
                self.personal_style.select_profile_internal(id);
                self.personal_style.status =
                    Some(tr("Reverted unsaved profile changes.").to_owned());
            }
            UiAction::DuplicateProfile => self.duplicate_selected_personal_style(),
            UiAction::DeleteProfile(id) => self.delete_personal_style_by_id(&id),
            UiAction::StartTraining => self.start_personal_style_training(ctx),
            UiAction::CancelTraining => {
                if let Some(job) = self.personal_style.train_job.take() {
                    job.cancel.store(true, Ordering::Release);
                    self.personal_style.status = Some(tr("Profile learning cancelled.").to_owned());
                }
            }
            UiAction::RetryAnalyzeCurrent => {
                self.personal_style.current_analysis = None;
                self.personal_style.current_analysis_key = None;
                self.personal_style.analyze_error = None;
                self.ensure_personal_style_analysis(ctx);
            }
            UiAction::QuarantineCorrupt(path) => {
                let dir = self.personal_style_dir();
                match store::quarantine_corrupt_file(&dir, &path) {
                    Ok(Some(backup)) => {
                        self.personal_style
                            .refresh_profiles(&dir, ctx, &self.active_photo_workers);
                        self.personal_style.error = None;
                        self.personal_style.status = Some(tr_format!(
                            "Backed up damaged profile to {0}.",
                            backup.file_name().unwrap_or_default().to_string_lossy()
                        ));
                    }
                    Ok(None) => {
                        self.personal_style
                            .refresh_profiles(&dir, ctx, &self.active_photo_workers)
                    }
                    Err(e) => self.personal_style.error = Some(e),
                }
            }
            UiAction::DismissError => self.personal_style.error = None,
            UiAction::DismissStatus => self.personal_style.status = None,
        }
    }

    fn current_photo_key(&self) -> (u64, Option<PathBuf>, bool) {
        let has_decoded = self.raw_original_decoded.is_some() || self.decoded.is_some();
        (self.photo_session_id, self.selected.clone(), has_decoded)
    }

    fn current_photo_display_name(&self) -> Option<String> {
        if let Some(path) = &self.selected {
            return Some(
                path.file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
            );
        }
        self.decoded
            .as_ref()
            .map(|_| tr("In-memory photo").to_owned())
    }

    pub(super) fn personal_style_apply_blocked_reason(&self) -> Option<String> {
        if self.selected.is_none() && self.decoded.is_none() {
            return Some(tr("Open a photo to apply a personal style.").to_owned());
        }
        if self
            .selected
            .as_deref()
            .is_some_and(rawr_decode::is_video_file)
        {
            return Some(tr("Personal styles apply to photos, not videos.").to_owned());
        }
        if self.sidecar_load_error.is_some() {
            return Some(
                tr("Cannot apply while the active photo has a sidecar load error.").to_owned(),
            );
        }
        if self.relocation_busy() {
            return Some(tr("Wait for file move or rename to finish before applying.").to_owned());
        }
        if let (Some(bulk), Some(sel)) = (&self.pending_bulk_edit, &self.selected) {
            let canon = canonicalize_media_identity(sel);
            if bulk.targets.contains(&canon) {
                return Some(
                    tr("Wait for the active batch edit on this photo to finish.").to_owned(),
                );
            }
        }
        if self.personal_style.analyze_job.is_some() {
            return Some(tr("Analyzing current photo…").to_owned());
        }
        if self
            .personal_style
            .current_analysis
            .as_ref()
            .is_none_or(|a| {
                a.photo_session_id != self.photo_session_id || a.target_path != self.selected
            })
        {
            return Some(tr("Current photo analysis is not ready.").to_owned());
        }
        None
    }

    pub(super) fn can_undo_last_personal_style_apply(&self) -> bool {
        let Some((sid, path, cursor)) = &self.personal_style.last_applied else {
            return false;
        };
        *sid == self.photo_session_id
            && *path == self.selected
            && *cursor == self.history.cursor()
            && self.history.can_undo()
    }

    pub(super) fn ensure_personal_style_analysis(&mut self, ctx: &Context) {
        let key = self.current_photo_key();
        if self.personal_style.current_analysis_key.as_ref() == Some(&key) {
            return;
        }
        self.personal_style.current_analysis_key = Some(key);
        self.personal_style.current_analysis = None;
        self.personal_style.analyze_error = None;
        if let Some(old) = self.personal_style.analyze_job.take() {
            old.cancel.store(true, Ordering::Release);
        }
        if (self.selected.is_none() && self.decoded.is_none())
            || self
                .selected
                .as_deref()
                .is_some_and(rawr_decode::is_video_file)
        {
            return;
        }

        let in_memory = self
            .raw_original_decoded
            .clone()
            .or_else(|| self.decoded.clone());
        let decode_path = if in_memory.is_some() {
            None
        } else {
            self.selected.as_ref().map(|p| {
                self.catalog
                    .resolve_editable_path(p)
                    .map(|(resolved, _)| resolved)
                    .unwrap_or_else(|| p.clone())
            })
        };
        let iso_hint = self.selected.as_deref().and_then(|p| {
            self.all
                .iter()
                .find(|e| e.path == p)
                .or_else(|| self.entries.iter().find(|e| e.path == p))
                .and_then(|e| e.iso)
        });
        let display_name = self
            .current_photo_display_name()
            .unwrap_or_else(|| tr("Current photo").to_owned());
        let job_id = self.personal_style.alloc_job_id();
        let spec = AnalyzeSpec {
            job_id,
            photo_session_id: self.photo_session_id,
            target_path: self.selected.clone(),
            decode_path,
            in_memory,
            iso_hint,
            display_name,
        };
        match worker::spawn_analyze_worker(spec, &self.active_photo_workers, ctx) {
            Ok(job) => self.personal_style.analyze_job = Some(job),
            Err(e) => self.personal_style.analyze_error = Some(e),
        }
    }

    pub(super) fn poll_personal_style_jobs(&mut self, ctx: &Context) {
        self.poll_train_job(ctx);
        self.poll_analyze_job(ctx);
    }

    pub(super) fn poll_train_job(&mut self, ctx: &Context) {
        let Some(mut job) = self.personal_style.train_job.take() else {
            return;
        };
        if job.scope_session_id != self.scope_session_id {
            job.cancel.store(true, Ordering::Release);
            self.personal_style.status =
                Some(tr("Catalog scope changed. Profile learning cancelled.").to_owned());
            return;
        }
        loop {
            match job.rx.try_recv() {
                Ok(TrainMsg::Progress { job_id, progress }) => {
                    if job_id == job.job_id {
                        job.progress = progress;
                    }
                }
                Ok(TrainMsg::Cancelled { job_id }) => {
                    if job_id == job.job_id {
                        self.personal_style.status =
                            Some(tr("Profile learning cancelled.").to_owned());
                        return;
                    }
                }
                Ok(TrainMsg::Done {
                    job_id,
                    result: Ok(outcome),
                }) => {
                    if job_id == job.job_id {
                        self.finish_personal_style_training(job.target_summary.clone(), *outcome);
                        return;
                    }
                }
                Ok(TrainMsg::Done {
                    job_id,
                    result: Err(err),
                }) => {
                    if job_id == job.job_id {
                        self.personal_style.error = Some(err);
                        return;
                    }
                }
                Err(mpsc::TryRecvError::Empty) => {
                    ctx.request_repaint_after(std::time::Duration::from_millis(80));
                    self.personal_style.train_job = Some(job);
                    return;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.personal_style.error =
                        Some(tr("Profile learning stopped unexpectedly.").to_owned());
                    return;
                }
            }
        }
    }

    pub(super) fn poll_analyze_job(&mut self, ctx: &Context) {
        let Some(job) = self.personal_style.analyze_job.take() else {
            return;
        };
        if job.photo_session_id != self.photo_session_id || job.target_path != self.selected {
            job.cancel.store(true, Ordering::Release);
            return;
        }
        match job.rx.try_recv() {
            Ok(AnalyzeMsg::Cancelled { job_id }) => {
                if job_id == job.job_id {
                    self.personal_style.current_analysis_key = None;
                }
            }
            Ok(AnalyzeMsg::Done { job_id, result }) => {
                if job_id != job.job_id {
                    return;
                }
                match result {
                    Ok(analyzed) => {
                        if analyzed.photo_session_id == self.photo_session_id
                            && analyzed.target_path == self.selected
                        {
                            self.personal_style.current_analysis = Some(analyzed);
                            self.personal_style.analyze_error = None;
                        }
                    }
                    Err(err) => self.personal_style.analyze_error = Some(err),
                }
            }
            Err(mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(std::time::Duration::from_millis(60));
                self.personal_style.analyze_job = Some(job);
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                self.personal_style.analyze_error =
                    Some(tr("Photo analysis stopped unexpectedly.").to_owned());
            }
        }
    }
}
