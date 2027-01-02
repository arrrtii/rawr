//! Profile training, CRUD, and apply-with-undo orchestration for `RawrApp`.

use super::super::RawrApp;
use super::recipe_map::{ProfileControls, has_learnable_edits};
use super::store::{self, PROFILE_SCHEMA_VERSION, PersonalStyleProfile, now_unix_secs};
use super::ui::{TrainModeChoice, TrainingSource, UiTab};
use super::worker::{
    self, ActivePhotoSnapshot, TrainOutcome, TrainSpec, TrainTarget, TrainTargetSummary,
    TrainingCandidate,
};
use crate::i18n::tr;
use egui::Context;
use std::path::PathBuf;

impl RawrApp {
    pub(super) fn finish_personal_style_training(
        &mut self,
        target: TrainTargetSummary,
        outcome: TrainOutcome,
    ) {
        let dir = self.personal_style_dir();
        let now = now_unix_secs();
        let saved_profile = match target {
            TrainTargetSummary::CreateNew { name, genre } => {
                let id = store::generate_unique_id(
                    &name,
                    &self.personal_style.profiles,
                    &self.personal_style.blocked_ids,
                );
                PersonalStyleProfile {
                    schema_version: PROFILE_SCHEMA_VERSION,
                    id,
                    name: name.trim().to_owned(),
                    genre,
                    notes: String::new(),
                    updated_unix_secs: now,
                    controls: ProfileControls::default(),
                    model: outcome.model.clone(),
                }
            }
            TrainTargetSummary::UpdateExisting { profile_id }
            | TrainTargetSummary::RetrainExisting { profile_id } => {
                let Some(existing) = self
                    .personal_style
                    .profiles
                    .iter()
                    .find(|p| p.id == profile_id)
                    .cloned()
                else {
                    self.personal_style.error = Some(
                        tr("Target profile was deleted before learning finished; result discarded.")
                            .to_owned(),
                    );
                    return;
                };
                PersonalStyleProfile {
                    updated_unix_secs: now,
                    model: outcome.model.clone(),
                    ..existing
                }
            }
        };

        if let Err(err) =
            store::save_profile(&dir, &saved_profile, &self.personal_style.blocked_ids)
        {
            self.personal_style.error = Some(err);
            return;
        }

        let new_id = saved_profile.id.clone();
        let new_name = saved_profile.name.clone();
        if let Some(slot) = self
            .personal_style
            .profiles
            .iter_mut()
            .find(|p| p.id == new_id)
        {
            *slot = saved_profile;
        } else {
            self.personal_style.profiles.push(saved_profile);
        }
        self.personal_style.sort_profiles();
        self.personal_style.select_profile_internal(Some(new_id));
        self.personal_style.draft.new_name.clear();
        self.personal_style.draft.tab = UiTab::Apply;
        self.personal_style.last_train_outcome = Some(outcome.clone());
        self.personal_style.error = None;
        self.personal_style.status = Some(tr_format!(
            "Saved personal style \"{0}\" ({1} photos in model).",
            new_name,
            outcome.model.stats.sample_count
        ));
    }

    pub(super) fn apply_selected_personal_style(&mut self, ctx: &Context) {
        if let Some(reason) = self.personal_style_apply_blocked_reason() {
            self.personal_style.error = Some(reason);
            return;
        }
        let Some(profile) = self.personal_style.selected_profile().cloned() else {
            self.personal_style.error = Some(tr("Select a profile first.").to_owned());
            return;
        };
        let Some(analysis) = self.personal_style.current_analysis.as_ref().filter(|a| {
            a.photo_session_id == self.photo_session_id && a.target_path == self.selected
        }) else {
            self.personal_style.error =
                Some(tr("Current photo analysis is stale. Retrying…").to_owned());
            self.personal_style.current_analysis_key = None;
            self.ensure_personal_style_analysis(ctx);
            return;
        };

        let controls = self.personal_style.working_controls.clone();
        let prediction = profile.model.predict(&analysis.conditions, &controls);
        let (next_recipe, changed) = prediction.apply_to_recipe(&self.recipe, &controls);
        if changed == 0 || next_recipe == self.recipe {
            self.personal_style.status =
                Some(tr("Current photo already matches this profile.").to_owned());
            return;
        }

        self.recipe = next_recipe;
        self.commit_with_label(tr_format!("Personal Style: {0}", profile.name));
        self.gpu_dirty = true;
        self.personal_style.last_applied = Some((
            self.photo_session_id,
            self.selected.clone(),
            self.history.cursor(),
        ));
        let banner = tr_format!(
            "Applied personal style \"{0}\" ({1} sliders updated).",
            profile.name,
            changed
        );
        self.personal_style.error = None;
        self.personal_style.status = Some(banner.clone());
        self.status_banner = Some(banner);
        ctx.request_repaint();
    }

    pub(super) fn save_selected_personal_style(&mut self) {
        let Some(mut updated) = self.personal_style.selected_profile().cloned() else {
            return;
        };
        let trimmed = self.personal_style.draft.edit_name.trim().to_owned();
        if trimmed.is_empty() {
            self.personal_style.error = Some(tr("Profile name cannot be empty.").to_owned());
            return;
        }
        updated.name = trimmed;
        updated.genre = self.personal_style.draft.resolved_edit_genre();
        updated.notes = self.personal_style.draft.edit_notes.clone();
        updated.controls = self.personal_style.working_controls.clone();
        updated.controls.sanitize();
        updated.updated_unix_secs = now_unix_secs();

        let dir = self.personal_style_dir();
        if let Err(err) = store::save_profile(&dir, &updated, &self.personal_style.blocked_ids) {
            self.personal_style.error = Some(err);
            return;
        }

        let id = updated.id.clone();
        let name = updated.name.clone();
        if let Some(slot) = self.personal_style.profiles.iter_mut().find(|p| p.id == id) {
            *slot = updated;
        }
        self.personal_style.sort_profiles();
        self.personal_style.select_profile_internal(Some(id));
        self.personal_style.error = None;
        self.personal_style.status = Some(tr_format!("Saved profile \"{0}\".", name));
    }

    pub(super) fn duplicate_selected_personal_style(&mut self) {
        let Some(mut copy) = self.personal_style.selected_profile().cloned() else {
            return;
        };
        let base_name = self.personal_style.draft.edit_name.trim();
        let name = if base_name.is_empty() {
            format!("{} Copy", copy.name)
        } else {
            format!("{base_name} Copy")
        };
        copy.id = store::generate_unique_id(
            &name,
            &self.personal_style.profiles,
            &self.personal_style.blocked_ids,
        );
        copy.name = name.clone();
        copy.genre = self.personal_style.draft.resolved_edit_genre();
        copy.notes = self.personal_style.draft.edit_notes.clone();
        copy.controls = self.personal_style.working_controls.clone();
        copy.controls.sanitize();
        copy.updated_unix_secs = now_unix_secs();

        let dir = self.personal_style_dir();
        if let Err(err) = store::save_profile(&dir, &copy, &self.personal_style.blocked_ids) {
            self.personal_style.error = Some(err);
            return;
        }
        let id = copy.id.clone();
        self.personal_style.profiles.push(copy);
        self.personal_style.sort_profiles();
        self.personal_style.select_profile_internal(Some(id));
        self.personal_style.error = None;
        self.personal_style.status = Some(tr_format!("Duplicated profile as \"{0}\".", name));
    }

    pub(super) fn delete_personal_style_by_id(&mut self, id: &str) {
        let dir = self.personal_style_dir();
        if let Err(err) = store::delete_profile(&dir, id) {
            self.personal_style.error = Some(err);
            return;
        }
        self.personal_style.profiles.retain(|p| p.id != id);
        let next_id = self.personal_style.profiles.first().map(|p| p.id.clone());
        self.personal_style.select_profile_internal(next_id);
        self.personal_style.error = None;
        self.personal_style.status = Some(tr("Deleted personal style profile.").to_owned());
    }

    pub(super) fn start_personal_style_training(&mut self, ctx: &Context) {
        if self.personal_style.train_job.is_some() {
            return;
        }
        let target = match self.personal_style.draft.train_mode {
            TrainModeChoice::CreateNew => {
                let name = self.personal_style.draft.new_name.trim().to_owned();
                if name.is_empty() {
                    self.personal_style.error =
                        Some(tr("Enter a name for the new profile first.").to_owned());
                    return;
                }
                TrainTarget::CreateNew {
                    name,
                    genre: self.personal_style.draft.resolved_new_genre(),
                }
            }
            TrainModeChoice::UpdateSelected => {
                let Some(profile) = self.personal_style.selected_profile() else {
                    self.personal_style.error = Some(tr("Select a profile to update.").to_owned());
                    return;
                };
                TrainTarget::UpdateExisting {
                    profile_id: profile.id.clone(),
                    existing_exemplars: profile.model.exemplars.clone(),
                }
            }
            TrainModeChoice::RetrainSelected => {
                let Some(profile) = self.personal_style.selected_profile() else {
                    self.personal_style.error = Some(tr("Select a profile to retrain.").to_owned());
                    return;
                };
                TrainTarget::RetrainExisting {
                    profile_id: profile.id.clone(),
                }
            }
        };

        let candidates = match self.personal_style.draft.train_source {
            TrainingSource::Selected => self.personal_style_selected_candidates(),
            TrainingSource::EditedInScope => self.personal_style_scope_edited_candidates(),
        };
        if candidates.is_empty() {
            self.personal_style.error =
                Some(tr("No eligible photos found for learning.").to_owned());
            return;
        }

        let job_id = self.personal_style.alloc_job_id();
        let spec = TrainSpec {
            job_id,
            scope_session_id: self.scope_session_id,
            target,
            candidates,
            skip_unedited: self.personal_style.draft.skip_unedited,
        };
        match worker::spawn_train_worker(spec, &self.active_photo_workers, ctx) {
            Ok(job) => {
                self.personal_style.train_job = Some(job);
                self.personal_style.error = None;
                self.personal_style.status = None;
            }
            Err(e) => self.personal_style.error = Some(e),
        }
    }

    pub(super) fn personal_style_selected_count(&self) -> usize {
        if !self.selected_paths.is_empty() {
            self.selected_paths
                .iter()
                .filter(|p| !rawr_decode::is_video_file(p))
                .count()
        } else {
            usize::from(
                self.selected
                    .as_deref()
                    .is_some_and(|p| !rawr_decode::is_video_file(p)),
            )
        }
    }

    pub(super) fn personal_style_scope_edited_count(&self) -> usize {
        self.all
            .iter()
            .filter(|e| {
                !e.is_video
                    && (e.is_edited
                        || (self.selected.as_ref() == Some(&e.path)
                            && has_learnable_edits(&self.recipe)))
            })
            .count()
    }

    fn personal_style_selected_candidates(&self) -> Vec<TrainingCandidate> {
        let mut paths = self.ordered_selected_paths();
        if paths.is_empty()
            && let Some(sel) = &self.selected
        {
            paths.push(sel.clone());
        }
        let entries: std::collections::HashMap<_, _> = self
            .entries
            .iter()
            .chain(&self.all)
            .filter(|e| {
                self.selected_paths.contains(&e.path) || self.selected.as_ref() == Some(&e.path)
            })
            .map(|e| (e.path.as_path(), e))
            .collect();
        paths
            .into_iter()
            .filter(|p| !rawr_decode::is_video_file(p))
            .map(|p| {
                let entry = entries.get(p.as_path()).copied();
                self.build_training_candidate(p, entry)
            })
            .collect()
    }

    fn personal_style_scope_edited_candidates(&self) -> Vec<TrainingCandidate> {
        self.all
            .iter()
            .filter(|e| {
                !e.is_video
                    && (e.is_edited
                        || (self.selected.as_ref() == Some(&e.path)
                            && has_learnable_edits(&self.recipe)))
            })
            .map(|e| self.build_training_candidate(e.path.clone(), Some(e)))
            .collect()
    }

    fn build_training_candidate(
        &self,
        path: PathBuf,
        entry: Option<&rawr_catalog::CatalogEntry>,
    ) -> TrainingCandidate {
        let active_snapshot = (self.selected.as_ref() == Some(&path)).then(|| {
            let decoded = if !self.raw_original_is_proxy {
                self.raw_original_decoded
                    .clone()
                    .or_else(|| self.decoded.clone())
            } else {
                None
            };
            ActivePhotoSnapshot {
                recipe: self.recipe.clone(),
                sidecar_error: self.sidecar_load_error.clone(),
                decoded,
            }
        });
        TrainingCandidate {
            path,
            iso_hint: entry.and_then(|e| e.iso),
            camera_hint: entry.and_then(|e| e.camera_model.clone()),
            active_snapshot,
        }
    }
}
