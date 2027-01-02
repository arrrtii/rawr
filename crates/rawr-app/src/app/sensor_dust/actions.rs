//! User action dispatch, selection gathering, map CRUD, and guarded scan/check/apply
//! launch helpers for Intelligent Sensor Dust Removal.

use super::super::RawrApp;
use super::super::batch_denoise::paths_match_identity;
use super::ApplyingState;
use super::apply::{ApplyTarget, ApplyTask, display_name};
use super::model::{DEFECT_MAP_SCHEMA_VERSION, SensorDefectMap, normalize_camera_key};
use super::store;
use super::ui::{UiAction, UiTab};
use super::worker::{self, CheckSpec, PhotoCandidate, ScanSpec};
use crate::i18n::tr;
use egui::Context;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

impl RawrApp {
    pub(super) fn handle_sensor_dust_action(&mut self, action: UiAction, ctx: &Context) {
        match action {
            UiAction::None => {}
            UiAction::Close => self.sensor_dust.cancel(),
            UiAction::SelectMap(id) => self.sensor_dust.select_saved_map(&id),
            UiAction::NewScanTab => {
                self.refresh_sensor_dust_selection_summary();
                self.sensor_dust.draft.tab = UiTab::Scan;
            }
            UiAction::StartScan => self.start_sensor_dust_scan(ctx),
            UiAction::CancelScan => {
                if let Some(job) = self.sensor_dust.scan_job.take() {
                    job.cancel.store(true, Ordering::Release);
                }
                self.sensor_dust.status = Some(tr("Cancelling sensor dust scan…").to_owned());
            }
            UiAction::CheckSelection => self.start_sensor_dust_check(ctx),
            UiAction::CancelCheck => {
                if let Some(job) = self.sensor_dust.check_job.take() {
                    job.cancel.store(true, Ordering::Release);
                }
                self.sensor_dust.status = Some(tr("Cancelling compatibility check…").to_owned());
            }
            UiAction::SelectDefect(idx) => {
                if idx < self.sensor_dust.working_defects.len() {
                    self.sensor_dust.draft.selected_defect_idx = Some(idx);
                    self.sensor_dust.preview_textures.invalidate_crops();
                }
            }
            UiAction::DefectsModified => {
                self.sensor_dust.recompute_dirty();
                self.sensor_dust.preview_textures.invalidate_crops();
                self.sensor_dust.rebuild_review_rows();
            }
            UiAction::PreviewModeChanged => {
                self.sensor_dust.preview_textures.invalidate_crops();
            }
            UiAction::MapMetadataChanged => {
                self.sensor_dust.recompute_dirty();
            }
            UiAction::SaveMap => self.save_sensor_dust_map(),
            UiAction::RevertMap => {
                if let Some(id) = self.sensor_dust.selected_map_id.clone() {
                    self.sensor_dust.select_saved_map(&id);
                    self.sensor_dust.status = Some(tr("Reverted unsaved map changes.").to_owned());
                }
            }
            UiAction::DeleteMap(id) => self.delete_sensor_dust_map(&id),
            UiAction::SwitchToApply => {
                self.refresh_sensor_dust_selection_summary();
                self.sensor_dust.draft.tab = UiTab::Apply;
            }
            UiAction::TogglePhotoRow(idx, checked) => {
                if let Some(photo) = self.sensor_dust.prepared_photos.get_mut(idx) {
                    photo.selected = checked;
                }
                if let Some(row) = self.sensor_dust.review_rows.get_mut(idx) {
                    row.selected = checked;
                }
            }
            UiAction::SelectAllPhotos(select_all) => {
                for (photo, row) in self
                    .sensor_dust
                    .prepared_photos
                    .iter_mut()
                    .zip(self.sensor_dust.review_rows.iter_mut())
                {
                    let val = select_all && row.can_apply();
                    photo.selected = val;
                    row.selected = val;
                }
            }
            UiAction::ApplyOptionsChanged => {
                self.sensor_dust.rebuild_review_rows();
            }
            UiAction::ApplyToSelection => self.apply_sensor_dust_to_selection(ctx),
            UiAction::CancelApply => {
                if let Some(applying) = &mut self.sensor_dust.applying {
                    applying.cancel.store(true, Ordering::Release);
                    applying.stopping = true;
                }
            }
            UiAction::UndoBatchApply => {
                if self.batch_history.available() {
                    self.undo_batch();
                    self.sensor_dust.prepared_photos.clear();
                    self.sensor_dust.review_rows.clear();
                    self.sensor_dust.status =
                        Some(tr("Undoing last sensor dust batch apply…").to_owned());
                }
            }
            UiAction::QuarantineCorrupt(path) => {
                let dir = self.sensor_dust_dir();
                match store::quarantine_corrupt_file(&dir, &path) {
                    Ok(backup) => {
                        let note = backup
                            .map(|b| {
                                tr_format!("Backed up and quarantined to {0}.", display_name(&b))
                            })
                            .unwrap_or_else(|| tr("Quarantined damaged map file.").to_owned());
                        self.sensor_dust.status = Some(note);
                        self.sensor_dust
                            .refresh_maps(&dir, ctx, &self.active_photo_workers);
                    }
                    Err(err) => self.sensor_dust.error = Some(err),
                }
            }
            UiAction::DismissError => self.sensor_dust.error = None,
            UiAction::DismissStatus => self.sensor_dust.status = None,
        }
    }

    pub(super) fn refresh_sensor_dust_selection_summary(&mut self) {
        let paths = self.sensor_dust_selection_paths();
        let mut cams = Vec::new();
        for p in &paths {
            if let Some(hint) = self.camera_hint_for_path(p) {
                let key = normalize_camera_key(&hint);
                if !key.is_empty() && !cams.contains(&key) {
                    cams.push(key);
                }
            }
        }
        self.sensor_dust.selection_count = paths.len();
        self.sensor_dust.selection_cameras = cams;
    }

    fn sensor_dust_selection_paths(&self) -> Vec<PathBuf> {
        let mut paths = self.ordered_selected_paths();
        if paths.is_empty()
            && let Some(sel) = &self.selected
        {
            paths.push(sel.clone());
        }
        paths.retain(|p| !self.is_sensor_dust_video(p));
        paths
    }

    fn is_sensor_dust_video(&self, path: &Path) -> bool {
        self.entries
            .iter()
            .chain(self.all.iter())
            .find(|e| e.path == path)
            .is_some_and(|e| e.is_video)
    }

    fn camera_hint_for_path(&self, path: &Path) -> Option<String> {
        self.entries
            .iter()
            .chain(self.all.iter())
            .find(|e| e.path == path)
            .and_then(|e| e.camera_model.clone())
    }

    fn build_sensor_dust_candidates(&self, paths: Vec<PathBuf>) -> Vec<PhotoCandidate> {
        paths
            .into_iter()
            .map(|path| {
                let is_active = self
                    .selected
                    .as_deref()
                    .is_some_and(|sel| paths_match_identity(sel, &path));
                let in_memory = if is_active && !self.raw_original_is_proxy {
                    self.raw_original_decoded.clone()
                } else {
                    None
                };
                let camera_hint = self.camera_hint_for_path(&path);
                PhotoCandidate {
                    path,
                    camera_hint,
                    is_active,
                    in_memory,
                }
            })
            .collect()
    }

    fn flush_active_if_in_paths(&mut self, paths: &[PathBuf]) -> bool {
        let includes_active = self
            .selected
            .as_deref()
            .is_some_and(|sel| paths.iter().any(|p| paths_match_identity(sel, p)));
        if includes_active && !self.flush_active_photo_edits_before_transition() {
            self.sensor_dust.error =
                Some(self.error.clone().unwrap_or_else(|| {
                    tr("Save current photo edits before continuing.").to_owned()
                }));
            return false;
        }
        true
    }

    fn start_sensor_dust_scan(&mut self, ctx: &Context) {
        self.refresh_sensor_dust_selection_summary();
        let paths = self.sensor_dust_selection_paths();
        if paths.len() < 2 {
            self.sensor_dust.error = Some(
                tr("Select at least 2 diverse photos from the same camera to scan for sensor dust.")
                    .to_owned(),
            );
            return;
        }
        if !self.flush_active_if_in_paths(&paths) {
            return;
        }
        self.sensor_dust.error = None;
        self.sensor_dust.status = None;
        if let Some(job) = self.sensor_dust.scan_job.take() {
            job.cancel.store(true, Ordering::Release);
        }
        if let Some(job) = self.sensor_dust.check_job.take() {
            job.cancel.store(true, Ordering::Release);
        }

        let job_id = self.sensor_dust.alloc_job_id();
        let spec = ScanSpec {
            job_id,
            scope_session_id: self.scope_session_id,
            candidates: self.build_sensor_dust_candidates(paths),
            options: self.sensor_dust.draft.scan_options,
            lens_db: Arc::clone(&self.lens_db),
        };
        match worker::spawn_scan_worker(spec, &self.active_photo_workers, ctx) {
            Ok(job) => self.sensor_dust.scan_job = Some(job),
            Err(err) => self.sensor_dust.error = Some(err),
        }
        ctx.request_repaint();
    }

    fn start_sensor_dust_check(&mut self, ctx: &Context) {
        let Some(expected_sensor) = self.sensor_dust.working_sensor.clone() else {
            return;
        };
        self.refresh_sensor_dust_selection_summary();
        let paths = self.sensor_dust_selection_paths();
        if paths.is_empty() {
            self.sensor_dust.error =
                Some(tr("Select one or more photos in Library to check compatibility.").to_owned());
            return;
        }
        if !self.flush_active_if_in_paths(&paths) {
            return;
        }
        self.sensor_dust.error = None;
        self.sensor_dust.status = None;
        if let Some(job) = self.sensor_dust.check_job.take() {
            job.cancel.store(true, Ordering::Release);
        }

        let job_id = self.sensor_dust.alloc_job_id();
        let spec = CheckSpec {
            job_id,
            scope_session_id: self.scope_session_id,
            map_id: self.sensor_dust.active_map_tag().to_owned(),
            expected_sensor,
            candidates: self.build_sensor_dust_candidates(paths),
            lens_db: Arc::clone(&self.lens_db),
        };
        match worker::spawn_check_worker(spec, &self.active_photo_workers, ctx) {
            Ok(job) => self.sensor_dust.check_job = Some(job),
            Err(err) => self.sensor_dust.error = Some(err),
        }
        ctx.request_repaint();
    }

    fn save_sensor_dust_map(&mut self) {
        let Some(sensor) = self.sensor_dust.working_sensor.clone() else {
            return;
        };
        let name = self.sensor_dust.draft.map_name.trim().to_owned();
        if name.is_empty() {
            self.sensor_dust.error = Some(tr("Enter a name for the camera defect map.").to_owned());
            return;
        }

        let now = store::now_unix_secs();
        let (id, created_unix_secs, source_photo_count, distinct_scene_count) =
            if let Some(existing) = self.sensor_dust.selected_map() {
                (
                    existing.id.clone(),
                    if existing.created_unix_secs > 0 {
                        existing.created_unix_secs
                    } else {
                        now
                    },
                    if self.sensor_dust.working_source_photos > 0 {
                        self.sensor_dust.working_source_photos
                    } else {
                        existing.source_photo_count
                    },
                    if self.sensor_dust.working_distinct_scenes > 0 {
                        self.sensor_dust.working_distinct_scenes
                    } else {
                        existing.distinct_scene_count
                    },
                )
            } else {
                (
                    store::generate_unique_id(
                        &name,
                        &self.sensor_dust.maps,
                        &self.sensor_dust.blocked_ids,
                    ),
                    now,
                    self.sensor_dust.working_source_photos,
                    self.sensor_dust.working_distinct_scenes,
                )
            };

        let mut map = SensorDefectMap {
            schema_version: DEFECT_MAP_SCHEMA_VERSION,
            id: id.clone(),
            name,
            sensor,
            notes: self.sensor_dust.draft.map_notes.clone(),
            created_unix_secs,
            updated_unix_secs: now,
            source_photo_count,
            distinct_scene_count,
            defects: self.sensor_dust.working_defects.clone(),
        };
        map.sanitize();

        let dir = self.sensor_dust_dir();
        match store::save_map(&dir, &map, &self.sensor_dust.blocked_ids) {
            Ok(_) => {
                if let Some(slot) = self.sensor_dust.maps.iter_mut().find(|m| m.id == map.id) {
                    *slot = map.clone();
                } else {
                    self.sensor_dust.maps.push(map.clone());
                }
                store::sort_maps(&mut self.sensor_dust.maps);
                self.sensor_dust.selected_map_id = Some(id);
                self.sensor_dust.dirty = false;
                self.sensor_dust.error = None;
                self.sensor_dust.rebuild_review_rows();
                self.sensor_dust.status =
                    Some(tr_format!("Saved camera defect map \"{0}\".", map.name));
            }
            Err(err) => self.sensor_dust.error = Some(err),
        }
    }

    fn delete_sensor_dust_map(&mut self, id: &str) {
        let dir = self.sensor_dust_dir();
        match store::delete_map(&dir, id) {
            Ok(_) => {
                self.sensor_dust.maps.retain(|m| m.id != id);
                self.sensor_dust.draft.confirm_delete_id = None;
                if self.sensor_dust.selected_map_id.as_deref() == Some(id) {
                    if let Some(next_id) = self.sensor_dust.maps.first().map(|m| m.id.clone()) {
                        self.sensor_dust.select_saved_map(&next_id);
                    } else {
                        self.sensor_dust.selected_map_id = None;
                        self.sensor_dust.working_sensor = None;
                        self.sensor_dust.working_defects.clear();
                        self.sensor_dust.prepared_photos.clear();
                        self.sensor_dust.review_rows.clear();
                        self.sensor_dust.preview_image = None;
                        self.sensor_dust.preview_textures.clear();
                        self.sensor_dust.dirty = false;
                        self.sensor_dust.draft.tab = UiTab::Scan;
                    }
                }
                self.sensor_dust.error = None;
                self.sensor_dust.status = Some(tr("Deleted camera defect map.").to_owned());
            }
            Err(err) => self.sensor_dust.error = Some(err),
        }
    }

    fn apply_sensor_dust_to_selection(&mut self, ctx: &Context) {
        if self.sensor_dust.applying.is_some() {
            return;
        }
        let mut targets = Vec::new();
        let mut identities = HashSet::new();
        let mut target_paths = Vec::new();

        for (photo, row) in self
            .sensor_dust
            .prepared_photos
            .iter()
            .zip(self.sensor_dust.review_rows.iter())
        {
            if !(row.selected && row.can_apply()) {
                continue;
            }
            let (Some(sensor), Some(snapshot)) = (photo.sensor.clone(), photo.snapshot.clone())
            else {
                continue;
            };
            identities.insert(snapshot.identity.clone());
            target_paths.push(photo.path.clone());
            targets.push(ApplyTarget {
                path: photo.path.clone(),
                display_name: photo.display_name.clone(),
                sensor,
                snapshot,
                optics: photo.optics.clone(),
            });
        }

        if targets.is_empty() {
            self.sensor_dust.error = Some(
                tr("No checked compatible photos have heal spot changes to apply.").to_owned(),
            );
            return;
        }
        if !self.can_start_bulk_edit() {
            self.sensor_dust.error = self
                .error
                .clone()
                .or_else(|| self.status_banner.clone())
                .or_else(|| Some(tr("Wait for the current operation to finish first.").to_owned()));
            return;
        }
        if !self.flush_active_if_in_paths(&target_paths) {
            return;
        }

        let includes_active = self
            .selected
            .as_deref()
            .is_some_and(|sel| target_paths.iter().any(|p| paths_match_identity(sel, p)));
        if includes_active
            && (self.sidecar_dirty
                || self.sidecar_load_error.is_some()
                || self.sidecar.active_recipe() != &self.recipe)
        {
            self.sensor_dust.error =
                Some(tr("Current photo has unsaved edits that could not be flushed.").to_owned());
            return;
        }

        let total = targets.len();
        let cancel = Arc::new(AtomicBool::new(false));
        let progress = Arc::new(AtomicUsize::new(0));
        let task = ApplyTask {
            map_id: self.sensor_dust.active_map_tag().to_owned(),
            defects: self.sensor_dust.working_defects.clone(),
            options: self.sensor_dust.draft.apply_options,
            preview: self.sensor_dust.preview_image.clone(),
            cancel: Arc::clone(&cancel),
            progress: Arc::clone(&progress),
        };
        let undo_tx = self.batch_history.start();
        self.sensor_dust.error = None;
        self.sensor_dust.status = None;
        self.sensor_dust.applying = Some(ApplyingState {
            cancel,
            progress,
            total,
            stopping: false,
        });

        self.spawn_prepared_bulk_edit(identities, total, move |svc| {
            task.run(svc, targets, undo_tx)
        });
        if self.pending_bulk_edit.is_none() {
            self.sensor_dust.applying = None;
            self.sensor_dust.error = self
                .error
                .clone()
                .or_else(|| Some(tr("Could not start bulk sensor dust apply.").to_owned()));
        }
        ctx.request_repaint();
    }
}
