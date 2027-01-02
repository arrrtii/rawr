//! Intelligent Sensor Dust Removal for RAWr.
//!
//! Scans a Library selection for recurring sensor dust specks and hot/dead pixels at
//! stable physical sensor coordinates across diverse scenes (rejecting stars, moving
//! subjects, and static tripod scene details), persists reusable camera-specific defect
//! maps in `data_dir/sensor_dust`, provides interactive Before/After review & exclusion,
//! and applies editable non-destructive `SpotPatch` heal spots while protecting user
//! spots, handling geometry/optics transforms safely, and integrating with `BatchHistory`.

mod actions;
mod apply;
mod consensus;
mod detect;
mod detect_impulses;
mod model;
mod store;
mod transforms;
mod ui;
mod ui_preview;
mod worker;

#[cfg(test)]
mod tests;

use super::RawrApp;
use crate::i18n::tr;
use apply::PreparedPhoto;
use consensus::ScanDiagnosis;
use egui::{Context, TextureOptions};
use model::{PhotoReviewRow, SensorDefect, SensorDefectMap, SensorFingerprint, SensorPreviewImage};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use store::{CorruptMapNotice, MapLoad, StoreLoadReport};
use ui::{UiDraft, UiTab, UiView};
use ui_preview::PreviewTextures;
use worker::{CheckMsg, PendingCheckJob, PendingScanJob, ScanMsg, ScanOutcome};

const MAPS_SUBDIR: &str = "sensor_dust";

struct ApplyingState {
    cancel: Arc<AtomicBool>,
    progress: Arc<AtomicUsize>,
    total: usize,
    stopping: bool,
}

#[derive(Default)]
pub(super) struct SensorDust {
    open: bool,
    loaded_dir: Option<PathBuf>,
    loading: Option<MapLoad>,
    maps: Vec<SensorDefectMap>,
    warnings: Vec<CorruptMapNotice>,
    blocked_ids: HashSet<String>,
    selected_map_id: Option<String>,
    working_sensor: Option<SensorFingerprint>,
    working_defects: Vec<SensorDefect>,
    working_source_photos: usize,
    working_distinct_scenes: usize,
    dirty: bool,
    draft: UiDraft,
    next_job_id: u64,
    scan_job: Option<PendingScanJob>,
    check_job: Option<PendingCheckJob>,
    applying: Option<ApplyingState>,
    last_scan: Option<ScanOutcome>,
    preview_image: Option<SensorPreviewImage>,
    preview_textures: PreviewTextures,
    prepared_photos: Vec<PreparedPhoto>,
    review_rows: Vec<PhotoReviewRow>,
    selection_count: usize,
    selection_cameras: Vec<String>,
    error: Option<String>,
    status: Option<String>,
}

impl Drop for SensorDust {
    fn drop(&mut self) {
        self.cancel_jobs();
    }
}

impl SensorDust {
    pub(super) fn is_open(&self) -> bool {
        self.open
    }

    pub(super) fn cancel(&mut self) {
        self.cancel_jobs();
        self.open = false;
    }

    fn cancel_jobs(&mut self) {
        self.loading = None;
        if let Some(job) = self.scan_job.take() {
            job.cancel.store(true, Ordering::Release);
        }
        if let Some(job) = self.check_job.take() {
            job.cancel.store(true, Ordering::Release);
        }
        if let Some(applying) = &mut self.applying {
            applying.cancel.store(true, Ordering::Release);
            applying.stopping = true;
        }
    }

    fn alloc_job_id(&mut self) -> u64 {
        self.next_job_id = self.next_job_id.wrapping_add(1).max(1);
        self.next_job_id
    }

    fn active_map_tag(&self) -> &str {
        self.selected_map_id.as_deref().unwrap_or("scan")
    }

    fn selected_map(&self) -> Option<&SensorDefectMap> {
        let id = self.selected_map_id.as_deref()?;
        self.maps.iter().find(|m| m.id == id)
    }

    fn refresh_maps(&mut self, dir: &Path, ctx: &Context, workers: &Arc<AtomicUsize>) {
        self.loading = None;
        self.loaded_dir = None;
        self.error = None;
        if matches!(dir.try_exists(), Ok(false)) {
            self.install_maps(dir, StoreLoadReport::default());
            return;
        }
        match store::spawn_map_load(dir, ctx, workers) {
            Ok(load) => self.loading = Some(load),
            Err(err) => self.error = Some(err),
        }
    }

    fn maps_ready(&mut self, dir: &Path, ctx: &Context, workers: &Arc<AtomicUsize>) -> bool {
        if self.loaded_dir.as_deref() == Some(dir) {
            return true;
        }
        if let Some(load) = self.loading.take()
            && load.dir == dir
        {
            match load.rx.try_recv() {
                Ok(report) => {
                    self.install_maps(dir, report);
                    return true;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.error = Some(tr("Sensor map loading stopped unexpectedly.").to_owned());
                }
                Err(mpsc::TryRecvError::Empty) => self.loading = Some(load),
            }
        }
        let modal = egui::Modal::new(egui::Id::unique("sensor-dust-loading")).show(ctx, |ui| {
            if let Some(err) = &self.error {
                ui.colored_label(ui.visuals().error_fg_color, err);
                if ui.button(tr("Retry")).clicked() {
                    self.refresh_maps(dir, ctx, workers);
                }
            } else if self.loading.is_some() {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(tr("Loading saved camera sensor maps…"));
                });
            } else {
                self.refresh_maps(dir, ctx, workers);
            }
            ui.button(tr("Cancel")).clicked()
        });
        if modal.should_close() || modal.inner {
            self.cancel();
        }
        false
    }

    fn install_maps(&mut self, dir: &Path, report: StoreLoadReport) {
        let prev_selected = self.selected_map_id.clone();
        self.loaded_dir = Some(dir.to_path_buf());
        self.maps = report.maps;
        self.warnings = report.warnings;
        self.blocked_ids = report.blocked_ids;

        if self.working_sensor.is_none() {
            let matching = self.find_camera_matching_map_id();
            let next_id = prev_selected
                .filter(|id| self.maps.iter().any(|m| m.id == *id))
                .or(matching.clone())
                .or_else(|| {
                    (self.selection_count < 2)
                        .then(|| self.maps.first().map(|m| m.id.clone()))
                        .flatten()
                });
            if let Some(id) = next_id {
                self.select_saved_map(&id);
                if matching.is_some() {
                    self.draft.tab = UiTab::Apply;
                }
            }
        }
    }

    fn find_camera_matching_map_id(&self) -> Option<String> {
        self.maps
            .iter()
            .find(|m| {
                !m.sensor.camera_key.is_empty()
                    && self
                        .selection_cameras
                        .iter()
                        .any(|cam| cam == &m.sensor.camera_key)
            })
            .map(|m| m.id.clone())
    }

    fn select_saved_map(&mut self, id: &str) {
        let Some(map) = self.maps.iter().find(|m| m.id == id).cloned() else {
            return;
        };
        if let Some(job) = self.check_job.take() {
            job.cancel.store(true, Ordering::Release);
        }
        let sensor_changed = self.working_sensor.as_ref() != Some(&map.sensor);
        self.selected_map_id = Some(map.id.clone());
        self.working_sensor = Some(map.sensor.clone());
        self.working_defects = map.defects.clone();
        self.working_source_photos = map.source_photo_count;
        self.working_distinct_scenes = map.distinct_scene_count;
        self.dirty = false;
        self.draft.sync_from_map(&map);
        self.draft.apply_page = 0;
        if sensor_changed {
            self.preview_image = None;
            self.preview_textures.clear();
            self.prepared_photos.clear();
            self.review_rows.clear();
        } else {
            self.preview_textures.invalidate_crops();
            self.rebuild_review_rows();
        }
        if self.draft.tab == UiTab::Scan {
            self.draft.tab = UiTab::Review;
        }
    }

    fn recompute_dirty(&mut self) {
        let Some(saved) = self.selected_map() else {
            self.dirty = false;
            return;
        };
        let name_diff = self.draft.map_name.trim() != saved.name;
        let notes_diff = self.draft.map_notes != saved.notes;
        let defects_diff = self.working_defects != saved.defects;
        self.dirty = name_diff || notes_diff || defects_diff;
    }

    fn rebuild_review_rows(&mut self) {
        let map_id = self.active_map_tag().to_owned();
        let preview = self.preview_image.as_ref();
        self.review_rows = self
            .prepared_photos
            .iter()
            .map(|p| {
                p.to_review_row(
                    &map_id,
                    &self.working_defects,
                    self.draft.apply_options,
                    preview,
                )
            })
            .collect();
    }

    fn ensure_preview_textures(&mut self, ctx: &Context) {
        let Some(preview) = self.preview_image.as_ref() else {
            self.preview_textures.clear();
            return;
        };
        if self.preview_textures.full_key.as_deref() != Some(preview.source_name.as_str())
            || self.preview_textures.full_tex.is_none()
        {
            let img = egui::ColorImage::from_rgb(
                [preview.width as usize, preview.height as usize],
                &preview.rgb8,
            );
            self.preview_textures.full_tex =
                Some(ctx.load_texture("sensor_dust_full_preview", img, TextureOptions::LINEAR));
            self.preview_textures.full_key = Some(preview.source_name.clone());
            self.preview_textures.invalidate_crops();
        }

        if let Some(idx) = self.draft.selected_defect_idx
            && let Some(defect) = self.working_defects.get(idx)
        {
            let key = (
                preview.source_name.clone(),
                defect.id.clone(),
                defect.radius.to_bits(),
                self.draft.visualize_spots,
            );
            if self.preview_textures.crop_key.as_ref() != Some(&key)
                || self.preview_textures.before_crop.is_none()
                || self.preview_textures.after_crop.is_none()
            {
                let (before_img, after_img) = transforms::render_defect_before_after_crops(
                    preview,
                    defect,
                    &self.working_defects,
                    160,
                    self.draft.visualize_spots,
                );
                self.preview_textures.before_crop = Some(ctx.load_texture(
                    "sensor_dust_crop_before",
                    before_img,
                    TextureOptions::LINEAR,
                ));
                self.preview_textures.after_crop = Some(ctx.load_texture(
                    "sensor_dust_crop_after",
                    after_img,
                    TextureOptions::LINEAR,
                ));
                self.preview_textures.crop_key = Some(key);
            }
        } else {
            self.preview_textures.invalidate_crops();
        }
    }
}

impl RawrApp {
    pub(super) fn sensor_dust_dir(&self) -> PathBuf {
        self.data_dir.join(MAPS_SUBDIR)
    }

    pub(super) fn open_sensor_dust(&mut self, ctx: &Context) {
        if self.sensor_dust.open || self.any_modal_open() {
            return;
        }
        if self.pending_bulk_edit.is_none() {
            self.sensor_dust.applying = None;
        }
        self.refresh_sensor_dust_selection_summary();

        let dir = self.sensor_dust_dir();
        if self.sensor_dust.loaded_dir.as_deref() != Some(&dir) {
            self.sensor_dust
                .refresh_maps(&dir, ctx, &self.active_photo_workers);
        } else if self.sensor_dust.working_sensor.is_none() {
            if let Some(id) = self.sensor_dust.find_camera_matching_map_id() {
                self.sensor_dust.select_saved_map(&id);
                self.sensor_dust.draft.tab = UiTab::Apply;
            } else {
                self.sensor_dust.draft.tab = UiTab::Scan;
            }
        }

        self.sensor_dust.open = true;
        if self.sensor_dust.loaded_dir.is_some() {
            self.sensor_dust.error = None;
        }
        self.sensor_dust.status = None;
        ctx.request_repaint();
    }

    pub(super) fn show_sensor_dust(&mut self, ctx: &Context) {
        if !self.sensor_dust.open {
            if self.sensor_dust.scan_job.is_some()
                || self.sensor_dust.check_job.is_some()
                || self.sensor_dust.loading.is_some()
            {
                self.sensor_dust.cancel_jobs();
            }
            if self.pending_bulk_edit.is_none() {
                self.sensor_dust.applying = None;
            }
            return;
        }

        let dir = self.sensor_dust_dir();
        if !self
            .sensor_dust
            .maps_ready(&dir, ctx, &self.active_photo_workers)
        {
            return;
        }

        self.poll_sensor_dust_jobs(ctx);
        self.sensor_dust.ensure_preview_textures(ctx);

        let can_undo_batch = self.batch_history.available();
        let applying_progress = self
            .sensor_dust
            .applying
            .as_ref()
            .map(|a| (a.progress.load(Ordering::Acquire), a.total, a.stopping));

        let sd = &mut self.sensor_dust;
        let active_saved_map = sd
            .selected_map_id
            .as_deref()
            .and_then(|id| sd.maps.iter().find(|m| m.id == id));
        let mut view = UiView {
            maps: &sd.maps,
            selected_map_id: sd.selected_map_id.as_deref(),
            active_saved_map,
            working_sensor: sd.working_sensor.as_ref(),
            working_defects: &mut sd.working_defects,
            dirty: sd.dirty,
            selection_count: sd.selection_count,
            selection_cameras: &sd.selection_cameras,
            scan_progress: sd.scan_job.as_ref().map(|j| &j.progress),
            check_progress: sd.check_job.as_ref().map(|j| &j.progress),
            applying_progress,
            last_scan: sd.last_scan.as_ref(),
            review_rows: &sd.review_rows,
            full_preview_tex: sd.preview_textures.full_tex.as_ref(),
            before_crop_tex: sd.preview_textures.before_crop.as_ref(),
            after_crop_tex: sd.preview_textures.after_crop.as_ref(),
            preview_source_name: sd.preview_image.as_ref().map(|p| p.source_name.as_str()),
            can_undo_batch,
            warnings: &sd.warnings,
            error: sd.error.as_deref(),
            status: sd.status.as_deref(),
        };

        let action = ui::show_modal(ctx, &mut sd.draft, &mut view);
        self.handle_sensor_dust_action(action, ctx);
    }

    fn poll_sensor_dust_jobs(&mut self, ctx: &Context) {
        if self.sensor_dust.applying.is_some() {
            if self.pending_bulk_edit.is_none() {
                let was_stopping = self.sensor_dust.applying.take().is_some_and(|a| a.stopping);
                self.sensor_dust.prepared_photos.clear();
                self.sensor_dust.review_rows.clear();
                if let Some(err) = self.error.clone() {
                    self.sensor_dust.error = Some(err);
                }
                self.sensor_dust.status = self.status_banner.clone().or_else(|| {
                    Some(if was_stopping {
                        tr("Stopped applying sensor dust heal spots.").to_owned()
                    } else {
                        tr("Finished applying sensor dust heal spots.").to_owned()
                    })
                });
                ctx.request_repaint();
            } else {
                ctx.request_repaint();
            }
        }

        self.poll_sensor_dust_scan(ctx);
        self.poll_sensor_dust_check(ctx);
    }

    fn poll_sensor_dust_scan(&mut self, ctx: &Context) {
        let Some(job) = self.sensor_dust.scan_job.as_mut() else {
            return;
        };
        if job.scope_session_id != self.scope_session_id {
            if let Some(stale) = self.sensor_dust.scan_job.take() {
                stale.cancel.store(true, Ordering::Release);
            }
            self.sensor_dust.status =
                Some(tr("Selection scope changed; sensor scan cancelled.").to_owned());
            return;
        }
        let expected_id = job.job_id;
        let mut finished: Option<Result<Box<ScanOutcome>, String>> = None;
        let mut cancelled = false;

        loop {
            match job.rx.try_recv() {
                Ok(ScanMsg::Progress { job_id, progress }) if job_id == expected_id => {
                    job.progress = progress;
                    ctx.request_repaint();
                }
                Ok(ScanMsg::Done { job_id, result }) if job_id == expected_id => {
                    finished = Some(result);
                    break;
                }
                Ok(ScanMsg::Cancelled { job_id }) if job_id == expected_id => {
                    cancelled = true;
                    break;
                }
                Ok(_) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    finished = Some(Err(tr("Sensor dust scan stopped unexpectedly.").to_owned()));
                    break;
                }
                Err(mpsc::TryRecvError::Empty) => break,
            }
        }

        if cancelled {
            self.sensor_dust.scan_job = None;
            self.sensor_dust.status = Some(tr("Sensor dust scan cancelled.").to_owned());
        } else if let Some(result) = finished {
            self.sensor_dust.scan_job = None;
            match result {
                Ok(outcome) => self.install_scan_outcome(*outcome),
                Err(err) => self.sensor_dust.error = Some(err),
            }
            ctx.request_repaint();
        }
    }

    fn install_scan_outcome(&mut self, outcome: ScanOutcome) {
        let sd = &mut self.sensor_dust;
        sd.error = None;
        sd.selected_map_id = None;
        sd.dirty = false;
        sd.working_sensor = Some(outcome.sensor.clone());
        sd.working_defects = outcome.consensus.defects.clone();
        sd.working_source_photos = outcome.analyzed_count;
        sd.working_distinct_scenes = outcome.consensus.distinct_scene_count;
        sd.draft.map_name = format!("{} Sensor Map", outcome.sensor.camera_label);
        sd.draft.map_notes.clear();
        sd.draft.confirm_delete_id = None;
        sd.draft.selected_defect_idx = (!sd.working_defects.is_empty()).then_some(0);
        sd.draft.apply_page = 0;
        sd.preview_image = outcome.preview.clone();
        sd.preview_textures.clear();
        sd.prepared_photos = outcome.prepared_photos.clone();
        sd.rebuild_review_rows();

        let defect_count = outcome.consensus.defects.len();
        let dup_note = if outcome.skipped_duplicates > 0 {
            tr_format!(" ({0} duplicate skipped)", outcome.skipped_duplicates)
        } else {
            String::new()
        };
        if outcome.consensus.diagnosis == ScanDiagnosis::Ok && defect_count > 0 {
            sd.draft.tab = UiTab::Review;
            sd.status = Some(format!(
                "{}{}",
                tr_format!(
                    "Found {0} recurring sensor defect(s) across {1} scenes.",
                    defect_count,
                    outcome.consensus.distinct_scene_count
                ),
                dup_note
            ));
        } else {
            sd.draft.tab = UiTab::Scan;
            sd.status = if outcome.consensus.diagnosis == ScanDiagnosis::Ok {
                Some(format!(
                    "{}{}",
                    tr_format!(
                        "Scan complete ({0} scenes) — no recurring sensor dust or hot pixels detected.",
                        outcome.consensus.distinct_scene_count
                    ),
                    dup_note
                ))
            } else {
                None
            };
        }
        sd.last_scan = Some(outcome);
    }

    fn poll_sensor_dust_check(&mut self, ctx: &Context) {
        let active_tag = self.sensor_dust.active_map_tag().to_owned();
        let Some(job) = self.sensor_dust.check_job.as_mut() else {
            return;
        };
        if job.scope_session_id != self.scope_session_id || job.map_id != active_tag {
            if let Some(stale) = self.sensor_dust.check_job.take() {
                stale.cancel.store(true, Ordering::Release);
            }
            return;
        }
        let expected_id = job.job_id;
        let mut finished: Option<Result<Box<worker::CheckOutcome>, String>> = None;
        let mut cancelled = false;

        loop {
            match job.rx.try_recv() {
                Ok(CheckMsg::Progress { job_id, progress }) if job_id == expected_id => {
                    job.progress = progress;
                    ctx.request_repaint();
                }
                Ok(CheckMsg::Done { job_id, result }) if job_id == expected_id => {
                    finished = Some(result);
                    break;
                }
                Ok(CheckMsg::Cancelled { job_id }) if job_id == expected_id => {
                    cancelled = true;
                    break;
                }
                Ok(_) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    finished = Some(Err(
                        tr("Compatibility check stopped unexpectedly.").to_owned()
                    ));
                    break;
                }
                Err(mpsc::TryRecvError::Empty) => break,
            }
        }

        if cancelled {
            self.sensor_dust.check_job = None;
            self.sensor_dust.status = Some(tr("Compatibility check cancelled.").to_owned());
        } else if let Some(result) = finished {
            self.sensor_dust.check_job = None;
            match result {
                Ok(outcome) if outcome.map_id == self.sensor_dust.active_map_tag() => {
                    let sd = &mut self.sensor_dust;
                    if sd.preview_image.is_none() && outcome.preview.is_some() {
                        sd.preview_image = outcome.preview;
                        sd.preview_textures.clear();
                    }
                    sd.prepared_photos = outcome.prepared_photos;
                    sd.draft.apply_page = 0;
                    sd.rebuild_review_rows();
                    let ready = sd.review_rows.iter().filter(|r| r.can_apply()).count();
                    let incompat = sd
                        .review_rows
                        .iter()
                        .filter(|r| r.compatibility_error.is_some())
                        .count();
                    let mut summary = tr_format!(
                        "Checked {0} photo(s): {1} ready, {2} incompatible.",
                        sd.review_rows.len(),
                        ready,
                        incompat
                    );
                    if let Some((kept, total)) = outcome.sampled_from_total {
                        summary.push(' ');
                        summary.push_str(&tr_format!(
                            "Bounded to {0} of {1} selected.",
                            kept,
                            total
                        ));
                    }
                    if outcome.skipped_duplicates > 0 {
                        summary.push(' ');
                        summary.push_str(&tr_format!(
                            "{0} duplicate skipped.",
                            outcome.skipped_duplicates
                        ));
                    }
                    sd.status = Some(summary);
                }
                Ok(_) => {}
                Err(err) => self.sensor_dust.error = Some(err),
            }
            ctx.request_repaint();
        }
    }
}
