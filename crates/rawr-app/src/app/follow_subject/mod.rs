//! Live Subject Comparison ("Follow Subject"): read-only multi-frame face, eye,
//! and local detail alignment review with synchronized pan/zoom, on-demand 100%
//! 1:1 original pixel inspection, anti-mixup identity matching, manual overrides,
//! and practical sharpness/expression culling.

mod align;
mod detail_loader;
mod eyes;
mod matching;
mod pane_overlays;
mod pane_ui;
mod panel;
mod panel_strip;
mod patch_track;
mod session;
#[cfg(test)]
mod tests;
mod types;
mod worker;

use super::RawrApp;
use crate::i18n::tr;
use crate::library_view::WorkspaceMode;
use detail_loader::{ActiveDecodedHint, DetailLoader};
use egui::Context;
use panel::PanelState;
use patch_track::square_patch_half_extent;
use rawr_platform::ai_cache::canonicalize_media_identity;
use session::Session;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use types::{
    AnchorMode, ExistingFaceHint, FileStamp, FrameCuration, FrameInput, FrameRecord,
    MAX_FOLLOW_FRAMES, UiAction, ViewState,
};
use worker::{AnalysisWorker, WorkerSpawnSpec};

/// App-owned handle for an active Follow Subject review session.
#[derive(Default)]
pub(super) struct FollowSubject {
    session: Option<Box<Session>>,
}

impl Drop for FollowSubject {
    fn drop(&mut self) {
        self.cancel();
    }
}

impl FollowSubject {
    pub(super) fn is_open(&self) -> bool {
        self.session.is_some()
    }

    pub(super) fn cancel(&mut self) {
        if let Some(mut session) = self.session.take() {
            session.cancel();
        }
    }
}

impl RawrApp {
    /// Opens the Follow Subject live comparison review from Library, Compare, or Survey.
    pub(super) fn open_follow_subject(&mut self, ctx: &Context) {
        if self.follow_subject.is_open() || self.any_modal_open() {
            return;
        }
        if self.relocation_busy() {
            self.error = Some(
                tr("Wait for the active file move or rename to finish before opening Follow Subject.")
                    .to_owned(),
            );
            return;
        }
        let (paths, truncated_from) = self.collect_follow_subject_paths();
        if paths.len() < 2 {
            self.error = Some(
                tr("Select two or more photos in Library, Compare, or Survey to open Follow Subject.")
                    .to_owned(),
            );
            return;
        }

        let face_hints = self.collect_existing_face_hints(&paths);
        let preferred_ref_face_box = self.preferred_develop_face_box(&paths[0]);
        let frame_inputs: Vec<FrameInput> = paths
            .iter()
            .map(|path| self.build_frame_input(path, &face_hints))
            .collect();

        let active_decoded = self.active_full_res_decoded_hint(&paths);
        let detail_loader = match DetailLoader::spawn(
            frame_inputs.clone(),
            self.ai_cache_dir.clone(),
            Arc::clone(&self.lens_db),
            active_decoded.as_ref().map(|h| ActiveDecodedHint {
                path: h.path.clone(),
                image: Arc::clone(&h.image),
            }),
            &self.active_photo_workers,
            ctx,
        ) {
            Ok(loader) => loader,
            Err(err) => {
                self.error = Some(err);
                return;
            }
        };

        let spec = WorkerSpawnSpec {
            frames: frame_inputs.clone(),
            initial_reference: 0,
            preferred_ref_face_box,
            ai_cache_dir: self.ai_cache_dir.clone(),
            lens_db: Arc::clone(&self.lens_db),
            models: self.develop_state.model_manager.clone(),
            active_decoded,
        };
        let worker = match AnalysisWorker::spawn(spec, &self.active_photo_workers, ctx) {
            Ok(worker) => worker,
            Err(err) => {
                detail_loader.cancel();
                self.error = Some(err);
                return;
            }
        };

        let frames: Vec<FrameRecord> = frame_inputs.into_iter().map(FrameRecord::new).collect();
        let frame_count = frames.len();
        let truncation_note = truncated_from.map(|orig| {
            tr_format!(
                "Comparing the first {0} of {1} selected photos to keep memory bounded.",
                MAX_FOLLOW_FRAMES,
                orig
            )
        });

        self.error = None;
        self.follow_subject.session = Some(Box::new(Session {
            scope_session: self.scope_session_id,
            frames,
            reference_idx: 0,
            selected_subject: None,
            anchor_mode: AnchorMode::BothEyes,
            view: ViewState::new(frame_count),
            match_generation: 0,
            tile_generation: 0,
            worker,
            detail_loader,
            detail_tiles: HashMap::new(),
            detail_tile_order: Vec::new(),
            loading_tiles: HashSet::new(),
            last_tile_request_key: Vec::new(),
            busy_status: Some(tr("Preparing Follow Subject comparison…").to_owned()),
            engine_label: String::new(),
            has_sface: false,
            truncation_note,
            initial_done: false,
        }));
        ctx.request_repaint();
    }

    /// Polls Follow Subject background workers and renders the modal review when open.
    pub(super) fn show_follow_subject(&mut self, ctx: &Context) {
        let Some(mut session) = self.follow_subject.session.take() else {
            return;
        };

        if session.scope_session != self.scope_session_id || self.relocation_busy() {
            session.cancel();
            self.status_banner =
                Some(tr("Catalog scope changed. Closed Follow Subject comparison.").to_owned());
            return;
        }

        session.poll_workers(ctx);

        let output = {
            let mut state = PanelState {
                frames: &mut session.frames,
                reference_idx: session.reference_idx,
                selected_subject: session.selected_subject,
                anchor_mode: session.anchor_mode,
                view: &mut session.view,
                detail_tiles: &session.detail_tiles,
                loading_tiles: &session.loading_tiles,
                busy_status: session.busy_status.as_deref(),
                engine_label: &session.engine_label,
                has_sface: session.has_sface,
                truncation_note: session.truncation_note.as_deref(),
            };
            panel::show_modal(ctx, &mut state)
        };

        session.submit_tile_requests(output.tile_requests);
        if self.apply_follow_subject_action(&mut session, output.action, ctx) {
            self.follow_subject.session = Some(session);
        }
    }

    fn apply_follow_subject_action(
        &mut self,
        session: &mut Session,
        action: UiAction,
        ctx: &Context,
    ) -> bool {
        match action {
            UiAction::None => {}
            UiAction::Close => {
                session.cancel();
                return false;
            }
            UiAction::ResetPan => {
                session.view.pan_px = [0.0, 0.0];
            }
            UiAction::SetReference(idx) => {
                if idx < session.frames.len()
                    && idx != session.reference_idx
                    && session.frames[idx].error.is_none()
                {
                    session.reference_idx = idx;
                    session.selected_subject = session.frames[idx]
                        .match_state
                        .face_idx()
                        .or_else(|| (!session.frames[idx].faces.is_empty()).then_some(0));
                    if session.anchor_mode.is_custom_detail() {
                        if let Some(uv) = session.frames[idx].match_state.anchor_uv() {
                            let half = match session.anchor_mode {
                                AnchorMode::CustomDetail { half_extent_uv, .. } => half_extent_uv,
                                _ => [0.06, 0.06],
                            };
                            session.anchor_mode = AnchorMode::CustomDetail {
                                ref_uv: uv,
                                half_extent_uv: half,
                            };
                        } else {
                            session.anchor_mode = AnchorMode::BothEyes;
                        }
                    }
                    session.dispatch_rematch();
                }
            }
            UiAction::SelectSubjectFace(face_idx) => {
                session.selected_subject = Some(face_idx);
                if session.anchor_mode.is_custom_detail() {
                    session.anchor_mode = AnchorMode::BothEyes;
                }
                session.view.detail_pick_active = false;
                session.dispatch_rematch();
            }
            UiAction::SetAnchorMode(mode) => {
                session.anchor_mode = mode;
                session.dispatch_rematch();
            }
            UiAction::TrackDetail { frame_idx, uv } => {
                if frame_idx < session.frames.len() {
                    session.reference_idx = frame_idx;
                    let dims = if session.frames[frame_idx].preview_dims[0] > 0 {
                        session.frames[frame_idx].preview_dims
                    } else {
                        [1280, 960]
                    };
                    let half = square_patch_half_extent(dims, session.view.detail_patch_frac);
                    session.anchor_mode = AnchorMode::CustomDetail {
                        ref_uv: [uv[0].clamp(0.0, 1.0), uv[1].clamp(0.0, 1.0)],
                        half_extent_uv: half,
                    };
                    session.view.detail_pick_active = false;
                    session.dispatch_rematch();
                }
            }
            UiAction::AssignFace {
                frame_idx,
                face_idx,
            } => {
                session.apply_manual_face(frame_idx, face_idx);
                if session.view.manual_adjust_frame == Some(frame_idx) {
                    session.view.manual_adjust_frame = None;
                }
            }
            UiAction::SetManualPoint { frame_idx, uv } => {
                session.apply_manual_point(frame_idx, uv);
                session.view.manual_adjust_frame = None;
            }
            UiAction::ResetManualMatch(frame_idx) => {
                if let Some(f) = session.frames.get_mut(frame_idx) {
                    f.manual_nudge_px = [0.0, 0.0];
                }
                session.dispatch_rematch();
            }
            UiAction::SetFlag { frame_idx, flag } => {
                if let Some(path) = session.frames.get(frame_idx).map(|f| f.input.path.clone())
                    && self.curate(Some(&path), |c| c.flag = flag).is_ok()
                    && let Some(frame) = session.frames.get_mut(frame_idx)
                {
                    frame.input.curation.flag = flag;
                }
            }
            UiAction::SetRating { frame_idx, rating } => {
                if let Some(path) = session.frames.get(frame_idx).map(|f| f.input.path.clone())
                    && self.curate(Some(&path), |c| c.rating = rating).is_ok()
                    && let Some(frame) = session.frames.get_mut(frame_idx)
                {
                    frame.input.curation.rating = rating;
                }
            }
            UiAction::DismissFrame(frame_idx) => {
                if frame_idx != session.reference_idx
                    && let Some(frame) = session.frames.get_mut(frame_idx)
                {
                    frame.dismissed = true;
                }
                session.invalidate_frame_tile(frame_idx);
            }
            UiAction::RestoreAllDismissed => {
                for frame in &mut session.frames {
                    frame.dismissed = false;
                }
            }
            UiAction::OpenInDevelop(frame_idx) => {
                let target = session.frames.get(frame_idx).map(|f| f.input.path.clone());
                session.cancel();
                if let Some(path) = target {
                    self.select(Some(path), ctx);
                    self.set_mode(WorkspaceMode::Develop, ctx);
                }
                return false;
            }
        }
        true
    }

    fn collect_follow_subject_paths(&self) -> (Vec<PathBuf>, Option<usize>) {
        let mut raw: Vec<PathBuf> = match self.mode {
            WorkspaceMode::Compare => {
                let mut list = Vec::new();
                if let Some(p) = &self.selected {
                    list.push(p.clone());
                }
                if let Some(c) = &self.candidate {
                    list.push(c.clone());
                }
                if list.len() < 2 {
                    list.extend(self.ordered_selected_paths());
                }
                list
            }
            WorkspaceMode::Survey => {
                let mut list = Vec::new();
                if let Some(sel) = &self.selected
                    && self.survey_paths.contains(sel)
                {
                    list.push(sel.clone());
                }
                list.extend(self.survey_paths.iter().cloned());
                if list.len() < 2 {
                    list.extend(self.ordered_selected_paths());
                }
                list
            }
            _ => {
                let mut list = Vec::new();
                if let Some(sel) = &self.selected {
                    list.push(sel.clone());
                }
                list.extend(self.ordered_selected_paths());
                list
            }
        };

        let mut seen = HashSet::new();
        let mut deduped = Vec::new();
        for path in raw.drain(..) {
            if rawr_decode::is_video_file(&path) {
                continue;
            }
            let canon = canonicalize_media_identity(&path);
            if seen.insert(canon) {
                deduped.push(path);
            }
        }

        if deduped.len() == 1 {
            let base = deduped[0].clone();
            for nearby in self.follow_subject_nearby_frames(&base) {
                let canon = canonicalize_media_identity(&nearby);
                if seen.insert(canon) {
                    deduped.push(nearby);
                }
            }
        }

        let truncated_from = if deduped.len() > MAX_FOLLOW_FRAMES {
            let orig = deduped.len();
            deduped.truncate(MAX_FOLLOW_FRAMES);
            Some(orig)
        } else {
            None
        };
        (deduped, truncated_from)
    }

    fn follow_subject_nearby_frames(&self, path: &Path) -> Vec<PathBuf> {
        let Some(base) = self.all.iter().find(|f| f.path == path) else {
            return Vec::new();
        };
        let mut nearest = BinaryHeap::new();
        for f in &self.all {
            if f.path == path || f.is_video || f.folder != base.folder {
                continue;
            }
            let same_stack = base.stack_id.is_some() && f.stack_id == base.stack_id;
            let seconds = f
                .capture_timestamp_unix
                .zip(base.capture_timestamp_unix)
                .map_or(u64::MAX, |(x, y)| x.abs_diff(y));
            if !same_stack && (seconds > 5 || f.camera_model != base.camera_model) {
                continue;
            }
            nearest.push((!same_stack, seconds, &f.path));
            if nearest.len() > 8 {
                nearest.pop();
            }
        }
        nearest
            .into_sorted_vec()
            .into_iter()
            .map(|(_, _, p)| p.clone())
            .collect()
    }

    fn collect_existing_face_hints(
        &self,
        paths: &[PathBuf],
    ) -> HashMap<PathBuf, Vec<ExistingFaceHint>> {
        let target_set: HashSet<PathBuf> = paths
            .iter()
            .map(|p| canonicalize_media_identity(p))
            .collect();
        let mut map: HashMap<PathBuf, Vec<ExistingFaceHint>> = HashMap::new();

        for (cluster_id, cluster) in self.people_state.clusters.iter().enumerate() {
            for (photo_path, box_uv) in &cluster.photos {
                let canon = canonicalize_media_identity(photo_path);
                if target_set.contains(&canon) {
                    map.entry(canon).or_default().push(ExistingFaceHint {
                        box_uv: *box_uv,
                        cluster_id: Some(cluster_id),
                        from_developed: false,
                    });
                }
            }
        }

        if self.develop_state.people_scanned_for_photo
            && !self.develop_state.detected_people.is_empty()
            && let Some(sel) = &self.selected
        {
            let canon = canonicalize_media_identity(sel);
            if target_set.contains(&canon) {
                for person in &self.develop_state.detected_people {
                    map.entry(canon.clone())
                        .or_default()
                        .push(ExistingFaceHint {
                            box_uv: person.face_box_uv,
                            cluster_id: None,
                            from_developed: true,
                        });
                }
            }
        }

        map
    }

    fn preferred_develop_face_box(&self, ref_path: &Path) -> Option<[f32; 4]> {
        if !self.develop_state.people_scanned_for_photo {
            return None;
        }
        let sel = self.selected.as_deref()?;
        if canonicalize_media_identity(sel) != canonicalize_media_identity(ref_path) {
            return None;
        }
        let idx = self.develop_state.selected_person?;
        self.develop_state
            .detected_people
            .get(idx)
            .map(|p| p.face_box_uv)
    }

    fn build_frame_input(
        &self,
        path: &Path,
        face_hints: &HashMap<PathBuf, Vec<ExistingFaceHint>>,
    ) -> FrameInput {
        let display_name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let is_active = self.selected.as_deref() == Some(path);
        let active_sidecar = if is_active && self.sidecar_load_error.is_none() {
            let mut doc = self.sidecar.clone();
            *doc.active_recipe_mut() = self.recipe.clone();
            Some(doc)
        } else {
            None
        };
        let curation = if is_active {
            FrameCuration {
                flag: self.sidecar.curation.flag,
                rating: self.sidecar.curation.rating,
                color_label: self.sidecar.curation.color_label,
            }
        } else {
            self.all
                .iter()
                .find(|e| e.path == path)
                .or_else(|| self.entries.iter().find(|e| e.path == path))
                .map(|e| FrameCuration {
                    flag: e.flag,
                    rating: e.rating,
                    color_label: e.color_label,
                })
                .unwrap_or_default()
        };

        let canon = canonicalize_media_identity(path);
        let existing_faces = face_hints.get(&canon).cloned().unwrap_or_default();
        FrameInput {
            path: path.to_path_buf(),
            display_name,
            stamp: FileStamp::read(path),
            active_sidecar,
            existing_faces,
            curation,
        }
    }

    fn active_full_res_decoded_hint(&self, paths: &[PathBuf]) -> Option<ActiveDecodedHint> {
        let sel = self.selected.as_ref()?;
        if !paths.contains(sel) || self.raw_original_is_proxy {
            return None;
        }
        let img = self.raw_original_decoded.as_ref()?;
        let ai = &self.sidecar.ai_enhance;
        if ai.super_res_enabled || ai.remove_enabled || ai.denoise_enabled {
            return None;
        }
        Some(ActiveDecodedHint {
            path: sel.clone(),
            image: Arc::clone(img),
        })
    }
}
