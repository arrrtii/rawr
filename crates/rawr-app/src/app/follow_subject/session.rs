//! Follow Subject review session state: worker polling, bounded 1:1 detail
//! texture LRU, manual alignment overrides, and rematch dispatching.

use super::detail_loader::{DetailLoader, TileSpec};
use super::matching::anchor_for_face;
use super::patch_track::square_patch_half_extent;
use super::types::{
    AnchorMode, DetailTile, FrameRecord, MAX_DETAIL_TILE_TEXTURES, MatchMethod, MatchState,
    ViewState,
};
use super::worker::{AnalysisWorker, WorkerCommand, WorkerMessage};
use crate::i18n::tr;
use egui::{ColorImage, Context, TextureFilter, TextureOptions};
use std::collections::{HashMap, HashSet};
use std::time::Duration;

pub(super) struct Session {
    pub(super) scope_session: u64,
    pub(super) frames: Vec<FrameRecord>,
    pub(super) reference_idx: usize,
    pub(super) selected_subject: Option<usize>,
    pub(super) anchor_mode: AnchorMode,
    pub(super) view: ViewState,
    pub(super) match_generation: u64,
    pub(super) tile_generation: u64,
    pub(super) worker: AnalysisWorker,
    pub(super) detail_loader: DetailLoader,
    pub(super) detail_tiles: HashMap<usize, DetailTile>,
    pub(super) detail_tile_order: Vec<usize>,
    pub(super) loading_tiles: HashSet<usize>,
    pub(super) last_tile_request_key: Vec<(usize, [u32; 4])>,
    pub(super) busy_status: Option<String>,
    pub(super) engine_label: String,
    pub(super) has_sface: bool,
    pub(super) truncation_note: Option<String>,
    pub(super) initial_done: bool,
}

impl Drop for Session {
    fn drop(&mut self) {
        self.cancel();
    }
}

impl Session {
    pub(super) fn cancel(&mut self) {
        self.worker.cancel();
        self.detail_loader.cancel();
        self.loading_tiles.clear();
    }

    fn next_match_generation(&mut self) -> u64 {
        self.match_generation = self.match_generation.wrapping_add(1).max(1);
        self.match_generation
    }

    fn clear_detail_tiles(&mut self) {
        self.detail_tiles.clear();
        self.detail_tile_order.clear();
        self.loading_tiles.clear();
        self.last_tile_request_key.clear();
    }

    pub(super) fn invalidate_frame_tile(&mut self, frame_idx: usize) {
        self.detail_tiles.remove(&frame_idx);
        self.detail_tile_order.retain(|&i| i != frame_idx);
        self.loading_tiles.remove(&frame_idx);
        self.last_tile_request_key.retain(|(i, _)| *i != frame_idx);
        if let Some(f) = self.frames.get_mut(frame_idx) {
            f.native_sharpness = None;
        }
    }

    fn insert_detail_tile(&mut self, tile: DetailTile) {
        let idx = tile.frame_idx;
        self.detail_tile_order.retain(|&i| i != idx);
        self.detail_tile_order.push(idx);
        self.detail_tiles.insert(idx, tile);
        while self.detail_tile_order.len() > MAX_DETAIL_TILE_TEXTURES {
            let evict = self.detail_tile_order.remove(0);
            self.detail_tiles.remove(&evict);
        }
    }

    pub(super) fn poll_workers(&mut self, ctx: &Context) {
        let mut disconnected = false;
        for _ in 0..16 {
            match self.worker.try_recv() {
                Ok(msg) => self.handle_worker_message(msg, ctx),
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }
        if disconnected && !self.initial_done {
            self.busy_status = None;
            for frame in &mut self.frames {
                if !frame.loaded && frame.error.is_none() {
                    frame.error = Some(tr("Analysis stopped unexpectedly.").to_owned());
                }
            }
            self.initial_done = true;
        }

        for _ in 0..8 {
            let Some(tile) = self.detail_loader.try_recv() else {
                break;
            };
            if tile.generation != self.tile_generation {
                continue;
            }
            self.loading_tiles.remove(&tile.frame_idx);
            if let Some(frame) = self.frames.get_mut(tile.frame_idx) {
                if tile.full_dims[0] > 0 && tile.full_dims[1] > 0 {
                    frame.full_dims = tile.full_dims;
                }
                if let Some(sharp) = tile.native_sharpness {
                    frame.native_sharpness = Some(sharp);
                }
                if tile.stale_warning.is_some() {
                    frame.stale_warning = tile.stale_warning;
                }
            }
            let opts = TextureOptions {
                magnification: TextureFilter::Nearest,
                minification: TextureFilter::Linear,
                ..TextureOptions::LINEAR
            };
            let texture = ctx.load_texture(
                format!("follow_detail_{}", tile.frame_idx),
                tile.image,
                opts,
            );
            self.insert_detail_tile(DetailTile {
                frame_idx: tile.frame_idx,
                full_dims: tile.full_dims,
                rect_px: tile.rect_px,
                developed: tile.developed,
                texture,
            });
        }

        if self.busy_status.is_some() || !self.loading_tiles.is_empty() {
            ctx.request_repaint_after(Duration::from_millis(80));
        }
    }

    fn handle_worker_message(&mut self, msg: WorkerMessage, ctx: &Context) {
        match msg {
            WorkerMessage::Progress(text) => self.busy_status = Some(text),
            WorkerMessage::FrameLoaded(payload) => {
                if let Some(frame) = self.frames.get_mut(payload.frame_idx) {
                    frame.preview_dims = payload.preview_dims;
                    frame.full_dims = payload.full_dims;
                    frame.preview = Some(ctx.load_texture(
                        format!("follow_preview_{}", payload.frame_idx),
                        payload.preview_image,
                        TextureOptions::LINEAR,
                    ));
                    frame.face_thumbs = payload
                        .faces
                        .iter()
                        .enumerate()
                        .map(|(fi, face)| {
                            let img = ColorImage::from_rgba_unmultiplied(
                                [face.thumb_w as usize, face.thumb_h as usize],
                                &face.thumb_rgba,
                            );
                            ctx.load_texture(
                                format!("follow_face_{}_{}", payload.frame_idx, fi),
                                img,
                                TextureOptions::LINEAR,
                            )
                        })
                        .collect();
                    frame.faces = payload.faces;
                    frame.loaded = true;
                }
                if self.engine_label.is_empty() || payload.engine_label.contains("ONNX") {
                    self.engine_label = payload.engine_label;
                }
                self.has_sface |= payload.has_sface;
            }
            WorkerMessage::FrameFailed { frame_idx, error } => {
                if let Some(frame) = self.frames.get_mut(frame_idx) {
                    frame.error = Some(error);
                    frame.match_state = MatchState::Missing {
                        reason: tr("Frame could not be decoded.").to_owned(),
                    };
                    frame.loaded = true;
                }
            }
            WorkerMessage::InitialAnalysisComplete {
                reference_idx,
                selected_subject,
            } => {
                self.reference_idx = reference_idx;
                self.selected_subject = selected_subject;
                self.initial_done = true;
                self.busy_status = Some(tr("Aligning subject across frames…").to_owned());
            }
            WorkerMessage::MatchBatch {
                generation,
                updates,
            } => {
                if generation != self.match_generation {
                    return;
                }
                self.busy_status = None;
                for upd in updates {
                    if let Some(frame) = self.frames.get_mut(upd.frame_idx) {
                        frame.match_state = upd.match_state;
                        frame.preview_sharpness = upd.preview_sharpness;
                        frame.native_sharpness = None;
                        frame.expression = upd.expression;
                        frame.blink_likely = upd.blink_likely;
                        frame.manual_nudge_px = [0.0, 0.0];
                    }
                }
                self.clear_detail_tiles();
            }
            WorkerMessage::ManualSharpness {
                generation,
                frame_idx,
                sharpness,
            } => {
                if generation != self.match_generation {
                    return;
                }
                if let Some(frame) = self.frames.get_mut(frame_idx) {
                    frame.preview_sharpness = sharpness;
                }
            }
        }
    }

    pub(super) fn dispatch_rematch(&mut self) {
        let generation = self.next_match_generation();
        self.view.pan_px = [0.0, 0.0];
        self.view.manual_adjust_frame = None;
        self.busy_status = Some(tr("Aligning subject across frames…").to_owned());
        let cmd = match self.anchor_mode {
            AnchorMode::CustomDetail {
                ref_uv,
                half_extent_uv,
            } => WorkerCommand::TrackDetail {
                generation,
                reference_idx: self.reference_idx,
                ref_uv,
                half_extent_uv,
            },
            mode => WorkerCommand::RematchSubject {
                generation,
                reference_idx: self.reference_idx,
                subject_face_idx: self.selected_subject,
                anchor_mode: mode,
            },
        };
        if !self.worker.send(cmd) {
            self.busy_status = None;
        }
    }

    pub(super) fn apply_manual_face(&mut self, frame_idx: usize, face_idx: usize) {
        if frame_idx == self.reference_idx {
            self.selected_subject = Some(face_idx);
            if self.anchor_mode.is_custom_detail() {
                self.anchor_mode = AnchorMode::BothEyes;
            }
            self.dispatch_rematch();
            return;
        }
        let ref_feature = self
            .frames
            .get(self.reference_idx)
            .and_then(|f| f.match_state.feature_uv());
        let mode = if self.anchor_mode.is_custom_detail() {
            AnchorMode::BothEyes
        } else {
            self.anchor_mode
        };
        if let Some(frame) = self.frames.get_mut(frame_idx)
            && let Some(face) = frame.faces.get(face_idx)
        {
            let (anchor_uv, feature_uv) = anchor_for_face(face, mode);
            let scale_ratio = ref_feature
                .map(|rf| {
                    ((feature_uv[0] * feature_uv[1]) / (rf[0] * rf[1]).max(1e-6))
                        .sqrt()
                        .clamp(0.4, 2.5)
                })
                .unwrap_or(1.0);
            frame.match_state = MatchState::Manual {
                anchor_uv,
                feature_uv,
                face_idx: Some(face_idx),
                scale_ratio,
                method: MatchMethod::ManualFace,
            };
            frame.expression = Some(face.expression);
            frame.blink_likely = face.eyes.blink_likely;
            frame.preview_sharpness = Some(face.eyes.eye_sharpness);
            frame.manual_nudge_px = [0.0, 0.0];
        }
        self.invalidate_frame_tile(frame_idx);
    }

    pub(super) fn apply_manual_point(&mut self, frame_idx: usize, uv: [f32; 2]) {
        let clamped = [uv[0].clamp(0.0, 1.0), uv[1].clamp(0.0, 1.0)];
        if frame_idx == self.reference_idx {
            let dims = self
                .frames
                .get(frame_idx)
                .map(|f| {
                    if f.preview_dims[0] > 0 {
                        f.preview_dims
                    } else {
                        [1280, 960]
                    }
                })
                .unwrap_or([1280, 960]);
            let half = square_patch_half_extent(dims, self.view.detail_patch_frac);
            self.anchor_mode = AnchorMode::CustomDetail {
                ref_uv: clamped,
                half_extent_uv: half,
            };
            self.dispatch_rematch();
            return;
        }
        let feature_uv = self
            .frames
            .get(self.reference_idx)
            .and_then(|f| f.match_state.feature_uv())
            .unwrap_or([0.14, 0.14]);
        let gen_id = self.match_generation;
        if let Some(frame) = self.frames.get_mut(frame_idx) {
            frame.match_state = MatchState::Manual {
                anchor_uv: clamped,
                feature_uv,
                face_idx: None,
                scale_ratio: 1.0,
                method: MatchMethod::ManualPoint,
            };
            frame.manual_nudge_px = [0.0, 0.0];
            frame.expression = None;
            frame.blink_likely = false;
        }
        self.invalidate_frame_tile(frame_idx);
        let _ = self.worker.send(WorkerCommand::MeasureManualPoint {
            generation: gen_id,
            frame_idx,
            anchor_uv: clamped,
            feature_uv,
        });
    }

    pub(super) fn submit_tile_requests(&mut self, requests: Vec<TileSpec>) {
        if requests.is_empty() {
            return;
        }
        let key: Vec<(usize, [u32; 4])> =
            requests.iter().map(|r| (r.frame_idx, r.rect_px)).collect();
        if key == self.last_tile_request_key {
            return;
        }
        self.last_tile_request_key = key;
        self.loading_tiles.clear();
        for req in &requests {
            self.loading_tiles.insert(req.frame_idx);
        }
        self.tile_generation = self.detail_loader.request_batch(requests);
    }
}
