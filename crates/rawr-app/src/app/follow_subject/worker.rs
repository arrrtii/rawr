//! Background analysis, subject matching, and click-to-track detail alignment worker.
//! Keeps strictly bounded analysis previews in memory for instant re-matching and
//! supports cancellation and generation-based stale-result discarding.

use super::detail_loader::{
    ActiveDecodedHint, filename_for_log, resolve_sidecar_for_input, rgba16_to_rgba8_image,
};
use super::matching::{
    anchor_for_face, detect_and_enrich_faces, face_sharpness_for_mode, match_subject_frame,
    verified_face_patch,
};
use super::patch_track::track_detail_patch;
use super::types::{
    ANALYSIS_MAX_EDGE, ANALYSIS_PIXEL_BUDGET, AnalyzedFramePayload, AnchorMode, FrameFace,
    FrameInput, FrameMatchUpdate, MatchState,
};
use crate::app::color_proof::decoded_image_to_rgba16_srgb;
use crate::app::decode_gpu::load_active_ai_decoded_for_sidecar_checked;
use crate::app::types::ActiveWorkerGuard;
use crate::i18n::tr;
use egui::{ColorImage, Context};
use image::RgbaImage;
use rawr_ai::ModelManager;
use rawr_ai::burst::{Patch, detail_sharpness};
use rawr_core::GeometrySettings;
use rawr_decode::{DecodeChain, DecodedImage};
use rawr_gpu::HeadlessGpu;
use rawr_optics::LensDatabase;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};

/// Commands sent from the UI thread to the analysis & tracking worker.
pub(super) enum WorkerCommand {
    RematchSubject {
        generation: u64,
        reference_idx: usize,
        subject_face_idx: Option<usize>,
        anchor_mode: AnchorMode,
    },
    TrackDetail {
        generation: u64,
        reference_idx: usize,
        ref_uv: [f32; 2],
        half_extent_uv: [f32; 2],
    },
    MeasureManualPoint {
        generation: u64,
        frame_idx: usize,
        anchor_uv: [f32; 2],
        feature_uv: [f32; 2],
    },
}

/// Progress and result messages streamed back to the UI thread.
pub(super) enum WorkerMessage {
    Progress(String),
    FrameLoaded(Box<AnalyzedFramePayload>),
    FrameFailed {
        frame_idx: usize,
        error: String,
    },
    InitialAnalysisComplete {
        reference_idx: usize,
        selected_subject: Option<usize>,
    },
    MatchBatch {
        generation: u64,
        updates: Vec<FrameMatchUpdate>,
    },
    ManualSharpness {
        generation: u64,
        frame_idx: usize,
        sharpness: Option<f32>,
    },
}

/// Handle owning the background analysis worker channel and cancellation flag.
pub(super) struct AnalysisWorker {
    cancel: Arc<AtomicBool>,
    tx: mpsc::Sender<WorkerCommand>,
    rx: mpsc::Receiver<WorkerMessage>,
}

impl Drop for AnalysisWorker {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

impl AnalysisWorker {
    pub(super) fn spawn(
        spec: WorkerSpawnSpec,
        active_workers: &Arc<AtomicUsize>,
        ctx: &Context,
    ) -> Result<Self, String> {
        let cancel = Arc::new(AtomicBool::new(false));
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let (msg_tx, msg_rx) = mpsc::channel();

        let worker_cancel = Arc::clone(&cancel);
        let worker_ctx = ctx.clone();
        let guard = ActiveWorkerGuard::acquire(active_workers);

        std::thread::Builder::new()
            .name("rawr-follow-analyze".into())
            .spawn(move || {
                let _guard = guard;
                let mut runner = AnalysisRunner::new(spec, worker_cancel, msg_tx, worker_ctx);
                runner.run(cmd_rx);
            })
            .map_err(|e| tr_format!("Could not start Follow Subject analysis ({0}).", e))?;

        Ok(Self {
            cancel,
            tx: cmd_tx,
            rx: msg_rx,
        })
    }

    pub(super) fn send(&self, cmd: WorkerCommand) -> bool {
        self.tx.send(cmd).is_ok()
    }

    pub(super) fn try_recv(&self) -> Result<WorkerMessage, mpsc::TryRecvError> {
        self.rx.try_recv()
    }

    pub(super) fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
    }
}

pub(super) struct WorkerSpawnSpec {
    pub frames: Vec<FrameInput>,
    pub initial_reference: usize,
    pub preferred_ref_face_box: Option<[f32; 4]>,
    pub ai_cache_dir: PathBuf,
    pub lens_db: Arc<LensDatabase>,
    pub models: ModelManager,
    pub active_decoded: Option<ActiveDecodedHint>,
}

struct StoredAnalysis {
    image: RgbaImage,
    faces: Vec<FrameFace>,
}

struct AnalysisRunner {
    frames: Vec<FrameInput>,
    initial_reference: usize,
    preferred_ref_face_box: Option<[f32; 4]>,
    ai_cache_dir: PathBuf,
    lens_db: Arc<LensDatabase>,
    models: ModelManager,
    active_decoded: Option<ActiveDecodedHint>,
    analysis_edge: u32,
    gpu: Option<HeadlessGpu>,
    gpu_unavailable: bool,
    stored: Vec<Option<StoredAnalysis>>,
    /// Cached face alignment patches `(ref_idx, target_idx) -> Patch` to guide click-to-track.
    face_patches: HashMap<(usize, usize), Patch>,
    cancel: Arc<AtomicBool>,
    tx: mpsc::Sender<WorkerMessage>,
    ctx: Context,
}

impl AnalysisRunner {
    fn new(
        spec: WorkerSpawnSpec,
        cancel: Arc<AtomicBool>,
        tx: mpsc::Sender<WorkerMessage>,
        ctx: Context,
    ) -> Self {
        let count = spec.frames.len().max(1);
        let analysis_edge = ((ANALYSIS_PIXEL_BUDGET as f32 / count as f32).sqrt() as u32)
            .clamp(640, ANALYSIS_MAX_EDGE);
        let stored = (0..spec.frames.len()).map(|_| None).collect();
        Self {
            frames: spec.frames,
            initial_reference: spec.initial_reference,
            preferred_ref_face_box: spec.preferred_ref_face_box,
            ai_cache_dir: spec.ai_cache_dir,
            lens_db: spec.lens_db,
            models: spec.models,
            active_decoded: spec.active_decoded,
            analysis_edge,
            gpu: None,
            gpu_unavailable: false,
            stored,
            face_patches: HashMap::new(),
            cancel,
            tx,
            ctx,
        }
    }

    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
    }

    fn emit(&self, msg: WorkerMessage) -> bool {
        let ok = self.tx.send(msg).is_ok();
        if ok {
            self.ctx.request_repaint();
        }
        ok
    }

    fn ensure_gpu(&mut self) -> Option<&mut HeadlessGpu> {
        if self.gpu.is_none() && !self.gpu_unavailable {
            match HeadlessGpu::with_lens_db(Arc::clone(&self.lens_db)) {
                Ok(gpu) => self.gpu = Some(gpu),
                Err(err) => {
                    tracing::warn!(%err, "Headless GPU unavailable for Follow Subject analysis; using CPU fallback");
                    self.gpu_unavailable = true;
                }
            }
        }
        self.gpu.as_mut()
    }

    fn run(&mut self, commands: mpsc::Receiver<WorkerCommand>) {
        if !self.initial_scan() {
            return;
        }
        while let Ok(cmd) = commands.recv() {
            if self.cancelled() {
                return;
            }
            match cmd {
                WorkerCommand::RematchSubject {
                    generation,
                    reference_idx,
                    subject_face_idx,
                    anchor_mode,
                } => {
                    let updates =
                        self.compute_face_matches(reference_idx, subject_face_idx, anchor_mode);
                    if !self.cancelled()
                        && !self.emit(WorkerMessage::MatchBatch {
                            generation,
                            updates,
                        })
                    {
                        return;
                    }
                }
                WorkerCommand::TrackDetail {
                    generation,
                    reference_idx,
                    ref_uv,
                    half_extent_uv,
                } => {
                    let updates = self.compute_detail_tracks(reference_idx, ref_uv, half_extent_uv);
                    if !self.cancelled()
                        && !self.emit(WorkerMessage::MatchBatch {
                            generation,
                            updates,
                        })
                    {
                        return;
                    }
                }
                WorkerCommand::MeasureManualPoint {
                    generation,
                    frame_idx,
                    anchor_uv,
                    feature_uv,
                } => {
                    let sharpness = self
                        .stored
                        .get(frame_idx)
                        .and_then(|s| s.as_ref())
                        .and_then(|st| {
                            let hw = (feature_uv[0] * 0.5).clamp(0.01, 0.35);
                            let hh = (feature_uv[1] * 0.5).clamp(0.01, 0.35);
                            let area = [
                                (anchor_uv[0] - hw).clamp(0.0, 0.98),
                                (anchor_uv[1] - hh).clamp(0.0, 0.98),
                                (anchor_uv[0] + hw).clamp(0.02, 1.0),
                                (anchor_uv[1] + hh).clamp(0.02, 1.0),
                            ];
                            detail_sharpness(&st.image, area)
                        });
                    if !self.cancelled()
                        && !self.emit(WorkerMessage::ManualSharpness {
                            generation,
                            frame_idx,
                            sharpness,
                        })
                    {
                        return;
                    }
                }
            }
        }
    }

    fn initial_scan(&mut self) -> bool {
        let total = self.frames.len();
        for idx in 0..total {
            if self.cancelled() {
                return false;
            }
            let name = self.frames[idx].display_name.clone();
            if !self.emit(WorkerMessage::Progress(tr_format!(
                "Analyzing frame {0} of {1} ({2})…",
                idx + 1,
                total,
                name
            ))) {
                return false;
            }
            match self.analyze_single_frame(idx) {
                Ok(payload) => {
                    if !self.emit(WorkerMessage::FrameLoaded(Box::new(payload))) {
                        return false;
                    }
                }
                Err(error) => {
                    if !self.emit(WorkerMessage::FrameFailed {
                        frame_idx: idx,
                        error,
                    }) {
                        return false;
                    }
                }
            }
        }

        if self.cancelled() {
            return false;
        }

        // Choose the initial reference (prefer requested reference if loaded, else first loaded)
        // and initial subject face (respecting Develop's selected_person when available).
        let reference_idx = if self
            .stored
            .get(self.initial_reference)
            .is_some_and(Option::is_some)
        {
            self.initial_reference
        } else {
            self.stored
                .iter()
                .position(Option::is_some)
                .unwrap_or(self.initial_reference)
        };

        let selected_subject = self.pick_initial_subject(reference_idx);
        if !self.emit(WorkerMessage::InitialAnalysisComplete {
            reference_idx,
            selected_subject,
        }) {
            return false;
        }

        let updates =
            self.compute_face_matches(reference_idx, selected_subject, AnchorMode::BothEyes);
        if self.cancelled() {
            return false;
        }
        self.emit(WorkerMessage::MatchBatch {
            generation: 0,
            updates,
        })
    }

    fn pick_initial_subject(&self, reference_idx: usize) -> Option<usize> {
        let ref_faces = &self.stored.get(reference_idx)?.as_ref()?.faces;
        if ref_faces.is_empty() {
            return None;
        }
        if let Some(pref_box) = self.preferred_ref_face_box
            && let Some((idx, _)) = ref_faces
                .iter()
                .enumerate()
                .map(|(i, f)| (i, super::matching::box_iou(f.detected.box_uv, pref_box)))
                .filter(|&(_, iou)| iou >= 0.30)
                .max_by(|a, b| a.1.total_cmp(&b.1))
        {
            return Some(idx);
        }
        // Prefer the most prominent (largest area) face near the frame center.
        ref_faces
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| {
                let score = |f: &FrameFace| {
                    let [u0, v0, u1, v1] = f.detected.box_uv;
                    let area = (u1 - u0) * (v1 - v0);
                    let cx = 0.5 * (u0 + u1) - 0.5;
                    let cy = 0.5 * (v0 + v1) - 0.5;
                    let center_bonus = 1.0 - 0.35 * cx.hypot(cy);
                    area * center_bonus
                };
                score(a).total_cmp(&score(b))
            })
            .map(|(i, _)| i)
    }

    fn analyze_single_frame(&mut self, idx: usize) -> Result<AnalyzedFramePayload, String> {
        let input = self.frames[idx].clone();
        let sidecar = resolve_sidecar_for_input(&input)?;
        let recipe = sidecar.active_recipe();
        let geometry_neutral = recipe.geometry == GeometrySettings::default();

        let decoded: Arc<DecodedImage> = if let Some(ai_img) =
            load_active_ai_decoded_for_sidecar_checked(&sidecar, &input.path, &self.ai_cache_dir)?
        {
            Arc::new(ai_img)
        } else if let Some(active) = &self.active_decoded
            && active.path == input.path
        {
            Arc::clone(&active.image)
        } else {
            Arc::new(DecodeChain::new().decode_path(&input.path).map_err(|e| {
                tr_format!(
                    "Could not decode {0} ({1}).",
                    filename_for_log(&input.path),
                    e
                )
            })?)
        };

        let full_dims = [decoded.width, decoded.height];
        let analysis_img = self.render_analysis_rgba(&decoded, recipe)?;
        let preview_dims = [analysis_img.width(), analysis_img.height()];
        let (faces, engine, has_sface) = detect_and_enrich_faces(
            &analysis_img,
            &self.models,
            &input.existing_faces,
            geometry_neutral,
        );

        let preview_image = ColorImage::from_rgba_unmultiplied(
            [preview_dims[0] as usize, preview_dims[1] as usize],
            analysis_img.as_raw(),
        );
        self.stored[idx] = Some(StoredAnalysis {
            image: analysis_img,
            faces: faces.clone(),
        });

        Ok(AnalyzedFramePayload {
            frame_idx: idx,
            preview_image,
            preview_dims,
            full_dims,
            faces,
            engine_label: engine.to_owned(),
            has_sface,
        })
    }

    fn render_analysis_rgba(
        &mut self,
        decoded: &DecodedImage,
        recipe: &rawr_core::EditRecipe,
    ) -> Result<RgbaImage, String> {
        let max_edge = self.analysis_edge;
        if let Some(gpu) = self.ensure_gpu()
            && let Ok((w, h, rgba16)) = gpu.pipeline.try_render_analysis_rgba16_srgb(
                &gpu.device,
                &gpu.queue,
                decoded,
                recipe,
                max_edge,
            )
            && let Some(img) = rgba16_to_rgba8_image(w, h, &rgba16)
        {
            return Ok(img);
        }

        // Explicit CPU fallback when headless GPU is unavailable.
        let (w, h, rgba16) = decoded_image_to_rgba16_srgb(decoded)
            .ok_or_else(|| tr("Could not convert decoded frame.").to_owned())?;
        let full = rgba16_to_rgba8_image(w, h, &rgba16)
            .ok_or_else(|| tr("Invalid decoded frame buffer.").to_owned())?;
        if w.max(h) <= max_edge {
            return Ok(full);
        }
        let scale = max_edge as f32 / w.max(h) as f32;
        let nw = (w as f32 * scale).round().max(1.0) as u32;
        let nh = (h as f32 * scale).round().max(1.0) as u32;
        Ok(image::imageops::resize(
            &full,
            nw,
            nh,
            image::imageops::FilterType::Triangle,
        ))
    }

    fn compute_face_matches(
        &mut self,
        reference_idx: usize,
        subject_face_idx: Option<usize>,
        anchor_mode: AnchorMode,
    ) -> Vec<FrameMatchUpdate> {
        self.face_patches.clear();
        let mut updates = Vec::with_capacity(self.stored.len());

        let Some(ref_stored) = self.stored.get(reference_idx).and_then(Option::as_ref) else {
            return updates;
        };
        let Some(subj_idx) = subject_face_idx.filter(|&i| i < ref_stored.faces.len()) else {
            for (idx, slot) in self.stored.iter().enumerate() {
                if slot.is_none() {
                    continue;
                }
                let state = if idx == reference_idx {
                    MatchState::Missing {
                        reason: tr("No faces detected on the reference frame. Click Track Detail to align any point.")
                            .to_owned(),
                    }
                } else {
                    MatchState::Missing {
                        reason: tr(
                            "No reference face selected. Click Track Detail to align any detail.",
                        )
                        .to_owned(),
                    }
                };
                updates.push(FrameMatchUpdate {
                    frame_idx: idx,
                    match_state: state,
                    preview_sharpness: None,
                    expression: None,
                    blink_likely: false,
                });
            }
            return updates;
        };

        let ref_face = &ref_stored.faces[subj_idx];
        let (ref_anchor, ref_feature) = anchor_for_face(ref_face, anchor_mode);
        let ref_sharpness = Some(face_sharpness_for_mode(
            &ref_stored.image,
            ref_face,
            anchor_mode,
        ));

        for (idx, slot) in self.stored.iter().enumerate() {
            if self.cancel.load(Ordering::Acquire) {
                break;
            }
            let Some(target) = slot.as_ref() else {
                continue;
            };
            if idx == reference_idx {
                updates.push(FrameMatchUpdate {
                    frame_idx: idx,
                    match_state: MatchState::Reference {
                        anchor_uv: ref_anchor,
                        feature_uv: ref_feature,
                        face_idx: Some(subj_idx),
                    },
                    preview_sharpness: ref_sharpness,
                    expression: Some(ref_face.expression),
                    blink_likely: ref_face.eyes.blink_likely,
                });
                continue;
            }

            let matched = match_subject_frame(
                &ref_stored.image,
                &target.image,
                &ref_stored.faces,
                &target.faces,
                subj_idx,
                anchor_mode,
            );
            if let Some(patch) = matched.aligned_patch {
                self.face_patches.insert((reference_idx, idx), patch);
            }
            updates.push(FrameMatchUpdate {
                frame_idx: idx,
                match_state: matched.state,
                preview_sharpness: matched.sharpness,
                expression: matched.expression,
                blink_likely: matched.blink_likely,
            });
        }

        updates
    }

    fn compute_detail_tracks(
        &mut self,
        reference_idx: usize,
        ref_uv: [f32; 2],
        half_extent_uv: [f32; 2],
    ) -> Vec<FrameMatchUpdate> {
        let mut updates = Vec::with_capacity(self.stored.len());
        let Some(ref_stored) = self.stored.get(reference_idx).and_then(Option::as_ref) else {
            return updates;
        };

        let ref_box = [
            (ref_uv[0] - half_extent_uv[0]).clamp(0.0, 0.98),
            (ref_uv[1] - half_extent_uv[1]).clamp(0.0, 0.98),
            (ref_uv[0] + half_extent_uv[0]).clamp(0.02, 1.0),
            (ref_uv[1] + half_extent_uv[1]).clamp(0.02, 1.0),
        ];
        let ref_sharp = detail_sharpness(&ref_stored.image, ref_box);

        for (idx, slot) in self.stored.iter().enumerate() {
            if self.cancel.load(Ordering::Acquire) {
                break;
            }
            let Some(target) = slot.as_ref() else {
                continue;
            };
            if idx == reference_idx {
                updates.push(FrameMatchUpdate {
                    frame_idx: idx,
                    match_state: MatchState::Reference {
                        anchor_uv: ref_uv,
                        feature_uv: [half_extent_uv[0] * 2.0, half_extent_uv[1] * 2.0],
                        face_idx: None,
                    },
                    preview_sharpness: ref_sharp,
                    expression: None,
                    blink_likely: false,
                });
                continue;
            }

            // Collect optional face-registration prior seeds so details on a moving face
            // track effortlessly even across large head motion.
            let mut priors = Vec::new();
            if let Some(patch) = self.face_patches.get(&(reference_idx, idx)) {
                let mapped = patch.map(ref_uv);
                if (0.0..=1.0).contains(&mapped[0]) && (0.0..=1.0).contains(&mapped[1]) {
                    priors.push(mapped);
                }
            } else if ref_stored.faces.len() == 1
                && target.faces.len() == 1
                && let Some(patch) = verified_face_patch(
                    &ref_stored.image,
                    &target.image,
                    ref_stored.faces[0].detected.box_uv,
                    target.faces[0].detected.box_uv,
                )
            {
                let mapped = patch.map(ref_uv);
                if (0.0..=1.0).contains(&mapped[0]) && (0.0..=1.0).contains(&mapped[1]) {
                    priors.push(mapped);
                }
            }

            let tracked = track_detail_patch(
                &ref_stored.image,
                &target.image,
                ref_uv,
                half_extent_uv,
                &priors,
                &self.cancel,
            );
            updates.push(FrameMatchUpdate {
                frame_idx: idx,
                match_state: tracked.state,
                preview_sharpness: tracked.sharpness,
                expression: None,
                blink_likely: false,
            });
        }
        updates
    }
}
