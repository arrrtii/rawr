//! Bounded, cancellable background workers for Personal Editing Intelligence.
//!
//! - `spawn_train_worker`: reads sidecars + decodes base images one-at-a-time (bounded
//!   memory and bounded candidate cap `MAX_TRAINING_PHOTOS`), extracts pre-edit conditions,
//!   and fits a `StyleModel` off the UI thread.
//! - `spawn_analyze_worker`: extracts pre-edit conditions for the active photo (from
//!   in-memory `Arc<DecodedImage>` or disk path) off the UI thread.

use super::super::types::ActiveWorkerGuard;
use super::features::{ExtractError, ImageConditions};
use super::model::{MAX_EXEMPLARS, StyleModel, TrainingExemplar};
use super::recipe_map::{extract_target_vector, has_learnable_edits};
use super::store::ProfileGenre;
use crate::i18n::tr;
use egui::Context;
use rawr_catalog::load_sidecar_checked;
use rawr_core::EditRecipe;
use rawr_decode::{DecodeChain, DecodedImage};
use rawr_platform::ai_cache::canonicalize_media_identity;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};

/// Hard upper bound on photos analyzed in a single training run so CPU/memory stay bounded.
pub(super) const MAX_TRAINING_PHOTOS: usize = 128;
const MAX_REPORTED_FAILURES: usize = 12;

pub(super) struct ActivePhotoSnapshot {
    pub recipe: EditRecipe,
    pub sidecar_error: Option<String>,
    pub decoded: Option<Arc<DecodedImage>>,
}

pub(super) struct TrainingCandidate {
    pub path: PathBuf,
    pub iso_hint: Option<u32>,
    pub camera_hint: Option<String>,
    pub active_snapshot: Option<ActivePhotoSnapshot>,
}

pub(super) enum TrainTarget {
    CreateNew {
        name: String,
        genre: ProfileGenre,
    },
    UpdateExisting {
        profile_id: String,
        existing_exemplars: Vec<TrainingExemplar>,
    },
    RetrainExisting {
        profile_id: String,
    },
}

pub(super) struct TrainSpec {
    pub job_id: u64,
    pub scope_session_id: u64,
    pub target: TrainTarget,
    pub candidates: Vec<TrainingCandidate>,
    pub skip_unedited: bool,
}

#[derive(Debug, Clone)]
pub(super) struct TrainProgress {
    pub done: usize,
    pub total: usize,
    pub learned: usize,
    pub skipped_unedited: usize,
    pub failed: usize,
    pub current_name: String,
}

#[derive(Debug, Clone)]
pub(super) struct TrainOutcome {
    pub model: StyleModel,
    pub learned_this_run: usize,
    pub skipped_unedited: usize,
    pub skipped_duplicates: usize,
    pub failed_items: Vec<(String, String)>,
    pub total_failed: usize,
    pub sampled_from_total: Option<(usize, usize)>,
}

pub(super) enum TrainMsg {
    Progress {
        job_id: u64,
        progress: TrainProgress,
    },
    Done {
        job_id: u64,
        result: Result<Box<TrainOutcome>, String>,
    },
    Cancelled {
        job_id: u64,
    },
}

pub(super) struct PendingTrainJob {
    pub job_id: u64,
    pub scope_session_id: u64,
    pub target_summary: TrainTargetSummary,
    pub cancel: Arc<AtomicBool>,
    pub rx: mpsc::Receiver<TrainMsg>,
    pub progress: TrainProgress,
}

#[derive(Debug, Clone)]
pub(super) enum TrainTargetSummary {
    CreateNew { name: String, genre: ProfileGenre },
    UpdateExisting { profile_id: String },
    RetrainExisting { profile_id: String },
}

impl Drop for PendingTrainJob {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

pub(super) struct AnalyzeSpec {
    pub job_id: u64,
    pub photo_session_id: u64,
    pub target_path: Option<PathBuf>,
    pub decode_path: Option<PathBuf>,
    pub in_memory: Option<Arc<DecodedImage>>,
    pub iso_hint: Option<u32>,
    pub display_name: String,
}

#[derive(Debug, Clone)]
pub(super) struct AnalyzedPhoto {
    pub photo_session_id: u64,
    pub target_path: Option<PathBuf>,
    pub display_name: String,
    pub conditions: ImageConditions,
}

pub(super) enum AnalyzeMsg {
    Done {
        job_id: u64,
        result: Result<AnalyzedPhoto, String>,
    },
    Cancelled {
        job_id: u64,
    },
}

pub(super) struct PendingAnalyzeJob {
    pub job_id: u64,
    pub photo_session_id: u64,
    pub target_path: Option<PathBuf>,
    pub cancel: Arc<AtomicBool>,
    pub rx: mpsc::Receiver<AnalyzeMsg>,
}

impl Drop for PendingAnalyzeJob {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

fn filename(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| path.display().to_string())
}

fn stable_path_hash(path: &Path) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = FNV_OFFSET;
    for byte in path.to_string_lossy().as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

pub(super) struct BoundedCandidates {
    pub items: Vec<(TrainingCandidate, PathBuf)>,
    pub skipped_duplicates: usize,
    pub sampled_from_total: Option<(usize, usize)>,
}

pub(super) fn dedup_and_bound_candidates(candidates: Vec<TrainingCandidate>) -> BoundedCandidates {
    let mut seen = HashSet::with_capacity(candidates.len());
    let mut unique = Vec::with_capacity(candidates.len());
    let mut skipped_duplicates = 0usize;
    for cand in candidates {
        let identity = canonicalize_media_identity(&cand.path);
        if seen.insert(identity.clone()) {
            unique.push((cand, identity));
        } else {
            skipped_duplicates += 1;
        }
    }
    let total_unique = unique.len();
    if total_unique <= MAX_TRAINING_PHOTOS {
        return BoundedCandidates {
            items: unique,
            skipped_duplicates,
            sampled_from_total: None,
        };
    }
    let mut sampled = Vec::with_capacity(MAX_TRAINING_PHOTOS);
    let mut next_idx = 0usize;
    for (i, item) in unique.into_iter().enumerate() {
        let target_idx = next_idx * total_unique / MAX_TRAINING_PHOTOS;
        if i == target_idx && sampled.len() < MAX_TRAINING_PHOTOS {
            sampled.push(item);
            next_idx += 1;
        }
    }
    let kept = sampled.len();
    BoundedCandidates {
        items: sampled,
        skipped_duplicates,
        sampled_from_total: Some((kept, total_unique)),
    }
}

pub(super) fn spawn_train_worker(
    spec: TrainSpec,
    active_workers: &Arc<AtomicUsize>,
    ctx: &Context,
) -> Result<PendingTrainJob, String> {
    let target_summary = match &spec.target {
        TrainTarget::CreateNew { name, genre } => TrainTargetSummary::CreateNew {
            name: name.clone(),
            genre: genre.clone(),
        },
        TrainTarget::UpdateExisting { profile_id, .. } => TrainTargetSummary::UpdateExisting {
            profile_id: profile_id.clone(),
        },
        TrainTarget::RetrainExisting { profile_id } => TrainTargetSummary::RetrainExisting {
            profile_id: profile_id.clone(),
        },
    };
    let initial_total = spec.candidates.len().min(MAX_TRAINING_PHOTOS);
    let (job_id, scope_session_id) = (spec.job_id, spec.scope_session_id);
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_bg = Arc::clone(&cancel);
    let (tx, rx) = mpsc::channel();
    let guard = ActiveWorkerGuard::acquire(active_workers);
    let ctx_bg = ctx.clone();

    std::thread::Builder::new()
        .name("rawr-personal-style-train".into())
        .spawn(move || {
            let _guard = guard;
            run_train_job(spec, &cancel_bg, &tx, &ctx_bg);
        })
        .map_err(|e| tr_format!("Could not start profile learning thread: {0}", e))?;

    Ok(PendingTrainJob {
        job_id,
        scope_session_id,
        target_summary,
        cancel,
        rx,
        progress: TrainProgress {
            done: 0,
            total: initial_total,
            learned: 0,
            skipped_unedited: 0,
            failed: 0,
            current_name: String::new(),
        },
    })
}

fn run_train_job(spec: TrainSpec, cancel: &AtomicBool, tx: &mpsc::Sender<TrainMsg>, ctx: &Context) {
    let BoundedCandidates {
        items: bounded,
        skipped_duplicates,
        sampled_from_total,
    } = dedup_and_bound_candidates(spec.candidates);
    let total = bounded.len();
    let mut learned: Vec<TrainingExemplar> = Vec::with_capacity(total);
    let mut skipped_unedited = 0usize;
    let mut failed_items: Vec<(String, String)> = Vec::new();
    let mut total_failed = 0usize;
    let decode_chain = DecodeChain::new();

    let job_id = spec.job_id;
    for (idx, (cand, identity)) in bounded.into_iter().enumerate() {
        if cancel.load(Ordering::Acquire) {
            let _ = tx.send(TrainMsg::Cancelled { job_id });
            ctx.request_repaint();
            return;
        }
        let name = filename(&cand.path);
        let progress = TrainProgress {
            done: idx,
            total,
            learned: learned.len(),
            skipped_unedited,
            failed: total_failed,
            current_name: name.clone(),
        };
        if tx.send(TrainMsg::Progress { job_id, progress }).is_err() {
            return;
        }
        ctx.request_repaint();

        match process_training_candidate(
            &cand,
            &identity,
            spec.skip_unedited,
            &decode_chain,
            cancel,
        ) {
            Ok(Some(exemplar)) => learned.push(exemplar),
            Ok(None) => skipped_unedited += 1,
            Err(CandidateError::Cancelled) => {
                let _ = tx.send(TrainMsg::Cancelled { job_id });
                ctx.request_repaint();
                return;
            }
            Err(CandidateError::Failed(reason)) => {
                total_failed += 1;
                if failed_items.len() < MAX_REPORTED_FAILURES {
                    failed_items.push((name, reason));
                }
            }
        }
    }

    if cancel.load(Ordering::Acquire) {
        let _ = tx.send(TrainMsg::Cancelled { job_id });
        ctx.request_repaint();
        return;
    }

    let learned_this_run = learned.len();
    let merged = match spec.target {
        TrainTarget::UpdateExisting {
            existing_exemplars, ..
        } => merge_exemplars(existing_exemplars, learned),
        TrainTarget::CreateNew { .. } | TrainTarget::RetrainExisting { .. } => learned,
    };

    let result = StyleModel::fit(merged).map(|model| {
        Box::new(TrainOutcome {
            model,
            learned_this_run,
            skipped_unedited,
            skipped_duplicates,
            failed_items,
            total_failed,
            sampled_from_total,
        })
    });
    let _ = tx.send(TrainMsg::Done { job_id, result });
    ctx.request_repaint();
}

enum CandidateError {
    Cancelled,
    Failed(String),
}

fn process_training_candidate(
    cand: &TrainingCandidate,
    identity: &Path,
    skip_unedited: bool,
    decode_chain: &DecodeChain,
    cancel: &AtomicBool,
) -> Result<Option<TrainingExemplar>, CandidateError> {
    if cancel.load(Ordering::Acquire) {
        return Err(CandidateError::Cancelled);
    }

    let recipe = if let Some(snap) = &cand.active_snapshot {
        if let Some(err) = &snap.sidecar_error {
            return Err(CandidateError::Failed(err.clone()));
        }
        snap.recipe.clone()
    } else {
        let loaded = load_sidecar_checked(&cand.path);
        if let Some(err) = loaded.rawr_json_error {
            return Err(CandidateError::Failed(err.to_string()));
        }
        loaded.doc.active_recipe().clone()
    };

    if skip_unedited && !has_learnable_edits(&recipe) {
        return Ok(None);
    }

    let decoded_arc = if let Some(in_mem) = cand
        .active_snapshot
        .as_ref()
        .and_then(|s| s.decoded.as_ref())
    {
        Arc::clone(in_mem)
    } else {
        if cancel.load(Ordering::Acquire) {
            return Err(CandidateError::Cancelled);
        }
        let img = decode_chain
            .decode_path(&cand.path)
            .map_err(|e| CandidateError::Failed(e.to_string()))?;
        Arc::new(img)
    };

    let conditions = ImageConditions::extract_from_decoded(&decoded_arc, cand.iso_hint, cancel)
        .map_err(|err| match err {
            ExtractError::Cancelled => CandidateError::Cancelled,
            ExtractError::InvalidImage => {
                CandidateError::Failed(tr("Decoded image pixels are empty or invalid.").to_owned())
            }
        })?;

    let camera_model = {
        let model = decoded_arc.metadata.model.trim();
        if !model.is_empty() {
            Some(model.to_owned())
        } else {
            cand.camera_hint.clone()
        }
    };

    Ok(Some(TrainingExemplar {
        source_name: filename(&cand.path),
        source_hash: stable_path_hash(identity),
        features: conditions.values,
        targets: extract_target_vector(&recipe),
        residuals: Vec::new(),
        camera_model,
        camera_profile: recipe.camera_profile,
        tone_mapper: recipe.tone_mapper,
        bw_enabled: recipe.bw.enabled,
    }))
}

fn merge_exemplars(
    mut existing: Vec<TrainingExemplar>,
    incoming: Vec<TrainingExemplar>,
) -> Vec<TrainingExemplar> {
    for next in incoming {
        if let Some(slot) = existing
            .iter_mut()
            .find(|e| e.source_hash == next.source_hash && next.source_hash != 0)
        {
            *slot = next;
        } else {
            existing.push(next);
        }
    }
    if existing.len() > MAX_EXEMPLARS {
        let drop_n = existing.len() - MAX_EXEMPLARS;
        existing.drain(0..drop_n);
    }
    existing
}

pub(super) fn spawn_analyze_worker(
    spec: AnalyzeSpec,
    active_workers: &Arc<AtomicUsize>,
    ctx: &Context,
) -> Result<PendingAnalyzeJob, String> {
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_bg = Arc::clone(&cancel);
    let (tx, rx) = mpsc::channel();
    let guard = ActiveWorkerGuard::acquire(active_workers);
    let ctx_bg = ctx.clone();

    let job_id = spec.job_id;
    let photo_session_id = spec.photo_session_id;
    let target_path = spec.target_path.clone();

    std::thread::Builder::new()
        .name("rawr-personal-style-analyze".into())
        .spawn(move || {
            let _guard = guard;
            run_analyze_job(spec, &cancel_bg, &tx, &ctx_bg);
        })
        .map_err(|e| tr_format!("Could not start photo analysis thread: {0}", e))?;

    Ok(PendingAnalyzeJob {
        job_id,
        photo_session_id,
        target_path,
        cancel,
        rx,
    })
}

fn run_analyze_job(
    spec: AnalyzeSpec,
    cancel: &AtomicBool,
    tx: &mpsc::Sender<AnalyzeMsg>,
    ctx: &Context,
) {
    if cancel.load(Ordering::Acquire) {
        let _ = tx.send(AnalyzeMsg::Cancelled {
            job_id: spec.job_id,
        });
        ctx.request_repaint();
        return;
    }

    let decoded = match spec.in_memory {
        Some(img) => Ok(img),
        None => match &spec.decode_path {
            Some(path) => DecodeChain::new()
                .decode_path(path)
                .map(Arc::new)
                .map_err(|e| tr_format!("Could not decode photo for analysis: {0}", e)),
            None => Err(tr("No decoded image available to analyze.").to_owned()),
        },
    };

    if cancel.load(Ordering::Acquire) {
        let _ = tx.send(AnalyzeMsg::Cancelled {
            job_id: spec.job_id,
        });
        ctx.request_repaint();
        return;
    }

    let result = decoded.and_then(|img| {
        ImageConditions::extract_from_decoded(&img, spec.iso_hint, cancel)
            .map(|conditions| AnalyzedPhoto {
                photo_session_id: spec.photo_session_id,
                target_path: spec.target_path,
                display_name: spec.display_name,
                conditions,
            })
            .map_err(|err| match err {
                ExtractError::Cancelled => tr("Cancelled").to_owned(),
                ExtractError::InvalidImage => {
                    tr("Photo pixel buffer could not be analyzed.").to_owned()
                }
            })
    });

    if cancel.load(Ordering::Acquire) {
        let _ = tx.send(AnalyzeMsg::Cancelled {
            job_id: spec.job_id,
        });
    } else {
        let _ = tx.send(AnalyzeMsg::Done {
            job_id: spec.job_id,
            result,
        });
    }
    ctx.request_repaint();
}
