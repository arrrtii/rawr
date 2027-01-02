//! Bounded, cancellable background workers for sensor dust scanning and saved-map
//! compatibility checking.

use super::super::types::ActiveWorkerGuard;
use super::apply::{PhotoSnapshot, PreparedPhoto, display_name, prepare_photo_sidecar};
use super::consensus::{ConsensusResult, ScanDiagnosis, aggregate_sensor_defects};
use super::detect::{DetectError, FrameAnalysis, analyze_decoded_frame};
use super::model::{ScanOptions, SensorFingerprint, SensorPreviewImage, normalize_camera_key};
use crate::i18n::tr;
use egui::Context;
use rawr_core::EditRecipe;
use rawr_decode::{DecodeChain, DecodedImage, extract_quick_exif};
use rawr_optics::{LensDatabase, OpticsResolution};
use rawr_platform::ai_cache::canonicalize_media_identity;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};

/// Upper bound on photos fully pixel-analyzed in a single dust scan run.
pub(super) const MAX_SCAN_PHOTOS: usize = 64;
/// Upper bound on target photos prepared in a single saved-map check/apply batch.
pub(super) const MAX_APPLY_PHOTOS: usize = 256;

/// Input candidate queued from the Library selection.
pub(super) struct PhotoCandidate {
    pub path: PathBuf,
    pub camera_hint: Option<String>,
    pub is_active: bool,
    pub in_memory: Option<Arc<DecodedImage>>,
}

#[derive(Debug, Clone)]
pub(super) struct JobProgress {
    pub done: usize,
    pub total: usize,
    pub current_name: String,
}

#[derive(Debug, Clone)]
pub(super) struct ScanOutcome {
    pub sensor: SensorFingerprint,
    pub consensus: ConsensusResult,
    pub preview: Option<SensorPreviewImage>,
    pub prepared_photos: Vec<PreparedPhoto>,
    pub analyzed_count: usize,
    pub skipped_incompatible: usize,
    pub failed_decode: usize,
    pub skipped_duplicates: usize,
    pub sampled_from_total: Option<(usize, usize)>,
}

pub(super) enum ScanMsg {
    Progress {
        job_id: u64,
        progress: JobProgress,
    },
    Done {
        job_id: u64,
        result: Result<Box<ScanOutcome>, String>,
    },
    Cancelled {
        job_id: u64,
    },
}

pub(super) struct PendingScanJob {
    pub job_id: u64,
    pub scope_session_id: u64,
    pub cancel: Arc<AtomicBool>,
    pub rx: mpsc::Receiver<ScanMsg>,
    pub progress: JobProgress,
}

impl Drop for PendingScanJob {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

pub(super) struct ScanSpec {
    pub job_id: u64,
    pub scope_session_id: u64,
    pub candidates: Vec<PhotoCandidate>,
    pub options: ScanOptions,
    pub lens_db: Arc<LensDatabase>,
}

#[derive(Debug, Clone)]
pub(super) struct CheckOutcome {
    pub map_id: String,
    pub preview: Option<SensorPreviewImage>,
    pub prepared_photos: Vec<PreparedPhoto>,
    pub skipped_duplicates: usize,
    pub sampled_from_total: Option<(usize, usize)>,
}

pub(super) enum CheckMsg {
    Progress {
        job_id: u64,
        progress: JobProgress,
    },
    Done {
        job_id: u64,
        result: Result<Box<CheckOutcome>, String>,
    },
    Cancelled {
        job_id: u64,
    },
}

pub(super) struct PendingCheckJob {
    pub job_id: u64,
    pub scope_session_id: u64,
    pub map_id: String,
    pub cancel: Arc<AtomicBool>,
    pub rx: mpsc::Receiver<CheckMsg>,
    pub progress: JobProgress,
}

impl Drop for PendingCheckJob {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

pub(super) struct CheckSpec {
    pub job_id: u64,
    pub scope_session_id: u64,
    pub map_id: String,
    pub expected_sensor: SensorFingerprint,
    pub candidates: Vec<PhotoCandidate>,
    pub lens_db: Arc<LensDatabase>,
}

pub(super) struct BoundedSelection {
    pub items: Vec<PhotoCandidate>,
    pub skipped_duplicates: usize,
    pub sampled_from_total: Option<(usize, usize)>,
}

/// Deduplicates canonical media paths and bounds selection length with even stride sampling.
pub(super) fn dedup_and_bound(
    candidates: Vec<PhotoCandidate>,
    max_items: usize,
) -> BoundedSelection {
    let mut seen = HashSet::with_capacity(candidates.len());
    let mut unique = Vec::with_capacity(candidates.len());
    let mut skipped_duplicates = 0usize;
    for cand in candidates {
        let id = canonicalize_media_identity(&cand.path);
        if seen.insert(id) {
            unique.push(cand);
        } else {
            skipped_duplicates += 1;
        }
    }
    let total_unique = unique.len();
    if total_unique <= max_items {
        return BoundedSelection {
            items: unique,
            skipped_duplicates,
            sampled_from_total: None,
        };
    }
    let mut sampled = Vec::with_capacity(max_items);
    let mut next_idx = 0usize;
    for (i, item) in unique.into_iter().enumerate() {
        let target_idx = next_idx * total_unique / max_items;
        if i == target_idx && sampled.len() < max_items {
            sampled.push(item);
            next_idx += 1;
        }
    }
    let kept = sampled.len();
    BoundedSelection {
        items: sampled,
        skipped_duplicates,
        sampled_from_total: Some((kept, total_unique)),
    }
}

pub(super) fn spawn_scan_worker(
    spec: ScanSpec,
    active_workers: &Arc<AtomicUsize>,
    ctx: &Context,
) -> Result<PendingScanJob, String> {
    let initial_total = spec.candidates.len().min(MAX_SCAN_PHOTOS);
    let job_id = spec.job_id;
    let scope_session_id = spec.scope_session_id;
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_bg = Arc::clone(&cancel);
    let (tx, rx) = mpsc::channel();
    let guard = ActiveWorkerGuard::acquire(active_workers);
    let ctx_bg = ctx.clone();

    std::thread::Builder::new()
        .name("rawr-sensor-dust-scan".to_owned())
        .spawn(move || {
            let _guard = guard;
            run_scan_job(spec, &cancel_bg, &tx, &ctx_bg);
        })
        .map_err(|e| tr_format!("Could not start sensor dust scan thread: {0}", e))?;

    Ok(PendingScanJob {
        job_id,
        scope_session_id,
        cancel,
        rx,
        progress: JobProgress {
            done: 0,
            total: initial_total,
            current_name: String::new(),
        },
    })
}

fn run_scan_job(spec: ScanSpec, cancel: &AtomicBool, tx: &mpsc::Sender<ScanMsg>, ctx: &Context) {
    let job_id = spec.job_id;
    let bounded = dedup_and_bound(spec.candidates, MAX_SCAN_PHOTOS);
    let total = bounded.items.len();
    if total < 2 {
        let _ = tx.send(ScanMsg::Done {
            job_id,
            result: Err(tr(
                "Select at least 2 diverse photos from the same camera to scan for sensor dust.",
            )
            .to_owned()),
        });
        ctx.request_repaint();
        return;
    }

    struct ScannedEntry {
        path: PathBuf,
        display_name: String,
        is_active: bool,
        sensor: SensorFingerprint,
        analysis: FrameAnalysis,
        snapshot: Option<PhotoSnapshot>,
        sidecar_error: Option<String>,
        recipe: Option<EditRecipe>,
        optics: Option<OpticsResolution>,
    }

    let decode_chain = DecodeChain::new();
    let mut scanned: Vec<ScannedEntry> = Vec::with_capacity(total);
    let mut failed_photos: Vec<PreparedPhoto> = Vec::new();
    let mut failed_decode = 0usize;

    for (idx, cand) in bounded.items.into_iter().enumerate() {
        if cancel.load(Ordering::Acquire) {
            let _ = tx.send(ScanMsg::Cancelled { job_id });
            ctx.request_repaint();
            return;
        }
        let name = display_name(&cand.path);
        if tx
            .send(ScanMsg::Progress {
                job_id,
                progress: JobProgress {
                    done: idx,
                    total,
                    current_name: name.clone(),
                },
            })
            .is_err()
        {
            return;
        }
        ctx.request_repaint();

        let decoded = match decode_candidate(&cand, &decode_chain) {
            Ok(img) => img,
            Err(err) => {
                failed_decode += 1;
                failed_photos.push(PreparedPhoto {
                    path: cand.path,
                    display_name: name,
                    sensor: None,
                    snapshot: None,
                    compatibility_error: Some(err),
                    sidecar_error: None,
                    recipe: None,
                    optics: None,
                    selected: false,
                });
                continue;
            }
        };

        let sensor =
            SensorFingerprint::from_metadata(&decoded.metadata, cand.camera_hint.as_deref());
        // Always retain preview transiently; we discard non-representative previews right after grouping.
        let analysis =
            match analyze_decoded_frame(&decoded, name.clone(), spec.options, true, cancel) {
                Ok(a) => a,
                Err(DetectError::Cancelled) => {
                    let _ = tx.send(ScanMsg::Cancelled { job_id });
                    ctx.request_repaint();
                    return;
                }
                Err(DetectError::InvalidImage) => {
                    failed_decode += 1;
                    failed_photos.push(PreparedPhoto {
                        path: cand.path,
                        display_name: name,
                        sensor: Some(sensor),
                        snapshot: None,
                        compatibility_error: Some(
                            tr("Decoded image is empty or too small.").to_owned(),
                        ),
                        sidecar_error: None,
                        recipe: None,
                        optics: None,
                        selected: false,
                    });
                    continue;
                }
            };

        let (snapshot, sidecar_error, recipe, optics) =
            prepare_photo_sidecar(&cand.path, &decoded, &spec.lens_db);
        // Drop full-res `decoded` immediately before moving to the next photo to bound RAM.
        drop(decoded);

        scanned.push(ScannedEntry {
            path: cand.path,
            display_name: name,
            is_active: cand.is_active,
            sensor,
            analysis,
            snapshot,
            sidecar_error,
            recipe,
            optics,
        });
    }

    if cancel.load(Ordering::Acquire) {
        let _ = tx.send(ScanMsg::Cancelled { job_id });
        ctx.request_repaint();
        return;
    }
    if scanned.is_empty() {
        let _ = tx.send(ScanMsg::Done {
            job_id,
            result: Err(tr("No readable photos could be decoded from the selection.").to_owned()),
        });
        ctx.request_repaint();
        return;
    }

    // Group by exact `(camera_key, sensor_width, sensor_height, orientation)` so mixed bodies,
    // crop modes, or orientations never cross-contaminate sensor coordinates.
    let mut group_counts: HashMap<(String, u32, u32, u8), (usize, bool)> = HashMap::new();
    for entry in &scanned {
        let slot = group_counts
            .entry(entry.sensor.group_key())
            .or_insert((0, false));
        slot.0 += 1;
        slot.1 |= entry.is_active;
    }
    let winning_key = group_counts
        .into_iter()
        .max_by(|a, b| a.1.0.cmp(&b.1.0).then_with(|| a.1.1.cmp(&b.1.1)))
        .map(|(k, _)| k);

    let Some(winning_key) = winning_key else {
        let _ = tx.send(ScanMsg::Done {
            job_id,
            result: Err(tr("Could not determine a primary camera sensor group.").to_owned()),
        });
        ctx.request_repaint();
        return;
    };

    let Some(winning_sensor) = scanned
        .iter()
        .find(|e| e.sensor.group_key() == winning_key)
        .map(|e| e.sensor.clone())
    else {
        return;
    };

    let mut compatible_frames: Vec<FrameAnalysis> = Vec::new();
    let mut best_preview: Option<(f32, SensorPreviewImage)> = None;
    let mut prepared_photos: Vec<PreparedPhoto> =
        Vec::with_capacity(scanned.len() + failed_photos.len());
    let mut skipped_incompatible = 0usize;

    for mut entry in scanned {
        match winning_sensor.check_compatible(&entry.sensor) {
            Ok(()) => {
                if let Some(prev) = entry.analysis.preview.take() {
                    let score = entry.analysis.smooth_sky_score
                        + (entry.analysis.candidates.len().min(12) as f32) * 0.04;
                    if best_preview
                        .as_ref()
                        .is_none_or(|(best_s, _)| score > *best_s)
                    {
                        best_preview = Some((score, prev));
                    }
                }
                compatible_frames.push(entry.analysis);
                let ok_sidecar = entry.sidecar_error.is_none();
                prepared_photos.push(PreparedPhoto {
                    path: entry.path,
                    display_name: entry.display_name,
                    sensor: Some(entry.sensor),
                    snapshot: entry.snapshot,
                    compatibility_error: None,
                    sidecar_error: entry.sidecar_error,
                    recipe: entry.recipe,
                    optics: entry.optics,
                    selected: ok_sidecar,
                });
            }
            Err(issue) => {
                skipped_incompatible += 1;
                prepared_photos.push(PreparedPhoto {
                    path: entry.path,
                    display_name: entry.display_name,
                    sensor: Some(entry.sensor),
                    snapshot: None,
                    compatibility_error: Some(issue.description()),
                    sidecar_error: entry.sidecar_error,
                    recipe: None,
                    optics: None,
                    selected: false,
                });
            }
        }
    }
    prepared_photos.extend(failed_photos);

    let analyzed_count = compatible_frames.len();
    let consensus = aggregate_sensor_defects(&compatible_frames, spec.options);
    if matches!(
        consensus.diagnosis,
        ScanDiagnosis::InsufficientPhotos | ScanDiagnosis::InsufficientSceneDiversity { .. }
    ) {
        for p in &mut prepared_photos {
            p.selected = false;
        }
    }

    let outcome = ScanOutcome {
        sensor: winning_sensor,
        consensus,
        preview: best_preview.map(|(_, p)| p),
        prepared_photos,
        analyzed_count,
        skipped_incompatible,
        failed_decode,
        skipped_duplicates: bounded.skipped_duplicates,
        sampled_from_total: bounded.sampled_from_total,
    };

    let _ = tx.send(ScanMsg::Done {
        job_id,
        result: Ok(Box::new(outcome)),
    });
    ctx.request_repaint();
}

pub(super) fn spawn_check_worker(
    spec: CheckSpec,
    active_workers: &Arc<AtomicUsize>,
    ctx: &Context,
) -> Result<PendingCheckJob, String> {
    let initial_total = spec.candidates.len().min(MAX_APPLY_PHOTOS);
    let job_id = spec.job_id;
    let scope_session_id = spec.scope_session_id;
    let map_id = spec.map_id.clone();
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_bg = Arc::clone(&cancel);
    let (tx, rx) = mpsc::channel();
    let guard = ActiveWorkerGuard::acquire(active_workers);
    let ctx_bg = ctx.clone();

    std::thread::Builder::new()
        .name("rawr-sensor-dust-check".to_owned())
        .spawn(move || {
            let _guard = guard;
            run_check_job(spec, &cancel_bg, &tx, &ctx_bg);
        })
        .map_err(|e| tr_format!("Could not start compatibility check thread: {0}", e))?;

    Ok(PendingCheckJob {
        job_id,
        scope_session_id,
        map_id,
        cancel,
        rx,
        progress: JobProgress {
            done: 0,
            total: initial_total,
            current_name: String::new(),
        },
    })
}

fn run_check_job(spec: CheckSpec, cancel: &AtomicBool, tx: &mpsc::Sender<CheckMsg>, ctx: &Context) {
    let job_id = spec.job_id;
    let bounded = dedup_and_bound(spec.candidates, MAX_APPLY_PHOTOS);
    let total = bounded.items.len();
    let decode_chain = DecodeChain::new();
    let mut prepared_photos = Vec::with_capacity(total);
    let mut preview: Option<SensorPreviewImage> = None;

    for (idx, cand) in bounded.items.into_iter().enumerate() {
        if cancel.load(Ordering::Acquire) {
            let _ = tx.send(CheckMsg::Cancelled { job_id });
            ctx.request_repaint();
            return;
        }
        let name = display_name(&cand.path);
        if tx
            .send(CheckMsg::Progress {
                job_id,
                progress: JobProgress {
                    done: idx,
                    total,
                    current_name: name.clone(),
                },
            })
            .is_err()
        {
            return;
        }
        ctx.request_repaint();

        // Fast-reject obvious camera mismatches via catalog / header EXIF before full decode.
        if !spec.expected_sensor.camera_key.is_empty()
            && cand.in_memory.is_none()
            && let Some(hint) = cand
                .camera_hint
                .clone()
                .or_else(|| extract_quick_exif(&cand.path).camera_model)
        {
            let hint_key = normalize_camera_key(&hint);
            if !hint_key.is_empty() && hint_key != spec.expected_sensor.camera_key {
                prepared_photos.push(PreparedPhoto {
                    path: cand.path,
                    display_name: name,
                    sensor: None,
                    snapshot: None,
                    compatibility_error: Some(tr_format!(
                        "Camera mismatch ({0}; map is for {1})",
                        hint,
                        spec.expected_sensor.camera_label
                    )),
                    sidecar_error: None,
                    recipe: None,
                    optics: None,
                    selected: false,
                });
                continue;
            }
        }

        let decoded = match decode_candidate(&cand, &decode_chain) {
            Ok(img) => img,
            Err(err) => {
                prepared_photos.push(PreparedPhoto {
                    path: cand.path,
                    display_name: name,
                    sensor: None,
                    snapshot: None,
                    compatibility_error: Some(err),
                    sidecar_error: None,
                    recipe: None,
                    optics: None,
                    selected: false,
                });
                continue;
            }
        };

        let sensor =
            SensorFingerprint::from_metadata(&decoded.metadata, cand.camera_hint.as_deref());
        if let Err(issue) = spec.expected_sensor.check_compatible(&sensor) {
            prepared_photos.push(PreparedPhoto {
                path: cand.path,
                display_name: name,
                sensor: Some(sensor),
                snapshot: None,
                compatibility_error: Some(issue.description()),
                sidecar_error: None,
                recipe: None,
                optics: None,
                selected: false,
            });
            continue;
        }

        // Capture one representative sensor preview for zoomed before/after inspection.
        if preview.is_none()
            && let Ok(frame) = analyze_decoded_frame(
                &decoded,
                name.clone(),
                ScanOptions {
                    detect_dust: false,
                    detect_hot_pixels: false,
                    sensitivity: 0.5,
                },
                true,
                cancel,
            )
        {
            preview = frame.preview;
        }

        let (snapshot, sidecar_error, recipe, optics) =
            prepare_photo_sidecar(&cand.path, &decoded, &spec.lens_db);
        let ok_sidecar = sidecar_error.is_none();
        prepared_photos.push(PreparedPhoto {
            path: cand.path,
            display_name: name,
            sensor: Some(sensor),
            snapshot,
            compatibility_error: None,
            sidecar_error,
            recipe,
            optics,
            selected: ok_sidecar,
        });
    }

    if cancel.load(Ordering::Acquire) {
        let _ = tx.send(CheckMsg::Cancelled { job_id });
        ctx.request_repaint();
        return;
    }

    let _ = tx.send(CheckMsg::Done {
        job_id,
        result: Ok(Box::new(CheckOutcome {
            map_id: spec.map_id,
            preview,
            prepared_photos,
            skipped_duplicates: bounded.skipped_duplicates,
            sampled_from_total: bounded.sampled_from_total,
        })),
    });
    ctx.request_repaint();
}

fn decode_candidate(
    cand: &PhotoCandidate,
    chain: &DecodeChain,
) -> Result<Arc<DecodedImage>, String> {
    if let Some(in_mem) = &cand.in_memory {
        return Ok(Arc::clone(in_mem));
    }
    chain
        .decode_path(&cand.path)
        .map(Arc::new)
        .map_err(|e| tr_format!("Could not decode {0}: {1}", display_name(&cand.path), e))
}
