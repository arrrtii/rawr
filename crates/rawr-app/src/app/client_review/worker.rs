//! Cancellable, stale-safe background workers for Client Review & Approval:
//! - Session store loading (`rawr-client-review-load`)
//! - Gallery rendering & offline HTML export (`rawr-client-review-export`)
//! - Untrusted feedback file validation & SHA-256 asset verification (`rawr-client-review-import`)
//! - Annotated review preview image loading (`rawr-client-review-preview`)

use super::super::decode_gpu::render_developed_photo_rgba8_with_gpu_strict;
use super::super::types::ActiveWorkerGuard;
use super::store::{
    self, FileAssociationStatus, ImportedReviewState, ReviewSession, ReviewedPhotoRecord,
    SESSION_SCHEMA_VERSION, SessionPhotoBinding, StoreLoadReport, now_unix_secs,
};
use crate::i18n::tr;
use egui::{ColorImage, Context};
use rawr_catalog::ThumbnailCache;
use rawr_export::WebGalleryPhoto;
use rawr_export::web_gallery::{
    ClientReviewOptions, ClientReviewPhoto, ReviewDecision, compute_stable_photo_id,
    export_client_review_gallery_checked, format_sha256_hex, load_feedback_file,
    resolve_checked_gallery_asset,
};
use rawr_gpu::HeadlessGpu;
use rawr_optics::LensDatabase;
use rawr_platform::file_sha256_cancellable;
use std::collections::{HashMap, HashSet};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};

const PREVIEW_MAX_EDGE: u32 = 1280;

pub(super) struct PendingLoadJob {
    pub dir: PathBuf,
    pub cancel: Arc<AtomicBool>,
    pub rx: mpsc::Receiver<StoreLoadReport>,
}

impl Drop for PendingLoadJob {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

pub(super) fn spawn_load_sessions(
    dir: PathBuf,
    workers: &Arc<AtomicUsize>,
    ctx: &Context,
) -> Result<PendingLoadJob, String> {
    let (tx, rx) = mpsc::sync_channel(1);
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_bg = Arc::clone(&cancel);
    let dir_bg = dir.clone();
    let ctx_bg = ctx.clone();
    let guard = ActiveWorkerGuard::acquire(workers);

    std::thread::Builder::new()
        .name("rawr-client-review-load".to_owned())
        .spawn(move || {
            let _guard = guard;
            let report = store::load_until(&dir_bg, || cancel_bg.load(Ordering::Acquire));
            if !cancel_bg.load(Ordering::Acquire) && tx.send(report).is_ok() {
                ctx_bg.request_repaint();
            }
        })
        .map_err(|e| tr_format!("Could not start review session loader: {0}", e))?;

    Ok(PendingLoadJob { dir, cancel, rx })
}

// ── Export Gallery Worker ────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub(super) struct ExportTargetEntry {
    pub path: PathBuf,
    pub file_name: String,
    pub title: Option<String>,
    pub caption: Option<String>,
    pub exif_summary: Option<String>,
}

#[derive(Debug, Clone)]
pub(super) struct ExportProgress {
    pub done: usize,
    pub total: usize,
    pub message: String,
}

pub(super) struct ExportJobSpec {
    pub job_id: u64,
    pub options: ClientReviewOptions,
    pub output_dir: PathBuf,
    pub targets: Vec<ExportTargetEntry>,
    pub ai_cache_dir: PathBuf,
    pub lens_db: Arc<LensDatabase>,
    pub open_in_browser: bool,
}

pub(super) struct ExportJobOutcome {
    pub session: ReviewSession,
    pub index_html_path: PathBuf,
    pub open_in_browser: bool,
}

pub(super) enum ExportJobMsg {
    Progress {
        job_id: u64,
        progress: ExportProgress,
    },
    Cancelled {
        job_id: u64,
    },
    Done {
        job_id: u64,
        result: Result<Box<ExportJobOutcome>, String>,
    },
}

pub(super) struct PendingExportJob {
    pub job_id: u64,
    pub cancel: Arc<AtomicBool>,
    pub rx: mpsc::Receiver<ExportJobMsg>,
    pub progress: ExportProgress,
}

impl Drop for PendingExportJob {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

pub(super) fn spawn_export_worker(
    spec: ExportJobSpec,
    workers: &Arc<AtomicUsize>,
    ctx: &Context,
) -> Result<PendingExportJob, String> {
    let total = spec.targets.len();
    let (tx, rx) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_bg = Arc::clone(&cancel);
    let ctx_bg = ctx.clone();
    let guard = ActiveWorkerGuard::acquire(workers);
    let job_id = spec.job_id;

    std::thread::Builder::new()
        .name("rawr-client-review-export".to_owned())
        .spawn(move || {
            let _guard = guard;
            run_export_worker(spec, &cancel_bg, &tx, &ctx_bg);
        })
        .map_err(|e| tr_format!("Could not start client review export worker: {0}", e))?;

    Ok(PendingExportJob {
        job_id,
        cancel,
        rx,
        progress: ExportProgress {
            done: 0,
            total,
            message: tr_format!("Preparing {0} photo(s)...", total),
        },
    })
}

fn run_export_worker(
    spec: ExportJobSpec,
    cancel: &AtomicBool,
    tx: &mpsc::Sender<ExportJobMsg>,
    ctx: &Context,
) {
    let job_id = spec.job_id;
    let total = spec.targets.len();
    let mut gpu_slot: Option<HeadlessGpu> = None;
    let mut protected_sources = Vec::with_capacity(total);
    let mut review_photos = Vec::with_capacity(total);
    let mut source_by_id: HashMap<String, (PathBuf, String)> = HashMap::with_capacity(total);
    let mut seen_ids = HashSet::with_capacity(total);

    for (idx, entry) in spec.targets.into_iter().enumerate() {
        if cancel.load(Ordering::Acquire) {
            let _ = tx.send(ExportJobMsg::Cancelled { job_id });
            ctx.request_repaint();
            return;
        }
        let photo_id = compute_stable_photo_id(&entry.path);
        if !seen_ids.insert(photo_id.clone()) {
            continue;
        }

        let _ = tx.send(ExportJobMsg::Progress {
            job_id,
            progress: ExportProgress {
                done: idx,
                total,
                message: tr_format!(
                    "Rendering photo {0} of {1}: {2}",
                    idx + 1,
                    total,
                    entry.file_name
                ),
            },
        });
        ctx.request_repaint();

        match render_developed_photo_rgba8_with_gpu_strict(
            &mut gpu_slot,
            &entry.path,
            spec.options.gallery.full_max_edge,
            &spec.ai_cache_dir,
            &spec.lens_db,
        ) {
            Ok((width, height, rgba8)) => {
                protected_sources.push(entry.path.clone());
                source_by_id.insert(
                    photo_id.clone(),
                    (entry.path.clone(), entry.file_name.clone()),
                );
                review_photos.push(ClientReviewPhoto {
                    photo_id,
                    photo: WebGalleryPhoto {
                        file_name: entry.file_name,
                        title: entry.title,
                        caption: entry.caption,
                        exif_summary: entry.exif_summary,
                        width,
                        height,
                        rgba8,
                    },
                });
            }
            Err(err) => {
                let _ = tx.send(ExportJobMsg::Done {
                    job_id,
                    result: Err(tr_format!(
                        "Failed to render {0} for Client Review: {1}",
                        entry.file_name,
                        err
                    )),
                });
                ctx.request_repaint();
                return;
            }
        }
    }

    if cancel.load(Ordering::Acquire) {
        let _ = tx.send(ExportJobMsg::Cancelled { job_id });
        ctx.request_repaint();
        return;
    }

    if review_photos.is_empty() {
        let _ = tx.send(ExportJobMsg::Done {
            job_id,
            result: Err(tr("No unique photos were available to export.").to_owned()),
        });
        ctx.request_repaint();
        return;
    }

    let _ = tx.send(ExportJobMsg::Progress {
        job_id,
        progress: ExportProgress {
            done: total,
            total,
            message: tr_format!(
                "Writing offline review gallery ({0} photos)...",
                review_photos.len()
            ),
        },
    });
    ctx.request_repaint();

    let output = match export_client_review_gallery_checked(
        &spec.options,
        &review_photos,
        &spec.output_dir,
        &protected_sources,
        cancel,
    ) {
        Ok(out) => out,
        Err(rawr_export::ExportError::Io(err)) if err.kind() == io::ErrorKind::Interrupted => {
            let _ = tx.send(ExportJobMsg::Cancelled { job_id });
            ctx.request_repaint();
            return;
        }
        Err(err) => {
            let _ = tx.send(ExportJobMsg::Done {
                job_id,
                result: Err(err.to_string()),
            });
            ctx.request_repaint();
            return;
        }
    };

    let now = now_unix_secs();
    let bindings: Vec<SessionPhotoBinding> = output
        .manifest
        .items
        .iter()
        .filter_map(|rec| {
            let (source_path, file_name) = source_by_id.get(&rec.photo_id)?;
            Some(SessionPhotoBinding {
                photo_id: rec.photo_id.clone(),
                index: rec.index,
                source_path: source_path.clone(),
                file_name: file_name.clone(),
                image_rel_path: rec.image_rel_path.clone(),
                thumb_rel_path: rec.thumb_rel_path.clone(),
                image_sha256: rec.image_sha256.clone(),
                thumb_sha256: rec.thumb_sha256.clone(),
                width: rec.width,
                height: rec.height,
            })
        })
        .collect();

    let session = ReviewSession {
        schema_version: SESSION_SCHEMA_VERSION,
        session_id: output.manifest.session_id.clone(),
        round: output.manifest.round,
        gallery_title: if output.manifest.gallery_title.is_empty() {
            tr("Client Review Gallery").to_owned()
        } else {
            output.manifest.gallery_title.clone()
        },
        client_name: output.manifest.client_name.clone(),
        photographer: spec.options.gallery.photographer.trim().to_owned(),
        instructions: spec.options.instructions.trim().to_owned(),
        gallery_dir: spec.output_dir,
        created_unix_secs: if spec.options.created_unix_secs > 0 {
            spec.options.created_unix_secs
        } else {
            now
        },
        updated_unix_secs: now,
        photos: bindings,
        feedback: None,
        created_album_id: None,
        created_collection_name: None,
    };

    let _ = tx.send(ExportJobMsg::Done {
        job_id,
        result: Ok(Box::new(ExportJobOutcome {
            session,
            index_html_path: output.index_html_path,
            open_in_browser: spec.open_in_browser,
        })),
    });
    ctx.request_repaint();
}

// ── Feedback Import & Verification Worker ────────────────────────────────────

pub(super) struct ImportJobSpec {
    pub job_id: u64,
    pub feedback_path: PathBuf,
    pub sessions: Vec<ReviewSession>,
}

pub(super) struct FeedbackImportOutcome {
    pub session_id: String,
    pub imported: ImportedReviewState,
}

pub(super) enum ImportJobMsg {
    Cancelled {
        job_id: u64,
    },
    Done {
        job_id: u64,
        result: Result<Box<FeedbackImportOutcome>, String>,
    },
}

pub(super) struct PendingImportJob {
    pub job_id: u64,
    pub cancel: Arc<AtomicBool>,
    pub rx: mpsc::Receiver<ImportJobMsg>,
}

impl Drop for PendingImportJob {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

pub(super) fn spawn_import_worker(
    spec: ImportJobSpec,
    workers: &Arc<AtomicUsize>,
    ctx: &Context,
) -> Result<PendingImportJob, String> {
    let (tx, rx) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_bg = Arc::clone(&cancel);
    let ctx_bg = ctx.clone();
    let guard = ActiveWorkerGuard::acquire(workers);
    let job_id = spec.job_id;

    std::thread::Builder::new()
        .name("rawr-client-review-import".to_owned())
        .spawn(move || {
            let _guard = guard;
            let msg = match verify_feedback_file(&spec.feedback_path, &spec.sessions, &cancel_bg) {
                Ok(Some(outcome)) => ImportJobMsg::Done {
                    job_id,
                    result: Ok(Box::new(outcome)),
                },
                Ok(None) => ImportJobMsg::Cancelled { job_id },
                Err(err) => ImportJobMsg::Done {
                    job_id,
                    result: Err(err),
                },
            };
            let _ = tx.send(msg);
            ctx_bg.request_repaint();
        })
        .map_err(|e| tr_format!("Could not start feedback import worker: {0}", e))?;

    Ok(PendingImportJob { job_id, cancel, rx })
}

/// Validates an untrusted feedback JSON file and verifies every photo entry against the
/// matching trusted local [`ReviewSession`] and actual exported gallery files on disk.
pub(super) fn verify_feedback_file(
    feedback_path: &Path,
    sessions: &[ReviewSession],
    cancel: &AtomicBool,
) -> Result<Option<FeedbackImportOutcome>, String> {
    if cancel.load(Ordering::Acquire) {
        return Ok(None);
    }
    let feedback = load_feedback_file(feedback_path).map_err(|e| e.to_string())?;
    if cancel.load(Ordering::Acquire) {
        return Ok(None);
    }

    let Some(session) = sessions
        .iter()
        .find(|s| s.session_id.eq_ignore_ascii_case(&feedback.session_id))
    else {
        return Err(tr_format!(
            "No saved Client Review session matches ID \"{0}\". Import is only allowed for galleries exported by RAWr.",
            feedback.session_id
        ));
    };

    if session.round != feedback.round {
        return Err(tr_format!(
            "This feedback is for round {0}. The saved gallery is round {1}.",
            feedback.round,
            session.round
        ));
    }
    let binding_by_id: HashMap<&str, &SessionPhotoBinding> = session
        .photos
        .iter()
        .map(|b| (b.photo_id.as_str(), b))
        .collect();
    let prev_by_id: HashMap<&str, &ReviewedPhotoRecord> = session
        .feedback
        .as_ref()
        .map(|fb| fb.photos.iter().map(|r| (r.photo_id.as_str(), r)).collect())
        .unwrap_or_default();

    let mut reviewed_photos = Vec::with_capacity(feedback.photos.len());
    let mut unmatched_photo_ids = Vec::new();
    let mut verified_on_disk_count = 0usize;
    let mut offline_manifest_count = 0usize;
    let mut modified_on_disk_count = 0usize;
    let mut rejected_mismatch_count = 0usize;

    for item in feedback.photos {
        if cancel.load(Ordering::Acquire) {
            return Ok(None);
        }
        let Some(&binding) = binding_by_id.get(item.photo_id.as_str()) else {
            unmatched_photo_ids.push(item.photo_id);
            continue;
        };

        let rel_matches = item.image_rel_path == binding.image_rel_path;
        let sha_matches = item
            .image_sha256
            .eq_ignore_ascii_case(&binding.image_sha256);

        let (association, association_note) = if !rel_matches || !sha_matches {
            rejected_mismatch_count += 1;
            let detail = if !rel_matches {
                tr_format!(
                    "Feedback referenced \"{0}\" instead of exported \"{1}\".",
                    item.image_rel_path,
                    binding.image_rel_path
                )
            } else {
                tr("Feedback file digest did not match the exported JPEG digest.").to_owned()
            };
            (FileAssociationStatus::RejectedMismatch, Some(detail))
        } else {
            match check_exported_file_on_disk(&session.gallery_dir, binding, cancel) {
                DiskAssetCheck::Cancelled => return Ok(None),
                DiskAssetCheck::Verified => {
                    verified_on_disk_count += 1;
                    (FileAssociationStatus::VerifiedOnDisk, None)
                }
                DiskAssetCheck::Offline => {
                    offline_manifest_count += 1;
                    (
                        FileAssociationStatus::VerifiedManifestGalleryOffline,
                        Some(
                            tr("Exported gallery folder is offline; verified using recorded SHA-256.")
                                .to_owned(),
                        ),
                    )
                }
                DiskAssetCheck::Modified(reason) => {
                    modified_on_disk_count += 1;
                    (
                        FileAssociationStatus::ExportedFileModifiedOnDisk,
                        Some(reason),
                    )
                }
            }
        };

        // Preserve any prior photographer resolution flags & notes for matching annotation IDs.
        let (resolved_annotations, photographer_note) = if let Some(prev) =
            prev_by_id.get(binding.photo_id.as_str())
        {
            let valid_ids: HashSet<&str> = item.annotations.iter().map(|a| a.id.as_str()).collect();
            let kept_resolved: HashSet<String> = prev
                .resolved_annotations
                .iter()
                .filter(|id| valid_ids.contains(id.as_str()))
                .cloned()
                .collect();
            (kept_resolved, prev.photographer_note.clone())
        } else {
            (HashSet::new(), String::new())
        };

        // Defense-in-depth: tampered/mismatched items are never accepted as approved/favorite.
        let (favorite, decision) = if association == FileAssociationStatus::RejectedMismatch {
            (false, ReviewDecision::Pending)
        } else {
            (item.favorite, item.decision)
        };

        reviewed_photos.push(ReviewedPhotoRecord {
            photo_id: binding.photo_id.clone(),
            favorite,
            decision,
            comment: item.comment,
            annotations: item.annotations,
            association,
            association_note,
            resolved_annotations,
            photographer_note,
        });
    }

    let source_file_name = feedback_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("feedback.json")
        .to_owned();

    Ok(Some(FeedbackImportOutcome {
        session_id: session.session_id.clone(),
        imported: ImportedReviewState {
            imported_unix_secs: now_unix_secs(),
            feedback_round: feedback.round,
            reviewer_name: feedback.reviewer_name,
            submitted_unix_secs: feedback.submitted_unix_secs,
            general_notes: feedback.general_notes,
            source_file_name,
            photos: reviewed_photos,
            unmatched_photo_ids,
            verified_on_disk_count,
            offline_manifest_count,
            modified_on_disk_count,
            rejected_mismatch_count,
        },
    }))
}

enum DiskAssetCheck {
    Verified,
    Offline,
    Modified(String),
    Cancelled,
}

fn check_exported_file_on_disk(
    gallery_dir: &Path,
    binding: &SessionPhotoBinding,
    cancel: &AtomicBool,
) -> DiskAssetCheck {
    let asset_path = match resolve_checked_gallery_asset(gallery_dir, &binding.image_rel_path) {
        Ok(path) => path,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return DiskAssetCheck::Offline,
        Err(err) => {
            return DiskAssetCheck::Modified(tr_format!(
                "Exported gallery asset failed safety check: {0}",
                err
            ));
        }
    };
    match file_sha256_cancellable(&asset_path, cancel) {
        Ok(None) => DiskAssetCheck::Cancelled,
        Ok(Some(digest)) => {
            let actual_hex = format_sha256_hex(&digest);
            if actual_hex.eq_ignore_ascii_case(&binding.image_sha256) {
                DiskAssetCheck::Verified
            } else {
                DiskAssetCheck::Modified(
                    tr("Exported JPEG on disk no longer matches the original exported SHA-256.")
                        .to_owned(),
                )
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => DiskAssetCheck::Offline,
        Err(err) => DiskAssetCheck::Modified(tr_format!(
            "Could not verify exported JPEG on disk: {0}",
            err
        )),
    }
}

// ── Annotated Photo Preview Loader ───────────────────────────────────────────

pub(super) struct PreviewResult {
    pub job_id: u64,
    pub session_id: String,
    pub photo_id: String,
    pub image: Result<ColorImage, String>,
}

pub(super) struct PendingPreviewJob {
    pub job_id: u64,
    pub session_id: String,
    pub photo_id: String,
    pub cancel: Arc<AtomicBool>,
    pub rx: mpsc::Receiver<PreviewResult>,
}

impl Drop for PendingPreviewJob {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

pub(super) struct PreviewJobSpec {
    pub job_id: u64,
    pub session_id: String,
    pub gallery_dir: PathBuf,
    pub binding: SessionPhotoBinding,
    pub thumb_cache: ThumbnailCache,
}

pub(super) fn spawn_preview_loader(
    spec: PreviewJobSpec,
    workers: &Arc<AtomicUsize>,
    ctx: &Context,
) -> Result<PendingPreviewJob, String> {
    let (tx, rx) = mpsc::sync_channel(1);
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_bg = Arc::clone(&cancel);
    let ctx_bg = ctx.clone();
    let guard = ActiveWorkerGuard::acquire(workers);
    let job_id = spec.job_id;
    let session_id = spec.session_id.clone();
    let photo_id = spec.binding.photo_id.clone();

    std::thread::Builder::new()
        .name("rawr-client-review-preview".to_owned())
        .spawn(move || {
            let _guard = guard;
            if cancel_bg.load(Ordering::Acquire) {
                return;
            }
            let image = load_verified_preview_image(
                &spec.gallery_dir,
                &spec.binding,
                &spec.thumb_cache,
                &cancel_bg,
            );
            if !cancel_bg.load(Ordering::Acquire)
                && tx
                    .send(PreviewResult {
                        job_id: spec.job_id,
                        session_id: spec.session_id,
                        photo_id: spec.binding.photo_id,
                        image,
                    })
                    .is_ok()
            {
                ctx_bg.request_repaint();
            }
        })
        .map_err(|e| tr_format!("Could not start preview loader: {0}", e))?;

    Ok(PendingPreviewJob {
        job_id,
        session_id,
        photo_id,
        cancel,
        rx,
    })
}

fn load_verified_preview_image(
    gallery_dir: &Path,
    binding: &SessionPhotoBinding,
    thumb_cache: &ThumbnailCache,
    cancel: &AtomicBool,
) -> Result<ColorImage, String> {
    // Prefer the verified exported gallery JPEG so annotations align 1:1 with the exported crop.
    // Read once into a bounded buffer and hash the exact in-memory bytes decoded (no TOCTOU).
    const MAX_PREVIEW_ASSET_BYTES: u64 = 64 * 1024 * 1024;
    if let Ok(asset_path) = resolve_checked_gallery_asset(gallery_dir, &binding.image_rel_path)
        && let Ok(file) = std::fs::File::open(&asset_path)
    {
        use std::io::Read as _;
        let mut bytes = Vec::new();
        if file
            .take(MAX_PREVIEW_ASSET_BYTES + 1)
            .read_to_end(&mut bytes)
            .is_ok()
            && !cancel.load(Ordering::Acquire)
            && bytes.len() as u64 <= MAX_PREVIEW_ASSET_BYTES
            && format_sha256_hex(&hmac_sha256::Hash::hash(&bytes))
                .eq_ignore_ascii_case(&binding.image_sha256)
            && let Ok(dyn_img) = image::load_from_memory(&bytes)
        {
            let resized = if dyn_img.width().max(dyn_img.height()) > PREVIEW_MAX_EDGE {
                dyn_img.thumbnail(PREVIEW_MAX_EDGE, PREVIEW_MAX_EDGE)
            } else {
                dyn_img
            };
            let rgba = resized.to_rgba8();
            return Ok(ColorImage::from_rgba_unmultiplied(
                [rgba.width() as usize, rgba.height() as usize],
                rgba.as_raw(),
            ));
        }
    }

    if cancel.load(Ordering::Acquire) {
        return Err(tr("Preview load cancelled.").to_owned());
    }

    // Fallback to catalog thumbnail cache for the trusted local original photograph.
    if let Some(thumb) = thumb_cache.get_or_generate(&binding.source_path, PREVIEW_MAX_EDGE) {
        return Ok(ColorImage::from_rgba_unmultiplied(
            [thumb.width as usize, thumb.height as usize],
            &thumb.rgba,
        ));
    }

    Err(tr("Preview unavailable (exported gallery and original photo are offline).").to_owned())
}
