use super::RawrApp;
use super::color_proof::{
    decoded_image_to_rgba16_srgb, merge_inpainted_srgb_into_pre_develop_decoded,
    rasterize_remove_strokes_in_source_space_r8,
};
use super::decode_gpu::{load_active_ai_decoded_for_sidecar_checked, save_ai_layer_cache_to_dir};
use super::types::{
    ActiveWorkerGuard, AiJobMsg, AiJobResult, BatchDenoiseMsg, BatchDenoiseSummary, PendingAiJob,
    PendingBatchDenoise, PendingMergeJob,
};
use crate::i18n::tr;
use crate::theme;
use egui::{Align, Align2, Color32, Context, Layout, RichText, Stroke, Vec2};
use rawr_ai::{AiError, ModelManager};
use rawr_catalog::load_sidecar_checked;
use rawr_core::SidecarDocument;
use rawr_decode::{DecodeChain, DecodedImage, DecodedPixels, RAW_EXTENSIONS, STANDARD_EXTENSIONS};
use rawr_export::write_linear_dng_from_linear_rec2020_f16;
use rawr_merge::{FocusStackOptions, HdrMergeOptions, PanoramaOptions};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};

/// Resolves the authoritative full-resolution pre-Develop source (`LinearRec2020F16` +
/// matching pre-Develop `RGBA16` sRGB) off the UI thread for persistent AI removal layers.
///
/// Never consumes downscaled GPU viewport readbacks or developed pixels, preventing both
/// proxy resolution loss under `AutoProxy` and double-development when the `.rawrai` cache
/// is rendered back through the Develop pipeline.
fn prepare_full_res_pre_develop_removal_source(
    target_path: Option<&Path>,
    in_memory_decoded: Option<Arc<DecodedImage>>,
    sidecar: &SidecarDocument,
    ai_cache_dir: &Path,
) -> Result<(DecodedImage, Vec<u16>), String> {
    let raw_source: DecodedImage = if let Some(path) = target_path {
        match load_active_ai_decoded_for_sidecar_checked(sidecar, path, ai_cache_dir)? {
            Some(ai_img) => ai_img,
            None => {
                if !path.is_file() {
                    return Err(tr_format!(
                        "Original photo {0} is offline or missing; reconnect the master file before running AI removal.",
                        path.display()
                    ));
                }
                DecodeChain::new().decode_path(path).map_err(|e| {
                    tr_format!(
                        "Could not decode full-resolution master {0} for AI removal: {1}",
                        path.display(),
                        e
                    )
                })?
            }
        }
    } else if let Some(mem) = in_memory_decoded {
        Arc::unwrap_or_clone(mem)
    } else {
        return Err(tr("No full-resolution photo available for AI removal.").to_owned());
    };

    let linear_source = match raw_source.pixels {
        DecodedPixels::LinearRec2020F16 { .. } => raw_source,
        DecodedPixels::RawMosaic { .. } => rawr_ai::denoise_decoded_image(&raw_source, 0.0),
    };
    let (w, h, pre_develop_srgb) = decoded_image_to_rgba16_srgb(&linear_source)
        .ok_or_else(|| tr("Failed to convert full-resolution source for AI removal.").to_owned())?;
    if w != linear_source.width || h != linear_source.height {
        return Err(tr("Prepared AI removal image dimensions do not match source.").to_owned());
    }
    Ok((linear_source, pre_develop_srgb))
}

/// Computes an aspect-matched mask resolution up to `1536` px on the longest edge so
/// object-removal brushstrokes remain crisp on 24MP–60MP camera RAWs while staying fast.
fn compute_remove_mask_dimensions(img_w: u32, img_h: u32) -> (u32, u32) {
    const MAX_MASK_EDGE: u32 = 1536;
    let w = img_w.max(1);
    let h = img_h.max(1);
    let longest = w.max(h);
    if longest <= MAX_MASK_EDGE {
        return (w, h);
    }
    let scale = MAX_MASK_EDGE as f64 / longest as f64;
    let mw = ((w as f64 * scale).round() as u32).clamp(1, MAX_MASK_EDGE);
    let mh = ((h as f64 * scale).round() as u32).clamp(1, MAX_MASK_EDGE);
    (mw, mh)
}

impl RawrApp {
    fn refuse_ai_generation_on_proxy(&mut self) -> bool {
        if self.raw_original_is_proxy {
            self.error = Some(
                tr("Cannot run AI enhancement while editing an offline Smart Preview; reconnect the original photo first.")
                    .to_owned(),
            );
            true
        } else {
            false
        }
    }

    pub(super) fn start_ai_object_remove(&mut self, strokes: Vec<[f32; 3]>, ctx: &Context) {
        if strokes.is_empty()
            || !self.can_start_single_ai_generation()
            || self.refuse_ai_generation_on_proxy()
        {
            return;
        }
        if self.selected.is_none() && self.decoded.is_none() {
            self.error = Some(tr("No active photo loaded for AI Object Removal.").into());
            return;
        }
        let target_path = self.selected.clone();
        let in_memory_decoded = target_path
            .is_none()
            .then(|| self.decoded.clone())
            .flatten();
        let sidecar = self.sidecar.clone();
        let geometry = self.recipe.geometry.clone();
        let model_manager = self.develop_state.model_manager.clone();
        let remove_mode = if self.develop_state.remove_use_generative_ai
            && model_manager.is_flux_fill_remove_ready()
        {
            rawr_ai::ObjectRemoveMode::Generative
        } else {
            rawr_ai::ObjectRemoveMode::Fast
        };
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let ai_cache_dir = self.ai_cache_dir.clone();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: target_path.clone(),
            label: tr("AI Object Removal (Inpainting)...").to_owned(),
            cancel_flag: Some(Arc::clone(&cancel_flag)),
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = true;
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _worker_guard = worker_guard;
            let progress_tx = tx.clone();
            let progress_ctx = ctx.clone();
            let res: Result<Option<AiJobResult>, String> = (|| {
                let (linear_source, pre_develop_srgb) =
                    prepare_full_res_pre_develop_removal_source(
                        target_path.as_deref(),
                        in_memory_decoded,
                        &sidecar,
                        &ai_cache_dir,
                    )?;
                let (w, h) = (linear_source.width, linear_source.height);
                // Aspect-matched high-resolution mask (up to 1536px long edge) so brushstrokes
                // on 24MP–60MP RAW photos stay crisp instead of chunky 256x256 blocks.
                let (mask_w, mask_h) = compute_remove_mask_dimensions(w, h);
                let mask_r8 = rasterize_remove_strokes_in_source_space_r8(
                    &strokes, mask_w, mask_h, w, h, &geometry,
                );
                let inpainted = match rawr_ai::inpaint_object_removal_with_options(
                    &pre_develop_srgb,
                    w,
                    h,
                    &mask_r8,
                    mask_w,
                    mask_h,
                    remove_mode,
                    &model_manager,
                    &cancel_flag,
                    |stage| {
                        let _ = progress_tx.send(AiJobMsg::Progress(stage));
                        progress_ctx.request_repaint();
                    },
                ) {
                    Ok(res) => res,
                    Err(AiError::Cancelled) => return Ok(None),
                    Err(err) => return Err(err.to_string()),
                };
                let decoded = merge_inpainted_srgb_into_pre_develop_decoded(
                    &linear_source,
                    &pre_develop_srgb,
                    &inpainted,
                )?;
                let cache_file = save_ai_layer_cache_to_dir(
                    &ai_cache_dir,
                    target_path.as_deref(),
                    "remove",
                    &decoded,
                )?;
                Ok(Some(AiJobResult::Inpainted {
                    image: Arc::new(decoded),
                    cache_file,
                }))
            })();
            match res {
                Ok(Some(done)) => {
                    let _ = tx.send(AiJobMsg::Done(Ok(done)));
                }
                Ok(None) => {
                    let _ = tx.send(AiJobMsg::Cancelled);
                }
                Err(err) => {
                    let _ = tx.send(AiJobMsg::Done(Err(err)));
                }
            }
            ctx.request_repaint();
        });
    }

    pub(super) fn start_super_resolution(&mut self, ctx: &Context) {
        if !self.can_start_single_ai_generation() || self.refuse_ai_generation_on_proxy() {
            return;
        }
        let Some(decoded) = self.decoded.clone() else {
            self.error = Some(tr("No active photo loaded for Super Resolution.").into());
            return;
        };
        let (tx, rx) = mpsc::channel();
        let target_path = self.selected.clone();
        let ai_cache_dir = self.ai_cache_dir.clone();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: target_path.clone(),
            label: tr("AI Super Resolution 2x...").to_owned(),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let model_manager = self.develop_state.model_manager.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _worker_guard = worker_guard;
            let res = rawr_ai::super_resolution_2x(&decoded, &model_manager)
                .map_err(|e| tr_format!("Super Resolution failed: {0}", e))
                .and_then(|(img, engine_label)| {
                    let cache_file = save_ai_layer_cache_to_dir(
                        &ai_cache_dir,
                        target_path.as_deref(),
                        "super_res",
                        &img,
                    )?;
                    Ok(AiJobResult::SuperRes {
                        image: Arc::new(img),
                        engine_label,
                        cache_file,
                    })
                });
            let _ = tx.send(AiJobMsg::Done(res));
            ctx.request_repaint();
        });
    }

    pub(super) fn start_remove_reflections(&mut self, strength: f32, ctx: &Context) {
        if !self.can_start_single_ai_generation() || self.refuse_ai_generation_on_proxy() {
            return;
        }
        let Some(base_decoded) = self
            .decoded
            .clone()
            .or_else(|| self.raw_original_decoded.clone())
        else {
            self.error = Some(tr("No active photo loaded for reflection removal.").into());
            return;
        };
        let strength = strength.clamp(0.0, 1.0);
        let (tx, rx) = mpsc::channel();
        let target_path = self.selected.clone();
        let ai_cache_dir = self.ai_cache_dir.clone();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: target_path.clone(),
            label: tr("Removing glass reflections...").to_owned(),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _worker_guard = worker_guard;
            let cleaned = rawr_ai::remove_window_reflections(&base_decoded, strength);
            let msg = match save_ai_layer_cache_to_dir(
                &ai_cache_dir,
                target_path.as_deref(),
                "remove",
                &cleaned,
            ) {
                Ok(cache_file) => AiJobMsg::Done(Ok(AiJobResult::ReflectionsRemoved {
                    image: Arc::new(cleaned),
                    cache_file,
                })),
                Err(e) => AiJobMsg::Done(Err(e)),
            };
            let _ = tx.send(msg);
            ctx.request_repaint();
        });
    }

    pub(super) fn start_remove_bg_people(&mut self, ctx: &Context) {
        if !self.can_start_single_ai_generation() || self.refuse_ai_generation_on_proxy() {
            return;
        }
        if self.selected.is_none() && self.decoded.is_none() {
            self.error = Some(tr("No active photo loaded for background people removal.").into());
            return;
        }
        let target_path = self.selected.clone();
        let in_memory_decoded = target_path
            .is_none()
            .then(|| self.decoded.clone())
            .flatten();
        let sidecar = self.sidecar.clone();
        let (tx, rx) = mpsc::channel();
        let ai_cache_dir = self.ai_cache_dir.clone();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: target_path.clone(),
            label: tr("Removing background people...").to_owned(),
            cancel_flag: None,
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = false;
        let model_manager = self.develop_state.model_manager.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _worker_guard = worker_guard;
            let res: Result<AiJobResult, String> = (|| {
                let (linear_source, pre_develop_srgb) =
                    prepare_full_res_pre_develop_removal_source(
                        target_path.as_deref(),
                        in_memory_decoded,
                        &sidecar,
                        &ai_cache_dir,
                    )?;
                let (w, h) = (linear_source.width, linear_source.height);
                match rawr_ai::remove_background_people(&pre_develop_srgb, w, h, &model_manager) {
                    Some((inpaint_res, count)) => {
                        let decoded = merge_inpainted_srgb_into_pre_develop_decoded(
                            &linear_source,
                            &pre_develop_srgb,
                            &inpaint_res,
                        )?;
                        let cache_file = save_ai_layer_cache_to_dir(
                            &ai_cache_dir,
                            target_path.as_deref(),
                            "remove",
                            &decoded,
                        )?;
                        Ok(AiJobResult::BgPeopleRemoved(Some((
                            Arc::new(decoded),
                            count,
                            cache_file,
                        ))))
                    }
                    None => Ok(AiJobResult::BgPeopleRemoved(None)),
                }
            })();
            let _ = tx.send(AiJobMsg::Done(res));
            ctx.request_repaint();
        });
    }

    pub(super) fn start_ai_denoise(&mut self, strength: f32, ctx: &Context) {
        if !self.can_start_single_ai_generation() || self.refuse_ai_generation_on_proxy() {
            return;
        }
        let Some(decoded) = self
            .raw_original_decoded
            .clone()
            .or_else(|| self.decoded.clone())
        else {
            return;
        };
        let strength = strength.clamp(0.0, 1.0);
        let selected_model = self.develop_state.selected_denoise_model;
        let is_bayer = rawr_ai::is_bayer_decoded(&decoded);
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let initial_label = if ModelManager::onnx_feature_enabled()
            && let Some((spec, _)) = self
                .develop_state
                .model_manager
                .resolve_denoise_model(selected_model, is_bayer)
        {
            tr_format!("{0}: Loading model...", tr(spec.id.label()))
        } else {
            tr_format!(
                "AI Denoise ({0}%)...",
                format_args!("{:.0}", strength * 100.0)
            )
        };
        let target_path = self.selected.clone();
        let ai_cache_dir = self.ai_cache_dir.clone();
        self.pending_ai = Some(PendingAiJob {
            session_id: self.photo_session_id,
            target_path: target_path.clone(),
            label: initial_label,
            cancel_flag: Some(Arc::clone(&cancel_flag)),
            rx,
        });
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = true;
        let model_manager = self.develop_state.model_manager.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _worker_guard = worker_guard;
            let progress_tx = tx.clone();
            let progress_ctx = ctx.clone();
            let result = rawr_ai::denoise_decoded_image_with_selection(
                &decoded,
                strength,
                selected_model,
                &model_manager,
                &cancel_flag,
                |done, total| {
                    let _ = progress_tx.send(AiJobMsg::Progress(tr_format!(
                        "AI Denoise: {0}/{1} tiles...",
                        done,
                        total
                    )));
                    progress_ctx.request_repaint();
                },
            );
            match result {
                Ok(denoised) => {
                    let msg = match save_ai_layer_cache_to_dir(
                        &ai_cache_dir,
                        target_path.as_deref(),
                        "denoise",
                        &denoised,
                    ) {
                        Ok(cache_file) => AiJobMsg::Done(Ok(AiJobResult::Denoise {
                            image: Arc::new(denoised),
                            cache_file,
                            strength,
                        })),
                        Err(e) => AiJobMsg::Done(Err(e)),
                    };
                    let _ = tx.send(msg);
                }
                Err(AiError::Cancelled) => {
                    let _ = tx.send(AiJobMsg::Cancelled);
                }
                Err(err) => {
                    let _ = tx.send(AiJobMsg::Done(Err(tr_format!(
                        "AI Denoise failed: {0}",
                        err
                    ))));
                }
            }
            ctx.request_repaint();
        });
    }

    pub(super) fn cancel_ai_job(&mut self) {
        if let Some(job) = &mut self.pending_ai
            && let Some(flag) = &job.cancel_flag
        {
            flag.store(true, Ordering::Release);
            job.label = tr("Cancelling AI Denoise...").to_owned();
            self.develop_state.ai_busy_label = Some(job.label.clone());
            self.status_banner = Some(tr("Cancelling AI Denoise...").to_owned());
        }
        self.cleanup_pending_ai_commit();
    }

    pub(super) fn set_batch_denoise_status(&mut self, status: Option<String>) {
        self.sidebar_state.batch_denoise_status.clone_from(&status);
        self.metadata_panel_state.batch_denoise_status = status;
    }

    pub(super) fn start_batch_ai_denoise(&mut self, ctx: &Context) {
        if !self.can_start_batch_denoise() {
            return;
        }
        let mut targets = self.ordered_selected_paths();
        if targets.is_empty()
            && let Some(sel) = &self.selected
        {
            targets.push(sel.clone());
        }
        targets.retain(|p| {
            !self.all.iter().any(|e| &e.path == p && e.is_video)
                && !self.entries.iter().any(|e| &e.path == p && e.is_video)
        });
        if targets.is_empty() {
            self.status_banner = Some(tr("No photos selected for Batch AI Denoise.").to_owned());
            return;
        }

        let strength = self.develop_state.ai_denoise_strength.clamp(0.0, 1.0);
        let selected_model = self.develop_state.selected_denoise_model;
        let model_manager = self.develop_state.model_manager.clone();
        let ai_cache_dir = self.ai_cache_dir.clone();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let total_photos = targets.len();

        self.pending_batch_denoise = Some(PendingBatchDenoise {
            cancel_flag: Arc::clone(&cancel_flag),
            rx,
        });
        self.set_batch_denoise_status(Some(tr_format!(
            "Batch Denoise 0/{0}: Starting...",
            total_photos
        )));
        self.error = None;

        let ctx = ctx.clone();
        let commit = Arc::clone(&self.batch_commit);
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        let run = move || {
            let _worker_guard = worker_guard;
            let _ = std::fs::create_dir_all(&ai_cache_dir);
            let mut succeeded = 0usize;
            let mut failed = 0usize;
            let mut cancelled = false;
            let mut first_error: Option<String> = None;

            for (idx, path) in targets.into_iter().enumerate() {
                if cancel_flag.load(Ordering::Acquire) {
                    cancelled = true;
                    break;
                }
                let step = idx + 1;
                let file_name = path
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.display().to_string());
                let _ = tx.send(BatchDenoiseMsg::Progress(tr_format!(
                    "Batch Denoise {0}/{1}: {2}...",
                    step,
                    total_photos,
                    file_name
                )));
                ctx.request_repaint();

                if let Some(sc_err) = load_sidecar_checked(&path).rawr_json_error {
                    if first_error.is_none() {
                        first_error = Some(format!("{file_name}: {sc_err}"));
                    }
                    failed += 1;
                    continue;
                }
                let decoded = match DecodeChain::new().decode_path(&path) {
                    Ok(img) => img,
                    Err(decode_err) => {
                        if first_error.is_none() {
                            first_error = Some(format!("{file_name}: {decode_err}"));
                        }
                        failed += 1;
                        continue;
                    }
                };
                let progress_tx = tx.clone();
                let progress_ctx = ctx.clone();
                let progress_name = file_name.clone();
                match rawr_ai::denoise_decoded_image_with_selection(
                    &decoded,
                    strength,
                    selected_model,
                    &model_manager,
                    &cancel_flag,
                    |done, total| {
                        let _ = progress_tx.send(BatchDenoiseMsg::Progress(tr_format!(
                            "Batch Denoise {0}/{1}: {2} ({3}/{4})...",
                            step,
                            total_photos,
                            progress_name,
                            done,
                            total
                        )));
                        progress_ctx.request_repaint();
                    },
                ) {
                    Ok(denoised) => {
                        match super::batch_denoise::commit_denoise_result(
                            &commit,
                            &tx,
                            &ai_cache_dir,
                            &path,
                            &denoised,
                            strength,
                        ) {
                            Ok(()) => succeeded += 1,
                            Err(e) => {
                                failed += 1;
                                first_error.get_or_insert_with(|| format!("{file_name}: {e}"));
                            }
                        }
                        ctx.request_repaint();
                    }
                    Err(AiError::Cancelled) => {
                        cancelled = true;
                        break;
                    }
                    Err(err) => {
                        if first_error.is_none() {
                            first_error = Some(format!("{file_name}: {err}"));
                        }
                        failed += 1;
                    }
                }
            }

            let _ = tx.send(BatchDenoiseMsg::Done(BatchDenoiseSummary {
                succeeded,
                failed,
                cancelled,
                first_error,
            }));
            ctx.request_repaint();
        };
        let spawn = std::thread::Builder::new()
            .name("rawr-batch-denoise".into())
            .spawn(run);
        if let Err(e) = spawn {
            self.pending_batch_denoise = None;
            self.set_batch_denoise_status(None);
            self.error = Some(tr_format!("Could not start batch denoise: {0}", e));
        }
    }

    pub(super) fn cancel_batch_ai_denoise(&mut self) {
        if let Some(job) = &self.pending_batch_denoise {
            job.cancel_flag.store(true, Ordering::Release);
            let msg = tr("Cancelling Batch AI Denoise...").to_owned();
            self.set_batch_denoise_status(Some(msg.clone()));
            self.status_banner = Some(msg);
        }
    }

    pub(super) fn start_hdr_merge(&mut self, ctx: &Context) {
        if self.pending_merge.is_some() {
            return;
        }
        let Some(paths) = rfd::FileDialog::new()
            .set_title(tr("Select 2+ Bracketed Photos for HDR Merge"))
            .add_filter(
                tr("Photos"),
                &[RAW_EXTENSIONS, STANDARD_EXTENSIONS].concat(),
            )
            .add_filter(tr("Camera RAW"), RAW_EXTENSIONS)
            .add_filter(tr("Standard images"), STANDARD_EXTENSIONS)
            .pick_files()
        else {
            return;
        };
        if paths.len() < 2 {
            self.error = Some(tr("Select at least 2 bracketed photos for HDR Merge.").into());
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.pending_merge = Some(PendingMergeJob {
            session_id: self.photo_session_id,
            label: tr_format!("Merging {0} HDR brackets...", paths.len()),
            rx,
        });
        let ctx = ctx.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        std::thread::spawn(move || {
            let _worker_guard = worker_guard;
            let result = paths
                .par_iter()
                .map(|p| {
                    let decoded = DecodeChain::new()
                        .decode_path(p)
                        .map_err(|e| tr_format!("Failed to decode {0}: {1}", p.display(), e))?;
                    rawr_merge::LinearFrame::from_decoded(&decoded).map_err(|e| {
                        tr_format!("Failed to prepare HDR frame {0}: {1}", p.display(), e)
                    })
                })
                .collect::<Result<Vec<_>, _>>()
                .and_then(|frames| {
                    rawr_merge::hdr::merge_hdr_brackets_owned(frames, &HdrMergeOptions::default())
                        .map(Arc::new)
                        .map_err(|e| tr_format!("HDR merge failed: {0}", e))
                });
            let _ = tx.send(result);
            ctx.request_repaint();
        });
    }

    pub(super) fn start_panorama_stitch(&mut self, ctx: &Context) {
        if self.pending_merge.is_some() {
            return;
        }
        let Some(paths) = rfd::FileDialog::new()
            .set_title(tr("Select 2+ Overlapping Photos for Panorama"))
            .add_filter(
                tr("Photos"),
                &[RAW_EXTENSIONS, STANDARD_EXTENSIONS].concat(),
            )
            .add_filter(tr("Camera RAW"), RAW_EXTENSIONS)
            .add_filter(tr("Standard images"), STANDARD_EXTENSIONS)
            .pick_files()
        else {
            return;
        };
        if paths.len() < 2 {
            self.error =
                Some(tr("Select at least 2 overlapping photos for Panorama Stitch.").into());
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.pending_merge = Some(PendingMergeJob {
            session_id: self.photo_session_id,
            label: tr_format!("Stitching {0} panorama frames...", paths.len()),
            rx,
        });
        let ctx = ctx.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        std::thread::spawn(move || {
            let _worker_guard = worker_guard;
            let result = paths
                .par_iter()
                .map(|p| {
                    let decoded = DecodeChain::new()
                        .decode_path(p)
                        .map_err(|e| tr_format!("Failed to decode {0}: {1}", p.display(), e))?;
                    rawr_merge::LinearFrame::from_decoded(&decoded).map_err(|e| {
                        tr_format!("Failed to prepare panorama frame {0}: {1}", p.display(), e)
                    })
                })
                .collect::<Result<Vec<_>, _>>()
                .and_then(|frames| {
                    rawr_merge::pano::stitch_panorama_owned(frames, &PanoramaOptions::default())
                        .map(Arc::new)
                        .map_err(|e| tr_format!("Panorama stitch failed: {0}", e))
                });
            let _ = tx.send(result);
            ctx.request_repaint();
        });
    }

    pub(super) fn start_focus_stack(&mut self, ctx: &Context) {
        self.start_focus_stack_with_options(self.focus_stack_options.clone(), ctx);
    }

    pub(super) fn start_focus_stack_with_options(
        &mut self,
        options: FocusStackOptions,
        ctx: &Context,
    ) {
        if self.focus_stack_rx.is_some() {
            return;
        }
        let paths = self.ordered_selected_paths();
        if paths.len() < 2 {
            self.status_banner =
                Some(tr("Select 2 or more photos in Library/Filmstrip to Focus Stack").into());
            return;
        }
        let out_path = unique_focus_stack_dng_path(&paths[0]);
        let (tx, rx) = mpsc::channel();
        self.focus_stack_rx = Some(rx);
        self.error = None;
        self.status_banner = Some(tr_format!("Focus stacking {0} photos...", paths.len()));
        let ctx = ctx.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        std::thread::spawn(move || {
            let _worker_guard = worker_guard;
            let result = paths
                .par_iter()
                .map(|p| {
                    DecodeChain::new()
                        .decode_path(p)
                        .map_err(|e| tr_format!("Failed to decode {0}: {1}", p.display(), e))
                })
                .collect::<Result<Vec<_>, _>>()
                .and_then(|frames| {
                    rawr_merge::focus_stack::merge_focus_stack_decoded_owned(frames, &options)
                        .map_err(|e| tr_format!("Focus Stack failed: {0}", e))
                })
                .and_then(|merged| match &merged.pixels {
                    DecodedPixels::LinearRec2020F16 { rgba_f16 } => {
                        write_linear_dng_from_linear_rec2020_f16(
                            &out_path,
                            merged.width,
                            merged.height,
                            rgba_f16,
                            None,
                        )
                        .map(|()| out_path.clone())
                        .map_err(|e| tr_format!("Failed to write Focus Stack DNG: {0}", e))
                    }
                    DecodedPixels::RawMosaic { .. } => {
                        Err(tr("Focus Stack returned unexpected mosaic buffer").to_owned())
                    }
                });
            let _ = tx.send(result);
            ctx.request_repaint();
        });
    }

    pub(super) fn show_focus_stack_dialog(&mut self, ctx: &Context) {
        if !self.focus_stack_dialog_open {
            return;
        }
        let mut open = self.focus_stack_dialog_open;
        let selected_count = self.ordered_selected_paths().len();
        let busy = self.focus_stack_rx.is_some();
        let mut run_clicked = false;
        let mut cancel_clicked = false;

        let frame = egui::Frame::window(&ctx.global_style())
            .fill(theme::BG_PANEL)
            .stroke(Stroke::new(1.0, Color32::from_gray(72)));

        egui::Window::new(tr("Focus Stack Options"))
            .id(egui::Id::unique("rawr_focus_stack_options_dialog"))
            .open(&mut open)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .collapsible(false)
            .resizable(false)
            .frame(frame)
            .default_width(360.0)
            .show(ctx, |ui| {
                ui.set_min_width(340.0);
                ui.label(
                    RichText::new(tr_format!("Selected bracket: {0} photo(s)", selected_count))
                        .size(11.5)
                        .color(theme::TEXT_MUTED),
                );
                ui.add_space(6.0);
                ui.separator();
                ui.add_space(6.0);

                ui.checkbox(
                    &mut self.focus_stack_options.align_frames,
                    tr("Align Frames (Ward MTB)"),
                )
                .on_hover_text(
                    tr("Compensate translation drift between focus steps before fusing."),
                );
                ui.add_enabled(
                    self.focus_stack_options.align_frames,
                    egui::Checkbox::new(
                        &mut self.focus_stack_options.compensate_breathing,
                        tr("Compensate Focus Breathing (Scale)"),
                    ),
                )
                .on_hover_text(
                    tr("Compensate radial magnification shift (lens focus breathing) across focus planes."),
                );
                ui.checkbox(
                    &mut self.focus_stack_options.use_pyramid_fusion,
                    tr("Multi-Scale Pyramid Fusion"),
                )
                .on_hover_text(
                    tr("Use Burt-Adelson multi-scale Laplacian pyramid fusion for halo-free transitions."),
                );

                ui.add_space(6.0);
                egui::Grid::new("rawr_focus_stack_params_grid")
                    .num_columns(2)
                    .spacing([12.0, 6.0])
                    .show(ui, |ui| {
                        ui.label(RichText::new(tr("Smooth Radius")).color(theme::TEXT_MUTED));
                        ui.add(
                            egui::Slider::new(&mut self.focus_stack_options.smooth_radius, 0..=12)
                                .suffix(" px"),
                        );
                        ui.end_row();

                        ui.label(RichText::new(tr("Sharpness Power")).color(theme::TEXT_MUTED));
                        ui.add(
                            egui::Slider::new(
                                &mut self.focus_stack_options.sharpness_power,
                                1.0..=6.0,
                            )
                            .fixed_decimals(1),
                        );
                        ui.end_row();
                    });

                if selected_count < 2 {
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(
                            tr("Select 2 or more photos in Library/Filmstrip to Focus Stack."),
                        )
                        .size(11.0)
                        .color(Color32::from_rgb(234, 179, 8)),
                    );
                }

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let run_label = tr_format!("Run Focus Stack ({0} photos)", selected_count);
                        if ui
                            .add_enabled(selected_count >= 2 && !busy, egui::Button::new(run_label))
                            .clicked()
                        {
                            run_clicked = true;
                        }
                        if ui.button(tr("Cancel")).clicked() {
                            cancel_clicked = true;
                        }
                    });
                });
            });

        if cancel_clicked {
            open = false;
        }
        if run_clicked {
            open = false;
            self.start_focus_stack(ctx);
        }
        self.focus_stack_dialog_open = open;
    }
}

fn unique_focus_stack_dng_path(first_photo: &Path) -> PathBuf {
    let parent = first_photo
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(std::env::temp_dir);
    let stem = first_photo
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "FocusStack".to_owned());
    let base = parent.join(format!("{stem}_FocusStack.dng"));
    if !base.exists() {
        return base;
    }
    for idx in 2..=9999u32 {
        let candidate = parent.join(format!("{stem}_FocusStack_{idx}.dng"));
        if !candidate.exists() {
            return candidate;
        }
    }
    parent.join(format!("{stem}_FocusStack_merged.dng"))
}
