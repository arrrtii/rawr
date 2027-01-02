use super::RawrApp;
use super::batch_denoise::paths_match_identity;
use super::types::{
    AiCacheLayerKind, AiJobMsg, AiJobResult, ComposeAiTaskResult, ComposeGenFillMsg,
    ComposeGenFillOutcome, DecodeResult, DeferredAiLayerCommit, FinishedAiOutcome,
    ModelDownloadMsg, ModelDownloadTarget,
};
use crate::i18n::{engine_label as display_engine, tr};
use crate::library_view::WorkspaceMode;
use egui::Context;
use rawr_ai::{AiError, AiModelKind, DownloadProgress, ModelTier};
use rawr_catalog::SidecarPersistError;
use rawr_decode::DecodedImage;
use rawr_export::DecodedPsdDocument;
use std::path::{Path, PathBuf};
use std::sync::{Arc, TryLockError, mpsc};
use std::time::Duration;

fn cleanup_uncommitted_ai_result_cache(
    ai_cache_dir: &Path,
    target_path: Option<&Path>,
    result: AiJobResult,
) {
    let Some(stale_path) = target_path else {
        return;
    };
    let stale_file = match result {
        AiJobResult::Denoise { cache_file, .. } => cache_file.map(|f| ("denoise", f)),
        AiJobResult::Inpainted { cache_file, .. }
        | AiJobResult::ReflectionsRemoved { cache_file, .. } => cache_file.map(|f| ("remove", f)),
        AiJobResult::BgPeopleRemoved(Some((_, _, cache_file))) => cache_file.map(|f| ("remove", f)),
        AiJobResult::SuperRes { cache_file, .. } => cache_file.map(|f| ("super_res", f)),
        _ => None,
    };
    if let Some((kind, fname)) = stale_file {
        let _ = rawr_ai::delete_owned_ai_cache_file(ai_cache_dir, stale_path, kind, &fname);
    }
}

struct GeneratedAiLayerCommit {
    kind: AiCacheLayerKind,
    cache_file: Option<String>,
    denoise_meta: Option<(String, f32)>,
    image: Arc<DecodedImage>,
    success_banner: String,
    disable_higher_priority_layers: bool,
}

impl RawrApp {
    pub(super) fn cleanup_pending_ai_commit(&mut self) {
        if let Some(deferred) = self.pending_ai_commit.take()
            && let Some(media_path) = deferred.target_path.as_deref()
        {
            let _ = rawr_ai::delete_owned_ai_cache_file(
                &self.ai_cache_dir,
                media_path,
                deferred.kind.as_str(),
                &deferred.cache_file,
            );
        }
    }

    fn commit_generated_ai_layer(&mut self, commit: GeneratedAiLayerCommit, ctx: &Context) {
        let GeneratedAiLayerCommit {
            kind,
            cache_file,
            denoise_meta,
            image,
            success_banner,
            disable_higher_priority_layers,
        } = commit;
        self.pending_ai_cache_load = None;
        let Some(fname) = cache_file else {
            self.decoded = Some(image);
            self.bump_compose_base_revision();
            self.render_image(true);
            self.error = None;
            self.status_banner = Some(success_banner);
            return;
        };

        if self.relocation_busy() || self.pending_brush_save.is_some() {
            self.pending_ai_commit = Some(DeferredAiLayerCommit {
                session_id: self.photo_session_id,
                target_path: self.selected.clone(),
                kind,
                cache_file: fname,
                denoise_meta,
                image,
                success_banner,
                disable_higher_priority_layers,
            });
            ctx.request_repaint_after(Duration::from_millis(50));
            return;
        }

        let gate = Arc::clone(&self.batch_commit);
        let lock_guard = if self.pending_batch_denoise.is_some() {
            match gate.try_lock() {
                Ok(g) => {
                    self.poll_batch_denoise(ctx);
                    Some(g)
                }
                Err(TryLockError::WouldBlock) => {
                    // Defer commit cleanly until next repaint without deleting finished cache
                    // or marking unrelated edits dirty.
                    self.pending_ai_commit = Some(DeferredAiLayerCommit {
                        session_id: self.photo_session_id,
                        target_path: self.selected.clone(),
                        kind,
                        cache_file: fname,
                        denoise_meta,
                        image,
                        success_banner,
                        disable_higher_priority_layers,
                    });
                    ctx.request_repaint_after(Duration::from_millis(30));
                    return;
                }
                Err(TryLockError::Poisoned(_)) => {
                    if let Some(media_path) = self.selected.as_deref() {
                        let _ = rawr_ai::delete_owned_ai_cache_file(
                            &self.ai_cache_dir,
                            media_path,
                            kind.as_str(),
                            &fname,
                        );
                    }
                    self.error = Some(tr("Batch sidecar synchronization failed.").to_owned());
                    return;
                }
            }
        } else {
            None
        };
        let guard = super::batch_denoise::ActiveSaveGuard::from_option(lock_guard);
        let prev_ai_enhance = self.sidecar.ai_enhance.clone();
        let old_fname = self.ai_layer_cache_filename(kind).map(str::to_owned);
        match kind {
            AiCacheLayerKind::Denoise => {
                self.sidecar.ai_enhance.denoise_cache_file = Some(fname.clone());
                if let Some((model, strength)) = denoise_meta {
                    self.sidecar.ai_enhance.denoise_model = Some(model);
                    self.sidecar.ai_enhance.denoise_strength = strength;
                }
                self.sidecar.ai_enhance.denoise_enabled = true;
                // Reconcile layer priority: if higher-priority layers were enabled, disable
                // their toggles (preserving their cache files on disk) so the displayed
                // denoised preview matches reload and export identically.
                if disable_higher_priority_layers {
                    self.sidecar.ai_enhance.super_res_enabled = false;
                    self.sidecar.ai_enhance.remove_enabled = false;
                }
            }
            AiCacheLayerKind::Remove => {
                self.sidecar.ai_enhance.remove_cache_file = Some(fname.clone());
                self.sidecar.ai_enhance.remove_enabled = true;
                // Reconcile layer priority: if removal operated on an active Super Resolution
                // base, disable the higher-priority Super Resolution toggle (while preserving
                // its cache file) so the newly generated removal layer stays effective on reload.
                if disable_higher_priority_layers {
                    self.sidecar.ai_enhance.super_res_enabled = false;
                }
            }
            AiCacheLayerKind::SuperRes => {
                self.sidecar.ai_enhance.super_res_cache_file = Some(fname.clone());
                self.sidecar.ai_enhance.super_res_enabled = true;
            }
        }

        // Persist sidecar BEFORE pruning superseded cache generation.
        // Only delete `fname` if persistence failed BEFORE `.rawr.json` committed; if `.rawr.json`
        // already committed and secondary XMP/SQLite sync failed, retain both generations so the
        // on-disk sidecar never references a deleted cache file.
        match self.persist_guarded_sidecar(&guard) {
            Ok(()) => {
                if let Some(old) = old_fname
                    && old != fname
                    && let Some(media_path) = self.selected.as_deref()
                {
                    let _ = rawr_ai::delete_owned_ai_cache_file(
                        &self.ai_cache_dir,
                        media_path,
                        kind.as_str(),
                        &old,
                    );
                }
                self.decoded = Some(image);
                self.bump_compose_base_revision();
                self.render_image(true);
                self.error = None;
                self.status_banner = Some(success_banner);
            }
            Err(SidecarPersistError::BeforeJsonCommit(_)) => {
                self.sidecar.ai_enhance = prev_ai_enhance;
                if let Some(media_path) = self.selected.as_deref() {
                    let _ = rawr_ai::delete_owned_ai_cache_file(
                        &self.ai_cache_dir,
                        media_path,
                        kind.as_str(),
                        &fname,
                    );
                }
            }
            Err(SidecarPersistError::AfterJsonCommit { .. }) => {
                self.decoded = Some(image);
                self.bump_compose_base_revision();
                self.render_image(true);
            }
        }
    }

    pub(super) fn poll_ai_and_merges(&mut self, ctx: &Context) {
        if let Some(deferred) = self.pending_ai_commit.take() {
            let same_target = match (deferred.target_path.as_deref(), self.selected.as_deref()) {
                (Some(a), Some(b)) => paths_match_identity(a, b),
                (None, None) => true,
                _ => false,
            };
            if deferred.session_id == self.photo_session_id && same_target {
                self.commit_generated_ai_layer(
                    GeneratedAiLayerCommit {
                        kind: deferred.kind,
                        cache_file: Some(deferred.cache_file),
                        denoise_meta: deferred.denoise_meta,
                        image: deferred.image,
                        success_banner: deferred.success_banner,
                        disable_higher_priority_layers: deferred.disable_higher_priority_layers,
                    },
                    ctx,
                );
            } else if let Some(media_path) = deferred.target_path.as_deref() {
                let _ = rawr_ai::delete_owned_ai_cache_file(
                    &self.ai_cache_dir,
                    media_path,
                    deferred.kind.as_str(),
                    &deferred.cache_file,
                );
            }
        }
        let mut remaining_stale = Vec::with_capacity(self.stale_ai_receivers.len());
        for (target_path, rx) in std::mem::take(&mut self.stale_ai_receivers) {
            let mut keep = true;
            loop {
                match rx.try_recv() {
                    Ok(AiJobMsg::Progress(_)) => continue,
                    Ok(AiJobMsg::Done(Ok(result))) => {
                        cleanup_uncommitted_ai_result_cache(
                            &self.ai_cache_dir,
                            target_path.as_deref(),
                            result,
                        );
                        keep = false;
                        break;
                    }
                    Ok(AiJobMsg::Done(Err(_)))
                    | Ok(AiJobMsg::Cancelled)
                    | Err(mpsc::TryRecvError::Disconnected) => {
                        keep = false;
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                }
            }
            if keep {
                remaining_stale.push((target_path, rx));
            }
        }
        self.stale_ai_receivers = remaining_stale;

        let mut finished_ai: Option<FinishedAiOutcome> = None;
        if let Some(job) = &mut self.pending_ai {
            let sid = job.session_id;
            let target_path = job.target_path.clone();
            loop {
                match job.rx.try_recv() {
                    Ok(AiJobMsg::Progress(label)) => {
                        if !job
                            .cancel_flag
                            .as_ref()
                            .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Acquire))
                        {
                            job.label = label;
                        }
                    }
                    Ok(AiJobMsg::Cancelled) => {
                        finished_ai = Some((sid, target_path, Ok(None)));
                        break;
                    }
                    Ok(AiJobMsg::Done(Ok(result))) => {
                        // Cancel can race a completed detector waiting in the channel.
                        let discard =
                            job.cancel_flag.as_ref().is_some_and(|flag| {
                                flag.load(std::sync::atomic::Ordering::Acquire)
                            }) && matches!(
                                result,
                                AiJobResult::Mask { .. }
                                    | AiJobResult::LiveMask(_)
                                    | AiJobResult::DetectedPeople { .. }
                                    | AiJobResult::AutoRetouchBatch { .. }
                                    | AiJobResult::RecomputedMasks { .. }
                                    | AiJobResult::AutoBlemishSpots { .. }
                                    | AiJobResult::LensBlurDepth(_)
                                    | AiJobResult::RelightDepth(_)
                            );
                        finished_ai = Some((sid, target_path, Ok((!discard).then_some(result))));
                        break;
                    }
                    Ok(AiJobMsg::Done(Err(e))) => {
                        finished_ai = Some((sid, target_path, Err(e)));
                        break;
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        finished_ai = Some((
                            sid,
                            target_path,
                            Err(tr("AI worker stopped unexpectedly").into()),
                        ));
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                }
            }
        }
        if let Some((sid, target_path, outcome)) = finished_ai {
            self.pending_ai = None;
            let queued_prompt = self.queued_object_prompt.take();
            if sid == self.photo_session_id && target_path == self.selected {
                match outcome {
                    Ok(None) => {
                        self.error = None;
                        self.status_banner = Some(tr("Cancelled").to_owned());
                    }
                    Ok(Some(AiJobResult::LiveMask(result))) => self.finish_live_capture(*result),
                    Ok(Some(AiJobResult::Matte(result))) => self.finish_matting(*result, ctx),
                    Ok(Some(AiJobResult::Mask {
                        generated,
                        custom_name,
                        source,
                        replace_mask_id,
                    })) => {
                        if let Some(prompt) = queued_prompt
                            && matches!(
                                source,
                                Some(
                                    rawr_core::AiMaskSource::ObjectPrompt { .. }
                                        | rawr_core::AiMaskSource::ObjectBox { .. }
                                )
                            )
                        {
                            self.run_object_prompt(prompt, replace_mask_id, ctx);
                        } else {
                            self.apply_generated_ai_mask_with_source(
                                generated,
                                custom_name.as_deref(),
                                source,
                                replace_mask_id.as_deref(),
                            );
                        }
                    }
                    Ok(Some(AiJobResult::AutoRetouchBatch {
                        preset_name,
                        replace_group,
                        masks,
                        skipped_empty,
                        engine_label,
                        elapsed_ms,
                    })) => {
                        self.apply_auto_retouch_batch(
                            &preset_name,
                            replace_group.as_deref(),
                            masks,
                            &skipped_empty,
                            &engine_label,
                            elapsed_ms,
                        );
                    }
                    Ok(Some(AiJobResult::DetectedPeople { people, silent })) => {
                        self.apply_detected_portrait_people(people, silent, ctx);
                    }
                    Ok(Some(AiJobResult::RecomputedMasks {
                        request,
                        updates,
                        elapsed_ms,
                    })) => {
                        if request == self.mask_refresh() {
                            self.apply_recomputed_ai_masks(updates, elapsed_ms);
                        } else {
                            self.status_banner = Some(tr("Cancelled").to_owned());
                        }
                    }
                    Ok(Some(AiJobResult::AutoBlemishSpots { spots, elapsed_ms })) => {
                        self.apply_auto_blemish_spots(spots, elapsed_ms);
                    }
                    Ok(Some(AiJobResult::Denoise {
                        image: denoised,
                        cache_file,
                        strength,
                    })) => {
                        let backend = denoised.metadata.decoder_backend.clone();
                        let banner =
                            tr_format!("AI Denoise complete ({0})", display_engine(&backend));
                        let disable_higher = self.sidecar.ai_enhance.super_res_enabled
                            || self.sidecar.ai_enhance.remove_enabled;
                        self.commit_generated_ai_layer(
                            GeneratedAiLayerCommit {
                                kind: AiCacheLayerKind::Denoise,
                                cache_file,
                                denoise_meta: Some((backend, strength)),
                                image: denoised,
                                success_banner: banner,
                                disable_higher_priority_layers: disable_higher,
                            },
                            ctx,
                        );
                    }
                    Ok(Some(AiJobResult::LensBlurDepth(generated))) => {
                        self.apply_lens_blur_depth(generated);
                    }
                    Ok(Some(AiJobResult::RelightDepth(result))) => {
                        self.finish_relight(*result, ctx);
                    }
                    Ok(Some(AiJobResult::Inpainted {
                        image: inpainted,
                        cache_file,
                    })) => {
                        let backend = inpainted.metadata.decoder_backend.clone();
                        let banner = tr_format!(
                            "AI Object Removal complete ({0})",
                            display_engine(&backend)
                        );
                        let disable_super_res = self.sidecar.ai_enhance.super_res_enabled;
                        self.commit_generated_ai_layer(
                            GeneratedAiLayerCommit {
                                kind: AiCacheLayerKind::Remove,
                                cache_file,
                                denoise_meta: None,
                                image: inpainted,
                                success_banner: banner,
                                disable_higher_priority_layers: disable_super_res,
                            },
                            ctx,
                        );
                    }
                    Ok(Some(AiJobResult::ReflectionsRemoved {
                        image: cleaned,
                        cache_file,
                    })) => {
                        let disable_super_res = self.sidecar.ai_enhance.super_res_enabled;
                        self.commit_generated_ai_layer(
                            GeneratedAiLayerCommit {
                                kind: AiCacheLayerKind::Remove,
                                cache_file,
                                denoise_meta: None,
                                image: cleaned,
                                success_banner: tr("Removed window/glass reflections.").to_owned(),
                                disable_higher_priority_layers: disable_super_res,
                            },
                            ctx,
                        );
                    }
                    Ok(Some(AiJobResult::BgPeopleRemoved(None))) => {
                        self.error = None;
                        self.status_banner =
                            Some(tr("No background people detected to remove").to_owned());
                    }
                    Ok(Some(AiJobResult::BgPeopleRemoved(Some((cleaned, count, cache_file))))) => {
                        let disable_super_res = self.sidecar.ai_enhance.super_res_enabled;
                        self.commit_generated_ai_layer(
                            GeneratedAiLayerCommit {
                                kind: AiCacheLayerKind::Remove,
                                cache_file,
                                denoise_meta: None,
                                image: cleaned,
                                success_banner: tr_format!(
                                    "Removed {0} background person(s)",
                                    count
                                ),
                                disable_higher_priority_layers: disable_super_res,
                            },
                            ctx,
                        );
                    }
                    Ok(Some(AiJobResult::SuperRes {
                        image: upscaled,
                        engine_label,
                        cache_file,
                    })) => {
                        let (w, h) = (upscaled.width, upscaled.height);
                        let banner = tr_format!(
                            "Super Resolution 2x complete ({0}x{1}, {2})",
                            w,
                            h,
                            display_engine(&engine_label)
                        );
                        self.commit_generated_ai_layer(
                            GeneratedAiLayerCommit {
                                kind: AiCacheLayerKind::SuperRes,
                                cache_file,
                                denoise_meta: None,
                                image: upscaled,
                                success_banner: banner,
                                disable_higher_priority_layers: false,
                            },
                            ctx,
                        );
                    }
                    Err(e) => {
                        self.error = Some(e);
                    }
                }
            } else if let Ok(Some(result)) = outcome {
                cleanup_uncommitted_ai_result_cache(
                    &self.ai_cache_dir,
                    target_path.as_deref(),
                    result,
                );
            }
        }
        let mut people_scan_done: Option<(u64, Option<PathBuf>, Vec<rawr_ai::DetectedPerson>)> =
            None;
        if let Some((sid, target_path, rx)) = &self.pending_people_scan {
            match rx.try_recv() {
                Ok(people) => {
                    people_scan_done = Some((*sid, target_path.clone(), people));
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pending_people_scan = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
        if let Some((sid, target_path, people)) = people_scan_done {
            self.pending_people_scan = None;
            if sid == self.photo_session_id && target_path == self.selected {
                self.apply_detected_portrait_people(people, true, ctx);
            }
        }
        if self.pending_auto_update_ai_masks && self.pending_ai.is_none() {
            self.pending_auto_update_ai_masks = false;
            self.start_update_stale_ai_masks(ctx);
        }
        self.develop_state.ai_busy_label = self.pending_ai.as_ref().map(|j| j.label.clone());
        self.develop_state.ai_can_cancel = self
            .pending_ai
            .as_ref()
            .is_some_and(|j| j.cancel_flag.is_some());
        let mut finished_download: Option<(ModelDownloadTarget, Result<PathBuf, AiError>)> = None;
        if let Some(dl) = &self.pending_download {
            loop {
                match dl.rx.try_recv() {
                    Ok(ModelDownloadMsg::Progress(progress)) => {
                        self.develop_state.active_download = Some(progress);
                    }
                    Ok(ModelDownloadMsg::GenFillProgress(progress)) => {
                        self.develop_state.active_download = Some(DownloadProgress {
                            kind: AiModelKind::ObjectRemove,
                            tier: ModelTier::Standard,
                            denoise_model: None,
                            bytes_downloaded: progress.bytes_downloaded,
                            total_bytes: progress.total_bytes,
                        });
                        self.gen_fill_download_progress = Some(progress);
                    }
                    Ok(ModelDownloadMsg::Done(result)) => {
                        finished_download = Some((dl.target, result));
                        break;
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        finished_download = Some((
                            dl.target,
                            Err(AiError::Http(
                                tr("Model download worker stopped unexpectedly").into(),
                            )),
                        ));
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                }
            }
        }
        if let Some((target, result)) = finished_download {
            self.pending_download = None;
            self.develop_state.active_download = None;
            self.gen_fill_download_progress = None;
            self.finish_model_download(target, result, ctx);
        }
        let mut merge_done: Option<(u64, DecodeResult)> = None;
        if let Some(job) = &self.pending_merge {
            match job.rx.try_recv() {
                Ok(res) => merge_done = Some((job.session_id, res)),
                Err(mpsc::TryRecvError::Disconnected) => {
                    merge_done = Some((
                        job.session_id,
                        Err(tr("Merge worker stopped unexpectedly").into()),
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((sid, res)) = merge_done {
            self.pending_merge = None;
            if sid == self.photo_session_id {
                match res {
                    Ok(merged) => self.open_in_memory_develop(merged),
                    Err(e) => self.error = Some(e),
                }
            }
        }
        if let Some(rx) = &self.focus_stack_rx {
            match rx.try_recv() {
                Ok(Ok(out_path)) => {
                    self.focus_stack_rx = None;
                    if let Err(e) = self.catalog.index_paths(std::slice::from_ref(&out_path)) {
                        tracing::warn!(
                            "Failed to index Focus Stack output {}: {e}",
                            out_path.display()
                        );
                        self.error =
                            Some(tr_format!("Focus Stack saved, but indexing failed: {0}", e));
                    } else {
                        self.error = None;
                    }
                    self.refresh();
                    if !matches!(self.mode, WorkspaceMode::Develop | WorkspaceMode::Compose) {
                        self.set_mode(WorkspaceMode::Develop, ctx);
                    }
                    self.select(Some(out_path.clone()), ctx);
                    let name = out_path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| out_path.display().to_string());
                    self.status_banner = Some(tr_format!("Focus Stack saved & opened: {0}", name));
                }
                Ok(Err(e)) => {
                    self.focus_stack_rx = None;
                    self.error = Some(e);
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.focus_stack_rx = None;
                    self.error = Some(tr("Focus Stack worker stopped unexpectedly").into());
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
    }

    pub(super) fn poll_compose_and_lensfun(&mut self) {
        let mut compose_ai_done: Option<(
            u64,
            Option<PathBuf>,
            Result<ComposeAiTaskResult, String>,
        )> = None;
        if let Some((sid, target_path, rx)) = &self.compose_ai_rx {
            match rx.try_recv() {
                Ok(res) => compose_ai_done = Some((*sid, target_path.clone(), Ok(res))),
                Err(mpsc::TryRecvError::Disconnected) => {
                    compose_ai_done = Some((
                        *sid,
                        target_path.clone(),
                        Err(tr("Compose AI mask worker stopped unexpectedly").into()),
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((sid, target_path, outcome)) = compose_ai_done {
            self.compose_ai_rx = None;
            if sid == self.photo_session_id && target_path == self.selected {
                match outcome {
                    Ok(ComposeAiTaskResult::Unavailable(reason)) => {
                        self.compose.status_note = Some(reason.clone());
                        self.status_banner = Some(reason);
                    }
                    Ok(ComposeAiTaskResult::LayerMask {
                        layer_id,
                        kind,
                        mask,
                        engine_label,
                        elapsed_ms,
                    }) => {
                        self.compose.attach_mask_to_layer(&layer_id, mask);
                        let msg = tr_format!(
                            "Attached {0} mask in {1} ms ({2})",
                            tr(kind.label()),
                            format_args!("{:.0}", elapsed_ms),
                            display_engine(&engine_label)
                        );
                        self.compose.status_note = Some(msg.clone());
                        self.error = None;
                        self.status_banner = Some(msg);
                    }
                    Ok(ComposeAiTaskResult::SkyReplacement {
                        preset,
                        mask,
                        engine_label,
                        elapsed_ms,
                    }) => {
                        self.compose.add_sky_replacement_layer(preset, mask);
                        let msg = tr_format!(
                            "AI Sky '{0}' applied in {1} ms ({2})",
                            tr(preset.label()),
                            format_args!("{:.0}", elapsed_ms),
                            display_engine(&engine_label)
                        );
                        self.compose.status_note = Some(msg.clone());
                        self.error = None;
                        self.status_banner = Some(msg);
                    }
                    Ok(ComposeAiTaskResult::AiSelection {
                        kind,
                        mask,
                        engine_label,
                        elapsed_ms,
                    }) => {
                        self.compose.apply_ai_selection(mask, kind);
                        let msg = tr_format!(
                            "{0} selection ready in {1} ms ({2})",
                            tr(kind.label()),
                            format_args!("{:.0}", elapsed_ms),
                            display_engine(&engine_label)
                        );
                        self.compose.status_note = Some(msg.clone());
                        self.error = None;
                        self.status_banner = Some(msg);
                    }
                    Ok(ComposeAiTaskResult::ContentAwareFill {
                        width,
                        height,
                        filled_rgba8,
                        engine_label,
                        elapsed_ms,
                    }) => {
                        self.compose
                            .apply_content_aware_fill_result(filled_rgba8, width, height);
                        let msg = tr_format!(
                            "Content-Aware Fill applied in {0} ms ({1})",
                            format_args!("{:.0}", elapsed_ms),
                            display_engine(&engine_label)
                        );
                        self.compose.status_note = Some(msg.clone());
                        self.error = None;
                        self.status_banner = Some(msg);
                    }
                    Err(e) => {
                        self.error = Some(e);
                    }
                }
            }
        }
        type GenFillDone = (
            u64,
            Option<PathBuf>,
            Result<Option<ComposeGenFillOutcome>, String>,
        );
        let mut gen_fill_done: Option<GenFillDone> = None;
        if let Some(job) = &self.pending_gen_fill {
            loop {
                match job.rx.try_recv() {
                    Ok(ComposeGenFillMsg::Progress(stage)) => {
                        self.compose.gen_fill_progress = Some(stage.clone());
                        self.compose.status_note = Some(stage);
                    }
                    Ok(ComposeGenFillMsg::Done(res)) => {
                        gen_fill_done =
                            Some((job.session_id, job.target_path.clone(), res.map(Some)));
                        break;
                    }
                    Ok(ComposeGenFillMsg::Cancelled) => {
                        gen_fill_done = Some((job.session_id, job.target_path.clone(), Ok(None)));
                        break;
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        gen_fill_done = Some((
                            job.session_id,
                            job.target_path.clone(),
                            Err(tr("Generative Fill worker stopped unexpectedly").into()),
                        ));
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                }
            }
        }
        if let Some((sid, target_path, outcome)) = gen_fill_done {
            self.pending_gen_fill = None;
            self.compose.gen_fill_running = false;
            self.compose.gen_fill_progress = None;
            if sid == self.photo_session_id && target_path == self.selected {
                match outcome {
                    Ok(Some(res)) => {
                        let count = res.variants.len();
                        let engine_label = res.engine_label.clone();
                        self.compose.apply_generative_fill_result(
                            res.prompt,
                            res.negative_prompt,
                            res.engine_label,
                            res.steps,
                            res.guidance_scale,
                            res.width,
                            res.height,
                            res.variants,
                        );
                        let msg = tr_format!(
                            "Generative Fill ({0} var) ready in {1} s ({2})",
                            count,
                            format_args!("{:.1}", res.elapsed_ms / 1000.0),
                            display_engine(&engine_label)
                        );
                        self.compose.status_note = Some(msg.clone());
                        self.error = None;
                        self.status_banner = Some(msg);
                    }
                    Ok(None) => {
                        let msg = tr("Cancelled Generative Fill.").to_owned();
                        self.compose.status_note = Some(msg.clone());
                        self.status_banner = Some(msg);
                    }
                    Err(e) => {
                        self.compose.status_note = Some(e.clone());
                        self.error = Some(e);
                    }
                }
            }
        }
        let mut compose_psd_done: Option<(u64, Result<DecodedPsdDocument, String>)> = None;
        if let Some((sid, rx)) = &self.pending_compose_psd_import {
            match rx.try_recv() {
                Ok(res) => compose_psd_done = Some((*sid, res)),
                Err(mpsc::TryRecvError::Disconnected) => {
                    compose_psd_done = Some((
                        *sid,
                        Err(tr("Compose PSD import worker stopped unexpectedly").into()),
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((sid, outcome)) = compose_psd_done {
            self.pending_compose_psd_import = None;
            if sid == self.photo_session_id {
                match outcome {
                    Ok(doc) => {
                        let count = doc.layers.len();
                        let (w, h) = (doc.width, doc.height);
                        self.compose.import_decoded_psd_layers(w, h, doc.layers);
                        let msg = tr_format!("Imported PSD ({0}x{1}, {2} layers)", w, h, count);
                        self.compose.status_note = Some(msg.clone());
                        self.error = None;
                        self.status_banner = Some(msg);
                    }
                    Err(e) => {
                        self.error = Some(tr_format!("Failed to open PSD: {0}", e));
                    }
                }
            }
        }
        if let Some(rx) = &self.compose_export_rx {
            match rx.try_recv() {
                Ok(Ok(msg)) => {
                    self.compose_export_rx = None;
                    self.compose.status_note = Some(msg.clone());
                    self.error = None;
                    self.status_banner = Some(msg);
                }
                Ok(Err(e)) => {
                    self.compose_export_rx = None;
                    self.error = Some(e);
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.compose_export_rx = None;
                    self.error = Some(tr("Compose export worker stopped unexpectedly").into());
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(rx) = &self.pending_lensfun_update {
            match rx.try_recv() {
                Ok(Ok((summary, new_db))) => {
                    self.pending_lensfun_update = None;
                    self.develop_state.lensfun_updating = false;
                    let shared = Arc::new(new_db);
                    self.apply_updated_lens_db(shared);
                    self.error = None;
                    self.status_banner = Some(tr_format!(
                        "Updated Lensfun DB ({0} XML files - {1} cameras, {2} lenses).",
                        summary.files_written,
                        self.lens_db.camera_count(),
                        self.lens_db.lens_count()
                    ));
                }
                Ok(Err(e)) => {
                    self.pending_lensfun_update = None;
                    self.develop_state.lensfun_updating = false;
                    self.error = Some(tr_format!("Lensfun database update failed: {0}", e));
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pending_lensfun_update = None;
                    self.develop_state.lensfun_updating = false;
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
    }
}
