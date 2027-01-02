use super::multi_crop_preview::analyze_smart_focal_rgba16;
use super::queue::{
    ExportQueueShared, MAX_FINISHED_BATCH_HISTORY, QueuedExportBatch, prune_finished_batches_locked,
};
use super::{ExportBatchState, ExportJobTarget};
use crate::i18n::tr;
use rawr_core::PhotoMetadata;
use rawr_decode::DecodeChain;
use rawr_export::{
    ExportProgress, ExportSettings, ExportSourceMetadata, MetadataPolicy, MultiCropPlan,
    MultiCropVariant, RenderedImageBuffer, crop_rendered_image_buffer,
    export_rendered_image_to_path, export_rendered_image_with_metadata, extract_source_exif_bytes,
    multi_crop_photo_key, resolve_variant_crop_px,
};
use rawr_gpu::HeadlessGpu;
#[cfg(test)]
use rawr_optics::LensDatabase;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tracing::{error, info};

/// Strict full-fidelity `.rawrcomp` compositing onto a 16-bit sRGB RGBA buffer, scaling
/// pixel-unit radii, strokes, and typography proportionally to native resolution
/// (`(max(width, height) / 2048.0).max(1.0)`), and failing explicitly when a visible Compose
/// 3D LUT file is missing or unreadable.
pub fn try_composite_rawrcomp_onto_rgba16_srgb(
    width: u32,
    height: u32,
    rgba16_srgb: Vec<u16>,
    doc: &rawr_core::ComposeDocument,
    gpu: Option<(&rawr_gpu::wgpu::Device, &rawr_gpu::wgpu::Queue)>,
) -> Result<(u32, u32, Vec<u16>), String> {
    if width == 0 || height == 0 || !doc.has_non_default_edits() {
        return Ok((width, height, rgba16_srgb));
    }
    let expected_len = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    if expected_len == 0 || rgba16_srgb.len() < expected_len {
        return Ok((width, height, rgba16_srgb));
    }

    let scale = (width.max(height) as f32 / 2048.0).max(1.0);
    let scaled_doc = doc.scaled_for_resolution(scale);

    let mut renderer = rawr_gpu::ComposeRenderer::new();
    renderer
        .try_render_document_rgba16_srgb(&scaled_doc, rgba16_srgb, width, height, gpu)
        .map_err(|err| err.to_string())
}

struct RenderedMasterJob {
    buffer: RenderedImageBuffer,
    metadata: ExportSourceMetadata,
    source_name: String,
    source_path: Option<PathBuf>,
    planned_output_path: Option<PathBuf>,
}

fn render_master_for_export_job(
    gpu: &mut HeadlessGpu,
    decoder: &DecodeChain,
    settings: &ExportSettings,
    include_compose_layers: bool,
    job: ExportJobTarget,
) -> Result<RenderedMasterJob, String> {
    if let Some(err) = job.preflight_error {
        error!(file = %job.source_name, "Export preflight failed: {err}");
        return Err(format!("{}: {err}", job.source_name));
    }

    // 1. Obtain decoded sensor/image data strictly:
    //    - If any AI enhancement layer is enabled, strictly load the highest-priority enabled
    //      cache (index 0); failing to load it MUST fail the export rather than silently
    //      falling back to a lower-priority AI cache, viewport preview, or raw source decode.
    //    - Otherwise, for disk photos strictly verify the original file exists on disk and
    //      decode full resolution; only use `in_memory` for synthetic/in-memory photos with
    //      no source file path.
    let decoded = if let Some(primary) = load_enabled_ai_caches(&job.ai_cache_paths)? {
        Ok(Arc::new(primary))
    } else if let Some(path) = &job.path {
        if !path.is_file() {
            Err(
                "original source photo is offline/missing; cannot export full resolution"
                    .to_owned(),
            )
        } else {
            decoder
                .decode_path(path)
                .map(Arc::new)
                .map_err(|e| e.to_string())
        }
    } else if let Some(mem) = job.in_memory {
        Ok(mem)
    } else {
        Err(tr("No source file path or in-memory image provided").to_owned())
    };

    let decoded = match decoded {
        Ok(img) => img,
        Err(err) => {
            error!(file = %job.source_name, "Export decode failed: {err}");
            return Err(tr_format!("{0}: decode failed ({1})", job.source_name, err));
        }
    };

    // Avoid stale profile data if a later job references a missing or invalid file.
    if gpu.pipeline.dcp_matrix().is_some() {
        gpu.pipeline.set_dcp_matrix(&gpu.device, &gpu.queue, None);
    }
    if gpu.pipeline.has_cube_lut() {
        gpu.pipeline.set_cube_lut(&gpu.device, &gpu.queue, None);
    }

    // 2b. Auto-recompute any stale semantic AI masks (e.g. synced from another photo)
    // so batch Sync -> Export works without opening every portrait first.
    let mut export_recipe = job.recipe;
    if export_recipe
        .masks
        .iter()
        .any(|m| m.ai_stale && m.has_ai_source())
    {
        let mut base_recipe = export_recipe.clone();
        base_recipe.masks.clear();
        if let Some((bw, bh, base_rgba16)) = gpu.pipeline.render_decoded_to_rgba16_srgb(
            &gpu.device,
            &gpu.queue,
            &decoded,
            &base_recipe,
        ) {
            let models_dir = rawr_platform::AppPaths::discover()
                .map(|p| p.data_dir.join("models"))
                .unwrap_or_else(|_| PathBuf::from("models"));
            let models = rawr_ai::ModelManager::new(models_dir);
            let updated = rawr_ai::recompute_stale_ai_masks_for_recipe(
                &base_rgba16,
                bw,
                bh,
                &mut export_recipe,
                1024,
                &models,
            );
            if updated > 0 {
                info!(
                    file = %job.source_name,
                    updated,
                    "Auto-recomputed stale AI masks before export"
                );
            }
        }
    }

    // 3. Full-resolution 16-bit sRGB GPU develop + readback (strict dimension/buffer check)
    let (mut width, mut height, mut rgba16_srgb) = match gpu
        .pipeline
        .try_render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, &decoded, &export_recipe)
    {
        Ok(rendered) => rendered,
        Err(err) => {
            error!(file = %job.source_name, "GPU export render failed: {err}");
            return Err(format!("{}: {err}", job.source_name));
        }
    };

    // 3b. Full-resolution .rawrcomp Compose layer compositing when enabled and present
    if include_compose_layers && let Some(path) = job.path.as_deref() {
        let comp_path = rawr_core::ComposeDocument::sidecar_path_for(path);
        if comp_path.is_file() {
            match rawr_core::ComposeDocument::load_from_path(&comp_path) {
                Ok(mut doc) if doc.has_non_default_edits() => {
                    gpu.resolve_live_masks(&export_recipe, &mut doc)
                        .map_err(|err| tr_format!("Develop mask refresh failed: {0}", err))?;
                    info!(
                        file = %job.source_name,
                        sidecar = %comp_path.display(),
                        width,
                        height,
                        "Compositing .rawrcomp Compose layers at full resolution"
                    );
                    let (out_w, out_h, out_rgba16) = try_composite_rawrcomp_onto_rgba16_srgb(
                        width,
                        height,
                        rgba16_srgb,
                        &doc,
                        Some((&gpu.device, &gpu.queue)),
                    )
                    .map_err(|err| format!("{}: {err}", job.source_name))?;
                    width = out_w;
                    height = out_h;
                    rgba16_srgb = out_rgba16;
                }
                Ok(_) => {}
                Err(err) => {
                    error!(
                        file = %job.source_name,
                        sidecar = %comp_path.display(),
                        "Failed to load .rawrcomp sidecar for export: {err}"
                    );
                    return Err(format!(
                        "{}: failed to load Compose sidecar '{}': {err}",
                        job.source_name,
                        comp_path.display()
                    ));
                }
            }
        }
    }

    let embed_exif = settings.metadata_policy != MetadataPolicy::StripAll;
    let metadata = resolve_export_metadata(
        job.metadata,
        &decoded.metadata,
        job.path.as_deref(),
        embed_exif,
    );

    Ok(RenderedMasterJob {
        buffer: RenderedImageBuffer {
            width,
            height,
            rgba16_srgb,
        },
        metadata,
        source_name: job.source_name,
        source_path: job.path,
        planned_output_path: job.planned_output_path,
    })
}

pub(super) fn execute_gpu_export_job(
    gpu: &mut HeadlessGpu,
    decoder: &DecodeChain,
    settings: &ExportSettings,
    include_compose_layers: bool,
    idx: usize,
    job: ExportJobTarget,
) -> Result<String, String> {
    let master = render_master_for_export_job(gpu, decoder, settings, include_compose_layers, job)?;

    // 4. Color-managed resize, output sharpening, ICC conversion, metadata & atomic write
    let export_result = if let Some(dest_path) = master.planned_output_path.as_deref() {
        export_rendered_image_to_path(
            &master.buffer,
            dest_path,
            master.source_path.as_deref(),
            settings,
            Some(&master.metadata),
        )
    } else {
        export_rendered_image_with_metadata(
            &master.buffer,
            &master.source_name,
            idx + 1,
            settings,
            Some(&master.metadata),
        )
    };
    match export_result {
        Ok(out_path) => {
            let out_name = out_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or(master.source_name);
            Ok(out_name)
        }
        Err(err) => {
            error!(file = %master.source_name, "Export encoding failed: {err}");
            Err(format!("{}: {err}", master.source_name))
        }
    }
}

struct MultiCropJobRunner<'a> {
    gpu: &'a mut HeadlessGpu,
    decoder: &'a DecodeChain,
    settings: &'a ExportSettings,
    include_compose_layers: bool,
    plan: &'a MultiCropPlan,
    variants: &'a [MultiCropVariant],
    cancel_flag: &'a AtomicBool,
}

fn execute_gpu_multi_crop_job(
    runner: &mut MultiCropJobRunner<'_>,
    job: ExportJobTarget,
    dest_paths: &[PathBuf],
    mut on_start: impl FnMut(String),
    mut on_outcome: impl FnMut(Result<String, String>),
) -> bool {
    let source_name = job.source_name.clone();
    on_start(source_name.clone());
    let master = match render_master_for_export_job(
        runner.gpu,
        runner.decoder,
        runner.settings,
        runner.include_compose_layers,
        job,
    ) {
        Ok(master) => master,
        Err(err) => {
            for variant in runner.variants {
                on_outcome(Err(format!(
                    "{source_name} [{}]: {err}",
                    variant.display_label()
                )));
            }
            return false;
        }
    };

    let photo_key = multi_crop_photo_key(master.source_path.as_deref(), &master.source_name);
    let smart_focal = runner
        .plan
        .needs_smart_analysis_for_photo(Some(&photo_key))
        .then(|| {
            analyze_smart_focal_rgba16(
                &master.buffer.rgba16_srgb,
                master.buffer.width,
                master.buffer.height,
            )
        });

    for (variant, dest_path) in runner.variants.iter().zip(dest_paths) {
        if runner.cancel_flag.load(Ordering::Acquire) {
            return true;
        }
        on_start(format!(
            "{} [{}]",
            master.source_name,
            variant.display_label()
        ));
        let crop_rect = resolve_variant_crop_px(
            master.buffer.width,
            master.buffer.height,
            runner.plan,
            Some(&photo_key),
            variant,
            smart_focal.as_ref(),
        );
        let outcome = crop_rendered_image_buffer(&master.buffer, crop_rect)
            .and_then(|cropped| {
                export_rendered_image_to_path(
                    &cropped,
                    dest_path,
                    master.source_path.as_deref(),
                    runner.settings,
                    Some(&master.metadata),
                )
            })
            .map(|out_path| {
                out_path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| {
                        format!("{} [{}]", master.source_name, variant.display_label())
                    })
            })
            .map_err(|err| {
                error!(
                    file = %master.source_name,
                    variant = %variant.display_label(),
                    "Multi-Crop export failed: {err}"
                );
                format!(
                    "{} [{}]: {err}",
                    master.source_name,
                    variant.display_label()
                )
            });
        on_outcome(outcome);
    }
    false
}

fn pop_next_runnable_batch(
    queue: &Arc<Mutex<ExportQueueShared>>,
    progress: &Arc<Mutex<ExportProgress>>,
) -> Option<QueuedExportBatch> {
    loop {
        let Ok(mut q) = queue.lock() else {
            return None;
        };
        let Some(batch) = q.pending.pop_front() else {
            if let Ok(mut p) = progress.lock() {
                p.mark_finished();
            }
            q.worker_active = false;
            return None;
        };

        if batch.cancel_flag.load(Ordering::Acquire) {
            if let Some(status) = q.batches.iter_mut().find(|b| b.id == batch.id) {
                status.state = ExportBatchState::Cancelled;
                status.current_file = tr("Cancelled").to_owned();
            }
            q.active_batch_outputs.remove(&batch.id);
            prune_finished_batches_locked(&mut q, MAX_FINISHED_BATCH_HISTORY);
            drop(q);
            batch.ctx.request_repaint();
            continue;
        }

        let total = if !batch.planned_multi_crop_outputs.is_empty() {
            batch.planned_multi_crop_outputs.iter().map(Vec::len).sum()
        } else {
            batch.jobs.len()
        };
        if let Some(status) = q.batches.iter_mut().find(|b| b.id == batch.id) {
            status.state = ExportBatchState::Running;
        }
        if let Ok(mut p) = progress.lock() {
            *p = ExportProgress::new(total);
        }
        return Some(batch);
    }
}

fn record_item_start(
    queue: &Arc<Mutex<ExportQueueShared>>,
    progress: &Arc<Mutex<ExportProgress>>,
    batch_id: u64,
    label: String,
    ctx: &egui::Context,
) {
    if let Ok(mut q) = queue.lock()
        && let Some(status) = q.batches.iter_mut().find(|b| b.id == batch_id)
    {
        status.current_file = label.clone();
    }
    if let Ok(mut p) = progress.lock() {
        p.set_current(label);
    }
    ctx.request_repaint();
}

fn record_item_outcome(
    queue: &Arc<Mutex<ExportQueueShared>>,
    progress: &Arc<Mutex<ExportProgress>>,
    batch_id: u64,
    outcome: Result<String, String>,
    ctx: &egui::Context,
) {
    match outcome {
        Ok(out_name) => {
            if let Ok(mut q) = queue.lock()
                && let Some(status) = q.batches.iter_mut().find(|b| b.id == batch_id)
            {
                status.completed += 1;
                status.succeeded += 1;
                status.current_file = out_name.clone();
            }
            if let Ok(mut p) = progress.lock() {
                p.record_success(out_name);
            }
        }
        Err(err_msg) => {
            if let Ok(mut q) = queue.lock()
                && let Some(status) = q.batches.iter_mut().find(|b| b.id == batch_id)
            {
                status.completed += 1;
                status.errors.push(err_msg.clone());
            }
            if let Ok(mut p) = progress.lock() {
                p.record_error(err_msg);
            }
        }
    }
    ctx.request_repaint();
}

fn mark_cancelled_current(
    queue: &Arc<Mutex<ExportQueueShared>>,
    progress: &Arc<Mutex<ExportProgress>>,
    batch_id: u64,
    ctx: &egui::Context,
) {
    record_item_start(queue, progress, batch_id, tr("Cancelled").to_owned(), ctx);
}

fn finalize_batch(
    queue: &Arc<Mutex<ExportQueueShared>>,
    progress: &Arc<Mutex<ExportProgress>>,
    batch_id: u64,
    was_cancelled: bool,
    batch_cancel: &AtomicBool,
    ctx: &egui::Context,
) -> bool {
    let finished_all = {
        let Ok(mut q) = queue.lock() else {
            return true;
        };
        if let Some(status) = q.batches.iter_mut().find(|b| b.id == batch_id) {
            if was_cancelled || batch_cancel.load(Ordering::Acquire) {
                status.state = ExportBatchState::Cancelled;
                status.current_file = tr("Cancelled").to_owned();
            } else if !status.errors.is_empty() {
                status.state = ExportBatchState::CompletedWithErrors;
                q.has_unacknowledged_notice = true;
            } else {
                status.state = ExportBatchState::Completed;
                q.has_unacknowledged_notice = true;
            }
        }
        q.active_batch_outputs.remove(&batch_id);
        prune_finished_batches_locked(&mut q, MAX_FINISHED_BATCH_HISTORY);

        if q.pending.is_empty() {
            if let Ok(mut p) = progress.lock() {
                p.mark_finished();
            }
            q.worker_active = false;
            true
        } else {
            false
        }
    };
    ctx.request_repaint();
    finished_all
}

pub(super) fn run_export_queue_worker_gpu(
    queue: Arc<Mutex<ExportQueueShared>>,
    progress: Arc<Mutex<ExportProgress>>,
) {
    let mut gpu: Option<HeadlessGpu> = None;
    let decoder = DecodeChain::new();

    while let Some(next_batch) = pop_next_runnable_batch(&queue, &progress) {
        let batch_id = next_batch.id;
        let batch_ctx = next_batch.ctx.clone();
        let batch_cancel = Arc::clone(&next_batch.cancel_flag);
        let settings = next_batch.settings;
        let include_compose_layers = next_batch.include_compose_layers;
        let lens_db = next_batch.lens_db;
        let multi_crop = next_batch.multi_crop;
        let planned_outputs = next_batch.planned_multi_crop_outputs;

        info!(
            batch_id,
            count = next_batch.jobs.len(),
            multi_crop = multi_crop.is_some(),
            dir = %settings.output_dir.display(),
            format = ?settings.format,
            color_space = ?settings.color_space,
            "starting background export batch"
        );
        batch_ctx.request_repaint();

        let mut was_cancelled = false;
        if let Some(plan) = multi_crop {
            let variants: Vec<MultiCropVariant> =
                plan.enabled_variants().into_iter().cloned().collect();
            for (idx, job) in next_batch.jobs.into_iter().enumerate() {
                if batch_cancel.load(Ordering::Acquire) {
                    was_cancelled = true;
                    mark_cancelled_current(&queue, &progress, batch_id, &batch_ctx);
                    break;
                }
                if gpu.is_none() {
                    match HeadlessGpu::with_lens_db(Arc::clone(&lens_db)) {
                        Ok(initialized) => gpu = Some(initialized),
                        Err(err) => {
                            error!("Headless GPU initialization failed for export: {err}");
                            let msg = tr_format!("GPU initialization failed: {0}", err);
                            for variant in &variants {
                                record_item_outcome(
                                    &queue,
                                    &progress,
                                    batch_id,
                                    Err(format!(
                                        "{} [{}]: {msg}",
                                        job.source_name,
                                        variant.display_label()
                                    )),
                                    &batch_ctx,
                                );
                            }
                            continue;
                        }
                    }
                }
                let Some(gpu_ref) = gpu.as_mut() else {
                    continue;
                };
                let dests = planned_outputs.get(idx).map(Vec::as_slice).unwrap_or(&[]);
                let mut runner = MultiCropJobRunner {
                    gpu: gpu_ref,
                    decoder: &decoder,
                    settings: &settings,
                    include_compose_layers,
                    plan: &plan,
                    variants: &variants,
                    cancel_flag: &batch_cancel,
                };
                let cancelled_mid_photo = execute_gpu_multi_crop_job(
                    &mut runner,
                    job,
                    dests,
                    |label| record_item_start(&queue, &progress, batch_id, label, &batch_ctx),
                    |outcome| record_item_outcome(&queue, &progress, batch_id, outcome, &batch_ctx),
                );
                if cancelled_mid_photo {
                    was_cancelled = true;
                    mark_cancelled_current(&queue, &progress, batch_id, &batch_ctx);
                    break;
                }
            }
        } else {
            for (idx, job) in next_batch.jobs.into_iter().enumerate() {
                if batch_cancel.load(Ordering::Acquire) {
                    was_cancelled = true;
                    mark_cancelled_current(&queue, &progress, batch_id, &batch_ctx);
                    break;
                }
                record_item_start(
                    &queue,
                    &progress,
                    batch_id,
                    job.source_name.clone(),
                    &batch_ctx,
                );
                let outcome = if gpu.is_none() {
                    match HeadlessGpu::with_lens_db(Arc::clone(&lens_db)) {
                        Ok(initialized) => {
                            gpu = Some(initialized);
                            gpu.as_mut().map_or_else(
                                || Err(tr("GPU initialization failed").to_owned()),
                                |gpu_ref| {
                                    execute_gpu_export_job(
                                        gpu_ref,
                                        &decoder,
                                        &settings,
                                        include_compose_layers,
                                        idx,
                                        job,
                                    )
                                },
                            )
                        }
                        Err(err) => {
                            error!("Headless GPU initialization failed for export: {err}");
                            Err(tr_format!("GPU initialization failed: {0}", err))
                        }
                    }
                } else if let Some(gpu_ref) = gpu.as_mut() {
                    execute_gpu_export_job(
                        gpu_ref,
                        &decoder,
                        &settings,
                        include_compose_layers,
                        idx,
                        job,
                    )
                } else {
                    Err(tr("GPU initialization failed").to_owned())
                };
                record_item_outcome(&queue, &progress, batch_id, outcome, &batch_ctx);
            }
        }

        if finalize_batch(
            &queue,
            &progress,
            batch_id,
            was_cancelled,
            &batch_cancel,
            &batch_ctx,
        ) {
            return;
        }
    }
}

#[cfg(test)]
pub(super) fn run_export_queue_worker_with<F>(
    queue: Arc<Mutex<ExportQueueShared>>,
    progress: Arc<Mutex<ExportProgress>>,
    mut process_job: F,
) where
    F: FnMut(
        &Arc<LensDatabase>,
        &ExportSettings,
        bool,
        usize,
        ExportJobTarget,
    ) -> Result<String, String>,
{
    while let Some(next_batch) = pop_next_runnable_batch(&queue, &progress) {
        let batch_id = next_batch.id;
        let batch_ctx = next_batch.ctx.clone();
        let batch_cancel = Arc::clone(&next_batch.cancel_flag);
        let settings = next_batch.settings;
        let include_compose_layers = next_batch.include_compose_layers;
        let lens_db = next_batch.lens_db;
        batch_ctx.request_repaint();

        let mut was_cancelled = false;
        for (idx, job) in next_batch.jobs.into_iter().enumerate() {
            if batch_cancel.load(Ordering::Acquire) {
                was_cancelled = true;
                mark_cancelled_current(&queue, &progress, batch_id, &batch_ctx);
                break;
            }
            record_item_start(
                &queue,
                &progress,
                batch_id,
                job.source_name.clone(),
                &batch_ctx,
            );
            let outcome = process_job(&lens_db, &settings, include_compose_layers, idx, job);
            record_item_outcome(&queue, &progress, batch_id, outcome, &batch_ctx);
        }

        if finalize_batch(
            &queue,
            &progress,
            batch_id,
            was_cancelled,
            &batch_cancel,
            &batch_ctx,
        ) {
            return;
        }
    }
}

fn non_empty_trimmed(value: &str) -> Option<String> {
    let trimmed = value.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

pub(super) fn resolve_export_metadata(
    existing: Option<ExportSourceMetadata>,
    decoded_meta: &PhotoMetadata,
    source_path: Option<&Path>,
    embed_exif: bool,
) -> ExportSourceMetadata {
    let mut meta = existing.unwrap_or_default();
    if meta.make.as_deref().is_none_or(|s| s.trim().is_empty()) {
        meta.make = non_empty_trimmed(&decoded_meta.make);
    }
    if meta.model.as_deref().is_none_or(|s| s.trim().is_empty()) {
        meta.model = non_empty_trimmed(&decoded_meta.model);
    }
    if meta.lens.as_deref().is_none_or(|s| s.trim().is_empty()) {
        meta.lens = decoded_meta.lens.as_deref().and_then(non_empty_trimmed);
    }
    if meta.iso.is_none() {
        meta.iso = decoded_meta.iso;
    }
    if meta.aperture.is_none() {
        meta.aperture = decoded_meta.aperture;
    }
    if meta.focal_length_mm.is_none() {
        meta.focal_length_mm = decoded_meta.focal_length_mm;
    }
    if meta
        .shutter_speed
        .as_deref()
        .is_none_or(|s| s.trim().is_empty())
    {
        meta.shutter_speed = decoded_meta
            .shutter_speed
            .as_deref()
            .and_then(non_empty_trimmed);
    }
    if meta
        .capture_date
        .as_deref()
        .is_none_or(|s| s.trim().is_empty())
    {
        meta.capture_date = decoded_meta
            .capture_date
            .as_deref()
            .and_then(non_empty_trimmed);
    }
    if embed_exif && meta.source_exif_raw.is_none() {
        meta.source_exif_raw = source_path.and_then(extract_source_exif_bytes);
    }
    meta
}

/// Recheck the entire snapshotted stack on the worker. Validate secondary containers
/// without allocating a second full-resolution pixel buffer.
pub(crate) fn load_enabled_ai_caches(
    paths: &[PathBuf],
) -> Result<Option<rawr_decode::DecodedImage>, String> {
    for path in paths {
        let validate = || -> std::io::Result<()> {
            if !std::fs::symlink_metadata(path)?.file_type().is_file() {
                return Err(std::io::Error::other("not a regular file"));
            }
            let mut f = std::fs::File::open(path)?;
            let len = f.metadata()?.len();
            rawr_platform::ai_cache::read_cache_header::<PhotoMetadata>(&mut f, len)?;
            Ok(())
        };
        validate().map_err(|e| format!("Invalid enabled AI cache '{}': {e}", path.display()))?;
    }
    paths
        .first()
        .map(|p| {
            rawr_ai::load_enhanced_image_cache(p)
                .map_err(|e| format!("Could not load enabled AI cache '{}': {e}", p.display()))
        })
        .transpose()
}
