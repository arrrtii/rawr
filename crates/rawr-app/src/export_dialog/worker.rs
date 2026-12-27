use super::queue::{ExportQueueShared, MAX_FINISHED_BATCH_HISTORY, prune_finished_batches_locked};
use super::{ExportBatchState, ExportJobTarget};
use crate::i18n::tr;
use rawr_core::PhotoMetadata;
use rawr_decode::DecodeChain;
use rawr_export::{
    ExportProgress, ExportSettings, ExportSourceMetadata, MetadataPolicy, RenderedImageBuffer,
    export_rendered_image_to_path, export_rendered_image_with_metadata, extract_source_exif_bytes,
};
use rawr_gpu::HeadlessGpu;
use rawr_optics::LensDatabase;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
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

pub(super) fn execute_gpu_export_job(
    gpu: &mut HeadlessGpu,
    decoder: &DecodeChain,
    settings: &ExportSettings,
    include_compose_layers: bool,
    idx: usize,
    job: ExportJobTarget,
) -> Result<String, String> {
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
                Ok(doc) if doc.has_non_default_edits() => {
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

    // 4. Color-managed resize, output sharpening, ICC conversion, metadata & atomic write
    let buf = RenderedImageBuffer {
        width,
        height,
        rgba16_srgb,
    };
    let embed_exif = settings.metadata_policy != MetadataPolicy::StripAll;
    let export_meta = resolve_export_metadata(
        job.metadata,
        &decoded.metadata,
        job.path.as_deref(),
        embed_exif,
    );
    let export_result = if let Some(dest_path) = job.planned_output_path.as_deref() {
        export_rendered_image_to_path(
            &buf,
            dest_path,
            job.path.as_deref(),
            settings,
            Some(&export_meta),
        )
    } else {
        export_rendered_image_with_metadata(
            &buf,
            &job.source_name,
            idx + 1,
            settings,
            Some(&export_meta),
        )
    };
    match export_result {
        Ok(out_path) => {
            let out_name = out_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| job.source_name.clone());
            Ok(out_name)
        }
        Err(err) => {
            error!(file = %job.source_name, "Export encoding failed: {err}");
            Err(format!("{}: {err}", job.source_name))
        }
    }
}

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
    loop {
        let next_batch = {
            let Ok(mut q) = queue.lock() else {
                return;
            };
            let Some(batch) = q.pending.pop_front() else {
                if let Ok(mut p) = progress.lock() {
                    p.mark_finished();
                }
                q.worker_active = false;
                return;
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

            if let Some(status) = q.batches.iter_mut().find(|b| b.id == batch.id) {
                status.state = ExportBatchState::Running;
            }
            if let Ok(mut p) = progress.lock() {
                *p = ExportProgress::new(batch.jobs.len());
            }
            batch
        };

        let batch_id = next_batch.id;
        let batch_ctx = next_batch.ctx.clone();
        let batch_cancel = Arc::clone(&next_batch.cancel_flag);
        let settings = next_batch.settings;
        let include_compose_layers = next_batch.include_compose_layers;
        let lens_db = next_batch.lens_db;

        info!(
            batch_id,
            count = next_batch.jobs.len(),
            dir = %settings.output_dir.display(),
            format = ?settings.format,
            color_space = ?settings.color_space,
            "starting background export batch"
        );
        batch_ctx.request_repaint();

        let mut was_cancelled = false;
        for (idx, job) in next_batch.jobs.into_iter().enumerate() {
            if batch_cancel.load(Ordering::Acquire) {
                was_cancelled = true;
                if let Ok(mut q) = queue.lock()
                    && let Some(status) = q.batches.iter_mut().find(|b| b.id == batch_id)
                {
                    status.current_file = tr("Cancelled").to_owned();
                }
                if let Ok(mut p) = progress.lock() {
                    p.set_current(tr("Cancelled"));
                }
                batch_ctx.request_repaint();
                break;
            }

            let source_name = job.source_name.clone();
            if let Ok(mut q) = queue.lock()
                && let Some(status) = q.batches.iter_mut().find(|b| b.id == batch_id)
            {
                status.current_file = source_name.clone();
            }
            if let Ok(mut p) = progress.lock() {
                p.set_current(source_name);
            }
            batch_ctx.request_repaint();

            match process_job(&lens_db, &settings, include_compose_layers, idx, job) {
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
            batch_ctx.request_repaint();
        }

        let finished_all = {
            let Ok(mut q) = queue.lock() else {
                return;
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

        batch_ctx.request_repaint();
        if finished_all {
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
