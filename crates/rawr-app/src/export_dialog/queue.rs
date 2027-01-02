use super::worker::run_export_queue_worker_gpu;
use super::{ExportBatchState, ExportBatchStatus, ExportDialogState, ExportJobTarget};
use crate::i18n::tr;
use rawr_color::OutputColorSpace;
use rawr_export::{
    ExportDestinationInput, ExportFormat, ExportProgress, ExportSettings, MultiCropPlan,
    try_plan_batch_export_paths_with_reserved, try_plan_multi_crop_export_paths_with_reserved,
};
use rawr_optics::LensDatabase;
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tracing::error;

/// Maximum number of finished export batches retained in queue history.
pub(super) const MAX_FINISHED_BATCH_HISTORY: usize = 20;

pub(super) struct QueuedExportBatch {
    pub(super) id: u64,
    pub(super) jobs: Vec<ExportJobTarget>,
    pub(super) settings: ExportSettings,
    pub(super) include_compose_layers: bool,
    pub(super) multi_crop: Option<MultiCropPlan>,
    pub(super) planned_multi_crop_outputs: Vec<Vec<PathBuf>>,
    pub(super) lens_db: Arc<LensDatabase>,
    pub(super) ctx: egui::Context,
    pub(super) cancel_flag: Arc<AtomicBool>,
}

pub(super) struct ExportQueueShared {
    pub(super) next_batch_id: u64,
    pub(super) reservation_gen: u64,
    pub(super) pending: VecDeque<QueuedExportBatch>,
    pub(super) batches: Vec<ExportBatchStatus>,
    pub(super) active_batch_outputs: HashMap<u64, Vec<PathBuf>>,
    pub(super) worker_active: bool,
    pub(super) has_unacknowledged_notice: bool,
}

impl ExportQueueShared {
    pub(super) fn new() -> Self {
        Self {
            next_batch_id: 1,
            reservation_gen: 0,
            pending: VecDeque::new(),
            batches: Vec::new(),
            active_batch_outputs: HashMap::new(),
            worker_active: false,
            has_unacknowledged_notice: false,
        }
    }
}

impl ExportDialogState {
    /// Signals cooperative cancellation to every queued or currently running export batch.
    pub fn cancel_all_batches(&self) {
        self.cancel_flag.store(true, Ordering::Release);
        if let Ok(q) = self.queue.lock() {
            for batch in &q.pending {
                batch.cancel_flag.store(true, Ordering::Release);
            }
            for status in &q.batches {
                if status.state.is_active() {
                    status.cancel_flag.store(true, Ordering::Release);
                }
            }
        }
    }

    /// Returns true while any background export batch is queued or actively executing.
    pub fn is_running(&mut self) -> bool {
        let active = self.queue.lock().is_ok_and(|q| {
            q.worker_active
                || !q.pending.is_empty()
                || q.batches.iter().any(|b| b.state.is_active())
        });
        self.is_running = active;
        active
    }

    /// Returns `(remaining_files, active_and_queued_batches)` across all running and queued batches.
    pub fn active_and_queued_counts(&mut self) -> (usize, usize) {
        let Ok(q) = self.queue.lock() else {
            return (0, 0);
        };
        let mut remaining_files = 0usize;
        let mut active_batches = 0usize;
        for batch in &q.batches {
            if batch.state.is_active() {
                active_batches += 1;
                remaining_files += batch.total.saturating_sub(batch.completed);
            }
        }
        self.is_running = active_batches > 0 || q.worker_active || !q.pending.is_empty();
        (remaining_files, active_batches)
    }

    /// Returns true while any batch is `Running`/`Queued`, an unacknowledged completed/failed
    /// batch exists, or the queue popover is currently open.
    pub fn has_background_activity_or_notice(&mut self) -> bool {
        let Ok(q) = self.queue.lock() else {
            return self.queue_popover_open;
        };
        let active = q.worker_active
            || !q.pending.is_empty()
            || q.batches.iter().any(|b| b.state.is_active());
        self.is_running = active;
        active || q.has_unacknowledged_notice || self.queue_popover_open
    }

    /// Returns a cloned snapshot of all active, queued, and recent finished batches.
    pub fn batch_statuses(&self) -> Vec<ExportBatchStatus> {
        self.queue
            .lock()
            .map(|q| q.batches.clone())
            .unwrap_or_default()
    }

    /// Cancels a single batch by ID.
    ///
    /// Cancelling a `Queued` batch immediately removes it from the pending FIFO queue and
    /// marks it `Cancelled`. Cancelling the `Running` batch stops it before the next file
    /// and advances cleanly to the next queued batch.
    pub fn cancel_batch(&self, batch_id: u64) {
        if let Ok(mut q) = self.queue.lock() {
            cancel_batch_locked(&mut q, batch_id);
        }
    }

    /// Removes all finished (`Completed`, `CompletedWithErrors`, `Cancelled`) batches from
    /// history while preserving any `Running` or `Queued` batches.
    pub fn clear_finished_batches(&mut self) {
        let Ok(mut q) = self.queue.lock() else {
            return;
        };
        q.batches.retain(|b| b.state.is_active());
        q.has_unacknowledged_notice = false;
        let active = q.worker_active
            || !q.pending.is_empty()
            || q.batches.iter().any(|b| b.state.is_active());
        if !active && let Ok(mut p) = self.progress.lock() {
            *p = ExportProgress::default();
        }
        self.is_running = active;
    }

    /// Returns true when the floating Export Queue panel is open.
    pub fn queue_popover_open(&self) -> bool {
        self.queue_popover_open
    }

    /// Opens or closes the floating Export Queue panel. Closing the panel when no batches
    /// are active acknowledges any finished-batch notification badge.
    pub fn set_queue_popover_open(&mut self, open: bool) {
        let was_open = self.queue_popover_open;
        self.queue_popover_open = open;
        if was_open
            && !open
            && let Ok(mut q) = self.queue.lock()
        {
            let active = q.worker_active
                || !q.pending.is_empty()
                || q.batches.iter().any(|b| b.state.is_active());
            if !active {
                q.has_unacknowledged_notice = false;
            }
        }
    }

    /// Returns a thread-safe snapshot of the active export progress.
    pub fn progress_snapshot(&self) -> ExportProgress {
        self.progress.lock().map(|p| p.clone()).unwrap_or_default()
    }

    /// Signals the currently active background export batch to stop before the next file.
    pub fn request_cancel(&self) {
        self.cancel_flag.store(true, Ordering::Release);
        if let Ok(mut q) = self.queue.lock() {
            if let Some(running) = q
                .batches
                .iter()
                .find(|b| b.state == ExportBatchState::Running)
            {
                running.cancel_flag.store(true, Ordering::Release);
            } else if let Some(first_queued_id) = q
                .batches
                .iter()
                .find(|b| b.state == ExportBatchState::Queued)
                .map(|b| b.id)
            {
                cancel_batch_locked(&mut q, first_queued_id);
            }
        }
    }

    /// Enqueues an export batch onto the FIFO background queue using `self.settings`,
    /// `self.include_compose_layers`, and `self.multi_crop` (when enabled).
    ///
    /// If no worker thread is running, spawns a single background worker that initializes
    /// one `HeadlessGpu` sharing `lens_db`, renders each target at full resolution in 16-bit
    /// sRGB, and drains all queued batches sequentially so VRAM usage stays bounded.
    pub fn start_export_batch(
        &mut self,
        jobs: Vec<ExportJobTarget>,
        lens_db: Arc<LensDatabase>,
        ctx: egui::Context,
    ) {
        let settings = self.settings.clone();
        let include_compose_layers = self.include_compose_layers;
        let multi_crop = self.snapshot_multi_crop_plan();
        self.start_export_batch_with_settings(
            jobs,
            settings,
            include_compose_layers,
            multi_crop,
            lens_db,
            ctx,
        );
    }

    /// Enqueues an export batch with explicit snapshotted `settings`, `include_compose_layers`,
    /// and optional `multi_crop` plan.
    pub fn start_export_batch_with_settings(
        &mut self,
        jobs: Vec<ExportJobTarget>,
        settings: ExportSettings,
        include_compose_layers: bool,
        multi_crop: Option<MultiCropPlan>,
        lens_db: Arc<LensDatabase>,
        ctx: egui::Context,
    ) {
        if jobs.is_empty() {
            if !self.is_running()
                && let Ok(mut p) = self.progress.lock()
            {
                *p = ExportProgress::new(0);
                p.mark_finished();
            }
            return;
        }

        let Some(spawn_worker) = self.enqueue_batch_with_multi_crop_internal(
            jobs,
            settings,
            include_compose_layers,
            multi_crop,
            lens_db,
            ctx.clone(),
        ) else {
            return;
        };

        if spawn_worker {
            let queue = Arc::clone(&self.queue);
            let progress = Arc::clone(&self.progress);
            if let Err(err) = std::thread::Builder::new()
                .name("rawr-export-worker".to_owned())
                .spawn(move || {
                    run_export_queue_worker_gpu(queue, progress);
                })
            {
                error!("Failed to spawn background export worker thread: {err}");
                if let Ok(mut q) = self.queue.lock() {
                    q.worker_active = false;
                }
                self.is_running = false;
            }
        } else {
            ctx.request_repaint();
        }
    }

    /// Appends a batch to the shared FIFO queue using `self.settings` and
    /// `self.include_compose_layers`. Returns `Some(true)` if the caller should spawn
    /// the background worker thread, `Some(false)` if an existing worker will drain it.
    #[cfg(test)]
    pub(super) fn enqueue_batch_internal(
        &mut self,
        jobs: Vec<ExportJobTarget>,
        lens_db: Arc<LensDatabase>,
        ctx: egui::Context,
    ) -> Option<bool> {
        let settings = self.settings.clone();
        let include_compose_layers = self.include_compose_layers;
        let multi_crop = self.snapshot_multi_crop_plan();
        self.enqueue_batch_with_multi_crop_internal(
            jobs,
            settings,
            include_compose_layers,
            multi_crop,
            lens_db,
            ctx,
        )
    }

    /// Appends a batch with explicit `settings`, `include_compose_layers`, and optional
    /// `multi_crop` plan to the shared FIFO queue, planning collision-free, source-protecting
    /// output paths for every deliverable upfront.
    fn enqueue_batch_with_multi_crop_internal(
        &mut self,
        mut jobs: Vec<ExportJobTarget>,
        settings: ExportSettings,
        include_compose_layers: bool,
        multi_crop: Option<MultiCropPlan>,
        lens_db: Arc<LensDatabase>,
        ctx: egui::Context,
    ) -> Option<bool> {
        let photo_count = jobs.len();
        if photo_count == 0 {
            return None;
        }

        let active_plan = multi_crop.filter(|p| p.enabled);
        let variant_tags: Option<Vec<String>> = active_plan.as_ref().map(|plan| {
            plan.enabled_variants()
                .into_iter()
                .map(|v| v.effective_suffix())
                .collect()
        });

        let format_label = format!(
            "{} ({})",
            short_format_name(settings.format),
            short_color_space_name(settings.color_space)
        );
        let output_dir = settings.output_dir.clone();
        let cancel_flag = Arc::new(AtomicBool::new(false));

        if let Some(tags) = &variant_tags
            && tags.is_empty()
        {
            let label = build_batch_label(&jobs, &settings, &format_label, Some(0));
            if let Ok(mut q) = self.queue.lock() {
                let batch_id = q.next_batch_id;
                q.next_batch_id = q.next_batch_id.saturating_add(1);
                q.batches.push(ExportBatchStatus {
                    id: batch_id,
                    label,
                    output_dir,
                    format_label,
                    total: photo_count,
                    completed: photo_count,
                    succeeded: 0,
                    current_file: String::new(),
                    errors: vec![
                        tr("Multi-Crop requires at least one enabled aspect ratio.").to_owned(),
                    ],
                    state: ExportBatchState::CompletedWithErrors,
                    cancel_flag,
                });
                q.has_unacknowledged_notice = true;
            }
            ctx.request_repaint();
            return None;
        }

        let total = match &variant_tags {
            Some(tags) => photo_count.saturating_mul(tags.len()),
            None => photo_count,
        };
        let label = build_batch_label(
            &jobs,
            &settings,
            &format_label,
            variant_tags.as_ref().map(Vec::len),
        );

        let plan_inputs: Vec<ExportDestinationInput<'_>> = jobs
            .iter()
            .map(|j| ExportDestinationInput {
                source_name: &j.source_name,
                source_path: j.path.as_deref(),
            })
            .collect();

        // Perform all filesystem destination planning OUTSIDE the queue mutex so slow or
        // unresponsive storage never blocks worker threads or UI status polling. Re-validate
        // `reservation_gen` when re-acquiring the mutex to ensure zero reservation races.
        let (batch_id, should_spawn) = loop {
            let (snap_gen, pre_reserved) = {
                let Ok(q) = self.queue.lock() else {
                    return None;
                };
                let reserved: Vec<PathBuf> = q
                    .active_batch_outputs
                    .values()
                    .flat_map(|paths| paths.iter().cloned())
                    .collect();
                (q.reservation_gen, reserved)
            };

            let planned_res = match &variant_tags {
                Some(tags) => try_plan_multi_crop_export_paths_with_reserved(
                    &plan_inputs,
                    tags,
                    &settings,
                    &pre_reserved,
                )
                .map(PlannedBatchDestinations::MultiCrop),
                None => try_plan_batch_export_paths_with_reserved(
                    &plan_inputs,
                    &settings,
                    &pre_reserved,
                )
                .map(PlannedBatchDestinations::Single),
            };

            let Ok(mut q) = self.queue.lock() else {
                return None;
            };
            match planned_res {
                Ok(destinations) => {
                    if q.reservation_gen != snap_gen {
                        continue;
                    }
                    let (batch_claimed_outputs, planned_multi_crop_outputs) = match destinations {
                        PlannedBatchDestinations::Single(planned_paths) => {
                            let mut claimed = Vec::with_capacity(jobs.len());
                            for (job, dest) in jobs.iter_mut().zip(planned_paths) {
                                let final_dest =
                                    job.planned_output_path.get_or_insert(dest).clone();
                                claimed.push(final_dest);
                            }
                            (claimed, Vec::new())
                        }
                        PlannedBatchDestinations::MultiCrop(matrix) => {
                            let claimed: Vec<PathBuf> = matrix.iter().flatten().cloned().collect();
                            (claimed, matrix)
                        }
                    };

                    let batch_id = q.next_batch_id;
                    q.next_batch_id = q.next_batch_id.saturating_add(1);
                    q.reservation_gen = q.reservation_gen.wrapping_add(1);
                    q.active_batch_outputs
                        .insert(batch_id, batch_claimed_outputs);

                    q.batches.push(ExportBatchStatus {
                        id: batch_id,
                        label,
                        output_dir,
                        format_label,
                        total,
                        completed: 0,
                        succeeded: 0,
                        current_file: String::new(),
                        errors: Vec::new(),
                        state: ExportBatchState::Queued,
                        cancel_flag: Arc::clone(&cancel_flag),
                    });

                    q.pending.push_back(QueuedExportBatch {
                        id: batch_id,
                        jobs,
                        settings,
                        include_compose_layers,
                        multi_crop: active_plan,
                        planned_multi_crop_outputs,
                        lens_db,
                        ctx,
                        cancel_flag,
                    });

                    let should_spawn = !q.worker_active;
                    if should_spawn {
                        q.worker_active = true;
                        self.cancel_flag.store(false, Ordering::Release);
                        if let Ok(mut p) = self.progress.lock() {
                            *p = ExportProgress::new(total);
                        }
                    }
                    break (batch_id, should_spawn);
                }
                Err(err) => {
                    let batch_id = q.next_batch_id;
                    q.next_batch_id = q.next_batch_id.saturating_add(1);
                    q.batches.push(ExportBatchStatus {
                        id: batch_id,
                        label,
                        output_dir,
                        format_label,
                        total,
                        completed: total,
                        succeeded: 0,
                        current_file: String::new(),
                        errors: vec![tr_format!("Failed to plan export destinations: {0}", err)],
                        state: ExportBatchState::CompletedWithErrors,
                        cancel_flag,
                    });
                    q.has_unacknowledged_notice = true;
                    ctx.request_repaint();
                    return None;
                }
            }
        };
        let _ = batch_id;
        self.is_running = true;
        Some(should_spawn)
    }
}

enum PlannedBatchDestinations {
    Single(Vec<PathBuf>),
    MultiCrop(Vec<Vec<PathBuf>>),
}

fn cancel_batch_locked(q: &mut ExportQueueShared, batch_id: u64) {
    let Some(status) = q.batches.iter_mut().find(|b| b.id == batch_id) else {
        return;
    };
    match status.state {
        ExportBatchState::Queued => {
            status.cancel_flag.store(true, Ordering::Release);
            status.state = ExportBatchState::Cancelled;
            status.current_file = tr("Cancelled").to_owned();
            q.pending.retain(|item| item.id != batch_id);
            q.active_batch_outputs.remove(&batch_id);
            prune_finished_batches_locked(q, MAX_FINISHED_BATCH_HISTORY);
        }
        ExportBatchState::Running => {
            status.cancel_flag.store(true, Ordering::Release);
        }
        ExportBatchState::Completed
        | ExportBatchState::CompletedWithErrors
        | ExportBatchState::Cancelled => {}
    }
}

pub(super) fn prune_finished_batches_locked(q: &mut ExportQueueShared, max_finished: usize) {
    let mut finished_count = q.batches.iter().filter(|b| b.state.is_finished()).count();
    while finished_count > max_finished {
        if let Some(pos) = q.batches.iter().position(|b| b.state.is_finished()) {
            q.batches.remove(pos);
            finished_count -= 1;
        } else {
            break;
        }
    }
}

fn short_format_name(format: ExportFormat) -> &'static str {
    match format {
        ExportFormat::Jpeg => "JPEG",
        ExportFormat::JpegHdrGainMap => "JPEG HDR",
        ExportFormat::Avif => "AVIF",
        ExportFormat::AvifHdr10 => "AVIF HDR10",
        ExportFormat::Png => "PNG",
        ExportFormat::Tiff16 => tr("TIFF 16-bit"),
        ExportFormat::Tiff16Hdr => "TIFF HDR",
        ExportFormat::Tiff8 => tr("TIFF 8-bit"),
        ExportFormat::Psd16 => tr("PSD 16-bit"),
        ExportFormat::DngLinear => "Linear DNG",
        ExportFormat::WebP => "WebP",
    }
}

fn short_color_space_name(cs: OutputColorSpace) -> &'static str {
    match cs {
        OutputColorSpace::Srgb => "sRGB",
        OutputColorSpace::DisplayP3 => "Display P3",
        OutputColorSpace::AdobeRgb => "Adobe RGB",
        OutputColorSpace::Rec2020 => "Rec.2020",
        OutputColorSpace::ProPhotoRgb => "ProPhoto",
    }
}

fn build_batch_label(
    jobs: &[ExportJobTarget],
    settings: &ExportSettings,
    format_label: &str,
    multi_crop_ratios: Option<usize>,
) -> String {
    if let Some(ratio_count) = multi_crop_ratios {
        if jobs.len() == 1 {
            tr_format!(
                "{0} ({1} crops) - {2}",
                jobs[0].source_name,
                ratio_count,
                short_format_name(settings.format)
            )
        } else {
            tr_format!(
                "{0} photos ({1} crops) - {2}",
                jobs.len(),
                jobs.len().saturating_mul(ratio_count),
                format_label
            )
        }
    } else if jobs.len() == 1 {
        format!(
            "{} - {}",
            jobs[0].source_name,
            short_format_name(settings.format)
        )
    } else {
        tr_format!("{0} photos - {1}", jobs.len(), format_label)
    }
}
