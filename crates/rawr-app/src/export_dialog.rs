//! Color-managed Export Dialog & Background Batch Queue for `rawr` (Phase 3).
//!
//! Renders full-resolution 16-bit sRGB pixels through a dedicated headless `wgpu`
//! pipeline (`rawr_gpu::HeadlessGpu`) for 100% WYSIWYG parity with the live Develop
//! canvas, then pipes the buffer through `rawr_export::export_rendered_image_with_metadata`
//! for 16-bit Lanczos3 resizing, output sharpening, `moxcms` ICC conversion, EXIF/XMP
//! metadata embedding, and atomic writes.

use crate::i18n::tr;
use crate::theme;
use egui::{Align, Align2, Color32, CornerRadius, Margin, RichText, ScrollArea, Stroke, Vec2};
use rawr_color::OutputColorSpace;
use rawr_core::{EditRecipe, PhotoMetadata};
use rawr_decode::{DecodeChain, DecodedImage};
use rawr_export::{
    ExportFormat, ExportPreset, ExportProgress, ExportSettings, ExportSourceMetadata,
    MetadataPolicy, OutputSharpening, RenderedImageBuffer, ResizeMode, WatermarkMode,
    WatermarkPosition, all_export_presets, delete_export_preset,
    export_rendered_image_with_metadata, extract_source_exif_bytes, render_filename_template,
    save_export_preset,
};
use rawr_gpu::HeadlessGpu;
use rawr_optics::LensDatabase;
use rayon::prelude::*;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tracing::{error, info, warn};

/// Maximum number of finished export batches retained in queue history.
const MAX_FINISHED_BATCH_HISTORY: usize = 20;

/// Single photo export work item (disk RAW/image or in-memory synthetic RAW).
pub struct ExportJobTarget {
    pub source_name: String,
    pub path: Option<PathBuf>,
    pub in_memory: Option<Arc<DecodedImage>>,
    pub recipe: EditRecipe,
    pub metadata: Option<ExportSourceMetadata>,
}

/// Target photo scope for an export batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExportScope {
    #[default]
    Current,
    Selected,
    AllFiltered,
}

/// Lifecycle state for an individual background export batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportBatchState {
    Queued,
    Running,
    Completed,
    CompletedWithErrors,
    Cancelled,
}

impl ExportBatchState {
    /// Returns true while this batch is waiting in the queue or actively rendering.
    pub fn is_active(self) -> bool {
        matches!(self, Self::Queued | Self::Running)
    }

    /// Returns true once this batch has reached a terminal state.
    pub fn is_finished(self) -> bool {
        !self.is_active()
    }

    /// Short ASCII status badge label for queue cards.
    pub fn label(self) -> &'static str {
        match self {
            Self::Queued => "Queued",
            Self::Running => "Running",
            Self::Completed => "Done",
            Self::CompletedWithErrors => "Errors",
            Self::Cancelled => "Cancelled",
        }
    }
}

/// Snapshot of a queued, running, or recently finished export batch.
#[derive(Debug, Clone)]
pub struct ExportBatchStatus {
    pub id: u64,
    pub label: String,
    pub output_dir: PathBuf,
    pub format_label: String,
    pub total: usize,
    pub completed: usize,
    pub succeeded: usize,
    pub current_file: String,
    pub errors: Vec<String>,
    pub state: ExportBatchState,
    pub cancel_flag: Arc<AtomicBool>,
}

impl ExportBatchStatus {
    /// Completion fraction in `[0.0, 1.0]` for progress bars and top-bar pill fill.
    pub fn fraction(&self) -> f32 {
        if self.total == 0 {
            if self.state.is_finished() { 1.0 } else { 0.0 }
        } else {
            (self.completed as f32 / self.total as f32).clamp(0.0, 1.0)
        }
    }
}

struct QueuedExportBatch {
    id: u64,
    jobs: Vec<ExportJobTarget>,
    settings: ExportSettings,
    include_compose_layers: bool,
    lens_db: Arc<LensDatabase>,
    ctx: egui::Context,
    cancel_flag: Arc<AtomicBool>,
}

struct ExportQueueShared {
    next_batch_id: u64,
    pending: VecDeque<QueuedExportBatch>,
    batches: Vec<ExportBatchStatus>,
    worker_active: bool,
    has_unacknowledged_notice: bool,
}

impl ExportQueueShared {
    fn new() -> Self {
        Self {
            next_batch_id: 1,
            pending: VecDeque::new(),
            batches: Vec::new(),
            worker_active: false,
            has_unacknowledged_notice: false,
        }
    }
}

/// Modal state & non-blocking multi-batch background queue handle for the Export Photos dialog.
pub struct ExportDialogState {
    pub open: bool,
    pub settings: ExportSettings,
    pub include_compose_layers: bool,
    pub scope: ExportScope,
    pub presets_dir: PathBuf,
    pub export_presets: Vec<ExportPreset>,
    pub active_preset_id: Option<String>,
    pub new_preset_name: String,
    pub show_save_preset_row: bool,
    pub last_preset_error: Option<String>,
    progress: Arc<Mutex<ExportProgress>>,
    cancel_flag: Arc<AtomicBool>,
    is_running: bool,
    queue: Arc<Mutex<ExportQueueShared>>,
    queue_popover_open: bool,
}

impl Default for ExportDialogState {
    fn default() -> Self {
        Self::new()
    }
}

// Output sharpening targets a physical display. "Screen" is also a layer blend mode.
fn sharpening_label(mode: OutputSharpening) -> &'static str {
    match mode {
        OutputSharpening::Screen => tr("Display"),
        _ => tr(mode.label()),
    }
}

impl ExportDialogState {
    pub fn new() -> Self {
        let presets_dir = rawr_platform::AppPaths::discover()
            .map(|p| p.export_presets_dir())
            .unwrap_or_else(|_| PathBuf::from("export_presets"));
        let export_presets = all_export_presets(&presets_dir);

        Self {
            open: false,
            settings: ExportSettings::default(),
            include_compose_layers: true,
            scope: ExportScope::Current,
            presets_dir,
            export_presets,
            active_preset_id: None,
            new_preset_name: String::new(),
            show_save_preset_row: false,
            last_preset_error: None,
            progress: Arc::new(Mutex::new(ExportProgress::default())),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            is_running: false,
            queue: Arc::new(Mutex::new(ExportQueueShared::new())),
            queue_popover_open: false,
        }
    }

    /// Reloads built-in and user-saved named export presets from `self.presets_dir`.
    pub fn reload_presets(&mut self) {
        self.export_presets = all_export_presets(&self.presets_dir);
        if let Some(active_id) = &self.active_preset_id
            && !self.export_presets.iter().any(|p| &p.id == active_id)
        {
            self.active_preset_id = None;
        }
    }

    /// Applies the named export preset matching `id` onto `self.settings` while
    /// preserving the user's current `output_dir`.
    pub fn apply_preset_by_id(&mut self, id: &str) -> bool {
        let Some(preset) = self.export_presets.iter().find(|p| p.id == id) else {
            return false;
        };
        let preserved_output_dir = self.settings.output_dir.clone();
        self.settings = preset.settings.clone();
        self.settings.output_dir = preserved_output_dir;
        self.active_preset_id = Some(preset.id.clone());
        true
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

    /// Enqueues an export batch onto the FIFO background queue using `self.settings`
    /// and `self.include_compose_layers`.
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
        self.start_export_batch_with_settings(jobs, settings, include_compose_layers, lens_db, ctx);
    }

    /// Enqueues an export batch onto the FIFO background queue with explicit snapshotted
    /// `settings` and `include_compose_layers` so subsequent UI mutations cannot alter an
    /// already-prepared batch.
    pub fn start_export_batch_with_settings(
        &mut self,
        jobs: Vec<ExportJobTarget>,
        settings: ExportSettings,
        include_compose_layers: bool,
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

        let Some(spawn_worker) = self.enqueue_batch_with_settings_internal(
            jobs,
            settings,
            include_compose_layers,
            lens_db,
            ctx.clone(),
        ) else {
            return;
        };

        if spawn_worker {
            let queue = Arc::clone(&self.queue);
            let progress = Arc::clone(&self.progress);
            std::thread::spawn(move || {
                let mut gpu: Option<HeadlessGpu> = None;
                let decoder = DecodeChain::new();
                run_export_queue_worker_with(
                    queue,
                    progress,
                    |batch_lens_db, settings, include_compose_layers, idx, job| {
                        if gpu.is_none() {
                            match HeadlessGpu::with_lens_db(Arc::clone(batch_lens_db)) {
                                Ok(initialized) => gpu = Some(initialized),
                                Err(err) => {
                                    error!("Headless GPU initialization failed for export: {err}");
                                    return Err(tr_format!("GPU initialization failed: {0}", err));
                                }
                            }
                        }
                        let gpu_ref = gpu.as_mut().expect("HeadlessGpu initialized above");
                        execute_gpu_export_job(
                            gpu_ref,
                            &decoder,
                            settings,
                            include_compose_layers,
                            idx,
                            job,
                        )
                    },
                );
            });
        } else {
            ctx.request_repaint();
        }
    }

    /// Appends a batch to the shared FIFO queue using `self.settings` and
    /// `self.include_compose_layers`. Returns `Some(true)` if the caller should spawn
    /// the background worker thread, `Some(false)` if an existing worker will drain it.
    #[cfg(test)]
    fn enqueue_batch_internal(
        &mut self,
        jobs: Vec<ExportJobTarget>,
        lens_db: Arc<LensDatabase>,
        ctx: egui::Context,
    ) -> Option<bool> {
        let settings = self.settings.clone();
        let include_compose_layers = self.include_compose_layers;
        self.enqueue_batch_with_settings_internal(
            jobs,
            settings,
            include_compose_layers,
            lens_db,
            ctx,
        )
    }

    /// Appends a batch with explicit `settings` and `include_compose_layers` to the shared
    /// FIFO queue.
    fn enqueue_batch_with_settings_internal(
        &mut self,
        jobs: Vec<ExportJobTarget>,
        settings: ExportSettings,
        include_compose_layers: bool,
        lens_db: Arc<LensDatabase>,
        ctx: egui::Context,
    ) -> Option<bool> {
        let total = jobs.len();
        if total == 0 {
            return None;
        }

        let format_label = format!(
            "{} ({})",
            short_format_name(settings.format),
            short_color_space_name(settings.color_space)
        );
        let label = build_batch_label(&jobs, &settings, &format_label);
        let output_dir = settings.output_dir.clone();
        let cancel_flag = Arc::new(AtomicBool::new(false));

        let Ok(mut q) = self.queue.lock() else {
            return None;
        };

        let batch_id = q.next_batch_id;
        q.next_batch_id = q.next_batch_id.saturating_add(1);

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
        self.is_running = true;
        Some(should_spawn)
    }

    /// Renders a sleek, ultra-compact darkroom studio pill for the 34px top bar.
    ///
    /// Uses strictly ASCII text so it never wraps or hits missing Unicode glyphs.
    /// Clicking toggles the floating Export Queue panel.
    pub fn render_top_bar_pill(&mut self, ui: &mut egui::Ui) {
        let batches = self.batch_statuses();
        let running = batches
            .iter()
            .find(|b| b.state == ExportBatchState::Running)
            .or_else(|| batches.iter().find(|b| b.state == ExportBatchState::Queued));
        let queued_extra = batches
            .iter()
            .filter(|b| b.state == ExportBatchState::Queued)
            .count()
            .saturating_sub(usize::from(
                running.is_some_and(|b| b.state == ExportBatchState::Queued),
            ));

        let (label, dot_color, progress_frac, hover_text) = if let Some(active) = running {
            let pct = (active.fraction() * 100.0).round() as u32;
            let text = if queued_extra > 0 {
                tr_format!(
                    "Export {0}/{1} ({2}%) Q+{3}",
                    active.completed,
                    active.total,
                    pct,
                    queued_extra
                )
            } else {
                tr_format!("Export {0}/{1} ({2}%)", active.completed, active.total, pct)
            };
            let hover = if active.current_file.is_empty() {
                tr_format!(
                    "{0} - Initializing export worker (click to open Export Queue)",
                    active.label
                )
            } else {
                tr_format!(
                    "{0} - Processing {1} (click to open Export Queue)",
                    active.label,
                    active.current_file
                )
            };
            (
                text,
                Color32::from_rgb(130, 170, 255),
                Some(active.fraction()),
                hover,
            )
        } else {
            let finished: Vec<&ExportBatchStatus> =
                batches.iter().filter(|b| b.state.is_finished()).collect();
            let total_errors: usize = finished.iter().map(|b| b.errors.len()).sum();
            let total_succeeded: usize = finished.iter().map(|b| b.succeeded).sum();
            let any_cancelled = finished
                .iter()
                .any(|b| b.state == ExportBatchState::Cancelled);

            if total_errors > 0 {
                (
                    tr_format!("Export {0} err", total_errors),
                    Color32::from_rgb(234, 179, 8),
                    None,
                    tr_format!(
                        "{0} exported, {1} error(s) (click to inspect)",
                        total_succeeded,
                        total_errors
                    ),
                )
            } else if total_succeeded > 0 {
                (
                    tr_format!("Exported {0}", total_succeeded),
                    Color32::from_rgb(34, 197, 94),
                    None,
                    tr_format!(
                        "{0} photo(s) exported (click to open Export Queue)",
                        total_succeeded
                    ),
                )
            } else if any_cancelled {
                (
                    tr("Export cancelled").to_owned(),
                    theme::TEXT_MUTED,
                    None,
                    tr("Export cancelled (click to open Export Queue)").to_owned(),
                )
            } else {
                (
                    tr("Export Queue").to_owned(),
                    theme::TEXT_MUTED,
                    None,
                    tr("Open background Export Queue").to_owned(),
                )
            }
        };

        let text_color = if self.queue_popover_open {
            Color32::WHITE
        } else {
            theme::TEXT_PRIMARY
        };
        let galley =
            ui.painter()
                .layout_no_wrap(label, egui::FontId::proportional(11.0), text_color);

        let pill_height = 22.0;
        let left_pad = 8.0;
        let dot_diameter = 6.0;
        let dot_gap = 6.0;
        let right_pad = 8.0;
        let pill_width = left_pad + dot_diameter + dot_gap + galley.size().x + right_pad;

        let (rect, response) =
            ui.allocate_exact_size(Vec2::new(pill_width, pill_height), egui::Sense::click());

        let bg_fill = if self.queue_popover_open || response.hovered() {
            theme::BG_SURFACE_HOVER
        } else {
            theme::BG_CONTROL
        };
        let border_color = if self.queue_popover_open || response.hovered() {
            Color32::from_gray(104)
        } else {
            theme::BORDER_SUBTLE
        };

        let radius = CornerRadius::same(11);
        let painter = ui.painter();
        painter.rect_filled(rect, radius, bg_fill);

        if let Some(frac) = progress_frac {
            let fill_w = (rect.width() * frac.clamp(0.0, 1.0)).max(0.0);
            if fill_w > 1.0 {
                let fill_rect =
                    egui::Rect::from_min_size(rect.min, Vec2::new(fill_w, rect.height()));
                painter.with_clip_rect(fill_rect).rect_filled(
                    rect,
                    radius,
                    Color32::from_rgba_unmultiplied(92, 130, 210, 56),
                );
            }
        }

        painter.rect_stroke(
            rect,
            radius,
            Stroke::new(1.0, border_color),
            egui::StrokeKind::Inside,
        );

        let dot_center = egui::pos2(rect.left() + left_pad + dot_diameter * 0.5, rect.center().y);
        painter.circle_filled(dot_center, dot_diameter * 0.5, dot_color);

        let text_pos = egui::pos2(
            rect.left() + left_pad + dot_diameter + dot_gap,
            rect.center().y - galley.size().y * 0.5,
        );
        painter.galley(text_pos, galley, text_color);

        if response.on_hover_text(hover_text).clicked() {
            self.set_queue_popover_open(!self.queue_popover_open);
        }
    }

    /// Renders the compact floating **Export Queue** panel when open.
    pub fn show_queue_panel(&mut self, ctx: &egui::Context) {
        if !self.queue_popover_open {
            return;
        }

        let mut popover_open = self.queue_popover_open;
        let batches = self.batch_statuses();
        let running_count = batches
            .iter()
            .filter(|b| b.state == ExportBatchState::Running)
            .count();
        let queued_count = batches
            .iter()
            .filter(|b| b.state == ExportBatchState::Queued)
            .count();
        let finished_count = batches.iter().filter(|b| b.state.is_finished()).count();

        let mut cancel_ids: Vec<u64> = Vec::new();
        let mut open_dirs: Vec<PathBuf> = Vec::new();
        let mut clear_finished = false;
        let mut open_new_export = false;

        let window_frame = egui::Frame::window(&ctx.global_style())
            .fill(theme::BG_PANEL)
            .stroke(Stroke::new(1.0, Color32::from_gray(72)));

        egui::Window::new(tr("Export Queue"))
            .open(&mut popover_open)
            .anchor(Align2::RIGHT_TOP, Vec2::new(-12.0, 40.0))
            .collapsible(false)
            .resizable(false)
            .frame(window_frame)
            .default_width(390.0)
            .show(ctx, |ui| {
                ui.set_min_width(374.0);
                ui.set_max_width(374.0);

                ui.horizontal(|ui| {
                    let summary = if running_count > 0 && queued_count > 0 {
                        tr_format!("{0} running, {1} queued", running_count, queued_count)
                    } else if running_count > 0 {
                        tr_format!("{0} running", running_count)
                    } else if queued_count > 0 {
                        tr_format!("{0} queued", queued_count)
                    } else if finished_count > 0 {
                        tr_format!("{0} finished", finished_count)
                    } else {
                        tr("Queue idle").to_owned()
                    };
                    ui.label(RichText::new(summary).size(11.0).color(theme::TEXT_MUTED));

                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        if ui.small_button(tr("New Export...")).clicked() {
                            open_new_export = true;
                        }
                        if ui
                            .add_enabled(
                                finished_count > 0,
                                egui::Button::new(tr("Clear Finished")).small(),
                            )
                            .clicked()
                        {
                            clear_finished = true;
                        }
                    });
                });

                ui.add_space(6.0);
                ui.separator();
                ui.add_space(6.0);

                if batches.is_empty() {
                    ui.label(
                        RichText::new(tr(
                            "No export batches yet. Click New Export... to queue a batch.",
                        ))
                        .size(11.5)
                        .color(theme::TEXT_MUTED),
                    );
                    return;
                }

                // Order: Running first, Queued in FIFO order, then recent finished newest-first.
                let mut ordered: Vec<&ExportBatchStatus> = Vec::with_capacity(batches.len());
                ordered.extend(
                    batches
                        .iter()
                        .filter(|b| b.state == ExportBatchState::Running),
                );
                ordered.extend(
                    batches
                        .iter()
                        .filter(|b| b.state == ExportBatchState::Queued),
                );
                ordered.extend(batches.iter().rev().filter(|b| b.state.is_finished()));

                ScrollArea::vertical()
                    .id_salt("rawr_export_queue_panel_scroll")
                    .max_height(360.0)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        for batch in ordered {
                            egui::Frame::new()
                                .fill(theme::BG_SURFACE)
                                .corner_radius(CornerRadius::same(4))
                                .inner_margin(Margin::same(8))
                                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                                .show(ui, |ui| {
                                    ui.set_width(350.0);

                                    // Row 1: Batch label + state badge
                                    ui.horizontal(|ui| {
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(&batch.label)
                                                    .strong()
                                                    .size(11.5)
                                                    .color(theme::TEXT_PRIMARY),
                                            )
                                            .truncate(),
                                        )
                                        .on_hover_text(
                                            format!("{} [{}]", batch.label, batch.format_label),
                                        );

                                        ui.with_layout(
                                            egui::Layout::right_to_left(Align::Center),
                                            |ui| {
                                                let (badge_text, badge_color) = match batch.state {
                                                    ExportBatchState::Running => (
                                                        tr(batch.state.label()).to_owned(),
                                                        Color32::from_rgb(130, 170, 255),
                                                    ),
                                                    ExportBatchState::Queued => (
                                                        tr(batch.state.label()).to_owned(),
                                                        theme::TEXT_MUTED,
                                                    ),
                                                    ExportBatchState::Completed => (
                                                        tr(batch.state.label()).to_owned(),
                                                        Color32::from_rgb(34, 197, 94),
                                                    ),
                                                    ExportBatchState::CompletedWithErrors => (
                                                        tr_format!("{0} err", batch.errors.len()),
                                                        Color32::from_rgb(234, 179, 8),
                                                    ),
                                                    ExportBatchState::Cancelled => (
                                                        tr(batch.state.label()).to_owned(),
                                                        theme::TEXT_MUTED,
                                                    ),
                                                };
                                                ui.label(
                                                    RichText::new(badge_text)
                                                        .size(10.5)
                                                        .strong()
                                                        .color(badge_color),
                                                );
                                            },
                                        );
                                    });

                                    ui.add_space(4.0);

                                    // Row 2: Progress bar
                                    let pct = (batch.fraction() * 100.0).round() as u32;
                                    ui.add(
                                        egui::ProgressBar::new(batch.fraction())
                                            .desired_height(14.0)
                                            .text(format!(
                                                "{}/{} ({pct}%)",
                                                batch.completed, batch.total
                                            )),
                                    );

                                    ui.add_space(4.0);

                                    // Row 3: Current file / status line
                                    let subtitle = match batch.state {
                                        ExportBatchState::Running => {
                                            if batch.current_file.is_empty() {
                                                tr("Initializing GPU...").to_owned()
                                            } else {
                                                tr_format!("Processing: {0}", batch.current_file)
                                            }
                                        }
                                        ExportBatchState::Queued => {
                                            tr_format!(
                                                "Waiting in queue ({0} photo(s))",
                                                batch.total
                                            )
                                        }
                                        ExportBatchState::Completed => {
                                            tr_format!(
                                                "Exported {0}/{1} photo(s)",
                                                batch.succeeded,
                                                batch.total
                                            )
                                        }
                                        ExportBatchState::CompletedWithErrors => {
                                            tr_format!(
                                                "Exported {0}/{1} ({2} error(s))",
                                                batch.succeeded,
                                                batch.total,
                                                batch.errors.len()
                                            )
                                        }
                                        ExportBatchState::Cancelled => {
                                            tr_format!(
                                                "Cancelled ({0}/{1} exported)",
                                                batch.succeeded,
                                                batch.total
                                            )
                                        }
                                    };
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(&subtitle)
                                                .size(10.5)
                                                .color(theme::TEXT_MUTED),
                                        )
                                        .truncate(),
                                    )
                                    .on_hover_text(&subtitle);

                                    if !batch.errors.is_empty() {
                                        ui.add_space(3.0);
                                        for err in batch.errors.iter().take(3) {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(format!("- {err}"))
                                                        .size(10.0)
                                                        .color(Color32::from_rgb(248, 113, 113)),
                                                )
                                                .truncate(),
                                            )
                                            .on_hover_text(err);
                                        }
                                        if batch.errors.len() > 3 {
                                            ui.label(
                                                RichText::new(tr_format!(
                                                    "... and {0} more error(s)",
                                                    batch.errors.len() - 3
                                                ))
                                                .size(10.0)
                                                .color(theme::TEXT_MUTED),
                                            );
                                        }
                                    }

                                    ui.add_space(5.0);

                                    // Row 4: Destination path + per-batch actions
                                    ui.horizontal(|ui| {
                                        let dir_str = batch.output_dir.display().to_string();
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(&dir_str)
                                                    .monospace()
                                                    .size(10.0)
                                                    .color(theme::TEXT_MUTED),
                                            )
                                            .truncate(),
                                        )
                                        .on_hover_text(&dir_str);

                                        ui.with_layout(
                                            egui::Layout::right_to_left(Align::Center),
                                            |ui| {
                                                if batch.state.is_active()
                                                    && ui
                                                        .small_button(tr("Cancel"))
                                                        .on_hover_text(tr(
                                                            "Cancel this export batch",
                                                        ))
                                                        .clicked()
                                                {
                                                    cancel_ids.push(batch.id);
                                                }
                                                if !batch.output_dir.as_os_str().is_empty()
                                                    && ui
                                                        .small_button(tr("Open Folder"))
                                                        .on_hover_text(
                                                            batch.output_dir.display().to_string(),
                                                        )
                                                        .clicked()
                                                {
                                                    open_dirs.push(batch.output_dir.clone());
                                                }
                                            },
                                        );
                                    });
                                });
                            ui.add_space(6.0);
                        }
                    });
            });

        for id in cancel_ids {
            self.cancel_batch(id);
        }
        for dir in open_dirs {
            open_folder_in_file_manager(&dir);
        }
        if clear_finished {
            self.clear_finished_batches();
        }
        if open_new_export {
            self.open = true;
        }
        if !popover_open {
            self.set_queue_popover_open(false);
        }
    }

    /// Renders the centered `Export Photos` modal window with 3-way scope selection
    /// (`Current`, `Selected`, `AllFiltered`) and text/image watermark controls.
    /// Returns `Some(self.scope)` on the frame the user clicks **Export**.
    pub fn show_export_window_scoped(
        &mut self,
        ctx: &egui::Context,
        active_target_name: &str,
        selected_count: usize,
        filtered_count: usize,
    ) -> Option<ExportScope> {
        let running = self.is_running();
        let snap = self.progress_snapshot();
        let batches = self.batch_statuses();
        let queued_batches = batches
            .iter()
            .filter(|b| b.state == ExportBatchState::Queued)
            .count();
        let last_finished_output_dir = batches
            .iter()
            .rev()
            .find(|b| b.state.is_finished())
            .map(|b| b.output_dir.clone())
            .unwrap_or_else(|| self.settings.output_dir.clone());

        if !self.open {
            return None;
        }

        if self.scope == ExportScope::Selected && selected_count <= 1 {
            self.scope = if !active_target_name.is_empty() {
                ExportScope::Current
            } else {
                ExportScope::AllFiltered
            };
        }

        let mut open = self.open;
        let mut close = false;
        let mut trigger_export: Option<ExportScope> = None;

        let window_frame = egui::Frame::window(&ctx.global_style())
            .fill(theme::BG_PANEL)
            .stroke(Stroke::new(1.0, Color32::from_gray(72)));

        let body_max_h = (ctx.content_rect().height() - 290.0).clamp(220.0, 560.0);

        egui::Window::new(tr("Export Photos"))
            .open(&mut open)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .collapsible(false)
            .resizable(false)
            .frame(window_frame)
            .default_width(536.0)
            .default_height(body_max_h + 76.0)
            .max_height((ctx.content_rect().height() - 100.0).max(320.0))
            .show(ctx, |ui| {
                ui.set_min_width(516.0);
                ui.set_max_width(516.0);

                ScrollArea::vertical()
                    .id_salt("rawr_export_body_scroll")
                    .max_height(body_max_h)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        ui.set_width(500.0);
                        {
                            // --- Export Preset ---
                            section_label(ui, tr("EXPORT PRESET"));
                            let active_preset_name = self
                                .active_preset_id
                                .as_deref()
                                .and_then(|id| self.export_presets.iter().find(|p| p.id == id))
                                .map_or(tr("Custom / Select Preset..."), |p| p.name.as_str())
                                .to_owned();
                            let active_user_preset_id =
                                self.active_preset_id.as_deref().and_then(|id| {
                                    self.export_presets
                                        .iter()
                                        .find(|p| p.id == id && !p.built_in)
                                        .map(|p| p.id.clone())
                                });

                            let mut selected_preset_id: Option<String> = None;
                            ui.horizontal(|ui| {
                                egui::ComboBox::from_id_salt("rawr_export_preset_combo")
                                    .width(348.0)
                                    .selected_text(&active_preset_name)
                                    .show_ui(ui, |ui| {
                                        let mut saw_builtin = false;
                                        let mut added_separator = false;
                                        for preset in &self.export_presets {
                                            if preset.built_in {
                                                saw_builtin = true;
                                            } else if saw_builtin && !added_separator {
                                                ui.separator();
                                                added_separator = true;
                                            }
                                            let is_selected = self.active_preset_id.as_deref()
                                                == Some(preset.id.as_str());
                                            if ui
                                                .selectable_label(is_selected, &preset.name)
                                                .clicked()
                                            {
                                                selected_preset_id = Some(preset.id.clone());
                                            }
                                        }
                                    });

                                if ui
                                    .button(tr("+ Save..."))
                                    .on_hover_text(tr("Save current export settings as a named preset"))
                                    .clicked()
                                {
                                    self.show_save_preset_row = !self.show_save_preset_row;
                                    if !self.show_save_preset_row {
                                        self.new_preset_name.clear();
                                    }
                                }

                                if ui
                                    .add_enabled(
                                        active_user_preset_id.is_some(),
                                        egui::Button::new("x"),
                                    )
                                    .on_hover_text(tr("Delete selected user export preset"))
                                    .clicked()
                                    && let Some(id) = active_user_preset_id
                                {
                                    match delete_export_preset(&self.presets_dir, &id) {
                                        Ok(_) => {
                                            self.active_preset_id = None;
                                            self.last_preset_error = None;
                                            self.reload_presets();
                                        }
                                        Err(err) => {
                                            error!(
                                                preset_id = %id,
                                                "Failed to delete export preset: {err}"
                                            );
                                            self.last_preset_error = Some(tr_format!("Failed to delete export preset: {0}", err));
                                        }
                                    }
                                }
                            });

                            if let Some(id) = selected_preset_id {
                                self.last_preset_error = None;
                                self.apply_preset_by_id(&id);
                            }

                            if self.show_save_preset_row {
                                ui.add_space(4.0);
                                let mut commit_save = false;
                                let mut cancel_save = false;
                                ui.horizontal(|ui| {
                                    let resp = ui.add(
                                        egui::TextEdit::singleline(&mut self.new_preset_name)
                                            .hint_text(tr("Preset name..."))
                                            .desired_width(348.0),
                                    );
                                    let can_save = !self.new_preset_name.trim().is_empty();
                                    if can_save
                                        && resp.lost_focus()
                                        && ui.input(|i| i.key_pressed(egui::Key::Enter))
                                    {
                                        commit_save = true;
                                    }
                                    if ui
                                        .add_enabled(can_save, egui::Button::new(tr("Save")))
                                        .clicked()
                                    {
                                        commit_save = true;
                                    }
                                    if ui.button(tr("Cancel")).clicked() {
                                        cancel_save = true;
                                    }
                                });

                                if commit_save {
                                    let trimmed = self.new_preset_name.trim().to_owned();
                                    if !trimmed.is_empty() {
                                        let preset = ExportPreset {
                                            id: make_user_preset_id(&trimmed),
                                            name: trimmed,
                                            built_in: false,
                                            settings: self.settings.clone(),
                                        };
                                        match save_export_preset(&self.presets_dir, &preset) {
                                            Ok(_) => {
                                                let saved_id = preset.id;
                                                self.reload_presets();
                                                self.active_preset_id = Some(saved_id);
                                                self.new_preset_name.clear();
                                                self.show_save_preset_row = false;
                                                self.last_preset_error = None;
                                            }
                                            Err(err) => {
                                                error!("Failed to save export preset: {err}");
                                                self.last_preset_error = Some(tr_format!("Failed to save export preset: {0}", err));
                                            }
                                        }
                                    }
                                } else if cancel_save {
                                    self.new_preset_name.clear();
                                    self.show_save_preset_row = false;
                                }
                            }

                            if let Some(err_msg) = self.last_preset_error.clone() {
                                ui.add_space(4.0);
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(&err_msg)
                                            .size(10.5)
                                            .color(Color32::from_rgb(248, 113, 113)),
                                    );
                                    if ui.small_button(tr("Dismiss")).clicked() {
                                        self.last_preset_error = None;
                                    }
                                });
                            }
                            ui.add_space(8.0);

                            // --- Scope ---
                            section_label(ui, tr("EXPORT SCOPE"));
                            ui.horizontal_wrapped(|ui| {
                                if ui
                                    .add_enabled(
                                        !active_target_name.is_empty(),
                                        egui::Button::selectable(
                                            self.scope == ExportScope::Current,
                                            tr("Current photo"),
                                        ),
                                    )
                                    .on_hover_text(active_target_name)
                                    .clicked()
                                {
                                    self.scope = ExportScope::Current;
                                }
                                if ui
                                    .add_enabled(
                                        selected_count > 1,
                                        egui::Button::selectable(
                                            self.scope == ExportScope::Selected,
                                            tr_format!("Selected Photos ({0})", selected_count),
                                        ),
                                    )
                                    .on_hover_text(tr("Export multi-selected photos"))
                                    .clicked()
                                {
                                    self.scope = ExportScope::Selected;
                                }
                                if ui
                                    .add_enabled(
                                        filtered_count > 0,
                                        egui::Button::selectable(
                                            self.scope == ExportScope::AllFiltered,
                                            tr_format!("All Filtered Photos ({0})", filtered_count),
                                        ),
                                    )
                                    .clicked()
                                {
                                    self.scope = ExportScope::AllFiltered;
                                }
                            });
                            ui.add_space(8.0);

                            // --- File Format & Quality ---
                            section_label(ui, tr("FILE FORMAT & COLOR MANAGEMENT"));
                            egui::Grid::new("rawr_export_format_grid")
                                .num_columns(2)
                                .spacing([12.0, 5.0])
                                .min_col_width(130.0)
                                .show(ui, |ui| {
                                    ui.label(RichText::new(tr("Format")).color(theme::TEXT_MUTED));
                                    egui::ComboBox::from_id_salt("rawr_export_format")
                                        .width(290.0)
                                        .selected_text(tr(self.settings.format.label()))
                                        .show_ui(ui, |ui| {
                                            for fmt in ExportFormat::ALL {
                                                ui.selectable_value(
                                                    &mut self.settings.format,
                                                    fmt,
                                                    tr(fmt.label()),
                                                );
                                            }
                                        });
                                    ui.end_row();

                                    if matches!(
                                        self.settings.format,
                                        ExportFormat::Jpeg
                                            | ExportFormat::JpegHdrGainMap
                                            | ExportFormat::WebP
                                            | ExportFormat::Avif
                                            | ExportFormat::AvifHdr10
                                    ) {
                                        let quality_label = match self.settings.format {
                                            ExportFormat::Avif => tr("AVIF Quality"),
                                            ExportFormat::AvifHdr10 => tr("HDR AVIF Quality"),
                                            ExportFormat::WebP => tr("WebP Quality"),
                                            ExportFormat::JpegHdrGainMap => tr("HDR JPEG Quality"),
                                            _ => tr("JPEG Quality"),
                                        };
                                        ui.label(
                                            RichText::new(quality_label).color(theme::TEXT_MUTED),
                                        );
                                        ui.add(
                                            egui::Slider::new(
                                                &mut self.settings.jpeg_quality,
                                                50..=100,
                                            )
                                            .suffix("%"),
                                        );
                                        ui.end_row();
                                    }

                                    let format_hint = match self.settings.format {
                                        ExportFormat::AvifHdr10 => Some(
                                            tr("10-bit PQ Rec.2100 HDR AVIF (BT.2020 / SMPTE ST-2084)"),
                                        ),
                                        ExportFormat::DngLinear => Some(
                                            tr("16-bit uncompressed Linear Rec.2020 DNG 1.4 - standard camera RAW interchange"),
                                        ),
                                        ExportFormat::Psd16 => Some(
                                            tr("16-bit RGB PSD document with embedded ICC & XMP"),
                                        ),
                                        _ => None,
                                    };
                                    if let Some(hint) = format_hint {
                                        ui.label("");
                                        ui.add_sized(
                                            [310.0, 0.0],
                                            egui::Label::new(
                                                RichText::new(hint)
                                                    .size(10.5)
                                                    .color(theme::ACCENT_INDIGO_HOVER),
                                            )
                                            .wrap(),
                                        );
                                        ui.end_row();
                                    }

                                    ui.label(RichText::new(tr("Color Space")).color(theme::TEXT_MUTED));
                                    egui::ComboBox::from_id_salt("rawr_export_color_space")
                                        .width(290.0)
                                        .selected_text(tr(self.settings.color_space.label()))
                                        .show_ui(ui, |ui| {
                                            for cs in OutputColorSpace::ALL {
                                                ui.selectable_value(
                                                    &mut self.settings.color_space,
                                                    cs,
                                                    tr(cs.label()),
                                                );
                                            }
                                        });
                                    ui.end_row();

                                    ui.label("");
                                    ui.checkbox(
                                        &mut self.settings.embed_icc,
                                        tr("Embed ICC color profile in exported file"),
                                    );
                                    ui.end_row();

                                    ui.label("");
                                    ui.checkbox(
                                        &mut self.include_compose_layers,
                                        tr("Include Compose Layers (.rawrcomp)"),
                                    )
                                    .on_hover_text(
                                        tr("When a .rawrcomp layer project exists next to a photo, composite all layers at full native resolution before export."),
                                    );
                                    ui.end_row();
                                });

                            ui.add_space(8.0);

                            // --- Image Sizing, Sharpening & Metadata ---
                            section_label(ui, tr("SIZING, SHARPENING & METADATA"));
                            egui::Grid::new("rawr_export_sizing_grid")
                                .num_columns(2)
                                .spacing([12.0, 5.0])
                                .min_col_width(130.0)
                                .show(ui, |ui| {
                                    ui.label(RichText::new(tr("Resize Mode")).color(theme::TEXT_MUTED));
                                    ui.vertical(|ui| {
                                        ui.horizontal(|ui| {
                                            let is_orig = matches!(
                                                self.settings.resize,
                                                ResizeMode::Original
                                            );
                                            let is_long = matches!(
                                                self.settings.resize,
                                                ResizeMode::LongEdge(_)
                                            );
                                            let is_bounds = matches!(
                                                self.settings.resize,
                                                ResizeMode::MaxBounds { .. }
                                            );
                                            let is_scale = matches!(
                                                self.settings.resize,
                                                ResizeMode::ScalePercent(_)
                                            );

                                            if ui.selectable_label(is_orig, tr("Original")).clicked()
                                                && !is_orig
                                            {
                                                self.settings.resize = ResizeMode::Original;
                                            }
                                            if ui.selectable_label(is_long, tr("Long Edge")).clicked()
                                                && !is_long
                                            {
                                                self.settings.resize = ResizeMode::LongEdge(2048);
                                            }
                                            if ui
                                                .selectable_label(is_bounds, tr("Max Bounds"))
                                                .clicked()
                                                && !is_bounds
                                            {
                                                self.settings.resize = ResizeMode::MaxBounds {
                                                    width: 2048,
                                                    height: 2048,
                                                };
                                            }
                                            if ui.selectable_label(is_scale, tr("Scale %")).clicked()
                                                && !is_scale
                                            {
                                                self.settings.resize = ResizeMode::ScalePercent(50);
                                            }
                                        });

                                        match &mut self.settings.resize {
                                            ResizeMode::Original => {}
                                            ResizeMode::LongEdge(edge) => {
                                                ui.horizontal(|ui| {
                                                    ui.label(
                                                        RichText::new(tr("Long Edge:"))
                                                            .size(11.5)
                                                            .color(theme::TEXT_MUTED),
                                                    );
                                                    ui.add(
                                                        egui::DragValue::new(edge)
                                                            .range(64..=32768)
                                                            .speed(16.0)
                                                            .suffix(" px"),
                                                    );
                                                });
                                            }
                                            ResizeMode::MaxBounds { width, height } => {
                                                ui.horizontal(|ui| {
                                                    ui.label(
                                                        RichText::new("W:")
                                                            .size(11.5)
                                                            .color(theme::TEXT_MUTED),
                                                    );
                                                    ui.add(
                                                        egui::DragValue::new(width)
                                                            .range(64..=32768)
                                                            .speed(16.0)
                                                            .suffix(" px"),
                                                    );
                                                    ui.label(
                                                        RichText::new("H:")
                                                            .size(11.5)
                                                            .color(theme::TEXT_MUTED),
                                                    );
                                                    ui.add(
                                                        egui::DragValue::new(height)
                                                            .range(64..=32768)
                                                            .speed(16.0)
                                                            .suffix(" px"),
                                                    );
                                                });
                                            }
                                            ResizeMode::ScalePercent(pct) => {
                                                ui.horizontal(|ui| {
                                                    ui.label(
                                                        RichText::new(tr("Scale:"))
                                                            .size(11.5)
                                                            .color(theme::TEXT_MUTED),
                                                    );
                                                    ui.add(
                                                        egui::DragValue::new(pct)
                                                            .range(5..=400)
                                                            .speed(1.0)
                                                            .suffix("%"),
                                                    );
                                                });
                                            }
                                        }
                                    });
                                    ui.end_row();

                                    ui.label(
                                        RichText::new(tr("Output Sharpening")).color(theme::TEXT_MUTED),
                                    );
                                    egui::ComboBox::from_id_salt("rawr_export_sharpening")
                                        .width(290.0)
                                        .selected_text(sharpening_label(self.settings.sharpening))
                                        .show_ui(ui, |ui| {
                                            for sh in OutputSharpening::ALL {
                                                ui.selectable_value(
                                                    &mut self.settings.sharpening,
                                                    sh,
                                                    sharpening_label(sh),
                                                );
                                            }
                                        });
                                    ui.end_row();

                                    ui.label(
                                        RichText::new(tr("Metadata Policy")).color(theme::TEXT_MUTED),
                                    );
                                    egui::ComboBox::from_id_salt("rawr_export_metadata")
                                        .width(290.0)
                                        .selected_text(tr(self.settings.metadata_policy.label()))
                                        .show_ui(ui, |ui| {
                                            for policy in MetadataPolicy::ALL {
                                                ui.selectable_value(
                                                    &mut self.settings.metadata_policy,
                                                    policy,
                                                    tr(policy.label()),
                                                );
                                            }
                                        });
                                    ui.end_row();
                                });

                            ui.add_space(8.0);

                            // --- Watermark ---
                            section_label(ui, tr("WATERMARK"));
                            egui::Grid::new("rawr_export_watermark_grid")
                                .num_columns(2)
                                .spacing([12.0, 5.0])
                                .min_col_width(130.0)
                                .show(ui, |ui| {
                                    ui.label(RichText::new(tr("Mode")).color(theme::TEXT_MUTED));
                                    ui.horizontal(|ui| {
                                        for mode in WatermarkMode::ALL {
                                            let selected = self.settings.watermark.mode == mode;
                                            if ui
                                                .add(egui::Button::selectable(
                                                    selected,
                                                    tr(mode.label()),
                                                ))
                                                .clicked()
                                            {
                                                self.settings.watermark.mode = mode;
                                            }
                                        }
                                    });
                                    ui.end_row();

                                    match self.settings.watermark.mode {
                                        WatermarkMode::None => {}
                                        WatermarkMode::Text => {
                                            ui.label(
                                                RichText::new(tr("Text")).color(theme::TEXT_MUTED),
                                            );
                                            ui.add(
                                                egui::TextEdit::singleline(
                                                    &mut self.settings.watermark.text,
                                                )
                                                .hint_text("(c) rawr")
                                                .desired_width(290.0),
                                            );
                                            ui.end_row();

                                            ui.label(
                                                RichText::new(tr("Position")).color(theme::TEXT_MUTED),
                                            );
                                            egui::ComboBox::from_id_salt("rawr_export_wm_pos_text")
                                                .width(290.0)
                                                .selected_text(
                                                    tr(self.settings.watermark.position.label()),
                                                )
                                                .show_ui(ui, |ui| {
                                                    for pos in WatermarkPosition::ALL {
                                                        ui.selectable_value(
                                                            &mut self.settings.watermark.position,
                                                            pos,
                                                            tr(pos.label()),
                                                        );
                                                    }
                                                });
                                            ui.end_row();

                                            ui.label(
                                                RichText::new(tr("Opacity")).color(theme::TEXT_MUTED),
                                            );
                                            let mut opacity_pct = (self.settings.watermark.opacity
                                                * 100.0)
                                                .clamp(5.0, 100.0);
                                            if ui
                                                .add(
                                                    egui::Slider::new(
                                                        &mut opacity_pct,
                                                        5.0..=100.0,
                                                    )
                                                    .fixed_decimals(0)
                                                    .suffix("%"),
                                                )
                                                .changed()
                                            {
                                                self.settings.watermark.opacity =
                                                    (opacity_pct / 100.0).clamp(0.05, 1.0);
                                            }
                                            ui.end_row();

                                            ui.label(
                                                RichText::new(tr("Size")).color(theme::TEXT_MUTED),
                                            );
                                            self.settings.watermark.scale_percent = self
                                                .settings
                                                .watermark
                                                .scale_percent
                                                .clamp(1.0, 15.0);
                                            ui.add(
                                                egui::Slider::new(
                                                    &mut self.settings.watermark.scale_percent,
                                                    1.0..=15.0,
                                                )
                                                .fixed_decimals(1)
                                                .suffix("%"),
                                            );
                                            ui.end_row();

                                            ui.label(
                                                RichText::new(tr("Margin")).color(theme::TEXT_MUTED),
                                            );
                                            ui.add(
                                                egui::Slider::new(
                                                    &mut self.settings.watermark.margin_percent,
                                                    0.0..=15.0,
                                                )
                                                .fixed_decimals(1)
                                                .suffix("%"),
                                            );
                                            ui.end_row();

                                            ui.label(
                                                RichText::new(tr("Appearance"))
                                                    .color(theme::TEXT_MUTED),
                                            );
                                            ui.horizontal(|ui| {
                                                if ui
                                                    .add(egui::Button::selectable(
                                                        self.settings.watermark.light_text,
                                                        tr("Light Text"),
                                                    ))
                                                    .clicked()
                                                {
                                                    self.settings.watermark.light_text = true;
                                                }
                                                if ui
                                                    .add(egui::Button::selectable(
                                                        !self.settings.watermark.light_text,
                                                        tr("Dark Text"),
                                                    ))
                                                    .clicked()
                                                {
                                                    self.settings.watermark.light_text = false;
                                                }
                                                ui.add_space(6.0);
                                                ui.checkbox(
                                                    &mut self.settings.watermark.drop_shadow,
                                                    tr("Drop Shadow"),
                                                );
                                            });
                                            ui.end_row();
                                        }
                                        WatermarkMode::Image => {
                                            ui.label(
                                                RichText::new(tr("Logo File")).color(theme::TEXT_MUTED),
                                            );
                                            ui.horizontal(|ui| {
                                                let logo_display = self
                                                    .settings
                                                    .watermark
                                                    .image_path
                                                    .as_ref()
                                                    .filter(|p| !p.as_os_str().is_empty())
                                                    .map_or_else(
                                                        || tr("No logo selected").to_owned(),
                                                        |p| p.display().to_string(),
                                                    );
                                                let has_logo = self
                                                    .settings
                                                    .watermark
                                                    .image_path
                                                    .as_ref()
                                                    .is_some_and(|p| !p.as_os_str().is_empty());
                                                egui::Frame::new()
                                                    .fill(theme::BG_CANVAS)
                                                    .corner_radius(CornerRadius::same(4))
                                                    .inner_margin(Margin::symmetric(8, 4))
                                                    .stroke(Stroke::new(
                                                        1.0,
                                                        theme::BORDER_HAIRLINE,
                                                    ))
                                                    .show(ui, |ui| {
                                                        ui.set_width(185.0);
                                                        ui.add(
                                                            egui::Label::new(
                                                                RichText::new(&logo_display)
                                                                    .monospace()
                                                                    .size(11.0)
                                                                    .color(if has_logo {
                                                                        theme::TEXT_PRIMARY
                                                                    } else {
                                                                        theme::TEXT_MUTED
                                                                    }),
                                                            )
                                                            .truncate(),
                                                        )
                                                        .on_hover_text(&logo_display);
                                                    });
                                                if ui.button(tr("Choose Logo...")).clicked()
                                                    && let Some(file) = rfd::FileDialog::new()
                                                        .set_title(tr("Choose Watermark Logo Image"))
                                                        .add_filter(
                                                            tr("Image"),
                                                            &["png", "webp", "jpg", "jpeg"],
                                                        )
                                                        .pick_file()
                                                {
                                                    self.settings.watermark.image_path = Some(file);
                                                }
                                            });
                                            ui.end_row();

                                            ui.label(
                                                RichText::new(tr("Position")).color(theme::TEXT_MUTED),
                                            );
                                            egui::ComboBox::from_id_salt("rawr_export_wm_pos_img")
                                                .width(290.0)
                                                .selected_text(
                                                    tr(self.settings.watermark.position.label()),
                                                )
                                                .show_ui(ui, |ui| {
                                                    for pos in WatermarkPosition::ALL {
                                                        ui.selectable_value(
                                                            &mut self.settings.watermark.position,
                                                            pos,
                                                            tr(pos.label()),
                                                        );
                                                    }
                                                });
                                            ui.end_row();

                                            ui.label(
                                                RichText::new(tr("Opacity")).color(theme::TEXT_MUTED),
                                            );
                                            let mut opacity_pct = (self.settings.watermark.opacity
                                                * 100.0)
                                                .clamp(5.0, 100.0);
                                            if ui
                                                .add(
                                                    egui::Slider::new(
                                                        &mut opacity_pct,
                                                        5.0..=100.0,
                                                    )
                                                    .fixed_decimals(0)
                                                    .suffix("%"),
                                                )
                                                .changed()
                                            {
                                                self.settings.watermark.opacity =
                                                    (opacity_pct / 100.0).clamp(0.05, 1.0);
                                            }
                                            ui.end_row();

                                            ui.label(
                                                RichText::new(tr("Scale")).color(theme::TEXT_MUTED),
                                            );
                                            ui.add(
                                                egui::Slider::new(
                                                    &mut self.settings.watermark.scale_percent,
                                                    1.0..=25.0,
                                                )
                                                .fixed_decimals(1)
                                                .suffix("%"),
                                            );
                                            ui.end_row();

                                            ui.label(
                                                RichText::new(tr("Margin")).color(theme::TEXT_MUTED),
                                            );
                                            ui.add(
                                                egui::Slider::new(
                                                    &mut self.settings.watermark.margin_percent,
                                                    0.0..=15.0,
                                                )
                                                .fixed_decimals(1)
                                                .suffix("%"),
                                            );
                                            ui.end_row();
                                        }
                                    }
                                });

                            ui.add_space(8.0);

                            // --- Destination & Filename Template ---
                            section_label(ui, tr("DESTINATION & NAMING"));
                            egui::Grid::new("rawr_export_dest_grid")
                                .num_columns(2)
                                .spacing([12.0, 5.0])
                                .min_col_width(130.0)
                                .show(ui, |ui| {
                                    ui.label(
                                        RichText::new(tr("Output Folder")).color(theme::TEXT_MUTED),
                                    );
                                    ui.horizontal(|ui| {
                                        let dir_display =
                                            self.settings.output_dir.display().to_string();
                                        egui::Frame::new()
                                            .fill(theme::BG_CANVAS)
                                            .corner_radius(CornerRadius::same(4))
                                            .inner_margin(Margin::symmetric(8, 4))
                                            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                                            .show(ui, |ui| {
                                                ui.set_width(185.0);
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(&dir_display)
                                                            .monospace()
                                                            .size(11.0)
                                                            .color(theme::TEXT_PRIMARY),
                                                    )
                                                    .truncate(),
                                                )
                                                .on_hover_text(&dir_display);
                                            });
                                        if ui.button(tr("Choose Folder...")).clicked()
                                            && let Some(folder) = rfd::FileDialog::new()
                                                .set_title(tr("Choose Export Output Folder"))
                                                .pick_folder()
                                        {
                                            self.settings.output_dir = folder;
                                        }
                                    });
                                    ui.end_row();

                                    ui.label(
                                        RichText::new(tr("Filename Template")).color(theme::TEXT_MUTED),
                                    );
                                    ui.vertical(|ui| {
                                        ui.add(
                                            egui::TextEdit::singleline(
                                                &mut self.settings.filename_template,
                                            )
                                            .hint_text("{orig}_{seq:04}")
                                            .desired_width(290.0),
                                        );
                                        let sample_source = if active_target_name.is_empty() {
                                            "DSC_0001.ARW"
                                        } else {
                                            active_target_name
                                        };
                                        let preview_stem = render_filename_template(
                                            &self.settings.filename_template,
                                            sample_source,
                                            1,
                                        );
                                        let preview_file = format!(
                                            "{preview_stem}.{}",
                                            self.settings.format.extension()
                                        );
                                        ui.set_max_width(300.);
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(tr_format!("Preview: {0}", preview_file))
                                                    .monospace()
                                                    .size(11.0)
                                                    .color(theme::TEXT_PRIMARY),
                                            )
                                            .truncate(),
                                        )
                                        .on_hover_text(preview_file);
                                        ui.label(
                                            RichText::new(tr("Tokens: {orig}  {seq:04}  {date}"))
                                                .size(10.0)
                                                .color(theme::TEXT_MUTED),
                                        );
                                    });
                                    ui.end_row();
                                });
                        }

                        // --- Progress & Error Reporting ---
                        if running || snap.total > 0 {
                            ui.add_space(10.0);
                            egui::Frame::new()
                                .fill(theme::BG_CANVAS)
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(Margin::same(10))
                                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                                .show(ui, |ui| {
                                    let pct = (snap.fraction() * 100.0).round() as u32;
                                    ui.add(egui::ProgressBar::new(snap.fraction()).text(format!(
                                        "{} / {} ({pct}%)",
                                        snap.completed, snap.total
                                    )));
                                    ui.add_space(4.0);

                                    if running {
                                        let active_label = if snap.current_file.is_empty() {
                                            tr("Initializing GPU...").to_owned()
                                        } else {
                                            tr_format!("Processing: {0}", snap.current_file)
                                        };
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new(active_label)
                                                    .size(11.5)
                                                    .color(theme::TEXT_PRIMARY),
                                            );
                                            ui.with_layout(
                                                egui::Layout::right_to_left(Align::Center),
                                                |ui| {
                                                    if ui.small_button(tr("Export Queue")).clicked() {
                                                        self.set_queue_popover_open(true);
                                                    }
                                                    if queued_batches > 0 {
                                                        ui.label(
                                                            RichText::new(tr_format!("Q+{0} queued", queued_batches))
                                                            .size(10.5)
                                                            .color(theme::TEXT_MUTED),
                                                        );
                                                    }
                                                },
                                            );
                                        });
                                    } else if snap.finished {
                                        let ok_count =
                                            snap.completed.saturating_sub(snap.errors.len());
                                        let status_color = if snap.errors.is_empty() {
                                            Color32::from_rgb(34, 197, 94)
                                        } else {
                                            Color32::from_rgb(234, 179, 8)
                                        };
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new(tr_format!("Completed: {0}/{1} exported ({2} error(s))", ok_count, snap.total, snap.errors.len()))
                                                .strong()
                                                .size(11.5)
                                                .color(status_color),
                                            );
                                            ui.with_layout(
                                                egui::Layout::right_to_left(Align::Center),
                                                |ui| {
                                                    if ui
                                                        .small_button(tr("Open Output Folder"))
                                                        .on_hover_text(
                                                            last_finished_output_dir
                                                                .display()
                                                                .to_string(),
                                                        )
                                                        .clicked()
                                                    {
                                                        open_folder_in_file_manager(
                                                            &last_finished_output_dir,
                                                        );
                                                    }
                                                },
                                            );
                                        });
                                    }

                                    if !snap.errors.is_empty() {
                                        ui.add_space(4.0);
                                        ScrollArea::vertical()
                                            .id_salt("rawr_export_errors")
                                            .max_height(84.0)
                                            .show(ui, |ui| {
                                                for err in &snap.errors {
                                                    ui.label(
                                                        RichText::new(format!("- {err}"))
                                                            .size(10.5)
                                                            .color(Color32::from_rgb(
                                                                248, 113, 113,
                                                            )),
                                                    );
                                                }
                                            });
                                    }
                                });
                        }
                    });

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(6.0);

                // --- Footer Buttons ---
                let watermark_logo_missing = self.settings.watermark.mode == WatermarkMode::Image
                    && self
                        .settings
                        .watermark
                        .image_path
                        .as_ref()
                        .is_none_or(|p| p.as_os_str().is_empty());
                let scope_valid = match self.scope {
                    ExportScope::Current => !active_target_name.is_empty(),
                    ExportScope::Selected => selected_count > 1,
                    ExportScope::AllFiltered => filtered_count > 0,
                };
                let can_export = scope_valid && !watermark_logo_missing;

                ui.horizontal(|ui| {
                    if watermark_logo_missing {
                        ui.label(
                            RichText::new(tr("Choose a logo image for the watermark."))
                                .size(11.0)
                                .color(Color32::from_rgb(234, 179, 8)),
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        if running {
                            let queue_btn = egui::Button::new(
                                RichText::new(tr("  Queue Export  ")).strong().color(Color32::WHITE),
                            )
                            .fill(theme::ACCENT_INDIGO);
                            if ui
                                .add_enabled(can_export, queue_btn)
                                .on_hover_text(
                                    tr("Append a new batch to the background export queue"),
                                )
                                .clicked()
                            {
                                trigger_export = Some(self.scope);
                            }
                            if ui
                                .button(tr("Hide to Background"))
                                .on_hover_text(
                                    tr("Close this dialog while exports continue running in the background"),
                                )
                                .clicked()
                            {
                                close = true;
                            }
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(tr("Cancel Active"))
                                            .strong()
                                            .color(Color32::WHITE),
                                    )
                                    .fill(Color32::from_rgb(185, 28, 28)),
                                )
                                .on_hover_text(tr("Cancel the currently running export batch"))
                                .clicked()
                            {
                                self.request_cancel();
                            }
                        } else {
                            let export_btn = egui::Button::new(
                                RichText::new(tr("  Export  ")).strong().color(Color32::WHITE),
                            )
                            .fill(theme::ACCENT_INDIGO);
                            if ui.add_enabled(can_export, export_btn).clicked() {
                                trigger_export = Some(self.scope);
                            }
                            if ui.button(tr("Close")).clicked() {
                                close = true;
                            }
                        }
                    });
                });
            });

        self.open = open && !close;
        trigger_export
    }
}

/// Composites a non-destructive `.rawrcomp` [`rawr_core::ComposeDocument`] onto a full-resolution
/// 16-bit sRGB RGBA buffer, scaling pixel-unit radii, strokes, and typography proportionally to
/// native resolution (`(max(width, height) / 2048.0).max(1.0)`).
///
/// Returns `(width, height, rgba16_srgb)` reflecting any `CanvasCropSpec` crop or canvas resize.
pub fn composite_rawrcomp_onto_rgba16_srgb(
    width: u32,
    height: u32,
    rgba16_srgb: Vec<u16>,
    doc: &rawr_core::ComposeDocument,
    gpu: Option<(&rawr_gpu::wgpu::Device, &rawr_gpu::wgpu::Queue)>,
) -> (u32, u32, Vec<u16>) {
    if width == 0 || height == 0 || !doc.has_non_default_edits() {
        return (width, height, rgba16_srgb);
    }
    let expected_len = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    if expected_len == 0 || rgba16_srgb.len() < expected_len {
        return (width, height, rgba16_srgb);
    }

    let base_rgba8: Vec<u8> = rgba16_srgb[..expected_len]
        .par_iter()
        .map(|&v| (v >> 8) as u8)
        .collect();
    // Free the 16-bit source buffer immediately before compositing (-358 MB at 45 MP).
    drop(rgba16_srgb);

    let scale = (width.max(height) as f32 / 2048.0).max(1.0);
    let scaled_doc = doc.scaled_for_resolution(scale);

    let mut renderer = rawr_gpu::ComposeRenderer::new();
    let out = renderer.render_document_rgba8(&scaled_doc, &base_rgba8, width, height, gpu);
    // Free the 8-bit base buffer before allocating the 16-bit output buffer (-179 MB at 45 MP).
    drop(base_rgba8);

    let out_rgba16: Vec<u16> = out.rgba8.par_iter().map(|&v| u16::from(v) * 257).collect();

    (out.width, out.height, out_rgba16)
}

fn execute_gpu_export_job(
    gpu: &mut HeadlessGpu,
    decoder: &DecodeChain,
    settings: &ExportSettings,
    include_compose_layers: bool,
    idx: usize,
    job: ExportJobTarget,
) -> Result<String, String> {
    // 1. Obtain decoded sensor/image data (in-memory synthetic RAW or disk decode)
    let decoded = if let Some(mem) = job.in_memory {
        Ok(mem)
    } else if let Some(path) = &job.path {
        decoder
            .decode_path(path)
            .map(Arc::new)
            .map_err(|e| e.to_string())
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

    // 3. Full-resolution 16-bit sRGB GPU develop + readback
    let Some((mut width, mut height, mut rgba16_srgb)) = gpu
        .pipeline
        .render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, &decoded, &export_recipe)
    else {
        error!(file = %job.source_name, "GPU export readback returned None");
        return Err(tr_format!(
            "{0}: GPU render readback failed",
            job.source_name
        ));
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
                    let (out_w, out_h, out_rgba16) = composite_rawrcomp_onto_rgba16_srgb(
                        width,
                        height,
                        rgba16_srgb,
                        &doc,
                        Some((&gpu.device, &gpu.queue)),
                    );
                    width = out_w;
                    height = out_h;
                    rgba16_srgb = out_rgba16;
                }
                Ok(_) => {}
                Err(err) => {
                    warn!(
                        file = %job.source_name,
                        sidecar = %comp_path.display(),
                        "Failed to load .rawrcomp sidecar for export: {err}"
                    );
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
    match export_rendered_image_with_metadata(
        &buf,
        &job.source_name,
        idx + 1,
        settings,
        Some(&export_meta),
    ) {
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

fn run_export_queue_worker_with<F>(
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

fn prune_finished_batches_locked(q: &mut ExportQueueShared, max_finished: usize) {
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
) -> String {
    if jobs.len() == 1 {
        format!(
            "{} - {}",
            jobs[0].source_name,
            short_format_name(settings.format)
        )
    } else {
        tr_format!("{0} photos - {1}", jobs.len(), format_label)
    }
}

fn open_folder_in_file_manager(dir: &Path) {
    let target = if dir.exists() {
        dir.to_path_buf()
    } else if let Some(parent) = dir.parent().filter(|p| p.exists()) {
        parent.to_path_buf()
    } else {
        dir.to_path_buf()
    };

    #[cfg(target_os = "windows")]
    {
        if let Err(err) = std::process::Command::new("explorer").arg(&target).spawn() {
            error!(path = %target.display(), "Failed to open folder in Explorer: {err}");
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Err(err) = std::process::Command::new("open").arg(&target).spawn() {
            error!(path = %target.display(), "Failed to open folder in Finder: {err}");
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Err(err) = std::process::Command::new("xdg-open").arg(&target).spawn() {
            error!(path = %target.display(), "Failed to open folder in file manager: {err}");
        }
    }
}

fn section_label(ui: &mut egui::Ui, title: &str) {
    ui.label(
        RichText::new(title)
            .size(10.5)
            .strong()
            .color(theme::TEXT_MUTED),
    );
    ui.add_space(4.0);
}

fn non_empty_trimmed(value: &str) -> Option<String> {
    let trimmed = value.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

fn resolve_export_metadata(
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

fn make_user_preset_id(name: &str) -> String {
    let mut slug = String::with_capacity(name.len().min(64));
    let mut prev_sep = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if !slug.is_empty() && !prev_sep {
            slug.push('_');
            prev_sep = true;
        }
        if slug.len() >= 64 {
            break;
        }
    }
    let trimmed = slug.trim_matches('_');
    if trimmed.is_empty() {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        format!("user_preset_{secs}")
    } else {
        format!("user_{trimmed}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sharpening_target_is_a_display_and_not_a_blend_mode() {
        for (locale, target, blend) in [
            ("zh-Hans", "屏幕", "滤色"),
            ("zh-Hant", "螢幕", "濾色"),
            ("de", "Bildschirm", "Negativ multiplizieren"),
        ] {
            crate::i18n::select(Some(locale));
            assert_eq!(sharpening_label(OutputSharpening::Screen), target);
            assert_eq!(tr("Screen"), blend);
        }
    }

    #[test]
    fn apply_preset_preserves_output_dir_and_user_preset_save_delete_roundtrip() {
        let temp_dir = std::env::temp_dir().join(format!(
            "rawr_export_dialog_presets_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(&temp_dir).unwrap();

        let mut dlg = ExportDialogState::new();
        dlg.presets_dir = temp_dir.clone();
        dlg.reload_presets();

        let user_out_dir = temp_dir.join("my_exports");
        dlg.settings.output_dir = user_out_dir.clone();

        // Applying a built-in preset updates format/color_space/resize/watermark while preserving output_dir.
        assert!(dlg.apply_preset_by_id("builtin_client_proof_2560"));
        assert_eq!(
            dlg.active_preset_id.as_deref(),
            Some("builtin_client_proof_2560")
        );
        assert_eq!(dlg.settings.format, ExportFormat::Jpeg);
        assert_eq!(dlg.settings.color_space, OutputColorSpace::DisplayP3);
        assert_eq!(dlg.settings.resize, ResizeMode::LongEdge(2560));
        assert_eq!(dlg.settings.watermark.mode, WatermarkMode::Text);
        assert_eq!(dlg.settings.watermark.text, "\u{00A9} Proof");
        assert_eq!(dlg.settings.output_dir, user_out_dir);

        // Unknown preset returns false without altering state.
        assert!(!dlg.apply_preset_by_id("does_not_exist"));
        assert_eq!(dlg.settings.output_dir, user_out_dir);

        // Save a custom user preset, reload, apply, and verify persistence & output_dir preservation.
        let mut custom_settings = dlg.settings.clone();
        custom_settings.format = ExportFormat::WebP;
        custom_settings.color_space = OutputColorSpace::Rec2020;
        custom_settings.resize = ResizeMode::MaxBounds {
            width: 1920,
            height: 1080,
        };
        custom_settings.watermark.mode = WatermarkMode::None;
        custom_settings.output_dir = PathBuf::from("other_folder_should_not_override");

        let custom_preset = ExportPreset {
            id: make_user_preset_id("Portfolio WebP"),
            name: "Portfolio WebP".to_owned(),
            built_in: false,
            settings: custom_settings,
        };
        save_export_preset(&dlg.presets_dir, &custom_preset).unwrap();
        dlg.reload_presets();

        let loaded = dlg
            .export_presets
            .iter()
            .find(|p| p.id == custom_preset.id)
            .expect("saved user preset should be loaded");
        assert!(!loaded.built_in);
        assert_eq!(loaded.name, "Portfolio WebP");

        assert!(dlg.apply_preset_by_id(&custom_preset.id));
        assert_eq!(dlg.settings.format, ExportFormat::WebP);
        assert_eq!(dlg.settings.color_space, OutputColorSpace::Rec2020);
        assert_eq!(
            dlg.settings.resize,
            ResizeMode::MaxBounds {
                width: 1920,
                height: 1080,
            }
        );
        assert_eq!(dlg.settings.watermark.mode, WatermarkMode::None);
        assert_eq!(dlg.settings.output_dir, user_out_dir);

        // Delete the user preset and verify reload removes it and clears active_preset_id.
        assert!(delete_export_preset(&dlg.presets_dir, &custom_preset.id).unwrap());
        dlg.reload_presets();
        assert!(dlg.active_preset_id.is_none());
        assert!(!dlg.export_presets.iter().any(|p| p.id == custom_preset.id));

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn resolve_export_metadata_builds_and_enriches_preserving_sidecar_fields() {
        let decoded_meta = PhotoMetadata {
            make: "SONY".to_owned(),
            model: "ILCE-7RM5".to_owned(),
            lens: Some("FE 35mm F1.4 GM".to_owned()),
            iso: Some(400),
            aperture: Some(2.0),
            focal_length_mm: Some(35.0),
            shutter_speed: Some("1/500s".to_owned()),
            capture_date: Some("2025-08-14".to_owned()),
            ..Default::default()
        };

        // When job.metadata is None, build best-effort EXIF metadata from decoded.metadata.
        let built = resolve_export_metadata(None, &decoded_meta, None, true);
        assert_eq!(built.make.as_deref(), Some("SONY"));
        assert_eq!(built.model.as_deref(), Some("ILCE-7RM5"));
        assert_eq!(built.lens.as_deref(), Some("FE 35mm F1.4 GM"));
        assert_eq!(built.iso, Some(400));
        assert_eq!(built.aperture, Some(2.0));
        assert_eq!(built.focal_length_mm, Some(35.0));
        assert_eq!(built.shutter_speed.as_deref(), Some("1/500s"));
        assert_eq!(built.capture_date.as_deref(), Some("2025-08-14"));
        assert!(built.source_exif_raw.is_none());

        // When job.metadata is Some, enrich missing camera EXIF fields while preserving sidecar data.
        let sidecar_meta = ExportSourceMetadata {
            model: Some("Custom Body".to_owned()),
            title: Some("Golden Hour".to_owned()),
            caption: Some("Sunset over the ridge".to_owned()),
            keywords: vec!["landscape".to_owned(), "sunset".to_owned()],
            rating: 5,
            ..Default::default()
        };
        let enriched = resolve_export_metadata(Some(sidecar_meta), &decoded_meta, None, true);
        assert_eq!(enriched.make.as_deref(), Some("SONY"));
        assert_eq!(enriched.model.as_deref(), Some("Custom Body"));
        assert_eq!(enriched.lens.as_deref(), Some("FE 35mm F1.4 GM"));
        assert_eq!(enriched.iso, Some(400));
        assert_eq!(enriched.aperture, Some(2.0));
        assert_eq!(enriched.focal_length_mm, Some(35.0));
        assert_eq!(enriched.shutter_speed.as_deref(), Some("1/500s"));
        assert_eq!(enriched.capture_date.as_deref(), Some("2025-08-14"));
        assert_eq!(enriched.title.as_deref(), Some("Golden Hour"));
        assert_eq!(enriched.caption.as_deref(), Some("Sunset over the ridge"));
        assert_eq!(
            enriched.keywords,
            vec!["landscape".to_owned(), "sunset".to_owned()]
        );
        assert_eq!(enriched.rating, 5);
    }

    #[test]
    fn export_dialog_scoped_and_watermarks_layout_headless() {
        let ctx = egui::Context::default();
        theme::apply_darkroom_theme(&ctx);

        let mut dlg = ExportDialogState::new();
        dlg.open = true;
        dlg.scope = ExportScope::Selected;
        dlg.settings.watermark.mode = WatermarkMode::Text;

        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                Vec2::new(1280.0, 800.0),
            )),
            ..Default::default()
        };

        fn collect_texts(
            shapes: &[egui::epaint::ClippedShape],
            out: &mut Vec<(String, egui::Rect, egui::Rect)>,
        ) {
            fn walk(
                s: &egui::epaint::Shape,
                clip: egui::Rect,
                out: &mut Vec<(String, egui::Rect, egui::Rect)>,
            ) {
                match s {
                    egui::epaint::Shape::Text(t) => {
                        out.push((t.galley.text().to_owned(), t.visual_bounding_rect(), clip))
                    }
                    egui::epaint::Shape::Vec(v) => {
                        for child in v {
                            walk(child, clip, out);
                        }
                    }
                    _ => {}
                }
            }
            for cs in shapes {
                walk(&cs.shape, cs.clip_rect, out);
            }
        }

        let mut texts = Vec::new();
        for frame in 0..3 {
            let mut input = raw_input.clone();
            input.time = Some(1.0 + frame as f64 * 0.2);
            let mut out_text = ctx.run_ui(input, |ui| {
                let ctx = ui.ctx().clone();
                assert!(
                    dlg.show_export_window_scoped(&ctx, "DSC0001.ARW", 4, 20)
                        .is_none()
                );
            });
            out_text.textures_delta.clear();
            if frame == 2 {
                collect_texts(&out_text.shapes, &mut texts);
                assert!(!out_text.shapes.is_empty());
            }
        }
        let mut saw_close = false;
        let mut saw_export = false;
        for (txt, rect, clip) in &texts {
            if txt == "Close" {
                saw_close = clip.intersects(*rect);
            }
            if txt.trim() == "Export" {
                saw_export = clip.intersects(*rect);
            }
        }
        assert!(saw_close, "Close button must be visible inside clip rect");
        assert!(saw_export, "Export button must be visible inside clip rect");

        dlg.settings.watermark.mode = WatermarkMode::Image;
        let mut out_img = ctx.run_ui(raw_input.clone(), |ui| {
            let ctx = ui.ctx().clone();
            assert!(
                dlg.show_export_window_scoped(&ctx, "DSC0001.ARW", 4, 20)
                    .is_none()
            );
        });
        assert!(!out_img.shapes.is_empty());
        out_img.textures_delta.clear();

        // Verify AVIF, HDR AVIF 10-bit, Linear DNG 1.4, and 16-bit PSD labels/hints render cleanly.
        for (fmt, expected_substr) in [
            (ExportFormat::Avif, "AVIF Quality"),
            (ExportFormat::AvifHdr10, "HDR AVIF Quality"),
            (
                ExportFormat::AvifHdr10,
                "10-bit PQ Rec.2100 HDR AVIF (BT.2020 / SMPTE ST-2084)",
            ),
            (ExportFormat::WebP, "WebP Quality"),
            (ExportFormat::JpegHdrGainMap, "HDR JPEG Quality"),
            (
                ExportFormat::DngLinear,
                "16-bit uncompressed Linear Rec.2020 DNG 1.4",
            ),
            (
                ExportFormat::Psd16,
                "16-bit RGB PSD document with embedded ICC & XMP",
            ),
        ] {
            dlg.settings.format = fmt;
            dlg.settings.watermark.mode = WatermarkMode::None;
            let mut out_fmt = ctx.run_ui(raw_input.clone(), |ui| {
                let ctx = ui.ctx().clone();
                assert!(
                    dlg.show_export_window_scoped(&ctx, "DSC0001.ARW", 4, 20)
                        .is_none()
                );
            });
            let mut fmt_texts = Vec::new();
            collect_texts(&out_fmt.shapes, &mut fmt_texts);
            out_fmt.textures_delta.clear();
            assert!(
                fmt_texts
                    .iter()
                    .any(|(t, _, _)| t.contains(expected_substr)),
                "format {fmt:?} should display '{expected_substr}'"
            );
        }
    }

    fn dummy_job(name: &str) -> ExportJobTarget {
        ExportJobTarget {
            source_name: name.to_owned(),
            path: None,
            in_memory: None,
            recipe: EditRecipe::default(),
            metadata: None,
        }
    }

    fn collect_text_shapes(shapes: &[egui::epaint::ClippedShape]) -> Vec<(String, egui::Rect)> {
        fn walk(s: &egui::epaint::Shape, out: &mut Vec<(String, egui::Rect)>) {
            match s {
                egui::epaint::Shape::Text(t) => {
                    out.push((t.galley.text().to_owned(), t.visual_bounding_rect()));
                }
                egui::epaint::Shape::Vec(v) => {
                    for child in v {
                        walk(child, out);
                    }
                }
                _ => {}
            }
        }
        let mut out = Vec::new();
        for cs in shapes {
            walk(&cs.shape, &mut out);
        }
        out
    }

    #[test]
    fn multi_batch_fifo_queue_transitions_queued_running_completed() {
        let ctx = egui::Context::default();
        let lens_db = Arc::new(LensDatabase::default());
        let mut dlg = ExportDialogState::new();
        dlg.settings.format = ExportFormat::Jpeg;
        dlg.settings.color_space = OutputColorSpace::DisplayP3;

        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<String>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let release_rx = Arc::new(Mutex::new(release_rx));

        let should_spawn = dlg
            .enqueue_batch_internal(
                vec![dummy_job("IMG_0001.CR3"), dummy_job("IMG_0002.CR3")],
                Arc::clone(&lens_db),
                ctx.clone(),
            )
            .expect("batch 1 should enqueue");
        assert!(should_spawn, "first batch should spawn the worker");

        let queue = Arc::clone(&dlg.queue);
        let progress = Arc::clone(&dlg.progress);
        let worker_entered_tx = entered_tx.clone();
        let worker_release_rx = Arc::clone(&release_rx);
        let handle = std::thread::spawn(move || {
            run_export_queue_worker_with(
                queue,
                progress,
                |_lens_db, _settings, _include_compose, _idx, job| {
                    let _ = worker_entered_tx.send(job.source_name.clone());
                    let _ = worker_release_rx
                        .lock()
                        .expect("release rx lock")
                        .recv_timeout(std::time::Duration::from_secs(5));
                    Ok(format!("out_{}", job.source_name))
                },
            );
        });

        // Wait until worker starts processing the first file of batch 1.
        let first_started = entered_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("worker should start first file");
        assert_eq!(first_started, "IMG_0001.CR3");
        assert!(dlg.is_running());
        assert_eq!(dlg.active_and_queued_counts(), (2, 1));

        // Enqueue batch 2 while batch 1 is actively running.
        dlg.settings.format = ExportFormat::Avif;
        let should_spawn_second = dlg
            .enqueue_batch_internal(
                vec![
                    dummy_job("IMG_0003.CR3"),
                    dummy_job("IMG_0004.CR3"),
                    dummy_job("IMG_0005.CR3"),
                ],
                Arc::clone(&lens_db),
                ctx.clone(),
            )
            .expect("batch 2 should enqueue while batch 1 is running");
        assert!(
            !should_spawn_second,
            "second batch should reuse the running worker"
        );

        let statuses = dlg.batch_statuses();
        assert_eq!(statuses.len(), 2);
        assert_eq!(statuses[0].state, ExportBatchState::Running);
        assert_eq!(statuses[1].state, ExportBatchState::Queued);
        assert_eq!(dlg.active_and_queued_counts(), (5, 2));
        assert!(dlg.has_background_activity_or_notice());

        // Release all 5 files across both batches in FIFO order.
        release_tx.send(()).unwrap();
        let mut order = vec![first_started];
        for _ in 0..4 {
            let name = entered_rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .expect("next queued job should start");
            order.push(name);
            release_tx.send(()).unwrap();
        }
        handle.join().expect("worker thread should exit cleanly");

        assert_eq!(
            order,
            vec![
                "IMG_0001.CR3",
                "IMG_0002.CR3",
                "IMG_0003.CR3",
                "IMG_0004.CR3",
                "IMG_0005.CR3",
            ]
        );
        assert!(!dlg.is_running());
        assert_eq!(dlg.active_and_queued_counts(), (0, 0));

        let final_statuses = dlg.batch_statuses();
        assert_eq!(final_statuses.len(), 2);
        assert_eq!(final_statuses[0].state, ExportBatchState::Completed);
        assert_eq!(final_statuses[0].succeeded, 2);
        assert_eq!(final_statuses[1].state, ExportBatchState::Completed);
        assert_eq!(final_statuses[1].succeeded, 3);
        assert!(dlg.has_background_activity_or_notice());

        // Opening and dismissing the queue popover acknowledges the completion notice.
        dlg.set_queue_popover_open(true);
        assert!(dlg.queue_popover_open());
        assert!(dlg.has_background_activity_or_notice());
        dlg.set_queue_popover_open(false);
        assert!(!dlg.queue_popover_open());
        assert!(!dlg.has_background_activity_or_notice());
    }

    #[test]
    fn cancel_queued_and_running_batches_without_disturbing_others() {
        let ctx = egui::Context::default();
        let lens_db = Arc::new(LensDatabase::default());
        let mut dlg = ExportDialogState::new();

        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<String>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let release_rx = Arc::new(Mutex::new(release_rx));

        assert_eq!(
            dlg.enqueue_batch_internal(
                vec![dummy_job("A_1.ARW"), dummy_job("A_2.ARW")],
                Arc::clone(&lens_db),
                ctx.clone(),
            ),
            Some(true)
        );

        let queue = Arc::clone(&dlg.queue);
        let progress = Arc::clone(&dlg.progress);
        let worker_release_rx = Arc::clone(&release_rx);
        let handle = std::thread::spawn(move || {
            run_export_queue_worker_with(
                queue,
                progress,
                |_lens_db, _settings, _include_compose, _idx, job| {
                    let _ = entered_tx.send(job.source_name.clone());
                    let _ = worker_release_rx
                        .lock()
                        .expect("release rx lock")
                        .recv_timeout(std::time::Duration::from_secs(5));
                    Ok(format!("out_{}", job.source_name))
                },
            );
        });

        assert_eq!(
            entered_rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .expect("batch 1 job 1 should start"),
            "A_1.ARW"
        );

        // Queue batch 2 and batch 3 while batch 1 is running.
        assert_eq!(
            dlg.enqueue_batch_internal(
                vec![dummy_job("B_1.ARW"), dummy_job("B_2.ARW")],
                Arc::clone(&lens_db),
                ctx.clone(),
            ),
            Some(false)
        );
        assert_eq!(
            dlg.enqueue_batch_internal(
                vec![dummy_job("C_1.ARW")],
                Arc::clone(&lens_db),
                ctx.clone(),
            ),
            Some(false)
        );

        let ids: Vec<u64> = dlg.batch_statuses().iter().map(|b| b.id).collect();
        assert_eq!(ids.len(), 3);
        let (b1_id, b2_id, b3_id) = (ids[0], ids[1], ids[2]);

        // Cancelling queued batch 2 marks it Cancelled immediately without disturbing batch 1 or 3.
        dlg.cancel_batch(b2_id);
        let mid_statuses = dlg.batch_statuses();
        assert_eq!(mid_statuses[0].state, ExportBatchState::Running);
        assert_eq!(mid_statuses[1].state, ExportBatchState::Cancelled);
        assert_eq!(mid_statuses[2].state, ExportBatchState::Queued);

        // Cancel running batch 1; release A_1.ARW so batch 1 stops before A_2.ARW and advances to C_1.ARW.
        dlg.cancel_batch(b1_id);
        release_tx.send(()).unwrap();

        let next_job = entered_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("worker should advance directly to batch 3");
        assert_eq!(next_job, "C_1.ARW");
        release_tx.send(()).unwrap();

        handle.join().expect("worker should exit cleanly");

        let final_statuses = dlg.batch_statuses();
        let b1 = final_statuses.iter().find(|b| b.id == b1_id).unwrap();
        let b2 = final_statuses.iter().find(|b| b.id == b2_id).unwrap();
        let b3 = final_statuses.iter().find(|b| b.id == b3_id).unwrap();
        assert_eq!(b1.state, ExportBatchState::Cancelled);
        assert_eq!(b1.succeeded, 1);
        assert_eq!(b2.state, ExportBatchState::Cancelled);
        assert_eq!(b2.completed, 0);
        assert_eq!(b3.state, ExportBatchState::Completed);
        assert_eq!(b3.succeeded, 1);
    }

    #[test]
    fn clear_finished_batches_keeps_active_and_prunes_history_to_cap() {
        let mut dlg = ExportDialogState::new();
        {
            let mut q = dlg.queue.lock().unwrap();
            for i in 1..=23u64 {
                q.batches.push(ExportBatchStatus {
                    id: i,
                    label: format!("Batch {i} - JPEG"),
                    output_dir: PathBuf::from("exports"),
                    format_label: "JPEG (sRGB)".to_owned(),
                    total: 1,
                    completed: 1,
                    succeeded: 1,
                    current_file: format!("IMG_{i:04}.jpg"),
                    errors: Vec::new(),
                    state: if i % 3 == 0 {
                        ExportBatchState::Cancelled
                    } else {
                        ExportBatchState::Completed
                    },
                    cancel_flag: Arc::new(AtomicBool::new(false)),
                });
            }
            q.batches.push(ExportBatchStatus {
                id: 100,
                label: "Active - AVIF".to_owned(),
                output_dir: PathBuf::from("exports"),
                format_label: "AVIF (Display P3)".to_owned(),
                total: 4,
                completed: 1,
                succeeded: 1,
                current_file: "DSC_0100.ARW".to_owned(),
                errors: Vec::new(),
                state: ExportBatchState::Running,
                cancel_flag: Arc::new(AtomicBool::new(false)),
            });
            q.batches.push(ExportBatchStatus {
                id: 101,
                label: "Queued - TIFF".to_owned(),
                output_dir: PathBuf::from("exports"),
                format_label: "TIFF 16-bit (ProPhoto)".to_owned(),
                total: 2,
                completed: 0,
                succeeded: 0,
                current_file: String::new(),
                errors: Vec::new(),
                state: ExportBatchState::Queued,
                cancel_flag: Arc::new(AtomicBool::new(false)),
            });
            q.worker_active = true;
            q.has_unacknowledged_notice = true;
            prune_finished_batches_locked(&mut q, MAX_FINISHED_BATCH_HISTORY);
        }

        let pruned = dlg.batch_statuses();
        let finished_count = pruned.iter().filter(|b| b.state.is_finished()).count();
        assert_eq!(finished_count, MAX_FINISHED_BATCH_HISTORY);
        assert!(pruned.iter().any(|b| b.id == 100));
        assert!(pruned.iter().any(|b| b.id == 101));

        // Clear finished removes completed/cancelled batches while keeping running & queued ones.
        dlg.clear_finished_batches();
        let remaining = dlg.batch_statuses();
        assert_eq!(remaining.len(), 2);
        assert_eq!(remaining[0].id, 100);
        assert_eq!(remaining[0].state, ExportBatchState::Running);
        assert_eq!(remaining[1].id, 101);
        assert_eq!(remaining[1].state, ExportBatchState::Queued);
        assert!(dlg.is_running());

        // Once active batches finish and are cleared, notice and running state both clear.
        {
            let mut q = dlg.queue.lock().unwrap();
            for b in &mut q.batches {
                b.state = ExportBatchState::Completed;
            }
            q.worker_active = false;
            q.has_unacknowledged_notice = true;
        }
        dlg.clear_finished_batches();
        assert!(dlg.batch_statuses().is_empty());
        assert!(!dlg.is_running());
        assert!(!dlg.has_background_activity_or_notice());
    }

    #[test]
    fn top_bar_pill_queue_panel_and_running_dialog_render_headless() {
        let ctx = egui::Context::default();
        theme::apply_darkroom_theme(&ctx);

        let mut dlg = ExportDialogState::new();
        dlg.open = true;
        dlg.set_queue_popover_open(true);
        {
            let mut q = dlg.queue.lock().unwrap();
            q.worker_active = true;
            q.batches.push(ExportBatchStatus {
                id: 1,
                label: "10 photos - JPEG (Display P3)".to_owned(),
                output_dir: PathBuf::from("exports/client"),
                format_label: "JPEG (Display P3)".to_owned(),
                total: 10,
                completed: 2,
                succeeded: 2,
                current_file: "IMG_0994.CR3".to_owned(),
                errors: Vec::new(),
                state: ExportBatchState::Running,
                cancel_flag: Arc::new(AtomicBool::new(false)),
            });
            q.batches.push(ExportBatchStatus {
                id: 2,
                label: "3 photos - AVIF (sRGB)".to_owned(),
                output_dir: PathBuf::from("exports/web"),
                format_label: "AVIF (sRGB)".to_owned(),
                total: 3,
                completed: 0,
                succeeded: 0,
                current_file: String::new(),
                errors: Vec::new(),
                state: ExportBatchState::Queued,
                cancel_flag: Arc::new(AtomicBool::new(false)),
            });
            q.batches.push(ExportBatchStatus {
                id: 3,
                label: "IMG_0010.ARW - PNG".to_owned(),
                output_dir: PathBuf::from("exports/done"),
                format_label: "PNG (sRGB)".to_owned(),
                total: 1,
                completed: 1,
                succeeded: 0,
                current_file: "IMG_0010.ARW".to_owned(),
                errors: vec!["IMG_0010.ARW: decode failed".to_owned()],
                state: ExportBatchState::CompletedWithErrors,
                cancel_flag: Arc::new(AtomicBool::new(false)),
            });
        }
        {
            let mut p = dlg.progress.lock().unwrap();
            *p = ExportProgress::new(10);
            p.completed = 2;
            p.current_file = "IMG_0994.CR3".to_owned();
        }

        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                Vec2::new(1280.0, 800.0),
            )),
            ..Default::default()
        };

        let mut pill_texts = Vec::new();
        let mut all_texts = Vec::new();
        for frame in 0..3 {
            let mut input = raw_input.clone();
            input.time = Some(1.0 + frame as f64 * 0.2);
            let mut out = ctx.run_ui(input, |ui| {
                let ctx = ui.ctx().clone();
                egui::Panel::top("test_top_bar")
                    .exact_size(34.0)
                    .show(ui, |ui| {
                        ui.horizontal_centered(|ui| {
                            dlg.render_top_bar_pill(ui);
                        });
                    });
                dlg.show_queue_panel(&ctx);
                let _ = dlg.show_export_window_scoped(&ctx, "IMG_0994.CR3", 3, 12);
            });
            out.textures_delta.clear();
            if frame == 2 {
                all_texts = collect_text_shapes(&out.shapes);
                pill_texts = all_texts
                    .iter()
                    .filter(|(_, rect)| rect.bottom() <= 34.0)
                    .map(|(txt, _)| txt.clone())
                    .collect();
            }
        }

        assert!(
            pill_texts.iter().any(|t| t == "Export 2/10 (20%) Q+1"),
            "top-bar pill should show ASCII active+queued summary, got: {pill_texts:?}"
        );
        for txt in &pill_texts {
            assert!(txt.is_ascii(), "pill text must be ASCII-only: {txt:?}");
        }

        for expected in [
            "Export Queue",
            "Clear Finished",
            "New Export...",
            "Open Folder",
            "Cancel",
            "Queue Export",
            "Hide to Background",
            "Cancel Active",
        ] {
            assert!(
                all_texts.iter().any(|(t, _)| t.trim() == expected),
                "expected '{expected}' in rendered UI texts"
            );
        }

        // Verify completed and error pill summaries are strictly ASCII.
        {
            let mut q = dlg.queue.lock().unwrap();
            q.worker_active = false;
            q.batches.clear();
            q.batches.push(ExportBatchStatus {
                id: 10,
                label: "5 photos - JPEG (sRGB)".to_owned(),
                output_dir: PathBuf::from("exports"),
                format_label: "JPEG (sRGB)".to_owned(),
                total: 5,
                completed: 5,
                succeeded: 5,
                current_file: "IMG_0005.jpg".to_owned(),
                errors: Vec::new(),
                state: ExportBatchState::Completed,
                cancel_flag: Arc::new(AtomicBool::new(false)),
            });
        }
        dlg.open = false;
        dlg.set_queue_popover_open(false);
        let mut out_done = ctx.run_ui(raw_input.clone(), |ui| {
            egui::Panel::top("test_top_bar_done")
                .exact_size(34.0)
                .show(ui, |ui| {
                    ui.horizontal_centered(|ui| {
                        dlg.render_top_bar_pill(ui);
                    });
                });
        });
        out_done.textures_delta.clear();
        let done_texts = collect_text_shapes(&out_done.shapes);
        assert!(
            done_texts.iter().any(|(t, _)| t == "Exported 5"),
            "completed pill should show 'Exported 5', got: {done_texts:?}"
        );

        {
            let mut q = dlg.queue.lock().unwrap();
            q.batches[0].state = ExportBatchState::CompletedWithErrors;
            q.batches[0].succeeded = 3;
            q.batches[0].errors = vec!["err1".to_owned(), "err2".to_owned()];
        }
        let mut out_err = ctx.run_ui(raw_input, |ui| {
            egui::Panel::top("test_top_bar_err")
                .exact_size(34.0)
                .show(ui, |ui| {
                    ui.horizontal_centered(|ui| {
                        dlg.render_top_bar_pill(ui);
                    });
                });
        });
        out_err.textures_delta.clear();
        let err_texts = collect_text_shapes(&out_err.shapes);
        assert!(
            err_texts.iter().any(|(t, _)| t == "Export 2 err"),
            "error pill should show 'Export 2 err', got: {err_texts:?}"
        );
    }

    #[test]
    fn composite_rawrcomp_onto_rgba16_srgb_scales_and_applies_layers_at_full_res() {
        use rawr_core::{
            CanvasCropSpec, ComposeDocument, ComposeLayer, ComposeLayerKind, SmartFilter,
        };

        let dlg = ExportDialogState::new();
        assert!(
            dlg.include_compose_layers,
            "include_compose_layers should default to true"
        );

        // Use a 4096x8 strip so max(w, h) / 2048.0 == 2.0 while staying fast in debug builds.
        let (w, h) = (4096u32, 8u32);
        let mut rgba16 = vec![0u16; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                let v = if x < w / 2 { 20u16 * 257 } else { 220u16 * 257 };
                rgba16[idx] = v;
                rgba16[idx + 1] = v;
                rgba16[idx + 2] = v;
                rgba16[idx + 3] = u16::MAX;
            }
        }

        // 1. Default identity document returns the original 16-bit buffer untouched.
        let default_doc = ComposeDocument::default();
        let (id_w, id_h, id_buf) =
            composite_rawrcomp_onto_rgba16_srgb(w, h, rgba16.clone(), &default_doc, None);
        assert_eq!((id_w, id_h), (w, h));
        assert_eq!(id_buf, rgba16);

        // 2. Non-default document with pixel-unit GaussianBlur (radius 2.0 -> scaled to 4.0)
        //    and a 50% red SolidFill overlay layer.
        let mut doc = ComposeDocument::default();
        doc.layers[0]
            .filters
            .push(SmartFilter::GaussianBlur { radius_px: 2.0 });
        let mut red_layer = ComposeLayer::smart_raw_base();
        red_layer.id = "red_fill".to_owned();
        red_layer.name = "Red Tint".to_owned();
        red_layer.opacity = 0.5;
        red_layer.kind = ComposeLayerKind::SolidFill {
            color_rgba: [1.0, 0.0, 0.0, 1.0],
        };
        doc.layers.push(red_layer);

        let (out_w, out_h, out_rgba16) =
            composite_rawrcomp_onto_rgba16_srgb(w, h, rgba16.clone(), &doc, None);
        assert_eq!((out_w, out_h), (w, h));
        assert_eq!(out_rgba16.len(), (w * h * 4) as usize);

        // Verify red SolidFill composited cleanly into 16-bit output on the dark left region.
        let dark_idx = ((4 * w + 100) * 4) as usize;
        assert!(
            out_rgba16[dark_idx] > out_rgba16[dark_idx + 1] + 20_000,
            "red channel should be boosted by 50% red SolidFill: r={}, g={}",
            out_rgba16[dark_idx],
            out_rgba16[dark_idx + 1]
        );

        // Verify resolution scaling (scale = 2.0) widened the GaussianBlur spread across x = 2048
        // compared to unscaled radius_px = 2.0.
        let base_rgba8: Vec<u8> = rgba16.iter().map(|&v| (v >> 8) as u8).collect();
        let unscaled =
            rawr_gpu::ComposeRenderer::new().render_document(&doc, &base_rgba8, w, h, None);
        let probe_idx = ((4 * w + (w / 2 - 4)) * 4) as usize;
        let scaled_g8 = (out_rgba16[probe_idx + 1] >> 8) as u8;
        let unscaled_g8 = unscaled.rgba8[probe_idx + 1];
        assert!(
            scaled_g8 > unscaled_g8,
            "2x resolution scaling should spread GaussianBlur wider across step edge: scaled_g8={scaled_g8}, unscaled_g8={unscaled_g8}"
        );

        // 3. CanvasCropSpec updates output width/height cleanly.
        doc.canvas = CanvasCropSpec {
            crop_uv: Some([0.25, 0.0, 0.75, 1.0]),
            ..Default::default()
        };
        let (crop_w, crop_h, crop_rgba16) =
            composite_rawrcomp_onto_rgba16_srgb(w, h, rgba16, &doc, None);
        assert_eq!((crop_w, crop_h), (2048, 8));
        assert_eq!(crop_rgba16.len(), (2048 * 8 * 4) as usize);
    }

    #[test]
    fn export_dialog_preset_error_display_and_strip_all_skips_exif_extraction() {
        let mut dlg = ExportDialogState::new();
        assert!(dlg.last_preset_error.is_none());
        dlg.last_preset_error = Some("Failed to save export preset: disk full".to_owned());
        dlg.open = true;

        let ctx = egui::Context::default();
        theme::apply_darkroom_theme(&ctx);
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                Vec2::new(1280.0, 800.0),
            )),
            ..Default::default()
        };
        let mut out = ctx.run_ui(raw_input, |ui| {
            let ctx = ui.ctx().clone();
            let _ = dlg.show_export_window_scoped(&ctx, "IMG_0001.ARW", 1, 1);
        });
        assert!(!out.shapes.is_empty());
        out.textures_delta.clear();

        // When embed_exif is false (StripAll), resolve_export_metadata leaves source_exif_raw None.
        let decoded_meta = PhotoMetadata::default();
        let meta = resolve_export_metadata(
            None,
            &decoded_meta,
            Some(Path::new("nonexistent_sample.dng")),
            false,
        );
        assert!(meta.source_exif_raw.is_none());
    }

    #[test]
    fn start_export_batch_with_settings_uses_snapshotted_settings_after_mutation() {
        let ctx = egui::Context::default();
        let lens_db = Arc::new(LensDatabase::default());
        let mut dlg = ExportDialogState::new();
        dlg.settings.format = ExportFormat::Jpeg;
        dlg.settings.color_space = OutputColorSpace::Srgb;
        dlg.settings.output_dir = PathBuf::from("exports/initial");
        dlg.include_compose_layers = true;

        // Start a controlled worker on batch 1 so calling the public
        // `start_export_batch_with_settings` enqueues onto the active queue without
        // needing a physical GPU in headless unit tests.
        let (entered_tx, entered_rx) =
            std::sync::mpsc::channel::<(String, ExportFormat, OutputColorSpace, PathBuf, bool)>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let release_rx = Arc::new(Mutex::new(release_rx));

        assert_eq!(
            dlg.enqueue_batch_internal(
                vec![dummy_job("FIRST_0001.ARW")],
                Arc::clone(&lens_db),
                ctx.clone(),
            ),
            Some(true)
        );

        let queue = Arc::clone(&dlg.queue);
        let progress = Arc::clone(&dlg.progress);
        let worker_release_rx = Arc::clone(&release_rx);
        let handle = std::thread::spawn(move || {
            run_export_queue_worker_with(
                queue,
                progress,
                |_lens_db, settings, include_compose_layers, _idx, job| {
                    let _ = entered_tx.send((
                        job.source_name.clone(),
                        settings.format,
                        settings.color_space,
                        settings.output_dir.clone(),
                        include_compose_layers,
                    ));
                    let _ = worker_release_rx
                        .lock()
                        .expect("release rx lock")
                        .recv_timeout(std::time::Duration::from_secs(5));
                    Ok(format!("out_{}", job.source_name))
                },
            );
        });

        let first = entered_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("batch 1 should enter worker");
        assert_eq!(first.0, "FIRST_0001.ARW");

        // Snapshot custom settings, then mutate `dlg.settings` and `dlg.include_compose_layers`
        // BEFORE enqueuing via `start_export_batch_with_settings`.
        let mut snapshotted = dlg.settings.clone();
        snapshotted.format = ExportFormat::Tiff16;
        snapshotted.color_space = OutputColorSpace::ProPhotoRgb;
        snapshotted.output_dir = PathBuf::from("exports/snapshotted");
        let snapshotted_compose = false;

        dlg.settings.format = ExportFormat::WebP;
        dlg.settings.color_space = OutputColorSpace::DisplayP3;
        dlg.settings.output_dir = PathBuf::from("exports/mutated_later");
        dlg.include_compose_layers = true;

        dlg.start_export_batch_with_settings(
            vec![dummy_job("SNAP_0002.ARW")],
            snapshotted.clone(),
            snapshotted_compose,
            Arc::clone(&lens_db),
            ctx.clone(),
        );

        let statuses = dlg.batch_statuses();
        assert_eq!(statuses.len(), 2);
        assert_eq!(statuses[1].output_dir, PathBuf::from("exports/snapshotted"));
        assert_eq!(statuses[1].format_label, "TIFF 16-bit (ProPhoto)");

        // Release batch 1 and verify the worker executes batch 2 with the snapshotted settings.
        release_tx.send(()).unwrap();
        let second = entered_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("batch 2 should enter worker");
        release_tx.send(()).unwrap();
        handle.join().expect("worker should exit cleanly");

        assert_eq!(second.0, "SNAP_0002.ARW");
        assert_eq!(second.1, ExportFormat::Tiff16);
        assert_eq!(second.2, OutputColorSpace::ProPhotoRgb);
        assert_eq!(second.3, PathBuf::from("exports/snapshotted"));
        assert!(!second.4);

        // Empty job batch on idle state marks progress finished without starting a worker.
        dlg.start_export_batch_with_settings(Vec::new(), snapshotted, false, lens_db, ctx);
        assert!(!dlg.is_running());
        assert!(dlg.progress_snapshot().finished);
    }
}
