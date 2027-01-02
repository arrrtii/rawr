//! Color-managed Export Dialog & Background Batch Queue for `rawr` (Phase 3).
//!
//! Renders full-resolution 16-bit sRGB pixels through a dedicated headless `wgpu`
//! pipeline (`rawr_gpu::HeadlessGpu`) for 100% WYSIWYG parity with the live Develop
//! canvas, then pipes the buffer through `rawr_export::export_rendered_image_with_metadata`
//! for 16-bit Lanczos3 resizing, output sharpening, `moxcms` ICC conversion, EXIF/XMP
//! metadata embedding, and atomic writes.

mod multi_crop_canvas;
mod multi_crop_preview;
mod multi_crop_ui;
mod queue;
mod queue_ui;
mod ui;
mod ui_sections;
mod worker;
pub use multi_crop_preview::{MultiCropPreviewItem, MultiCropScopePreview};
pub(crate) use multi_crop_preview::{
    MultiCropPreviewResult, PREVIEW_MAX_EDGE, analyze_smart_focal_rgba8,
    analyze_smart_focal_rgba16, rgba8_to_preview_color_image, rgba16_to_preview_color_image,
};
pub(crate) use worker::load_enabled_ai_caches;

#[cfg(test)]
mod multi_crop_tests;
#[cfg(test)]
mod tests;

pub use worker::try_composite_rawrcomp_onto_rgba16_srgb;

use multi_crop_preview::MultiCropPreviewCache;
use multi_crop_ui::MultiCropUiState;
use queue::ExportQueueShared;
use rawr_core::EditRecipe;
use rawr_decode::DecodedImage;
use rawr_export::{
    ExportPreset, ExportProgress, ExportSettings, ExportSourceMetadata, MultiCropPlan,
    all_export_presets,
};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, mpsc};

/// Single photo export work item (disk RAW/image or in-memory synthetic RAW).
pub struct ExportJobTarget {
    pub source_name: String,
    pub path: Option<PathBuf>,
    pub in_memory: Option<Arc<DecodedImage>>,
    /// Pre-validated `.rawrai` cache paths for enabled AI enhancement layers (highest priority
    /// first), resolved lazily by the export worker so batch jobs honor AI enhancements
    /// without retaining decoded image buffers in the queue.
    pub ai_cache_paths: Vec<PathBuf>,
    /// Pre-planned collision-free destination path computed for the whole batch upfront.
    pub planned_output_path: Option<PathBuf>,
    /// Preflight error detected while preparing this target (e.g., corrupt sidecar or invalid
    /// AI cache reference) so the worker records an explicit per-photo failure instead of
    /// silently exporting fallback/default edits.
    pub preflight_error: Option<String>,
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

/// Modal state & non-blocking multi-batch background queue handle for the Export Photos dialog.
pub struct ExportDialogState {
    pub open: bool,
    pub check_delivery: bool,
    pub settings: ExportSettings,
    pub include_compose_layers: bool,
    pub scope: ExportScope,
    pub multi_crop: MultiCropPlan,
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
    multi_crop_ui: MultiCropUiState,
    multi_crop_preview: MultiCropPreviewCache,
}

impl Default for ExportDialogState {
    fn default() -> Self {
        Self::new()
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
            check_delivery: false,
            settings: ExportSettings::default(),
            include_compose_layers: true,
            scope: ExportScope::Current,
            multi_crop: MultiCropPlan::default(),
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
            multi_crop_ui: MultiCropUiState::default(),
            multi_crop_preview: MultiCropPreviewCache::default(),
        }
    }

    /// Returns a cloned snapshot of `self.multi_crop` when Multi-Crop mode is enabled.
    pub fn snapshot_multi_crop_plan(&self) -> Option<MultiCropPlan> {
        self.multi_crop.enabled.then(|| self.multi_crop.clone())
    }

    pub(crate) fn multi_crop_preview_index(&self) -> usize {
        self.multi_crop_ui.preview_index
    }

    pub(crate) fn clamp_multi_crop_preview_index(&mut self, total: usize) {
        self.multi_crop_ui.clamp_preview_index(total);
    }

    pub(crate) fn poll_multi_crop_preview(&mut self, ctx: &egui::Context) {
        self.multi_crop_preview.poll(ctx);
    }

    pub(crate) fn clear_multi_crop_inflight(&mut self) {
        self.multi_crop_preview.clear_inflight();
    }

    pub(crate) fn multi_crop_preview_needs_request(&self, request_key: &str) -> bool {
        self.multi_crop_preview.needs_request(request_key)
    }

    pub(crate) fn begin_multi_crop_preview_request(
        &mut self,
        request_key: String,
        photo_key: String,
    ) -> (u64, mpsc::Sender<MultiCropPreviewResult>) {
        self.multi_crop_preview
            .begin_request(request_key, photo_key)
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
}
