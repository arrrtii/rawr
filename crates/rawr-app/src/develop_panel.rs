//! Complete Develop Inspector UI (Phases 2, 3, and 4):
//! - Live GPU histogram, EXIF strip and photo status
//! - Edit tab with collapsible darkroom sections (Profile/LUT/DCP, WB, Light,
//!   Presence, Tone Curve, OKLCH HSL Mixer, 3-Way Color Grading, B&W, Detail,
//!   Optics & Geometry, Effects & Calibration)
//! - Masks tab (Linear, Radial, Brush, Luminance Range, Color Range + boolean ops + local adjustments)
//! - Heal tab (Seamless Heal / Clone tool + Visualize Sensor Spots overlay)
//! - Presets tab (Curated built-in, user-saved, and imported `.xmp` / `.lrtemplate` looks with Amount scaling and live hover preview)
//! - Versions tab (Virtual Copies, Named Snapshots, and Quick/Selective Batch Folder Sync)

use crate::i18n::tr;
use crate::theme;
use crate::widgets::{self, SliderResult, TrackStyle};
use egui::{Color32, CornerRadius, Pos2, Rect, Sense, Stroke, StrokeKind, Ui, Vec2};
use rawr_ai::{
    AiExecutionProvider, AiMaskTarget, AiModelKind, DenoiseModelId, DownloadProgress,
    GenerativeFillModelId, HostHardwareSpec, ModelManager, ModelTier, PeopleMaskPart,
};
use rawr_core::{
    CameraProfileId, EditRecipe, GeometrySettings, HslSettings, LensProfileSource,
    LocalAdjustments, LocalMask, MaskCombineOp, PhotoMetadata, PointColorSwatch, Preset,
    SidecarDocument, SubMask, ToneCurveSettings, ToneMapper,
};
use rawr_gpu::{GpuHistogram, OverlayOptions};
use rawr_optics::{LensDatabase, OpticsMatchInfo, ProfileSourceUsed};
use rawr_platform::AppPaths;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

const MAX_LOCAL_MASKS: usize = 16;
pub const MAX_SPOTS: usize = 32;

/// Targeted Adjustment Tool (TAT) parameter destination when dragging vertically on the canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TatTarget {
    HslHue,
    HslSaturation,
    HslLuminance,
    ToneCurve,
}

impl TatTarget {
    pub fn label(self) -> &'static str {
        match self {
            Self::HslHue => "HSL Hue",
            Self::HslSaturation => "HSL Sat",
            Self::HslLuminance => "HSL Lum",
            Self::ToneCurve => "Tone Curve",
        }
    }
}

/// Interactive canvas tool active on the Develop viewport.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum ActiveCanvasTool {
    #[default]
    PanZoom,
    Crop,
    WbEyedropper,
    TargetedAdjustment(TatTarget),
    PointColorPicker,
    LensBlurFocusPicker,
    GuidedUpright,
    RedEye {
        radius: f32,
    },
    AiObjectBox,
    AiObjectBrush,
    AiObjectPoints,
    AiObjectRemoveBrush {
        radius: f32,
    },
    MaskLinear(usize),
    MaskRadial(usize),
    MaskBrush {
        mask_idx: usize,
        radius: f32,
        feather: f32,
        flow: f32,
    },
    SpotHeal {
        is_heal: bool,
        radius: f32,
        feather: f32,
    },
}

impl ActiveCanvasTool {
    /// Returns true when any interactive MobileSAM AI Object Select tool is active.
    pub fn is_ai_object_select(self) -> bool {
        matches!(
            self,
            Self::AiObjectBox | Self::AiObjectBrush | Self::AiObjectPoints
        )
    }
}

/// Active sub-tab inside the Develop inspector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DevelopTab {
    #[default]
    Edit,
    Masks,
    Heal,
    Presets,
    History,
}

/// Per-person face entry shown in "Select People" portrait chips.
#[derive(Clone)]
pub struct DetectedPersonUi {
    pub index: usize,
    pub face_box_uv: [f32; 4],
    pub thumb: Option<egui::TextureHandle>,
}

impl std::fmt::Debug for DetectedPersonUi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DetectedPersonUi")
            .field("index", &self.index)
            .field("face_box_uv", &self.face_box_uv)
            .field("has_thumb", &self.thumb.is_some())
            .finish()
    }
}

/// Cached ONNX model install status and on-disk sizes so UI frames never issue
/// repeated `Path::is_file()` / `fs::metadata()` syscalls at 60 Hz.
#[derive(Debug, Clone, Default)]
struct ModelStatusSnapshot {
    ready_capability_count: usize,
    tier_models: HashMap<(AiModelKind, ModelTier), (bool, Option<u64>)>,
    denoise_models: HashMap<DenoiseModelId, (bool, Option<u64>)>,
    resolved_denoise: HashMap<(DenoiseModelId, bool), Option<DenoiseModelId>>,
    gen_fill_models: HashMap<GenerativeFillModelId, (bool, Option<u64>)>,
}

/// UI-only transient state for the Develop inspector.
#[derive(Debug, Clone)]
pub struct DevelopPanelState {
    pub active_tab: DevelopTab,
    /// Selected tone curve channel: `0 = Master`, `1 = Red`, `2 = Green`, `3 = Blue`.
    pub curve_channel: usize,
    /// Selected HSL mixer tab: `0 = Hue`, `1 = Saturation`, `2 = Luminance`.
    pub hsl_tab: usize,
    /// Currently selected local mask index inside `recipe.masks`.
    pub selected_mask: Option<usize>,
    pub active_submask: usize,
    /// Input buffer for naming a new snapshot.
    pub new_snapshot_name: String,
    /// Preset currently hovered in the Presets tab for live GPU preview.
    pub hover_preview_preset: Option<Preset>,
    /// Live preset strength multiplier (`0.0..=2.0`, corresponding to `0%..=200%`).
    pub preset_amount: f32,
    /// ID of the currently applied preset being scaled by `preset_amount`, if any.
    pub active_preset_id: Option<String>,
    /// Active brush parameters for newly activated mask brushes.
    pub brush_radius: f32,
    pub brush_feather: f32,
    pub brush_flow: f32,
    /// Active spot heal/clone tool parameters.
    pub spot_is_heal: bool,
    pub spot_radius: f32,
    pub spot_feather: f32,
    /// Strength for offline AI / Deep Denoise (`0.0..=1.0`).
    pub ai_denoise_strength: f32,
    /// User-selected AI Denoise model (`Auto`, RAW-native `TreeNet` / `RawNIND` / `Okeinla`, sRGB, or `BuiltinNlm`).
    pub selected_denoise_model: DenoiseModelId,
    /// Whether the active decoded photo is an un-demosaiced 2x2 Bayer RAW mosaic.
    pub active_photo_is_bayer: bool,
    /// Local ONNX model registry for status display.
    pub model_manager: ModelManager,
    /// Whether an NVIDIA GPU adapter was detected on startup.
    pub is_nvidia_gpu: bool,
    /// Active background ONNX model download progress, if any.
    pub active_download: Option<DownloadProgress>,
    /// One-shot signal to expand the ONNX Models drawer when navigating from Detail.
    pub open_onnx_drawer_once: bool,
    /// Active background AI task status label (e.g. `"Generating AI Sky..."`).
    pub ai_busy_label: Option<String>,
    /// Whether the active background AI job supports cooperative cancellation (e.g. tiled AI Denoise).
    pub ai_can_cancel: bool,
    /// Cached built-in and user/imported presets.
    pub presets: Vec<Preset>,
    /// Input buffer for saving a new user preset.
    pub new_preset_name: String,
    /// Category input buffer for saving a new user preset.
    pub new_preset_category: String,
    /// Whether the inline Save Preset form is expanded in the Presets tab.
    pub show_save_preset_form: bool,
    /// Input buffer for adding a keyword in the Develop metadata editor.
    pub new_keyword_input: String,
    /// Studio Solo Mode: opening one Develop section closes all others.
    pub solo_mode: bool,
    /// Active section id when Solo Mode is enabled (default `"BASIC"`).
    pub active_solo_section: &'static str,
    /// Number of loaded Lensfun XML lens profiles (updated by `app.rs`).
    pub lensfun_profile_count: usize,
    /// Search filter text for manual camera body override picker.
    pub lens_camera_search: String,
    /// Search filter text for manual lens override picker.
    pub lens_model_search: String,
    /// Whether the manual Camera & Lens override drawer is expanded.
    pub show_manual_profile_picker: bool,
    /// Whether an upstream Lensfun XML database update is currently running.
    pub lensfun_updating: bool,
    /// Currently selected Point Color swatch index inside `recipe.point_colors`.
    pub selected_point_color: Option<usize>,
    /// Active Red-Eye removal tool radius (normalized image height fraction).
    pub red_eye_radius: f32,
    /// Active AI Content-Aware Remove brush radius (normalized image height fraction).
    pub remove_brush_radius: f32,
    /// Strength for AI reflection removal (`0.0..=1.0`).
    pub reflection_remove_strength: f32,
    /// Whether an AI depth map is cached and ready for Lens Blur on the active photo.
    pub has_lens_blur_depth: bool,
    /// Whether split Reference View mode is currently active.
    pub reference_view_active: bool,
    /// Strength multiplier for automatic studio portrait retouch presets (`0.25..=1.50`).
    pub retouch_strength: f32,
    /// Live post-apply Amount multiplier for active Adaptive Portrait suite masks (`0.0..=2.0`).
    pub suite_amount: f32,
    /// Detected individual people on the active photo for per-person masking & retouching.
    pub detected_people: Vec<DetectedPersonUi>,
    /// Selected person filter (`None` = All People, `Some(i)` = Person `i + 1`).
    pub selected_person: Option<usize>,
    /// Person index currently hovered in the Masks tab chip bar (for live canvas highlight).
    pub hovered_person: Option<usize>,
    /// Whether automatic portrait person scanning has already run for the active photo.
    pub people_scanned_for_photo: bool,
    /// User-saved reusable Adaptive Presets (storing semantic AI mask recipes + local sliders).
    pub user_adaptive_presets: Vec<rawr_core::UserAdaptivePreset>,
    /// Inline Save Adaptive Preset form toggle & name buffer.
    pub show_save_adaptive_form: bool,
    pub new_adaptive_preset_name: String,
    /// Active tonal zone being dragged directly on the histogram (`0..=4`), if any.
    pub histogram_drag_zone: Option<u8>,
    /// Human-readable display EDR / HDR headroom summary (e.g. `"EDR 2.0x"` or `"SDR 1.0x"`).
    pub edr_info_label: String,
    /// Whether the active display supports extended dynamic range / HDR output.
    pub edr_supported: bool,
    /// Whether the native 10-bit/16-bit float EDR/HDR preview window is currently open.
    pub edr_window_open: bool,
    /// Whether left-click in AI Object Select places negative (`-`) background exclusion points.
    pub object_point_negative: bool,
    /// Summary of active AI Object Select prompts `(has_box, point_count, stroke_count)`,
    /// synced from `Canvas` each frame by `app.rs`.
    pub object_prompt_summary: (bool, usize, usize),
    /// Cached ONNX model install status & file sizes (refreshed lazily when dirty).
    model_status_cache: ModelStatusSnapshot,
    /// When `true`, `model_status_cache` will be refreshed from disk on next inspection.
    model_status_dirty: bool,
    /// Tracks whether an ONNX download was active on the previous frame to auto-refresh on completion.
    prev_active_download: bool,
}

impl Default for DevelopPanelState {
    fn default() -> Self {
        let models_dir = AppPaths::discover()
            .map(|p| p.data_dir.join("models"))
            .unwrap_or_else(|_| PathBuf::from("models"));
        Self {
            active_tab: DevelopTab::Edit,
            curve_channel: 0,
            hsl_tab: 0,
            selected_mask: None,
            active_submask: 0,
            new_snapshot_name: String::new(),
            hover_preview_preset: None,
            preset_amount: 1.0,
            active_preset_id: None,
            brush_radius: 0.04,
            brush_feather: 0.5,
            brush_flow: 0.85,
            spot_is_heal: true,
            spot_radius: 0.025,
            spot_feather: 0.35,
            ai_denoise_strength: 0.55,
            selected_denoise_model: DenoiseModelId::Auto,
            active_photo_is_bayer: false,
            model_manager: ModelManager::new(models_dir),
            is_nvidia_gpu: false,
            active_download: None,
            open_onnx_drawer_once: false,
            ai_busy_label: None,
            ai_can_cancel: false,
            presets: rawr_core::builtin_presets(),
            new_preset_name: String::new(),
            new_preset_category: "User Presets".to_owned(),
            show_save_preset_form: false,
            new_keyword_input: String::new(),
            solo_mode: false,
            active_solo_section: "BASIC",
            lensfun_profile_count: 0,
            lens_camera_search: String::new(),
            lens_model_search: String::new(),
            show_manual_profile_picker: false,
            lensfun_updating: false,
            selected_point_color: None,
            red_eye_radius: 0.018,
            remove_brush_radius: 0.035,
            reflection_remove_strength: 0.65,
            has_lens_blur_depth: false,
            reference_view_active: false,
            retouch_strength: 1.0,
            suite_amount: 1.0,
            detected_people: Vec::new(),
            selected_person: None,
            hovered_person: None,
            people_scanned_for_photo: false,
            user_adaptive_presets: Vec::new(),
            show_save_adaptive_form: false,
            new_adaptive_preset_name: String::new(),
            histogram_drag_zone: None,
            edr_info_label: "SDR 1.0x".to_owned(),
            edr_supported: false,
            edr_window_open: false,
            object_point_negative: false,
            object_prompt_summary: (false, 0, 0),
            model_status_cache: ModelStatusSnapshot::default(),
            model_status_dirty: true,
            prev_active_download: false,
        }
    }
}

impl DevelopPanelState {
    /// Invalidates cached ONNX model install status and sizes so they refresh lazily on next draw.
    pub fn invalidate_model_status_cache(&mut self) {
        self.model_status_dirty = true;
    }

    /// Refreshes the cached ONNX model install status snapshot only when marked dirty
    /// (or immediately after an active download completes).
    pub(crate) fn ensure_model_status_cache(&mut self) {
        let dl_now = self.active_download.is_some();
        if self.prev_active_download && !dl_now {
            self.model_status_dirty = true;
        }
        self.prev_active_download = dl_now;

        if !self.model_status_dirty {
            return;
        }

        let mut snap = ModelStatusSnapshot {
            ready_capability_count: self.model_manager.ready_capability_count(),
            tier_models: HashMap::with_capacity(AiModelKind::ALL.len() * 2),
            denoise_models: HashMap::with_capacity(DenoiseModelId::ALL_OPTIONS.len()),
            resolved_denoise: HashMap::with_capacity(DenoiseModelId::ALL_OPTIONS.len() * 2),
            gen_fill_models: HashMap::with_capacity(GenerativeFillModelId::ALL.len()),
        };

        for tier in [ModelTier::Standard, ModelTier::NvidiaCuda] {
            for kind in AiModelKind::ALL {
                let installed = self.model_manager.is_installed_for_tier(kind, tier);
                let size_bytes = if installed {
                    self.model_manager.installed_size_bytes_for_tier(kind, tier)
                } else {
                    None
                };
                snap.tier_models
                    .insert((kind, tier), (installed, size_bytes));
            }
        }

        for id in DenoiseModelId::ALL_OPTIONS {
            let installed = self.model_manager.is_denoise_model_installed(id);
            let size_bytes = if installed {
                self.model_manager.installed_denoise_size_bytes(id)
            } else {
                None
            };
            snap.denoise_models.insert(id, (installed, size_bytes));
            for is_bayer in [false, true] {
                let resolved_id = self
                    .model_manager
                    .resolve_denoise_model(id, is_bayer)
                    .map(|(spec, _)| spec.id);
                snap.resolved_denoise.insert((id, is_bayer), resolved_id);
            }
        }

        for id in GenerativeFillModelId::ALL {
            let installed = self.model_manager.is_generative_fill_installed(id);
            let size_bytes = if installed {
                self.model_manager.installed_generative_fill_size_bytes(id)
            } else {
                None
            };
            snap.gen_fill_models.insert(id, (installed, size_bytes));
        }

        self.model_status_cache = snap;
        self.model_status_dirty = false;
    }

    pub(crate) fn cached_is_installed_for_tier(&self, kind: AiModelKind, tier: ModelTier) -> bool {
        self.model_status_cache
            .tier_models
            .get(&(kind, tier))
            .is_some_and(|&(installed, _)| installed)
    }

    fn cached_installed_size_for_tier(&self, kind: AiModelKind, tier: ModelTier) -> Option<u64> {
        self.model_status_cache
            .tier_models
            .get(&(kind, tier))
            .and_then(|&(_, size)| size)
    }

    pub(crate) fn cached_is_denoise_installed(&self, id: DenoiseModelId) -> bool {
        self.model_status_cache
            .denoise_models
            .get(&id)
            .is_some_and(|&(installed, _)| installed)
    }

    fn cached_denoise_size_bytes(&self, id: DenoiseModelId) -> Option<u64> {
        self.model_status_cache
            .denoise_models
            .get(&id)
            .and_then(|&(_, size)| size)
    }

    pub(crate) fn cached_is_gen_fill_installed(&self, id: GenerativeFillModelId) -> bool {
        self.model_status_cache
            .gen_fill_models
            .get(&id)
            .is_some_and(|&(installed, _)| installed)
    }

    fn cached_gen_fill_size_bytes(&self, id: GenerativeFillModelId) -> Option<u64> {
        self.model_status_cache
            .gen_fill_models
            .get(&id)
            .and_then(|&(_, size)| size)
    }

    fn cached_resolved_denoise_id(
        &self,
        id: DenoiseModelId,
        is_bayer: bool,
    ) -> Option<DenoiseModelId> {
        self.model_status_cache
            .resolved_denoise
            .get(&(id, is_bayer))
            .copied()
            .flatten()
    }
}

/// Action signals emitted by [`render_develop_inspector`] for `app.rs` to execute.
#[derive(Debug, Default)]
pub struct DevelopPanelOutput {
    pub changed: bool,
    pub committed: bool,
    pub curation_changed: bool,
    pub overlays_changed: bool,
    pub load_lut_requested: bool,
    pub clear_lut_requested: bool,
    pub load_dcp_requested: bool,
    pub clear_dcp_requested: bool,
    pub create_snapshot_name: Option<String>,
    pub restore_recipe: Option<EditRecipe>,
    pub create_virtual_copy: bool,
    pub switch_virtual_copy: Option<Option<String>>,
    pub copy_settings: bool,
    pub paste_settings: bool,
    pub sync_folder_settings: bool,
    pub open_copy_settings_dialog: bool,
    pub open_paste_settings_dialog: bool,
    pub open_sync_folder_dialog: bool,
    pub apply_preset: Option<Preset>,
    pub save_user_preset: Option<(String, String)>,
    pub delete_user_preset: Option<String>,
    pub import_xmp_preset: bool,
    pub import_preset_folder: bool,
    pub preset_amount_changed: bool,
    pub preset_amount_committed: bool,
    pub export_requested: bool,
    pub reload_shaders_requested: bool,
    pub generate_ai_mask: Option<AiMaskTarget>,
    pub run_ai_denoise: Option<f32>,
    pub cancel_ai_job: bool,
    pub download_ai_model: Option<(AiModelKind, ModelTier)>,
    pub download_all_mask_models: Option<ModelTier>,
    pub download_denoise_model: Option<DenoiseModelId>,
    pub download_gen_fill_model: Option<GenerativeFillModelId>,
    pub cancel_ai_download: bool,
    pub import_ai_model: Option<(AiModelKind, ModelTier)>,
    pub import_denoise_model: Option<DenoiseModelId>,
    pub delete_ai_model: Option<(AiModelKind, ModelTier)>,
    pub delete_denoise_model: Option<DenoiseModelId>,
    pub delete_gen_fill_model: Option<GenerativeFillModelId>,
    pub auto_tone_requested: bool,
    pub reset_all_requested: bool,
    pub load_lensfun_dir_requested: bool,
    pub load_lcp_file_requested: bool,
    pub clear_lcp_file_requested: bool,
    pub update_lensfun_db_requested: bool,
    pub generate_lens_blur_depth: bool,
    pub run_auto_upright: bool,
    pub solve_guided_upright: bool,
    pub generate_people_mask: Option<PeopleMaskPart>,
    pub apply_auto_retouch: Option<String>,
    pub apply_user_adaptive_preset: Option<String>,
    pub save_user_adaptive_preset: Option<String>,
    pub delete_user_adaptive_preset: Option<String>,
    pub scan_portrait_people: bool,
    pub update_stale_ai_masks: bool,
    pub run_auto_blemish_spots: bool,
    pub suite_amount_changed: bool,
    pub suite_amount_committed: bool,
    pub run_super_resolution: bool,
    pub toggle_reference_view: bool,
    pub toggle_ai_denoise_layer: Option<bool>,
    pub clear_ai_denoise_layer: bool,
    pub save_enhanced_dng_requested: bool,
    pub run_remove_reflections: Option<f32>,
    pub run_remove_bg_people: bool,
    pub toggle_ai_remove_layer: Option<bool>,
    pub clear_ai_remove_layer: bool,
    pub toggle_ai_super_res_layer: Option<bool>,
    pub clear_ai_super_res_layer: bool,
    pub toggle_edr_window: bool,
    pub undo_object_prompt: bool,
    pub clear_object_prompt: bool,
}

impl DevelopPanelOutput {
    #[inline]
    fn apply_slider(&mut self, r: SliderResult) {
        self.changed |= r.changed;
        self.committed |= r.committed;
    }
}

/// Renders the full right-hand Develop Inspector panel.
#[allow(clippy::too_many_arguments)]
pub fn render_develop_inspector(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    sidecar: &mut SidecarDocument,
    metadata: Option<&PhotoMetadata>,
    hist: &GpuHistogram,
    overlays: &mut OverlayOptions,
    active_tool: &mut ActiveCanvasTool,
    has_lut: bool,
    has_dcp: bool,
    lens_db: &LensDatabase,
    optics_info: &OpticsMatchInfo,
    has_clipboard: bool,
) -> DevelopPanelOutput {
    let mut out = DevelopPanelOutput::default();
    state.hover_preview_preset = None;

    let spacing = ui.spacing().item_spacing;
    ui.spacing_mut().item_spacing.y = 0.0;
    let hist_id = ui.make_persistent_id("rawr_histogram_open");
    let mut open = ui.data(|data| data.get_temp(hist_id).unwrap_or(true));
    let (header, toggle) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), 22.0), Sense::click());
    if toggle.clicked() {
        open = !open;
        ui.data_mut(|data| data.insert_temp(hist_id, open));
    }
    paint_section_header(ui, header, tr("Histogram"), 11.0, open, theme::TEXT_MUTED);
    if open {
        render_interactive_histogram(ui, state, recipe, hist, overlays, &mut out);
        if let Some(meta) = metadata {
            render_exif_card(ui, meta);
        }
    }
    render_photo_status(ui, state, sidecar, &mut out);
    render_tool_strip(ui, state, recipe, overlays, active_tool, &mut out);

    let scroll_h = (ui.available_height() - FOOTER_HEIGHT).max(0.0);
    egui::ScrollArea::vertical()
        .id_salt(("rawr_develop_inspector_scroll", state.active_tab as u8))
        .max_height(scroll_h)
        .min_scrolled_height(0.0)
        .auto_shrink([false, false])
        .show(ui, |ui| {
            if state.active_tab != DevelopTab::Edit {
                ui.spacing_mut().item_spacing = spacing;
            }
            match state.active_tab {
                DevelopTab::Edit => render_edit_tab(
                    ui,
                    state,
                    recipe,
                    sidecar,
                    metadata,
                    active_tool,
                    has_lut,
                    has_dcp,
                    lens_db,
                    optics_info,
                    &mut out,
                ),
                DevelopTab::Masks => {
                    render_masks_tab(ui, state, recipe, overlays, active_tool, &mut out);
                }
                DevelopTab::Heal => {
                    render_heal_tab(ui, state, recipe, sidecar, overlays, active_tool, &mut out);
                }
                DevelopTab::Presets => {
                    render_presets_tab(ui, state, recipe, &mut out);
                }
                DevelopTab::History => {
                    render_versions_tab(ui, state, sidecar, has_clipboard, &mut out);
                }
            }
        });

    render_develop_footer(ui, recipe, has_clipboard, &mut out);
    ui.spacing_mut().item_spacing = spacing;

    out
}

/// Maps a normalized horizontal position `t` in `0.0..=1.0` across the histogram
/// into 5 darkroom tonal zones:
/// `0 = Blacks`, `1 = Shadows`, `2 = Exposure`, `3 = Highlights`, `4 = Whites`.
fn histogram_zone_from_t(t: f32) -> u8 {
    if t < 0.15 {
        0
    } else if t < 0.35 {
        1
    } else if t < 0.65 {
        2
    } else if t < 0.85 {
        3
    } else {
        4
    }
}

/// Returns the normalized `[start, end]` horizontal range of a histogram tonal zone.
fn histogram_zone_bounds(zone: u8) -> (f32, f32) {
    match zone {
        0 => (0.00, 0.15),
        1 => (0.15, 0.35),
        2 => (0.35, 0.65),
        3 => (0.65, 0.85),
        _ => (0.85, 1.00),
    }
}

/// Formats the inline histogram zone readout label (e.g. `"Exposure  +0.45 EV"` or `"Shadows  +18"`).
fn histogram_zone_readout(zone: u8, recipe: &EditRecipe) -> String {
    match zone {
        0 => {
            let v = recipe.blacks;
            let sign = if v > 0.05 { "+" } else { "" };
            tr_format!("Blacks  {0}{1}", sign, format_args!("{:.0}", v))
        }
        1 => {
            let v = recipe.shadows;
            let sign = if v > 0.05 { "+" } else { "" };
            tr_format!("Shadows  {0}{1}", sign, format_args!("{:.0}", v))
        }
        2 => {
            let v = recipe.exposure;
            let sign = if v > 0.0005 { "+" } else { "" };
            tr_format!("Exposure  {0}{1} EV", sign, format_args!("{:.2}", v))
        }
        3 => {
            let v = recipe.highlights;
            let sign = if v > 0.05 { "+" } else { "" };
            tr_format!("Highlights  {0}{1}", sign, format_args!("{:.0}", v))
        }
        _ => {
            let v = recipe.whites;
            let sign = if v > 0.05 { "+" } else { "" };
            tr_format!("Whites  {0}{1}", sign, format_args!("{:.0}", v))
        }
    }
}

/// Applies a horizontal drag delta (in pixels) over histogram width `hist_w` to the given tonal zone.
/// Returns `true` if the recipe parameter changed.
fn apply_histogram_zone_drag(recipe: &mut EditRecipe, zone: u8, dx: f32, hist_w: f32) -> bool {
    if dx.abs() <= f32::EPSILON {
        return false;
    }
    let w = hist_w.max(160.0);
    let (field, lo, hi, scale) = match zone {
        0 => (&mut recipe.blacks, -100.0, 100.0, 200.0 / w),
        1 => (&mut recipe.shadows, -100.0, 100.0, 200.0 / w),
        2 => (&mut recipe.exposure, -5.0, 5.0, 4.0 / w),
        3 => (&mut recipe.highlights, -100.0, 100.0, 200.0 / w),
        _ => (&mut recipe.whites, -100.0, 100.0, 200.0 / w),
    };
    let next = (*field + dx * scale).clamp(lo, hi);
    if (next - *field).abs() > 1e-5 {
        *field = next;
        true
    } else {
        false
    }
}

/// Resets a histogram tonal zone parameter back to `0.0`.
/// Returns `true` if the parameter was non-zero and got reset.
fn reset_histogram_zone(recipe: &mut EditRecipe, zone: u8) -> bool {
    let field = match zone {
        0 => &mut recipe.blacks,
        1 => &mut recipe.shadows,
        2 => &mut recipe.exposure,
        3 => &mut recipe.highlights,
        _ => &mut recipe.whites,
    };
    if field.abs() > 1e-4 {
        *field = 0.0;
        true
    } else {
        false
    }
}

/// Renders the split SDR (left 75%) + HDR Headroom `+0..+4 EV` (right 25%) histogram canvas
/// when `recipe.hdr_edit` is enabled. Returns `(full_rect, sdr_inner, hdr_inner)`.
fn draw_hdr_split_histogram(
    ui: &mut Ui,
    hist: &GpuHistogram,
    show_clipping: bool,
) -> (Rect, Rect, Rect) {
    let desired = Vec2::new(ui.available_width(), 108.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let inner = rect.shrink2(Vec2::new(6.0, 8.0));
    let divider_x = inner.left() + inner.width() * 0.75;
    let sdr_inner = Rect::from_min_max(
        inner.left_top(),
        Pos2::new((divider_x - 2.0).max(inner.left() + 1.0), inner.bottom()),
    );
    let hdr_inner = Rect::from_min_max(
        Pos2::new((divider_x + 2.0).min(inner.right() - 1.0), inner.top()),
        inner.right_bottom(),
    );

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        painter.rect(
            rect,
            CornerRadius::same(2),
            theme::BG_DEEP,
            Stroke::new(1.0, theme::BORDER_HAIRLINE),
            StrokeKind::Inside,
        );

        // Subtle distinct backdrop for the right-hand HDR Headroom (+0..+4 EV) zone
        let hdr_bg_rect = Rect::from_min_max(
            Pos2::new(divider_x, rect.top() + 1.0),
            Pos2::new(rect.right() - 1.0, rect.bottom() - 1.0),
        );
        painter.rect_filled(
            hdr_bg_rect,
            CornerRadius {
                nw: 0,
                sw: 0,
                ne: 5,
                se: 5,
            },
            Color32::from_rgba_unmultiplied(36, 40, 52, 64),
        );

        let sdr_w = sdr_inner.width().max(1.0);
        let hdr_w = hdr_inner.width().max(1.0);
        let h = inner.height().max(1.0);

        // Subtle SDR exposure zone guide lines (Blacks | Shadows | Midtones | Highlights | Whites)
        for i in 1..4 {
            let x = sdr_inner.left() + sdr_w * (i as f32 / 4.0);
            painter.line_segment(
                [Pos2::new(x, inner.top()), Pos2::new(x, inner.bottom())],
                Stroke::new(0.75, Color32::from_white_alpha(14)),
            );
        }

        // 4-stop HDR visualization palette: +1 Cyan, +2 Green, +3 Yellow, +4 Red
        let stop_colors: [(Color32, Color32, &str); 4] = [
            (
                Color32::from_rgba_unmultiplied(34, 211, 238, 86),
                Color32::from_rgba_unmultiplied(34, 211, 238, 225),
                "+1",
            ),
            (
                Color32::from_rgba_unmultiplied(74, 222, 128, 86),
                Color32::from_rgba_unmultiplied(74, 222, 128, 225),
                "+2",
            ),
            (
                Color32::from_rgba_unmultiplied(250, 204, 21, 90),
                Color32::from_rgba_unmultiplied(250, 204, 21, 230),
                "+3",
            ),
            (
                Color32::from_rgba_unmultiplied(248, 113, 113, 96),
                Color32::from_rgba_unmultiplied(248, 113, 113, 235),
                "+4",
            ),
        ];

        // Subtle vertical stop dividers + crisp top/bottom tick marks for +1..+4 EV
        for q in 1..4 {
            let x = hdr_inner.left() + hdr_w * (q as f32 / 4.0);
            painter.line_segment(
                [Pos2::new(x, inner.top()), Pos2::new(x, inner.bottom())],
                Stroke::new(0.75, Color32::from_white_alpha(16)),
            );
            painter.line_segment(
                [
                    Pos2::new(x, rect.top() + 1.0),
                    Pos2::new(x, rect.top() + 4.5),
                ],
                Stroke::new(0.9, Color32::from_white_alpha(52)),
            );
            painter.line_segment(
                [
                    Pos2::new(x, rect.bottom() - 4.5),
                    Pos2::new(x, rect.bottom() - 1.0),
                ],
                Stroke::new(0.9, Color32::from_white_alpha(52)),
            );
        }

        if hist.total_pixels > 0 {
            let sdr_peak = (hist.scale_peak as f32).max(1.0);

            let draw_sdr_channel = |bins: &[u32; 256], fill: Color32, stroke_col: Color32| {
                let mut pts = Vec::with_capacity(256);
                let step = sdr_w / 255.0;
                for (i, &count) in bins.iter().enumerate() {
                    let norm = (count as f32 / sdr_peak).sqrt().min(1.0);
                    let x = sdr_inner.left() + i as f32 * step;
                    let y = sdr_inner.bottom() - norm * h;
                    pts.push(Pos2::new(x, y));

                    if count > 0 {
                        painter.line_segment(
                            [Pos2::new(x, sdr_inner.bottom()), Pos2::new(x, y)],
                            Stroke::new(step.max(1.0), fill),
                        );
                    }
                }
                painter.add(egui::Shape::line(pts, Stroke::new(1.1, stroke_col)));
            };

            draw_sdr_channel(
                &hist.luma,
                Color32::from_rgba_unmultiplied(185, 185, 195, 42),
                Color32::from_rgba_unmultiplied(210, 210, 220, 120),
            );
            draw_sdr_channel(
                &hist.r,
                Color32::from_rgba_unmultiplied(239, 68, 68, 52),
                Color32::from_rgba_unmultiplied(248, 113, 113, 190),
            );
            draw_sdr_channel(
                &hist.g,
                Color32::from_rgba_unmultiplied(34, 197, 94, 52),
                Color32::from_rgba_unmultiplied(74, 222, 128, 190),
            );
            draw_sdr_channel(
                &hist.b,
                Color32::from_rgba_unmultiplied(59, 130, 246, 56),
                Color32::from_rgba_unmultiplied(96, 165, 250, 200),
            );

            // Plot 64 HDR headroom bins (+0..+4 EV) normalized cleanly against histogram peak
            let hdr_peak = hist.hdr_bins.iter().copied().max().unwrap_or(0);
            let hdr_norm_peak = (hist.scale_peak as f32).max(hdr_peak as f32).max(1.0);
            let hdr_step = hdr_w / 63.0;

            for (q, &(fill_col, stroke_col, _)) in stop_colors.iter().enumerate() {
                let start_bin = q * 16;
                let end_bin = start_bin + 16;
                let mut pts = Vec::with_capacity(17);

                if q > 0 {
                    let prev_i = start_bin - 1;
                    let prev_count = hist.hdr_bins[prev_i];
                    let prev_norm = (prev_count as f32 / hdr_norm_peak).sqrt().min(1.0);
                    let px = hdr_inner.left() + prev_i as f32 * hdr_step;
                    let py = if prev_count > 0 {
                        (hdr_inner.bottom() - prev_norm * h).min(hdr_inner.bottom() - 1.5)
                    } else {
                        hdr_inner.bottom()
                    };
                    pts.push(Pos2::new(px, py));
                }

                for (i, &count) in hist
                    .hdr_bins
                    .iter()
                    .enumerate()
                    .take(end_bin)
                    .skip(start_bin)
                {
                    let norm = (count as f32 / hdr_norm_peak).sqrt().min(1.0);
                    let x = hdr_inner.left() + i as f32 * hdr_step;
                    let y = if count > 0 {
                        (hdr_inner.bottom() - norm * h).min(hdr_inner.bottom() - 1.5)
                    } else {
                        hdr_inner.bottom()
                    };
                    pts.push(Pos2::new(x, y));

                    if count > 0 {
                        painter.line_segment(
                            [Pos2::new(x, hdr_inner.bottom()), Pos2::new(x, y)],
                            Stroke::new(hdr_step.max(1.2), fill_col),
                        );
                    }
                }
                painter.add(egui::Shape::line(pts, Stroke::new(1.15, stroke_col)));
            }
        } else {
            painter.text(
                sdr_inner.center(),
                egui::Align2::CENTER_CENTER,
                tr("No image loaded"),
                egui::FontId::proportional(11.5),
                theme::TEXT_MUTED,
            );
        }

        // Crisp vertical hairline divider separating SDR | HDR
        painter.line_segment(
            [
                Pos2::new(divider_x, rect.top() + 1.0),
                Pos2::new(divider_x, rect.bottom() - 1.0),
            ],
            Stroke::new(1.0, Color32::from_white_alpha(64)),
        );
        painter.text(
            Pos2::new(divider_x - 3.5, rect.top() + 1.5),
            egui::Align2::RIGHT_TOP,
            "SDR",
            egui::FontId::monospace(7.5),
            Color32::from_white_alpha(96),
        );
        painter.text(
            Pos2::new(divider_x + 3.5, rect.top() + 1.5),
            egui::Align2::LEFT_TOP,
            "HDR",
            egui::FontId::monospace(7.5),
            Color32::from_rgb(245, 158, 11),
        );

        // Tiny crisp +1, +2, +3, +4 stop labels along the bottom edge of the HDR zone
        for (q, &(_, stroke_col, tick_label)) in stop_colors.iter().enumerate() {
            let cx = hdr_inner.left() + hdr_w * ((q as f32 + 0.5) / 4.0);
            painter.text(
                Pos2::new(cx, rect.bottom() - 0.5),
                egui::Align2::CENTER_BOTTOM,
                tick_label,
                egui::FontId::monospace(7.5),
                stroke_col.gamma_multiply(0.85),
            );
        }

        // Shadow & highlight clipping indicator dots in top corners
        let shadow_color = if hist.shadow_clip_pct > 0.1 {
            Color32::from_rgb(59, 130, 246)
        } else {
            Color32::from_white_alpha(28)
        };
        let highlight_color = if hist.highlight_clip_pct > 0.1 {
            Color32::from_rgb(239, 68, 68)
        } else {
            Color32::from_white_alpha(28)
        };
        painter.circle_filled(
            Pos2::new(rect.left() + 9.0, rect.top() + 9.0),
            3.5,
            shadow_color,
        );
        painter.circle_filled(
            Pos2::new(rect.right() - 9.0, rect.top() + 9.0),
            3.5,
            highlight_color,
        );

        if show_clipping {
            painter.rect_stroke(
                rect,
                CornerRadius::same(2),
                Stroke::new(1.2, Color32::from_rgb(239, 68, 68)),
                StrokeKind::Inside,
            );
        }
    }

    (rect, sdr_inner, hdr_inner)
}

fn render_interactive_histogram(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    hist: &GpuHistogram,
    overlays: &mut OverlayOptions,
    out: &mut DevelopPanelOutput,
) {
    let (rect, sdr_inner) = if recipe.hdr_edit {
        let (rect, sdr_inner, _hdr_inner) =
            draw_hdr_split_histogram(ui, hist, overlays.show_clipping);
        (rect, sdr_inner)
    } else {
        // Render base GPU RGB+Luma histogram using a shadow copy of `show_clipping` so our
        // interactive overlay cleanly disambiguates zone drags/double-clicks from clipping toggles.
        let mut display_clipping = overlays.show_clipping;
        let hist_resp = widgets::histogram_widget(ui, hist, &mut display_clipping);
        let rect = hist_resp.rect;
        let inner = rect.shrink2(Vec2::new(6.0, 8.0));
        (rect, inner)
    };
    let w = sdr_inner.width().max(1.0);

    let drag_resp = ui.interact(
        rect,
        ui.make_persistent_id("rawr_histogram_direct_drag"),
        Sense::click_and_drag(),
    );

    let hdr_edit = recipe.hdr_edit;
    let in_sdr_region = |pos: Pos2| -> bool { !hdr_edit || pos.x <= sdr_inner.right() + 2.0 };
    let pos_to_zone = |pos: Pos2| -> u8 {
        let t = ((pos.x - sdr_inner.left()) / w).clamp(0.0, 1.0);
        histogram_zone_from_t(t)
    };
    let in_clip_corner = |pos: Pos2| -> bool {
        pos.y <= rect.top() + 20.0 && (pos.x <= rect.left() + 20.0 || pos.x >= rect.right() - 20.0)
    };

    if drag_resp.double_clicked() {
        if let Some(pos) = drag_resp.interact_pointer_pos()
            && !in_clip_corner(pos)
            && in_sdr_region(pos)
        {
            let zone = pos_to_zone(pos);
            if reset_histogram_zone(recipe, zone) {
                out.changed = true;
                out.committed = true;
            }
        }
        state.histogram_drag_zone = None;
    } else {
        if drag_resp.drag_started()
            && let Some(pos) = drag_resp.interact_pointer_pos()
            && !in_clip_corner(pos)
            && in_sdr_region(pos)
        {
            state.histogram_drag_zone = Some(pos_to_zone(pos));
        }

        if drag_resp.dragged() {
            if state.histogram_drag_zone.is_none()
                && let Some(pos) = drag_resp.interact_pointer_pos()
                && !in_clip_corner(pos)
                && in_sdr_region(pos)
            {
                state.histogram_drag_zone = Some(pos_to_zone(pos));
            }
            if let Some(zone) = state.histogram_drag_zone {
                let dx = drag_resp.drag_delta().x;
                if apply_histogram_zone_drag(recipe, zone, dx, w) {
                    out.changed = true;
                }
            }
        }

        if drag_resp.drag_stopped() && state.histogram_drag_zone.take().is_some() {
            out.committed = true;
        }

        if drag_resp.clicked()
            && let Some(pos) = drag_resp.interact_pointer_pos()
            && in_clip_corner(pos)
        {
            overlays.show_clipping = !overlays.show_clipping;
            out.overlays_changed = true;
        }
    }

    let hovered_zone = drag_resp.hover_pos().and_then(|pos| {
        if in_clip_corner(pos) || !in_sdr_region(pos) {
            None
        } else {
            Some(pos_to_zone(pos))
        }
    });
    let active_zone = state.histogram_drag_zone.or(hovered_zone);

    if let Some(zone) = active_zone
        && ui.is_rect_visible(rect)
    {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        let painter = ui.painter();
        let (z0, z1) = histogram_zone_bounds(zone);
        let zone_rect = Rect::from_min_max(
            Pos2::new(sdr_inner.left() + z0 * w, rect.top() + 1.0),
            Pos2::new(sdr_inner.left() + z1 * w, rect.bottom() - 1.0),
        );
        let is_dragging = state.histogram_drag_zone.is_some();
        let fill_alpha = if is_dragging { 30 } else { 16 };
        painter.rect_filled(
            zone_rect,
            CornerRadius::ZERO,
            Color32::from_white_alpha(fill_alpha),
        );
        let edge_stroke = Stroke::new(
            0.8,
            Color32::from_white_alpha(if is_dragging { 48 } else { 24 }),
        );
        painter.line_segment([zone_rect.left_top(), zone_rect.left_bottom()], edge_stroke);
        painter.line_segment(
            [zone_rect.right_top(), zone_rect.right_bottom()],
            edge_stroke,
        );

        // Compact inline overlay label inside top-left of histogram (clear of shadow clip dot)
        let label = histogram_zone_readout(zone, recipe);
        let font = egui::FontId::monospace(10.0);
        let text_col = if is_dragging {
            Color32::WHITE
        } else {
            theme::TEXT_PRIMARY
        };
        let galley = painter.layout_no_wrap(label, font, text_col);
        let pill_min = Pos2::new(rect.left() + 17.0, rect.top() + 4.0);
        let pill_rect = Rect::from_min_size(
            pill_min,
            Vec2::new(galley.size().x + 10.0, galley.size().y + 4.0),
        );
        painter.rect(
            pill_rect,
            CornerRadius::same(4),
            Color32::from_rgba_unmultiplied(16, 16, 20, 210),
            Stroke::new(0.75, Color32::from_white_alpha(32)),
            StrokeKind::Inside,
        );
        painter.galley(
            Pos2::new(pill_min.x + 5.0, pill_min.y + 2.0),
            galley,
            text_col,
        );
    }

    let hover_text = if recipe.hdr_edit {
        let hdr_pixels: u64 = hist.hdr_bins.iter().map(|&c| c as u64).sum();
        let hdr_pct = if hist.total_pixels > 0 {
            (hdr_pixels as f32 / hist.total_pixels as f32) * 100.0
        } else {
            0.0
        };
        tr_format!(
            "Drag SDR region (left) horizontally to adjust Blacks / Shadows / Exposure / Highlights / Whites | Double-click to reset\nClick corner dots (or press J) to toggle clipping overlay\nShadows clipped: {0}%  |  Highlights clipped: {1}%\nHDR Headroom (+0..+4 EV): {2}% pixels above SDR white (+1 Cyan, +2 Green, +3 Yellow, +4 Red)",
            format_args!("{:.2}", hist.shadow_clip_pct),
            format_args!("{:.2}", hist.highlight_clip_pct),
            format_args!("{:.2}", hdr_pct)
        )
    } else {
        tr_format!(
            "Drag horizontally to adjust Blacks / Shadows / Exposure / Highlights / Whites | Double-click to reset\nClick corner dots (or press J) to toggle clipping overlay\nShadows clipped: {0}%  |  Highlights clipped: {1}%",
            format_args!("{:.2}", hist.shadow_clip_pct),
            format_args!("{:.2}", hist.highlight_clip_pct)
        )
    };
    drag_resp.on_hover_text(hover_text);
}

#[derive(Clone, Copy)]
enum InspectorIcon {
    Crop,
    Heal,
    Eye,
    Linear,
    Radial,
    Brush,
    Dropper,
    Profiles,
}

fn icon_button(
    ui: &mut Ui,
    rect: Rect,
    id: egui::Id,
    icon: InspectorIcon,
    active: bool,
    tip: &str,
) -> egui::Response {
    let resp = ui
        .interact(rect, id, Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    let painter = ui.painter();
    let center = rect.center();
    let color = if active {
        painter.rect_filled(
            Rect::from_center_size(center, Vec2::splat(22.0)),
            10,
            Color32::from_gray(70),
        );
        Color32::WHITE
    } else if resp.hovered() || resp.has_focus() {
        Color32::from_gray(216)
    } else {
        Color32::from_gray(164)
    };
    let stroke = Stroke::new(1.2, color);
    let p = |x, y| center + Vec2::new(x, y);
    let line = |points: &[(f32, f32)]| {
        painter.add(egui::Shape::line(
            points.iter().map(|&(x, y)| p(x, y)).collect(),
            stroke,
        ));
    };
    match icon {
        InspectorIcon::Crop => {
            line(&[(-5., -8.), (-5., 5.), (8., 5.)]);
            line(&[(-8., -5.), (5., -5.), (5., 8.)]);
        }
        InspectorIcon::Heal => {
            painter.circle_stroke(p(-1.5, 1.5), 5., stroke);
            line(&[
                (-3., -6.),
                (0., -7.),
                (3., -6.5),
                (5.5, -4.5),
                (7., -1.),
                (7., 2.),
            ]);
            line(&[(4., -0.5), (7., 2.5), (9., -1.)]);
        }
        InspectorIcon::Eye => {
            line(&[
                (-8., 0.),
                (-5., -3.),
                (-2., -4.5),
                (2., -4.5),
                (5., -3.),
                (8., 0.),
                (5., 3.),
                (2., 4.5),
                (-2., 4.5),
                (-5., 3.),
                (-8., 0.),
            ]);
            painter.circle_stroke(center, 2.5, stroke);
        }
        InspectorIcon::Linear => {
            painter.rect_stroke(
                Rect::from_center_size(center, Vec2::new(15., 13.)),
                1,
                stroke,
                StrokeKind::Inside,
            );
            for (y, alpha) in [(-3., 1.), (0., 0.72), (3., 0.45)] {
                painter.line_segment(
                    [p(-5., y), p(5., y)],
                    Stroke::new(1.2, color.gamma_multiply(alpha)),
                );
            }
        }
        InspectorIcon::Radial => {
            painter.add(egui::Shape::ellipse_stroke(
                center,
                Vec2::new(7.5, 5.),
                stroke,
            ));
            painter.circle_filled(center, 1., color);
        }
        InspectorIcon::Brush => {
            line(&[(-4., 2.), (5., -7.), (7., -7.), (7., -5.), (-1., 4.)]);
            line(&[
                (-1., 4.),
                (-2., 6.),
                (-4., 7.),
                (-8., 7.),
                (-6., 5.),
                (-5., 2.),
                (-4., 2.),
                (-1., 4.),
            ]);
            line(&[(-2., 0.), (1., 2.)]);
        }
        InspectorIcon::Dropper => {
            line(&[
                (-1., -3.),
                (-6., 2.),
                (-6., 4.),
                (-7., 7.),
                (-4., 6.),
                (-2., 6.),
                (3., 1.),
            ]);
            line(&[(-2., -4.), (4., 2.)]);
            line(&[
                (0., -3.),
                (4., -7.),
                (6., -7.),
                (7., -6.),
                (7., -4.),
                (3., 0.),
            ]);
        }
        InspectorIcon::Profiles => {
            for x in [-3.5, 3.5] {
                for y in [-3.5, 3.5] {
                    painter.rect_stroke(
                        Rect::from_center_size(p(x, y), Vec2::splat(5.)),
                        0,
                        stroke,
                        StrokeKind::Inside,
                    );
                }
            }
        }
    }
    resp.on_hover_text(tip)
}

fn render_tool_strip(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    overlays: &mut OverlayOptions,
    active_tool: &mut ActiveCanvasTool,
    out: &mut DevelopPanelOutput,
) {
    use InspectorIcon::*;
    let (id, toolbar) = ui.allocate_space(Vec2::new(ui.available_width(), 30.0));
    ui.painter().rect_filled(toolbar, 0, Color32::from_gray(38));
    for y in [toolbar.top() + 0.5, toolbar.bottom() - 0.5] {
        ui.painter().hline(
            toolbar.x_range(),
            y,
            Stroke::new(1.0, theme::BORDER_HAIRLINE),
        );
    }
    let tools = [
        (
            Crop,
            tr("Crop Overlay (R)"),
            *active_tool == ActiveCanvasTool::Crop,
        ),
        (
            Heal,
            tr("Spot Heal / Clone (Q)"),
            matches!(active_tool, ActiveCanvasTool::SpotHeal { .. }),
        ),
        (
            Eye,
            tr("Red-Eye Removal"),
            matches!(active_tool, ActiveCanvasTool::RedEye { .. }),
        ),
        (
            Linear,
            tr("Linear Gradient Mask"),
            matches!(active_tool, ActiveCanvasTool::MaskLinear(_)),
        ),
        (
            Radial,
            tr("Radial Gradient Mask"),
            matches!(active_tool, ActiveCanvasTool::MaskRadial(_)),
        ),
        (
            Brush,
            tr("Mask Brush (K)"),
            matches!(active_tool, ActiveCanvasTool::MaskBrush { .. }),
        ),
    ];
    let cell = toolbar.width() / tools.len() as f32;
    for (index, (icon, tip, active)) in tools.into_iter().enumerate() {
        let left = toolbar.left() + index as f32 * cell;
        let rect = toolbar.with_min_x(left).with_max_x(left + cell);
        let full = !active
            && matches!(icon, Linear | Radial | Brush)
            && recipe.masks.len() >= MAX_LOCAL_MASKS;
        let tip = if full {
            tr("Mask limit reached. Edit or remove an existing mask.")
        } else {
            tip
        };
        if !icon_button(ui, rect, id.with(index), icon, active, tip).clicked() {
            continue;
        }
        if active {
            *active_tool = ActiveCanvasTool::PanZoom;
            continue;
        }
        match icon {
            Crop => {
                state.active_tab = DevelopTab::Edit;
                *active_tool = ActiveCanvasTool::Crop;
                if state.solo_mode {
                    state.active_solo_section = "TRANSFORM";
                }
            }
            Heal => {
                state.active_tab = DevelopTab::Heal;
                *active_tool = ActiveCanvasTool::SpotHeal {
                    is_heal: state.spot_is_heal,
                    radius: state.spot_radius,
                    feather: state.spot_feather,
                };
            }
            Eye => {
                state.active_tab = DevelopTab::Heal;
                *active_tool = ActiveCanvasTool::RedEye {
                    radius: state.red_eye_radius,
                };
            }
            Linear | Radial | Brush => {
                state.active_tab = DevelopTab::Masks;
                let kind = match icon {
                    Linear => NewMask::Linear,
                    Radial => NewMask::Radial,
                    _ => NewMask::Brush,
                };
                create_mask(kind, state, recipe, overlays, active_tool, out);
            }
            Dropper | Profiles => unreachable!("Basic panel icons"),
        }
    }

    let (id, row) = ui.allocate_space(Vec2::new(ui.available_width(), 22.0));
    ui.painter().rect_filled(row, 0, theme::BG_SECTION_HEADER);
    let split = row.right() - 40.0;
    let mut tabs = ui.new_child(egui::UiBuilder::new().max_rect(row.with_max_x(split)));
    render_subtab_bar(&mut tabs, state, recipe.masks.len(), recipe.spots.len());
    ui.painter().vline(
        split,
        row.shrink(4.0).y_range(),
        Stroke::new(1.0, theme::BORDER_SUBTLE),
    );
    if quiet_button(
        ui,
        row.with_min_x(split),
        id.with("hdr"),
        "HDR",
        recipe.hdr_edit,
    )
    .on_hover_text(tr("Enable HDR editing headroom (+4 EV)"))
    .clicked()
    {
        recipe.hdr_edit = !recipe.hdr_edit;
        if !recipe.hdr_edit {
            overlays.show_hdr_visualization = false;
            out.overlays_changed = true;
        }
        out.changed = true;
        out.committed = true;
    }
    if recipe.hdr_edit {
        let (id, row) = ui.allocate_space(Vec2::new(ui.available_width(), 22.0));
        if quiet_button(
            ui,
            row.with_max_x(row.left() + 58.),
            id.with("viz"),
            tr("HDR Viz"),
            overlays.show_hdr_visualization,
        )
        .on_hover_text(tr(
            "Color-code HDR headroom stops (+1 Cyan, +2 Green, +3 Yellow, +4 Red)",
        ))
        .clicked()
        {
            overlays.show_hdr_visualization = !overlays.show_hdr_visualization;
            out.overlays_changed = true;
        }
        if quiet_button(
            ui,
            row.with_min_x(row.left() + 58.)
                .with_max_x(row.left() + 118.),
            id.with("xdr"),
            tr("XDR Win"),
            state.edr_window_open,
        )
        .on_hover_text(tr_format!(
            "Toggle native 10-bit/16-bit float EDR/HDR window ({0})",
            state.edr_info_label
        ))
        .clicked()
        {
            out.toggle_edr_window = true;
        }
        ui.painter()
            .with_clip_rect(row.with_min_x(row.left() + 120.))
            .text(
                row.right_center() - Vec2::new(6., 0.),
                egui::Align2::RIGHT_CENTER,
                &state.edr_info_label,
                egui::FontId::monospace(9.5),
                if state.edr_supported {
                    theme::TEXT_PRIMARY
                } else {
                    theme::TEXT_MUTED
                },
            );
    }
}

fn quiet_button(
    ui: &mut Ui,
    rect: Rect,
    id: egui::Id,
    label: &str,
    active: bool,
) -> egui::Response {
    let resp = ui
        .interact(rect, id, Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    let color = if active {
        Color32::WHITE
    } else if resp.hovered() || resp.has_focus() {
        theme::TEXT_PRIMARY
    } else {
        theme::TEXT_MUTED
    };
    let elided = widgets::paint_label(
        ui.painter(),
        rect.shrink(1.),
        egui::Align2::CENTER_CENTER,
        label,
        10.5,
        color,
    );
    let resp = if elided {
        resp.on_hover_text(label)
    } else {
        resp
    };
    if active || resp.has_focus() {
        ui.painter().hline(
            rect.shrink(5.0).x_range(),
            rect.bottom() - 1.5,
            Stroke::new(1.0, color),
        );
    }
    resp
}

fn render_photo_status(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    sidecar: &mut SidecarDocument,
    out: &mut DevelopPanelOutput,
) {
    let (id, row) = ui.allocate_space(Vec2::new(ui.available_width(), 20.0));
    let copy = sidecar
        .virtual_copies
        .iter()
        .find(|v| sidecar.active_copy_id.as_ref() == Some(&v.id));
    let name = copy.map_or(tr("Original Photo"), |v| v.name.as_str());
    let icon = Rect::from_center_size(row.left_center() + Vec2::new(10.0, 0.0), Vec2::splat(9.0));
    let painter = ui.painter();
    painter.rect_stroke(
        icon,
        1,
        Stroke::new(1.0, theme::TEXT_MUTED),
        StrokeKind::Inside,
    );
    if copy.is_some() {
        painter.rect_filled(icon.shrink(2.0), 0, theme::TEXT_PRIMARY);
    }
    let status = row.with_max_x(row.right() - 154.0);
    painter.with_clip_rect(status).text(
        status.left_center() + Vec2::new(20.0, 0.0),
        egui::Align2::LEFT_CENTER,
        name,
        egui::FontId::proportional(10.5),
        theme::TEXT_MUTED,
    );
    if ui
        .interact(status, id.with("copy"), Sense::click())
        .on_hover_text(tr_format!("{0}\nView virtual copies and snapshots", name))
        .clicked()
    {
        state.active_tab = DevelopTab::History;
    }

    let area = |start, end| {
        row.with_min_x(row.right() - start)
            .with_max_x(row.right() - end)
    };
    if quiet_button(
        ui,
        area(154.0, 122.0),
        id.with("reference"),
        tr("Ref"),
        state.reference_view_active,
    )
    .on_hover_text(tr("Reference View (Shift+R)"))
    .clicked()
    {
        out.toggle_reference_view = true;
    }
    let curation = quiet_button(
        ui,
        area(122.0, 65.0),
        id.with("curation"),
        tr("Curation"),
        false,
    );
    let metadata = quiet_button(
        ui,
        area(65.0, 0.0),
        id.with("metadata"),
        tr("Metadata"),
        false,
    )
    .on_hover_text(tr_format!(
        "Title, caption and {0} keywords",
        sidecar.curation.keywords.len()
    ));
    let popup = |response: &egui::Response| {
        egui::Popup::from_toggle_button_response(response)
            .width(row.width().max(312.0))
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
    };
    popup(&curation).show(|ui| {
        out.curation_changed |= widgets::curation_bar(ui, &mut sidecar.curation);
    });
    popup(&metadata).show(|ui| {
        ui.spacing_mut().item_spacing.y = 4.0;
        egui::ScrollArea::vertical()
            .max_height(280.0)
            .show(ui, |ui| {
                render_keywords_metadata_editor(ui, state, sidecar, out);
            });
    });
}

const FOOTER_HEIGHT: f32 = 34.0;
fn render_develop_footer(
    ui: &mut Ui,
    recipe: &EditRecipe,
    has_clipboard: bool,
    out: &mut DevelopPanelOutput,
) {
    let row = egui::Frame::new()
        .fill(theme::BG_SECTION_HEADER)
        .inner_margin(egui::Margin::symmetric(6, 5))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let gap = 5.0;
                ui.spacing_mut().item_spacing.x = gap;
                ui.spacing_mut().button_padding.y = 2.0;
                let width = (ui.available_width() - gap * 2.0) / 3.0;
                let mut button = |label: &str, enabled: bool, tip: &str| {
                    ui.add_enabled(
                        enabled,
                        egui::Button::new(egui::RichText::new(label).size(11.0))
                            .min_size(Vec2::new(width, FOOTER_HEIGHT - 10.0))
                            .fill(theme::BG_CONTROL)
                            .corner_radius(CornerRadius::same(2))
                            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
                    )
                    .on_hover_text(tip)
                    .clicked()
                };
                out.paste_settings |= button(
                    tr("Paste"),
                    has_clipboard,
                    tr("Paste Settings (Ctrl+Shift+V)"),
                );
                out.open_sync_folder_dialog |= button(
                    tr("Sync..."),
                    true,
                    tr("Sync Selective Settings (Ctrl+Shift+S)"),
                );
                out.reset_all_requested |= button(
                    tr("Reset"),
                    !recipe.is_neutral(),
                    tr("Reset All Develop Settings (Ctrl+Shift+R)"),
                );
            });
        })
        .response
        .rect;
    ui.painter().hline(
        row.x_range(),
        row.top() + 0.5,
        Stroke::new(1.0, theme::BORDER_HAIRLINE),
    );
}

fn render_exif_card(ui: &mut Ui, meta: &PhotoMetadata) {
    let (row, response) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), 18.0), Sense::hover());
    ui.painter().rect_filled(row, 0, theme::BG_PANEL);
    let values = [
        meta.iso.map(|v| format!("ISO {v}")),
        meta.focal_length_mm.map(|v| format!("{v:.0} mm")),
        meta.aperture.map(|v| format!("f / {v:.1}")),
        meta.shutter_speed.as_deref().map(|s| {
            let time = s
                .trim()
                .trim_end_matches("sec")
                .trim_end_matches('s')
                .trim();
            tr_format!("{0} sec", time)
        }),
    ];
    let cell_w = row.width() / 4.0;
    for (index, value) in values.iter().enumerate() {
        let center = row.left_center() + Vec2::new((index as f32 + 0.5) * cell_w, 0.0);
        ui.painter()
            .with_clip_rect(Rect::from_center_size(
                center,
                Vec2::new(cell_w, row.height()),
            ))
            .text(
                center,
                egui::Align2::CENTER_CENTER,
                value.as_deref().unwrap_or("--"),
                egui::FontId::proportional(10.5),
                Color32::from_gray(158),
            );
    }
    response.on_hover_text(
        tr_format!(
            "{0}\n{1} x {2} | {3}-bit | {4}\n{5} {6}\n{7}",
            meta.display_name,
            meta.width,
            meta.height,
            meta.bit_depth,
            meta.cfa_label,
            meta.make,
            meta.model,
            meta.lens.as_deref().unwrap_or("")
        )
        .trim(),
    );
}

fn render_keywords_metadata_editor(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    sidecar: &mut SidecarDocument,
    out: &mut DevelopPanelOutput,
) {
    ui.label(
        egui::RichText::new(tr_format!(
            "Keywords & Metadata ({0})",
            sidecar.curation.keywords.len()
        ))
        .size(11.0)
        .strong(),
    );
    // Title
    ui.label(
        egui::RichText::new(tr("Title"))
            .size(10.0)
            .color(theme::TEXT_MUTED),
    );
    let mut title_buf = sidecar.curation.title.clone().unwrap_or_default();
    let title_resp = ui.add(
        egui::TextEdit::singleline(&mut title_buf)
            .hint_text(tr("Photo title..."))
            .desired_width(ui.available_width()),
    );
    if title_resp.changed() {
        sidecar.curation.title = if title_buf.is_empty() {
            None
        } else {
            Some(title_buf)
        };
        out.curation_changed = true;
    } else if title_resp.lost_focus()
        && sidecar
            .curation
            .title
            .as_deref()
            .is_some_and(|s| s.trim().is_empty())
    {
        sidecar.curation.title = None;
        out.curation_changed = true;
    }

    ui.add_space(4.0);
    // Caption
    ui.label(
        egui::RichText::new(tr("Caption"))
            .size(10.0)
            .color(theme::TEXT_MUTED),
    );
    let mut caption_buf = sidecar.curation.caption.clone().unwrap_or_default();
    let caption_resp = ui.add(
        egui::TextEdit::multiline(&mut caption_buf)
            .hint_text(tr("Caption or notes..."))
            .desired_rows(2)
            .desired_width(ui.available_width()),
    );
    if caption_resp.changed() {
        sidecar.curation.caption = if caption_buf.is_empty() {
            None
        } else {
            Some(caption_buf)
        };
        out.curation_changed = true;
    } else if caption_resp.lost_focus()
        && sidecar
            .curation
            .caption
            .as_deref()
            .is_some_and(|s| s.trim().is_empty())
    {
        sidecar.curation.caption = None;
        out.curation_changed = true;
    }

    ui.add_space(4.0);
    // Keywords pills
    ui.label(
        egui::RichText::new(tr("Keywords"))
            .size(10.0)
            .color(theme::TEXT_MUTED),
    );
    if !sidecar.curation.keywords.is_empty() {
        let mut remove_idx: Option<usize> = None;
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
            for (idx, kw) in sidecar.curation.keywords.iter().enumerate() {
                ui.push_id(("dev_kw_pill", idx), |ui| {
                    let pill = egui::Button::new(
                        egui::RichText::new(format!("{kw} x"))
                            .size(10.5)
                            .color(theme::TEXT_PRIMARY),
                    )
                    .small()
                    .fill(theme::BG_CONTROL)
                    .corner_radius(CornerRadius::same(10));
                    if ui
                        .add(pill)
                        .on_hover_text(tr_format!("Remove keyword \"{0}\"", kw))
                        .clicked()
                    {
                        remove_idx = Some(idx);
                    }
                });
            }
        });
        if let Some(idx) = remove_idx {
            sidecar.curation.keywords.remove(idx);
            out.curation_changed = true;
        }
        ui.add_space(2.0);
    }

    // Add keyword input + '+' button
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let input_w = (ui.available_width() - 28.0).max(80.0);
        let kw_resp = ui.add(
            egui::TextEdit::singleline(&mut state.new_keyword_input)
                .hint_text(tr("Add keyword..."))
                .desired_width(input_w),
        );
        let enter_pressed =
            kw_resp.lost_focus() && ui.ctx().input(|i| i.key_pressed(egui::Key::Enter));
        let can_add = !state.new_keyword_input.trim().is_empty();
        let add_clicked = ui
            .add_enabled(
                can_add,
                egui::Button::new(egui::RichText::new("+").strong().size(11.5))
                    .min_size(Vec2::new(24.0, 22.0)),
            )
            .on_hover_text(tr("Add keyword"))
            .clicked();

        if enter_pressed || add_clicked {
            if push_unique_keyword(&mut sidecar.curation.keywords, &state.new_keyword_input) {
                out.curation_changed = true;
            }
            state.new_keyword_input.clear();
            if enter_pressed {
                kw_resp.request_focus();
            }
        }
    });
}

fn push_unique_keyword(keywords: &mut Vec<String>, raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    if keywords.iter().any(|k| k.eq_ignore_ascii_case(trimmed)) {
        return false;
    }
    keywords.push(trimmed.to_owned());
    true
}

fn render_subtab_bar(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    mask_count: usize,
    spot_count: usize,
) {
    let (id, row) = ui.allocate_space(Vec2::new(ui.available_width(), 22.0));
    let tabs = [
        (DevelopTab::Edit, tr("Edit"), 0),
        (DevelopTab::Masks, tr("Masks"), mask_count),
        (DevelopTab::Heal, tr("Heal"), spot_count),
        (DevelopTab::Presets, tr("Presets"), 0),
        (DevelopTab::History, tr("History"), 0),
    ];
    let cell = row.width() / tabs.len() as f32;
    for (index, (tab, label, count)) in tabs.into_iter().enumerate() {
        let left = row.left() + cell * index as f32;
        let rect = row.with_min_x(left).with_max_x(left + cell);
        let counted = format!("{label} ({count})");
        let text = if count > 0 && cell >= 53.0 {
            &counted
        } else {
            label
        };
        let resp = quiet_button(ui, rect, id.with(index), text, state.active_tab == tab);
        if resp.clicked() {
            state.active_tab = tab;
        }
        if count > 0 {
            resp.on_hover_text(counted);
        }
    }
}

/// Updates Solo Mode section state when a Develop accordion header is toggled.
fn apply_solo_section_toggle(state: &mut DevelopPanelState, id: &'static str, opened: bool) {
    if opened {
        state.active_solo_section = id;
    } else if state.solo_mode && state.active_solo_section == id {
        state.active_solo_section = "";
    }
}

/// Toggles Solo Mode cleanly, preserving or restoring the active section.
fn toggle_solo_mode(state: &mut DevelopPanelState) {
    state.solo_mode = !state.solo_mode;
    if state.solo_mode && state.active_solo_section.is_empty() {
        state.active_solo_section = "BASIC";
    }
}

fn paint_section_header(ui: &Ui, rect: Rect, title: &str, size: f32, open: bool, color: Color32) {
    let painter = ui.painter();
    painter.rect(
        rect,
        0,
        theme::BG_SECTION_HEADER,
        Stroke::new(1.0, theme::BORDER_HAIRLINE),
        StrokeKind::Inside,
    );
    let arrow = rect.right_center() - Vec2::new(12.0, 0.0);
    widgets::paint_disclosure_triangle(painter, arrow, 7.0, open, color);
    painter.text(
        arrow - Vec2::new(10.0, 0.0),
        egui::Align2::RIGHT_CENTER,
        title,
        egui::FontId::proportional(size),
        color,
    );
}

fn develop_accordion(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    id: &'static str,
    title: &str,
    default_open: bool,
    body: impl FnOnce(&mut Ui, &mut DevelopPanelState),
) {
    studio_section(ui, state, id, title, default_open, None, body);
}

// A lit switch resets only its own adjustment group. An unlit switch opens the controls.
fn studio_section(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    id: &'static str,
    title: &str,
    default_open: bool,
    modified: Option<bool>,
    body: impl FnOnce(&mut Ui, &mut DevelopPanelState),
) -> bool {
    let collapsing_id = ui.make_persistent_id(("rawr_develop_accordion", id));
    let mut cs = egui::collapsing_header::CollapsingState::load_with_default_open(
        ui.ctx(),
        collapsing_id,
        default_open,
    );
    if state.solo_mode {
        cs.set_open(state.active_solo_section == id);
    }
    let is_open = cs.is_open();
    let (_, rect) = ui.allocate_space(Vec2::new(ui.available_width(), 24.0));
    let color = if is_open {
        theme::TEXT_PRIMARY
    } else {
        theme::TEXT_MUTED
    };
    paint_section_header(ui, rect, title, 11.5, is_open, color);
    let mut toggle_rect = rect;
    let mut reset = false;
    let mut expand = false;
    if let Some(edited) = modified {
        toggle_rect.min.x += 32.0;
        let switch = rect.with_max_x(toggle_rect.left());
        let resp = ui
            .interact(switch, collapsing_id.with("power"), Sense::click())
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .on_hover_text(if edited {
                tr_format!("Reset {0}", title)
            } else {
                tr_format!("Open {0}", title)
            });
        let track = Rect::from_center_size(switch.center(), Vec2::new(16., 9.));
        ui.painter().rect(
            track,
            5,
            theme::BG_DEEP,
            Stroke::new(
                1.,
                if resp.hovered() {
                    theme::TEXT_MUTED
                } else {
                    theme::BORDER_SUBTLE
                },
            ),
            StrokeKind::Inside,
        );
        let t = ui.ctx().animate_bool(resp.id, edited);
        ui.painter().circle_filled(
            track.center() + Vec2::new(7.0 * t - 3.5, 0.),
            2.7,
            if edited {
                Color32::from_gray(220)
            } else {
                Color32::from_gray(80)
            },
        );
        reset = resp.clicked() && edited;
        expand = resp.clicked() && !edited;
    } else if id == "BASIC" {
        toggle_rect.min.x += 65.0;
        if quiet_button(
            ui,
            rect.with_max_x(toggle_rect.left()),
            collapsing_id.with("solo"),
            tr("Solo Mode"),
            state.solo_mode,
        )
        .on_hover_text(tr("Expand one panel at a time"))
        .clicked()
        {
            toggle_solo_mode(state);
        }
    }
    let toggle = ui
        .interact(toggle_rect, collapsing_id.with("header"), Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    if toggle.clicked() || expand {
        let open = expand || !is_open;
        cs.set_open(open);
        apply_solo_section_toggle(state, id, open);
        ui.ctx().request_repaint();
    }
    cs.show_body_unindented(ui, |ui| {
        egui::Frame::new()
            .inner_margin(egui::Margin::symmetric(6, 4))
            .show(ui, |ui| {
                if id != "BASIC" {
                    ui.spacing_mut().item_spacing.y = 4.0;
                }
                body(ui, state);
            });
    });
    reset
}

fn subsection_label(ui: &mut Ui, label: &str) {
    subsection_divider(ui, label, false);
}

fn subsection_divider(ui: &mut Ui, label: &str, auto: bool) -> bool {
    let (id, rect) = ui.allocate_space(Vec2::new(ui.available_width(), 20.0));
    let bounds = ui.painter().text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        label,
        egui::FontId::proportional(10.5),
        theme::TEXT_MUTED,
    );
    let stroke = Stroke::new(1.0, theme::BORDER_HAIRLINE);
    let end = rect.right() - if auto { 42.0 } else { 0.0 };
    ui.painter()
        .hline(rect.left()..=bounds.left() - 8.0, rect.center().y, stroke);
    ui.painter()
        .hline(bounds.right() + 8.0..=end, rect.center().y, stroke);
    auto && quiet_button(ui, rect.with_min_x(end), id.with("auto"), tr("Auto"), false)
        .on_hover_text(tr("Auto Tone (Shift+U)"))
        .clicked()
}

#[allow(clippy::too_many_arguments)]
fn render_edit_tab(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    sidecar: &SidecarDocument,
    metadata: Option<&PhotoMetadata>,
    active_tool: &mut ActiveCanvasTool,
    has_lut: bool,
    has_dcp: bool,
    lens_db: &LensDatabase,
    optics_info: &OpticsMatchInfo,
    out: &mut DevelopPanelOutput,
) {
    // Inline Crop & Straighten bar whenever Crop tool is active
    if *active_tool == ActiveCanvasTool::Crop {
        let img_aspect = metadata
            .filter(|m| m.width > 0 && m.height > 0)
            .map(|m| m.width as f32 / m.height as f32)
            .unwrap_or(1.5);
        egui::Frame::new()
            .fill(theme::ACCENT_INDIGO.gamma_multiply(0.14))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(egui::Margin::symmetric(8, 6))
            .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO.gamma_multiply(0.65)))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(tr("CROP ACTIVE"))
                            .size(10.0)
                            .strong()
                            .color(Color32::WHITE),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    egui::RichText::new(tr("Done Crop"))
                                        .size(10.5)
                                        .color(Color32::WHITE),
                                )
                                .small()
                                .fill(theme::ACCENT_INDIGO),
                            )
                            .clicked()
                        {
                            *active_tool = ActiveCanvasTool::PanZoom;
                        }
                    });
                });
                ui.add_space(3.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    for (label, target_ratio) in [
                        (tr("Full"), None),
                        ("3:2", Some(3.0 / 2.0)),
                        ("16:9", Some(16.0 / 9.0)),
                        ("4:5", Some(4.0 / 5.0)),
                        ("1:1", Some(1.0)),
                    ] {
                        if ui.add(egui::Button::new(label).small()).clicked() {
                            recipe.geometry.crop_rect = match target_ratio {
                                None => [0.0, 0.0, 1.0, 1.0],
                                Some(ratio) => centered_crop_rect(img_aspect, ratio),
                            };
                            out.changed = true;
                            out.committed = true;
                        }
                    }
                });
                let r = widgets::darkroom_slider(
                    ui,
                    tr("Straighten"),
                    &mut recipe.geometry.straighten_deg,
                    -45.0..=45.0,
                    0.0,
                    1,
                    " deg",
                    TrackStyle::Neutral,
                );
                out.apply_slider(r);
            });
        ui.add_space(3.0);
    }

    // 1. Basic
    develop_accordion(ui, state, "BASIC", tr("Basic"), true, |ui, _state| {
        ui.spacing_mut().button_padding = Vec2::new(4.0, 2.0);
        ui.spacing_mut().item_spacing.x = 6.0;
        ui.spacing_mut().interact_size.y = 18.0;
        let (id, row) = ui.allocate_space(Vec2::new(ui.available_width(), 20.0));
        let caption = row.with_max_x(row.left() + 68.);
        let treatment = tr("Treatment:");
        if widgets::paint_label(
            ui.painter(),
            caption,
            egui::Align2::RIGHT_CENTER,
            treatment,
            11.,
            theme::TEXT_MUTED,
        ) {
            ui.interact(caption, id.with("caption"), Sense::hover())
                .on_hover_text(treatment);
        }
        let color_width = ((row.width() - 82.) / 3.).max(32.);
        for (bw, text, x, width) in [
            (false, tr("Color"), 74., color_width),
            (
                true,
                tr("Black & White"),
                82. + color_width,
                row.width() - 82. - color_width,
            ),
        ] {
            let rect = row
                .with_min_x(row.left() + x)
                .with_max_x(row.left() + x + width);
            let resp = ui
                .interact(rect, id.with(bw), Sense::click())
                .on_hover_cursor(egui::CursorIcon::PointingHand)
                .on_hover_text(tr("Toggle Black & White (V)"));
            let active = recipe.bw.enabled == bw;
            let col = if active {
                Color32::WHITE
            } else if resp.hovered() || resp.has_focus() {
                theme::TEXT_PRIMARY
            } else {
                Color32::from_gray(142)
            };
            let elided = widgets::paint_label(
                ui.painter(),
                rect,
                egui::Align2::CENTER_CENTER,
                text,
                11.,
                col,
            );
            let resp = if elided {
                resp.on_hover_text(text)
            } else {
                resp
            };
            if resp.clicked() && !active {
                recipe.bw.enabled = bw;
                out.changed = true;
                out.committed = true;
            }
        }
        ui.painter().vline(
            row.left() + 78. + color_width,
            row.shrink(5.).y_range(),
            Stroke::new(1., theme::TEXT_MUTED),
        );

        let drawer_id = ui.make_persistent_id("rawr_profile_drawer");
        let mut show_profiles = ui.data(|data| data.get_temp(drawer_id).unwrap_or(false));
        ui.horizontal(|ui| {
            let (id, label) = ui.allocate_space(Vec2::new(68., 22.));
            let caption = tr("Profile:");
            if widgets::paint_label(
                ui.painter(),
                label,
                egui::Align2::RIGHT_CENTER,
                caption,
                11.,
                theme::TEXT_MUTED,
            ) {
                ui.interact(label, id, Sense::hover())
                    .on_hover_text(caption);
            }
            let combo_w = (ui.available_width() - 28.0).max(80.0);
            let combo = egui::ComboBox::from_id_salt("rawr_camera_profile_combo")
                .width(combo_w)
                .wrap_mode(egui::TextWrapMode::Truncate)
                .selected_text(egui::RichText::new(tr(recipe.camera_profile.label())).size(11.0))
                .show_ui(ui, |ui| {
                    for profile in CameraProfileId::ALL {
                        if ui
                            .selectable_value(
                                &mut recipe.camera_profile,
                                profile,
                                tr(profile.label()),
                            )
                            .changed()
                        {
                            out.changed = true;
                            out.committed = true;
                        }
                    }
                });
            if has_dcp {
                combo.response.on_hover_text(tr(
                    "Custom .dcp profile is active and overrides built-in camera looks",
                ));
            }
            let (id, icon) = ui.allocate_space(Vec2::splat(22.0));
            if icon_button(
                ui,
                icon,
                id,
                InspectorIcon::Profiles,
                show_profiles,
                tr("Profile options, tone mapper, 3D LUT and DCP"),
            )
            .clicked()
            {
                show_profiles = !show_profiles;
                ui.data_mut(|data| data.insert_temp(drawer_id, show_profiles));
            }
        });
        if show_profiles {
            ui.scope(|ui| {
                ui.spacing_mut().item_spacing.y = 4.0;
                if has_dcp {
                    ui.label(
                        egui::RichText::new(tr("Custom .dcp overrides built-in camera looks"))
                            .size(9.5)
                            .italics()
                            .color(theme::TEXT_MUTED),
                    );
                }
                ui.add_space(3.0);
                ui.horizontal_wrapped(|ui| {
                    for mapper in ToneMapper::ALL {
                        let selected = recipe.tone_mapper == mapper;
                        if ui.selectable_label(selected, tr(mapper.label())).clicked() && !selected
                        {
                            recipe.tone_mapper = mapper;
                            out.changed = true;
                            out.committed = true;
                        }
                    }
                });

                ui.add_space(4.0);
                // 3D LUT (.cube)
                let lut_loaded = has_lut || recipe.lut_path.is_some();
                let lut_name = recipe
                    .lut_path
                    .as_deref()
                    .and_then(|p| Path::new(p).file_name().and_then(|s| s.to_str()))
                    .unwrap_or(if has_lut {
                        tr("Loaded .cube")
                    } else {
                        tr("None")
                    });
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(tr("3D LUT:"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add_sized(
                        [ui.available_width() - 128., 18.],
                        egui::Label::new(egui::RichText::new(lut_name).size(11.).color(
                            if lut_loaded {
                                theme::TEXT_PRIMARY
                            } else {
                                theme::TEXT_MUTED
                            },
                        ))
                        .truncate(),
                    )
                    .on_hover_text(lut_name);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add_enabled(lut_loaded, egui::Button::new(tr("Clear")).small())
                            .clicked()
                        {
                            out.clear_lut_requested = true;
                        }
                        if ui
                            .add(egui::Button::new(tr("Load .cube")).small())
                            .clicked()
                        {
                            out.load_lut_requested = true;
                        }
                    });
                });
                if lut_loaded {
                    let r = widgets::darkroom_slider(
                        ui,
                        tr("LUT Strength"),
                        &mut recipe.lut_strength,
                        0.0..=100.0,
                        100.0,
                        0,
                        "%",
                        TrackStyle::Neutral,
                    );
                    out.apply_slider(r);
                }

                // Camera Profile (.dcp)
                let dcp_loaded = has_dcp || recipe.dcp_path.is_some();
                let dcp_name = recipe
                    .dcp_path
                    .as_deref()
                    .and_then(|p| Path::new(p).file_name().and_then(|s| s.to_str()))
                    .unwrap_or(if has_dcp {
                        tr("Loaded .dcp")
                    } else {
                        tr("Camera Std")
                    });
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(tr("DCP:"))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add_sized(
                        [ui.available_width() - 128., 18.],
                        egui::Label::new(egui::RichText::new(dcp_name).size(11.).color(
                            if dcp_loaded {
                                theme::TEXT_PRIMARY
                            } else {
                                theme::TEXT_MUTED
                            },
                        ))
                        .truncate(),
                    )
                    .on_hover_text(dcp_name);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add_enabled(dcp_loaded, egui::Button::new(tr("Clear")).small())
                            .clicked()
                        {
                            out.clear_dcp_requested = true;
                        }
                        if ui.add(egui::Button::new(tr("Load .dcp")).small()).clicked() {
                            out.load_dcp_requested = true;
                        }
                    });
                });
            });
        }

        ui.horizontal(|ui| {
            let active = *active_tool == ActiveCanvasTool::WbEyedropper;
            let (id, icon) = ui.allocate_space(Vec2::splat(22.0));
            if icon_button(
                ui,
                icon,
                id,
                InspectorIcon::Dropper,
                active,
                tr("White Balance Eyedropper (W) - click a neutral gray area on the photo"),
            )
            .clicked()
            {
                *active_tool = if active {
                    ActiveCanvasTool::PanZoom
                } else {
                    ActiveCanvasTool::WbEyedropper
                };
            }
            let (id, label) = ui.allocate_space(Vec2::new(40., 22.));
            let caption = tr("WB:");
            if widgets::paint_label(
                ui.painter(),
                label,
                egui::Align2::RIGHT_CENTER,
                caption,
                11.,
                theme::TEXT_MUTED,
            ) {
                ui.interact(label, id, Sense::hover())
                    .on_hover_text(caption);
            }
            // The recipe stores relative shifts from the decoded white balance, not Kelvin.
            let presets = [
                ("As Shot", 0.0, 0.0),
                ("Daylight", 5.0, 0.0),
                ("Cloudy", 12.0, 2.0),
                ("Shade", 20.0, 4.0),
                ("Tungsten", -30.0, 0.0),
                ("Fluorescent", -15.0, 15.0),
            ];
            let selected = presets
                .iter()
                .find(|&&(_, temp, tint)| (recipe.temperature, recipe.tint) == (temp, tint))
                .map_or("Custom", |&(name, _, _)| name);
            // Let the user return to a manual balance after auditioning presets.
            let custom_id = ui.make_persistent_id((
                "rawr_custom_wb",
                metadata.map(|m| (&m.path, &m.display_name)),
                &sidecar.active_copy_id,
            ));
            let custom = ui.data(|data| data.get_temp::<(f32, f32)>(custom_id));
            egui::ComboBox::from_id_salt("rawr_wb_preset")
                .wrap_mode(egui::TextWrapMode::Truncate)
                .width(ui.available_width() - 28.0)
                .selected_text(egui::RichText::new(tr(selected)).size(11.0))
                .show_ui(ui, |ui| {
                    if ui
                        .add_enabled(
                            custom.is_some() || selected == "Custom",
                            egui::Button::selectable(selected == "Custom", tr("Custom")),
                        )
                        .on_disabled_hover_text(tr("Adjust Temp or Tint to set a custom balance"))
                        .clicked()
                        && selected != "Custom"
                        && let Some((temp, tint)) = custom
                    {
                        recipe.temperature = temp;
                        recipe.tint = tint;
                        out.changed = true;
                        out.committed = true;
                    }
                    for (name, temp, tint) in presets {
                        if ui.selectable_label(name == selected, tr(name)).clicked()
                            && name != selected
                        {
                            if selected == "Custom" {
                                ui.data_mut(|data| {
                                    data.insert_temp(custom_id, (recipe.temperature, recipe.tint))
                                });
                            }
                            recipe.temperature = temp;
                            recipe.tint = tint;
                            out.changed = true;
                            out.committed = true;
                        }
                    }
                })
                .response
                .on_hover_text(tr(
                    "White balance shifts relative to As Shot. Adjust Temp or Tint for Custom.",
                ));
        });
        let r = widgets::darkroom_slider(
            ui,
            tr("Temp"),
            &mut recipe.temperature,
            -100.0..=100.0,
            0.0,
            0,
            "",
            TrackStyle::Gradient(
                Color32::from_rgb(56, 130, 224),
                Color32::from_rgb(235, 180, 62),
            ),
        );
        out.apply_slider(r);

        let r = widgets::darkroom_slider(
            ui,
            tr("Tint"),
            &mut recipe.tint,
            -100.0..=100.0,
            0.0,
            0,
            "",
            TrackStyle::Gradient(
                Color32::from_rgb(86, 162, 108),
                Color32::from_rgb(181, 100, 161),
            ),
        );
        out.apply_slider(r);

        out.auto_tone_requested |= subsection_divider(ui, tr("Tone"), true);
        let specs: [(&str, f32, f32, usize, &str); 6] = [
            (tr("Exposure"), -5.0, 5.0, 2, " EV"),
            (tr("Contrast"), -100.0, 100.0, 0, ""),
            (tr("Highlights"), -100.0, 100.0, 0, ""),
            (tr("Shadows"), -100.0, 100.0, 0, ""),
            (tr("Whites"), -100.0, 100.0, 0, ""),
            (tr("Blacks"), -100.0, 100.0, 0, ""),
        ];
        let fields: [&mut f32; 6] = [
            &mut recipe.exposure,
            &mut recipe.contrast,
            &mut recipe.highlights,
            &mut recipe.shadows,
            &mut recipe.whites,
            &mut recipe.blacks,
        ];
        for (i, ((label, lo, hi, dec, suf), field)) in specs.into_iter().zip(fields).enumerate() {
            if i == 2 {
                ui.add_space(6.0);
            }
            let r = widgets::darkroom_slider(
                ui,
                label,
                field,
                lo..=hi,
                0.0,
                dec,
                suf,
                TrackStyle::Neutral,
            );
            out.apply_slider(r);
        }

        subsection_label(ui, tr("Presence"));
        for (label, field, track) in [
            ("Texture", &mut recipe.texture, TrackStyle::Neutral),
            ("Clarity", &mut recipe.clarity, TrackStyle::Neutral),
            ("Dehaze", &mut recipe.dehaze, TrackStyle::Neutral),
            (
                "Vibrance",
                &mut recipe.vibrance,
                TrackStyle::Gradient(
                    Color32::from_rgb(90, 130, 143),
                    Color32::from_rgb(182, 146, 97),
                ),
            ),
            (
                "Saturation",
                &mut recipe.saturation,
                TrackStyle::Gradient(
                    Color32::from_rgb(106, 116, 135),
                    Color32::from_rgb(190, 107, 124),
                ),
            ),
        ] {
            if label == "Vibrance" {
                ui.add_space(6.0);
            }
            out.apply_slider(widgets::darkroom_slider(
                ui,
                tr(label),
                field,
                -100.0..=100.0,
                0.0,
                0,
                "",
                track,
            ));
        }
    });

    // 2. TONE CURVE (closed by default unless curve modified)
    let curve_modified = !recipe.tone_curve.is_identity();
    if studio_section(
        ui,
        state,
        "TONE_CURVE",
        tr("Tone Curve"),
        curve_modified,
        Some(recipe.tone_curve != Default::default()),
        |ui, state| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(tr("Parametric Zones"))
                        .size(10.0)
                        .strong()
                        .color(theme::TEXT_MUTED),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let tat_active =
                        *active_tool == ActiveCanvasTool::TargetedAdjustment(TatTarget::ToneCurve);
                    let tat_btn = egui::Button::new(
                        egui::RichText::new(tr("TAT")).size(10.0).strong().color(
                            if tat_active {
                                Color32::WHITE
                            } else {
                                theme::TEXT_PRIMARY
                            },
                        ),
                    )
                    .small()
                    .corner_radius(CornerRadius::same(4))
                    .fill(if tat_active {
                        theme::ACCENT_INDIGO
                    } else {
                        theme::BG_CONTROL
                    });
                    if ui
                        .add(tat_btn)
                        .on_hover_text(
                            tr("Targeted Adjustment Tool - drag up/down on the image to adjust that tonal zone"),
                        )
                        .clicked()
                    {
                        *active_tool = if tat_active {
                            ActiveCanvasTool::PanZoom
                        } else {
                            ActiveCanvasTool::TargetedAdjustment(TatTarget::ToneCurve)
                        };
                    }
                });
            });
            ui.add_space(2.0);

            // Parametric tonal zone sliders
            for (label, field) in [
                (
                    tr("Highlights"),
                    &mut recipe.tone_curve.parametric_highlights,
                ),
                (tr("Lights"), &mut recipe.tone_curve.parametric_lights),
                (tr("Darks"), &mut recipe.tone_curve.parametric_darks),
                (tr("Shadows"), &mut recipe.tone_curve.parametric_shadows),
            ] {
                let r = widgets::darkroom_slider(
                    ui,
                    label,
                    field,
                    -100.0..=100.0,
                    0.0,
                    0,
                    "",
                    TrackStyle::Neutral,
                );
                out.apply_slider(r);
            }

            ui.add_space(4.0);
            // Channel selector: Master / R / G / B
            let channels: [(usize, &str, Color32); 4] = [
                (0, tr("Master"), Color32::from_rgb(232, 232, 238)),
                (1, "R", Color32::from_rgb(244, 92, 92)),
                (2, "G", Color32::from_rgb(76, 214, 112)),
                (3, "B", Color32::from_rgb(92, 152, 250)),
            ];
            ui.horizontal(|ui| {
                for (idx, label, col) in channels {
                    let selected = state.curve_channel == idx;
                    let btn = egui::Button::new(
                        egui::RichText::new(label)
                            .size(11.0)
                            .strong()
                            .color(if selected { Color32::WHITE } else { col }),
                    )
                    .small()
                    .fill(if selected {
                        theme::ACCENT_INDIGO
                    } else {
                        theme::BG_SURFACE
                    });
                    if ui.add(btn).clicked() {
                        state.curve_channel = idx;
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let modified = !recipe.tone_curve.is_identity();
                    if ui
                        .add_enabled(modified, egui::Button::new(tr("Reset Curve")).small())
                        .clicked()
                    {
                        recipe.tone_curve = ToneCurveSettings::default();
                        out.changed = true;
                        out.committed = true;
                    }
                });
            });

            ui.add_space(4.0);
            let (pts, stroke_col) = match state.curve_channel {
                1 => (
                    &mut recipe.tone_curve.red_points,
                    Color32::from_rgb(244, 92, 92),
                ),
                2 => (
                    &mut recipe.tone_curve.green_points,
                    Color32::from_rgb(76, 214, 112),
                ),
                3 => (
                    &mut recipe.tone_curve.blue_points,
                    Color32::from_rgb(92, 152, 250),
                ),
                _ => (
                    &mut recipe.tone_curve.master_points,
                    Color32::from_rgb(232, 232, 240),
                ),
            };
            let r = widgets::tone_curve_editor(ui, pts, stroke_col);
            out.apply_slider(r);
        },
    ) {
        recipe.tone_curve = Default::default();
        out.changed = true;
        out.committed = true;
    }

    // 3. HSL / COLOR
    if studio_section(
        ui,
        state,
        "HSL",
        tr("HSL / Color"),
        false,
        Some(recipe.hsl != Default::default()),
        |ui, state| {
            let hsl_tat_target = |tab: usize| match tab {
                0 => TatTarget::HslHue,
                1 => TatTarget::HslSaturation,
                _ => TatTarget::HslLuminance,
            };
            ui.horizontal(|ui| {
                for (idx, label) in [(0usize, tr("Hue")), (1, tr("Sat")), (2, tr("Lum"))] {
                    if ui.selectable_label(state.hsl_tab == idx, label).clicked() {
                        state.hsl_tab = idx;
                        if matches!(
                            *active_tool,
                            ActiveCanvasTool::TargetedAdjustment(
                                TatTarget::HslHue
                                    | TatTarget::HslSaturation
                                    | TatTarget::HslLuminance
                            )
                        ) {
                            *active_tool =
                                ActiveCanvasTool::TargetedAdjustment(hsl_tat_target(idx));
                        }
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let target = hsl_tat_target(state.hsl_tab);
                    let tat_active = *active_tool == ActiveCanvasTool::TargetedAdjustment(target);
                    let tat_btn = egui::Button::new(
                        egui::RichText::new(tr("TAT"))
                            .size(10.0)
                            .strong()
                            .color(if tat_active {
                                Color32::WHITE
                            } else {
                                theme::TEXT_PRIMARY
                            }),
                    )
                    .small()
                    .corner_radius(CornerRadius::same(4))
                    .fill(if tat_active {
                        theme::ACCENT_INDIGO
                    } else {
                        theme::BG_CONTROL
                    });
                    if ui
                        .add(tat_btn)
                        .on_hover_text(tr_format!(
                            "Targeted Adjustment Tool ({0}) - drag up/down on colors in the photo",
                            tr(target.label())
                        ))
                        .clicked()
                    {
                        *active_tool = if tat_active {
                            ActiveCanvasTool::PanZoom
                        } else {
                            ActiveCanvasTool::TargetedAdjustment(target)
                        };
                    }
                });
            });
            ui.add_space(4.0);

            let arr: &mut [f32; 8] = match state.hsl_tab {
                0 => &mut recipe.hsl.hue,
                1 => &mut recipe.hsl.saturation,
                _ => &mut recipe.hsl.luminance,
            };
            for (i, val) in arr.iter_mut().enumerate() {
                let [r, g, b] = HslSettings::BAND_RGB[i];
                let res = color_swatch_slider(
                    ui,
                    HslSettings::BAND_NAMES[i],
                    Color32::from_rgb(r, g, b),
                    val,
                );
                out.apply_slider(res);
            }
        },
    ) {
        recipe.hsl = Default::default();
        out.changed = true;
        out.committed = true;
    }

    // 3b. POINT COLOR
    let point_color_open =
        !recipe.point_colors.is_empty() || *active_tool == ActiveCanvasTool::PointColorPicker;
    develop_accordion(
        ui,
        state,
        "POINT_COLOR",
        tr("Point Color"),
        point_color_open,
        |ui, state| {
            if recipe.point_colors.is_empty() {
                state.selected_point_color = None;
            } else if state
                .selected_point_color
                .is_none_or(|i| i >= recipe.point_colors.len())
            {
                state.selected_point_color = Some(0);
            }

            ui.horizontal(|ui| {
                let picking = *active_tool == ActiveCanvasTool::PointColorPicker;
                let pick_btn = egui::Button::new(
                    egui::RichText::new(tr("Pick Color"))
                        .size(10.5)
                        .strong()
                        .color(if picking {
                            Color32::WHITE
                        } else {
                            theme::TEXT_PRIMARY
                        }),
                )
                .small()
                .fill(if picking {
                    theme::ACCENT_INDIGO
                } else {
                    theme::BG_CONTROL
                });
                if ui
                    .add(pick_btn)
                    .on_hover_text(tr(
                        "Click an exact color on the photo to create a Point Color swatch",
                    ))
                    .clicked()
                {
                    *active_tool = if picking {
                        ActiveCanvasTool::PanZoom
                    } else {
                        ActiveCanvasTool::PointColorPicker
                    };
                }

                let can_add = recipe.point_colors.len() < 8;
                if ui
                    .add_enabled(can_add, egui::Button::new(tr("+ Swatch")).small())
                    .on_hover_text(tr("Add a new Point Color swatch (up to 8)"))
                    .clicked()
                {
                    let idx = recipe.point_colors.len();
                    recipe.point_colors.push(PointColorSwatch {
                        src_hue_deg: (idx as f32 * 45.0) % 360.0,
                        src_sat: 0.72,
                        src_luma: 0.50,
                        ..PointColorSwatch::default()
                    });
                    state.selected_point_color = Some(idx);
                    out.changed = true;
                    out.committed = true;
                }
            });

            if !recipe.point_colors.is_empty() {
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                    for (idx, sw) in recipe.point_colors.iter().enumerate() {
                        let is_sel = state.selected_point_color == Some(idx);
                        let col = point_swatch_color32(sw);
                        let (rect, resp) =
                            ui.allocate_exact_size(Vec2::splat(22.0), egui::Sense::click());
                        if ui.is_rect_visible(rect) {
                            let p = ui.painter();
                            let fill = if sw.enabled {
                                col
                            } else {
                                col.gamma_multiply(0.45)
                            };
                            p.circle_filled(rect.center(), 8.5, fill);
                            if is_sel {
                                p.circle_stroke(
                                    rect.center(),
                                    10.0,
                                    Stroke::new(2.0, Color32::WHITE),
                                );
                            } else {
                                p.circle_stroke(
                                    rect.center(),
                                    8.5,
                                    Stroke::new(1.0, theme::BORDER_HAIRLINE),
                                );
                            }
                        }
                        if resp
                            .on_hover_text(tr_format!(
                                "Swatch #{0} (H {1} deg | S {2}%)",
                                idx + 1,
                                format_args!("{:.0}", sw.src_hue_deg),
                                format_args!("{:.0}", sw.src_sat * 100.0)
                            ))
                            .clicked()
                        {
                            state.selected_point_color = Some(idx);
                        }
                    }
                });

                if let Some(sel) = state.selected_point_color
                    && sel < recipe.point_colors.len()
                {
                    ui.add_space(4.0);
                    let mut remove_selected = false;
                    ui.horizontal(|ui| {
                        if ui
                            .checkbox(&mut recipe.point_colors[sel].enabled, tr("Enable"))
                            .changed()
                        {
                            out.changed = true;
                            out.committed = true;
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add(egui::Button::new(tr("Remove")).small()).clicked() {
                                remove_selected = true;
                            }
                        });
                    });

                    if remove_selected {
                        recipe.point_colors.remove(sel);
                        state.selected_point_color = if recipe.point_colors.is_empty() {
                            None
                        } else {
                            Some(sel.min(recipe.point_colors.len() - 1))
                        };
                        out.changed = true;
                        out.committed = true;
                    } else {
                        let sw = &mut recipe.point_colors[sel];
                        for (label, field, lo, hi, def) in [
                            (tr("Hue Shift"), &mut sw.hue_shift, -100.0, 100.0, 0.0),
                            (tr("Sat Shift"), &mut sw.sat_shift, -100.0, 100.0, 0.0),
                            (tr("Luma Shift"), &mut sw.luma_shift, -100.0, 100.0, 0.0),
                            (tr("Range"), &mut sw.range, 0.0, 100.0, 50.0),
                        ] {
                            let r = widgets::darkroom_slider(
                                ui,
                                label,
                                field,
                                lo..=hi,
                                def,
                                0,
                                "",
                                TrackStyle::Neutral,
                            );
                            out.apply_slider(r);
                        }
                        if ui
                            .checkbox(&mut sw.visualize_range, tr("Visualize Range"))
                            .changed()
                        {
                            out.changed = true;
                            out.committed = true;
                        }
                    }
                }
            } else {
                ui.add_space(2.0);
                ui.label(
                    egui::RichText::new(tr("Pick a color from the photo or add a swatch to target fine hue/sat/luma shifts."))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
            }
        },
    );

    // 4. COLOR GRADING
    if studio_section(
        ui,
        state,
        "COLOR_GRADING",
        tr("Color Grading"),
        false,
        Some(recipe.color_grading != Default::default()),
        |ui, _state| {
            ui.columns(3, |cols| {
                let r0 = widgets::color_wheel_widget(
                    &mut cols[0],
                    tr("Shadows"),
                    &mut recipe.color_grading.shadows,
                );
                out.apply_slider(r0);

                let r1 = widgets::color_wheel_widget(
                    &mut cols[1],
                    tr("Midtones"),
                    &mut recipe.color_grading.midtones,
                );
                out.apply_slider(r1);

                let r2 = widgets::color_wheel_widget(
                    &mut cols[2],
                    tr("Highlights"),
                    &mut recipe.color_grading.highlights,
                );
                out.apply_slider(r2);
            });

            ui.add_space(4.0);
            let r = widgets::darkroom_slider(
                ui,
                tr("Blending"),
                &mut recipe.color_grading.blending,
                0.0..=100.0,
                50.0,
                0,
                "",
                TrackStyle::Neutral,
            );
            out.apply_slider(r);

            let r = widgets::darkroom_slider(
                ui,
                tr("Balance"),
                &mut recipe.color_grading.balance,
                -100.0..=100.0,
                0.0,
                0,
                "",
                TrackStyle::Neutral,
            );
            out.apply_slider(r);
        },
    ) {
        recipe.color_grading = Default::default();
        out.changed = true;
        out.committed = true;
    }

    // 5. B&W MIX (default open when B&W enabled)
    let bw_enabled = recipe.bw.enabled;
    develop_accordion(
        ui,
        state,
        "BW_MIX",
        tr("B&W Mix"),
        bw_enabled,
        |ui, _state| {
            if ui
                .checkbox(&mut recipe.bw.enabled, tr("Enable Black & White"))
                .changed()
            {
                out.changed = true;
                out.committed = true;
            }
            ui.add_space(2.0);
            ui.add_enabled_ui(recipe.bw.enabled, |ui| {
                for (i, val) in recipe.bw.mix.iter_mut().enumerate() {
                    let [r, g, b] = HslSettings::BAND_RGB[i];
                    let res = color_swatch_slider(
                        ui,
                        HslSettings::BAND_NAMES[i],
                        Color32::from_rgb(r, g, b),
                        val,
                    );
                    out.apply_slider(res);
                }
            });
        },
    );

    // 6. DETAIL
    if studio_section(
        ui,
        state,
        "DETAIL",
        tr("Detail"),
        false,
        Some(recipe.detail != Default::default()),
        |ui, state| {
            let specs: [(&str, f32, f32); 4] = [
                (tr("Sharpen Amount"), 0.0, 150.0),
                (tr("Sharpen Masking"), 0.0, 100.0),
                (tr("Luminance Denoise"), 0.0, 100.0),
                (tr("Chroma Denoise"), 0.0, 100.0),
            ];
            let fields: [&mut f32; 4] = [
                &mut recipe.detail.sharpen_amount,
                &mut recipe.detail.sharpen_masking,
                &mut recipe.detail.denoise_luma,
                &mut recipe.detail.denoise_chroma,
            ];
            for ((label, lo, hi), field) in specs.into_iter().zip(fields) {
                let r = widgets::darkroom_slider(
                    ui,
                    label,
                    field,
                    lo..=hi,
                    0.0,
                    0,
                    "",
                    TrackStyle::Neutral,
                );
                out.apply_slider(r);
            }

            ui.add_space(6.0);
            ui.separator();
            ui.add_space(4.0);
            state.ensure_model_status_cache();
            let selected_denoise = state.selected_denoise_model;
            let selected_spec = ModelManager::denoise_spec(selected_denoise);
            let resolved_denoise_spec = if ModelManager::onnx_feature_enabled() {
                state
                    .cached_resolved_denoise_id(selected_denoise, state.active_photo_is_bayer)
                    .and_then(ModelManager::denoise_spec)
            } else {
                None
            };
            let selected_is_missing =
                selected_spec.is_some() && !state.cached_is_denoise_installed(selected_denoise);
            let selected_needs_bayer = selected_spec
                .as_ref()
                .is_some_and(|s| s.requires_bayer && !state.active_photo_is_bayer);
            let active_dl = state.active_download;
            let this_denoise_dl = active_dl.filter(|dl| {
                selected_spec.is_some() && dl.denoise_model == Some(selected_denoise)
                    || (selected_denoise == DenoiseModelId::Auto
                        && dl.kind == AiModelKind::NeuralDenoise)
            });

            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(tr("AI / DEEP DENOISE"))
                        .size(10.0)
                        .strong()
                        .color(theme::TEXT_MUTED),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let (pill_text, pill_bg, pill_fg) = if selected_is_missing {
                        (
                            tr("Not Installed").to_owned(),
                            Color32::from_rgb(120, 68, 18),
                            Color32::from_rgb(253, 224, 71),
                        )
                    } else if selected_needs_bayer {
                        (
                            tr("Bayer RAW Only").to_owned(),
                            Color32::from_rgb(120, 68, 18),
                            Color32::from_rgb(253, 224, 71),
                        )
                    } else if let Some(spec) = &resolved_denoise_spec {
                        (
                            format!("{} (ONNX)", tr(spec.id.label())),
                            Color32::from_rgb(24, 96, 52),
                            Color32::from_rgb(134, 239, 172),
                        )
                    } else {
                        (
                            tr("Built-in NLM").to_owned(),
                            theme::BG_CONTROL,
                            theme::TEXT_MUTED,
                        )
                    };
                    draw_inline_pill(ui, &pill_text, pill_bg, pill_fg);
                });
            });

            // Denoise Model selector dropdown
            ui.add_space(2.0);
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(tr("Model"))
                        .size(11.0)
                        .color(theme::TEXT_MUTED),
                );
                let combo_w = (ui.available_width() - 4.0).max(160.0);
                let auto_resolved_id = state
                    .cached_resolved_denoise_id(DenoiseModelId::Auto, state.active_photo_is_bayer);
                let denoise_installed: Vec<(DenoiseModelId, bool)> = DenoiseModelId::ALL_OPTIONS
                    .iter()
                    .map(|&id| (id, state.cached_is_denoise_installed(id)))
                    .collect();
                egui::ComboBox::from_id_salt("rawr_denoise_model_selector")
                    .width(combo_w)
                    .selected_text(tr(state.selected_denoise_model.label()))
                    .show_ui(ui, |ui| {
                        for &(id, is_installed) in &denoise_installed {
                            let suffix = match id {
                                DenoiseModelId::Auto => {
                                    if let Some(resolved_id) = auto_resolved_id {
                                        format!("-> {}", tr(resolved_id.label()))
                                    } else {
                                        tr("-> Built-in NLM").to_owned()
                                    }
                                }
                                DenoiseModelId::BuiltinNlm => tr("Offline").to_owned(),
                                other => {
                                    let badge = tr(other.badge());
                                    if is_installed {
                                        tr_format!("{0} | Ready", badge)
                                    } else if let Some(spec) = ModelManager::denoise_spec(other) {
                                        format!("{} | ~{} MB", badge, spec.approx_size_mb)
                                    } else {
                                        badge.to_owned()
                                    }
                                }
                            };
                            let label = format!("{}   [{}]", tr(id.label()), suffix);
                            let resp = ui.selectable_value(
                                &mut state.selected_denoise_model,
                                id,
                                egui::RichText::new(label).size(11.0),
                            );
                            if let Some(spec) = ModelManager::denoise_spec(id) {
                                resp.on_hover_text(tr_format!(
                                    "{0}\nLicense: {1} | ~{2} MB",
                                    tr(&spec.description),
                                    spec.license,
                                    spec.approx_size_mb
                                ));
                            }
                        }
                    });
            });

            // Inline download progress or quick install/manage bar for the chosen denoise model
            if let Some(dl) = this_denoise_dl {
                let approx_mb = dl
                    .denoise_model
                    .and_then(ModelManager::denoise_spec)
                    .map(|s| s.approx_size_mb as f64)
                    .unwrap_or(21.0)
                    .max(1.0);
                let dl_mb = dl.bytes_downloaded as f64 / (1024.0 * 1024.0);
                let (frac, bar_text) = match dl.total_bytes.filter(|&t| t > 0) {
                    Some(total) => {
                        let total_mb = total as f64 / (1024.0 * 1024.0);
                        (
                            (dl.bytes_downloaded as f32 / total as f32).clamp(0.0, 1.0),
                            format!("{dl_mb:.1} / {total_mb:.1} MB"),
                        )
                    }
                    None => (
                        ((dl_mb / approx_mb) as f32).clamp(0.0, 0.99),
                        format!("{dl_mb:.1} MB"),
                    ),
                };
                ui.horizontal(|ui| {
                    ui.add(
                        egui::ProgressBar::new(frac)
                            .text(bar_text)
                            .desired_width((ui.available_width() - 62.0).max(80.0))
                            .desired_height(16.0),
                    );
                    if ui.add(egui::Button::new(tr("Cancel")).small()).clicked() {
                        out.cancel_ai_download = true;
                    }
                });
            } else if let Some(spec) = &selected_spec {
                let installed = state.cached_is_denoise_installed(spec.id);
                let can_edit = active_dl.is_none();
                ui.horizontal_wrapped(|ui| {
                    if installed {
                        let size_txt = state
                            .cached_denoise_size_bytes(spec.id)
                            .map(|b| format!("{:.1} MB", b as f64 / (1024.0 * 1024.0)))
                            .unwrap_or_else(|| format!("~{} MB", spec.approx_size_mb));
                        ui.label(
                            egui::RichText::new(format!("{} | {}", spec.license, size_txt))
                                .size(9.5)
                                .color(theme::TEXT_MUTED),
                        );
                        if ui
                            .add_enabled(
                                can_edit,
                                egui::Button::new(egui::RichText::new(tr("Replace...")).size(9.5))
                                    .small(),
                            )
                            .clicked()
                        {
                            out.import_denoise_model = Some(spec.id);
                            state.invalidate_model_status_cache();
                        }
                        if ui
                            .add_enabled(
                                can_edit,
                                egui::Button::new(egui::RichText::new(tr("Delete")).size(9.5))
                                    .small(),
                            )
                            .clicked()
                        {
                            out.delete_denoise_model = Some(spec.id);
                            state.invalidate_model_status_cache();
                        }
                    } else {
                        if ui
                            .add_enabled(
                                can_edit,
                                egui::Button::new(
                                    egui::RichText::new(tr_format!(
                                        "Download {0} (~{1} MB)",
                                        tr(spec.id.label()),
                                        spec.approx_size_mb
                                    ))
                                    .size(10.0)
                                    .color(Color32::WHITE),
                                )
                                .small()
                                .fill(theme::ACCENT_INDIGO),
                            )
                            .on_hover_text(tr(&spec.description))
                            .clicked()
                        {
                            out.download_denoise_model = Some(spec.id);
                        }
                        if ui
                            .add_enabled(
                                can_edit,
                                egui::Button::new(egui::RichText::new(tr("Import...")).size(10.0))
                                    .small(),
                            )
                            .on_hover_text(tr(
                                "Import an existing local .onnx file for this denoise model",
                            ))
                            .clicked()
                        {
                            out.import_denoise_model = Some(spec.id);
                            state.invalidate_model_status_cache();
                        }
                    }
                });
                if selected_needs_bayer {
                    ui.label(
                    egui::RichText::new(
                        tr("This photo is already demosaiced or X-Trans - pick Auto, TreeNet RAW Standard, or Okeinla Linear."),
                    )
                    .size(9.5)
                    .color(Color32::from_rgb(253, 224, 71)),
                );
                }
            } else if selected_denoise == DenoiseModelId::Auto && active_dl.is_none() {
                let recommended = if state.active_photo_is_bayer {
                    DenoiseModelId::RawNindBayer
                } else {
                    DenoiseModelId::RawForgeTreeNet
                };
                if !state.cached_is_denoise_installed(recommended)
                    && let Some(rec_spec) = ModelManager::denoise_spec(recommended)
                {
                    ui.horizontal(|ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    egui::RichText::new(tr_format!(
                                        "Recommended: Download {0} (~{1} MB) ->",
                                        tr(recommended.label()),
                                        rec_spec.approx_size_mb
                                    ))
                                    .size(10.0)
                                    .color(Color32::from_rgb(165, 180, 252)),
                                )
                                .frame(false),
                            )
                            .on_hover_text(tr(&rec_spec.description))
                            .clicked()
                        {
                            out.download_denoise_model = Some(recommended);
                        }
                    });
                }
            }

            let mut strength_pct = state.ai_denoise_strength * 100.0;
            let r = widgets::darkroom_slider(
                ui,
                tr("AI Denoise Strength"),
                &mut strength_pct,
                0.0..=100.0,
                55.0,
                0,
                "%",
                TrackStyle::Neutral,
            );
            if r.changed {
                state.ai_denoise_strength = (strength_pct * 0.01).clamp(0.0, 1.0);
            }
            ui.add_space(2.0);
            ui.horizontal_wrapped(|ui| {
            let busy = state.ai_busy_label.is_some();
            let can_run_denoise = !busy && !selected_is_missing && !selected_needs_bayer;
            let denoise_tooltip = if selected_is_missing {
                tr("Download or import the selected model first (or switch Model to Auto / Built-in NLM)").to_owned()
            } else if selected_needs_bayer {
                tr("Selected model requires an un-demosaiced Bayer RAW photo - switch to TreeNet RAW or Okeinla Linear").to_owned()
            } else if let Some(spec) = &resolved_denoise_spec {
                tr_format!("Runs ONNX {0} neural denoising on the active RAW image while preserving all edits", spec.name)
            } else {
                tr("Runs edge-preserving offline Built-in NLM denoising on the active RAW image while preserving all edits").to_owned()
            };
            if ui
                .add_enabled(
                    can_run_denoise,
                    egui::Button::new(
                        egui::RichText::new(tr("Run AI Denoise"))
                            .size(11.0)
                            .color(Color32::WHITE),
                    )
                    .fill(theme::ACCENT_INDIGO),
                )
                .on_hover_text(denoise_tooltip)
                .clicked()
            {
                out.run_ai_denoise = Some(state.ai_denoise_strength);
            }
            if ui
                .add_enabled(
                    !busy,
                    egui::Button::new(egui::RichText::new(tr("AI Super Resolution (2x)")).size(11.0)),
                )
                .on_hover_text(
                    tr("Upscale the active photo 2x using local AI Super Resolution (Real-ESRGAN ONNX / Lanczos3 fallback)"),
                )
                .clicked()
            {
                out.run_super_resolution = true;
            }
            if let Some(status) = &state.ai_busy_label {
                ui.spinner();
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(status)
                            .size(10.5)
                            .color(theme::TEXT_MUTED),
                    )
                    .truncate(),
                );
                if state.ai_can_cancel
                    && ui
                        .add(
                            egui::Button::new(
                                egui::RichText::new(tr("Cancel"))
                                    .size(10.5)
                                    .color(Color32::from_rgb(248, 113, 113)),
                            )
                            .fill(theme::BG_CONTROL),
                        )
                        .on_hover_text(tr("Cancel the in-progress AI Denoise job"))
                        .clicked()
                {
                    out.cancel_ai_job = true;
                }
            }
        });
            if sidecar.ai_enhance.denoise_cache_file.is_some() {
                ui.add_space(4.0);
                let mut enabled = sidecar.ai_enhance.denoise_enabled;
                let model_name = sidecar
                    .ai_enhance
                    .denoise_model
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(tr("Cached"));
                let cached_pct = (sidecar.ai_enhance.denoise_strength * 100.0)
                    .round()
                    .clamp(0.0, 100.0) as i32;
                let layer_label = tr_format!(
                    "AI Denoise Layer ({0} | {1}%)",
                    crate::i18n::engine_label(model_name),
                    cached_pct
                );
                let frame_stroke = if enabled {
                    Stroke::new(1.0, Color32::from_rgb(34, 132, 74))
                } else {
                    Stroke::new(1.0, theme::BORDER_HAIRLINE)
                };
                let label_color = if enabled {
                    theme::TEXT_PRIMARY
                } else {
                    theme::TEXT_MUTED
                };
                egui::Frame::new()
                .fill(theme::BG_SURFACE)
                .corner_radius(CornerRadius::same(5))
                .inner_margin(egui::Margin::symmetric(7, 5))
                .stroke(frame_stroke)
                .show(ui, |ui| {
                    if ui
                        .checkbox(
                            &mut enabled,
                            egui::RichText::new(layer_label)
                                .size(10.5)
                                .color(label_color),
                        )
                        .on_hover_text(tr("Toggle non-destructive cached AI Denoise layer on/off"))
                        .changed()
                    {
                        out.toggle_ai_denoise_layer = Some(enabled);
                    }
                    ui.add_space(3.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        if ui
                            .add(
                                egui::Button::new(
                                    egui::RichText::new(tr("Save .DNG..."))
                                        .size(10.0)
                                        .color(theme::TEXT_PRIMARY),
                                )
                                .small(),
                            )
                            .on_hover_text(
                                tr("Export this AI-enhanced linear RAW image as a standard 16-bit Linear DNG"),
                            )
                            .clicked()
                        {
                            out.save_enhanced_dng_requested = true;
                        }
                        if ui
                            .add(
                                egui::Button::new(
                                    egui::RichText::new(tr("Clear"))
                                        .size(10.0)
                                        .color(theme::TEXT_MUTED),
                                )
                                .small(),
                            )
                            .on_hover_text(
                                tr("Remove cached AI Denoise layer and revert to original RAW"),
                            )
                            .clicked()
                        {
                            out.clear_ai_denoise_layer = true;
                        }
                    });
                });
            }
            if sidecar.ai_enhance.super_res_cache_file.is_some() {
                ui.add_space(4.0);
                let mut enabled = sidecar.ai_enhance.super_res_enabled;
                let status_badge = if enabled {
                    tr("Super-Res 2x Active")
                } else {
                    tr("Super-Res 2x (Bypassed)")
                };
                let frame_stroke = if enabled {
                    Stroke::new(1.0, Color32::from_rgb(34, 132, 74))
                } else {
                    Stroke::new(1.0, theme::BORDER_HAIRLINE)
                };
                let label_color = if enabled {
                    theme::TEXT_PRIMARY
                } else {
                    theme::TEXT_MUTED
                };
                egui::Frame::new()
                .fill(theme::BG_SURFACE)
                .corner_radius(CornerRadius::same(5))
                .inner_margin(egui::Margin::symmetric(7, 5))
                .stroke(frame_stroke)
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new(status_badge)
                            .size(10.5)
                            .strong()
                            .color(label_color),
                    );
                    ui.add_space(3.0);
                    ui.horizontal(|ui| {
                        if ui
                            .checkbox(
                                &mut enabled,
                                egui::RichText::new(tr("Enabled"))
                                    .size(10.5)
                                    .color(label_color),
                            )
                            .on_hover_text(
                                tr("Toggle non-destructive cached AI Super-Resolution 2x layer on/off"),
                            )
                            .changed()
                        {
                            out.toggle_ai_super_res_layer = Some(enabled);
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        egui::RichText::new(tr("Clear"))
                                            .size(10.0)
                                            .color(theme::TEXT_MUTED),
                                    )
                                    .small(),
                                )
                                .on_hover_text(
                                    tr("Remove cached AI Super-Resolution 2x layer and revert to original resolution"),
                                )
                                .clicked()
                            {
                                out.clear_ai_super_res_layer = true;
                            }
                        });
                    });
                });
            }
            ui.add_space(2.0);
            ui.horizontal(|ui| {
            let hint_label = tr("Manage all ONNX models (Masks / Depth / SR) ->");
            if ui
                .add(
                    egui::Button::new(
                        egui::RichText::new(hint_label)
                            .size(10.0)
                            .color(theme::TEXT_MUTED),
                    )
                    .frame(false),
                )
                .on_hover_text(
                    tr("Open Masks -> ONNX Models to manage segmentation, depth, remove, and super-resolution weights"),
                )
                .clicked()
            {
                state.active_tab = DevelopTab::Masks;
                state.open_onnx_drawer_once = true;
            }
        });
        },
    ) {
        recipe.detail = Default::default();
        out.changed = true;
        out.committed = true;
    }

    // 6b. LENS BLUR
    let lens_blur_open =
        recipe.lens_blur.enabled || *active_tool == ActiveCanvasTool::LensBlurFocusPicker;
    develop_accordion(
        ui,
        state,
        "LENS_BLUR",
        tr("Lens Blur"),
        lens_blur_open,
        |ui, state| {
            ui.horizontal(|ui| {
                if ui
                    .checkbox(&mut recipe.lens_blur.enabled, tr("Enable Lens Blur"))
                    .changed()
                {
                    out.changed = true;
                    out.committed = true;
                }
                if state.has_lens_blur_depth {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        draw_inline_pill(
                            ui,
                            tr("AI Depth Ready"),
                            Color32::from_rgb(24, 96, 52),
                            Color32::from_rgb(134, 239, 172),
                        );
                    });
                }
            });

            ui.add_space(3.0);
            ui.horizontal_wrapped(|ui| {
                let busy = state.ai_busy_label.is_some();
                let depth_btn = egui::Button::new(
                    egui::RichText::new(tr("Generate AI Depth"))
                        .size(10.5)
                        .color(if !state.has_lens_blur_depth {
                            Color32::WHITE
                        } else {
                            theme::TEXT_PRIMARY
                        }),
                )
                .small()
                .fill(if !state.has_lens_blur_depth {
                    theme::ACCENT_INDIGO
                } else {
                    theme::BG_CONTROL
                });
                if ui
                    .add_enabled(!busy, depth_btn)
                    .on_hover_text(tr(
                        "Estimate local AI depth map for optical depth-of-field blur",
                    ))
                    .clicked()
                {
                    out.generate_lens_blur_depth = true;
                }

                let focus_active = *active_tool == ActiveCanvasTool::LensBlurFocusPicker;
                let focus_btn =
                    egui::Button::new(egui::RichText::new(tr("Focus Point")).size(10.5).color(
                        if focus_active {
                            Color32::WHITE
                        } else {
                            theme::TEXT_PRIMARY
                        },
                    ))
                    .small()
                    .fill(if focus_active {
                        theme::ACCENT_INDIGO
                    } else {
                        theme::BG_CONTROL
                    });
                if ui
                    .add(focus_btn)
                    .on_hover_text(tr(
                        "Click the subject on canvas to place the in-focus depth plane",
                    ))
                    .clicked()
                {
                    *active_tool = if focus_active {
                        ActiveCanvasTool::PanZoom
                    } else {
                        ActiveCanvasTool::LensBlurFocusPicker
                    };
                }
            });

            ui.add_space(3.0);
            let r = widgets::darkroom_slider(
                ui,
                tr("Blur Amount"),
                &mut recipe.lens_blur.blur_amount,
                0.0..=100.0,
                45.0,
                0,
                "",
                TrackStyle::Neutral,
            );
            out.apply_slider(r);

            let mut focal_depth_pct = recipe.lens_blur.focal_depth * 100.0;
            let r = widgets::darkroom_slider(
                ui,
                tr("Focal Depth"),
                &mut focal_depth_pct,
                0.0..=100.0,
                50.0,
                0,
                "%",
                TrackStyle::Neutral,
            );
            if r.changed {
                recipe.lens_blur.focal_depth = (focal_depth_pct * 0.01).clamp(0.0, 1.0);
            }
            out.apply_slider(r);

            let mut focal_range_pct = recipe.lens_blur.focal_range * 100.0;
            let r = widgets::darkroom_slider(
                ui,
                tr("Focal Range"),
                &mut focal_range_pct,
                2.0..=50.0,
                15.0,
                0,
                "%",
                TrackStyle::Neutral,
            );
            if r.changed {
                recipe.lens_blur.focal_range = (focal_range_pct * 0.01).clamp(0.02, 0.50);
            }
            out.apply_slider(r);

            let r = widgets::darkroom_slider(
                ui,
                tr("Bokeh Boost"),
                &mut recipe.lens_blur.bokeh_boost,
                0.0..=100.0,
                35.0,
                0,
                "",
                TrackStyle::Neutral,
            );
            out.apply_slider(r);

            let mut blades = recipe.lens_blur.blade_count.clamp(5, 9) as f32;
            let r = widgets::darkroom_slider(
                ui,
                tr("Aperture Blades"),
                &mut blades,
                5.0..=9.0,
                7.0,
                0,
                "",
                TrackStyle::Neutral,
            );
            if r.changed {
                recipe.lens_blur.blade_count = blades.round().clamp(5.0, 9.0) as u8;
            }
            out.apply_slider(r);

            if ui
                .checkbox(&mut recipe.lens_blur.visualize_depth, tr("Visualize Depth"))
                .changed()
            {
                out.changed = true;
                out.committed = true;
            }
        },
    );

    // 7. LENS CORRECTIONS
    if studio_section(
        ui,
        state,
        "LENS_CORRECTIONS",
        tr("Lens Corrections"),
        false,
        Some(recipe.optics != Default::default()),
        |ui, state| {
            ui.horizontal(|ui| {
                if ui
                    .checkbox(
                        &mut recipe.optics.enable_lens_profile,
                        tr("Enable Lens Profile"),
                    )
                    .changed()
                {
                    out.changed = true;
                    out.committed = true;
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if !recipe.optics.enable_lens_profile {
                        draw_inline_pill(ui, tr("Off"), theme::BG_CONTROL, theme::TEXT_MUTED);
                    } else if optics_info.matched {
                        let (bg, fg) = match optics_info.source {
                            ProfileSourceUsed::EmbeddedRaw => (
                                Color32::from_rgb(20, 78, 102),
                                Color32::from_rgb(125, 211, 252),
                            ),
                            ProfileSourceUsed::AdobeLcp => (
                                Color32::from_rgb(76, 42, 110),
                                Color32::from_rgb(216, 180, 254),
                            ),
                            _ => (
                                Color32::from_rgb(24, 96, 52),
                                Color32::from_rgb(134, 239, 172),
                            ),
                        };
                        draw_inline_pill(ui, tr(optics_info.source.label()), bg, fg);
                    } else if optics_info.skipped_non_raw_auto {
                        ui.scope(|ui| {
                            draw_inline_pill(
                                ui,
                                tr("JPEG/RGB (Auto Off)"),
                                Color32::from_rgb(92, 68, 22),
                                Color32::from_rgb(253, 224, 71),
                            );
                        })
                        .response
                        .on_hover_text(
                            tr("Standard images usually already have in-camera lens corrections baked in. Choose a Profile Source below to force correction."),
                        );
                    } else {
                        draw_inline_pill(ui, tr("No Match"), theme::BG_CONTROL, theme::TEXT_MUTED);
                    }
                });
            });

            // Detected camera + lens profile readout
            if recipe.optics.enable_lens_profile && optics_info.matched {
                egui::Frame::NONE
                    .fill(theme::BG_SURFACE)
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(egui::Margin::symmetric(7, 5))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(&optics_info.camera_label)
                                    .size(10.5)
                                    .color(theme::TEXT_MUTED),
                            );
                            if optics_info.effective_crop > 0.1 {
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        ui.label(
                                            egui::RichText::new(tr_format!(
                                                "{0}x crop",
                                                format_args!("{:.2}", optics_info.effective_crop)
                                            ))
                                            .size(9.5)
                                            .color(theme::TEXT_MUTED),
                                        );
                                    },
                                );
                            }
                        });
                        ui.label(
                            egui::RichText::new(&optics_info.lens_label)
                                .size(11.0)
                                .strong()
                                .color(theme::TEXT_PRIMARY),
                        );
                    });
                ui.add_space(3.0);
            }

            // Profile source selector
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(tr("Source"))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                egui::ComboBox::from_id_salt("rawr_optics_source_combo")
                    .width((ui.available_width() - 4.0).max(160.0))
                    .selected_text(tr(recipe.optics.profile_source.label()))
                    .show_ui(ui, |ui| {
                        for src in LensProfileSource::ALL {
                            if ui
                                .selectable_value(
                                    &mut recipe.optics.profile_source,
                                    src,
                                    tr(src.label()),
                                )
                                .changed()
                            {
                                out.changed = true;
                                out.committed = true;
                            }
                        }
                    });
            });

            // Component toggles (Distortion, TCA, Vignette, Auto-Scale, optional Defish)
            ui.add_enabled_ui(recipe.optics.enable_lens_profile, |ui| {
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .checkbox(&mut recipe.optics.correct_distortion, tr("Distortion"))
                        .changed()
                    {
                        out.changed = true;
                        out.committed = true;
                    }
                    if ui
                        .checkbox(&mut recipe.optics.correct_tca, tr("CA"))
                        .on_hover_text(tr("Correct Transverse Chromatic Aberration (R/B channel alignment)"))
                        .changed()
                    {
                        out.changed = true;
                        out.committed = true;
                    }
                    if ui
                        .checkbox(&mut recipe.optics.correct_vignette, tr("Vignette"))
                        .changed()
                    {
                        out.changed = true;
                        out.committed = true;
                    }
                    if ui
                        .checkbox(&mut recipe.optics.auto_scale, tr("Auto-Scale"))
                        .on_hover_text(tr("Automatically crop away blank edges introduced by distortion correction"))
                        .changed()
                    {
                        out.changed = true;
                        out.committed = true;
                    }
                    if optics_info.is_fisheye
                        && ui
                            .checkbox(&mut recipe.optics.defish_projection, tr("Defish"))
                            .on_hover_text(tr("Reproject fisheye optics into rectilinear geometry"))
                            .changed()
                    {
                        out.changed = true;
                        out.committed = true;
                    }
                });
            });

            // Custom Adobe .lcp row when selected or active
            if recipe.optics.profile_source == LensProfileSource::CustomLcp
                || recipe.optics.custom_lcp_path.is_some()
            {
                ui.horizontal(|ui| {
                    if ui
                        .add(egui::Button::new(tr("Load .lcp...")).small())
                        .on_hover_text(tr(
                            "Load a user-supplied Adobe Lens Correction Profile (.lcp)",
                        ))
                        .clicked()
                    {
                        out.load_lcp_file_requested = true;
                    }
                    if let Some(p) = &recipe.optics.custom_lcp_path {
                        let fname = Path::new(p)
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| p.clone());
                        ui.label(
                            egui::RichText::new(fname)
                                .size(10.0)
                                .color(theme::TEXT_MUTED),
                        );
                        if ui.add(egui::Button::new("x").small()).clicked() {
                            out.clear_lcp_file_requested = true;
                        }
                    }
                });
            }

            // Expandable Manual Camera & Lens Override Picker (covers adapted / vintage / unknown combos)
            let has_override =
                recipe.optics.camera_override.is_some() || recipe.optics.lens_override.is_some();
            ui.horizontal(|ui| {
                let toggle_label = if state.show_manual_profile_picker {
                    tr("v Camera / Lens Override")
                } else if has_override {
                    tr("> Camera / Lens Override (Active)")
                } else {
                    tr("> Choose Camera / Lens Manually...")
                };
                if ui
                    .add(
                        egui::Button::new(egui::RichText::new(toggle_label).size(10.5).color(
                            if has_override {
                                theme::ACCENT_INDIGO
                            } else {
                                theme::TEXT_MUTED
                            },
                        ))
                        .frame(false),
                    )
                    .clicked()
                {
                    state.show_manual_profile_picker = !state.show_manual_profile_picker;
                }
                if has_override
                    && ui
                        .add(egui::Button::new(tr("Reset Auto")).small())
                        .clicked()
                {
                    recipe.optics.camera_override = None;
                    recipe.optics.lens_override = None;
                    out.changed = true;
                    out.committed = true;
                }
            });

            if state.show_manual_profile_picker {
                egui::Frame::NONE
                    .fill(theme::BG_SURFACE)
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(egui::Margin::same(6))
                    .show(ui, |ui| {
                        // Camera search + selector
                        ui.label(
                            egui::RichText::new(tr("Camera Body"))
                                .size(10.0)
                                .color(theme::TEXT_MUTED),
                        );
                        ui.add(
                            egui::TextEdit::singleline(&mut state.lens_camera_search)
                                .hint_text(tr("Filter cameras (e.g. Sony A7, Canon R5, X-T5)..."))
                                .desired_width(f32::INFINITY),
                        );
                        let cam_query = state.lens_camera_search.trim().to_ascii_lowercase();
                        let selected_cam_label = recipe
                            .optics
                            .camera_override
                            .as_deref()
                            .and_then(|k| lens_db.camera_entries().iter().find(|c| c.key == k))
                            .map(|c| format!("{} ({:.2}x)", c.display_name, c.crop_factor))
                            .unwrap_or_else(|| tr("Auto (EXIF)").to_owned());
                        egui::ComboBox::from_id_salt("rawr_manual_camera_combo")
                            .width(ui.available_width())
                            .selected_text(selected_cam_label)
                            .show_ui(ui, |ui| {
                                if ui
                                    .selectable_value(
                                        &mut recipe.optics.camera_override,
                                        None,
                                        tr("Auto (EXIF)"),
                                    )
                                    .changed()
                                {
                                    out.changed = true;
                                    out.committed = true;
                                }
                                let mut shown = 0usize;
                                for cam in lens_db.camera_entries() {
                                    if !cam_query.is_empty()
                                        && !cam
                                            .display_name
                                            .to_ascii_lowercase()
                                            .contains(&cam_query)
                                    {
                                        continue;
                                    }
                                    let label =
                                        format!("{} ({:.2}x)", cam.display_name, cam.crop_factor);
                                    if ui
                                        .selectable_value(
                                            &mut recipe.optics.camera_override,
                                            Some(cam.key.clone()),
                                            label,
                                        )
                                        .changed()
                                    {
                                        out.changed = true;
                                        out.committed = true;
                                    }
                                    shown += 1;
                                    if shown >= 40 {
                                        break;
                                    }
                                }
                            });

                        ui.add_space(4.0);

                        // Lens search + selector
                        ui.label(
                            egui::RichText::new(tr("Lens Model"))
                                .size(10.0)
                                .color(theme::TEXT_MUTED),
                        );
                        ui.add(
                            egui::TextEdit::singleline(&mut state.lens_model_search)
                                .hint_text(tr("Filter lenses (e.g. 24-70, Sigma 35, XF 23)..."))
                                .desired_width(f32::INFINITY),
                        );
                        let lens_query = state.lens_model_search.trim().to_ascii_lowercase();
                        let selected_lens_label = recipe
                            .optics
                            .lens_override
                            .as_deref()
                            .and_then(|k| lens_db.lens_entries().iter().find(|l| l.key == k))
                            .map(|l| l.display_name.clone())
                            .unwrap_or_else(|| tr("Auto (EXIF)").to_owned());
                        egui::ComboBox::from_id_salt("rawr_manual_lens_combo")
                            .width(ui.available_width())
                            .selected_text(selected_lens_label)
                            .show_ui(ui, |ui| {
                                if ui
                                    .selectable_value(
                                        &mut recipe.optics.lens_override,
                                        None,
                                        tr("Auto (EXIF)"),
                                    )
                                    .changed()
                                {
                                    out.changed = true;
                                    out.committed = true;
                                }
                                let mut shown = 0usize;
                                for lens in lens_db.lens_entries() {
                                    if !lens_query.is_empty()
                                        && !lens
                                            .display_name
                                            .to_ascii_lowercase()
                                            .contains(&lens_query)
                                    {
                                        continue;
                                    }
                                    let label = if let Some(m) = lens.mounts.first() {
                                        format!("{} [{}]", lens.display_name, m)
                                    } else {
                                        lens.display_name.clone()
                                    };
                                    if ui
                                        .selectable_value(
                                            &mut recipe.optics.lens_override,
                                            Some(lens.key.clone()),
                                            label,
                                        )
                                        .changed()
                                    {
                                        out.changed = true;
                                        out.committed = true;
                                    }
                                    shown += 1;
                                    if shown >= 40 {
                                        break;
                                    }
                                }
                            });
                    });
            }

            ui.add_space(3.0);
            subsection_label(ui, tr("MANUAL FINE-TUNE"));

            for (label, field, lo, hi) in [
                (
                    tr("Distortion"),
                    &mut recipe.optics.distortion,
                    -100.0,
                    100.0,
                ),
                (
                    tr("Vignette Fix"),
                    &mut recipe.optics.vignette_fix,
                    -100.0,
                    100.0,
                ),
                (tr("TCA Red"), &mut recipe.optics.ca_red, -100.0, 100.0),
                (tr("TCA Blue"), &mut recipe.optics.ca_blue, -100.0, 100.0),
                (
                    tr("Defringe Purple"),
                    &mut recipe.optics.defringe_purple,
                    0.0,
                    100.0,
                ),
                (
                    tr("Defringe Green"),
                    &mut recipe.optics.defringe_green,
                    0.0,
                    100.0,
                ),
            ] {
                let r = widgets::darkroom_slider(
                    ui,
                    label,
                    field,
                    lo..=hi,
                    0.0,
                    0,
                    "",
                    TrackStyle::Neutral,
                );
                out.apply_slider(r);
            }

            ui.add_space(4.0);
            ui.separator();
            ui.add_space(3.0);
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(
                        !state.lensfun_updating,
                        egui::Button::new(if state.lensfun_updating {
                            tr("Updating DB...")
                        } else {
                            tr("Update Lensfun DB")
                        })
                        .small(),
                    )
                    .on_hover_text(
                        tr("Download the latest community Lensfun camera/lens XML database from GitHub"),
                    )
                    .clicked()
                {
                    out.update_lensfun_db_requested = true;
                }
                if ui
                    .add(egui::Button::new(tr("Import XML / .lcp...")).small())
                    .on_hover_text(
                        tr("Import a custom Lensfun .xml or Adobe .lcp lens profile into rawr"),
                    )
                    .clicked()
                {
                    out.load_lensfun_dir_requested = true;
                }
            });
            let lcp_suffix = if lens_db.lcp_count() > 0 {
                format!(" | {} .lcp", lens_db.lcp_count())
            } else {
                String::new()
            };
            ui.label(
                egui::RichText::new(tr_format!(
                    "Database: {0} cameras | {1} lenses{2} (Lensfun CC-BY-SA-3.0)",
                    lens_db.camera_count(),
                    lens_db.lens_count(),
                    lcp_suffix
                ))
                .size(9.5)
                .color(theme::TEXT_MUTED),
            );
        },
    ) {
        recipe.optics = Default::default();
        out.changed = true;
        out.committed = true;
    }

    // 8. TRANSFORM (auto-expands when Crop or Guided Upright tool is active)
    let crop_active =
        *active_tool == ActiveCanvasTool::Crop || *active_tool == ActiveCanvasTool::GuidedUpright;
    if studio_section(
        ui,
        state,
        "TRANSFORM",
        tr("Transform"),
        crop_active,
        Some(recipe.geometry != Default::default()),
        |ui, _state| {
            // Crop tool + aspect presets
            ui.horizontal(|ui| {
                let cropping = *active_tool == ActiveCanvasTool::Crop;
                let btn = egui::Button::new(
                    egui::RichText::new(if cropping {
                        tr("Done Crop")
                    } else {
                        tr("Crop Tool")
                    })
                    .size(11.0)
                    .color(if cropping {
                        Color32::WHITE
                    } else {
                        theme::TEXT_PRIMARY
                    }),
                )
                .small()
                .fill(if cropping {
                    theme::ACCENT_INDIGO
                } else {
                    theme::BG_SURFACE
                });
                if ui.add(btn).clicked() {
                    *active_tool = if cropping {
                        ActiveCanvasTool::PanZoom
                    } else {
                        ActiveCanvasTool::Crop
                    };
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let geom_modified = recipe.geometry != GeometrySettings::default();
                    if ui
                        .add_enabled(geom_modified, egui::Button::new(tr("Reset Geom")).small())
                        .clicked()
                    {
                        recipe.geometry = GeometrySettings::default();
                        out.changed = true;
                        out.committed = true;
                    }
                });
            });

            ui.add_space(3.0);
            // Auto Upright + Guided Upright controls
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add(egui::Button::new(tr("Auto Upright")).small())
                    .on_hover_text(tr(
                        "Automatically detect vertical/horizontal lines and level perspective",
                    ))
                    .clicked()
                {
                    out.run_auto_upright = true;
                }

                let guided_active = *active_tool == ActiveCanvasTool::GuidedUpright;
                let guided_btn = egui::Button::new(
                    egui::RichText::new(if guided_active {
                        tr("Guided Upright (Active)")
                    } else {
                        tr("Guided Upright")
                    })
                    .size(10.5)
                    .color(if guided_active {
                        Color32::WHITE
                    } else {
                        theme::TEXT_PRIMARY
                    }),
                )
                .small()
                .fill(if guided_active {
                    theme::ACCENT_INDIGO
                } else {
                    theme::BG_CONTROL
                });
                if ui
                    .add(guided_btn)
                    .on_hover_text(tr(
                        "Draw 2-4 reference lines along straight architectural edges",
                    ))
                    .clicked()
                {
                    *active_tool = if guided_active {
                        ActiveCanvasTool::PanZoom
                    } else {
                        ActiveCanvasTool::GuidedUpright
                    };
                }
            });

            if !recipe.geometry.upright_guides.is_empty() {
                ui.add_space(2.0);
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(tr_format!(
                            "{0} guide(s)",
                            recipe.geometry.upright_guides.len()
                        ))
                        .size(10.0)
                        .color(theme::TEXT_MUTED),
                    );
                    if ui
                        .add_enabled(
                            recipe.geometry.upright_guides.len() >= 2,
                            egui::Button::new(
                                egui::RichText::new(tr("Apply Guides")).color(Color32::WHITE),
                            )
                            .small()
                            .fill(theme::ACCENT_INDIGO),
                        )
                        .clicked()
                    {
                        out.solve_guided_upright = true;
                    }
                    if ui.add(egui::Button::new(tr("Clear")).small()).clicked() {
                        recipe.geometry.upright_guides.clear();
                        out.changed = true;
                        out.committed = true;
                    }
                });
            }

            ui.add_space(2.0);
            let img_aspect = metadata
                .filter(|m| m.width > 0 && m.height > 0)
                .map(|m| m.width as f32 / m.height as f32)
                .unwrap_or(1.5);
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    egui::RichText::new(tr("Aspect:"))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                for (label, target_ratio) in [
                    (tr("Full"), None),
                    ("3:2", Some(3.0 / 2.0)),
                    ("16:9", Some(16.0 / 9.0)),
                    ("4:5", Some(4.0 / 5.0)),
                    ("1:1", Some(1.0)),
                ] {
                    if ui.add(egui::Button::new(label).small()).clicked() {
                        recipe.geometry.crop_rect = match target_ratio {
                            None => [0.0, 0.0, 1.0, 1.0],
                            Some(ratio) => centered_crop_rect(img_aspect, ratio),
                        };
                        out.changed = true;
                        out.committed = true;
                    }
                }
            });

            let r = widgets::darkroom_slider(
                ui,
                tr("Straighten"),
                &mut recipe.geometry.straighten_deg,
                -45.0..=45.0,
                0.0,
                1,
                " deg",
                TrackStyle::Neutral,
            );
            out.apply_slider(r);

            // Rotate 90 deg CW/CCW & Flip H/V
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add(egui::Button::new(tr("90 deg CCW")).small())
                    .clicked()
                {
                    recipe.geometry.rotate_90 = (recipe.geometry.rotate_90 + 3) % 4;
                    out.changed = true;
                    out.committed = true;
                }
                if ui.add(egui::Button::new(tr("90 deg CW")).small()).clicked() {
                    recipe.geometry.rotate_90 = (recipe.geometry.rotate_90 + 1) % 4;
                    out.changed = true;
                    out.committed = true;
                }
                if ui
                    .selectable_label(recipe.geometry.flip_h, tr("Flip H"))
                    .clicked()
                {
                    recipe.geometry.flip_h = !recipe.geometry.flip_h;
                    out.changed = true;
                    out.committed = true;
                }
                if ui
                    .selectable_label(recipe.geometry.flip_v, tr("Flip V"))
                    .clicked()
                {
                    recipe.geometry.flip_v = !recipe.geometry.flip_v;
                    out.changed = true;
                    out.committed = true;
                }
            });

            // Upright Perspective controls
            for (label, field, lo, hi, def, suf) in [
                (
                    tr("Perspective Vertical"),
                    &mut recipe.geometry.perspective_v,
                    -100.0,
                    100.0,
                    0.0,
                    "",
                ),
                (
                    tr("Perspective Horizontal"),
                    &mut recipe.geometry.perspective_h,
                    -100.0,
                    100.0,
                    0.0,
                    "",
                ),
                (
                    tr("Perspective Aspect"),
                    &mut recipe.geometry.perspective_aspect,
                    -100.0,
                    100.0,
                    0.0,
                    "",
                ),
                (
                    tr("Perspective Scale"),
                    &mut recipe.geometry.perspective_scale,
                    50.0,
                    150.0,
                    100.0,
                    "%",
                ),
            ] {
                let r = widgets::darkroom_slider(
                    ui,
                    label,
                    field,
                    lo..=hi,
                    def,
                    0,
                    suf,
                    TrackStyle::Neutral,
                );
                out.apply_slider(r);
            }
        },
    ) {
        recipe.geometry = Default::default();
        out.changed = true;
        out.committed = true;
    }

    // 9. EFFECTS
    if studio_section(
        ui,
        state,
        "EFFECTS",
        tr("Effects"),
        false,
        Some(recipe.effects != Default::default()),
        |ui, _state| {
            for (label, field, lo, hi, def) in [
                (
                    tr("Post-Crop Vignette"),
                    &mut recipe.effects.vignette_amount,
                    -100.0,
                    100.0,
                    0.0,
                ),
                (
                    tr("Vignette Midpoint"),
                    &mut recipe.effects.vignette_midpoint,
                    0.0,
                    100.0,
                    50.0,
                ),
                (
                    tr("Vignette Feather"),
                    &mut recipe.effects.vignette_feather,
                    0.0,
                    100.0,
                    50.0,
                ),
                (
                    tr("Film Grain"),
                    &mut recipe.effects.grain_amount,
                    0.0,
                    100.0,
                    0.0,
                ),
                (
                    tr("Grain Size"),
                    &mut recipe.effects.grain_size,
                    0.0,
                    100.0,
                    25.0,
                ),
            ] {
                let r = widgets::darkroom_slider(
                    ui,
                    label,
                    field,
                    lo..=hi,
                    def,
                    0,
                    "",
                    TrackStyle::Neutral,
                );
                out.apply_slider(r);
            }
        },
    ) {
        recipe.effects = Default::default();
        out.changed = true;
        out.committed = true;
    }

    // 10. CALIBRATION
    if studio_section(
        ui,
        state,
        "CALIBRATION",
        tr("Calibration"),
        false,
        Some(recipe.calibration != Default::default()),
        |ui, _state| {
            let r = widgets::darkroom_slider(
                ui,
                tr("Shadows Tint"),
                &mut recipe.calibration.shadows_tint,
                -100.0..=100.0,
                0.0,
                0,
                "",
                TrackStyle::Gradient(
                    Color32::from_rgb(66, 188, 108),
                    Color32::from_rgb(208, 78, 184),
                ),
            );
            out.apply_slider(r);
            ui.add_space(2.0);
            for (label, field, col) in [
                (
                    tr("Red Hue"),
                    &mut recipe.calibration.red_hue,
                    Color32::from_rgb(235, 68, 68),
                ),
                (
                    tr("Red Sat"),
                    &mut recipe.calibration.red_sat,
                    Color32::from_rgb(235, 68, 68),
                ),
                (
                    tr("Green Hue"),
                    &mut recipe.calibration.green_hue,
                    Color32::from_rgb(68, 198, 92),
                ),
                (
                    tr("Green Sat"),
                    &mut recipe.calibration.green_sat,
                    Color32::from_rgb(68, 198, 92),
                ),
                (
                    tr("Blue Hue"),
                    &mut recipe.calibration.blue_hue,
                    Color32::from_rgb(66, 132, 245),
                ),
                (
                    tr("Blue Sat"),
                    &mut recipe.calibration.blue_sat,
                    Color32::from_rgb(66, 132, 245),
                ),
            ] {
                let r = color_swatch_slider(ui, label, col, field);
                out.apply_slider(r);
            }
        },
    ) {
        recipe.calibration = Default::default();
        out.changed = true;
        out.committed = true;
    }

    // Utility Actions
    ui.add_space(6.0);
    ui.separator();
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        if ui
            .button(tr("Copy Settings"))
            .on_hover_text(tr("Copy current adjustments to clipboard"))
            .clicked()
        {
            out.copy_settings = true;
        }
        if ui
            .add(
                egui::Button::new(egui::RichText::new(tr("Export...")).color(Color32::WHITE))
                    .fill(theme::ACCENT_INDIGO),
            )
            .clicked()
        {
            out.export_requested = true;
        }
        if ui
            .button(tr("Reload WGSL"))
            .on_hover_text(format!(
                "{} ({})",
                tr("Hot-reload shaders/*.wgsl from disk"),
                ui.ctx().format_shortcut(&egui::KeyboardShortcut::new(
                    egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
                    egui::Key::F5
                ))
            ))
            .clicked()
        {
            out.reload_shaders_requested = true;
        }
    });
}

#[derive(Clone, Copy)]
enum NewMask {
    Linear,
    Radial,
    Brush,
    Luma,
    Color,
}

fn create_mask(
    kind: NewMask,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    overlays: &mut OverlayOptions,
    active_tool: &mut ActiveCanvasTool,
    out: &mut DevelopPanelOutput,
) {
    if recipe.masks.len() >= MAX_LOCAL_MASKS {
        return;
    }
    let idx = recipe.masks.len();
    let (name_prefix, sub, tool) = match kind {
        NewMask::Linear => (
            tr("Linear"),
            SubMask::LinearGradient {
                start: [0.5, 0.05],
                end: [0.5, 0.55],
                op: MaskCombineOp::Add,
            },
            ActiveCanvasTool::MaskLinear(idx),
        ),
        NewMask::Radial => (
            tr("Radial"),
            SubMask::RadialGradient {
                center: [0.5, 0.5],
                radius: [0.25, 0.25],
                angle_rad: 0.0,
                feather: 0.5,
                invert_inner: false,
                op: MaskCombineOp::Add,
            },
            ActiveCanvasTool::MaskRadial(idx),
        ),
        NewMask::Brush => (
            tr("Brush"),
            SubMask::Brush {
                dabs: Vec::new(),
                auto_mask: false,
                op: MaskCombineOp::Add,
            },
            ActiveCanvasTool::MaskBrush {
                mask_idx: idx,
                radius: state.brush_radius,
                feather: state.brush_feather,
                flow: state.brush_flow,
            },
        ),
        NewMask::Luma => (
            tr("Luma Range"),
            SubMask::LuminanceRange {
                min_luma: 0.35,
                max_luma: 0.85,
                feather: 0.15,
                op: MaskCombineOp::Add,
            },
            ActiveCanvasTool::PanZoom,
        ),
        NewMask::Color => (
            tr("Color Range"),
            SubMask::ColorRange {
                target_lab: [0.6, 0.05, 0.05],
                tolerance: 0.18,
                feather: 0.10,
                op: MaskCombineOp::Add,
            },
            ActiveCanvasTool::PanZoom,
        ),
    };
    let num = idx + 1;
    recipe.masks.push(LocalMask {
        id: format!("mask_{num}"),
        name: format!("{name_prefix} {num}"),
        enabled: true,
        inverted: false,
        opacity: 1.0,
        sub_masks: vec![sub],
        sub_mask_inverted: Vec::new(),
        raster_feather: 0.0,
        raster_expand: 0.0,
        auto_group: None,
        ai_stale: false,
        base_adjustments: None,
        adjustments: LocalAdjustments::default(),
    });
    state.selected_mask = Some(idx);
    state.active_submask = 0;
    *active_tool = tool;
    overlays.selected_mask_overlay = Some(idx);
    out.changed = true;
    out.committed = true;
    out.overlays_changed = true;
}

fn model_tier_description(tier: ModelTier) -> String {
    let models = ModelManager::catalog_for_tier(tier);
    let mut sizes = models.iter().map(|model| model.approx_size_mb);
    let Some(first) = sizes.next() else {
        return tr(tier.label()).to_owned();
    };
    let (min, max) = sizes.fold((first, first), |(min, max), size| {
        (min.min(size), max.max(size))
    });
    match tier {
        ModelTier::Standard => tr_format!(
            "Compact FP16/FP32 models (~{0}-{1} MB) for fast GPU/CPU inference",
            min,
            max
        ),
        ModelTier::NvidiaCuda => tr_format!(
            "Higher-accuracy FP16/FP32 studio models (~{0}-{1} MB) optimized for NVIDIA CUDA / TensorRT-RTX / DirectML",
            min,
            max
        ),
    }
}

fn render_masks_tab(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    overlays: &mut OverlayOptions,
    active_tool: &mut ActiveCanvasTool,
    out: &mut DevelopPanelOutput,
) {
    // Keep selected_mask valid
    state.hovered_person = None;
    if recipe.masks.is_empty() {
        state.selected_mask = None;
    } else if state.selected_mask.is_none_or(|i| i >= recipe.masks.len()) {
        state.selected_mask = Some(0);
    }

    // AI Masks (Local)
    ui.spacing_mut().item_spacing.y = 3.0;
    let at_limit = recipe.masks.len() >= MAX_LOCAL_MASKS;
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(tr("AI MASKS (LOCAL)"))
                .size(10.5)
                .strong()
                .color(theme::TEXT_MUTED),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            draw_inline_pill(
                ui,
                AiExecutionProvider::recommended_for_host().label(),
                theme::ACCENT_INDIGO.gamma_multiply(0.28),
                Color32::from_rgb(199, 210, 254),
            );
        });
    });
    let ai_busy = state.ai_busy_label.is_some();
    ui.add_enabled_ui(!at_limit && !ai_busy, |ui| {
        ui.spacing_mut().item_spacing = Vec2::new(2.5, 1.5);
        ui.spacing_mut().button_padding = Vec2::new(3.5, 1.0);
        ui.horizontal_wrapped(|ui| {
            for target in AiMaskTarget::PRIMARY {
                if ui
                    .add(egui::Button::new(egui::RichText::new(tr(target.label())).size(10.0)).small())
                    .on_hover_text(tr_format!("Generate local offline {0} raster mask", tr(target.label())))
                    .clicked()
                {
                    out.generate_ai_mask = Some(target);
                }
            }
        });

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(2.5, 2.0);
            ui.label(
                egui::RichText::new(tr("Object Select:"))
                    .size(9.5)
                    .strong()
                    .color(theme::TEXT_MUTED),
            );
            for (label, tool, tip) in [
                (
                    tr("Object Box"),
                    ActiveCanvasTool::AiObjectBox,
                    tr("Drag a bounding box or click +/- points on the photo to segment an object"),
                ),
                (
                    tr("Object Brush"),
                    ActiveCanvasTool::AiObjectBrush,
                    tr("Paint a rough stroke across an object to snap cleanly to its edges (Alt/Right-click to exclude)"),
                ),
                (
                    tr("+ / - Points"),
                    ActiveCanvasTool::AiObjectPoints,
                    tr("Click to add (+) foreground or Alt/Right-click to exclude (-) background points"),
                ),
            ] {
                let active = *active_tool == tool;
                let btn = egui::Button::new(egui::RichText::new(label).size(9.5).color(if active {
                    Color32::WHITE
                } else {
                    theme::TEXT_PRIMARY
                }))
                .small()
                .fill(if active {
                    theme::ACCENT_INDIGO
                } else {
                    theme::BG_CONTROL
                });
                if ui.add(btn).on_hover_text(tip).clicked() {
                    *active_tool = if active {
                        ActiveCanvasTool::PanZoom
                    } else {
                        tool
                    };
                }
            }
        });

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(2.5, 2.0);
            ui.label(
                egui::RichText::new(tr("AI Landscape:"))
                    .size(9.5)
                    .strong()
                    .color(theme::TEXT_MUTED),
            );
            for target in AiMaskTarget::LANDSCAPE {
                if ui
                    .add(
                        egui::Button::new(egui::RichText::new(tr(target.short_label())).size(9.5))
                            .small(),
                    )
                    .on_hover_text(tr_format!("Generate local offline {0} landscape raster mask", tr(target.label())))
                    .clicked()
                {
                    out.generate_ai_mask = Some(target);
                }
            }
        });

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(2.5, 2.0);
            ui.label(
                egui::RichText::new(tr("AI People:"))
                    .size(9.5)
                    .strong()
                    .color(theme::TEXT_MUTED),
            );
            for part in PeopleMaskPart::ALL {
                if ui
                    .add(
                        egui::Button::new(egui::RichText::new(tr(part.short_label())).size(9.5))
                            .small(),
                    )
                    .on_hover_text(tr_format!("Generate local AI People {0} mask", tr(part.label())))
                    .clicked()
                {
                    out.generate_people_mask = Some(part);
                }
            }
            if ui
                .add(egui::Button::new(egui::RichText::new(tr("Scan")).size(9.5)).small())
                .on_hover_text(tr("Detect individual people in group shots to retouch Person 1, Person 2, etc."))
                .clicked()
            {
                out.scan_portrait_people = true;
            }
        });

        // Per-person chip bar when people have been scanned on this photo
        if !state.detected_people.is_empty() {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(3.0, 2.0);
                let all_sel = state.selected_person.is_none();
                if ui
                    .selectable_label(all_sel, egui::RichText::new(tr("All People")).size(9.5))
                    .clicked()
                {
                    state.selected_person = None;
                }
                for person in &state.detected_people {
                    let is_sel = state.selected_person == Some(person.index);
                    let label = format!("P{}", person.index + 1);
                    let resp = ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;
                        if let Some(tex) = &person.thumb {
                            ui.image(egui::load::SizedTexture::new(tex.id(), Vec2::splat(16.0)));
                        }
                        ui.selectable_label(is_sel, egui::RichText::new(label).size(9.5))
                    });
                    if resp.inner.hovered() || resp.response.hovered() {
                        state.hovered_person = Some(person.index);
                    }
                    if resp.inner.clicked() {
                        state.selected_person = Some(person.index);
                    }
                }
            });
        }
    });

    let (has_obj_box, obj_point_count, obj_stroke_count) = state.object_prompt_summary;
    let has_obj_prompt = has_obj_box || obj_point_count > 0 || obj_stroke_count > 0;
    if active_tool.is_ai_object_select() || has_obj_prompt {
        ui.add_enabled_ui(!ai_busy, |ui| {
            ui.spacing_mut().item_spacing = Vec2::new(3.0, 2.0);
            ui.spacing_mut().button_padding = Vec2::new(4.0, 1.5);
            ui.horizontal_wrapped(|ui| {
                let add_active = !state.object_point_negative;
                let add_btn = egui::Button::new(egui::RichText::new(tr("+ Add")).size(9.5).color(
                    if add_active {
                        Color32::WHITE
                    } else {
                        theme::TEXT_PRIMARY
                    },
                ))
                .small()
                .fill(if add_active {
                    Color32::from_rgb(16, 138, 96)
                } else {
                    theme::BG_CONTROL
                });
                if ui
                    .add(add_btn)
                    .on_hover_text(
                        tr("Left-click adds (+) foreground point (Alt/Right-click = Exclude)"),
                    )
                    .clicked()
                {
                    state.object_point_negative = false;
                }

                let excl_active = state.object_point_negative;
                let excl_btn = egui::Button::new(egui::RichText::new(tr("- Exclude")).size(9.5).color(
                    if excl_active {
                        Color32::WHITE
                    } else {
                        theme::TEXT_PRIMARY
                    },
                ))
                .small()
                .fill(if excl_active {
                    Color32::from_rgb(185, 42, 68)
                } else {
                    theme::BG_CONTROL
                });
                if ui
                    .add(excl_btn)
                    .on_hover_text(
                        tr("Left-click places (-) background exclusion point (Alt/Right-click = Exclude)"),
                    )
                    .clicked()
                {
                    state.object_point_negative = true;
                }

                let mut parts: Vec<String> = Vec::new();
                if has_obj_box {
                    parts.push(tr("1 box").to_owned());
                }
                if obj_point_count > 0 {
                    parts.push(if obj_point_count == 1 {
                        tr("1 pt").to_owned()
                    } else {
                        tr_format!("{0} pts", obj_point_count)
                    });
                }
                if obj_stroke_count > 0 {
                    parts.push(if obj_stroke_count == 1 {
                        tr("1 stroke").to_owned()
                    } else {
                        tr_format!("{0} strokes", obj_stroke_count)
                    });
                }
                let summary_text = if parts.is_empty() {
                    tr("Alt/R-click = Exclude").to_owned()
                } else {
                    parts.join(", ")
                };
                ui.label(
                    egui::RichText::new(summary_text)
                        .size(9.5)
                        .color(theme::TEXT_MUTED),
                );

                if ui
                    .add_enabled(
                        has_obj_prompt,
                        egui::Button::new(egui::RichText::new(tr("Undo")).size(9.5)).small(),
                    )
                    .on_hover_text(tr("Undo last object prompt point, stroke, or box"))
                    .clicked()
                {
                    out.undo_object_prompt = true;
                }
                if ui
                    .add_enabled(
                        has_obj_prompt,
                        egui::Button::new(egui::RichText::new(tr("Clear")).size(9.5)).small(),
                    )
                    .on_hover_text(tr("Reset current object prompt session to start a new mask layer"))
                    .clicked()
                {
                    out.clear_object_prompt = true;
                }
            });
        });
    }

    // Stale AI Mask notification banner ("Update AI Masks")
    let stale_count = recipe.masks.iter().filter(|m| m.ai_stale).count();
    if stale_count > 0 {
        ui.add_space(3.0);
        egui::Frame::new()
            .fill(Color32::from_rgb(78, 52, 16))
            .corner_radius(CornerRadius::same(5))
            .inner_margin(egui::Margin::symmetric(6, 4))
            .stroke(Stroke::new(1.0, Color32::from_rgb(217, 152, 48)))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(tr_format!("{0} AI mask(s) need update", stale_count))
                        .size(10.0)
                        .color(Color32::from_rgb(254, 240, 199)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add_enabled(
                                !ai_busy,
                                egui::Button::new(
                                    egui::RichText::new(tr("Update AI Masks"))
                                        .size(9.5)
                                        .color(Color32::WHITE),
                                )
                                .small()
                                .fill(Color32::from_rgb(180, 108, 22)),
                            )
                            .on_hover_text(
                                tr("Recompute pasted, synced, or cropped semantic AI masks for this photo"),
                            )
                            .clicked()
                        {
                            out.update_stale_ai_masks = true;
                        }
                    });
                });
            });
    }

    // Automatic Retouch Masks & Adaptive Portrait Suites
    ui.add_enabled_ui(!ai_busy, |ui| {
        ui.spacing_mut().item_spacing = Vec2::new(2.5, 1.5);
        ui.spacing_mut().button_padding = Vec2::new(3.5, 1.0);
        ui.horizontal_wrapped(|ui| {
            ui.label(
                egui::RichText::new(tr("Auto Retouch:"))
                    .size(9.5)
                    .strong()
                    .color(theme::TEXT_MUTED),
            );
            for (label, preset_id, tip, needs_slot) in [
                (
                    tr("Smooth Skin"),
                    "retouch_smooth_skin",
                    tr("Auto-mask Face & Body Skin with frequency-separated smoothing"),
                    true,
                ),
                (
                    tr("Enhance Portrait"),
                    "adaptive_enhance_portrait",
                    tr("Adaptive Portrait suite: smooth skin, bright crisp eyes, sclera, teeth, brows & hair"),
                    false,
                ),
                (
                    tr("Eyes"),
                    "retouch_enhance_eyes",
                    tr("Auto-mask Iris & Pupil + Eye Sclera for bright, crisp eyes"),
                    true,
                ),
                (
                    tr("Under-Eyes"),
                    "retouch_under_eyes",
                    tr("Auto-mask under-eye dark circles to gently brighten shadows"),
                    true,
                ),
                (
                    tr("Teeth"),
                    "retouch_whiten_teeth",
                    tr("Auto-mask visible Teeth to neutralize yellow and brighten enamel"),
                    true,
                ),
            ] {
                let enabled = !needs_slot || !at_limit;
                let btn = egui::Button::new(
                    egui::RichText::new(label)
                        .size(9.5)
                        .color(if enabled {
                            Color32::WHITE
                        } else {
                            theme::TEXT_MUTED
                        }),
                )
                .small()
                .fill(if enabled {
                    theme::ACCENT_INDIGO.gamma_multiply(0.82)
                } else {
                    theme::BG_CONTROL
                });
                if ui
                    .add_enabled(enabled, btn)
                    .on_hover_text(tip)
                    .clicked()
                {
                    out.apply_auto_retouch = Some(preset_id.to_owned());
                }
            }
            if ui
                .add(egui::Button::new(egui::RichText::new(tr("Blemishes")).size(9.5)).small())
                .on_hover_text(
                    tr("Automatically detect face blemishes and place non-destructive Spot Heal patches"),
                )
                .clicked()
            {
                out.run_auto_blemish_spots = true;
            }
        });
    });

    egui::CollapsingHeader::new(
        egui::RichText::new(tr_format!("Adaptive Portrait Retouch ({0}%)", format_args!("{:.0}", state.retouch_strength * 100.0)))
        .size(10.5)
        .color(theme::TEXT_MUTED),
    )
    .id_salt("rawr_auto_retouch_drawer")
    .default_open(false)
    .show_unindented(ui, |ui| {
        egui::Frame::new()
            .fill(theme::BG_SURFACE)
            .corner_radius(CornerRadius::same(6))
            .inner_margin(egui::Margin::same(6))
            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing = Vec2::new(3.0, 3.0);
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(tr("Strength"))
                            .size(9.5)
                            .color(theme::TEXT_MUTED),
                    );
                    let mut pct = (state.retouch_strength * 100.0).round();
                    if ui
                        .add(
                            egui::DragValue::new(&mut pct)
                                .range(25.0..=150.0)
                                .speed(2.0)
                                .suffix("%"),
                        )
                        .on_hover_text(tr("Strength multiplier applied to auto-generated retouch masks"))
                        .changed()
                    {
                        state.retouch_strength = (pct * 0.01).clamp(0.25, 1.50);
                    }
                    let has_semantic = recipe.masks.iter().any(|m| m.enabled && m.has_ai_source());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add_enabled(
                                has_semantic,
                                egui::Button::new(
                                    egui::RichText::new(tr("+ Save Adaptive")).size(9.5),
                                )
                                .small(),
                            )
                            .on_hover_text(
                                tr("Save this photo's semantic AI masks as a reusable Adaptive Portrait preset"),
                            )
                            .clicked()
                        {
                            state.show_save_adaptive_form = !state.show_save_adaptive_form;
                        }
                    });
                });

                if state.show_save_adaptive_form {
                    ui.horizontal(|ui| {
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut state.new_adaptive_preset_name)
                                .hint_text(tr("Adaptive preset name..."))
                                .desired_width((ui.available_width() - 62.0).max(80.0)),
                        );
                        let enter = resp.lost_focus()
                            && ui.ctx().input(|i| i.key_pressed(egui::Key::Enter));
                        let trimmed = state.new_adaptive_preset_name.trim().to_owned();
                        if ui
                            .add_enabled(!trimmed.is_empty(), egui::Button::new(tr("Save")).small())
                            .clicked()
                            || (enter && !trimmed.is_empty())
                        {
                            out.save_user_adaptive_preset = Some(trimmed);
                            state.new_adaptive_preset_name.clear();
                            state.show_save_adaptive_form = false;
                        }
                    });
                }

                let retouch_catalog = rawr_core::builtin_auto_retouch_presets();
                ui.add_enabled_ui(!ai_busy, |ui| {
                    ui.spacing_mut().button_padding = Vec2::new(5.0, 2.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            egui::RichText::new(tr("Suites:"))
                                .size(9.5)
                                .strong()
                                .color(theme::TEXT_MUTED),
                        );
                        for preset in retouch_catalog
                            .iter()
                            .filter(|p| p.kind == rawr_core::AutoRetouchKind::AdaptivePortraitSuite)
                        {
                            let btn = egui::Button::new(
                                egui::RichText::new(tr(preset.short_label))
                                    .size(9.5)
                                    .color(Color32::WHITE),
                            )
                            .small()
                            .fill(theme::ACCENT_INDIGO.gamma_multiply(0.82));
                            if ui
                                .add(btn)
                                .on_hover_text(format!("{}\n{}", tr(preset.name), tr(preset.description)))
                                .clicked()
                            {
                                out.apply_auto_retouch = Some(preset.id.to_owned());
                            }
                        }
                    });

                    ui.add_enabled_ui(!at_limit, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                egui::RichText::new(tr("Quick:"))
                                    .size(9.5)
                                    .strong()
                                    .color(theme::TEXT_MUTED),
                            );
                            for preset in retouch_catalog
                                .iter()
                                .filter(|p| p.kind == rawr_core::AutoRetouchKind::SingleFeature)
                            {
                                if ui
                                    .add(
                                        egui::Button::new(
                                            egui::RichText::new(tr(preset.short_label)).size(9.5),
                                        )
                                        .small(),
                                    )
                                    .on_hover_text(format!(
                                        "{}\n{}",
                                        tr(preset.name), tr(preset.description)
                                    ))
                                    .clicked()
                                {
                                    out.apply_auto_retouch = Some(preset.id.to_owned());
                                }
                            }
                        });
                    });

                    if !state.user_adaptive_presets.is_empty() {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                egui::RichText::new(tr("Custom:"))
                                    .size(9.5)
                                    .strong()
                                    .color(theme::TEXT_MUTED),
                            );
                            for up in &state.user_adaptive_presets {
                                if ui
                                    .add(
                                        egui::Button::new(egui::RichText::new(&up.name).size(9.5))
                                            .small(),
                                    )
                                    .on_hover_text(tr_format!("Apply custom adaptive preset ({0} semantic mask layers)", up.layers.len()))
                                    .clicked()
                                {
                                    out.apply_user_adaptive_preset = Some(up.id.clone());
                                }
                                if ui
                                    .add(egui::Button::new(egui::RichText::new("x").size(9.0)).small())
                                    .on_hover_text(tr_format!("Delete \"{0}\"", up.name))
                                    .clicked()
                                {
                                    out.delete_user_adaptive_preset = Some(up.id.clone());
                                }
                            }
                        });
                    }
                });
            });
    });
    if let Some(status) = &state.ai_busy_label {
        ui.horizontal(|ui| {
            ui.spinner();
            ui.label(
                egui::RichText::new(status)
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            );
        });
    }
    state.ensure_model_status_cache();
    let installed_count = state.model_status_cache.ready_capability_count;
    let drawer_title = if state.active_download.is_some() {
        tr("ONNX Models (Downloading...)").to_owned()
    } else if installed_count > 0 {
        tr_format!(
            "ONNX Models ({0}/{1} Ready)",
            installed_count,
            AiModelKind::ALL.len()
        )
    } else {
        tr("ONNX Models").to_owned()
    };
    let mut header = egui::CollapsingHeader::new(
        egui::RichText::new(drawer_title)
            .size(10.5)
            .color(theme::TEXT_MUTED),
    )
    .id_salt("rawr_onnx_models_drawer")
    .default_open(false);
    if state.open_onnx_drawer_once {
        header = header.open(Some(true));
        state.open_onnx_drawer_once = false;
    }
    header.show_unindented(ui, |ui| {
        ui.spacing_mut().item_spacing.y = 2.0;
        // Segmented tier toggle: Standard (Compact) | NVIDIA CUDA (HQ / FP16) + compact Refresh
        egui::Frame::new()
            .fill(theme::BG_CANVAS)
            .corner_radius(CornerRadius::same(6))
            .inner_margin(egui::Margin::same(2))
            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
            .show(ui, |ui| {
                let total_w = ui.available_width();
                let gap = 3.0;
                let refresh_w = 42.0;
                let tier_total_w = (total_w - refresh_w - gap * 2.0).max(120.0);
                let left_w = (tier_total_w * 0.44).max(60.0);
                let right_w = (tier_total_w - left_w).max(60.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = gap;
                    ui.spacing_mut().button_padding = Vec2::new(4.0, 2.0);
                    for (tier, btn_w) in [
                        (ModelTier::Standard, left_w),
                        (ModelTier::NvidiaCuda, right_w),
                    ] {
                        let selected = state.model_manager.preferred_tier == tier;
                        let btn = egui::Button::new(
                            egui::RichText::new(tr(tier.label()))
                                .size(10.0)
                                .color(if selected {
                                    Color32::WHITE
                                } else {
                                    theme::TEXT_MUTED
                                }),
                        )
                        .corner_radius(CornerRadius::same(4))
                        .fill(if selected {
                            theme::ACCENT_INDIGO
                        } else {
                            Color32::TRANSPARENT
                        })
                        .stroke(Stroke::NONE);
                        if ui
                            .add_sized([btn_w, 20.0], btn)
                            .on_hover_ui(|ui| {
                                ui.label(model_tier_description(tier));
                            })
                            .clicked()
                        {
                            state.model_manager.preferred_tier = tier;
                        }
                    }
                    if ui
                        .add_sized(
                            [refresh_w, 20.0],
                            egui::Button::new(
                                egui::RichText::new(tr("Scan"))
                                    .size(9.5)
                                    .color(theme::TEXT_MUTED),
                            )
                            .corner_radius(CornerRadius::same(4))
                            .fill(Color32::TRANSPARENT)
                            .stroke(Stroke::NONE),
                        )
                        .on_hover_text(tr("Rescan local models directory on disk"))
                        .clicked()
                    {
                        state.invalidate_model_status_cache();
                        state.ensure_model_status_cache();
                    }
                });
            });

        if state.is_nvidia_gpu {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                let (dot_rect, _) =
                    ui.allocate_exact_size(egui::vec2(6.0, 12.0), egui::Sense::hover());
                ui.painter().circle_filled(
                    dot_rect.center(),
                    3.0,
                    Color32::from_rgb(134, 239, 172),
                );
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(tr("NVIDIA GPU detected - HQ / FP16 tier ready"))
                            .size(9.5)
                            .color(Color32::from_rgb(134, 239, 172)),
                    )
                    .truncate(),
                );
            });
        }

        let active_tier = state.model_manager.preferred_tier;
        let onnx_enabled = ModelManager::onnx_feature_enabled();
        let active_dl = state.active_download;
        let missing_mask_specs: Vec<_> = ModelManager::catalog_for_tier(active_tier)
            .into_iter()
            .filter(|spec| {
                !matches!(
                    spec.kind,
                    AiModelKind::NeuralDenoise
                        | AiModelKind::SuperResolution
                        | AiModelKind::ObjectRemove
                ) && !state.cached_is_installed_for_tier(spec.kind, active_tier)
            })
            .collect();
        if !missing_mask_specs.is_empty() {
            let missing_count = missing_mask_specs.len();
            let missing_mb: u32 = missing_mask_specs.iter().map(|s| s.approx_size_mb).sum();
            let can_dl_all = active_dl.is_none();
            let dl_all_btn = egui::Button::new(
                egui::RichText::new(tr_format!("Download All Mask Models ({0} missing, ~{1} MB)", missing_count, missing_mb))
                .size(10.0)
                .color(if can_dl_all {
                    Color32::WHITE
                } else {
                    theme::TEXT_MUTED
                }),
            )
            .corner_radius(CornerRadius::same(4))
            .fill(if can_dl_all {
                theme::ACCENT_INDIGO
            } else {
                theme::BG_CONTROL
            });
            let hover_names: Vec<&str> =
                missing_mask_specs.iter().map(|s| s.name.as_str()).collect();
            if ui
                .add_enabled_ui(can_dl_all, |ui| {
                    ui.add_sized([ui.available_width(), 20.0], dl_all_btn)
                })
                .inner
                .on_hover_text(tr_format!("Download all missing AI mask models for {0} tier:\n{1}", tr(active_tier.label()), hover_names.join("\n")))
                .clicked()
            {
                out.download_all_mask_models = Some(active_tier);
            }
        }
        let mut invalidate_after_list = false;
        egui::ScrollArea::vertical()
            .id_salt("rawr_onnx_models_list_scroll")
            .max_height(260.0)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                for spec in ModelManager::catalog_for_tier(active_tier) {
                    let installed = state.cached_is_installed_for_tier(spec.kind, active_tier);
                    let other_installed = !installed
                        && state.cached_is_installed_for_tier(spec.kind, active_tier.other());
                    let installed_size =
                        state.cached_installed_size_for_tier(spec.kind, active_tier);
                    let size_label = match installed_size {
                        Some(bytes) => format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0)),
                        None => format!("~{} MB", spec.approx_size_mb),
                    };
                    let this_dl =
                        active_dl.filter(|dl| dl.kind == spec.kind && dl.tier == active_tier);

                    ui.push_id(("onnx_model_card", active_tier as u8, spec.kind as u8), |ui| {
                        egui::Frame::new()
                            .fill(theme::BG_SURFACE)
                            .corner_radius(CornerRadius::same(5))
                            .inner_margin(egui::Margin::symmetric(6, 1))
                            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                            .show(ui, |ui| {
                                ui.spacing_mut().item_spacing.y = 1.0;
                                ui.spacing_mut().button_padding.y = 1.0;
                                // Row 1: Model name + ONNX status badge
                                ui.horizontal(|ui| {
                                    ui.add_sized(
                                        [(ui.available_width() - 124.0).max(64.0), 14.0],
                                        egui::Label::new(
                                            egui::RichText::new(&spec.name).strong().size(10.5),
                                        )
                                        .truncate(),
                                    )
                                    .on_hover_text(format!(
                                        "{}\n{}",
                                        spec.filename, tr(&spec.description)
                                    ));
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            let (label, bg, fg) = if installed && onnx_enabled {
                                                (
                                                    tr("ONNX GPU Ready"),
                                                    Color32::from_rgb(24, 96, 52),
                                                    Color32::from_rgb(134, 239, 172),
                                                )
                                            } else if installed {
                                                (
                                                    tr("Installed"),
                                                    Color32::from_rgb(24, 96, 52),
                                                    Color32::from_rgb(134, 239, 172),
                                                )
                                            } else if other_installed {
                                                let fallback_lbl = match active_tier.other() {
                                                    ModelTier::Standard => tr("Standard Ready"),
                                                    ModelTier::NvidiaCuda => tr("CUDA HQ Ready"),
                                                };
                                                (
                                                    fallback_lbl,
                                                    theme::ACCENT_INDIGO.gamma_multiply(0.28),
                                                    Color32::from_rgb(199, 210, 254),
                                                )
                                            } else {
                                                (
                                                    tr("Built-in Fallback"),
                                                    theme::BG_CONTROL,
                                                    theme::TEXT_MUTED,
                                                )
                                            };
                                            draw_inline_pill(ui, label, bg, fg);
                                        },
                                    );
                                });

                                // Row 2: Live download progress bar, or compact License/Size + actions on one row
                                if let Some(dl) = this_dl {
                                    let dl_mb = dl.bytes_downloaded as f64 / (1024.0 * 1024.0);
                                    let (frac, bar_text) = match dl.total_bytes.filter(|&t| t > 0) {
                                        Some(total) => {
                                            let total_mb = total as f64 / (1024.0 * 1024.0);
                                            (
                                                (dl.bytes_downloaded as f32 / total as f32)
                                                    .clamp(0.0, 1.0),
                                                format!("{dl_mb:.1} / {total_mb:.1} MB"),
                                            )
                                        }
                                        None => {
                                            let approx = (spec.approx_size_mb as f64).max(1.0);
                                            (
                                                ((dl_mb / approx) as f32).clamp(0.0, 0.99),
                                                format!("{dl_mb:.1} MB"),
                                            )
                                        }
                                    };
                                    ui.horizontal(|ui| {
                                        ui.add(
                                            egui::ProgressBar::new(frac)
                                                .text(bar_text)
                                                .desired_width(
                                                    (ui.available_width() - 62.0).max(80.0),
                                                )
                                                .desired_height(16.0),
                                        );
                                        if ui.add(egui::Button::new(tr("Cancel")).small()).clicked() {
                                            out.cancel_ai_download = true;
                                        }
                                    });
                                } else {
                                    ui.horizontal(|ui| {
                                        let meta_w = (ui.available_width() - 134.0).max(52.0);
                                        ui.add_sized(
                                            [meta_w, 16.0],
                                            egui::Label::new(
                                                egui::RichText::new(format!(
                                                    "{} | {}",
                                                    spec.license, size_label
                                                ))
                                                .size(9.5)
                                                .color(theme::TEXT_MUTED),
                                            )
                                            .truncate(),
                                        );
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                ui.spacing_mut().item_spacing.x = 3.0;
                                                if installed {
                                                    let can_edit = active_dl.is_none();
                                                    if ui
                                                        .add_enabled(
                                                            can_edit,
                                                            egui::Button::new(
                                                                egui::RichText::new(tr("Delete"))
                                                                    .size(9.5),
                                                            )
                                                            .small(),
                                                        )
                                                        .on_hover_text(
                                                            tr("Delete local .onnx weights and revert to fallback"),
                                                        )
                                                        .clicked()
                                                    {
                                                        out.delete_ai_model =
                                                            Some((spec.kind, active_tier));
                                                        invalidate_after_list = true;
                                                    }
                                                    if ui
                                                        .add_enabled(
                                                            can_edit,
                                                            egui::Button::new(
                                                                egui::RichText::new(tr("Replace..."))
                                                                    .size(9.5),
                                                            )
                                                            .small(),
                                                        )
                                                        .on_hover_text(
                                                            tr("Replace with a local .onnx weight file"),
                                                        )
                                                        .clicked()
                                                    {
                                                        out.import_ai_model =
                                                            Some((spec.kind, active_tier));
                                                        invalidate_after_list = true;
                                                    }
                                                } else {
                                                    let can_dl = active_dl.is_none();
                                                    if ui
                                                        .add_enabled(
                                                            can_dl,
                                                            egui::Button::new(
                                                                egui::RichText::new(tr("Import..."))
                                                                    .size(9.5),
                                                            )
                                                            .small(),
                                                        )
                                                        .on_hover_text(
                                                            tr("Import an existing local .onnx model file"),
                                                        )
                                                        .clicked()
                                                    {
                                                        out.import_ai_model =
                                                            Some((spec.kind, active_tier));
                                                        invalidate_after_list = true;
                                                    }
                                                    let dl_btn = egui::Button::new(
                                                        egui::RichText::new(tr("Download"))
                                                            .size(9.5)
                                                            .color(if can_dl {
                                                                Color32::WHITE
                                                            } else {
                                                                theme::TEXT_MUTED
                                                            }),
                                                    )
                                                    .small()
                                                    .fill(if can_dl {
                                                        theme::ACCENT_INDIGO
                                                    } else {
                                                        theme::BG_CONTROL
                                                    });
                                                    if ui
                                                        .add_enabled(can_dl, dl_btn)
                                                        .on_hover_text(tr_format!("Download {0} (~{1} MB) from Hugging Face", spec.name, spec.approx_size_mb))
                                                        .clicked()
                                                    {
                                                        out.download_ai_model =
                                                            Some((spec.kind, active_tier));
                                                    }
                                                }
                                            },
                                        );
                                    });
                                }
                            });
                    });
                }

                // Optional Generative Fill packs (Default ONNX + Optional HQ FLUX.1 Fill GGUF)
                ui.add_space(4.0);
                let host_profile = HostHardwareSpec::detect().generative_fill_profile();
                ui.label(
                    egui::RichText::new(tr("Generative Fill (Compose · Optional Downloads)"))
                        .strong()
                        .size(10.0)
                        .color(theme::TEXT_MUTED),
                );
                ui.label(
                    egui::RichText::new(&host_profile.summary)
                        .size(9.5)
                        .color(Color32::from_rgb(199, 210, 254)),
                );
                for gf_spec in ModelManager::generative_fill_catalog() {
                    let installed = state.cached_is_gen_fill_installed(gf_spec.id);
                    let size_label = state
                        .cached_gen_fill_size_bytes(gf_spec.id)
                        .map(|b| format!("{:.2} GB", b as f64 / (1024.0 * 1024.0 * 1024.0)))
                        .unwrap_or_else(|| {
                            format!("~{:.1} GB", gf_spec.approx_size_mb as f64 / 1024.0)
                        });
                    ui.push_id(("gen_fill_model", gf_spec.id), |ui| {
                        egui::Frame::new()
                            .fill(theme::BG_CANVAS)
                            .corner_radius(CornerRadius::same(4))
                            .inner_margin(egui::Margin::symmetric(6, 5))
                            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                            .show(ui, |ui| {
                                ui.spacing_mut().item_spacing.y = 3.0;
                                ui.horizontal(|ui| {
                                    ui.add_sized(
                                        [(ui.available_width() - 96.0).max(64.0), 14.0],
                                        egui::Label::new(
                                            egui::RichText::new(&gf_spec.name).strong().size(10.0),
                                        )
                                        .truncate(),
                                    )
                                    .on_hover_text(tr(&gf_spec.description));
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            let (lbl, bg, fg) = if installed {
                                                (
                                                    tr("Installed"),
                                                    Color32::from_rgb(24, 96, 52),
                                                    Color32::from_rgb(134, 239, 172),
                                                )
                                            } else if gf_spec.id == host_profile.recommended_model {
                                                (
                                                    tr("Recommended"),
                                                    theme::ACCENT_INDIGO.gamma_multiply(0.32),
                                                    Color32::from_rgb(199, 210, 254),
                                                )
                                            } else if gf_spec.id
                                                == GenerativeFillModelId::OnnxRealisticVisionV51
                                            {
                                                (
                                                    tr("Default Opt-in"),
                                                    theme::ACCENT_INDIGO.gamma_multiply(0.24),
                                                    Color32::from_rgb(199, 210, 254),
                                                )
                                            } else if !host_profile.hq_supported {
                                                (
                                                    tr("Needs 8+ GB VRAM"),
                                                    theme::BG_CONTROL,
                                                    theme::TEXT_MUTED,
                                                )
                                            } else if host_profile.hq_offload_to_cpu {
                                                (
                                                    tr("Optional · Low-VRAM"),
                                                    theme::BG_CONTROL,
                                                    theme::TEXT_MUTED,
                                                )
                                            } else {
                                                (
                                                    tr("Optional HQ"),
                                                    theme::BG_CONTROL,
                                                    theme::TEXT_MUTED,
                                                )
                                            };
                                            draw_inline_pill(ui, lbl, bg, fg);
                                        },
                                    );
                                });
                                ui.horizontal(|ui| {
                                    let meta_w = (ui.available_width() - 88.0).max(52.0);
                                    ui.add_sized(
                                        [meta_w, 16.0],
                                        egui::Label::new(
                                            egui::RichText::new(format!(
                                                "{} | {}",
                                                gf_spec.license, size_label
                                            ))
                                            .size(9.5)
                                            .color(theme::TEXT_MUTED),
                                        )
                                        .truncate(),
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            let can_act = active_dl.is_none();
                                            if installed {
                                                if ui
                                                    .add_enabled(
                                                        can_act,
                                                        egui::Button::new(
                                                            egui::RichText::new(tr("Delete"))
                                                                .size(9.5),
                                                        )
                                                        .small(),
                                                    )
                                                    .clicked()
                                                {
                                                    out.delete_gen_fill_model = Some(gf_spec.id);
                                                    invalidate_after_list = true;
                                                }
                                            } else {
                                                let dl_btn = egui::Button::new(
                                                    egui::RichText::new(tr("Download"))
                                                        .size(9.5)
                                                        .color(if can_act {
                                                            Color32::WHITE
                                                        } else {
                                                            theme::TEXT_MUTED
                                                        }),
                                                )
                                                .small()
                                                .fill(if can_act {
                                                    theme::ACCENT_INDIGO
                                                } else {
                                                    theme::BG_CONTROL
                                                });
                                                if ui
                                                    .add_enabled(can_act, dl_btn)
                                                    .on_hover_text(tr(&gf_spec.description))
                                                    .clicked()
                                                {
                                                    out.download_gen_fill_model = Some(gf_spec.id);
                                                }
                                            }
                                        },
                                    );
                                });
                            });
                    });
                }
            });
        if invalidate_after_list {
            state.invalidate_model_status_cache();
        }
    });

    // Create New Mask buttons
    widgets::section_header(ui, tr("Create New Mask"));
    ui.add_enabled_ui(!at_limit, |ui| {
        ui.horizontal_wrapped(|ui| {
            for (label, kind) in [
                (tr("+ Linear"), NewMask::Linear),
                (tr("+ Radial"), NewMask::Radial),
                (tr("+ Brush"), NewMask::Brush),
                (tr("+ Luma Range"), NewMask::Luma),
                (tr("+ Color Range"), NewMask::Color),
            ] {
                if ui.add(egui::Button::new(label).small()).clicked() {
                    create_mask(kind, state, recipe, overlays, active_tool, out);
                }
            }
        });
    });

    if at_limit {
        ui.label(
            egui::RichText::new(tr_format!(
                "Maximum of {0} GPU masks reached.",
                MAX_LOCAL_MASKS
            ))
            .size(10.5)
            .color(theme::TEXT_MUTED),
        );
    }

    // Show Mask Overlay (O) toggle
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        let mut show_ov = overlays.selected_mask_overlay.is_some();
        if ui
            .checkbox(&mut show_ov, tr("Show Mask Overlay (O)"))
            .changed()
        {
            overlays.selected_mask_overlay = if show_ov {
                state
                    .selected_mask
                    .or((!recipe.masks.is_empty()).then_some(0))
            } else {
                None
            };
            out.overlays_changed = true;
        }
        if !matches!(*active_tool, ActiveCanvasTool::PanZoom) {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.add(egui::Button::new(tr("Done Tool")).small()).clicked() {
                    *active_tool = ActiveCanvasTool::PanZoom;
                }
            });
        }
    });

    if recipe.masks.is_empty() {
        ui.add_space(10.0);
        ui.label(
            egui::RichText::new(
                tr("No local masks yet. Create a Linear, Radial, Brush, Luma, or Color Range mask above."),
            )
            .size(11.5)
            .color(theme::TEXT_MUTED),
        );
        return;
    }

    // Live post-apply Amount slider when an Adaptive Portrait Suite is active
    let has_adaptive_suite = recipe
        .masks
        .iter()
        .any(|m| m.auto_group.as_deref() == Some(rawr_core::ADAPTIVE_PORTRAIT_GROUP));
    if has_adaptive_suite {
        ui.add_space(4.0);
        let mut amt_pct = state.suite_amount * 100.0;
        let r_suite = widgets::darkroom_slider(
            ui,
            tr("Suite Amount"),
            &mut amt_pct,
            0.0..=200.0,
            100.0,
            0,
            "%",
            TrackStyle::Neutral,
        );
        if r_suite.changed {
            state.suite_amount = (amt_pct * 0.01).clamp(0.0, 2.0);
            out.suite_amount_changed = true;
        }
        if r_suite.committed {
            out.suite_amount_committed = true;
        }
    }

    // Mask Layer List
    widgets::section_header(ui, tr("Masks"));
    let mut delete_mask_idx: Option<usize> = None;

    for idx in 0..recipe.masks.len() {
        let is_selected = state.selected_mask == Some(idx);
        let frame_fill = if is_selected {
            theme::ACCENT_INDIGO.gamma_multiply(0.22)
        } else {
            theme::BG_CANVAS
        };
        let frame_stroke = if is_selected {
            theme::ACCENT_INDIGO
        } else {
            theme::BORDER_HAIRLINE
        };

        egui::Frame::new()
            .fill(frame_fill)
            .corner_radius(CornerRadius::same(5))
            .inner_margin(egui::Margin::symmetric(6, 4))
            .stroke(Stroke::new(1.0, frame_stroke))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui.checkbox(&mut recipe.masks[idx].enabled, "").changed() {
                        out.changed = true;
                        out.committed = true;
                    }

                    let title = if recipe.masks[idx].ai_stale {
                        tr_format!(
                            "{0} ({1}) [Update]",
                            recipe.masks[idx].name,
                            recipe.masks[idx].sub_masks.len()
                        )
                    } else {
                        format!(
                            "{} ({})",
                            recipe.masks[idx].name,
                            recipe.masks[idx].sub_masks.len()
                        )
                    };
                    if ui.selectable_label(is_selected, title).clicked() {
                        *active_tool = ActiveCanvasTool::PanZoom;
                        state.selected_mask = Some(idx);
                        if overlays.selected_mask_overlay.is_some() {
                            overlays.selected_mask_overlay = Some(idx);
                            out.overlays_changed = true;
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(egui::Button::new("x").small())
                            .on_hover_text(tr("Delete mask"))
                            .clicked()
                        {
                            delete_mask_idx = Some(idx);
                        }
                        if ui
                            .selectable_label(recipe.masks[idx].inverted, tr("Inv"))
                            .on_hover_text(tr("Invert mask"))
                            .clicked()
                        {
                            recipe.masks[idx].inverted = !recipe.masks[idx].inverted;
                            out.changed = true;
                            out.committed = true;
                        }
                    });
                });
            });
    }

    if let Some(del_idx) = delete_mask_idx {
        recipe.masks.remove(del_idx);
        if recipe.masks.is_empty() {
            state.selected_mask = None;
            overlays.selected_mask_overlay = None;
        } else {
            let next = del_idx.min(recipe.masks.len() - 1);
            state.selected_mask = Some(next);
            if overlays.selected_mask_overlay.is_some() {
                overlays.selected_mask_overlay = Some(next);
            }
        }
        if matches!(
            *active_tool,
            ActiveCanvasTool::MaskLinear(_)
                | ActiveCanvasTool::MaskRadial(_)
                | ActiveCanvasTool::MaskBrush { .. }
        ) {
            *active_tool = ActiveCanvasTool::PanZoom;
        }
        out.changed = true;
        out.committed = true;
        out.overlays_changed = true;
    }

    // Selected Mask Details
    let Some(sel_idx) = state.selected_mask else {
        return;
    };
    if sel_idx >= recipe.masks.len() {
        return;
    }

    let mask = &mut recipe.masks[sel_idx];

    ui.add_space(6.0);
    let mut opacity_pct = mask.opacity * 100.0;
    let r = widgets::darkroom_slider(
        ui,
        tr("Mask Opacity"),
        &mut opacity_pct,
        0.0..=100.0,
        100.0,
        0,
        "%",
        TrackStyle::Neutral,
    );
    if r.changed {
        mask.opacity = (opacity_pct * 0.01).clamp(0.0, 1.0);
    }
    out.apply_slider(r);

    // Sub-Masks list & composition
    widgets::section_header(ui, tr("Components"));
    ui.horizontal_wrapped(|ui| {
        if ui.add(egui::Button::new(tr("+ Lin")).small()).clicked() {
            state.active_submask = mask.sub_masks.len();
            mask.sub_masks.push(SubMask::LinearGradient {
                start: [0.5, 0.1],
                end: [0.5, 0.6],
                op: MaskCombineOp::Add,
            });
            *active_tool = ActiveCanvasTool::MaskLinear(sel_idx);
            out.changed = true;
            out.committed = true;
        }
        if ui.add(egui::Button::new(tr("+ Rad")).small()).clicked() {
            state.active_submask = mask.sub_masks.len();
            mask.sub_masks.push(SubMask::RadialGradient {
                center: [0.5, 0.5],
                radius: [0.22, 0.22],
                angle_rad: 0.0,
                feather: 0.5,
                invert_inner: false,
                op: MaskCombineOp::Add,
            });
            *active_tool = ActiveCanvasTool::MaskRadial(sel_idx);
            out.changed = true;
            out.committed = true;
        }
        if ui.add(egui::Button::new(tr("+ Brush")).small()).clicked() {
            state.active_submask = mask.sub_masks.len();
            mask.sub_masks.push(SubMask::Brush {
                dabs: Vec::new(),
                auto_mask: false,
                op: MaskCombineOp::Add,
            });
            *active_tool = ActiveCanvasTool::MaskBrush {
                mask_idx: sel_idx,
                radius: state.brush_radius,
                feather: state.brush_feather,
                flow: state.brush_flow,
            };
            out.changed = true;
            out.committed = true;
        }
        if ui.add(egui::Button::new(tr("+ Luma")).small()).clicked() {
            state.active_submask = mask.sub_masks.len();
            *active_tool = ActiveCanvasTool::PanZoom;
            mask.sub_masks.push(SubMask::LuminanceRange {
                min_luma: 0.3,
                max_luma: 0.85,
                feather: 0.15,
                op: MaskCombineOp::Intersect,
            });
            out.changed = true;
            out.committed = true;
        }
        if ui.add(egui::Button::new(tr("+ Color")).small()).clicked() {
            state.active_submask = mask.sub_masks.len();
            *active_tool = ActiveCanvasTool::PanZoom;
            mask.sub_masks.push(SubMask::ColorRange {
                target_lab: [0.6, 0.05, 0.05],
                tolerance: 0.18,
                feather: 0.10,
                op: MaskCombineOp::Intersect,
            });
            out.changed = true;
            out.committed = true;
        }
    });

    ui.add_space(4.0);
    let mut delete_sub_idx: Option<usize> = None;
    let mut toggle_inv_sub_idx: Option<usize> = None;

    for (sub_i, sub) in mask.sub_masks.iter_mut().enumerate() {
        let sub_inverted = mask.sub_mask_inverted.get(sub_i).copied().unwrap_or(false);
        ui.push_id(("submask", sel_idx, sub_i), |ui| {
            egui::Frame::new()
                .fill(theme::BG_SURFACE)
                .corner_radius(CornerRadius::same(5))
                .inner_margin(egui::Margin::same(6))
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                .show(ui, |ui| {
                    // Header: type label + Add / Subtract / Intersect + Inv + Delete
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(sub.label())
                                .strong()
                                .size(11.0)
                                .color(theme::TEXT_PRIMARY),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add(egui::Button::new("x").small()).clicked() {
                                delete_sub_idx = Some(sub_i);
                            }
                            let inv_btn = egui::Button::new(
                                egui::RichText::new(tr("Inv"))
                                    .size(10.0)
                                    .color(if sub_inverted {
                                        Color32::WHITE
                                    } else {
                                        theme::TEXT_MUTED
                                    }),
                            )
                            .fill(if sub_inverted {
                                theme::ACCENT_INDIGO
                            } else {
                                theme::BG_CONTROL
                            })
                            .small();
                            if ui
                                .add(inv_btn)
                                .on_hover_text(tr("Invert this sub-mask component"))
                                .clicked()
                            {
                                toggle_inv_sub_idx = Some(sub_i);
                            }
                            let cur_op = sub.op();
                            for op in [
                                MaskCombineOp::Intersect,
                                MaskCombineOp::Subtract,
                                MaskCombineOp::Add,
                            ] {
                                let short = match op {
                                    MaskCombineOp::Add => tr("Add"),
                                    MaskCombineOp::Subtract => tr("Sub"),
                                    MaskCombineOp::Intersect => tr("Int"),
                                };
                                if ui
                                    .selectable_label(cur_op == op, short)
                                    .on_hover_text(tr(op.label()))
                                    .clicked()
                                    && cur_op != op
                                {
                                    set_submask_op(sub, op);
                                    out.changed = true;
                                    out.committed = true;
                                }
                            }
                        });
                    });

                    // Component-specific interactive controls
                    match sub {
                        SubMask::LinearGradient { start, end, .. } => {
                            ui.horizontal(|ui| {
                                let active = state.active_submask == sub_i && *active_tool == ActiveCanvasTool::MaskLinear(sel_idx);
                                if ui.selectable_label(active, tr("Drag on Canvas")).clicked() {
                                    state.active_submask = sub_i;
                                    *active_tool = if active {
                                        ActiveCanvasTool::PanZoom
                                    } else {
                                        ActiveCanvasTool::MaskLinear(sel_idx)
                                    };
                                }
                                if ui.add(egui::Button::new(tr("Flip")).small()).clicked() {
                                    std::mem::swap(start, end);
                                    out.changed = true;
                                    out.committed = true;
                                }
                            });
                        }
                        SubMask::RadialGradient {
                            feather,
                            invert_inner,
                            ..
                        } => {
                            ui.horizontal(|ui| {
                                let active = state.active_submask == sub_i && *active_tool == ActiveCanvasTool::MaskRadial(sel_idx);
                                if ui.selectable_label(active, tr("Edit on Canvas")).clicked() {
                                    state.active_submask = sub_i;
                                    *active_tool = if active {
                                        ActiveCanvasTool::PanZoom
                                    } else {
                                        ActiveCanvasTool::MaskRadial(sel_idx)
                                    };
                                }
                                if ui.checkbox(invert_inner, tr("Invert Inner")).changed() {
                                    out.changed = true;
                                    out.committed = true;
                                }
                            });
                            let mut f_pct = *feather * 100.0;
                            let r = widgets::darkroom_slider(
                                ui,
                                tr("Feather"),
                                &mut f_pct,
                                0.0..=100.0,
                                50.0,
                                0,
                                "%",
                                TrackStyle::Neutral,
                            );
                            if r.changed {
                                *feather = (f_pct * 0.01).clamp(0.0, 1.0);
                            }
                            out.apply_slider(r);
                        }
                        SubMask::Brush {
                            dabs, auto_mask, ..
                        } => {
                            let is_brush_active = state.active_submask == sub_i && matches!(
                                *active_tool,
                                ActiveCanvasTool::MaskBrush { mask_idx, .. } if mask_idx == sel_idx
                            );
                            ui.horizontal(|ui| {
                                if ui
                                    .selectable_label(is_brush_active, tr("Paint Brush"))
                                    .clicked()
                                {
                                    state.active_submask = sub_i;
                                    *active_tool = if is_brush_active {
                                        ActiveCanvasTool::PanZoom
                                    } else {
                                        ActiveCanvasTool::MaskBrush {
                                            mask_idx: sel_idx,
                                            radius: state.brush_radius,
                                            feather: state.brush_feather,
                                            flow: state.brush_flow,
                                        }
                                    };
                                }
                                if ui.checkbox(auto_mask, tr("Auto Mask")).changed() {
                                    out.changed = true;
                                    out.committed = true;
                                }
                                if !dabs.is_empty()
                                    && ui.add(egui::Button::new(tr("Clear")).small()).clicked()
                                {
                                    dabs.clear();
                                    out.changed = true;
                                    out.committed = true;
                                }
                            });

                            let mut rad_pct = state.brush_radius * 100.0;
                            let rr = widgets::darkroom_slider(
                                ui,
                                tr("Brush Radius"),
                                &mut rad_pct,
                                0.5..=20.0,
                                4.0,
                                1,
                                "%",
                                TrackStyle::Neutral,
                            );
                            if rr.changed {
                                state.brush_radius = (rad_pct * 0.01).clamp(0.005, 0.25);
                            }

                            let mut feath_pct = state.brush_feather * 100.0;
                            let rf = widgets::darkroom_slider(
                                ui,
                                tr("Brush Feather"),
                                &mut feath_pct,
                                0.0..=100.0,
                                50.0,
                                0,
                                "%",
                                TrackStyle::Neutral,
                            );
                            if rf.changed {
                                state.brush_feather = (feath_pct * 0.01).clamp(0.0, 1.0);
                            }

                            let mut flow_pct = state.brush_flow * 100.0;
                            let rfl = widgets::darkroom_slider(
                                ui,
                                tr("Brush Flow"),
                                &mut flow_pct,
                                5.0..=100.0,
                                85.0,
                                0,
                                "%",
                                TrackStyle::Neutral,
                            );
                            if rfl.changed {
                                state.brush_flow = (flow_pct * 0.01).clamp(0.05, 1.0);
                            }

                            if is_brush_active && (rr.changed || rf.changed || rfl.changed) {
                                *active_tool = ActiveCanvasTool::MaskBrush {
                                    mask_idx: sel_idx,
                                    radius: state.brush_radius,
                                    feather: state.brush_feather,
                                    flow: state.brush_flow,
                                };
                            }

                            ui.label(
                                egui::RichText::new(tr_format!("{0} brush dabs", dabs.len()))
                                    .size(10.0)
                                    .color(theme::TEXT_MUTED),
                            );
                        }
                        SubMask::LuminanceRange {
                            min_luma,
                            max_luma,
                            feather,
                            ..
                        } => {
                            let r0 = widgets::darkroom_slider(
                                ui,
                                tr("Min Luma"),
                                min_luma,
                                0.0..=1.0,
                                0.35,
                                2,
                                "",
                                TrackStyle::Neutral,
                            );
                            if r0.changed && *min_luma > *max_luma {
                                *max_luma = *min_luma;
                            }
                            out.apply_slider(r0);

                            let r1 = widgets::darkroom_slider(
                                ui,
                                tr("Max Luma"),
                                max_luma,
                                0.0..=1.0,
                                0.85,
                                2,
                                "",
                                TrackStyle::Neutral,
                            );
                            if r1.changed && *max_luma < *min_luma {
                                *min_luma = *max_luma;
                            }
                            out.apply_slider(r1);

                            let r2 = widgets::darkroom_slider(
                                ui,
                                tr("Feather"),
                                feather,
                                0.0..=0.5,
                                0.15,
                                2,
                                "",
                                TrackStyle::Neutral,
                            );
                            out.apply_slider(r2);
                        }
                        SubMask::ColorRange {
                            target_lab,
                            tolerance,
                            feather,
                            ..
                        } => {
                            let swatch = oklab_to_srgb_color32(*target_lab);
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new(tr("Target Color:"))
                                        .size(10.5)
                                        .color(theme::TEXT_MUTED),
                                );
                                let (sw_rect, _) = ui.allocate_exact_size(
                                    Vec2::new(34.0, 13.0),
                                    egui::Sense::hover(),
                                );
                                ui.painter().rect(
                                    sw_rect,
                                    CornerRadius::same(3),
                                    swatch,
                                    Stroke::new(1.0, theme::BORDER_HAIRLINE),
                                    StrokeKind::Inside,
                                );
                            });

                            let r_l = widgets::darkroom_slider(
                                ui,
                                tr("Target L"),
                                &mut target_lab[0],
                                0.0..=1.0,
                                0.6,
                                2,
                                "",
                                TrackStyle::Neutral,
                            );
                            out.apply_slider(r_l);

                            let r_a = widgets::darkroom_slider(
                                ui,
                                tr("Target a (G-R)"),
                                &mut target_lab[1],
                                -0.35..=0.35,
                                0.05,
                                2,
                                "",
                                TrackStyle::Gradient(
                                    Color32::from_rgb(56, 184, 118),
                                    Color32::from_rgb(220, 74, 96),
                                ),
                            );
                            out.apply_slider(r_a);

                            let r_b = widgets::darkroom_slider(
                                ui,
                                tr("Target b (B-Y)"),
                                &mut target_lab[2],
                                -0.35..=0.35,
                                0.05,
                                2,
                                "",
                                TrackStyle::Gradient(
                                    Color32::from_rgb(66, 128, 232),
                                    Color32::from_rgb(228, 196, 58),
                                ),
                            );
                            out.apply_slider(r_b);

                            let r_tol = widgets::darkroom_slider(
                                ui,
                                tr("Tolerance"),
                                tolerance,
                                0.02..=0.60,
                                0.18,
                                2,
                                "",
                                TrackStyle::Neutral,
                            );
                            out.apply_slider(r_tol);

                            let r_f = widgets::darkroom_slider(
                                ui,
                                tr("Feather"),
                                feather,
                                0.0..=0.40,
                                0.10,
                                2,
                                "",
                                TrackStyle::Neutral,
                            );
                            out.apply_slider(r_f);
                        }
                        SubMask::Raster { width, height, .. } => {
                            ui.label(
                                egui::RichText::new(tr_format!("Semantic raster mask | {0}x{1} (GPU bilinear)", width, height))
                                .monospace()
                                .size(10.0)
                                .color(theme::TEXT_MUTED),
                            );
                        }
                    }
                });
        });
    }

    if let Some(inv_sub) = toggle_inv_sub_idx {
        mask.toggle_submask_inverted(inv_sub);
        out.changed = true;
        out.committed = true;
    }

    if let Some(del_sub) = delete_sub_idx {
        mask.remove_submask(del_sub);
        *active_tool = ActiveCanvasTool::PanZoom;
        out.changed = true;
        out.committed = true;
    }

    if mask
        .sub_masks
        .iter()
        .any(|s| matches!(s, SubMask::Raster { .. }))
    {
        ui.add_space(4.0);
        egui::Frame::new()
            .fill(theme::BG_SURFACE)
            .corner_radius(CornerRadius::same(6))
            .inner_margin(egui::Margin::same(8))
            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
            .show(ui, |ui| {
                ui.label(
                    egui::RichText::new(tr("AI MASK REFINE"))
                        .size(10.0)
                        .strong()
                        .color(theme::TEXT_MUTED),
                );
                ui.add_space(4.0);

                let mut feather_pct = mask.raster_feather * 100.0;
                let rf = widgets::darkroom_slider(
                    ui,
                    tr("Feather"),
                    &mut feather_pct,
                    0.0..=100.0,
                    0.0,
                    0,
                    "%",
                    TrackStyle::Neutral,
                );
                if rf.changed {
                    mask.raster_feather = (feather_pct * 0.01).clamp(0.0, 1.0);
                }
                out.apply_slider(rf);

                let mut expand_pct = mask.raster_expand * 100.0;
                let re = widgets::darkroom_slider(
                    ui,
                    tr("Expand"),
                    &mut expand_pct,
                    -100.0..=100.0,
                    0.0,
                    0,
                    "%",
                    TrackStyle::Neutral,
                );
                if re.changed {
                    mask.raster_expand = (expand_pct * 0.01).clamp(-1.0, 1.0);
                }
                out.apply_slider(re);
            });
    }

    // Local Adjustments for Selected Mask
    widgets::section_header(ui, tr("Local Adjustments"));
    let adj = &mut mask.adjustments;

    // Local Mask "Effect" preset dropdown
    let effects_catalog = rawr_core::builtin_local_effect_presets();
    let current_effect_name = effects_catalog
        .iter()
        .find(|e| e.adjustments == *adj)
        .map(|e| e.name)
        .unwrap_or("Custom");
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(tr("Effect:"))
                .size(10.5)
                .color(theme::TEXT_MUTED),
        );
        egui::ComboBox::from_id_salt("rawr_local_mask_effect_combo")
            .selected_text(tr(current_effect_name))
            .width((ui.available_width() - 4.0).max(110.0))
            .show_ui(ui, |ui| {
                for effect in &effects_catalog {
                    let selected = current_effect_name == effect.name;
                    if ui
                        .selectable_label(selected, tr(effect.name))
                        .on_hover_text(tr(effect.description))
                        .clicked()
                    {
                        *adj = effect.adjustments.clone();
                        out.changed = true;
                        out.committed = true;
                    }
                }
            });
    });
    ui.add_space(3.0);

    let r = widgets::darkroom_slider(
        ui,
        tr("Exposure"),
        &mut adj.exposure,
        -4.0..=4.0,
        0.0,
        2,
        " EV",
        TrackStyle::Neutral,
    );
    out.apply_slider(r);

    for (label, field, style) in [
        (tr("Contrast"), &mut adj.contrast, TrackStyle::Neutral),
        (tr("Highlights"), &mut adj.highlights, TrackStyle::Neutral),
        (tr("Shadows"), &mut adj.shadows, TrackStyle::Neutral),
        (tr("Whites"), &mut adj.whites, TrackStyle::Neutral),
        (tr("Blacks"), &mut adj.blacks, TrackStyle::Neutral),
        (
            tr("Temp"),
            &mut adj.temperature,
            TrackStyle::Gradient(
                Color32::from_rgb(56, 130, 224),
                Color32::from_rgb(235, 180, 62),
            ),
        ),
        (
            tr("Tint"),
            &mut adj.tint,
            TrackStyle::Gradient(
                Color32::from_rgb(66, 188, 108),
                Color32::from_rgb(208, 78, 184),
            ),
        ),
        (
            tr("Saturation"),
            &mut adj.saturation,
            TrackStyle::Gradient(
                Color32::from_rgb(90, 90, 96),
                Color32::from_rgb(228, 96, 112),
            ),
        ),
        (tr("Texture"), &mut adj.texture, TrackStyle::Neutral),
        (tr("Clarity"), &mut adj.clarity, TrackStyle::Neutral),
        (tr("Dehaze"), &mut adj.dehaze, TrackStyle::Neutral),
        (tr("Sharpness"), &mut adj.sharpness, TrackStyle::Neutral),
        (tr("Hue Shift"), &mut adj.hue_shift, TrackStyle::Neutral),
        (
            tr("Midtone Curve"),
            &mut adj.curve_midtone,
            TrackStyle::Neutral,
        ),
        (tr("Local Sharpen"), &mut adj.sharpen, TrackStyle::Neutral),
    ] {
        let r = widgets::darkroom_slider(ui, label, field, -100.0..=100.0, 0.0, 0, "", style);
        out.apply_slider(r);
    }

    let r_skin = widgets::darkroom_slider(
        ui,
        tr("Skin Smooth"),
        &mut adj.skin_smooth,
        0.0..=100.0,
        0.0,
        0,
        "",
        TrackStyle::Neutral,
    );
    out.apply_slider(r_skin);

    let r = widgets::darkroom_slider(
        ui,
        tr("Local Denoise"),
        &mut adj.denoise,
        0.0..=100.0,
        0.0,
        0,
        "",
        TrackStyle::Neutral,
    );
    out.apply_slider(r);

    ui.add_space(4.0);
    if ui
        .add_enabled(
            *adj != LocalAdjustments::default(),
            egui::Button::new(tr("Reset Local Adjustments")).small(),
        )
        .clicked()
    {
        *adj = LocalAdjustments::default();
        out.changed = true;
        out.committed = true;
    }
}

fn render_heal_tab(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    sidecar: &SidecarDocument,
    overlays: &mut OverlayOptions,
    active_tool: &mut ActiveCanvasTool,
    out: &mut DevelopPanelOutput,
) {
    widgets::section_header(ui, tr("Spot Removal"));

    let tool_active = matches!(*active_tool, ActiveCanvasTool::SpotHeal { .. });
    let toggle_btn = egui::Button::new(
        egui::RichText::new(if tool_active {
            tr("Active: Click Canvas to Heal / Clone")
        } else {
            tr("Activate Heal / Clone Tool")
        })
        .color(if tool_active {
            Color32::WHITE
        } else {
            theme::TEXT_PRIMARY
        }),
    )
    .fill(if tool_active {
        theme::ACCENT_INDIGO
    } else {
        theme::BG_SURFACE
    });
    ui.horizontal_wrapped(|ui| {
        if ui.add(toggle_btn).clicked() {
            *active_tool = if tool_active {
                ActiveCanvasTool::PanZoom
            } else {
                ActiveCanvasTool::SpotHeal {
                    is_heal: state.spot_is_heal,
                    radius: state.spot_radius,
                    feather: state.spot_feather,
                }
            };
        }
        if ui
            .add_enabled(
                state.ai_busy_label.is_none() && recipe.spots.len() < MAX_SPOTS,
                egui::Button::new(tr("Auto Blemishes")).small(),
            )
            .on_hover_text(
                tr("Automatically detect discrete facial blemishes inside Face Skin and place non-destructive Heal spots"),
            )
            .clicked()
        {
            out.run_auto_blemish_spots = true;
        }
    });

    ui.add_space(6.0);
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(tr("Mode:"))
                .size(11.0)
                .color(theme::TEXT_MUTED),
        );
        if ui
            .selectable_label(state.spot_is_heal, tr("Heal (Seamless)"))
            .clicked()
        {
            state.spot_is_heal = true;
        }
        if ui
            .selectable_label(!state.spot_is_heal, tr("Clone"))
            .clicked()
        {
            state.spot_is_heal = false;
        }
    });

    ui.add_space(4.0);
    let mut radius_pct = state.spot_radius * 100.0;
    let rr = widgets::darkroom_slider(
        ui,
        tr("Spot Radius"),
        &mut radius_pct,
        0.4..=12.0,
        2.5,
        1,
        "%",
        TrackStyle::Neutral,
    );
    if rr.changed {
        state.spot_radius = (radius_pct * 0.01).clamp(0.004, 0.12);
    }

    let mut feather_pct = state.spot_feather * 100.0;
    let rf = widgets::darkroom_slider(
        ui,
        tr("Feather"),
        &mut feather_pct,
        0.0..=100.0,
        35.0,
        0,
        "%",
        TrackStyle::Neutral,
    );
    if rf.changed {
        state.spot_feather = (feather_pct * 0.01).clamp(0.0, 1.0);
    }

    if matches!(*active_tool, ActiveCanvasTool::SpotHeal { .. }) {
        *active_tool = ActiveCanvasTool::SpotHeal {
            is_heal: state.spot_is_heal,
            radius: state.spot_radius,
            feather: state.spot_feather,
        };
    }

    ui.add_space(6.0);
    if ui
        .checkbox(
            &mut overlays.visualize_spots,
            tr("Visualize Sensor Spots (A)"),
        )
        .on_hover_text(tr(
            "High-contrast edge filter highlighting sensor dust specks",
        ))
        .changed()
    {
        out.overlays_changed = true;
    }

    // Placed Spots list
    widgets::section_header(ui, tr("Placed Spots"));
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(tr_format!(
                "{0} / {1} patches",
                recipe.spots.len(),
                MAX_SPOTS
            ))
            .monospace()
            .size(10.5)
            .color(theme::TEXT_MUTED),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .add_enabled(
                    !recipe.spots.is_empty(),
                    egui::Button::new(tr("Clear All")).small(),
                )
                .clicked()
            {
                recipe.spots.clear();
                out.changed = true;
                out.committed = true;
            }
        });
    });

    if recipe.spots.is_empty() {
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new(tr(
                "Activate the tool above, then click on dust spots or blemishes in the viewport.",
            ))
            .size(11.0)
            .color(theme::TEXT_MUTED),
        );
    } else {
        let mut delete_spot: Option<usize> = None;
        for (idx, spot) in recipe.spots.iter_mut().enumerate() {
            egui::Frame::new()
                .fill(theme::BG_SURFACE)
                .corner_radius(CornerRadius::same(5))
                .inner_margin(egui::Margin::symmetric(6, 4))
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(format!(
                                "#{} ({:.0}%, {:.0}%)",
                                idx + 1,
                                spot.target[0] * 100.0,
                                spot.target[1] * 100.0
                            ))
                            .monospace()
                            .size(10.5)
                            .color(theme::TEXT_PRIMARY),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add(egui::Button::new("x").small()).clicked() {
                                delete_spot = Some(idx);
                            }
                            if ui
                                .selectable_label(
                                    spot.is_heal,
                                    if spot.is_heal {
                                        tr("Heal")
                                    } else {
                                        tr("Clone")
                                    },
                                )
                                .on_hover_text(tr("Toggle Heal / Clone"))
                                .clicked()
                            {
                                spot.is_heal = !spot.is_heal;
                                out.changed = true;
                                out.committed = true;
                            }
                        });
                    });
                });
        }

        if let Some(idx) = delete_spot {
            recipe.spots.remove(idx);
            out.changed = true;
            out.committed = true;
        }
    }

    // AI Content-Aware Remove Card
    ui.add_space(8.0);
    egui::Frame::new()
        .fill(theme::BG_SURFACE)
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::same(8))
        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(tr("AI CONTENT-AWARE REMOVE"))
                    .size(10.0)
                    .strong()
                    .color(theme::TEXT_MUTED),
            );
            ui.add_space(4.0);
            let remove_active =
                matches!(*active_tool, ActiveCanvasTool::AiObjectRemoveBrush { .. });
            let remove_btn = egui::Button::new(
                egui::RichText::new(if remove_active {
                    tr("Active: Paint Object on Canvas")
                } else {
                    tr("Paint Object to Remove")
                })
                .size(11.0)
                .color(if remove_active {
                    Color32::WHITE
                } else {
                    theme::TEXT_PRIMARY
                }),
            )
            .fill(if remove_active {
                theme::ACCENT_INDIGO
            } else {
                theme::BG_CONTROL
            });
            if ui
                .add_enabled(state.ai_busy_label.is_none() || remove_active, remove_btn)
                .on_hover_text(tr(
                    "Paint over unwanted distractions, then click Remove Object on canvas",
                ))
                .clicked()
            {
                *active_tool = if remove_active {
                    ActiveCanvasTool::PanZoom
                } else {
                    ActiveCanvasTool::AiObjectRemoveBrush {
                        radius: state.remove_brush_radius,
                    }
                };
            }

            ui.add_space(4.0);
            let mut rem_rad_pct = state.remove_brush_radius * 100.0;
            let r_rem = widgets::darkroom_slider(
                ui,
                tr("Brush Size"),
                &mut rem_rad_pct,
                0.5..=15.0,
                3.5,
                1,
                "%",
                TrackStyle::Neutral,
            );
            if r_rem.changed {
                state.remove_brush_radius = (rem_rad_pct * 0.01).clamp(0.005, 0.15);
                if matches!(*active_tool, ActiveCanvasTool::AiObjectRemoveBrush { .. }) {
                    *active_tool = ActiveCanvasTool::AiObjectRemoveBrush {
                        radius: state.remove_brush_radius,
                    };
                }
            }
            ui.label(
                egui::RichText::new(tr(
                    "Paint over unwanted objects, then press Remove Object in the viewport bar.",
                ))
                .size(10.0)
                .color(theme::TEXT_MUTED),
            );
        });

    // AI Distraction Removal Card
    ui.add_space(8.0);
    egui::Frame::new()
        .fill(theme::BG_SURFACE)
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::same(8))
        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(tr("AI DISTRACTION REMOVAL"))
                    .size(10.0)
                    .strong()
                    .color(theme::TEXT_MUTED),
            );
            ui.add_space(4.0);

            let mut refl_pct = state.reflection_remove_strength * 100.0;
            let r_refl = widgets::darkroom_slider(
                ui,
                tr("Strength"),
                &mut refl_pct,
                0.0..=100.0,
                65.0,
                0,
                "%",
                TrackStyle::Neutral,
            );
            if r_refl.changed {
                state.reflection_remove_strength = (refl_pct * 0.01).clamp(0.0, 1.0);
            }

            ui.add_space(4.0);
            let busy = state.ai_busy_label.is_some();
            if ui
                .add_enabled(
                    !busy,
                    egui::Button::new(
                        egui::RichText::new(tr("Remove Reflections"))
                            .size(11.0)
                            .color(Color32::WHITE),
                    )
                    .fill(theme::ACCENT_INDIGO)
                    .min_size(Vec2::new(ui.available_width(), 24.0)),
                )
                .on_hover_text(
                    tr("Separate glass reflections & glare in linear Rec.2020 (non-destructive cached layer)"),
                )
                .clicked()
            {
                out.run_remove_reflections = Some(state.reflection_remove_strength);
            }

            ui.add_space(4.0);
            if ui
                .add_enabled(
                    !busy,
                    egui::Button::new(
                        egui::RichText::new(tr("Remove Background People"))
                            .size(11.0)
                            .color(theme::TEXT_PRIMARY),
                    )
                    .fill(theme::BG_CONTROL)
                    .min_size(Vec2::new(ui.available_width(), 24.0)),
                )
                .on_hover_text(
                    tr("Detect background bystanders (YuNet + Subject protection) and inpaint cleanly"),
                )
                .clicked()
            {
                out.run_remove_bg_people = true;
            }

            if let Some(status) = &state.ai_busy_label {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(status)
                                .size(10.5)
                                .color(theme::TEXT_MUTED),
                        )
                        .truncate(),
                    );
                });
            }
        });

    if sidecar.ai_enhance.remove_cache_file.is_some() {
        ui.add_space(6.0);
        let mut enabled = sidecar.ai_enhance.remove_enabled;
        let status_badge = if enabled {
            tr("AI Remove Layer Active")
        } else {
            tr("AI Remove Layer (Bypassed)")
        };
        let frame_stroke = if enabled {
            Stroke::new(1.0, Color32::from_rgb(34, 132, 74))
        } else {
            Stroke::new(1.0, theme::BORDER_HAIRLINE)
        };
        let label_color = if enabled {
            theme::TEXT_PRIMARY
        } else {
            theme::TEXT_MUTED
        };
        egui::Frame::new()
            .fill(theme::BG_SURFACE)
            .corner_radius(CornerRadius::same(5))
            .inner_margin(egui::Margin::symmetric(7, 5))
            .stroke(frame_stroke)
            .show(ui, |ui| {
                ui.label(
                    egui::RichText::new(status_badge)
                        .size(10.5)
                        .strong()
                        .color(label_color),
                );
                ui.add_space(3.0);
                ui.horizontal(|ui| {
                    if ui
                        .checkbox(
                            &mut enabled,
                            egui::RichText::new(tr("Enabled"))
                                .size(10.5)
                                .color(label_color),
                        )
                        .on_hover_text(tr("Toggle non-destructive cached AI Remove layer on/off"))
                        .changed()
                    {
                        out.toggle_ai_remove_layer = Some(enabled);
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    egui::RichText::new(tr("Clear"))
                                        .size(10.0)
                                        .color(theme::TEXT_MUTED),
                                )
                                .small(),
                            )
                            .on_hover_text(tr(
                                "Remove cached AI Remove layer and revert to original RAW",
                            ))
                            .clicked()
                        {
                            out.clear_ai_remove_layer = true;
                        }
                    });
                });
            });
    }

    // Red-Eye Removal Card
    ui.add_space(8.0);
    egui::Frame::new()
        .fill(theme::BG_SURFACE)
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::same(8))
        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(tr("RED-EYE REMOVAL"))
                        .size(10.0)
                        .strong()
                        .color(theme::TEXT_MUTED),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if !recipe.red_eyes.is_empty()
                        && ui.add(egui::Button::new(tr("Clear All")).small()).clicked()
                    {
                        recipe.red_eyes.clear();
                        out.changed = true;
                        out.committed = true;
                    }
                });
            });
            ui.add_space(4.0);

            let red_eye_active = matches!(*active_tool, ActiveCanvasTool::RedEye { .. });
            let red_eye_btn = egui::Button::new(
                egui::RichText::new(if red_eye_active {
                    tr("Active: Click Red Pupil")
                } else {
                    tr("Red-Eye Tool")
                })
                .size(11.0)
                .color(if red_eye_active {
                    Color32::WHITE
                } else {
                    theme::TEXT_PRIMARY
                }),
            )
            .fill(if red_eye_active {
                theme::ACCENT_INDIGO
            } else {
                theme::BG_CONTROL
            });
            if ui
                .add(red_eye_btn)
                .on_hover_text(tr(
                    "Click directly on flash red-eye pupils to desaturate and darken",
                ))
                .clicked()
            {
                *active_tool = if red_eye_active {
                    ActiveCanvasTool::PanZoom
                } else {
                    ActiveCanvasTool::RedEye {
                        radius: state.red_eye_radius,
                    }
                };
            }

            ui.add_space(4.0);
            let mut re_rad_pct = state.red_eye_radius * 100.0;
            let r_re = widgets::darkroom_slider(
                ui,
                tr("Pupil Size"),
                &mut re_rad_pct,
                0.5..=8.0,
                1.8,
                1,
                "%",
                TrackStyle::Neutral,
            );
            if r_re.changed {
                state.red_eye_radius = (re_rad_pct * 0.01).clamp(0.005, 0.08);
                if matches!(*active_tool, ActiveCanvasTool::RedEye { .. }) {
                    *active_tool = ActiveCanvasTool::RedEye {
                        radius: state.red_eye_radius,
                    };
                }
            }

            if !recipe.red_eyes.is_empty() {
                ui.add_space(4.0);
                let mut delete_re: Option<usize> = None;
                for (idx, patch) in recipe.red_eyes.iter().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(tr_format!(
                                "Eye #{0} ({1}%, {2}%)",
                                idx + 1,
                                format_args!("{:.0}", patch.center[0] * 100.0),
                                format_args!("{:.0}", patch.center[1] * 100.0)
                            ))
                            .monospace()
                            .size(10.0)
                            .color(theme::TEXT_PRIMARY),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add(egui::Button::new("x").small()).clicked() {
                                delete_re = Some(idx);
                            }
                        });
                    });
                }
                if let Some(idx) = delete_re {
                    recipe.red_eyes.remove(idx);
                    out.changed = true;
                    out.committed = true;
                }
            }
        });
}

fn validate_new_preset(name: &str, category: &str) -> Option<(String, String)> {
    let trimmed_name = name.trim();
    if trimmed_name.is_empty() {
        return None;
    }
    let trimmed_cat = category.trim();
    let final_cat = if trimmed_cat.is_empty() {
        "User Presets".to_owned()
    } else {
        trimmed_cat.to_owned()
    };
    Some((trimmed_name.to_owned(), final_cat))
}

/// Renders the Preset Amount (`0%..=200%`) slider row.
/// Returns `(changed, committed)` so both the Left Develop sidebar and Right Presets tab stay in sync.
pub(crate) fn render_preset_amount_row(
    ui: &mut Ui,
    preset_amount: &mut f32,
    has_active_preset: bool,
) -> (bool, bool) {
    let mut changed = false;
    let mut committed = false;

    egui::Frame::new()
        .fill(theme::BG_SURFACE)
        .corner_radius(CornerRadius::same(5))
        .inner_margin(egui::Margin::symmetric(7, 5))
        .stroke(Stroke::new(
            1.0,
            if has_active_preset {
                theme::ACCENT_INDIGO.gamma_multiply(0.55)
            } else {
                theme::BORDER_HAIRLINE
            },
        ))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let label_resp = ui
                    .add(
                        egui::Label::new(
                            egui::RichText::new(tr("Amount")).size(11.0).strong().color(
                                if has_active_preset {
                                    theme::TEXT_PRIMARY
                                } else {
                                    theme::TEXT_MUTED
                                },
                            ),
                        )
                        .sense(egui::Sense::click()),
                    )
                    .on_hover_text(tr(
                        "Preset strength (0%-200%). Double-click to reset to 100%.",
                    ));

                let mut pct = (*preset_amount * 100.0).clamp(0.0, 200.0);
                ui.spacing_mut().slider_width = (ui.available_width() - 56.0).max(50.0);
                let resp = ui
                    .add(
                        egui::Slider::new(&mut pct, 0.0..=200.0)
                            .fixed_decimals(0)
                            .suffix("%"),
                    )
                    .on_hover_text(tr(
                        "Scale preset intensity (0%-200%). Double-click to reset to 100%.",
                    ));

                let reset = label_resp.double_clicked() || resp.double_clicked();
                if reset {
                    if (*preset_amount - 1.0).abs() > 1e-4 {
                        *preset_amount = 1.0;
                        changed = true;
                        committed = true;
                    }
                } else if resp.changed() {
                    *preset_amount = (pct / 100.0).clamp(0.0, 2.0);
                    changed = true;
                }

                if resp.drag_stopped()
                    || (resp.lost_focus() && ui.ctx().input(|i| i.key_pressed(egui::Key::Enter)))
                {
                    *preset_amount = (pct / 100.0).clamp(0.0, 2.0);
                    committed = true;
                }
            });
        });

    (changed, committed)
}

fn render_presets_tab(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    out: &mut DevelopPanelOutput,
) {
    // Top action bar: + Save Preset..., Import..., Reset
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let save_open = state.show_save_preset_form;
        let save_toggle = egui::Button::new(
            egui::RichText::new(tr("+ Save Preset..."))
                .size(11.0)
                .color(if save_open {
                    Color32::WHITE
                } else {
                    theme::TEXT_PRIMARY
                }),
        )
        .small()
        .fill(if save_open {
            theme::ACCENT_INDIGO
        } else {
            theme::BG_SURFACE
        });
        if ui
            .add(save_toggle)
            .on_hover_text(tr(
                "Save current develop settings as a reusable user preset",
            ))
            .clicked()
        {
            state.show_save_preset_form = !state.show_save_preset_form;
            if state.new_preset_category.trim().is_empty() {
                state.new_preset_category = "User Presets".to_owned();
            }
        }

        ui.menu_button(tr("Import..."), |ui| {
            if ui
                .button(tr("Import Preset File(s) (.xmp, .lrtemplate)..."))
                .clicked()
            {
                out.import_xmp_preset = true;
                ui.close();
            }
            if ui.button(tr("Import Preset Folder / Pack...")).clicked() {
                out.import_preset_folder = true;
                ui.close();
            }
        });

        if ui
            .add_enabled(!recipe.is_neutral(), egui::Button::new(tr("Reset")).small())
            .on_hover_text(tr("Reset develop adjustments to neutral"))
            .clicked()
        {
            recipe.reset_adjustments();
            out.changed = true;
            out.committed = true;
        }
    });

    ui.add_space(5.0);
    let (amt_changed, amt_committed) = render_preset_amount_row(
        ui,
        &mut state.preset_amount,
        state.active_preset_id.is_some(),
    );
    out.preset_amount_changed |= amt_changed;
    out.preset_amount_committed |= amt_committed;

    // Inline Save Preset card
    if state.show_save_preset_form {
        ui.add_space(6.0);
        egui::Frame::new()
            .fill(theme::BG_SURFACE)
            .corner_radius(CornerRadius::same(6))
            .inner_margin(egui::Margin::same(8))
            .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO.gamma_multiply(0.65)))
            .show(ui, |ui| {
                ui.label(
                    egui::RichText::new(tr("SAVE USER PRESET"))
                        .size(10.0)
                        .strong()
                        .color(theme::TEXT_PRIMARY),
                );
                ui.add_space(4.0);

                ui.label(
                    egui::RichText::new(tr("Preset Name"))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                let name_resp = ui.add(
                    egui::TextEdit::singleline(&mut state.new_preset_name)
                        .hint_text(tr("e.g. Golden Hour Film"))
                        .desired_width(ui.available_width()),
                );

                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new(tr("Category"))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                let cat_resp = ui.add(
                    egui::TextEdit::singleline(&mut state.new_preset_category)
                        .hint_text(tr("User Presets"))
                        .desired_width(ui.available_width()),
                );

                let enter_pressed = (name_resp.lost_focus() || cat_resp.lost_focus())
                    && ui.ctx().input(|i| i.key_pressed(egui::Key::Enter));
                let can_save = !state.new_preset_name.trim().is_empty();

                ui.add_space(6.0);
                let mut do_save = false;
                ui.horizontal(|ui| {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let save_btn =
                            egui::Button::new(egui::RichText::new(tr("Save")).size(11.0).color(
                                if can_save {
                                    Color32::WHITE
                                } else {
                                    theme::TEXT_MUTED
                                },
                            ))
                            .small()
                            .fill(if can_save {
                                theme::ACCENT_INDIGO
                            } else {
                                theme::BG_CONTROL
                            });
                        if ui.add_enabled(can_save, save_btn).clicked() {
                            do_save = true;
                        }
                        if ui.add(egui::Button::new(tr("Cancel")).small()).clicked() {
                            state.new_preset_name.clear();
                            state.show_save_preset_form = false;
                        }
                    });
                });

                if (do_save || enter_pressed)
                    && let Some((name, category)) =
                        validate_new_preset(&state.new_preset_name, &state.new_preset_category)
                {
                    out.save_user_preset = Some((name, category));
                    state.new_preset_name.clear();
                    state.new_preset_category = "User Presets".to_owned();
                    state.show_save_preset_form = false;
                }
            });
    }

    ui.add_space(4.0);
    ui.label(
        egui::RichText::new(tr("Hover to preview | Click to apply"))
            .size(10.5)
            .color(theme::TEXT_MUTED),
    );

    // Adaptive: Portrait AI Retouch Presets (Right Presets tab parity)
    egui::CollapsingHeader::new(
        egui::RichText::new(tr("Adaptive: Portrait"))
            .size(11.0)
            .strong()
            .color(theme::TEXT_PRIMARY),
    )
    .id_salt("rawr_right_presets_adaptive_portrait")
    .default_open(false)
    .show_unindented(ui, |ui| {
        let ai_busy = state.ai_busy_label.is_some();
        ui.add_enabled_ui(!ai_busy, |ui| {
            for retouch in rawr_core::builtin_auto_retouch_presets() {
                if ui
                    .add(
                        egui::Button::new(
                            egui::RichText::new(tr(retouch.name))
                                .size(11.5)
                                .color(theme::TEXT_PRIMARY),
                        )
                        .min_size(Vec2::new(ui.available_width(), 24.0))
                        .fill(theme::BG_SURFACE),
                    )
                    .on_hover_text(format!("{}\n{}", tr(retouch.name), tr(retouch.description)))
                    .clicked()
                {
                    out.apply_auto_retouch = Some(retouch.id.to_owned());
                }
            }
            for up in &state.user_adaptive_presets {
                ui.horizontal(|ui| {
                    let delete_w = 24.0;
                    let btn_w = (ui.available_width() - delete_w - 4.0).max(80.0);
                    if ui
                        .add_sized(
                            [btn_w, 24.0],
                            egui::Button::new(
                                egui::RichText::new(&up.name)
                                    .size(11.5)
                                    .color(theme::TEXT_PRIMARY),
                            )
                            .fill(theme::BG_SURFACE),
                        )
                        .on_hover_text(tr_format!(
                            "Apply custom adaptive preset ({0} semantic mask layers)",
                            up.layers.len()
                        ))
                        .clicked()
                    {
                        out.apply_user_adaptive_preset = Some(up.id.clone());
                    }
                    if ui
                        .add_sized([delete_w, 24.0], egui::Button::new("x").small())
                        .on_hover_text(tr_format!("Delete \"{0}\"", up.name))
                        .clicked()
                    {
                        out.delete_user_adaptive_preset = Some(up.id.clone());
                    }
                });
            }
        });
    });

    // Collect distinct categories in deterministic insertion order
    let mut categories: Vec<String> = Vec::new();
    for preset in &state.presets {
        if !categories.iter().any(|c| c == &preset.category) {
            categories.push(preset.category.clone());
        }
    }

    for category in categories {
        widgets::section_header(ui, &category);
        for preset in &state.presets {
            if preset.category != category {
                continue;
            }
            ui.push_id(&preset.id, |ui| {
                let is_active = state.active_preset_id.as_deref() == Some(preset.id.as_str());
                let active_fill = if is_active {
                    theme::ACCENT_INDIGO.gamma_multiply(0.18)
                } else {
                    theme::BG_SURFACE
                };
                if preset.built_in {
                    let mut btn = egui::Button::new(
                        egui::RichText::new(&preset.name)
                            .size(12.0)
                            .color(theme::TEXT_PRIMARY),
                    )
                    .min_size(Vec2::new(ui.available_width(), 26.0))
                    .fill(active_fill);
                    if is_active {
                        btn = btn.stroke(Stroke::new(1.0, theme::ACCENT_INDIGO));
                    }
                    let resp = ui.add(btn);
                    if resp.hovered() {
                        state.hover_preview_preset = Some(preset.clone());
                    }
                    if resp.clicked() {
                        out.apply_preset = Some(preset.clone());
                    }
                } else {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        let delete_w = 24.0;
                        let btn_w = (ui.available_width() - delete_w - 4.0).max(80.0);
                        let mut btn = egui::Button::new(
                            egui::RichText::new(&preset.name)
                                .size(12.0)
                                .color(theme::TEXT_PRIMARY),
                        )
                        .min_size(Vec2::new(btn_w, 26.0))
                        .fill(active_fill);
                        if is_active {
                            btn = btn.stroke(Stroke::new(1.0, theme::ACCENT_INDIGO));
                        }
                        let resp = ui.add_sized([btn_w, 26.0], btn);
                        if resp.hovered() {
                            state.hover_preview_preset = Some(preset.clone());
                        }
                        if resp.clicked() {
                            out.apply_preset = Some(preset.clone());
                        }

                        let del_btn = egui::Button::new(
                            egui::RichText::new("x").size(12.0).color(theme::TEXT_MUTED),
                        )
                        .fill(theme::BG_SURFACE);
                        if ui
                            .add_sized([delete_w, 26.0], del_btn)
                            .on_hover_text(tr_format!("Delete preset \"{0}\"", preset.name))
                            .clicked()
                        {
                            out.delete_user_preset = Some(preset.id.clone());
                        }
                    });
                }
            });
        }
    }
}

fn render_versions_tab(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    sidecar: &mut SidecarDocument,
    has_clipboard: bool,
    out: &mut DevelopPanelOutput,
) {
    // Virtual Copies
    widgets::section_header(ui, tr("Virtual Copies"));

    let master_active = sidecar.active_copy_id.is_none();
    if ui
        .selectable_label(master_active, tr("Master (Original)"))
        .clicked()
        && !master_active
    {
        out.switch_virtual_copy = Some(None);
    }

    for vc in &sidecar.virtual_copies {
        let is_active = sidecar.active_copy_id.as_deref() == Some(vc.id.as_str());
        if ui.selectable_label(is_active, &vc.name).clicked() && !is_active {
            out.switch_virtual_copy = Some(Some(vc.id.clone()));
        }
    }

    ui.add_space(4.0);
    if ui.button(tr("+ Create Virtual Copy")).clicked() {
        out.create_virtual_copy = true;
    }

    // Named Snapshots
    widgets::section_header(ui, tr("Snapshots"));
    ui.horizontal(|ui| {
        let edit_resp = ui.add(
            egui::TextEdit::singleline(&mut state.new_snapshot_name)
                .hint_text(tr("Snapshot name..."))
                .desired_width((ui.available_width() - 132.0).max(80.0)),
        );
        let enter_pressed =
            edit_resp.lost_focus() && ui.ctx().input(|i| i.key_pressed(egui::Key::Enter));
        let save_clicked = ui.button(tr("+ Save Snapshot")).clicked();
        if save_clicked || enter_pressed {
            let trimmed = state.new_snapshot_name.trim();
            let name = if trimmed.is_empty() {
                tr_format!("Snapshot {0}", sidecar.active_snapshots().len() + 1)
            } else {
                trimmed.to_owned()
            };
            out.create_snapshot_name = Some(name);
            state.new_snapshot_name.clear();
        }
    });

    ui.add_space(4.0);
    let snapshots = sidecar.active_snapshots();
    if snapshots.is_empty() {
        ui.label(
            egui::RichText::new(tr("No snapshots saved for this version yet."))
                .size(11.0)
                .color(theme::TEXT_MUTED),
        );
    } else {
        for snap in snapshots.iter().rev() {
            egui::Frame::new()
                .fill(theme::BG_SURFACE)
                .corner_radius(CornerRadius::same(5))
                .inner_margin(egui::Margin::symmetric(8, 5))
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.add_sized(
                            [ui.available_width() - 80., 18.],
                            egui::Label::new(egui::RichText::new(&snap.name).size(11.5)).truncate(),
                        )
                        .on_hover_text(&snap.name);
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add(egui::Button::new(tr("Restore")).small()).clicked() {
                                out.restore_recipe = Some(snap.recipe.clone());
                            }
                        });
                    });
                });
        }
    }

    // Batch Sync
    widgets::section_header(ui, tr("Batch Sync"));
    ui.horizontal_wrapped(|ui| {
        if ui
            .button(tr("Copy Settings"))
            .on_hover_text(tr(
                "Copy develop settings to the clipboard with default groups",
            ))
            .clicked()
        {
            out.copy_settings = true;
        }
        if ui
            .add_enabled(has_clipboard, egui::Button::new(tr("Paste Settings")))
            .on_hover_text(tr("Paste clipboard settings with default groups"))
            .clicked()
        {
            out.paste_settings = true;
        }
    });
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        if ui
            .add(egui::Button::new(tr("Copy Selective...")).small())
            .on_hover_text(tr(
                "Choose specific adjustment groups to copy to the clipboard",
            ))
            .clicked()
        {
            out.open_copy_settings_dialog = true;
        }
        if ui
            .add_enabled(
                has_clipboard,
                egui::Button::new(tr("Paste Selective...")).small(),
            )
            .on_hover_text(tr(
                "Choose specific adjustment groups to paste from the clipboard",
            ))
            .clicked()
        {
            out.open_paste_settings_dialog = true;
        }
    });
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        if ui
            .add(
                egui::Button::new(
                    egui::RichText::new(tr("Sync Edits..."))
                        .size(11.5)
                        .color(Color32::WHITE),
                )
                .fill(theme::ACCENT_INDIGO),
            )
            .on_hover_text(
                tr("Apply the chosen settings to all other photos in the current scope, including hidden results"),
            )
            .clicked()
        {
            out.sync_folder_settings = true;
        }
        if ui
            .add(egui::Button::new(tr("Sync Selective...")).small())
            .on_hover_text(
                tr("Choose which adjustments to sync to all other photos in the current scope, including hidden results"),
            )
            .clicked()
        {
            out.open_sync_folder_dialog = true;
        }
    });
}

fn color_swatch_slider(ui: &mut Ui, label: &str, swatch: Color32, value: &mut f32) -> SliderResult {
    let mut res = SliderResult::default();
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let (dot_rect, _) = ui.allocate_exact_size(Vec2::new(10.0, 26.0), egui::Sense::hover());
        if ui.is_rect_visible(dot_rect) {
            ui.painter().circle(
                Pos2::new(dot_rect.center().x, dot_rect.top() + 8.0),
                4.0,
                swatch,
                Stroke::new(0.8, Color32::from_black_alpha(120)),
            );
        }
        ui.vertical(|ui| {
            res = widgets::darkroom_slider(
                ui,
                label,
                value,
                -100.0..=100.0,
                0.0,
                0,
                "",
                TrackStyle::Neutral,
            );
        });
    });
    res
}

fn draw_inline_pill(ui: &mut Ui, text: &str, bg: Color32, fg: Color32) {
    egui::Frame::new()
        .fill(bg)
        .corner_radius(CornerRadius::same(4))
        .inner_margin(egui::Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(egui::RichText::new(text).size(10.0).strong().color(fg));
        });
}

fn centered_crop_rect(image_aspect: f32, target_ratio: f32) -> [f32; 4] {
    if target_ratio <= 0.0 || image_aspect <= 0.0 {
        return [0.0, 0.0, 1.0, 1.0];
    }
    if target_ratio > image_aspect {
        // Wider than image -> full width, crop height
        let norm_h = (image_aspect / target_ratio).clamp(0.1, 1.0);
        let pad_y = (1.0 - norm_h) * 0.5;
        [0.0, pad_y, 1.0, 1.0 - pad_y]
    } else {
        // Taller than image -> full height, crop width
        let norm_w = (target_ratio / image_aspect).clamp(0.1, 1.0);
        let pad_x = (1.0 - norm_w) * 0.5;
        [pad_x, 0.0, 1.0 - pad_x, 1.0]
    }
}

fn set_submask_op(sub: &mut SubMask, new_op: MaskCombineOp) {
    match sub {
        SubMask::LinearGradient { op, .. }
        | SubMask::RadialGradient { op, .. }
        | SubMask::Brush { op, .. }
        | SubMask::LuminanceRange { op, .. }
        | SubMask::ColorRange { op, .. }
        | SubMask::Raster { op, .. } => *op = new_op,
    }
}

/// Converts a [`PointColorSwatch`] (`src_hue_deg`, `src_sat`, `src_luma`) into an approximate sRGB `Color32`.
fn point_swatch_color32(swatch: &PointColorSwatch) -> Color32 {
    let h = swatch.src_hue_deg.rem_euclid(360.0);
    let s = swatch.src_sat.clamp(0.0, 1.0);
    let l = swatch.src_luma.clamp(0.18, 0.82);
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let m = l - c * 0.5;
    let (r1, g1, b1) = match h {
        h if h < 60.0 => (c, x, 0.0),
        h if h < 120.0 => (x, c, 0.0),
        h if h < 180.0 => (0.0, c, x),
        h if h < 240.0 => (0.0, x, c),
        h if h < 300.0 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let to_u8 = |v: f32| ((v + m).clamp(0.0, 1.0) * 255.0).round() as u8;
    Color32::from_rgb(to_u8(r1), to_u8(g1), to_u8(b1))
}

/// Converts OKLab `[L, a, b]` to an approximate display sRGB `Color32` for UI swatch previews.
fn oklab_to_srgb_color32(lab: [f32; 3]) -> Color32 {
    let [l, a, b] = lab;
    let l_ = l + 0.396_337_78 * a + 0.215_803_76 * b;
    let m_ = l - 0.105_561_35 * a - 0.063_854_17 * b;
    let s_ = l - 0.089_484_18 * a - 1.291_485_5 * b;

    let l3 = l_ * l_ * l_;
    let m3 = m_ * m_ * m_;
    let s3 = s_ * s_ * s_;

    let lin_r = 4.076_741_7 * l3 - 3.307_711_6 * m3 + 0.230_969_94 * s3;
    let lin_g = -1.268_438 * l3 + 2.609_757_4 * m3 - 0.341_319_38 * s3;
    let lin_b = -0.004_196_086_3 * l3 - 0.703_418_6 * m3 + 1.707_614_7 * s3;

    let enc = |c: f32| -> u8 {
        let c = c.clamp(0.0, 1.0);
        let s = if c <= 0.003_130_8 {
            12.92 * c
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        };
        (s.clamp(0.0, 1.0) * 255.0).round() as u8
    };
    Color32::from_rgb(enc(lin_r), enc(lin_g), enc(lin_b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_inspector_keeps_basic_visible_and_routes_tool_clicks() {
        let ctx = egui::Context::default();
        theme::apply_darkroom_theme(&ctx);
        let mut state = DevelopPanelState::default();
        let mut recipe = EditRecipe::default();
        recipe.tone_curve.parametric_lights = 25.0;
        recipe.temperature = 10.0;
        let mut sidecar = SidecarDocument::default();
        let mut overlays = OverlayOptions::default();
        let mut tool = ActiveCanvasTool::PanZoom;
        let metadata = PhotoMetadata {
            iso: Some(6400),
            focal_length_mm: Some(14.0),
            aperture: Some(2.8),
            shutter_speed: Some("60.0s".into()),
            ..Default::default()
        };
        let lens_db = LensDatabase::with_builtin_profiles();
        let mut frame = |click: Option<Pos2>| {
            let mut input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(312., 700.))),
                ..Default::default()
            };
            if let Some(pos) = click {
                input.events.push(egui::Event::PointerMoved(pos));
                for pressed in [true, false] {
                    input.events.push(egui::Event::PointerButton {
                        pos,
                        pressed,
                        button: egui::PointerButton::Primary,
                        modifiers: egui::Modifiers::NONE,
                    });
                }
            }
            let mut actions = DevelopPanelOutput::default();
            let mut output = ctx.run_ui(input, |ui| {
                actions = render_develop_inspector(
                    ui,
                    &mut state,
                    &mut recipe,
                    &mut sidecar,
                    Some(&metadata),
                    &GpuHistogram::default(),
                    &mut overlays,
                    &mut tool,
                    false,
                    false,
                    &lens_db,
                    &OpticsMatchInfo::default(),
                    true,
                );
            });
            output.textures_delta.clear();
            (output, actions, tool, state.active_tab)
        };
        let (output, ..) = frame(None);
        let center = |label: &str| {
            output
                .shapes
                .iter()
                .find_map(|s| match &s.shape {
                    egui::Shape::Text(t) if t.galley.text() == label => {
                        Some(t.pos + t.galley.size() * 0.5)
                    }
                    _ => None,
                })
                .unwrap_or_else(|| panic!("Missing {label}"))
        };
        let exif = ["ISO 6400", "14 mm", "f / 2.8", "60.0 sec"].map(center);
        for pair in exif.windows(2) {
            assert!((pair[0].y - pair[1].y).abs() <= 1.);
            assert!((pair[1].x - pair[0].x - 78.).abs() <= 1.);
        }
        assert!(center("Saturation").y < 666.);
        assert!((center("Paste").y - 683.).abs() <= 1.);
        assert!(frame(Some(center("Auto"))).1.auto_tone_requested);
        assert!(frame(Some(center("Sync..."))).1.open_sync_folder_dialog);
        assert!(frame(Some(center("Paste"))).1.paste_settings);
        assert!(frame(Some(center("Reset"))).1.reset_all_requested);
        let reset = frame(Some(Pos2::new(16., center("Tone Curve").y))).1;
        assert!(reset.changed && reset.committed && !reset.reset_all_requested);
        let icon = |index: usize| Some(Pos2::new(26. + 52. * index as f32, 171.));
        assert_eq!(frame(icon(0)).2, ActiveCanvasTool::Crop);
        assert_eq!(frame(icon(0)).2, ActiveCanvasTool::PanZoom);
        let (_, _, heal, tab) = frame(icon(1));
        assert_eq!(tab, DevelopTab::Heal);
        assert!(matches!(heal, ActiveCanvasTool::SpotHeal { .. }));
        assert!(matches!(frame(icon(2)).2, ActiveCanvasTool::RedEye { .. }));
        let (_, actions, linear, tab) = frame(icon(3));
        assert!(actions.changed && actions.committed && actions.overlays_changed);
        assert_eq!(tab, DevelopTab::Masks);
        assert_eq!(linear, ActiveCanvasTool::MaskLinear(0));
        assert_eq!(frame(icon(4)).2, ActiveCanvasTool::MaskRadial(1));
        assert!(matches!(
            frame(icon(5)).2,
            ActiveCanvasTool::MaskBrush { mask_idx: 2, .. }
        ));
        assert_eq!(overlays.selected_mask_overlay, Some(2));
        assert!(recipe.tone_curve.is_identity());
        assert_eq!(recipe.temperature, 10.0);
    }

    #[test]
    fn develop_panel_state_and_output_defaults() {
        let state = DevelopPanelState::default();
        assert_eq!(state.new_preset_name, "");
        assert_eq!(state.new_preset_category, "User Presets");
        assert!(!state.show_save_preset_form);
        assert_eq!(state.new_keyword_input, "");
        assert!(!state.solo_mode);
        assert_eq!(state.active_solo_section, "BASIC");
        assert_eq!(state.lensfun_profile_count, 0);
        assert!((state.preset_amount - 1.0).abs() < 1e-6);
        assert!(state.active_preset_id.is_none());
        assert_eq!(state.edr_info_label, "SDR 1.0x");
        assert!(!state.edr_supported);
        assert!(!state.edr_window_open);

        let out = DevelopPanelOutput::default();
        assert!(!out.toggle_edr_window);
        assert!(out.apply_preset.is_none());
        assert!(out.save_user_preset.is_none());
        assert!(out.delete_user_preset.is_none());
        assert!(!out.import_xmp_preset);
        assert!(!out.import_preset_folder);
        assert!(!out.preset_amount_changed);
        assert!(!out.preset_amount_committed);
        assert!(!out.open_copy_settings_dialog);
        assert!(!out.open_paste_settings_dialog);
        assert!(!out.open_sync_folder_dialog);
        assert!(!out.auto_tone_requested);
        assert!(!out.reset_all_requested);
        assert!(!out.load_lensfun_dir_requested);

        assert_eq!(TatTarget::HslHue.label(), "HSL Hue");
        assert_eq!(TatTarget::HslSaturation.label(), "HSL Sat");
        assert_eq!(TatTarget::HslLuminance.label(), "HSL Lum");
        assert_eq!(TatTarget::ToneCurve.label(), "Tone Curve");
    }

    #[test]
    fn solo_mode_section_transitions() {
        let mut state = DevelopPanelState::default();
        assert!(!state.solo_mode);
        assert_eq!(state.active_solo_section, "BASIC");

        // Opening a section while Solo Mode is off still tracks the most recent section
        apply_solo_section_toggle(&mut state, "DETAIL", true);
        assert_eq!(state.active_solo_section, "DETAIL");

        // Enabling Solo Mode preserves the active section
        toggle_solo_mode(&mut state);
        assert!(state.solo_mode);
        assert_eq!(state.active_solo_section, "DETAIL");

        // Opening another section in Solo Mode switches the single open section
        apply_solo_section_toggle(&mut state, "TONE_CURVE", true);
        assert_eq!(state.active_solo_section, "TONE_CURVE");

        // Closing the currently active Solo Mode section collapses all sections
        apply_solo_section_toggle(&mut state, "TONE_CURVE", false);
        assert_eq!(state.active_solo_section, "");

        // Re-enabling Solo Mode from an empty active section restores "BASIC"
        toggle_solo_mode(&mut state);
        assert!(!state.solo_mode);
        toggle_solo_mode(&mut state);
        assert!(state.solo_mode);
        assert_eq!(state.active_solo_section, "BASIC");
    }

    #[test]
    fn develop_inspector_renders_tool_strip_solo_mode_and_pinned_footer_headless() {
        let ctx = egui::Context::default();
        let mut state = DevelopPanelState {
            solo_mode: true,
            active_solo_section: "BASIC",
            ..Default::default()
        };
        let mut recipe = EditRecipe::default();
        let mut sidecar = SidecarDocument::default();
        let hist = GpuHistogram::default();
        let lens_db = LensDatabase::with_builtin_profiles();
        let optics_info = OpticsMatchInfo::default();
        let mut overlays = OverlayOptions::default();
        let mut active_tool = ActiveCanvasTool::Crop;

        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                Pos2::ZERO,
                Vec2::new(360.0, 700.0),
            )),
            ..Default::default()
        };
        ctx.run_ui(raw_input, |ui| {
            let out = render_develop_inspector(
                ui,
                &mut state,
                &mut recipe,
                &mut sidecar,
                None,
                &hist,
                &mut overlays,
                &mut active_tool,
                false,
                false,
                &lens_db,
                &optics_info,
                true,
            );
            assert!(!out.auto_tone_requested);
            assert!(!out.reset_all_requested);
        })
        .textures_delta
        .clear();
    }

    #[test]
    fn push_unique_keyword_trims_and_deduplicates_case_insensitively() {
        let mut kws = Vec::new();
        assert!(!push_unique_keyword(&mut kws, "   "));
        assert!(push_unique_keyword(&mut kws, "  Sunset  "));
        assert!(!push_unique_keyword(&mut kws, "sunset"));
        assert!(push_unique_keyword(&mut kws, "Landscape"));
        assert_eq!(kws, vec!["Sunset", "Landscape"]);
    }

    #[test]
    fn validate_new_preset_requires_name_and_defaults_category() {
        assert_eq!(validate_new_preset("   ", "Film"), None);
        assert_eq!(
            validate_new_preset("  Warm Look  ", "   "),
            Some(("Warm Look".to_owned(), "User Presets".to_owned()))
        );
        assert_eq!(
            validate_new_preset("B&W Street", "  Monochrome "),
            Some(("B&W Street".to_owned(), "Monochrome".to_owned()))
        );
    }

    #[test]
    fn develop_inspector_point_color_lens_blur_people_masks_and_hdr_headless() {
        let ctx = egui::Context::default();
        let mut state = DevelopPanelState {
            has_lens_blur_depth: true,
            reference_view_active: true,
            ..Default::default()
        };
        assert_eq!(state.selected_point_color, None);
        assert!((state.red_eye_radius - 0.018).abs() < 1e-6);
        assert!((state.remove_brush_radius - 0.035).abs() < 1e-6);

        let mut recipe = EditRecipe {
            hdr_edit: true,
            point_colors: vec![PointColorSwatch {
                src_hue_deg: 210.0,
                src_sat: 0.75,
                src_luma: 0.52,
                ..Default::default()
            }],
            ..Default::default()
        };
        recipe.lens_blur.enabled = true;
        recipe
            .geometry
            .upright_guides
            .push(rawr_core::UprightGuide {
                start: [0.2, 0.1],
                end: [0.22, 0.9],
            });
        recipe.red_eyes.push(rawr_core::RedEyePatch {
            center: [0.45, 0.35],
            radius: 0.018,
            pupil_darken: 55.0,
        });
        recipe.masks.push(LocalMask::default());

        let mut sidecar = SidecarDocument::default();
        let hist = GpuHistogram::default();
        let lens_db = LensDatabase::with_builtin_profiles();
        let optics_info = OpticsMatchInfo::default();
        let mut overlays = OverlayOptions::default();
        let mut active_tool = ActiveCanvasTool::PointColorPicker;

        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                Pos2::ZERO,
                Vec2::new(360.0, 900.0),
            )),
            ..Default::default()
        };

        // 1. Edit tab: HDR + Ref toggles, Point Color, Lens Blur, Detail 2x SR, Transform Upright
        ctx.run_ui(raw_input.clone(), |ui| {
            let out = render_develop_inspector(
                ui,
                &mut state,
                &mut recipe,
                &mut sidecar,
                None,
                &hist,
                &mut overlays,
                &mut active_tool,
                false,
                false,
                &lens_db,
                &optics_info,
                true,
            );
            assert!(!out.generate_lens_blur_depth);
            assert!(!out.run_auto_upright);
            assert!(!out.solve_guided_upright);
            assert!(out.generate_people_mask.is_none());
            assert!(!out.run_super_resolution);
            assert!(!out.toggle_reference_view);
        })
        .textures_delta
        .clear();
        assert_eq!(state.selected_point_color, Some(0));

        // 2. Masks tab: AI Object (Box), AI People row, Local Adjustments 4 new sliders, scrollable ONNX list
        state.active_tab = DevelopTab::Masks;
        state.open_onnx_drawer_once = true;
        ctx.run_ui(raw_input.clone(), |ui| {
            let _ = render_develop_inspector(
                ui,
                &mut state,
                &mut recipe,
                &mut sidecar,
                None,
                &hist,
                &mut overlays,
                &mut active_tool,
                false,
                false,
                &lens_db,
                &optics_info,
                true,
            );
        })
        .textures_delta
        .clear();

        // 3. Heal tab: Spot Removal, AI Content-Aware Remove, Red-Eye Removal
        state.active_tab = DevelopTab::Heal;
        ctx.run_ui(raw_input, |ui| {
            let _ = render_develop_inspector(
                ui,
                &mut state,
                &mut recipe,
                &mut sidecar,
                None,
                &hist,
                &mut overlays,
                &mut active_tool,
                false,
                false,
                &lens_db,
                &optics_info,
                true,
            );
        })
        .textures_delta
        .clear();
    }

    #[test]
    fn wave3a1_camera_profile_calibration_shadows_tint_histogram_and_ai_denoise_layer_headless() {
        // Verify default values for newly added state/output fields
        let default_state = DevelopPanelState::default();
        assert_eq!(default_state.histogram_drag_zone, None);
        let default_out = DevelopPanelOutput::default();
        assert_eq!(default_out.toggle_ai_denoise_layer, None);
        assert!(!default_out.clear_ai_denoise_layer);
        assert!(!default_out.save_enhanced_dng_requested);

        // Verify 5-zone histogram partitioning, drag updates, and reset helpers
        assert_eq!(histogram_zone_from_t(0.00), 0);
        assert_eq!(histogram_zone_from_t(0.14), 0);
        assert_eq!(histogram_zone_from_t(0.15), 1);
        assert_eq!(histogram_zone_from_t(0.34), 1);
        assert_eq!(histogram_zone_from_t(0.35), 2);
        assert_eq!(histogram_zone_from_t(0.64), 2);
        assert_eq!(histogram_zone_from_t(0.65), 3);
        assert_eq!(histogram_zone_from_t(0.84), 3);
        assert_eq!(histogram_zone_from_t(0.85), 4);
        assert_eq!(histogram_zone_from_t(1.00), 4);

        let mut recipe = EditRecipe {
            camera_profile: CameraProfileId::FujiClassicChrome,
            ..Default::default()
        };
        recipe.calibration.shadows_tint = -24.0;
        assert!(apply_histogram_zone_drag(&mut recipe, 2, 40.0, 200.0));
        assert!(recipe.exposure > 0.5 && recipe.exposure <= 5.0);
        assert!(histogram_zone_readout(2, &recipe).contains("Exposure"));
        assert!(reset_histogram_zone(&mut recipe, 2));
        assert_eq!(recipe.exposure, 0.0);

        assert!(apply_histogram_zone_drag(&mut recipe, 1, 20.0, 200.0));
        assert!((recipe.shadows - 20.0).abs() < 1e-4);
        assert!(histogram_zone_readout(1, &recipe).contains("Shadows"));
        assert!(reset_histogram_zone(&mut recipe, 1));
        assert_eq!(recipe.shadows, 0.0);

        let mut sidecar = SidecarDocument::default();
        sidecar.ai_enhance.denoise_cache_file = Some("denoise_abc123.rawr_ai".to_owned());
        sidecar.ai_enhance.denoise_model = Some("RawNIND Bayer".to_owned());
        sidecar.ai_enhance.denoise_strength = 0.55;
        sidecar.ai_enhance.denoise_enabled = true;

        let mut hist = GpuHistogram {
            total_pixels: 1024,
            scale_peak: 128,
            shadow_clip_pct: 0.4,
            highlight_clip_pct: 0.8,
            ..Default::default()
        };
        hist.luma[128] = 100;
        hist.r[128] = 90;
        hist.g[128] = 95;
        hist.b[128] = 85;

        let ctx = egui::Context::default();
        let lens_db = LensDatabase::with_builtin_profiles();
        let optics_info = OpticsMatchInfo::default();
        let mut overlays = OverlayOptions::default();
        let mut active_tool = ActiveCanvasTool::PanZoom;
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                Pos2::ZERO,
                Vec2::new(360.0, 900.0),
            )),
            ..Default::default()
        };

        // Render across BASIC (with DCP active hint), DETAIL (cached AI Denoise layer), and CALIBRATION (Shadows Tint)
        for (solo_section, has_dcp, drag_zone) in [
            ("BASIC", true, Some(2)),
            ("DETAIL", false, Some(1)),
            ("CALIBRATION", false, None),
        ] {
            let mut state = DevelopPanelState {
                solo_mode: true,
                active_solo_section: solo_section,
                histogram_drag_zone: drag_zone,
                ..Default::default()
            };
            ctx.run_ui(raw_input.clone(), |ui| {
                let out = render_develop_inspector(
                    ui,
                    &mut state,
                    &mut recipe,
                    &mut sidecar,
                    None,
                    &hist,
                    &mut overlays,
                    &mut active_tool,
                    false,
                    has_dcp,
                    &lens_db,
                    &optics_info,
                    true,
                );
                assert_eq!(out.toggle_ai_denoise_layer, None);
                assert!(!out.clear_ai_denoise_layer);
                assert!(!out.save_enhanced_dng_requested);
            })
            .textures_delta
            .clear();
        }
    }

    #[test]
    fn wave2a_submask_invert_raster_refine_distraction_removal_and_ai_layers_headless() {
        let default_state = DevelopPanelState::default();
        assert!((default_state.reflection_remove_strength - 0.65).abs() < 1e-6);
        let default_out = DevelopPanelOutput::default();
        assert_eq!(default_out.run_remove_reflections, None);
        assert!(!default_out.run_remove_bg_people);
        assert_eq!(default_out.toggle_ai_remove_layer, None);
        assert!(!default_out.clear_ai_remove_layer);
        assert_eq!(default_out.toggle_ai_super_res_layer, None);
        assert!(!default_out.clear_ai_super_res_layer);

        let mut recipe = EditRecipe::default();
        recipe.masks.push(LocalMask {
            id: "mask_ai".to_owned(),
            name: "AI Subject".to_owned(),
            enabled: true,
            inverted: false,
            opacity: 1.0,
            sub_masks: vec![SubMask::Raster {
                label: "Subject".to_owned(),
                width: 4,
                height: 4,
                alpha_r8: vec![255; 16],
                op: MaskCombineOp::Add,
                source: None,
            }],
            sub_mask_inverted: vec![true],
            raster_feather: 0.25,
            raster_expand: -0.15,
            auto_group: None,
            ai_stale: false,
            base_adjustments: None,
            adjustments: LocalAdjustments::default(),
        });

        let mut sidecar = SidecarDocument::default();
        sidecar.ai_enhance.remove_cache_file = Some("remove_abc123.rawr_ai".to_owned());
        sidecar.ai_enhance.remove_enabled = true;
        sidecar.ai_enhance.super_res_cache_file = Some("sr2x_abc123.rawr_ai".to_owned());
        sidecar.ai_enhance.super_res_enabled = false;

        let ctx = egui::Context::default();
        let hist = GpuHistogram::default();
        let lens_db = LensDatabase::with_builtin_profiles();
        let optics_info = OpticsMatchInfo::default();
        let mut overlays = OverlayOptions::default();
        let mut active_tool = ActiveCanvasTool::PanZoom;
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                Pos2::ZERO,
                Vec2::new(360.0, 900.0),
            )),
            ..Default::default()
        };

        // 1. Masks tab: per-submask Inv toggle + AI MASK REFINE card
        let mut state = DevelopPanelState {
            active_tab: DevelopTab::Masks,
            selected_mask: Some(0),
            ..Default::default()
        };
        ctx.run_ui(raw_input.clone(), |ui| {
            let out = render_develop_inspector(
                ui,
                &mut state,
                &mut recipe,
                &mut sidecar,
                None,
                &hist,
                &mut overlays,
                &mut active_tool,
                false,
                false,
                &lens_db,
                &optics_info,
                true,
            );
            assert!(!out.changed);
        })
        .textures_delta
        .clear();

        // 2. Heal tab: AI DISTRACTION REMOVAL + AI Remove Layer status card
        state.active_tab = DevelopTab::Heal;
        ctx.run_ui(raw_input.clone(), |ui| {
            let out = render_develop_inspector(
                ui,
                &mut state,
                &mut recipe,
                &mut sidecar,
                None,
                &hist,
                &mut overlays,
                &mut active_tool,
                false,
                false,
                &lens_db,
                &optics_info,
                true,
            );
            assert_eq!(out.run_remove_reflections, None);
            assert!(!out.run_remove_bg_people);
            assert_eq!(out.toggle_ai_remove_layer, None);
            assert!(!out.clear_ai_remove_layer);
        })
        .textures_delta
        .clear();

        // 3. Edit tab (DETAIL): Non-Destructive AI Super-Res 2x layer card
        state.active_tab = DevelopTab::Edit;
        state.solo_mode = true;
        state.active_solo_section = "DETAIL";
        ctx.run_ui(raw_input, |ui| {
            let out = render_develop_inspector(
                ui,
                &mut state,
                &mut recipe,
                &mut sidecar,
                None,
                &hist,
                &mut overlays,
                &mut active_tool,
                false,
                false,
                &lens_db,
                &optics_info,
                true,
            );
            assert_eq!(out.toggle_ai_super_res_layer, None);
            assert!(!out.clear_ai_super_res_layer);
        })
        .textures_delta
        .clear();
    }

    #[test]
    fn wave2a_hdr_histogram_hdr_viz_toggle_and_ai_landscape_masks_headless() {
        fn collect_texts(shapes: &[egui::epaint::ClippedShape], out: &mut Vec<String>) {
            for clipped in shapes {
                match &clipped.shape {
                    egui::Shape::Text(t) => out.push(t.galley.text().to_owned()),
                    egui::Shape::Vec(v) => {
                        for s in v {
                            if let egui::Shape::Text(t) = s {
                                out.push(t.galley.text().to_owned());
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let ctx = egui::Context::default();
        let mut hist = GpuHistogram {
            total_pixels: 4096,
            scale_peak: 240,
            shadow_clip_pct: 0.2,
            highlight_clip_pct: 1.5,
            ..Default::default()
        };
        hist.luma[120] = 180;
        hist.r[120] = 160;
        hist.g[120] = 170;
        hist.b[120] = 150;
        // Populate all 4 HDR headroom stop quarters (+1..+4 EV)
        hist.hdr_bins[6] = 120;
        hist.hdr_bins[22] = 90;
        hist.hdr_bins[38] = 60;
        hist.hdr_bins[54] = 35;

        let mut sidecar = SidecarDocument::default();
        let lens_db = LensDatabase::with_builtin_profiles();
        let optics_info = OpticsMatchInfo::default();
        let mut active_tool = ActiveCanvasTool::PanZoom;
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                Pos2::ZERO,
                Vec2::new(280.0, 900.0),
            )),
            ..Default::default()
        };

        // 1. SDR mode: HDR Viz button and HDR histogram ticks should not be rendered
        let mut state = DevelopPanelState::default();
        let mut recipe = EditRecipe {
            hdr_edit: false,
            ..Default::default()
        };
        let mut overlays = OverlayOptions::default();
        let mut out_sdr = ctx.run_ui(raw_input.clone(), |ui| {
            let _ = render_develop_inspector(
                ui,
                &mut state,
                &mut recipe,
                &mut sidecar,
                None,
                &hist,
                &mut overlays,
                &mut active_tool,
                false,
                false,
                &lens_db,
                &optics_info,
                true,
            );
        });
        let mut sdr_texts = Vec::new();
        collect_texts(&out_sdr.shapes, &mut sdr_texts);
        out_sdr.textures_delta.clear();
        assert!(!sdr_texts.iter().any(|t| t == "HDR Viz"));
        assert!(!sdr_texts.iter().any(|t| t == "XDR Win"));

        // 2. HDR mode with HDR Viz + XDR Win enabled: split SDR|HDR histogram ticks + HDR Viz & XDR Win toggles visible
        recipe.hdr_edit = true;
        overlays.show_hdr_visualization = true;
        state.edr_supported = true;
        state.edr_window_open = true;
        state.edr_info_label = "EDR 2.0x".to_owned();
        let mut out_hdr = ctx.run_ui(raw_input.clone(), |ui| {
            let _ = render_develop_inspector(
                ui,
                &mut state,
                &mut recipe,
                &mut sidecar,
                None,
                &hist,
                &mut overlays,
                &mut active_tool,
                false,
                false,
                &lens_db,
                &optics_info,
                true,
            );
        });
        let mut hdr_texts = Vec::new();
        collect_texts(&out_hdr.shapes, &mut hdr_texts);
        out_hdr.textures_delta.clear();
        for expected in [
            "SDR", "HDR", "+1", "+2", "+3", "+4", "HDR Viz", "XDR Win", "EDR 2.0x",
        ] {
            assert!(
                hdr_texts.iter().any(|t| t == expected),
                "HDR mode should display '{expected}', got: {hdr_texts:?}"
            );
        }

        // 3. Masks tab at compact width: AI Landscape row renders all 4 landscape short labels
        state.active_tab = DevelopTab::Masks;
        let mut out_masks = ctx.run_ui(raw_input, |ui| {
            let _ = render_develop_inspector(
                ui,
                &mut state,
                &mut recipe,
                &mut sidecar,
                None,
                &hist,
                &mut overlays,
                &mut active_tool,
                false,
                false,
                &lens_db,
                &optics_info,
                true,
            );
        });
        let mut mask_texts = Vec::new();
        collect_texts(&out_masks.shapes, &mut mask_texts);
        out_masks.textures_delta.clear();
        for expected in [
            "AI Landscape:",
            "Mountains",
            "Water",
            "Vegetation",
            "Architecture",
        ] {
            assert!(
                mask_texts.iter().any(|t| t == expected),
                "Masks tab should display '{expected}', got: {mask_texts:?}"
            );
        }
    }

    #[test]
    fn model_status_cache_refreshes_only_when_invalidated_or_after_download() {
        let mut state = DevelopPanelState::default();
        assert!(state.model_status_dirty);
        state.ensure_model_status_cache();
        assert!(!state.model_status_dirty);

        // Second call stays clean without re-scanning.
        state.ensure_model_status_cache();
        assert!(!state.model_status_dirty);

        // Explicit invalidation marks dirty for next draw.
        state.invalidate_model_status_cache();
        assert!(state.model_status_dirty);
        state.ensure_model_status_cache();
        assert!(!state.model_status_dirty);

        // Transitioning active_download from Some -> None triggers automatic refresh.
        state.active_download = Some(DownloadProgress {
            kind: AiModelKind::SubjectSegmentation,
            tier: ModelTier::Standard,
            denoise_model: None,
            bytes_downloaded: 1024,
            total_bytes: Some(2048),
        });
        state.ensure_model_status_cache();
        assert!(!state.model_status_dirty);
        state.active_download = None;
        state.ensure_model_status_cache();
        assert!(!state.model_status_dirty);
        assert!(!state.prev_active_download);
    }
}
