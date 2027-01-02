//! Public state, tool modes, output actions, and lazy ONNX model status cache
//! for the Develop Inspector panel.

use crate::widgets::SliderResult;
use rawr_ai::{
    AiMaskTarget, AiModelKind, DenoiseModelId, DownloadProgress, GenerativeFillModelId,
    ModelManager, ModelTier, PeopleMaskPart,
};
use rawr_core::{EditRecipe, Preset};
use rawr_platform::AppPaths;
use std::collections::HashMap;
use std::path::PathBuf;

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
    ColorAnchorPicker,
    LensBlurFocusPicker,
    Relight(usize),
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
    MaskDepth(usize),
    MatteBackground {
        mask_idx: usize,
        radius: f32,
    },
    MaskBrush {
        mask_idx: usize,
        radius: f32,
        feather: f32,
        flow: f32,
    },
    RefineEdge {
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

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RelightAction {
    Start(rawr_core::LightStyle),
    Refresh,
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
pub(super) struct ModelStatusSnapshot {
    ready_capability_count: usize,
    tier_models: HashMap<(AiModelKind, ModelTier), (bool, Option<u64>)>,
    denoise_models: HashMap<DenoiseModelId, (bool, Option<u64>)>,
    resolved_denoise: HashMap<(DenoiseModelId, bool), Option<DenoiseModelId>>,
    gen_fill_models: HashMap<GenerativeFillModelId, (bool, Option<u64>)>,
    flux_fill_remove_ready: bool,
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
    pub(crate) inspection: Option<super::masks_inspector::Inspection>,
    pub active_submask: usize,
    pub reveal_depth_controls: bool,
    pub reveal_subject_controls: bool,
    /// Input buffer for naming a new snapshot.
    pub new_snapshot_name: String,
    /// Preset currently hovered in the Presets tab for live GPU preview.
    pub hover_preview_preset: Option<Preset>,
    pub bypass: Option<&'static str>,
    pub reveal_section: Option<&'static str>,
    pub modified_only: bool,
    pub pinned_only: bool,
    pub pinned_groups: std::collections::BTreeSet<String>,
    /// Live preset strength multiplier (`0.0..=2.0`, corresponding to `0%..=200%`).
    pub preset_amount: f32,
    /// ID of the currently applied preset being scaled by `preset_amount`, if any.
    pub active_preset_id: Option<String>,
    /// Active brush parameters for newly activated mask brushes.
    pub brush_radius: f32,
    pub matte_sample_radius: f32,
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
    pub selected_color_anchor: usize,
    /// Active Red-Eye removal tool radius (normalized image height fraction).
    pub red_eye_radius: f32,
    /// Active AI Content-Aware Remove brush radius (normalized image height fraction).
    pub remove_brush_radius: f32,
    /// When `true` and FLUX.1 Fill Q4 is installed, runs two-stage Generative Object Removal
    /// (`LaMa-512` structural erasure + `FLUX.1 Fill` texture refinement).
    pub remove_use_generative_ai: bool,
    /// Strength for AI reflection removal (`0.0..=1.0`).
    pub reflection_remove_strength: f32,
    /// Whether an AI depth map is cached and ready for Lens Blur on the active photo.
    pub has_lens_blur_depth: bool,
    pub active_light: usize,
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
    pub(super) model_status_cache: ModelStatusSnapshot,
    /// When `true`, `model_status_cache` will be refreshed from disk on next inspection.
    pub(super) model_status_dirty: bool,
    /// Tracks whether an ONNX download was active on the previous frame to auto-refresh on completion.
    pub(super) prev_active_download: bool,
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
            inspection: None,
            active_submask: 0,
            reveal_depth_controls: false,
            reveal_subject_controls: false,
            new_snapshot_name: String::new(),
            hover_preview_preset: None,
            bypass: None,
            reveal_section: None,
            modified_only: false,
            pinned_only: false,
            pinned_groups: Default::default(),
            preset_amount: 1.0,
            active_preset_id: None,
            brush_radius: 0.04,
            matte_sample_radius: 0.04,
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
            selected_color_anchor: 0,
            red_eye_radius: 0.018,
            remove_brush_radius: 0.035,
            remove_use_generative_ai: true,
            reflection_remove_strength: 0.65,
            has_lens_blur_depth: false,
            active_light: 0,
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
            flux_fill_remove_ready: self.model_manager.is_flux_fill_remove_ready(),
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

    pub(crate) fn cached_flux_fill_remove_ready(&self) -> bool {
        self.model_status_cache.flux_fill_remove_ready
    }

    pub(super) fn cached_ready_capability_count(&self) -> usize {
        self.model_status_cache.ready_capability_count
    }

    pub(super) fn cached_installed_size_for_tier(
        &self,
        kind: AiModelKind,
        tier: ModelTier,
    ) -> Option<u64> {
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

    pub(super) fn cached_denoise_size_bytes(&self, id: DenoiseModelId) -> Option<u64> {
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

    pub(super) fn cached_gen_fill_size_bytes(&self, id: GenerativeFillModelId) -> Option<u64> {
        self.model_status_cache
            .gen_fill_models
            .get(&id)
            .and_then(|&(_, size)| size)
    }

    pub(super) fn cached_resolved_denoise_id(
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

/// Action signals emitted by [`super::render_develop_inspector`] for `app.rs` to execute.
#[derive(Debug, Default)]
pub struct DevelopPanelOutput {
    pub inspect_mask: Option<usize>,
    /// (source, duplicate instead of replacing)
    pub freeze_mask: Option<(usize, bool)>,
    pub focus_issue: Option<[f32; 2]>,
    pub changed: bool,
    pub committed: bool,
    pub mask_commit: Option<&'static str>,
    pub run_matting: Option<(usize, usize)>,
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
    pub relight: Option<RelightAction>,
    pub map_existing_light: bool,
    pub open_atmosphere: bool,
    pub open_history_branches: bool,
    pub edit_object: Option<bool>,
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
    pub(super) fn apply_slider(&mut self, r: SliderResult) {
        self.changed |= r.changed;
        self.committed |= r.committed;
    }
}
