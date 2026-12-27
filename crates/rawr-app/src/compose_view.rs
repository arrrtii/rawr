//! Non-destructive **Compose** Pixel & Layer Studio UI module for `rawr`.
//!
//! Provides a compact darkroom layer studio that fits cleanly at both `1024x700`
//! (laptop) and `1440x900` (desktop) with zero idle GPU overhead:
//! - Top tool options bar (30px) with active tool controls, selection ops, view toggles,
//!   Rulers/Guides, Undo/Redo, and live composite timing readout.
//! - Left vertical tool rail (46px) housing all 19 studio tools (`V`, `M`, `L`, `A`, `W`,
//!   `C`, `Q`, `B`, `E`, `G`, `K`, `S`, `J`, `O`, `P`, `N`, `T`, `U`, `I`), FG/BG color
//!   swatches (`X` swap, `D` B/W), mask-edit toggle, and Quick Mask toggle.
//! - Right darkroom inspector (276px) with Document Actions, Layers stack (Groups, 24x24
//!   thumbnails, Blend Modes, Opacity/Fill/Clip, Flatten/Stamp/Rasterize/Freq Sep),
//!   Layer Properties (all 15 Adjustments, Text font/bold/italic, Shapes, Sky, Group),
//!   Layer Mask (linked mask, AI masks), Layer Effects, Blend-If, Transform, Smart Filters,
//!   Selection & Refine Edge, Guides, and clickable Named History panel.
//! - Center interactive canvas with checkerboard transparency matte, cursor-anchored zoom,
//!   true 1:1 pixel zoom, rulers & smart snapping guides, interactive Free Transform handles,
//!   animated marching ants, Quick Mask ruby overlay, Pen cubic Bezier editor, Canvas Crop
//!   frame, live tool gestures, and lazy `ComposeRenderer` compositing.

use crate::i18n::tr;
use crate::theme;
use crate::widgets::{self, TrackStyle};
use egui::{
    Align, Align2, Color32, ColorImage, CornerRadius, FontId, Key, Layout, Margin, Pos2, Rect,
    RichText, ScrollArea, Sense, Shape, Stroke, StrokeKind, TextureHandle, TextureOptions, Ui,
    Vec2, pos2, vec2,
};
use rawr_ai::{GenerativeFillModelId, HostHardwareSpec};
use rawr_core::{
    BezierAnchor, BlendIfChannel, BlendIfSettings, BlendMode, BuiltinSkyPreset, ComposeAdjustment,
    ComposeDocument, ComposeLayer, ComposeLayerKind, ComposeLayerMask, GenerativeFillLayerData,
    GenerativeFillVariant, GradientStop, LayerEffects, LayerTransform, LiquifyMesh, LiquifyTool,
    RetouchStroke, RetouchStrokeKind, SkyReplacementSpec, SmartFilter, TextAlign, TextLayerSpec,
    ToneRange, VectorPath, VectorShapeKind, evaluate_curve_points,
};
use rawr_export::PsdLayerInput;
use rawr_gpu::{
    ComposeRenderer, SelectionOp, SelectionState, build_frequency_separation_layers,
    flood_fill_rgba8,
};
use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

const MAX_HISTORY_ENTRIES: usize = 40;
const TOPBAR_HEIGHT: f32 = 30.0;
const TOOL_RAIL_WIDTH: f32 = 46.0;
const INSPECTOR_WIDTH: f32 = 276.0;
const RULER_THICKNESS: f32 = 16.0;
const THUMB_SIZE: usize = 24;
const UV_FULL: Rect = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
const CHECKER_DARK: Color32 = Color32::from_rgb(40, 40, 40);
const CHECKER_LIGHT: Color32 = Color32::from_rgb(50, 50, 50);

/// Studio tools available in the Compose Pixel & Layer Studio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ComposeTool {
    #[default]
    MoveTransform,
    Marquee,
    LassoSelect,
    PolyLasso,
    MagicWand,
    Crop,
    Liquify,
    PaintBrush,
    Eraser,
    Gradient,
    PaintBucket,
    CloneStamp,
    HealBrush,
    DodgeBurn,
    PatchMove,
    PenPath,
    Text,
    Shape,
    Eyedropper,
}

impl ComposeTool {
    /// All 19 studio tools in canonical tool-rail order.
    pub const ALL: [Self; 19] = [
        Self::MoveTransform,
        Self::Marquee,
        Self::LassoSelect,
        Self::PolyLasso,
        Self::MagicWand,
        Self::Crop,
        Self::Liquify,
        Self::PaintBrush,
        Self::Eraser,
        Self::Gradient,
        Self::PaintBucket,
        Self::CloneStamp,
        Self::HealBrush,
        Self::DodgeBurn,
        Self::PatchMove,
        Self::PenPath,
        Self::Text,
        Self::Shape,
        Self::Eyedropper,
    ];

    /// Crisp 2-letter ASCII badge drawn in the left tool rail.
    pub fn badge(self) -> &'static str {
        match self {
            Self::MoveTransform => "MV",
            Self::Marquee => "MQ",
            Self::LassoSelect => "LS",
            Self::PolyLasso => "PL",
            Self::MagicWand => "MW",
            Self::Crop => "CR",
            Self::Liquify => "LQ",
            Self::PaintBrush => "BR",
            Self::Eraser => "ER",
            Self::Gradient => "GR",
            Self::PaintBucket => "BK",
            Self::CloneStamp => "CL",
            Self::HealBrush => "HL",
            Self::DodgeBurn => "DB",
            Self::PatchMove => "PT",
            Self::PenPath => "PN",
            Self::Text => "TX",
            Self::Shape => "SH",
            Self::Eyedropper => "EY",
        }
    }

    /// Full human-readable tool name.
    pub fn label(self) -> &'static str {
        match self {
            Self::MoveTransform => "Move / Free Transform",
            Self::Marquee => "Marquee Select",
            Self::LassoSelect => "Lasso Select",
            Self::PolyLasso => "Polygonal Lasso",
            Self::MagicWand => "Magic Wand / Color Range",
            Self::Crop => "Canvas Crop",
            Self::Liquify => "Liquify Warp",
            Self::PaintBrush => "Paint Brush",
            Self::Eraser => "Eraser",
            Self::Gradient => "Gradient Tool",
            Self::PaintBucket => "Paint Bucket",
            Self::CloneStamp => "Clone Stamp",
            Self::HealBrush => "Healing Brush",
            Self::DodgeBurn => "Retouch Brush (Dodge/Burn/Blur)",
            Self::PatchMove => "Patch / Move",
            Self::PenPath => "Pen Bezier Path",
            Self::Text => "Text",
            Self::Shape => "Vector Shape",
            Self::Eyedropper => "Eyedropper",
        }
    }

    /// Single-letter ASCII shortcut label.
    pub fn shortcut(self) -> &'static str {
        match self {
            Self::MoveTransform => "V",
            Self::Marquee => "M",
            Self::LassoSelect => "L",
            Self::PolyLasso => "A",
            Self::MagicWand => "W",
            Self::Crop => "C",
            Self::Liquify => "Q",
            Self::PaintBrush => "B",
            Self::Eraser => "E",
            Self::Gradient => "G",
            Self::PaintBucket => "K",
            Self::CloneStamp => "S",
            Self::HealBrush => "J",
            Self::DodgeBurn => "O",
            Self::PatchMove => "P",
            Self::PenPath => "N",
            Self::Text => "T",
            Self::Shape => "U",
            Self::Eyedropper => "I",
        }
    }

    /// Matching `egui::Key` for single-key tool switching.
    pub fn key(self) -> Key {
        match self {
            Self::MoveTransform => Key::V,
            Self::Marquee => Key::M,
            Self::LassoSelect => Key::L,
            Self::PolyLasso => Key::A,
            Self::MagicWand => Key::W,
            Self::Crop => Key::C,
            Self::Liquify => Key::Q,
            Self::PaintBrush => Key::B,
            Self::Eraser => Key::E,
            Self::Gradient => Key::G,
            Self::PaintBucket => Key::K,
            Self::CloneStamp => Key::S,
            Self::HealBrush => Key::J,
            Self::DodgeBurn => Key::O,
            Self::PatchMove => Key::P,
            Self::PenPath => Key::N,
            Self::Text => Key::T,
            Self::Shape => Key::U,
            Self::Eyedropper => Key::I,
        }
    }
}

/// AI segmentation target requested from `app.rs` for attaching a layer mask or selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComposeAiMaskKind {
    Subject,
    Sky,
    PeopleFace,
    Depth,
}

impl ComposeAiMaskKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Subject => "AI Subject",
            Self::Sky => "AI Sky",
            Self::PeopleFace => "AI People",
            Self::Depth => "AI Depth",
        }
    }
}

/// Sub-mode for the [`ComposeTool::DodgeBurn`] tonal, saturation, and focus retouch brush.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DodgeBurnMode {
    #[default]
    Dodge,
    Burn,
    SpongeSat,
    SpongeDesat,
    Blur,
    Sharpen,
    Smudge,
}

impl DodgeBurnMode {
    pub const ALL: [Self; 7] = [
        Self::Dodge,
        Self::Burn,
        Self::SpongeSat,
        Self::SpongeDesat,
        Self::Blur,
        Self::Sharpen,
        Self::Smudge,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Dodge => "Dodge",
            Self::Burn => "Burn",
            Self::SpongeSat => "Sponge +Sat",
            Self::SpongeDesat => "Sponge -Sat",
            Self::Blur => "Blur Brush",
            Self::Sharpen => "Sharpen Brush",
            Self::Smudge => "Smudge Brush",
        }
    }
}

/// Interactive handle targeted during [`ComposeTool::MoveTransform`] drags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TransformDragHandle {
    Move,
    CornerTL,
    CornerTR,
    CornerBR,
    CornerBL,
    EdgeTop,
    EdgeRight,
    EdgeBottom,
    EdgeLeft,
    Rotate,
}

/// Interactive handle targeted during [`ComposeTool::Crop`] drags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CropDragHandle {
    Move,
    TL,
    TR,
    BR,
    BL,
    Top,
    Right,
    Bottom,
    Left,
}

/// Parameters emitted when the user triggers Generative Fill from Compose.
#[derive(Debug, Clone, PartialEq)]
pub struct ComposeGenerativeFillRequest {
    pub prompt: String,
    pub negative_prompt: String,
    pub model_id: GenerativeFillModelId,
    pub auto_select_model: bool,
    pub num_variations: usize,
    pub steps: u32,
    pub guidance_scale: f32,
    pub seed: u64,
}

/// Cross-module actions emitted by [`ComposeWorkspaceState::show`] for `app.rs`.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct ComposeViewOutput {
    pub request_ai_mask_for_layer: Option<(String, ComposeAiMaskKind)>,
    pub request_ai_sky_replacement: Option<BuiltinSkyPreset>,
    pub save_rawrcomp: bool,
    pub export_multilayer_psd: bool,
    pub import_psd: bool,
    pub import_image_layer: bool,
    pub export_flattened: bool,
    pub open_focus_stack: bool,
    pub release_gpu_memory: bool,
    pub pick_custom_sky_for_layer: Option<String>,
    pub pick_lut_for_layer: Option<String>,
    pub request_ai_selection: Option<ComposeAiMaskKind>,
    pub request_content_aware_fill: bool,
    pub request_generative_fill: Option<ComposeGenerativeFillRequest>,
    pub cancel_generative_fill: bool,
    pub download_generative_fill_model: Option<GenerativeFillModelId>,
}

impl ComposeViewOutput {
    /// Returns `true` when no cross-module action was triggered this frame.
    pub fn is_empty(&self) -> bool {
        self.request_ai_mask_for_layer.is_none()
            && self.request_ai_sky_replacement.is_none()
            && !self.save_rawrcomp
            && !self.export_multilayer_psd
            && !self.import_psd
            && !self.import_image_layer
            && !self.export_flattened
            && !self.open_focus_stack
            && !self.release_gpu_memory
            && self.pick_custom_sky_for_layer.is_none()
            && self.pick_lut_for_layer.is_none()
            && self.request_ai_selection.is_none()
            && !self.request_content_aware_fill
            && self.request_generative_fill.is_none()
            && !self.cancel_generative_fill
            && self.download_generative_fill_model.is_none()
    }
}

/// Interactive state and lazy GPU/CPU compositor for the **Compose** workspace.
pub struct ComposeWorkspaceState {
    pub doc: ComposeDocument,
    pub selected_layer_id: Option<String>,
    pub active_tool: ComposeTool,
    pub edit_mask_mode: bool,
    pub doc_dirty_since_save: bool,
    /// When `true`, another modal overlay is open and Compose single-key shortcuts are suppressed.
    pub modal_open: bool,

    // Selection & Refine Edge state (non-destructive from selection_raw)
    pub selection: Option<SelectionState>,
    selection_raw: Option<SelectionState>,
    pub selection_op: SelectionOp,
    pub marquee_ellipse: bool,
    pub wand_tolerance: f32,
    pub wand_contiguous: bool,
    pub color_range_mode: bool,
    pub color_range_fuzziness: f32,
    pub color_range_target_rgb: Option<[u8; 3]>,
    pub selection_smooth_px: f32,
    pub selection_feather_px: f32,
    pub selection_contrast: f32,
    pub selection_expand_px: i32,
    pub selection_decontaminate_amt: f32,
    pub quick_mask_mode: bool,
    quick_mask_tex: Option<TextureHandle>,
    quick_mask_dirty: bool,

    // Liquify brush parameters
    pub liquify_tool: LiquifyTool,
    pub liquify_radius_uv: f32,
    pub liquify_strength: f32,
    pub show_freeze_overlay: bool,

    // Paint / Eraser / Mask / Gradient / Bucket brush parameters
    pub brush_radius_uv: f32,
    pub brush_hardness: f32,
    pub brush_opacity: f32,
    pub fg_color: [f32; 4],
    pub bg_color: [f32; 4],
    pub mask_paint_white: bool,
    pub gradient_radial: bool,
    pub gradient_to_transparent: bool,
    pub bucket_tolerance: f32,
    pub bucket_contiguous: bool,

    // Retouch brush parameters
    pub dodge_mode: DodgeBurnMode,
    pub dodge_range: ToneRange,
    pub dodge_exposure: f32,
    pub sample_all_layers: bool,
    pub freq_sep_radius_px: f32,
    pub freq_sep_surface_blur: bool,

    // Clone / Heal / Patch / Shape parameters
    pub clone_source_uv: Option<[f32; 2]>,
    pub patch_move_mode: bool,
    pub shape_kind_idx: usize,

    // Viewport, Rulers, Guides & Crop state
    pub zoom: f32,
    pub pan: Vec2,
    pub show_before_raw: bool,
    pub show_rulers: bool,
    pub status_note: Option<String>,
    last_fit_width: f32,
    crop_draft_uv: [f32; 4],
    crop_aspect_idx: usize,
    crop_drag_handle: Option<CropDragHandle>,
    crop_drag_origin_uv: Option<[f32; 2]>,
    crop_drag_start_rect: [f32; 4],

    // Named Undo / Redo History (capped at 40 entries) + Slider staging
    history: Vec<(String, ComposeDocument)>,
    history_cursor: usize,
    pending_undo: Option<(String, ComposeDocument)>,

    // Base RAW image & lazy compositor cache
    base_width: u32,
    base_height: u32,
    base_rgba8: Vec<u8>,
    base_revision: u64,
    base_photo_path: Option<PathBuf>,
    renderer: ComposeRenderer,
    preview_tex: Option<TextureHandle>,
    last_composite_rgba8: Vec<u8>,
    last_composite_width: u32,
    last_composite_height: u32,
    dirty: bool,
    tex_dirty: bool,
    last_before_shown: bool,
    last_crop_tool_active: bool,
    last_render_ms: f32,
    doc_revision: u64,
    thumb_cache: HashMap<String, (Option<(u64, u64)>, TextureHandle)>,

    // Monotonic IDs
    next_layer_seq: u64,
    next_stroke_seq: u64,

    // Transient interactive canvas gesture state
    active_lasso: Vec<[f32; 2]>,
    active_poly_lasso: Vec<[f32; 2]>,
    marquee_drag_start_uv: Option<[f32; 2]>,
    marquee_drag_current_uv: Option<[f32; 2]>,
    gradient_drag_start_uv: Option<[f32; 2]>,
    gradient_drag_current_uv: Option<[f32; 2]>,
    active_pen_path: VectorPath,
    pen_dragging_handle: bool,
    active_stroke_prev_uv: Option<[f32; 2]>,
    active_stroke_id: Option<u64>,
    active_transform_handle: Option<TransformDragHandle>,
    active_transform_origin_uv: Option<[f32; 2]>,
    active_transform_start: LayerTransform,
    active_transform_start_angle: f32,
    snap_lines_h: Vec<f32>,
    snap_lines_v: Vec<f32>,
    patch_lasso_uv: Vec<[f32; 2]>,
    patch_drag_start_uv: Option<[f32; 2]>,
    patch_drag_current_uv: Option<[f32; 2]>,
    shape_drag_start_uv: Option<[f32; 2]>,
    shape_drag_current_uv: Option<[f32; 2]>,

    // Inspector UI state
    color_balance_zone: usize,
    curves_channel: usize,
    curves_drag_idx: Option<usize>,
    channel_mixer_tab: usize,
    sec_props_open: bool,
    sec_mask_open: bool,
    sec_effects_open: bool,
    sec_blendif_open: bool,
    sec_transform_open: bool,
    sec_filters_open: bool,
    sec_selection_open: bool,
    sec_history_open: bool,
    selection_boundary_uv: Vec<[f32; 2]>,

    // Generative Fill contextual bar & async status
    pub gen_fill_bar_open: bool,
    pub gen_fill_prompt: String,
    pub gen_fill_negative_prompt: String,
    /// `None` = Auto (matches host GPU/VRAM & installed pack); `Some(id)` = explicit override.
    pub gen_fill_model: Option<GenerativeFillModelId>,
    pub gen_fill_variations: usize,
    pub gen_fill_steps: u32,
    pub gen_fill_guidance: f32,
    pub gen_fill_seed: u64,
    pub gen_fill_running: bool,
    pub gen_fill_progress: Option<String>,
    /// Cached install state synced from `ModelManager`: `[OnnxRealisticVisionV51, SdCppFlux1FillQ4]`.
    pub gen_fill_installed: [bool; 2],
    /// Live download status text when a generative fill pack is downloading.
    pub gen_fill_downloading: Option<String>,
    /// Cached host hardware recommendation summary for tooltip/auto-tuning.
    pub gen_fill_host_summary: String,
    pub gen_fill_host_recommended: GenerativeFillModelId,
}

impl Default for ComposeWorkspaceState {
    fn default() -> Self {
        Self::new()
    }
}

impl ComposeWorkspaceState {
    /// Creates an idle Compose workspace with 0 VRAM allocated.
    pub fn new() -> Self {
        let doc = ComposeDocument::default();
        let selected_layer_id = doc.layers.first().map(|l| l.id.clone());
        let initial_history = vec![("Initial State".to_owned(), doc.clone())];
        Self {
            doc,
            selected_layer_id,
            active_tool: ComposeTool::MoveTransform,
            edit_mask_mode: false,
            doc_dirty_since_save: false,
            modal_open: false,

            selection: None,
            selection_raw: None,
            selection_op: SelectionOp::Replace,
            marquee_ellipse: false,
            wand_tolerance: 0.14,
            wand_contiguous: true,
            color_range_mode: false,
            color_range_fuzziness: 0.22,
            color_range_target_rgb: None,
            selection_smooth_px: 0.0,
            selection_feather_px: 0.0,
            selection_contrast: 0.0,
            selection_expand_px: 0,
            selection_decontaminate_amt: 0.6,
            quick_mask_mode: false,
            quick_mask_tex: None,
            quick_mask_dirty: false,

            liquify_tool: LiquifyTool::Push,
            liquify_radius_uv: 0.08,
            liquify_strength: 0.45,
            show_freeze_overlay: true,

            brush_radius_uv: 0.035,
            brush_hardness: 0.55,
            brush_opacity: 0.85,
            fg_color: [1.0, 1.0, 1.0, 1.0],
            bg_color: [0.0, 0.0, 0.0, 1.0],
            mask_paint_white: true,
            gradient_radial: false,
            gradient_to_transparent: true,
            bucket_tolerance: 0.14,
            bucket_contiguous: true,

            dodge_mode: DodgeBurnMode::Dodge,
            dodge_range: ToneRange::Midtones,
            dodge_exposure: 0.25,
            sample_all_layers: false,
            freq_sep_radius_px: 4.0,
            freq_sep_surface_blur: false,

            clone_source_uv: None,
            patch_move_mode: false,
            shape_kind_idx: 0,

            zoom: 1.0,
            pan: Vec2::ZERO,
            show_before_raw: false,
            show_rulers: false,
            status_note: None,
            last_fit_width: 512.0,
            crop_draft_uv: [0.0, 0.0, 1.0, 1.0],
            crop_aspect_idx: 0,
            crop_drag_handle: None,
            crop_drag_origin_uv: None,
            crop_drag_start_rect: [0.0, 0.0, 1.0, 1.0],

            history: initial_history,
            history_cursor: 0,
            pending_undo: None,

            base_width: 0,
            base_height: 0,
            base_rgba8: Vec::new(),
            base_revision: 0,
            base_photo_path: None,
            renderer: ComposeRenderer::new(),
            preview_tex: None,
            last_composite_rgba8: Vec::new(),
            last_composite_width: 0,
            last_composite_height: 0,
            dirty: true,
            tex_dirty: true,
            last_before_shown: false,
            last_crop_tool_active: false,
            last_render_ms: 0.0,
            doc_revision: 1,
            thumb_cache: HashMap::new(),

            next_layer_seq: 1,
            next_stroke_seq: 1,

            active_lasso: Vec::new(),
            active_poly_lasso: Vec::new(),
            marquee_drag_start_uv: None,
            marquee_drag_current_uv: None,
            gradient_drag_start_uv: None,
            gradient_drag_current_uv: None,
            active_pen_path: VectorPath::default(),
            pen_dragging_handle: false,
            active_stroke_prev_uv: None,
            active_stroke_id: None,
            active_transform_handle: None,
            active_transform_origin_uv: None,
            active_transform_start: LayerTransform::default(),
            active_transform_start_angle: 0.0,
            snap_lines_h: Vec::new(),
            snap_lines_v: Vec::new(),
            patch_lasso_uv: Vec::new(),
            patch_drag_start_uv: None,
            patch_drag_current_uv: None,
            shape_drag_start_uv: None,
            shape_drag_current_uv: None,

            color_balance_zone: 1,
            curves_channel: 0,
            curves_drag_idx: None,
            channel_mixer_tab: 0,
            sec_props_open: true,
            sec_mask_open: true,
            sec_effects_open: false,
            sec_blendif_open: false,
            sec_transform_open: false,
            sec_filters_open: false,
            sec_selection_open: false,
            sec_history_open: false,
            selection_boundary_uv: Vec::new(),

            gen_fill_bar_open: false,
            gen_fill_prompt: String::new(),
            gen_fill_negative_prompt: "blurry, out of focus, soft focus, smooth, painterly, cgi, 3d render, lowres, artifacts, smudge, haze, watermark"
                .to_owned(),
            gen_fill_model: None,
            gen_fill_variations: 3,
            gen_fill_steps: 20,
            gen_fill_guidance: 7.5,
            gen_fill_seed: 42,
            gen_fill_running: false,
            gen_fill_progress: None,
            gen_fill_installed: [false, false],
            gen_fill_downloading: None,
            gen_fill_host_summary: String::new(),
            gen_fill_host_recommended: GenerativeFillModelId::OnnxRealisticVisionV51,
        }
    }

    /// Marks the current Compose document as saved cleanly on disk.
    pub fn mark_saved(&mut self) {
        self.doc_dirty_since_save = false;
    }

    /// Returns `true` when unsaved non-default edits exist for a loaded photo.
    pub fn needs_autosave(&self) -> bool {
        self.doc_dirty_since_save
            && self.doc.base_photo_path.is_some()
            && self.doc.has_non_default_edits()
    }

    /// Returns `true` when the Compose base image matches `photo_path` and `revision`.
    pub fn is_base_synced(&self, photo_path: Option<&Path>, revision: u64) -> bool {
        self.base_width > 0
            && self.base_height > 0
            && !self.base_rgba8.is_empty()
            && self.base_revision == revision
            && self.base_photo_path.as_deref() == photo_path
    }

    /// Returns the currently loaded base image dimensions and RGBA8 buffer, if any.
    pub fn base_rgba8_slice(&self) -> Option<(u32, u32, &[u8])> {
        if self.base_width == 0 || self.base_height == 0 || self.base_rgba8.is_empty() {
            return None;
        }
        Some((self.base_width, self.base_height, &self.base_rgba8))
    }

    /// Updates the rendered Develop RAW base image.
    ///
    /// - When `photo_path` matches the currently loaded photo, preserves all existing layers,
    ///   masks, filters, liquify warps, and retouch strokes while refreshing the base pixels.
    /// - When switching to a different photo path, attempts to load `<photo>.rawrcomp` from
    ///   disk or initializes a fresh default document for the new photo.
    pub fn set_base_rgba8(
        &mut self,
        width: u32,
        height: u32,
        rgba8: Vec<u8>,
        photo_path: Option<PathBuf>,
        revision: u64,
    ) {
        let same_photo = self.base_photo_path == photo_path;
        if same_photo
            && revision != 0
            && self.base_revision == revision
            && self.base_width == width
            && self.base_height == height
            && self.base_rgba8.len() == rgba8.len()
        {
            return;
        }

        if !same_photo {
            let loaded_doc = photo_path
                .as_ref()
                .map(|p| ComposeDocument::sidecar_path_for(p))
                .and_then(|sidecar| ComposeDocument::load_from_path(&sidecar).ok());

            if let Some(mut doc) = loaded_doc {
                if doc.layers.is_empty() {
                    doc.layers.push(ComposeLayer::smart_raw_base());
                }
                doc.base_photo_path = photo_path.clone();
                self.doc = doc;
                self.status_note = Some(tr("Loaded .rawrcomp layer sidecar").to_owned());
            } else {
                let fresh = ComposeDocument {
                    base_photo_path: photo_path.clone(),
                    ..Default::default()
                };
                self.doc = fresh;
                self.status_note = None;
            }
            self.selected_layer_id = self.doc.layers.last().map(|l| l.id.clone());
            self.reset_history(tr("Initial State"));
            self.doc_dirty_since_save = false;
            self.clear_selection();
            self.clear_transient_gestures();
            self.crop_draft_uv = self.doc.canvas.crop_uv.unwrap_or([0.0, 0.0, 1.0, 1.0]);
            self.zoom = 1.0;
            self.pan = Vec2::ZERO;
            self.edit_mask_mode = false;
            self.quick_mask_mode = false;
            self.base_photo_path = photo_path;
            self.thumb_cache.clear();
            self.sync_sequence_counters();
        } else if self.doc.base_photo_path.is_none() && photo_path.is_some() {
            self.doc.base_photo_path = photo_path.clone();
            self.base_photo_path = photo_path;
        }

        let dims_changed = self.base_width != width || self.base_height != height;
        self.base_width = width;
        self.base_height = height;
        self.base_rgba8 = rgba8;
        self.base_revision = revision;
        self.renderer.bump_base_revision();
        self.dirty = true;
        self.tex_dirty = true;
        if dims_changed {
            self.quick_mask_dirty = true;
        }
        self.doc_revision = self.doc_revision.saturating_add(1);
    }

    /// Attaches an external or AI-generated [`ComposeLayerMask`] to the layer with `layer_id`.
    pub fn attach_mask_to_layer(&mut self, layer_id: &str, mask: ComposeLayerMask) {
        if let Some(idx) = self.doc.layers.iter().position(|l| l.id == layer_id) {
            self.commit_pending_undo();
            let name = self.doc.layers[idx].name.clone();
            self.doc.layers[idx].mask = Some(mask);
            self.push_history_entry(tr_format!("Attach Mask: {0}", name));
            self.status_note = Some(tr_format!("Attached mask to '{0}'", name));
        }
    }

    /// Converts an AI-generated mask into an active canvas selection.
    pub fn apply_ai_selection(&mut self, mask: ComposeLayerMask, kind: ComposeAiMaskKind) {
        if mask.width == 0 || mask.height == 0 {
            return;
        }
        let candidate = SelectionState {
            width: mask.width,
            height: mask.height,
            alpha_r8: Arc::unwrap_or_clone(mask.alpha_r8),
        };
        self.apply_selection_candidate(candidate);
        self.status_note = Some(tr_format!("{0} selection applied", tr(kind.label())));
    }

    /// Assigns a custom sky image path to a `SkyReplacement` layer.
    pub fn set_custom_sky_path_for_layer(&mut self, layer_id: &str, path: PathBuf) {
        let Some(idx) = self.doc.layers.iter().position(|l| l.id == layer_id) else {
            return;
        };
        if !matches!(
            self.doc.layers[idx].kind,
            ComposeLayerKind::SkyReplacement(_)
        ) {
            return;
        }
        self.commit_pending_undo();
        let fname = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        if let ComposeLayerKind::SkyReplacement(spec) = &mut self.doc.layers[idx].kind {
            spec.custom_sky_path = Some(path);
        }
        self.push_history_entry(tr_format!("Custom Sky: {0}", fname));
        self.status_note = Some(tr_format!("Loaded custom sky '{0}'", fname));
    }

    /// Assigns a `.cube` 3D LUT path to a `ColorLookup3D` adjustment layer.
    pub fn set_lut_path_for_layer(&mut self, layer_id: &str, path: PathBuf) {
        let Some(idx) = self.doc.layers.iter().position(|l| l.id == layer_id) else {
            return;
        };
        if !matches!(
            self.doc.layers[idx].kind,
            ComposeLayerKind::Adjustment(ComposeAdjustment::ColorLookup3D { .. })
        ) {
            return;
        }
        self.commit_pending_undo();
        let fname = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        if let ComposeLayerKind::Adjustment(ComposeAdjustment::ColorLookup3D { lut_path, .. }) =
            &mut self.doc.layers[idx].kind
        {
            *lut_path = Some(path);
        }
        self.push_history_entry(tr_format!("Load 3D LUT: {0}", fname));
        self.status_note = Some(tr_format!("Loaded 3D LUT '{0}'", fname));
    }

    /// Applies an external Content-Aware Fill result as a new top PixelLayer clipped to selection.
    pub fn apply_content_aware_fill_result(
        &mut self,
        mut filled_rgba8: Vec<u8>,
        width: u32,
        height: u32,
    ) {
        let expected = (width as usize).saturating_mul(height as usize) * 4;
        if width == 0 || height == 0 || filled_rgba8.len() != expected {
            return;
        }
        self.commit_pending_undo();
        if let Some(sel) = &self.selection {
            for y in 0..height as usize {
                let v = (y as f32 + 0.5) / height as f32;
                for x in 0..width as usize {
                    let u = (x as f32 + 0.5) / width as f32;
                    let w_sel = sample_selection_factor(Some(sel), u, v);
                    let idx = (y * width as usize + x) * 4;
                    filled_rgba8[idx + 3] =
                        f32_to_u8((f32::from(filled_rgba8[idx + 3]) / 255.0) * w_sel);
                }
            }
        }
        let id = self.alloc_layer_id("caf");
        let layer = make_layer(
            id.clone(),
            tr("Content-Aware Fill").to_owned(),
            ComposeLayerKind::PixelLayer {
                width,
                height,
                rgba8: Arc::new(filled_rgba8),
            },
        );
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr("Content-Aware Fill"));
        self.status_note = Some(tr("Applied Content-Aware Fill").to_owned());
    }

    /// Applies an AI Generative Fill result (1..=4 switchable variations) as a new non-destructive
    /// top `PixelLayer` clipped to the active selection and stored in `.rawrcomp`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_generative_fill_result(
        &mut self,
        prompt: String,
        negative_prompt: String,
        engine_label: String,
        steps: u32,
        guidance_scale: f32,
        width: u32,
        height: u32,
        raw_variants: Vec<(u64, Vec<u8>)>,
    ) {
        let expected = (width as usize).saturating_mul(height as usize) * 4;
        if width == 0 || height == 0 || raw_variants.is_empty() {
            return;
        }
        self.commit_pending_undo();

        let mut variants = Vec::with_capacity(raw_variants.len());
        for (seed, mut rgba8) in raw_variants {
            if rgba8.len() != expected {
                continue;
            }
            if let Some(sel) = &self.selection {
                for y in 0..height as usize {
                    let v = (y as f32 + 0.5) / height as f32;
                    for x in 0..width as usize {
                        let u = (x as f32 + 0.5) / width as f32;
                        let w_sel = sample_selection_factor(Some(sel), u, v);
                        let idx = (y * width as usize + x) * 4;
                        rgba8[idx + 3] = f32_to_u8((f32::from(rgba8[idx + 3]) / 255.0) * w_sel);
                    }
                }
            }
            variants.push(GenerativeFillVariant {
                seed,
                rgba8: Arc::new(rgba8),
            });
        }
        if variants.is_empty() {
            return;
        }

        let active_rgba8 = Arc::clone(&variants[0].rgba8);
        let trimmed = prompt.trim();
        let layer_name = if trimmed.is_empty() {
            tr("Generative Remove").to_owned()
        } else {
            let short: String = trimmed.chars().take(28).collect();
            if trimmed.chars().count() > 28 {
                format!("Gen Fill: {short}...")
            } else {
                format!("Gen Fill: {short}")
            }
        };
        let id = self.alloc_layer_id("genfill");
        let mut layer = make_layer(
            id.clone(),
            layer_name,
            ComposeLayerKind::PixelLayer {
                width,
                height,
                rgba8: active_rgba8,
            },
        );
        layer.generative_fill = Some(GenerativeFillLayerData {
            prompt,
            negative_prompt,
            engine_label,
            steps,
            guidance_scale,
            active_variant: 0,
            variants,
        });
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.gen_fill_seed = self.gen_fill_seed.wrapping_add(17);
        self.push_history_entry(tr("Generative Fill"));
        self.status_note = Some(tr("Applied Generative Fill").to_owned());
    }

    /// Adds a non-destructive Sky Replacement layer with an attached AI sky mask in one step.
    pub fn add_sky_replacement_layer(
        &mut self,
        preset: BuiltinSkyPreset,
        sky_mask: ComposeLayerMask,
    ) {
        self.commit_pending_undo();
        let id = self.alloc_layer_id("sky");
        let mut layer = make_layer(
            id.clone(),
            tr_format!("Sky: {0}", tr(preset.label())),
            ComposeLayerKind::SkyReplacement(SkyReplacementSpec {
                builtin_sky: preset,
                ..Default::default()
            }),
        );
        layer.mask = Some(sky_mask);
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr_format!("Add Sky: {0}", tr(preset.label())));
        self.status_note = Some(tr_format!("Added AI Sky: {0}", tr(preset.label())));
    }

    /// Adds an external image file as a non-destructive `ImageFile` layer.
    pub fn import_image_layer_from_path(&mut self, path: PathBuf) {
        self.commit_pending_undo();
        let name = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| tr("Image Layer").to_owned());
        let id = self.alloc_layer_id("img");
        let layer = make_layer(
            id.clone(),
            name.clone(),
            ComposeLayerKind::ImageFile { path },
        );
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr_format!("Import Image: {0}", name));
        self.status_note = Some(tr_format!("Imported image layer '{0}'", name));
    }

    /// Imports decoded multi-layer PSD layers as editable [`ComposeLayerKind::PixelLayer`]s,
    /// preserving clipping masks (`clip_to_below`) and `fill_opacity`.
    pub fn import_decoded_psd_layers(
        &mut self,
        width: u32,
        height: u32,
        layers: Vec<PsdLayerInput>,
    ) {
        if layers.is_empty() || width == 0 || height == 0 {
            return;
        }
        self.commit_pending_undo();

        if self.base_rgba8.is_empty() || self.base_width == 0 || self.base_height == 0 {
            self.base_width = width;
            self.base_height = height;
            self.base_rgba8 = vec![0u8; (width as usize).saturating_mul(height as usize) * 4];
            self.renderer.bump_base_revision();
        }

        let imported_count = layers.len();
        let mut last_id = None;
        for (i, psd_layer) in layers.into_iter().enumerate() {
            let id = self.alloc_layer_id("psd");
            let blend_mode = BlendMode::ALL
                .iter()
                .copied()
                .find(|m| m.psd_key() == psd_layer.blend_mode_key)
                .unwrap_or(BlendMode::Normal);
            let name = if psd_layer.name.trim().is_empty() {
                tr_format!("PSD Layer {0}", i + 1)
            } else {
                psd_layer.name
            };
            let mask = psd_layer.mask_r8.map(|alpha_r8| {
                let mut m = ComposeLayerMask::new(width, height, alpha_r8);
                m.inverted = psd_layer.mask_inverted;
                m
            });
            let mut layer = make_layer(
                id.clone(),
                name,
                ComposeLayerKind::PixelLayer {
                    width,
                    height,
                    rgba8: Arc::new(psd_layer.rgba8),
                },
            );
            layer.visible = psd_layer.visible;
            layer.blend_mode = blend_mode;
            layer.opacity = (f32::from(psd_layer.opacity) / 255.0).clamp(0.0, 1.0);
            layer.fill_opacity = (f32::from(psd_layer.fill_opacity) / 255.0).clamp(0.0, 1.0);
            layer.clip_to_below = psd_layer.clipping;
            layer.mask = mask;
            self.doc.layers.push(layer);
            last_id = Some(id);
        }

        if let Some(id) = last_id {
            self.selected_layer_id = Some(id);
        }
        self.push_history_entry(tr_format!("Import PSD ({0} layers)", imported_count));
        self.status_note = Some(tr_format!("Imported {0} PSD layer(s)", imported_count));
    }

    /// Extracts full-canvas RGBA8 layers and flattened RGB8 preview for multi-layer PSD export.
    #[cfg(test)]
    pub fn render_layers_for_psd(
        &mut self,
    ) -> Option<(u32, u32, Vec<rawr_gpu::ComposePsdLayer>, Vec<u8>)> {
        if self.base_width == 0 || self.base_height == 0 || self.base_rgba8.is_empty() {
            return None;
        }
        let (out_w, out_h, layers, merged_rgb8) = self.renderer.render_layers_for_psd(
            &self.doc,
            &self.base_rgba8,
            self.base_width,
            self.base_height,
        );
        Some((out_w, out_h, layers, merged_rgb8))
    }

    /// Returns the latest flattened RGBA8 composite, re-compositing lazily if dirty.
    #[cfg(test)]
    pub fn current_composite_rgba8(
        &mut self,
        gpu: Option<(&rawr_gpu::wgpu::Device, &rawr_gpu::wgpu::Queue)>,
    ) -> Option<(u32, u32, Vec<u8>)> {
        if self.base_width == 0 || self.base_height == 0 || self.base_rgba8.is_empty() {
            return None;
        }
        self.ensure_composited(gpu);
        let (cw, ch) = self.composite_dims();
        Some((cw, ch, self.last_composite_rgba8.clone()))
    }

    /// Returns the flattened RGBA8 composite in uncropped base-image coordinates
    /// (treating `doc.canvas` as identity so Content-Aware Fill, Magic Wand, Color Range,
    /// Layer via Copy/Cut, and Frequency Separation align 1:1 with base-space layers and
    /// selections without double-cropping or double-straightening).
    pub fn current_uncropped_composite_rgba8(
        &mut self,
        gpu: Option<(&rawr_gpu::wgpu::Device, &rawr_gpu::wgpu::Queue)>,
    ) -> Option<(u32, u32, Vec<u8>)> {
        if self.base_width == 0 || self.base_height == 0 || self.base_rgba8.is_empty() {
            return None;
        }
        let out = self.renderer.render_document_uncropped_rgba8(
            &self.doc,
            &self.base_rgba8,
            self.base_width,
            self.base_height,
            gpu,
        );
        Some((out.width, out.height, out.rgba8))
    }

    /// Immediately frees GPU compute pipelines, decoded image cache, scratch textures,
    /// composite buffers, and cached preview/thumbnail textures.
    pub fn release_gpu_resources(&mut self) {
        self.renderer.release_gpu();
        self.renderer.clear_image_cache();
        self.preview_tex = None;
        self.quick_mask_tex = None;
        self.last_composite_rgba8.clear();
        self.last_composite_rgba8.shrink_to_fit();
        self.thumb_cache.clear();
        self.dirty = true;
        self.tex_dirty = true;
        self.quick_mask_dirty = true;
    }

    /// Resets transient Compose session state and frees CPU/GPU buffers immediately
    /// (e.g. when switching photos so megabytes of history and pixel buffers are released).
    pub fn clear_session_buffers(&mut self) {
        self.doc = ComposeDocument::default();
        self.selected_layer_id = self.doc.layers.first().map(|l| l.id.clone());
        self.history.clear();
        self.history
            .push((tr("Initial State").to_owned(), self.doc.clone()));
        self.history_cursor = 0;
        self.pending_undo = None;
        self.doc_dirty_since_save = false;
        self.clear_selection();
        self.clear_transient_gestures();
        self.crop_draft_uv = [0.0, 0.0, 1.0, 1.0];
        self.edit_mask_mode = false;
        self.quick_mask_mode = false;
        self.base_width = 0;
        self.base_height = 0;
        self.base_rgba8.clear();
        self.base_rgba8.shrink_to_fit();
        self.base_revision = 0;
        self.base_photo_path = None;
        self.last_composite_width = 0;
        self.last_composite_height = 0;
        self.status_note = None;
        self.release_gpu_resources();
        self.renderer.bump_base_revision();
    }

    /// Bumps the renderer's SmartRawBase revision and marks the Compose preview dirty.
    pub fn invalidate_base_revision(&mut self) {
        self.renderer.bump_base_revision();
        self.dirty = true;
        self.tex_dirty = true;
    }

    /// Reverts the last document edit, returning `true` if a snapshot was restored.
    pub fn undo(&mut self) -> bool {
        self.commit_pending_undo();
        if self.history_cursor == 0 || self.history.is_empty() {
            return false;
        }
        let prev_canvas = self.doc.canvas.clone();
        self.history_cursor -= 1;
        self.doc = self.history[self.history_cursor].1.clone();
        self.ensure_valid_selection();
        self.clear_transient_gestures();
        self.crop_draft_uv = self.doc.canvas.crop_uv.unwrap_or([0.0, 0.0, 1.0, 1.0]);
        if self.doc.canvas != prev_canvas {
            self.quick_mask_dirty = true;
        }
        self.mark_doc_dirty();
        true
    }

    /// Re-applies the most recently undone edit, returning `true` if a snapshot was restored.
    pub fn redo(&mut self) -> bool {
        self.commit_pending_undo();
        if self.history_cursor + 1 >= self.history.len() {
            return false;
        }
        let prev_canvas = self.doc.canvas.clone();
        self.history_cursor += 1;
        self.doc = self.history[self.history_cursor].1.clone();
        self.ensure_valid_selection();
        self.clear_transient_gestures();
        self.crop_draft_uv = self.doc.canvas.crop_uv.unwrap_or([0.0, 0.0, 1.0, 1.0]);
        if self.doc.canvas != prev_canvas {
            self.quick_mask_dirty = true;
        }
        self.mark_doc_dirty();
        true
    }

    /// Jumps directly to a named entry in the history stack.
    pub fn jump_to_history(&mut self, cursor: usize) -> bool {
        self.commit_pending_undo();
        if cursor >= self.history.len() || cursor == self.history_cursor {
            return false;
        }
        let prev_canvas = self.doc.canvas.clone();
        self.history_cursor = cursor;
        self.doc = self.history[cursor].1.clone();
        self.ensure_valid_selection();
        self.clear_transient_gestures();
        self.crop_draft_uv = self.doc.canvas.crop_uv.unwrap_or([0.0, 0.0, 1.0, 1.0]);
        if self.doc.canvas != prev_canvas {
            self.quick_mask_dirty = true;
        }
        self.mark_doc_dirty();
        true
    }

    /// Returns whether at least one Undo snapshot is available.
    pub fn can_undo(&self) -> bool {
        self.history_cursor > 0 || self.pending_undo.is_some()
    }

    /// Returns whether at least one Redo snapshot is available.
    pub fn can_redo(&self) -> bool {
        self.pending_undo.is_none() && self.history_cursor + 1 < self.history.len()
    }

    /// Exposes named history snapshots for inspection and UI testing.
    #[allow(dead_code)]
    pub fn history_entries(&self) -> &[(String, ComposeDocument)] {
        &self.history
    }

    /// Returns the active cursor index within [`Self::history_entries`].
    #[allow(dead_code)]
    pub fn history_cursor(&self) -> usize {
        self.history_cursor
    }

    /// Renders the complete Compose Pixel & Layer Studio workspace.
    pub fn show(
        &mut self,
        ctx: &egui::Context,
        ui: &mut Ui,
        gpu: Option<(&rawr_gpu::wgpu::Device, &rawr_gpu::wgpu::Queue)>,
    ) -> ComposeViewOutput {
        let mut out = ComposeViewOutput::default();
        self.ensure_valid_selection();
        if !self.modal_open && !ctx.egui_wants_keyboard_input() {
            self.handle_keyboard_shortcuts(ctx);
        }

        // If a slider/drag edit was staged and the pointer is no longer held, commit ONE history entry.
        if self.pending_undo.is_some() && !ctx.input(|i| i.pointer.any_down()) {
            self.commit_pending_undo();
        }

        // Entering or leaving Crop tool switches between uncropped and cropped preview.
        let crop_tool_now = self.active_tool == ComposeTool::Crop;
        if crop_tool_now != self.last_crop_tool_active {
            if crop_tool_now {
                self.crop_draft_uv = self.doc.canvas.crop_uv.unwrap_or([0.0, 0.0, 1.0, 1.0]);
            }
            self.last_crop_tool_active = crop_tool_now;
            self.dirty = true;
            self.tex_dirty = true;
            self.quick_mask_dirty = true;
        }

        // 1. Top Tool Options Bar (30px)
        egui::Panel::top("rawr_compose_topbar")
            .exact_size(TOPBAR_HEIGHT)
            .resizable(false)
            .frame(
                egui::Frame::new()
                    .fill(theme::BG_TOPBAR)
                    .inner_margin(Margin::symmetric(8, 3))
                    .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
            )
            .show(ui, |ui| {
                self.render_top_options_bar(ui, &mut out);
            });

        // 1b. Optional Contextual Generative Fill Bar when open with a selection or running
        if self.gen_fill_bar_open && (self.selection.is_some() || self.gen_fill_running) {
            egui::Panel::top("rawr_compose_genfill_bar")
                .exact_size(34.0)
                .resizable(false)
                .frame(
                    egui::Frame::new()
                        .fill(theme::BG_PANEL)
                        .inner_margin(Margin::symmetric(8, 4))
                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
                )
                .show(ui, |ui| {
                    self.render_generative_fill_bar(ui, &mut out);
                });
        }

        // 2. Left Compact Vertical Tool Rail (46px)
        egui::Panel::left("rawr_compose_tool_rail")
            .exact_size(TOOL_RAIL_WIDTH)
            .resizable(false)
            .frame(
                egui::Frame::new()
                    .fill(theme::BG_PANEL)
                    .inner_margin(Margin::symmetric(4, 6))
                    .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
            )
            .show(ui, |ui| {
                self.render_left_tool_rail(ui);
            });

        // 3. Right Compact Darkroom Inspector (276px)
        egui::Panel::right("rawr_compose_inspector")
            .exact_size(INSPECTOR_WIDTH)
            .resizable(false)
            .frame(
                egui::Frame::new()
                    .fill(theme::BG_PANEL)
                    .inner_margin(Margin::symmetric(8, 6))
                    .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
            )
            .show(ui, |ui| {
                ScrollArea::vertical()
                    .id_salt("rawr_compose_inspector_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        self.render_right_inspector(ctx, ui, &mut out);
                    });
            });

        // Re-composite lazily right before drawing the canvas so inspector edits show this frame.
        if self.base_width > 0 && self.base_height > 0 && !self.base_rgba8.is_empty() {
            if !self.show_before_raw {
                self.ensure_composited(gpu);
            }
            if self.last_before_shown != self.show_before_raw {
                self.quick_mask_dirty = true;
            }
            if self.tex_dirty
                || self.preview_tex.is_none()
                || self.last_before_shown != self.show_before_raw
            {
                self.upload_preview_texture(ctx);
            }
            if self.quick_mask_mode && (self.quick_mask_dirty || self.quick_mask_tex.is_none()) {
                self.upload_quick_mask_texture(ctx);
            }
        }

        // Gentle marching-ants repaint timer ONLY when a selection is active.
        if self.selection.is_some() && !self.selection_boundary_uv.is_empty() {
            ctx.request_repaint_after(Duration::from_millis(120));
        }

        // 4. Center Interactive Canvas
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(theme::BG_CANVAS))
            .show(ui, |ui| {
                self.render_center_canvas(ctx, ui, gpu);
            });

        out
    }

    // ------------------------------------------------------------------------
    // History & Internal State Helpers
    // ------------------------------------------------------------------------

    fn reset_history(&mut self, label: impl Into<String>) {
        self.pending_undo = None;
        self.history.clear();
        self.history.push((label.into(), self.doc.clone()));
        self.history_cursor = 0;
    }

    fn stage_pending_undo(&mut self, label: &str, pre_doc: Option<ComposeDocument>) {
        if self.pending_undo.is_none() {
            let snap = pre_doc.unwrap_or_else(|| self.doc.clone());
            self.pending_undo = Some((label.to_owned(), snap));
        }
    }

    fn commit_pending_undo(&mut self) {
        let Some((label, pre_doc)) = self.pending_undo.take() else {
            return;
        };
        if self.doc == pre_doc {
            return;
        }
        if self.history.is_empty() {
            self.history.push((tr("Initial State").to_owned(), pre_doc));
            self.history_cursor = 0;
        } else {
            self.history.truncate(self.history_cursor + 1);
            if self.history[self.history_cursor].1 != pre_doc {
                self.history[self.history_cursor].1 = pre_doc;
            }
        }
        self.history.push((label, self.doc.clone()));
        while self.history.len() > MAX_HISTORY_ENTRIES {
            self.history.remove(0);
        }
        self.history_cursor = self.history.len() - 1;
        self.mark_doc_dirty();
    }

    fn push_history_entry(&mut self, label: impl Into<String>) {
        self.commit_pending_undo();
        if self.history.is_empty() {
            self.history
                .push((tr("Initial State").to_owned(), ComposeDocument::default()));
            self.history_cursor = 0;
        } else {
            self.history.truncate(self.history_cursor + 1);
        }
        self.history.push((label.into(), self.doc.clone()));
        while self.history.len() > MAX_HISTORY_ENTRIES {
            self.history.remove(0);
        }
        self.history_cursor = self.history.len() - 1;
        self.mark_doc_dirty();
    }

    fn mark_doc_dirty(&mut self) {
        self.dirty = true;
        self.tex_dirty = true;
        self.doc_dirty_since_save = true;
        self.doc_revision = self.doc_revision.saturating_add(1);
        self.prune_thumb_cache();
    }

    /// Removes cached thumbnail handles for layer IDs that no longer exist in `self.doc.layers`.
    fn prune_thumb_cache(&mut self) {
        if self.thumb_cache.is_empty() {
            return;
        }
        self.thumb_cache
            .retain(|id, _| self.doc.layers.iter().any(|l| l.id == *id));
    }

    /// Marks an existing layer thumbnail dirty without dropping its GPU `TextureHandle`,
    /// allowing `TextureHandle::set(...)` to reuse the allocation in-place on next draw.
    fn invalidate_layer_thumb(&mut self, layer_id: &str) {
        if let Some((cached_key, _)) = self.thumb_cache.get_mut(layer_id) {
            *cached_key = None;
        }
    }

    fn base_dims(&self) -> (u32, u32) {
        (self.base_width.max(1), self.base_height.max(1))
    }

    fn composite_dims(&self) -> (u32, u32) {
        if !self.show_before_raw && self.last_composite_width > 0 && self.last_composite_height > 0
        {
            (self.last_composite_width, self.last_composite_height)
        } else {
            (self.base_width, self.base_height)
        }
    }

    fn uncropped_sample_rgba8(
        &mut self,
        gpu: Option<(&rawr_gpu::wgpu::Device, &rawr_gpu::wgpu::Queue)>,
    ) -> (u32, u32, Vec<u8>) {
        if !self.doc.canvas.has_geometry_transform() {
            self.ensure_composited(gpu);
            let (bw, bh) = self.base_dims();
            if self.last_composite_rgba8.len() == (bw as usize * bh as usize * 4) {
                return (bw, bh, self.last_composite_rgba8.clone());
            }
            return (self.base_width, self.base_height, self.base_rgba8.clone());
        }
        if let Some(res) = self.current_uncropped_composite_rgba8(gpu) {
            res
        } else {
            (self.base_width, self.base_height, self.base_rgba8.clone())
        }
    }

    fn alloc_layer_id(&mut self, prefix: &str) -> String {
        loop {
            let candidate = format!("{prefix}_{}", self.next_layer_seq);
            self.next_layer_seq = self.next_layer_seq.saturating_add(1);
            if self.doc.layers.iter().all(|l| l.id != candidate) {
                return candidate;
            }
        }
    }

    fn alloc_stroke_id(&mut self) -> u64 {
        let id = self.next_stroke_seq;
        self.next_stroke_seq = self.next_stroke_seq.saturating_add(1);
        id
    }

    fn sync_sequence_counters(&mut self) {
        self.next_layer_seq = self.next_layer_seq.max(self.doc.layers.len() as u64 + 1);
        let max_stroke = self
            .doc
            .retouch_strokes
            .iter()
            .map(|s| s.id)
            .max()
            .unwrap_or(0);
        self.next_stroke_seq = self.next_stroke_seq.max(max_stroke.saturating_add(1));
    }

    fn ensure_valid_selection(&mut self) {
        if self.doc.layers.is_empty() {
            self.doc.layers.push(ComposeLayer::smart_raw_base());
        }
        let valid = self
            .selected_layer_id
            .as_deref()
            .is_some_and(|id| self.doc.layers.iter().any(|l| l.id == id));
        if !valid {
            self.selected_layer_id = self.doc.layers.last().map(|l| l.id.clone());
        }
    }

    fn selected_layer_index(&self) -> Option<usize> {
        let id = self.selected_layer_id.as_deref()?;
        self.doc.layers.iter().position(|l| l.id == id)
    }

    fn insert_layer_above_selected(&mut self, mut layer: ComposeLayer) {
        if let Some(idx) = self.selected_layer_index() {
            if !matches!(layer.kind, ComposeLayerKind::Group { .. }) {
                if matches!(self.doc.layers[idx].kind, ComposeLayerKind::Group { .. }) {
                    layer.parent_group_id = Some(self.doc.layers[idx].id.clone());
                } else {
                    layer.parent_group_id = self.doc.layers[idx].parent_group_id.clone();
                }
            }
            let insert_at = (idx + 1).min(self.doc.layers.len());
            self.doc.layers.insert(insert_at, layer);
        } else {
            self.doc.layers.push(layer);
        }
    }

    fn clear_selection(&mut self) {
        self.selection = None;
        self.selection_raw = None;
        self.selection_boundary_uv.clear();
        self.color_range_target_rgb = None;
        self.quick_mask_dirty = true;
    }

    fn clear_transient_gestures(&mut self) {
        self.active_lasso.clear();
        self.active_poly_lasso.clear();
        self.marquee_drag_start_uv = None;
        self.marquee_drag_current_uv = None;
        self.gradient_drag_start_uv = None;
        self.gradient_drag_current_uv = None;
        self.pen_dragging_handle = false;
        self.active_stroke_prev_uv = None;
        self.active_stroke_id = None;
        self.active_transform_handle = None;
        self.active_transform_origin_uv = None;
        self.snap_lines_h.clear();
        self.snap_lines_v.clear();
        self.patch_lasso_uv.clear();
        self.patch_drag_start_uv = None;
        self.patch_drag_current_uv = None;
        self.shape_drag_start_uv = None;
        self.shape_drag_current_uv = None;
        self.crop_drag_handle = None;
        self.crop_drag_origin_uv = None;
    }

    fn ensure_composited(
        &mut self,
        gpu: Option<(&rawr_gpu::wgpu::Device, &rawr_gpu::wgpu::Queue)>,
    ) {
        let base_pixels = (self.base_width as usize)
            .saturating_mul(self.base_height as usize)
            .saturating_mul(4);
        if base_pixels == 0 || self.base_rgba8.is_empty() {
            return;
        }
        let expected_comp = (self.last_composite_width as usize)
            .saturating_mul(self.last_composite_height as usize)
            .saturating_mul(4);
        if !self.dirty && expected_comp > 0 && self.last_composite_rgba8.len() == expected_comp {
            return;
        }
        let t0 = Instant::now();
        // While Crop tool is active, render uncropped frame so user sees the full canvas behind crop box.
        let out = if self.active_tool == ComposeTool::Crop && self.doc.canvas.crop_uv.is_some() {
            let mut preview_doc = self.doc.clone();
            preview_doc.canvas.crop_uv = None;
            self.renderer.render_document_rgba8(
                &preview_doc,
                &self.base_rgba8,
                self.base_width,
                self.base_height,
                gpu,
            )
        } else {
            self.renderer.render_document_rgba8(
                &self.doc,
                &self.base_rgba8,
                self.base_width,
                self.base_height,
                gpu,
            )
        };
        self.last_render_ms = t0.elapsed().as_secs_f32() * 1000.0;
        self.last_composite_width = out.width;
        self.last_composite_height = out.height;
        self.last_composite_rgba8 = out.rgba8;
        self.dirty = false;
        self.tex_dirty = true;
    }

    fn upload_preview_texture(&mut self, ctx: &egui::Context) {
        let (w, h, pixels): (usize, usize, &[u8]) = if self.show_before_raw {
            let w = self.base_width as usize;
            let h = self.base_height as usize;
            if w == 0 || h == 0 || self.base_rgba8.len() != w * h * 4 {
                return;
            }
            (w, h, &self.base_rgba8)
        } else if self.last_composite_width > 0
            && self.last_composite_height > 0
            && self.last_composite_rgba8.len()
                == (self.last_composite_width as usize)
                    .saturating_mul(self.last_composite_height as usize)
                    .saturating_mul(4)
        {
            (
                self.last_composite_width as usize,
                self.last_composite_height as usize,
                &self.last_composite_rgba8,
            )
        } else {
            let w = self.base_width as usize;
            let h = self.base_height as usize;
            if w == 0 || h == 0 || self.base_rgba8.len() != w * h * 4 {
                return;
            }
            (w, h, &self.base_rgba8)
        };

        let image = ColorImage::from_rgba_unmultiplied([w, h], pixels);
        if let Some(tex) = &mut self.preview_tex {
            tex.set(image, TextureOptions::LINEAR);
        } else {
            self.preview_tex =
                Some(ctx.load_texture("rawr_compose_preview", image, TextureOptions::LINEAR));
        }
        self.tex_dirty = false;
        self.last_before_shown = self.show_before_raw;
    }

    fn upload_quick_mask_texture(&mut self, ctx: &egui::Context) {
        let (tw, th) = if let Some(sel) = &self.selection {
            (sel.width.clamp(1, 512), sel.height.clamp(1, 512))
        } else {
            (
                self.base_width.clamp(1, 256),
                self.base_height.clamp(1, 256),
            )
        };
        let view_cropped = self.canvas_view_is_cropped();
        let mut rgba = vec![0u8; (tw as usize) * (th as usize) * 4];
        for y in 0..th as usize {
            let v = (y as f32 + 0.5) / th as f32;
            for x in 0..tw as usize {
                let u = (x as f32 + 0.5) / tw as f32;
                let [bu, bv] = if view_cropped {
                    rawr_gpu::cropped_uv_to_base_uv(
                        [u, v],
                        self.base_width,
                        self.base_height,
                        &self.doc.canvas,
                    )
                } else {
                    [u, v]
                };
                let sel_w = match &self.selection {
                    Some(sel) if (0.0..=1.0).contains(&bu) && (0.0..=1.0).contains(&bv) => {
                        sample_selection_factor(Some(sel), bu, bv)
                    }
                    _ => 0.0,
                };
                // Ruby-red overlay over unselected pixels (1 - sel_w).
                let overlay_a = ((1.0 - sel_w) * 125.0).round().clamp(0.0, 255.0) as u8;
                let p = (y * tw as usize + x) * 4;
                rgba[p] = 225;
                rgba[p + 1] = 28;
                rgba[p + 2] = 44;
                rgba[p + 3] = overlay_a;
            }
        }
        let image = ColorImage::from_rgba_unmultiplied([tw as usize, th as usize], &rgba);
        if let Some(tex) = &mut self.quick_mask_tex {
            tex.set(image, TextureOptions::LINEAR);
        } else {
            self.quick_mask_tex =
                Some(ctx.load_texture("rawr_compose_quick_mask", image, TextureOptions::LINEAR));
        }
        self.quick_mask_dirty = false;
    }

    fn rebuild_selection_boundary(&mut self) {
        self.selection_boundary_uv.clear();
        self.quick_mask_dirty = true;
        let Some(sel) = &self.selection else {
            return;
        };
        if sel.is_empty() || sel.width < 2 || sel.height < 2 {
            return;
        }
        let w = sel.width as usize;
        let h = sel.height as usize;
        let step_x = (w / 220).max(1);
        let step_y = (h / 220).max(1);
        let mut y = 0;
        while y < h {
            let mut x = 0;
            while x < w {
                let inside = sel.alpha_r8[y * w + x] >= 128;
                if inside {
                    let left = x == 0 || sel.alpha_r8[y * w + x.saturating_sub(step_x)] < 128;
                    let right =
                        x + step_x >= w || sel.alpha_r8[y * w + (x + step_x).min(w - 1)] < 128;
                    let up = y == 0 || sel.alpha_r8[y.saturating_sub(step_y) * w + x] < 128;
                    let down =
                        y + step_y >= h || sel.alpha_r8[(y + step_y).min(h - 1) * w + x] < 128;
                    if left || right || up || down {
                        self.selection_boundary_uv
                            .push([(x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32]);
                    }
                }
                x += step_x;
            }
            y += step_y;
        }
    }

    /// Recomputes `self.selection` non-destructively from `self.selection_raw` using the
    /// current Smooth, Feather, Contrast, and Shift Edge / Expand parameters.
    pub fn recompute_refined_selection(&mut self) {
        let Some(raw) = &self.selection_raw else {
            self.selection = None;
            self.selection_boundary_uv.clear();
            self.quick_mask_dirty = true;
            return;
        };
        let mut refined = raw.clone();
        refined.refine_edge(
            self.selection_smooth_px,
            self.selection_feather_px,
            self.selection_contrast,
            self.selection_expand_px,
        );
        if refined.is_empty() {
            self.selection = None;
            self.selection_boundary_uv.clear();
            self.quick_mask_dirty = true;
        } else {
            self.selection = Some(refined);
            self.rebuild_selection_boundary();
        }
    }

    fn apply_selection_candidate(&mut self, candidate: SelectionState) {
        let combined = match self.selection_raw.take() {
            Some(mut prev) if self.selection_op != SelectionOp::Replace => {
                prev.combine(&candidate, self.selection_op);
                prev
            }
            _ => candidate,
        };
        if combined.is_empty() {
            self.clear_selection();
        } else {
            self.selection_raw = Some(combined);
            self.recompute_refined_selection();
        }
    }

    fn zoom_to_one_to_one(&mut self) {
        let comp_w = self.composite_dims().0.max(1) as f32;
        let fit_w = self.last_fit_width.max(1.0);
        self.zoom = (comp_w / fit_w).clamp(0.15, 16.0);
        self.pan = Vec2::ZERO;
    }

    fn handle_keyboard_shortcuts(&mut self, ctx: &egui::Context) {
        if self.modal_open || ctx.egui_wants_keyboard_input() {
            return;
        }
        let mut do_undo = false;
        let mut do_redo = false;
        let mut do_deselect = false;
        let mut do_select_all = false;
        let mut do_invert_sel = false;
        let mut do_layer_via_copy = false;
        let mut do_layer_via_cut = false;
        let mut do_stamp_visible = false;
        let mut do_delete_key = false;
        let mut do_backspace_key = false;
        let mut do_enter_key = false;
        let mut do_swap_fg_bg = false;
        let mut do_reset_bw = false;
        let mut next_tool: Option<ComposeTool> = None;
        let mut toggle_before = false;
        let mut fit_view = false;
        let mut one_to_one = false;
        let mut escape_pressed = false;
        let mut radius_delta: f32 = 0.0;

        ctx.input(|i| {
            let cmd = i.modifiers.command || i.modifiers.ctrl;
            let alt = i.modifiers.alt;
            let shift = i.modifiers.shift;

            if cmd && alt && shift && i.key_pressed(Key::E) {
                do_stamp_visible = true;
                return;
            }
            if cmd && i.key_pressed(Key::Z) {
                if shift {
                    do_redo = true;
                } else {
                    do_undo = true;
                }
                return;
            }
            if cmd && i.key_pressed(Key::Y) {
                do_redo = true;
                return;
            }
            if cmd && i.key_pressed(Key::D) {
                do_deselect = true;
                return;
            }
            if cmd && i.key_pressed(Key::A) {
                do_select_all = true;
                return;
            }
            if cmd && shift && i.key_pressed(Key::I) {
                do_invert_sel = true;
                return;
            }
            if cmd && i.key_pressed(Key::J) {
                if shift {
                    do_layer_via_cut = true;
                } else {
                    do_layer_via_copy = true;
                }
                return;
            }
            if i.key_pressed(Key::Escape) {
                escape_pressed = true;
            }
            if i.key_pressed(Key::Delete) {
                do_delete_key = true;
            }
            if i.key_pressed(Key::Backspace) {
                do_backspace_key = true;
            }
            if i.key_pressed(Key::Enter) {
                do_enter_key = true;
            }
            if !cmd && !alt {
                if i.key_pressed(Key::X) {
                    do_swap_fg_bg = true;
                } else if i.key_pressed(Key::D) {
                    do_reset_bw = true;
                } else {
                    for tool in ComposeTool::ALL {
                        if i.key_pressed(tool.key()) {
                            next_tool = Some(tool);
                            break;
                        }
                    }
                }
                if i.key_pressed(Key::Backslash) {
                    toggle_before = true;
                }
                if i.key_pressed(Key::Num0) {
                    fit_view = true;
                }
                if i.key_pressed(Key::Num1) {
                    one_to_one = true;
                }
                if i.key_pressed(Key::OpenBracket) {
                    radius_delta = -0.01;
                }
                if i.key_pressed(Key::CloseBracket) {
                    radius_delta = 0.01;
                }
            }
        });

        if do_stamp_visible {
            self.stamp_visible();
        }
        if do_undo {
            self.undo();
        }
        if do_redo {
            self.redo();
        }
        if do_deselect {
            self.clear_selection();
        }
        if do_select_all && self.base_width > 0 && self.base_height > 0 {
            let (bw, bh) = self.base_dims();
            self.selection_raw = Some(SelectionState::all(bw, bh));
            self.recompute_refined_selection();
        }
        if do_invert_sel && let Some(raw) = &mut self.selection_raw {
            raw.invert();
            self.recompute_refined_selection();
        }
        if do_layer_via_copy {
            self.layer_via_copy();
        }
        if do_layer_via_cut {
            self.layer_via_cut();
        }
        if do_swap_fg_bg {
            std::mem::swap(&mut self.fg_color, &mut self.bg_color);
        }
        if do_reset_bw {
            self.fg_color = [0.0, 0.0, 0.0, 1.0];
            self.bg_color = [1.0, 1.0, 1.0, 1.0];
        }
        if let Some(tool) = next_tool {
            self.active_tool = tool;
        }
        if toggle_before {
            self.show_before_raw = !self.show_before_raw;
            self.tex_dirty = true;
            self.quick_mask_dirty = true;
        }
        if fit_view {
            self.zoom = 1.0;
            self.pan = Vec2::ZERO;
        }
        if one_to_one {
            self.zoom_to_one_to_one();
        }
        if do_enter_key {
            match self.active_tool {
                ComposeTool::PolyLasso => {
                    if self.active_poly_lasso.len() >= 3 {
                        let (bw, bh) = self.base_dims();
                        let poly = std::mem::take(&mut self.active_poly_lasso);
                        let cand = SelectionState::from_lasso(bw, bh, &poly);
                        self.apply_selection_candidate(cand);
                        self.status_note = Some(tr("Polygonal Lasso selection updated").to_owned());
                    }
                }
                ComposeTool::PenPath => {
                    if self.active_pen_path.anchors.len() >= 3 {
                        self.active_pen_path.closed = true;
                        self.status_note = Some(tr("Closed Pen Bezier path").to_owned());
                    }
                }
                ComposeTool::Crop => {
                    self.apply_crop_draft();
                }
                _ => {}
            }
        }
        if do_backspace_key {
            if self.active_tool == ComposeTool::PolyLasso && !self.active_poly_lasso.is_empty() {
                self.active_poly_lasso.pop();
            } else if self.active_tool == ComposeTool::PenPath
                && !self.active_pen_path.anchors.is_empty()
            {
                if self.active_pen_path.closed {
                    self.active_pen_path.closed = false;
                } else {
                    self.active_pen_path.anchors.pop();
                }
            } else {
                self.clear_selected_layer_or_selection();
            }
        } else if do_delete_key {
            self.clear_selected_layer_or_selection();
        }
        if escape_pressed {
            self.clear_transient_gestures();
            if self.active_tool == ComposeTool::PenPath {
                self.active_pen_path = VectorPath::default();
            }
        }
        if radius_delta.abs() > 0.0 {
            if self.active_tool == ComposeTool::Liquify {
                self.liquify_radius_uv = (self.liquify_radius_uv + radius_delta).clamp(0.01, 0.35);
            } else {
                self.brush_radius_uv = (self.brush_radius_uv + radius_delta).clamp(0.005, 0.25);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Top Tool Options Bar (30px)
    // ------------------------------------------------------------------------

    fn render_top_options_bar(&mut self, ui: &mut Ui, out: &mut ComposeViewOutput) {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.spacing_mut().slider_width = 60.0;

        ui.horizontal_centered(|ui| {
            ui.label(
                RichText::new(self.active_tool.badge())
                    .strong()
                    .monospace()
                    .size(11.0)
                    .color(Color32::WHITE),
            );
            ui.separator();

            match self.active_tool {
                ComposeTool::MoveTransform => {
                    ui.label(
                        RichText::new(tr("Drag/Handles (Shift=aspect/15d, Alt=center)"))
                            .size(10.5)
                            .color(theme::TEXT_MUTED),
                    );
                    if let Some(idx) = self.selected_layer_index()
                        && !self.doc.layers[idx].transform.is_identity()
                        && ui.small_button(tr("Reset Xform")).clicked()
                    {
                        self.commit_pending_undo();
                        self.doc.layers[idx].transform = LayerTransform::default();
                        self.push_history_entry(tr("Reset Transform"));
                    }
                }
                ComposeTool::Marquee => {
                    let shape_lbl = if self.marquee_ellipse {
                        tr("Ellipse")
                    } else {
                        tr("Rect")
                    };
                    if ui
                        .small_button(shape_lbl)
                        .on_hover_text(tr("Toggle Rectangular / Elliptical Marquee"))
                        .clicked()
                    {
                        self.marquee_ellipse = !self.marquee_ellipse;
                    }
                    self.render_selection_op_controls(ui);
                }
                ComposeTool::LassoSelect => {
                    self.render_selection_op_controls(ui);
                }
                ComposeTool::PolyLasso => {
                    self.render_selection_op_controls(ui);
                    ui.label(
                        RichText::new(tr("Click pts, Enter=close, Bksp=undo"))
                            .size(10.0)
                            .color(theme::TEXT_MUTED),
                    );
                }
                ComposeTool::MagicWand => {
                    let mode_lbl = if self.color_range_mode {
                        tr("Color Rng")
                    } else {
                        tr("Wand")
                    };
                    if ui
                        .small_button(mode_lbl)
                        .on_hover_text(tr("Switch between Magic Wand and Global Color Range"))
                        .clicked()
                    {
                        self.color_range_mode = !self.color_range_mode;
                    }
                    self.render_selection_op_controls(ui);
                    if self.color_range_mode {
                        ui.label(
                            RichText::new(tr("Fuzz"))
                                .size(10.5)
                                .color(theme::TEXT_MUTED),
                        );
                        let resp = ui.add(
                            egui::DragValue::new(&mut self.color_range_fuzziness)
                                .speed(0.005)
                                .range(0.02..=0.80)
                                .fixed_decimals(2),
                        );
                        if resp.changed()
                            && let Some(target_rgb) = self.color_range_target_rgb
                        {
                            self.apply_color_range_from_rgb(target_rgb);
                        }
                    } else {
                        ui.label(RichText::new(tr("Tol")).size(10.5).color(theme::TEXT_MUTED));
                        ui.add(
                            egui::DragValue::new(&mut self.wand_tolerance)
                                .speed(0.005)
                                .range(0.01..=0.8)
                                .fixed_decimals(2),
                        );
                        ui.checkbox(&mut self.wand_contiguous, tr("Contig"));
                    }
                }
                ComposeTool::Crop => {
                    let aspects = [tr("Free"), "1:1", "4:5", "3:2", "16:9"];
                    let prev_aspect = self.crop_aspect_idx;
                    egui::ComboBox::from_id_salt("rawr_compose_crop_aspect")
                        .selected_text(aspects[self.crop_aspect_idx.min(4)])
                        .width(58.0)
                        .show_ui(ui, |ui| {
                            for (i, lbl) in aspects.iter().enumerate() {
                                ui.selectable_value(&mut self.crop_aspect_idx, i, *lbl);
                            }
                        });
                    if self.crop_aspect_idx != prev_aspect {
                        self.enforce_crop_aspect();
                    }
                    ui.label(
                        RichText::new(tr("Angle"))
                            .size(10.5)
                            .color(theme::TEXT_MUTED),
                    );
                    let mut straighten_deg = self.doc.canvas.straighten_deg;
                    let str_resp = ui.add(
                        egui::DragValue::new(&mut straighten_deg)
                            .speed(0.2)
                            .range(-45.0..=45.0)
                            .suffix("d")
                            .fixed_decimals(1),
                    );
                    if str_resp.changed() {
                        self.stage_pending_undo(tr("Straighten Canvas"), None);
                        self.doc.canvas.straighten_deg = straighten_deg;
                        self.mark_doc_dirty();
                        self.quick_mask_dirty = true;
                    }
                    if ui
                        .small_button(tr("Apply"))
                        .on_hover_text(tr("Apply Canvas Crop (Enter)"))
                        .clicked()
                    {
                        self.apply_crop_draft();
                    }
                    if ui
                        .small_button(tr("Reset Crop"))
                        .on_hover_text(tr("Clear Canvas Crop & Straighten"))
                        .clicked()
                    {
                        self.reset_crop();
                    }
                }
                ComposeTool::Liquify => {
                    egui::ComboBox::from_id_salt("rawr_compose_liq_tool")
                        .selected_text(tr(self.liquify_tool.label()))
                        .width(80.0)
                        .show_ui(ui, |ui| {
                            for t in LiquifyTool::ALL {
                                ui.selectable_value(&mut self.liquify_tool, t, tr(t.label()));
                            }
                        });
                    ui.label(RichText::new(tr("Rad")).size(10.5).color(theme::TEXT_MUTED));
                    ui.add(
                        egui::DragValue::new(&mut self.liquify_radius_uv)
                            .speed(0.003)
                            .range(0.01..=0.35)
                            .fixed_decimals(2),
                    );
                    ui.label(RichText::new(tr("Str")).size(10.5).color(theme::TEXT_MUTED));
                    ui.add(
                        egui::DragValue::new(&mut self.liquify_strength)
                            .speed(0.01)
                            .range(0.05..=1.0)
                            .fixed_decimals(2),
                    );
                    ui.checkbox(&mut self.show_freeze_overlay, tr("Frz"));
                    if ui.small_button(tr("Clr Frz")).clicked() {
                        self.clear_active_liquify_freeze();
                    }
                    if ui.small_button(tr("Reset")).clicked() {
                        self.reset_active_liquify();
                    }
                }
                ComposeTool::PaintBrush | ComposeTool::Eraser => {
                    self.render_brush_topbar_controls(ui);
                    if self.quick_mask_mode {
                        ui.label(
                            RichText::new(tr("Quick Mask"))
                                .size(10.5)
                                .strong()
                                .color(Color32::from_rgb(235, 95, 105)),
                        );
                    } else if self.edit_mask_mode {
                        let lbl = if self.mask_paint_white {
                            tr("Mask: Reveal")
                        } else {
                            tr("Mask: Hide")
                        };
                        if ui.small_button(lbl).clicked() {
                            self.mask_paint_white = !self.mask_paint_white;
                        }
                    } else if self.active_tool == ComposeTool::PaintBrush {
                        ui.color_edit_button_rgba_unmultiplied(&mut self.fg_color);
                    }
                }
                ComposeTool::Gradient => {
                    let gtype = if self.gradient_radial {
                        tr("Radial")
                    } else {
                        tr("Linear")
                    };
                    if ui.small_button(gtype).clicked() {
                        self.gradient_radial = !self.gradient_radial;
                    }
                    let gmode = if self.gradient_to_transparent {
                        tr("FG->Trans")
                    } else {
                        tr("FG->BG")
                    };
                    if ui.small_button(gmode).clicked() {
                        self.gradient_to_transparent = !self.gradient_to_transparent;
                    }
                    ui.color_edit_button_rgba_unmultiplied(&mut self.fg_color);
                    ui.label(
                        RichText::new(tr("Drag vector on canvas"))
                            .size(10.0)
                            .color(theme::TEXT_MUTED),
                    );
                }
                ComposeTool::PaintBucket => {
                    ui.color_edit_button_rgba_unmultiplied(&mut self.fg_color);
                    ui.label(RichText::new(tr("Tol")).size(10.5).color(theme::TEXT_MUTED));
                    ui.add(
                        egui::DragValue::new(&mut self.bucket_tolerance)
                            .speed(0.005)
                            .range(0.0..=0.8)
                            .fixed_decimals(2),
                    );
                    ui.checkbox(&mut self.bucket_contiguous, tr("Contig"));
                }
                ComposeTool::CloneStamp | ComposeTool::HealBrush => {
                    self.render_brush_topbar_controls(ui);
                    let sample_lbl = if self.sample_all_layers {
                        tr("Sample: All")
                    } else {
                        tr("Sample: Current")
                    };
                    if ui
                        .small_button(sample_lbl)
                        .on_hover_text(tr("Toggle sampling Current layer vs All layers below"))
                        .clicked()
                    {
                        self.sample_all_layers = !self.sample_all_layers;
                    }
                    let hint = if let Some([su, sv]) = self.clone_source_uv {
                        tr_format!(
                            "Src {0}%,{1}%",
                            format_args!("{:.0}", su * 100.0),
                            format_args!("{:.0}", sv * 100.0)
                        )
                    } else {
                        tr("Alt-click src").to_owned()
                    };
                    ui.label(RichText::new(hint).size(10.0).color(theme::TEXT_MUTED));
                }
                ComposeTool::DodgeBurn => {
                    egui::ComboBox::from_id_salt("rawr_compose_db_mode")
                        .selected_text(tr(self.dodge_mode.label()))
                        .width(92.0)
                        .show_ui(ui, |ui| {
                            for m in DodgeBurnMode::ALL {
                                ui.selectable_value(&mut self.dodge_mode, m, tr(m.label()));
                            }
                        });
                    if matches!(self.dodge_mode, DodgeBurnMode::Dodge | DodgeBurnMode::Burn) {
                        egui::ComboBox::from_id_salt("rawr_compose_db_range")
                            .selected_text(tr(self.dodge_range.label()))
                            .width(70.0)
                            .show_ui(ui, |ui| {
                                for r in ToneRange::ALL {
                                    ui.selectable_value(&mut self.dodge_range, r, tr(r.label()));
                                }
                            });
                    }
                    ui.label(RichText::new(tr("Sz")).size(10.5).color(theme::TEXT_MUTED));
                    ui.add(
                        egui::DragValue::new(&mut self.brush_radius_uv)
                            .speed(0.002)
                            .range(0.005..=0.25)
                            .fixed_decimals(3),
                    );
                    ui.label(RichText::new(tr("Str")).size(10.5).color(theme::TEXT_MUTED));
                    ui.add(
                        egui::DragValue::new(&mut self.dodge_exposure)
                            .speed(0.01)
                            .range(0.05..=1.0)
                            .fixed_decimals(2),
                    );
                }
                ComposeTool::PatchMove => {
                    let mode_lbl = if self.patch_move_mode {
                        tr("Mode: CA Move")
                    } else {
                        tr("Mode: Patch")
                    };
                    if ui.small_button(mode_lbl).clicked() {
                        self.patch_move_mode = !self.patch_move_mode;
                    }
                    let step_hint = if self.patch_lasso_uv.len() >= 3 {
                        tr("Drag to apply (Esc cancels)")
                    } else {
                        tr("Draw lasso, then drag")
                    };
                    ui.label(RichText::new(step_hint).size(10.0).color(theme::TEXT_MUTED));
                    if !self.patch_lasso_uv.is_empty() && ui.small_button(tr("Cancel")).clicked() {
                        self.patch_lasso_uv.clear();
                    }
                }
                ComposeTool::PenPath => {
                    let has_path = self.active_pen_path.anchors.len() >= 2;
                    let can_fill = self.active_pen_path.anchors.len() >= 3;
                    if ui
                        .add_enabled(has_path, egui::Button::new(tr("-> Shape")).small())
                        .on_hover_text(tr("Convert Pen Bezier path to a Vector Shape layer"))
                        .clicked()
                    {
                        self.convert_pen_path_to_shape();
                    }
                    if ui
                        .add_enabled(can_fill, egui::Button::new(tr("-> Sel")).small())
                        .on_hover_text(tr("Convert Pen Bezier path to active selection"))
                        .clicked()
                    {
                        self.convert_pen_path_to_selection();
                    }
                    if ui
                        .add_enabled(can_fill, egui::Button::new(tr("-> Mask")).small())
                        .on_hover_text(tr("Convert Pen Bezier path to Selected Layer Mask"))
                        .clicked()
                    {
                        self.convert_pen_path_to_mask();
                    }
                    if ui
                        .add_enabled(
                            !self.active_pen_path.anchors.is_empty(),
                            egui::Button::new(tr("Clear Path")).small(),
                        )
                        .clicked()
                    {
                        self.active_pen_path = VectorPath::default();
                    }
                }
                ComposeTool::Text => {
                    ui.label(
                        RichText::new(tr("Click canvas to place/move Text"))
                            .size(10.5)
                            .color(theme::TEXT_MUTED),
                    );
                    ui.color_edit_button_rgba_unmultiplied(&mut self.fg_color);
                }
                ComposeTool::Shape => {
                    let labels = [tr("Rectangle"), tr("Ellipse"), tr("Line")];
                    egui::ComboBox::from_id_salt("rawr_compose_shape_kind")
                        .selected_text(labels[self.shape_kind_idx.min(2)])
                        .width(80.0)
                        .show_ui(ui, |ui| {
                            for (i, lbl) in labels.iter().enumerate() {
                                ui.selectable_value(&mut self.shape_kind_idx, i, *lbl);
                            }
                        });
                    ui.color_edit_button_rgba_unmultiplied(&mut self.fg_color);
                    ui.label(
                        RichText::new(tr("Drag to draw"))
                            .size(10.0)
                            .color(theme::TEXT_MUTED),
                    );
                }
                ComposeTool::Eyedropper => {
                    ui.color_edit_button_rgba_unmultiplied(&mut self.fg_color);
                    ui.label(
                        RichText::new(format!(
                            "RGB({},{},{})",
                            f32_to_u8(self.fg_color[0]),
                            f32_to_u8(self.fg_color[1]),
                            f32_to_u8(self.fg_color[2])
                        ))
                        .monospace()
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                    );
                }
            }

            // Compact selection action strip when a selection exists
            if self.selection.is_some()
                && !matches!(
                    self.active_tool,
                    ComposeTool::Liquify
                        | ComposeTool::DodgeBurn
                        | ComposeTool::CloneStamp
                        | ComposeTool::HealBrush
                        | ComposeTool::Crop
                )
            {
                ui.separator();
                if ui
                    .small_button(tr("Inv"))
                    .on_hover_text(tr("Invert Selection (Ctrl+Shift+I)"))
                    .clicked()
                {
                    if let Some(raw) = &mut self.selection_raw {
                        raw.invert();
                    }
                    self.recompute_refined_selection();
                }
                if ui
                    .small_button(tr("CA Fill"))
                    .on_hover_text(tr("Content-Aware Fill active selection"))
                    .clicked()
                {
                    out.request_content_aware_fill = true;
                }
                let gf_btn = egui::Button::new(RichText::new(tr("Gen Fill")).size(10.0).color(
                    if self.gen_fill_bar_open {
                        Color32::WHITE
                    } else {
                        theme::TEXT_PRIMARY
                    },
                ))
                .fill(if self.gen_fill_bar_open {
                    theme::ACCENT_INDIGO
                } else {
                    theme::BG_CONTROL
                })
                .small();
                if ui
                    .add(gf_btn)
                    .on_hover_text(tr(
                        "AI Generative Fill (prompted fill inside active selection)",
                    ))
                    .clicked()
                {
                    self.gen_fill_bar_open = !self.gen_fill_bar_open;
                }
                if ui
                    .small_button(tr("Desel"))
                    .on_hover_text(tr("Deselect (Ctrl+D)"))
                    .clicked()
                {
                    self.clear_selection();
                }
            }

            // Right: Rulers, View controls, Undo/Redo, and composite ms readout
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(
                    RichText::new(format!("{:.1}ms", self.last_render_ms))
                        .monospace()
                        .size(10.0)
                        .color(theme::TEXT_MUTED),
                );
                if ui
                    .add_enabled(self.can_redo(), egui::Button::new(tr("Redo")).small())
                    .on_hover_text(tr("Redo (Ctrl+Shift+Z)"))
                    .clicked()
                {
                    self.redo();
                }
                if ui
                    .add_enabled(self.can_undo(), egui::Button::new(tr("Undo")).small())
                    .on_hover_text(tr("Undo (Ctrl+Z)"))
                    .clicked()
                {
                    self.undo();
                }
                if ui
                    .small_button("1:1")
                    .on_hover_text(tr("True 100% Pixel Scale (1)"))
                    .clicked()
                {
                    self.zoom_to_one_to_one();
                }
                if ui
                    .small_button(tr("Fit"))
                    .on_hover_text(tr("Fit Canvas (0)"))
                    .clicked()
                {
                    self.zoom = 1.0;
                    self.pan = Vec2::ZERO;
                }
                let before_btn = egui::Button::new(RichText::new(tr("Before")).size(10.0).color(
                    if self.show_before_raw {
                        theme::TEXT_ON_SELECTED
                    } else {
                        theme::TEXT_PRIMARY
                    },
                ))
                .fill(if self.show_before_raw {
                    theme::BG_SELECTED_ROW
                } else {
                    theme::BG_CONTROL
                })
                .small();
                if ui
                    .add(before_btn)
                    .on_hover_text(tr("Compare original RAW base (\\)"))
                    .clicked()
                {
                    self.show_before_raw = !self.show_before_raw;
                    self.tex_dirty = true;
                    self.quick_mask_dirty = true;
                }
                let rulers_btn = egui::Button::new(RichText::new(tr("Rulers")).size(10.0).color(
                    if self.show_rulers {
                        theme::TEXT_ON_SELECTED
                    } else {
                        theme::TEXT_PRIMARY
                    },
                ))
                .fill(if self.show_rulers {
                    theme::BG_SELECTED_ROW
                } else {
                    theme::BG_CONTROL
                })
                .small();
                if ui
                    .add(rulers_btn)
                    .on_hover_text(tr("Toggle Rulers, Guides & Smart Snapping"))
                    .clicked()
                {
                    self.show_rulers = !self.show_rulers;
                }
            });
        });
    }

    fn render_selection_op_controls(&mut self, ui: &mut Ui) {
        let op_lbl = match self.selection_op {
            SelectionOp::Replace => tr("New"),
            SelectionOp::Add => tr("Add"),
            SelectionOp::Subtract => tr("Sub"),
            SelectionOp::Intersect => tr("Int"),
        };
        egui::ComboBox::from_id_salt("rawr_compose_sel_op")
            .selected_text(op_lbl)
            .width(48.0)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut self.selection_op, SelectionOp::Replace, tr("New"));
                ui.selectable_value(&mut self.selection_op, SelectionOp::Add, tr("Add"));
                ui.selectable_value(&mut self.selection_op, SelectionOp::Subtract, tr("Sub"));
                ui.selectable_value(&mut self.selection_op, SelectionOp::Intersect, tr("Int"));
            });
        ui.label(RichText::new(tr("Fth")).size(10.5).color(theme::TEXT_MUTED));
        let fth_resp = ui.add(
            egui::DragValue::new(&mut self.selection_feather_px)
                .speed(0.25)
                .range(0.0..=40.0)
                .fixed_decimals(1),
        );
        if fth_resp.changed() {
            self.recompute_refined_selection();
        }
        ui.label(RichText::new(tr("Shf")).size(10.5).color(theme::TEXT_MUTED));
        let exp_resp = ui.add(
            egui::DragValue::new(&mut self.selection_expand_px)
                .speed(1)
                .range(-24..=24),
        );
        if exp_resp.changed() {
            self.recompute_refined_selection();
        }
    }

    fn render_brush_topbar_controls(&mut self, ui: &mut Ui) {
        ui.label(RichText::new(tr("Sz")).size(10.5).color(theme::TEXT_MUTED));
        ui.add(
            egui::DragValue::new(&mut self.brush_radius_uv)
                .speed(0.002)
                .range(0.005..=0.25)
                .fixed_decimals(3),
        );
        ui.label(RichText::new(tr("Hrd")).size(10.5).color(theme::TEXT_MUTED));
        ui.add(
            egui::DragValue::new(&mut self.brush_hardness)
                .speed(0.02)
                .range(0.0..=1.0)
                .fixed_decimals(2),
        );
        ui.label(RichText::new(tr("Op")).size(10.5).color(theme::TEXT_MUTED));
        ui.add(
            egui::DragValue::new(&mut self.brush_opacity)
                .speed(0.02)
                .range(0.05..=1.0)
                .fixed_decimals(2),
        );
    }

    // ------------------------------------------------------------------------
    // Left Vertical Tool Rail (46px)
    // ------------------------------------------------------------------------

    fn render_left_tool_rail(&mut self, ui: &mut Ui) {
        ScrollArea::vertical()
            .id_salt("rawr_compose_tool_rail_scroll")
            .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden)
            .show(ui, |ui| {
                ui.vertical_centered(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    for tool in ComposeTool::ALL {
                        let active = self.active_tool == tool;
                        let fill = if active {
                            theme::BG_SELECTED_ROW
                        } else {
                            theme::BG_CONTROL
                        };
                        let fg = if active {
                            theme::TEXT_ON_SELECTED
                        } else {
                            theme::TEXT_PRIMARY
                        };
                        let btn = egui::Button::new(
                            RichText::new(tool.badge())
                                .monospace()
                                .strong()
                                .size(10.0)
                                .color(fg),
                        )
                        .fill(fill)
                        .min_size(vec2(34.0, 22.0));
                        let resp = ui.add(btn).on_hover_text(format!(
                            "{} ({})",
                            tr(tool.label()),
                            tool.shortcut()
                        ));
                        if resp.clicked() {
                            self.active_tool = tool;
                        }
                    }

                    ui.add_space(4.0);
                    ui.separator();
                    ui.add_space(3.0);

                    // FG & BG Color Swatches + Swap (X) / Default B&W (D)
                    ui.color_edit_button_rgba_unmultiplied(&mut self.fg_color)
                        .on_hover_text(tr("Foreground Color"));
                    ui.color_edit_button_rgba_unmultiplied(&mut self.bg_color)
                        .on_hover_text(tr("Background Color"));
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;
                        if ui
                            .add(
                                egui::Button::new(RichText::new("X").monospace().size(9.0))
                                    .min_size(vec2(15.0, 16.0)),
                            )
                            .on_hover_text(tr("Swap FG/BG (X)"))
                            .clicked()
                        {
                            std::mem::swap(&mut self.fg_color, &mut self.bg_color);
                        }
                        if ui
                            .add(
                                egui::Button::new(RichText::new("D").monospace().size(9.0))
                                    .min_size(vec2(15.0, 16.0)),
                            )
                            .on_hover_text(tr("Reset Black/White (D)"))
                            .clicked()
                        {
                            self.fg_color = [0.0, 0.0, 0.0, 1.0];
                            self.bg_color = [1.0, 1.0, 1.0, 1.0];
                        }
                    });

                    ui.add_space(3.0);

                    // Quick Layer Mask Paint toggle
                    let mask_btn = egui::Button::new(
                        RichText::new(tr("MK"))
                            .monospace()
                            .strong()
                            .size(9.5)
                            .color(if self.edit_mask_mode {
                                theme::TEXT_ON_SELECTED
                            } else {
                                theme::TEXT_MUTED
                            }),
                    )
                    .fill(if self.edit_mask_mode {
                        theme::BG_SELECTED_ROW
                    } else {
                        theme::BG_SURFACE
                    })
                    .min_size(vec2(34.0, 20.0));
                    if ui
                        .add(mask_btn)
                        .on_hover_text(tr("Toggle Paint on Layer Mask"))
                        .clicked()
                    {
                        self.edit_mask_mode = !self.edit_mask_mode;
                        if self.edit_mask_mode {
                            self.quick_mask_mode = false;
                        }
                    }

                    // Quick Mask (Ruby Selection Paint) toggle
                    let qm_btn = egui::Button::new(
                        RichText::new(tr("QM"))
                            .monospace()
                            .strong()
                            .size(9.5)
                            .color(if self.quick_mask_mode {
                                Color32::WHITE
                            } else {
                                theme::TEXT_MUTED
                            }),
                    )
                    .fill(if self.quick_mask_mode {
                        Color32::from_rgb(185, 38, 52)
                    } else {
                        theme::BG_SURFACE
                    })
                    .min_size(vec2(34.0, 20.0));
                    if ui
                        .add(qm_btn)
                        .on_hover_text(tr("Toggle Quick Mask (paint ruby selection directly)"))
                        .clicked()
                    {
                        self.quick_mask_mode = !self.quick_mask_mode;
                        if self.quick_mask_mode {
                            self.edit_mask_mode = false;
                            self.quick_mask_dirty = true;
                        }
                    }
                });
            });
    }

    // ------------------------------------------------------------------------
    // Right Darkroom Inspector (276px)
    // ------------------------------------------------------------------------

    fn render_right_inspector(
        &mut self,
        ctx: &egui::Context,
        ui: &mut Ui,
        out: &mut ComposeViewOutput,
    ) {
        // 1. Document Actions Row
        ui.label(
            RichText::new(tr("COMPOSE STUDIO"))
                .size(10.5)
                .strong()
                .color(theme::TEXT_MUTED),
        );
        ui.add_space(3.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            if ui
                .small_button(tr("Save"))
                .on_hover_text(tr("Save .rawrcomp layer sidecar"))
                .clicked()
            {
                out.save_rawrcomp = true;
            }
            if ui
                .small_button(tr("Open PSD"))
                .on_hover_text(tr("Import multi-layer PSD"))
                .clicked()
            {
                out.import_psd = true;
            }
            if ui
                .small_button(tr("Export PSD"))
                .on_hover_text(tr("Export multi-layer PSD"))
                .clicked()
            {
                out.export_multilayer_psd = true;
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            if ui
                .small_button(tr("Focus Stack"))
                .on_hover_text(tr("Focus stack selected bracket photos into Linear DNG"))
                .clicked()
            {
                out.open_focus_stack = true;
            }
            if ui
                .small_button(tr("Export Flat"))
                .on_hover_text(tr("Export flattened composite"))
                .clicked()
            {
                out.export_flattened = true;
            }
            if ui
                .small_button(tr("Free VRAM"))
                .on_hover_text(tr("Release Compose GPU memory"))
                .clicked()
            {
                out.release_gpu_memory = true;
            }
        });

        // Guides strip when Rulers are enabled
        if self.show_rulers {
            ui.add_space(3.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                if ui.small_button(tr("+ H Guide")).clicked() {
                    self.commit_pending_undo();
                    self.doc.canvas.guides_h.push(0.5);
                    self.push_history_entry(tr("Add H Guide"));
                }
                if ui.small_button(tr("+ V Guide")).clicked() {
                    self.commit_pending_undo();
                    self.doc.canvas.guides_v.push(0.5);
                    self.push_history_entry(tr("Add V Guide"));
                }
                if ui
                    .add_enabled(
                        !self.doc.canvas.guides_h.is_empty()
                            || !self.doc.canvas.guides_v.is_empty(),
                        egui::Button::new(tr("Clr Guides")).small(),
                    )
                    .clicked()
                {
                    self.commit_pending_undo();
                    self.doc.canvas.guides_h.clear();
                    self.doc.canvas.guides_v.clear();
                    self.push_history_entry(tr("Clear Guides"));
                }
                ui.checkbox(&mut self.doc.canvas.snap_to_guides, tr("Snap"));
            });
        }

        ui.add_space(4.0);
        ui.separator();
        ui.add_space(4.0);

        // 2. Layers Panel
        self.render_layers_panel(ctx, ui, out);

        ui.add_space(4.0);
        ui.separator();
        ui.add_space(2.0);

        // 3. Selected Layer Sections
        if let Some(sel_idx) = self.selected_layer_index() {
            if section_header(ui, tr("Layer Properties"), &mut self.sec_props_open) {
                self.render_layer_properties_editor(ui, sel_idx, out);
            }
            ui.add_space(2.0);
            if section_header(ui, tr("Layer Mask"), &mut self.sec_mask_open) {
                self.render_layer_mask_section(ui, sel_idx, out);
            }
            ui.add_space(2.0);
            let eff_title = if self.doc.layers[sel_idx].effects.is_empty() {
                tr("Layer Effects")
            } else {
                tr("Layer Effects (*)")
            };
            if section_header(ui, eff_title, &mut self.sec_effects_open) {
                self.render_layer_effects_section(ui, sel_idx);
            }
            ui.add_space(2.0);
            let bif_title = if self.doc.layers[sel_idx].blend_if.is_identity() {
                tr("Blend-If")
            } else {
                tr("Blend-If (*)")
            };
            if section_header(ui, bif_title, &mut self.sec_blendif_open) {
                self.render_blend_if_section(ui, sel_idx);
            }
            ui.add_space(2.0);
            if section_header(ui, tr("Transform"), &mut self.sec_transform_open) {
                self.render_transform_section(ui, sel_idx);
            }
            ui.add_space(2.0);
            let filter_count = self.doc.layers[sel_idx].filters.len();
            let filter_title = if filter_count > 0 {
                tr_format!("Smart Filters ({0})", filter_count)
            } else {
                tr("Smart Filters").to_owned()
            };
            if section_header(ui, &filter_title, &mut self.sec_filters_open) {
                self.render_smart_filters_section(ui, sel_idx);
            }
        }

        // 4. Selection & Refine Edge Section
        ui.add_space(2.0);
        let sel_title = if self.selection.is_some() {
            tr("Selection & Refine (*)")
        } else {
            tr("Selection & Refine")
        };
        if section_header(ui, sel_title, &mut self.sec_selection_open) {
            self.render_selection_refine_section(ui, out);
        }

        // 5. Named History Section
        ui.add_space(2.0);
        let hist_title = tr_format!(
            "History ({0}/{1})",
            self.history_cursor + 1,
            self.history.len()
        );
        if section_header(ui, &hist_title, &mut self.sec_history_open) {
            self.render_history_section(ui);
        }
    }

    fn render_layers_panel(
        &mut self,
        ctx: &egui::Context,
        ui: &mut Ui,
        out: &mut ComposeViewOutput,
    ) {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(tr_format!("LAYERS ({0})", self.doc.layers.len()))
                    .size(11.0)
                    .strong()
                    .color(Color32::WHITE),
            );
            ui.with_layout(
                Layout::right_to_left(Align::Center).with_main_wrap(true),
                |ui| {
                    let add_btn = ui.add(
                        egui::Button::new(
                            RichText::new(tr("+ Add")).size(10.5).color(Color32::WHITE),
                        )
                        .fill(theme::ACCENT_INDIGO)
                        .small(),
                    );
                    egui::Popup::menu(&add_btn).show(|ui| {
                        if ui.button(tr("Image File...")).clicked() {
                            out.import_image_layer = true;
                            ui.close();
                        }
                        if ui.button(tr("Pixel Layer")).clicked() {
                            self.add_blank_pixel_layer();
                            ui.close();
                        }
                        if ui.button(tr("Layer Group")).clicked() {
                            self.add_group_layer();
                            ui.close();
                        }
                        if ui.button(tr("Solid Fill")).clicked() {
                            self.add_solid_fill_layer();
                            ui.close();
                        }
                        if ui.button(tr("Gradient Fill")).clicked() {
                            self.add_gradient_fill_layer();
                            ui.close();
                        }
                        ui.separator();
                        if ui.button(tr("Curves")).clicked() {
                            self.add_adjustment_layer(ComposeAdjustment::Curves {
                                rgb: vec![[0.0, 0.0], [1.0, 1.0]],
                                red: Vec::new(),
                                green: Vec::new(),
                                blue: Vec::new(),
                            });
                            ui.close();
                        }
                        if ui.button(tr("Levels")).clicked() {
                            self.add_adjustment_layer(ComposeAdjustment::Levels {
                                black_in: 0.0,
                                gamma: 1.0,
                                white_in: 1.0,
                                black_out: 0.0,
                                white_out: 1.0,
                            });
                            ui.close();
                        }
                        if ui.button(tr("Exposure")).clicked() {
                            self.add_adjustment_layer(ComposeAdjustment::Exposure {
                                exposure_ev: 0.0,
                                offset: 0.0,
                                gamma: 1.0,
                            });
                            ui.close();
                        }
                        if ui.button(tr("Brightness / Contrast")).clicked() {
                            self.add_adjustment_layer(ComposeAdjustment::BrightnessContrast {
                                brightness: 0.0,
                                contrast: 0.0,
                            });
                            ui.close();
                        }
                        if ui.button(tr("Vibrance")).clicked() {
                            self.add_adjustment_layer(ComposeAdjustment::Vibrance {
                                vibrance: 0.0,
                                saturation: 0.0,
                            });
                            ui.close();
                        }
                        if ui.button(tr("Hue / Saturation")).clicked() {
                            self.add_adjustment_layer(ComposeAdjustment::HueSaturation {
                                hue_deg: 0.0,
                                saturation: 0.0,
                                lightness: 0.0,
                            });
                            ui.close();
                        }
                        if ui.button(tr("Color Balance")).clicked() {
                            self.add_adjustment_layer(ComposeAdjustment::ColorBalance {
                                shadows_rgb: [0.0; 3],
                                midtones_rgb: [0.0; 3],
                                highlights_rgb: [0.0; 3],
                            });
                            ui.close();
                        }
                        if ui.button(tr("Black & White")).clicked() {
                            self.add_adjustment_layer(ComposeAdjustment::BlackAndWhite {
                                weights_rgb: [0.299, 0.587, 0.114],
                                tint_rgb: [1.0, 0.92, 0.80],
                                tint_amount: 0.0,
                            });
                            ui.close();
                        }
                        if ui.button(tr("Gradient Map")).clicked() {
                            self.add_adjustment_layer(ComposeAdjustment::GradientMap {
                                stops: vec![
                                    GradientStop {
                                        pos: 0.0,
                                        rgba: [0.05, 0.06, 0.14, 1.0],
                                    },
                                    GradientStop {
                                        pos: 1.0,
                                        rgba: [0.98, 0.90, 0.72, 1.0],
                                    },
                                ],
                            });
                            ui.close();
                        }
                        if ui.button("3D LUT").clicked() {
                            self.add_adjustment_layer(ComposeAdjustment::ColorLookup3D {
                                lut_path: None,
                                intensity: 1.0,
                            });
                            ui.close();
                        }
                        if ui.button(tr("Channel Mixer")).clicked() {
                            self.add_adjustment_layer(ComposeAdjustment::ChannelMixer {
                                monochrome: false,
                                red_out: [1.0, 0.0, 0.0],
                                green_out: [0.0, 1.0, 0.0],
                                blue_out: [0.0, 0.0, 1.0],
                            });
                            ui.close();
                        }
                        if ui.button(tr("Photo Filter")).clicked() {
                            self.add_adjustment_layer(ComposeAdjustment::PhotoFilter {
                                color_rgb: [0.93, 0.54, 0.0],
                                density: 0.25,
                                preserve_luminosity: true,
                            });
                            ui.close();
                        }
                        if ui.button(tr("Threshold")).clicked() {
                            self.add_adjustment_layer(ComposeAdjustment::Threshold { level: 128 });
                            ui.close();
                        }
                        if ui.button(tr("Posterize")).clicked() {
                            self.add_adjustment_layer(ComposeAdjustment::Posterize { levels: 4 });
                            ui.close();
                        }
                        if ui.button(tr("Invert")).clicked() {
                            self.add_adjustment_layer(ComposeAdjustment::Invert);
                            ui.close();
                        }
                        ui.separator();
                        if ui.button(tr("Text")).clicked() {
                            self.add_text_layer([0.0, 0.0]);
                            ui.close();
                        }
                        if ui.button(tr("Shape")).clicked() {
                            self.add_shape_layer(self.shape_kind_idx, LayerTransform::default());
                            ui.close();
                        }
                        if ui.button(tr("AI Sky Replacement")).clicked() {
                            out.request_ai_sky_replacement = Some(BuiltinSkyPreset::GoldenSunset);
                            ui.close();
                        }
                    });
                    if ui
                        .small_button(tr("+ Group"))
                        .on_hover_text(tr("Create Layer Group"))
                        .clicked()
                    {
                        self.add_group_layer();
                    }
                },
            );
        });

        ui.add_space(4.0);

        // Selected layer quick controls: Blend Mode, Clip, Opacity, Fill
        if let Some(sel_idx) = self.selected_layer_index() {
            let mut blend = self.doc.layers[sel_idx].blend_mode;
            let mut clip = self.doc.layers[sel_idx].clip_to_below;
            let mut opacity_pct = self.doc.layers[sel_idx].opacity * 100.0;
            let mut fill_pct = self.doc.layers[sel_idx].fill_opacity * 100.0;

            ui.horizontal_wrapped(|ui| {
                egui::ComboBox::from_id_salt("rawr_compose_blend_mode")
                    .wrap_mode(egui::TextWrapMode::Truncate)
                    .selected_text(tr(blend.label()))
                    .width(140.0)
                    .show_ui(ui, |ui| {
                        for mode in BlendMode::ALL {
                            ui.selectable_value(&mut blend, mode, tr(mode.label()));
                        }
                    });
                if blend != self.doc.layers[sel_idx].blend_mode {
                    self.commit_pending_undo();
                    self.doc.layers[sel_idx].blend_mode = blend;
                    self.push_history_entry(tr_format!("Blend Mode: {0}", tr(blend.label())));
                }
                if ui
                    .checkbox(&mut clip, tr("Clip"))
                    .on_hover_text(tr("Clip to layer below"))
                    .changed()
                {
                    self.commit_pending_undo();
                    self.doc.layers[sel_idx].clip_to_below = clip;
                    self.push_history_entry(tr("Toggle Clipping Mask"));
                }
            });

            let op_res = widgets::darkroom_slider(
                ui,
                tr("Opacity"),
                &mut opacity_pct,
                0.0..=100.0,
                100.0,
                0,
                "%",
                TrackStyle::Neutral,
            );
            if op_res.changed {
                self.stage_pending_undo(tr("Layer Opacity"), None);
                self.doc.layers[sel_idx].opacity = (opacity_pct / 100.0).clamp(0.0, 1.0);
                self.mark_doc_dirty();
            }
            if op_res.committed {
                self.commit_pending_undo();
            }

            let fill_res = widgets::darkroom_slider(
                ui,
                tr("Fill"),
                &mut fill_pct,
                0.0..=100.0,
                100.0,
                0,
                "%",
                TrackStyle::Neutral,
            );
            if fill_res.changed {
                self.stage_pending_undo(tr("Layer Fill"), None);
                self.doc.layers[sel_idx].fill_opacity = (fill_pct / 100.0).clamp(0.0, 1.0);
                self.mark_doc_dirty();
            }
            if fill_res.committed {
                self.commit_pending_undo();
            }

            ui.add_space(2.0);

            // Stack action buttons
            let layer_count = self.doc.layers.len();
            let can_up = sel_idx + 1 < layer_count;
            let can_dn = sel_idx > 0;
            let can_merge = sel_idx > 0 && self.base_width > 0 && self.base_height > 0;
            let can_del = layer_count > 1 && !self.doc.layers[sel_idx].locked;
            let is_group = matches!(
                self.doc.layers[sel_idx].kind,
                ComposeLayerKind::Group { .. }
            );
            let in_group = self.doc.layers[sel_idx].parent_group_id.is_some();

            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                if ui
                    .add_enabled(can_up, egui::Button::new(tr("Up")).small())
                    .on_hover_text(tr("Move Layer Up"))
                    .clicked()
                {
                    self.move_selected_layer(1);
                }
                if ui
                    .add_enabled(can_dn, egui::Button::new(tr("Dn")).small())
                    .on_hover_text(tr("Move Layer Down"))
                    .clicked()
                {
                    self.move_selected_layer(-1);
                }
                if ui
                    .small_button(tr("Dup"))
                    .on_hover_text(tr("Duplicate Layer"))
                    .clicked()
                {
                    self.duplicate_selected_layer();
                }
                if ui
                    .add_enabled(can_merge, egui::Button::new(tr("Mrg")).small())
                    .on_hover_text(tr("Merge Down"))
                    .clicked()
                {
                    self.merge_selected_layer_down();
                }
                if ui
                    .add_enabled(can_del, egui::Button::new(tr("Del")).small())
                    .on_hover_text(tr("Delete Layer"))
                    .clicked()
                {
                    self.delete_selected_layer();
                }
                let more_btn = ui.small_button(tr("Ops"));
                egui::Popup::menu(&more_btn).show(|ui| {
                    if ui.button(tr("Flatten Image")).clicked() {
                        self.flatten_image();
                        ui.close();
                    }
                    if ui.button(tr("Stamp Visible (Ctrl+Alt+Shift+E)")).clicked() {
                        self.stamp_visible();
                        ui.close();
                    }
                    if ui.button(tr("Rasterize Layer")).clicked() {
                        self.rasterize_selected_layer();
                        ui.close();
                    }
                    ui.separator();
                    if ui.button(tr("Freq Sep (Frequency Separation)")).clicked() {
                        self.apply_frequency_separation();
                        ui.close();
                    }
                    if ui.button(tr("Layer via Copy (Ctrl+J)")).clicked() {
                        self.layer_via_copy();
                        ui.close();
                    }
                    if ui.button(tr("Layer via Cut (Ctrl+Shift+J)")).clicked() {
                        self.layer_via_cut();
                        ui.close();
                    }
                    ui.separator();
                    if !is_group && ui.button(tr("Into Group")).clicked() {
                        self.move_selected_into_group();
                        ui.close();
                    }
                    if in_group && ui.button(tr("Out of Group")).clicked() {
                        self.move_selected_out_of_group();
                        ui.close();
                    }
                });
            });
        }

        ui.add_space(4.0);

        // Pre-compute collapsed group IDs & parent links so hidden nested child rows stay collapsed.
        let collapsed_groups: HashMap<String, bool> = self
            .doc
            .layers
            .iter()
            .filter_map(|l| match l.kind {
                ComposeLayerKind::Group { expanded, .. } => Some((l.id.clone(), !expanded)),
                _ => None,
            })
            .collect();
        let group_parents: HashMap<String, Option<String>> = self
            .doc
            .layers
            .iter()
            .filter(|l| matches!(l.kind, ComposeLayerKind::Group { .. }))
            .map(|l| (l.id.clone(), l.parent_group_id.clone()))
            .collect();
        let display_order: Vec<usize> =
            rawr_gpu::compose_layer_tree_order_bottom_to_top(&self.doc.layers)
                .into_iter()
                .rev()
                .collect();

        // Scrollable top-to-bottom Layer Stack list with 24x24 thumbnails & collapsible Groups
        egui::Frame::new()
            .fill(theme::BG_SURFACE)
            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
            .corner_radius(CornerRadius::same(2))
            .inner_margin(Margin::same(3))
            .show(ui, |ui| {
                ScrollArea::vertical()
                    .id_salt("rawr_compose_layer_list")
                    .max_height(180.0)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let mut toggle_vis: Option<usize> = None;
                        let mut toggle_lock: Option<usize> = None;
                        let mut toggle_group_expand: Option<usize> = None;
                        let mut select_id: Option<String> = None;
                        let mut toggle_mask_edit = false;

                        for (row_idx, idx) in display_order.into_iter().enumerate() {
                            // Hide row if any ancestor group is collapsed, and compute nesting depth
                            let mut hidden = false;
                            let mut indent_depth = 0usize;
                            let mut anc = self.doc.layers[idx].parent_group_id.as_deref();
                            while let Some(pid) = anc {
                                if indent_depth >= 16 || !collapsed_groups.contains_key(pid) {
                                    break;
                                }
                                if collapsed_groups.get(pid).copied().unwrap_or(false) {
                                    hidden = true;
                                    break;
                                }
                                indent_depth += 1;
                                anc = group_parents.get(pid).and_then(|p| p.as_deref());
                            }
                            if hidden {
                                continue;
                            }

                            // Update thumbnail texture if needed for raster layers
                            let thumb_id = self.get_or_update_layer_thumb(ctx, idx);

                            let layer = &self.doc.layers[idx];
                            let selected = self.selected_layer_id.as_deref() == Some(&layer.id);
                            let row_bg = if selected {
                                theme::BG_SELECTED_ROW
                            } else if row_idx % 2 == 0 {
                                theme::BG_SURFACE
                            } else {
                                Color32::from_rgb(40, 40, 40)
                            };
                            let text_col = if selected {
                                theme::TEXT_ON_SELECTED
                            } else if layer.visible {
                                theme::TEXT_PRIMARY
                            } else {
                                theme::TEXT_MUTED
                            };

                            egui::Frame::new()
                                .fill(row_bg)
                                .corner_radius(CornerRadius::same(2))
                                .inner_margin(Margin::symmetric(4, 2))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 3.0;

                                        // Indent children nested under a group
                                        if indent_depth > 0 {
                                            ui.add_space((indent_depth as f32 * 10.0).min(40.0));
                                        }

                                        let vis_txt = if layer.visible { "V" } else { "-" };
                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new(vis_txt)
                                                        .monospace()
                                                        .size(9.5)
                                                        .color(text_col),
                                                )
                                                .frame(false)
                                                .min_size(vec2(13.0, 18.0)),
                                            )
                                            .on_hover_text(tr("Toggle Visibility"))
                                            .clicked()
                                        {
                                            toggle_vis = Some(idx);
                                        }

                                        let lock_txt = if layer.locked { "L" } else { "." };
                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new(lock_txt)
                                                        .monospace()
                                                        .size(9.5)
                                                        .color(text_col),
                                                )
                                                .frame(false)
                                                .min_size(vec2(10.0, 18.0)),
                                            )
                                            .on_hover_text(tr("Toggle Lock"))
                                            .clicked()
                                        {
                                            toggle_lock = Some(idx);
                                        }

                                        if let ComposeLayerKind::Group { expanded, .. } = layer.kind
                                        {
                                            let exp_txt = if expanded { "[v]" } else { "[>]" };
                                            if ui
                                                .add(
                                                    egui::Button::new(
                                                        RichText::new(exp_txt)
                                                            .monospace()
                                                            .size(9.0)
                                                            .color(text_col),
                                                    )
                                                    .frame(false)
                                                    .min_size(vec2(20.0, 18.0)),
                                                )
                                                .on_hover_text(tr("Expand / Collapse Group"))
                                                .clicked()
                                            {
                                                toggle_group_expand = Some(idx);
                                            }
                                        } else {
                                            // 24x24 compact layer thumbnail swatch
                                            let (t_rect, t_resp) = ui.allocate_exact_size(
                                                vec2(THUMB_SIZE as f32, THUMB_SIZE as f32),
                                                Sense::click(),
                                            );
                                            if t_resp.clicked() {
                                                select_id = Some(layer.id.clone());
                                            }
                                            paint_layer_thumbnail(
                                                ui.painter(),
                                                t_rect,
                                                &layer.kind,
                                                thumb_id,
                                            );
                                        }

                                        let prefix = if layer.clip_to_below { ">" } else { "" };
                                        let fx_mark =
                                            if !layer.effects.is_empty() { " fx" } else { "" };
                                        let label_resp = ui.add(
                                            egui::Label::new(
                                                RichText::new(format!(
                                                    "{prefix}{}{fx_mark}",
                                                    layer.name
                                                ))
                                                .size(10.5)
                                                .color(text_col),
                                            )
                                            .truncate()
                                            .sense(Sense::click()),
                                        );
                                        if label_resp.clicked() {
                                            select_id = Some(layer.id.clone());
                                        }

                                        ui.with_layout(
                                            Layout::right_to_left(Align::Center),
                                            |ui| {
                                                let tag = if layer.generative_fill.is_some() {
                                                    "GEN"
                                                } else {
                                                    layer_kind_tag(&layer.kind)
                                                };
                                                ui.label(
                                                    RichText::new(tag).monospace().size(9.0).color(
                                                        if selected {
                                                            theme::TEXT_ON_SELECTED
                                                        } else {
                                                            theme::TEXT_MUTED
                                                        },
                                                    ),
                                                );
                                                if layer.mask.is_some()
                                                    && ui
                                                        .add(
                                                            egui::Button::new(
                                                                RichText::new("[M]")
                                                                    .monospace()
                                                                    .size(9.0)
                                                                    .color(
                                                                        if selected
                                                                            && self.edit_mask_mode
                                                                        {
                                                                            Color32::from_rgb(
                                                                                230, 120, 40,
                                                                            )
                                                                        } else {
                                                                            text_col
                                                                        },
                                                                    ),
                                                            )
                                                            .frame(false),
                                                        )
                                                        .on_hover_text(tr(
                                                            "Layer Mask (click to paint mask)",
                                                        ))
                                                        .clicked()
                                                {
                                                    select_id = Some(layer.id.clone());
                                                    toggle_mask_edit = true;
                                                }
                                            },
                                        );
                                    });
                                });
                        }

                        if let Some(idx) = toggle_vis {
                            self.commit_pending_undo();
                            self.doc.layers[idx].visible = !self.doc.layers[idx].visible;
                            self.push_history_entry(tr("Toggle Visibility"));
                        }
                        if let Some(idx) = toggle_lock {
                            self.commit_pending_undo();
                            self.doc.layers[idx].locked = !self.doc.layers[idx].locked;
                            self.push_history_entry(tr("Toggle Lock"));
                        }
                        if let Some(idx) = toggle_group_expand
                            && let ComposeLayerKind::Group { expanded, .. } =
                                &mut self.doc.layers[idx].kind
                        {
                            *expanded = !*expanded;
                        }
                        if let Some(id) = select_id {
                            self.selected_layer_id = Some(id);
                            if toggle_mask_edit {
                                self.edit_mask_mode = !self.edit_mask_mode;
                            }
                        }
                    });
            });
    }

    fn layer_thumb_content_hash(&self, idx: usize) -> u64 {
        let layer = &self.doc.layers[idx];
        let mut h = DefaultHasher::new();
        match &layer.kind {
            ComposeLayerKind::SmartRawBase => {
                0u8.hash(&mut h);
                self.base_width.hash(&mut h);
                self.base_height.hash(&mut h);
                (self.base_rgba8.as_ptr() as usize).hash(&mut h);
                self.base_rgba8.len().hash(&mut h);
            }
            ComposeLayerKind::PixelLayer {
                width,
                height,
                rgba8,
            } => {
                1u8.hash(&mut h);
                width.hash(&mut h);
                height.hash(&mut h);
                (Arc::as_ptr(rgba8) as usize).hash(&mut h);
                rgba8.len().hash(&mut h);
            }
            ComposeLayerKind::SolidFill { color_rgba } => {
                2u8.hash(&mut h);
                for c in color_rgba {
                    c.to_bits().hash(&mut h);
                }
            }
            ComposeLayerKind::GradientFill {
                start_rgba,
                end_rgba,
                start_uv,
                end_uv,
                radial,
            } => {
                3u8.hash(&mut h);
                for c in start_rgba.iter().chain(end_rgba.iter()) {
                    c.to_bits().hash(&mut h);
                }
                for v in start_uv.iter().chain(end_uv.iter()) {
                    v.to_bits().hash(&mut h);
                }
                radial.hash(&mut h);
            }
            ComposeLayerKind::Adjustment(_) => {
                4u8.hash(&mut h);
            }
            ComposeLayerKind::Text(spec) => {
                5u8.hash(&mut h);
                spec.text.hash(&mut h);
                spec.font_family.hash(&mut h);
                spec.bold.hash(&mut h);
                spec.italic.hash(&mut h);
                for c in spec.color_rgba {
                    c.to_bits().hash(&mut h);
                }
            }
            ComposeLayerKind::Shape {
                fill_rgba,
                stroke_rgba,
                stroke_width_px,
                ..
            } => {
                6u8.hash(&mut h);
                for c in fill_rgba.iter().chain(stroke_rgba.iter()) {
                    c.to_bits().hash(&mut h);
                }
                stroke_width_px.to_bits().hash(&mut h);
            }
            ComposeLayerKind::SkyReplacement(spec) => {
                7u8.hash(&mut h);
                spec.builtin_sky.label().hash(&mut h);
                spec.custom_sky_path.hash(&mut h);
            }
            ComposeLayerKind::ImageFile { path } => {
                8u8.hash(&mut h);
                path.hash(&mut h);
            }
            ComposeLayerKind::Group { .. } => {
                9u8.hash(&mut h);
            }
        }
        if let Some(mask) = &layer.mask {
            true.hash(&mut h);
            mask.width.hash(&mut h);
            mask.height.hash(&mut h);
            mask.inverted.hash(&mut h);
            mask.feather_px.to_bits().hash(&mut h);
            (Arc::as_ptr(&mask.alpha_r8) as usize).hash(&mut h);
            mask.alpha_r8.len().hash(&mut h);
        } else {
            false.hash(&mut h);
        }
        h.finish()
    }

    fn get_or_update_layer_thumb(
        &mut self,
        ctx: &egui::Context,
        idx: usize,
    ) -> Option<egui::TextureId> {
        let layer_id = self.doc.layers[idx].id.clone();
        let is_raster = matches!(
            self.doc.layers[idx].kind,
            ComposeLayerKind::SmartRawBase | ComposeLayerKind::PixelLayer { .. }
        );
        if !is_raster {
            return None;
        }
        let cache_key = (self.layer_thumb_content_hash(idx), self.base_revision);
        if let Some((cached_key, tex)) = self.thumb_cache.get(&layer_id)
            && *cached_key == Some(cache_key)
        {
            return Some(tex.id());
        }
        let (src, sw, sh): (&[u8], u32, u32) = match &self.doc.layers[idx].kind {
            ComposeLayerKind::SmartRawBase => (&self.base_rgba8, self.base_width, self.base_height),
            ComposeLayerKind::PixelLayer {
                width,
                height,
                rgba8,
            } => (rgba8, *width, *height),
            _ => return None,
        };
        if sw == 0 || sh == 0 || src.len() != (sw as usize) * (sh as usize) * 4 {
            return None;
        }
        let mut thumb_rgba = vec![0u8; THUMB_SIZE * THUMB_SIZE * 4];
        for ty in 0..THUMB_SIZE {
            let sy = ((ty * sh as usize) / THUMB_SIZE).min(sh as usize - 1);
            for tx in 0..THUMB_SIZE {
                let sx = ((tx * sw as usize) / THUMB_SIZE).min(sw as usize - 1);
                let sp = (sy * sw as usize + sx) * 4;
                let dp = (ty * THUMB_SIZE + tx) * 4;
                thumb_rgba[dp..dp + 4].copy_from_slice(&src[sp..sp + 4]);
            }
        }
        let img = ColorImage::from_rgba_unmultiplied([THUMB_SIZE, THUMB_SIZE], &thumb_rgba);
        if let Some((cached_key, tex)) = self.thumb_cache.get_mut(&layer_id) {
            tex.set(img, TextureOptions::LINEAR);
            *cached_key = Some(cache_key);
            return Some(tex.id());
        }
        let tex = ctx.load_texture(
            format!("rawr_compose_thumb_{layer_id}"),
            img,
            TextureOptions::LINEAR,
        );
        let tid = tex.id();
        self.thumb_cache.insert(layer_id, (Some(cache_key), tex));
        Some(tid)
    }

    fn render_layer_properties_editor(
        &mut self,
        ui: &mut Ui,
        sel_idx: usize,
        out: &mut ComposeViewOutput,
    ) {
        let layer_id = self.doc.layers[sel_idx].id.clone();

        // Editable layer name
        let mut name_buf = self.doc.layers[sel_idx].name.clone();
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(tr("Name"))
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            );
            let resp = ui.add(
                egui::TextEdit::singleline(&mut name_buf)
                    .desired_width(ui.available_width())
                    .font(FontId::proportional(11.0)),
            );
            if resp.changed() {
                self.doc.layers[sel_idx].name = name_buf;
                self.doc_dirty_since_save = true;
            }
        });
        ui.add_space(3.0);

        let mut slider_changed = false;
        let mut slider_committed = false;
        let mut discrete_action: Option<&'static str> = None;
        let mut group_expanded_changed = false;

        let mut clear_retouch_strokes = false;
        let mut reset_liquify = false;
        let mut do_fill_rgba: Option<(&'static str, [f32; 4])> = None;
        let mut do_clear_pixels = false;
        let mut select_gen_fill_variant: Option<usize> = None;

        // Read-only / button-only kinds need zero cloning during layout.
        let mut edited_kind: Option<ComposeLayerKind> = match &self.doc.layers[sel_idx].kind {
            ComposeLayerKind::SmartRawBase => {
                ui.label(
                    RichText::new(tr_format!(
                        "RAW Base {0}x{1} | {2} retouch stroke(s)",
                        self.base_width,
                        self.base_height,
                        self.doc.retouch_strokes.len()
                    ))
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
                );
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add_enabled(
                            !self.doc.retouch_strokes.is_empty(),
                            egui::Button::new(tr("Clear Strokes")).small(),
                        )
                        .clicked()
                    {
                        clear_retouch_strokes = true;
                    }
                    if ui
                        .add_enabled(
                            !self.doc.liquify.is_identity(),
                            egui::Button::new(tr("Reset Liquify")).small(),
                        )
                        .clicked()
                    {
                        reset_liquify = true;
                    }
                });
                None
            }
            ComposeLayerKind::ImageFile { path } => {
                let fname = path
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.display().to_string());
                ui.label(
                    RichText::new(tr_format!("File: {0}", fname))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                None
            }
            ComposeLayerKind::PixelLayer { width, height, .. } => {
                if let Some(gf) = &self.doc.layers[sel_idx].generative_fill {
                    let count = gf.variants.len();
                    let active = gf.active_variant.min(count.saturating_sub(1));
                    let seed = gf.variants.get(active).map(|v| v.seed).unwrap_or(0);
                    egui::Frame::new()
                        .fill(theme::BG_CANVAS)
                        .corner_radius(CornerRadius::same(4))
                        .inner_margin(Margin::same(6))
                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 3.0;
                            ui.label(
                                RichText::new(tr("Generative Fill"))
                                    .strong()
                                    .size(10.5)
                                    .color(theme::TEXT_PRIMARY),
                            );
                            let prompt_display = if gf.prompt.trim().is_empty() {
                                tr("(Object Removal)").to_owned()
                            } else {
                                format!("\"{}\"", gf.prompt.trim())
                            };
                            ui.label(
                                RichText::new(prompt_display)
                                    .size(10.0)
                                    .color(theme::TEXT_PRIMARY),
                            );
                            ui.label(
                                RichText::new(format!("{} · Seed {seed}", gf.engine_label))
                                    .size(9.0)
                                    .color(theme::TEXT_MUTED),
                            );
                            if count > 1 {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 3.0;
                                    if ui
                                        .add_enabled(active > 0, egui::Button::new("<").small())
                                        .on_hover_text(tr("Previous variation"))
                                        .clicked()
                                    {
                                        select_gen_fill_variant = Some(active - 1);
                                    }
                                    for v_idx in 0..count {
                                        let is_cur = v_idx == active;
                                        let btn = egui::Button::new(
                                            RichText::new(format!("{}", v_idx + 1))
                                                .size(10.0)
                                                .color(if is_cur {
                                                    Color32::WHITE
                                                } else {
                                                    theme::TEXT_PRIMARY
                                                }),
                                        )
                                        .fill(if is_cur {
                                            theme::ACCENT_INDIGO
                                        } else {
                                            theme::BG_CONTROL
                                        })
                                        .small();
                                        if ui.add(btn).clicked() {
                                            select_gen_fill_variant = Some(v_idx);
                                        }
                                    }
                                    if ui
                                        .add_enabled(
                                            active + 1 < count,
                                            egui::Button::new(">").small(),
                                        )
                                        .on_hover_text(tr("Next variation"))
                                        .clicked()
                                    {
                                        select_gen_fill_variant = Some(active + 1);
                                    }
                                    ui.label(
                                        RichText::new(format!("{}/{}", active + 1, count))
                                            .monospace()
                                            .size(9.5)
                                            .color(theme::TEXT_MUTED),
                                    );
                                });
                            }
                        });
                    ui.add_space(3.0);
                }
                ui.label(
                    RichText::new(tr_format!("Pixel Layer {0}x{1}", width, height))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                let fg = self.fg_color;
                let bg = self.bg_color;
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 3.0;
                    if ui
                        .small_button(tr("Fill FG"))
                        .on_hover_text(tr("Fill selection/layer with Foreground color"))
                        .clicked()
                    {
                        do_fill_rgba = Some((tr("Fill FG"), fg));
                    }
                    if ui
                        .small_button(tr("Fill BG"))
                        .on_hover_text(tr("Fill selection/layer with Background color"))
                        .clicked()
                    {
                        do_fill_rgba = Some((tr("Fill BG"), bg));
                    }
                    if ui
                        .small_button(tr("50% Gray"))
                        .on_hover_text(tr("Fill selection/layer with 50% neutral gray"))
                        .clicked()
                    {
                        do_fill_rgba = Some((tr("Fill 50% Gray"), [0.5, 0.5, 0.5, 1.0]));
                    }
                    if ui
                        .small_button(tr("Clear"))
                        .on_hover_text(tr("Clear selection/layer to transparent"))
                        .clicked()
                    {
                        do_clear_pixels = true;
                    }
                });
                None
            }
            other => Some(other.clone()),
        };

        if let Some(ref mut kind_copy) = edited_kind {
            match kind_copy {
                ComposeLayerKind::SolidFill { color_rgba } => {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(tr("Fill Color"))
                                .size(10.5)
                                .color(theme::TEXT_MUTED),
                        );
                        if ui.color_edit_button_rgba_unmultiplied(color_rgba).changed() {
                            slider_changed = true;
                        }
                    });
                }
                ComposeLayerKind::GradientFill {
                    start_rgba,
                    end_rgba,
                    start_uv,
                    end_uv,
                    radial,
                } => {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(tr("Start"))
                                .size(10.5)
                                .color(theme::TEXT_MUTED),
                        );
                        slider_changed |=
                            ui.color_edit_button_rgba_unmultiplied(start_rgba).changed();
                        ui.label(RichText::new(tr("End")).size(10.5).color(theme::TEXT_MUTED));
                        slider_changed |=
                            ui.color_edit_button_rgba_unmultiplied(end_rgba).changed();
                        if ui.checkbox(radial, tr("Radial")).changed() {
                            discrete_action = Some(tr("Toggle Radial Gradient"));
                        }
                    });
                    let [sx, sy] = start_uv;
                    let [ex, ey] = end_uv;
                    for (lbl, val, def) in [
                        (tr("Start X"), sx, 0.5),
                        (tr("Start Y"), sy, 0.0),
                        (tr("End X"), ex, 0.5),
                        (tr("End Y"), ey, 1.0),
                    ] {
                        let r = widgets::darkroom_slider(
                            ui,
                            lbl,
                            val,
                            0.0..=1.0,
                            def,
                            2,
                            "",
                            TrackStyle::Neutral,
                        );
                        slider_changed |= r.changed;
                        slider_committed |= r.committed;
                    }
                }
                ComposeLayerKind::Adjustment(adj) => {
                    let (ch, cm) = render_adjustment_editor(
                        ui,
                        adj,
                        &layer_id,
                        &mut self.color_balance_zone,
                        &mut self.curves_channel,
                        &mut self.curves_drag_idx,
                        &mut self.channel_mixer_tab,
                        out,
                    );
                    slider_changed |= ch;
                    slider_committed |= cm;
                }
                ComposeLayerKind::Text(spec) => {
                    let (ch, cm) = render_text_editor(ui, spec);
                    slider_changed |= ch;
                    slider_committed |= cm;
                }
                ComposeLayerKind::Shape {
                    kind,
                    fill_rgba,
                    stroke_rgba,
                    stroke_width_px,
                } => {
                    let (ch, cm) =
                        render_shape_editor(ui, kind, fill_rgba, stroke_rgba, stroke_width_px);
                    slider_changed |= ch;
                    slider_committed |= cm;
                }
                ComposeLayerKind::SkyReplacement(spec) => {
                    let (ch, cm) = render_sky_editor(ui, spec, &layer_id, out);
                    slider_changed |= ch;
                    slider_committed |= cm;
                }
                ComposeLayerKind::Group {
                    pass_through,
                    expanded,
                } => {
                    ui.horizontal(|ui| {
                        if ui
                            .checkbox(pass_through, tr("Pass Through"))
                            .on_hover_text(tr("When off, isolates group blend/adjustments"))
                            .changed()
                        {
                            discrete_action = Some(tr("Group Pass Through"));
                        }
                        if ui.checkbox(expanded, tr("Expanded")).changed() {
                            group_expanded_changed = true;
                        }
                    });
                    ui.label(
                        RichText::new(tr(
                            "Use Ops -> Into Group / Out of Group to organize layers.",
                        ))
                        .size(10.0)
                        .color(theme::TEXT_MUTED),
                    );
                }
                ComposeLayerKind::SmartRawBase
                | ComposeLayerKind::ImageFile { .. }
                | ComposeLayerKind::PixelLayer { .. } => {}
            }
        }

        if let Some(v_idx) = select_gen_fill_variant {
            self.commit_pending_undo();
            if self.doc.layers[sel_idx].select_generative_fill_variant(v_idx) {
                self.push_history_entry(tr("Switch Generative Fill Variant"));
                self.status_note = Some(tr_format!(
                    "Switched to Generative Fill variation {0}",
                    v_idx + 1
                ));
            }
            return;
        }
        if let Some((label, rgba)) = do_fill_rgba {
            self.fill_selected_pixel_layer(rgba, label);
            return;
        }
        if do_clear_pixels {
            self.clear_selected_layer_or_selection();
            return;
        }
        if clear_retouch_strokes {
            self.commit_pending_undo();
            self.doc.retouch_strokes.clear();
            self.push_history_entry(tr("Clear Retouch Strokes"));
            return;
        }
        if reset_liquify {
            self.commit_pending_undo();
            self.doc.liquify.reset();
            self.push_history_entry(tr("Reset Liquify"));
            return;
        }

        if let Some(act) = discrete_action {
            self.stage_pending_undo(act, None);
            if let Some(next_kind) = edited_kind {
                self.doc.layers[sel_idx].kind = next_kind;
            }
            self.commit_pending_undo();
        } else if slider_changed {
            self.stage_pending_undo(tr("Edit Layer Properties"), None);
            if let Some(next_kind) = edited_kind {
                self.doc.layers[sel_idx].kind = next_kind;
            }
            self.mark_doc_dirty();
            if slider_committed {
                self.commit_pending_undo();
            }
        } else {
            if group_expanded_changed && let Some(next_kind) = edited_kind {
                self.doc.layers[sel_idx].kind = next_kind;
            }
            if slider_committed {
                self.commit_pending_undo();
            }
        }
    }

    fn render_layer_mask_section(
        &mut self,
        ui: &mut Ui,
        sel_idx: usize,
        out: &mut ComposeViewOutput,
    ) {
        let layer_id = self.doc.layers[sel_idx].id.clone();

        // AI Mask request buttons
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            for (kind, short) in [
                (ComposeAiMaskKind::Subject, tr("AI Subj")),
                (ComposeAiMaskKind::Sky, tr("AI Sky")),
                (ComposeAiMaskKind::PeopleFace, tr("AI Ppl")),
                (ComposeAiMaskKind::Depth, tr("AI Dpth")),
            ] {
                if ui
                    .small_button(short)
                    .on_hover_text(tr_format!("Generate {0} Mask for layer", tr(kind.label())))
                    .clicked()
                {
                    out.request_ai_mask_for_layer = Some((layer_id.clone(), kind));
                }
            }
        });

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            if ui
                .add_enabled(
                    self.selection.is_some(),
                    egui::Button::new(tr("From Sel")).small(),
                )
                .clicked()
                && let Some(sel) = &self.selection
            {
                let mask = sel.to_layer_mask();
                self.commit_pending_undo();
                self.doc.layers[sel_idx].mask = Some(mask);
                self.push_history_entry(tr("Mask from Selection"));
            }
            if ui
                .small_button(tr("Add White"))
                .on_hover_text(tr("Create reveal-all mask"))
                .clicked()
            {
                let (mw, mh) = self.default_mask_dims();
                self.commit_pending_undo();
                self.doc.layers[sel_idx].mask = Some(ComposeLayerMask::solid(mw, mh, 255));
                self.push_history_entry(tr("Add Reveal Mask"));
            }
            if ui
                .small_button(tr("Add Black"))
                .on_hover_text(tr("Create hide-all mask"))
                .clicked()
            {
                let (mw, mh) = self.default_mask_dims();
                self.commit_pending_undo();
                self.doc.layers[sel_idx].mask = Some(ComposeLayerMask::solid(mw, mh, 0));
                self.push_history_entry(tr("Add Hide Mask"));
            }
        });

        let has_mask = self.doc.layers[sel_idx].mask.is_some();
        if has_mask {
            ui.add_space(3.0);
            let mut delete_mask = false;
            let mut invert_toggled = false;
            let mut link_toggled = false;

            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                let paint_btn = egui::Button::new(
                    RichText::new(if self.edit_mask_mode {
                        tr("Painting")
                    } else {
                        tr("Paint Mask")
                    })
                    .size(10.0)
                    .color(if self.edit_mask_mode {
                        theme::TEXT_ON_SELECTED
                    } else {
                        theme::TEXT_PRIMARY
                    }),
                )
                .fill(if self.edit_mask_mode {
                    theme::BG_SELECTED_ROW
                } else {
                    theme::BG_CONTROL
                })
                .small();
                if ui.add(paint_btn).clicked() {
                    self.edit_mask_mode = !self.edit_mask_mode;
                    if self.edit_mask_mode {
                        self.quick_mask_mode = false;
                        if !matches!(
                            self.active_tool,
                            ComposeTool::PaintBrush | ComposeTool::Eraser | ComposeTool::Gradient
                        ) {
                            self.active_tool = ComposeTool::PaintBrush;
                        }
                    }
                }

                if let Some(mask) = &mut self.doc.layers[sel_idx].mask
                    && ui.checkbox(&mut mask.inverted, tr("Inv")).changed()
                {
                    invert_toggled = true;
                }
                if ui
                    .checkbox(&mut self.doc.layers[sel_idx].mask_linked, tr("Link"))
                    .on_hover_text(tr("Link Mask to Layer Transform"))
                    .changed()
                {
                    link_toggled = true;
                }
                if ui.small_button(tr("Del")).clicked() {
                    delete_mask = true;
                }
            });

            let mut fth_res = widgets::SliderResult::default();
            let mut feather_px = self.doc.layers[sel_idx]
                .mask
                .as_ref()
                .map_or(0.0, |m| m.feather_px);
            if self.doc.layers[sel_idx].mask.is_some() {
                fth_res = widgets::darkroom_slider(
                    ui,
                    tr("Feather"),
                    &mut feather_px,
                    0.0..=64.0,
                    0.0,
                    1,
                    "px",
                    TrackStyle::Neutral,
                );
            }

            if delete_mask {
                self.commit_pending_undo();
                self.doc.layers[sel_idx].mask = None;
                self.edit_mask_mode = false;
                self.push_history_entry(tr("Delete Mask"));
            } else if invert_toggled {
                self.push_history_entry(tr("Invert Mask"));
            } else if link_toggled {
                self.push_history_entry(tr("Toggle Link Mask"));
            } else if fth_res.changed {
                self.stage_pending_undo(tr("Mask Feather"), None);
                if let Some(mask) = &mut self.doc.layers[sel_idx].mask {
                    mask.feather_px = feather_px;
                }
                self.mark_doc_dirty();
                if fth_res.committed {
                    self.commit_pending_undo();
                }
            } else if fth_res.committed {
                self.commit_pending_undo();
            }
        }
    }

    fn render_layer_effects_section(&mut self, ui: &mut Ui, sel_idx: usize) {
        let mut eff = self.doc.layers[sel_idx].effects;
        let mut changed = false;
        let mut committed = false;
        let mut toggled = false;

        // 1. Drop Shadow
        ui.horizontal(|ui| {
            toggled |= ui
                .checkbox(&mut eff.drop_shadow.enabled, tr("Drop Shadow"))
                .changed();
            if eff.drop_shadow.enabled {
                changed |= ui
                    .color_edit_button_rgba_unmultiplied(&mut eff.drop_shadow.color_rgba)
                    .changed();
            }
        });
        if eff.drop_shadow.enabled {
            let mut op = eff.drop_shadow.opacity * 100.0;
            let r = widgets::darkroom_slider(
                ui,
                tr("Opacity"),
                &mut op,
                0.0..=100.0,
                75.0,
                0,
                "%",
                TrackStyle::Neutral,
            );
            if r.changed {
                eff.drop_shadow.opacity = (op / 100.0).clamp(0.0, 1.0);
            }
            changed |= r.changed;
            committed |= r.committed;
            let [off_x, off_y] = &mut eff.drop_shadow.offset_px;
            for (lbl, v, range, def) in [
                (tr("Blur"), &mut eff.drop_shadow.blur_px, 0.0..=64.0, 8.0),
                (
                    tr("Spread"),
                    &mut eff.drop_shadow.spread_px,
                    0.0..=32.0,
                    0.0,
                ),
                (tr("Off X"), off_x, -64.0..=64.0, 4.0),
                (tr("Off Y"), off_y, -64.0..=64.0, 4.0),
            ] {
                let r =
                    widgets::darkroom_slider(ui, lbl, v, range, def, 1, "px", TrackStyle::Neutral);
                changed |= r.changed;
                committed |= r.committed;
            }
        }

        // 2. Outer Glow
        ui.horizontal(|ui| {
            toggled |= ui
                .checkbox(&mut eff.outer_glow.enabled, tr("Outer Glow"))
                .changed();
            if eff.outer_glow.enabled {
                changed |= ui
                    .color_edit_button_rgba_unmultiplied(&mut eff.outer_glow.color_rgba)
                    .changed();
            }
        });
        if eff.outer_glow.enabled {
            let mut op = eff.outer_glow.opacity * 100.0;
            let r = widgets::darkroom_slider(
                ui,
                tr("Opacity"),
                &mut op,
                0.0..=100.0,
                75.0,
                0,
                "%",
                TrackStyle::Neutral,
            );
            if r.changed {
                eff.outer_glow.opacity = (op / 100.0).clamp(0.0, 1.0);
            }
            changed |= r.changed;
            committed |= r.committed;
            let r = widgets::darkroom_slider(
                ui,
                tr("Blur"),
                &mut eff.outer_glow.blur_px,
                0.0..=64.0,
                12.0,
                1,
                "px",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
            let r = widgets::darkroom_slider(
                ui,
                tr("Spread"),
                &mut eff.outer_glow.spread_px,
                0.0..=32.0,
                0.0,
                1,
                "px",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
        }

        // 3. Inner Glow
        ui.horizontal(|ui| {
            toggled |= ui
                .checkbox(&mut eff.inner_glow.enabled, tr("Inner Glow"))
                .changed();
            if eff.inner_glow.enabled {
                changed |= ui
                    .color_edit_button_rgba_unmultiplied(&mut eff.inner_glow.color_rgba)
                    .changed();
            }
        });
        if eff.inner_glow.enabled {
            let mut op = eff.inner_glow.opacity * 100.0;
            let r = widgets::darkroom_slider(
                ui,
                tr("Opacity"),
                &mut op,
                0.0..=100.0,
                50.0,
                0,
                "%",
                TrackStyle::Neutral,
            );
            if r.changed {
                eff.inner_glow.opacity = (op / 100.0).clamp(0.0, 1.0);
            }
            changed |= r.changed;
            committed |= r.committed;
            let r = widgets::darkroom_slider(
                ui,
                tr("Blur"),
                &mut eff.inner_glow.blur_px,
                0.0..=64.0,
                10.0,
                1,
                "px",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
        }

        // 4. Stroke
        ui.horizontal(|ui| {
            toggled |= ui.checkbox(&mut eff.stroke.enabled, tr("Stroke")).changed();
            if eff.stroke.enabled {
                changed |= ui
                    .color_edit_button_rgba_unmultiplied(&mut eff.stroke.color_rgba)
                    .changed();
            }
        });
        if eff.stroke.enabled {
            let mut op = eff.stroke.opacity * 100.0;
            let r = widgets::darkroom_slider(
                ui,
                tr("Opacity"),
                &mut op,
                0.0..=100.0,
                100.0,
                0,
                "%",
                TrackStyle::Neutral,
            );
            if r.changed {
                eff.stroke.opacity = (op / 100.0).clamp(0.0, 1.0);
            }
            changed |= r.changed;
            committed |= r.committed;
            let r = widgets::darkroom_slider(
                ui,
                tr("Width"),
                &mut eff.stroke.width_px,
                0.5..=32.0,
                2.0,
                1,
                "px",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
        }

        // 5. Color Overlay
        ui.horizontal(|ui| {
            toggled |= ui
                .checkbox(&mut eff.color_overlay.enabled, tr("Color Overlay"))
                .changed();
            if eff.color_overlay.enabled {
                changed |= ui
                    .color_edit_button_rgba_unmultiplied(&mut eff.color_overlay.color_rgba)
                    .changed();
            }
        });
        if eff.color_overlay.enabled {
            let mut op = eff.color_overlay.opacity * 100.0;
            let r = widgets::darkroom_slider(
                ui,
                tr("Opacity"),
                &mut op,
                0.0..=100.0,
                50.0,
                0,
                "%",
                TrackStyle::Neutral,
            );
            if r.changed {
                eff.color_overlay.opacity = (op / 100.0).clamp(0.0, 1.0);
            }
            changed |= r.changed;
            committed |= r.committed;
        }

        if toggled {
            self.stage_pending_undo(tr("Toggle Layer Effect"), None);
            self.doc.layers[sel_idx].effects = eff;
            self.commit_pending_undo();
        } else if changed {
            self.stage_pending_undo(tr("Layer Effects"), None);
            self.doc.layers[sel_idx].effects = eff;
            self.mark_doc_dirty();
            if committed {
                self.commit_pending_undo();
            }
        } else if committed {
            self.commit_pending_undo();
        }
    }

    fn render_blend_if_section(&mut self, ui: &mut Ui, sel_idx: usize) {
        let mut bif = self.doc.layers[sel_idx].blend_if;
        let mut changed = false;
        let mut committed = false;
        let mut reset_clicked = false;

        ui.horizontal(|ui| {
            ui.label(
                RichText::new(tr("Channel"))
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            );
            egui::ComboBox::from_id_salt("rawr_compose_blendif_ch")
                .selected_text(tr(bif.channel.label()))
                .width(76.0)
                .show_ui(ui, |ui| {
                    for ch in BlendIfChannel::ALL {
                        if ui
                            .selectable_value(&mut bif.channel, ch, tr(ch.label()))
                            .changed()
                        {
                            changed = true;
                            committed = true;
                        }
                    }
                });
            if ui.small_button(tr("Reset")).clicked() {
                bif = BlendIfSettings::default();
                reset_clicked = true;
            }
        });

        let mut edit_split =
            |ui: &mut Ui, label_lo: &str, label_hi: &str, pair: &mut [f32; 2], def: f32| {
                let mut lo = pair[0] * 255.0;
                let mut hi = pair[1] * 255.0;
                let r1 = widgets::darkroom_slider(
                    ui,
                    label_lo,
                    &mut lo,
                    0.0..=255.0,
                    def * 255.0,
                    0,
                    "",
                    TrackStyle::Neutral,
                );
                let r2 = widgets::darkroom_slider(
                    ui,
                    label_hi,
                    &mut hi,
                    0.0..=255.0,
                    def * 255.0,
                    0,
                    "",
                    TrackStyle::Neutral,
                );
                if r1.changed {
                    hi = hi.max(lo);
                    *pair = [(lo / 255.0).clamp(0.0, 1.0), (hi / 255.0).clamp(0.0, 1.0)];
                    changed = true;
                }
                if r2.changed {
                    lo = lo.min(hi);
                    *pair = [(lo / 255.0).clamp(0.0, 1.0), (hi / 255.0).clamp(0.0, 1.0)];
                    changed = true;
                }
                committed |= r1.committed || r2.committed;
            };

        ui.label(
            RichText::new(tr("This Layer"))
                .size(10.0)
                .color(theme::TEXT_MUTED),
        );
        edit_split(ui, tr("Blk Lo"), tr("Blk Hi"), &mut bif.this_black, 0.0);
        edit_split(ui, tr("Wht Lo"), tr("Wht Hi"), &mut bif.this_white, 1.0);
        ui.label(
            RichText::new(tr("Underlying Layer"))
                .size(10.0)
                .color(theme::TEXT_MUTED),
        );
        edit_split(
            ui,
            tr("Blk Lo"),
            tr("Blk Hi"),
            &mut bif.underlying_black,
            0.0,
        );
        edit_split(
            ui,
            tr("Wht Lo"),
            tr("Wht Hi"),
            &mut bif.underlying_white,
            1.0,
        );

        if reset_clicked {
            self.stage_pending_undo(tr("Reset Blend-If"), None);
            self.doc.layers[sel_idx].blend_if = bif;
            self.commit_pending_undo();
        } else if changed {
            self.stage_pending_undo(tr("Blend-If"), None);
            self.doc.layers[sel_idx].blend_if = bif;
            self.mark_doc_dirty();
            if committed {
                self.commit_pending_undo();
            }
        } else if committed {
            self.commit_pending_undo();
        }
    }

    fn render_transform_section(&mut self, ui: &mut Ui, sel_idx: usize) {
        let mut xform = self.doc.layers[sel_idx].transform;
        let mut changed = false;
        let mut committed = false;
        let mut discrete: Option<&'static str> = None;

        let [ox, oy] = &mut xform.offset_uv;
        let [sx, sy] = &mut xform.scale;
        let [kx, ky] = &mut xform.skew;
        for (lbl, v, range, def, dec, unit) in [
            (tr("Offset X"), ox, -1.0..=1.0, 0.0, 2, ""),
            (tr("Offset Y"), oy, -1.0..=1.0, 0.0, 2, ""),
            (tr("Scale X"), sx, 0.05..=4.0, 1.0, 2, "x"),
            (tr("Scale Y"), sy, 0.05..=4.0, 1.0, 2, "x"),
            (
                tr("Rotate"),
                &mut xform.rotation_deg,
                -180.0..=180.0,
                0.0,
                1,
                "d",
            ),
            (tr("Skew X"), kx, -1.0..=1.0, 0.0, 2, ""),
            (tr("Skew Y"), ky, -1.0..=1.0, 0.0, 2, ""),
        ] {
            let r =
                widgets::darkroom_slider(ui, lbl, v, range, def, dec, unit, TrackStyle::Neutral);
            changed |= r.changed;
            committed |= r.committed;
        }

        ui.horizontal(|ui| {
            if ui.checkbox(&mut xform.flip_h, tr("Flip H")).changed() {
                discrete = Some(tr("Flip Horizontal"));
            }
            if ui.checkbox(&mut xform.flip_v, tr("Flip V")).changed() {
                discrete = Some(tr("Flip Vertical"));
            }
            if ui.small_button(tr("Reset")).clicked() {
                xform = LayerTransform::default();
                discrete = Some(tr("Reset Transform"));
            }
        });

        if let Some(act) = discrete {
            self.stage_pending_undo(act, None);
            self.doc.layers[sel_idx].transform = xform;
            self.commit_pending_undo();
        } else if changed {
            self.stage_pending_undo(tr("Transform Layer"), None);
            self.doc.layers[sel_idx].transform = xform;
            self.mark_doc_dirty();
            if committed {
                self.commit_pending_undo();
            }
        } else if committed {
            self.commit_pending_undo();
        }
    }

    fn render_smart_filters_section(&mut self, ui: &mut Ui, sel_idx: usize) {
        let mut add_filter: Option<SmartFilter> = None;
        let add_btn = ui.small_button(tr("+ Filter"));
        egui::Popup::menu(&add_btn).show(|ui| {
            if ui.button(tr("Gaussian Blur")).clicked() {
                add_filter = Some(SmartFilter::GaussianBlur { radius_px: 4.0 });
                ui.close();
            }
            if ui.button(tr("Motion Blur")).clicked() {
                add_filter = Some(SmartFilter::MotionBlur {
                    radius_px: 8.0,
                    angle_deg: 0.0,
                });
                ui.close();
            }
            if ui.button(tr("Radial Blur")).clicked() {
                add_filter = Some(SmartFilter::RadialBlur {
                    strength: 0.2,
                    center_uv: [0.5, 0.5],
                });
                ui.close();
            }
            if ui.button(tr("High Pass")).clicked() {
                add_filter = Some(SmartFilter::HighPass { radius_px: 3.0 });
                ui.close();
            }
            if ui.button(tr("Unsharp Mask")).clicked() {
                add_filter = Some(SmartFilter::UnsharpMask {
                    amount: 1.0,
                    radius_px: 2.0,
                    threshold: 0.02,
                });
                ui.close();
            }
            if ui.button(tr("Surface Blur")).clicked() {
                add_filter = Some(SmartFilter::SurfaceBlur {
                    radius_px: 4.0,
                    threshold: 0.08,
                });
                ui.close();
            }
        });

        if let Some(filter) = add_filter {
            let lbl = tr_format!("Add Filter: {0}", tr(filter.label()));
            self.commit_pending_undo();
            self.doc.layers[sel_idx].filters.push(filter);
            self.push_history_entry(lbl);
        }

        if self.doc.layers[sel_idx].filters.is_empty() {
            return;
        }
        let mut filters = self.doc.layers[sel_idx].filters.clone();
        let mut remove_idx: Option<usize> = None;
        let mut changed = false;
        let mut committed = false;

        for (fi, filter) in filters.iter_mut().enumerate() {
            ui.add_space(3.0);
            egui::Frame::new()
                .fill(theme::BG_SURFACE)
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                .corner_radius(CornerRadius::same(2))
                .inner_margin(Margin::same(4))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(tr(filter.label()))
                                .size(10.5)
                                .strong()
                                .color(theme::TEXT_PRIMARY),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui.small_button("X").clicked() {
                                remove_idx = Some(fi);
                            }
                        });
                    });

                    match filter {
                        SmartFilter::GaussianBlur { radius_px } => {
                            let r = widgets::darkroom_slider(
                                ui,
                                tr("Radius"),
                                radius_px,
                                0.0..=64.0,
                                4.0,
                                1,
                                "px",
                                TrackStyle::Neutral,
                            );
                            changed |= r.changed;
                            committed |= r.committed;
                        }
                        SmartFilter::MotionBlur {
                            radius_px,
                            angle_deg,
                        } => {
                            let r = widgets::darkroom_slider(
                                ui,
                                tr("Length"),
                                radius_px,
                                0.0..=64.0,
                                8.0,
                                1,
                                "px",
                                TrackStyle::Neutral,
                            );
                            changed |= r.changed;
                            committed |= r.committed;
                            let r = widgets::darkroom_slider(
                                ui,
                                tr("Angle"),
                                angle_deg,
                                -180.0..=180.0,
                                0.0,
                                0,
                                "d",
                                TrackStyle::Neutral,
                            );
                            changed |= r.changed;
                            committed |= r.committed;
                        }
                        SmartFilter::RadialBlur {
                            strength,
                            center_uv,
                        } => {
                            let r = widgets::darkroom_slider(
                                ui,
                                tr("Amount"),
                                strength,
                                0.0..=1.0,
                                0.2,
                                2,
                                "",
                                TrackStyle::Neutral,
                            );
                            changed |= r.changed;
                            committed |= r.committed;
                            let r = widgets::darkroom_slider(
                                ui,
                                tr("Center X"),
                                &mut center_uv[0],
                                0.0..=1.0,
                                0.5,
                                2,
                                "",
                                TrackStyle::Neutral,
                            );
                            changed |= r.changed;
                            committed |= r.committed;
                            let r = widgets::darkroom_slider(
                                ui,
                                tr("Center Y"),
                                &mut center_uv[1],
                                0.0..=1.0,
                                0.5,
                                2,
                                "",
                                TrackStyle::Neutral,
                            );
                            changed |= r.changed;
                            committed |= r.committed;
                        }
                        SmartFilter::HighPass { radius_px } => {
                            let r = widgets::darkroom_slider(
                                ui,
                                tr("Radius"),
                                radius_px,
                                0.5..=32.0,
                                3.0,
                                1,
                                "px",
                                TrackStyle::Neutral,
                            );
                            changed |= r.changed;
                            committed |= r.committed;
                        }
                        SmartFilter::UnsharpMask {
                            amount,
                            radius_px,
                            threshold,
                        } => {
                            let r = widgets::darkroom_slider(
                                ui,
                                tr("Amount"),
                                amount,
                                0.0..=4.0,
                                1.0,
                                2,
                                "",
                                TrackStyle::Neutral,
                            );
                            changed |= r.changed;
                            committed |= r.committed;
                            let r = widgets::darkroom_slider(
                                ui,
                                tr("Radius"),
                                radius_px,
                                0.5..=24.0,
                                2.0,
                                1,
                                "px",
                                TrackStyle::Neutral,
                            );
                            changed |= r.changed;
                            committed |= r.committed;
                            let r = widgets::darkroom_slider(
                                ui,
                                tr("Thresh"),
                                threshold,
                                0.0..=0.5,
                                0.02,
                                2,
                                "",
                                TrackStyle::Neutral,
                            );
                            changed |= r.changed;
                            committed |= r.committed;
                        }
                        SmartFilter::SurfaceBlur {
                            radius_px,
                            threshold,
                        } => {
                            let r = widgets::darkroom_slider(
                                ui,
                                tr("Radius"),
                                radius_px,
                                1.0..=24.0,
                                4.0,
                                1,
                                "px",
                                TrackStyle::Neutral,
                            );
                            changed |= r.changed;
                            committed |= r.committed;
                            let r = widgets::darkroom_slider(
                                ui,
                                tr("Thresh"),
                                threshold,
                                0.01..=0.5,
                                0.08,
                                2,
                                "",
                                TrackStyle::Neutral,
                            );
                            changed |= r.changed;
                            committed |= r.committed;
                        }
                    }
                });
        }

        if let Some(fi) = remove_idx {
            self.commit_pending_undo();
            self.doc.layers[sel_idx].filters.remove(fi);
            self.push_history_entry(tr("Remove Smart Filter"));
        } else if changed {
            self.stage_pending_undo(tr("Edit Smart Filter"), None);
            self.doc.layers[sel_idx].filters = filters;
            self.mark_doc_dirty();
            if committed {
                self.commit_pending_undo();
            }
        } else if committed {
            self.commit_pending_undo();
        }
    }

    fn render_selection_refine_section(&mut self, ui: &mut Ui, out: &mut ComposeViewOutput) {
        // AI Select -> Selection buttons
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            if ui.small_button(tr("AI Subject Sel")).clicked() {
                out.request_ai_selection = Some(ComposeAiMaskKind::Subject);
            }
            if ui.small_button(tr("AI Sky Sel")).clicked() {
                out.request_ai_selection = Some(ComposeAiMaskKind::Sky);
            }
            if ui.small_button(tr("AI Face Sel")).clicked() {
                out.request_ai_selection = Some(ComposeAiMaskKind::PeopleFace);
            }
        });

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            if ui
                .small_button(tr("Color Range"))
                .on_hover_text(tr(
                    "Activate Color Range selection mode (click canvas to sample)",
                ))
                .clicked()
            {
                self.active_tool = ComposeTool::MagicWand;
                self.color_range_mode = true;
            }
            let qm_lbl = if self.quick_mask_mode {
                tr("Exit Quick Mask")
            } else {
                tr("Quick Mask")
            };
            if ui.small_button(qm_lbl).clicked() {
                self.quick_mask_mode = !self.quick_mask_mode;
                self.quick_mask_dirty = true;
            }
        });

        let mut refine_changed = false;
        refine_changed |= widgets::darkroom_slider(
            ui,
            tr("Smooth"),
            &mut self.selection_smooth_px,
            0.0..=20.0,
            0.0,
            1,
            "px",
            TrackStyle::Neutral,
        )
        .changed;
        refine_changed |= widgets::darkroom_slider(
            ui,
            tr("Feather"),
            &mut self.selection_feather_px,
            0.0..=40.0,
            0.0,
            1,
            "px",
            TrackStyle::Neutral,
        )
        .changed;
        refine_changed |= widgets::darkroom_slider(
            ui,
            tr("Contrast"),
            &mut self.selection_contrast,
            -1.0..=1.0,
            0.0,
            2,
            "",
            TrackStyle::Neutral,
        )
        .changed;
        let mut shift_f = self.selection_expand_px as f32;
        if widgets::darkroom_slider(
            ui,
            tr("Shift Edge"),
            &mut shift_f,
            -24.0..=24.0,
            0.0,
            0,
            "px",
            TrackStyle::Neutral,
        )
        .changed
        {
            self.selection_expand_px = shift_f.round() as i32;
            refine_changed = true;
        }
        if refine_changed {
            self.recompute_refined_selection();
        }

        widgets::darkroom_slider(
            ui,
            tr("Decontam"),
            &mut self.selection_decontaminate_amt,
            0.0..=1.0,
            0.6,
            2,
            "",
            TrackStyle::Neutral,
        );

        let has_sel = self.selection.is_some();
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            if ui
                .add_enabled(has_sel, egui::Button::new(tr("Decontaminate")).small())
                .on_hover_text(tr(
                    "Remove background color halo on selected PixelLayer edges",
                ))
                .clicked()
            {
                self.decontaminate_selected_layer_edges();
            }
            if ui
                .add_enabled(has_sel, egui::Button::new(tr("CA Fill")).small())
                .on_hover_text(tr("Content-Aware Fill inside active selection"))
                .clicked()
            {
                out.request_content_aware_fill = true;
            }
            if ui
                .add_enabled(has_sel, egui::Button::new(tr("Gen Fill")).small())
                .on_hover_text(tr(
                    "Open AI Generative Fill prompt bar for active selection",
                ))
                .clicked()
            {
                self.gen_fill_bar_open = true;
            }
        });
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            if ui
                .small_button(tr("Via Copy"))
                .on_hover_text(tr("Layer via Copy (Ctrl+J)"))
                .clicked()
            {
                self.layer_via_copy();
            }
            if ui
                .add_enabled(has_sel, egui::Button::new(tr("Via Cut")).small())
                .on_hover_text(tr("Layer via Cut (Ctrl+Shift+J)"))
                .clicked()
            {
                self.layer_via_cut();
            }
            if ui
                .add_enabled(has_sel, egui::Button::new(tr("To Mask")).small())
                .clicked()
                && let Some(sel) = &self.selection
                && let Some(idx) = self.selected_layer_index()
            {
                let mask = sel.to_layer_mask();
                self.commit_pending_undo();
                self.doc.layers[idx].mask = Some(mask);
                self.push_history_entry(tr("Selection to Mask"));
            }
        });

        ui.add_space(4.0);
        ui.separator();
        ui.label(
            RichText::new(tr("Frequency Separation"))
                .size(10.0)
                .strong()
                .color(theme::TEXT_MUTED),
        );
        widgets::darkroom_slider(
            ui,
            tr("FS Radius"),
            &mut self.freq_sep_radius_px,
            0.5..=24.0,
            4.0,
            1,
            "px",
            TrackStyle::Neutral,
        );
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.freq_sep_surface_blur, tr("Surface Blur"));
            if ui
                .small_button(tr("Freq Sep"))
                .on_hover_text(tr(
                    "Split composite into Low-Freq Color + High-Freq LinearLight Texture",
                ))
                .clicked()
            {
                self.apply_frequency_separation();
            }
        });
    }

    fn render_history_section(&mut self, ui: &mut Ui) {
        let mut target_cursor: Option<usize> = None;
        egui::Frame::new()
            .fill(theme::BG_SURFACE)
            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
            .corner_radius(CornerRadius::same(2))
            .inner_margin(Margin::same(3))
            .show(ui, |ui| {
                ScrollArea::vertical()
                    .id_salt("rawr_compose_history_list")
                    .max_height(130.0)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for (i, (label, _)) in self.history.iter().enumerate() {
                            let is_cur = i == self.history_cursor;
                            let is_future = i > self.history_cursor;
                            let col = if is_cur {
                                theme::TEXT_ON_SELECTED
                            } else if is_future {
                                theme::TEXT_MUTED
                            } else {
                                theme::TEXT_PRIMARY
                            };
                            let fill = if is_cur {
                                theme::BG_SELECTED_ROW
                            } else {
                                Color32::TRANSPARENT
                            };
                            let resp = ui.add(
                                egui::Button::new(
                                    RichText::new(format!("{:>2}. {label}", i + 1))
                                        .size(10.0)
                                        .color(col),
                                )
                                .fill(fill)
                                .frame(is_cur)
                                .min_size(vec2(ui.available_width(), 16.0)),
                            );
                            if resp.clicked() {
                                target_cursor = Some(i);
                            }
                        }
                    });
            });
        if let Some(c) = target_cursor {
            self.jump_to_history(c);
        }
    }

    // ------------------------------------------------------------------------
    // Layer creation & stack manipulation
    // ------------------------------------------------------------------------

    fn default_mask_dims(&self) -> (u32, u32) {
        if self.base_width == 0 || self.base_height == 0 {
            return (512, 512);
        }
        let max_edge = self.base_width.max(self.base_height);
        if max_edge <= 1024 {
            (self.base_width, self.base_height)
        } else {
            let scale = 1024.0 / max_edge as f32;
            (
                ((self.base_width as f32 * scale).round() as u32).max(1),
                ((self.base_height as f32 * scale).round() as u32).max(1),
            )
        }
    }

    pub fn add_blank_pixel_layer(&mut self) {
        self.commit_pending_undo();
        let w = self.base_width.max(64);
        let h = self.base_height.max(64);
        let id = self.alloc_layer_id("pix");
        let layer = make_layer(
            id.clone(),
            tr("Pixel Layer").to_owned(),
            ComposeLayerKind::PixelLayer {
                width: w,
                height: h,
                rgba8: Arc::new(vec![0u8; (w as usize).saturating_mul(h as usize) * 4]),
            },
        );
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr("Add Pixel Layer"));
    }

    pub fn add_group_layer(&mut self) {
        self.commit_pending_undo();
        let id = self.alloc_layer_id("grp");
        let layer = make_layer(
            id.clone(),
            tr("Group").to_owned(),
            ComposeLayerKind::Group {
                pass_through: true,
                expanded: true,
            },
        );
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr("Add Group"));
    }

    pub fn add_solid_fill_layer(&mut self) {
        self.commit_pending_undo();
        let id = self.alloc_layer_id("solid");
        let layer = make_layer(
            id.clone(),
            tr("Solid Fill").to_owned(),
            ComposeLayerKind::SolidFill {
                color_rgba: self.fg_color,
            },
        );
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr("Add Solid Fill"));
    }

    pub fn add_gradient_fill_layer(&mut self) {
        self.commit_pending_undo();
        let id = self.alloc_layer_id("grad");
        let mut layer = make_layer(
            id.clone(),
            tr("Gradient Fill").to_owned(),
            ComposeLayerKind::GradientFill {
                start_rgba: [self.fg_color[0], self.fg_color[1], self.fg_color[2], 1.0],
                end_rgba: [0.0, 0.0, 0.0, 0.0],
                start_uv: [0.5, 0.0],
                end_uv: [0.5, 1.0],
                radial: false,
            },
        );
        layer.opacity = 0.75;
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr("Add Gradient Fill"));
    }

    pub fn add_adjustment_layer(&mut self, adj: ComposeAdjustment) {
        self.commit_pending_undo();
        let id = self.alloc_layer_id("adj");
        let name = tr(adj.label()).to_owned();
        let layer = make_layer(id.clone(), name.clone(), ComposeLayerKind::Adjustment(adj));
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr_format!("Add {0}", name));
    }

    pub fn add_text_layer(&mut self, offset_uv: [f32; 2]) {
        self.commit_pending_undo();
        let id = self.alloc_layer_id("txt");
        let mut layer = make_layer(
            id.clone(),
            tr("Text").to_owned(),
            ComposeLayerKind::Text(TextLayerSpec {
                text: "RAWr Studio".to_owned(),
                color_rgba: self.fg_color,
                align: TextAlign::Center,
                ..Default::default()
            }),
        );
        layer.transform.offset_uv = offset_uv;
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr("Add Text Layer"));
    }

    pub fn add_shape_layer(&mut self, kind_idx: usize, transform: LayerTransform) {
        let shape_kind = match kind_idx {
            1 => VectorShapeKind::Ellipse,
            2 => VectorShapeKind::Line {
                thickness_px: 4.0,
                start_uv: [0.15, 0.5],
                end_uv: [0.85, 0.5],
            },
            _ => VectorShapeKind::Rectangle {
                corner_radius_uv: 0.04,
            },
        };
        self.add_shape_layer_with_kind(shape_kind, transform);
    }

    fn add_shape_layer_with_kind(
        &mut self,
        shape_kind: VectorShapeKind,
        transform: LayerTransform,
    ) {
        self.commit_pending_undo();
        let id = self.alloc_layer_id("shp");
        let label = tr(shape_kind.label()).to_owned();
        let mut layer = make_layer(
            id.clone(),
            label.clone(),
            ComposeLayerKind::Shape {
                kind: shape_kind,
                fill_rgba: [self.fg_color[0], self.fg_color[1], self.fg_color[2], 0.35],
                stroke_rgba: self.fg_color,
                stroke_width_px: 3.0,
            },
        );
        layer.transform = transform;
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr_format!("Add {0}", label));
    }

    pub fn move_selected_layer(&mut self, delta: isize) {
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        let target = idx as isize + delta;
        if target < 0 || target as usize >= self.doc.layers.len() {
            return;
        }
        self.commit_pending_undo();
        self.doc.layers.swap(idx, target as usize);
        self.push_history_entry(tr("Reorder Layer"));
    }

    pub fn duplicate_selected_layer(&mut self) {
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        self.commit_pending_undo();
        let mut copy = self.doc.layers[idx].clone();
        let id = self.alloc_layer_id("dup");
        copy.id = id.clone();
        copy.name = tr_format!("{0} Copy", copy.name);
        copy.locked = false;
        self.doc.layers.insert(idx + 1, copy);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr("Duplicate Layer"));
    }

    pub fn delete_selected_layer(&mut self) {
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if self.doc.layers.len() <= 1 || self.doc.layers[idx].locked {
            return;
        }
        self.commit_pending_undo();
        let removed_id = self.doc.layers[idx].id.clone();
        // Ungroup any children if a Group layer is removed
        for l in &mut self.doc.layers {
            if l.parent_group_id.as_deref() == Some(removed_id.as_str()) {
                l.parent_group_id = None;
            }
        }
        self.doc.layers.remove(idx);
        let next_idx = idx.saturating_sub(1).min(self.doc.layers.len() - 1);
        self.selected_layer_id = Some(self.doc.layers[next_idx].id.clone());
        self.push_history_entry(tr("Delete Layer"));
    }

    fn move_selected_into_group(&mut self) {
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if matches!(self.doc.layers[idx].kind, ComposeLayerKind::Group { .. }) {
            return;
        }
        // Find nearest existing Group layer (prefer above, then below), or create one.
        let group_id = self
            .doc
            .layers
            .iter()
            .skip(idx + 1)
            .find(|l| matches!(l.kind, ComposeLayerKind::Group { .. }))
            .or_else(|| {
                self.doc
                    .layers
                    .iter()
                    .take(idx)
                    .rev()
                    .find(|l| matches!(l.kind, ComposeLayerKind::Group { .. }))
            })
            .map(|g| g.id.clone());

        self.commit_pending_undo();
        let gid = match group_id {
            Some(gid) => gid,
            None => {
                let new_gid = self.alloc_layer_id("grp");
                let grp = make_layer(
                    new_gid.clone(),
                    tr("Group").to_owned(),
                    ComposeLayerKind::Group {
                        pass_through: true,
                        expanded: true,
                    },
                );
                self.doc.layers.insert(idx + 1, grp);
                new_gid
            }
        };
        if let Some(cur_idx) = self.selected_layer_index() {
            let mut moved = self.doc.layers.remove(cur_idx);
            moved.parent_group_id = Some(gid.clone());
            // Relocate immediately before the parent Group index so raw storage matches
            // `compose_layer_tree_order_bottom_to_top` and `Up`/`Dn` stays intuitive.
            let insert_at = self
                .doc
                .layers
                .iter()
                .position(|l| l.id == gid)
                .unwrap_or(self.doc.layers.len());
            self.doc.layers.insert(insert_at, moved);
        }
        self.push_history_entry(tr("Move Layer Into Group"));
    }

    fn move_selected_out_of_group(&mut self) {
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if self.doc.layers[idx].parent_group_id.is_none() {
            return;
        }
        self.commit_pending_undo();
        self.doc.layers[idx].parent_group_id = None;
        self.push_history_entry(tr("Remove Layer From Group"));
    }

    /// Safely merges the selected layer down onto the layer immediately below it.
    pub fn merge_selected_layer_down(&mut self) {
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if idx == 0 || self.base_width == 0 || self.base_height == 0 {
            return;
        }
        let below = self.doc.layers[idx - 1].clone();
        let above = self.doc.layers[idx].clone();
        if matches!(
            below.kind,
            ComposeLayerKind::Adjustment(_) | ComposeLayerKind::Group { .. }
        ) {
            self.status_note =
                Some(tr("Cannot merge down onto an Adjustment or Group layer").to_owned());
            return;
        }
        if matches!(above.kind, ComposeLayerKind::Group { .. }) {
            self.status_note = Some(tr("Cannot merge a Group layer directly down").to_owned());
            return;
        }

        self.commit_pending_undo();
        let includes_raw = matches!(below.kind, ComposeLayerKind::SmartRawBase)
            || matches!(above.kind, ComposeLayerKind::SmartRawBase);

        // Render below at Normal/1.0 opacity so below.blend_mode & below.opacity are preserved on merged layer.
        let mut below_neutral = below.clone();
        below_neutral.blend_mode = BlendMode::Normal;
        below_neutral.opacity = 1.0;
        below_neutral.clip_to_below = false;
        below_neutral.parent_group_id = None;

        let mut above_clean = above.clone();
        above_clean.parent_group_id = None;

        let sub_strokes: Vec<RetouchStroke> = self
            .doc
            .retouch_strokes
            .iter()
            .filter(|s| {
                let is_base_stroke = s.target_layer_id.is_none() && includes_raw;
                let targets_pair = s.target_layer_id.as_deref() == Some(below.id.as_str())
                    || s.target_layer_id.as_deref() == Some(above.id.as_str());
                is_base_stroke || targets_pair
            })
            .cloned()
            .collect();

        let sub_doc = ComposeDocument {
            schema_version: self.doc.schema_version,
            base_photo_path: self.doc.base_photo_path.clone(),
            layers: vec![below_neutral, above_clean],
            liquify: if includes_raw {
                self.doc.liquify.clone()
            } else {
                Default::default()
            },
            retouch_strokes: sub_strokes,
            canvas: Default::default(),
        };
        let rendered = self.renderer.render_document_rgba8(
            &sub_doc,
            &self.base_rgba8,
            self.base_width,
            self.base_height,
            None,
        );
        let merged_id = self.alloc_layer_id("mrg");
        let mut merged = make_layer(
            merged_id.clone(),
            tr_format!("{0} (Merged)", below.name),
            ComposeLayerKind::PixelLayer {
                width: self.base_width,
                height: self.base_height,
                rgba8: Arc::new(rendered.rgba8),
            },
        );
        merged.blend_mode = below.blend_mode;
        merged.opacity = below.opacity;
        merged.clip_to_below = below.clip_to_below;
        merged.parent_group_id = below.parent_group_id;

        if includes_raw {
            self.doc.liquify.reset();
            self.doc
                .retouch_strokes
                .retain(|s| s.target_layer_id.is_some());
        }
        self.doc.retouch_strokes.retain(|s| {
            s.target_layer_id.as_deref() != Some(below.id.as_str())
                && s.target_layer_id.as_deref() != Some(above.id.as_str())
        });

        self.doc.layers.remove(idx);
        self.doc.layers[idx - 1] = merged;
        self.selected_layer_id = Some(merged_id);
        self.push_history_entry(tr("Merge Down"));
        self.status_note = Some(tr("Merged layer down").to_owned());
    }

    /// Flattens the entire visible stack into a single editable `PixelLayer`.
    pub fn flatten_image(&mut self) {
        if self.base_width == 0 || self.base_height == 0 || self.base_rgba8.is_empty() {
            return;
        }
        self.commit_pending_undo();
        let rendered = self.renderer.render_document_uncropped_rgba8(
            &self.doc,
            &self.base_rgba8,
            self.base_width,
            self.base_height,
            None,
        );
        let flat_id = self.alloc_layer_id("flat");
        let flat = make_layer(
            flat_id.clone(),
            tr("Flattened").to_owned(),
            ComposeLayerKind::PixelLayer {
                width: rendered.width,
                height: rendered.height,
                rgba8: Arc::new(rendered.rgba8),
            },
        );
        self.doc.layers = vec![flat];
        self.doc.liquify.reset();
        self.doc.retouch_strokes.clear();
        self.selected_layer_id = Some(flat_id);
        self.push_history_entry(tr("Flatten Image"));
        self.status_note = Some(tr("Flattened all layers").to_owned());
    }

    /// Stamps the current visible composite into a new top `PixelLayer` (`Ctrl+Alt+Shift+E`).
    pub fn stamp_visible(&mut self) {
        if self.base_width == 0 || self.base_height == 0 || self.base_rgba8.is_empty() {
            return;
        }
        self.commit_pending_undo();
        let rendered = self.renderer.render_document_uncropped_rgba8(
            &self.doc,
            &self.base_rgba8,
            self.base_width,
            self.base_height,
            None,
        );
        let id = self.alloc_layer_id("stamp");
        let stamped = make_layer(
            id.clone(),
            tr("Stamped Visible").to_owned(),
            ComposeLayerKind::PixelLayer {
                width: rendered.width,
                height: rendered.height,
                rgba8: Arc::new(rendered.rgba8),
            },
        );
        self.doc.layers.push(stamped);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr("Stamp Visible"));
        self.status_note = Some(tr("Stamped visible composite to new layer").to_owned());
    }

    /// Rasterizes a procedural/vector layer (`Text`, `Shape`, `SolidFill`, `GradientFill`,
    /// `ImageFile`, `SkyReplacement`) into an editable `PixelLayer`.
    pub fn rasterize_selected_layer(&mut self) {
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if self.base_width == 0 || self.base_height == 0 || self.base_rgba8.is_empty() {
            return;
        }
        let layer = self.doc.layers[idx].clone();
        match layer.kind {
            ComposeLayerKind::Text(_)
            | ComposeLayerKind::Shape { .. }
            | ComposeLayerKind::SolidFill { .. }
            | ComposeLayerKind::GradientFill { .. }
            | ComposeLayerKind::ImageFile { .. }
            | ComposeLayerKind::SkyReplacement(_) => {}
            _ => {
                self.status_note = Some(tr_format!(
                    "Cannot rasterize {0} layer",
                    tr(layer.kind.label())
                ));
                return;
            }
        }

        self.commit_pending_undo();
        let mut isolated = layer.clone();
        isolated.visible = true;
        isolated.blend_mode = BlendMode::Normal;
        isolated.opacity = 1.0;
        isolated.fill_opacity = 1.0;
        isolated.clip_to_below = false;
        isolated.mask = None;
        isolated.parent_group_id = None;
        isolated.blend_if = BlendIfSettings::default();

        let sub_doc = ComposeDocument {
            schema_version: self.doc.schema_version,
            base_photo_path: self.doc.base_photo_path.clone(),
            layers: vec![isolated],
            liquify: Default::default(),
            retouch_strokes: Vec::new(),
            canvas: Default::default(),
        };
        let rendered = self.renderer.render_document_rgba8(
            &sub_doc,
            &self.base_rgba8,
            self.base_width,
            self.base_height,
            None,
        );

        let target_name = {
            let target = &mut self.doc.layers[idx];
            target.kind = ComposeLayerKind::PixelLayer {
                width: rendered.width,
                height: rendered.height,
                rgba8: Arc::new(rendered.rgba8),
            };
            target.transform = LayerTransform::default();
            target.filters.clear();
            target.effects = LayerEffects::default();
            target.liquify = None;
            target.name.clone()
        };
        self.push_history_entry(tr_format!("Rasterize: {0}", target_name));
        self.status_note = Some(tr_format!("Rasterized '{0}'", target_name));
    }

    /// One-click Frequency Separation: splits current composite into Low-Freq Color and
    /// High-Freq `LinearLight` Texture layers.
    pub fn apply_frequency_separation(&mut self) {
        if self.base_width == 0 || self.base_height == 0 || self.base_rgba8.is_empty() {
            return;
        }
        self.commit_pending_undo();
        let rendered = self.renderer.render_document_uncropped_rgba8(
            &self.doc,
            &self.base_rgba8,
            self.base_width,
            self.base_height,
            None,
        );
        let (mut low, mut high) = build_frequency_separation_layers(
            &rendered.rgba8,
            rendered.width,
            rendered.height,
            self.freq_sep_radius_px,
            self.freq_sep_surface_blur,
        );
        low.id = self.alloc_layer_id("fs_low");
        high.id = self.alloc_layer_id("fs_high");
        let high_id = high.id.clone();

        let insert_at = self
            .selected_layer_index()
            .map_or(self.doc.layers.len(), |i| {
                (i + 1).min(self.doc.layers.len())
            });
        self.doc.layers.insert(insert_at, low);
        self.doc.layers.insert(insert_at + 1, high);
        self.selected_layer_id = Some(high_id);
        self.push_history_entry(tr("Frequency Separation"));
        self.status_note = Some(tr("Created Low + High Frequency Separation layers").to_owned());
    }

    /// Creates a new `PixelLayer` containing only the selected region (`Ctrl+J`), or
    /// duplicates the selected layer when no selection is active.
    pub fn layer_via_copy(&mut self) {
        let Some(sel) = self.selection.clone() else {
            self.duplicate_selected_layer();
            return;
        };
        if self.base_width == 0 || self.base_height == 0 || self.base_rgba8.is_empty() {
            return;
        }
        self.commit_pending_undo();
        let rendered = self.renderer.render_document_uncropped_rgba8(
            &self.doc,
            &self.base_rgba8,
            self.base_width,
            self.base_height,
            None,
        );
        let mut pixels = rendered.rgba8;
        let w = rendered.width;
        let h = rendered.height;
        for y in 0..h as usize {
            let v = (y as f32 + 0.5) / h as f32;
            for x in 0..w as usize {
                let u = (x as f32 + 0.5) / w as f32;
                let sw = sample_selection_factor(Some(&sel), u, v);
                let p = (y * w as usize + x) * 4;
                pixels[p + 3] = f32_to_u8((f32::from(pixels[p + 3]) / 255.0) * sw);
            }
        }
        let id = self.alloc_layer_id("copy");
        let layer = make_layer(
            id.clone(),
            tr("Layer via Copy").to_owned(),
            ComposeLayerKind::PixelLayer {
                width: w,
                height: h,
                rgba8: Arc::new(pixels),
            },
        );
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr("Layer via Copy"));
        self.status_note = Some(tr("Created Layer via Copy").to_owned());
    }

    /// Moves the selected pixels into a new `PixelLayer` and clears them from the active layer (`Ctrl+Shift+J`).
    pub fn layer_via_cut(&mut self) {
        let Some(sel) = self.selection.clone() else {
            self.status_note = Some(tr("Make a selection first for Layer via Cut").to_owned());
            return;
        };
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if self.base_width == 0 || self.base_height == 0 || self.base_rgba8.is_empty() {
            return;
        }
        self.commit_pending_undo();
        let rendered = self.renderer.render_document_uncropped_rgba8(
            &self.doc,
            &self.base_rgba8,
            self.base_width,
            self.base_height,
            None,
        );
        let mut pixels = rendered.rgba8;
        let w = rendered.width;
        let h = rendered.height;
        for y in 0..h as usize {
            let v = (y as f32 + 0.5) / h as f32;
            for x in 0..w as usize {
                let u = (x as f32 + 0.5) / w as f32;
                let sw = sample_selection_factor(Some(&sel), u, v);
                let p = (y * w as usize + x) * 4;
                pixels[p + 3] = f32_to_u8((f32::from(pixels[p + 3]) / 255.0) * sw);
            }
        }

        // Clear cut region from the source layer
        if !self.doc.layers[idx].locked {
            let src_id = self.doc.layers[idx].id.clone();
            let xform = self.doc.layers[idx].transform;
            if let ComposeLayerKind::PixelLayer {
                width,
                height,
                rgba8,
            } = &mut self.doc.layers[idx].kind
            {
                clear_rgba8_with_selection(
                    Arc::make_mut(rgba8).as_mut_slice(),
                    *width,
                    *height,
                    &xform,
                    Some(&sel),
                );
                self.invalidate_layer_thumb(&src_id);
            } else {
                self.subtract_selection_from_layer_mask(idx, &sel);
            }
        }

        let id = self.alloc_layer_id("cut");
        let layer = make_layer(
            id.clone(),
            tr("Layer via Cut").to_owned(),
            ComposeLayerKind::PixelLayer {
                width: w,
                height: h,
                rgba8: Arc::new(pixels),
            },
        );
        self.doc
            .layers
            .insert((idx + 1).min(self.doc.layers.len()), layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr("Layer via Cut"));
        self.status_note = Some(tr("Created Layer via Cut").to_owned());
    }

    fn fill_selected_pixel_layer(&mut self, color_rgba: [f32; 4], label: &str) {
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if self.doc.layers[idx].locked {
            self.status_note = Some(tr("Selected layer is locked").to_owned());
            return;
        }
        self.commit_pending_undo();
        let layer_id = self.doc.layers[idx].id.clone();
        let xform = self.doc.layers[idx].transform;
        let sel = self.selection.as_ref();
        if let ComposeLayerKind::PixelLayer {
            width,
            height,
            rgba8,
        } = &mut self.doc.layers[idx].kind
        {
            fill_rgba8_with_selection(
                Arc::make_mut(rgba8).as_mut_slice(),
                *width,
                *height,
                &xform,
                color_rgba,
                sel,
            );
            self.invalidate_layer_thumb(&layer_id);
            self.push_history_entry(label);
        }
    }

    fn clear_selected_layer_or_selection(&mut self) {
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if self.doc.layers[idx].locked {
            self.status_note = Some(tr("Selected layer is locked").to_owned());
            return;
        }
        let sel_clone = self.selection.clone();
        if self.edit_mask_mode {
            if self.doc.layers[idx].mask.is_some() {
                self.commit_pending_undo();
                let xform = if self.doc.layers[idx].mask_linked {
                    self.doc.layers[idx].transform
                } else {
                    LayerTransform::default()
                };
                if let Some(mask) = &mut self.doc.layers[idx].mask {
                    let mw = mask.width as usize;
                    let mh = mask.height as usize;
                    let alpha = mask.alpha_mut();
                    if let Some(ref sel) = sel_clone {
                        for y in 0..mh {
                            let v = (y as f32 + 0.5) / mh as f32;
                            for x in 0..mw {
                                let u = (x as f32 + 0.5) / mw as f32;
                                let cuv = xform.forward_map_uv([u, v]);
                                let sw = sample_selection_factor(Some(sel), cuv[0], cuv[1]);
                                if sw > 1e-4 {
                                    let p = y * mw + x;
                                    let cur = f32::from(alpha[p]) / 255.0;
                                    alpha[p] = f32_to_u8(cur * (1.0 - sw));
                                }
                            }
                        }
                    } else {
                        alpha.fill(0);
                    }
                }
                self.push_history_entry(tr("Clear Mask"));
            }
            return;
        }

        let layer_id = self.doc.layers[idx].id.clone();
        let xform = self.doc.layers[idx].transform;
        let is_pixel = matches!(
            self.doc.layers[idx].kind,
            ComposeLayerKind::PixelLayer { .. }
        );
        if is_pixel {
            self.commit_pending_undo();
            if let ComposeLayerKind::PixelLayer {
                width,
                height,
                rgba8,
            } = &mut self.doc.layers[idx].kind
            {
                clear_rgba8_with_selection(
                    Arc::make_mut(rgba8).as_mut_slice(),
                    *width,
                    *height,
                    &xform,
                    sel_clone.as_ref(),
                );
            }
            self.invalidate_layer_thumb(&layer_id);
            self.push_history_entry(tr("Clear Pixels"));
        } else if let Some(ref sel) = sel_clone {
            self.commit_pending_undo();
            self.subtract_selection_from_layer_mask(idx, sel);
            self.push_history_entry(tr("Clear Selection via Mask"));
        }
    }

    fn subtract_selection_from_layer_mask(&mut self, idx: usize, sel: &SelectionState) {
        if self.doc.layers[idx].mask.is_none() {
            let (mw, mh) = self.default_mask_dims();
            self.doc.layers[idx].mask = Some(ComposeLayerMask::solid(mw, mh, 255));
        }
        let xform = if self.doc.layers[idx].mask_linked {
            self.doc.layers[idx].transform
        } else {
            LayerTransform::default()
        };
        if let Some(mask) = &mut self.doc.layers[idx].mask {
            let mw = mask.width as usize;
            let mh = mask.height as usize;
            let alpha = mask.alpha_mut();
            for y in 0..mh {
                let v = (y as f32 + 0.5) / mh as f32;
                for x in 0..mw {
                    let u = (x as f32 + 0.5) / mw as f32;
                    let cuv = xform.forward_map_uv([u, v]);
                    let sw = sample_selection_factor(Some(sel), cuv[0], cuv[1]);
                    if sw > 1e-4 {
                        let p = y * mw + x;
                        let cur = f32::from(alpha[p]) / 255.0;
                        alpha[p] = f32_to_u8(cur * (1.0 - sw));
                    }
                }
            }
        }
    }

    fn decontaminate_selected_layer_edges(&mut self) {
        let Some(sel) = self.selection.clone() else {
            return;
        };
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if self.doc.layers[idx].locked {
            self.status_note = Some(tr("Selected layer is locked").to_owned());
            return;
        }
        let amt = self.selection_decontaminate_amt;
        let xform = self.doc.layers[idx].transform;
        if matches!(
            self.doc.layers[idx].kind,
            ComposeLayerKind::PixelLayer { .. }
        ) {
            self.commit_pending_undo();
            let layer_id = self.doc.layers[idx].id.clone();
            if let ComposeLayerKind::PixelLayer {
                width,
                height,
                rgba8,
            } = &mut self.doc.layers[idx].kind
            {
                let layer_sel = if xform.is_identity() {
                    sel
                } else {
                    selection_in_layer_space(&sel, &xform, *width, *height)
                };
                SelectionState::decontaminate_edges(
                    Arc::make_mut(rgba8).as_mut_slice(),
                    *width,
                    *height,
                    &layer_sel,
                    amt,
                );
            }
            self.invalidate_layer_thumb(&layer_id);
            self.push_history_entry(tr("Decontaminate Edges"));
            self.status_note = Some(tr("Decontaminated fringe colors on Pixel Layer").to_owned());
        } else {
            self.status_note = Some(
                tr("Decontaminate requires a Pixel Layer (use Rasterize or Via Copy)").to_owned(),
            );
        }
    }

    fn apply_color_range_from_rgb(&mut self, target_rgb: [u8; 3]) {
        self.color_range_target_rgb = Some(target_rgb);
        let (bw, bh, src) = self.uncropped_sample_rgba8(None);
        let cand =
            SelectionState::from_color_range(&src, bw, bh, target_rgb, self.color_range_fuzziness);
        self.apply_selection_candidate(cand);
        self.status_note = Some(tr_format!(
            "Color Range RGB({0},{1},{2}) fuzz {3}",
            target_rgb[0],
            target_rgb[1],
            target_rgb[2],
            format_args!("{:.2}", self.color_range_fuzziness)
        ));
    }

    fn clear_active_liquify_freeze(&mut self) {
        self.commit_pending_undo();
        if let Some(idx) = self.selected_layer_index()
            && !matches!(self.doc.layers[idx].kind, ComposeLayerKind::SmartRawBase)
        {
            if let Some(mesh) = &mut self.doc.layers[idx].liquify {
                mesh.clear_freeze();
            }
        } else {
            self.doc.liquify.clear_freeze();
        }
        self.push_history_entry(tr("Clear Liquify Freeze"));
    }

    fn reset_active_liquify(&mut self) {
        self.commit_pending_undo();
        if let Some(idx) = self.selected_layer_index()
            && !matches!(self.doc.layers[idx].kind, ComposeLayerKind::SmartRawBase)
        {
            self.doc.layers[idx].liquify = None;
        } else {
            self.doc.liquify.reset();
        }
        self.push_history_entry(tr("Reset Liquify"));
    }

    fn convert_pen_path_to_shape(&mut self) {
        if self.active_pen_path.anchors.len() < 2 {
            return;
        }
        let path = std::mem::take(&mut self.active_pen_path);
        self.add_shape_layer_with_kind(
            VectorShapeKind::CustomPath(path),
            LayerTransform::default(),
        );
        self.status_note = Some(tr("Created Vector Path Shape layer").to_owned());
    }

    fn convert_pen_path_to_selection(&mut self) {
        if self.active_pen_path.anchors.len() < 3 {
            return;
        }
        let poly = self.active_pen_path.sample_polyline(12);
        let (bw, bh) = self.base_dims();
        let cand = SelectionState::from_lasso(bw, bh, &poly);
        self.apply_selection_candidate(cand);
        self.status_note = Some(tr("Converted Pen path to selection").to_owned());
    }

    fn convert_pen_path_to_mask(&mut self) {
        if self.active_pen_path.anchors.len() < 3 {
            return;
        }
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        let poly = self.active_pen_path.sample_polyline(12);
        let (mw, mh) = self.default_mask_dims();
        let sel = SelectionState::from_lasso(mw, mh, &poly);
        self.commit_pending_undo();
        self.doc.layers[idx].mask = Some(sel.to_layer_mask());
        self.push_history_entry(tr("Pen Path to Mask"));
        self.status_note = Some(tr("Applied Pen path as layer mask").to_owned());
    }

    fn apply_crop_draft(&mut self) {
        let [x0, y0, x1, y1] = self.crop_draft_uv;
        let rx0 = x0.min(x1).clamp(0.0, 0.98);
        let ry0 = y0.min(y1).clamp(0.0, 0.98);
        let rx1 = x0.max(x1).clamp(rx0 + 0.02, 1.0);
        let ry1 = y0.max(y1).clamp(ry0 + 0.02, 1.0);
        self.commit_pending_undo();
        if rx0 <= 1e-4 && ry0 <= 1e-4 && rx1 >= 1.0 - 1e-4 && ry1 >= 1.0 - 1e-4 {
            self.doc.canvas.crop_uv = None;
        } else {
            self.doc.canvas.crop_uv = Some([rx0, ry0, rx1, ry1]);
        }
        self.active_tool = ComposeTool::MoveTransform;
        self.quick_mask_dirty = true;
        self.push_history_entry(tr("Apply Canvas Crop"));
        self.status_note = Some(tr("Applied canvas crop").to_owned());
    }

    fn reset_crop(&mut self) {
        self.commit_pending_undo();
        self.doc.canvas.crop_uv = None;
        self.doc.canvas.straighten_deg = 0.0;
        self.crop_draft_uv = [0.0, 0.0, 1.0, 1.0];
        self.quick_mask_dirty = true;
        self.push_history_entry(tr("Reset Canvas Crop"));
        self.status_note = Some(tr("Reset canvas crop & straighten").to_owned());
    }

    fn crop_target_aspect(&self) -> Option<f32> {
        match self.crop_aspect_idx {
            1 => Some(1.0),
            2 => Some(4.0 / 5.0),
            3 => Some(3.0 / 2.0),
            4 => Some(16.0 / 9.0),
            _ => None,
        }
    }

    fn enforce_crop_aspect(&mut self) {
        let Some(target_ar) = self.crop_target_aspect() else {
            return;
        };
        let img_ar = self.base_width.max(1) as f32 / self.base_height.max(1) as f32;
        let [x0, y0, x1, y1] = self.crop_draft_uv;
        let cx = 0.5 * (x0 + x1);
        let cy = 0.5 * (y0 + y1);
        let w = (x1 - x0).abs().max(0.05);
        let h = (y1 - y0).abs().max(0.05);
        let desired_uv_ratio = target_ar / img_ar;
        let (mut nw, mut nh) = if w / h > desired_uv_ratio {
            (h * desired_uv_ratio, h)
        } else {
            (w, w / desired_uv_ratio)
        };
        if nw > 1.0 {
            nh /= nw;
            nw = 1.0;
        }
        if nh > 1.0 {
            nw /= nh;
            nh = 1.0;
        }
        let nx0 = (cx - nw * 0.5).clamp(0.0, 1.0 - nw);
        let ny0 = (cy - nh * 0.5).clamp(0.0, 1.0 - nh);
        self.crop_draft_uv = [nx0, ny0, nx0 + nw, ny0 + nh];
    }

    // ------------------------------------------------------------------------
    // Center Interactive Canvas
    // ------------------------------------------------------------------------

    fn render_center_canvas(
        &mut self,
        ctx: &egui::Context,
        ui: &mut Ui,
        gpu: Option<(&rawr_gpu::wgpu::Device, &rawr_gpu::wgpu::Queue)>,
    ) {
        let full_avail = ui.available_rect_before_wrap();
        let canvas_avail = if self.show_rulers {
            Rect::from_min_max(
                pos2(
                    full_avail.left() + RULER_THICKNESS,
                    full_avail.top() + RULER_THICKNESS,
                ),
                full_avail.max,
            )
        } else {
            full_avail
        };

        let response = ui.allocate_rect(full_avail, Sense::click_and_drag());
        let painter = ui.painter_at(full_avail);

        if self.base_width == 0 || self.base_height == 0 || self.preview_tex.is_none() {
            painter.text(
                full_avail.center(),
                Align2::CENTER_CENTER,
                tr("Open a photo in Library or Develop to launch Compose Studio"),
                FontId::proportional(13.0),
                theme::TEXT_MUTED,
            );
            return;
        }

        // Cursor-anchored wheel zoom & middle-drag / Space-drag pan
        let space_down = ctx.input(|i| i.key_down(Key::Space));
        if response.hovered() {
            let scroll = ctx.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.5 {
                let old_zoom = self.zoom;
                let factor = (1.0 + scroll * 0.0025).clamp(0.75, 1.35);
                let new_zoom = (old_zoom * factor).clamp(0.15, 16.0);
                if let Some(cursor) = response.hover_pos()
                    && (new_zoom - old_zoom).abs() > 1e-6
                {
                    let ratio = new_zoom / old_zoom;
                    let rel = cursor - canvas_avail.center();
                    self.pan = rel - (rel - self.pan) * ratio;
                }
                self.zoom = new_zoom;
            }
        }
        let middle_drag = response.dragged_by(egui::PointerButton::Middle);
        if middle_drag || (space_down && response.dragged_by(egui::PointerButton::Primary)) {
            self.pan += response.drag_delta();
        }

        // Compute aspect-fit image rect inside `canvas_avail`
        let img_rect = self.compute_image_rect(canvas_avail);

        // Clicking rulers adds guides cleanly
        if self.show_rulers
            && response.clicked_by(egui::PointerButton::Primary)
            && let Some(pos) = response.interact_pointer_pos()
        {
            let top_ruler = Rect::from_min_max(
                pos2(full_avail.left() + RULER_THICKNESS, full_avail.top()),
                pos2(full_avail.right(), full_avail.top() + RULER_THICKNESS),
            );
            let left_ruler = Rect::from_min_max(
                pos2(full_avail.left(), full_avail.top() + RULER_THICKNESS),
                pos2(full_avail.left() + RULER_THICKNESS, full_avail.bottom()),
            );
            if top_ruler.contains(pos) {
                let u = self.pointer_screen_to_base_uv(pos, img_rect)[0];
                self.commit_pending_undo();
                self.doc.canvas.guides_v.push(u);
                self.push_history_entry(tr("Add Vertical Guide"));
                return;
            }
            if left_ruler.contains(pos) {
                let v = self.pointer_screen_to_base_uv(pos, img_rect)[1];
                self.commit_pending_undo();
                self.doc.canvas.guides_h.push(v);
                self.push_history_entry(tr("Add Horizontal Guide"));
                return;
            }
        }

        // Draw studio transparency checkerboard matte behind image
        let canvas_painter = ui.painter_at(canvas_avail);
        paint_checkerboard(&canvas_painter, img_rect, 12.0);

        // Draw composited texture
        if let Some(tex) = &self.preview_tex {
            canvas_painter.image(tex.id(), img_rect, UV_FULL, Color32::WHITE);
        }

        // Quick Mask ruby-red overlay
        if self.quick_mask_mode
            && let Some(qm_tex) = &self.quick_mask_tex
        {
            canvas_painter.image(qm_tex.id(), img_rect, UV_FULL, Color32::WHITE);
        }

        canvas_painter.rect_stroke(
            img_rect,
            CornerRadius::ZERO,
            Stroke::new(1.0, theme::BORDER_HAIRLINE),
            StrokeKind::Outside,
        );

        // Process interactive tool mouse events when not panning
        if !space_down && !middle_drag {
            self.handle_canvas_tool_interaction(ctx, &response, img_rect, gpu);
        }

        // Draw crisp vector canvas overlays
        self.paint_canvas_overlays(ctx, &canvas_painter, &response, img_rect);

        // Draw rulers on top of canvas edges
        if self.show_rulers {
            self.paint_rulers(&painter, full_avail, img_rect);
        }

        // Bottom-left HUD status pill
        let (cw, ch) = self.composite_dims();
        let true_pct = (img_rect.width() / cw.max(1) as f32) * 100.0;
        let hud_text = self.status_note.clone().unwrap_or_else(|| {
            let mode_tag = if self.show_before_raw {
                tr("BEFORE RAW")
            } else if self.quick_mask_mode {
                tr("QUICK MASK")
            } else if self.edit_mask_mode {
                tr("EDIT MASK")
            } else {
                tr(self.active_tool.label())
            };
            format!("{mode_tag} | {cw}x{ch} | {true_pct:.0}%")
        });
        let hud_pos = pos2(canvas_avail.left() + 8.0, canvas_avail.bottom() - 22.0);
        let galley =
            painter.layout_no_wrap(hud_text, FontId::proportional(10.5), theme::TEXT_PRIMARY);
        let hud_rect = Rect::from_min_size(hud_pos, galley.size() + vec2(12.0, 6.0));
        painter.rect_filled(
            hud_rect,
            CornerRadius::same(2),
            Color32::from_rgba_unmultiplied(20, 20, 20, 195),
        );
        painter.galley(hud_rect.min + vec2(6.0, 3.0), galley, theme::TEXT_PRIMARY);
    }

    fn compute_image_rect(&mut self, avail: Rect) -> Rect {
        let pad = 16.0;
        let max_w = (avail.width() - 2.0 * pad).max(32.0);
        let max_h = (avail.height() - 2.0 * pad).max(32.0);
        let (cw, ch) = self.composite_dims();
        let aspect = cw.max(1) as f32 / ch.max(1) as f32;
        let (fit_w, fit_h) = if max_w / max_h > aspect {
            (max_h * aspect, max_h)
        } else {
            (max_w, max_w / aspect)
        };
        self.last_fit_width = fit_w.max(1.0);
        let size = vec2(fit_w * self.zoom, fit_h * self.zoom);
        Rect::from_center_size(avail.center() + self.pan, size)
    }

    fn screen_to_uv(pos: Pos2, img_rect: Rect) -> [f32; 2] {
        [
            ((pos.x - img_rect.left()) / img_rect.width().max(1.0)).clamp(0.0, 1.0),
            ((pos.y - img_rect.top()) / img_rect.height().max(1.0)).clamp(0.0, 1.0),
        ]
    }

    fn screen_to_uv_unclamped(pos: Pos2, img_rect: Rect) -> [f32; 2] {
        [
            (pos.x - img_rect.left()) / img_rect.width().max(1.0),
            (pos.y - img_rect.top()) / img_rect.height().max(1.0),
        ]
    }

    fn uv_to_screen(uv: [f32; 2], img_rect: Rect) -> Pos2 {
        pos2(
            img_rect.left() + uv[0] * img_rect.width(),
            img_rect.top() + uv[1] * img_rect.height(),
        )
    }

    fn canvas_view_is_cropped(&self) -> bool {
        !self.show_before_raw
            && self.active_tool != ComposeTool::Crop
            && self.doc.canvas.has_geometry_transform()
    }

    fn pointer_screen_to_base_uv(&self, pos: Pos2, img_rect: Rect) -> [f32; 2] {
        let raw_uv = Self::screen_to_uv(pos, img_rect);
        if self.canvas_view_is_cropped() {
            let base = rawr_gpu::cropped_uv_to_base_uv(
                raw_uv,
                self.base_width,
                self.base_height,
                &self.doc.canvas,
            );
            [base[0].clamp(0.0, 1.0), base[1].clamp(0.0, 1.0)]
        } else {
            raw_uv
        }
    }

    fn pointer_screen_to_base_uv_unclamped(&self, pos: Pos2, img_rect: Rect) -> [f32; 2] {
        let raw_uv = Self::screen_to_uv_unclamped(pos, img_rect);
        if self.canvas_view_is_cropped() {
            rawr_gpu::cropped_uv_to_base_uv(
                raw_uv,
                self.base_width,
                self.base_height,
                &self.doc.canvas,
            )
        } else {
            raw_uv
        }
    }

    fn base_uv_to_screen(&self, base_uv: [f32; 2], img_rect: Rect) -> Pos2 {
        let disp_uv = if self.canvas_view_is_cropped() {
            rawr_gpu::base_uv_to_cropped_uv(
                base_uv,
                self.base_width,
                self.base_height,
                &self.doc.canvas,
            )
        } else {
            base_uv
        };
        Self::uv_to_screen(disp_uv, img_rect)
    }

    fn transform_screen_corners_for_view(&self, xf: &LayerTransform, img_rect: Rect) -> [Pos2; 4] {
        [
            self.base_uv_to_screen(xf.forward_map_uv([0.0, 0.0]), img_rect),
            self.base_uv_to_screen(xf.forward_map_uv([1.0, 0.0]), img_rect),
            self.base_uv_to_screen(xf.forward_map_uv([1.0, 1.0]), img_rect),
            self.base_uv_to_screen(xf.forward_map_uv([0.0, 1.0]), img_rect),
        ]
    }

    fn handle_canvas_tool_interaction(
        &mut self,
        ctx: &egui::Context,
        response: &egui::Response,
        img_rect: Rect,
        gpu: Option<(&rawr_gpu::wgpu::Device, &rawr_gpu::wgpu::Queue)>,
    ) {
        let alt_down = ctx.input(|i| i.modifiers.alt);
        let shift_down = ctx.input(|i| i.modifiers.shift);
        let primary_clicked = response.clicked_by(egui::PointerButton::Primary);
        let double_clicked = response.double_clicked_by(egui::PointerButton::Primary);
        let drag_started = response.drag_started_by(egui::PointerButton::Primary);
        let dragged = response.dragged_by(egui::PointerButton::Primary);
        let drag_stopped = response.drag_stopped_by(egui::PointerButton::Primary);
        let pointer_pos = response.interact_pointer_pos();
        let pointer_uv_disp = pointer_pos.map(|p| Self::screen_to_uv(p, img_rect));
        let pointer_uv = pointer_pos.map(|p| self.pointer_screen_to_base_uv(p, img_rect));
        let pointer_uv_raw =
            pointer_pos.map(|p| self.pointer_screen_to_base_uv_unclamped(p, img_rect));

        match self.active_tool {
            ComposeTool::MoveTransform => {
                self.handle_move_transform_interaction(
                    pointer_pos,
                    pointer_uv_raw,
                    img_rect,
                    drag_started,
                    dragged,
                    drag_stopped,
                    shift_down,
                    alt_down,
                );
            }

            ComposeTool::Marquee => {
                if drag_started && let Some(uv) = pointer_uv {
                    self.marquee_drag_start_uv = Some(uv);
                    self.marquee_drag_current_uv = Some(uv);
                }
                if dragged && let Some(uv) = pointer_uv {
                    self.marquee_drag_current_uv = Some(uv);
                }
                if drag_stopped
                    && let (Some(a), Some(b)) = (
                        self.marquee_drag_start_uv.take(),
                        self.marquee_drag_current_uv.take(),
                    )
                {
                    let (bw, bh) = self.base_dims();
                    let rect_uv = compute_marquee_rect_uv(a, b, shift_down, alt_down, (bw, bh));
                    let cand = if self.marquee_ellipse {
                        SelectionState::from_ellipse_marquee(bw, bh, rect_uv, 0.0)
                    } else {
                        SelectionState::from_rect_marquee(bw, bh, rect_uv, 0.0)
                    };
                    self.apply_selection_candidate(cand);
                    self.status_note = Some(if self.marquee_ellipse {
                        tr("Elliptical Marquee selection updated").to_owned()
                    } else {
                        tr("Rectangular Marquee selection updated").to_owned()
                    });
                }
            }

            ComposeTool::LassoSelect => {
                if drag_started && let Some(uv) = pointer_uv {
                    self.active_lasso.clear();
                    self.active_lasso.push(uv);
                }
                if dragged && let Some(uv) = pointer_uv {
                    let push = self.active_lasso.last().is_none_or(|last| {
                        let dx = last[0] - uv[0];
                        let dy = last[1] - uv[1];
                        dx * dx + dy * dy > 0.00004
                    });
                    if push {
                        self.active_lasso.push(uv);
                    }
                }
                if drag_stopped && self.active_lasso.len() >= 3 {
                    let (bw, bh) = self.base_dims();
                    let candidate = SelectionState::from_lasso(bw, bh, &self.active_lasso);
                    self.active_lasso.clear();
                    self.apply_selection_candidate(candidate);
                    self.status_note = Some(tr("Lasso selection updated").to_owned());
                } else if drag_stopped {
                    self.active_lasso.clear();
                }
            }

            ComposeTool::PolyLasso => {
                if double_clicked && self.active_poly_lasso.len() >= 3 {
                    let (bw, bh) = self.base_dims();
                    let poly = std::mem::take(&mut self.active_poly_lasso);
                    let cand = SelectionState::from_lasso(bw, bh, &poly);
                    self.apply_selection_candidate(cand);
                    self.status_note = Some(tr("Polygonal Lasso selection updated").to_owned());
                } else if primary_clicked && let (Some(pos), Some(uv)) = (pointer_pos, pointer_uv) {
                    let close_on_first = self.active_poly_lasso.len() >= 3
                        && self
                            .base_uv_to_screen(self.active_poly_lasso[0], img_rect)
                            .distance(pos)
                            <= 10.0;
                    if close_on_first {
                        let (bw, bh) = self.base_dims();
                        let poly = std::mem::take(&mut self.active_poly_lasso);
                        let cand = SelectionState::from_lasso(bw, bh, &poly);
                        self.apply_selection_candidate(cand);
                        self.status_note = Some(tr("Polygonal Lasso selection updated").to_owned());
                    } else {
                        self.active_poly_lasso.push(uv);
                    }
                }
            }

            ComposeTool::MagicWand => {
                if primary_clicked && let Some(uv) = pointer_uv {
                    let (bw, bh, src) = self.uncropped_sample_rgba8(gpu);
                    if self.color_range_mode {
                        if let Some(rgba) = sample_rgba8_nearest(&src, bw, bh, uv) {
                            let rgb = [f32_to_u8(rgba[0]), f32_to_u8(rgba[1]), f32_to_u8(rgba[2])];
                            self.apply_color_range_from_rgb(rgb);
                        }
                    } else {
                        let candidate = SelectionState::from_magic_wand(
                            &src,
                            bw,
                            bh,
                            uv,
                            self.wand_tolerance,
                            self.wand_contiguous,
                        );
                        self.apply_selection_candidate(candidate);
                        self.status_note = Some(tr("Magic Wand selection updated").to_owned());
                    }
                }
            }

            ComposeTool::Crop => {
                self.handle_crop_interaction(
                    pointer_pos,
                    pointer_uv,
                    img_rect,
                    drag_started,
                    dragged,
                    drag_stopped,
                );
            }

            ComposeTool::Liquify => {
                if (drag_started || primary_clicked)
                    && let Some(uv) = pointer_uv
                {
                    let pre_doc = self.doc.clone();
                    self.stage_pending_undo(tr("Liquify Warp"), Some(pre_doc));
                    self.active_stroke_prev_uv = Some(uv);
                    if primary_clicked {
                        self.apply_liquify_segment(uv, uv);
                        self.commit_pending_undo();
                    }
                }
                if dragged && let Some(uv) = pointer_uv {
                    let prev = self.active_stroke_prev_uv.unwrap_or(uv);
                    self.apply_liquify_segment(prev, uv);
                    self.active_stroke_prev_uv = Some(uv);
                }
                if drag_stopped {
                    self.active_stroke_prev_uv = None;
                    self.commit_pending_undo();
                }
            }

            ComposeTool::PaintBrush | ComposeTool::Eraser => {
                let is_eraser = self.active_tool == ComposeTool::Eraser;
                let lbl = if self.quick_mask_mode {
                    tr("Quick Mask Paint")
                } else if self.edit_mask_mode {
                    tr("Mask Brush")
                } else if is_eraser {
                    tr("Eraser Stroke")
                } else {
                    tr("Paint Stroke")
                };
                if (drag_started || primary_clicked)
                    && let Some(uv) = pointer_uv
                {
                    if !self.quick_mask_mode {
                        let pre_doc = self.doc.clone();
                        self.stage_pending_undo(lbl, Some(pre_doc));
                    }
                    self.active_stroke_prev_uv = Some(uv);
                    self.active_stroke_id = None;
                    self.apply_paint_or_erase_segment(uv, uv, is_eraser);
                    if primary_clicked && !self.quick_mask_mode {
                        self.commit_pending_undo();
                    }
                }
                if dragged && let Some(uv) = pointer_uv {
                    let prev = self.active_stroke_prev_uv.unwrap_or(uv);
                    self.apply_paint_or_erase_segment(prev, uv, is_eraser);
                    self.active_stroke_prev_uv = Some(uv);
                }
                if drag_stopped {
                    self.active_stroke_prev_uv = None;
                    self.active_stroke_id = None;
                    if !self.quick_mask_mode {
                        self.commit_pending_undo();
                    }
                }
            }

            ComposeTool::Gradient => {
                if drag_started && let Some(uv) = pointer_uv {
                    self.gradient_drag_start_uv = Some(uv);
                    self.gradient_drag_current_uv = Some(uv);
                    if !self.quick_mask_mode {
                        let pre_doc = self.doc.clone();
                        self.stage_pending_undo(tr("Gradient"), Some(pre_doc));
                    }
                }
                if dragged && let (Some(a), Some(b)) = (self.gradient_drag_start_uv, pointer_uv) {
                    self.gradient_drag_current_uv = Some(b);
                    // Live update when editing an existing GradientFill layer
                    if !self.quick_mask_mode
                        && !self.edit_mask_mode
                        && let Some(idx) = self.selected_layer_index()
                        && !self.doc.layers[idx].locked
                        && let ComposeLayerKind::GradientFill {
                            start_rgba,
                            end_rgba,
                            start_uv,
                            end_uv,
                            radial,
                        } = &mut self.doc.layers[idx].kind
                    {
                        *start_uv = a;
                        *end_uv = b;
                        *start_rgba = self.fg_color;
                        *end_rgba = if self.gradient_to_transparent {
                            [self.fg_color[0], self.fg_color[1], self.fg_color[2], 0.0]
                        } else {
                            self.bg_color
                        };
                        *radial = self.gradient_radial;
                        self.mark_doc_dirty();
                    }
                }
                if drag_stopped
                    && let (Some(a), Some(b)) = (
                        self.gradient_drag_start_uv.take(),
                        self.gradient_drag_current_uv.take(),
                    )
                {
                    self.apply_gradient_vector(a, b);
                }
            }

            ComposeTool::PaintBucket => {
                if primary_clicked && let Some(uv) = pointer_uv {
                    self.apply_paint_bucket(uv);
                }
            }

            ComposeTool::CloneStamp | ComposeTool::HealBrush => {
                let is_heal = self.active_tool == ComposeTool::HealBrush;
                if alt_down
                    && (primary_clicked || drag_started)
                    && let Some(uv) = pointer_uv
                {
                    self.clone_source_uv = Some(uv);
                    self.status_note = Some(tr_format!(
                        "Sample source set at ({0}%, {1}%)",
                        format_args!("{:.0}", uv[0] * 100.0),
                        format_args!("{:.0}", uv[1] * 100.0)
                    ));
                    return;
                }
                if (drag_started || primary_clicked)
                    && let Some(uv) = pointer_uv
                {
                    let Some(src_uv) = self.clone_source_uv else {
                        self.status_note =
                            Some(tr("Alt-click on canvas to set sample source").to_owned());
                        return;
                    };
                    let pre_doc = self.doc.clone();
                    let lbl = if is_heal {
                        tr("Heal Brush")
                    } else {
                        tr("Clone Stamp")
                    };
                    self.stage_pending_undo(lbl, Some(pre_doc));
                    self.active_stroke_prev_uv = Some(uv);
                    let kind = if is_heal {
                        RetouchStrokeKind::HealBrush {
                            source_uv: src_uv,
                            opacity: self.brush_opacity,
                        }
                    } else {
                        RetouchStrokeKind::CloneStamp {
                            source_uv: src_uv,
                            opacity: self.brush_opacity,
                        }
                    };
                    self.begin_or_apply_retouch_stroke(kind, uv);
                    if primary_clicked {
                        self.commit_pending_undo();
                    }
                }
                if dragged && let Some(uv) = pointer_uv {
                    self.extend_or_apply_retouch_stroke(uv);
                    self.active_stroke_prev_uv = Some(uv);
                }
                if drag_stopped {
                    self.active_stroke_id = None;
                    self.active_stroke_prev_uv = None;
                    self.commit_pending_undo();
                }
            }

            ComposeTool::DodgeBurn => {
                if (drag_started || primary_clicked)
                    && let Some(uv) = pointer_uv
                {
                    let pre_doc = self.doc.clone();
                    self.stage_pending_undo(tr(self.dodge_mode.label()), Some(pre_doc));
                    self.active_stroke_prev_uv = Some(uv);
                    let kind = self.current_dodge_burn_kind();
                    self.begin_or_apply_retouch_stroke(kind, uv);
                    if primary_clicked {
                        self.commit_pending_undo();
                    }
                }
                if dragged && let Some(uv) = pointer_uv {
                    self.extend_or_apply_retouch_stroke(uv);
                    self.active_stroke_prev_uv = Some(uv);
                }
                if drag_stopped {
                    self.active_stroke_id = None;
                    self.active_stroke_prev_uv = None;
                    self.commit_pending_undo();
                }
            }

            ComposeTool::PatchMove => {
                if response.secondary_clicked() {
                    self.patch_lasso_uv.clear();
                    self.patch_drag_start_uv = None;
                    self.patch_drag_current_uv = None;
                    return;
                }
                if self.patch_lasso_uv.len() < 3 {
                    if drag_started && let Some(uv) = pointer_uv {
                        self.patch_lasso_uv.clear();
                        self.patch_lasso_uv.push(uv);
                    }
                    if dragged && let Some(uv) = pointer_uv {
                        let push = self.patch_lasso_uv.last().is_none_or(|last| {
                            let dx = last[0] - uv[0];
                            let dy = last[1] - uv[1];
                            dx * dx + dy * dy > 0.00005
                        });
                        if push {
                            self.patch_lasso_uv.push(uv);
                        }
                    }
                    if drag_stopped && self.patch_lasso_uv.len() < 3 {
                        self.patch_lasso_uv.clear();
                    }
                } else {
                    if drag_started && let Some(uv) = pointer_uv {
                        self.patch_drag_start_uv = Some(uv);
                        self.patch_drag_current_uv = Some(uv);
                    }
                    if dragged && let Some(uv) = pointer_uv {
                        self.patch_drag_current_uv = Some(uv);
                    }
                    if drag_stopped
                        && let (Some(start), Some(end)) = (
                            self.patch_drag_start_uv.take(),
                            self.patch_drag_current_uv.take(),
                        )
                    {
                        let offset = [end[0] - start[0], end[1] - start[1]];
                        if offset[0].abs() + offset[1].abs() > 0.005 {
                            if !self.can_retouch_selected_layer() {
                                self.patch_lasso_uv.clear();
                                return;
                            }
                            self.commit_pending_undo();
                            let id = self.alloc_stroke_id();
                            let lasso = std::mem::take(&mut self.patch_lasso_uv);
                            let stroke = RetouchStroke {
                                id,
                                kind: RetouchStrokeKind::PatchTransfer {
                                    lasso_uv: lasso,
                                    target_offset_uv: offset,
                                    move_mode: self.patch_move_mode,
                                },
                                points_uv: Vec::new(),
                                radius_uv: self.brush_radius_uv,
                                hardness: self.brush_hardness,
                                target_layer_id: self.selected_layer_id.clone(),
                                sample_all_layers: self.sample_all_layers,
                                selection_mask: self.selection.as_ref().map(|s| s.to_layer_mask()),
                            };
                            self.doc.retouch_strokes.push(stroke);
                            let label = if self.patch_move_mode {
                                tr("Content-Aware Move")
                            } else {
                                tr("Patch Transfer")
                            };
                            self.push_history_entry(label);
                            self.status_note = Some(tr_format!("Applied {0}", label));
                        }
                    }
                }
            }

            ComposeTool::PenPath => {
                if drag_started && let (Some(pos), Some(uv)) = (pointer_pos, pointer_uv) {
                    let close_on_first = self.active_pen_path.anchors.len() >= 3
                        && !self.active_pen_path.closed
                        && self
                            .base_uv_to_screen(self.active_pen_path.anchors[0].pos_uv, img_rect)
                            .distance(pos)
                            <= 10.0;
                    if close_on_first {
                        self.active_pen_path.closed = true;
                        self.pen_dragging_handle = false;
                        self.status_note = Some(tr("Closed Pen Bezier path").to_owned());
                    } else if !self.active_pen_path.closed {
                        self.active_pen_path.anchors.push(BezierAnchor::corner(uv));
                        self.pen_dragging_handle = true;
                    }
                } else if primary_clicked
                    && !self.pen_dragging_handle
                    && let (Some(pos), Some(uv)) = (pointer_pos, pointer_uv)
                {
                    let close_on_first = self.active_pen_path.anchors.len() >= 3
                        && !self.active_pen_path.closed
                        && self
                            .base_uv_to_screen(self.active_pen_path.anchors[0].pos_uv, img_rect)
                            .distance(pos)
                            <= 10.0;
                    if close_on_first {
                        self.active_pen_path.closed = true;
                        self.status_note = Some(tr("Closed Pen Bezier path").to_owned());
                    } else if !self.active_pen_path.closed {
                        self.active_pen_path.anchors.push(BezierAnchor::corner(uv));
                    }
                }
                if dragged
                    && self.pen_dragging_handle
                    && let Some(uv) = pointer_uv
                    && let Some(last) = self.active_pen_path.anchors.last_mut()
                {
                    last.out_handle_uv = uv;
                    last.in_handle_uv =
                        [2.0 * last.pos_uv[0] - uv[0], 2.0 * last.pos_uv[1] - uv[1]];
                }
                if drag_stopped {
                    self.pen_dragging_handle = false;
                }
            }

            ComposeTool::Text => {
                if primary_clicked && let Some(uv) = pointer_uv {
                    let offset = [uv[0] - 0.5, uv[1] - 0.5];
                    if let Some(idx) = self.selected_layer_index()
                        && matches!(self.doc.layers[idx].kind, ComposeLayerKind::Text(_))
                        && !self.doc.layers[idx].locked
                    {
                        self.commit_pending_undo();
                        self.doc.layers[idx].transform.offset_uv = offset;
                        self.push_history_entry(tr("Move Text Layer"));
                    } else {
                        self.add_text_layer(offset);
                    }
                }
            }

            ComposeTool::Shape => {
                if drag_started && let Some(uv) = pointer_uv {
                    self.shape_drag_start_uv = Some(uv);
                    self.shape_drag_current_uv = Some(uv);
                }
                if dragged && let Some(uv) = pointer_uv {
                    self.shape_drag_current_uv = Some(uv);
                }
                if drag_stopped
                    && let (Some(a), Some(b)) = (
                        self.shape_drag_start_uv.take(),
                        self.shape_drag_current_uv.take(),
                    )
                {
                    if self.shape_kind_idx == 2 {
                        // Exact diagonal Line from A to B with identity transform
                        self.add_shape_layer_with_kind(
                            VectorShapeKind::Line {
                                thickness_px: 4.0,
                                start_uv: a,
                                end_uv: b,
                            },
                            LayerTransform::default(),
                        );
                    } else {
                        let [x0, y0, x1, y1] =
                            compute_marquee_rect_uv(a, b, shift_down, alt_down, self.base_dims());
                        let cx = 0.5 * (x0 + x1);
                        let cy = 0.5 * (y0 + y1);
                        let w_uv = (x1 - x0).abs().max(0.02);
                        let h_uv = (y1 - y0).abs().max(0.02);
                        let xform = LayerTransform {
                            offset_uv: [cx - 0.5, cy - 0.5],
                            scale: [w_uv, h_uv],
                            ..Default::default()
                        };
                        self.add_shape_layer(self.shape_kind_idx, xform);
                    }
                }
            }

            ComposeTool::Eyedropper => {
                if (primary_clicked || dragged)
                    && let (Some(disp_uv), Some(base_uv)) = (pointer_uv_disp, pointer_uv)
                {
                    self.ensure_composited(gpu);
                    let (cw, ch) = self.composite_dims();
                    let sampled = if !self.show_before_raw
                        && self.last_composite_rgba8.len() == (cw as usize * ch as usize * 4)
                    {
                        sample_rgba8_nearest(&self.last_composite_rgba8, cw, ch, disp_uv)
                    } else {
                        sample_rgba8_nearest(
                            &self.base_rgba8,
                            self.base_width,
                            self.base_height,
                            base_uv,
                        )
                    };
                    if let Some(rgba) = sampled {
                        self.fg_color = rgba;
                        self.status_note = Some(tr_format!(
                            "Sampled RGB({0},{1},{2})",
                            f32_to_u8(rgba[0]),
                            f32_to_u8(rgba[1]),
                            f32_to_u8(rgba[2])
                        ));
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_move_transform_interaction(
        &mut self,
        pointer_pos: Option<Pos2>,
        pointer_uv: Option<[f32; 2]>,
        img_rect: Rect,
        drag_started: bool,
        dragged: bool,
        drag_stopped: bool,
        shift_down: bool,
        alt_down: bool,
    ) {
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if self.doc.layers[idx].locked {
            return;
        }

        if drag_started && let (Some(pos), Some(uv)) = (pointer_pos, pointer_uv) {
            let xf = self.doc.layers[idx].transform;
            let corners = self.transform_screen_corners_for_view(&xf, img_rect);
            let handle = hit_test_transform_handle_corners(&corners, pos);
            let pre_doc = self.doc.clone();
            self.stage_pending_undo(tr("Transform Layer"), Some(pre_doc));
            self.active_transform_handle = Some(handle);
            self.active_transform_origin_uv = Some(uv);
            self.active_transform_start = xf;
            let center_scr = self.base_uv_to_screen(xf.forward_map_uv([0.5, 0.5]), img_rect);
            self.active_transform_start_angle = (pos.y - center_scr.y)
                .atan2(pos.x - center_scr.x)
                .to_degrees();
        }

        if dragged
            && let (Some(handle), Some(origin), Some(uv), Some(pos)) = (
                self.active_transform_handle,
                self.active_transform_origin_uv,
                pointer_uv,
                pointer_pos,
            )
        {
            self.snap_lines_h.clear();
            self.snap_lines_v.clear();
            let start = self.active_transform_start;
            let mut next = start;

            match handle {
                TransformDragHandle::Move => {
                    let mut dx = uv[0] - origin[0];
                    let mut dy = uv[1] - origin[1];
                    if shift_down {
                        if dx.abs() >= dy.abs() {
                            dy = 0.0;
                        } else {
                            dx = 0.0;
                        }
                    }
                    let mut off_x = (start.offset_uv[0] + dx).clamp(-1.5, 1.5);
                    let mut off_y = (start.offset_uv[1] + dy).clamp(-1.5, 1.5);

                    // Smart snapping to center, thirds, edges, and active guides
                    if self.doc.canvas.snap_to_guides && !alt_down {
                        let threshold = 0.012;
                        let mut targets_x = vec![0.0_f32, 1.0 / 3.0, 0.5, 2.0 / 3.0, 1.0];
                        targets_x.extend_from_slice(&self.doc.canvas.guides_v);
                        let mut targets_y = vec![0.0_f32, 1.0 / 3.0, 0.5, 2.0 / 3.0, 1.0];
                        targets_y.extend_from_slice(&self.doc.canvas.guides_h);

                        let half_w = 0.5 * start.scale[0].abs();
                        let half_h = 0.5 * start.scale[1].abs();
                        let cx = 0.5 + off_x;
                        let cy = 0.5 + off_y;

                        let x_probes = [cx, cx - half_w, cx + half_w];
                        let mut best_dx: f32 = threshold + 1.0;
                        let mut snap_x_line: Option<f32> = None;
                        for probe in x_probes {
                            for &t in &targets_x {
                                let d = t - probe;
                                if d.abs() < best_dx.abs() && d.abs() <= threshold {
                                    best_dx = d;
                                    snap_x_line = Some(t);
                                }
                            }
                        }
                        if let Some(sx) = snap_x_line {
                            off_x += best_dx;
                            self.snap_lines_v.push(sx);
                        }

                        let y_probes = [cy, cy - half_h, cy + half_h];
                        let mut best_dy: f32 = threshold + 1.0;
                        let mut snap_y_line: Option<f32> = None;
                        for probe in y_probes {
                            for &t in &targets_y {
                                let d = t - probe;
                                if d.abs() < best_dy.abs() && d.abs() <= threshold {
                                    best_dy = d;
                                    snap_y_line = Some(t);
                                }
                            }
                        }
                        if let Some(sy) = snap_y_line {
                            off_y += best_dy;
                            self.snap_lines_h.push(sy);
                        }
                    }

                    next.offset_uv = [off_x, off_y];
                }

                TransformDragHandle::Rotate => {
                    let center_scr =
                        self.base_uv_to_screen(start.forward_map_uv([0.5, 0.5]), img_rect);
                    let cur_ang = (pos.y - center_scr.y)
                        .atan2(pos.x - center_scr.x)
                        .to_degrees();
                    let mut deg =
                        start.rotation_deg + (cur_ang - self.active_transform_start_angle);
                    // Wrap to [-180, 180]
                    while deg > 180.0 {
                        deg -= 360.0;
                    }
                    while deg < -180.0 {
                        deg += 360.0;
                    }
                    if shift_down {
                        deg = (deg / 15.0).round() * 15.0;
                    }
                    next.rotation_deg = deg;
                }

                TransformDragHandle::CornerTL
                | TransformDragHandle::CornerTR
                | TransformDragHandle::CornerBR
                | TransformDragHandle::CornerBL
                | TransformDragHandle::EdgeTop
                | TransformDragHandle::EdgeRight
                | TransformDragHandle::EdgeBottom
                | TransformDragHandle::EdgeLeft => {
                    apply_scale_handle_drag(&start, handle, uv, shift_down, alt_down, &mut next);
                }
            }

            self.doc.layers[idx].transform = next;
            self.mark_doc_dirty();
        }

        if drag_stopped {
            self.active_transform_handle = None;
            self.active_transform_origin_uv = None;
            self.snap_lines_h.clear();
            self.snap_lines_v.clear();
            self.commit_pending_undo();
        }
    }

    fn handle_crop_interaction(
        &mut self,
        pointer_pos: Option<Pos2>,
        pointer_uv: Option<[f32; 2]>,
        img_rect: Rect,
        drag_started: bool,
        dragged: bool,
        drag_stopped: bool,
    ) {
        if drag_started && let (Some(pos), Some(uv)) = (pointer_pos, pointer_uv) {
            let [x0, y0, x1, y1] = self.crop_draft_uv;
            let tl = Self::uv_to_screen([x0, y0], img_rect);
            let tr = Self::uv_to_screen([x1, y0], img_rect);
            let br = Self::uv_to_screen([x1, y1], img_rect);
            let bl = Self::uv_to_screen([x0, y1], img_rect);
            let top = pos2(0.5 * (tl.x + tr.x), tl.y);
            let bot = pos2(0.5 * (bl.x + br.x), bl.y);
            let lft = pos2(tl.x, 0.5 * (tl.y + bl.y));
            let rgt = pos2(tr.x, 0.5 * (tr.y + br.y));
            let r = 11.0;
            let handle = if pos.distance(tl) <= r {
                CropDragHandle::TL
            } else if pos.distance(tr) <= r {
                CropDragHandle::TR
            } else if pos.distance(br) <= r {
                CropDragHandle::BR
            } else if pos.distance(bl) <= r {
                CropDragHandle::BL
            } else if pos.distance(top) <= r {
                CropDragHandle::Top
            } else if pos.distance(rgt) <= r {
                CropDragHandle::Right
            } else if pos.distance(bot) <= r {
                CropDragHandle::Bottom
            } else if pos.distance(lft) <= r {
                CropDragHandle::Left
            } else {
                CropDragHandle::Move
            };
            self.crop_drag_handle = Some(handle);
            self.crop_drag_origin_uv = Some(uv);
            self.crop_drag_start_rect = self.crop_draft_uv;
        }
        if dragged
            && let (Some(handle), Some(orig), Some(uv)) =
                (self.crop_drag_handle, self.crop_drag_origin_uv, pointer_uv)
        {
            let [sx0, sy0, sx1, sy1] = self.crop_drag_start_rect;
            let mut r = [sx0, sy0, sx1, sy1];
            let min_span = 0.04;
            match handle {
                CropDragHandle::Move => {
                    let w = sx1 - sx0;
                    let h = sy1 - sy0;
                    let dx = uv[0] - orig[0];
                    let dy = uv[1] - orig[1];
                    let nx0 = (sx0 + dx).clamp(0.0, 1.0 - w);
                    let ny0 = (sy0 + dy).clamp(0.0, 1.0 - h);
                    r = [nx0, ny0, nx0 + w, ny0 + h];
                }
                CropDragHandle::TL => {
                    r[0] = uv[0].clamp(0.0, sx1 - min_span);
                    r[1] = uv[1].clamp(0.0, sy1 - min_span);
                }
                CropDragHandle::TR => {
                    r[2] = uv[0].clamp(sx0 + min_span, 1.0);
                    r[1] = uv[1].clamp(0.0, sy1 - min_span);
                }
                CropDragHandle::BR => {
                    r[2] = uv[0].clamp(sx0 + min_span, 1.0);
                    r[3] = uv[1].clamp(sy0 + min_span, 1.0);
                }
                CropDragHandle::BL => {
                    r[0] = uv[0].clamp(0.0, sx1 - min_span);
                    r[3] = uv[1].clamp(sy0 + min_span, 1.0);
                }
                CropDragHandle::Top => r[1] = uv[1].clamp(0.0, sy1 - min_span),
                CropDragHandle::Bottom => r[3] = uv[1].clamp(sy0 + min_span, 1.0),
                CropDragHandle::Left => r[0] = uv[0].clamp(0.0, sx1 - min_span),
                CropDragHandle::Right => r[2] = uv[0].clamp(sx0 + min_span, 1.0),
            }
            self.crop_draft_uv = r;
            if self.crop_target_aspect().is_some() && !matches!(handle, CropDragHandle::Move) {
                self.enforce_crop_aspect();
            }
        }
        if drag_stopped {
            self.crop_drag_handle = None;
            self.crop_drag_origin_uv = None;
        }
    }

    fn apply_liquify_segment(&mut self, from_uv: [f32; 2], to_uv: [f32; 2]) {
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if self.doc.layers[idx].locked {
            self.status_note = Some(tr("Selected layer is locked").to_owned());
            return;
        }

        let xform = self.doc.layers[idx].transform;
        let is_base = matches!(self.doc.layers[idx].kind, ComposeLayerKind::SmartRawBase);
        let can_liquify = is_base
            || matches!(
                self.doc.layers[idx].kind,
                ComposeLayerKind::PixelLayer { .. } | ComposeLayerKind::ImageFile { .. }
            );
        if !can_liquify {
            self.status_note =
                Some(tr("Liquify works on RAW Base, Pixel, or Image layers").to_owned());
            return;
        }

        let local_from = xform.inverse_map_uv(from_uv);
        let local_to = xform.inverse_map_uv(to_uv);
        let avg_scale = ((xform.scale[0].abs() + xform.scale[1].abs()) * 0.5).max(0.05);
        let local_radius = (self.liquify_radius_uv / avg_scale).clamp(0.005, 0.5);

        let mapped_sel = self.selection.as_ref().map(|sel| {
            if xform.is_identity() {
                sel.clone()
            } else {
                selection_in_layer_space(sel, &xform, sel.width.min(256), sel.height.min(256))
            }
        });
        let sel_arg = mapped_sel
            .as_ref()
            .map(|s| (s.alpha_r8.as_slice(), s.width, s.height));

        if is_base {
            self.doc.liquify.apply_stroke_with_selection(
                self.liquify_tool,
                local_from,
                local_to,
                local_radius,
                self.liquify_strength,
                sel_arg,
            );
        } else {
            let mesh = self.doc.layers[idx]
                .liquify
                .get_or_insert_with(LiquifyMesh::default);
            mesh.apply_stroke_with_selection(
                self.liquify_tool,
                local_from,
                local_to,
                local_radius,
                self.liquify_strength,
                sel_arg,
            );
        }
        self.mark_doc_dirty();
    }

    fn current_dodge_burn_kind(&self) -> RetouchStrokeKind {
        match self.dodge_mode {
            DodgeBurnMode::Dodge => RetouchStrokeKind::Dodge {
                range: self.dodge_range,
                exposure: self.dodge_exposure,
            },
            DodgeBurnMode::Burn => RetouchStrokeKind::Burn {
                range: self.dodge_range,
                exposure: self.dodge_exposure,
            },
            DodgeBurnMode::SpongeSat => RetouchStrokeKind::Sponge {
                saturate: true,
                flow: self.dodge_exposure,
            },
            DodgeBurnMode::SpongeDesat => RetouchStrokeKind::Sponge {
                saturate: false,
                flow: self.dodge_exposure,
            },
            DodgeBurnMode::Blur => RetouchStrokeKind::BlurBrush {
                strength: self.dodge_exposure,
            },
            DodgeBurnMode::Sharpen => RetouchStrokeKind::SharpenBrush {
                strength: self.dodge_exposure,
            },
            DodgeBurnMode::Smudge => RetouchStrokeKind::SmudgeBrush {
                strength: self.dodge_exposure,
            },
        }
    }

    /// Returns `true` if the selected layer is an unlocked raster layer (`SmartRawBase`,
    /// `PixelLayer`, or `ImageFile`) capable of accepting `RetouchStroke` edits. Otherwise sets
    /// an informative `status_note` and returns `false` without mutating document state or Undo.
    fn can_retouch_selected_layer(&mut self) -> bool {
        let Some(idx) = self.selected_layer_index() else {
            return false;
        };
        if self.doc.layers[idx].locked {
            self.status_note = Some(tr("Selected layer is locked").to_owned());
            return false;
        }
        if matches!(
            self.doc.layers[idx].kind,
            ComposeLayerKind::SmartRawBase
                | ComposeLayerKind::PixelLayer { .. }
                | ComposeLayerKind::ImageFile { .. }
        ) {
            true
        } else {
            self.status_note = Some(
                tr("Retouch requires RAW Base, Pixel, or Image layer (or Rasterize)").to_owned(),
            );
            false
        }
    }

    fn begin_or_apply_retouch_stroke(&mut self, kind: RetouchStrokeKind, start_uv: [f32; 2]) {
        if !self.can_retouch_selected_layer() {
            self.active_stroke_id = None;
            if self
                .pending_undo
                .as_ref()
                .is_some_and(|(_, pre)| *pre == self.doc)
            {
                self.pending_undo = None;
            }
            return;
        }
        self.begin_retouch_stroke(kind, start_uv);
    }

    fn extend_or_apply_retouch_stroke(&mut self, uv: [f32; 2]) {
        self.extend_retouch_stroke(uv);
    }

    fn begin_retouch_stroke(&mut self, kind: RetouchStrokeKind, start_uv: [f32; 2]) {
        let id = self.alloc_stroke_id();
        self.doc.retouch_strokes.push(RetouchStroke {
            id,
            kind,
            points_uv: vec![start_uv],
            radius_uv: self.brush_radius_uv,
            hardness: self.brush_hardness,
            target_layer_id: self.selected_layer_id.clone(),
            sample_all_layers: self.sample_all_layers,
            selection_mask: self.selection.as_ref().map(|s| s.to_layer_mask()),
        });
        self.active_stroke_id = Some(id);
        self.mark_doc_dirty();
    }

    fn extend_retouch_stroke(&mut self, uv: [f32; 2]) {
        let Some(active_id) = self.active_stroke_id else {
            return;
        };
        if let Some(stroke) = self
            .doc
            .retouch_strokes
            .iter_mut()
            .rev()
            .find(|s| s.id == active_id)
        {
            let should_push = stroke.points_uv.last().is_none_or(|last| {
                let dx = last[0] - uv[0];
                let dy = last[1] - uv[1];
                dx * dx + dy * dy > 0.00001
            });
            if should_push {
                stroke.points_uv.push(uv);
                self.mark_doc_dirty();
            }
        }
    }

    fn apply_gradient_vector(&mut self, a: [f32; 2], b: [f32; 2]) {
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        if dx * dx + dy * dy < 1e-6 {
            self.pending_undo = None;
            return;
        }

        // Mode 1: Quick Mask -> draw gradient directly onto active selection_raw
        if self.quick_mask_mode {
            let (bw, bh) = self.base_dims();
            let raw = self
                .selection_raw
                .get_or_insert_with(|| SelectionState::empty(bw, bh));
            paint_gradient_r8(
                &mut raw.alpha_r8,
                raw.width,
                raw.height,
                a,
                b,
                self.gradient_radial,
                None,
            );
            self.recompute_refined_selection();
            self.status_note = Some(tr("Painted Quick Mask gradient").to_owned());
            return;
        }

        // Mode 2: Edit Layer Mask -> draw gradient directly onto layer mask
        if self.edit_mask_mode
            && let Some(idx) = self.selected_layer_index()
            && !self.doc.layers[idx].locked
        {
            if self.doc.layers[idx].mask.is_none() {
                let (mw, mh) = self.default_mask_dims();
                self.doc.layers[idx].mask = Some(ComposeLayerMask::solid(mw, mh, 255));
            }
            let sel = self.selection.as_ref();
            if let Some(mask) = &mut self.doc.layers[idx].mask {
                let (mw, mh) = (mask.width, mask.height);
                paint_gradient_r8(mask.alpha_mut(), mw, mh, a, b, self.gradient_radial, sel);
            }
            self.commit_pending_undo();
            self.status_note = Some(tr("Applied gradient to layer mask").to_owned());
            return;
        }

        // Mode 3: If selected layer is already GradientFill, commit the live update
        if let Some(idx) = self.selected_layer_index()
            && !self.doc.layers[idx].locked
            && matches!(
                self.doc.layers[idx].kind,
                ComposeLayerKind::GradientFill { .. }
            )
        {
            self.commit_pending_undo();
            self.status_note = Some(tr("Updated Gradient Fill layer").to_owned());
            return;
        }

        // Mode 4: Create a new GradientFill layer with the dragged start/end vector
        self.pending_undo = None;
        self.commit_pending_undo();
        let id = self.alloc_layer_id("grad");
        let end_rgba = if self.gradient_to_transparent {
            [self.fg_color[0], self.fg_color[1], self.fg_color[2], 0.0]
        } else {
            self.bg_color
        };
        let layer = make_layer(
            id.clone(),
            tr("Gradient Fill").to_owned(),
            ComposeLayerKind::GradientFill {
                start_rgba: self.fg_color,
                end_rgba,
                start_uv: a,
                end_uv: b,
                radial: self.gradient_radial,
            },
        );
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr("Add Gradient Fill"));
    }

    fn apply_paint_bucket(&mut self, uv: [f32; 2]) {
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if self.doc.layers[idx].locked {
            self.status_note = Some(tr("Selected layer is locked").to_owned());
            return;
        }
        let xform = self.doc.layers[idx].transform;
        let fill_px = [
            f32_to_u8(self.fg_color[0]),
            f32_to_u8(self.fg_color[1]),
            f32_to_u8(self.fg_color[2]),
            f32_to_u8(self.fg_color[3]),
        ];
        let tol = self.bucket_tolerance;
        let contig = self.bucket_contiguous;
        let sel_opt = self.selection.clone();

        if matches!(
            self.doc.layers[idx].kind,
            ComposeLayerKind::PixelLayer { .. }
        ) {
            self.commit_pending_undo();
            let layer_id = self.doc.layers[idx].id.clone();
            if let ComposeLayerKind::PixelLayer {
                width,
                height,
                rgba8,
            } = &mut self.doc.layers[idx].kind
            {
                let local_uv = xform.inverse_map_uv(uv);
                let layer_sel = sel_opt.as_ref().map(|s| {
                    if xform.is_identity() {
                        s.clone()
                    } else {
                        selection_in_layer_space(s, &xform, *width, *height)
                    }
                });
                flood_fill_rgba8(
                    Arc::make_mut(rgba8).as_mut_slice(),
                    *width,
                    *height,
                    local_uv,
                    fill_px,
                    tol,
                    contig,
                    layer_sel.as_ref(),
                );
            }
            self.invalidate_layer_thumb(&layer_id);
            self.push_history_entry(tr("Paint Bucket Fill"));
            self.status_note = Some(tr("Applied Paint Bucket flood fill").to_owned());
        } else {
            self.status_note = Some(
                tr("Paint Bucket requires a Pixel Layer (add Pixel Layer or Rasterize)").to_owned(),
            );
        }
    }

    fn apply_paint_or_erase_segment(
        &mut self,
        from_uv: [f32; 2],
        to_uv: [f32; 2],
        is_eraser: bool,
    ) {
        // Mode 0: Quick Mask mode paints/erases directly onto selection_raw
        if self.quick_mask_mode {
            let (bw, bh) = self.base_dims();
            let raw = self
                .selection_raw
                .get_or_insert_with(|| SelectionState::empty(bw, bh));
            let target_val = if is_eraser { 0.0 } else { 1.0 };
            dab_segment_r8(
                &mut raw.alpha_r8,
                raw.width,
                raw.height,
                from_uv,
                to_uv,
                self.brush_radius_uv,
                self.brush_hardness,
                self.brush_opacity,
                target_val,
                &LayerTransform::default(),
                None,
            );
            self.recompute_refined_selection();
            return;
        }

        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if self.doc.layers[idx].locked {
            self.status_note = Some(tr("Selected layer is locked").to_owned());
            return;
        }

        // Mode A: Paint or erase directly on the selected layer's ComposeLayerMask
        if self.edit_mask_mode {
            if self.doc.layers[idx].mask.is_none() {
                let (mw, mh) = self.default_mask_dims();
                self.doc.layers[idx].mask = Some(ComposeLayerMask::solid(mw, mh, 255));
            }
            let target_alpha = if is_eraser || !self.mask_paint_white {
                0.0
            } else {
                1.0
            };
            let mask_xform = if self.doc.layers[idx].mask_linked {
                self.doc.layers[idx].transform
            } else {
                LayerTransform::default()
            };
            let local_from = mask_xform.inverse_map_uv(from_uv);
            let local_to = mask_xform.inverse_map_uv(to_uv);
            let avg_scale =
                ((mask_xform.scale[0].abs() + mask_xform.scale[1].abs()) * 0.5).max(0.05);
            let radius = self.brush_radius_uv / avg_scale;
            let hardness = self.brush_hardness;
            let opacity = self.brush_opacity;
            let sel = self.selection.as_ref();
            if let Some(mask) = &mut self.doc.layers[idx].mask {
                let (mw, mh) = (mask.width, mask.height);
                dab_segment_r8(
                    mask.alpha_mut(),
                    mw,
                    mh,
                    local_from,
                    local_to,
                    radius,
                    hardness,
                    opacity,
                    target_alpha,
                    &mask_xform,
                    sel,
                );
                self.mark_doc_dirty();
            }
            return;
        }

        // Mode B: Paint or erase directly on a PixelLayer RGBA8 buffer (mapping local UV -> canvas UV for selection!)
        let layer_id = self.doc.layers[idx].id.clone();
        let xform = self.doc.layers[idx].transform;
        if let ComposeLayerKind::PixelLayer {
            width,
            height,
            rgba8,
        } = &mut self.doc.layers[idx].kind
        {
            let local_from = xform.inverse_map_uv(from_uv);
            let local_to = xform.inverse_map_uv(to_uv);
            let avg_scale = ((xform.scale[0].abs() + xform.scale[1].abs()) * 0.5).max(0.05);
            let local_radius = self.brush_radius_uv / avg_scale;
            let sel = self.selection.as_ref();
            dab_segment_rgba8(
                Arc::make_mut(rgba8).as_mut_slice(),
                *width,
                *height,
                local_from,
                local_to,
                local_radius,
                self.brush_hardness,
                self.brush_opacity,
                self.fg_color,
                is_eraser,
                &xform,
                sel,
            );
            self.invalidate_layer_thumb(&layer_id);
            self.mark_doc_dirty();
            return;
        }

        // Mode C: Non-destructive RetouchStroke on SmartRawBase / ImageFile layers only
        if !matches!(
            self.doc.layers[idx].kind,
            ComposeLayerKind::SmartRawBase | ComposeLayerKind::ImageFile { .. }
        ) {
            self.active_stroke_id = None;
            if self
                .pending_undo
                .as_ref()
                .is_some_and(|(_, pre)| *pre == self.doc)
            {
                self.pending_undo = None;
            }
            self.status_note = Some(
                tr("Retouch requires RAW Base, Pixel, or Image layer (or Rasterize)").to_owned(),
            );
            return;
        }
        if self.active_stroke_id.is_none() {
            let kind = if is_eraser {
                RetouchStrokeKind::Erase {
                    opacity: self.brush_opacity,
                }
            } else {
                RetouchStrokeKind::Paint {
                    color_rgba: self.fg_color,
                    opacity: self.brush_opacity,
                }
            };
            self.begin_retouch_stroke(kind, from_uv);
        }
        self.extend_retouch_stroke(to_uv);
    }

    fn paint_rulers(&self, painter: &egui::Painter, full_avail: Rect, img_rect: Rect) {
        let (cw, ch) = self.composite_dims();
        let bg = theme::BG_TOPBAR;
        let tick_col = theme::TEXT_MUTED;

        // Top horizontal ruler
        let top_rect = Rect::from_min_max(
            pos2(full_avail.left() + RULER_THICKNESS, full_avail.top()),
            pos2(full_avail.right(), full_avail.top() + RULER_THICKNESS),
        );
        painter.rect_filled(top_rect, CornerRadius::ZERO, bg);
        painter.line_segment(
            [top_rect.left_bottom(), top_rect.right_bottom()],
            Stroke::new(1.0, theme::BORDER_HAIRLINE),
        );

        // Left vertical ruler
        let left_rect = Rect::from_min_max(
            pos2(full_avail.left(), full_avail.top() + RULER_THICKNESS),
            pos2(full_avail.left() + RULER_THICKNESS, full_avail.bottom()),
        );
        painter.rect_filled(left_rect, CornerRadius::ZERO, bg);
        painter.line_segment(
            [left_rect.right_top(), left_rect.right_bottom()],
            Stroke::new(1.0, theme::BORDER_HAIRLINE),
        );

        // Top-left corner square
        let corner = Rect::from_min_size(full_avail.min, vec2(RULER_THICKNESS, RULER_THICKNESS));
        painter.rect_filled(corner, CornerRadius::ZERO, theme::BG_PANEL);

        let px_per_img_px_x = img_rect.width() / cw.max(1) as f32;
        let step_x = nice_ruler_step(60.0 / px_per_img_px_x.max(1e-3));
        let mut x_px = 0.0_f32;
        while x_px <= cw as f32 {
            let sx = img_rect.left() + (x_px / cw.max(1) as f32) * img_rect.width();
            if sx >= top_rect.left() && sx <= top_rect.right() {
                painter.line_segment(
                    [
                        pos2(sx, top_rect.bottom() - 6.0),
                        pos2(sx, top_rect.bottom()),
                    ],
                    Stroke::new(1.0, tick_col),
                );
                painter.text(
                    pos2(sx + 2.0, top_rect.top() + 1.0),
                    Align2::LEFT_TOP,
                    format!("{:.0}", x_px),
                    FontId::monospace(8.5),
                    tick_col,
                );
            }
            x_px += step_x;
        }

        let px_per_img_px_y = img_rect.height() / ch.max(1) as f32;
        let step_y = nice_ruler_step(60.0 / px_per_img_px_y.max(1e-3));
        let mut y_px = 0.0_f32;
        while y_px <= ch as f32 {
            let sy = img_rect.top() + (y_px / ch.max(1) as f32) * img_rect.height();
            if sy >= left_rect.top() && sy <= left_rect.bottom() {
                painter.line_segment(
                    [
                        pos2(left_rect.right() - 6.0, sy),
                        pos2(left_rect.right(), sy),
                    ],
                    Stroke::new(1.0, tick_col),
                );
            }
            y_px += step_y;
        }
    }

    fn paint_canvas_overlays(
        &self,
        ctx: &egui::Context,
        painter: &egui::Painter,
        response: &egui::Response,
        img_rect: Rect,
    ) {
        // 0. User guides & active smart-snap alignment lines
        let guide_painter = painter.with_clip_rect(img_rect);
        if self.show_rulers {
            let guide_stroke = Stroke::new(1.0, Color32::from_rgb(0, 200, 230));
            for &v in &self.doc.canvas.guides_h {
                let p0 = self.base_uv_to_screen([0.0, v], img_rect);
                let p1 = self.base_uv_to_screen([1.0, v], img_rect);
                guide_painter.line_segment([p0, p1], guide_stroke);
            }
            for &u in &self.doc.canvas.guides_v {
                let p0 = self.base_uv_to_screen([u, 0.0], img_rect);
                let p1 = self.base_uv_to_screen([u, 1.0], img_rect);
                guide_painter.line_segment([p0, p1], guide_stroke);
            }
        }
        let snap_stroke = Stroke::new(1.2, Color32::from_rgb(60, 240, 255));
        for &v in &self.snap_lines_h {
            let p0 = self.base_uv_to_screen([0.0, v], img_rect);
            let p1 = self.base_uv_to_screen([1.0, v], img_rect);
            guide_painter.line_segment([p0, p1], snap_stroke);
        }
        for &u in &self.snap_lines_v {
            let p0 = self.base_uv_to_screen([u, 0.0], img_rect);
            let p1 = self.base_uv_to_screen([u, 1.0], img_rect);
            guide_painter.line_segment([p0, p1], snap_stroke);
        }

        // 1. Liquify freeze overlay (per-layer or base)
        if self.active_tool == ComposeTool::Liquify
            && self.show_freeze_overlay
            && let Some(idx) = self.selected_layer_index()
        {
            let xform = self.doc.layers[idx].transform;
            let mesh_opt = if matches!(self.doc.layers[idx].kind, ComposeLayerKind::SmartRawBase) {
                Some(&self.doc.liquify)
            } else {
                self.doc.layers[idx].liquify.as_ref()
            };
            if let Some(mesh) = mesh_opt {
                let gw = mesh.grid_w as usize;
                let gh = mesh.grid_h as usize;
                if gw >= 2 && gh >= 2 && mesh.freeze.len() == gw * gh {
                    let p00 = self.base_uv_to_screen(xform.forward_map_uv([0.0, 0.0]), img_rect);
                    let p10 = self.base_uv_to_screen(xform.forward_map_uv([1.0, 0.0]), img_rect);
                    let p01 = self.base_uv_to_screen(xform.forward_map_uv([0.0, 1.0]), img_rect);
                    let cell_w = (p00.distance(p10) / (gw - 1) as f32).max(1.0);
                    let cell_h = (p00.distance(p01) / (gh - 1) as f32).max(1.0);
                    for gy in 0..gh {
                        for gx in 0..gw {
                            let f = mesh.freeze[gy * gw + gx];
                            if f > 0.05 {
                                let uv = xform.forward_map_uv([
                                    gx as f32 / (gw - 1) as f32,
                                    gy as f32 / (gh - 1) as f32,
                                ]);
                                let c = self.base_uv_to_screen(uv, img_rect);
                                let r = Rect::from_center_size(c, vec2(cell_w, cell_h));
                                guide_painter.rect_filled(
                                    r,
                                    CornerRadius::ZERO,
                                    Color32::from_rgba_unmultiplied(220, 50, 50, (f * 110.0) as u8),
                                );
                            }
                        }
                    }
                }
            }
        }

        // 2. Interactive Free Transform handles on MoveTransform tool
        if self.active_tool == ComposeTool::MoveTransform
            && let Some(idx) = self.selected_layer_index()
            && !self.doc.layers[idx].locked
            && !matches!(
                self.doc.layers[idx].kind,
                ComposeLayerKind::Adjustment(_) | ComposeLayerKind::Group { .. }
            )
            && (idx > 0 || !self.doc.layers[idx].transform.is_identity())
        {
            let xf = self.doc.layers[idx].transform;
            let corners = self.transform_screen_corners_for_view(&xf, img_rect);
            let mut outline = corners.to_vec();
            outline.push(corners[0]);
            let box_col = Color32::from_rgb(130, 195, 255);
            painter.add(Shape::line(outline, Stroke::new(1.2, box_col)));

            let edges = transform_screen_edges(&corners);
            let rot_pt = transform_rotate_handle_pos(&corners);
            // Rotation stem & circle handle
            painter.line_segment([edges[0], rot_pt], Stroke::new(1.2, box_col));
            painter.circle_filled(rot_pt, 4.5, Color32::WHITE);
            painter.circle_stroke(rot_pt, 4.5, Stroke::new(1.2, box_col));

            // 4 corner handles + 4 edge midpoint handles
            for &p in corners.iter().chain(edges.iter()) {
                let r = Rect::from_center_size(p, vec2(7.0, 7.0));
                painter.rect_filled(r, CornerRadius::ZERO, Color32::WHITE);
                painter.rect_stroke(
                    r,
                    CornerRadius::ZERO,
                    Stroke::new(1.0, box_col),
                    StrokeKind::Outside,
                );
            }

            // Live W/H/Angle HUD readout near transform box while dragging
            if self.active_transform_handle.is_some() {
                let hud = format!(
                    "W:{:.0}% H:{:.0}% R:{:.1}d",
                    xf.scale[0] * 100.0,
                    xf.scale[1] * 100.0,
                    xf.rotation_deg
                );
                let hud_pos = rot_pt + vec2(12.0, -8.0);
                let g = painter.layout_no_wrap(hud, FontId::monospace(10.0), Color32::WHITE);
                let bg_r = Rect::from_min_size(hud_pos, g.size() + vec2(8.0, 4.0));
                painter.rect_filled(
                    bg_r,
                    CornerRadius::same(2),
                    Color32::from_rgba_unmultiplied(18, 18, 22, 220),
                );
                painter.galley(bg_r.min + vec2(4.0, 2.0), g, Color32::WHITE);
            }
        }

        // 3. Animated Marching Ants selection outline
        if !self.selection_boundary_uv.is_empty() {
            let phase = (ctx.input(|i| i.time) * 6.0).floor() as usize;
            let clip_rect = img_rect.expand(2.0);
            for &uv in &self.selection_boundary_uv {
                let p = self.base_uv_to_screen(uv, img_rect);
                if !clip_rect.contains(p) {
                    continue;
                }
                let cell =
                    ((p.x * 0.25).floor() as isize + (p.y * 0.25).floor() as isize).unsigned_abs();
                let col = if (cell + phase) % 4 < 2 {
                    Color32::WHITE
                } else {
                    Color32::BLACK
                };
                painter.rect_filled(
                    Rect::from_center_size(p, vec2(2.0, 2.0)),
                    CornerRadius::ZERO,
                    col,
                );
            }
        }

        // 4. Active Marquee drag preview
        if let (Some(a), Some(b)) = (self.marquee_drag_start_uv, self.marquee_drag_current_uv) {
            let shift = ctx.input(|i| i.modifiers.shift);
            let alt = ctx.input(|i| i.modifiers.alt);
            let [x0, y0, x1, y1] = compute_marquee_rect_uv(a, b, shift, alt, self.base_dims());
            let stroke = Stroke::new(1.3, Color32::WHITE);
            let rotated_view =
                self.canvas_view_is_cropped() && self.doc.canvas.straighten_deg.abs() > 1e-4;
            if self.marquee_ellipse {
                if rotated_view {
                    let cx = 0.5 * (x0 + x1);
                    let cy = 0.5 * (y0 + y1);
                    let rx = 0.5 * (x1 - x0);
                    let ry = 0.5 * (y1 - y0);
                    let pts: Vec<Pos2> = (0..=48)
                        .map(|i| {
                            let ang = (i as f32 / 48.0) * std::f32::consts::TAU;
                            self.base_uv_to_screen(
                                [cx + rx * ang.cos(), cy + ry * ang.sin()],
                                img_rect,
                            )
                        })
                        .collect();
                    painter.add(Shape::line(pts, stroke));
                } else {
                    let r = Rect::from_min_max(
                        self.base_uv_to_screen([x0, y0], img_rect),
                        self.base_uv_to_screen([x1, y1], img_rect),
                    );
                    paint_ellipse_outline(painter, r, stroke);
                }
            } else if rotated_view {
                let pts = vec![
                    self.base_uv_to_screen([x0, y0], img_rect),
                    self.base_uv_to_screen([x1, y0], img_rect),
                    self.base_uv_to_screen([x1, y1], img_rect),
                    self.base_uv_to_screen([x0, y1], img_rect),
                    self.base_uv_to_screen([x0, y0], img_rect),
                ];
                painter.add(Shape::line(pts, stroke));
            } else {
                let r = Rect::from_min_max(
                    self.base_uv_to_screen([x0, y0], img_rect),
                    self.base_uv_to_screen([x1, y1], img_rect),
                );
                painter.rect_stroke(r, CornerRadius::ZERO, stroke, StrokeKind::Outside);
            }
        }

        // 5. Active freehand lasso path
        if self.active_lasso.len() >= 2 {
            let pts: Vec<Pos2> = self
                .active_lasso
                .iter()
                .map(|&uv| self.base_uv_to_screen(uv, img_rect))
                .collect();
            painter.add(Shape::line(pts, Stroke::new(1.5, Color32::WHITE)));
        }

        // 6. Active Polygonal Lasso vertices + rubber-band segment
        if !self.active_poly_lasso.is_empty() {
            let pts: Vec<Pos2> = self
                .active_poly_lasso
                .iter()
                .map(|&uv| self.base_uv_to_screen(uv, img_rect))
                .collect();
            if pts.len() >= 2 {
                painter.add(Shape::line(pts.clone(), Stroke::new(1.4, Color32::WHITE)));
            }
            if let (Some(&last), Some(hover)) = (pts.last(), response.hover_pos()) {
                painter.line_segment(
                    [last, hover],
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 170)),
                );
            }
            for (i, &p) in pts.iter().enumerate() {
                let r = if i == 0 && pts.len() >= 3 { 4.5 } else { 3.0 };
                painter.circle_filled(p, r, Color32::WHITE);
            }
        }

        // 7. Gradient drag vector preview
        if let (Some(a), Some(b)) = (self.gradient_drag_start_uv, self.gradient_drag_current_uv) {
            let pa = self.base_uv_to_screen(a, img_rect);
            let pb = self.base_uv_to_screen(b, img_rect);
            painter.line_segment([pa, pb], Stroke::new(1.5, Color32::from_rgb(245, 210, 80)));
            painter.circle_filled(pa, 4.0, Color32::WHITE);
            painter.circle_stroke(pb, 4.5, Stroke::new(1.5, Color32::from_rgb(245, 210, 80)));
        }

        // 8. Active Pen Bezier Path preview (sampled curve + anchors + tangent handles)
        if !self.active_pen_path.anchors.is_empty() {
            let poly = self.active_pen_path.sample_polyline(12);
            if poly.len() >= 2 {
                let pts: Vec<Pos2> = poly
                    .iter()
                    .map(|&uv| self.base_uv_to_screen(uv, img_rect))
                    .collect();
                painter.add(Shape::line(
                    pts,
                    Stroke::new(1.5, Color32::from_rgb(95, 215, 255)),
                ));
            }
            for anchor in &self.active_pen_path.anchors {
                let p = self.base_uv_to_screen(anchor.pos_uv, img_rect);
                let pin = self.base_uv_to_screen(anchor.in_handle_uv, img_rect);
                let pout = self.base_uv_to_screen(anchor.out_handle_uv, img_rect);
                let h_stroke = Stroke::new(1.0, Color32::from_rgb(240, 180, 70));
                if pin.distance(p) > 1.5 {
                    painter.line_segment([p, pin], h_stroke);
                    painter.circle_filled(pin, 3.0, Color32::from_rgb(240, 180, 70));
                }
                if pout.distance(p) > 1.5 {
                    painter.line_segment([p, pout], h_stroke);
                    painter.circle_filled(pout, 3.0, Color32::from_rgb(240, 180, 70));
                }
                let r = Rect::from_center_size(p, vec2(6.0, 6.0));
                painter.rect_filled(r, CornerRadius::ZERO, Color32::WHITE);
                painter.rect_stroke(
                    r,
                    CornerRadius::ZERO,
                    Stroke::new(1.0, Color32::from_rgb(40, 130, 220)),
                    StrokeKind::Outside,
                );
            }
            if !self.active_pen_path.closed
                && let (Some(last), Some(hover)) =
                    (self.active_pen_path.anchors.last(), response.hover_pos())
            {
                let lp = self.base_uv_to_screen(last.pos_uv, img_rect);
                painter.line_segment(
                    [lp, hover],
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(150, 220, 255, 160)),
                );
            }
        }

        // 9. Canvas Crop overlay with darkened surround + rule of thirds + 8 handles
        if self.active_tool == ComposeTool::Crop {
            let [x0, y0, x1, y1] = self.crop_draft_uv;
            let cr = Rect::from_min_max(
                Self::uv_to_screen([x0, y0], img_rect),
                Self::uv_to_screen([x1, y1], img_rect),
            );
            let shade = Color32::from_rgba_unmultiplied(0, 0, 0, 145);
            // 4 shaded bands around crop rect
            painter.rect_filled(
                Rect::from_min_max(img_rect.min, pos2(img_rect.right(), cr.top())),
                CornerRadius::ZERO,
                shade,
            );
            painter.rect_filled(
                Rect::from_min_max(pos2(img_rect.left(), cr.bottom()), img_rect.max),
                CornerRadius::ZERO,
                shade,
            );
            painter.rect_filled(
                Rect::from_min_max(
                    pos2(img_rect.left(), cr.top()),
                    pos2(cr.left(), cr.bottom()),
                ),
                CornerRadius::ZERO,
                shade,
            );
            painter.rect_filled(
                Rect::from_min_max(
                    pos2(cr.right(), cr.top()),
                    pos2(img_rect.right(), cr.bottom()),
                ),
                CornerRadius::ZERO,
                shade,
            );
            // Rule of thirds
            let third_s = Stroke::new(0.8, Color32::from_rgba_unmultiplied(255, 255, 255, 110));
            for k in 1..=2 {
                let t = k as f32 / 3.0;
                let gx = cr.left() + cr.width() * t;
                let gy = cr.top() + cr.height() * t;
                painter.line_segment([pos2(gx, cr.top()), pos2(gx, cr.bottom())], third_s);
                painter.line_segment([pos2(cr.left(), gy), pos2(cr.right(), gy)], third_s);
            }
            painter.rect_stroke(
                cr,
                CornerRadius::ZERO,
                Stroke::new(1.5, Color32::WHITE),
                StrokeKind::Outside,
            );
            for p in [
                cr.left_top(),
                cr.right_top(),
                cr.right_bottom(),
                cr.left_bottom(),
                pos2(cr.center().x, cr.top()),
                pos2(cr.center().x, cr.bottom()),
                pos2(cr.left(), cr.center().y),
                pos2(cr.right(), cr.center().y),
            ] {
                painter.rect_filled(
                    Rect::from_center_size(p, vec2(7.0, 7.0)),
                    CornerRadius::ZERO,
                    Color32::WHITE,
                );
            }
        }

        // 10. Pending patch lasso & drag arrow
        if self.patch_lasso_uv.len() >= 2 {
            let mut pts: Vec<Pos2> = self
                .patch_lasso_uv
                .iter()
                .map(|&uv| self.base_uv_to_screen(uv, img_rect))
                .collect();
            if pts.len() >= 3 {
                pts.push(pts[0]);
            }
            painter.add(Shape::line(
                pts,
                Stroke::new(1.5, Color32::from_rgb(245, 190, 65)),
            ));
            if let (Some(a), Some(b)) = (self.patch_drag_start_uv, self.patch_drag_current_uv) {
                painter.line_segment(
                    [
                        self.base_uv_to_screen(a, img_rect),
                        self.base_uv_to_screen(b, img_rect),
                    ],
                    Stroke::new(1.5, Color32::from_rgb(90, 220, 150)),
                );
            }
        }

        // 11. Shape creation drag preview (exact Rectangle, Ellipse, and diagonal Line)
        if let (Some(a), Some(b)) = (self.shape_drag_start_uv, self.shape_drag_current_uv) {
            let stroke = Stroke::new(1.5, Color32::from_rgb(130, 195, 255));
            if self.shape_kind_idx == 2 {
                painter.line_segment(
                    [
                        self.base_uv_to_screen(a, img_rect),
                        self.base_uv_to_screen(b, img_rect),
                    ],
                    stroke,
                );
            } else {
                let shift = ctx.input(|i| i.modifiers.shift);
                let alt = ctx.input(|i| i.modifiers.alt);
                let [x0, y0, x1, y1] = compute_marquee_rect_uv(a, b, shift, alt, self.base_dims());
                let r = Rect::from_min_max(
                    self.base_uv_to_screen([x0, y0], img_rect),
                    self.base_uv_to_screen([x1, y1], img_rect),
                );
                if self.shape_kind_idx == 1 {
                    paint_ellipse_outline(painter, r, stroke);
                } else {
                    painter.rect_stroke(r, CornerRadius::ZERO, stroke, StrokeKind::Outside);
                }
            }
        }

        // 12. Clone / Heal source crosshair
        if matches!(
            self.active_tool,
            ComposeTool::CloneStamp | ComposeTool::HealBrush
        ) && let Some(src_uv) = self.clone_source_uv
        {
            let p = self.base_uv_to_screen(src_uv, img_rect);
            let s = Stroke::new(1.3, Color32::from_rgb(90, 220, 150));
            painter.circle_stroke(p, 7.0, s);
            painter.line_segment([p - vec2(10.0, 0.0), p + vec2(10.0, 0.0)], s);
            painter.line_segment([p - vec2(0.0, 10.0), p + vec2(0.0, 10.0)], s);
        }

        // 13. Active brush / liquify cursor ring
        if let Some(hover_pos) = response.hover_pos()
            && img_rect.contains(hover_pos)
        {
            let ring_radius_uv = match self.active_tool {
                ComposeTool::Liquify => Some(self.liquify_radius_uv),
                ComposeTool::PaintBrush
                | ComposeTool::Eraser
                | ComposeTool::CloneStamp
                | ComposeTool::HealBrush
                | ComposeTool::DodgeBurn => Some(self.brush_radius_uv),
                _ => None,
            };
            if let Some(r_uv) = ring_radius_uv {
                let crop_zoom = if self.canvas_view_is_cropped()
                    && let Some([a, b, c, d]) = self.doc.canvas.crop_uv
                {
                    let span = (c - a).abs().min((d - b).abs()).max(0.02);
                    1.0 / span
                } else {
                    1.0
                };
                let r_px = (r_uv * crop_zoom * img_rect.width().min(img_rect.height())).max(3.0);
                painter.circle_stroke(
                    hover_pos,
                    r_px,
                    Stroke::new(1.2, Color32::from_rgba_unmultiplied(245, 245, 245, 210)),
                );
                painter.circle_stroke(
                    hover_pos,
                    (r_px - 1.2).max(1.0),
                    Stroke::new(0.8, Color32::from_rgba_unmultiplied(20, 20, 20, 170)),
                );
            }
        }
    }
}

// ============================================================================
// Layer Construction, Transform Handles & Thumbnail Helpers
// ============================================================================

fn make_layer(id: String, name: String, kind: ComposeLayerKind) -> ComposeLayer {
    ComposeLayer {
        id,
        name,
        visible: true,
        locked: false,
        blend_mode: BlendMode::Normal,
        opacity: 1.0,
        fill_opacity: 1.0,
        clip_to_below: false,
        transform: LayerTransform::default(),
        mask: None,
        mask_linked: true,
        filters: Vec::new(),
        effects: LayerEffects::default(),
        blend_if: BlendIfSettings::default(),
        parent_group_id: None,
        liquify: None,
        generative_fill: None,
        kind,
    }
}

impl ComposeWorkspaceState {
    /// Applies detected host hardware specs to tune default Generative Fill variations/steps
    /// and populate the auto-selection tooltip.
    pub fn apply_host_hardware_profile(&mut self, spec: &HostHardwareSpec) {
        let profile = spec.generative_fill_profile();
        self.gen_fill_variations = profile.default_variations;
        self.gen_fill_steps = profile.default_steps;
        self.gen_fill_host_recommended = profile.recommended_model;
        self.gen_fill_host_summary = profile.summary;
    }

    fn is_gen_fill_model_installed(&self, id: GenerativeFillModelId) -> bool {
        match id {
            GenerativeFillModelId::OnnxRealisticVisionV51 => self.gen_fill_installed[0],
            GenerativeFillModelId::SdCppFlux1FillQ4 => self.gen_fill_installed[1],
        }
    }

    /// Resolves the effective model for `self.gen_fill_model`:
    /// - Explicit selection returns that model directly.
    /// - `Auto` (`None`) picks the host-recommended model if installed, else whichever pack is
    ///   installed, else defaults to ONNX (Option A) for initial opt-in download.
    fn effective_gen_fill_model(&self) -> GenerativeFillModelId {
        if let Some(explicit) = self.gen_fill_model {
            return explicit;
        }
        if self.is_gen_fill_model_installed(self.gen_fill_host_recommended) {
            return self.gen_fill_host_recommended;
        }
        for id in GenerativeFillModelId::ALL {
            if self.is_gen_fill_model_installed(id) {
                return id;
            }
        }
        GenerativeFillModelId::OnnxRealisticVisionV51
    }

    fn render_generative_fill_bar(&mut self, ui: &mut Ui, out: &mut ComposeViewOutput) {
        ui.spacing_mut().item_spacing.x = 5.0;
        ui.horizontal_centered(|ui| {
            ui.label(
                RichText::new(tr("Gen Fill"))
                    .strong()
                    .size(10.5)
                    .color(Color32::WHITE),
            );

            let prompt_w = (ui.available_width() - 485.0).clamp(140.0, 360.0);
            let prompt_resp = ui.add_enabled(
                !self.gen_fill_running,
                egui::TextEdit::singleline(&mut self.gen_fill_prompt)
                    .desired_width(prompt_w)
                    .hint_text(tr("Describe fill (or leave empty to remove)...")),
            );
            let enter_pressed = prompt_resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));

            let effective_model = self.effective_gen_fill_model();
            let sel_label = match self.gen_fill_model {
                None => match effective_model {
                    GenerativeFillModelId::SdCppFlux1FillQ4 => tr("Auto (FLUX HQ)"),
                    GenerativeFillModelId::OnnxRealisticVisionV51 => tr("Auto (ONNX)"),
                },
                Some(GenerativeFillModelId::OnnxRealisticVisionV51) => {
                    if self.gen_fill_installed[0] {
                        tr("ONNX (Ready)")
                    } else {
                        tr("ONNX (Default)")
                    }
                }
                Some(GenerativeFillModelId::SdCppFlux1FillQ4) => {
                    if self.gen_fill_installed[1] {
                        tr("FLUX HQ (Ready)")
                    } else {
                        tr("FLUX HQ (Opt)")
                    }
                }
            };
            ui.add_enabled_ui(!self.gen_fill_running, |ui| {
                let combo = egui::ComboBox::from_id_salt("rawr_compose_genfill_model")
                    .selected_text(sel_label)
                    .width(120.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut self.gen_fill_model,
                            None,
                            tr("Auto (Match Host GPU)"),
                        );
                        for id in GenerativeFillModelId::ALL {
                            let inst = self.is_gen_fill_model_installed(id);
                            let status = if inst { "Ready" } else { "Download" };
                            let rec = if id == self.gen_fill_host_recommended {
                                " · Recommended"
                            } else {
                                ""
                            };
                            let text = format!("{} [{}{}]", id.label(), status, rec);
                            ui.selectable_value(&mut self.gen_fill_model, Some(id), text);
                        }
                    });
                if !self.gen_fill_host_summary.is_empty() {
                    combo.response.on_hover_text(&self.gen_fill_host_summary);
                }
            });

            // Variations count (1..=4) & Steps
            ui.add_enabled_ui(!self.gen_fill_running, |ui| {
                ui.label(
                    RichText::new(tr("Vars"))
                        .size(10.0)
                        .color(theme::TEXT_MUTED),
                );
                ui.add(
                    egui::DragValue::new(&mut self.gen_fill_variations)
                        .range(1..=4)
                        .speed(0.1),
                );
                ui.label(
                    RichText::new(tr("Steps"))
                        .size(10.0)
                        .color(theme::TEXT_MUTED),
                );
                ui.add(
                    egui::DragValue::new(&mut self.gen_fill_steps)
                        .range(4..=40)
                        .speed(0.2),
                );
            });

            let selected_installed = self.is_gen_fill_model_installed(effective_model);
            let prompt_empty = self.gen_fill_prompt.trim().is_empty();

            if self.gen_fill_running {
                let prog = self.gen_fill_progress.as_deref().unwrap_or("Generating...");
                ui.label(
                    RichText::new(prog)
                        .size(10.0)
                        .color(Color32::from_rgb(199, 210, 254)),
                );
                if ui.small_button(tr("Cancel")).clicked() {
                    out.cancel_generative_fill = true;
                }
            } else if let Some(dl_text) = &self.gen_fill_downloading {
                ui.label(
                    RichText::new(dl_text)
                        .size(10.0)
                        .color(Color32::from_rgb(134, 239, 172)),
                );
            } else if !selected_installed && !prompt_empty {
                let dl_lbl = match effective_model {
                    GenerativeFillModelId::OnnxRealisticVisionV51 => tr("Download ONNX (~2 GB)"),
                    GenerativeFillModelId::SdCppFlux1FillQ4 => tr("Download FLUX HQ (~9.8 GB)"),
                };
                let dl_btn =
                    egui::Button::new(RichText::new(dl_lbl).size(10.0).color(Color32::WHITE))
                        .fill(theme::ACCENT_INDIGO)
                        .small();
                if ui
                    .add(dl_btn)
                    .on_hover_text(tr(
                        "Download optional local Generative Fill pack into RAWr's AI Models folder",
                    ))
                    .clicked()
                {
                    out.download_generative_fill_model = Some(effective_model);
                }
            } else {
                let gen_btn = egui::Button::new(
                    RichText::new(if prompt_empty {
                        tr("Remove")
                    } else {
                        tr("Generate")
                    })
                    .size(10.0)
                    .color(Color32::WHITE),
                )
                .fill(theme::ACCENT_INDIGO)
                .small();
                if ui.add(gen_btn).clicked() || enter_pressed {
                    out.request_generative_fill = Some(ComposeGenerativeFillRequest {
                        prompt: self.gen_fill_prompt.clone(),
                        negative_prompt: self.gen_fill_negative_prompt.clone(),
                        model_id: effective_model,
                        auto_select_model: self.gen_fill_model.is_none(),
                        num_variations: self.gen_fill_variations.clamp(1, 4),
                        steps: self.gen_fill_steps.clamp(4, 50),
                        guidance_scale: self.gen_fill_guidance,
                        seed: self.gen_fill_seed,
                    });
                }
            }

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .add_enabled(!self.gen_fill_running, egui::Button::new("x").small())
                    .on_hover_text(tr("Close Generative Fill bar"))
                    .clicked()
                {
                    self.gen_fill_bar_open = false;
                }
            });
        });
    }
}

#[cfg(test)]
fn transform_screen_corners(xf: &LayerTransform, img_rect: Rect) -> [Pos2; 4] {
    [
        ComposeWorkspaceState::uv_to_screen(xf.forward_map_uv([0.0, 0.0]), img_rect),
        ComposeWorkspaceState::uv_to_screen(xf.forward_map_uv([1.0, 0.0]), img_rect),
        ComposeWorkspaceState::uv_to_screen(xf.forward_map_uv([1.0, 1.0]), img_rect),
        ComposeWorkspaceState::uv_to_screen(xf.forward_map_uv([0.0, 1.0]), img_rect),
    ]
}

fn transform_screen_edges(c: &[Pos2; 4]) -> [Pos2; 4] {
    [
        pos2(0.5 * (c[0].x + c[1].x), 0.5 * (c[0].y + c[1].y)),
        pos2(0.5 * (c[1].x + c[2].x), 0.5 * (c[1].y + c[2].y)),
        pos2(0.5 * (c[2].x + c[3].x), 0.5 * (c[2].y + c[3].y)),
        pos2(0.5 * (c[3].x + c[0].x), 0.5 * (c[3].y + c[0].y)),
    ]
}

fn transform_rotate_handle_pos(c: &[Pos2; 4]) -> Pos2 {
    let top_mid = pos2(0.5 * (c[0].x + c[1].x), 0.5 * (c[0].y + c[1].y));
    let center = pos2(
        0.25 * (c[0].x + c[1].x + c[2].x + c[3].x),
        0.25 * (c[0].y + c[1].y + c[2].y + c[3].y),
    );
    let v = top_mid - center;
    let len = v.length();
    let dir = if len > 1e-3 { v / len } else { vec2(0.0, -1.0) };
    top_mid + dir * 20.0
}

#[cfg(test)]
fn hit_test_transform_handle(
    xf: &LayerTransform,
    pointer_pos: Pos2,
    img_rect: Rect,
) -> TransformDragHandle {
    let corners = transform_screen_corners(xf, img_rect);
    hit_test_transform_handle_corners(&corners, pointer_pos)
}

fn hit_test_transform_handle_corners(
    corners: &[Pos2; 4],
    pointer_pos: Pos2,
) -> TransformDragHandle {
    let edges = transform_screen_edges(corners);
    let rot_pt = transform_rotate_handle_pos(corners);
    let r = 10.0;

    if pointer_pos.distance(rot_pt) <= r {
        return TransformDragHandle::Rotate;
    }
    let corner_handles = [
        TransformDragHandle::CornerTL,
        TransformDragHandle::CornerTR,
        TransformDragHandle::CornerBR,
        TransformDragHandle::CornerBL,
    ];
    for (pt, h) in corners.iter().zip(corner_handles) {
        if pointer_pos.distance(*pt) <= r {
            return h;
        }
    }
    let edge_handles = [
        TransformDragHandle::EdgeTop,
        TransformDragHandle::EdgeRight,
        TransformDragHandle::EdgeBottom,
        TransformDragHandle::EdgeLeft,
    ];
    for (pt, h) in edges.iter().zip(edge_handles) {
        if pointer_pos.distance(*pt) <= r {
            return h;
        }
    }
    TransformDragHandle::Move
}

fn apply_scale_handle_drag(
    start: &LayerTransform,
    handle: TransformDragHandle,
    pointer_uv: [f32; 2],
    lock_aspect: bool,
    from_center: bool,
    out: &mut LayerTransform,
) {
    let rad = start.rotation_deg.to_radians();
    let cos_r = rad.cos();
    let sin_r = rad.sin();
    // Unrotate a canvas delta into layer-aligned axis space.
    let to_local_axes =
        |dx: f32, dy: f32| -> (f32, f32) { (dx * cos_r + dy * sin_r, -dx * sin_r + dy * cos_r) };

    let (anchor_src, affect_x, affect_y, sign_x, sign_y) = match handle {
        TransformDragHandle::CornerTL => ([1.0_f32, 1.0_f32], true, true, -1.0_f32, -1.0_f32),
        TransformDragHandle::CornerTR => ([0.0, 1.0], true, true, 1.0, -1.0),
        TransformDragHandle::CornerBR => ([0.0, 0.0], true, true, 1.0, 1.0),
        TransformDragHandle::CornerBL => ([1.0, 0.0], true, true, -1.0, 1.0),
        TransformDragHandle::EdgeTop => ([0.5, 1.0], false, true, 0.0, -1.0),
        TransformDragHandle::EdgeRight => ([0.0, 0.5], true, false, 1.0, 0.0),
        TransformDragHandle::EdgeBottom => ([0.5, 0.0], false, true, 0.0, 1.0),
        TransformDragHandle::EdgeLeft => ([1.0, 0.5], true, false, -1.0, 0.0),
        TransformDragHandle::Move | TransformDragHandle::Rotate => return,
    };

    let mut new_sx = start.scale[0];
    let mut new_sy = start.scale[1];

    if from_center {
        let center_uv = start.forward_map_uv([0.5, 0.5]);
        let (lx, ly) = to_local_axes(pointer_uv[0] - center_uv[0], pointer_uv[1] - center_uv[1]);
        if affect_x {
            new_sx = (2.0 * lx * sign_x).abs().clamp(0.05, 6.0);
        }
        if affect_y {
            new_sy = (2.0 * ly * sign_y).abs().clamp(0.05, 6.0);
        }
    } else {
        let anchor_canvas = start.forward_map_uv(anchor_src);
        let (lx, ly) = to_local_axes(
            pointer_uv[0] - anchor_canvas[0],
            pointer_uv[1] - anchor_canvas[1],
        );
        if affect_x {
            new_sx = (lx * sign_x).abs().clamp(0.05, 6.0);
        }
        if affect_y {
            new_sy = (ly * sign_y).abs().clamp(0.05, 6.0);
        }
    }

    if lock_aspect && affect_x && affect_y {
        let rx = new_sx / start.scale[0].abs().max(1e-3);
        let ry = new_sy / start.scale[1].abs().max(1e-3);
        let r = if (rx - 1.0).abs() >= (ry - 1.0).abs() {
            rx
        } else {
            ry
        };
        new_sx = (start.scale[0].abs() * r).clamp(0.05, 6.0);
        new_sy = (start.scale[1].abs() * r).clamp(0.05, 6.0);
    }

    out.scale = [new_sx, new_sy];

    if !from_center {
        // Re-pin opposite anchor so scaling happens cleanly from the opposite corner/edge.
        let anchor_before = start.forward_map_uv(anchor_src);
        let anchor_after = out.forward_map_uv(anchor_src);
        out.offset_uv[0] += anchor_before[0] - anchor_after[0];
        out.offset_uv[1] += anchor_before[1] - anchor_after[1];
    }
}

fn compute_marquee_rect_uv(
    a: [f32; 2],
    b: [f32; 2],
    constrain_square: bool,
    from_center: bool,
    dims: (u32, u32),
) -> [f32; 4] {
    let aspect = dims.0.max(1) as f32 / dims.1.max(1) as f32;
    let mut dx = b[0] - a[0];
    let mut dy = b[1] - a[1];
    if constrain_square {
        // Equal pixel width and height: |dx| * w == |dy| * h => |dx| * aspect == |dy|
        let side_h = (dx.abs() * aspect).max(dy.abs());
        dx = (side_h / aspect).copysign(if dx == 0.0 { 1.0 } else { dx });
        dy = side_h.copysign(if dy == 0.0 { 1.0 } else { dy });
    }
    let (x0, y0, x1, y1) = if from_center {
        (a[0] - dx, a[1] - dy, a[0] + dx, a[1] + dy)
    } else {
        (a[0], a[1], a[0] + dx, a[1] + dy)
    };
    [
        x0.min(x1).clamp(0.0, 1.0),
        y0.min(y1).clamp(0.0, 1.0),
        x0.max(x1).clamp(0.0, 1.0),
        y0.max(y1).clamp(0.0, 1.0),
    ]
}

fn paint_ellipse_outline(painter: &egui::Painter, rect: Rect, stroke: Stroke) {
    let c = rect.center();
    let rx = rect.width() * 0.5;
    let ry = rect.height() * 0.5;
    let steps = 48usize;
    let mut pts = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let th = (i as f32 / steps as f32) * std::f32::consts::TAU;
        pts.push(pos2(c.x + rx * th.cos(), c.y + ry * th.sin()));
    }
    painter.add(Shape::line(pts, stroke));
}

fn nice_ruler_step(min_step_px: f32) -> f32 {
    for step in [10.0, 25.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0] {
        if step >= min_step_px {
            return step;
        }
    }
    5000.0
}

fn paint_layer_thumbnail(
    painter: &egui::Painter,
    rect: Rect,
    kind: &ComposeLayerKind,
    raster_tex: Option<egui::TextureId>,
) {
    paint_checkerboard(painter, rect, 6.0);
    if let Some(tid) = raster_tex {
        painter.image(tid, rect, UV_FULL, Color32::WHITE);
    } else {
        match kind {
            ComposeLayerKind::SolidFill { color_rgba } => {
                painter.rect_filled(
                    rect,
                    CornerRadius::ZERO,
                    Color32::from_rgba_unmultiplied(
                        f32_to_u8(color_rgba[0]),
                        f32_to_u8(color_rgba[1]),
                        f32_to_u8(color_rgba[2]),
                        f32_to_u8(color_rgba[3]),
                    ),
                );
            }
            ComposeLayerKind::GradientFill {
                start_rgba,
                end_rgba,
                ..
            } => {
                let top_r = Rect::from_min_max(rect.min, pos2(rect.right(), rect.center().y));
                let bot_r = Rect::from_min_max(pos2(rect.left(), rect.center().y), rect.max);
                painter.rect_filled(
                    top_r,
                    CornerRadius::ZERO,
                    Color32::from_rgba_unmultiplied(
                        f32_to_u8(start_rgba[0]),
                        f32_to_u8(start_rgba[1]),
                        f32_to_u8(start_rgba[2]),
                        255,
                    ),
                );
                painter.rect_filled(
                    bot_r,
                    CornerRadius::ZERO,
                    Color32::from_rgba_unmultiplied(
                        f32_to_u8(end_rgba[0]),
                        f32_to_u8(end_rgba[1]),
                        f32_to_u8(end_rgba[2]),
                        255,
                    ),
                );
            }
            ComposeLayerKind::Adjustment(_) => {
                painter.rect_filled(rect, CornerRadius::ZERO, Color32::from_rgb(55, 62, 78));
                painter.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    "A",
                    FontId::monospace(11.0),
                    Color32::from_rgb(190, 215, 255),
                );
            }
            ComposeLayerKind::Text(spec) => {
                painter.rect_filled(rect, CornerRadius::ZERO, Color32::from_rgb(36, 36, 40));
                painter.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    "T",
                    FontId::proportional(13.0),
                    Color32::from_rgb(
                        f32_to_u8(spec.color_rgba[0]),
                        f32_to_u8(spec.color_rgba[1]),
                        f32_to_u8(spec.color_rgba[2]),
                    ),
                );
            }
            ComposeLayerKind::Shape {
                fill_rgba,
                stroke_rgba,
                ..
            } => {
                let inner = rect.shrink(4.0);
                painter.rect_filled(
                    inner,
                    CornerRadius::same(2),
                    Color32::from_rgba_unmultiplied(
                        f32_to_u8(fill_rgba[0]),
                        f32_to_u8(fill_rgba[1]),
                        f32_to_u8(fill_rgba[2]),
                        f32_to_u8(fill_rgba[3].max(0.4)),
                    ),
                );
                painter.rect_stroke(
                    inner,
                    CornerRadius::same(2),
                    Stroke::new(
                        1.2,
                        Color32::from_rgb(
                            f32_to_u8(stroke_rgba[0]),
                            f32_to_u8(stroke_rgba[1]),
                            f32_to_u8(stroke_rgba[2]),
                        ),
                    ),
                    StrokeKind::Outside,
                );
            }
            ComposeLayerKind::SkyReplacement(_) => {
                painter.rect_filled(rect, CornerRadius::ZERO, Color32::from_rgb(65, 110, 175));
                painter.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    "S",
                    FontId::monospace(10.0),
                    Color32::from_rgb(255, 225, 160),
                );
            }
            ComposeLayerKind::ImageFile { .. } => {
                painter.rect_filled(rect, CornerRadius::ZERO, Color32::from_rgb(58, 72, 62));
                painter.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    "I",
                    FontId::monospace(10.0),
                    Color32::WHITE,
                );
            }
            _ => {}
        }
    }
    painter.rect_stroke(
        rect,
        CornerRadius::ZERO,
        Stroke::new(1.0, theme::BORDER_HAIRLINE),
        StrokeKind::Outside,
    );
}

// ============================================================================
// Inspector Sub-Editors & Pure Helper Functions
// ============================================================================

fn section_header(ui: &mut Ui, title: &str, open: &mut bool) -> bool {
    let desired = vec2(ui.available_width(), 20.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    if resp.clicked() {
        *open = !*open;
    }
    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let bg = if resp.hovered() {
            theme::BG_CONTROL
        } else {
            theme::BG_SECTION_HEADER
        };
        painter.rect_filled(rect, CornerRadius::same(2), bg);
        widgets::paint_disclosure_triangle(
            painter,
            pos2(rect.left() + 9.0, rect.center().y),
            7.0,
            *open,
            theme::TEXT_MUTED,
        );
        painter.text(
            pos2(rect.left() + 18.0, rect.center().y),
            Align2::LEFT_CENTER,
            title,
            FontId::proportional(11.0),
            theme::TEXT_PRIMARY,
        );
    }
    *open
}

fn layer_kind_tag(kind: &ComposeLayerKind) -> &'static str {
    match kind {
        ComposeLayerKind::SmartRawBase => "RAW",
        ComposeLayerKind::ImageFile { .. } => "IMG",
        ComposeLayerKind::PixelLayer { .. } => "PIX",
        ComposeLayerKind::SolidFill { .. } => "FIL",
        ComposeLayerKind::GradientFill { .. } => "GRD",
        ComposeLayerKind::Adjustment(_) => "ADJ",
        ComposeLayerKind::Text(_) => "TXT",
        ComposeLayerKind::Shape { .. } => "SHP",
        ComposeLayerKind::SkyReplacement(_) => "SKY",
        ComposeLayerKind::Group { .. } => "GRP",
    }
}

#[allow(clippy::too_many_arguments)]
fn render_adjustment_editor(
    ui: &mut Ui,
    adj: &mut ComposeAdjustment,
    layer_id: &str,
    cb_zone: &mut usize,
    curves_channel: &mut usize,
    curves_drag_idx: &mut Option<usize>,
    cm_tab: &mut usize,
    out: &mut ComposeViewOutput,
) -> (bool, bool) {
    let mut changed = false;
    let mut committed = false;

    match adj {
        ComposeAdjustment::BrightnessContrast {
            brightness,
            contrast,
        } => {
            let r = widgets::darkroom_slider(
                ui,
                tr("Bright"),
                brightness,
                -1.0..=1.0,
                0.0,
                2,
                "",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
            let r = widgets::darkroom_slider(
                ui,
                tr("Contrast"),
                contrast,
                -1.0..=1.5,
                0.0,
                2,
                "",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
        }
        ComposeAdjustment::HueSaturation {
            hue_deg,
            saturation,
            lightness,
        } => {
            let r = widgets::darkroom_slider(
                ui,
                tr("Hue"),
                hue_deg,
                -180.0..=180.0,
                0.0,
                0,
                "d",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
            let r = widgets::darkroom_slider(
                ui,
                tr("Sat"),
                saturation,
                -1.0..=1.5,
                0.0,
                2,
                "",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
            let r = widgets::darkroom_slider(
                ui,
                tr("Light"),
                lightness,
                -1.0..=1.0,
                0.0,
                2,
                "",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
        }
        ComposeAdjustment::ColorBalance {
            shadows_rgb,
            midtones_rgb,
            highlights_rgb,
        } => {
            ui.horizontal(|ui| {
                for (i, lbl) in [
                    (0, tr("Shadows")),
                    (1, tr("Midtones")),
                    (2, tr("Highlights")),
                ] {
                    ui.selectable_value(cb_zone, i, lbl);
                }
            });
            let target = match *cb_zone {
                0 => shadows_rgb,
                2 => highlights_rgb,
                _ => midtones_rgb,
            };
            let r = widgets::darkroom_slider(
                ui,
                tr("Cyan/Red"),
                &mut target[0],
                -1.0..=1.0,
                0.0,
                2,
                "",
                TrackStyle::Gradient(
                    Color32::from_rgb(60, 190, 210),
                    Color32::from_rgb(220, 75, 75),
                ),
            );
            changed |= r.changed;
            committed |= r.committed;
            let r = widgets::darkroom_slider(
                ui,
                tr("Mag/Grn"),
                &mut target[1],
                -1.0..=1.0,
                0.0,
                2,
                "",
                TrackStyle::Gradient(
                    Color32::from_rgb(200, 70, 190),
                    Color32::from_rgb(75, 200, 95),
                ),
            );
            changed |= r.changed;
            committed |= r.committed;
            let r = widgets::darkroom_slider(
                ui,
                tr("Yel/Blu"),
                &mut target[2],
                -1.0..=1.0,
                0.0,
                2,
                "",
                TrackStyle::Gradient(
                    Color32::from_rgb(215, 200, 60),
                    Color32::from_rgb(70, 125, 225),
                ),
            );
            changed |= r.changed;
            committed |= r.committed;
        }
        ComposeAdjustment::Levels {
            black_in,
            gamma,
            white_in,
            black_out,
            white_out,
        } => {
            for (lbl, v, range, def) in [
                (tr("Black In"), black_in, 0.0..=0.95, 0.0),
                (tr("Gamma"), gamma, 0.2..=4.0, 1.0),
                (tr("White In"), white_in, 0.05..=1.0, 1.0),
                (tr("Black Out"), black_out, 0.0..=0.95, 0.0),
                (tr("White Out"), white_out, 0.05..=1.0, 1.0),
            ] {
                let r =
                    widgets::darkroom_slider(ui, lbl, v, range, def, 2, "", TrackStyle::Neutral);
                changed |= r.changed;
                committed |= r.committed;
            }
        }
        ComposeAdjustment::BlackAndWhite {
            weights_rgb,
            tint_rgb,
            tint_amount,
        } => {
            let [wr, wg, wb] = weights_rgb;
            for (lbl, v, def) in [
                (tr("Red"), wr, 0.299),
                (tr("Green"), wg, 0.587),
                (tr("Blue"), wb, 0.114),
            ] {
                let r = widgets::darkroom_slider(
                    ui,
                    lbl,
                    v,
                    -0.5..=1.5,
                    def,
                    2,
                    "",
                    TrackStyle::Neutral,
                );
                changed |= r.changed;
                committed |= r.committed;
            }
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(tr("Color"))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                changed |= ui.color_edit_button_rgb(tint_rgb).changed();
            });
            let r = widgets::darkroom_slider(
                ui,
                tr("Amount"),
                tint_amount,
                0.0..=1.0,
                0.0,
                2,
                "",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
        }
        ComposeAdjustment::Invert => {
            ui.label(
                RichText::new(tr("Inverts RGB channels of composited layers below."))
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            );
        }
        ComposeAdjustment::Curves {
            rgb,
            red,
            green,
            blue,
        } => {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                for (i, lbl) in [(0, "RGB"), (1, "R"), (2, "G"), (3, "B")] {
                    if ui.selectable_value(curves_channel, i, lbl).clicked() {
                        *curves_drag_idx = None;
                    }
                }
            });
            let (pts, curve_col) = match *curves_channel {
                1 => (red, Color32::from_rgb(235, 85, 85)),
                2 => (green, Color32::from_rgb(85, 220, 105)),
                3 => (blue, Color32::from_rgb(90, 150, 245)),
                _ => (rgb, Color32::WHITE),
            };
            if pts.len() < 2 {
                *pts = vec![[0.0, 0.0], [1.0, 1.0]];
            }

            // Interactive 2D Curves spline canvas
            let side = ui.available_width().min(220.0);
            let (rect, resp) =
                ui.allocate_exact_size(vec2(side, side * 0.72), Sense::click_and_drag());
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, CornerRadius::same(2), Color32::from_rgb(24, 24, 26));
            painter.rect_stroke(
                rect,
                CornerRadius::same(2),
                Stroke::new(1.0, theme::BORDER_HAIRLINE),
                StrokeKind::Outside,
            );
            // 4x4 grid + diagonal
            let grid_s = Stroke::new(0.7, Color32::from_rgb(46, 46, 50));
            for k in 1..4 {
                let f = k as f32 / 4.0;
                let gx = rect.left() + f * rect.width();
                let gy = rect.top() + f * rect.height();
                painter.line_segment([pos2(gx, rect.top()), pos2(gx, rect.bottom())], grid_s);
                painter.line_segment([pos2(rect.left(), gy), pos2(rect.right(), gy)], grid_s);
            }
            painter.line_segment(
                [rect.left_bottom(), rect.right_top()],
                Stroke::new(0.8, Color32::from_rgb(65, 65, 70)),
            );

            let pt_to_scr = |p: [f32; 2]| -> Pos2 {
                pos2(
                    rect.left() + p[0].clamp(0.0, 1.0) * rect.width(),
                    rect.bottom() - p[1].clamp(0.0, 1.0) * rect.height(),
                )
            };
            let scr_to_pt = |pos: Pos2| -> [f32; 2] {
                [
                    ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0),
                    ((rect.bottom() - pos.y) / rect.height().max(1.0)).clamp(0.0, 1.0),
                ]
            };

            // Mouse interactions: left-click/drag adds or moves control point; right-click removes interior point
            if resp.secondary_clicked()
                && let Some(pos) = resp.interact_pointer_pos()
                && pts.len() > 2
            {
                let mut best: Option<(usize, f32)> = None;
                for (i, &p) in pts.iter().enumerate() {
                    if i == 0 || i + 1 == pts.len() {
                        continue;
                    }
                    let d = pt_to_scr(p).distance(pos);
                    if d <= 12.0 && best.is_none_or(|(_, bd)| d < bd) {
                        best = Some((i, d));
                    }
                }
                if let Some((rm_i, _)) = best {
                    pts.remove(rm_i);
                    changed = true;
                    committed = true;
                }
            }
            if (resp.drag_started_by(egui::PointerButton::Primary)
                || resp.clicked_by(egui::PointerButton::Primary))
                && let Some(pos) = resp.interact_pointer_pos()
            {
                let mut hit = None;
                for (i, &p) in pts.iter().enumerate() {
                    if pt_to_scr(p).distance(pos) <= 10.0 {
                        hit = Some(i);
                        break;
                    }
                }
                if let Some(hi) = hit {
                    *curves_drag_idx = Some(hi);
                } else {
                    let np = scr_to_pt(pos);
                    pts.push(np);
                    pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
                    *curves_drag_idx = pts.iter().position(|p| (p[0] - np[0]).abs() < 1e-5);
                    changed = true;
                }
            }
            if resp.dragged_by(egui::PointerButton::Primary)
                && let (Some(di), Some(pos)) = (*curves_drag_idx, resp.interact_pointer_pos())
                && di < pts.len()
            {
                let mut np = scr_to_pt(pos);
                let last_i = pts.len() - 1;
                if di == 0 {
                    np[0] = np[0].min((pts[1][0] - 0.02).max(0.0));
                } else if di == last_i {
                    np[0] = np[0].max((pts[last_i - 1][0] + 0.02).min(1.0));
                } else {
                    np[0] = np[0].clamp(pts[di - 1][0] + 0.02, pts[di + 1][0] - 0.02);
                }
                pts[di] = np;
                changed = true;
            }
            if resp.drag_stopped_by(egui::PointerButton::Primary) {
                *curves_drag_idx = None;
                committed = true;
            }

            // Sample spline and paint curve + handles
            let mut curve_pts = Vec::with_capacity(65);
            for s in 0..=64 {
                let x = s as f32 / 64.0;
                let y = evaluate_curve_points(pts, x);
                curve_pts.push(pt_to_scr([x, y]));
            }
            painter.add(Shape::line(curve_pts, Stroke::new(1.6, curve_col)));
            for &p in pts.iter() {
                let sp = pt_to_scr(p);
                painter.circle_filled(sp, 3.5, curve_col);
                painter.circle_stroke(sp, 3.5, Stroke::new(1.0, Color32::BLACK));
            }

            // Curve presets
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                if ui.small_button(tr("Linear")).clicked() {
                    *pts = vec![[0.0, 0.0], [1.0, 1.0]];
                    changed = true;
                    committed = true;
                }
                if ui.small_button(tr("S-Curve")).clicked() {
                    *pts = vec![[0.0, 0.0], [0.25, 0.19], [0.75, 0.81], [1.0, 1.0]];
                    changed = true;
                    committed = true;
                }
                if ui.small_button(tr("Fade")).clicked() {
                    *pts = vec![[0.0, 0.10], [0.25, 0.28], [0.75, 0.78], [1.0, 0.94]];
                    changed = true;
                    committed = true;
                }
                if ui.small_button(tr("Hi-Con")).clicked() {
                    *pts = vec![[0.0, 0.0], [0.22, 0.12], [0.78, 0.88], [1.0, 1.0]];
                    changed = true;
                    committed = true;
                }
            });
        }
        ComposeAdjustment::Exposure {
            exposure_ev,
            offset,
            gamma,
        } => {
            let r = widgets::darkroom_slider(
                ui,
                tr("Exposure"),
                exposure_ev,
                -5.0..=5.0,
                0.0,
                2,
                "EV",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
            let r = widgets::darkroom_slider(
                ui,
                tr("Offset"),
                offset,
                -0.5..=0.5,
                0.0,
                3,
                "",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
            let r = widgets::darkroom_slider(
                ui,
                tr("Gamma"),
                gamma,
                0.1..=4.0,
                1.0,
                2,
                "",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
        }
        ComposeAdjustment::Vibrance {
            vibrance,
            saturation,
        } => {
            let r = widgets::darkroom_slider(
                ui,
                tr("Vibrance"),
                vibrance,
                -1.0..=1.0,
                0.0,
                2,
                "",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
            let r = widgets::darkroom_slider(
                ui,
                tr("Saturation"),
                saturation,
                -1.0..=1.0,
                0.0,
                2,
                "",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
        }
        ComposeAdjustment::GradientMap { stops } => {
            // Paint live gradient preview bar
            let (bar_rect, _) =
                ui.allocate_exact_size(vec2(ui.available_width(), 14.0), Sense::hover());
            paint_gradient_map_bar(ui.painter(), bar_rect, stops);

            // Presets
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                if ui.small_button(tr("Sepia")).clicked() {
                    *stops = vec![
                        GradientStop {
                            pos: 0.0,
                            rgba: [0.09, 0.06, 0.04, 1.0],
                        },
                        GradientStop {
                            pos: 0.5,
                            rgba: [0.55, 0.41, 0.28, 1.0],
                        },
                        GradientStop {
                            pos: 1.0,
                            rgba: [0.97, 0.91, 0.80, 1.0],
                        },
                    ];
                    changed = true;
                    committed = true;
                }
                if ui.small_button(tr("Cyan/Org")).clicked() {
                    *stops = vec![
                        GradientStop {
                            pos: 0.0,
                            rgba: [0.04, 0.16, 0.24, 1.0],
                        },
                        GradientStop {
                            pos: 0.5,
                            rgba: [0.16, 0.45, 0.52, 1.0],
                        },
                        GradientStop {
                            pos: 1.0,
                            rgba: [0.98, 0.66, 0.34, 1.0],
                        },
                    ];
                    changed = true;
                    committed = true;
                }
                if ui.small_button(tr("Noir")).clicked() {
                    *stops = vec![
                        GradientStop {
                            pos: 0.0,
                            rgba: [0.02, 0.02, 0.03, 1.0],
                        },
                        GradientStop {
                            pos: 1.0,
                            rgba: [0.96, 0.96, 0.98, 1.0],
                        },
                    ];
                    changed = true;
                    committed = true;
                }
                if ui.small_button(tr("+ Stop")).clicked() {
                    stops.push(GradientStop {
                        pos: 0.5,
                        rgba: [0.5, 0.5, 0.5, 1.0],
                    });
                    stops.sort_by(|a, b| a.pos.total_cmp(&b.pos));
                    changed = true;
                    committed = true;
                }
            });

            let mut rm_idx: Option<usize> = None;
            let stop_count = stops.len();
            for (i, stop) in stops.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    if ui
                        .color_edit_button_rgba_unmultiplied(&mut stop.rgba)
                        .changed()
                    {
                        changed = true;
                    }
                    let dv = ui.add(
                        egui::DragValue::new(&mut stop.pos)
                            .speed(0.01)
                            .range(0.0..=1.0)
                            .fixed_decimals(2),
                    );
                    if dv.changed() {
                        changed = true;
                    }
                    if dv.drag_stopped() {
                        committed = true;
                    }
                    if stop_count > 2 && ui.small_button("X").clicked() {
                        rm_idx = Some(i);
                    }
                });
            }
            if let Some(ri) = rm_idx {
                stops.remove(ri);
                changed = true;
                committed = true;
            }
        }
        ComposeAdjustment::ColorLookup3D {
            lut_path,
            intensity,
        } => {
            let fname = lut_path
                .as_ref()
                .and_then(|p| p.file_name())
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| tr("No .cube LUT loaded").to_owned());
            ui.label(RichText::new(fname).size(10.5).color(theme::TEXT_MUTED));
            ui.horizontal(|ui| {
                if ui.small_button(tr("Load .cube LUT...")).clicked() {
                    out.pick_lut_for_layer = Some(layer_id.to_owned());
                }
                if lut_path.is_some() && ui.small_button(tr("Clear")).clicked() {
                    *lut_path = None;
                    changed = true;
                    committed = true;
                }
            });
            let mut pct = *intensity * 100.0;
            let r = widgets::darkroom_slider(
                ui,
                tr("Intensity"),
                &mut pct,
                0.0..=100.0,
                100.0,
                0,
                "%",
                TrackStyle::Neutral,
            );
            if r.changed {
                *intensity = (pct / 100.0).clamp(0.0, 1.0);
            }
            changed |= r.changed;
            committed |= r.committed;
        }
        ComposeAdjustment::ChannelMixer {
            monochrome,
            red_out,
            green_out,
            blue_out,
        } => {
            ui.horizontal(|ui| {
                if ui.checkbox(monochrome, tr("Monochrome")).changed() {
                    changed = true;
                    committed = true;
                }
                if ui.small_button(tr("Reset")).clicked() {
                    *monochrome = false;
                    *red_out = [1.0, 0.0, 0.0];
                    *green_out = [0.0, 1.0, 0.0];
                    *blue_out = [0.0, 0.0, 1.0];
                    changed = true;
                    committed = true;
                }
            });
            if !*monochrome {
                ui.horizontal(|ui| {
                    for (i, lbl) in [(0, tr("Out Red")), (1, tr("Out Grn")), (2, tr("Out Blu"))] {
                        ui.selectable_value(cm_tab, i, lbl);
                    }
                });
            }
            let (vec_out, defs) = if *monochrome || *cm_tab == 0 {
                (red_out, [1.0, 0.0, 0.0])
            } else if *cm_tab == 1 {
                (green_out, [0.0, 1.0, 0.0])
            } else {
                (blue_out, [0.0, 0.0, 1.0])
            };
            let [vr, vg, vb] = vec_out;
            for (lbl, v, def) in [
                (tr("Red"), vr, defs[0]),
                (tr("Green"), vg, defs[1]),
                (tr("Blue"), vb, defs[2]),
            ] {
                let r = widgets::darkroom_slider(
                    ui,
                    lbl,
                    v,
                    -2.0..=2.0,
                    def,
                    2,
                    "",
                    TrackStyle::Neutral,
                );
                changed |= r.changed;
                committed |= r.committed;
            }
        }
        ComposeAdjustment::PhotoFilter {
            color_rgb,
            density,
            preserve_luminosity,
        } => {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                if ui.small_button(tr("Warm 85")).clicked() {
                    *color_rgb = [0.93, 0.54, 0.0];
                    changed = true;
                    committed = true;
                }
                if ui.small_button(tr("Cool 80")).clicked() {
                    *color_rgb = [0.0, 0.43, 1.0];
                    changed = true;
                    committed = true;
                }
                if ui.small_button(tr("Sepia")).clicked() {
                    *color_rgb = [0.67, 0.48, 0.20];
                    changed = true;
                    committed = true;
                }
            });
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(tr("Color"))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                changed |= ui.color_edit_button_rgb(color_rgb).changed();
                if ui
                    .checkbox(preserve_luminosity, tr("Preserve Luma"))
                    .changed()
                {
                    changed = true;
                    committed = true;
                }
            });
            let mut pct = *density * 100.0;
            let r = widgets::darkroom_slider(
                ui,
                tr("Density"),
                &mut pct,
                0.0..=100.0,
                25.0,
                0,
                "%",
                TrackStyle::Neutral,
            );
            if r.changed {
                *density = (pct / 100.0).clamp(0.0, 1.0);
            }
            changed |= r.changed;
            committed |= r.committed;
        }
        ComposeAdjustment::Threshold { level } => {
            let mut lv = f32::from(*level);
            let r = widgets::darkroom_slider(
                ui,
                tr("Level"),
                &mut lv,
                0.0..=255.0,
                128.0,
                0,
                "",
                TrackStyle::Neutral,
            );
            if r.changed {
                *level = lv.round().clamp(0.0, 255.0) as u8;
            }
            changed |= r.changed;
            committed |= r.committed;
        }
        ComposeAdjustment::Posterize { levels } => {
            let mut lv = f32::from(*levels);
            let r = widgets::darkroom_slider(
                ui,
                tr("Levels"),
                &mut lv,
                2.0..=32.0,
                4.0,
                0,
                "",
                TrackStyle::Neutral,
            );
            if r.changed {
                *levels = lv.round().clamp(2.0, 32.0) as u8;
            }
            changed |= r.changed;
            committed |= r.committed;
        }
    }

    (changed, committed)
}

fn paint_gradient_map_bar(painter: &egui::Painter, rect: Rect, stops: &[GradientStop]) {
    if stops.is_empty() {
        painter.rect_filled(rect, CornerRadius::same(2), Color32::GRAY);
        return;
    }
    let mut sorted = stops.to_vec();
    sorted.sort_by(|a, b| a.pos.total_cmp(&b.pos));
    let steps = 40usize;
    let step_w = rect.width() / steps as f32;
    for i in 0..steps {
        let t = (i as f32 + 0.5) / steps as f32;
        let col = sample_gradient_stops(&sorted, t);
        let r = Rect::from_min_max(
            pos2(rect.left() + i as f32 * step_w, rect.top()),
            pos2(rect.left() + (i + 1) as f32 * step_w + 0.5, rect.bottom()),
        );
        painter.rect_filled(r, CornerRadius::ZERO, col);
    }
    painter.rect_stroke(
        rect,
        CornerRadius::same(2),
        Stroke::new(1.0, theme::BORDER_HAIRLINE),
        StrokeKind::Outside,
    );
}

fn sample_gradient_stops(sorted: &[GradientStop], t: f32) -> Color32 {
    if t <= sorted[0].pos {
        let c = sorted[0].rgba;
        return Color32::from_rgb(f32_to_u8(c[0]), f32_to_u8(c[1]), f32_to_u8(c[2]));
    }
    let last = sorted[sorted.len() - 1];
    if t >= last.pos {
        let c = last.rgba;
        return Color32::from_rgb(f32_to_u8(c[0]), f32_to_u8(c[1]), f32_to_u8(c[2]));
    }
    for w in sorted.windows(2) {
        if t >= w[0].pos && t <= w[1].pos {
            let span = (w[1].pos - w[0].pos).max(1e-5);
            let f = ((t - w[0].pos) / span).clamp(0.0, 1.0);
            let r = w[0].rgba[0] * (1.0 - f) + w[1].rgba[0] * f;
            let g = w[0].rgba[1] * (1.0 - f) + w[1].rgba[1] * f;
            let b = w[0].rgba[2] * (1.0 - f) + w[1].rgba[2] * f;
            return Color32::from_rgb(f32_to_u8(r), f32_to_u8(g), f32_to_u8(b));
        }
    }
    Color32::GRAY
}

fn render_text_editor(ui: &mut Ui, spec: &mut TextLayerSpec) -> (bool, bool) {
    let mut changed = false;
    let mut committed = false;

    let edit = egui::TextEdit::multiline(&mut spec.text)
        .desired_rows(2)
        .desired_width(ui.available_width())
        .font(FontId::proportional(11.0));
    changed |= ui.add(edit).changed();

    // Real Font Family / Bold / Italic controls
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.label(
            RichText::new(tr("Font"))
                .size(10.5)
                .color(theme::TEXT_MUTED),
        );
        let cur_family = if spec.font_family.is_empty() {
            "Sans"
        } else {
            spec.font_family.as_str()
        };
        egui::ComboBox::from_id_salt("rawr_compose_font_family")
            .selected_text(tr(cur_family))
            .width(66.0)
            .show_ui(ui, |ui| {
                for fam in ["Sans", "Serif", "Mono"] {
                    if ui
                        .selectable_label(spec.font_family.eq_ignore_ascii_case(fam), tr(fam))
                        .clicked()
                    {
                        spec.font_family = fam.to_owned();
                        changed = true;
                        committed = true;
                    }
                }
            });
        if ui.checkbox(&mut spec.bold, tr("Bold")).changed() {
            changed = true;
            committed = true;
        }
        if ui.checkbox(&mut spec.italic, tr("Italic")).changed() {
            changed = true;
            committed = true;
        }
    });

    let r = widgets::darkroom_slider(
        ui,
        tr("Size"),
        &mut spec.font_size_px,
        8.0..=260.0,
        48.0,
        0,
        "px",
        TrackStyle::Neutral,
    );
    changed |= r.changed;
    committed |= r.committed;
    let r = widgets::darkroom_slider(
        ui,
        tr("Tracking"),
        &mut spec.letter_spacing,
        -8.0..=32.0,
        0.0,
        1,
        "px",
        TrackStyle::Neutral,
    );
    changed |= r.changed;
    committed |= r.committed;

    ui.horizontal(|ui| {
        ui.label(
            RichText::new(tr("Align"))
                .size(10.5)
                .color(theme::TEXT_MUTED),
        );
        for align in TextAlign::ALL {
            if ui
                .selectable_label(spec.align == align, tr(align.label()))
                .clicked()
            {
                spec.align = align;
                changed = true;
                committed = true;
            }
        }
    });

    ui.horizontal(|ui| {
        ui.label(
            RichText::new(tr("Fill"))
                .size(10.5)
                .color(theme::TEXT_MUTED),
        );
        changed |= ui
            .color_edit_button_rgba_unmultiplied(&mut spec.color_rgba)
            .changed();
        ui.label(
            RichText::new(tr("Stroke"))
                .size(10.5)
                .color(theme::TEXT_MUTED),
        );
        changed |= ui
            .color_edit_button_rgba_unmultiplied(&mut spec.stroke_color_rgba)
            .changed();
        ui.label(
            RichText::new(tr("Shdw"))
                .size(10.5)
                .color(theme::TEXT_MUTED),
        );
        changed |= ui
            .color_edit_button_rgba_unmultiplied(&mut spec.shadow_color_rgba)
            .changed();
    });

    let r = widgets::darkroom_slider(
        ui,
        tr("Stroke W"),
        &mut spec.stroke_width_px,
        0.0..=24.0,
        0.0,
        1,
        "px",
        TrackStyle::Neutral,
    );
    changed |= r.changed;
    committed |= r.committed;
    let r = widgets::darkroom_slider(
        ui,
        tr("Shdw X"),
        &mut spec.shadow_offset_px[0],
        -32.0..=32.0,
        0.0,
        0,
        "px",
        TrackStyle::Neutral,
    );
    changed |= r.changed;
    committed |= r.committed;
    let r = widgets::darkroom_slider(
        ui,
        tr("Shdw Y"),
        &mut spec.shadow_offset_px[1],
        -32.0..=32.0,
        0.0,
        0,
        "px",
        TrackStyle::Neutral,
    );
    changed |= r.changed;
    committed |= r.committed;

    (changed, committed)
}

fn render_shape_editor(
    ui: &mut Ui,
    kind: &mut VectorShapeKind,
    fill_rgba: &mut [f32; 4],
    stroke_rgba: &mut [f32; 4],
    stroke_width_px: &mut f32,
) -> (bool, bool) {
    let mut changed = false;
    let mut committed = false;

    if let VectorShapeKind::CustomPath(path) = kind {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(tr_format!("Bezier Path ({0} anchors)", path.anchors.len()))
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            );
            if ui.checkbox(&mut path.closed, tr("Closed")).changed() {
                changed = true;
                committed = true;
            }
        });
    } else {
        let mut kind_idx = match kind {
            VectorShapeKind::Rectangle { .. } => 0usize,
            VectorShapeKind::Ellipse => 1,
            VectorShapeKind::Line { .. } => 2,
            VectorShapeKind::CustomPath(_) => 3,
        };
        let labels = [tr("Rectangle"), tr("Ellipse"), tr("Line")];
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(tr("Shape"))
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            );
            egui::ComboBox::from_id_salt("rawr_compose_prop_shape")
                .selected_text(labels[kind_idx.min(2)])
                .width(120.0)
                .show_ui(ui, |ui| {
                    for (i, lbl) in labels.iter().enumerate() {
                        if ui.selectable_value(&mut kind_idx, i, *lbl).changed() {
                            *kind = match kind_idx {
                                1 => VectorShapeKind::Ellipse,
                                2 => VectorShapeKind::Line {
                                    thickness_px: 4.0,
                                    start_uv: [0.15, 0.5],
                                    end_uv: [0.85, 0.5],
                                },
                                _ => VectorShapeKind::Rectangle {
                                    corner_radius_uv: 0.04,
                                },
                            };
                            changed = true;
                            committed = true;
                        }
                    }
                });
        });

        match kind {
            VectorShapeKind::Rectangle { corner_radius_uv } => {
                let r = widgets::darkroom_slider(
                    ui,
                    tr("Corner"),
                    corner_radius_uv,
                    0.0..=0.5,
                    0.04,
                    2,
                    "",
                    TrackStyle::Neutral,
                );
                changed |= r.changed;
                committed |= r.committed;
            }
            VectorShapeKind::Line { thickness_px, .. } => {
                let r = widgets::darkroom_slider(
                    ui,
                    tr("Thick"),
                    thickness_px,
                    1.0..=40.0,
                    4.0,
                    1,
                    "px",
                    TrackStyle::Neutral,
                );
                changed |= r.changed;
                committed |= r.committed;
            }
            VectorShapeKind::Ellipse | VectorShapeKind::CustomPath(_) => {}
        }
    }

    ui.horizontal(|ui| {
        ui.label(
            RichText::new(tr("Fill"))
                .size(10.5)
                .color(theme::TEXT_MUTED),
        );
        changed |= ui.color_edit_button_rgba_unmultiplied(fill_rgba).changed();
        ui.label(
            RichText::new(tr("Stroke"))
                .size(10.5)
                .color(theme::TEXT_MUTED),
        );
        changed |= ui
            .color_edit_button_rgba_unmultiplied(stroke_rgba)
            .changed();
    });
    let r = widgets::darkroom_slider(
        ui,
        tr("Stroke W"),
        stroke_width_px,
        0.0..=32.0,
        3.0,
        1,
        "px",
        TrackStyle::Neutral,
    );
    changed |= r.changed;
    committed |= r.committed;

    (changed, committed)
}

fn render_sky_editor(
    ui: &mut Ui,
    spec: &mut SkyReplacementSpec,
    layer_id: &str,
    out: &mut ComposeViewOutput,
) -> (bool, bool) {
    let mut changed = false;
    let mut committed = false;

    ui.horizontal(|ui| {
        ui.label(RichText::new(tr("Sky")).size(10.5).color(theme::TEXT_MUTED));
        egui::ComboBox::from_id_salt("rawr_compose_sky_preset")
            .selected_text(tr(spec.builtin_sky.label()))
            .width(120.0)
            .show_ui(ui, |ui| {
                for preset in BuiltinSkyPreset::ALL {
                    if ui
                        .selectable_value(&mut spec.builtin_sky, preset, tr(preset.label()))
                        .changed()
                    {
                        changed = true;
                        committed = true;
                    }
                }
            });
        if ui
            .small_button(tr("AI Sky"))
            .on_hover_text(tr("Generate AI Sky mask & apply selected preset"))
            .clicked()
        {
            out.request_ai_sky_replacement = Some(spec.builtin_sky);
        }
    });

    ui.horizontal(|ui| {
        if ui
            .small_button(tr("Load Sky Image..."))
            .on_hover_text(tr("Pick a custom sky image file"))
            .clicked()
        {
            out.pick_custom_sky_for_layer = Some(layer_id.to_owned());
        }
        if spec.custom_sky_path.is_some() && ui.small_button(tr("Clear")).clicked() {
            spec.custom_sky_path = None;
            changed = true;
            committed = true;
        }
    });

    if let Some(custom) = &spec.custom_sky_path {
        let fname = custom
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| custom.display().to_string());
        ui.label(
            RichText::new(tr_format!("Custom: {0}", fname))
                .size(10.0)
                .color(theme::TEXT_MUTED),
        );
    }

    for (lbl, v, range, def) in [
        (tr("Horizon"), &mut spec.horizon_shift_uv, -0.45..=0.45, 0.0),
        (tr("Edge Fade"), &mut spec.edge_fade, 0.0..=1.0, 0.25),
        (tr("FG Match"), &mut spec.foreground_match, 0.0..=1.0, 0.5),
        (tr("Bright"), &mut spec.brightness, -0.5..=0.5, 0.0),
    ] {
        let r = widgets::darkroom_slider(ui, lbl, v, range, def, 2, "", TrackStyle::Neutral);
        changed |= r.changed;
        committed |= r.committed;
    }
    let r = widgets::darkroom_slider(
        ui,
        tr("Temp"),
        &mut spec.temperature_shift,
        -1.0..=1.0,
        0.0,
        2,
        "",
        TrackStyle::Gradient(
            Color32::from_rgb(70, 140, 230),
            Color32::from_rgb(235, 165, 70),
        ),
    );
    changed |= r.changed;
    committed |= r.committed;
    if ui
        .checkbox(&mut spec.flip_horizontal, tr("Flip Horizontal"))
        .changed()
    {
        changed = true;
        committed = true;
    }
    (changed, committed)
}

// ============================================================================
// Raster Brush, Selection-Space & Canvas Helpers
// ============================================================================

#[inline]
fn f32_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn sample_rgba8_nearest(rgba: &[u8], width: u32, height: u32, uv: [f32; 2]) -> Option<[f32; 4]> {
    let expected = (width as usize).saturating_mul(height as usize) * 4;
    if width == 0 || height == 0 || rgba.len() < expected {
        return None;
    }
    let x = ((uv[0].clamp(0.0, 1.0) * width as f32).floor() as usize).min(width as usize - 1);
    let y = ((uv[1].clamp(0.0, 1.0) * height as f32).floor() as usize).min(height as usize - 1);
    let i = (y * width as usize + x) * 4;
    Some([
        f32::from(rgba[i]) / 255.0,
        f32::from(rgba[i + 1]) / 255.0,
        f32::from(rgba[i + 2]) / 255.0,
        f32::from(rgba[i + 3]) / 255.0,
    ])
}

#[inline]
fn point_segment_dist(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len_sq = abx * abx + aby * aby;
    let t = if len_sq > 1e-12 {
        (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = p[0] - (a[0] + t * abx);
    let dy = p[1] - (a[1] + t * aby);
    (dx * dx + dy * dy).sqrt()
}

#[inline]
fn brush_falloff(dist: f32, radius: f32, hardness: f32) -> f32 {
    if dist >= radius || radius <= 1e-6 {
        return 0.0;
    }
    let inner = radius * hardness.clamp(0.0, 0.99);
    if dist <= inner {
        return 1.0;
    }
    let t = ((dist - inner) / (radius - inner).max(1e-6)).clamp(0.0, 1.0);
    0.5 * (1.0 + (std::f32::consts::PI * t).cos())
}

#[inline]
fn sample_selection_factor(selection: Option<&SelectionState>, u: f32, v: f32) -> f32 {
    let Some(sel) = selection else {
        return 1.0;
    };
    if sel.width == 0
        || sel.height == 0
        || sel.alpha_r8.len() != (sel.width as usize * sel.height as usize)
    {
        return 1.0;
    }
    if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
        return 0.0;
    }
    let x = ((u * sel.width as f32).floor() as usize).min(sel.width as usize - 1);
    let y = ((v * sel.height as f32).floor() as usize).min(sel.height as usize - 1);
    f32::from(sel.alpha_r8[y * sel.width as usize + x]) / 255.0
}

/// Resamples a canvas-space [`SelectionState`] into layer-local UV space by evaluating
/// `sel(xform.forward_map_uv([u, v]))` at every layer-local pixel.
fn selection_in_layer_space(
    sel: &SelectionState,
    xform: &LayerTransform,
    width: u32,
    height: u32,
) -> SelectionState {
    let w = width.max(1) as usize;
    let h = height.max(1) as usize;
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let cuv = xform.forward_map_uv([u, v]);
            let f = sample_selection_factor(Some(sel), cuv[0], cuv[1]);
            out[y * w + x] = f32_to_u8(f);
        }
    }
    SelectionState {
        width: w as u32,
        height: h as u32,
        alpha_r8: out,
    }
}

fn fill_rgba8_with_selection(
    rgba8: &mut [u8],
    width: u32,
    height: u32,
    xform: &LayerTransform,
    color_rgba: [f32; 4],
    selection: Option<&SelectionState>,
) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba8.len() != w * h * 4 {
        return;
    }
    let px = [
        f32_to_u8(color_rgba[0]),
        f32_to_u8(color_rgba[1]),
        f32_to_u8(color_rgba[2]),
        f32_to_u8(color_rgba[3]),
    ];
    if selection.is_none() {
        for chunk in rgba8.as_chunks_mut::<4>().0 {
            chunk.copy_from_slice(&px);
        }
        return;
    }
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let cuv = xform.forward_map_uv([u, v]);
            let sw = sample_selection_factor(selection, cuv[0], cuv[1]);
            if sw <= 1e-5 {
                continue;
            }
            let i = (y * w + x) * 4;
            if sw >= 1.0 - 1e-4 {
                rgba8[i..i + 4].copy_from_slice(&px);
            } else {
                let a = (color_rgba[3] * sw).clamp(0.0, 1.0);
                let da = f32::from(rgba8[i + 3]) / 255.0;
                let oa = a + da * (1.0 - a);
                if oa > 1e-5 {
                    for c in 0..3 {
                        let dc = f32::from(rgba8[i + c]) / 255.0;
                        rgba8[i + c] = f32_to_u8((color_rgba[c] * a + dc * da * (1.0 - a)) / oa);
                    }
                }
                rgba8[i + 3] = f32_to_u8(oa);
            }
        }
    }
}

fn clear_rgba8_with_selection(
    rgba8: &mut [u8],
    width: u32,
    height: u32,
    xform: &LayerTransform,
    selection: Option<&SelectionState>,
) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba8.len() != w * h * 4 {
        return;
    }
    if selection.is_none() {
        rgba8.fill(0);
        return;
    }
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let cuv = xform.forward_map_uv([u, v]);
            let sw = sample_selection_factor(selection, cuv[0], cuv[1]);
            if sw <= 1e-5 {
                continue;
            }
            let i = (y * w + x) * 4;
            let da = f32::from(rgba8[i + 3]) / 255.0;
            rgba8[i + 3] = f32_to_u8(da * (1.0 - sw));
        }
    }
}

fn paint_gradient_r8(
    alpha_r8: &mut [u8],
    width: u32,
    height: u32,
    start_uv: [f32; 2],
    end_uv: [f32; 2],
    radial: bool,
    selection: Option<&SelectionState>,
) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || alpha_r8.len() != w * h {
        return;
    }
    let dx = end_uv[0] - start_uv[0];
    let dy = end_uv[1] - start_uv[1];
    let len_sq = (dx * dx + dy * dy).max(1e-6);
    let len = len_sq.sqrt();
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let sel_w = sample_selection_factor(selection, u, v);
            if sel_w <= 1e-5 {
                continue;
            }
            let t = if radial {
                (((u - start_uv[0]).hypot(v - start_uv[1])) / len).clamp(0.0, 1.0)
            } else {
                (((u - start_uv[0]) * dx + (v - start_uv[1]) * dy) / len_sq).clamp(0.0, 1.0)
            };
            let target = 1.0 - t;
            let idx = y * w + x;
            let cur = f32::from(alpha_r8[idx]) / 255.0;
            alpha_r8[idx] = f32_to_u8(cur * (1.0 - sel_w) + target * sel_w);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dab_segment_r8(
    alpha_r8: &mut [u8],
    width: u32,
    height: u32,
    from_uv: [f32; 2],
    to_uv: [f32; 2],
    radius_uv: f32,
    hardness: f32,
    opacity: f32,
    target_val: f32,
    xform: &LayerTransform,
    selection: Option<&SelectionState>,
) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || alpha_r8.len() != w * h || radius_uv <= 1e-5 {
        return;
    }
    let min_u = (from_uv[0].min(to_uv[0]) - radius_uv).clamp(0.0, 1.0);
    let max_u = (from_uv[0].max(to_uv[0]) + radius_uv).clamp(0.0, 1.0);
    let min_v = (from_uv[1].min(to_uv[1]) - radius_uv).clamp(0.0, 1.0);
    let max_v = (from_uv[1].max(to_uv[1]) + radius_uv).clamp(0.0, 1.0);

    let x0 = (min_u * w as f32).floor() as usize;
    let x1 = ((max_u * w as f32).ceil() as usize).min(w);
    let y0 = (min_v * h as f32).floor() as usize;
    let y1 = ((max_v * h as f32).ceil() as usize).min(h);
    let op = opacity.clamp(0.0, 1.0);

    for y in y0..y1 {
        let v = (y as f32 + 0.5) / h as f32;
        for x in x0..x1 {
            let u = (x as f32 + 0.5) / w as f32;
            let dist = point_segment_dist([u, v], from_uv, to_uv);
            let f = brush_falloff(dist, radius_uv, hardness);
            if f <= 1e-5 {
                continue;
            }
            let cuv = xform.forward_map_uv([u, v]);
            let sel_w = sample_selection_factor(selection, cuv[0], cuv[1]);
            let a = (f * op * sel_w).clamp(0.0, 1.0);
            if a <= 1e-5 {
                continue;
            }
            let idx = y * w + x;
            let cur = f32::from(alpha_r8[idx]) / 255.0;
            let next = cur * (1.0 - a) + target_val * a;
            alpha_r8[idx] = f32_to_u8(next);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dab_segment_rgba8(
    rgba8: &mut [u8],
    width: u32,
    height: u32,
    from_uv: [f32; 2],
    to_uv: [f32; 2],
    radius_uv: f32,
    hardness: f32,
    opacity: f32,
    color_rgba: [f32; 4],
    is_eraser: bool,
    xform: &LayerTransform,
    selection: Option<&SelectionState>,
) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba8.len() != w * h * 4 || radius_uv <= 1e-5 {
        return;
    }
    let min_u = (from_uv[0].min(to_uv[0]) - radius_uv).clamp(0.0, 1.0);
    let max_u = (from_uv[0].max(to_uv[0]) + radius_uv).clamp(0.0, 1.0);
    let min_v = (from_uv[1].min(to_uv[1]) - radius_uv).clamp(0.0, 1.0);
    let max_v = (from_uv[1].max(to_uv[1]) + radius_uv).clamp(0.0, 1.0);

    let x0 = (min_u * w as f32).floor() as usize;
    let x1 = ((max_u * w as f32).ceil() as usize).min(w);
    let y0 = (min_v * h as f32).floor() as usize;
    let y1 = ((max_v * h as f32).ceil() as usize).min(h);
    let op = opacity.clamp(0.0, 1.0)
        * if is_eraser {
            1.0
        } else {
            color_rgba[3].clamp(0.0, 1.0)
        };

    for y in y0..y1 {
        let v = (y as f32 + 0.5) / h as f32;
        for x in x0..x1 {
            let u = (x as f32 + 0.5) / w as f32;
            let dist = point_segment_dist([u, v], from_uv, to_uv);
            let f = brush_falloff(dist, radius_uv, hardness);
            if f <= 1e-5 {
                continue;
            }
            let cuv = xform.forward_map_uv([u, v]);
            let sel_w = sample_selection_factor(selection, cuv[0], cuv[1]);
            let a = (f * op * sel_w).clamp(0.0, 1.0);
            if a <= 1e-5 {
                continue;
            }
            let idx = (y * w + x) * 4;
            let da = f32::from(rgba8[idx + 3]) / 255.0;
            if is_eraser {
                rgba8[idx + 3] = f32_to_u8(da * (1.0 - a));
            } else {
                let oa = a + da * (1.0 - a);
                if oa > 1e-5 {
                    for c in 0..3 {
                        let dc = f32::from(rgba8[idx + c]) / 255.0;
                        let out_c = (color_rgba[c] * a + dc * da * (1.0 - a)) / oa;
                        rgba8[idx + c] = f32_to_u8(out_c);
                    }
                }
                rgba8[idx + 3] = f32_to_u8(oa);
            }
        }
    }
}

fn paint_checkerboard(painter: &egui::Painter, rect: Rect, tile_px: f32) {
    painter.rect_filled(rect, CornerRadius::ZERO, CHECKER_DARK);
    let step = tile_px.max(6.0);
    let cols = (rect.width() / step).ceil() as usize;
    let rows = (rect.height() / step).ceil() as usize;
    if cols.saturating_mul(rows) > 4000 {
        return;
    }
    for row in 0..rows {
        let y0 = rect.top() + row as f32 * step;
        let y1 = (y0 + step).min(rect.bottom());
        for col in 0..cols {
            if (row + col) % 2 == 1 {
                let x0 = rect.left() + col as f32 * step;
                let x1 = (x0 + step).min(rect.right());
                painter.rect_filled(
                    Rect::from_min_max(pos2(x0, y0), pos2(x1, y1)),
                    CornerRadius::ZERO,
                    CHECKER_LIGHT,
                );
            }
        }
    }
}

// ============================================================================
// Headless Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_rgba8(w: u32, h: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                out.extend_from_slice(&[
                    ((x * 255) / w.max(1)) as u8,
                    ((y * 255) / h.max(1)) as u8,
                    140,
                    255,
                ]);
            }
        }
        out
    }

    #[test]
    fn compose_view_renders_cleanly_at_laptop_and_desktop_widths() {
        let ctx = egui::Context::default();
        theme::apply_darkroom_theme(&ctx);

        let mut state = ComposeWorkspaceState::new();
        let w = 64u32;
        let h = 48u32;
        state.set_base_rgba8(w, h, synthetic_rgba8(w, h), None, 1);

        state.add_adjustment_layer(ComposeAdjustment::Curves {
            rgb: vec![[0.0, 0.0], [0.5, 0.6], [1.0, 1.0]],
            red: Vec::new(),
            green: Vec::new(),
            blue: Vec::new(),
        });
        state.add_text_layer([0.0, -0.1]);
        state.add_shape_layer(0, LayerTransform::default());
        state.add_sky_replacement_layer(
            BuiltinSkyPreset::GoldenSunset,
            ComposeLayerMask::solid(w, h, 180),
        );
        state.add_group_layer();
        state.add_blank_pixel_layer();
        state.show_rulers = true;

        for (vw, vh) in [(1024.0_f32, 700.0_f32), (1440.0_f32, 900.0_f32)] {
            for tool in [
                ComposeTool::MoveTransform,
                ComposeTool::Marquee,
                ComposeTool::MagicWand,
                ComposeTool::Crop,
                ComposeTool::Liquify,
                ComposeTool::PaintBrush,
                ComposeTool::Gradient,
                ComposeTool::PaintBucket,
                ComposeTool::DodgeBurn,
                ComposeTool::PatchMove,
                ComposeTool::PenPath,
            ] {
                state.active_tool = tool;
                let input = egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(vw, vh))),
                    ..Default::default()
                };
                let mut output = ctx.run_ui(input, |ui| {
                    let c = ui.ctx().clone();
                    let _action = state.show(&c, ui, None);
                });
                output.textures_delta.clear();
                assert!(
                    !output.shapes.is_empty(),
                    "expected painted UI shapes at {vw}x{vh} for tool {tool:?}"
                );
            }
        }

        let tex = state
            .preview_tex
            .as_ref()
            .expect("preview texture should be generated after show()");
        assert_eq!(tex.resolution(), [w as usize, h as usize]);
        assert_eq!(state.last_composite_rgba8.len(), (w * h * 4) as usize);

        state.release_gpu_resources();
        assert!(state.preview_tex.is_none());
        assert!(!state.renderer.is_gpu_initialized());
    }

    #[test]
    fn compose_view_layer_ops_undo_redo_and_psd_extraction() {
        let mut state = ComposeWorkspaceState::new();
        let w = 32u32;
        let h = 24u32;
        state.set_base_rgba8(w, h, synthetic_rgba8(w, h), None, 1);
        assert_eq!(state.doc.layers.len(), 1);

        // Add Adjustment, Text, Shape, and Sky layers.
        state.add_adjustment_layer(ComposeAdjustment::HueSaturation {
            hue_deg: 15.0,
            saturation: 0.2,
            lightness: 0.0,
        });
        state.add_text_layer([0.05, 0.0]);
        state.add_shape_layer(1, LayerTransform::default());
        state.add_sky_replacement_layer(
            BuiltinSkyPreset::DramaticClouds,
            ComposeLayerMask::solid(w, h, 200),
        );
        assert_eq!(state.doc.layers.len(), 5);
        assert!(state.can_undo());

        // Undo & Redo roundtrip
        assert!(state.undo());
        assert_eq!(state.doc.layers.len(), 4);
        assert!(state.can_redo());
        assert!(state.redo());
        assert_eq!(state.doc.layers.len(), 5);

        // Attach AI mask to a specific layer
        let target_id = state.doc.layers[1].id.clone();
        state.attach_mask_to_layer(&target_id, ComposeLayerMask::solid(w, h, 128));
        assert!(state.doc.layers[1].mask.is_some());

        // Import decoded PSD layers preserving clipping & fill_opacity
        let psd_in = vec![PsdLayerInput {
            name: "Imported Glow".to_owned(),
            visible: true,
            opacity: 204,
            fill_opacity: 128,
            clipping: true,
            blend_mode_key: BlendMode::Screen.psd_key(),
            rgba8: vec![255u8; (w * h * 4) as usize],
            mask_r8: Some(vec![255u8; (w * h) as usize]),
            mask_inverted: false,
        }];
        state.import_decoded_psd_layers(w, h, psd_in);
        assert_eq!(state.doc.layers.len(), 6);
        let imported = state.doc.layers.last().expect("imported PSD layer");
        assert_eq!(imported.name, "Imported Glow");
        assert_eq!(imported.blend_mode, BlendMode::Screen);
        assert!(imported.clip_to_below);
        assert!((imported.fill_opacity - (128.0 / 255.0)).abs() < 0.01);
        assert!(imported.mask.is_some());

        // Extract layers for multi-layer PSD export (includes Sky foreground-match harmonization layer -> 7 layers)
        let (pw, ph, psd_layers, merged_rgb8) = state
            .render_layers_for_psd()
            .expect("PSD layer extraction should succeed");
        assert_eq!((pw, ph), (w, h));
        assert_eq!(psd_layers.len(), 7);
        assert_eq!(merged_rgb8.len(), (w * h * 3) as usize);

        // Current composite helper
        let (cw, ch, comp_rgba8) = state
            .current_composite_rgba8(None)
            .expect("composite RGBA8 should succeed");
        assert_eq!((cw, ch), (w, h));
        assert_eq!(comp_rgba8.len(), (w * h * 4) as usize);
    }

    #[test]
    fn slider_pending_undo_coalesces_drag_and_history_jump_restores_state() {
        let mut state = ComposeWorkspaceState::new();
        let w = 24u32;
        let h = 24u32;
        state.set_base_rgba8(
            w,
            h,
            synthetic_rgba8(w, h),
            Some(PathBuf::from("sample.arw")),
            1,
        );
        assert!(!state.needs_autosave());

        // Simulate multi-frame slider drag on Opacity: 1.0 -> 0.8 -> 0.6 -> 0.4 -> commit
        let pre = state.doc.clone();
        state.stage_pending_undo("Layer Opacity", Some(pre));
        state.doc.layers[0].opacity = 0.8;
        state.mark_doc_dirty();
        state.doc.layers[0].opacity = 0.6;
        state.mark_doc_dirty();
        state.doc.layers[0].opacity = 0.4;
        state.mark_doc_dirty();
        state.commit_pending_undo();

        assert_eq!(state.history_entries().len(), 2);
        assert_eq!(state.history_entries()[1].0, "Layer Opacity");
        assert!((state.doc.layers[0].opacity - 0.4).abs() < 1e-6);
        assert!(state.needs_autosave());
        state.mark_saved();
        assert!(!state.needs_autosave());

        assert!(state.undo());
        assert!((state.doc.layers[0].opacity - 1.0).abs() < 1e-6);
        assert!(state.jump_to_history(1));
        assert!((state.doc.layers[0].opacity - 0.4).abs() < 1e-6);
    }

    #[test]
    fn frequency_separation_stamp_flatten_and_safe_merge_down() {
        let mut state = ComposeWorkspaceState::new();
        let w = 32u32;
        let h = 24u32;
        state.set_base_rgba8(w, h, synthetic_rgba8(w, h), None, 1);

        // One-click Frequency Separation adds Low + High (LinearLight) layers
        state.apply_frequency_separation();
        assert_eq!(state.doc.layers.len(), 3);
        assert_eq!(state.doc.layers[2].blend_mode, BlendMode::LinearLight);

        // Reject merging onto an Adjustment layer cleanly
        state.add_adjustment_layer(ComposeAdjustment::Invert);
        state.add_blank_pixel_layer();
        let count_before = state.doc.layers.len();
        state.merge_selected_layer_down();
        assert_eq!(state.doc.layers.len(), count_before);
        assert!(
            state
                .status_note
                .as_deref()
                .unwrap_or("")
                .contains("Cannot merge")
        );

        // Stamp Visible appends a top PixelLayer
        state.stamp_visible();
        assert_eq!(state.doc.layers.len(), count_before + 1);

        // Flatten Image collapses to 1 PixelLayer
        state.flatten_image();
        assert_eq!(state.doc.layers.len(), 1);
        assert!(matches!(
            state.doc.layers[0].kind,
            ComposeLayerKind::PixelLayer { .. }
        ));
    }

    #[test]
    fn marquee_color_range_non_destructive_refine_and_quick_mask() {
        let mut state = ComposeWorkspaceState::new();
        let w = 32u32;
        let h = 32u32;
        state.set_base_rgba8(w, h, synthetic_rgba8(w, h), None, 1);

        // Rectangular marquee + non-destructive feathering (feather 4 -> 0 restores exact raw selection!)
        let raw_sel = SelectionState::from_rect_marquee(w, h, [0.25, 0.25, 0.75, 0.75], 0.0);
        state.apply_selection_candidate(raw_sel.clone());
        state.selection_feather_px = 4.0;
        state.recompute_refined_selection();
        let feathered = state.selection.clone().expect("feathered selection");
        assert_ne!(feathered.alpha_r8, raw_sel.alpha_r8);

        state.selection_feather_px = 0.0;
        state.recompute_refined_selection();
        let restored = state.selection.clone().expect("restored raw selection");
        assert_eq!(restored.alpha_r8, raw_sel.alpha_r8);

        // Color Range selection
        state.apply_color_range_from_rgb([128, 128, 140]);
        assert!(state.selection.is_some());

        // Quick Mask paint modifies selection_raw directly
        state.clear_selection();
        state.quick_mask_mode = true;
        state.apply_paint_or_erase_segment([0.5, 0.5], [0.5, 0.5], false);
        assert!(state.selection.is_some());
    }

    #[test]
    fn curves_gradient_map_pen_path_to_shape_and_transform_handles() {
        let mut state = ComposeWorkspaceState::new();
        let w = 32u32;
        let h = 32u32;
        state.set_base_rgba8(w, h, synthetic_rgba8(w, h), None, 1);

        // Curves + Gradient Map adjustments render cleanly
        state.add_adjustment_layer(ComposeAdjustment::Curves {
            rgb: vec![[0.0, 0.0], [0.25, 0.18], [0.75, 0.82], [1.0, 1.0]],
            red: Vec::new(),
            green: Vec::new(),
            blue: Vec::new(),
        });
        state.add_adjustment_layer(ComposeAdjustment::GradientMap {
            stops: vec![
                GradientStop {
                    pos: 0.0,
                    rgba: [0.05, 0.05, 0.1, 1.0],
                },
                GradientStop {
                    pos: 1.0,
                    rgba: [0.95, 0.85, 0.7, 1.0],
                },
            ],
        });
        let comp = state.current_composite_rgba8(None).expect("composite");
        assert_eq!(comp.2.len(), (w * h * 4) as usize);

        // Pen Bezier Path -> CustomPath Shape layer
        state.active_pen_path = VectorPath {
            anchors: vec![
                BezierAnchor::corner([0.2, 0.2]),
                BezierAnchor::corner([0.8, 0.2]),
                BezierAnchor::corner([0.5, 0.8]),
            ],
            closed: true,
        };
        state.convert_pen_path_to_shape();
        let top = state.doc.layers.last().expect("pen shape layer");
        assert!(matches!(
            top.kind,
            ComposeLayerKind::Shape {
                kind: VectorShapeKind::CustomPath(_),
                ..
            }
        ));

        // Interactive Free Transform corner scale & rotation handle hit-testing
        let img_rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(200.0, 200.0));
        let xf = LayerTransform::default();
        let corners = transform_screen_corners(&xf, img_rect);
        let rot = transform_rotate_handle_pos(&corners);
        assert_eq!(
            hit_test_transform_handle(&xf, rot, img_rect),
            TransformDragHandle::Rotate
        );
        assert_eq!(
            hit_test_transform_handle(&xf, corners[2], img_rect),
            TransformDragHandle::CornerBR
        );

        let mut scaled = xf;
        apply_scale_handle_drag(
            &xf,
            TransformDragHandle::CornerBR,
            [1.5, 1.25],
            false,
            false,
            &mut scaled,
        );
        assert!((scaled.scale[0] - 1.5).abs() < 1e-4);
        assert!((scaled.scale[1] - 1.25).abs() < 1e-4);
        // Top-left opposite anchor stays pinned at [0.0, 0.0]
        let tl_after = scaled.forward_map_uv([0.0, 0.0]);
        assert!(tl_after[0].abs() < 1e-4 && tl_after[1].abs() < 1e-4);

        // Selection clipping on a translated PixelLayer maps local UV -> canvas UV via forward_map_uv
        state.add_blank_pixel_layer();
        let pix_idx = state.selected_layer_index().unwrap();
        state.doc.layers[pix_idx].transform.offset_uv = [0.5, 0.0];
        let right_half_sel = SelectionState::from_rect_marquee(w, h, [0.5, 0.0, 1.0, 1.0], 0.0);
        state.apply_selection_candidate(right_half_sel);
        state.fg_color = [1.0, 0.0, 0.0, 1.0];
        // Canvas point [0.75, 0.5] maps to local [0.25, 0.5] (inside selection -> painted!)
        state.apply_paint_or_erase_segment([0.75, 0.5], [0.75, 0.5], false);
        if let ComposeLayerKind::PixelLayer {
            width,
            height,
            rgba8,
        } = &state.doc.layers[pix_idx].kind
        {
            let x = (*width as usize) / 4;
            let y = (*height as usize) / 2;
            let p = (y * (*width as usize) + x) * 4;
            assert!(
                rgba8[p + 3] > 128,
                "expected painted pixel inside canvas selection"
            );
        }
    }

    #[test]
    fn retouch_guard_rejects_non_raster_layers_without_dead_strokes_or_undo() {
        let mut state = ComposeWorkspaceState::new();
        let w = 32u32;
        let h = 32u32;
        state.set_base_rgba8(w, h, synthetic_rgba8(w, h), None, 1);

        // Add every non-raster layer kind: Text, Shape, Adjustment, Group, SolidFill, GradientFill, SkyReplacement.
        state.add_text_layer([0.0, 0.0]);
        let text_id = state.selected_layer_id.clone().unwrap();
        state.add_shape_layer(0, LayerTransform::default());
        let shape_id = state.selected_layer_id.clone().unwrap();
        state.add_adjustment_layer(ComposeAdjustment::Invert);
        let adj_id = state.selected_layer_id.clone().unwrap();
        state.add_group_layer();
        let group_id = state.selected_layer_id.clone().unwrap();
        state.add_solid_fill_layer();
        let solid_id = state.selected_layer_id.clone().unwrap();
        state.add_gradient_fill_layer();
        let grad_id = state.selected_layer_id.clone().unwrap();
        state.add_sky_replacement_layer(
            BuiltinSkyPreset::GoldenSunset,
            ComposeLayerMask::solid(w, h, 255),
        );
        let sky_id = state.selected_layer_id.clone().unwrap();

        let expected_note = "Retouch requires RAW Base, Pixel, or Image layer (or Rasterize)";
        for layer_id in [
            text_id.clone(),
            shape_id,
            adj_id,
            group_id,
            solid_id,
            grad_id,
            sky_id,
        ] {
            state.selected_layer_id = Some(layer_id);
            state.edit_mask_mode = false;
            state.quick_mask_mode = false;
            state.status_note = None;
            let hist_before = state.history_entries().len();
            let strokes_before = state.doc.retouch_strokes.len();

            // Mode C Paint on non-raster layer must reject cleanly with zero strokes & zero Undo entries.
            let pre_doc = state.doc.clone();
            state.stage_pending_undo("Paint Stroke", Some(pre_doc));
            state.apply_paint_or_erase_segment([0.4, 0.4], [0.6, 0.6], false);
            state.commit_pending_undo();
            assert_eq!(state.doc.retouch_strokes.len(), strokes_before);
            assert_eq!(state.history_entries().len(), hist_before);
            assert_eq!(state.status_note.as_deref(), Some(expected_note));
            assert!(state.active_stroke_id.is_none());

            // Retouch tool (CloneStamp) on non-raster layer must also reject cleanly.
            state.status_note = None;
            let pre_doc2 = state.doc.clone();
            state.stage_pending_undo("Clone Stamp", Some(pre_doc2));
            state.begin_or_apply_retouch_stroke(
                RetouchStrokeKind::CloneStamp {
                    source_uv: [0.2, 0.2],
                    opacity: 1.0,
                },
                [0.5, 0.5],
            );
            state.extend_or_apply_retouch_stroke([0.6, 0.6]);
            state.commit_pending_undo();
            assert_eq!(state.doc.retouch_strokes.len(), strokes_before);
            assert_eq!(state.history_entries().len(), hist_before);
            assert_eq!(state.status_note.as_deref(), Some(expected_note));
            assert!(state.active_stroke_id.is_none());
        }

        // Painting a layer mask in edit_mask_mode on a Text layer MUST still work.
        state.selected_layer_id = Some(text_id);
        state.edit_mask_mode = true;
        state.apply_paint_or_erase_segment([0.5, 0.5], [0.5, 0.5], true);
        let text_idx = state.selected_layer_index().unwrap();
        assert!(
            state.doc.layers[text_idx].mask.is_some(),
            "edit_mask_mode painting must remain allowed on non-raster layers"
        );
        state.edit_mask_mode = false;

        // SmartRawBase and PixelLayer MUST still accept retouch strokes.
        state.selected_layer_id = Some(state.doc.layers[0].id.clone());
        state.begin_or_apply_retouch_stroke(
            RetouchStrokeKind::Dodge {
                range: ToneRange::Midtones,
                exposure: 0.4,
            },
            [0.5, 0.5],
        );
        assert_eq!(state.doc.retouch_strokes.len(), 1);
    }

    #[test]
    fn cropped_canvas_maps_pointer_uv_to_base_space_and_keeps_selection_aligned() {
        let mut state = ComposeWorkspaceState::new();
        let w = 64u32;
        let h = 48u32;
        // Distinct quadrants so we can verify base-space alignment cleanly.
        let mut base = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let p = ((y * w + x) * 4) as usize;
                let (r, g, b) = if x < w / 2 {
                    (220, 40, 40)
                } else {
                    (40, 60, 220)
                };
                base[p] = r;
                base[p + 1] = g;
                base[p + 2] = b;
                base[p + 3] = 255;
            }
        }
        state.set_base_rgba8(w, h, base, None, 1);

        // Apply non-identity crop + straighten.
        state.doc.canvas.crop_uv = Some([0.25, 0.25, 0.75, 0.75]);
        state.doc.canvas.straighten_deg = 12.0;
        state.mark_doc_dirty();

        let img_rect = Rect::from_min_size(pos2(100.0, 50.0), vec2(320.0, 240.0));
        state.active_tool = ComposeTool::PaintBrush;

        // Pointer UV mapping must match rawr_gpu::cropped_uv_to_base_uv and round-trip through base_uv_to_screen.
        let screen_pt = pos2(180.0, 110.0); // raw display UV = [0.25, 0.25]
        let mapped_base = state.pointer_screen_to_base_uv(screen_pt, img_rect);
        let expected_base = rawr_gpu::cropped_uv_to_base_uv([0.25, 0.25], w, h, &state.doc.canvas);
        assert!((mapped_base[0] - expected_base[0]).abs() < 1e-5);
        assert!((mapped_base[1] - expected_base[1]).abs() < 1e-5);
        let back_screen = state.base_uv_to_screen(mapped_base, img_rect);
        assert!(
            back_screen.distance(screen_pt) < 1e-2,
            "base_uv_to_screen must invert pointer_screen_to_base_uv: {:?} vs {:?}",
            back_screen,
            screen_pt
        );

        // While Crop tool is active, pointer UVs stay in raw display [0..1] space.
        state.active_tool = ComposeTool::Crop;
        let crop_uv = state.pointer_screen_to_base_uv(screen_pt, img_rect);
        assert!((crop_uv[0] - 0.25).abs() < 1e-5 && (crop_uv[1] - 0.25).abs() < 1e-5);
        state.active_tool = ComposeTool::PaintBrush;

        // Uncropped composite stays full base resolution (64x48) while cropped composite & PSD are (32x24).
        let (uw, uh, uncropped_rgba) = state
            .current_uncropped_composite_rgba8(None)
            .expect("uncropped composite");
        assert_eq!((uw, uh), (w, h));
        assert_eq!(uncropped_rgba.len(), (w * h * 4) as usize);

        let (cw, ch, cropped_rgba) = state
            .current_composite_rgba8(None)
            .expect("cropped composite");
        assert_eq!((cw, ch), (32, 24));
        assert_eq!(cropped_rgba.len(), (32 * 24 * 4) as usize);

        let (pw, ph, psd_layers, merged_rgb8) = state
            .render_layers_for_psd()
            .expect("cropped PSD extraction");
        assert_eq!((pw, ph), (32, 24));
        assert!(!psd_layers.is_empty());
        assert_eq!(merged_rgb8.len(), (32 * 24 * 3) as usize);

        // Color Range selection & Layer via Copy & Freq Sep must stay in base (64x48) dimensions!
        state.apply_color_range_from_rgb([220, 40, 40]);
        let sel = state.selection.as_ref().expect("color range selection");
        assert_eq!((sel.width, sel.height), (w, h));

        state.layer_via_copy();
        let copy_layer = state.doc.layers.last().expect("copy layer");
        match &copy_layer.kind {
            ComposeLayerKind::PixelLayer { width, height, .. } => {
                assert_eq!((*width, *height), (w, h));
            }
            other => panic!("expected PixelLayer from layer_via_copy, got {:?}", other),
        }

        state.apply_frequency_separation();
        let high_layer = state.doc.layers.last().expect("fs high layer");
        match &high_layer.kind {
            ComposeLayerKind::PixelLayer { width, height, .. } => {
                assert_eq!((*width, *height), (w, h));
            }
            other => panic!("expected PixelLayer from freq sep, got {:?}", other),
        }
    }

    #[test]
    fn pixel_layer_clone_under_selection_records_continuous_stroke_with_mask() {
        let mut state = ComposeWorkspaceState::new();
        let w = 64u32;
        let h = 64u32;
        // Three vertical color bands: [0..0.25) red, [0.25..0.50) green, [0.50..1.0) blue.
        let mut base = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let p = ((y * w + x) * 4) as usize;
                if x < w / 4 {
                    base[p] = 230;
                    base[p + 1] = 20;
                    base[p + 2] = 20;
                } else if x < w / 2 {
                    base[p] = 20;
                    base[p + 1] = 230;
                    base[p + 2] = 30;
                } else {
                    base[p] = 20;
                    base[p + 1] = 30;
                    base[p + 2] = 200;
                }
                base[p + 3] = 255;
            }
        }
        state.set_base_rgba8(w, h, base, None, 1);
        state.add_blank_pixel_layer();
        state.sample_all_layers = true;
        state.brush_radius_uv = 0.08;
        state.brush_hardness = 1.0;
        state.brush_opacity = 1.0;

        // Restrict selection to bottom-right quadrant [0.5..1.0, 0.5..1.0].
        let sel = SelectionState::from_rect_marquee(w, h, [0.5, 0.5, 1.0, 1.0], 0.0);
        state.apply_selection_candidate(sel);

        // Clone starting at source [0.10, 0.25] (red band) with anchor [0.45, 0.65] -> [0.60, 0.65] -> [0.75, 0.65].
        // Because anchor stays pinned at points_uv[0] = 0.45 (offset = -0.35), destination x = 0.70 samples
        // x = 0.70 - 0.35 = 0.35 (GREEN band!), whereas a broken stateless segment reset would sample RED!
        state.begin_or_apply_retouch_stroke(
            RetouchStrokeKind::CloneStamp {
                source_uv: [0.10, 0.25],
                opacity: 1.0,
            },
            [0.45, 0.65],
        );
        state.extend_or_apply_retouch_stroke([0.60, 0.65]);
        state.extend_or_apply_retouch_stroke([0.75, 0.65]);

        assert_eq!(
            state.doc.retouch_strokes.len(),
            1,
            "PixelLayer CloneStamp under selection must record one continuous RetouchStroke"
        );
        let stroke = &state.doc.retouch_strokes[0];
        assert_eq!(state.active_stroke_id, Some(stroke.id));
        assert_eq!(stroke.points_uv.len(), 3);
        assert_eq!(stroke.points_uv[0], [0.45, 0.65]);
        assert!(
            stroke.selection_mask.is_some(),
            "RetouchStroke must capture active selection_mask"
        );

        let (_, _, comp) = state.current_composite_rgba8(None).expect("composite");
        // Inside selection at (0.70, 0.65) -> cloned GREEN from [0.35, 0.25] (proving continuous anchor offset!)
        let inside_x = (0.70 * w as f32) as usize;
        let inside_y = (0.65 * h as f32) as usize;
        let p_in = (inside_y * w as usize + inside_x) * 4;
        assert!(
            comp[p_in] < 60 && comp[p_in + 1] > 180 && comp[p_in + 2] < 80,
            "expected green cloned pixel proving continuous anchor offset inside selection, got {:?}",
            &comp[p_in..p_in + 4]
        );
        // Outside selection at (0.45, 0.65): MUST stay original green (NOT overwritten with red from [0.10, 0.25]!)
        let out_clone_x = (0.45 * w as f32) as usize;
        let out_clone_y = (0.65 * h as f32) as usize;
        let p_out_clone = (out_clone_y * w as usize + out_clone_x) * 4;
        assert!(
            comp[p_out_clone] < 60 && comp[p_out_clone + 1] > 180,
            "CloneStamp outside selection_mask must be clipped, got {:?}",
            &comp[p_out_clone..p_out_clone + 4]
        );

        // Mode C red paint stroke across selection on SmartRawBase must also capture selection_mask and clip!
        state.active_stroke_id = None;
        state.selected_layer_id = Some(state.doc.layers[0].id.clone());
        state.fg_color = [1.0, 0.0, 0.0, 1.0];
        state.apply_paint_or_erase_segment([0.35, 0.65], [0.70, 0.65], false);
        assert_eq!(state.doc.retouch_strokes.len(), 2);
        assert!(state.doc.retouch_strokes[1].selection_mask.is_some());

        let (_, _, comp2) = state.current_composite_rgba8(None).expect("composite2");
        let out_x = (0.35 * w as f32) as usize;
        let out_y = (0.65 * h as f32) as usize;
        let p_out = (out_y * w as usize + out_x) * 4;
        assert!(
            comp2[p_out] < 60 && comp2[p_out + 1] > 180,
            "Mode C stroke outside selection_mask must be clipped, got {:?}",
            &comp2[p_out..p_out + 4]
        );
    }

    #[test]
    fn layer_group_move_into_group_nests_visually_in_tree_order() {
        let mut state = ComposeWorkspaceState::new();
        let w = 16u32;
        let h = 16u32;
        state.set_base_rgba8(w, h, synthetic_rgba8(w, h), None, 1);
        let base_id = state.doc.layers[0].id.clone();

        state.add_blank_pixel_layer();
        let a_id = state.selected_layer_id.clone().unwrap();
        state.add_group_layer();
        let g_id = state.selected_layer_id.clone().unwrap();
        // Add B and C at top level (clear parent_group_id so they sit above Group).
        state.add_blank_pixel_layer();
        let b_id = state.selected_layer_id.clone().unwrap();
        state.doc.layers.last_mut().unwrap().parent_group_id = None;
        state.add_solid_fill_layer();
        let c_id = state.selected_layer_id.clone().unwrap();
        state.doc.layers.last_mut().unwrap().parent_group_id = None;

        // Move B (currently above Group G) into Group G.
        state.selected_layer_id = Some(b_id.clone());
        state.move_selected_into_group();

        let b_pos = state.doc.layers.iter().position(|l| l.id == b_id).unwrap();
        let g_pos = state.doc.layers.iter().position(|l| l.id == g_id).unwrap();
        assert_eq!(
            state.doc.layers[b_pos].parent_group_id.as_deref(),
            Some(g_id.as_str())
        );
        assert_eq!(
            b_pos + 1,
            g_pos,
            "moved child must be relocated immediately before its Group index"
        );

        let panel_ids: Vec<&str> =
            rawr_gpu::compose_layer_tree_order_bottom_to_top(&state.doc.layers)
                .into_iter()
                .rev()
                .map(|i| state.doc.layers[i].id.as_str())
                .collect();
        assert_eq!(
            panel_ids,
            vec![
                c_id.as_str(),
                g_id.as_str(),
                b_id.as_str(),
                a_id.as_str(),
                base_id.as_str()
            ],
            "Layers panel tree order must nest B directly underneath Group G"
        );

        // Move A (currently below Group G) into Group G too.
        state.selected_layer_id = Some(a_id.clone());
        state.move_selected_into_group();
        let panel_ids_2: Vec<&str> =
            rawr_gpu::compose_layer_tree_order_bottom_to_top(&state.doc.layers)
                .into_iter()
                .rev()
                .map(|i| state.doc.layers[i].id.as_str())
                .collect();
        assert_eq!(
            panel_ids_2,
            vec![
                c_id.as_str(),
                g_id.as_str(),
                a_id.as_str(),
                b_id.as_str(),
                base_id.as_str()
            ],
            "both grouped children must nest directly underneath Group G"
        );
    }

    #[test]
    fn compose_view_wave2b_thumb_keys_quick_mask_dirty_crop_guides_and_release_vram() {
        let mut state = ComposeWorkspaceState::new();
        let w = 32u32;
        let h = 24u32;
        state.set_base_rgba8(w, h, synthetic_rgba8(w, h), None, 1);
        state.add_blank_pixel_layer();
        state.add_adjustment_layer(ComposeAdjustment::BrightnessContrast {
            brightness: 0.1,
            contrast: 0.05,
        });

        let ctx = egui::Context::default();
        let run_frame = |state: &mut ComposeWorkspaceState| {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| {
                let c = ui.ctx().clone();
                let _ = state.show(&c, ui, None);
            });
            output.textures_delta.clear();
        };

        // Initial render populates preview, last_composite_rgba8, and per-layer thumbnails.
        run_frame(&mut state);
        assert!(state.preview_tex.is_some());
        assert_eq!(state.last_composite_rgba8.len(), (w * h * 4) as usize);
        assert!(state.pending_undo.is_none());

        // P2-1: Adding ruler guides alone must NOT mark canvas_view_is_cropped().
        state.doc.canvas.guides_h.push(0.5);
        state.doc.canvas.guides_v.push(0.25);
        assert!(
            !state.canvas_view_is_cropped(),
            "ruler guides alone must not trigger crop coordinate transforms"
        );

        // P1-2: Per-layer thumbnail cache keys stay stable for unchanged SmartRawBase & PixelLayer
        // when editing an Adjustment layer's opacity.
        let base_key_before = (state.layer_thumb_content_hash(0), state.base_revision);
        let pix_key_before = (state.layer_thumb_content_hash(1), state.base_revision);
        state.doc.layers[2].opacity = 0.42;
        state.mark_doc_dirty();
        assert_eq!(
            (state.layer_thumb_content_hash(0), state.base_revision),
            base_key_before,
            "SmartRawBase thumbnail key must not change when Adjustment opacity changes"
        );
        assert_eq!(
            (state.layer_thumb_content_hash(1), state.base_revision),
            pix_key_before,
            "PixelLayer thumbnail key must not change when Adjustment opacity changes"
        );

        // P1-2 / Gap Review #3: mark_doc_dirty() must NOT dirty quick_mask_dirty;
        // entering Crop tool and toggling show_before_raw MUST dirty quick_mask_dirty.
        state.quick_mask_dirty = false;
        state.mark_doc_dirty();
        assert!(
            !state.quick_mask_dirty,
            "mark_doc_dirty() must not eagerly invalidate quick_mask_dirty"
        );
        state.active_tool = ComposeTool::Crop;
        run_frame(&mut state);
        assert!(
            state.quick_mask_dirty,
            "entering Crop tool must mark quick_mask_dirty"
        );

        // P1-3: release_gpu_resources() frees preview/quick_mask textures, thumb_cache,
        // last_composite_rgba8 buffer capacity, and marks dirty for lazy rebuild.
        state.release_gpu_resources();
        assert!(state.preview_tex.is_none());
        assert!(state.quick_mask_tex.is_none());
        assert!(state.thumb_cache.is_empty());
        assert!(state.last_composite_rgba8.is_empty());
        assert_eq!(state.last_composite_rgba8.capacity(), 0);
        assert!(state.dirty);
        assert!(state.tex_dirty);
        assert!(state.quick_mask_dirty);
        assert!(!state.renderer.is_gpu_initialized());

        // Wave 2A: modal_open suppresses keyboard shortcuts; thumb_cache prunes deleted layers
        // and reuses TextureHandle in-place; clear_session_buffers & invalidate_base_revision work.
        state.set_base_rgba8(8, 8, vec![128u8; 8 * 8 * 4], None, 2);
        let rev_before = state.renderer.base_revision();
        state.invalidate_base_revision();
        assert_eq!(state.renderer.base_revision(), rev_before.wrapping_add(1));

        state.add_blank_pixel_layer();
        let pix_id = state.selected_layer_id.clone().unwrap();
        run_frame(&mut state);
        let tid_before = state.thumb_cache.get(&pix_id).map(|(_, t)| t.id());
        assert!(tid_before.is_some());
        state.invalidate_layer_thumb(&pix_id);
        assert!(state.thumb_cache.contains_key(&pix_id));
        run_frame(&mut state);
        assert_eq!(
            state.thumb_cache.get(&pix_id).map(|(_, t)| t.id()),
            tid_before,
            "thumbnail texture handle must be reused via TextureHandle::set"
        );

        state.delete_selected_layer();
        assert!(
            !state.thumb_cache.contains_key(&pix_id),
            "deleted layer thumbnail must be pruned from thumb_cache"
        );

        state.active_tool = ComposeTool::MoveTransform;
        state.modal_open = true;
        let mut key_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
            events: vec![egui::Event::Key {
                key: Key::B,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            }],
            ..Default::default()
        };
        ctx.run_ui(key_input.clone(), |ui| {
            let _ = state.show(&ctx, ui, None);
        })
        .textures_delta
        .clear();
        assert_eq!(
            state.active_tool,
            ComposeTool::MoveTransform,
            "modal_open must suppress Compose keyboard shortcuts"
        );
        state.modal_open = false;
        key_input.time = Some(1.0);
        ctx.run_ui(key_input, |ui| {
            let _ = state.show(&ctx, ui, None);
        })
        .textures_delta
        .clear();
        assert_eq!(state.active_tool, ComposeTool::PaintBrush);

        state.clear_session_buffers();
        assert!(state.base_rgba8.is_empty());
        assert!(state.thumb_cache.is_empty());
        assert!(state.preview_tex.is_none());
        assert_eq!(state.history.len(), 1);
        assert_eq!(state.history_cursor, 0);
        assert!(state.pending_undo.is_none());
    }

    #[test]
    fn generative_fill_result_creates_layer_and_switches_variants_with_undo() {
        let mut state = ComposeWorkspaceState::new();
        let (w, h) = (8u32, 8u32);
        let base = vec![128u8; (w * h * 4) as usize];
        state.set_base_rgba8(w, h, base, None, 1);

        let v0 = vec![20u8; (w * h * 4) as usize];
        let v1 = vec![220u8; (w * h * 4) as usize];
        state.apply_generative_fill_result(
            "alpine lake reflection".to_owned(),
            "blurry".to_owned(),
            "ONNX Realistic Vision V5.1".to_owned(),
            20,
            7.5,
            w,
            h,
            vec![(42, v0), (43, v1)],
        );

        let idx = state.selected_layer_index().expect("new layer selected");
        assert!(state.doc.layers[idx].name.starts_with("Gen Fill:"));
        let gf = state.doc.layers[idx]
            .generative_fill
            .as_ref()
            .expect("generative_fill metadata present");
        assert_eq!(gf.active_variant, 0);
        assert_eq!(gf.variants.len(), 2);

        state.commit_pending_undo();
        assert!(state.doc.layers[idx].select_generative_fill_variant(1));
        state.push_history_entry("Switch Generative Fill Variant");
        assert_eq!(
            state.doc.layers[idx]
                .generative_fill
                .as_ref()
                .unwrap()
                .active_variant,
            1
        );

        assert!(state.undo());
        let idx_after_undo = state.selected_layer_index().unwrap();
        assert_eq!(
            state.doc.layers[idx_after_undo]
                .generative_fill
                .as_ref()
                .unwrap()
                .active_variant,
            0
        );
    }
}
