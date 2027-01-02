//! Non-destructive **Compose** Pixel & Layer Studio UI module for `rawr`.
//!
//! Provides a compact darkroom layer studio that fits cleanly at both `1024x700`
//! (laptop) and `1440x900` (desktop) with zero idle GPU overhead:
//! - Top tool options bar (30px) with active tool controls, selection ops, view toggles,
//!   Rulers/Guides, Undo/Redo, and live composite timing readout.
//! - Labeled tool rail housing all 19 studio tools (`V`, `M`, `L`, `A`, `W`,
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

mod canvas;
mod canvas_gestures;
mod canvas_overlays;
mod canvas_strokes;
mod canvas_transform;
mod compositor_history;
mod eyedropper;
mod gen_fill_bar;
mod inspector;
mod inspector_adjustments;
mod inspector_curves_gradient;
mod inspector_effects;
mod inspector_layer_editors;
mod inspector_layers;
mod inspector_props;
mod layer_ops;
mod live_masks;
pub(crate) use live_masks::LiveMaskRequest;
mod layer_thumbs;
mod raster_ops;
mod selection_crop_ops;
mod shortcuts;
mod state;
mod tool_icons;
mod tool_rail;
mod top_bar;
mod types;

#[cfg(test)]
mod tests;

pub use types::{
    ComposeAiMaskKind, ComposeGenerativeFillRequest, ComposeTool, ComposeViewOutput, DodgeBurnMode,
};

use crate::theme;
use egui::{Margin, Stroke, TextureHandle, Ui, Vec2};
use rawr_ai::GenerativeFillModelId;
use rawr_core::{ComposeDocument, LayerTransform, LiquifyTool, ToneRange, VectorPath};
use rawr_gpu::{ComposeRenderer, SelectionOp, SelectionState};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Duration;
use types::{CropDragHandle, TransformDragHandle};

const TOPBAR_HEIGHT: f32 = 30.0;
const TOOL_RAIL_WIDTH: f32 = 168.0;
const INSPECTOR_WIDTH: f32 = 276.0;

/// Interactive state and lazy GPU/CPU compositor for the **Compose** workspace.
pub struct ComposeWorkspaceState {
    pub(crate) live_masks: live_masks::LiveMasks,
    pub doc: ComposeDocument,
    pub selected_layer_id: Option<String>,
    pub active_tool: ComposeTool,
    pub tool_order: [ComposeTool; 19],
    pub compact_tools: bool,
    pub hide_tools: bool,
    pub hide_inspector: bool,
    pub float_inspector: bool,
    held_tool: Option<(ComposeTool, ComposeTool, f64)>,
    pub edit_mask_mode: bool,
    pub doc_dirty_since_save: bool,
    has_persisted_sidecar: bool,
    pub sidecar_load_error: Option<String>,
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
    pub(crate) history: Vec<(String, ComposeDocument)>,
    history_cursor: usize,
    pub(crate) pending_undo: Option<(String, ComposeDocument)>,

    // Base RAW image & lazy compositor cache
    base_width: u32,
    base_height: u32,
    base_rgba8: std::sync::Arc<Vec<u8>>,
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

        // 2. Tool icons, translated names and keyboard shortcuts
        if !self.hide_tools {
            egui::Panel::left("rawr_compose_tool_rail")
                .exact_size(if self.compact_tools {
                    52.
                } else {
                    TOOL_RAIL_WIDTH
                })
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
        }
        if !self.hide_inspector && self.float_inspector {
            egui::Window::new(crate::i18n::tr("Compose Inspector"))
                .id(egui::Id::unique("compose_float"))
                .default_width(INSPECTOR_WIDTH)
                .default_height(610.)
                .min_width(INSPECTOR_WIDTH)
                .show(ctx, |ui| self.render_right_inspector(ctx, ui, &mut out));
        } else if !self.hide_inspector {
            egui::Panel::right("rawr_compose_inspector")
                .default_size(INSPECTOR_WIDTH)
                .size_range(INSPECTOR_WIDTH..=520.)
                .resizable(true)
                .frame(
                    egui::Frame::new()
                        .fill(theme::BG_PANEL)
                        .inner_margin(Margin::symmetric(8, 6))
                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
                )
                .show(ui, |ui| {
                    self.render_right_inspector(ctx, ui, &mut out);
                });
        }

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
            .frame(egui::Frame::new().fill(theme::appearance(ui).canvas()))
            .show(ui, |ui| {
                self.render_center_canvas(ctx, ui, gpu);
            });

        out
    }
}
