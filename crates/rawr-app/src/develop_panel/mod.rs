//! Complete Develop Inspector UI (Phases 2, 3, and 4):
//! - Live GPU histogram, EXIF strip and photo status
//! - Edit tab with collapsible darkroom sections (Profile/LUT/DCP, WB, Light,
//!   Presence, Tone Curve, OKLCH HSL Mixer, 3-Way Color Grading, B&W, Detail,
//!   Optics & Geometry, Effects & Calibration)
//! - Masks tab (Linear, Radial, Brush, Luminance Range, Color Range + boolean ops + local adjustments)
//! - Heal tab (Seamless Heal / Clone tool + Visualize Sensor Spots overlay)
//! - Presets tab (Curated built-in, user-saved, and imported `.xmp` / `.lrtemplate` looks with Amount scaling and live hover preview)
//! - Versions tab (Virtual Copies, Named Snapshots, and Quick/Selective Batch Folder Sync)

pub(crate) mod cards;
mod edit_anchors;
mod edit_basic;
mod edit_color;
mod edit_detail;
mod edit_optics;
mod edit_relight;
mod edit_transform_effects;
mod heal_tab;
mod histogram;
mod masks_adjust;
mod masks_ai;
mod masks_components;
mod masks_depth;
pub(crate) mod masks_inspector;
mod masks_live;
mod masks_subject;
mod masks_tab;
mod onnx_drawer;
mod photo_metadata;
mod presets_tab;
mod sections;
pub(crate) use sections::reset_section;
mod state;
mod toolbar;
mod versions_tab;

#[cfg(test)]
mod tests;

pub(crate) use presets_tab::render_preset_amount_row;
pub use state::{
    ActiveCanvasTool, DetectedPersonUi, DevelopPanelOutput, DevelopPanelState, DevelopTab,
    RelightAction, TatTarget,
};

use crate::i18n::tr;
use crate::theme;
use egui::{Margin, Ui, Vec2};
use rawr_core::{EditRecipe, PhotoMetadata, SidecarDocument};
use rawr_gpu::{GpuHistogram, OverlayOptions};
use rawr_optics::{LensDatabase, OpticsMatchInfo};

const MAX_LOCAL_MASKS: usize = 16;
pub const MAX_SPOTS: usize = 32;

/// Borrowed context for rendering the Edit tab and its Basic section without
/// exceeding Clippy's parameter threshold.
struct EditTabCtx<'a> {
    compact: bool,
    state: &'a mut DevelopPanelState,
    recipe: &'a mut EditRecipe,
    sidecar: &'a SidecarDocument,
    metadata: Option<&'a PhotoMetadata>,
    active_tool: &'a mut ActiveCanvasTool,
    has_lut: bool,
    has_dcp: bool,
    lens_db: &'a LensDatabase,
    optics_info: &'a OpticsMatchInfo,
    out: &'a mut DevelopPanelOutput,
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
    let height = ui.available_height();
    // At 700p the top bar and filmstrip leave about 540 points for the inspector.
    let compact = height < 654.0;
    let mut rail = egui::Frame::new()
        .fill(theme::BG_PANEL)
        .inner_margin(Margin {
            bottom: 0,
            ..Margin::same(cards::RAIL_PAD)
        })
        .begin(ui);
    let inner = &mut rail.content_ui;
    cards::card(inner, |ui| {
        let hist_id = ui.make_persistent_id("rawr_histogram_open");
        let mut open = ui.data(|data| data.get_temp(hist_id).unwrap_or(true));
        let (_, header) = ui.allocate_space(Vec2::new(
            ui.available_width(),
            if compact { 20.0 } else { 22.0 },
        ));
        if cards::disclosure(ui, hist_id, header, tr("Histogram"), open, 11.5) {
            open = !open;
            ui.data_mut(|data| data.insert_temp(hist_id, open));
        }
        if open {
            cards::divider(ui, header);
            // Reserve room for Basic and the footer before growing the graph.
            let reserved = if compact { 507.0 } else { 615.0 };
            let plot_height = (height - reserved).clamp(44.0, 96.0);
            egui::Frame::new()
                .inner_margin(Margin {
                    top: 3,
                    ..Margin::symmetric(5, 0)
                })
                .show(ui, |ui| {
                    histogram::render_interactive_histogram(
                        ui,
                        state,
                        recipe,
                        hist,
                        overlays,
                        &mut out,
                        plot_height,
                    );
                });
            if let Some(meta) = metadata {
                photo_metadata::render_exif_card(ui, meta);
            }
        }
        photo_metadata::render_photo_status(ui, state, sidecar, &mut out);
    });
    inner.add_space(5.0);
    toolbar::render_tool_strip(inner, state, recipe, overlays, active_tool, &mut out);
    inner.add_space(5.0);

    let scroll_h = (inner.available_height() - cards::FOOTER_HEIGHT).max(0.0);
    egui::ScrollArea::vertical()
        .id_salt(("rawr_develop_inspector_scroll", state.active_tab as u8))
        .max_height(scroll_h)
        .min_scrolled_height(0.0)
        .auto_shrink([false, false])
        .show(inner, |ui| {
            if state.active_tab != DevelopTab::Edit {
                ui.spacing_mut().item_spacing = spacing;
            }
            match state.active_tab {
                DevelopTab::Edit => {
                    let mut edit_ctx = EditTabCtx {
                        compact,
                        state,
                        recipe,
                        sidecar,
                        metadata,
                        active_tool,
                        has_lut,
                        has_dcp,
                        lens_db,
                        optics_info,
                        out: &mut out,
                    };
                    render_edit_tab(ui, &mut edit_ctx);
                }
                DevelopTab::Masks => {
                    masks_tab::render_masks_tab(ui, state, recipe, overlays, active_tool, &mut out);
                }
                DevelopTab::Heal => {
                    heal_tab::render_heal_tab(
                        ui,
                        state,
                        recipe,
                        sidecar,
                        overlays,
                        active_tool,
                        &mut out,
                    );
                }
                DevelopTab::Presets => {
                    presets_tab::render_presets_tab(ui, state, recipe, &mut out);
                }
                DevelopTab::History => {
                    versions_tab::render_versions_tab(ui, state, sidecar, has_clipboard, &mut out);
                }
            }
        });

    rail.end(ui);
    toolbar::render_develop_footer(ui, recipe, has_clipboard, &mut out);
    ui.spacing_mut().item_spacing = spacing;

    out
}

fn render_edit_tab(ui: &mut Ui, ctx: &mut EditTabCtx<'_>) {
    edit_basic::render_crop_banner(ui, ctx.recipe, ctx.metadata, ctx.active_tool, ctx.out);
    edit_basic::render_basic_section(ui, ctx);
    edit_relight::render(ui, ctx);
    edit_color::render_tone_curve_section(ui, ctx.state, ctx.recipe, ctx.active_tool, ctx.out);
    edit_color::render_hsl_section(ui, ctx.state, ctx.recipe, ctx.active_tool, ctx.out);
    edit_color::render_point_color_section(ui, ctx.state, ctx.recipe, ctx.active_tool, ctx.out);
    edit_anchors::render(ui, ctx);
    edit_color::render_color_grading_section(ui, ctx.state, ctx.recipe, ctx.out);
    edit_color::render_bw_mix_section(ui, ctx.state, ctx.recipe, ctx.out);
    edit_detail::render_detail_section(ui, ctx.state, ctx.recipe, ctx.sidecar, ctx.out);
    edit_optics::render_lens_blur_section(ui, ctx.state, ctx.recipe, ctx.active_tool, ctx.out);
    edit_optics::render_lens_corrections_section(
        ui,
        ctx.state,
        ctx.recipe,
        ctx.lens_db,
        ctx.optics_info,
        ctx.out,
    );
    edit_transform_effects::render_transform_section(
        ui,
        ctx.state,
        ctx.recipe,
        ctx.metadata,
        ctx.active_tool,
        ctx.out,
    );
    edit_transform_effects::render_effects_section(ui, ctx.state, ctx.recipe, ctx.out);
    edit_transform_effects::render_calibration_section(ui, ctx.state, ctx.recipe, ctx.out);
    edit_transform_effects::render_utility_actions(ui, ctx.out);
}
