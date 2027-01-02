//! Masks tab orchestration: mask creation, overlay toggles, Adaptive Portrait
//! suite amount scaling, mask layer list, and selected mask opacity.

use super::MAX_LOCAL_MASKS;
use super::masks_adjust::render_local_adjustments;
use super::masks_ai::{
    render_ai_masks_section, render_auto_retouch_section, render_object_prompt_bar,
    render_stale_ai_masks_banner,
};
use super::masks_components::{render_ai_mask_refine, render_mask_components};
use super::onnx_drawer::render_onnx_models_drawer;
use super::state::{ActiveCanvasTool, DevelopPanelOutput, DevelopPanelState};
use crate::i18n::tr;
use crate::theme;
use crate::widgets::{self, TrackStyle};
use egui::{CornerRadius, Stroke, Ui};
use rawr_core::{EditRecipe, LocalAdjustments, LocalMask, MaskCombineOp, SubMask};
use rawr_gpu::OverlayOptions;

#[derive(Clone, Copy)]
pub(super) enum NewMask {
    Linear,
    Radial,
    Brush,
    Luma,
    Color,
}

pub(super) fn create_mask(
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
        id: LocalMask::fresh_id(),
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

pub(super) fn render_masks_tab(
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

    let at_limit = recipe.masks.len() >= MAX_LOCAL_MASKS;
    render_ai_masks_section(ui, state, recipe, active_tool, out);
    render_object_prompt_bar(ui, state, *active_tool, out);
    render_stale_ai_masks_banner(ui, recipe, state.ai_busy_label.is_some(), out);
    render_auto_retouch_section(ui, state, recipe, out);
    render_onnx_models_drawer(ui, state, out);

    widgets::section_header(ui, tr("Create New Mask"));
    ui.add_enabled_ui(!at_limit && state.ai_busy_label.is_none(), |ui| {
        ui.horizontal_wrapped(|ui| {
            if ui
                .button(tr("Edit Object"))
                .on_hover_text(tr("Click a region for local adjustments (Shift+E)"))
                .clicked()
            {
                out.edit_object = Some(false);
            }
            if ui.button(tr("Replace Color")).clicked() {
                out.edit_object = Some(true);
            }
        });
    });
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
                            .add_enabled(
                                !recipe
                                    .masks
                                    .iter()
                                    .any(|m| m.references(&recipe.masks[idx].id)),
                                egui::Button::new("x").small(),
                            )
                            .on_disabled_hover_text(tr("Remove or detach dependent links first."))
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
                | ActiveCanvasTool::MaskDepth(_)
                | ActiveCanvasTool::MatteBackground { .. }
                | ActiveCanvasTool::RefineEdge { .. }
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

    if super::masks_live::show(ui, state, recipe, overlays, active_tool, out, sel_idx) {
        return;
    }
    let mask = &mut recipe.masks[sel_idx];
    super::masks_inspector::show(ui, state, mask, sel_idx, active_tool, overlays, out);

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

    render_mask_components(ui, state, mask, sel_idx, active_tool, overlays, out);
    render_ai_mask_refine(ui, mask, out);
    render_local_adjustments(ui, &mut mask.adjustments, out);
}
