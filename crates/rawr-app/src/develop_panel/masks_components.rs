//! Selected mask sub-mask composition list (Linear, Radial, Brush, Luminance
//! Range, Color Range, and Raster components) and AI raster mask refinement.

use super::state::{ActiveCanvasTool, DevelopPanelOutput, DevelopPanelState};
use crate::i18n::tr;
use crate::theme;
use crate::widgets::{self, TrackStyle};
use egui::{Color32, CornerRadius, Stroke, StrokeKind, Ui, Vec2};
use rawr_core::{LocalMask, MaskCombineOp, SubMask};

pub(super) fn render_mask_components(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    mask: &mut LocalMask,
    sel_idx: usize,
    active_tool: &mut ActiveCanvasTool,
    out: &mut DevelopPanelOutput,
) {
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
}

pub(super) fn render_ai_mask_refine(
    ui: &mut Ui,
    mask: &mut LocalMask,
    out: &mut DevelopPanelOutput,
) {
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
