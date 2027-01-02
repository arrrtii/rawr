use super::raster_ops::f32_to_u8;
use super::{ComposeTool, ComposeViewOutput, ComposeWorkspaceState, DodgeBurnMode};
use crate::i18n::tr;
use crate::theme;
use egui::{Align, Color32, Layout, RichText, Ui, Vec2};
use rawr_core::{LayerTransform, LiquifyTool, ToneRange, VectorPath};
use rawr_gpu::SelectionOp;

impl ComposeWorkspaceState {
    pub(super) fn render_top_options_bar(&mut self, ui: &mut Ui, out: &mut ComposeViewOutput) {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.spacing_mut().slider_width = 60.0;

        ui.horizontal_centered(|ui| {
            let (icon_rect, icon_resp) =
                ui.allocate_exact_size(Vec2::splat(20.0), egui::Sense::hover());
            super::tool_icons::paint_tool_icon(
                ui.painter(),
                icon_rect.center(),
                self.active_tool,
                theme::ACCENT_COPPER,
                0.92,
            );
            icon_resp.on_hover_text(format!(
                "{} ({})",
                tr(self.active_tool.label()),
                self.active_tool.shortcut()
            ));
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
                        super::eyedropper::edit_paint_color(ui, &mut self.fg_color);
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
                    super::eyedropper::edit_paint_color(ui, &mut self.fg_color);
                    ui.label(
                        RichText::new(tr("Drag vector on canvas"))
                            .size(10.0)
                            .color(theme::TEXT_MUTED),
                    );
                }
                ComposeTool::PaintBucket => {
                    super::eyedropper::edit_paint_color(ui, &mut self.fg_color);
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
                    super::eyedropper::edit_paint_color(ui, &mut self.fg_color);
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
                    super::eyedropper::edit_paint_color(ui, &mut self.fg_color);
                    ui.label(
                        RichText::new(tr("Drag to draw"))
                            .size(10.0)
                            .color(theme::TEXT_MUTED),
                    );
                }
                ComposeTool::Eyedropper => {
                    super::eyedropper::edit_paint_color(ui, &mut self.fg_color);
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
}
