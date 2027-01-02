use super::{ComposeAiMaskKind, ComposeTool, ComposeViewOutput, ComposeWorkspaceState};
use crate::i18n::tr;
use crate::theme;
use crate::widgets::{self, TrackStyle};
use egui::{
    Align2, Color32, CornerRadius, FontId, Margin, RichText, ScrollArea, Sense, Stroke, Ui, pos2,
    vec2,
};

impl ComposeWorkspaceState {
    pub(super) fn render_right_inspector(
        &mut self,
        ctx: &egui::Context,
        ui: &mut Ui,
        out: &mut ComposeViewOutput,
    ) {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 4.;
            ui.menu_button(tr("File"), |ui| {
                Self::document_actions(ui, out);
                if !out.is_empty() {
                    ui.close();
                }
            });
            for (name, mask, quick) in [
                ("Layer", false, false),
                ("Layer Mask", true, false),
                ("Quick Mask", false, true),
            ] {
                if ui
                    .selectable_label(
                        self.edit_mask_mode == mask && self.quick_mask_mode == quick,
                        tr(name),
                    )
                    .clicked()
                {
                    self.edit_mask_mode = mask;
                    self.quick_mask_mode = quick;
                    self.quick_mask_dirty = true;
                }
            }
        });
        ui.separator();
        ScrollArea::vertical()
            .id_salt("compose_layers")
            .max_height((ui.available_height() * 0.55).max(85.))
            .auto_shrink([false, true])
            .show(ui, |ui| self.render_layers_panel(ctx, ui, out));
        ui.separator();
        ScrollArea::vertical()
            .id_salt("compose_details")
            .auto_shrink([false, false])
            .show(ui, |ui| self.render_layer_sections(ui, out));
    }

    pub(crate) fn document_actions(ui: &mut Ui, out: &mut ComposeViewOutput) {
        for (name, action) in [
            ("Save .rawrcomp layer sidecar", &mut out.save_rawrcomp),
            ("Import multi-layer PSD", &mut out.import_psd),
            ("Export multi-layer PSD", &mut out.export_multilayer_psd),
            (
                "Focus stack selected bracket photos into Linear DNG",
                &mut out.open_focus_stack,
            ),
            ("Export flattened composite", &mut out.export_flattened),
            ("Release Compose GPU memory", &mut out.release_gpu_memory),
        ] {
            if ui.button(tr(name)).clicked() {
                *action = true;
            }
        }
    }

    fn render_layer_sections(&mut self, ui: &mut Ui, out: &mut ComposeViewOutput) {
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
                self.edit_mask_mode = false;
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
}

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
