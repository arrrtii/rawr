use super::inspector_adjustments::render_adjustment_editor;
use super::inspector_layer_editors::{render_shape_editor, render_sky_editor, render_text_editor};
use super::{ComposeAiMaskKind, ComposeTool, ComposeViewOutput, ComposeWorkspaceState};
use crate::i18n::tr;
use crate::theme;
use crate::widgets::{self, TrackStyle};
use egui::{Color32, CornerRadius, FontId, Margin, RichText, Stroke, Ui};
use rawr_core::{ComposeLayerKind, ComposeLayerMask};

impl ComposeWorkspaceState {
    pub(super) fn render_layer_properties_editor(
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
                            "Use More -> Into Group / Out of Group to organize layers.",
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

    pub(super) fn render_layer_mask_section(
        &mut self,
        ui: &mut Ui,
        sel_idx: usize,
        out: &mut ComposeViewOutput,
    ) {
        let layer_id = self.doc.layers[sel_idx].id.clone();

        self.render_live_mask(ui, sel_idx, out);
        // AI Mask request buttons
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            for (kind, short) in [
                (ComposeAiMaskKind::Subject, tr("AI Subject")),
                (ComposeAiMaskKind::Sky, tr("AI Sky")),
                (ComposeAiMaskKind::PeopleFace, tr("AI People")),
                (ComposeAiMaskKind::Depth, tr("AI Depth")),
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
                    egui::Button::new(tr("From Selection")).small(),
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
                    .checkbox(
                        &mut self.doc.layers[sel_idx].mask_linked,
                        tr("Move with layer"),
                    )
                    .on_hover_text(tr("Link Mask to Layer Transform"))
                    .changed()
                {
                    link_toggled = true;
                }
                if ui.small_button(tr("Delete")).clicked() {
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
}
