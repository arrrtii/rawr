use super::layer_thumbs::{THUMB_SIZE, paint_layer_thumbnail};
use super::{ComposeViewOutput, ComposeWorkspaceState};
use crate::i18n::tr;
use crate::theme;
use crate::widgets::{self, TrackStyle};
use egui::{
    Align, Color32, CornerRadius, Layout, Margin, RichText, ScrollArea, Sense, Stroke, Ui, vec2,
};
use rawr_core::{
    BlendMode, BuiltinSkyPreset, ComposeAdjustment, ComposeLayerKind, GradientStop, LayerTransform,
};
use std::collections::HashMap;

impl ComposeWorkspaceState {
    pub(super) fn render_layers_panel(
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
                    .add_enabled(can_dn, egui::Button::new(tr("Down")).small())
                    .on_hover_text(tr("Move Layer Down"))
                    .clicked()
                {
                    self.move_selected_layer(-1);
                }
                if ui
                    .small_button(tr("Duplicate"))
                    .on_hover_text(tr("Duplicate Layer"))
                    .clicked()
                {
                    self.duplicate_selected_layer();
                }
                if ui
                    .add_enabled(can_merge, egui::Button::new(tr("Merge")).small())
                    .on_hover_text(tr("Merge Down"))
                    .clicked()
                {
                    self.merge_selected_layer_down();
                }
                if ui
                    .add_enabled(can_del, egui::Button::new(tr("Delete")).small())
                    .on_hover_text(tr("Delete Layer"))
                    .clicked()
                {
                    self.delete_selected_layer();
                }
                let more_btn = ui.small_button(tr("More"));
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

                                        if layer_toggle(
                                            ui,
                                            layer.visible,
                                            false,
                                            tr("Toggle Visibility"),
                                        ) {
                                            toggle_vis = Some(idx);
                                        }
                                        if layer_toggle(ui, layer.locked, true, tr("Toggle Lock")) {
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
                            let same_layer = self.selected_layer_id.as_ref() == Some(&id);
                            self.selected_layer_id = Some(id);
                            if toggle_mask_edit {
                                self.edit_mask_mode = !same_layer || !self.edit_mask_mode;
                                self.quick_mask_mode = false;
                                self.quick_mask_dirty = true;
                            }
                        }
                    });
            });
    }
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

fn layer_toggle(ui: &mut Ui, on: bool, lock: bool, title: &str) -> bool {
    let (slot, response) = ui.allocate_exact_size(vec2(18., 21.), Sense::click());
    let c = slot.center();
    let painter = ui.painter();
    let ink = if response.hovered() {
        Color32::WHITE
    } else if on {
        theme::TEXT_PRIMARY
    } else {
        theme::TEXT_MUTED
    };
    let stroke = Stroke::new(1.25, ink);
    if lock {
        let body = egui::Rect::from_center_size(c + vec2(0., 2.5), vec2(10., 7.));
        painter.rect_stroke(body, 1., stroke, egui::StrokeKind::Inside);
        let x = if on { 0. } else { 3. };
        painter.add(egui::Shape::line(
            vec![
                c + vec2(x - 3., -1.),
                c + vec2(x - 3., -4.),
                c + vec2(x - 1., -6.),
                c + vec2(x + 1., -6.),
                c + vec2(x + 3., -4.),
                c + vec2(x + 3., if on { -1. } else { -3. }),
            ],
            stroke,
        ));
        if on {
            painter.circle_filled(body.center(), 1., ink);
        }
    } else {
        painter.add(egui::Shape::ellipse_stroke(c, vec2(7., 4.5), stroke));
        painter.circle_filled(c, 2., ink);
        if !on {
            painter.line_segment([c + vec2(-7., 6.), c + vec2(7., -6.)], stroke);
        }
    }
    response.on_hover_text(title).clicked()
}
