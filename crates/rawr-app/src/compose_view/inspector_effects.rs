use super::ComposeWorkspaceState;
use crate::i18n::tr;
use crate::theme;
use crate::widgets::{self, TrackStyle};
use egui::{Align, CornerRadius, Layout, Margin, RichText, Stroke, Ui};
use rawr_core::{BlendIfChannel, BlendIfSettings, LayerTransform, SmartFilter};

impl ComposeWorkspaceState {
    pub(super) fn render_layer_effects_section(&mut self, ui: &mut Ui, sel_idx: usize) {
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

    pub(super) fn render_blend_if_section(&mut self, ui: &mut Ui, sel_idx: usize) {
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

    pub(super) fn render_transform_section(&mut self, ui: &mut Ui, sel_idx: usize) {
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

    pub(super) fn render_smart_filters_section(&mut self, ui: &mut Ui, sel_idx: usize) {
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
}
