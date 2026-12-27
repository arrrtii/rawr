use super::{ComposeTool, ComposeWorkspaceState};
use crate::i18n::tr;
use crate::theme;
use egui::{Color32, RichText, ScrollArea, Ui, vec2};

impl ComposeWorkspaceState {
    pub(super) fn render_left_tool_rail(&mut self, ui: &mut Ui) {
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
}
