use super::ExportDialogState;
use super::ui::section_label;
use crate::i18n::tr;
use crate::theme;
use egui::{CornerRadius, Margin, RichText, Stroke};
use rawr_export::{
    MetadataPolicy, OutputSharpening, ResizeMode, WatermarkMode, WatermarkPosition,
    render_filename_template, render_multi_crop_filename_template,
};

// Output sharpening targets a physical display. "Screen" is also a layer blend mode.
pub(super) fn sharpening_label(mode: OutputSharpening) -> &'static str {
    match mode {
        OutputSharpening::Screen => tr("Display"),
        _ => tr(mode.label()),
    }
}

impl ExportDialogState {
    pub(super) fn render_sizing_sharpening_metadata_section(&mut self, ui: &mut egui::Ui) {
        section_label(ui, tr("SIZING, SHARPENING & METADATA"));
        egui::Grid::new("rawr_export_sizing_grid")
            .num_columns(2)
            .spacing([12.0, 5.0])
            .min_col_width(130.0)
            .show(ui, |ui| {
                ui.label(RichText::new(tr("Resize Mode")).color(theme::TEXT_MUTED));
                ui.vertical(|ui| {
                    ui.horizontal(|ui| {
                        let is_orig = matches!(self.settings.resize, ResizeMode::Original);
                        let is_long = matches!(self.settings.resize, ResizeMode::LongEdge(_));
                        let is_bounds =
                            matches!(self.settings.resize, ResizeMode::MaxBounds { .. });
                        let is_scale = matches!(self.settings.resize, ResizeMode::ScalePercent(_));

                        if ui.selectable_label(is_orig, tr("Original")).clicked() && !is_orig {
                            self.settings.resize = ResizeMode::Original;
                        }
                        if ui.selectable_label(is_long, tr("Long Edge")).clicked() && !is_long {
                            self.settings.resize = ResizeMode::LongEdge(2048);
                        }
                        if ui.selectable_label(is_bounds, tr("Max Bounds")).clicked() && !is_bounds
                        {
                            self.settings.resize = ResizeMode::MaxBounds {
                                width: 2048,
                                height: 2048,
                            };
                        }
                        if ui.selectable_label(is_scale, tr("Scale %")).clicked() && !is_scale {
                            self.settings.resize = ResizeMode::ScalePercent(50);
                        }
                    });

                    match &mut self.settings.resize {
                        ResizeMode::Original => {}
                        ResizeMode::LongEdge(edge) => {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(tr("Long Edge:"))
                                        .size(11.5)
                                        .color(theme::TEXT_MUTED),
                                );
                                ui.add(
                                    egui::DragValue::new(edge)
                                        .range(64..=32768)
                                        .speed(16.0)
                                        .suffix(" px"),
                                );
                            });
                        }
                        ResizeMode::MaxBounds { width, height } => {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("W:").size(11.5).color(theme::TEXT_MUTED));
                                ui.add(
                                    egui::DragValue::new(width)
                                        .range(64..=32768)
                                        .speed(16.0)
                                        .suffix(" px"),
                                );
                                ui.label(RichText::new("H:").size(11.5).color(theme::TEXT_MUTED));
                                ui.add(
                                    egui::DragValue::new(height)
                                        .range(64..=32768)
                                        .speed(16.0)
                                        .suffix(" px"),
                                );
                            });
                        }
                        ResizeMode::ScalePercent(pct) => {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(tr("Scale:"))
                                        .size(11.5)
                                        .color(theme::TEXT_MUTED),
                                );
                                ui.add(
                                    egui::DragValue::new(pct)
                                        .range(5..=400)
                                        .speed(1.0)
                                        .suffix("%"),
                                );
                            });
                        }
                    }
                });
                ui.end_row();

                ui.label(RichText::new(tr("Output Sharpening")).color(theme::TEXT_MUTED));
                egui::ComboBox::from_id_salt("rawr_export_sharpening")
                    .width(290.0)
                    .selected_text(sharpening_label(self.settings.sharpening))
                    .show_ui(ui, |ui| {
                        for sh in OutputSharpening::ALL {
                            ui.selectable_value(
                                &mut self.settings.sharpening,
                                sh,
                                sharpening_label(sh),
                            );
                        }
                    });
                ui.end_row();

                ui.label(RichText::new(tr("Metadata Policy")).color(theme::TEXT_MUTED));
                egui::ComboBox::from_id_salt("rawr_export_metadata")
                    .width(290.0)
                    .selected_text(tr(self.settings.metadata_policy.label()))
                    .show_ui(ui, |ui| {
                        for policy in MetadataPolicy::ALL {
                            ui.selectable_value(
                                &mut self.settings.metadata_policy,
                                policy,
                                tr(policy.label()),
                            );
                        }
                    });
                ui.end_row();
            });
    }

    pub(super) fn render_watermark_section(&mut self, ui: &mut egui::Ui) {
        section_label(ui, tr("WATERMARK"));
        egui::Grid::new("rawr_export_watermark_grid")
            .num_columns(2)
            .spacing([12.0, 5.0])
            .min_col_width(130.0)
            .show(ui, |ui| {
                ui.label(RichText::new(tr("Mode")).color(theme::TEXT_MUTED));
                ui.horizontal(|ui| {
                    for mode in WatermarkMode::ALL {
                        let selected = self.settings.watermark.mode == mode;
                        if ui
                            .add(egui::Button::selectable(selected, tr(mode.label())))
                            .clicked()
                        {
                            self.settings.watermark.mode = mode;
                        }
                    }
                });
                ui.end_row();

                match self.settings.watermark.mode {
                    WatermarkMode::None => {}
                    WatermarkMode::Text => {
                        ui.label(RichText::new(tr("Text")).color(theme::TEXT_MUTED));
                        ui.add(
                            egui::TextEdit::singleline(&mut self.settings.watermark.text)
                                .hint_text("(c) rawr")
                                .desired_width(290.0),
                        );
                        ui.end_row();

                        ui.label(RichText::new(tr("Position")).color(theme::TEXT_MUTED));
                        egui::ComboBox::from_id_salt("rawr_export_wm_pos_text")
                            .width(290.0)
                            .selected_text(tr(self.settings.watermark.position.label()))
                            .show_ui(ui, |ui| {
                                for pos in WatermarkPosition::ALL {
                                    ui.selectable_value(
                                        &mut self.settings.watermark.position,
                                        pos,
                                        tr(pos.label()),
                                    );
                                }
                            });
                        ui.end_row();

                        ui.label(RichText::new(tr("Opacity")).color(theme::TEXT_MUTED));
                        let mut opacity_pct =
                            (self.settings.watermark.opacity * 100.0).clamp(5.0, 100.0);
                        if ui
                            .add(
                                egui::Slider::new(&mut opacity_pct, 5.0..=100.0)
                                    .fixed_decimals(0)
                                    .suffix("%"),
                            )
                            .changed()
                        {
                            self.settings.watermark.opacity =
                                (opacity_pct / 100.0).clamp(0.05, 1.0);
                        }
                        ui.end_row();

                        ui.label(RichText::new(tr("Size")).color(theme::TEXT_MUTED));
                        self.settings.watermark.scale_percent =
                            self.settings.watermark.scale_percent.clamp(1.0, 15.0);
                        ui.add(
                            egui::Slider::new(
                                &mut self.settings.watermark.scale_percent,
                                1.0..=15.0,
                            )
                            .fixed_decimals(1)
                            .suffix("%"),
                        );
                        ui.end_row();

                        ui.label(RichText::new(tr("Margin")).color(theme::TEXT_MUTED));
                        ui.add(
                            egui::Slider::new(
                                &mut self.settings.watermark.margin_percent,
                                0.0..=15.0,
                            )
                            .fixed_decimals(1)
                            .suffix("%"),
                        );
                        ui.end_row();

                        ui.label(RichText::new(tr("Appearance")).color(theme::TEXT_MUTED));
                        ui.horizontal(|ui| {
                            if ui
                                .add(egui::Button::selectable(
                                    self.settings.watermark.light_text,
                                    tr("Light Text"),
                                ))
                                .clicked()
                            {
                                self.settings.watermark.light_text = true;
                            }
                            if ui
                                .add(egui::Button::selectable(
                                    !self.settings.watermark.light_text,
                                    tr("Dark Text"),
                                ))
                                .clicked()
                            {
                                self.settings.watermark.light_text = false;
                            }
                            ui.add_space(6.0);
                            ui.checkbox(
                                &mut self.settings.watermark.drop_shadow,
                                tr("Drop Shadow"),
                            );
                        });
                        ui.end_row();
                    }
                    WatermarkMode::Image => {
                        ui.label(RichText::new(tr("Logo File")).color(theme::TEXT_MUTED));
                        ui.horizontal(|ui| {
                            let logo_display = self
                                .settings
                                .watermark
                                .image_path
                                .as_ref()
                                .filter(|p| !p.as_os_str().is_empty())
                                .map_or_else(
                                    || tr("No logo selected").to_owned(),
                                    |p| p.display().to_string(),
                                );
                            let has_logo = self
                                .settings
                                .watermark
                                .image_path
                                .as_ref()
                                .is_some_and(|p| !p.as_os_str().is_empty());
                            egui::Frame::new()
                                .fill(theme::BG_CANVAS)
                                .corner_radius(CornerRadius::same(4))
                                .inner_margin(Margin::symmetric(8, 4))
                                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                                .show(ui, |ui| {
                                    ui.set_width(185.0);
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(&logo_display)
                                                .monospace()
                                                .size(11.0)
                                                .color(if has_logo {
                                                    theme::TEXT_PRIMARY
                                                } else {
                                                    theme::TEXT_MUTED
                                                }),
                                        )
                                        .truncate(),
                                    )
                                    .on_hover_text(&logo_display);
                                });
                            if ui.button(tr("Choose Logo...")).clicked()
                                && let Some(file) = rfd::FileDialog::new()
                                    .set_title(tr("Choose Watermark Logo Image"))
                                    .add_filter(tr("Image"), &["png", "webp", "jpg", "jpeg"])
                                    .pick_file()
                            {
                                self.settings.watermark.image_path = Some(file);
                            }
                        });
                        ui.end_row();

                        ui.label(RichText::new(tr("Position")).color(theme::TEXT_MUTED));
                        egui::ComboBox::from_id_salt("rawr_export_wm_pos_img")
                            .width(290.0)
                            .selected_text(tr(self.settings.watermark.position.label()))
                            .show_ui(ui, |ui| {
                                for pos in WatermarkPosition::ALL {
                                    ui.selectable_value(
                                        &mut self.settings.watermark.position,
                                        pos,
                                        tr(pos.label()),
                                    );
                                }
                            });
                        ui.end_row();

                        ui.label(RichText::new(tr("Opacity")).color(theme::TEXT_MUTED));
                        let mut opacity_pct =
                            (self.settings.watermark.opacity * 100.0).clamp(5.0, 100.0);
                        if ui
                            .add(
                                egui::Slider::new(&mut opacity_pct, 5.0..=100.0)
                                    .fixed_decimals(0)
                                    .suffix("%"),
                            )
                            .changed()
                        {
                            self.settings.watermark.opacity =
                                (opacity_pct / 100.0).clamp(0.05, 1.0);
                        }
                        ui.end_row();

                        ui.label(RichText::new(tr("Scale")).color(theme::TEXT_MUTED));
                        ui.add(
                            egui::Slider::new(
                                &mut self.settings.watermark.scale_percent,
                                1.0..=25.0,
                            )
                            .fixed_decimals(1)
                            .suffix("%"),
                        );
                        ui.end_row();

                        ui.label(RichText::new(tr("Margin")).color(theme::TEXT_MUTED));
                        ui.add(
                            egui::Slider::new(
                                &mut self.settings.watermark.margin_percent,
                                0.0..=15.0,
                            )
                            .fixed_decimals(1)
                            .suffix("%"),
                        );
                        ui.end_row();
                    }
                }
            });
    }

    pub(super) fn render_destination_naming_section(
        &mut self,
        ui: &mut egui::Ui,
        active_target_name: &str,
    ) {
        section_label(ui, tr("DESTINATION & NAMING"));
        egui::Grid::new("rawr_export_dest_grid")
            .num_columns(2)
            .spacing([12.0, 5.0])
            .min_col_width(130.0)
            .show(ui, |ui| {
                ui.label(RichText::new(tr("Output Folder")).color(theme::TEXT_MUTED));
                ui.horizontal(|ui| {
                    let dir_display = self.settings.output_dir.display().to_string();
                    egui::Frame::new()
                        .fill(theme::BG_CANVAS)
                        .corner_radius(CornerRadius::same(4))
                        .inner_margin(Margin::symmetric(8, 4))
                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                        .show(ui, |ui| {
                            ui.set_width(185.0);
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&dir_display)
                                        .monospace()
                                        .size(11.0)
                                        .color(theme::TEXT_PRIMARY),
                                )
                                .truncate(),
                            )
                            .on_hover_text(&dir_display);
                        });
                    if ui.button(tr("Choose Folder...")).clicked()
                        && let Some(folder) = rfd::FileDialog::new()
                            .set_title(tr("Choose Export Output Folder"))
                            .pick_folder()
                    {
                        self.settings.output_dir = folder;
                    }
                });
                ui.end_row();

                ui.label(RichText::new(tr("Filename Template")).color(theme::TEXT_MUTED));
                ui.vertical(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.settings.filename_template)
                            .hint_text("{orig}_{seq:04}")
                            .desired_width(290.0),
                    );
                    let sample_source = if active_target_name.is_empty() {
                        "DSC_0001.ARW"
                    } else {
                        active_target_name
                    };
                    let ext = self.settings.format.extension();
                    let (preview_file, preview_hover) = if self.multi_crop.enabled {
                        let enabled = self.multi_crop.enabled_variants();
                        if let Some(first) = enabled.first() {
                            let first_stem = render_multi_crop_filename_template(
                                &self.settings.filename_template,
                                sample_source,
                                1,
                                &first.effective_suffix(),
                            );
                            let summary = if enabled.len() > 1 {
                                format!("{first_stem}.{ext} (+{})", enabled.len() - 1)
                            } else {
                                format!("{first_stem}.{ext}")
                            };
                            let all_files = enabled
                                .iter()
                                .map(|v| {
                                    let stem = render_multi_crop_filename_template(
                                        &self.settings.filename_template,
                                        sample_source,
                                        1,
                                        &v.effective_suffix(),
                                    );
                                    format!("{stem}.{ext}")
                                })
                                .collect::<Vec<_>>()
                                .join("\n");
                            (summary, all_files)
                        } else {
                            let preview_stem = render_filename_template(
                                &self.settings.filename_template,
                                sample_source,
                                1,
                            );
                            let file = format!("{preview_stem}.{ext}");
                            (file.clone(), file)
                        }
                    } else {
                        let preview_stem = render_filename_template(
                            &self.settings.filename_template,
                            sample_source,
                            1,
                        );
                        let file = format!("{preview_stem}.{ext}");
                        (file.clone(), file)
                    };
                    ui.set_max_width(300.);
                    ui.add(
                        egui::Label::new(
                            RichText::new(tr_format!("Preview: {0}", preview_file))
                                .monospace()
                                .size(11.0)
                                .color(theme::TEXT_PRIMARY),
                        )
                        .truncate(),
                    )
                    .on_hover_text(preview_hover);
                    let tokens_hint = if self.multi_crop.enabled {
                        tr("Tokens: {orig}  {crop}  {seq:04}  {date}")
                    } else {
                        tr("Tokens: {orig}  {seq:04}  {date}")
                    };
                    ui.label(
                        RichText::new(tokens_hint)
                            .size(10.0)
                            .color(theme::TEXT_MUTED),
                    );
                });
                ui.end_row();
            });
    }
}
