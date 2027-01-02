use super::{ExportBatchState, ExportDialogState, ExportScope, MultiCropScopePreview};
use crate::i18n::tr;
use crate::theme;
use egui::{Align, Align2, Color32, CornerRadius, Margin, RichText, ScrollArea, Stroke, Vec2};
use rawr_color::OutputColorSpace;
use rawr_export::{
    ExportFormat, ExportPreset, ExportProgress, WatermarkMode, delete_export_preset,
    save_export_preset,
};
use std::path::Path;
use tracing::error;

impl ExportDialogState {
    /// Renders the centered `Export Photos` modal window with 3-way scope selection
    /// (`Current`, `Selected`, `AllFiltered`) and text/image watermark controls.
    /// Returns `Some(self.scope)` on the frame the user clicks **Export**.
    #[cfg(test)]
    pub fn show_export_window_scoped(
        &mut self,
        ctx: &egui::Context,
        active_target_name: &str,
        selected_count: usize,
        filtered_count: usize,
    ) -> Option<ExportScope> {
        self.show_export_window_with_preview(
            ctx,
            active_target_name,
            selected_count,
            filtered_count,
            None,
        )
    }

    /// Like [`Self::show_export_window_scoped`], also supplying optional lightweight preview
    /// metadata for the Intelligent Multi-Crop studio panel when enabled.
    pub fn show_export_window_with_preview(
        &mut self,
        ctx: &egui::Context,
        active_target_name: &str,
        selected_count: usize,
        filtered_count: usize,
        multi_crop_preview: Option<&MultiCropScopePreview>,
    ) -> Option<ExportScope> {
        let running = self.is_running();
        let snap = self.progress_snapshot();
        let batches = self.batch_statuses();
        let queued_batches = batches
            .iter()
            .filter(|b| b.state == ExportBatchState::Queued)
            .count();
        let last_finished_output_dir = batches
            .iter()
            .rev()
            .find(|b| b.state.is_finished())
            .map(|b| b.output_dir.clone())
            .unwrap_or_else(|| self.settings.output_dir.clone());

        if !self.open {
            return None;
        }

        if self.scope == ExportScope::Selected && selected_count <= 1 {
            self.scope = if !active_target_name.is_empty() {
                ExportScope::Current
            } else {
                ExportScope::AllFiltered
            };
        }

        let mut open = self.open;
        let mut close = false;
        let mut trigger_export: Option<ExportScope> = None;

        let window_frame = egui::Frame::window(&ctx.global_style())
            .fill(theme::BG_PANEL)
            .stroke(Stroke::new(1.0, Color32::from_gray(72)));

        let body_max_h = (ctx.content_rect().height() - 250.0).clamp(240.0, 620.0);
        let available_w = (ctx.content_rect().width() - 40.0).max(536.0);
        let side_by_side = self.multi_crop.enabled && available_w >= 880.0;
        let win_w = if side_by_side {
            940.0f32.min(available_w)
        } else {
            536.0
        };
        let inner_w = (win_w - 20.0).max(516.0);

        egui::Window::new(tr("Export Photos"))
            .open(&mut open)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .collapsible(false)
            .resizable(false)
            .frame(window_frame)
            .min_width(win_w)
            .max_width(win_w)
            .default_height(body_max_h + 76.0)
            .max_height((ctx.content_rect().height() - 80.0).max(320.0))
            .show(ctx, |ui| {
                ui.set_min_width(inner_w);
                ui.set_max_width(inner_w);

                let primary_view = PrimaryExportView {
                    active_target_name,
                    selected_count,
                    filtered_count,
                    running,
                    snap: &snap,
                    queued_batches,
                    last_finished_output_dir: &last_finished_output_dir,
                };

                if side_by_side {
                    let left_w = 480.0f32;
                    let right_w = (inner_w - left_w - 24.0).max(340.0);
                    ui.allocate_ui_with_layout(
                        Vec2::new(inner_w, body_max_h),
                        egui::Layout::left_to_right(Align::Min),
                        |ui| {
                            ui.set_max_height(body_max_h);
                            ui.vertical(|ui| {
                                ui.set_width(left_w);
                                ui.set_max_height(body_max_h);
                                ScrollArea::vertical()
                                    .id_salt("rawr_export_body_scroll")
                                    .max_height(body_max_h)
                                    .auto_shrink([false, true])
                                    .show(ui, |ui| {
                                        ui.set_width(left_w - 14.0);
                                        self.render_primary_export_sections(ui, &primary_view);
                                    });
                            });

                            ui.separator();

                            ui.vertical(|ui| {
                                ui.set_width(right_w);
                                ui.set_max_height(body_max_h);
                                ScrollArea::vertical()
                                    .id_salt("rawr_export_multi_crop_scroll")
                                    .max_height(body_max_h)
                                    .auto_shrink([false, true])
                                    .show(ui, |ui| {
                                        ui.set_width(right_w - 14.0);
                                        self.render_multi_crop_panel(ui, multi_crop_preview);
                                    });
                            });
                        },
                    );
                } else {
                    ScrollArea::vertical()
                        .id_salt("rawr_export_body_scroll")
                        .max_height(body_max_h)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            ui.set_width(500.0);
                            self.render_primary_export_sections(ui, &primary_view);
                            if self.multi_crop.enabled {
                                ui.add_space(10.0);
                                ui.separator();
                                ui.add_space(8.0);
                                self.render_multi_crop_panel(ui, multi_crop_preview);
                            }
                        });
                }

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(6.0);

                // --- Footer Buttons ---
                let watermark_logo_missing = self.settings.watermark.mode == WatermarkMode::Image
                    && self
                        .settings
                        .watermark
                        .image_path
                        .as_ref()
                        .is_none_or(|p| p.as_os_str().is_empty());
                let scope_valid = match self.scope {
                    ExportScope::Current => !active_target_name.is_empty(),
                    ExportScope::Selected => selected_count > 1,
                    ExportScope::AllFiltered => filtered_count > 0,
                };
                let enabled_ratio_count = self.multi_crop.enabled_variants().len();
                let multi_crop_empty = self.multi_crop.enabled && enabled_ratio_count == 0;
                let can_export = scope_valid && !watermark_logo_missing && !multi_crop_empty;

                ui.horizontal(|ui| {
                    if watermark_logo_missing {
                        ui.label(
                            RichText::new(tr("Choose a logo image for the watermark."))
                                .size(11.0)
                                .color(Color32::from_rgb(234, 179, 8)),
                        );
                    } else if multi_crop_empty {
                        ui.label(
                            RichText::new(tr("Enable at least one aspect ratio for Multi-Crop."))
                                .size(11.0)
                                .color(Color32::from_rgb(234, 179, 8)),
                        );
                    } else if self.multi_crop.enabled {
                        let photo_count = match self.scope {
                            ExportScope::Current => usize::from(!active_target_name.is_empty()),
                            ExportScope::Selected => selected_count,
                            ExportScope::AllFiltered => filtered_count,
                        };
                        let total_files = photo_count.saturating_mul(enabled_ratio_count);
                        ui.label(
                            RichText::new(tr_format!(
                                "Multi-Crop: {0} ratios ({1} files)",
                                enabled_ratio_count,
                                total_files
                            ))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        if running {
                            let queue_btn = egui::Button::new(
                                RichText::new(tr("  Queue Export  "))
                                    .strong()
                                    .color(Color32::WHITE),
                            )
                            .fill(theme::ACCENT_INDIGO);
                            if ui
                                .add_enabled(can_export, queue_btn)
                                .on_hover_text(tr(
                                    "Append a new batch to the background export queue",
                                ))
                                .clicked()
                            {
                                trigger_export = Some(self.scope);
                            }
                            if ui
                                .button(tr("Hide to Background"))
                                .on_hover_text(tr(
                                    "Close this dialog while exports continue running in the background",
                                ))
                                .clicked()
                            {
                                close = true;
                            }
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(tr("Cancel Active"))
                                            .strong()
                                            .color(Color32::WHITE),
                                    )
                                    .fill(Color32::from_rgb(185, 28, 28)),
                                )
                                .on_hover_text(tr("Cancel the currently running export batch"))
                                .clicked()
                            {
                                self.request_cancel();
                            }
                        } else {
                            let export_btn = egui::Button::new(
                                RichText::new(tr("  Export  ")).strong().color(Color32::WHITE),
                            )
                            .fill(theme::ACCENT_INDIGO);
                            if ui.add_enabled(can_export, export_btn).clicked() {
                                trigger_export = Some(self.scope);
                            }
                            if ui.button(tr("Close")).clicked() {
                                close = true;
                            }
                        }
                    });
                });
            });

        self.open = open && !close;
        trigger_export
    }

    fn render_primary_export_sections(&mut self, ui: &mut egui::Ui, view: &PrimaryExportView<'_>) {
        self.render_preset_section(ui);
        ui.add_space(8.0);
        self.render_scope_section(
            ui,
            view.active_target_name,
            view.selected_count,
            view.filtered_count,
        );
        ui.checkbox(
            &mut self.check_delivery,
            tr("Review delivery quality before export"),
        )
        .on_hover_text(tr(
            "Check developed previews locally. You choose whether to continue.",
        ));
        ui.checkbox(
            &mut self.multi_crop.enabled,
            tr("Intelligent Multi-Crop (multiple linked aspect ratios)"),
        )
        .on_hover_text(tr(
            "Export multiple editable aspect-ratio crops from one recipe with smart subject framing and per-ratio overrides.",
        ));
        ui.add_space(8.0);
        self.render_format_section(ui);
        ui.add_space(8.0);
        self.render_sizing_sharpening_metadata_section(ui);
        ui.add_space(8.0);
        self.render_watermark_section(ui);
        ui.add_space(8.0);
        self.render_destination_naming_section(ui, view.active_target_name);

        // --- Progress & Error Reporting ---
        if view.running || view.snap.total > 0 {
            ui.add_space(10.0);
            self.render_progress_section(
                ui,
                view.running,
                view.snap,
                view.queued_batches,
                view.last_finished_output_dir,
            );
        }
    }

    fn render_preset_section(&mut self, ui: &mut egui::Ui) {
        section_label(ui, tr("EXPORT PRESET"));
        let active_preset_name = self
            .active_preset_id
            .as_deref()
            .and_then(|id| self.export_presets.iter().find(|p| p.id == id))
            .map_or(tr("Custom / Select Preset..."), |p| p.name.as_str())
            .to_owned();
        let active_user_preset_id = self.active_preset_id.as_deref().and_then(|id| {
            self.export_presets
                .iter()
                .find(|p| p.id == id && !p.built_in)
                .map(|p| p.id.clone())
        });

        let mut selected_preset_id: Option<String> = None;
        ui.horizontal(|ui| {
            egui::ComboBox::from_id_salt("rawr_export_preset_combo")
                .width(348.0)
                .selected_text(&active_preset_name)
                .show_ui(ui, |ui| {
                    let mut saw_builtin = false;
                    let mut added_separator = false;
                    for preset in &self.export_presets {
                        if preset.built_in {
                            saw_builtin = true;
                        } else if saw_builtin && !added_separator {
                            ui.separator();
                            added_separator = true;
                        }
                        let is_selected =
                            self.active_preset_id.as_deref() == Some(preset.id.as_str());
                        if ui.selectable_label(is_selected, &preset.name).clicked() {
                            selected_preset_id = Some(preset.id.clone());
                        }
                    }
                });

            if ui
                .button(tr("+ Save..."))
                .on_hover_text(tr("Save current export settings as a named preset"))
                .clicked()
            {
                self.show_save_preset_row = !self.show_save_preset_row;
                if !self.show_save_preset_row {
                    self.new_preset_name.clear();
                }
            }

            if ui
                .add_enabled(active_user_preset_id.is_some(), egui::Button::new("x"))
                .on_hover_text(tr("Delete selected user export preset"))
                .clicked()
                && let Some(id) = active_user_preset_id
            {
                match delete_export_preset(&self.presets_dir, &id) {
                    Ok(_) => {
                        self.active_preset_id = None;
                        self.last_preset_error = None;
                        self.reload_presets();
                    }
                    Err(err) => {
                        error!(
                            preset_id = %id,
                            "Failed to delete export preset: {err}"
                        );
                        self.last_preset_error =
                            Some(tr_format!("Failed to delete export preset: {0}", err));
                    }
                }
            }
        });

        if let Some(id) = selected_preset_id {
            self.last_preset_error = None;
            self.apply_preset_by_id(&id);
        }

        if self.show_save_preset_row {
            ui.add_space(4.0);
            let mut commit_save = false;
            let mut cancel_save = false;
            ui.horizontal(|ui| {
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut self.new_preset_name)
                        .hint_text(tr("Preset name..."))
                        .desired_width(348.0),
                );
                let can_save = !self.new_preset_name.trim().is_empty();
                if can_save && resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                    commit_save = true;
                }
                if ui
                    .add_enabled(can_save, egui::Button::new(tr("Save")))
                    .clicked()
                {
                    commit_save = true;
                }
                if ui.button(tr("Cancel")).clicked() {
                    cancel_save = true;
                }
            });

            if commit_save {
                let trimmed = self.new_preset_name.trim().to_owned();
                if !trimmed.is_empty() {
                    let preset = ExportPreset {
                        id: make_user_preset_id(&trimmed),
                        name: trimmed,
                        built_in: false,
                        settings: self.settings.clone(),
                    };
                    match save_export_preset(&self.presets_dir, &preset) {
                        Ok(_) => {
                            let saved_id = preset.id;
                            self.reload_presets();
                            self.active_preset_id = Some(saved_id);
                            self.new_preset_name.clear();
                            self.show_save_preset_row = false;
                            self.last_preset_error = None;
                        }
                        Err(err) => {
                            error!("Failed to save export preset: {err}");
                            self.last_preset_error =
                                Some(tr_format!("Failed to save export preset: {0}", err));
                        }
                    }
                }
            } else if cancel_save {
                self.new_preset_name.clear();
                self.show_save_preset_row = false;
            }
        }

        if let Some(err_msg) = self.last_preset_error.clone() {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(&err_msg)
                        .size(10.5)
                        .color(Color32::from_rgb(248, 113, 113)),
                );
                if ui.small_button(tr("Dismiss")).clicked() {
                    self.last_preset_error = None;
                }
            });
        }
    }

    fn render_scope_section(
        &mut self,
        ui: &mut egui::Ui,
        active_target_name: &str,
        selected_count: usize,
        filtered_count: usize,
    ) {
        section_label(ui, tr("EXPORT SCOPE"));
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(
                    !active_target_name.is_empty(),
                    egui::Button::selectable(
                        self.scope == ExportScope::Current,
                        tr("Current photo"),
                    ),
                )
                .on_hover_text(active_target_name)
                .clicked()
            {
                self.scope = ExportScope::Current;
            }
            if ui
                .add_enabled(
                    selected_count > 1,
                    egui::Button::selectable(
                        self.scope == ExportScope::Selected,
                        tr_format!("Selected Photos ({0})", selected_count),
                    ),
                )
                .on_hover_text(tr("Export multi-selected photos"))
                .clicked()
            {
                self.scope = ExportScope::Selected;
            }
            if ui
                .add_enabled(
                    filtered_count > 0,
                    egui::Button::selectable(
                        self.scope == ExportScope::AllFiltered,
                        tr_format!("All Filtered Photos ({0})", filtered_count),
                    ),
                )
                .clicked()
            {
                self.scope = ExportScope::AllFiltered;
            }
        });
    }

    fn render_format_section(&mut self, ui: &mut egui::Ui) {
        section_label(ui, tr("FILE FORMAT & COLOR MANAGEMENT"));
        egui::Grid::new("rawr_export_format_grid")
            .num_columns(2)
            .spacing([12.0, 5.0])
            .min_col_width(130.0)
            .show(ui, |ui| {
                ui.label(RichText::new(tr("Format")).color(theme::TEXT_MUTED));
                egui::ComboBox::from_id_salt("rawr_export_format")
                    .width(290.0)
                    .selected_text(tr(self.settings.format.label()))
                    .show_ui(ui, |ui| {
                        for fmt in ExportFormat::ALL {
                            ui.selectable_value(&mut self.settings.format, fmt, tr(fmt.label()));
                        }
                    });
                ui.end_row();

                if matches!(
                    self.settings.format,
                    ExportFormat::Jpeg
                        | ExportFormat::JpegHdrGainMap
                        | ExportFormat::WebP
                        | ExportFormat::Avif
                        | ExportFormat::AvifHdr10
                ) {
                    let quality_label = match self.settings.format {
                        ExportFormat::Avif => tr("AVIF Quality"),
                        ExportFormat::AvifHdr10 => tr("HDR AVIF Quality"),
                        ExportFormat::WebP => tr("WebP Quality"),
                        ExportFormat::JpegHdrGainMap => tr("HDR JPEG Quality"),
                        _ => tr("JPEG Quality"),
                    };
                    ui.label(RichText::new(quality_label).color(theme::TEXT_MUTED));
                    ui.add(egui::Slider::new(&mut self.settings.jpeg_quality, 50..=100).suffix("%"));
                    ui.end_row();
                }

                let format_hint = match self.settings.format {
                    ExportFormat::AvifHdr10 => {
                        Some(tr("10-bit PQ Rec.2100 HDR AVIF (BT.2020 / SMPTE ST-2084)"))
                    }
                    ExportFormat::DngLinear => Some(tr(
                        "16-bit uncompressed Linear Rec.2020 DNG 1.4 - standard camera RAW interchange",
                    )),
                    ExportFormat::Psd16 => {
                        Some(tr("16-bit RGB PSD document with embedded ICC & XMP"))
                    }
                    _ => None,
                };
                if let Some(hint) = format_hint {
                    ui.label("");
                    ui.add_sized(
                        [310.0, 0.0],
                        egui::Label::new(
                            RichText::new(hint)
                                .size(10.5)
                                .color(theme::ACCENT_INDIGO_HOVER),
                        )
                        .wrap(),
                    );
                    ui.end_row();
                }

                ui.label(RichText::new(tr("Color Space")).color(theme::TEXT_MUTED));
                egui::ComboBox::from_id_salt("rawr_export_color_space")
                    .width(290.0)
                    .selected_text(tr(self.settings.color_space.label()))
                    .show_ui(ui, |ui| {
                        for cs in OutputColorSpace::ALL {
                            ui.selectable_value(&mut self.settings.color_space, cs, tr(cs.label()));
                        }
                    });
                ui.end_row();

                ui.label("");
                ui.checkbox(
                    &mut self.settings.embed_icc,
                    tr("Embed ICC color profile in exported file"),
                );
                ui.end_row();

                ui.label("");
                ui.checkbox(
                    &mut self.include_compose_layers,
                    tr("Include Compose Layers (.rawrcomp)"),
                )
                .on_hover_text(tr(
                    "When a .rawrcomp layer project exists next to a photo, composite all layers at full native resolution before export.",
                ));
                ui.end_row();
            });
    }

    fn render_progress_section(
        &mut self,
        ui: &mut egui::Ui,
        running: bool,
        snap: &ExportProgress,
        queued_batches: usize,
        last_finished_output_dir: &Path,
    ) {
        egui::Frame::new()
            .fill(theme::BG_CANVAS)
            .corner_radius(CornerRadius::same(6))
            .inner_margin(Margin::same(10))
            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
            .show(ui, |ui| {
                let pct = (snap.fraction() * 100.0).round() as u32;
                ui.add(
                    egui::ProgressBar::new(snap.fraction())
                        .text(format!("{} / {} ({pct}%)", snap.completed, snap.total)),
                );
                ui.add_space(4.0);

                if running {
                    let active_label = if snap.current_file.is_empty() {
                        tr("Initializing GPU...").to_owned()
                    } else {
                        tr_format!("Processing: {0}", snap.current_file)
                    };
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(active_label)
                                .size(11.5)
                                .color(theme::TEXT_PRIMARY),
                        );
                        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                            if ui.small_button(tr("Export Queue")).clicked() {
                                self.set_queue_popover_open(true);
                            }
                            if queued_batches > 0 {
                                ui.label(
                                    RichText::new(tr_format!("Q+{0} queued", queued_batches))
                                        .size(10.5)
                                        .color(theme::TEXT_MUTED),
                                );
                            }
                        });
                    });
                } else if snap.finished {
                    let ok_count = snap.completed.saturating_sub(snap.errors.len());
                    let status_color = if snap.errors.is_empty() {
                        Color32::from_rgb(34, 197, 94)
                    } else {
                        Color32::from_rgb(234, 179, 8)
                    };
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(tr_format!(
                                "Completed: {0}/{1} exported ({2} error(s))",
                                ok_count,
                                snap.total,
                                snap.errors.len()
                            ))
                            .strong()
                            .size(11.5)
                            .color(status_color),
                        );
                        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .small_button(tr("Open Output Folder"))
                                .on_hover_text(last_finished_output_dir.display().to_string())
                                .clicked()
                            {
                                open_folder_in_file_manager(last_finished_output_dir);
                            }
                        });
                    });
                }

                if !snap.errors.is_empty() {
                    ui.add_space(4.0);
                    ScrollArea::vertical()
                        .id_salt("rawr_export_errors")
                        .max_height(84.0)
                        .show(ui, |ui| {
                            for err in &snap.errors {
                                ui.label(
                                    RichText::new(format!("- {err}"))
                                        .size(10.5)
                                        .color(Color32::from_rgb(248, 113, 113)),
                                );
                            }
                        });
                }
            });
    }
}

struct PrimaryExportView<'a> {
    active_target_name: &'a str,
    selected_count: usize,
    filtered_count: usize,
    running: bool,
    snap: &'a ExportProgress,
    queued_batches: usize,
    last_finished_output_dir: &'a Path,
}

pub(super) fn open_folder_in_file_manager(dir: &Path) {
    let target = if dir.exists() {
        dir.to_path_buf()
    } else if let Some(parent) = dir.parent().filter(|p| p.exists()) {
        parent.to_path_buf()
    } else {
        dir.to_path_buf()
    };

    #[cfg(target_os = "windows")]
    {
        if let Err(err) = std::process::Command::new("explorer").arg(&target).spawn() {
            error!(path = %target.display(), "Failed to open folder in Explorer: {err}");
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Err(err) = std::process::Command::new("open").arg(&target).spawn() {
            error!(path = %target.display(), "Failed to open folder in Finder: {err}");
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Err(err) = std::process::Command::new("xdg-open").arg(&target).spawn() {
            error!(path = %target.display(), "Failed to open folder in file manager: {err}");
        }
    }
}

pub(super) fn section_label(ui: &mut egui::Ui, title: &str) {
    ui.label(
        RichText::new(title)
            .size(10.5)
            .strong()
            .color(theme::TEXT_MUTED),
    );
    ui.add_space(4.0);
}

pub(super) fn make_user_preset_id(name: &str) -> String {
    let mut slug = String::with_capacity(name.len().min(64));
    let mut prev_sep = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if !slug.is_empty() && !prev_sep {
            slug.push('_');
            prev_sep = true;
        }
        if slug.len() >= 64 {
            break;
        }
    }
    let trimmed = slug.trim_matches('_');
    if trimmed.is_empty() {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        format!("user_preset_{secs}")
    } else {
        format!("user_{trimmed}")
    }
}
