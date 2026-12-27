use super::ImportDialogState;
use crate::i18n::tr;
use crate::theme;
use crate::widgets::paint_five_point_star;
use egui::{Color32, CornerRadius, Margin, RichText, Sense, Stroke, Vec2};
use rawr_catalog::{Album, FolderOrganization, IngestMode, format_ingest_filename};
use rawr_core::{PickFlag, Preset};
use std::path::PathBuf;

const COLOR_STAR_ON: Color32 = Color32::from_rgb(234, 179, 8);
const COLOR_STAR_OFF: Color32 = Color32::from_rgb(76, 76, 86);
const COLOR_PICKED: Color32 = Color32::from_rgb(34, 197, 94);

impl ImportDialogState {
    pub(super) fn render_inspector(
        &mut self,
        ui: &mut egui::Ui,
        presets: &[Preset],
        albums: &[Album],
        trigger_scan_dir: &mut Option<PathBuf>,
    ) {
        let field_w = (ui.available_width() - 4.0).max(180.0);

        // 1. Destination (Copy / Move modes)
        if self.options.mode != IngestMode::AddInPlace {
            section_label(ui, tr("DESTINATION"));
            let dest_display = if self.options.dest_dir.as_os_str().is_empty() {
                tr("Not selected").to_owned()
            } else {
                self.options.dest_dir.display().to_string()
            };
            ui.horizontal(|ui| {
                egui::Frame::new()
                    .fill(theme::BG_CANVAS)
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(Margin::symmetric(8, 4))
                    .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                    .show(ui, |ui| {
                        ui.set_width((field_w - 118.0).max(96.0));
                        let color = if self.options.dest_dir.as_os_str().is_empty() {
                            theme::TEXT_MUTED
                        } else {
                            theme::TEXT_PRIMARY
                        };
                        ui.add(
                            egui::Label::new(
                                RichText::new(&dest_display)
                                    .monospace()
                                    .size(10.5)
                                    .color(color),
                            )
                            .truncate(),
                        )
                        .on_hover_text(&dest_display);
                    });

                if ui.button(tr("Choose Folder...")).clicked()
                    && let Some(folder) = rfd::FileDialog::new()
                        .set_title(tr("Choose Import Destination Folder"))
                        .pick_folder()
                {
                    self.options.dest_dir = folder;
                    if !self.options.source_dir.as_os_str().is_empty() {
                        *trigger_scan_dir = Some(self.options.source_dir.clone());
                    }
                }
            });

            ui.add_space(6.0);
            ui.label(
                RichText::new(tr("Organize"))
                    .size(11.0)
                    .color(theme::TEXT_MUTED),
            );
            egui::ComboBox::from_id_salt("rawr_import_org_combo")
                .width(field_w)
                .selected_text(folder_org_label(self.options.organization))
                .show_ui(ui, |ui| {
                    for org in FolderOrganization::ALL {
                        ui.selectable_value(
                            &mut self.options.organization,
                            org,
                            folder_org_label(org),
                        );
                    }
                });
            ui.add_space(10.0);
        } else {
            section_label(ui, tr("DESTINATION"));
            ui.label(
                RichText::new(tr(
                    "Photos will be indexed in their current location without copying or moving files.",
                ))
                .size(11.0)
                .color(theme::TEXT_MUTED),
            );
            ui.add_space(10.0);
        }

        // 2. File Renaming
        section_label(ui, tr("FILE RENAMING"));
        let rename_allowed = self.options.mode != IngestMode::AddInPlace;
        ui.add_enabled_ui(rename_allowed, |ui| {
            ui.checkbox(&mut self.rename_enabled, tr("Rename on import"));
            if !rename_allowed {
                ui.label(
                    RichText::new(tr("Available in Copy or Move mode."))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
            } else if self.rename_enabled {
                ui.add_space(4.0);
                ui.add(
                    egui::TextEdit::singleline(&mut self.rename_template)
                        .hint_text("{date}_{orig}")
                        .desired_width(field_w),
                );
                let sample = self.candidates.first();
                let sample_name = sample.map_or("DSC0042.ARW", |c| c.file_name.as_str());
                let sample_date = sample.map_or("2026-12-25", |c| c.capture_date.as_str());
                let sample_cam = sample
                    .and_then(|c| c.camera_model.as_deref())
                    .or(Some("A7RV"));
                let preview = format_ingest_filename(
                    &self.rename_template,
                    sample_name,
                    sample_date,
                    sample_cam,
                    1,
                );
                ui.add_space(2.0);
                ui.add(
                    egui::Label::new(
                        RichText::new(tr_format!("Example: {0}", preview))
                            .monospace()
                            .size(10.5)
                            .color(theme::TEXT_PRIMARY),
                    )
                    .truncate(),
                )
                .on_hover_text(&preview);
                ui.label(
                    RichText::new(tr("Tokens: {orig}  {date}  {camera}  {seq:04}"))
                        .size(10.0)
                        .color(theme::TEXT_MUTED),
                );
            }
        });

        ui.add_space(10.0);

        // 3. Apply During Import
        section_label(ui, tr("APPLY DURING IMPORT"));

        // Develop Preset
        ui.label(
            RichText::new(tr("Develop Preset"))
                .size(11.0)
                .color(theme::TEXT_MUTED),
        );
        let selected_preset_label = self
            .selected_preset_id
            .as_deref()
            .and_then(|id| presets.iter().find(|p| p.id == id))
            .map_or(tr("None").to_owned(), |p| {
                format!("{} ({})", p.name, p.category)
            });
        egui::ComboBox::from_id_salt("rawr_import_preset_combo")
            .width(field_w)
            .selected_text(selected_preset_label)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut self.selected_preset_id, None, tr("None"));
                for preset in presets {
                    ui.selectable_value(
                        &mut self.selected_preset_id,
                        Some(preset.id.clone()),
                        format!("{} ({})", preset.name, preset.category),
                    );
                }
            });

        ui.add_space(6.0);

        // Add to Album
        ui.label(
            RichText::new(tr("Add to Album"))
                .size(11.0)
                .color(theme::TEXT_MUTED),
        );
        let selected_album_label = self
            .options
            .target_album_id
            .and_then(|id| albums.iter().find(|a| a.id == id))
            .map_or(tr("None").to_owned(), |a| a.name.clone());
        egui::ComboBox::from_id_salt("rawr_import_album_combo")
            .width(field_w)
            .selected_text(selected_album_label)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut self.options.target_album_id, None, tr("None"));
                for album in albums {
                    ui.selectable_value(
                        &mut self.options.target_album_id,
                        Some(album.id),
                        format!("{} ({})", album.name, album.photo_count),
                    );
                }
            });

        ui.add_space(6.0);

        // Keywords
        ui.label(
            RichText::new(tr("Keywords (comma-separated)"))
                .size(11.0)
                .color(theme::TEXT_MUTED),
        );
        ui.add(
            egui::TextEdit::singleline(&mut self.keywords_input)
                .hint_text(tr("travel, studio, client"))
                .desired_width(field_w),
        );

        ui.add_space(8.0);

        // Initial Rating (0-5 clickable stars)
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(tr("Initial Rating"))
                    .size(11.0)
                    .color(theme::TEXT_MUTED),
            );
            ui.add_space(6.0);
            for star in 1u8..=5 {
                let lit = self.options.initial_rating >= star;
                let (rect, resp) = ui.allocate_exact_size(Vec2::splat(18.0), Sense::click());
                paint_five_point_star(
                    ui.painter(),
                    rect.center(),
                    6.5,
                    if lit { COLOR_STAR_ON } else { COLOR_STAR_OFF },
                    lit,
                );
                if resp
                    .on_hover_text(tr_format!(
                        "Set initial rating to {0} (click active to clear)",
                        star
                    ))
                    .clicked()
                {
                    self.options.initial_rating = if self.options.initial_rating == star {
                        0
                    } else {
                        star
                    };
                }
            }
            if self.options.initial_rating > 0
                && ui
                    .small_button("x")
                    .on_hover_text(tr("Clear initial rating"))
                    .clicked()
            {
                self.options.initial_rating = 0;
            }
        });

        ui.add_space(6.0);

        // Initial Flag (Unflagged | Picked)
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(tr("Initial Flag"))
                    .size(11.0)
                    .color(theme::TEXT_MUTED),
            );
            ui.add_space(8.0);
            let is_unflagged = self.options.initial_flag == PickFlag::Unflagged;
            if ui
                .add(egui::Button::selectable(is_unflagged, tr("Unflagged")))
                .clicked()
            {
                self.options.initial_flag = PickFlag::Unflagged;
            }
            let is_picked = self.options.initial_flag == PickFlag::Picked;
            let picked_text = if is_picked {
                RichText::new(tr("Picked")).strong().color(COLOR_PICKED)
            } else {
                RichText::new(tr("Picked"))
            };
            if ui
                .add(egui::Button::selectable(is_picked, picked_text))
                .clicked()
            {
                self.options.initial_flag = PickFlag::Picked;
            }
        });
    }
}

fn folder_org_label(org: FolderOrganization) -> &'static str {
    match org {
        FolderOrganization::Flat => tr("Flat"),
        FolderOrganization::ByDateYmd => tr("By Date (YYYY/YYYY-MM-DD)"),
        FolderOrganization::ByDateYm => tr("By Date (YYYY/YYYY-MM)"),
    }
}

fn section_label(ui: &mut egui::Ui, title: &str) {
    ui.label(
        RichText::new(title)
            .size(10.5)
            .strong()
            .color(theme::TEXT_MUTED),
    );
    ui.add_space(4.0);
}
