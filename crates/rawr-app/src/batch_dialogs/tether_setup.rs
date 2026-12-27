use super::section_label;
use crate::i18n::tr;
use crate::theme;
use egui::{Align, Align2, Color32, CornerRadius, Margin, RichText, ScrollArea, Stroke, Vec2};
use std::path::PathBuf;

/// Modal state for starting a live tethered shooting session.
pub struct TetherSetupDialogState {
    pub open: bool,
    pub session_name: String,
    pub capture_dir: PathBuf,
    pub trigger_command: String,
    pub auto_develop: bool,
}

impl Default for TetherSetupDialogState {
    fn default() -> Self {
        Self::new()
    }
}

impl TetherSetupDialogState {
    pub fn new() -> Self {
        Self {
            open: false,
            session_name: "Studio Session".to_owned(),
            capture_dir: PathBuf::new(),
            trigger_command: String::new(),
            auto_develop: true,
        }
    }

    pub fn open_with_dir(&mut self, default_dir: Option<PathBuf>) {
        if self.session_name.trim().is_empty() {
            self.session_name = "Studio Session".to_owned();
        }
        if let Some(dir) = default_dir
            && self.capture_dir.as_os_str().is_empty()
        {
            self.capture_dir = dir;
        }
        self.open = true;
    }

    /// Renders the centered Tethered Capture Setup modal.
    /// Returns `Some((session_name, capture_dir, trigger_command, auto_develop))`
    /// when the user clicks `"Start Tether Session"`.
    pub fn show(&mut self, ctx: &egui::Context) -> Option<(String, PathBuf, String, bool)> {
        if !self.open {
            return None;
        }

        let mut open = self.open;
        let mut close = false;
        let mut confirmed: Option<(String, PathBuf, String, bool)> = None;

        let window_frame = egui::Frame::window(&ctx.global_style())
            .fill(theme::BG_PANEL)
            .stroke(Stroke::new(1.0, Color32::from_gray(72)));

        let body_max_h = (ctx.content_rect().height() - 260.0).clamp(200.0, 420.0);

        egui::Window::new(tr("Tethered Capture Setup"))
            .id(egui::Id::unique("rawr_tether_setup_modal"))
            .open(&mut open)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .collapsible(false)
            .resizable(false)
            .frame(window_frame)
            .default_width(528.0)
            .default_height(body_max_h + 76.0)
            .show(ctx, |ui| {
                ui.set_min_width(500.0);
                ui.set_max_width(508.0);

                ScrollArea::vertical()
                    .id_salt("rawr_tether_setup_scroll")
                    .max_height(body_max_h)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        section_label(ui, tr("SESSION CONFIGURATION"));
                        egui::Frame::new()
                            .fill(theme::BG_SURFACE)
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(Margin::same(10))
                            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                            .show(ui, |ui| {
                                egui::Grid::new("rawr_tether_setup_grid")
                                    .num_columns(2)
                                    .spacing([12.0, 8.0])
                                    .min_col_width(116.0)
                                    .show(ui, |ui| {
                                        ui.label(
                                            RichText::new(tr("Session Name"))
                                                .color(theme::TEXT_MUTED),
                                        );
                                        ui.add(
                                            egui::TextEdit::singleline(&mut self.session_name)
                                                .hint_text(tr("Studio Session"))
                                                .desired_width(336.0),
                                        );
                                        ui.end_row();

                                        ui.label(
                                            RichText::new(tr("Capture Folder"))
                                                .color(theme::TEXT_MUTED),
                                        );
                                        ui.horizontal(|ui| {
                                            let mut dir_str =
                                                self.capture_dir.display().to_string();
                                            let resp = ui.add(
                                                egui::TextEdit::singleline(&mut dir_str)
                                                    .hint_text(tr(
                                                        "Choose watched capture directory...",
                                                    ))
                                                    .desired_width(256.0),
                                            );
                                            if resp.changed() {
                                                self.capture_dir = PathBuf::from(dir_str.trim());
                                            }
                                            if ui.button(tr("Browse...")).clicked()
                                                && let Some(folder) = rfd::FileDialog::new()
                                                    .set_title(tr("Choose Tether Capture Folder"))
                                                    .pick_folder()
                                            {
                                                self.capture_dir = folder;
                                            }
                                        });
                                        ui.end_row();

                                        ui.label(
                                            RichText::new(tr("Trigger Command"))
                                                .color(theme::TEXT_MUTED),
                                        );
                                        ui.add(
                                            egui::TextEdit::singleline(&mut self.trigger_command)
                                                .hint_text(tr(
                                                    "Optional CLI e.g. gphoto2 --capture-image-and-download",
                                                ))
                                                .desired_width(336.0),
                                        );
                                        ui.end_row();

                                        ui.label("");
                                        ui.checkbox(
                                            &mut self.auto_develop,
                                            tr("Auto-open each incoming capture in Develop"),
                                        );
                                        ui.end_row();
                                    });
                            });
                    });

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(6.0);

                let trimmed_name = self.session_name.trim().to_owned();
                let can_start = !trimmed_name.is_empty() && !self.capture_dir.as_os_str().is_empty();

                ui.horizontal(|ui| {
                    let hint = if trimmed_name.is_empty() {
                        tr("Enter a session name.")
                    } else if self.capture_dir.as_os_str().is_empty() {
                        tr("Choose a capture folder to watch.")
                    } else {
                        tr("Watches capture folder live for incoming RAW/JPEG shots.")
                    };
                    ui.label(RichText::new(hint).size(11.0).color(theme::TEXT_MUTED));

                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        let btn = egui::Button::new(
                            RichText::new(tr("  Start Tether Session  "))
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(theme::ACCENT_INDIGO);
                        if ui.add_enabled(can_start, btn).clicked() {
                            confirmed = Some((
                                trimmed_name,
                                self.capture_dir.clone(),
                                self.trigger_command.trim().to_owned(),
                                self.auto_develop,
                            ));
                            close = true;
                        }
                        if ui.button(tr("Cancel")).clicked() {
                            close = true;
                        }
                    });
                });
            });

        self.open = open && !close;
        confirmed
    }
}
