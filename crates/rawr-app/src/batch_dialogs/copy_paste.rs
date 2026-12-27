use super::{CopyPasteMode, section_label};
use crate::i18n::tr;
use crate::theme;
use egui::{Align, Align2, Color32, CornerRadius, Margin, RichText, ScrollArea, Stroke, Vec2};
use rawr_core::CopySyncMask;

/// Action emitted when the user confirms [`CopyPasteDialogState::show`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyPasteAction {
    Copy(CopySyncMask),
    Paste(CopySyncMask),
    Sync(CopySyncMask),
}

/// Modal state for selective Copy, Paste, and Batch Sync Develop Settings.
pub struct CopyPasteDialogState {
    pub open: bool,
    pub mode: CopyPasteMode,
    pub mask: CopySyncMask,
}

impl Default for CopyPasteDialogState {
    fn default() -> Self {
        Self::new()
    }
}

impl CopyPasteDialogState {
    pub fn new() -> Self {
        Self {
            open: false,
            mode: CopyPasteMode::Copy,
            mask: CopySyncMask::default(),
        }
    }

    pub fn open_copy(&mut self, current_mask: CopySyncMask) {
        self.mode = CopyPasteMode::Copy;
        self.mask = current_mask;
        self.open = true;
    }

    pub fn open_paste(&mut self, current_mask: CopySyncMask) {
        self.mode = CopyPasteMode::PasteToCurrent;
        self.mask = current_mask;
        self.open = true;
    }

    pub fn open_sync(
        &mut self,
        current_mask: CopySyncMask,
        target_count: usize,
        target_label: String,
    ) {
        self.mode = CopyPasteMode::SyncToTarget {
            target_count,
            target_label,
        };
        self.mask = current_mask;
        self.open = true;
    }

    /// Renders the centered Copy/Paste/Sync Develop Settings modal.
    pub fn show(&mut self, ctx: &egui::Context) -> Option<CopyPasteAction> {
        if !self.open {
            return None;
        }

        let mut open = self.open;
        let mut close = false;
        let mut confirmed: Option<CopyPasteAction> = None;

        let title = match &self.mode {
            CopyPasteMode::Copy => tr("Copy Develop Settings"),
            CopyPasteMode::PasteToCurrent => tr("Paste Develop Settings"),
            CopyPasteMode::SyncToTarget { .. } => tr("Sync Develop Settings"),
        };

        let window_frame = egui::Frame::window(&ctx.global_style())
            .fill(theme::BG_PANEL)
            .stroke(Stroke::new(1.0, Color32::from_gray(72)));

        let body_max_h = (ctx.content_rect().height() - 260.0).clamp(220.0, 520.0);

        egui::Window::new(title)
            .id(egui::Id::unique("rawr_copy_paste_sync_modal"))
            .open(&mut open)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .collapsible(false)
            .resizable(false)
            .frame(window_frame)
            .default_width(512.0)
            .default_height(body_max_h + 76.0)
            .show(ctx, |ui| {
                ui.set_min_width(484.0);
                ui.set_max_width(492.0);

                ScrollArea::vertical()
                    .id_salt("rawr_copy_paste_body_scroll")
                    .max_height(body_max_h)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        if let CopyPasteMode::SyncToTarget {
                            target_count,
                            target_label,
                        } = &self.mode
                        {
                            egui::Frame::new()
                                .fill(theme::BG_SURFACE)
                                .corner_radius(CornerRadius::same(5))
                                .inner_margin(Margin::symmetric(10, 7))
                                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                                .show(ui, |ui| {
                                    ui.label(
                                        RichText::new(tr_format!(
                                            "Synchronizing selected develop adjustments to {0} photo(s): {1}",
                                            target_count,
                                            target_label
                                        ))
                                        .size(11.5)
                                        .color(theme::TEXT_PRIMARY),
                                    );
                                });
                            ui.add_space(8.0);
                        }

                        // Quick preset buttons
                        section_label(ui, tr("QUICK SELECTION"));
                        ui.horizontal(|ui| {
                            if ui.button(tr("Check All")).clicked() {
                                self.mask = CopySyncMask::all_enabled();
                            }
                            if ui.button(tr("Check None")).clicked() {
                                self.mask = CopySyncMask::all_disabled();
                            }
                            if ui
                                .button(tr("Standard Look"))
                                .on_hover_text(tr(
                                    "Select all look adjustments (excludes Crop & Geometry and Local/AI Masks)",
                                ))
                                .clicked()
                            {
                                self.mask = CopySyncMask::default();
                            }
                        });

                        ui.add_space(10.0);
                        section_label(ui, tr("ADJUSTMENT GROUPS"));

                        egui::Frame::new()
                            .fill(theme::BG_SURFACE)
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(Margin::same(10))
                            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                            .show(ui, |ui| {
                                egui::Grid::new("rawr_copy_sync_mask_grid")
                                    .num_columns(2)
                                    .spacing([18.0, 8.0])
                                    .min_col_width(216.0)
                                    .show(ui, |ui| {
                                        ui.checkbox(
                                            &mut self.mask.profile,
                                            tr("Profile & Tone Mapper"),
                                        );
                                        ui.checkbox(
                                            &mut self.mask.white_balance,
                                            tr("White Balance"),
                                        );
                                        ui.end_row();

                                        ui.checkbox(
                                            &mut self.mask.light,
                                            tr("Light (Exposure/Tone)"),
                                        );
                                        ui.checkbox(
                                            &mut self.mask.presence,
                                            tr("Presence (Texture/Clarity/Dehaze)"),
                                        );
                                        ui.end_row();

                                        ui.checkbox(&mut self.mask.tone_curve, tr("Tone Curve"));
                                        ui.checkbox(&mut self.mask.hsl, tr("HSL Color Mixer"));
                                        ui.end_row();

                                        ui.checkbox(
                                            &mut self.mask.color_grading,
                                            tr("3-Way Color Grading"),
                                        );
                                        ui.checkbox(&mut self.mask.bw, tr("Black & White"));
                                        ui.end_row();

                                        ui.checkbox(
                                            &mut self.mask.detail,
                                            tr("Detail (Sharpen/Denoise)"),
                                        );
                                        ui.checkbox(&mut self.mask.optics, tr("Lens Optics"));
                                        ui.end_row();

                                        ui.checkbox(
                                            &mut self.mask.geometry,
                                            tr("Crop & Geometry"),
                                        );
                                        ui.checkbox(
                                            &mut self.mask.effects,
                                            tr("Effects (Vignette/Grain)"),
                                        );
                                        ui.end_row();

                                        ui.checkbox(
                                            &mut self.mask.calibration,
                                            tr("Camera Calibration"),
                                        );
                                        ui.checkbox(&mut self.mask.masks, tr("Local & AI Masks"));
                                        ui.end_row();
                                    });
                            });
                    });

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(6.0);

                // Pinned footer
                let selected_groups = count_mask_groups(&self.mask);
                let can_submit = match &self.mode {
                    CopyPasteMode::SyncToTarget { target_count, .. } => {
                        selected_groups > 0 && *target_count > 0
                    }
                    _ => selected_groups > 0,
                };
                let primary_label = match &self.mode {
                    CopyPasteMode::Copy => tr("  Copy Settings  ").to_owned(),
                    CopyPasteMode::PasteToCurrent => tr("  Paste Settings  ").to_owned(),
                    CopyPasteMode::SyncToTarget { target_count, .. } => {
                        if *target_count == 1 {
                            tr("  Sync to 1 Photo  ").to_owned()
                        } else {
                            tr_format!("  Sync to {0} Photos  ", target_count)
                        }
                    }
                };

                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(tr_format!("{0} / 14 groups selected", selected_groups))
                            .monospace()
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        let btn = egui::Button::new(
                            RichText::new(primary_label).strong().color(Color32::WHITE),
                        )
                        .fill(theme::ACCENT_INDIGO);
                        if ui.add_enabled(can_submit, btn).clicked() {
                            confirmed = Some(match &self.mode {
                                CopyPasteMode::Copy => CopyPasteAction::Copy(self.mask),
                                CopyPasteMode::PasteToCurrent => CopyPasteAction::Paste(self.mask),
                                CopyPasteMode::SyncToTarget { .. } => {
                                    CopyPasteAction::Sync(self.mask)
                                }
                            });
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

fn count_mask_groups(mask: &CopySyncMask) -> usize {
    [
        mask.profile,
        mask.white_balance,
        mask.light,
        mask.presence,
        mask.tone_curve,
        mask.hsl,
        mask.color_grading,
        mask.bw,
        mask.detail,
        mask.optics,
        mask.geometry,
        mask.effects,
        mask.calibration,
        mask.masks,
    ]
    .into_iter()
    .filter(|&v| v)
    .count()
}
