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
        self.show_with_preview(ctx, |_, _, total| total)
    }

    pub(crate) fn show_with_preview(
        &mut self,
        ctx: &egui::Context,
        mut preview: impl FnMut(&mut egui::Ui, CopySyncMask, usize) -> usize,
    ) -> Option<CopyPasteAction> {
        if !self.open {
            return None;
        }

        let mut open = self.open;
        let mut close = false;
        let mut included = 0;
        let mut confirmed: Option<CopyPasteAction> = None;

        let title = match &self.mode {
            CopyPasteMode::Copy => tr("Copy Develop Settings"),
            CopyPasteMode::PasteToCurrent => tr("Paste Develop Settings"),
            CopyPasteMode::SyncToTarget { .. } => tr("Sync Develop Settings"),
        };

        let window_frame = egui::Frame::window(&ctx.global_style())
            .fill(theme::BG_PANEL)
            .stroke(Stroke::new(1.0, Color32::from_gray(72)));

        let sync = matches!(self.mode, CopyPasteMode::SyncToTarget { .. });
        let wide = sync && ctx.content_rect().width() >= 1000.;
        let width = if wide {
            (ctx.content_rect().width() - 54.).min(1180.)
        } else {
            492.
        };
        let body_max_h = (ctx.content_rect().height() - 170.).clamp(220., 640.);

        egui::Window::new(title)
            .id(egui::Id::unique("rawr_copy_paste_sync_modal"))
            .open(&mut open)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .collapsible(false)
            .resizable(false)
            .frame(window_frame)
            .default_width(width)
            .default_height(if wide { 420. } else { body_max_h + 76.0 })
            .show(ctx, |ui| {
                ui.set_width(width);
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
                            ui.strong(tr_format!("{0} targets · {1}", target_count, target_label));
                            ui.add_space(6.);
                            if wide {
                                ui.horizontal_top(|ui| {
                                    ui.vertical(|ui| {
                                        ui.set_width(482.);
                                        edit_mask(ui, &mut self.mask);
                                    });
                                    ui.add_space(5.);
                                    ui.vertical(|ui| {
                                        ui.set_width((width - 512.).max(420.));
                                        included = preview(ui, self.mask, *target_count);
                                    });
                                });
                                return;
                            }
                            included = preview(ui, self.mask, *target_count);
                            ui.add_space(8.);
                        }
                        edit_mask(ui, &mut self.mask);
                    });

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(6.0);

                // Pinned footer
                let selected_groups = count_mask_groups(&self.mask);
                let can_submit = match &self.mode {
                    CopyPasteMode::SyncToTarget { .. } => selected_groups > 0 && included > 0,
                    _ => selected_groups > 0,
                };
                let primary_label = match &self.mode {
                    CopyPasteMode::Copy => tr("  Copy Settings  ").to_owned(),
                    CopyPasteMode::PasteToCurrent => tr("  Paste Settings  ").to_owned(),
                    CopyPasteMode::SyncToTarget { .. } => {
                        if included == 1 {
                            tr("  Sync to 1 Photo  ").to_owned()
                        } else {
                            tr_format!("  Sync to {0} Photos  ", included)
                        }
                    }
                };

                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(tr_format!("{0} / 16 groups selected", selected_groups))
                            .monospace()
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        let btn = egui::Button::new(
                            RichText::new(primary_label)
                                .strong()
                                .color(theme::TEXT_ON_COPPER),
                        )
                        .fill(theme::appearance(ui).accent());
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

fn edit_mask(ui: &mut egui::Ui, mask: &mut CopySyncMask) {
    section_label(ui, tr("QUICK SELECTION"));
    ui.horizontal_wrapped(|ui| {
        if ui.button(tr("Check All")).clicked() {
            *mask = CopySyncMask::all_enabled();
        }
        if ui.button(tr("Check None")).clicked() {
            *mask = CopySyncMask::all_disabled();
        }
        if ui
            .button(tr("Standard Look"))
            .on_hover_text(tr(
                "Select all look adjustments (excludes Crop & Geometry and Local/AI Masks)",
            ))
            .clicked()
        {
            *mask = CopySyncMask::default();
        }
    });
    ui.add_space(10.);
    section_label(ui, tr("ADJUSTMENT GROUPS"));
    egui::Frame::new()
        .fill(theme::BG_SURFACE)
        .corner_radius(CornerRadius::same(3))
        .inner_margin(Margin::same(9))
        .stroke(Stroke::new(1., theme::BORDER_HAIRLINE))
        .show(ui, |ui| {
            let width = (ui.available_width() - 16.) / 2.;
            egui::Grid::new("rawr_copy_sync_mask_grid")
                .num_columns(2)
                .spacing([16., 8.])
                .max_col_width(width)
                .show(ui, |ui| {
                    for (i, (value, label)) in [
                        (&mut mask.profile, "Profile & Tone Mapper"),
                        (&mut mask.white_balance, "White Balance"),
                        (&mut mask.light, "Light (Exposure/Tone)"),
                        (&mut mask.presence, "Presence (Texture/Clarity/Dehaze)"),
                        (&mut mask.tone_curve, "Tone Curve"),
                        (&mut mask.hsl, "HSL Color Mixer"),
                        (&mut mask.color_grading, "3-Way Color Grading"),
                        (&mut mask.bw, "Black & White"),
                        (&mut mask.detail, "Detail (Sharpen/Denoise)"),
                        (&mut mask.optics, "Lens Optics"),
                        (&mut mask.geometry, "Crop & Geometry"),
                        (&mut mask.effects, "Effects (Vignette/Grain)"),
                        (&mut mask.calibration, "Camera Calibration"),
                        (&mut mask.masks, "Local & AI Masks"),
                        (&mut mask.point_color, "Point Color"),
                        (&mut mask.lens_blur, "Lens Blur"),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        ui.checkbox(value, tr(label));
                        if i % 2 == 1 {
                            ui.end_row();
                        }
                    }
                });
        });
}

fn count_mask_groups(mask: &CopySyncMask) -> usize {
    [
        mask.point_color,
        mask.lens_blur,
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
