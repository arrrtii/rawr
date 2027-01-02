//! Studio Quick Develop nudges/presets and shared Batch AI Denoise controls.

use super::chrome::primary_button;
use super::{LibraryAction, QuickDevelopOp};
use crate::i18n::tr;
use crate::theme;
use egui::{Align, Color32, CornerRadius, Margin, RichText, Stroke, Vec2};
use rawr_catalog::CatalogEntry;

pub(super) fn render_quick_develop_section(
    ui: &mut egui::Ui,
    entry: &CatalogEntry,
    presets: &[rawr_core::Preset],
    selected_count: usize,
    batch_denoise_status: Option<&str>,
    action: &mut LibraryAction,
) {
    // Target badge: multi-select count or active photo name
    if selected_count > 1 {
        egui::Frame::new()
            .fill(theme::ACCENT_COPPER_SOFT)
            .corner_radius(CornerRadius::same(4))
            .inner_margin(Margin::symmetric(6, 2))
            .stroke(Stroke::new(1.0, theme::ACCENT_COPPER.gamma_multiply(0.45)))
            .show(ui, |ui| {
                ui.label(
                    RichText::new(tr_format!("Applies to {0} selected", selected_count))
                        .size(10.5)
                        .strong()
                        .color(theme::ACCENT_COPPER_TEXT),
                );
            });
    } else {
        ui.add(
            egui::Label::new(
                RichText::new(&entry.file_name)
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            )
            .truncate(),
        )
        .on_hover_text(&entry.file_name);
    }

    ui.add_space(5.0);

    // Saved Preset ComboBox
    ui.label(
        RichText::new(tr("Saved Preset"))
            .size(10.5)
            .color(theme::TEXT_MUTED),
    );
    egui::ComboBox::from_id_salt("rawr_quick_dev_preset")
        .width(ui.available_width())
        .truncate()
        .selected_text(if presets.is_empty() {
            tr("No presets")
        } else {
            tr("Apply preset...")
        })
        .show_ui(ui, |ui| {
            if presets.is_empty() {
                ui.add_enabled(false, egui::Button::new(tr("No presets available")));
            } else {
                for preset in presets {
                    let label = format!("{} - {}", preset.category, preset.name);
                    if ui.selectable_label(false, label).clicked() {
                        action.quick_develop = Some(QuickDevelopOp::ApplyPreset(preset.clone()));
                    }
                }
            }
        });

    ui.add_space(6.0);

    // Row of quick action buttons: Auto Tone | B&W | Reset
    let gap = 4.0;
    let row_w = ui.available_width();
    let auto_w = ((row_w - gap * 2.0) * 0.44).max(62.0);
    let small_w = ((row_w - gap * 2.0 - auto_w) * 0.5).max(38.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        ui.spacing_mut().button_padding = Vec2::new(4.0, 2.0);

        if ui
            .add_sized(
                [auto_w, 22.0],
                primary_button(ui, tr("Auto Tone"), 10.5).truncate(),
            )
            .on_hover_text(tr("Apply smart Auto Tone"))
            .clicked()
        {
            action.quick_develop = Some(QuickDevelopOp::AutoTone);
        }

        if ui
            .add_sized(
                [small_w, 22.0],
                egui::Button::new(RichText::new(tr("B&W")).size(10.5)),
            )
            .on_hover_text(tr("Toggle Black & White"))
            .clicked()
        {
            action.quick_develop = Some(QuickDevelopOp::ToggleBw);
        }

        if ui
            .add_sized(
                [small_w, 22.0],
                egui::Button::new(RichText::new(tr("Reset")).size(10.5)),
            )
            .on_hover_text(tr("Reset all Develop settings"))
            .clicked()
        {
            action.quick_develop = Some(QuickDevelopOp::ResetAll);
        }
    });

    ui.add_space(6.0);
    ui.separator();
    ui.add_space(4.0);

    // Compact Quick Develop nudge grid
    let mut nudge_row = |label: &str, buttons: &[(&str, QuickDevelopOp, &str)]| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            ui.spacing_mut().button_padding = Vec2::new(4.0, 2.0);
            ui.label(RichText::new(label).size(10.5).color(theme::TEXT_MUTED));
            ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                for (btn_label, op, tip) in buttons.iter().rev() {
                    if ui
                        .add(
                            egui::Button::new(RichText::new(*btn_label).size(10.5))
                                .min_size(Vec2::new(27.0, 18.0)),
                        )
                        .on_hover_text(*tip)
                        .clicked()
                    {
                        action.quick_develop = Some(op.clone());
                    }
                }
            });
        });
    };

    nudge_row(
        tr("Exposure"),
        &[
            (
                "-1",
                QuickDevelopOp::ExposureDelta(-1.0),
                tr("Exposure -1 EV"),
            ),
            (
                "-1/3",
                QuickDevelopOp::ExposureDelta(-1.0 / 3.0),
                tr("Exposure -1/3 EV"),
            ),
            (
                "+1/3",
                QuickDevelopOp::ExposureDelta(1.0 / 3.0),
                tr("Exposure +1/3 EV"),
            ),
            (
                "+1",
                QuickDevelopOp::ExposureDelta(1.0),
                tr("Exposure +1 EV"),
            ),
        ],
    );
    nudge_row(
        tr("Temp"),
        &[
            (
                tr("Cool"),
                QuickDevelopOp::TempDelta(-12.0),
                tr("Cooler White Balance"),
            ),
            (
                tr("Warm"),
                QuickDevelopOp::TempDelta(12.0),
                tr("Warmer White Balance"),
            ),
        ],
    );
    nudge_row(
        tr("Contrast"),
        &[
            (
                "-",
                QuickDevelopOp::ContrastDelta(-15.0),
                tr("Decrease Contrast"),
            ),
            (
                "+",
                QuickDevelopOp::ContrastDelta(15.0),
                tr("Increase Contrast"),
            ),
        ],
    );
    nudge_row(
        tr("Vibrance"),
        &[
            (
                "-",
                QuickDevelopOp::VibranceDelta(-15.0),
                tr("Decrease Vibrance"),
            ),
            (
                "+",
                QuickDevelopOp::VibranceDelta(15.0),
                tr("Increase Vibrance"),
            ),
        ],
    );

    ui.add_space(6.0);
    ui.separator();
    ui.add_space(5.0);
    render_batch_ai_denoise_controls(ui, selected_count, batch_denoise_status, action);
}

pub(super) fn render_batch_ai_denoise_controls(
    ui: &mut egui::Ui,
    selected_count: usize,
    batch_denoise_status: Option<&str>,
    action: &mut LibraryAction,
) {
    let can_start = selected_count >= 1 && batch_denoise_status.is_none();
    let btn_label = tr_format!("Batch AI Denoise ({0})", selected_count);
    let btn = if can_start {
        primary_button(ui, &btn_label, 11.0)
    } else {
        egui::Button::new(
            RichText::new(btn_label)
                .size(11.0)
                .strong()
                .color(theme::TEXT_MUTED),
        )
        .fill(theme::BG_CONTROL)
    };

    if ui
        .add_enabled_ui(can_start, |ui| ui.add_sized([ui.available_width(), 24.0], btn)).inner
        .on_hover_text(
            tr("Run your selected AI Denoise model (Auto: RawNIND Bayer / TreeNet Standard) across all selected photos and save non-destructive cached layers"),
        )
        .clicked()
    {
        action.batch_ai_denoise_requested = true;
    }

    if let Some(status) = batch_denoise_status {
        ui.add_space(4.0);
        egui::Frame::new()
            .fill(theme::BG_SURFACE)
            .corner_radius(CornerRadius::same(5))
            .inner_margin(Margin::symmetric(6, 4))
            .stroke(Stroke::new(1.0, theme::ACCENT_COPPER.gamma_multiply(0.45)))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.spinner();
                    let label_w = (ui.available_width() - 56.0).max(40.0);
                    ui.add_sized(
                        [label_w, 16.0],
                        egui::Label::new(
                            RichText::new(status).size(10.5).color(theme::TEXT_PRIMARY),
                        )
                        .truncate(),
                    )
                    .on_hover_text(status);

                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        let cancel_btn = egui::Button::new(
                            RichText::new(tr("Cancel"))
                                .size(10.0)
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(Color32::from_rgb(185, 28, 28))
                        .stroke(Stroke::new(1.0, Color32::from_rgb(220, 38, 38)))
                        .small();
                        if ui.add(cancel_btn).clicked() {
                            action.cancel_batch_ai_denoise = true;
                        }
                    });
                });
            });
    }
}
