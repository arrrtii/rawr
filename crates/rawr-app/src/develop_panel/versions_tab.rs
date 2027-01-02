//! History / Versions tab: Virtual Copies, Named Snapshots, and Quick/Selective
//! Batch Folder Sync controls.

use super::state::{DevelopPanelOutput, DevelopPanelState};
use crate::i18n::tr;
use crate::theme;
use crate::widgets;
use egui::{Color32, CornerRadius, Stroke, Ui};
use rawr_core::SidecarDocument;

pub(super) fn render_versions_tab(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    sidecar: &mut SidecarDocument,
    has_clipboard: bool,
    out: &mut DevelopPanelOutput,
) {
    if ui.button(tr("History Branches…")).clicked() {
        out.open_history_branches = true;
    }

    // Virtual Copies
    widgets::section_header(ui, tr("Virtual Copies"));

    let master_active = sidecar.active_copy_id.is_none();
    if ui
        .selectable_label(master_active, tr("Master (Original)"))
        .clicked()
        && !master_active
    {
        out.switch_virtual_copy = Some(None);
    }

    for vc in &sidecar.virtual_copies {
        let is_active = sidecar.active_copy_id.as_deref() == Some(vc.id.as_str());
        if ui.selectable_label(is_active, &vc.name).clicked() && !is_active {
            out.switch_virtual_copy = Some(Some(vc.id.clone()));
        }
    }

    ui.add_space(4.0);
    if ui.button(tr("+ Create Virtual Copy")).clicked() {
        out.create_virtual_copy = true;
    }

    // Named Snapshots
    widgets::section_header(ui, tr("Snapshots"));
    ui.horizontal(|ui| {
        let edit_resp = ui.add(
            egui::TextEdit::singleline(&mut state.new_snapshot_name)
                .hint_text(tr("Snapshot name..."))
                .desired_width((ui.available_width() - 132.0).max(80.0)),
        );
        let enter_pressed =
            edit_resp.lost_focus() && ui.ctx().input(|i| i.key_pressed(egui::Key::Enter));
        let save_clicked = ui.button(tr("+ Save Snapshot")).clicked();
        if save_clicked || enter_pressed {
            let trimmed = state.new_snapshot_name.trim();
            let name = if trimmed.is_empty() {
                tr_format!("Snapshot {0}", sidecar.active_snapshots().len() + 1)
            } else {
                trimmed.to_owned()
            };
            out.create_snapshot_name = Some(name);
            state.new_snapshot_name.clear();
        }
    });

    ui.add_space(4.0);
    let snapshots = sidecar.active_snapshots();
    if snapshots.is_empty() {
        ui.label(
            egui::RichText::new(tr("No snapshots saved for this version yet."))
                .size(11.0)
                .color(theme::TEXT_MUTED),
        );
    } else {
        for snap in snapshots.iter().rev() {
            egui::Frame::new()
                .fill(theme::BG_SURFACE)
                .corner_radius(CornerRadius::same(5))
                .inner_margin(egui::Margin::symmetric(8, 5))
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.add_sized(
                            [ui.available_width() - 80., 18.],
                            egui::Label::new(egui::RichText::new(&snap.name).size(11.5)).truncate(),
                        )
                        .on_hover_text(&snap.name);
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add(egui::Button::new(tr("Restore")).small()).clicked() {
                                out.restore_recipe = Some(snap.recipe.clone());
                            }
                        });
                    });
                });
        }
    }

    // Batch Sync
    widgets::section_header(ui, tr("Batch Sync"));
    ui.horizontal_wrapped(|ui| {
        if ui
            .button(tr("Copy Settings"))
            .on_hover_text(tr(
                "Copy develop settings to the clipboard with default groups",
            ))
            .clicked()
        {
            out.copy_settings = true;
        }
        if ui
            .add_enabled(has_clipboard, egui::Button::new(tr("Paste Settings")))
            .on_hover_text(tr("Paste clipboard settings with default groups"))
            .clicked()
        {
            out.paste_settings = true;
        }
    });
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        if ui
            .add(egui::Button::new(tr("Copy Selective...")).small())
            .on_hover_text(tr(
                "Choose specific adjustment groups to copy to the clipboard",
            ))
            .clicked()
        {
            out.open_copy_settings_dialog = true;
        }
        if ui
            .add_enabled(
                has_clipboard,
                egui::Button::new(tr("Paste Selective...")).small(),
            )
            .on_hover_text(tr(
                "Choose specific adjustment groups to paste from the clipboard",
            ))
            .clicked()
        {
            out.open_paste_settings_dialog = true;
        }
    });
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        if ui
            .add(
                egui::Button::new(
                    egui::RichText::new(tr("Sync Edits..."))
                        .size(11.5)
                        .color(Color32::WHITE),
                )
                .fill(theme::ACCENT_INDIGO),
            )
            .on_hover_text(
                tr("Apply the chosen settings to all other photos in the current scope, including hidden results"),
            )
            .clicked()
        {
            out.sync_folder_settings = true;
        }
        if ui
            .add(egui::Button::new(tr("Sync Selective...")).small())
            .on_hover_text(
                tr("Choose which adjustments to sync to all other photos in the current scope, including hidden results"),
            )
            .clicked()
        {
            out.open_sync_folder_dialog = true;
        }
    });
}
