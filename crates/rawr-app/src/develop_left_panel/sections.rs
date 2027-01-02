use super::{
    DevelopLeftOutput, empty_row, list_body, list_row, section_header, section_title, table_row,
    text_action,
};
use crate::develop_panel::DevelopPanelState;
use crate::i18n::tr;
use egui::{Margin, Ui};
use rawr_core::SidecarDocument;

pub(super) fn render_snapshots_section(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    sidecar: &SidecarDocument,
    out: &mut DevelopLeftOutput,
) {
    let snapshots = sidecar.active_snapshots();
    let (mut section, [add]) = section_header(
        ui,
        "rawr_dev_left_snapshots",
        &section_title(tr("Snapshots"), snapshots.len()),
        !snapshots.is_empty(),
    );
    let create = text_action(ui, section.id(), add, "+", 15.0, false)
        .on_hover_text(tr("Create a named snapshot of current develop settings"))
        .clicked();
    if create {
        section.set_open(true);
    }
    let mut enter = false;
    list_body(ui, &mut section, |ui| {
        egui::Frame::new()
            .inner_margin(Margin::symmetric(8, 4))
            .show(ui, |ui| {
                let name = ui.add(
                    egui::TextEdit::singleline(&mut state.new_snapshot_name)
                        .hint_text(tr("Snapshot name..."))
                        .desired_width(ui.available_width()),
                );
                enter = name.lost_focus() && ui.ctx().input(|i| i.key_pressed(egui::Key::Enter));
            });
        if snapshots.is_empty() {
            empty_row(ui, tr("No snapshots yet."));
        }
        for snap in snapshots.iter().rev() {
            let id = ui.make_persistent_id(("left_snapshot", &snap.id));
            if list_row(ui, id, &snap.name, false)
                .on_hover_text(tr_format!("Click to restore snapshot \"{0}\"", snap.name))
                .clicked()
            {
                out.restore_recipe = Some(snap.recipe.clone());
            }
        }
    });
    if create || enter {
        let trimmed = state.new_snapshot_name.trim();
        out.create_snapshot_name = Some(if trimmed.is_empty() {
            tr_format!("Snapshot {0}", snapshots.len() + 1)
        } else {
            trimmed.to_owned()
        });
        state.new_snapshot_name.clear();
    }
}

pub(super) fn render_history_section(
    ui: &mut Ui,
    history_labels: &[String],
    history_cursor: usize,
    out: &mut DevelopLeftOutput,
) {
    let (mut section, []) = section_header(
        ui,
        "rawr_dev_left_history",
        &section_title(tr("History"), history_labels.len()),
        true,
    );
    list_body(ui, &mut section, |ui| {
        if history_labels.is_empty() {
            empty_row(ui, tr("No edit history yet."));
        }
        for (idx, label) in history_labels.iter().enumerate().rev() {
            let is_current = idx == history_cursor;
            let is_undone = idx > history_cursor;
            let id = ui.make_persistent_id(("left_history", idx));
            let (action, value) = split_history_label(label);
            let response = table_row(ui, id, action, value, is_current, is_undone);
            if response.clicked() && !is_current {
                out.jump_to_history = Some(idx);
            }
            response.on_hover_ui(|ui| {
                ui.label(if is_current {
                    tr_format!("{0} (current)", label)
                } else if is_undone {
                    tr_format!("Redo to: {0}", label)
                } else {
                    tr_format!("Jump to: {0}", label)
                });
            });
        }
    });
}

pub(super) fn split_history_label(label: &str) -> (&str, Option<&str>) {
    if let Some((action, token)) = label.trim_end().rsplit_once(char::is_whitespace)
        && !action.trim().is_empty()
        && token
            .strip_suffix('%')
            .unwrap_or(token)
            .parse::<f64>()
            .is_ok_and(f64::is_finite)
    {
        (action.trim_end(), Some(token))
    } else {
        (label, None)
    }
}

pub(super) fn render_virtual_copies_section(
    ui: &mut Ui,
    sidecar: &SidecarDocument,
    out: &mut DevelopLeftOutput,
) {
    let copies = &sidecar.virtual_copies;
    let (mut section, [add]) = section_header(
        ui,
        "rawr_dev_left_virtual_copies",
        &section_title(tr("Virtual Copies"), copies.len()),
        !copies.is_empty(),
    );
    if text_action(ui, section.id(), add, "+", 15.0, false)
        .on_hover_text(tr(
            "Create a new virtual copy sharing this RAW file (Ctrl+')",
        ))
        .clicked()
    {
        out.create_virtual_copy = true;
        section.set_open(true);
    }
    list_body(ui, &mut section, |ui| {
        let master_active = sidecar.active_copy_id.is_none();
        let master_id = ui.make_persistent_id("left_master");
        if list_row(ui, master_id, tr("Master (Original)"), master_active).clicked()
            && !master_active
        {
            out.switch_virtual_copy = Some(None);
        }
        for copy in copies {
            let active = sidecar.active_copy_id.as_deref() == Some(copy.id.as_str());
            let id = ui.make_persistent_id(("left_copy", &copy.id));
            if list_row(ui, id, &copy.name, active).clicked() && !active {
                out.switch_virtual_copy = Some(Some(copy.id.clone()));
            }
        }
    });
}
