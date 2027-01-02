//! Copy Between Branches and Selective Undo tabs for History Branches.

use super::recipe_diff::{AdjustmentChange, AdjustmentGroup};
use super::selective_undo::{ConflictKind, SelectiveUndoPlan, SelectiveUndoPolicy};
use super::ui::{CompareTarget, UiAction, UiDraft, UiTab, UiView};
use super::ui_compare::compare_target_combo;
use crate::i18n::tr;
use crate::theme;
use egui::{Color32, CornerRadius, RichText, Ui};

pub(super) fn render_copy_tab(
    ui: &mut Ui,
    body_h: f32,
    draft: &mut UiDraft,
    view: &UiView<'_>,
    action: &mut UiAction,
) {
    ui.horizontal_wrapped(|ui| {
        ui.label(tr("Copy from:"));
        compare_target_combo(
            ui,
            "hb_copy_source_combo",
            &mut draft.copy_source,
            view.copy_source_label,
            view,
            draft.selected_node_id,
            false,
        );
        ui.label(tr("into branch:"));
        egui::ComboBox::from_id_salt("hb_copy_dest_combo")
            .width(155.0)
            .selected_text(view.copy_dest_label)
            .show_ui(ui, |ui| {
                for branch in &view.store.branches {
                    let active = draft.copy_dest_branch_id.as_deref() == Some(branch.id.as_str());
                    if ui.selectable_label(active, &branch.name).clicked() {
                        draft.copy_dest_branch_id = Some(branch.id.clone());
                    }
                }
            });
    });

    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        if ui.small_button(tr("Select All Differences")).clicked() {
            draft.copy_selected_keys = view.copy_diffs.iter().map(|d| d.key.clone()).collect();
        }
        if ui.small_button(tr("Tone & Color Only")).clicked() {
            draft.copy_selected_keys = view
                .copy_diffs
                .iter()
                .filter(|d| d.group.is_tone_and_color())
                .map(|d| d.key.clone())
                .collect();
        }
        if ui.small_button(tr("Select None")).clicked() {
            draft.copy_selected_keys.clear();
        }
        ui.weak(tr_format!(
            "{0} / {1} selected",
            draft.copy_selected_keys.len(),
            view.copy_diffs.len()
        ));
    });

    ui.separator();
    let list_h = (body_h - 140.0).max(120.0);
    egui::ScrollArea::vertical()
        .id_salt("history_branches_copy_scroll")
        .max_height(list_h)
        .show(ui, |ui| {
            if view.copy_diffs.is_empty() {
                ui.weak(tr(
                    "No differences between the selected source and destination branches.",
                ));
                return;
            }
            for group in AdjustmentGroup::ALL {
                let items: Vec<&AdjustmentChange> = view
                    .copy_diffs
                    .iter()
                    .filter(|d| d.group == group)
                    .collect();
                if items.is_empty() {
                    continue;
                }
                let selected_in_group = items
                    .iter()
                    .filter(|d| draft.copy_selected_keys.contains(&d.key))
                    .count();
                let mut all_checked = selected_in_group == items.len();
                egui::Frame::new()
                    .fill(theme::BG_SURFACE)
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(6.0)
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            if ui
                                .checkbox(
                                    &mut all_checked,
                                    RichText::new(tr_format!(
                                        "{0} ({1}/{2})",
                                        group.label(),
                                        selected_in_group,
                                        items.len()
                                    ))
                                    .strong(),
                                )
                                .changed()
                            {
                                for item in &items {
                                    if all_checked {
                                        draft.copy_selected_keys.insert(item.key.clone());
                                    } else {
                                        draft.copy_selected_keys.remove(&item.key);
                                    }
                                }
                            }
                        });
                        for item in items {
                            let mut checked = draft.copy_selected_keys.contains(&item.key);
                            ui.horizontal_wrapped(|ui| {
                                ui.add_space(14.0);
                                if ui.checkbox(&mut checked, &item.label).changed() {
                                    if checked {
                                        draft.copy_selected_keys.insert(item.key.clone());
                                    } else {
                                        draft.copy_selected_keys.remove(&item.key);
                                    }
                                }
                                ui.monospace(
                                    RichText::new(format!(
                                        "{} → {}",
                                        item.from_value, item.to_value
                                    ))
                                    .size(10.5)
                                    .color(theme::TEXT_MUTED),
                                );
                            });
                        }
                    });
                ui.add_space(4.0);
            }
        });

    ui.add_space(6.0);
    ui.horizontal_wrapped(|ui| {
        let can_copy = view.apply_blocked_reason.is_none()
            && !draft.copy_selected_keys.is_empty()
            && draft.copy_source.is_some()
            && draft.copy_dest_branch_id.is_some();
        if ui
            .add_enabled(
                !draft.copy_selected_keys.is_empty() && draft.copy_dest_branch_id.is_some(),
                egui::Button::new(tr("Preview in Compare")),
            )
            .clicked()
            && let Some(dest) = &draft.copy_dest_branch_id
        {
            draft.compare_left = Some(CompareTarget::BranchHead(dest.clone()));
            draft.compare_right = Some(CompareTarget::ProposedCopy);
            draft.tab = UiTab::Compare;
        }
        let apply_btn = ui.add_enabled(
            can_copy,
            egui::Button::new(
                RichText::new(tr_format!("Copy Selected to {0}", view.copy_dest_label)).strong(),
            ),
        );
        if apply_btn.clicked()
            && let (Some(src), Some(dst)) =
                (draft.copy_source.clone(), draft.copy_dest_branch_id.clone())
        {
            *action = UiAction::ApplyCopyAdjustments {
                source: src,
                dest_branch_id: dst,
                keys: draft.copy_selected_keys.clone(),
            };
        }
    });
}

pub(super) fn render_selective_undo_tab(
    ui: &mut Ui,
    body_h: f32,
    draft: &mut UiDraft,
    view: &UiView<'_>,
    action: &mut UiAction,
) {
    ui.horizontal_wrapped(|ui| {
        ui.label(tr("Earlier step to undo:"));
        let current_label = draft
            .selective_target_node_id
            .and_then(|id| {
                view.selective_candidates
                    .iter()
                    .find(|(nid, _, _)| *nid == id)
            })
            .map(|(_, lbl, later)| {
                if *later > 0 {
                    tr_format!("{0} (+{1} later)", lbl, later)
                } else {
                    lbl.clone()
                }
            })
            .unwrap_or_else(|| tr("Choose a step…").to_owned());
        egui::ComboBox::from_id_salt("hb_selective_step_combo")
            .width(240.0)
            .selected_text(current_label)
            .show_ui(ui, |ui| {
                for (nid, lbl, later) in view.selective_candidates {
                    let text = if *later > 0 {
                        tr_format!("{0} (+{1} later edits)", lbl, later)
                    } else {
                        lbl.clone()
                    };
                    if ui
                        .selectable_label(draft.selective_target_node_id == Some(*nid), text)
                        .clicked()
                    {
                        draft.selective_target_node_id = Some(*nid);
                    }
                }
            });
    });

    ui.horizontal_wrapped(|ui| {
        ui.label(tr("If edited again later:"));
        ui.selectable_value(
            &mut draft.selective_policy,
            SelectiveUndoPolicy::ReplayDeltasKeepLater,
            tr("Replay later deltas"),
        )
        .on_hover_text(tr(
            "Subtracts this step's slider delta while keeping later adjustments and masks intact.",
        ));
        ui.selectable_value(
            &mut draft.selective_policy,
            SelectiveUndoPolicy::ForceRevertSuperseded,
            tr("Force revert to pre-step"),
        )
        .on_hover_text(tr(
            "Reverts checked adjustments all the way back to their pre-step value, even if edited later.",
        ));
    });

    ui.separator();

    if let Some(err) = view.selective_error {
        ui.weak(err);
        return;
    }
    let Some(plan) = view.selective_plan else {
        ui.weak(tr(
            "Make at least one Develop edit on the active branch, then pick any earlier step to selectively undo while retaining later edits.",
        ));
        return;
    };

    render_selective_undo_plan(ui, body_h, draft, view, plan, action);
}

fn render_selective_undo_plan(
    ui: &mut Ui,
    body_h: f32,
    draft: &mut UiDraft,
    view: &UiView<'_>,
    plan: &SelectiveUndoPlan,
    action: &mut UiAction,
) {
    ui.horizontal_wrapped(|ui| {
        ui.small(
            RichText::new(tr_format!(
                "Undoing \"{0}\" while retaining {1} subsequent edit step(s).",
                plan.step_label,
                plan.later_step_count
            ))
            .color(theme::TEXT_MUTED),
        );
        if ui.small_button(tr("All")).clicked() {
            draft.selective_selected_keys = plan.items.iter().map(|i| i.key.clone()).collect();
        }
        if ui.small_button(tr("None")).clicked() {
            draft.selective_selected_keys.clear();
        }
    });

    let list_h = (body_h - 195.0).max(100.0);
    egui::ScrollArea::vertical()
        .id_salt("history_branches_selective_scroll")
        .max_height(list_h)
        .show(ui, |ui| {
            if plan.items.is_empty() {
                ui.weak(tr("This step did not modify any Develop adjustments."));
                return;
            }
            for item in &plan.items {
                let mut checked = draft.selective_selected_keys.contains(&item.key);
                egui::Frame::new()
                    .fill(theme::BG_SURFACE)
                    .corner_radius(CornerRadius::same(3))
                    .inner_margin(5.0)
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .checkbox(&mut checked, RichText::new(&item.label).strong())
                                .changed()
                            {
                                if checked {
                                    draft.selective_selected_keys.insert(item.key.clone());
                                } else {
                                    draft.selective_selected_keys.remove(&item.key);
                                }
                            }
                            ui.small(RichText::new(item.group.label()).color(theme::TEXT_MUTED));
                            let (badge_text, badge_color) = conflict_badge(&item.conflict);
                            ui.small(RichText::new(badge_text).color(badge_color));
                        });
                        ui.small(
                            RichText::new(tr_format!(
                                "Step: {0} → {1}   ·   Head: {2} → {3}",
                                item.before_step_value,
                                item.step_value,
                                item.current_value,
                                item.proposed_value
                            ))
                            .monospace()
                            .color(theme::TEXT_MUTED),
                        );
                    });
                ui.add_space(3.0);
            }
        });

    ui.add_space(6.0);
    let any_effect = plan.items.iter().any(|i| i.will_change_head);
    let can_apply = view.apply_blocked_reason.is_none() && any_effect;

    ui.horizontal_wrapped(|ui| {
        if ui
            .add_enabled(any_effect, egui::Button::new(tr("Preview in Compare")))
            .clicked()
        {
            draft.compare_left = Some(CompareTarget::BranchHead(
                view.store.active_branch_id.clone(),
            ));
            draft.compare_right = Some(CompareTarget::ProposedSelectiveUndo);
            draft.tab = UiTab::Compare;
        }
        if ui
            .add_enabled(
                can_apply,
                egui::Button::new(RichText::new(tr("Apply to Active Branch")).strong()),
            )
            .clicked()
        {
            *action = UiAction::ApplySelectiveUndo {
                target_node_id: plan.target_node_id,
                policy: draft.selective_policy,
                keys: draft.selective_selected_keys.clone(),
                new_branch_name: None,
            };
        }
    });

    ui.horizontal(|ui| {
        ui.label(tr("Or into new branch:"));
        ui.add(
            egui::TextEdit::singleline(&mut draft.selective_new_branch_name)
                .hint_text(tr_format!("Without {0}", plan.step_label))
                .desired_width(170.0),
        );
        if ui
            .add_enabled(can_apply, egui::Button::new(tr("Branch & Apply")))
            .clicked()
        {
            let name = if draft.selective_new_branch_name.trim().is_empty() {
                tr_format!("Without {0}", plan.step_label)
            } else {
                draft.selective_new_branch_name.clone()
            };
            *action = UiAction::ApplySelectiveUndo {
                target_node_id: plan.target_node_id,
                policy: draft.selective_policy,
                keys: draft.selective_selected_keys.clone(),
                new_branch_name: Some(name),
            };
            draft.selective_new_branch_name.clear();
        }
    });
}

fn conflict_badge(conflict: &ConflictKind) -> (String, Color32) {
    match conflict {
        ConflictKind::Clean => (
            tr("Clean undo").to_owned(),
            Color32::from_rgb(134, 239, 172),
        ),
        ConflictKind::AdjustedDelta { later_delta_text } => (
            tr_format!("Later delta kept ({0})", later_delta_text),
            Color32::from_rgb(250, 204, 21),
        ),
        ConflictKind::SupersededByLaterEdit => {
            (tr("Superseded by later edit").to_owned(), theme::TEXT_MUTED)
        }
        ConflictKind::MaskModifiedLater => (
            tr("Mask modified later").to_owned(),
            Color32::from_rgb(250, 204, 21),
        ),
        ConflictKind::MaskCapacityReached => {
            (tr("Mask limit reached").to_owned(), Color32::LIGHT_RED)
        }
    }
}
