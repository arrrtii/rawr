//! Modal shell, branch strip, and View -> Action contracts for History Branches.
//!
//! Strict View -> Action separation: no filesystem I/O, thread spawning, or `RawrApp`
//! mutations occur inside widget closures.

use super::layout::GraphLayout;
use super::model::{PhotoBranchStore, SidecarLink};
use super::recipe_diff::{AdjustmentChange, AdjustmentKey};
use super::selective_undo::{SelectiveUndoPlan, SelectiveUndoPolicy};
use super::store::CorruptStoreNotice;
use super::ui_compare::render_compare_tab;
use super::ui_graph::render_graph_column;
use super::ui_ops::{render_copy_tab, render_selective_undo_tab};
use crate::i18n::tr;
use crate::theme;
use egui::{
    Align, Color32, Context, CornerRadius, Id, Layout, RichText, Stroke, TextureHandle, Ui, vec2,
};
use rawr_core::Snapshot;
use std::collections::HashSet;
use std::path::PathBuf;

pub(super) const BRANCH_COLORS: [Color32; 6] = [
    theme::ACCENT_COPPER,             // Copper (Master)
    Color32::from_rgb(96, 165, 250),  // Steel Blue
    Color32::from_rgb(74, 222, 128),  // Sage Green
    Color32::from_rgb(250, 204, 21),  // Warm Amber
    Color32::from_rgb(192, 132, 252), // Soft Violet
    Color32::from_rgb(251, 113, 133), // Coral Rose
];

pub(super) fn branch_color(idx: u8) -> Color32 {
    BRANCH_COLORS[usize::from(idx) % BRANCH_COLORS.len()]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum UiTab {
    #[default]
    Compare,
    CopyAdjustments,
    SelectiveUndo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum CompareModeUi {
    #[default]
    Split,
    SideBySide,
    Toggle,
}

/// Addressable recipe source for Visual Compare and Cross-Branch Copy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum CompareTarget {
    BranchHead(String),
    Node(u64),
    ProposedCopy,
    ProposedSelectiveUndo,
}

/// UI-local form state owned by `HistoryBranches`.
pub(super) struct UiDraft {
    pub tab: UiTab,
    pub selected_node_id: Option<u64>,
    pub fork_open: bool,
    pub fork_name: String,
    pub fork_notes: String,
    pub fork_link_vc: bool,
    pub rename_branch_id: Option<String>,
    pub rename_text: String,
    pub confirm_delete_branch_id: Option<String>,
    pub compare_left: Option<CompareTarget>,
    pub compare_right: Option<CompareTarget>,
    pub compare_mode: CompareModeUi,
    pub compare_split: f32,
    pub compare_toggle_show_right: bool,
    pub compare_hires: bool,
    pub compare_loupe_zoom: u8,
    pub compare_focus: [f32; 2],
    pub copy_source: Option<CompareTarget>,
    pub copy_dest_branch_id: Option<String>,
    pub copy_selected_keys: HashSet<AdjustmentKey>,
    pub copy_last_pair: Option<(u64, u64)>,
    pub selective_target_node_id: Option<u64>,
    pub selective_policy: SelectiveUndoPolicy,
    pub selective_selected_keys: HashSet<AdjustmentKey>,
    pub selective_last_target: Option<u64>,
    pub selective_new_branch_name: String,
}

impl Default for UiDraft {
    fn default() -> Self {
        Self {
            tab: UiTab::Compare,
            selected_node_id: None,
            fork_open: false,
            fork_name: String::new(),
            fork_notes: String::new(),
            fork_link_vc: false,
            rename_branch_id: None,
            rename_text: String::new(),
            confirm_delete_branch_id: None,
            compare_left: None,
            compare_right: None,
            compare_mode: CompareModeUi::Split,
            compare_split: 0.5,
            compare_toggle_show_right: false,
            compare_hires: false,
            compare_loupe_zoom: 0,
            compare_focus: [0.5, 0.5],
            copy_source: None,
            copy_dest_branch_id: None,
            copy_selected_keys: HashSet::new(),
            copy_last_pair: None,
            selective_target_node_id: None,
            selective_policy: SelectiveUndoPolicy::ReplayDeltasKeepLater,
            selective_selected_keys: HashSet::new(),
            selective_last_target: None,
            selective_new_branch_name: String::new(),
        }
    }
}

pub(super) struct UiView<'a> {
    pub photo_label: &'a str,
    pub is_file_backed: bool,
    pub store: &'a PhotoBranchStore,
    pub layout: &'a GraphLayout,
    pub sidecar_snapshots: &'a [Snapshot],
    pub left_label: &'a str,
    pub right_label: &'a str,
    pub left_tex: Option<&'a TextureHandle>,
    pub right_tex: Option<&'a TextureHandle>,
    pub preview_busy: bool,
    pub preview_error: Option<&'a str>,
    pub has_decoded_photo: bool,
    pub compare_diffs: &'a [AdjustmentChange],
    pub copy_diffs: &'a [AdjustmentChange],
    pub copy_source_label: &'a str,
    pub copy_dest_label: &'a str,
    pub selective_plan: Option<&'a SelectiveUndoPlan>,
    pub selective_error: Option<&'a str>,
    pub selective_candidates: &'a [(u64, String, usize)],
    pub apply_blocked_reason: Option<&'a str>,
    pub corrupt_notice: Option<&'a CorruptStoreNotice>,
    pub store_save_dirty: bool,
    pub error: Option<&'a str>,
    pub status: Option<&'a str>,
}

pub(super) enum UiAction {
    None,
    Close,
    SwitchBranch(String),
    JumpToNode(u64),
    CreateBranch {
        from_node_id: u64,
        name: String,
        notes: String,
        link_virtual_copy: bool,
    },
    RenameBranch {
        branch_id: String,
        name: String,
    },
    DeleteBranch(String),
    LinkBranchToVirtualCopy(String),
    SaveNodeAsSnapshot {
        node_id: u64,
        name: String,
    },
    ImportSnapshotAsBranch(String),
    ApplyCopyAdjustments {
        source: CompareTarget,
        dest_branch_id: String,
        keys: HashSet<AdjustmentKey>,
    },
    ApplySelectiveUndo {
        target_node_id: u64,
        policy: SelectiveUndoPolicy,
        keys: HashSet<AdjustmentKey>,
        new_branch_name: Option<String>,
    },
    RetrySaveStore,
    QuarantineCorruptStore(PathBuf),
    DismissError,
    DismissStatus,
}

pub(super) fn show_modal(ctx: &Context, draft: &mut UiDraft, view: &UiView<'_>) -> UiAction {
    let mut action = UiAction::None;
    let modal = egui::Modal::new(Id::unique("history-branches-modal")).show(ctx, |ui| {
        let avail = ctx.content_rect().size() - vec2(48.0, 64.0);
        let width = avail.x.clamp(620.0, 1220.0);
        let body_h = (avail.y - 148.0).clamp(300.0, 640.0);
        ui.set_width(width);

        render_header(ui, view, &mut action);
        ui.separator();
        render_banners(ui, view, &mut action);
        render_branch_strip(ui, draft, view, &mut action);
        ui.separator();

        ui.horizontal_top(|ui| {
            let graph_w = (width * 0.37).clamp(260.0, 410.0);
            ui.vertical(|ui| {
                ui.set_width(graph_w);
                render_graph_column(ui, body_h, draft, view, &mut action);
            });
            ui.separator();
            ui.vertical(|ui| {
                ui.set_width((width - graph_w - 24.0).max(320.0));
                render_right_tabs(ui, body_h, draft, view, &mut action);
            });
        });
    });

    if modal.should_close() {
        UiAction::Close
    } else {
        action
    }
}

fn render_header(ui: &mut Ui, view: &UiView<'_>, action: &mut UiAction) {
    ui.horizontal_wrapped(|ui| {
        ui.heading(tr("History Branches & Selective Undo"));
        ui.label(
            RichText::new(tr_format!("Photo: {0}", view.photo_label))
                .size(11.5)
                .color(theme::TEXT_MUTED),
        );
        if !view.is_file_backed {
            ui.small(
                RichText::new(tr("Session only (open a saved photo to persist branches)"))
                    .color(Color32::from_rgb(250, 204, 21)),
            );
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui.button(tr("Close")).clicked() {
                *action = UiAction::Close;
            }
            ui.weak(tr_format!(
                "{0} branch(es) · {1} step(s)",
                view.store.branches.len(),
                view.store.nodes.len()
            ));
        });
    });
}

fn render_banners(ui: &mut Ui, view: &UiView<'_>, action: &mut UiAction) {
    if let Some(reason) = view.apply_blocked_reason {
        ui.small(RichText::new(reason).color(Color32::from_rgb(250, 204, 21)));
    }
    if let Some(notice) = view.corrupt_notice {
        egui::Frame::new()
            .fill(theme::BG_SURFACE)
            .corner_radius(CornerRadius::same(4))
            .stroke(Stroke::new(1.0, Color32::from_rgb(250, 204, 21)))
            .inner_margin(6.0)
            .show(ui, |ui| {
                ui.colored_label(
                    Color32::from_rgb(250, 204, 21),
                    tr_format!(
                        "[{0}] Saved branch history \"{1}\" could not be loaded and was left untouched. Automatic branch saving is paused.",
                        notice.kind.label(),
                        notice.file_name
                    ),
                );
                ui.horizontal_wrapped(|ui| {
                    ui.small(&notice.reason);
                    if notice.can_quarantine
                        && ui
                            .small_button(tr("Back up damaged file & start fresh"))
                            .clicked()
                    {
                        *action = UiAction::QuarantineCorruptStore(notice.path.clone());
                    }
                });
            });
        ui.add_space(4.0);
    }
    if view.store_save_dirty && view.corrupt_notice.is_none() {
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(
                Color32::from_rgb(250, 204, 21),
                tr("Branch history has unsaved changes."),
            );
            if ui.small_button(tr("Retry Save")).clicked() {
                *action = UiAction::RetrySaveStore;
            }
        });
    }
    if let Some(err) = view.error {
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(ui.visuals().error_fg_color, err);
            if ui.small_button(tr("Dismiss")).clicked() {
                *action = UiAction::DismissError;
            }
        });
    }
    if let Some(msg) = view.status {
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(Color32::from_rgb(134, 239, 172), msg);
            if ui.small_button(tr("Dismiss")).clicked() {
                *action = UiAction::DismissStatus;
            }
        });
    }
}

fn render_branch_strip(ui: &mut Ui, draft: &mut UiDraft, view: &UiView<'_>, action: &mut UiAction) {
    let can_mutate = view.apply_blocked_reason.is_none();
    ui.horizontal_wrapped(|ui| {
        ui.strong(tr("Branches:"));
        for branch in &view.store.branches {
            let is_active = branch.id == view.store.active_branch_id;
            let color = branch_color(branch.color_idx);
            let mut label = branch.name.clone();
            if let Some(badge) = branch.sidecar_link.badge() {
                label.push_str(&format!(" [{badge}]"));
            }
            let btn = egui::Button::new(RichText::new(label).color(if is_active {
                theme::TEXT_ON_SELECTED
            } else {
                theme::TEXT_PRIMARY
            }))
            .fill(if is_active {
                theme::ACCENT_COPPER_SOFT
            } else {
                theme::BG_CONTROL
            })
            .stroke(Stroke::new(
                1.0,
                if is_active {
                    color
                } else {
                    theme::BORDER_HAIRLINE
                },
            ));
            if ui.add_enabled(can_mutate || is_active, btn).clicked() && !is_active {
                *action = UiAction::SwitchBranch(branch.id.clone());
                draft.confirm_delete_branch_id = None;
            }
        }

        ui.separator();
        let active_branch = view.store.active_branch();
        if let Some(active) = active_branch {
            if draft.rename_branch_id.as_deref() == Some(active.id.as_str()) {
                ui.add(
                    egui::TextEdit::singleline(&mut draft.rename_text)
                        .desired_width(130.0)
                        .char_limit(80),
                );
                if ui.small_button(tr("Save")).clicked() {
                    *action = UiAction::RenameBranch {
                        branch_id: active.id.clone(),
                        name: draft.rename_text.clone(),
                    };
                    draft.rename_branch_id = None;
                }
                if ui.small_button(tr("Cancel")).clicked() {
                    draft.rename_branch_id = None;
                }
            } else {
                if ui.small_button(tr("Rename")).clicked() {
                    draft.rename_branch_id = Some(active.id.clone());
                    draft.rename_text = active.name.clone();
                }
                if view.is_file_backed
                    && active.sidecar_link == SidecarLink::None
                    && ui
                        .add_enabled(can_mutate, egui::Button::new(tr("Link VC")).small())
                        .on_hover_text(tr("Create a linked Sidecar Virtual Copy for this branch"))
                        .clicked()
                {
                    *action = UiAction::LinkBranchToVirtualCopy(active.id.clone());
                }
                if view.store.branches.len() > 1 {
                    if draft.confirm_delete_branch_id.as_deref() == Some(active.id.as_str()) {
                        if ui
                            .small_button(
                                RichText::new(tr("Confirm Delete")).color(Color32::LIGHT_RED),
                            )
                            .clicked()
                        {
                            *action = UiAction::DeleteBranch(active.id.clone());
                            draft.confirm_delete_branch_id = None;
                        }
                        if ui.small_button(tr("Cancel")).clicked() {
                            draft.confirm_delete_branch_id = None;
                        }
                    } else if ui.small_button(tr("Delete")).clicked() {
                        draft.confirm_delete_branch_id = Some(active.id.clone());
                    }
                }
            }
        }

        if !view.sidecar_snapshots.is_empty() {
            ui.menu_button(tr("Import Snapshot"), |ui| {
                for snap in view.sidecar_snapshots {
                    if ui.button(&snap.name).clicked() {
                        *action = UiAction::ImportSnapshotAsBranch(snap.id.clone());
                        ui.close();
                    }
                }
            });
        }
    });
}

fn render_right_tabs(
    ui: &mut Ui,
    body_h: f32,
    draft: &mut UiDraft,
    view: &UiView<'_>,
    action: &mut UiAction,
) {
    ui.horizontal(|ui| {
        ui.selectable_value(&mut draft.tab, UiTab::Compare, tr("Visual Compare"));
        ui.selectable_value(
            &mut draft.tab,
            UiTab::CopyAdjustments,
            tr("Copy Between Branches"),
        );
        ui.selectable_value(&mut draft.tab, UiTab::SelectiveUndo, tr("Selective Undo"));
    });
    ui.separator();

    match draft.tab {
        UiTab::Compare => render_compare_tab(ui, body_h, draft, view),
        UiTab::CopyAdjustments => render_copy_tab(ui, body_h, draft, view, action),
        UiTab::SelectiveUndo => render_selective_undo_tab(ui, body_h, draft, view, action),
    }
}
