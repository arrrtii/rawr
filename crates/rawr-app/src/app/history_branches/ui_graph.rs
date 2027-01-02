//! Visual metro/commit-graph panel for exploring History Branches and branching from steps.
//!
//! Renders precomputed [`GraphRow`] entries in a scrollable pane using `egui::Painter`
//! with lane rails, fork connectors, branch-head badges, and contextual step actions.

use super::layout::GraphRow;
use super::ui::{CompareTarget, UiAction, UiDraft, UiTab, UiView, branch_color};
use crate::i18n::tr;
use crate::theme;
use egui::{
    Align, Color32, CornerRadius, FontId, Layout, Pos2, Rect, RichText, Sense, Stroke, StrokeKind,
    Ui, pos2, vec2,
};

const ROW_HEIGHT: f32 = 46.0;
const LANE_SPACING: f32 = 16.0;
const LANE_LEFT_PAD: f32 = 12.0;

pub(super) fn render_graph_column(
    ui: &mut Ui,
    body_h: f32,
    draft: &mut UiDraft,
    view: &UiView<'_>,
    action: &mut UiAction,
) {
    ui.horizontal(|ui| {
        ui.strong(tr("Visual History Graph"));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.small(
                RichText::new(tr_format!("{0} steps", view.layout.rows.len()))
                    .color(theme::TEXT_MUTED),
            );
        });
    });
    ui.add_space(2.0);

    let footer_h = if draft.fork_open { 156.0 } else { 92.0 };
    let graph_h = (body_h - footer_h - 24.0).max(140.0);

    egui::Frame::new()
        .fill(theme::BG_DEEP)
        .corner_radius(CornerRadius::same(4))
        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
        .inner_margin(egui::Margin::symmetric(4, 4))
        .show(ui, |ui| {
            egui::ScrollArea::vertical()
                .id_salt("history_branches_graph_scroll")
                .max_height(graph_h)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    if view.layout.rows.is_empty() {
                        ui.weak(tr("No history steps recorded yet."));
                        return;
                    }
                    let visible_lanes = view.layout.lane_count.min(6);
                    let rail_w = LANE_LEFT_PAD * 2.0 + (visible_lanes as f32) * LANE_SPACING;
                    for (row_idx, row) in view.layout.rows.iter().enumerate() {
                        render_graph_row(ui, row_idx, row, rail_w, draft, view);
                    }
                });
        });

    ui.add_space(6.0);
    render_selected_step_actions(ui, draft, view, action);
}

fn render_graph_row(
    ui: &mut Ui,
    row_idx: usize,
    row: &GraphRow,
    rail_w: f32,
    draft: &mut UiDraft,
    view: &UiView<'_>,
) {
    let is_selected = draft.selected_node_id == Some(row.node_id);
    let is_left = is_compare_node(draft.compare_left.as_ref(), row, view);
    let is_right = is_compare_node(draft.compare_right.as_ref(), row, view);

    let avail_w = ui.available_width().max(180.0);
    let (rect, response) = ui.allocate_exact_size(vec2(avail_w, ROW_HEIGHT), Sense::click());
    if response.clicked() {
        draft.selected_node_id = Some(row.node_id);
    }

    if !ui.is_rect_visible(rect) {
        return;
    }

    let painter = ui.painter_at(rect);
    let bg = if is_selected {
        theme::ACCENT_COPPER_SOFT
    } else if response.hovered() {
        theme::BG_SURFACE_HOVER
    } else if row.is_active_head {
        theme::BG_CARD_ELEVATED
    } else {
        Color32::TRANSPARENT
    };
    if bg != Color32::TRANSPARENT {
        painter.rect_filled(rect.shrink(1.0), CornerRadius::same(3), bg);
    }
    if is_selected {
        painter.rect_stroke(
            rect.shrink(1.0),
            CornerRadius::same(3),
            Stroke::new(1.0, theme::ACCENT_COPPER),
            StrokeKind::Inside,
        );
    }

    paint_lane_rails(&painter, rect, row_idx, row);

    let text_left = rect.left() + rail_w + 4.0;
    let text_right = rect.right() - 6.0;
    let text_color = if row.is_undone_on_active {
        theme::TEXT_MUTED
    } else if is_selected {
        theme::TEXT_ON_SELECTED
    } else {
        theme::TEXT_PRIMARY
    };

    // First line: step title + badges.
    let mut cursor_x = text_left;
    let top_y = rect.top() + 13.0;
    if is_left {
        cursor_x = paint_pill(
            &painter,
            pos2(cursor_x, top_y),
            "A",
            Color32::from_rgb(56, 130, 214),
            Color32::WHITE,
        ) + 4.0;
    }
    if is_right {
        cursor_x = paint_pill(
            &painter,
            pos2(cursor_x, top_y),
            "B",
            theme::ACCENT_COPPER,
            theme::TEXT_ON_COPPER,
        ) + 4.0;
    }
    if let Some(kind_badge) = row.kind.badge_label() {
        cursor_x = paint_pill(
            &painter,
            pos2(cursor_x, top_y),
            kind_badge,
            theme::BG_CONTROL,
            theme::TEXT_MUTED,
        ) + 4.0;
    }
    for (_, bname, bcolor, is_active) in row.head_badges.iter().take(2) {
        let fill = if *is_active {
            branch_color(*bcolor)
        } else {
            branch_color(*bcolor).gamma_multiply(0.35)
        };
        let fg = if *is_active {
            theme::TEXT_ON_COPPER
        } else {
            theme::TEXT_PRIMARY
        };
        cursor_x = paint_pill(&painter, pos2(cursor_x, top_y), bname, fill, fg) + 4.0;
    }

    let title_galley =
        ui.painter()
            .layout_no_wrap(row.label.clone(), FontId::proportional(11.5), text_color);
    painter
        .with_clip_rect(Rect::from_min_max(
            pos2(cursor_x, rect.top()),
            pos2(text_right, rect.top() + 24.0),
        ))
        .galley(
            pos2(cursor_x, top_y - title_galley.size().y * 0.5),
            title_galley,
            text_color,
        );

    // Second line: concise cached diff summary.
    let summary_y = rect.top() + 32.0;
    let summary_galley = ui.painter().layout_no_wrap(
        row.change_summary.clone(),
        FontId::proportional(10.0),
        theme::TEXT_MUTED,
    );
    painter
        .with_clip_rect(Rect::from_min_max(
            pos2(text_left, rect.top() + 22.0),
            pos2(text_right, rect.bottom()),
        ))
        .galley(
            pos2(text_left, summary_y - summary_galley.size().y * 0.5),
            summary_galley,
            theme::TEXT_MUTED,
        );
}

fn paint_lane_rails(painter: &egui::Painter, rect: Rect, row_idx: usize, row: &GraphRow) {
    let lane_x = |lane: usize| rect.left() + LANE_LEFT_PAD + (lane.min(5) as f32) * LANE_SPACING;
    let cy = rect.center().y;
    let node_x = lane_x(row.lane);
    let node_color = branch_color(row.color_idx);

    for &(l_idx, l_color) in &row.active_lanes {
        let x = lane_x(l_idx);
        let c = branch_color(l_color).gamma_multiply(0.55);
        let top = if l_idx == row.lane && row_idx == 0 {
            cy
        } else {
            rect.top()
        };
        let bottom = if l_idx == row.lane && row.parent_row_idx.is_none() {
            cy
        } else {
            rect.bottom()
        };
        painter.line_segment([pos2(x, top), pos2(x, bottom)], Stroke::new(1.8, c));
    }

    // Draw angled fork connector when this node's parent lives on another lane.
    if let Some(parent_lane) = row.parent_lane
        && parent_lane != row.lane
    {
        let px = lane_x(parent_lane);
        let mid_y = rect.bottom() - 4.0;
        painter.line_segment(
            [pos2(node_x, cy), pos2(node_x, mid_y)],
            Stroke::new(2.0, node_color),
        );
        painter.line_segment(
            [pos2(node_x, mid_y), pos2(px, rect.bottom())],
            Stroke::new(2.0, node_color),
        );
    }

    // Draw node marker dot (copper outer ring for active Develop head).
    let radius = if row.is_active_head || !row.head_badges.is_empty() {
        5.0
    } else if row.is_on_active_lineage {
        4.0
    } else {
        3.4
    };
    let dot_color = if row.is_on_active_lineage || !row.head_badges.is_empty() {
        node_color
    } else {
        node_color.gamma_multiply(0.7)
    };
    if row.is_active_head {
        painter.circle_stroke(
            pos2(node_x, cy),
            radius + 3.0,
            Stroke::new(1.6, theme::ACCENT_COPPER),
        );
    }
    if row.is_undone_on_active {
        painter.circle_filled(pos2(node_x, cy), radius, theme::BG_DEEP);
        painter.circle_stroke(pos2(node_x, cy), radius, Stroke::new(1.6, dot_color));
    } else {
        painter.circle_filled(pos2(node_x, cy), radius, dot_color);
        if row.is_active_head {
            painter.circle_filled(pos2(node_x, cy), 2.0, theme::BG_DEEP);
        }
    }
}

fn paint_pill(
    painter: &egui::Painter,
    left_center: Pos2,
    text: &str,
    fill: Color32,
    fg: Color32,
) -> f32 {
    let galley = painter.layout_no_wrap(text.to_owned(), FontId::proportional(9.5), fg);
    let pad_x = 5.0;
    let w = (galley.size().x + pad_x * 2.0).min(88.0);
    let h = 15.0;
    let rect = Rect::from_min_size(pos2(left_center.x, left_center.y - h * 0.5), vec2(w, h));
    painter.rect_filled(rect, CornerRadius::same(3), fill);
    painter.with_clip_rect(rect.shrink2(vec2(2.0, 0.0))).galley(
        pos2(rect.left() + pad_x, rect.center().y - galley.size().y * 0.5),
        galley,
        fg,
    );
    rect.right()
}

fn is_compare_node(target: Option<&CompareTarget>, row: &GraphRow, view: &UiView<'_>) -> bool {
    match target {
        Some(CompareTarget::Node(id)) => *id == row.node_id,
        Some(CompareTarget::BranchHead(bid)) => view
            .store
            .branch(bid)
            .is_some_and(|b| b.head_node_id == row.node_id),
        _ => false,
    }
}

fn render_selected_step_actions(
    ui: &mut Ui,
    draft: &mut UiDraft,
    view: &UiView<'_>,
    action: &mut UiAction,
) {
    let Some(node_id) = draft.selected_node_id else {
        ui.weak(tr(
            "Click any step in the graph to jump, branch, compare, or selectively undo.",
        ));
        return;
    };
    let Some(node) = view.store.node(node_id) else {
        return;
    };
    let on_active_lineage = view.layout.active_lineage_ids.contains(&node_id);
    let can_selective_undo = on_active_lineage && node.parent_id.is_some();
    let can_mutate = view.apply_blocked_reason.is_none();

    egui::Frame::new()
        .fill(theme::BG_SURFACE)
        .corner_radius(CornerRadius::same(4))
        .inner_margin(6.0)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(&node.label).strong().size(11.5));
                if let Some(badge) = node.kind.badge_label() {
                    ui.small(RichText::new(badge).color(theme::TEXT_MUTED));
                }
            });
            ui.add_space(3.0);

            ui.horizontal_wrapped(|ui| {
                let jump_btn = ui.add_enabled(can_mutate, egui::Button::new(tr("Jump Here")));
                if jump_btn.clicked() {
                    *action = UiAction::JumpToNode(node_id);
                }

                if ui
                    .selectable_label(draft.fork_open, tr("Branch From Here…"))
                    .clicked()
                {
                    draft.fork_open = !draft.fork_open;
                    if draft.fork_open && draft.fork_name.trim().is_empty() {
                        draft.fork_name = tr_format!("Branch {0}", view.store.branches.len() + 1);
                    }
                }

                let undo_btn = ui
                    .add_enabled(can_selective_undo, egui::Button::new(tr("Selective Undo…")))
                    .on_disabled_hover_text(tr(
                        "Select a non-root step on the active branch to selectively undo it.",
                    ));
                if undo_btn.clicked() {
                    draft.selective_target_node_id = Some(node_id);
                    draft.tab = UiTab::SelectiveUndo;
                }

                if ui.small_button(tr("Set A")).clicked() {
                    draft.compare_left = Some(CompareTarget::Node(node_id));
                    draft.tab = UiTab::Compare;
                }
                if ui.small_button(tr("Set B")).clicked() {
                    draft.compare_right = Some(CompareTarget::Node(node_id));
                    draft.tab = UiTab::Compare;
                }
                if ui
                    .add_enabled(can_mutate, egui::Button::new(tr("Snapshot")).small())
                    .on_hover_text(tr("Save this history step as a named Sidecar Snapshot"))
                    .clicked()
                {
                    *action = UiAction::SaveNodeAsSnapshot {
                        node_id,
                        name: node.label.clone(),
                    };
                }
            });

            if draft.fork_open {
                ui.separator();
                ui.horizontal(|ui| {
                    ui.label(tr("Name:"));
                    ui.add(
                        egui::TextEdit::singleline(&mut draft.fork_name)
                            .hint_text(tr("e.g. Warm Sunset, B&W Print"))
                            .desired_width(ui.available_width().max(110.0)),
                    );
                });
                ui.horizontal(|ui| {
                    ui.checkbox(&mut draft.fork_link_vc, tr("Link as Sidecar Virtual Copy"))
                        .on_hover_text(tr(
                            "Also saves this branch as a RAWr Virtual Copy in .rawr.json.",
                        ));
                });
                ui.horizontal(|ui| {
                    let valid = !draft.fork_name.trim().is_empty() && can_mutate;
                    if ui
                        .add_enabled(valid, egui::Button::new(tr("Create Named Branch")))
                        .clicked()
                    {
                        *action = UiAction::CreateBranch {
                            from_node_id: node_id,
                            name: draft.fork_name.clone(),
                            notes: draft.fork_notes.clone(),
                            link_virtual_copy: draft.fork_link_vc,
                        };
                        draft.fork_open = false;
                        draft.fork_name.clear();
                        draft.fork_notes.clear();
                    }
                    if ui.button(tr("Cancel")).clicked() {
                        draft.fork_open = false;
                    }
                });
            }
        });
}
