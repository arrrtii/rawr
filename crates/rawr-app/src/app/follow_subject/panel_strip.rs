//! Bottom frame selector filmstrip, footer hints, frame sorting, paging, and
//! relative comparison benchmarks for Follow Subject.

use super::align::feature_size_px;
use super::pane_ui::CompareBenchmarks;
use super::panel::PanelState;
use super::types::{FrameRecord, MatchState, SortOrder, UiAction, ViewState};
use crate::i18n::tr;
use crate::theme;
use egui::{
    Color32, CornerRadius, Margin, Pos2, Rect, RichText, ScrollArea, Sense, Stroke, Ui, pos2, vec2,
};
use rawr_core::PickFlag;

pub(super) fn render_bottom_strip(
    ui: &mut Ui,
    state: &mut PanelState<'_>,
    ordered: &[usize],
    visible: &[usize],
    total_pages: usize,
) {
    ui.horizontal(|ui| {
        if total_pages > 1 {
            if ui
                .add_enabled(state.view.page > 0, egui::Button::new("<").small())
                .clicked()
            {
                state.view.page = state.view.page.saturating_sub(1);
            }
            ui.label(
                RichText::new(format!("{}/{}", state.view.page + 1, total_pages))
                    .monospace()
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            );
            if ui
                .add_enabled(
                    state.view.page + 1 < total_pages,
                    egui::Button::new(">").small(),
                )
                .clicked()
            {
                state.view.page += 1;
            }
            ui.separator();
        }

        ScrollArea::horizontal()
            .id_salt("follow_subject_strip")
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    for (pos, &idx) in ordered.iter().enumerate() {
                        let frame = &state.frames[idx];
                        let is_vis = visible.contains(&idx);
                        let is_ref = idx == state.reference_idx;
                        let border = if is_ref {
                            theme::appearance(ui).accent()
                        } else if is_vis {
                            theme::BORDER_SUBTLE
                        } else {
                            theme::BORDER_HAIRLINE
                        };
                        let resp = egui::Frame::new()
                            .fill(if is_vis {
                                theme::BG_CARD_ELEVATED
                            } else {
                                theme::BG_CARD
                            })
                            .corner_radius(CornerRadius::same(4))
                            .inner_margin(Margin::same(4))
                            .stroke(Stroke::new(if is_vis { 1.5 } else { 1.0 }, border))
                            .show(ui, |ui| {
                                ui.set_width(92.0);
                                ui.vertical(|ui| {
                                    let (thumb_rect, _) =
                                        ui.allocate_exact_size(vec2(84.0, 52.0), Sense::hover());
                                    if let Some(tex) = &frame.preview {
                                        let sz = tex.resolution_vec2();
                                        if sz.x > 0.0 && sz.y > 0.0 {
                                            let fit = Rect::from_center_size(
                                                thumb_rect.center(),
                                                sz * (thumb_rect.size() / sz).min_elem(),
                                            );
                                            ui.painter().image(
                                                tex.id(),
                                                fit,
                                                Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)),
                                                Color32::WHITE,
                                            );
                                        }
                                    }
                                    let dot_color = match &frame.match_state {
                                        MatchState::Reference { .. } => theme::ACCENT_COPPER,
                                        MatchState::Matched { .. } => {
                                            Color32::from_rgb(34, 197, 94)
                                        }
                                        MatchState::Ambiguous { .. } => {
                                            Color32::from_rgb(245, 158, 11)
                                        }
                                        MatchState::Manual { .. } => {
                                            Color32::from_rgb(56, 189, 248)
                                        }
                                        _ => Color32::from_rgb(239, 68, 68),
                                    };
                                    ui.painter().circle_filled(
                                        pos2(thumb_rect.left() + 6.0, thumb_rect.top() + 6.0),
                                        4.0,
                                        dot_color,
                                    );
                                    if frame.input.curation.flag == PickFlag::Picked {
                                        ui.painter().text(
                                            pos2(thumb_rect.right() - 4.0, thumb_rect.top() + 2.0),
                                            egui::Align2::RIGHT_TOP,
                                            "P",
                                            egui::FontId::proportional(10.0),
                                            Color32::from_rgb(34, 197, 94),
                                        );
                                    } else if frame.input.curation.flag == PickFlag::Rejected {
                                        ui.painter().text(
                                            pos2(thumb_rect.right() - 4.0, thumb_rect.top() + 2.0),
                                            egui::Align2::RIGHT_TOP,
                                            "X",
                                            egui::FontId::proportional(10.0),
                                            Color32::from_rgb(239, 68, 68),
                                        );
                                    }
                                    let sharp_txt = frame
                                        .effective_sharpness()
                                        .map(|(s, _)| format!("S{:.0}", s * 100.0))
                                        .unwrap_or_else(|| "—".to_owned());
                                    let blink_txt = if frame.blink_likely { " !" } else { "" };
                                    ui.label(
                                        RichText::new(format!(
                                            "#{} {}{}",
                                            idx + 1,
                                            sharp_txt,
                                            blink_txt
                                        ))
                                        .monospace()
                                        .size(10.0)
                                        .color(theme::TEXT_PRIMARY),
                                    );
                                });
                            })
                            .response
                            .interact(Sense::click());
                        if resp.clicked() {
                            state.view.focused_frame = idx;
                            let slots = state.view.layout.slots();
                            if state.view.pin_reference && idx != state.reference_idx {
                                let cand_pos = ordered
                                    .iter()
                                    .filter(|&&i| i != state.reference_idx)
                                    .position(|&i| i == idx)
                                    .unwrap_or(0);
                                state.view.page = cand_pos / slots.saturating_sub(1).max(1);
                            } else if !state.view.pin_reference {
                                state.view.page = pos / slots.max(1);
                            }
                        }
                        resp.on_hover_text(&frame.input.display_name);
                    }
                });
            });
    });
}

pub(super) fn render_footer_hints(ui: &mut Ui, state: &PanelState<'_>, action: &mut UiAction) {
    let dismissed = state.frames.iter().filter(|f| f.dismissed).count();
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(tr(
                "Drag: synced pan · Alt+Drag: nudge one frame · Scroll: zoom · Double-click / Space: 100% · P/X: flag · 1–5: rate · Arrows: page",
            ))
            .size(10.5)
            .color(theme::TEXT_MUTED),
        );
        if dismissed > 0 {
            ui.separator();
            if ui
                .small_button(tr_format!("Restore dismissed ({0})", dismissed))
                .clicked()
            {
                *action = UiAction::RestoreAllDismissed;
            }
        }
    });
}

pub(super) fn build_ordered_indices(
    frames: &[FrameRecord],
    reference_idx: usize,
    view: &ViewState,
) -> Vec<usize> {
    let mut out: Vec<usize> = frames
        .iter()
        .enumerate()
        .filter(|&(i, f)| {
            !f.dismissed && (!view.only_matched || i == reference_idx || f.match_state.is_aligned())
        })
        .map(|(i, _)| i)
        .collect();

    match view.sort_order {
        SortOrder::Original => {}
        SortOrder::Sharpest => {
            out.sort_by(|&a, &b| {
                let sa = frames[a].effective_sharpness().map_or(-1.0, |(s, _)| s);
                let sb = frames[b].effective_sharpness().map_or(-1.0, |(s, _)| s);
                sb.total_cmp(&sa).then_with(|| a.cmp(&b))
            });
        }
        SortOrder::BestEyes => {
            out.sort_by(|&a, &b| {
                let score = |f: &FrameRecord| {
                    let expr = f.expression.map_or(-1.0, |e| e.score());
                    if f.blink_likely { expr - 0.5 } else { expr }
                };
                score(&frames[b])
                    .total_cmp(&score(&frames[a]))
                    .then_with(|| a.cmp(&b))
            });
        }
    }
    out
}

pub(super) fn compute_visible_slots(
    ordered: &[usize],
    reference_idx: usize,
    pin_reference: bool,
    slots: usize,
    page: &mut usize,
) -> (Vec<usize>, usize) {
    let slots = slots.max(1);
    if ordered.is_empty() {
        *page = 0;
        return (Vec::new(), 1);
    }

    if pin_reference && ordered.contains(&reference_idx) && slots > 1 {
        let others: Vec<usize> = ordered
            .iter()
            .copied()
            .filter(|&i| i != reference_idx)
            .collect();
        let per_page = (slots - 1).max(1);
        let total_pages = others.len().div_ceil(per_page).max(1);
        *page = (*page).min(total_pages - 1);
        let mut vis = Vec::with_capacity(slots);
        vis.push(reference_idx);
        vis.extend(others.into_iter().skip(*page * per_page).take(per_page));
        (vis, total_pages)
    } else {
        let total_pages = ordered.len().div_ceil(slots).max(1);
        *page = (*page).min(total_pages - 1);
        let vis = ordered
            .iter()
            .copied()
            .skip(*page * slots)
            .take(slots)
            .collect();
        (vis, total_pages)
    }
}

pub(super) fn compute_benchmarks(state: &PanelState<'_>) -> CompareBenchmarks {
    let ref_frame = state.frames.get(state.reference_idx);
    let ref_dims = ref_frame
        .map(|f| {
            if f.full_dims[0] > 0 && f.full_dims[1] > 0 {
                f.full_dims
            } else {
                f.preview_dims
            }
        })
        .unwrap_or([1280, 960]);
    let ref_feature_px = ref_frame
        .and_then(|f| f.match_state.feature_uv())
        .map(|fuv| feature_size_px(ref_dims, fuv))
        .unwrap_or_else(|| (ref_dims[0].min(ref_dims[1]) as f32 * 0.20).max(32.0));
    let ref_sharpness = ref_frame.and_then(|f| f.effective_sharpness().map(|(s, _)| s));

    let sharpest_frame = state
        .frames
        .iter()
        .enumerate()
        .filter(|(_, f)| !f.dismissed && f.match_state.is_aligned())
        .filter_map(|(i, f)| f.effective_sharpness().map(|(s, _)| (i, s)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(i, _)| i);

    let best_expression_frame = state
        .frames
        .iter()
        .enumerate()
        .filter(|(_, f)| !f.dismissed && f.match_state.is_aligned() && !f.blink_likely)
        .filter_map(|(i, f)| f.expression.map(|e| (i, e.score())))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(i, _)| i);

    let active_frame_count = state.frames.iter().filter(|f| !f.dismissed).count();

    CompareBenchmarks {
        reference_idx: state.reference_idx,
        ref_dims,
        ref_feature_px,
        ref_sharpness,
        sharpest_frame,
        best_expression_frame,
        anchor_mode: state.anchor_mode,
        active_frame_count,
    }
}
