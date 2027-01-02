//! Follow Subject modal shell: toolbar, multi-person subject selector bar,
//! 2-Up / 3-Up / 2x2 synchronized comparison grid, and modal keyboard shortcuts.

use super::detail_loader::TileSpec;
use super::pane_ui::{CompareBenchmarks, PaneContext, render_pane};
use super::panel_strip::{
    build_ordered_indices, compute_benchmarks, compute_visible_slots, render_bottom_strip,
    render_footer_hints,
};
use super::types::{
    AnchorMode, DetailTile, FrameRecord, LayoutMode, SortOrder, UiAction, ViewState, ZoomMode,
};
use crate::i18n::tr;
use crate::theme;
use egui::{
    Align, Color32, CornerRadius, Id, Key, Margin, Rect, RichText, Sense, Stroke, Ui, pos2, vec2,
};
use rawr_core::PickFlag;
use std::collections::{HashMap, HashSet};

/// Borrowed session snapshot rendered by `show_modal`.
pub(super) struct PanelState<'a> {
    pub frames: &'a mut [FrameRecord],
    pub reference_idx: usize,
    pub selected_subject: Option<usize>,
    pub anchor_mode: AnchorMode,
    pub view: &'a mut ViewState,
    pub detail_tiles: &'a HashMap<usize, DetailTile>,
    pub loading_tiles: &'a HashSet<usize>,
    pub busy_status: Option<&'a str>,
    pub engine_label: &'a str,
    pub has_sface: bool,
    pub truncation_note: Option<&'a str>,
}

/// Output produced by rendering one frame of the Follow Subject modal.
pub(super) struct PanelOutput {
    pub action: UiAction,
    pub tile_requests: Vec<TileSpec>,
}

pub(super) fn show_modal(ctx: &egui::Context, state: &mut PanelState<'_>) -> PanelOutput {
    let mut action = UiAction::None;
    let mut tile_requests = Vec::new();

    let modal = egui::Modal::new(Id::unique("follow_subject")).show(ctx, |ui| {
        let avail = ctx.content_rect().size() - vec2(44.0, 56.0);
        let width = avail.x.clamp(540.0, 1520.0);
        let height = avail.y.clamp(400.0, 960.0);
        ui.set_width(width);
        ui.set_min_height(height);

        render_header_and_toolbar(ui, state, &mut action);
        ui.separator();

        if let Some(note) = state.truncation_note {
            ui.colored_label(
                theme::appearance(ui).accent(),
                RichText::new(note).size(10.5),
            );
        }

        if let Some(busy) = state.busy_status {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(RichText::new(busy).size(11.5).color(theme::TEXT_MUTED));
            });
        }

        render_subject_bar(ui, state, &mut action);

        let ordered = build_ordered_indices(state.frames, state.reference_idx, state.view);
        let slots = state.view.layout.slots();
        let (visible, total_pages) = compute_visible_slots(
            &ordered,
            state.reference_idx,
            state.view.pin_reference,
            slots,
            &mut state.view.page,
        );

        handle_modal_shortcuts(ctx, state, &visible, total_pages, &mut action);

        let bench = compute_benchmarks(state);
        let strip_reserve = if ordered.len() > 2 { 104.0 } else { 32.0 };
        let grid_h = (height - 148.0 - strip_reserve).max(200.0);
        render_comparison_grid(
            ui,
            state,
            &visible,
            bench,
            grid_h,
            &mut tile_requests,
            &mut action,
        );

        if ordered.len() > 2 {
            ui.add_space(4.0);
            render_bottom_strip(ui, state, &ordered, &visible, total_pages);
        }

        ui.add_space(2.0);
        render_footer_hints(ui, state, &mut action);
    });

    if modal.should_close() {
        action = UiAction::Close;
    }

    PanelOutput {
        action,
        tile_requests,
    }
}

fn render_header_and_toolbar(ui: &mut Ui, state: &mut PanelState<'_>, action: &mut UiAction) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        ui.heading(tr("Follow Subject"));

        let active_cnt = state.frames.iter().filter(|f| !f.dismissed).count();
        let aligned_cnt = state
            .frames
            .iter()
            .filter(|f| !f.dismissed && f.match_state.is_aligned())
            .count();
        ui.label(
            RichText::new(tr_format!("{0}/{1} aligned", aligned_cnt, active_cnt))
                .size(11.0)
                .color(theme::TEXT_MUTED),
        );

        if !state.engine_label.is_empty() {
            let eng_color = if state.has_sface {
                Color32::from_rgb(34, 197, 94)
            } else {
                theme::TEXT_MUTED
            };
            ui.label(
                RichText::new(tr(state.engine_label))
                    .size(10.5)
                    .color(eng_color),
            )
            .on_hover_text(if state.has_sface {
                tr("Neural face detection/identity matching active locally.")
            } else {
                tr("Using built-in local face matcher. Install YuNet/SFace in AI Models for stronger group-shot identity separation.")
            });
        }

        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
            if ui.button(tr("Close")).clicked() {
                *action = UiAction::Close;
            }
            ui.separator();
            for (mode, label) in [
                (LayoutMode::Grid2x2, "2×2"),
                (LayoutMode::ThreeUp, "3-Up"),
                (LayoutMode::TwoUp, "2-Up"),
            ] {
                if ui
                    .selectable_label(state.view.layout == mode, label)
                    .clicked()
                {
                    state.view.layout = mode;
                    state.view.page = 0;
                }
            }
        });
    });

    ui.add_space(3.0);

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.label(
            RichText::new(tr("Anchor:"))
                .size(11.0)
                .color(theme::TEXT_MUTED),
        );
        for (mode, label) in [
            (AnchorMode::BothEyes, tr("Eyes")),
            (AnchorMode::LeftEye, tr("L Eye")),
            (AnchorMode::RightEye, tr("R Eye")),
            (AnchorMode::Face, tr("Face")),
        ] {
            let active = !state.view.detail_pick_active && state.anchor_mode == mode;
            if ui.selectable_label(active, label).clicked() {
                state.view.detail_pick_active = false;
                state.view.manual_adjust_frame = None;
                *action = UiAction::SetAnchorMode(mode);
            }
        }

        let track_active = state.view.detail_pick_active || state.anchor_mode.is_custom_detail();
        let track_label = if state.view.detail_pick_active {
            tr("Click Detail…")
        } else {
            tr("Track Detail")
        };
        if ui
            .selectable_label(track_active, track_label)
            .on_hover_text(tr(
                "Click any point on a photo to track that local detail across frames",
            ))
            .clicked()
        {
            state.view.detail_pick_active = !state.view.detail_pick_active;
            state.view.manual_adjust_frame = None;
        }

        ui.separator();
        ui.label(
            RichText::new(tr("Zoom:"))
                .size(11.0)
                .color(theme::TEXT_MUTED),
        );

        let fit_subj = matches!(state.view.zoom_mode, ZoomMode::FitSubject);
        if ui.selectable_label(fit_subj, tr("Subject")).clicked() {
            state.view.zoom_mode = ZoomMode::FitSubject;
            state.view.pan_px = [0.0, 0.0];
        }
        let fit_frame = matches!(state.view.zoom_mode, ZoomMode::FitFrame);
        if ui.selectable_label(fit_frame, tr("Fit")).clicked() {
            state.view.zoom_mode = ZoomMode::FitFrame;
            state.view.pan_px = [0.0, 0.0];
        }
        for (z, label) in [(1.0f32, "100%"), (2.0, "200%"), (4.0, "400%")] {
            let active = matches!(state.view.zoom_mode, ZoomMode::Exact(v) if (v - z).abs() < 0.05);
            if ui
                .selectable_label(active, label)
                .on_hover_text(tr("Inspect original native pixels at this magnification"))
                .clicked()
            {
                state.view.zoom_mode = ZoomMode::Exact(z);
                if (z - 1.0).abs() < 0.05 {
                    state.view.pan_px = [0.0, 0.0];
                }
            }
        }
        if state.view.pan_px != [0.0, 0.0] && ui.small_button(tr("Center")).clicked() {
            *action = UiAction::ResetPan;
        }

        ui.separator();
        ui.checkbox(&mut state.view.match_scale, tr("Match Scale"))
            .on_hover_text(tr(
                "Normalize apparent subject size across frames (uncheck for strict 1:1 pixel parity across differing distances)",
            ));
        ui.checkbox(&mut state.view.show_overlays, tr("Overlays"));
        if state.frames.len() > state.view.layout.slots() {
            ui.checkbox(&mut state.view.pin_reference, tr("Pin Ref"));
        }
        ui.checkbox(&mut state.view.only_matched, tr("Aligned only"));

        ui.separator();
        egui::ComboBox::from_id_salt("follow_subject_sort")
            .width(96.0)
            .selected_text(match state.view.sort_order {
                SortOrder::Original => tr("Order"),
                SortOrder::Sharpest => tr("Sharpest"),
                SortOrder::BestEyes => tr("Best Eyes"),
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut state.view.sort_order, SortOrder::Original, tr("Order"));
                ui.selectable_value(
                    &mut state.view.sort_order,
                    SortOrder::Sharpest,
                    tr("Sharpest"),
                );
                ui.selectable_value(
                    &mut state.view.sort_order,
                    SortOrder::BestEyes,
                    tr("Best Eyes"),
                );
            });
    });
}

fn render_subject_bar(ui: &mut Ui, state: &mut PanelState<'_>, action: &mut UiAction) {
    let Some(ref_frame) = state.frames.get(state.reference_idx) else {
        return;
    };
    if ref_frame.faces.len() < 2 && !state.view.detail_pick_active {
        return;
    }

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        if state.view.detail_pick_active {
            ui.colored_label(
                theme::appearance(ui).accent(),
                RichText::new(tr(
                    "Click any textured detail on a photo to align and compare it across all frames.",
                ))
                .size(11.0),
            );
            ui.label(
                RichText::new(tr("Patch:"))
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            );
            for (frac, label) in [
                (0.045f32, tr("Small")),
                (0.06, tr("Medium")),
                (0.09, tr("Large")),
            ] {
                let active = (state.view.detail_patch_frac - frac).abs() < 0.005;
                if ui.selectable_label(active, label).clicked() {
                    state.view.detail_patch_frac = frac;
                }
            }
            return;
        }

        ui.label(
            RichText::new(tr("Subject:"))
                .strong()
                .size(11.0)
                .color(theme::TEXT_MUTED),
        );
        for (face_idx, thumb) in ref_frame.face_thumbs.iter().enumerate() {
            let selected =
                state.selected_subject == Some(face_idx) && state.anchor_mode.is_face_based();
            let frame_fill = if selected {
                theme::appearance(ui).accent().gamma_multiply(0.24)
            } else {
                theme::BG_CONTROL
            };
            let stroke_col = if selected {
                theme::appearance(ui).accent()
            } else {
                theme::BORDER_HAIRLINE
            };
            let resp = egui::Frame::new()
                .fill(frame_fill)
                .corner_radius(CornerRadius::same(4))
                .inner_margin(Margin::symmetric(4, 2))
                .stroke(Stroke::new(1.0, stroke_col))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        ui.add(
                            egui::Image::new(thumb)
                                .fit_to_exact_size(vec2(22.0, 22.0))
                                .maintain_aspect_ratio(true),
                        );
                        ui.label(
                            RichText::new(tr_format!("Person {0}", face_idx + 1))
                                .size(11.0)
                                .color(theme::TEXT_PRIMARY),
                        );
                    });
                })
                .response
                .interact(Sense::click());
            if resp.clicked() {
                *action = UiAction::SelectSubjectFace(face_idx);
            }
        }
        if !state.has_sface {
            ui.label(
                RichText::new(tr(
                    "Multi-person shot without SFace: uncertain matches pause for manual confirmation.",
                ))
                .size(10.0)
                .color(theme::TEXT_MUTED),
            );
        }
    });
    ui.add_space(3.0);
}

fn render_comparison_grid(
    ui: &mut Ui,
    state: &mut PanelState<'_>,
    visible: &[usize],
    bench: CompareBenchmarks,
    grid_h: f32,
    tile_requests: &mut Vec<TileSpec>,
    action: &mut UiAction,
) {
    let avail_w = ui.available_width().max(320.0);
    let (area, _) = ui.allocate_exact_size(vec2(avail_w, grid_h), Sense::hover());

    if visible.is_empty() {
        ui.painter().text(
            area.center(),
            egui::Align2::CENTER_CENTER,
            tr("No matching frames to display."),
            egui::FontId::proportional(13.0),
            theme::TEXT_MUTED,
        );
        return;
    }

    let (cols, rows): (usize, usize) = match state.view.layout {
        LayoutMode::TwoUp => (visible.len().clamp(1, 2), 1),
        LayoutMode::ThreeUp => (visible.len().clamp(1, 3), 1),
        LayoutMode::Grid2x2 => {
            if visible.len() <= 2 {
                (visible.len().max(1), 1)
            } else {
                (2, 2)
            }
        }
    };
    let gap = 8.0;
    let pane_w = ((area.width() - gap * (cols.saturating_sub(1) as f32)) / cols as f32).max(140.0);
    let pane_h = ((area.height() - gap * (rows.saturating_sub(1) as f32)) / rows as f32).max(140.0);

    let PanelState {
        frames,
        view,
        detail_tiles,
        loading_tiles,
        ..
    } = state;

    for (slot, &frame_idx) in visible.iter().enumerate() {
        let col = slot % cols;
        let row = slot / cols;
        let pane_rect = Rect::from_min_size(
            pos2(
                area.left() + col as f32 * (pane_w + gap),
                area.top() + row as f32 * (pane_h + gap),
            ),
            vec2(pane_w, pane_h),
        );
        let detail_tile = detail_tiles.get(&frame_idx);
        let tile_loading = loading_tiles.contains(&frame_idx);
        let mut pctx = PaneContext {
            frame_idx,
            slot_number: frame_idx + 1,
            bench,
            detail_tile,
            tile_loading,
            view,
            tile_requests,
            action,
        };
        ui.scope_builder(egui::UiBuilder::new().max_rect(pane_rect), |ui| {
            ui.push_id(("follow_pane", frame_idx), |ui| {
                if let Some(frame) = frames.get_mut(frame_idx) {
                    render_pane(ui, frame, &mut pctx);
                }
            });
        });
    }
}

fn handle_modal_shortcuts(
    ctx: &egui::Context,
    state: &mut PanelState<'_>,
    visible: &[usize],
    total_pages: usize,
    action: &mut UiAction,
) {
    if ctx.egui_wants_keyboard_input()
        || ctx.input(|i| i.modifiers.command || i.modifiers.ctrl || i.modifiers.alt)
    {
        return;
    }
    let focused = if visible.contains(&state.view.focused_frame) {
        state.view.focused_frame
    } else {
        visible.first().copied().unwrap_or(state.reference_idx)
    };

    if ctx.input(|i| i.key_pressed(Key::Space) || i.key_pressed(Key::Z)) {
        state.view.zoom_mode = match state.view.zoom_mode {
            ZoomMode::Exact(z) if (z - 1.0).abs() < 0.05 => ZoomMode::FitSubject,
            _ => ZoomMode::Exact(1.0),
        };
        state.view.pan_px = [0.0, 0.0];
    } else if ctx.input(|i| i.key_pressed(Key::ArrowRight)) && state.view.page + 1 < total_pages {
        state.view.page += 1;
    } else if ctx.input(|i| i.key_pressed(Key::ArrowLeft)) && state.view.page > 0 {
        state.view.page -= 1;
    } else if ctx.input(|i| i.key_pressed(Key::P)) {
        let cur = state
            .frames
            .get(focused)
            .map(|f| f.input.curation.flag)
            .unwrap_or(PickFlag::Unflagged);
        *action = UiAction::SetFlag {
            frame_idx: focused,
            flag: if cur == PickFlag::Picked {
                PickFlag::Unflagged
            } else {
                PickFlag::Picked
            },
        };
    } else if ctx.input(|i| i.key_pressed(Key::X)) {
        let cur = state
            .frames
            .get(focused)
            .map(|f| f.input.curation.flag)
            .unwrap_or(PickFlag::Unflagged);
        *action = UiAction::SetFlag {
            frame_idx: focused,
            flag: if cur == PickFlag::Rejected {
                PickFlag::Unflagged
            } else {
                PickFlag::Rejected
            },
        };
    } else if ctx.input(|i| i.key_pressed(Key::U)) {
        *action = UiAction::SetFlag {
            frame_idx: focused,
            flag: PickFlag::Unflagged,
        };
    } else {
        for (key, rating) in [
            (Key::Num0, 0u8),
            (Key::Num1, 1),
            (Key::Num2, 2),
            (Key::Num3, 3),
            (Key::Num4, 4),
            (Key::Num5, 5),
        ] {
            if ctx.input(|i| i.key_pressed(key)) {
                *action = UiAction::SetRating {
                    frame_idx: focused,
                    rating,
                };
                break;
            }
        }
    }
}
