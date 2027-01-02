//! Single comparison pane chrome, match resolution controls, synchronized
//! viewport rendering (preview + 1:1 native tile), and pointer interaction.

use super::align::{
    FrameViewport, ViewportInputs, clamp_pan_px, compute_viewport, manual_nudge_delta_px,
    synced_pan_delta_px,
};
use super::detail_loader::TileSpec;
use super::pane_overlays::{
    COLOR_AMBER, COLOR_MANUAL, COLOR_MATCHED, COLOR_MISSING, badge, match_status_badge,
    paint_overlays, render_pane_footer,
};
use super::types::{
    AnchorMode, DETAIL_TILE_EDGE, DetailTile, FrameRecord, MatchState, UiAction, ViewState,
    ZoomMode,
};
use crate::i18n::tr;
use crate::theme;
use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Margin, Pos2, Rect, RichText, Sense, Stroke,
    StrokeKind, Ui, Vec2, pos2, vec2,
};
use rawr_core::{ColorLabel, PickFlag};

const UV_FULL: Rect = Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0));

/// Read-only comparison benchmarks shared across panes for relative sharpness & ranking badges.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct CompareBenchmarks {
    pub reference_idx: usize,
    pub ref_dims: [u32; 2],
    pub ref_feature_px: f32,
    pub ref_sharpness: Option<f32>,
    pub sharpest_frame: Option<usize>,
    pub best_expression_frame: Option<usize>,
    pub anchor_mode: AnchorMode,
    pub active_frame_count: usize,
}

/// Borrowed inputs and outputs for rendering one pane cleanly (<= 7 parameters).
pub(super) struct PaneContext<'a> {
    pub frame_idx: usize,
    pub slot_number: usize,
    pub bench: CompareBenchmarks,
    pub detail_tile: Option<&'a DetailTile>,
    pub tile_loading: bool,
    pub view: &'a mut ViewState,
    pub tile_requests: &'a mut Vec<TileSpec>,
    pub action: &'a mut UiAction,
}

pub(super) fn render_pane(ui: &mut Ui, frame: &mut FrameRecord, ctx: &mut PaneContext<'_>) {
    let is_ref = ctx.frame_idx == ctx.bench.reference_idx;
    let is_focused = ctx.view.focused_frame == ctx.frame_idx;
    let accent = theme::appearance(ui).accent();
    let border_color = if is_ref {
        accent
    } else if is_focused {
        theme::BORDER_SUBTLE
    } else {
        theme::BORDER_HAIRLINE
    };
    let border_width = if is_ref || is_focused { 1.5 } else { 1.0 };

    egui::Frame::new()
        .fill(theme::BG_PANEL)
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::same(6))
        .stroke(Stroke::new(border_width, border_color))
        .show(ui, |ui| {
            let size = ui.available_size();
            ui.set_min_size(size);
            ui.set_max_size(size);

            render_pane_header(ui, frame, ctx, is_ref, accent);

            if matches!(
                frame.match_state,
                MatchState::Ambiguous { .. } | MatchState::Missing { .. }
            ) || ctx.view.manual_adjust_frame == Some(ctx.frame_idx)
            {
                render_match_resolution_bar(ui, frame, ctx);
            }

            if let Some(warn) = &frame.stale_warning {
                ui.colored_label(COLOR_AMBER, RichText::new(warn).size(10.0));
            }

            let footer_reserve = 56.0;
            let view_h = (ui.available_height() - footer_reserve).max(90.0);
            let view_size = vec2(ui.available_width().max(80.0), view_h);
            let (pane_rect, response) = ui.allocate_exact_size(view_size, Sense::click_and_drag());

            render_pane_viewport(ui, frame, ctx, pane_rect, response, is_ref, accent);

            ui.add_space(4.0);
            render_pane_footer(ui, frame, ctx, is_ref);
        });
}

fn render_pane_header(
    ui: &mut Ui,
    frame: &mut FrameRecord,
    ctx: &mut PaneContext<'_>,
    is_ref: bool,
    accent: Color32,
) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let role_text = if is_ref {
            tr("REF").to_owned()
        } else {
            format!("#{}", ctx.slot_number)
        };
        let role_color = if is_ref {
            accent
        } else {
            Color32::from_rgb(100, 116, 139)
        };
        badge(ui, &role_text, role_color);

        let (status_text, status_color, status_tip) = match_status_badge(&frame.match_state);
        let pill = badge(ui, &status_text, status_color);
        if !status_tip.is_empty() {
            pill.on_hover_text(status_tip);
        }

        if let Some(tile) = ctx.detail_tile {
            let label = if tile.developed { "1:1" } else { "1:1 RAW" };
            let color = if tile.developed {
                COLOR_MATCHED
            } else {
                COLOR_AMBER
            };
            badge(ui, label, color).on_hover_text(if tile.developed {
                tr("Showing accurate 1:1 original developed pixels")
            } else {
                tr("Showing 1:1 original sensor pixels (CPU fallback)")
            });
        } else if ctx.tile_loading {
            ui.spinner();
        }

        let right_reserve = if is_ref { 112.0 } else { 172.0 };
        let name_w = (ui.available_width() - right_reserve).max(40.0);
        ui.add_sized(
            [name_w, 18.0],
            egui::Label::new(
                RichText::new(&frame.input.display_name)
                    .strong()
                    .size(11.5)
                    .color(if frame.input.curation.flag == PickFlag::Rejected {
                        theme::TEXT_MUTED
                    } else {
                        theme::TEXT_PRIMARY
                    }),
            )
            .truncate(),
        )
        .on_hover_text(&frame.input.display_name);

        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            if !is_ref
                && ctx.bench.active_frame_count > 2
                && ui
                    .small_button("×")
                    .on_hover_text(tr("Dismiss frame from this comparison"))
                    .clicked()
            {
                *ctx.action = UiAction::DismissFrame(ctx.frame_idx);
            }
            if ui
                .small_button(tr("Develop"))
                .on_hover_text(tr("Open this frame in Develop"))
                .clicked()
            {
                *ctx.action = UiAction::OpenInDevelop(ctx.frame_idx);
            }
            let adjusting = ctx.view.manual_adjust_frame == Some(ctx.frame_idx);
            if ui
                .selectable_label(adjusting, RichText::new(tr("Adjust")).size(10.5))
                .on_hover_text(tr(
                    "Click to set manual anchor or drag to fine-nudge this frame's alignment",
                ))
                .clicked()
            {
                ctx.view.detail_pick_active = false;
                ctx.view.manual_adjust_frame = if adjusting { None } else { Some(ctx.frame_idx) };
            }
            if !is_ref
                && frame.error.is_none()
                && ui
                    .small_button(tr("Ref"))
                    .on_hover_text(tr("Make this photo the alignment reference"))
                    .clicked()
            {
                *ctx.action = UiAction::SetReference(ctx.frame_idx);
            }
        });
    });
}

fn render_match_resolution_bar(ui: &mut Ui, frame: &mut FrameRecord, ctx: &mut PaneContext<'_>) {
    let adjusting = ctx.view.manual_adjust_frame == Some(ctx.frame_idx);
    let fill = match &frame.match_state {
        MatchState::Ambiguous { .. } => COLOR_AMBER.gamma_multiply(0.14),
        MatchState::Missing { .. } => COLOR_MISSING.gamma_multiply(0.12),
        _ => COLOR_MANUAL.gamma_multiply(0.12),
    };
    let stroke = match &frame.match_state {
        MatchState::Ambiguous { .. } => COLOR_AMBER.gamma_multiply(0.6),
        MatchState::Missing { .. } => COLOR_MISSING.gamma_multiply(0.55),
        _ => COLOR_MANUAL.gamma_multiply(0.55),
    };

    egui::Frame::new()
        .fill(fill)
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(6, 3))
        .stroke(Stroke::new(1.0, stroke))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                match &frame.match_state {
                    MatchState::Ambiguous { candidates, reason } => {
                        ui.label(
                            RichText::new(tr("Resolve:"))
                                .strong()
                                .size(10.5)
                                .color(COLOR_AMBER),
                        )
                        .on_hover_text(reason);
                        for cand in candidates {
                            let btn_label = tr_format!(
                                "{0} ({1}%)",
                                cand.label,
                                (cand.score * 100.0).round() as u32
                            );
                            if ui.small_button(btn_label).clicked() {
                                if let Some(fi) = cand.face_idx {
                                    *ctx.action = UiAction::AssignFace {
                                        frame_idx: ctx.frame_idx,
                                        face_idx: fi,
                                    };
                                } else {
                                    *ctx.action = UiAction::SetManualPoint {
                                        frame_idx: ctx.frame_idx,
                                        uv: cand.anchor_uv,
                                    };
                                }
                            }
                        }
                    }
                    MatchState::Missing { reason } => {
                        ui.add(
                            egui::Label::new(
                                RichText::new(reason).size(10.5).color(theme::TEXT_PRIMARY),
                            )
                            .truncate(),
                        )
                        .on_hover_text(reason);
                        if !frame.faces.is_empty() && ctx.bench.anchor_mode.is_face_based() {
                            for fi in 0..frame.faces.len().min(4) {
                                if ui.small_button(tr_format!("Face {0}", fi + 1)).clicked() {
                                    *ctx.action = UiAction::AssignFace {
                                        frame_idx: ctx.frame_idx,
                                        face_idx: fi,
                                    };
                                }
                            }
                        }
                    }
                    _ => {}
                }

                if adjusting {
                    ui.label(
                        RichText::new(tr(
                            "Click photo to place anchor, or drag to nudge alignment.",
                        ))
                        .size(10.0)
                        .color(COLOR_MANUAL),
                    );
                    if !frame.faces.is_empty() && ctx.bench.anchor_mode.is_face_based() {
                        for fi in 0..frame.faces.len().min(4) {
                            let selected = frame.match_state.face_idx() == Some(fi);
                            if ui
                                .selectable_label(selected, tr_format!("Face {0}", fi + 1))
                                .clicked()
                            {
                                *ctx.action = UiAction::AssignFace {
                                    frame_idx: ctx.frame_idx,
                                    face_idx: fi,
                                };
                            }
                        }
                    }
                    if frame.manual_nudge_px != [0.0, 0.0]
                        && ui.small_button(tr("Clear Nudge")).clicked()
                    {
                        frame.manual_nudge_px = [0.0, 0.0];
                    }
                    if matches!(frame.match_state, MatchState::Manual { .. })
                        && ui.small_button(tr("Auto Match")).clicked()
                    {
                        *ctx.action = UiAction::ResetManualMatch(ctx.frame_idx);
                    }
                }
            });
        });
}

fn render_pane_viewport(
    ui: &mut Ui,
    frame: &mut FrameRecord,
    ctx: &mut PaneContext<'_>,
    pane_rect: Rect,
    response: egui::Response,
    is_ref: bool,
    accent: Color32,
) {
    let painter = ui.painter();
    painter.rect(
        pane_rect,
        CornerRadius::same(4),
        theme::appearance(ui).canvas(),
        Stroke::new(1.0, theme::BORDER_HAIRLINE),
        StrokeKind::Inside,
    );

    if let Some(err) = &frame.error {
        painter.text(
            pane_rect.center(),
            Align2::CENTER_CENTER,
            err,
            FontId::proportional(11.5),
            COLOR_MISSING,
        );
        return;
    }

    let Some(preview_tex) = frame.preview.as_ref() else {
        ui.put(pane_rect, egui::Spinner::new().size(18.0));
        return;
    };

    let ppp = ui.ctx().pixels_per_point().max(0.5);
    let full_dims = if frame.full_dims[0] > 0 && frame.full_dims[1] > 0 {
        frame.full_dims
    } else {
        frame.preview_dims
    };
    let viewport = compute_viewport(ViewportInputs {
        pane_rect,
        full_dims,
        match_state: &frame.match_state,
        ref_feature_px: ctx.bench.ref_feature_px,
        zoom_mode: ctx.view.zoom_mode,
        pan_px: ctx.view.pan_px,
        manual_nudge_px: frame.manual_nudge_px,
        match_scale: ctx.view.match_scale,
        pixels_per_point: ppp,
    });

    let clipped = ui.painter_at(pane_rect.shrink(1.0));
    let tint = if frame.input.curation.flag == PickFlag::Rejected {
        Color32::from_rgba_unmultiplied(255, 255, 255, 130)
    } else {
        Color32::WHITE
    };
    clipped.image(preview_tex.id(), viewport.image_rect, UV_FULL, tint);

    if let Some(tile) = ctx.detail_tile
        && tile.full_dims == full_dims
    {
        let tile_screen = viewport.pixel_rect_to_screen(tile.rect_px);
        if tile_screen.intersects(pane_rect) {
            clipped.image(tile.texture.id(), tile_screen, UV_FULL, tint);
        }
    }

    let pointer_down = ui.ctx().input(|i| i.pointer.primary_down());
    if viewport.needs_native_tile(frame.preview_dims, ppp) {
        let covered = viewport
            .visible_native_rect_px()
            .is_some_and(|vis| ctx.detail_tile.is_some_and(|t| t.covers_rect(vis)));
        if !covered
            && (!pointer_down || ctx.detail_tile.is_none())
            && let Some(rect_px) = viewport.desired_tile_rect_px(DETAIL_TILE_EDGE)
        {
            ctx.tile_requests.push(TileSpec {
                frame_idx: ctx.frame_idx,
                rect_px,
            });
        }
    }

    if ctx.view.show_overlays {
        paint_overlays(&clipped, frame, &viewport, ctx, is_ref, accent);
    }

    if frame.input.curation.color_label != ColorLabel::None && pane_rect.width() > 64.0 {
        let [r, g, b] = frame.input.curation.color_label.rgb();
        clipped.rect_filled(
            Rect::from_min_max(
                pos2(pane_rect.left() + 3.0, pane_rect.top() + 2.0),
                pos2(pane_rect.right() - 58.0, pane_rect.top() + 5.0),
            ),
            CornerRadius::same(1),
            Color32::from_rgb(r, g, b),
        );
    }

    let zoom_pct = (viewport.effective_pixel_zoom * 100.0).round() as u32;
    let zoom_pill = Rect::from_min_max(
        pos2(pane_rect.right() - 52.0, pane_rect.top() + 5.0),
        pos2(pane_rect.right() - 5.0, pane_rect.top() + 21.0),
    );
    clipped.rect_filled(
        zoom_pill,
        CornerRadius::same(3),
        Color32::from_black_alpha(155),
    );
    clipped.text(
        zoom_pill.center(),
        Align2::CENTER_CENTER,
        format!("{zoom_pct}%"),
        FontId::monospace(10.0),
        theme::TEXT_PRIMARY,
    );

    handle_viewport_interaction(ui, frame, &viewport, response, ctx);
}

fn handle_viewport_interaction(
    ui: &mut Ui,
    frame: &mut FrameRecord,
    viewport: &FrameViewport,
    response: egui::Response,
    ctx: &mut PaneContext<'_>,
) {
    let adjusting = ctx.view.manual_adjust_frame == Some(ctx.frame_idx);
    let alt_down = ui.ctx().input(|i| i.modifiers.alt);
    let response = if ctx.view.detail_pick_active || adjusting {
        response.on_hover_cursor(egui::CursorIcon::Crosshair)
    } else if response.dragged() {
        response.on_hover_cursor(egui::CursorIcon::Grabbing)
    } else {
        response.on_hover_cursor(egui::CursorIcon::Grab)
    };

    if response.clicked() || response.drag_started() {
        ctx.view.focused_frame = ctx.frame_idx;
    }

    if response.double_clicked() && !ctx.view.detail_pick_active && !adjusting {
        ctx.view.zoom_mode = match ctx.view.zoom_mode {
            ZoomMode::Exact(z) if (z - 1.0).abs() < 0.05 => ZoomMode::FitSubject,
            _ => ZoomMode::Exact(1.0),
        };
        ctx.view.pan_px = [0.0, 0.0];
        return;
    }

    if response.clicked()
        && let Some(pos) = response.interact_pointer_pos()
        && let Some(uv) = viewport.screen_to_uv(pos)
    {
        if ctx.view.detail_pick_active {
            *ctx.action = UiAction::TrackDetail {
                frame_idx: ctx.frame_idx,
                uv,
            };
            return;
        }
        if adjusting {
            *ctx.action = UiAction::SetManualPoint {
                frame_idx: ctx.frame_idx,
                uv,
            };
            return;
        }
        if let MatchState::Ambiguous { candidates, .. } = &frame.match_state {
            for cand in candidates {
                let hit = cand
                    .box_uv
                    .map(|b| viewport.uv_box_to_screen(b).expand(4.0).contains(pos))
                    .unwrap_or_else(|| viewport.uv_to_screen(cand.anchor_uv).distance(pos) <= 14.0);
                if hit {
                    if let Some(fi) = cand.face_idx {
                        *ctx.action = UiAction::AssignFace {
                            frame_idx: ctx.frame_idx,
                            face_idx: fi,
                        };
                    } else {
                        *ctx.action = UiAction::SetManualPoint {
                            frame_idx: ctx.frame_idx,
                            uv: cand.anchor_uv,
                        };
                    }
                    return;
                }
            }
        }
    }

    if response.dragged() {
        let delta = response.drag_delta();
        if delta != Vec2::ZERO {
            if adjusting || alt_down {
                let d = manual_nudge_delta_px(delta, viewport);
                frame.manual_nudge_px[0] = (frame.manual_nudge_px[0] + d[0]).clamp(-2000.0, 2000.0);
                frame.manual_nudge_px[1] = (frame.manual_nudge_px[1] + d[1]).clamp(-2000.0, 2000.0);
            } else if frame.match_state.is_aligned() {
                if matches!(ctx.view.zoom_mode, ZoomMode::FitFrame) {
                    ctx.view.zoom_mode = ZoomMode::FitSubject;
                }
                let d = synced_pan_delta_px(delta, viewport);
                ctx.view.pan_px = clamp_pan_px(
                    [ctx.view.pan_px[0] + d[0], ctx.view.pan_px[1] + d[1]],
                    ctx.bench.ref_dims,
                );
            }
        }
    }

    if response.hovered() {
        let (scroll_y, pinch) = ui
            .ctx()
            .input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
        let factor = if (pinch - 1.0).abs() > 1e-4 {
            pinch
        } else if scroll_y.abs() > 0.1 {
            (scroll_y * 0.0025).exp()
        } else {
            1.0
        };
        if (factor - 1.0).abs() > 1e-4 {
            let current_z = viewport.effective_pixel_zoom.max(0.1);
            let next_z = (current_z * factor).clamp(0.15, 8.0);
            ctx.view.zoom_mode = ZoomMode::Exact(next_z);
        }
    }
}
