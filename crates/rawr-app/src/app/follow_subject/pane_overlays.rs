//! Comparison pane overlays (face boxes, eye line, anchor crosshair, candidate
//! boxes), status badges, and practical sharpness/expression/curation footer.

use super::align::FrameViewport;
use super::pane_ui::PaneContext;
use super::types::{FrameRecord, MatchMethod, MatchState, UiAction, ZoomMode};
use crate::i18n::tr;
use crate::theme;
use crate::widgets::paint_five_point_star;
use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Margin, RichText, Sense, Stroke, StrokeKind, Ui,
    pos2, vec2,
};
use rawr_core::PickFlag;

pub(super) const COLOR_MATCHED: Color32 = Color32::from_rgb(34, 197, 94);
pub(super) const COLOR_AMBER: Color32 = Color32::from_rgb(245, 158, 11);
pub(super) const COLOR_MISSING: Color32 = Color32::from_rgb(239, 68, 68);
pub(super) const COLOR_MANUAL: Color32 = Color32::from_rgb(56, 189, 248);
pub(super) const COLOR_EYE_LINE: Color32 = Color32::from_rgb(125, 211, 252);

pub(super) fn paint_overlays(
    painter: &egui::Painter,
    frame: &FrameRecord,
    viewport: &FrameViewport,
    ctx: &PaneContext<'_>,
    is_ref: bool,
    accent: Color32,
) {
    let adjusting = ctx.view.manual_adjust_frame == Some(ctx.frame_idx);

    if adjusting || matches!(ctx.view.zoom_mode, ZoomMode::FitFrame) {
        let matched_idx = frame.match_state.face_idx();
        for (i, face) in frame.faces.iter().enumerate() {
            let rect = viewport.uv_box_to_screen(face.detected.box_uv);
            let is_matched = matched_idx == Some(i);
            let color = if is_matched {
                if is_ref { accent } else { COLOR_MATCHED }
            } else {
                Color32::from_white_alpha(110)
            };
            painter.rect_stroke(
                rect,
                CornerRadius::same(3),
                Stroke::new(if is_matched { 1.6 } else { 1.0 }, color),
                StrokeKind::Outside,
            );
            painter.text(
                pos2(rect.left() + 3.0, rect.top() - 2.0),
                Align2::LEFT_BOTTOM,
                format!("{}", i + 1),
                FontId::proportional(11.0),
                color,
            );
        }
    }

    match &frame.match_state {
        MatchState::Reference {
            anchor_uv,
            feature_uv,
            face_idx,
        }
        | MatchState::Matched {
            anchor_uv,
            feature_uv,
            face_idx,
            ..
        }
        | MatchState::Manual {
            anchor_uv,
            feature_uv,
            face_idx,
            ..
        } => {
            let is_manual = matches!(frame.match_state, MatchState::Manual { .. });
            let color = if is_ref {
                accent
            } else if is_manual {
                COLOR_MANUAL
            } else {
                COLOR_MATCHED
            };

            if let Some(fi) = *face_idx
                && let Some(face) = frame.faces.get(fi)
                && ctx.bench.anchor_mode.is_face_based()
            {
                let face_rect = viewport.uv_box_to_screen(face.detected.box_uv);
                painter.rect_stroke(
                    face_rect,
                    CornerRadius::same(3),
                    Stroke::new(1.2, color.gamma_multiply(0.75)),
                    StrokeKind::Outside,
                );
                let le = viewport.uv_to_screen(face.eyes.left_uv);
                let re = viewport.uv_to_screen(face.eyes.right_uv);
                painter.line_segment(
                    [le, re],
                    Stroke::new(1.0, COLOR_EYE_LINE.gamma_multiply(0.7)),
                );
                for pt in [le, re] {
                    painter.circle_stroke(pt, 4.0, Stroke::new(1.2, COLOR_EYE_LINE));
                }
            } else {
                let half = [feature_uv[0] * 0.5, feature_uv[1] * 0.5];
                let detail_rect = viewport.uv_box_to_screen([
                    (anchor_uv[0] - half[0]).clamp(0.0, 1.0),
                    (anchor_uv[1] - half[1]).clamp(0.0, 1.0),
                    (anchor_uv[0] + half[0]).clamp(0.0, 1.0),
                    (anchor_uv[1] + half[1]).clamp(0.0, 1.0),
                ]);
                painter.rect_stroke(
                    detail_rect,
                    CornerRadius::same(2),
                    Stroke::new(1.4, color),
                    StrokeKind::Outside,
                );
            }

            // Open crosshair at exact aligned anchor so the pupil/catchlight stays unobstructed.
            let center = viewport.uv_to_screen(*anchor_uv);
            let gap = 5.0;
            let arm = 12.0;
            for seg in [
                [
                    pos2(center.x - arm, center.y),
                    pos2(center.x - gap, center.y),
                ],
                [
                    pos2(center.x + gap, center.y),
                    pos2(center.x + arm, center.y),
                ],
                [
                    pos2(center.x, center.y - arm),
                    pos2(center.x, center.y - gap),
                ],
                [
                    pos2(center.x, center.y + gap),
                    pos2(center.x, center.y + arm),
                ],
            ] {
                painter.line_segment(seg, Stroke::new(2.2, Color32::from_black_alpha(170)));
                painter.line_segment(seg, Stroke::new(1.2, color));
            }
        }
        MatchState::Ambiguous { candidates, .. } => {
            for (i, cand) in candidates.iter().enumerate() {
                if let Some(box_uv) = cand.box_uv {
                    let rect = viewport.uv_box_to_screen(box_uv);
                    painter.rect_stroke(
                        rect,
                        CornerRadius::same(3),
                        Stroke::new(1.8, COLOR_AMBER),
                        StrokeKind::Outside,
                    );
                    painter.text(
                        pos2(rect.left() + 3.0, rect.top() - 2.0),
                        Align2::LEFT_BOTTOM,
                        format!("{} ({:.0}%)", i + 1, cand.score * 100.0),
                        FontId::proportional(11.0),
                        COLOR_AMBER,
                    );
                } else {
                    let pt = viewport.uv_to_screen(cand.anchor_uv);
                    painter.circle_stroke(pt, 9.0, Stroke::new(1.8, COLOR_AMBER));
                }
            }
        }
        MatchState::Pending | MatchState::Missing { .. } => {}
    }
}

pub(super) fn render_pane_footer(
    ui: &mut Ui,
    frame: &FrameRecord,
    ctx: &mut PaneContext<'_>,
    is_ref: bool,
) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        if let Some((sharp, is_native)) = frame.effective_sharpness() {
            let score = (sharp * 100.0).round() as u32;
            let suffix = if is_native { " 1:1" } else { "" };
            let is_sharpest = ctx.bench.sharpest_frame == Some(ctx.frame_idx);
            let color = if is_sharpest {
                COLOR_MATCHED
            } else {
                theme::TEXT_PRIMARY
            };
            ui.label(
                RichText::new(tr_format!("Sharp {0}{1}", score, suffix))
                    .monospace()
                    .size(10.5)
                    .strong()
                    .color(color),
            );
            if !is_ref
                && let Some(ref_s) = ctx.bench.ref_sharpness
                && ref_s > 0.01
            {
                let delta_pct = ((sharp / ref_s - 1.0) * 100.0).round() as i32;
                let dcolor = if delta_pct >= 5 {
                    COLOR_MATCHED
                } else if delta_pct <= -8 {
                    COLOR_AMBER
                } else {
                    theme::TEXT_MUTED
                };
                ui.label(
                    RichText::new(format!("{delta_pct:+}%"))
                        .monospace()
                        .size(10.0)
                        .color(dcolor),
                );
            }
            if is_sharpest {
                badge(ui, tr("Sharpest"), COLOR_MATCHED);
            }
        } else {
            ui.label(
                RichText::new(tr("Sharp —"))
                    .monospace()
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            );
        }

        if let Some(expr) = frame.expression {
            ui.separator();
            if frame.blink_likely {
                badge(ui, tr("Possible blink"), COLOR_AMBER);
            } else {
                let eyes_pct = (expr.eyes * 100.0).round() as u32;
                let smile_pct = (expr.smile * 100.0).round() as u32;
                ui.label(
                    RichText::new(tr_format!("Eyes {0} · Smile {1}", eyes_pct, smile_pct))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                )
                .on_hover_text(tr(
                    "Local visual expression estimates (verify visually at 100%).",
                ));
            }
            if ctx.bench.best_expression_frame == Some(ctx.frame_idx) && !frame.blink_likely {
                badge(ui, tr("Best Eyes"), COLOR_EYE_LINE);
            }
        }
    });

    ui.add_space(2.0);

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        let picked = frame.input.curation.flag == PickFlag::Picked;
        let rejected = frame.input.curation.flag == PickFlag::Rejected;

        let pick_text = RichText::new(tr("Pick")).size(11.0).color(if picked {
            COLOR_MATCHED
        } else {
            theme::TEXT_PRIMARY
        });
        if ui
            .selectable_label(picked, pick_text)
            .on_hover_text(tr("Pick (P)"))
            .clicked()
        {
            *ctx.action = UiAction::SetFlag {
                frame_idx: ctx.frame_idx,
                flag: if picked {
                    PickFlag::Unflagged
                } else {
                    PickFlag::Picked
                },
            };
        }

        let rej_text = RichText::new(tr("Reject")).size(11.0).color(if rejected {
            COLOR_MISSING
        } else {
            theme::TEXT_PRIMARY
        });
        if ui
            .selectable_label(rejected, rej_text)
            .on_hover_text(tr("Reject (X)"))
            .clicked()
        {
            *ctx.action = UiAction::SetFlag {
                frame_idx: ctx.frame_idx,
                flag: if rejected {
                    PickFlag::Unflagged
                } else {
                    PickFlag::Rejected
                },
            };
        }

        ui.separator();

        for star in 1u8..=5 {
            let active = frame.input.curation.rating >= star;
            let (srect, sresp) = ui.allocate_exact_size(vec2(14.0, 18.0), Sense::click());
            let tint = if active {
                theme::ACCENT_COPPER
            } else if sresp.hovered() {
                theme::TEXT_PRIMARY
            } else {
                theme::TEXT_MUTED
            };
            paint_five_point_star(ui.painter(), srect.center(), 5.5, tint, active);
            if sresp.clicked() {
                let next = if frame.input.curation.rating == star {
                    0
                } else {
                    star
                };
                *ctx.action = UiAction::SetRating {
                    frame_idx: ctx.frame_idx,
                    rating: next,
                };
            }
        }

        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
            if frame.full_dims[0] > 0 && frame.full_dims[1] > 0 {
                ui.label(
                    RichText::new(format!("{}×{}", frame.full_dims[0], frame.full_dims[1]))
                        .monospace()
                        .size(10.0)
                        .color(theme::TEXT_MUTED),
                );
            }
        });
    });
}

pub(super) fn match_status_badge(state: &MatchState) -> (String, Color32, String) {
    match state {
        MatchState::Pending => (tr("Analyzing").to_owned(), theme::TEXT_MUTED, String::new()),
        MatchState::Reference { .. } => (
            tr("Anchor").to_owned(),
            theme::ACCENT_COPPER,
            tr("Reference alignment anchor").to_owned(),
        ),
        MatchState::Matched {
            confidence, method, ..
        } => {
            let pct = (confidence * 100.0).round() as u32;
            let method_str = match method {
                MatchMethod::NeuralSface => tr("ONNX SFace + Face Align"),
                MatchMethod::HeuristicAligned => tr("Face Descriptor + Face Align"),
                MatchMethod::LocalPatch => tr("Local Patch ZNCC"),
                MatchMethod::ManualFace => tr("Manual Face"),
                MatchMethod::ManualPoint => tr("Manual Point"),
            };
            (
                tr_format!("Aligned {0}%", pct),
                COLOR_MATCHED,
                method_str.to_owned(),
            )
        }
        MatchState::Ambiguous { reason, .. } => {
            (tr("Ambiguous").to_owned(), COLOR_AMBER, reason.clone())
        }
        MatchState::Missing { reason } => (tr("Missing").to_owned(), COLOR_MISSING, reason.clone()),
        MatchState::Manual { method, .. } => {
            let tip = match method {
                MatchMethod::ManualFace => tr("Manually assigned face"),
                _ => tr("Manually placed alignment anchor"),
            };
            (tr("Manual").to_owned(), COLOR_MANUAL, tip.to_owned())
        }
    }
}

pub(super) fn badge(ui: &mut Ui, text: &str, color: Color32) -> egui::Response {
    egui::Frame::new()
        .fill(color.gamma_multiply(0.22))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(5, 1))
        .stroke(Stroke::new(1.0, color.gamma_multiply(0.85)))
        .show(ui, |ui| {
            ui.label(
                RichText::new(text)
                    .size(10.0)
                    .strong()
                    .color(Color32::WHITE),
            )
        })
        .inner
}
