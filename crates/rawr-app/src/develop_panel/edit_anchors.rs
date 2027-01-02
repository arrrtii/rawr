use super::{ActiveCanvasTool, DevelopPanelOutput, EditTabCtx, sections::studio_section};
use crate::i18n::tr;
use crate::theme;
use crate::widgets::{self, TrackStyle};
use egui::{Color32, RichText, Stroke, Ui, Vec2};
use rawr_core::{ColorAnchor, MAX_COLOR_ANCHORS};

pub(super) fn render(ui: &mut Ui, ctx: &mut EditTabCtx<'_>) {
    let picking = *ctx.active_tool == ActiveCanvasTool::ColorAnchorPicker;
    let anchors = &mut ctx.recipe.color_anchors;
    let reset = studio_section(
        ui,
        ctx.state,
        "COLOR_ANCHORS",
        tr("Color Anchors"),
        picking || !anchors.is_empty(),
        Some(!anchors.is_empty()),
        |ui, state| {
            let label = if picking {
                tr("Done")
            } else {
                tr("Pick anchor")
            };
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(
                        picking || anchors.len() < MAX_COLOR_ANCHORS,
                        egui::Button::new(label).small().selected(picking),
                    )
                    .clicked()
                {
                    *ctx.active_tool = if picking {
                        ActiveCanvasTool::PanZoom
                    } else {
                        ActiveCanvasTool::ColorAnchorPicker
                    };
                }
                ui.weak(format!("{}/{}", anchors.len(), MAX_COLOR_ANCHORS));
            });
            if anchors.is_empty() {
                ui.label(
                    RichText::new(tr(
                        "Sample a color to keep it steady as you edit this photo.",
                    ))
                    .size(11.)
                    .color(theme::TEXT_MUTED),
                );
                return;
            }
            let selected = &mut state.selected_color_anchor;
            *selected = (*selected).min(anchors.len() - 1);
            ui.horizontal_wrapped(|ui| {
                for (idx, anchor) in anchors.iter().enumerate() {
                    if swatch(ui, anchor, idx, *selected == idx) {
                        *selected = idx;
                    }
                }
            });
            let anchor = &mut anchors[*selected];
            if let Some(meta) = ctx.metadata
                && meta.width > 0
                && meta.height > 0
                && rawr_gpu::anchor_preview_uv(
                    &ctx.recipe.geometry,
                    meta.width as f32 / meta.height as f32,
                    anchor.source_uv,
                )
                .is_none()
            {
                ui.weak(tr("Sample outside the crop. Protection paused."));
            }
            if controls(ui, anchor, ctx.out) {
                anchors.remove(*selected);
                *selected = (*selected).min(anchors.len().saturating_sub(1));
            }
        },
    );
    if reset {
        anchors.clear();
        ctx.out.changed = true;
        ctx.out.committed = true;
        if picking {
            *ctx.active_tool = ActiveCanvasTool::PanZoom;
        }
    }
}

fn swatch(ui: &mut Ui, anchor: &ColorAnchor, idx: usize, selected: bool) -> bool {
    let [r, g, b] = anchor.target_rgb.map(|v| (v * 255.).round() as u8);
    let color = Color32::from_rgb(r, g, b);
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(22.), egui::Sense::click());
    ui.painter().circle_filled(
        rect.center(),
        8.,
        if anchor.enabled {
            color
        } else {
            color.gamma_multiply(0.35)
        },
    );
    ui.painter().circle_stroke(
        rect.center(),
        10.,
        if selected || response.hovered() {
            Stroke::new(1.5, Color32::WHITE)
        } else {
            Stroke::new(1., theme::BORDER_HAIRLINE)
        },
    );
    response
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text(tr_format!(
            "Anchor {0} · {1}",
            idx + 1,
            format!("#{r:02X}{g:02X}{b:02X}")
        ))
        .clicked()
}

fn controls(ui: &mut Ui, anchor: &mut ColorAnchor, out: &mut DevelopPanelOutput) -> bool {
    let mut remove = false;
    ui.horizontal_wrapped(|ui| {
        if ui.checkbox(&mut anchor.enabled, tr("Enable")).changed() {
            out.changed = true;
            out.committed = true;
        }
        let mut local = anchor.radius > 0.;
        if ui
            .checkbox(&mut local, tr("Local"))
            .on_hover_text(tr("Protect similar colors near the sampled point only."))
            .changed()
        {
            anchor.radius = if local { 20. } else { 0. };
            out.changed = true;
            out.committed = true;
        }
        remove = ui.small_button(tr("Remove")).clicked();
    });
    if remove {
        out.changed = true;
        out.committed = true;
        return true;
    }
    let mut slider = |name, value: &mut f32, min, default| {
        out.apply_slider(widgets::darkroom_slider(
            ui,
            name,
            value,
            min..=100.,
            default,
            0,
            "%",
            TrackStyle::Neutral,
        ));
    };
    slider(tr("Strength"), &mut anchor.strength, 0., 100.);
    slider(tr("Range"), &mut anchor.range, 0., 40.);
    slider(tr("Tone"), &mut anchor.tone, 0., 100.);
    if anchor.radius > 0. {
        slider(tr("Radius"), &mut anchor.radius, 1., 20.);
    }
    ui.label(
        RichText::new(tr(
            "Lower Tone to let brightness change while protecting color.",
        ))
        .size(11.)
        .color(theme::TEXT_MUTED),
    );
    false
}
