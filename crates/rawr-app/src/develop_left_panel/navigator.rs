use super::{DevelopLeftOutput, NavigatorZoom, section_header, text_action};
use crate::i18n::tr;
use crate::theme;
use egui::{
    Align2, Color32, CornerRadius, FontId, Rect, Sense, Stroke, StrokeKind, TextureHandle, Ui, Vec2,
};

pub(super) fn render_navigator_section(
    ui: &mut Ui,
    active_thumb: Option<&TextureHandle>,
    canvas_zoom: f32,
    canvas_pan_norm: Vec2,
    out: &mut DevelopLeftOutput,
) {
    let (mut section, slots) =
        section_header::<4>(ui, "rawr_dev_left_navigator", tr("Navigator"), true);

    // The canvas supplies a ratio relative to Fit, not the image's pixel scale.
    // Bind the chosen mode to the next frame's ratio until another zoom changes it.
    let zoom_id = section.id().with("zoom");
    let active = ui.ctx().data_mut(|data| {
        if let Some((mode, ratio)) = data.get_temp::<(NavigatorZoom, Option<f32>)>(zoom_id) {
            if ratio.is_none() {
                data.insert_temp(zoom_id, (mode, Some(canvas_zoom)));
                return Some(mode);
            }
            if ratio == Some(canvas_zoom) {
                return Some(mode);
            }
            data.remove::<(NavigatorZoom, Option<f32>)>(zoom_id);
        }
        (canvas_zoom == 1.0).then_some(NavigatorZoom::Fit)
    });
    let presets = [
        (tr("FIT"), NavigatorZoom::Fit),
        (tr("FILL"), NavigatorZoom::Fill),
        ("1:1", NavigatorZoom::OneToOne),
        ("2:1", NavigatorZoom::TwoToOne),
    ];
    for (rect, (label, mode)) in slots.into_iter().zip(presets) {
        if text_action(ui, section.id(), rect, label, 9.5, active == Some(mode)).clicked() {
            ui.ctx()
                .data_mut(|data| data.insert_temp(zoom_id, (mode, None::<f32>)));
            out.set_zoom = Some(mode);
        }
    }

    section.show_body_unindented(ui, |ui| {
        egui::Frame::new().inner_margin(6).show(ui, |ui| {
            let (preview_rect, response) = ui.allocate_exact_size(
                Vec2::new(ui.available_width(), 148.0),
                Sense::click_and_drag(),
            );
            let painter = ui.painter().with_clip_rect(preview_rect);
            let corners = CornerRadius::same(4);
            painter.rect_filled(preview_rect, corners, theme::BG_DEEP);
            let target_rect = if let Some(handle) = active_thumb {
                let img_rect = aspect_fit_rect(preview_rect.shrink(1.0), handle.resolution_vec2());
                egui::Image::new(handle)
                    .corner_radius(3)
                    .paint_at(ui, img_rect);
                img_rect
            } else {
                painter.text(
                    preview_rect.center(),
                    Align2::CENTER_CENTER,
                    tr("No Preview"),
                    FontId::proportional(11.0),
                    theme::TEXT_MUTED,
                );
                preview_rect
            };
            painter.rect_stroke(
                preview_rect,
                corners,
                Stroke::new(1.0, theme::BORDER_HAIRLINE),
                StrokeKind::Inside,
            );

            if canvas_zoom > 1.0 && active_thumb.is_some() {
                let inv = 1.0 / canvas_zoom;
                let half = 0.5 * inv;
                let center = (Vec2::splat(0.5) + canvas_pan_norm)
                    .clamp(Vec2::splat(half), Vec2::splat(1.0 - half));
                let vp_rect = Rect::from_center_size(
                    target_rect.min + target_rect.size() * center,
                    target_rect.size() * inv,
                );
                painter.rect_stroke(
                    vp_rect,
                    CornerRadius::same(2),
                    Stroke::new(1.0, Color32::from_black_alpha(150)),
                    StrokeKind::Outside,
                );
                painter.rect_stroke(
                    vp_rect,
                    CornerRadius::same(2),
                    Stroke::new(1.0, theme::ACCENT_COPPER),
                    StrokeKind::Inside,
                );
            }

            // Click or drag to pan viewport to normalized [0..1, 0..1] target
            if (response.clicked() || response.dragged())
                && let Some(pos) = response.interact_pointer_pos()
            {
                let nx =
                    ((pos.x - target_rect.left()) / target_rect.width().max(1.0)).clamp(0.0, 1.0);
                let ny =
                    ((pos.y - target_rect.top()) / target_rect.height().max(1.0)).clamp(0.0, 1.0);
                out.pan_to_normalized = Some(Vec2::new(nx, ny));
            }
        });
    });
}

pub(super) fn aspect_fit_rect(bounds: Rect, content_size: Vec2) -> Rect {
    if content_size.x <= 0.0
        || content_size.y <= 0.0
        || bounds.width() <= 0.0
        || bounds.height() <= 0.0
    {
        return bounds;
    }
    let scale = (bounds.width() / content_size.x).min(bounds.height() / content_size.y);
    let fitted = content_size * scale;
    Rect::from_center_size(bounds.center(), fitted)
}
