//! A paint-only loupe so moving over the preview never steals canvas input.
use crate::{i18n::tr, theme};
use egui::{Align2, Color32, Context, FontId, Painter, Pos2, Rect, Stroke, StrokeKind, pos2, vec2};

pub(crate) type Pixels = [[[u8; 4]; 9]; 9];

pub(crate) enum SampleArea {
    Pixel,
    Average5x5,
}

fn popup_rect(pointer: Pos2, bounds: Rect, hint_width: f32) -> Rect {
    let size = vec2(210_f32.max(98. + hint_width), 88.);
    let place = |p: f32, min: f32, max: f32, length: f32| {
        let start = if p + 18. + length <= max {
            p + 18.
        } else {
            p - 18. - length
        };
        start.clamp(min, (max - length).max(min))
    };
    Rect::from_min_size(
        pos2(
            place(pointer.x, bounds.left(), bounds.right(), size.x),
            place(pointer.y, bounds.top(), bounds.bottom(), size.y),
        ),
        size,
    )
}

fn paint_pixels(painter: &Painter, rect: Rect, pixels: &Pixels, side: f32) {
    for (y, row) in pixels.iter().enumerate() {
        for (x, &[r, g, b, a]) in row.iter().enumerate() {
            let at = rect.min + vec2(x as f32, y as f32) * 8.;
            let cell = Rect::from_min_size(at, vec2(8., 8.));
            if a != 255 {
                let gray = if (x + y) % 2 == 0 { 90 } else { 145 };
                painter.rect_filled(cell, 0, Color32::from_gray(gray));
            }
            painter.rect_filled(cell, 0, Color32::from_rgba_unmultiplied(r, g, b, a));
        }
    }
    let grid = Stroke::new(0.75, Color32::from_black_alpha(65));
    for n in 1..9 {
        let offset = n as f32 * 8.;
        painter.vline(rect.left() + offset, rect.y_range(), grid);
        painter.hline(rect.x_range(), rect.top() + offset, grid);
    }
    let focus = Rect::from_center_size(rect.center(), vec2(side, side) * 8.);
    painter.rect_stroke(
        focus,
        0,
        Stroke::new(2., Color32::BLACK),
        StrokeKind::Outside,
    );
    painter.rect_stroke(
        focus,
        0,
        Stroke::new(1., Color32::WHITE),
        StrokeKind::Outside,
    );
}

pub(crate) fn hex_color([r, g, b, a]: [u8; 4]) -> String {
    if a == 255 {
        format!("#{r:02X}{g:02X}{b:02X}")
    } else {
        format!("#{r:02X}{g:02X}{b:02X}{a:02X}")
    }
}

pub(crate) fn paint(
    ctx: &Context,
    pointer: Pos2,
    rgba: [u8; 4],
    pixels: Option<&Pixels>,
    area: SampleArea,
) {
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Tooltip,
        egui::Id::unique("eyedropper_preview"),
    ));
    let (side, text) = match area {
        SampleArea::Pixel => (1., tr("Right-click to edit")),
        SampleArea::Average5x5 => (5., tr("5 x 5 average")),
    };
    let hint = painter.layout_no_wrap(
        text.to_owned(),
        FontId::proportional(11.),
        theme::TEXT_MUTED,
    );
    let panel = popup_rect(pointer, ctx.content_rect().shrink(4.), hint.size().x);
    let shadow = ctx.global_style().visuals.popup_shadow;
    painter.add(shadow.as_shape(panel, egui::CornerRadius::same(3)));
    painter.rect_filled(panel, 3, theme::BG_PANEL);
    painter.rect_stroke(
        panel,
        3,
        Stroke::new(1., theme::BORDER_SUBTLE),
        StrokeKind::Inside,
    );

    let [r, g, b, a] = rgba;
    let color = Color32::from_rgba_unmultiplied(r, g, b, a);
    let loupe = Rect::from_min_size(panel.min + vec2(8., 8.), vec2(72., 72.));
    if let Some(pixels) = pixels {
        paint_pixels(&painter, loupe, pixels, side);
    } else {
        egui::color_picker::show_color_at(&painter, color, loupe);
    }
    painter.rect_stroke(
        loupe,
        0,
        Stroke::new(1., theme::BORDER_SUBTLE),
        StrokeKind::Outside,
    );

    let at = panel.min + vec2(90., 8.);
    let swatch = Rect::from_min_size(at, vec2(28., 22.));
    egui::color_picker::show_color_at(&painter, color, swatch);
    painter.rect_stroke(
        swatch,
        0,
        Stroke::new(1., Color32::from_white_alpha(64)),
        StrokeKind::Inside,
    );
    let hex = hex_color(rgba);
    painter.text(
        at + vec2(36., 11.),
        Align2::LEFT_CENTER,
        hex,
        FontId::monospace(13.),
        theme::TEXT_PRIMARY,
    );
    painter.text(
        at + vec2(0., 37.),
        Align2::LEFT_CENTER,
        format!("RGB {r:3} {g:3} {b:3}"),
        FontId::monospace(12.),
        theme::TEXT_PRIMARY,
    );
    painter.galley(
        at + vec2(0., 62. - hint.size().y * 0.5),
        hint,
        theme::TEXT_MUTED,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eyedropper_flips_at_window_edges_and_keeps_target_visible() {
        let bounds = Rect::from_min_size(pos2(32., 16.), vec2(800., 600.));
        for point in [
            bounds.min,
            bounds.right_top(),
            bounds.max,
            bounds.left_bottom(),
            bounds.center(),
        ] {
            for hint_width in [85., 202.] {
                let popup = popup_rect(point, bounds, hint_width);
                assert!(bounds.contains_rect(popup));
                assert!(!popup.expand(12.).contains(point));
                assert!(popup.width() >= hint_width + 98.);
            }
        }
    }
}
