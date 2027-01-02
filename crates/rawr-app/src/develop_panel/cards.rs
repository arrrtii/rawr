//! Shared framing, disclosure targets and pinned actions for the two Develop rails.

use crate::{theme, widgets};
use egui::{Align2, CornerRadius, Frame, Id, Margin, Rect, Response, Sense, Stroke, Ui, Vec2};

pub(crate) const RAIL_PAD: i8 = 6;
pub(crate) const FOOTER_HEIGHT: f32 = 34.0;
const HAIRLINE: Stroke = Stroke {
    width: 1.0,
    color: theme::BORDER_HAIRLINE,
};

pub(crate) fn card<R>(ui: &mut Ui, contents: impl FnOnce(&mut Ui) -> R) -> R {
    Frame::new()
        .fill(theme::BG_CARD)
        .corner_radius(CornerRadius::same(6))
        .stroke(HAIRLINE)
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            contents(ui)
        })
        .inner
}

/// Keep the action slots outside the disclosure target, even on a closed card.
pub(crate) fn disclosure(ui: &Ui, id: Id, rect: Rect, title: &str, open: bool, size: f32) -> bool {
    let response = ui
        .interact(rect, id, Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), title));
    let clicked = response.clicked();
    let open = if clicked { !open } else { open };
    let color = if open {
        theme::TEXT_PRIMARY
    } else {
        theme::TEXT_MUTED
    };
    widgets::paint_disclosure_triangle(
        ui.painter(),
        rect.left_center() + Vec2::new(11.0, 0.0),
        7.0,
        open,
        if response.hovered() || response.has_focus() {
            theme::TEXT_PRIMARY
        } else {
            color
        },
    );
    if widgets::paint_label(
        ui.painter(),
        rect.with_min_x(rect.left() + 21.0),
        Align2::LEFT_CENTER,
        title,
        size,
        color,
    ) {
        response.on_hover_text(title);
    }
    clicked
}

pub(crate) fn divider(ui: &Ui, header: Rect) {
    ui.painter().hline(
        header.x_range(),
        header.bottom() - 0.5,
        Stroke::new(1.0, egui::Color32::from_white_alpha(10)),
    );
}

pub(crate) fn footer(ui: &mut Ui, actions: impl FnOnce(&mut Ui)) {
    let row = Frame::new()
        .fill(theme::BG_TOPBAR)
        .inner_margin(Margin::symmetric(RAIL_PAD, 5))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            ui.spacing_mut().button_padding.y = 2.0;
            ui.horizontal(actions);
        })
        .response
        .rect;
    ui.painter().hline(row.x_range(), row.top() + 0.5, HAIRLINE);
}

pub(crate) fn footer_button(
    ui: &mut Ui,
    width: f32,
    label: &str,
    enabled: bool,
    reset: bool,
) -> Response {
    let mut text = egui::RichText::new(label).size(11.5);
    let mut border = HAIRLINE;
    if enabled && reset {
        text = text.color(theme::ACCENT_COPPER_TEXT);
        border.color = theme::ACCENT_COPPER.gamma_multiply(0.45);
    }
    ui.add_enabled(
        enabled,
        egui::Button::new(text)
            .min_size(Vec2::new(width, FOOTER_HEIGHT - 10.0))
            .truncate()
            .fill(theme::BG_CONTROL)
            .corner_radius(CornerRadius::same(5))
            .stroke(border),
    )
}
