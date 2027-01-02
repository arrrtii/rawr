//! Common framing and button treatments for Library panels and the filmstrip.

use crate::develop_panel::cards;
use crate::theme;
use egui::{Button, CornerRadius, Frame, Margin, RichText, Stroke, Ui};

pub(super) fn rail_frame() -> Frame {
    Frame::new()
        .fill(theme::BG_PANEL)
        .inner_margin(Margin::same(cards::RAIL_PAD))
}

pub(super) fn section_card(ui: &mut Ui, contents: impl FnOnce(&mut Ui)) {
    cards::card(ui, |ui| {
        Frame::new()
            .inner_margin(Margin::symmetric(cards::RAIL_PAD, 4))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.spacing_mut().item_spacing.y = 3.0;
                contents(ui);
            });
    });
}

pub(super) fn pill(label: &str, active: bool) -> Button<'static> {
    let text = RichText::new(label).size(11.0);
    let button = if active {
        Button::new(text.strong().color(theme::ACCENT_COPPER_TEXT))
            .fill(theme::ACCENT_COPPER_SOFT)
            .stroke(Stroke::new(1.0, theme::ACCENT_COPPER.gamma_multiply(0.45)))
    } else {
        Button::new(text.color(theme::TEXT_PRIMARY))
            .fill(theme::BG_CONTROL)
            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
    };
    button.selected(active).corner_radius(CornerRadius::same(5))
}

pub(super) fn primary_button(ui: &Ui, label: &str, size: f32) -> Button<'static> {
    Button::new(
        RichText::new(label)
            .font(crate::i18n::top_bar_font(ui, size))
            .color(theme::TEXT_ON_COPPER),
    )
    .fill(theme::ACCENT_COPPER)
    .stroke(Stroke::new(1.0, theme::ACCENT_COPPER_HOVER))
    .corner_radius(CornerRadius::same(5))
}
