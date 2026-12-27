//! Collapsible darkroom accordion sections, Studio Solo Mode state transitions,
//! and shared section UI widgets (color swatch sliders and inline status pills).

use super::state::DevelopPanelState;
use super::toolbar::quiet_button;
use crate::i18n::tr;
use crate::theme;
use crate::widgets::{self, SliderResult, TrackStyle};
use egui::{Color32, CornerRadius, Pos2, Rect, Sense, Stroke, StrokeKind, Ui, Vec2};

/// Updates Solo Mode section state when a Develop accordion header is toggled.
pub(super) fn apply_solo_section_toggle(
    state: &mut DevelopPanelState,
    id: &'static str,
    opened: bool,
) {
    if opened {
        state.active_solo_section = id;
    } else if state.solo_mode && state.active_solo_section == id {
        state.active_solo_section = "";
    }
}

/// Toggles Solo Mode cleanly, preserving or restoring the active section.
pub(super) fn toggle_solo_mode(state: &mut DevelopPanelState) {
    state.solo_mode = !state.solo_mode;
    if state.solo_mode && state.active_solo_section.is_empty() {
        state.active_solo_section = "BASIC";
    }
}

pub(super) fn paint_section_header(
    ui: &Ui,
    rect: Rect,
    title: &str,
    size: f32,
    open: bool,
    color: Color32,
) {
    let painter = ui.painter();
    painter.rect(
        rect,
        0,
        theme::BG_SECTION_HEADER,
        Stroke::new(1.0, theme::BORDER_HAIRLINE),
        StrokeKind::Inside,
    );
    let arrow = rect.right_center() - Vec2::new(12.0, 0.0);
    widgets::paint_disclosure_triangle(painter, arrow, 7.0, open, color);
    painter.text(
        arrow - Vec2::new(10.0, 0.0),
        egui::Align2::RIGHT_CENTER,
        title,
        egui::FontId::proportional(size),
        color,
    );
}

pub(super) fn develop_accordion(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    id: &'static str,
    title: &str,
    default_open: bool,
    body: impl FnOnce(&mut Ui, &mut DevelopPanelState),
) {
    studio_section(ui, state, id, title, default_open, None, body);
}

// A lit switch resets only its own adjustment group. An unlit switch opens the controls.
pub(super) fn studio_section(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    id: &'static str,
    title: &str,
    default_open: bool,
    modified: Option<bool>,
    body: impl FnOnce(&mut Ui, &mut DevelopPanelState),
) -> bool {
    let collapsing_id = ui.make_persistent_id(("rawr_develop_accordion", id));
    let mut cs = egui::collapsing_header::CollapsingState::load_with_default_open(
        ui.ctx(),
        collapsing_id,
        default_open,
    );
    if state.solo_mode {
        cs.set_open(state.active_solo_section == id);
    }
    let is_open = cs.is_open();
    let (_, rect) = ui.allocate_space(Vec2::new(ui.available_width(), 24.0));
    let color = if is_open {
        theme::TEXT_PRIMARY
    } else {
        theme::TEXT_MUTED
    };
    paint_section_header(ui, rect, title, 11.5, is_open, color);
    let mut toggle_rect = rect;
    let mut reset = false;
    let mut expand = false;
    if let Some(edited) = modified {
        toggle_rect.min.x += 32.0;
        let switch = rect.with_max_x(toggle_rect.left());
        let resp = ui
            .interact(switch, collapsing_id.with("power"), Sense::click())
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .on_hover_text(if edited {
                tr_format!("Reset {0}", title)
            } else {
                tr_format!("Open {0}", title)
            });
        let track = Rect::from_center_size(switch.center(), Vec2::new(16., 9.));
        ui.painter().rect(
            track,
            5,
            theme::BG_DEEP,
            Stroke::new(
                1.,
                if resp.hovered() {
                    theme::TEXT_MUTED
                } else {
                    theme::BORDER_SUBTLE
                },
            ),
            StrokeKind::Inside,
        );
        let t = ui.ctx().animate_bool(resp.id, edited);
        ui.painter().circle_filled(
            track.center() + Vec2::new(7.0 * t - 3.5, 0.),
            2.7,
            if edited {
                Color32::from_gray(220)
            } else {
                Color32::from_gray(80)
            },
        );
        reset = resp.clicked() && edited;
        expand = resp.clicked() && !edited;
    } else if id == "BASIC" {
        toggle_rect.min.x += 65.0;
        if quiet_button(
            ui,
            rect.with_max_x(toggle_rect.left()),
            collapsing_id.with("solo"),
            tr("Solo Mode"),
            state.solo_mode,
        )
        .on_hover_text(tr("Expand one panel at a time"))
        .clicked()
        {
            toggle_solo_mode(state);
        }
    }
    let toggle = ui
        .interact(toggle_rect, collapsing_id.with("header"), Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    if toggle.clicked() || expand {
        let open = expand || !is_open;
        cs.set_open(open);
        apply_solo_section_toggle(state, id, open);
        ui.ctx().request_repaint();
    }
    cs.show_body_unindented(ui, |ui| {
        egui::Frame::new()
            .inner_margin(egui::Margin::symmetric(6, 4))
            .show(ui, |ui| {
                if id != "BASIC" {
                    ui.spacing_mut().item_spacing.y = 4.0;
                }
                body(ui, state);
            });
    });
    reset
}

pub(super) fn subsection_label(ui: &mut Ui, label: &str) {
    subsection_divider(ui, label, false);
}

pub(super) fn subsection_divider(ui: &mut Ui, label: &str, auto: bool) -> bool {
    let (id, rect) = ui.allocate_space(Vec2::new(ui.available_width(), 20.0));
    let bounds = ui.painter().text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        label,
        egui::FontId::proportional(10.5),
        theme::TEXT_MUTED,
    );
    let stroke = Stroke::new(1.0, theme::BORDER_HAIRLINE);
    let end = rect.right() - if auto { 42.0 } else { 0.0 };
    ui.painter()
        .hline(rect.left()..=bounds.left() - 8.0, rect.center().y, stroke);
    ui.painter()
        .hline(bounds.right() + 8.0..=end, rect.center().y, stroke);
    auto && quiet_button(ui, rect.with_min_x(end), id.with("auto"), tr("Auto"), false)
        .on_hover_text(tr("Auto Tone (Shift+U)"))
        .clicked()
}

pub(super) fn color_swatch_slider(
    ui: &mut Ui,
    label: &str,
    swatch: Color32,
    value: &mut f32,
) -> SliderResult {
    let mut res = SliderResult::default();
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let (dot_rect, _) = ui.allocate_exact_size(Vec2::new(10.0, 26.0), egui::Sense::hover());
        if ui.is_rect_visible(dot_rect) {
            ui.painter().circle(
                Pos2::new(dot_rect.center().x, dot_rect.top() + 8.0),
                4.0,
                swatch,
                Stroke::new(0.8, Color32::from_black_alpha(120)),
            );
        }
        ui.vertical(|ui| {
            res = widgets::darkroom_slider(
                ui,
                label,
                value,
                -100.0..=100.0,
                0.0,
                0,
                "",
                TrackStyle::Neutral,
            );
        });
    });
    res
}

pub(super) fn draw_inline_pill(ui: &mut Ui, text: &str, bg: Color32, fg: Color32) {
    egui::Frame::new()
        .fill(bg)
        .corner_radius(CornerRadius::same(4))
        .inner_margin(egui::Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(egui::RichText::new(text).size(10.0).strong().color(fg));
        });
}
