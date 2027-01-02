//! Collapsible darkroom accordion sections, Studio Solo Mode state transitions,
//! and shared section UI widgets (color swatch sliders and inline status pills).

use super::cards;
use super::state::DevelopPanelState;
use super::toolbar::quiet_button;
use crate::i18n::tr;
use crate::theme;
use crate::widgets::{self, SliderResult, TrackStyle};
use egui::{Color32, CornerRadius, Pos2, Sense, Stroke, Ui, Vec2};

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

// A copper dot resets just its adjustment group. An unlit dot opens the controls.
pub(super) fn studio_section(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    id: &'static str,
    title: &str,
    default_open: bool,
    modified: Option<bool>,
    body: impl FnOnce(&mut Ui, &mut DevelopPanelState),
) -> bool {
    let pinned = state.pinned_groups.contains(id);
    if id != "BASIC"
        && state.reveal_section != Some(id)
        && ((state.modified_only && modified == Some(false)) || (state.pinned_only && !pinned))
    {
        return false;
    }
    let collapsing_id = ui.make_persistent_id(("rawr_develop_accordion", id));
    let mut cs = egui::collapsing_header::CollapsingState::load_with_default_open(
        ui.ctx(),
        collapsing_id,
        default_open,
    );
    if state.solo_mode {
        cs.set_open(state.active_solo_section == id);
    }
    if state.reveal_section == Some(id) {
        state.reveal_section = None;
        cs.set_open(true);
        ui.scroll_to_cursor(Some(egui::Align::TOP));
    }
    let reset = cards::card(ui, |ui| {
        let (_, rect) = ui.allocate_space(Vec2::new(ui.available_width(), 22.0));
        let mut toggle_rect = rect;
        let mut reset = false;
        let mut expand = false;
        if let Some(edited) = modified {
            toggle_rect.max.x -= 26.0;
            let slot = rect.with_min_x(toggle_rect.right());
            let response = ui
                .interact(slot, collapsing_id.with("reset"), Sense::click())
                .on_hover_cursor(egui::CursorIcon::PointingHand)
                .on_hover_text(if edited {
                    tr_format!("Reset {0}", title)
                } else {
                    tr_format!("Open {0}", title)
                });
            if response.hovered() || response.has_focus() {
                ui.painter().circle_filled(
                    slot.center(),
                    7.0,
                    theme::appearance(ui).accent().gamma_multiply(0.16),
                );
            }
            ui.painter().circle_filled(
                slot.center(),
                3.2,
                if edited {
                    theme::appearance(ui).accent()
                } else {
                    theme::BORDER_SUBTLE
                },
            );
            reset = reset_click(ui, &response, state, id) && edited;
            expand = response.clicked() && !edited;
        } else if id == "BASIC" {
            toggle_rect.max.x -= 70.0;
            let solo = rect
                .with_min_x(toggle_rect.right())
                .shrink2(Vec2::new(4.0, 2.0));
            if !state.solo_mode {
                ui.painter()
                    .rect_filled(solo, CornerRadius::same(4), theme::BG_CARD_ELEVATED);
            }
            if quiet_button(
                ui,
                solo,
                collapsing_id.with("solo"),
                tr("Solo Mode"),
                state.solo_mode,
            )
            .on_hover_text(tr("Expand one panel at a time"))
            .clicked()
            {
                toggle_solo_mode(state);
            }
            for (name, on, width) in [
                ("Pinned", &mut state.pinned_only, 47.),
                ("Modified only", &mut state.modified_only, 82.),
            ] {
                let target = toggle_rect.with_min_x(toggle_rect.right() - width);
                toggle_rect.max.x -= width;
                if quiet_button(ui, target, collapsing_id.with(name), tr(name), *on).clicked() {
                    *on = !*on;
                }
            }
        }
        if id != "BASIC" {
            let pin = toggle_rect.with_min_x(toggle_rect.right() - 34.);
            toggle_rect.max.x -= 34.;
            if quiet_button(ui, pin, collapsing_id.with("pin"), tr("Pin"), pinned).clicked() {
                if pinned {
                    state.pinned_groups.remove(id);
                } else {
                    state.pinned_groups.insert(id.to_owned());
                }
            }
            let eye = toggle_rect.with_min_x(toggle_rect.right() - 26.);
            toggle_rect.max.x -= 26.;
            bypass_eye(ui, eye, collapsing_id.with("bypass"), state, id);
        }
        let toggle = cards::disclosure(
            ui,
            collapsing_id.with("header"),
            toggle_rect,
            title,
            cs.is_open() || expand,
            11.5,
        );
        if toggle || expand {
            let open = expand || !cs.is_open();
            cs.set_open(open);
            apply_solo_section_toggle(state, id, open);
            ui.request_repaint();
        }
        if cs.is_open() {
            cards::divider(ui, rect);
        }
        cs.show_body_unindented(ui, |ui| {
            egui::Frame::new()
                .inner_margin(egui::Margin::symmetric(6, 3))
                .show(ui, |ui| {
                    if id != "BASIC" {
                        ui.spacing_mut().item_spacing.y = 4.0;
                    }
                    body(ui, state);
                });
        });
        reset
    });
    ui.add_space(5.0);
    reset
}

pub(super) fn subsection_label(ui: &mut Ui, label: &str) {
    subsection_divider(ui, label, false);
}

pub(super) fn subsection_divider(ui: &mut Ui, label: &str, auto: bool) -> bool {
    let (id, rect) = ui.allocate_space(Vec2::new(
        ui.available_width(),
        ui.spacing().interact_size.y,
    ));
    let end = rect.right() - if auto { 44.0 } else { 0.0 };
    let bounds = ui.painter().text(
        rect.left_center() + Vec2::new(2.0, 0.0),
        egui::Align2::LEFT_CENTER,
        label,
        egui::FontId::proportional(10.5),
        theme::TEXT_MUTED,
    );
    if bounds.right() + 8.0 < end {
        ui.painter().hline(
            bounds.right() + 8.0..=end,
            rect.center().y,
            Stroke::new(1.0, egui::Color32::from_white_alpha(10)),
        );
    }
    auto && super::toolbar::auto_button(ui, rect.with_min_x(end + 4.0), id.with("auto"))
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

pub(crate) fn reset_section(r: &mut rawr_core::EditRecipe, id: &str) {
    match id {
        "TONE_CURVE" => r.tone_curve = Default::default(),
        "HSL" => r.hsl = Default::default(),
        "COLOR_GRADING" => r.color_grading = Default::default(),
        "POINT_COLOR" => r.point_colors.clear(),
        "COLOR_ANCHORS" => r.color_anchors.clear(),
        "BW_MIX" => r.bw = Default::default(),
        "DETAIL" => r.detail = Default::default(),
        "LENS_BLUR" => r.lens_blur = Default::default(),
        "RELIGHT" => r.relight = None,
        "LENS_CORRECTIONS" => r.optics = Default::default(),
        "TRANSFORM" => r.geometry = Default::default(),
        "EFFECTS" => r.effects = Default::default(),
        "CALIBRATION" => r.calibration = Default::default(),
        "Tone" => {
            r.exposure = 0.;
            r.contrast = 0.;
            r.shadows = 0.;
            r.highlights = 0.;
            r.whites = 0.;
            r.blacks = 0.;
        }
        "Presence" => {
            r.texture = 0.;
            r.clarity = 0.;
            r.dehaze = 0.;
            r.vibrance = 0.;
            r.saturation = 0.;
        }
        "White Balance" => {
            r.temperature = 0.;
            r.tint = 0.;
        }
        _ => {}
    }
}

fn reset_click(
    ui: &Ui,
    response: &egui::Response,
    state: &mut DevelopPanelState,
    id: &'static str,
) -> bool {
    let key = response.id.with("preview_reset");
    if response.is_pointer_button_down_on() && ui.input(|i| i.modifiers.alt) {
        ui.data_mut(|d| d.insert_temp(key, true));
    }
    let preview = ui.data(|d| d.get_temp::<bool>(key)).unwrap_or(false);
    if preview && response.is_pointer_button_down_on() {
        state.bypass = Some(id);
    }
    if !response.is_pointer_button_down_on() {
        ui.data_mut(|d| d.remove::<bool>(key));
    }
    response.clicked() && !preview && !ui.input(|i| i.modifiers.alt)
}

pub(super) fn bypass_eye(
    ui: &Ui,
    slot: egui::Rect,
    key: egui::Id,
    state: &mut DevelopPanelState,
    id: &'static str,
) {
    let r = ui
        .interact(slot, key, Sense::click_and_drag())
        .on_hover_text(tr("Hold to bypass this section"));
    let c = slot.center();
    let ink = if r.hovered() || r.is_pointer_button_down_on() {
        theme::appearance(ui).accent()
    } else {
        theme::TEXT_MUTED
    };
    ui.painter().add(egui::Shape::ellipse_stroke(
        c,
        egui::vec2(7., 4.5),
        Stroke::new(1.2, ink),
    ));
    ui.painter().circle_filled(c, 2., ink);
    if r.is_pointer_button_down_on() {
        state.bypass = Some(id);
    }
}

pub(super) fn basic_header(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    id: &'static str,
    edited: bool,
    out: &mut super::DevelopPanelOutput,
) -> bool {
    let mut reset = false;
    ui.horizontal(|ui| {
        if id != "White Balance" {
            let caption = if edited {
                theme::appearance(ui).accent()
            } else {
                theme::TEXT_PRIMARY
            };
            ui.colored_label(caption, tr(id));
            if id == "Tone" && ui.small_button(tr("Auto")).clicked() {
                out.auto_tone_requested = true;
            }
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let pinned = state.pinned_groups.contains(id);
            if ui.selectable_label(pinned, tr("Pin")).clicked() {
                if pinned {
                    state.pinned_groups.remove(id);
                } else {
                    state.pinned_groups.insert(id.to_owned());
                }
            }
            let r = ui
                .small_button(tr("Reset group"))
                .on_hover_text(tr("Hold Alt and press to preview reset"));
            reset = reset_click(ui, &r, state, id) && edited;
            let (key, slot) = ui.allocate_space(egui::vec2(21., ui.spacing().interact_size.y));
            bypass_eye(ui, slot, key, state, id);
        });
    });
    if reset {
        out.changed = true;
        out.committed = true;
    }
    reset
}
