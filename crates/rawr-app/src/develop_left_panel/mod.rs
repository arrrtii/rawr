//! Studio Left Develop Sidebar:
//! - Navigator (zoom preset strip + interactive preview box with viewport indicator)
//! - Presets (grouped collapsible categories, 0%-200% Amount slider, live hover preview, inline save & `.xmp` / `.lrtemplate` / pack import)
//! - Snapshots (inline create + 1-click restore)
//! - History (newest-first visual clickable history with current highlight & undone dimming)
//! - Virtual Copies (Master + variants + create)
//! - Pinned bottom footer (`Copy...` & `Paste`)

mod navigator;
mod presets;
mod sections;
#[cfg(test)]
mod tests;

use crate::develop_panel::{DevelopPanelState, cards};
use crate::i18n::tr;
use crate::{theme, widgets};
use egui::collapsing_header::CollapsingState;
use egui::{
    Align2, Color32, CornerRadius, FontId, Margin, Pos2, Rect, Response, RichText, ScrollArea,
    Sense, TextureHandle, Ui, Vec2,
};
use rawr_core::{EditRecipe, Preset, SidecarDocument};

/// Standard Navigator zoom presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NavigatorZoom {
    Fit,
    Fill,
    OneToOne,
    TwoToOne,
}

/// Action signals emitted by [`render_develop_left_panel`] for `app.rs` to execute.
#[derive(Debug, Default)]
pub struct DevelopLeftOutput {
    pub set_zoom: Option<NavigatorZoom>,
    /// Normalized `[0..1, 0..1]` click/drag target inside the Navigator preview thumbnail.
    pub pan_to_normalized: Option<Vec2>,
    pub apply_preset: Option<Preset>,
    pub apply_auto_retouch: Option<String>,
    pub apply_user_adaptive_preset: Option<String>,
    pub delete_user_adaptive_preset: Option<String>,
    pub save_user_preset: Option<(String, String)>,
    pub delete_user_preset: Option<String>,
    pub import_xmp_preset: bool,
    pub import_preset_folder: bool,
    pub preset_amount_changed: bool,
    pub preset_amount_committed: bool,
    pub create_snapshot_name: Option<String>,
    pub restore_recipe: Option<EditRecipe>,
    pub jump_to_history: Option<usize>,
    pub create_virtual_copy: bool,
    pub switch_virtual_copy: Option<Option<String>>,
    pub open_copy_settings: bool,
    pub paste_settings: bool,
}

/// Renders the Left Develop Sidebar.
#[allow(clippy::too_many_arguments)]
pub fn render_develop_left_panel(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    sidecar: &SidecarDocument,
    history_labels: &[String],
    history_cursor: usize,
    active_thumb: Option<&TextureHandle>,
    canvas_zoom: f32,
    canvas_pan_norm: Vec2,
    has_clipboard: bool,
) -> DevelopLeftOutput {
    let mut out = DevelopLeftOutput::default();

    egui::Panel::left("rawr_develop_left")
        .default_size(252.0)
        .size_range(216.0..=340.0)
        .resizable(true)
        .show_separator_line(false)
        .frame(egui::Frame::new().fill(theme::BG_PANEL))
        .show(ui, |ui| {
            render_footer(ui, has_clipboard, &mut out);
            ScrollArea::vertical()
                .id_salt("rawr_dev_left_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    egui::Frame::new()
                        .inner_margin(Margin::same(cards::RAIL_PAD))
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 6.0;
                            cards::card(ui, |ui| {
                                navigator::render_navigator_section(
                                    ui,
                                    active_thumb,
                                    canvas_zoom,
                                    canvas_pan_norm,
                                    &mut out,
                                )
                            });
                            cards::card(ui, |ui| {
                                presets::render_presets_section(ui, state, &mut out)
                            });
                            cards::card(ui, |ui| {
                                sections::render_snapshots_section(ui, state, sidecar, &mut out)
                            });
                            cards::card(ui, |ui| {
                                sections::render_history_section(
                                    ui,
                                    history_labels,
                                    history_cursor,
                                    &mut out,
                                )
                            });
                            cards::card(ui, |ui| {
                                sections::render_virtual_copies_section(ui, sidecar, &mut out)
                            });
                        });
                });
        });

    out
}

pub(super) const ROW_HEIGHT: f32 = 19.0;

fn render_footer(ui: &mut Ui, has_clipboard: bool, out: &mut DevelopLeftOutput) {
    egui::Panel::bottom("rawr_dev_left_footer")
        .exact_size(cards::FOOTER_HEIGHT)
        .show_separator_line(false)
        .frame(egui::Frame::new())
        .show(ui, |ui| {
            cards::footer(ui, |ui| {
                let width = (ui.available_width() - ui.spacing().item_spacing.x) * 0.5;
                out.open_copy_settings =
                    cards::footer_button(ui, width, tr("Copy..."), true, false)
                        .on_hover_text(tr("Copy Develop Settings... (Ctrl+Shift+C)"))
                        .clicked();
                out.paste_settings =
                    cards::footer_button(ui, width, tr("Paste"), has_clipboard, false)
                        .on_hover_text(tr("Paste Develop Settings (Ctrl+Shift+V)"))
                        .clicked();
            });
        });
}

/// Reserve non-overlapping hit targets for header actions, even when the body is closed.
pub(super) fn section_header<const N: usize>(
    ui: &mut Ui,
    salt: &str,
    title: &str,
    default_open: bool,
) -> (CollapsingState, [Rect; N]) {
    const ACTION_WIDTH: f32 = 25.0;
    let (_, bar) = ui.allocate_space(Vec2::new(ui.available_width(), 24.0));

    let start = bar.right() - 5.0 - N as f32 * ACTION_WIDTH;
    let actions = std::array::from_fn(|i| {
        Rect::from_min_size(
            Pos2::new(start + i as f32 * ACTION_WIDTH, bar.top() + 1.0),
            Vec2::new(ACTION_WIDTH, bar.height() - 2.0),
        )
    });
    let mut toggle = bar;
    if N > 0 {
        toggle.max.x = start;
    }
    let id = ui.make_persistent_id(salt);
    let state = disclosure(ui, id, toggle, title, default_open, 11.5);
    if state.is_open() {
        cards::divider(ui, bar);
    }
    (state, actions)
}

pub(super) fn list_body(ui: &mut Ui, section: &mut CollapsingState, body: impl FnOnce(&mut Ui)) {
    section.show_body_unindented(ui, |ui| {
        egui::Frame::new()
            .inner_margin(Margin::symmetric(0, 3))
            .show(ui, body);
    });
}

pub(super) fn disclosure(
    ui: &Ui,
    id: egui::Id,
    rect: Rect,
    title: &str,
    default_open: bool,
    size: f32,
) -> CollapsingState {
    let mut state = CollapsingState::load_with_default_open(ui.ctx(), id, default_open);
    if cards::disclosure(ui, id, rect, title, state.is_open(), size) {
        state.toggle(ui);
    }
    state
}

pub(super) fn text_action(
    ui: &Ui,
    id: egui::Id,
    rect: Rect,
    label: &str,
    size: f32,
    active: bool,
) -> Response {
    let response = ui
        .interact(rect, id.with(label), Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), label));
    let hovered = response.hovered() || response.has_focus();
    if active || hovered {
        ui.painter().rect_filled(
            rect.shrink2(Vec2::new(1.0, 2.0)),
            CornerRadius::same(3),
            if active {
                theme::ACCENT_COPPER_SOFT
            } else {
                theme::BG_SURFACE_HOVER
            },
        );
    }
    let color = if active {
        theme::ACCENT_COPPER
    } else if hovered {
        Color32::WHITE
    } else {
        theme::TEXT_MUTED
    };
    let text = RichText::new(label).size(size).color(color);
    let text = if active {
        text.strong().variation(b"wght", 700.0)
    } else {
        text
    };
    let galley = egui::WidgetText::from(text).into_galley(
        ui,
        Some(egui::TextWrapMode::Truncate),
        (rect.width() - 2.).max(1.),
        FontId::proportional(size),
    );
    let response = if galley.elided {
        response.on_hover_text(label)
    } else {
        response
    };
    ui.painter()
        .galley(rect.center() - galley.size() * 0.5, galley, color);
    response
}

pub(super) fn empty_row(ui: &mut Ui, text: &str) {
    let (_, row) = ui.allocate_space(Vec2::new(ui.available_width(), ROW_HEIGHT));
    widgets::paint_label(
        ui.painter(),
        row.shrink2(Vec2::new(10.0, 0.0)),
        Align2::LEFT_CENTER,
        text,
        10.5,
        theme::TEXT_MUTED,
    );
}

pub(super) fn section_title(title: &str, count: usize) -> String {
    if count == 0 {
        title.to_owned()
    } else {
        format!("{title} ({count})")
    }
}

pub(super) fn list_row(ui: &mut Ui, id: egui::Id, label: &str, active: bool) -> Response {
    table_row(ui, id, label, None, active, false)
}

pub(super) fn row_rect(ui: &mut Ui) -> Rect {
    let (_, row) = ui.allocate_space(Vec2::new(ui.available_width(), ROW_HEIGHT));
    row.shrink2(Vec2::new(3.0, 0.0))
}

pub(super) fn paint_row(ui: &Ui, response: &Response, active: bool, idle: Color32) -> Color32 {
    let painter = ui.painter();
    let rect = response.rect;
    if active {
        painter.rect_filled(rect, CornerRadius::same(4), theme::ACCENT_COPPER_SOFT);
        let bar = rect
            .with_max_x(rect.left() + 2.5)
            .shrink2(Vec2::new(0.0, 2.0));
        painter.rect_filled(bar, CornerRadius::same(1), theme::ACCENT_COPPER);
        theme::ACCENT_COPPER_TEXT
    } else if response.hovered() || response.has_focus() {
        painter.rect_filled(rect, CornerRadius::same(4), theme::BG_SURFACE_HOVER);
        theme::TEXT_PRIMARY
    } else {
        idle
    }
}

pub(super) fn table_row(
    ui: &mut Ui,
    id: egui::Id,
    label: &str,
    value: Option<&str>,
    active: bool,
    undone: bool,
) -> Response {
    let rect = row_rect(ui);
    let response = ui.interact(rect, id, Sense::click());
    response.widget_info(|| {
        egui::WidgetInfo::selected(egui::Role::Button, ui.is_enabled(), active, label)
    });
    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let idle = if undone {
            Color32::from_gray(112)
        } else {
            theme::TEXT_PRIMARY
        };
        let color = paint_row(ui, &response, active, idle);
        let mut text_rect = rect.shrink2(Vec2::new(8.0, 0.0));
        if let Some(value) = value {
            let value_rect = painter.with_clip_rect(text_rect).text(
                text_rect.right_center(),
                Align2::RIGHT_CENTER,
                value,
                FontId::monospace(11.0),
                color,
            );
            text_rect.max.x = value_rect.left() - 8.0;
        }
        if widgets::paint_label(painter, text_rect, Align2::LEFT_CENTER, label, 11.0, color)
            && value.is_none()
        {
            return response.on_hover_text(label);
        }
    }
    response
}
