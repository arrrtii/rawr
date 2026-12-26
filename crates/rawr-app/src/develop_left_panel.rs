//! Studio Left Develop Sidebar:
//! - Navigator (zoom preset strip + interactive preview box with viewport indicator)
//! - Presets (grouped collapsible categories, 0%-200% Amount slider, live hover preview, inline save & `.xmp` / `.lrtemplate` / pack import)
//! - Snapshots (inline create + 1-click restore)
//! - History (newest-first visual clickable history with current highlight & undone dimming)
//! - Virtual Copies (Master + variants + create)
//! - Pinned bottom footer (`Copy...` & `Paste`)

use crate::develop_panel::{self, DevelopPanelState};
use crate::i18n::tr;
use crate::{theme, widgets};
use egui::collapsing_header::CollapsingState;
use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Margin, Pos2, Rect, Response, RichText,
    ScrollArea, Sense, Stroke, StrokeKind, TextureHandle, Ui, Vec2,
};
use rawr_core::{EditRecipe, Preset, SidecarDocument};

const UV_FULL: Rect = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0));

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
        .frame(
            egui::Frame::new()
                .fill(theme::BG_PANEL)
                .inner_margin(Margin::ZERO)
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
        )
        .show(ui, |ui| {
            render_footer(ui, has_clipboard, &mut out);
            ScrollArea::vertical()
                .id_salt("rawr_dev_left_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 0.0;
                    render_navigator_section(
                        ui,
                        active_thumb,
                        canvas_zoom,
                        canvas_pan_norm,
                        &mut out,
                    );
                    render_presets_section(ui, state, &mut out);
                    render_snapshots_section(ui, state, sidecar, &mut out);
                    render_history_section(ui, history_labels, history_cursor, &mut out);
                    render_virtual_copies_section(ui, sidecar, &mut out);
                });
        });

    out
}

const ROW_HEIGHT: f32 = 19.0;
const ROW_HOVER: Color32 = Color32::from_gray(56);
const HAIRLINE: Stroke = Stroke {
    width: 1.0,
    color: theme::BORDER_HAIRLINE,
};

fn render_footer(ui: &mut Ui, has_clipboard: bool, out: &mut DevelopLeftOutput) {
    egui::Panel::bottom("rawr_dev_left_footer")
        .exact_size(34.0)
        .show_separator_line(false)
        .frame(
            egui::Frame::new()
                .fill(theme::BG_SECTION_HEADER)
                .inner_margin(Margin::symmetric(8, 5)),
        )
        .show(ui, |ui| {
            let rect = ui.max_rect().expand2(Vec2::new(8.0, 5.0));
            ui.painter()
                .hline(rect.x_range(), rect.top() + 0.5, HAIRLINE);
            ui.horizontal(|ui| {
                let width = (ui.available_width() - ui.spacing().item_spacing.x) * 0.5;
                let button = |label, enabled| {
                    let color = if enabled {
                        theme::TEXT_PRIMARY
                    } else {
                        theme::TEXT_MUTED
                    };
                    egui::Button::new(RichText::new(label).size(11.5).color(color))
                        .min_size(Vec2::new(width, 24.0))
                        .fill(theme::BG_CONTROL)
                        .corner_radius(CornerRadius::same(2))
                        .stroke(HAIRLINE)
                };
                out.open_copy_settings = ui
                    .add(button(tr("Copy..."), true))
                    .on_hover_text(tr("Copy Develop Settings... (Ctrl+Shift+C)"))
                    .clicked();
                out.paste_settings = ui
                    .add_enabled(has_clipboard, button(tr("Paste"), has_clipboard))
                    .on_hover_text(tr("Paste Develop Settings (Ctrl+Shift+V)"))
                    .clicked();
            });
        });
}

/// Reserve non-overlapping hit targets for header actions, even when the body is closed.
fn section_header<const N: usize>(
    ui: &mut Ui,
    salt: &str,
    title: &str,
    default_open: bool,
) -> (CollapsingState, [Rect; N]) {
    const ACTION_WIDTH: f32 = 25.0;
    let (_, bar) = ui.allocate_space(Vec2::new(ui.available_width(), 24.0));
    let painter = ui.painter();
    painter.rect_filled(bar, CornerRadius::ZERO, theme::BG_SECTION_HEADER);
    painter.hline(bar.x_range(), bar.top() + 0.5, HAIRLINE);
    painter.hline(
        bar.x_range(),
        bar.top() + 1.5,
        Stroke::new(1.0, theme::BORDER_SUBTLE.gamma_multiply(0.45)),
    );
    painter.hline(bar.x_range(), bar.bottom() - 0.5, HAIRLINE);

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
    (state, actions)
}

fn disclosure(
    ui: &Ui,
    id: egui::Id,
    rect: Rect,
    title: &str,
    default_open: bool,
    size: f32,
) -> CollapsingState {
    let mut state = CollapsingState::load_with_default_open(ui.ctx(), id, default_open);
    let response = ui.interact(rect, id, Sense::click());
    if response.clicked() {
        state.toggle(ui);
    }
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), title));
    let painter = ui.painter().with_clip_rect(rect);
    widgets::paint_disclosure_triangle(
        &painter,
        rect.left_center() + Vec2::new(11.0, 0.0),
        7.0,
        state.is_open(),
        if response.hovered() || response.has_focus() {
            Color32::WHITE
        } else {
            theme::TEXT_MUTED
        },
    );
    if widgets::paint_label(
        &painter,
        rect.with_min_x(rect.left() + 21.),
        Align2::LEFT_CENTER,
        title,
        size,
        theme::TEXT_PRIMARY,
    ) {
        response.on_hover_text(title);
    }
    state
}

fn text_action(
    ui: &Ui,
    id: egui::Id,
    rect: Rect,
    label: &str,
    size: f32,
    active: bool,
) -> Response {
    let response = ui.interact(rect, id.with(label), Sense::click());
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), label));
    let hovered = response.hovered() || response.has_focus();
    if hovered {
        ui.painter()
            .rect_filled(rect.shrink(2.0), CornerRadius::same(2), ROW_HOVER);
    }
    let color = if active || hovered {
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

fn render_navigator_section(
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
        let (preview_rect, response) = ui.allocate_exact_size(
            Vec2::new(ui.available_width(), 148.0),
            Sense::click_and_drag(),
        );
        let painter = ui.painter().with_clip_rect(preview_rect);
        painter.rect_filled(preview_rect, CornerRadius::ZERO, theme::BG_DEEP);
        let target_rect = if let Some(handle) = active_thumb {
            let img_rect = aspect_fit_rect(preview_rect, handle.resolution_vec2());
            painter.image(handle.id(), img_rect, UV_FULL, Color32::WHITE);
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
                CornerRadius::ZERO,
                Stroke::new(1.0, Color32::from_black_alpha(150)),
                StrokeKind::Outside,
            );
            painter.rect_stroke(
                vp_rect,
                CornerRadius::ZERO,
                Stroke::new(1.0, Color32::WHITE),
                StrokeKind::Inside,
            );
        }

        // Click or drag to pan viewport to normalized [0..1, 0..1] target
        if (response.clicked() || response.dragged())
            && let Some(pos) = response.interact_pointer_pos()
        {
            let nx = ((pos.x - target_rect.left()) / target_rect.width().max(1.0)).clamp(0.0, 1.0);
            let ny = ((pos.y - target_rect.top()) / target_rect.height().max(1.0)).clamp(0.0, 1.0);
            out.pan_to_normalized = Some(Vec2::new(nx, ny));
        }
    });
}

fn render_presets_section(ui: &mut Ui, state: &mut DevelopPanelState, out: &mut DevelopLeftOutput) {
    let (mut section, [add, import]) =
        section_header(ui, "rawr_dev_left_presets", tr("Presets"), true);
    if text_action(
        ui,
        section.id(),
        add,
        "+",
        15.0,
        state.show_save_preset_form && section.is_open(),
    )
    .on_hover_text(tr("Save current develop settings as a reusable preset"))
    .clicked()
    {
        state.show_save_preset_form = !section.is_open() || !state.show_save_preset_form;
        section.set_open(true);
        if state.new_preset_category.trim().is_empty() {
            state.new_preset_category = "User Presets".to_owned();
        }
    }
    let import = text_action(ui, section.id(), import, "...", 12.0, false)
        .on_hover_text(tr("Import presets"));
    egui::Popup::menu(&import).show(|ui| {
        if ui
            .button(tr("Import Preset File(s) (.xmp, .lrtemplate)..."))
            .clicked()
        {
            out.import_xmp_preset = true;
            ui.close();
        }
        if ui.button(tr("Import Preset Folder / Pack...")).clicked() {
            out.import_preset_folder = true;
            ui.close();
        }
    });

    section.show_body_unindented(ui, |ui| {
        if state.active_preset_id.is_some() {
            let (changed, committed) =
                develop_panel::render_preset_amount_row(ui, &mut state.preset_amount, true);
            out.preset_amount_changed = changed;
            out.preset_amount_committed = committed;
        }
        if state.show_save_preset_form {
            render_save_form(ui, state, out);
        }
        if state.presets.is_empty() {
            empty_row(ui, tr("No presets available."));
            return;
        }

        // "Adaptive: Portrait" AI retouch presets (auto-masks skin, eyes, teeth, etc.)
        {
            let adapt_id =
                ui.make_persistent_id(("rawr_dev_left_preset_cat", "Adaptive: Portrait"));
            let (_, rect) = ui.allocate_space(Vec2::new(ui.available_width(), ROW_HEIGHT));
            let mut group = disclosure(ui, adapt_id, rect, tr("Adaptive: Portrait"), false, 11.0);
            group.show_body_unindented(ui, |ui| {
                let busy = state.ai_busy_label.is_some();
                ui.add_enabled_ui(!busy, |ui| {
                    for retouch in rawr_core::builtin_auto_retouch_presets() {
                        let response = adaptive_retouch_row(ui, &retouch);
                        if response.clicked() {
                            out.apply_auto_retouch = Some(retouch.id.to_owned());
                        }
                    }
                    for up in &state.user_adaptive_presets {
                        let id = ui.make_persistent_id(("left_user_adaptive_item", &up.id));
                        let (_, row) =
                            ui.allocate_space(Vec2::new(ui.available_width(), ROW_HEIGHT));
                        let mut apply = row;
                        apply.max.x -= 25.0;
                        let delete = Rect::from_min_max(apply.right_top(), row.max);
                        if text_action(ui, id, delete, "x", 11.0, false)
                            .on_hover_text(tr_format!("Delete adaptive preset \"{0}\"", up.name))
                            .clicked()
                        {
                            out.delete_user_adaptive_preset = Some(up.id.clone());
                        }
                        let response = ui.interact(apply, id, Sense::click());
                        if ui.is_rect_visible(apply) {
                            let painter = ui.painter().with_clip_rect(apply);
                            let highlighted = response.hovered() || response.has_focus();
                            let color = if highlighted {
                                Color32::WHITE
                            } else {
                                theme::TEXT_MUTED
                            };
                            if highlighted {
                                painter.rect_filled(apply, CornerRadius::ZERO, ROW_HOVER);
                            }
                            let center = apply.left_center() + Vec2::new(26.0, 0.0);
                            painter.circle_stroke(
                                center,
                                4.0,
                                Stroke::new(1.0, theme::ACCENT_INDIGO),
                            );
                            painter.text(
                                apply.left_center() + Vec2::new(36.0, 0.0),
                                Align2::LEFT_CENTER,
                                &up.name,
                                FontId::proportional(11.0),
                                color,
                            );
                        }
                        if response
                            .on_hover_text(tr_format!(
                                "{0} ({1} semantic mask layers)",
                                up.name,
                                up.layers.len()
                            ))
                            .clicked()
                        {
                            out.apply_user_adaptive_preset = Some(up.id.clone());
                        }
                    }
                });
            });
        }

        // Retain catalog order, including for non-contiguous imported categories.
        let mut categories = Vec::new();
        for preset in &state.presets {
            let category = preset.category.as_str();
            if !categories.contains(&category) {
                categories.push(category);
            }
        }
        for category in categories {
            let id = ui.make_persistent_id(("rawr_dev_left_preset_cat", category));
            let (_, rect) = ui.allocate_space(Vec2::new(ui.available_width(), ROW_HEIGHT));
            let mut group = disclosure(ui, id, rect, category, true, 11.0);
            group.show_body_unindented(ui, |ui| {
                for preset in state.presets.iter().filter(|p| p.category == category) {
                    let active = state.active_preset_id.as_deref() == Some(preset.id.as_str());
                    let response = preset_row(ui, preset, active, out);
                    if response.hovered() {
                        state.hover_preview_preset = Some(preset.clone());
                    }
                    if response.clicked() {
                        out.apply_preset = Some(preset.clone());
                    }
                }
            });
        }
    });
}

fn render_save_form(ui: &mut Ui, state: &mut DevelopPanelState, out: &mut DevelopLeftOutput) {
    egui::Frame::new()
        .fill(theme::BG_SECTION_HEADER)
        .inner_margin(Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 4.0;
            ui.label(
                RichText::new(tr("New Preset"))
                    .size(11.0)
                    .color(theme::TEXT_PRIMARY),
            );
            let name = ui.add(
                egui::TextEdit::singleline(&mut state.new_preset_name)
                    .hint_text(tr("Preset name..."))
                    .desired_width(ui.available_width()),
            );
            let category = ui.add(
                egui::TextEdit::singleline(&mut state.new_preset_category)
                    .hint_text(tr("User Presets"))
                    .desired_width(ui.available_width()),
            );
            let enter = (name.lost_focus() || category.lost_focus())
                && ui.ctx().input(|i| i.key_pressed(egui::Key::Enter));
            let can_save = !state.new_preset_name.trim().is_empty();
            ui.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                    let save = ui
                        .add_enabled(can_save, egui::Button::new(tr("Save")).small())
                        .clicked();
                    if ui.small_button(tr("Cancel")).clicked() {
                        state.new_preset_name.clear();
                        state.show_save_preset_form = false;
                    } else if (save || enter)
                        && let Some(inputs) = validate_preset_inputs(
                            &state.new_preset_name,
                            &state.new_preset_category,
                        )
                    {
                        out.save_user_preset = Some(inputs);
                        state.new_preset_name.clear();
                        state.new_preset_category = "User Presets".to_owned();
                        state.show_save_preset_form = false;
                    }
                });
            });
        });
}

fn preset_row(ui: &mut Ui, preset: &Preset, active: bool, out: &mut DevelopLeftOutput) -> Response {
    let id = ui.make_persistent_id(("left_preset_item", &preset.id));
    let (_, row) = ui.allocate_space(Vec2::new(ui.available_width(), ROW_HEIGHT));
    let mut apply = row;
    if !preset.built_in {
        apply.max.x -= 25.0;
        let delete = Rect::from_min_max(apply.right_top(), row.max);
        if text_action(ui, id, delete, "x", 11.0, false)
            .on_hover_text(tr_format!("Delete preset \"{0}\"", preset.name))
            .clicked()
        {
            out.delete_user_preset = Some(preset.id.clone());
        }
    }
    let response = ui.interact(apply, id, Sense::click());
    response.widget_info(|| {
        egui::WidgetInfo::selected(egui::Role::Button, ui.is_enabled(), active, &preset.name)
    });
    if ui.is_rect_visible(apply) {
        let painter = ui.painter().with_clip_rect(apply);
        let highlighted = response.hovered() || response.has_focus() || active;
        let color = if highlighted {
            Color32::WHITE
        } else {
            theme::TEXT_MUTED
        };
        if highlighted {
            painter.rect_filled(apply, CornerRadius::ZERO, ROW_HOVER);
        }
        // A small outlined page with two inset lines, one tree level below the category.
        let page = Rect::from_min_size(
            apply.left_center() + Vec2::new(21.0, -4.0),
            Vec2::new(10.0, 8.0),
        );
        let ink = Stroke::new(1.0, color);
        painter.rect_stroke(page, CornerRadius::ZERO, ink, StrokeKind::Inside);
        painter.hline(
            page.left() + 2.0..=page.right() - 2.0,
            page.top() + 2.5,
            ink,
        );
        painter.hline(
            page.left() + 2.0..=page.right() - 4.0,
            page.top() + 5.0,
            ink,
        );
        let label = painter.text(
            apply.left_center() + Vec2::new(36.0, 0.0),
            Align2::LEFT_CENTER,
            &preset.name,
            FontId::proportional(11.0),
            color,
        );
        if label.right() > apply.right() {
            return response.on_hover_text(&preset.name);
        }
    }
    response
}

fn adaptive_retouch_row(ui: &mut Ui, preset: &rawr_core::AutoRetouchPreset) -> Response {
    let name = tr(preset.name);
    let id = ui.make_persistent_id(("left_adaptive_retouch_item", preset.id));
    let (_, row) = ui.allocate_space(Vec2::new(ui.available_width(), ROW_HEIGHT));
    let response = ui.interact(row, id, Sense::click());
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), name));
    if ui.is_rect_visible(row) {
        let painter = ui.painter().with_clip_rect(row);
        let highlighted = response.hovered() || response.has_focus();
        let color = if highlighted {
            Color32::WHITE
        } else {
            theme::TEXT_MUTED
        };
        if highlighted {
            painter.rect_filled(row, CornerRadius::ZERO, ROW_HOVER);
        }
        // Small circular mask glyph distinguishing AI Adaptive Portrait presets from global looks.
        let center = row.left_center() + Vec2::new(26.0, 0.0);
        painter.circle_stroke(center, 4.0, Stroke::new(1.0, theme::ACCENT_INDIGO));
        painter.circle_filled(center, 1.8, color);
        painter.text(
            row.left_center() + Vec2::new(36.0, 0.0),
            Align2::LEFT_CENTER,
            name,
            FontId::proportional(11.0),
            color,
        );
    }
    response.on_hover_text(format!("{}\n{}", name, tr(preset.description)))
}

fn empty_row(ui: &mut Ui, text: &str) {
    let (_, row) = ui.allocate_space(Vec2::new(ui.available_width(), ROW_HEIGHT));
    ui.painter().text(
        row.left_center() + Vec2::new(10.0, 0.0),
        Align2::LEFT_CENTER,
        text,
        FontId::proportional(10.5),
        theme::TEXT_MUTED,
    );
}

fn section_title(title: &str, count: usize) -> String {
    if count == 0 {
        title.to_owned()
    } else {
        format!("{title} ({count})")
    }
}

fn render_snapshots_section(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    sidecar: &SidecarDocument,
    out: &mut DevelopLeftOutput,
) {
    let snapshots = sidecar.active_snapshots();
    let (mut section, [add]) = section_header(
        ui,
        "rawr_dev_left_snapshots",
        &section_title(tr("Snapshots"), snapshots.len()),
        !snapshots.is_empty(),
    );
    let create = text_action(ui, section.id(), add, "+", 15.0, false)
        .on_hover_text(tr("Create a named snapshot of current develop settings"))
        .clicked();
    if create {
        section.set_open(true);
    }
    let mut enter = false;
    section.show_body_unindented(ui, |ui| {
        egui::Frame::new()
            .inner_margin(Margin::symmetric(8, 4))
            .show(ui, |ui| {
                let name = ui.add(
                    egui::TextEdit::singleline(&mut state.new_snapshot_name)
                        .hint_text(tr("Snapshot name..."))
                        .desired_width(ui.available_width()),
                );
                enter = name.lost_focus() && ui.ctx().input(|i| i.key_pressed(egui::Key::Enter));
            });
        if snapshots.is_empty() {
            empty_row(ui, tr("No snapshots yet."));
        }
        for snap in snapshots.iter().rev() {
            let id = ui.make_persistent_id(("left_snapshot", &snap.id));
            if list_row(ui, id, &snap.name, false)
                .on_hover_text(tr_format!("Click to restore snapshot \"{0}\"", snap.name))
                .clicked()
            {
                out.restore_recipe = Some(snap.recipe.clone());
            }
        }
    });
    if create || enter {
        let trimmed = state.new_snapshot_name.trim();
        out.create_snapshot_name = Some(if trimmed.is_empty() {
            tr_format!("Snapshot {0}", snapshots.len() + 1)
        } else {
            trimmed.to_owned()
        });
        state.new_snapshot_name.clear();
    }
}

fn render_history_section(
    ui: &mut Ui,
    history_labels: &[String],
    history_cursor: usize,
    out: &mut DevelopLeftOutput,
) {
    let (mut section, []) = section_header(
        ui,
        "rawr_dev_left_history",
        &section_title(tr("History"), history_labels.len()),
        true,
    );
    section.show_body_unindented(ui, |ui| {
        if history_labels.is_empty() {
            empty_row(ui, tr("No edit history yet."));
        }
        for (idx, label) in history_labels.iter().enumerate().rev() {
            let is_current = idx == history_cursor;
            let is_undone = idx > history_cursor;
            let id = ui.make_persistent_id(("left_history", idx));
            let (action, value) = split_history_label(label);
            let response = table_row(ui, id, action, value, is_current, is_undone);
            if response.clicked() && !is_current {
                out.jump_to_history = Some(idx);
            }
            response.on_hover_ui(|ui| {
                ui.label(if is_current {
                    tr_format!("{0} (current)", label)
                } else if is_undone {
                    tr_format!("Redo to: {0}", label)
                } else {
                    tr_format!("Jump to: {0}", label)
                });
            });
        }
    });
}

fn split_history_label(label: &str) -> (&str, Option<&str>) {
    if let Some((action, token)) = label.trim_end().rsplit_once(char::is_whitespace)
        && !action.trim().is_empty()
        && token
            .strip_suffix('%')
            .unwrap_or(token)
            .parse::<f64>()
            .is_ok_and(f64::is_finite)
    {
        (action.trim_end(), Some(token))
    } else {
        (label, None)
    }
}

fn list_row(ui: &mut Ui, id: egui::Id, label: &str, active: bool) -> Response {
    table_row(ui, id, label, None, active, false)
}

fn table_row(
    ui: &mut Ui,
    id: egui::Id,
    label: &str,
    value: Option<&str>,
    active: bool,
    undone: bool,
) -> Response {
    let (_, rect) = ui.allocate_space(Vec2::new(ui.available_width(), ROW_HEIGHT));
    let response = ui.interact(rect, id, Sense::click());
    response.widget_info(|| {
        egui::WidgetInfo::selected(egui::Role::Button, ui.is_enabled(), active, label)
    });
    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let fill = if active {
            theme::BG_SELECTED_ROW
        } else if response.hovered() || response.has_focus() {
            ROW_HOVER
        } else {
            theme::BG_PANEL
        };
        let color = if active {
            theme::TEXT_ON_SELECTED
        } else if undone {
            Color32::from_gray(112)
        } else {
            theme::TEXT_PRIMARY
        };
        painter.rect_filled(rect, CornerRadius::ZERO, fill);
        if !active {
            painter.hline(
                rect.x_range(),
                rect.bottom() - 0.5,
                Stroke::new(1.0, Color32::from_gray(50)),
            );
        }
        let mut text_rect = rect.shrink2(Vec2::new(10.0, 0.0));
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
        painter.with_clip_rect(text_rect).text(
            text_rect.left_center(),
            Align2::LEFT_CENTER,
            label,
            FontId::proportional(11.0),
            color,
        );
    }
    response
}

fn render_virtual_copies_section(
    ui: &mut Ui,
    sidecar: &SidecarDocument,
    out: &mut DevelopLeftOutput,
) {
    let copies = &sidecar.virtual_copies;
    let (mut section, [add]) = section_header(
        ui,
        "rawr_dev_left_virtual_copies",
        &section_title(tr("Virtual Copies"), copies.len()),
        !copies.is_empty(),
    );
    if text_action(ui, section.id(), add, "+", 15.0, false)
        .on_hover_text(tr(
            "Create a new virtual copy sharing this RAW file (Ctrl+')",
        ))
        .clicked()
    {
        out.create_virtual_copy = true;
        section.set_open(true);
    }
    section.show_body_unindented(ui, |ui| {
        let master_active = sidecar.active_copy_id.is_none();
        let master_id = ui.make_persistent_id("left_master");
        if list_row(ui, master_id, tr("Master (Original)"), master_active).clicked()
            && !master_active
        {
            out.switch_virtual_copy = Some(None);
        }
        for copy in copies {
            let active = sidecar.active_copy_id.as_deref() == Some(copy.id.as_str());
            let id = ui.make_persistent_id(("left_copy", &copy.id));
            if list_row(ui, id, &copy.name, active).clicked() && !active {
                out.switch_virtual_copy = Some(Some(copy.id.clone()));
            }
        }
    });
}

fn validate_preset_inputs(name: &str, category: &str) -> Option<(String, String)> {
    let trimmed_name = name.trim();
    if trimmed_name.is_empty() {
        return None;
    }
    let trimmed_cat = category.trim();
    let final_cat = if trimmed_cat.is_empty() {
        "User Presets".to_owned()
    } else {
        trimmed_cat.to_owned()
    };
    Some((trimmed_name.to_owned(), final_cat))
}

fn aspect_fit_rect(bounds: Rect, content_size: Vec2) -> Rect {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_values_keep_their_sign_and_precision() {
        assert_eq!(
            split_history_label("Exposure +0.20"),
            ("Exposure", Some("+0.20"))
        );
        assert_eq!(
            split_history_label("Tone Curve  -15"),
            ("Tone Curve", Some("-15"))
        );
        assert_eq!(
            split_history_label("Preset Amount 125%"),
            ("Preset Amount", Some("125%"))
        );
        for label in ["Initial Open", "Rotate 90 deg", "B&W", "1:1", "Preset NaN"] {
            assert_eq!(split_history_label(label), (label, None));
        }
    }

    #[test]
    fn sidebar_header_actions_and_history_are_independent() {
        let ctx = egui::Context::default();
        theme::apply_darkroom_theme(&ctx);
        let mut state = DevelopPanelState::default();
        state.presets.clear();
        let sidecar = SidecarDocument::default();
        let labels = [
            "Import".to_owned(),
            "Exposure +0.20".to_owned(),
            "Contrast -15".to_owned(),
        ];
        let mut frame = |click: Option<Pos2>| {
            let mut input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 700.0))),
                ..Default::default()
            };
            if let Some(pos) = click {
                input.events.push(egui::Event::PointerMoved(pos));
                for pressed in [true, false] {
                    input.events.push(egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    });
                }
            }
            let mut actions = DevelopLeftOutput::default();
            let mut output = ctx.run_ui(input, |ui| {
                actions = render_develop_left_panel(
                    ui,
                    &mut state,
                    &sidecar,
                    &labels,
                    1,
                    None,
                    1.0,
                    Vec2::ZERO,
                    false,
                );
            });
            output.textures_delta.clear();
            (output, actions)
        };
        let (output, _) = frame(None);
        let center = |label: &str| {
            output
                .shapes
                .iter()
                .find_map(|s| match &s.shape {
                    egui::Shape::Text(t) if t.galley.text() == label => {
                        Some(t.pos + t.galley.size() * 0.5)
                    }
                    _ => None,
                })
                .unwrap_or_else(|| panic!("missing {label}"))
        };
        assert_eq!(center("Presets").y - center("Navigator").y, 24.0 + 148.0);
        assert_eq!(center("Exposure").y - center("Contrast").y, ROW_HEIGHT);
        assert!(center("+0.20").x > center("Exposure").x);
        assert_eq!(
            frame(Some(center("FILL"))).1.set_zoom,
            Some(NavigatorZoom::Fill)
        );
        assert_eq!(frame(Some(center("-15"))).1.jump_to_history, Some(2));
        assert_eq!(frame(Some(center("Exposure"))).1.jump_to_history, None);
        assert_eq!(frame(Some(center("Import"))).1.jump_to_history, Some(0));
        assert!(!frame(Some(center("Paste"))).1.paste_settings);
        assert!(frame(Some(center("Copy..."))).1.open_copy_settings);
    }

    #[test]
    fn develop_left_panel_renders_cleanly_headless() {
        let ctx = egui::Context::default();
        theme::apply_darkroom_theme(&ctx);

        let mut state = DevelopPanelState::default();
        state.show_save_preset_form = true;

        let mut sidecar = SidecarDocument::default();
        sidecar.add_snapshot("Initial Look", 1_700_000_000);
        sidecar.create_virtual_copy("B&W Copy");

        let history_labels = vec![
            "Import".to_owned(),
            "Exposure +0.45".to_owned(),
            "Contrast +26".to_owned(),
            "Vignette -18".to_owned(),
        ];

        let raw_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0))),
            ..Default::default()
        };

        let mut output = ctx.run_ui(raw_input, |ui| {
            let panel_out = render_develop_left_panel(
                ui,
                &mut state,
                &sidecar,
                &history_labels,
                2,
                None,
                2.0,
                Vec2::new(0.1, -0.1),
                true,
            );
            assert!(panel_out.set_zoom.is_none());
            assert!(panel_out.jump_to_history.is_none());
            assert!(!panel_out.open_copy_settings);
            assert!(!panel_out.paste_settings);
        });

        assert!(!output.shapes.is_empty());
        output.textures_delta.clear();
    }

    #[test]
    fn aspect_fit_preserves_ratio_and_fits_bounds() {
        let bounds = Rect::from_min_size(Pos2::ZERO, Vec2::new(200.0, 140.0));
        let fitted = aspect_fit_rect(bounds, Vec2::new(6000.0, 4000.0));
        assert!((fitted.width() - 200.0).abs() < 1e-3);
        assert!((fitted.height() - 133.3333).abs() < 1e-2);
        assert!(bounds.contains_rect(fitted.shrink(0.01)));
    }
}
