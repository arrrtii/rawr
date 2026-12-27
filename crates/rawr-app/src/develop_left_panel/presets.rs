use super::{
    DevelopLeftOutput, ROW_HEIGHT, ROW_HOVER, disclosure, empty_row, section_header, text_action,
};
use crate::develop_panel::{self, DevelopPanelState};
use crate::i18n::tr;
use crate::theme;
use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Margin, Rect, Response, RichText, Sense, Stroke,
    StrokeKind, Ui, Vec2,
};
use rawr_core::Preset;

pub(super) fn render_presets_section(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    out: &mut DevelopLeftOutput,
) {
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
