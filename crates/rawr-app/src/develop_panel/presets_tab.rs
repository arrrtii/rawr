//! Presets tab: save/import/delete presets, live Amount (`0%-200%`) scaling,
//! Adaptive Portrait retouch looks, and categorized hover-preview preset browser.

use super::state::{DevelopPanelOutput, DevelopPanelState};
use crate::i18n::tr;
use crate::theme;
use crate::widgets;
use egui::{Color32, CornerRadius, Stroke, Ui, Vec2};
use rawr_core::EditRecipe;

pub(super) fn validate_new_preset(name: &str, category: &str) -> Option<(String, String)> {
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

/// Renders the Preset Amount (`0%..=200%`) slider row.
/// Returns `(changed, committed)` so both the Left Develop sidebar and Right Presets tab stay in sync.
pub(crate) fn render_preset_amount_row(
    ui: &mut Ui,
    preset_amount: &mut f32,
    has_active_preset: bool,
) -> (bool, bool) {
    let mut changed = false;
    let mut committed = false;

    egui::Frame::new()
        .fill(theme::BG_SURFACE)
        .corner_radius(CornerRadius::same(5))
        .inner_margin(egui::Margin::symmetric(7, 5))
        .stroke(Stroke::new(
            1.0,
            if has_active_preset {
                theme::ACCENT_INDIGO.gamma_multiply(0.55)
            } else {
                theme::BORDER_HAIRLINE
            },
        ))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let label_resp = ui
                    .add(
                        egui::Label::new(
                            egui::RichText::new(tr("Amount")).size(11.0).strong().color(
                                if has_active_preset {
                                    theme::TEXT_PRIMARY
                                } else {
                                    theme::TEXT_MUTED
                                },
                            ),
                        )
                        .sense(egui::Sense::click()),
                    )
                    .on_hover_text(tr(
                        "Preset strength (0%-200%). Double-click to reset to 100%.",
                    ));

                let mut pct = (*preset_amount * 100.0).clamp(0.0, 200.0);
                ui.spacing_mut().slider_width = (ui.available_width() - 56.0).max(50.0);
                let resp = ui
                    .add(
                        egui::Slider::new(&mut pct, 0.0..=200.0)
                            .fixed_decimals(0)
                            .suffix("%"),
                    )
                    .on_hover_text(tr(
                        "Scale preset intensity (0%-200%). Double-click to reset to 100%.",
                    ));

                let reset = label_resp.double_clicked() || resp.double_clicked();
                if reset {
                    if (*preset_amount - 1.0).abs() > 1e-4 {
                        *preset_amount = 1.0;
                        changed = true;
                        committed = true;
                    }
                } else if resp.changed() {
                    *preset_amount = (pct / 100.0).clamp(0.0, 2.0);
                    changed = true;
                }

                if resp.drag_stopped()
                    || (resp.lost_focus() && ui.ctx().input(|i| i.key_pressed(egui::Key::Enter)))
                {
                    *preset_amount = (pct / 100.0).clamp(0.0, 2.0);
                    committed = true;
                }
            });
        });

    (changed, committed)
}

pub(super) fn render_presets_tab(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    out: &mut DevelopPanelOutput,
) {
    // Top action bar: + Save Preset..., Import..., Reset
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let save_open = state.show_save_preset_form;
        let save_toggle = egui::Button::new(
            egui::RichText::new(tr("+ Save Preset..."))
                .size(11.0)
                .color(if save_open {
                    Color32::WHITE
                } else {
                    theme::TEXT_PRIMARY
                }),
        )
        .small()
        .fill(if save_open {
            theme::ACCENT_INDIGO
        } else {
            theme::BG_SURFACE
        });
        if ui
            .add(save_toggle)
            .on_hover_text(tr(
                "Save current develop settings as a reusable user preset",
            ))
            .clicked()
        {
            state.show_save_preset_form = !state.show_save_preset_form;
            if state.new_preset_category.trim().is_empty() {
                state.new_preset_category = "User Presets".to_owned();
            }
        }

        ui.menu_button(tr("Import..."), |ui| {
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

        if ui
            .add_enabled(!recipe.is_neutral(), egui::Button::new(tr("Reset")).small())
            .on_hover_text(tr("Reset develop adjustments to neutral"))
            .clicked()
        {
            recipe.reset_adjustments();
            out.changed = true;
            out.committed = true;
        }
    });

    ui.add_space(5.0);
    let (amt_changed, amt_committed) = render_preset_amount_row(
        ui,
        &mut state.preset_amount,
        state.active_preset_id.is_some(),
    );
    out.preset_amount_changed |= amt_changed;
    out.preset_amount_committed |= amt_committed;

    // Inline Save Preset card
    if state.show_save_preset_form {
        ui.add_space(6.0);
        egui::Frame::new()
            .fill(theme::BG_SURFACE)
            .corner_radius(CornerRadius::same(6))
            .inner_margin(egui::Margin::same(8))
            .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO.gamma_multiply(0.65)))
            .show(ui, |ui| {
                ui.label(
                    egui::RichText::new(tr("SAVE USER PRESET"))
                        .size(10.0)
                        .strong()
                        .color(theme::TEXT_PRIMARY),
                );
                ui.add_space(4.0);

                ui.label(
                    egui::RichText::new(tr("Preset Name"))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                let name_resp = ui.add(
                    egui::TextEdit::singleline(&mut state.new_preset_name)
                        .hint_text(tr("e.g. Golden Hour Film"))
                        .desired_width(ui.available_width()),
                );

                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new(tr("Category"))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                let cat_resp = ui.add(
                    egui::TextEdit::singleline(&mut state.new_preset_category)
                        .hint_text(tr("User Presets"))
                        .desired_width(ui.available_width()),
                );

                let enter_pressed = (name_resp.lost_focus() || cat_resp.lost_focus())
                    && ui.ctx().input(|i| i.key_pressed(egui::Key::Enter));
                let can_save = !state.new_preset_name.trim().is_empty();

                ui.add_space(6.0);
                let mut do_save = false;
                ui.horizontal(|ui| {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let save_btn =
                            egui::Button::new(egui::RichText::new(tr("Save")).size(11.0).color(
                                if can_save {
                                    Color32::WHITE
                                } else {
                                    theme::TEXT_MUTED
                                },
                            ))
                            .small()
                            .fill(if can_save {
                                theme::ACCENT_INDIGO
                            } else {
                                theme::BG_CONTROL
                            });
                        if ui.add_enabled(can_save, save_btn).clicked() {
                            do_save = true;
                        }
                        if ui.add(egui::Button::new(tr("Cancel")).small()).clicked() {
                            state.new_preset_name.clear();
                            state.show_save_preset_form = false;
                        }
                    });
                });

                if (do_save || enter_pressed)
                    && let Some((name, category)) =
                        validate_new_preset(&state.new_preset_name, &state.new_preset_category)
                {
                    out.save_user_preset = Some((name, category));
                    state.new_preset_name.clear();
                    state.new_preset_category = "User Presets".to_owned();
                    state.show_save_preset_form = false;
                }
            });
    }

    ui.add_space(4.0);
    ui.label(
        egui::RichText::new(tr("Hover to preview | Click to apply"))
            .size(10.5)
            .color(theme::TEXT_MUTED),
    );

    // Adaptive: Portrait AI Retouch Presets (Right Presets tab parity)
    egui::CollapsingHeader::new(
        egui::RichText::new(tr("Adaptive: Portrait"))
            .size(11.0)
            .strong()
            .color(theme::TEXT_PRIMARY),
    )
    .id_salt("rawr_right_presets_adaptive_portrait")
    .default_open(false)
    .show_unindented(ui, |ui| {
        let ai_busy = state.ai_busy_label.is_some();
        ui.add_enabled_ui(!ai_busy, |ui| {
            for retouch in rawr_core::builtin_auto_retouch_presets() {
                if ui
                    .add(
                        egui::Button::new(
                            egui::RichText::new(tr(retouch.name))
                                .size(11.5)
                                .color(theme::TEXT_PRIMARY),
                        )
                        .min_size(Vec2::new(ui.available_width(), 24.0))
                        .fill(theme::BG_SURFACE),
                    )
                    .on_hover_text(format!("{}\n{}", tr(retouch.name), tr(retouch.description)))
                    .clicked()
                {
                    out.apply_auto_retouch = Some(retouch.id.to_owned());
                }
            }
            for up in &state.user_adaptive_presets {
                ui.horizontal(|ui| {
                    let delete_w = 24.0;
                    let btn_w = (ui.available_width() - delete_w - 4.0).max(80.0);
                    if ui
                        .add_sized(
                            [btn_w, 24.0],
                            egui::Button::new(
                                egui::RichText::new(&up.name)
                                    .size(11.5)
                                    .color(theme::TEXT_PRIMARY),
                            )
                            .fill(theme::BG_SURFACE),
                        )
                        .on_hover_text(tr_format!(
                            "Apply custom adaptive preset ({0} semantic mask layers)",
                            up.layers.len()
                        ))
                        .clicked()
                    {
                        out.apply_user_adaptive_preset = Some(up.id.clone());
                    }
                    if ui
                        .add_sized([delete_w, 24.0], egui::Button::new("x").small())
                        .on_hover_text(tr_format!("Delete \"{0}\"", up.name))
                        .clicked()
                    {
                        out.delete_user_adaptive_preset = Some(up.id.clone());
                    }
                });
            }
        });
    });

    // Collect distinct categories in deterministic insertion order
    let mut categories: Vec<String> = Vec::new();
    for preset in &state.presets {
        if !categories.iter().any(|c| c == &preset.category) {
            categories.push(preset.category.clone());
        }
    }

    for category in categories {
        widgets::section_header(ui, &category);
        for preset in &state.presets {
            if preset.category != category {
                continue;
            }
            ui.push_id(&preset.id, |ui| {
                let is_active = state.active_preset_id.as_deref() == Some(preset.id.as_str());
                let active_fill = if is_active {
                    theme::ACCENT_INDIGO.gamma_multiply(0.18)
                } else {
                    theme::BG_SURFACE
                };
                if preset.built_in {
                    let mut btn = egui::Button::new(
                        egui::RichText::new(&preset.name)
                            .size(12.0)
                            .color(theme::TEXT_PRIMARY),
                    )
                    .min_size(Vec2::new(ui.available_width(), 26.0))
                    .fill(active_fill);
                    if is_active {
                        btn = btn.stroke(Stroke::new(1.0, theme::ACCENT_INDIGO));
                    }
                    let resp = ui.add(btn);
                    if resp.hovered() {
                        state.hover_preview_preset = Some(preset.clone());
                    }
                    if resp.clicked() {
                        out.apply_preset = Some(preset.clone());
                    }
                } else {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        let delete_w = 24.0;
                        let btn_w = (ui.available_width() - delete_w - 4.0).max(80.0);
                        let mut btn = egui::Button::new(
                            egui::RichText::new(&preset.name)
                                .size(12.0)
                                .color(theme::TEXT_PRIMARY),
                        )
                        .min_size(Vec2::new(btn_w, 26.0))
                        .fill(active_fill);
                        if is_active {
                            btn = btn.stroke(Stroke::new(1.0, theme::ACCENT_INDIGO));
                        }
                        let resp = ui.add_sized([btn_w, 26.0], btn);
                        if resp.hovered() {
                            state.hover_preview_preset = Some(preset.clone());
                        }
                        if resp.clicked() {
                            out.apply_preset = Some(preset.clone());
                        }

                        let del_btn = egui::Button::new(
                            egui::RichText::new("x").size(12.0).color(theme::TEXT_MUTED),
                        )
                        .fill(theme::BG_SURFACE);
                        if ui
                            .add_sized([delete_w, 26.0], del_btn)
                            .on_hover_text(tr_format!("Delete preset \"{0}\"", preset.name))
                            .clicked()
                        {
                            out.delete_user_preset = Some(preset.id.clone());
                        }
                    });
                }
            });
        }
    }
}
