//! AI mask generation controls (Subject/Sky/Background, MobileSAM Object Select,
//! Landscape, People parts & per-person chips), stale mask banner, and Adaptive Portrait retouch.

use super::MAX_LOCAL_MASKS;
use super::sections::draw_inline_pill;
use super::state::{ActiveCanvasTool, DevelopPanelOutput, DevelopPanelState};
use crate::i18n::tr;
use crate::theme;
use egui::{Color32, CornerRadius, Stroke, Ui, Vec2};
use rawr_ai::{AiExecutionProvider, AiMaskTarget, PeopleMaskPart};
use rawr_core::EditRecipe;

pub(super) fn render_ai_masks_section(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &EditRecipe,
    active_tool: &mut ActiveCanvasTool,
    out: &mut DevelopPanelOutput,
) {
    // AI Masks (Local)
    ui.spacing_mut().item_spacing.y = 3.0;
    let at_limit = recipe.masks.len() >= MAX_LOCAL_MASKS;
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(tr("AI MASKS (LOCAL)"))
                .size(10.5)
                .strong()
                .color(theme::TEXT_MUTED),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            draw_inline_pill(
                ui,
                AiExecutionProvider::recommended_for_host().label(),
                theme::ACCENT_INDIGO.gamma_multiply(0.28),
                Color32::from_rgb(199, 210, 254),
            );
        });
    });
    let ai_busy = state.ai_busy_label.is_some();
    ui.add_enabled_ui(!at_limit && !ai_busy, |ui| {
        ui.spacing_mut().item_spacing = Vec2::new(2.5, 1.5);
        ui.spacing_mut().button_padding = Vec2::new(3.5, 1.0);
        ui.horizontal_wrapped(|ui| {
            for target in AiMaskTarget::PRIMARY {
                if ui
                    .add(egui::Button::new(egui::RichText::new(tr(target.label())).size(10.0)).small())
                    .on_hover_text(tr_format!("Generate local offline {0} raster mask", tr(target.label())))
                    .clicked()
                {
                    out.generate_ai_mask = Some(target);
                }
            }
        });

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(2.5, 2.0);
            ui.label(
                egui::RichText::new(tr("Object Select:"))
                    .size(9.5)
                    .strong()
                    .color(theme::TEXT_MUTED),
            );
            for (label, tool, tip) in [
                (
                    tr("Object Box"),
                    ActiveCanvasTool::AiObjectBox,
                    tr("Drag a bounding box or click +/- points on the photo to segment an object"),
                ),
                (
                    tr("Object Brush"),
                    ActiveCanvasTool::AiObjectBrush,
                    tr("Paint a rough stroke across an object to snap cleanly to its edges (Alt/Right-click to exclude)"),
                ),
                (
                    tr("+ / - Points"),
                    ActiveCanvasTool::AiObjectPoints,
                    tr("Click to add (+) foreground or Alt/Right-click to exclude (-) background points"),
                ),
            ] {
                let active = *active_tool == tool;
                let btn = egui::Button::new(egui::RichText::new(label).size(9.5).color(if active {
                    Color32::WHITE
                } else {
                    theme::TEXT_PRIMARY
                }))
                .small()
                .fill(if active {
                    theme::ACCENT_INDIGO
                } else {
                    theme::BG_CONTROL
                });
                if ui.add(btn).on_hover_text(tip).clicked() {
                    *active_tool = if active {
                        ActiveCanvasTool::PanZoom
                    } else {
                        tool
                    };
                }
            }
        });

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(2.5, 2.0);
            ui.label(
                egui::RichText::new(tr("AI Landscape:"))
                    .size(9.5)
                    .strong()
                    .color(theme::TEXT_MUTED),
            );
            for target in AiMaskTarget::LANDSCAPE {
                if ui
                    .add(
                        egui::Button::new(egui::RichText::new(tr(target.short_label())).size(9.5))
                            .small(),
                    )
                    .on_hover_text(tr_format!("Generate local offline {0} landscape raster mask", tr(target.label())))
                    .clicked()
                {
                    out.generate_ai_mask = Some(target);
                }
            }
        });

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(2.5, 2.0);
            ui.label(
                egui::RichText::new(tr("AI People:"))
                    .size(9.5)
                    .strong()
                    .color(theme::TEXT_MUTED),
            );
            for part in PeopleMaskPart::ALL {
                if ui
                    .add(
                        egui::Button::new(egui::RichText::new(tr(part.short_label())).size(9.5))
                            .small(),
                    )
                    .on_hover_text(tr_format!("Generate local AI People {0} mask", tr(part.label())))
                    .clicked()
                {
                    out.generate_people_mask = Some(part);
                }
            }
            if ui
                .add(egui::Button::new(egui::RichText::new(tr("Scan")).size(9.5)).small())
                .on_hover_text(tr("Detect individual people in group shots to retouch Person 1, Person 2, etc."))
                .clicked()
            {
                out.scan_portrait_people = true;
            }
        });

        // Per-person chip bar when people have been scanned on this photo
        if !state.detected_people.is_empty() {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(3.0, 2.0);
                let all_sel = state.selected_person.is_none();
                if ui
                    .selectable_label(all_sel, egui::RichText::new(tr("All People")).size(9.5))
                    .clicked()
                {
                    state.selected_person = None;
                }
                for person in &state.detected_people {
                    let is_sel = state.selected_person == Some(person.index);
                    let label = format!("P{}", person.index + 1);
                    let resp = ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;
                        if let Some(tex) = &person.thumb {
                            ui.image(egui::load::SizedTexture::new(tex.id(), Vec2::splat(16.0)));
                        }
                        ui.selectable_label(is_sel, egui::RichText::new(label).size(9.5))
                    });
                    if resp.inner.hovered() || resp.response.hovered() {
                        state.hovered_person = Some(person.index);
                    }
                    if resp.inner.clicked() {
                        state.selected_person = Some(person.index);
                    }
                }
            });
        }
    });
}

pub(super) fn render_object_prompt_bar(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    active_tool: ActiveCanvasTool,
    out: &mut DevelopPanelOutput,
) {
    let ai_busy = state.ai_busy_label.is_some();
    let (has_obj_box, obj_point_count, obj_stroke_count) = state.object_prompt_summary;
    let has_obj_prompt = has_obj_box || obj_point_count > 0 || obj_stroke_count > 0;
    if active_tool.is_ai_object_select() || has_obj_prompt {
        ui.add_enabled_ui(!ai_busy, |ui| {
            ui.spacing_mut().item_spacing = Vec2::new(3.0, 2.0);
            ui.spacing_mut().button_padding = Vec2::new(4.0, 1.5);
            ui.horizontal_wrapped(|ui| {
                let add_active = !state.object_point_negative;
                let add_btn = egui::Button::new(egui::RichText::new(tr("+ Add")).size(9.5).color(
                    if add_active {
                        Color32::WHITE
                    } else {
                        theme::TEXT_PRIMARY
                    },
                ))
                .small()
                .fill(if add_active {
                    Color32::from_rgb(16, 138, 96)
                } else {
                    theme::BG_CONTROL
                });
                if ui
                    .add(add_btn)
                    .on_hover_text(
                        tr("Left-click adds (+) foreground point (Alt/Right-click = Exclude)"),
                    )
                    .clicked()
                {
                    state.object_point_negative = false;
                }

                let excl_active = state.object_point_negative;
                let excl_btn = egui::Button::new(egui::RichText::new(tr("- Exclude")).size(9.5).color(
                    if excl_active {
                        Color32::WHITE
                    } else {
                        theme::TEXT_PRIMARY
                    },
                ))
                .small()
                .fill(if excl_active {
                    Color32::from_rgb(185, 42, 68)
                } else {
                    theme::BG_CONTROL
                });
                if ui
                    .add(excl_btn)
                    .on_hover_text(
                        tr("Left-click places (-) background exclusion point (Alt/Right-click = Exclude)"),
                    )
                    .clicked()
                {
                    state.object_point_negative = true;
                }

                let mut parts: Vec<String> = Vec::new();
                if has_obj_box {
                    parts.push(tr("1 box").to_owned());
                }
                if obj_point_count > 0 {
                    parts.push(if obj_point_count == 1 {
                        tr("1 pt").to_owned()
                    } else {
                        tr_format!("{0} pts", obj_point_count)
                    });
                }
                if obj_stroke_count > 0 {
                    parts.push(if obj_stroke_count == 1 {
                        tr("1 stroke").to_owned()
                    } else {
                        tr_format!("{0} strokes", obj_stroke_count)
                    });
                }
                let summary_text = if parts.is_empty() {
                    tr("Alt/R-click = Exclude").to_owned()
                } else {
                    parts.join(", ")
                };
                ui.label(
                    egui::RichText::new(summary_text)
                        .size(9.5)
                        .color(theme::TEXT_MUTED),
                );

                if ui
                    .add_enabled(
                        has_obj_prompt,
                        egui::Button::new(egui::RichText::new(tr("Undo")).size(9.5)).small(),
                    )
                    .on_hover_text(tr("Undo last object prompt point, stroke, or box"))
                    .clicked()
                {
                    out.undo_object_prompt = true;
                }
                if ui
                    .add_enabled(
                        has_obj_prompt,
                        egui::Button::new(egui::RichText::new(tr("Clear")).size(9.5)).small(),
                    )
                    .on_hover_text(tr("Reset current object prompt session to start a new mask layer"))
                    .clicked()
                {
                    out.clear_object_prompt = true;
                }
            });
        });
    }
}

pub(super) fn render_stale_ai_masks_banner(
    ui: &mut Ui,
    recipe: &EditRecipe,
    ai_busy: bool,
    out: &mut DevelopPanelOutput,
) {
    // Stale AI Mask notification banner ("Update AI Masks")
    let stale_count = recipe.masks.iter().filter(|m| m.ai_stale).count();
    if stale_count > 0 {
        ui.add_space(3.0);
        egui::Frame::new()
            .fill(Color32::from_rgb(78, 52, 16))
            .corner_radius(CornerRadius::same(5))
            .inner_margin(egui::Margin::symmetric(6, 4))
            .stroke(Stroke::new(1.0, Color32::from_rgb(217, 152, 48)))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(tr_format!("{0} AI mask(s) need update", stale_count))
                        .size(10.0)
                        .color(Color32::from_rgb(254, 240, 199)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add_enabled(
                                !ai_busy,
                                egui::Button::new(
                                    egui::RichText::new(tr("Update AI Masks"))
                                        .size(9.5)
                                        .color(Color32::WHITE),
                                )
                                .small()
                                .fill(Color32::from_rgb(180, 108, 22)),
                            )
                            .on_hover_text(
                                tr("Recompute pasted, synced, or cropped semantic AI masks for this photo"),
                            )
                            .clicked()
                        {
                            out.update_stale_ai_masks = true;
                        }
                    });
                });
            });
    }
}

pub(super) fn render_auto_retouch_section(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &EditRecipe,
    out: &mut DevelopPanelOutput,
) {
    let at_limit = recipe.masks.len() >= MAX_LOCAL_MASKS;
    let ai_busy = state.ai_busy_label.is_some();
    // Automatic Retouch Masks & Adaptive Portrait Suites
    ui.add_enabled_ui(!ai_busy, |ui| {
        ui.spacing_mut().item_spacing = Vec2::new(2.5, 1.5);
        ui.spacing_mut().button_padding = Vec2::new(3.5, 1.0);
        ui.horizontal_wrapped(|ui| {
            ui.label(
                egui::RichText::new(tr("Auto Retouch:"))
                    .size(9.5)
                    .strong()
                    .color(theme::TEXT_MUTED),
            );
            for (label, preset_id, tip, needs_slot) in [
                (
                    tr("Smooth Skin"),
                    "retouch_smooth_skin",
                    tr("Auto-mask Face & Body Skin with frequency-separated smoothing"),
                    true,
                ),
                (
                    tr("Enhance Portrait"),
                    "adaptive_enhance_portrait",
                    tr("Adaptive Portrait suite: smooth skin, bright crisp eyes, sclera, teeth, brows & hair"),
                    false,
                ),
                (
                    tr("Eyes"),
                    "retouch_enhance_eyes",
                    tr("Auto-mask Iris & Pupil + Eye Sclera for bright, crisp eyes"),
                    true,
                ),
                (
                    tr("Under-Eyes"),
                    "retouch_under_eyes",
                    tr("Auto-mask under-eye dark circles to gently brighten shadows"),
                    true,
                ),
                (
                    tr("Teeth"),
                    "retouch_whiten_teeth",
                    tr("Auto-mask visible Teeth to neutralize yellow and brighten enamel"),
                    true,
                ),
            ] {
                let enabled = !needs_slot || !at_limit;
                let btn = egui::Button::new(
                    egui::RichText::new(label)
                        .size(9.5)
                        .color(if enabled {
                            Color32::WHITE
                        } else {
                            theme::TEXT_MUTED
                        }),
                )
                .small()
                .fill(if enabled {
                    theme::ACCENT_INDIGO.gamma_multiply(0.82)
                } else {
                    theme::BG_CONTROL
                });
                if ui
                    .add_enabled(enabled, btn)
                    .on_hover_text(tip)
                    .clicked()
                {
                    out.apply_auto_retouch = Some(preset_id.to_owned());
                }
            }
            if ui
                .add(egui::Button::new(egui::RichText::new(tr("Blemishes")).size(9.5)).small())
                .on_hover_text(
                    tr("Automatically detect face blemishes and place non-destructive Spot Heal patches"),
                )
                .clicked()
            {
                out.run_auto_blemish_spots = true;
            }
        });
    });

    egui::CollapsingHeader::new(
        egui::RichText::new(tr_format!("Adaptive Portrait Retouch ({0}%)", format_args!("{:.0}", state.retouch_strength * 100.0)))
        .size(10.5)
        .color(theme::TEXT_MUTED),
    )
    .id_salt("rawr_auto_retouch_drawer")
    .default_open(false)
    .show_unindented(ui, |ui| {
        egui::Frame::new()
            .fill(theme::BG_SURFACE)
            .corner_radius(CornerRadius::same(6))
            .inner_margin(egui::Margin::same(6))
            .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing = Vec2::new(3.0, 3.0);
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(tr("Strength"))
                            .size(9.5)
                            .color(theme::TEXT_MUTED),
                    );
                    let mut pct = (state.retouch_strength * 100.0).round();
                    if ui
                        .add(
                            egui::DragValue::new(&mut pct)
                                .range(25.0..=150.0)
                                .speed(2.0)
                                .suffix("%"),
                        )
                        .on_hover_text(tr("Strength multiplier applied to auto-generated retouch masks"))
                        .changed()
                    {
                        state.retouch_strength = (pct * 0.01).clamp(0.25, 1.50);
                    }
                    let has_semantic = recipe.masks.iter().any(|m| m.enabled && m.has_ai_source());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add_enabled(
                                has_semantic,
                                egui::Button::new(
                                    egui::RichText::new(tr("+ Save Adaptive")).size(9.5),
                                )
                                .small(),
                            )
                            .on_hover_text(
                                tr("Save this photo's semantic AI masks as a reusable Adaptive Portrait preset"),
                            )
                            .clicked()
                        {
                            state.show_save_adaptive_form = !state.show_save_adaptive_form;
                        }
                    });
                });

                if state.show_save_adaptive_form {
                    ui.horizontal(|ui| {
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut state.new_adaptive_preset_name)
                                .hint_text(tr("Adaptive preset name..."))
                                .desired_width((ui.available_width() - 62.0).max(80.0)),
                        );
                        let enter = resp.lost_focus()
                            && ui.ctx().input(|i| i.key_pressed(egui::Key::Enter));
                        let trimmed = state.new_adaptive_preset_name.trim().to_owned();
                        if ui
                            .add_enabled(!trimmed.is_empty(), egui::Button::new(tr("Save")).small())
                            .clicked()
                            || (enter && !trimmed.is_empty())
                        {
                            out.save_user_adaptive_preset = Some(trimmed);
                            state.new_adaptive_preset_name.clear();
                            state.show_save_adaptive_form = false;
                        }
                    });
                }

                let retouch_catalog = rawr_core::builtin_auto_retouch_presets();
                ui.add_enabled_ui(!ai_busy, |ui| {
                    ui.spacing_mut().button_padding = Vec2::new(5.0, 2.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            egui::RichText::new(tr("Suites:"))
                                .size(9.5)
                                .strong()
                                .color(theme::TEXT_MUTED),
                        );
                        for preset in retouch_catalog
                            .iter()
                            .filter(|p| p.kind == rawr_core::AutoRetouchKind::AdaptivePortraitSuite)
                        {
                            let btn = egui::Button::new(
                                egui::RichText::new(tr(preset.short_label))
                                    .size(9.5)
                                    .color(Color32::WHITE),
                            )
                            .small()
                            .fill(theme::ACCENT_INDIGO.gamma_multiply(0.82));
                            if ui
                                .add(btn)
                                .on_hover_text(format!("{}\n{}", tr(preset.name), tr(preset.description)))
                                .clicked()
                            {
                                out.apply_auto_retouch = Some(preset.id.to_owned());
                            }
                        }
                    });

                    ui.add_enabled_ui(!at_limit, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                egui::RichText::new(tr("Quick:"))
                                    .size(9.5)
                                    .strong()
                                    .color(theme::TEXT_MUTED),
                            );
                            for preset in retouch_catalog
                                .iter()
                                .filter(|p| p.kind == rawr_core::AutoRetouchKind::SingleFeature)
                            {
                                if ui
                                    .add(
                                        egui::Button::new(
                                            egui::RichText::new(tr(preset.short_label)).size(9.5),
                                        )
                                        .small(),
                                    )
                                    .on_hover_text(format!(
                                        "{}\n{}",
                                        tr(preset.name), tr(preset.description)
                                    ))
                                    .clicked()
                                {
                                    out.apply_auto_retouch = Some(preset.id.to_owned());
                                }
                            }
                        });
                    });

                    if !state.user_adaptive_presets.is_empty() {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                egui::RichText::new(tr("Custom:"))
                                    .size(9.5)
                                    .strong()
                                    .color(theme::TEXT_MUTED),
                            );
                            for up in &state.user_adaptive_presets {
                                if ui
                                    .add(
                                        egui::Button::new(egui::RichText::new(&up.name).size(9.5))
                                            .small(),
                                    )
                                    .on_hover_text(tr_format!("Apply custom adaptive preset ({0} semantic mask layers)", up.layers.len()))
                                    .clicked()
                                {
                                    out.apply_user_adaptive_preset = Some(up.id.clone());
                                }
                                if ui
                                    .add(egui::Button::new(egui::RichText::new("x").size(9.0)).small())
                                    .on_hover_text(tr_format!("Delete \"{0}\"", up.name))
                                    .clicked()
                                {
                                    out.delete_user_adaptive_preset = Some(up.id.clone());
                                }
                            }
                        });
                    }
                });
            });
    });
    if let Some(status) = &state.ai_busy_label {
        ui.horizontal(|ui| {
            ui.spinner();
            ui.label(
                egui::RichText::new(status)
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            );
        });
    }
}
