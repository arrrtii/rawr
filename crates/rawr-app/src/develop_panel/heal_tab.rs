//! Heal tab: Seamless Heal / Clone spot removal, Visualize Sensor Spots,
//! AI Content-Aware Remove brush, AI Distraction Removal (Reflections / Bystanders),
//! and Red-Eye removal.

use super::MAX_SPOTS;
use super::state::{ActiveCanvasTool, DevelopPanelOutput, DevelopPanelState};
use crate::i18n::tr;
use crate::theme;
use crate::widgets::{self, TrackStyle};
use egui::{Color32, CornerRadius, Stroke, Ui, Vec2};
use rawr_core::{EditRecipe, SidecarDocument};
use rawr_gpu::OverlayOptions;

pub(super) fn render_heal_tab(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    sidecar: &SidecarDocument,
    overlays: &mut OverlayOptions,
    active_tool: &mut ActiveCanvasTool,
    out: &mut DevelopPanelOutput,
) {
    render_spot_removal(ui, state, recipe, overlays, active_tool, out);
    render_ai_content_aware_remove(ui, state, active_tool);
    render_ai_distraction_removal(ui, state, sidecar, out);
    render_red_eye_removal(ui, state, recipe, active_tool, out);
}

fn render_spot_removal(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    overlays: &mut OverlayOptions,
    active_tool: &mut ActiveCanvasTool,
    out: &mut DevelopPanelOutput,
) {
    widgets::section_header(ui, tr("Spot Removal"));

    let tool_active = matches!(*active_tool, ActiveCanvasTool::SpotHeal { .. });
    let toggle_btn = egui::Button::new(
        egui::RichText::new(if tool_active {
            tr("Active: Click Canvas to Heal / Clone")
        } else {
            tr("Activate Heal / Clone Tool")
        })
        .color(if tool_active {
            Color32::WHITE
        } else {
            theme::TEXT_PRIMARY
        }),
    )
    .fill(if tool_active {
        theme::ACCENT_INDIGO
    } else {
        theme::BG_SURFACE
    });
    ui.horizontal_wrapped(|ui| {
        if ui.add(toggle_btn).clicked() {
            *active_tool = if tool_active {
                ActiveCanvasTool::PanZoom
            } else {
                ActiveCanvasTool::SpotHeal {
                    is_heal: state.spot_is_heal,
                    radius: state.spot_radius,
                    feather: state.spot_feather,
                }
            };
        }
        if ui
            .add_enabled(
                state.ai_busy_label.is_none() && recipe.spots.len() < MAX_SPOTS,
                egui::Button::new(tr("Auto Blemishes")).small(),
            )
            .on_hover_text(
                tr("Automatically detect discrete facial blemishes inside Face Skin and place non-destructive Heal spots"),
            )
            .clicked()
        {
            out.run_auto_blemish_spots = true;
        }
    });

    ui.add_space(6.0);
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(tr("Mode:"))
                .size(11.0)
                .color(theme::TEXT_MUTED),
        );
        if ui
            .selectable_label(state.spot_is_heal, tr("Heal (Seamless)"))
            .clicked()
        {
            state.spot_is_heal = true;
        }
        if ui
            .selectable_label(!state.spot_is_heal, tr("Clone"))
            .clicked()
        {
            state.spot_is_heal = false;
        }
    });

    ui.add_space(4.0);
    let mut radius_pct = state.spot_radius * 100.0;
    let rr = widgets::darkroom_slider(
        ui,
        tr("Spot Radius"),
        &mut radius_pct,
        0.4..=12.0,
        2.5,
        1,
        "%",
        TrackStyle::Neutral,
    );
    if rr.changed {
        state.spot_radius = (radius_pct * 0.01).clamp(0.004, 0.12);
    }

    let mut feather_pct = state.spot_feather * 100.0;
    let rf = widgets::darkroom_slider(
        ui,
        tr("Feather"),
        &mut feather_pct,
        0.0..=100.0,
        35.0,
        0,
        "%",
        TrackStyle::Neutral,
    );
    if rf.changed {
        state.spot_feather = (feather_pct * 0.01).clamp(0.0, 1.0);
    }

    if matches!(*active_tool, ActiveCanvasTool::SpotHeal { .. }) {
        *active_tool = ActiveCanvasTool::SpotHeal {
            is_heal: state.spot_is_heal,
            radius: state.spot_radius,
            feather: state.spot_feather,
        };
    }

    ui.add_space(6.0);
    if ui
        .checkbox(
            &mut overlays.visualize_spots,
            tr("Visualize Sensor Spots (A)"),
        )
        .on_hover_text(tr(
            "High-contrast edge filter highlighting sensor dust specks",
        ))
        .changed()
    {
        out.overlays_changed = true;
    }

    // Placed Spots list
    widgets::section_header(ui, tr("Placed Spots"));
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(tr_format!(
                "{0} / {1} patches",
                recipe.spots.len(),
                MAX_SPOTS
            ))
            .monospace()
            .size(10.5)
            .color(theme::TEXT_MUTED),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .add_enabled(
                    !recipe.spots.is_empty(),
                    egui::Button::new(tr("Clear All")).small(),
                )
                .clicked()
            {
                recipe.spots.clear();
                out.changed = true;
                out.committed = true;
            }
        });
    });

    if recipe.spots.is_empty() {
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new(tr(
                "Activate the tool above, then click on dust spots or blemishes in the viewport.",
            ))
            .size(11.0)
            .color(theme::TEXT_MUTED),
        );
    } else {
        let mut delete_spot: Option<usize> = None;
        for (idx, spot) in recipe.spots.iter_mut().enumerate() {
            egui::Frame::new()
                .fill(theme::BG_SURFACE)
                .corner_radius(CornerRadius::same(5))
                .inner_margin(egui::Margin::symmetric(6, 4))
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(format!(
                                "#{} ({:.0}%, {:.0}%)",
                                idx + 1,
                                spot.target[0] * 100.0,
                                spot.target[1] * 100.0
                            ))
                            .monospace()
                            .size(10.5)
                            .color(theme::TEXT_PRIMARY),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add(egui::Button::new("x").small()).clicked() {
                                delete_spot = Some(idx);
                            }
                            if ui
                                .selectable_label(
                                    spot.is_heal,
                                    if spot.is_heal {
                                        tr("Heal")
                                    } else {
                                        tr("Clone")
                                    },
                                )
                                .on_hover_text(tr("Toggle Heal / Clone"))
                                .clicked()
                            {
                                spot.is_heal = !spot.is_heal;
                                out.changed = true;
                                out.committed = true;
                            }
                        });
                    });
                });
        }

        if let Some(idx) = delete_spot {
            recipe.spots.remove(idx);
            out.changed = true;
            out.committed = true;
        }
    }
}

fn render_ai_content_aware_remove(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    active_tool: &mut ActiveCanvasTool,
) {
    // AI Content-Aware Remove Card
    ui.add_space(8.0);
    egui::Frame::new()
        .fill(theme::BG_SURFACE)
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::same(8))
        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(tr("AI CONTENT-AWARE REMOVE"))
                    .size(10.0)
                    .strong()
                    .color(theme::TEXT_MUTED),
            );
            ui.add_space(4.0);
            let remove_active =
                matches!(*active_tool, ActiveCanvasTool::AiObjectRemoveBrush { .. });
            let remove_btn = egui::Button::new(
                egui::RichText::new(if remove_active {
                    tr("Active: Paint Object on Canvas")
                } else {
                    tr("Paint Object to Remove")
                })
                .size(11.0)
                .color(if remove_active {
                    Color32::WHITE
                } else {
                    theme::TEXT_PRIMARY
                }),
            )
            .fill(if remove_active {
                theme::ACCENT_INDIGO
            } else {
                theme::BG_CONTROL
            });
            if ui
                .add_enabled(state.ai_busy_label.is_none() || remove_active, remove_btn)
                .on_hover_text(tr(
                    "Paint over unwanted distractions, then click Remove Object on canvas",
                ))
                .clicked()
            {
                *active_tool = if remove_active {
                    ActiveCanvasTool::PanZoom
                } else {
                    ActiveCanvasTool::AiObjectRemoveBrush {
                        radius: state.remove_brush_radius,
                    }
                };
            }

            ui.add_space(4.0);
            let mut rem_rad_pct = state.remove_brush_radius * 100.0;
            let r_rem = widgets::darkroom_slider(
                ui,
                tr("Brush Size"),
                &mut rem_rad_pct,
                0.5..=15.0,
                3.5,
                1,
                "%",
                TrackStyle::Neutral,
            );
            if r_rem.changed {
                state.remove_brush_radius = (rem_rad_pct * 0.01).clamp(0.005, 0.15);
                if matches!(*active_tool, ActiveCanvasTool::AiObjectRemoveBrush { .. }) {
                    *active_tool = ActiveCanvasTool::AiObjectRemoveBrush {
                        radius: state.remove_brush_radius,
                    };
                }
            }
            ui.add_space(4.0);
            let flux_ready = state.cached_flux_fill_remove_ready();
            let mut gen_ai = flux_ready && state.remove_use_generative_ai;
            let gen_resp = ui.add_enabled(
                flux_ready && state.ai_busy_label.is_none(),
                egui::Checkbox::new(
                    &mut gen_ai,
                    egui::RichText::new("Generative AI (FLUX.1 Fill)")
                        .size(10.5)
                        .color(if flux_ready {
                            theme::TEXT_PRIMARY
                        } else {
                            theme::TEXT_MUTED
                        }),
                ),
            );
            if flux_ready {
                if gen_resp
                    .on_hover_text(
                        "Two-stage removal: LaMa erases the object, then FLUX.1 Fill reconstructs crisp matching texture (~10-15s on GPU). Uncheck for fast LaMa-only removal.",
                    )
                    .changed()
                {
                    state.remove_use_generative_ai = gen_ai;
                }
            } else {
                gen_resp.on_disabled_hover_text(
                    "Download the optional HQ FLUX.1 Fill pack in AI Models to enable Generative AI texture refinement.",
                );
            }
            ui.add_space(2.0);
            ui.label(
                egui::RichText::new(tr(
                    "Paint over unwanted objects, then press Remove Object in the viewport bar.",
                ))
                .size(10.0)
                .color(theme::TEXT_MUTED),
            );
        });
}

fn render_ai_distraction_removal(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    sidecar: &SidecarDocument,
    out: &mut DevelopPanelOutput,
) {
    // AI Distraction Removal Card
    ui.add_space(8.0);
    egui::Frame::new()
        .fill(theme::BG_SURFACE)
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::same(8))
        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(tr("AI DISTRACTION REMOVAL"))
                    .size(10.0)
                    .strong()
                    .color(theme::TEXT_MUTED),
            );
            ui.add_space(4.0);

            let mut refl_pct = state.reflection_remove_strength * 100.0;
            let r_refl = widgets::darkroom_slider(
                ui,
                tr("Strength"),
                &mut refl_pct,
                0.0..=100.0,
                65.0,
                0,
                "%",
                TrackStyle::Neutral,
            );
            if r_refl.changed {
                state.reflection_remove_strength = (refl_pct * 0.01).clamp(0.0, 1.0);
            }

            ui.add_space(4.0);
            let busy = state.ai_busy_label.is_some();
            if ui
                .add_enabled(
                    !busy,
                    egui::Button::new(
                        egui::RichText::new(tr("Remove Reflections"))
                            .size(11.0)
                            .color(Color32::WHITE),
                    )
                    .fill(theme::ACCENT_INDIGO)
                    .min_size(Vec2::new(ui.available_width(), 24.0)),
                )
                .on_hover_text(
                    tr("Separate glass reflections & glare in linear Rec.2020 (non-destructive cached layer)"),
                )
                .clicked()
            {
                out.run_remove_reflections = Some(state.reflection_remove_strength);
            }

            ui.add_space(4.0);
            if ui
                .add_enabled(
                    !busy,
                    egui::Button::new(
                        egui::RichText::new(tr("Remove Background People"))
                            .size(11.0)
                            .color(theme::TEXT_PRIMARY),
                    )
                    .fill(theme::BG_CONTROL)
                    .min_size(Vec2::new(ui.available_width(), 24.0)),
                )
                .on_hover_text(
                    tr("Detect background bystanders (YuNet + Subject protection) and inpaint cleanly"),
                )
                .clicked()
            {
                out.run_remove_bg_people = true;
            }

            if let Some(status) = &state.ai_busy_label {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(status)
                                .size(10.5)
                                .color(theme::TEXT_MUTED),
                        )
                        .truncate(),
                    );
                });
            }
        });

    if sidecar.ai_enhance.remove_cache_file.is_some() {
        ui.add_space(6.0);
        let mut enabled = sidecar.ai_enhance.remove_enabled;
        let status_badge = if enabled {
            tr("AI Remove Layer Active")
        } else {
            tr("AI Remove Layer (Bypassed)")
        };
        let frame_stroke = if enabled {
            Stroke::new(1.0, Color32::from_rgb(34, 132, 74))
        } else {
            Stroke::new(1.0, theme::BORDER_HAIRLINE)
        };
        let label_color = if enabled {
            theme::TEXT_PRIMARY
        } else {
            theme::TEXT_MUTED
        };
        egui::Frame::new()
            .fill(theme::BG_SURFACE)
            .corner_radius(CornerRadius::same(5))
            .inner_margin(egui::Margin::symmetric(7, 5))
            .stroke(frame_stroke)
            .show(ui, |ui| {
                ui.label(
                    egui::RichText::new(status_badge)
                        .size(10.5)
                        .strong()
                        .color(label_color),
                );
                ui.add_space(3.0);
                ui.horizontal(|ui| {
                    if ui
                        .checkbox(
                            &mut enabled,
                            egui::RichText::new(tr("Enabled"))
                                .size(10.5)
                                .color(label_color),
                        )
                        .on_hover_text(tr("Toggle non-destructive cached AI Remove layer on/off"))
                        .changed()
                    {
                        out.toggle_ai_remove_layer = Some(enabled);
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    egui::RichText::new(tr("Clear"))
                                        .size(10.0)
                                        .color(theme::TEXT_MUTED),
                                )
                                .small(),
                            )
                            .on_hover_text(tr(
                                "Remove cached AI Remove layer and revert to original RAW",
                            ))
                            .clicked()
                        {
                            out.clear_ai_remove_layer = true;
                        }
                    });
                });
            });
    }
}

fn render_red_eye_removal(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    active_tool: &mut ActiveCanvasTool,
    out: &mut DevelopPanelOutput,
) {
    // Red-Eye Removal Card
    ui.add_space(8.0);
    egui::Frame::new()
        .fill(theme::BG_SURFACE)
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::same(8))
        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(tr("RED-EYE REMOVAL"))
                        .size(10.0)
                        .strong()
                        .color(theme::TEXT_MUTED),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if !recipe.red_eyes.is_empty()
                        && ui.add(egui::Button::new(tr("Clear All")).small()).clicked()
                    {
                        recipe.red_eyes.clear();
                        out.changed = true;
                        out.committed = true;
                    }
                });
            });
            ui.add_space(4.0);

            let red_eye_active = matches!(*active_tool, ActiveCanvasTool::RedEye { .. });
            let red_eye_btn = egui::Button::new(
                egui::RichText::new(if red_eye_active {
                    tr("Active: Click Red Pupil")
                } else {
                    tr("Red-Eye Tool")
                })
                .size(11.0)
                .color(if red_eye_active {
                    Color32::WHITE
                } else {
                    theme::TEXT_PRIMARY
                }),
            )
            .fill(if red_eye_active {
                theme::ACCENT_INDIGO
            } else {
                theme::BG_CONTROL
            });
            if ui
                .add(red_eye_btn)
                .on_hover_text(tr(
                    "Click directly on flash red-eye pupils to desaturate and darken",
                ))
                .clicked()
            {
                *active_tool = if red_eye_active {
                    ActiveCanvasTool::PanZoom
                } else {
                    ActiveCanvasTool::RedEye {
                        radius: state.red_eye_radius,
                    }
                };
            }

            ui.add_space(4.0);
            let mut re_rad_pct = state.red_eye_radius * 100.0;
            let r_re = widgets::darkroom_slider(
                ui,
                tr("Pupil Size"),
                &mut re_rad_pct,
                0.5..=8.0,
                1.8,
                1,
                "%",
                TrackStyle::Neutral,
            );
            if r_re.changed {
                state.red_eye_radius = (re_rad_pct * 0.01).clamp(0.005, 0.08);
                if matches!(*active_tool, ActiveCanvasTool::RedEye { .. }) {
                    *active_tool = ActiveCanvasTool::RedEye {
                        radius: state.red_eye_radius,
                    };
                }
            }

            if !recipe.red_eyes.is_empty() {
                ui.add_space(4.0);
                let mut delete_re: Option<usize> = None;
                for (idx, patch) in recipe.red_eyes.iter().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(tr_format!(
                                "Eye #{0} ({1}%, {2}%)",
                                idx + 1,
                                format_args!("{:.0}", patch.center[0] * 100.0),
                                format_args!("{:.0}", patch.center[1] * 100.0)
                            ))
                            .monospace()
                            .size(10.0)
                            .color(theme::TEXT_PRIMARY),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add(egui::Button::new("x").small()).clicked() {
                                delete_re = Some(idx);
                            }
                        });
                    });
                }
                if let Some(idx) = delete_re {
                    recipe.red_eyes.remove(idx);
                    out.changed = true;
                    out.committed = true;
                }
            }
        });
}
