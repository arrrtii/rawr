//! Edit tab color & tonal sections: Tone Curve, OKLCH HSL / Color,
//! Point Color, 3-Way Color Grading, and Black & White Mix.

use super::sections::{color_swatch_slider, studio_section};
use super::state::{ActiveCanvasTool, DevelopPanelOutput, DevelopPanelState, TatTarget};
use crate::i18n::tr;
use crate::theme;
use crate::widgets::{self, TrackStyle};
use egui::{Color32, CornerRadius, Stroke, Ui, Vec2};
use rawr_core::{EditRecipe, HslSettings, PointColorSwatch, ToneCurveSettings};

pub(super) fn render_tone_curve_section(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    active_tool: &mut ActiveCanvasTool,
    out: &mut DevelopPanelOutput,
) {
    // 2. TONE CURVE (closed by default unless curve modified)
    let curve_modified = !recipe.tone_curve.is_identity();
    if studio_section(
        ui,
        state,
        "TONE_CURVE",
        tr("Tone Curve"),
        curve_modified,
        Some(recipe.tone_curve != Default::default()),
        |ui, state| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(tr("Parametric Zones"))
                        .size(10.0)
                        .strong()
                        .color(theme::TEXT_MUTED),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let tat_active =
                        *active_tool == ActiveCanvasTool::TargetedAdjustment(TatTarget::ToneCurve);
                    let tat_btn = egui::Button::new(
                        egui::RichText::new(tr("TAT")).size(10.0).strong().color(
                            if tat_active {
                                Color32::WHITE
                            } else {
                                theme::TEXT_PRIMARY
                            },
                        ),
                    )
                    .small()
                    .corner_radius(CornerRadius::same(4))
                    .fill(if tat_active {
                        theme::ACCENT_INDIGO
                    } else {
                        theme::BG_CONTROL
                    });
                    if ui
                        .add(tat_btn)
                        .on_hover_text(
                            tr("Targeted Adjustment Tool - drag up/down on the image to adjust that tonal zone"),
                        )
                        .clicked()
                    {
                        *active_tool = if tat_active {
                            ActiveCanvasTool::PanZoom
                        } else {
                            ActiveCanvasTool::TargetedAdjustment(TatTarget::ToneCurve)
                        };
                    }
                });
            });
            ui.add_space(2.0);

            // Parametric tonal zone sliders
            for (label, field) in [
                (
                    tr("Highlights"),
                    &mut recipe.tone_curve.parametric_highlights,
                ),
                (tr("Lights"), &mut recipe.tone_curve.parametric_lights),
                (tr("Darks"), &mut recipe.tone_curve.parametric_darks),
                (tr("Shadows"), &mut recipe.tone_curve.parametric_shadows),
            ] {
                let r = widgets::darkroom_slider(
                    ui,
                    label,
                    field,
                    -100.0..=100.0,
                    0.0,
                    0,
                    "",
                    TrackStyle::Neutral,
                );
                out.apply_slider(r);
            }

            ui.add_space(4.0);
            // Channel selector: Master / R / G / B
            let channels: [(usize, &str, Color32); 4] = [
                (0, tr("Master"), Color32::from_rgb(232, 232, 238)),
                (1, "R", Color32::from_rgb(244, 92, 92)),
                (2, "G", Color32::from_rgb(76, 214, 112)),
                (3, "B", Color32::from_rgb(92, 152, 250)),
            ];
            ui.horizontal(|ui| {
                for (idx, label, col) in channels {
                    let selected = state.curve_channel == idx;
                    let btn = egui::Button::new(
                        egui::RichText::new(label)
                            .size(11.0)
                            .strong()
                            .color(if selected { Color32::WHITE } else { col }),
                    )
                    .small()
                    .fill(if selected {
                        theme::ACCENT_INDIGO
                    } else {
                        theme::BG_SURFACE
                    });
                    if ui.add(btn).clicked() {
                        state.curve_channel = idx;
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let modified = !recipe.tone_curve.is_identity();
                    if ui
                        .add_enabled(modified, egui::Button::new(tr("Reset Curve")).small())
                        .clicked()
                    {
                        recipe.tone_curve = ToneCurveSettings::default();
                        out.changed = true;
                        out.committed = true;
                    }
                });
            });

            ui.add_space(4.0);
            let (pts, stroke_col) = match state.curve_channel {
                1 => (
                    &mut recipe.tone_curve.red_points,
                    Color32::from_rgb(244, 92, 92),
                ),
                2 => (
                    &mut recipe.tone_curve.green_points,
                    Color32::from_rgb(76, 214, 112),
                ),
                3 => (
                    &mut recipe.tone_curve.blue_points,
                    Color32::from_rgb(92, 152, 250),
                ),
                _ => (
                    &mut recipe.tone_curve.master_points,
                    Color32::from_rgb(232, 232, 240),
                ),
            };
            let r = widgets::tone_curve_editor(ui, pts, stroke_col);
            out.apply_slider(r);
        },
    ) {
        recipe.tone_curve = Default::default();
        out.changed = true;
        out.committed = true;
    }
}

pub(super) fn render_hsl_section(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    active_tool: &mut ActiveCanvasTool,
    out: &mut DevelopPanelOutput,
) {
    // 3. HSL / COLOR
    if studio_section(
        ui,
        state,
        "HSL",
        tr("HSL / Color"),
        false,
        Some(recipe.hsl != Default::default()),
        |ui, state| {
            let hsl_tat_target = |tab: usize| match tab {
                0 => TatTarget::HslHue,
                1 => TatTarget::HslSaturation,
                _ => TatTarget::HslLuminance,
            };
            ui.horizontal(|ui| {
                for (idx, label) in [(0usize, tr("Hue")), (1, tr("Sat")), (2, tr("Lum"))] {
                    if ui.selectable_label(state.hsl_tab == idx, label).clicked() {
                        state.hsl_tab = idx;
                        if matches!(
                            *active_tool,
                            ActiveCanvasTool::TargetedAdjustment(
                                TatTarget::HslHue
                                    | TatTarget::HslSaturation
                                    | TatTarget::HslLuminance
                            )
                        ) {
                            *active_tool =
                                ActiveCanvasTool::TargetedAdjustment(hsl_tat_target(idx));
                        }
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let target = hsl_tat_target(state.hsl_tab);
                    let tat_active = *active_tool == ActiveCanvasTool::TargetedAdjustment(target);
                    let tat_btn = egui::Button::new(
                        egui::RichText::new(tr("TAT"))
                            .size(10.0)
                            .strong()
                            .color(if tat_active {
                                Color32::WHITE
                            } else {
                                theme::TEXT_PRIMARY
                            }),
                    )
                    .small()
                    .corner_radius(CornerRadius::same(4))
                    .fill(if tat_active {
                        theme::ACCENT_INDIGO
                    } else {
                        theme::BG_CONTROL
                    });
                    if ui
                        .add(tat_btn)
                        .on_hover_text(tr_format!(
                            "Targeted Adjustment Tool ({0}) - drag up/down on colors in the photo",
                            tr(target.label())
                        ))
                        .clicked()
                    {
                        *active_tool = if tat_active {
                            ActiveCanvasTool::PanZoom
                        } else {
                            ActiveCanvasTool::TargetedAdjustment(target)
                        };
                    }
                });
            });
            ui.add_space(4.0);

            let arr: &mut [f32; 8] = match state.hsl_tab {
                0 => &mut recipe.hsl.hue,
                1 => &mut recipe.hsl.saturation,
                _ => &mut recipe.hsl.luminance,
            };
            for (i, val) in arr.iter_mut().enumerate() {
                let [r, g, b] = HslSettings::BAND_RGB[i];
                let res = color_swatch_slider(
                    ui,
                    HslSettings::BAND_NAMES[i],
                    Color32::from_rgb(r, g, b),
                    val,
                );
                out.apply_slider(res);
            }
        },
    ) {
        recipe.hsl = Default::default();
        out.changed = true;
        out.committed = true;
    }
}

pub(super) fn render_point_color_section(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    active_tool: &mut ActiveCanvasTool,
    out: &mut DevelopPanelOutput,
) {
    // 3b. POINT COLOR
    let point_color_open =
        !recipe.point_colors.is_empty() || *active_tool == ActiveCanvasTool::PointColorPicker;
    if studio_section(
        ui,
        state,
        "POINT_COLOR",
        tr("Point Color"),
        point_color_open,
        Some(!recipe.point_colors.is_empty()),
        |ui, state| {
            if recipe.point_colors.is_empty() {
                state.selected_point_color = None;
            } else if state
                .selected_point_color
                .is_none_or(|i| i >= recipe.point_colors.len())
            {
                state.selected_point_color = Some(0);
            }

            ui.horizontal(|ui| {
                let picking = *active_tool == ActiveCanvasTool::PointColorPicker;
                let pick_btn = egui::Button::new(
                    egui::RichText::new(tr("Pick Color"))
                        .size(10.5)
                        .strong()
                        .color(if picking {
                            Color32::WHITE
                        } else {
                            theme::TEXT_PRIMARY
                        }),
                )
                .small()
                .fill(if picking {
                    theme::ACCENT_INDIGO
                } else {
                    theme::BG_CONTROL
                });
                if ui
                    .add(pick_btn)
                    .on_hover_text(tr(
                        "Click an exact color on the photo to create a Point Color swatch",
                    ))
                    .clicked()
                {
                    *active_tool = if picking {
                        ActiveCanvasTool::PanZoom
                    } else {
                        ActiveCanvasTool::PointColorPicker
                    };
                }

                let can_add = recipe.point_colors.len() < 8;
                if ui
                    .add_enabled(can_add, egui::Button::new(tr("+ Swatch")).small())
                    .on_hover_text(tr("Add a new Point Color swatch (up to 8)"))
                    .clicked()
                {
                    let idx = recipe.point_colors.len();
                    recipe.point_colors.push(PointColorSwatch {
                        src_hue_deg: (idx as f32 * 45.0) % 360.0,
                        src_sat: 0.72,
                        src_luma: 0.50,
                        ..PointColorSwatch::default()
                    });
                    state.selected_point_color = Some(idx);
                    out.changed = true;
                    out.committed = true;
                }
            });

            if !recipe.point_colors.is_empty() {
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                    for (idx, sw) in recipe.point_colors.iter().enumerate() {
                        let is_sel = state.selected_point_color == Some(idx);
                        let col = point_swatch_color32(sw);
                        let (rect, resp) =
                            ui.allocate_exact_size(Vec2::splat(22.0), egui::Sense::click());
                        if ui.is_rect_visible(rect) {
                            let p = ui.painter();
                            let fill = if sw.enabled {
                                col
                            } else {
                                col.gamma_multiply(0.45)
                            };
                            p.circle_filled(rect.center(), 8.5, fill);
                            if is_sel {
                                p.circle_stroke(
                                    rect.center(),
                                    10.0,
                                    Stroke::new(2.0, Color32::WHITE),
                                );
                            } else {
                                p.circle_stroke(
                                    rect.center(),
                                    8.5,
                                    Stroke::new(1.0, theme::BORDER_HAIRLINE),
                                );
                            }
                        }
                        if resp
                            .on_hover_text(tr_format!(
                                "Swatch #{0} (H {1} deg | S {2}%)",
                                idx + 1,
                                format_args!("{:.0}", sw.src_hue_deg),
                                format_args!("{:.0}", sw.src_sat * 100.0)
                            ))
                            .clicked()
                        {
                            state.selected_point_color = Some(idx);
                        }
                    }
                });

                if let Some(sel) = state.selected_point_color
                    && sel < recipe.point_colors.len()
                {
                    ui.add_space(4.0);
                    let mut remove_selected = false;
                    ui.horizontal(|ui| {
                        if ui
                            .checkbox(&mut recipe.point_colors[sel].enabled, tr("Enable"))
                            .changed()
                        {
                            out.changed = true;
                            out.committed = true;
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add(egui::Button::new(tr("Remove")).small()).clicked() {
                                remove_selected = true;
                            }
                        });
                    });

                    if remove_selected {
                        recipe.point_colors.remove(sel);
                        state.selected_point_color = if recipe.point_colors.is_empty() {
                            None
                        } else {
                            Some(sel.min(recipe.point_colors.len() - 1))
                        };
                        out.changed = true;
                        out.committed = true;
                    } else {
                        let sw = &mut recipe.point_colors[sel];
                        for (label, field, lo, hi, def) in [
                            (tr("Hue Shift"), &mut sw.hue_shift, -100.0, 100.0, 0.0),
                            (tr("Sat Shift"), &mut sw.sat_shift, -100.0, 100.0, 0.0),
                            (tr("Luma Shift"), &mut sw.luma_shift, -100.0, 100.0, 0.0),
                            (tr("Range"), &mut sw.range, 0.0, 100.0, 50.0),
                        ] {
                            let r = widgets::darkroom_slider(
                                ui,
                                label,
                                field,
                                lo..=hi,
                                def,
                                0,
                                "",
                                TrackStyle::Neutral,
                            );
                            out.apply_slider(r);
                        }
                        if ui
                            .checkbox(&mut sw.visualize_range, tr("Visualize Range"))
                            .changed()
                        {
                            out.changed = true;
                            out.committed = true;
                        }
                    }
                }
            } else {
                ui.add_space(2.0);
                ui.label(
                    egui::RichText::new(tr("Pick a color from the photo or add a swatch to target fine hue/sat/luma shifts."))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
            }
        },
    ) {
        recipe.point_colors = Default::default();
        out.changed = true;
        out.committed = true;
    }
}

pub(super) fn render_color_grading_section(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    out: &mut DevelopPanelOutput,
) {
    // 4. COLOR GRADING
    if studio_section(
        ui,
        state,
        "COLOR_GRADING",
        tr("Color Grading"),
        false,
        Some(recipe.color_grading != Default::default()),
        |ui, _state| {
            ui.columns(3, |cols| {
                let r0 = widgets::color_wheel_widget(
                    &mut cols[0],
                    tr("Shadows"),
                    &mut recipe.color_grading.shadows,
                );
                out.apply_slider(r0);

                let r1 = widgets::color_wheel_widget(
                    &mut cols[1],
                    tr("Midtones"),
                    &mut recipe.color_grading.midtones,
                );
                out.apply_slider(r1);

                let r2 = widgets::color_wheel_widget(
                    &mut cols[2],
                    tr("Highlights"),
                    &mut recipe.color_grading.highlights,
                );
                out.apply_slider(r2);
            });

            ui.add_space(4.0);
            let r = widgets::darkroom_slider(
                ui,
                tr("Blending"),
                &mut recipe.color_grading.blending,
                0.0..=100.0,
                50.0,
                0,
                "",
                TrackStyle::Neutral,
            );
            out.apply_slider(r);

            let r = widgets::darkroom_slider(
                ui,
                tr("Balance"),
                &mut recipe.color_grading.balance,
                -100.0..=100.0,
                0.0,
                0,
                "",
                TrackStyle::Neutral,
            );
            out.apply_slider(r);
        },
    ) {
        recipe.color_grading = Default::default();
        out.changed = true;
        out.committed = true;
    }
}

pub(super) fn render_bw_mix_section(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    out: &mut DevelopPanelOutput,
) {
    // 5. B&W MIX (default open when B&W enabled)
    let bw_enabled = recipe.bw.enabled;
    if studio_section(
        ui,
        state,
        "BW_MIX",
        tr("B&W Mix"),
        bw_enabled,
        Some(recipe.bw != Default::default()),
        |ui, _state| {
            if ui
                .checkbox(&mut recipe.bw.enabled, tr("Enable Black & White"))
                .changed()
            {
                out.changed = true;
                out.committed = true;
            }
            ui.add_space(2.0);
            ui.add_enabled_ui(recipe.bw.enabled, |ui| {
                for (i, val) in recipe.bw.mix.iter_mut().enumerate() {
                    let [r, g, b] = HslSettings::BAND_RGB[i];
                    let res = color_swatch_slider(
                        ui,
                        HslSettings::BAND_NAMES[i],
                        Color32::from_rgb(r, g, b),
                        val,
                    );
                    out.apply_slider(res);
                }
            });
        },
    ) {
        recipe.bw = Default::default();
        out.changed = true;
        out.committed = true;
    }
}

/// Converts a [`PointColorSwatch`] (`src_hue_deg`, `src_sat`, `src_luma`) into an approximate sRGB `Color32`.
fn point_swatch_color32(swatch: &PointColorSwatch) -> Color32 {
    let h = swatch.src_hue_deg.rem_euclid(360.0);
    let s = swatch.src_sat.clamp(0.0, 1.0);
    let l = swatch.src_luma.clamp(0.18, 0.82);
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let m = l - c * 0.5;
    let (r1, g1, b1) = match h {
        h if h < 60.0 => (c, x, 0.0),
        h if h < 120.0 => (x, c, 0.0),
        h if h < 180.0 => (0.0, c, x),
        h if h < 240.0 => (0.0, x, c),
        h if h < 300.0 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let to_u8 = |v: f32| ((v + m).clamp(0.0, 1.0) * 255.0).round() as u8;
    Color32::from_rgb(to_u8(r1), to_u8(g1), to_u8(b1))
}
