//! Edit tab Transform & Geometry, Effects (Vignette & Film Grain),
//! Camera Calibration, and utility actions.

use super::sections::{color_swatch_slider, studio_section};
use super::state::{ActiveCanvasTool, DevelopPanelOutput, DevelopPanelState};
use crate::i18n::tr;
use crate::theme;
use crate::widgets::{self, TrackStyle};
use egui::{Color32, Ui};
use rawr_core::{EditRecipe, GeometrySettings, PhotoMetadata};

pub(super) fn render_transform_section(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    metadata: Option<&PhotoMetadata>,
    active_tool: &mut ActiveCanvasTool,
    out: &mut DevelopPanelOutput,
) {
    // 8. TRANSFORM (auto-expands when Crop or Guided Upright tool is active)
    let crop_active =
        *active_tool == ActiveCanvasTool::Crop || *active_tool == ActiveCanvasTool::GuidedUpright;
    if studio_section(
        ui,
        state,
        "TRANSFORM",
        tr("Transform"),
        crop_active,
        Some(recipe.geometry != Default::default()),
        |ui, _state| {
            // Crop tool + aspect presets
            ui.horizontal(|ui| {
                let cropping = *active_tool == ActiveCanvasTool::Crop;
                let btn = egui::Button::new(
                    egui::RichText::new(if cropping {
                        tr("Done Crop")
                    } else {
                        tr("Crop Tool")
                    })
                    .size(11.0)
                    .color(if cropping {
                        Color32::WHITE
                    } else {
                        theme::TEXT_PRIMARY
                    }),
                )
                .small()
                .fill(if cropping {
                    theme::ACCENT_INDIGO
                } else {
                    theme::BG_SURFACE
                });
                if ui.add(btn).clicked() {
                    *active_tool = if cropping {
                        ActiveCanvasTool::PanZoom
                    } else {
                        ActiveCanvasTool::Crop
                    };
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let geom_modified = recipe.geometry != GeometrySettings::default();
                    if ui
                        .add_enabled(geom_modified, egui::Button::new(tr("Reset Geom")).small())
                        .clicked()
                    {
                        recipe.geometry = GeometrySettings::default();
                        out.changed = true;
                        out.committed = true;
                    }
                });
            });

            ui.add_space(3.0);
            // Auto Upright + Guided Upright controls
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add(egui::Button::new(tr("Auto Upright")).small())
                    .on_hover_text(tr(
                        "Automatically detect vertical/horizontal lines and level perspective",
                    ))
                    .clicked()
                {
                    out.run_auto_upright = true;
                }

                let guided_active = *active_tool == ActiveCanvasTool::GuidedUpright;
                let guided_btn = egui::Button::new(
                    egui::RichText::new(if guided_active {
                        tr("Guided Upright (Active)")
                    } else {
                        tr("Guided Upright")
                    })
                    .size(10.5)
                    .color(if guided_active {
                        Color32::WHITE
                    } else {
                        theme::TEXT_PRIMARY
                    }),
                )
                .small()
                .fill(if guided_active {
                    theme::ACCENT_INDIGO
                } else {
                    theme::BG_CONTROL
                });
                if ui
                    .add(guided_btn)
                    .on_hover_text(tr(
                        "Draw 2-4 reference lines along straight architectural edges",
                    ))
                    .clicked()
                {
                    *active_tool = if guided_active {
                        ActiveCanvasTool::PanZoom
                    } else {
                        ActiveCanvasTool::GuidedUpright
                    };
                }
            });

            if !recipe.geometry.upright_guides.is_empty() {
                ui.add_space(2.0);
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(tr_format!(
                            "{0} guide(s)",
                            recipe.geometry.upright_guides.len()
                        ))
                        .size(10.0)
                        .color(theme::TEXT_MUTED),
                    );
                    if ui
                        .add_enabled(
                            recipe.geometry.upright_guides.len() >= 2,
                            egui::Button::new(
                                egui::RichText::new(tr("Apply Guides")).color(Color32::WHITE),
                            )
                            .small()
                            .fill(theme::ACCENT_INDIGO),
                        )
                        .clicked()
                    {
                        out.solve_guided_upright = true;
                    }
                    if ui.add(egui::Button::new(tr("Clear")).small()).clicked() {
                        recipe.geometry.upright_guides.clear();
                        out.changed = true;
                        out.committed = true;
                    }
                });
            }

            ui.add_space(2.0);
            let img_aspect = metadata
                .filter(|m| m.width > 0 && m.height > 0)
                .map(|m| m.width as f32 / m.height as f32)
                .unwrap_or(1.5);
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    egui::RichText::new(tr("Aspect:"))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                for (label, target_ratio) in [
                    (tr("Full"), None),
                    ("3:2", Some(3.0 / 2.0)),
                    ("16:9", Some(16.0 / 9.0)),
                    ("4:5", Some(4.0 / 5.0)),
                    ("1:1", Some(1.0)),
                ] {
                    if ui.add(egui::Button::new(label).small()).clicked() {
                        recipe.geometry.crop_rect = match target_ratio {
                            None => [0.0, 0.0, 1.0, 1.0],
                            Some(ratio) => centered_crop_rect(img_aspect, ratio),
                        };
                        out.changed = true;
                        out.committed = true;
                    }
                }
            });

            let r = widgets::darkroom_slider(
                ui,
                tr("Straighten"),
                &mut recipe.geometry.straighten_deg,
                -45.0..=45.0,
                0.0,
                1,
                " deg",
                TrackStyle::Neutral,
            );
            out.apply_slider(r);

            // Rotate 90 deg CW/CCW & Flip H/V
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add(egui::Button::new(tr("90 deg CCW")).small())
                    .clicked()
                {
                    recipe.geometry.rotate_90 = (recipe.geometry.rotate_90 + 3) % 4;
                    out.changed = true;
                    out.committed = true;
                }
                if ui.add(egui::Button::new(tr("90 deg CW")).small()).clicked() {
                    recipe.geometry.rotate_90 = (recipe.geometry.rotate_90 + 1) % 4;
                    out.changed = true;
                    out.committed = true;
                }
                if ui
                    .selectable_label(recipe.geometry.flip_h, tr("Flip H"))
                    .clicked()
                {
                    recipe.geometry.flip_h = !recipe.geometry.flip_h;
                    out.changed = true;
                    out.committed = true;
                }
                if ui
                    .selectable_label(recipe.geometry.flip_v, tr("Flip V"))
                    .clicked()
                {
                    recipe.geometry.flip_v = !recipe.geometry.flip_v;
                    out.changed = true;
                    out.committed = true;
                }
            });

            // Upright Perspective controls
            for (label, field, lo, hi, def, suf) in [
                (
                    tr("Perspective Vertical"),
                    &mut recipe.geometry.perspective_v,
                    -100.0,
                    100.0,
                    0.0,
                    "",
                ),
                (
                    tr("Perspective Horizontal"),
                    &mut recipe.geometry.perspective_h,
                    -100.0,
                    100.0,
                    0.0,
                    "",
                ),
                (
                    tr("Perspective Aspect"),
                    &mut recipe.geometry.perspective_aspect,
                    -100.0,
                    100.0,
                    0.0,
                    "",
                ),
                (
                    tr("Perspective Scale"),
                    &mut recipe.geometry.perspective_scale,
                    50.0,
                    150.0,
                    100.0,
                    "%",
                ),
            ] {
                let r = widgets::darkroom_slider(
                    ui,
                    label,
                    field,
                    lo..=hi,
                    def,
                    0,
                    suf,
                    TrackStyle::Neutral,
                );
                out.apply_slider(r);
            }
        },
    ) {
        recipe.geometry = Default::default();
        out.changed = true;
        out.committed = true;
    }
}

pub(super) fn render_effects_section(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    out: &mut DevelopPanelOutput,
) {
    // 9. EFFECTS
    if studio_section(
        ui,
        state,
        "EFFECTS",
        tr("Effects"),
        false,
        Some(recipe.effects != Default::default()),
        |ui, _state| {
            for (label, field, lo, hi, def) in [
                (
                    tr("Post-Crop Vignette"),
                    &mut recipe.effects.vignette_amount,
                    -100.0,
                    100.0,
                    0.0,
                ),
                (
                    tr("Vignette Midpoint"),
                    &mut recipe.effects.vignette_midpoint,
                    0.0,
                    100.0,
                    50.0,
                ),
                (
                    tr("Vignette Feather"),
                    &mut recipe.effects.vignette_feather,
                    0.0,
                    100.0,
                    50.0,
                ),
                (
                    tr("Film Grain"),
                    &mut recipe.effects.grain_amount,
                    0.0,
                    100.0,
                    0.0,
                ),
                (
                    tr("Grain Size"),
                    &mut recipe.effects.grain_size,
                    0.0,
                    100.0,
                    25.0,
                ),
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
        },
    ) {
        recipe.effects = Default::default();
        out.changed = true;
        out.committed = true;
    }
}

pub(super) fn render_calibration_section(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    out: &mut DevelopPanelOutput,
) {
    // 10. CALIBRATION
    if studio_section(
        ui,
        state,
        "CALIBRATION",
        tr("Calibration"),
        false,
        Some(recipe.calibration != Default::default()),
        |ui, _state| {
            let r = widgets::darkroom_slider(
                ui,
                tr("Shadows Tint"),
                &mut recipe.calibration.shadows_tint,
                -100.0..=100.0,
                0.0,
                0,
                "",
                TrackStyle::Gradient(
                    Color32::from_rgb(66, 188, 108),
                    Color32::from_rgb(208, 78, 184),
                ),
            );
            out.apply_slider(r);
            ui.add_space(2.0);
            for (label, field, col) in [
                (
                    tr("Red Hue"),
                    &mut recipe.calibration.red_hue,
                    Color32::from_rgb(235, 68, 68),
                ),
                (
                    tr("Red Sat"),
                    &mut recipe.calibration.red_sat,
                    Color32::from_rgb(235, 68, 68),
                ),
                (
                    tr("Green Hue"),
                    &mut recipe.calibration.green_hue,
                    Color32::from_rgb(68, 198, 92),
                ),
                (
                    tr("Green Sat"),
                    &mut recipe.calibration.green_sat,
                    Color32::from_rgb(68, 198, 92),
                ),
                (
                    tr("Blue Hue"),
                    &mut recipe.calibration.blue_hue,
                    Color32::from_rgb(66, 132, 245),
                ),
                (
                    tr("Blue Sat"),
                    &mut recipe.calibration.blue_sat,
                    Color32::from_rgb(66, 132, 245),
                ),
            ] {
                let r = color_swatch_slider(ui, label, col, field);
                out.apply_slider(r);
            }
        },
    ) {
        recipe.calibration = Default::default();
        out.changed = true;
        out.committed = true;
    }
}

pub(super) fn render_utility_actions(ui: &mut Ui, out: &mut DevelopPanelOutput) {
    // Utility Actions
    ui.add_space(6.0);
    ui.separator();
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        if ui
            .button(tr("Copy Settings"))
            .on_hover_text(tr("Copy current adjustments to clipboard"))
            .clicked()
        {
            out.copy_settings = true;
        }
        if ui
            .add(
                egui::Button::new(egui::RichText::new(tr("Export...")).color(Color32::WHITE))
                    .fill(theme::ACCENT_INDIGO),
            )
            .clicked()
        {
            out.export_requested = true;
        }
        if ui
            .button(tr("Reload WGSL"))
            .on_hover_text(format!(
                "{} ({})",
                tr("Hot-reload shaders/*.wgsl from disk"),
                ui.ctx().format_shortcut(&egui::KeyboardShortcut::new(
                    egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
                    egui::Key::F5
                ))
            ))
            .clicked()
        {
            out.reload_shaders_requested = true;
        }
    });
}

pub(super) fn centered_crop_rect(image_aspect: f32, target_ratio: f32) -> [f32; 4] {
    if target_ratio <= 0.0 || image_aspect <= 0.0 {
        return [0.0, 0.0, 1.0, 1.0];
    }
    if target_ratio > image_aspect {
        // Wider than image -> full width, crop height
        let norm_h = (image_aspect / target_ratio).clamp(0.1, 1.0);
        let pad_y = (1.0 - norm_h) * 0.5;
        [0.0, pad_y, 1.0, 1.0 - pad_y]
    } else {
        // Taller than image -> full height, crop width
        let norm_w = (target_ratio / image_aspect).clamp(0.1, 1.0);
        let pad_x = (1.0 - norm_w) * 0.5;
        [pad_x, 0.0, 1.0 - pad_x, 1.0]
    }
}
