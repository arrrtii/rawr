//! Edit tab active Crop & Straighten banner and Section 1 (`Basic`: Treatment,
//! Camera Profile / Tone Mapper / 3D LUT / DCP, White Balance, Tone, Presence).

use super::EditTabCtx;
use super::edit_transform_effects::centered_crop_rect;
use super::sections::{basic_header, develop_accordion, reset_section};
use super::state::{ActiveCanvasTool, DevelopPanelOutput};
use super::toolbar::{InspectorIcon, icon_button};
use crate::i18n::tr;
use crate::theme;
use crate::widgets::{self, TrackStyle};
use egui::{Color32, CornerRadius, Sense, Stroke, Ui, Vec2};
use rawr_core::{CameraProfileId, EditRecipe, PhotoMetadata, ToneMapper};
use std::path::Path;

pub(super) fn render_crop_banner(
    ui: &mut Ui,
    recipe: &mut EditRecipe,
    metadata: Option<&PhotoMetadata>,
    active_tool: &mut ActiveCanvasTool,
    out: &mut DevelopPanelOutput,
) {
    // Inline Crop & Straighten bar whenever Crop tool is active
    if *active_tool == ActiveCanvasTool::Crop {
        let img_aspect = metadata
            .filter(|m| m.width > 0 && m.height > 0)
            .map(|m| m.width as f32 / m.height as f32)
            .unwrap_or(1.5);
        egui::Frame::new()
            .fill(theme::ACCENT_INDIGO.gamma_multiply(0.14))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(egui::Margin::symmetric(8, 6))
            .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO.gamma_multiply(0.65)))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(tr("CROP ACTIVE"))
                            .size(10.0)
                            .strong()
                            .color(Color32::WHITE),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    egui::RichText::new(tr("Done Crop"))
                                        .size(10.5)
                                        .color(Color32::WHITE),
                                )
                                .small()
                                .fill(theme::ACCENT_INDIGO),
                            )
                            .clicked()
                        {
                            *active_tool = ActiveCanvasTool::PanZoom;
                        }
                    });
                });
                ui.add_space(3.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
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
            });
        ui.add_space(3.0);
    }
}

pub(super) fn render_basic_section(ui: &mut Ui, ctx: &mut EditTabCtx<'_>) {
    let state = &mut *ctx.state;
    let recipe = &mut *ctx.recipe;
    let sidecar = ctx.sidecar;
    let metadata = ctx.metadata;
    let active_tool = &mut *ctx.active_tool;
    let has_lut = ctx.has_lut;
    let has_dcp = ctx.has_dcp;
    let out = &mut *ctx.out;

    // 1. Basic
    develop_accordion(ui, state, "BASIC", tr("Basic"), true, |ui, state| {
        ui.spacing_mut().button_padding = Vec2::new(4.0, 2.0);
        ui.spacing_mut().item_spacing.x = 6.0;
        let row_height = if ctx.compact { 16.0 } else { 20.0 };
        let icon_size = if ctx.compact { 20.0 } else { 22.0 };
        ui.spacing_mut().interact_size.y = row_height;
        let visible =
            |ui: &Ui, state: &super::DevelopPanelState, group: &str, label: &str, value: f32| {
                (!state.modified_only || value.abs() > 1e-5)
                    && (!state.pinned_only
                        || state.pinned_groups.contains(group)
                        || pinned(ui, label))
            };
        if !state.pinned_only && !state.modified_only {
            let (id, row) = ui.allocate_space(Vec2::new(ui.available_width(), row_height));
            let caption = row.with_max_x(row.left() + 68.);
            let treatment = tr("Treatment:");
            if widgets::paint_label(
                ui.painter(),
                caption,
                egui::Align2::RIGHT_CENTER,
                treatment,
                11.,
                theme::TEXT_MUTED,
            ) {
                ui.interact(caption, id.with("caption"), Sense::hover())
                    .on_hover_text(treatment);
            }
            let color_width = ((row.width() - 82.) / 3.).max(32.);
            for (bw, text, x, width) in [
                (false, tr("Color"), 74., color_width),
                (
                    true,
                    tr("Black & White"),
                    82. + color_width,
                    row.width() - 82. - color_width,
                ),
            ] {
                let rect = row
                    .with_min_x(row.left() + x)
                    .with_max_x(row.left() + x + width);
                let resp = ui
                    .interact(rect, id.with(bw), Sense::click())
                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                    .on_hover_text(tr("Toggle Black & White (V)"));
                let active = recipe.bw.enabled == bw;
                let col = if active {
                    Color32::WHITE
                } else if resp.hovered() || resp.has_focus() {
                    theme::TEXT_PRIMARY
                } else {
                    Color32::from_gray(142)
                };
                let elided = widgets::paint_label(
                    ui.painter(),
                    rect,
                    egui::Align2::CENTER_CENTER,
                    text,
                    11.,
                    col,
                );
                let resp = if elided {
                    resp.on_hover_text(text)
                } else {
                    resp
                };
                if resp.clicked() && !active {
                    recipe.bw.enabled = bw;
                    out.changed = true;
                    out.committed = true;
                }
            }
            ui.painter().vline(
                row.left() + 78. + color_width,
                row.shrink(5.).y_range(),
                Stroke::new(1., theme::TEXT_MUTED),
            );

            let drawer_id = ui.make_persistent_id("rawr_profile_drawer");
            let mut show_profiles = ui.data(|data| data.get_temp(drawer_id).unwrap_or(false));
            ui.horizontal(|ui| {
                let (id, label) = ui.allocate_space(Vec2::new(68., icon_size));
                let caption = tr("Profile:");
                if widgets::paint_label(
                    ui.painter(),
                    label,
                    egui::Align2::RIGHT_CENTER,
                    caption,
                    11.,
                    theme::TEXT_MUTED,
                ) {
                    ui.interact(label, id, Sense::hover())
                        .on_hover_text(caption);
                }
                let combo_w = (ui.available_width() - 28.0).max(80.0);
                let combo = egui::ComboBox::from_id_salt("rawr_camera_profile_combo")
                    .width(combo_w)
                    .wrap_mode(egui::TextWrapMode::Truncate)
                    .selected_text(
                        egui::RichText::new(tr(recipe.camera_profile.label())).size(11.0),
                    )
                    .show_ui(ui, |ui| {
                        for profile in CameraProfileId::ALL {
                            if ui
                                .selectable_value(
                                    &mut recipe.camera_profile,
                                    profile,
                                    tr(profile.label()),
                                )
                                .changed()
                            {
                                out.changed = true;
                                out.committed = true;
                            }
                        }
                    });
                if has_dcp {
                    combo.response.on_hover_text(tr(
                        "Custom .dcp profile is active and overrides built-in camera looks",
                    ));
                }
                let (id, icon) = ui.allocate_space(Vec2::splat(icon_size));
                if icon_button(
                    ui,
                    icon,
                    id,
                    InspectorIcon::Profiles,
                    show_profiles,
                    tr("Profile options, tone mapper, 3D LUT and DCP"),
                )
                .clicked()
                {
                    show_profiles = !show_profiles;
                    ui.data_mut(|data| data.insert_temp(drawer_id, show_profiles));
                }
            });
            if show_profiles {
                ui.scope(|ui| {
                    ui.spacing_mut().item_spacing.y = 4.0;
                    if has_dcp {
                        ui.label(
                            egui::RichText::new(tr("Custom .dcp overrides built-in camera looks"))
                                .size(9.5)
                                .italics()
                                .color(theme::TEXT_MUTED),
                        );
                    }
                    ui.add_space(3.0);
                    ui.horizontal_wrapped(|ui| {
                        for mapper in ToneMapper::ALL {
                            let selected = recipe.tone_mapper == mapper;
                            if ui.selectable_label(selected, tr(mapper.label())).clicked()
                                && !selected
                            {
                                recipe.tone_mapper = mapper;
                                out.changed = true;
                                out.committed = true;
                            }
                        }
                    });

                    ui.add_space(4.0);
                    // 3D LUT (.cube)
                    let lut_loaded = has_lut || recipe.lut_path.is_some();
                    let lut_name = recipe
                        .lut_path
                        .as_deref()
                        .and_then(|p| Path::new(p).file_name().and_then(|s| s.to_str()))
                        .unwrap_or(if has_lut {
                            tr("Loaded .cube")
                        } else {
                            tr("None")
                        });
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(tr("3D LUT:"))
                                .size(11.0)
                                .color(theme::TEXT_MUTED),
                        );
                        ui.add_sized(
                            [ui.available_width() - 128., 18.],
                            egui::Label::new(egui::RichText::new(lut_name).size(11.).color(
                                if lut_loaded {
                                    theme::TEXT_PRIMARY
                                } else {
                                    theme::TEXT_MUTED
                                },
                            ))
                            .truncate(),
                        )
                        .on_hover_text(lut_name);
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add_enabled(lut_loaded, egui::Button::new(tr("Clear")).small())
                                .clicked()
                            {
                                out.clear_lut_requested = true;
                            }
                            if ui
                                .add(egui::Button::new(tr("Load .cube")).small())
                                .clicked()
                            {
                                out.load_lut_requested = true;
                            }
                        });
                    });
                    if lut_loaded {
                        let r = widgets::darkroom_slider(
                            ui,
                            tr("LUT Strength"),
                            &mut recipe.lut_strength,
                            0.0..=100.0,
                            100.0,
                            0,
                            "%",
                            TrackStyle::Neutral,
                        );
                        out.apply_slider(r);
                    }

                    // Camera Profile (.dcp)
                    let dcp_loaded = has_dcp || recipe.dcp_path.is_some();
                    let dcp_name = recipe
                        .dcp_path
                        .as_deref()
                        .and_then(|p| Path::new(p).file_name().and_then(|s| s.to_str()))
                        .unwrap_or(if has_dcp {
                            tr("Loaded .dcp")
                        } else {
                            tr("Camera Std")
                        });
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(tr("DCP:"))
                                .size(11.0)
                                .color(theme::TEXT_MUTED),
                        );
                        ui.add_sized(
                            [ui.available_width() - 128., 18.],
                            egui::Label::new(egui::RichText::new(dcp_name).size(11.).color(
                                if dcp_loaded {
                                    theme::TEXT_PRIMARY
                                } else {
                                    theme::TEXT_MUTED
                                },
                            ))
                            .truncate(),
                        )
                        .on_hover_text(dcp_name);
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add_enabled(dcp_loaded, egui::Button::new(tr("Clear")).small())
                                .clicked()
                            {
                                out.clear_dcp_requested = true;
                            }
                            if ui.add(egui::Button::new(tr("Load .dcp")).small()).clicked() {
                                out.load_dcp_requested = true;
                            }
                        });
                    });
                });
            }
        }
        let wb = "White Balance";
        if visible(ui, state, wb, "Temp", recipe.temperature)
            || visible(ui, state, wb, "Tint", recipe.tint)
        {
            ui.horizontal(|ui| {
                let active = *active_tool == ActiveCanvasTool::WbEyedropper;
                let (id, icon) = ui.allocate_space(Vec2::splat(icon_size));
                if icon_button(
                    ui,
                    icon,
                    id,
                    InspectorIcon::Dropper,
                    active,
                    tr("White Balance Eyedropper (W) - click a neutral gray area on the photo"),
                )
                .clicked()
                {
                    *active_tool = if active {
                        ActiveCanvasTool::PanZoom
                    } else {
                        ActiveCanvasTool::WbEyedropper
                    };
                }
                let (id, label) = ui.allocate_space(Vec2::new(62. - icon_size, icon_size));
                let caption = tr("WB:");
                if widgets::paint_label(
                    ui.painter(),
                    label,
                    egui::Align2::RIGHT_CENTER,
                    caption,
                    11.,
                    theme::TEXT_MUTED,
                ) {
                    ui.interact(label, id, Sense::hover())
                        .on_hover_text(caption);
                }
                // The recipe stores relative shifts from the decoded white balance, not Kelvin.
                let presets = [
                    ("As Shot", 0.0, 0.0),
                    ("Daylight", 5.0, 0.0),
                    ("Cloudy", 12.0, 2.0),
                    ("Shade", 20.0, 4.0),
                    ("Tungsten", -30.0, 0.0),
                    ("Fluorescent", -15.0, 15.0),
                ];
                let selected = presets
                    .iter()
                    .find(|&&(_, temp, tint)| (recipe.temperature, recipe.tint) == (temp, tint))
                    .map_or("Custom", |&(name, _, _)| name);
                // Let the user return to a manual balance after auditioning presets.
                let custom_id = ui.make_persistent_id((
                    "rawr_custom_wb",
                    metadata.map(|m| (&m.path, &m.display_name)),
                    &sidecar.active_copy_id,
                ));
                let custom = ui.data(|data| data.get_temp::<(f32, f32)>(custom_id));
                egui::ComboBox::from_id_salt("rawr_wb_preset")
                    .wrap_mode(egui::TextWrapMode::Truncate)
                    .width((ui.available_width() - 147.).max(60.))
                    .selected_text(egui::RichText::new(tr(selected)).size(11.0))
                    .show_ui(ui, |ui| {
                        if ui
                            .add_enabled(
                                custom.is_some() || selected == "Custom",
                                egui::Button::selectable(selected == "Custom", tr("Custom")),
                            )
                            .on_disabled_hover_text(tr(
                                "Adjust Temp or Tint to set a custom balance",
                            ))
                            .clicked()
                            && selected != "Custom"
                            && let Some((temp, tint)) = custom
                        {
                            recipe.temperature = temp;
                            recipe.tint = tint;
                            out.changed = true;
                            out.committed = true;
                        }
                        for (name, temp, tint) in presets {
                            if ui.selectable_label(name == selected, tr(name)).clicked()
                                && name != selected
                            {
                                if selected == "Custom" {
                                    ui.data_mut(|data| {
                                        data.insert_temp(
                                            custom_id,
                                            (recipe.temperature, recipe.tint),
                                        )
                                    });
                                }
                                recipe.temperature = temp;
                                recipe.tint = tint;
                                out.changed = true;
                                out.committed = true;
                            }
                        }
                    })
                    .response
                    .on_hover_text(tr(
                        "White balance shifts relative to As Shot. Adjust Temp or Tint for Custom.",
                    ));
                if basic_header(
                    ui,
                    state,
                    wb,
                    recipe.temperature != 0. || recipe.tint != 0.,
                    out,
                ) {
                    reset_section(recipe, wb);
                }
            });
            let mut rows = [
                (
                    "Temp",
                    &mut recipe.temperature,
                    TrackStyle::Gradient(
                        Color32::from_rgb(56, 130, 224),
                        Color32::from_rgb(235, 180, 62),
                    ),
                ),
                (
                    "Tint",
                    &mut recipe.tint,
                    TrackStyle::Gradient(
                        Color32::from_rgb(86, 162, 108),
                        Color32::from_rgb(181, 100, 161),
                    ),
                ),
            ];
            rows.sort_by_key(|r| !pinned(ui, r.0));
            for (label, field, track) in rows {
                if visible(ui, state, wb, label, *field) {
                    row(ui, out, label, field, track);
                }
            }
        }

        for group in ["Tone", "Presence"] {
            let tone = group == "Tone";
            let mut rows = if tone {
                vec![
                    ("Exposure", &mut recipe.exposure, TrackStyle::Neutral),
                    ("Contrast", &mut recipe.contrast, TrackStyle::Neutral),
                    ("Highlights", &mut recipe.highlights, TrackStyle::Neutral),
                    ("Shadows", &mut recipe.shadows, TrackStyle::Neutral),
                    ("Whites", &mut recipe.whites, TrackStyle::Neutral),
                    ("Blacks", &mut recipe.blacks, TrackStyle::Neutral),
                ]
            } else {
                vec![
                    ("Texture", &mut recipe.texture, TrackStyle::Neutral),
                    ("Clarity", &mut recipe.clarity, TrackStyle::Neutral),
                    ("Dehaze", &mut recipe.dehaze, TrackStyle::Neutral),
                    (
                        "Vibrance",
                        &mut recipe.vibrance,
                        TrackStyle::Gradient(
                            Color32::from_rgb(90, 130, 143),
                            Color32::from_rgb(182, 146, 97),
                        ),
                    ),
                    (
                        "Saturation",
                        &mut recipe.saturation,
                        TrackStyle::Gradient(
                            Color32::from_rgb(106, 116, 135),
                            Color32::from_rgb(190, 107, 124),
                        ),
                    ),
                ]
            };
            let edited = rows.iter().any(|r| *r.1 != 0.);
            rows.retain(|(label, v, _)| visible(ui, state, group, label, **v));
            if rows.is_empty() {
                continue;
            }
            if basic_header(ui, state, group, edited, out) {
                drop(rows);
                reset_section(recipe, group);
                continue;
            }
            rows.sort_by_key(|r| !pinned(ui, r.0));
            for (label, field, track) in rows {
                row(ui, out, label, field, track);
            }
        }
    });
}

fn pinned(ui: &Ui, label: &str) -> bool {
    ui.data(|d| d.get_temp::<bool>(egui::Id::unique(("slider_pin", tr(label)))))
        .unwrap_or(false)
}

fn row(
    ui: &mut Ui,
    out: &mut super::DevelopPanelOutput,
    label: &str,
    field: &mut f32,
    track: TrackStyle,
) {
    let (range, dec, suffix) = if label == "Exposure" {
        (-5.0..=5.0, 2, " EV")
    } else {
        (-100.0..=100.0, 0, "")
    };
    ui.push_id(label, |ui| {
        out.apply_slider(widgets::darkroom_slider(
            ui,
            tr(label),
            field,
            range,
            0.,
            dec,
            suffix,
            track,
        ));
    });
}
