use super::ComposeViewOutput;
use crate::i18n::tr;
use crate::theme;
use crate::widgets::{self, TrackStyle};
use egui::{Color32, FontId, RichText, Ui};
use rawr_core::{BuiltinSkyPreset, SkyReplacementSpec, TextAlign, TextLayerSpec, VectorShapeKind};

pub(super) fn render_text_editor(ui: &mut Ui, spec: &mut TextLayerSpec) -> (bool, bool) {
    let mut changed = false;
    let mut committed = false;

    let edit = egui::TextEdit::multiline(&mut spec.text)
        .desired_rows(2)
        .desired_width(ui.available_width())
        .font(FontId::proportional(11.0));
    changed |= ui.add(edit).changed();

    // Real Font Family / Bold / Italic controls
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.label(
            RichText::new(tr("Font"))
                .size(10.5)
                .color(theme::TEXT_MUTED),
        );
        let cur_family = if spec.font_family.is_empty() {
            "Sans"
        } else {
            spec.font_family.as_str()
        };
        egui::ComboBox::from_id_salt("rawr_compose_font_family")
            .selected_text(tr(cur_family))
            .width(66.0)
            .show_ui(ui, |ui| {
                for fam in ["Sans", "Serif", "Mono"] {
                    if ui
                        .selectable_label(spec.font_family.eq_ignore_ascii_case(fam), tr(fam))
                        .clicked()
                    {
                        spec.font_family = fam.to_owned();
                        changed = true;
                        committed = true;
                    }
                }
            });
        if ui.checkbox(&mut spec.bold, tr("Bold")).changed() {
            changed = true;
            committed = true;
        }
        if ui.checkbox(&mut spec.italic, tr("Italic")).changed() {
            changed = true;
            committed = true;
        }
    });

    let r = widgets::darkroom_slider(
        ui,
        tr("Size"),
        &mut spec.font_size_px,
        8.0..=260.0,
        48.0,
        0,
        "px",
        TrackStyle::Neutral,
    );
    changed |= r.changed;
    committed |= r.committed;
    let r = widgets::darkroom_slider(
        ui,
        tr("Tracking"),
        &mut spec.letter_spacing,
        -8.0..=32.0,
        0.0,
        1,
        "px",
        TrackStyle::Neutral,
    );
    changed |= r.changed;
    committed |= r.committed;

    ui.horizontal(|ui| {
        ui.label(
            RichText::new(tr("Align"))
                .size(10.5)
                .color(theme::TEXT_MUTED),
        );
        for align in TextAlign::ALL {
            if ui
                .selectable_label(spec.align == align, tr(align.label()))
                .clicked()
            {
                spec.align = align;
                changed = true;
                committed = true;
            }
        }
    });

    ui.horizontal(|ui| {
        ui.label(
            RichText::new(tr("Fill"))
                .size(10.5)
                .color(theme::TEXT_MUTED),
        );
        changed |= ui
            .color_edit_button_rgba_unmultiplied(&mut spec.color_rgba)
            .changed();
        ui.label(
            RichText::new(tr("Stroke"))
                .size(10.5)
                .color(theme::TEXT_MUTED),
        );
        changed |= ui
            .color_edit_button_rgba_unmultiplied(&mut spec.stroke_color_rgba)
            .changed();
        ui.label(
            RichText::new(tr("Shdw"))
                .size(10.5)
                .color(theme::TEXT_MUTED),
        );
        changed |= ui
            .color_edit_button_rgba_unmultiplied(&mut spec.shadow_color_rgba)
            .changed();
    });

    let r = widgets::darkroom_slider(
        ui,
        tr("Stroke W"),
        &mut spec.stroke_width_px,
        0.0..=24.0,
        0.0,
        1,
        "px",
        TrackStyle::Neutral,
    );
    changed |= r.changed;
    committed |= r.committed;
    let r = widgets::darkroom_slider(
        ui,
        tr("Shdw X"),
        &mut spec.shadow_offset_px[0],
        -32.0..=32.0,
        0.0,
        0,
        "px",
        TrackStyle::Neutral,
    );
    changed |= r.changed;
    committed |= r.committed;
    let r = widgets::darkroom_slider(
        ui,
        tr("Shdw Y"),
        &mut spec.shadow_offset_px[1],
        -32.0..=32.0,
        0.0,
        0,
        "px",
        TrackStyle::Neutral,
    );
    changed |= r.changed;
    committed |= r.committed;

    (changed, committed)
}

pub(super) fn render_shape_editor(
    ui: &mut Ui,
    kind: &mut VectorShapeKind,
    fill_rgba: &mut [f32; 4],
    stroke_rgba: &mut [f32; 4],
    stroke_width_px: &mut f32,
) -> (bool, bool) {
    let mut changed = false;
    let mut committed = false;

    if let VectorShapeKind::CustomPath(path) = kind {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(tr_format!("Bezier Path ({0} anchors)", path.anchors.len()))
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            );
            if ui.checkbox(&mut path.closed, tr("Closed")).changed() {
                changed = true;
                committed = true;
            }
        });
    } else {
        let mut kind_idx = match kind {
            VectorShapeKind::Rectangle { .. } => 0usize,
            VectorShapeKind::Ellipse => 1,
            VectorShapeKind::Line { .. } => 2,
            VectorShapeKind::CustomPath(_) => 3,
        };
        let labels = [tr("Rectangle"), tr("Ellipse"), tr("Line")];
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(tr("Shape"))
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            );
            egui::ComboBox::from_id_salt("rawr_compose_prop_shape")
                .selected_text(labels[kind_idx.min(2)])
                .width(120.0)
                .show_ui(ui, |ui| {
                    for (i, lbl) in labels.iter().enumerate() {
                        if ui.selectable_value(&mut kind_idx, i, *lbl).changed() {
                            *kind = match kind_idx {
                                1 => VectorShapeKind::Ellipse,
                                2 => VectorShapeKind::Line {
                                    thickness_px: 4.0,
                                    start_uv: [0.15, 0.5],
                                    end_uv: [0.85, 0.5],
                                },
                                _ => VectorShapeKind::Rectangle {
                                    corner_radius_uv: 0.04,
                                },
                            };
                            changed = true;
                            committed = true;
                        }
                    }
                });
        });

        match kind {
            VectorShapeKind::Rectangle { corner_radius_uv } => {
                let r = widgets::darkroom_slider(
                    ui,
                    tr("Corner"),
                    corner_radius_uv,
                    0.0..=0.5,
                    0.04,
                    2,
                    "",
                    TrackStyle::Neutral,
                );
                changed |= r.changed;
                committed |= r.committed;
            }
            VectorShapeKind::Line { thickness_px, .. } => {
                let r = widgets::darkroom_slider(
                    ui,
                    tr("Thick"),
                    thickness_px,
                    1.0..=40.0,
                    4.0,
                    1,
                    "px",
                    TrackStyle::Neutral,
                );
                changed |= r.changed;
                committed |= r.committed;
            }
            VectorShapeKind::Ellipse | VectorShapeKind::CustomPath(_) => {}
        }
    }

    ui.horizontal(|ui| {
        ui.label(
            RichText::new(tr("Fill"))
                .size(10.5)
                .color(theme::TEXT_MUTED),
        );
        changed |= ui.color_edit_button_rgba_unmultiplied(fill_rgba).changed();
        ui.label(
            RichText::new(tr("Stroke"))
                .size(10.5)
                .color(theme::TEXT_MUTED),
        );
        changed |= ui
            .color_edit_button_rgba_unmultiplied(stroke_rgba)
            .changed();
    });
    let r = widgets::darkroom_slider(
        ui,
        tr("Stroke W"),
        stroke_width_px,
        0.0..=32.0,
        3.0,
        1,
        "px",
        TrackStyle::Neutral,
    );
    changed |= r.changed;
    committed |= r.committed;

    (changed, committed)
}

pub(super) fn render_sky_editor(
    ui: &mut Ui,
    spec: &mut SkyReplacementSpec,
    layer_id: &str,
    out: &mut ComposeViewOutput,
) -> (bool, bool) {
    let mut changed = false;
    let mut committed = false;

    ui.horizontal(|ui| {
        ui.label(RichText::new(tr("Sky")).size(10.5).color(theme::TEXT_MUTED));
        egui::ComboBox::from_id_salt("rawr_compose_sky_preset")
            .selected_text(tr(spec.builtin_sky.label()))
            .width(120.0)
            .show_ui(ui, |ui| {
                for preset in BuiltinSkyPreset::ALL {
                    if ui
                        .selectable_value(&mut spec.builtin_sky, preset, tr(preset.label()))
                        .changed()
                    {
                        changed = true;
                        committed = true;
                    }
                }
            });
        if ui
            .small_button(tr("AI Sky"))
            .on_hover_text(tr("Generate AI Sky mask & apply selected preset"))
            .clicked()
        {
            out.request_ai_sky_replacement = Some(spec.builtin_sky);
        }
    });

    ui.horizontal(|ui| {
        if ui
            .small_button(tr("Load Sky Image..."))
            .on_hover_text(tr("Pick a custom sky image file"))
            .clicked()
        {
            out.pick_custom_sky_for_layer = Some(layer_id.to_owned());
        }
        if spec.custom_sky_path.is_some() && ui.small_button(tr("Clear")).clicked() {
            spec.custom_sky_path = None;
            changed = true;
            committed = true;
        }
    });

    if let Some(custom) = &spec.custom_sky_path {
        let fname = custom
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| custom.display().to_string());
        ui.label(
            RichText::new(tr_format!("Custom: {0}", fname))
                .size(10.0)
                .color(theme::TEXT_MUTED),
        );
    }

    for (lbl, v, range, def) in [
        (tr("Horizon"), &mut spec.horizon_shift_uv, -0.45..=0.45, 0.0),
        (tr("Edge Fade"), &mut spec.edge_fade, 0.0..=1.0, 0.25),
        (tr("FG Match"), &mut spec.foreground_match, 0.0..=1.0, 0.5),
        (tr("Bright"), &mut spec.brightness, -0.5..=0.5, 0.0),
    ] {
        let r = widgets::darkroom_slider(ui, lbl, v, range, def, 2, "", TrackStyle::Neutral);
        changed |= r.changed;
        committed |= r.committed;
    }
    let r = widgets::darkroom_slider(
        ui,
        tr("Temp"),
        &mut spec.temperature_shift,
        -1.0..=1.0,
        0.0,
        2,
        "",
        TrackStyle::Gradient(
            Color32::from_rgb(70, 140, 230),
            Color32::from_rgb(235, 165, 70),
        ),
    );
    changed |= r.changed;
    committed |= r.committed;
    if ui
        .checkbox(&mut spec.flip_horizontal, tr("Flip Horizontal"))
        .changed()
    {
        changed = true;
        committed = true;
    }
    (changed, committed)
}
