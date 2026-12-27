use super::ComposeViewOutput;
use super::inspector_curves_gradient::{
    render_curves_adjustment_editor, render_gradient_map_adjustment_editor,
};
use crate::i18n::tr;
use crate::theme;
use crate::widgets::{self, TrackStyle};
use egui::{Color32, RichText, Ui};
use rawr_core::ComposeAdjustment;

#[allow(clippy::too_many_arguments)]
pub(super) fn render_adjustment_editor(
    ui: &mut Ui,
    adj: &mut ComposeAdjustment,
    layer_id: &str,
    cb_zone: &mut usize,
    curves_channel: &mut usize,
    curves_drag_idx: &mut Option<usize>,
    cm_tab: &mut usize,
    out: &mut ComposeViewOutput,
) -> (bool, bool) {
    let mut changed = false;
    let mut committed = false;

    match adj {
        ComposeAdjustment::BrightnessContrast {
            brightness,
            contrast,
        } => {
            let r = widgets::darkroom_slider(
                ui,
                tr("Bright"),
                brightness,
                -1.0..=1.0,
                0.0,
                2,
                "",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
            let r = widgets::darkroom_slider(
                ui,
                tr("Contrast"),
                contrast,
                -1.0..=1.5,
                0.0,
                2,
                "",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
        }
        ComposeAdjustment::HueSaturation {
            hue_deg,
            saturation,
            lightness,
        } => {
            let r = widgets::darkroom_slider(
                ui,
                tr("Hue"),
                hue_deg,
                -180.0..=180.0,
                0.0,
                0,
                "d",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
            let r = widgets::darkroom_slider(
                ui,
                tr("Sat"),
                saturation,
                -1.0..=1.5,
                0.0,
                2,
                "",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
            let r = widgets::darkroom_slider(
                ui,
                tr("Light"),
                lightness,
                -1.0..=1.0,
                0.0,
                2,
                "",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
        }
        ComposeAdjustment::ColorBalance {
            shadows_rgb,
            midtones_rgb,
            highlights_rgb,
        } => {
            ui.horizontal(|ui| {
                for (i, lbl) in [
                    (0, tr("Shadows")),
                    (1, tr("Midtones")),
                    (2, tr("Highlights")),
                ] {
                    ui.selectable_value(cb_zone, i, lbl);
                }
            });
            let target = match *cb_zone {
                0 => shadows_rgb,
                2 => highlights_rgb,
                _ => midtones_rgb,
            };
            let r = widgets::darkroom_slider(
                ui,
                tr("Cyan/Red"),
                &mut target[0],
                -1.0..=1.0,
                0.0,
                2,
                "",
                TrackStyle::Gradient(
                    Color32::from_rgb(60, 190, 210),
                    Color32::from_rgb(220, 75, 75),
                ),
            );
            changed |= r.changed;
            committed |= r.committed;
            let r = widgets::darkroom_slider(
                ui,
                tr("Mag/Grn"),
                &mut target[1],
                -1.0..=1.0,
                0.0,
                2,
                "",
                TrackStyle::Gradient(
                    Color32::from_rgb(200, 70, 190),
                    Color32::from_rgb(75, 200, 95),
                ),
            );
            changed |= r.changed;
            committed |= r.committed;
            let r = widgets::darkroom_slider(
                ui,
                tr("Yel/Blu"),
                &mut target[2],
                -1.0..=1.0,
                0.0,
                2,
                "",
                TrackStyle::Gradient(
                    Color32::from_rgb(215, 200, 60),
                    Color32::from_rgb(70, 125, 225),
                ),
            );
            changed |= r.changed;
            committed |= r.committed;
        }
        ComposeAdjustment::Levels {
            black_in,
            gamma,
            white_in,
            black_out,
            white_out,
        } => {
            for (lbl, v, range, def) in [
                (tr("Black In"), black_in, 0.0..=0.95, 0.0),
                (tr("Gamma"), gamma, 0.2..=4.0, 1.0),
                (tr("White In"), white_in, 0.05..=1.0, 1.0),
                (tr("Black Out"), black_out, 0.0..=0.95, 0.0),
                (tr("White Out"), white_out, 0.05..=1.0, 1.0),
            ] {
                let r =
                    widgets::darkroom_slider(ui, lbl, v, range, def, 2, "", TrackStyle::Neutral);
                changed |= r.changed;
                committed |= r.committed;
            }
        }
        ComposeAdjustment::BlackAndWhite {
            weights_rgb,
            tint_rgb,
            tint_amount,
        } => {
            let [wr, wg, wb] = weights_rgb;
            for (lbl, v, def) in [
                (tr("Red"), wr, 0.299),
                (tr("Green"), wg, 0.587),
                (tr("Blue"), wb, 0.114),
            ] {
                let r = widgets::darkroom_slider(
                    ui,
                    lbl,
                    v,
                    -0.5..=1.5,
                    def,
                    2,
                    "",
                    TrackStyle::Neutral,
                );
                changed |= r.changed;
                committed |= r.committed;
            }
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(tr("Color"))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                changed |= ui.color_edit_button_rgb(tint_rgb).changed();
            });
            let r = widgets::darkroom_slider(
                ui,
                tr("Amount"),
                tint_amount,
                0.0..=1.0,
                0.0,
                2,
                "",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
        }
        ComposeAdjustment::Invert => {
            ui.label(
                RichText::new(tr("Inverts RGB channels of composited layers below."))
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            );
        }
        ComposeAdjustment::Curves {
            rgb,
            red,
            green,
            blue,
        } => {
            let (c, cm) = render_curves_adjustment_editor(
                ui,
                [rgb, red, green, blue],
                curves_channel,
                curves_drag_idx,
            );
            changed |= c;
            committed |= cm;
        }
        ComposeAdjustment::Exposure {
            exposure_ev,
            offset,
            gamma,
        } => {
            let r = widgets::darkroom_slider(
                ui,
                tr("Exposure"),
                exposure_ev,
                -5.0..=5.0,
                0.0,
                2,
                "EV",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
            let r = widgets::darkroom_slider(
                ui,
                tr("Offset"),
                offset,
                -0.5..=0.5,
                0.0,
                3,
                "",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
            let r = widgets::darkroom_slider(
                ui,
                tr("Gamma"),
                gamma,
                0.1..=4.0,
                1.0,
                2,
                "",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
        }
        ComposeAdjustment::Vibrance {
            vibrance,
            saturation,
        } => {
            let r = widgets::darkroom_slider(
                ui,
                tr("Vibrance"),
                vibrance,
                -1.0..=1.0,
                0.0,
                2,
                "",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
            let r = widgets::darkroom_slider(
                ui,
                tr("Saturation"),
                saturation,
                -1.0..=1.0,
                0.0,
                2,
                "",
                TrackStyle::Neutral,
            );
            changed |= r.changed;
            committed |= r.committed;
        }
        ComposeAdjustment::GradientMap { stops } => {
            let (c, cm) = render_gradient_map_adjustment_editor(ui, stops);
            changed |= c;
            committed |= cm;
        }
        ComposeAdjustment::ColorLookup3D {
            lut_path,
            intensity,
        } => {
            let fname = lut_path
                .as_ref()
                .and_then(|p| p.file_name())
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| tr("No .cube LUT loaded").to_owned());
            ui.label(RichText::new(fname).size(10.5).color(theme::TEXT_MUTED));
            ui.horizontal(|ui| {
                if ui.small_button(tr("Load .cube LUT...")).clicked() {
                    out.pick_lut_for_layer = Some(layer_id.to_owned());
                }
                if lut_path.is_some() && ui.small_button(tr("Clear")).clicked() {
                    *lut_path = None;
                    changed = true;
                    committed = true;
                }
            });
            let mut pct = *intensity * 100.0;
            let r = widgets::darkroom_slider(
                ui,
                tr("Intensity"),
                &mut pct,
                0.0..=100.0,
                100.0,
                0,
                "%",
                TrackStyle::Neutral,
            );
            if r.changed {
                *intensity = (pct / 100.0).clamp(0.0, 1.0);
            }
            changed |= r.changed;
            committed |= r.committed;
        }
        ComposeAdjustment::ChannelMixer {
            monochrome,
            red_out,
            green_out,
            blue_out,
        } => {
            ui.horizontal(|ui| {
                if ui.checkbox(monochrome, tr("Monochrome")).changed() {
                    changed = true;
                    committed = true;
                }
                if ui.small_button(tr("Reset")).clicked() {
                    *monochrome = false;
                    *red_out = [1.0, 0.0, 0.0];
                    *green_out = [0.0, 1.0, 0.0];
                    *blue_out = [0.0, 0.0, 1.0];
                    changed = true;
                    committed = true;
                }
            });
            if !*monochrome {
                ui.horizontal(|ui| {
                    for (i, lbl) in [(0, tr("Out Red")), (1, tr("Out Grn")), (2, tr("Out Blu"))] {
                        ui.selectable_value(cm_tab, i, lbl);
                    }
                });
            }
            let (vec_out, defs) = if *monochrome || *cm_tab == 0 {
                (red_out, [1.0, 0.0, 0.0])
            } else if *cm_tab == 1 {
                (green_out, [0.0, 1.0, 0.0])
            } else {
                (blue_out, [0.0, 0.0, 1.0])
            };
            let [vr, vg, vb] = vec_out;
            for (lbl, v, def) in [
                (tr("Red"), vr, defs[0]),
                (tr("Green"), vg, defs[1]),
                (tr("Blue"), vb, defs[2]),
            ] {
                let r = widgets::darkroom_slider(
                    ui,
                    lbl,
                    v,
                    -2.0..=2.0,
                    def,
                    2,
                    "",
                    TrackStyle::Neutral,
                );
                changed |= r.changed;
                committed |= r.committed;
            }
        }
        ComposeAdjustment::PhotoFilter {
            color_rgb,
            density,
            preserve_luminosity,
        } => {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                if ui.small_button(tr("Warm 85")).clicked() {
                    *color_rgb = [0.93, 0.54, 0.0];
                    changed = true;
                    committed = true;
                }
                if ui.small_button(tr("Cool 80")).clicked() {
                    *color_rgb = [0.0, 0.43, 1.0];
                    changed = true;
                    committed = true;
                }
                if ui.small_button(tr("Sepia")).clicked() {
                    *color_rgb = [0.67, 0.48, 0.20];
                    changed = true;
                    committed = true;
                }
            });
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(tr("Color"))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                changed |= ui.color_edit_button_rgb(color_rgb).changed();
                if ui
                    .checkbox(preserve_luminosity, tr("Preserve Luma"))
                    .changed()
                {
                    changed = true;
                    committed = true;
                }
            });
            let mut pct = *density * 100.0;
            let r = widgets::darkroom_slider(
                ui,
                tr("Density"),
                &mut pct,
                0.0..=100.0,
                25.0,
                0,
                "%",
                TrackStyle::Neutral,
            );
            if r.changed {
                *density = (pct / 100.0).clamp(0.0, 1.0);
            }
            changed |= r.changed;
            committed |= r.committed;
        }
        ComposeAdjustment::Threshold { level } => {
            let mut lv = f32::from(*level);
            let r = widgets::darkroom_slider(
                ui,
                tr("Level"),
                &mut lv,
                0.0..=255.0,
                128.0,
                0,
                "",
                TrackStyle::Neutral,
            );
            if r.changed {
                *level = lv.round().clamp(0.0, 255.0) as u8;
            }
            changed |= r.changed;
            committed |= r.committed;
        }
        ComposeAdjustment::Posterize { levels } => {
            let mut lv = f32::from(*levels);
            let r = widgets::darkroom_slider(
                ui,
                tr("Levels"),
                &mut lv,
                2.0..=32.0,
                4.0,
                0,
                "",
                TrackStyle::Neutral,
            );
            if r.changed {
                *levels = lv.round().clamp(2.0, 32.0) as u8;
            }
            changed |= r.changed;
            committed |= r.committed;
        }
    }

    (changed, committed)
}
