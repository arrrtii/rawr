//! Per-mask Local Adjustments panel (Effect preset selector, tonal/color/detail
//! local sliders, Skin Smooth, Local Denoise, and Reset).

use super::state::DevelopPanelOutput;
use crate::i18n::tr;
use crate::theme;
use crate::widgets::{self, TrackStyle};
use egui::{Color32, Ui};
use rawr_core::LocalAdjustments;

pub(super) fn render_local_adjustments(
    ui: &mut Ui,
    adj: &mut LocalAdjustments,
    out: &mut DevelopPanelOutput,
) {
    // Local Adjustments for Selected Mask
    widgets::section_header(ui, tr("Local Adjustments"));
    render_replacement(ui, adj, out);

    // Local Mask "Effect" preset dropdown
    let effects_catalog = rawr_core::builtin_local_effect_presets();
    let current_effect_name = effects_catalog
        .iter()
        .find(|e| e.adjustments == *adj)
        .map(|e| e.name)
        .unwrap_or("Custom");
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(tr("Effect:"))
                .size(10.5)
                .color(theme::TEXT_MUTED),
        );
        egui::ComboBox::from_id_salt("rawr_local_mask_effect_combo")
            .selected_text(tr(current_effect_name))
            .width((ui.available_width() - 4.0).max(110.0))
            .show_ui(ui, |ui| {
                for effect in &effects_catalog {
                    let selected = current_effect_name == effect.name;
                    if ui
                        .selectable_label(selected, tr(effect.name))
                        .on_hover_text(tr(effect.description))
                        .clicked()
                    {
                        *adj = effect.adjustments.clone();
                        out.changed = true;
                        out.committed = true;
                    }
                }
            });
    });
    ui.add_space(3.0);

    let r = widgets::darkroom_slider(
        ui,
        tr("Exposure"),
        &mut adj.exposure,
        -4.0..=4.0,
        0.0,
        2,
        " EV",
        TrackStyle::Neutral,
    );
    out.apply_slider(r);

    for (label, field, style) in [
        (tr("Contrast"), &mut adj.contrast, TrackStyle::Neutral),
        (tr("Highlights"), &mut adj.highlights, TrackStyle::Neutral),
        (tr("Shadows"), &mut adj.shadows, TrackStyle::Neutral),
        (tr("Whites"), &mut adj.whites, TrackStyle::Neutral),
        (tr("Blacks"), &mut adj.blacks, TrackStyle::Neutral),
        (
            tr("Temp"),
            &mut adj.temperature,
            TrackStyle::Gradient(
                Color32::from_rgb(56, 130, 224),
                Color32::from_rgb(235, 180, 62),
            ),
        ),
        (
            tr("Tint"),
            &mut adj.tint,
            TrackStyle::Gradient(
                Color32::from_rgb(66, 188, 108),
                Color32::from_rgb(208, 78, 184),
            ),
        ),
        (
            tr("Saturation"),
            &mut adj.saturation,
            TrackStyle::Gradient(
                Color32::from_rgb(90, 90, 96),
                Color32::from_rgb(228, 96, 112),
            ),
        ),
        (tr("Texture"), &mut adj.texture, TrackStyle::Neutral),
        (tr("Clarity"), &mut adj.clarity, TrackStyle::Neutral),
        (tr("Dehaze"), &mut adj.dehaze, TrackStyle::Neutral),
        (tr("Sharpness"), &mut adj.sharpness, TrackStyle::Neutral),
        (tr("Hue Shift"), &mut adj.hue_shift, TrackStyle::Neutral),
        (
            tr("Midtone Curve"),
            &mut adj.curve_midtone,
            TrackStyle::Neutral,
        ),
        (tr("Local Sharpen"), &mut adj.sharpen, TrackStyle::Neutral),
    ] {
        let r = widgets::darkroom_slider(ui, label, field, -100.0..=100.0, 0.0, 0, "", style);
        out.apply_slider(r);
    }

    let r_skin = widgets::darkroom_slider(
        ui,
        tr("Skin Smooth"),
        &mut adj.skin_smooth,
        0.0..=100.0,
        0.0,
        0,
        "",
        TrackStyle::Neutral,
    );
    out.apply_slider(r_skin);

    let r = widgets::darkroom_slider(
        ui,
        tr("Local Denoise"),
        &mut adj.denoise,
        0.0..=100.0,
        0.0,
        0,
        "",
        TrackStyle::Neutral,
    );
    out.apply_slider(r);

    ui.add_space(4.0);
    if ui
        .add_enabled(
            *adj != LocalAdjustments::default(),
            egui::Button::new(tr("Reset Local Adjustments")).small(),
        )
        .clicked()
    {
        *adj = LocalAdjustments::default();
        out.changed = true;
        out.committed = true;
    }
}

fn render_replacement(ui: &mut Ui, adj: &mut LocalAdjustments, out: &mut DevelopPanelOutput) {
    let Some(color) = &mut adj.replacement else {
        return;
    };
    let previous = *color;
    let remove = ui
        .horizontal_wrapped(|ui| {
            ui.strong(tr("Replace Color"));
            ui.label(tr("From"));
            ui.color_edit_button_srgb(&mut color.source);
            ui.label(tr("To"));
            ui.color_edit_button_srgb(&mut color.target);
            ui.small_button(tr("Remove")).clicked()
        })
        .inner;
    // The popup owns the drag. Commit its preview once when released.
    let pending = ui.scope_id().with("replace-color-changing");
    if *color != previous {
        ui.data_mut(|d| d.insert_temp(pending, true));
        out.changed = true;
    }
    if !ui.input(|i| i.pointer.any_down())
        && ui.data_mut(|d| d.remove_temp::<bool>(pending)).is_some()
    {
        out.committed = true;
    }
    for (name, value, default) in [
        (tr("Amount"), &mut color.amount, 100.),
        (tr("Range"), &mut color.range, 55.),
    ] {
        let mut v = f32::from(*value);
        let result = widgets::darkroom_slider(
            ui,
            name,
            &mut v,
            0.0..=100.0,
            default,
            0,
            "%",
            TrackStyle::Neutral,
        );
        if result.changed {
            *value = v.round() as u8
        }
        out.apply_slider(result);
    }
    if remove {
        adj.replacement = None;
        out.changed = true;
        out.committed = true;
    }
    ui.separator();
}
