use super::sections::studio_section;
use super::{ActiveCanvasTool as Tool, DevelopPanelOutput, EditTabCtx, RelightAction};
use crate::i18n::tr;
use crate::theme;
use crate::widgets::{TrackStyle, darkroom_slider};
use egui::{Button, Color32, RichText, Ui};
use rawr_core::{LightStyle, MAX_RELIGHT_LIGHTS, Relighting, VirtualLight};

pub(super) fn render(ui: &mut Ui, ctx: &mut EditTabCtx<'_>) {
    let active = &mut *ctx.active_tool;
    let scene = &mut ctx.recipe.relight;
    let out = &mut *ctx.out;
    let mut remove_all = false;
    let reset = studio_section(
        ui,
        ctx.state,
        "RELIGHT",
        tr("3D Relighting"),
        scene.is_some(),
        Some(scene.is_some()),
        |ui, state| {
            let busy = state.ai_busy_label.is_some();
            if ui
                .add_enabled(!busy, Button::new(tr("Map existing light…")))
                .on_hover_text(tr(
                    "Sample mixed lighting or shadows and balance each region in a separate mask.",
                ))
                .clicked()
            {
                out.map_existing_light = true;
            }
            if ui
                .add_enabled(!busy, Button::new(tr("Depth-Aware Atmosphere…")))
                .clicked()
            {
                out.open_atmosphere = true;
            }
            ui.separator();
            let Some(scene) = scene.as_deref_mut() else {
                ui.weak(tr("Choose a light, then click or drag on the photo."));
                if let Some(style) = ui.add_enabled_ui(!busy, |ui| presets(ui, None)).inner {
                    out.relight = Some(RelightAction::Start(style));
                }
                if busy && state.ai_can_cancel && ui.small_button(tr("Cancel")).clicked() {
                    out.cancel_ai_job = true;
                }
                return;
            };
            if let Tool::Relight(index) = *active {
                state.active_light = index;
            }
            let index = &mut state.active_light;
            *index = (*index).min(scene.lights.len().saturating_sub(1));
            let editing = matches!(active, Tool::Relight(_));
            ui.horizontal_wrapped(|ui| {
                if ui.checkbox(&mut scene.enabled, tr("Enabled")).changed() {
                    commit(out);
                }
                if ui.selectable_label(editing, tr("Edit lights")).clicked() {
                    *active = if editing {
                        Tool::PanZoom
                    } else {
                        Tool::Relight(*index)
                    };
                }
                if ui
                    .add_enabled(!busy, Button::new(tr("Rebuild depth")).small())
                    .clicked()
                {
                    out.relight = Some(RelightAction::Refresh);
                }
                if busy && state.ai_can_cancel && ui.small_button(tr("Cancel")).clicked() {
                    out.cancel_ai_job = true;
                }
            });
            if scene.geometry != ctx.recipe.geometry {
                ui.colored_label(
                    theme::ACCENT_INDIGO,
                    tr("Geometry changed. Rebuild depth to realign the lighting."),
                );
            }
            light_strip(ui, scene, index, active, out);
            if let Some(light) = scene.lights.get_mut(*index) {
                if let Some(style) = presets(ui, Some(light.style)) {
                    *light = VirtualLight {
                        position: light.position,
                        ..VirtualLight::preset(style)
                    };
                    *active = Tool::Relight(*index);
                    scene.enabled = true;
                    commit(out);
                }
                ui.push_id(("light", *index), |ui| sliders(ui, light, out));
            } else {
                remove_all = true;
            }
        },
    );
    if reset || remove_all {
        *scene = None;
        if matches!(active, Tool::Relight(_)) {
            *active = Tool::PanZoom;
        }
        commit(out);
    }
}

fn commit(out: &mut DevelopPanelOutput) {
    out.changed = true;
    out.committed = true;
    out.mask_commit = Some(tr("3D Relighting"));
}

fn presets(ui: &mut Ui, selected: Option<LightStyle>) -> Option<LightStyle> {
    let mut choice = None;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.;
        for (style, label) in [
            (LightStyle::Window, tr("Window")),
            (LightStyle::Softbox, tr("Softbox")),
            (LightStyle::Rim, tr("Rim")),
            (LightStyle::GoldenHour, tr("Golden Hour")),
        ] {
            let text = RichText::new(label).size(11.);
            if ui.selectable_label(selected == Some(style), text).clicked() {
                choice = Some(style);
            }
        }
    });
    choice
}

fn light_strip(
    ui: &mut Ui,
    scene: &mut Relighting,
    index: &mut usize,
    active: &mut Tool,
    out: &mut DevelopPanelOutput,
) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.;
        for (i, light) in scene.lights.iter().enumerate() {
            let mut label = RichText::new((i + 1).to_string());
            if !light.enabled {
                label = label.weak();
            }
            if ui.selectable_label(*index == i, label).clicked() {
                *index = i;
                *active = Tool::Relight(i);
            }
        }
        if ui
            .add_enabled(
                scene.lights.len() < MAX_RELIGHT_LIGHTS,
                Button::new(tr("Add light")).small(),
            )
            .clicked()
        {
            *index = scene.lights.len();
            let mut light = VirtualLight::preset(LightStyle::Softbox);
            // Find an open spot so another light can be grabbed immediately.
            if let Some(position) = [
                [0.38, 0.3],
                [0.72, 0.4],
                [0.27, 0.67],
                [0.64, 0.75],
                [0.52, 0.5],
                [0.54, 0.2],
            ]
            .into_iter()
            .find(|p| {
                scene
                    .lights
                    .iter()
                    .all(|l| (l.position[0] - p[0]).hypot(l.position[1] - p[1]) > 0.09)
            }) {
                light.position = position;
            }
            scene.lights.push(light);
            scene.enabled = true;
            *active = Tool::Relight(*index);
            commit(out);
        }
        if ui.small_button(tr("Remove")).clicked() && *index < scene.lights.len() {
            scene.lights.remove(*index);
            *index = (*index).min(scene.lights.len().saturating_sub(1));
            *active = Tool::Relight(*index);
            commit(out);
        }
    });
}

fn sliders(ui: &mut Ui, light: &mut VirtualLight, out: &mut DevelopPanelOutput) {
    if ui.checkbox(&mut light.enabled, tr("Light on")).changed() {
        commit(out);
    }
    let default = VirtualLight::preset(light.style);
    for (label, value, range, reset, suffix) in [
        (
            tr("Intensity"),
            &mut light.intensity,
            VirtualLight::INTENSITY,
            default.intensity,
            "%",
        ),
        (
            tr("Temperature"),
            &mut light.temperature_k,
            VirtualLight::TEMPERATURE,
            default.temperature_k,
            " K",
        ),
        (
            tr("Softness"),
            &mut light.softness,
            VirtualLight::SOFTNESS,
            default.softness,
            "%",
        ),
        (
            tr("Distance"),
            &mut light.distance,
            VirtualLight::DISTANCE,
            default.distance,
            "%",
        ),
        (
            tr("Direction"),
            &mut light.direction_deg,
            VirtualLight::DIRECTION,
            default.direction_deg,
            "°",
        ),
    ] {
        let track = if suffix == " K" {
            TrackStyle::Gradient(
                Color32::from_rgb(255, 160, 74),
                Color32::from_rgb(111, 178, 255),
            )
        } else {
            TrackStyle::Neutral
        };
        let change = darkroom_slider(ui, label, value, range, reset, 0, suffix, track);
        if change.committed {
            out.mask_commit = Some(tr("3D Relighting"));
        }
        out.apply_slider(change);
    }
}
