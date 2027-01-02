//! Interactive modal panel for Depth-Aware Atmosphere.
//!
//! Renders preset pills, view toggles, darkroom sliders, color swatches,
//! depth status, and slot availability alongside the interactive canvas.

use super::canvas::{CanvasState, DragHandle, show_canvas};
use super::settings::{Preset, Settings, SlotBudget, View};
use crate::{
    i18n::tr,
    theme,
    widgets::{self, TrackStyle, darkroom_slider},
};
use egui::{
    Button, Color32, Context, CornerRadius, Id, Sense, Stroke, StrokeKind, TextureHandle, Ui, Vec2,
    vec2,
};
use rawr_core::RelightDepth;

pub(super) enum Action {
    None,
    Apply,
    RebuildDepth,
    Close,
}

const COLOR_SWATCHES: [(&str, [u8; 3]); 6] = [
    ("Pearl Mist", [214, 228, 242]),
    ("Cool Azure", [158, 194, 236]),
    ("Morning Ice", [190, 224, 235]),
    ("Golden Hour", [252, 178, 96]),
    ("Sunset Rose", [244, 152, 162]),
    ("Twilight", [122, 138, 186]),
];

pub(super) struct Panel {
    pub(super) image: Option<TextureHandle>,
    pub(super) aspect: Vec2,
    pub(super) settings: Settings,
    pub(super) depth_source: Option<String>,
    pub(super) busy_label: Option<String>,
    place_sun: bool,
    dragging: Option<DragHandle>,
}

impl Default for Panel {
    fn default() -> Self {
        Self {
            image: None,
            aspect: Vec2::ZERO,
            settings: Settings::from_preset(Preset::MorningFog),
            depth_source: None,
            busy_label: None,
            place_sun: false,
            dragging: None,
        }
    }
}

impl Panel {
    fn show_preview_canvas(&mut self, ui: &mut Ui, size: Vec2, depth: Option<&RelightDepth>) {
        let Some(image) = &self.image else { return };
        show_canvas(
            ui,
            size,
            CanvasState {
                image,
                aspect: self.aspect,
                depth,
                settings: &mut self.settings,
                place_sun: &mut self.place_sun,
                dragging: &mut self.dragging,
            },
        );
    }

    fn show_controls(&mut self, ui: &mut Ui, budget: SlotBudget, rebuilding_depth: bool) -> Action {
        self.show_presets_section(ui);
        let action = self.show_depth_fog_section(ui, rebuilding_depth);
        self.show_color_section(ui);
        self.show_glow_diffusion_section(ui);
        self.show_rays_section(ui);
        self.show_slot_summary(ui, budget);
        action
    }

    fn show_presets_section(&mut self, ui: &mut Ui) {
        widgets::section_header(ui, tr("Atmosphere Presets"));
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            for preset in Preset::ALL {
                let selected = self.settings.preset == preset;
                if ui.selectable_label(selected, tr(preset.label())).clicked() {
                    self.settings.apply_preset_preserving_anchors(preset);
                }
            }
        });
        ui.add_space(4.0);
    }

    fn show_depth_fog_section(&mut self, ui: &mut Ui, rebuilding_depth: bool) -> Action {
        let mut action = Action::None;
        widgets::section_header(ui, tr("Depth & Fog"));
        ui.add_space(3.0);
        ui.horizontal_wrapped(|ui| {
            if let Some(src) = &self.depth_source {
                ui.label(
                    egui::RichText::new(tr_format!("Depth: {0}", src))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
            }
            if ui
                .add_enabled(!rebuilding_depth, Button::new(tr("Rebuild depth")).small())
                .clicked()
            {
                action = Action::RebuildDepth;
            }
        });

        let mut fog_start_pct = self.settings.fog_start_depth * 100.0;
        if darkroom_slider(
            ui,
            tr("Fog Start"),
            &mut fog_start_pct,
            0.0..=96.0,
            36.0,
            0,
            "%",
            TrackStyle::WideNeutral,
        )
        .changed
        {
            self.settings.fog_start_depth = (fog_start_pct * 0.01).clamp(0.0, 0.96);
            self.ensure_visible_view();
        }
        let mut changed = false;
        for (label, value, range, reset) in [
            (tr("Density"), &mut self.settings.density, 0.0..=100.0, 58.0),
            (tr("Height"), &mut self.settings.height, 5.0..=100.0, 44.0),
            (tr("Falloff"), &mut self.settings.falloff, 0.0..=100.0, 48.0),
            (
                tr("Perspective"),
                &mut self.settings.aerial_perspective,
                0.0..=100.0,
                28.0,
            ),
            (
                tr("Protect Near"),
                &mut self.settings.near_protection,
                0.0..=100.0,
                85.0,
            ),
        ] {
            if darkroom_slider(
                ui,
                label,
                value,
                range,
                reset,
                0,
                "%",
                TrackStyle::WideNeutral,
            )
            .changed
            {
                changed = true;
            }
        }
        if changed {
            self.ensure_visible_view();
        }
        ui.add_space(4.0);
        action
    }

    fn show_color_section(&mut self, ui: &mut Ui) {
        widgets::section_header(ui, tr("Atmosphere Color"));
        ui.add_space(3.0);
        ui.horizontal_wrapped(|ui| {
            if ui
                .color_edit_button_srgb(&mut self.settings.color)
                .changed()
            {
                if self.settings.color_strength < 10.0 {
                    self.settings.color_strength = 55.0;
                }
                self.ensure_visible_view();
            }
            for (name, rgb) in COLOR_SWATCHES {
                let c = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
                let active = self.settings.color == rgb;
                let (rect, resp) = ui.allocate_exact_size(vec2(18.0, 18.0), Sense::click());
                ui.painter().rect_filled(rect, CornerRadius::same(3), c);
                let stroke = if active {
                    Stroke::new(2.0, theme::appearance(ui).accent())
                } else {
                    Stroke::new(1.0, theme::BORDER_SUBTLE)
                };
                ui.painter()
                    .rect_stroke(rect, CornerRadius::same(3), stroke, StrokeKind::Inside);
                if resp.on_hover_text(tr(name)).clicked() {
                    self.settings.color = rgb;
                    if self.settings.color_strength < 10.0 {
                        self.settings.color_strength = 55.0;
                    }
                    self.ensure_visible_view();
                }
            }
        });
        if darkroom_slider(
            ui,
            tr("Color Tint"),
            &mut self.settings.color_strength,
            0.0..=100.0,
            45.0,
            0,
            "%",
            TrackStyle::WideNeutral,
        )
        .changed
        {
            self.ensure_visible_view();
        }
        ui.add_space(4.0);
    }

    fn show_glow_diffusion_section(&mut self, ui: &mut Ui) {
        widgets::section_header(ui, tr("Glow & Light Diffusion"));
        ui.add_space(3.0);
        if darkroom_slider(
            ui,
            tr("Sunset Glow"),
            &mut self.settings.sunset_glow,
            0.0..=100.0,
            0.0,
            0,
            "%",
            TrackStyle::WideNeutral,
        )
        .changed
        {
            self.ensure_visible_view();
        }
        if self.settings.has_sunset_glow()
            && darkroom_slider(
                ui,
                tr("Glow Spread"),
                &mut self.settings.sunset_spread,
                15.0..=100.0,
                58.0,
                0,
                "%",
                TrackStyle::WideNeutral,
            )
            .changed
        {
            self.ensure_visible_view();
        }
        if darkroom_slider(
            ui,
            tr("Diffusion"),
            &mut self.settings.diffusion,
            0.0..=100.0,
            24.0,
            0,
            "%",
            TrackStyle::WideNeutral,
        )
        .changed
        {
            self.ensure_visible_view();
        }
        if self.settings.has_diffusion()
            && darkroom_slider(
                ui,
                tr("Bloom Radius"),
                &mut self.settings.diffusion_radius,
                10.0..=100.0,
                45.0,
                0,
                "%",
                TrackStyle::WideNeutral,
            )
            .changed
        {
            self.ensure_visible_view();
        }
        ui.add_space(4.0);
    }

    fn show_rays_section(&mut self, ui: &mut Ui) {
        widgets::section_header(ui, tr("Volumetric Light Rays"));
        ui.add_space(3.0);
        if darkroom_slider(
            ui,
            tr("Light Rays"),
            &mut self.settings.rays_intensity,
            0.0..=100.0,
            0.0,
            0,
            "%",
            TrackStyle::WideNeutral,
        )
        .changed
        {
            self.ensure_visible_view();
        }
        if self.settings.has_rays() {
            let len_res = darkroom_slider(
                ui,
                tr("Ray Length"),
                &mut self.settings.rays_length,
                15.0..=100.0,
                68.0,
                0,
                "%",
                TrackStyle::WideNeutral,
            );
            let occ_res = darkroom_slider(
                ui,
                tr("Occlusion"),
                &mut self.settings.rays_occlusion,
                0.0..=100.0,
                75.0,
                0,
                "%",
                TrackStyle::WideNeutral,
            );
            if len_res.changed || occ_res.changed {
                self.ensure_visible_view();
            }
        }
        ui.horizontal_wrapped(|ui| {
            let place_label = if self.place_sun {
                tr("Click image to place Sun")
            } else {
                tr("Place Sun")
            };
            if ui.selectable_label(self.place_sun, place_label).clicked() {
                self.place_sun = !self.place_sun;
            }
            if ui.small_button(tr("Reset")).clicked() {
                let view = self.settings.view;
                self.settings = Settings::from_preset(self.settings.preset);
                self.settings.view = view;
                self.place_sun = false;
            }
        });
    }

    fn show_slot_summary(&self, ui: &mut Ui, budget: SlotBudget) {
        ui.separator();
        let (need_masks, need_rasters) = self.settings.planned_mask_counts();
        if !budget.fits(need_masks, need_rasters) {
            ui.label(
                egui::RichText::new(tr_format!(
                    "Needs {0} mask slot(s) ({1} available). Disable a layer or remove a mask.",
                    need_masks,
                    budget.free_masks.min(budget.free_rasters)
                ))
                .size(11.0)
                .color(Color32::LIGHT_RED),
            );
        } else if budget.replacing_count > 0 {
            ui.weak(tr_format!(
                "Updates {0} existing Atmosphere mask(s) with {1} editable mask(s).",
                budget.replacing_count,
                need_masks
            ));
        } else {
            ui.weak(tr_format!(
                "Creates up to {0} editable Develop mask(s) ({1} slot(s) free).",
                need_masks,
                budget.free_masks
            ));
        }
    }

    fn ensure_visible_view(&mut self) {
        if self.settings.view == View::Original {
            self.settings.view = View::Atmosphere;
        }
    }

    pub(super) fn show(
        &mut self,
        ctx: &Context,
        depth: Option<&RelightDepth>,
        budget: SlotBudget,
        applying: bool,
        rebuilding_depth: bool,
    ) -> Action {
        let mut action = Action::None;
        let (need_masks, need_rasters) = self.settings.planned_mask_counts();
        let can_apply = self.image.is_some()
            && !applying
            && !rebuilding_depth
            && self.settings.has_any_effect()
            && budget.fits(need_masks, need_rasters);

        let modal = egui::Modal::new(Id::unique("atmosphere")).show(ctx, |ui| {
            let size = ctx.content_rect().size() - vec2(52.0, 72.0);
            let width = size.x.clamp(290.0, 1180.0);
            let height = (size.y - 104.0).clamp(180.0, 700.0);
            ui.set_width(width);

            ui.horizontal_wrapped(|ui| {
                ui.heading(tr("Depth-Aware Atmosphere"));
                if ui.button(tr("Cancel")).clicked() {
                    action = Action::Close;
                }
                if self.image.is_none() || applying || rebuilding_depth {
                    ui.spinner();
                    let label = if applying {
                        tr("Creating editable masks...")
                    } else if let Some(msg) = &self.busy_label {
                        msg.as_str()
                    } else if rebuilding_depth {
                        tr("Estimating scene depth...")
                    } else {
                        tr("Preparing atmosphere preview...")
                    };
                    ui.label(label);
                } else if ui
                    .add_enabled(can_apply, Button::new(tr("Create editable masks")))
                    .clicked()
                {
                    action = Action::Apply;
                }
            });

            if self.image.is_none() || applying {
                return;
            }

            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut self.settings.view, View::Original, tr("Original"));
                ui.selectable_value(
                    &mut self.settings.view,
                    View::Atmosphere,
                    tr("Atmosphere"),
                );
                ui.selectable_value(&mut self.settings.view, View::DepthMap, tr("Depth Map"));
                ui.selectable_value(
                    &mut self.settings.view,
                    View::EffectMask,
                    tr("Effect Mask"),
                );
            });
            ui.separator();

            if width >= 720.0 {
                let inspector_w = 315.0;
                ui.horizontal_top(|ui| {
                    let canvas_w = width - inspector_w - ui.spacing().item_spacing.x;
                    self.show_preview_canvas(ui, vec2(canvas_w, height), depth);
                    ui.vertical(|ui| {
                        ui.set_width(inspector_w);
                        egui::ScrollArea::vertical()
                            .max_height(height)
                            .show(ui, |ui| {
                                let inner = self.show_controls(ui, budget, rebuilding_depth);
                                if !matches!(inner, Action::None) {
                                    action = inner;
                                }
                            });
                    });
                });
            } else {
                egui::ScrollArea::vertical()
                    .max_height(height)
                    .show(ui, |ui| {
                        self.show_preview_canvas(
                            ui,
                            vec2(ui.available_width(), height * 0.52),
                            depth,
                        );
                        let inner = self.show_controls(ui, budget, rebuilding_depth);
                        if !matches!(inner, Action::None) {
                            action = inner;
                        }
                    });
            }

            ui.weak(tr(
                "Drag the teal point to set Fog Start depth. Drag the Sun handle (or Shift-click) to steer rays and sunset glow. Fine-tune mask opacity and sliders in Masks.",
            ));
        });

        if modal.should_close() {
            Action::Close
        } else {
            action
        }
    }
}
