use super::super::{Session, View};
use crate::{i18n::tr, theme};
use egui::{
    Color32, Frame, Label, RichText, Sense, Shape, Slider, SliderClamping, Stroke, Ui, pos2, vec2,
};
use rawr_merge::astro::edit::DeepStretch;

impl Session {
    pub(super) fn stretch_controls(&mut self, ui: &mut Ui) {
        Frame::new()
            .fill(theme::BG_CARD)
            .corner_radius(4)
            .inner_margin(8)
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    let toggle = ui.checkbox(
                        &mut self.recipe.settings.deep.enabled,
                        RichText::new(tr("Deep sky stretch")).strong(),
                    );
                    let changed = toggle.on_hover_text(tr(
                        "Replaces Light pollution and Asinh stretch. Turn off to restore their saved values.",
                    )).changed();
                    if !self.recipe.settings.deep.enabled {
                        return;
                    }
                    if changed {
                        self.auto_stretch = false;
                        self.reset_view();
                    }
                    if ui.small_button(tr("Reset stretch")).clicked() {
                        self.recipe.settings.deep = DeepStretch {
                            enabled: true,
                            ..Default::default()
                        };
                    }
                });
                if self.recipe.settings.deep.enabled {
                    self.result_histogram(ui);
                    sliders(ui, &mut self.recipe.settings.deep);
                    self.walking_controls(ui);
                } else {
                    ui.small(tr("Reveal faint detail in the preview and edited exports."));
                }
            });
    }

    fn walking_controls(&mut self, ui: &mut Ui) {
        let deep = &mut self.recipe.settings.deep;
        ui.horizontal(|ui| {
            let slider = ui.add(Slider::new(&mut deep.walking_noise, 0.0..=1.0).fixed_decimals(2));
            slider.labelled_by(ui.add(Label::new(tr("Walking noise")).wrap()).id);
        }).response.on_hover_text(tr("Reduce directional streaks in faint sky before stretching. Inspect at 1:1 and lower the amount if faint filaments lose contrast."));
        if deep.walking_noise == 0. {
            return;
        }
        let shown = self.shown.as_ref().filter(|s| {
            s.view == View::Result
                && s.recipe.settings.deep.enabled
                && s.recipe.settings.deep.walking_noise > 0.
                && s.recipe.settings.deep.walking_angle.is_none()
        });
        let angle = shown
            .and(self.preview.as_ref())
            .and_then(|p| p.walking_angle);
        let mut auto = deep.walking_angle.is_none();
        ui.horizontal_wrapped(|ui| {
            if ui.checkbox(&mut auto, tr("Auto direction")).changed() {
                deep.walking_angle = (!auto).then(|| angle.unwrap_or(0.));
            }
            if auto && self.view == View::Result && let Some(s) = shown {
                if let Some(degrees) = angle {
                    let label = if s.detail.is_some() { tr("1:1") } else { tr("Preview") };
                    ui.small(tr_format!("{0} · {1}°", label, format!("{degrees:.0}")));
                } else {
                    ui.small(tr("No clear direction"));
                }
            }
        }).response.on_hover_text(tr("Auto leaves the sky unchanged when no consistent streaks are detected. Check the full-resolution angle by clicking Result for a 1:1 view."));
        if let Some(angle) = &mut deep.walking_angle {
            ui.add(
                Slider::new(angle, -90.0..=90.0)
                    .fixed_decimals(0)
                    .suffix("°")
                    .text(tr("Angle")),
            )
            .on_hover_text(tr(
                "Follow the streaks. Zero is horizontal. Positive angles slope down to the right.",
            ));
        }
    }

    fn result_histogram(&self, ui: &mut Ui) {
        if self.view != View::Result {
            ui.small(tr("Switch to Result for the RGB histogram."));
            return;
        }
        ui.small(if self.auto_stretch {
            tr("Result · sRGB before screen stretch")
        } else {
            tr("Result · sRGB histogram")
        });
        // Keep the plot aligned with the displayed proxy while a newer edit renders.
        // Reserve its height even when switching views so sliders stay under the pointer.
        let (rect, response) =
            ui.allocate_exact_size(vec2(ui.available_width(), 70.), Sense::hover());
        if !ui.is_rect_visible(rect) || rect.width() < 12. {
            return;
        }
        let painter = ui.painter();
        painter.rect_filled(rect, 3, theme::BG_DEEP);
        let Some(rgb) = self
            .shown
            .as_ref()
            .filter(|shown| shown.view == View::Result)
            .and(self.preview.as_ref())
            .and_then(|preview| preview.histogram.as_deref())
        else {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                tr("Waiting for Result…"),
                egui::TextStyle::Small.resolve(ui.style()),
                theme::TEXT_MUTED,
            );
            return;
        };
        response.on_hover_text(tr(
            "RGB values from the Result preview. Shadows are on the left and highlights on the right. Counts use a logarithmic scale.",
        ));
        let plot = rect.shrink(5.);
        for i in 1..4 {
            let x = plot.left() + plot.width() * i as f32 / 4.;
            painter.vline(x, plot.y_range(), Stroke::new(1., theme::BORDER_HAIRLINE));
        }
        let peak = rgb.iter().flatten().copied().max().unwrap_or(0);
        if peak == 0 {
            return;
        }
        let scale = plot.height() / (peak as f32).ln_1p();
        // Additive strokes let coincident channels read as white on neutral skies.
        let colors = [
            Color32::from_rgb_additive(192, 40, 40),
            Color32::from_rgb_additive(28, 166, 52),
            Color32::from_rgb_additive(28, 54, 185),
        ];
        for (bins, color) in rgb.iter().zip(colors) {
            let step = plot.width() / (bins.len() - 1) as f32;
            let points = bins
                .iter()
                .enumerate()
                .map(|(i, &count)| {
                    let x = plot.left() + i as f32 * step;
                    let y = plot.bottom() - (count as f32).ln_1p() * scale;
                    pos2(x, y)
                })
                .collect();
            painter.add(Shape::line(points, Stroke::new(1.4, color)));
        }
    }
}

fn sliders(ui: &mut Ui, deep: &mut DeepStretch) {
    ui.spacing_mut().slider_width = (ui.available_width() - 164.).clamp(48., 180.);
    for (name, value, range, hint) in [
        (
            "Gradient removal",
            &mut deep.flatten,
            0.0..=1.0,
            "How much of the fitted sky gradient to remove. Inspect the fit in Gradient.",
        ),
        (
            "Shadow depth",
            &mut deep.black,
            1.0..=8.0,
            "Black point in noise sigmas below the sky level. Increase to preserve more shadow detail.",
        ),
        (
            "Sky brightness",
            &mut deep.background,
            0.03..=0.4,
            "Target sky brightness in sRGB before the Sky EV adjustment.",
        ),
        (
            "Faint contrast",
            &mut deep.contrast,
            0.5..=2.0,
            "Adjust contrast in faint sky detail.",
        ),
        (
            "Structure",
            &mut deep.structure,
            0.0..=1.0,
            "Increase local contrast in resolved dust lanes and spiral arms. Check the full-resolution detail view for noise.",
        ),
        (
            "Fine detail",
            &mut deep.fine_detail,
            0.0..=1.0,
            "Bring out small dust lanes and knots above the sky noise. Judge at 1:1. Reduce if texture looks coarse.",
        ),
        (
            "Luminance denoise",
            &mut deep.smoothing,
            0.0..=1.0,
            "Smooth fine brightness noise after stretching. Reduce to retain more fine texture.",
        ),
        (
            "Warmth",
            &mut deep.warmth,
            -1.0..=1.0,
            "Adjust the color of the signal above the sky background.",
        ),
        (
            "Tint",
            &mut deep.tint,
            -1.0..=1.0,
            "Balance green and magenta above the sky background.",
        ),
        (
            "Saturation",
            &mut deep.saturation,
            0.0..=3.0,
            "Adjust color intensity.",
        ),
        (
            "Color denoise",
            &mut deep.chroma,
            0.0..=1.0,
            "Reduce colored speckles in the sky.",
        ),
        (
            "Sky denoise",
            &mut deep.sky_denoise,
            0.0..=1.0,
            "Smooth grain in faint sky. Paint over faint arms with Protect detail to exclude them from Sky denoise. Inspect at 1:1.",
        ),
    ] {
        ui.horizontal(|ui| {
            let slider = ui.add(
                Slider::new(value, range)
                    .clamping(SliderClamping::Edits)
                    .fixed_decimals(2),
            );
            slider.labelled_by(ui.add(Label::new(tr(name)).wrap()).id);
        })
        .response
        .on_hover_text(tr(hint));
    }
}
