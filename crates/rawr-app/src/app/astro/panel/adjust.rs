mod stretch;

use super::super::recipe::{Boundary, Integration, Mode};
use super::{Action, Output, Section, Session};
use crate::i18n::tr;
use egui::{DragValue, Slider, Ui};

fn ev(ui: &mut Ui, v: &mut f32, title: &str) {
    ui.add(Slider::new(v, -4.0..=4.0).fixed_decimals(2).text(tr(title)));
}
fn level(ui: &mut Ui, v: &mut f32, title: &str) {
    // Displaying a saved value must not round it to the label's precision.
    ui.add(
        Slider::new(v, 0.0..=1.0)
            .clamping(egui::SliderClamping::Edits)
            .fixed_decimals(2)
            .text(tr(title)),
    );
}

fn integration_controls(ui: &mut Ui, cfg: &mut Integration) {
    if cfg.tracking() {
        ui.small(tr(
            "Tracking the comet with equal weights. Stars may trail.",
        ));
    } else {
        if cfg.drizzling() && cfg.align {
            ui.small(tr("Star alignment is required for drizzle."));
        } else {
            ui.checkbox(&mut cfg.align, tr("Align stars"));
        }
        ui.add_enabled(
            cfg.align,
            egui::Checkbox::new(&mut cfg.distortion, tr("Correct optical distortion")),
        )
        .on_disabled_hover_text(tr("Enable star alignment to correct optical distortion."));
    }
    if cfg.composing() {
        return;
    }
    if cfg.drizzling() {
        ui.add(Slider::new(&mut cfg.pixfrac, 0.4..=1.0).fixed_decimals(2).text(tr("Drop size")))
            .on_hover_text(tr("Pixfrac controls the footprint of each input pixel. Smaller drops can reveal finer detail but leave gaps."));
        weighting(ui, cfg);
        return;
    }
    ui.horizontal_wrapped(|ui| {
        ui.label(tr("Integration"));
        ui.selectable_value(&mut cfg.robust, false, tr("Fast"));
        ui.selectable_value(&mut cfg.robust, true, tr("Robust"));
    });
    if !cfg.robust {
        ui.checkbox(&mut cfg.reject, tr("Reject bright transients"))
            .on_hover_text(tr("With three or more lights, discard unusually bright samples. Review streaks in Frames."));
        return;
    }
    ui.checkbox(&mut cfg.reject, tr("Clip high and low samples"));
    ui.add_enabled(
        cfg.reject,
        Slider::new(&mut cfg.sigma, 2.0..=6.0)
            .fixed_decimals(1)
            .text(tr("Sigma")),
    )
    .on_hover_text(tr(
        "Lower values reject more samples. Check the high and low rejection maps for lost detail.",
    ));
    if !cfg.tracking() {
        weighting(ui, cfg);
    }
}

fn weighting(ui: &mut Ui, cfg: &mut Integration) {
    ui.checkbox(&mut cfg.normalize, tr("Normalize lights"));
    ui.horizontal_wrapped(|ui| {
        ui.label(tr("Weights"));
        ui.selectable_value(&mut cfg.weighted, false, tr("Equal"));
        ui.selectable_value(&mut cfg.weighted, true, tr("Quality"));
    });
    ui.small(tr(
        "Compare frame weights in Frames. The reference has a weight of 1.00.",
    ));
}

impl Session {
    fn plate_controls(&mut self, ui: &mut Ui, action: &mut Action) {
        egui::CollapsingHeader::new(tr("Plate solving"))
            .id_salt("astro-plate")
            .default_open(self.recipe.star_color.is_some())
            .show(ui, |ui| {
                ui.small(tr("Enter the approximate field center and native image scale. Choose a local Gaia CSV covering the field."));
                for (title, value, range) in [
                    ("Right ascension (°)", &mut self.ra, 0.0..=359.99999),
                    ("Declination (°)", &mut self.dec, -90.0..=90.0),
                    ("Scale (arcsec/px)", &mut self.scale, 0.01..=200.0),
                ] {
                    ui.horizontal_wrapped(|ui| {
                        let label = ui.label(tr(title));
                        ui.add(DragValue::new(value).speed(0.01).range(range).max_decimals(5))
                            .labelled_by(label.id);
                    });
                }
                let ready = self.operation_idle();
                if ui.add_enabled(ready, egui::Button::new(tr("Solve with Gaia CSV…")))
                    .on_disabled_hover_text(tr("Wait for the current operation to finish."))
                    .clicked() {
                    self.stop_blink();
                    *action = Action::Solve;
                }
                if let Some(solution) = &self.recipe.solution {
                    ui.small(tr_format!(
                        "{0} matches · RMS {1} px",
                        solution.matches, format!("{:.2}", solution.rms)
                    ));
                    ui.checkbox(&mut self.show_labels, tr("Show labels on Result"));
                }
                let gains = self.recipe.solution.as_ref().and_then(|s| s.gains);
                let applied = &mut self.recipe.star_color;
                if gains.is_some() || applied.is_some() {
                    ui.small(tr("Catalog color is an approximate RGB correction based on matched stars."));
                }
                if let Some(rgb) = gains {
                    let mut enabled = *applied == Some(rgb);
                    if ui.checkbox(&mut enabled, tr("Apply catalog color")).changed() {
                        *applied = enabled.then_some(rgb);
                    }
                } else if self.recipe.solution.is_some() {
                    ui.small(tr("No color estimate for this field."));
                }
                if let Some([r, g, b]) = *applied {
                    ui.small(tr_format!("Applied RGB gains · {0} / {1} / {2}",
                        format!("{r:.3}"), format!("{g:.3}"), format!("{b:.3}")));
                    if gains != *applied && ui.button(tr("Remove saved color correction")).clicked() {
                        *applied = None;
                    }
                }
            });
    }

    fn stack_controls(&mut self, ui: &mut Ui) {
        if self.recipe.stack.mode == Mode::Deep {
            self.deep_controls(ui);
        }
        let cfg = &mut self.recipe.stack;
        ui.add(
            egui::Label::new(tr_format!("Reference · {0}", self.names[cfg.reference])).truncate(),
        );
        let n = self.paths.len();
        if cfg.mode != Mode::Trails {
            integration_controls(ui, cfg);
        }
        if (n > 1 || cfg.mode == Mode::Trails) && !cfg.composing() {
            let (mut first, mut last) = (cfg.first + 1, cfg.last + 1);
            ui.add(Slider::new(&mut first, 1..=last).text(tr("Start frame")));
            ui.add(Slider::new(&mut last, first..=n).text(tr("End frame")));
            cfg.first = first - 1;
            cfg.last = last - 1;
            if cfg.mode != Mode::Trails {
                ui.small(tr(
                    "The reference is always included. Numbers follow the file list.",
                ));
            }
        }
        if cfg.mode == Mode::Trails {
            ui.add(Slider::new(&mut cfg.trails.fade, -1.0..=1.0).text(tr("Fade")))
                .on_hover_text(tr("Drag either way to fade one end of the sequence."));
            level(ui, &mut cfg.trails.gap, "Close gaps");
        }
        if cfg.mode != Mode::Deep {
            ui.separator();
            ui.strong(tr("Horizon"));
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut cfg.boundary, Boundary::Auto, tr("Auto"));
                ui.selectable_value(&mut cfg.boundary, Boundary::Manual, tr("Manual"));
                ui.selectable_value(&mut cfg.boundary, Boundary::All, tr("All sky"));
            });
            if cfg.boundary == Boundary::Manual {
                level(ui, &mut cfg.horizon, "Horizon");
                ui.add(Slider::new(&mut cfg.feather, 0.0..=0.2).text(tr("Feather")));
            }
            ev(ui, &mut self.recipe.ground_ev, "Foreground EV");
        }
    }

    fn restoration_controls(&mut self, ui: &mut Ui) {
        let measured = self
            .review
            .as_ref()
            .and_then(|review| review.reports.get(self.recipe.stack.reference))
            .and_then(Option::as_ref)
            .map_or(0., |r| r.fwhm);
        let settings = &mut self.recipe.restoration;
        egui::CollapsingHeader::new(tr("Detail restoration"))
            .id_salt("astro-restoration")
            .default_open(settings.iterations > 0 || settings.denoise > 0.)
            .show(ui, |ui| {
                level(ui, &mut settings.denoise, "Denoise");
                ui.add(Slider::new(&mut settings.iterations, 0..=12).text(tr("Iterations")))
                    .on_hover_text(tr("More deconvolution passes can sharpen detail but may add rings around stars."));
                if settings.iterations == 0 {
                    ui.small(tr("Deconvolution is off. Increase iterations to sharpen detail."));
                    return;
                }
                let mut auto = settings.fwhm == 0.;
                if ui.checkbox(&mut auto, tr("Use reference star width")).changed() {
                    settings.fwhm = if auto {
                        0.
                    } else if measured > 0. {
                        measured.clamp(0.5, 12.)
                    } else {
                        2.5
                    };
                }
                if !auto {
                    ui.add(Slider::new(&mut settings.fwhm, 0.5..=12.).fixed_decimals(2).text(tr("FWHM (px)")))
                        .on_hover_text(tr("Enter the full width of a star at half its peak brightness, in native pixels."));
                } else if measured > 0. {
                    ui.small(tr_format!("FWHM · {0} native pixels", format!("{measured:.2}")));
                } else {
                    ui.small(tr("No star width measured. Set the width manually."));
                }
            });
    }

    fn layer_controls(&self, ui: &mut Ui, action: &mut Action) {
        egui::CollapsingHeader::new(tr("Save star layers"))
            .id_salt("astro-star-layers")
            .show(ui, |ui| {
                ui.small(tr("Both FITS layers use the edited sky before the Star amount adjustment. Add the stars to the starless layer to recover the image at 1.00."));
                if !self.result_ready() {
                    ui.small(tr("Switch to Result and wait for the preview to finish."));
                    return;
                }
                ui.horizontal_wrapped(|ui| {
                    for (title, kind) in [("Save starless FITS", Output::Starless), ("Save stars FITS", Output::Stars)] {
                        if ui.button(tr(title)).clicked() {
                            *action = Action::Save(kind);
                        }
                    }
                });
            });
    }

    fn reset_sky_edits(&mut self) {
        self.recipe.settings = Default::default();
        self.recipe.sky_ev = 0.;
        self.recipe.ground_ev = 0.;
        self.recipe.restoration = Default::default();
        self.recipe.star_mix = 1.;
    }

    pub(super) fn controls(&mut self, ui: &mut Ui, section: Section, action: &mut Action) {
        let width = ui.available_width() - ui.spacing().indent;
        ui.spacing_mut().slider_width = (width - 164.).clamp(64., 160.);
        if matches!(section, Section::Stack | Section::All) {
            egui::CollapsingHeader::new(tr("Stacking"))
                .id_salt("astro-stacking")
                .default_open(true)
                .show(ui, |ui| self.stack_controls(ui));
            ui.separator();
        }
        if matches!(section, Section::Edit | Section::All) {
            if self.recipe.stack.mode == Mode::Deep || self.recipe.settings.deep.enabled {
                self.stretch_controls(ui);
            }
            self.sky_controls(ui, action);
            ui.separator();
        }
        if matches!(section, Section::Tools | Section::All) {
            self.plate_controls(ui, action);
            self.specialist_controls(ui, action);
            if !self.regular_deep() && section == Section::Tools {
                ui.small(tr("Choose Deep Sky and Stack to use comet tracking, aperture photometry and WCS mosaics."));
            }
            ui.separator();
        }
        ui.small(tr("The preview uses smaller images. Full resolution rendering recalculates the masks. Save a setup to edit the sequence later."));
    }

    fn sky_controls(&mut self, ui: &mut Ui, action: &mut Action) {
        egui::CollapsingHeader::new(tr("Sky"))
            .id_salt("astro-sky")
            .default_open(true)
            .show(ui, |ui| {
                ev(ui, &mut self.recipe.sky_ev, "Sky EV");
                let s = &mut self.recipe.settings;
                if !s.deep.enabled {
                    level(ui, &mut s.pollution, "Light pollution");
                    level(ui, &mut s.stretch, "Asinh stretch");
                }
                ui.small(tr(
                    "Use Gradient to inspect the fitted background. Edit samples on Result or Gradient.",
                ));
            });
        self.restoration_controls(ui);
        egui::CollapsingHeader::new(tr("Separation"))
            .id_salt("astro-separation")
            .default_open(true)
            .show(ui, |ui| {
                let s = &mut self.recipe.settings;
                level(ui, &mut s.sensitivity, "Sensitivity");
                ev(ui, &mut s.stars_ev, "Stars EV");
                ev(ui, &mut s.nebula_ev, "Nebula EV");
                ev(ui, &mut s.background_ev, "Background EV");
                ui.add(
                    Slider::new(&mut self.recipe.star_mix, 0.0..=2.0)
                        .fixed_decimals(2)
                        .text(tr("Star amount")),
                );
                ui.small(tr("0 starless · 1 original · 2 enhanced"));
            });
        self.layer_controls(ui, action);
        if ui.button(tr("Reset sky edits")).clicked() {
            self.reset_sky_edits();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::{
        astro::{Preview, View},
        tests::test_app,
    };
    use egui::{Context, Event, FullOutput, Pos2, RawInput, Shape};
    use rawr_merge::astro::edit::DeepStretch;

    fn edit(ctx: &Context, session: &mut Session, events: Vec<Event>) -> FullOutput {
        let input = RawInput {
            events,
            ..Default::default()
        };
        let mut output = ctx.run_ui(input, |ui| {
            ui.set_width(264.);
            session.controls(ui, Section::Edit, &mut Action::Idle);
        });
        output.textures_delta.clear();
        output
    }

    fn position(output: &FullOutput, name: &str) -> Option<Pos2> {
        output.shapes.iter().find_map(|s| match &s.shape {
            Shape::Text(t) if t.galley.text() == tr(name) => {
                Some(t.pos + t.galley.rect.center().to_vec2())
            }
            _ => None,
        })
    }

    fn click(ctx: &Context, session: &mut Session, name: &str) {
        let pos = position(&edit(ctx, session, vec![]), name).expect("missing control");
        let button = |pressed| Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        edit(ctx, session, vec![Event::PointerMoved(pos), button(true)]);
        edit(ctx, session, vec![button(false)]);
    }

    #[test]
    fn deep_stretch_switches_to_result_and_preserves_other_edits() {
        test_app("astro_stretch", |app, root| {
            let ctx = Context::default();
            let mut session = Session::new(app, vec![root.join("sky.fits")]);
            session.view = View::Source;
            session.auto_stretch = true;
            session.blink = true;
            session.recipe.settings.stretch = 0.543;
            session.recipe.settings.pollution = 0.321;
            session.recipe.samples.push([0.25, 0.75]);
            session.recipe.sky_ev = 1.5;
            let before = session.recipe.clone();
            click(&ctx, &mut session, "Deep sky stretch");
            assert!(session.recipe.settings.deep.enabled);
            assert_eq!(session.view, View::Result);
            assert!(!session.auto_stretch && !session.blink);
            let active = edit(&ctx, &mut session, vec![]);
            for name in ["Gradient removal", "Sky EV", "Separation"] {
                assert!(position(&active, name).is_some(), "{name}");
            }
            for name in ["Light pollution", "Asinh stretch"] {
                assert!(position(&active, name).is_none(), "{name}");
            }
            session.recipe.settings.deep.black = 7.5;
            click(&ctx, &mut session, "Reset stretch");
            assert_eq!(
                session.recipe.settings.deep,
                DeepStretch {
                    enabled: true,
                    ..Default::default()
                }
            );
            session.recipe.stack.mode = Mode::Landscape;
            click(&ctx, &mut session, "Deep sky stretch");
            let inactive = edit(&ctx, &mut session, vec![]);
            assert!(position(&inactive, "Deep sky stretch").is_none());
            assert!(position(&inactive, "Light pollution").is_some());
            assert!(position(&inactive, "Asinh stretch").is_some());
            session.recipe.stack.mode = Mode::Deep;
            assert_eq!(session.recipe, before);
        });
    }

    fn preview(ctx: &Context) -> Preview {
        Preview {
            texture: ctx.load_texture(
                "sky",
                egui::ColorImage::filled([1, 1], egui::Color32::BLACK),
                Default::default(),
            ),
            used: 1,
            rejected: 0,
            holes: 0,
            fits: vec![],
            weights: vec![],
            detail: None,
            walking_angle: None,
            histogram: None,
        }
    }

    #[test]
    fn walking_noise_can_lock_the_detected_angle_or_reset_to_off() {
        test_app("astro_walking_noise", |app, root| {
            let ctx = Context::default();
            let mut session = Session::new(app, vec![root.join("sky.fits")]);
            session.recipe.settings.deep.enabled = true;
            let off = edit(&ctx, &mut session, vec![]);
            assert!(position(&off, "Walking noise").is_some());
            assert!(position(&off, "Sky denoise").is_some());
            assert!(position(&off, "Fine detail").is_some());
            assert!(position(&off, "Auto direction").is_none());
            session.recipe.settings.deep.walking_noise = 0.6;
            session.recipe.settings.deep.sky_denoise = 0.8;
            session.preview = Some(preview(&ctx));
            session.shown = Some(session.target());
            let skipped = edit(&ctx, &mut session, vec![]);
            assert!(position(&skipped, "No clear direction").is_some());
            session.preview.as_mut().unwrap().walking_angle = Some(-20.);
            click(&ctx, &mut session, "Auto direction");
            assert_eq!(session.recipe.settings.deep.walking_angle, Some(-20.));
            click(&ctx, &mut session, "Auto direction");
            assert_eq!(session.recipe.settings.deep.walking_angle, None);
            click(&ctx, &mut session, "Reset stretch");
            assert_eq!(session.recipe.settings.deep.walking_noise, 0.);
            assert_eq!(session.recipe.settings.deep.sky_denoise, 0.);
        });
    }

    #[test]
    fn deep_histogram_uses_only_result_bins_and_labels_screen_stretch() {
        test_app("astro_stretch_histogram", |app, root| {
            let ctx = Context::default();
            let mut session = Session::new(app, vec![root.join("sky.fits")]);
            session.recipe.settings.deep.enabled = true;
            session.auto_stretch = true;
            let mut image = preview(&ctx);
            image.histogram = Some(Box::new([[1; 128]; 3]));
            session.preview = Some(image);
            session.shown = Some(session.target());
            let traces = |output: &FullOutput| {
                output
                    .shapes
                    .iter()
                    .filter(|s| matches!(&s.shape, Shape::Path(p) if p.points.len() == 128))
                    .count()
            };
            let result = edit(&ctx, &mut session, vec![]);
            assert_eq!(traces(&result), 3);
            assert!(position(&result, "Result · sRGB before screen stretch").is_some());
            session.view = View::Gradient;
            assert_eq!(traces(&edit(&ctx, &mut session, vec![])), 0);
            session.shown = Some(session.target());
            session.view = View::Result;
            assert_eq!(traces(&edit(&ctx, &mut session, vec![])), 0);
        });
    }

    #[test]
    fn layers_require_an_idle_current_result_and_reset_restores_original_stars() {
        test_app("astro_layers", |app, root| {
            let ctx = egui::Context::default();
            let mut session = Session::new(app, vec![root.join("sky.fits")]);
            session.shown = Some(session.target());
            session.preview = Some(preview(&ctx));
            assert!(session.result_ready());
            session.saving = Some(Output::Starless);
            assert!(!session.result_ready());
            session.saving = None;
            session.running = session.shown.clone();
            assert!(!session.result_ready());
            session.running = None;
            session.recipe.restoration.iterations = 2;
            session.recipe.restoration.denoise = 0.5;
            session.recipe.restoration.fwhm = 3.;
            session.recipe.star_mix = 0.;
            assert!(!session.result_ready());
            session.reset_sky_edits();
            assert_eq!(session.recipe.restoration, Default::default());
            assert_eq!(session.recipe.star_mix, 1.);
            assert!(session.result_ready());
            session.view = View::Source;
            session.shown = Some(session.target());
            assert!(!session.result_ready());
        });
    }
}
