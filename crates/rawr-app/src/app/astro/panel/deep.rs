use super::super::{
    Review,
    recipe::{Channels, Integration},
};
use super::{Session, Tool, View};
use crate::i18n::tr;
use egui::{Button, ComboBox, DragValue, Slider, Ui};
use std::path::PathBuf;

const IDENTITY: [[f32; 3]; 3] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Method {
    Stack,
    Drizzle,
    Mix,
}

fn drizzle_issue(cfg: &Integration, review: &Review) -> Option<&'static str> {
    let Some(base) = &review.reports[cfg.reference] else {
        return Some(tr("Choose a light as the reference."));
    };
    if u64::from(base.width) * u64::from(base.height) > 16_000_000
        || base.width.max(base.height) > u32::from(u16::MAX) / 2
    {
        return Some(tr(
            "2× drizzle supports inputs up to 16 MP and 32,767 pixels per side.",
        ));
    }
    let donor = review.reports.iter().enumerate().any(|(i, report)| {
        i != cfg.reference
            && cfg.active(i)
            && report
                .as_ref()
                .is_some_and(|r| (r.width, r.height) == (base.width, base.height))
    });
    (!donor).then(|| tr("Include at least two matching lights in the frame range for drizzle."))
}

fn default_mix(mono: &[bool]) -> Option<Channels> {
    let mut lights = mono
        .iter()
        .enumerate()
        .filter_map(|(i, &ok)| ok.then_some(i));
    let first = lights.next()?;
    let second = lights.next()?;
    Some(Channels {
        sources: [first, second, lights.next().unwrap_or(second)],
        weights: IDENTITY,
        luminance: None,
        amount: 1.,
    })
}

impl Session {
    pub(super) fn deep_controls(&mut self, ui: &mut Ui) {
        let Some(review) = &self.review else { return };
        let cfg = &mut self.recipe.stack;
        let issue = drizzle_issue(cfg, review);
        let initial = default_mix(&review.mono);
        let previous = if cfg.drizzling() {
            Method::Drizzle
        } else if cfg.composing() {
            Method::Mix
        } else {
            Method::Stack
        };
        let mut selected = previous;
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut selected, Method::Stack, tr("Stack"));
            if ui
                .add_enabled(
                    issue.is_none(),
                    Button::selectable(cfg.drizzling(), tr("2× Drizzle")),
                )
                .on_disabled_hover_text(issue.unwrap_or_default())
                .on_hover_text(tr(
                    "Double the width and height using aligned, dithered lights. Rejection is off.",
                ))
                .clicked()
            {
                selected = Method::Drizzle;
            }
            if ui
                .add_enabled(
                    initial.is_some(),
                    Button::selectable(cfg.composing(), tr("Channel mix")),
                )
                .on_disabled_hover_text(tr(
                    "Inspect at least two monochrome FITS lights to mix channels.",
                ))
                .on_hover_text(tr(
                    "Assign mono masters to color channels and optional luminance.",
                ))
                .clicked()
            {
                selected = Method::Mix;
            }
        });
        if selected != previous {
            // Keep the photographer's assignments while comparing with a stack.
            // All and Stack have different scroll areas but share one sequence.
            let key = egui::Id::unique("astro-mix").with((&self.paths, &review.mono));
            if let Some(mix) = cfg.channels.take() {
                ui.data_mut(|data| data.insert_temp(key, mix));
            }
            cfg.drizzle = selected == Method::Drizzle;
            cfg.comet = None;
            self.pick = None;
            if cfg.drizzle {
                cfg.align = true;
            }
            if selected == Method::Mix {
                cfg.channels = ui.data(|data| data.get_temp(key)).or(initial);
            }
            self.view = View::Result;
            self.tool = Tool::Look;
            self.detail = None;
            self.blink = false;
            self.sampling = false;
        }
        if cfg.drizzling()
            && let Some(message) = issue
        {
            ui.colored_label(ui.visuals().warn_fg_color, message);
        }
        if let Some(mix) = &mut cfg.channels {
            let sources = Sources {
                mono: &review.mono,
                names: &self.names,
                paths: &self.paths,
            };
            sources.controls(ui, mix);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Palette {
    Rgb,
    Sho,
    Hoo,
}

impl Palette {
    fn labels(self) -> [&'static str; 3] {
        match self {
            Self::Rgb => ["R", "G", "B"],
            Self::Sho => ["S II", "H-alpha", "O III"],
            Self::Hoo => ["H-alpha", "O III", "O III"],
        }
    }

    fn apply(self, previous: Self, mix: &mut Channels, spare: &mut Option<usize>) {
        mix.weights = IDENTITY;
        let [a, b, c] = mix.sources;
        // Retain the third filter while comparing two- and three-filter palettes.
        mix.sources = match (previous, self) {
            (Self::Sho, Self::Hoo) => {
                *spare = Some(a);
                [b, c, c]
            }
            (Self::Rgb, Self::Hoo) => {
                *spare = Some(c);
                [a, b, b]
            }
            (Self::Hoo, Self::Sho) => [spare.take().unwrap_or(a), a, b],
            (Self::Hoo, Self::Rgb) => [a, b, spare.take().unwrap_or(b)],
            _ => mix.sources,
        };
    }
}

struct Sources<'a> {
    mono: &'a [bool],
    names: &'a [String],
    paths: &'a [PathBuf],
}

impl Sources<'_> {
    fn controls(&self, ui: &mut Ui, mix: &mut Channels) {
        // RGB and SHO are aliases for the same matrix. Only the assignments
        // and weights affect pixels and belong in the saved recipe.
        let key = egui::Id::unique("astro-palette").with((self.paths, self.mono));
        let shared = mix.sources[1] == mix.sources[2];
        let (mut palette, mut spare) = ui
            .data(|data| data.get_temp::<(Palette, Option<usize>)>(key))
            .filter(|&(p, _)| p != Palette::Hoo || shared)
            .unwrap_or((if shared { Palette::Hoo } else { Palette::Rgb }, None));
        ui.horizontal_wrapped(|ui| {
            ui.label(tr("Palette"));
            for (p, label, help) in [
                (Palette::Rgb, "RGB", "Map red, green and blue directly."),
                (
                    Palette::Sho,
                    "SHO",
                    "Map sulfur to red, hydrogen to green and oxygen to blue.",
                ),
                (
                    Palette::Hoo,
                    "HOO",
                    "Map hydrogen to red and oxygen to both green and blue.",
                ),
            ] {
                if ui
                    .selectable_label(p == palette && mix.weights == IDENTITY, tr(label))
                    .on_hover_text(tr(help))
                    .clicked()
                {
                    p.apply(palette, mix, &mut spare);
                    palette = p;
                    ui.data_mut(|data| data.insert_temp(key, (p, spare)));
                }
            }
        });
        ui.small(if palette == Palette::Hoo {
            tr("Oxygen feeds green and blue. Frame range and exclusions do not apply.")
        } else {
            tr("Choose mono FITS lights in RGB output order. Frame range and exclusions do not apply.")
        });
        let labels = palette.labels();
        for (i, label) in labels.into_iter().enumerate() {
            if i == 2 && palette == Palette::Hoo {
                mix.sources[2] = mix.sources[1];
                break;
            }
            let mut source = Some(mix.sources[i]);
            self.picker(ui, i, label, &mut source);
            if let Some(index) = source {
                mix.sources[i] = index;
            }
        }
        self.picker(ui, 3, "L", &mut mix.luminance);
        if mix.luminance.is_some() {
            ui.add(
                Slider::new(&mut mix.amount, 0.0..=1.0)
                    .fixed_decimals(2)
                    .text(tr("L strength")),
            );
        }
        egui::CollapsingHeader::new(tr("Custom channel weights"))
            .id_salt("astro-matrix")
            .default_open(mix.weights != IDENTITY)
            .show(ui, |ui| matrix(ui, &mut mix.weights, labels));
    }

    fn picker(&self, ui: &mut Ui, slot: usize, title: &str, choice: &mut Option<usize>) {
        let name = |i: usize| tr_format!("{0} · {1}", i + 1, self.names[i]);
        let none = tr("No luminance master");
        ui.horizontal(|ui| {
            ui.add_sized(
                [55., ui.spacing().interact_size.y],
                egui::Label::new(tr(title)).truncate(),
            );
            let width = ui.available_width();
            ComboBox::from_id_salt(("astro-source", slot))
                .selected_text(choice.map_or_else(|| none.to_owned(), name))
                .width(width)
                .truncate()
                .show_ui(ui, |ui| {
                    ui.set_max_width(width);
                    if slot == 3 {
                        ui.selectable_value(choice, None, none);
                    }
                    for (i, &mono) in self.mono.iter().enumerate() {
                        if mono
                            && ui
                                .add(Button::selectable(*choice == Some(i), name(i)).truncate())
                                .on_hover_text(self.paths[i].display().to_string())
                                .clicked()
                        {
                            *choice = Some(i);
                        }
                    }
                })
                .response
                .accessible_name(tr_format!("{0} channel source", tr(title)))
                .on_hover_text(
                    choice.map_or_else(|| none.to_owned(), |i| self.paths[i].display().to_string()),
                );
        });
    }
}

fn matrix(ui: &mut Ui, weights: &mut [[f32; 3]; 3], labels: [&str; 3]) {
    ui.small(tr("Each row sets the input weights for one output color."));
    egui::Grid::new("astro-mix-weights")
        .min_col_width(18.)
        .spacing(egui::vec2(5., 3.))
        .show(ui, |ui| {
            ui.small(tr("Out"));
            for label in labels {
                ui.small(tr(label));
            }
            ui.end_row();
            for (output, row) in ["R", "G", "B"].into_iter().zip(weights.iter_mut()) {
                ui.strong(tr(output));
                for (i, value) in row.iter_mut().enumerate() {
                    ui.add(
                        DragValue::new(value)
                            .speed(0.01)
                            .range(0.0..=2.0)
                            .fixed_decimals(2),
                    )
                    .accessible_name(tr_format!(
                        "{0} output, input {1} ({2})",
                        tr(output),
                        i + 1,
                        tr(labels[i])
                    ));
                }
                ui.end_row();
            }
        });
    if ui.small_button(tr("Reset weights")).clicked() {
        *weights = IDENTITY;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::astro::{
        panel::{Action, tests::report},
        recipe::Mode,
    };
    use crate::app::tests::test_app;

    #[test]
    fn mono_presets_keep_file_indices_and_share_oxygen() {
        assert!(default_mix(&[false, true]).is_none());
        assert_eq!(
            default_mix(&[false, true, true]).unwrap().sources,
            [1, 2, 2]
        );
        let mut mix = default_mix(&[true, false, true, true]).unwrap();
        mix.luminance = Some(0);
        mix.weights[1][2] = 0.3;
        let mut spare = None;
        Palette::Sho.apply(Palette::Rgb, &mut mix, &mut spare);
        assert_eq!(mix.weights, IDENTITY);
        assert_eq!(mix.sources, [0, 2, 3]);
        Palette::Hoo.apply(Palette::Sho, &mut mix, &mut spare);
        assert_eq!(mix.sources, [2, 3, 3]);
        Palette::Sho.apply(Palette::Hoo, &mut mix, &mut spare);
        assert_eq!(mix.sources, [0, 2, 3]);
        assert_eq!(mix.luminance, Some(0));
    }

    #[test]
    fn deep_methods_hide_maps_and_limit_linear_masters() {
        test_app("astro_deep_controls", |app, root| {
            let ctx = egui::Context::default();
            let mut session = Session::new(app, vec![root.join("ha.fits"), root.join("o.fits")]);
            let mut review = Review {
                reports: vec![Some(report(4000, 4000)); 2],
                mono: vec![true; 2],
                tan: vec![false; 2],
                warnings: vec![String::new(); 2],
            };
            let cfg = &mut session.recipe.stack;
            cfg.mode = Mode::Deep;
            cfg.robust = true;
            assert!(drizzle_issue(cfg, &review).is_none());
            review.reports.fill(Some(report(4001, 4000)));
            assert!(drizzle_issue(cfg, &review).is_some());
            review.reports.fill(Some(report(4000, 4000)));
            cfg.last = 0;
            assert!(drizzle_issue(cfg, &review).is_some());
            cfg.enabled[1] = false;
            cfg.channels = default_mix(&review.mono);
            session.review = Some(review);
            session.view = View::Coverage;
            assert!(!session.master_available());
            assert!(!session.maps_available());
            ctx.run_ui(Default::default(), |ui| {
                ui.set_width(290.);
                session.workspace(ui, &mut Action::Idle);
            })
            .textures_delta
            .clear();
            assert_eq!(session.view, View::Result);
            let cfg = &mut session.recipe.stack;
            assert_eq!(cfg.channels.take().unwrap().sources, [0, 1, 1]);
            assert_eq!(cfg.last, 0);
            assert!(!cfg.enabled[1]);
            cfg.enabled[1] = true;
            cfg.last = 1;
            cfg.drizzle = true;
            assert!(session.master_available());
            assert!(!session.maps_available());
            session.recipe.stack.drizzle = false;
            assert!(session.maps_available());
        });
    }
}
