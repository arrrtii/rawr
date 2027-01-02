//! Assemble the ordered sequence before starting the background inspection.
use super::{Action, Mode, Role, Session, Tool, rail};
use crate::{i18n::tr, theme};
use egui::{
    Align, Button, CentralPanel, Frame, Label, Layout, Panel, RichText, ScrollArea, Ui, vec2,
};

const ROLE: f32 = 104.;
const GROUP: f32 = 68.;
const REFERENCE: f32 = 92.;

impl Session {
    fn lights(&self) -> usize {
        self.recipe
            .roles
            .iter()
            .filter(|&&r| r == Role::Light)
            .count()
    }

    fn setup_issue(&self) -> Option<&'static str> {
        let cfg = &self.recipe.stack;
        if !self.recipe.roles.contains(&Role::Light) {
            Some(tr("Add a light frame to inspect the sequence."))
        } else if self.recipe.roles.get(cfg.reference) != Some(&Role::Light) {
            Some(tr("Choose a light as the reference."))
        } else if self.invalid_mix() {
            Some(tr(
                "Restore the Light role for channel sources or clear the mix before inspection.",
            ))
        } else if cfg
            .strokes
            .iter()
            .any(|s| s.tool == Tool::Patch && self.recipe.roles.get(s.source) != Some(&Role::Light))
        {
            Some(tr(
                "Restore the Light role for painted sources or clear the brush corrections.",
            ))
        } else {
            None
        }
    }

    fn invalid_mix(&self) -> bool {
        self.recipe.stack.channels.as_ref().is_some_and(|mix| {
            mix.inputs()
                .any(|i| self.recipe.roles.get(i) != Some(&Role::Light))
        })
    }

    pub(super) fn inspect_button(&self, ui: &mut Ui, action: &mut Action) {
        let issue = self.setup_issue();
        let mut button = Button::new(tr("Inspect frames"));
        if issue.is_none() {
            button = Button::new(
                RichText::new(tr("Inspect frames"))
                    .strong()
                    .color(theme::TEXT_ON_COPPER),
            )
            .fill(theme::appearance(ui).accent());
        }
        if ui
            .add_enabled(issue.is_none(), button)
            .on_disabled_hover_text(issue.unwrap_or_default())
            .clicked()
        {
            *action = Action::Inspect;
        }
    }

    pub(super) fn setup(&mut self, ui: &mut Ui, action: &mut Action) {
        let compact = ui.available_width() < super::SINGLE;
        if !compact {
            Panel::left("astro-calibration")
                .default_size(314.)
                .size_range(264. ..=(ui.available_width() - 440.).min(420.))
                .frame(rail())
                .show(ui, |ui| {
                    ScrollArea::vertical()
                        .id_salt("astro-calibration-tools")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.strong(tr("Sequence"));
                            self.mode_hint(ui);
                            ui.add_space(8.);
                            ui.separator();
                            ui.strong(tr("Calibration"));
                            self.calibration(ui, action);
                        });
                });
        }
        CentralPanel::default()
            .frame(Frame::new().fill(theme::BG_CANVAS).inner_margin(14))
            .show(ui, |ui| {
                let height = ui.available_height();
                ScrollArea::vertical()
                    .id_salt("astro-file-actions")
                    .min_scrolled_height(0.)
                    .max_height(height * 0.6)
                    .show(ui, |ui| {
                        self.file_actions(ui, action);
                        if compact {
                            self.mode_hint(ui);
                            egui::CollapsingHeader::new(tr("Calibration"))
                                .id_salt("astro-calibration-options")
                                .show(ui, |ui| self.calibration(ui, action));
                        }
                        if !self.paths.is_empty() {
                            if let Some(issue) = self.setup_issue() {
                                ui.colored_label(ui.visuals().warn_fg_color, issue);
                            }
                            if self.invalid_mix() && ui.button(tr("Clear channel mix")).clicked() {
                                self.recipe.stack.channels = None;
                            }
                            if !self.recipe.stack.strokes.is_empty()
                                && ui.button(tr("Clear all brush corrections")).clicked()
                            {
                                self.recipe.stack.strokes = Default::default();
                                self.redo.clear();
                            }
                            ui.small(tr("Match lights and calibration frames by group (1–999). Use 0 to share a calibration frame across groups."));
                        }
                    });
                ui.separator();
                if self.paths.is_empty() {
                    let space = ((ui.available_height() - 96.) * 0.42).max(0.);
                    ScrollArea::vertical().id_salt("astro-empty").show(ui, |ui| {
                        ui.vertical_centered(|ui| {
                            ui.add_space(space);
                            ui.heading(tr("Drop files here"));
                            ui.label(tr("Add lights from disk or use your Library selection."));
                            ui.small(tr("Calibration frames are optional."));
                        });
                    });
                } else {
                    self.file_list(ui);
                }
            });
    }

    fn mode_hint(&self, ui: &mut Ui) {
        ui.label(match self.recipe.stack.mode {
            Mode::Landscape => tr("Align the stars and keep the landscape from your reference. Choose a sequence taken on a fixed tripod."),
            Mode::Deep => tr("Align a star field, or open one image to separate stars, stretch faint signal and correct gradients."),
            Mode::Trails => tr("Combine unaligned lights in the order shown. Use a fixed tripod and choose your foreground reference."),
        });
        ui.small(tr("Use original RAW or FITS lights. Calibration is optional. Develop and Compose edits stay on the originals."));
    }

    fn file_actions(&self, ui: &mut Ui, action: &mut Action) {
        let populated = !self.paths.is_empty();
        ui.horizontal_wrapped(|ui| {
            ui.strong(tr_format!(
                "{0} lights · {1} files",
                self.lights(),
                self.paths.len()
            ));
            if ui.button(tr("Add lights…")).clicked() {
                *action = Action::Add(Role::Light);
            }
            if ui
                .button(tr("Add from Library"))
                .on_hover_text(tr("Add the current Library selection as light frames."))
                .clicked()
            {
                *action = Action::FromLibrary;
            }
            let help = tr(
                "Choose the same input files first. The setup matches them by filename and size.",
            );
            if ui
                .add_enabled(populated, Button::new(tr("Load setup…")))
                .on_hover_text(help)
                .on_disabled_hover_text(help)
                .clicked()
            {
                *action = Action::Open;
            }
            if ui
                .add_enabled(populated, Button::new(tr("Clear list")))
                .clicked()
            {
                *action = Action::Clear;
            }
        });
    }

    fn calibration(&mut self, ui: &mut Ui, action: &mut Action) {
        ui.small(tr("Use matching camera settings and dimensions. Match dark exposure to lights and flat dark exposure to flats."));
        for (name, role, help) in [
            (
                "Darks…",
                Role::Dark,
                "Remove thermal signal and identify hot pixels.",
            ),
            (
                "Flats…",
                Role::Flat,
                "Correct uneven illumination and dust shadows.",
            ),
            (
                "Flat darks…",
                Role::FlatDark,
                "Subtract the dark signal in your flats.",
            ),
            (
                "Bias…",
                Role::Bias,
                "Correct the sensor offset when no matching dark is available.",
            ),
        ] {
            let count = self.recipe.roles.iter().filter(|&&r| r == role).count();
            ui.horizontal(|ui| {
                if ui
                    .add(Button::new(tr(name)).min_size(egui::vec2(114., 24.)))
                    .on_hover_text(tr(help))
                    .clicked()
                {
                    *action = Action::Add(role);
                }
                ui.weak(tr_format!("{0} files", count));
            });
        }
        ui.checkbox(&mut self.recipe.cosmetic, tr("Correct bad pixels"))
            .on_hover_text(tr("Use dark frames to identify sensor defects."));
        ui.separator();
        ui.strong(tr("Groups"));
        ui.small(tr(
            "Assign groups from capture metadata. Review the numbers before inspection.",
        ));
        if ui
            .add_enabled(!self.paths.is_empty(), Button::new(tr("Group by metadata")))
            .clicked()
        {
            *action = Action::Group;
        }
    }

    fn file_list(&mut self, ui: &mut Ui) {
        let name_width =
            (ui.available_width() >= 560. && ui.available_height() > 100.).then(|| {
                // Reserve a gutter for the scroll bar so columns stay aligned as the list grows.
                let width = ui.available_width()
                    - ROLE
                    - GROUP
                    - REFERENCE
                    - 3. * ui.spacing().item_spacing.x
                    - 16.;
                ui.horizontal(|ui| {
                    ui.allocate_ui_with_layout(
                        vec2(width, 20.),
                        Layout::left_to_right(Align::Center),
                        |ui| {
                            ui.set_width(width);
                            ui.weak(tr("File name"));
                        },
                    );
                    for (title, width) in [
                        (tr("Role"), ROLE),
                        (tr("Group"), GROUP),
                        (tr("Reference"), REFERENCE),
                    ] {
                        ui.add_sized(
                            [width, 20.],
                            Label::new(RichText::new(title).weak()).truncate(),
                        );
                    }
                });
                width
            });
        let row_height = if name_width.is_some() { 27. } else { 56. };
        ScrollArea::vertical()
            .id_salt("astro-setup")
            .auto_shrink([false, false])
            .min_scrolled_height(0.)
            .show_rows(ui, row_height, self.paths.len(), |ui, range| {
                for i in range {
                    ui.push_id(i, |ui| {
                        ui.set_min_height(row_height);
                        self.setup_row(ui, i, name_width);
                    });
                }
            });
    }

    fn setup_row(&mut self, ui: &mut Ui, i: usize, name_width: Option<f32>) {
        ui.horizontal(|ui| {
            if let Some(width) = name_width {
                ui.allocate_ui_with_layout(
                    vec2(width, 24.),
                    Layout::left_to_right(Align::Center),
                    |ui| {
                        ui.set_width(width);
                        self.file_label(ui, i);
                    },
                );
                self.choose_role(ui, i);
                self.group_and_reference(ui, i, false);
            } else {
                self.choose_role(ui, i);
                self.file_label(ui, i);
            }
        });
        if name_width.is_none() {
            ui.horizontal(|ui| self.group_and_reference(ui, i, true));
        }
    }

    fn file_label(&self, ui: &mut Ui, i: usize) {
        ui.add_sized(
            [26., ui.spacing().interact_size.y],
            Label::new(RichText::new((i + 1).to_string()).weak()),
        );
        ui.add(Label::new(&self.names[i]).truncate())
            .on_hover_text(self.paths[i].display().to_string());
    }

    fn choose_role(&mut self, ui: &mut Ui, i: usize) {
        let role = &mut self.recipe.roles[i];
        let was = *role;
        egui::ComboBox::from_id_salt("role")
            .width(ROLE)
            .truncate()
            .selected_text(role.label())
            .show_ui(ui, |ui| {
                for r in [
                    Role::Light,
                    Role::Dark,
                    Role::Flat,
                    Role::FlatDark,
                    Role::Bias,
                    Role::Ignore,
                ] {
                    ui.selectable_value(role, r, r.label());
                }
            })
            .response
            .accessible_name(tr_format!("Role for {0}", self.names[i]));
        let cfg = &mut self.recipe.stack;
        if *role != was {
            cfg.enabled[i] = true;
            if *role == Role::Light {
                self.recipe.groups[i] = self.recipe.groups[i].max(1);
                if self.recipe.roles[cfg.reference] != Role::Light {
                    cfg.reference = i;
                }
            } else if cfg.reference == i
                && let Some(n) = self.recipe.roles.iter().position(|v| *v == Role::Light)
            {
                cfg.reference = n;
                cfg.enabled[n] = true;
            }
        }
    }

    fn group_and_reference(&mut self, ui: &mut Ui, i: usize, compact: bool) {
        let role = self.recipe.roles[i];
        if role == Role::Ignore {
            return;
        }
        let min = u16::from(role == Role::Light);
        let cfg = &mut self.recipe.stack;
        if compact {
            ui.label(tr("Group"));
        }
        let height = ui.spacing().interact_size.y;
        ui.add_sized(
            [GROUP, height],
            egui::DragValue::new(&mut self.recipe.groups[i]).range(min..=999),
        )
        .accessible_name(tr_format!("Calibration group for {0}", self.names[i]));
        if role != Role::Light {
            return;
        }
        let reference = tr_format!("Use {0} as reference", self.names[i]);
        if ui
            .add_sized(
                [REFERENCE, height],
                egui::RadioButton::new(
                    cfg.reference == i,
                    if compact { tr("Reference") } else { "" },
                ),
            )
            .accessible_name(&reference)
            .on_hover_text(reference)
            .clicked()
        {
            cfg.reference = i;
            cfg.enabled[i] = true;
        }
    }
}
