mod adjust;
mod deep;
mod setup;
mod specialists;
#[cfg(test)]
mod tests;

use super::{
    Output, Session, View,
    recipe::{Mode, Role, Tool},
};
use crate::{i18n::tr, theme};
use egui::{Button, CentralPanel, ComboBox, Frame, Id, Margin, Panel, ScrollArea, Ui, UiBuilder};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Pick {
    First,
    Last,
    Target,
    Comparison,
}

#[derive(Clone, Copy)]
pub(super) enum Action {
    Idle,
    Clear,
    FromLibrary,
    Inspect,
    Group,
    Solve,
    CancelSolve,
    Add(Role),
    Open,
    Stop,
    Save(Output),
}

const WIDE: f32 = 1100.;
const SINGLE: f32 = 740.;

fn rail() -> Frame {
    Frame::new()
        .fill(theme::BG_PANEL)
        .inner_margin(Margin::symmetric(12, 10))
}

// A pane can move from a rail to the center on resize. Keep its scroll
// position, expanded sections and in-progress channel assignments together.
fn scroll_tools(ui: &mut Ui, id: &'static str, show: impl FnOnce(&mut Ui)) {
    ui.scope_builder(UiBuilder::new().scope_id(Id::unique(id)), |ui| {
        ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, show);
    });
}

fn modes(ui: &mut Ui, mode: &mut Mode, compact: bool) {
    let choices = [
        (Mode::Landscape, tr("Milky Way")),
        (Mode::Deep, tr("Deep Sky")),
        (Mode::Trails, tr("Star Trails")),
    ];
    if compact {
        let current = choices
            .iter()
            .find(|(m, _)| m == mode)
            .map(|(_, label)| *label);
        ComboBox::from_id_salt("astro-mode")
            .selected_text(current.unwrap_or_default())
            .show_ui(ui, |ui| {
                for (value, label) in choices {
                    ui.selectable_value(mode, value, label);
                }
            })
            .response
            .accessible_name(tr("Stack mode"));
    } else {
        for (value, label) in choices {
            ui.selectable_value(mode, value, label);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pane {
    Frames,
    Canvas,
    Adjust,
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum Section {
    #[default]
    All,
    Stack,
    Edit,
    Tools,
}

impl View {
    pub(super) fn integration_map(self) -> bool {
        matches!(self, Self::High | Self::Low | Self::Coverage)
    }
}

impl Session {
    pub fn panel(&mut self, ui: &mut Ui) -> Action {
        let mut action = Action::Idle;
        let loading = self.job.is_some() && self.review.is_none();
        let busy = loading || self.saving.is_some() || self.solving;
        let previous_mode = self.recipe.stack.mode;
        Panel::top("astro-actions")
            .frame(
                Frame::new()
                    .fill(theme::BG_TOPBAR)
                    .inner_margin(Margin::symmetric(12, 6)),
            )
            .show(ui, |ui| {
                let width = ui.available_width();
                ui.horizontal_wrapped(|ui| {
                    if busy {
                        self.job_controls(ui, loading, &mut action);
                    } else {
                        modes(ui, &mut self.recipe.stack.mode, width < 600.);
                        ui.separator();
                        if self.review.is_some() {
                            if ui.button(tr("Change files")).clicked() {
                                action = Action::Stop;
                            }
                            if width >= 980. {
                                self.output_controls(ui, &mut action);
                            } else {
                                ui.menu_button(tr("Save…"), |ui| {
                                    self.output_controls(ui, &mut action);
                                    if matches!(action, Action::Save(_)) {
                                        ui.close();
                                    }
                                });
                            }
                            if self.running.is_some() {
                                ui.spinner();
                            }
                        } else {
                            self.inspect_button(ui, &mut action);
                        }
                    }
                });
                if self.error.is_some()
                    || !self.notice.is_empty()
                    || busy && !self.progress.is_empty()
                {
                    ScrollArea::vertical()
                        .id_salt("astro-status")
                        .min_scrolled_height(66.)
                        .max_height(66.)
                        .show(ui, |ui| {
                            if let Some(error) = &self.error {
                                ui.colored_label(ui.visuals().warn_fg_color, error);
                            }
                            if !self.notice.is_empty() {
                                ui.small(&self.notice);
                            }
                            if busy && !self.progress.is_empty() {
                                ui.label(&self.progress);
                            }
                        });
                }
            });

        if previous_mode != self.recipe.stack.mode {
            self.reset_view();
        }
        let reference = self.recipe.stack.reference;
        // Keep the frame list or canvas visible while the worker is busy.
        ui.scope(|ui| {
            if let Some(font) = ui.style_mut().text_styles.get_mut(&egui::TextStyle::Small) {
                font.size = font.size.max(11.);
            }
            if busy {
                ui.disable();
            }
            if self.review.is_none() {
                ui.data_mut(|d| d.remove::<Section>(Id::unique("astro-section")));
                ui.data_mut(|d| d.remove::<Pane>(ui.scope_id().with("astro-pane")));
                self.inspect_tab = false;
                self.setup(ui, &mut action);
            } else {
                self.workspace(ui, &mut action);
            }
        });
        self.sync_specialists(reference);
        action
    }

    fn job_controls(&self, ui: &mut Ui, loading: bool, action: &mut Action) {
        ui.spinner();
        ui.label(if loading {
            tr("Inspecting frames…")
        } else if self.solving {
            tr("Solving star field…")
        } else {
            tr("Saving…")
        });
        if self.solving {
            if ui.button(tr("Cancel solve")).clicked() {
                *action = Action::CancelSolve;
            }
        } else if ui.button(tr("Stop")).clicked() {
            *action = Action::Stop;
        }
    }

    pub(super) fn result_ready(&self) -> bool {
        self.view == View::Result
            && self.saving.is_none()
            && !self.solving
            && self.current()
            && self
                .preview
                .as_ref()
                .is_some_and(|p| p.used >= 2 || p.rejected == 0)
    }

    pub(super) fn master_available(&self) -> bool {
        self.recipe.stack.mode != Mode::Trails && !self.recipe.stack.composing()
    }

    fn output_controls(&self, ui: &mut Ui, action: &mut Action) {
        let setup_help =
            tr("Save a new .rawrastro file beside the reference. Reopen it with the same inputs.");
        if ui
            .add_enabled(self.operation_idle(), Button::new(tr("Save setup")))
            .on_disabled_hover_text(tr("Wait for the current operation to finish."))
            .on_hover_text(setup_help)
            .clicked()
        {
            *action = Action::Save(Output::Setup);
        }
        let ready = self.result_ready();
        let pending =
            tr("Switch to Result and wait for the stack preview. Check any failed matches.");
        for (title, kind, help) in [
            (
                "Save linear master",
                Output::Master,
                "Save a full-resolution linear FITS beside the reference. Excludes edits, painted patches and screen stretch.",
            ),
            (
                "Save edited FITS",
                Output::Fits,
                "Save a full-resolution FITS with edits and painted patches beside the reference. Screen stretch is excluded.",
            ),
            (
                "Save Linear DNG",
                Output::Dng,
                "Save a full-resolution DNG with edits and painted patches beside the reference. Screen stretch is excluded.",
            ),
            (
                "Save 16-bit TIFF",
                Output::Tiff,
                "Save a full-resolution 16-bit sRGB TIFF with edits and painted patches beside the reference. Screen stretch is excluded.",
            ),
        ] {
            if kind == Output::Master && !self.master_available() {
                continue;
            }
            if ui
                .add_enabled(ready, Button::new(tr(title)))
                .on_disabled_hover_text(pending)
                .on_hover_text(tr(help))
                .clicked()
            {
                *action = Action::Save(kind);
            }
        }
        if self.view == View::Result
            && self.tool == Tool::Look
            && let Some([x, y]) = self.detail
            && let Some(report) = self
                .review
                .as_ref()
                .and_then(|review| review.reports.get(self.recipe.stack.reference)?.as_ref())
        {
            let factor = if self.recipe.stack.drizzling() { 2 } else { 1 };
            let pixel = |v: f32, size: u32| {
                ((v * (factor * size) as f32) as u32).min((factor * size).saturating_sub(1))
            };
            let at = [pixel(x, report.width), pixel(y, report.height)];
            for (name, kind, hint) in [
                (
                    "Save 1:1 PNG",
                    Output::Crop(at),
                    "Save up to 1280 × 1280 edited pixels around the inspection point at native size. Screen stretch is excluded.",
                ),
                (
                    "Save detail PNG",
                    Output::Detail(at),
                    "Save a 320 × 320 pixel crop around the inspection point at 2× magnification. Screen stretch is excluded.",
                ),
            ] {
                if ui
                    .add_enabled(ready, Button::new(tr(name)))
                    .on_hover_text(tr(hint))
                    .clicked()
                {
                    *action = Action::Save(kind);
                }
            }
        }
    }

    fn reset_view(&mut self) {
        self.tool = Tool::Look;
        self.view = View::Result;
        self.detail = None;
        self.blink = false;
        self.sampling = false;
        self.pick = None;
    }

    fn workspace(&mut self, ui: &mut Ui, action: &mut Action) {
        let reference = self.recipe.stack.reference;
        if (self.view.integration_map() && !self.maps_available())
            || (self.view == View::Protection && !self.recipe.settings.deep.enabled)
        {
            self.reset_view();
        }
        let map_stack = self
            .view
            .integration_map()
            .then(|| self.recipe.stack.clone());
        let width = ui.available_width();
        let wide = width >= WIDE;
        let single = width < SINGLE;
        let pane_id = ui.scope_id().with("astro-pane");
        let mut pane = if single {
            ui.data(|d| d.get_temp(pane_id)).unwrap_or(Pane::Canvas)
        } else if self.inspect_tab && !wide {
            Pane::Frames
        } else {
            Pane::Adjust
        };
        if !wide {
            Panel::top("astro-pane-switch").show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.selectable_value(&mut pane, Pane::Frames, tr("Frames"));
                    if single {
                        ui.selectable_value(&mut pane, Pane::Canvas, tr("Canvas"));
                    }
                    ui.selectable_value(&mut pane, Pane::Adjust, tr("Adjust"));
                });
            });
        }
        // Only a separate Frames tab suspends point picking. On desktop
        // both side panels remain active alongside the image.
        self.inspect_tab = pane == Pane::Frames;
        self.sync_specialists(reference);
        let pick = self.pick;
        let before = (self.tool, self.blink, self.view, self.source);
        if wide {
            Panel::left("astro-frames")
                .default_size(296.)
                .size_range(264. ..=(width * 0.26).min(390.))
                .frame(rail())
                .show(ui, |ui| self.frames(ui));
        }
        if single {
            CentralPanel::default()
                .frame(rail())
                .show(ui, |ui| match pane {
                    Pane::Frames => self.frames(ui),
                    Pane::Canvas => self.image_area(ui),
                    Pane::Adjust => self.adjustments(ui, action),
                });
            if self.pick.is_some() && self.pick != pick
                || pane == Pane::Frames && before != (self.tool, self.blink, self.view, self.source)
            {
                pane = Pane::Canvas;
                self.inspect_tab = false;
            }
        } else {
            Panel::right("astro-adjust")
                .default_size(340.)
                .size_range(300. ..=(ui.available_width() - 400.).min(460.))
                .frame(rail())
                .show(ui, |ui| {
                    if pane == Pane::Frames {
                        self.frames(ui);
                    } else {
                        self.adjustments(ui, action);
                    }
                });
            CentralPanel::default()
                .frame(
                    Frame::new()
                        .fill(theme::BG_CANVAS)
                        .inner_margin(Margin::symmetric(8, 6)),
                )
                .show(ui, |ui| self.image_area(ui));
        }
        ui.data_mut(|d| d.insert_temp(pane_id, if single { pane } else { Pane::Canvas }));
        if self.view.integration_map()
            && (!self.maps_available() || map_stack.is_some_and(|stack| stack != self.recipe.stack))
        {
            self.view = View::Result;
        }
        if self.tool != Tool::Look || !matches!(self.view, View::Result | View::Source) {
            self.detail = None;
        }
        if self.tool != Tool::Look || self.view != View::Source {
            self.blink = false;
        }
        if self.tool != Tool::Look || !matches!(self.view, View::Result | View::Gradient) {
            self.sampling = false;
        }
    }

    fn maps_available(&self) -> bool {
        let cfg = &self.recipe.stack;
        cfg.robust && cfg.mode != Mode::Trails && !cfg.drizzling() && !cfg.composing()
    }

    fn frames(&mut self, ui: &mut Ui) {
        let height = ui.available_height();
        scroll_tools(ui, "astro-frame-tools", |ui| self.inspector(ui, height));
    }

    fn adjustments(&mut self, ui: &mut Ui, action: &mut Action) {
        let id = Id::unique("astro-section");
        let mut section = ui.data(|d| d.get_temp::<Section>(id)).unwrap_or_default();
        let previous = section;
        ui.horizontal_wrapped(|ui| {
            for (value, label) in [
                (Section::All, "All"),
                (Section::Stack, "Stack"),
                (Section::Edit, "Edit"),
                (Section::Tools, "Tools"),
            ] {
                ui.selectable_value(&mut section, value, tr(label));
            }
        });
        if previous != section {
            self.pick = None;
            ui.data_mut(|d| d.insert_temp(id, section));
        }
        ui.separator();
        let scroll = match section {
            Section::All => "astro-controls",
            Section::Stack => "astro-controls-stack",
            Section::Edit => "astro-controls-edit",
            Section::Tools => "astro-controls-tools",
        };
        scroll_tools(ui, scroll, |ui| self.controls(ui, section, action));
    }

    fn image_area(&mut self, ui: &mut Ui) {
        let height = ui.available_height();
        let compact = ui.available_width() < 500. || height < 400.;
        ui.horizontal_wrapped(|ui| {
            let views = [
                (View::Result, "Result"),
                (View::Source, "Source"),
                (View::Sky, "Sky"),
                (View::Mask(0), "Stars"),
                (View::Mask(1), "Nebula"),
                (View::Mask(2), "Background"),
                (View::Protection, "Protected"),
                (View::Gradient, "Gradient"),
                (View::High, "High rejection"),
                (View::Low, "Low rejection"),
                (View::Coverage, "Coverage"),
            ];
            let selected = self.view;
            let mut buttons = |ui: &mut Ui| {
                for (v, key) in views {
                    if (v == View::Sky && self.recipe.stack.mode == Mode::Deep)
                        || (v == View::Protection && !self.recipe.settings.deep.enabled)
                        || (v.integration_map() && !self.maps_available())
                    {
                        continue;
                    }
                    if ui.selectable_label(self.view == v, tr(key)).clicked() {
                        self.pick = None;
                        if !matches!(v, View::Result | View::Gradient) {
                            self.sampling = false;
                        }
                        self.view = v;
                        self.tool = Tool::Look;
                        self.stop_blink();
                    }
                }
            };
            if compact {
                let name = views
                    .into_iter()
                    .find(|&(v, _)| v == selected)
                    .map(|(_, key)| tr(key));
                ComboBox::from_id_salt("astro-view")
                    .selected_text(name.unwrap_or_default())
                    .show_ui(ui, buttons)
                    .response
                    .accessible_name(tr("Preview view"));
            } else {
                buttons(ui);
            }
        });
        let limit = (ui.available_height() * 0.42).max(0.);
        let bottom = ui.available_rect_before_wrap().bottom();
        let tools = Panel::bottom("astro-brush")
            .frame(Frame::new().inner_margin(Margin::symmetric(0, 3)))
            .show_separator_line(false)
            .show(ui, |ui| {
                ui.set_max_height(limit);
                ScrollArea::vertical()
                    .id_salt("astro-preview-tools")
                    .min_scrolled_height(0.)
                    .max_height(limit)
                    .show(ui, |ui| {
                        self.preview_info(ui);
                        self.brush_bar(ui);
                    });
            });
        // A bottom panel is positioned using its preceding height. Wrapped
        // tools can change that height when switching views or resizing.
        if (tools.response.rect.bottom() - bottom).abs() > 1. {
            ui.ctx().request_repaint();
        }
        if ui.available_height() > 16. && ui.available_width() > 16. {
            self.canvas(ui, ui.available_height());
        }
    }

    fn preview_info(&mut self, ui: &mut Ui) {
        if matches!(self.view, View::Result | View::Source | View::Gradient) {
            ui.horizontal_wrapped(|ui| {
                if self.view != View::Gradient {
                    ui.checkbox(&mut self.auto_stretch, tr("Auto stretch · screen only"))
                        .on_hover_text(tr("Reveal faint detail in Result and Source without changing the saved pixels."));
                }
                if self.view != View::Source && self.tool == Tool::Look {
                    self.sample_controls(ui);
                }
                if self.sampling || self.view == View::Gradient {
                    return;
                }
                if let Some(pick) = self.pick {
                    ui.small(pick.prompt());
                    if ui.small_button(tr("Cancel")).clicked() {
                        self.pick = None;
                    }
                } else if self.tool == Tool::Look && self.detail.is_some() {
                    if ui.small_button(tr("Close 1:1")).clicked() {
                        self.detail = None;
                    }
                } else if self.tool == Tool::Look && !self.blink {
                    ui.small(if self.view == View::Source {
                        tr("Click for 1:1 original")
                    } else {
                        tr("Click for 1:1 result")
                    });
                }
                if self.blink && ui.button(tr("Stop blink")).clicked() {
                    self.stop_blink();
                }
            });
            if self.sampling {
                ui.small(tr("Click clear sky to add a sample. Right-click to remove the nearest. The fit is automatic until three samples form a triangle."));
            } else if self.view == View::Gradient && self.recipe.settings.deep.enabled {
                ui.small(tr(
                    "Fitted sky background. Adjust Gradient removal in Deep sky stretch.",
                ));
            } else if self.view == View::Gradient {
                ui.small(tr(
                    "Fitted sky background. Adjust Light pollution to control how much is removed.",
                ));
            }
        } else if self.view.integration_map() {
            ui.small(match self.view {
                View::Coverage => tr("Brighter pixels have more accepted samples."),
                _ if !self.recipe.stack.reject => tr("Clipping is off. No samples are rejected."),
                View::High => tr("Brighter pixels have more rejected high samples."),
                _ => tr("Brighter pixels have more rejected low samples."),
            });
        }
        if let Some(preview) = &self.preview
            && self.shown.as_ref().is_some_and(|s| s.view == self.view)
        {
            let size = preview.texture.resolution_vec2();
            let index = self.inspected_source();
            ui.horizontal_wrapped(|ui| {
                ui.small(tr_format!(
                    "Preview {0} × {1}",
                    size.x as usize,
                    size.y as usize
                ));
                if self.view == View::Source {
                    if self.pick.is_none() {
                        ui.checkbox(&mut self.markers, tr("Mark stars and streaks"));
                    }
                    ui.add(
                        egui::Label::new(egui::RichText::new(&self.names[index]).small())
                            .truncate(),
                    );
                } else {
                    ui.small(tr_format!("{0} lights used", preview.used));
                    if self.view != View::Result {
                        ui.small(tr("Switch to Result to save the image."));
                    }
                    if preview.holes > 0
                        && self.recipe.stack.drizzling()
                        && self.shown.as_ref().is_some_and(|s| s.recipe.stack == self.recipe.stack)
                    {
                        ui.colored_label(
                            theme::ACCENT_COPPER,
                            tr_format!("{0} uncovered preview pixels filled from the reference", preview.holes),
                        )
                        .on_hover_text(tr("Increase the drop size or include more dithered lights for better coverage."));
                    }
                    if preview.rejected > 0 {
                        ui.colored_label(
                            theme::ACCENT_COPPER,
                            tr_format!("{0} skipped · check Frames", preview.rejected),
                        );
                    }
                }
            });
        }
    }
}
