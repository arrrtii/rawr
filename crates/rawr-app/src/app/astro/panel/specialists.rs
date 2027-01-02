//! Source measurements for ordinary Deep Sky stacks.
#[cfg(test)]
mod tests;

use super::super::recipe::{Recipe, Track};
use super::{Action, Mode, Output, Pick, Role, Session, Tool, View};
use crate::i18n::tr;
use egui::{Button, CollapsingHeader, DragValue, Ui};

impl Pick {
    pub(in super::super) fn prompt(self) -> &'static str {
        match self {
            Self::First | Self::Last => tr("Click the comet nucleus."),
            Self::Target => tr("Click the target star."),
            Self::Comparison => tr("Click the comparison star."),
        }
    }

    fn comet(self) -> bool {
        matches!(self, Self::First | Self::Last)
    }
}

fn included(recipe: &Recipe) -> impl DoubleEndedIterator<Item = usize> + '_ {
    recipe
        .roles
        .iter()
        .enumerate()
        .filter_map(|(i, role)| (*role == Role::Light && recipe.stack.active(i)).then_some(i))
}

// The reference remains included even when it lies outside the slider range.
fn endpoints(recipe: &Recipe) -> Option<[usize; 2]> {
    let mut lights = included(recipe);
    Some([lights.next()?, lights.next_back()?])
}

impl Session {
    pub(in super::super) fn regular_deep(&self) -> bool {
        let cfg = &self.recipe.stack;
        cfg.mode == Mode::Deep && !cfg.drizzling() && !cfg.composing()
    }

    pub(in super::super) fn dimensions(&self, i: usize) -> Option<(u32, u32)> {
        let report = self.review.as_ref()?.reports.get(i)?.as_ref()?;
        Some((report.width, report.height))
    }

    fn matching_anchors(&self, frames: [usize; 2]) -> bool {
        let size = self.dimensions(self.recipe.stack.reference);
        size.is_some() && frames.iter().all(|&i| self.dimensions(i) == size)
    }

    fn track_from_marks(&self) -> Option<Track> {
        let [Some((a, first)), Some((b, last))] = self.comet_marks else {
            return None;
        };
        let frames = endpoints(&self.recipe)?;
        let points = [first, last];
        (frames == [a, b]
            && (self.review.is_none() || self.matching_anchors(frames))
            && points.iter().flatten().all(|v| (0.0..=1.0).contains(v)))
        .then_some(Track { frames, points })
    }

    pub(super) fn sync_specialists(&mut self, previous_reference: usize) {
        if self.recipe.stack.reference != previous_reference {
            let p = &mut self.recipe.photometry;
            if p.target.is_some() || p.comparison.is_some() {
                p.target = None;
                p.comparison = None;
                self.notice = tr("Reference changed. Mark the photometry stars again.").into();
            }
        }
        if self.recipe.stack.comet.is_none() && self.pick.is_none() && self.comet_marks == [None; 2]
        {
            return;
        }
        // A saved setup contains a complete track but no transient button state.
        if let Some(track) = &self.recipe.stack.comet {
            self.comet_marks = std::array::from_fn(|i| Some((track.frames[i], track.points[i])));
            if !self.regular_deep() || self.track_from_marks().is_none() {
                self.recipe.stack.comet = None;
                self.notice =
                    tr("Comet tracking is off. Check the first and last included lights.").into();
            }
        }
        if let Some(frames) = endpoints(&self.recipe) {
            for (mark, frame) in self.comet_marks.iter_mut().zip(frames) {
                if mark.is_some_and(|(i, _)| i != frame) {
                    *mark = None;
                }
            }
        } else {
            self.comet_marks = [None; 2];
        }
        if self.pick.is_some_and(|pick| !self.can_mark(pick)) {
            self.pick = None;
        }
    }

    fn source_for(&self, pick: Pick) -> Option<usize> {
        if !self.regular_deep() {
            return None;
        }
        let [first, last] = endpoints(&self.recipe)?;
        match pick {
            Pick::First => Some(first),
            Pick::Last => Some(last),
            Pick::Target | Pick::Comparison => {
                (!self.recipe.stack.tracking()).then_some(self.recipe.stack.reference)
            }
        }
    }

    fn can_mark(&self, pick: Pick) -> bool {
        self.view == View::Source
            && self.tool == Tool::Look
            && !self.blink
            && !self.inspect_tab
            && self.source_for(pick) == Some(self.source)
    }

    fn arm(&mut self, pick: Pick) {
        let Some(source) = self.source_for(pick) else {
            return;
        };
        self.stop_blink();
        self.view = View::Source;
        self.tool = Tool::Look;
        self.detail = None;
        self.sampling = false;
        self.source = source;
        self.pick = Some(pick);
    }

    pub(in super::super) fn mark_source(&mut self, pick: Pick, at: [f32; 2]) {
        if self.pick != Some(pick)
            || !self.can_mark(pick)
            || !at.iter().all(|v| (0.0..=1.0).contains(v))
        {
            return;
        }
        match pick {
            Pick::First | Pick::Last => {
                let slot = usize::from(pick == Pick::Last);
                self.comet_marks[slot] = Some((self.source, at));
                if self.recipe.stack.tracking() {
                    self.recipe.stack.comet = self.track_from_marks();
                }
            }
            Pick::Target => self.recipe.photometry.target = Some(at),
            Pick::Comparison => self.recipe.photometry.comparison = Some(at),
        }
        self.pick = None;
    }

    pub(super) fn specialist_controls(&mut self, ui: &mut Ui, action: &mut Action) {
        if !self.regular_deep() || self.review.is_none() {
            return;
        }
        let comet = CollapsingHeader::new(tr("Comet tracking"))
            .id_salt("astro-comet")
            .show(ui, |ui| self.comet_controls(ui));
        let photometry = CollapsingHeader::new(tr("Aperture photometry"))
            .id_salt("astro-photometry")
            .show(ui, |ui| self.photometry_controls(ui, action));
        if self.pick.is_some_and(|pick| {
            if pick.comet() {
                comet.fully_closed()
            } else {
                photometry.fully_closed()
            }
        }) {
            self.pick = None;
        }
        CollapsingHeader::new(tr("WCS mosaic"))
            .id_salt("astro-mosaic")
            .show(ui, |ui| self.mosaic_controls(ui, action));
    }

    fn pick_button(&mut self, ui: &mut Ui, pick: Pick, title: &str) {
        let armed = self.pick == Some(pick);
        if ui
            .add(Button::selectable(armed, title).wrap())
            .on_hover_text(pick.prompt())
            .clicked()
        {
            if armed {
                self.pick = None;
            } else {
                self.arm(pick);
            }
        }
    }

    fn comet_controls(&mut self, ui: &mut Ui) {
        let Some([first, last]) = endpoints(&self.recipe) else {
            ui.small(tr("Include at least two lights to track a comet."));
            return;
        };
        if !self.matching_anchors([first, last]) {
            ui.small(tr(
                "Choose first and last lights with the same dimensions as the reference.",
            ));
            return;
        }
        ui.small(tr("Mark the nucleus on the first and last included lights. Narrow the frame range if needed."));
        ui.small(tr("Motion follows a straight line using capture times when available, otherwise light order."));
        for (slot, pick, label) in [
            (0, Pick::First, tr_format!("Mark first · {0}", first + 1)),
            (1, Pick::Last, tr_format!("Mark last · {0}", last + 1)),
        ] {
            ui.horizontal_wrapped(|ui| {
                self.pick_button(ui, pick, &label);
                if let Some((frame, _)) = self.comet_marks[slot] {
                    ui.small(tr_format!("Marked frame {0}", frame + 1));
                }
            });
        }
        let track = self.track_from_marks();
        let mut active = self.recipe.stack.tracking();
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(
                    track.is_some(),
                    egui::Checkbox::new(&mut active, tr("Track comet")),
                )
                .on_disabled_hover_text(tr("Mark the nucleus on both frames first."))
                .changed()
            {
                self.recipe.stack.comet = if active { track } else { None };
                self.pick = None;
            }
            if ui
                .add_enabled(
                    self.comet_marks.iter().any(Option::is_some),
                    Button::new(tr("Clear marks")),
                )
                .clicked()
            {
                self.comet_marks = [None; 2];
                self.recipe.stack.comet = None;
                self.pick = None;
            }
        });
    }

    fn photometry_controls(&mut self, ui: &mut Ui, action: &mut Action) {
        if self.recipe.stack.tracking() {
            ui.small(tr("Turn off comet tracking to measure stars."));
            return;
        }
        if endpoints(&self.recipe).is_none() {
            ui.small(tr("Include at least two lights for photometry."));
            return;
        }
        ui.small(tr_format!(
            "Mark two stars on reference frame {0}. Measurements use Align stars and ignore edits.",
            self.recipe.stack.reference + 1
        ));
        ui.horizontal_wrapped(|ui| {
            self.pick_button(ui, Pick::Target, tr("Mark target"));
            self.pick_button(ui, Pick::Comparison, tr("Mark comparison"));
        });
        let dimensions = self.dimensions(self.recipe.stack.reference);
        let p = &mut self.recipe.photometry;
        ui.horizontal_wrapped(|ui| {
            let label = ui.label(tr("Radius (native px)"));
            ui.add(DragValue::new(&mut p.radius).range(1.5..=40.).speed(0.1))
                .labelled_by(label.id);
        });
        ui.horizontal_wrapped(|ui| {
            let label = ui.label(tr("Linear saturation"));
            let speed = (p.saturation * 0.01).max(0.001);
            ui.add(
                DragValue::new(&mut p.saturation)
                    .range(0.01..=1e6)
                    .speed(speed)
                    .max_decimals(4),
            )
            .labelled_by(label.id);
        });
        if (p.target.is_some() || p.comparison.is_some())
            && ui.small_button(tr("Clear apertures")).clicked()
        {
            p.target = None;
            p.comparison = None;
            self.pick = None;
        }
        let ready = if let (Some([tx, ty]), Some([cx, cy]), Some((w, h))) =
            (p.target, p.comparison, dimensions)
        {
            let separate = ((tx - cx) * w as f32).hypot((ty - cy) * h as f32) > 2. * p.radius;
            if !separate {
                ui.small(tr(
                    "The apertures overlap. Reduce the radius or choose another comparison star.",
                ));
            }
            separate
        } else {
            ui.small(tr("Choose a target and a separate comparison star."));
            false
        };
        self.source_export(
            ui,
            action,
            ready,
            Output::Photometry,
            tr("Save photometry CSV"),
        );
    }

    fn mosaic_controls(&mut self, ui: &mut Ui, action: &mut Action) {
        if self.recipe.stack.tracking() {
            ui.small(tr("Turn off comet tracking to save a mosaic."));
            return;
        }
        let Some(review) = &self.review else { return };
        let total = included(&self.recipe).count();
        let solved = included(&self.recipe)
            .filter(|&i| review.tan.get(i) == Some(&true))
            .count();
        ui.small(tr_format!(
            "{0} of {1} included lights have TAN WCS.",
            solved,
            total
        ));
        ui.small(tr("Include at least two panels, all with TAN WCS. Export each plate-solved panel as FITS and reopen the files together."));
        ui.small(tr("The mosaic ignores stack edits and star alignment."));
        self.source_export(
            ui,
            action,
            solved >= 2 && solved == total,
            Output::Mosaic,
            tr("Save mosaic FITS"),
        );
    }

    pub(super) fn operation_idle(&self) -> bool {
        self.running.is_none() && self.saving.is_none() && !self.solving && self.stroke.is_none()
    }

    fn source_export(
        &mut self,
        ui: &mut Ui,
        action: &mut Action,
        ready: bool,
        output: Output,
        title: &str,
    ) {
        if ui
            .add_enabled(ready && self.operation_idle(), Button::new(title).wrap())
            .on_disabled_hover_text(if ready {
                tr("Wait for the current operation to finish.")
            } else {
                tr("Check the source frames and settings above.")
            })
            .clicked()
        {
            self.stop_blink();
            self.pick = None;
            *action = Action::Save(output);
        }
    }
}
