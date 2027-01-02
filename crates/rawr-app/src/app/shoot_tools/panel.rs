use super::{Preview, Review, Row, Stage, Tool, name};
use crate::i18n::tr;
use egui::{Context, Id, Ui, vec2};
use std::{path::PathBuf, sync::atomic::Ordering};

pub(super) enum Action {
    None,
    Analyze,
    Apply,
    Export,
    Develop(PathBuf),
    Dismiss,
}

impl Preview {
    pub(super) fn show(&mut self, ui: &mut Ui, w: f32, h: f32) -> bool {
        self.show_positions(ui, w, h, None)
    }

    fn show_positions(
        &mut self,
        ui: &mut Ui,
        w: f32,
        h: f32,
        change: Option<&super::worker::Change>,
    ) -> bool {
        if let Some(img) = self.image.take() {
            self.texture = Some(ui.ctx().load_texture("review", img, Default::default()));
        }
        let Some(t) = &self.texture else { return false };
        let size = t.resolution_vec2();
        let size = size * (w / size.x).min(h / size.y);
        let response = ui.add(
            egui::Image::new(t)
                .fit_to_exact_size(size)
                .sense(egui::Sense::click()),
        );
        if let Some(change) = change.filter(|c| !c.mapping.is_empty()) {
            change
                .tracking
                .overlay(ui.painter(), response.rect, &change.mapping);
        }
        response.clicked()
    }
}
impl Row {
    fn show_people(&mut self, ui: &mut Ui, groups: &[Vec<rawr_core::LocalMask>]) {
        if self.faces.is_empty() {
            return;
        }
        let Some(change) = self.change.as_mut() else {
            ui.horizontal_wrapped(|ui| {
                for (i, face) in self.faces.iter_mut().enumerate() {
                    if let Some(group) = groups.get(i).filter(|g| !g.is_empty()) {
                        face.show(ui, 42., 42.);
                        ui.label(tr_format!("Person {0} · {1} masks", i + 1, group.len()))
                            .on_hover_text(
                                group
                                    .iter()
                                    .map(|m| m.name.as_str())
                                    .collect::<Vec<_>>()
                                    .join("\n"),
                            );
                    }
                }
            });
            return;
        };
        for (i, group) in groups.iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            ui.horizontal_wrapped(|ui| {
                ui.label(tr_format!("Person {0} →", i + 1));
                let selected = change.mapping[i];
                let mut choice = selected;
                ui.selectable_value(&mut choice, None, tr("Skip"));
                for (j, face) in self.faces.iter_mut().enumerate() {
                    let busy = change
                        .mapping
                        .iter()
                        .enumerate()
                        .any(|(k, m)| i != k && *m == Some(j));
                    let reliable = change.tracking.permits(i, j);
                    ui.add_enabled_ui(!busy && reliable, |ui| {
                        let frame =
                            egui::Frame::new()
                                .inner_margin(2.)
                                .fill(if selected == Some(j) {
                                    ui.visuals().selection.bg_fill
                                } else {
                                    egui::Color32::TRANSPARENT
                                });
                        if frame.show(ui, |ui| face.show(ui, 40., 40.)).inner {
                            choice = Some(j);
                        }
                    });
                }
                if selected != choice {
                    change.mapping[i] = choice;
                    self.selected = change.valid();
                }
                if let Some(score) = choice.and_then(|to| change.tracking.confidence(i, to)) {
                    ui.weak(tr_format!(
                        "Brush similarity {0}%",
                        (score * 100.).round() as u32
                    ));
                } else if (0..self.faces.len()).all(|j| !change.tracking.permits(i, j)) {
                    ui.colored_label(
                        ui.visuals().warn_fg_color,
                        tr("Brush position uncertain. Skipped."),
                    );
                }
            });
        }
    }
}

impl Review {
    pub(super) fn panel(&mut self, ctx: &Context) -> Action {
        let mut action = Action::None;
        let modal = egui::Modal::new(Id::unique("shoot-review")).show(ctx, |ui| {
            self.controls(ui, &mut action);
        });
        if modal.should_close() {
            Action::Dismiss
        } else {
            action
        }
    }
    fn controls(&mut self, ui: &mut Ui, action: &mut Action) {
        let size = ui.ctx().content_rect().size() - vec2(60., 80.);
        let width = if matches!(self.stage, Stage::Setup) {
            540.
        } else if self.tool == Tool::Timeline {
            1040.
        } else {
            900.
        };
        ui.set_width(size.x.clamp(320., width));
        let close = if matches!(self.stage, Stage::Applying(_)) {
            tr("Stop applying")
        } else if self.export.is_some() {
            tr("Back to export")
        } else {
            tr("Close")
        };
        ui.horizontal_wrapped(|ui| {
            ui.heading(self.tool.title());
            ui.weak(tr_format!("{0} photos", self.paths.len()));
            if ui.button(close).clicked() {
                *action = Action::Dismiss;
            }
        });
        ui.separator();
        match &self.stage {
            Stage::Setup => {
                self.setup(ui, action);
                return;
            }
            Stage::Applying(progress) => {
                let n = progress.load(Ordering::Acquire);
                ui.label(if self.cancel.load(Ordering::Acquire) {
                    tr("Stopping…")
                } else {
                    tr("Applying reviewed changes…")
                });
                ui.add(
                    egui::ProgressBar::new(n as f32 / self.paths.len() as f32).show_percentage(),
                );
                ui.ctx()
                    .request_repaint_after(std::time::Duration::from_millis(100));
                return;
            }
            Stage::Failed(err) => {
                ui.colored_label(ui.visuals().error_fg_color, err);
                if self.offers_tracking && ui.button(tr("Change settings")).clicked() {
                    self.stage = Stage::Setup;
                }
                if ui.button(tr("Try again")).clicked() {
                    *action = Action::Analyze
                }
                return;
            }
            Stage::Reading(_) => {
                ui.add(
                    egui::ProgressBar::new(self.rows.len() as f32 / self.paths.len() as f32).text(
                        tr_format!(
                            "Analyzing previews locally… {0} / {1}",
                            self.rows.len(),
                            self.paths.len()
                        ),
                    ),
                );
            }
            Stage::Ready => {}
        }
        if self.rows.is_empty() {
            return;
        }
        ui.weak(match self.tool {
            Tool::People if self.track_brushes => tr("Check brush positions on each preview. Red marks subtractions, blue marks edge refinement and green marks other strokes. Click a face to assign it. Uncertain matches are disabled."),
            Tool::People=>tr("Review suggested matches. Click a face to assign it. Only matched portrait layers are added. Face descriptors stay in memory."),
            Tool::Look=>tr("Compare before and after. The checked photos receive editable Develop adjustments."),
            Tool::Object(_)=>tr("Check the new selection on each photo. Point prompts use the same position, and people are indexed left to right. Only checked photos receive the new mask."),
            Tool::Timeline => tr("Pick or edit keyframes along the chronological shoot. Interpolation stops at detected lighting or camera changes until you review and apply."),
            Tool::Check=>tr("Advisory checks on reduced previews. Verify focus, crops and masks at full size in Develop."),
        });
        if let Some(index) = self.inspect {
            self.detail(ui, index, size.y, action);
        } else if self.tool == Tool::Timeline {
            if matches!(self.stage, Stage::Ready) {
                self.timeline_panel(ui, size.y, action);
            }
        } else {
            self.list(ui, size.y, action);
        }
    }

    fn setup(&mut self, ui: &mut Ui, action: &mut Action) {
        ui.label(tr_format!("Reference · {0}", name(&self.paths[0])));
        if self.tool == Tool::People {
            ui.label(tr(
                "Rebuild People and Under Eyes masks on the other photos.",
            ));
            ui.checkbox(&mut self.track_brushes, tr("Track brush corrections"));
            ui.weak(tr("Match painted details near each face on reduced previews. Standalone brushes and painted Subject or Background masks require a single face. Existing mattes are regenerated on apply."));
            if ui.button(tr("Preview matches")).clicked() {
                *action = Action::Analyze;
            }
            return;
        }
        ui.label(tr(
            "Match these characteristics on the other selected photos.",
        ));
        let o = &mut self.options;
        egui::Grid::new("match-options")
            .num_columns(2)
            .show(ui, |ui| {
                ui.checkbox(&mut o.exposure, tr("Exposure"));
                ui.checkbox(&mut o.contrast, tr("Contrast"));
                ui.end_row();
                ui.checkbox(&mut o.wb, tr("White balance"));
                ui.checkbox(&mut o.palette, tr("Color palette"));
                ui.end_row();
                ui.checkbox(&mut o.shadows, tr("Shadow depth"));
                ui.end_row();
            });
        ui.separator();
        ui.weak(tr("Local adjustments · additional AI analysis"));
        ui.checkbox(&mut o.skin, tr("Skin tones"));
        ui.checkbox(&mut o.separation, tr("Subject to background brightness"));
        ui.add(
            egui::Slider::new(&mut o.amount, 0.0..=1.0)
                .text(tr("Strength"))
                .show_value(false),
        );
        ui.label(format!("{:.0}%", 100. * o.amount));
        if ui
            .add_enabled(
                o.amount > 0.
                    && (o.exposure
                        || o.contrast
                        || o.wb
                        || o.palette
                        || o.shadows
                        || o.skin
                        || o.separation),
                egui::Button::new(tr("Preview matches")),
            )
            .clicked()
        {
            *action = Action::Analyze;
        }
    }
    fn detail(&mut self, ui: &mut Ui, index: usize, h: f32, action: &mut Action) {
        if ui.button(tr("Back to review")).clicked() {
            self.inspect = None;
        }
        let row = &mut self.rows[index];
        ui.strong(name(&row.path));
        let width = (ui.available_width() - 12.) / if row.after.is_some() { 2. } else { 1. };
        egui::ScrollArea::vertical()
            .max_height((h - 140.).max(120.))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    for p in [&mut row.before, &mut row.after].into_iter().flatten() {
                        if p.show_positions(ui, width, (h - 270.).max(150.), row.change.as_ref()) {
                            self.inspect = None;
                        }
                    }
                });
                for note in &row.notes {
                    ui.label(note);
                }
                if self.tool == Tool::Check && ui.button(tr("Open in Develop")).clicked() {
                    *action = Action::Develop(row.path.clone());
                }
            });
    }
    fn list(&mut self, ui: &mut Ui, height: f32, action: &mut Action) {
        const N: usize = 6;
        let check = self.tool == Tool::Check;
        let ready = matches!(self.stage, Stage::Ready);
        let mut visible = Vec::new();
        let mut issues = 0;
        let mut count = 0;
        for (idx, r) in self.rows.iter().enumerate() {
            if !check && idx == 0 {
                continue;
            }
            count += usize::from(r.selected());
            issues += usize::from(!r.notes.is_empty());
            if !self.issues_only || !r.notes.is_empty() {
                visible.push(idx);
            }
        }
        ui.horizontal_wrapped(|ui| {
            if check {
                ui.label(tr_format!("{0} photos to review", issues));
                if ui
                    .checkbox(&mut self.issues_only, tr("Only flagged"))
                    .changed()
                {
                    self.page = 0;
                }
                if self.export.is_some()
                    && ui
                        .add_enabled(ready, egui::Button::new(tr("Continue export")))
                        .clicked()
                {
                    *action = Action::Export;
                }
            } else {
                if (self.tool == Tool::Look || self.offers_tracking)
                    && ui.button(tr("Change settings")).clicked()
                {
                    self.cancel.store(true, Ordering::Release);
                    self.stage = Stage::Setup;
                }
                for (label, value) in [(tr("All"), true), (tr("None"), false)] {
                    if ui.button(label).clicked() {
                        for row in &mut self.rows {
                            row.selected = value && row.change.as_ref().is_some_and(|c| c.valid());
                        }
                    }
                }
                if ui
                    .add_enabled(
                        ready && count > 0,
                        egui::Button::new(tr_format!("Apply to {0} photos", count)),
                    )
                    .clicked()
                {
                    *action = Action::Apply;
                }
            }
            if visible.len() > N {
                if ui
                    .add_enabled(self.page > 0, egui::Button::new(tr("Previous")))
                    .clicked()
                {
                    self.page -= 1;
                }
                ui.label(format!("{} / {}", self.page + 1, visible.len().div_ceil(N)));
                if ui
                    .add_enabled(
                        (self.page + 1) * N < visible.len(),
                        egui::Button::new(tr("Next")),
                    )
                    .clicked()
                {
                    self.page += 1;
                }
            }
        });
        let page = self.page;
        egui::ScrollArea::vertical()
            .id_salt(("shoot-rows", page))
            .max_height((height - 145.).max(100.))
            .show(ui, |ui| {
                for index in (!check)
                    .then_some(0)
                    .into_iter()
                    .chain(visible.into_iter().skip(page * N).take(N))
                {
                    let row = &mut self.rows[index];
                    let source = !check && index == 0;
                    ui.separator();
                    ui.push_id(index, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            if let Some(c) = &row.change {
                                ui.add_enabled(
                                    c.valid(),
                                    egui::Checkbox::without_text(&mut row.selected),
                                );
                            }
                            for p in [&mut row.before, &mut row.after].into_iter().flatten() {
                                if p.show_positions(ui, 124., 82., row.change.as_ref()) {
                                    self.inspect = Some(index);
                                }
                            }
                            ui.vertical(|ui| {
                                if source {
                                    ui.strong(tr("Reference"));
                                }
                                if ui.selectable_label(false, name(&row.path)).clicked() {
                                    self.inspect = Some(index);
                                }
                                if self.tool == Tool::People {
                                    row.show_people(ui, &self.groups);
                                }
                                for note in &row.notes {
                                    if row.failed {
                                        ui.colored_label(ui.visuals().error_fg_color, note);
                                    } else {
                                        ui.label(note);
                                    }
                                }
                                if check && row.notes.is_empty() {
                                    ui.weak(tr("No warnings"));
                                }
                            });
                        });
                    });
                }
            });
    }
}
