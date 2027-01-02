use super::{
    Session, View,
    integrate::Fit,
    recipe::{Mode, Tool},
};
use crate::{i18n::tr, theme};
use egui::{RichText, ScrollArea, Sense, Ui, pos2, vec2};

impl Session {
    // The timer can request the next source before its texture arrives.
    pub(super) fn inspected_source(&self) -> usize {
        self.shown
            .as_ref()
            .filter(|s| self.blink && s.view == View::Source)
            .map_or(self.source, |s| s.source)
    }

    pub(super) fn stop_blink(&mut self) {
        self.source = self.inspected_source();
        self.blink = false;
    }

    pub(super) fn inspector(&mut self, ui: &mut Ui, height: f32) {
        let Some(review) = &self.review else { return };
        let top = ui.cursor().top();
        let lights: Vec<_> = review
            .reports
            .iter()
            .enumerate()
            .filter_map(|(i, report)| Some((i, report.as_ref()?.quality)))
            .collect();
        let mut active = lights
            .iter()
            .map(|&(i, _)| i)
            .filter(|&i| self.recipe.stack.active(i));
        let first = active.next();
        let can_blink = active.next().is_some();
        if !can_blink {
            self.stop_blink();
        }
        let mut blink = self.blink;
        ui.horizontal_wrapped(|ui| {
            ui.strong(tr("Frames"));
            if ui
                .add_enabled(can_blink, egui::Checkbox::new(&mut blink, tr("Blink")))
                .on_disabled_hover_text(tr("Include at least two lights in the frame range."))
                .on_hover_text(tr("Cycle through the included lights in Source view."))
                .changed()
            {
                if !blink {
                    self.stop_blink();
                    return;
                }
                self.blink = true;
                self.view = View::Source;
                self.tool = Tool::Look;
                self.detail = None;
                if !self.recipe.stack.active(self.source)
                    && let Some(i) = first
                {
                    self.source = i;
                }
            }
        });
        let mut follow = self.blink;
        if lights.len() > 1
            && let Some(i) = self.quality_plot(ui, &lights)
        {
            self.inspect_frame(i);
            follow = true;
        }
        let i = self.inspected_source();
        self.frame_details(ui, i);
        if !self.recipe.stack.composing() {
            self.selection_controls(ui);
        }
        ui.separator();
        ui.small(tr(
            "Select a row to inspect the exposure. Scores are estimates.",
        ));
        let list_height = (height - (ui.cursor().top() - top)).max(104.);
        let row_height = 25.;
        let mut list = ScrollArea::vertical()
            .id_salt("astro-inspect")
            .max_height(list_height);
        if follow {
            let stride = row_height + ui.spacing().item_spacing.y;
            list = list
                .vertical_scroll_offset(((i as f32 + 0.5) * stride - list_height * 0.5).max(0.));
        }
        list.show_rows(ui, row_height, self.paths.len(), |ui, range| {
            for index in range {
                ui.push_id(index, |ui| {
                    ui.set_min_height(row_height);
                    ui.horizontal(|ui| self.frame_row(ui, index, i == index));
                });
            }
        });
    }

    fn inspect_frame(&mut self, i: usize) {
        self.blink = false;
        self.pick = None;
        self.source = i;
        self.view = View::Source;
        self.tool = Tool::Look;
        self.markers = true;
    }

    fn quality_plot(&self, ui: &mut Ui, lights: &[(usize, f32)]) -> Option<usize> {
        let selected = self.inspected_source();
        ui.small(tr("Quality by light · 0–100%"));
        let (rect, response) =
            ui.allocate_exact_size(vec2(ui.available_width(), 60.), Sense::click());
        let response = response
            .accessible_name(tr(
                "Frame quality plot. Use the left and right arrows to inspect a light.",
            ))
            .on_hover_cursor(egui::CursorIcon::PointingHand);
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 2., theme::BG_DEEP);
        let plot = rect.shrink(7.);
        let step = plot.width() / (lights.len() - 1) as f32;
        painter.hline(plot.x_range(), plot.center().y, (1., theme::BORDER_SUBTLE));
        let mut previous = None;
        let mut current = None;
        for (n, &(index, score)) in lights.iter().enumerate() {
            let point = pos2(
                plot.left() + n as f32 * step,
                plot.bottom() - score * plot.height(),
            );
            if let Some(start) = previous {
                painter.line_segment([start, point], (1., theme::TEXT_MUTED));
            }
            previous = Some(point);
            if self.recipe.stack.active(index) {
                painter.circle_filled(point, 2., theme::TEXT_PRIMARY);
            } else {
                painter.circle_stroke(point, 2., (1., theme::TEXT_MUTED));
            }
            if index == selected {
                current = Some(point);
            }
        }
        if let Some(point) = current {
            painter.vline(point.x, plot.y_range(), (1., theme::ACCENT_COPPER));
            painter.circle_stroke(point, 4.5, (2., theme::ACCENT_COPPER));
        }
        if response.has_focus() {
            painter.rect_stroke(
                rect,
                2.,
                (1., theme::TEXT_PRIMARY),
                egui::StrokeKind::Inside,
            );
            ui.ctx().memory_mut(|memory| {
                memory.set_focus_lock_filter(
                    response.id,
                    egui::EventFilter {
                        horizontal_arrows: true,
                        ..Default::default()
                    },
                );
            });
            let n = lights.iter().position(|&(i, _)| i == selected)?;
            if ui.input(|input| input.key_pressed(egui::Key::ArrowRight)) {
                return Some(lights[(n + 1) % lights.len()].0);
            }
            if ui.input(|input| input.key_pressed(egui::Key::ArrowLeft)) {
                return Some(lights[(n + lights.len() - 1) % lights.len()].0);
            }
            if response.clicked() && response.interact_pointer_pos().is_none() {
                return Some(selected);
            }
        }
        let pos = response
            .interact_pointer_pos()
            .or_else(|| response.hover_pos())?;
        let n = ((plot.clamp(pos).x - plot.left()) / step).round() as usize;
        let &(index, score) = lights.get(n)?;
        let clicked = response.clicked();
        response.on_hover_text(tr_format!(
            "Frame {0} · {1}% · {2}",
            index + 1,
            format!("{:.0}", score * 100.),
            self.names[index]
        ));
        clicked.then_some(index)
    }

    fn frame_weight(&self, i: usize) -> Option<f32> {
        let cfg = &self.recipe.stack;
        let preview = self.preview.as_ref()?;
        if cfg.mode == Mode::Trails
            || cfg.composing()
            || cfg.tracking()
            || !cfg.active(i)
            || matches!(preview.fits.get(i), Some(Fit::Failed(_) | Fit::Off))
            || self.shown.as_ref()?.recipe.stack != *cfg
        {
            return None;
        }
        preview.weights.get(i).copied()
    }

    fn frame_details(&mut self, ui: &mut Ui, i: usize) {
        let Some(review) = &self.review else { return };
        let Some(report) = &review.reports[i] else {
            return;
        };
        ui.add(egui::Label::new(tr_format!("Frame {0} · {1}", i + 1, self.names[i])).truncate())
            .on_hover_text(self.paths[i].display().to_string());
        ui.horizontal_wrapped(|ui| {
            ui.small(tr_format!(
                "Quality {0}%",
                format!("{:.0}", report.quality * 100.)
            ));
            if let Some(weight) = self.frame_weight(i) {
                ui.small(tr_format!("Weight {0}×", format!("{weight:.2}")))
                    .on_hover_text(tr("Relative to the reference frame at 1.00×."));
            }
            if self.recipe.stack.reference == i {
                ui.small(tr("Reference"));
            } else if !self.recipe.stack.active(i) {
                ui.small(tr("Excluded"));
            }
        });
        ui.small(tr_format!(
            "{0} × {1} · {2} stars · {3} streaks",
            report.width,
            report.height,
            report.stars.len(),
            report.streaks.len()
        ));
        ui.small(tr_format!("FWHM {0} px · elongation {1}×",format!("{:.2}",report.fwhm),format!("{:.2}",report.elongation)))
            .on_hover_text(tr("Compare similar exposures. Narrower, rounder stars usually indicate better focus and tracking."));
        if !review.warnings[i].is_empty() {
            ui.colored_label(theme::ACCENT_COPPER, &review.warnings[i]);
        }
        if let Some(fit) = self.preview.as_ref().and_then(|v| v.fits.get(i)) {
            match fit {
                Fit::Failed(e) => {
                    ui.colored_label(theme::ACCENT_COPPER, tr(e));
                }
                Fit::Aligned(a) => {
                    ui.small(tr_format!(
                        "{0} matches · RMS {1} px",
                        a.matches,
                        format!("{:.2}", a.rms)
                    ));
                }
                _ => (),
            }
        }
        ui.horizontal_wrapped(|ui| {
            if ui.button(tr("Use as reference")).clicked() {
                self.recipe.stack.reference = i;
                self.recipe.stack.enabled[i] = true;
                self.view = View::Result;
                self.tool = Tool::Look;
                self.detail = None;
            }
            if ui.button(tr("Paint from here")).clicked() {
                self.source = i;
                self.tool = Tool::Patch;
                self.markers = false;
                self.view = View::Source;
            }
        });
    }

    fn selection_controls(&mut self, ui: &mut Ui) {
        let Some(review) = &self.review else { return };
        let cfg = &mut self.recipe.stack;
        ui.horizontal_wrapped(|ui| {
            if ui.button(tr("Skip flagged"))
                .on_hover_text(tr("Exclude flagged lights except the reference. Review for meteors you want to keep."))
                .clicked() {
                for (i,note) in review.warnings.iter().enumerate() {
                    if !note.is_empty() && i != cfg.reference {
                        cfg.enabled[i] = false;
                    }
                }
            }
            if ui.button(tr("Include all")).clicked() {
                cfg.enabled.fill(true);
            }
        });
    }

    fn frame_row(&mut self, ui: &mut Ui, i: usize, selected: bool) {
        let Some(review) = &self.review else { return };
        ui.weak((i + 1).to_string());
        let Some(r) = &review.reports[i] else {
            ui.weak(self.recipe.roles[i].label());
            ui.add(egui::Label::new(&self.names[i]).truncate());
            return;
        };
        let reference = i == self.recipe.stack.reference;
        if !self.recipe.stack.composing() {
            ui.add_enabled(
                !reference,
                egui::Checkbox::without_text(&mut self.recipe.stack.enabled[i]),
            )
            .accessible_name(tr_format!("Include {0}", self.names[i]));
        }
        let bad = self
            .preview
            .as_ref()
            .and_then(|preview| preview.fits.get(i))
            .is_some_and(|fit| matches!(fit, Fit::Failed(_)));
        let flagged = bad || !review.warnings[i].is_empty();
        let score = format!("{:.0}%", r.quality * 100.);
        if flagged {
            ui.colored_label(theme::ACCENT_COPPER, format!("! {score}"));
        } else {
            ui.colored_label(theme::TEXT_MUTED, score);
        }
        if let Some(weight) = self.frame_weight(i) {
            ui.small(format!("{weight:.2}×"))
                .on_hover_text(tr("Weight relative to the reference"));
        }
        let mut name = RichText::new(&self.names[i]);
        if reference {
            name = name.strong();
        }
        if ui
            .add(egui::Button::selectable(selected, name).truncate())
            .on_hover_text(self.paths[i].display().to_string())
            .clicked()
        {
            self.inspect_frame(i);
        }
    }
}
