use super::{Session, View};
use crate::{i18n::tr, theme};
use egui::{Color32, CursorIcon, FontId, Key, Pos2, Rect, Sense, Ui, pos2, vec2};

const SAMPLE_LIMIT: usize = 64;

impl Session {
    pub(in super::super) fn sample_controls(&mut self, ui: &mut Ui) {
        if ui
            .checkbox(&mut self.sampling, tr("Edit samples"))
            .changed()
        {
            self.detail = None;
        }
        if self.sampling || self.view == View::Gradient {
            let samples = &mut self.recipe.samples;
            ui.small(tr_format!("{0}/{1} samples", samples.len(), SAMPLE_LIMIT));
            if ui
                .add_enabled(!samples.is_empty(), egui::Button::new(tr("Clear samples")))
                .clicked()
            {
                samples.clear();
            }
        }
    }

    pub(super) fn gradient_samples(&mut self, ui: &mut Ui, bounds: Rect, editing: bool) {
        let painter = ui.painter_at(bounds);
        let samples = &mut self.recipe.samples;
        if editing {
            let response = ui.interact(bounds, ui.scope_id().with("astro-samples"), Sense::click())
                .accessible_name(tr("Gradient samples. Move with arrow keys, add with Enter and remove with Delete."))
                .on_hover_cursor(CursorIcon::Crosshair);
            let mut cursor = ui
                .data(|data| data.get_temp::<Pos2>(response.id))
                .unwrap_or(pos2(0.5, 0.5));
            let mut remove = response.secondary_clicked();
            if response.has_focus() {
                ui.ctx().memory_mut(|memory| {
                    memory.set_focus_lock_filter(
                        response.id,
                        egui::EventFilter {
                            horizontal_arrows: true,
                            vertical_arrows: true,
                            ..Default::default()
                        },
                    );
                });
            }
            if let Some(p) = response.interact_pointer_pos() {
                cursor = ((bounds.clamp(p) - bounds.min) / bounds.size()).to_pos2();
            } else if response.has_focus() {
                let delta = ui.input(|input| {
                    let pressed = |k| i32::from(input.key_pressed(k));
                    remove |= input.key_pressed(Key::Delete) || input.key_pressed(Key::Backspace);
                    vec2(
                        (pressed(Key::ArrowRight) - pressed(Key::ArrowLeft)) as f32,
                        (pressed(Key::ArrowDown) - pressed(Key::ArrowUp)) as f32,
                    )
                });
                cursor = Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)).clamp(cursor + delta * 0.02);
                let center = bounds.min + bounds.size() * cursor.to_vec2();
                painter.circle_stroke(center, 9., (3., Color32::BLACK));
                painter.circle_stroke(center, 9., (1.5, Color32::WHITE));
            }
            ui.data_mut(|data| data.insert_temp(response.id, cursor));
            let at = [cursor.x, cursor.y];
            if remove {
                if let Some(index) = nearest_sample(samples, at, bounds) {
                    samples.remove(index);
                }
            } else if response.clicked() && samples.len() < SAMPLE_LIMIT && !samples.contains(&at) {
                samples.push(at);
            }
        }
        for &[x, y] in samples.iter() {
            let p = bounds.min + bounds.size() * vec2(x, y);
            painter.circle_stroke(p, 5., (4., Color32::BLACK));
            painter.circle_stroke(p, 5., (2., theme::ACCENT_COPPER_HOVER));
        }
    }

    pub(super) fn catalog_labels(&self, ui: &Ui, bounds: Rect) {
        let Some(solution) = &self.recipe.solution else {
            return;
        };
        let painter = ui.painter_at(bounds);
        let mut occupied = Vec::new();
        for (x, y, text) in solution.labels.iter().take(128) {
            let point = bounds.min + bounds.size() * vec2(*x, *y);
            if !bounds.contains(point) || text.is_empty() {
                continue;
            }
            let label = painter.layout_no_wrap(
                text.clone(),
                FontId::proportional(12.),
                theme::TEXT_PRIMARY,
            );
            let size = label.size();
            let left = if point.x + size.x + 10. > bounds.right() {
                point.x - size.x - 8.
            } else {
                point.x + 8.
            };
            let top = (point.y - size.y * 0.5)
                .min(bounds.bottom() - size.y - 2.)
                .max(bounds.top() + 2.);
            let origin = pos2(left, top);
            let card = Rect::from_min_size(origin, size).expand(2.);
            if !bounds.contains_rect(card) || occupied.iter().any(|r| card.intersects(*r)) {
                continue;
            }
            occupied.push(card);
            painter.circle_stroke(point, 4., (1.5, theme::ACCENT_COPPER_HOVER));
            painter.rect_filled(card, 2., Color32::from_black_alpha(192));
            painter.galley(origin, label, theme::TEXT_PRIMARY);
        }
    }
}

fn nearest_sample(samples: &[[f32; 2]], at: [f32; 2], bounds: Rect) -> Option<usize> {
    let distance = |p: &[f32; 2]| (vec2(p[0] - at[0], p[1] - at[1]) * bounds.size()).length_sq();
    samples
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| distance(a).total_cmp(&distance(b)))
        .map(|(index, _)| index)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_removal_uses_screen_distance_on_wide_photos() {
        let bounds = Rect::from_min_size(pos2(40., 20.), vec2(900., 300.));
        let at = [0.5, 0.5];
        assert_eq!(nearest_sample(&[], at, bounds), None);
        assert_eq!(
            nearest_sample(&[[0.6, 0.5], [0.5, 0.7]], at, bounds),
            Some(1)
        );
    }
}
