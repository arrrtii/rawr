use super::super::panel::Pick;
use super::Session;
use crate::{i18n::tr, theme};
use egui::{Color32, CursorIcon, FontId, Rect, Sense, Ui, vec2};

impl Session {
    pub(super) fn pick_point(&mut self, ui: &mut Ui, bounds: Rect, pick: Pick) {
        let response = ui
            .interact(bounds, ui.scope_id().with("astro-pick"), Sense::click())
            .accessible_name(pick.prompt())
            .on_hover_cursor(CursorIcon::Crosshair);
        if response.secondary_clicked() {
            self.pick = None;
        } else if response.clicked()
            && let Some(p) = response.interact_pointer_pos()
            && bounds.contains(p)
        {
            self.mark_source(pick, ((p - bounds.min) / bounds.size()).into());
        }
    }

    pub(super) fn source_marks(&self, ui: &Ui, bounds: Rect) {
        if !self.regular_deep() || self.inspect_tab {
            return;
        }
        let painter = ui.painter_at(bounds);
        let mark = |[x, y]: [f32; 2], radius: f32, title: &str, color: Color32| {
            let at = bounds.min + bounds.size() * vec2(x, y);
            painter.circle_stroke(at, radius, (3., Color32::BLACK));
            painter.circle_stroke(at, radius, (1.5, color));
            let label = painter.layout_no_wrap(title.to_owned(), FontId::proportional(11.), color);
            let size = label.size();
            let left = if at.x + radius + size.x + 6. > bounds.right() {
                at.x - radius - size.x - 4.
            } else {
                at.x + radius + 4.
            };
            let pos = egui::pos2(
                left.max(bounds.left()),
                (at.y - size.y * 0.5)
                    .min(bounds.bottom() - size.y)
                    .max(bounds.top()),
            );
            painter.rect_filled(
                Rect::from_min_size(pos, size).expand(1.),
                2.,
                Color32::from_black_alpha(200),
            );
            painter.galley(pos, label, color);
        };
        let comet = matches!(self.pick, Some(Pick::First | Pick::Last));
        if comet || self.pick.is_none() {
            for &(frame, at) in self.comet_marks.iter().flatten() {
                if self.source == frame {
                    mark(at, 7., tr("Nucleus"), theme::ACCENT_COPPER_HOVER);
                }
            }
        }
        if comet || self.recipe.stack.tracking() || self.source != self.recipe.stack.reference {
            return;
        }
        let p = &self.recipe.photometry;
        let Some((width, _)) = self.dimensions(self.source) else {
            return;
        };
        // The aperture can be smaller than one preview pixel. Keep a visible
        // locator around the native aperture in that case.
        let radius = p.radius * bounds.width() / width as f32;
        for (point, title, color) in [
            (p.target, tr("Target"), theme::ACCENT_COPPER_HOVER),
            (
                p.comparison,
                tr("Comparison"),
                Color32::from_rgb(125, 215, 221),
            ),
        ] {
            if let Some(at) = point {
                mark(at, radius.max(6.), title, color);
                if radius < 5. {
                    painter.circle_stroke(
                        bounds.min + bounds.size() * vec2(at[0], at[1]),
                        radius,
                        (1., color),
                    );
                }
            }
        }
    }
}
