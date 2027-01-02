mod overlays;
mod picking;

use super::{
    Session, View,
    recipe::{MAX_POINTS, Stroke, Tool},
};
use crate::{app::ui_develop_view::fit_rect_aspect, i18n::tr, theme};
use egui::{Color32, CursorIcon, Pos2, Rect, Sense, Ui, Vec2, pos2, vec2};

impl Session {
    pub(super) fn canvas(&mut self, ui: &mut Ui, height: f32) {
        let size = vec2(ui.available_width(), height);
        let (outer, _) = ui.allocate_exact_size(size, Sense::hover());
        let painter = ui.painter_at(outer);
        painter.rect_filled(outer, 2., theme::BG_DEEP);
        let visible = self.shown.as_ref().filter(|shown| {
            shown.view == self.view
                && (shown.view != View::Source || self.blink || shown.source == self.source)
                && (!shown.view.integration_map() || shown.recipe.stack == self.recipe.stack)
        });
        let (Some(preview), Some(shown)) = (&self.preview, visible) else {
            painter.text(
                outer.center(),
                egui::Align2::CENTER_CENTER,
                if self.error.is_some() {
                    tr("Check the frame settings")
                } else {
                    tr("Preparing preview…")
                },
                egui::FontId::proportional(14.),
                theme::TEXT_MUTED,
            );
            return;
        };
        let bounds = fit_rect_aspect(outer, preview.texture.resolution_vec2());
        painter.image(
            preview.texture.id(),
            bounds,
            Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)),
            Color32::WHITE,
        );
        if shown.view == View::Source
            && self.markers
            && self.pick.is_none()
            && let Some(report) = self
                .review
                .as_ref()
                .and_then(|r| r.reports[shown.source].as_ref())
        {
            let at = |x: f32, y: f32| {
                bounds.min
                    + bounds.size()
                        * vec2(
                            (x + 0.5) / report.width as f32,
                            (y + 0.5) / report.height as f32,
                        )
            };
            for s in report.stars.iter().take(400) {
                painter.circle_stroke(at(s.x, s.y), 4., (1., Color32::from_rgb(125, 215, 221)));
            }
            for s in &report.streaks {
                painter.line_segment(
                    [at(s.start[0], s.start[1]), at(s.end[0], s.end[1])],
                    (2., theme::ACCENT_COPPER),
                );
            }
        }
        let editable = ui.is_enabled()
            && (shown.view == View::Source || shown.source == self.recipe.stack.reference);
        if self.view == View::Result
            && self.show_labels
            && self.recipe.stack.mode != super::recipe::Mode::Trails
            && !self.recipe.stack.tracking()
            && shown.source == self.recipe.stack.reference
        {
            self.catalog_labels(ui, bounds);
        }
        if self.tool == Tool::Look
            && matches!(self.view, View::Result | View::Gradient)
            && (self.sampling || self.view == View::Gradient)
        {
            self.gradient_samples(ui, bounds, editable && self.sampling);
            return;
        }
        if self.view == View::Source && self.tool == Tool::Look && !self.blink {
            self.source_marks(ui, bounds);
            if editable && let Some(pick) = self.pick {
                self.pick_point(ui, bounds, pick);
                return;
            }
        }
        if editable
            && self.tool == Tool::Look
            && !self.blink
            && matches!(shown.view, View::Result | View::Source)
        {
            let response = ui
                .interact(bounds, ui.scope_id().with("astro-focus"), Sense::click())
                .accessible_name(tr("Inspect at 1:1"))
                .on_hover_cursor(CursorIcon::ZoomIn);
            if response.clicked() {
                let p = response.interact_pointer_pos().unwrap_or(bounds.center());
                self.detail = Some(((bounds.clamp(p) - bounds.min) / bounds.size()).into());
            }
            if let (Some(at), Some(tile)) = (shown.detail, preview.detail.as_ref())
                && self.detail == shown.detail
                && let Some(report) = self
                    .review
                    .as_ref()
                    .and_then(|r| r.reports[shown.source].as_ref())
            {
                let center = bounds.min + bounds.size() * vec2(at[0], at[1]);
                painter.circle_stroke(center, 7., (2., theme::ACCENT_COPPER));
                let (card, uv) = loupe_rects(
                    outer,
                    tile.resolution_vec2(),
                    vec2(report.width as f32, report.height as f32),
                    at,
                    ui.ctx().pixels_per_point(),
                );
                painter.rect_filled(card.expand(2.), 1., theme::TEXT_PRIMARY);
                painter.image(tile.id(), card, uv, Color32::WHITE);
            }
        }
        if self.tool == Tool::Look || !editable {
            return;
        }
        let response = ui
            .interact(
                bounds,
                ui.scope_id().with("astro-brush"),
                Sense::click_and_drag(),
            )
            .on_hover_cursor(CursorIcon::Crosshair);
        let (down, alt) = ui.input(|i| (i.pointer.primary_down(), i.modifiers.alt));
        let paint = down && response.is_pointer_button_down_on()
            || response.clicked_by(egui::PointerButton::Primary)
            || self.stroke.is_some() && response.drag_stopped_by(egui::PointerButton::Primary);
        let radius = self.radius * bounds.width().max(bounds.height());
        let erase = self.tool != Tool::Patch && (self.erase ^ alt);
        if paint && let Some(p) = response.interact_pointer_pos() {
            let uv = (bounds.clamp(p) - bounds.min) / bounds.size();
            let stroke = self.stroke.get_or_insert_with(|| Stroke {
                tool: self.tool,
                source: self.source,
                erase,
                radius: self.radius,
                points: Vec::new(),
            });
            let point = [uv.x, uv.y];
            if stroke.points.len() < MAX_POINTS && stroke.points.last() != Some(&point) {
                stroke.points.push(point)
            }
        }
        if let Some(s) = &self.stroke {
            let points = s
                .points
                .iter()
                .map(|p| bounds.min + bounds.size() * vec2(p[0], p[1]))
                .collect::<Vec<_>>();
            let color = if s.erase {
                Color32::from_rgba_unmultiplied(245, 110, 80, 105)
            } else {
                Color32::from_rgba_unmultiplied(83, 191, 244, 105)
            };
            if points.len() > 1 {
                painter.add(egui::Shape::line(
                    points,
                    egui::Stroke::new(radius * 2., color),
                ));
            } else if let Some(p) = points.first() {
                painter.circle_filled(*p, radius, color);
            }
        }
        if let Some(p) = response.hover_pos() {
            painter.circle_stroke(p, radius, (3., Color32::BLACK));
            painter.circle_stroke(
                p,
                radius,
                (
                    1.4,
                    if erase {
                        Color32::LIGHT_RED
                    } else {
                        Color32::WHITE
                    },
                ),
            );
        }
        if !down && let Some(s) = self.stroke.take() {
            match self.recipe.stack.push(s) {
                Ok(()) => {
                    self.redo.clear();
                    self.error = None;
                    if self.tool == Tool::Patch {
                        self.view = View::Result;
                    }
                }
                Err(e) => self.error = Some(e),
            }
        }
    }

    pub(super) fn brush_bar(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label(tr("Brush"));
            for tool in [
                Tool::Look,
                Tool::Sky,
                Tool::Ground,
                Tool::Patch,
                Tool::Stars,
                Tool::Nebula,
                Tool::Background,
                Tool::Protect,
            ] {
                if tool == Tool::Protect && !self.recipe.settings.deep.enabled {
                    continue;
                }
                if matches!(tool, Tool::Sky | Tool::Ground)
                    && self.recipe.stack.mode == super::recipe::Mode::Deep
                {
                    continue;
                }
                if ui
                    .selectable_label(self.tool == tool, tool.label())
                    .clicked()
                {
                    self.stop_blink();
                    self.pick = None;
                    self.sampling = false;
                    self.tool = tool;
                    self.erase = false;
                    self.view = match tool {
                        Tool::Sky | Tool::Ground => View::Sky,
                        Tool::Patch => {
                            self.markers = false;
                            View::Source
                        }
                        Tool::Look => View::Result,
                        Tool::Protect => View::Protection,
                        _ => View::Mask(tool.channel().unwrap_or_default()),
                    };
                }
            }
        });
        ui.horizontal_wrapped(|ui| {
            if self.tool != Tool::Look {
                ui.spacing_mut().slider_width = (ui.available_width() - 128.).clamp(72., 180.);
                let mut pct = self.radius * 100.;
                if ui
                    .add(
                        egui::Slider::new(&mut pct, 0.1..=15.)
                            .logarithmic(true)
                            .suffix("%")
                            .text(tr("Radius")),
                    )
                    .changed()
                {
                    self.radius = (pct / 100.).clamp(0.001, 0.15);
                }
                if self.tool != Tool::Patch {
                    ui.checkbox(&mut self.erase, tr("Erase"))
                        .on_hover_text(tr("Hold Alt to reverse the brush."));
                }
            }
            if ui
                .add_enabled(
                    !self.recipe.stack.strokes.is_empty(),
                    egui::Button::new(tr("Undo stroke")),
                )
                .clicked()
            {
                self.history(false)
            }
            if ui
                .add_enabled(!self.redo.is_empty(), egui::Button::new(tr("Redo")))
                .clicked()
            {
                self.history(true)
            }
            if self.tool == Tool::Patch {
                ui.small(tr(
                    "Choose a source under Frames. Paint a meteor or clean sky from that exposure.",
                ));
            } else if self.tool == Tool::Protect {
                ui.small(tr(
                    "Red protects detail from Sky denoise. Choose Inspect to hide the overlay.",
                ));
            }
        });
    }
}

// Crop the texture instead of shrinking it on a short canvas. Keep both
// rectangles on physical pixel boundaries so the loupe stays at 1:1.
fn loupe_rects(outer: Rect, tile: Vec2, image: Vec2, at: [f32; 2], scale: f32) -> (Rect, Rect) {
    let area = outer.shrink(8.);
    let visible = (area.size() * scale).floor().min(tile);
    let size = visible / scale;
    let left = if at[0] < 0.5 {
        area.right() - size.x
    } else {
        area.left()
    };
    let corner = (pos2(left, area.top()) * scale).round() / scale;
    // At image edges the worker shifts the tile inward. Keep the requested
    // pixel in view even where it is no longer in the middle of the tile.
    let focus = (image * vec2(at[0], at[1])).floor();
    let origin = |size: Vec2| (focus - (size * 0.5).floor()).clamp(Vec2::ZERO, image - size);
    let offset = origin(visible) - origin(tile);
    let uv = Rect::from_min_size((offset / tile).to_pos2(), visible / tile);
    (Rect::from_min_size(corner, size), uv)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_loupe_keeps_native_scale_and_includes_edge_pixels() {
        let canvas = Rect::from_min_size(pos2(7.5, 3.25), vec2(320., 140.));
        let tile = Vec2::splat(256.);
        for scale in [1., 1.25, 2.] {
            for corner in [0., 1.] {
                let (card, uv) = loupe_rects(canvas, tile, vec2(900., 600.), [corner; 2], scale);
                assert!(canvas.contains_rect(card));
                assert!(uv.contains(pos2(corner, corner)));
                assert!((card.size() * scale - uv.size() * tile).length() < 0.001);
            }
        }
    }
}
