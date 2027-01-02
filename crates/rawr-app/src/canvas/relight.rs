use super::types::{Gesture, ImageRect, PointerFrame};
use super::{Canvas, Tool};
use crate::widgets::SliderResult;
use egui::{Align2, Color32, FontId, Painter, Pos2, Stroke, Ui, Vec2};
use rawr_core::{EditRecipe, Relighting, VirtualLight};

fn handle(image: ImageRect, light: &VirtualLight) -> Pos2 {
    image.point(light.position) + Vec2::angled(light.direction_deg.to_radians()) * 48.
}

fn select_pin(image: ImageRect, scene: &Relighting, active: usize, pos: Pos2) -> Gesture {
    if let Some(light) = scene.lights.get(active) {
        let offset = handle(image, light) - pos;
        if offset.length() <= 10. {
            return Gesture::Light {
                index: active,
                offset,
                aim: true,
            };
        }
    }
    let (index, offset) = scene
        .lights
        .iter()
        .enumerate()
        .map(|(i, light)| (i, image.point(light.position) - pos))
        .filter(|(_, delta)| delta.length() < 15.)
        .min_by(|a, b| a.1.length_sq().total_cmp(&b.1.length_sq()))
        .unwrap_or((active, Vec2::ZERO));
    Gesture::Light {
        index,
        offset,
        aim: false,
    }
}

impl Canvas {
    pub(super) fn handle_light_drag(
        &mut self,
        ui: &Ui,
        frame: &PointerFrame<'_>,
        recipe: &mut EditRecipe,
        edit: &mut SliderResult,
    ) -> bool {
        let dragging = matches!(self.gesture, Some(Gesture::Light { .. }));
        let Tool::Relight(active) = self.tool else {
            if dragging {
                self.gesture = None;
                edit.committed = true;
            }
            return dragging;
        };
        let Some(scene) = recipe.relight.as_mut().filter(|s| active < s.lights.len()) else {
            self.tool = Tool::PanZoom;
            self.gesture = None;
            return false;
        };
        if !dragging && (self.gesture.is_some() || !frame.primary_pressed(ui)) {
            return false;
        }
        let drag = frame.pin_drag(ui, dragging);
        if let Some(pos) = drag.start {
            self.gesture = Some(select_pin(frame.image, scene, active, pos));
        }
        let Some(Gesture::Light { index, offset, aim }) = self.gesture else {
            return false;
        };
        self.tool = Tool::Relight(index);
        if let Some(pos) = drag.latest
            && let Some(light) = scene.lights.get_mut(index)
        {
            let point = pos + offset;
            let center = frame.image.point(light.position);
            let before = *light;
            if aim {
                if point.distance(center) > 3. && point.distance(handle(frame.image, light)) > 0.001
                {
                    light.direction_deg = (point - center).angle().to_degrees();
                }
            } else if point.distance(center) > 0.001 {
                light.position = frame.image.uv(point);
            }
            edit.changed |= *light != before;
        }
        if !drag.dragging {
            self.gesture = None;
        }
        edit.committed |= drag.committed;
        true
    }
}

pub(super) fn paint_lights(p: &Painter, image: ImageRect, scene: &Relighting, active: usize) {
    let ink = Color32::from_black_alpha(205);
    for (i, light) in scene.lights.iter().enumerate() {
        let pos = image.point(light.position);
        let tint = if !scene.enabled || !light.enabled {
            Color32::GRAY
        } else if light.temperature_k < 4800. {
            Color32::from_rgb(255, 190, 108)
        } else if light.temperature_k > 6400. {
            Color32::from_rgb(149, 211, 255)
        } else {
            Color32::WHITE
        };
        if i == active {
            let tip = handle(image, light);
            let ray = [pos, tip];
            p.line_segment(ray, Stroke::new(4., ink));
            p.line_segment(ray, Stroke::new(1.5, tint));
            p.circle(tip, 5., tint, Stroke::new(1.5, ink));
            p.circle_stroke(pos, 14., Stroke::new(3., ink));
            p.circle_stroke(pos, 14., Stroke::new(1.5, tint));
        }
        p.circle(pos, 10., ink, Stroke::new(1., tint));
        p.text(
            pos,
            Align2::CENTER_CENTER,
            (i + 1).to_string(),
            FontId::proportional(12.),
            tint,
        );
    }
}
