use super::Canvas;
use super::types::{
    CanvasAction, Gesture, ImageRect, MAX_OBJECT_STROKE_VERTS, MAX_RED_EYES, MAX_REMOVE_STROKES,
    MAX_UPRIGHT_GUIDES, PointerFrame, mask_index,
};
use crate::develop_panel::{ActiveCanvasTool as Tool, MAX_SPOTS};
use crate::widgets::SliderResult;
use egui::{PointerButton, Pos2, Rect, Ui};
use rawr_core::{EditRecipe, RedEyePatch, SpotPatch, SubMask, UprightGuide};
use rawr_gpu::CompareMode;

impl Canvas {
    pub(super) fn handle_pointer_gestures(
        &mut self,
        ui: &Ui,
        frame: &PointerFrame<'_>,
        recipe: &mut EditRecipe,
        sub: usize,
        edit: &mut SliderResult,
    ) {
        if self.handle_light_drag(ui, frame, recipe, edit)
            || self.handle_depth_point(ui, frame, recipe, sub, edit)
            || self.handle_mask_brush(ui, frame, recipe, sub, edit)
        {
            return;
        }
        let rect = frame.rect;
        let image = frame.image;
        let ppp = frame.ppp;
        let split_x = frame.split_x;
        let on_pill = frame.on_pill;
        let pointer = frame.pointer;
        let response = frame.response;

        let primary = PointerButton::Primary;
        let clicked = response.clicked_by(primary);
        let secondary_clicked = response.clicked_by(PointerButton::Secondary);
        let neg_modifier = ui.input(|i| i.modifiers.alt || i.modifiers.shift);
        if self.tool.is_ai_object_select()
            && secondary_clicked
            && !on_pill
            && let Some(pos) = response.interact_pointer_pos().or(pointer)
            && image.0.contains(pos)
        {
            self.push_object_prompt_point(image.uv(pos), false);
            self.pending_action = self.current_object_prompt_action(true);
        }
        if (response.drag_started_by(primary) || clicked)
            && !on_pill
            && let Some(pos) = ui
                .input(|i| i.pointer.press_origin())
                .or_else(|| response.interact_pointer_pos())
        {
            self.gesture = match self.tool {
                _ if ui.input(|i| i.key_down(egui::Key::Space))
                    && !ui.ctx().egui_wants_keyboard_input() =>
                {
                    Some(Gesture::Pan)
                }
                Tool::PanZoom
                    if self.compare == CompareMode::Split && (pos.x - split_x).abs() < 12. =>
                {
                    Some(Gesture::Split)
                }
                Tool::PanZoom => Some(Gesture::Pan),
                Tool::Crop => {
                    crop_hit(image.crop(recipe.geometry.crop_rect), pos).map(Gesture::Crop)
                }
                Tool::WbEyedropper => {
                    if clicked && image.0.contains(pos) {
                        self.pending_action =
                            Some(CanvasAction::SampleWhiteBalance { uv: image.uv(pos) });
                    }
                    None
                }
                Tool::PointColorPicker => {
                    if clicked && image.0.contains(pos) {
                        self.pending_action =
                            Some(CanvasAction::PickPointColor { uv: image.uv(pos) });
                    }
                    None
                }
                Tool::ColorAnchorPicker => {
                    if clicked && image.0.contains(pos) {
                        self.pending_action =
                            Some(CanvasAction::PickColorAnchor { uv: image.uv(pos) });
                    }
                    None
                }
                Tool::LensBlurFocusPicker => {
                    if clicked && image.0.contains(pos) {
                        self.pending_action =
                            Some(CanvasAction::PickLensBlurFocus { uv: image.uv(pos) });
                    }
                    None
                }
                Tool::GuidedUpright => {
                    if response.drag_started_by(primary)
                        && !clicked
                        && image.0.contains(pos)
                        && recipe.geometry.upright_guides.len() < MAX_UPRIGHT_GUIDES
                    {
                        let uv = image.uv(pos);
                        Some(Gesture::UprightGuide {
                            start: uv,
                            current: uv,
                        })
                    } else {
                        None
                    }
                }
                Tool::MatteBackground { mask_idx, radius } => {
                    if clicked
                        && frame.on_photo(pos)
                        && let Some(SubMask::Raster { subject_edges, .. }) = recipe
                            .masks
                            .get_mut(mask_idx)
                            .and_then(|mask| mask.sub_masks.get_mut(sub))
                            .filter(|s| s.supports_subject_edges())
                    {
                        let edges = subject_edges.get_or_insert_with(|| {
                            let mut edges = Box::<rawr_core::SubjectEdges>::default();
                            edges.settings.recovery = 0.;
                            edges
                        });
                        let samples = &mut edges.settings.background_samples;
                        if let Some(i) = samples
                            .iter()
                            .position(|s| s.valid() && image.point(s.point).distance(pos) <= 7.)
                        {
                            samples.remove(i);
                        } else if samples.len() < rawr_core::MAX_MATTE_SAMPLES {
                            samples.push(rawr_core::MatteBackgroundSample {
                                point: image.uv(pos),
                                radius: radius.clamp(0.005, 0.2),
                            });
                        } else {
                            return;
                        }
                        edit.changed = true;
                        edit.committed = true;
                    }
                    None
                }
                Tool::RedEye { radius } => {
                    if clicked && image.0.contains(pos) && recipe.red_eyes.len() < MAX_RED_EYES {
                        recipe.red_eyes.push(RedEyePatch {
                            center: image.uv(pos),
                            radius,
                            pupil_darken: 55.0,
                        });
                        edit.changed = true;
                        edit.committed = true;
                    }
                    None
                }
                Tool::AiObjectBox => {
                    if clicked && image.0.contains(pos) {
                        let positive = !(self.object_point_negative || neg_modifier);
                        self.push_object_prompt_point(image.uv(pos), positive);
                        self.pending_action = self.current_object_prompt_action(true);
                        None
                    } else if response.drag_started_by(primary) && !clicked && image.0.contains(pos)
                    {
                        let uv = image.uv(pos);
                        Some(Gesture::ObjectBox {
                            start: uv,
                            current: uv,
                        })
                    } else {
                        None
                    }
                }
                Tool::AiObjectBrush => {
                    if clicked && image.0.contains(pos) {
                        self.object_prompt_active_stroke.clear();
                        let positive = !(self.object_point_negative || neg_modifier);
                        self.push_object_prompt_point(image.uv(pos), positive);
                        self.pending_action = self.current_object_prompt_action(true);
                        None
                    } else if response.drag_started_by(primary) && !clicked && image.0.contains(pos)
                    {
                        if self.object_point_negative || neg_modifier {
                            None
                        } else {
                            self.object_prompt_active_stroke.clear();
                            self.object_prompt_active_stroke.push(image.uv(pos));
                            Some(Gesture::ObjectBrush)
                        }
                    } else {
                        None
                    }
                }
                Tool::AiObjectPoints => {
                    if clicked && image.0.contains(pos) {
                        let positive = !(self.object_point_negative || neg_modifier);
                        self.push_object_prompt_point(image.uv(pos), positive);
                        self.pending_action = self.current_object_prompt_action(true);
                    }
                    None
                }
                Tool::AiObjectRemoveBrush { radius } => {
                    if image.0.contains(pos) {
                        self.push_remove_stroke(image.uv(pos), radius, image, true);
                        Some(Gesture::RemoveBrush)
                    } else {
                        None
                    }
                }
                Tool::TargetedAdjustment(target) => {
                    if response.drag_started_by(primary) && !clicked && image.0.contains(pos) {
                        Some(Gesture::Targeted {
                            start_uv: image.uv(pos),
                            target,
                            moved: false,
                        })
                    } else {
                        None
                    }
                }
                Tool::SpotHeal {
                    is_heal,
                    radius,
                    feather,
                } => {
                    let hit = hit_spot(recipe, image, pos);
                    if hit.is_none() && image.0.contains(pos) && recipe.spots.len() < MAX_SPOTS {
                        let target = image.uv(pos);
                        let index = recipe.spots.len();
                        recipe.spots.push(SpotPatch {
                            id: format!("spot_{}", index + 1),
                            target,
                            source: nearby(target, radius),
                            radius,
                            feather,
                            is_heal,
                            opacity: 1.,
                        });
                        edit.changed = true;
                        Some(Gesture::Spot {
                            index,
                            source: false,
                        })
                    } else {
                        hit
                    }
                }
                Tool::MaskLinear(_) | Tool::MaskRadial(_) if image.0.contains(pos) => {
                    Some(Gesture::Draw(image.uv(pos)))
                }
                _ => None,
            };
        }
        if response.drag_started_by(PointerButton::Middle) {
            self.gesture = Some(Gesture::Pan);
        }
        if let Some(gesture) = self.gesture
            && let Some(pos) = response.interact_pointer_pos()
        {
            let uv = image.uv(pos);
            match gesture {
                Gesture::Pan if response.dragged() => {
                    self.fit = false;
                    self.pan += response.drag_delta() * ppp;
                }
                Gesture::Pan => (),
                Gesture::Split => {
                    let w = rect.width();
                    if w.is_finite() && w > 1e-3 {
                        let ratio = (pos.x - rect.left()) / w;
                        if ratio.is_finite() {
                            self.split = ratio.clamp(0.02, 0.98);
                        }
                    }
                }
                Gesture::Crop(edges) if !clicked => {
                    resize_crop(&mut recipe.geometry.crop_rect, edges, uv);
                    edit.changed = true;
                }
                Gesture::Spot { index, source } if !clicked => {
                    if let Some(patch) = recipe.spots.get_mut(index) {
                        if source {
                            patch.source = uv;
                        } else {
                            patch.target = uv;
                        }
                        edit.changed = true;
                    }
                }
                Gesture::Targeted {
                    start_uv,
                    target,
                    moved,
                } if response.dragged() => {
                    let delta = -response.drag_delta().y * 0.45;
                    if delta.abs() > 1e-5 {
                        self.gesture = Some(Gesture::Targeted {
                            start_uv,
                            target,
                            moved: true,
                        });
                        self.pending_action = Some(CanvasAction::TargetedDrag {
                            uv: start_uv,
                            target,
                            delta,
                            committed: false,
                        });
                    } else if moved {
                        self.gesture = Some(Gesture::Targeted {
                            start_uv,
                            target,
                            moved,
                        });
                    }
                }
                Gesture::Draw(anchor) => {
                    edit.changed = draw_gradient(recipe, self.tool, sub, anchor, uv);
                }
                Gesture::UprightGuide { start, .. } => {
                    self.gesture = Some(Gesture::UprightGuide { start, current: uv });
                }
                Gesture::ObjectBox { start, .. } => {
                    self.gesture = Some(Gesture::ObjectBox { start, current: uv });
                }
                Gesture::ObjectBrush => {
                    if response.dragged()
                        && self.object_prompt_active_stroke.len() < MAX_OBJECT_STROKE_VERTS
                    {
                        let append = match self.object_prompt_active_stroke.last() {
                            Some(&last) => (uv[0] - last[0]).hypot(uv[1] - last[1]) > 0.004,
                            None => true,
                        };
                        if append {
                            self.object_prompt_active_stroke.push(uv);
                        }
                    }
                }
                Gesture::RemoveBrush => {
                    if let Tool::AiObjectRemoveBrush { radius } = self.tool
                        && response.dragged()
                    {
                        self.push_remove_stroke(uv, radius, image, false);
                    }
                }
                _ => (),
            }
        }
        if clicked || response.drag_stopped() || !ui.input(|i| i.pointer.any_down()) {
            let finished = self.gesture.take();
            edit.committed |= matches!(
                finished,
                Some(Gesture::Draw(_) | Gesture::Crop(_) | Gesture::Spot { .. })
            );
            match finished {
                Some(Gesture::Targeted {
                    start_uv,
                    target,
                    moved: true,
                }) => {
                    let delta = match &self.pending_action {
                        Some(CanvasAction::TargetedDrag { delta, .. }) => *delta,
                        _ => 0.0,
                    };
                    self.pending_action = Some(CanvasAction::TargetedDrag {
                        uv: start_uv,
                        target,
                        delta,
                        committed: true,
                    });
                }
                Some(Gesture::UprightGuide { start, current }) => {
                    let len = (current[0] - start[0]).hypot(current[1] - start[1]);
                    if len > 0.01 && recipe.geometry.upright_guides.len() < MAX_UPRIGHT_GUIDES {
                        recipe.geometry.upright_guides.push(UprightGuide {
                            start,
                            end: current,
                        });
                        edit.changed = true;
                        edit.committed = true;
                    }
                }
                Some(Gesture::ObjectBox { start, current }) => {
                    let l = start[0].min(current[0]).clamp(0.0, 1.0);
                    let t = start[1].min(current[1]).clamp(0.0, 1.0);
                    let r = start[0].max(current[0]).clamp(0.0, 1.0);
                    let b = start[1].max(current[1]).clamp(0.0, 1.0);
                    if (r - l) > 0.02 && (b - t) > 0.02 {
                        let had_refinements = !self.object_prompt_points.is_empty()
                            || !self.object_prompt_strokes.is_empty();
                        self.push_object_prompt_box([l, t, r, b]);
                        if had_refinements {
                            self.pending_action = self.current_object_prompt_action(true);
                        } else {
                            self.pending_action = Some(CanvasAction::RunAiObjectBox {
                                box_uv: [l, t, r, b],
                            });
                        }
                    } else if (current[0] - start[0]).hypot(current[1] - start[1]) < 0.02 {
                        let positive = !(self.object_point_negative || neg_modifier);
                        self.push_object_prompt_point(current, positive);
                        self.pending_action = self.current_object_prompt_action(true);
                    }
                }
                Some(Gesture::ObjectBrush) => {
                    let stroke = std::mem::take(&mut self.object_prompt_active_stroke);
                    if stroke.len() >= 2 {
                        self.push_object_prompt_stroke(stroke);
                        self.pending_action = self.current_object_prompt_action(true);
                    }
                }
                _ => (),
            }
        }
    }

    fn push_remove_stroke(&mut self, uv: [f32; 2], radius: f32, image: ImageRect, first: bool) {
        if self.remove_strokes.len() >= MAX_REMOVE_STROKES {
            return;
        }
        if first || self.remove_strokes.is_empty() {
            self.remove_strokes.push([uv[0], uv[1], radius]);
            return;
        }
        if let Some(&last) = self.remove_strokes.last() {
            let start = image.point([last[0], last[1]]);
            let delta = image.point(uv) - start;
            let spacing = (radius * image.0.height() * 0.35).max(1.0);
            let count = (delta.length() / spacing).floor() as usize;
            if count == 0 {
                return;
            }
            let step = delta.normalized() * spacing;
            for i in 1..=count {
                if self.remove_strokes.len() >= MAX_REMOVE_STROKES {
                    break;
                }
                let p = image.uv(start + step * i as f32);
                self.remove_strokes.push([p[0], p[1], radius]);
            }
        }
    }
}

pub(super) fn crop_hit(rect: Rect, p: Pos2) -> Option<[i8; 2]> {
    if !rect.expand(10.).contains(p) {
        return None;
    }
    let edge = |v: f32, min: f32, max: f32| {
        if (v - min).abs().min((v - max).abs()) > 10. {
            0
        } else if v < (min + max) * 0.5 {
            -1
        } else {
            1
        }
    };
    let hit = [
        edge(p.x, rect.left(), rect.right()),
        edge(p.y, rect.top(), rect.bottom()),
    ];
    (hit != [0, 0]).then_some(hit)
}

pub(super) fn resize_crop(crop: &mut [f32; 4], edges: [i8; 2], uv: [f32; 2]) {
    for axis in 0..2 {
        match edges[axis] {
            -1 => crop[axis] = uv[axis].min(crop[axis + 2] - 0.01).max(0.),
            1 => crop[axis + 2] = uv[axis].max(crop[axis] + 0.01).min(1.),
            _ => (),
        }
    }
}

fn nearby([x, y]: [f32; 2], r: f32) -> [f32; 2] {
    [
        x.clamp(r, 1. - r),
        if y < 0.5 { y + 2.7 * r } else { y - 2.7 * r },
    ]
}

pub(super) fn hit_spot(recipe: &EditRecipe, image: ImageRect, pos: Pos2) -> Option<Gesture> {
    recipe
        .spots
        .iter()
        .enumerate()
        .rev()
        .find_map(|(index, spot)| {
            let source = image.point(spot.source).distance(pos);
            let target = image.point(spot.target).distance(pos);
            (target.min(source) < (spot.radius * image.0.height()).max(7.)).then_some(
                Gesture::Spot {
                    index,
                    source: source < target,
                },
            )
        })
}

fn draw_gradient(
    recipe: &mut EditRecipe,
    tool: Tool,
    sub: usize,
    anchor: [f32; 2],
    uv: [f32; 2],
) -> bool {
    let Some(component) = mask_index(tool)
        .and_then(|i| recipe.masks.get_mut(i))
        .and_then(|m| m.sub_masks.get_mut(sub))
    else {
        return false;
    };
    match (tool, component) {
        (Tool::MaskLinear(_), SubMask::LinearGradient { start, end, .. }) if anchor != uv => {
            *start = anchor;
            *end = uv;
        }
        (
            Tool::MaskRadial(_),
            SubMask::RadialGradient {
                center,
                radius,
                angle_rad,
                ..
            },
        ) if anchor != uv => {
            *center = anchor;
            *angle_rad = 0.;
            *radius = [
                (uv[0] - anchor[0]).abs().max(0.002),
                (uv[1] - anchor[1]).abs().max(0.002),
            ];
        }
        _ => return false,
    }
    true
}
