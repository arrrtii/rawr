//! Keep a live dab at the pointer while sampling the path by distance.
//! Only the end of the current stroke can move, never a previous stroke.
use super::types::{Gesture, ImageRect, MAX_BRUSH_DABS, PointerFrame};
use super::{Canvas, Tool};
use crate::widgets::SliderResult;
use egui::{Event, PointerButton, Ui, Vec2};
use rawr_core::{BrushDab, EditRecipe, MaskCombineOp, SubMask, SubjectEdges, SubjectSettings};

#[derive(Clone, Copy)]
pub(super) struct BrushStroke {
    mask: usize,
    sub: usize,
    refine: bool,
    brush: BrushDab,
    start: usize,
    len: usize,
    /// Distance since the last fixed dab, in multiples of the spacing.
    fraction: f32,
    blend_flow: bool,
}

impl BrushStroke {
    pub(super) fn begin(
        recipe: &mut EditRecipe,
        tool: Tool,
        sub: usize,
        pos: [f32; 2],
    ) -> Option<Self> {
        let (Tool::MaskBrush {
            mask_idx,
            radius,
            feather,
            flow,
        }
        | Tool::RefineEdge {
            mask_idx,
            radius,
            feather,
            flow,
        }) = tool
        else {
            return None;
        };
        let mask = recipe.masks.get_mut(mask_idx)?;
        let inverted = mask.is_submask_inverted(sub);
        let refine = matches!(tool, Tool::RefineEdge { .. });
        let component = mask.sub_masks.get_mut(sub)?;
        let (dabs, blend_flow) = if refine {
            if !component.supports_subject_edges() {
                return None;
            }
            let SubMask::Raster { subject_edges, .. } = component else {
                return None;
            };
            // Legacy masks keep their unpainted area unchanged. Refinement
            // uses maximum coverage, so overlapping tips never build up flow.
            let edges = subject_edges.get_or_insert_with(|| {
                Box::new(SubjectEdges {
                    settings: SubjectSettings {
                        recovery: 0.,
                        ..Default::default()
                    },
                    matte: None,
                })
            });
            (&mut edges.settings.strokes, false)
        } else {
            let SubMask::Brush { dabs, op, .. } = component else {
                return None;
            };
            // Fade only where zero flow is neutral under the mask operation.
            // Intersect needs coverage 1, Add and Subtract need coverage 0.
            (dabs, inverted == (*op == MaskCombineOp::Intersect))
        };
        if dabs.len() >= MAX_BRUSH_DABS {
            return None;
        }
        let brush = BrushDab {
            pos,
            radius,
            feather,
            flow,
        };
        let start = dabs.len();
        dabs.push(brush);
        Some(Self {
            mask: mask_idx,
            sub,
            refine,
            brush,
            start,
            len: dabs.len(),
            fraction: 0.,
            blend_flow,
        })
    }

    pub(super) fn advance(
        &mut self,
        recipe: &mut EditRecipe,
        image: ImageRect,
        uv: [f32; 2],
    ) -> bool {
        let Some(component) = recipe
            .masks
            .get_mut(self.mask)
            .and_then(|mask| mask.sub_masks.get_mut(self.sub))
        else {
            return false;
        };
        if self.refine && !component.supports_subject_edges() {
            return false;
        }
        let dabs = match component {
            SubMask::Brush { dabs, .. } if !self.refine => dabs,
            SubMask::Raster {
                subject_edges: Some(edges),
                ..
            } if self.refine => &mut edges.settings.strokes,
            _ => return false,
        };
        if dabs.len() != self.len || self.len >= MAX_BRUSH_DABS || self.brush.pos == uv {
            return false;
        }
        let from = Vec2::from(self.brush.pos);
        let delta = Vec2::from(uv) - from;
        let size = image.0.size();
        let movement = delta * size;
        let spacing = (self.brush.radius * size.y * 0.32).max(0.5);
        let distance = movement.length();
        let travel = distance / spacing;
        if !travel.is_finite() || travel <= 0. {
            return false;
        }

        if self.fraction > 0. {
            // Pin sharp turns (60 degrees or more) but ignore tiny jitter.
            // If a fixed dab happens to sit right before a turn, use the
            // previous interval to establish the incoming direction.
            let min_run = (spacing * 0.2).min(1.5);
            let mut incoming = (from - Vec2::from(dabs[self.len - 2].pos)) * size;
            if incoming.length() < min_run && self.len > self.start + 2 {
                incoming = (from - Vec2::from(dabs[self.len - 3].pos)) * size;
            }
            let run = incoming.length();
            if run >= min_run && incoming.dot(movement) <= 0.5 * run * distance {
                self.start = self.len - 1;
                self.fraction = 0.;
            } else {
                dabs.pop();
                if dabs.len() > self.start + 1 {
                    dabs[self.len - 2].flow = self.brush.flow;
                }
            }
        }

        // Carry the unfinished interval around bends. One long move and many
        // small moves along the same path produce the same fixed samples.
        let mut total = self.fraction + travel;
        // Don't split a single dab in two due to UV rounding at a boundary.
        let nearest = total.round();
        if nearest >= 1. && (nearest - total).abs() * spacing < 0.001 {
            total = nearest;
        }
        let count = (total.floor() as usize).min(MAX_BRUSH_DABS - dabs.len());
        for i in 1..=count {
            let pos = if i as f32 == total {
                uv
            } else {
                let t = (i as f32 - self.fraction) / travel;
                (from + delta * t).into()
            };
            dabs.push(BrushDab { pos, ..self.brush });
        }
        self.fraction = total.fract();
        self.brush.pos = uv;
        if self.fraction > 0. && dabs.len() < MAX_BRUSH_DABS {
            let mut tip = self.brush;
            if self.blend_flow {
                // Keep the initial press intact. Once moving, the tip has full
                // flow and the trailing dab builds as the tip moves away.
                let partial = self.brush.flow * self.fraction;
                if dabs.len() == self.start + 1 {
                    tip.flow = partial;
                } else if let Some(last) = dabs.last_mut() {
                    last.flow = partial;
                }
            }
            dabs.push(tip);
        }
        self.len = dabs.len();
        true
    }
}

impl Canvas {
    pub(super) fn handle_mask_brush(
        &mut self,
        ui: &Ui,
        frame: &PointerFrame<'_>,
        recipe: &mut EditRecipe,
        sub: usize,
        edit: &mut SliderResult,
    ) -> bool {
        let mut stroke = match self.gesture {
            Some(Gesture::Brush(stroke)) => {
                let same_tool = match self.tool {
                    Tool::MaskBrush { mask_idx, .. } => !stroke.refine && mask_idx == stroke.mask,
                    Tool::RefineEdge { mask_idx, .. } => stroke.refine && mask_idx == stroke.mask,
                    _ => false,
                };
                if !same_tool || sub != stroke.sub {
                    self.gesture = None;
                    edit.committed = true;
                    return true;
                }
                Some(stroke)
            }
            None if matches!(self.tool, Tool::MaskBrush { .. } | Tool::RefineEdge { .. }) => None,
            _ => return false,
        };
        if stroke.is_none() && !frame.primary_pressed(ui) {
            return false;
        }

        let down = ui.input(|input| {
            for event in &input.events {
                match *event {
                    Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed: true,
                        ..
                    } if stroke.is_none() && frame.on_photo(pos) => {
                        stroke = BrushStroke::begin(recipe, self.tool, sub, frame.image.uv(pos));
                        edit.changed |= stroke.is_some();
                    }
                    Event::PointerMoved(pos) => {
                        if let Some(s) = &mut stroke {
                            edit.changed |= s.advance(recipe, frame.image, frame.image.uv(pos));
                        }
                    }
                    Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed: false,
                        ..
                    } => {
                        if let Some(mut s) = stroke.take() {
                            edit.changed |= s.advance(recipe, frame.image, frame.image.uv(pos));
                            edit.committed = true;
                        }
                    }
                    Event::WindowFocused(false) => {
                        edit.committed |= stroke.take().is_some();
                    }
                    _ => {}
                }
            }
            input.pointer.primary_down()
        });
        if !down && stroke.is_some() {
            stroke = None;
            edit.committed = true;
        }
        self.gesture = stroke.map(Gesture::Brush);
        stroke.is_some() || edit.committed
    }
}
