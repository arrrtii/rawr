//! A pin needs only the last position in each frame, including the release.
use super::types::{Gesture, PointerFrame};
use super::{Canvas, Tool};
use crate::widgets::SliderResult;
use egui::{Event, PointerButton, Pos2, Ui};
use rawr_core::{EditRecipe, SubMask};

impl Canvas {
    pub(super) fn handle_depth_point(
        &mut self,
        ui: &Ui,
        frame: &PointerFrame<'_>,
        recipe: &mut EditRecipe,
        sub: usize,
        edit: &mut SliderResult,
    ) -> bool {
        let dragging = match self.gesture {
            Some(Gesture::DepthPoint { mask, sub: index }) => {
                if self.tool != Tool::MaskDepth(mask) || sub != index {
                    self.gesture = None;
                    edit.committed = true;
                    return true;
                }
                true
            }
            None if matches!(self.tool, Tool::MaskDepth(_)) && frame.primary_pressed(ui) => false,
            _ => return false,
        };
        let Tool::MaskDepth(mask) = self.tool else {
            return false;
        };
        let Some(SubMask::Raster {
            depth_selection, ..
        }) = recipe
            .masks
            .get_mut(mask)
            .and_then(|m| m.sub_masks.get_mut(sub))
            .filter(|s| s.is_depth_map())
        else {
            self.gesture = None;
            self.tool = Tool::PanZoom;
            return false;
        };

        let drag = frame.pin_drag(ui, dragging);
        if let Some(pos) = drag.latest {
            let mut selected = depth_selection.unwrap_or_default().bounded();
            selected.point = frame.image.uv(pos);
            if *depth_selection != Some(selected) {
                *depth_selection = Some(selected);
                edit.changed = true;
            }
        }
        edit.committed |= drag.committed;
        self.gesture = drag.dragging.then_some(Gesture::DepthPoint { mask, sub });
        drag.dragging || edit.committed
    }
}

#[derive(Default)]
pub(super) struct PinDrag {
    pub start: Option<Pos2>,
    pub latest: Option<Pos2>,
    pub dragging: bool,
    pub committed: bool,
}

impl PointerFrame<'_> {
    pub(super) fn pin_drag(&self, ui: &Ui, dragging: bool) -> PinDrag {
        let mut drag = PinDrag {
            dragging,
            ..Default::default()
        };
        ui.input(|input| {
            for event in &input.events {
                match *event {
                    Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed: true,
                        ..
                    } if !drag.dragging && self.on_photo(pos) => {
                        drag.dragging = true;
                        drag.start = Some(pos);
                        drag.latest = Some(pos);
                    }
                    Event::PointerMoved(pos) if drag.dragging => drag.latest = Some(pos),
                    Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed: false,
                        ..
                    } if drag.dragging => {
                        drag.latest = Some(pos);
                        drag.dragging = false;
                        drag.committed = true;
                    }
                    Event::WindowFocused(false) if drag.dragging => {
                        drag.dragging = false;
                        drag.committed = true;
                    }
                    _ => {}
                }
            }
            if drag.dragging && !input.pointer.primary_down() {
                drag.dragging = false;
                drag.committed = true;
            }
        });
        drag
    }
}
