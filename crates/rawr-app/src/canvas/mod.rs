//! Develop viewport and tools. Pointer positions are logical points, pan and zoom
//! use physical pixels, and all persisted coordinates are normalized image UVs.

mod brush;
#[cfg(test)]
mod brush_tests;
mod depth;
mod gestures;
mod overlays;
mod relight;
mod sampling;
#[cfg(test)]
mod tests;
mod types;

pub use overlays::paint_pill_badge;
pub use sampling::{
    apply_tat_hsl, apply_tat_tone_curve, compute_wb_from_neutral_rgb, hsl_band_weights_from_rgb,
    rgb_to_point_color_swatch,
};
pub use types::{CanvasAction, CropGuideOverlay};

use crate::develop_panel::ActiveCanvasTool as Tool;
use crate::i18n::tr;
use crate::widgets::SliderResult;
use egui::{Align2, Color32, CursorIcon, Rect, Sense, Stroke, StrokeKind, Ui, Vec2, vec2};
use gestures::{crop_hit, hit_spot};
use overlays::paint_photo_info;
use rawr_core::{EditRecipe, ObjectPromptPoint, PhotoMetadata};
use rawr_gpu::{CompareMode, ViewportCallback};
use types::{
    Gesture, ImageRect, MAX_OBJECT_PROMPT_POINTS, MAX_OBJECT_PROMPT_STROKES, ObjectPromptStep,
    PointerFrame,
};

pub struct Canvas {
    pub(crate) mask_issue: Option<([f32; 2], f64)>,
    pub tool: Tool,
    pub crop_guide: CropGuideOverlay,
    pub hud: bool,
    pub compare: CompareMode,
    pub suppress_scroll_zoom: bool,
    /// Optional hovered/selected portrait person face box `[u0, v0, u1, v1]` + label
    /// highlighted on the canvas when working in the Masks tab.
    pub highlight_person_box: Option<([f32; 4], String)>,
    /// Whether left-click in AI Object Select places negative (`-`) background exclusion points.
    pub object_point_negative: bool,
    split: f32,
    fit: bool,
    zoom: f32,
    pan: Vec2,
    last_canvas_size: Vec2,
    last_image_size: Vec2,
    gesture: Option<Gesture>,
    pending_action: Option<CanvasAction>,
    /// Current image hover only. No sample action is emitted until a click.
    pub(crate) eyedropper_hover: Option<(egui::Pos2, [f32; 2])>,
    remove_strokes: Vec<[f32; 3]>,
    object_prompt_box: Option<[f32; 4]>,
    object_prompt_points: Vec<ObjectPromptPoint>,
    object_prompt_strokes: Vec<Vec<[f32; 2]>>,
    object_prompt_active_stroke: Vec<[f32; 2]>,
    object_prompt_history: Vec<ObjectPromptStep>,
}

impl Default for Canvas {
    fn default() -> Self {
        Self {
            mask_issue: None,
            tool: Tool::PanZoom,
            crop_guide: CropGuideOverlay::RuleOfThirds,
            hud: true,
            compare: CompareMode::After,
            suppress_scroll_zoom: false,
            highlight_person_box: None,
            object_point_negative: false,
            split: 0.5,
            fit: true,
            zoom: 1.,
            pan: Vec2::ZERO,
            last_canvas_size: Vec2::ZERO,
            last_image_size: Vec2::ZERO,
            gesture: None,
            pending_action: None,
            eyedropper_hover: None,
            remove_strokes: Vec::new(),
            object_prompt_box: None,
            object_prompt_points: Vec::new(),
            object_prompt_strokes: Vec::new(),
            object_prompt_active_stroke: Vec::new(),
            object_prompt_history: Vec::new(),
        }
    }
}

impl Canvas {
    pub(crate) fn review_point(&self, rect: Rect, pos: egui::Pos2, ppp: f32) -> Option<[f32; 2]> {
        let image = ImageRect::new(rect, self.pan, self.last_image_size, self.zoom, ppp);
        (image.0.is_positive() && image.0.contains(pos)).then(|| image.uv(pos))
    }

    pub fn reset(&mut self) {
        *self = Self {
            hud: self.hud,
            crop_guide: self.crop_guide,
            ..Self::default()
        };
    }

    /// Clears all active interactive AI Object Select prompts (box, `+`/`-` points, brush strokes).
    pub fn clear_object_prompt(&mut self) {
        self.object_prompt_box = None;
        self.object_prompt_points.clear();
        self.object_prompt_strokes.clear();
        self.object_prompt_active_stroke.clear();
        self.object_prompt_history.clear();
    }

    /// Undoes the most recent interactive AI Object Select prompt step (point, stroke, or box).
    /// Returns `true` if a step was removed.
    pub fn undo_last_object_prompt(&mut self) -> bool {
        match self.object_prompt_history.pop() {
            Some(ObjectPromptStep::Point) => self.object_prompt_points.pop().is_some(),
            Some(ObjectPromptStep::Stroke) => self.object_prompt_strokes.pop().is_some(),
            Some(ObjectPromptStep::Box) => self.object_prompt_box.take().is_some(),
            None => {
                self.object_prompt_points.pop().is_some()
                    || self.object_prompt_strokes.pop().is_some()
                    || self.object_prompt_box.take().is_some()
            }
        }
    }

    /// Returns `(has_box, point_count, stroke_count)` for the current AI Object Select prompt session.
    pub fn object_prompt_summary(&self) -> (bool, usize, usize) {
        (
            self.object_prompt_box.is_some(),
            self.object_prompt_points.len(),
            self.object_prompt_strokes.len(),
        )
    }

    /// Builds a [`CanvasAction::RunAiObjectPrompt`] from the currently stored prompt state,
    /// or `None` if no box, points, or brush strokes remain.
    pub fn current_object_prompt_action(&self, refine_active: bool) -> Option<CanvasAction> {
        if self.object_prompt_box.is_none()
            && self.object_prompt_points.is_empty()
            && self.object_prompt_strokes.is_empty()
        {
            return None;
        }
        Some(CanvasAction::RunAiObjectPrompt {
            box_uv: self.object_prompt_box,
            points: self.object_prompt_points.clone(),
            brush_strokes: self.object_prompt_strokes.clone(),
            refine_active,
        })
    }

    fn push_object_prompt_point(&mut self, uv: [f32; 2], positive: bool) {
        if self.object_prompt_points.len() >= MAX_OBJECT_PROMPT_POINTS {
            return;
        }
        self.object_prompt_points.push(ObjectPromptPoint {
            uv: [uv[0].clamp(0.0, 1.0), uv[1].clamp(0.0, 1.0)],
            positive,
        });
        self.object_prompt_history.push(ObjectPromptStep::Point);
    }

    fn push_object_prompt_box(&mut self, box_uv: [f32; 4]) {
        self.object_prompt_box = Some(box_uv);
        self.object_prompt_history
            .retain(|step| *step != ObjectPromptStep::Box);
        self.object_prompt_history.push(ObjectPromptStep::Box);
    }

    fn push_object_prompt_stroke(&mut self, stroke: Vec<[f32; 2]>) {
        if stroke.is_empty() || self.object_prompt_strokes.len() >= MAX_OBJECT_PROMPT_STROKES {
            return;
        }
        self.object_prompt_strokes.push(stroke);
        self.object_prompt_history.push(ObjectPromptStep::Stroke);
    }

    pub fn take_action(&mut self) -> Option<CanvasAction> {
        self.pending_action.take()
    }

    pub fn zoom(&self) -> f32 {
        self.zoom
    }

    pub fn pan(&self) -> Vec2 {
        self.pan
    }

    pub fn split(&self) -> f32 {
        self.split
    }

    fn fit_scale(&self) -> f32 {
        if self.last_canvas_size.x <= 0.0
            || self.last_canvas_size.y <= 0.0
            || self.last_image_size.x <= 0.0
            || self.last_image_size.y <= 0.0
        {
            return 1.0;
        }
        (self.last_canvas_size.x / self.last_image_size.x)
            .min(self.last_canvas_size.y / self.last_image_size.y)
            .max(0.001)
    }

    fn fill_scale(&self) -> f32 {
        if self.last_canvas_size.x <= 0.0
            || self.last_canvas_size.y <= 0.0
            || self.last_image_size.x <= 0.0
            || self.last_image_size.y <= 0.0
        {
            return 1.0;
        }
        (self.last_canvas_size.x / self.last_image_size.x)
            .max(self.last_canvas_size.y / self.last_image_size.y)
            .max(0.001)
    }

    pub fn effective_zoom_ratio(&self) -> f32 {
        if self.fit {
            1.0
        } else {
            (self.zoom / self.fit_scale()).max(1.0)
        }
    }

    pub fn pan_normalized(&self) -> Vec2 {
        if self.fit
            || self.last_image_size.x <= 0.0
            || self.last_image_size.y <= 0.0
            || self.zoom <= 0.0
        {
            return Vec2::ZERO;
        }
        let scaled = self.last_image_size * self.zoom;
        Vec2::new(
            (-self.pan.x / scaled.x).clamp(-0.5, 0.5),
            (-self.pan.y / scaled.y).clamp(-0.5, 0.5),
        )
    }

    pub fn set_navigator_zoom(&mut self, preset: crate::develop_left_panel::NavigatorZoom) {
        use crate::develop_left_panel::NavigatorZoom;
        match preset {
            NavigatorZoom::Fit => {
                self.fit = true;
                self.zoom = 1.0;
                self.pan = Vec2::ZERO;
            }
            NavigatorZoom::Fill => {
                self.fit = false;
                self.zoom = self.fill_scale().max(self.fit_scale());
                self.pan = Vec2::ZERO;
            }
            NavigatorZoom::OneToOne => {
                self.fit = false;
                self.zoom = 1.0;
                self.pan = Vec2::ZERO;
            }
            NavigatorZoom::TwoToOne => {
                self.fit = false;
                self.zoom = 2.0;
                self.pan = Vec2::ZERO;
            }
        }
    }

    pub fn pan_to_normalized(&mut self, uv: Vec2) {
        if self.fit {
            return;
        }
        let clamped = Vec2::new(uv.x.clamp(0.0, 1.0), uv.y.clamp(0.0, 1.0));
        let scaled = self.last_image_size * self.zoom;
        if scaled.x > 0.0 && scaled.y > 0.0 {
            self.pan = (Vec2::splat(0.5) - clamped) * scaled;
        }
    }

    pub fn toggle_fit(&mut self) {
        self.fit = !self.fit;
        self.zoom = 1.;
        self.pan = Vec2::ZERO;
    }

    pub fn toggle_before_after(&mut self) {
        self.compare = match self.compare {
            CompareMode::Before => CompareMode::After,
            CompareMode::After | CompareMode::Split => CompareMode::Before,
        };
    }

    pub fn toggle_split(&mut self) {
        self.compare = match self.compare {
            CompareMode::Split => CompareMode::After,
            CompareMode::After | CompareMode::Before => CompareMode::Split,
        };
    }

    pub fn cycle_compare(&mut self) {
        self.compare = match self.compare {
            CompareMode::After => CompareMode::Split,
            CompareMode::Split => CompareMode::Before,
            CompareMode::Before => CompareMode::After,
        };
    }

    pub fn show(
        &mut self,
        ui: &mut Ui,
        (w, h): (u32, u32),
        meta: &PhotoMetadata,
        recipe: &mut EditRecipe,
        sub: usize,
    ) -> SliderResult {
        let mut edit = SliderResult::default();
        self.eyedropper_hover = None;
        let rect = ui.available_rect_before_wrap();
        let response = ui.allocate_rect(rect, Sense::click_and_drag());
        let ppp = ui.ctx().pixels_per_point();
        let pixels = rect.size() * ppp;
        let size = vec2(w as f32, h as f32);
        self.last_canvas_size = pixels;
        self.last_image_size = size;
        let pointer = response.hover_pos();
        let pill_max_w = match self.tool {
            Tool::AiObjectBox | Tool::AiObjectBrush | Tool::AiObjectPoints => 540.,
            Tool::Crop
            | Tool::GuidedUpright
            | Tool::AiObjectRemoveBrush { .. }
            | Tool::RefineEdge { .. }
            | Tool::MatteBackground { .. }
            | Tool::MaskDepth(_)
            | Tool::Relight(_)
            | Tool::LensBlurFocusPicker => 520.,
            Tool::WbEyedropper
            | Tool::TargetedAdjustment(_)
            | Tool::PointColorPicker
            | Tool::ColorAnchorPicker => 470.,
            Tool::RedEye { .. } => 410.,
            _ => 346.,
        };
        let pill = Rect::from_center_size(
            rect.center_top() + vec2(0., 29.),
            vec2(rect.width().min(pill_max_w), 34.),
        );
        let on_pill = self.tool != Tool::PanZoom && pointer.is_some_and(|p| pill.contains(p));
        // Reserve room above a fitted image so the tool pill never hides the top crop handle.
        let vertical_margin = if self.tool == Tool::PanZoom {
            36.
        } else {
            112.
        };
        let safe_w = size.x.max(1.0);
        let safe_h = size.y.max(1.0);
        let raw_fit_zoom =
            ((pixels.x - 36. * ppp) / safe_w).min((pixels.y - vertical_margin * ppp) / safe_h);
        let fit_zoom = if raw_fit_zoom.is_finite() {
            raw_fit_zoom.max(0.001)
        } else {
            1.0
        };
        if self.fit {
            self.zoom = fit_zoom;
            self.pan = Vec2::ZERO;
        }
        if let Some(pos) = pointer
            && !on_pill
            && !self.suppress_scroll_zoom
        {
            let factor = ui.input(|i| {
                if i.zoom_delta() != 1. {
                    i.zoom_delta()
                } else {
                    (i.smooth_scroll_delta.y * 0.0022).exp()
                }
            });
            if factor.is_finite()
                && (factor - 1.).abs() > 0.0001
                && self.zoom.is_finite()
                && self.zoom > 0.0
            {
                let zoom = (self.zoom * factor).clamp(0.001, 16.);
                let rel = (pos - rect.center()) * ppp;
                self.pan = rel - (rel - self.pan) * (zoom / self.zoom);
                self.fit = false;
                self.zoom = zoom;
            }
        }
        if self.tool == Tool::PanZoom && response.double_clicked() {
            let old = ImageRect::new(rect, self.pan, size, self.zoom, ppp);
            self.toggle_fit();
            if self.fit {
                self.zoom = fit_zoom;
            } else if let Some(p) = pointer {
                self.pan = (Vec2::splat(0.5) - Vec2::from(old.uv(p))) * size;
            }
        }
        let image = ImageRect::new(rect, self.pan, size, self.zoom, ppp);
        let split_x = rect.left() + rect.width() * self.split;
        let frame = PointerFrame {
            rect,
            image,
            ppp,
            split_x,
            pill,
            on_pill,
            pointer,
            response: &response,
        };
        self.handle_pointer_gestures(ui, &frame, recipe, sub, &mut edit);

        let painter = ui.painter_at(rect);
        painter.add(egui_wgpu::Callback::new_paint_callback(
            rect,
            ViewportCallback {
                canvas_size_px: pixels.into(),
                pan_offset_px: self.pan.into(),
                zoom_px_per_texel: self.zoom,
                split_x: self.split,
                compare_mode: self.compare,
            },
        ));
        let image = ImageRect::new(rect, self.pan, size, self.zoom, ppp);
        // The viewport shader paints its own gray surround. Cover only the margins,
        // keeping the one-pixel image border and every source pixel intact.
        let matte = crate::theme::appearance(ui).canvas();
        if matte != crate::theme::BG_CANVAS {
            let outer = image.0.expand(1. / ppp.max(0.1));
            let bounds = outer.intersect(rect);
            if bounds.is_positive() {
                let middle = rect.with_min_y(bounds.top()).with_max_y(bounds.bottom());
                for margin in [
                    rect.with_max_y(bounds.top()),
                    rect.with_min_y(bounds.bottom()),
                    middle.with_max_x(bounds.left()),
                    middle.with_min_x(bounds.right()),
                ] {
                    if margin.is_positive() {
                        painter.rect_filled(margin, 0, matte);
                    }
                }
            } else {
                painter.rect_filled(rect, 0, matte);
            }
        }
        if let Some((uv, until)) = self.mask_issue {
            let time = ui.input(|i| i.time);
            let pos = image.point(uv);
            if time >= until || pointer.is_some_and(|p| p.distance(pos) < 20.) {
                self.mask_issue = None;
            } else {
                painter.circle_stroke(pos, 18., Stroke::new(3., Color32::BLACK));
                painter.circle_stroke(pos, 18., Stroke::new(1.5, Color32::WHITE));
                ui.ctx()
                    .request_repaint_after(std::time::Duration::from_secs_f64(until - time));
            }
        }
        if let Some((box_uv, label)) = &self.highlight_person_box {
            let p0 = image.point([box_uv[0], box_uv[1]]);
            let p1 = image.point([box_uv[2], box_uv[3]]);
            let box_rect = Rect::from_two_pos(p0, p1);
            if box_rect.width() > 2.0 && box_rect.height() > 2.0 {
                let accent = Color32::from_rgb(129, 140, 248);
                painter.rect_filled(
                    box_rect,
                    6.0,
                    Color32::from_rgba_unmultiplied(99, 102, 241, 28),
                );
                painter.rect_stroke(box_rect, 6.0, Stroke::new(2.0, accent), StrokeKind::Outside);
                paint_pill_badge(
                    &painter,
                    box_rect.left_top() + vec2(0., -4.),
                    Align2::LEFT_BOTTOM,
                    label,
                );
            }
        }
        if ui.input(|i| i.key_down(egui::Key::Space)) && !ui.ctx().egui_wants_keyboard_input() {
            ui.ctx().set_cursor_icon(if response.dragged() {
                CursorIcon::Grabbing
            } else {
                CursorIcon::Grab
            });
        } else if self.tool == Tool::PanZoom {
            if self.hud {
                paint_photo_info(&painter, rect, meta, self.zoom);
            }
            if self.compare != CompareMode::After {
                paint_pill_badge(
                    &painter,
                    rect.left_top() + vec2(12., 12.),
                    Align2::LEFT_TOP,
                    tr("Before"),
                );
            }
            if self.compare == CompareMode::Split {
                paint_pill_badge(
                    &painter,
                    rect.right_top() + vec2(-12., 12.),
                    Align2::RIGHT_TOP,
                    tr("After"),
                );
            }
            if pointer
                .is_some_and(|p| self.compare == CompareMode::Split && (p.x - split_x).abs() < 12.)
            {
                ui.ctx().set_cursor_icon(CursorIcon::ResizeHorizontal);
            } else if response.dragged() {
                ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
            }
        } else {
            self.paint_tool(&painter, image, recipe, sub, pointer.filter(|_| !on_pill));
            if let Some(pos) = pointer
                && !on_pill
            {
                if matches!(
                    self.tool,
                    Tool::WbEyedropper | Tool::PointColorPicker | Tool::ColorAnchorPicker
                ) && image.0.contains(pos)
                {
                    self.eyedropper_hover = Some((pos, image.uv(pos)));
                }
                let cursor = match self.tool {
                    Tool::Crop => match crop_hit(image.crop(recipe.geometry.crop_rect), pos) {
                        Some([0, _]) => CursorIcon::ResizeVertical,
                        Some([_, 0]) => CursorIcon::ResizeHorizontal,
                        Some([a, b]) if a == b => CursorIcon::ResizeNwSe,
                        Some(_) => CursorIcon::ResizeNeSw,
                        None => CursorIcon::Default,
                    },
                    Tool::WbEyedropper
                    | Tool::PointColorPicker
                    | Tool::ColorAnchorPicker
                    | Tool::LensBlurFocusPicker
                    | Tool::GuidedUpright
                    | Tool::RedEye { .. }
                    | Tool::AiObjectBox
                    | Tool::AiObjectBrush
                    | Tool::AiObjectPoints => CursorIcon::Crosshair,
                    Tool::MaskDepth(_)
                        if matches!(self.gesture, Some(Gesture::DepthPoint { .. })) =>
                    {
                        CursorIcon::None
                    }
                    Tool::TargetedAdjustment(_) => CursorIcon::ResizeVertical,
                    Tool::Relight(_) if matches!(self.gesture, Some(Gesture::Light { .. })) => {
                        CursorIcon::Grabbing
                    }
                    Tool::MaskBrush { .. }
                    | Tool::RefineEdge { .. }
                    | Tool::AiObjectRemoveBrush { .. }
                        if image.0.contains(pos) =>
                    {
                        CursorIcon::None
                    }
                    Tool::SpotHeal { .. } if hit_spot(recipe, image, pos).is_some() => {
                        CursorIcon::Grab
                    }
                    _ => CursorIcon::Crosshair,
                };
                ui.ctx().set_cursor_icon(cursor);
            }
            self.tool_pill(ui, pill, recipe, &mut edit);
        }
        edit
    }
}
