//! Develop viewport and tools. Pointer positions are logical points, pan and zoom
//! use physical pixels, and all persisted coordinates are normalized image UVs.
use crate::develop_panel::{ActiveCanvasTool as Tool, MAX_SPOTS, TatTarget};
use crate::i18n::tr;
use crate::theme;
use crate::widgets::SliderResult;
use egui::{
    Align2, Color32, CursorIcon, FontId, Painter, PointerButton, Pos2, Rect, Sense, Shape, Stroke,
    StrokeKind, Ui, Vec2, pos2, vec2,
};
use rawr_core::{
    BrushDab, EditRecipe, ObjectPromptPoint, PhotoMetadata, PointColorSwatch, RedEyePatch,
    SpotPatch, SubMask, UprightGuide,
};
use rawr_gpu::{CompareMode, ViewportCallback};

const MAX_UPRIGHT_GUIDES: usize = 4;
const MAX_RED_EYES: usize = 16;
const MAX_REMOVE_STROKES: usize = 4096;
const MAX_BRUSH_DABS: usize = 16_384;
const MAX_OBJECT_PROMPT_POINTS: usize = 64;
const MAX_OBJECT_PROMPT_STROKES: usize = 32;
const MAX_OBJECT_STROKE_VERTS: usize = 512;

#[derive(Clone, Copy)]
struct ImageRect(Rect);

impl ImageRect {
    fn new(canvas: Rect, pan: Vec2, size: Vec2, zoom: f32, ppp: f32) -> Self {
        let safe_ppp = if ppp.is_finite() && ppp > 1e-3 {
            ppp
        } else {
            1.0
        };
        let safe_zoom = if zoom.is_finite() && zoom > 0.0 {
            zoom
        } else {
            1.0
        };
        Self(Rect::from_center_size(
            canvas.center() + pan / safe_ppp,
            size * safe_zoom / safe_ppp,
        ))
    }

    fn uv(self, point: Pos2) -> [f32; 2] {
        let sz = self.0.size();
        if !sz.x.is_finite() || !sz.y.is_finite() || sz.x <= 1e-6 || sz.y <= 1e-6 {
            return [0.0, 0.0];
        }
        let v = (point - self.0.min) / sz;
        let u = if v.x.is_finite() {
            v.x.clamp(0., 1.)
        } else {
            0.0
        };
        let y = if v.y.is_finite() {
            v.y.clamp(0., 1.)
        } else {
            0.0
        };
        [u, y]
    }

    fn point(self, uv: [f32; 2]) -> Pos2 {
        self.0.min + self.0.size() * Vec2::from(uv)
    }

    fn crop(self, [l, t, r, b]: [f32; 4]) -> Rect {
        Rect::from_min_max(self.point([l, t]), self.point([r, b]))
    }
}

/// Composition guide overlay rendered inside the active Crop frame (`Shift+O` cycles).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CropGuideOverlay {
    #[default]
    RuleOfThirds,
    GoldenRatio,
    Diagonals,
    Grid,
    Off,
}

impl CropGuideOverlay {
    pub fn next(self) -> Self {
        match self {
            Self::RuleOfThirds => Self::GoldenRatio,
            Self::GoldenRatio => Self::Diagonals,
            Self::Diagonals => Self::Grid,
            Self::Grid => Self::Off,
            Self::Off => Self::RuleOfThirds,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::RuleOfThirds => "Rule of Thirds",
            Self::GoldenRatio => "Golden Ratio",
            Self::Diagonals => "Diagonals",
            Self::Grid => "Grid",
            Self::Off => "Off",
        }
    }
}

/// Interactive canvas action emitted for `app.rs` to sample pixels and mutate the recipe.
#[derive(Debug, Clone, PartialEq)]
pub enum CanvasAction {
    SampleWhiteBalance {
        uv: [f32; 2],
    },
    TargetedDrag {
        uv: [f32; 2],
        target: TatTarget,
        delta: f32,
        committed: bool,
    },
    PickPointColor {
        uv: [f32; 2],
    },
    PickLensBlurFocus {
        uv: [f32; 2],
    },
    SolveGuidedUpright,
    RunAiObjectBox {
        box_uv: [f32; 4],
    },
    RunAiObjectPrompt {
        box_uv: Option<[f32; 4]>,
        points: Vec<ObjectPromptPoint>,
        brush_strokes: Vec<Vec<[f32; 2]>>,
        refine_active: bool,
    },
    RunAiObjectRemove {
        strokes: Vec<[f32; 3]>,
    },
}

#[derive(Clone, Copy)]
enum Gesture {
    Pan,
    Split,
    Crop([i8; 2]),
    Draw([f32; 2]),
    Spot {
        index: usize,
        source: bool,
    },
    Targeted {
        start_uv: [f32; 2],
        target: TatTarget,
        moved: bool,
    },
    UprightGuide {
        start: [f32; 2],
        current: [f32; 2],
    },
    ObjectBox {
        start: [f32; 2],
        current: [f32; 2],
    },
    ObjectBrush,
    RemoveBrush,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ObjectPromptStep {
    Box,
    Point,
    Stroke,
}

struct ObjectPromptOverlay<'a> {
    box_uv: Option<[f32; 4]>,
    points: &'a [ObjectPromptPoint],
    strokes: &'a [Vec<[f32; 2]>],
    active_stroke: &'a [[f32; 2]],
}

pub struct Canvas {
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
            | Tool::LensBlurFocusPicker => 520.,
            Tool::WbEyedropper | Tool::TargetedAdjustment(_) | Tool::PointColorPicker => 470.,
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
        let primary = PointerButton::Primary;
        let clicked = response.clicked_by(primary);
        let secondary_clicked = response.clicked_by(PointerButton::Secondary);
        let neg_modifier = ui.input(|i| i.modifiers.alt || i.modifiers.shift);
        let split_x = rect.left() + rect.width() * self.split;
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
                _ if image.0.contains(pos) => Some(Gesture::Draw(image.uv(pos))),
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
                    edit.changed = draw_mask(
                        recipe,
                        self.tool,
                        sub,
                        anchor,
                        uv,
                        image,
                        response.drag_started() || clicked,
                    );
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
                    accent,
                );
            }
        }
        if self.tool == Tool::PanZoom {
            if self.hud {
                paint_photo_info(&painter, rect, meta);
            }
            if self.compare != CompareMode::After {
                badge(
                    &painter,
                    rect.left_top() + vec2(12., if self.hud { 80. } else { 12. }),
                    Align2::LEFT_TOP,
                    tr("Before"),
                );
            }
            if self.compare == CompareMode::Split {
                badge(
                    &painter,
                    rect.right_top() + vec2(-12., if self.hud { 80. } else { 12. }),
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
            paint_tool(
                &painter,
                image,
                self.tool,
                self.crop_guide,
                recipe,
                sub,
                pointer.filter(|_| !on_pill),
                self.gesture,
                &self.remove_strokes,
                ObjectPromptOverlay {
                    box_uv: self.object_prompt_box,
                    points: &self.object_prompt_points,
                    strokes: &self.object_prompt_strokes,
                    active_stroke: &self.object_prompt_active_stroke,
                },
            );
            if let Some(pos) = pointer
                && !on_pill
            {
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
                    | Tool::LensBlurFocusPicker
                    | Tool::GuidedUpright
                    | Tool::RedEye { .. }
                    | Tool::AiObjectBox
                    | Tool::AiObjectBrush
                    | Tool::AiObjectPoints => CursorIcon::Crosshair,
                    Tool::TargetedAdjustment(_) => CursorIcon::ResizeVertical,
                    Tool::MaskBrush { .. } | Tool::AiObjectRemoveBrush { .. }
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

    fn tool_pill(
        &mut self,
        ui: &mut Ui,
        rect: Rect,
        recipe: &mut EditRecipe,
        edit: &mut SliderResult,
    ) {
        let (tool, hint, done_label): (String, String, &'static str) = match self.tool {
            Tool::Crop => (
                tr("Crop").to_owned(),
                if rect.width() > 420. {
                    format!("- {} - Shift+O", tr(self.crop_guide.label()))
                } else {
                    format!("- {}", tr(self.crop_guide.label()))
                },
                tr("Done  Esc"),
            ),
            Tool::WbEyedropper => (
                tr("WB Eyedropper").to_owned(),
                tr("- Click neutral gray - Esc done").to_owned(),
                tr("Done"),
            ),
            Tool::TargetedAdjustment(target) => (
                tr_format!("Targeted {0}", tr(target.label())),
                tr("- Drag up/down on photo - Esc done").to_owned(),
                tr("Done"),
            ),
            Tool::PointColorPicker => (
                tr("Point Color").to_owned(),
                tr("- Click exact color to sample - Esc done").to_owned(),
                tr("Done"),
            ),
            Tool::LensBlurFocusPicker => (
                tr("Lens Blur Focus").to_owned(),
                tr("- Click subject to set focal plane - Esc done").to_owned(),
                tr("Done"),
            ),
            Tool::GuidedUpright => (
                tr_format!(
                    "Guided Upright ({0}/{1})",
                    recipe.geometry.upright_guides.len(),
                    MAX_UPRIGHT_GUIDES
                ),
                tr("- Draw 2-4 lines").to_owned(),
                tr("Done"),
            ),
            Tool::RedEye { .. } => (
                tr("Red-Eye").to_owned(),
                tr("- Click pupil to darken - Esc done").to_owned(),
                tr("Done"),
            ),
            Tool::AiObjectBox => (
                tr("AI Object Box").to_owned(),
                tr("- Drag box or click +/- pts - Esc done").to_owned(),
                tr("Done"),
            ),
            Tool::AiObjectBrush => (
                tr("AI Object Brush").to_owned(),
                tr("- Paint object, Alt/R-click = Exclude").to_owned(),
                tr("Done"),
            ),
            Tool::AiObjectPoints => (
                tr("AI Object Points").to_owned(),
                tr("- Click + Add, Alt/R-click - Exclude").to_owned(),
                tr("Done"),
            ),
            Tool::AiObjectRemoveBrush { .. } => (
                tr("AI Remove").to_owned(),
                tr("- Paint object to remove").to_owned(),
                tr("Done"),
            ),
            Tool::MaskLinear(_) => (
                tr("Linear").to_owned(),
                tr("Drag from full effect to zero").to_owned(),
                tr("Done  Esc"),
            ),
            Tool::MaskRadial(_) => (
                tr("Radial").to_owned(),
                tr("Drag out from the center").to_owned(),
                tr("Done  Esc"),
            ),
            Tool::MaskBrush { .. } => (
                tr("Brush").to_owned(),
                tr("Drag to paint the mask").to_owned(),
                tr("Done  Esc"),
            ),
            Tool::SpotHeal { is_heal, .. } => (
                if is_heal { tr("Heal") } else { tr("Clone") }.to_owned(),
                tr("Click to add - Drag to refine").to_owned(),
                tr("Done  Esc"),
            ),
            Tool::PanZoom => return,
        };
        ui.painter().rect(
            rect,
            17,
            theme::BG_SURFACE,
            Stroke::new(1., Color32::from_white_alpha(42)),
            StrokeKind::Inside,
        );
        ui.scope_builder(
            egui::UiBuilder::new()
                .max_rect(rect.shrink2(vec2(9., 3.)))
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
            |ui| {
                ui.label(egui::RichText::new(tool).strong());
                if rect.width() > 315. {
                    ui.label(
                        egui::RichText::new(hint)
                            .size(11.5)
                            .color(theme::TEXT_MUTED),
                    );
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add(egui::Button::new(done_label).corner_radius(12))
                        .clicked()
                    {
                        if matches!(self.tool, Tool::AiObjectRemoveBrush { .. }) {
                            self.remove_strokes.clear();
                        }
                        self.tool = Tool::PanZoom;
                    }
                    if self.tool == Tool::Crop
                        && ui
                            .add(egui::Button::new(tr("Guide")).small().corner_radius(10))
                            .on_hover_text(tr("Cycle crop overlay guide (Shift+O)"))
                            .clicked()
                    {
                        self.crop_guide = self.crop_guide.next();
                    }
                    if self.tool == Tool::GuidedUpright {
                        if ui
                            .add_enabled(
                                !recipe.geometry.upright_guides.is_empty(),
                                egui::Button::new(tr("Clear")).small().corner_radius(10),
                            )
                            .clicked()
                        {
                            recipe.geometry.upright_guides.clear();
                            edit.changed = true;
                            edit.committed = true;
                        }
                        if ui
                            .add_enabled(
                                recipe.geometry.upright_guides.len() >= 2,
                                egui::Button::new(
                                    egui::RichText::new(tr("Solve")).color(Color32::WHITE),
                                )
                                .small()
                                .fill(theme::ACCENT_INDIGO)
                                .corner_radius(10),
                            )
                            .on_hover_text(tr("Solve perspective transform from drawn guide lines"))
                            .clicked()
                        {
                            self.pending_action = Some(CanvasAction::SolveGuidedUpright);
                        }
                    }
                    if matches!(self.tool, Tool::AiObjectRemoveBrush { .. }) {
                        let has_strokes = !self.remove_strokes.is_empty();
                        if ui
                            .add_enabled(
                                has_strokes,
                                egui::Button::new(tr("Clear")).small().corner_radius(10),
                            )
                            .clicked()
                        {
                            self.remove_strokes.clear();
                        }
                        if ui
                            .add_enabled(
                                has_strokes,
                                egui::Button::new(
                                    egui::RichText::new(tr("Remove Object")).color(Color32::WHITE),
                                )
                                .small()
                                .fill(theme::ACCENT_INDIGO)
                                .corner_radius(10),
                            )
                            .on_hover_text(tr("Run AI content-aware removal over painted strokes"))
                            .clicked()
                        {
                            let strokes = std::mem::take(&mut self.remove_strokes);
                            self.pending_action = Some(CanvasAction::RunAiObjectRemove { strokes });
                        }
                    }
                });
            },
        );
    }
}

/// Computes a [`PointColorSwatch`] (`src_hue_deg`, `src_sat`, `src_luma`) from normalized RGB `[0.0..=1.0]`.
pub fn rgb_to_point_color_swatch(rgb: [f32; 3]) -> PointColorSwatch {
    if !rgb[0].is_finite() || !rgb[1].is_finite() || !rgb[2].is_finite() {
        return PointColorSwatch::default();
    }
    let r = rgb[0].clamp(0.0, 1.0);
    let g = rgb[1].clamp(0.0, 1.0);
    let b = rgb[2].clamp(0.0, 1.0);
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let delta = max_c - min_c;

    let src_hue_deg = if delta < 1e-6 {
        0.0
    } else if (max_c - r).abs() < 1e-6 {
        60.0 * ((g - b) / delta).rem_euclid(6.0)
    } else if (max_c - g).abs() < 1e-6 {
        60.0 * (((b - r) / delta) + 2.0)
    } else {
        60.0 * (((r - g) / delta) + 4.0)
    }
    .rem_euclid(360.0);

    let src_sat = if max_c > 1e-6 {
        (delta / max_c).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let src_luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);

    PointColorSwatch {
        src_hue_deg,
        src_sat,
        src_luma,
        ..PointColorSwatch::default()
    }
}

/// Computes adjusted `(temperature, tint)` from a sampled neutral gray RGB `[0.0..=1.0]` pixel.
pub fn compute_wb_from_neutral_rgb(
    rgb: [f32; 3],
    current_temp: f32,
    current_tint: f32,
) -> (f32, f32) {
    let cur_temp = current_temp.clamp(-100.0, 100.0);
    let cur_tint = current_tint.clamp(-100.0, 100.0);
    if !rgb[0].is_finite() || !rgb[1].is_finite() || !rgb[2].is_finite() {
        return (cur_temp, cur_tint);
    }
    let r = rgb[0].clamp(0.0, 1.0);
    let g = rgb[1].clamp(0.0, 1.0);
    let b = rgb[2].clamp(0.0, 1.0);
    if r.max(g).max(b) < 1e-4 {
        return (cur_temp, cur_tint);
    }
    let wb_diff = (b - r) / (r + b + 1e-4);
    let delta_temp = wb_diff * 85.0;
    let gm_diff = (g - 0.5 * (r + b)) / (r + g + b + 1e-4);
    let delta_tint = gm_diff * 120.0;
    (
        (cur_temp + delta_temp).clamp(-100.0, 100.0),
        (cur_tint + delta_tint).clamp(-100.0, 100.0),
    )
}

/// Converts RGB `[0.0..=1.0]` to smooth raised-cosine weights across the 8 studio HSL bands:
/// `[Red 0 deg, Orange 30 deg, Yellow 60 deg, Green 120 deg, Aqua 180 deg, Blue 240 deg, Purple 275 deg, Magenta 315 deg]`.
pub fn hsl_band_weights_from_rgb(rgb: [f32; 3]) -> [f32; 8] {
    if !rgb[0].is_finite() || !rgb[1].is_finite() || !rgb[2].is_finite() {
        return [0.0; 8];
    }
    let r = rgb[0].clamp(0.0, 1.0);
    let g = rgb[1].clamp(0.0, 1.0);
    let b = rgb[2].clamp(0.0, 1.0);
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let delta = max_c - min_c;
    let sat = if max_c > 1e-6 { delta / max_c } else { 0.0 };
    if sat < 0.04 || delta < 1e-6 {
        return [0.0; 8];
    }

    let hue = if (max_c - r).abs() < 1e-6 {
        60.0 * ((g - b) / delta).rem_euclid(6.0)
    } else if (max_c - g).abs() < 1e-6 {
        60.0 * (((b - r) / delta) + 2.0)
    } else {
        60.0 * (((r - g) / delta) + 4.0)
    }
    .rem_euclid(360.0);

    const CENTERS: [f32; 8] = [0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 275.0, 315.0];
    let mut weights = [0.0f32; 8];
    let sat_scale = ((sat - 0.04) / 0.12).clamp(0.0, 1.0);

    for i in 0..8 {
        let next = (i + 1) % 8;
        let start = CENTERS[i];
        let end = if next == 0 { 360.0 } else { CENTERS[next] };
        if hue >= start && hue <= end {
            let t = ((hue - start) / (end - start)).clamp(0.0, 1.0);
            let w_i = 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
            let w_next = 0.5 * (1.0 - (std::f32::consts::PI * t).cos());
            weights[i] = w_i * sat_scale;
            weights[next] = w_next * sat_scale;
            break;
        }
    }
    weights
}

/// Applies a Targeted Adjustment Tool delta across weighted HSL bands (`-100..=100`).
pub fn apply_tat_hsl(
    hsl: &mut rawr_core::HslSettings,
    target: TatTarget,
    weights: [f32; 8],
    delta: f32,
) -> bool {
    if !delta.is_finite() || delta.abs() < 1e-6 {
        return false;
    }
    let bands = match target {
        TatTarget::HslHue => &mut hsl.hue,
        TatTarget::HslSaturation => &mut hsl.saturation,
        TatTarget::HslLuminance => &mut hsl.luminance,
        TatTarget::ToneCurve => return false,
    };
    let mut changed = false;
    for (band, &w) in bands.iter_mut().zip(weights.iter()) {
        if w > 1e-5 {
            let next = (*band + delta * w).clamp(-100.0, 100.0);
            if (next - *band).abs() > 1e-6 {
                *band = next;
                changed = true;
            }
        }
    }
    changed
}

/// Smoothly distributes a Targeted Adjustment Tool delta across the 4 parametric tone curve zones.
pub fn apply_tat_tone_curve(
    curve: &mut rawr_core::ToneCurveSettings,
    luma: f32,
    delta: f32,
) -> bool {
    if !luma.is_finite() || !delta.is_finite() || delta.abs() < 1e-6 {
        return false;
    }
    let l = luma.clamp(0.0, 1.0);
    const CENTERS: [f32; 4] = [0.12, 0.35, 0.65, 0.88];
    const SIGMA: f32 = 0.15;
    let mut weights = [0.0f32; 4];
    let mut sum = 0.0f32;
    for (w, &c) in weights.iter_mut().zip(CENTERS.iter()) {
        let z = (l - c) / SIGMA;
        let v = (-0.5 * z * z).exp();
        *w = v;
        sum += v;
    }
    if sum <= 1e-6 {
        return false;
    }
    for w in &mut weights {
        *w /= sum;
    }
    let fields = [
        &mut curve.parametric_shadows,
        &mut curve.parametric_darks,
        &mut curve.parametric_lights,
        &mut curve.parametric_highlights,
    ];
    let mut changed = false;
    for (field, w) in fields.into_iter().zip(weights) {
        if w > 1e-3 {
            let next = (*field + delta * w).clamp(-100.0, 100.0);
            if (next - *field).abs() > 1e-6 {
                *field = next;
                changed = true;
            }
        }
    }
    changed
}

fn crop_hit(rect: Rect, p: Pos2) -> Option<[i8; 2]> {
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

fn resize_crop(crop: &mut [f32; 4], edges: [i8; 2], uv: [f32; 2]) {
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

fn hit_spot(recipe: &EditRecipe, image: ImageRect, pos: Pos2) -> Option<Gesture> {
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

fn mask_index(tool: Tool) -> Option<usize> {
    match tool {
        Tool::MaskLinear(i) | Tool::MaskRadial(i) | Tool::MaskBrush { mask_idx: i, .. } => Some(i),
        _ => None,
    }
}

fn draw_mask(
    recipe: &mut EditRecipe,
    tool: Tool,
    sub: usize,
    anchor: [f32; 2],
    uv: [f32; 2],
    image: ImageRect,
    first: bool,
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
        (
            Tool::MaskBrush {
                radius,
                feather,
                flow,
                ..
            },
            SubMask::Brush { dabs, .. },
        ) => {
            if dabs.len() >= MAX_BRUSH_DABS {
                return false;
            }
            let dab = |pos| BrushDab {
                pos,
                radius,
                feather,
                flow,
            };
            if first || dabs.is_empty() {
                dabs.push(dab(anchor));
            }
            if dabs.len() >= MAX_BRUSH_DABS {
                return first;
            }
            if let Some(last) = dabs.last() {
                let start = image.point(last.pos);
                let delta = image.point(uv) - start;
                let spacing = (radius * image.0.height() * 0.32).max(0.5);
                let count = (delta.length() / spacing).floor() as usize;
                if count == 0 {
                    return first;
                }
                let step = delta.normalized() * spacing;
                for i in 1..=count {
                    if dabs.len() >= MAX_BRUSH_DABS {
                        break;
                    }
                    dabs.push(dab(image.uv(start + step * i as f32)));
                }
            }
        }
        _ => return false,
    }
    true
}

fn draw_dashed_segment(p: &Painter, a: Pos2, b: Pos2, dash: f32, gap: f32, stroke: Stroke) {
    let delta = b - a;
    let total = delta.length();
    if total < 1e-3 {
        return;
    }
    let dir = delta / total;
    let mut dist = 0.0;
    while dist < total {
        let seg_end = (dist + dash).min(total);
        p.line_segment([a + dir * dist, a + dir * seg_end], stroke);
        dist += dash + gap;
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_tool(
    p: &Painter,
    image: ImageRect,
    tool: Tool,
    crop_guide: CropGuideOverlay,
    recipe: &EditRecipe,
    sub: usize,
    pointer: Option<Pos2>,
    gesture: Option<Gesture>,
    remove_strokes: &[[f32; 3]],
    object_prompt: ObjectPromptOverlay<'_>,
) {
    let bright = Stroke::new(1.4, Color32::WHITE);
    let dark = Stroke::new(3., Color32::from_black_alpha(150));
    let handle = |pos| {
        p.circle(pos, 4., Color32::WHITE, Stroke::new(1.5, theme::BG_CANVAS));
    };
    let circle = |pos, r| {
        p.circle_stroke(pos, r, dark);
        p.circle_stroke(pos, r, bright);
    };
    let component = mask_index(tool)
        .and_then(|i| recipe.masks.get(i))
        .and_then(|m| m.sub_masks.get(sub));
    match (tool, component) {
        (Tool::Crop, _) => {
            let crop = image.crop(recipe.geometry.crop_rect);
            let full = image.0;
            for rect in [
                Rect::from_min_max(full.min, pos2(full.right(), crop.top())),
                Rect::from_min_max(pos2(full.left(), crop.bottom()), full.max),
                Rect::from_min_max(pos2(full.left(), crop.top()), crop.left_bottom()),
                Rect::from_min_max(crop.right_top(), pos2(full.right(), crop.bottom())),
            ] {
                p.rect_filled(rect, 0, Color32::from_black_alpha(165));
            }
            for stroke in [dark, bright] {
                p.rect_stroke(crop, 0, stroke, StrokeKind::Middle);
            }
            let guide = Stroke::new(1., Color32::from_white_alpha(155));
            let sub_guide = Stroke::new(0.9, Color32::from_white_alpha(120));
            match crop_guide {
                CropGuideOverlay::RuleOfThirds => {
                    for t in [1. / 3., 2. / 3.] {
                        p.vline(crop.left() + crop.width() * t, crop.y_range(), guide);
                        p.hline(crop.x_range(), crop.top() + crop.height() * t, guide);
                    }
                }
                CropGuideOverlay::GoldenRatio => {
                    for t in [0.381_966, 0.618_034] {
                        p.vline(crop.left() + crop.width() * t, crop.y_range(), guide);
                        p.hline(crop.x_range(), crop.top() + crop.height() * t, guide);
                    }
                }
                CropGuideOverlay::Diagonals => {
                    let a = crop.left_top();
                    let b = crop.right_bottom();
                    p.line_segment([a, b], guide);
                    p.line_segment([crop.left_bottom(), crop.right_top()], guide);
                    let w = crop.width();
                    let h = crop.height();
                    let denom = w * w + h * h;
                    if denom > 1e-4 {
                        let diag = b - a;
                        let t1 = (w * w) / denom;
                        let t2 = (h * h) / denom;
                        p.line_segment([crop.right_top(), a + diag * t1], sub_guide);
                        p.line_segment([crop.left_bottom(), a + diag * t2], sub_guide);
                    }
                }
                CropGuideOverlay::Grid => {
                    for i in 1..6 {
                        let t = i as f32 / 6.0;
                        p.vline(crop.left() + crop.width() * t, crop.y_range(), sub_guide);
                        p.hline(crop.x_range(), crop.top() + crop.height() * t, sub_guide);
                    }
                }
                CropGuideOverlay::Off => (),
            }
            for pos in [
                crop.left_top(),
                crop.right_top(),
                crop.left_bottom(),
                crop.right_bottom(),
                crop.left_center(),
                crop.right_center(),
                crop.center_top(),
                crop.center_bottom(),
            ] {
                handle(pos);
            }
        }
        (Tool::TargetedAdjustment(_), _) => {
            if let Some(Gesture::Targeted { start_uv, .. }) = gesture {
                let c = image.point(start_uv);
                circle(c, 7.);
                handle(c);
            }
        }
        (Tool::GuidedUpright, _) => {
            let cyan = Stroke::new(2.0, Color32::from_rgb(34, 211, 238));
            for guide in &recipe.geometry.upright_guides {
                let a = image.point(guide.start);
                let b = image.point(guide.end);
                p.line_segment([a, b], dark);
                p.line_segment([a, b], cyan);
                handle(a);
                handle(b);
            }
            if let Some(Gesture::UprightGuide { start, current }) = gesture {
                let a = image.point(start);
                let b = image.point(current);
                p.line_segment([a, b], dark);
                p.line_segment([a, b], cyan);
                handle(a);
                handle(b);
            }
        }
        (Tool::RedEye { radius }, _) => {
            let ruby = Stroke::new(1.6, Color32::from_rgb(244, 63, 94));
            for patch in &recipe.red_eyes {
                let c = image.point(patch.center);
                let r = (patch.radius * image.0.height()).max(4.0);
                p.circle_stroke(c, r, dark);
                p.circle_stroke(c, r, ruby);
                p.circle_filled(c, 2.0, Color32::from_rgb(244, 63, 94));
            }
            if let Some(pos) = pointer.filter(|pt| image.0.contains(*pt)) {
                let r = (radius * image.0.height()).max(4.0);
                circle(pos, r);
            }
        }
        (Tool::AiObjectBox | Tool::AiObjectBrush | Tool::AiObjectPoints, _) => {
            let indigo = Stroke::new(2.0, Color32::from_rgb(129, 140, 248));
            let draw_dashed_box = |rect: Rect, fill_alpha: u8, show_handles: bool| {
                p.rect_filled(
                    rect,
                    0,
                    Color32::from_rgba_unmultiplied(99, 102, 241, fill_alpha),
                );
                let edges = [
                    (rect.left_top(), rect.right_top()),
                    (rect.right_top(), rect.right_bottom()),
                    (rect.right_bottom(), rect.left_bottom()),
                    (rect.left_bottom(), rect.left_top()),
                ];
                for (a, b) in edges {
                    draw_dashed_segment(p, a, b, 8.0, 5.0, dark);
                    draw_dashed_segment(p, a, b, 8.0, 5.0, indigo);
                }
                if show_handles {
                    for corner in [
                        rect.left_top(),
                        rect.right_top(),
                        rect.left_bottom(),
                        rect.right_bottom(),
                    ] {
                        handle(corner);
                    }
                }
            };

            if let Some(Gesture::ObjectBox { start, current }) = gesture {
                let rect = Rect::from_two_pos(image.point(start), image.point(current));
                draw_dashed_box(rect, 36, true);
            } else if let Some(box_uv) = object_prompt.box_uv {
                let rect = Rect::from_two_pos(
                    image.point([box_uv[0], box_uv[1]]),
                    image.point([box_uv[2], box_uv[3]]),
                );
                if rect.width() > 2.0 && rect.height() > 2.0 {
                    draw_dashed_box(rect, 18, false);
                }
            }

            let guide_glow = Stroke::new(6.0, Color32::from_rgba_unmultiplied(56, 189, 248, 86));
            let guide_core = Stroke::new(2.0, Color32::from_rgba_unmultiplied(129, 140, 248, 210));
            for stroke in object_prompt.strokes {
                if stroke.len() >= 2 {
                    let pts: Vec<Pos2> = stroke.iter().map(|&uv| image.point(uv)).collect();
                    p.add(Shape::line(pts.clone(), guide_glow));
                    p.add(Shape::line(pts, guide_core));
                }
            }
            if object_prompt.active_stroke.len() >= 2 {
                let live_glow =
                    Stroke::new(9.0, Color32::from_rgba_unmultiplied(56, 189, 248, 138));
                let live_core =
                    Stroke::new(2.5, Color32::from_rgba_unmultiplied(224, 242, 254, 235));
                let pts: Vec<Pos2> = object_prompt
                    .active_stroke
                    .iter()
                    .map(|&uv| image.point(uv))
                    .collect();
                p.add(Shape::line(pts.clone(), live_glow));
                p.add(Shape::line(pts, live_core));
            }

            for pt in object_prompt.points {
                let c = image.point(pt.uv);
                let radius = 7.5;
                let fill = if pt.positive {
                    Color32::from_rgb(16, 185, 129)
                } else {
                    Color32::from_rgb(225, 29, 72)
                };
                p.circle_stroke(
                    c,
                    radius + 1.2,
                    Stroke::new(2.6, Color32::from_black_alpha(200)),
                );
                p.circle_filled(c, radius, fill);
                p.circle_stroke(c, radius, Stroke::new(1.4, Color32::WHITE));
                let glyph = Stroke::new(1.8, Color32::WHITE);
                let arm = 3.5;
                p.line_segment([pos2(c.x - arm, c.y), pos2(c.x + arm, c.y)], glyph);
                if pt.positive {
                    p.line_segment([pos2(c.x, c.y - arm), pos2(c.x, c.y + arm)], glyph);
                }
            }

            if tool == Tool::AiObjectBrush
                && let Some(pos) = pointer.filter(|pt| image.0.contains(*pt))
            {
                circle(pos, 10.0);
            }
        }
        (Tool::AiObjectRemoveBrush { radius }, _) => {
            let ruby_fill = Color32::from_rgba_unmultiplied(244, 63, 94, 96);
            for &[u, v, rad] in remove_strokes {
                let r = (rad * image.0.height()).max(2.0);
                p.circle_filled(image.point([u, v]), r, ruby_fill);
            }
            if let Some(pos) = pointer.filter(|pt| image.0.contains(*pt)) {
                let r = (radius * image.0.height()).max(3.0);
                circle(pos, r);
            }
        }
        (Tool::MaskLinear(_), Some(SubMask::LinearGradient { start, end, .. })) => {
            let a = image.point(*start);
            let b = image.point(*end);
            for stroke in [dark, bright] {
                p.line_segment([a, b], stroke);
            }
            handle(a);
            handle(b);
        }
        (
            Tool::MaskRadial(_),
            Some(SubMask::RadialGradient {
                center,
                radius,
                angle_rad,
                ..
            }),
        ) => {
            let c = image.point(*center);
            let r = image.0.size() * Vec2::from(*radius);
            let rotation = egui::emath::Rot2::from_angle(*angle_rad);
            let points: Vec<_> = (0..96)
                .map(|i| c + rotation * (Vec2::angled(std::f32::consts::TAU * i as f32 / 96.) * r))
                .collect();
            p.add(Shape::closed_line(points.clone(), dark));
            p.add(Shape::closed_line(points, bright));
            handle(c);
        }
        (
            Tool::MaskBrush {
                radius, feather, ..
            },
            _,
        ) => {
            if let Some(pos) = pointer.filter(|p| image.0.contains(*p)) {
                let r = radius * image.0.height();
                circle(pos, r);
                circle(pos, (r * (1. - feather)).max(1.));
            }
        }
        (Tool::SpotHeal { .. }, _) => {
            for spot in &recipe.spots {
                let a = image.point(spot.target);
                let b = image.point(spot.source);
                let r = spot.radius * image.0.height();
                for stroke in [dark, bright] {
                    p.line_segment([a, b], stroke);
                }
                circle(a, r);
                circle(b, r);
                handle(b);
            }
        }
        _ => (),
    }
}

fn paint_photo_info(painter: &Painter, rect: Rect, meta: &PhotoMetadata) {
    let shutter = meta
        .shutter_speed
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let exposure = match (shutter, meta.aperture) {
        (Some(shutter), Some(aperture)) => {
            tr_format!("{0} at f / {1}", shutter, format_args!("{:.1}", aperture))
        }
        (Some(shutter), None) => shutter.to_owned(),
        (None, Some(aperture)) => format!("f / {aperture:.1}"),
        (None, None) => meta.display_name.clone(),
    };
    let details = match (meta.iso, meta.focal_length_mm) {
        (Some(iso), Some(fl)) => format!("ISO {iso}   {fl:.0} mm"),
        (Some(iso), None) => format!("ISO {iso}"),
        (None, Some(fl)) => format!("{fl:.0} mm"),
        (None, None) => String::new(),
    };
    let dimensions = format!("{} x {}", meta.width, meta.height);
    let mut pos = rect.left_top() + vec2(14.0, 12.0);
    for (line, size, gray) in [
        (exposure, 17.0, 242),
        (details, 12.5, 226),
        (dimensions, 12.5, 214),
    ] {
        if line.is_empty() {
            continue;
        }
        let mut job = egui::text::LayoutJob::simple_singleline(
            line,
            FontId::proportional(size),
            Color32::PLACEHOLDER,
        );
        job.wrap = egui::text::TextWrapping::truncate_at_width((rect.width() - 28.0).max(0.0));
        let galley = painter.layout_job(job);
        let height = galley.size().y;
        painter.galley(
            pos + vec2(1.0, 1.0),
            galley.clone(),
            Color32::from_black_alpha(190),
        );
        painter.galley(pos, galley, Color32::from_gray(gray));
        pos.y += height + 2.0;
    }
}

fn badge(p: &Painter, anchor: Pos2, align: Align2, text: &str) {
    paint_pill_badge(p, anchor, align, text, Color32::TRANSPARENT);
}

pub fn paint_pill_badge(p: &Painter, anchor: Pos2, align: Align2, text: &str, border: Color32) {
    let galley = p.layout(
        text.into(),
        FontId::proportional(11.5),
        Color32::WHITE,
        (p.clip_rect().width() - 48.).max(40.),
    );
    let rect = align.anchor_size(anchor, galley.size() + vec2(18., 10.));
    p.rect_filled(rect, 6, Color32::from_black_alpha(190));
    if border != Color32::TRANSPARENT {
        p.rect_stroke(rect, 6, Stroke::new(1.0, border), StrokeKind::Inside);
    }
    p.galley(rect.min + vec2(9., 5.), galley, Color32::WHITE);
}

#[cfg(test)]
mod tests {
    use super::*;
    use rawr_core::{LocalMask, MaskCombineOp};

    #[test]
    fn photo_info_draws_paired_shadows_and_falls_back_to_filename() {
        let ctx = egui::Context::default();
        let rect = Rect::from_min_size(pos2(40., 50.), vec2(280., 200.));
        let render = |meta: &PhotoMetadata| {
            let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
                paint_photo_info(ui.painter(), rect, meta)
            });
            output.textures_delta.clear();
            output
                .shapes
                .into_iter()
                .filter_map(|s| match s.shape {
                    Shape::Text(t) => Some(t),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        let mut meta = PhotoMetadata {
            display_name: "studio.raw".into(),
            width: 6816,
            height: 4549,
            shutter_speed: Some("1/125".into()),
            aperture: Some(2.8),
            iso: Some(6400),
            focal_length_mm: Some(50.),
            ..Default::default()
        };
        let lines = render(&meta);
        assert_eq!(lines.len(), 6);
        assert_eq!(lines[1].pos, rect.left_top() + vec2(14., 12.));
        for ([shadow, text], (label, gray)) in lines.as_chunks::<2>().0.iter().zip([
            ("1/125 at f / 2.8", 242),
            ("ISO 6400   50 mm", 226),
            ("6816 x 4549", 214),
        ]) {
            assert_eq!(shadow.pos, text.pos + vec2(1., 1.));
            assert_eq!(shadow.fallback_color, Color32::from_black_alpha(190));
            assert_eq!(text.fallback_color, Color32::from_gray(gray));
            assert_eq!(text.galley.text(), label);
        }
        meta.shutter_speed = None;
        meta.aperture = None;
        meta.iso = None;
        meta.focal_length_mm = None;
        meta.display_name = "studio.raw".repeat(60);
        let lines = render(&meta);
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[1].galley.text(), meta.display_name);
        assert!(lines[1].galley.elided);
        assert!(lines[1].galley.size().x <= rect.width() - 28.0);
    }

    #[test]
    fn pan_and_clip_match_viewport_at_fractional_dpi() {
        let canvas = Rect::from_min_size(pos2(30., 54.), vec2(850., 600.));
        let image = ImageRect::new(canvas, vec2(-125., 25.), vec2(3000., 2000.), 0.5, 1.25);
        assert_eq!(image.0.center(), canvas.center() + vec2(-100., 20.));
        assert_eq!(image.0.size(), vec2(1200., 800.));
        assert_eq!(image.uv(image.point([0.75, 0.25])), [0.75, 0.25]);
        assert_eq!(image.uv(pos2(-999., 9999.)), [0., 1.]);
        let mut crop = [0.1, 0.2, 0.9, 0.8];
        let rect = image.crop(crop);
        let corner = crop_hit(rect, rect.left_top()).unwrap();
        resize_crop(&mut crop, corner, [0.3, 0.4]);
        assert_eq!(crop, [0.3, 0.4, 0.9, 0.8]);
        resize_crop(&mut crop, [1, 0], [0., 0.]);
        assert!(crop[2] > crop[0]);
        assert_eq!(crop[3], 0.8);
    }

    #[test]
    fn fast_brush_moves_fill_gaps_without_joining_separate_strokes() {
        let mut recipe = EditRecipe::default();
        let brush = SubMask::Brush {
            dabs: vec![],
            auto_mask: false,
            op: MaskCombineOp::Add,
        };
        recipe.masks.push(LocalMask {
            sub_masks: vec![brush.clone(), brush.clone()],
            ..Default::default()
        });
        let image = ImageRect(Rect::from_min_size(Pos2::ZERO, vec2(800., 400.)));
        let tool = Tool::MaskBrush {
            mask_idx: 0,
            radius: 0.03,
            feather: 0.5,
            flow: 0.8,
        };
        assert!(draw_mask(
            &mut recipe,
            tool,
            1,
            [0.1, 0.5],
            [0.8, 0.5],
            image,
            true
        ));
        assert!(draw_mask(
            &mut recipe,
            tool,
            1,
            [0.2, 0.1],
            [0.2, 0.1],
            image,
            true
        ));
        let parts = &recipe.masks[0].sub_masks;
        assert_eq!(parts[0], brush);
        let SubMask::Brush { dabs, .. } = &parts[1] else {
            unreachable!()
        };
        assert!(dabs.len() > 100 && dabs.len() < 160);
        assert_eq!(dabs.last().unwrap().pos, [0.2, 0.1]);
        assert!(dabs[..dabs.len() - 1].iter().all(|d| d.pos[1] == 0.5));
    }

    #[test]
    fn canvas_drags_commit_once_and_spot_handles_move_independently() {
        use egui::{Context, Event, Modifiers, RawInput};
        let ctx = Context::default();
        let meta = rawr_decode::generate_synthetic_bayer_raw(96, 64).metadata;
        let mut recipe = EditRecipe::default();
        let mut canvas = Canvas {
            tool: Tool::Crop,
            ..Default::default()
        };
        let mut frame = |tool: Tool, events: Vec<Event>| {
            canvas.tool = tool;
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800., 600.))),
                events,
                ..Default::default()
            };
            let mut edit = SliderResult::default();
            ctx.run_ui(input, |ui| {
                edit = canvas.show(ui, (96, 64), &meta, &mut recipe, 0);
            })
            .textures_delta
            .clear();
            (edit, recipe.clone())
        };
        let button = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        frame(Tool::Crop, vec![]);
        let start = pos2(34., 56.);
        let end = pos2(180., 155.);
        frame(
            Tool::Crop,
            vec![Event::PointerMoved(start), button(start, true)],
        );
        let (drag, _) = frame(Tool::Crop, vec![Event::PointerMoved(end)]);
        assert!(drag.changed && !drag.committed);
        let (release, result) = frame(Tool::Crop, vec![button(end, false)]);
        assert!(release.committed);
        assert!(result.geometry.crop_rect[0] > 0.19 && result.geometry.crop_rect[1] > 0.19);
        let heal = Tool::SpotHeal {
            is_heal: true,
            radius: 0.03,
            feather: 0.5,
        };
        let target = pos2(350., 280.);
        frame(
            heal,
            vec![Event::PointerMoved(target), button(target, true)],
        );
        let (edit, original) = frame(heal, vec![button(target, false)]);
        assert!(edit.committed);
        assert_eq!(original.spots.len(), 1);
        let src = target + vec2(0., 2.7 * 0.03 * 488.);
        frame(heal, vec![Event::PointerMoved(src), button(src, true)]);
        frame(heal, vec![Event::PointerMoved(end)]);
        let (edit, result) = frame(heal, vec![button(end, false)]);
        assert!(edit.committed);
        assert_eq!(result.spots.len(), 1);
        assert_eq!(result.spots[0].target, original.spots[0].target);
        assert_ne!(result.spots[0].source, original.spots[0].source);
    }

    #[test]
    fn navigator_zoom_pan_and_compare_helpers() {
        use crate::develop_left_panel::NavigatorZoom;
        let mut canvas = Canvas {
            last_canvas_size: vec2(800.0, 600.0),
            last_image_size: vec2(3200.0, 2400.0),
            ..Default::default()
        };

        // Fit mode reports 1.0 zoom ratio and zero pan
        assert!((canvas.effective_zoom_ratio() - 1.0).abs() < 1e-4);
        assert_eq!(canvas.pan_normalized(), Vec2::ZERO);

        // 1:1 on a 3200x2400 image inside 800x600 canvas => 4.0x ratio
        canvas.set_navigator_zoom(NavigatorZoom::OneToOne);
        assert!((canvas.effective_zoom_ratio() - 4.0).abs() < 1e-3);

        // Pan to normalized UV roundtrips cleanly
        canvas.pan_to_normalized(vec2(0.25, 0.75));
        let norm = canvas.pan_normalized();
        assert!((norm.x - (-0.25)).abs() < 1e-4);
        assert!((norm.y - 0.25).abs() < 1e-4);

        // 2:1 doubles ratio and resets pan
        canvas.set_navigator_zoom(NavigatorZoom::TwoToOne);
        assert!((canvas.effective_zoom_ratio() - 8.0).abs() < 1e-3);
        assert_eq!(canvas.pan_normalized(), Vec2::ZERO);

        // Back to Fit
        canvas.set_navigator_zoom(NavigatorZoom::Fit);
        assert!((canvas.effective_zoom_ratio() - 1.0).abs() < 1e-4);

        // Compare toggles
        assert_eq!(canvas.compare, CompareMode::After);
        canvas.toggle_before_after();
        assert_eq!(canvas.compare, CompareMode::Before);
        canvas.toggle_before_after();
        assert_eq!(canvas.compare, CompareMode::After);
        canvas.toggle_split();
        assert_eq!(canvas.compare, CompareMode::Split);
        canvas.toggle_split();
        assert_eq!(canvas.compare, CompareMode::After);
    }

    #[test]
    fn crop_guide_overlay_cycles_and_survives_canvas_reset() {
        let mut g = CropGuideOverlay::default();
        assert_eq!(g, CropGuideOverlay::RuleOfThirds);
        assert_eq!(g.label(), "Rule of Thirds");
        g = g.next();
        assert_eq!(g, CropGuideOverlay::GoldenRatio);
        assert_eq!(g.label(), "Golden Ratio");
        g = g.next();
        assert_eq!(g, CropGuideOverlay::Diagonals);
        assert_eq!(g.label(), "Diagonals");
        g = g.next();
        assert_eq!(g, CropGuideOverlay::Grid);
        assert_eq!(g.label(), "Grid");
        g = g.next();
        assert_eq!(g, CropGuideOverlay::Off);
        assert_eq!(g.label(), "Off");
        g = g.next();
        assert_eq!(g, CropGuideOverlay::RuleOfThirds);

        let mut canvas = Canvas {
            crop_guide: CropGuideOverlay::GoldenRatio,
            tool: Tool::Crop,
            ..Default::default()
        };
        canvas.reset();
        assert_eq!(canvas.crop_guide, CropGuideOverlay::GoldenRatio);
        assert_eq!(canvas.tool, Tool::PanZoom);
        assert!(canvas.take_action().is_none());
    }

    #[test]
    fn compute_wb_from_neutral_rgb_neutralizes_casts_and_guards_dark_pixels() {
        // Blue cast warms temperature up
        let (temp_blue, _) = compute_wb_from_neutral_rgb([0.3, 0.4, 0.7], 0.0, 0.0);
        assert!(
            temp_blue > 20.0,
            "blue cast should warm up, got {temp_blue}"
        );

        // Yellow/warm cast cools temperature down
        let (temp_warm, _) = compute_wb_from_neutral_rgb([0.75, 0.65, 0.3], 0.0, 0.0);
        assert!(
            temp_warm < -20.0,
            "yellow cast should cool down, got {temp_warm}"
        );

        // Green cast pushes tint toward magenta (+)
        let (_, tint_green) = compute_wb_from_neutral_rgb([0.4, 0.7, 0.4], 0.0, 0.0);
        assert!(
            tint_green > 10.0,
            "green cast should push tint magenta (+), got {tint_green}"
        );

        // Neutral gray leaves current temp and tint unchanged
        let (t_eq, g_eq) = compute_wb_from_neutral_rgb([0.5, 0.5, 0.5], 12.5, -7.5);
        assert!((t_eq - 12.5).abs() < 1e-4);
        assert!((g_eq - (-7.5)).abs() < 1e-4);

        // Near-black pixels leave values unchanged
        let (t_blk, g_blk) = compute_wb_from_neutral_rgb([0.0, 0.0, 0.0], 15.0, 5.0);
        assert_eq!((t_blk, g_blk), (15.0, 5.0));

        // Clamps strictly to [-100, 100]
        let (t_hi, _) = compute_wb_from_neutral_rgb([0.0, 0.0, 1.0], 95.0, 0.0);
        assert_eq!(t_hi, 100.0);
        let (t_lo, _) = compute_wb_from_neutral_rgb([1.0, 0.0, 0.0], -95.0, 0.0);
        assert_eq!(t_lo, -100.0);
    }

    #[test]
    fn hsl_band_weights_from_rgb_maps_primaries_and_rejects_gray() {
        // Pure red hits band 0
        let red = hsl_band_weights_from_rgb([1.0, 0.0, 0.0]);
        assert!((red[0] - 1.0).abs() < 1e-4, "red weights: {red:?}");
        assert!(red[1..].iter().all(|&w| w.abs() < 1e-4));

        // Pure blue hits band 5
        let blue = hsl_band_weights_from_rgb([0.0, 0.0, 1.0]);
        assert!((blue[5] - 1.0).abs() < 1e-4, "blue weights: {blue:?}");
        assert!(
            blue.iter()
                .enumerate()
                .all(|(i, &w)| i == 5 || w.abs() < 1e-4)
        );

        // Pure green hits band 3
        let green = hsl_band_weights_from_rgb([0.0, 1.0, 0.0]);
        assert!((green[3] - 1.0).abs() < 1e-4, "green weights: {green:?}");

        // Neutral gray returns all zeros
        assert_eq!(hsl_band_weights_from_rgb([0.5, 0.5, 0.5]), [0.0; 8]);
        assert_eq!(hsl_band_weights_from_rgb([0.51, 0.50, 0.50]), [0.0; 8]);

        // Intermediate hue (orange-yellow ~45 deg) splits smoothly across bands 1 & 2 and sums <= 1.0
        let mid = hsl_band_weights_from_rgb([1.0, 0.75, 0.0]);
        let sum: f32 = mid.iter().sum();
        assert!(sum <= 1.0001 && sum > 0.99);
        assert!(mid[1] > 0.3 && mid[2] > 0.3);
    }

    #[test]
    fn apply_tat_hsl_and_tone_curve_mutate_expected_targets_and_clamp() {
        let mut hsl = rawr_core::HslSettings::default();
        let red_w = hsl_band_weights_from_rgb([1.0, 0.0, 0.0]);

        assert!(apply_tat_hsl(&mut hsl, TatTarget::HslHue, red_w, 25.0));
        assert!((hsl.hue[0] - 25.0).abs() < 1e-4);
        assert_eq!(hsl.saturation[0], 0.0);

        assert!(apply_tat_hsl(
            &mut hsl,
            TatTarget::HslSaturation,
            red_w,
            150.0
        ));
        assert_eq!(hsl.saturation[0], 100.0);

        assert!(apply_tat_hsl(
            &mut hsl,
            TatTarget::HslLuminance,
            red_w,
            -40.0
        ));
        assert!((hsl.luminance[0] - (-40.0)).abs() < 1e-4);

        // ToneCurve target is a no-op for apply_tat_hsl
        assert!(!apply_tat_hsl(&mut hsl, TatTarget::ToneCurve, red_w, 10.0));

        // Tone curve TAT targets matching tonal zones
        let mut curve = rawr_core::ToneCurveSettings::default();
        assert!(apply_tat_tone_curve(&mut curve, 0.10, 30.0));
        assert!(curve.parametric_shadows > curve.parametric_darks);
        assert!(curve.parametric_shadows > 15.0);
        assert_eq!(curve.parametric_highlights, 0.0);

        let mut hi_curve = rawr_core::ToneCurveSettings::default();
        assert!(apply_tat_tone_curve(&mut hi_curve, 0.90, -40.0));
        assert!(hi_curve.parametric_highlights < hi_curve.parametric_lights);
        assert!(hi_curve.parametric_highlights < -20.0);
        assert_eq!(hi_curve.parametric_shadows, 0.0);

        // Clamping at [-100, 100]
        assert!(apply_tat_tone_curve(&mut hi_curve, 0.88, -500.0));
        assert_eq!(hi_curve.parametric_highlights, -100.0);
    }

    #[test]
    fn wb_eyedropper_and_targeted_adjustment_emit_canvas_actions() {
        use egui::{Context, Event, Modifiers, RawInput};
        let ctx = Context::default();
        let meta = rawr_decode::generate_synthetic_bayer_raw(96, 64).metadata;
        let mut recipe = EditRecipe::default();
        let mut canvas = Canvas {
            tool: Tool::WbEyedropper,
            ..Default::default()
        };
        let mut frame = |tool: Tool, events: Vec<Event>| {
            canvas.tool = tool;
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800., 600.))),
                events,
                ..Default::default()
            };
            ctx.run_ui(input, |ui| {
                canvas.show(ui, (96, 64), &meta, &mut recipe, 0);
            })
            .textures_delta
            .clear();
            canvas.take_action()
        };
        let button = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };

        // Initial layout frame
        assert!(frame(Tool::WbEyedropper, vec![]).is_none());

        // Click inside image emits SampleWhiteBalance
        let click_pos = pos2(400., 300.);
        assert!(
            frame(
                Tool::WbEyedropper,
                vec![Event::PointerMoved(click_pos), button(click_pos, true)]
            )
            .is_none()
        );
        let sampled = frame(Tool::WbEyedropper, vec![button(click_pos, false)]);
        match sampled {
            Some(CanvasAction::SampleWhiteBalance { uv }) => {
                assert!((uv[0] - 0.5).abs() < 0.05);
                assert!((uv[1] - 0.5).abs() < 0.05);
            }
            other => panic!("expected SampleWhiteBalance, got {other:?}"),
        }

        // Targeted adjustment vertical drag emits live delta then committed on release
        let tat_tool = Tool::TargetedAdjustment(TatTarget::HslSaturation);
        let start = pos2(400., 320.);
        let up = pos2(400., 280.);
        assert!(
            frame(
                tat_tool,
                vec![Event::PointerMoved(start), button(start, true)]
            )
            .is_none()
        );
        let dragging = frame(tat_tool, vec![Event::PointerMoved(up)]);
        match dragging {
            Some(CanvasAction::TargetedDrag {
                target,
                delta,
                committed,
                ..
            }) => {
                assert_eq!(target, TatTarget::HslSaturation);
                assert!(
                    delta > 15.0,
                    "dragging upward should yield positive delta, got {delta}"
                );
                assert!(!committed);
            }
            other => panic!("expected live TargetedDrag, got {other:?}"),
        }
        let released = frame(tat_tool, vec![button(up, false)]);
        match released {
            Some(CanvasAction::TargetedDrag {
                target, committed, ..
            }) => {
                assert_eq!(target, TatTarget::HslSaturation);
                assert!(committed);
            }
            other => panic!("expected committed TargetedDrag, got {other:?}"),
        }
    }

    #[test]
    fn rgb_to_point_color_swatch_computes_hue_sat_luma() {
        let red = rgb_to_point_color_swatch([1.0, 0.0, 0.0]);
        assert!(red.enabled);
        assert!(red.src_hue_deg.abs() < 1e-3);
        assert!((red.src_sat - 1.0).abs() < 1e-4);
        assert!((red.src_luma - 0.2126).abs() < 1e-3);

        let green = rgb_to_point_color_swatch([0.0, 1.0, 0.0]);
        assert!((green.src_hue_deg - 120.0).abs() < 1e-3);
        assert!((green.src_sat - 1.0).abs() < 1e-4);
        assert!((green.src_luma - 0.7152).abs() < 1e-3);

        let blue = rgb_to_point_color_swatch([0.0, 0.0, 1.0]);
        assert!((blue.src_hue_deg - 240.0).abs() < 1e-3);
        assert!((blue.src_sat - 1.0).abs() < 1e-4);
        assert!((blue.src_luma - 0.0722).abs() < 1e-3);

        let gray = rgb_to_point_color_swatch([0.5, 0.5, 0.5]);
        assert_eq!(gray.src_sat, 0.0);
        assert!((gray.src_luma - 0.5).abs() < 1e-3);

        let nan_guard = rgb_to_point_color_swatch([f32::NAN, 0.5, 0.5]);
        assert_eq!(nan_guard, PointColorSwatch::default());
    }

    #[test]
    fn guided_upright_ai_object_box_and_pickers_emit_actions_headless() {
        use egui::{Context, Event, Modifiers, RawInput};
        let ctx = Context::default();
        let meta = rawr_decode::generate_synthetic_bayer_raw(96, 64).metadata;
        let mut recipe = EditRecipe::default();
        let mut canvas = Canvas::default();

        let mut frame = |tool: Tool, events: Vec<Event>| {
            canvas.tool = tool;
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800., 600.))),
                events,
                ..Default::default()
            };
            let mut edit = SliderResult::default();
            ctx.run_ui(input, |ui| {
                edit = canvas.show(ui, (96, 64), &meta, &mut recipe, 0);
            })
            .textures_delta
            .clear();
            (edit, canvas.take_action(), recipe.clone())
        };
        let button = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };

        // 1. PointColorPicker click emits PickPointColor
        frame(Tool::PointColorPicker, vec![]);
        let p = pos2(400., 300.);
        frame(
            Tool::PointColorPicker,
            vec![Event::PointerMoved(p), button(p, true)],
        );
        let (_, act, _) = frame(Tool::PointColorPicker, vec![button(p, false)]);
        assert!(matches!(act, Some(CanvasAction::PickPointColor { .. })));

        // 2. LensBlurFocusPicker click emits PickLensBlurFocus
        frame(Tool::LensBlurFocusPicker, vec![]);
        frame(
            Tool::LensBlurFocusPicker,
            vec![Event::PointerMoved(p), button(p, true)],
        );
        let (_, act, _) = frame(Tool::LensBlurFocusPicker, vec![button(p, false)]);
        assert!(matches!(act, Some(CanvasAction::PickLensBlurFocus { .. })));

        // 3. GuidedUpright drag adds guide lines (up to 4)
        frame(Tool::GuidedUpright, vec![]);
        let g_start = pos2(260., 180.);
        let g_end = pos2(260., 420.);
        frame(
            Tool::GuidedUpright,
            vec![Event::PointerMoved(g_start), button(g_start, true)],
        );
        frame(Tool::GuidedUpright, vec![Event::PointerMoved(g_end)]);
        let (edit, _, snap) = frame(Tool::GuidedUpright, vec![button(g_end, false)]);
        assert!(edit.changed && edit.committed);
        assert_eq!(snap.geometry.upright_guides.len(), 1);
        assert!(snap.geometry.upright_guides[0].end[1] > snap.geometry.upright_guides[0].start[1]);

        // 4. RedEye click pushes RedEyePatch with pupil_darken 55.0
        let re_tool = Tool::RedEye { radius: 0.02 };
        frame(re_tool, vec![]);
        frame(re_tool, vec![Event::PointerMoved(p), button(p, true)]);
        let (edit, _, snap) = frame(re_tool, vec![button(p, false)]);
        assert!(edit.changed && edit.committed);
        assert_eq!(snap.red_eyes.len(), 1);
        assert!((snap.red_eyes[0].radius - 0.02).abs() < 1e-5);
        assert!((snap.red_eyes[0].pupil_darken - 55.0).abs() < 1e-5);

        // 5. AiObjectBox drag > 0.02 emits RunAiObjectBox
        frame(Tool::AiObjectBox, vec![]);
        let b_start = pos2(250., 200.);
        let b_end = pos2(550., 400.);
        frame(
            Tool::AiObjectBox,
            vec![Event::PointerMoved(b_start), button(b_start, true)],
        );
        frame(Tool::AiObjectBox, vec![Event::PointerMoved(b_end)]);
        let (_, act, _) = frame(Tool::AiObjectBox, vec![button(b_end, false)]);
        match act {
            Some(CanvasAction::RunAiObjectBox { box_uv }) => {
                assert!(box_uv[2] - box_uv[0] > 0.2);
                assert!(box_uv[3] - box_uv[1] > 0.2);
            }
            other => panic!("expected RunAiObjectBox, got {other:?}"),
        }

        // 6. AiObjectRemoveBrush records strokes while dragging
        let rem_tool = Tool::AiObjectRemoveBrush { radius: 0.035 };
        frame(rem_tool, vec![]);
        frame(
            rem_tool,
            vec![Event::PointerMoved(b_start), button(b_start, true)],
        );
        frame(rem_tool, vec![Event::PointerMoved(p)]);
        frame(rem_tool, vec![button(p, false)]);
        drop(frame);
        assert!(!canvas.remove_strokes.is_empty());
    }

    #[test]
    fn ai_object_points_and_brush_emit_prompt_actions_and_undo_clear_headless() {
        use egui::{Context, Event, Modifiers, RawInput};
        let ctx = Context::default();
        let meta = rawr_decode::generate_synthetic_bayer_raw(96, 64).metadata;
        let mut recipe = EditRecipe::default();
        let mut canvas = Canvas::default();

        let mut frame = |tool: Tool, events: Vec<Event>| {
            canvas.tool = tool;
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800., 600.))),
                events,
                ..Default::default()
            };
            ctx.run_ui(input, |ui| {
                let _ = canvas.show(ui, (96, 64), &meta, &mut recipe, 0);
            })
            .textures_delta
            .clear();
            canvas.take_action()
        };
        let btn = |pos, button, pressed, modifiers| Event::PointerButton {
            pos,
            button,
            pressed,
            modifiers,
        };

        // 1. AiObjectPoints left-click adds positive (+) foreground point
        frame(Tool::AiObjectPoints, vec![]);
        let p_pos = pos2(380., 300.);
        frame(
            Tool::AiObjectPoints,
            vec![
                Event::PointerMoved(p_pos),
                btn(p_pos, PointerButton::Primary, true, Modifiers::NONE),
            ],
        );
        let act = frame(
            Tool::AiObjectPoints,
            vec![btn(p_pos, PointerButton::Primary, false, Modifiers::NONE)],
        );
        match act {
            Some(CanvasAction::RunAiObjectPrompt {
                box_uv,
                points,
                brush_strokes,
                refine_active,
            }) => {
                assert!(box_uv.is_none());
                assert_eq!(points.len(), 1);
                assert!(points[0].positive);
                assert!(brush_strokes.is_empty());
                assert!(refine_active);
            }
            other => panic!("expected RunAiObjectPrompt(+), got {other:?}"),
        }

        // 2. AiObjectPoints right-click adds negative (-) background exclusion point
        let p_neg = pos2(460., 320.);
        frame(
            Tool::AiObjectPoints,
            vec![
                Event::PointerMoved(p_neg),
                btn(p_neg, PointerButton::Secondary, true, Modifiers::NONE),
            ],
        );
        let act = frame(
            Tool::AiObjectPoints,
            vec![btn(p_neg, PointerButton::Secondary, false, Modifiers::NONE)],
        );
        match act {
            Some(CanvasAction::RunAiObjectPrompt { points, .. }) => {
                assert_eq!(points.len(), 2);
                assert!(points[0].positive);
                assert!(!points[1].positive);
            }
            other => panic!("expected RunAiObjectPrompt(-), got {other:?}"),
        }

        // 3. AiObjectBrush drag records a freehand stroke and emits RunAiObjectPrompt
        let s0 = pos2(300., 250.);
        let s1 = pos2(420., 280.);
        let s2 = pos2(500., 360.);
        frame(Tool::AiObjectBrush, vec![]);
        frame(
            Tool::AiObjectBrush,
            vec![
                Event::PointerMoved(s0),
                btn(s0, PointerButton::Primary, true, Modifiers::NONE),
            ],
        );
        frame(Tool::AiObjectBrush, vec![Event::PointerMoved(s1)]);
        frame(Tool::AiObjectBrush, vec![Event::PointerMoved(s2)]);
        let act = frame(
            Tool::AiObjectBrush,
            vec![btn(s2, PointerButton::Primary, false, Modifiers::NONE)],
        );
        match act {
            Some(CanvasAction::RunAiObjectPrompt {
                points,
                brush_strokes,
                refine_active,
                ..
            }) => {
                assert_eq!(points.len(), 2);
                assert_eq!(brush_strokes.len(), 1);
                assert!(brush_strokes[0].len() >= 2);
                assert!(refine_active);
            }
            other => panic!("expected RunAiObjectPrompt(brush), got {other:?}"),
        }

        // 4. Summary + undo + clear work cleanly
        drop(frame);
        assert_eq!(canvas.object_prompt_summary(), (false, 2, 1));
        assert!(canvas.undo_last_object_prompt());
        assert_eq!(canvas.object_prompt_summary(), (false, 2, 0));
        assert!(canvas.undo_last_object_prompt());
        assert_eq!(canvas.object_prompt_summary(), (false, 1, 0));
        canvas.clear_object_prompt();
        assert_eq!(canvas.object_prompt_summary(), (false, 0, 0));
        assert!(!canvas.undo_last_object_prompt());
    }

    #[test]
    fn zero_size_image_rect_uv_and_collapsed_viewport_never_produce_nan() {
        for rect in [
            Rect::from_min_size(pos2(10., 20.), Vec2::ZERO),
            Rect::from_min_size(pos2(10., 20.), vec2(0., 300.)),
            Rect::from_min_size(pos2(10., 20.), vec2(300., 0.)),
        ] {
            let img = ImageRect(rect);
            for pt in [pos2(10., 20.), pos2(120., -40.), pos2(f32::NAN, 50.)] {
                let uv = img.uv(pt);
                assert!(
                    uv[0].is_finite() && uv[1].is_finite(),
                    "zero-size uv must be finite, got {uv:?}"
                );
                assert!((0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]));
            }
        }

        // Verify collapsed viewport & zero image dimensions keep zoom/split finite.
        let ctx = egui::Context::default();
        let meta = PhotoMetadata::default();
        let mut recipe = EditRecipe::default();
        let mut canvas = Canvas {
            compare: CompareMode::Split,
            ..Default::default()
        };
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::ZERO)),
            ..Default::default()
        };
        ctx.run_ui(input, |ui| {
            let _ = canvas.show(ui, (0, 0), &meta, &mut recipe, 0);
        })
        .textures_delta
        .clear();
        assert!(canvas.zoom().is_finite() && canvas.zoom() > 0.0);
        assert!(canvas.split().is_finite());
        assert!(canvas.pan().x.is_finite() && canvas.pan().y.is_finite());
    }

    #[test]
    fn brush_dabs_are_capped_at_max_brush_dabs() {
        let mut recipe = EditRecipe::default();
        let prefilled: Vec<BrushDab> = (0..(MAX_BRUSH_DABS - 10))
            .map(|_| BrushDab {
                pos: [0.1, 0.5],
                radius: 0.02,
                feather: 0.5,
                flow: 0.8,
            })
            .collect();
        recipe.masks.push(LocalMask {
            sub_masks: vec![SubMask::Brush {
                dabs: prefilled,
                auto_mask: false,
                op: MaskCombineOp::Add,
            }],
            ..Default::default()
        });
        let image = ImageRect(Rect::from_min_size(Pos2::ZERO, vec2(800., 400.)));
        let tool = Tool::MaskBrush {
            mask_idx: 0,
            radius: 0.02,
            feather: 0.5,
            flow: 0.8,
        };
        // Long stroke that would normally add >100 dabs must stop strictly at MAX_BRUSH_DABS.
        let _ = draw_mask(&mut recipe, tool, 0, [0.1, 0.5], [0.9, 0.5], image, true);
        let SubMask::Brush { dabs, .. } = &recipe.masks[0].sub_masks[0] else {
            unreachable!()
        };
        assert_eq!(dabs.len(), MAX_BRUSH_DABS);

        // Further brush calls once capped must be a no-op returning false.
        let changed = draw_mask(&mut recipe, tool, 0, [0.2, 0.2], [0.8, 0.8], image, true);
        assert!(!changed);
        let SubMask::Brush { dabs, .. } = &recipe.masks[0].sub_masks[0] else {
            unreachable!()
        };
        assert_eq!(dabs.len(), MAX_BRUSH_DABS);
    }
}
