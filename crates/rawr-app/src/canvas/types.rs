use crate::develop_panel::{ActiveCanvasTool as Tool, TatTarget};
use egui::{Pos2, Rect, Vec2};
use rawr_core::ObjectPromptPoint;

pub(super) const MAX_UPRIGHT_GUIDES: usize = 4;
pub(super) const MAX_RED_EYES: usize = 16;
pub(super) const MAX_REMOVE_STROKES: usize = 4096;
pub(super) const MAX_BRUSH_DABS: usize = 16_384;
pub(super) const MAX_OBJECT_PROMPT_POINTS: usize = 64;
pub(super) const MAX_OBJECT_PROMPT_STROKES: usize = 32;
pub(super) const MAX_OBJECT_STROKE_VERTS: usize = 512;

#[derive(Clone, Copy)]
pub(super) struct ImageRect(pub(super) Rect);

impl ImageRect {
    pub(super) fn new(canvas: Rect, pan: Vec2, size: Vec2, zoom: f32, ppp: f32) -> Self {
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

    pub(super) fn uv(self, point: Pos2) -> [f32; 2] {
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

    pub(super) fn point(self, uv: [f32; 2]) -> Pos2 {
        self.0.min + self.0.size() * Vec2::from(uv)
    }

    pub(super) fn crop(self, [l, t, r, b]: [f32; 4]) -> Rect {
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
    PickColorAnchor {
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
pub(super) enum Gesture {
    Pan,
    Split,
    Crop([i8; 2]),
    Draw([f32; 2]),
    DepthPoint {
        mask: usize,
        sub: usize,
    },
    Light {
        index: usize,
        offset: Vec2,
        aim: bool,
    },
    Brush(super::brush::BrushStroke),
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
pub(super) enum ObjectPromptStep {
    Box,
    Point,
    Stroke,
}

pub(super) struct PointerFrame<'a> {
    pub rect: Rect,
    pub image: ImageRect,
    pub ppp: f32,
    pub split_x: f32,
    pub pill: Rect,
    pub on_pill: bool,
    pub pointer: Option<Pos2>,
    pub response: &'a egui::Response,
}

impl PointerFrame<'_> {
    /// Start direct manipulation on press, before egui's drag threshold.
    pub(super) fn primary_pressed(&self, ui: &egui::Ui) -> bool {
        self.response.enabled()
            && (self.response.is_pointer_button_down_on() || self.response.hovered())
            && ui.input(|i| i.pointer.button_pressed(egui::PointerButton::Primary))
            && (!ui.input(|i| i.key_down(egui::Key::Space)) || ui.ctx().egui_wants_keyboard_input())
    }

    pub(super) fn on_photo(&self, pos: Pos2) -> bool {
        self.image.0.contains(pos) && self.rect.contains(pos) && !self.pill.contains(pos)
    }
}

pub(super) fn mask_index(tool: Tool) -> Option<usize> {
    match tool {
        Tool::MaskLinear(i)
        | Tool::MaskRadial(i)
        | Tool::MaskDepth(i)
        | Tool::MatteBackground { mask_idx: i, .. }
        | Tool::RefineEdge { mask_idx: i, .. }
        | Tool::MaskBrush { mask_idx: i, .. } => Some(i),
        _ => None,
    }
}
