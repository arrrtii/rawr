use super::compressed_bytes;
use super::{
    BlendIfSettings, BlendMode, ComposeAdjustment, LayerEffects, LayerTransform, LiquifyMesh,
    SkyReplacementSpec, SmartFilter,
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Arc;

/// Helper for serde `#[serde(default = "default_true")]` boolean fields.
fn default_true() -> bool {
    true
}

fn default_line_start() -> [f32; 2] {
    [0.15, 0.5]
}

fn default_line_end() -> [f32; 2] {
    [0.85, 0.5]
}

fn default_font_family() -> String {
    "Sans".to_owned()
}

/// Horizontal text alignment for a [`TextLayerSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TextAlign {
    #[default]
    Left,
    Center,
    Right,
}

impl TextAlign {
    /// All 3 text alignments.
    pub const ALL: [Self; 3] = [Self::Left, Self::Center, Self::Right];

    /// Human-readable UI label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Left => "Left",
            Self::Center => "Center",
            Self::Right => "Right",
        }
    }
}

/// Non-destructive vector typography layer descriptor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TextLayerSpec {
    pub text: String,
    pub font_size_px: f32,
    pub color_rgba: [f32; 4],
    pub align: TextAlign,
    pub letter_spacing: f32,
    pub stroke_width_px: f32,
    pub stroke_color_rgba: [f32; 4],
    pub shadow_offset_px: [f32; 2],
    pub shadow_color_rgba: [f32; 4],
    #[serde(default = "default_font_family")]
    pub font_family: String,
    #[serde(default)]
    pub bold: bool,
    #[serde(default)]
    pub italic: bool,
}

impl Default for TextLayerSpec {
    fn default() -> Self {
        Self {
            text: "Text".to_owned(),
            font_size_px: 48.0,
            color_rgba: [1.0, 1.0, 1.0, 1.0],
            align: TextAlign::Left,
            letter_spacing: 0.0,
            stroke_width_px: 0.0,
            stroke_color_rgba: [0.0, 0.0, 0.0, 1.0],
            shadow_offset_px: [0.0, 0.0],
            shadow_color_rgba: [0.0, 0.0, 0.0, 0.5],
            font_family: default_font_family(),
            bold: false,
            italic: false,
        }
    }
}

/// Control anchor for a cubic Bezier [`VectorPath`] in normalized `[0..1]` UV coordinates.
///
/// `in_handle_uv` and `out_handle_uv` are absolute control-point positions in canvas UV space
/// (equal to `pos_uv` for a sharp corner anchor; see [`Self::corner`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct BezierAnchor {
    pub pos_uv: [f32; 2],
    pub in_handle_uv: [f32; 2],
    pub out_handle_uv: [f32; 2],
}

impl BezierAnchor {
    /// Creates a sharp corner anchor whose incoming and outgoing handles coincide with `pos_uv`.
    pub fn corner(pos_uv: [f32; 2]) -> Self {
        Self {
            pos_uv,
            in_handle_uv: pos_uv,
            out_handle_uv: pos_uv,
        }
    }
}

/// Non-destructive cubic Bezier vector path stored in normalized `[0..1]` UV coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct VectorPath {
    pub anchors: Vec<BezierAnchor>,
    pub closed: bool,
}

impl VectorPath {
    /// Flattens this cubic Bezier path into a dense polyline with `steps_per_seg` subdivisions
    /// per cubic segment.
    pub fn sample_polyline(&self, steps_per_seg: usize) -> Vec<[f32; 2]> {
        let n = self.anchors.len();
        if n == 0 {
            return Vec::new();
        }
        if n == 1 {
            return vec![self.anchors[0].pos_uv];
        }

        let steps = steps_per_seg.max(1);
        let seg_count = if self.closed { n } else { n - 1 };
        let mut out = Vec::with_capacity(1 + seg_count * steps);
        out.push(self.anchors[0].pos_uv);

        for i in 0..seg_count {
            let a = self.anchors[i];
            let b = self.anchors[(i + 1) % n];
            let p0 = a.pos_uv;
            let p1 = a.out_handle_uv;
            let p2 = b.in_handle_uv;
            let p3 = b.pos_uv;

            for s in 1..=steps {
                let t = s as f32 / steps as f32;
                let mt = 1.0 - t;
                let mt2 = mt * mt;
                let t2 = t * t;
                let w0 = mt2 * mt;
                let w1 = 3.0 * mt2 * t;
                let w2 = 3.0 * mt * t2;
                let w3 = t2 * t;
                out.push([
                    w0 * p0[0] + w1 * p1[0] + w2 * p2[0] + w3 * p3[0],
                    w0 * p0[1] + w1 * p1[1] + w2 * p2[1] + w3 * p3[1],
                ]);
            }
        }

        out
    }
}

/// Vector primitive geometry for a shape compositor layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VectorShapeKind {
    Rectangle {
        corner_radius_uv: f32,
    },
    Ellipse,
    Line {
        thickness_px: f32,
        #[serde(default = "default_line_start")]
        start_uv: [f32; 2],
        #[serde(default = "default_line_end")]
        end_uv: [f32; 2],
    },
    CustomPath(VectorPath),
}

impl VectorShapeKind {
    /// Human-readable shape primitive label.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Rectangle { .. } => "Rectangle",
            Self::Ellipse => "Ellipse",
            Self::Line { .. } => "Line",
            Self::CustomPath(_) => "Custom Path",
        }
    }
}

/// Raster alpha mask attached to a [`ComposeLayer`], zlib-compressed in `.rawrcomp` sidecars.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ComposeLayerMask {
    /// Stable source in the photo recipe. The pixels remain available if the
    /// source disappears, so detaching never destroys the last saved selection.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub develop_id: Option<String>,
    pub width: u32,
    pub height: u32,
    pub inverted: bool,
    pub feather_px: f32,
    #[serde(with = "compressed_bytes")]
    pub alpha_r8: Arc<Vec<u8>>,
}

impl ComposeLayerMask {
    /// Creates a mask from an existing R8 alpha buffer, wrapping it in copy-on-write `Arc`.
    pub fn new(width: u32, height: u32, alpha_r8: Vec<u8>) -> Self {
        Self {
            develop_id: None,
            width,
            height,
            inverted: false,
            feather_px: 0.0,
            alpha_r8: Arc::new(alpha_r8),
        }
    }

    /// Creates a uniform mask filled with `fill_alpha` (`0` = hidden, `255` = revealed).
    pub fn solid(width: u32, height: u32, fill_alpha: u8) -> Self {
        let len = (width as usize).saturating_mul(height as usize);
        Self::new(width, height, vec![fill_alpha; len])
    }

    /// Returns a mutable reference to the R8 alpha buffer, cloning on write only if shared.
    pub fn alpha_mut(&mut self) -> &mut Vec<u8> {
        self.develop_id = None;
        Arc::make_mut(&mut self.alpha_r8)
    }
}

/// Content source / generator for a [`ComposeLayer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ComposeLayerKind {
    #[default]
    SmartRawBase,
    ImageFile {
        path: PathBuf,
    },
    PixelLayer {
        width: u32,
        height: u32,
        #[serde(with = "compressed_bytes")]
        rgba8: Arc<Vec<u8>>,
    },
    SolidFill {
        color_rgba: [f32; 4],
    },
    GradientFill {
        start_rgba: [f32; 4],
        end_rgba: [f32; 4],
        start_uv: [f32; 2],
        end_uv: [f32; 2],
        radial: bool,
    },
    Adjustment(ComposeAdjustment),
    Text(TextLayerSpec),
    Shape {
        kind: VectorShapeKind,
        fill_rgba: [f32; 4],
        stroke_rgba: [f32; 4],
        stroke_width_px: f32,
    },
    SkyReplacement(SkyReplacementSpec),
    Group {
        #[serde(default = "default_true")]
        pass_through: bool,
        #[serde(default = "default_true")]
        expanded: bool,
    },
}

impl ComposeLayerKind {
    /// Human-readable layer kind label.
    pub fn label(&self) -> &'static str {
        match self {
            Self::SmartRawBase => "RAW Base",
            Self::ImageFile { .. } => "Image Layer",
            Self::PixelLayer { .. } => "Pixel Layer",
            Self::SolidFill { .. } => "Solid Fill",
            Self::GradientFill { .. } => "Gradient Fill",
            Self::Adjustment(adj) => adj.label(),
            Self::Text(_) => "Text Layer",
            Self::Shape { kind, .. } => kind.label(),
            Self::SkyReplacement(_) => "Sky Replacement",
            Self::Group { .. } => "Group",
        }
    }
}

/// Single non-destructive Generative Fill candidate stored inside a [`ComposeLayer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerativeFillVariant {
    pub seed: u64,
    #[serde(with = "compressed_bytes")]
    pub rgba8: Arc<Vec<u8>>,
}

/// Non-destructive AI Generative Fill metadata and switchable candidate variations
/// attached to a Compose [`ComposeLayerKind::PixelLayer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerativeFillLayerData {
    pub prompt: String,
    #[serde(default)]
    pub negative_prompt: String,
    pub engine_label: String,
    pub steps: u32,
    pub guidance_scale: f32,
    pub active_variant: usize,
    pub variants: Vec<GenerativeFillVariant>,
}

/// Single layer entry inside a [`ComposeDocument`] layer stack (bottom-to-top order).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ComposeLayer {
    pub id: String,
    pub name: String,
    pub visible: bool,
    pub locked: bool,
    pub blend_mode: BlendMode,
    pub opacity: f32,
    pub fill_opacity: f32,
    pub clip_to_below: bool,
    pub transform: LayerTransform,
    pub mask: Option<ComposeLayerMask>,
    #[serde(default = "default_true")]
    pub mask_linked: bool,
    pub filters: Vec<SmartFilter>,
    #[serde(default)]
    pub effects: LayerEffects,
    #[serde(default)]
    pub blend_if: BlendIfSettings,
    #[serde(default)]
    pub parent_group_id: Option<String>,
    #[serde(default)]
    pub liquify: Option<LiquifyMesh>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generative_fill: Option<GenerativeFillLayerData>,
    pub kind: ComposeLayerKind,
}

impl Default for ComposeLayer {
    fn default() -> Self {
        Self::smart_raw_base()
    }
}

impl ComposeLayer {
    /// Constructs the default bottom `"RAW Base"` smart layer.
    pub fn smart_raw_base() -> Self {
        Self {
            id: "raw_base".to_owned(),
            name: "RAW Base".to_owned(),
            visible: true,
            locked: false,
            blend_mode: BlendMode::Normal,
            opacity: 1.0,
            fill_opacity: 1.0,
            clip_to_below: false,
            transform: LayerTransform::default(),
            mask: None,
            mask_linked: true,
            filters: Vec::new(),
            effects: LayerEffects::default(),
            blend_if: BlendIfSettings::default(),
            parent_group_id: None,
            liquify: None,
            generative_fill: None,
            kind: ComposeLayerKind::SmartRawBase,
        }
    }

    /// Switches the active Generative Fill variation in O(1) via shared `Arc` swap.
    /// Returns `true` if the active variant changed.
    pub fn select_generative_fill_variant(&mut self, variant_idx: usize) -> bool {
        let Some(gen_fill) = self.generative_fill.as_mut() else {
            return false;
        };
        if variant_idx >= gen_fill.variants.len() || gen_fill.active_variant == variant_idx {
            return false;
        }
        gen_fill.active_variant = variant_idx;
        let next_pixels = Arc::clone(&gen_fill.variants[variant_idx].rgba8);
        if let ComposeLayerKind::PixelLayer { rgba8, .. } = &mut self.kind {
            *rgba8 = next_pixels;
        }
        true
    }
}
