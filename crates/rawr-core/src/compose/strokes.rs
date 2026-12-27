use super::ComposeLayerMask;
use serde::{Deserialize, Serialize};

/// Tonal range target for non-destructive Dodge and Burn retouch brushes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ToneRange {
    Shadows,
    #[default]
    Midtones,
    Highlights,
}

impl ToneRange {
    /// All 3 tone ranges in canonical order.
    pub const ALL: [Self; 3] = [Self::Shadows, Self::Midtones, Self::Highlights];

    /// Human-readable UI label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Shadows => "Shadows",
            Self::Midtones => "Midtones",
            Self::Highlights => "Highlights",
        }
    }
}

/// Active pixel retouching brush tool selector for the compositor toolbar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RetouchTool {
    #[default]
    Dodge,
    Burn,
    Sponge,
    CloneStamp,
    HealBrush,
    Paint,
    Erase,
    PatchTransfer,
    BlurBrush,
    SharpenBrush,
    SmudgeBrush,
}

impl RetouchTool {
    /// All 11 retouch tools in canonical toolbar order.
    pub const ALL: [Self; 11] = [
        Self::Dodge,
        Self::Burn,
        Self::Sponge,
        Self::CloneStamp,
        Self::HealBrush,
        Self::Paint,
        Self::Erase,
        Self::PatchTransfer,
        Self::BlurBrush,
        Self::SharpenBrush,
        Self::SmudgeBrush,
    ];

    /// Human-readable UI label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Dodge => "Dodge",
            Self::Burn => "Burn",
            Self::Sponge => "Sponge",
            Self::CloneStamp => "Clone Stamp",
            Self::HealBrush => "Healing Brush",
            Self::Paint => "Paint Brush",
            Self::Erase => "Eraser",
            Self::PatchTransfer => "Patch / Move",
            Self::BlurBrush => "Blur Brush",
            Self::SharpenBrush => "Sharpen Brush",
            Self::SmudgeBrush => "Smudge Brush",
        }
    }
}

/// Operation parameters for a single non-destructive [`RetouchStroke`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetouchStrokeKind {
    Dodge {
        range: ToneRange,
        exposure: f32,
    },
    Burn {
        range: ToneRange,
        exposure: f32,
    },
    Sponge {
        saturate: bool,
        flow: f32,
    },
    CloneStamp {
        source_uv: [f32; 2],
        opacity: f32,
    },
    HealBrush {
        source_uv: [f32; 2],
        opacity: f32,
    },
    Paint {
        color_rgba: [f32; 4],
        opacity: f32,
    },
    Erase {
        opacity: f32,
    },
    PatchTransfer {
        lasso_uv: Vec<[f32; 2]>,
        target_offset_uv: [f32; 2],
        move_mode: bool,
    },
    BlurBrush {
        strength: f32,
    },
    SharpenBrush {
        strength: f32,
    },
    SmudgeBrush {
        strength: f32,
    },
}

impl RetouchStrokeKind {
    /// Returns the matching [`RetouchTool`] category for this stroke.
    pub fn tool(&self) -> RetouchTool {
        match self {
            Self::Dodge { .. } => RetouchTool::Dodge,
            Self::Burn { .. } => RetouchTool::Burn,
            Self::Sponge { .. } => RetouchTool::Sponge,
            Self::CloneStamp { .. } => RetouchTool::CloneStamp,
            Self::HealBrush { .. } => RetouchTool::HealBrush,
            Self::Paint { .. } => RetouchTool::Paint,
            Self::Erase { .. } => RetouchTool::Erase,
            Self::PatchTransfer { .. } => RetouchTool::PatchTransfer,
            Self::BlurBrush { .. } => RetouchTool::BlurBrush,
            Self::SharpenBrush { .. } => RetouchTool::SharpenBrush,
            Self::SmudgeBrush { .. } => RetouchTool::SmudgeBrush,
        }
    }

    /// Human-readable label for history and stroke inspection.
    pub fn label(&self) -> &'static str {
        self.tool().label()
    }
}

/// Non-destructive pixel retouch stroke stored in normalized image UV coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetouchStroke {
    pub id: u64,
    pub kind: RetouchStrokeKind,
    pub points_uv: Vec<[f32; 2]>,
    pub radius_uv: f32,
    pub hardness: f32,
    #[serde(default)]
    pub target_layer_id: Option<String>,
    #[serde(default)]
    pub sample_all_layers: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection_mask: Option<ComposeLayerMask>,
}

impl RetouchStroke {
    /// Constructs a new [`RetouchStroke`] targeting the default active/base layer.
    pub fn new(
        id: u64,
        kind: RetouchStrokeKind,
        points_uv: Vec<[f32; 2]>,
        radius_uv: f32,
        hardness: f32,
    ) -> Self {
        Self {
            id,
            kind,
            points_uv,
            radius_uv,
            hardness,
            target_layer_id: None,
            sample_all_layers: false,
            selection_mask: None,
        }
    }
}
