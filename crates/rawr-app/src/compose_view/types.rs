use egui::Key;
use rawr_ai::GenerativeFillModelId;
use rawr_core::BuiltinSkyPreset;

/// Studio tools available in the Compose Pixel & Layer Studio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ComposeTool {
    #[default]
    MoveTransform,
    Marquee,
    LassoSelect,
    PolyLasso,
    MagicWand,
    Crop,
    Liquify,
    PaintBrush,
    Eraser,
    Gradient,
    PaintBucket,
    CloneStamp,
    HealBrush,
    DodgeBurn,
    PatchMove,
    PenPath,
    Text,
    Shape,
    Eyedropper,
}

impl ComposeTool {
    /// All 19 studio tools in canonical tool-rail order.
    pub const ALL: [Self; 19] = [
        Self::MoveTransform,
        Self::Marquee,
        Self::LassoSelect,
        Self::PolyLasso,
        Self::MagicWand,
        Self::Crop,
        Self::Liquify,
        Self::PaintBrush,
        Self::Eraser,
        Self::Gradient,
        Self::PaintBucket,
        Self::CloneStamp,
        Self::HealBrush,
        Self::DodgeBurn,
        Self::PatchMove,
        Self::PenPath,
        Self::Text,
        Self::Shape,
        Self::Eyedropper,
    ];

    /// Crisp 2-letter ASCII badge drawn in the left tool rail.
    pub fn badge(self) -> &'static str {
        match self {
            Self::MoveTransform => "MV",
            Self::Marquee => "MQ",
            Self::LassoSelect => "LS",
            Self::PolyLasso => "PL",
            Self::MagicWand => "MW",
            Self::Crop => "CR",
            Self::Liquify => "LQ",
            Self::PaintBrush => "BR",
            Self::Eraser => "ER",
            Self::Gradient => "GR",
            Self::PaintBucket => "BK",
            Self::CloneStamp => "CL",
            Self::HealBrush => "HL",
            Self::DodgeBurn => "DB",
            Self::PatchMove => "PT",
            Self::PenPath => "PN",
            Self::Text => "TX",
            Self::Shape => "SH",
            Self::Eyedropper => "EY",
        }
    }

    /// Full human-readable tool name.
    pub fn label(self) -> &'static str {
        match self {
            Self::MoveTransform => "Move / Free Transform",
            Self::Marquee => "Marquee Select",
            Self::LassoSelect => "Lasso Select",
            Self::PolyLasso => "Polygonal Lasso",
            Self::MagicWand => "Magic Wand / Color Range",
            Self::Crop => "Canvas Crop",
            Self::Liquify => "Liquify Warp",
            Self::PaintBrush => "Paint Brush",
            Self::Eraser => "Eraser",
            Self::Gradient => "Gradient Tool",
            Self::PaintBucket => "Paint Bucket",
            Self::CloneStamp => "Clone Stamp",
            Self::HealBrush => "Healing Brush",
            Self::DodgeBurn => "Retouch Brush (Dodge/Burn/Blur)",
            Self::PatchMove => "Patch / Move",
            Self::PenPath => "Pen Bezier Path",
            Self::Text => "Text",
            Self::Shape => "Vector Shape",
            Self::Eyedropper => "Eyedropper",
        }
    }

    /// Single-letter ASCII shortcut label.
    pub fn shortcut(self) -> &'static str {
        match self {
            Self::MoveTransform => "V",
            Self::Marquee => "M",
            Self::LassoSelect => "L",
            Self::PolyLasso => "A",
            Self::MagicWand => "W",
            Self::Crop => "C",
            Self::Liquify => "Q",
            Self::PaintBrush => "B",
            Self::Eraser => "E",
            Self::Gradient => "G",
            Self::PaintBucket => "K",
            Self::CloneStamp => "S",
            Self::HealBrush => "J",
            Self::DodgeBurn => "O",
            Self::PatchMove => "P",
            Self::PenPath => "N",
            Self::Text => "T",
            Self::Shape => "U",
            Self::Eyedropper => "I",
        }
    }

    /// Matching `egui::Key` for single-key tool switching.
    pub fn key(self) -> Key {
        match self {
            Self::MoveTransform => Key::V,
            Self::Marquee => Key::M,
            Self::LassoSelect => Key::L,
            Self::PolyLasso => Key::A,
            Self::MagicWand => Key::W,
            Self::Crop => Key::C,
            Self::Liquify => Key::Q,
            Self::PaintBrush => Key::B,
            Self::Eraser => Key::E,
            Self::Gradient => Key::G,
            Self::PaintBucket => Key::K,
            Self::CloneStamp => Key::S,
            Self::HealBrush => Key::J,
            Self::DodgeBurn => Key::O,
            Self::PatchMove => Key::P,
            Self::PenPath => Key::N,
            Self::Text => Key::T,
            Self::Shape => Key::U,
            Self::Eyedropper => Key::I,
        }
    }
}

/// AI segmentation target requested from `app.rs` for attaching a layer mask or selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComposeAiMaskKind {
    Subject,
    Sky,
    PeopleFace,
    Depth,
}

impl ComposeAiMaskKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Subject => "AI Subject",
            Self::Sky => "AI Sky",
            Self::PeopleFace => "AI People",
            Self::Depth => "AI Depth",
        }
    }
}

/// Sub-mode for the [`ComposeTool::DodgeBurn`] tonal, saturation, and focus retouch brush.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DodgeBurnMode {
    #[default]
    Dodge,
    Burn,
    SpongeSat,
    SpongeDesat,
    Blur,
    Sharpen,
    Smudge,
}

impl DodgeBurnMode {
    pub const ALL: [Self; 7] = [
        Self::Dodge,
        Self::Burn,
        Self::SpongeSat,
        Self::SpongeDesat,
        Self::Blur,
        Self::Sharpen,
        Self::Smudge,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Dodge => "Dodge",
            Self::Burn => "Burn",
            Self::SpongeSat => "Sponge +Sat",
            Self::SpongeDesat => "Sponge -Sat",
            Self::Blur => "Blur Brush",
            Self::Sharpen => "Sharpen Brush",
            Self::Smudge => "Smudge Brush",
        }
    }
}

/// Interactive handle targeted during [`ComposeTool::MoveTransform`] drags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TransformDragHandle {
    Move,
    CornerTL,
    CornerTR,
    CornerBR,
    CornerBL,
    EdgeTop,
    EdgeRight,
    EdgeBottom,
    EdgeLeft,
    Rotate,
}

/// Interactive handle targeted during [`ComposeTool::Crop`] drags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CropDragHandle {
    Move,
    TL,
    TR,
    BR,
    BL,
    Top,
    Right,
    Bottom,
    Left,
}

/// Parameters emitted when the user triggers Generative Fill from Compose.
#[derive(Debug, Clone, PartialEq)]
pub struct ComposeGenerativeFillRequest {
    pub prompt: String,
    pub negative_prompt: String,
    pub model_id: GenerativeFillModelId,
    pub auto_select_model: bool,
    pub num_variations: usize,
    pub steps: u32,
    pub guidance_scale: f32,
    pub seed: u64,
}

/// Cross-module actions emitted by [`ComposeWorkspaceState::show`] for `app.rs`.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct ComposeViewOutput {
    pub request_ai_mask_for_layer: Option<(String, ComposeAiMaskKind)>,
    pub request_ai_sky_replacement: Option<BuiltinSkyPreset>,
    pub save_rawrcomp: bool,
    pub export_multilayer_psd: bool,
    pub import_psd: bool,
    pub import_image_layer: bool,
    pub export_flattened: bool,
    pub open_focus_stack: bool,
    pub release_gpu_memory: bool,
    pub pick_custom_sky_for_layer: Option<String>,
    pub pick_lut_for_layer: Option<String>,
    pub request_ai_selection: Option<ComposeAiMaskKind>,
    pub request_content_aware_fill: bool,
    pub request_generative_fill: Option<ComposeGenerativeFillRequest>,
    pub cancel_generative_fill: bool,
    pub download_generative_fill_model: Option<GenerativeFillModelId>,
}

impl ComposeViewOutput {
    /// Returns `true` when no cross-module action was triggered this frame.
    pub fn is_empty(&self) -> bool {
        self.request_ai_mask_for_layer.is_none()
            && self.request_ai_sky_replacement.is_none()
            && !self.save_rawrcomp
            && !self.export_multilayer_psd
            && !self.import_psd
            && !self.import_image_layer
            && !self.export_flattened
            && !self.open_focus_stack
            && !self.release_gpu_memory
            && self.pick_custom_sky_for_layer.is_none()
            && self.pick_lut_for_layer.is_none()
            && self.request_ai_selection.is_none()
            && !self.request_content_aware_fill
            && self.request_generative_fill.is_none()
            && !self.cancel_generative_fill
            && self.download_generative_fill_model.is_none()
    }
}
