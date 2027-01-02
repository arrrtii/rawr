//! Domain types, bounded resource caps, alignment states, and UI actions
//! for Live Subject Comparison ("Follow Subject").

use egui::{ColorImage, TextureHandle};
use rawr_ai::{DetectedFace, burst::Expression};
use rawr_core::{ColorLabel, PickFlag, SidecarDocument};
use std::path::PathBuf;
use std::time::SystemTime;

/// Maximum photos compared in a single Follow Subject session.
pub(super) const MAX_FOLLOW_FRAMES: usize = 24;
/// Maximum detected faces retained per frame.
pub(super) const MAX_FACES_PER_FRAME: usize = 12;
/// Maximum long edge of analysis preview frames when few photos are open.
pub(super) const ANALYSIS_MAX_EDGE: u32 = 1280;
/// Total pixel budget shared across in-memory analysis images (~48 MiB RGBA8).
pub(super) const ANALYSIS_PIXEL_BUDGET: usize = 12_000_000;
/// Edge length in native pixels of each on-demand 1:1 detail inspection tile.
pub(super) const DETAIL_TILE_EDGE: u32 = 768;
/// Maximum concurrent 1:1 detail tile textures held on the UI thread.
pub(super) const MAX_DETAIL_TILE_TEXTURES: usize = 8;
/// Maximum byte budget for the full-resolution frame LRU cache in the detail worker.
pub(super) const MAX_FULL_RES_CACHE_BYTES: usize = 160 * 1024 * 1024;
/// Maximum full-resolution frames kept resident in the detail worker LRU cache.
pub(super) const MAX_FULL_RES_CACHE_ENTRIES: usize = 3;

/// Which subject feature drives alignment across frames.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(super) enum AnchorMode {
    #[default]
    BothEyes,
    LeftEye,
    RightEye,
    Face,
    CustomDetail {
        ref_uv: [f32; 2],
        half_extent_uv: [f32; 2],
    },
}

impl AnchorMode {
    pub(super) fn is_custom_detail(self) -> bool {
        matches!(self, Self::CustomDetail { .. })
    }

    pub(super) fn is_face_based(self) -> bool {
        !self.is_custom_detail()
    }
}

/// Multi-pane layout options for synchronized subject inspection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LayoutMode {
    TwoUp,
    ThreeUp,
    Grid2x2,
}

impl LayoutMode {
    pub(super) fn slots(self) -> usize {
        match self {
            Self::TwoUp => 2,
            Self::ThreeUp => 3,
            Self::Grid2x2 => 4,
        }
    }

    pub(super) fn default_for_count(count: usize) -> Self {
        match count {
            0..=2 => Self::TwoUp,
            3 => Self::ThreeUp,
            _ => Self::Grid2x2,
        }
    }
}

/// Ordering of candidate frames in the comparison grid and filmstrip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum SortOrder {
    #[default]
    Original,
    Sharpest,
    BestEyes,
}

/// Active zoom mode for synchronized viewports.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum ZoomMode {
    /// Auto-frame the tracked face/eyes/detail consistently across every pane.
    FitSubject,
    /// Show the full image frame while highlighting tracked regions.
    FitFrame,
    /// Explicit native pixel magnification (`1.0` = true 100% 1:1 physical pixels).
    Exact(f32),
}

/// Existing face detection hint harvested from People scan clusters or Develop scan.
#[derive(Debug, Clone)]
pub(super) struct ExistingFaceHint {
    pub box_uv: [f32; 4],
    pub cluster_id: Option<usize>,
    /// True when the box was detected on the developed frame (matches cropped/rotated UV).
    pub from_developed: bool,
}

/// Lightweight metadata stamp used to detect external file edits before loading 1:1 crops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FileStamp {
    pub len: u64,
    pub modified: SystemTime,
}

impl FileStamp {
    pub(super) fn read(path: &std::path::Path) -> Option<Self> {
        let meta = std::fs::metadata(path).ok()?;
        let modified = meta.modified().ok()?;
        Some(Self {
            len: meta.len(),
            modified,
        })
    }
}

/// Curation state mirrored per frame so quick Pick/Reject/Star actions reflect immediately.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct FrameCuration {
    pub flag: PickFlag,
    pub rating: u8,
    pub color_label: ColorLabel,
}

/// Immutable input specification for one photo sent to the background workers.
#[derive(Debug, Clone)]
pub(super) struct FrameInput {
    pub path: PathBuf,
    pub display_name: String,
    pub stamp: Option<FileStamp>,
    /// Optional unsaved sidecar snapshot for the active Develop photo.
    pub active_sidecar: Option<SidecarDocument>,
    pub existing_faces: Vec<ExistingFaceHint>,
    pub curation: FrameCuration,
}

/// Localized eye landmarks and practical eye quality metrics inside a face box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct EyeDetection {
    pub left_uv: [f32; 2],
    pub right_uv: [f32; 2],
    pub center_uv: [f32; 2],
    /// Aspect-corrected inter-ocular distance as a fraction of image height.
    pub inter_ocular_norm: f32,
    pub left_conf: f32,
    pub right_conf: f32,
    pub eye_sharpness: f32,
    pub blink_likely: bool,
    pub estimated_fallback: bool,
}

/// Single detected face within an analyzed frame (kept strictly local in memory).
#[derive(Debug, Clone)]
pub(super) struct FrameFace {
    pub detected: DetectedFace,
    pub eyes: EyeDetection,
    pub expression: Expression,
    pub cluster_id: Option<usize>,
    pub thumb_w: u32,
    pub thumb_h: u32,
    pub thumb_rgba: Vec<u8>,
}

/// How an automatic or manual match was established.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MatchMethod {
    NeuralSface,
    HeuristicAligned,
    LocalPatch,
    ManualFace,
    ManualPoint,
}

/// Plausible candidate shown to the user when a match is ambiguous.
#[derive(Debug, Clone)]
pub(super) struct CandidateChoice {
    pub label: String,
    pub anchor_uv: [f32; 2],
    pub box_uv: Option<[f32; 4]>,
    pub face_idx: Option<usize>,
    pub score: f32,
}

/// Per-frame subject/detail alignment state.
#[derive(Debug, Clone)]
pub(super) enum MatchState {
    Pending,
    Reference {
        anchor_uv: [f32; 2],
        feature_uv: [f32; 2],
        face_idx: Option<usize>,
    },
    Matched {
        anchor_uv: [f32; 2],
        feature_uv: [f32; 2],
        face_idx: Option<usize>,
        confidence: f32,
        scale_ratio: f32,
        method: MatchMethod,
    },
    Ambiguous {
        candidates: Vec<CandidateChoice>,
        reason: String,
    },
    Missing {
        reason: String,
    },
    Manual {
        anchor_uv: [f32; 2],
        feature_uv: [f32; 2],
        face_idx: Option<usize>,
        scale_ratio: f32,
        method: MatchMethod,
    },
}

impl MatchState {
    pub(super) fn is_aligned(&self) -> bool {
        matches!(
            self,
            Self::Reference { .. } | Self::Matched { .. } | Self::Manual { .. }
        )
    }

    pub(super) fn anchor_uv(&self) -> Option<[f32; 2]> {
        match *self {
            Self::Reference { anchor_uv, .. }
            | Self::Matched { anchor_uv, .. }
            | Self::Manual { anchor_uv, .. } => Some(anchor_uv),
            Self::Pending | Self::Ambiguous { .. } | Self::Missing { .. } => None,
        }
    }

    pub(super) fn feature_uv(&self) -> Option<[f32; 2]> {
        match *self {
            Self::Reference { feature_uv, .. }
            | Self::Matched { feature_uv, .. }
            | Self::Manual { feature_uv, .. } => Some(feature_uv),
            Self::Pending | Self::Ambiguous { .. } | Self::Missing { .. } => None,
        }
    }

    pub(super) fn face_idx(&self) -> Option<usize> {
        match *self {
            Self::Reference { face_idx, .. }
            | Self::Matched { face_idx, .. }
            | Self::Manual { face_idx, .. } => face_idx,
            Self::Pending | Self::Ambiguous { .. } | Self::Missing { .. } => None,
        }
    }

    pub(super) fn scale_ratio(&self) -> f32 {
        match *self {
            Self::Matched { scale_ratio, .. } | Self::Manual { scale_ratio, .. } => scale_ratio,
            _ => 1.0,
        }
    }
}

/// On-demand native-resolution 1:1 crop tile for a visible comparison pane.
pub(super) struct DetailTile {
    pub frame_idx: usize,
    pub full_dims: [u32; 2],
    /// Inclusive-exclusive native pixel rectangle `[x0, y0, x1, y1]`.
    pub rect_px: [u32; 4],
    pub developed: bool,
    pub texture: TextureHandle,
}

impl DetailTile {
    pub(super) fn covers_rect(&self, desired: [u32; 4]) -> bool {
        self.rect_px[0] <= desired[0]
            && self.rect_px[1] <= desired[1]
            && self.rect_px[2] >= desired[2]
            && self.rect_px[3] >= desired[3]
    }
}

/// Per-frame state owned by the Follow Subject session on the UI thread.
pub(super) struct FrameRecord {
    pub input: FrameInput,
    pub preview_dims: [u32; 2],
    pub full_dims: [u32; 2],
    pub preview: Option<TextureHandle>,
    pub faces: Vec<FrameFace>,
    pub face_thumbs: Vec<TextureHandle>,
    pub match_state: MatchState,
    pub preview_sharpness: Option<f32>,
    pub native_sharpness: Option<f32>,
    pub expression: Option<Expression>,
    pub blink_likely: bool,
    /// Per-frame fine alignment nudge in native pixels (for manual sub-alignment).
    pub manual_nudge_px: [f32; 2],
    pub dismissed: bool,
    pub error: Option<String>,
    pub stale_warning: Option<String>,
    pub loaded: bool,
}

impl FrameRecord {
    pub(super) fn new(input: FrameInput) -> Self {
        Self {
            input,
            preview_dims: [0, 0],
            full_dims: [0, 0],
            preview: None,
            faces: Vec::new(),
            face_thumbs: Vec::new(),
            match_state: MatchState::Pending,
            preview_sharpness: None,
            native_sharpness: None,
            expression: None,
            blink_likely: false,
            manual_nudge_px: [0.0, 0.0],
            dismissed: false,
            error: None,
            stale_warning: None,
            loaded: false,
        }
    }

    pub(super) fn effective_sharpness(&self) -> Option<(f32, bool)> {
        if let Some(s) = self.native_sharpness {
            Some((s, true))
        } else {
            self.preview_sharpness.map(|s| (s, false))
        }
    }
}

/// Interactive view state shared across all synchronized panes.
pub(super) struct ViewState {
    pub zoom_mode: ZoomMode,
    /// Synchronized pan offset relative to the tracked anchor, in reference full-res pixels.
    pub pan_px: [f32; 2],
    /// Normalize apparent subject scale when not in fixed 1:1 native pixel mode.
    pub match_scale: bool,
    pub show_overlays: bool,
    pub only_matched: bool,
    pub pin_reference: bool,
    pub layout: LayoutMode,
    pub sort_order: SortOrder,
    pub page: usize,
    pub focused_frame: usize,
    /// When true, clicking on a frame starts local patch tracking for that detail.
    pub detail_pick_active: bool,
    /// Optional frame currently in manual anchor placement / nudge mode.
    pub manual_adjust_frame: Option<usize>,
    /// Half-width fraction (of shorter image edge) for click-to-track detail patches.
    pub detail_patch_frac: f32,
}

impl ViewState {
    pub(super) fn new(frame_count: usize) -> Self {
        Self {
            zoom_mode: ZoomMode::FitSubject,
            pan_px: [0.0, 0.0],
            match_scale: true,
            show_overlays: true,
            only_matched: false,
            pin_reference: frame_count > 2,
            layout: LayoutMode::default_for_count(frame_count),
            sort_order: SortOrder::Original,
            page: 0,
            focused_frame: 0,
            detail_pick_active: false,
            manual_adjust_frame: None,
            detail_patch_frac: 0.06,
        }
    }
}

/// Decoupled UI action commands emitted by the panel and handled by `RawrApp`.
pub(super) enum UiAction {
    None,
    Close,
    SetReference(usize),
    SelectSubjectFace(usize),
    SetAnchorMode(AnchorMode),
    TrackDetail { frame_idx: usize, uv: [f32; 2] },
    AssignFace { frame_idx: usize, face_idx: usize },
    SetManualPoint { frame_idx: usize, uv: [f32; 2] },
    ResetManualMatch(usize),
    SetFlag { frame_idx: usize, flag: PickFlag },
    SetRating { frame_idx: usize, rating: u8 },
    DismissFrame(usize),
    RestoreAllDismissed,
    OpenInDevelop(usize),
    ResetPan,
}

/// Result payload streamed from the analysis worker for a single frame.
pub(super) struct AnalyzedFramePayload {
    pub frame_idx: usize,
    pub preview_image: ColorImage,
    pub preview_dims: [u32; 2],
    pub full_dims: [u32; 2],
    pub faces: Vec<FrameFace>,
    pub engine_label: String,
    pub has_sface: bool,
}

/// Per-frame match update produced whenever reference, subject, anchor mode, or detail changes.
pub(super) struct FrameMatchUpdate {
    pub frame_idx: usize,
    pub match_state: MatchState,
    pub preview_sharpness: Option<f32>,
    pub expression: Option<Expression>,
    pub blink_likely: bool,
}

/// Result payload emitted by the on-demand 1:1 native detail loader.
pub(super) struct LoadedDetailTile {
    pub generation: u64,
    pub frame_idx: usize,
    pub full_dims: [u32; 2],
    pub rect_px: [u32; 4],
    pub developed: bool,
    pub native_sharpness: Option<f32>,
    pub image: ColorImage,
    pub stale_warning: Option<String>,
}
