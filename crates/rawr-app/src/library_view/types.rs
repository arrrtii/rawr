//! Core Library workspace mode, Painter mode, view state, and Quick Develop operation types.

use rawr_catalog::{PublishItemStatus, PublishServiceRecord};
use rawr_core::{ColorLabel, PickFlag};
use std::collections::HashMap;
use std::path::PathBuf;

/// Top-level workspace layout mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum WorkspaceMode {
    Library,
    #[default]
    Develop,
    Compose,
    Compare,
    Survey,
    People,
    Map,
    Print,
    Book,
    Slideshow,
    Astro,
}

impl WorkspaceMode {
    pub const PRIMARY: [Self; 4] = [Self::Library, Self::Develop, Self::Compose, Self::Astro];
    pub const ALL: [Self; 11] = [
        Self::Library,
        Self::Develop,
        Self::Compose,
        Self::Astro,
        Self::Compare,
        Self::Survey,
        Self::People,
        Self::Map,
        Self::Print,
        Self::Book,
        Self::Slideshow,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Library => "Library",
            Self::Develop => "Develop",
            Self::Compose => "Compose",
            Self::Astro => "Astro",
            Self::Compare => "Compare",
            Self::Survey => "Survey",
            Self::People => "People",
            Self::Map => "Map",
            Self::Print => "Print",
            Self::Book => "Book",
            Self::Slideshow => "Slideshow",
        }
    }
}

/// Spray-Can Painter mode for rapid click-to-paint batch edits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PainterMode {
    #[default]
    Off,
    Rating,
    Flag,
    Label,
    Keyword,
    Preset,
}

impl PainterMode {
    #[cfg(test)]
    pub const ALL: [Self; 6] = [
        Self::Off,
        Self::Rating,
        Self::Flag,
        Self::Label,
        Self::Keyword,
        Self::Preset,
    ];

    pub const ACTIVE: [Self; 5] = [
        Self::Rating,
        Self::Flag,
        Self::Label,
        Self::Keyword,
        Self::Preset,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Rating => "Rating",
            Self::Flag => "Flag",
            Self::Label => "Label",
            Self::Keyword => "Keyword",
            Self::Preset => "Preset",
        }
    }
}

/// Persistent UI state for Library pro workflow tools: Quick Collection count,
/// Filter Lock, background preview builder status, Metadata Presets, and Painter tool.
#[derive(Debug, Clone)]
pub struct LibraryViewState {
    pub floating: bool,
    pub grid_scroll: f32,
    /// Active photo already accounted for by the grid's scroll position.
    pub grid_active_path: Option<PathBuf>,
    pub restore_scroll: Option<f32>,
    pub peek: Option<PathBuf>,
    pub quick_collection_count: usize,
    pub filter_locked: bool,
    pub preview_build_status: Option<(usize, usize)>,
    pub metadata_presets: Vec<rawr_core::MetadataPreset>,
    pub selected_metadata_preset_idx: usize,
    pub painter_mode: PainterMode,
    pub painter_rating: u8,
    pub painter_flag: PickFlag,
    pub painter_label: ColorLabel,
    pub painter_keyword: String,
    pub painter_preset_idx: usize,
    pub available_preset_names: Vec<String>,
    pub publish_services: Vec<PublishServiceRecord>,
    pub active_publish_service_id: Option<i64>,
    pub active_publish_pending_count: usize,
    pub active_publish_statuses: HashMap<PathBuf, PublishItemStatus>,
    pub publish_running: Option<(usize, usize)>,
    pub new_publish_name: String,
    pub show_new_publish_form: bool,
}

impl Default for LibraryViewState {
    fn default() -> Self {
        Self {
            floating: false,
            grid_scroll: 0.,
            grid_active_path: None,
            restore_scroll: None,
            peek: None,
            quick_collection_count: 0,
            filter_locked: false,
            preview_build_status: None,
            metadata_presets: rawr_core::builtin_metadata_presets(),
            selected_metadata_preset_idx: 0,
            painter_mode: PainterMode::Off,
            painter_rating: 5,
            painter_flag: PickFlag::Picked,
            painter_label: ColorLabel::Green,
            painter_keyword: String::new(),
            painter_preset_idx: 0,
            available_preset_names: Vec::new(),
            publish_services: Vec::new(),
            active_publish_service_id: None,
            active_publish_pending_count: 0,
            active_publish_statuses: HashMap::new(),
            publish_running: None,
            new_publish_name: String::new(),
            show_new_publish_form: false,
        }
    }
}

/// Rapid non-destructive Develop nudges & actions triggered from the Library Quick Develop panel.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum QuickDevelopOp {
    ExposureDelta(f32),
    ContrastDelta(f32),
    TempDelta(f32),
    VibranceDelta(f32),
    ApplyPreset(rawr_core::Preset),
    AutoTone,
    ToggleBw,
    ResetAll,
}
