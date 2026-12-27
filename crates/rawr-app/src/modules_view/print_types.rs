use super::MAX_PRINT_EXPORT_LONG_EDGE;
use rawr_catalog::CatalogEntry;
use std::path::{Path, PathBuf};

/// Print sheet arrangement preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrintLayout {
    SingleImage,
    #[default]
    Contact2x2,
    Contact3x3,
    Contact4x4,
    PicturePackage2Up,
}

impl PrintLayout {
    pub const ALL: [Self; 5] = [
        Self::SingleImage,
        Self::Contact2x2,
        Self::Contact3x3,
        Self::Contact4x4,
        Self::PicturePackage2Up,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::SingleImage => "Single Image",
            Self::Contact2x2 => "Contact Sheet 2x2",
            Self::Contact3x3 => "Contact Sheet 3x3",
            Self::Contact4x4 => "Contact Sheet 4x4",
            Self::PicturePackage2Up => "Picture Package 2-Up",
        }
    }

    pub fn grid_dims(self) -> (usize, usize) {
        match self {
            Self::SingleImage => (1, 1),
            Self::Contact2x2 => (2, 2),
            Self::Contact3x3 => (3, 3),
            Self::Contact4x4 => (4, 4),
            Self::PicturePackage2Up => (2, 1),
        }
    }

    pub fn cells_per_page(self) -> usize {
        let (cols, rows) = self.grid_dims();
        cols * rows
    }
}

/// Standard photographic & office print paper sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PaperSize {
    #[default]
    Letter,
    A4,
    Photo4x6,
    Photo8x10,
    SuperB13x19,
    Custom,
}

impl PaperSize {
    pub const ALL: [Self; 6] = [
        Self::Letter,
        Self::A4,
        Self::Photo4x6,
        Self::Photo8x10,
        Self::SuperB13x19,
        Self::Custom,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Letter => "Letter (8.5 x 11\")",
            Self::A4 => "A4 (8.27 x 11.69\")",
            Self::Photo4x6 => "Photo 4 x 6\"",
            Self::Photo8x10 => "Photo 8 x 10\"",
            Self::SuperB13x19 => "Super B (13 x 19\")",
            Self::Custom => "Custom Size",
        }
    }

    /// Physical `(width_in, height_in)` accounting for `landscape` orientation.
    pub fn size_inches(self, landscape: bool) -> (f32, f32) {
        let (w, h) = match self {
            Self::Letter | Self::Custom => (8.5, 11.0),
            Self::A4 => (8.27, 11.69),
            Self::Photo4x6 => (4.0, 6.0),
            Self::Photo8x10 => (8.0, 10.0),
            Self::SuperB13x19 => (13.0, 19.0),
        };
        if landscape { (h, w) } else { (w, h) }
    }
}

/// Decorative border treatment around each printed cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrintBorder {
    None,
    #[default]
    Hairline,
    WhiteMat,
}

impl PrintBorder {
    pub const ALL: [Self; 3] = [Self::None, Self::Hairline, Self::WhiteMat];

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Hairline => "Hairline Keyline",
            Self::WhiteMat => "Gallery White Mat",
        }
    }
}

/// Reusable saved Print job preset capturing paper, layout, crop, and identity plate settings.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PrintTemplate {
    pub name: String,
    pub layout_idx: usize,
    pub paper_idx: usize,
    pub custom_w_in: f32,
    pub custom_h_in: f32,
    pub landscape: bool,
    pub dpi: u32,
    pub margin_inches: f32,
    pub border_idx: usize,
    pub crop_to_fill: bool,
    pub show_filenames: bool,
    pub identity_plate: String,
}

impl PrintTemplate {
    /// Captures a reusable [`PrintTemplate`] snapshot from the current [`PrintViewState`].
    pub fn from_state(name: String, state: &PrintViewState) -> Self {
        let layout_idx = PrintLayout::ALL
            .iter()
            .position(|&l| l == state.layout)
            .unwrap_or(0);
        let paper_idx = PaperSize::ALL
            .iter()
            .position(|&p| p == state.paper)
            .unwrap_or(0);
        let border_idx = PrintBorder::ALL
            .iter()
            .position(|&b| b == state.border)
            .unwrap_or(0);
        Self {
            name,
            layout_idx,
            paper_idx,
            custom_w_in: state.custom_w_in.clamp(2.0, 44.0),
            custom_h_in: state.custom_h_in.clamp(2.0, 44.0),
            landscape: state.landscape,
            dpi: state.dpi.clamp(72, 600),
            margin_inches: state.margin_inches.clamp(0.0, 1.5),
            border_idx,
            crop_to_fill: state.crop_to_fill,
            show_filenames: state.show_filenames,
            identity_plate: state.identity_plate.clone(),
        }
    }

    /// Applies this saved template's settings onto `state`.
    pub fn apply_to(&self, state: &mut PrintViewState) {
        state.layout = PrintLayout::ALL
            .get(self.layout_idx)
            .copied()
            .unwrap_or_default();
        state.paper = PaperSize::ALL
            .get(self.paper_idx)
            .copied()
            .unwrap_or_default();
        state.custom_w_in = self.custom_w_in.clamp(2.0, 44.0);
        state.custom_h_in = self.custom_h_in.clamp(2.0, 44.0);
        state.landscape = self.landscape;
        state.dpi = self.dpi.clamp(72, 600);
        state.margin_inches = self.margin_inches.clamp(0.0, 1.5);
        state.border = PrintBorder::ALL
            .get(self.border_idx)
            .copied()
            .unwrap_or_default();
        state.crop_to_fill = self.crop_to_fill;
        state.show_filenames = self.show_filenames;
        state.identity_plate = self.identity_plate.clone();
    }
}

/// Print layout & export configuration.
#[derive(Debug, Clone)]
pub struct PrintViewState {
    pub layout: PrintLayout,
    pub paper: PaperSize,
    pub custom_w_in: f32,
    pub custom_h_in: f32,
    pub landscape: bool,
    pub dpi: u32,
    pub margin_inches: f32,
    pub border: PrintBorder,
    pub crop_to_fill: bool,
    pub title_text: String,
    pub identity_plate: String,
    pub show_filenames: bool,
    pub printer_icc_path: Option<PathBuf>,
    pub template_name_input: String,
    pub saved_templates: Vec<PrintTemplate>,
}

impl Default for PrintViewState {
    fn default() -> Self {
        Self {
            layout: PrintLayout::Contact2x2,
            paper: PaperSize::Letter,
            custom_w_in: 8.5,
            custom_h_in: 11.0,
            landscape: true,
            dpi: 150,
            margin_inches: 0.4,
            border: PrintBorder::Hairline,
            crop_to_fill: false,
            title_text: String::new(),
            identity_plate: String::new(),
            show_filenames: true,
            printer_icc_path: None,
            template_name_input: String::new(),
            saved_templates: Vec::new(),
        }
    }
}

impl PrintViewState {
    /// Returns effective physical paper `(width_in, height_in)` accounting for
    /// [`PaperSize::Custom`] dimensions (clamped to `2.0..=44.0`) and `landscape` orientation.
    pub fn effective_paper_inches(&self) -> (f32, f32) {
        if self.paper == PaperSize::Custom {
            let w = self.custom_w_in.clamp(2.0, 44.0);
            let h = self.custom_h_in.clamp(2.0, 44.0);
            if self.landscape { (h, w) } else { (w, h) }
        } else {
            self.paper.size_inches(self.landscape)
        }
    }
}

pub(super) fn resolve_print_preview_entries<'a>(
    layout: PrintLayout,
    entries: &'a [CatalogEntry],
    selected: Option<&Path>,
) -> Vec<Option<&'a CatalogEntry>> {
    let count = layout.cells_per_page();
    if entries.is_empty() {
        return vec![None; count];
    }
    match layout {
        PrintLayout::SingleImage => {
            let chosen = selected
                .and_then(|s| entries.iter().find(|e| e.path == s))
                .or_else(|| entries.first());
            vec![chosen]
        }
        PrintLayout::PicturePackage2Up => {
            if entries.len() == 1 {
                vec![Some(&entries[0]), Some(&entries[0])]
            } else {
                let first = selected
                    .and_then(|s| entries.iter().find(|e| e.path == s))
                    .unwrap_or(&entries[0]);
                let second = entries
                    .iter()
                    .find(|e| e.path != first.path)
                    .unwrap_or(first);
                vec![Some(first), Some(second)]
            }
        }
        PrintLayout::Contact2x2 | PrintLayout::Contact3x3 | PrintLayout::Contact4x4 => {
            (0..count).map(|i| entries.get(i)).collect()
        }
    }
}

pub(super) fn print_pixel_dimensions(state: &PrintViewState) -> (u32, u32) {
    let (w_in, h_in) = state.effective_paper_inches();
    let dpi = state.dpi.clamp(72, 600) as f32;
    let raw_w = (w_in * dpi).round().max(64.0);
    let raw_h = (h_in * dpi).round().max(64.0);
    let long_edge = raw_w.max(raw_h);
    if long_edge > MAX_PRINT_EXPORT_LONG_EDGE as f32 {
        let scale = MAX_PRINT_EXPORT_LONG_EDGE as f32 / long_edge;
        (
            (raw_w * scale).round().max(64.0) as u32,
            (raw_h * scale).round().max(64.0) as u32,
        )
    } else {
        (raw_w as u32, raw_h as u32)
    }
}
