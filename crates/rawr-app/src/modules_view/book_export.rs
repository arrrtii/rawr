use super::MAX_PRINT_EXPORT_LONG_EDGE;
use super::PhotoRgbaLoader;
#[cfg(test)]
use super::image_ops::load_photo_rgba8;
use super::image_ops::{
    blit_rgba8, center_crop_to_aspect_rgba8, encode_rgba8_to_jpeg, fit_dims_preserving_aspect,
    resize_rgba8_lanczos3, stroke_rect_rgba,
};
use crate::i18n::tr;
use egui::{Color32, Pos2, Rect, pos2, vec2};
use rawr_catalog::CatalogEntry;
use rawr_export::{PdfPageImage, paths_refer_to_same_file, write_multipage_pdf_checked};
use std::path::{Path, PathBuf};

/// Page layout preset for an individual photo book page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BookPageLayout {
    #[default]
    FullBleedCover,
    SingleWithCaption,
    TwoUpSideBySide,
    FourUpGrid,
}

impl BookPageLayout {
    pub const ALL: [Self; 4] = [
        Self::FullBleedCover,
        Self::SingleWithCaption,
        Self::TwoUpSideBySide,
        Self::FourUpGrid,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::FullBleedCover => "Full-Bleed Cover",
            Self::SingleWithCaption => "Single + Caption",
            Self::TwoUpSideBySide => "Two-Up Side by Side",
            Self::FourUpGrid => "Four-Up Grid",
        }
    }

    pub fn slot_count(self) -> usize {
        match self {
            Self::FullBleedCover | Self::SingleWithCaption => 1,
            Self::TwoUpSideBySide => 2,
            Self::FourUpGrid => 4,
        }
    }
}

/// Paper stock background palette for photo book pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BookPaperTheme {
    #[default]
    White,
    WarmCream,
    DarkroomCharcoal,
}

impl BookPaperTheme {
    pub const ALL: [Self; 3] = [Self::White, Self::WarmCream, Self::DarkroomCharcoal];

    pub fn label(self) -> &'static str {
        match self {
            Self::White => "Archival White",
            Self::WarmCream => "Warm Cream",
            Self::DarkroomCharcoal => "Darkroom Charcoal",
        }
    }

    pub fn bg_rgb(self) -> [u8; 3] {
        match self {
            Self::White => [252, 252, 252],
            Self::WarmCream => [246, 240, 228],
            Self::DarkroomCharcoal => [24, 24, 28],
        }
    }

    pub(super) fn text_color(self) -> Color32 {
        match self {
            Self::White | Self::WarmCream => Color32::from_gray(44),
            Self::DarkroomCharcoal => Color32::from_gray(224),
        }
    }

    fn keyline_rgb(self) -> [u8; 4] {
        match self {
            Self::White | Self::WarmCream => [186, 184, 178, 255],
            Self::DarkroomCharcoal => [64, 64, 72, 255],
        }
    }
}

/// Single page inside a `BookViewState`.
#[derive(Debug, Clone)]
pub struct BookPage {
    pub layout: BookPageLayout,
    pub photo_paths: Vec<PathBuf>,
    pub caption: String,
}

/// State for the Photo Book builder module.
#[derive(Debug, Clone)]
pub struct BookViewState {
    pub title: String,
    pub subtitle: String,
    pub paper_theme: BookPaperTheme,
    pub pages: Vec<BookPage>,
    pub active_page: usize,
    pub page_w_in: f32,
    pub page_h_in: f32,
}

impl Default for BookViewState {
    fn default() -> Self {
        Self {
            title: "Photo Book".to_owned(),
            subtitle: String::new(),
            paper_theme: BookPaperTheme::White,
            pages: Vec::new(),
            active_page: 0,
            page_w_in: 10.0,
            page_h_in: 8.0,
        }
    }
}

impl BookViewState {
    /// Automatically populates a cover plus balanced interior pages from `entries` when empty.
    pub fn populate_from_entries_if_empty(&mut self, entries: &[CatalogEntry]) {
        if !self.pages.is_empty() {
            return;
        }
        let photo_entries: Vec<&CatalogEntry> = entries.iter().filter(|e| !e.is_video).collect();
        let source: Vec<&CatalogEntry> = if photo_entries.is_empty() {
            entries.iter().collect()
        } else {
            photo_entries
        };

        if source.is_empty() {
            self.pages.push(BookPage {
                layout: BookPageLayout::FullBleedCover,
                photo_paths: Vec::new(),
                caption: self.title.clone(),
            });
            self.active_page = 0;
            return;
        }

        // Cover page
        self.pages.push(BookPage {
            layout: BookPageLayout::FullBleedCover,
            photo_paths: vec![source[0].path.clone()],
            caption: self.title.clone(),
        });

        // Interior pages
        let mut cursor = 1usize;
        let mut page_idx = 0usize;
        while cursor < source.len() {
            let remaining = source.len() - cursor;
            let (layout, take_n) = if remaining == 1 {
                (BookPageLayout::SingleWithCaption, 1)
            } else if remaining >= 4 && page_idx % 2 == 1 {
                (BookPageLayout::FourUpGrid, 4)
            } else {
                (BookPageLayout::TwoUpSideBySide, 2.min(remaining))
            };
            let slice = &source[cursor..cursor + take_n];
            let caption = slice
                .first()
                .and_then(|e| e.title.clone().or_else(|| e.caption.clone()))
                .unwrap_or_default();
            self.pages.push(BookPage {
                layout,
                photo_paths: slice.iter().map(|e| e.path.clone()).collect(),
                caption,
            });
            cursor += take_n;
            page_idx += 1;
        }
        self.active_page = 0;
    }
}

pub(super) fn book_page_slot_rects(page_rect: Rect, layout: BookPageLayout) -> Vec<Rect> {
    let w = page_rect.width();
    let h = page_rect.height();
    let pad = (w.min(h) * 0.075).clamp(8.0, 42.0);
    let bottom_caption = (h * 0.095).clamp(14.0, 48.0);
    let inner = Rect::from_min_max(
        pos2(page_rect.left() + pad, page_rect.top() + pad),
        pos2(
            page_rect.right() - pad,
            (page_rect.bottom() - bottom_caption).max(page_rect.top() + pad + 8.0),
        ),
    );
    let gap = (w.min(h) * 0.032).clamp(6.0, 20.0);

    match layout {
        BookPageLayout::FullBleedCover => vec![page_rect],
        BookPageLayout::SingleWithCaption => vec![inner],
        BookPageLayout::TwoUpSideBySide => {
            let cw = ((inner.width() - gap) * 0.5).max(8.0);
            vec![
                Rect::from_min_size(inner.min, vec2(cw, inner.height())),
                Rect::from_min_size(
                    pos2(inner.left() + cw + gap, inner.top()),
                    vec2(cw, inner.height()),
                ),
            ]
        }
        BookPageLayout::FourUpGrid => {
            let cw = ((inner.width() - gap) * 0.5).max(8.0);
            let ch = ((inner.height() - gap) * 0.5).max(8.0);
            vec![
                Rect::from_min_size(inner.min, vec2(cw, ch)),
                Rect::from_min_size(pos2(inner.left() + cw + gap, inner.top()), vec2(cw, ch)),
                Rect::from_min_size(pos2(inner.left(), inner.top() + ch + gap), vec2(cw, ch)),
                Rect::from_min_size(
                    pos2(inner.left() + cw + gap, inner.top() + ch + gap),
                    vec2(cw, ch),
                ),
            ]
        }
    }
}

/// Renders all pages of `state` into high-resolution JPEGs and writes a real multi-page
/// PDF document via `rawr_export::write_multipage_pdf`.
#[cfg(test)]
pub fn export_book_to_pdf(state: &BookViewState, output_path: &Path) -> Result<usize, String> {
    export_book_to_pdf_with_loader(state, output_path, &mut load_photo_rgba8)
}

/// Renders all pages of `state` into high-resolution JPEGs using a caller-provided photo
/// loader callback and writes a multi-page PDF via `rawr_export::write_multipage_pdf`.
pub fn export_book_to_pdf_with_loader(
    state: &BookViewState,
    output_path: &Path,
    loader: PhotoRgbaLoader<'_>,
) -> Result<usize, String> {
    if state.pages.is_empty() {
        return Err(tr("Photo book has zero pages to export").to_owned());
    }
    let protected_sources: Vec<PathBuf> = state
        .pages
        .iter()
        .flat_map(|p| p.photo_paths.iter().cloned())
        .collect();
    if protected_sources
        .iter()
        .any(|src| paths_refer_to_same_file(src, output_path))
    {
        return Err(tr_format!(
            "Refusing to overwrite original photo with Book PDF: {0}",
            output_path.display()
        ));
    }

    let w_in = state.page_w_in.clamp(2.0, 36.0);
    let h_in = state.page_h_in.clamp(2.0, 36.0);
    let width_pt = w_in * 72.0;
    let height_pt = h_in * 72.0;

    // Render book pages at 200 DPI clamped cleanly to MAX_PRINT_EXPORT_LONG_EDGE
    let raw_w = w_in * 200.0;
    let raw_h = h_in * 200.0;
    let scale = (MAX_PRINT_EXPORT_LONG_EDGE as f32 / raw_w.max(raw_h)).min(1.0);
    let page_w = (raw_w * scale).round().max(128.0) as u32;
    let page_h = (raw_h * scale).round().max(128.0) as u32;

    let [bg_r, bg_g, bg_b] = state.paper_theme.bg_rgb();
    let keyline = state.paper_theme.keyline_rgb();
    let page_rect = Rect::from_min_size(Pos2::ZERO, vec2(page_w as f32, page_h as f32));

    let mut pdf_pages = Vec::with_capacity(state.pages.len());

    for page in &state.pages {
        let mut canvas = Vec::with_capacity((page_w as usize) * (page_h as usize) * 4);
        for _ in 0..(page_w as usize * page_h as usize) {
            canvas.extend_from_slice(&[bg_r, bg_g, bg_b, 255]);
        }

        let slots = book_page_slot_rects(page_rect, page.layout);
        for (slot_idx, slot_rect) in slots.iter().enumerate() {
            let sx = slot_rect.left().round().max(0.0) as u32;
            let sy = slot_rect.top().round().max(0.0) as u32;
            let sw = slot_rect.width().round().max(4.0) as u32;
            let sh = slot_rect.height().round().max(4.0) as u32;

            let Some(path) = page.photo_paths.get(slot_idx) else {
                continue;
            };
            let max_edge = sw.max(sh).clamp(64, MAX_PRINT_EXPORT_LONG_EDGE);
            let (src_w, src_h, src_rgba) = loader(path, max_edge).map_err(|err| {
                tr_format!(
                    "Failed to render {0} for photo book: {1}",
                    path.display(),
                    err
                )
            })?;
            if page.layout == BookPageLayout::FullBleedCover {
                // Center-crop source to fill full bleed cleanly
                let (crop_w, crop_h, cropped) =
                    center_crop_to_aspect_rgba8(&src_rgba, src_w, src_h, sw, sh);
                let resized = resize_rgba8_lanczos3(&cropped, crop_w, crop_h, sw, sh);
                blit_rgba8(&mut canvas, page_w, page_h, &resized, sw, sh, sx, sy);
            } else {
                let (fit_w, fit_h) = fit_dims_preserving_aspect(src_w, src_h, sw, sh);
                let resized = resize_rgba8_lanczos3(&src_rgba, src_w, src_h, fit_w, fit_h);
                let ox = sx + (sw.saturating_sub(fit_w)) / 2;
                let oy = sy + (sh.saturating_sub(fit_h)) / 2;
                blit_rgba8(&mut canvas, page_w, page_h, &resized, fit_w, fit_h, ox, oy);
                stroke_rect_rgba(
                    &mut canvas,
                    page_w,
                    page_h,
                    ox,
                    oy,
                    fit_w,
                    fit_h,
                    1,
                    keyline,
                );
            }
        }

        let jpeg_bytes = encode_rgba8_to_jpeg(page_w, page_h, &canvas, 92)?;
        pdf_pages.push(PdfPageImage {
            width_pt,
            height_pt,
            jpeg_bytes,
            img_w: page_w,
            img_h: page_h,
        });
    }

    let doc_title = if state.title.trim().is_empty() {
        "Photo Book"
    } else {
        state.title.trim()
    };
    write_multipage_pdf_checked(&pdf_pages, doc_title, output_path, &protected_sources)
        .map_err(|e| tr_format!("Failed to write book PDF: {0}", e))?;
    Ok(pdf_pages.len())
}
