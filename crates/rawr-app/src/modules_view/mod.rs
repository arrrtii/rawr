//! Specialized darkroom studio modules for `rawr`:
//! - **People**: Face clustering preview, naming confirmation, named-person grid & context actions.
//! - **Map**: Interactive pan/zoom equirectangular darkroom world map with continent polygons,
//!   pin clustering, hover thumbnail tooltips, manual GPS entry, and GPX tracklog import.
//! - **Print**: Live paper-ratio darkroom print preview, layout/paper/DPI/margin/border controls,
//!   pure-Rust Lanczos3 sheet compositor, and multi-page PDF / TIFF export.
//! - **Book**: Multi-page photo book builder with page strip, paper themes, slot assignment,
//!   live page preview, and multi-page PDF export.
//! - **Slideshow**: Full-canvas black backdrop with Ken Burns motion, crossfade, overlay HUD,
//!   and auto-advance playback.
//! - **Video & Tether**: Video clip trim card and live tethered capture HUD bar.

mod actions;
mod book;
mod book_export;
mod image_ops;
mod map;
mod map_canvas;
mod map_geo;
mod people;
mod print;
mod print_export;
mod print_types;
mod slideshow;
mod tether;
mod video;

#[cfg(test)]
mod tests;

pub use actions::ModulesAction;
pub use book::render_book_view;
#[cfg(test)]
pub use book_export::export_book_to_pdf;
pub use book_export::{
    BookPage, BookPageLayout, BookPaperTheme, BookViewState, export_book_to_pdf_with_loader,
};
pub use map::{MapViewState, render_map_view};
pub use people::{FaceClusterPreview, PeopleViewState, render_people_view};
pub use print::render_print_view;
pub use print_export::{
    PhotoRgbaLoader, compose_print_pages_pdf_with_loader, compose_print_sheet_rgba_with_loader,
    export_print_sheet_tiff_with_loader,
};
#[cfg(test)]
pub use print_export::{
    compose_print_pages_pdf, compose_print_sheet_rgba, export_print_sheet_tiff,
};
pub use print_types::{PaperSize, PrintBorder, PrintLayout, PrintTemplate, PrintViewState};
pub use slideshow::{SlideshowState, render_slideshow_view};
pub use tether::{TetherSessionState, render_tether_bar};
pub use video::{VideoPlayerState, render_video_panel};

const UV_FULL: egui::Rect = egui::Rect::from_min_max(egui::Pos2::ZERO, egui::Pos2::new(1.0, 1.0));
const COLOR_LIVE_GREEN: egui::Color32 = egui::Color32::from_rgb(34, 197, 94);
const COLOR_AMBER: egui::Color32 = egui::Color32::from_rgb(234, 179, 8);
const MAX_PRINT_EXPORT_LONG_EDGE: u32 = 2400;
