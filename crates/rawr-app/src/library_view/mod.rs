//! Library Grid, Folder Browser, Filter/Sort Bar, Bottom Filmstrip, and Side-by-Side
//! Compare View for `rawr` (Phase 1 fast culling & folder-first catalog workflow).

mod actions;
mod chrome;
mod compare_survey;
mod filmstrip;
mod filter_bar;
mod grid;
mod grid_card;
mod metadata_panel;
mod quick_develop;
mod sidebar;
mod sidebar_collections;
mod sidebar_folders;
mod thumbs;
mod types;

#[cfg(test)]
mod tests;

pub use actions::LibraryAction;
pub use compare_survey::{render_compare_view, render_survey_view};
#[cfg_attr(
    not(test),
    allow(unused_imports, reason = "Single-selection filmstrip API")
)]
pub use filmstrip::render_filmstrip_bar;
pub use filmstrip::render_filmstrip_bar_with_filter;
pub use filter_bar::render_dam_filter_bar;
pub use grid::render_dam_grid;
pub use metadata_panel::{MetadataPanelState, render_library_right_panel};
pub use sidebar::{LibrarySidebarState, render_studio_sidebar};
pub use thumbs::ThumbnailTextureStore;
pub use types::{LibraryViewState, PainterMode, QuickDevelopOp, WorkspaceMode};

use crate::theme;
use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use std::path::{Path, PathBuf};

const COLOR_PICKED: Color32 = Color32::from_rgb(34, 197, 94);
const COLOR_REJECTED: Color32 = Color32::from_rgb(239, 68, 68);
const COLOR_STAR_ON: Color32 = theme::ACCENT_COPPER;
const COLOR_LOCK_AMBER: Color32 = Color32::from_rgb(217, 119, 6);

const UV_FULL: Rect = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
/// Maximum number of Library/Filmstrip/Compare thumbnail textures kept resident in GPU memory.
pub const MAX_THUMBNAIL_TEXTURES: usize = 300;

fn draw_corner_badge(painter: &egui::Painter, top_left: Pos2, text: &str, color: Color32) {
    let rect = Rect::from_min_size(top_left, Vec2::new(18.0, 18.0));
    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_black_alpha(185));
    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, color),
        StrokeKind::Inside,
    );
    painter.text(
        rect.center(),
        Align2::CENTER_CENTER,
        text,
        FontId::proportional(11.0),
        color,
    );
}

fn aspect_fit_rect(container: Rect, content_size: Vec2) -> Rect {
    if content_size.x <= 0.0 || content_size.y <= 0.0 {
        return container;
    }
    let scale = (container.width() / content_size.x).min(container.height() / content_size.y);
    let fitted = content_size * scale.max(0.001);
    Rect::from_center_size(container.center(), fitted)
}

fn format_file_size(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.1} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.0} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

fn selection_changed(ui: &egui::Ui, id: &str, path: Option<&Path>) -> bool {
    let key = ui.make_persistent_id(id);
    ui.data_mut(|d| {
        let old = d.get_temp::<PathBuf>(key);
        if old.as_deref() == path {
            return false;
        }
        if let Some(path) = path {
            d.insert_temp(key, path.to_owned());
        } else {
            d.remove::<PathBuf>(key);
        }
        true
    })
}

fn rating_button(ui: &mut egui::Ui, active: bool) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(16., 20.), Sense::click());
    let tint = if active {
        COLOR_STAR_ON
    } else if response.hovered() {
        theme::TEXT_PRIMARY
    } else {
        theme::TEXT_MUTED
    };
    crate::widgets::paint_five_point_star(ui.painter(), rect.center(), 6., tint, active);
    response
}
