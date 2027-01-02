//! Custom photo-editor widgets: gradient-track darkroom sliders (with
//! double-click reset & drag-stop commit detection), live GPU RGB+Luma histogram,
//! interactive Fritsch-Carlson tone curve editor, 3-way color grading wheel, and
//! inline curation bar (flag, star rating, color label).

mod color_wheel;
mod curation;
pub(crate) mod eyedropper;
mod histogram;
mod slider;
#[cfg(test)]
mod tests;
mod tone_curve;

pub use color_wheel::color_wheel_widget;
pub use curation::{curation_bar, paint_five_point_star};
pub use histogram::histogram_widget;
pub use slider::{TrackStyle, darkroom_slider};
pub use tone_curve::tone_curve_editor;

use crate::theme;
use egui::{Color32, Pos2, Rect, Shape, Stroke, Ui, Vec2};

/// Outcome of rendering a darkroom slider or interactive graph so the caller can
/// update the live GPU shader immediately and commit an undo snapshot on release.
#[derive(Debug, Clone, Copy, Default)]
pub struct SliderResult {
    pub changed: bool,
    pub committed: bool,
}

/// Draw a single line inside a custom widget. Callers can expose elided text on hover.
pub fn paint_label(
    painter: &egui::Painter,
    rect: Rect,
    align: egui::Align2,
    label: &str,
    size: f32,
    color: Color32,
) -> bool {
    let mut job = egui::text::LayoutJob::simple_singleline(
        label.to_owned(),
        egui::FontId::proportional(size),
        color,
    );
    job.wrap = egui::text::TextWrapping::truncate_at_width(rect.width().max(1.0));
    let galley = painter.layout_job(job);
    let elided = galley.elided;
    let pos = align.align_size_within_rect(galley.size(), rect).min;
    painter.with_clip_rect(rect).galley(pos, galley, color);
    elided
}

/// Draw a down-facing disclosure arrow for an open section, or a right-facing one when closed.
pub fn paint_disclosure_triangle(
    painter: &egui::Painter,
    center: Pos2,
    size: f32,
    open: bool,
    color: Color32,
) {
    let half = size * 0.5;
    let depth = size * 0.35;
    let points = if open {
        vec![
            center + Vec2::new(-half, -depth),
            center + Vec2::new(half, -depth),
            center + Vec2::new(0.0, depth),
        ]
    } else {
        vec![
            center + Vec2::new(-depth, -half),
            center + Vec2::new(depth, 0.0),
            center + Vec2::new(-depth, half),
        ]
    };
    painter.add(Shape::convex_polygon(points, color, Stroke::NONE));
}

/// Clean section header inside the Develop inspector.
pub fn section_header(ui: &mut Ui, title: &str) {
    egui::Frame::new()
        .fill(theme::BG_CARD)
        .corner_radius(egui::CornerRadius::same(5))
        .inner_margin(egui::Margin::symmetric(6, 3))
        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            let title = egui::RichText::new(title)
                .size(11.5)
                .strong()
                .color(theme::TEXT_PRIMARY);
            ui.add(egui::Label::new(title).halign(egui::Align::Min).truncate());
        });
}

pub(super) fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let mix = |c0: u8, c1: u8| -> u8 { (c0 as f32 * (1.0 - t) + c1 as f32 * t).round() as u8 };
    Color32::from_rgb(mix(a.r(), b.r()), mix(a.g(), b.g()), mix(a.b(), b.b()))
}
