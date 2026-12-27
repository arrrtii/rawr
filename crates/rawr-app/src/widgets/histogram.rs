use super::paint_disclosure_triangle;
use crate::i18n::tr;
use crate::theme;
use egui::{
    Color32, CornerRadius, Pos2, Rect, Response, Sense, Shape, Stroke, StrokeKind, Ui, Vec2,
};
use rawr_gpu::GpuHistogram;

/// Draws the GPU-computed RGB + Luminance histogram with shadow/highlight clipping triangles.
pub fn histogram_widget(ui: &mut Ui, hist: &GpuHistogram, show_clipping: &mut bool) -> Response {
    let desired = Vec2::new(ui.available_width(), 96.0);
    let (rect, response) = ui.allocate_exact_size(desired, Sense::click());

    if response.clicked() {
        *show_clipping = !*show_clipping;
    }
    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        painter.rect(
            rect,
            CornerRadius::same(2),
            theme::BG_DEEP,
            Stroke::new(1.0, theme::BORDER_HAIRLINE),
            StrokeKind::Inside,
        );

        let inner = rect.shrink2(Vec2::new(6.0, 8.0));
        let w = inner.width();
        let h = inner.height();

        // Subtle exposure zone guide lines (Blacks | Shadows | Midtones | Highlights | Whites)
        for i in 1..5 {
            let x = inner.left() + w * (i as f32 / 5.0);
            painter.line_segment(
                [Pos2::new(x, inner.top()), Pos2::new(x, inner.bottom())],
                Stroke::new(1.0, Color32::from_white_alpha(14)),
            );
        }

        if hist.total_pixels > 0 {
            let peak = (hist.scale_peak as f32).max(1.0);

            let draw_channel = |bins: &[u32; 256], fill: Color32, stroke_col: Color32| {
                let mut pts = Vec::with_capacity(256);
                let step = w / 255.0;
                for (i, &count) in bins.iter().enumerate() {
                    let norm = (count as f32 / peak).sqrt().min(1.0);
                    let x = inner.left() + i as f32 * step;
                    let y = inner.bottom() - norm * h;
                    pts.push(Pos2::new(x, y));

                    // Translucent vertical fill bar per bin
                    if count > 0 {
                        painter.line_segment(
                            [Pos2::new(x, inner.bottom()), Pos2::new(x, y)],
                            Stroke::new(step.max(1.0), fill),
                        );
                    }
                }
                painter.add(Shape::line(pts, Stroke::new(1.1, stroke_col)));
            };

            draw_channel(
                &hist.luma,
                Color32::from_rgba_unmultiplied(185, 185, 185, 42),
                Color32::from_rgba_unmultiplied(210, 210, 210, 120),
            );
            draw_channel(
                &hist.r,
                Color32::from_rgba_unmultiplied(239, 68, 68, 52),
                Color32::from_rgba_unmultiplied(248, 113, 113, 190),
            );
            draw_channel(
                &hist.g,
                Color32::from_rgba_unmultiplied(34, 197, 94, 52),
                Color32::from_rgba_unmultiplied(74, 222, 128, 190),
            );
            draw_channel(
                &hist.b,
                Color32::from_rgba_unmultiplied(59, 130, 246, 56),
                Color32::from_rgba_unmultiplied(96, 165, 250, 200),
            );
        } else {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                tr("No image loaded"),
                egui::FontId::proportional(11.5),
                theme::TEXT_MUTED,
            );
        }

        // Keep both buttons inside the Develop panel's 20-point clipping hit areas.
        for (x, clipped, color, shadows) in [
            (
                rect.left() + 10.0,
                hist.shadow_clip_pct,
                Color32::from_rgb(74, 222, 128),
                true,
            ),
            (
                rect.right() - 10.0,
                hist.highlight_clip_pct,
                Color32::from_rgb(248, 113, 113),
                false,
            ),
        ] {
            let center = Pos2::new(x, rect.top() + 10.0);
            let button = Rect::from_center_size(center, Vec2::splat(14.0));
            let border = if *show_clipping {
                theme::TEXT_MUTED
            } else {
                theme::BORDER_SUBTLE
            };
            painter.rect(
                button,
                CornerRadius::same(1),
                Color32::from_gray(18),
                Stroke::new(1.0, border),
                StrokeKind::Inside,
            );
            let fill = if clipped > 0.1 {
                color
            } else if *show_clipping {
                Color32::WHITE
            } else {
                Color32::from_gray(112)
            };
            if shadows {
                paint_disclosure_triangle(painter, center, 8.0, true, fill);
            } else {
                painter.add(Shape::convex_polygon(
                    vec![
                        center + Vec2::new(0.0, -2.8),
                        center + Vec2::new(4.0, 2.8),
                        center + Vec2::new(-4.0, 2.8),
                    ],
                    fill,
                    Stroke::NONE,
                ));
            }
        }
    }

    response.on_hover_text(tr_format!(
        "Click (or press J) to toggle clipping overlay\nShadows clipped: {0}%  |  Highlights clipped: {1}%",
        format_args!("{:.2}", hist.shadow_clip_pct),
        format_args!("{:.2}", hist.highlight_clip_pct)
    ))
}
