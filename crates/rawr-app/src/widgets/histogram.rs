use crate::i18n::tr;
use crate::theme;
use egui::{
    Color32, CornerRadius, Pos2, Rect, Response, Sense, Shape, Stroke, StrokeKind, Ui, Vec2,
};
use rawr_gpu::GpuHistogram;

/// Draws the GPU-computed RGB + Luminance histogram with shadow/highlight clipping LEDs.
pub fn histogram_widget(
    ui: &mut Ui,
    hist: &GpuHistogram,
    show_clipping: &mut bool,
    height: f32,
) -> Response {
    let desired = Vec2::new(ui.available_width(), height);
    let (rect, response) = ui.allocate_exact_size(desired, Sense::click());

    if response.clicked() {
        *show_clipping = !*show_clipping;
    }
    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        painter.rect(
            rect,
            CornerRadius::same(5),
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
                Stroke::new(1.0, Color32::from_white_alpha(10)),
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

        paint_clipping_leds(painter, rect, hist, *show_clipping);
    }

    response.on_hover_text(tr_format!(
        "Click (or press J) to toggle clipping overlay\nShadows clipped: {0}%  |  Highlights clipped: {1}%",
        format_args!("{:.2}", hist.shadow_clip_pct),
        format_args!("{:.2}", hist.highlight_clip_pct)
    ))
}

fn paint_clipping_leds(painter: &egui::Painter, rect: Rect, hist: &GpuHistogram, overlay: bool) {
    // Keep the entire halo inside each of the Develop panel's 20-point hit areas.
    for (x, clipped_pct, color) in [
        (
            rect.left() + 10.0,
            hist.shadow_clip_pct,
            Color32::from_rgb(56, 189, 248),
        ),
        (
            rect.right() - 10.0,
            hist.highlight_clip_pct,
            Color32::from_rgb(248, 113, 113),
        ),
    ] {
        let center = Pos2::new(x, rect.top() + 10.0);
        painter.circle_filled(center, 7.5, theme::BG_DEEP);
        if clipped_pct > 0.1 {
            painter.circle_filled(center, 7.0, color.gamma_multiply(0.12));
            painter.circle_filled(center, 5.0, color.gamma_multiply(0.25));
            painter.circle_filled(center, 3.5, color);
        } else {
            painter.circle_filled(center, 3.5, theme::BORDER_SUBTLE);
        }
        if overlay {
            painter.circle_stroke(center, 6.5, Stroke::new(1.0, color.gamma_multiply(0.65)));
        }
    }
}
