//! Interactive 5-zone RGB/Luma and split SDR/HDR histogram widget with
//! direct horizontal drag exposure/tonal adjustments.

use super::state::{DevelopPanelOutput, DevelopPanelState};
use crate::i18n::tr;
use crate::theme;
use crate::widgets;
use egui::{Color32, CornerRadius, Pos2, Rect, Sense, Stroke, StrokeKind, Ui, Vec2};
use rawr_core::EditRecipe;
use rawr_gpu::{GpuHistogram, OverlayOptions};

/// Maps a normalized horizontal position `t` in `0.0..=1.0` across the histogram
/// into 5 darkroom tonal zones:
/// `0 = Blacks`, `1 = Shadows`, `2 = Exposure`, `3 = Highlights`, `4 = Whites`.
pub(super) fn histogram_zone_from_t(t: f32) -> u8 {
    if t < 0.15 {
        0
    } else if t < 0.35 {
        1
    } else if t < 0.65 {
        2
    } else if t < 0.85 {
        3
    } else {
        4
    }
}

/// Returns the normalized `[start, end]` horizontal range of a histogram tonal zone.
fn histogram_zone_bounds(zone: u8) -> (f32, f32) {
    match zone {
        0 => (0.00, 0.15),
        1 => (0.15, 0.35),
        2 => (0.35, 0.65),
        3 => (0.65, 0.85),
        _ => (0.85, 1.00),
    }
}

/// Formats the inline histogram zone readout label (e.g. `"Exposure  +0.45 EV"` or `"Shadows  +18"`).
pub(super) fn histogram_zone_readout(zone: u8, recipe: &EditRecipe) -> String {
    match zone {
        0 => {
            let v = recipe.blacks;
            let sign = if v > 0.05 { "+" } else { "" };
            tr_format!("Blacks  {0}{1}", sign, format_args!("{:.0}", v))
        }
        1 => {
            let v = recipe.shadows;
            let sign = if v > 0.05 { "+" } else { "" };
            tr_format!("Shadows  {0}{1}", sign, format_args!("{:.0}", v))
        }
        2 => {
            let v = recipe.exposure;
            let sign = if v > 0.0005 { "+" } else { "" };
            tr_format!("Exposure  {0}{1} EV", sign, format_args!("{:.2}", v))
        }
        3 => {
            let v = recipe.highlights;
            let sign = if v > 0.05 { "+" } else { "" };
            tr_format!("Highlights  {0}{1}", sign, format_args!("{:.0}", v))
        }
        _ => {
            let v = recipe.whites;
            let sign = if v > 0.05 { "+" } else { "" };
            tr_format!("Whites  {0}{1}", sign, format_args!("{:.0}", v))
        }
    }
}

/// Applies a horizontal drag delta (in pixels) over histogram width `hist_w` to the given tonal zone.
/// Returns `true` if the recipe parameter changed.
pub(super) fn apply_histogram_zone_drag(
    recipe: &mut EditRecipe,
    zone: u8,
    dx: f32,
    hist_w: f32,
) -> bool {
    if dx.abs() <= f32::EPSILON {
        return false;
    }
    let w = hist_w.max(160.0);
    let (field, lo, hi, scale) = match zone {
        0 => (&mut recipe.blacks, -100.0, 100.0, 200.0 / w),
        1 => (&mut recipe.shadows, -100.0, 100.0, 200.0 / w),
        2 => (&mut recipe.exposure, -5.0, 5.0, 4.0 / w),
        3 => (&mut recipe.highlights, -100.0, 100.0, 200.0 / w),
        _ => (&mut recipe.whites, -100.0, 100.0, 200.0 / w),
    };
    let next = (*field + dx * scale).clamp(lo, hi);
    if (next - *field).abs() > 1e-5 {
        *field = next;
        true
    } else {
        false
    }
}

/// Resets a histogram tonal zone parameter back to `0.0`.
/// Returns `true` if the parameter was non-zero and got reset.
pub(super) fn reset_histogram_zone(recipe: &mut EditRecipe, zone: u8) -> bool {
    let field = match zone {
        0 => &mut recipe.blacks,
        1 => &mut recipe.shadows,
        2 => &mut recipe.exposure,
        3 => &mut recipe.highlights,
        _ => &mut recipe.whites,
    };
    if field.abs() > 1e-4 {
        *field = 0.0;
        true
    } else {
        false
    }
}

/// Renders the split SDR (left 75%) + HDR Headroom `+0..+4 EV` (right 25%) histogram canvas
/// when `recipe.hdr_edit` is enabled. Returns `(full_rect, sdr_inner, hdr_inner)`.
fn draw_hdr_split_histogram(
    ui: &mut Ui,
    hist: &GpuHistogram,
    show_clipping: bool,
) -> (Rect, Rect, Rect) {
    let desired = Vec2::new(ui.available_width(), 108.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let inner = rect.shrink2(Vec2::new(6.0, 8.0));
    let divider_x = inner.left() + inner.width() * 0.75;
    let sdr_inner = Rect::from_min_max(
        inner.left_top(),
        Pos2::new((divider_x - 2.0).max(inner.left() + 1.0), inner.bottom()),
    );
    let hdr_inner = Rect::from_min_max(
        Pos2::new((divider_x + 2.0).min(inner.right() - 1.0), inner.top()),
        inner.right_bottom(),
    );

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        painter.rect(
            rect,
            CornerRadius::same(5),
            theme::BG_DEEP,
            Stroke::new(1.0, theme::BORDER_HAIRLINE),
            StrokeKind::Inside,
        );

        // Subtle distinct backdrop for the right-hand HDR Headroom (+0..+4 EV) zone
        let hdr_bg_rect = Rect::from_min_max(
            Pos2::new(divider_x, rect.top() + 1.0),
            Pos2::new(rect.right() - 1.0, rect.bottom() - 1.0),
        );
        painter.rect_filled(
            hdr_bg_rect,
            CornerRadius {
                nw: 0,
                sw: 0,
                ne: 5,
                se: 5,
            },
            Color32::from_rgba_unmultiplied(36, 40, 52, 64),
        );

        let sdr_w = sdr_inner.width().max(1.0);
        let hdr_w = hdr_inner.width().max(1.0);
        let h = inner.height().max(1.0);

        // Subtle SDR exposure zone guide lines (Blacks | Shadows | Midtones | Highlights | Whites)
        for i in 1..4 {
            let x = sdr_inner.left() + sdr_w * (i as f32 / 4.0);
            painter.line_segment(
                [Pos2::new(x, inner.top()), Pos2::new(x, inner.bottom())],
                Stroke::new(0.75, Color32::from_white_alpha(14)),
            );
        }

        // 4-stop HDR visualization palette: +1 Cyan, +2 Green, +3 Yellow, +4 Red
        let stop_colors: [(Color32, Color32, &str); 4] = [
            (
                Color32::from_rgba_unmultiplied(34, 211, 238, 86),
                Color32::from_rgba_unmultiplied(34, 211, 238, 225),
                "+1",
            ),
            (
                Color32::from_rgba_unmultiplied(74, 222, 128, 86),
                Color32::from_rgba_unmultiplied(74, 222, 128, 225),
                "+2",
            ),
            (
                Color32::from_rgba_unmultiplied(250, 204, 21, 90),
                Color32::from_rgba_unmultiplied(250, 204, 21, 230),
                "+3",
            ),
            (
                Color32::from_rgba_unmultiplied(248, 113, 113, 96),
                Color32::from_rgba_unmultiplied(248, 113, 113, 235),
                "+4",
            ),
        ];

        // Subtle vertical stop dividers + crisp top/bottom tick marks for +1..+4 EV
        for q in 1..4 {
            let x = hdr_inner.left() + hdr_w * (q as f32 / 4.0);
            painter.line_segment(
                [Pos2::new(x, inner.top()), Pos2::new(x, inner.bottom())],
                Stroke::new(0.75, Color32::from_white_alpha(16)),
            );
            painter.line_segment(
                [
                    Pos2::new(x, rect.top() + 1.0),
                    Pos2::new(x, rect.top() + 4.5),
                ],
                Stroke::new(0.9, Color32::from_white_alpha(52)),
            );
            painter.line_segment(
                [
                    Pos2::new(x, rect.bottom() - 4.5),
                    Pos2::new(x, rect.bottom() - 1.0),
                ],
                Stroke::new(0.9, Color32::from_white_alpha(52)),
            );
        }

        if hist.total_pixels > 0 {
            let sdr_peak = (hist.scale_peak as f32).max(1.0);

            let draw_sdr_channel = |bins: &[u32; 256], fill: Color32, stroke_col: Color32| {
                let mut pts = Vec::with_capacity(256);
                let step = sdr_w / 255.0;
                for (i, &count) in bins.iter().enumerate() {
                    let norm = (count as f32 / sdr_peak).sqrt().min(1.0);
                    let x = sdr_inner.left() + i as f32 * step;
                    let y = sdr_inner.bottom() - norm * h;
                    pts.push(Pos2::new(x, y));

                    if count > 0 {
                        painter.line_segment(
                            [Pos2::new(x, sdr_inner.bottom()), Pos2::new(x, y)],
                            Stroke::new(step.max(1.0), fill),
                        );
                    }
                }
                painter.add(egui::Shape::line(pts, Stroke::new(1.1, stroke_col)));
            };

            draw_sdr_channel(
                &hist.luma,
                Color32::from_rgba_unmultiplied(185, 185, 195, 42),
                Color32::from_rgba_unmultiplied(210, 210, 220, 120),
            );
            draw_sdr_channel(
                &hist.r,
                Color32::from_rgba_unmultiplied(239, 68, 68, 52),
                Color32::from_rgba_unmultiplied(248, 113, 113, 190),
            );
            draw_sdr_channel(
                &hist.g,
                Color32::from_rgba_unmultiplied(34, 197, 94, 52),
                Color32::from_rgba_unmultiplied(74, 222, 128, 190),
            );
            draw_sdr_channel(
                &hist.b,
                Color32::from_rgba_unmultiplied(59, 130, 246, 56),
                Color32::from_rgba_unmultiplied(96, 165, 250, 200),
            );

            // Plot 64 HDR headroom bins (+0..+4 EV) normalized cleanly against histogram peak
            let hdr_peak = hist.hdr_bins.iter().copied().max().unwrap_or(0);
            let hdr_norm_peak = (hist.scale_peak as f32).max(hdr_peak as f32).max(1.0);
            let hdr_step = hdr_w / 63.0;

            for (q, &(fill_col, stroke_col, _)) in stop_colors.iter().enumerate() {
                let start_bin = q * 16;
                let end_bin = start_bin + 16;
                let mut pts = Vec::with_capacity(17);

                if q > 0 {
                    let prev_i = start_bin - 1;
                    let prev_count = hist.hdr_bins[prev_i];
                    let prev_norm = (prev_count as f32 / hdr_norm_peak).sqrt().min(1.0);
                    let px = hdr_inner.left() + prev_i as f32 * hdr_step;
                    let py = if prev_count > 0 {
                        (hdr_inner.bottom() - prev_norm * h).min(hdr_inner.bottom() - 1.5)
                    } else {
                        hdr_inner.bottom()
                    };
                    pts.push(Pos2::new(px, py));
                }

                for (i, &count) in hist
                    .hdr_bins
                    .iter()
                    .enumerate()
                    .take(end_bin)
                    .skip(start_bin)
                {
                    let norm = (count as f32 / hdr_norm_peak).sqrt().min(1.0);
                    let x = hdr_inner.left() + i as f32 * hdr_step;
                    let y = if count > 0 {
                        (hdr_inner.bottom() - norm * h).min(hdr_inner.bottom() - 1.5)
                    } else {
                        hdr_inner.bottom()
                    };
                    pts.push(Pos2::new(x, y));

                    if count > 0 {
                        painter.line_segment(
                            [Pos2::new(x, hdr_inner.bottom()), Pos2::new(x, y)],
                            Stroke::new(hdr_step.max(1.2), fill_col),
                        );
                    }
                }
                painter.add(egui::Shape::line(pts, Stroke::new(1.15, stroke_col)));
            }
        } else {
            painter.text(
                sdr_inner.center(),
                egui::Align2::CENTER_CENTER,
                tr("No image loaded"),
                egui::FontId::proportional(11.5),
                theme::TEXT_MUTED,
            );
        }

        // Crisp vertical hairline divider separating SDR | HDR
        painter.line_segment(
            [
                Pos2::new(divider_x, rect.top() + 1.0),
                Pos2::new(divider_x, rect.bottom() - 1.0),
            ],
            Stroke::new(1.0, Color32::from_white_alpha(64)),
        );
        painter.text(
            Pos2::new(divider_x - 3.5, rect.top() + 1.5),
            egui::Align2::RIGHT_TOP,
            "SDR",
            egui::FontId::monospace(7.5),
            Color32::from_white_alpha(96),
        );
        painter.text(
            Pos2::new(divider_x + 3.5, rect.top() + 1.5),
            egui::Align2::LEFT_TOP,
            "HDR",
            egui::FontId::monospace(7.5),
            Color32::from_rgb(245, 158, 11),
        );

        // Tiny crisp +1, +2, +3, +4 stop labels along the bottom edge of the HDR zone
        for (q, &(_, stroke_col, tick_label)) in stop_colors.iter().enumerate() {
            let cx = hdr_inner.left() + hdr_w * ((q as f32 + 0.5) / 4.0);
            painter.text(
                Pos2::new(cx, rect.bottom() - 0.5),
                egui::Align2::CENTER_BOTTOM,
                tick_label,
                egui::FontId::monospace(7.5),
                stroke_col.gamma_multiply(0.85),
            );
        }

        // Shadow & highlight clipping indicator dots in top corners
        let shadow_color = if hist.shadow_clip_pct > 0.1 {
            Color32::from_rgb(59, 130, 246)
        } else {
            Color32::from_white_alpha(28)
        };
        let highlight_color = if hist.highlight_clip_pct > 0.1 {
            Color32::from_rgb(239, 68, 68)
        } else {
            Color32::from_white_alpha(28)
        };
        painter.circle_filled(
            Pos2::new(rect.left() + 9.0, rect.top() + 9.0),
            3.5,
            shadow_color,
        );
        painter.circle_filled(
            Pos2::new(rect.right() - 9.0, rect.top() + 9.0),
            3.5,
            highlight_color,
        );

        if show_clipping {
            painter.rect_stroke(
                rect,
                CornerRadius::same(2),
                Stroke::new(1.2, Color32::from_rgb(239, 68, 68)),
                StrokeKind::Inside,
            );
        }
    }

    (rect, sdr_inner, hdr_inner)
}

pub(super) fn render_interactive_histogram(
    ui: &mut Ui,
    state: &mut DevelopPanelState,
    recipe: &mut EditRecipe,
    hist: &GpuHistogram,
    overlays: &mut OverlayOptions,
    out: &mut DevelopPanelOutput,
    plot_height: f32,
) {
    let (rect, sdr_inner) = if recipe.hdr_edit {
        let (rect, sdr_inner, _hdr_inner) =
            draw_hdr_split_histogram(ui, hist, overlays.show_clipping);
        (rect, sdr_inner)
    } else {
        // Render base GPU RGB+Luma histogram using a shadow copy of `show_clipping` so our
        // interactive overlay cleanly disambiguates zone drags/double-clicks from clipping toggles.
        let mut display_clipping = overlays.show_clipping;
        let hist_resp = widgets::histogram_widget(ui, hist, &mut display_clipping, plot_height);
        let rect = hist_resp.rect;
        let inner = rect.shrink2(Vec2::new(6.0, 8.0));
        (rect, inner)
    };
    let w = sdr_inner.width().max(1.0);

    let drag_resp = ui.interact(
        rect,
        ui.make_persistent_id("rawr_histogram_direct_drag"),
        Sense::click_and_drag(),
    );

    let hdr_edit = recipe.hdr_edit;
    let in_sdr_region = |pos: Pos2| -> bool { !hdr_edit || pos.x <= sdr_inner.right() + 2.0 };
    let pos_to_zone = |pos: Pos2| -> u8 {
        let t = ((pos.x - sdr_inner.left()) / w).clamp(0.0, 1.0);
        histogram_zone_from_t(t)
    };
    let in_clip_corner = |pos: Pos2| -> bool {
        pos.y <= rect.top() + 20.0 && (pos.x <= rect.left() + 20.0 || pos.x >= rect.right() - 20.0)
    };

    if drag_resp.double_clicked() {
        if let Some(pos) = drag_resp.interact_pointer_pos()
            && !in_clip_corner(pos)
            && in_sdr_region(pos)
        {
            let zone = pos_to_zone(pos);
            if reset_histogram_zone(recipe, zone) {
                out.changed = true;
                out.committed = true;
            }
        }
        state.histogram_drag_zone = None;
    } else {
        if drag_resp.drag_started()
            && let Some(pos) = drag_resp.interact_pointer_pos()
            && !in_clip_corner(pos)
            && in_sdr_region(pos)
        {
            state.histogram_drag_zone = Some(pos_to_zone(pos));
        }

        if drag_resp.dragged() {
            if state.histogram_drag_zone.is_none()
                && let Some(pos) = drag_resp.interact_pointer_pos()
                && !in_clip_corner(pos)
                && in_sdr_region(pos)
            {
                state.histogram_drag_zone = Some(pos_to_zone(pos));
            }
            if let Some(zone) = state.histogram_drag_zone {
                let dx = drag_resp.drag_delta().x;
                if apply_histogram_zone_drag(recipe, zone, dx, w) {
                    out.changed = true;
                }
            }
        }

        if drag_resp.drag_stopped() && state.histogram_drag_zone.take().is_some() {
            out.committed = true;
        }

        if drag_resp.clicked()
            && let Some(pos) = drag_resp.interact_pointer_pos()
            && in_clip_corner(pos)
        {
            overlays.show_clipping = !overlays.show_clipping;
            out.overlays_changed = true;
        }
    }

    let hovered_zone = drag_resp.hover_pos().and_then(|pos| {
        if in_clip_corner(pos) || !in_sdr_region(pos) {
            None
        } else {
            Some(pos_to_zone(pos))
        }
    });
    let active_zone = state.histogram_drag_zone.or(hovered_zone);

    if let Some(zone) = active_zone
        && ui.is_rect_visible(rect)
    {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        let painter = ui.painter();
        let (z0, z1) = histogram_zone_bounds(zone);
        let zone_rect = Rect::from_min_max(
            Pos2::new(sdr_inner.left() + z0 * w, rect.top() + 1.0),
            Pos2::new(sdr_inner.left() + z1 * w, rect.bottom() - 1.0),
        );
        let is_dragging = state.histogram_drag_zone.is_some();
        let fill_alpha = if is_dragging { 30 } else { 16 };
        painter.rect_filled(
            zone_rect,
            CornerRadius::ZERO,
            Color32::from_white_alpha(fill_alpha),
        );
        let edge_stroke = Stroke::new(
            0.8,
            Color32::from_white_alpha(if is_dragging { 48 } else { 24 }),
        );
        painter.line_segment([zone_rect.left_top(), zone_rect.left_bottom()], edge_stroke);
        painter.line_segment(
            [zone_rect.right_top(), zone_rect.right_bottom()],
            edge_stroke,
        );

        // Compact inline overlay label inside top-left of histogram (clear of shadow clip dot)
        let label = histogram_zone_readout(zone, recipe);
        let font = egui::FontId::monospace(10.0);
        let text_col = if is_dragging {
            Color32::WHITE
        } else {
            theme::TEXT_PRIMARY
        };
        let galley = painter.layout_no_wrap(label, font, text_col);
        let pill_min = Pos2::new(rect.left() + 17.0, rect.top() + 4.0);
        let pill_rect = Rect::from_min_size(
            pill_min,
            Vec2::new(galley.size().x + 10.0, galley.size().y + 4.0),
        );
        painter.rect(
            pill_rect,
            CornerRadius::same(4),
            Color32::from_rgba_unmultiplied(16, 16, 20, 210),
            Stroke::new(0.75, Color32::from_white_alpha(32)),
            StrokeKind::Inside,
        );
        painter.galley(
            Pos2::new(pill_min.x + 5.0, pill_min.y + 2.0),
            galley,
            text_col,
        );
    }

    let hover_text = if recipe.hdr_edit {
        let hdr_pixels: u64 = hist.hdr_bins.iter().map(|&c| c as u64).sum();
        let hdr_pct = if hist.total_pixels > 0 {
            (hdr_pixels as f32 / hist.total_pixels as f32) * 100.0
        } else {
            0.0
        };
        tr_format!(
            "Drag SDR region (left) horizontally to adjust Blacks / Shadows / Exposure / Highlights / Whites | Double-click to reset\nClick corner dots (or press J) to toggle clipping overlay\nShadows clipped: {0}%  |  Highlights clipped: {1}%\nHDR Headroom (+0..+4 EV): {2}% pixels above SDR white (+1 Cyan, +2 Green, +3 Yellow, +4 Red)",
            format_args!("{:.2}", hist.shadow_clip_pct),
            format_args!("{:.2}", hist.highlight_clip_pct),
            format_args!("{:.2}", hdr_pct)
        )
    } else {
        tr_format!(
            "Drag horizontally to adjust Blacks / Shadows / Exposure / Highlights / Whites | Double-click to reset\nClick corner dots (or press J) to toggle clipping overlay\nShadows clipped: {0}%  |  Highlights clipped: {1}%",
            format_args!("{:.2}", hist.shadow_clip_pct),
            format_args!("{:.2}", hist.highlight_clip_pct)
        )
    };
    drag_resp.on_hover_text(hover_text);
}
