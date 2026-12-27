use super::SliderResult;
use crate::i18n::tr;
use crate::theme;
use egui::{Color32, CornerRadius, Pos2, Sense, Shape, Stroke, StrokeKind, Ui, Vec2};
use rawr_core::ToneCurveSettings;

/// Interactive 170px-tall darkroom square tone curve editor with 4x4 grid,
/// diagonal baseline, and Fritsch-Carlson monotone cubic spline preview.
///
/// - Click empty area to add a control point
/// - Drag any point to adjust (endpoints stay clamped to `x = 0.0` and `x = 1.0`)
/// - Right-click or double-click an interior point to remove it
pub fn tone_curve_editor(
    ui: &mut Ui,
    points: &mut Vec<[f32; 2]>,
    stroke_color: Color32,
) -> SliderResult {
    let mut changed = false;
    let mut committed = false;

    // Guarantee valid sorted control points with anchored endpoints
    if points.len() < 2 {
        *points = vec![[0.0, 0.0], [1.0, 1.0]];
        changed = true;
    }
    points.sort_by(|a, b| a[0].total_cmp(&b[0]));
    points[0][0] = 0.0;
    let last_i = points.len() - 1;
    points[last_i][0] = 1.0;

    let side = ui.available_width().clamp(120.0, 170.0);
    let pad_left = ((ui.available_width() - side) * 0.5).max(0.0);

    ui.horizontal(|ui| {
        if pad_left > 0.0 {
            ui.add_space(pad_left);
        }

        let (rect, response) = ui.allocate_exact_size(Vec2::splat(side), Sense::click_and_drag());
        let inner = rect.shrink(8.0);
        let w = inner.width().max(1.0);
        let h = inner.height().max(1.0);

        let to_screen = |pt: [f32; 2]| -> Pos2 {
            Pos2::new(
                inner.left() + pt[0].clamp(0.0, 1.0) * w,
                inner.bottom() - pt[1].clamp(0.0, 1.0) * h,
            )
        };
        let from_screen = |pos: Pos2| -> [f32; 2] {
            [
                ((pos.x - inner.left()) / w).clamp(0.0, 1.0),
                ((inner.bottom() - pos.y) / h).clamp(0.0, 1.0),
            ]
        };

        let hit_radius = 11.0;
        let find_hit = |pts: &[[f32; 2]], pos: Pos2| -> Option<usize> {
            let mut best: Option<(usize, f32)> = None;
            for (i, &p) in pts.iter().enumerate() {
                let dist = to_screen(p).distance(pos);
                if dist <= hit_radius && best.is_none_or(|(_, d)| dist < d) {
                    best = Some((i, dist));
                }
            }
            best.map(|(i, _)| i)
        };

        let drag_id = response.id.with("tone_curve_active_pt");
        let mut active_idx: Option<usize> = ui
            .ctx()
            .data(|d| d.get_temp::<Option<usize>>(drag_id))
            .flatten();
        if let Some(idx) = active_idx
            && idx >= points.len()
        {
            active_idx = None;
        }

        // Right-click or double-click removes an interior point (or resets an endpoint's Y)
        if (response.secondary_clicked() || response.double_clicked())
            && let Some(pos) = response.interact_pointer_pos()
            && let Some(idx) = find_hit(points, pos)
        {
            if idx > 0 && idx + 1 < points.len() {
                points.remove(idx);
                active_idx = None;
                changed = true;
                committed = true;
            } else if response.double_clicked() {
                let default_y = if idx == 0 { 0.0 } else { 1.0 };
                if (points[idx][1] - default_y).abs() > 1e-4 {
                    points[idx][1] = default_y;
                    changed = true;
                    committed = true;
                }
            }
        } else if response.drag_started()
            && let Some(pos) = response.interact_pointer_pos()
        {
            if let Some(idx) = find_hit(points, pos) {
                active_idx = Some(idx);
            } else if rect.contains(pos) && points.len() < 16 {
                let mut uv = from_screen(pos);
                uv[0] = uv[0].clamp(0.02, 0.98);
                // Avoid duplicate x coordinates
                if points.iter().all(|p| (p[0] - uv[0]).abs() > 0.015) {
                    points.push(uv);
                    points.sort_by(|a, b| a[0].total_cmp(&b[0]));
                    if let Some(new_idx) = points
                        .iter()
                        .position(|p| (p[0] - uv[0]).abs() < 1e-5 && (p[1] - uv[1]).abs() < 1e-5)
                    {
                        active_idx = Some(new_idx);
                    }
                    changed = true;
                }
            }
        } else if response.clicked()
            && let Some(pos) = response.interact_pointer_pos()
            && find_hit(points, pos).is_none()
            && rect.contains(pos)
            && points.len() < 16
        {
            let mut uv = from_screen(pos);
            uv[0] = uv[0].clamp(0.02, 0.98);
            if points.iter().all(|p| (p[0] - uv[0]).abs() > 0.015) {
                points.push(uv);
                points.sort_by(|a, b| a[0].total_cmp(&b[0]));
                changed = true;
                committed = true;
            }
        }

        if response.dragged()
            && let Some(idx) = active_idx
            && idx < points.len()
            && let Some(pos) = response.interact_pointer_pos()
        {
            let uv = from_screen(pos);
            let last = points.len() - 1;
            let next_pt = if idx == 0 {
                [0.0, uv[1]]
            } else if idx == last {
                [1.0, uv[1]]
            } else {
                let min_x = (points[idx - 1][0] + 0.015).min(0.985);
                let max_x = (points[idx + 1][0] - 0.015).max(min_x);
                [uv[0].clamp(min_x, max_x), uv[1]]
            };

            if (points[idx][0] - next_pt[0]).abs() > 1e-5
                || (points[idx][1] - next_pt[1]).abs() > 1e-5
            {
                points[idx] = next_pt;
                changed = true;
            }
        }

        if response.drag_stopped() {
            if active_idx.is_some() {
                committed = true;
            }
            active_idx = None;
        }

        ui.ctx()
            .data_mut(|d| d.insert_temp::<Option<usize>>(drag_id, active_idx));

        if ui.is_rect_visible(rect) {
            let painter = ui.painter();

            // Darkroom frame
            painter.rect(
                rect,
                CornerRadius::same(6),
                theme::BG_CANVAS,
                Stroke::new(1.0, theme::BORDER_HAIRLINE),
                StrokeKind::Inside,
            );

            // 4x4 subtle tonal grid
            let grid_stroke = Stroke::new(0.75, Color32::from_white_alpha(16));
            for i in 1..4 {
                let f = i as f32 / 4.0;
                let gx = inner.left() + f * w;
                let gy = inner.top() + f * h;
                painter.line_segment(
                    [Pos2::new(gx, inner.top()), Pos2::new(gx, inner.bottom())],
                    grid_stroke,
                );
                painter.line_segment(
                    [Pos2::new(inner.left(), gy), Pos2::new(inner.right(), gy)],
                    grid_stroke,
                );
            }

            // Diagonal identity baseline
            painter.line_segment(
                [to_screen([0.0, 0.0]), to_screen([1.0, 1.0])],
                Stroke::new(1.0, Color32::from_white_alpha(28)),
            );

            // Smooth Fritsch-Carlson monotone spline sampled at 256 bins
            let lut = ToneCurveSettings::sample_channel_lut(points, None);
            let mut curve_pts = Vec::with_capacity(129);
            for i in (0..256).step_by(2) {
                let x = i as f32 / 255.0;
                curve_pts.push(to_screen([x, lut[i]]));
            }
            curve_pts.push(to_screen([1.0, lut[255]]));

            painter.add(Shape::line(
                curve_pts,
                Stroke::new(1.8, stroke_color),
            ));

            // Control point handles
            let hovered_idx = response
                .hover_pos()
                .and_then(|pos| find_hit(points, pos));
            for (i, &pt) in points.iter().enumerate() {
                let center = to_screen(pt);
                let is_active = active_idx == Some(i);
                let is_hovered = hovered_idx == Some(i);
                let r = if is_active || is_hovered { 5.2 } else { 4.0 };
                let fill = if is_active {
                    Color32::WHITE
                } else if is_hovered {
                    stroke_color
                } else {
                    Color32::from_rgb(228, 228, 234)
                };
                painter.circle(
                    center,
                    r,
                    fill,
                    Stroke::new(1.4, Color32::from_rgb(20, 20, 24)),
                );
            }
        }

        response.on_hover_text(
            tr("Click to add point | Drag to adjust\nRight-click or double-click interior point to remove"),
        );
    });

    SliderResult { changed, committed }
}
