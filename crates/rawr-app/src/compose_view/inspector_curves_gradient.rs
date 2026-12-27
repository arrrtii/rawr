use super::raster_ops::f32_to_u8;
use crate::i18n::tr;
use crate::theme;
use egui::{Color32, CornerRadius, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, Ui, pos2, vec2};
use rawr_core::{GradientStop, evaluate_curve_points};

pub(super) fn render_curves_adjustment_editor(
    ui: &mut Ui,
    channels: [&mut Vec<[f32; 2]>; 4],
    curves_channel: &mut usize,
    curves_drag_idx: &mut Option<usize>,
) -> (bool, bool) {
    let mut changed = false;
    let mut committed = false;
    let [rgb, red, green, blue] = channels;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        for (i, lbl) in [(0, "RGB"), (1, "R"), (2, "G"), (3, "B")] {
            if ui.selectable_value(curves_channel, i, lbl).clicked() {
                *curves_drag_idx = None;
            }
        }
    });
    let (pts, curve_col) = match *curves_channel {
        1 => (red, Color32::from_rgb(235, 85, 85)),
        2 => (green, Color32::from_rgb(85, 220, 105)),
        3 => (blue, Color32::from_rgb(90, 150, 245)),
        _ => (rgb, Color32::WHITE),
    };
    if pts.len() < 2 {
        *pts = vec![[0.0, 0.0], [1.0, 1.0]];
    }

    // Interactive 2D Curves spline canvas
    let side = ui.available_width().min(220.0);
    let (rect, resp) = ui.allocate_exact_size(vec2(side, side * 0.72), Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, CornerRadius::same(2), Color32::from_rgb(24, 24, 26));
    painter.rect_stroke(
        rect,
        CornerRadius::same(2),
        Stroke::new(1.0, theme::BORDER_HAIRLINE),
        StrokeKind::Outside,
    );
    // 4x4 grid + diagonal
    let grid_s = Stroke::new(0.7, Color32::from_rgb(46, 46, 50));
    for k in 1..4 {
        let f = k as f32 / 4.0;
        let gx = rect.left() + f * rect.width();
        let gy = rect.top() + f * rect.height();
        painter.line_segment([pos2(gx, rect.top()), pos2(gx, rect.bottom())], grid_s);
        painter.line_segment([pos2(rect.left(), gy), pos2(rect.right(), gy)], grid_s);
    }
    painter.line_segment(
        [rect.left_bottom(), rect.right_top()],
        Stroke::new(0.8, Color32::from_rgb(65, 65, 70)),
    );

    let pt_to_scr = |p: [f32; 2]| -> Pos2 {
        pos2(
            rect.left() + p[0].clamp(0.0, 1.0) * rect.width(),
            rect.bottom() - p[1].clamp(0.0, 1.0) * rect.height(),
        )
    };
    let scr_to_pt = |pos: Pos2| -> [f32; 2] {
        [
            ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0),
            ((rect.bottom() - pos.y) / rect.height().max(1.0)).clamp(0.0, 1.0),
        ]
    };

    // Mouse interactions: left-click/drag adds or moves control point; right-click removes interior point
    if resp.secondary_clicked()
        && let Some(pos) = resp.interact_pointer_pos()
        && pts.len() > 2
    {
        let mut best: Option<(usize, f32)> = None;
        for (i, &p) in pts.iter().enumerate() {
            if i == 0 || i + 1 == pts.len() {
                continue;
            }
            let d = pt_to_scr(p).distance(pos);
            if d <= 12.0 && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((i, d));
            }
        }
        if let Some((rm_i, _)) = best {
            pts.remove(rm_i);
            changed = true;
            committed = true;
        }
    }
    if (resp.drag_started_by(egui::PointerButton::Primary)
        || resp.clicked_by(egui::PointerButton::Primary))
        && let Some(pos) = resp.interact_pointer_pos()
    {
        let mut hit = None;
        for (i, &p) in pts.iter().enumerate() {
            if pt_to_scr(p).distance(pos) <= 10.0 {
                hit = Some(i);
                break;
            }
        }
        if let Some(hi) = hit {
            *curves_drag_idx = Some(hi);
        } else {
            let np = scr_to_pt(pos);
            pts.push(np);
            pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
            *curves_drag_idx = pts.iter().position(|p| (p[0] - np[0]).abs() < 1e-5);
            changed = true;
        }
    }
    if resp.dragged_by(egui::PointerButton::Primary)
        && let (Some(di), Some(pos)) = (*curves_drag_idx, resp.interact_pointer_pos())
        && di < pts.len()
    {
        let mut np = scr_to_pt(pos);
        let last_i = pts.len() - 1;
        if di == 0 {
            np[0] = np[0].min((pts[1][0] - 0.02).max(0.0));
        } else if di == last_i {
            np[0] = np[0].max((pts[last_i - 1][0] + 0.02).min(1.0));
        } else {
            np[0] = np[0].clamp(pts[di - 1][0] + 0.02, pts[di + 1][0] - 0.02);
        }
        pts[di] = np;
        changed = true;
    }
    if resp.drag_stopped_by(egui::PointerButton::Primary) {
        *curves_drag_idx = None;
        committed = true;
    }

    // Sample spline and paint curve + handles
    let mut curve_pts = Vec::with_capacity(65);
    for s in 0..=64 {
        let x = s as f32 / 64.0;
        let y = evaluate_curve_points(pts, x);
        curve_pts.push(pt_to_scr([x, y]));
    }
    painter.add(Shape::line(curve_pts, Stroke::new(1.6, curve_col)));
    for &p in pts.iter() {
        let sp = pt_to_scr(p);
        painter.circle_filled(sp, 3.5, curve_col);
        painter.circle_stroke(sp, 3.5, Stroke::new(1.0, Color32::BLACK));
    }

    // Curve presets
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        if ui.small_button(tr("Linear")).clicked() {
            *pts = vec![[0.0, 0.0], [1.0, 1.0]];
            changed = true;
            committed = true;
        }
        if ui.small_button(tr("S-Curve")).clicked() {
            *pts = vec![[0.0, 0.0], [0.25, 0.19], [0.75, 0.81], [1.0, 1.0]];
            changed = true;
            committed = true;
        }
        if ui.small_button(tr("Fade")).clicked() {
            *pts = vec![[0.0, 0.10], [0.25, 0.28], [0.75, 0.78], [1.0, 0.94]];
            changed = true;
            committed = true;
        }
        if ui.small_button(tr("Hi-Con")).clicked() {
            *pts = vec![[0.0, 0.0], [0.22, 0.12], [0.78, 0.88], [1.0, 1.0]];
            changed = true;
            committed = true;
        }
    });
    (changed, committed)
}

pub(super) fn render_gradient_map_adjustment_editor(
    ui: &mut Ui,
    stops: &mut Vec<GradientStop>,
) -> (bool, bool) {
    let mut changed = false;
    let mut committed = false;
    // Paint live gradient preview bar
    let (bar_rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 14.0), Sense::hover());
    paint_gradient_map_bar(ui.painter(), bar_rect, stops);

    // Presets
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        if ui.small_button(tr("Sepia")).clicked() {
            *stops = vec![
                GradientStop {
                    pos: 0.0,
                    rgba: [0.09, 0.06, 0.04, 1.0],
                },
                GradientStop {
                    pos: 0.5,
                    rgba: [0.55, 0.41, 0.28, 1.0],
                },
                GradientStop {
                    pos: 1.0,
                    rgba: [0.97, 0.91, 0.80, 1.0],
                },
            ];
            changed = true;
            committed = true;
        }
        if ui.small_button(tr("Cyan/Org")).clicked() {
            *stops = vec![
                GradientStop {
                    pos: 0.0,
                    rgba: [0.04, 0.16, 0.24, 1.0],
                },
                GradientStop {
                    pos: 0.5,
                    rgba: [0.16, 0.45, 0.52, 1.0],
                },
                GradientStop {
                    pos: 1.0,
                    rgba: [0.98, 0.66, 0.34, 1.0],
                },
            ];
            changed = true;
            committed = true;
        }
        if ui.small_button(tr("Noir")).clicked() {
            *stops = vec![
                GradientStop {
                    pos: 0.0,
                    rgba: [0.02, 0.02, 0.03, 1.0],
                },
                GradientStop {
                    pos: 1.0,
                    rgba: [0.96, 0.96, 0.98, 1.0],
                },
            ];
            changed = true;
            committed = true;
        }
        if ui.small_button(tr("+ Stop")).clicked() {
            stops.push(GradientStop {
                pos: 0.5,
                rgba: [0.5, 0.5, 0.5, 1.0],
            });
            stops.sort_by(|a, b| a.pos.total_cmp(&b.pos));
            changed = true;
            committed = true;
        }
    });

    let mut rm_idx: Option<usize> = None;
    let stop_count = stops.len();
    for (i, stop) in stops.iter_mut().enumerate() {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            if ui
                .color_edit_button_rgba_unmultiplied(&mut stop.rgba)
                .changed()
            {
                changed = true;
            }
            let dv = ui.add(
                egui::DragValue::new(&mut stop.pos)
                    .speed(0.01)
                    .range(0.0..=1.0)
                    .fixed_decimals(2),
            );
            if dv.changed() {
                changed = true;
            }
            if dv.drag_stopped() {
                committed = true;
            }
            if stop_count > 2 && ui.small_button("X").clicked() {
                rm_idx = Some(i);
            }
        });
    }
    if let Some(ri) = rm_idx {
        stops.remove(ri);
        changed = true;
        committed = true;
    }
    (changed, committed)
}

fn paint_gradient_map_bar(painter: &egui::Painter, rect: Rect, stops: &[GradientStop]) {
    if stops.is_empty() {
        painter.rect_filled(rect, CornerRadius::same(2), Color32::GRAY);
        return;
    }
    let mut sorted = stops.to_vec();
    sorted.sort_by(|a, b| a.pos.total_cmp(&b.pos));
    let steps = 40usize;
    let step_w = rect.width() / steps as f32;
    for i in 0..steps {
        let t = (i as f32 + 0.5) / steps as f32;
        let col = sample_gradient_stops(&sorted, t);
        let r = Rect::from_min_max(
            pos2(rect.left() + i as f32 * step_w, rect.top()),
            pos2(rect.left() + (i + 1) as f32 * step_w + 0.5, rect.bottom()),
        );
        painter.rect_filled(r, CornerRadius::ZERO, col);
    }
    painter.rect_stroke(
        rect,
        CornerRadius::same(2),
        Stroke::new(1.0, theme::BORDER_HAIRLINE),
        StrokeKind::Outside,
    );
}

fn sample_gradient_stops(sorted: &[GradientStop], t: f32) -> Color32 {
    if t <= sorted[0].pos {
        let c = sorted[0].rgba;
        return Color32::from_rgb(f32_to_u8(c[0]), f32_to_u8(c[1]), f32_to_u8(c[2]));
    }
    let last = sorted[sorted.len() - 1];
    if t >= last.pos {
        let c = last.rgba;
        return Color32::from_rgb(f32_to_u8(c[0]), f32_to_u8(c[1]), f32_to_u8(c[2]));
    }
    for w in sorted.windows(2) {
        if t >= w[0].pos && t <= w[1].pos {
            let span = (w[1].pos - w[0].pos).max(1e-5);
            let f = ((t - w[0].pos) / span).clamp(0.0, 1.0);
            let r = w[0].rgba[0] * (1.0 - f) + w[1].rgba[0] * f;
            let g = w[0].rgba[1] * (1.0 - f) + w[1].rgba[1] * f;
            let b = w[0].rgba[2] * (1.0 - f) + w[1].rgba[2] * f;
            return Color32::from_rgb(f32_to_u8(r), f32_to_u8(g), f32_to_u8(b));
        }
    }
    Color32::GRAY
}
