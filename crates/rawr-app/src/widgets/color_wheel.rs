use super::{SliderResult, lerp_color};
use crate::i18n::tr;
use crate::theme;
use egui::{Color32, CornerRadius, Pos2, Rect, Sense, Stroke, StrokeKind, Ui, Vec2};
use rawr_core::ColorWheel;
use std::f32::consts::TAU;

/// Compact 76px diameter circular hue/saturation color grading wheel with a
/// draggable puck (double-click to reset) and a compact luminance slider underneath.
pub fn color_wheel_widget(ui: &mut Ui, title: &str, wheel: &mut ColorWheel) -> SliderResult {
    let mut changed = false;
    let mut committed = false;

    let diameter = 76.0;
    let radius = diameter * 0.5;
    let max_r = radius - 6.0;

    let is_modified = wheel.saturation > 0.1 || wheel.luminance.abs() > 0.1;

    ui.vertical_centered(|ui| {
        ui.spacing_mut().item_spacing.y = 4.0;

        let title_col = if is_modified {
            theme::TEXT_PRIMARY
        } else {
            theme::TEXT_MUTED
        };
        let title_lbl = ui.add(
            egui::Label::new(egui::RichText::new(title).size(11.0).color(title_col))
                .sense(Sense::click()),
        );
        if title_lbl.double_clicked() && is_modified {
            wheel.hue_deg = 0.0;
            wheel.saturation = 0.0;
            wheel.luminance = 0.0;
            changed = true;
            committed = true;
        }
        title_lbl.on_hover_text(tr("Double-click to reset wheel"));

        // Circular hue/saturation wheel
        let (rect, response) =
            ui.allocate_exact_size(Vec2::splat(diameter), Sense::click_and_drag());
        let center = rect.center();

        if response.double_clicked() {
            if wheel.saturation > 0.01 || wheel.hue_deg.abs() > 0.01 {
                wheel.hue_deg = 0.0;
                wheel.saturation = 0.0;
                changed = true;
                committed = true;
            }
        } else if (response.dragged() || response.clicked())
            && let Some(pos) = response.interact_pointer_pos()
        {
            let delta = pos - center;
            let dist = delta.length();
            let mut sat = (dist / max_r).clamp(0.0, 1.0) * 100.0;
            let hue = if sat < 3.0 {
                sat = 0.0;
                wheel.hue_deg
            } else {
                (-delta.y).atan2(delta.x).to_degrees().rem_euclid(360.0)
            };
            if (wheel.saturation - sat).abs() > 1e-3 || (wheel.hue_deg - hue).abs() > 1e-3 {
                wheel.hue_deg = hue;
                wheel.saturation = sat;
                changed = true;
            }
        }
        if response.drag_stopped() || response.clicked() {
            committed = true;
        }

        if ui.is_rect_visible(rect) {
            let painter = ui.painter();

            // Neutral darkroom interior disc
            painter.circle_filled(center, radius - 1.5, theme::BG_CANVAS);

            // Subtle inner tint preview glow proportional to saturation
            if wheel.saturation > 1.0 {
                let tint = hsv_to_color32(wheel.hue_deg, 0.75, 0.85);
                let alpha = ((wheel.saturation / 100.0) * 48.0).round() as u8;
                painter.circle_filled(
                    center,
                    max_r - 1.0,
                    Color32::from_rgba_unmultiplied(tint.r(), tint.g(), tint.b(), alpha),
                );
            }

            // Concentric hue ring (48 crisp segments)
            let segs = 48usize;
            let ring_r = radius - 3.2;
            for i in 0..segs {
                let a0 = (i as f32 / segs as f32) * TAU;
                let a1 = ((i + 1) as f32 / segs as f32) * TAU;
                let deg = ((i as f32 + 0.5) / segs as f32) * 360.0;
                let p0 = Pos2::new(center.x + a0.cos() * ring_r, center.y - a0.sin() * ring_r);
                let p1 = Pos2::new(center.x + a1.cos() * ring_r, center.y - a1.sin() * ring_r);
                painter.line_segment([p0, p1], Stroke::new(3.2, hsv_to_color32(deg, 0.82, 0.90)));
            }

            // Hairline neutral center crosshair
            let cross = Stroke::new(0.75, Color32::from_white_alpha(24));
            painter.line_segment(
                [
                    Pos2::new(center.x - 4.0, center.y),
                    Pos2::new(center.x + 4.0, center.y),
                ],
                cross,
            );
            painter.line_segment(
                [
                    Pos2::new(center.x, center.y - 4.0),
                    Pos2::new(center.x, center.y + 4.0),
                ],
                cross,
            );

            // Outer ring border
            painter.circle_stroke(
                center,
                radius - 1.0,
                Stroke::new(0.9, theme::BORDER_HAIRLINE),
            );

            // Puck position from (hue_deg, saturation)
            let rad = wheel.hue_deg.to_radians();
            let puck_dist = (wheel.saturation / 100.0).clamp(0.0, 1.0) * max_r;
            let puck = Pos2::new(
                center.x + rad.cos() * puck_dist,
                center.y - rad.sin() * puck_dist,
            );

            if wheel.saturation > 1.0 {
                painter.line_segment(
                    [center, puck],
                    Stroke::new(1.0, Color32::from_white_alpha(70)),
                );
            }

            let puck_fill = if wheel.saturation > 1.0 {
                hsv_to_color32(
                    wheel.hue_deg,
                    (wheel.saturation / 100.0).clamp(0.15, 0.95),
                    0.95,
                )
            } else {
                Color32::from_rgb(160, 160, 170)
            };
            let puck_r = if response.dragged() || response.hovered() {
                5.0
            } else {
                4.2
            };
            painter.circle(puck, puck_r, puck_fill, Stroke::new(1.4, Color32::WHITE));
        }

        response.on_hover_text(tr_format!(
            "{0}\nHue: {1} deg  |  Sat: {2}%\nDrag puck | Double-click to reset",
            title,
            format_args!("{:.0}", wheel.hue_deg),
            format_args!("{:.0}", wheel.saturation)
        ));

        // Compact luminance slider underneath
        let (luma_rect, luma_resp) =
            ui.allocate_exact_size(Vec2::new(diameter, 14.0), Sense::click_and_drag());
        let lpad = 4.0;
        let lx0 = luma_rect.left() + lpad;
        let lx1 = luma_rect.right() - lpad;
        let lw = (lx1 - lx0).max(1.0);
        let lcy = luma_rect.center().y;

        if luma_resp.double_clicked() {
            if wheel.luminance.abs() > 1e-4 {
                wheel.luminance = 0.0;
                changed = true;
                committed = true;
            }
        } else if (luma_resp.dragged() || luma_resp.clicked())
            && let Some(pos) = luma_resp.interact_pointer_pos()
        {
            let t = ((pos.x - lx0) / lw).clamp(0.0, 1.0);
            let mut next = -100.0 + t * 200.0;
            if next.abs() < 2.5 {
                next = 0.0;
            }
            if (wheel.luminance - next).abs() > 1e-3 {
                wheel.luminance = next;
                changed = true;
            }
        }
        if luma_resp.drag_stopped() || luma_resp.clicked() {
            committed = true;
        }

        if ui.is_rect_visible(luma_rect) {
            let painter = ui.painter();
            let th = 4.0;
            let track_rect = Rect::from_min_max(
                Pos2::new(lx0, lcy - th * 0.5),
                Pos2::new(lx1, lcy + th * 0.5),
            );
            let steps = 12usize;
            let step_w = lw / steps as f32;
            for i in 0..steps {
                let f = (i as f32 + 0.5) / steps as f32;
                let col = lerp_color(
                    Color32::from_rgb(28, 28, 32),
                    Color32::from_rgb(218, 218, 224),
                    f,
                );
                let seg = Rect::from_min_max(
                    Pos2::new(lx0 + i as f32 * step_w, lcy - th * 0.5),
                    Pos2::new(lx0 + (i as f32 + 1.0) * step_w + 0.5, lcy + th * 0.5),
                );
                painter.rect_filled(seg, CornerRadius::ZERO, col);
            }
            painter.rect_stroke(
                track_rect,
                CornerRadius::same(2),
                Stroke::new(0.6, theme::BORDER_HAIRLINE),
                StrokeKind::Inside,
            );

            // Center tick
            let mid_x = lx0 + lw * 0.5;
            painter.line_segment(
                [Pos2::new(mid_x, lcy - 4.0), Pos2::new(mid_x, lcy + 4.0)],
                Stroke::new(1.0, Color32::from_white_alpha(45)),
            );

            // Thumb
            let t = ((wheel.luminance + 100.0) / 200.0).clamp(0.0, 1.0);
            let tx = lx0 + t * lw;
            painter.circle(
                Pos2::new(tx, lcy),
                if luma_resp.dragged() || luma_resp.hovered() {
                    4.8
                } else {
                    4.0
                },
                Color32::from_rgb(232, 232, 238),
                Stroke::new(1.1, Color32::from_rgb(24, 24, 28)),
            );
        }

        luma_resp.on_hover_text(tr_format!(
            "{0} Luminance: {1}\nDouble-click to reset",
            title,
            format_args!("{:+.0}", wheel.luminance)
        ));

        ui.label(
            egui::RichText::new(format!("L {:+.0}", wheel.luminance))
                .monospace()
                .size(10.0)
                .color(if wheel.luminance.abs() > 0.1 {
                    theme::ACCENT_INDIGO_HOVER
                } else {
                    theme::TEXT_MUTED
                }),
        );
    });

    SliderResult { changed, committed }
}

fn hsv_to_color32(hue_deg: f32, s: f32, v: f32) -> Color32 {
    let h = hue_deg.rem_euclid(360.0) / 60.0;
    let c = v * s;
    let x = c * (1.0 - (h % 2.0 - 1.0).abs());
    let m = v - c;
    let (r, g, b) = match h as i32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    Color32::from_rgb(
        ((r + m).clamp(0.0, 1.0) * 255.0).round() as u8,
        ((g + m).clamp(0.0, 1.0) * 255.0).round() as u8,
        ((b + m).clamp(0.0, 1.0) * 255.0).round() as u8,
    )
}
