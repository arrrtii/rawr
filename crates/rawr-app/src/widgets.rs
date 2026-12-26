//! Custom photo-editor widgets: gradient-track darkroom sliders (with
//! double-click reset & drag-stop commit detection), live GPU RGB+Luma histogram,
//! interactive Fritsch-Carlson tone curve editor, 3-way color grading wheel, and
//! inline curation bar (flag, star rating, color label).

use crate::i18n::tr;
use crate::theme;
use egui::{
    Color32, CornerRadius, Pos2, Rect, Response, Sense, Shape, Stroke, StrokeKind, Ui, Vec2,
};
use rawr_core::{ColorLabel, ColorWheel, PhotoCuration, PickFlag, ToneCurveSettings};
use rawr_gpu::GpuHistogram;
use std::f32::consts::TAU;
use std::ops::RangeInclusive;

/// Outcome of rendering a darkroom slider or interactive graph so the caller can
/// update the live GPU shader immediately and commit an undo snapshot on release.
#[derive(Debug, Clone, Copy, Default)]
pub struct SliderResult {
    pub changed: bool,
    pub committed: bool,
}

/// Optional gradient colors drawn across the track (e.g. blue -> amber for Temp).
#[derive(Clone, Copy)]
pub enum TrackStyle {
    Neutral,
    Gradient(Color32, Color32),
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

/// A single inspector row. Double-click any column to reset the adjustment.
#[allow(clippy::too_many_arguments)]
pub fn darkroom_slider(
    ui: &mut Ui,
    label: &str,
    value: &mut f32,
    range: RangeInclusive<f32>,
    default_value: f32,
    decimals: usize,
    suffix: &str,
    track_style: TrackStyle,
) -> SliderResult {
    let label_width: f32 = if crate::i18n::current().code == "en" {
        68.0
    } else {
        92.0
    };
    const VALUE_W: f32 = 44.0;
    const MIN_TRACK_W: f32 = 64.0;
    const PAD: f32 = 8.0;

    // Give the thumb room at the endpoints and truncate the label first in narrow panels.
    let min_width = VALUE_W + MIN_TRACK_W + 2.0 * PAD;
    let width = ui.available_width().max(min_width);
    let (id, row) = ui.allocate_space(Vec2::new(width, 20.0));
    let label_rect = row.with_max_x(row.left() + label_width.min(width - min_width));
    let value_rect = row.with_min_x(row.right() - VALUE_W);
    let track_rect = row
        .with_min_x(label_rect.right())
        .with_max_x(value_rect.left());
    let label_resp = ui.interact(label_rect, id.with("label"), Sense::click());
    let edit_id = id.with("val_edit");
    let edit_buf_id = id.with("val_edit_buf");
    let mut edit_buf: Option<String> = ui.ctx().data_mut(|d| d.get_temp(edit_buf_id));
    let is_editing_value = edit_buf.is_some();
    let value_resp = if is_editing_value {
        None
    } else {
        Some(ui.interact(value_rect, id.with("value"), Sense::click()))
    };
    let response = ui.interact(track_rect, id, Sense::click_and_drag());
    let track = Rect::from_center_size(
        track_rect.center(),
        Vec2::new(track_rect.width() - 2.0 * PAD, 3.0),
    );

    let min = *range.start();
    let max = *range.end();
    let span = (max - min).max(1e-6);
    let mut changed = false;
    let mut committed = false;

    let reset = label_resp.double_clicked() || response.double_clicked();
    if reset {
        edit_buf = None;
        if (*value - default_value).abs() > 1e-4 {
            *value = default_value;
            changed = true;
            committed = true;
        }
    } else if (response.dragged() || response.clicked())
        && let Some(pos) = response.interact_pointer_pos()
    {
        edit_buf = None;
        let t = ((pos.x - track.left()) / track.width()).clamp(0.0, 1.0);
        let mut next = min + t * span;
        if (next - default_value).abs() < span * 0.012 {
            next = default_value;
        }
        if (next - *value).abs() > 1e-5 {
            *value = next;
            changed = true;
        }
    }
    if response.drag_stopped() || (changed && response.clicked()) {
        committed = true;
    }

    // Single-click the numeric readout to enter manual keyboard edit mode.
    if let Some(vr) = &value_resp
        && vr.clicked()
    {
        let initial = if (*value).abs() < 5e-5 {
            format!("{:.decimals$}", 0.0)
        } else {
            format!("{:.decimals$}", *value)
        };
        edit_buf = Some(initial);
    }

    if ui.is_rect_visible(row) {
        let painter = ui.painter().clone();
        let modified = (*value - default_value).abs() > 1e-4;
        let label_color = if modified {
            theme::TEXT_PRIMARY
        } else {
            theme::TEXT_MUTED
        };
        if paint_label(
            &painter,
            label_rect,
            egui::Align2::RIGHT_CENTER,
            label,
            11.,
            label_color,
        ) {
            label_resp.on_hover_text(tr_format!("{0}\nDouble-click to reset", label));
        } else {
            label_resp.on_hover_text(tr("Double-click to reset"));
        }

        if let Some(mut buf) = edit_buf.take() {
            let just_opened = !is_editing_value;
            let edit_rect = Rect::from_center_size(
                value_rect.center(),
                Vec2::new(value_rect.width().max(42.0), 17.0),
            );
            let mut edit_ui = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(edit_rect)
                    .layout(egui::Layout::right_to_left(egui::Align::Center)),
            );
            let te_output = egui::TextEdit::singleline(&mut buf)
                .id(edit_id)
                .font(egui::FontId::monospace(11.0))
                .margin(egui::Margin::symmetric(3, 1))
                .desired_width(edit_rect.width())
                .show(&mut edit_ui);

            if just_opened {
                te_output.response.request_focus();
                let mut state = te_output.state;
                let end = egui::text::CCursor::new(buf.chars().count());
                state
                    .cursor
                    .set_char_range(Some(egui::text::CCursorRange::two(
                        egui::text::CCursor::new(0),
                        end,
                    )));
                state.store(ui.ctx(), edit_id);
            }

            let pressed_escape = ui.input(|i| i.key_pressed(egui::Key::Escape));
            let pressed_enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
            let lost_focus = !just_opened && te_output.response.lost_focus();

            if pressed_escape {
                // Cancel edit without altering value.
            } else if pressed_enter || lost_focus {
                if let Some(parsed) = parse_slider_input(&buf, suffix) {
                    let clamped = parsed.clamp(min, max);
                    if (clamped - *value).abs() > 1e-5 {
                        *value = clamped;
                        changed = true;
                    }
                    committed = true;
                }
            } else {
                edit_buf = Some(buf);
            }
        } else if let Some(vr) = value_resp {
            if vr.hovered() {
                painter.rect_filled(
                    Rect::from_center_size(
                        value_rect.center(),
                        Vec2::new(value_rect.width(), 16.0),
                    ),
                    CornerRadius::same(2),
                    theme::BG_DEEP,
                );
                ui.ctx().set_cursor_icon(egui::CursorIcon::Text);
            }
            let value_color = if modified || vr.hovered() {
                Color32::from_rgb(220, 220, 220)
            } else {
                theme::TEXT_MUTED
            };
            let magnitude = format!("{:.decimals$}", value.abs());
            let sign = if !magnitude.bytes().any(|b| matches!(b, b'1'..=b'9')) {
                ""
            } else if *value < 0.0 {
                "- "
            } else if min < 0.0 {
                "+ "
            } else {
                ""
            };
            let formatted = format!("{sign}{magnitude}{suffix}");
            let layout =
                |text| painter.layout_no_wrap(text, egui::FontId::monospace(11.0), value_color);
            let mut readout = layout(formatted.clone());
            // Keep units visible where possible, and never clip the sign or decimal places.
            if readout.size().x > VALUE_W {
                readout = layout(formatted.replace(' ', ""));
                if readout.size().x > VALUE_W {
                    readout = layout(format!("{}{magnitude}", sign.trim()));
                }
            }
            vr.on_hover_text(tr_format!("{0}\nClick to enter a value", formatted));
            let pos = egui::Align2::RIGHT_CENTER
                .anchor_size(value_rect.right_center(), readout.size())
                .min;
            painter.galley(pos, readout, value_color);
        }

        let x_at = |v: f32| track.left() + ((v - min) / span).clamp(0.0, 1.0) * track.width();
        paint_slider_track(
            &painter,
            track,
            track_style,
            x_at(default_value),
            x_at(*value),
            &response,
        );
    }

    ui.ctx().data_mut(|d| {
        if let Some(buf) = edit_buf {
            d.insert_temp(edit_buf_id, buf);
        } else {
            d.remove::<String>(edit_buf_id);
        }
    });

    SliderResult { changed, committed }
}

/// Parses a manually entered slider string, accepting optional spaces, leading `+`,
/// comma decimal separators (e.g. `-1,25`), and optional trailing unit suffixes.
fn parse_slider_input(raw: &str, suffix: &str) -> Option<f32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let without_suffix = if !suffix.trim().is_empty() {
        trimmed
            .strip_suffix(suffix.trim())
            .or_else(|| trimmed.strip_suffix(suffix))
            .unwrap_or(trimmed)
    } else {
        trimmed
    };
    let cleaned: String = without_suffix
        .trim()
        .replace(',', ".")
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    cleaned.parse::<f32>().ok().filter(|v| v.is_finite())
}

fn paint_slider_track(
    painter: &egui::Painter,
    track: Rect,
    style: TrackStyle,
    default_x: f32,
    x: f32,
    response: &Response,
) {
    let cy = track.center().y;
    let radius = CornerRadius::same(1);
    painter.rect_filled(track, radius, theme::BG_DEEP);
    painter.line_segment(
        [track.left_bottom(), track.right_bottom()],
        Stroke::new(0.5, Color32::from_gray(62)),
    );
    match style {
        TrackStyle::Neutral => {
            if x != default_x {
                let active = track
                    .with_min_x(x.min(default_x))
                    .with_max_x(x.max(default_x));
                painter.rect_filled(active, radius, Color32::from_gray(92));
            }
        }
        TrackStyle::Gradient(left, right) => {
            // Share vertices so the narrow gradient has no seams between segments.
            let mut mesh = egui::Mesh::default();
            for i in 0..=24 {
                let t = i as f32 / 24.0;
                let x = track.left() + t * track.width();
                let color = lerp_color(lerp_color(left, right, t), Color32::from_gray(128), 0.22);
                mesh.colored_vertex(Pos2::new(x, track.top()), color);
                mesh.colored_vertex(Pos2::new(x, track.bottom()), color);
                if i > 0 {
                    let k = 2 * i;
                    mesh.add_triangle(k - 2, k, k - 1);
                    mesh.add_triangle(k - 1, k, k + 1);
                }
            }
            painter.add(Shape::mesh(mesh));
        }
    }

    painter.line_segment(
        [
            Pos2::new(default_x, cy - 4.0),
            Pos2::new(default_x, cy + 4.0),
        ],
        Stroke::new(1.0, Color32::from_gray(96)),
    );
    let fill = if response.dragged() {
        Color32::WHITE
    } else if response.hovered() {
        Color32::from_gray(239)
    } else {
        Color32::from_gray(198)
    };
    painter.add(Shape::convex_polygon(
        vec![
            Pos2::new(x - 3.5, cy - 8.0),
            Pos2::new(x + 3.5, cy - 8.0),
            Pos2::new(x + 3.5, cy - 3.0),
            Pos2::new(x, cy),
            Pos2::new(x - 3.5, cy - 3.0),
        ],
        fill,
        Stroke::new(1.0, Color32::from_gray(24)),
    ));
}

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

    response.on_hover_text(tr_format!("Click (or press J) to toggle clipping overlay\nShadows clipped: {0}%  |  Highlights clipped: {1}%", format_args!("{:.2}", hist.shadow_clip_pct), format_args!("{:.2}", hist.highlight_clip_pct)))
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

/// Compact inline curation bar with Pick (`P`) / Unflag / Reject (`X`) toggle buttons,
/// 5 clickable vector stars, and 6 clickable color label dots.
/// Returns `true` if `curation` was modified.
pub fn curation_bar(ui: &mut Ui, curation: &mut PhotoCuration) -> bool {
    let mut modified = false;

    egui::Frame::new()
        .fill(theme::BG_CANVAS)
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::symmetric(6, 4))
        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;

                // Pick (P) / Unflag / Reject (X)
                let picked = curation.flag == PickFlag::Picked;
                let unflagged = curation.flag == PickFlag::Unflagged;
                let rejected = curation.flag == PickFlag::Rejected;

                let pick_btn =
                    egui::Button::new(egui::RichText::new("P").size(10.5).strong().color(
                        if picked {
                            Color32::WHITE
                        } else {
                            theme::TEXT_MUTED
                        },
                    ))
                    .small()
                    .min_size(Vec2::new(20.0, 18.0))
                    .fill(if picked {
                        Color32::from_rgb(34, 155, 80)
                    } else {
                        theme::BG_SURFACE
                    });
                if ui.add(pick_btn).on_hover_text(tr("Pick (P)")).clicked() {
                    curation.flag = if picked {
                        PickFlag::Unflagged
                    } else {
                        PickFlag::Picked
                    };
                    modified = true;
                }

                let unflag_btn =
                    egui::Button::new(egui::RichText::new("U").size(10.5).color(if unflagged {
                        theme::TEXT_PRIMARY
                    } else {
                        theme::TEXT_MUTED
                    }))
                    .small()
                    .min_size(Vec2::new(18.0, 18.0))
                    .fill(if unflagged {
                        theme::BG_SURFACE_HOVER
                    } else {
                        theme::BG_SURFACE
                    });
                if ui.add(unflag_btn).on_hover_text(tr("Unflag (U)")).clicked() && !unflagged {
                    curation.flag = PickFlag::Unflagged;
                    modified = true;
                }

                let reject_btn =
                    egui::Button::new(egui::RichText::new("X").size(10.5).strong().color(
                        if rejected {
                            Color32::WHITE
                        } else {
                            theme::TEXT_MUTED
                        },
                    ))
                    .small()
                    .min_size(Vec2::new(20.0, 18.0))
                    .fill(if rejected {
                        Color32::from_rgb(205, 56, 56)
                    } else {
                        theme::BG_SURFACE
                    });
                if ui.add(reject_btn).on_hover_text(tr("Reject (X)")).clicked() {
                    curation.flag = if rejected {
                        PickFlag::Unflagged
                    } else {
                        PickFlag::Rejected
                    };
                    modified = true;
                }

                ui.add_space(4.0);

                // 5 clickable vector stars
                for star in 1u8..=5u8 {
                    let lit = curation.rating >= star;
                    let (srect, sresp) =
                        ui.allocate_exact_size(Vec2::new(14.0, 16.0), Sense::click());
                    if sresp.clicked() {
                        curation.rating = if curation.rating == star { 0 } else { star };
                        modified = true;
                    }
                    if ui.is_rect_visible(srect) {
                        let col = if lit {
                            Color32::from_rgb(245, 190, 48)
                        } else if sresp.hovered() {
                            Color32::from_rgb(190, 165, 96)
                        } else {
                            Color32::from_rgb(76, 76, 86)
                        };
                        paint_five_point_star(ui.painter(), srect.center(), 5.8, col, lit);
                    }
                    sresp.on_hover_text(tr_format!(
                        "Rate {0} star(s) (click active star to clear)",
                        star
                    ));
                }

                // Right-aligned 6 clickable color label dots
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    for &label in ColorLabel::ALL.iter().rev() {
                        let selected = curation.color_label == label;
                        let (drect, dresp) =
                            ui.allocate_exact_size(Vec2::new(13.0, 16.0), Sense::click());
                        if dresp.clicked() && !selected {
                            curation.color_label = label;
                            modified = true;
                        }
                        if ui.is_rect_visible(drect) {
                            let painter = ui.painter();
                            let c = drect.center();
                            let [r, g, b] = label.rgb();
                            let dot_col = Color32::from_rgb(r, g, b);
                            if label == ColorLabel::None {
                                painter.circle_stroke(c, 4.0, Stroke::new(1.1, dot_col));
                                painter.line_segment(
                                    [
                                        Pos2::new(c.x - 2.6, c.y + 2.6),
                                        Pos2::new(c.x + 2.6, c.y - 2.6),
                                    ],
                                    Stroke::new(1.0, dot_col),
                                );
                            } else {
                                painter.circle_filled(c, 4.2, dot_col);
                            }
                            if selected {
                                painter.circle_stroke(c, 5.7, Stroke::new(1.2, Color32::WHITE));
                            } else if dresp.hovered() {
                                painter.circle_stroke(
                                    c,
                                    5.5,
                                    Stroke::new(1.0, Color32::from_white_alpha(130)),
                                );
                            }
                        }
                        let tip = label.to_xmp_str().map(tr).unwrap_or(tr("No Color Label"));
                        dresp.on_hover_text(tip);
                    }
                });
            });
        });

    modified
}

/// Clean section header inside the Develop inspector.
pub fn section_header(ui: &mut Ui, title: &str) {
    egui::Frame::new()
        .fill(theme::BG_SECTION_HEADER)
        .inner_margin(egui::Margin::symmetric(6, 3))
        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(
                egui::RichText::new(title.to_uppercase())
                    .size(10.5)
                    .strong()
                    .color(theme::TEXT_MUTED),
            );
        });
}

fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let mix = |c0: u8, c1: u8| -> u8 { (c0 as f32 * (1.0 - t) + c1 as f32 * t).round() as u8 };
    Color32::from_rgb(mix(a.r(), b.r()), mix(a.g(), b.g()), mix(a.b(), b.b()))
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

pub fn paint_five_point_star(
    painter: &egui::Painter,
    center: Pos2,
    outer_r: f32,
    color: Color32,
    filled: bool,
) {
    let inner_r = outer_r * 0.44;
    let mut pts = Vec::with_capacity(10);
    for i in 0..10 {
        let angle = -std::f32::consts::FRAC_PI_2 + (i as f32) * (TAU / 10.0);
        let r = if i % 2 == 0 { outer_r } else { inner_r };
        pts.push(Pos2::new(
            center.x + angle.cos() * r,
            center.y + angle.sin() * r,
        ));
    }
    if filled {
        // Fan triangles from center so concave 5-point star fills cleanly without convex-hull issues
        for i in 0..10 {
            let p0 = pts[i];
            let p1 = pts[(i + 1) % 10];
            painter.add(Shape::convex_polygon(
                vec![center, p0, p1],
                color,
                Stroke::NONE,
            ));
        }
    } else {
        let mut closed = pts;
        closed.push(closed[0]);
        painter.add(Shape::line(closed, Stroke::new(1.1, color)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, Event, Modifiers, PointerButton, RawInput};

    fn slider_frame(ctx: &Context, value: &mut f32, x: f32, pressed: Option<bool>) -> SliderResult {
        let pos = Pos2::new(x, 10.0);
        let mut input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(256.0, 60.0))),
            events: vec![Event::PointerMoved(pos)],
            ..Default::default()
        };
        if let Some(pressed) = pressed {
            input.events.push(Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            });
        }
        let mut result = SliderResult::default();
        ctx.run_ui(input, |ui| {
            result = darkroom_slider(
                ui,
                "Exposure",
                value,
                -5.0..=5.0,
                0.0,
                2,
                " EV",
                TrackStyle::Neutral,
            );
            assert_eq!(ui.min_rect().height(), 20.0);
        })
        .textures_delta
        .clear();
        result
    }

    #[test]
    fn slider_snaps_during_drag_and_commits_on_release() {
        let ctx = Context::default();
        let mut value = -4.0;
        slider_frame(&ctx, &mut value, 89.0, None);
        slider_frame(&ctx, &mut value, 89.0, Some(true));
        // The 128-point track is centered at x = 140. One point away should snap.
        let drag = slider_frame(&ctx, &mut value, 141.0, None);
        assert!(drag.changed && !drag.committed);
        assert_eq!(value, 0.0);
        let release = slider_frame(&ctx, &mut value, 141.0, Some(false));
        assert!(!release.changed && release.committed);
    }

    #[test]
    fn slider_double_click_resets_label_and_track() {
        for x in [45.0, 170.0] {
            let ctx = Context::default();
            let mut value = 1.0;
            slider_frame(&ctx, &mut value, x, None);
            slider_frame(&ctx, &mut value, x, Some(true));
            let click = slider_frame(&ctx, &mut value, x, Some(false));
            assert_eq!(click.changed, x == 170.0);
            assert_eq!(click.committed, click.changed);
            slider_frame(&ctx, &mut value, x, Some(true));
            let reset = slider_frame(&ctx, &mut value, x, Some(false));
            assert!(reset.changed && reset.committed);
            assert_eq!(value, 0.0);
        }
    }

    #[test]
    fn slider_value_click_allows_manual_keyboard_entry() {
        assert_eq!(parse_slider_input(" -1.25 EV ", " EV"), Some(-1.25));
        assert_eq!(parse_slider_input("+2,50", ""), Some(2.5));
        assert_eq!(parse_slider_input("abc", ""), None);

        let ctx = Context::default();
        let mut value = 1.0;
        // Click the right-hand value readout (x = 230.0) to open inline TextEdit.
        slider_frame(&ctx, &mut value, 230.0, None);
        slider_frame(&ctx, &mut value, 230.0, Some(true));
        let open = slider_frame(&ctx, &mut value, 230.0, Some(false));
        assert!(!open.changed);

        // Type "-1.75" and press Enter on the next frame.
        let mut result = SliderResult::default();
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(256.0, 60.0))),
            events: vec![
                Event::Text("-1.75".to_owned()),
                Event::Key {
                    key: egui::Key::Enter,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                },
            ],
            ..Default::default()
        };
        ctx.run_ui(input, |ui| {
            result = darkroom_slider(
                ui,
                "Exposure",
                &mut value,
                -5.0..=5.0,
                0.0,
                2,
                " EV",
                TrackStyle::Neutral,
            );
        })
        .textures_delta
        .clear();

        assert!(result.changed && result.committed);
        assert!((value - (-1.75)).abs() < 1e-4);
    }
}
