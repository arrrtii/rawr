use super::{SliderResult, lerp_color, paint_label};
use crate::i18n::tr;
use crate::theme;
use egui::{Color32, CornerRadius, Pos2, Rect, Response, Sense, Shape, Stroke, Ui, Vec2};
use std::ops::RangeInclusive;

/// Optional gradient colors drawn across the track (e.g. blue -> amber for Temp).
#[derive(Clone, Copy)]
pub enum TrackStyle {
    Neutral,
    Gradient(Color32, Color32),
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
pub(super) fn parse_slider_input(raw: &str, suffix: &str) -> Option<f32> {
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
