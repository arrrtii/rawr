use super::{SliderResult, lerp_color, paint_label};
use crate::i18n::tr;
use crate::theme;
use egui::epaint::{RoundedRect, tessellator};
use egui::{
    Color32, CornerRadius, Pos2, Rect, Response, Sense, Shape, Stroke, StrokeKind, Ui, Vec2,
};
use std::ops::RangeInclusive;

/// Track appearance and layout for a group of aligned sliders.
#[derive(Clone, Copy)]
pub enum TrackStyle {
    Neutral,
    /// Reserve a wider label column for long names in compact inspectors.
    WideNeutral,
    Gradient(Color32, Color32),
}

/// Double-click the label or track to reset. Click the readout for keyboard entry.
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
    let label_width: f32 = if matches!(track_style, TrackStyle::WideNeutral) {
        96.0
    } else if crate::i18n::current().code == "en" {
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
    let height = (ui.spacing().interact_size.y.clamp(16.0, 20.0)
        + f32::from(theme::appearance(ui).density.clamp(-1, 1)) * 3.)
        .max(15.);
    let (id, row) = ui.allocate_space(Vec2::new(width, height));
    let label_rect = row.with_max_x(row.left() + label_width.min(width - min_width));
    let value_rect = row.with_min_x(row.right() - VALUE_W);
    let track_rect = row
        .with_min_x(label_rect.right())
        .with_max_x(value_rect.left());
    let label_resp = ui
        .interact(label_rect, id.with("label"), Sense::click_and_drag())
        .on_hover_cursor(egui::CursorIcon::ResizeHorizontal);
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
        Vec2::new(track_rect.width() - 2.0 * PAD, 7.0),
    );

    let min = *range.start();
    let max = *range.end();
    let span = (max - min).max(1e-6);
    let mut changed = false;
    let mut committed = false;

    let clip = egui::Id::unique("rawr_slider_clipboard");
    let pin = egui::Id::unique(("slider_pin", label));
    let pinned = ui.data(|d| d.get_temp::<bool>(pin)).unwrap_or(false);
    let mut reset = label_resp.double_clicked() || response.double_clicked();
    label_resp
        .clone()
        .union(response.clone())
        .context_menu(|ui| {
            if ui.button(tr("Copy value")).clicked() {
                ui.data_mut(|d| d.insert_temp(clip, *value));
                ui.close();
            }
            let copied = ui
                .data(|d| d.get_temp::<f32>(clip))
                .filter(|n| n.is_finite());
            if ui
                .add_enabled(copied.is_some(), egui::Button::new(tr("Paste value")))
                .clicked()
                && let Some(v) = copied
            {
                let next = v.clamp(min, max);
                changed = *value != next;
                committed = changed;
                *value = next;
                edit_buf = None;
                ui.close();
            }
            if ui.button(tr("Reset")).clicked() {
                reset = true;
                ui.close();
            }
            if ui
                .button(if pinned { tr("Unpin") } else { tr("Pin") })
                .clicked()
            {
                ui.data_mut(|d| {
                    let pins = d.get_temp_mut_or_default::<std::collections::BTreeSet<String>>(
                        egui::Id::unique("pinned_sliders"),
                    );
                    if pinned {
                        pins.remove(label);
                    } else {
                        pins.insert(label.to_owned());
                    }
                    d.insert_temp(pin, !pinned);
                });
                ui.close();
            }
        });
    if label_resp.dragged_by(egui::PointerButton::Primary) {
        let fine = ui.input(|i| if i.modifiers.shift { 0.1 } else { 1. });
        let next =
            (*value + label_resp.drag_delta().x * span * fine / track.width()).clamp(min, max);
        changed = next != *value;
        *value = next;
        edit_buf = None;
    }
    committed |= label_resp.drag_stopped_by(egui::PointerButton::Primary);
    if reset {
        edit_buf = None;
        if (*value - default_value).abs() > 1e-4 {
            *value = default_value;
            changed = true;
            committed = true;
        }
    } else if (response.dragged_by(egui::PointerButton::Primary) || response.clicked())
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
        let label_color = if pinned {
            theme::appearance(ui).accent()
        } else if modified {
            theme::TEXT_PRIMARY
        } else {
            theme::TEXT_MUTED
        };
        if paint_label(
            &painter,
            label_rect.with_min_x((label_rect.left() + 2.0).min(label_rect.right())),
            egui::Align2::LEFT_CENTER,
            label,
            11.,
            label_color,
        ) {
            label_resp.on_hover_text(tr_format!(
                "{0}\nDrag to adjust · Shift for fine steps · Double-click to reset",
                label
            ));
        } else {
            label_resp.on_hover_text(tr(
                "Drag to adjust · Shift for fine steps · Double-click to reset",
            ));
        }

        let pill = Rect::from_center_size(
            value_rect.center(),
            Vec2::new(value_rect.width(), height - 3.0),
        );
        if let Some(mut buf) = edit_buf.take() {
            let just_opened = !is_editing_value;
            let mut edit_ui = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(pill)
                    .layout(egui::Layout::right_to_left(egui::Align::Center)),
            );
            let te_output = egui::TextEdit::singleline(&mut buf)
                .id(edit_id)
                .font(egui::FontId::monospace(11.0))
                .margin(egui::Margin::symmetric(3, 1))
                .desired_width(pill.width())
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
            let (border, value_color) = if modified {
                let tint = if vr.hovered() { 0.65 } else { 0.35 };
                (
                    lerp_color(theme::BORDER_SUBTLE, theme::appearance(ui).accent(), tint),
                    theme::ACCENT_COPPER_TEXT,
                )
            } else if vr.hovered() {
                (theme::TEXT_MUTED, theme::TEXT_PRIMARY)
            } else {
                (theme::BORDER_SUBTLE, theme::TEXT_MUTED)
            };
            painter.rect(
                pill,
                CornerRadius::same(3),
                theme::BG_DEEP,
                Stroke::new(1.0, border),
                StrokeKind::Inside,
            );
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
            let text_width = pill.width() - 4.0;
            if readout.size().x > text_width {
                readout = layout(formatted.replace(' ', ""));
                if readout.size().x > text_width {
                    readout = layout(format!("{}{magnitude}", sign.trim()));
                }
            }
            vr.on_hover_cursor(egui::CursorIcon::Text)
                .on_hover_text(tr_format!("{0}\nClick to enter a value", formatted));
            let pos = pill.center() - readout.size() * 0.5;
            painter.galley(pos, readout, value_color);
        }

        let x_at = |v: f32| track.left() + ((v - min) / span).clamp(0.0, 1.0) * track.width();
        paint_slider_track(
            &painter,
            track,
            track_style,
            theme::appearance(ui).accent(),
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
    accent: Color32,
    default_x: f32,
    x: f32,
    response: &Response,
) {
    let cy = track.center().y;
    let radius = CornerRadius::same(4);
    painter.rect_filled(track, radius, theme::BG_DEEP);
    match style {
        TrackStyle::Neutral | TrackStyle::WideNeutral => {
            if x != default_x {
                // Clip the full trough so only the outer ends of the bar are rounded.
                let active = track
                    .with_min_x(x.min(default_x))
                    .with_max_x(x.max(default_x));
                painter.with_clip_rect(active).rect_filled(
                    track,
                    radius,
                    accent.gamma_multiply_u8(120),
                );
            }
        }
        TrackStyle::Gradient(left, right) => {
            // A single convex fan shares vertices, including around the rounded ends.
            let mut outline = Vec::new();
            tessellator::path::rounded_rectangle(
                &mut outline,
                RoundedRect::new(track, radius).shrink(0.5),
            );
            let mut mesh = egui::Mesh::default();
            mesh.reserve_vertices(outline.len());
            mesh.reserve_triangles(outline.len() - 2);
            for pos in outline {
                let t = (pos.x - track.left()) / track.width();
                let color = lerp_color(lerp_color(left, right, t), Color32::from_gray(128), 0.22);
                mesh.colored_vertex(pos, color);
            }
            for i in 2..mesh.vertices.len() as u32 {
                mesh.add_triangle(0, i - 1, i);
            }
            painter.add(Shape::mesh(mesh));
        }
    }

    painter.rect_stroke(
        track,
        radius,
        Stroke::new(1.0, theme::BORDER_HAIRLINE),
        StrokeKind::Inside,
    );
    painter.vline(
        default_x,
        track.shrink(1.0).y_range(),
        Stroke::new(1.0, Color32::from_white_alpha(90)),
    );
    let fill = if response.dragged() {
        Color32::WHITE
    } else if response.hovered() {
        Color32::from_rgb(243, 244, 246)
    } else {
        theme::TEXT_PRIMARY
    };
    painter.rect(
        Rect::from_center_size(Pos2::new(x, cy), Vec2::new(3.0, 11.0)),
        CornerRadius::same(2),
        fill,
        Stroke::new(1.0, theme::BG_DEEP),
        StrokeKind::Outside,
    );
}
