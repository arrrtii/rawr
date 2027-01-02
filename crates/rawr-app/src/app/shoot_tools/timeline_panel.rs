//! Interactive Shoot Timeline UI: chronological filmstrip with lighting/camera
//! stop dividers, trajectory curve, keyframe editor sliders, and proposed changes
//! review reusing `shoot_tools` preview & apply controls.

use super::{
    Review, Row, Stage, name,
    panel::Action,
    timeline::{Adjustments, Options, Role, Session, State, Tab},
};
use crate::{i18n::tr, theme};
use egui::{Color32, Pos2, Rect, RichText, Stroke, Ui, pos2, vec2};

const REVIEW_PAGE_SIZE: usize = 6;

impl Review {
    pub(super) fn timeline_panel(&mut self, ui: &mut Ui, height: f32, action: &mut Action) {
        let Some(mut session) = self.timeline.take() else {
            return;
        };
        if session.state.frames.is_empty() {
            ui.weak(tr("No photos available for Shoot Timeline."));
            self.timeline = Some(session);
            return;
        }
        let valid_count = session.state.frames.iter().filter(|f| !f.failed).count();
        if valid_count < 2 {
            ui.colored_label(
                ui.visuals().warn_fg_color,
                tr("At least two readable photos are needed to interpolate adjustments."),
            );
        }

        let mut visible_previews = Vec::new();
        let mut changed = false;

        let selected_count = self.rows.iter().filter(|r| r.selected()).count();
        let ready = matches!(self.stage, Stage::Ready);
        let (kf_count, seg_count, stop_count, proposed_count) = session.state.counts();

        // Top summary & tab bar
        ui.horizontal_wrapped(|ui| {
            if ui
                .selectable_label(session.state.tab == Tab::Editor, tr("Timeline & Keyframes"))
                .clicked()
            {
                session.state.tab = Tab::Editor;
            }
            if ui
                .selectable_label(
                    session.state.tab == Tab::Review,
                    tr_format!("Review changes ({0})", proposed_count),
                )
                .clicked()
            {
                session.state.tab = Tab::Review;
                self.page = 0;
            }
            ui.separator();
            ui.weak(tr_format!(
                "{0} keyframes · {1} segments · {2} stops",
                kf_count,
                seg_count,
                stop_count
            ));
            if session.state.has_custom_stops() && ui.small_button(tr("Reset auto stops")).clicked()
            {
                session.state.reset_auto_stops();
                changed = true;
            }
            if ui
                .add_enabled(
                    ready && selected_count > 0,
                    egui::Button::new(tr_format!("Apply to {0} photos", selected_count)),
                )
                .clicked()
            {
                *action = Action::Apply;
            }
        });
        ui.separator();

        match session.state.tab {
            Tab::Editor => {
                changed |= show_timeline_strip(ui, &mut session.state, &mut self.rows);
                show_trajectory_curve(ui, &mut session.state);
                changed |= show_interpolation_options(ui, &mut session.state);
                ui.separator();
                changed |= show_keyframe_editor(
                    ui,
                    &mut session.state,
                    &mut self.rows,
                    (height - 320.).max(180.),
                    &mut self.inspect,
                );
                let sel = session.state.selected;
                if let Some(row) = self.rows.get_mut(sel) {
                    session.state.ensure_notes(sel, row);
                    visible_previews.push(sel);
                }
            }
            Tab::Review => {
                show_review_list(
                    ui,
                    &mut session,
                    &mut self.rows,
                    &mut self.page,
                    &mut self.inspect,
                    (height - 155.).max(140.),
                    &mut visible_previews,
                );
            }
        }

        if changed {
            session.state.sync_rows(&mut self.rows);
        }
        if ready {
            session.preview.request_visible(
                ui.ctx(),
                &session.state,
                &self.rows,
                &visible_previews,
            );
            if session.preview.unavailable {
                ui.weak(tr("Preview unavailable"));
            }
        }
        self.timeline = Some(session);
    }
}

fn show_timeline_strip(ui: &mut Ui, state: &mut State, rows: &mut [Row]) -> bool {
    let mut changed = false;
    let accent = theme::appearance(ui).accent();
    let count = state.frames.len().min(rows.len());
    let height = 152.;
    let gap = ui.spacing().item_spacing.x;
    egui::ScrollArea::horizontal()
        .id_salt("shoot-timeline-strip")
        .show_viewport(ui, |ui, viewport| {
            // Preview::show uploads on first use. Laying out off-screen cards
            // would synchronously create a texture for the entire selection.
            let origin = ui.min_rect().min;
            let mut x = 0.;
            for (i, row) in rows.iter_mut().enumerate().take(count) {
                let divider = match i.checked_sub(1).and_then(|j| state.stops.get(j)) {
                    None => 0.,
                    Some(stop) if stop.active => 62. + gap,
                    Some(_) => 22. + gap,
                };
                let width = 122. + divider;
                if x <= viewport.right() && x + width >= viewport.left() {
                    let rect = Rect::from_min_size(origin + vec2(x, 0.), vec2(width, height));
                    ui.scope_builder(egui::UiBuilder::new().id_salt(i).max_rect(rect), |ui| {
                        ui.horizontal_top(|ui| {
                            if i > 0 {
                                changed |= show_stop_divider(ui, state, i - 1, accent);
                            }
                            changed |= show_frame_card(ui, state, row, i, accent);
                        });
                    });
                }
                x += width + gap;
            }
            ui.set_min_size(vec2(x, height));
        });
    changed
}

fn show_stop_divider(ui: &mut Ui, state: &mut State, boundary: usize, accent: Color32) -> bool {
    let Some(stop) = state.stops.get(boundary).cloned() else {
        return false;
    };
    let mut toggled = false;
    ui.vertical(|ui| {
        ui.set_width(if stop.active { 62. } else { 22. });
        ui.add_space(10.);
        if stop.active {
            let label = RichText::new(stop.short_label())
                .size(10.)
                .color(theme::TEXT_ON_COPPER);
            let btn = egui::Button::new(label)
                .fill(accent)
                .min_size(vec2(58., 22.));
            let hover = format!(
                "{}\n{}",
                stop.detail(),
                tr("Click to bridge across this stop.")
            );
            if ui.add(btn).on_hover_text(hover).clicked() {
                toggled = true;
            }
            let (rect, _) = ui.allocate_exact_size(vec2(58., 72.), egui::Sense::hover());
            ui.painter()
                .vline(rect.center().x, rect.y_range(), Stroke::new(2., accent));
        } else {
            let hover = if let Some(reason) = &stop.detected {
                tr_format!("{0} (dismissed). Click to restore stop.", reason.detail())
            } else {
                tr("Click to insert a stop between these frames.").into()
            };
            let btn = egui::Button::new(RichText::new("|").size(11.))
                .frame(false)
                .min_size(vec2(18., 92.));
            if ui.add(btn).on_hover_text(hover).clicked() {
                toggled = true;
            }
        }
    });
    if toggled {
        state.toggle_stop(boundary);
        true
    } else {
        false
    }
}

fn show_frame_card(
    ui: &mut Ui,
    state: &mut State,
    row: &mut Row,
    index: usize,
    accent: Color32,
) -> bool {
    let mut changed = false;
    let is_selected = state.selected == index;
    let frame = &state.frames[index];
    let is_kf = frame.keyframe && !frame.failed;
    let fill = if is_selected {
        theme::BG_SELECTED_ROW
    } else if is_kf {
        theme::BG_CARD_ELEVATED
    } else {
        theme::BG_CARD
    };
    let stroke = if is_selected {
        Stroke::new(1.5, accent)
    } else if is_kf {
        Stroke::new(1.0, accent.gamma_multiply(0.65))
    } else {
        Stroke::new(1.0, theme::BORDER_HAIRLINE)
    };
    let card_frame = egui::Frame::new()
        .fill(fill)
        .stroke(stroke)
        .corner_radius(3)
        .inner_margin(4.);

    let mut select_clicked = false;
    let mut key_toggled = false;
    card_frame.show(ui, |ui| {
        ui.set_width(110.);
        ui.vertical(|ui| {
            let preview_clicked = if let Some(after) = row.after.as_mut() {
                after.show(ui, 108., 66.)
            } else if let Some(before) = row.before.as_mut() {
                before.show(ui, 108., 66.)
            } else {
                let (rect, resp) = ui.allocate_exact_size(vec2(108., 66.), egui::Sense::click());
                ui.painter().rect_filled(rect, 2, theme::BG_DEEP);
                resp.clicked()
            };
            if preview_clicked {
                select_clicked = true;
            }
            let title = format!("#{} {}", index + 1, name(&frame.meta.path));
            let title_resp = ui.add(
                egui::Label::new(RichText::new(title).size(11.))
                    .truncate()
                    .sense(egui::Sense::click()),
            );
            if title_resp.clicked() {
                select_clicked = true;
            }
            ui.horizontal(|ui| {
                let time_text = frame
                    .meta
                    .time_label()
                    .unwrap_or_else(|| tr_format!("Seg {0}", frame.segment + 1));
                ui.weak(RichText::new(time_text).size(10.));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if !frame.failed {
                        let key_label = if is_kf { tr("Key") } else { tr("+ Key") };
                        if ui
                            .add(
                                egui::Button::new(RichText::new(key_label).size(10.))
                                    .selected(is_kf),
                            )
                            .on_hover_text(if is_kf {
                                tr("Remove keyframe")
                            } else {
                                tr("Mark as keyframe")
                            })
                            .clicked()
                        {
                            key_toggled = true;
                        }
                    }
                });
            });
            let status = if frame.failed {
                RichText::new(tr("Error"))
                    .size(10.)
                    .color(ui.visuals().error_fg_color)
            } else {
                match frame.role {
                    Role::Keyframe { edited: true } => {
                        RichText::new(tr("Keyframe*")).size(10.).color(accent)
                    }
                    Role::Keyframe { edited: false } => {
                        RichText::new(tr("Keyframe")).size(10.).color(accent)
                    }
                    Role::Interpolated { .. } => {
                        RichText::new(format!("{:+.2} EV", frame.proposed.exposure))
                            .size(10.)
                            .color(theme::TEXT_PRIMARY)
                    }
                    Role::Held { .. } => {
                        RichText::new(tr("Held")).size(10.).color(theme::TEXT_MUTED)
                    }
                    Role::Unchanged => RichText::new(tr("Unchanged"))
                        .size(10.)
                        .color(theme::TEXT_MUTED),
                    Role::Unavailable => RichText::new(tr("Unavailable"))
                        .size(10.)
                        .color(ui.visuals().error_fg_color),
                }
            };
            if ui
                .add(egui::Label::new(status).sense(egui::Sense::click()))
                .clicked()
            {
                select_clicked = true;
            }
        });
    });

    if select_clicked {
        state.selected = index;
    }
    if key_toggled {
        state.selected = index;
        state.toggle_keyframe(index);
        changed = true;
    }
    changed
}

fn show_trajectory_curve(ui: &mut Ui, state: &mut State) {
    let n = state.frames.len();
    if n < 2 {
        return;
    }
    let width = ui.available_width().max(180.);
    let (rect, response) = ui.allocate_exact_size(vec2(width, 52.), egui::Sense::click());
    let painter = ui.painter_at(rect);
    let accent = theme::appearance(ui).accent();
    painter.rect_filled(rect, 3, theme::BG_DEEP);
    painter.rect_stroke(
        rect,
        3,
        Stroke::new(1., theme::BORDER_HAIRLINE),
        egui::StrokeKind::Inside,
    );

    let pad_x = 14.;
    let pad_y = 8.;
    let x_of = |i: usize| -> f32 {
        let t = i as f32 / (n - 1).max(1) as f32;
        rect.left() + pad_x + t * (rect.width() - 2. * pad_x).max(1.)
    };
    let max_ev = state
        .frames
        .iter()
        .filter(|f| !f.failed)
        .map(|f| f.proposed.exposure.abs())
        .fold(1.0f32, f32::max);
    let y_of_ev = |ev: f32| -> f32 {
        let norm = (ev / max_ev).clamp(-1., 1.);
        rect.center().y - norm * (rect.height() * 0.5 - pad_y)
    };

    // Subtle alternating segment fills
    let segments = state.segments();
    for (seg_idx, (start, end)) in segments.iter().enumerate() {
        if seg_idx % 2 == 1 {
            let left = if *start == 0 {
                rect.left()
            } else {
                0.5 * (x_of(*start - 1) + x_of(*start))
            };
            let right = if *end + 1 >= n {
                rect.right()
            } else {
                0.5 * (x_of(*end) + x_of(*end + 1))
            };
            painter.rect_filled(
                Rect::from_min_max(pos2(left, rect.top() + 1.), pos2(right, rect.bottom() - 1.)),
                0,
                Color32::from_white_alpha(8),
            );
        }
    }

    // Zero baseline
    painter.hline(
        rect.x_range(),
        rect.center().y,
        Stroke::new(1., theme::BORDER_HAIRLINE),
    );

    // Draw exposure curve per segment (never bridges an active stop!)
    for (start, end) in &segments {
        let pts: Vec<Pos2> = (*start..=*end)
            .filter(|&i| !state.frames[i].failed)
            .map(|i| pos2(x_of(i), y_of_ev(state.frames[i].proposed.exposure)))
            .collect();
        if pts.len() >= 2 {
            painter.add(egui::Shape::line(pts, Stroke::new(1.8, accent)));
        }
    }

    // Draw active stop bars
    for (boundary, stop) in state.stops.iter().enumerate() {
        if stop.active {
            let x = 0.5 * (x_of(boundary) + x_of(boundary + 1));
            painter.vline(
                x,
                rect.y_range(),
                Stroke::new(1.5, Color32::from_rgb(245, 158, 11)),
            );
        }
    }

    // Draw frame markers
    for (i, frame) in state.frames.iter().enumerate() {
        if frame.failed {
            continue;
        }
        let center = pos2(x_of(i), y_of_ev(frame.proposed.exposure));
        if frame.keyframe {
            painter.circle_filled(center, 4.0, accent);
        } else {
            painter.circle_filled(center, 2.5, theme::TEXT_MUTED);
        }
        if i == state.selected {
            painter.circle_stroke(center, 6.5, Stroke::new(1.4, Color32::WHITE));
        }
    }

    if response.clicked()
        && let Some(pos) = response.interact_pointer_pos()
    {
        let frac =
            ((pos.x - (rect.left() + pad_x)) / (rect.width() - 2. * pad_x).max(1.)).clamp(0., 1.);
        state.selected = (frac * (n - 1) as f32).round() as usize;
    }
    response.on_hover_text(tr(
        "Exposure curve across chronological frames. Vertical markers show stops. Click to select a frame.",
    ));
}

fn show_interpolation_options(ui: &mut Ui, state: &mut State) -> bool {
    let before = state.options;
    ui.horizontal_wrapped(|ui| {
        ui.weak(tr("Interpolate:"));
        ui.checkbox(&mut state.options.exposure, tr("Exposure"));
        ui.checkbox(&mut state.options.wb, tr("White balance"));
        ui.checkbox(&mut state.options.tone, tr("Tone"));
        ui.checkbox(&mut state.options.presence, tr("Presence"));
        ui.separator();
        ui.checkbox(&mut state.options.hold_edges, tr("Hold edge keyframes"))
            .on_hover_text(tr(
                "Extend the first or last keyframe of a segment to frames before or after it, stopping at scene breaks.",
            ));
    });
    if state.options != before {
        state.recompute();
        true
    } else {
        false
    }
}

fn show_keyframe_editor(
    ui: &mut Ui,
    state: &mut State,
    rows: &mut [Row],
    max_height: f32,
    inspect: &mut Option<usize>,
) -> bool {
    let idx = state.selected.min(state.frames.len().saturating_sub(1));
    let mut changed = false;
    let total = state.frames.len();
    let role_text = state.role_label(idx);
    let opts = state.options;

    ui.columns(2, |cols| {
        // Left column: before/after preview + metadata + keyframe controls
        let left = &mut cols[0];
        let frame = &state.frames[idx];
        left.horizontal_wrapped(|ui| {
            ui.strong(format!("#{} · {}", idx + 1, name(&frame.meta.path)));
            ui.weak(tr_format!("Segment {0}", frame.segment + 1));
            ui.weak(role_text);
        });
        let exif = frame.meta.exif_summary();
        if !exif.is_empty() {
            left.small(exif);
        }
        if frame.failed {
            if let Some(row) = rows.get(idx) {
                for note in &row.notes {
                    left.colored_label(left.visuals().error_fg_color, note);
                }
            }
        } else if let Some(row) = rows.get_mut(idx) {
            let preview_w = ((left.available_width() - 10.) * 0.5).max(90.);
            let preview_h = (max_height - 95.).clamp(110., 240.);
            left.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.small(tr("Before"));
                    if let Some(before) = row.before.as_mut()
                        && before.show(ui, preview_w, preview_h)
                    {
                        *inspect = Some(idx);
                    }
                });
                ui.vertical(|ui| {
                    ui.small(tr("Proposed"));
                    if let Some(after) = row.after.as_mut() {
                        if after.show(ui, preview_w, preview_h) {
                            *inspect = Some(idx);
                        }
                    } else if state.frame_has_change(idx) {
                        if state.preview_revision[idx] == state.revision {
                            ui.weak(tr("Preview unavailable"));
                        } else {
                            ui.weak(tr("Updating preview…"));
                        }
                    } else {
                        ui.weak(tr("No changes"));
                    }
                });
            });
        }
        left.add_space(4.);
        let mut toggle_kf = false;
        let mut reset_kf = false;
        let mut step: isize = 0;
        let is_kf = state.frames[idx].keyframe;
        let failed = state.frames[idx].failed;
        let kf_dirty = is_kf && state.frames[idx].key_values != state.frames[idx].original;
        left.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(
                    !failed,
                    egui::Button::new(if is_kf {
                        tr("Remove keyframe")
                    } else {
                        tr("Mark as keyframe")
                    }),
                )
                .clicked()
            {
                toggle_kf = true;
            }
            if kf_dirty && ui.button(tr("Reset keyframe")).clicked() {
                reset_kf = true;
            }
            if ui
                .add_enabled(idx > 0, egui::Button::new(tr("Previous")))
                .clicked()
            {
                step = -1;
            }
            if ui
                .add_enabled(idx + 1 < total, egui::Button::new(tr("Next")))
                .clicked()
            {
                step = 1;
            }
        });
        if toggle_kf {
            state.toggle_keyframe(idx);
            changed = true;
        }
        if reset_kf {
            state.reset_keyframe(idx);
            changed = true;
        }
        if step != 0 {
            state.selected = idx.saturating_add_signed(step).min(total - 1);
        }

        // Right column: editable sliders
        let right = &mut cols[1];
        let active_idx = state.selected.min(state.frames.len().saturating_sub(1));
        let frame = &state.frames[active_idx];
        if frame.failed {
            right.weak(tr("This photo could not be read and will be skipped."));
            return;
        }
        right.strong(if frame.keyframe {
            tr("Keyframe adjustments")
        } else {
            tr("Adjustments (editing marks this photo as a keyframe)")
        });
        let mut values = if frame.keyframe {
            frame.key_values
        } else {
            frame.proposed
        };
        let before = values;
        egui::ScrollArea::vertical()
            .id_salt("shoot-timeline-sliders")
            .max_height((max_height - 26.).max(140.))
            .show(right, |ui| {
                edit_adjustment_sliders(ui, &mut values, opts);
            });
        if values != before {
            state.set_keyframe_values(active_idx, values);
            changed = true;
        }
    });

    changed
}

fn edit_adjustment_sliders(ui: &mut Ui, v: &mut Adjustments, opts: Options) {
    ui.add_enabled_ui(opts.exposure, |ui| {
        ui.add(
            egui::Slider::new(&mut v.exposure, -5.0..=5.0)
                .step_by(0.01)
                .fixed_decimals(2)
                .suffix(" EV")
                .text(tr("Exposure")),
        );
    });
    ui.add_enabled_ui(opts.wb, |ui| {
        ui.add(
            egui::Slider::new(&mut v.temperature, -100.0..=100.0)
                .step_by(1.0)
                .text(tr("Temperature")),
        );
        ui.add(
            egui::Slider::new(&mut v.tint, -100.0..=100.0)
                .step_by(1.0)
                .text(tr("Tint")),
        );
    });
    ui.add_enabled_ui(opts.tone, |ui| {
        ui.add(
            egui::Slider::new(&mut v.contrast, -100.0..=100.0)
                .step_by(1.0)
                .text(tr("Contrast")),
        );
        ui.add(
            egui::Slider::new(&mut v.highlights, -100.0..=100.0)
                .step_by(1.0)
                .text(tr("Highlights")),
        );
        ui.add(
            egui::Slider::new(&mut v.shadows, -100.0..=100.0)
                .step_by(1.0)
                .text(tr("Shadows")),
        );
        ui.add(
            egui::Slider::new(&mut v.whites, -100.0..=100.0)
                .step_by(1.0)
                .text(tr("Whites")),
        );
        ui.add(
            egui::Slider::new(&mut v.blacks, -100.0..=100.0)
                .step_by(1.0)
                .text(tr("Blacks")),
        );
    });
    ui.add_enabled_ui(opts.presence, |ui| {
        ui.add(
            egui::Slider::new(&mut v.texture, -100.0..=100.0)
                .step_by(1.0)
                .text(tr("Texture")),
        );
        ui.add(
            egui::Slider::new(&mut v.clarity, -100.0..=100.0)
                .step_by(1.0)
                .text(tr("Clarity")),
        );
        ui.add(
            egui::Slider::new(&mut v.dehaze, -100.0..=100.0)
                .step_by(1.0)
                .text(tr("Dehaze")),
        );
        ui.add(
            egui::Slider::new(&mut v.vibrance, -100.0..=100.0)
                .step_by(1.0)
                .text(tr("Vibrance")),
        );
        ui.add(
            egui::Slider::new(&mut v.saturation, -100.0..=100.0)
                .step_by(1.0)
                .text(tr("Saturation")),
        );
    });
}

fn show_review_list(
    ui: &mut Ui,
    session: &mut Session,
    rows: &mut [Row],
    page: &mut usize,
    inspect: &mut Option<usize>,
    max_height: f32,
    visible_previews: &mut Vec<usize>,
) {
    let state = &mut session.state;
    let mut visible: Vec<usize> = (0..state.frames.len().min(rows.len()))
        .filter(|&i| {
            state.show_unchanged_in_review || state.frame_has_change(i) || state.frames[i].failed
        })
        .collect();
    let total_pages = visible.len().div_ceil(REVIEW_PAGE_SIZE).max(1);
    if *page >= total_pages {
        *page = total_pages - 1;
    }

    ui.horizontal_wrapped(|ui| {
        for (label, value) in [(tr("All"), true), (tr("None"), false)] {
            if ui.button(label).clicked() {
                state.set_all_selected(rows, value);
            }
        }
        if ui
            .checkbox(
                &mut state.show_unchanged_in_review,
                tr("Show unchanged frames"),
            )
            .changed()
        {
            *page = 0;
        }
        if visible.len() > REVIEW_PAGE_SIZE {
            if ui
                .add_enabled(*page > 0, egui::Button::new(tr("Previous")))
                .clicked()
            {
                *page -= 1;
            }
            ui.label(format!("{} / {}", *page + 1, total_pages));
            if ui
                .add_enabled(
                    (*page + 1) * REVIEW_PAGE_SIZE < visible.len(),
                    egui::Button::new(tr("Next")),
                )
                .clicked()
            {
                *page += 1;
            }
        }
    });

    if visible.is_empty() {
        ui.add_space(8.);
        ui.weak(tr(
            "No proposed changes yet. Edit a keyframe in Timeline & Keyframes to interpolate adjustments.",
        ));
        return;
    }

    let page_slice: Vec<usize> = visible
        .drain(..)
        .skip(*page * REVIEW_PAGE_SIZE)
        .take(REVIEW_PAGE_SIZE)
        .collect();
    visible_previews.extend_from_slice(&page_slice);

    egui::ScrollArea::vertical()
        .id_salt(("shoot-timeline-review", *page))
        .max_height(max_height)
        .show(ui, |ui| {
            for index in page_slice {
                let row = &mut rows[index];
                state.ensure_notes(index, row);
                ui.separator();
                ui.push_id(index, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        if let Some(c) = &row.change {
                            let valid = c.valid();
                            let before_sel = row.selected;
                            ui.add_enabled(valid, egui::Checkbox::without_text(&mut row.selected));
                            if row.selected != before_sel {
                                if row.selected {
                                    state.user_excluded.remove(&index);
                                } else {
                                    state.user_excluded.insert(index);
                                }
                            }
                        }
                        for p in [&mut row.before, &mut row.after].into_iter().flatten() {
                            if p.show(ui, 124., 82.) {
                                *inspect = Some(index);
                            }
                        }
                        if row.after.is_none() && state.preview_revision[index] == state.revision {
                            ui.weak(tr("Preview unavailable"));
                        }
                        ui.vertical(|ui| {
                            let title = format!("#{} {}", index + 1, name(&row.path));
                            if ui.selectable_label(false, title).clicked() {
                                *inspect = Some(index);
                            }
                            for note in &row.notes {
                                if row.failed {
                                    ui.colored_label(ui.visuals().error_fg_color, note);
                                } else {
                                    ui.label(note);
                                }
                            }
                        });
                    });
                });
            }
        });
}
