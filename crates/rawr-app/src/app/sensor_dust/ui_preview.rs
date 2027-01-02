//! Review & Preview tab for Intelligent Sensor Dust Removal:
//! interactive sensor defect overlay map, zoomed Before/After Heal preview with
//! optional Visualize Spots contrast mode, per-defect review/exclude & radius tuning,
//! and camera map save/rename/delete controls.

use super::model::{DefectKind, SensorDefect, SensorDefectMap, SensorFingerprint};
use super::ui::{UiAction, UiDraft, UiView};
use crate::i18n::tr;
use crate::theme;
use egui::{Color32, Pos2, Rect, RichText, Stroke, TextureHandle, Ui, pos2, vec2};

/// Lazily uploaded GPU textures owned by `SensorDust` for the Review tab.
#[derive(Default)]
pub(super) struct PreviewTextures {
    pub full_key: Option<String>,
    pub full_tex: Option<TextureHandle>,
    pub crop_key: Option<(String, String, u32, bool)>,
    pub before_crop: Option<TextureHandle>,
    pub after_crop: Option<TextureHandle>,
}

impl PreviewTextures {
    pub(super) fn invalidate_crops(&mut self) {
        self.crop_key = None;
        self.before_crop = None;
        self.after_crop = None;
    }

    pub(super) fn clear(&mut self) {
        self.full_key = None;
        self.full_tex = None;
        self.invalidate_crops();
    }
}

pub(super) fn render_review_tab(
    ui: &mut Ui,
    draft: &mut UiDraft,
    view: &mut UiView<'_>,
    action: &mut UiAction,
) {
    let Some(sensor) = view.working_sensor else {
        ui.weak(tr(
            "Scan a Library selection or choose a saved camera defect map on the left to review defects.",
        ));
        return;
    };

    render_sensor_header(ui, sensor, view.active_saved_map, draft, view.dirty, action);
    ui.add_space(6.0);

    // Top visual inspection area: full-frame sensor defect overlay + zoomed Before/After crop.
    render_visual_inspector(ui, draft, view, action);
    ui.add_space(8.0);

    // Defect review & exclude list.
    render_defect_list(ui, draft, view.working_defects, action);

    // Saved map metadata / save / delete controls.
    ui.add_space(8.0);
    ui.separator();
    render_map_persistence_bar(ui, draft, view, action);
}

fn render_sensor_header(
    ui: &mut Ui,
    sensor: &SensorFingerprint,
    saved_map: Option<&SensorDefectMap>,
    draft: &UiDraft,
    dirty: bool,
    action: &mut UiAction,
) {
    ui.horizontal_wrapped(|ui| {
        ui.strong(sensor.summary_label());
        if let Some(saved) = saved_map {
            if dirty {
                ui.colored_label(Color32::from_rgb(250, 204, 21), tr("Unsaved changes"));
            } else if saved.source_photo_count > 0 {
                ui.weak(tr_format!(
                    "Saved map ({0} photos · {1} scenes)",
                    saved.source_photo_count,
                    saved.distinct_scene_count
                ));
            } else {
                ui.weak(tr("Saved map"));
            }
        } else {
            ui.colored_label(theme::ACCENT_COPPER_TEXT, tr("Unsaved scan result"));
        }
        if let Some(idx) = draft.selected_defect_idx {
            ui.weak(tr_format!("Inspecting #{0}", idx + 1));
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button(tr("Continue to Apply")).clicked() {
                *action = UiAction::SwitchToApply;
            }
        });
    });
}

fn render_visual_inspector(
    ui: &mut Ui,
    draft: &mut UiDraft,
    view: &UiView<'_>,
    action: &mut UiAction,
) {
    let total_w = ui.available_width();
    let map_w = (total_w * 0.50).clamp(200.0, 340.0);
    let map_h = 200.0;

    ui.horizontal_top(|ui| {
        ui.vertical(|ui| {
            ui.set_width(map_w);
            ui.horizontal(|ui| {
                ui.strong(tr("Sensor Defect Map"));
                if let Some(name) = view.preview_source_name {
                    ui.small(RichText::new(name).color(theme::TEXT_MUTED));
                }
            });
            paint_sensor_overlay_map(
                ui,
                vec2(map_w, map_h),
                view.working_sensor,
                view.working_defects,
                draft.selected_defect_idx,
                view.full_preview_tex,
                action,
            );
            ui.small(
                RichText::new(tr(
                    "Click a marker to inspect. Amber = dust, cyan = hot/dead pixel, gray = excluded.",
                ))
                .color(theme::TEXT_MUTED),
            );
        });

        ui.separator();

        ui.vertical(|ui| {
            ui.horizontal_wrapped(|ui| {
                ui.strong(tr("Before / After Heal Preview"));
                if ui
                    .checkbox(&mut draft.visualize_spots, tr("Visualize spots"))
                    .on_hover_text(tr(
                        "High-contrast local edge filter to highlight faint dust specks",
                    ))
                    .changed()
                {
                    *action = UiAction::PreviewModeChanged;
                }
            });

            if let Some(idx) = draft.selected_defect_idx
                && let Some(defect) = view.working_defects.get(idx)
            {
                let crop_edge = ((ui.available_width() - 18.0) * 0.5).clamp(96.0, 152.0);
                if let (Some(before_tex), Some(after_tex)) =
                    (view.before_crop_tex, view.after_crop_tex)
                {
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.small(if draft.visualize_spots {
                                tr("Before (Spot Filter)")
                            } else {
                                tr("Before")
                            });
                            let resp = ui.add(
                                egui::Image::new(before_tex)
                                    .fit_to_exact_size(vec2(crop_edge, crop_edge)),
                            );
                            paint_center_reticle(ui, resp.rect, defect);
                        });
                        ui.vertical(|ui| {
                            ui.small(tr("After (Heal Spot)"));
                            ui.add(
                                egui::Image::new(after_tex)
                                    .fit_to_exact_size(vec2(crop_edge, crop_edge)),
                            );
                        });
                    });
                } else {
                    ui.weak(tr(
                        "Preview image unavailable — run Check Selection Compatibility to preview on a photo.",
                    ));
                }
                ui.small(tr_format!(
                    "{0} at ({1}%, {2}%) · Radius {3}% · Confidence {4}% · Seen in {5}/{6} frames ({7} scenes)",
                    defect.kind.label(),
                    format_args!("{:.1}", defect.sensor_uv[0] * 100.0),
                    format_args!("{:.1}", defect.sensor_uv[1] * 100.0),
                    format_args!("{:.2}", defect.radius * 100.0),
                    format_args!("{:.0}", defect.confidence * 100.0),
                    defect.seen_frames,
                    defect.eligible_frames.max(defect.seen_frames),
                    defect.distinct_scenes
                ));
            } else if view.working_defects.is_empty() {
                ui.weak(tr("No recurring sensor defects in this map."));
            } else {
                ui.weak(tr(
                    "Select a defect below or click a marker on the map to inspect Before / After.",
                ));
            }
        });
    });
}

fn paint_sensor_overlay_map(
    ui: &mut Ui,
    max_size: egui::Vec2,
    sensor: Option<&SensorFingerprint>,
    defects: &[SensorDefect],
    selected_idx: Option<usize>,
    preview_tex: Option<&TextureHandle>,
    action: &mut UiAction,
) {
    let aspect = sensor
        .map(|s| s.sensor_width.max(1) as f32 / s.sensor_height.max(1) as f32)
        .unwrap_or(1.5);
    let draw_size = if max_size.x / max_size.y > aspect {
        vec2(max_size.y * aspect, max_size.y)
    } else {
        vec2(max_size.x, (max_size.x / aspect).max(90.0))
    };

    let (rect, resp) = ui.allocate_exact_size(draw_size, egui::Sense::click());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 3.0, theme::BG_DEEP);

    if let Some(tex) = preview_tex {
        painter.image(
            tex.id(),
            rect,
            Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)),
            Color32::WHITE,
        );
    } else {
        // Subtle 3x3 sensor grid when no photo preview is loaded yet.
        let grid_stroke = Stroke::new(1.0, theme::BORDER_HAIRLINE);
        for k in 1..3 {
            let t = k as f32 / 3.0;
            let x = rect.left() + rect.width() * t;
            let y = rect.top() + rect.height() * t;
            painter.line_segment([pos2(x, rect.top()), pos2(x, rect.bottom())], grid_stroke);
            painter.line_segment([pos2(rect.left(), y), pos2(rect.right(), y)], grid_stroke);
        }
    }

    for (idx, defect) in defects.iter().enumerate() {
        let center = pos2(
            rect.left() + defect.sensor_uv[0] * rect.width(),
            rect.top() + defect.sensor_uv[1] * rect.height(),
        );
        let r_px = (defect.radius * rect.height()).clamp(4.0, 22.0);
        let is_selected = selected_idx == Some(idx);
        let color = if !defect.enabled {
            Color32::from_gray(130)
        } else if defect.kind == DefectKind::Dust {
            Color32::from_rgb(245, 165, 66)
        } else {
            Color32::from_rgb(72, 210, 235)
        };
        let stroke_w = if is_selected { 2.2 } else { 1.4 };
        painter.circle_stroke(
            center,
            r_px + 1.0,
            Stroke::new(stroke_w + 1.2, Color32::BLACK),
        );
        painter.circle_stroke(center, r_px, Stroke::new(stroke_w, color));
        if is_selected {
            painter.circle_stroke(center, r_px + 4.5, Stroke::new(1.2, Color32::WHITE));
        }
    }

    if resp.clicked()
        && let Some(pos) = resp.interact_pointer_pos()
    {
        let mut best: Option<(usize, f32)> = None;
        for (idx, defect) in defects.iter().enumerate() {
            let center = pos2(
                rect.left() + defect.sensor_uv[0] * rect.width(),
                rect.top() + defect.sensor_uv[1] * rect.height(),
            );
            let dist = center.distance(pos);
            let hit_r = (defect.radius * rect.height()).clamp(8.0, 24.0) + 6.0;
            if dist <= hit_r && best.is_none_or(|(_, bd)| dist < bd) {
                best = Some((idx, dist));
            }
        }
        if let Some((idx, _)) = best {
            *action = UiAction::SelectDefect(idx);
        }
    }
}

fn paint_center_reticle(ui: &Ui, rect: Rect, defect: &SensorDefect) {
    let painter = ui.painter_at(rect);
    let center = rect.center();
    // Crop spans 4.5x radius on each half -> defect radius is ~1/9 of crop width.
    let r = (rect.height() / 9.0).clamp(6.0, rect.height() * 0.35);
    let color = if defect.kind == DefectKind::Dust {
        Color32::from_rgb(245, 165, 66)
    } else {
        Color32::from_rgb(72, 210, 235)
    };
    painter.circle_stroke(center, r, Stroke::new(1.4, color));
}

fn render_defect_list(
    ui: &mut Ui,
    draft: &mut UiDraft,
    defects: &mut [SensorDefect],
    action: &mut UiAction,
) {
    let enabled_count = defects.iter().filter(|d| d.enabled).count();
    ui.horizontal_wrapped(|ui| {
        ui.strong(tr_format!(
            "Detected Sensor Defects ({0} / {1} enabled)",
            enabled_count,
            defects.len()
        ));
        if !defects.is_empty() {
            if ui.small_button(tr("Enable All")).clicked() {
                for d in defects.iter_mut() {
                    d.enabled = true;
                }
                *action = UiAction::DefectsModified;
            }
            if ui.small_button(tr("Exclude All")).clicked() {
                for d in defects.iter_mut() {
                    d.enabled = false;
                }
                *action = UiAction::DefectsModified;
            }
            if ui.small_button(tr("Dust Only")).clicked() {
                for d in defects.iter_mut() {
                    d.enabled = d.kind == DefectKind::Dust;
                }
                *action = UiAction::DefectsModified;
            }
        }
    });

    if defects.is_empty() {
        ui.weak(tr(
            "No recurring sensor dust or hot pixels detected. Try scanning more diverse photos with bright/smooth sky or wall areas.",
        ));
        return;
    }

    let mut modified = false;
    let mut select_idx: Option<usize> = None;

    egui::ScrollArea::vertical()
        .id_salt("sensor_dust_defect_rows")
        .max_height(155.0)
        .show(ui, |ui| {
            for (idx, defect) in defects.iter_mut().enumerate() {
                let is_selected = draft.selected_defect_idx == Some(idx);
                let fill = if is_selected {
                    ui.visuals().selection.bg_fill
                } else {
                    theme::BG_SURFACE
                };
                egui::Frame::new()
                    .fill(fill)
                    .corner_radius(3.0)
                    .inner_margin(egui::Margin::symmetric(6, 3))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            if ui.checkbox(&mut defect.enabled, "").changed() {
                                modified = true;
                            }
                            let label = format!(
                                "#{} · {} ({:.1}%, {:.1}%)",
                                idx + 1,
                                defect.kind.label(),
                                defect.sensor_uv[0] * 100.0,
                                defect.sensor_uv[1] * 100.0
                            );
                            if ui.selectable_label(is_selected, label).clicked() {
                                select_idx = Some(idx);
                            }
                            ui.weak(tr_format!(
                                "{0}% · {1} scenes",
                                (defect.confidence * 100.0).round() as u32,
                                defect.distinct_scenes
                            ));
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let max_r = if defect.kind == DefectKind::Dust {
                                        8.0
                                    } else {
                                        2.0
                                    };
                                    let mut r_pct = defect.radius * 100.0;
                                    let slider = ui.add(
                                        egui::Slider::new(&mut r_pct, 0.4..=max_r)
                                            .show_value(true)
                                            .suffix("%")
                                            .max_decimals(2),
                                    );
                                    if slider.changed() {
                                        defect.radius = (r_pct * 0.01).clamp(0.004, max_r * 0.01);
                                        modified = true;
                                        select_idx = Some(idx);
                                    }
                                    ui.small(tr("Size"));
                                },
                            );
                        });
                    });
                ui.add_space(2.0);
            }
        });

    if modified {
        if let Some(idx) = select_idx {
            draft.selected_defect_idx = Some(idx);
        }
        *action = UiAction::DefectsModified;
    } else if let Some(idx) = select_idx {
        *action = UiAction::SelectDefect(idx);
    }
}

fn render_map_persistence_bar(
    ui: &mut Ui,
    draft: &mut UiDraft,
    view: &UiView<'_>,
    action: &mut UiAction,
) {
    ui.strong(tr("Camera Defect Map Persistence"));
    let mut meta_changed = false;
    egui::Grid::new("sensor_dust_map_meta")
        .num_columns(2)
        .spacing([10.0, 4.0])
        .show(ui, |ui| {
            ui.label(tr("Map name"));
            meta_changed |= ui
                .add(
                    egui::TextEdit::singleline(&mut draft.map_name)
                        .hint_text(tr("e.g. Sony A7R V Sensor Map"))
                        .char_limit(64),
                )
                .changed();
            ui.end_row();
            ui.label(tr("Notes"));
            meta_changed |= ui
                .add(
                    egui::TextEdit::singleline(&mut draft.map_notes)
                        .hint_text(tr("Optional cleaning date or aperture notes"))
                        .char_limit(180),
                )
                .changed();
            ui.end_row();
        });
    if meta_changed {
        *action = UiAction::MapMetadataChanged;
    }

    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        let valid_name = !draft.map_name.trim().is_empty();
        let save_label = if view.active_saved_map.is_some() {
            tr("Save Map Changes")
        } else {
            tr("Save as Camera Map")
        };
        if ui
            .add_enabled(valid_name, egui::Button::new(save_label))
            .clicked()
        {
            *action = UiAction::SaveMap;
        }
        if let Some(saved) = view.active_saved_map {
            if view.dirty && ui.button(tr("Revert")).clicked() {
                *action = UiAction::RevertMap;
            }
            let confirming = draft.confirm_delete_id.as_deref() == Some(saved.id.as_str());
            if confirming {
                if ui
                    .button(RichText::new(tr("Confirm Delete")).color(ui.visuals().error_fg_color))
                    .clicked()
                {
                    *action = UiAction::DeleteMap(saved.id.clone());
                }
                if ui.button(tr("Cancel")).clicked() {
                    draft.confirm_delete_id = None;
                }
            } else if ui.button(tr("Delete Map")).clicked() {
                draft.confirm_delete_id = Some(saved.id.clone());
            }
        }
    });
}
