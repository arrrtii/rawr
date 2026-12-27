use super::image_ops::{fit_rect_preserving_aspect, truncate_label};
use super::{ModulesAction, UV_FULL};
use crate::i18n::tr;
use crate::theme;
use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Layout, Margin, Rect, RichText, Sense, Shape,
    Stroke, StrokeKind, Ui, pos2, vec2,
};
use rawr_catalog::CatalogEntry;
use std::path::PathBuf;

/// Interactive playback, frame scrubbing, still capture, and graded export state
/// for the darkroom Video panel.
pub struct VideoPlayerState {
    pub loaded_path: Option<PathBuf>,
    pub probe: Option<rawr_platform::VideoProbeInfo>,
    pub current_time_sec: f32,
    pub playing: bool,
    pub last_step_time_sec: f64,
    pub frame_texture: Option<egui::TextureHandle>,
    pub exporting: bool,
    pub status_message: Option<String>,
    pub apply_develop_grade_on_export: bool,
}

impl std::fmt::Debug for VideoPlayerState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VideoPlayerState")
            .field("loaded_path", &self.loaded_path)
            .field("probe", &self.probe)
            .field("current_time_sec", &self.current_time_sec)
            .field("playing", &self.playing)
            .field("last_step_time_sec", &self.last_step_time_sec)
            .field("has_frame_texture", &self.frame_texture.is_some())
            .field("exporting", &self.exporting)
            .field("status_message", &self.status_message)
            .field(
                "apply_develop_grade_on_export",
                &self.apply_develop_grade_on_export,
            )
            .finish()
    }
}

impl Default for VideoPlayerState {
    fn default() -> Self {
        Self {
            loaded_path: None,
            probe: None,
            current_time_sec: 0.0,
            playing: false,
            last_step_time_sec: 0.0,
            frame_texture: None,
            exporting: false,
            status_message: None,
            apply_develop_grade_on_export: true,
        }
    }
}

/// Renders a darkroom video player card with decoded frame preview, scrubbing,
/// trim In/Out controls, still PNG capture, and LUT-graded MP4 export.
pub fn render_video_panel(
    ui: &mut Ui,
    entry: &CatalogEntry,
    trim_in: Option<f32>,
    trim_out: Option<f32>,
    video_state: &mut VideoPlayerState,
) -> ModulesAction {
    let mut action = ModulesAction::default();

    let probe_duration = video_state
        .probe
        .as_ref()
        .map(|p| p.duration_sec as f32)
        .filter(|d| d.is_finite() && *d > 0.0)
        .unwrap_or(0.0);
    let duration_max = if probe_duration > 0.0 {
        probe_duration
            .max(trim_out.unwrap_or(0.0))
            .max(trim_in.unwrap_or(0.0))
            .max(1.0)
    } else {
        trim_out
            .unwrap_or(60.0)
            .max(trim_in.unwrap_or(0.0))
            .max(1.0)
    };
    video_state.current_time_sec = video_state.current_time_sec.clamp(0.0, duration_max);

    egui::Frame::new()
        .fill(theme::BG_PANEL)
        .corner_radius(CornerRadius::same(10))
        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
        .inner_margin(Margin::same(16))
        .show(ui, |ui| {
            ui.set_max_width(640.0);

            // Header badge + filename + file size
            ui.horizontal(|ui| {
                egui::Frame::new()
                    .fill(theme::ACCENT_INDIGO)
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(Margin::symmetric(7, 3))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(tr("VIDEO CLIP"))
                                .size(10.5)
                                .strong()
                                .color(Color32::WHITE),
                        );
                    });
                ui.add_space(6.0);
                ui.add(
                    egui::Label::new(
                        RichText::new(&entry.file_name)
                            .size(13.5)
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .truncate(),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new(format_file_size(entry.file_size))
                            .monospace()
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                });
            });

            ui.add_space(10.0);

            // 16:9 dark cinema stage with live decoded video frame or vector emblem + playhead bar
            let stage_w = ui.available_width().clamp(240.0, 608.0);
            let stage_h = (stage_w * 9.0 / 16.0).clamp(135.0, 342.0);
            let (stage_rect, stage_resp) =
                ui.allocate_exact_size(vec2(stage_w, stage_h), Sense::click());
            let painter = ui.painter();
            painter.rect_filled(stage_rect, CornerRadius::same(8), theme::BG_CANVAS);

            if let Some(tex) = &video_state.frame_texture {
                let frame_bounds = Rect::from_min_max(
                    pos2(stage_rect.left() + 2.0, stage_rect.top() + 2.0),
                    pos2(stage_rect.right() - 2.0, stage_rect.bottom() - 28.0),
                );
                let fitted = fit_rect_preserving_aspect(frame_bounds, tex.resolution_vec2());
                painter.image(tex.id(), fitted, UV_FULL, Color32::WHITE);

                // Subtle timecode badge in top-right corner
                let tc_text = format!(
                    "{:.1}s / {:.1}s",
                    video_state.current_time_sec, duration_max
                );
                let tc_rect = Rect::from_min_max(
                    pos2(stage_rect.right() - 108.0, stage_rect.top() + 8.0),
                    pos2(stage_rect.right() - 8.0, stage_rect.top() + 26.0),
                );
                painter.rect_filled(
                    tc_rect,
                    CornerRadius::same(4),
                    Color32::from_black_alpha(170),
                );
                painter.text(
                    tc_rect.center(),
                    Align2::CENTER_CENTER,
                    tc_text,
                    FontId::monospace(10.0),
                    Color32::WHITE,
                );
            } else {
                // Center circular play emblem painted cleanly with vector primitives
                let center = stage_rect.center() - vec2(0.0, 18.0);
                painter.circle_filled(
                    center,
                    26.0,
                    Color32::from_rgba_unmultiplied(99, 102, 241, 48),
                );
                painter.circle_stroke(center, 26.0, Stroke::new(1.6, theme::ACCENT_INDIGO_HOVER));
                let tri = vec![
                    pos2(center.x - 7.0, center.y - 10.0),
                    pos2(center.x + 11.0, center.y),
                    pos2(center.x - 7.0, center.y + 10.0),
                ];
                painter.add(Shape::convex_polygon(tri, Color32::WHITE, Stroke::NONE));

                let hint = video_state
                    .status_message
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or(tr("Probing video..."));
                painter.text(
                    center + vec2(0.0, 42.0),
                    Align2::CENTER_CENTER,
                    truncate_label(hint, 64),
                    FontId::proportional(11.5),
                    theme::TEXT_MUTED,
                );
            }

            painter.rect_stroke(
                stage_rect,
                CornerRadius::same(8),
                Stroke::new(1.0, theme::BORDER_HAIRLINE),
                StrokeKind::Inside,
            );

            // Timeline trim range + playhead indicator bar near bottom of stage
            let bar_rect = Rect::from_min_max(
                pos2(stage_rect.left() + 18.0, stage_rect.bottom() - 20.0),
                pos2(stage_rect.right() - 18.0, stage_rect.bottom() - 12.0),
            );
            painter.rect_filled(bar_rect, CornerRadius::same(3), theme::BG_SURFACE);
            let in_s = trim_in.unwrap_or(0.0).max(0.0);
            let out_s = trim_out.unwrap_or(duration_max).max(in_s);
            let t0 = (in_s / duration_max).clamp(0.0, 1.0);
            let t1 = if trim_out.is_some() {
                (out_s / duration_max).clamp(t0, 1.0)
            } else {
                1.0
            };
            let span_rect = Rect::from_min_max(
                pos2(bar_rect.left() + t0 * bar_rect.width(), bar_rect.top()),
                pos2(bar_rect.left() + t1 * bar_rect.width(), bar_rect.bottom()),
            );
            painter.rect_filled(span_rect, CornerRadius::same(3), theme::ACCENT_INDIGO);

            let playhead_frac = (video_state.current_time_sec / duration_max).clamp(0.0, 1.0);
            let playhead_x = bar_rect.left() + playhead_frac * bar_rect.width();
            painter.line_segment(
                [
                    pos2(playhead_x, bar_rect.top() - 3.0),
                    pos2(playhead_x, bar_rect.bottom() + 3.0),
                ],
                Stroke::new(2.0, Color32::WHITE),
            );

            if stage_resp.clicked() {
                video_state.playing = !video_state.playing;
            }

            // Probe metadata line
            if let Some(probe) = &video_state.probe {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "{}x{} | {:.2} fps | {} | {:.1}s",
                            probe.width, probe.height, probe.fps, probe.codec, probe.duration_sec
                        ))
                        .monospace()
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                    );
                    if let Some(date) = &entry.capture_date {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(
                                RichText::new(format!("{}  {date}", tr("Captured")))
                                    .size(10.5)
                                    .color(theme::TEXT_MUTED),
                            );
                        });
                    }
                });
            }

            ui.add_space(8.0);

            // Playback & scrubbing controls directly below the stage
            ui.horizontal(|ui| {
                let play_label = if video_state.playing {
                    tr("Pause")
                } else {
                    tr("Play")
                };
                let play_btn = egui::Button::new(
                    RichText::new(play_label)
                        .size(11.5)
                        .strong()
                        .color(Color32::WHITE),
                )
                .fill(theme::ACCENT_INDIGO)
                .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO_HOVER));
                if ui.add(play_btn).clicked() {
                    video_state.playing = !video_state.playing;
                }

                if ui.small_button("-1s").clicked() {
                    video_state.current_time_sec =
                        (video_state.current_time_sec - 1.0).clamp(0.0, duration_max);
                    action.seek_video_time =
                        Some((entry.path.clone(), video_state.current_time_sec));
                }
                if ui.small_button("+1s").clicked() {
                    video_state.current_time_sec =
                        (video_state.current_time_sec + 1.0).clamp(0.0, duration_max);
                    action.seek_video_time =
                        Some((entry.path.clone(), video_state.current_time_sec));
                }

                let prev_slider_w = ui.spacing().slider_width;
                ui.spacing_mut().slider_width = (ui.available_width() - 72.0).clamp(110.0, 360.0);
                let scrub_resp = ui.add(
                    egui::Slider::new(&mut video_state.current_time_sec, 0.0..=duration_max)
                        .suffix(" s")
                        .max_decimals(1),
                );
                ui.spacing_mut().slider_width = prev_slider_w;
                if scrub_resp.changed() {
                    action.seek_video_time =
                        Some((entry.path.clone(), video_state.current_time_sec));
                }
            });

            ui.add_space(8.0);

            // Non-destructive Trim In / Out controls + Set In / Set Out snaps
            let mut in_val = trim_in.unwrap_or(0.0).max(0.0);
            let mut out_val = trim_out.unwrap_or(0.0).max(0.0);
            let mut trim_changed = false;
            let mut next_in = trim_in;
            let mut next_out = trim_out;

            ui.horizontal(|ui| {
                if ui
                    .small_button(tr("Set In"))
                    .on_hover_text(tr("Set Trim In to the current playhead time"))
                    .clicked()
                {
                    let snapped = video_state.current_time_sec.clamp(0.0, duration_max);
                    next_in = Some(snapped);
                    if let Some(o) = next_out
                        && o < snapped
                    {
                        next_out = Some(snapped);
                    }
                    trim_changed = true;
                }
                if ui
                    .small_button(tr("Set Out"))
                    .on_hover_text(tr("Set Trim Out to the current playhead time"))
                    .clicked()
                {
                    let snapped = video_state
                        .current_time_sec
                        .max(next_in.unwrap_or(0.0))
                        .clamp(0.0, duration_max);
                    next_out = Some(snapped);
                    trim_changed = true;
                }

                ui.separator();
                ui.label(
                    RichText::new(tr("Trim In"))
                        .size(11.0)
                        .color(theme::TEXT_MUTED),
                );
                let in_resp = ui.add(
                    egui::DragValue::new(&mut in_val)
                        .range(0.0..=36_000.0)
                        .speed(0.1)
                        .fixed_decimals(1)
                        .suffix(" s"),
                );
                if in_resp.changed() {
                    next_in = Some(in_val);
                    if let Some(o) = next_out
                        && o < in_val
                    {
                        next_out = Some(in_val);
                    }
                    trim_changed = true;
                }

                ui.add_space(8.0);
                ui.label(
                    RichText::new(tr("Trim Out"))
                        .size(11.0)
                        .color(theme::TEXT_MUTED),
                );
                let out_resp = ui.add(
                    egui::DragValue::new(&mut out_val)
                        .range(0.0..=36_000.0)
                        .speed(0.1)
                        .fixed_decimals(1)
                        .suffix(" s"),
                );
                if out_resp.changed() {
                    let clamped_out = out_val.max(next_in.unwrap_or(0.0));
                    next_out = if clamped_out > 0.0 {
                        Some(clamped_out)
                    } else {
                        None
                    };
                    trim_changed = true;
                }

                if (trim_in.is_some() || trim_out.is_some())
                    && ui.small_button(tr("Reset Trim")).clicked()
                {
                    next_in = None;
                    next_out = None;
                    trim_changed = true;
                }
            });

            if trim_changed {
                action.update_video_trim = Some((entry.path.clone(), next_in, next_out));
            }

            ui.add_space(10.0);
            ui.separator();
            ui.add_space(8.0);

            // Action row: Still capture, Graded MP4 export + Apply Look, Open in System Player
            ui.horizontal(|ui| {
                let still_btn = egui::Button::new(
                    RichText::new(tr("Capture Still (PNG)..."))
                        .size(11.5)
                        .strong()
                        .color(Color32::WHITE),
                )
                .fill(theme::BG_CONTROL)
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE));
                if ui.add(still_btn).clicked() {
                    action.capture_video_still =
                        Some((entry.path.clone(), video_state.current_time_sec));
                }

                let export_lbl = if video_state.exporting {
                    tr("Exporting MP4...")
                } else {
                    tr("Export Graded MP4...")
                };
                let export_btn = egui::Button::new(
                    RichText::new(export_lbl)
                        .size(11.5)
                        .strong()
                        .color(Color32::WHITE),
                )
                .fill(theme::ACCENT_INDIGO)
                .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO_HOVER));
                if ui.add_enabled(!video_state.exporting, export_btn).clicked() {
                    action.export_graded_video = Some(entry.path.clone());
                }

                ui.checkbox(
                    &mut video_state.apply_develop_grade_on_export,
                    tr("Apply Look"),
                )
                .on_hover_text(tr(
                    "Bake active Develop grade as a 3D LUT during MP4 export",
                ));

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let open_btn = egui::Button::new(
                        RichText::new(tr("Open in System Player"))
                            .size(11.5)
                            .color(theme::TEXT_PRIMARY),
                    )
                    .fill(theme::BG_CONTROL)
                    .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE));
                    if ui.add(open_btn).clicked() {
                        action.open_video_external = Some(entry.path.clone());
                    }
                });
            });

            if let Some(msg) = &video_state.status_message
                && !msg.trim().is_empty()
                && video_state.frame_texture.is_some()
            {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if video_state.exporting {
                        ui.spinner();
                    }
                    ui.add(
                        egui::Label::new(
                            RichText::new(msg.trim())
                                .size(10.5)
                                .color(theme::ACCENT_INDIGO_HOVER),
                        )
                        .truncate(),
                    )
                    .on_hover_text(msg.trim());
                });
            }
        });

    action
}

fn format_file_size(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.0} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}
