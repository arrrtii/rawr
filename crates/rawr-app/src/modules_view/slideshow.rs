use super::image_ops::{fit_rect_preserving_aspect, truncate_label};
use super::{ModulesAction, UV_FULL};
use crate::i18n::tr;
use crate::library_view::ThumbnailTextureStore;
use crate::theme;
use egui::{
    Align2, Color32, CornerRadius, FontId, Id, Key, Margin, Rect, RichText, Stroke, StrokeKind, Ui,
    pos2, vec2,
};
use rawr_catalog::{CatalogEntry, ThumbnailCache};
use std::time::Duration;

const COLOR_STAR_ON: Color32 = Color32::from_rgb(234, 179, 8);

/// Playback state for the full-canvas Slideshow presentation module.
#[derive(Debug, Clone)]
pub struct SlideshowState {
    pub playing: bool,
    pub current_index: usize,
    pub duration_secs: f32,
    pub ken_burns: bool,
    pub show_overlay: bool,
    pub loop_playback: bool,
    pub last_advance_secs: f64,
    pub exporting_mp4: bool,
    /// When `true`, a modal dialog is open and Slideshow hotkeys are suppressed.
    pub modal_open: bool,
}

impl Default for SlideshowState {
    fn default() -> Self {
        Self {
            playing: true,
            current_index: 0,
            duration_secs: 4.0,
            ken_burns: true,
            show_overlay: true,
            loop_playback: true,
            last_advance_secs: 0.0,
            exporting_mp4: false,
            modal_open: false,
        }
    }
}

/// Renders the Slideshow module: pure black canvas, Ken Burns motion + fade-in,
/// metadata overlay, and sleek floating bottom playback HUD.
pub fn render_slideshow_view(
    ui: &mut Ui,
    state: &mut SlideshowState,
    entries: &[CatalogEntry],
    thumbs: &mut ThumbnailTextureStore,
    cache: &ThumbnailCache,
) -> ModulesAction {
    let mut action = ModulesAction::default();
    let ctx = ui.ctx().clone();
    let now = ctx.input(|i| i.time);

    if state.last_advance_secs <= 0.0 || now < state.last_advance_secs {
        state.last_advance_secs = now;
    }

    // Keyboard shortcuts (Escape exit, Space play/pause, Left/Right step),
    // suppressed whenever a modal dialog or text input is active.
    let allow_shortcuts = !state.modal_open && !ctx.egui_wants_keyboard_input();
    if allow_shortcuts && ctx.input(|i| i.key_pressed(Key::Escape)) {
        action.exit_slideshow = true;
    }
    if allow_shortcuts && ctx.input(|i| i.key_pressed(Key::Space)) {
        state.playing = !state.playing;
        state.last_advance_secs = now;
    }
    if !entries.is_empty() {
        state.current_index = state.current_index.min(entries.len() - 1);
        if allow_shortcuts && ctx.input(|i| i.key_pressed(Key::ArrowRight)) {
            advance_slideshow(state, entries.len(), 1, now);
        } else if allow_shortcuts && ctx.input(|i| i.key_pressed(Key::ArrowLeft)) {
            advance_slideshow(state, entries.len(), -1, now);
        }

        if state.playing {
            let dur = f64::from(state.duration_secs.clamp(0.5, 30.0));
            if now - state.last_advance_secs >= dur {
                if state.current_index + 1 < entries.len() {
                    state.current_index += 1;
                    state.last_advance_secs = now;
                } else if state.loop_playback {
                    state.current_index = 0;
                    state.last_advance_secs = now;
                } else {
                    state.playing = false;
                }
            }
            if state.playing {
                let elapsed = (now - state.last_advance_secs).max(0.0);
                if state.ken_burns || elapsed < 0.45 {
                    ctx.request_repaint_after(Duration::from_millis(33));
                } else {
                    let remaining = (dur - elapsed).max(0.05) as f32;
                    ctx.request_repaint_after(Duration::from_secs_f32(remaining));
                }
            }
        }
    }

    // Pure black full-canvas backdrop
    egui::CentralPanel::default()
        .frame(
            egui::Frame::new()
                .fill(Color32::BLACK)
                .inner_margin(Margin::ZERO),
        )
        .show(ui, |ui| {
            let canvas_rect = ui.available_rect_before_wrap();
            let painter = ui.painter_at(canvas_rect);
            painter.rect_filled(canvas_rect, CornerRadius::ZERO, Color32::BLACK);

            if entries.is_empty() {
                painter.text(
                    canvas_rect.center(),
                    Align2::CENTER_CENTER,
                    tr("No photos available for Slideshow"),
                    FontId::proportional(15.0),
                    theme::TEXT_MUTED,
                );
            } else {
                let idx = state.current_index.min(entries.len() - 1);
                let current = &entries[idx];

                // Pre-warm next slide thumbnail
                if entries.len() > 1 {
                    let next_idx = (idx + 1) % entries.len();
                    let _ = thumbs.get_or_request(&entries[next_idx].path, cache, &ctx);
                }

                let elapsed = (now - state.last_advance_secs).max(0.0) as f32;
                let dur = state.duration_secs.clamp(0.5, 30.0);
                let progress = (elapsed / dur).clamp(0.0, 1.0);
                let fade_alpha = (elapsed / 0.45).clamp(0.0, 1.0);
                let tint = Color32::from_rgba_unmultiplied(
                    255,
                    255,
                    255,
                    (fade_alpha * 255.0).round() as u8,
                );

                if let Some(tex) = thumbs.get_or_request(&current.path, cache, &ctx) {
                    let base_rect =
                        fit_rect_preserving_aspect(canvas_rect.shrink(24.0), tex.resolution_vec2());
                    let zoom = if state.ken_burns {
                        1.0 + 0.06 * progress
                    } else {
                        1.0
                    };
                    let zoomed_size = base_rect.size() * zoom;
                    let zoomed_rect = Rect::from_center_size(base_rect.center(), zoomed_size);
                    let clipped = painter.with_clip_rect(canvas_rect);
                    clipped.image(tex.id(), zoomed_rect, UV_FULL, tint);
                } else {
                    painter.text(
                        canvas_rect.center(),
                        Align2::CENTER_CENTER,
                        tr_format!("Loading {0}...", current.file_name),
                        FontId::proportional(13.0),
                        theme::TEXT_MUTED,
                    );
                }

                // Bottom-left metadata & star overlay
                if state.show_overlay {
                    let overlay_rect = Rect::from_min_size(
                        pos2(canvas_rect.left() + 20.0, canvas_rect.bottom() - 122.0),
                        vec2(300.0, 52.0),
                    );
                    painter.rect_filled(
                        overlay_rect,
                        CornerRadius::same(7),
                        Color32::from_rgba_unmultiplied(12, 12, 16, 185),
                    );
                    painter.rect_stroke(
                        overlay_rect,
                        CornerRadius::same(7),
                        Stroke::new(1.0, Color32::from_white_alpha(26)),
                        StrokeKind::Inside,
                    );
                    painter.text(
                        pos2(overlay_rect.left() + 12.0, overlay_rect.top() + 17.0),
                        Align2::LEFT_CENTER,
                        truncate_label(&current.file_name, 34),
                        FontId::proportional(12.5),
                        Color32::WHITE,
                    );
                    let stars = if current.rating > 0 {
                        "*".repeat(current.rating.min(5) as usize)
                    } else {
                        tr("Unrated").to_owned()
                    };
                    let star_col = if current.rating > 0 {
                        COLOR_STAR_ON
                    } else {
                        theme::TEXT_MUTED
                    };
                    painter.text(
                        pos2(overlay_rect.left() + 12.0, overlay_rect.top() + 36.0),
                        Align2::LEFT_CENTER,
                        stars,
                        FontId::monospace(12.0),
                        star_col,
                    );
                    painter.text(
                        pos2(overlay_rect.right() - 12.0, overlay_rect.top() + 36.0),
                        Align2::RIGHT_CENTER,
                        format!("{} / {}", idx + 1, entries.len()),
                        FontId::monospace(11.0),
                        theme::TEXT_MUTED,
                    );
                }
            }

            // Floating bottom HUD bar
            egui::Area::new(Id::unique("rawr_slideshow_hud"))
                .order(egui::Order::Foreground)
                .anchor(Align2::CENTER_BOTTOM, vec2(0.0, -18.0))
                .show(&ctx, |ui| {
                    egui::Frame::new()
                        .fill(Color32::from_rgba_unmultiplied(18, 18, 22, 225))
                        .corner_radius(CornerRadius::same(10))
                        .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE))
                        .inner_margin(Margin::symmetric(14, 8))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                ui.spacing_mut().slider_width = 92.0;

                                if ui.button(tr("< Prev")).clicked() && !entries.is_empty() {
                                    advance_slideshow(state, entries.len(), -1, now);
                                }
                                let play_lbl = if state.playing {
                                    tr("Pause")
                                } else {
                                    tr("Play")
                                };
                                let play_btn = egui::Button::new(
                                    RichText::new(play_lbl).strong().color(Color32::WHITE),
                                )
                                .fill(theme::ACCENT_INDIGO);
                                if ui.add(play_btn).clicked() {
                                    state.playing = !state.playing;
                                    state.last_advance_secs = now;
                                }
                                if ui.button(tr("Next >")).clicked() && !entries.is_empty() {
                                    advance_slideshow(state, entries.len(), 1, now);
                                }

                                ui.separator();
                                ui.label(
                                    RichText::new(tr("Duration"))
                                        .size(11.0)
                                        .color(theme::TEXT_MUTED),
                                );
                                ui.add(
                                    egui::Slider::new(&mut state.duration_secs, 1.0..=15.0)
                                        .step_by(0.5)
                                        .suffix("s")
                                        .max_decimals(1),
                                );

                                ui.separator();
                                ui.checkbox(&mut state.ken_burns, "Ken Burns");
                                ui.checkbox(&mut state.show_overlay, tr("Photo info"));
                                ui.checkbox(&mut state.loop_playback, tr("Loop"));

                                ui.separator();
                                let export_lbl = if state.exporting_mp4 {
                                    tr("Exporting...")
                                } else {
                                    tr("Export MP4...")
                                };
                                let export_btn = egui::Button::new(
                                    RichText::new(export_lbl).size(11.5).color(Color32::WHITE),
                                )
                                .fill(theme::BG_CONTROL)
                                .stroke(Stroke::new(1.0, theme::ACCENT_INDIGO));
                                if ui
                                    .add_enabled(
                                        !state.exporting_mp4 && !entries.is_empty(),
                                        export_btn,
                                    )
                                    .on_hover_text(tr(
                                        "Export slideshow sequence as an H.264 MP4 video",
                                    ))
                                    .clicked()
                                {
                                    action.export_slideshow_mp4 = true;
                                }

                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new(tr("Exit"))
                                                .strong()
                                                .color(Color32::WHITE),
                                        )
                                        .fill(theme::BG_CONTROL),
                                    )
                                    .clicked()
                                {
                                    action.exit_slideshow = true;
                                }
                            });
                        });
                });
        });

    action
}

fn advance_slideshow(state: &mut SlideshowState, len: usize, delta: isize, now: f64) {
    if len == 0 {
        return;
    }
    let next = if delta >= 0 {
        (state.current_index + delta as usize) % len
    } else {
        (state.current_index + len - ((-delta) as usize % len)) % len
    };
    state.current_index = next;
    state.last_advance_secs = now;
}
