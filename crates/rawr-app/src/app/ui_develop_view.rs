use super::RawrApp;
use crate::canvas;
use crate::develop_panel::{ActiveCanvasTool, DevelopTab};
use crate::i18n::tr;
use crate::library_view::WorkspaceMode;
use crate::modules_view::{self, ModulesAction, VideoPlayerState};
use crate::theme;
use egui::{
    Align, Align2, Color32, Context, CornerRadius, FontId, Layout, Rect, RichText, Stroke,
    StrokeKind, Ui, Vec2, pos2, vec2,
};
use rawr_gpu::{RawrGpuPipeline, ViewportProxyMode};
use std::path::Path;
use std::sync::mpsc;
use std::time::{Duration, Instant};

impl RawrApp {
    pub(super) fn develop(&mut self, ui: &mut Ui) {
        let previous_hover = self.develop_state.hover_preview_preset.take();
        let bypass = self.develop_state.bypass.take();
        if self.show_right_panel {
            self.inspector(ui);
        }
        if self.show_left_panel {
            self.develop_left(ui);
        }
        self.gpu_dirty |= bypass != self.develop_state.bypass
            || previous_hover != self.develop_state.hover_preview_preset;
        let panel = egui::CentralPanel::default().frame(
            egui::Frame::new()
                .fill(theme::appearance(ui).canvas())
                .stroke(Stroke::new(1.0, theme::BORDER_HAIRLINE)),
        );
        panel.show(ui, |ui| {
            let canvas_rect = ui.available_rect_before_wrap();
            self.last_viewport_rect = Some(canvas_rect);
            let ctx = ui.ctx().clone();

            let active_video = self.selected.as_ref().and_then(|p| {
                self.entries
                    .iter()
                    .find(|e| &e.path == p && e.is_video)
                    .or_else(|| self.all.iter().find(|e| &e.path == p && e.is_video))
                    .cloned()
            });
            if let Some(video_entry) = active_video {
                self.speed_edit.reset_active();
                self.canvas.suppress_scroll_zoom = false;

                if self.video_player.loaded_path.as_deref() != Some(video_entry.path.as_path()) {
                    let keep_grade = self.video_player.apply_develop_grade_on_export;
                    let init_time = self
                        .sidecar
                        .curation
                        .video_trim_in_sec
                        .unwrap_or(0.0)
                        .max(0.0);
                    self.video_player = VideoPlayerState {
                        loaded_path: Some(video_entry.path.clone()),
                        current_time_sec: init_time,
                        apply_develop_grade_on_export: keep_grade,
                        ..Default::default()
                    };
                    self.video_probe_rx = None;
                    self.video_frame_rx = None;
                    self.pending_video_seek = None;
                    self.video_decode_in_flight = false;
                    let probe_path = video_entry.path.clone();
                    let (ptx, prx) = mpsc::channel();
                    self.video_probe_rx = Some((probe_path.clone(), prx));
                    let ctx_probe = ctx.clone();
                    let worker_guard =
                        super::types::ActiveWorkerGuard::acquire(&self.active_photo_workers);
                    std::thread::spawn(move || {
                        let _worker_guard = worker_guard;
                        let res =
                            rawr_platform::probe_video(&probe_path).map_err(|e| e.to_string());
                        let _ = ptx.send(res);
                        ctx_probe.request_repaint();
                    });
                    self.request_video_frame(video_entry.path.clone(), init_time, &ctx);
                }

                if self.video_player.playing {
                    let now = ctx.input(|i| i.time);
                    let dt = now - self.video_player.last_step_time_sec;
                    if dt >= 0.1 && self.video_frame_rx.is_none() {
                        let start_sec = self
                            .sidecar
                            .curation
                            .video_trim_in_sec
                            .unwrap_or(0.0)
                            .max(0.0);
                        let end_sec = self
                            .sidecar
                            .curation
                            .video_trim_out_sec
                            .or_else(|| {
                                self.video_player
                                    .probe
                                    .as_ref()
                                    .map(|p| p.duration_sec as f32)
                                    .filter(|d| d.is_finite() && *d > 0.0)
                            })
                            .unwrap_or(60.0)
                            .max(start_sec + 0.1);
                        let step = if self.video_player.last_step_time_sec > 0.0 {
                            (dt as f32).clamp(0.05, 0.25)
                        } else {
                            0.1
                        };
                        let mut next_t = self.video_player.current_time_sec + step;
                        if next_t > end_sec {
                            next_t = start_sec;
                        }
                        self.video_player.current_time_sec = next_t;
                        self.video_player.last_step_time_sec = now;
                        self.request_video_frame(video_entry.path.clone(), next_t, &ctx);
                    }
                    ctx.request_repaint_after(Duration::from_millis(100));
                }

                let mut mod_action = ModulesAction::default();
                ui.vertical_centered(|ui| {
                    ui.add_space(((canvas_rect.height() - 480.0) * 0.5).max(16.0));
                    mod_action = modules_view::render_video_panel(
                        ui,
                        &video_entry,
                        self.sidecar.curation.video_trim_in_sec,
                        self.sidecar.curation.video_trim_out_sec,
                        &mut self.video_player,
                    );
                });
                self.handle_modules_action(mod_action, &ctx);
                return;
            }

            if self.tether_state.active
                && self.tether_state.live_view_active
                && let Some(tex) = self.tether_live_view_texture.clone()
            {
                self.speed_edit.reset_active();
                self.canvas.suppress_scroll_zoom = false;
                let tex_size = tex.resolution_vec2();
                let pad = 16.0;
                let avail = (canvas_rect.size() - vec2(pad * 2.0, pad * 2.0)).max(vec2(64.0, 64.0));
                let scale = (avail.x / tex_size.x.max(1.0)).min(avail.y / tex_size.y.max(1.0));
                let draw_size = tex_size * scale;
                let img_rect = Rect::from_center_size(canvas_rect.center(), draw_size);
                let painter = ui.painter_at(canvas_rect);
                painter.image(
                    tex.id(),
                    img_rect,
                    Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                    Color32::WHITE,
                );
                painter.rect_stroke(
                    img_rect,
                    CornerRadius::same(2),
                    Stroke::new(1.0, theme::BORDER_HAIRLINE),
                    StrokeKind::Outside,
                );
                let mut stop_clicked = false;
                egui::Area::new(egui::Id::unique("rawr_live_view_evf_badge"))
                    .fixed_pos(canvas_rect.left_top() + vec2(12.0, 12.0))
                    .order(egui::Order::Foreground)
                    .show(&ctx, |ui| {
                        egui::Frame::new()
                            .fill(Color32::from_rgba_unmultiplied(16, 18, 22, 215))
                            .corner_radius(CornerRadius::same(6))
                            .stroke(Stroke::new(1.0, Color32::from_rgb(34, 197, 94)))
                            .inner_margin(egui::Margin::symmetric(10, 5))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 8.0;
                                    ui.label(
                                        RichText::new(tr("LIVE VIEW (EVF)"))
                                            .size(11.0)
                                            .strong()
                                            .color(Color32::from_rgb(134, 239, 172)),
                                    );
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new(tr("Stop"))
                                                    .size(10.5)
                                                    .strong()
                                                    .color(Color32::WHITE),
                                            )
                                            .fill(Color32::from_rgb(185, 28, 28))
                                            .small(),
                                        )
                                        .clicked()
                                    {
                                        stop_clicked = true;
                                    }
                                });
                            });
                    });
                if stop_clicked {
                    self.stop_tether_live_view();
                }
                return;
            }

            let Some(img) = self.decoded.clone() else {
                self.speed_edit.reset_active();
                self.canvas.suppress_scroll_zoom = false;
                self.empty_canvas(ui);
                return;
            };

            let live_rect = if self.develop_state.reference_view_active
                && canvas_rect.width() >= 320.0
            {
                let split_x = canvas_rect.left() + (canvas_rect.width() * 0.40).round();
                let ref_rect =
                    Rect::from_min_max(canvas_rect.min, pos2(split_x - 1.0, canvas_rect.bottom()));
                let right_rect =
                    Rect::from_min_max(pos2(split_x + 1.0, canvas_rect.top()), canvas_rect.max);

                ui.painter().line_segment(
                    [
                        pos2(split_x, canvas_rect.top()),
                        pos2(split_x, canvas_rect.bottom()),
                    ],
                    Stroke::new(1.0, theme::BORDER_HAIRLINE),
                );
                self.render_reference_pane(ui, ref_rect, &ctx);
                right_rect
            } else {
                canvas_rect
            };

            let canvas_hovered =
                ui.input(|i| i.pointer.hover_pos().is_some_and(|p| live_rect.contains(p)));
            self.handle_speed_edit(&ctx, canvas_hovered);

            let dimensions = self
                .render_state
                .as_ref()
                .and_then(|rs| {
                    rs.renderer
                        .read()
                        .callback_resources
                        .get::<RawrGpuPipeline>()
                        .and_then(RawrGpuPipeline::image_dimensions)
                })
                .unwrap_or((img.width, img.height));
            // Auto-scan people once when opening the Masks tab on a loaded photo,
            // and highlight hovered or selected person on the canvas.
            if self.mode == WorkspaceMode::Develop
                && self.develop_state.active_tab == DevelopTab::Masks
                && !self.develop_state.people_scanned_for_photo
                && self.pending_people_scan.is_none()
            {
                self.start_scan_portrait_people_inner(true, &ctx);
            }
            self.canvas.highlight_person_box = if self.mode == WorkspaceMode::Develop
                && self.develop_state.active_tab == DevelopTab::Masks
            {
                self.develop_state
                    .hovered_person
                    .or(self.develop_state.selected_person)
                    .and_then(|idx| {
                        self.develop_state
                            .detected_people
                            .iter()
                            .find(|p| p.index == idx)
                            .map(|p| (p.face_box_uv, tr_format!("Person {0}", p.index + 1)))
                    })
            } else {
                None
            };
            let edit = ui
                .scope_builder(egui::UiBuilder::new().max_rect(live_rect), |ui| {
                    self.canvas.show(
                        ui,
                        dimensions,
                        &img.metadata,
                        &mut self.recipe,
                        self.develop_state.active_submask,
                    )
                })
                .inner;
            if let Some(action) = self.next_canvas_action() {
                self.handle_canvas_action(action, &ctx);
            } else if let Some((pos, uv)) = self.canvas.eyedropper_hover
                && !self.any_modal_open()
                && !egui::Popup::is_any_open(&ctx)
            {
                self.sample_photo(uv, Some((&ctx, pos)));
            }
            if self.viewport_proxy_mode == ViewportProxyMode::AutoProxy
                && self.canvas.zoom() >= 0.95
            {
                self.promote_active_proxy_to_full_res(Some(&ctx));
            }
            self.gpu_dirty |= edit.changed && self.canvas.tool != ActiveCanvasTool::Crop;
            if edit.committed {
                match self.canvas.tool {
                    ActiveCanvasTool::MaskBrush { .. } => self.commit_interactive_mask(&ctx, None),
                    ActiveCanvasTool::RefineEdge { .. } => {
                        self.commit_interactive_mask(&ctx, Some(tr("Refine Edge Brush")))
                    }
                    ActiveCanvasTool::MatteBackground { .. } => {
                        self.commit_interactive_mask(&ctx, Some(tr("Background Color")))
                    }
                    ActiveCanvasTool::MaskDepth(_) => {
                        self.commit_interactive_mask(&ctx, Some(tr("Depth Point")))
                    }
                    ActiveCanvasTool::Relight(_) => {
                        self.commit_interactive_mask(&ctx, Some(tr("3D Relighting")))
                    }
                    _ => self.commit(),
                }
            }

            let painter = ui.painter_at(live_rect);
            let mut badge_y = self.canvas.bottom_badge_y(live_rect);
            if let Some(proof_text) = self.proof_badge_text() {
                let proof = canvas::paint_pill_badge(
                    &painter,
                    pos2(live_rect.right() - 12., badge_y),
                    Align2::RIGHT_BOTTOM,
                    &proof_text,
                );
                badge_y = proof.top() - 6.;
            }
            if let Some(until) = self.speed_edit.toast_until {
                if Instant::now() < until {
                    if let Some(toast) = &self.speed_edit.toast_text {
                        canvas::paint_pill_badge(
                            &painter,
                            pos2(live_rect.center().x, badge_y),
                            Align2::CENTER_BOTTOM,
                            toast,
                        );
                    }
                    ctx.request_repaint_after(Duration::from_millis(120));
                } else {
                    self.speed_edit.toast_text = None;
                    self.speed_edit.toast_until = None;
                }
            }
            if let Some(job_label) = self
                .pending_merge
                .as_ref()
                .map(|j| j.label.as_str())
                .or_else(|| self.pending_ai.as_ref().map(|j| j.label.as_str()))
            {
                let top_offset = if self.canvas.tool != ActiveCanvasTool::PanZoom
                    || self.canvas.compare != rawr_gpu::CompareMode::After
                {
                    54.
                } else {
                    14.
                };
                canvas::paint_pill_badge(
                    &painter,
                    live_rect.center_top() + vec2(0., top_offset),
                    Align2::CENTER_TOP,
                    job_label,
                );
            }
        });
    }

    fn render_reference_pane(&mut self, ui: &mut Ui, ref_rect: Rect, ctx: &Context) {
        let header_h = 34.0;
        let header_rect = Rect::from_min_max(
            ref_rect.min,
            pos2(
                ref_rect.right(),
                (ref_rect.top() + header_h).min(ref_rect.bottom()),
            ),
        );
        let stage_rect =
            Rect::from_min_max(pos2(ref_rect.left(), header_rect.bottom()), ref_rect.max);

        let painter = ui.painter_at(ref_rect);
        painter.rect_filled(header_rect, CornerRadius::ZERO, theme::BG_PANEL);
        painter.line_segment(
            [
                pos2(header_rect.left(), header_rect.bottom()),
                pos2(header_rect.right(), header_rect.bottom()),
            ],
            Stroke::new(1.0, theme::BORDER_HAIRLINE),
        );

        let ref_name = self
            .reference_photo
            .as_deref()
            .and_then(Path::file_name)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| tr("No reference selected").to_owned());

        let mut close_clicked = false;
        ui.scope_builder(
            egui::UiBuilder::new()
                .max_rect(header_rect.shrink2(vec2(8.0, 4.0)))
                .layout(Layout::left_to_right(Align::Center)),
            |ui| {
                egui::Frame::new()
                    .fill(theme::ACCENT_INDIGO)
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(egui::Margin::symmetric(6, 2))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(tr("REFERENCE"))
                                .size(9.5)
                                .strong()
                                .color(Color32::WHITE),
                        );
                    });
                ui.add_space(4.0);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.small_button(tr("Close")).clicked() {
                        close_clicked = true;
                    }
                    ui.add(
                        egui::Label::new(
                            RichText::new(&ref_name).size(11.0).color(theme::TEXT_MUTED),
                        )
                        .truncate(),
                    )
                    .on_hover_text(&ref_name);
                });
            },
        );
        if close_clicked {
            self.develop_state.reference_view_active = false;
        }

        let stage_painter = ui.painter_at(stage_rect);
        stage_painter.rect_filled(
            stage_rect,
            CornerRadius::ZERO,
            theme::appearance(ui).canvas(),
        );
        if let Some(ref_path) = self.reference_photo.clone() {
            if let Some(tex) =
                self.thumbs
                    .get_or_request(&ref_path, self.catalog.thumbnail_cache(), ctx)
            {
                let fitted = fit_rect_aspect(stage_rect.shrink(12.0), tex.resolution_vec2());
                stage_painter.image(
                    tex.id(),
                    fitted,
                    Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                    Color32::WHITE,
                );
                stage_painter.rect_stroke(
                    fitted,
                    CornerRadius::ZERO,
                    Stroke::new(1.0, theme::BORDER_HAIRLINE),
                    StrokeKind::Outside,
                );
            } else {
                stage_painter.text(
                    stage_rect.center(),
                    Align2::CENTER_CENTER,
                    tr("Loading reference preview..."),
                    FontId::proportional(11.5),
                    theme::TEXT_MUTED,
                );
            }
        } else {
            stage_painter.text(
                stage_rect.center(),
                Align2::CENTER_CENTER,
                tr("Right-click a photo in Library -> Set as Reference Photo"),
                FontId::proportional(11.5),
                theme::TEXT_MUTED,
            );
        }
    }

    fn empty_canvas(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        ui.vertical_centered(|ui| {
            ui.add_space((ui.available_height() * 0.5 - 72.).max(0.));
            if let Some(merge) = &self.pending_merge {
                ui.spinner();
                ui.label(&merge.label);
                return;
            }
            if self.pending.is_some() {
                ui.spinner();
                ui.label(tr("Developing photo..."));
                return;
            }
            ui.label(
                RichText::new(tr("Drop a photo or folder here"))
                    .size(23.)
                    .strong(),
            );
            ui.add_space(4.);
            let hint = tr("Open a folder to cull a shoot, or a single photo to start editing.");
            ui.label(RichText::new(hint).color(theme::TEXT_MUTED));
            ui.add_space(16.);
            if ui
                .add_sized([164., 32.], egui::Button::new(tr("Open RAW")))
                .clicked()
            {
                self.pick(false, &ctx);
            }
            if ui.button(tr("Browse a folder")).clicked() {
                self.pick(true, &ctx);
            }
        });
    }

    pub(super) fn paint_lights_out_overlay(&self, ctx: &Context) {
        if self.lights_out == 0 || self.mode == WorkspaceMode::Library {
            return;
        }
        let Some(vp) = self.last_viewport_rect else {
            return;
        };
        let screen = ctx.content_rect();
        let alpha = if self.lights_out == 1 { 165 } else { 245 };
        let mask_color = Color32::from_black_alpha(alpha);
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::unique("rawr_lights_out_mask"),
        ));

        let bands = [
            Rect::from_min_max(screen.min, pos2(screen.right(), vp.top())),
            Rect::from_min_max(pos2(screen.left(), vp.bottom()), screen.max),
            Rect::from_min_max(pos2(screen.left(), vp.top()), pos2(vp.left(), vp.bottom())),
            Rect::from_min_max(
                pos2(vp.right(), vp.top()),
                pos2(screen.right(), vp.bottom()),
            ),
        ];
        for r in bands {
            if r.width() > 0.5 && r.height() > 0.5 {
                painter.rect_filled(r, 0.0, mask_color);
            }
        }
        canvas::paint_pill_badge(
            &painter,
            screen.right_bottom() + vec2(-12., -12.),
            Align2::RIGHT_BOTTOM,
            if self.lights_out == 1 {
                tr("Lights Dim (L)")
            } else {
                tr("Lights Out (L)")
            },
        );
    }
}

pub(super) fn fit_rect_aspect(bounds: Rect, content_size: Vec2) -> Rect {
    if content_size.x <= 0.0
        || content_size.y <= 0.0
        || bounds.width() <= 0.0
        || bounds.height() <= 0.0
    {
        return bounds;
    }
    let scale = (bounds.width() / content_size.x).min(bounds.height() / content_size.y);
    Rect::from_center_size(bounds.center(), content_size * scale)
}
