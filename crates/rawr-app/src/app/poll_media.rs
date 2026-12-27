use super::RawrApp;
use super::types::{
    SlideshowExportPayload, TetherConfigPayload, TetherDetectPayload, TetherLiveViewPayload,
    TetherSettingsPayload, VideoFramePayload, VideoProbePayload,
};
use crate::i18n::tr;
use egui::Context;
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Duration;

impl RawrApp {
    pub(super) fn poll_tether_and_video(&mut self, ctx: &Context) {
        // Poll USB Camera Tether detection, settings refresh, remote config, Live View EVF, and capture
        let mut tether_detect_done: Option<TetherDetectPayload> = None;
        if let Some(rx) = &self.pending_tether_detect {
            match rx.try_recv() {
                Ok(res) => tether_detect_done = Some(res),
                Err(mpsc::TryRecvError::Disconnected) => {
                    tether_detect_done = Some((
                        Vec::new(),
                        rawr_platform::CameraSettings::default(),
                        rawr_platform::CameraConfigChoices::default(),
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((cams, settings, choices)) = tether_detect_done {
            self.pending_tether_detect = None;
            if let Some(cam) = cams.into_iter().next() {
                let status = tr_format!("Connected: {0} ({1})", cam.model, cam.port);
                self.tether_state.connected_camera = Some(cam);
                self.tether_state.camera_settings = settings;
                self.tether_state.camera_choices = choices;
                self.tether_state.tether_status = Some(status.clone());
                self.status_banner = Some(status);
            } else {
                self.tether_state.connected_camera = None;
                self.tether_state.camera_settings = rawr_platform::CameraSettings::default();
                self.tether_state.camera_choices = rawr_platform::CameraConfigChoices::default();
                self.stop_tether_live_view();
                let msg = if rawr_platform::gphoto2_available() {
                    tr("No USB camera detected (folder-watch tether still active)").to_owned()
                } else {
                    tr("gphoto2 not installed on PATH (folder-watch tether still active)")
                        .to_owned()
                };
                self.tether_state.tether_status = Some(msg.clone());
                self.status_banner = Some(msg);
            }
        }
        let mut tether_settings_done: Option<TetherSettingsPayload> = None;
        if let Some(rx) = &self.pending_tether_settings {
            match rx.try_recv() {
                Ok(payload) => tether_settings_done = Some(payload),
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pending_tether_settings = None;
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((settings, choices)) = tether_settings_done {
            self.pending_tether_settings = None;
            self.tether_state.camera_settings = settings;
            if let Some(c) = choices {
                self.tether_state.camera_choices = c;
            }
            self.tether_state.tether_status = Some(tr("Refreshed camera settings.").to_owned());
        }
        let mut tether_config_done: Option<TetherConfigPayload> = None;
        if let Some(rx) = &self.pending_tether_config {
            match rx.try_recv() {
                Ok(res) => tether_config_done = Some(res),
                Err(mpsc::TryRecvError::Disconnected) => {
                    tether_config_done = Some(Err(tr(
                        "USB tether config worker stopped unexpectedly",
                    )
                    .to_owned()));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(res) = tether_config_done {
            self.pending_tether_config = None;
            match res {
                Ok((key, value, settings)) => {
                    self.tether_state.camera_settings = settings;
                    self.tether_state.tether_status =
                        Some(tr_format!("Updated {0} to {1}.", key, value));
                }
                Err(e) => {
                    self.tether_state.tether_status = Some(e.clone());
                    self.error = Some(e);
                }
            }
        }
        let mut live_view_done: Option<TetherLiveViewPayload> = None;
        if let Some(rx) = &self.tether_live_view_rx {
            match rx.try_recv() {
                Ok(res) => live_view_done = Some(res),
                Err(mpsc::TryRecvError::Disconnected) => {
                    live_view_done = Some(Err(
                        tr("Tether Live View worker stopped unexpectedly").to_owned()
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(res) = live_view_done {
            self.tether_live_view_rx = None;
            self.tether_live_view_in_flight = false;
            if self.tether_state.active && self.tether_state.live_view_active {
                match res {
                    Ok((w, h, rgba)) => {
                        let image = egui::ColorImage::from_rgba_unmultiplied(
                            [w as usize, h as usize],
                            &rgba,
                        );
                        if let Some(handle) = &mut self.tether_live_view_texture {
                            handle.set(image, egui::TextureOptions::LINEAR);
                        } else {
                            let handle = ctx.load_texture(
                                "rawr_tether_live_view",
                                image,
                                egui::TextureOptions::LINEAR,
                            );
                            self.tether_live_view_texture = Some(handle);
                        }
                    }
                    Err(e) => {
                        self.tether_state.tether_status =
                            Some(tr_format!("Live View error: {0}", e));
                    }
                }
            }
        }
        if self.tether_state.active
            && self.tether_state.live_view_active
            && let Some(cam) = self.tether_state.connected_camera.clone()
        {
            ctx.request_repaint_after(Duration::from_millis(125));
            let now = ctx.input(|i| i.time);
            if !self.tether_live_view_in_flight
                && (self.tether_live_view_last_req <= 0.0
                    || now - self.tether_live_view_last_req >= 0.125)
            {
                self.tether_live_view_in_flight = true;
                self.tether_live_view_last_req = now;
                let (tx, rx) = mpsc::channel();
                self.tether_live_view_rx = Some(rx);
                let ctx_lv = ctx.clone();
                std::thread::spawn(move || {
                    let res = rawr_platform::capture_tether_preview_jpeg(&cam)
                        .map_err(|e| e.to_string())
                        .and_then(|jpeg| {
                            let img = image::load_from_memory_with_format(
                                &jpeg,
                                image::ImageFormat::Jpeg,
                            )
                            .or_else(|_| image::load_from_memory(&jpeg))
                            .map_err(|e| tr_format!("Failed to decode Live View JPEG: {0}", e))?;
                            let rgba = img.to_rgba8();
                            let (w, h) = rgba.dimensions();
                            Ok((w, h, rgba.into_raw()))
                        });
                    let _ = tx.send(res);
                    ctx_lv.request_repaint();
                });
            }
        }
        let mut tether_capture_done: Option<Result<PathBuf, String>> = None;
        if let Some(rx) = &self.pending_tether_capture {
            match rx.try_recv() {
                Ok(res) => tether_capture_done = Some(res),
                Err(mpsc::TryRecvError::Disconnected) => {
                    tether_capture_done = Some(Err(tr(
                        "USB tether capture worker stopped unexpectedly",
                    )
                    .to_owned()));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(res) = tether_capture_done {
            self.pending_tether_capture = None;
            match res {
                Ok(captured_path) => {
                    let name = captured_path
                        .file_name()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| captured_path.display().to_string());
                    self.tether_state.tether_status = Some(tr_format!("Captured {0}", name));
                    self.ingest_tether_capture(captured_path, ctx);
                }
                Err(e) => {
                    self.tether_state.tether_status = Some(e.clone());
                    self.error = Some(e);
                }
            }
        }
        // Poll async video probe, frame extraction, still capture, and graded MP4 export
        let mut video_probe_done: Option<(PathBuf, VideoProbePayload)> = None;
        if let Some((path, rx)) = &self.video_probe_rx {
            match rx.try_recv() {
                Ok(res) => video_probe_done = Some((path.clone(), res)),
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.video_probe_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((path, res)) = video_probe_done {
            self.video_probe_rx = None;
            if self.video_player.loaded_path.as_deref() == Some(path.as_path()) {
                match res {
                    Ok(info) => {
                        self.video_player.probe = Some(info);
                    }
                    Err(e) => {
                        self.video_player.status_message = Some(e);
                    }
                }
            }
        }
        let mut video_frame_done: Option<(PathBuf, VideoFramePayload)> = None;
        if let Some((path, rx)) = &self.video_frame_rx {
            match rx.try_recv() {
                Ok(res) => video_frame_done = Some((path.clone(), res)),
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.video_frame_rx = None;
                    self.video_decode_in_flight = false;
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some((path, res)) = video_frame_done {
            self.video_frame_rx = None;
            self.video_decode_in_flight = false;
            if self.video_player.loaded_path.as_deref() == Some(path.as_path()) {
                match res {
                    Ok((w, h, rgba)) => {
                        let image = egui::ColorImage::from_rgba_unmultiplied(
                            [w as usize, h as usize],
                            &rgba,
                        );
                        if let Some(handle) = &mut self.video_player.frame_texture {
                            handle.set(image, egui::TextureOptions::LINEAR);
                        } else {
                            let handle = ctx.load_texture(
                                "rawr_video_frame",
                                image,
                                egui::TextureOptions::LINEAR,
                            );
                            self.video_player.frame_texture = Some(handle);
                        }
                    }
                    Err(e) => {
                        self.video_player.playing = false;
                        self.video_player.status_message = Some(e);
                    }
                }
                if let Some(next_sec) = self.pending_video_seek.take() {
                    self.request_video_frame(path, next_sec as f32, ctx);
                }
            }
        }
        if !self.video_decode_in_flight
            && let Some(next_sec) = self.pending_video_seek.take()
            && let Some(active_path) = self.video_player.loaded_path.clone()
        {
            self.request_video_frame(active_path, next_sec as f32, ctx);
        }
        let mut video_still_done: Option<Result<PathBuf, String>> = None;
        if let Some(rx) = &self.video_still_rx {
            match rx.try_recv() {
                Ok(res) => video_still_done = Some(res),
                Err(mpsc::TryRecvError::Disconnected) => {
                    video_still_done = Some(Err(tr(
                        "Video still capture worker stopped unexpectedly",
                    )
                    .to_owned()));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(res) = video_still_done {
            self.video_still_rx = None;
            match res {
                Ok(out_path) => {
                    if let Some(dir) = self.catalog.active_folder()
                        && out_path.parent() == Some(dir)
                    {
                        if let Err(e) = self.catalog.index_paths(std::slice::from_ref(&out_path)) {
                            tracing::warn!(
                                "Failed to index captured video still {}: {e}",
                                out_path.display()
                            );
                            self.error = Some(tr_format!(
                                "Captured still, but catalog indexing failed: {0}",
                                e
                            ));
                        } else {
                            self.error = None;
                        }
                        self.refresh();
                    } else {
                        self.error = None;
                    }
                    let msg = tr_format!("Captured video still to {0}.", out_path.display());
                    self.video_player.status_message = Some(msg.clone());
                    self.status_banner = Some(msg);
                }
                Err(e) => {
                    self.video_player.status_message = Some(e.clone());
                    self.error = Some(e);
                }
            }
        }
        let mut video_export_done: Option<Result<PathBuf, String>> = None;
        if let Some(rx) = &self.video_export_rx {
            match rx.try_recv() {
                Ok(res) => video_export_done = Some(res),
                Err(mpsc::TryRecvError::Disconnected) => {
                    video_export_done = Some(Err(
                        tr("Video export worker stopped unexpectedly").to_owned()
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(res) = video_export_done {
            self.video_export_rx = None;
            self.video_player.exporting = false;
            match res {
                Ok(out_path) => {
                    let msg = tr_format!("Exported graded video to {0}.", out_path.display());
                    self.video_player.status_message = Some(msg.clone());
                    self.error = None;
                    self.status_banner = Some(msg);
                }
                Err(e) => {
                    self.video_player.status_message = Some(e.clone());
                    self.error = Some(e);
                }
            }
        }
        let mut slideshow_export_done: Option<SlideshowExportPayload> = None;
        if let Some(rx) = &self.slideshow_export_rx {
            match rx.try_recv() {
                Ok(res) => slideshow_export_done = Some(res),
                Err(mpsc::TryRecvError::Disconnected) => {
                    slideshow_export_done = Some(Err(tr(
                        "Slideshow MP4 export worker stopped unexpectedly",
                    )
                    .to_owned()));
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if let Some(res) = slideshow_export_done {
            self.slideshow_export_rx = None;
            self.slideshow_state.exporting_mp4 = false;
            match res {
                Ok((out_path, slide_count)) => {
                    self.error = None;
                    self.status_banner = Some(tr_format!(
                        "Exported {0}-slide MP4 to {1}.",
                        slide_count,
                        out_path.display()
                    ));
                }
                Err(e) => {
                    self.error = Some(tr_format!("Slideshow MP4 export failed: {0}", e));
                }
            }
        }
    }
}
