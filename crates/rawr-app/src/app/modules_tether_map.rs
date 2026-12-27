use super::RawrApp;
use super::color_proof::rgba8_to_rgb8;
use super::types::{
    ActiveWorkerGuard, FaceScanResult, OSM_QUEUE_CAP, OSM_WORKER_THREADS, OsmTileRequest,
};
use super::ui_develop_view::fit_rect_aspect;
use crate::i18n::tr;
use crate::library_view::WorkspaceMode;
use crate::modules_view::{FaceClusterPreview, TetherSessionState};
use crate::theme;
use egui::{Align, Align2, Color32, Context, FontId, Layout, Rect, RichText, pos2};
use notify::{RecursiveMode, Watcher};
use rawr_catalog::{load_sidecar_checked, save_sidecar};
use rawr_core::PickFlag;
use rawr_decode::is_supported_media;
use rayon::prelude::*;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

impl RawrApp {
    pub(super) fn run_face_scan(&mut self, ctx: &Context) {
        if self.pending_face_scan.is_some() {
            return;
        }
        self.people_state.scanning = true;
        let cache = self.catalog.thumbnail_cache().clone();
        let model_manager = self.develop_state.model_manager.clone();
        let paths: Vec<PathBuf> = self
            .entries
            .iter()
            .filter(|e| !e.is_video)
            .map(|e| e.path.clone())
            .collect();
        let (tx, rx) = mpsc::channel();
        self.pending_face_scan = Some((self.scope_session_id, rx));
        self.status_banner = Some(tr_format!(
            "Scanning {0} photo(s) for faces...",
            paths.len()
        ));
        let ctx_bg = ctx.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        std::thread::spawn(move || {
            let _worker_guard = worker_guard;
            let per_photo: Vec<(Vec<(PathBuf, rawr_ai::DetectedFace)>, &'static str)> = paths
                .par_iter()
                .filter_map(|path| {
                    let thumb = cache.get_or_generate(path, 384)?;
                    let rgb8 = rgba8_to_rgb8(&thumb.rgba);
                    let (faces, engine) = rawr_ai::detect_faces_with_models(
                        &rgb8,
                        thumb.width,
                        thumb.height,
                        &model_manager,
                    );
                    let tagged = faces
                        .into_iter()
                        .map(|f| (path.clone(), f))
                        .collect::<Vec<_>>();
                    Some((tagged, engine))
                })
                .collect();
            let mut active_engine: Option<&'static str> = None;
            let mut detected = Vec::new();
            for (faces, engine) in per_photo {
                if active_engine.is_none() || engine.contains("ONNX") {
                    active_engine = Some(engine);
                }
                detected.extend(faces);
            }
            let face_count = detected.len();
            let clusters = rawr_ai::cluster_faces(&detected, 0.78)
                .into_iter()
                .map(|photos| FaceClusterPreview {
                    photos,
                    name_input: String::new(),
                })
                .collect();
            let _ = tx.send(FaceScanResult {
                clusters,
                face_count,
                active_engine,
            });
            ctx_bg.request_repaint();
        });
    }

    pub(super) fn start_tether_session(
        &mut self,
        session_name: String,
        capture_dir: PathBuf,
        trigger_command: String,
        auto_develop: bool,
        ctx: &Context,
    ) {
        if let Err(e) = std::fs::create_dir_all(&capture_dir) {
            self.error = Some(tr_format!(
                "Could not prepare tether capture folder '{0}': {1}",
                capture_dir.display(),
                e
            ));
            return;
        }
        self.tether_seen.clear();
        if let Ok(read_dir) = std::fs::read_dir(&capture_dir) {
            for entry in read_dir.flatten() {
                let p = entry.path();
                if p.is_file() {
                    self.tether_seen.insert(p);
                }
            }
        }
        let (tx, rx) = mpsc::channel();
        let ctx_clone = ctx.clone();
        let watcher_res = notify::recommended_watcher(move |res: notify::Result<notify::Event>| {
            if let Ok(ev) = res {
                let mut sent = false;
                for p in ev.paths {
                    if is_supported_media(&p) {
                        let _ = tx.send(p);
                        sent = true;
                    }
                }
                if sent {
                    ctx_clone.request_repaint();
                }
            }
        });
        match watcher_res {
            Ok(mut watcher) => {
                if let Err(e) = watcher.watch(&capture_dir, RecursiveMode::NonRecursive) {
                    self.error = Some(tr_format!("Failed to watch tether folder: {0}", e));
                    return;
                }
                self.tether_watcher = Some(watcher);
                self.tether_rx = Some(rx);
            }
            Err(e) => {
                self.error = Some(tr_format!("Failed to initialize tether watcher: {0}", e));
                return;
            }
        }
        let available_preset_names = self.tether_state.available_preset_names.clone();
        let connected_camera = self.tether_state.connected_camera.clone();
        let camera_settings = self.tether_state.camera_settings.clone();
        let camera_choices = self.tether_state.camera_choices.clone();
        let apply_preset_on_capture = self.tether_state.apply_preset_on_capture.clone();
        self.stop_tether_live_view();
        self.tether_state = TetherSessionState {
            active: true,
            session_name: session_name.clone(),
            capture_dir: capture_dir.clone(),
            trigger_command,
            auto_develop,
            shot_count: 0,
            connected_camera,
            camera_settings,
            camera_choices,
            live_view_active: false,
            tether_status: None,
            apply_preset_on_capture,
            available_preset_names,
        };
        self.sync_preset_name_lists();
        self.error = None;
        self.status_banner = Some(tr_format!(
            "Tether session \"{0}\" active - watching {1}.",
            session_name,
            capture_dir.display()
        ));
    }

    pub(super) fn stop_tether_live_view(&mut self) {
        self.tether_state.live_view_active = false;
        self.tether_live_view_texture = None;
        self.tether_live_view_rx = None;
        self.tether_live_view_in_flight = false;
        self.tether_live_view_last_req = 0.0;
    }

    pub(super) fn stop_tether_session(&mut self) {
        self.stop_tether_live_view();
        self.tether_state.active = false;
        self.tether_watcher = None;
        self.tether_rx = None;
        self.tether_seen.clear();
        self.pending_tether_detect = None;
        self.pending_tether_settings = None;
        self.pending_tether_config = None;
        self.pending_tether_capture = None;
        self.status_banner = Some(tr("Stopped tethered capture session.").into());
    }

    pub(super) fn start_detect_tether_camera(&mut self, ctx: &Context) {
        if self.pending_tether_detect.is_some() {
            return;
        }
        self.tether_state.tether_status = Some(tr("Scanning for USB cameras...").to_owned());
        let (tx, rx) = mpsc::channel();
        self.pending_tether_detect = Some(rx);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let cams = rawr_platform::detect_tethered_cameras();
            let (settings, choices) = if let Some(cam) = cams.first() {
                let s = rawr_platform::read_tethered_camera_settings();
                let c = rawr_platform::read_tethered_camera_choices(cam).unwrap_or_default();
                (s, c)
            } else {
                (
                    rawr_platform::CameraSettings::default(),
                    rawr_platform::CameraConfigChoices::default(),
                )
            };
            let _ = tx.send((cams, settings, choices));
            ctx.request_repaint();
        });
    }

    pub(super) fn start_refresh_tether_settings(&mut self, ctx: &Context) {
        if self.pending_tether_settings.is_some() {
            return;
        }
        self.tether_state.tether_status = Some(tr("Reading camera settings...").to_owned());
        let cam = self.tether_state.connected_camera.clone();
        let (tx, rx) = mpsc::channel();
        self.pending_tether_settings = Some(rx);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let settings = rawr_platform::read_tethered_camera_settings();
            let choices = cam
                .as_ref()
                .and_then(|c| rawr_platform::read_tethered_camera_choices(c).ok());
            let _ = tx.send((settings, choices));
            ctx.request_repaint();
        });
    }

    pub(super) fn start_set_tether_config(&mut self, key: String, value: String, ctx: &Context) {
        if self.pending_tether_config.is_some() {
            return;
        }
        let Some(cam) = self.tether_state.connected_camera.clone() else {
            return;
        };
        self.tether_state.tether_status = Some(tr_format!("Setting {0} = {1}...", key, value));
        let (tx, rx) = mpsc::channel();
        self.pending_tether_config = Some(rx);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let res = rawr_platform::set_tethered_camera_config(&cam, &key, &value)
                .map(|()| {
                    let updated = rawr_platform::read_tethered_camera_settings();
                    (key, value, updated)
                })
                .map_err(|e| e.to_string());
            let _ = tx.send(res);
            ctx.request_repaint();
        });
    }

    pub(super) fn start_tether_capture_usb(&mut self, ctx: &Context) {
        if self.pending_tether_capture.is_some() {
            return;
        }
        let capture_dir = self.tether_state.capture_dir.clone();
        let prefix = self.tether_state.session_name.clone();
        let camera = self.tether_state.connected_camera.clone();
        self.tether_state.tether_status = Some(tr("Capturing via USB...").to_owned());
        let (tx, rx) = mpsc::channel();
        self.pending_tether_capture = Some(rx);
        let ctx = ctx.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        std::thread::spawn(move || {
            let _worker_guard = worker_guard;
            let res = rawr_platform::trigger_tethered_capture_on_camera(
                camera.as_ref(),
                &capture_dir,
                &prefix,
            )
            .map_err(|e| e.to_string());
            let _ = tx.send(res);
            ctx.request_repaint();
        });
    }

    pub(super) fn trigger_tether_shutter_command(&mut self, ctx: &Context) {
        let cmd = self.tether_state.trigger_command.trim().to_owned();
        if cmd.is_empty() {
            if self.tether_state.connected_camera.is_some() {
                self.start_tether_capture_usb(ctx);
            } else {
                let msg = tr("No USB camera or shutter trigger command configured.").to_owned();
                self.tether_state.tether_status = Some(msg.clone());
                self.status_banner = Some(msg);
            }
            return;
        }
        if self.pending_tether_shutter.is_some() {
            return;
        }
        let cwd = self.tether_state.capture_dir.clone();
        let (tx, rx) = mpsc::channel();
        self.pending_tether_shutter = Some(rx);
        self.tether_state.tether_status =
            Some(tr("Triggering tether shutter command...").to_owned());
        self.status_banner = Some(tr("Triggering tether shutter command...").into());
        let ctx_bg = ctx.clone();
        std::thread::spawn(move || {
            #[cfg(target_os = "windows")]
            let mut command = {
                let mut c = rawr_platform::silent_command("cmd");
                c.args(["/C", &cmd]).current_dir(&cwd);
                c
            };
            #[cfg(not(target_os = "windows"))]
            let mut command = {
                let mut c = rawr_platform::silent_command("sh");
                c.args(["-c", &cmd]).current_dir(&cwd);
                c
            };
            let outcome = match rawr_platform::run_command_with_timeout(
                &mut command,
                std::time::Duration::from_secs(30),
            ) {
                Ok(out) if out.status.success() => Ok(()),
                Ok(out) => {
                    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
                    if stderr.is_empty() {
                        Err(tr_format!(
                            "Tether shutter command exited with status {0}",
                            out.status
                        ))
                    } else {
                        Err(tr_format!(
                            "Tether shutter command failed ({0}): {1}",
                            out.status,
                            stderr
                        ))
                    }
                }
                Err(e) => Err(tr_format!("Failed to run tether shutter command: {0}", e)),
            };
            let _ = tx.send(outcome);
            ctx_bg.request_repaint();
        });
    }

    pub(super) fn ingest_tether_capture(&mut self, path: PathBuf, ctx: &Context) {
        if !path.is_file() || !is_supported_media(&path) {
            return;
        }
        if self.tether_seen.contains(&path) {
            return;
        }
        // Always defer tether captures while a photo relocation / move ingest is running,
        // even when no tether preset is configured, so we neither drop the event nor mutate
        // SQLite/selection mid-relocation.
        if self.relocation_busy() {
            if !self.pending_tether_captures.contains(&path) {
                self.pending_tether_captures.push_back(path);
            }
            ctx.request_repaint_after(Duration::from_millis(120));
            return;
        }
        let preset_opt = self
            .tether_state
            .apply_preset_on_capture
            .as_deref()
            .and_then(|preset_name| {
                self.develop_state
                    .presets
                    .iter()
                    .find(|p| p.name == preset_name)
                    .cloned()
            });
        // Defer the capture BEFORE marking it seen if a competing batch/relocation holds the
        // sidecar write gate so the capture event is never silently dropped.
        if let Some(preset) = preset_opt {
            if self
                .selected
                .as_deref()
                .is_some_and(|sel| super::batch_denoise::paths_match_identity(sel, &path))
            {
                preset.apply_to(&mut self.recipe);
                self.sidecar.active_recipe_mut().clone_from(&self.recipe);
                self.gpu_dirty = true;
                if self.try_persist().is_err() {
                    if !self.pending_tether_captures.contains(&path) {
                        self.pending_tether_captures.push_back(path);
                    }
                    ctx.request_repaint_after(Duration::from_millis(120));
                    return;
                }
            } else {
                let gate = std::sync::Arc::clone(&self.batch_commit);
                let Ok(_guard) = self.guard_sidecar_write(&gate) else {
                    if !self.pending_tether_captures.contains(&path) {
                        self.pending_tether_captures.push_back(path);
                    }
                    ctx.request_repaint_after(Duration::from_millis(120));
                    return;
                };
                let loaded_sc = load_sidecar_checked(&path);
                if let Some(err) = loaded_sc.rawr_json_error {
                    tracing::warn!(
                        "Skipped tether preset \"{}\" for {}: {err}",
                        preset.name,
                        path.display()
                    );
                } else {
                    let mut doc = loaded_sc.doc;
                    preset.apply_to(doc.active_recipe_mut());
                    if let Err(e) = save_sidecar(&path, &doc) {
                        tracing::warn!(
                            "Could not apply tether preset \"{}\" to {}: {e}",
                            preset.name,
                            path.display()
                        );
                    }
                }
            }
        }
        self.tether_seen.insert(path.clone());
        if let Err(e) = self.catalog.index_paths(std::slice::from_ref(&path)) {
            self.error = Some(tr_format!("Tether index failed: {0}", e));
            return;
        }
        self.tether_state.shot_count += 1;
        self.refresh();
        if self.tether_state.auto_develop {
            self.select(Some(path.clone()), ctx);
            self.set_mode(WorkspaceMode::Develop, ctx);
        }
        self.status_banner = Some(tr_format!(
            "Tether shot #{0}: {1}",
            self.tether_state.shot_count,
            path.file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.display().to_string())
        ));
    }

    pub(super) fn osm_tile_backoff_duration(failures: u32) -> Duration {
        let exp = failures.saturating_sub(1).min(4);
        let secs = (30u64.saturating_mul(1u64 << exp)).min(300);
        Duration::from_secs(secs)
    }

    pub(super) fn is_osm_tile_backed_off(&self, key: (u8, u32, u32), now: Instant) -> bool {
        self.osm_failed_tiles
            .get(&key)
            .is_some_and(|&(failed_at, failures)| {
                now.saturating_duration_since(failed_at) < Self::osm_tile_backoff_duration(failures)
            })
    }

    pub(super) fn ensure_osm_worker_started(&mut self) -> mpsc::SyncSender<OsmTileRequest> {
        if let Some(tx) = &self.osm_req_tx {
            return tx.clone();
        }
        let (req_tx, req_rx) = mpsc::sync_channel::<OsmTileRequest>(OSM_QUEUE_CAP);
        let shared_rx = Arc::new(Mutex::new(req_rx));
        for worker_idx in 0..OSM_WORKER_THREADS {
            let rx_worker = Arc::clone(&shared_rx);
            let resp_tx = self.osm_tx.clone();
            let _ = std::thread::Builder::new()
                .name(format!("rawr-osm-tile-{worker_idx}"))
                .spawn(move || {
                    loop {
                        let req = {
                            let Ok(guard) = rx_worker.lock() else {
                                break;
                            };
                            match guard.recv() {
                                Ok(r) => r,
                                Err(_) => break,
                            }
                        };
                        let color_img = req
                            .cache
                            .fetch_or_load_tile_png(req.z, req.x, req.y)
                            .ok()
                            .and_then(|png| {
                                let dyn_img = image::load_from_memory(&png).ok()?;
                                let rgba = dyn_img.to_rgba8();
                                let (w, h) = rgba.dimensions();
                                Some(egui::ColorImage::from_rgba_unmultiplied(
                                    [w as usize, h as usize],
                                    rgba.as_raw(),
                                ))
                            });
                        let _ = resp_tx.send((req.z, req.x, req.y, color_img));
                        req.ctx.request_repaint();
                    }
                });
        }
        self.osm_req_tx = Some(req_tx.clone());
        req_tx
    }

    pub(super) fn show_secondary_window(&mut self, ctx: &Context) {
        if !self.secondary_window_open {
            return;
        }
        let active_entry = self.selected.as_ref().and_then(|p| {
            self.entries
                .iter()
                .find(|e| &e.path == p)
                .or_else(|| self.all.iter().find(|e| &e.path == p))
                .cloned()
        });
        let tex_id_and_size = active_entry.as_ref().and_then(|e| {
            self.thumbs
                .get_or_request(&e.path, self.catalog.thumbnail_cache(), ctx)
                .map(|t| (t.id(), t.resolution_vec2()))
        });
        let rating = self.sidecar.curation.rating;
        let flag = self.sidecar.curation.flag;

        let mut should_close = false;
        let mut secondary_viewport = egui::ViewportBuilder::default()
            .with_title(tr("RAWr - Secondary Display"))
            .with_inner_size([1024.0, 720.0]);
        if let Some(icon) = &self.app_icon {
            secondary_viewport = secondary_viewport.with_icon(Arc::clone(icon));
        }
        ctx.show_viewport_immediate(
            egui::ViewportId::from_hash_of("rawr_secondary_display"),
            secondary_viewport,
            |ctx, _| {
                if ctx.input(|i| i.viewport().close_requested()) {
                    should_close = true;
                }
                egui::Panel::bottom("rawr_secondary_footer")
                    .exact_size(36.0)
                    .frame(
                        egui::Frame::new()
                            .fill(theme::BG_PANEL)
                            .inner_margin(egui::Margin::symmetric(14, 8)),
                    )
                    .show(ctx, |ui| {
                        ui.horizontal(|ui| {
                            let title = active_entry
                                .as_ref()
                                .map(|e| e.file_name.as_str())
                                .unwrap_or(tr("No active photo"));
                            ui.label(
                                RichText::new(title)
                                    .size(12.5)
                                    .strong()
                                    .color(Color32::WHITE),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let flag_txt = match flag {
                                    PickFlag::Picked => tr("PICKED"),
                                    PickFlag::Rejected => tr("REJECTED"),
                                    PickFlag::Unflagged => tr("UNFLAGGED"),
                                };
                                let flag_col = match flag {
                                    PickFlag::Picked => Color32::from_rgb(34, 197, 94),
                                    PickFlag::Rejected => Color32::from_rgb(239, 68, 68),
                                    PickFlag::Unflagged => theme::TEXT_MUTED,
                                };
                                ui.label(
                                    RichText::new(flag_txt).size(11.0).strong().color(flag_col),
                                );
                                ui.separator();
                                let stars = if rating > 0 {
                                    "*".repeat(rating.min(5) as usize)
                                } else {
                                    tr("Unrated").to_owned()
                                };
                                ui.label(
                                    RichText::new(stars)
                                        .monospace()
                                        .size(12.0)
                                        .color(Color32::from_rgb(234, 179, 8)),
                                );
                            });
                        });
                    });
                egui::CentralPanel::default()
                    .frame(egui::Frame::new().fill(theme::BG_CANVAS))
                    .show(ctx, |ui| {
                        let rect = ui.available_rect_before_wrap();
                        let painter = ui.painter_at(rect);
                        if let Some((tex_id, tex_size)) = tex_id_and_size {
                            let fitted = fit_rect_aspect(rect.shrink(16.0), tex_size);
                            painter.image(
                                tex_id,
                                fitted,
                                Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                                Color32::WHITE,
                            );
                        } else {
                            painter.text(
                                rect.center(),
                                Align2::CENTER_CENTER,
                                tr("Select a photo to preview on Secondary Display"),
                                FontId::proportional(14.0),
                                theme::TEXT_MUTED,
                            );
                        }
                    });
            },
        );
        if should_close {
            self.secondary_window_open = false;
        }
    }
}
