use super::RawrApp;
use super::color_proof::f32_to_f16_bits;
use super::decode_gpu::render_developed_photo_rgba8_with_gpu_strict;
use super::types::{
    ActiveWorkerGuard, ModelDownloadTarget, OsmTileRequest, PRINT_TEMP_SEQ, SlideshowExportPayload,
};
use super::ui_shortcuts_menus::open_in_os_default;
use crate::i18n::tr;
use crate::library_view::WorkspaceMode;
use crate::modules_view::{self, ModulesAction, PrintTemplate};
use egui::Context;
use rawr_catalog::{CatalogScope, parse_gpx_track};
use rawr_color::{OutputColorSpace, SRGB_TO_REC2020, srgb_to_linear};
use rawr_core::EditRecipe;
use rawr_decode::{DecodedImage, DecodedPixels};
use rawr_gpu::HeadlessGpu;
use rawr_optics::LensDatabase;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, mpsc};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

impl RawrApp {
    pub(super) fn print_templates_path(&self) -> PathBuf {
        self.data_dir.join("print_templates.json")
    }

    pub(super) fn load_print_templates(&mut self) {
        let path = self.print_templates_path();
        if let Ok(raw) = std::fs::read_to_string(&path) {
            match serde_json::from_str::<Vec<PrintTemplate>>(&raw) {
                Ok(templates) => {
                    self.print_state.saved_templates = templates;
                }
                Err(e) => {
                    tracing::warn!("Could not parse print templates at {}: {e}", path.display());
                }
            }
        }
    }

    fn save_print_templates(&mut self) -> Result<(), String> {
        let path = self.print_templates_path();
        let json = serde_json::to_string_pretty(&self.print_state.saved_templates)
            .map_err(|e| tr_format!("Failed to serialize print templates: {0}", e))?;
        rawr_platform::atomic_write_bytes(
            &path,
            json.as_bytes(),
            rawr_platform::Durability::Durable,
        )
        .map_err(|e| tr_format!("Failed to save print templates: {0}", e))
    }

    fn spawn_module_export(
        &mut self,
        status: impl Into<String>,
        ctx: &Context,
        job: impl FnOnce(modules_view::PhotoRgbaLoader<'_>) -> Result<String, String> + Send + 'static,
    ) {
        if self.pending_module_export.is_some() {
            self.status_banner = Some(tr("A print/book export is already running...").to_owned());
            return;
        }
        let ai_cache_dir = self.ai_cache_dir.clone();
        let lens_db = Arc::clone(&self.lens_db);
        let (tx, rx) = mpsc::channel();
        self.pending_module_export = Some(rx);
        self.error = None;
        self.status_banner = Some(status.into());
        let ctx_bg = ctx.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        std::thread::spawn(move || {
            let _worker_guard = worker_guard;
            let mut gpu_slot: Option<HeadlessGpu> = None;
            let mut loader = |path: &Path, max_edge: u32| {
                render_developed_photo_rgba8_with_gpu_strict(
                    &mut gpu_slot,
                    path,
                    max_edge,
                    &ai_cache_dir,
                    &lens_db,
                )
            };
            let res = job(&mut loader);
            let _ = tx.send(res);
            ctx_bg.request_repaint();
        });
    }

    pub(super) fn handle_modules_action(&mut self, a: ModulesAction, ctx: &Context) {
        if a.scan_faces {
            self.run_face_scan(ctx);
        }
        if let Some((idx, name)) = a.confirm_face_cluster
            && idx < self.people_state.clusters.len()
        {
            let cluster = self.people_state.clusters.remove(idx);
            let mut unique_paths: Vec<PathBuf> = Vec::new();
            let mut seen = HashSet::new();
            for (p, _) in cluster.photos {
                if seen.insert(p.clone()) {
                    unique_paths.push(p);
                }
            }
            match self.catalog.create_or_get_person(&name) {
                Ok(person_id) => {
                    match self.catalog.tag_person_on_photos(person_id, &unique_paths) {
                        Ok(n) => {
                            self.refresh();
                            self.error = None;
                            self.status_banner =
                                Some(tr_format!("Tagged \"{0}\" on {1} photo(s).", name, n));
                        }
                        Err(e) => self.error = Some(e.to_string()),
                    }
                }
                Err(e) => self.error = Some(e.to_string()),
            }
        }
        if let Some(person_id) = a.open_person_scope {
            self.set_scope(CatalogScope::Person(person_id));
            self.refresh();
            self.set_mode(WorkspaceMode::Library, ctx);
        }
        if let Some((id, new_name)) = a.rename_person {
            match self.catalog.rename_person(id, &new_name) {
                Ok(()) => {
                    self.refresh();
                    self.status_banner = Some(tr_format!("Renamed person to \"{0}\".", new_name));
                }
                Err(e) => self.error = Some(e.to_string()),
            }
        }
        if let Some(id) = a.delete_person {
            match self.catalog.delete_person(id) {
                Ok(()) => {
                    if self.scope == CatalogScope::Person(id) {
                        let next_scope = self.default_folder_scope();
                        self.set_scope(next_scope);
                    }
                    self.refresh();
                    self.status_banner = Some(tr("Deleted person.").into());
                }
                Err(e) => self.error = Some(e.to_string()),
            }
        }
        if let Some(id) = a.download_face_model {
            self.start_model_downloads(vec![ModelDownloadTarget::Face(id)], ctx);
        }
        if let Some(id) = a.delete_face_model
            && self.pending_face_download.is_none()
        {
            match self.develop_state.model_manager.delete_face_model(id) {
                Ok(()) => {
                    self.sync_face_model_status();
                    self.develop_state.invalidate_model_status_cache();
                    self.error = None;
                    self.status_banner = Some(tr_format!("Removed {0}.", tr(id.label())));
                }
                Err(e) => {
                    self.error = Some(tr_format!("Failed to delete {0}: {1}", tr(id.label()), e));
                }
            }
        }
        if !a.request_osm_tiles.is_empty() {
            let now = Instant::now();
            let req_tx = self.ensure_osm_worker_started();
            for (z, x, y) in a.request_osm_tiles {
                if self.map_state.osm_tile_textures.contains_key(&(z, x, y))
                    || self.osm_in_flight.contains(&(z, x, y))
                    || self.is_osm_tile_backed_off((z, x, y), now)
                {
                    continue;
                }
                if self.osm_in_flight.len() >= 16 {
                    break;
                }
                let req = OsmTileRequest {
                    z,
                    x,
                    y,
                    cache: self.osm_tile_cache.clone(),
                    ctx: ctx.clone(),
                };
                if req_tx.try_send(req).is_ok() {
                    self.osm_in_flight.insert((z, x, y));
                } else {
                    break;
                }
            }
        }
        if let Some((path, lat, lon)) = a.reverse_geocode_photo
            && self.pending_geocode.is_none()
        {
            self.map_state.reverse_geocode_busy = true;
            let (tx, rx) = mpsc::channel();
            self.pending_geocode = Some(rx);
            let ctx = ctx.clone();
            std::thread::spawn(move || {
                let res = rawr_catalog::reverse_geocode_nominatim(lat, lon).map(|r| (path, r));
                let _ = tx.send(res);
                ctx.request_repaint();
            });
        }
        if a.import_gpx
            && let Some(path) = rfd::FileDialog::new()
                .set_title(tr("Import GPX Tracklog (.gpx)"))
                .add_filter(tr("GPX Tracklog"), &["gpx"])
                .pick_file()
        {
            match std::fs::read_to_string(&path) {
                Ok(xml) => match parse_gpx_track(&xml) {
                    Ok(track) => {
                        let entries_snap = self.entries.clone();
                        let mut matched = 0usize;
                        let mut failed_msg: Option<String> = None;
                        for entry in &entries_snap {
                            let Some(ts) = entry.capture_timestamp_unix else {
                                continue;
                            };
                            let Some((lat, lon)) =
                                rawr_catalog::match_photo_to_gpx(ts, &track, 300)
                            else {
                                continue;
                            };
                            if let Err(e) = self.curate(Some(&entry.path), |c| {
                                c.gps_lat = Some(lat);
                                c.gps_lon = Some(lon);
                            }) {
                                failed_msg.get_or_insert(e);
                            } else {
                                matched += 1;
                            }
                        }
                        self.refresh();
                        self.error = failed_msg;
                        self.status_banner = Some(tr_format!(
                            "Loaded {0} GPX trackpoints; geotagged {1} photo(s).",
                            track.len(),
                            matched
                        ));
                    }
                    Err(e) => self.error = Some(tr_format!("Invalid GPX tracklog: {0}", e)),
                },
                Err(e) => self.error = Some(tr_format!("Could not read GPX file: {0}", e)),
            }
        }
        if let Some(path) = a.select_photo {
            self.select(Some(path), ctx);
        }
        if let Some((path, lat, lon)) = a.set_photo_gps
            && self
                .curate(Some(&path), |c| {
                    c.gps_lat = lat;
                    c.gps_lon = lon;
                })
                .is_ok()
        {
            self.status_banner = Some(match (lat, lon) {
                (Some(la), Some(lo)) => tr_format!(
                    "Updated GPS coordinates ({0}, {1}).",
                    format_args!("{:.4}", la),
                    format_args!("{:.4}", lo)
                ),
                _ => tr("Cleared GPS coordinates.").to_owned(),
            });
        }
        if a.export_print_pdf {
            if self.pending_module_export.is_some() {
                self.status_banner =
                    Some(tr("A print/book export is already running...").to_owned());
            } else if let Some(out_path) = rfd::FileDialog::new()
                .set_title(tr("Export Print PDF"))
                .add_filter(tr("PDF Document"), &["pdf"])
                .set_file_name("contact_sheet.pdf")
                .save_file()
            {
                let print_state = self.print_state.clone();
                let entries = self.entries.clone();
                self.spawn_module_export(tr("Exporting Print PDF..."), ctx, move |loader| {
                    let pages = modules_view::compose_print_pages_pdf_with_loader(
                        &print_state,
                        &entries,
                        &out_path,
                        loader,
                    )?;
                    Ok(tr_format!(
                        "Exported {0}-page Print PDF to {1}.",
                        pages,
                        out_path.display()
                    ))
                });
            }
        }
        if a.pick_print_icc
            && let Some(path) = rfd::FileDialog::new()
                .set_title(tr("Select Printer / Paper ICC Profile"))
                .add_filter(tr("ICC Profile"), &["icc", "icm"])
                .pick_file()
        {
            let name = path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.display().to_string());
            self.print_state.printer_icc_path = Some(path);
            self.error = None;
            self.status_banner = Some(tr_format!("Selected printer ICC profile: {0}", name));
        }
        if a.clear_print_icc {
            self.print_state.printer_icc_path = None;
            self.status_banner = Some(tr("Cleared printer ICC profile (using sRGB).").to_owned());
        }
        if a.export_print_tiff {
            if self.pending_module_export.is_some() {
                self.status_banner =
                    Some(tr("A print/book export is already running...").to_owned());
            } else if self.entries.is_empty() {
                self.error = Some(tr("No photos available to export print TIFF").to_owned());
            } else if let Some(out_path) = rfd::FileDialog::new()
                .set_title(tr("Export Print Sheet TIFF"))
                .add_filter(tr("TIFF Image"), &["tif", "tiff"])
                .set_file_name("print_sheet.tif")
                .save_file()
            {
                let print_state = self.print_state.clone();
                let entries = self.entries.clone();
                self.spawn_module_export(tr("Exporting Print Sheet TIFF..."), ctx, move |loader| {
                    let protected_sources: Vec<PathBuf> =
                        entries.iter().map(|e| e.path.clone()).collect();
                    if protected_sources
                        .iter()
                        .any(|src| rawr_export::paths_refer_to_same_file(src, &out_path))
                    {
                        return Err(tr_format!(
                            "Refusing to overwrite original photo with Print TIFF: {0}",
                            out_path.display()
                        ));
                    }
                    let icc_bytes: Option<Vec<u8>> = match &print_state.printer_icc_path {
                        Some(icc_path) => std::fs::read(icc_path).map(Some).map_err(|e| {
                            tr_format!("Could not read printer ICC profile: {0}", e)
                        })?,
                        None => OutputColorSpace::Srgb.encode_icc_bytes().ok(),
                    };
                    let (w, h, rgba8) = modules_view::compose_print_sheet_rgba_with_loader(
                        &print_state,
                        &entries,
                        loader,
                    )?;
                    match rawr_export::write_print_tiff_rgba8_with_icc_checked(
                        &out_path,
                        w,
                        h,
                        &rgba8,
                        print_state.dpi,
                        icc_bytes.as_deref(),
                        &protected_sources,
                    ) {
                        Ok(()) => Ok(tr_format!(
                            "Exported Print TIFF ({0} DPI) to {1}.",
                            print_state.dpi,
                            out_path.display()
                        )),
                        Err(rawr_export::ExportError::WouldOverwriteSource(p)) => Err(tr_format!(
                            "Refusing to overwrite original photo with Print TIFF: {0}",
                            p.display()
                        )),
                        Err(e) => {
                            modules_view::export_print_sheet_tiff_with_loader(
                                &print_state,
                                &entries,
                                &out_path,
                                loader,
                            )
                            .map_err(|fallback_err| {
                                tr_format!(
                                    "Failed to export Print TIFF: {0} ({1})",
                                    e,
                                    fallback_err
                                )
                            })?;
                            Ok(tr_format!(
                                "Exported Print TIFF to {0}.",
                                out_path.display()
                            ))
                        }
                    }
                });
            }
        }
        if a.print_via_os_dialog {
            let seq = PRINT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_pdf =
                std::env::temp_dir().join(format!("rawr_print_{}_{seq}.pdf", std::process::id()));
            let print_state = self.print_state.clone();
            let entries = self.entries.clone();
            self.spawn_module_export(
                tr("Preparing print sheet for OS dialog..."),
                ctx,
                move |loader| {
                    modules_view::compose_print_pages_pdf_with_loader(
                        &print_state,
                        &entries,
                        &tmp_pdf,
                        loader,
                    )?;
                    rawr_platform::open_in_os_print_dialog(&tmp_pdf)
                        .map_err(|e| tr_format!("Could not open OS print dialog: {0}", e))
                },
            );
        }
        if a.print_direct_to_printer {
            let seq = PRINT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_pdf =
                std::env::temp_dir().join(format!("rawr_print_{}_{seq}.pdf", std::process::id()));
            let print_state = self.print_state.clone();
            let entries = self.entries.clone();
            self.spawn_module_export(
                tr("Sending print sheet to system printer..."),
                ctx,
                move |loader| {
                    modules_view::compose_print_pages_pdf_with_loader(
                        &print_state,
                        &entries,
                        &tmp_pdf,
                        loader,
                    )?;
                    rawr_platform::send_to_system_printer(&tmp_pdf)
                        .map_err(|e| tr_format!("Direct print failed: {0}", e))
                },
            );
        }
        if a.save_print_templates {
            match self.save_print_templates() {
                Ok(()) => {
                    self.error = None;
                    self.status_banner = Some(tr("Saved print templates.").to_owned());
                }
                Err(e) => self.error = Some(e),
            }
        }
        if a.export_book_pdf {
            if self.pending_module_export.is_some() {
                self.status_banner =
                    Some(tr("A print/book export is already running...").to_owned());
            } else if let Some(out_path) = rfd::FileDialog::new()
                .set_title(tr("Export Photo Book PDF"))
                .add_filter(tr("PDF Document"), &["pdf"])
                .set_file_name("photo_book.pdf")
                .save_file()
            {
                let book_state = self.book_state.clone();
                self.spawn_module_export(tr("Exporting Photo Book PDF..."), ctx, move |loader| {
                    let pages = modules_view::export_book_to_pdf_with_loader(
                        &book_state,
                        &out_path,
                        loader,
                    )?;
                    Ok(tr_format!(
                        "Exported {0}-page Photo Book PDF to {1}.",
                        pages,
                        out_path.display()
                    ))
                });
            }
        }
        if a.exit_slideshow {
            self.set_mode(WorkspaceMode::Library, ctx);
        }
        if a.export_slideshow_mp4 && !self.slideshow_state.exporting_mp4 {
            let slide_sources: Vec<PathBuf> = self
                .entries
                .iter()
                .filter(|e| !e.is_video)
                .map(|e| e.path.clone())
                .collect();
            if slide_sources.is_empty() {
                self.error = Some(tr("No photos available to export slideshow MP4.").to_owned());
            } else if let Some(out_mp4) = rfd::FileDialog::new()
                .set_title(tr("Export Slideshow MP4"))
                .add_filter(tr("MP4 Video"), &["mp4"])
                .set_file_name("slideshow.mp4")
                .save_file()
            {
                let duration_secs = self.slideshow_state.duration_secs;
                let ai_cache_dir = self.ai_cache_dir.clone();
                let lens_db = Arc::clone(&self.lens_db);
                let (tx, rx) = mpsc::channel();
                self.slideshow_export_rx = Some(rx);
                self.slideshow_state.exporting_mp4 = true;
                self.status_banner = Some(tr_format!(
                    "Exporting {0}-slide MP4 video...",
                    slide_sources.len()
                ));
                let ctx_export = ctx.clone();
                let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
                std::thread::spawn(move || {
                    let _worker_guard = worker_guard;
                    struct TempDirCleanup(PathBuf);
                    impl Drop for TempDirCleanup {
                        fn drop(&mut self) {
                            let _ = std::fs::remove_dir_all(&self.0);
                        }
                    }

                    let stamp = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_nanos())
                        .unwrap_or(0);
                    let temp_dir = std::env::temp_dir()
                        .join(format!("rawr_slideshow_mp4_{}_{stamp}", std::process::id()));
                    let res: SlideshowExportPayload = (|| {
                        std::fs::create_dir_all(&temp_dir).map_err(|e| {
                            tr_format!("Failed to create slideshow temp dir: {0}", e)
                        })?;
                        let _cleanup = TempDirCleanup(temp_dir.clone());
                        let mut gpu_slot: Option<HeadlessGpu> = None;
                        let mut slide_paths = Vec::with_capacity(slide_sources.len());
                        for (idx, photo_path) in slide_sources.iter().enumerate() {
                            let (w, h, rgba8) = render_developed_photo_rgba8_with_gpu_strict(
                                &mut gpu_slot,
                                photo_path,
                                1920,
                                &ai_cache_dir,
                                &lens_db,
                            )
                            .map_err(|e| {
                                tr_format!(
                                    "Failed to render slideshow frame {0}: {1}",
                                    photo_path.display(),
                                    e
                                )
                            })?;
                            let img = image::RgbaImage::from_raw(w, h, rgba8).ok_or_else(|| {
                                tr_format!("Invalid RGBA buffer for slide frame {0}", idx)
                            })?;
                            let frame_path = temp_dir.join(format!("slide_{idx:04}.png"));
                            img.save(&frame_path).map_err(|e| {
                                tr_format!("Failed to save slide frame {0}: {1}", idx, e)
                            })?;
                            slide_paths.push(frame_path);
                        }
                        if slide_paths.is_empty() {
                            return Err(tr("Failed to render any slideshow frames.").to_owned());
                        }
                        let count = slide_paths.len();
                        rawr_platform::export_slideshow_mp4(
                            &slide_paths,
                            duration_secs,
                            1920,
                            1080,
                            30,
                            &out_mp4,
                        )
                        .map_err(|e| e.to_string())?;
                        Ok((out_mp4, count))
                    })();
                    let _ = tx.send(res);
                    ctx_export.request_repaint();
                });
            }
        }
        if let Some((path, trim_in, trim_out)) = a.update_video_trim {
            let _ = self.curate(Some(&path), |c| {
                c.video_trim_in_sec = trim_in;
                c.video_trim_out_sec = trim_out;
            });
        }
        if let Some(path) = a.open_video_external
            && let Err(e) = open_in_os_default(&path)
        {
            self.error = Some(tr_format!("Could not open video externally: {0}", e));
        }
        if let Some((path, time_sec)) = a.seek_video_time {
            let clamped = time_sec.max(0.0);
            self.video_player.current_time_sec = clamped;
            if self.video_decode_in_flight {
                self.pending_video_seek = Some(f64::from(clamped));
            } else {
                self.request_video_frame(path, clamped, ctx);
            }
        }
        if let Some((path, time_sec)) = a.capture_video_still
            && self.video_still_rx.is_none()
        {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("video_still");
            let default_name = format!("{stem}_{:.1}s.png", time_sec.max(0.0));
            let mut dlg = rfd::FileDialog::new()
                .set_title(tr("Capture Video Still (PNG)"))
                .add_filter(tr("PNG Image"), &["png"])
                .set_file_name(&default_name);
            if let Some(parent) = path.parent() {
                dlg = dlg.set_directory(parent);
            }
            if let Some(out_path) = dlg.save_file() {
                let (tx, rx) = mpsc::channel();
                self.video_still_rx = Some(rx);
                self.video_player.status_message =
                    Some(tr("Capturing full-res still...").to_owned());
                let ctx = ctx.clone();
                let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
                std::thread::spawn(move || {
                    let _worker_guard = worker_guard;
                    let res = rawr_platform::capture_video_still(
                        &path,
                        f64::from(time_sec.max(0.0)),
                        &out_path,
                    )
                    .map(|()| out_path)
                    .map_err(|e| e.to_string());
                    let _ = tx.send(res);
                    ctx.request_repaint();
                });
            }
        }
        if let Some(path) = a.export_graded_video
            && !self.video_player.exporting
        {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("graded_video");
            let default_name = format!("{stem}_graded.mp4");
            let mut dlg = rfd::FileDialog::new()
                .set_title(tr("Export Graded MP4 Video"))
                .add_filter(tr("MP4 Video"), &["mp4"])
                .set_file_name(&default_name);
            if let Some(parent) = path.parent() {
                dlg = dlg.set_directory(parent);
            }
            if let Some(out_mp4) = dlg.save_file() {
                let trim_in = f64::from(
                    self.sidecar
                        .curation
                        .video_trim_in_sec
                        .unwrap_or(0.0)
                        .max(0.0),
                );
                let trim_out = self.sidecar.curation.video_trim_out_sec.map(f64::from);
                let apply_grade =
                    self.video_player.apply_develop_grade_on_export && !self.recipe.is_neutral();
                let recipe = self.recipe.clone();
                let lens_db = Arc::clone(&self.lens_db);
                let (tx, rx) = mpsc::channel();
                self.video_export_rx = Some(rx);
                self.video_player.exporting = true;
                self.video_player.status_message = Some(if apply_grade {
                    tr("Generating 3D LUT and exporting graded MP4...").to_owned()
                } else {
                    tr("Exporting trimmed MP4...").to_owned()
                });
                let ctx = ctx.clone();
                let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
                std::thread::spawn(move || {
                    let _worker_guard = worker_guard;
                    let temp_lut = if apply_grade {
                        generate_recipe_cube_lut_file(&recipe, &lens_db)
                    } else {
                        None
                    };
                    let res = rawr_platform::export_trimmed_graded_video(
                        &path,
                        trim_in,
                        trim_out,
                        temp_lut.as_deref(),
                        &out_mp4,
                    )
                    .map(|()| out_mp4)
                    .map_err(|e| e.to_string());
                    if let Some(lut_path) = temp_lut {
                        let _ = std::fs::remove_file(lut_path);
                    }
                    let _ = tx.send(res);
                    ctx.request_repaint();
                });
            }
        }
        if a.detect_tether_camera {
            self.start_detect_tether_camera(ctx);
        }
        if a.refresh_tether_settings {
            self.start_refresh_tether_settings(ctx);
        }
        if let Some((key, value)) = a.set_tether_config {
            self.start_set_tether_config(key, value, ctx);
        }
        if let Some(enabled) = a.toggle_tether_live_view {
            if enabled && self.tether_state.active && self.tether_state.connected_camera.is_some() {
                self.tether_state.live_view_active = true;
                self.tether_live_view_last_req = 0.0;
                self.tether_state.tether_status = Some(tr("Live View (EVF) active.").to_owned());
                if self.mode != WorkspaceMode::Develop {
                    self.set_mode(WorkspaceMode::Develop, ctx);
                }
            } else {
                self.stop_tether_live_view();
            }
        }
        if a.tether_capture_usb {
            self.start_tether_capture_usb(ctx);
        }
        if a.trigger_tether_shutter {
            self.trigger_tether_shutter_command(ctx);
        }
        if a.stop_tether {
            self.stop_tether_session();
        }
    }

    pub(super) fn request_video_frame(&mut self, path: PathBuf, time_sec: f32, ctx: &Context) {
        let clamped = time_sec.max(0.0);
        if self.video_decode_in_flight || self.video_frame_rx.is_some() {
            self.pending_video_seek = Some(f64::from(clamped));
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.video_decode_in_flight = true;
        self.video_frame_rx = Some((path.clone(), rx));
        let ctx = ctx.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        std::thread::spawn(move || {
            let _worker_guard = worker_guard;
            let res = rawr_platform::extract_video_frame_rgba(&path, f64::from(clamped), 1280)
                .map_err(|e| e.to_string());
            let _ = tx.send(res);
            ctx.request_repaint();
        });
    }
}

/// Generates a temporary 17x17x17 Adobe `.cube` 3D LUT file baking the active
/// Develop `recipe`'s global tone/color look via the headless GPU pipeline.
/// Returns `None` gracefully if no headless GPU adapter is available.
fn generate_recipe_cube_lut_file(
    recipe: &EditRecipe,
    lens_db: &Arc<LensDatabase>,
) -> Option<PathBuf> {
    const N: usize = 17;
    let width = (N * N) as u32;
    let height = N as u32;
    let mut rgba_f16 = vec![0u16; (width as usize) * (height as usize) * 4];
    let one_f16 = f32_to_f16_bits(1.0);

    // Standard Adobe `.cube` ordering: R varies fastest, then G, then B slowest.
    for b_i in 0..N {
        let bf = b_i as f32 / (N - 1) as f32;
        for g_i in 0..N {
            let gf = g_i as f32 / (N - 1) as f32;
            for r_i in 0..N {
                let rf = r_i as f32 / (N - 1) as f32;
                let lin_srgb = [srgb_to_linear(rf), srgb_to_linear(gf), srgb_to_linear(bf)];
                let rec2020 = SRGB_TO_REC2020.mul_vec(lin_srgb);
                let x = g_i * N + r_i;
                let y = b_i;
                let idx = (y * (width as usize) + x) * 4;
                rgba_f16[idx] = f32_to_f16_bits(rec2020[0].max(0.0));
                rgba_f16[idx + 1] = f32_to_f16_bits(rec2020[1].max(0.0));
                rgba_f16[idx + 2] = f32_to_f16_bits(rec2020[2].max(0.0));
                rgba_f16[idx + 3] = one_f16;
            }
        }
    }

    let cube_img = DecodedImage {
        width,
        height,
        pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
        metadata: rawr_core::PhotoMetadata::default(),
    };

    // Strip spatial/geometric effects so the 3D LUT captures pure global color & tone.
    let mut lut_recipe = recipe.clone();
    lut_recipe.geometry = rawr_core::GeometrySettings::default();
    lut_recipe.optics = rawr_core::OpticsSettings::default();
    lut_recipe.masks.clear();
    lut_recipe.spots.clear();
    lut_recipe.red_eyes.clear();
    lut_recipe.lens_blur = rawr_core::LensBlurSettings::default();
    lut_recipe.relight = None;
    lut_recipe.effects = rawr_core::EffectsSettings::default();
    lut_recipe.detail = rawr_core::DetailSettings::default();
    lut_recipe.texture = 0.0;
    lut_recipe.clarity = 0.0;
    lut_recipe.dehaze = 0.0;

    let mut headless = HeadlessGpu::with_lens_db(Arc::clone(lens_db)).ok()?;
    let (rw, rh, rgba16) = headless.pipeline.render_decoded_to_rgba16_srgb(
        &headless.device,
        &headless.queue,
        &cube_img,
        &lut_recipe,
    )?;
    if rw != width || rh != height {
        return None;
    }

    let mut cube = String::with_capacity(N * N * N * 28 + 128);
    cube.push_str("TITLE \"rawr Develop Grade\"\n");
    cube.push_str(&format!("LUT_3D_SIZE {N}\n"));
    cube.push_str("DOMAIN_MIN 0.0 0.0 0.0\n");
    cube.push_str("DOMAIN_MAX 1.0 1.0 1.0\n");
    for b_i in 0..N {
        for g_i in 0..N {
            for r_i in 0..N {
                let x = g_i * N + r_i;
                let y = b_i;
                let idx = (y * (width as usize) + x) * 4;
                let r = f32::from(rgba16[idx]) / 65535.0;
                let g = f32::from(rgba16[idx + 1]) / 65535.0;
                let b = f32::from(rgba16[idx + 2]) / 65535.0;
                cube.push_str(&format!("{r:.6} {g:.6} {b:.6}\n"));
            }
        }
    }

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let out_path = std::env::temp_dir().join(format!(
        "rawr_video_grade_{}_{stamp}.cube",
        std::process::id()
    ));
    std::fs::write(&out_path, cube).ok()?;
    Some(out_path)
}
