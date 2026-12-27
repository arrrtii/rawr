use super::test_app;
use crate::app::RawrApp;
use crate::app::decode_gpu::render_developed_photo_rgba8_with_gpu_strict;
use crate::export_dialog::{ExportBatchState, ExportScope};
use crate::library_view::{LibraryAction, WorkspaceMode};
use crate::modules_view::{self, FaceClusterPreview, ModulesAction, PrintTemplate};
use egui::{Context, Event, Key, Modifiers, Pos2, RawInput, Rect, vec2};
use rawr_catalog::{
    CatalogScope, PublishItemStatus, ReverseGeocodeResult, compute_publish_render_hash,
    load_sidecar, save_sidecar,
};
use rawr_core::SidecarDocument;
use rawr_decode::generate_synthetic_bayer_raw;
use rawr_export::{
    ExportFormat, ExportSettings, PsdLayerInput, PsdOutputTarget, RenderedImageBuffer,
    WebGalleryOptions, WebGalleryPhoto, export_html_web_gallery_checked,
    export_rendered_image_to_path, write_psd_multilayer_rgba8_checked,
};
use rawr_gpu::HeadlessGpu;
use rawr_optics::LensDatabase;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[test]
fn export_job_populates_source_metadata_from_sidecar() {
    test_app("export_metadata", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("DSC_0001.jpg");
        let p2 = folder.join("DSC_0002.jpg");
        std::fs::write(&p1, b"jpg").unwrap();
        std::fs::write(&p2, b"jpg").unwrap();
        app.open(folder.to_owned(), &ctx);

        // Populate sidecar curation metadata for both photos
        app.curate(Some(&p1), |c| {
            c.title = Some("Dawn Ridge".to_owned());
            c.caption = Some("First light over the summit".to_owned());
            c.keywords = vec!["mountain".to_owned(), "sunrise".to_owned()];
            c.rating = 5;
        })
        .unwrap();
        app.curate(Some(&p2), |c| {
            c.title = Some("Valley Mist".to_owned());
            c.caption = Some("Fog rolling through pines".to_owned());
            c.keywords = vec!["forest".to_owned()];
            c.rating = 4;
        })
        .unwrap();

        // Attach decoded camera EXIF metadata for active photo p1
        let mut decoded = generate_synthetic_bayer_raw(32, 32);
        decoded.metadata.make = "SONY".to_owned();
        decoded.metadata.model = "ILCE-7RM5".to_owned();
        decoded.metadata.lens = Some("FE 24-70mm F2.8 GM II".to_owned());
        decoded.metadata.iso = Some(400);
        decoded.metadata.aperture = Some(2.8);
        decoded.metadata.focal_length_mm = Some(50.0);
        decoded.metadata.shutter_speed = Some("1/500s".to_owned());
        decoded.metadata.capture_date = Some("2026:05:12 06:14:22".to_owned());
        app.decoded = Some(Arc::new(decoded));

        // Current scope uses live decoded EXIF + sidecar curation
        let current_jobs = app.build_export_jobs(ExportScope::Current, "DSC_0001.jpg".into());
        assert_eq!(current_jobs.len(), 1);
        let m1 = current_jobs[0]
            .metadata
            .as_ref()
            .expect("Current export job should populate ExportSourceMetadata");
        assert_eq!(m1.make.as_deref(), Some("SONY"));
        assert_eq!(m1.model.as_deref(), Some("ILCE-7RM5"));
        assert_eq!(m1.lens.as_deref(), Some("FE 24-70mm F2.8 GM II"));
        assert_eq!(m1.iso, Some(400));
        assert_eq!(m1.aperture, Some(2.8));
        assert_eq!(m1.focal_length_mm, Some(50.0));
        assert_eq!(m1.shutter_speed.as_deref(), Some("1/500s"));
        assert_eq!(m1.capture_date.as_deref(), Some("2026:05:12 06:14:22"));
        assert_eq!(m1.title.as_deref(), Some("Dawn Ridge"));
        assert_eq!(m1.caption.as_deref(), Some("First light over the summit"));
        assert_eq!(m1.keywords, vec!["mountain", "sunrise"]);
        assert_eq!(m1.rating, 5);

        // AllFiltered scope populates metadata for every photo from its sidecar
        let all_jobs = app.build_export_jobs(ExportScope::AllFiltered, "DSC_0001.jpg".into());
        assert_eq!(all_jobs.len(), 2);
        let job2 = all_jobs
            .iter()
            .find(|j| j.path.as_ref() == Some(&p2))
            .expect("p2 job");
        let m2 = job2
            .metadata
            .as_ref()
            .expect("Batch export job should populate ExportSourceMetadata");
        assert_eq!(m2.title.as_deref(), Some("Valley Mist"));
        assert_eq!(m2.caption.as_deref(), Some("Fog rolling through pines"));
        assert_eq!(m2.keywords, vec!["forest"]);
        assert_eq!(m2.rating, 4);

        // Selected scope populates metadata for selected photos
        app.selected_paths.insert(p1.clone());
        app.selected_paths.insert(p2.clone());
        let selected_jobs = app.build_export_jobs(ExportScope::Selected, "DSC_0001.jpg".into());
        assert_eq!(selected_jobs.len(), 2);
        assert!(selected_jobs.iter().all(|j| j.metadata.is_some()));
    });
}

#[test]
fn specialized_modules_people_map_print_book_slideshow_and_tether() {
    test_app("specialized_modules", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("PORTRAIT_01.png");
        let p2 = folder.join("LANDSCAPE_02.png");
        let sample = image::RgbImage::from_fn(64, 48, |x, y| {
            image::Rgb([(x * 4) as u8, (y * 5) as u8, 140])
        });
        sample.save(&p1).unwrap();
        sample.save(&p2).unwrap();

        app.open(folder.to_owned(), &ctx);
        assert_eq!(app.entries.len(), 2);

        // 1. People module: confirm cluster -> creates person, tags photos, opens Person scope
        app.set_mode(WorkspaceMode::People, &ctx);
        app.people_state.clusters.push(FaceClusterPreview {
            photos: vec![(p1.clone(), [0.25, 0.2, 0.75, 0.7])],
            name_input: "Alice".to_owned(),
        });
        app.handle_modules_action(
            ModulesAction {
                confirm_face_cluster: Some((0, "Alice".to_owned())),
                ..Default::default()
            },
            &ctx,
        );
        assert!(app.people_state.clusters.is_empty());
        assert_eq!(app.people.len(), 1);
        assert_eq!(app.people[0].name, "Alice");
        let alice_id = app.people[0].id;

        app.handle_modules_action(
            ModulesAction {
                open_person_scope: Some(alice_id),
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.mode, WorkspaceMode::Library);
        assert_eq!(app.scope, CatalogScope::Person(alice_id));
        assert_eq!(app.filmstrip_scope_label(), "Person: Alice");
        assert_eq!(app.entries.len(), 1);
        assert_eq!(app.entries[0].path, p1);

        // Restore folder scope & test rename_person
        app.library_action(
            LibraryAction {
                set_scope: Some(CatalogScope::Folder(folder.to_owned())),
                ..Default::default()
            },
            &ctx,
        );
        app.handle_modules_action(
            ModulesAction {
                rename_person: Some((alice_id, "Alice M.".to_owned())),
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.people[0].name, "Alice M.");

        // 2. Map module: set GPS coordinates manually & persist to sidecar + catalog
        app.set_mode(WorkspaceMode::Map, &ctx);
        app.handle_modules_action(
            ModulesAction {
                set_photo_gps: Some((p1.clone(), Some(35.6762), Some(139.6503))),
                ..Default::default()
            },
            &ctx,
        );
        let mapped = app.entries.iter().find(|e| e.path == p1).unwrap();
        assert!((mapped.gps_lat.unwrap() - 35.6762).abs() < 1e-4);
        assert!((mapped.gps_lon.unwrap() - 139.6503).abs() < 1e-4);

        // 3. Print module: compose real Print PDF & Print TIFF cleanly
        app.set_mode(WorkspaceMode::Print, &ctx);
        let print_pdf = folder.join("contact.pdf");
        let pages =
            modules_view::compose_print_pages_pdf(&app.print_state, &app.entries, &print_pdf)
                .unwrap();
        assert_eq!(pages, 1);
        assert!(print_pdf.is_file());
        assert!(std::fs::read(&print_pdf).unwrap().starts_with(b"%PDF-1.4"));

        let print_tif = folder.join("contact.tif");
        modules_view::export_print_sheet_tiff(&app.print_state, &app.entries, &print_tif).unwrap();
        assert!(print_tif.is_file());

        // 4. Book module: auto-populate & export real multi-page Book PDF
        app.set_mode(WorkspaceMode::Book, &ctx);
        app.book_state.populate_from_entries_if_empty(&app.entries);
        assert!(app.book_state.pages.len() >= 2);
        let book_pdf = folder.join("book.pdf");
        let book_pages = modules_view::export_book_to_pdf(&app.book_state, &book_pdf).unwrap();
        assert_eq!(book_pages, app.book_state.pages.len());
        assert!(std::fs::read(&book_pdf).unwrap().starts_with(b"%PDF-1.4"));

        // 5. Slideshow module: enter & exit cleanly back to Library
        app.set_mode(WorkspaceMode::Slideshow, &ctx);
        assert_eq!(app.mode, WorkspaceMode::Slideshow);
        app.handle_modules_action(
            ModulesAction {
                exit_slideshow: true,
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.mode, WorkspaceMode::Library);

        // 6. Tethered Capture: start session, ingest incoming photo, auto-open in Develop, stop
        let tether_dir = folder.join("tether_in");
        app.start_tether_session(
            "Studio A".to_owned(),
            tether_dir.clone(),
            String::new(),
            true,
            &ctx,
        );
        assert!(app.tether_state.active);
        let shot = tether_dir.join("TETHER_001.png");
        sample.save(&shot).unwrap();
        app.ingest_tether_capture(shot.clone(), &ctx);
        assert_eq!(app.tether_state.shot_count, 1);
        assert_eq!(app.mode, WorkspaceMode::Develop);
        assert_eq!(app.selected.as_ref(), Some(&shot));
        app.handle_modules_action(
            ModulesAction {
                stop_tether: true,
                ..Default::default()
            },
            &ctx,
        );
        assert!(!app.tether_state.active);

        // 7. Secondary Display toggle via F11 shortcut
        assert!(!app.secondary_window_open);
        let f11_press = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
            events: vec![Event::Key {
                key: Key::F11,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            }],
            ..Default::default()
        };
        let f11_release = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
            events: vec![Event::Key {
                key: Key::F11,
                physical_key: None,
                pressed: false,
                repeat: false,
                modifiers: Modifiers::NONE,
            }],
            ..Default::default()
        };
        ctx.run_ui(f11_press.clone(), |ui| app.shortcuts(ui.ctx()))
            .textures_delta
            .clear();
        ctx.run_ui(f11_release.clone(), |ui| app.shortcuts(ui.ctx()))
            .textures_delta
            .clear();
        assert!(app.secondary_window_open);
        ctx.run_ui(f11_press, |ui| app.shortcuts(ui.ctx()))
            .textures_delta
            .clear();
        ctx.run_ui(f11_release, |ui| app.shortcuts(ui.ctx()))
            .textures_delta
            .clear();
        assert!(!app.secondary_window_open);
    });
}

#[test]
fn print_templates_disk_persistence_roundtrip() {
    test_app("print_templates_persist", |app, _| {
        let ctx = Context::default();
        app.print_state.dpi = 300;
        app.print_state.margin_inches = 0.75;
        app.print_state.identity_plate = "Studio Archive".to_owned();
        let tpl = PrintTemplate::from_state("Gallery 300dpi".to_owned(), &app.print_state);
        app.print_state.saved_templates = vec![tpl.clone()];

        app.handle_modules_action(
            ModulesAction {
                save_print_templates: true,
                ..Default::default()
            },
            &ctx,
        );
        assert!(app.print_templates_path().is_file());

        app.print_state.saved_templates.clear();
        app.load_print_templates();
        assert_eq!(app.print_state.saved_templates, vec![tpl]);
    });
}

#[test]
fn render_developed_photo_rgba8_with_gpu_applies_develop_exposure_edit() {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "rawr_wave3_gpu_dev_render_{}_{stamp}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let photo = dir.join("exposure_test.jpg");
    let img = image::RgbImage::from_pixel(64, 48, image::Rgb([72, 72, 72]));
    img.save(&photo).unwrap();

    let ai_cache_dir = dir.join("ai_enhance");
    std::fs::create_dir_all(&ai_cache_dir).unwrap();
    let lens_db = Arc::new(LensDatabase::default());
    let mut gpu_slot: Option<HeadlessGpu> = None;

    let mean_luma = |rgba: &[u8]| -> f64 {
        let px = rgba.len() / 4;
        let sum: u64 = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u64::from(c[0]) + u64::from(c[1]) + u64::from(c[2]))
            .sum();
        sum as f64 / (px.max(1) as f64 * 3.0)
    };

    // Neutral 0.0 EV render
    let (nw, nh, neutral_rgba) = render_developed_photo_rgba8_with_gpu_strict(
        &mut gpu_slot,
        &photo,
        64,
        &ai_cache_dir,
        &lens_db,
    )
    .expect("neutral render should succeed");
    assert_eq!((nw, nh), (64, 48));
    let neutral_mean = mean_luma(&neutral_rgba);

    // Save sidecar with +2.0 EV Develop exposure edit
    let mut doc = load_sidecar(&photo);
    doc.active_recipe_mut().exposure = 2.0;
    save_sidecar(&photo, &doc).unwrap();

    let (bw, bh, bright_rgba) = render_developed_photo_rgba8_with_gpu_strict(
        &mut gpu_slot,
        &photo,
        64,
        &ai_cache_dir,
        &lens_db,
    )
    .expect("edited render should succeed");
    assert_eq!((bw, bh), (64, 48));
    let bright_mean = mean_luma(&bright_rgba);

    // Offline/missing original photo must fail strictly (never fall back to thumbnail or proxy).
    let missing_photo = dir.join("offline_missing.jpg");
    assert!(
        render_developed_photo_rgba8_with_gpu_strict(
            &mut gpu_slot,
            &missing_photo,
            64,
            &ai_cache_dir,
            &lens_db,
        )
        .is_err(),
        "strict export render must reject missing/offline photos"
    );

    let _ = std::fs::remove_dir_all(&dir);

    if gpu_slot.is_some() {
        assert!(
            bright_mean > neutral_mean + 30.0,
            "expected +2.0 EV GPU render ({bright_mean:.1}) to be much brighter than neutral ({neutral_mean:.1})"
        );
    }
}

#[test]
fn refresh_publish_services_tracks_dirty_status_transitions() {
    test_app("publish_services_dirty_tracking", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("PUB_01.png");
        let p2 = folder.join("PUB_02.png");
        let img = image::RgbImage::from_pixel(16, 16, image::Rgb([120, 140, 160]));
        img.save(&p1).unwrap();
        img.save(&p2).unwrap();

        app.open(folder.to_owned(), &ctx);
        assert_eq!(app.entries.len(), 2);

        let out_dir = folder.join("published_exports");
        std::fs::create_dir_all(&out_dir).unwrap();
        let service_id = app
            .catalog
            .create_publish_service("Client Delivery", &out_dir, "{}")
            .unwrap();

        // Add both photos via LibraryAction and switch to PublishService scope
        app.library_action(
            LibraryAction {
                add_to_publish_service: Some((service_id, vec![p1.clone(), p2.clone()])),
                set_scope: Some(CatalogScope::PublishService(service_id)),
                ..Default::default()
            },
            &ctx,
        );
        let wait_publish_status = |app: &mut RawrApp| {
            let deadline = Instant::now() + Duration::from_secs(10);
            while app.pending_publish_status_refresh.is_some() && Instant::now() < deadline {
                app.poll(&ctx);
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(app.pending_publish_status_refresh.is_none());
        };
        wait_publish_status(app);

        assert_eq!(app.scope, CatalogScope::PublishService(service_id));
        assert_eq!(app.filmstrip_scope_label(), "Publish: Client Delivery");
        assert_eq!(
            app.library_view_state.active_publish_service_id,
            Some(service_id)
        );
        assert_eq!(app.library_view_state.active_publish_pending_count, 2);
        assert_eq!(
            app.library_view_state.active_publish_statuses.get(&p1),
            Some(&PublishItemStatus::NewToPublish)
        );
        assert_eq!(
            app.library_view_state.active_publish_statuses.get(&p2),
            Some(&PublishItemStatus::NewToPublish)
        );
        assert_eq!(
            app.library_view_state
                .publish_services
                .iter()
                .find(|s| s.id == service_id)
                .map(|s| s.pending_count),
            Some(2)
        );

        // Simulate publishing p1: status transitions NewToPublish -> UpToDate
        let out_p1 = out_dir.join("PUB_01.jpg");
        std::fs::write(&out_p1, b"published jpeg").unwrap();
        let initial_hash = compute_publish_render_hash(&load_sidecar(&p1), &out_dir, "{}");
        app.catalog
            .mark_publish_item_published(
                service_id,
                &p1,
                &initial_hash,
                &rawr_platform::PublishedFile::from_bytes(&out_p1, b"published jpeg"),
                1_750_000_001,
            )
            .unwrap();
        app.refresh_publish_services();
        wait_publish_status(app);

        assert_eq!(
            app.library_view_state.active_publish_statuses.get(&p1),
            Some(&PublishItemStatus::UpToDate)
        );
        assert_eq!(
            app.library_view_state.active_publish_statuses.get(&p2),
            Some(&PublishItemStatus::NewToPublish)
        );
        assert_eq!(app.library_view_state.active_publish_pending_count, 1);
        assert_eq!(
            app.library_view_state
                .publish_services
                .iter()
                .find(|s| s.id == service_id)
                .map(|s| s.pending_count),
            Some(1)
        );

        // Toggling AI enhance on p1 also transitions UpToDate -> ModifiedToRepublish
        let mut ai_doc = load_sidecar(&p1);
        ai_doc.ai_enhance.denoise_enabled = true;
        app.catalog.persist_sidecar(&p1, &ai_doc).unwrap();
        app.refresh_publish_services();
        wait_publish_status(app);
        assert_eq!(
            app.library_view_state.active_publish_statuses.get(&p1),
            Some(&PublishItemStatus::ModifiedToRepublish)
        );

        // Restore AI enhance and verify EditRecipe exposure change also triggers ModifiedToRepublish
        let mut doc = load_sidecar(&p1);
        doc.ai_enhance.denoise_enabled = false;
        doc.active_recipe_mut().exposure = 0.75;
        app.catalog.persist_sidecar(&p1, &doc).unwrap();
        app.refresh_publish_services();
        wait_publish_status(app);

        assert_eq!(
            app.library_view_state.active_publish_statuses.get(&p1),
            Some(&PublishItemStatus::ModifiedToRepublish)
        );
        assert_eq!(app.library_view_state.active_publish_pending_count, 2);
        assert_eq!(
            app.library_view_state
                .publish_services
                .iter()
                .find(|s| s.id == service_id)
                .map(|s| s.pending_count),
            Some(2)
        );

        // Switching out of PublishService scope clears active publish statuses
        app.library_action(
            LibraryAction {
                set_scope: Some(CatalogScope::AllPhotos),
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.library_view_state.active_publish_service_id, None);
        assert_eq!(app.library_view_state.active_publish_pending_count, 0);
        assert!(app.library_view_state.active_publish_statuses.is_empty());
    });
}

#[test]
fn osm_failed_tiles_exponential_backoff_prevents_immediate_retry() {
    test_app("osm_failed_backoff", |app, _folder| {
        let ctx = Context::default();
        let key = (5u8, 10u32, 12u32);

        assert_eq!(
            RawrApp::osm_tile_backoff_duration(1),
            Duration::from_secs(30)
        );
        assert_eq!(
            RawrApp::osm_tile_backoff_duration(2),
            Duration::from_secs(60)
        );
        assert_eq!(
            RawrApp::osm_tile_backoff_duration(3),
            Duration::from_secs(120)
        );
        assert_eq!(
            RawrApp::osm_tile_backoff_duration(4),
            Duration::from_secs(240)
        );
        assert_eq!(
            RawrApp::osm_tile_backoff_duration(5),
            Duration::from_secs(300)
        );
        assert_eq!(
            RawrApp::osm_tile_backoff_duration(10),
            Duration::from_secs(300)
        );

        // Simulate a failed tile response arriving through osm_tx -> poll().
        app.osm_in_flight.insert(key);
        app.osm_tx.send((key.0, key.1, key.2, None)).unwrap();
        app.poll(&ctx);

        assert!(!app.osm_in_flight.contains(&key));
        assert_eq!(app.osm_failed_tiles.get(&key).map(|(_, c)| *c), Some(1));
        assert!(app.is_osm_tile_backed_off(key, Instant::now()));

        // Re-requesting the failed tile immediately must NOT enqueue it into osm_in_flight.
        app.handle_modules_action(
            ModulesAction {
                request_osm_tiles: vec![key],
                ..Default::default()
            },
            &ctx,
        );
        assert!(
            !app.osm_in_flight.contains(&key),
            "failed OSM tile must stay backed off instead of retrying immediately"
        );
    });
}

#[test]
fn geocode_result_only_updates_last_geocode_place_for_selected_photo() {
    test_app("geocode_selected_photo_guard", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("GEO_A.png");
        let p2 = folder.join("GEO_B.png");
        image::RgbImage::from_pixel(24, 24, image::Rgb([90, 100, 110]))
            .save(&p1)
            .unwrap();
        image::RgbImage::from_pixel(24, 24, image::Rgb([110, 100, 90]))
            .save(&p2)
            .unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(p2.clone()), &ctx);
        app.map_state.last_geocode_place = None;

        let (tx, rx) = mpsc::channel();
        tx.send(Ok((
            p1.clone(),
            ReverseGeocodeResult {
                display_name: "Paris, France".to_owned(),
                city: Some("Paris".to_owned()),
                state: None,
                country: Some("France".to_owned()),
            },
        )))
        .unwrap();
        app.pending_geocode = Some(rx);
        app.poll(&ctx);

        assert!(
            app.map_state.last_geocode_place.is_none(),
            "geocode completion for non-selected photo must not overwrite last_geocode_place"
        );
        assert!(
            load_sidecar(&p1)
                .curation
                .keywords
                .iter()
                .any(|k| k == "Paris"),
            "geocode completion must still persist keywords onto the target photo"
        );
    });
}

#[test]
fn batch_export_targets_include_validated_ai_enhancement_cache_paths() {
    test_app("batch_export_ai_parity", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("ENH_01.png");
        let p2 = folder.join("ENH_02.png");
        image::RgbImage::from_pixel(16, 16, image::Rgb([70, 80, 90]))
            .save(&p1)
            .unwrap();
        image::RgbImage::from_pixel(16, 16, image::Rgb([90, 80, 70]))
            .save(&p2)
            .unwrap();

        let cache_name = rawr_ai::cache_filename_for_media(&p2, "denoise");
        let expected_cache_path = app.ai_cache_dir.join(&cache_name);
        let synthetic = generate_synthetic_bayer_raw(16, 16);
        rawr_ai::save_enhanced_image_cache(&expected_cache_path, &synthetic).unwrap();

        let mut sc2 = SidecarDocument::default();
        sc2.ai_enhance.denoise_cache_file = Some(cache_name);
        sc2.ai_enhance.denoise_enabled = true;
        save_sidecar(&p2, &sc2).unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(p1), &ctx);
        app.selected_paths.insert(p2.clone());

        let jobs = app.build_export_jobs(ExportScope::Selected, "ENH_01.png".into());
        let job_p2 = jobs
            .iter()
            .find(|j| j.path.as_deref() == Some(p2.as_path()))
            .expect("ENH_02 present in Selected batch jobs");
        assert_eq!(job_p2.ai_cache_paths, vec![expected_cache_path]);
        assert!(job_p2.preflight_error.is_none());
    });
}

#[test]
fn compose_flattened_psd_and_web_gallery_protect_source_files() {
    test_app("source_overwrite_protections", |_app, folder| {
        // 1. Direct export to exact target path (.jpeg) never touches sibling .jpg alias,
        //    and refuses to overwrite the source file itself.
        let src_jpg = folder.join("shot.jpg");
        let dst_jpeg = folder.join("shot.jpeg");
        std::fs::write(&src_jpg, b"ORIGINAL-JPG-BYTES").unwrap();

        let buf = RenderedImageBuffer {
            width: 4,
            height: 4,
            rgba16_srgb: vec![32_768u16; 4 * 4 * 4],
        };
        let settings = ExportSettings {
            format: ExportFormat::Jpeg,
            output_dir: folder.to_owned(),
            ..Default::default()
        };
        let written =
            export_rendered_image_to_path(&buf, &dst_jpeg, Some(&src_jpg), &settings, None)
                .expect("writing .jpeg must not touch sibling .jpg");
        assert_eq!(written, dst_jpeg);
        assert_eq!(std::fs::read(&src_jpg).unwrap(), b"ORIGINAL-JPG-BYTES");

        let overwrite_err =
            export_rendered_image_to_path(&buf, &src_jpg, Some(&src_jpg), &settings, None);
        assert!(overwrite_err.is_err());
        assert_eq!(std::fs::read(&src_jpg).unwrap(), b"ORIGINAL-JPG-BYTES");

        // 2. Multilayer PSD export refuses to overwrite source file.
        let src_psd = folder.join("master.psd");
        std::fs::write(&src_psd, b"ORIGINAL-PSD").unwrap();
        let layer = PsdLayerInput {
            name: "Base".to_owned(),
            visible: true,
            opacity: 255,
            fill_opacity: 255,
            clipping: false,
            blend_mode_key: *b"norm",
            rgba8: vec![200u8; 4 * 4 * 4],
            mask_r8: None,
            mask_inverted: false,
        };
        let merged = vec![200u8; 4 * 4 * 3];
        let psd_err = write_psd_multilayer_rgba8_checked(
            PsdOutputTarget {
                path: &src_psd,
                source_path: Some(&src_psd),
                policy: rawr_export::OutputOverwritePolicy::NoClobber,
            },
            4,
            4,
            &[layer],
            &merged,
            None,
            None,
        );
        assert!(psd_err.is_err());
        assert_eq!(std::fs::read(&src_psd).unwrap(), b"ORIGINAL-PSD");

        // 3. Web Gallery export refuses to overwrite any protected source photo.
        let gallery_dir = folder.join("gallery");
        let images_dir = gallery_dir.join("images");
        std::fs::create_dir_all(&images_dir).unwrap();
        let protected_in_images = images_dir.join("photo_0001.jpg");
        std::fs::write(&protected_in_images, b"SOURCE-PHOTO").unwrap();
        let wg_photo = WebGalleryPhoto {
            file_name: "shot.jpg".to_owned(),
            title: None,
            caption: None,
            exif_summary: None,
            width: 4,
            height: 4,
            rgba8: vec![180u8; 4 * 4 * 4],
        };
        let wg_err = export_html_web_gallery_checked(
            &WebGalleryOptions::default(),
            &[wg_photo],
            &gallery_dir,
            std::slice::from_ref(&protected_in_images),
        );
        assert!(wg_err.is_err());
        assert_eq!(
            std::fs::read(&protected_in_images).unwrap(),
            b"SOURCE-PHOTO"
        );
    });
}

#[test]
fn publish_service_incremental_duplicate_stems_and_offline_proxy_rejection() {
    test_app("publish_incremental_and_offline", |app, folder| {
        let ctx = Context::default();
        let dir_a = folder.join("a");
        let dir_b = folder.join("b");
        let out_dir = folder.join("pub_out");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        std::fs::create_dir_all(&out_dir).unwrap();

        let p_a = dir_a.join("photo.png");
        let p_b = dir_b.join("photo.png");
        image::RgbImage::from_pixel(16, 16, image::Rgb([220, 40, 40]))
            .save(&p_a)
            .unwrap();
        image::RgbImage::from_pixel(16, 16, image::Rgb([40, 40, 220]))
            .save(&p_b)
            .unwrap();

        app.include_subfolders = true;
        app.open(folder.to_owned(), &ctx);
        for _ in 0..100 {
            app.poll(&ctx);
            if app.pending_fs_rescan.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        let settings = ExportSettings {
            format: ExportFormat::Jpeg,
            output_dir: out_dir.clone(),
            ..Default::default()
        };
        let settings_json = serde_json::to_string(&settings).unwrap();
        let service_id = app
            .catalog
            .create_publish_service("DupTest", &out_dir, &settings_json)
            .unwrap();
        app.catalog
            .add_photos_to_publish_service(service_id, &[p_a.clone(), p_b.clone()])
            .unwrap();

        // Mark p_a as already published to `pub_out/photo.jpg` with sentinel bytes.
        let out_a = out_dir.join("photo.jpg");
        std::fs::write(&out_a, b"PHOTO-A-PUBLISHED-BYTES").unwrap();
        let hash_a = compute_publish_render_hash(&load_sidecar(&p_a), &out_dir, &settings_json);
        app.catalog
            .mark_publish_item_published(
                service_id,
                &p_a,
                &hash_a,
                &rawr_platform::PublishedFile::from_bytes(&out_a, b"PHOTO-A-PUBLISHED-BYTES"),
                1_750_000_000,
            )
            .unwrap();

        // Publish incrementally: only p_b is NewToPublish -> MUST NOT overwrite `pub_out/photo.jpg`!
        app.start_publish_service(service_id, &ctx);
        let deadline = Instant::now() + Duration::from_secs(60);
        while app.pending_publish.is_some() && Instant::now() < deadline {
            app.poll(&ctx);
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(app.pending_publish.is_none());
        assert!(
            app.error.is_none(),
            "incremental publish should succeed without error: {:?}",
            app.error
        );
        assert_eq!(
            std::fs::read(&out_a).unwrap(),
            b"PHOTO-A-PUBLISHED-BYTES",
            "incremental republish of b/photo.png MUST NOT overwrite a/photo.png's published output"
        );
        assert!(
            out_dir.join("photo_2.jpg").is_file(),
            "duplicate-stem sibling b/photo.png must be written to photo_2.jpg"
        );

        // Delete a tracked file and put an unrelated photograph at its path.
        let prior = out_dir.join("photo_2.jpg");
        let tracked = app
            .catalog
            .list_publish_items(service_id)
            .unwrap()
            .into_iter()
            .find(|i| i.photo_path == p_b)
            .unwrap();
        assert_eq!(
            tracked.output_sha256,
            Some(rawr_platform::file_sha256(&prior).unwrap())
        );
        std::fs::remove_file(&prior).unwrap();
        image::RgbImage::from_pixel(16, 16, image::Rgb([0, 210, 90]))
            .save(&prior)
            .unwrap();
        let unrelated = std::fs::read(&prior).unwrap();
        app.start_publish_service(service_id, &ctx);
        let deadline = Instant::now() + Duration::from_secs(60);
        while app.pending_publish.is_some() && Instant::now() < deadline {
            app.poll(&ctx);
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(app.pending_publish.is_none());
        assert!(app.error.is_none(), "{:?}", app.error);
        assert_eq!(std::fs::read(&prior).unwrap(), unrelated);
        let fresh = app
            .catalog
            .list_publish_items(service_id)
            .unwrap()
            .into_iter()
            .find(|i| i.photo_path == p_b)
            .unwrap();
        let new_output = fresh.published_output_path.unwrap();
        assert_ne!(new_output, prior);
        assert_eq!(
            fresh.output_sha256,
            Some(rawr_platform::file_sha256(&new_output).unwrap())
        );

        // Now remove original p_b on disk while leaving a Smart Preview built -> republishing
        // MUST fail explicitly instead of silently publishing a Smart Preview proxy!
        rawr_catalog::build_smart_preview(app.catalog.cache_root(), &p_b, 256).unwrap();
        std::fs::remove_file(&p_b).unwrap();
        let mut sc_b = load_sidecar(&p_b);
        sc_b.active_recipe_mut().exposure = 1.0;
        save_sidecar(&p_b, &sc_b).unwrap();

        app.start_publish_service(service_id, &ctx);
        let deadline = Instant::now() + Duration::from_secs(60);
        while app.pending_publish.is_some() && Instant::now() < deadline {
            app.poll(&ctx);
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(app.pending_publish.is_none());
        assert!(
            app.error
                .as_deref()
                .is_some_and(|e| e.contains("offline") || e.contains("missing")),
            "publishing an offline photo must report an explicit error instead of exporting a Smart Preview proxy: {:?}",
            app.error
        );
    });
}

#[test]
fn export_job_fails_explicitly_when_enabled_ai_cache_is_missing() {
    test_app("export_missing_ai_cache_fails", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("MISSING_AI.png");
        image::RgbImage::from_pixel(16, 16, image::Rgb([100, 110, 120]))
            .save(&p1)
            .unwrap();

        let missing_owned = rawr_ai::cache_filename_for_media_generation(&p1, "denoise");
        let mut sc = SidecarDocument::default();
        sc.ai_enhance.denoise_cache_file = Some(missing_owned);
        sc.ai_enhance.denoise_enabled = true;
        save_sidecar(&p1, &sc).unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(p1.clone()), &ctx);

        let out_dir = folder.join("exp_out");
        std::fs::create_dir_all(&out_dir).unwrap();
        app.export.settings.output_dir = out_dir;

        let jobs = app.build_export_jobs(ExportScope::AllFiltered, "MISSING_AI.png".into());
        assert_eq!(jobs.len(), 1);
        assert!(
            jobs[0]
                .preflight_error
                .as_deref()
                .is_some_and(|e| e.contains("denoise"))
        );
        assert!(jobs[0].ai_cache_paths.is_empty());

        app.export
            .start_export_batch(jobs, Arc::clone(&app.lens_db), ctx.clone());
        let deadline = Instant::now() + Duration::from_secs(60);
        while app.export.is_running() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(!app.export.is_running());
        let statuses = app.export.batch_statuses();
        assert_eq!(statuses.len(), 1);
        assert_eq!(statuses[0].state, ExportBatchState::CompletedWithErrors);
        assert_eq!(statuses[0].succeeded, 0);
        assert!(!statuses[0].errors.is_empty());

        // Active-photo `ExportScope::Current` with `app.decoded` populated must ALSO fail
        // strictly instead of bypassing enabled AI cache loading via viewport `self.decoded`!
        app.decoded = Some(Arc::new(generate_synthetic_bayer_raw(16, 16)));
        let current_jobs = app.build_export_jobs(ExportScope::Current, "MISSING_AI.png".into());
        assert_eq!(current_jobs.len(), 1);
        assert!(
            current_jobs[0].in_memory.is_none(),
            "disk-backed Current photo export must not pass viewport in_memory image"
        );
        app.export
            .start_export_batch(current_jobs, Arc::clone(&app.lens_db), ctx.clone());
        let deadline = Instant::now() + Duration::from_secs(60);
        while app.export.is_running() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        let statuses = app.export.batch_statuses();
        assert_eq!(statuses.len(), 2);
        assert_eq!(statuses[1].state, ExportBatchState::CompletedWithErrors);
        assert_eq!(statuses[1].succeeded, 0);
    });
}

#[test]
fn queued_export_batches_reserve_disjoint_destinations_and_external_edit_rejects_offline() {
    test_app("queued_export_and_offline_ext_edit", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("BATCH_PHOTO.png");
        image::RgbImage::from_pixel(16, 16, image::Rgb([110, 120, 130]))
            .save(&p1)
            .unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(p1.clone()), &ctx);

        let out_dir = folder.join("queued_out");
        std::fs::create_dir_all(&out_dir).unwrap();
        app.export.settings.output_dir = out_dir.clone();
        app.export.settings.format = ExportFormat::Jpeg;

        // Enqueue two batches targeting the same photo/folder back-to-back: active-batch
        // reservation must give them distinct output paths (`BATCH_PHOTO.jpg` and `BATCH_PHOTO_2.jpg`).
        let jobs1 = app.build_export_jobs(ExportScope::Current, "BATCH_PHOTO.png".into());
        let jobs2 = app.build_export_jobs(ExportScope::Current, "BATCH_PHOTO.png".into());
        app.export
            .start_export_batch(jobs1, Arc::clone(&app.lens_db), ctx.clone());
        app.export
            .start_export_batch(jobs2, Arc::clone(&app.lens_db), ctx.clone());
        let deadline = Instant::now() + Duration::from_secs(60);
        while app.export.is_running() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(out_dir.join("BATCH_PHOTO.jpg").is_file());
        assert!(
            out_dir.join("BATCH_PHOTO_2.jpg").is_file(),
            "second queued export batch must not overwrite the first batch's planned destination"
        );

        // External edit on an offline photo with a Smart Preview MUST fail explicitly.
        rawr_catalog::build_smart_preview(app.catalog.cache_root(), &p1, 256).unwrap();
        std::fs::remove_file(&p1).unwrap();
        app.edit_in_external_editor(p1.clone(), &ctx);
        let deadline = Instant::now() + Duration::from_secs(30);
        while app.pending_external_edit.is_some() && Instant::now() < deadline {
            app.poll(&ctx);
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(app.pending_external_edit.is_none());
        assert!(
            app.error
                .as_deref()
                .is_some_and(|e| e.contains("offline") || e.contains("Smart Preview")),
            "external edit must reject offline photo instead of exporting Smart Preview: {:?}",
            app.error
        );
    });
}

#[test]
fn web_gallery_export_fails_explicitly_when_any_photo_cannot_render() {
    test_app("web_gallery_strict_error", |app, folder| {
        let ctx = Context::default();
        let p_good = folder.join("WG_GOOD.png");
        let p_offline = folder.join("WG_OFFLINE.png");
        image::RgbImage::from_pixel(16, 16, image::Rgb([120, 140, 160]))
            .save(&p_good)
            .unwrap();
        image::RgbImage::from_pixel(16, 16, image::Rgb([160, 140, 120]))
            .save(&p_offline)
            .unwrap();

        app.open(folder.to_owned(), &ctx);
        app.selected_paths = [p_good.clone(), p_offline.clone()].into_iter().collect();
        // Generate cached thumbnail, then delete original so any silent fallback would emit thumbnail.
        let _ = app
            .catalog
            .thumbnail_cache()
            .get_or_generate(&p_offline, 256);
        std::fs::remove_file(&p_offline).unwrap();

        let out_dir = folder.join("wg_out");
        app.web_gallery_dialog.output_dir = Some(out_dir.clone());
        app.web_gallery_dialog.open_in_browser = false;
        app.start_web_gallery_export(&ctx);

        let deadline = Instant::now() + Duration::from_secs(60);
        while app.web_gallery_export_rx.is_some() && Instant::now() < deadline {
            app.poll(&ctx);
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(app.web_gallery_export_rx.is_none());
        assert!(
            app.web_gallery_dialog.last_error.is_some(),
            "Web Gallery must fail explicitly rather than omitting offline photo or emitting thumbnail"
        );
        assert!(
            !out_dir.join("index.html").exists(),
            "failed Web Gallery export must not publish a partial gallery"
        );

        // Invalid Publish Service export_settings_json must fail explicitly (never silent default).
        let bad_pub_dir = folder.join("bad_pub_out");
        let bad_svc_id = app
            .catalog
            .create_publish_service("BrokenSettings", &bad_pub_dir, "{invalid json")
            .unwrap();
        app.start_publish_service(bad_svc_id, &ctx);
        assert!(
            app.pending_publish.is_none(),
            "invalid publish service export settings JSON must not start worker with defaults"
        );
        assert!(app.error.is_some());
    });
}

#[test]
fn export_revalidates_secondary_enabled_cache_after_planning() {
    test_app("lower-ai-export", |app, folder| {
        let ctx = Context::default();
        let path = folder.join("A.png");
        image::RgbImage::new(16, 16).save(&path).unwrap();
        app.open(folder.to_owned(), &ctx);
        app.select(Some(path.clone()), &ctx);
        let img = generate_synthetic_bayer_raw(16, 16);
        let sr = app.save_ai_layer_cache("super_res", &img).unwrap();
        let denoise = app.save_ai_layer_cache("denoise", &img).unwrap();
        let secondary = app.ai_cache_dir.join(&denoise);
        app.sidecar.ai_enhance.super_res_enabled = true;
        app.sidecar.ai_enhance.super_res_cache_file = Some(sr);
        app.sidecar.ai_enhance.denoise_enabled = true;
        app.sidecar.ai_enhance.denoise_cache_file = Some(denoise);
        app.try_persist().unwrap();
        let jobs = app.build_export_jobs(ExportScope::Current, "A.png".into());
        assert_eq!(jobs[0].ai_cache_paths.len(), 2);
        let paths = &jobs[0].ai_cache_paths;
        assert!(
            crate::export_dialog::load_enabled_ai_caches(paths)
                .unwrap()
                .is_some()
        );
        std::fs::write(&secondary, b"broken").unwrap();
        assert!(crate::export_dialog::load_enabled_ai_caches(paths).is_err());
        std::fs::remove_file(&secondary).unwrap();
        assert!(crate::export_dialog::load_enabled_ai_caches(paths).is_err());
        assert!(
            RawrApp::validated_ai_cache_paths_for_sidecar(
                &app.sidecar,
                Some(&path),
                &app.ai_cache_dir
            )
            .is_err()
        );
    });
}
