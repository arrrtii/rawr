use super::map_canvas::MAX_OSM_TILE_REQUESTS_PER_FRAME;
use super::*;
use crate::library_view::ThumbnailTextureStore;
use crate::theme;
use egui::{Color32, Key, Pos2, Rect, vec2};
use rawr_ai::FaceModelId;
use rawr_catalog::{CatalogEntry, PersonRecord, ThumbnailCache};
use rawr_core::{ColorLabel, PickFlag};
use std::path::{Path, PathBuf};

fn make_entry(path: PathBuf, lat: Option<f64>, lon: Option<f64>, is_video: bool) -> CatalogEntry {
    let folder = path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("/shoot"));
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "IMG_0001.JPG".to_owned());
    CatalogEntry {
        path,
        folder,
        file_name,
        file_size: 18_400_000,
        mtime_unix: 1_720_000_000,
        rating: 4,
        flag: PickFlag::Picked,
        color_label: ColorLabel::None,
        is_edited: true,
        camera_model: Some("Sony A7 IV".to_owned()),
        lens: Some("FE 35mm F1.4 GM".to_owned()),
        iso: Some(200),
        aperture: Some(2.0),
        focal_mm: Some(35.0),
        shutter: Some("1/500s".to_owned()),
        capture_date: Some("2026-05-01".to_owned()),
        keywords: vec!["travel".to_owned()],
        title: Some("Golden Hour".to_owned()),
        caption: Some("Evening street light".to_owned()),
        creator: None,
        copyright: None,
        in_quick_collection: false,
        stack_id: None,
        stack_rank: 0,
        stack_count: 1,
        gps_lat: lat,
        gps_lon: lon,
        capture_timestamp_unix: Some(1_720_000_000),
        is_video,
        has_smart_preview: false,
    }
}

#[test]
fn all_specialized_modules_render_cleanly_headless() {
    let ctx = egui::Context::default();
    let temp_cache =
        std::env::temp_dir().join(format!("rawr_modview_test_cache_{}", std::process::id()));
    let cache = ThumbnailCache::new(&temp_cache);
    let mut thumbs = ThumbnailTextureStore::new();

    let entries = vec![
        make_entry(
            PathBuf::from("/shoot/IMG_0001.ARW"),
            Some(35.6762),
            Some(139.6503),
            false,
        ),
        make_entry(
            PathBuf::from("/shoot/IMG_0002.ARW"),
            Some(48.8566),
            Some(2.3522),
            false,
        ),
        make_entry(
            PathBuf::from("/shoot/IMG_0003.ARW"),
            Some(35.6800),
            Some(139.6520),
            false,
        ),
        make_entry(PathBuf::from("/shoot/CLIP_0004.MP4"), None, None, true),
    ];
    let people = vec![
        PersonRecord {
            id: 1,
            name: "Alice Lin".to_owned(),
            photo_count: 12,
        },
        PersonRecord {
            id: 2,
            name: "Kenji Sato".to_owned(),
            photo_count: 5,
        },
    ];

    let raw_input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1440.0, 900.0))),
        time: Some(1.25),
        ..Default::default()
    };

    // 1. People Module
    let mut people_state = PeopleViewState {
        clusters: vec![FaceClusterPreview {
            photos: vec![
                (entries[0].path.clone(), [0.25, 0.15, 0.55, 0.55]),
                (entries[1].path.clone(), [0.30, 0.20, 0.60, 0.60]),
            ],
            name_input: "New Friend".to_owned(),
        }],
        scanning: false,
        renaming_person: None,
        ..Default::default()
    };
    assert_eq!(people_state.face_engine_label, "Built-in Heuristic");
    let mut out = ctx.run_ui(raw_input.clone(), |ui| {
        let _ = render_people_view(
            ui,
            &mut people_state,
            &people,
            &entries,
            &mut thumbs,
            &cache,
        );
    });
    out.textures_delta.clear();

    // Also test People Module when both ONNX face models are installed
    people_state.yunet_installed = true;
    people_state.sface_installed = true;
    people_state.face_download_status = Some("Downloading SFace (50%)...".to_owned());
    let mut out = ctx.run_ui(raw_input.clone(), |ui| {
        let _ = render_people_view(
            ui,
            &mut people_state,
            &people,
            &entries,
            &mut thumbs,
            &cache,
        );
    });
    out.textures_delta.clear();

    // 2. Map Module (live OSM tiles enabled by default + tile request cap + reverse geocode UI)
    let mut map_state = MapViewState::default();
    assert!(map_state.use_live_osm_tiles);
    let mut map_action = ModulesAction::default();
    let mut out = ctx.run_ui(raw_input.clone(), |ui| {
        map_action = render_map_view(
            ui,
            &mut map_state,
            &entries,
            Some(entries[0].path.as_path()),
            &mut thumbs,
            &cache,
        );
    });
    out.textures_delta.clear();
    assert_eq!(map_state.lat_input, "35.676200");
    assert_eq!(map_state.lon_input, "139.650300");
    assert!(
        !map_action.request_osm_tiles.is_empty(),
        "Map with live OSM tiles enabled should request missing visible tiles"
    );
    assert!(
        map_action.request_osm_tiles.len() <= MAX_OSM_TILE_REQUESTS_PER_FRAME,
        "OSM tile requests per frame must be capped at {MAX_OSM_TILE_REQUESTS_PER_FRAME}"
    );

    // Second frame with a cached OSM tile texture + reverse geocode place name rendered
    let first_tile = map_action.request_osm_tiles[0];
    let tile_tex = ctx.load_texture(
        "test_osm_tile",
        egui::ColorImage::filled([4, 4], Color32::from_rgb(40, 56, 72)),
        egui::TextureOptions::LINEAR,
    );
    map_state.osm_tile_textures.insert(first_tile, tile_tex);
    map_state.last_geocode_place = Some("Tokyo, Japan".to_owned());
    let mut map_action_2 = ModulesAction::default();
    let mut out = ctx.run_ui(raw_input.clone(), |ui| {
        map_action_2 = render_map_view(
            ui,
            &mut map_state,
            &entries,
            Some(entries[0].path.as_path()),
            &mut thumbs,
            &cache,
        );
    });
    out.textures_delta.clear();
    assert!(
        !map_action_2.request_osm_tiles.contains(&first_tile),
        "Cached OSM tile should not be re-requested"
    );

    // 3. Print Module (Custom paper size, Crop to Fill, Identity Plate, Templates, Printer ICC)
    let mut print_state = PrintViewState {
        paper: PaperSize::Custom,
        custom_w_in: 12.0,
        custom_h_in: 18.0,
        crop_to_fill: true,
        title_text: "Tokyo Contact Sheet".to_owned(),
        identity_plate: "Studio Rawr Photography".to_owned(),
        printer_icc_path: Some(PathBuf::from("/profiles/Epson_P900_Baryta.icc")),
        ..Default::default()
    };
    let saved_tpl = PrintTemplate::from_state("Gallery 12x18".to_owned(), &print_state);
    print_state.saved_templates.push(saved_tpl);
    let mut out = ctx.run_ui(raw_input.clone(), |ui| {
        let _ = render_print_view(
            ui,
            &mut print_state,
            &entries,
            Some(entries[0].path.as_path()),
            &mut thumbs,
            &cache,
        );
    });
    out.textures_delta.clear();

    // 4. Book Module (Cover title + subtitle + interior caption + page reorder)
    let mut book_state = BookViewState {
        title: "Kyoto Light".to_owned(),
        subtitle: "Autumn Monograph 2026".to_owned(),
        ..Default::default()
    };
    let mut out = ctx.run_ui(raw_input.clone(), |ui| {
        let _ = render_book_view(ui, &mut book_state, &entries, &mut thumbs, &cache);
    });
    out.textures_delta.clear();
    assert!(book_state.pages.len() >= 2);
    // Switch to page 1 with a custom caption and verify headless render + reorder swap
    book_state.active_page = 1;
    book_state.pages[1].caption = "Evening Alleyway".to_owned();
    let mut out = ctx.run_ui(raw_input.clone(), |ui| {
        let _ = render_book_view(ui, &mut book_state, &entries, &mut thumbs, &cache);
    });
    out.textures_delta.clear();
    let before_first = book_state.pages[0].layout;
    let before_second = book_state.pages[1].layout;
    book_state.pages.swap(0, 1);
    assert_eq!(book_state.pages[0].layout, before_second);
    assert_eq!(book_state.pages[1].layout, before_first);

    // 5. Slideshow Module
    let mut slideshow_state = SlideshowState::default();
    let mut out = ctx.run_ui(raw_input.clone(), |ui| {
        let _ = render_slideshow_view(ui, &mut slideshow_state, &entries, &mut thumbs, &cache);
    });
    out.textures_delta.clear();

    // 6. Video Player Panel + USB Tether HUD Bar (tested at compact 1024px width)
    let mut tether_state = TetherSessionState {
        active: true,
        session_name: "Studio Portrait".to_owned(),
        capture_dir: PathBuf::from("/shoot/tether"),
        trigger_command: "gphoto2 --capture-image-and-download".to_owned(),
        auto_develop: true,
        shot_count: 14,
        connected_camera: Some(rawr_platform::ConnectedCamera {
            model: "Canon EOS R5".to_owned(),
            port: "usb:001,004".to_owned(),
            backend: "gphoto2".to_owned(),
        }),
        camera_settings: rawr_platform::CameraSettings {
            iso: Some("400".to_owned()),
            shutter_speed: Some("1/250".to_owned()),
            aperture: Some("2.8".to_owned()),
            battery: Some("85%".to_owned()),
        },
        camera_choices: rawr_platform::CameraConfigChoices::default(),
        live_view_active: false,
        tether_status: Some(
            "Ready - downloaded IMG_0042.CR3 with preset Cinematic Warm".to_owned(),
        ),
        apply_preset_on_capture: Some("Cinematic Warm".to_owned()),
        available_preset_names: vec!["Cinematic Warm".to_owned(), "Neutral Studio".to_owned()],
    };
    let video_frame_tex = ctx.load_texture(
        "test_video_frame",
        egui::ColorImage::filled([16, 9], Color32::from_rgb(48, 64, 96)),
        egui::TextureOptions::LINEAR,
    );
    let mut video_state = VideoPlayerState {
        loaded_path: Some(entries[3].path.clone()),
        probe: Some(rawr_platform::VideoProbeInfo {
            duration_sec: 42.5,
            width: 3840,
            height: 2160,
            fps: 23.976,
            codec: "hevc".to_owned(),
        }),
        current_time_sec: 8.5,
        frame_texture: Some(video_frame_tex),
        status_message: Some("Frame decoded at 8.5s".to_owned()),
        ..Default::default()
    };
    assert!(video_state.apply_develop_grade_on_export);

    let compact_input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1024.0, 768.0))),
        time: Some(1.5),
        ..Default::default()
    };
    let mut out = ctx.run_ui(compact_input, |ui| {
        let _ = render_tether_bar(ui, &mut tether_state);
        egui::CentralPanel::default().show(ui, |ui| {
            let _ = render_video_panel(ui, &entries[3], Some(2.5), Some(18.0), &mut video_state);
        });
    });
    out.textures_delta.clear();

    let _ = std::fs::remove_dir_all(&temp_cache);
}

#[test]
fn print_and_book_pdf_exports_write_valid_pdf_1_4_files() {
    let root = std::env::temp_dir().join(format!("rawr_mod_pdf_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    let p1 = root.join("photo_01.jpg");
    let p2 = root.join("photo_02.jpg");
    let p3 = root.join("photo_03.jpg");
    image::RgbImage::from_pixel(120, 80, image::Rgb([200, 90, 60]))
        .save(&p1)
        .unwrap();
    image::RgbImage::from_pixel(90, 120, image::Rgb([50, 140, 210]))
        .save(&p2)
        .unwrap();
    image::RgbImage::from_pixel(100, 100, image::Rgb([70, 180, 95]))
        .save(&p3)
        .unwrap();

    let entries = vec![
        make_entry(p1.clone(), None, None, false),
        make_entry(p2.clone(), None, None, false),
        make_entry(p3.clone(), None, None, false),
    ];

    // Print PDF (2x2 contact sheet -> 1 page)
    let print_state = PrintViewState {
        layout: PrintLayout::Contact2x2,
        paper: PaperSize::Letter,
        landscape: true,
        dpi: 150,
        margin_inches: 0.4,
        border: PrintBorder::WhiteMat,
        title_text: "Test Print Sheet".to_owned(),
        show_filenames: true,
        ..Default::default()
    };
    let print_pdf_path = root.join("contact_sheet.pdf");
    let print_pages = compose_print_pages_pdf(&print_state, &entries, &print_pdf_path).unwrap();
    assert_eq!(print_pages, 1);
    let print_bytes = std::fs::read(&print_pdf_path).unwrap();
    assert!(print_bytes.starts_with(b"%PDF-1.4\n"));
    assert!(print_bytes.ends_with(b"%%EOF\n"));
    assert!(String::from_utf8_lossy(&print_bytes).contains("/Count 1"));

    // Book PDF (Cover + interior page -> 2 pages)
    let mut book_state = BookViewState {
        title: "Test Monograph".to_owned(),
        paper_theme: BookPaperTheme::WarmCream,
        ..Default::default()
    };
    book_state.populate_from_entries_if_empty(&entries);
    assert_eq!(book_state.pages.len(), 2);

    let book_pdf_path = root.join("monograph.pdf");
    let book_pages = export_book_to_pdf(&book_state, &book_pdf_path).unwrap();
    assert_eq!(book_pages, 2);
    let book_bytes = std::fs::read(&book_pdf_path).unwrap();
    assert!(book_bytes.starts_with(b"%PDF-1.4\n"));
    assert!(book_bytes.ends_with(b"%%EOF\n"));
    assert!(String::from_utf8_lossy(&book_bytes).contains("/Count 2"));

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn print_custom_size_crop_to_fill_and_templates_roundtrip() {
    let root = std::env::temp_dir().join(format!("rawr_mod_print_pro_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    let photo = root.join("wide.jpg");
    image::RgbImage::from_pixel(240, 80, image::Rgb([190, 75, 45]))
        .save(&photo)
        .unwrap();
    let entries = vec![make_entry(photo, None, None, false)];

    let mut state = PrintViewState {
        layout: PrintLayout::SingleImage,
        paper: PaperSize::Custom,
        custom_w_in: 10.0,
        custom_h_in: 14.0,
        landscape: true,
        dpi: 150,
        margin_inches: 0.25,
        border: PrintBorder::Hairline,
        crop_to_fill: true,
        show_filenames: false,
        identity_plate: "Studio Proof".to_owned(),
        ..Default::default()
    };
    assert_eq!(state.effective_paper_inches(), (14.0, 10.0));
    state.landscape = false;
    assert_eq!(state.effective_paper_inches(), (10.0, 14.0));

    // Template capture & apply roundtrip
    let tpl = PrintTemplate::from_state("Fine Art 10x14".to_owned(), &state);
    let mut restored = PrintViewState::default();
    tpl.apply_to(&mut restored);
    assert_eq!(restored.layout, PrintLayout::SingleImage);
    assert_eq!(restored.paper, PaperSize::Custom);
    assert_eq!(restored.custom_w_in, 10.0);
    assert_eq!(restored.custom_h_in, 14.0);
    assert!(!restored.landscape);
    assert_eq!(restored.dpi, 150);
    assert!(restored.crop_to_fill);
    assert!(!restored.show_filenames);
    assert_eq!(restored.identity_plate, "Studio Proof");

    // Composing with Custom paper size + crop_to_fill fills the cell completely
    let (w, h, rgba) = compose_print_sheet_rgba(&restored, &entries).unwrap();
    assert_eq!(w, 1500);
    assert_eq!(h, 2100);
    assert_eq!(rgba.len(), (w as usize) * (h as usize) * 4);
    // Center pixel should be the reddish photo color (not white paper background)
    let center_idx = (((h / 2) * w + (w / 2)) * 4) as usize;
    assert!(rgba[center_idx] > 150 && rgba[center_idx + 2] < 90);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn modules_action_merge_covers_face_models_osm_print_video_and_tether_fields() {
    let mut base = ModulesAction::default();
    let other = ModulesAction {
        download_face_model: Some(FaceModelId::YuNetDetector),
        delete_face_model: Some(FaceModelId::SFaceRecognizer),
        request_osm_tiles: vec![(3, 4, 2), (3, 5, 2)],
        reverse_geocode_photo: Some((PathBuf::from("/shoot/IMG_1.ARW"), 35.6762, 139.6503)),
        print_via_os_dialog: true,
        print_direct_to_printer: true,
        pick_print_icc: true,
        clear_print_icc: true,
        save_print_templates: true,
        export_slideshow_mp4: true,
        seek_video_time: Some((PathBuf::from("/shoot/CLIP.MP4"), 12.5)),
        capture_video_still: Some((PathBuf::from("/shoot/CLIP.MP4"), 12.5)),
        export_graded_video: Some(PathBuf::from("/shoot/CLIP.MP4")),
        detect_tether_camera: true,
        refresh_tether_settings: true,
        tether_capture_usb: true,
        set_tether_config: Some(("iso".to_owned(), "800".to_owned())),
        toggle_tether_live_view: Some(true),
        ..Default::default()
    };
    base.merge(other);
    assert_eq!(base.download_face_model, Some(FaceModelId::YuNetDetector));
    assert_eq!(base.delete_face_model, Some(FaceModelId::SFaceRecognizer));
    assert_eq!(base.request_osm_tiles, vec![(3, 4, 2), (3, 5, 2)]);
    assert_eq!(
        base.reverse_geocode_photo,
        Some((PathBuf::from("/shoot/IMG_1.ARW"), 35.6762, 139.6503))
    );
    assert!(base.print_via_os_dialog);
    assert!(base.print_direct_to_printer);
    assert!(base.pick_print_icc);
    assert!(base.clear_print_icc);
    assert!(base.save_print_templates);
    assert!(base.export_slideshow_mp4);
    assert_eq!(
        base.seek_video_time,
        Some((PathBuf::from("/shoot/CLIP.MP4"), 12.5))
    );
    assert_eq!(
        base.capture_video_still,
        Some((PathBuf::from("/shoot/CLIP.MP4"), 12.5))
    );
    assert_eq!(
        base.export_graded_video,
        Some(PathBuf::from("/shoot/CLIP.MP4"))
    );
    assert!(base.detect_tether_camera);
    assert!(base.refresh_tether_settings);
    assert!(base.tether_capture_usb);
    assert_eq!(
        base.set_tether_config,
        Some(("iso".to_owned(), "800".to_owned()))
    );
    assert_eq!(base.toggle_tether_live_view, Some(true));
}

#[test]
fn print_and_book_custom_loader_hooks_composite_developed_pixels() {
    let root =
        std::env::temp_dir().join(format!("rawr_mod_loader_hook_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    // Use virtual (non-existent) photo paths to prove the custom loader callback is invoked
    // rather than reading files from disk.
    let p1 = root.join("virtual_developed_01.arw");
    let p2 = root.join("virtual_developed_02.arw");
    let entries = vec![
        make_entry(p1.clone(), None, None, false),
        make_entry(p2.clone(), None, None, false),
    ];

    // 1. compose_print_sheet_rgba_with_loader
    let print_state = PrintViewState {
        layout: PrintLayout::SingleImage,
        paper: PaperSize::Custom,
        custom_w_in: 4.0,
        custom_h_in: 4.0,
        landscape: false,
        dpi: 100,
        margin_inches: 0.25,
        border: PrintBorder::None,
        crop_to_fill: true,
        ..Default::default()
    };
    let mut print_calls: Vec<(PathBuf, u32)> = Vec::new();
    let (w, h, rgba) =
        compose_print_sheet_rgba_with_loader(&print_state, &entries[..1], &mut |path, max_edge| {
            print_calls.push((path.to_path_buf(), max_edge));
            let mut px = Vec::with_capacity(64 * 64 * 4);
            for _ in 0..(64 * 64) {
                px.extend_from_slice(&[24, 210, 175, 255]);
            }
            Ok((64, 64, px))
        })
        .unwrap();
    assert_eq!(print_calls.len(), 1);
    assert_eq!(print_calls[0].0, p1);
    assert!(print_calls[0].1 >= 64);
    assert_eq!((w, h), (400, 400));
    let center_idx = (((h / 2) * w + (w / 2)) * 4) as usize;
    assert!(rgba[center_idx] < 60);
    assert!(rgba[center_idx + 1] > 180);
    assert!(rgba[center_idx + 2] > 140);

    // 2. compose_print_pages_pdf_with_loader + export_print_sheet_tiff_with_loader
    let print_pdf_path = root.join("developed_print.pdf");
    let mut pdf_loader_calls = 0usize;
    let pdf_pages = compose_print_pages_pdf_with_loader(
        &print_state,
        &entries[..1],
        &print_pdf_path,
        &mut |_path, _max_edge| {
            pdf_loader_calls += 1;
            let mut px = Vec::with_capacity(32 * 32 * 4);
            for _ in 0..(32 * 32) {
                px.extend_from_slice(&[200, 60, 180, 255]);
            }
            Ok((32, 32, px))
        },
    )
    .unwrap();
    assert_eq!(pdf_pages, 1);
    assert_eq!(pdf_loader_calls, 1);
    let pdf_bytes = std::fs::read(&print_pdf_path).unwrap();
    assert!(pdf_bytes.starts_with(b"%PDF-1.4\n"));
    assert!(pdf_bytes.ends_with(b"%%EOF\n"));

    let tiff_path = root.join("developed_print.tif");
    let mut tiff_loader_calls = 0usize;
    export_print_sheet_tiff_with_loader(
        &print_state,
        &entries[..1],
        &tiff_path,
        &mut |_path, _max_edge| {
            tiff_loader_calls += 1;
            let mut px = Vec::with_capacity(32 * 32 * 4);
            for _ in 0..(32 * 32) {
                px.extend_from_slice(&[90, 150, 230, 255]);
            }
            Ok((32, 32, px))
        },
    )
    .unwrap();
    assert_eq!(tiff_loader_calls, 1);
    assert!(tiff_path.is_file());

    // 3. export_book_to_pdf_with_loader
    let mut book_state = BookViewState {
        title: "Developed Monograph".to_owned(),
        paper_theme: BookPaperTheme::White,
        ..Default::default()
    };
    book_state.populate_from_entries_if_empty(&entries);
    assert_eq!(book_state.pages.len(), 2);

    let book_pdf_path = root.join("developed_book.pdf");
    let mut book_calls: Vec<PathBuf> = Vec::new();
    let book_pages =
        export_book_to_pdf_with_loader(&book_state, &book_pdf_path, &mut |path, _max_edge| {
            book_calls.push(path.to_path_buf());
            let mut px = Vec::with_capacity(48 * 48 * 4);
            for _ in 0..(48 * 48) {
                px.extend_from_slice(&[240, 140, 40, 255]);
            }
            Ok((48, 48, px))
        })
        .unwrap();
    assert_eq!(book_pages, 2);
    assert!(book_calls.contains(&p1));
    assert!(book_calls.contains(&p2));
    let book_bytes = std::fs::read(&book_pdf_path).unwrap();
    assert!(book_bytes.starts_with(b"%PDF-1.4\n"));
    assert!(book_bytes.ends_with(b"%%EOF\n"));
    assert!(String::from_utf8_lossy(&book_bytes).contains("/Count 2"));

    // 4. Loader failure MUST fail both Print and Book exports explicitly (no gray/empty placeholders).
    let fail_print_pdf = root.join("fail_print.pdf");
    assert!(
        compose_print_pages_pdf_with_loader(
            &print_state,
            &entries[..1],
            &fail_print_pdf,
            &mut |_path, _max_edge| Err("offline photo".to_owned()),
        )
        .is_err()
    );
    assert!(!fail_print_pdf.exists());

    let fail_book_pdf = root.join("fail_book.pdf");
    assert!(
        export_book_to_pdf_with_loader(&book_state, &fail_book_pdf, &mut |_path, _max_edge| Err(
            "offline photo".to_owned()
        ),)
        .is_err()
    );
    assert!(!fail_book_pdf.exists());

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn tether_remote_controls_and_slideshow_export_render_cleanly_at_1024x700() {
    let ctx = egui::Context::default();
    let temp_cache =
        std::env::temp_dir().join(format!("rawr_modview_1024_test_{}", std::process::id()));
    let cache = ThumbnailCache::new(&temp_cache);
    let mut thumbs = ThumbnailTextureStore::new();

    let entries = vec![
        make_entry(PathBuf::from("/shoot/IMG_001.ARW"), None, None, false),
        make_entry(PathBuf::from("/shoot/IMG_002.ARW"), None, None, false),
    ];

    let input_1024x700 = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1024.0, 700.0))),
        time: Some(2.0),
        ..Default::default()
    };

    // Slideshow with Export MP4... idle and exporting_mp4 = true
    let mut slideshow_state = SlideshowState::default();
    assert!(!slideshow_state.exporting_mp4);
    let mut out = ctx.run_ui(input_1024x700.clone(), |ui| {
        let _ = render_slideshow_view(ui, &mut slideshow_state, &entries, &mut thumbs, &cache);
    });
    out.textures_delta.clear();

    slideshow_state.exporting_mp4 = true;
    let mut out = ctx.run_ui(input_1024x700.clone(), |ui| {
        let _ = render_slideshow_view(ui, &mut slideshow_state, &entries, &mut thumbs, &cache);
    });
    out.textures_delta.clear();

    // Tether bar with populated ISO / Shutter / Aperture choices + Live View active
    let mut tether_state = TetherSessionState {
        active: true,
        session_name: "Commercial Shoot".to_owned(),
        capture_dir: PathBuf::from("/shoot/tether_live"),
        trigger_command: String::new(),
        auto_develop: true,
        shot_count: 27,
        connected_camera: Some(rawr_platform::ConnectedCamera {
            model: "Sony ILCE-7RM5".to_owned(),
            port: "usb:002,005".to_owned(),
            backend: "gphoto2".to_owned(),
        }),
        camera_settings: rawr_platform::CameraSettings {
            iso: Some("400".to_owned()),
            shutter_speed: Some("1/250".to_owned()),
            aperture: Some("2.8".to_owned()),
            battery: Some("92%".to_owned()),
        },
        camera_choices: rawr_platform::CameraConfigChoices {
            iso: vec![
                "100".to_owned(),
                "200".to_owned(),
                "400".to_owned(),
                "800".to_owned(),
            ],
            shutter: vec![
                "1/125".to_owned(),
                "1/250".to_owned(),
                "1/500".to_owned(),
                "1/1000".to_owned(),
            ],
            aperture: vec![
                "1.4".to_owned(),
                "2.0".to_owned(),
                "2.8".to_owned(),
                "4.0".to_owned(),
            ],
        },
        live_view_active: true,
        tether_status: Some("EVF Live View streaming at 15 fps".to_owned()),
        apply_preset_on_capture: Some("Studio Neutral".to_owned()),
        available_preset_names: vec!["Studio Neutral".to_owned(), "Warm Film".to_owned()],
    };
    let mut out = ctx.run_ui(input_1024x700, |ui| {
        let _ = render_tether_bar(ui, &mut tether_state);
        egui::CentralPanel::default().show(ui, |_ui| {});
    });
    out.textures_delta.clear();

    let _ = std::fs::remove_dir_all(&temp_cache);
}

#[test]
fn slideshow_modal_open_suppresses_hotkeys_and_map_clusters_many_pins() {
    let ctx = egui::Context::default();
    theme::apply_darkroom_theme(&ctx);

    let temp_cache =
        std::env::temp_dir().join(format!("rawr_modules_wave2a_test_{}", std::process::id()));
    let cache = ThumbnailCache::new(&temp_cache);
    let mut thumbs = ThumbnailTextureStore::new();

    // 1. Slideshow modal_open suppresses Escape, Space, ArrowRight
    let entries = vec![
        make_entry(
            PathBuf::from("/shoot/IMG_001.ARW"),
            Some(37.77),
            Some(-122.42),
            false,
        ),
        make_entry(
            PathBuf::from("/shoot/IMG_002.ARW"),
            Some(37.78),
            Some(-122.41),
            false,
        ),
    ];
    let mut slide = SlideshowState {
        playing: false,
        modal_open: true,
        ..Default::default()
    };
    let key_event = |key: Key| egui::Event::Key {
        key,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    };
    let input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1024.0, 700.0))),
        time: Some(1.0),
        events: vec![
            key_event(Key::Escape),
            key_event(Key::Space),
            key_event(Key::ArrowRight),
        ],
        ..Default::default()
    };
    let mut act = ModulesAction::default();
    let mut out = ctx.run_ui(input.clone(), |ui| {
        act = render_slideshow_view(ui, &mut slide, &entries, &mut thumbs, &cache);
    });
    out.textures_delta.clear();
    assert!(!act.exit_slideshow, "modal_open must suppress Escape");
    assert!(!slide.playing, "modal_open must suppress Space");
    assert_eq!(
        slide.current_index, 0,
        "modal_open must suppress ArrowRight"
    );

    // Clearing modal_open restores Slideshow hotkeys.
    slide.modal_open = false;
    let mut out = ctx.run_ui(input, |ui| {
        act = render_slideshow_view(ui, &mut slide, &entries, &mut thumbs, &cache);
    });
    out.textures_delta.clear();
    assert!(act.exit_slideshow);
    assert!(slide.playing);
    assert_eq!(slide.current_index, 1);

    // 2. Map view handles 2,000 geotagged entries cleanly via O(N) grid clustering & virtualized sidebar.
    let many_entries: Vec<CatalogEntry> = (0..2000)
        .map(|i| {
            let lat = -60.0 + ((i % 120) as f64);
            let lon = -150.0 + ((i / 120) as f64) * 15.0 + ((i % 5) as f64) * 0.05;
            make_entry(
                PathBuf::from(format!("/shoot/GEO_{i:04}.ARW")),
                Some(lat),
                Some(lon),
                false,
            )
        })
        .collect();
    let mut map_state = MapViewState::default();
    let map_input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 760.0))),
        ..Default::default()
    };
    let mut map_act = ModulesAction::default();
    let mut out = ctx.run_ui(map_input, |ui| {
        map_act = render_map_view(ui, &mut map_state, &many_entries, None, &mut thumbs, &cache);
    });
    out.textures_delta.clear();
    assert!(!map_act.request_osm_tiles.is_empty());

    let _ = std::fs::remove_dir_all(&temp_cache);
}
