use super::compare_survey::survey_grid_dims;
use super::metadata_panel::append_keywords;
use super::thumbs::MAX_IN_FLIGHT_THUMBS;
use super::{
    LibraryAction, LibrarySidebarState, LibraryViewState, MetadataPanelState, PainterMode,
    QuickDevelopOp, ThumbnailTextureStore, render_dam_filter_bar, render_dam_grid,
    render_filmstrip_bar, render_filmstrip_bar_with_filter, render_library_right_panel,
    render_studio_sidebar, render_survey_view,
};
use crate::theme;
use egui::{Color32, CornerRadius, Pos2, Rect, Stroke, Vec2};
use rawr_catalog::{
    Album, CatalogEntry, CatalogFilter, CatalogScope, ExifFacets, PersonRecord, PublishItemStatus,
    PublishServiceRecord, SmartCollection, ThumbnailCache, ThumbnailRgba,
};
use rawr_core::{ColorLabel, PickFlag};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::Ordering;

#[test]
fn library_action_merge_covers_all_dam_fields() {
    let p1 = PathBuf::from("a.arw");
    let p2 = PathBuf::from("b.arw");

    let mut base = LibraryAction::default();
    let other = LibraryAction {
        open_quick_start: true,
        open_folder_dialog: true,
        navigate_folder: Some(PathBuf::from("dir")),
        select_photo: Some(p1.clone()),
        open_in_develop: Some(p1.clone()),
        set_compare_secondary: Some(p2.clone()),
        filter_changed: true,
        quick_rate: Some((p1.clone(), 4)),
        quick_flag: Some((p1.clone(), PickFlag::Picked)),
        trash_photo: Some(p2.clone()),
        batch_export_filtered: true,
        open_import_dialog: true,
        set_scope: Some(CatalogScope::AllPhotos),
        toggle_include_subfolders: Some(true),
        create_album: Some("Best Of".to_owned()),
        rename_album: Some((1, "Favorites".to_owned())),
        delete_album: Some(2),
        add_to_album: Some((3, vec![p1.clone()])),
        remove_from_album: Some((3, vec![p2.clone()])),
        open_new_smart_collection: true,
        open_edit_smart_collection: Some(4),
        delete_smart_collection: Some(5),
        click_photo: Some((p1.clone(), true, false)),
        select_all_visible: true,
        clear_multi_selection: true,
        bulk_rate: Some(5),
        bulk_flag: Some(PickFlag::Rejected),
        bulk_color_label: Some(ColorLabel::Purple),
        bulk_trash: true,
        batch_export_selected: true,
        open_batch_rename: true,
        open_copy_settings: true,
        open_paste_settings: true,
        open_sync_selected: true,
        open_survey_mode: true,
        remove_from_survey: Some(p2.clone()),
        stack_selected: true,
        unstack_paths: Some(vec![p1.clone(), p2.clone()]),
        promote_stack_top: Some(p2.clone()),
        toggle_stack_expand: Some(9),
        update_metadata: Some((
            p1.clone(),
            Some("Sunset".to_owned()),
            Some("Coastline".to_owned()),
            vec!["landscape".to_owned()],
        )),
        toggle_metadata_panel: true,
        quick_develop: Some(QuickDevelopOp::AutoTone),
        toggle_auto_advance: true,
        create_subfolder: Some("Selects".to_owned()),
        rename_subfolder: Some((PathBuf::from("day1"), "Day_01".to_owned())),
        move_photos_to_folder: Some(vec![p1.clone()]),
        sync_active_folder: true,
        open_auto_stack_dialog: true,
        build_smart_previews: Some(vec![p1.clone(), p2.clone()]),
        edit_in_external: Some(p1.clone()),
        run_ai_focus_cull: true,
        run_duplicate_finder: true,
        open_tether_setup: true,
        toggle_secondary_window: true,
        set_reference_photo: Some(p2.clone()),
        filter_keyword_path: Some("Europe > Alps".to_owned()),
        apply_keyword_slot: Some("Golden Hour".to_owned()),
        batch_ai_denoise_requested: true,
        cancel_batch_ai_denoise: true,
        toggle_quick_collection: Some(p1.clone()),
        clear_quick_collection: true,
        build_previews_requested: true,
        cancel_build_previews: true,
        apply_metadata_preset: rawr_core::builtin_metadata_presets().into_iter().next(),
        paint_photo: Some(p2.clone()),
        create_publish_service: Some("Client Proofs".to_owned()),
        delete_publish_service: Some(11),
        add_to_publish_service: Some((12, vec![p1.clone()])),
        remove_from_publish_service: Some((12, vec![p2.clone()])),
        run_publish_service: Some(12),
        open_web_gallery_dialog: true,
    };

    base.merge(other);
    assert!(base.open_quick_start);
    assert!(base.open_import_dialog);
    assert_eq!(base.set_scope, Some(CatalogScope::AllPhotos));
    assert_eq!(base.toggle_include_subfolders, Some(true));
    assert_eq!(base.create_album.as_deref(), Some("Best Of"));
    assert_eq!(base.rename_album, Some((1, "Favorites".to_owned())));
    assert_eq!(base.delete_album, Some(2));
    assert_eq!(base.add_to_album, Some((3, vec![p1.clone()])));
    assert_eq!(base.remove_from_album, Some((3, vec![p2.clone()])));
    assert!(base.open_new_smart_collection);
    assert_eq!(base.open_edit_smart_collection, Some(4));
    assert_eq!(base.delete_smart_collection, Some(5));
    assert_eq!(base.click_photo, Some((p1.clone(), true, false)));
    assert!(base.select_all_visible);
    assert!(base.clear_multi_selection);
    assert_eq!(base.bulk_rate, Some(5));
    assert_eq!(base.bulk_flag, Some(PickFlag::Rejected));
    assert_eq!(base.bulk_color_label, Some(ColorLabel::Purple));
    assert!(base.bulk_trash);
    assert!(base.batch_export_selected);
    assert!(base.open_batch_rename);
    assert!(base.open_copy_settings);
    assert!(base.open_paste_settings);
    assert!(base.open_sync_selected);
    assert!(base.open_survey_mode);
    assert_eq!(base.remove_from_survey, Some(p2.clone()));
    assert!(base.stack_selected);
    assert_eq!(base.unstack_paths, Some(vec![p1.clone(), p2.clone()]));
    assert_eq!(base.promote_stack_top, Some(p2.clone()));
    assert_eq!(base.toggle_stack_expand, Some(9));
    assert_eq!(
        base.update_metadata,
        Some((
            p1.clone(),
            Some("Sunset".to_owned()),
            Some("Coastline".to_owned()),
            vec!["landscape".to_owned()],
        ))
    );
    assert!(base.toggle_metadata_panel);
    assert!(matches!(base.quick_develop, Some(QuickDevelopOp::AutoTone)));
    assert!(base.toggle_auto_advance);
    assert_eq!(base.create_subfolder.as_deref(), Some("Selects"));
    assert_eq!(
        base.rename_subfolder,
        Some((PathBuf::from("day1"), "Day_01".to_owned()))
    );
    assert_eq!(base.move_photos_to_folder, Some(vec![p1.clone()]));
    assert!(base.sync_active_folder);
    assert!(base.open_auto_stack_dialog);
    assert_eq!(
        base.build_smart_previews,
        Some(vec![p1.clone(), p2.clone()])
    );
    assert_eq!(base.edit_in_external, Some(p1.clone()));
    assert!(base.run_ai_focus_cull);
    assert!(base.run_duplicate_finder);
    assert!(base.open_tether_setup);
    assert!(base.toggle_secondary_window);
    assert_eq!(base.set_reference_photo, Some(p2.clone()));
    assert_eq!(base.filter_keyword_path.as_deref(), Some("Europe > Alps"));
    assert_eq!(base.apply_keyword_slot.as_deref(), Some("Golden Hour"));
    assert!(base.batch_ai_denoise_requested);
    assert!(base.cancel_batch_ai_denoise);
    assert_eq!(base.toggle_quick_collection, Some(p1.clone()));
    assert!(base.clear_quick_collection);
    assert!(base.build_previews_requested);
    assert!(base.cancel_build_previews);
    assert!(base.apply_metadata_preset.is_some());
    assert_eq!(base.paint_photo, Some(p2.clone()));
    assert_eq!(
        base.create_publish_service.as_deref(),
        Some("Client Proofs")
    );
    assert_eq!(base.delete_publish_service, Some(11));
    assert_eq!(base.add_to_publish_service, Some((12, vec![p1])));
    assert_eq!(base.remove_from_publish_service, Some((12, vec![p2])));
    assert_eq!(base.run_publish_service, Some(12));
    assert!(base.open_web_gallery_dialog);
}

fn filmstrip_test_entries() -> Vec<CatalogEntry> {
    let folder = PathBuf::from("/shoot");
    (0..3)
        .map(|i| CatalogEntry {
            path: folder.join(format!("DSC_{i:04}.ARW")),
            folder: folder.clone(),
            file_name: format!("DSC_{i:04}.ARW"),
            file_size: 28_000_000,
            mtime_unix: 1_700_000_000 + i as i64,
            rating: i as u8,
            flag: PickFlag::Unflagged,
            color_label: ColorLabel::None,
            is_edited: false,
            camera_model: Some("Sony A7 IV".to_owned()),
            lens: None,
            iso: Some(200),
            aperture: Some(2.8),
            focal_mm: Some(50.0),
            shutter: Some("1/250s".to_owned()),
            capture_date: Some("2026-06-01".to_owned()),
            keywords: Vec::new(),
            title: None,
            caption: None,
            creator: None,
            copyright: None,
            in_quick_collection: false,
            stack_id: None,
            stack_rank: 0,
            stack_count: 1,
            gps_lat: None,
            gps_lon: None,
            capture_timestamp_unix: None,
            is_video: false,
            has_smart_preview: false,
        })
        .collect()
}

#[test]
fn filmstrip_header_fits_and_controls_work_at_both_widths() {
    let mut entries = filmstrip_test_entries();
    entries[0].is_edited = true;
    entries[0].in_quick_collection = true;
    entries[1].file_name = "long_filename_".repeat(40);
    entries[2].color_label = ColorLabel::Red;
    let selected = HashSet::from([entries[0].path.clone(), entries[1].path.clone()]);
    let cache_dir = std::env::temp_dir().join(format!("rawr_strip_{}", std::process::id()));
    let cache = ThumbnailCache::new(&cache_dir);
    for size in [Vec2::new(1024.0, 700.0), Vec2::new(1440.0, 900.0)] {
        let ctx = egui::Context::default();
        theme::apply_darkroom_theme(&ctx);
        let mut thumbs = ThumbnailTextureStore::new();
        let mut filter = CatalogFilter::default();
        let mut frame = |filter: &mut CatalogFilter, click: Option<Pos2>| {
            let mut input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
                ..Default::default()
            };
            if let Some(pos) = click {
                input.events.push(egui::Event::PointerMoved(pos));
                for pressed in [true, false] {
                    input.events.push(egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    });
                }
            }
            let mut action = LibraryAction::default();
            let mut output = ctx.run_ui(input, |ui| {
                action = render_filmstrip_bar_with_filter(
                    ui,
                    &entries,
                    Some(entries[1].path.as_path()),
                    &mut thumbs,
                    &cache,
                    &"long_folder_".repeat(40),
                    false,
                    filter,
                    &selected,
                );
            });
            output.textures_delta.clear();
            (output.shapes, action)
        };
        let (shapes, _) = frame(&mut filter, None);
        let mut labels: Vec<(&str, Rect)> = Vec::new();
        let mut tiles = Vec::new();
        let mut display = None;
        let mut halo = None;
        let mut colors = Vec::new();
        for shape in &shapes {
            match &shape.shape {
                egui::Shape::Text(t) if t.pos.y < size.y - 92.0 => {
                    let rect = t.galley.rect.translate(t.pos.to_vec2());
                    let label = t.galley.text();
                    assert!(
                        shape.clip_rect.expand(1.0).contains_rect(rect),
                        "{label} at {rect:?} outside {:?}",
                        shape.clip_rect
                    );
                    for (other, bounds) in &labels {
                        assert!(
                            !rect.shrink(1.0).intersects(bounds.shrink(1.0)),
                            "{label} overlaps {other} at {size:?}"
                        );
                    }
                    labels.push((label, rect));
                }
                egui::Shape::Rect(r) if r.rect.size() == Vec2::new(104.0, 84.0) => {
                    assert_eq!(r.corner_radius, CornerRadius::same(5));
                    assert_eq!(r.fill, theme::BG_DEEP);
                    tiles.push(r);
                }
                egui::Shape::Rect(r) if r.rect.size() == Vec2::new(34.0, 20.0) => {
                    assert!(display.replace(r.rect.center()).is_none());
                }
                egui::Shape::Rect(r)
                    if r.fill == Color32::from_rgba_unmultiplied(224, 138, 60, 55) =>
                {
                    halo = Some(r.rect);
                }
                egui::Shape::Rect(r)
                    if r.rect.size() == Vec2::splat(10.0) && r.rect.top() < size.y - 92.0 =>
                {
                    assert_eq!(r.corner_radius, CornerRadius::same(3));
                    colors.push(r.rect.center())
                }
                _ => {}
            }
        }
        assert_eq!(tiles.len(), 3);
        assert_eq!(
            tiles[0].stroke,
            Stroke::new(1.5, theme::ACCENT_COPPER_HOVER.gamma_multiply(0.55))
        );
        assert_eq!(tiles[1].stroke, Stroke::new(2.0, theme::ACCENT_COPPER));
        assert_eq!(halo, Some(tiles[1].rect.expand(1.5)));
        assert_eq!(tiles[2].stroke, Stroke::new(1.0, theme::BORDER_HAIRLINE));
        let [r, g, b] = ColorLabel::Red.rgb();
        assert!(shapes.iter().any(|s| matches!(&s.shape, egui::Shape::Circle(c)
            if tiles[2].rect.contains(c.center) && c.radius == 3.0 && c.fill == Color32::from_rgb(r,g,b))));
        assert_eq!(colors.len(), 5);
        assert!(labels.iter().any(|(s, _)| s.contains("·  2 of 3  ·")));
        let center = |s: &str| labels.iter().find(|(t, _)| *t == s).unwrap().1.center();
        assert!(
            frame(&mut filter, Some(display.expect("dual display button")))
                .1
                .toggle_secondary_window
        );
        assert!(
            frame(&mut filter, Some(center("Auto-Advance")))
                .1
                .toggle_auto_advance
        );
        assert_eq!(
            frame(&mut filter, Some(center(">")))
                .1
                .select_photo
                .as_ref(),
            Some(&entries[2].path)
        );
        let flag = center("Filter :") + Vec2::new(30.0, 0.0);
        assert!(frame(&mut filter, Some(flag)).1.filter_changed);
        assert_eq!(filter.flag, Some(PickFlag::Picked));
        assert!(frame(&mut filter, Some(flag)).1.filter_changed);
        assert_eq!(filter.flag, None);
        let star = center(">=") + Vec2::new(45.0, 0.0);
        assert!(frame(&mut filter, Some(star)).1.filter_changed);
        assert_eq!(filter.min_rating, 3);
        assert!(frame(&mut filter, Some(star)).1.filter_changed);
        assert_eq!(filter.min_rating, 0);
        assert!(frame(&mut filter, Some(colors[4])).1.filter_changed);
        assert_eq!(filter.color_label, Some(ColorLabel::Red));
    }
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn small_grid_card_keeps_long_title_and_badges_separate() {
    let mut entries = filmstrip_test_entries();
    let entry = &mut entries[0];
    entry.file_name = "long_camera_filename_".repeat(30);
    entry.flag = PickFlag::Picked;
    entry.stack_count = 123;
    entry.has_smart_preview = true;
    entry.is_video = true;
    entry.gps_lat = Some(50.0);
    entry.in_quick_collection = true;
    entry.is_edited = true;
    entry.color_label = ColorLabel::Blue;
    let mut view = LibraryViewState::default();
    view.active_publish_statuses
        .insert(entry.path.clone(), PublishItemStatus::ModifiedToRepublish);
    let selected = HashSet::from([entries[0].path.clone(), entries[1].path.clone()]);
    let cache_dir = std::env::temp_dir().join(format!("rawr_grid_{}", std::process::id()));
    let cache = ThumbnailCache::new(&cache_dir);
    let mut thumbs = ThumbnailTextureStore::new();
    for size in [Vec2::new(1024.0, 700.0), Vec2::new(1440.0, 900.0)] {
        let ctx = egui::Context::default();
        theme::apply_darkroom_theme(&ctx);
        let mut width = 140.0;
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
                ..Default::default()
            },
            |ui| {
                render_dam_grid(
                    ui,
                    &entries,
                    Some(&entries[0].path),
                    &selected,
                    &CatalogScope::AllPhotos,
                    &[],
                    &mut view,
                    &mut width,
                    &mut thumbs,
                    &cache,
                    false,
                );
            },
        );
        output.textures_delta.clear();
        let card = output
            .shapes
            .iter()
            .find_map(|shape| match &shape.shape {
                egui::Shape::Rect(r)
                    if r.fill == Color32::from_rgb(38, 33, 29)
                        && r.corner_radius == CornerRadius::same(6)
                        && r.stroke == Stroke::new(2.0, theme::ACCENT_COPPER)
                        && r.rect.width() >= width =>
                {
                    Some(r.rect)
                }
                _ => None,
            })
            .expect("active grid card");
        assert!(
            output
                .shapes
                .iter()
                .any(|s| matches!(&s.shape, egui::Shape::Rect(r)
            if r.fill == theme::BG_CARD_ELEVATED && r.corner_radius == CornerRadius::same(6)
            && r.stroke == Stroke::new(1.5, theme::ACCENT_COPPER.gamma_multiply(0.65))))
        );
        assert!(
            output
                .shapes
                .iter()
                .any(|s| matches!(&s.shape, egui::Shape::Circle(c)
            if card.contains(c.center) && c.radius == 7.5 && c.fill == theme::ACCENT_COPPER))
        );
        let mut labels = HashMap::new();
        for shape in &output.shapes {
            if let egui::Shape::Text(t) = &shape.shape {
                let rect = t.galley.rect.translate(t.pos.to_vec2());
                if card.contains(rect.center()) {
                    assert!(
                        card.contains_rect(rect),
                        "label {} exceeds card",
                        t.galley.text()
                    );
                    for (name, other) in &labels {
                        assert!(
                            !rect.shrink(1.0).intersects(*other),
                            "{} overlaps {name}",
                            t.galley.text()
                        );
                    }
                    labels.insert(t.galley.text(), rect);
                }
            }
        }
        for label in [
            "1",
            &entries[0].file_name,
            "P",
            "x123",
            "MOD",
            "SP",
            "GPS",
            "VID",
        ] {
            assert!(labels.contains_key(label), "missing {label} at {size:?}");
        }
    }
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn quick_develop_and_filmstrip_bar_render_cleanly_headless() {
    let ctx = egui::Context::default();
    let temp_cache =
        std::env::temp_dir().join(format!("rawr_lv_qd_test_cache_{}", std::process::id()));
    let cache = ThumbnailCache::new(&temp_cache);
    let mut thumbs = ThumbnailTextureStore::new();
    let mut meta_state = MetadataPanelState::default();
    let mut view_state = LibraryViewState::default();
    let presets = rawr_core::builtin_presets();

    let entries = filmstrip_test_entries();
    let albums = vec![Album {
        id: 1,
        name: "Selects".to_owned(),
        photo_count: 1,
    }];

    let raw_input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0))),
        ..Default::default()
    };

    // Render Quick Develop right panel (multi-selected) + Filmstrip bar with Auto-Advance ON
    ctx.run_ui(raw_input, |ui| {
        let right_act = render_library_right_panel(
            ui,
            &mut meta_state,
            &mut view_state,
            Some(&entries[1]),
            &albums,
            &[1],
            &presets,
            3,
        );
        assert!(right_act.quick_develop.is_none());

        let strip_act = render_filmstrip_bar(
            ui,
            &entries,
            Some(entries[1].path.as_path()),
            &mut thumbs,
            &cache,
            "Folder: shoot",
            true,
        );
        assert!(!strip_act.toggle_auto_advance);
    })
    .textures_delta
    .clear();

    // Verify QuickDevelopOp variants merge properly
    let mut a = LibraryAction::default();
    a.merge(LibraryAction {
        quick_develop: Some(QuickDevelopOp::ExposureDelta(1.0 / 3.0)),
        ..Default::default()
    });
    assert!(
        matches!(a.quick_develop, Some(QuickDevelopOp::ExposureDelta(d)) if (d - 1.0 / 3.0).abs() < 1e-6)
    );
    a.merge(LibraryAction {
        quick_develop: Some(QuickDevelopOp::ApplyPreset(presets[0].clone())),
        toggle_auto_advance: true,
        ..Default::default()
    });
    assert!(matches!(
        a.quick_develop,
        Some(QuickDevelopOp::ApplyPreset(_))
    ));
    assert!(a.toggle_auto_advance);

    let _ = std::fs::remove_dir_all(&temp_cache);
}

#[test]
fn survey_grid_dims_match_spec() {
    assert_eq!(survey_grid_dims(1), (1, 1));
    assert_eq!(survey_grid_dims(2), (2, 1));
    assert_eq!(survey_grid_dims(3), (2, 2));
    assert_eq!(survey_grid_dims(4), (2, 2));
    assert_eq!(survey_grid_dims(5), (3, 2));
    assert_eq!(survey_grid_dims(6), (3, 2));
    assert_eq!(survey_grid_dims(7), (3, 3));
    assert_eq!(survey_grid_dims(8), (3, 3));
    assert_eq!(survey_grid_dims(9), (3, 3));
}

#[test]
fn append_keywords_deduplicates_case_insensitively() {
    let mut kws = vec!["Portrait".to_owned()];
    assert!(append_keywords(&mut kws, "portrait, studio, , Street "));
    assert_eq!(kws, vec!["Portrait", "studio", "Street"]);
    assert!(!append_keywords(&mut kws, "STUDIO, portrait"));
}

#[test]
fn dam_panels_and_survey_render_cleanly_headless() {
    let ctx = egui::Context::default();
    let temp_cache =
        std::env::temp_dir().join(format!("rawr_lv_test_cache_{}", std::process::id()));
    let cache = ThumbnailCache::new(&temp_cache);
    let mut thumbs = ThumbnailTextureStore::new();
    let mut sidebar_state = LibrarySidebarState {
        creating_album: true,
        new_album_name: "Selects".to_owned(),
        ..Default::default()
    };
    let mut meta_state = MetadataPanelState::default();
    let mut view_state = LibraryViewState::default();
    let mut filter = CatalogFilter::default();
    let mut thumb_size = 200.0;

    let folder = PathBuf::from("/shoot");
    let entries: Vec<CatalogEntry> = (0..4)
        .map(|i| CatalogEntry {
            path: folder.join(format!("IMG_{i:04}.ARW")),
            folder: folder.clone(),
            file_name: format!("IMG_{i:04}.ARW"),
            file_size: 24_000_000,
            mtime_unix: 1_700_000_000 + i as i64,
            rating: (i % 5) as u8,
            flag: if i == 0 {
                PickFlag::Picked
            } else if i == 3 {
                PickFlag::Rejected
            } else {
                PickFlag::Unflagged
            },
            color_label: if i == 1 {
                ColorLabel::Blue
            } else {
                ColorLabel::None
            },
            is_edited: i % 2 == 0,
            camera_model: Some("Sony A7 IV".to_owned()),
            lens: Some("FE 35mm F1.4 GM".to_owned()),
            iso: Some(400),
            aperture: Some(2.0),
            focal_mm: Some(35.0),
            shutter: Some("1/500s".to_owned()),
            capture_date: Some("2026-05-01".to_owned()),
            keywords: vec!["street".to_owned(), "golden hour".to_owned()],
            title: Some("Evening Light".to_owned()),
            caption: Some("Handheld test shot".to_owned()),
            creator: None,
            copyright: None,
            in_quick_collection: false,
            stack_id: if i < 2 { Some(10) } else { None },
            stack_rank: if i < 2 { i } else { 0 },
            stack_count: if i < 2 { 2 } else { 1 },
            gps_lat: if i == 0 { Some(46.0207) } else { None },
            gps_lon: if i == 0 { Some(7.7491) } else { None },
            capture_timestamp_unix: Some(1_700_000_000 + i as i64),
            is_video: i == 2,
            has_smart_preview: i % 2 == 0,
        })
        .collect();

    let albums = vec![Album {
        id: 1,
        name: "Portfolio".to_owned(),
        photo_count: 2,
    }];
    let smart_collections = vec![SmartCollection {
        id: 1,
        name: "5 Stars".to_owned(),
        rule: rawr_catalog::SmartCollectionRule {
            min_rating: 5,
            ..Default::default()
        },
        photo_count: 1,
    }];
    let facets = ExifFacets {
        cameras: vec!["Sony A7 IV".to_owned()],
        lenses: vec!["FE 35mm F1.4 GM".to_owned()],
        keywords: vec!["golden hour".to_owned(), "street".to_owned()],
        dates: vec!["2026-05-01".to_owned()],
    };
    let mut selected = HashSet::new();
    selected.insert(entries[0].path.clone());
    selected.insert(entries[1].path.clone());
    let scope = CatalogScope::Folder(folder.clone());
    let subfolders = vec![folder.join("day1"), folder.join("day2")];

    let raw_input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 900.0))),
        ..Default::default()
    };

    theme::apply_darkroom_theme(&ctx);
    crate::i18n::install_fonts(&ctx, "en");
    // Match the real panel order and let egui settle wrapped controls and scrolling.
    for size in [Vec2::new(1024.0, 700.0), Vec2::new(1440.0, 900.0)] {
        let mut frame = || {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| {
                let _ = render_dam_filter_bar(
                    ui,
                    &mut filter,
                    &facets,
                    &mut view_state,
                    entries.len(),
                    selected.len(),
                    true,
                );
                let _ = render_studio_sidebar(
                    ui,
                    &mut sidebar_state,
                    &mut view_state,
                    &scope,
                    Some(folder.as_path()),
                    &subfolders,
                    false,
                    4,
                    &albums,
                    &smart_collections,
                    &[],
                    &[],
                    entries.len(),
                    1,
                    1,
                    selected.len(),
                );
                let _ = render_library_right_panel(
                    ui,
                    &mut meta_state,
                    &mut view_state,
                    Some(&entries[0]),
                    &albums,
                    &[1],
                    &[],
                    selected.len(),
                );
                let _ = render_dam_grid(
                    ui,
                    &entries,
                    Some(entries[0].path.as_path()),
                    &selected,
                    &scope,
                    &albums,
                    &mut view_state,
                    &mut thumb_size,
                    &mut thumbs,
                    &cache,
                    true,
                );
            });
            output.textures_delta.clear();
            output.shapes
        };
        frame();
        let shapes = frame();
        assert_library_chrome(&shapes);
    }

    // Survey Mode with 4 candidates
    ctx.run_ui(raw_input, |ui| {
        let _ = render_survey_view(
            ui,
            &entries,
            Some(entries[0].path.as_path()),
            &mut thumbs,
            &cache,
        );
    })
    .textures_delta
    .clear();

    let _ = std::fs::remove_dir_all(&temp_cache);
}

fn assert_library_chrome(shapes: &[egui::epaint::ClippedShape]) {
    let mut labels = Vec::new();
    let mut buttons = HashSet::new();
    let mut cards = Vec::new();
    let mut scope = None;
    for shape in shapes {
        match &shape.shape {
            egui::Shape::Rect(r)
                if r.fill == theme::BG_CARD && r.corner_radius == CornerRadius::same(6) =>
            {
                assert_eq!(r.stroke, Stroke::new(1.0, theme::BORDER_HAIRLINE));
                cards.push(r.rect);
            }
            egui::Shape::Rect(r) if r.fill == theme::ACCENT_COPPER && r.rect.width() == 2.5 => {
                assert!(scope.replace(r.rect).is_none());
            }
            egui::Shape::Text(t) => {
                let rect = t.galley.rect.translate(t.pos.to_vec2());
                let label = t.galley.text();
                if label.is_empty() || !rect.intersects(shape.clip_rect) {
                    continue;
                }
                assert!(
                    rect.left() >= shape.clip_rect.left() - 1.0
                        && rect.right() <= shape.clip_rect.right() + 1.0,
                    "{label:?} at {rect:?} clipped by {:?}",
                    shape.clip_rect
                );
                for &(other, title) in &labels {
                    assert!(
                        !rect.shrink(1.0).intersects(other),
                        "{label:?} at {rect:?} overlaps {title:?} at {other:?}"
                    );
                }
                labels.push((rect.shrink(1.0), label));
                if matches!(
                    label,
                    "Auto Tone" | "Import Photos..." | "Batch AI Denoise (2)" | "Export..."
                ) {
                    let style = &t.galley.job.sections[0].format;
                    assert_eq!(style.color, theme::TEXT_ON_COPPER, "{label}");
                    assert!(matches!(style.font_id.family, egui::FontFamily::Name(_)));
                    assert!(!t.galley.elided);
                    buttons.insert(label);
                }
            }
            _ => {}
        }
    }
    assert_eq!(buttons.len(), 4);
    let bounds = |name| {
        labels
            .iter()
            .find(|(_, label)| *label == name)
            .unwrap_or_else(|| panic!("missing {name}"))
            .0
    };
    for name in [
        "CATALOG",
        "FOLDERS",
        "STUDIO TOOLS",
        "SUMMARY",
        "QUICK DEVELOP",
        "METADATA & KEYWORDS",
    ] {
        assert!(
            cards.iter().any(|card| card.contains_rect(bounds(name))),
            "missing card for {name}"
        );
    }
    assert!(shapes.iter().any(|s| matches!(&s.shape, egui::Shape::Rect(r)
        if r.fill == theme::ACCENT_COPPER_SOFT && r.corner_radius == CornerRadius::same(4)
        && r.rect.contains_rect(scope.expect("active scope bar")) && r.rect.contains_rect(bounds("shoot")))));
    assert!(bounds("Export...").bottom() < bounds("EXIF").top());
}

#[test]
fn studio_sidebar_people_keywords_tools_render_cleanly_headless() {
    let ctx = egui::Context::default();
    let temp_cache =
        std::env::temp_dir().join(format!("rawr_lv_studio_test_cache_{}", std::process::id()));
    let cache = ThumbnailCache::new(&temp_cache);
    let mut thumbs = ThumbnailTextureStore::new();
    let folder = PathBuf::from("/studio_shoot");
    let subfolders = vec![folder.join("ceremony"), folder.join("portraits")];

    let mut sidebar_state = LibrarySidebarState {
        adding_subfolder: true,
        new_subfolder_name: "reception".to_owned(),
        renaming_subfolder: Some((subfolders[1].clone(), "portraits_v2".to_owned())),
        batch_denoise_status: Some("Denoising 2/4 - A001.ARW...".to_owned()),
        ..Default::default()
    };
    let mut meta_state = MetadataPanelState {
        active_keyword_set_idx: 1,
        batch_denoise_status: Some("Denoising 2/4 - A001.ARW...".to_owned()),
        ..Default::default()
    };
    let mut view_state = LibraryViewState::default();
    let mut thumb_size = 200.0;

    let entries = vec![
        CatalogEntry {
            path: folder.join("A001.ARW"),
            folder: folder.clone(),
            file_name: "A001.ARW".to_owned(),
            file_size: 32_000_000,
            mtime_unix: 1_750_000_000,
            rating: 5,
            flag: PickFlag::Picked,
            color_label: ColorLabel::Green,
            is_edited: true,
            camera_model: Some("Sony A7RV".to_owned()),
            lens: Some("FE 85mm F1.4 GM".to_owned()),
            iso: Some(200),
            aperture: Some(1.4),
            focal_mm: Some(85.0),
            shutter: Some("1/1000".to_owned()),
            capture_date: Some("2026-08-15".to_owned()),
            keywords: vec![
                "Europe > Alps > Matterhorn".to_owned(),
                "Portrait".to_owned(),
            ],
            title: Some("Alpine Portrait".to_owned()),
            caption: None,
            creator: None,
            copyright: None,
            in_quick_collection: false,
            stack_id: None,
            stack_rank: 0,
            stack_count: 1,
            gps_lat: Some(45.9763),
            gps_lon: Some(7.6586),
            capture_timestamp_unix: Some(1_750_000_000),
            is_video: false,
            has_smart_preview: true,
        },
        CatalogEntry {
            path: folder.join("CLIP_001.MP4"),
            folder: folder.clone(),
            file_name: "CLIP_001.MP4".to_owned(),
            file_size: 95_000_000,
            mtime_unix: 1_750_000_010,
            rating: 3,
            flag: PickFlag::Unflagged,
            color_label: ColorLabel::None,
            is_edited: false,
            camera_model: None,
            lens: None,
            iso: None,
            aperture: None,
            focal_mm: None,
            shutter: None,
            capture_date: Some("2026-08-15".to_owned()),
            keywords: vec!["Europe > Alps".to_owned()],
            title: None,
            caption: None,
            creator: None,
            copyright: None,
            in_quick_collection: false,
            stack_id: None,
            stack_rank: 0,
            stack_count: 1,
            gps_lat: None,
            gps_lon: None,
            capture_timestamp_unix: Some(1_750_000_010),
            is_video: true,
            has_smart_preview: false,
        },
    ];

    let people = vec![
        PersonRecord {
            id: 1,
            name: "Elena".to_owned(),
            photo_count: 12,
        },
        PersonRecord {
            id: 2,
            name: "Marcus".to_owned(),
            photo_count: 7,
        },
    ];
    let keyword_tree = rawr_catalog::build_keyword_tree(&entries);
    let albums = vec![Album {
        id: 1,
        name: "Deliverables".to_owned(),
        photo_count: 2,
    }];
    let scope = CatalogScope::Person(1);
    let selected: HashSet<PathBuf> = [entries[0].path.clone()].into_iter().collect();

    let raw_input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 900.0))),
        ..Default::default()
    };

    let mut output = ctx.run_ui(raw_input, |ui| {
        let side_act = render_studio_sidebar(
            ui,
            &mut sidebar_state,
            &mut view_state,
            &scope,
            Some(folder.as_path()),
            &subfolders,
            false,
            2,
            &albums,
            &[],
            &people,
            &keyword_tree,
            entries.len(),
            1,
            0,
            selected.len(),
        );
        assert!(!side_act.open_auto_stack_dialog);
        assert!(side_act.filter_keyword_path.is_none());

        let right_act = render_library_right_panel(
            ui,
            &mut meta_state,
            &mut view_state,
            Some(&entries[0]),
            &albums,
            &[1],
            &[],
            selected.len(),
        );
        assert!(right_act.apply_keyword_slot.is_none());

        let grid_act = render_dam_grid(
            ui,
            &entries,
            Some(entries[0].path.as_path()),
            &selected,
            &scope,
            &albums,
            &mut view_state,
            &mut thumb_size,
            &mut thumbs,
            &cache,
            true,
        );
        assert!(grid_act.set_reference_photo.is_none());
    });
    assert!(!output.shapes.is_empty());
    output.textures_delta.clear();

    let _ = std::fs::remove_dir_all(&temp_cache);
}

#[test]
fn pro_workflow_controls_render_cleanly_headless() {
    let defaults = LibraryViewState::default();
    assert_eq!(defaults.painter_mode, PainterMode::Off);
    assert_eq!(defaults.painter_rating, 5);
    assert_eq!(defaults.painter_flag, PickFlag::Picked);
    assert_eq!(defaults.painter_label, ColorLabel::Green);
    assert!(!defaults.metadata_presets.is_empty());
    for mode in PainterMode::ALL {
        assert!(mode.label().is_ascii());
        assert!(!mode.label().is_empty());
    }

    let ctx = egui::Context::default();
    theme::apply_darkroom_theme(&ctx);
    let temp_cache =
        std::env::temp_dir().join(format!("rawr_lv_pro_test_cache_{}", std::process::id()));
    let cache = ThumbnailCache::new(&temp_cache);
    let mut thumbs = ThumbnailTextureStore::new();
    let mut sidebar_state = LibrarySidebarState::default();
    let mut meta_state = MetadataPanelState::default();
    let mut filter = CatalogFilter::default();
    let mut thumb_size = 180.0;

    let folder = PathBuf::from("/pro_shoot");
    let entries = vec![
        CatalogEntry {
            path: folder.join("PRO_0001.ARW"),
            folder: folder.clone(),
            file_name: "PRO_0001.ARW".to_owned(),
            file_size: 42_000_000,
            mtime_unix: 1_760_000_000,
            rating: 4,
            flag: PickFlag::Picked,
            color_label: ColorLabel::Green,
            is_edited: true,
            camera_model: Some("Sony A1".to_owned()),
            lens: Some("FE 50mm F1.2 GM".to_owned()),
            iso: Some(100),
            aperture: Some(1.4),
            focal_mm: Some(50.0),
            shutter: Some("1/1000s".to_owned()),
            capture_date: Some("2026-09-01".to_owned()),
            keywords: vec!["editorial".to_owned()],
            title: Some("Lead Frame".to_owned()),
            caption: Some("Quick Collection candidate".to_owned()),
            creator: Some("Jane Doe".to_owned()),
            copyright: Some("All Rights Reserved 2026".to_owned()),
            in_quick_collection: true,
            stack_id: None,
            stack_rank: 0,
            stack_count: 1,
            gps_lat: None,
            gps_lon: None,
            capture_timestamp_unix: Some(1_760_000_000),
            is_video: false,
            has_smart_preview: true,
        },
        CatalogEntry {
            path: folder.join("PRO_0002.ARW"),
            folder: folder.clone(),
            file_name: "PRO_0002.ARW".to_owned(),
            file_size: 40_000_000,
            mtime_unix: 1_760_000_010,
            rating: 3,
            flag: PickFlag::Unflagged,
            color_label: ColorLabel::None,
            is_edited: false,
            camera_model: Some("Sony A1".to_owned()),
            lens: None,
            iso: Some(200),
            aperture: Some(2.0),
            focal_mm: Some(50.0),
            shutter: Some("1/500s".to_owned()),
            capture_date: Some("2026-09-01".to_owned()),
            keywords: Vec::new(),
            title: None,
            caption: None,
            creator: None,
            copyright: None,
            in_quick_collection: false,
            stack_id: None,
            stack_rank: 0,
            stack_count: 1,
            gps_lat: None,
            gps_lon: None,
            capture_timestamp_unix: Some(1_760_000_010),
            is_video: false,
            has_smart_preview: false,
        },
    ];

    let facets = ExifFacets::default();
    let selected: HashSet<PathBuf> = [entries[0].path.clone()].into_iter().collect();
    let scope = CatalogScope::QuickCollection;

    let mut view_state = LibraryViewState {
        quick_collection_count: 1,
        filter_locked: true,
        preview_build_status: Some((3, 12)),
        painter_mode: PainterMode::Rating,
        painter_keyword: "selects".to_owned(),
        available_preset_names: vec!["Warm Film".to_owned(), "Crisp B&W".to_owned()],
        ..Default::default()
    };

    for size in [Vec2::new(1024.0, 700.0), Vec2::new(1440.0, 900.0)] {
        for mode in PainterMode::ALL {
            view_state.painter_mode = mode;
            view_state.preview_build_status = if mode == PainterMode::Off {
                None
            } else {
                Some((3, 12))
            };
            let raw_input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
                ..Default::default()
            };
            let mut output = ctx.run_ui(raw_input, |ui| {
                let side_act = render_studio_sidebar(
                    ui,
                    &mut sidebar_state,
                    &mut view_state,
                    &scope,
                    Some(folder.as_path()),
                    &[],
                    false,
                    2,
                    &[],
                    &[],
                    &[],
                    &[],
                    entries.len(),
                    1,
                    0,
                    selected.len(),
                );
                assert!(!side_act.clear_quick_collection);

                let bar_act = render_dam_filter_bar(
                    ui,
                    &mut filter,
                    &facets,
                    &mut view_state,
                    entries.len(),
                    selected.len(),
                    true,
                );
                assert!(!bar_act.build_previews_requested);
                assert!(!bar_act.cancel_build_previews);

                let right_act = render_library_right_panel(
                    ui,
                    &mut meta_state,
                    &mut view_state,
                    Some(&entries[0]),
                    &[],
                    &[],
                    &[],
                    selected.len(),
                );
                assert!(right_act.apply_metadata_preset.is_none());

                let grid_act = render_dam_grid(
                    ui,
                    &entries,
                    Some(entries[0].path.as_path()),
                    &selected,
                    &scope,
                    &[],
                    &mut view_state,
                    &mut thumb_size,
                    &mut thumbs,
                    &cache,
                    false,
                );
                assert!(grid_act.paint_photo.is_none());
            });
            assert!(!output.shapes.is_empty());
            output.textures_delta.clear();
        }
    }

    let _ = std::fs::remove_dir_all(&temp_cache);
}

#[test]
fn publish_services_and_web_gallery_render_cleanly_headless() {
    fn collect_texts(shapes: &[egui::epaint::ClippedShape], out: &mut Vec<String>) {
        for clipped in shapes {
            match &clipped.shape {
                egui::Shape::Text(t) => out.push(t.galley.text().to_owned()),
                egui::Shape::Vec(v) => {
                    for s in v {
                        if let egui::Shape::Text(t) = s {
                            out.push(t.galley.text().to_owned());
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let ctx = egui::Context::default();
    theme::apply_darkroom_theme(&ctx);
    let temp_cache =
        std::env::temp_dir().join(format!("rawr_lv_pub_test_cache_{}", std::process::id()));
    let cache = ThumbnailCache::new(&temp_cache);
    let mut thumbs = ThumbnailTextureStore::new();
    let mut sidebar_state = LibrarySidebarState::default();
    let mut filter = CatalogFilter::default();
    let mut thumb_size = 180.0;

    let folder = PathBuf::from("/publish_shoot");
    let entries: Vec<CatalogEntry> = (0..3)
        .map(|i| CatalogEntry {
            path: folder.join(format!("PUB_{i:04}.ARW")),
            folder: folder.clone(),
            file_name: format!("PUB_{i:04}.ARW"),
            file_size: 28_000_000,
            mtime_unix: 1_770_000_000 + i as i64,
            rating: 4,
            flag: PickFlag::Picked,
            color_label: ColorLabel::None,
            is_edited: i == 1,
            camera_model: Some("Sony A7RV".to_owned()),
            lens: None,
            iso: Some(100),
            aperture: Some(2.0),
            focal_mm: Some(50.0),
            shutter: Some("1/500s".to_owned()),
            capture_date: Some("2026-10-01".to_owned()),
            keywords: Vec::new(),
            title: None,
            caption: None,
            creator: None,
            copyright: None,
            in_quick_collection: false,
            stack_id: None,
            stack_rank: 0,
            stack_count: 1,
            gps_lat: None,
            gps_lon: None,
            capture_timestamp_unix: None,
            is_video: false,
            has_smart_preview: true,
        })
        .collect();

    let mut statuses = HashMap::new();
    statuses.insert(entries[0].path.clone(), PublishItemStatus::NewToPublish);
    statuses.insert(
        entries[1].path.clone(),
        PublishItemStatus::ModifiedToRepublish,
    );
    statuses.insert(entries[2].path.clone(), PublishItemStatus::UpToDate);

    let mut view_state = LibraryViewState {
        publish_services: vec![PublishServiceRecord {
            id: 7,
            name: "Client Delivery".to_owned(),
            target_dir: PathBuf::from("/exports/client_delivery"),
            export_settings_json: "{}".to_owned(),
            total_count: 3,
            pending_count: 2,
        }],
        active_publish_service_id: Some(7),
        active_publish_pending_count: 2,
        active_publish_statuses: statuses,
        publish_running: None,
        new_publish_name: "Web Proofs".to_owned(),
        show_new_publish_form: true,
        ..Default::default()
    };

    let facets = ExifFacets::default();
    let selected: HashSet<PathBuf> = [entries[0].path.clone()].into_iter().collect();
    let scope = CatalogScope::PublishService(7);

    for (size, check_sidebar_below_fold) in [
        (Vec2::new(1024.0, 700.0), false),
        (Vec2::new(1440.0, 1100.0), true),
    ] {
        let raw_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
            ..Default::default()
        };
        let mut output = ctx.run_ui(raw_input, |ui| {
            let side_act = render_studio_sidebar(
                ui,
                &mut sidebar_state,
                &mut view_state,
                &scope,
                Some(folder.as_path()),
                &[],
                false,
                3,
                &[],
                &[],
                &[],
                &[],
                entries.len(),
                3,
                0,
                selected.len(),
            );
            assert!(side_act.create_publish_service.is_none());

            let bar_act = render_dam_filter_bar(
                ui,
                &mut filter,
                &facets,
                &mut view_state,
                entries.len(),
                selected.len(),
                false,
            );
            assert!(!bar_act.open_web_gallery_dialog);
            assert!(bar_act.run_publish_service.is_none());

            let grid_act = render_dam_grid(
                ui,
                &entries,
                Some(entries[0].path.as_path()),
                &selected,
                &scope,
                &[],
                &mut view_state,
                &mut thumb_size,
                &mut thumbs,
                &cache,
                false,
            );
            assert!(grid_act.add_to_publish_service.is_none());
        });

        let mut texts = Vec::new();
        collect_texts(&output.shapes, &mut texts);
        output.textures_delta.clear();

        for expected in ["Publish (2)", "Web Gallery...", "NEW", "MOD", "PUB"] {
            assert!(
                texts.iter().any(|t| t == expected),
                "expected '{expected}' at {size:?}, got: {texts:?}"
            );
        }
        if check_sidebar_below_fold {
            for expected in ["PUBLISH SERVICES", "Create", "Client Delivery", "2!"] {
                assert!(
                    texts.iter().any(|t| t == expected),
                    "expected '{expected}' at {size:?}, got: {texts:?}"
                );
            }
        }
    }

    // Also verify Publishing progress pill state renders cleanly (run 2 frames so top panel
    // settles its wrapped height after shrinking back from 1440px to 1024px).
    view_state.publish_running = Some((1, 2));
    let mut texts = Vec::new();
    for _ in 0..2 {
        let raw_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1024.0, 700.0))),
            ..Default::default()
        };
        let mut output = ctx.run_ui(raw_input, |ui| {
            let _ = render_dam_filter_bar(
                ui,
                &mut filter,
                &facets,
                &mut view_state,
                entries.len(),
                selected.len(),
                false,
            );
        });
        texts.clear();
        collect_texts(&output.shapes, &mut texts);
        output.textures_delta.clear();
    }
    assert!(
        texts.iter().any(|t| t == "Publishing 1/2"),
        "expected 'Publishing 1/2', got: {texts:?}"
    );

    let _ = std::fs::remove_dir_all(&temp_cache);
}

#[test]
fn thumbnail_store_enforces_lru_cap_and_clears_failed_in_flight() {
    let ctx = egui::Context::default();
    let cap = 4usize;
    let mut store = ThumbnailTextureStore::with_capacity(cap);
    let temp_cache =
        std::env::temp_dir().join(format!("rawr_thumb_lru_test_{}", std::process::id()));
    let cache = ThumbnailCache::new(&temp_cache);

    let paths: Vec<PathBuf> = (0..(cap + 5))
        .map(|i| PathBuf::from(format!("/virtual/photo_{i:03}.dng")))
        .collect();

    for p in &paths {
        store.in_flight.insert(p.clone());
        let thumb = ThumbnailRgba {
            path: p.clone(),
            width: 2,
            height: 2,
            rgba: vec![128u8; 16],
        };
        let cur_gen = store.generation.load(Ordering::Acquire);
        store.tx.send((cur_gen, p.clone(), Some(thumb))).unwrap();
    }
    store.poll_uploads(&ctx);

    assert!(store.cached_texture_count() <= cap);
    assert_eq!(store.cached_texture_count(), cap);
    assert_eq!(store.in_flight_count(), 0);

    // Oldest 5 entries (0..5) must have been evicted; newest 4 (5..9) must remain.
    for p in &paths[..5] {
        assert!(
            store.get(p).is_none(),
            "expected oldest thumbnail {:?} to be evicted",
            p
        );
    }
    for p in &paths[5..] {
        assert!(
            store.get(p).is_some(),
            "expected recent thumbnail {:?} to stay cached",
            p
        );
    }

    // Touch the oldest surviving entry (paths[5]) via get_or_request so paths[6] becomes LRU.
    assert!(store.get_or_request(&paths[5], &cache, &ctx).is_some());
    let extra = PathBuf::from("/virtual/photo_extra.dng");
    store.in_flight.insert(extra.clone());
    let cur_gen = store.generation.load(Ordering::Acquire);
    store
        .tx
        .send((
            cur_gen,
            extra.clone(),
            Some(ThumbnailRgba {
                path: extra.clone(),
                width: 2,
                height: 2,
                rgba: vec![200u8; 16],
            }),
        ))
        .unwrap();
    store.poll_uploads(&ctx);

    assert_eq!(store.cached_texture_count(), cap);
    assert!(store.get(&paths[5]).is_some());
    assert!(store.get(&paths[6]).is_none());
    assert!(store.get(&extra).is_some());

    // A failed thumbnail decode (None) must still remove the path from in_flight.
    let failed_path = PathBuf::from("/virtual/corrupt.raw");
    store.in_flight.insert(failed_path.clone());
    assert_eq!(store.in_flight_count(), 1);
    let cur_gen = store.generation.load(Ordering::Acquire);
    store.tx.send((cur_gen, failed_path.clone(), None)).unwrap();
    store.poll_uploads(&ctx);

    assert_eq!(store.in_flight_count(), 0);
    assert!(store.get(&failed_path).is_none());
    assert_eq!(store.cached_texture_count(), cap);

    // Generation counter drops stale results sent after clear() (folder switch).
    let stale_gen = store.generation.load(Ordering::Acquire);
    store.clear();
    let new_gen = store.generation.load(Ordering::Acquire);
    assert_eq!(new_gen, stale_gen + 1);
    let stale_path = PathBuf::from("/virtual/old_folder.dng");
    store
        .tx
        .send((
            stale_gen,
            stale_path.clone(),
            Some(ThumbnailRgba {
                path: stale_path.clone(),
                width: 2,
                height: 2,
                rgba: vec![99u8; 16],
            }),
        ))
        .unwrap();
    store.poll_uploads(&ctx);
    assert!(
        store.get(&stale_path).is_none(),
        "stale-generation thumbnail must be ignored after clear()"
    );

    // Concurrent in-flight requests are capped at MAX_IN_FLIGHT_THUMBS.
    for i in 0..(MAX_IN_FLIGHT_THUMBS + 10) {
        let p = PathBuf::from(format!("/virtual/cap_{i}.dng"));
        store.in_flight.insert(p);
        if store.in_flight.len() == MAX_IN_FLIGHT_THUMBS {
            break;
        }
    }
    let overflow = PathBuf::from("/virtual/overflow_should_defer.dng");
    assert!(store.get_or_request(&overflow, &cache, &ctx).is_none());
    assert_eq!(store.in_flight_count(), MAX_IN_FLIGHT_THUMBS);
    assert!(store.has_deferred);

    let _ = std::fs::remove_dir_all(&temp_cache);
}
