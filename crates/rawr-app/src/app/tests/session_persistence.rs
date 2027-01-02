use super::test_app;
use crate::app::RawrApp;
use crate::develop_panel::DevelopPanelOutput;
use crate::export_dialog::ExportScope;
use crate::i18n::tr;
use crate::library_view::WorkspaceMode;
use crate::theme;
use egui::{Context, Event, Modifiers, Pos2, RawInput, Rect, Shape, vec2};
use rawr_ai::ModelTier;
use rawr_catalog::{CatalogService, load_sidecar};
use rawr_core::PickFlag;
use rawr_decode::generate_synthetic_bayer_raw;
use rawr_gpu::ViewportProxyMode;
use rawr_platform::AppPreferences;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[test]
fn sidecar_edits_versions_navigation_and_undo() {
    test_app("sidecars", |app, folder| {
        let ctx = Context::default();
        let a = folder.join("a.jpg");
        let b = folder.join("b.jpg");
        std::fs::write(&a, []).unwrap();
        std::fs::write(&b, []).unwrap();
        app.open(folder.to_owned(), &ctx);
        assert_eq!(app.mode, WorkspaceMode::Library);
        assert_eq!(app.selected.as_ref(), Some(&a));
        app.curate(None, |c| c.rating = 4).unwrap();
        app.recipe.exposure = 1.;
        app.commit();
        app.panel_action(
            DevelopPanelOutput {
                create_snapshot_name: Some("Light".into()),
                create_virtual_copy: true,
                ..Default::default()
            },
            &ctx,
        );
        app.recipe.exposure = 2.;
        app.commit();
        app.undo_redo(false);
        assert_eq!(load_sidecar(&a).active_recipe().exposure, 1.);
        app.undo_redo(true);
        app.step(true, &ctx);
        assert_eq!(app.selected.as_ref(), Some(&b));
        assert_eq!(app.recipe.exposure, 0.);
        app.step(false, &ctx);
        assert_eq!(app.recipe.exposure, 2.);
        assert_eq!(app.sidecar.master.exposure, 1.);
        assert_eq!(app.sidecar.snapshots.len(), 1);
        assert_eq!(app.sidecar.curation.rating, 4);
        app.filter.min_rating = 4;
        app.filter_entries();
        app.step(true, &ctx);
        assert_eq!(app.selected.as_ref(), Some(&a));
        app.catalog
            .prefetcher()
            .insert(b.clone(), Arc::new(generate_synthetic_bayer_raw(64, 64)));
        app.open(b, &ctx);
        assert_eq!(app.mode, WorkspaceMode::Develop);
        assert!(app.decoded.is_some());
        assert_eq!(app.entries.len(), 2);
    });
}

#[test]
fn filmstrip_can_clear_a_filter_that_matches_nothing() {
    test_app("filmstrip_clear", |app, folder| {
        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);
        let photo = folder.join("unflagged.png");
        image::RgbImage::new(16, 16).save(&photo).unwrap();
        app.open(photo.clone(), &ctx);
        let frame = |app: &mut RawrApp, click: Option<Pos2>| {
            let mut input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1024., 700.))),
                ..Default::default()
            };
            if let Some(pos) = click {
                input.events.push(Event::PointerMoved(pos));
                for pressed in [true, false] {
                    input.events.push(Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    });
                }
            }
            let mut output = ctx.run_ui(input, |ui| app.frame(ui));
            output.textures_delta.clear();
            output.shapes
        };
        let header = |app: &mut RawrApp| {
            frame(app, None)
                .into_iter()
                .find_map(|s| match s.shape {
                    Shape::Text(t) if t.galley.text() == "Filter :" => {
                        Some(t.pos + t.galley.rect.center().to_vec2())
                    }
                    _ => None,
                })
                .expect("filmstrip filter controls must remain reachable")
        };
        let picked = header(app) + vec2(30., 0.);
        frame(app, Some(picked));
        assert_eq!(app.filter.flag, Some(PickFlag::Picked));
        assert!(app.entries.is_empty());
        let picked = header(app) + vec2(30., 0.);
        frame(app, Some(picked));
        assert_eq!(app.filter.flag, None);
        assert_eq!(app.entries.len(), 1);
        assert_eq!(app.selected, Some(photo));
    });
}

#[test]
fn language_changes_preserve_edits_and_survive_restart() {
    test_app("language", |app, folder| {
        let ctx = Context::default();
        app.config_dir = Some(folder.to_owned());
        theme::apply_darkroom_theme(&ctx);
        crate::i18n::install_fonts(&ctx, "en");
        app.recipe.exposure = 1.25;
        #[cfg(not(target_os = "macos"))]
        {
            let mut frame = |events| {
                let mut output = ctx.run_ui(
                    RawInput {
                        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(860., 560.))),
                        events,
                        ..Default::default()
                    },
                    |ui| app.top_bar(ui),
                );
                output.textures_delta.clear();
                output.shapes
            };
            let find_label = |shapes: &[egui::epaint::ClippedShape], label: &str| {
                shapes
                    .iter()
                    .find_map(|s| match &s.shape {
                        Shape::Text(t) if t.galley.text() == label => {
                            Some(t.pos + t.galley.rect.center().to_vec2())
                        }
                        _ => None,
                    })
                    .unwrap_or_else(|| panic!("missing menu control {label}"))
            };
            let mut click_or_hover = |label: &str, click: bool| {
                frame(vec![]);
                let shapes = frame(vec![]);
                let pos = find_label(&shapes, label);
                frame(vec![Event::PointerMoved(pos)]);
                if click {
                    for pressed in [true, false] {
                        frame(vec![
                            Event::PointerMoved(pos),
                            Event::PointerButton {
                                pos,
                                pressed,
                                button: egui::PointerButton::Primary,
                                modifiers: Modifiers::NONE,
                            },
                        ]);
                    }
                }
            };
            click_or_hover("File", true);
            click_or_hover("Settings", false);
            click_or_hover("Language (System default)", false);
            click_or_hover("Deutsch", true);
        }
        #[cfg(target_os = "macos")]
        {
            app.quick_start.show_guide();
            let mut frame = |events| {
                let mut output = ctx.run_ui(
                    RawInput {
                        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(860., 560.))),
                        events,
                        ..Default::default()
                    },
                    |ui| app.frame(ui),
                );
                output.textures_delta.clear();
                output.shapes
            };
            for label in ["EN", "Deutsch"] {
                frame(vec![]);
                let pos = frame(vec![])
                    .into_iter()
                    .find_map(|s| match s.shape {
                        Shape::Text(t) if t.galley.text() == label => {
                            Some(t.pos + t.galley.rect.center().to_vec2())
                        }
                        _ => None,
                    })
                    .unwrap_or_else(|| panic!("missing language control {label}"));
                for pressed in [true, false] {
                    frame(vec![
                        Event::PointerMoved(pos),
                        Event::PointerButton {
                            pos,
                            pressed,
                            button: egui::PointerButton::Primary,
                            modifiers: Modifiers::NONE,
                        },
                    ]);
                }
            }
            app.quick_start.open = false;
        }
        assert_eq!(tr("Language"), "Sprache");
        assert_eq!(AppPreferences::load(folder).language.as_deref(), Some("de"));
        app.compose.add_group_layer();
        let index = app
            .compose
            .doc
            .layers
            .iter()
            .position(|layer| layer.name == "Gruppe")
            .expect("new layer names should follow the selected language");
        app.compose.doc.layers[index].name = "Summer {1}".to_owned();
        app.compose.duplicate_selected_layer();
        assert_eq!(app.compose.doc.layers[index + 1].name, "Summer {1} Kopie");
        for (code, expected) in [("ja", "日本語"), ("uk", "Українська"), ("en", "English")]
        {
            app.prefs.language = Some(code.to_owned());
            app.apply_language(&ctx);
            assert_eq!(crate::i18n::current().name, expected);
            assert_eq!(AppPreferences::load(folder).language.as_deref(), Some(code));
            assert_eq!(app.recipe.exposure, 1.25);
            assert_eq!(app.compose.doc.layers[index].name, "Summer {1}");
            assert_eq!(app.compose.doc.layers[index + 1].name, "Summer {1} Kopie");
        }
        app.prefs.language = None;
        app.apply_language(&ctx);
        assert_eq!(AppPreferences::load(folder).language, None);
    });
}

#[test]
fn app_preferences_persist_and_restore_across_sessions() {
    let root = std::env::temp_dir().join(format!(
        "rawr_prefs_session_{}_{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let folder = root.join("shoot");
    let config_dir = root.join("config");
    let custom_lensfun_dir = root.join("custom_lensfun");
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::create_dir_all(&config_dir).unwrap();
    std::fs::create_dir_all(&custom_lensfun_dir).unwrap();
    let photo = folder.join("IMG_0100.jpg");
    std::fs::write(&photo, b"jpg").unwrap();

    let ctx = Context::default();

    // Session 1: configure preferences, open folder, drop app (auto-persists on Drop).
    {
        let catalog = CatalogService::new(&root.join("cache_1")).unwrap();
        let mut app = RawrApp::with_catalog(catalog, None);
        app.config_dir = Some(config_dir.clone());
        app.include_subfolders = true;
        app.thumb_size = 256.0;
        app.show_metadata_panel = true;
        app.develop_state.solo_mode = true;
        app.auto_advance = true;
        app.show_left_panel = false;
        app.show_right_panel = false;
        app.show_filmstrip = false;
        app.develop_state.model_manager.preferred_tier = ModelTier::NvidiaCuda;
        assert!(app.export.apply_preset_by_id("builtin_client_proof_2560"));
        app.prefs.lensfun_dir = Some(custom_lensfun_dir.clone());
        app.open(folder.clone(), &ctx);
        for _ in 0..200 {
            app.poll(&ctx);
            if app.pending_fs_rescan.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(app.pending_fs_rescan.is_none());
    }

    // Verify preferences.json was written inside the temp config dir.
    let loaded_prefs = AppPreferences::load(&config_dir);
    assert_eq!(loaded_prefs.last_folder.as_ref(), Some(&folder));
    assert!(loaded_prefs.include_subfolders);
    assert!((loaded_prefs.thumb_size - 256.0).abs() < 1e-4);
    assert!(loaded_prefs.show_metadata_panel);
    assert!(loaded_prefs.solo_mode);
    assert!(loaded_prefs.auto_advance);
    assert!(!loaded_prefs.show_left_panel);
    assert!(!loaded_prefs.show_right_panel);
    assert!(!loaded_prefs.show_filmstrip);
    assert_eq!(
        loaded_prefs.preferred_ai_tier.as_deref(),
        Some("nvidia_cuda")
    );
    assert_eq!(
        loaded_prefs.default_export_preset_id.as_deref(),
        Some("builtin_client_proof_2560")
    );
    assert_eq!(loaded_prefs.lensfun_dir.as_ref(), Some(&custom_lensfun_dir));

    // Session 2: restore preferences and verify auto-open of last_folder & UI state.
    {
        let catalog = CatalogService::new(&root.join("cache_2")).unwrap();
        let mut app = RawrApp::with_catalog(catalog, None);
        app.config_dir = Some(config_dir.clone());
        app.start_session(loaded_prefs, &ctx, None);
        assert!(!app.quick_start.open);
        for _ in 0..200 {
            app.poll(&ctx);
            if app.pending_fs_rescan.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(app.pending_fs_rescan.is_none());

        assert_eq!(app.catalog.active_folder(), Some(folder.as_path()));
        assert_eq!(app.entries.len(), 1);
        assert!(app.include_subfolders);
        assert!((app.thumb_size - 256.0).abs() < 1e-4);
        assert!(app.show_metadata_panel);
        assert!(app.develop_state.solo_mode);
        assert!(app.auto_advance);
        assert!(!app.show_left_panel);
        assert!(!app.show_right_panel);
        assert!(!app.show_filmstrip);
        assert_eq!(
            app.develop_state.model_manager.preferred_tier,
            ModelTier::NvidiaCuda
        );
        assert_eq!(
            app.export.active_preset_id.as_deref(),
            Some("builtin_client_proof_2560")
        );
        assert_eq!(app.prefs.lensfun_dir.as_ref(), Some(&custom_lensfun_dir));
    }

    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn viewport_proxy_mode_toggle_and_idle_fs_poll_behavior() {
    use crate::macos_menu::MacMenuCommand;

    test_app("viewport_proxy_and_idle_fs_poll", |app, folder| {
        let ctx = Context::default();

        assert_eq!(app.viewport_proxy_mode, ViewportProxyMode::AutoProxy);
        assert!(app.mac_menu_state().viewport_auto_proxy);
        assert!(!app.fs_wake_registered);

        // First poll registers the event-driven filesystem watcher wake callback.
        app.open(folder.to_owned(), &ctx);
        app.poll(&ctx);
        assert!(app.fs_wake_registered);
        assert_eq!(app.catalog.active_folder(), Some(folder));

        // Toggling via MacMenuCommand switches AutoProxy <-> AlwaysFullRes and syncs MacMenuState.
        app.handle_mac_menu_command(MacMenuCommand::ToggleViewportProxyMode, &ctx);
        assert_eq!(app.viewport_proxy_mode, ViewportProxyMode::AlwaysFullRes);
        assert!(!app.mac_menu_state().viewport_auto_proxy);

        app.handle_mac_menu_command(MacMenuCommand::ToggleViewportProxyMode, &ctx);
        assert_eq!(app.viewport_proxy_mode, ViewportProxyMode::AutoProxy);
        assert!(app.mac_menu_state().viewport_auto_proxy);
    });
}

#[test]
fn persist_sidecar_if_dirty_flushes_on_photo_switch_and_exit() {
    test_app("persist_dirty_switch_exit", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("DIRTY_A.png");
        let p2 = folder.join("DIRTY_B.png");
        image::RgbImage::from_pixel(32, 24, image::Rgb([80, 90, 100]))
            .save(&p1)
            .unwrap();
        image::RgbImage::from_pixel(32, 24, image::Rgb([100, 90, 80]))
            .save(&p2)
            .unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(p1.clone()), &ctx);

        // Modify recipe without calling commit() (simulates uncommitted debounced drag).
        app.recipe.exposure = 1.35;
        assert_ne!(app.sidecar.active_recipe().exposure, 1.35);

        // Switching active photo must flush dirty edits to p1's sidecar first.
        app.set_active_photo(Some(p2.clone()), &ctx);
        assert!((load_sidecar(&p1).active_recipe().exposure - 1.35).abs() < 1e-4);

        // Modify p2 without committing, then invoke eframe::App::on_exit.
        app.recipe.contrast = 28.0;
        eframe::App::on_exit(app);
        assert!((load_sidecar(&p2).active_recipe().contrast - 28.0).abs() < 1e-4);
    });
}

#[test]
fn flush_catalog_if_dirty_runs_on_non_develop_modes_and_export_open() {
    test_app("flush_catalog_dirty_modes_export", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("FLUSH_A.png");
        image::RgbImage::from_pixel(32, 24, image::Rgb([110, 120, 130]))
            .save(&p1)
            .unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(p1), &ctx);
        app.set_mode(WorkspaceMode::Develop, &ctx);

        for target_mode in [
            WorkspaceMode::Map,
            WorkspaceMode::Print,
            WorkspaceMode::Book,
            WorkspaceMode::Slideshow,
            WorkspaceMode::People,
            WorkspaceMode::Compare,
            WorkspaceMode::Survey,
        ] {
            app.set_mode(WorkspaceMode::Develop, &ctx);
            app.catalog_dirty = true;
            app.set_mode(target_mode, &ctx);
            assert!(
                !app.catalog_dirty,
                "switching from Develop to {target_mode:?} must flush catalog_dirty"
            );
        }

        app.set_mode(WorkspaceMode::Develop, &ctx);
        app.catalog_dirty = true;
        app.open_export_scope(ExportScope::AllFiltered);
        assert!(
            !app.catalog_dirty,
            "open_export_scope(AllFiltered) must flush catalog_dirty"
        );

        app.catalog_dirty = true;
        app.open_web_gallery_dialog();
        assert!(
            !app.catalog_dirty,
            "open_web_gallery_dialog must flush catalog_dirty"
        );
    });
}

#[test]
fn failed_sidecar_save_preserves_dirty_state_blocks_switch_and_recovers_on_retry() {
    test_app("failed_save_recovery", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("FAIL_SAVE_1.png");
        let p2 = folder.join("FAIL_SAVE_2.png");
        image::RgbImage::from_pixel(16, 16, image::Rgb([100, 110, 120]))
            .save(&p1)
            .unwrap();
        image::RgbImage::from_pixel(16, 16, image::Rgb([120, 110, 100]))
            .save(&p2)
            .unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(p1.clone()), &ctx);
        assert!(!app.has_unsaved_sidecar_edits());

        // Deterministically block writing FAIL_SAVE_1.rawr.json by placing a directory at its path.
        let blocking_dir = folder.join("FAIL_SAVE_1.rawr.json");
        std::fs::create_dir(&blocking_dir).unwrap();

        app.recipe.exposure = 1.75;
        assert!(app.has_unsaved_sidecar_edits());

        // Attempting to switch photos MUST fail persistence, keep edits dirty & recoverable,
        // keep FAIL_SAVE_1 active, and keep self.error visible.
        assert!(!app.set_active_photo(Some(p2.clone()), &ctx));
        assert_eq!(app.selected.as_deref(), Some(p1.as_path()));
        assert!(app.has_unsaved_sidecar_edits());
        assert!((app.recipe.exposure - 1.75).abs() < 1e-4);
        assert!(app.error.is_some());

        // Also verify commit_with_label keeps sidecar_dirty = true when persist fails.
        app.commit_with_label("Exposure");
        assert!(app.sidecar_dirty);
        assert!(!app.set_active_photo(Some(p2.clone()), &ctx));
        assert_eq!(app.selected.as_deref(), Some(p1.as_path()));

        // Remove the write blocker and retry switching -> saves cleanly and switches!
        std::fs::remove_dir(&blocking_dir).unwrap();
        assert!(app.set_active_photo(Some(p2.clone()), &ctx));
        assert_eq!(app.selected.as_deref(), Some(p2.as_path()));
        assert!(!app.sidecar_dirty);

        let saved = load_sidecar(&p1);
        assert!((saved.active_recipe().exposure - 1.75).abs() < 1e-4);
    });
}

#[test]
fn same_photo_reselection_preserves_dirty_develop_and_compose_state() {
    test_app("same_photo_reselect", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("SAME_1.png");
        image::RgbImage::from_pixel(32, 24, image::Rgb([80, 90, 100]))
            .save(&p1)
            .unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(p1.clone()), &ctx);
        app.decoded = Some(Arc::new(generate_synthetic_bayer_raw(32, 24)));
        app.compose.set_base_rgba8(
            32,
            24,
            vec![128; 32 * 24 * 4],
            Some(p1.clone()),
            app.compose_base_revision,
        );
        app.compose.add_solid_fill_layer();
        app.recipe.exposure = 1.45;
        let session_before = app.photo_session_id;
        let layers_before = app.compose.doc.layers.len();

        // Re-selecting the already-active photo must be a no-op (preserving unsaved edits & Compose).
        assert!(app.set_active_photo(Some(p1.clone()), &ctx));
        assert_eq!(app.photo_session_id, session_before);
        assert!((app.recipe.exposure - 1.45).abs() < 1e-4);
        assert_eq!(app.compose.doc.layers.len(), layers_before);
        assert!(app.compose.has_unsaved_edits());
    });
}

#[test]
fn corrupt_sidecar_blocks_auto_overwrite_and_recovers_with_backup() {
    test_app("corrupt_sidecar_recovery", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("CORRUPT_1.png");
        let p2 = folder.join("CLEAN_2.png");
        image::RgbImage::from_pixel(16, 16, image::Rgb([100, 110, 120]))
            .save(&p1)
            .unwrap();
        image::RgbImage::from_pixel(16, 16, image::Rgb([120, 110, 100]))
            .save(&p2)
            .unwrap();

        let corrupt_raw = b"{not valid json \xff\xfe";
        let rawr_path = folder.join("CORRUPT_1.rawr.json");
        std::fs::write(&rawr_path, corrupt_raw).unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(p1.clone()), &ctx);
        assert!(app.sidecar_load_error.is_some());

        // Attempting to edit & switch must NOT silently overwrite the corrupt file.
        app.recipe.exposure = 0.85;
        assert!(!app.set_active_photo(Some(p2.clone()), &ctx));
        assert_eq!(app.selected.as_deref(), Some(p1.as_path()));
        assert_eq!(std::fs::read(&rawr_path).unwrap(), corrupt_raw);

        // Explicit recovery save backs up the corrupt file verbatim and writes the new sidecar.
        assert!(app.save_active_photo_edits_with_recovery());
        assert!(app.sidecar_load_error.is_none());
        assert!((load_sidecar(&p1).active_recipe().exposure - 0.85).abs() < 1e-4);
        let backups: Vec<_> = std::fs::read_dir(folder)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                    n.starts_with("CORRUPT_1.rawr.json.")
                        && n.contains(".corrupt.")
                        && n.ends_with(".bak")
                })
            })
            .collect();
        assert_eq!(backups.len(), 1);
        assert_eq!(std::fs::read(&backups[0]).unwrap(), corrupt_raw);
    });
}

#[test]
fn failed_photo_switch_keeps_selected_paths_consistent_and_quick_develop_tracks_dirty() {
    test_app("selection_and_quick_dev_dirty", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("SEL_1.png");
        let p2 = folder.join("SEL_2.png");
        image::RgbImage::from_pixel(16, 16, image::Rgb([90, 90, 90]))
            .save(&p1)
            .unwrap();
        image::RgbImage::from_pixel(16, 16, image::Rgb([130, 130, 130]))
            .save(&p2)
            .unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(p1.clone()), &ctx);
        app.selected_paths = [p1.clone()].into_iter().collect();

        // Block writes to p1's sidecar so Quick Develop & switching fail.
        let blocking_dir = folder.join("SEL_1.rawr.json");
        std::fs::create_dir(&blocking_dir).unwrap();

        app.apply_quick_develop(crate::library_view::QuickDevelopOp::ExposureDelta(0.5));
        assert!(
            app.sidecar_dirty,
            "failed Quick Develop save on active photo must keep sidecar_dirty = true"
        );
        assert!((app.recipe.exposure - 0.5).abs() < 1e-4);

        // Clicking p2 while p1 cannot save must keep BOTH selected AND selected_paths on p1.
        app.library_action(
            crate::library_view::LibraryAction {
                click_photo: Some((p2.clone(), false, false)),
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.selected.as_deref(), Some(p1.as_path()));
        assert!(app.selected_paths.contains(&p1));
        assert!(!app.selected_paths.contains(&p2));

        // Discarding unsaved edits switches to p2 and updates selected_paths consistently.
        app.discard_unsaved_edits_and_set_active_photo(Some(p2.clone()), &ctx);
        assert_eq!(app.selected.as_deref(), Some(p2.as_path()));
        assert!(app.selected_paths.contains(&p2));
        assert!(!app.selected_paths.contains(&p1));

        std::fs::remove_dir(&blocking_dir).unwrap();
    });
}

#[test]
fn failed_flush_blocks_test_raw_and_select_paths_without_mutating_selection() {
    test_app("failed_flush_blocks_test_raw_and_select", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("GUARD_A.png");
        let p2 = folder.join("GUARD_B.png");
        image::RgbImage::from_pixel(16, 16, image::Rgb([100, 100, 100]))
            .save(&p1)
            .unwrap();
        image::RgbImage::from_pixel(16, 16, image::Rgb([140, 140, 140]))
            .save(&p2)
            .unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(p1.clone()), &ctx);
        app.selected_paths = [p1.clone()].into_iter().collect();
        app.pending = None;

        // Block sidecar writes for p1 and dirty p1's recipe.
        let blocking_dir = folder.join("GUARD_A.rawr.json");
        std::fs::create_dir(&blocking_dir).unwrap();
        app.recipe.exposure = 0.75;
        app.sidecar_dirty = true;

        // 1. `test_raw` must NOT switch away from p1 or spawn a synthetic decode job.
        app.test_raw(&ctx);
        assert_eq!(app.selected.as_deref(), Some(p1.as_path()));
        assert!(
            app.pending.is_none(),
            "test_raw must not launch synthetic decode when active-photo flush fails"
        );
        assert!(app.selected_paths.contains(&p1));

        // 2. Bulk selection switch targeting p2 must keep both selected and selected_paths on p1.
        let next_sel = [p2.clone()].into_iter().collect();
        assert!(!app.set_active_photo_with_selection(Some(p2.clone()), next_sel, &ctx));
        assert_eq!(app.selected.as_deref(), Some(p1.as_path()));
        assert!(app.selected_paths.contains(&p1));
        assert!(!app.selected_paths.contains(&p2));

        // 3. Opening a different folder while active-photo flush fails must NOT mutate
        //    active folder, scope, or selection.
        let other_dir = folder.join("other_folder");
        std::fs::create_dir_all(&other_dir).unwrap();
        let active_folder_before = app
            .catalog
            .active_folder()
            .map(std::path::Path::to_path_buf);
        app.open(other_dir, &ctx);
        assert_eq!(
            app.catalog
                .active_folder()
                .map(std::path::Path::to_path_buf),
            active_folder_before,
            "open() must not switch active folder when active-photo flush fails"
        );
        assert_eq!(app.selected.as_deref(), Some(p1.as_path()));

        std::fs::remove_dir(&blocking_dir).unwrap();
    });
}
