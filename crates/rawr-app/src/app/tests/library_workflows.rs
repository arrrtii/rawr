use super::test_app;
use crate::batch_dialogs::CopyPasteAction;
use crate::library_view::{LibraryAction, QuickDevelopOp, WorkspaceMode};
use egui::Context;
use rawr_catalog::{CatalogScope, load_sidecar};
use rawr_core::{CopySyncMask, PickFlag};
use std::path::PathBuf;
use std::time::Duration;

#[test]
fn albums_smart_collections_stacks_and_metadata_workflow() {
    test_app("dam_workflow", |app, folder| {
        let ctx = Context::default();
        let a = folder.join("a_sunset.jpg");
        let b = folder.join("b_portrait.jpg");
        let c = folder.join("c_street.jpg");
        for p in [&a, &b, &c] {
            std::fs::write(p, []).unwrap();
        }

        app.open(folder.to_owned(), &ctx);
        assert_eq!(app.entries.len(), 3);
        assert_eq!(app.all_indexed_count, 3);
        assert!(
            app.smart_collections.len() >= 3,
            "seeded default smart albums should be present"
        );

        // Create an album and add 2 multi-selected photos
        app.library_action(
            LibraryAction {
                create_album: Some("Portfolio Picks".to_owned()),
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.albums.len(), 1);
        let album_id = app.albums[0].id;

        app.library_action(
            LibraryAction {
                add_to_album: Some((album_id, vec![a.clone(), b.clone()])),
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.albums[0].photo_count, 2);

        // Switch to Album scope -> sees only the 2 photos
        app.library_action(
            LibraryAction {
                set_scope: Some(CatalogScope::Album(album_id)),
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.entries.len(), 2);

        // Switch back to folder scope & update metadata/keywords on `a`
        app.library_action(
            LibraryAction {
                set_scope: Some(CatalogScope::Folder(folder.to_owned())),
                ..Default::default()
            },
            &ctx,
        );
        app.library_action(
            LibraryAction {
                update_metadata: Some((
                    a.clone(),
                    Some("Alpine Glow".to_owned()),
                    Some("Shot at dusk".to_owned()),
                    vec!["landscape".to_owned(), "golden hour".to_owned()],
                )),
                ..Default::default()
            },
            &ctx,
        );
        assert!(app.facets.keywords.contains(&"landscape".to_owned()));
        assert!(app.facets.keywords.contains(&"golden hour".to_owned()));
        let saved_a = load_sidecar(&a);
        assert_eq!(saved_a.curation.title.as_deref(), Some("Alpine Glow"));
        assert_eq!(saved_a.curation.caption.as_deref(), Some("Shot at dusk"));
        assert_eq!(
            saved_a.curation.keywords,
            vec!["landscape".to_owned(), "golden hour".to_owned()]
        );

        // Filter by keyword facet
        app.filter.keyword = Some("landscape".to_owned());
        app.library_action(
            LibraryAction {
                filter_changed: true,
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.entries.len(), 1);
        assert_eq!(app.entries[0].path, a);
        app.filter.keyword = None;
        app.filter_entries();

        // Rate `a` 5 stars and verify the seeded "5 Stars" smart collection scope matches it
        app.curate(Some(&a), |c| {
            c.rating = 5;
            c.flag = PickFlag::Picked;
        })
        .unwrap();
        let five_star_sc = app
            .smart_collections
            .iter()
            .find(|s| s.rule.min_rating == 5)
            .expect("seeded 5-star smart collection")
            .id;
        app.library_action(
            LibraryAction {
                set_scope: Some(CatalogScope::SmartCollection(five_star_sc)),
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.entries.len(), 1);
        assert_eq!(app.entries[0].path, a);

        // Return to folder scope, multi-select `a` & `b`, stack them, and test collapse/expand
        app.library_action(
            LibraryAction {
                set_scope: Some(CatalogScope::Folder(folder.to_owned())),
                ..Default::default()
            },
            &ctx,
        );
        app.library_action(
            LibraryAction {
                click_photo: Some((a.clone(), false, false)),
                ..Default::default()
            },
            &ctx,
        );
        app.library_action(
            LibraryAction {
                click_photo: Some((b.clone(), true, false)),
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.selected_paths.len(), 2);

        app.library_action(
            LibraryAction {
                stack_selected: true,
                ..Default::default()
            },
            &ctx,
        );
        // Collapsed by default: 3 photos with a 2-photo stack => 2 visible grid items
        assert_eq!(app.entries.len(), 2);
        let stack_id = app.entries[0].stack_id.expect("stack_id assigned");
        assert_eq!(app.entries[0].stack_count, 2);

        // Expand stack -> all 3 items visible
        app.library_action(
            LibraryAction {
                toggle_stack_expand: Some(stack_id),
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.entries.len(), 3);

        // Collapse again
        app.library_action(
            LibraryAction {
                toggle_stack_expand: Some(stack_id),
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.entries.len(), 2);
    });
}

#[test]
fn multi_select_copy_paste_survey_and_batch_rename_workflow() {
    test_app("batch_workflow", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("IMG_001.jpg");
        let p2 = folder.join("IMG_002.jpg");
        let p3 = folder.join("IMG_003.jpg");
        for p in [&p1, &p2, &p3] {
            std::fs::write(p, b"jpg").unwrap();
        }

        app.open(folder.to_owned(), &ctx);
        assert_eq!(app.entries.len(), 3);

        // Create album containing all 3 photos to verify batch rename preserves album links
        app.library_action(
            LibraryAction {
                create_album: Some("Trip".to_owned()),
                ..Default::default()
            },
            &ctx,
        );
        let album_id = app.albums[0].id;
        app.library_action(
            LibraryAction {
                add_to_album: Some((album_id, vec![p1.clone(), p2.clone(), p3.clone()])),
                ..Default::default()
            },
            &ctx,
        );

        // Edit p1: change exposure + straighten, then selective Copy (light only, no geometry)
        app.select(Some(p1.clone()), &ctx);
        app.recipe.exposure = 1.25;
        app.recipe.geometry.straighten_deg = 3.5;
        app.commit();

        let light_only = CopySyncMask {
            light: true,
            ..CopySyncMask::all_disabled()
        };
        app.handle_copy_paste_action(CopyPasteAction::Copy(light_only));

        // Shift-select p1..=p3 and paste selective mask to all selected photos
        app.library_action(
            LibraryAction {
                click_photo: Some((p1.clone(), false, false)),
                ..Default::default()
            },
            &ctx,
        );
        app.library_action(
            LibraryAction {
                click_photo: Some((p3.clone(), false, true)),
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.selected_paths.len(), 3);

        app.handle_copy_paste_action(CopyPasteAction::Paste(light_only));
        for p in [&p2, &p3] {
            let sc = load_sidecar(p);
            assert!((sc.active_recipe().exposure - 1.25).abs() < 1e-4);
            assert!((sc.active_recipe().geometry.straighten_deg).abs() < 1e-4);
        }

        // Enter Survey mode with the 3 selected photos and dismiss p2
        app.library_action(
            LibraryAction {
                open_survey_mode: true,
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.mode, WorkspaceMode::Survey);
        assert_eq!(app.survey_paths, vec![p1.clone(), p2.clone(), p3.clone()]);
        app.library_action(
            LibraryAction {
                remove_from_survey: Some(p2.clone()),
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.survey_paths, vec![p1.clone(), p3.clone()]);

        // Batch Rename all 3 selected photos and verify disk paths, selection, survey, & album
        app.mode = WorkspaceMode::Library;
        let targets = app.batch_rename_targets();
        assert_eq!(targets.len(), 3);
        let previews = rawr_catalog::preview_batch_rename(&targets, "Tokyo_{seq:04}", 1);
        assert!(previews.iter().all(|p| !p.conflict));
        app.execute_batch_rename_previews(&previews);
        super::wait_for_relocation(app, &ctx);
        assert!(app.error.is_none());

        let r1 = folder.join("Tokyo_0001.jpg");
        let r2 = folder.join("Tokyo_0002.jpg");
        let r3 = folder.join("Tokyo_0003.jpg");
        assert!(r1.exists() && r2.exists() && r3.exists());
        assert!(!p1.exists() && !p2.exists() && !p3.exists());
        assert_eq!(app.survey_paths, vec![r1.clone(), r3.clone()]);
        assert!(app.selected_paths.contains(&r1));
        assert!(app.selected_paths.contains(&r2));
        assert!(app.selected_paths.contains(&r3));

        // Album membership preserved across rename
        app.library_action(
            LibraryAction {
                set_scope: Some(CatalogScope::Album(album_id)),
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.entries.len(), 3);
        assert!(app.entries.iter().any(|e| e.path == r1));
        assert!(app.entries.iter().any(|e| e.path == r3));
    });
}

#[test]
fn library_quick_develop_multi_select_updates_all_selected_sidecars() {
    test_app("quick_develop", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("QD_001.jpg");
        let p2 = folder.join("QD_002.jpg");
        let p3 = folder.join("QD_003.jpg");
        for p in [&p1, &p2, &p3] {
            std::fs::write(p, b"jpg").unwrap();
        }

        app.open(folder.to_owned(), &ctx);
        assert_eq!(app.mode, WorkspaceMode::Library);

        // Multi-select p1 and p2 (leave p3 unselected)
        app.library_action(
            LibraryAction {
                click_photo: Some((p1.clone(), false, false)),
                ..Default::default()
            },
            &ctx,
        );
        app.library_action(
            LibraryAction {
                click_photo: Some((p2.clone(), true, false)),
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.selected_paths.len(), 2);

        // Exposure +1/3 EV across multi-selection
        app.library_action(
            LibraryAction {
                quick_develop: Some(QuickDevelopOp::ExposureDelta(1.0 / 3.0)),
                ..Default::default()
            },
            &ctx,
        );
        assert!((load_sidecar(&p1).active_recipe().exposure - 1.0 / 3.0).abs() < 1e-4);
        assert!((load_sidecar(&p2).active_recipe().exposure - 1.0 / 3.0).abs() < 1e-4);
        assert!((load_sidecar(&p3).active_recipe().exposure).abs() < 1e-4);
        assert!((app.recipe.exposure - 1.0 / 3.0).abs() < 1e-4);
        assert_eq!(app.history.entries().len(), app.history_labels.len());

        // Toggle B&W + Temp nudge across multi-selection
        app.library_action(
            LibraryAction {
                quick_develop: Some(QuickDevelopOp::ToggleBw),
                ..Default::default()
            },
            &ctx,
        );
        app.library_action(
            LibraryAction {
                quick_develop: Some(QuickDevelopOp::TempDelta(12.0)),
                ..Default::default()
            },
            &ctx,
        );
        assert!(load_sidecar(&p1).active_recipe().bw.enabled);
        assert!(load_sidecar(&p2).active_recipe().bw.enabled);
        assert!((load_sidecar(&p1).active_recipe().temperature - 12.0).abs() < 1e-4);
        assert!((load_sidecar(&p2).active_recipe().temperature - 12.0).abs() < 1e-4);
        assert!(!load_sidecar(&p3).active_recipe().bw.enabled);

        // Auto Tone across multi-selection
        app.library_action(
            LibraryAction {
                quick_develop: Some(QuickDevelopOp::AutoTone),
                ..Default::default()
            },
            &ctx,
        );
        assert!(load_sidecar(&p1).active_recipe().contrast >= 10.0);
        assert!(load_sidecar(&p2).active_recipe().contrast >= 10.0);

        // Reset All across multi-selection
        app.library_action(
            LibraryAction {
                quick_develop: Some(QuickDevelopOp::ResetAll),
                ..Default::default()
            },
            &ctx,
        );
        assert!(load_sidecar(&p1).active_recipe().is_neutral());
        assert!(load_sidecar(&p2).active_recipe().is_neutral());
        assert!(app.recipe.is_neutral());
    });
}

#[test]
fn studio_workflow_smart_previews_auto_stack_keywords_focus_cull_and_duplicates() {
    test_app("studio_workflow", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("BURST_001.png");
        let p2 = folder.join("BURST_002.png");
        let p3 = folder.join("BLUR_003.png");

        // p1 & p2 are identical sharp high-contrast checkerboards (visual duplicates);
        // p3 is a flat smooth low-contrast frame (blurry).
        let sharp = image::RgbImage::from_fn(96, 96, |x, y| {
            if ((x / 4) + (y / 4)) % 2 == 0 {
                image::Rgb([240, 240, 240])
            } else {
                image::Rgb([20, 20, 20])
            }
        });
        let flat = image::RgbImage::from_fn(96, 96, |_, _| image::Rgb([128, 128, 128]));
        sharp.save(&p1).unwrap();
        sharp.save(&p2).unwrap();
        flat.save(&p3).unwrap();

        app.open(folder.to_owned(), &ctx);
        assert_eq!(app.entries.len(), 3);

        // 1. Disk subfolder creation, rename, and folder sync
        app.library_action(
            LibraryAction {
                create_subfolder: Some("Selects".to_owned()),
                ..Default::default()
            },
            &ctx,
        );
        let selects_dir = folder.join("Selects");
        assert!(selects_dir.is_dir());

        app.library_action(
            LibraryAction {
                rename_subfolder: Some((selects_dir.clone(), "Finals".to_owned())),
                ..Default::default()
            },
            &ctx,
        );
        super::wait_for_relocation(app, &ctx);
        let finals_dir = folder.join("Finals");
        assert!(finals_dir.is_dir() && !selects_dir.exists());

        app.library_action(
            LibraryAction {
                sync_active_folder: true,
                ..Default::default()
            },
            &ctx,
        );
        for _ in 0..100 {
            app.poll(&ctx);
            if app.pending_fs_rescan.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(app.pending_fs_rescan.is_none());
        assert!(
            app.status_banner
                .as_deref()
                .is_some_and(|s| s.contains("Synced folder"))
        );

        // 2. Hierarchical keyword tagging + keyword tree + filter toggle
        app.select(Some(p1.clone()), &ctx);
        app.library_action(
            LibraryAction {
                apply_keyword_slot: Some("Nature > Mountains".to_owned()),
                ..Default::default()
            },
            &ctx,
        );
        assert!(!app.keyword_tree.is_empty());
        assert_eq!(app.keyword_tree[0].name, "Nature");

        app.library_action(
            LibraryAction {
                filter_keyword_path: Some("Nature > Mountains".to_owned()),
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.entries.len(), 1);
        assert_eq!(app.entries[0].path, p1);
        // Toggle off keyword filter
        app.library_action(
            LibraryAction {
                filter_keyword_path: Some("Nature > Mountains".to_owned()),
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.entries.len(), 3);

        // 3. Smart Previews: build proxy, delete master on disk, verify offline editing resolves proxy
        app.library_action(
            LibraryAction {
                build_smart_previews: Some(vec![p1.clone()]),
                ..Default::default()
            },
            &ctx,
        );
        for _ in 0..100 {
            app.poll(&ctx);
            if app.pending_smart_preview_build.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(app.pending_smart_preview_build.is_none());
        assert!(app.catalog.has_smart_preview(&p1));
        let saved_sp_entry = app.entries.iter().find(|e| e.path == p1).unwrap();
        assert!(saved_sp_entry.has_smart_preview);

        // Remove master file from disk and ensure Develop decodes offline Smart Preview
        std::fs::remove_file(&p1).unwrap();
        let resolved = app.catalog.resolve_editable_path(&p1);
        assert!(resolved.as_ref().is_some_and(|(_, is_proxy)| *is_proxy));
        app.select(Some(p1.clone()), &ctx);
        app.set_mode(WorkspaceMode::Develop, &ctx);
        assert_eq!(
            app.status_banner.as_deref(),
            Some("Editing offline Smart Preview")
        );
        for _ in 0..80 {
            app.poll(&ctx);
            if app.decoded.is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(app.decoded.is_some());
        // Restore p1 on disk and re-sync folder for subsequent culling & duplicate checks.
        // Drain any watcher-triggered rescan spawned after removing/restoring p1 so a
        // concurrent background scan cannot race with `sync_folder` via `DbError::StaleScan`.
        sharp.save(&p1).unwrap();
        for _ in 0..80 {
            app.poll(&ctx);
            if app.pending_fs_rescan.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        let mut synced = false;
        for _ in 0..10 {
            match app.catalog.sync_folder(folder) {
                Ok(_) => {
                    synced = true;
                    break;
                }
                Err(rawr_catalog::DbError::StaleScan) => {
                    std::thread::sleep(Duration::from_millis(20));
                    app.poll(&ctx);
                }
                Err(err) => panic!("sync_folder failed unexpectedly: {err}"),
            }
        }
        assert!(synced, "sync_folder did not settle after StaleScan retries");
        app.refresh();
        app.set_mode(WorkspaceMode::Library, &ctx);

        // 4. Auto-Stack by capture time (all 3 created within 1 second -> 1 stack)
        app.library_action(
            LibraryAction {
                open_auto_stack_dialog: true,
                ..Default::default()
            },
            &ctx,
        );
        assert!(app.auto_stack_dialog.open);
        let stacks = app
            .catalog
            .auto_stack_by_capture_time(&app.all, 10)
            .unwrap();
        assert!(stacks >= 1);
        app.refresh();
        // Unstack so all 3 entries are visible for focus cull & duplicate finder
        let all_paths: Vec<PathBuf> = app.all.iter().map(|e| e.path.clone()).collect();
        app.catalog.unstack_photos(&all_paths).unwrap();
        app.refresh();
        assert_eq!(app.entries.len(), 3);

        // 5. AI Focus / Blink Culling
        app.library_action(
            LibraryAction {
                run_ai_focus_cull: true,
                ..Default::default()
            },
            &ctx,
        );
        for _ in 0..100 {
            app.poll(&ctx);
            if app.pending_focus_cull.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(app.pending_focus_cull.is_none());
        assert!(app.ai_cull_dialog.open);
        assert_eq!(app.ai_cull_dialog.focus_entries.len(), 3);
        let sharp_score = app
            .ai_cull_dialog
            .focus_entries
            .iter()
            .find(|e| e.path == p1)
            .unwrap()
            .focus_score;
        let flat_entry = app
            .ai_cull_dialog
            .focus_entries
            .iter()
            .find(|e| e.path == p3)
            .unwrap();
        assert!(sharp_score > flat_entry.focus_score);
        assert!(flat_entry.is_blurry);

        // 6. Visual Duplicate Finder (p1 & p2 share identical dHash)
        app.library_action(
            LibraryAction {
                run_duplicate_finder: true,
                ..Default::default()
            },
            &ctx,
        );
        for _ in 0..100 {
            app.poll(&ctx);
            if app.pending_duplicate_scan.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(app.pending_duplicate_scan.is_none());
        assert!(app.ai_cull_dialog.open);
        assert!(
            app.ai_cull_dialog
                .duplicate_groups
                .iter()
                .any(|g| g.contains(&p1) && g.contains(&p2)),
            "expected p1 & p2 to be grouped as visual duplicates, got {:?}",
            app.ai_cull_dialog.duplicate_groups
        );
    });
}

#[test]
fn quick_collection_toggle_shortcuts_and_filter_lock() {
    test_app("quick_collection_and_filter_lock", |app, folder| {
        let ctx = Context::default();
        let sub = folder.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        let p1 = folder.join("QC_01.png");
        let p2 = folder.join("QC_02.png");
        let p3 = sub.join("SUB_01.png");
        let img = image::RgbImage::from_pixel(16, 16, image::Rgb([110, 130, 150]));
        img.save(&p1).unwrap();
        img.save(&p2).unwrap();
        img.save(&p3).unwrap();

        app.open(folder.to_owned(), &ctx);
        assert_eq!(app.library_view_state.quick_collection_count, 0);

        // Toggle Quick Collection via LibraryAction
        app.library_action(
            LibraryAction {
                toggle_quick_collection: Some(p1.clone()),
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.library_view_state.quick_collection_count, 1);
        assert!(load_sidecar(&p1).curation.in_quick_collection);

        // Switch to QuickCollection scope
        app.library_action(
            LibraryAction {
                set_scope: Some(CatalogScope::QuickCollection),
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.scope, CatalogScope::QuickCollection);
        assert_eq!(app.entries.len(), 1);
        assert_eq!(app.entries[0].path, p1);
        assert_eq!(app.filmstrip_scope_label(), "Quick Collection");

        // Clear Quick Collection clears both SQLite and sidecar
        app.library_action(
            LibraryAction {
                clear_quick_collection: true,
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.library_view_state.quick_collection_count, 0);
        assert!(!load_sidecar(&p1).curation.in_quick_collection);

        // Filter Lock preserves CatalogFilter across folder navigation
        app.filter.min_rating = 4;
        app.filter.flag = Some(PickFlag::Picked);
        app.library_view_state.filter_locked = true;
        app.open(sub.clone(), &ctx);
        assert_eq!(app.filter.min_rating, 4);
        assert_eq!(app.filter.flag, Some(PickFlag::Picked));

        // Unlocking filter restores normal reset on folder navigation
        app.library_view_state.filter_locked = false;
        app.open(folder.to_owned(), &ctx);
        assert_eq!(app.filter.min_rating, 0);
        assert_eq!(app.filter.flag, None);
    });
}

#[test]
fn relocation_worker_rejects_overlap_and_remaps_metadata_and_swap_prefetch() {
    use std::sync::Arc;
    test_app("worker-swap", |app, folder| {
        let ctx = Context::default();
        let a = folder.join("A.png");
        let b = folder.join("B.png");
        image::RgbImage::from_pixel(8, 8, image::Rgb([10, 0, 0]))
            .save(&a)
            .unwrap();
        image::RgbImage::from_pixel(8, 8, image::Rgb([20, 0, 0]))
            .save(&b)
            .unwrap();
        app.open(folder.to_owned(), &ctx);
        app.select(Some(a.clone()), &ctx);
        app.metadata_panel_state.loaded_path = Some(a.clone());
        app.recipe.exposure = 1.5;
        let prefetch = |app: &crate::app::RawrApp, p: &std::path::Path| {
            app.catalog.prefetcher().insert(
                p.to_owned(),
                Arc::new(rawr_decode::generate_synthetic_bayer_raw(8, 8)),
            );
        };
        prefetch(app, &a);
        prefetch(app, &b);
        let swap = [(&a, &b), (&b, &a)].map(|(old, new)| rawr_catalog::BatchRenamePreview {
            old_name: old.file_name().unwrap().to_string_lossy().to_string(),
            new_name: new.file_name().unwrap().to_string_lossy().to_string(),
            old_path: old.clone(),
            new_path: new.clone(),
            conflict: false,
        });
        let lock = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(app.catalog.cache_root().join("catalog_relocation.lock"))
            .unwrap();
        lock.lock().unwrap();
        app.execute_batch_rename_previews(&swap);
        assert!(app.pending_relocation.is_some());
        assert_eq!(load_sidecar(&a).active_recipe().exposure, 1.5);
        app.execute_batch_rename_previews(&swap);
        assert!(app.error.is_some());
        app.poll(&ctx);
        assert_eq!(app.selected.as_ref(), Some(&a));
        drop(lock);
        super::wait_for_relocation(app, &ctx);
        assert!(app.catalog.prefetcher().get(&a).is_none());
        assert!(app.catalog.prefetcher().get(&b).is_none());
        assert_eq!(app.selected.as_ref(), Some(&b));
        assert_eq!(app.metadata_panel_state.loaded_path.as_ref(), Some(&b));
        let dir = folder.join("dest");
        let new = dir.join("B.png");
        prefetch(app, &b);
        prefetch(app, &new);
        app.move_photos_to_dest(std::slice::from_ref(&b), &dir, &ctx);
        super::wait_for_relocation(app, &ctx);
        assert!(app.catalog.prefetcher().get(&b).is_none());
        assert!(app.catalog.prefetcher().get(&new).is_none());
        assert_eq!(app.metadata_panel_state.loaded_path.as_ref(), Some(&new));
        prefetch(app, &new);
        app.library_action(
            LibraryAction {
                rename_subfolder: Some((dir, "final".into())),
                ..Default::default()
            },
            &ctx,
        );
        super::wait_for_relocation(app, &ctx);
        let final_path = folder.join("final/B.png");
        assert!(app.catalog.prefetcher().get(&new).is_none());
        assert_eq!(
            app.metadata_panel_state.loaded_path.as_ref(),
            Some(&final_path)
        );
        assert_eq!(load_sidecar(&final_path).active_recipe().exposure, 1.5);
    });
}

#[test]
fn cancel_during_relocation_lock_wait_leaves_files_untouched() {
    test_app("worker-cancel", |app, folder| {
        let ctx = Context::default();
        let photo = folder.join("A.png");
        image::RgbImage::new(8, 8).save(&photo).unwrap();
        app.open(folder.to_owned(), &ctx);
        let lock = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(app.catalog.cache_root().join("catalog_relocation.lock"))
            .unwrap();
        lock.lock().unwrap();
        app.move_photos_to_dest(std::slice::from_ref(&photo), &folder.join("dest"), &ctx);
        app.cancel_relocation();
        super::wait_for_relocation(app, &ctx);
        assert!(photo.exists());
        assert!(!folder.join("dest/A.png").exists());
        assert!(
            app.status_banner
                .as_deref()
                .is_some_and(|s| s.contains("cancelled"))
        );
    });
}

#[test]
fn move_import_flushes_active_edits_and_reconciles_session_before_followup_save() {
    test_app("move-import-session", |app, folder| {
        let ctx = Context::default();
        let photo = folder.join("A.png");
        let dest = folder.join("dest");
        image::RgbImage::new(16, 16)
            .save(folder.join("000.png"))
            .unwrap();
        image::RgbImage::new(16, 16).save(&photo).unwrap();
        app.open(folder.to_owned(), &ctx);
        app.select(Some(photo.clone()), &ctx);
        app.metadata_panel_state.loaded_path = Some(photo.clone());
        let img = rawr_decode::generate_synthetic_bayer_raw(16, 16);
        let old = app.save_ai_layer_cache("denoise", &img).unwrap();
        app.sidecar.ai_enhance.denoise_cache_file = Some(old.clone());
        app.sidecar.ai_enhance.denoise_enabled = true;
        app.recipe.exposure = 1.25;
        app.import_dialog.candidates = rawr_catalog::scan_ingest_candidates(folder, false, None);
        app.import_dialog.options.source_dir = folder.to_owned();
        app.import_dialog.options.dest_dir = dest.clone();
        app.import_dialog.options.mode = rawr_catalog::IngestMode::Move;
        app.import_dialog.options.organization = rawr_catalog::FolderOrganization::Flat;
        app.start_import(&ctx);
        super::wait_for_relocation(app, &ctx);
        let new = dest.join("A.png");
        assert!(dest.join("000.png").is_file());
        assert_eq!(app.catalog.active_folder(), Some(dest.as_path()));
        assert_eq!(app.selected.as_ref(), Some(&new));
        assert_eq!(app.metadata_panel_state.loaded_path.as_ref(), Some(&new));
        assert_eq!(app.recipe.exposure, 1.25);
        assert!(!app.ai_cache_dir.join(old).exists());
        app.recipe.exposure = 2.0;
        app.persist_sidecar_if_dirty().unwrap();
        let doc = load_sidecar(&new);
        assert_eq!(doc.active_recipe().exposure, 2.0);
        assert!(
            app.ai_cache_dir
                .join(doc.ai_enhance.denoise_cache_file.unwrap())
                .is_file()
        );
        assert!(!photo.with_extension("rawr.json").exists());
    });
}
