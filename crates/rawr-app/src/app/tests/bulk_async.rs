use super::test_app;
use crate::app::types::{BulkEditOutcome, FaceScanResult};
use crate::batch_dialogs::FocusCullEntry;
use crate::develop_panel::DevelopPanelOutput;
use crate::library_view::LibraryAction;
use crate::modules_view::FaceClusterPreview;
use egui::Context;
use rawr_catalog::{CatalogScope, load_sidecar};
use rawr_core::CopySyncMask;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

#[test]
fn scope_session_id_drops_stale_background_scan_results() {
    test_app("scope_session_stale_scans", |app, folder| {
        let ctx = Context::default();
        let dir_a = folder.join("folder_a");
        let dir_b = folder.join("folder_b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        let photo_a = dir_a.join("A.png");
        let photo_b = dir_b.join("B.png");
        image::RgbImage::from_pixel(32, 32, image::Rgb([120, 140, 160]))
            .save(&photo_a)
            .unwrap();
        image::RgbImage::from_pixel(32, 32, image::Rgb([60, 80, 100]))
            .save(&photo_b)
            .unwrap();

        app.open(dir_a.clone(), &ctx);
        let old_sid = app.scope_session_id;

        // 1. Switching folders bumps scope_session_id and cancels active scans.
        let (face_tx, face_rx) = mpsc::channel();
        let (focus_tx, focus_rx) = mpsc::channel();
        let (dup_tx, dup_rx) = mpsc::channel();
        app.pending_face_scan = Some((old_sid, face_rx));
        app.people_state.scanning = true;
        app.pending_focus_cull = Some((old_sid, focus_rx));
        app.pending_duplicate_scan = Some((old_sid, dup_rx));

        app.open(dir_b.clone(), &ctx);
        assert!(app.scope_session_id > old_sid);
        assert!(app.pending_face_scan.is_none());
        assert!(app.pending_focus_cull.is_none());
        assert!(app.pending_duplicate_scan.is_none());
        assert!(!app.people_state.scanning);

        // 2. Even if stale-tagged receivers are still polled after a session bump,
        //    poll() must drop their completions without mutating UI state.
        let (stale_face_tx, stale_face_rx) = mpsc::channel();
        let (stale_focus_tx, stale_focus_rx) = mpsc::channel();
        let (stale_dup_tx, stale_dup_rx) = mpsc::channel();
        stale_face_tx
            .send(FaceScanResult {
                clusters: vec![FaceClusterPreview {
                    photos: vec![(photo_a.clone(), [0.1, 0.1, 0.4, 0.4])],
                    name_input: String::new(),
                }],
                face_count: 1,
                active_engine: Some("StaleEngine"),
            })
            .unwrap();
        stale_focus_tx
            .send(vec![FocusCullEntry {
                path: photo_a.clone(),
                file_name: "A.png".to_owned(),
                focus_score: 0.1,
                is_blurry: true,
                possible_blink: false,
            }])
            .unwrap();
        stale_dup_tx.send(vec![vec![photo_a.clone()]]).unwrap();
        drop((face_tx, focus_tx, dup_tx));

        app.pending_face_scan = Some((old_sid, stale_face_rx));
        app.pending_focus_cull = Some((old_sid, stale_focus_rx));
        app.pending_duplicate_scan = Some((old_sid, stale_dup_rx));
        app.poll(&ctx);

        assert!(app.pending_face_scan.is_none());
        assert!(app.pending_focus_cull.is_none());
        assert!(app.pending_duplicate_scan.is_none());
        assert!(
            app.people_state.clusters.is_empty(),
            "stale face scan must not populate people_state.clusters"
        );
        assert!(
            !app.ai_cull_dialog.open,
            "stale focus cull or duplicate scan must not open ai_cull_dialog"
        );
    });
}

#[test]
fn bulk_edit_over_threshold_runs_asynchronously_and_refreshes() {
    test_app("bulk_edit_async_over_20", |app, folder| {
        let ctx = Context::default();
        let mut paths = Vec::new();
        for i in 0..22 {
            let p = folder.join(format!("BULK_{i:02}.png"));
            image::RgbImage::from_pixel(16, 16, image::Rgb([80, 90, 100]))
                .save(&p)
                .unwrap();
            paths.push(p);
        }

        app.open(folder.to_owned(), &ctx);
        app.selected_paths = paths.iter().cloned().collect();
        app.select(Some(paths[0].clone()), &ctx);
        app.selected_paths = paths.iter().cloned().collect();

        app.curate_selected(|c| c.rating = 5);
        assert!(
            app.pending_bulk_edit.is_some(),
            "mutating > 20 photos must offload to pending_bulk_edit"
        );
        assert!(
            app.status_banner
                .as_deref()
                .is_some_and(|s| s.contains("Updating 22 photos"))
        );

        for _ in 0..200 {
            app.poll(&ctx);
            if app.pending_bulk_edit.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(app.pending_bulk_edit.is_none());
        assert!(
            app.entries.iter().all(|e| e.rating == 5),
            "all 22 photos must reflect rating 5 after bulk edit completes"
        );
    });
}

#[test]
fn bulk_edit_persists_active_synchronously_reloads_switched_target_and_preserves_dirty_flag() {
    test_app("bulk_edit_active_and_dirty_flag", |app, folder| {
        let ctx = Context::default();
        let folder_a = folder.join("folder_a");
        let folder_b = folder.join("folder_b");
        std::fs::create_dir_all(&folder_a).unwrap();
        std::fs::create_dir_all(&folder_b).unwrap();

        let mut paths = Vec::new();
        for i in 0..22 {
            let p = folder_a.join(format!("BULK_R3_{i:02}.png"));
            image::RgbImage::from_pixel(16, 16, image::Rgb([70, 80, 90]))
                .save(&p)
                .unwrap();
            paths.push(p);
        }
        let b0 = folder_b.join("B_00.png");
        image::RgbImage::from_pixel(16, 16, image::Rgb([90, 80, 70]))
            .save(&b0)
            .unwrap();

        app.open(folder_a.clone(), &ctx);
        app.select(Some(paths[0].clone()), &ctx);
        app.selected_paths = paths.iter().cloned().collect();

        // Active photo p0 must be persisted synchronously before background edit finishes,
        // and a follow-up edit to p0 must NOT be clobbered by the background thread.
        app.curate_selected(|c| c.rating = 5);
        assert!(app.pending_bulk_edit.is_some());
        assert_eq!(load_sidecar(&paths[0]).curation.rating, 5);

        // Follow-up edit on active photo p0 while bulk edit is still in flight.
        app.curate(None, |c| c.rating = 3).unwrap();
        assert_eq!(load_sidecar(&paths[0]).curation.rating, 3);

        for _ in 0..200 {
            app.poll(&ctx);
            if app.pending_bulk_edit.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(app.pending_bulk_edit.is_none());
        assert_eq!(
            load_sidecar(&paths[0]).curation.rating,
            3,
            "background bulk edit must not clobber follow-up UI edits on active photo"
        );
        assert!(
            paths[1..]
                .iter()
                .all(|p| load_sidecar(p).curation.rating == 5),
            "non-active targets must still receive rating 5"
        );

        // Switched-to target reload: simulate switching to paths[5] while a bulk recipe edit
        // modifies paths[5] on disk; poll() must reload sidecar/recipe/history/gpu_dirty.
        app.select(Some(paths[5].clone()), &ctx);
        app.gpu_dirty = false;
        let mut updated_doc = load_sidecar(&paths[5]);
        updated_doc.active_recipe_mut().exposure = 1.25;
        app.catalog
            .persist_sidecar(&paths[5], &updated_doc)
            .unwrap();
        let (tx, rx) = mpsc::channel();
        tx.send(BulkEditOutcome {
            summary: "Bulk recipe test".to_owned(),
            first_error: None,
            modified_paths: vec![paths[5].clone()],
        })
        .unwrap();
        app.pending_bulk_edit = Some(crate::app::types::PendingBulkEdit {
            scope_session_id: app.scope_session_id,
            targets: std::collections::HashSet::new(),
            rx,
        });
        app.poll(&ctx);
        assert!(app.pending_bulk_edit.is_none());
        assert!((app.recipe.exposure - 1.25).abs() < 1e-4);
        assert!((app.sidecar.active_recipe().exposure - 1.25).abs() < 1e-4);
        assert!(app.gpu_dirty);
        assert!(app.history.can_undo());

        // Switching to Folder B: a stale bulk edit finishing from Folder A must NOT swallow
        // Folder B's legitimate FS watcher dirty flag.
        app.open(folder_b.clone(), &ctx);
        let old_sid = app.scope_session_id - 1;
        let _ = app.catalog.take_fs_dirty();
        let woken = Arc::new(AtomicBool::new(false));
        let woken_cb = Arc::clone(&woken);
        app.catalog.set_fs_wake_callback(Some(Arc::new(move || {
            woken_cb.store(true, Ordering::Release);
        })));
        app.fs_wake_registered = true;
        image::RgbImage::from_pixel(16, 16, image::Rgb([120, 110, 100]))
            .save(folder_b.join("B_01.png"))
            .unwrap();
        for _ in 0..200 {
            if woken.load(Ordering::Acquire) {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(
            woken.load(Ordering::Acquire),
            "FS watcher should signal dirty for new file in Folder B"
        );

        let (tx_stale, rx_stale) = mpsc::channel();
        tx_stale
            .send(BulkEditOutcome {
                summary: "Stale Folder A bulk edit".to_owned(),
                first_error: None,
                modified_paths: vec![paths[1].clone()],
            })
            .unwrap();
        app.pending_bulk_edit = Some(crate::app::types::PendingBulkEdit {
            scope_session_id: old_sid,
            targets: std::collections::HashSet::new(),
            rx: rx_stale,
        });
        app.poll(&ctx);
        assert!(app.pending_bulk_edit.is_none());
        assert!(
            app.catalog.take_fs_dirty(),
            "stale bulk edit from Folder A must not swallow Folder B's fs_dirty flag"
        );
    });
}

#[test]
fn bulk_sync_folder_keyword_and_metadata_preset_offload_over_threshold() {
    test_app("bulk_sync_kw_meta_offload", |app, folder| {
        let ctx = Context::default();
        let mut paths = Vec::new();
        for i in 0..22 {
            let p = folder.join(format!("OFFLOAD_{i:02}.png"));
            image::RgbImage::from_pixel(16, 16, image::Rgb([60, 70, 80]))
                .save(&p)
                .unwrap();
            paths.push(p);
        }

        app.open(folder.to_owned(), &ctx);
        app.select(Some(paths[0].clone()), &ctx);
        app.selected_paths = paths.iter().cloned().collect();

        // 1. apply_keyword_to_selection > threshold
        app.apply_keyword_to_selection("Landscape");
        assert!(
            app.pending_bulk_edit.is_some(),
            "keyword tagging > 20 photos must offload to pending_bulk_edit"
        );
        assert!(
            load_sidecar(&paths[0])
                .curation
                .keywords
                .iter()
                .any(|k| k == "Landscape"),
            "active photo must be tagged synchronously"
        );
        for _ in 0..200 {
            app.poll(&ctx);
            if app.pending_bulk_edit.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(app.pending_bulk_edit.is_none());
        assert!(
            paths.iter().all(|p| {
                load_sidecar(p)
                    .curation
                    .keywords
                    .iter()
                    .any(|k| k == "Landscape")
            }),
            "all 22 photos must receive the bulk keyword"
        );

        // 2. apply_metadata_preset_to_selection > threshold
        let preset = rawr_core::MetadataPreset {
            id: "studio".to_owned(),
            name: "Studio Preset".to_owned(),
            creator: "Jane Doe".to_owned(),
            copyright: "2026 Studio".to_owned(),
            caption_prefix: String::new(),
            keywords: vec!["Studio".to_owned()],
        };
        app.selected_paths = paths.iter().cloned().collect();
        app.apply_metadata_preset_to_selection(&preset);
        assert!(
            app.pending_bulk_edit.is_some(),
            "metadata preset > 20 photos must offload to pending_bulk_edit"
        );
        assert_eq!(
            load_sidecar(&paths[0]).curation.creator.as_deref(),
            Some("Jane Doe")
        );
        for _ in 0..200 {
            app.poll(&ctx);
            if app.pending_bulk_edit.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(app.pending_bulk_edit.is_none());
        assert!(
            paths
                .iter()
                .all(|p| load_sidecar(p).curation.creator.as_deref() == Some("Jane Doe")),
            "all 22 photos must receive the metadata preset"
        );

        // 3. sync_folder_targets > threshold
        app.recipe.exposure = 0.75;
        app.clipboard_mask = CopySyncMask::default();
        app.sync_folder_targets(paths[1..].to_vec());
        assert!(
            app.pending_bulk_edit.is_some(),
            "sync_folder > 20 photos must offload to pending_bulk_edit"
        );
        for _ in 0..200 {
            app.poll(&ctx);
            if app.pending_bulk_edit.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(app.pending_bulk_edit.is_none());
        assert!(
            paths[1..]
                .iter()
                .all(|p| (load_sidecar(p).active_recipe().exposure - 0.75).abs() < 1e-4),
            "all 21 synced photos must receive exposure 0.75"
        );
    });
}

#[test]
fn open_with_include_subfolders_offloads_scan_and_guards_double_launches() {
    test_app("open_subfolders_and_guards", |app, folder| {
        let ctx = Context::default();
        let sub = folder.join("nested");
        std::fs::create_dir_all(&sub).unwrap();
        let top_photo = folder.join("TOP.png");
        let sub_photo = sub.join("NESTED.png");
        image::RgbImage::from_pixel(16, 16, image::Rgb([80, 90, 100]))
            .save(&top_photo)
            .unwrap();
        image::RgbImage::from_pixel(16, 16, image::Rgb([100, 90, 80]))
            .save(&sub_photo)
            .unwrap();

        // open() with include_subfolders=true offloads recursive scan to pending_fs_rescan.
        app.include_subfolders = true;
        app.open(folder.to_owned(), &ctx);
        assert!(
            app.pending_fs_rescan.is_some(),
            "open() with include_subfolders must spawn background fs rescan"
        );
        assert_eq!(app.scope, CatalogScope::FolderRecursive(folder.to_owned()));

        // Low #1 guard: sync_active_folder while scan in progress must not replace it.
        app.library_action(
            LibraryAction {
                sync_active_folder: true,
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(
            app.status_banner.as_deref(),
            Some("Folder scan already in progress...")
        );

        for _ in 0..200 {
            app.poll(&ctx);
            if app.pending_fs_rescan.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(app.pending_fs_rescan.is_none());
        assert_eq!(
            app.entries.len(),
            2,
            "background recursive scan must index both top-level and nested photos"
        );

        // Low #2 guard: save_enhanced_dng_requested while export in progress must bail
        // BEFORE opening any native file dialog.
        let (_dng_tx, dng_rx) = mpsc::channel();
        app.pending_dng_export = Some(dng_rx);
        app.panel_action(
            DevelopPanelOutput {
                save_enhanced_dng_requested: true,
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(
            app.status_banner.as_deref(),
            Some("Enhanced DNG export already in progress...")
        );
    });
}
