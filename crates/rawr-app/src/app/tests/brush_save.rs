use super::{RawrApp, test_app};
use egui::Context;
use rawr_catalog::{CatalogFilter, load_sidecar};
use rawr_core::{BrushDab, LocalMask, MaskCombineOp, SubMask};
use std::fs;
use std::time::{Duration, Instant};

fn extend_brush(app: &mut RawrApp, x: f32) {
    if app.recipe.masks.is_empty() {
        app.recipe.masks.push(LocalMask {
            sub_masks: vec![SubMask::Brush {
                dabs: Vec::new(),
                auto_mask: false,
                op: MaskCombineOp::Add,
            }],
            ..Default::default()
        });
    }
    let SubMask::Brush { dabs, .. } = &mut app.recipe.masks[0].sub_masks[0] else {
        panic!("missing brush")
    };
    dabs.push(BrushDab {
        pos: [x, 0.4],
        radius: 0.1,
        feather: 0.6,
        flow: 0.9,
    });
}

fn wait_for_brush_save(app: &mut RawrApp, ctx: &Context) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while app.pending_brush_save.is_some() {
        assert!(Instant::now() < deadline, "brush save timed out");
        app.poll_brush_save(ctx);
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn rapid_strokes_save_the_latest_commit_without_saving_a_live_drag() {
    test_app("brush_coalesce", |app, folder| {
        let ctx = Context::default();
        let photo = folder.join("mask.jpg");
        fs::write(&photo, []).unwrap();
        app.open(folder.to_owned(), &ctx);
        let history_len = app.history_labels.len();
        // Leave the first reply unconsumed so all later strokes overlap it
        // deterministically, even when the temporary disk is very fast.
        for x in [0.1, 0.2, 0.3] {
            extend_brush(app, x);
            app.commit_interactive_mask(&ctx, None);
            assert!(app.pending_brush_save.is_some());
            assert!(app.sidecar_dirty);
        }
        let committed = app.recipe.clone();
        assert_eq!(app.history_labels.len(), history_len + 3);
        extend_brush(app, 0.4);
        let dragging = app.recipe.clone();
        wait_for_brush_save(app, &ctx);
        assert!(app.error.is_none(), "{:?}", app.error);
        assert!(!app.sidecar_dirty);
        assert!(app.has_unsaved_sidecar_edits());
        assert_eq!(app.recipe, dragging);
        assert_eq!(app.sidecar.active_recipe(), &committed);
        assert_eq!(load_sidecar(&photo).active_recipe(), &committed);
        assert!(folder.join("mask.xmp").is_file());
        assert!(app.entries[0].is_edited);
        let entries = app
            .catalog
            .db()
            .query_folder(folder, &CatalogFilter::default())
            .unwrap();
        assert!(entries[0].is_edited);

        app.commit_interactive_mask(&ctx, None);
        wait_for_brush_save(app, &ctx);
        assert!(!app.has_unsaved_sidecar_edits());
        assert_eq!(load_sidecar(&photo).active_recipe(), &dragging);
    });
}

#[test]
fn switching_photos_and_exiting_drain_the_latest_strokes() {
    test_app("brush_transition", |app, folder| {
        let ctx = Context::default();
        let a = folder.join("a.jpg");
        let b = folder.join("b.jpg");
        fs::write(&a, []).unwrap();
        fs::write(&b, []).unwrap();
        app.open(folder.to_owned(), &ctx);
        extend_brush(app, 0.1);
        app.commit_interactive_mask(&ctx, None);
        extend_brush(app, 0.2);
        app.commit_interactive_mask(&ctx, None);
        let first = app.recipe.clone();
        assert!(app.set_active_photo(Some(b.clone()), &ctx));
        assert!(app.pending_brush_save.is_none());
        assert_eq!(load_sidecar(&a).active_recipe(), &first);
        assert!(app.recipe.masks.is_empty());

        extend_brush(app, 0.6);
        app.commit_interactive_mask(&ctx, None);
        let second = app.recipe.clone();
        eframe::App::on_exit(app);
        assert!(app.pending_brush_save.is_none());
        assert!(!app.has_unsaved_sidecar_edits());
        assert_eq!(load_sidecar(&a).active_recipe(), &first);
        assert_eq!(load_sidecar(&b).active_recipe(), &second);
    });
}

#[test]
fn failed_brush_write_preserves_damaged_json_and_blocks_switch_until_retry() {
    test_app("brush_failed", |app, folder| {
        let ctx = Context::default();
        let photo = folder.join("damaged.jpg");
        fs::write(&photo, []).unwrap();
        app.open(folder.to_owned(), &ctx);
        // Damage introduced after loading must also be caught by the worker.
        let json = folder.join("damaged.rawr.json");
        let damaged = b"{bad json";
        fs::write(&json, damaged).unwrap();
        extend_brush(app, 0.5);
        app.commit_interactive_mask(&ctx, None);
        assert!(app.pending_brush_save.is_some());
        wait_for_brush_save(app, &ctx);
        assert!(app.error.is_some());
        assert!(app.has_unsaved_sidecar_edits());
        assert!(!app.set_active_photo(None, &ctx));
        assert_eq!(app.selected.as_ref(), Some(&photo));
        assert_eq!(fs::read(&json).unwrap(), damaged);
        let expected = app.recipe.clone();
        fs::remove_file(&json).unwrap();
        assert!(app.set_active_photo(None, &ctx));
        assert_eq!(load_sidecar(&photo).active_recipe(), &expected);
    });
}

#[test]
fn brush_save_stays_dirty_if_only_xmp_fails_and_retries_the_full_save() {
    test_app("brush_xmp", |app, folder| {
        let ctx = Context::default();
        let photo = folder.join("partial.jpg");
        fs::write(&photo, []).unwrap();
        app.open(folder.to_owned(), &ctx);
        let xmp = folder.join("partial.xmp");
        fs::create_dir(&xmp).unwrap();
        extend_brush(app, 0.3);
        app.commit_interactive_mask(&ctx, None);
        wait_for_brush_save(app, &ctx);
        assert!(app.has_unsaved_sidecar_edits());
        assert!(app.error.is_some());
        assert!(folder.join("partial.rawr.json").is_file());

        fs::remove_dir(&xmp).unwrap();
        app.persist_sidecar_if_dirty().unwrap();
        assert!(!app.has_unsaved_sidecar_edits());
        assert_eq!(load_sidecar(&photo).active_recipe(), &app.recipe);
        assert!(xmp.is_file());
    });
}

#[test]
fn newer_metadata_and_batch_operations_cannot_be_overwritten_by_a_brush_save() {
    test_app("brush_metadata", |app, folder| {
        let ctx = Context::default();
        let photo = folder.join("updated.jpg");
        fs::write(&photo, []).unwrap();
        app.open(folder.to_owned(), &ctx);
        extend_brush(app, 0.1);
        app.commit_interactive_mask(&ctx, None);
        app.curate(None, |curation| curation.rating = 4).unwrap();
        assert!(app.pending_brush_save.is_none());
        let saved = load_sidecar(&photo);
        assert_eq!(saved.curation.rating, 4);
        assert_eq!(saved.active_recipe(), &app.recipe);

        for x in [0.2, 0.3] {
            extend_brush(app, x);
            app.commit_interactive_mask(&ctx, None);
        }
        assert!(app.can_start_batch_denoise());
        assert!(app.pending_brush_save.is_none());
        let saved = load_sidecar(&photo);
        assert_eq!(saved.curation.rating, 4);
        assert_eq!(saved.active_recipe(), &app.recipe);
    });
}
