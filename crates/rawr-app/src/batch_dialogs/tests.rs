use super::{
    AiCullResultsDialogState, AutoStackDialogState, BatchRenameDialogState, CopyPasteDialogState,
    FocusCullEntry, SmartCollectionDialogState, TetherSetupDialogState,
};
use crate::i18n::tr;
use crate::theme;
use egui::Vec2;
use rawr_catalog::{CatalogEntry, SmartCollection, SmartCollectionRule};
use rawr_core::{ColorLabel, CopySyncMask, PickFlag};
use std::path::PathBuf;

fn sample_entry(name: &str) -> CatalogEntry {
    CatalogEntry {
        path: PathBuf::from(format!("C:/Photos/{name}")),
        folder: PathBuf::from("C:/Photos"),
        file_name: name.to_owned(),
        file_size: 24_000_000,
        mtime_unix: 1_755_172_800,
        rating: 4,
        flag: PickFlag::Picked,
        color_label: ColorLabel::Blue,
        is_edited: true,
        camera_model: Some("Sony A7RV".to_owned()),
        lens: Some("FE 35mm F1.4 GM".to_owned()),
        iso: Some(400),
        aperture: Some(2.0),
        focal_mm: Some(35.0),
        shutter: Some("1/500".to_owned()),
        capture_date: Some("2026-12-25".to_owned()),
        keywords: vec!["street".to_owned()],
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
    }
}

#[test]
fn batch_dialogs_layout_cleanly_headless() {
    let ctx = egui::Context::default();
    theme::apply_darkroom_theme(&ctx);

    let mut copy_dlg = CopyPasteDialogState::new();
    copy_dlg.open_sync(CopySyncMask::default(), 5, "Selected Photos".to_owned());

    let mut rename_dlg = BatchRenameDialogState::new();
    rename_dlg.open_dialog();
    let entries = vec![sample_entry("DSC0001.ARW"), sample_entry("DSC0002.ARW")];

    let mut smart_dlg = SmartCollectionDialogState::new();
    smart_dlg.open_edit(&SmartCollection {
        id: 7,
        name: "High ISO Picks".to_owned(),
        rule: SmartCollectionRule {
            min_rating: 3,
            flag: Some(PickFlag::Picked),
            color_label: Some(ColorLabel::Green),
            edited_only: true,
            camera_contains: Some("Sony".to_owned()),
            lens_contains: Some("35mm".to_owned()),
            keyword: Some("street".to_owned()),
            min_iso: Some(800),
            max_iso: Some(12800),
        },
        photo_count: 4,
    });

    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            Vec2::new(1280.0, 800.0),
        )),
        ..Default::default()
    };

    let mut output = ctx.run_ui(raw_input, |ui| {
        let ctx = ui.ctx().clone();
        assert!(copy_dlg.show(&ctx).is_none());
        assert!(rename_dlg.show(&ctx, &entries).is_none());
        assert!(smart_dlg.show(&ctx).is_none());
    });
    assert!(!output.shapes.is_empty());
    output.textures_delta.clear();
}

#[test]
fn empty_cull_reports_keep_the_requested_mode_in_every_language() {
    let ctx = egui::Context::default();
    crate::i18n::install_fonts(&ctx, "en");
    let mut dialog = AiCullResultsDialogState::new();
    let render = |dialog: &mut AiCullResultsDialogState| {
        let mut output = ctx.run_ui(Default::default(), |ui| {
            dialog.show(ui.ctx());
        });
        output.textures_delta.clear();
        output.shapes
    };
    dialog.open_duplicate_results(Vec::new());
    // Let egui measure the window before checking its visible contents.
    render(&mut dialog);
    for language in &crate::i18n::LANGUAGES {
        crate::i18n::select(Some(language.code));
        for duplicates in [true, false] {
            let (title, empty) = if duplicates {
                dialog.open_duplicate_results(Vec::new());
                (
                    "Duplicate & Similar Photo Groups",
                    "No duplicate or burst-similar groups were detected.",
                )
            } else {
                dialog.open_focus_results(Vec::new());
                (
                    "AI Focus & Blink Analysis",
                    "No focus analysis entries available.",
                )
            };
            let shapes = render(&mut dialog);
            for expected in [tr(title), tr(empty)] {
                let found = shapes.iter().any(|clipped| {
                    matches!(&clipped.shape, egui::Shape::Text(text) if text.galley.text() == expected)
                });
                assert!(found, "{} missing {expected}", language.code);
            }
        }
    }
    crate::i18n::select(Some("en"));
}

#[test]
fn studio_modals_render_cleanly_headless() {
    let ctx = egui::Context::default();
    theme::apply_darkroom_theme(&ctx);

    let mut auto_stack = AutoStackDialogState::new();
    auto_stack.open_dialog();
    assert_eq!(auto_stack.max_gap_secs, 5);

    let mut focus_dlg = AiCullResultsDialogState::new();
    focus_dlg.open_focus_results(vec![
        FocusCullEntry {
            path: PathBuf::from("C:/Photos/DSC0001.ARW"),
            file_name: "DSC0001.ARW".to_owned(),
            focus_score: 92.4,
            is_blurry: false,
            possible_blink: false,
        },
        FocusCullEntry {
            path: PathBuf::from("C:/Photos/DSC0002.ARW"),
            file_name: "DSC0002.ARW".to_owned(),
            focus_score: 18.2,
            is_blurry: true,
            possible_blink: true,
        },
    ]);

    let mut dup_dlg = AiCullResultsDialogState::new();
    dup_dlg.open_duplicate_results(vec![vec![
        PathBuf::from("C:/Photos/DSC0003.ARW"),
        PathBuf::from("C:/Photos/DSC0004.ARW"),
    ]]);

    let mut tether_dlg = TetherSetupDialogState::new();
    tether_dlg.open_with_dir(Some(PathBuf::from("C:/Shoots/Tether")));
    assert_eq!(tether_dlg.session_name, "Studio Session");
    assert!(tether_dlg.auto_develop);

    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            Vec2::new(1280.0, 800.0),
        )),
        ..Default::default()
    };

    let mut out1 = ctx.run_ui(raw_input.clone(), |ui| {
        let ctx = ui.ctx().clone();
        assert!(auto_stack.show(&ctx, 12).is_none());
        assert!(focus_dlg.show(&ctx).is_none());
        assert!(tether_dlg.show(&ctx).is_none());
    });
    assert!(!out1.shapes.is_empty());
    out1.textures_delta.clear();

    // Render duplicate-group mode separately so both AI Cull modes are exercised
    let mut out2 = ctx.run_ui(raw_input, |ui| {
        let ctx = ui.ctx().clone();
        assert!(dup_dlg.show(&ctx).is_none());
    });
    assert!(!out2.shapes.is_empty());
    out2.textures_delta.clear();
}

#[test]
fn batch_rename_caches_preview_until_inputs_change_and_virtualizes_large_list() {
    let ctx = egui::Context::default();
    theme::apply_darkroom_theme(&ctx);
    let wait_preview = |dlg: &mut BatchRenameDialogState| {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while dlg.pending_preview.is_some() && std::time::Instant::now() < deadline {
            dlg.poll_pending_preview(&ctx);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(
            dlg.pending_preview.is_none(),
            "batch rename preview worker timed out"
        );
    };

    let mut dlg = BatchRenameDialogState::new();
    dlg.open_dialog();
    let entries: Vec<CatalogEntry> = (0..1200)
        .map(|i| sample_entry(&format!("DSC_{i:04}.ARW")))
        .collect();

    dlg.refresh_previews_if_needed(&ctx, &entries);
    wait_preview(&mut dlg);
    let first_key = dlg.cached_key.clone().expect("cache populated");
    assert_eq!(dlg.cached_previews.len(), 1200);
    assert!(dlg.cached_previews[0].new_name.contains("0001"));

    // Re-running with identical inputs keeps the exact same cache key without respawning.
    dlg.refresh_previews_if_needed(&ctx, &entries);
    assert!(dlg.pending_preview.is_none());
    assert_eq!(dlg.cached_key, Some(first_key.clone()));

    // Changing start_seq invalidates the cache and updates sequence numbers.
    dlg.start_seq = 50;
    dlg.refresh_previews_if_needed(&ctx, &entries);
    wait_preview(&mut dlg);
    assert_ne!(dlg.cached_key, Some(first_key));
    assert!(dlg.cached_previews[0].new_name.contains("0050"));

    // Changing entry mtime_unix invalidates the cache key.
    let before_mtime_key = dlg.cached_key.clone();
    let mut updated_entries = entries.clone();
    updated_entries[0].mtime_unix += 10;
    dlg.refresh_previews_if_needed(&ctx, &updated_entries);
    wait_preview(&mut dlg);
    assert_ne!(dlg.cached_key, before_mtime_key);

    // Headless virtualized render of 1,200 rows completes cleanly.
    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            Vec2::new(1280.0, 800.0),
        )),
        ..Default::default()
    };
    let mut out = ctx.run_ui(raw_input, |ui| {
        let ctx = ui.ctx().clone();
        assert!(dlg.show(&ctx, &updated_entries).is_none());
    });
    assert!(!out.shapes.is_empty());
    out.textures_delta.clear();
}
