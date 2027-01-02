//! Comprehensive tests for History Branches, cross-branch copying, selective undo,
//! crash-safe corrupt-store preservation, async GPU preview rendering, and `RawrApp` flows.

use super::super::tests::test_app;
use super::model::{NodeKind, PhotoBranchStore, SidecarLink};
use super::preview::{CompareSlot, PreviewPairRequest, PreviewWorker, recipe_fingerprint};
use super::recipe_diff::{AdjustmentKey, copy_selected_adjustments, diff_recipes};
use super::selective_undo::{ConflictKind, SelectiveUndoPolicy, plan_selective_undo};
use super::store::{
    CorruptKind, StoreLoadOutcome, load_photo_store, load_store_at_path, quarantine_corrupt_store,
    save_photo_store, store_path_for_photo, validate_store_filename,
};
use super::ui::{CompareTarget, UiAction, UiTab};
use egui::{Context, RawInput};
use rawr_catalog::load_sidecar;
use rawr_core::{
    AiMaskSource, CameraProfileId, EditRecipe, LocalMask, MaskCombineOp, SidecarDocument, Snapshot,
    SubMask,
};
use rawr_decode::generate_synthetic_bayer_raw;
use rawr_optics::LensDatabase;
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

fn recipe_with_exposure(exp: f32) -> EditRecipe {
    EditRecipe {
        exposure: exp,
        ..Default::default()
    }
}

fn make_mask(id: &str, name: &str, exp: f32, ai: bool) -> LocalMask {
    let sub_masks = if ai {
        vec![SubMask::Raster {
            label: name.to_owned(),
            width: 4,
            height: 4,
            alpha_r8: vec![255; 16],
            op: MaskCombineOp::Add,
            source: Some(AiMaskSource::Target {
                target_id: "sky".to_owned(),
            }),
            depth_selection: None,
            subject_edges: None,
        }]
    } else {
        vec![SubMask::LinearGradient {
            start: [0.0, 0.0],
            end: [0.0, 1.0],
            op: MaskCombineOp::Add,
        }]
    };
    LocalMask {
        id: id.to_owned(),
        name: name.to_owned(),
        enabled: true,
        inverted: false,
        opacity: 1.0,
        sub_masks,
        sub_mask_inverted: Vec::new(),
        raster_feather: 0.0,
        raster_expand: 0.0,
        auto_group: None,
        ai_stale: false,
        base_adjustments: None,
        adjustments: rawr_core::LocalAdjustments {
            exposure: exp,
            ..Default::default()
        },
    }
}

fn wait_for_history_load(app: &mut super::super::RawrApp, ctx: &Context) {
    let deadline = Instant::now() + Duration::from_secs(15);
    while app.history_branches.store.is_none() && Instant::now() < deadline {
        let mut out = ctx.run_ui(RawInput::default(), |ui| {
            app.show_history_branches(ui.ctx());
        });
        out.textures_delta.clear();
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        app.history_branches.store.is_some(),
        "history branches store did not finish loading: {:?}",
        app.history_branches.error
    );
}

#[test]
fn named_branch_from_earlier_edit_persists_roundtrip_and_builds_topological_layout() {
    let tmp = tempfile::tempdir().unwrap();
    let photo = tmp.path().join("portrait.arw");
    std::fs::write(&photo, b"raw-stub").unwrap();
    let store_dir = tmp.path().join("history_branches");

    let r0 = EditRecipe::default();
    let r1 = EditRecipe {
        exposure: 0.5,
        ..r0.clone()
    };
    let r2 = EditRecipe {
        contrast: 22.0,
        ..r1.clone()
    };
    let r3 = EditRecipe {
        temperature: 18.0,
        ..r2.clone()
    };

    let entries = vec![r0, r1.clone(), r2, r3.clone()];
    let labels = vec![
        "Initial Open".to_owned(),
        "Exposure +0.50".to_owned(),
        "Contrast +22".to_owned(),
        "Temp +18".to_owned(),
    ];

    let mut store = PhotoBranchStore::from_session_history(
        "portrait.arw".to_owned(),
        &entries,
        &labels,
        3,
        &SidecarDocument::default(),
        100,
    );
    let step1_id = store.nodes[1].id;
    let cool_id = store
        .fork_branch(
            step1_id,
            "Cool Editorial",
            SidecarLink::None,
            "Cool grade",
            101,
        )
        .unwrap();
    let cool_r1 = EditRecipe {
        temperature: -24.0,
        ..r1
    };
    let cool_r2 = EditRecipe {
        effects: rawr_core::EffectsSettings {
            vignette_amount: -18.0,
            ..Default::default()
        },
        ..cool_r1.clone()
    };
    store
        .append_node(&cool_id, "Temp -24", cool_r1, NodeKind::Edit, 102)
        .unwrap();
    store
        .append_node(
            &cool_id,
            "Vignette -18",
            cool_r2.clone(),
            NodeKind::Edit,
            103,
        )
        .unwrap();

    // Master remains intact, Cool Editorial diverges cleanly from step 1.
    let master_head = store.branch("main").unwrap().head_node_id;
    let cool_head = store.branch(&cool_id).unwrap().head_node_id;
    assert_eq!(store.node(master_head).unwrap().recipe, r3);
    assert_eq!(store.node(cool_head).unwrap().recipe, cool_r2);
    assert_eq!(store.lineage_ids(master_head).len(), 4);
    assert_eq!(store.lineage_ids(cool_head).len(), 4);

    // Visual graph layout must place every child strictly above its parent.
    let layout = store.build_graph_layout();
    assert_eq!(layout.rows.len(), store.nodes.len());
    assert_eq!(layout.lane_count, 2);
    for (row_idx, row) in layout.rows.iter().enumerate() {
        if let Some(parent_row) = row.parent_row_idx {
            assert!(
                parent_row > row_idx,
                "parent row {parent_row} must appear below child row {row_idx}"
            );
        }
    }

    // Round-trip save & reload through app-owned per-photo store.
    save_photo_store(&store_dir, &photo, &store, false).unwrap();
    match load_photo_store(&store_dir, &photo) {
        StoreLoadOutcome::Loaded(reloaded) => assert_eq!(*reloaded, store),
        other => panic!("expected Loaded store, got {other:?}"),
    }
}

#[test]
fn delete_branch_protects_last_branch_and_prunes_orphaned_nodes() {
    let entries = vec![
        EditRecipe::default(),
        recipe_with_exposure(0.5),
        EditRecipe {
            exposure: 0.5,
            contrast: 20.0,
            ..Default::default()
        },
    ];
    let labels = vec![
        "Initial Open".to_owned(),
        "Exposure +0.50".to_owned(),
        "Contrast +20".to_owned(),
    ];
    let mut store = PhotoBranchStore::from_session_history(
        "test.dng".to_owned(),
        &entries,
        &labels,
        2,
        &SidecarDocument::default(),
        10,
    );
    assert!(store.delete_branch("main").is_err());

    let fork_id = store
        .fork_branch(store.nodes[1].id, "Experiment", SidecarLink::None, "", 11)
        .unwrap();
    store
        .append_node(
            &fork_id,
            "Temp +40",
            EditRecipe {
                exposure: 0.5,
                temperature: 40.0,
                ..Default::default()
            },
            NodeKind::Edit,
            12,
        )
        .unwrap();
    assert_eq!(store.nodes.len(), 4);
    store.active_branch_id = fork_id.clone();

    let next_active = store.delete_branch(&fork_id).unwrap();
    assert_eq!(next_active, "main");
    assert_eq!(store.branches.len(), 1);
    assert_eq!(store.nodes.len(), 3);
    store.validate().unwrap();
}

#[test]
fn copy_individual_adjustments_between_branches_preserves_unselected_edits_and_marks_ai_stale() {
    let mut branch_a = EditRecipe {
        exposure: 0.25,
        temperature: -12.0,
        contrast: 15.0,
        masks: vec![
            make_mask("m_sky", "Sky", -0.4, true),
            make_mask("m_fg", "Foreground", 0.3, false),
        ],
        ..Default::default()
    };
    branch_a.hsl.luminance[5] = -10.0;

    let mut branch_b = EditRecipe {
        exposure: 1.10,
        temperature: 35.0,
        contrast: -5.0,
        masks: vec![
            make_mask("m_sky", "Sky", -0.9, true),
            make_mask("m_subject", "Subject", 0.5, false),
        ],
        ..Default::default()
    };
    branch_b.hsl.luminance[5] = -35.0;
    branch_b.geometry.crop_rect = [0.1, 0.1, 0.9, 0.9];

    let diffs = diff_recipes(&branch_a, &branch_b);
    assert!(diffs.iter().any(|d| d.key == AdjustmentKey::Exposure));
    assert!(diffs.iter().any(|d| d.key == AdjustmentKey::HslLuma(5)));
    assert!(
        diffs
            .iter()
            .any(|d| d.key == AdjustmentKey::LocalMaskById("m_subject".to_owned()))
    );

    let selected: HashSet<AdjustmentKey> = [
        AdjustmentKey::Exposure,
        AdjustmentKey::HslLuma(5),
        AdjustmentKey::LocalMaskById("m_subject".to_owned()),
    ]
    .into_iter()
    .collect();
    let merged = copy_selected_adjustments(&branch_b, &branch_a, &selected);
    assert!((merged.exposure - 1.10).abs() < 1e-4);
    assert!((merged.hsl.luminance[5] - (-35.0)).abs() < 1e-4);
    assert!((merged.temperature - (-12.0)).abs() < 1e-4);
    assert!((merged.contrast - 15.0).abs() < 1e-4);
    assert_eq!(merged.masks.len(), 3);
    assert!(!merged.masks[0].ai_stale);

    // Copying geometry must mark AI masks stale while leaving non-AI masks clean.
    let geom_only: HashSet<AdjustmentKey> = [AdjustmentKey::CropRect].into_iter().collect();
    let cropped = copy_selected_adjustments(&branch_b, &branch_a, &geom_only);
    assert_eq!(cropped.geometry.crop_rect, [0.1, 0.1, 0.9, 0.9]);
    assert!(cropped.masks[0].ai_stale);
    assert!(!cropped.masks[1].ai_stale);
}

#[test]
fn selective_undo_retains_later_edits_replays_scalar_deltas_and_handles_conflicts() {
    let r0 = EditRecipe::default();
    let r1 = EditRecipe {
        exposure: 0.50,
        camera_profile: CameraProfileId::FujiVelvia,
        masks: vec![make_mask("m1", "Sky", -0.5, false)],
        ..r0.clone()
    };
    let r2 = EditRecipe {
        contrast: 25.0,
        masks: vec![
            make_mask("m1", "Sky", -0.5, false),
            make_mask("m2", "Subject", 0.4, false),
        ],
        ..r1.clone()
    };
    let r3 = EditRecipe {
        exposure: 0.85, // Later +0.35 nudge on top of Step 1's +0.50
        camera_profile: CameraProfileId::FujiAcros,
        temperature: 14.0,
        ..r2.clone()
    };

    let entries = vec![r0, r1, r2, r3];
    let labels = vec![
        "Initial Open".to_owned(),
        "Exposure + Velvia + Sky".to_owned(),
        "Contrast + Subject".to_owned(),
        "Nudge Exposure + Acros + Temp".to_owned(),
    ];
    let store = PhotoBranchStore::from_session_history(
        "street.raf".to_owned(),
        &entries,
        &labels,
        3,
        &SidecarDocument::default(),
        200,
    );
    let head_id = store.active_branch().unwrap().head_node_id;
    let step1_id = store.nodes[1].id;
    let lineage = store.lineage_nodes(head_id);

    // 1. Default ReplayDeltasKeepLater policy:
    //    - Exposure subtracts Step 1's +0.50 while keeping Step 3's +0.35 => +0.35
    //    - CameraProfile was overwritten in Step 3 => stays FujiAcros (SupersededByLaterEdit)
    //    - Mask m1 untouched after Step 1 => removed cleanly; Mask m2 retained!
    //    - Contrast (+25) and Temperature (+14) from later steps retained untouched!
    let plan = plan_selective_undo(
        &lineage,
        step1_id,
        SelectiveUndoPolicy::ReplayDeltasKeepLater,
        None,
    )
    .unwrap();
    assert_eq!(plan.later_step_count, 2);
    assert!((plan.proposed_recipe.exposure - 0.35).abs() < 1e-4);
    assert!((plan.proposed_recipe.contrast - 25.0).abs() < 1e-4);
    assert!((plan.proposed_recipe.temperature - 14.0).abs() < 1e-4);
    assert_eq!(
        plan.proposed_recipe.camera_profile,
        CameraProfileId::FujiAcros
    );
    assert_eq!(plan.proposed_recipe.masks.len(), 1);
    assert_eq!(plan.proposed_recipe.masks[0].id, "m2");
    assert!(plan.items.iter().any(|i| {
        i.key == AdjustmentKey::Exposure && matches!(i.conflict, ConflictKind::AdjustedDelta { .. })
    }));
    assert!(plan.items.iter().any(|i| {
        i.key == AdjustmentKey::CameraProfile && i.conflict == ConflictKind::SupersededByLaterEdit
    }));

    // 2. ForceRevertSuperseded reverts Exposure to 0.0 and CameraProfile to AdobeColor,
    //    still preserving unrelated later edits (Contrast, Temp, Mask m2).
    let forced = plan_selective_undo(
        &lineage,
        step1_id,
        SelectiveUndoPolicy::ForceRevertSuperseded,
        None,
    )
    .unwrap();
    assert!((forced.proposed_recipe.exposure - 0.0).abs() < 1e-4);
    assert_eq!(
        forced.proposed_recipe.camera_profile,
        CameraProfileId::AdobeColor
    );
    assert!((forced.proposed_recipe.contrast - 25.0).abs() < 1e-4);
    assert_eq!(forced.proposed_recipe.masks.len(), 1);
    assert_eq!(forced.proposed_recipe.masks[0].id, "m2");

    // 3. Partial subset selective undo: undo ONLY Mask m1 from Step 1.
    let only_m1: HashSet<AdjustmentKey> = [AdjustmentKey::LocalMaskById("m1".to_owned())]
        .into_iter()
        .collect();
    let partial = plan_selective_undo(
        &lineage,
        step1_id,
        SelectiveUndoPolicy::ReplayDeltasKeepLater,
        Some(&only_m1),
    )
    .unwrap();
    assert!((partial.proposed_recipe.exposure - 0.85).abs() < 1e-4);
    assert_eq!(partial.proposed_recipe.masks.len(), 1);
    assert_eq!(partial.proposed_recipe.masks[0].id, "m2");
}

#[test]
fn corrupt_malformed_cyclic_and_future_version_stores_preserve_disk_bytes_until_quarantined() {
    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("history_branches");
    std::fs::create_dir_all(&store_dir).unwrap();
    let photo = tmp.path().join("landscape.cr3");
    std::fs::write(&photo, b"raw").unwrap();
    let target = store_path_for_photo(&store_dir, &photo).unwrap();

    // Missing file is distinct from corrupt.
    assert!(matches!(
        load_photo_store(&store_dir, &photo),
        StoreLoadOutcome::Missing
    ));

    // Malformed JSON is never silently overwritten when blocked.
    let bad_json = b"{ invalid json !!!";
    std::fs::write(&target, bad_json).unwrap();
    match load_store_at_path(&target) {
        StoreLoadOutcome::Corrupt(notice) => {
            assert_eq!(notice.kind, CorruptKind::Malformed);
            assert!(notice.can_quarantine);
        }
        other => panic!("expected Corrupt(Malformed), got {other:?}"),
    }
    let fresh = PhotoBranchStore::from_session_history(
        "landscape.cr3".to_owned(),
        &[EditRecipe::default()],
        &["Initial Open".to_owned()],
        0,
        &SidecarDocument::default(),
        1,
    );
    assert!(save_photo_store(&store_dir, &photo, &fresh, true).is_err());
    assert_eq!(std::fs::read(&target).unwrap(), bad_json);

    // Future schema version reports UnsupportedVersion(99) explicitly.
    let future_bytes = br#"{"schema_version": 99, "future_only_field": [1, 2, 3]}"#;
    std::fs::write(&target, future_bytes).unwrap();
    match load_store_at_path(&target) {
        StoreLoadOutcome::Corrupt(notice) => {
            assert_eq!(notice.kind, CorruptKind::UnsupportedVersion(99));
        }
        other => panic!("expected Corrupt(UnsupportedVersion(99)), got {other:?}"),
    }

    // Cyclic parent graph is rejected during validation.
    let cyclic = serde_json::json!({
        "schema_version": 1,
        "photo_name": "landscape.cr3",
        "next_node_id": 3,
        "active_branch_id": "main",
        "branches": [{
            "id": "main",
            "name": "Master",
            "head_node_id": 1,
            "fork_node_id": 1
        }],
        "nodes": [
            {"id": 1, "parent_id": 2, "label": "A", "recipe": {}},
            {"id": 2, "parent_id": 1, "label": "B", "recipe": {}}
        ]
    });
    let cyclic_bytes = serde_json::to_vec(&cyclic).unwrap();
    std::fs::write(&target, &cyclic_bytes).unwrap();
    assert!(matches!(
        load_store_at_path(&target),
        StoreLoadOutcome::Corrupt(n) if n.kind == CorruptKind::Malformed
    ));

    // Explicit quarantine backs up damaged file durably before removing active target.
    let backup = quarantine_corrupt_store(&store_dir, &target)
        .unwrap()
        .expect("backup created");
    assert!(!target.exists());
    assert_eq!(std::fs::read(&backup).unwrap(), cyclic_bytes);

    // Path safety checks reject traversal / outside paths.
    assert!(validate_store_filename("../escape.rawrhist.json").is_err());
    assert!(validate_store_filename("hb_short.rawrhist.json").is_err());
    let outside = tmp.path().join("outside.rawrhist.json");
    std::fs::write(&outside, b"{}").unwrap();
    assert!(quarantine_corrupt_store(&store_dir, &outside).is_err());
    assert!(outside.exists());
}

#[test]
fn preview_worker_renders_distinct_branches_and_cancels_cleanly() {
    let ctx = Context::default();
    let decoded = Arc::new(generate_synthetic_bayer_raw(64, 48));
    let lens_db = Arc::new(LensDatabase::with_builtin_profiles());
    let workers = Arc::new(AtomicUsize::new(0));

    let dark = recipe_with_exposure(-1.5);
    let bright = recipe_with_exposure(1.5);
    let dark_fp = recipe_fingerprint(&dark, 128);
    let bright_fp = recipe_fingerprint(&bright, 128);
    assert_ne!(dark_fp, bright_fp);
    assert_ne!(dark_fp, recipe_fingerprint(&dark, 256));

    let worker = PreviewWorker::spawn(7, decoded, lens_db, None, &workers, &ctx).unwrap();
    let gen_id = worker
        .request(PreviewPairRequest {
            photo_session_id: 7,
            max_edge: 128,
            left: Some((dark_fp, dark)),
            right: Some((bright_fp, bright)),
        })
        .unwrap();

    let force_fallback =
        std::env::var_os("RAWR_FORCE_FALLBACK_ADAPTER").is_some_and(|v| !v.is_empty() && v != "0");

    let mut left_img = None;
    let mut right_img = None;
    let mut gpu_err = None;
    let deadline = Instant::now() + Duration::from_secs(60);
    while (left_img.is_none() || right_img.is_none())
        && gpu_err.is_none()
        && Instant::now() < deadline
    {
        let (deliveries, disconnected) = worker.poll();
        for d in deliveries {
            assert_eq!(d.generation, gen_id);
            match (d.slot, d.result) {
                (CompareSlot::Left, Ok(img)) => left_img = Some(img),
                (CompareSlot::Right, Ok(img)) => right_img = Some(img),
                (_, Err(err)) => gpu_err = Some(err),
            }
        }
        if disconnected {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }

    if let Some(err) = gpu_err {
        assert!(
            !force_fallback,
            "GPU preview failed under RAWR_FORCE_FALLBACK_ADAPTER=1: {err}"
        );
    } else {
        let l = left_img.expect("left branch preview completed");
        let r = right_img.expect("right branch preview completed");
        assert_eq!(l.resolution(), r.resolution());
        let mean_luma = |img: &egui::ColorImage| -> f64 {
            let sum: u64 = img
                .pixels()
                .iter()
                .map(|c| u64::from(c.r()) + u64::from(c.g()) + u64::from(c.b()))
                .sum();
            sum as f64 / (img.pixels().len().max(1) as f64 * 3.0)
        };
        assert!(
            mean_luma(&r) > mean_luma(&l) + 15.0,
            "bright branch ({}) should be visibly brighter than dark branch ({})",
            mean_luma(&r),
            mean_luma(&l)
        );
    }

    worker.cancel();
    drop(worker);
    let stop_deadline = Instant::now() + Duration::from_secs(5);
    while workers.load(Ordering::Acquire) > 0 && Instant::now() < stop_deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(workers.load(Ordering::Acquire), 0);
}

#[test]
fn shared_mask_history_roundtrip_preserves_every_slider_and_rejects_bad_references() {
    let mut edits = vec![EditRecipe::default(); 4];
    for (i, recipe) in edits.iter_mut().enumerate() {
        recipe
            .masks
            .push(make_mask("stable", "Sky", i as f32 * 0.125, true));
    }
    let store = PhotoBranchStore::from_session_history(
        "test".into(),
        &edits,
        &[],
        3,
        &SidecarDocument::default(),
        42,
    );
    let bytes = super::archive::encode(&store).unwrap();
    let mut doc: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        doc["reuse_previous_components"].as_array().unwrap().len(),
        3
    );
    assert_eq!(super::archive::decode(doc.clone()).unwrap(), store);
    doc["reuse_previous_components"] = serde_json::json!([[0, 0]]);
    assert!(super::archive::decode(doc).is_err());
}

#[test]
fn live_edits_share_history_and_flush_the_latest_snapshot_on_transition() {
    test_app("branch_autosave", |app, folder| {
        let ctx = Context::default();
        let photo = folder.join("source.png");
        image::RgbImage::from_pixel(32, 24, image::Rgb([120, 120, 120]))
            .save(&photo)
            .unwrap();
        app.open(folder.to_owned(), &ctx);
        app.select(Some(photo.clone()), &ctx);
        app.open_history_branches(&ctx);
        wait_for_history_load(app, &ctx);
        app.close_top_modal();
        let root = app.history_branches.store.as_ref().unwrap().nodes[0].clone();
        for i in 1..=12 {
            app.recipe.exposure = i as f32 * 0.125;
            app.commit_interactive_mask(&ctx, Some("Light"));
        }
        assert!(Arc::ptr_eq(
            &root,
            &app.history_branches.store.as_ref().unwrap().nodes[0]
        ));
        app.undo_redo(false);
        let expected = app.recipe.clone();
        assert!(app.flush_active_photo_edits_before_transition());
        let StoreLoadOutcome::Loaded(saved) = load_photo_store(&app.history_branches_dir(), &photo)
        else {
            panic!("expected persisted branches")
        };
        assert_eq!(saved.active_head_node().unwrap().recipe, expected);
        assert!(saved.active_branch().unwrap().redo_tip_id.is_some());
        assert_eq!(saved.nodes.len(), 13);
    });
}

#[test]
fn rawr_app_end_to_end_branching_copy_selective_undo_corrupt_recovery_and_ui_smoke() {
    let ctx = Context::default();
    test_app("history_branches_e2e", |app, folder| {
        let photo = folder.join("frame.png");
        image::RgbImage::from_pixel(32, 24, image::Rgb([110, 120, 130]))
            .save(&photo)
            .unwrap();
        app.open(folder.to_owned(), &ctx);
        app.select(Some(photo.clone()), &ctx);

        // Make 3 committed Develop steps on Master.
        app.recipe.exposure = 0.60;
        app.commit_with_label("Exposure +0.60");
        app.recipe.contrast = 20.0;
        app.commit_with_label("Contrast +20");
        app.recipe.temperature = 25.0;
        app.commit_with_label("Temp +25");

        // Open History Branches modal and wait for async load.
        app.open_history_branches(&ctx);
        assert!(app.history_branches.is_open());
        wait_for_history_load(app, &ctx);
        // Opening an existing session should preserve its previous edits even
        // if the user never forks a branch or changes another slider.
        assert!(app.drain_branch_save());
        let StoreLoadOutcome::Loaded(initial) =
            load_photo_store(&app.history_branches_dir(), &photo)
        else {
            panic!("expected persisted session history")
        };
        assert_eq!(initial.nodes.len(), 4);
        assert_eq!(initial.active_head_node().unwrap().recipe, app.recipe);

        // Smoke-render all 3 tabs inside egui without panics.
        for tab in [UiTab::Compare, UiTab::CopyAdjustments, UiTab::SelectiveUndo] {
            app.history_branches.draft.tab = tab;
            let mut out = ctx.run_ui(RawInput::default(), |ui| {
                app.show_history_branches(ui.ctx());
            });
            out.textures_delta.clear();
        }

        // 1. Fork named branch linked to a Sidecar Virtual Copy from Step 1 (Exposure +0.60).
        let step1_id = app.history_branches.store.as_ref().unwrap().nodes[1].id;
        app.handle_history_branch_action(
            UiAction::CreateBranch {
                from_node_id: step1_id,
                name: "Warm Variant".to_owned(),
                notes: "Alternative look".to_owned(),
                link_virtual_copy: true,
            },
            &ctx,
        );
        assert!(app.history_branches.error.is_none());
        assert_eq!(app.sidecar.virtual_copies.len(), 1);
        assert!((app.recipe.exposure - 0.60).abs() < 1e-4);
        assert!((app.recipe.contrast - 0.0).abs() < 1e-4);

        let warm_branch_id = app
            .history_branches
            .store
            .as_ref()
            .unwrap()
            .active_branch_id
            .clone();
        assert_ne!(warm_branch_id, "main");

        // Make new edits on Warm Variant via live hook.
        app.recipe.temperature = -30.0;
        app.commit_with_label("Temp -30");
        app.sync_history_branches_after_edit();
        app.recipe.effects.vignette_amount = -25.0;
        app.commit_with_label("Vignette -25");
        app.sync_history_branches_after_edit();

        // 2. Copy ONLY VignetteAmount from Warm Variant into Master.
        let copy_keys: HashSet<AdjustmentKey> =
            [AdjustmentKey::VignetteAmount].into_iter().collect();
        app.handle_history_branch_action(
            UiAction::ApplyCopyAdjustments {
                source: CompareTarget::BranchHead(warm_branch_id.clone()),
                dest_branch_id: "main".to_owned(),
                keys: copy_keys,
            },
            &ctx,
        );
        assert!(app.history_branches.error.is_none());

        // Switch back to Master: should have Vignette -25 while keeping Temp +25 and Contrast +20!
        app.handle_history_branch_action(UiAction::SwitchBranch("main".to_owned()), &ctx);
        assert!(app.history_branches.error.is_none());
        assert!((app.recipe.exposure - 0.60).abs() < 1e-4);
        assert!((app.recipe.contrast - 20.0).abs() < 1e-4);
        assert!((app.recipe.temperature - 25.0).abs() < 1e-4);
        assert!((app.recipe.effects.vignette_amount - (-25.0)).abs() < 1e-4);
        assert_eq!(app.history.entries().len(), app.history_labels.len());

        // 3. Selectively undo Step 1 (Exposure +0.60) on Master while keeping Contrast, Temp, Vignette!
        let undo_keys: HashSet<AdjustmentKey> = [AdjustmentKey::Exposure].into_iter().collect();
        app.handle_history_branch_action(
            UiAction::ApplySelectiveUndo {
                target_node_id: step1_id,
                policy: SelectiveUndoPolicy::ReplayDeltasKeepLater,
                keys: undo_keys,
                new_branch_name: None,
            },
            &ctx,
        );
        assert!(app.history_branches.error.is_none());
        assert!((app.recipe.exposure - 0.0).abs() < 1e-4);
        assert!((app.recipe.contrast - 20.0).abs() < 1e-4);
        assert!((app.recipe.temperature - 25.0).abs() < 1e-4);
        assert!((app.recipe.effects.vignette_amount - (-25.0)).abs() < 1e-4);

        // Verify sidecar and per-photo branch store persisted on disk.
        let disk_sidecar = load_sidecar(&photo);
        assert!((disk_sidecar.master.exposure - 0.0).abs() < 1e-4);
        assert!((disk_sidecar.master.effects.vignette_amount - (-25.0)).abs() < 1e-4);
        assert_eq!(disk_sidecar.virtual_copies.len(), 1);

        // 4. Snapshot import round-trip.
        app.sidecar.snapshots.push(Snapshot {
            id: "snap_custom".to_owned(),
            name: "High Key".to_owned(),
            created_unix: 500,
            recipe: recipe_with_exposure(1.25),
        });
        app.handle_history_branch_action(
            UiAction::ImportSnapshotAsBranch("snap_custom".to_owned()),
            &ctx,
        );
        assert_eq!(
            app.history_branches.store.as_ref().unwrap().branches.len(),
            3
        );

        // 5. Corrupt store on disk is preserved untouched until explicit quarantine.
        app.history_branches.cancel();
        assert!(!app.history_branches.is_open());
        let store_path = store_path_for_photo(&app.history_branches_dir(), &photo).unwrap();
        let corrupt_bytes = b"{corrupt_branch_store";
        std::fs::write(&store_path, corrupt_bytes).unwrap();
        app.history_branches.loaded_key = None;
        app.history_branches.store = None;

        app.open_history_branches(&ctx);
        wait_for_history_load(app, &ctx);
        let notice = app
            .history_branches
            .corrupt_notice
            .clone()
            .expect("corrupt notice surfaced");
        assert_eq!(notice.kind, CorruptKind::Malformed);
        assert_eq!(std::fs::read(&store_path).unwrap(), corrupt_bytes);

        app.handle_history_branch_action(UiAction::QuarantineCorruptStore(notice.path), &ctx);
        assert!(app.history_branches.corrupt_notice.is_none());
        assert!(matches!(
            load_photo_store(&app.history_branches_dir(), &photo),
            StoreLoadOutcome::Loaded(_)
        ));

        app.history_branches.cancel();
        assert!(!app.history_branches.is_open());
    });
}
