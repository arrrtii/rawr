use super::multi_crop_preview::analyze_smart_focal_rgba16;
use super::*;
use crate::theme;
use egui::Vec2;
use rawr_core::EditRecipe;
use rawr_export::{
    ExportFormat, MultiCropAnchorMode, MultiCropOverride, MultiCropPlan, SmartFocalAnalysis,
    multi_crop_photo_key, resolve_variant_crop_px,
};
use rawr_optics::LensDatabase;
use std::fs;
use std::time::{Duration, Instant};

#[test]
fn multi_crop_preview_coalesces_paging_and_discards_cancelled_requests() {
    let mut cache = MultiCropPreviewCache::default();
    let ctx = egui::Context::default();
    let (generation, tx) = cache.begin_request("a:1".into(), "a".into());
    for request in ["a:1", "b:2", "c:3"] {
        assert!(!cache.needs_request(request));
    }
    tx.send(MultiCropPreviewResult {
        generation,
        request_key: "a:1".into(),
        photo_key: "a".into(),
        color_image: None,
        source_dims: Some((400, 200)),
        source_dims_exact: true,
        smart_focal: Default::default(),
    })
    .unwrap();
    cache.poll(&ctx);
    assert!(!cache.needs_request("a:1"));
    assert!(cache.needs_request("a:2"));
    assert!(cache.needs_request("c:3"));
    assert!(cache.preview_dims_for("c").is_none());
    let (_, _pending) = cache.begin_request("c:3".into(), "c".into());
    cache.clear_inflight();
    assert!(cache.needs_request("c:3"));
}

fn collect_rendered_texts(
    shapes: &[egui::epaint::ClippedShape],
) -> Vec<(String, egui::Rect, egui::Rect)> {
    fn walk(
        s: &egui::epaint::Shape,
        clip: egui::Rect,
        out: &mut Vec<(String, egui::Rect, egui::Rect)>,
    ) {
        match s {
            egui::epaint::Shape::Text(t) => {
                out.push((t.galley.text().to_owned(), t.visual_bounding_rect(), clip));
            }
            egui::epaint::Shape::Vec(v) => {
                for child in v {
                    walk(child, clip, out);
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    for cs in shapes {
        walk(&cs.shape, cs.clip_rect, &mut out);
    }
    out
}

#[test]
fn multi_crop_dialog_preserves_ordinary_layout_and_renders_studio_panel_headless() {
    let ctx = egui::Context::default();
    theme::apply_darkroom_theme(&ctx);

    let mut dlg = ExportDialogState::new();
    dlg.open = true;
    assert!(
        !dlg.multi_crop.enabled,
        "Multi-Crop must default to disabled to preserve ordinary exports"
    );

    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            Vec2::new(1280.0, 960.0),
        )),
        ..Default::default()
    };

    // 1. Disabled state renders compact dialog without Multi-Crop studio panel.
    let mut off_texts = Vec::new();
    for frame in 0..3 {
        let mut input = raw_input.clone();
        input.time = Some(1.0 + frame as f64 * 0.2);
        let mut out = ctx.run_ui(input, |ui| {
            let ctx = ui.ctx().clone();
            assert!(
                dlg.show_export_window_scoped(&ctx, "HERO_0001.ARW", 1, 5)
                    .is_none()
            );
        });
        out.textures_delta.clear();
        if frame == 2 {
            off_texts = collect_rendered_texts(&out.shapes);
        }
    }
    assert!(
        off_texts
            .iter()
            .any(|(t, _, _)| t.contains("Intelligent Multi-Crop")),
        "Export dialog should expose the Multi-Crop toggle"
    );
    assert!(
        !off_texts
            .iter()
            .any(|(t, _, _)| t.trim() == "INTELLIGENT MULTI-CROP"),
        "Multi-Crop studio panel must stay hidden when disabled"
    );

    // 2. Enabled state renders side-by-side studio panel with framing preview and ratio editors.
    dlg.multi_crop.enabled = true;
    let photo_key = multi_crop_photo_key(None, "HERO_0001.ARW");
    dlg.multi_crop_preview.seed_for_test(
        &photo_key,
        (3000, 2000),
        SmartFocalAnalysis {
            focal_uv: [0.72, 0.36],
            subject_box_uv: Some([0.60, 0.20, 0.84, 0.55]),
            has_face: false,
            confidence: 0.82,
        },
    );
    let preview = MultiCropScopePreview {
        total_photos: 3,
        current: Some(MultiCropPreviewItem {
            photo_key,
            display_name: "HERO_0001.ARW".to_owned(),
            path: None,
            is_active_photo: true,
        }),
    };
    dlg.scope = ExportScope::Selected;

    let mut on_texts = Vec::new();
    for frame in 0..3 {
        let mut input = raw_input.clone();
        input.time = Some(2.0 + frame as f64 * 0.2);
        let mut out = ctx.run_ui(input, |ui| {
            let ctx = ui.ctx().clone();
            assert!(
                dlg.show_export_window_with_preview(&ctx, "HERO_0001.ARW", 3, 5, Some(&preview))
                    .is_none()
            );
        });
        out.textures_delta.clear();
        if frame == 2 {
            on_texts = collect_rendered_texts(&out.shapes);
        }
    }
    for expected in [
        "INTELLIGENT MULTI-CROP",
        "Smart Subject",
        "Linked Focal",
        "Center",
        "ASPECT RATIOS",
        "Multi-Crop: 4 ratios (12 files)",
        "Preview: HERO_0001_16x9.jpg (+3)",
        "Tokens: {orig}  {crop}  {seq:04}  {date}",
    ] {
        assert!(
            on_texts.iter().any(|(t, _, _)| t.contains(expected)),
            "enabled Multi-Crop UI should contain '{expected}'"
        );
    }

    // 2b. Narrow viewport gracefully stacks Multi-Crop inline without clipping footer buttons.
    let narrow_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            Vec2::new(760.0, 800.0),
        )),
        time: Some(3.0),
        ..Default::default()
    };
    let mut narrow_out = ctx.run_ui(narrow_input, |ui| {
        let ctx = ui.ctx().clone();
        assert!(
            dlg.show_export_window_with_preview(&ctx, "HERO_0001.ARW", 3, 5, Some(&preview))
                .is_none()
        );
    });
    let narrow_texts = collect_rendered_texts(&narrow_out.shapes);
    narrow_out.textures_delta.clear();
    assert!(
        narrow_texts
            .iter()
            .any(|(t, r, c)| t.trim() == "Export" && c.intersects(*r)),
        "narrow viewport must keep Export button visible"
    );

    // 3. Disabling every ratio displays actionable validation warning.
    for v in &mut dlg.multi_crop.variants {
        v.enabled = false;
    }
    let mut warn_texts = Vec::new();
    let mut out = ctx.run_ui(raw_input, |ui| {
        let ctx = ui.ctx().clone();
        assert!(
            dlg.show_export_window_with_preview(&ctx, "HERO_0001.ARW", 3, 5, Some(&preview))
                .is_none()
        );
    });
    warn_texts.extend(collect_rendered_texts(&out.shapes));
    out.textures_delta.clear();
    assert!(
        warn_texts
            .iter()
            .any(|(t, _, _)| t.contains("Enable at least one aspect ratio for Multi-Crop.")),
        "disabling all aspect ratios must show validation guidance"
    );
}

#[test]
fn multi_crop_smart_analysis_and_manual_overrides_decouple_cleanly() {
    // 160x100 dark canvas with a distinct high-contrast subject on the right side (x in 112..144).
    let (w, h) = (160u32, 100u32);
    let mut rgba16 = vec![0u16; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 4) as usize;
            let on_subject = (112..=144).contains(&x) && (18..=56).contains(&y);
            let (r, g, b) = if on_subject {
                let stripe = ((x + y) / 3) % 2 == 0;
                if stripe {
                    (63_000, 18_000, 8_000)
                } else {
                    (10_000, 60_000, 58_000)
                }
            } else {
                (5_000, 5_500, 6_000)
            };
            rgba16[i] = r;
            rgba16[i + 1] = g;
            rgba16[i + 2] = b;
            rgba16[i + 3] = u16::MAX;
        }
    }

    let focal = analyze_smart_focal_rgba16(&rgba16, w, h);
    assert!(
        focal.focal_uv[0] > 0.65,
        "shared smart analyzer should detect right-hand subject: {focal:?}"
    );

    let mut plan = MultiCropPlan {
        enabled: true,
        anchor_mode: MultiCropAnchorMode::SmartSubject,
        ..Default::default()
    };
    let key = "photo_1";
    let v4_5 = plan.variants[1].clone();
    let v1_1 = plan.variants[2].clone();
    let v9_16 = plan.variants[3].clone();

    let smart_4_5 = resolve_variant_crop_px(3000, 2000, &plan, Some(key), &v4_5, Some(&focal));
    let smart_1_1 = resolve_variant_crop_px(3000, 2000, &plan, Some(key), &v1_1, Some(&focal));
    let smart_9_16 = resolve_variant_crop_px(3000, 2000, &plan, Some(key), &v9_16, Some(&focal));
    assert!(
        smart_4_5.x > 1000,
        "linked 4:5 should shift right: {smart_4_5:?}"
    );
    assert!(
        smart_1_1.x > 700,
        "linked 1:1 should shift right: {smart_1_1:?}"
    );
    assert!(
        smart_9_16.x > 1400,
        "linked 9:16 should shift right: {smart_9_16:?}"
    );

    // Manual override on 1:1 moves ONLY 1:1 to the left side with tighter zoom.
    plan.set_variant_override_for_photo(
        Some(key),
        v1_1.id,
        MultiCropOverride {
            center_uv: [0.18, 0.50],
            zoom: 1.5,
        },
    );
    let over_1_1 = resolve_variant_crop_px(3000, 2000, &plan, Some(key), &v1_1, Some(&focal));
    let still_4_5 = resolve_variant_crop_px(3000, 2000, &plan, Some(key), &v4_5, Some(&focal));
    assert!(
        over_1_1.x < 300,
        "manual 1:1 override should frame left side: {over_1_1:?}"
    );
    assert!(
        over_1_1.width < smart_1_1.width,
        "zoom 1.5x should tighten crop width"
    );
    assert_eq!(
        still_4_5, smart_4_5,
        "linked 4:5 must stay unaffected by 1:1 override"
    );

    // Relinking restores 1:1 back to smart framing.
    plan.relink_variant(Some(key), v1_1.id);
    assert_eq!(
        resolve_variant_crop_px(3000, 2000, &plan, Some(key), &v1_1, Some(&focal)),
        smart_1_1
    );
}

#[test]
fn multi_crop_full_res_gpu_export_for_selection_with_collision_safe_names_and_ordinary_preservation()
 {
    let root =
        std::env::temp_dir().join(format!("rawr_multi_crop_e2e_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let dir_a = root.join("cam_a");
    let dir_b = root.join("cam_b");
    let out_dir = root.join("exports");
    fs::create_dir_all(&dir_a).unwrap();
    fs::create_dir_all(&dir_b).unwrap();
    fs::create_dir_all(&out_dir).unwrap();

    // Photo A (64x48 landscape): left side pure blue, right side bright textured orange subject.
    let path_a = dir_a.join("shot.png");
    let img_a = image::RgbImage::from_fn(64, 48, |x, y| {
        if (46..=60).contains(&x) && (12..=36).contains(&y) {
            if ((x / 2) + (y / 2)) % 2 == 0 {
                image::Rgb([245, 110, 20])
            } else {
                image::Rgb([250, 230, 40])
            }
        } else if x < 24 {
            image::Rgb([15, 40, 210])
        } else {
            image::Rgb([22, 24, 28])
        }
    });
    img_a.save(&path_a).unwrap();

    // Photo B (48x64 portrait) with IDENTICAL filename stem ("shot.png") in a different folder.
    let path_b = dir_b.join("shot.png");
    let img_b = image::RgbImage::from_fn(48, 64, |x, y| {
        if (12..=36).contains(&x) && (6..=22).contains(&y) {
            image::Rgb([30, 235, 90])
        } else {
            image::Rgb([30, 32, 36])
        }
    });
    img_b.save(&path_b).unwrap();

    // Pre-existing file on disk must be preserved untouched.
    let pre_existing = out_dir.join("shot_16x9.png");
    fs::write(&pre_existing, b"EXISTING_USER_FILE").unwrap();

    let ctx = egui::Context::default();
    let lens_db = Arc::new(LensDatabase::default());
    let mut dlg = ExportDialogState::new();
    dlg.settings.output_dir = out_dir.clone();
    dlg.settings.format = ExportFormat::Png;
    dlg.settings.filename_template = "{orig}".to_owned();
    dlg.multi_crop.enabled = true;
    dlg.multi_crop.anchor_mode = MultiCropAnchorMode::SmartSubject;

    // Set a manual override ONLY on Photo A's 1:1 square ratio to frame the blue LEFT side.
    let key_a = multi_crop_photo_key(Some(&path_a), "shot.png");
    let square_id = dlg.multi_crop.variants[2].id;
    dlg.multi_crop.set_variant_override_for_photo(
        Some(&key_a),
        square_id,
        MultiCropOverride {
            center_uv: [0.15, 0.50],
            zoom: 2.0,
        },
    );

    let jobs = vec![
        ExportJobTarget {
            source_name: "shot.png".to_owned(),
            path: Some(path_a.clone()),
            in_memory: None,
            ai_cache_paths: Vec::new(),
            planned_output_path: None,
            preflight_error: None,
            recipe: EditRecipe::default(),
            metadata: None,
        },
        ExportJobTarget {
            source_name: "shot.png".to_owned(),
            path: Some(path_b.clone()),
            in_memory: None,
            ai_cache_paths: Vec::new(),
            planned_output_path: None,
            preflight_error: None,
            recipe: EditRecipe::default(),
            metadata: None,
        },
    ];

    // The pending batch owns its framing even if the dialog changes before it starts.
    let plan = dlg.snapshot_multi_crop_plan();
    dlg.multi_crop.enabled = false;
    dlg.start_export_batch_with_settings(
        jobs,
        dlg.settings.clone(),
        dlg.include_compose_layers,
        plan,
        Arc::clone(&lens_db),
        ctx.clone(),
    );
    let deadline = Instant::now() + Duration::from_secs(60);
    while dlg.is_running() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(!dlg.is_running(), "multi-crop GPU export timed out");

    let statuses = dlg.batch_statuses();
    assert_eq!(statuses.len(), 1);
    assert_eq!(
        statuses[0].state,
        ExportBatchState::Completed,
        "expected clean multi-crop completion, errors={:?}",
        statuses[0].errors
    );
    assert_eq!(statuses[0].total, 8);
    assert_eq!(statuses[0].succeeded, 8);
    assert!(statuses[0].errors.is_empty());

    // Pre-existing file MUST be untouched.
    assert_eq!(fs::read(&pre_existing).unwrap(), b"EXISTING_USER_FILE");

    // Verify all 8 collision-safe files exist with exact expected aspect-ratio pixel dimensions:
    // Photo A (64x48):
    //   16:9 -> shot_16x9_2.png (64x36) because shot_16x9.png already existed!
    //   4:5  -> shot_4x5.png    (38x48)
    //   1:1  -> shot_1x1.png    (24x24, zoomed 2x manual override on blue left side!)
    //   9:16 -> shot_9x16.png   (27x48, smart-framed on bright orange right subject!)
    // Photo B (48x64):
    //   16:9 -> shot_16x9_3.png (48x27)
    //   4:5  -> shot_4x5_2.png  (48x60)
    //   1:1  -> shot_1x1_2.png  (48x48)
    //   9:16 -> shot_9x16_2.png (36x64)
    let expected_dims = [
        ("shot_16x9_2.png", (64, 36)),
        ("shot_4x5.png", (38, 48)),
        ("shot_1x1.png", (24, 24)),
        ("shot_9x16.png", (27, 48)),
        ("shot_16x9_3.png", (48, 27)),
        ("shot_4x5_2.png", (48, 60)),
        ("shot_1x1_2.png", (48, 48)),
        ("shot_9x16_2.png", (36, 64)),
    ];
    for (name, (ew, eh)) in expected_dims {
        let p = out_dir.join(name);
        assert!(
            p.is_file(),
            "missing expected multi-crop deliverable {name}"
        );
        let decoded = image::open(&p).expect("decode exported png").to_rgb8();
        assert_eq!(
            decoded.dimensions(),
            (ew, eh),
            "unexpected pixel dimensions for {name}"
        );
    }

    // Verify manual override on Photo A 1:1 captured the blue left side while smart-framed
    // Photo A 9:16 captured the warm orange right subject!
    let manual_sq = image::open(out_dir.join("shot_1x1.png")).unwrap().to_rgb8();
    let sq_px = manual_sq.get_pixel(12, 12);
    assert!(
        sq_px[2] > sq_px[0] + 50,
        "manual 1:1 override should frame blue left side, got {sq_px:?}"
    );
    let smart_9x16 = image::open(out_dir.join("shot_9x16.png"))
        .unwrap()
        .to_rgb8();
    let max_red_minus_blue = smart_9x16
        .pixels()
        .map(|p| i32::from(p[0]) - i32::from(p[2]))
        .max()
        .unwrap_or(0);
    assert!(
        max_red_minus_blue > 80,
        "smart-framed 9:16 should include the warm right-hand subject, max(R-B)={max_red_minus_blue}"
    );

    // Turning Multi-Crop OFF preserves ordinary single full-frame export with no ratio suffix.
    dlg.multi_crop.enabled = false;
    dlg.start_export_batch(
        vec![ExportJobTarget {
            source_name: "shot.png".to_owned(),
            path: Some(path_a),
            in_memory: None,
            ai_cache_paths: Vec::new(),
            planned_output_path: None,
            preflight_error: None,
            recipe: EditRecipe::default(),
            metadata: None,
        }],
        Arc::clone(&lens_db),
        ctx,
    );
    let deadline = Instant::now() + Duration::from_secs(60);
    while dlg.is_running() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(!dlg.is_running(), "ordinary export timed out");
    let ordinary_out = out_dir.join("shot.png");
    assert!(
        ordinary_out.is_file(),
        "ordinary export must write shot.png"
    );
    let ord_img = image::open(&ordinary_out).unwrap().to_rgb8();
    assert_eq!(ord_img.dimensions(), (64, 48));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn multi_crop_rejects_zero_enabled_ratios() {
    let ctx = egui::Context::default();
    let lens_db = Arc::new(LensDatabase::default());
    let mut dlg = ExportDialogState::new();
    dlg.multi_crop.enabled = true;
    for v in &mut dlg.multi_crop.variants {
        v.enabled = false;
    }

    let job = ExportJobTarget {
        source_name: "EMPTY_RATIOS.ARW".to_owned(),
        path: None,
        in_memory: None,
        ai_cache_paths: Vec::new(),
        planned_output_path: None,
        preflight_error: None,
        recipe: EditRecipe::default(),
        metadata: None,
    };
    dlg.start_export_batch(vec![job], Arc::clone(&lens_db), ctx.clone());
    assert!(!dlg.is_running());
    let statuses = dlg.batch_statuses();
    assert_eq!(statuses.len(), 1);
    assert_eq!(statuses[0].state, ExportBatchState::CompletedWithErrors);
    assert!(
        statuses[0]
            .errors
            .iter()
            .any(|e| e.contains("aspect ratio")),
        "zero enabled ratios must fail explicitly, got {:?}",
        statuses[0].errors
    );
}
