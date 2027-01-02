use crate::{
    CropRectPx, ExportDestinationInput, ExportFormat, ExportSettings, MultiCropAnchorMode,
    MultiCropOverride, MultiCropPlan, MultiCropVariant, RenderedImageBuffer, SmartFocalAnalysis,
    analyze_focal_from_rgba8, analyze_focal_from_rgba16_srgb, combine_focal_cues,
    crop_rendered_image_buffer, multi_crop_photo_key,
    render_multi_crop_filename_template_with_date, resolve_variant_crop_px,
    resolve_variant_crop_uv, try_plan_multi_crop_export_paths,
    try_plan_multi_crop_export_paths_with_reserved,
};
use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;

#[test]
fn linked_aspect_ratios_follow_focal_and_respect_manual_overrides() {
    let mut plan = MultiCropPlan {
        enabled: true,
        anchor_mode: MultiCropAnchorMode::LinkedFocal,
        linked_focal_uv: [0.82, 0.25],
        ..Default::default()
    };

    // 3000x2000 (3:2 landscape) source:
    // - 16:9 -> 3000 x 1688 (shifts vertically toward y=0.25 -> top edge y=0)
    // - 4:5  -> 1600 x 2000 (shifts horizontally toward x=0.82 -> right edge x=1400)
    // - 1:1  -> 2000 x 2000 (shifts horizontally toward x=0.82 -> right edge x=1000)
    // - 9:16 -> 1125 x 2000 (shifts horizontally toward x=0.82 -> centered near 0.82)
    let v16_9 = plan.variants[0].clone();
    let v4_5 = plan.variants[1].clone();
    let v1_1 = plan.variants[2].clone();
    let v9_16 = plan.variants[3].clone();

    let r16_9 = resolve_variant_crop_px(3000, 2000, &plan, Some("photo_a"), &v16_9, None);
    let r4_5 = resolve_variant_crop_px(3000, 2000, &plan, Some("photo_a"), &v4_5, None);
    let r1_1 = resolve_variant_crop_px(3000, 2000, &plan, Some("photo_a"), &v1_1, None);
    let r9_16 = resolve_variant_crop_px(3000, 2000, &plan, Some("photo_a"), &v9_16, None);

    assert_eq!((r16_9.width, r16_9.height), (3000, 1688));
    assert_eq!(r16_9.y, 0);
    assert_eq!((r4_5.width, r4_5.height), (1600, 2000));
    assert_eq!(r4_5.x, 1400);
    assert_eq!((r1_1.width, r1_1.height), (2000, 2000));
    assert_eq!(r1_1.x, 1000);
    assert_eq!((r9_16.width, r9_16.height), (1125, 2000));
    assert!(r9_16.x + r9_16.width <= 3000);
    assert!(
        r9_16.x > 1600,
        "9:16 should track focal on the right: {r9_16:?}"
    );

    // Moving the shared linked focal point shifts ALL linked ratios simultaneously.
    plan.linked_focal_uv = [0.15, 0.85];
    let r16_9_moved = resolve_variant_crop_px(3000, 2000, &plan, Some("photo_a"), &v16_9, None);
    let r4_5_moved = resolve_variant_crop_px(3000, 2000, &plan, Some("photo_a"), &v4_5, None);
    assert!(
        r16_9_moved.y > 200,
        "16:9 should move downward: {r16_9_moved:?}"
    );
    assert_eq!(r4_5_moved.x, 0, "4:5 should track focal on the left");

    // Manual override on 4:5 decouples ONLY 4:5 on photo_a, leaving 1:1 linked and photo_b untouched.
    plan.set_variant_override_for_photo(
        Some("photo_a"),
        v4_5.id,
        MultiCropOverride {
            center_uv: [0.75, 0.5],
            zoom: 2.0,
        },
    );
    let r4_5_over = resolve_variant_crop_px(3000, 2000, &plan, Some("photo_a"), &v4_5, None);
    let r4_5_photo_b = resolve_variant_crop_px(3000, 2000, &plan, Some("photo_b"), &v4_5, None);
    let r1_1_still_linked =
        resolve_variant_crop_px(3000, 2000, &plan, Some("photo_a"), &v1_1, None);
    assert_eq!((r4_5_over.width, r4_5_over.height), (800, 1000));
    assert!(r4_5_over.x > 1600);
    assert_eq!(r4_5_photo_b.x, 0);
    assert_eq!(r1_1_still_linked.x, 0);

    // Relinking returns 4:5 back to the linked focal position.
    plan.relink_variant(Some("photo_a"), v4_5.id);
    let r4_5_relinked = resolve_variant_crop_px(3000, 2000, &plan, Some("photo_a"), &v4_5, None);
    assert_eq!(r4_5_relinked, r4_5_moved);
}

#[test]
fn smart_saliency_and_portrait_headroom_frame_off_center_subjects() {
    // Synthesize a 160x100 scene: dark uniform background with a bright high-contrast subject
    // placed on the far right around u = 0.80, v = 0.35.
    let (w, h) = (160u32, 100u32);
    let mut rgba16 = vec![0u16; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) * 4) as usize;
            let in_subject = (114..=142).contains(&x) && (20..=52).contains(&y);
            let (r, g, b) = if in_subject {
                let checker = ((x / 3) + (y / 3)) % 2 == 0;
                if checker {
                    (62_000, 22_000, 10_000)
                } else {
                    (12_000, 58_000, 62_000)
                }
            } else {
                (6_000, 7_000, 8_000)
            };
            rgba16[idx] = r;
            rgba16[idx + 1] = g;
            rgba16[idx + 2] = b;
            rgba16[idx + 3] = u16::MAX;
        }
    }

    let focal16 = analyze_focal_from_rgba16_srgb(&rgba16, w, h);
    assert!(
        focal16.confidence > 0.3,
        "distinct off-center subject should have strong confidence: {focal16:?}"
    );
    assert!(
        focal16.focal_uv[0] > 0.68 && focal16.focal_uv[0] < 0.92,
        "focal_u should track right-side subject: {focal16:?}"
    );
    assert!(
        focal16.focal_uv[1] > 0.20 && focal16.focal_uv[1] < 0.50,
        "focal_v should track upper-mid subject: {focal16:?}"
    );

    // 8-bit analyzer agrees with 16-bit analyzer.
    let rgba8: Vec<u8> = rgba16.iter().map(|&v| (v >> 8) as u8).collect();
    let focal8 = analyze_focal_from_rgba8(&rgba8, w, h);
    assert!((focal8.focal_uv[0] - focal16.focal_uv[0]).abs() < 0.03);
    assert!((focal8.focal_uv[1] - focal16.focal_uv[1]).abs() < 0.03);

    // Face cue keeps portrait head inside a 16:9 widescreen crop with headroom.
    let face_box = [0.42f32, 0.12, 0.58, 0.32];
    let combined = combine_focal_cues(SmartFocalAnalysis::default(), None, &[face_box]);
    assert!(combined.has_face);
    let plan = MultiCropPlan {
        enabled: true,
        anchor_mode: MultiCropAnchorMode::SmartSubject,
        ..Default::default()
    };
    let wide = MultiCropVariant::new(1, "16:9", "16x9", 16.0, 9.0);
    let uv = resolve_variant_crop_uv(2000, 3000, &plan, None, &wide, Some(&combined));
    assert!(
        uv[1] <= face_box[1],
        "portrait headroom must keep top of face inside 16:9 crop: uv={uv:?}, face={face_box:?}"
    );
    assert!(
        uv[3] >= face_box[3],
        "portrait framing must keep bottom of face inside 16:9 crop: uv={uv:?}, face={face_box:?}"
    );
}

#[test]
fn crop_rendered_image_buffer_preserves_exact_16bit_pixels_and_validates_bounds() {
    let (w, h) = (12u32, 8u32);
    let mut pixels = vec![0u16; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 4) as usize;
            pixels[i] = (x as u16) * 1000 + (y as u16) * 10;
            pixels[i + 1] = (y as u16) * 4000;
            pixels[i + 2] = 55_555;
            pixels[i + 3] = u16::MAX;
        }
    }
    let src = RenderedImageBuffer {
        width: w,
        height: h,
        rgba16_srgb: pixels,
    };

    let cropped = crop_rendered_image_buffer(
        &src,
        CropRectPx {
            x: 3,
            y: 2,
            width: 5,
            height: 4,
        },
    )
    .expect("valid crop should succeed");
    assert_eq!((cropped.width, cropped.height), (5, 4));
    // Verify top-left pixel of cropped equals (3, 2) of source and bottom-right equals (7, 5).
    assert_eq!(cropped.rgba16_srgb[0], 3 * 1000 + 2 * 10);
    assert_eq!(cropped.rgba16_srgb[1], 2 * 4000);
    let last_idx = ((3 * 5 + 4) * 4) as usize;
    assert_eq!(cropped.rgba16_srgb[last_idx], 7 * 1000 + 5 * 10);
    assert_eq!(cropped.rgba16_srgb[last_idx + 1], 5 * 4000);

    // Out-of-bounds crop fails cleanly with typed error.
    assert!(
        crop_rendered_image_buffer(
            &src,
            CropRectPx {
                x: 10,
                y: 0,
                width: 4,
                height: 4,
            },
        )
        .is_err()
    );
}

#[test]
fn multi_crop_templates_and_collision_safe_destination_planning() {
    assert_eq!(
        render_multi_crop_filename_template_with_date(
            "{orig}",
            "DSC_0001.ARW",
            1,
            "16x9",
            "2026-12-30",
        ),
        "DSC_0001_16x9"
    );
    assert_eq!(
        render_multi_crop_filename_template_with_date(
            "{crop}_{orig}_{seq:03}_{date}",
            "DSC_0001.ARW",
            7,
            "4:5",
            "2026-12-30",
        ),
        "4x5_DSC_0001_007_2026-12-30"
    );

    let root =
        std::env::temp_dir().join(format!("rawr_multi_crop_plan_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let dir_a = root.join("day1");
    let dir_b = root.join("day2");
    let out_dir = root.join("exports");
    fs::create_dir_all(&dir_a).unwrap();
    fs::create_dir_all(&dir_b).unwrap();
    fs::create_dir_all(&out_dir).unwrap();

    let src_a = dir_a.join("shot.jpg");
    let src_b = dir_b.join("shot.jpg");
    fs::write(&src_a, b"src-a").unwrap();
    fs::write(&src_b, b"src-b").unwrap();
    // Pre-existing file on disk must never be clobbered.
    let existing = out_dir.join("shot_16x9.jpg");
    fs::write(&existing, b"keep-me").unwrap();

    let settings = ExportSettings {
        output_dir: out_dir.clone(),
        filename_template: "{orig}".to_owned(),
        format: ExportFormat::Jpeg,
        ..Default::default()
    };
    // Duplicate suffix tags ("4x5", "4x5") + duplicate photo stems ("shot.jpg", "shot.jpg")
    // + pre-existing file on disk ("shot_16x9.jpg") + pre-reserved output from another batch.
    let tags = vec!["16x9".to_owned(), "4x5".to_owned(), "4x5".to_owned()];
    let pre_reserved = vec![out_dir.join("shot_4x5.jpg")];
    let planned = try_plan_multi_crop_export_paths_with_reserved(
        &[
            ExportDestinationInput {
                source_name: "shot.jpg",
                source_path: Some(&src_a),
            },
            ExportDestinationInput {
                source_name: "shot.jpg",
                source_path: Some(&src_b),
            },
        ],
        &tags,
        &settings,
        &pre_reserved,
    )
    .expect("multi-crop planning should succeed");

    assert_eq!(planned.len(), 2);
    assert_eq!(planned[0].len(), 3);
    assert_eq!(planned[1].len(), 3);

    let flat: Vec<PathBuf> = planned.iter().flatten().cloned().collect();
    let unique: HashSet<PathBuf> = flat.iter().cloned().collect();
    assert_eq!(
        unique.len(),
        6,
        "every multi-crop output path must be unique: {flat:?}"
    );
    assert!(
        !unique.contains(&existing),
        "must not overwrite pre-existing file"
    );
    assert!(
        !unique.contains(&pre_reserved[0]),
        "must not collide with active queued batch reservation"
    );

    // Source collision protection when exporting directly into the source directory.
    let same_dir_src = dir_a.join("hero_1x1.jpg");
    fs::write(&same_dir_src, b"hero-original").unwrap();
    let same_dir_settings = ExportSettings {
        output_dir: dir_a.clone(),
        filename_template: "hero_{crop}".to_owned(),
        format: ExportFormat::Jpeg,
        ..Default::default()
    };
    let same_dir_planned = try_plan_multi_crop_export_paths(
        &[ExportDestinationInput {
            source_name: "hero_1x1.jpg",
            source_path: Some(&same_dir_src),
        }],
        &["1x1".to_owned()],
        &same_dir_settings,
    )
    .expect("source-folder multi-crop planning should avoid source overwrite");
    assert_ne!(same_dir_planned[0][0], same_dir_src);
    assert_eq!(same_dir_planned[0][0], dir_a.join("hero_1x1_export.jpg"));

    // Orientation flip preserves sensible labels/suffixes and canonical photo keys stay stable.
    let mut v = MultiCropVariant::new(1, "16:9", "16x9", 16.0, 9.0);
    v.flip_orientation();
    assert_eq!(v.label, "9:16");
    assert_eq!(v.suffix, "9x16");
    assert!((v.aspect_w - 9.0).abs() < 1e-4 && (v.aspect_h - 16.0).abs() < 1e-4);
    assert_eq!(
        multi_crop_photo_key(Some(&src_a), "shot.jpg"),
        multi_crop_photo_key(Some(&dir_a.join(".").join("shot.jpg")), "shot.jpg")
    );

    let _ = fs::remove_dir_all(&root);
}
