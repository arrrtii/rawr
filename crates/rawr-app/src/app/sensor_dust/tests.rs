use super::super::tests::test_app;
use super::SensorDust;
use super::apply::PhotoSnapshot;
use super::consensus::{ScanDiagnosis, aggregate_sensor_defects};
use super::detect::{DetectError, analyze_decoded_frame};
use super::model::{
    ApplyOptions, CompatibilityIssue, DEFECT_MAP_SCHEMA_VERSION, DefectKind, ScanOptions,
    SensorDefect, SensorDefectMap, SensorFingerprint, SensorPreviewImage, is_sensor_dust_spot,
    resolve_camera_identity,
};
use super::store::{
    MAP_EXTENSION, delete_map, generate_unique_id, load_all, now_unix_secs,
    quarantine_corrupt_file, save_map, validate_map_id,
};
use super::transforms::{
    MappedSpot, SensorMapper, apply_spot_plan_to_recipe, build_photo_spot_plan,
    render_defect_before_after_crops,
};
use super::ui::{UiAction, UiTab};
use super::worker::{
    JobProgress, MAX_SCAN_PHOTOS, PendingScanJob, PhotoCandidate, dedup_and_bound,
};
use crate::develop_panel::MAX_SPOTS;
use egui::{Context, RawInput};
use rawr_catalog::{load_sidecar, save_sidecar};
use rawr_color::Mat3;
use rawr_core::{CfaPattern, EditRecipe, GeometrySettings, Orientation, PhotoMetadata, SpotPatch};
use rawr_decode::{DecodedImage, DecodedPixels};
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

fn srgb_to_linear_test(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

/// Converts a synthetic sRGB `[u8; 3]` image into `DecodedImage` (`LinearRec2020F16`).
fn decoded_from_srgb_rgb(
    w: u32,
    h: u32,
    rgb: &[u8],
    make: &str,
    model: &str,
    orientation: Orientation,
) -> DecodedImage {
    let mut rgba_f16 = Vec::with_capacity((w * h * 4) as usize);
    for px in rgb.as_chunks::<3>().0 {
        let r = srgb_to_linear_test(f32::from(px[0]) / 255.0);
        let g = srgb_to_linear_test(f32::from(px[1]) / 255.0);
        let b = srgb_to_linear_test(f32::from(px[2]) / 255.0);
        // Linear sRGB -> Linear Rec.2020 matrix.
        let r2020 = 0.627_404 * r + 0.329_283 * g + 0.043_313 * b;
        let g2020 = 0.069_097 * r + 0.919_540 * g + 0.011_362 * b;
        let b2020 = 0.016_391 * r + 0.088_013 * g + 0.895_595 * b;
        rgba_f16.push(half::f16::from_f32(r2020).to_bits());
        rgba_f16.push(half::f16::from_f32(g2020).to_bits());
        rgba_f16.push(half::f16::from_f32(b2020).to_bits());
        rgba_f16.push(half::f16::from_f32(1.0).to_bits());
    }
    DecodedImage {
        width: w,
        height: h,
        pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
        metadata: PhotoMetadata {
            make: make.to_owned(),
            model: model.to_owned(),
            raw_make: Some(make.to_owned()),
            raw_model: Some(model.to_owned()),
            width: w,
            height: h,
            orientation,
            bit_depth: 16,
            is_raw: false,
            ..Default::default()
        },
    }
}

/// Generates a synthetic scene buffer with smooth gradients, optional Gaussian dust blobs,
/// optional single-pixel impulses, and optional dark lines.
struct SyntheticScene {
    w: u32,
    h: u32,
    rgb: Vec<u8>,
}

impl SyntheticScene {
    fn from_gradient(w: u32, h: u32, variant: usize) -> Self {
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            let fy = y as f32 / (h.max(2) - 1) as f32;
            for x in 0..w {
                let fx = x as f32 / (w.max(2) - 1) as f32;
                let (r, g, b) = match variant % 4 {
                    // Four pairwise-orthogonal luminance gradients staying in [0.36, 0.84].
                    0 => (0.38 + 0.42 * fy, 0.40 + 0.40 * fy, 0.44 + 0.38 * fy),
                    1 => (0.84 - 0.42 * fy, 0.82 - 0.40 * fy, 0.78 - 0.38 * fy),
                    2 => (0.82 - 0.44 * fx, 0.80 - 0.42 * fx, 0.76 - 0.38 * fx),
                    _ => (0.36 + 0.44 * fx, 0.38 + 0.42 * fx, 0.42 + 0.38 * fx),
                };
                let o = ((y * w + x) * 3) as usize;
                rgb[o] = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
                rgb[o + 1] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
                rgb[o + 2] = (b.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
        Self { w, h, rgb }
    }

    fn paint_dust(&mut self, uv: [f32; 2], radius_px: f32, depth: f32) {
        let cx = uv[0] * self.w as f32;
        let cy = uv[1] * self.h as f32;
        let sigma2 = (radius_px * 0.65).powi(2).max(1.0);
        let span = (radius_px * 2.5).ceil() as isize;
        for dy in -span..=span {
            let py = cy.round() as isize + dy;
            if py < 0 || py >= self.h as isize {
                continue;
            }
            for dx in -span..=span {
                let px = cx.round() as isize + dx;
                if px < 0 || px >= self.w as isize {
                    continue;
                }
                let d2 = ((px as f32 + 0.5) - cx).powi(2) + ((py as f32 + 0.5) - cy).powi(2);
                let atten = 1.0 - depth * (-d2 / (2.0 * sigma2)).exp();
                let o = ((py as u32 * self.w + px as u32) * 3) as usize;
                for c in 0..3 {
                    self.rgb[o + c] = (f32::from(self.rgb[o + c]) * atten)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                }
            }
        }
    }

    fn paint_horizontal_line(&mut self, y_px: u32, thickness: u32, depth: f32) {
        for y in y_px.saturating_sub(thickness)..=(y_px + thickness).min(self.h - 1) {
            for x in 10..(self.w - 10) {
                let o = ((y * self.w + x) * 3) as usize;
                for c in 0..3 {
                    self.rgb[o + c] = (f32::from(self.rgb[o + c]) * (1.0 - depth))
                        .round()
                        .clamp(0.0, 255.0) as u8;
                }
            }
        }
    }

    fn to_rgb_image(&self) -> image::RgbImage {
        image::RgbImage::from_raw(self.w, self.h, self.rgb.clone()).unwrap()
    }
}

fn make_bayer_raw_scene(
    w: u32,
    h: u32,
    variant: usize,
    hot_pixels: &[(u32, u32)],
    dead_pixels: &[(u32, u32)],
) -> DecodedImage {
    let mut samples = vec![0u16; (w * h) as usize];
    let black = 512.0f32;
    let span = 15871.0f32;
    for y in 0..h {
        let fy = y as f32 / (h.max(2) - 1) as f32;
        for x in 0..w {
            let fx = x as f32 / (w.max(2) - 1) as f32;
            let base = match variant % 4 {
                0 => 0.08 + 0.38 * fy,
                1 => 0.46 - 0.38 * fy,
                2 => 0.44 - 0.36 * fx,
                _ => 0.08 + 0.36 * fx,
            };
            samples[(y * w + x) as usize] = (black + base * span).round() as u16;
        }
    }
    for &(hx, hy) in hot_pixels {
        if hx < w && hy < h {
            samples[(hy * w + hx) as usize] = 16200;
        }
    }
    for &(dx, dy) in dead_pixels {
        if dx < w && dy < h {
            samples[(dy * w + dx) as usize] = 512;
        }
    }
    DecodedImage {
        width: w,
        height: h,
        pixels: DecodedPixels::RawMosaic {
            samples,
            cfa: CfaPattern::RGGB,
            black_level: [512.0; 4],
            white_level: [16383.0; 4],
            wb_coeffs: [1.0; 4],
            cam_to_rec2020: Mat3::IDENTITY,
        },
        metadata: PhotoMetadata {
            make: "Sony".to_owned(),
            model: "ILCE-7RM5".to_owned(),
            raw_make: Some("SONY".to_owned()),
            raw_model: Some("ILCE-7RM5".to_owned()),
            width: w,
            height: h,
            bit_depth: 14,
            orientation: Orientation::Normal,
            is_raw: true,
            ..Default::default()
        },
    }
}

#[test]
fn detects_recurring_dust_across_diverse_scenes_and_rejects_scene_details() {
    let cancel = AtomicBool::new(false);
    let opts = ScanOptions {
        sensitivity: 0.55,
        detect_dust: true,
        detect_hot_pixels: false,
    };
    let dust_a = [0.28f32, 0.36];
    let dust_b = [0.74f32, 0.62];
    // Keep four independent circular candidates clear of the wire at y=125.
    // A speck on that line is rejected before the cross-frame vote.
    let transient_dots = [[0.50, 0.25], [0.22, 0.56], [0.62, 0.30], [0.40, 0.54]];

    let mut frames = Vec::new();
    for (i, dot) in transient_dots.into_iter().enumerate() {
        let mut scene = SyntheticScene::from_gradient(240, 160, i);
        scene.paint_dust(dust_a, 4.0, 0.32);
        scene.paint_dust(dust_b, 4.8, 0.28);
        // Transient bird / scene speck at a different position in every frame.
        scene.paint_dust(dot, 4.5, 0.45);
        // Repeating elongated wire/line must be rejected by radial enclosure / circularity.
        scene.paint_horizontal_line(125, 2, 0.35);
        if i == 3 {
            scene.paint_dust([0.40, 0.78], 4.5, 0.45);
        }

        let decoded = decoded_from_srgb_rgb(
            scene.w,
            scene.h,
            &scene.rgb,
            "Canon",
            "EOS R5",
            Orientation::Normal,
        );
        let analysis =
            analyze_decoded_frame(&decoded, format!("frame_{i}.png"), opts, i == 0, &cancel)
                .unwrap();
        frames.push(analysis);
    }

    let result = aggregate_sensor_defects(&frames, opts);
    assert_eq!(result.diagnosis, ScanDiagnosis::Ok);
    assert_eq!(result.distinct_scene_count, 4);
    assert_eq!(
        result.defects.len(),
        2,
        "expected exactly 2 recurring dust spots, got {:?}",
        result.defects
    );
    assert!(result.rejected_non_recurring >= 4);

    for expected in [dust_a, dust_b] {
        assert!(
            result.defects.iter().any(|d| {
                d.kind == DefectKind::Dust
                    && (d.sensor_uv[0] - expected[0]).hypot(d.sensor_uv[1] - expected[1]) < 0.02
            }),
            "missing expected dust spot at {:?} in {:?}",
            expected,
            result.defects
        );
    }
}

#[test]
fn detects_recurring_raw_hot_and_dead_pixels_while_avoiding_stars() {
    let cancel = AtomicBool::new(false);
    let opts = ScanOptions {
        sensitivity: 0.5,
        detect_dust: false,
        detect_hot_pixels: true,
    };
    let w = 200u32;
    let h = 140u32;
    let fixed_hot = (60u32, 44u32);
    let fixed_dead = (140u32, 96u32);
    let star_sets: [&[(u32, u32)]; 4] = [
        &[(20, 20), (88, 30), (150, 40)],
        &[(32, 70), (110, 22), (170, 56)],
        &[(44, 110), (96, 82), (162, 112)],
        &[(26, 94), (124, 52), (178, 30)],
    ];

    let mut frames = Vec::new();
    for (i, stars) in star_sets.iter().enumerate() {
        let mut hots = vec![fixed_hot];
        hots.extend_from_slice(stars);
        let decoded = make_bayer_raw_scene(w, h, i, &hots, &[fixed_dead]);
        let analysis =
            analyze_decoded_frame(&decoded, format!("raw_{i}.arw"), opts, false, &cancel).unwrap();
        frames.push(analysis);
    }

    let result = aggregate_sensor_defects(&frames, opts);
    assert_eq!(result.diagnosis, ScanDiagnosis::Ok);
    assert_eq!(
        result.defects.len(),
        2,
        "expected exactly 1 hot pixel + 1 dead pixel (all stars rejected), got {:?}",
        result.defects
    );

    let hot_uv = [
        (fixed_hot.0 as f32 + 0.5) / w as f32,
        (fixed_hot.1 as f32 + 0.5) / h as f32,
    ];
    let dead_uv = [
        (fixed_dead.0 as f32 + 0.5) / w as f32,
        (fixed_dead.1 as f32 + 0.5) / h as f32,
    ];
    assert!(result.defects.iter().any(|d| {
        d.kind == DefectKind::HotPixel
            && (d.sensor_uv[0] - hot_uv[0]).hypot(d.sensor_uv[1] - hot_uv[1]) < 0.015
    }));
    assert!(result.defects.iter().any(|d| {
        d.kind == DefectKind::DeadPixel
            && (d.sensor_uv[0] - dead_uv[0]).hypot(d.sensor_uv[1] - dead_uv[1]) < 0.015
    }));
}

#[test]
fn tripod_burst_locked_night_sky_and_static_background_are_rejected() {
    let cancel = AtomicBool::new(false);
    let opts = ScanOptions::default();

    // 1. Tripod burst of identical scenes with a dark mark -> InsufficientSceneDiversity.
    let mut tripod_frames = Vec::new();
    for i in 0..3 {
        let mut scene = SyntheticScene::from_gradient(200, 140, 0);
        scene.paint_dust([0.5, 0.5], 4.0, 0.35);
        let decoded = decoded_from_srgb_rgb(
            scene.w,
            scene.h,
            &scene.rgb,
            "Nikon",
            "Z 8",
            Orientation::Normal,
        );
        tripod_frames.push(
            analyze_decoded_frame(&decoded, format!("tripod_{i}.png"), opts, false, &cancel)
                .unwrap(),
        );
    }
    let tripod_res = aggregate_sensor_defects(&tripod_frames, opts);
    assert!(matches!(
        tripod_res.diagnosis,
        ScanDiagnosis::InsufficientSceneDiversity {
            distinct_scenes: 1,
            total_frames: 3
        }
    ));
    assert!(tripod_res.defects.is_empty());

    // 2. Locked-off dark night sky with 8 identical stars -> InsufficientSceneDiversity.
    let stars = [
        (30, 26),
        (60, 40),
        (90, 24),
        (120, 62),
        (150, 36),
        (48, 96),
        (110, 108),
        (164, 90),
    ];
    let mut night_frames = Vec::new();
    for i in 0..3 {
        let mut samples = vec![750u16; 200 * 140];
        // Tiny sky-glow variation while star constellation stays locked.
        let sky = 620u16 + (i as u16) * 20;
        samples.fill(sky);
        for &(sx, sy) in &stars {
            samples[sy * 200 + sx] = 15800;
        }
        let decoded = DecodedImage {
            width: 200,
            height: 140,
            pixels: DecodedPixels::RawMosaic {
                samples,
                cfa: CfaPattern::RGGB,
                black_level: [512.0; 4],
                white_level: [16383.0; 4],
                wb_coeffs: [1.0; 4],
                cam_to_rec2020: Mat3::IDENTITY,
            },
            metadata: PhotoMetadata {
                make: "Sony".to_owned(),
                model: "A7S III".to_owned(),
                width: 200,
                height: 140,
                is_raw: true,
                ..Default::default()
            },
        };
        night_frames.push(
            analyze_decoded_frame(&decoded, format!("night_{i}.arw"), opts, false, &cancel)
                .unwrap(),
        );
    }
    let night_res = aggregate_sensor_defects(&night_frames, opts);
    assert!(matches!(
        night_res.diagnosis,
        ScanDiagnosis::InsufficientSceneDiversity { .. }
    ));
    assert!(night_res.defects.is_empty());

    // 3. Moving foreground on left half (globally distinct scenes) + static textured wall
    //    with a fixed dark nail on right half -> rejected by local annular background guard.
    let mut static_bg_frames = Vec::new();
    for i in 0..3 {
        let mut scene = SyntheticScene::from_gradient(240, 160, 0);
        // Make left half strongly different per frame so global scenes are distinct.
        let left_val: [u8; 3] = match i {
            0 => [30, 40, 50],
            1 => [210, 180, 120],
            _ => [90, 210, 140],
        };
        for y in 0..scene.h {
            for x in 0..(scene.w / 2) {
                let o = ((y * scene.w + x) * 3) as usize;
                scene.rgb[o..o + 3].copy_from_slice(&left_val);
            }
            // Identical textured pattern on the right half around (0.75, 0.50).
            for x in (scene.w / 2)..scene.w {
                let wave = (((x as f32 * 0.22).sin() + (y as f32 * 0.26).cos()) * 11.0).round();
                let v = (175.0 + wave).clamp(0.0, 255.0) as u8;
                let o = ((y * scene.w + x) * 3) as usize;
                scene.rgb[o..o + 3].copy_from_slice(&[v, v, v]);
            }
        }
        // Dark nail on the static right-hand textured wall.
        scene.paint_dust([0.75, 0.50], 4.2, 0.40);
        let decoded = decoded_from_srgb_rgb(
            scene.w,
            scene.h,
            &scene.rgb,
            "Sony",
            "A7 IV",
            Orientation::Normal,
        );
        static_bg_frames.push(
            analyze_decoded_frame(&decoded, format!("wall_{i}.png"), opts, false, &cancel).unwrap(),
        );
    }
    let static_res = aggregate_sensor_defects(&static_bg_frames, opts);
    assert_eq!(static_res.diagnosis, ScanDiagnosis::Ok);
    assert!(
        static_res.defects.is_empty(),
        "static textured wall nail should be rejected, got {:?}",
        static_res.defects
    );
    assert!(static_res.rejected_static_background >= 1);
}

#[test]
fn sensor_fingerprint_checks_camera_dimensions_and_orientation() {
    let base = SensorFingerprint {
        camera_key: "sony ilce-7rm5".to_owned(),
        camera_label: "Sony ILCE-7RM5".to_owned(),
        sensor_width: 6000,
        sensor_height: 4000,
        orientation: Orientation::Normal,
        is_raw: true,
    };
    assert_eq!(base.check_compatible(&base), Ok(()));

    let mut diff_cam = base.clone();
    diff_cam.camera_key = "canon eos r5".to_owned();
    diff_cam.camera_label = "Canon EOS R5".to_owned();
    assert!(matches!(
        base.check_compatible(&diff_cam),
        Err(CompatibilityIssue::CameraMismatch { .. })
    ));

    let mut diff_dim = base.clone();
    diff_dim.sensor_width = 4000;
    diff_dim.sensor_height = 2667;
    assert!(matches!(
        base.check_compatible(&diff_dim),
        Err(CompatibilityIssue::DimensionMismatch { .. })
    ));

    let mut swapped = base.clone();
    swapped.sensor_width = 4000;
    swapped.sensor_height = 6000;
    assert!(matches!(
        base.check_compatible(&swapped),
        Err(CompatibilityIssue::SwappedDimensions { .. })
    ));

    let mut rotated = base.clone();
    rotated.orientation = Orientation::Rotate90Cw;
    assert!(matches!(
        base.check_compatible(&rotated),
        Err(CompatibilityIssue::OrientationMismatch { .. })
    ));

    let standard_meta = PhotoMetadata {
        make: "Standard Image".to_owned(),
        model: "PNG".to_owned(),
        ..Default::default()
    };
    assert_eq!(resolve_camera_identity(&standard_meta, None).0, "");

    let raw_meta = PhotoMetadata {
        raw_make: Some("SONY".to_owned()),
        raw_model: Some("ILCE-7RM5".to_owned()),
        ..Default::default()
    };
    let (key, label) = resolve_camera_identity(&raw_meta, None);
    assert_eq!(key, "sony ilce-7rm5");
    assert_eq!(label, "SONY ILCE-7RM5");
}

#[test]
fn transforms_project_spots_safely_and_protect_user_spots_and_capacity() {
    // 1. Crop mapping & out-of-crop rejection.
    let cropped = GeometrySettings {
        crop_rect: [0.2, 0.2, 0.8, 0.8],
        ..Default::default()
    };
    let crop_mapper = SensorMapper::new(6000, 4000, &cropped, None);
    match crop_mapper.map_sensor_to_output([0.5, 0.5], 0.012) {
        MappedSpot::Placed {
            out_uv, out_radius, ..
        } => {
            assert!((out_uv[0] - 0.5).abs() < 1e-3);
            assert!((out_uv[1] - 0.5).abs() < 1e-3);
            assert!((out_radius - 0.02).abs() < 0.002);
        }
        other => panic!("expected Placed inside crop, got {other:?}"),
    }
    assert_eq!(
        crop_mapper.map_sensor_to_output([0.08, 0.08], 0.012),
        MappedSpot::OutsideCrop
    );

    // 2. Flip + rotate_90 + straighten round-trip accuracy and border-safe donor picking.
    let complex_geo = GeometrySettings {
        crop_rect: [0.05, 0.05, 0.95, 0.95],
        rotate_90: 1,
        flip_h: true,
        straighten_deg: 6.5,
        ..Default::default()
    };
    let complex_mapper = SensorMapper::new(3000, 2000, &complex_geo, None);
    let sensor_pt = [0.42, 0.58];
    let MappedSpot::Placed {
        out_uv, out_radius, ..
    } = complex_mapper.map_sensor_to_output(sensor_pt, 0.01)
    else {
        panic!("expected Placed under rotate+flip+straighten");
    };
    let round = complex_mapper.output_to_sensor(out_uv).unwrap();
    assert!((round[0] - sensor_pt[0]).hypot(round[1] - sensor_pt[1]) < 0.002);
    assert!(out_radius >= 0.004);

    // 3. Heavy perspective guard.
    let heavy_geo = GeometrySettings {
        perspective_v: 72.0,
        ..Default::default()
    };
    let heavy_mapper = SensorMapper::new(3000, 2000, &heavy_geo, None);
    let sample_defect = SensorDefect {
        id: "dust_1".to_owned(),
        kind: DefectKind::Dust,
        sensor_uv: [0.5, 0.5],
        radius: 0.012,
        feather: 0.5,
        opacity: 1.0,
        confidence: 0.9,
        contrast: 0.25,
        seen_frames: 4,
        eligible_frames: 4,
        distinct_scenes: 4,
        enabled: true,
    };
    let safe_plan = build_photo_spot_plan(
        "sony_map",
        std::slice::from_ref(&sample_defect),
        &EditRecipe::default(),
        &heavy_mapper,
        ApplyOptions::default(),
        None,
    );
    assert!(safe_plan.heavy_transform_warning);
    assert!(safe_plan.added_spots.is_empty());
    assert_eq!(safe_plan.skipped_unsafe_transform, 1);

    let opted_in = build_photo_spot_plan(
        "sony_map",
        std::slice::from_ref(&sample_defect),
        &EditRecipe::default(),
        &heavy_mapper,
        ApplyOptions {
            replace_previous_auto_spots: true,
            allow_heavy_transforms: true,
        },
        None,
    );
    assert_eq!(opted_in.added_spots.len(), 1);
    assert!(heavy_mapper.is_clean_output_source(
        opted_in.added_spots[0].source,
        opted_in.added_spots[0].radius
    ));

    // 4. User spot protection, overlap skip, auto-spot replacement, and MAX_SPOTS capacity.
    let id_mapper = SensorMapper::new(3000, 2000, &GeometrySettings::default(), None);
    let user_spot_overlap = SpotPatch {
        id: "manual_retouch_1".to_owned(),
        target: [0.30, 0.35],
        source: [0.36, 0.35],
        radius: 0.02,
        feather: 0.5,
        opacity: 1.0,
        is_heal: true,
    };
    let user_spot_other = SpotPatch {
        id: "manual_retouch_2".to_owned(),
        target: [0.85, 0.85],
        source: [0.80, 0.85],
        radius: 0.015,
        feather: 0.4,
        opacity: 0.9,
        is_heal: false,
    };
    let old_auto_spot = SpotPatch {
        id: "sensor_dust_old_dust_1".to_owned(),
        target: [0.15, 0.15],
        source: [0.20, 0.15],
        radius: 0.01,
        feather: 0.5,
        opacity: 1.0,
        is_heal: true,
    };
    let mut recipe = EditRecipe {
        spots: vec![
            user_spot_overlap.clone(),
            user_spot_other.clone(),
            old_auto_spot,
        ],
        ..Default::default()
    };
    let defect_overlap = SensorDefect {
        id: "dust_1".to_owned(),
        sensor_uv: [0.305, 0.352],
        ..sample_defect.clone()
    };
    let defect_clean = SensorDefect {
        id: "dust_2".to_owned(),
        sensor_uv: [0.65, 0.45],
        ..sample_defect.clone()
    };
    let plan = build_photo_spot_plan(
        "sony_map",
        &[defect_overlap, defect_clean.clone()],
        &recipe,
        &id_mapper,
        ApplyOptions::default(),
        None,
    );
    assert_eq!(plan.protected_user_spots, 2);
    assert_eq!(plan.replaced_auto_spots, 1);
    assert_eq!(plan.skipped_overlap_user, 1);
    assert_eq!(plan.added_spots.len(), 1);
    assert!(apply_spot_plan_to_recipe(&mut recipe, &plan, true));
    assert_eq!(recipe.spots.len(), 3);
    assert_eq!(recipe.spots[0], user_spot_overlap);
    assert_eq!(recipe.spots[1], user_spot_other);
    assert!(is_sensor_dust_spot(&recipe.spots[2]));
    assert!(recipe.spots[2].is_heal);

    // Capacity bound: 30 user spots + 5 defects -> keeps all 30 user spots, adds 2, skips 3.
    let mut full_recipe = EditRecipe::default();
    for i in 0..30 {
        full_recipe.spots.push(SpotPatch {
            id: format!("user_{i}"),
            target: [0.05 + (i % 10) as f32 * 0.08, 0.05 + (i / 10) as f32 * 0.08],
            source: [0.95, 0.95],
            radius: 0.008,
            feather: 0.5,
            opacity: 1.0,
            is_heal: true,
        });
    }
    let five_defects: Vec<SensorDefect> = (0..5)
        .map(|i| SensorDefect {
            id: format!("dust_{i}"),
            sensor_uv: [0.15 + i as f32 * 0.16, 0.72],
            confidence: 0.95 - i as f32 * 0.08,
            ..sample_defect.clone()
        })
        .collect();
    let cap_plan = build_photo_spot_plan(
        "sony_map",
        &five_defects,
        &full_recipe,
        &id_mapper,
        ApplyOptions::default(),
        None,
    );
    assert_eq!(cap_plan.added_spots.len(), MAX_SPOTS - 30);
    assert_eq!(cap_plan.skipped_capacity, 3);
    assert!(apply_spot_plan_to_recipe(&mut full_recipe, &cap_plan, true));
    assert_eq!(full_recipe.spots.len(), MAX_SPOTS);
    assert_eq!(
        full_recipe
            .spots
            .iter()
            .filter(|s| !is_sensor_dust_spot(s))
            .count(),
        30
    );

    // 5. Before/After Heal preview crops heal the dark center and support Visualize Spots.
    let mut scene = SyntheticScene::from_gradient(240, 160, 0);
    scene.paint_dust([0.5, 0.5], 5.0, 0.45);
    // Use the detected size for the actual five-pixel blob. The earlier
    // capacity fixture has a 1.9-pixel radius, inside its dark core.
    let decoded = decoded_from_srgb_rgb(
        scene.w,
        scene.h,
        &scene.rgb,
        "Canon",
        "EOS R5",
        Orientation::Normal,
    );
    let analysis = analyze_decoded_frame(
        &decoded,
        "sky.png".into(),
        ScanOptions::default(),
        false,
        &AtomicBool::new(false),
    )
    .unwrap();
    let candidate = analysis
        .candidates
        .iter()
        .find(|c| {
            c.kind == DefectKind::Dust && (c.sensor_uv[0] - 0.5).hypot(c.sensor_uv[1] - 0.5) < 0.01
        })
        .unwrap();
    let sample_defect = SensorDefect {
        radius: candidate.radius,
        sensor_uv: candidate.sensor_uv,
        ..sample_defect
    };
    let preview = SensorPreviewImage {
        source_name: "sky.png".to_owned(),
        width: scene.w,
        height: scene.h,
        rgb8: scene.rgb,
    };
    let (before_std, after_std) = render_defect_before_after_crops(
        &preview,
        &sample_defect,
        std::slice::from_ref(&sample_defect),
        96,
        false,
    );
    assert_eq!(before_std.resolution(), [96, 96]);
    assert_eq!(after_std.resolution(), [96, 96]);
    let mid = 48 * 96 + 48;
    assert!(
        after_std.pixels()[mid].r() > before_std.pixels()[mid].r().saturating_add(15),
        "after-heal center should be brighter than dark dust blob"
    );
    let (before_vis, _) = render_defect_before_after_crops(
        &preview,
        &sample_defect,
        std::slice::from_ref(&sample_defect),
        96,
        true,
    );
    assert_eq!(before_vis.resolution(), [96, 96]);
}

#[test]
fn store_roundtrip_id_validation_corrupt_preservation_and_quarantine() {
    for bad in [
        "",
        "../escape",
        "a/b",
        "a\\b",
        "CON",
        "nul",
        ".dot",
        "Upper",
    ] {
        assert!(validate_map_id(bad).is_err(), "expected {bad:?} rejected");
    }
    assert!(validate_map_id("sony_a7rv_2026").is_ok());

    let dir = std::env::temp_dir().join(format!(
        "rawr_sensor_dust_store_{}_{}",
        std::process::id(),
        now_unix_secs()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let blocked = HashSet::new();
    let map = SensorDefectMap {
        schema_version: DEFECT_MAP_SCHEMA_VERSION,
        id: generate_unique_id("Sony A7R V Main", &[], &blocked),
        name: "Sony A7R V Main".to_owned(),
        sensor: SensorFingerprint {
            camera_key: "sony ilce-7rm5".to_owned(),
            camera_label: "Sony ILCE-7RM5".to_owned(),
            sensor_width: 9504,
            sensor_height: 6336,
            orientation: Orientation::Normal,
            is_raw: true,
        },
        notes: "Cleaned April".to_owned(),
        created_unix_secs: 1000,
        updated_unix_secs: 2000,
        source_photo_count: 8,
        distinct_scene_count: 6,
        defects: vec![SensorDefect {
            id: "dust_1".to_owned(),
            kind: DefectKind::Dust,
            sensor_uv: [0.33, 0.44],
            radius: 0.014,
            feather: 0.55,
            opacity: 1.0,
            confidence: 0.92,
            contrast: 0.21,
            seen_frames: 7,
            eligible_frames: 8,
            distinct_scenes: 6,
            enabled: true,
        }],
    };
    save_map(&dir, &map, &blocked).unwrap();

    // Plant corrupt JSON and future-version schema files; both must stay untouched.
    let corrupt_path = dir.join(format!("broken{MAP_EXTENSION}"));
    let corrupt_bytes = b"{ not valid json !!!";
    std::fs::write(&corrupt_path, corrupt_bytes).unwrap();
    let future_path = dir.join(format!("future{MAP_EXTENSION}"));
    let future_bytes = br#"{"schema_version":99,"id":"future","name":"Future"}"#;
    std::fs::write(&future_path, future_bytes).unwrap();

    let report = load_all(&dir);
    assert_eq!(report.maps.len(), 1);
    assert_eq!(report.maps[0], map);
    assert_eq!(report.warnings.len(), 2);
    assert!(report.blocked_ids.contains("broken"));
    assert!(report.blocked_ids.contains("future"));
    assert_eq!(std::fs::read(&corrupt_path).unwrap(), corrupt_bytes);
    assert_eq!(std::fs::read(&future_path).unwrap(), future_bytes);

    // Refuses to overwrite a blocked corrupt ID.
    let mut colliding = map.clone();
    colliding.id = "broken".to_owned();
    assert!(save_map(&dir, &colliding, &report.blocked_ids).is_err());

    // Refuses quarantining outside storage directory.
    assert!(quarantine_corrupt_file(&dir, &dir.join("../outside.rawrdust.json")).is_err());

    // Explicit quarantine backs up durably before removing the damaged file.
    let backup = quarantine_corrupt_file(&dir, &corrupt_path)
        .unwrap()
        .expect("expected durable backup path");
    assert!(backup.is_file());
    assert!(!corrupt_path.exists());
    assert_eq!(std::fs::read(&backup).unwrap(), corrupt_bytes);

    // Deleting valid map removes it cleanly.
    assert!(delete_map(&dir, &map.id).unwrap());
    assert!(!delete_map(&dir, &map.id).unwrap());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dedup_bound_and_cooperative_cancel_work_cleanly() {
    let mut cands = Vec::new();
    for i in 0..90 {
        cands.push(PhotoCandidate {
            path: std::path::PathBuf::from(format!("photo_{i:03}.png")),
            camera_hint: None,
            is_active: false,
            in_memory: None,
        });
    }
    // Add 3 duplicates.
    for i in 0..3 {
        cands.push(PhotoCandidate {
            path: std::path::PathBuf::from(format!("photo_{i:03}.png")),
            camera_hint: None,
            is_active: false,
            in_memory: None,
        });
    }
    let bounded = dedup_and_bound(cands, MAX_SCAN_PHOTOS);
    assert_eq!(bounded.items.len(), MAX_SCAN_PHOTOS);
    assert_eq!(bounded.skipped_duplicates, 3);
    assert_eq!(bounded.sampled_from_total, Some((MAX_SCAN_PHOTOS, 90)));

    let cancelled = AtomicBool::new(true);
    let scene = SyntheticScene::from_gradient(64, 64, 0);
    let decoded = decoded_from_srgb_rgb(64, 64, &scene.rgb, "Test", "Body", Orientation::Normal);
    assert_eq!(
        analyze_decoded_frame(
            &decoded,
            "cancel.png".to_owned(),
            ScanOptions::default(),
            false,
            &cancelled
        )
        .unwrap_err(),
        DetectError::Cancelled
    );
}

fn wait_until(timeout_secs: u64, mut step: impl FnMut() -> bool, label: &str) {
    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    while !step() {
        assert!(Instant::now() < deadline, "timed out waiting for {label}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn end_to_end_app_workflow_scan_save_reload_apply_stale_guard_and_bulk_undo() {
    test_app("sensor_dust_e2e", |app, folder| {
        let ctx = Context::default();
        let dust_a = [0.30f32, 0.35];
        let dust_b = [0.70f32, 0.65];

        let mut photo_paths = Vec::new();
        for i in 0..4 {
            let mut scene = SyntheticScene::from_gradient(240, 160, i);
            scene.paint_dust(dust_a, 4.2, 0.34);
            scene.paint_dust(dust_b, 4.6, 0.30);
            let p = folder.join(format!("scene_{i}.png"));
            scene.to_rgb_image().save(&p).unwrap();
            photo_paths.push(p);
        }
        // Incompatible dimension file in the same selection.
        let wrong_size = folder.join("wrong_size.png");
        SyntheticScene::from_gradient(160, 160, 1)
            .to_rgb_image()
            .save(&wrong_size)
            .unwrap();

        // Pre-seed photo 0 with a manual user spot, photo 1 with crop+flip+rating.
        let user_spot = SpotPatch {
            id: "manual_spot_keep".to_owned(),
            target: [0.14, 0.14],
            source: [0.22, 0.14],
            radius: 0.014,
            feather: 0.45,
            opacity: 1.0,
            is_heal: true,
        };
        let mut doc0 = load_sidecar(&photo_paths[0]);
        doc0.active_recipe_mut().spots.push(user_spot.clone());
        save_sidecar(&photo_paths[0], &doc0).unwrap();

        let mut doc1 = load_sidecar(&photo_paths[1]);
        doc1.curation.rating = 5;
        doc1.active_recipe_mut().geometry.crop_rect = [0.1, 0.1, 0.9, 0.9];
        doc1.active_recipe_mut().geometry.flip_h = true;
        save_sidecar(&photo_paths[1], &doc1).unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(photo_paths[0].clone()), &ctx);
        app.selected_paths = photo_paths
            .iter()
            .cloned()
            .chain(std::iter::once(wrong_size.clone()))
            .collect();

        // 1. Open modal and run selection scan.
        app.open_sensor_dust(&ctx);
        assert!(app.sensor_dust.is_open());
        app.handle_sensor_dust_action(UiAction::StartScan, &ctx);
        assert!(app.sensor_dust.scan_job.is_some());
        wait_until(
            30,
            || {
                app.poll_sensor_dust_jobs(&ctx);
                app.sensor_dust.scan_job.is_none()
            },
            "sensor dust scan",
        );

        assert!(
            app.sensor_dust.error.is_none(),
            "unexpected scan error: {:?}",
            app.sensor_dust.error
        );
        assert_eq!(app.sensor_dust.draft.tab, UiTab::Review);
        assert_eq!(
            app.sensor_dust.working_defects.len(),
            2,
            "expected 2 recurring dust defects, got {:?}",
            app.sensor_dust.working_defects
        );
        assert!(
            app.sensor_dust
                .review_rows
                .iter()
                .any(|r| r.path == wrong_size && r.compatibility_error.is_some()),
            "wrong_size.png must be flagged incompatible"
        );

        // 2. Review & exclude the second defect, then save persistent camera map.
        app.sensor_dust.working_defects[1].enabled = false;
        app.handle_sensor_dust_action(UiAction::DefectsModified, &ctx);
        app.sensor_dust.draft.map_name = "Studio Test Sensor".to_owned();
        app.handle_sensor_dust_action(UiAction::SaveMap, &ctx);
        assert!(app.sensor_dust.error.is_none());
        let saved_id = app.sensor_dust.selected_map_id.clone().unwrap();

        let disk_report = load_all(&app.sensor_dust_dir());
        assert_eq!(disk_report.maps.len(), 1);
        assert_eq!(disk_report.maps[0].id, saved_id);
        assert!(!disk_report.maps[0].defects[1].enabled);

        // 3. Cold reload saved map off-thread and check selection compatibility.
        app.sensor_dust.cancel();
        assert!(!app.sensor_dust.is_open());
        app.sensor_dust = SensorDust::default();
        app.open_sensor_dust(&ctx);
        wait_until(
            30,
            || {
                let mut out = ctx.run_ui(RawInput::default(), |ui| {
                    app.show_sensor_dust(ui.ctx());
                });
                out.textures_delta.clear();
                app.sensor_dust.loading.is_none() && app.sensor_dust.loaded_dir.is_some()
            },
            "cold sensor map load",
        );
        app.handle_sensor_dust_action(UiAction::SelectMap(saved_id.clone()), &ctx);
        app.handle_sensor_dust_action(UiAction::CheckSelection, &ctx);
        wait_until(
            30,
            || {
                app.poll_sensor_dust_jobs(&ctx);
                app.sensor_dust.check_job.is_none()
            },
            "compatibility check",
        );
        assert!(app.sensor_dust.preview_image.is_some());

        // 4. Stale guard test: modify photo 2's sidecar on disk AFTER preview check.
        let mut stale_doc = load_sidecar(&photo_paths[2]);
        stale_doc.active_recipe_mut().exposure = 1.25;
        save_sidecar(&photo_paths[2], &stale_doc).unwrap();
        let snap_check = PhotoSnapshot::read(&photo_paths[2], &stale_doc).unwrap();
        assert!(snap_check.checked(&photo_paths[2]).is_ok());

        // 5. Apply non-destructive heal spots to selection via bulk edit + BatchHistory.
        app.handle_sensor_dust_action(UiAction::ApplyToSelection, &ctx);
        assert!(app.sensor_dust.applying.is_some());
        assert!(app.pending_bulk_edit.is_some());
        wait_until(
            30,
            || {
                app.poll(&ctx);
                app.poll_sensor_dust_jobs(&ctx);
                app.pending_bulk_edit.is_none() && app.sensor_dust.applying.is_none()
            },
            "bulk sensor dust apply",
        );

        // Active photo 0: manual spot protected + exactly 1 sensor dust heal spot added.
        assert_eq!(app.recipe.spots.len(), 2);
        assert_eq!(app.recipe.spots[0], user_spot);
        assert!(is_sensor_dust_spot(&app.recipe.spots[1]));
        assert!(app.recipe.spots[1].is_heal);
        assert_eq!(load_sidecar(&photo_paths[0]).active_recipe(), &app.recipe);

        // Cropped & flipped photo 1: 1 projected heal spot, 5-star rating intact.
        let after1 = load_sidecar(&photo_paths[1]);
        assert_eq!(after1.curation.rating, 5);
        assert_eq!(after1.active_recipe().spots.len(), 1);
        assert!(is_sensor_dust_spot(&after1.active_recipe().spots[0]));

        // Photo 2 was modified after preview -> skipped by stale guard (exposure kept, 0 spots).
        let after2 = load_sidecar(&photo_paths[2]);
        assert!((after2.active_recipe().exposure - 1.25).abs() < 1e-4);
        assert!(after2.active_recipe().spots.is_empty());

        // Incompatible photo untouched.
        assert!(load_sidecar(&wrong_size).active_recipe().spots.is_empty());

        // 6. Bulk undo via existing BatchHistory pathway preserves subsequent curation edits.
        let mut curated1 = load_sidecar(&photo_paths[1]);
        curated1.curation.rating = 4;
        save_sidecar(&photo_paths[1], &curated1).unwrap();

        assert!(app.batch_history.available());
        app.undo_batch();
        wait_until(
            30,
            || {
                app.poll(&ctx);
                app.pending_bulk_edit.is_none()
            },
            "bulk sensor dust undo",
        );
        assert_eq!(app.recipe.spots, vec![user_spot]);
        let undone1 = load_sidecar(&photo_paths[1]);
        assert!(undone1.active_recipe().spots.is_empty());
        assert_eq!(undone1.curation.rating, 4);

        // 7. Stale scope_session_id cancels & drops an outdated scan job immediately.
        let (_tx, rx) = mpsc::channel();
        let stale_cancel = Arc::new(AtomicBool::new(false));
        app.sensor_dust.scan_job = Some(PendingScanJob {
            job_id: 999,
            scope_session_id: app.scope_session_id.wrapping_sub(1),
            cancel: Arc::clone(&stale_cancel),
            rx,
            progress: JobProgress {
                done: 0,
                total: 2,
                current_name: String::new(),
            },
        });
        app.poll_sensor_dust_jobs(&ctx);
        assert!(app.sensor_dust.scan_job.is_none());
        assert!(stale_cancel.load(Ordering::Acquire));

        // 8. Render all 3 UI tabs (including Visualize Spots preview) cleanly without panic.
        for (tab, vis) in [
            (UiTab::Scan, false),
            (UiTab::Review, false),
            (UiTab::Review, true),
            (UiTab::Apply, false),
        ] {
            app.sensor_dust.draft.tab = tab;
            app.sensor_dust.draft.visualize_spots = vis;
            let mut out = ctx.run_ui(RawInput::default(), |ui| {
                app.show_sensor_dust(ui.ctx());
            });
            out.textures_delta.clear();
            assert!(!out.shapes.is_empty());
        }

        app.sensor_dust.cancel();
        assert!(!app.sensor_dust.is_open());
    });
}
