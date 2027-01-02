use super::align::{ViewportInputs, compute_viewport, manual_nudge_delta_px, synced_pan_delta_px};
use super::detail_loader::{DetailLoader, FullResCache, TileSpec, crop_rgba_tile};
use super::eyes::{compute_descriptor_16, detect_eyes_in_face, face_thumb_rgba};
use super::matching::{detect_and_enrich_faces, match_subject_frame};
use super::panel_strip::{build_ordered_indices, compute_visible_slots};
use super::patch_track::{square_patch_half_extent, track_detail_patch};
use super::types::{
    AnchorMode, DETAIL_TILE_EDGE, ExistingFaceHint, FileStamp, FrameCuration, FrameFace,
    FrameInput, FrameRecord, MatchMethod, MatchState, SortOrder, ViewState, ZoomMode,
};
use crate::app::tests::test_app;
use crate::library_view::WorkspaceMode;
use crate::modules_view::FaceClusterPreview;
use egui::{Context, Pos2, RawInput, Rect, pos2, vec2};
use image::{Rgba, RgbaImage};
use rawr_ai::{DetectedFace, ModelManager};
use rawr_catalog::load_sidecar;
use rawr_core::PickFlag;
use rawr_optics::LensDatabase;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

fn synthetic_portrait(
    w: u32,
    h: u32,
    cx: f32,
    cy: f32,
    radius: f32,
    open_eyes: bool,
    smile: bool,
) -> RgbaImage {
    RgbaImage::from_fn(w, h, |x, y| {
        let xf = x as f32;
        let yf = y as f32;
        let dx = xf - cx;
        let dy = yf - cy;
        if (dx / radius).powi(2) + (dy / (radius * 1.15)).powi(2) > 1.0 {
            return Rgba([38, 56, 102, 255]);
        }
        let eye_dx = radius * 0.36;
        let eye_y = cy - radius * 0.18;
        let eye_w = (radius * 0.22).max(4.0);
        let eye_h = if open_eyes {
            (radius * 0.14).max(2.5)
        } else {
            1.0
        };
        let in_left = ((xf - (cx - eye_dx)) / eye_w).powi(2) + ((yf - eye_y) / eye_h).powi(2);
        let in_right = ((xf - (cx + eye_dx)) / eye_w).powi(2) + ((yf - eye_y) / eye_h).powi(2);

        if open_eyes && (in_left < 1.0 || in_right < 1.0) {
            let ex = if in_left < 1.0 {
                xf - (cx - eye_dx)
            } else {
                xf - (cx + eye_dx)
            };
            let ey = yf - eye_y;
            let ir = ex.hypot(ey);
            if ir < radius * 0.08 {
                return Rgba([22, 18, 22, 255]);
            }
            if ir < radius * 0.13 {
                return Rgba([55, 95, 130, 255]);
            }
            return Rgba([238, 234, 232, 255]);
        }
        if !open_eyes
            && ((xf - (cx - eye_dx)).abs() < eye_w || (xf - (cx + eye_dx)).abs() < eye_w)
            && (yf - eye_y).abs() <= 1.2
        {
            return Rgba([44, 28, 24, 255]);
        }

        let mouth_w = radius * 0.36;
        let mouth_base = cy + radius * 0.45;
        let mouth_curve = if smile {
            -((dx / mouth_w).powi(2)) * radius * 0.14
        } else {
            0.0
        };
        if dx.abs() < mouth_w && (yf - (mouth_base + mouth_curve)).abs() < (radius * 0.06).max(1.5)
        {
            return Rgba([62, 24, 26, 255]);
        }

        Rgba([212, 160, 126, 255])
    })
}

fn synthetic_detail_scene(w: u32, h: u32, center_uv: [f32; 2], exposure_bias: i32) -> RgbaImage {
    let cx = center_uv[0] * w as f32;
    let cy = center_uv[1] * h as f32;
    RgbaImage::from_fn(w, h, |x, y| {
        let base_r = (50 + (x * 40 / w) as i32 + exposure_bias).clamp(0, 255) as u8;
        let base_g = (65 + (y * 35 / h) as i32 + exposure_bias).clamp(0, 255) as u8;
        let base_b = (85 + exposure_bias).clamp(0, 255) as u8;
        let dx = x as f32 - cx;
        let dy = y as f32 - cy;
        let r = dx.hypot(dy);
        if r < 22.0 {
            let ring = if ((r / 4.5).floor() as i32) % 2 == 0 {
                195
            } else {
                35
            };
            let quad = if dx > 0.0 && dy < 0.0 { 45 } else { 0 };
            let cr = (ring + quad + exposure_bias).clamp(0, 255) as u8;
            let cg = (ring - quad / 2 + exposure_bias).clamp(0, 255) as u8;
            let cb = (240 - ring + exposure_bias).clamp(0, 255) as u8;
            return Rgba([cr, cg, cb, 255]);
        }
        Rgba([base_r, base_g, base_b, 255])
    })
}

fn make_face_for_match(
    img: &RgbaImage,
    box_uv: [f32; 4],
    neural: Option<Vec<f32>>,
    emb_override: Option<[f32; 16]>,
    cluster_id: Option<usize>,
) -> FrameFace {
    let embedding = emb_override.unwrap_or_else(|| compute_descriptor_16(img, box_uv));
    let (eyes, expression) = detect_eyes_in_face(img, box_uv);
    let (thumb_w, thumb_h, thumb_rgba) = face_thumb_rgba(img, box_uv, 32);
    FrameFace {
        detected: DetectedFace {
            box_uv,
            embedding,
            neural_embedding: neural,
        },
        eyes,
        expression,
        cluster_id,
        thumb_w,
        thumb_h,
        thumb_rgba,
    }
}

#[test]
fn eye_detection_localizes_eyes_and_ranks_sharp_open_above_blink_and_blur() {
    let open_img = synthetic_portrait(240, 240, 120.0, 120.0, 56.0, true, true);
    let blink_img = synthetic_portrait(240, 240, 120.0, 120.0, 56.0, false, false);
    let blurry_img = image::imageops::blur(&open_img, 2.8);
    let face_box = [0.24, 0.20, 0.76, 0.80];

    let (open_eyes, open_expr) = detect_eyes_in_face(&open_img, face_box);
    let (blink_eyes, blink_expr) = detect_eyes_in_face(&blink_img, face_box);
    let (blurry_eyes, _) = detect_eyes_in_face(&blurry_img, face_box);

    assert!(!open_eyes.estimated_fallback);
    assert!(open_eyes.left_uv[0] < open_eyes.right_uv[0]);
    assert!((open_eyes.center_uv[0] - 0.5).abs() < 0.08);
    assert!((open_eyes.center_uv[1] - 0.45).abs() < 0.12);
    assert!(
        open_expr.eyes > blink_expr.eyes,
        "open={} blink={}",
        open_expr.eyes,
        blink_expr.eyes
    );
    assert!(
        !open_eyes.blink_likely || open_expr.eyes > blink_expr.eyes + 0.15,
        "open blink={} blink_eyes.blink={}",
        open_eyes.blink_likely,
        blink_eyes.blink_likely
    );
    assert!(
        open_eyes.eye_sharpness > blurry_eyes.eye_sharpness + 0.08,
        "sharp={} blurry={}",
        open_eyes.eye_sharpness,
        blurry_eyes.eye_sharpness
    );
}

#[test]
fn identity_matching_prevents_group_mixups_and_surfaces_ambiguity() {
    let ref_img = synthetic_portrait(200, 160, 55.0, 80.0, 32.0, true, true);
    let tgt_img = synthetic_portrait(200, 160, 145.0, 80.0, 32.0, true, true);

    let box_left = [0.10, 0.22, 0.44, 0.78];
    let box_right = [0.56, 0.22, 0.90, 0.78];

    // 1. Swapped positions with distinct SFace neural embeddings match the right person.
    let id_a = vec![1.0, 0.0, 0.0, 0.0];
    let id_b = vec![0.0, 1.0, 0.0, 0.0];
    let ref_faces = vec![
        make_face_for_match(&ref_img, box_left, Some(id_a.clone()), None, None),
        make_face_for_match(&ref_img, box_right, Some(id_b.clone()), None, None),
    ];
    let tgt_swapped = vec![
        make_face_for_match(&tgt_img, box_left, Some(id_b.clone()), None, None),
        make_face_for_match(&tgt_img, box_right, Some(id_a.clone()), None, None),
    ];
    let res = match_subject_frame(
        &ref_img,
        &tgt_img,
        &ref_faces,
        &tgt_swapped,
        0,
        AnchorMode::BothEyes,
    );
    match res.state {
        MatchState::Matched {
            face_idx: Some(1),
            method: MatchMethod::NeuralSface,
            ..
        } => {}
        other => panic!("expected NeuralSface match to swapped face 1, got {other:?}"),
    }

    // 2. Two near-identical target candidates must be flagged Ambiguous (no guessing).
    let tgt_ambiguous = vec![
        make_face_for_match(
            &tgt_img,
            box_left,
            Some(vec![0.99, 0.14, 0.0, 0.0]),
            None,
            None,
        ),
        make_face_for_match(
            &tgt_img,
            box_right,
            Some(vec![0.98, 0.18, 0.0, 0.0]),
            None,
            None,
        ),
    ];
    let amb = match_subject_frame(
        &ref_img,
        &tgt_img,
        &ref_faces,
        &tgt_ambiguous,
        0,
        AnchorMode::BothEyes,
    );
    match amb.state {
        MatchState::Ambiguous { candidates, .. } => {
            assert_eq!(candidates.len(), 2);
        }
        other => panic!("expected Ambiguous for competing faces, got {other:?}"),
    }

    // 3. Reciprocal conflict: two similar reference faces competing for one target face.
    let ref_twins = vec![
        make_face_for_match(
            &ref_img,
            box_left,
            Some(vec![0.99, 0.10, 0.0, 0.0]),
            None,
            None,
        ),
        make_face_for_match(
            &ref_img,
            box_right,
            Some(vec![0.98, 0.15, 0.0, 0.0]),
            None,
            None,
        ),
    ];
    let tgt_single = vec![make_face_for_match(
        &tgt_img,
        box_left,
        Some(vec![1.0, 0.0, 0.0, 0.0]),
        None,
        None,
    )];
    let recip = match_subject_frame(
        &ref_img,
        &tgt_img,
        &ref_twins,
        &tgt_single,
        0,
        AnchorMode::BothEyes,
    );
    assert!(
        matches!(recip.state, MatchState::Ambiguous { .. }),
        "reciprocal conflict must be Ambiguous, got {:?}",
        recip.state
    );

    // 4. Multi-face shot WITHOUT SFace neural embeddings refuses to guess when faces are similar.
    let mut e1 = [0.0f32; 16];
    e1[0] = 1.0;
    let mut e2 = [0.0f32; 16];
    e2[0] = 0.99;
    e2[1] = 0.14;
    let ref_heur = vec![
        make_face_for_match(&ref_img, box_left, None, Some(e1), None),
        make_face_for_match(&ref_img, box_right, None, Some(e2), None),
    ];
    let tgt_heur = vec![
        make_face_for_match(&tgt_img, box_left, None, Some(e1), None),
        make_face_for_match(&tgt_img, box_right, None, Some(e2), None),
    ];
    let heur = match_subject_frame(
        &ref_img,
        &tgt_img,
        &ref_heur,
        &tgt_heur,
        0,
        AnchorMode::BothEyes,
    );
    assert!(
        matches!(heur.state, MatchState::Ambiguous { .. }),
        "ambiguous heuristic group shot must not guess: {:?}",
        heur.state
    );

    // 5. No faces in target produces Missing.
    let missing = match_subject_frame(&ref_img, &tgt_img, &ref_faces, &[], 0, AnchorMode::BothEyes);
    assert!(matches!(missing.state, MatchState::Missing { .. }));
}

#[test]
fn existing_face_hints_merge_without_duplication_and_respect_geometry() {
    let img = synthetic_portrait(200, 160, 100.0, 80.0, 34.0, true, true);
    let models = ModelManager::new(std::env::temp_dir().join("rawr_follow_no_models"));
    let (base_faces, _, _) = detect_and_enrich_faces(&img, &models, &[], true);
    assert!(!base_faces.is_empty(), "portrait should be detected");

    let overlapping_hint = ExistingFaceHint {
        box_uv: base_faces[0].detected.box_uv,
        cluster_id: Some(7),
        from_developed: false,
    };
    let extra_hint = ExistingFaceHint {
        box_uv: [0.05, 0.10, 0.25, 0.45],
        cluster_id: Some(9),
        from_developed: false,
    };

    let (merged_neutral, _, _) = detect_and_enrich_faces(
        &img,
        &models,
        &[overlapping_hint.clone(), extra_hint.clone()],
        true,
    );
    assert_eq!(merged_neutral.len(), base_faces.len() + 1);
    assert!(merged_neutral.iter().any(|f| f.cluster_id == Some(7)));
    assert!(merged_neutral.iter().any(|f| f.cluster_id == Some(9)));

    // Non-developed hints are skipped when Develop geometry (crop/rotate) is non-neutral.
    let (merged_cropped, _, _) =
        detect_and_enrich_faces(&img, &models, &[overlapping_hint, extra_hint], false);
    assert_eq!(merged_cropped.len(), base_faces.len());
    assert!(merged_cropped.iter().all(|f| f.cluster_id.is_none()));
}

#[test]
fn local_patch_tracking_aligns_shifted_detail_rejects_flat_and_flags_repetition() {
    let cancel = AtomicBool::new(false);
    let ref_img = synthetic_detail_scene(240, 200, [0.35, 0.42], 0);
    let shifted_sharp = synthetic_detail_scene(240, 200, [0.58, 0.56], 22);
    let shifted_soft = image::imageops::blur(&shifted_sharp, 2.2);
    let half = square_patch_half_extent([240, 200], 0.10);

    let tracked_sharp =
        track_detail_patch(&ref_img, &shifted_sharp, [0.35, 0.42], half, &[], &cancel);
    match tracked_sharp.state {
        MatchState::Matched {
            anchor_uv,
            method: MatchMethod::LocalPatch,
            ..
        } => {
            assert!(
                (anchor_uv[0] - 0.58).abs() < 0.025 && (anchor_uv[1] - 0.56).abs() < 0.025,
                "tracked={anchor_uv:?}"
            );
        }
        other => panic!("expected Matched detail, got {other:?}"),
    }

    // Even softer frames align so photographers can directly compare sharpness loss.
    let tracked_soft =
        track_detail_patch(&ref_img, &shifted_soft, [0.35, 0.42], half, &[], &cancel);
    assert!(
        matches!(tracked_soft.state, MatchState::Matched { .. }),
        "softer frame should still track: {:?}",
        tracked_soft.state
    );
    assert!(
        tracked_sharp.sharpness.unwrap() > tracked_soft.sharpness.unwrap() + 0.05,
        "sharp={:?} soft={:?}",
        tracked_sharp.sharpness,
        tracked_soft.sharpness
    );

    // Repeating identical motif must be flagged Ambiguous with >= 2 candidates.
    let mut repeated = synthetic_detail_scene(240, 200, [0.28, 0.50], 0);
    let copy_two = synthetic_detail_scene(240, 200, [0.72, 0.50], 0);
    for y in 0..200 {
        for x in 120..240 {
            repeated.put_pixel(x, y, *copy_two.get_pixel(x, y));
        }
    }
    let rep_res = track_detail_patch(&ref_img, &repeated, [0.35, 0.42], half, &[], &cancel);
    match rep_res.state {
        MatchState::Ambiguous { candidates, .. } => {
            assert!(candidates.len() >= 2, "expected >=2 competing peaks");
        }
        other => panic!("expected Ambiguous on repeating motif, got {other:?}"),
    }

    // Flat untextured click returns Missing instead of hallucinating a match.
    let flat = RgbaImage::from_pixel(240, 200, Rgba([120, 120, 120, 255]));
    let flat_res = track_detail_patch(&flat, &shifted_sharp, [0.5, 0.5], half, &[], &cancel);
    assert!(matches!(flat_res.state, MatchState::Missing { .. }));

    // Cancelled search exits cleanly.
    cancel.store(true, Ordering::Release);
    let cancelled = track_detail_patch(&ref_img, &shifted_sharp, [0.35, 0.42], half, &[], &cancel);
    assert!(matches!(cancelled.state, MatchState::Missing { .. }));
}

#[test]
fn viewport_alignment_supports_exact_100_percent_synced_pan_and_bounded_tiles() {
    let pane = Rect::from_min_size(pos2(20.0, 40.0), vec2(400.0, 300.0));
    let ref_state = MatchState::Reference {
        anchor_uv: [0.30, 0.40],
        feature_uv: [0.15, 0.20],
        face_idx: Some(0),
    };
    let cand_state = MatchState::Matched {
        anchor_uv: [0.70, 0.60],
        feature_uv: [0.15, 0.20],
        face_idx: Some(0),
        confidence: 0.92,
        scale_ratio: 1.0,
        method: MatchMethod::NeuralSface,
    };

    // Exact 100% zoom at Retina pixels_per_point = 2.0 => 1 native px = 0.5 egui pt = 1 display px.
    let vp_ref = compute_viewport(ViewportInputs {
        pane_rect: pane,
        full_dims: [4000, 3000],
        match_state: &ref_state,
        ref_feature_px: 600.0,
        zoom_mode: ZoomMode::Exact(1.0),
        pan_px: [0.0, 0.0],
        manual_nudge_px: [0.0, 0.0],
        match_scale: false,
        pixels_per_point: 2.0,
    });
    assert!((vp_ref.pts_per_src_px - 0.5).abs() < 1e-5);
    assert!((vp_ref.effective_pixel_zoom - 1.0).abs() < 1e-5);

    let ref_anchor_screen = vp_ref.uv_to_screen([0.30, 0.40]);
    assert!(ref_anchor_screen.distance(pane.center()) < 0.05);

    let vp_cand = compute_viewport(ViewportInputs {
        pane_rect: pane,
        full_dims: [4000, 3000],
        match_state: &cand_state,
        ref_feature_px: 600.0,
        zoom_mode: ZoomMode::Exact(1.0),
        pan_px: [0.0, 0.0],
        manual_nudge_px: [0.0, 0.0],
        match_scale: false,
        pixels_per_point: 2.0,
    });
    let cand_anchor_screen = vp_cand.uv_to_screen([0.70, 0.60]);
    assert!(cand_anchor_screen.distance(pane.center()) < 0.05);

    // Synced drag moves both subjects to the exact same offset on screen.
    let delta_px = synced_pan_delta_px(vec2(50.0, -30.0), &vp_ref);
    let vp_ref_panned = compute_viewport(ViewportInputs {
        pane_rect: pane,
        full_dims: [4000, 3000],
        match_state: &ref_state,
        ref_feature_px: 600.0,
        zoom_mode: ZoomMode::Exact(1.0),
        pan_px: delta_px,
        manual_nudge_px: [0.0, 0.0],
        match_scale: false,
        pixels_per_point: 2.0,
    });
    let vp_cand_panned = compute_viewport(ViewportInputs {
        pane_rect: pane,
        full_dims: [4000, 3000],
        match_state: &cand_state,
        ref_feature_px: 600.0,
        zoom_mode: ZoomMode::Exact(1.0),
        pan_px: delta_px,
        manual_nudge_px: [0.0, 0.0],
        match_scale: false,
        pixels_per_point: 2.0,
    });
    assert!(
        vp_ref_panned
            .uv_to_screen([0.30, 0.40])
            .distance(vp_cand_panned.uv_to_screen([0.70, 0.60]))
            < 0.05
    );

    // Round-trip screen_to_uv <-> uv_to_screen and manual nudge math.
    let sample_uv = [0.31, 0.41];
    let pt = vp_ref.uv_to_screen(sample_uv);
    let back = vp_ref.screen_to_uv(pt).unwrap();
    assert!((back[0] - sample_uv[0]).abs() < 1e-4 && (back[1] - sample_uv[1]).abs() < 1e-4);
    let nudge = manual_nudge_delta_px(vec2(10.0, -4.0), &vp_cand);
    assert!((nudge[0] + 20.0).abs() < 1e-3 && (nudge[1] - 8.0).abs() < 1e-3);

    // Native tile detection & strict pixel cap.
    assert!(vp_ref.needs_native_tile([1280, 960], 2.0));
    assert!(!vp_ref.needs_native_tile([4000, 3000], 2.0));
    let tile_rect = vp_ref.desired_tile_rect_px(DETAIL_TILE_EDGE).unwrap();
    assert!(tile_rect[2] <= 4000 && tile_rect[3] <= 3000);
    let tile_pixels =
        u64::from(tile_rect[2] - tile_rect[0]) * u64::from(tile_rect[3] - tile_rect[1]);
    assert!(tile_pixels <= u64::from(DETAIL_TILE_EDGE) * u64::from(DETAIL_TILE_EDGE));
}

#[test]
fn full_res_cache_bounds_memory_and_detail_loader_returns_native_1_to_1_pixels() {
    // 1. Bounded LRU cache eviction by count and bytes.
    let mut cache = FullResCache::new(100 * 100 * 4 * 2, 2);
    let img_a = RgbaImage::from_pixel(100, 100, Rgba([10, 20, 30, 255]));
    let img_b = RgbaImage::from_pixel(100, 100, Rgba([40, 50, 60, 255]));
    let img_c = RgbaImage::from_pixel(100, 100, Rgba([70, 80, 90, 255]));
    let huge = RgbaImage::from_pixel(400, 400, Rgba([1, 2, 3, 255]));
    assert_eq!(cache.len(), 0);
    assert!(!cache.insert(9, None, true, huge));
    assert!(cache.insert(0, None, true, img_a));
    assert!(cache.insert(1, None, true, img_b));
    assert_eq!(cache.len(), 2);
    assert!(cache.insert(2, None, true, img_c));
    assert_eq!(cache.len(), 2);
    assert!(cache.total_bytes() <= 100 * 100 * 4 * 2);

    // 2. Real 1:1 native pixel crop verification on a 1600x1200 PNG with 1px checkerboard detail.
    let dir = std::env::temp_dir().join(format!("rawr_follow_tile_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("native_detail.png");
    let big = RgbaImage::from_fn(1600, 1200, |x, y| {
        if (700..900).contains(&x) && (500..700).contains(&y) {
            if (x + y) % 2 == 0 {
                Rgba([245, 245, 245, 255])
            } else {
                Rgba([15, 15, 15, 255])
            }
        } else {
            Rgba([80, 90, 100, 255])
        }
    });
    big.save(&path).unwrap();

    // Direct crop check verifies exact native pixel alternation.
    let (crect, cropped) = crop_rgba_tile(&big, [700, 500, 828, 628]).unwrap();
    assert_eq!(crect, [700, 500, 828, 628]);
    assert_eq!(cropped.get_pixel(0, 0).0[0], 245);
    assert_eq!(cropped.get_pixel(1, 0).0[0], 15);

    let ctx = Context::default();
    let workers = Arc::new(AtomicUsize::new(0));
    let input = FrameInput {
        path: path.clone(),
        display_name: "native_detail.png".to_owned(),
        stamp: FileStamp::read(&path),
        active_sidecar: None,
        existing_faces: Vec::new(),
        curation: FrameCuration::default(),
    };
    let loader = DetailLoader::spawn(
        vec![input],
        dir.join("ai_cache"),
        Arc::new(LensDatabase::with_builtin_profiles()),
        None,
        &workers,
        &ctx,
    )
    .unwrap();

    let generation = loader.request_batch(vec![TileSpec {
        frame_idx: 0,
        rect_px: [700, 500, 828, 628],
    }]);
    let deadline = Instant::now() + Duration::from_secs(60);
    let tile = loop {
        if let Some(t) = loader.try_recv()
            && t.generation == generation
        {
            break t;
        }
        assert!(Instant::now() < deadline, "1:1 tile loader timed out");
        std::thread::sleep(Duration::from_millis(10));
    };
    assert_eq!(tile.full_dims, [1600, 1200]);
    assert_eq!(tile.rect_px, [700, 500, 828, 628]);
    assert_eq!(tile.image.resolution(), [128, 128]);
    assert!(tile.native_sharpness.is_some_and(|s| s > 0.35));
    assert!(tile.stale_warning.is_none());

    // Dropping loader cancels worker cleanly.
    drop(loader);
    let stop_deadline = Instant::now() + Duration::from_secs(15);
    while workers.load(Ordering::Acquire) > 0 && Instant::now() < stop_deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(workers.load(Ordering::Acquire), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn visible_slot_paging_and_sorting_pin_reference_cleanly() {
    let mk = |name: &str, sharp: f32, aligned: bool| {
        let mut rec = FrameRecord::new(FrameInput {
            path: PathBuf::from(name),
            display_name: name.to_owned(),
            stamp: None,
            active_sidecar: None,
            existing_faces: Vec::new(),
            curation: FrameCuration::default(),
        });
        rec.preview_sharpness = Some(sharp);
        rec.match_state = if aligned {
            MatchState::Matched {
                anchor_uv: [0.5, 0.5],
                feature_uv: [0.2, 0.2],
                face_idx: Some(0),
                confidence: 0.9,
                scale_ratio: 1.0,
                method: MatchMethod::NeuralSface,
            }
        } else {
            MatchState::Missing {
                reason: "none".to_owned(),
            }
        };
        rec
    };

    let frames = vec![
        mk("f0.png", 0.50, true),
        mk("f1.png", 0.90, true),
        mk("f2.png", 0.30, false),
        mk("f3.png", 0.70, true),
    ];
    let mut view = ViewState::new(frames.len());
    view.only_matched = true;
    view.sort_order = SortOrder::Sharpest;
    let ordered = build_ordered_indices(&frames, 0, &view);
    assert_eq!(ordered, vec![1, 3, 0]);

    let mut page = 0;
    let (vis_p0, pages) = compute_visible_slots(&ordered, 0, true, 2, &mut page);
    assert_eq!(pages, 2);
    assert_eq!(vis_p0, vec![0, 1]);
    page = 1;
    let (vis_p1, _) = compute_visible_slots(&ordered, 0, true, 2, &mut page);
    assert_eq!(vis_p1, vec![0, 3]);
}

#[test]
fn follow_subject_end_to_end_opens_aligns_curates_tracks_detail_and_cancels_on_stale_scope() {
    test_app("follow_subject_e2e", |app, folder| {
        let ctx = Context::default();
        let p0 = folder.join("SHOT_01.png");
        let p1 = folder.join("SHOT_02.png");
        let p2 = folder.join("SHOT_03.png");

        let sharp_ref = synthetic_portrait(220, 200, 100.0, 96.0, 46.0, true, true);
        let sharp_shifted = synthetic_portrait(220, 200, 126.0, 104.0, 46.0, true, true);
        let soft_blink = image::imageops::blur(
            &synthetic_portrait(220, 200, 110.0, 100.0, 46.0, false, false),
            2.4,
        );

        sharp_ref.save(&p0).unwrap();
        sharp_shifted.save(&p1).unwrap();
        soft_blink.save(&p2).unwrap();

        let orig_bytes: Vec<(PathBuf, Vec<u8>)> = [&p0, &p1, &p2]
            .into_iter()
            .map(|p| (p.clone(), std::fs::read(p).unwrap()))
            .collect();

        app.open(folder.to_owned(), &ctx);

        // 0. Selecting a single isolated photo with no nearby burst rejects cleanly.
        app.all.sort_by_key(|e| e.path.clone());
        for (i, entry) in app.all.iter_mut().enumerate() {
            entry.capture_timestamp_unix = Some(1000 + i as i64 * 120);
        }
        app.set_mode(WorkspaceMode::Library, &ctx);
        app.select(Some(p0.clone()), &ctx);
        app.open_follow_subject(&ctx);
        assert!(!app.follow_subject.is_open());
        assert!(app.error.is_some());
        app.error = None;

        // Seed an existing People face cluster hint to confirm reuse path works cleanly.
        app.people_state.clusters.push(FaceClusterPreview {
            photos: vec![
                (p0.clone(), [0.22, 0.20, 0.68, 0.76]),
                (p1.clone(), [0.34, 0.24, 0.80, 0.80]),
            ],
            name_input: String::new(),
        });

        // 1. Opening from Compare uses primary + candidate.
        app.select(Some(p0.clone()), &ctx);
        app.candidate = Some(p1.clone());
        app.set_mode(WorkspaceMode::Compare, &ctx);
        app.open_follow_subject(&ctx);
        assert!(app.follow_subject.is_open(), "{:?}", app.error);
        assert_eq!(app.follow_subject.session.as_ref().unwrap().frames.len(), 2);
        app.follow_subject.cancel();
        assert!(!app.follow_subject.is_open());

        // 2. Opening from Survey uses survey_paths.
        app.survey_paths = vec![p0.clone(), p1.clone(), p2.clone()];
        app.set_mode(WorkspaceMode::Survey, &ctx);
        app.open_follow_subject(&ctx);
        assert!(app.follow_subject.is_open(), "{:?}", app.error);
        assert_eq!(app.follow_subject.session.as_ref().unwrap().frames.len(), 3);

        // Wait for background analysis & initial alignment to finish.
        let modal_input = || RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
            ..Default::default()
        };
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            ctx.run_ui(modal_input(), |_| app.show_follow_subject(&ctx))
                .textures_delta
                .clear();
            let done = app
                .follow_subject
                .session
                .as_ref()
                .is_some_and(|s| s.initial_done && s.busy_status.is_none());
            if done {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "Follow Subject analysis timed out"
            );
            std::thread::sleep(Duration::from_millis(12));
        }

        let session = app.follow_subject.session.as_mut().unwrap();
        assert!(session.frames.iter().all(|f| f.loaded && f.error.is_none()));
        assert!(
            matches!(session.frames[0].match_state, MatchState::Reference { .. }),
            "frame 0 should be Reference: {:?}",
            session.frames[0].match_state
        );
        assert!(
            session.frames[1].match_state.is_aligned(),
            "shifted portrait should auto-align: {:?}",
            session.frames[1].match_state
        );

        // Exercise manual anchor override and reset, plus custom detail tracking.
        session.apply_manual_point(2, [0.50, 0.50]);
        assert!(matches!(
            session.frames[2].match_state,
            MatchState::Manual {
                method: MatchMethod::ManualPoint,
                ..
            }
        ));
        session.anchor_mode = AnchorMode::CustomDetail {
            ref_uv: [0.45, 0.45],
            half_extent_uv: [0.09, 0.09],
        };
        session.dispatch_rematch();

        let track_deadline = Instant::now() + Duration::from_secs(60);
        loop {
            ctx.run_ui(modal_input(), |_| app.show_follow_subject(&ctx))
                .textures_delta
                .clear();
            if app
                .follow_subject
                .session
                .as_ref()
                .is_some_and(|s| s.busy_status.is_none())
            {
                break;
            }
            assert!(Instant::now() < track_deadline, "detail tracking timed out");
            std::thread::sleep(Duration::from_millis(10));
        }

        // Quick curation inside Follow Subject persists safely without touching original photos.
        app.curate(Some(&p1), |c| {
            c.flag = PickFlag::Picked;
            c.rating = 5;
        })
        .unwrap();
        let sc = load_sidecar(&p1);
        assert_eq!(sc.curation.flag, PickFlag::Picked);
        assert_eq!(sc.curation.rating, 5);
        for (path, bytes) in orig_bytes {
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
        }

        // 3. Stale scope change automatically closes & cancels workers cleanly.
        app.bump_scope_session();
        app.show_follow_subject(&ctx);
        assert!(!app.follow_subject.is_open());

        // Wait until all background workers exit cleanly.
        let exit_deadline = Instant::now() + Duration::from_secs(30);
        while app.active_photo_workers.load(Ordering::Acquire) > 0 && Instant::now() < exit_deadline
        {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.active_photo_workers.load(Ordering::Acquire),
            0,
            "background workers must exit after cancel/close"
        );
    });
}
