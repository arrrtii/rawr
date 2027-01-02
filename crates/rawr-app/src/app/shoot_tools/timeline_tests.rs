use super::super::tests::test_app;
use super::*;
use rawr_catalog::load_sidecar;
use std::time::{Duration, Instant};

fn make_frame(
    name: &str,
    ts: Option<i64>,
    camera: Option<&str>,
    (iso, aperture, shutter): (Option<u32>, Option<f32>, Option<&str>),
    lighting: Option<timeline::LightingStats>,
    recipe: EditRecipe,
) -> timeline::ScannedFrame {
    timeline::ScannedFrame {
        meta: timeline::FrameMeta {
            path: PathBuf::from(name),
            capture_timestamp_unix: ts,
            mtime_unix: ts,
            camera_model: camera.map(str::to_owned),
            lens: None,
            iso,
            aperture,
            shutter: shutter.map(str::to_owned),
        },
        lighting,
        original: timeline::Adjustments::from_recipe(&recipe),
        failed: false,
    }
}

fn wait_ready(review: &mut Review, ctx: &Context) {
    let deadline = Instant::now() + Duration::from_secs(120);
    while matches!(review.stage, Stage::Reading(_)) && Instant::now() < deadline {
        review.poll(ctx);
        std::thread::sleep(Duration::from_millis(5));
    }
    if let Stage::Failed(err) = &review.stage {
        panic!("timeline scan failed: {err}");
    }
    assert!(
        matches!(review.stage, Stage::Ready),
        "timeline scan did not finish before deadline"
    );
}

fn wait_bulk(app: &mut RawrApp, ctx: &Context) {
    let deadline = Instant::now() + Duration::from_secs(120);
    while app.pending_bulk_edit.is_some() && Instant::now() < deadline {
        app.poll(ctx);
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        app.pending_bulk_edit.is_none(),
        "bulk edit did not finish before deadline"
    );
}

#[test]
fn chronological_ordering_and_time_weighted_interpolation() {
    let mut metas = vec![
        timeline::FrameMeta {
            path: PathBuf::from("c.jpg"),
            capture_timestamp_unix: Some(1_020),
            ..Default::default()
        },
        timeline::FrameMeta {
            path: PathBuf::from("a.jpg"),
            capture_timestamp_unix: Some(1_000),
            ..Default::default()
        },
        timeline::FrameMeta {
            path: PathBuf::from("b.jpg"),
            capture_timestamp_unix: Some(1_005),
            ..Default::default()
        },
    ];
    timeline::sort_chronologically(&mut metas);
    let ordered: Vec<_> = metas
        .iter()
        .map(|m| m.path.to_string_lossy().into_owned())
        .collect();
    assert_eq!(ordered, ["a.jpg", "b.jpg", "c.jpg"]);

    let light = Some(timeline::LightingStats {
        mid: 0.5,
        warmth: 0.0,
        tint: 0.0,
        cast_light: 0.5,
    });
    let mut state = timeline::State::default();
    state.push_scanned(make_frame(
        "a.jpg",
        Some(1_000),
        Some("Sony A7 IV"),
        (Some(100), Some(2.8), Some("1/250s")),
        light,
        EditRecipe {
            exposure: 0.0,
            temperature: 0.0,
            shadows: 0.0,
            ..Default::default()
        },
    ));
    state.push_scanned(make_frame(
        "b.jpg",
        Some(1_005),
        Some("Sony A7 IV"),
        (Some(100), Some(2.8), Some("1/250s")),
        light,
        EditRecipe::default(),
    ));
    state.push_scanned(make_frame(
        "c.jpg",
        Some(1_020),
        Some("Sony A7 IV"),
        (Some(100), Some(2.8), Some("1/250s")),
        light,
        EditRecipe {
            exposure: 2.0,
            temperature: 40.0,
            shadows: 20.0,
            ..Default::default()
        },
    ));
    state.finalize_scan();
    // Mark frame 0 as a keyframe explicitly (frame 2 is already auto-marked because it was edited).
    state.toggle_keyframe(0);
    assert!(state.frames[0].keyframe && state.frames[2].keyframe);
    assert!(state.stops.iter().all(|s| !s.active));
    // Elapsed time: (1005 - 1000) / (1020 - 1000) = 0.25.
    assert!((state.frames[1].proposed.exposure - 0.5).abs() < 1e-3);
    assert!((state.frames[1].proposed.temperature - 10.0).abs() < 1e-2);
    assert!((state.frames[1].proposed.shadows - 5.0).abs() < 1e-2);

    // Same-second burst falls back smoothly across identical timestamps.
    let mut burst = timeline::State::default();
    for (i, ev) in [0.0, 0.0, 1.0].into_iter().enumerate() {
        burst.push_scanned(make_frame(
            &format!("burst_{i}.jpg"),
            Some(2_000),
            Some("Sony A7 IV"),
            (None, None, None),
            light,
            EditRecipe {
                exposure: ev,
                ..Default::default()
            },
        ));
    }
    burst.finalize_scan();
    burst.toggle_keyframe(0);
    assert!((burst.frames[1].proposed.exposure - 0.5).abs() < 1e-3);
}

#[test]
fn stops_detected_at_camera_exposure_and_lighting_changes_block_interpolation() {
    let daylight = Some(timeline::LightingStats {
        mid: 0.65,
        warmth: 0.02,
        tint: 0.0,
        cast_light: 0.65,
    });
    let tungsten = Some(timeline::LightingStats {
        mid: 0.64,
        warmth: 0.75,
        tint: 0.05,
        cast_light: 0.64,
    });
    let dim_room = Some(timeline::LightingStats {
        mid: 0.20,
        warmth: 0.75,
        tint: 0.05,
        cast_light: 0.20,
    });

    let mut state = timeline::State::default();
    // 0: outdoor Sony (edited keyframe)
    state.push_scanned(make_frame(
        "0.jpg",
        Some(100),
        Some("Sony A7 IV"),
        (Some(100), Some(2.8), Some("1/500s")),
        daylight,
        EditRecipe {
            exposure: 0.4,
            ..Default::default()
        },
    ));
    // 1: same ambient EV100 (f/4 + ISO 200 compensates exactly -> NO stop)
    state.push_scanned(make_frame(
        "1.jpg",
        Some(110),
        Some("Sony A7 IV"),
        (Some(200), Some(4.0), Some("1/500s")),
        daylight,
        EditRecipe::default(),
    ));
    // 2: different camera body -> CameraChanged stop
    state.push_scanned(make_frame(
        "2.jpg",
        Some(120),
        Some("Canon EOS R5"),
        (Some(200), Some(4.0), Some("1/500s")),
        daylight,
        EditRecipe::default(),
    ));
    // 3: huge camera EV100 shift -> CameraExposureJump stop
    state.push_scanned(make_frame(
        "3.jpg",
        Some(130),
        Some("Canon EOS R5"),
        (Some(3200), Some(2.0), Some("1/60s")),
        daylight,
        EditRecipe::default(),
    ));
    // 4: sudden WB color cast shift -> LightingColor stop
    state.push_scanned(make_frame(
        "4.jpg",
        Some(140),
        Some("Canon EOS R5"),
        (Some(3200), Some(2.0), Some("1/60s")),
        tungsten,
        EditRecipe::default(),
    ));
    // 5: sudden brightness drop -> LightingBrightness stop (edited keyframe)
    state.push_scanned(make_frame(
        "5.jpg",
        Some(150),
        Some("Canon EOS R5"),
        (Some(3200), Some(2.0), Some("1/60s")),
        dim_room,
        EditRecipe {
            exposure: 1.8,
            ..Default::default()
        },
    ));
    state.finalize_scan();

    assert_eq!(state.stops.len(), 5);
    assert!(state.stops[0].detected.is_none() && !state.stops[0].active);
    assert!(matches!(
        state.stops[1].detected,
        Some(timeline::BreakReason::CameraChanged { .. })
    ));
    assert!(matches!(
        state.stops[2].detected,
        Some(timeline::BreakReason::CameraExposureJump { .. })
    ));
    assert!(matches!(
        state.stops[3].detected,
        Some(timeline::BreakReason::LightingColor { .. })
    ));
    assert!(matches!(
        state.stops[4].detected,
        Some(timeline::BreakReason::LightingBrightness { .. })
    ));

    // Segment 0 holds frame 0's +0.4 EV onto frame 1, and STOPS before frame 2.
    assert!((state.frames[1].proposed.exposure - 0.4).abs() < 1e-3);
    assert!(state.frames[2].proposed.exposure.abs() < 1e-3);
    assert!(state.frames[3].proposed.exposure.abs() < 1e-3);
    assert!(state.frames[4].proposed.exposure.abs() < 1e-3);
    assert!((state.frames[5].proposed.exposure - 1.8).abs() < 1e-3);

    // Toggling all stops off bridges frame 0 (+0.4) to frame 5 (+1.8), then reset restores them.
    for b in 1..=4 {
        state.toggle_stop(b);
    }
    assert!(state.has_custom_stops());
    assert!(state.frames[2].proposed.exposure > 0.5 && state.frames[2].proposed.exposure < 1.7);
    state.reset_auto_stops();
    assert!(!state.has_custom_stops());
    assert!(state.frames[2].proposed.exposure.abs() < 1e-3);
}

#[test]
fn keyframe_editing_group_filters_and_hold_edges_behave_consistently() {
    let light = Some(timeline::LightingStats {
        mid: 0.5,
        warmth: 0.0,
        tint: 0.0,
        cast_light: 0.5,
    });
    let mut state = timeline::State::default();
    for i in 0..4 {
        state.push_scanned(make_frame(
            &format!("f{i}.jpg"),
            Some(100 + i * 10),
            Some("Cam"),
            (None, None, None),
            light,
            EditRecipe::default(),
        ));
    }
    state.finalize_scan();
    // All neutral -> start & end seeded as keyframes, 0 proposed changes initially.
    assert!(state.frames[0].keyframe && state.frames[3].keyframe);
    assert_eq!(state.counts().3, 0);

    // Editing frame 1 promotes it to a keyframe automatically.
    state.toggle_keyframe(0);
    state.set_keyframe_values(
        1,
        timeline::Adjustments {
            exposure: 1.0,
            temperature: 24.0,
            ..Default::default()
        },
    );
    assert!(state.frames[1].keyframe);
    // Frame 0 is before first keyframe (1): holds 1.0 EV when hold_edges == true.
    assert!((state.frames[0].proposed.exposure - 1.0).abs() < 1e-3);
    // Frame 2 is halfway between keyframe 1 (1.0, 24) and keyframe 3 (0.0, 0).
    assert!((state.frames[2].proposed.exposure - 0.5).abs() < 1e-3);
    assert!((state.frames[2].proposed.temperature - 12.0).abs() < 1e-2);

    // Disabling hold_edges leaves frame 0 untouched.
    state.options.hold_edges = false;
    state.recompute();
    assert!(state.frames[0].proposed.exposure.abs() < 1e-3);
    assert!(!state.frame_has_change(0));

    // Disabling White balance keeps temperature untouched on interpolated frames.
    state.options.wb = false;
    state.recompute();
    assert!((state.frames[2].proposed.exposure - 0.5).abs() < 1e-3);
    assert!(state.frames[2].proposed.temperature.abs() < 1e-3);

    // Resetting keyframe 1 returns all proposed changes to zero.
    state.reset_keyframe(1);
    assert_eq!(state.counts().3, 0);
}

#[test]
fn shoot_timeline_end_to_end_ui_stops_apply_stale_guard_and_undo() {
    test_app("shoot_timeline_e2e", |app, folder| {
        let ctx = Context::default();
        if let Err(e) = rawr_gpu::HeadlessGpu::with_lens_db(app.lens_db.clone()) {
            assert!(
                std::env::var_os("RAWR_FORCE_FALLBACK_ADAPTER").is_none(),
                "{e}"
            );
            return;
        }
        // Frames 0..=2: gradual daylight. Frames 3..=4: sudden dim warm lighting -> stop.
        let colors = [
            [185, 185, 185],
            [168, 168, 168],
            [152, 152, 152],
            [68, 50, 34],
            [64, 48, 32],
        ];
        let paths: Vec<PathBuf> = colors
            .into_iter()
            .enumerate()
            .map(|(i, rgb)| {
                let path = folder.join(format!("shot_{i:02}.png"));
                image::RgbImage::from_pixel(96, 64, image::Rgb(rgb))
                    .save(&path)
                    .unwrap();
                path
            })
            .collect();

        // Seed existing recipes and unrelated settings to verify preservation.
        let mut s0 = load_sidecar(&paths[0]);
        s0.active_recipe_mut().exposure = 0.2;
        s0.active_recipe_mut().temperature = 10.0;
        s0.active_recipe_mut().optics.distortion = 7.0;
        app.catalog.persist_sidecar(&paths[0], &s0).unwrap();

        let mut s1 = load_sidecar(&paths[1]);
        s1.active_recipe_mut().optics.vignette_fix = 9.0;
        app.catalog.persist_sidecar(&paths[1], &s1).unwrap();

        let mut s2 = load_sidecar(&paths[2]);
        s2.active_recipe_mut().exposure = 1.0;
        s2.active_recipe_mut().temperature = 30.0;
        app.catalog.persist_sidecar(&paths[2], &s2).unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(paths[0].clone()), &ctx);
        app.selected_paths = paths.iter().cloned().collect();

        app.start_shoot_timeline(&ctx);
        let mut review = app
            .shoot_review
            .take()
            .expect("Shoot Timeline review should open");
        wait_ready(&mut review, &ctx);

        assert_eq!(review.rows.len(), 5);
        assert!(review.rows.iter().all(|r| !r.failed));
        {
            let session = review.timeline.as_mut().expect("timeline session");
            // Lighting change stop detected between frame 2 and frame 3.
            assert!(
                session.state.stops[2].active,
                "expected lighting stop between daylight frame 2 and dim warm frame 3"
            );
            assert!(!session.state.stops[0].active);
            assert!(!session.state.stops[1].active);
            assert!(!session.state.stops[3].active);
            // Frame 1 interpolated midway between frame 0 (0.2, 10) and frame 2 (1.0, 30).
            assert!((session.state.frames[1].proposed.exposure - 0.6).abs() < 0.05);
            assert!((session.state.frames[1].proposed.temperature - 20.0).abs() < 0.5);
            // Segment 1 (frames 3..=4) unaffected across the lighting stop.
            assert!(!session.state.frame_has_change(3));
            assert!(!session.state.frame_has_change(4));

            // A thumbnail from the preceding slider position must disappear
            // immediately, even when both positions propose a change.
            session.state.preview_revision[1] = session.state.revision;
            review.rows[1].after =
                Some(egui::ColorImage::filled([1, 1], egui::Color32::RED).into());

            // Edit active photo keyframe 0 (0.2 -> 0.4 EV) and pin keyframe 3 in segment 1 (1.4 EV).
            let mut k0 = session.state.frames[0].key_values;
            k0.exposure = 0.4;
            session.state.set_keyframe_values(0, k0);
            session.state.set_keyframe_values(
                3,
                timeline::Adjustments {
                    exposure: 1.4,
                    ..Default::default()
                },
            );
            session.state.sync_rows(&mut review.rows);
            assert!(review.rows[1].after.is_none());
            assert_eq!(session.state.preview_revision[1], 0);
            assert!((session.state.frames[1].proposed.exposure - 0.7).abs() < 0.05);
            assert!((session.state.frames[4].proposed.exposure - 1.4).abs() < 0.05);
        }

        // Verify both Editor and Review tabs render cleanly.
        for tab in [timeline::Tab::Editor, timeline::Tab::Review] {
            review.timeline.as_mut().unwrap().state.tab = tab;
            let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
                review.panel(ui.ctx());
            });
            out.textures_delta.clear();
            assert!(!out.shapes.is_empty());
        }

        // Externally edit frame 4 (must be skipped as stale) and curate frame 1 (must be preserved).
        let mut stale4 = load_sidecar(&paths[4]);
        stale4.active_recipe_mut().exposure = -0.8;
        app.catalog.persist_sidecar(&paths[4], &stale4).unwrap();
        app.catalog
            .update_curation_quick(&paths[1], |c| c.rating = 3)
            .unwrap();

        // Guarded batch apply (including active photo paths[0]).
        review.apply(app);
        assert!(app.pending_bulk_edit.is_some());
        wait_bulk(app, &ctx);
        assert!(app.batch_history.available());

        // Frame 0 (active photo) updated on disk AND reloaded into app.recipe; optics preserved.
        let after0 = load_sidecar(&paths[0]);
        assert!((after0.active_recipe().exposure - 0.4).abs() < 1e-3);
        assert_eq!(after0.active_recipe().optics.distortion, 7.0);
        assert!((app.recipe.exposure - 0.4).abs() < 1e-3);

        // Frame 1 interpolated; unrelated vignette_fix & concurrent rating preserved.
        let after1 = load_sidecar(&paths[1]);
        assert!((after1.active_recipe().exposure - 0.7).abs() < 0.05);
        assert!((after1.active_recipe().temperature - 20.0).abs() < 0.5);
        assert_eq!(after1.active_recipe().optics.vignette_fix, 9.0);
        assert_eq!(after1.curation.rating, 3);

        // Frame 3 keyframe written.
        let after3 = load_sidecar(&paths[3]);
        assert!((after3.active_recipe().exposure - 1.4).abs() < 1e-3);

        // Frame 4 skipped because its recipe changed after review scan.
        let after4 = load_sidecar(&paths[4]);
        assert_eq!(after4.active_recipe(), stale4.active_recipe());

        // Single batch Undo restores all modified photos including active photo while keeping rating.
        app.undo_batch();
        wait_bulk(app, &ctx);
        assert!((load_sidecar(&paths[0]).active_recipe().exposure - 0.2).abs() < 1e-3);
        assert!((app.recipe.exposure - 0.2).abs() < 1e-3);
        assert_eq!(load_sidecar(&paths[1]).active_recipe(), s1.active_recipe());
        assert_eq!(load_sidecar(&paths[1]).curation.rating, 3);
        assert_eq!(
            load_sidecar(&paths[3]).active_recipe(),
            &EditRecipe::default()
        );
        assert_eq!(
            load_sidecar(&paths[4]).active_recipe(),
            stale4.active_recipe()
        );
    });
}

#[test]
fn shoot_timeline_filters_videos_and_preserves_corrupt_sidecars() {
    test_app("shoot_timeline_guards", |app, folder| {
        let ctx = Context::default();
        let photo = folder.join("only_one.png");
        let video = folder.join("clip.mp4");
        image::RgbImage::from_pixel(32, 24, image::Rgb([120, 120, 120]))
            .save(&photo)
            .unwrap();
        std::fs::write(&video, b"not-a-real-mp4").unwrap();
        app.open(folder.to_owned(), &ctx);
        app.select(Some(photo.clone()), &ctx);
        app.selected_paths.insert(photo.clone());
        app.selected_paths.insert(video);

        // Only 1 non-video photo selected -> refuses cleanly with an error.
        app.start_shoot_timeline(&ctx);
        assert!(app.shoot_review.is_none());
        assert!(app.error.is_some());

        if let Err(e) = rawr_gpu::HeadlessGpu::with_lens_db(app.lens_db.clone()) {
            assert!(
                std::env::var_os("RAWR_FORCE_FALLBACK_ADAPTER").is_none(),
                "{e}"
            );
            return;
        }
        // Corrupt sidecar on second photo must stay untouched and mark only that row failed.
        let corrupt_photo = folder.join("corrupt.png");
        image::RgbImage::from_pixel(32, 24, image::Rgb([120, 120, 120]))
            .save(&corrupt_photo)
            .unwrap();
        let corrupt_sidecar = folder.join("corrupt.rawr.json");
        let corrupt_bytes = b"{not valid json!!!";
        std::fs::write(&corrupt_sidecar, corrupt_bytes).unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(photo.clone()), &ctx);
        app.selected_paths = [photo.clone(), corrupt_photo.clone()].into_iter().collect();
        app.error = None;
        app.start_shoot_timeline(&ctx);
        let mut review = app.shoot_review.take().expect("review should open");
        wait_ready(&mut review, &ctx);
        let corrupt_row = review
            .rows
            .iter()
            .find(|r| r.path == corrupt_photo)
            .expect("corrupt row present");
        assert!(corrupt_row.failed);
        assert!(!corrupt_row.selected());
        assert_eq!(std::fs::read(&corrupt_sidecar).unwrap(), corrupt_bytes);
    });
}
