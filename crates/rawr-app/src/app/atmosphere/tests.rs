use super::super::tests::test_app;
use super::super::types::MAX_LOCAL_MASKS;
use super::settings::{ATMOSPHERE_GROUP, Preset, Settings, View, replaceable_atmosphere_indices};
use super::*;
use engine::{AlignedDepth, Frame};
use rawr_ai::{AiMaskTarget, GeneratedMask};
use rawr_core::{
    GeometrySettings, LocalAdjustments, LocalMask, MaskCombineOp, RelightDepth, SubMask,
};
use rawr_decode::generate_synthetic_bayer_raw;
use std::time::Instant;

fn make_frame(width: u32, height: u32, pixel: impl Fn(u32, u32) -> [u16; 4]) -> Frame {
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            rgba.extend_from_slice(&pixel(x, y));
        }
    }
    Frame::read(width, height, &rgba, &AtomicBool::new(false)).unwrap()
}

fn make_depth(width: u32, height: u32, near: impl Fn(u32, u32) -> u8) -> RelightDepth {
    let mut pixels = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            pixels.push(near(x, y));
        }
    }
    RelightDepth::new(width, height, pixels).unwrap()
}

fn raster_alpha(mask: &LocalMask) -> &[u8] {
    match &mask.sub_masks[0] {
        SubMask::Raster { alpha_r8, .. } => alpha_r8,
        other => panic!("expected raster submask, got {other:?}"),
    }
}

fn run_atmosphere_ui(ctx: &Context, app: &mut RawrApp) {
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1280.0, 860.0),
        )),
        ..Default::default()
    };
    ctx.run_ui(input, |ui| app.show_atmosphere(ui.ctx()))
        .textures_delta
        .clear();
}

#[test]
fn morning_fog_protects_near_foreground_and_respects_height_and_color() {
    let cancel = AtomicBool::new(false);
    let (w, h) = (64, 48);
    let frame = make_frame(w, h, |_, _| [14_000, 16_000, 14_000, 65_535]);
    // Left half is near foreground (235); right half is distant valley/sky (20).
    let depth = make_depth(w, h, |x, _| if x < w / 2 { 235 } else { 20 });
    let aligned = frame.align_depth(&depth, &cancel).unwrap();

    let mut settings = Settings::from_preset(Preset::MorningFog);
    settings.fog_start_depth = 0.42;
    settings.height = 35.0;
    settings.density = 72.0;
    settings.near_protection = 92.0;
    settings.diffusion = 0.0;
    settings.color = [160, 198, 240];
    settings.color_strength = 65.0;

    let (masks, _fields) = frame
        .build_masks(&aligned, &settings, true, &cancel)
        .unwrap();
    assert_eq!(masks.len(), 2);
    assert_eq!(masks[0].auto_group.as_deref(), Some(ATMOSPHERE_GROUP));
    assert_eq!(masks[1].auto_group.as_deref(), Some(ATMOSPHERE_GROUP));
    assert!(masks[0].opacity > 0.25 && masks[0].opacity <= 1.0);
    assert!(masks[0].adjustments.dehaze < -60.0);
    assert!(masks[1].adjustments.temperature < -10.0);
    assert!(matches!(
        &masks[1].sub_masks[0],
        SubMask::Linked { mask_id, op: MaskCombineOp::Add } if mask_id == &masks[0].id
    ));

    let alpha = raster_alpha(&masks[0]);
    let near_px = alpha[(40 * w + 10) as usize];
    let far_valley_px = alpha[(42 * w + 52) as usize];
    let far_sky_px = alpha[(4 * w + 52) as usize];
    assert_eq!(near_px, 0, "near foreground subject must stay protected");
    assert!(
        far_valley_px > 180,
        "distant low valley should receive dense morning fog, got {far_valley_px}"
    );
    assert!(
        far_sky_px < far_valley_px / 2,
        "low height should keep upper sky much clearer than valley ({far_sky_px} vs {far_valley_px})"
    );

    // Raising height to 100% extends haze into the upper sky too.
    settings.height = 100.0;
    let (tall_masks, _) = frame
        .build_masks(&aligned, &settings, true, &cancel)
        .unwrap();
    let tall_sky_px = raster_alpha(&tall_masks[0])[(4 * w + 52) as usize];
    assert!(
        tall_sky_px > 180,
        "full height should fill distant upper sky, got {tall_sky_px}"
    );

    // Rendered preview lifts distant misty valley while keeping near foreground unchanged.
    let orig = preview::render_local_masks(&frame, &[], &cancel).unwrap();
    let foggy = preview::render_local_masks(&frame, &masks, &cancel).unwrap();
    assert_eq!(foggy[(10, 40)], orig[(10, 40)]);
    let valley_before = orig[(52, 42)];
    let valley_after = foggy[(52, 42)];
    assert!(valley_after.b() > valley_before.b() + 25);
    assert!(
        valley_after.b() > valley_after.r(),
        "cool fog color should tint lifted mist blue ({valley_after:?})"
    );

    // Generated masks survive standard sidecar JSON serialization losslessly.
    let round_trip: Vec<LocalMask> =
        serde_json::from_slice(&serde_json::to_vec(&masks).unwrap()).unwrap();
    assert_eq!(round_trip, masks);
}

#[test]
fn atmospheric_perspective_softens_distant_contrast_and_cools_background() {
    let cancel = AtomicBool::new(false);
    let frame = make_frame(48, 36, |x, y| {
        if (x + y) % 2 == 0 {
            [36_000, 28_000, 18_000, 65_535]
        } else {
            [14_000, 16_000, 12_000, 65_535]
        }
    });
    let depth = make_depth(48, 36, |x, _| if x < 16 { 235 } else { 15 });
    let aligned = frame.align_depth(&depth, &cancel).unwrap();

    let mut settings = Settings::from_preset(Preset::AtmosphericPerspective);
    settings.fog_start_depth = 0.40;
    let (masks, _) = frame
        .build_masks(&aligned, &settings, true, &cancel)
        .unwrap();
    assert!(masks.len() >= 2);
    let haze = &masks[0].adjustments;
    assert!(haze.contrast < -30.0);
    assert!(haze.saturation < -35.0);
    assert!(haze.clarity < -25.0);
    assert!(haze.dehaze < -55.0);
    assert!(masks[1].adjustments.temperature < -15.0);
    assert_eq!(raster_alpha(&masks[0])[18 * 48 + 4], 0);
    assert!(raster_alpha(&masks[0])[18 * 48 + 40] > 180);
}

#[test]
fn sunset_glow_tracks_draggable_sun_and_warms_sun_side() {
    let cancel = AtomicBool::new(false);
    let frame = make_frame(64, 48, |_, _| [20_000, 20_000, 20_000, 65_535]);
    let depth = make_depth(64, 48, |_, y| if y > 36 { 235 } else { 20 });
    let aligned = frame.align_depth(&depth, &cancel).unwrap();

    let mut settings = Settings::from_preset(Preset::SunsetGlow);
    settings.density = 0.0;
    settings.aerial_perspective = 0.0;
    settings.diffusion = 0.0;
    settings.rays_intensity = 0.0;
    settings.fog_start_depth = 0.40;
    settings.sun_uv = [0.18, 0.22];

    let (left_masks, _) = frame
        .build_masks(&aligned, &settings, true, &cancel)
        .unwrap();
    assert_eq!(left_masks.len(), 1);
    let left_alpha = raster_alpha(&left_masks[0]);
    assert!(left_alpha[10 * 64 + 12] > left_alpha[10 * 64 + 54] + 60);
    assert!(
        left_alpha[44 * 64 + 12] < 20,
        "near foreground below sunset must remain protected"
    );

    let warmed = preview::render_local_masks(&frame, &left_masks, &cancel).unwrap();
    let sun_px = warmed[(12, 10)];
    assert!(
        sun_px.r() > sun_px.b() + 18,
        "sunset glow should warm sun-side pixels ({sun_px:?})"
    );

    settings.sun_uv = [0.82, 0.22];
    let (right_masks, _) = frame
        .build_masks(&aligned, &settings, true, &cancel)
        .unwrap();
    let right_alpha = raster_alpha(&right_masks[0]);
    assert!(right_alpha[10 * 64 + 54] > right_alpha[10 * 64 + 12] + 60);
}

#[test]
fn depth_aware_light_diffusion_blooms_distant_highlights_while_protecting_near_subject() {
    let cancel = AtomicBool::new(false);
    let frame = make_frame(64, 48, |x, y| {
        if (44..=52).contains(&x) && (12..=20).contains(&y) {
            [64_000, 62_000, 58_000, 65_535]
        } else {
            [12_000, 12_000, 12_000, 65_535]
        }
    });
    let depth = make_depth(64, 48, |x, _| if x < 24 { 240 } else { 15 });
    let aligned = frame.align_depth(&depth, &cancel).unwrap();

    let mut settings = Settings::from_preset(Preset::LightDiffusion);
    settings.density = 0.0;
    settings.aerial_perspective = 0.0;
    settings.sunset_glow = 0.0;
    settings.rays_intensity = 0.0;
    settings.fog_start_depth = 0.40;
    settings.diffusion = 85.0;
    settings.near_protection = 95.0;

    let (masks, _) = frame
        .build_masks(&aligned, &settings, true, &cancel)
        .unwrap();
    assert_eq!(masks.len(), 1);
    let alpha = raster_alpha(&masks[0]);
    // Distant air right beside the bright patch blooms (where emit itself is 0);
    // near foreground stays strongly protected.
    let halo = alpha[16 * 64 + 42];
    let near_fg = alpha[16 * 64 + 8];
    assert!(halo > 60, "expected highlight diffusion halo, got {halo}");
    assert!(
        near_fg < 15,
        "near foreground subject must stay protected from diffusion, got {near_fg}"
    );
}

#[test]
fn volumetric_rays_cast_directional_occlusion_behind_foreground_occluder() {
    let cancel = AtomicBool::new(false);
    let (w, h) = (80, 64);
    let frame = make_frame(w, h, |_, _| [16_000, 17_000, 18_000, 65_535]);
    // Solid near occluder block centered between the sun and lower-center valley.
    let aligned = AlignedDepth {
        width: w as usize,
        height: h as usize,
        near: (0..h)
            .flat_map(|y| {
                (0..w).map(move |x| {
                    let in_pillar = (36..=44).contains(&x) && (24..=38).contains(&y);
                    if in_pillar { 0.92 } else { 0.14 }
                })
            })
            .collect(),
    };

    let mut settings = Settings::from_preset(Preset::VolumetricRays);
    settings.density = 0.0;
    settings.aerial_perspective = 0.0;
    settings.sunset_glow = 0.0;
    settings.diffusion = 0.0;
    settings.fog_start_depth = 0.35;
    settings.height = 100.0;
    settings.rays_intensity = 90.0;
    settings.rays_length = 85.0;
    settings.rays_occlusion = 90.0;
    settings.sun_uv = [0.50, 0.08];

    let (masks, _) = frame
        .build_masks(&aligned, &settings, true, &cancel)
        .unwrap();
    assert_eq!(masks.len(), 1);
    let alpha = raster_alpha(&masks[0]);

    let shadowed = alpha[(50 * w + 40) as usize];
    let unoccluded = alpha[(50 * w + 66) as usize];
    let on_pillar = alpha[(31 * w + 40) as usize];
    assert!(
        unoccluded > shadowed.saturating_add(70),
        "expected crisp directional shadow behind occluder (shadowed={shadowed}, unoccluded={unoccluded})"
    );
    assert!(
        on_pillar < 20,
        "foreground occluder itself must stay protected (on_pillar={on_pillar})"
    );

    // Dragging the sun to the right clears the ray path to the lower-center pixel.
    settings.sun_uv = [0.85, 0.12];
    let (shifted, _) = frame
        .build_masks(&aligned, &settings, true, &cancel)
        .unwrap();
    let now_lit = raster_alpha(&shifted[0])[(50 * w + 40) as usize];
    assert!(
        now_lit > shadowed.saturating_add(60),
        "moving sun should shift directional shafts (was {shadowed}, now {now_lit})"
    );
}

#[test]
fn preview_matches_committed_local_masks_and_renders_all_view_modes() {
    let cancel = AtomicBool::new(false);
    let frame = make_frame(48, 32, |x, y| {
        [
            (x * 900) as u16,
            (y * 1400) as u16,
            ((x + y) * 500) as u16,
            65_535,
        ]
    });
    let depth = make_depth(48, 32, |x, _| ((x * 255) / 47) as u8);
    let aligned = frame.align_depth(&depth, &cancel).unwrap();

    let mut settings = Settings::from_preset(Preset::SunsetGlow);
    settings.view = View::Atmosphere;
    let (masks, _) = frame
        .build_masks(&aligned, &settings, true, &cancel)
        .unwrap();
    let from_preview = preview::render_preview(&frame, &aligned, &settings, true, &cancel).unwrap();
    let from_masks = preview::render_local_masks(&frame, &masks, &cancel).unwrap();
    assert_eq!(from_preview.resolution(), [48, 32]);
    assert_eq!(from_preview.pixels(), from_masks.pixels());

    for view in [View::Original, View::DepthMap, View::EffectMask] {
        settings.view = view;
        let rendered =
            preview::render_preview(&frame, &aligned, &settings, false, &cancel).unwrap();
        assert_eq!(rendered.resolution(), [48, 32]);
    }
}

#[test]
fn invalid_frames_oversized_inputs_and_cancellation_behave_safely() {
    let cancel = AtomicBool::new(false);
    assert!(Frame::read(0, 10, &[], &cancel).is_none());
    assert!(Frame::read(10, 0, &[], &cancel).is_none());
    assert!(Frame::read(4, 4, &[0u16; 12], &cancel).is_none());
    assert!(Frame::read(u32::MAX, u32::MAX, &[], &cancel).is_none());

    // Oversized frames downsample safely within AI_MASK_DIM.
    let big = vec![32_000u16; (1200 * 4) * 4];
    let ds = Frame::read(1200, 4, &big, &cancel).unwrap();
    assert!(ds.width <= AI_MASK_DIM as usize);
    assert!(ds.height <= AI_MASK_DIM as usize);

    let frame = make_frame(32, 24, |_, _| [24_000, 24_000, 24_000, 65_535]);
    let depth = make_depth(32, 24, |_, _| 40);
    let aligned = frame.align_depth(&depth, &cancel).unwrap();

    cancel.store(true, Ordering::Release);
    assert!(Frame::read(2, 2, &[0u16; 16], &cancel).is_none());
    assert!(frame.align_depth(&depth, &cancel).is_none());
    assert!(
        frame
            .build_masks(
                &aligned,
                &Settings::from_preset(Preset::VolumetricRays),
                true,
                &cancel
            )
            .is_none()
    );
    assert!(
        preview::render_preview(&frame, &aligned, &Settings::default(), true, &cancel).is_none()
    );
}

#[test]
fn drag_coalesces_requests_and_refines_once_on_release() {
    let (send, requests) = mpsc::sync_channel(1);
    let (_results, receive) = mpsc::sync_channel(4);
    let mut session = Session {
        photo: 1,
        revision: 1,
        geometry: GeometrySettings::default(),
        image: Weak::new(),
        replace_existing: false,
        cancel: Arc::new(AtomicBool::new(false)),
        send,
        receive,
        panel: panel::Panel::default(),
        depth: None,
        depth_initialized: true,
        submitted: Settings::default(),
        moving: false,
        pending: false,
        rebuilding_depth: false,
        rebuild_requested: false,
        applying: false,
    };

    session.panel.settings.fog_start_depth = 0.25;
    session.dispatch(true).unwrap();
    assert!(matches!(
        requests.try_recv(),
        Ok(Request::Preview { moving: true, .. })
    ));

    for i in 1..=500 {
        session.panel.settings.sun_uv[0] = i as f32 / 500.0;
        session.dispatch(true).unwrap();
    }
    assert!(requests.try_recv().is_err());

    session.pending = false;
    session.dispatch(true).unwrap();
    assert!(matches!(
        requests.try_recv(),
        Ok(Request::Preview { settings, moving: true }) if settings == session.panel.settings
    ));

    session.pending = false;
    session.dispatch(false).unwrap();
    assert!(matches!(
        requests.try_recv(),
        Ok(Request::Preview { moving: false, .. })
    ));

    session.pending = false;
    session.dispatch(false).unwrap();
    assert!(requests.try_recv().is_err());

    session.rebuild_requested = true;
    session.dispatch(false).unwrap();
    assert!(matches!(requests.try_recv(), Ok(Request::RebuildDepth(_))));

    session.pending = false;
    session.applying = true;
    session.dispatch(false).unwrap();
    assert!(matches!(
        requests.try_recv(),
        Ok(Request::Apply(settings)) if settings == session.panel.settings
    ));
}

#[test]
fn reuses_existing_depth_sources_and_skips_stale_geometry() {
    test_app("atmosphere_depth_reuse", |app, _| {
        app.open_in_memory_develop(Arc::new(generate_synthetic_bayer_raw(96, 64)));
        assert!(app.existing_atmosphere_depth().is_none());

        // 1. Reuses Lens Blur depth when geometry matches, skips when geometry changes.
        app.apply_lens_blur_depth(GeneratedMask {
            target: AiMaskTarget::Depth,
            width: 4,
            height: 2,
            alpha_r8: vec![10, 40, 120, 220, 20, 60, 140, 240],
            engine_label: "Test".to_owned(),
            elapsed_ms: 1.0,
        });
        let (reused, _) = app.existing_atmosphere_depth().unwrap();
        assert_eq!(reused.size(), [4, 2]);
        assert_eq!(reused.pixels()[3], 220);

        app.recipe.geometry.straighten_deg = 5.0;
        assert!(app.existing_atmosphere_depth().is_none());
        app.recipe.geometry.straighten_deg = 0.0;

        // 2. Non-stale AI Depth mask takes priority over Lens Blur depth.
        app.apply_generated_ai_mask(
            GeneratedMask {
                target: AiMaskTarget::Depth,
                width: 2,
                height: 2,
                alpha_r8: vec![255, 200, 80, 10],
                engine_label: "Test".to_owned(),
                elapsed_ms: 1.0,
            },
            None,
        );
        let (from_mask, _) = app.existing_atmosphere_depth().unwrap();
        assert_eq!(from_mask.size(), [2, 2]);
        assert_eq!(from_mask.pixels(), [255, 200, 80, 10]);
    });
}

#[test]
fn apply_is_undoable_replaces_old_atmosphere_and_protects_external_links_and_slots() {
    test_app("atmosphere_apply_undo", |app, _| {
        let ctx = Context::default();
        app.open_in_memory_develop(Arc::new(generate_synthetic_bayer_raw(96, 64)));
        let original = app.recipe.clone();

        let cancel = AtomicBool::new(false);
        let frame = make_frame(32, 24, |_, _| [16_000, 16_000, 16_000, 65_535]);
        let depth = make_depth(32, 24, |x, _| if x < 12 { 235 } else { 20 });
        let aligned = frame.align_depth(&depth, &cancel).unwrap();

        let (first_masks, _) = frame
            .build_masks(
                &aligned,
                &Settings::from_preset(Preset::MorningFog),
                true,
                &cancel,
            )
            .unwrap();
        assert!(!first_masks.is_empty());

        app.apply_atmosphere_masks(first_masks.clone(), true, &ctx);
        assert_eq!(app.recipe.masks, first_masks);
        assert_eq!(app.develop_state.active_tab, DevelopTab::Masks);
        assert_eq!(app.develop_state.selected_mask, Some(0));
        assert_eq!(app.sidecar.active_recipe(), &app.recipe);

        // Single undo reverts all created atmosphere masks; redo restores them.
        app.undo_redo(false);
        assert_eq!(app.recipe, original);
        app.undo_redo(true);
        assert_eq!(app.recipe.masks, first_masks);

        // Re-applying replaces old atmosphere masks cleanly in one undoable step.
        let (second_masks, _) = frame
            .build_masks(
                &aligned,
                &Settings::from_preset(Preset::VolumetricRays),
                true,
                &cancel,
            )
            .unwrap();
        app.apply_atmosphere_masks(second_masks.clone(), true, &ctx);
        assert_eq!(app.recipe.masks, second_masks);
        app.undo_redo(false);
        assert_eq!(app.recipe.masks, first_masks);

        // An external user mask linking to an atmosphere mask prevents destructive replacement.
        let linked_id = app.recipe.masks[0].id.clone();
        app.recipe.masks.push(LocalMask {
            id: LocalMask::fresh_id(),
            name: "User linked mask".to_owned(),
            sub_masks: vec![SubMask::Linked {
                mask_id: linked_id,
                op: MaskCombineOp::Add,
            }],
            adjustments: LocalAdjustments::default(),
            ..Default::default()
        });
        assert!(replaceable_atmosphere_indices(&app.recipe).is_empty());

        // Slot enforcement rejects without mutating recipe when full.
        app.recipe.masks = vec![LocalMask::default(); MAX_LOCAL_MASKS];
        let before = app.recipe.clone();
        app.apply_atmosphere_masks(second_masks, true, &ctx);
        assert!(app.error.is_some());
        assert_eq!(app.recipe, before);
    });
}

#[test]
fn async_open_generates_depth_caches_for_reuse_and_discards_stale_or_cancelled() {
    test_app("atmosphere_async_lifecycle", |app, _| {
        let ctx = Context::default();
        app.open_in_memory_develop(Arc::new(generate_synthetic_bayer_raw(96, 64)));
        assert!(!app.atmosphere.is_open());

        app.open_atmosphere(&ctx);
        assert!(
            app.atmosphere.is_open(),
            "expected modal open: {:?}",
            app.error
        );

        // Poll through real egui UI frames until async depth + initial preview complete.
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut ready = false;
        while Instant::now() < deadline {
            run_atmosphere_ui(&ctx, app);
            if app
                .atmosphere
                .session
                .as_ref()
                .is_some_and(|s| s.panel.image.is_some() && s.depth.is_some())
            {
                ready = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(ready, "atmosphere worker did not finish initial preview");
        assert!(app.error.is_none());
        assert!(
            app.existing_atmosphere_depth().is_some(),
            "generated depth should be cached for reuse on same photo"
        );

        // Cancel sets worker cancellation flag, closes modal, and leaves recipe untouched.
        let cancel_flag = app.atmosphere.session.as_ref().unwrap().cancel.clone();
        app.atmosphere.cancel();
        assert!(cancel_flag.load(Ordering::Acquire));
        assert!(!app.atmosphere.is_open());
        assert!(app.recipe.masks.is_empty());

        // Stale completion after recipe revision bump discards pending Apply masks.
        let (send, _requests) = mpsc::sync_channel(1);
        let (results, receive) = mpsc::sync_channel(4);
        let stale_cancel = Arc::new(AtomicBool::new(false));
        let frame = make_frame(16, 12, |_, _| [20_000, 20_000, 20_000, 65_535]);
        let depth = make_depth(16, 12, |_, _| 20);
        let aligned = frame.align_depth(&depth, &stale_cancel).unwrap();
        let (masks, _) = frame
            .build_masks(&aligned, &Settings::default(), true, &stale_cancel)
            .unwrap();
        results.send(Update::Masks(masks)).unwrap();
        app.atmosphere.session = Some(Box::new(Session {
            photo: app.photo_session_id,
            revision: app.compose_base_revision,
            geometry: app.recipe.geometry.clone(),
            image: app.decoded.as_ref().map(Arc::downgrade).unwrap(),
            replace_existing: false,
            cancel: stale_cancel.clone(),
            send,
            receive,
            panel: panel::Panel::default(),
            depth: Some(depth),
            depth_initialized: true,
            submitted: Settings::default(),
            moving: false,
            pending: true,
            rebuilding_depth: false,
            rebuild_requested: false,
            applying: true,
        }));
        app.bump_compose_base_revision();
        app.show_atmosphere(&ctx);
        assert!(stale_cancel.load(Ordering::Acquire));
        assert!(!app.atmosphere.is_open());
        assert!(app.recipe.masks.is_empty());
    });
}
