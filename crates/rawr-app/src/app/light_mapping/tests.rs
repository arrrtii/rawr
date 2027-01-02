use super::super::tests::test_app;
use super::*;
use analysis::Frame;
use rawr_decode::generate_synthetic_bayer_raw;

fn scene() -> Frame {
    let rgba = (0..64 * 24)
        .flat_map(|i| {
            if i % 64 < 32 {
                [39000, 33000, 26000, 65535]
            } else {
                [28000, 33000, 40000, 65535]
            }
        })
        .collect();
    Frame::read(64, 24, rgba, &AtomicBool::new(false)).unwrap()
}

fn setup() -> Map {
    Map {
        pins: vec![
            Pin {
                neutralize: true,
                ..Pin::new([0.25, 0.5])
            },
            Pin {
                neutralize: true,
                ..Pin::new([0.75, 0.5])
            },
        ],
        active: 1,
        view: View::Adjusted,
    }
}

fn coverage(mask: &LocalMask) -> &[u8] {
    match &mask.sub_masks[0] {
        SubMask::Raster { alpha_r8, .. } => alpha_r8,
        _ => panic!("expected raster"),
    }
}

#[test]
fn separates_warm_and_daylight_and_neutralizes_each_independently() {
    let image = scene();
    let map = setup();
    let flag = AtomicBool::new(false);
    let masks = image.masks(&map, &flag).unwrap();
    assert_eq!(masks.len(), 2);
    assert_ne!(masks[0].id, masks[1].id);
    assert_eq!(masks[0].auto_group.as_deref(), Some("light_mapping"));
    assert!(masks[0].adjustments.temperature < -20.);
    assert!(masks[1].adjustments.temperature > 20.);
    for (i, (a, b)) in coverage(&masks[0])
        .iter()
        .zip(coverage(&masks[1]))
        .enumerate()
    {
        assert!(u16::from(*a) + u16::from(*b) <= 256);
        if i % 64 < 32 {
            assert!(*a > 220 && *b < 15);
        } else {
            assert!(*b > 220 && *a < 15);
        }
    }
    let corrected = image.render(&image, &map, &flag).unwrap();
    for x in [16, 48] {
        let c = corrected[(x, 12)];
        assert!(c.r().abs_diff(c.b()) <= 2 && c.r().abs_diff(c.g()) <= 2);
    }
    let round_trip: Vec<LocalMask> =
        serde_json::from_slice(&serde_json::to_vec(&masks).unwrap()).unwrap();
    assert_eq!(round_trip, masks);
}

#[test]
fn moving_shadow_creates_inverse_exposure_copy_without_wrapping() {
    let image = scene();
    let map = Map {
        pins: vec![Pin {
            shadow: Some([0.75, 0.5]),
            exposure: 1.25,
            ..Pin::new([0.25, 0.5])
        }],
        ..Default::default()
    };
    let masks = image.masks(&map, &AtomicBool::new(false)).unwrap();
    assert_eq!(masks.len(), 2);
    assert_eq!(masks[0].adjustments.exposure, 1.25);
    assert_eq!(masks[1].adjustments.exposure, -1.25);
    assert_eq!(coverage(&masks[1])[12 * 64 + 16], 0);
    assert_eq!(
        coverage(&masks[1])[12 * 64 + 48],
        coverage(&masks[0])[12 * 64 + 16]
    );
}

#[test]
fn coincident_shadow_lift_and_darkening_do_not_leave_bright_edges() {
    let image = scene();
    let map = Map {
        pins: vec![Pin {
            shadow: Some([0.25, 0.5]),
            exposure: 2.,
            reach: 20.,
            ..Pin::new([0.25, 0.5])
        }],
        view: View::Adjusted,
        ..Default::default()
    };
    let flag = AtomicBool::new(false);
    let corrected = image.render(&image, &map, &flag).unwrap();
    let original = image.render(&image, &Map::default(), &flag).unwrap();
    for (a, b) in corrected.pixels().iter().zip(original.pixels()) {
        assert!(a.r().abs_diff(b.r()) <= 2 && a.b().abs_diff(b.b()) <= 2);
    }
}

#[test]
fn bad_frames_and_cancelled_updates_never_build_masks() {
    let cancel = AtomicBool::new(false);
    assert!(Frame::read(0, 1, vec![], &cancel).is_none());
    assert!(Frame::read(AI_MASK_DIM + 1, 1, vec![], &cancel).is_none());
    assert!(Frame::read(3, 3, vec![0; 8], &cancel).is_none());
    cancel.store(true, Ordering::Release);
    assert!(Frame::read(1, 1, vec![0; 4], &cancel).is_none());
    assert!(scene().masks(&setup(), &cancel).is_none());
    let mut map = setup();
    map.pins.resize(MAX_SOURCES + 1, Pin::new([0., 0.]));
    assert!(scene().masks(&map, &AtomicBool::new(false)).is_none());
}

#[test]
fn map_apply_is_a_single_undoable_change_and_obeys_both_mask_limits() {
    test_app("light_map_apply", |app, _| {
        let ctx = Context::default();
        app.open_in_memory_develop(Arc::new(generate_synthetic_bayer_raw(128, 96)));
        let original = app.recipe.clone();
        let layers = scene().masks(&setup(), &AtomicBool::new(false)).unwrap();
        app.apply_light_masks(layers.clone(), 1, &ctx);
        assert_eq!(app.recipe.masks, layers);
        assert_eq!(app.develop_state.selected_mask, Some(1));
        assert_eq!(app.sidecar.active_recipe(), &app.recipe);
        app.undo_redo(false);
        assert_eq!(app.recipe, original);
        app.undo_redo(true);
        assert_eq!(app.recipe.masks, layers);
        app.recipe.masks.truncate(1);
        let sample = app.recipe.masks[0].sub_masks[0].clone();
        app.recipe.masks[0]
            .sub_masks
            .resize(MAX_LOCAL_MASKS - 1, sample);
        let before = app.recipe.clone();
        app.apply_light_masks(layers, 0, &ctx);
        assert!(app.error.is_some());
        assert_eq!(app.recipe, before);
        app.recipe.masks = vec![LocalMask::default(); MAX_LOCAL_MASKS];
        assert_eq!(slots(&app.recipe), 0);
    });
}

#[test]
fn late_completion_and_escape_cancel_worker_and_discard_output() {
    test_app("light_map_stale", |app, _| {
        let ctx = Context::default();
        app.open_in_memory_develop(Arc::new(generate_synthetic_bayer_raw(128, 96)));
        for stale in [false, true] {
            let (send, _requests) = mpsc::sync_channel(1);
            let (results, receive) = mpsc::sync_channel(1);
            let cancel = Arc::new(AtomicBool::new(false));
            let mut panel = panel::Panel::default();
            panel.map = setup();
            results
                .send(Update::Masks(scene().masks(&panel.map, &cancel).unwrap()))
                .unwrap();
            app.light_mapping.0 = Some(Box::new(Session {
                photo: app.photo_session_id,
                revision: app.compose_base_revision,
                cancel: cancel.clone(),
                send,
                receive,
                panel,
                submitted: setup(),
                moving: false,
                pending: true,
                applying: true,
            }));
            assert!(app.any_modal_open());
            if stale {
                app.bump_compose_base_revision();
                app.show_light_mapping(&ctx);
            } else {
                app.close_top_modal();
            }
            assert!(cancel.load(Ordering::Acquire));
            assert!(!app.light_mapping.is_open());
            assert!(app.recipe.masks.is_empty());
        }
    });
}

#[test]
fn drag_coalesces_until_worker_ready_then_refines_once_on_release() {
    let (send, requests) = mpsc::sync_channel(1);
    let (_results, receive) = mpsc::sync_channel(1);
    let mut session = Session {
        photo: 1,
        revision: 1,
        cancel: Arc::new(AtomicBool::new(false)),
        send,
        receive,
        panel: panel::Panel::default(),
        submitted: Map::default(),
        moving: false,
        pending: false,
        applying: false,
    };
    session.panel.map = setup();
    session.dispatch(true).unwrap();
    assert!(matches!(
        requests.try_recv(),
        Ok(Request::Preview { moving: true, .. })
    ));
    for i in 1..=1000 {
        session.panel.map.pins[0].uv[0] = i as f32 / 1000.;
        session.dispatch(true).unwrap();
    }
    assert!(requests.try_recv().is_err());
    session.pending = false;
    session.dispatch(true).unwrap();
    assert!(
        matches!(requests.try_recv(),Ok(Request::Preview{ map, moving:true }) if map==session.panel.map)
    );
    session.pending = false;
    session.dispatch(false).unwrap();
    assert!(matches!(
        requests.try_recv(),
        Ok(Request::Preview { moving: false, .. })
    ));
    session.pending = false;
    session.dispatch(false).unwrap();
    assert!(requests.try_recv().is_err());
    session.applying = true;
    session.dispatch(false).unwrap();
    assert!(matches!(requests.try_recv(),Ok(Request::Apply(map)) if map==session.panel.map));
}

/// Exercise the worker's preview path without including UI or GPU readback.
#[test]
#[ignore = "hardware-dependent Light Mapping timings"]
fn measure_light_mapping_preview() {
    let cancel = AtomicBool::new(false);
    let rgba = (0..1024 * 768)
        .flat_map(|i| {
            [
                ((i % 1024) * 64) as u16,
                ((i / 1024) * 65) as u16,
                ((i % 770) * 52) as u16,
                65535,
            ]
        })
        .collect();
    let image = Frame::read(1024, 768, rgba, &cancel).unwrap();
    let preview = image.preview_frame();
    let mut map = setup();
    for n in [2, 4] {
        if n == 4 {
            map.pins
                .extend([Pin::new([0.3, 0.8]), Pin::new([0.7, 0.85])]);
        }
        let mut timings = Vec::new();
        for i in 0..96 {
            map.pins[0].uv[0] = 0.3 + i as f32 * 0.0007;
            let start = std::time::Instant::now();
            std::hint::black_box(preview.render(&image, &map, &cancel).unwrap());
            timings.push(start.elapsed());
        }
        timings.sort();
        let start = std::time::Instant::now();
        std::hint::black_box(image.masks(&map, &cancel).unwrap());
        println!(
            "{n} sources, median {:?}, p95 {:?}, final masks {:?}",
            timings[48],
            timings[91],
            start.elapsed()
        );
    }
}
