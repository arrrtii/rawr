use super::super::tests::test_app;
use super::*;
use rawr_core::{EditRecipe, LocalAdjustments, LocalMask};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn mask() -> LocalMask {
    LocalMask {
        adjustments: LocalAdjustments {
            skin_smooth: 60.,
            exposure: 0.25,
            ..Default::default()
        },
        ..Default::default()
    }
}

#[test]
fn bypass_is_independent_and_preserves_layer_identity() {
    let mut recipe = EditRecipe {
        exposure: 0.3,
        contrast: 10.,
        masks: vec![mask()],
        ..Default::default()
    };
    let original = recipe.clone();
    effects::probe(&mut recipe, Effect::Mask(0), |v| {
        assert_eq!(v.masks[0].adjustments, LocalAdjustments::default());
        assert_eq!(v.masks[0].id, original.masks[0].id);
        assert_eq!(v.exposure, 0.3);
    });
    effects::probe(&mut recipe, Effect::Group("Contrast"), |v| {
        assert_eq!(v.contrast, 0.);
        assert_eq!(v.exposure, 0.3);
        assert_eq!(v.masks, original.masks);
    });
    assert_eq!(recipe, original);
    assert_eq!(effects::active(&recipe).len(), 3);
}

#[test]
fn group_comparison_leaves_unrelated_edits_intact() {
    let light = LocalMask {
        auto_group: Some("light_mapping".into()),
        adjustments: LocalAdjustments {
            temperature: 35.,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut r = EditRecipe {
        contrast: 33.,
        masks: vec![mask(), light.clone()],
        ..Default::default()
    };
    Category::Retouch.apply(&mut r);
    assert_eq!(r.contrast, 33.);
    assert_eq!(r.masks[0].adjustments, LocalAdjustments::default());
    assert_eq!(r.masks[1], light);
    Category::Lighting.apply(&mut r);
    assert_eq!(r.masks[1].adjustments, LocalAdjustments::default());
    assert_eq!(r.masks.len(), 2);
}

#[test]
fn guard_requires_real_detail_loss_or_sustained_lift() {
    use guard::{Risk, measure};
    let frame = |f: fn(usize) -> u16| (0..32 * 32).flat_map(|i| [f(i); 4]).collect::<Vec<_>>();
    let flat = frame(|_| 30000);
    let texture = frame(|i| if i % 2 == 0 { 27000 } else { 33000 });
    assert!(measure(0, Risk::Texture, [32, 32], &texture, &texture).is_none());
    assert!(measure(0, Risk::Texture, [32, 32], &flat, &texture).is_none());
    assert!(measure(0, Risk::Texture, [32, 32], &texture, &flat).is_some());
    let mut bright = flat.clone();
    bright[24 * 4..25 * 4].fill(65000);
    assert!(measure(0, Risk::Eyes, [32, 32], &flat, &bright).is_none());
    let high = frame(|_| 62000);
    assert!(measure(1, Risk::Teeth, [32, 32], &flat, &high).is_some());
    assert!(measure(1, Risk::Teeth, [32, 32], &flat, &high[..44]).is_none());
}

#[test]
fn guard_correction_is_editable_and_undoable() {
    test_app("natural_guard", |app, _| {
        app.open_in_memory_develop(Arc::new(rawr_decode::generate_synthetic_bayer_raw(80, 48)));
        app.recipe.masks = vec![mask(), mask()];
        app.commit_with_label("Portrait");
        let original = app.recipe.clone();
        Effect::Restore(0, 50).apply(&mut app.recipe);
        app.commit_with_label("Restore");
        assert_eq!(app.recipe.masks[0].adjustments.skin_smooth, 30.);
        assert_eq!(app.recipe.masks[1], original.masks[1]);
        app.undo_redo(false);
        assert_eq!(app.recipe, original);
    });
}

#[test]
fn inspection_jump_keeps_target_visible_after_scrolling() {
    test_app("jump_to_adjustment", |app, _| {
        app.develop_state.pinned_only = true;
        app.develop_state.modified_only = true;
        app.develop_state.solo_mode = true;
        app.reveal_effect(Effect::Group("TONE_CURVE"));
        assert_eq!(app.develop_state.reveal_section, Some("TONE_CURVE"));
        assert_eq!(app.develop_state.active_solo_section, "TONE_CURVE");
        assert!(!app.develop_state.pinned_only);
        assert!(app.develop_state.modified_only);
        app.reveal_effect(Effect::Group("LUT"));
        assert!(!app.develop_state.modified_only);
    });
}

#[test]
fn compose_probe_skips_occluded_layers_and_selects_without_changing_visibility() {
    test_app("layer_probe", |app, _| {
        let ctx = Context::default();
        app.mode = WorkspaceMode::Compose;
        app.compose
            .set_base_rgba8(32, 24, vec![30; 32 * 24 * 4], None, 1);
        app.compose.doc.layers = vec![
            rawr_core::ComposeLayer::smart_raw_base(),
            rawr_core::ComposeLayer {
                name: "Test fill".into(),
                id: "solid".into(),
                kind: rawr_core::ComposeLayerKind::SolidFill {
                    color_rgba: [1., 0., 0., 1.],
                },
                ..Default::default()
            },
        ];
        let original = app.compose.doc.clone();
        app.open_pixel_review(&ctx, Mode::Inspect);
        let review = app.pixel_review.as_mut().unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        while review.busy && Instant::now() < deadline {
            review.poll();
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(!review.busy && review.error.is_none(), "{:?}", review.error);
        assert_eq!(review.values.len(), 1);
        assert_eq!(review.values[0].effect, Effect::Layer(1));
        assert!(review.alternative.is_some());
        app.reveal_effect(Effect::Layer(1));
        assert_eq!(app.compose.selected_layer_id.as_deref(), Some("solid"));
        assert_eq!(app.compose.doc, original);
    });
}

#[test]
fn pixel_inspection_delivers_real_comparisons_and_rejects_stale_results() {
    test_app("pixel_review", |app, _| {
        let ctx = Context::default();
        app.open_in_memory_develop(Arc::new(rawr_decode::generate_synthetic_bayer_raw(128, 96)));
        app.recipe.exposure = 1.;
        let original = app.recipe.clone();
        app.open_pixel_review(&ctx, Mode::Inspect);
        let until = Instant::now() + Duration::from_secs(90);
        let review = app.pixel_review.as_mut().unwrap();
        let wait = |review: &mut Review| {
            while review.busy && Instant::now() < until {
                review.poll();
                std::thread::sleep(Duration::from_millis(8));
            }
            assert!(!review.busy, "inspection did not finish");
        };
        wait(review);
        if let Some(e) = &review.error
            && std::env::var_os("RAWR_FORCE_FALLBACK_ADAPTER").is_none()
            && rawr_gpu::HeadlessGpu::new().is_err()
        {
            tracing::warn!(%e,"No headless adapter");
            return;
        }
        assert!(review.error.is_none(), "{:?}", review.error);
        assert!(
            review
                .values
                .iter()
                .any(|v| v.effect == Effect::Group("Exposure") && v.delta > 0)
        );
        assert!(review.alternative.is_some());
        for i in 0..200 {
            review.point = [i as f32 / 200., 0.5];
            review.refresh();
        }
        review.mode = Mode::Compare;
        review.refresh();
        review.category = Category::Color;
        review.refresh();
        wait(review);
        assert!(review.alternative.is_some());
        assert!(review.values.is_empty());
        ctx.run_ui(Default::default(), |_| app.show_pixel_review(&ctx))
            .textures_delta
            .clear();
        assert_eq!(app.recipe, original);
        app.bump_compose_base_revision();
        app.show_pixel_review(&ctx);
        assert!(app.pixel_review.is_none());
        assert_eq!(app.recipe, original);
    });
}
