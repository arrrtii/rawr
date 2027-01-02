use super::super::tests::test_app;
use super::*;
use rawr_core::{AiMaskSource, LocalAdjustments};
use rawr_decode::generate_synthetic_bayer_raw;

fn wait(session: &mut Session, ctx: &Context) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(90);
    while session.pending && std::time::Instant::now() < deadline {
        session.poll(ctx);
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(
        !session.pending && session.error.is_none(),
        "{:?}",
        session.error
    );
}

#[test]
fn editor_coalesces_input_reuses_selection_and_commits_one_undoable_mask() {
    test_app("object_preview", |app, _| {
        let ctx = Context::default();
        app.open_in_memory_develop(Arc::new(generate_synthetic_bayer_raw(256, 170)));
        let original = app.recipe.clone();
        app.open_object_edit(&ctx, true);
        assert!(app.any_modal_open());
        let mut s = app.object_edit.0.take().unwrap();
        wait(&mut s, &ctx);
        let before = s.request.clone();
        s.click([0.3, 0.91], Pick::Select);
        s.submit(before);
        wait(&mut s, &ctx);
        let first = s.mask.clone().unwrap();
        for size in [egui::vec2(1280., 760.), egui::vec2(820., 500.)] {
            ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
                    ..Default::default()
                },
                |ui| {
                    s.show(ui.ctx(), true);
                },
            )
            .textures_delta
            .clear();
        }
        assert!(
            matches!(first.sub_masks[0].ai_source(),Some(AiMaskSource::ObjectPrompt{points,..}) if points.len()==1)
        );
        for n in 1..=64 {
            let before = s.request.clone();
            s.request.adjustments.replacement.as_mut().unwrap().amount = n;
            s.submit(before);
        }
        wait(&mut s, &ctx);
        assert!(Arc::ptr_eq(&first, s.mask.as_ref().unwrap()));
        assert_eq!(app.recipe, original);
        let mut mask = (*first).clone();
        mask.adjustments = s.request.adjustments;
        app.accept_object_edit(&ctx, mask, false);
        assert_eq!(
            app.recipe.masks[0].adjustments.replacement.unwrap().amount,
            64
        );
        assert_eq!(app.sidecar.active_recipe(), &app.recipe);
        app.undo_redo(false);
        assert_eq!(app.recipe, original);
        app.undo_redo(true);
        assert_eq!(app.recipe.masks.len(), 1);
        let saved = app.recipe.clone();
        app.open_object_edit(&ctx, false);
        app.close_top_modal();
        assert!(!app.object_edit.is_open());
        assert_eq!(app.recipe, saved);
    })
}

#[test]
fn sample_clamps_to_final_pixel_and_legacy_adjustments_stay_neutral() {
    assert_eq!(
        selection::sample(
            &(2, 1, vec![0, 0, 0, 65535, 65535, 257, 32768, 65535]),
            [1., 1.]
        ),
        [255, 1, 128]
    );
    let legacy: LocalAdjustments = serde_json::from_str("{}").unwrap();
    assert!(legacy.replacement.is_none());
    let a = LocalAdjustments {
        replacement: Some(ColorReplacement {
            source: [23, 40, 130],
            target: [68, 190, 84],
            range: 62,
            amount: 80,
        }),
        ..legacy
    };
    assert_eq!(a.scaled(0.5).replacement.unwrap().amount, 40);
    assert_eq!(a.scaled(2.).replacement.unwrap().amount, 100);
    assert_eq!(
        a,
        serde_json::from_slice(&serde_json::to_vec(&a).unwrap()).unwrap()
    );
}
