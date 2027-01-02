use super::{RawrApp, test_app};
use crate::app::ai_matting::MattingResult;
use crate::develop_panel::DevelopTab;
use egui::Context;
use rawr_ai::{AiMaskTarget, GeneratedMask, ModelManager};
use rawr_core::{BrushDab, SubMask, SubjectMatte, parse_xmp_develop_recipe};
use rawr_decode::generate_synthetic_bayer_raw;
use std::sync::{Arc, atomic::AtomicBool};
use std::time::{Duration, Instant};

fn generate(app: &mut RawrApp) {
    app.develop_state.active_tab = DevelopTab::Masks;
    app.apply_generated_ai_mask(
        GeneratedMask {
            target: AiMaskTarget::Subject,
            width: 64,
            height: 64,
            alpha_r8: (0..4096)
                .map(|i| if i % 64 < 32 { 0 } else { 255 })
                .collect(),
            engine_label: "Test".into(),
            elapsed_ms: 1.,
        },
        None,
    );
    assert!(app.develop_state.reveal_subject_controls);
    assert!(
        app.recipe.masks[0].sub_masks[0]
            .subject_edges()
            .unwrap()
            .settings
            .recovery
            > 0.
    );
}

fn result(app: &RawrApp, cancel: bool) -> MattingResult {
    MattingResult {
        image: Arc::downgrade(app.decoded.as_ref().unwrap()),
        recipe: app.recipe.clone(),
        mask: 0,
        sub: 0,
        matte: SubjectMatte::new(2048, 32, vec![125; 2048 * 32])
            .unwrap()
            .with_samples(
                &app.recipe.masks[0].sub_masks[0]
                    .subject_edges()
                    .unwrap()
                    .settings
                    .background_samples,
            ),
        cancel: Arc::new(AtomicBool::new(cancel)),
    }
}

#[test]
fn matting_never_overwrites_a_later_edit_or_replacement_image() {
    test_app("matting_race", |app, _| {
        let ctx = Context::default();
        app.open_in_memory_develop(Arc::new(generate_synthetic_bayer_raw(192, 128)));
        generate(app);
        let history = app.history_labels.len();
        app.finish_matting(result(app, true), &ctx);
        let stale = result(app, false);
        app.recipe.masks[0].opacity = 0.75;
        app.finish_matting(stale, &ctx);
        let replaced = result(app, false);
        app.decoded = Some(Arc::new(generate_synthetic_bayer_raw(192, 128)));
        app.finish_matting(replaced, &ctx);
        assert!(
            app.recipe.masks[0].sub_masks[0]
                .subject_edges()
                .unwrap()
                .matte
                .is_none()
        );
        assert_eq!(app.recipe.masks[0].opacity, 0.75);
        assert_eq!(app.history_labels.len(), history);
    });
}

#[test]
fn matting_preserves_source_and_history_and_invalidates_only_pixels_on_refresh() {
    test_app("matting_persist", |app, folder| {
        let ctx = Context::default();
        app.open_in_memory_develop(Arc::new(generate_synthetic_bayer_raw(192, 128)));
        let photo = folder.join("fur.jpg");
        std::fs::write(&photo, []).unwrap();
        app.selected = Some(photo.clone());
        generate(app);
        let SubMask::Raster {
            subject_edges: Some(edges),
            ..
        } = &mut app.recipe.masks[0].sub_masks[0]
        else {
            unreachable!()
        };
        edges.settings.strokes.push(BrushDab {
            pos: [0.5, 0.2],
            radius: 0.03,
            feather: 0.5,
            flow: 1.,
        });
        edges.settings.decontaminate = 0.1;
        edges
            .settings
            .background_samples
            .push(rawr_core::MatteBackgroundSample {
                point: [0.25, 0.8],
                radius: 0.06,
            });
        app.commit_interactive_mask(&ctx, None);
        let before = app.recipe.clone();
        let history = app.history_labels.len();
        app.finish_matting(result(app, false), &ctx);
        let edited = app.recipe.clone();
        assert_eq!(app.history_labels.len(), history + 1);
        assert!(app.pending_brush_save.is_some());
        app.persist_sidecar_if_dirty().unwrap();
        assert_eq!(rawr_catalog::load_sidecar(&photo).active_recipe(), &edited);
        let xml = std::fs::read_to_string(folder.join("fur.xmp")).unwrap();
        let imported = parse_xmp_develop_recipe(&xml).unwrap();
        let settings = &edited.masks[0].sub_masks[0]
            .subject_edges()
            .unwrap()
            .settings;
        let xmp = imported.masks[0].sub_masks[0].subject_edges().unwrap();
        assert_eq!(&xmp.settings, settings);
        assert!(xmp.matte.is_none());
        app.undo_redo(false);
        assert_eq!(app.recipe, before);
        app.undo_redo(true);
        assert_eq!(app.recipe, edited);
        app.apply_recomputed_ai_masks(
            vec![(
                0,
                vec![(
                    0,
                    GeneratedMask {
                        target: AiMaskTarget::Subject,
                        width: 2,
                        height: 1,
                        alpha_r8: vec![0, 255],
                        engine_label: "Updated".into(),
                        elapsed_ms: 1.,
                    },
                )],
            )],
            1.,
        );
        let edges = app.recipe.masks[0].sub_masks[0].subject_edges().unwrap();
        assert_eq!(&edges.settings, settings);
        assert!(edges.matte.is_none());
    });
}

#[test]
#[ignore = "requires local ViTMatte weights and GPU"]
fn matting_real_model_worker_commits_once() {
    test_app("matting_worker", |app, folder| {
        let ctx = Context::default();
        app.open_in_memory_develop(Arc::new(generate_synthetic_bayer_raw(1152, 768)));
        let photo = folder.join("fur.jpg");
        std::fs::write(&photo, []).unwrap();
        app.selected = Some(photo.clone());
        app.develop_state.model_manager =
            ModelManager::new(std::env::var_os("RAWR_MATTING_MODELS").unwrap().into());
        generate(app);
        let history = app.history_labels.len();
        let start = Instant::now();
        app.start_matting(0, 0, &ctx);
        let dispatch = start.elapsed();
        assert!(app.pending_ai.is_some());
        assert_eq!(app.history_labels.len(), history);
        while app.pending_ai.is_some() {
            assert!(start.elapsed() < Duration::from_secs(120));
            std::thread::sleep(Duration::from_millis(5));
            app.poll_ai_and_merges(&ctx);
        }
        println!("Dispatch {dispatch:?} total {:?}", start.elapsed());
        assert!(app.error.is_none(), "{:?}", app.error);
        assert_eq!(app.history_labels.len(), history + 1);
        let matte = app.recipe.masks[0].sub_masks[0]
            .subject_edges()
            .unwrap()
            .matte
            .as_ref()
            .unwrap();
        assert_eq!(matte.dimensions(), (1152, 768));
        app.persist_sidecar_if_dirty().unwrap();
        assert_eq!(
            rawr_catalog::load_sidecar(&photo).active_recipe(),
            &app.recipe
        );
    });
}
