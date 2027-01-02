use super::Image;
use crate::{
    app::{object_edit::has_space, types::AI_MASK_DIM},
    i18n::tr,
};
use rawr_ai::{ModelManager, recompute_ai_mask_from_source};
use rawr_core::{AiMaskSource, EditRecipe, LocalMask, MaskCombineOp};

#[test]
fn review_appends_only_confirmed_object_layers_and_supports_batch_undo() {
    use super::{super::tests::test_app, Stage};
    use rawr_catalog::load_sidecar;
    use rawr_core::ColorReplacement;
    use std::time::{Duration, Instant};
    test_app("review_object", |app, folder| {
        let ctx = egui::Context::default();
        let paths = ["a.png", "b.png", "c.png"].map(|name| folder.join(name));
        for path in &paths {
            image::RgbImage::from_fn(160, 96, |_, y| {
                if y < 50 {
                    image::Rgb([90, 168, 250])
                } else {
                    image::Rgb([80, 90, 25])
                }
            })
            .save(path)
            .unwrap();
        }
        let mut existing = load_sidecar(&paths[1]);
        existing.active_recipe_mut().exposure = 0.25;
        existing
            .active_recipe_mut()
            .masks
            .push(LocalMask::default());
        app.catalog.persist_sidecar(&paths[1], &existing).unwrap();
        app.open(folder.to_owned(), &ctx);
        app.select(Some(paths[0].clone()), &ctx);
        app.selected_paths = paths.iter().cloned().collect();
        let swatch = ColorReplacement {
            source: [90, 168, 250],
            target: [120, 80, 150],
            range: 80,
            amount: 75,
        };
        let mut mask = LocalMask {
            id: LocalMask::fresh_id(),
            ..Default::default()
        };
        mask.adjustments.replacement = Some(swatch);
        // The source is intentionally empty. Copying its pixels would produce no effect.
        let empty = rawr_ai::GeneratedMask {
            width: 1,
            height: 1,
            alpha_r8: vec![0],
            target: rawr_ai::AiMaskTarget::Sky,
            engine_label: "test".into(),
            elapsed_ms: 0.,
        };
        mask.sub_masks.push(empty.into_submask(MaskCombineOp::Add));
        app.recipe.masks.push(mask);
        app.commit_with_label("Sky");
        app.review_object_edit(0, &ctx);
        let mut review = app.shoot_review.take().unwrap();
        let until = Instant::now() + Duration::from_secs(120);
        while matches!(review.stage, Stage::Reading(_)) && Instant::now() < until {
            review.poll(&ctx);
            std::thread::sleep(Duration::from_millis(8));
        }
        assert!(matches!(review.stage, Stage::Ready));
        assert_eq!(review.rows.len(), 3);
        assert!(review.rows.iter().all(|row| !row.selected()));
        let row = review.rows.iter_mut().find(|r| r.path == paths[1]).unwrap();
        assert!(row.after.is_some(), "{:?}", row.notes);
        row.selected = true;
        review.apply(app);
        for undo in [false, true] {
            if undo {
                app.undo_batch()
            }
            while app.pending_bulk_edit.is_some() && Instant::now() < until {
                app.poll(&ctx);
                std::thread::sleep(Duration::from_millis(8));
            }
            assert!(app.pending_bulk_edit.is_none());
            let doc = load_sidecar(&paths[1]);
            let recipe = doc.active_recipe();
            if undo {
                assert_eq!(recipe, existing.active_recipe());
            } else {
                assert_eq!(recipe.masks.len(), 2);
                assert_eq!(recipe.exposure, 0.25);
                assert_eq!(recipe.masks[1].adjustments.replacement, Some(swatch));
                assert_ne!(recipe.masks[1].id, app.recipe.masks[0].id);
            }
            assert!(load_sidecar(&paths[2]).active_recipe().masks.is_empty());
        }
    });
}

pub(super) fn rebuild(
    template: &LocalMask,
    recipe: &EditRecipe,
    image: &Image,
    models: &ModelManager,
) -> Result<LocalMask, String> {
    if !has_space(recipe) {
        return Err(tr("Not enough free mask slots. No changes were made.").into());
    }
    let Some(source) = template.sub_masks.first().and_then(|s| s.ai_source()) else {
        return Err(tr("Missing mask source.").into());
    };
    let people = if matches!(source, AiMaskSource::People { .. }) {
        image.faces(models)
    } else {
        Vec::new()
    };
    let generated = recompute_ai_mask_from_source(
        &image.pixels,
        image.w,
        image.h,
        source,
        &people,
        AI_MASK_DIM,
        models,
    );
    if !generated.alpha_r8.iter().any(|a| *a >= 64) {
        return Err(tr("No matching selection found.").into());
    }
    Ok(LocalMask {
        id: LocalMask::fresh_id(),
        name: template.name.clone(),
        adjustments: template.adjustments.clone(),
        raster_expand: template.raster_expand,
        sub_masks: vec![
            generated.into_submask_with_source(MaskCombineOp::Add, Some(source.clone())),
        ],
        ..Default::default()
    })
}
