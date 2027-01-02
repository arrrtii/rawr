use super::{RawrApp, test_app};
use crate::{compose_view::ComposeTool, library_view::WorkspaceMode};
use egui::Context;
use rawr_catalog::{CatalogFilter, load_sidecar};
use rawr_core::{CopySyncMask, PickFlag};
use std::time::{Duration, Instant};

fn wait(app: &mut RawrApp, ctx: &Context) {
    let end = Instant::now() + Duration::from_secs(30);
    while app.pending_bulk_edit.is_some() && Instant::now() < end {
        app.poll(ctx);
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(app.pending_bulk_edit.is_none(), "bulk edit did not finish");
}

#[test]
fn studio_sync_undo_preserves_newer_edits_and_metadata() {
    test_app("studio_undo", |app, folder| {
        let ctx = Context::default();
        let paths: Vec<_> = (0..4)
            .map(|i| {
                let path = folder.join(format!("frame_{i}.png"));
                image::RgbImage::new(32, 32).save(&path).unwrap();
                path
            })
            .collect();
        app.open(folder.to_owned(), &ctx);
        app.select(Some(paths[0].clone()), &ctx);
        app.recipe.exposure = 1.5;
        app.recipe.temperature = 25.;
        app.commit();
        let mut original = load_sidecar(&paths[1]);
        original.active_recipe_mut().temperature = -14.;
        original.active_recipe_mut().exposure = -0.25;
        app.catalog.persist_sidecar(&paths[1], &original).unwrap();
        app.clipboard_mask = CopySyncMask {
            light: true,
            ..CopySyncMask::all_disabled()
        };
        app.sync_folder_targets(paths.clone());
        wait(app, &ctx);
        assert!(app.batch_history.available());
        let target = load_sidecar(&paths[1]);
        assert_eq!(target.active_recipe().exposure, 1.5);
        assert_eq!(target.active_recipe().temperature, -14.);
        app.catalog
            .update_curation_quick(&paths[1], |c| c.rating = 4)
            .unwrap();
        let mut newer = load_sidecar(&paths[2]);
        newer.active_recipe_mut().exposure = 3.;
        app.catalog.persist_sidecar(&paths[2], &newer).unwrap();
        app.undo_batch();
        wait(app, &ctx);
        let target = load_sidecar(&paths[1]);
        assert_eq!(target.curation.rating, 4);
        assert_eq!(target.active_recipe(), original.active_recipe());
        assert_eq!(load_sidecar(&paths[0]).active_recipe().exposure, 1.5);
        assert_eq!(load_sidecar(&paths[2]).active_recipe().exposure, 3.);
        assert_eq!(load_sidecar(&paths[3]).active_recipe().exposure, 0.);
    });
}

#[test]
fn studio_undo_flag_preserves_other_metadata() {
    test_app("studio_flag", |app, folder| {
        let ctx = Context::default();
        let path = folder.join("frame.png");
        image::RgbImage::new(32, 32).save(&path).unwrap();
        app.open(path.clone(), &ctx);
        app.curate(None, |c| c.flag = PickFlag::Picked).unwrap();
        assert_eq!(load_sidecar(&path).curation.flag, PickFlag::Picked);
        app.undo_batch();
        wait(app, &ctx);
        assert_eq!(load_sidecar(&path).curation.flag, PickFlag::Unflagged);
        assert_eq!(app.sidecar.curation.flag, PickFlag::Unflagged);
    });
}

#[test]
fn studio_preferences_preserve_tools_filter_and_group_pins() {
    test_app("studio_prefs", |app, _| {
        let ctx = Context::default();
        app.compose.tool_order.reverse();
        app.compose.compact_tools = true;
        app.studio.settings.filters.push((
            "Picks".to_owned(),
            CatalogFilter {
                min_rating: 4,
                ..Default::default()
            },
        ));
        app.develop_state.pinned_groups.insert("Tone".to_owned());
        app.sync_preferences_from_state();
        app.studio = Default::default();
        app.compose.tool_order = ComposeTool::ALL;
        app.compose.compact_tools = false;
        app.develop_state.pinned_groups.clear();
        app.restore_studio(true, &ctx);
        assert_eq!(app.compose.tool_order[0], ComposeTool::Eyedropper);
        assert!(app.compose.compact_tools);
        assert_eq!(app.studio.settings.filters[0].1.min_rating, 4);
        assert!(app.develop_state.pinned_groups.contains("Tone"));
    });
}

#[test]
fn studio_bypass_cannot_commit_the_preview() {
    test_app("studio_bypass", |app, _| {
        app.mode = WorkspaceMode::Develop;
        app.recipe.exposure = 1.5;
        app.recipe.tint = -12.;
        let before = app.recipe.clone();
        app.develop_state.bypass = Some("Tone");
        let preview = crate::app::develop_presets_optics::preview_recipe(
            &app.recipe,
            &app.develop_state,
            app.canvas.tool,
        )
        .unwrap();
        assert_eq!(preview.exposure, 0.);
        assert_eq!(preview.tint, -12.);
        assert_eq!(app.recipe, before);
        app.develop_state.bypass = None;
        assert!(
            crate::app::develop_presets_optics::preview_recipe(
                &app.recipe,
                &app.develop_state,
                app.canvas.tool
            )
            .is_none()
        );
    });
}

#[test]
fn studio_review_flags_can_be_undone_as_one_action() {
    test_app("studio_reject_review", |app, folder| {
        let ctx = Context::default();
        let photos: Vec<_> = (0..4)
            .map(|i| {
                let path = folder.join(format!("frame_{i}.png"));
                image::RgbImage::new(32, 32).save(&path).unwrap();
                path
            })
            .collect();
        app.open(folder.to_owned(), &ctx);
        app.select(Some(photos[0].clone()), &ctx);
        app.curate(Some(&photos[1]), |c| c.flag = PickFlag::Picked)
            .unwrap();
        app.curate_targets(photos.clone(), |c| {
            if c.flag != PickFlag::Picked {
                c.flag = PickFlag::Rejected;
            }
        });
        assert_eq!(load_sidecar(&photos[0]).curation.flag, PickFlag::Rejected);
        assert_eq!(load_sidecar(&photos[1]).curation.flag, PickFlag::Picked);
        app.undo_batch();
        wait(app, &ctx);
        for (i, p) in photos.iter().enumerate() {
            assert_eq!(
                load_sidecar(p).curation.flag,
                if i == 1 {
                    PickFlag::Picked
                } else {
                    PickFlag::Unflagged
                }
            );
        }
    });
}
