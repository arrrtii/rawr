use super::super::tests::test_app;
use super::*;
use rawr_catalog::load_sidecar;
use rawr_core::{AiMaskSource, MaskCombineOp, PeopleMaskPart};
use std::time::{Duration, Instant};

fn analyze(app: &RawrApp, ctx: &Context, tool: Tool, paths: &[PathBuf]) -> Review {
    analyze_review(app, ctx, Review::new(app, tool, paths.to_vec(), None))
}

fn analyze_review(app: &RawrApp, ctx: &Context, mut review: Review) -> Review {
    review.start(app, ctx);
    let deadline = Instant::now() + Duration::from_secs(120);
    while matches!(review.stage, Stage::Reading(_)) && Instant::now() < deadline {
        review.poll(ctx);
        std::thread::sleep(Duration::from_millis(5));
    }
    if let Stage::Failed(err) = &review.stage {
        panic!("{err}")
    }
    assert!(matches!(review.stage, Stage::Ready));
    assert_eq!(review.rows.len(), review.paths.len());
    for row in &review.rows {
        assert!(!row.failed, "{:?}", row.notes);
    }
    let mut result = ctx.run_ui(egui::RawInput::default(), |ui| {
        review.panel(ui.ctx());
    });
    result.textures_delta.clear();
    assert!(!result.shapes.is_empty());
    review
}
fn finish(app: &mut RawrApp, ctx: &Context) {
    let deadline = Instant::now() + Duration::from_secs(120);
    while app.pending_bulk_edit.is_some() && Instant::now() < deadline {
        app.poll(ctx);
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(app.pending_bulk_edit.is_none());
}

#[test]
fn preview_match_commit_undo_and_skip_stale() {
    test_app("shoot_match", |app, folder| {
        let ctx = Context::default();
        if let Err(e) = rawr_gpu::HeadlessGpu::with_lens_db(app.lens_db.clone()) {
            assert!(
                std::env::var_os("RAWR_FORCE_FALLBACK_ADAPTER").is_none(),
                "{e}"
            );
            return;
        }
        let paths: Vec<_> = [175, 80, 115]
            .into_iter()
            .enumerate()
            .map(|(i, value)| {
                let path = folder.join(format!("frame{i}.png"));
                image::RgbImage::from_pixel(120, 80, image::Rgb([value, value, value]))
                    .save(&path)
                    .unwrap();
                path
            })
            .collect();
        app.open(folder.to_owned(), &ctx);
        app.select(Some(paths[0].clone()), &ctx);
        let mut target = load_sidecar(&paths[1]);
        target.active_recipe_mut().texture = 14.;
        app.catalog.persist_sidecar(&paths[1], &target).unwrap();
        let mut review = analyze(app, &ctx, Tool::Look, &paths);
        assert!(review.rows[1].selected());
        assert_eq!(
            load_sidecar(&paths[1]).active_recipe(),
            target.active_recipe()
        );
        let mut newer = load_sidecar(&paths[2]);
        newer.active_recipe_mut().exposure = -1.;
        app.catalog.persist_sidecar(&paths[2], &newer).unwrap();
        app.catalog
            .update_curation_quick(&paths[1], |c| c.rating = 4)
            .unwrap();
        review.apply(app);
        assert!(app.pending_bulk_edit.is_some());
        finish(app, &ctx);
        assert!(app.batch_history.available());
        let applied = load_sidecar(&paths[1]);
        assert_eq!(applied.curation.rating, 4);
        assert_eq!(applied.active_recipe().texture, 14.);
        assert!(applied.active_recipe().exposure > 0.);
        assert_eq!(
            load_sidecar(&paths[2]).active_recipe(),
            newer.active_recipe()
        );
        app.undo_batch();
        finish(app, &ctx);
        assert_eq!(
            load_sidecar(&paths[1]).active_recipe(),
            target.active_recipe()
        );
        assert_eq!(load_sidecar(&paths[1]).curation.rating, 4);
    });
}

fn person_layer(idx: Option<usize>) -> LocalMask {
    let mask = rawr_ai::GeneratedMask {
        width: 2,
        height: 2,
        alpha_r8: vec![255; 4],
        target: rawr_ai::AiMaskTarget::Subject,
        engine_label: String::new(),
        elapsed_ms: 0.,
    };
    let mut m = LocalMask {
        id: LocalMask::fresh_id(),
        sub_masks: vec![mask.into_submask_with_source(
            MaskCombineOp::Add,
            Some(AiMaskSource::People {
                parts: vec![PeopleMaskPart::FaceSkin],
                person_index: idx,
            }),
        )],
        ..Default::default()
    };
    m.adjustments.exposure = 0.35;
    m
}
#[test]
fn single_person_and_linked_masks_are_scoped_but_group_wide_masks_are_never_guessed() {
    let a = person_layer(Some(0));
    let linked = LocalMask {
        sub_masks: vec![SubMask::Linked {
            mask_id: a.id.clone(),
            op: MaskCombineOp::Add,
        }],
        ..Default::default()
    };
    let recipe = EditRecipe {
        masks: vec![a, linked, person_layer(None)],
        ..Default::default()
    };
    assert_eq!(people::templates(&recipe, 1, false)[0].len(), 3);
    let groups = people::templates(&recipe, 2, false);
    assert_eq!(groups[0].len(), 2);
    assert!(groups[1].is_empty());
    assert!(
        matches!(&groups[0][0].sub_masks[0],SubMask::Raster{alpha_r8,..} if alpha_r8.is_empty())
    );
}

#[test]
fn cancellation_and_dismiss_restore_export_without_launching() {
    test_app("shoot_close", |app, _| {
        let ctx = Context::default();
        let r = Review::new(
            app,
            Tool::Check,
            vec![PathBuf::from("a")],
            Some(ExportScope::Current),
        );
        let flag = r.cancel.clone();
        app.shoot_review = Some(r);
        assert!(app.any_modal_open());
        app.close_top_modal();
        assert!(app.export.open);
        assert!(flag.load(Ordering::Acquire));
        assert!(app.shoot_review.is_none());
        assert_eq!(app.export.active_and_queued_counts(), (0, 0));
        app.poll(&ctx);
    });
}

#[test]
#[ignore = "uses the public astronaut fixture and installed YuNet, SFace and portrait models"]
fn real_portrait_rebuild_and_delivery() {
    test_app("shoot_faces", |app, folder| {
        let ctx = Context::default();
        let root = PathBuf::from(std::env::var_os("RAWR_MASK_FIXTURES").unwrap());
        app.develop_state.model_manager =
            ModelManager::new(PathBuf::from(std::env::var_os("RAWR_MASK_MODELS").unwrap()));
        let paths = [folder.join("a.png"), folder.join("b.png")];
        std::fs::copy(root.join("astronaut.png"), &paths[0]).unwrap();
        image::open(&paths[0])
            .unwrap()
            .brighten(-6)
            .save(&paths[1])
            .unwrap();
        app.open(folder.to_owned(), &ctx);
        app.select(Some(paths[0].clone()), &ctx);
        app.recipe.masks.push(person_layer(Some(0)));
        app.commit();
        let mut review = analyze(app, &ctx, Tool::People, &paths);
        assert!(review.rows[1].selected(), "{:?}", review.rows[1].notes);
        review.apply(app);
        finish(app, &ctx);
        let applied = load_sidecar(&paths[1]);
        let mask = &applied.active_recipe().masks[0];
        assert!(!mask.ai_stale);
        assert!(
            matches!(&mask.sub_masks[0],SubMask::Raster{alpha_r8,..} if alpha_r8.len()>65536 && alpha_r8.contains(&0) && alpha_r8.iter().any(|&a|a>100))
        );
        let delivery = analyze(app, &ctx, Tool::Check, &paths);
        assert!(!delivery.rows[1].notes.is_empty());
        app.undo_batch();
        finish(app, &ctx);
        assert!(load_sidecar(&paths[1]).active_recipe().masks.is_empty());
    });
}

#[test]
#[ignore = "requires the public astronaut fixture plus face, portrait, subject and matting models"]
fn real_tracked_brush_review_apply_and_undo() {
    test_app("shoot_track", |app, folder| {
        let ctx = Context::default();
        let root = PathBuf::from(std::env::var_os("RAWR_MASK_FIXTURES").unwrap());
        app.develop_state.model_manager =
            ModelManager::new(PathBuf::from(std::env::var_os("RAWR_MASK_MODELS").unwrap()));
        let paths = [folder.join("ref.png"), folder.join("moved.png")];
        std::fs::copy(root.join("astronaut.png"), &paths[0]).unwrap();
        let mut target = image::open(&paths[0]).unwrap().into_rgba8();
        let w = target.width() as usize;
        for line in target.chunks_exact_mut(w * 4) {
            line.rotate_right(24 * 4);
        }
        target.save(&paths[1]).unwrap();
        app.open(folder.to_owned(), &ctx);
        app.select(Some(paths[0].clone()), &ctx);
        let mut painted = person_layer(Some(0));
        painted.adjustments.exposure = 0.1;
        let dab = rawr_core::BrushDab {
            pos: [0.395, 0.2],
            radius: 0.01,
            feather: 0.7,
            flow: 0.65,
        };
        painted.sub_masks.push(SubMask::Brush {
            op: MaskCombineOp::Subtract,
            dabs: vec![dab],
            auto_mask: true,
        });
        app.recipe.masks.push(painted);
        let mut subject = person_layer(None);
        subject.adjustments.exposure = 0.;
        let sample = rawr_core::MatteBackgroundSample {
            point: [0.348, 0.225],
            radius: 0.022,
        };
        let mut edges = rawr_core::SubjectEdges {
            matte: rawr_core::SubjectMatte::new(2, 2, vec![174; 4]),
            ..Default::default()
        };
        edges.settings.background_samples.push(sample);
        if let SubMask::Raster {
            source,
            subject_edges,
            ..
        } = &mut subject.sub_masks[0]
        {
            *source = Some(AiMaskSource::Target {
                target_id: "subject".into(),
            });
            *subject_edges = Some(Box::new(edges));
        }
        app.recipe.masks.push(subject);
        app.commit();
        let mut request = Review::new(app, Tool::People, paths.to_vec(), None);
        assert!(request.offers_tracking && !request.track_brushes);
        request.track_brushes = true;
        let mut review = analyze_review(app, &ctx, request);
        assert!(review.rows[1].selected(), "{:?}", review.rows[1].notes);
        assert!(load_sidecar(&paths[1]).active_recipe().masks.is_empty());
        review.apply(app);
        finish(app, &ctx);
        let result = load_sidecar(&paths[1]);
        let SubMask::Brush {
            dabs,
            op: MaskCombineOp::Subtract,
            auto_mask: true,
        } = &result.active_recipe().masks[0].sub_masks[1]
        else {
            panic!()
        };
        assert!((dabs[0].pos[0] - dab.pos[0] - 24. / w as f32).abs() < 2. / w as f32);
        assert!((dabs[0].pos[1] - dab.pos[1]).abs() < 2. / w as f32);
        assert_eq!((dabs[0].feather, dabs[0].flow), (dab.feather, dab.flow));
        let rebuilt = result.active_recipe().masks[1].sub_masks[0]
            .subject_edges()
            .unwrap();
        let updated = &rebuilt.settings.background_samples;
        assert!((updated[0].point[0] - sample.point[0] - 24. / w as f32).abs() < 2. / w as f32);
        let matte = rebuilt.matte.as_ref().unwrap();
        assert_eq!(matte.applied_samples(), updated);
        assert!(matte.dimensions().0 > 200 && matte.pixels().iter().any(|a| *a != 174));
        app.undo_batch();
        finish(app, &ctx);
        assert!(load_sidecar(&paths[1]).active_recipe().masks.is_empty());
    });
}

#[test]
#[ignore = "uses the public two-person Ultralytics fixture and installed face models"]
fn real_people_switch_places_and_keep_different_edits() {
    let models = ModelManager::new(PathBuf::from(std::env::var_os("RAWR_MASK_MODELS").unwrap()));
    let root = PathBuf::from(std::env::var_os("RAWR_MASK_FIXTURES").unwrap());
    let rgb = image::open(root.join("zidane.jpg")).unwrap().to_rgba16();
    let (w, h) = rgb.dimensions();
    let mut image = Image {
        w,
        h,
        pixels: rgb.into_raw(),
    };
    let source = people::Portraits::scan(&image, &models);
    assert_eq!(source.faces.len(), 2);
    // Move the entire left and right regions across the frame without
    // mirroring either face or assuming an identity for either detection.
    let cut = ((source.faces[0].face_box_uv[2] + source.faces[1].face_box_uv[0]) * 0.5 * w as f32)
        as usize;
    for row in image.pixels.chunks_exact_mut(w as usize * 4) {
        row.rotate_left(cut * 4);
    }
    let target = people::Portraits::scan(&image, &models);
    let mapping = source.suggest(&target);
    assert_eq!(mapping, [Some(1), Some(0)]);
    let mut first = person_layer(Some(0));
    first.adjustments.exposure = -0.25;
    let groups = vec![vec![first], vec![person_layer(Some(1))]];
    let mut recipe = EditRecipe::default();
    let locations: Vec<_> = target.faces.iter().map(|f| f.face_box_uv).collect();
    people::rebuild(
        &mut recipe,
        &groups,
        &mapping,
        &locations,
        &image,
        &models,
        &Default::default(),
    )
    .unwrap();
    for (mask, person, ev) in [(&recipe.masks[0], 1, -0.25), (&recipe.masks[1], 0, 0.35)] {
        assert_eq!(mask.adjustments.exposure, ev);
        assert!(
            matches!(mask.sub_masks[0].ai_source(),Some(AiMaskSource::People{person_index:Some(i),..}) if *i==person)
        );
        let SubMask::Raster {
            width, alpha_r8, ..
        } = &mask.sub_masks[0]
        else {
            panic!("missing generated layer")
        };
        let mut sum = 0.;
        let mut mass = 0.;
        for (i, &v) in alpha_r8.iter().enumerate() {
            sum += v as f64 * (i % *width as usize) as f64 / *width as f64;
            mass += v as f64;
        }
        let center = (sum / mass) as f32;
        assert!((locations[person][0]..=locations[person][2]).contains(&center));
    }
}
