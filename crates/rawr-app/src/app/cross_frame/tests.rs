use super::*;
use crate::app::tests::test_app;
use image::{Rgba, RgbaImage};
use rawr_core::{ComposeDocument, ComposeLayerKind};
use rawr_gpu::ComposeRenderer;
use std::time::{Duration, Instant};

fn photos(folder: &Path) -> (PathBuf, PathBuf) {
    let active = folder.join("base.png");
    let other = folder.join("nearby.png");
    let mut scene = RgbaImage::from_fn(160, 128, |x, y| {
        let t = (x + y * 2) % 100;
        Rgba([40, 100 + t as u8, 205, 255])
    });
    scene.save(&other).unwrap();
    for y in 46..82 {
        for x in 58..102 {
            scene.put_pixel(x, y, Rgba([255, 30, 30, 255]));
        }
    }
    scene.save(&active).unwrap();
    (active, other)
}

fn review_result(job: &Session) -> (Vec<Row>, String) {
    let deadline = Instant::now() + Duration::from_secs(90);
    loop {
        let result = job
            .receive
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .unwrap();
        match result {
            Message::Review(rows, summary) => return (rows, summary),
            Message::Failed(e) | Message::Warning(e) => panic!("worker failed: {e}"),
            _ => {}
        }
    }
}

fn review_rows(job: &Session) -> Vec<Row> {
    review_result(job).0
}

#[test]
fn cross_frame_nearby_search_prefers_stacks_and_skips_unrelated_frames() {
    test_app("cross_frame_nearby", |app, folder| {
        let ctx = Context::default();
        let (base, other) = photos(folder);
        app.open(folder.to_owned(), &ctx);
        assert_eq!(app.all.len(), 2);
        app.all.sort_by_key(|f| f.path.clone());
        app.all[0].capture_timestamp_unix = Some(100);
        app.all[1].capture_timestamp_unix = Some(104);
        assert_eq!(app.nearby_frames(&base), vec![other.clone()]);
        app.all[1].capture_timestamp_unix = Some(145);
        assert!(app.nearby_frames(&base).is_empty());
        app.all[0].stack_id = Some(7);
        app.all[1].stack_id = Some(7);
        assert_eq!(app.nearby_frames(&base), vec![other]);
        app.all[1].is_video = true;
        assert!(app.nearby_frames(&base).is_empty());
    });
}

#[test]
fn cross_frame_group_review_suggests_only_the_person_who_blinked() {
    test_app("cross_frame_group_review", |app, folder| {
        let ctx = Context::default();
        let base = folder.join("base.png");
        let donor = folder.join("later.png");
        for (frame, path) in [&base, &donor].into_iter().enumerate() {
            let image = RgbaImage::from_fn(160, 96, |x, y| {
                let cx = if x < 80 { 40 } else { 120 };
                let dx = x.abs_diff(cx);
                let dy = y.abs_diff(48);
                if dx * dx + dy * dy > 32 * 32 {
                    return Rgba([40, 60, 110, 255]);
                }
                let open = (x < 80) == (frame == 1);
                let eye = dx.abs_diff(13) <= 5 && y.abs_diff(43) <= if open { 3 } else { 0 };
                let mouth = dx < 11 && y.abs_diff(65) < 2;
                if eye || mouth {
                    Rgba([40, 20, 20, 255])
                } else {
                    Rgba([210, 158, 124, 255])
                }
            });
            image.save(path).unwrap();
        }
        app.set_mode(WorkspaceMode::Library, &ctx);
        app.select(Some(base), &ctx);
        app.selected_paths.insert(donor);
        app.start_group_photo(&ctx);
        let rows = review_rows(app.cross_frame.as_ref().unwrap());
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].options.len(), 2);
        assert_eq!(rows[1].options.len(), 2);
        assert_eq!((rows[0].recommended, rows[1].recommended), (1, 0));
        app.close_top_modal();
        assert_eq!(app.compose.doc.layers.len(), 1);
    });
}

#[test]
fn cross_frame_removal_round_trip_uses_a_real_photo_and_preserves_originals() {
    test_app("cross_frame_removal", |app, folder| {
        let ctx = Context::default();
        let (base, other) = photos(folder);
        let original = std::fs::read(&base).unwrap();
        let donor = std::fs::read(&other).unwrap();
        app.set_mode(WorkspaceMode::Library, &ctx);
        app.select(Some(base.clone()), &ctx);
        app.selected_paths.insert(other.clone());
        app.start_object_removal(&ctx);
        assert!(app.any_modal_open());
        let job = app.cross_frame.as_ref().unwrap();
        job.send
            .send(Request::Search([0.3, 0.3, 0.7, 0.7]))
            .unwrap();
        let rows = review_rows(job);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].recommended, 1);
        let chosen = rows[0].options[1].source;
        assert!(matches!(chosen, Source::Donor(1, _)));
        assert_eq!(app.compose.doc.layers.len(), 1);
        job.send.send(Request::Apply(vec![(0, chosen)])).unwrap();
        let deadline = Instant::now() + Duration::from_secs(90);
        while app.cross_frame.is_some() {
            assert!(Instant::now() < deadline, "burst layer did not complete");
            app.poll(&ctx);
            if app.mode == WorkspaceMode::Compose {
                app.sync_compose_base();
            }
            ctx.run_ui(Default::default(), |_| app.show_cross_frame(&ctx))
                .textures_delta
                .clear();
            std::thread::sleep(Duration::from_millis(8));
        }
        assert_eq!(app.mode, WorkspaceMode::Compose, "{:?}", app.error);
        assert_eq!(app.compose.doc.layers.len(), 2, "{:?}", app.error);
        assert!(app.compose.doc.layers[1].name.contains("nearby.png"));
        assert!(app.compose.doc.layers[1].mask.is_some());
        assert!(app.compose.undo());
        assert_eq!(app.compose.doc.layers.len(), 1);
        assert!(app.compose.redo());
        app.autosave_compose_if_dirty().unwrap();
        let doc =
            ComposeDocument::load_from_path(&ComposeDocument::sidecar_path_for(&base)).unwrap();
        let pixels = image::open(&base).unwrap().to_rgba8();
        let result = ComposeRenderer::new().render_document_rgba8(&doc, &pixels, 160, 128, None);
        let center = (64 * 160 + 80) * 4;
        assert!(result.rgba8[center + 2] > result.rgba8[center]);
        assert_eq!(&result.rgba8[..4], &pixels.as_raw()[..4]);
        assert_eq!(std::fs::read(base).unwrap(), original);
        assert_eq!(std::fs::read(other).unwrap(), donor);
    });
}

#[test]
fn cross_frame_group_patches_keep_existing_layers_and_undo_together() {
    test_app("cross_frame_group", |app, folder| {
        let path = folder.join("base.png");
        app.compose
            .set_base_rgba8(160, 128, vec![200; 160 * 128 * 4], Some(path), 1);
        app.compose.add_blank_pixel_layer();
        let previous = app.compose.doc.clone();
        let mut layers = vec![];
        for (x, color) in [(0.2, [210, 70, 25, 255]), (0.7, [5, 220, 10, 255])] {
            let frame = RgbaImage::from_pixel(160, 128, Rgba(color));
            let area = [x - 0.1, 0.25, x + 0.1, 0.75];
            let patch = rawr_ai::burst::align_face(&frame, &frame, area, area).unwrap();
            layers.push(patch.layer(&frame, format!("{x}")).unwrap());
        }
        app.compose.apply_cross_frame_layers(layers, "Group");
        let doc = &app.compose.doc;
        assert_eq!(doc.layers.len(), 4);
        assert_ne!(doc.layers[2].id, doc.layers[3].id);
        let (_, _, out) = ComposeRenderer::new()
            .try_render_document_rgba16_srgb(doc, vec![1749; 160 * 128 * 4], 160, 128, None)
            .unwrap();
        assert_eq!(out[(64 * 160 + 32) * 4], 210 * 257);
        assert_eq!(out[(64 * 160 + 112) * 4 + 1], 220 * 257);
        assert_eq!(out[0], 1749);
        assert!(app.compose.undo());
        assert_eq!(app.compose.doc, previous);
    });
}

#[test]
fn cross_frame_reconstruction_fallback_stays_in_the_selected_region() {
    test_app("cross_frame_fallback", |app, folder| {
        let (base, _) = photos(folder);
        let input = image::open(base).unwrap().to_rgba16().into_raw();
        let area = [0.3, 0.3, 0.7, 0.7];
        let cancel = AtomicBool::new(false);
        let (layer, engine) = fill::reconstruct(
            (160, 128, input.clone()),
            area,
            &app.develop_state.model_manager,
            &cancel,
            |_| {},
        )
        .unwrap();
        assert!(!engine.is_empty());
        let ComposeLayerKind::PixelLayer { width, height, .. } = layer.kind else {
            panic!()
        };
        assert_eq!((width, height), (64, 52));
        assert_eq!(layer.transform.offset_uv, [0., 0.]);
        cancel.store(true, Ordering::Release);
        assert!(
            fill::reconstruct(
                (160, 128, input),
                area,
                &app.develop_state.model_manager,
                &cancel,
                |_| {}
            )
            .is_err()
        );
    });
}

#[test]
fn cross_frame_cancel_and_stale_results_cannot_modify_a_changed_photo() {
    test_app("cross_frame_cancel", |app, folder| {
        let (base, other) = photos(folder);
        let ctx = Context::default();
        app.select(Some(base), &ctx);
        app.start_group_photo(&ctx);
        assert!(app.cross_frame.is_none());
        app.selected_paths.insert(other);
        app.start_group_photo(&ctx);
        let stop = app.cross_frame.as_ref().unwrap().cancel.clone();
        app.close_top_modal();
        assert!(stop.load(Ordering::Acquire));
        app.start_group_photo(&ctx);
        let stop = app.cross_frame.as_ref().unwrap().cancel.clone();
        app.bump_compose_base_revision();
        app.show_cross_frame(&ctx);
        assert!(stop.load(Ordering::Acquire));
        assert!(!app.any_modal_open());
        assert_eq!(app.compose.doc.layers.len(), 1);
        let deadline = Instant::now() + Duration::from_secs(90);
        while app.active_photo_workers.load(Ordering::Acquire) > 0 {
            assert!(Instant::now() < deadline, "burst worker still alive");
            std::thread::sleep(Duration::from_millis(10));
        }
    });
}

fn eye_frame(shift: (f32, f32), closed: bool) -> RgbaImage {
    let cx = 120.0 + shift.0;
    let cy = 120.0 + shift.1;
    RgbaImage::from_fn(240, 240, |x, y| {
        let lx = x as f32 - cx;
        let ly = y as f32 - cy;
        let shade = ((lx * 0.08).sin() * 8.0 + (ly * 0.1).cos() * 6.0) as i32;
        let mut rgb = [208 + shade, 166 + shade, 142 + shade];
        let brow_y = -25.0 + (lx * 0.05).powi(2) * 4.0;
        if lx.abs() < 38.0 && (ly - brow_y).abs() < 4.0 {
            rgb = [70, 50, 42];
        }
        let ex = lx / 24.0;
        let ey = ly / 11.0;
        let almond = ex * ex + ey * ey;
        if closed {
            let lid_y = 2.0 + 3.0 * ex * ex;
            if lx.abs() < 25.0 && (ly - lid_y).abs() < 2.0 {
                rgb = [45, 32, 30];
            } else if almond < 1.05 {
                rgb = [196 + shade / 2, 154 + shade / 2, 132 + shade / 2];
            }
        } else if almond < 1.0 {
            rgb = [234, 229, 226];
            let ir = lx.hypot(ly);
            if ir < 9.5 {
                let spoke = ((ly.atan2(lx) * 9.0).sin() * 14.0) as i32;
                rgb = [58 + spoke, 112 + spoke, 148 + spoke];
            }
            if ir < 4.2 {
                rgb = [22, 18, 22];
            }
            if (lx + 2.6).hypot(ly + 2.4) < 1.6 {
                rgb = [252, 252, 255];
            }
        } else if almond < 1.32 && ly < 1.0 {
            rgb = [42, 30, 28];
        }
        Rgba([
            rgb[0].clamp(0, 255) as u8,
            rgb[1].clamp(0, 255) as u8,
            rgb[2].clamp(0, 255) as u8,
            255,
        ])
    })
}

#[test]
fn cross_frame_detail_recovery_round_trip_ranks_sharper_rejects_blink_and_applies_full_res() {
    test_app("cross_frame_detail_recovery", |app, folder| {
        let ctx = Context::default();
        let base_path = folder.join("base.png");
        let sharp_path = folder.join("tack_sharp.png");
        let mid_path = folder.join("mild_sharp.png");
        let blink_path = folder.join("blink.png");
        let softer_path = folder.join("softer.png");

        let sharp = eye_frame((0.0, 0.0), false);
        image::imageops::blur(&sharp, 2.2).save(&base_path).unwrap();
        eye_frame((6.0, -4.0), false).save(&sharp_path).unwrap();
        image::imageops::blur(&eye_frame((-3.0, 2.0), false), 1.0)
            .save(&mid_path)
            .unwrap();
        eye_frame((2.0, 1.0), true).save(&blink_path).unwrap();
        image::imageops::blur(&sharp, 3.2)
            .save(&softer_path)
            .unwrap();

        let originals: Vec<_> = [
            &base_path,
            &sharp_path,
            &mid_path,
            &blink_path,
            &softer_path,
        ]
        .into_iter()
        .map(|p| (p.clone(), std::fs::read(p).unwrap()))
        .collect();

        app.set_mode(WorkspaceMode::Library, &ctx);
        app.select(Some(base_path.clone()), &ctx);
        for donor in [&mid_path, &blink_path, &softer_path, &sharp_path] {
            app.selected_paths.insert(donor.clone());
        }
        app.start_detail_recovery(&ctx);
        assert!(app.any_modal_open(), "{:?}", app.error);

        let area = [0.32, 0.34, 0.68, 0.64];
        let job = app.cross_frame.as_ref().unwrap();
        job.send.send(Request::Search(area)).unwrap();
        let (rows, summary) = review_result(job);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].options.len(), 3, "summary={summary}");
        assert_eq!(rows[0].recommended, 1);
        assert_eq!(rows[0].selected, 1);
        assert_eq!(rows[0].options[1].label, "tack_sharp.png");
        assert_eq!(rows[0].options[2].label, "mild_sharp.png");
        assert!(summary.contains("rejected"), "summary={summary}");
        assert!(summary.contains("not sharper"), "summary={summary}");

        let chosen = rows[0].options[1].source;
        assert!(matches!(chosen, Source::Donor(_, _)));
        assert_eq!(app.compose.doc.layers.len(), 1);

        // Feed the review rows into the modal UI and verify rendering does not panic.
        if let Some(session) = app.cross_frame.as_mut() {
            session.review.receive(Message::Review(rows, summary));
        }
        ctx.run_ui(Default::default(), |_| app.show_cross_frame(&ctx))
            .textures_delta
            .clear();

        app.cross_frame
            .as_ref()
            .unwrap()
            .send
            .send(Request::Apply(vec![(0, chosen)]))
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(90);
        while app.cross_frame.is_some() {
            assert!(
                Instant::now() < deadline,
                "detail recovery did not complete"
            );
            app.poll(&ctx);
            if app.mode == WorkspaceMode::Compose {
                app.sync_compose_base();
            }
            ctx.run_ui(Default::default(), |_| app.show_cross_frame(&ctx))
                .textures_delta
                .clear();
            std::thread::sleep(Duration::from_millis(8));
        }

        assert_eq!(app.mode, WorkspaceMode::Compose, "{:?}", app.error);
        assert_eq!(app.compose.doc.layers.len(), 2, "{:?}", app.error);
        assert_eq!(app.compose.doc.layers[1].name, "Detail · tack_sharp.png");
        assert!(app.compose.doc.layers[1].mask.is_some());
        assert!(app.compose.undo());
        assert_eq!(app.compose.doc.layers.len(), 1);
        assert!(app.compose.redo());

        app.autosave_compose_if_dirty().unwrap();
        let doc = ComposeDocument::load_from_path(&ComposeDocument::sidecar_path_for(&base_path))
            .unwrap();
        let base_pixels = image::open(&base_path).unwrap().to_rgba8();
        let rendered = ComposeRenderer::new().render_document_rgba8(
            &doc,
            &base_pixels,
            base_pixels.width(),
            base_pixels.height(),
            None,
        );
        let composed =
            RgbaImage::from_raw(base_pixels.width(), base_pixels.height(), rendered.rgba8).unwrap();
        let sharp_before = rawr_ai::burst::detail_sharpness(&base_pixels, area).unwrap();
        let sharp_after = rawr_ai::burst::detail_sharpness(&composed, area).unwrap();
        assert!(
            sharp_after > sharp_before + 0.08,
            "before={sharp_before} after={sharp_after}"
        );
        assert_eq!(composed.get_pixel(0, 0), base_pixels.get_pixel(0, 0));
        for (path, bytes) in originals {
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
        }
    });
}

#[test]
fn cross_frame_detail_recovery_uses_nearby_frames_and_errors_when_none() {
    test_app("cross_frame_detail_nearby", |app, folder| {
        let ctx = Context::default();
        let base_path = folder.join("base.png");
        let neighbor_path = folder.join("neighbor.png");
        let sharp = eye_frame((0.0, 0.0), false);
        image::imageops::blur(&sharp, 2.0).save(&base_path).unwrap();
        eye_frame((4.0, -3.0), false).save(&neighbor_path).unwrap();

        app.open(folder.to_owned(), &ctx);
        app.all.sort_by_key(|f| f.path.clone());
        app.all[0].capture_timestamp_unix = Some(100);
        app.all[1].capture_timestamp_unix = Some(500);
        app.select(Some(base_path.clone()), &ctx);

        // Single selection with no nearby frames reports an actionable error.
        app.start_detail_recovery(&ctx);
        assert!(app.cross_frame.is_none());
        assert!(app.error.is_some());

        // When a nearby frame exists within the burst window, it opens automatically.
        app.error = None;
        app.all[1].capture_timestamp_unix = Some(102);
        app.start_detail_recovery(&ctx);
        assert!(app.cross_frame.is_some(), "{:?}", app.error);

        let area = [0.32, 0.34, 0.68, 0.64];
        let job = app.cross_frame.as_ref().unwrap();
        job.send.send(Request::Search(area)).unwrap();
        let (rows, _) = review_result(job);
        assert_eq!(rows[0].options.len(), 2);
        assert_eq!(rows[0].options[1].label, "neighbor.png");

        // Stale base revision cancels cleanly without modifying Compose.
        let stop = app.cross_frame.as_ref().unwrap().cancel.clone();
        app.bump_compose_base_revision();
        app.show_cross_frame(&ctx);
        assert!(stop.load(Ordering::Acquire));
        assert!(!app.any_modal_open());
        assert_eq!(app.compose.doc.layers.len(), 1);

        let deadline = Instant::now() + Duration::from_secs(90);
        while app.active_photo_workers.load(Ordering::Acquire) > 0 {
            assert!(Instant::now() < deadline, "detail worker still alive");
            std::thread::sleep(Duration::from_millis(10));
        }
    });
}
