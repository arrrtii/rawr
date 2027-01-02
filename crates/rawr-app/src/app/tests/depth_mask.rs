use super::{RawrApp, test_app};
use crate::develop_panel::{ActiveCanvasTool, DevelopTab};
use egui::{Context, Event, Modifiers, PointerButton, Pos2, RawInput, Rect, pos2, vec2};
use rawr_ai::{AiMaskTarget, GeneratedMask};
use rawr_catalog::load_sidecar;
use rawr_core::{DepthSelection, parse_xmp_develop_recipe};
use rawr_decode::generate_synthetic_bayer_raw;
use std::fs;
use std::sync::Arc;

fn generate_depth(app: &mut RawrApp, size: u32) {
    app.develop_state.active_tab = DevelopTab::Masks;
    app.develop_state.people_scanned_for_photo = true;
    app.apply_generated_ai_mask(
        GeneratedMask {
            target: AiMaskTarget::Depth,
            width: size,
            height: size,
            alpha_r8: (0..size * size)
                .map(|i| ((i % size) * 255 / (size - 1)) as u8)
                .collect(),
            engine_label: "Test".to_owned(),
            elapsed_ms: 1.,
        },
        None,
    );
    assert_eq!(app.canvas.tool, ActiveCanvasTool::MaskDepth(0));
    assert_eq!(app.overlays.selected_mask_overlay, Some(0));
    assert_eq!(selection(app), None);
}

fn selection(app: &RawrApp) -> Option<DepthSelection> {
    app.recipe.masks[0].sub_masks[0].depth_selection()
}

fn frame(ctx: &Context, app: &mut RawrApp, events: Vec<Event>) {
    let input = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1920., 1280.))),
        events,
        ..Default::default()
    };
    ctx.run_ui(input, |ui| app.frame(ui)).textures_delta.clear();
}

fn button(pos: Pos2, pressed: bool) -> Event {
    Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    }
}

#[test]
fn depth_pin_updates_at_subpixel_positions_and_commits_once_on_release() {
    test_app("depth_pin", |app, folder| {
        let ctx = Context::default();
        app.open_in_memory_develop(Arc::new(generate_synthetic_bayer_raw(192, 128)));
        let photo = folder.join("depth.jpg");
        fs::write(&photo, []).unwrap();
        app.selected = Some(photo.clone());
        generate_depth(app, 64);
        let original = app.recipe.clone();
        let history_len = app.history_labels.len();
        frame(&ctx, app, vec![]);
        let start = pos2(550., 410.);
        frame(&ctx, app, vec![Event::PointerMoved(start)]);
        assert_eq!(selection(app), None);
        frame(&ctx, app, vec![button(start, true)]);
        let mut last = selection(app).unwrap();
        for step in 1..=16 {
            let pos = start + vec2(step as f32 * 0.125, 0.);
            frame(&ctx, app, vec![Event::PointerMoved(pos)]);
            let current = selection(app).unwrap();
            assert!(current.point[0] > last.point[0]);
            assert_eq!(current.point[1], last.point[1]);
            assert_eq!(current.range, DepthSelection::default().range);
            last = current;
        }
        assert_eq!(app.history_labels.len(), history_len);
        assert!(app.pending_brush_save.is_none());
        assert_eq!(app.sidecar.active_recipe(), &original);
        let end = pos2(920., 530.);
        frame(
            &ctx,
            app,
            vec![
                Event::PointerMoved(end),
                button(end, false),
                Event::PointerMoved(start),
            ],
        );
        let point = selection(app).unwrap().point;
        assert!(point[0] > last.point[0] && point[1] > last.point[1]);
        assert_eq!(app.history_labels.len(), history_len + 1);
        assert!(app.pending_brush_save.is_some());
        assert!(app.pending_ai.is_none());
        let edited = app.recipe.clone();
        app.persist_sidecar_if_dirty().unwrap();
        assert_eq!(load_sidecar(&photo).active_recipe(), &edited);
        let xmp = fs::read_to_string(folder.join("depth.xmp")).unwrap();
        let synced = parse_xmp_develop_recipe(&xmp).unwrap();
        assert_eq!(
            synced.masks[0].sub_masks[0].depth_selection(),
            selection(app)
        );
        app.undo_redo(false);
        assert_eq!(app.recipe, original);
        app.undo_redo(true);
        assert_eq!(app.recipe, edited);
        assert_eq!(load_sidecar(&photo).active_recipe(), &edited);
    });
}

#[test]
fn depth_click_and_focus_loss_keep_the_pin_through_ai_refresh() {
    test_app("depth_refresh", |app, _| {
        let ctx = Context::default();
        app.open_in_memory_develop(Arc::new(generate_synthetic_bayer_raw(192, 128)));
        generate_depth(app, 16);
        frame(&ctx, app, vec![]);
        let start = pos2(565., 445.);
        let end = pos2(990., 690.);
        frame(
            &ctx,
            app,
            vec![
                Event::PointerMoved(start),
                button(start, true),
                button(start, false),
            ],
        );
        let first = selection(app).unwrap();
        let count = app.history_labels.len();
        frame(
            &ctx,
            app,
            vec![
                button(start, true),
                Event::PointerMoved(end),
                Event::WindowFocused(false),
            ],
        );
        let second = selection(app).unwrap();
        assert_ne!(first.point, second.point);
        assert_eq!(app.history_labels.len(), count + 1);
        frame(
            &ctx,
            app,
            vec![
                Event::WindowFocused(true),
                Event::PointerMoved(start),
                button(start, false),
            ],
        );
        assert_eq!(selection(app), Some(second));
        app.apply_recomputed_ai_masks(
            vec![(
                0,
                vec![(
                    0,
                    GeneratedMask {
                        target: AiMaskTarget::Depth,
                        width: 2,
                        height: 1,
                        alpha_r8: vec![255, 0],
                        engine_label: "Test".into(),
                        elapsed_ms: 1.,
                    },
                )],
            )],
            1.,
        );
        assert_eq!(selection(app), Some(second));
        assert!(matches!(
            &app.recipe.masks[0].sub_masks[0],
            rawr_core::SubMask::Raster {
                width: 2,
                height: 1,
                ..
            }
        ));
    });
}

/// Full Develop UI input plus a completed GPU preview, excluding window presentation.
#[test]
#[ignore = "hardware-dependent depth timings"]
fn measure_depth_tracking() {
    test_app("depth_perf", |app, folder| {
        let ctx = Context::default();
        let img = Arc::new(generate_synthetic_bayer_raw(1920, 1280));
        app.open_in_memory_develop(Arc::clone(&img));
        let photo = folder.join("depth.jpg");
        fs::write(&photo, []).unwrap();
        app.selected = Some(photo);
        generate_depth(app, 1024);
        let mut gpu = rawr_gpu::HeadlessGpu::new().unwrap();
        gpu.pipeline
            .load_decoded_image(&gpu.device, &gpu.queue, &img, &app.recipe, app.overlays);
        gpu.pipeline.poll_histogram(&gpu.device, true);
        let start = pos2(500., 600.);
        frame(&ctx, app, vec![]);
        frame(
            &ctx,
            app,
            vec![Event::PointerMoved(start), button(start, true)],
        );
        let initial = selection(app).unwrap().point[0];
        let mut times = Vec::new();
        let mut max_error = 0.0_f32;
        let mut last = initial;
        for x in 1..=800 {
            let pos = start + vec2(x as f32, 0.);
            app.gpu_dirty = false;
            let t = std::time::Instant::now();
            frame(&ctx, app, vec![Event::PointerMoved(pos)]);
            assert!(app.gpu_dirty);
            gpu.pipeline
                .update_develop(&gpu.device, &gpu.queue, &app.recipe, app.overlays);
            gpu.pipeline.poll_histogram(&gpu.device, true);
            times.push(t.elapsed());
            let point = selection(app).unwrap().point[0];
            assert!(point > last);
            max_error =
                max_error.max(((point - initial) * 1920. * app.canvas.zoom() - x as f32).abs());
            last = point;
        }
        assert!(app.pending_brush_save.is_none());
        let t = std::time::Instant::now();
        frame(&ctx, app, vec![button(start + vec2(800., 0.), false)]);
        let release = t.elapsed();
        assert!(app.pending_brush_save.is_some());
        assert_eq!(gpu.pipeline.raster_mask_upload_count(), 1);
        assert!(max_error < 0.001);
        times.sort();
        println!(
            "{}: {}/800 updates, one upload, max error {max_error:.4} px, median {:?}, p95 {:?}, release {release:?}",
            gpu.pipeline.adapter_label(),
            times.len(),
            times[400],
            times[760]
        );
        app.persist_sidecar_if_dirty().unwrap();
    });
}
