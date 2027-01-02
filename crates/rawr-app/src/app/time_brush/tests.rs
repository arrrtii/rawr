use super::*;
use super::{
    blend::Mode,
    mask::{Brush, Paint},
};
use crate::app::tests::test_app;
use image::{Rgba, RgbaImage};
use rawr_core::ComposeDocument;
use rawr_gpu::ComposeRenderer;
use std::time::{Duration, Instant};

fn setup(app: &mut RawrApp, ctx: &Context, folder: &Path) -> (PathBuf, PathBuf) {
    let base = folder.join("start.png");
    let donor = folder.join("end.png");
    RgbaImage::from_pixel(160, 128, Rgba([255, 0, 0, 255]))
        .save(&base)
        .unwrap();
    RgbaImage::from_pixel(160, 128, Rgba([0, 0, 255, 255]))
        .save(&donor)
        .unwrap();
    app.set_mode(WorkspaceMode::Library, ctx);
    app.select(Some(base.clone()), ctx);
    app.selected_paths.insert(donor.clone());
    app.open_time_brush(ctx);
    assert!(app.time_brush.is_open(), "{:?}", app.error);
    (base, donor)
}

fn result(job: &Session) -> Update {
    loop {
        match job.receive.recv_timeout(Duration::from_secs(90)).unwrap() {
            Update::Progress(_) => continue,
            Update::Failed(e) => panic!("Time Brush worker stopped: {e}"),
            msg => return msg,
        }
    }
}

#[test]
fn cancel_or_change_selection_drops_time_brush_session() {
    test_app("time_cancel", |app, folder| {
        let ctx = Context::default();
        setup(app, &ctx, folder);
        let stop = app.time_brush.0.as_ref().unwrap().stop.clone();
        app.time_brush.cancel();
        assert!(stop.load(Ordering::Acquire));
        app.open_time_brush(&ctx);
        assert!(app.time_brush.is_open());
        app.scope_session_id = app.scope_session_id.wrapping_add(1);
        app.show_time_brush(&ctx);
        assert!(!app.time_brush.is_open());
        assert_eq!(app.compose.doc.layers.len(), 1);
    });
}

#[test]
fn time_brush_preview_and_native_layers_preserve_sources_and_undo_together() {
    test_app("time_native", |app, folder| {
        let ctx = Context::default();
        let (base, donor) = setup(app, &ctx, folder);
        let original = std::fs::read(&base).unwrap();
        let other = std::fs::read(&donor).unwrap();
        let job = app.time_brush.0.as_mut().unwrap();
        job.send.try_send(Request::Analyze(false)).unwrap();
        let ready = result(job);
        let base_index = match &ready {
            Update::Ready {
                names, base_index, ..
            } => {
                assert_eq!(names.len(), 2);
                *base_index
            }
            Update::Retry(e) => panic!("Failed to prepare burst: {e}"),
            _ => panic!("Missing review"),
        };
        job.panel.receive(&ctx, ready);
        let effect = job.panel.next_preview().unwrap();
        assert_eq!(effect, Effect::all(2));
        job.send.try_send(Request::Preview(effect)).unwrap();
        let preview = result(job);
        let Update::Preview(_, pixels) = &preview else {
            panic!("Missing preview");
        };
        assert_eq!(pixels.len(), 160 * 128 * 4);
        job.panel.receive(&ctx, preview);
        assert!(job.panel.next_preview().is_none());
        ctx.run_ui(Default::default(), |_| {
            job.panel.show(&ctx, false);
        })
        .textures_delta
        .clear();
        let mut paint = Paint::new([160, 128]);
        paint.draw(Brush::default(), [0.75, 0.5]);
        let first = Plan {
            effect: Effect::all(2),
            strength: 80,
            strokes: paint.path,
        };
        let mut second = Paint::new([160, 128]);
        second.draw(Brush::default(), [0.25, 0.5]);
        let second = Plan {
            effect: Effect {
                mode: Mode::Freeze,
                first: 1 - base_index,
                count: 1,
            },
            strength: 100,
            strokes: second.path,
        };
        job.send
            .try_send(Request::Apply(vec![first, second]))
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(90);
        while app.time_brush.is_open() {
            assert!(
                Instant::now() < deadline,
                "Time Brush layers did not finish"
            );
            app.poll(&ctx);
            if app.mode == WorkspaceMode::Compose {
                app.sync_compose_base();
            }
            ctx.run_ui(Default::default(), |_| app.show_time_brush(&ctx))
                .textures_delta
                .clear();
            std::thread::sleep(Duration::from_millis(8));
        }
        assert_eq!(app.mode, WorkspaceMode::Compose, "{:?}", app.error);
        assert_eq!(app.compose.doc.layers.len(), 3);
        assert!(app.compose.undo());
        assert_eq!(app.compose.doc.layers.len(), 1);
        assert!(app.compose.redo());
        app.autosave_compose_if_dirty().unwrap();
        let doc =
            ComposeDocument::load_from_path(&ComposeDocument::sidecar_path_for(&base)).unwrap();
        let pixels = image::open(&base).unwrap().to_rgba8();
        let render = ComposeRenderer::new().render_document_rgba8(&doc, &pixels, 160, 128, None);
        let donor_area = (64 * 160 + 40) * 4;
        assert!(render.rgba8[donor_area + 2] > render.rgba8[donor_area]);
        let smooth = (64 * 160 + 120) * 4;
        assert!(render.rgba8[smooth + 2] > 0 && render.rgba8[smooth] > 0);
        assert_eq!(&render.rgba8[..4], &pixels.as_raw()[..4]);
        assert_eq!(std::fs::read(&base).unwrap(), original);
        assert_eq!(std::fs::read(&donor).unwrap(), other);
    });
}

#[test]
fn externally_replaced_donor_is_rejected_before_commit() {
    test_app("time_changed", |app, folder| {
        let ctx = Context::default();
        let (_, donor) = setup(app, &ctx, folder);
        let job = app.time_brush.0.as_mut().unwrap();
        job.send.try_send(Request::Analyze(false)).unwrap();
        assert!(matches!(result(job), Update::Ready { .. }));
        std::fs::write(donor, b"changed").unwrap();
        let mut paint = Paint::new([160, 128]);
        paint.fill(255);
        let plan = Plan {
            effect: Effect::all(2),
            strokes: paint.path,
            strength: 100,
        };
        job.send.try_send(Request::Apply(vec![plan])).unwrap();
        assert!(matches!(result(job), Update::Retry(_)));
        app.time_brush.cancel();
        assert_eq!(app.compose.doc.layers.len(), 1);
    });
}
