use super::super::tests::test_app;
use super::*;
use std::{
    fs,
    time::{Duration, Instant},
};

fn setup(app: &mut RawrApp, folder: &Path, ctx: &Context) -> Session {
    let base = folder.join("Z_base.png");
    let other = folder.join("A_other.png");
    let img = image::RgbImage::from_fn(160, 128, |x, y| {
        let v = (123.
            + 44. * (x as f32 * 0.23 + y as f32 * 0.058).cos()
            + 31. * (y as f32 * 0.22).sin()
            + 18. * ((x * x + y * y) as f32 * 0.002).sin()) as u8;
        image::Rgb([v, v, v])
    });
    img.save(&base).unwrap();
    img.save(&other).unwrap();
    app.selected = Some(base.clone());
    app.selected_paths = HashSet::from([base.clone(), other]);
    app.open_smart_fusion(ctx);
    let mut session = app.smart_fusion.session.take().unwrap();
    assert_eq!(session.paths[0], base);
    ctx.run_ui(Default::default(), |_| {
        session.panel(ctx);
    })
    .textures_delta
    .clear();
    session.launch(app, ctx);
    assert!(settle(&mut session).is_none());
    assert!(
        matches!(session.stage, Stage::Review),
        "{:?} {:?}",
        session.error,
        session.reports
    );
    ctx.run_ui(Default::default(), |_| {
        session.panel(ctx);
    })
    .textures_delta
    .clear();
    session
}

fn settle(session: &mut Session) -> Option<Saved> {
    let deadline = Instant::now() + Duration::from_secs(30);
    while matches!(session.stage, Stage::Running | Stage::Saving) || session.detail_pending {
        if let Some(saved) = session.poll() {
            return Some(saved);
        }
        assert!(Instant::now() < deadline, "Fusion timed out");
        std::thread::sleep(Duration::from_millis(5));
    }
    None
}

#[test]
fn review_detail_and_save_new_linear_dng_without_overwriting_sources_or_sidecars() {
    test_app("fusion_roundtrip", |app, folder| {
        let ctx = Context::default();
        let existing = folder.join("Z_base_Fusion.dng");
        let sidecar = folder.join("Z_base_Fusion_2.rawr.json");
        fs::write(&existing, b"first").unwrap();
        fs::write(&sidecar, b"preserve").unwrap();
        let mut session = setup(app, folder, &ctx);
        let original = fs::read(&session.paths[0]).unwrap();
        let output = folder.join("Z_base_Fusion_3.dng");
        assert_eq!(session.output.as_ref(), Some(&output));
        assert!(!output.exists());
        session.send(Command::Detail([0., 1.]));
        assert!(settle(&mut session).is_none());
        assert_eq!(
            session.detail.as_ref().unwrap().after.resolution_vec2(),
            egui::vec2(128., 128.)
        );
        session.send(Command::Save);
        let saved = settle(&mut session).unwrap_or_else(|| panic!("{:?}", session.error));
        assert_eq!(output, saved.path);
        assert!(saved.index_error.is_none(), "{:?}", saved.index_error);
        let decoded = rawr_decode::DecodeChain::new()
            .decode_path(&output)
            .unwrap();
        assert_eq!((decoded.width, decoded.height), (160, 128));
        assert!(matches!(
            decoded.pixels,
            rawr_decode::DecodedPixels::LinearRec2020F16 { .. }
        ));
        assert_eq!(fs::read(&existing).unwrap(), b"first");
        assert_eq!(fs::read(&sidecar).unwrap(), b"preserve");
        for path in &session.paths {
            assert_eq!(fs::read(path).unwrap(), original);
        }
    });
}

#[test]
fn stale_input_or_selection_discards_fusion_and_never_commits() {
    test_app("fusion_stale", |app, folder| {
        let ctx = Context::default();
        let mut session = setup(app, folder, &ctx);
        let output = session.output.clone().unwrap();
        fs::write(&session.paths[1], b"changed").unwrap();
        session.send(Command::Save);
        assert!(settle(&mut session).is_none());
        assert!(session.error.is_some());
        assert!(!output.exists());
        let again = setup(app, folder, &ctx);
        let cancelled = again.job.as_ref().unwrap().cancel.clone();
        app.smart_fusion.session = Some(again);
        app.selected_paths.clear();
        app.show_smart_fusion(&ctx);
        assert!(!app.smart_fusion.is_open() && cancelled.load(Ordering::Acquire));
        assert!(!output.exists());
    });
}
