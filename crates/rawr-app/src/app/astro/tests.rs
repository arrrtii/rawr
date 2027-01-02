use super::super::tests::test_app;
use super::*;
use recipe::{Boundary, Mode};
use std::{fs, time::Instant};

mod integration;
mod page;
mod processing;
mod specialists;

const W: u32 = 352;
const H: u32 = 240;

fn lights(dir: &Path) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for frame in 0..3 {
        let path = dir.join(format!("sky{frame}.fits"));
        let mut pixels = vec![[0.009; 3]; (W * H) as usize];
        let mut seed = 1383u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216.
        };
        for _ in 0..45 {
            let x = (rnd() * 290.) as usize + 20 + frame * 3;
            let y = (rnd() * 114.) as usize + 15;
            let flux = 0.15 + 0.38 * rnd();
            for yy in y - 8..y + 9 {
                for xx in x - 8..x + 9 {
                    let d = xx.abs_diff(x).pow(2) + yy.abs_diff(y).pow(2);
                    let pixel = &mut pixels[yy * W as usize + xx];
                    *pixel = [pixel[0] + flux * (-(d as f32) / 3.).exp(); 3];
                }
            }
        }
        pixels[(W * 166) as usize..].fill([0.03 + frame as f32 * 0.02, 0.02, 0.03]);
        if frame == 2 {
            pixels[147 * W as usize + 70] = [0.9, 0.8, 0.7];
        }
        let mut file = fs::File::create(&path).unwrap();
        rawr_decode::write_fits_linear(&mut file, W, H, &pixels, &AtomicBool::new(false)).unwrap();
        paths.push(path);
    }
    paths
}

fn wait(s: &mut Session, ctx: &Context) -> Option<Saved> {
    let until = Instant::now() + Duration::from_secs(60);
    loop {
        let saved = s.poll();
        s.pump(ctx);
        if saved.is_some() || s.error.is_some() || s.saving.is_none() && !s.solving && s.current() {
            return saved;
        }
        assert!(Instant::now() < until, "Astro job timed out");
        std::thread::sleep(Duration::from_millis(8));
    }
}

fn save(s: &mut Session, ctx: &Context, output: Output) -> PathBuf {
    s.save(output);
    assert_eq!(s.saving, Some(output));
    let saved = wait(s, ctx).unwrap_or_else(|| panic!("{:?}", s.error));
    assert!(saved.warning.is_none(), "{:?}", saved.warning);
    saved.path
}

fn panel(s: &mut Session, ctx: &Context) {
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1280., 800.),
        )),
        ..Default::default()
    };
    ctx.run_ui(input, |ui| {
        s.panel(ui);
    })
    .textures_delta
    .clear();
}

#[test]
fn astro_nightscape_alignment_editable_masks_exports_and_setup_round_trip() {
    test_app("astro_burst", |app, folder| {
        let ctx = Context::default();
        let paths = lights(folder);
        let original = fs::read(&paths[0]).unwrap();
        app.selected = Some(paths[0].clone());
        app.selected_paths = paths.iter().cloned().collect();
        app.open_astro(&ctx);
        let mut s = app.astro.session.take().unwrap();
        panel(&mut s, &ctx);
        s.recipe.stack.boundary = Boundary::Manual;
        s.recipe.stack.horizon = 0.68;
        s.start(app, &ctx, None);
        wait(&mut s, &ctx);
        assert!(s.current(), "{:?}", s.error);
        assert_eq!(s.preview.as_ref().unwrap().used, 3);
        panel(&mut s, &ctx);
        s.inspect_tab = true;
        s.view = View::Source;
        s.detail = Some([0.75, 0.25]);
        wait(&mut s, &ctx);
        assert_eq!(
            s.preview
                .as_ref()
                .unwrap()
                .detail
                .as_ref()
                .unwrap()
                .resolution_vec2(),
            egui::vec2(240., 240.)
        );
        s.recipe.ground_ev = 0.25;
        s.pump(&ctx);
        assert!(s.current(), "a sky edit must reuse the original crop");
        s.recipe.ground_ev = 0.;
        panel(&mut s, &ctx);
        let click = Stroke {
            tool: Tool::Stars,
            source: 0,
            radius: 0.03,
            erase: false,
            points: vec![[0.5, 0.2]],
        };
        s.recipe.stack.push(click).unwrap();
        s.recipe.settings.stars_ev = 1.;
        s.recipe.settings.sensitivity = 0.63;
        s.view = View::Mask(0);
        wait(&mut s, &ctx);
        assert!(s.current(), "{:?}", s.error);
        s.history(false);
        assert!(s.recipe.stack.strokes.is_empty());
        s.history(true);
        s.view = View::Result;
        // A superseded response should never be displayed as current.
        s.pump(&ctx);
        s.recipe.sky_ev = 0.8;
        s.pump(&ctx);
        s.recipe.sky_ev = 0.5;
        wait(&mut s, &ctx);
        assert!(s.current());
        let project = save(&mut s, &ctx, Output::Setup);
        let mut swapped = paths.clone();
        swapped.reverse();
        let (recipe, loaded) = files::load_setup(&project, &swapped).unwrap();
        assert_eq!(recipe, s.recipe);
        assert_eq!(loaded, paths);
        let existing = folder.join("sky0_Astro.fits");
        fs::write(&existing, b"previous").unwrap();
        let fits = save(&mut s, &ctx, Output::Fits);
        assert_ne!(fits, existing);
        let (w, h, pixels) =
            rawr_decode::decode_fits_linear(&fits, &AtomicBool::new(false)).unwrap();
        assert_eq!((w, h), (W, H));
        assert_eq!(pixels.last().unwrap(), &[0.03, 0.02, 0.03]);
        assert!(pixels[0][0] > 0.01);
        assert_eq!(fs::read(existing).unwrap(), b"previous");
        let dng = save(&mut s, &ctx, Output::Dng);
        let image = rawr_decode::DecodeChain::new().decode_path(&dng).unwrap();
        assert_eq!((image.width, image.height), (W, H));
        assert_eq!(fs::read(&paths[0]).unwrap(), original);
        let cancel = s.job.as_ref().unwrap().flag();
        app.astro.session = Some(s);
        app.scope_session_id = app.scope_session_id.wrapping_add(1);
        app.poll_astro();
        assert!(!cancel.load(Ordering::Acquire));
        assert_eq!(app.astro.session.as_ref().unwrap().paths, paths);
        app.astro = Default::default();
        assert!(cancel.load(Ordering::Acquire));
    });
}

#[test]
fn sky_protection_replays_paint_erase_undo_and_setup_without_changing_components() {
    test_app("astro_protection", |app, root| {
        let ctx = Context::default();
        let paths = lights(root);
        let mut s = Session::new(app, vec![paths[0].clone()]);
        s.recipe.stack.mode = Mode::Deep;
        s.recipe.settings.deep.enabled = true;
        s.recipe.settings.deep.sky_denoise = 0.82;
        s.start(app, &ctx, None);
        wait(&mut s, &ctx);
        let before = save(&mut s, &ctx, Output::Master);
        let draw = Stroke {
            tool: Tool::Protect,
            source: 0,
            radius: 0.08,
            erase: false,
            points: vec![[0.25, 0.5], [0.75, 0.5]],
        };
        assert_eq!(draw.tool.channel(), None);
        s.recipe.stack.push(draw.clone()).unwrap();
        s.tool = Tool::Protect;
        s.view = View::Protection;
        wait(&mut s, &ctx);
        assert!(s.current(), "{:?}", s.error);
        panel(&mut s, &ctx);
        let mask = |s: &Session| {
            s.recipe
                .stack
                .sky_protection([W as usize, H as usize], &AtomicBool::new(false))
                .unwrap()
        };
        let center = ((H / 2) * W + W / 2) as usize;
        assert_eq!(mask(&s)[center], 255);
        s.recipe
            .stack
            .push(Stroke {
                points: vec![[0.5, 0.5]],
                erase: true,
                ..draw
            })
            .unwrap();
        wait(&mut s, &ctx);
        assert_eq!(mask(&s)[center], 0);
        assert_eq!(mask(&s)[center + 60], 255);
        s.history(false);
        wait(&mut s, &ctx);
        assert_eq!(mask(&s)[center], 255);
        s.history(false);
        wait(&mut s, &ctx);
        assert!(mask(&s).is_empty());
        s.history(true);
        s.tool = Tool::Look;
        s.view = View::Result;
        wait(&mut s, &ctx);
        let setup = save(&mut s, &ctx, Output::Setup);
        let (recipe, _) = files::load_setup(&setup, &paths[..1]).unwrap();
        assert_eq!(recipe, s.recipe);
        let after = save(&mut s, &ctx, Output::Master);
        assert_eq!(fs::read(before).unwrap(), fs::read(after).unwrap());
    });
}

#[test]
fn deep_sky_rejection_patch_restore_trails_and_changed_source() {
    test_app("astro_streak", |app, folder| {
        let paths = lights(folder);
        let ctx = Context::default();
        let mut s = Session::new(app, paths.clone());
        s.recipe.stack.mode = Mode::Deep;
        s.recipe.stack.align = false;
        s.start(app, &ctx, None);
        wait(&mut s, &ctx);
        assert!(s.current(), "{:?}", s.error);
        let first = save(&mut s, &ctx, Output::Fits);
        let at = 147 * W as usize + 70;
        let read = |path: &Path| {
            rawr_decode::decode_fits_linear(path, &AtomicBool::new(false))
                .unwrap()
                .2[at][0]
        };
        assert!(read(&first) < 0.02);
        s.recipe
            .stack
            .push(Stroke {
                tool: Tool::Patch,
                source: 2,
                radius: 0.05,
                erase: false,
                points: vec![[70.5 / W as f32, 147.5 / H as f32]],
            })
            .unwrap();
        wait(&mut s, &ctx);
        assert!(read(&save(&mut s, &ctx, Output::Fits)) > 0.85);
        s.history(false);
        s.recipe.stack.mode = Mode::Trails;
        s.recipe.stack.boundary = Boundary::All;
        s.recipe.stack.trails.fade = 0.4;
        s.recipe.stack.trails.gap = 0.8;
        s.recipe.stack.first = 1;
        wait(&mut s, &ctx);
        assert!(s.current(), "{:?}", s.error);
        assert_eq!(s.preview.as_ref().unwrap().used, 2);
        panel(&mut s, &ctx);
        let _ = save(&mut s, &ctx, Output::Fits);
        fs::write(&paths[1], b"modified").unwrap();
        s.save(Output::Dng);
        assert!(wait(&mut s, &ctx).is_none());
        assert!(s.error.is_some());
        assert!(!folder.join("sky0_Astro.dng").exists());
    });
}

#[test]
fn deep_sky_calibration_survives_reordered_setup_and_native_export() {
    test_app("astro_masters", |app, folder| {
        let ctx = Context::default();
        let mut s = Session::new(app, vec![]);
        let stop = AtomicBool::new(false);
        // The dark already includes the bias. A half-bright left side in
        // both the flat and the sky should disappear after correction.
        for (role, left, right) in [
            (Role::Light, 0.12, 0.22),
            (Role::Dark, 0.02, 0.02),
            (Role::Bias, 0.01, 0.01),
            (Role::Flat, 0.31, 0.61),
        ] {
            let path = folder.join(format!("{role:?}.fits"));
            let mut pixels = vec![[right; 3]; (W * H) as usize];
            for row in pixels.as_chunks_mut::<{ W as usize }>().0 {
                row[..W as usize / 2].fill([left; 3]);
            }
            let mut file = fs::File::create(&path).unwrap();
            rawr_decode::write_fits_linear(&mut file, W, H, &pixels, &stop).unwrap();
            s.add(vec![path], role);
        }
        s.recipe.stack.mode = Mode::Deep;
        s.start(app, &ctx, None);
        wait(&mut s, &ctx);
        assert!(s.current(), "{:?}", s.error);
        let recipe = s.recipe.clone();
        let setup = save(&mut s, &ctx, Output::Setup);
        let mut paths = s.paths.clone();
        paths.reverse();
        s = Session::new(app, paths);
        s.start(app, &ctx, Some(setup));
        wait(&mut s, &ctx);
        assert!(s.current(), "{:?}", s.error);
        assert_eq!(s.recipe, recipe);
        let fits = save(&mut s, &ctx, Output::Fits);
        let (_, _, pixels) = rawr_decode::decode_fits_linear(&fits, &stop).unwrap();
        assert!(pixels.iter().flatten().all(|v| (*v - 0.15).abs() < 1e-5));
    });
}

#[test]
fn setup_fails_closed_for_invalid_indices_paths_and_dimensions() {
    test_app("astro_setup", |app, folder| {
        let paths = lights(folder);
        let mut r = Recipe::new(3, 0);
        r.stack.enabled.pop();
        assert!(r.validate(3).is_err());
        r.stack.enabled.push(true);
        r.settings.pollution = f32::NAN;
        assert!(r.validate(3).is_err());
        let bad = folder.join("bad.rawrastro");
        let doc = serde_json::json!({"version":1,"recipe":Recipe::new(3,0),"files":[["../sky0.fits",4],["a",0],["b",0]]});
        fs::write(&bad, doc.to_string()).unwrap();
        assert!(files::load_setup(&bad, &paths).is_err());
        let mut s = Session::new(app, paths);
        s.recipe.roles.fill(Role::Dark);
        s.start(app, &Context::default(), None);
        assert!(s.error.is_some() && s.job.is_none());
    });
}
