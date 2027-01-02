use super::*;
use rawr_merge::astro::catalog::TanWcs;
use std::fmt::Write as _;

fn image(path: &Path) -> (u32, u32, Vec<[f32; 3]>) {
    rawr_decode::decode_fits_linear(path, &AtomicBool::new(false)).unwrap()
}

fn card(path: &Path, key: &str) -> f64 {
    let bytes = fs::read(path).unwrap();
    let line = bytes
        .as_chunks::<80>()
        .0
        .iter()
        .find(|line| line.starts_with(key.as_bytes()))
        .unwrap();
    std::str::from_utf8(&line[10..])
        .unwrap()
        .trim()
        .parse()
        .unwrap()
}

#[test]
fn seeded_solve_exports_valid_reference_and_drizzle_coordinates() {
    test_app("astro_wcs", |app, folder| {
        let ctx = Context::default();
        let mut s = Session::new(app, lights(folder));
        s.recipe.stack.mode = Mode::Deep;
        s.recipe.stack.distortion = true;
        s.recipe.stack.normalize = true;
        s.recipe.stack.weighted = true;
        s.recipe.stack.robust = true;
        s.start(app, &ctx, None);
        wait(&mut s, &ctx);
        assert!(s.current(), "{:?}", s.error);
        assert_eq!(s.preview.as_ref().unwrap().used, 3);
        s.ra = 347.0;
        s.dec = 12.0;
        s.scale = 2.;
        let scale = s.scale / 3600.;
        let center = [(W as f64 + 1.) * 0.5, (H as f64 + 1.) * 0.5];
        let tan = TanWcs::new(W, H, center, [s.ra, s.dec], [[-scale, 0.], [0., scale]]).unwrap();
        let mut text = String::from(
            "source_id,ra,dec,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag,name\n",
        );
        let report = s.review.as_ref().unwrap().reports[s.recipe.stack.reference]
            .as_ref()
            .unwrap();
        for (i, p) in report.stars.iter().enumerate() {
            let sky = tan.pixel_to_sky(p.x.into(), p.y.into()).unwrap();
            let mag = 12. - 2.5 * f64::from(p.flux).log10();
            writeln!(
                text,
                "{},{},{},{},{},{},Star {}",
                i + 1000,
                sky.ra_deg,
                sky.dec_deg,
                mag,
                mag + 0.41,
                mag - 0.41,
                i + 1
            )
            .unwrap();
        }
        let path = folder.join("gaia.csv");
        fs::write(&path, text).unwrap();
        s.solve(path);
        wait(&mut s, &ctx);
        let solution = s
            .recipe
            .solution
            .as_ref()
            .unwrap_or_else(|| panic!("{:?}", s.error));
        assert!(solution.matches >= 10 && solution.rms < 0.2 && !solution.labels.is_empty());
        assert!(solution.gains.is_some());
        let master = save(&mut s, &ctx, Output::Master);
        let x = card(&master, "CRPIX1");
        let cd = card(&master, "CD1_1");
        assert!((cd.abs() - scale).abs() < 1e-6);
        let setup = save(&mut s, &ctx, Output::Setup);
        let inputs = s.paths.clone();
        s = Session::new(app, inputs);
        s.start(app, &ctx, Some(setup));
        wait(&mut s, &ctx);
        assert!(s.recipe.solution.is_some(), "{:?}", s.error);
        let reopened = save(&mut s, &ctx, Output::Master);
        assert!((card(&reopened, "CD1_1") - cd).abs() < 1e-12);
        s.recipe.stack.drizzle = true;
        wait(&mut s, &ctx);
        let doubled = save(&mut s, &ctx, Output::Master);
        let (w, h, pixels) = image(&doubled);
        assert_eq!((w, h), (W * 2, H * 2));
        assert!(pixels.iter().flatten().all(|v| v.is_finite()));
        assert!((card(&doubled, "CRPIX1") - 2. * x + 0.5).abs() < 1e-9);
        assert!((card(&doubled, "CD1_1") - cd / 2.).abs() < 1e-12);
        s.recipe.stack.reference = (s.recipe.stack.reference + 1) % 3;
        wait(&mut s, &ctx);
        assert!(s.recipe.solution.is_none());
    });
}

#[test]
fn mono_masters_support_hoo_sho_and_luminance_without_relabeling_as_linear() {
    test_app("astro_narrow", |app, folder| {
        let ctx = Context::default();
        let paths = ["SII", "Ha", "OIII", "L"]
            .into_iter()
            .enumerate()
            .map(|(i, f)| {
                let path = folder.join(format!("{f}.fits"));
                integration::mono(&path, (i + 1) as f32 * 0.1, "2026-07-14T20:00:00", f);
                path
            })
            .collect();
        let mut s = Session::new(app, paths);
        s.recipe.stack.mode = Mode::Deep;
        s.recipe.stack.align = false;
        s.recipe.stack.channels = Some(recipe::Channels {
            sources: [0, 1, 2],
            weights: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            luminance: None,
            amount: 1.,
        });
        s.start(app, &ctx, None);
        wait(&mut s, &ctx);
        assert!(s.current(), "{:?}", s.error);
        let sho = save(&mut s, &ctx, Output::Fits);
        assert_eq!(image(&sho).2[0], [0.1, 0.2, 0.3]);
        assert_eq!(card(&sho, "NCOMBINE"), 3.);
        s.recipe.stack.channels.as_mut().unwrap().sources = [1, 2, 2];
        wait(&mut s, &ctx);
        let hoo = save(&mut s, &ctx, Output::Fits);
        assert_eq!(image(&hoo).2[0], [0.2, 0.3, 0.3]);
        assert_eq!(card(&hoo, "NCOMBINE"), 2.);
        s.recipe.stack.channels.as_mut().unwrap().luminance = Some(3);
        wait(&mut s, &ctx);
        let p = image(&save(&mut s, &ctx, Output::Fits)).2[0];
        let y = rawr_color::REC2020_TO_XYZ_D65.mul_vec(p)[1];
        assert!((y - 0.4).abs() < 1e-6);
        s.save(Output::Master);
        wait(&mut s, &ctx);
        assert!(s.error.is_some());
    });
}

#[test]
fn star_layers_recompose_after_edits_and_leave_the_linear_master_untouched() {
    test_app("astro_stars", |app, folder| {
        let ctx = Context::default();
        let mut s = Session::new(app, lights(folder));
        s.recipe.stack.mode = Mode::Deep;
        s.start(app, &ctx, None);
        wait(&mut s, &ctx);
        let before = save(&mut s, &ctx, Output::Master);
        s.recipe.restoration.iterations = 2;
        s.recipe.restoration.denoise = 0.25;
        s.recipe.samples = vec![[0.03, 0.04], [0.95, 0.04], [0.06, 0.56], [0.95, 0.56]];
        s.recipe.settings.pollution = 0.5;
        s.recipe.settings.stretch = 0.1;
        s.recipe.sky_ev = 0.2;
        wait(&mut s, &ctx);
        let full = image(&save(&mut s, &ctx, Output::Fits)).2;
        let clean = image(&save(&mut s, &ctx, Output::Starless)).2;
        let residual = image(&save(&mut s, &ctx, Output::Stars)).2;
        assert!(residual.iter().any(|p| p[0] > 0.05));
        for ((whole, sky), stars) in full
            .iter()
            .flatten()
            .zip(clean.iter().flatten())
            .zip(residual.iter().flatten())
        {
            assert!((whole - sky - stars).abs() < 2e-6);
        }
        s.recipe.star_mix = 0.;
        wait(&mut s, &ctx);
        assert_eq!(image(&save(&mut s, &ctx, Output::Fits)).2, clean);
        let after = save(&mut s, &ctx, Output::Master);
        assert_eq!(fs::read(before).unwrap(), fs::read(after).unwrap());
    });
}
