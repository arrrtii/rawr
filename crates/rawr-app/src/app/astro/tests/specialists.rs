use super::*;
use rawr_decode::{FitsOutput, write_fits_image};

const WIDTH: usize = 148;
const HEIGHT: usize = 104;

fn series(folder: &Path, solved: bool) -> Vec<PathBuf> {
    (0..3)
        .map(|i| {
            let path = folder.join(format!("frame-{i}.fits"));
            let dx = if solved { 20 * i } else { 0 };
            let mut pixels = vec![[0.01; 3]; WIDTH * HEIGHT];
            // Static stars, a variable target and a moving compact source.
            for (x, y, k) in [
                (56, 28, 0.12 + i as f32 * 0.06),
                (104, 31, 0.24),
                (68 + 8 * i, 78, 0.4),
            ] {
                for u in x - 8..=x + 8 {
                    for v in y - 8..=y + 8 {
                        let d = (u as f32 - x as f32).powi(2) + (v as f32 - y as f32).powi(2);
                        pixels[v * WIDTH + u - dx] = [0.01 + k * (-d / 4.).exp(); 3];
                    }
                }
            }
            let info = FitsOutput {
                tan: solved.then_some([74. - dx as f64, 52., 127.8, 44., -0.002, 0., 0., 0.002]),
                ..Default::default()
            };
            let mut file = fs::File::create(&path).unwrap();
            write_fits_image(
                &mut file,
                WIDTH as u32,
                HEIGHT as u32,
                &pixels,
                &info,
                &AtomicBool::new(false),
            )
            .unwrap();
            path
        })
        .collect()
}

fn point(x: usize, y: usize) -> [f32; 2] {
    [
        (x as f32 + 0.5) / WIDTH as f32,
        (y as f32 + 0.5) / HEIGHT as f32,
    ]
}

#[test]
fn comet_interpolation_keeps_nucleus_sharp_and_cli_replays_the_setup() {
    test_app("astro_comet", |app, folder| {
        let ctx = Context::default();
        let paths = series(folder, false);
        let mut s = Session::new(app, paths.clone());
        s.recipe.stack.mode = Mode::Deep;
        s.recipe.stack.reference = 0;
        s.recipe.stack.comet = Some(recipe::Track {
            frames: [0, 2],
            points: [point(68, 78), point(84, 78)],
        });
        s.start(app, &ctx, None);
        wait(&mut s, &ctx);
        assert!(s.current(), "{:?}", s.error);
        let master = save(&mut s, &ctx, Output::Master);
        let (_, _, pixels) =
            rawr_decode::decode_fits_linear(&master, &AtomicBool::new(false)).unwrap();
        assert!((pixels[78 * WIDTH + 68][0] - 0.41).abs() < 2e-6);
        let setup = save(&mut s, &ctx, Output::Setup);
        let args = vec![
            "master".into(),
            setup.into_os_string(),
            paths[2].clone().into_os_string(),
            paths[1].clone().into_os_string(),
            paths[0].clone().into_os_string(),
        ];
        assert!(run_batch(args[..4].iter().cloned()).is_err());
        let next = PathBuf::from(run_batch(args.into_iter()).unwrap());
        assert_ne!(master, next);
        assert_eq!(fs::read(master).unwrap(), fs::read(next).unwrap());
    });
}

#[test]
fn differential_photometry_uses_linear_light_fluxes_and_does_not_index_csv() {
    test_app("astro_csv", |app, folder| {
        let ctx = Context::default();
        let mut s = Session::new(app, series(folder, false));
        s.recipe.stack.mode = Mode::Deep;
        s.recipe.stack.align = false;
        s.recipe.photometry.target = Some(point(56, 28));
        s.recipe.photometry.comparison = Some(point(104, 31));
        s.recipe.settings.stretch = 1.;
        s.start(app, &ctx, None);
        wait(&mut s, &ctx);
        let table = save(&mut s, &ctx, Output::Photometry);
        let csv = fs::read_to_string(&table).unwrap();
        let rows: Vec<_> = csv
            .lines()
            .skip(1)
            .map(|r| r.split(',').collect::<Vec<_>>())
            .collect();
        assert_eq!(rows.len(), 3);
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row[7], "ok");
            let delta = row[4].parse::<f64>().unwrap();
            assert!((delta + 2.5 * (0.5 + i as f64 * 0.25).log10()).abs() < 1e-4);
        }
        s.recipe.photometry.saturation = 0.1;
        wait(&mut s, &ctx);
        s.save(Output::Photometry);
        wait(&mut s, &ctx);
        assert!(s.error.is_some());
        assert_eq!(fs::read_to_string(table).unwrap(), csv);
    });
}

#[test]
fn overlapping_solved_panels_make_a_larger_fits_with_new_coordinates() {
    test_app("astro_mosaic", |app, folder| {
        let ctx = Context::default();
        let mut s = Session::new(app, series(folder, true));
        s.recipe.stack.mode = Mode::Deep;
        s.recipe.stack.align = false;
        s.start(app, &ctx, None);
        wait(&mut s, &ctx);
        assert!(s.review.as_ref().unwrap().tan.iter().all(|v| *v));
        let path = save(&mut s, &ctx, Output::Mosaic);
        let stop = AtomicBool::new(false);
        let reader = rawr_decode::FitsReader::open(&path, &stop).unwrap();
        let tan = reader.observation().tan().unwrap();
        let (w, h, pixels) = reader.decode(&stop).unwrap();
        assert!(w as usize >= WIDTH + 39 && h as usize >= HEIGHT);
        // The mosaic can move its tangent point. Verify the actual celestial
        // location and integrated flux rather than assuming a pure CRPIX shift.
        use rawr_merge::astro::catalog::TanWcs;
        let panel = TanWcs::new(
            WIDTH as u32,
            HEIGHT as u32,
            [74., 52.],
            [127.8, 44.],
            [[-0.002, 0.], [0., 0.002]],
        )
        .unwrap();
        let sky = panel.pixel_to_sky(104., 31.).unwrap();
        let output = TanWcs::new(
            w,
            h,
            [tan[0], tan[1]],
            [tan[2], tan[3]],
            [[tan[4], tan[5]], [tan[6], tan[7]]],
        )
        .unwrap();
        let [x, y] = output.sky_to_pixel(sky.ra_deg, sky.dec_deg).unwrap();
        let (mut sum, mut sx, mut sy) = (0., 0., 0.);
        for (i, p) in pixels.iter().enumerate() {
            let dx = (i % w as usize) as f64 - x;
            let dy = (i / w as usize) as f64 - y;
            if dx.hypot(dy) < 7. {
                let flux = f64::from(p[0]) - 0.01;
                sum += flux;
                sx += flux * dx;
                sy += flux * dy;
            }
        }
        assert!(
            sx.hypot(sy) / sum < 0.08,
            "centroid offset {}, {}",
            sx / sum,
            sy / sum
        );
        assert!(
            (sum - 0.24 * 4. * std::f64::consts::PI).abs() < 0.03,
            "flux {sum}"
        );
    });
}
