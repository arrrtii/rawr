use super::*;
const W: u32 = 352;
const H: u32 = 256;
static NOT_CANCELLED: AtomicBool = AtomicBool::new(false);
const STOP: &AtomicBool = &NOT_CANCELLED;

fn random(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    (*seed >> 8) as f32 / 16777216.
}

fn sky(w: u32, h: u32, seed: u32) -> LinearFrame {
    let mut image = LinearFrame::zeros(w, h);
    let mut rng = seed;
    for (i, p) in image.rgb.iter_mut().enumerate() {
        let x = (i % (w as usize)) as f32 / w as f32;
        let noise = (random(&mut rng) + random(&mut rng) + random(&mut rng) - 1.5) * 0.004;
        *p = [0.009 + x * 0.006 + noise; 3];
    }
    image
}

fn spot(image: &mut LinearFrame, x: f32, y: f32, sx: f32, sy: f32, peak: f32) {
    let w = image.width as i32;
    let h = image.height as i32;
    for row in (y as i32 - 14).max(0)..(y as i32 + 15).min(h) {
        for col in (x as i32 - 14).max(0)..(x as i32 + 15).min(w) {
            let squared = ((col as f32 - x) / sx).powi(2) + ((row as f32 - y) / sy).powi(2);
            let z = peak * (-0.5 * squared).exp();
            let p = &mut image.rgb[(row * w + col) as usize];
            *p = p.map(|v| v + z);
        }
    }
}

fn field(seed: u32, sx: f32, sy: f32) -> LinearFrame {
    let mut image = sky(W, H, seed);
    let mut rng = seed;
    for _ in 0..55 {
        let x = random(&mut rng) * (W as f32 - 36.) + 18.;
        let y = random(&mut rng) * (H as f32 - 36.) + 18.;
        let peak = 0.1 + random(&mut rng) * 0.5;
        spot(&mut image, x, y, sx, sy, peak);
    }
    image
}

#[test]
fn subpixel_centroids_tilted_sky_and_tile_boundary() {
    let mut image = sky(W, H, 123);
    for &(x, y) in &[(159.72, 160.37), (78.28, 50.07), (318.69, 73.45)] {
        spot(&mut image, x, y, 1.3, 1.3, 0.55);
    }
    image.rgb[47 * W as usize + 74] = [4.; 3];
    let report = inspect(&image, STOP).unwrap();
    assert_eq!(report.stars.len(), 3, "{report:?}");
    assert!(
        report
            .stars
            .iter()
            .any(|s| (s.x - 159.72).abs() < 0.08 && (s.y - 160.37).abs() < 0.08)
    );
    assert!((report.fwhm - 3.06).abs() < 0.3);
    assert!((report.background - 0.012).abs() < 0.004);
    assert!(report.noise > 0.0008 && report.noise < 0.003);
    assert!(report.streaks.is_empty());
}

#[test]
fn quality_ranks_sharp_stars_over_broad_or_trailed_profiles_and_cloudy_sky() {
    let sharp = inspect(&field(794, 1.1, 1.1), STOP).unwrap();
    let broad = inspect(&field(794, 2.4, 2.4), STOP).unwrap();
    let trailed = inspect(&field(794, 2.8, 1.0), STOP).unwrap();
    let mut haze = field(794, 1.1, 1.1);
    for p in &mut haze.rgb {
        *p = p.map(|v| v * 0.35 + 0.15);
    }
    let hazy = inspect(&haze, STOP).unwrap();
    assert!(sharp.stars.len() > 40);
    assert!(sharp.streaks.is_empty() && broad.streaks.is_empty());
    assert!(
        sharp.quality > broad.quality
            && sharp.quality > trailed.quality
            && sharp.quality > hazy.quality
    );
    assert!(broad.fwhm > sharp.fwhm * 1.6 && trailed.elongation > 2.);
    assert!(hazy.background > sharp.background);
}

#[test]
fn detects_narrow_diagonal_and_vertical_streaks_without_inventing_them_in_noise() {
    let mut image = field(342, 1.1, 1.1);
    for x in 20..300 {
        let y = (0.37 * x as f32 + 32.).round() as usize;
        image.rgb[y * W as usize + x] = [0.4; 3];
    }
    for y in 35..206 {
        if y % 50 < 3 {
            continue;
        }
        image.rgb[y * W as usize + 243] = [0.5; 3];
    }
    let report = inspect(&image, STOP).unwrap();
    assert!(
        report
            .streaks
            .iter()
            .any(|s| (s.end[0] - s.start[0]).abs() > 220.
                && (s.start[1] - 0.37 * s.start[0] - 32.).abs() < 1.),
        "{:?}",
        report.streaks
    );
    assert!(
        report
            .streaks
            .iter()
            .any(|s| (s.end[1] - s.start[1]).abs() > 140. && (s.start[0] - 243.).abs() < 1.),
        "{:?}",
        report.streaks
    );
    for image in [LinearFrame::zeros(W, H), sky(W, H, 1)] {
        let report = inspect(&image, STOP).unwrap();
        assert!(report.stars.is_empty() && report.streaks.is_empty());
        assert_eq!(report.quality, 0.);
        assert!(register(&report, &report, STOP).is_err());
    }
}

#[test]
fn registration_recovers_rotation_scale_and_shift_despite_outliers_and_dropped_stars() {
    let base = field(281, 1.1, 1.1);
    let mut donor = sky(W, H, 999);
    let angle = 0.64f32;
    let (a, b) = (angle.cos() * 1.025, angle.sin() * 1.025);
    let (dx, dy) = (123.74, -80.67);
    let mut rng = 281;
    for i in 0..55 {
        let x = random(&mut rng) * (W as f32 - 36.) + 18.;
        let y = random(&mut rng) * (H as f32 - 36.) + 18.;
        let peak = 0.1 + random(&mut rng) * 0.5;
        if i % 7 != 0 {
            spot(
                &mut donor,
                a * x - b * y + dx,
                b * x + a * y + dy,
                1.05,
                1.05,
                peak * 0.76,
            );
        }
    }
    for _ in 0..7 {
        let x = random(&mut rng) * W as f32;
        let y = random(&mut rng) * H as f32;
        spot(&mut donor, x, y, 1.2, 1.2, 0.5);
    }
    let left = inspect(&base, STOP).unwrap();
    let right = inspect(&donor, STOP).unwrap();
    let model = register(&left, &right, STOP).unwrap();
    assert!(model.matches > 25 && model.rms < 0.45, "{model:?}");
    for (x, y) in [(0., 0.), (301., 230.)] {
        let [u, v] = model.map(x, y);
        assert!(
            (u - (a * x - b * y + dx)).abs() < 0.23 && (v - (b * x + a * y + dy)).abs() < 0.23,
            "{model:?}"
        );
    }
}

#[test]
fn rejects_unrelated_or_invalid_fields_and_cancels() {
    let field_a = inspect(&field(10, 1., 1.), STOP).unwrap();
    let field_b = inspect(&field(100, 1., 1.), STOP).unwrap();
    assert!(register(&field_a, &field_b, STOP).is_err());
    let mut malformed = field_a.clone();
    malformed.stars[1].x = f32::NAN;
    assert!(register(&malformed, &field_a, STOP).is_err());
    let mut invalid = LinearFrame::zeros(32, 32);
    invalid.rgb[15] = [f32::INFINITY; 3];
    assert!(inspect(&invalid, STOP).is_err());
    invalid.rgb.pop();
    assert!(inspect(&invalid, STOP).is_err());
    for (w, h) in [(1, 1), (3, 2), (4, 160), (161, 161)] {
        assert!(
            inspect(&LinearFrame::zeros(w, h), STOP)
                .unwrap()
                .stars
                .is_empty()
        );
    }
    let stop = AtomicBool::new(true);
    assert!(inspect(&field(9, 1., 1.), &stop).is_err());
    assert!(register(&field_a, &field_a, &stop).is_err());
}

#[test]
fn rejects_symmetric_and_dense_chance_matches() {
    let mut image = sky(W, H, 92);
    for (x, y) in [(50., 50.), (180., 50.), (50., 180.), (180., 180.)] {
        spot(&mut image, x, y, 1., 1., 0.4);
    }
    let report = inspect(&image, STOP).unwrap();
    assert_eq!(report.stars.len(), 4);
    assert!(register(&report, &report, STOP).is_err());
    let dense = |mut seed: u32| {
        let mut r = report.clone();
        r.stars = (0..MAX_STARS)
            .map(|_| Star {
                x: random(&mut seed) * W as f32,
                y: random(&mut seed) * H as f32,
                ..report.stars[0]
            })
            .collect();
        r
    };
    assert!(register(&dense(64), &dense(1838), STOP).is_err());
}

#[test]
#[ignore = "measure source detection and registration on a synthetic 24 MP exposure"]
fn measure_full_sensor() {
    let expose = |seed, angle: f32, dx, dy| {
        let mut image = sky(6000, 4000, seed);
        let mut rng = 1u32;
        let (b, a) = angle.sin_cos();
        for _ in 0..900 {
            let (x, y, z) = (
                random(&mut rng) * 6000.,
                random(&mut rng) * 4000.,
                random(&mut rng),
            );
            spot(
                &mut image,
                a * x - b * y + dx,
                b * x + a * y + dy,
                1.4,
                1.4,
                z * 0.8 + 0.05,
            );
        }
        let start = std::time::Instant::now();
        let report = inspect(&image, STOP).unwrap();
        eprintln!(
            "Detected {} stars in {:?}",
            report.stars.len(),
            start.elapsed()
        );
        report
    };
    let report = expose(537, 0., 0., 0.);
    let shifted = expose(892, 0.038, 80.8, -123.3);
    let start = std::time::Instant::now();
    let model = register(&report, &shifted, STOP).unwrap();
    eprintln!("Registered {model:?} in {:?}", start.elapsed());
    assert!(model.matches > 750 && model.rms < 0.25);
    assert!((model.dx - 80.8).abs() < 0.08 && (model.dy + 123.3).abs() < 0.08);
}
