use super::*;

fn noise(x: f32, y: f32) -> f32 {
    let a = (x as u32).wrapping_mul(12345671) ^ (y as u32).wrapping_mul(6232151);
    let b = (a ^ (a >> 16)).wrapping_mul(0x7feb352d);
    let v = (b ^ (b >> 15)).wrapping_mul(0x846ca68b);
    (v ^ (v >> 16)) as f32 / u32::MAX as f32 - 0.5
}

fn options(amount: f32, direction: Option<f32>) -> Settings {
    Settings {
        deep: DeepStretch {
            enabled: true,
            walking_noise: amount,
            walking_angle: direction,
            structure: 0.,
            smoothing: 0.,
            chroma: 0.,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bands(angle: f32, scale: u32) -> LinearFrame {
    let (dy, dx) = angle.to_radians().sin_cos();
    scene(320 * scale, 256 * scale, |x, y| {
        let v = (y * dx - x * dy) / scale as f32;
        let streak = (v * 0.68).cos() * 0.00009 + (v * 0.52).sin() * 0.00005;
        let mut rgb = [0.009 + 0.00012 * noise(x, y) + streak; 3];
        if (x - 140.).abs() < 3. && (y - 127.).abs() < 3. {
            rgb = [0.45, 0.27, 0.15];
        }
        rgb
    })
}

fn variation(f: &LinearFrame) -> f32 {
    let mut total = 0.;
    let mut square = 0.;
    let mut count = 0.;
    for y in 20..f.height - 20 {
        for x in 20..f.width - 20 {
            let v = f.rgb[(y * f.width + x) as usize][1] as f64;
            if v < 0.08 {
                total += v;
                square += v * v;
                count += 1.;
            }
        }
    }
    ((square - total * total / count) / count).sqrt() as f32
}

#[test]
fn detects_multiple_directions_and_removes_stripes_without_dimming_stars() {
    let cancel = AtomicBool::new(false);
    for angle in [0., -20., 37., 90.] {
        let p = Prepared::new(bands(angle, 1), 0.5, &cancel).unwrap();
        let base = p.render(options(0., None), &cancel).unwrap();
        assert_eq!(p.detected_walking_angle(), None);
        let clean = p.render(options(1., None), &cancel).unwrap();
        let found = p.detected_walking_angle().expect("direction");
        let delta = (found - angle).abs();
        assert!(
            delta.min(180. - delta) <= 6.,
            "expected {angle}, found {found}"
        );
        let ratio = variation(&clean) / variation(&base);
        assert!(ratio < 0.83, "angle {angle}: {ratio}");
        assert_eq!(base.get(140, 127), clean.get(140, 127));
        let manual = p.render(options(1., Some(found)), &cancel).unwrap();
        assert_eq!(manual.rgb, clean.rgb);
        assert_eq!(
            base.rgb,
            p.render(options(0., Some(found)), &cancel).unwrap().rgb
        );
    }
}

#[test]
fn automatic_mode_skips_flat_sky_random_noise_and_isolated_structures() {
    let cancel = AtomicBool::new(false);
    for frame in [
        scene(320, 256, |_, _| [0.01; 3]),
        scene(480, 390, |x, y| [0.01 + 0.0002 * noise(x, y); 3]),
        scene(340, 300, |x, y| {
            [0.01 + 0.0001 * noise(x, y) + 0.002 * spot(x, y, 142., 160., 28.); 3]
        }),
        scene(4, 36, |x, y| [0.01 + 0.0002 * noise(x, y); 3]),
    ] {
        let p = Prepared::new(frame, 0.5, &cancel).unwrap();
        let base = p.render(options(0., None), &cancel).unwrap();
        let clean = p.render(options(1., None), &cancel).unwrap();
        assert_eq!(p.detected_walking_angle(), None);
        assert_eq!(base.rgb, clean.rgb);
    }
}

#[test]
fn sky_denoise_preserves_painted_detail_and_retains_background_level() {
    let stop = AtomicBool::new(false);
    let (w, h) = (400, 288);
    let frame = scene(w, h, |x, y| {
        let grain = noise(x, y) * 0.00016;
        let spiral = spot(x, y, 110., 130., 23.) * 0.00032;
        let star = spot(x, y, 298., 200., 1.4) * 0.035;
        [0.012 + grain + spiral + star; 3]
    });
    let mut p = Prepared::new(frame, 0.5, &stop).unwrap();
    let mut mask = vec![0; (w * h) as usize];
    for row in mask.chunks_exact_mut(w as usize) {
        row[180..240].fill(255);
    }
    p.set_sky_protection(mask.clone()).unwrap();
    assert_eq!(
        p.set_sky_protection(vec![255; 2]),
        Err(EditError::InvalidMask)
    );
    assert_eq!(p.sky_protection(), mask);
    let mut s = options(0., None);
    for smoothing in [0., 0.6] {
        s.deep.smoothing = smoothing;
        s.deep.sky_denoise = 0.;
        let base = p.render(s, &stop).unwrap();
        s.deep.sky_denoise = 0.9;
        let clean = p.render(s, &stop).unwrap();
        let mut sums = [0_f64; 2];
        let mut diff = [0_f64; 2];
        for y in 1..h {
            for x in 180..240 {
                assert_eq!(base.get(x, y), clean.get(x, y));
            }
            for x in 330..w {
                for (i, frame) in [&base, &clean].into_iter().enumerate() {
                    let value = frame.get(x, y)[0].sqrt();
                    sums[i] += f64::from(value);
                    diff[i] += f64::from((value - frame.get(x, y - 1)[0].sqrt()).abs());
                }
            }
        }
        assert!(diff[1] < diff[0] * 0.5, "{diff:?}");
        assert!((sums[1] / sums[0] - 1.).abs() < 0.02, "{sums:?}");
        assert_eq!(base.get(298, 200), clean.get(298, 200));
        assert_eq!(base.get(110, 130), clean.get(110, 130));
    }
}

#[test]
fn invalid_options_refitting_and_cancellation_are_safe() {
    let cancel = AtomicBool::new(false);
    let mut p = Prepared::new(bands(-32., 1), 0.5, &cancel).unwrap();
    for invalid in [
        options(0., Some(f32::NAN)),
        options(-0.2, None),
        options(1., Some(-91.)),
        options(1.1, None),
    ] {
        assert_eq!(
            p.render(invalid, &cancel).unwrap_err(),
            EditError::InvalidSettings
        );
    }
    p.render(options(1., None), &cancel).unwrap();
    assert!(p.detected_walking_angle().is_some());
    p.resample(0.5, &[], &[], &cancel).unwrap();
    assert_eq!(p.detected_walking_angle(), None);
    cancel.store(true, Ordering::Relaxed);
    assert_eq!(
        p.render(options(1., None), &cancel).unwrap_err(),
        EditError::Cancelled
    );
    assert_eq!(p.detected_walking_angle(), None);
}
