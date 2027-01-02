use super::*;
mod deep;
mod walking;
use std::time::Instant;

fn scene(width: u32, height: u32, sample: impl Fn(f32, f32) -> [f32; 3]) -> LinearFrame {
    let mut frame = LinearFrame::zeros(width, height);
    for (i, p) in frame.rgb.iter_mut().enumerate() {
        *p = sample((i % width as usize) as f32, (i / width as usize) as f32);
    }
    frame
}

fn spot(x: f32, y: f32, cx: f32, cy: f32, sigma: f32) -> f32 {
    (-0.5 * ((x - cx).powi(2) + (y - cy).powi(2)) / sigma.powi(2)).exp()
}

fn sky(x: f32, y: f32) -> [f32; 3] {
    [
        0.02 + 0.0007 * x,
        0.012 + 0.0003 * x + 0.00005 * y,
        0.01 + 0.00012 * y,
    ]
}

fn target(x: f32, y: f32) -> [f32; 3] {
    let diffuse = 0.008 * spot(x, y, 104., 68., 15.);
    let star = 1.8 * spot(x, y, 32., 64., 1.4);
    let background = sky(x, y);
    std::array::from_fn(|c| {
        background[c] + [1., 0.35, 0.04][c] * diffuse + [0.6, 0.8, 1.][c] * star
    })
}

fn close(got: [f32; 3], expected: [f32; 3], tolerance: f32) {
    for c in 0..3 {
        assert!(
            (got[c] - expected[c]).abs() < tolerance,
            "{got:?} expected {expected:?}"
        );
    }
}

fn partition(p: &Prepared) {
    let [s, n, b] = p.masks();
    assert!(
        s.iter()
            .zip(n)
            .zip(b)
            .all(|((&s, &n), &b)| u32::from(s) + u32::from(n) + u32::from(b) == 255)
    );
}

#[test]
fn tilted_sky_is_removed_beneath_stars_and_faint_colored_nebula() {
    let stop = AtomicBool::new(false);
    let frame = scene(160, 128, target);
    let p = Prepared::new(frame.clone(), 0.5, &stop).unwrap();
    let neutral = p.render(Settings::default(), &stop).unwrap();
    assert_eq!(frame.rgb, neutral.rgb);
    assert_eq!(p.original().rgb, frame.rgb);
    let correction = Settings {
        pollution: 1.,
        ..Default::default()
    };
    let adjusted = p.render(correction, &stop).unwrap();
    for (x, y) in [
        (0, 0),
        (159, 0),
        (20, 19),
        (159, 127),
        (32, 64),
        (104, 68),
        (125, 70),
    ] {
        let signal = target(x as f32, y as f32);
        let gradient = sky(x as f32, y as f32);
        let expected = std::array::from_fn(|c| signal[c] - gradient[c] + sky(0., 0.)[c]);
        close(adjusted.get(x, y), expected, 0.00007);
    }
    assert!(adjusted.get(32, 64)[2] > 1.7);
}

#[test]
fn curved_horizon_glow_is_removed_without_subtracting_a_diffuse_band() {
    let stop = AtomicBool::new(false);
    let band = |y: f32| 0.008 * spot(0., y, 0., 64., 4.);
    let frame = scene(192, 128, |x, y| {
        let glow = 0.0002 * y + 0.12 * (y / 127.).powi(2) + 0.00012 * x;
        std::array::from_fn(|c| 0.03 + [0.95, 0.6, 0.15][c] * glow + band(y))
    });
    let p = Prepared::new(frame, 0.5, &stop).unwrap();
    let corrected = p
        .render(
            Settings {
                pollution: 1.,
                ..Default::default()
            },
            &stop,
        )
        .unwrap();
    for (x, y) in [(0, 0), (175, 10), (50, 64), (153, 80), (180, 126)] {
        close(corrected.get(x, y), [0.03 + band(y as f32); 3], 0.0001);
    }
}

#[test]
fn landscape_fit_ignores_bright_foreground_and_uses_the_darkest_visible_sky() {
    let stop = AtomicBool::new(false);
    let frame = scene(150, 120, |x, y| {
        if y >= 32. {
            [1.4 * spot(x, y, 70., 96., 1.) + 0.8; 3]
        } else {
            [0.105 - y * 0.0015; 3]
        }
    });
    let mut horizon = vec![0; frame.rgb.len()];
    horizon[..32 * 150].fill(255);
    let p = Prepared::with_sky(frame.clone(), 0.5, &horizon, &stop).unwrap();
    let [stars, nebula, _] = p.masks();
    assert_eq!(stars[96 * 150 + 70], 0);
    assert_eq!(nebula[96 * 150 + 70], 0);
    let flat = p
        .render(
            Settings {
                pollution: 1.,
                ..Default::default()
            },
            &stop,
        )
        .unwrap();
    for (x, y) in [(0, 0), (149, 31), (94, 10)] {
        close(flat.get(x, y), [0.105 - 31. * 0.0015; 3], 0.00001);
    }
    assert_eq!(
        Prepared::with_sky(frame, 0.5, &horizon[1..], &stop).unwrap_err(),
        EditError::InvalidMask
    );
    partition(&p);
}

#[test]
fn separate_exposures_conserve_the_underlying_sky_and_cross_row_bands() {
    let stop = AtomicBool::new(false);
    let p = Prepared::new(scene(160, 128, target), 0.5, &stop).unwrap();
    let [stars, nebula, background] = p.masks();
    assert!(stars[64 * 160 + 32] > 245);
    assert!(stars[63 * 160 + 32] > 240 && stars[65 * 160 + 32] > 240);
    assert!(nebula[68 * 160 + 104] > 245);
    assert!(background[20 * 160 + 15] > 245);
    partition(&p);
    let star = p
        .render(
            Settings {
                stars_ev: -4.,
                ..Default::default()
            },
            &stop,
        )
        .unwrap();
    close(star.get(104, 68), target(104., 68.), 1e-6);
    let expected = std::array::from_fn(|c| sky(32., 64.)[c] + [0.6, 0.8, 1.][c] * 1.8 / 16.);
    close(star.get(32, 64), expected, 0.001);
    let cloud = p
        .render(
            Settings {
                nebula_ev: 1.,
                ..Default::default()
            },
            &stop,
        )
        .unwrap();
    let expected = std::array::from_fn(|c| 2. * target(104., 68.)[c] - sky(104., 68.)[c]);
    close(cloud.get(104, 68), expected, 0.00004);
    close(cloud.get(32, 64), target(32., 64.), 0.001);
    let darker = p
        .render(
            Settings {
                background_ev: -1.,
                ..Default::default()
            },
            &stop,
        )
        .unwrap();
    close(darker.get(15, 20), sky(15., 20.).map(|v| v * 0.5), 0.00005);
    close(
        darker.get(32, 64),
        std::array::from_fn(|c| target(32., 64.)[c] - 0.5 * sky(32., 64.)[c]),
        0.001,
    );
    let all = p
        .render(
            Settings {
                background_ev: 1.,
                stars_ev: 1.,
                nebula_ev: 1.,
                ..Default::default()
            },
            &stop,
        )
        .unwrap();
    assert_eq!(all.get(104, 68), target(104., 68.).map(|v| v * 2.));
}

#[test]
fn sensitivity_changes_the_faint_detection_limit_and_preserves_noisy_sky() {
    let stop = AtomicBool::new(false);
    let mut seed = 17u32;
    let mut frame = scene(200, 100, |_, _| [0.008; 3]);
    for px in &mut frame.rgb {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        *px = [px[0] + ((seed >> 8) as f32 / 16_777_216. - 0.5) * 0.002; 3];
    }
    frame.rgb[50 * 200 + 100] = [0.0105; 3];
    let sparse = Prepared::new(frame.clone(), 0., &stop).unwrap();
    let dense = Prepared::new(frame, 1., &stop).unwrap();
    let index = 50 * 200 + 100;
    assert_eq!(sparse.masks()[0][index], 0);
    assert!(dense.masks()[0][index] > 125);
    assert!(sparse.masks()[2].iter().filter(|&&m| m > 200).count() > 19_500);
    partition(&dense);
}

#[test]
fn manual_masks_redistribute_weights_without_dimming_untouched_signal() {
    let stop = AtomicBool::new(false);
    let mut p = Prepared::new(scene(160, 128, target), 0.5, &stop).unwrap();
    let original = p.masks[0].clone();
    let i = 64 * 160 + 32;
    let mut stroke = vec![0; original.len()];
    stroke[i] = 128;
    p.paint_mask(1, &stroke, false).unwrap();
    assert_eq!(p.masks()[1][i], 128);
    assert!(p.masks()[0][i].abs_diff(127) <= 1);
    assert_eq!(p.masks()[0][i - 1], original[i - 1]);
    partition(&p);
    stroke[i] = 255;
    p.paint_mask(0, &stroke, false).unwrap();
    p.paint_mask(0, &stroke, true).unwrap();
    assert_eq!(p.masks()[2][i], 255);
    p.paint_mask(2, &stroke, true).unwrap();
    assert_eq!(p.masks()[1][i], 255);
    let edit = p
        .render(
            Settings {
                nebula_ev: 1.,
                ..Default::default()
            },
            &stop,
        )
        .unwrap();
    assert!(edit.get(32, 64)[2] > 3.5);
    assert_eq!(p.paint_mask(3, &stroke, false), Err(EditError::InvalidMask));
    assert_eq!(p.paint_mask(0, &[], false), Err(EditError::InvalidMask));
    partition(&p);
}

#[test]
fn redetect_retains_stack_allocation_and_preserves_painted_masks_on_failure() {
    let stop = AtomicBool::new(false);
    let mut p = Prepared::new(scene(160, 128, target), 0.5, &stop).unwrap();
    let original = p.original().rgb.as_ptr();
    let size = p.original().rgb.len();
    p.paint_mask(1, &vec![255; size], false).unwrap();
    stop.store(true, Ordering::Relaxed);
    assert_eq!(p.redetect(0.9, &[], &stop), Err(EditError::Cancelled));
    stop.store(false, Ordering::Relaxed);
    assert_eq!(p.redetect(0.9, &[0], &stop), Err(EditError::InvalidMask));
    assert!(p.masks()[1].iter().all(|&m| m == 255));
    assert_eq!(p.sensitivity, 0.5);
    p.redetect(0.9, &[], &stop).unwrap();
    assert_eq!(p.original().rgb.as_ptr(), original);
    assert_eq!(p.sensitivity, 0.9);
    assert!(p.masks()[0][64 * 160 + 32] > 240);
    partition(&p);
}

#[test]
fn asinh_preserves_chromaticity_dark_zero_and_hdr_headroom() {
    let stop = AtomicBool::new(false);
    let frame = scene(4, 1, |x, _| match x as u32 {
        0 => [0.; 3],
        1 => [0.002, 0.001, 0.004],
        2 => [1.; 3],
        _ => [5.; 3],
    });
    let p = Prepared::new(frame, 0.5, &stop).unwrap();
    let stretch = p
        .render(
            Settings {
                stretch: 0.9,
                ..Default::default()
            },
            &stop,
        )
        .unwrap();
    close(stretch.get(0, 0), [0.; 3], 1e-7);
    let [r, g, b] = stretch.get(1, 0);
    assert!(r > 0.1);
    assert!((r / g - 2.).abs() < 1e-5 && (b / g - 4.).abs() < 1e-5);
    close(stretch.get(2, 0), [1.; 3], 1e-6);
    assert!(stretch.get(3, 0)[0] > 1.);
}

#[test]
fn cancellation_bad_data_and_stale_sensitivity_fail_closed() {
    let stop = AtomicBool::new(true);
    let frame = scene(12, 10, |_, _| [0.03; 3]);
    assert_eq!(
        Prepared::new(frame.clone(), 0.5, &stop).unwrap_err(),
        EditError::Cancelled
    );
    stop.store(false, Ordering::Relaxed);
    let p = Prepared::new(frame.clone(), 0.5, &stop).unwrap();
    let near_neutral = p
        .render(
            Settings {
                stretch: f32::from_bits(1),
                ..Default::default()
            },
            &stop,
        )
        .unwrap();
    assert_eq!(near_neutral.rgb, frame.rgb);
    let mut broken = frame.clone();
    broken.width = u32::MAX;
    assert!(matches!(
        Prepared::new(broken, 0.5, &stop),
        Err(EditError::Dimensions(..))
    ));
    let mut broken = frame.clone();
    broken.rgb[0][0] = f32::NAN;
    assert_eq!(
        Prepared::new(broken, 0.5, &stop).unwrap_err(),
        EditError::InvalidPixel
    );
    assert_eq!(
        Prepared::new(frame, f32::NAN, &stop).unwrap_err(),
        EditError::InvalidSettings
    );
    assert_eq!(
        p.render(
            Settings {
                stretch: f32::INFINITY,
                ..Default::default()
            },
            &stop
        )
        .unwrap_err(),
        EditError::InvalidSettings
    );
    assert_eq!(
        p.render(
            Settings {
                sensitivity: 1.,
                ..Default::default()
            },
            &stop
        )
        .unwrap_err(),
        EditError::StaleMasks
    );
    stop.store(true, Ordering::Relaxed);
    assert_eq!(
        p.render(Settings::default(), &stop).unwrap_err(),
        EditError::Cancelled
    );
}

#[test]
#[ignore = "Release-mode Astro preview timings"]
fn measure_astro_edit() {
    let stop = AtomicBool::new(false);
    let frame = scene(1024, 684, |x, y| target(x * 0.16, y * 0.16));
    let now = Instant::now();
    let p = Prepared::new(frame, 0.5, &stop).unwrap();
    eprintln!("1024 x 684 preparation {:?}", now.elapsed());
    let mut durations = Vec::new();
    for i in 0..110 {
        let now = Instant::now();
        let image = p
            .render(
                Settings {
                    nebula_ev: 0.25,
                    stars_ev: -0.25,
                    background_ev: 0.1,
                    pollution: 0.7,
                    stretch: i as f32 / 110.,
                    ..Default::default()
                },
                &stop,
            )
            .unwrap();
        std::hint::black_box(&image);
        if i >= 10 {
            durations.push(now.elapsed());
        }
    }
    durations.sort();
    eprintln!(
        "100 Astro previews, median {:?}, p95 {:?}",
        durations[50], durations[94]
    );
}

fn downsample_2x(frame: &LinearFrame, coverage: &[u8]) -> (LinearFrame, Vec<u8>) {
    let nw = frame.width / 2;
    let nh = frame.height / 2;
    let mut out = LinearFrame::zeros(nw, nh);
    let mut cov = if coverage.is_empty() {
        Vec::new()
    } else {
        vec![0u8; (nw * nh) as usize]
    };
    let w = frame.width as usize;
    for y in 0..nh as usize {
        for x in 0..nw as usize {
            let mut sum = [0.0f32; 3];
            let mut csum = 0u32;
            for dy in 0..2 {
                for dx in 0..2 {
                    let idx = (2 * y + dy) * w + (2 * x + dx);
                    for c in 0..3 {
                        sum[c] += frame.rgb[idx][c];
                    }
                    if !coverage.is_empty() {
                        csum += u32::from(coverage[idx]);
                    }
                }
            }
            let dst = y * nw as usize + x;
            out.rgb[dst] = sum.map(|v| v * 0.25);
            if !cov.is_empty() {
                cov[dst] = ((csum + 2) / 4) as u8;
            }
        }
    }
    (out, cov)
}

#[test]
fn samples_below_three_use_automatic_model_and_validate_bounds() {
    let stop = AtomicBool::new(false);
    let frame = scene(160, 128, target);
    let auto = Prepared::with_sky(frame.clone(), 0.5, &[], &stop).unwrap();
    let auto_grad = auto.gradient_preview(&stop).unwrap();
    let auto_render = auto
        .render(
            Settings {
                pollution: 1.0,
                ..Default::default()
            },
            &stop,
        )
        .unwrap();

    for pts in [
        &[][..],
        &[[0.15, 0.2]][..],
        &[[0.15, 0.2], [0.85, 0.8]][..],
        &[[0.2, 0.2], [0.2, 0.2], [0.8, 0.8]][..],
    ] {
        let p = Prepared::with_samples(frame.clone(), 0.5, &[], pts, &stop).unwrap();
        assert_eq!(p.gradient_preview(&stop).unwrap().rgb, auto_grad.rgb);
        assert_eq!(p.masks()[0], auto.masks()[0]);
        assert_eq!(p.masks()[1], auto.masks()[1]);
        assert_eq!(
            p.render(
                Settings {
                    pollution: 1.0,
                    ..Default::default()
                },
                &stop,
            )
            .unwrap()
            .rgb,
            auto_render.rgb
        );
    }

    for bad in [
        &[[-0.01, 0.5]][..],
        &[[0.5, 1.01]][..],
        &[[f32::NAN, 0.5]][..],
        &[[0.5, f32::INFINITY]][..],
        &[[0.1, 0.1], [0.9, 0.1], [0.5, -0.1]][..],
    ] {
        assert_eq!(
            Prepared::with_samples(frame.clone(), 0.5, &[], bad, &stop).unwrap_err(),
            EditError::InvalidSamples
        );
    }
    let too_many = vec![[0.5, 0.5]; 1025];
    assert_eq!(
        Prepared::with_samples(frame, 0.5, &[], &too_many, &stop).unwrap_err(),
        EditError::InvalidSamples
    );
}

#[test]
fn sampled_plane_removes_tilted_gradient_despite_stars_nebula_and_foreground_mask() {
    let stop = AtomicBool::new(false);
    let (w, h) = (160u32, 128u32);
    let sky_fn = |u: f32, v: f32| {
        [
            0.02 + 0.08 * u + 0.03 * v,
            0.015 + 0.04 * u + 0.02 * v,
            0.012 + 0.01 * u + 0.05 * v,
        ]
    };
    let frame = scene(w, h, |x, y| {
        if y >= 96. {
            return [0.95, 0.7, 0.5];
        }
        let u = (x + 0.5) / w as f32;
        let v = (y + 0.5) / h as f32;
        let bg = sky_fn(u, v);
        // Bright star centered directly on the first user sample point (0.2, 0.2).
        let star = 1.6 * spot(x, y, 0.2 * w as f32 - 0.5, 0.2 * h as f32 - 0.5, 1.3);
        // Large diffuse nebula covering the center so automatic sampling sees heavy signal.
        let neb = 0.04 * spot(x, y, 80., 48., 14.);
        std::array::from_fn(|c| bg[c] + [0.7, 0.85, 1.0][c] * star + [1.0, 0.25, 0.1][c] * neb)
    });
    let mut coverage = vec![0u8; (w * h) as usize];
    coverage[..96 * w as usize].fill(255);

    // Includes: a point dead-center on a bright star, a point near the masked horizon edge,
    // a point completely inside the masked foreground (must be excluded), and clean sky points.
    let points = [
        [0.20, 0.20], // centered on bright star
        [0.85, 0.15], // clean top-right sky
        [0.15, 0.73], // right next to horizon mask at v = 0.75
        [0.85, 0.70], // near bottom-right sky
        [0.50, 0.90], // fully inside masked foreground -> ignored
    ];
    let p = Prepared::with_samples(frame, 0.5, &coverage, &points, &stop).unwrap();
    let grad = p.gradient_preview(&stop).unwrap();
    for (x, y) in [(10, 10), (140, 12), (80, 48), (20, 88), (145, 90)] {
        let u = (x as f32 + 0.5) / w as f32;
        let v = (y as f32 + 0.5) / h as f32;
        close(grad.get(x, y), sky_fn(u, v), 0.0012);
    }

    let flat = p
        .render(
            Settings {
                pollution: 1.0,
                ..Default::default()
            },
            &stop,
        )
        .unwrap();
    let min_sky = sky_fn(0.5 / w as f32, 0.5 / h as f32);
    for (x, y) in [(10, 10), (140, 12), (20, 88), (145, 90)] {
        close(flat.get(x, y), min_sky, 0.0015);
    }
    // Star and nebula flux remain intact above the flattened sky.
    assert!(flat.get((0.2 * w as f32) as u32, (0.2 * h as f32) as u32)[2] > 1.4);
    assert!(flat.get(80, 48)[0] > min_sky[0] + 0.035);
    partition(&p);
}

#[test]
fn sampled_gradient_is_downsizing_invariant() {
    let stop = AtomicBool::new(false);
    let (w, h) = (320u32, 256u32);
    let sky_fn = |u: f32, v: f32| {
        [
            0.025 + 0.06 * u + 0.09 * v * v,
            0.018 + 0.03 * u + 0.05 * v + 0.04 * u * v,
            0.014 + 0.02 * u * u + 0.06 * v,
        ]
    };
    let hi_frame = scene(w, h, |x, y| {
        if y >= 224. {
            return [0.8, 0.8, 0.8];
        }
        let u = (x + 0.5) / w as f32;
        let v = (y + 0.5) / h as f32;
        let bg = sky_fn(u, v);
        let star = 1.4 * spot(x, y, 0.15 * w as f32, 0.15 * h as f32, 1.8);
        std::array::from_fn(|c| bg[c] + star)
    });
    let mut hi_cov = vec![0u8; (w * h) as usize];
    hi_cov[..224 * w as usize].fill(255);

    let (mid_frame, mid_cov) = downsample_2x(&hi_frame, &hi_cov);
    let (lo_frame, lo_cov) = downsample_2x(&mid_frame, &mid_cov);

    let points = [
        [0.12, 0.12],
        [0.50, 0.12],
        [0.88, 0.12],
        [0.12, 0.45],
        [0.50, 0.45],
        [0.88, 0.45],
        [0.12, 0.80],
        [0.50, 0.80],
        [0.88, 0.80],
    ];
    let p_hi = Prepared::with_samples(hi_frame, 0.5, &hi_cov, &points, &stop).unwrap();
    let p_mid = Prepared::with_samples(mid_frame, 0.5, &mid_cov, &points, &stop).unwrap();
    let p_lo = Prepared::with_samples(lo_frame, 0.5, &lo_cov, &points, &stop).unwrap();

    let g_hi = p_hi.gradient_preview(&stop).unwrap();
    let g_mid = p_mid.gradient_preview(&stop).unwrap();
    let g_lo = p_lo.gradient_preview(&stop).unwrap();

    for (u, v) in [
        (0.15, 0.15),
        (0.5, 0.4),
        (0.85, 0.25),
        (0.3, 0.75),
        (0.8, 0.8),
    ] {
        let hi_px = g_hi.get((u * 320.0) as u32, (v * 256.0) as u32);
        let mid_px = g_mid.get((u * 160.0) as u32, (v * 128.0) as u32);
        let lo_px = g_lo.get((u * 80.0) as u32, (v * 64.0) as u32);
        close(hi_px, mid_px, 0.0015);
        close(hi_px, lo_px, 0.0025);
        close(hi_px, sky_fn(u, v), 0.0015);
    }
}

#[test]
fn sampled_curvature_fits_2d_and_horizon_gradients_and_rejects_outlier_sample() {
    let stop = AtomicBool::new(false);
    let (w, h) = (192u32, 128u32);

    // 1) 2x3 grid (6 points) on a curved horizon glow: rank-2 curvature (v^2 + u*v)
    //    must fit even though u has only 2 distinct columns.
    let horizon_sky = |u: f32, v: f32| {
        [
            0.02 + 0.015 * u + 0.12 * v * v,
            0.015 + 0.01 * u + 0.07 * v * v,
            0.012 + 0.02 * v * v,
        ]
    };
    let h_frame = scene(w, h, |x, y| {
        horizon_sky((x + 0.5) / w as f32, (y + 0.5) / h as f32)
    });
    let grid_2x3 = [
        [0.15, 0.10],
        [0.85, 0.10],
        [0.15, 0.50],
        [0.85, 0.50],
        [0.15, 0.90],
        [0.85, 0.90],
    ];
    let p_h = Prepared::with_samples(h_frame, 0.5, &[], &grid_2x3, &stop).unwrap();
    let g_h = p_h.gradient_preview(&stop).unwrap();
    for (x, y) in [(10, 5), (96, 64), (180, 120), (40, 100)] {
        close(
            g_h.get(x, y),
            horizon_sky((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32),
            0.0008,
        );
    }

    // 2) 3x3 grid (9 points) on a 2D radial bowl with 1 contaminated nebula sample point.
    let bowl_sky = |u: f32, v: f32| {
        let du = u - 0.5;
        let dv = v - 0.5;
        let r2 = du * du + dv * dv;
        [0.02 + 0.16 * r2, 0.016 + 0.10 * r2, 0.014 + 0.08 * r2]
    };
    let b_frame = scene(w, h, |x, y| {
        let u = (x + 0.5) / w as f32;
        let v = (y + 0.5) / h as f32;
        let bg = bowl_sky(u, v);
        // Large bright nebula centered right on sample (0.85, 0.50) so its entire aperture is elevated.
        let neb = 0.09 * spot(x, y, 0.85 * w as f32, 0.50 * h as f32, 10.0);
        std::array::from_fn(|c| bg[c] + [1.0, 0.4, 0.2][c] * neb)
    });
    let grid_3x3 = [
        [0.15, 0.15],
        [0.50, 0.15],
        [0.85, 0.15],
        [0.15, 0.50],
        [0.50, 0.50],
        [0.85, 0.50], // contaminated by large nebula
        [0.15, 0.85],
        [0.50, 0.85],
        [0.85, 0.85],
    ];
    let p_b = Prepared::with_samples(b_frame, 0.5, &[], &grid_3x3, &stop).unwrap();
    let g_b = p_b.gradient_preview(&stop).unwrap();
    for (x, y) in [(10, 10), (96, 64), (180, 15), (20, 118), (180, 118)] {
        close(
            g_b.get(x, y),
            bowl_sky((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32),
            0.002,
        );
    }
    // Interior minimum (center of the radial bowl) is preserved when pollution = 1.
    let flat_b = p_b
        .render(
            Settings {
                pollution: 1.0,
                ..Default::default()
            },
            &stop,
        )
        .unwrap();
    close(flat_b.get(96, 64), [0.02, 0.016, 0.014], 0.002);
    close(flat_b.get(10, 10), [0.02, 0.016, 0.014], 0.002);

    // 3) 6 points on a flat plane + 1 large outlier stays planar and rejects the outlier.
    let flat_sky = |u: f32, v: f32| [0.02 + 0.05 * u, 0.015 + 0.03 * v, 0.01 + 0.02 * u];
    let f_frame = scene(w, h, |x, y| {
        let u = (x + 0.5) / w as f32;
        let v = (y + 0.5) / h as f32;
        let bg = flat_sky(u, v);
        let neb = 0.12 * spot(x, y, 0.85 * w as f32, 0.50 * h as f32, 10.0);
        std::array::from_fn(|c| bg[c] + neb)
    });
    let six_pts = [
        [0.15, 0.15],
        [0.85, 0.15],
        [0.15, 0.50],
        [0.85, 0.50], // outlier
        [0.15, 0.85],
        [0.85, 0.85],
    ];
    let p_f = Prepared::with_samples(f_frame, 0.5, &[], &six_pts, &stop).unwrap();
    let g_f = p_f.gradient_preview(&stop).unwrap();
    for (x, y) in [(10, 10), (96, 64), (160, 64), (180, 120)] {
        close(
            g_f.get(x, y),
            flat_sky((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32),
            0.001,
        );
    }
}

#[test]
fn degenerate_sample_layouts_fall_back_gracefully() {
    let stop = AtomicBool::new(false);
    let frame = scene(160, 128, target);
    let auto = Prepared::with_sky(frame.clone(), 0.5, &[], &stop).unwrap();
    let auto_grad = auto.gradient_preview(&stop).unwrap();

    // Collinear horizontal and diagonal lines fall back to the automatic model.
    for collinear in [
        &[[0.1, 0.5], [0.5, 0.5], [0.9, 0.5]][..],
        &[[0.1, 0.1], [0.4, 0.4], [0.7, 0.7], [0.9, 0.9]][..],
    ] {
        let p = Prepared::with_samples(frame.clone(), 0.5, &[], collinear, &stop).unwrap();
        assert_eq!(p.gradient_preview(&stop).unwrap().rgb, auto_grad.rgb);
    }

    // All points inside masked foreground (<3 usable) fall back to automatic sky.
    let mut cov = vec![0u8; frame.rgb.len()];
    cov[..64 * 160].fill(255);
    let auto_masked = Prepared::with_sky(frame.clone(), 0.5, &cov, &stop).unwrap();
    let masked_pts = [[0.2, 0.8], [0.5, 0.9], [0.8, 0.85]];
    let p_masked = Prepared::with_samples(frame, 0.5, &cov, &masked_pts, &stop).unwrap();
    assert_eq!(
        p_masked.gradient_preview(&stop).unwrap().rgb,
        auto_masked.gradient_preview(&stop).unwrap().rgb
    );

    // Tightly clustered points on a curved sky must not explode at corners (stays planar).
    let curved = scene(160, 128, |x, y| {
        let u = (x + 0.5) / 160.0;
        let v = (y + 0.5) / 128.0;
        [0.02 + 0.08 * (u * u + v * v); 3]
    });
    let cluster = [
        [0.45, 0.45],
        [0.50, 0.45],
        [0.55, 0.45],
        [0.45, 0.50],
        [0.50, 0.50],
        [0.55, 0.50],
        [0.45, 0.55],
        [0.50, 0.55],
        [0.55, 0.55],
    ];
    let p_cluster = Prepared::with_samples(curved, 0.5, &[], &cluster, &stop).unwrap();
    let g_cluster = p_cluster.gradient_preview(&stop).unwrap();
    assert!(
        g_cluster
            .rgb
            .iter()
            .all(|px| px.iter().all(|&v| v.is_finite() && (0.0..0.3).contains(&v)))
    );
}

#[test]
fn resample_updates_model_and_masks_in_place_and_preserves_state_on_error() {
    let stop = AtomicBool::new(false);
    let frame = scene(160, 128, target);
    let mut p = Prepared::new(frame, 0.5, &stop).unwrap();
    let ptr = p.original().rgb.as_ptr();
    let size = p.original().rgb.len();
    let initial_grad = p.gradient_preview(&stop).unwrap();

    p.paint_mask(1, &vec![255; size], false).unwrap();

    // Cancelled resample preserves previous fit, sensitivity, and painted masks.
    stop.store(true, Ordering::Relaxed);
    let pts = [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9]];
    assert_eq!(p.resample(0.8, &[], &pts, &stop), Err(EditError::Cancelled));
    stop.store(false, Ordering::Relaxed);
    assert_eq!(
        p.resample(0.8, &[], &[[-0.2, 0.5]], &stop),
        Err(EditError::InvalidSamples)
    );
    assert_eq!(
        p.resample(0.8, &[0], &pts, &stop),
        Err(EditError::InvalidMask)
    );
    assert_eq!(
        p.resample(1.5, &[], &pts, &stop),
        Err(EditError::InvalidSettings)
    );
    assert!(p.masks()[1].iter().all(|&m| m == 255));
    assert_eq!(p.gradient_preview(&stop).unwrap().rgb, initial_grad.rgb);

    // Valid resample updates sky and regenerates masks without reallocating frame.
    p.resample(0.85, &[], &pts, &stop).unwrap();
    assert_eq!(p.original().rgb.as_ptr(), ptr);
    assert!(p.masks()[0][64 * 160 + 32] > 240);
    partition(&p);
    let rendered = p
        .render(
            Settings {
                sensitivity: 0.85,
                pollution: 1.0,
                ..Default::default()
            },
            &stop,
        )
        .unwrap();
    close(rendered.get(20, 19), sky(0., 0.), 0.0005);

    // gradient_preview honors cancellation.
    stop.store(true, Ordering::Relaxed);
    assert_eq!(p.gradient_preview(&stop).unwrap_err(), EditError::Cancelled);
    stop.store(false, Ordering::Relaxed);

    // Invalid pixel inside a sample aperture fails closed with InvalidPixel.
    let mut bad = p.original().clone();
    bad.rgb[13 * 160 + 16][1] = f32::NAN;
    assert_eq!(
        Prepared::with_samples(bad, 0.5, &[], &pts, &stop).unwrap_err(),
        EditError::InvalidPixel
    );
}
