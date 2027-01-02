use super::*;
use crate::astro::catalog::SkyCoord;

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 + 0.5) / ((1u64 << 24) as f32)
    }

    fn signed_noise(&mut self) -> f32 {
        let u1 = self.next_f32().max(1.0e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

#[derive(Clone, Copy)]
struct SkyStar {
    sky: SkyCoord,
    peak: f32,
    color: [f32; 3],
    sigma_arcsec: f64,
}

fn make_wcs(
    width: u32,
    height: u32,
    ra_deg: f64,
    dec_deg: f64,
    scale_arcsec: f64,
    rotation_deg: f64,
    mirrored: bool,
) -> TanWcs {
    let s = scale_arcsec / 3600.0;
    let (sin_t, cos_t) = rotation_deg.to_radians().sin_cos();
    let cd = if mirrored {
        [[s * cos_t, -s * sin_t], [-s * sin_t, -s * cos_t]]
    } else {
        [[-s * cos_t, s * sin_t], [-s * sin_t, -s * cos_t]]
    };
    TanWcs::new(
        width,
        height,
        [
            0.5 * (f64::from(width) + 1.0),
            0.5 * (f64::from(height) + 1.0),
        ],
        [ra_deg, dec_deg],
        cd,
    )
    .unwrap()
}

fn render_sky_panel(
    wcs: &TanWcs,
    stars: &[SkyStar],
    bg: [f32; 3],
    noise_sigma: f32,
    seed: u64,
) -> LinearFrame {
    let mut frame = LinearFrame::zeros(wcs.width, wcs.height);
    let mut rng = Lcg::new(seed);
    for px in &mut frame.rgb {
        *px = [
            bg[0] + noise_sigma * rng.signed_noise(),
            bg[1] + noise_sigma * rng.signed_noise(),
            bg[2] + noise_sigma * rng.signed_noise(),
        ];
    }

    let scale_arcsec = wcs.pixel_scale_arcsec();
    let w = wcs.width as i32;
    let h = wcs.height as i32;
    for star in stars {
        let Some([cx, cy]) = wcs.sky_to_pixel(star.sky.ra_deg, star.sky.dec_deg) else {
            continue;
        };
        let sigma = (star.sigma_arcsec / scale_arcsec).max(1.2);
        let rad = (sigma * 5.0).ceil() as i32;
        let x0 = (cx.floor() as i32 - rad).max(0);
        let x1 = (cx.ceil() as i32 + rad).min(w - 1);
        let y0 = (cy.floor() as i32 - rad).max(0);
        let y1 = (cy.ceil() as i32 + rad).min(h - 1);
        if x0 > x1 || y0 > y1 {
            continue;
        }
        let inv_2s2 = 0.5 / (sigma * sigma);
        for y in y0..=y1 {
            let dy = f64::from(y) - cy;
            let row = (y as usize) * (wcs.width as usize);
            for x in x0..=x1 {
                let dx = f64::from(x) - cx;
                let g = (-(dx * dx + dy * dy) * inv_2s2).exp() as f32 * star.peak;
                let px = &mut frame.rgb[row + x as usize];
                for (dst, color) in px.iter_mut().zip(star.color) {
                    *dst += g * color;
                }
            }
        }
    }
    frame
}

fn measure_centroid(frame: &LinearFrame, approx: [f64; 2], bg: [f32; 3], rad: i32) -> [f64; 2] {
    let cx0 = approx[0].round() as i32;
    let cy0 = approx[1].round() as i32;
    let x0 = (cx0 - rad).max(0);
    let x1 = (cx0 + rad).min(frame.width as i32 - 1);
    let y0 = (cy0 - rad).max(0);
    let y1 = (cy0 + rad).min(frame.height as i32 - 1);

    let (mut sum_w, mut sum_wx, mut sum_wy) = (0.0f64, 0.0f64, 0.0f64);
    for y in y0..=y1 {
        for x in x0..=x1 {
            let p = frame.get(x as u32, y as u32);
            let exc = [p[0] - bg[0], p[1] - bg[1], p[2] - bg[2]];
            let w = f64::from(signed_luminance(exc).max(0.0));
            sum_w += w;
            sum_wx += w * f64::from(x);
            sum_wy += w * f64::from(y);
        }
    }
    assert!(
        sum_w > 1.0e-3,
        "star flux vanished near ({:.2}, {:.2})",
        approx[0],
        approx[1]
    );
    [sum_wx / sum_w, sum_wy / sum_w]
}

fn sky(ra_deg: f64, dec_deg: f64) -> SkyCoord {
    SkyCoord::new(ra_deg, dec_deg).unwrap()
}

#[test]
fn analytic_star_alignment_across_rotated_scaled_out_of_order_panels() {
    let stop = AtomicBool::new(false);
    // Out-of-order 3-panel chain: panel 0 (west) <-> panel 2 (bridge) <-> panel 1 (east).
    // Panel 0 and panel 1 do not overlap directly; panel 2 bridges them with rotation + scale change.
    let wcs0 = make_wcs(96, 80, 45.0, 25.0, 36.0, 15.0, false);
    let wcs1 = make_wcs(96, 80, 46.45, 25.25, 32.0, 35.0, false);
    let wcs2 = make_wcs(96, 80, 45.72, 25.12, 34.0, -10.0, false);
    let solutions = [wcs0, wcs1, wcs2];

    let stars = [
        // Inside panel 0 only
        SkyStar {
            sky: sky(44.75, 24.95),
            peak: 2.2,
            color: [1.0, 0.95, 0.9],
            sigma_arcsec: 65.0,
        },
        // Overlap 0 & 2
        SkyStar {
            sky: sky(45.36, 25.06),
            peak: 3.0,
            color: [0.9, 0.95, 1.0],
            sigma_arcsec: 65.0,
        },
        // Center of bridge panel 2
        SkyStar {
            sky: sky(45.72, 25.15),
            peak: 2.5,
            color: [1.0, 1.0, 0.95],
            sigma_arcsec: 65.0,
        },
        // Overlap 2 & 1
        SkyStar {
            sky: sky(46.08, 25.18),
            peak: 2.8,
            color: [0.95, 1.0, 0.92],
            sigma_arcsec: 65.0,
        },
        // Inside panel 1 only
        SkyStar {
            sky: sky(46.65, 25.32),
            peak: 2.4,
            color: [1.0, 0.9, 0.85],
            sigma_arcsec: 65.0,
        },
    ];

    let bg = [0.02, 0.025, 0.03];
    let frames = [
        render_sky_panel(&wcs0, &stars, bg, 0.0, 1),
        render_sky_panel(&wcs1, &stars, bg, 0.0, 2),
        render_sky_panel(&wcs2, &stars, bg, 0.0, 3),
    ];

    let mut mosaic = Mosaic::new(&solutions, &stop).unwrap();
    assert_eq!(mosaic.order(), &[0, 2, 1]);

    let order = mosaic.order().to_vec();
    for idx in order {
        mosaic.push(idx, &frames[idx], &stop).unwrap();
    }

    let (merged, out_wcs, holes) = mosaic.finish(&stop).unwrap();
    assert_eq!(merged.width, out_wcs.width);
    assert_eq!(merged.height, out_wcs.height);
    assert!((out_wcs.pixel_scale_arcsec() - wcs0.pixel_scale_arcsec()).abs() < 1.0e-4);
    assert_eq!(out_wcs.is_mirrored(), wcs0.is_mirrored());
    assert!(
        holes > 0,
        "rotated multi-panel union bounding box should leave black holes at corners"
    );

    let black_count = merged
        .rgb
        .iter()
        .filter(|&&px| px == [0.0, 0.0, 0.0])
        .count();
    assert_eq!(black_count, holes);

    for star in &stars {
        let expected = out_wcs
            .sky_to_pixel(star.sky.ra_deg, star.sky.dec_deg)
            .unwrap();
        let measured = measure_centroid(&merged, expected, bg, 6);
        let err = (measured[0] - expected[0]).hypot(measured[1] - expected[1]);
        assert!(
            err < 0.12,
            "star at ({:.3}, {:.3}) misaligned by {err:.4} px (expected {expected:?}, got {measured:?})",
            star.sky.ra_deg,
            star.sky.dec_deg
        );
    }
}

#[test]
fn shifted_backgrounds_preserve_signed_linear_signals_and_feather_seams() {
    let stop = AtomicBool::new(false);
    // Two axis-aligned side-by-side 100x80 panels overlapping by 30 columns.
    let scale = 36.0; // 0.01 deg/px -> 70 px shift = 0.70 deg along RA at Dec=0.
    let wcs0 = make_wcs(100, 80, 120.0, 0.0, scale, 0.0, false);
    let wcs1 = make_wcs(100, 80, 119.3, 0.0, scale, 0.0, false);

    let stars = [
        SkyStar {
            sky: sky(120.25, 0.05),
            peak: 3.6,
            color: [1.0, 0.96, 0.92],
            sigma_arcsec: 60.0,
        },
        SkyStar {
            sky: sky(119.65, -0.08),
            peak: 4.2,
            color: [0.92, 0.98, 1.0],
            sigma_arcsec: 60.0,
        },
        SkyStar {
            sky: sky(119.05, 0.10),
            peak: 3.4,
            color: [1.0, 0.92, 0.88],
            sigma_arcsec: 60.0,
        },
    ];

    // Panel 0 has signed negative linear background; panel 1 is shifted significantly
    // with per-channel color cast plus a bright cosmic-ray/outlier block in overlap.
    let bg0 = [-0.030_f32, -0.015_f32, 0.008_f32];
    let bg1 = [0.055_f32, 0.025_f32, -0.022_f32];
    let frame0 = render_sky_panel(&wcs0, &stars, bg0, 0.0008, 101);
    let mut frame1 = render_sky_panel(&wcs1, &stars, bg1, 0.0008, 202);

    // Inject a bright outlier patch inside panel 1's overlap strip (x in 4..14, y in 10..20).
    for y in 10..20u32 {
        for x in 4..14u32 {
            frame1.rgb[(y * frame1.width + x) as usize] = [6.0, 5.5, 5.0];
        }
    }

    let mut mosaic = Mosaic::new(&[wcs0, wcs1], &stop).unwrap();
    assert_eq!(mosaic.order(), &[0, 1]);
    mosaic.push(0, &frame0, &stop).unwrap();
    mosaic.push(1, &frame1, &stop).unwrap();

    let (merged, out_wcs, holes) = mosaic.finish(&stop).unwrap();
    assert_eq!(holes, 0, "aligned side-by-side panels should have no holes");

    // Check panel 1's exclusive right-hand sky matches panel 0's signed negative background.
    let mut sums = [0.0f64; 3];
    let mut count = 0usize;
    for y in 55..75u32 {
        for x in (merged.width - 25)..(merged.width - 5) {
            let px = merged.get(x, y);
            for (sum, val) in sums.iter_mut().zip(px) {
                *sum += f64::from(val);
            }
            count += 1;
        }
    }
    for (c, (&sum, &expected_bg)) in sums.iter().zip(&bg0).enumerate() {
        let mean = (sum / count as f64) as f32;
        assert!(
            (mean - expected_bg).abs() < 0.002,
            "channel {c} matched background drifted: got {mean:.5}, expected {expected_bg:.5}"
        );
    }

    // Verify HDR star peak (> 1.0) is retained without upper clamping.
    let overlap_star_px = out_wcs
        .sky_to_pixel(stars[1].sky.ra_deg, stars[1].sky.dec_deg)
        .unwrap();
    let peak_px = merged.get(
        overlap_star_px[0].round() as u32,
        overlap_star_px[1].round() as u32,
    );
    assert!(
        peak_px[1] > 3.0,
        "expected unclipped HDR star peak > 3.0, got {:?}",
        peak_px
    );

    // Verify seam feathering has no abrupt step discontinuity when panels carry an
    // unmatchable spatial gradient across the overlap (zero median diff, +/-0.015 at edges).
    let mut grad0 = LinearFrame::zeros(100, 80);
    let mut grad1 = LinearFrame::zeros(100, 80);
    for y in 0..80u32 {
        for x in 0..100u32 {
            let v0 = 0.02_f32;
            let v1 = 0.02_f32 + 0.001_f32 * (x as f32 - 15.0);
            grad0.rgb[(y * 100 + x) as usize] = [v0, v0, v0];
            grad1.rgb[(y * 100 + x) as usize] = [v1, v1, v1];
        }
    }
    let mut m_grad = Mosaic::new(&[wcs0, wcs1], &stop).unwrap();
    m_grad.push(0, &grad0, &stop).unwrap();
    m_grad.push(1, &grad1, &stop).unwrap();
    let (feathered, _, _) = m_grad.finish(&stop).unwrap();

    // Check smoothness along both an interior row and the top boundary row (y = 0).
    for row in [0u32, 40u32] {
        let mut max_step = 0.0f32;
        for x in 60..110u32 {
            let step = (feathered.get(x + 1, row)[0] - feathered.get(x, row)[0]).abs();
            max_step = max_step.max(step);
        }
        assert!(
            max_step < 0.003,
            "seam step discontinuity on row {row} too large: {max_step:.5}"
        );
    }
}

#[test]
fn ra_zero_360_wrap_and_celestial_pole_align_cleanly() {
    let stop = AtomicBool::new(false);
    // Straddle RA = 0 / 360 meridian.
    let wcs_west = make_wcs(96, 80, 359.65, 12.0, 45.0, 0.0, false);
    let wcs_east = make_wcs(96, 80, 0.35, 12.0, 45.0, 12.0, false);

    let wrap_stars = [
        SkyStar {
            sky: sky(359.35, 12.05),
            peak: 2.0,
            color: [1.0, 0.95, 0.9],
            sigma_arcsec: 75.0,
        },
        SkyStar {
            sky: sky(359.98, 11.78),
            peak: 2.5,
            color: [0.9, 0.96, 1.0],
            sigma_arcsec: 75.0,
        },
        SkyStar {
            sky: sky(0.0, 12.02),
            peak: 2.8,
            color: [1.0, 1.0, 1.0],
            sigma_arcsec: 75.0,
        },
        SkyStar {
            sky: sky(0.04, 12.26),
            peak: 2.4,
            color: [0.95, 0.95, 1.0],
            sigma_arcsec: 75.0,
        },
        SkyStar {
            sky: sky(0.65, 12.04),
            peak: 2.1,
            color: [1.0, 0.92, 0.88],
            sigma_arcsec: 75.0,
        },
    ];

    let bg_w = [0.015, 0.018, 0.022];
    let bg_e = [0.045, 0.032, 0.028];
    let fw = render_sky_panel(&wcs_west, &wrap_stars, bg_w, 0.0, 11);
    let fe = render_sky_panel(&wcs_east, &wrap_stars, bg_e, 0.0, 12);

    let mut mosaic = Mosaic::new(&[wcs_west, wcs_east], &stop).unwrap();
    mosaic.push(0, &fw, &stop).unwrap();
    mosaic.push(1, &fe, &stop).unwrap();
    let (merged, out_wcs, _) = mosaic.finish(&stop).unwrap();

    assert!((0.0..360.0).contains(&out_wcs.crval[0]));
    for star in &wrap_stars {
        let expected = out_wcs
            .sky_to_pixel(star.sky.ra_deg, star.sky.dec_deg)
            .unwrap();
        let measured = measure_centroid(&merged, expected, bg_w, 6);
        let err = (measured[0] - expected[0]).hypot(measured[1] - expected[1]);
        assert!(
            err < 0.12,
            "RA-wrap star at ({:.3}, {:.3}) error {err:.4} px",
            star.sky.ra_deg,
            star.sky.dec_deg
        );
    }

    // Overlap directly across the North Celestial Pole (Dec = +90 deg).
    let wcs_p0 = make_wcs(80, 80, 350.0, 89.7, 45.0, 0.0, false);
    let wcs_p1 = make_wcs(80, 80, 170.0, 89.7, 45.0, 25.0, false);
    let pole_stars = [
        SkyStar {
            sky: sky(0.0, 89.95),
            peak: 2.5,
            color: [1.0, 1.0, 1.0],
            sigma_arcsec: 75.0,
        },
        SkyStar {
            sky: sky(350.0, 89.7),
            peak: 2.2,
            color: [0.95, 0.98, 1.0],
            sigma_arcsec: 75.0,
        },
        SkyStar {
            sky: sky(170.0, 89.7),
            peak: 2.2,
            color: [1.0, 0.95, 0.9],
            sigma_arcsec: 75.0,
        },
    ];
    let bg_p = [0.01, 0.01, 0.01];
    let fp0 = render_sky_panel(&wcs_p0, &pole_stars, bg_p, 0.0, 21);
    let fp1 = render_sky_panel(&wcs_p1, &pole_stars, bg_p, 0.0, 22);
    let mut pole_mosaic = Mosaic::new(&[wcs_p0, wcs_p1], &stop).unwrap();
    pole_mosaic.push(0, &fp0, &stop).unwrap();
    pole_mosaic.push(1, &fp1, &stop).unwrap();
    let (pole_img, pole_wcs, _) = pole_mosaic.finish(&stop).unwrap();
    for star in &pole_stars {
        let expected = pole_wcs
            .sky_to_pixel(star.sky.ra_deg, star.sky.dec_deg)
            .unwrap();
        let measured = measure_centroid(&pole_img, expected, bg_p, 6);
        let err = (measured[0] - expected[0]).hypot(measured[1] - expected[1]);
        assert!(
            err < 0.15,
            "near-pole star at ({:.3}, {:.3}) error {err:.4} px",
            star.sky.ra_deg,
            star.sky.dec_deg
        );
    }
}

#[test]
fn nonoverlap_and_disconnected_panels_are_rejected() {
    let stop = AtomicBool::new(false);

    // Completely disjoint panels (5 deg apart with ~1 deg FOV).
    let a = make_wcs(64, 64, 80.0, 10.0, 50.0, 0.0, false);
    let b = make_wcs(64, 64, 85.0, 10.0, 50.0, 0.0, false);
    let err = Mosaic::new(&[a, b], &stop).err().unwrap();
    assert_eq!(
        err,
        Error::DisconnectedPanels {
            reachable: 1,
            total: 2
        }
    );
    assert!(!err.to_string().is_empty());

    // Edge-abutting panels with zero shared overlap area (64 px shift on 64 px width).
    let left = make_wcs(64, 64, 10.0, 0.0, 36.0, 0.0, false);
    let right = make_wcs(64, 64, 9.36, 0.0, 36.0, 0.0, false);
    assert!(matches!(
        Mosaic::new(&[left, right], &stop),
        Err(Error::DisconnectedPanels {
            reachable: 1,
            total: 2
        })
    ));

    // Three panels where two overlap and the third is isolated.
    let c0 = make_wcs(64, 64, 30.0, 0.0, 36.0, 0.0, false);
    let c1 = make_wcs(64, 64, 29.7, 0.0, 36.0, 0.0, false);
    let c2 = make_wcs(64, 64, 35.0, 0.0, 36.0, 0.0, false);
    assert_eq!(
        Mosaic::new(&[c0, c1, c2], &stop).err().unwrap(),
        Error::DisconnectedPanels {
            reachable: 2,
            total: 3
        }
    );
}

#[test]
fn malformed_pathological_oversized_and_protocol_errors_are_rejected() {
    let stop = AtomicBool::new(false);
    let valid0 = make_wcs(64, 64, 50.0, 10.0, 36.0, 0.0, false);
    let valid1 = make_wcs(64, 64, 49.7, 10.0, 36.0, 0.0, false);

    // Too few panels.
    assert_eq!(
        Mosaic::new(&[], &stop).err().unwrap(),
        Error::InsufficientPanels {
            required: 2,
            actual: 0
        }
    );
    assert_eq!(
        Mosaic::new(&[valid0], &stop).err().unwrap(),
        Error::InsufficientPanels {
            required: 2,
            actual: 1
        }
    );

    // Malformed dimensions and WCS values (constructed directly via struct fields).
    let zero_dim = TanWcs { width: 0, ..valid0 };
    assert!(matches!(
        Mosaic::new(&[zero_dim, valid1], &stop),
        Err(Error::InvalidPanel { index: 0, .. })
    ));

    let strip = TanWcs {
        height: 1,
        ..valid0
    };
    assert!(matches!(
        Mosaic::new(&[strip, valid1], &stop),
        Err(Error::InvalidPanel { index: 0, .. })
    ));

    let bad_crpix = TanWcs {
        crpix: [f64::NAN, 32.0],
        ..valid1
    };
    assert!(matches!(
        Mosaic::new(&[valid0, bad_crpix], &stop),
        Err(Error::InvalidPanel { index: 1, .. })
    ));

    let bad_dec = TanWcs {
        crval: [50.0, 95.0],
        ..valid1
    };
    assert!(matches!(
        Mosaic::new(&[valid0, bad_dec], &stop),
        Err(Error::InvalidPanel { index: 1, .. })
    ));

    let singular = TanWcs {
        cd: [[0.01, 0.01], [0.01, 0.01]],
        ..valid1
    };
    assert!(matches!(
        Mosaic::new(&[valid0, singular], &stop),
        Err(Error::InvalidPanel { index: 1, .. })
    ));

    let stretched = TanWcs {
        cd: [[-0.01, 0.0], [0.0, -0.05]],
        ..valid1
    };
    assert!(matches!(
        Mosaic::new(&[valid0, stretched], &stop),
        Err(Error::InvalidPanel { index: 1, .. })
    ));

    let skewed = TanWcs {
        cd: [[-0.01, -0.008], [0.0, -0.01]],
        ..valid1
    };
    assert!(matches!(
        Mosaic::new(&[valid0, skewed], &stop),
        Err(Error::InvalidPanel { index: 1, .. })
    ));

    // Extreme scale ratio mismatch between panels.
    let mismatch_scale = make_wcs(64, 64, 49.7, 10.0, 360.0, 0.0, false);
    assert!(matches!(
        Mosaic::new(&[valid0, mismatch_scale], &stop),
        Err(Error::InvalidPanel { index: 1, .. })
    ));

    // Antipodal and >75-degree unprojectable sky geometry.
    let north = make_wcs(64, 64, 0.0, 80.0, 36.0, 0.0, false);
    let south = make_wcs(64, 64, 180.0, -80.0, 36.0, 0.0, false);
    assert!(matches!(
        Mosaic::new(&[north, south], &stop),
        Err(Error::UnprojectableGeometry { .. })
    ));
    let wide_south = make_wcs(64, 64, 20.0, -80.0, 36.0, 0.0, false);
    assert!(matches!(
        Mosaic::new(&[north, wide_south], &stop),
        Err(Error::UnprojectableGeometry { .. })
    ));

    // Oversized union canvas > 64 MP (without allocating).
    let big0 = make_wcs(7000, 7000, 10.0, 0.0, 1.0, 0.0, false);
    let big1 = make_wcs(7000, 7000, 9.2, 0.8, 1.0, 0.0, false);
    assert!(matches!(
        Mosaic::new(&[big0, big1], &stop),
        Err(Error::CanvasTooLarge { .. })
    ));

    // Oversized edge > 65535 (without allocating).
    let wide0 = make_wcs(40_000, 100, 10.0, 0.0, 0.1, 0.0, false);
    let wide1 = make_wcs(40_000, 100, 9.0, 0.0, 0.1, 0.0, false);
    assert!(matches!(
        Mosaic::new(&[wide0, wide1], &stop),
        Err(Error::CanvasTooLarge { .. })
    ));

    // Push protocol and frame validation errors.
    let mut mosaic = Mosaic::new(&[valid0, valid1], &stop).unwrap();
    let f0 = LinearFrame::zeros(64, 64);
    let f1 = LinearFrame::zeros(64, 64);
    let wrong_dim = LinearFrame::zeros(32, 64);
    let bad_buf = LinearFrame {
        width: 64,
        height: 64,
        rgb: vec![[0.0; 3]; 10],
    };

    assert_eq!(
        mosaic.push(1, &f1, &stop),
        Err(Error::UnexpectedPanel {
            expected: 0,
            actual: 1
        })
    );
    assert_eq!(
        mosaic.push(99, &f0, &stop),
        Err(Error::UnexpectedPanel {
            expected: 0,
            actual: 99
        })
    );
    assert_eq!(
        mosaic.push(0, &wrong_dim, &stop),
        Err(Error::DimensionMismatch {
            index: 0,
            expected_w: 64,
            expected_h: 64,
            got_w: 32,
            got_h: 64
        })
    );
    assert_eq!(
        mosaic.push(0, &bad_buf, &stop),
        Err(Error::InvalidPixelBuffer {
            index: 0,
            expected: 64 * 64,
            actual: 10
        })
    );

    mosaic.push(0, &f0, &stop).unwrap();
    // Pushing panel 1 with an extra frame after completion fails cleanly.
    mosaic.push(1, &f1, &stop).unwrap();
    assert_eq!(mosaic.push(1, &f1, &stop), Err(Error::AlreadyComplete));

    // Finishing before all panels are pushed fails cleanly.
    let mut partial = Mosaic::new(&[valid0, valid1], &stop).unwrap();
    partial.push(0, &f0, &stop).unwrap();
    let incomplete_err = partial.finish(&stop).err().unwrap();
    assert_eq!(
        incomplete_err,
        Error::IncompleteMosaic {
            pushed: 1,
            expected: 2
        }
    );
    assert!(!incomplete_err.to_string().is_empty());
}

#[test]
fn cancellation_stops_new_push_and_finish_cleanly() {
    let wcs0 = make_wcs(64, 64, 20.0, 5.0, 36.0, 0.0, false);
    let wcs1 = make_wcs(64, 64, 19.7, 5.0, 36.0, 0.0, false);
    let f0 = LinearFrame::zeros(64, 64);
    let f1 = LinearFrame::zeros(64, 64);

    // Cancel during Mosaic::new.
    let cancelled = AtomicBool::new(true);
    let err = Mosaic::new(&[wcs0, wcs1], &cancelled).err().unwrap();
    assert_eq!(err, Error::Cancelled);
    assert!(!err.to_string().is_empty());

    // Cancel before Mosaic::push leaves accumulator uncorrupted.
    let stop = AtomicBool::new(false);
    let mut mosaic = Mosaic::new(&[wcs0, wcs1], &stop).unwrap();
    stop.store(true, Ordering::Release);
    assert_eq!(mosaic.push(0, &f0, &stop), Err(Error::Cancelled));

    // Clearing stop after pre-entry cancel allows completing the mosaic cleanly.
    stop.store(false, Ordering::Release);
    mosaic.push(0, &f0, &stop).unwrap();
    mosaic.push(1, &f1, &stop).unwrap();

    // Cancel during Mosaic::finish.
    stop.store(true, Ordering::Release);
    assert_eq!(mosaic.finish(&stop).err().unwrap(), Error::Cancelled);

    // Mid-push interruption invalidates subsequent push and finish calls.
    stop.store(false, Ordering::Release);
    let mut interrupted = Mosaic::new(&[wcs0, wcs1], &stop).unwrap();
    interrupted.interrupted = true;
    assert_eq!(interrupted.push(0, &f0, &stop), Err(Error::Interrupted));
    assert_eq!(interrupted.finish(&stop).err().unwrap(), Error::Interrupted);
}

#[test]
fn mirrored_panel_and_non_finite_pixels_blend_cleanly() {
    let stop = AtomicBool::new(false);
    let wcs0 = make_wcs(80, 80, 210.0, -15.0, 40.0, 5.0, false);
    let wcs1 = make_wcs(80, 80, 209.55, -15.0, 40.0, 20.0, true);

    let stars = [
        SkyStar {
            sky: sky(210.15, -14.95),
            peak: 2.0,
            color: [1.0, 0.95, 0.9],
            sigma_arcsec: 70.0,
        },
        SkyStar {
            sky: sky(209.78, -15.02),
            peak: 2.5,
            color: [0.92, 0.96, 1.0],
            sigma_arcsec: 70.0,
        },
        SkyStar {
            sky: sky(209.35, -15.05),
            peak: 2.1,
            color: [1.0, 0.92, 0.95],
            sigma_arcsec: 70.0,
        },
    ];

    let bg0 = [0.02, 0.02, 0.02];
    let bg1 = [0.06, 0.05, 0.04];
    let f0 = render_sky_panel(&wcs0, &stars, bg0, 0.0, 31);
    let mut f1 = render_sky_panel(&wcs1, &stars, bg1, 0.0, 32);

    // Inject isolated NaN and Inf pixels in both non-overlap and overlap regions of panel 1.
    f1.rgb[5 * 80 + 5] = [f32::NAN, 0.0, 0.0];
    f1.rgb[12 * 80 + 18] = [f32::INFINITY, 0.0, 0.0];
    f1.rgb[10 * 80 + 65] = [f32::NAN, f32::NEG_INFINITY, 0.0];

    let mut mosaic = Mosaic::new(&[wcs0, wcs1], &stop).unwrap();
    mosaic.push(0, &f0, &stop).unwrap();
    mosaic.push(1, &f1, &stop).unwrap();
    let (merged, out_wcs, _) = mosaic.finish(&stop).unwrap();

    assert!(!out_wcs.is_mirrored());
    assert!(
        merged.rgb.iter().all(|&px| is_finite_rgb(px)),
        "mosaic output must never contain NaN or Inf"
    );
    for star in &stars {
        let expected = out_wcs
            .sky_to_pixel(star.sky.ra_deg, star.sky.dec_deg)
            .unwrap();
        let measured = measure_centroid(&merged, expected, bg0, 6);
        let err = (measured[0] - expected[0]).hypot(measured[1] - expected[1]);
        assert!(
            err < 0.15,
            "mirrored-panel star at ({:.3}, {:.3}) misaligned by {err:.4} px",
            star.sky.ra_deg,
            star.sky.dec_deg
        );
    }
}
