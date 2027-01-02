use super::*;

/// Deterministic Box-Muller Gaussian PRNG for reproducible sky-noise tests.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

fn flat_frame(w: u32, h: u32, bg: [f32; 3]) -> LinearFrame {
    LinearFrame {
        width: w,
        height: h,
        rgb: vec![bg; (w as usize) * (h as usize)],
    }
}

/// Adds a 2D isotropic Gaussian PSF with analytic total flux `total_flux` (in
/// neutral luminance units, scaled per channel by `color`) using an 8x8
/// subpixel quadrature per pixel so sub-pixel centers are accurately integrated.
fn add_gaussian_star(
    frame: &mut LinearFrame,
    center: [f64; 2],
    sigma: f64,
    total_flux: f64,
    color: [f32; 3],
) {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let [cx, cy] = center;
    let reach = (sigma * 6.0).ceil();
    let x0 = (cx - reach).floor().max(0.0) as usize;
    let x1 = (cx + reach).ceil().min((w - 1) as f64) as usize;
    let y0 = (cy - reach).floor().max(0.0) as usize;
    let y1 = (cy + reach).ceil().min((h - 1) as f64) as usize;

    let norm = total_flux / (2.0 * PI * sigma * sigma);
    let inv_2s2 = 0.5 / (sigma * sigma);
    const SUB: usize = 8;
    let step = 1.0 / (SUB as f64);
    let inv_samples = step * step;

    for py in y0..=y1 {
        let row = &mut frame.rgb[py * w..(py + 1) * w];
        for (offset, dst) in row[x0..=x1].iter_mut().enumerate() {
            let px = x0 + offset;
            let mut sum = 0.0;
            for sy in 0..SUB {
                let y = (py as f64 - 0.5) + (sy as f64 + 0.5) * step;
                let dy = y - cy;
                for sx in 0..SUB {
                    let x = (px as f64 - 0.5) + (sx as f64 + 0.5) * step;
                    let dx = x - cx;
                    sum += (-(dx * dx + dy * dy) * inv_2s2).exp();
                }
            }
            let val = (norm * sum * inv_samples) as f32;
            dst[0] += val * color[0];
            dst[1] += val * color[1];
            dst[2] += val * color[2];
        }
    }
}

#[test]
fn known_flux_and_differential_ratio_invariant_on_changing_sky() {
    let stop = AtomicBool::new(false);
    let (w, h) = (96, 96);
    let target_pos = [30.0f32, 48.0];
    let comp_pos = [66.0f32, 48.0];
    let radius = 5.0f32;
    let sigma = 1.3f64;
    let f_target = 8.0f64;
    let f_comp = 2.0f64;
    let enclosed = 1.0 - (-(f64::from(radius).powi(2)) / (2.0 * sigma * sigma)).exp();
    let expected_dm = -2.5 * (f_target / f_comp).log10();

    // Exposure 1: dark flat sky, unit transmission.
    let mut f1 = flat_frame(w, h, [0.02; 3]);
    add_gaussian_star(&mut f1, [30.0, 48.0], sigma, f_target, [1.0; 3]);
    add_gaussian_star(&mut f1, [66.0, 48.0], sigma, f_comp, [1.0; 3]);

    let t1 = measure(&f1, target_pos, radius, 1.0, &stop).unwrap();
    let c1 = measure(&f1, comp_pos, radius, 1.0, &stop).unwrap();
    let [dm1, err1] = differential(&t1, &c1).unwrap();

    assert!((t1.area - PI * 25.0).abs() < 1e-11);
    assert!((t1.signal - f_target * enclosed).abs() / (f_target * enclosed) < 1e-3);
    assert!((c1.signal - f_comp * enclosed).abs() / (f_comp * enclosed) < 1e-3);
    assert!((t1.background - 0.02).abs() < 1e-5);
    assert!((dm1 - expected_dm).abs() < 1e-3);
    assert!(err1.abs() < 1e-5);

    // Exposure 2: much brighter sloped sky + 0.6x atmospheric transmission +
    // compact bright field star sitting inside the target's sky annulus.
    let mut f2 = LinearFrame::zeros(w, h);
    for y in 0..h as usize {
        for x in 0..w as usize {
            let sky = 0.22 + 0.0004 * (x as f32) - 0.0003 * (y as f32);
            f2.rgb[y * (w as usize) + x] = [sky; 3];
        }
    }
    let trans = 0.6f64;
    add_gaussian_star(&mut f2, [30.0, 48.0], sigma, f_target * trans, [1.0; 3]);
    add_gaussian_star(&mut f2, [66.0, 48.0], sigma, f_comp * trans, [1.0; 3]);
    // Neighbor star inside the target annulus (distance 9 px, in [7, 11]).
    add_gaussian_star(&mut f2, [39.0, 48.0], 0.7, 1.0, [1.0; 3]);

    let t2 = measure(&f2, target_pos, radius, 1.0, &stop).unwrap();
    let c2 = measure(&f2, comp_pos, radius, 1.0, &stop).unwrap();
    let [dm2, _] = differential(&t2, &c2).unwrap();

    assert!((t2.signal - f_target * trans * enclosed).abs() / (f_target * trans * enclosed) < 1e-2);
    assert!((c2.signal - f_comp * trans * enclosed).abs() / (f_comp * trans * enclosed) < 1e-2);
    assert!((dm2 - expected_dm).abs() < 1e-2);
    assert!((dm2 - dm1).abs() < 1e-2);
}

#[test]
fn signed_rec2020_luminance_preserves_negative_sky_and_rgb_weights() {
    let stop = AtomicBool::new(false);
    let mut neg_sky = flat_frame(64, 64, [-0.015; 3]);
    add_gaussian_star(&mut neg_sky, [32.0, 32.0], 1.3, 4.0, [1.0; 3]);
    let flux = measure(&neg_sky, [32.0, 32.0], 5.0, 1.0, &stop).unwrap();
    assert!((flux.background - (-0.015)).abs() < 1e-5);
    assert!((flux.signal - 4.0).abs() < 0.02);

    let y_coeffs = REC2020_TO_XYZ_D65.0[1];
    let colors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for (ch, color) in colors.into_iter().enumerate() {
        let mut frame = flat_frame(64, 64, [0.01; 3]);
        add_gaussian_star(&mut frame, [32.0, 32.0], 1.3, 5.0, color);
        let m = measure(&frame, [32.0, 32.0], 5.0, 1.0, &stop).unwrap();
        let expected = 5.0 * f64::from(y_coeffs[ch]);
        assert!(
            (m.signal - expected).abs() / expected < 5e-3,
            "channel {ch}: got {}, expected {expected}",
            m.signal
        );
    }
}

#[test]
fn fractional_positions_preserve_exact_area_and_overlap() {
    let stop = AtomicBool::new(false);

    // 1. Exact circle-square analytical overlap on a single isolated excess pixel at (32, 32)
    // measured from center [30.0, 32.0] with radius 2.0:
    // pixel covers [1.5, 2.5] x [-0.5, 0.5] relative to center.
    let mut delta = flat_frame(64, 64, [0.05; 3]);
    delta.rgb[32 * 64 + 32] = [0.55; 3]; // +0.50 excess above sky
    let m = measure(&delta, [30.0, 32.0], 2.0, 1.0, &stop).unwrap();
    let expected_weight = 0.478_966_857_12;
    assert!((m.area - PI * 4.0).abs() < 1e-11);
    assert!((m.signal - 0.50 * expected_weight).abs() < 1e-5);

    // 2. Smooth sub-pixel invariance across integer, half-pixel, and arbitrary centers.
    let centers = [[32.0f32, 32.0], [32.5, 32.5], [32.37, 31.73]];
    let radius = 3.5f32;
    let sigma = 1.4f64;
    let total_flux = 6.0f64;
    let enclosed =
        total_flux * (1.0 - (-(f64::from(radius).powi(2)) / (2.0 * sigma * sigma)).exp());
    let mut signals = Vec::new();
    for center in centers {
        let mut frame = flat_frame(64, 64, [0.03; 3]);
        add_gaussian_star(
            &mut frame,
            [f64::from(center[0]), f64::from(center[1])],
            sigma,
            total_flux,
            [1.0; 3],
        );
        let res = measure(&frame, center, radius, 1.0, &stop).unwrap();
        assert!((res.area - PI * f64::from(radius).powi(2)).abs() < 1e-11);
        assert!((res.signal - enclosed).abs() / enclosed < 0.015);
        signals.push(res.signal);
    }
    let spread = (signals[0].max(signals[1]).max(signals[2])
        - signals[0].min(signals[1]).min(signals[2]))
        / enclosed;
    assert!(spread < 0.01, "fractional shift spread too high: {spread}");
}

#[test]
fn keeps_supplied_center_without_recentering_outside_aperture() {
    let stop = AtomicBool::new(false);
    let mut frame = flat_frame(80, 80, [0.02; 3]);
    // Faint target at supplied center, bright neighbor 8 px away (outside r = 3.0).
    add_gaussian_star(&mut frame, [32.0, 40.0], 1.1, 0.8, [1.0; 3]);
    add_gaussian_star(&mut frame, [40.0, 40.0], 1.1, 6.0, [1.0; 3]);

    let target = measure(&frame, [32.0, 40.0], 3.0, 1.0, &stop).unwrap();
    assert!(
        (target.signal - 0.8).abs() < 0.05,
        "must measure target at supplied center, got {}",
        target.signal
    );

    // Empty sky near a bright star must not recenter onto the star.
    let mut sky_only = flat_frame(80, 80, [0.02; 3]);
    add_gaussian_star(&mut sky_only, [44.0, 40.0], 1.1, 5.0, [1.0; 3]);
    let err = measure(&sky_only, [32.0, 40.0], 3.0, 1.0, &stop).unwrap_err();
    assert!(matches!(err, Error::NonPositiveSignal { .. }));
}

#[test]
fn uncertainty_and_differential_error_track_sky_noise() {
    let stop = AtomicBool::new(false);
    let build = |noise_sigma: f64| -> (Flux, Flux) {
        let mut rng = Rng::new(1337);
        let mut frame = LinearFrame::zeros(96, 96);
        for px in &mut frame.rgb {
            // Zero-mean signed sky noise (includes negative values).
            let n = (noise_sigma * rng.normal()) as f32;
            *px = [n, n, n];
        }
        add_gaussian_star(&mut frame, [30.0, 48.0], 1.3, 6.0, [1.0; 3]);
        add_gaussian_star(&mut frame, [66.0, 48.0], 1.3, 3.0, [1.0; 3]);
        let t = measure(&frame, [30.0, 48.0], 4.5, 1.0, &stop).unwrap();
        let c = measure(&frame, [66.0, 48.0], 4.5, 1.0, &stop).unwrap();
        (t, c)
    };

    let (t1, c1) = build(0.002);
    let (t2, _) = build(0.004);

    assert!(t1.background.abs() < 0.001);
    assert!((0.0015..=0.0026).contains(&t1.background_sigma));
    assert!(t1.uncertainty > 0.0);
    // Doubling sky noise should approximately double background-based uncertainty.
    let ratio = t2.uncertainty / t1.uncertainty;
    assert!((1.85..=2.15).contains(&ratio), "got ratio {ratio}");

    let [dm, err] = differential(&t1, &c1).unwrap();
    let expected_err =
        (2.5 / LN_10) * (t1.uncertainty / t1.signal).hypot(c1.uncertainty / c1.signal);
    assert!((dm - (-2.5 * 2.0f64.log10())).abs() < 0.05);
    assert!((err - expected_err).abs() < 1e-12);
}

#[test]
fn rejects_bad_inputs_and_accepts_radius_limits() {
    let stop = AtomicBool::new(false);
    let valid = flat_frame(64, 64, [0.02; 3]);

    let zero_w = LinearFrame {
        width: 0,
        height: 32,
        rgb: Vec::new(),
    };
    let err = measure(&zero_w, [10.0, 10.0], 3.0, 1.0, &stop).unwrap_err();
    assert!(matches!(err, Error::InvalidFrame { .. }));
    assert!(!err.to_string().is_empty());

    let bad_len = LinearFrame {
        width: 32,
        height: 32,
        rgb: vec![[0.0; 3]; 10],
    };
    assert!(matches!(
        measure(&bad_len, [16.0, 16.0], 3.0, 1.0, &stop),
        Err(Error::InvalidFrame { .. })
    ));

    for bad_center in [[f32::NAN, 32.0], [32.0, f32::INFINITY]] {
        let e = measure(&valid, bad_center, 3.0, 1.0, &stop).unwrap_err();
        assert!(matches!(e, Error::InvalidCenter { .. }));
        assert!(!e.to_string().is_empty());
    }

    for bad_r in [1.49, 40.01, 0.0, -3.0, f32::NAN, f32::INFINITY] {
        let e = measure(&valid, [32.0, 32.0], bad_r, 1.0, &stop).unwrap_err();
        assert!(matches!(e, Error::InvalidRadius { .. }));
        assert!(!e.to_string().is_empty());
    }

    for bad_sat in [0.0, -0.5, f32::NAN, f32::INFINITY] {
        let e = measure(&valid, [32.0, 32.0], 3.0, bad_sat, &stop).unwrap_err();
        assert!(matches!(e, Error::InvalidSaturation { .. }));
        assert!(!e.to_string().is_empty());
    }

    // Flat sky with no source -> NonPositiveSignal.
    let e = measure(&valid, [32.0, 32.0], 3.0, 1.0, &stop).unwrap_err();
    assert!(matches!(e, Error::NonPositiveSignal { .. }));
    assert!(!e.to_string().is_empty());

    // Boundary radii 1.5 and 40.0 both succeed on appropriately sized frames.
    let mut min_r = flat_frame(32, 32, [0.01; 3]);
    add_gaussian_star(&mut min_r, [16.0, 16.0], 0.8, 1.0, [1.0; 3]);
    let f_min = measure(&min_r, [16.0, 16.0], MIN_RADIUS, 1.0, &stop).unwrap();
    assert!((f_min.area - PI * f64::from(MIN_RADIUS).powi(2)).abs() < 1e-11);

    let mut max_r = flat_frame(170, 170, [0.01; 3]);
    add_gaussian_star(&mut max_r, [85.0, 85.0], 2.0, 5.0, [1.0; 3]);
    let f_max = measure(&max_r, [85.0, 85.0], MAX_RADIUS, 1.0, &stop).unwrap();
    assert!((f_max.area - PI * f64::from(MAX_RADIUS).powi(2)).abs() < 1e-9);

    // Invalid inputs to differential().
    let good = Flux {
        signal: 10.0,
        uncertainty: 0.1,
        background: 0.01,
        background_sigma: 0.001,
        area: 28.0,
        sky_samples: 100,
        peak: 0.5,
    };
    let zero_sig = Flux {
        signal: 0.0,
        ..good
    };
    let neg_unc = Flux {
        uncertainty: -0.01,
        ..good
    };
    assert!(matches!(
        differential(&zero_sig, &good),
        Err(Error::NonPositiveSignal { .. })
    ));
    assert!(matches!(
        differential(&good, &zero_sig),
        Err(Error::NonPositiveSignal { .. })
    ));
    assert!(matches!(
        differential(&neg_unc, &good),
        Err(Error::InvalidUncertainty { .. })
    ));
    assert!(matches!(
        differential(&good, &neg_unc),
        Err(Error::InvalidUncertainty { .. })
    ));
}

#[test]
fn rejects_edge_clipped_saturated_nonfinite_and_contaminated_apertures() {
    let stop = AtomicBool::new(false);

    // Edge-clipped aperture (left and right borders).
    let mut frame = flat_frame(64, 64, [0.02; 3]);
    add_gaussian_star(&mut frame, [1.5, 32.0], 1.0, 2.0, [1.0; 3]);
    let e_left = measure(&frame, [1.5, 32.0], 3.0, 1.0, &stop).unwrap_err();
    assert!(matches!(e_left, Error::OutOfBounds { .. }));
    assert!(!e_left.to_string().is_empty());

    let e_right = measure(&frame, [62.5, 32.0], 2.0, 1.0, &stop).unwrap_err();
    assert!(matches!(e_right, Error::OutOfBounds { .. }));

    // Corner star: aperture fits inside frame, but annulus is mostly off-frame.
    let mut corner = flat_frame(64, 64, [0.02; 3]);
    add_gaussian_star(&mut corner, [3.0, 3.0], 1.0, 2.0, [1.0; 3]);
    let e_corner = measure(&corner, [3.0, 3.0], 3.0, 1.0, &stop).unwrap_err();
    assert!(matches!(e_corner, Error::OutOfBounds { .. }));

    // Single-channel RGB saturation (Red >= 0.90 while luminance < 0.90).
    let mut sat = flat_frame(64, 64, [0.02; 3]);
    add_gaussian_star(&mut sat, [32.0, 32.0], 1.2, 2.0, [1.0; 3]);
    sat.rgb[32 * 64 + 32] = [0.92, 0.20, 0.20];
    let e_sat = measure(&sat, [32.0, 32.0], 3.0, 0.90, &stop).unwrap_err();
    assert!(matches!(e_sat, Error::Saturated { x: 32, y: 32, .. }));
    assert!(!e_sat.to_string().is_empty());

    // Non-finite pixel inside aperture.
    let mut nan_ap = flat_frame(64, 64, [0.02; 3]);
    add_gaussian_star(&mut nan_ap, [32.0, 32.0], 1.2, 2.0, [1.0; 3]);
    nan_ap.rgb[33 * 64 + 32] = [f32::NAN, 0.1, 0.1];
    let e_nan = measure(&nan_ap, [32.0, 32.0], 3.0, 1.0, &stop).unwrap_err();
    assert!(matches!(e_nan, Error::NonFinitePixel { x: 32, y: 33 }));
    assert!(!e_nan.to_string().is_empty());

    // Heavily contaminated sky annulus (>45% of annulus filled with bright artifact).
    let mut contam = flat_frame(64, 64, [0.02; 3]);
    add_gaussian_star(&mut contam, [32.0, 32.0], 1.2, 3.0, [1.0; 3]);
    for y in 20..45usize {
        for x in 32..48usize {
            let d = (x as f64 - 32.0).hypot(y as f64 - 32.0);
            if (5.0..=9.0).contains(&d) {
                contam.rgb[y * 64 + x] = [0.65; 3];
            }
        }
    }
    let e_contam = measure(&contam, [32.0, 32.0], 3.0, 1.0, &stop).unwrap_err();
    assert!(matches!(e_contam, Error::ContaminatedBackground { .. }));
    assert!(!e_contam.to_string().is_empty());
}

#[test]
fn respects_cancellation_flag() {
    let stop = AtomicBool::new(true);
    let mut frame = flat_frame(64, 64, [0.02; 3]);
    add_gaussian_star(&mut frame, [32.0, 32.0], 1.2, 3.0, [1.0; 3]);
    let err = measure(&frame, [32.0, 32.0], 3.0, 1.0, &stop).unwrap_err();
    assert_eq!(err, Error::Cancelled);
    assert!(!err.to_string().is_empty());
}
