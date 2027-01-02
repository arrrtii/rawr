use super::super::stars::{Alignment, MAX_STARS, Report, Star, register};
use super::*;
use std::sync::atomic::AtomicBool;

const W: u32 = 1600;
const H: u32 = 1200;

fn rng_f32(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*seed >> 40) as f32) / ((1u32 << 24) as f32)
}

fn rng_gauss(seed: &mut u64) -> f32 {
    // Sum of 6 uniforms centered at 0 has variance 6 / 12 = 0.5 -> scale by sqrt(2).
    let mut sum = 0.0f32;
    for _ in 0..6 {
        sum += rng_f32(seed);
    }
    (sum - 3.0) * std::f32::consts::SQRT_2
}

fn make_star(x: f32, y: f32, flux: f32) -> Star {
    Star {
        x,
        y,
        flux,
        fwhm: 2.2,
        elongation: 1.05,
    }
}

fn make_report(width: u32, height: u32, stars: Vec<Star>) -> Report {
    Report {
        width,
        height,
        stars,
        fwhm: 2.2,
        elongation: 1.05,
        background: 0.01,
        noise: 0.001,
        quality: 0.85,
        streaks: Vec::new(),
    }
}

fn uniform_ref_stars(width: u32, height: u32, count: usize, seed: u64) -> Vec<Star> {
    let mut rng = seed;
    let margin = 24.0f32;
    let mut stars = Vec::with_capacity(count);
    while stars.len() < count {
        let x = margin + rng_f32(&mut rng) * (width as f32 - 2.0 * margin);
        let y = margin + rng_f32(&mut rng) * (height as f32 - 2.0 * margin);
        if stars
            .iter()
            .all(|s: &Star| (s.x - x).powi(2) + (s.y - y).powi(2) > 400.0)
        {
            let flux = 0.2 + rng_f32(&mut rng) * 1.5;
            stars.push(make_star(x, y, flux));
        }
    }
    stars.sort_unstable_by(|a, b| b.flux.total_cmp(&a.flux));
    stars
}

fn synth_donor<F>(
    ref_stars: &[Star],
    width: u32,
    height: u32,
    noise_sigma: f32,
    seed: u64,
    warp: F,
) -> Vec<Star>
where
    F: Fn(f32, f32) -> [f32; 2],
{
    let mut rng = seed;
    let mut out = Vec::with_capacity(ref_stars.len());
    for s in ref_stars {
        let [mut u, mut v] = warp(s.x, s.y);
        if noise_sigma > 0.0 {
            u += rng_gauss(&mut rng) * noise_sigma;
            v += rng_gauss(&mut rng) * noise_sigma;
        }
        if (0.0..width as f32).contains(&u) && (0.0..height as f32).contains(&v) {
            out.push(make_star(u, v, s.flux));
        }
    }
    out
}

fn eval_overlap_max_err<F>(
    model: &Model,
    ref_w: u32,
    ref_h: u32,
    donor_w: u32,
    donor_h: u32,
    margin: f32,
    truth: F,
) -> f32
where
    F: Fn(f32, f32) -> [f32; 2],
{
    let mut max_err = 0.0f32;
    for gy in 0..9 {
        let y = margin + (ref_h as f32 - 2.0 * margin) * (gy as f32 / 8.0);
        for gx in 0..9 {
            let x = margin + (ref_w as f32 - 2.0 * margin) * (gx as f32 / 8.0);
            let [tx, ty] = truth(x, y);
            if !(0.0..donor_w as f32).contains(&tx) || !(0.0..donor_h as f32).contains(&ty) {
                continue;
            }
            let [mx, my] = model.map(x, y);
            max_err = max_err.max((mx - tx).hypot(my - ty));
        }
    }
    max_err
}

fn assert_copy_clone_debug<T: Copy + Clone + std::fmt::Debug>() {}

#[test]
fn model_implements_required_traits() {
    assert_copy_clone_debug::<Model>();
}

fn centered_alignment(
    cx: f32,
    cy: f32,
    angle: f32,
    scale: f32,
    shift_x: f32,
    shift_y: f32,
) -> Alignment {
    let a = angle.cos() * scale;
    let b = angle.sin() * scale;
    let dx = (cx + shift_x) - (a * cx - b * cy);
    let dy = (cy + shift_y) - (b * cx + a * cy);
    Alignment {
        a,
        b,
        dx,
        dy,
        matches: 80,
        rms: 2.0,
    }
}

#[test]
fn recovers_radial_distortion_with_rotation_scale_and_noise() {
    let stop = AtomicBool::new(false);
    let ref_stars = uniform_ref_stars(W, H, 80, 101);
    let cx = 0.5 * (W as f32 - 1.0);
    let cy = 0.5 * (H as f32 - 1.0);
    let inv_s = 1.0 / (0.5 * (W as f32).hypot(H as f32));
    let base = centered_alignment(cx, cy, 0.28, 1.015, 22.5, -18.0);

    // Strong barrel + quintic radial distortion in reference frame (~12 px at corners).
    let truth = |x: f32, y: f32| -> [f32; 2] {
        let u = (x - cx) * inv_s;
        let v = (y - cy) * inv_s;
        let r2 = u * u + v * v;
        let radial = 1.0 - 0.014 * r2 + 0.003 * r2 * r2;
        let xr = cx + (x - cx) * radial;
        let yr = cy + (y - cy) * radial;
        base.map(xr, yr)
    };

    let donor_stars = synth_donor(&ref_stars, W, H, 0.12, 202, truth);
    let visible = donor_stars.len();
    assert!(
        visible >= 65,
        "expected at least 65 in-frame stars, got {visible}"
    );
    let reference = make_report(W, H, ref_stars);
    let donor = make_report(W, H, donor_stars);

    let model = fit(&reference, &donor, base, &stop)
        .unwrap()
        .expect("expected radial distortion model");

    assert!(
        model.matches >= visible - 2,
        "matches={} visible={visible}",
        model.matches
    );
    assert!(model.rms < 0.25, "rms={}", model.rms);

    let max_err = eval_overlap_max_err(&model, W, H, W, H, 32.0, truth);
    assert!(max_err < 0.30, "max in-overlap grid error = {max_err}");

    // Ensure Model is Copy and identical after copying.
    let copy_model = model;
    assert_eq!(model.map(120.0, 950.0), copy_model.map(120.0, 950.0));
}

#[test]
fn recovers_donor_centered_shifted_radial_distortion() {
    let stop = AtomicBool::new(false);
    let ref_stars = uniform_ref_stars(W, H, 100, 303);
    let angle = -0.14f32;
    let base = Alignment {
        a: angle.cos(),
        b: angle.sin(),
        dx: 65.0,
        dy: -48.0,
        matches: 90,
        rms: 2.5,
    };
    let cx = 0.5 * (W as f32 - 1.0);
    let cy = 0.5 * (H as f32 - 1.0);
    let inv_s = 1.0 / (0.5 * (W as f32).hypot(H as f32));

    // Lens radial distortion centered on the donor optical axis after sky shift/rotation.
    let truth = |x: f32, y: f32| -> [f32; 2] {
        let [bx, by] = base.map(x, y);
        let u = (bx - cx) * inv_s;
        let v = (by - cy) * inv_s;
        let r2 = u * u + v * v;
        let factor = 0.011 * r2;
        [bx + (bx - cx) * factor, by + (by - cy) * factor]
    };

    let donor_stars = synth_donor(&ref_stars, W, H, 0.10, 404, truth);
    let reference = make_report(W, H, ref_stars);
    let donor = make_report(W, H, donor_stars);

    let model = fit(&reference, &donor, base, &stop)
        .unwrap()
        .expect("expected QuadRadial distortion model");

    assert!(model.matches >= 70, "matches={}", model.matches);
    assert!(model.rms < 0.25, "rms={}", model.rms);

    let max_err = eval_overlap_max_err(&model, W, H, W, H, 80.0, truth);
    assert!(max_err < 0.40, "max held-out grid error = {max_err}");
}

#[test]
fn recovers_quadratic_polynomial_distortion() {
    let stop = AtomicBool::new(false);
    let ref_stars = uniform_ref_stars(W, H, 85, 505);
    let cx = 0.5 * (W as f32 - 1.0);
    let cy = 0.5 * (H as f32 - 1.0);
    let inv_s = 1.0 / (0.5 * (W as f32).hypot(H as f32));
    let base = centered_alignment(cx, cy, 0.19, 1.0, -14.0, 31.0);

    // Quadratic projective / atmospheric-refraction-like distortion.
    let truth = |x: f32, y: f32| -> [f32; 2] {
        let [bx, by] = base.map(x, y);
        let u = (x - cx) * inv_s;
        let v = (y - cy) * inv_s;
        let dx = 0.4 - 1.2 * u + 0.7 * v + 4.5 * u * u - 3.2 * u * v + 1.8 * v * v;
        let dy = -0.3 + 0.9 * u + 1.4 * v - 2.1 * u * u + 3.8 * u * v - 4.0 * v * v;
        [bx + dx, by + dy]
    };

    let donor_stars = synth_donor(&ref_stars, W, H, 0.10, 606, truth);
    let visible = donor_stars.len();
    assert!(
        visible >= 70,
        "expected at least 70 in-frame stars, got {visible}"
    );
    let reference = make_report(W, H, ref_stars);
    let donor = make_report(W, H, donor_stars);

    let model = fit(&reference, &donor, base, &stop)
        .unwrap()
        .expect("expected quadratic distortion model");

    assert!(
        model.matches >= visible - 2,
        "matches={} visible={visible}",
        model.matches
    );
    assert!(model.rms < 0.25, "rms={}", model.rms);

    let max_err = eval_overlap_max_err(&model, W, H, W, H, 32.0, truth);
    assert!(max_err < 0.30, "max in-overlap grid error = {max_err}");
}

#[test]
fn recovers_general_cubic_polynomial_distortion() {
    let stop = AtomicBool::new(false);
    let ref_stars = uniform_ref_stars(W, H, 120, 707);
    let base = Alignment {
        a: 1.0,
        b: 0.0,
        dx: 6.0,
        dy: -9.0,
        matches: 110,
        rms: 3.0,
    };
    let cx = 0.5 * (W as f32 - 1.0);
    let cy = 0.5 * (H as f32 - 1.0);
    let inv_s = 1.0 / (0.5 * (W as f32).hypot(H as f32));

    // Asymmetric non-radial cubic distortion.
    let truth = |x: f32, y: f32| -> [f32; 2] {
        let [bx, by] = base.map(x, y);
        let u = (x - cx) * inv_s;
        let v = (y - cy) * inv_s;
        let dx = 2.0 * u * u - 1.5 * u * v + 6.5 * u * u * v - 4.0 * v * v * v;
        let dy = -1.8 * v * v + 2.2 * u * v - 5.5 * u * v * v + 3.5 * u * u * u;
        [bx + dx, by + dy]
    };

    let donor_stars = synth_donor(&ref_stars, W, H, 0.08, 808, truth);
    let reference = make_report(W, H, ref_stars);
    let donor = make_report(W, H, donor_stars);

    let model = fit(&reference, &donor, base, &stop)
        .unwrap()
        .expect("expected cubic distortion model");

    assert!(model.matches >= 100, "matches={}", model.matches);
    assert!(model.rms < 0.20, "rms={}", model.rms);

    let max_err = eval_overlap_max_err(&model, W, H, W, H, 32.0, truth);
    assert!(max_err < 0.30, "max in-overlap grid error = {max_err}");
}

#[test]
fn rejects_heavy_outliers_while_recovering_radial_distortion() {
    let stop = AtomicBool::new(false);
    let ref_stars = uniform_ref_stars(W, H, 100, 909);
    let base = Alignment {
        a: 0.996,
        b: 0.087,
        dx: 12.0,
        dy: -15.0,
        matches: 75,
        rms: 2.0,
    };
    let cx = 0.5 * (W as f32 - 1.0);
    let cy = 0.5 * (H as f32 - 1.0);
    let inv_s = 1.0 / (0.5 * (W as f32).hypot(H as f32));

    let truth = |x: f32, y: f32| -> [f32; 2] {
        let u = (x - cx) * inv_s;
        let v = (y - cy) * inv_s;
        let r2 = u * u + v * v;
        let radial = 1.0 + 0.013 * r2;
        base.map(cx + (x - cx) * radial, cy + (y - cy) * radial)
    };

    let mut rng = 1010u64;
    let mut donor_stars = Vec::new();
    let mut expected_inliers = 0usize;
    for (i, s) in ref_stars.iter().enumerate() {
        let [mut u, mut v] = truth(s.x, s.y);
        if i % 4 == 0 {
            // 25% gross outliers displaced by 8..18 px in random directions.
            let ang = rng_f32(&mut rng) * std::f32::consts::TAU;
            let mag = 8.0 + rng_f32(&mut rng) * 10.0;
            u += ang.cos() * mag;
            v += ang.sin() * mag;
        } else {
            u += rng_gauss(&mut rng) * 0.10;
            v += rng_gauss(&mut rng) * 0.10;
            if (0.0..W as f32).contains(&u) && (0.0..H as f32).contains(&v) {
                expected_inliers += 1;
            }
        }
        if (0.0..W as f32).contains(&u) && (0.0..H as f32).contains(&v) {
            donor_stars.push(make_star(u, v, s.flux));
        }
    }
    // Add extra unmatched spurious detections in donor.
    for _ in 0..25 {
        donor_stars.push(make_star(
            rng_f32(&mut rng) * (W as f32 - 2.0) + 1.0,
            rng_f32(&mut rng) * (H as f32 - 2.0) + 1.0,
            0.5,
        ));
    }

    let reference = make_report(W, H, ref_stars);
    let donor = make_report(W, H, donor_stars);

    let model = fit(&reference, &donor, base, &stop)
        .unwrap()
        .expect("expected robust distortion fit despite 25% outliers");

    assert!(
        model.matches >= expected_inliers - 4 && model.matches <= expected_inliers + 2,
        "matches={} expected~{}",
        model.matches,
        expected_inliers
    );
    assert!(model.rms < 0.25, "rms={}", model.rms);

    let max_err = eval_overlap_max_err(&model, W, H, W, H, 32.0, truth);
    assert!(max_err < 0.40, "max held-out grid error = {max_err}");
}

#[test]
fn returns_none_for_identity_noisy_similarity_and_similarity_with_outliers() {
    let stop = AtomicBool::new(false);
    let ref_stars = uniform_ref_stars(W, H, 90, 1111);
    let identity = Alignment {
        a: 1.0,
        b: 0.0,
        dx: 0.0,
        dy: 0.0,
        matches: 90,
        rms: 0.0,
    };

    // 1. Exact identity.
    let reference = make_report(W, H, ref_stars.clone());
    assert!(
        fit(&reference, &reference, identity, &stop)
            .unwrap()
            .is_none(),
        "exact identity must not trigger distortion refinement"
    );

    // 2. Pure similarity + realistic centroid noise.
    let base = Alignment {
        a: 0.992,
        b: -0.125,
        dx: 18.4,
        dy: 27.6,
        matches: 85,
        rms: 0.22,
    };
    let noisy_donor = make_report(
        W,
        H,
        synth_donor(&ref_stars, W, H, 0.16, 1212, |x, y| base.map(x, y)),
    );
    assert!(
        fit(&reference, &noisy_donor, base, &stop)
            .unwrap()
            .is_none(),
        "noisy similarity must not overfit"
    );

    // 3. Pure similarity + noise + 30% gross outliers.
    let mut rng = 1313u64;
    let mut outlier_stars = Vec::new();
    for (i, s) in ref_stars.iter().enumerate() {
        let [mut u, mut v] = base.map(s.x, s.y);
        if i % 10 < 3 {
            let ang = rng_f32(&mut rng) * std::f32::consts::TAU;
            let mag = 4.0 + rng_f32(&mut rng) * 12.0;
            u += ang.cos() * mag;
            v += ang.sin() * mag;
        } else {
            u += rng_gauss(&mut rng) * 0.14;
            v += rng_gauss(&mut rng) * 0.14;
        }
        if (0.0..W as f32).contains(&u) && (0.0..H as f32).contains(&v) {
            outlier_stars.push(make_star(u, v, s.flux));
        }
    }
    let outlier_donor = make_report(W, H, outlier_stars);
    assert!(
        fit(&reference, &outlier_donor, base, &stop)
            .unwrap()
            .is_none(),
        "outliers on pure similarity must not produce a false distortion model"
    );
}

#[test]
fn returns_none_for_too_few_clustered_collinear_or_unrelated_stars() {
    let stop = AtomicBool::new(false);
    let base = Alignment {
        a: 1.0,
        b: 0.0,
        dx: 0.0,
        dy: 0.0,
        matches: 10,
        rms: 2.0,
    };
    let cx = 0.5 * (W as f32 - 1.0);
    let cy = 0.5 * (H as f32 - 1.0);
    let inv_s = 1.0 / (0.5 * (W as f32).hypot(H as f32));
    let radial = |x: f32, y: f32| -> [f32; 2] {
        let u = (x - cx) * inv_s;
        let v = (y - cy) * inv_s;
        let r2 = u * u + v * v;
        let factor = 1.0 - 0.015 * r2;
        [cx + (x - cx) * factor, cy + (y - cy) * factor]
    };

    // 1. Too few stars (10 < 12).
    let few_ref = uniform_ref_stars(W, H, 10, 1414);
    let few_don = synth_donor(&few_ref, W, H, 0.0, 1415, radial);
    assert!(
        fit(
            &make_report(W, H, few_ref),
            &make_report(W, H, few_don),
            base,
            &stop
        )
        .unwrap()
        .is_none()
    );

    // 2. Clustered stars in a single 25% x 25% corner patch.
    let mut rng = 1515u64;
    let clustered_ref: Vec<Star> = (0..50)
        .map(|_| {
            make_star(
                40.0 + rng_f32(&mut rng) * (W as f32 * 0.25),
                40.0 + rng_f32(&mut rng) * (H as f32 * 0.25),
                1.0,
            )
        })
        .collect();
    let clustered_don = synth_donor(&clustered_ref, W, H, 0.0, 1516, radial);
    assert!(
        fit(
            &make_report(W, H, clustered_ref),
            &make_report(W, H, clustered_don),
            base,
            &stop
        )
        .unwrap()
        .is_none(),
        "clustered stars must be rejected"
    );

    // 3. Collinear stars along the main diagonal.
    let collinear_ref: Vec<Star> = (0..50)
        .map(|i| {
            let t = 0.05 + 0.90 * (i as f32 / 49.0);
            let jitter = (rng_f32(&mut rng) - 0.5) * 8.0;
            make_star(
                (t * W as f32 + jitter).clamp(20.0, W as f32 - 20.0),
                (t * H as f32 - jitter).clamp(20.0, H as f32 - 20.0),
                1.0,
            )
        })
        .collect();
    let collinear_don = synth_donor(&collinear_ref, W, H, 0.0, 1517, radial);
    assert!(
        fit(
            &make_report(W, H, collinear_ref),
            &make_report(W, H, collinear_don),
            base,
            &stop
        )
        .unwrap()
        .is_none(),
        "collinear stars must be rejected"
    );

    // 4. Unrelated random star fields.
    let field_a = make_report(W, H, uniform_ref_stars(W, H, 120, 1616));
    let field_b = make_report(W, H, uniform_ref_stars(W, H, 120, 1717));
    assert!(
        fit(&field_a, &field_b, base, &stop).unwrap().is_none(),
        "unrelated fields must not produce a distortion model"
    );
}

#[test]
fn handles_nightscape_upper_sky_only_without_foreground_blowup() {
    let stop = AtomicBool::new(false);
    let mut rng = 1818u64;
    let mut ref_stars = Vec::new();
    // Stars only in upper 55% of frame (bottom 45% is star-free landscape).
    while ref_stars.len() < 60 {
        let x = 24.0 + rng_f32(&mut rng) * (W as f32 - 48.0);
        let y = 24.0 + rng_f32(&mut rng) * (H as f32 * 0.55 - 36.0);
        if ref_stars
            .iter()
            .all(|s: &Star| (s.x - x).powi(2) + (s.y - y).powi(2) > 400.0)
        {
            ref_stars.push(make_star(x, y, 0.5 + rng_f32(&mut rng)));
        }
    }

    let base = Alignment {
        a: 1.0,
        b: 0.02,
        dx: 5.0,
        dy: -4.0,
        matches: 55,
        rms: 2.0,
    };
    let cx = 0.5 * (W as f32 - 1.0);
    let cy = 0.5 * (H as f32 - 1.0);
    let inv_s = 1.0 / (0.5 * (W as f32).hypot(H as f32));
    let truth = |x: f32, y: f32| -> [f32; 2] {
        let u = (x - cx) * inv_s;
        let v = (y - cy) * inv_s;
        let r2 = u * u + v * v;
        let factor = 1.0 - 0.012 * r2;
        base.map(cx + (x - cx) * factor, cy + (y - cy) * factor)
    };

    let donor_stars = synth_donor(&ref_stars, W, H, 0.10, 1819, truth);
    let model = fit(
        &make_report(W, H, ref_stars),
        &make_report(W, H, donor_stars),
        base,
        &stop,
    )
    .unwrap()
    .expect("nightscape with upper-sky radial distortion should refine cleanly");

    assert!(model.rms < 0.25, "rms={}", model.rms);
    // Even in the star-free bottom corners, mapping stays accurate and finite.
    let max_err = eval_overlap_max_err(&model, W, H, W, H, 32.0, truth);
    assert!(
        max_err < 0.60,
        "nightscape full-frame error too high: {max_err}"
    );
}

#[test]
fn integrates_with_blind_star_registration() {
    let stop = AtomicBool::new(false);
    let ref_stars = uniform_ref_stars(W, H, 90, 2020);
    let angle = 0.11f32;
    let (s, c) = angle.sin_cos();
    let cx = 0.5 * (W as f32 - 1.0);
    let cy = 0.5 * (H as f32 - 1.0);
    let inv_s = 1.0 / (0.5 * (W as f32).hypot(H as f32));

    // Moderate barrel distortion (~5 px at corners) small enough for blind
    // similarity registration to lock onto, yet large enough to benefit clearly.
    let truth = |x: f32, y: f32| -> [f32; 2] {
        let u = (x - cx) * inv_s;
        let v = (y - cy) * inv_s;
        let r2 = u * u + v * v;
        let factor = 1.0 - 0.006 * r2;
        let xr = cx + (x - cx) * factor;
        let yr = cy + (y - cy) * factor;
        [c * xr - s * yr + 75.0, s * xr + c * yr - 42.0]
    };

    let donor_stars = synth_donor(&ref_stars, W, H, 0.08, 2021, truth);
    let reference = make_report(W, H, ref_stars);
    let donor = make_report(W, H, donor_stars);

    let base = register(&reference, &donor, &stop).expect("blind registration should succeed");
    let model = fit(&reference, &donor, base, &stop)
        .unwrap()
        .expect("distortion refinement should improve on similarity registration");

    assert!(
        model.rms < base.rms * 0.45,
        "model.rms={} base.rms={}",
        model.rms,
        base.rms
    );
    let max_err = eval_overlap_max_err(&model, W, H, W, H, 40.0, truth);
    assert!(max_err < 0.30, "max_err={max_err}");
}

#[test]
fn validates_inputs_and_respects_cancellation() {
    let ref_stars = uniform_ref_stars(W, H, 40, 2121);
    let valid = make_report(W, H, ref_stars.clone());
    let base = Alignment {
        a: 1.0,
        b: 0.0,
        dx: 0.0,
        dy: 0.0,
        matches: 40,
        rms: 0.0,
    };

    // Cancelled immediately.
    let cancelled = AtomicBool::new(true);
    assert_eq!(
        fit(&valid, &valid, base, &cancelled).unwrap_err(),
        Error::Cancelled
    );

    let stop = AtomicBool::new(false);

    // Invalid report dimensions.
    let mut bad_dim = valid.clone();
    bad_dim.width = 0;
    assert_eq!(
        fit(&bad_dim, &valid, base, &stop).unwrap_err(),
        Error::InvalidCatalog
    );

    // Non-finite star coordinate.
    let mut nan_star = valid.clone();
    nan_star.stars[0].x = f32::NAN;
    assert_eq!(
        fit(&nan_star, &valid, base, &stop).unwrap_err(),
        Error::InvalidCatalog
    );

    // Out-of-bounds star coordinate.
    let mut oob_star = valid.clone();
    oob_star.stars[0].y = H as f32;
    assert_eq!(
        fit(&valid, &oob_star, base, &stop).unwrap_err(),
        Error::InvalidCatalog
    );

    // Oversized catalog (> MAX_STARS).
    let mut huge = valid.clone();
    huge.stars = vec![make_star(10.0, 10.0, 1.0); MAX_STARS + 1];
    assert_eq!(
        fit(&huge, &valid, base, &stop).unwrap_err(),
        Error::InvalidCatalog
    );

    // Invalid base alignment (NaN or zero scale).
    let nan_base = Alignment {
        a: f32::NAN,
        ..base
    };
    assert_eq!(
        fit(&valid, &valid, nan_base, &stop).unwrap_err(),
        Error::InvalidAlignment
    );
    let zero_base = Alignment {
        a: 0.0,
        b: 0.0,
        ..base
    };
    assert_eq!(
        fit(&valid, &valid, zero_base, &stop).unwrap_err(),
        Error::InvalidAlignment
    );
}

#[test]
fn handles_resolution_scale_mismatch_and_full_max_stars_catalog() {
    let stop = AtomicBool::new(false);
    let (rw, rh) = (3200u32, 2400u32);
    let (dw, dh) = (1600u32, 1200u32);
    let ref_stars = uniform_ref_stars(rw, rh, 90, 2222);
    let cx = 0.5 * (rw as f32 - 1.0);
    let cy = 0.5 * (rh as f32 - 1.0);
    let inv_s = 1.0 / (0.5 * (rw as f32).hypot(rh as f32));
    let base = Alignment {
        a: 0.5,
        b: 0.0,
        dx: 0.0,
        dy: 0.0,
        matches: 85,
        rms: 2.0,
    };
    let truth = |x: f32, y: f32| -> [f32; 2] {
        let u = (x - cx) * inv_s;
        let v = (y - cy) * inv_s;
        let factor = 1.0 - 0.012 * (u * u + v * v);
        base.map(cx + (x - cx) * factor, cy + (y - cy) * factor)
    };
    let donor_stars = synth_donor(&ref_stars, dw, dh, 0.08, 2223, truth);
    let model = fit(
        &make_report(rw, rh, ref_stars),
        &make_report(dw, dh, donor_stars),
        base,
        &stop,
    )
    .unwrap()
    .expect("expected scale-invariant radial distortion fit");
    assert!(model.rms < 0.20, "rms={}", model.rms);
    assert!(eval_overlap_max_err(&model, rw, rh, dw, dh, 64.0, truth) < 0.30);

    // Full MAX_STARS (1024) stress test with 15% outliers.
    let mut rng = 2323u64;
    let big_ref: Vec<Star> = (0..MAX_STARS)
        .map(|_| {
            make_star(
                24.0 + rng_f32(&mut rng) * (rw as f32 - 48.0),
                24.0 + rng_f32(&mut rng) * (rh as f32 - 48.0),
                0.2 + rng_f32(&mut rng),
            )
        })
        .collect();
    let big_base = Alignment {
        a: 1.0,
        b: 0.0,
        dx: 0.0,
        dy: 0.0,
        matches: 800,
        rms: 3.0,
    };
    let big_truth = |x: f32, y: f32| -> [f32; 2] {
        let u = (x - cx) * inv_s;
        let v = (y - cy) * inv_s;
        let factor = 1.0 - 0.010 * (u * u + v * v);
        [cx + (x - cx) * factor, cy + (y - cy) * factor]
    };
    let mut big_don = Vec::with_capacity(MAX_STARS);
    for (i, s) in big_ref.iter().enumerate() {
        let [mut u, mut v] = big_truth(s.x, s.y);
        if i % 7 == 0 {
            u = (u + 18.0).clamp(1.0, rw as f32 - 2.0);
            v = (v - 14.0).clamp(1.0, rh as f32 - 2.0);
        } else {
            u += rng_gauss(&mut rng) * 0.12;
            v += rng_gauss(&mut rng) * 0.12;
        }
        big_don.push(make_star(
            u.clamp(0.0, rw as f32 - 1.0),
            v.clamp(0.0, rh as f32 - 1.0),
            s.flux,
        ));
    }
    let big_model = fit(
        &make_report(rw, rh, big_ref),
        &make_report(rw, rh, big_don),
        big_base,
        &stop,
    )
    .unwrap()
    .expect("expected fit on 1024-star catalog");
    assert!(big_model.matches > 750, "matches={}", big_model.matches);
    assert!(big_model.rms < 0.30, "rms={}", big_model.rms);
    assert!(eval_overlap_max_err(&big_model, rw, rh, rw, rh, 64.0, big_truth) < 0.30);
}
