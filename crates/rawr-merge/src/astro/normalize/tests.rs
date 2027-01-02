use super::*;
use crate::astro::stars;

/// Deterministic Box-Muller pseudo-random Gaussian noise generator for tests.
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

    fn uniform(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 + 0.5) / ((1u64 << 24) as f32)
    }

    fn normal(&mut self) -> f32 {
        let u1 = self.uniform().max(1e-7);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

#[derive(Clone, Copy)]
struct SyntheticStar {
    x: f32,
    y: f32,
    peak: f32,
    color: [f32; 3],
    sigma: f32,
}

fn default_starfield(w: u32, h: u32) -> Vec<SyntheticStar> {
    let mut rng = Rng::new(42);
    let mut out = Vec::new();
    let wf = w as f32;
    let hf = h as f32;
    for i in 0..28 {
        let x = 28.0 + rng.uniform() * (wf - 56.0);
        let y = 28.0 + rng.uniform() * (hf - 56.0);
        // Keep stars well separated so synthetic PSF apertures don't blend.
        if out
            .iter()
            .any(|s: &SyntheticStar| (s.x - x).hypot(s.y - y) < 22.0)
        {
            continue;
        }
        let peak = 0.20 + 0.70 * ((i % 7) as f32 / 6.0);
        let tint = match i % 3 {
            0 => [1.0, 0.92, 0.85],
            1 => [0.85, 0.93, 1.0],
            _ => [1.0, 1.0, 0.98],
        };
        out.push(SyntheticStar {
            x,
            y,
            peak,
            color: tint,
            sigma: 1.4,
        });
    }
    out
}

#[derive(Clone, Copy)]
struct Scene {
    size: [u32; 2],
    bg: [f32; 3],
    transmission: f32,
    noise_sigma: f32,
    transform: Option<Alignment>,
    seed: u64,
}

fn render_starfield(scene: Scene, stars_list: &[SyntheticStar]) -> LinearFrame {
    let [w, h] = scene.size;
    let mut frame = LinearFrame::zeros(w, h);
    let mut rng = Rng::new(scene.seed);
    for px in &mut frame.rgb {
        *px = [
            (scene.bg[0] + scene.noise_sigma * rng.normal()).max(0.0),
            (scene.bg[1] + scene.noise_sigma * rng.normal()).max(0.0),
            (scene.bg[2] + scene.noise_sigma * rng.normal()).max(0.0),
        ];
    }

    let scale = scene
        .transform
        .map(|a| (a.a * a.a + a.b * a.b).sqrt())
        .unwrap_or(1.0);
    for s in stars_list {
        let [cx, cy] = scene
            .transform
            .map(|t| t.map(s.x, s.y))
            .unwrap_or([s.x, s.y]);
        let sigma = s.sigma * scale;
        let radius = (sigma * 4.5).ceil() as i32;
        let x0 = (cx.floor() as i32 - radius).max(0);
        let x1 = (cx.ceil() as i32 + radius).min(w as i32 - 1);
        let y0 = (cy.floor() as i32 - radius).max(0);
        let y1 = (cy.ceil() as i32 + radius).min(h as i32 - 1);
        if x0 > x1 || y0 > y1 {
            continue;
        }
        let inv_2s2 = 0.5 / (sigma * sigma);
        for y in y0..=y1 {
            let dy = y as f32 - cy;
            for x in x0..=x1 {
                let dx = x as f32 - cx;
                let g = (-(dx * dx + dy * dy) * inv_2s2).exp() * s.peak * scene.transmission;
                let idx = (y as usize) * (w as usize) + (x as usize);
                for c in 0..3 {
                    frame.rgb[idx][c] += g * s.color[c];
                }
            }
        }
    }
    frame
}

fn box_downsample_2x(frame: &LinearFrame) -> LinearFrame {
    let sw = (frame.width / 2).max(1);
    let sh = (frame.height / 2).max(1);
    let mut out = LinearFrame::zeros(sw, sh);
    let w = frame.width as usize;
    for y in 0..sh as usize {
        for x in 0..sw as usize {
            let mut sum = [0.0f32; 3];
            for dy in 0..2 {
                for dx in 0..2 {
                    let p = frame.rgb[(2 * y + dy) * w + (2 * x + dx)];
                    for c in 0..3 {
                        sum[c] += p[c] * 0.25;
                    }
                }
            }
            out.rgb[y * sw as usize + x] = sum;
        }
    }
    out
}

fn uniform_frame(w: u32, h: u32, rgb: [f32; 3]) -> LinearFrame {
    LinearFrame {
        width: w,
        height: h,
        rgb: vec![rgb; (w as usize) * (h as usize)],
    }
}

fn make_report(
    w: u32,
    h: u32,
    star_list: Vec<Star>,
    fwhm: f32,
    elongation: f32,
    background: f32,
    noise: f32,
) -> Report {
    Report {
        width: w,
        height: h,
        stars: star_list,
        fwhm,
        elongation,
        background,
        noise,
        quality: 0.8,
        streaks: Vec::new(),
    }
}

fn make_star(x: f32, y: f32, flux: f32) -> Star {
    Star {
        x,
        y,
        flux,
        fwhm: 3.0,
        elongation: 1.0,
    }
}

#[test]
fn default_and_apply_match_identity_and_preserve_signed_linear_values() {
    let id = Correction::default();
    assert_eq!(id.gain, 1.0);
    assert_eq!(id.offset, [0.0; 3]);
    assert_eq!(id.weight, 1.0);
    assert_eq!(id, Correction::IDENTITY);

    let corr = Correction {
        gain: 1.5,
        offset: [-0.05, 0.02, -0.01],
        weight: 0.75,
    };
    let out = corr.apply([0.02, -0.02, 0.10]);
    assert!((out[0] - (-0.02)).abs() < 1e-6);
    assert!((out[1] - (-0.01)).abs() < 1e-6);
    assert!((out[2] - 0.14).abs() < 1e-6);
}

#[test]
fn identity_returns_unit_gain_zero_offset_and_unit_weight() {
    let stop = AtomicBool::new(false);
    let field = default_starfield(320, 240);
    let frame = render_starfield(
        Scene {
            size: [320, 240],
            bg: [0.03, 0.02, 0.015],
            transmission: 1.0,
            noise_sigma: 0.0008,
            transform: None,
            seed: 7,
        },
        &field,
    );
    let report = stars::inspect(&frame, &stop).unwrap();
    assert!(report.stars.len() >= 10);

    let input = Input {
        image: &frame,
        report: &report,
    };
    let c_none = estimate(input, input, None, &[], &stop).unwrap();
    assert!((c_none.gain - 1.0).abs() < 1e-6);
    assert!(c_none.offset.iter().all(|v| v.abs() < 1e-6));
    assert!((c_none.weight - 1.0).abs() < 1e-6);

    let align_id = Alignment {
        a: 1.0,
        b: 0.0,
        dx: 0.0,
        dy: 0.0,
        matches: report.stars.len(),
        rms: 0.0,
    };
    let c_aligned = estimate(input, input, Some(&align_id), &[], &stop).unwrap();
    assert!((c_aligned.gain - 1.0).abs() < 1e-6);
    assert!(c_aligned.offset.iter().all(|v| v.abs() < 1e-6));
    assert!((c_aligned.weight - 1.0).abs() < 1e-6);
}

#[test]
fn variable_haze_matches_per_channel_background_gain_and_reduces_weight() {
    let stop = AtomicBool::new(false);
    let field = default_starfield(320, 240);
    let ref_bg = [0.020, 0.018, 0.014];
    let donor_bg = [0.075, 0.048, 0.026];
    let transmission = 0.62;
    let true_gain = 1.0 / transmission;

    let ref_full = render_starfield(
        Scene {
            size: [320, 240],
            bg: ref_bg,
            transmission: 1.0,
            noise_sigma: 0.0006,
            transform: None,
            seed: 11,
        },
        &field,
    );
    let donor_full = render_starfield(
        Scene {
            size: [320, 240],
            bg: donor_bg,
            transmission,
            noise_sigma: 0.0011,
            transform: None,
            seed: 19,
        },
        &field,
    );
    let ref_report = stars::inspect(&ref_full, &stop).unwrap();
    let donor_report = stars::inspect(&donor_full, &stop).unwrap();

    let ref_preview = box_downsample_2x(&ref_full);
    let donor_preview = box_downsample_2x(&donor_full);

    let corr = estimate(
        Input {
            image: &ref_preview,
            report: &ref_report,
        },
        Input {
            image: &donor_preview,
            report: &donor_report,
        },
        None,
        &[],
        &stop,
    )
    .unwrap();

    assert!(
        (corr.gain - true_gain).abs() < 0.08,
        "expected gain near {true_gain:.3}, got {:.3}",
        corr.gain
    );

    let matched_bg = corr.apply(donor_bg);
    for c in 0..3 {
        assert!(
            (matched_bg[c] - ref_bg[c]).abs() < 0.003,
            "channel {c} background mismatch: got {:.5}, expected {:.5}",
            matched_bg[c],
            ref_bg[c]
        );
    }

    // Hazy donor has both lower transmission and higher noise -> much lower weight.
    assert!(
        corr.weight < 0.35 && corr.weight >= MIN_WEIGHT,
        "expected hazy donor weight < 0.35, got {}",
        corr.weight
    );
}

#[test]
fn localized_cloud_patch_does_not_corrupt_clear_sky_normalization() {
    let stop = AtomicBool::new(false);
    let field = default_starfield(320, 240);
    let ref_bg = [0.02, 0.02, 0.02];
    let donor_bg = [0.04, 0.03, 0.022];

    let ref_frame = render_starfield(
        Scene {
            size: [320, 240],
            bg: ref_bg,
            transmission: 1.0,
            noise_sigma: 0.0005,
            transform: None,
            seed: 101,
        },
        &field,
    );
    let mut donor_frame = render_starfield(
        Scene {
            size: [320, 240],
            bg: donor_bg,
            transmission: 0.80,
            noise_sigma: 0.0005,
            transform: None,
            seed: 202,
        },
        &field,
    );

    // Inject a thick bright cloud over the rightmost 22% of the donor frame.
    for y in 0..240usize {
        for x in 250..320usize {
            let p = &mut donor_frame.rgb[y * 320 + x];
            p[0] = p[0] * 0.25 + 0.35;
            p[1] = p[1] * 0.25 + 0.32;
            p[2] = p[2] * 0.25 + 0.28;
        }
    }

    let ref_report = stars::inspect(&ref_frame, &stop).unwrap();
    let donor_report = stars::inspect(&donor_frame, &stop).unwrap();

    let corr = estimate(
        Input {
            image: &ref_frame,
            report: &ref_report,
        },
        Input {
            image: &donor_frame,
            report: &donor_report,
        },
        None,
        &[],
        &stop,
    )
    .unwrap();

    let expected_gain = 1.0 / 0.80;
    assert!(
        (corr.gain - expected_gain).abs() < 0.12,
        "expected gain near {expected_gain:.3}, got {:.3}",
        corr.gain
    );
    let matched_clear = corr.apply(donor_bg);
    for c in 0..3 {
        assert!(
            (matched_clear[c] - ref_bg[c]).abs() < 0.005,
            "clear sky ch {c} pulled by cloud patch: got {:.5}, expected {:.5}",
            matched_clear[c],
            ref_bg[c]
        );
    }
    assert!(corr.weight < 0.9);
}

#[test]
fn stars_with_changed_brightness_and_geometry_match_across_reduced_previews() {
    let stop = AtomicBool::new(false);
    let (w, h) = (400u32, 300u32);
    let field = default_starfield(w, h);
    let ref_bg = [0.015, 0.018, 0.022];
    let donor_bg = [0.045, 0.028, 0.030];
    let transmission = 0.55;
    let true_gain = 1.0 / transmission;

    // Rotation (8 deg), mild scale (1.03), and translation around image center.
    let angle = 8.0_f32.to_radians();
    let scale = 1.03_f32;
    let a = scale * angle.cos();
    let b = scale * angle.sin();
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;
    let shift_x = 14.0_f32;
    let shift_y = -11.0_f32;
    let geom = Alignment {
        a,
        b,
        dx: cx + shift_x - (a * cx - b * cy),
        dy: cy + shift_y - (b * cx + a * cy),
        matches: 0,
        rms: 0.0,
    };

    let ref_full = render_starfield(
        Scene {
            size: [w, h],
            bg: ref_bg,
            transmission: 1.0,
            noise_sigma: 0.0005,
            transform: None,
            seed: 303,
        },
        &field,
    );
    let donor_full = render_starfield(
        Scene {
            size: [w, h],
            bg: donor_bg,
            transmission,
            noise_sigma: 0.0005,
            transform: Some(geom),
            seed: 404,
        },
        &field,
    );

    let ref_report = stars::inspect(&ref_full, &stop).unwrap();
    let donor_report = stars::inspect(&donor_full, &stop).unwrap();
    let solved = stars::register(&ref_report, &donor_report, &stop).unwrap();

    // Pass 2x reduced previews while reports and alignment stay in original 400x300 coords.
    let ref_preview = box_downsample_2x(&ref_full);
    let donor_preview = box_downsample_2x(&donor_full);

    let corr = estimate(
        Input {
            image: &ref_preview,
            report: &ref_report,
        },
        Input {
            image: &donor_preview,
            report: &donor_report,
        },
        Some(&solved),
        &[],
        &stop,
    )
    .unwrap();

    assert!(
        (corr.gain - true_gain).abs() < 0.12,
        "expected gain near {true_gain:.3}, got {:.3}",
        corr.gain
    );
    let matched_bg = corr.apply(donor_bg);
    for c in 0..3 {
        assert!(
            (matched_bg[c] - ref_bg[c]).abs() < 0.003,
            "channel {c} mismatch under rotated/scaled geometry: got {:.5}, expected {:.5}",
            matched_bg[c],
            ref_bg[c]
        );
    }
    assert!(corr.weight < 0.6 && corr.weight >= MIN_WEIGHT);
}

#[test]
fn clipped_and_outlier_stars_do_not_bias_scalar_gain() {
    let stop = AtomicBool::new(false);
    let mut ref_stars = Vec::new();
    let mut donor_stars = Vec::new();
    let true_gain = 1.75_f32;

    for i in 0..12 {
        let x = 40.0 + (i as f32) * 35.0;
        let y = 60.0 + ((i % 4) as f32) * 55.0;
        let flux = 5.0 + (i as f32) * 1.5;
        ref_stars.push(make_star(x, y, flux));
        donor_stars.push(make_star(x + 0.3, y - 0.2, flux / true_gain));
    }
    // Add 3 bad stars: clipped core (ratio 1.0), cosmic ray hit (ratio 0.2), dimmed (ratio 6.0).
    ref_stars.push(make_star(500.0, 100.0, 80.0));
    donor_stars.push(make_star(500.0, 100.0, 80.0));
    ref_stars.push(make_star(540.0, 150.0, 6.0));
    donor_stars.push(make_star(540.0, 150.0, 30.0));
    ref_stars.push(make_star(580.0, 200.0, 18.0));
    donor_stars.push(make_star(580.0, 200.0, 3.0));

    let ref_img = uniform_frame(64, 48, [0.02, 0.02, 0.02]);
    let donor_img = uniform_frame(64, 48, [0.03, 0.025, 0.02]);
    let ref_rep = make_report(640, 480, ref_stars, 3.0, 1.0, 0.02, 0.001);
    let donor_rep = make_report(640, 480, donor_stars, 3.0, 1.0, 0.025, 0.001);

    let corr = estimate(
        Input {
            image: &ref_img,
            report: &ref_rep,
        },
        Input {
            image: &donor_img,
            report: &donor_rep,
        },
        None,
        &[],
        &stop,
    )
    .unwrap();

    assert!(
        (corr.gain - true_gain).abs() < 0.03,
        "outliers biased gain: expected {true_gain}, got {}",
        corr.gain
    );
}

#[test]
fn missing_or_incoherent_star_matches_fall_back_safely_to_unit_gain() {
    let stop = AtomicBool::new(false);
    let ref_img = uniform_frame(48, 48, [0.02, 0.03, 0.04]);
    let donor_img = uniform_frame(48, 48, [0.07, 0.05, 0.09]);

    let ref_stars: Vec<Star> = (0..10)
        .map(|i| make_star(30.0 + i as f32 * 25.0, 40.0 + (i % 3) as f32 * 40.0, 10.0))
        .collect();
    let ref_rep = make_report(320, 240, ref_stars.clone(), 3.0, 1.0, 0.03, 0.001);

    // Case A: zero stars detected in donor (e.g. thick cloud).
    let empty_donor_rep = make_report(320, 240, Vec::new(), 0.0, 1.0, 0.06, 0.001);
    let corr_empty = estimate(
        Input {
            image: &ref_img,
            report: &ref_rep,
        },
        Input {
            image: &donor_img,
            report: &empty_donor_rep,
        },
        None,
        &[],
        &stop,
    )
    .unwrap();
    assert_eq!(corr_empty.gain, 1.0);
    assert!((corr_empty.offset[0] - (-0.05)).abs() < 1e-5);
    assert!((corr_empty.offset[1] - (-0.02)).abs() < 1e-5);
    assert!((corr_empty.offset[2] - (-0.05)).abs() < 1e-5);
    assert!(corr_empty.weight < 0.3 && corr_empty.weight >= MIN_WEIGHT);

    // Case B: completely incoherent random flux ratios across matched positions.
    let wild_ratios = [0.12_f32, 0.35, 1.0, 2.8, 7.5, 0.2, 4.9, 0.6, 9.0, 0.08];
    let wild_donor_stars: Vec<Star> = ref_stars
        .iter()
        .zip(wild_ratios)
        .map(|(s, r)| make_star(s.x, s.y, s.flux / r))
        .collect();
    let wild_rep = make_report(320, 240, wild_donor_stars, 3.0, 1.0, 0.06, 0.001);
    let corr_wild = estimate(
        Input {
            image: &ref_img,
            report: &ref_rep,
        },
        Input {
            image: &donor_img,
            report: &wild_rep,
        },
        None,
        &[],
        &stop,
    )
    .unwrap();
    assert_eq!(corr_wild.gain, 1.0);
}

#[test]
fn weights_respond_properly_to_noise_focus_trailing_transparency_and_bounds() {
    let stop = AtomicBool::new(false);
    let img = uniform_frame(48, 48, [0.02, 0.02, 0.02]);
    let stars_vec: Vec<Star> = (0..12)
        .map(|i| make_star(20.0 + i as f32 * 20.0, 40.0 + (i % 3) as f32 * 50.0, 12.0))
        .collect();
    let base_rep = make_report(320, 240, stars_vec.clone(), 3.0, 1.0, 0.02, 0.001);
    let base = Input {
        image: &img,
        report: &base_rep,
    };

    // Higher noise reduces weight; lower noise increases weight.
    let noisy_rep = make_report(320, 240, stars_vec.clone(), 3.0, 1.0, 0.02, 0.002);
    let clean_rep = make_report(320, 240, stars_vec.clone(), 3.0, 1.0, 0.02, 0.0006);
    let w_noisy = estimate(
        base,
        Input {
            image: &img,
            report: &noisy_rep,
        },
        None,
        &[],
        &stop,
    )
    .unwrap()
    .weight;
    let w_clean = estimate(
        base,
        Input {
            image: &img,
            report: &clean_rep,
        },
        None,
        &[],
        &stop,
    )
    .unwrap()
    .weight;
    assert!(w_noisy < 0.35, "noisy weight should drop, got {w_noisy}");
    assert!(
        w_clean > 1.8 && w_clean <= MAX_WEIGHT,
        "clean weight got {w_clean}"
    );

    // Soft focus and trailing reduce weight; sharper focus increases weight.
    let soft_rep = make_report(320, 240, stars_vec.clone(), 6.0, 1.0, 0.02, 0.001);
    let sharp_rep = make_report(320, 240, stars_vec.clone(), 2.2, 1.0, 0.02, 0.001);
    let trailed_rep = make_report(320, 240, stars_vec.clone(), 3.0, 2.0, 0.02, 0.001);
    let w_soft = estimate(
        base,
        Input {
            image: &img,
            report: &soft_rep,
        },
        None,
        &[],
        &stop,
    )
    .unwrap()
    .weight;
    let w_sharp = estimate(
        base,
        Input {
            image: &img,
            report: &sharp_rep,
        },
        None,
        &[],
        &stop,
    )
    .unwrap()
    .weight;
    let w_trailed = estimate(
        base,
        Input {
            image: &img,
            report: &trailed_rep,
        },
        None,
        &[],
        &stop,
    )
    .unwrap()
    .weight;
    assert!(w_soft < 0.45, "soft weight got {w_soft}");
    assert!(w_sharp > 1.3, "sharp weight got {w_sharp}");
    assert!(w_trailed < 0.45, "trailed weight got {w_trailed}");

    // Unequal transparency even on noiseless frames adjusts weight properly.
    let zero_noise_ref = make_report(320, 240, stars_vec.clone(), 3.0, 1.0, 0.02, 0.0);
    let dim_stars: Vec<Star> = stars_vec
        .iter()
        .map(|s| make_star(s.x, s.y, s.flux * 0.5))
        .collect();
    let dim_rep = make_report(320, 240, dim_stars, 3.0, 1.0, 0.02, 0.0);
    let c_dim = estimate(
        Input {
            image: &img,
            report: &zero_noise_ref,
        },
        Input {
            image: &img,
            report: &dim_rep,
        },
        None,
        &[],
        &stop,
    )
    .unwrap();
    assert!((c_dim.gain - 2.0).abs() < 1e-3);
    assert!(c_dim.weight < 0.4);

    // Extreme cases remain strictly bounded.
    let awful_rep = make_report(320, 240, Vec::new(), 18.0, 4.0, 0.5, 0.1);
    let w_awful = estimate(
        base,
        Input {
            image: &img,
            report: &awful_rep,
        },
        None,
        &[],
        &stop,
    )
    .unwrap()
    .weight;
    assert_eq!(w_awful, MIN_WEIGHT);

    let super_rep = make_report(320, 240, stars_vec, 1.0, 1.0, 0.01, 0.00005);
    let w_super = estimate(
        base,
        Input {
            image: &img,
            report: &super_rep,
        },
        None,
        &[],
        &stop,
    )
    .unwrap()
    .weight;
    assert_eq!(w_super, MAX_WEIGHT);
}

#[test]
fn foreground_mask_excludes_ground_brightness_noise_and_streetlights() {
    let stop = AtomicBool::new(false);
    let (w, h) = (120u32, 100u32);
    let horizon = 50usize;

    let mut sky = vec![0u8; (w * h) as usize];
    for y in 0..horizon {
        for x in 0..w as usize {
            sky[y * w as usize + x] = 255;
        }
    }

    let ref_sky_bg = [0.02, 0.025, 0.03];
    let donor_sky_bg = [0.05, 0.04, 0.035];
    let mut ref_img = LinearFrame::zeros(w, h);
    let mut donor_img = LinearFrame::zeros(w, h);
    let mut rng_r = Rng::new(77);
    let mut rng_d = Rng::new(88);

    for y in 0..h as usize {
        for x in 0..w as usize {
            let i = y * w as usize + x;
            if y < horizon {
                ref_img.rgb[i] = [
                    ref_sky_bg[0] + 0.0005 * rng_r.normal(),
                    ref_sky_bg[1] + 0.0005 * rng_r.normal(),
                    ref_sky_bg[2] + 0.0005 * rng_r.normal(),
                ];
                donor_img.rgb[i] = [
                    donor_sky_bg[0] + 0.0005 * rng_d.normal(),
                    donor_sky_bg[1] + 0.0005 * rng_d.normal(),
                    donor_sky_bg[2] + 0.0005 * rng_d.normal(),
                ];
            } else {
                // Ground: reference is dim, donor has huge car headlights + extreme noise!
                ref_img.rgb[i] = [0.08, 0.06, 0.04];
                donor_img.rgb[i] = [
                    2.5 + 0.4 * rng_d.normal(),
                    1.8 + 0.4 * rng_d.normal(),
                    0.9 + 0.4 * rng_d.normal(),
                ];
            }
        }
    }

    // 8 true sky stars (gain = 1.4) + 12 bright ground streetlights (bogus ratio 0.1!).
    let true_gain = 1.4_f32;
    let mut ref_stars = Vec::new();
    let mut donor_stars = Vec::new();
    for i in 0..8 {
        let x = 15.0 + i as f32 * 13.0;
        let y = 10.0 + (i % 3) as f32 * 12.0;
        ref_stars.push(make_star(x, y, 10.0));
        donor_stars.push(make_star(x, y + 6.0, 10.0 / true_gain));
    }
    for i in 0..12 {
        let x = 10.0 + i as f32 * 9.0;
        let y = 62.0 + (i % 3) as f32 * 10.0;
        ref_stars.push(make_star(x, y, 50.0));
        donor_stars.push(make_star(x, y + 6.0, 500.0));
    }

    // Alignment shifts sky down by +6 px (near horizon, sky moves behind ridge!).
    let align = Alignment {
        a: 1.0,
        b: 0.0,
        dx: 0.0,
        dy: 6.0,
        matches: 8,
        rms: 0.0,
    };

    // Intentionally give corrupted report.noise from textured ground to verify
    // sky-masked preview noise takes precedence when sky mask is present.
    let ref_rep = make_report(w, h, ref_stars, 3.0, 1.0, 0.05, 0.001);
    let donor_rep = make_report(w, h, donor_stars, 3.0, 1.0, 1.5, 0.50);

    let corr = estimate(
        Input {
            image: &ref_img,
            report: &ref_rep,
        },
        Input {
            image: &donor_img,
            report: &donor_rep,
        },
        Some(&align),
        &sky,
        &stop,
    )
    .unwrap();

    assert!(
        (corr.gain - true_gain).abs() < 0.02,
        "streetlights leaked into gain: expected {true_gain}, got {}",
        corr.gain
    );
    let matched_sky = corr.apply(donor_sky_bg);
    for c in 0..3 {
        assert!(
            (matched_sky[c] - ref_sky_bg[c]).abs() < 0.002,
            "ground leaked into sky offset ch {c}: got {:.5}, expected {:.5}",
            matched_sky[c],
            ref_sky_bg[c]
        );
    }
    // Since sky noise is equal and gain = 1.4, weight should be around 1 / 1.4^2 ~ 0.51,
    // NOT crushed to MIN_WEIGHT by the noisy ground report.noise = 0.50!
    assert!(
        (corr.weight - 0.51).abs() < 0.15,
        "ground noise leaked into weight: got {}",
        corr.weight
    );

    // All-ground mask safely returns identity without NaN or error.
    let all_ground = vec![0u8; (w * h) as usize];
    let corr_ground = estimate(
        Input {
            image: &ref_img,
            report: &ref_rep,
        },
        Input {
            image: &donor_img,
            report: &donor_rep,
        },
        Some(&align),
        &all_ground,
        &stop,
    )
    .unwrap();
    assert_eq!(corr_ground, Correction::IDENTITY);
}

#[test]
fn small_sky_window_triggers_dense_fallback_sampling() {
    let stop = AtomicBool::new(false);
    let (w, h) = (256u32, 256u32);
    let mut sky = vec![0u8; (w * h) as usize];
    // Small 20x20 sky opening in a large image.
    for y in 10..30usize {
        for x in 100..120usize {
            sky[y * w as usize + x] = 255;
        }
    }
    let ref_img = uniform_frame(w, h, [0.02, 0.03, 0.04]);
    let mut donor_img = uniform_frame(w, h, [5.0, 5.0, 5.0]);
    for y in 10..30usize {
        for x in 100..120usize {
            donor_img.rgb[y * w as usize + x] = [0.06, 0.05, 0.09];
        }
    }
    let rep = make_report(w, h, Vec::new(), 0.0, 1.0, 0.0, 0.0);
    let corr = estimate(
        Input {
            image: &ref_img,
            report: &rep,
        },
        Input {
            image: &donor_img,
            report: &rep,
        },
        None,
        &sky,
        &stop,
    )
    .unwrap();
    assert_eq!(corr.gain, 1.0);
    assert!((corr.offset[0] - (-0.04)).abs() < 1e-5);
    assert!((corr.offset[1] - (-0.02)).abs() < 1e-5);
    assert!((corr.offset[2] - (-0.05)).abs() < 1e-5);
}

#[test]
fn poor_data_signed_negative_nans_and_tiny_frames_stay_safe() {
    let stop = AtomicBool::new(false);

    // All-zero black frames.
    let zero_img = LinearFrame::zeros(32, 32);
    let empty_rep = make_report(32, 32, Vec::new(), 0.0, 1.0, 0.0, 0.0);
    let c_zero = estimate(
        Input {
            image: &zero_img,
            report: &empty_rep,
        },
        Input {
            image: &zero_img,
            report: &empty_rep,
        },
        None,
        &[],
        &stop,
    )
    .unwrap();
    assert_eq!(c_zero, Correction::IDENTITY);

    // Signed negative calibrated pixels + scattered NaN/Inf + corrupt report fields.
    let mut ref_neg = uniform_frame(32, 32, [-0.008, -0.004, 0.002]);
    let mut donor_neg = uniform_frame(32, 32, [-0.002, 0.006, -0.005]);
    ref_neg.rgb[0] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    donor_neg.rgb[1] = [f32::NAN, 0.0, f32::INFINITY];
    let bad_star = Star {
        x: f32::NAN,
        y: -5.0,
        flux: f32::INFINITY,
        fwhm: -1.0,
        elongation: f32::NAN,
    };
    let bad_rep = make_report(32, 32, vec![bad_star], f32::NAN, f32::NAN, f32::NAN, -1.0);
    let c_neg = estimate(
        Input {
            image: &ref_neg,
            report: &bad_rep,
        },
        Input {
            image: &donor_neg,
            report: &bad_rep,
        },
        None,
        &[],
        &stop,
    )
    .unwrap();
    assert!(c_neg.gain.is_finite() && c_neg.weight.is_finite());
    assert!(c_neg.offset.iter().all(|v| v.is_finite()));
    assert!((c_neg.offset[0] - (-0.006)).abs() < 1e-5);
    assert!((c_neg.offset[1] - (-0.010)).abs() < 1e-5);
    assert!((c_neg.offset[2] - 0.007).abs() < 1e-5);

    // Tiny 1x1 frame.
    let tiny_ref = uniform_frame(1, 1, [0.02, 0.03, 0.04]);
    let tiny_donor = uniform_frame(1, 1, [0.05, 0.04, 0.03]);
    let tiny_rep = make_report(1, 1, Vec::new(), 0.0, 1.0, 0.0, 0.0);
    let c_tiny = estimate(
        Input {
            image: &tiny_ref,
            report: &tiny_rep,
        },
        Input {
            image: &tiny_donor,
            report: &tiny_rep,
        },
        None,
        &[],
        &stop,
    )
    .unwrap();
    assert!((c_tiny.offset[0] - (-0.03)).abs() < 1e-5);
    assert!((c_tiny.offset[1] - (-0.01)).abs() < 1e-5);
    assert!((c_tiny.offset[2] - 0.01).abs() < 1e-5);
}

#[test]
fn cancellation_and_validation_errors_are_typed() {
    let img = uniform_frame(16, 16, [0.02; 3]);
    let rep = make_report(16, 16, Vec::new(), 0.0, 1.0, 0.0, 0.0);
    let valid = Input {
        image: &img,
        report: &rep,
    };

    // Cancellation.
    let cancelled = AtomicBool::new(true);
    assert_eq!(
        estimate(valid, valid, None, &[], &cancelled),
        Err(Error::Cancelled)
    );

    let stop = AtomicBool::new(false);

    // Dimension mismatch.
    let other_img = uniform_frame(16, 12, [0.02; 3]);
    assert!(matches!(
        estimate(
            valid,
            Input {
                image: &other_img,
                report: &rep
            },
            None,
            &[],
            &stop
        ),
        Err(Error::DimensionMismatch { .. })
    ));

    // Zero dimensions.
    let zero_dim = LinearFrame {
        width: 0,
        height: 16,
        rgb: Vec::new(),
    };
    assert!(matches!(
        estimate(
            Input {
                image: &zero_dim,
                report: &rep
            },
            valid,
            None,
            &[],
            &stop
        ),
        Err(Error::InvalidDimensions { .. })
    ));

    // Bad pixel buffer length.
    let bad_buf = LinearFrame {
        width: 16,
        height: 16,
        rgb: vec![[0.0; 3]; 10],
    };
    assert!(matches!(
        estimate(
            valid,
            Input {
                image: &bad_buf,
                report: &rep
            },
            None,
            &[],
            &stop
        ),
        Err(Error::InvalidPixelBuffer { .. })
    ));

    // Bad sky mask length.
    assert!(matches!(
        estimate(valid, valid, None, &[255; 10], &stop),
        Err(Error::InvalidSkyMask {
            expected: 256,
            actual: 10
        })
    ));

    // Bad report dimensions.
    let bad_rep = make_report(0, 16, Vec::new(), 0.0, 1.0, 0.0, 0.0);
    assert!(matches!(
        estimate(
            valid,
            Input {
                image: &img,
                report: &bad_rep
            },
            None,
            &[],
            &stop
        ),
        Err(Error::InvalidReport { .. })
    ));

    // Singular and non-finite alignments.
    let singular = Alignment {
        a: 0.0,
        b: 0.0,
        dx: 0.0,
        dy: 0.0,
        matches: 0,
        rms: 0.0,
    };
    assert_eq!(
        estimate(valid, valid, Some(&singular), &[], &stop),
        Err(Error::InvalidAlignment)
    );
    let nan_align = Alignment {
        a: 1.0,
        b: f32::NAN,
        dx: 0.0,
        dy: 0.0,
        matches: 0,
        rms: 0.0,
    };
    assert_eq!(
        estimate(valid, valid, Some(&nan_align), &[], &stop),
        Err(Error::InvalidAlignment)
    );
}

#[test]
fn swapping_reference_and_donor_is_photometrically_reciprocal() {
    let stop = AtomicBool::new(false);
    let stars_a: Vec<Star> = (0..10)
        .map(|i| make_star(30.0 + i as f32 * 25.0, 40.0 + (i % 3) as f32 * 50.0, 15.0))
        .collect();
    let stars_b: Vec<Star> = stars_a
        .iter()
        .map(|s| make_star(s.x, s.y, s.flux * 0.80))
        .collect();
    let img_a = uniform_frame(48, 48, [0.02, 0.03, 0.04]);
    let img_b = uniform_frame(48, 48, [0.05, 0.04, 0.03]);
    let rep_a = make_report(320, 240, stars_a, 2.8, 1.05, 0.03, 0.0008);
    let rep_b = make_report(320, 240, stars_b, 3.2, 1.15, 0.04, 0.00095);

    let a = Input {
        image: &img_a,
        report: &rep_a,
    };
    let b = Input {
        image: &img_b,
        report: &rep_b,
    };

    let ab = estimate(a, b, None, &[], &stop).unwrap();
    let ba = estimate(b, a, None, &[], &stop).unwrap();

    assert!((ab.gain * ba.gain - 1.0).abs() < 1e-4);
    assert!((ab.weight * ba.weight - 1.0).abs() < 1e-4);
    let roundtrip = ab.apply(ba.apply([0.12, 0.25, 0.07]));
    assert!((roundtrip[0] - 0.12).abs() < 1e-4);
    assert!((roundtrip[1] - 0.25).abs() < 1e-4);
    assert!((roundtrip[2] - 0.07).abs() < 1e-4);
}

#[test]
fn non_overlapping_alignment_falls_back_to_unpaired_sky_background() {
    let stop = AtomicBool::new(false);
    let ref_img = uniform_frame(32, 32, [0.02, 0.03, 0.04]);
    let donor_img = uniform_frame(32, 32, [0.06, 0.04, 0.02]);
    let rep = make_report(320, 320, Vec::new(), 0.0, 1.0, 0.03, 0.001);
    let far_shift = Alignment {
        a: 1.0,
        b: 0.0,
        dx: 500.0,
        dy: 0.0,
        matches: 0,
        rms: 0.0,
    };
    let corr = estimate(
        Input {
            image: &ref_img,
            report: &rep,
        },
        Input {
            image: &donor_img,
            report: &rep,
        },
        Some(&far_shift),
        &[],
        &stop,
    )
    .unwrap();
    assert_eq!(corr.gain, 1.0);
    assert!((corr.offset[0] - (-0.04)).abs() < 1e-5);
    assert!((corr.offset[1] - (-0.01)).abs() < 1e-5);
    assert!((corr.offset[2] - 0.02).abs() < 1e-5);
}

#[test]
fn sparse_two_star_matching_accepts_consistent_and_rejects_conflicting_pairs() {
    let stop = AtomicBool::new(false);
    let img = uniform_frame(32, 32, [0.02; 3]);
    let ref_stars = vec![make_star(40.0, 40.0, 12.0), make_star(120.0, 90.0, 18.0)];
    let consistent_donor = vec![
        make_star(40.0, 40.0, 12.0 / 1.6),
        make_star(120.0, 90.0, 18.0 / 1.6),
    ];
    let conflicting_donor = vec![
        make_star(40.0, 40.0, 12.0 / 0.5),
        make_star(120.0, 90.0, 18.0 / 3.0),
    ];

    let ref_rep = make_report(200, 160, ref_stars, 3.0, 1.0, 0.02, 0.001);
    let good_rep = make_report(200, 160, consistent_donor, 3.0, 1.0, 0.02, 0.001);
    let bad_rep = make_report(200, 160, conflicting_donor, 3.0, 1.0, 0.02, 0.001);

    let c_good = estimate(
        Input {
            image: &img,
            report: &ref_rep,
        },
        Input {
            image: &img,
            report: &good_rep,
        },
        None,
        &[],
        &stop,
    )
    .unwrap();
    assert!((c_good.gain - 1.6).abs() < 1e-3);

    let c_bad = estimate(
        Input {
            image: &img,
            report: &ref_rep,
        },
        Input {
            image: &img,
            report: &bad_rep,
        },
        None,
        &[],
        &stop,
    )
    .unwrap();
    assert_eq!(c_bad.gain, 1.0);
}
