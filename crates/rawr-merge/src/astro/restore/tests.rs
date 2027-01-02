use super::*;
use crate::astro::stars;
use std::sync::atomic::AtomicUsize;

/// Deterministic Box-Muller pseudo-random Gaussian generator for tests.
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
    peak: [f32; 3],
    fwhm: f32,
}

fn noisy_background(w: u32, h: u32, bg: [f32; 3], noise_sigma: f32, seed: u64) -> LinearFrame {
    let mut frame = LinearFrame::zeros(w, h);
    let mut rng = Rng::new(seed);
    for px in &mut frame.rgb {
        *px = [
            bg[0] + noise_sigma * rng.normal(),
            bg[1] + noise_sigma * rng.normal(),
            bg[2] + noise_sigma * rng.normal(),
        ];
    }
    frame
}

fn add_star(frame: &mut LinearFrame, star: SyntheticStar) {
    let w = frame.width as i32;
    let h = frame.height as i32;
    let sigma = star.fwhm * FWHM_TO_SIGMA;
    let radius = (sigma * 5.0).ceil() as i32;
    let x0 = (star.x.floor() as i32 - radius).max(0);
    let x1 = (star.x.ceil() as i32 + radius).min(w - 1);
    let y0 = (star.y.floor() as i32 - radius).max(0);
    let y1 = (star.y.ceil() as i32 + radius).min(h - 1);
    let inv_2s2 = 0.5 / (sigma * sigma);
    for y in y0..=y1 {
        let dy = y as f32 - star.y;
        for x in x0..=x1 {
            let dx = x as f32 - star.x;
            let g = (-(dx * dx + dy * dy) * inv_2s2).exp();
            let px = &mut frame.rgb[(y as usize) * (w as usize) + (x as usize)];
            for c in 0..3 {
                px[c] += g * star.peak[c];
            }
        }
    }
}

struct StarMetrics {
    peak_luma: f32,
    flux_luma: f32,
    flux_rgb: [f32; 3],
    fwhm: f32,
}

fn measure_star(frame: &LinearFrame, cx: f32, cy: f32, radius: i32, bg: [f32; 3]) -> StarMetrics {
    let w = frame.width as usize;
    let bg_l = signed_luminance(bg);
    let icx = cx.round() as i32;
    let icy = cy.round() as i32;
    let mut peak_luma = 0.0f32;
    let mut flux_luma = 0.0f64;
    let mut flux_rgb = [0.0f64; 3];
    let mut m_r2 = 0.0f64;
    let mut m_w = 0.0f64;

    for dy in -radius..=radius {
        let y = (icy + dy).clamp(0, frame.height as i32 - 1) as usize;
        for dx in -radius..=radius {
            let r2 = dx * dx + dy * dy;
            if r2 > radius * radius {
                continue;
            }
            let x = (icx + dx).clamp(0, frame.width as i32 - 1) as usize;
            let rgb = frame.rgb[y * w + x];
            let dl = signed_luminance(rgb) - bg_l;
            if dl > peak_luma {
                peak_luma = dl;
            }
            flux_luma += f64::from(dl);
            for c in 0..3 {
                flux_rgb[c] += f64::from(rgb[c] - bg[c]);
            }
            if dl > 0.0 {
                let dxf = x as f64 - f64::from(cx);
                let dyf = y as f64 - f64::from(cy);
                m_w += f64::from(dl);
                m_r2 += f64::from(dl) * (dxf * dxf + dyf * dyf);
            }
        }
    }

    let fwhm = if m_w > 0.0 {
        // For circular 2D Gaussian: E[r^2] = 2 * sigma^2, FWHM = sigma / FWHM_TO_SIGMA.
        let sigma = (0.5 * m_r2 / m_w).sqrt() as f32;
        sigma / FWHM_TO_SIGMA
    } else {
        0.0
    };

    StarMetrics {
        peak_luma,
        flux_luma: flux_luma as f32,
        flux_rgb: flux_rgb.map(|v| v as f32),
        fwhm,
    }
}

fn region_stats(
    frame: &LinearFrame,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
) -> ([f32; 3], f32, [f32; 3]) {
    let w = frame.width as usize;
    let mut sum = [0.0f64; 3];
    let mut count = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let p = frame.rgb[y * w + x];
            for c in 0..3 {
                sum[c] += f64::from(p[c]);
            }
            count += 1;
        }
    }
    let mean = sum.map(|s| (s / count as f64) as f32);
    let mean_l = signed_luminance(mean);
    let mut var_rgb = [0.0f64; 3];
    let mut var_l = 0.0f64;
    for y in y0..y1 {
        for x in x0..x1 {
            let p = frame.rgb[y * w + x];
            for c in 0..3 {
                let d = f64::from(p[c] - mean[c]);
                var_rgb[c] += d * d;
            }
            let dl = f64::from(signed_luminance(p) - mean_l);
            var_l += dl * dl;
        }
    }
    let inv = (count as f64).recip();
    (
        mean,
        (var_l * inv).sqrt() as f32,
        var_rgb.map(|v| (v * inv).sqrt() as f32),
    )
}

fn assert_all_finite(frame: &LinearFrame) {
    for (idx, px) in frame.rgb.iter().enumerate() {
        for (c, &v) in px.iter().enumerate() {
            assert!(
                v.is_finite() && v.abs() <= MAX_ABS_SAMPLE,
                "non-finite or out-of-range value at pixel {idx} ch {c}: {v}"
            );
        }
    }
}

#[test]
fn exact_identity_when_both_off() {
    let stop = AtomicBool::new(false);
    let mut frame = noisy_background(96, 80, [-0.015, 0.0, 0.02], 0.01, 7);
    frame.rgb[0] = [-0.0, 12.5, -3.25];
    frame.rgb[17] = [42.0, 0.0, -0.001];
    add_star(
        &mut frame,
        SyntheticStar {
            x: 48.0,
            y: 40.0,
            peak: [3.5, 2.5, 1.5],
            fwhm: 3.0,
        },
    );
    let original = frame.rgb.clone();

    apply(&mut frame, 3.0, 0, 0.0, &stop).unwrap();

    assert_eq!(frame.rgb.len(), original.len());
    for (idx, (got, exp)) in frame.rgb.iter().zip(&original).enumerate() {
        for c in 0..3 {
            assert_eq!(
                got[c].to_bits(),
                exp[c].to_bits(),
                "bit mismatch at pixel {idx} ch {c}: got {}, expected {}",
                got[c],
                exp[c]
            );
        }
    }
}

#[test]
fn deconvolution_improves_sharpness_preserves_flux_and_avoids_chroma_fringing() {
    let stop = AtomicBool::new(false);
    let bg = [0.024, 0.020, 0.018];
    let mut frame = noisy_background(220, 180, bg, 0.0005, 11);

    let test_stars = [
        SyntheticStar {
            x: 55.0,
            y: 55.0,
            peak: [1.0, 0.85, 0.65],
            fwhm: 3.6,
        },
        SyntheticStar {
            x: 155.0,
            y: 55.0,
            peak: [0.55, 0.78, 1.15],
            fwhm: 3.6,
        },
        SyntheticStar {
            x: 105.0,
            y: 120.0,
            peak: [1.4, 1.4, 1.4],
            fwhm: 3.6,
        },
        SyntheticStar {
            x: 165.0,
            y: 130.0,
            peak: [1.2, 0.0, 0.0],
            fwhm: 3.6,
        },
    ];
    for &s in &test_stars {
        add_star(&mut frame, s);
    }

    let before_metrics: Vec<StarMetrics> = test_stars
        .iter()
        .map(|s| measure_star(&frame, s.x, s.y, 11, bg))
        .collect();
    let (_, sky_rms_before, _) = region_stats(&frame, 8, 120, 56, 170);
    let report_before = stars::inspect(&frame, &stop).unwrap();

    apply(&mut frame, 3.6, 6, 0.0, &stop).unwrap();
    assert_all_finite(&frame);

    let report_after = stars::inspect(&frame, &stop).unwrap();
    assert!(
        report_after.fwhm < report_before.fwhm * 0.90,
        "expected stars::inspect FWHM to drop: before={}, after={}",
        report_before.fwhm,
        report_after.fwhm
    );

    for (idx, (s, before)) in test_stars.iter().zip(&before_metrics).enumerate() {
        let after = measure_star(&frame, s.x, s.y, 11, bg);
        assert!(
            after.peak_luma > before.peak_luma * 1.35,
            "star {idx} peak did not sharpen enough: before={}, after={}",
            before.peak_luma,
            after.peak_luma
        );
        assert!(
            after.fwhm < before.fwhm * 0.85,
            "star {idx} FWHM did not tighten enough: before={}, after={}",
            before.fwhm,
            after.fwhm
        );
        let flux_err = (after.flux_luma - before.flux_luma).abs() / before.flux_luma;
        assert!(
            flux_err < 0.06,
            "star {idx} flux drifted by {:.2}%: before={}, after={}",
            flux_err * 100.0,
            before.flux_luma,
            after.flux_luma
        );

        // Chromaticity preservation: R:G:B flux fractions remain matched without fringing.
        let sum_b: f32 = before.flux_rgb.iter().sum();
        let sum_a: f32 = after.flux_rgb.iter().sum();
        for c in 0..3 {
            let frac_b = before.flux_rgb[c] / sum_b;
            let frac_a = after.flux_rgb[c] / sum_a;
            assert!(
                (frac_a - frac_b).abs() < 0.025,
                "star {idx} ch {c} color shifted: before={frac_b:.4}, after={frac_a:.4}"
            );
        }
    }

    // Pure red star must not induce green or blue halo fringing.
    let red_after = measure_star(&frame, 165.0, 130.0, 11, bg);
    assert!(
        red_after.flux_rgb[1].abs() < 0.03 * red_after.flux_rgb[0]
            && red_after.flux_rgb[2].abs() < 0.03 * red_after.flux_rgb[0],
        "pure red star developed chroma leakage: {:?}",
        red_after.flux_rgb
    );

    // Sky background noise must not blow up under regularized RL.
    let (_, sky_rms_after, _) = region_stats(&frame, 8, 120, 56, 170);
    assert!(
        sky_rms_after <= sky_rms_before * 1.15,
        "sky noise amplified by deconvolution: before={sky_rms_before}, after={sky_rms_after}"
    );
}

#[test]
fn deconvolution_avoids_dark_ringing_around_bright_star_on_nebula() {
    let stop = AtomicBool::new(false);
    let (w, h) = (160u32, 160u32);
    let sky = [0.02, 0.02, 0.02];
    let nebula = [0.32, 0.26, 0.22];
    let nebula_luma = signed_luminance(nebula);

    let build_scene = || {
        let mut frame = LinearFrame {
            width: w,
            height: h,
            rgb: vec![sky; (w * h) as usize],
        };
        for y in 36..124usize {
            for x in 36..124usize {
                frame.rgb[y * w as usize + x] = nebula;
            }
        }
        add_star(
            &mut frame,
            SyntheticStar {
                x: 80.0,
                y: 80.0,
                peak: [6.0, 5.0, 4.0],
                fwhm: 3.2,
            },
        );
        frame
    };

    for (fwhm, iterations) in [(3.2, 10u8), (4.5, 8u8)] {
        let mut frame = build_scene();
        let before = measure_star(&frame, 80.0, 80.0, 12, nebula);

        apply(&mut frame, fwhm, iterations, 0.0, &stop).unwrap();
        assert_all_finite(&frame);

        let after = measure_star(&frame, 80.0, 80.0, 12, nebula);
        assert!(
            after.peak_luma > before.peak_luma * 1.30,
            "star on nebula did not sharpen (fwhm={fwhm}, iter={iterations}): before={}, after={}",
            before.peak_luma,
            after.peak_luma
        );

        let mut min_ring_luma = f32::INFINITY;
        for y in 64..=96usize {
            for x in 64..=96usize {
                let d2 = (x as i32 - 80).pow(2) + (y as i32 - 80).pow(2);
                if (9..=225).contains(&d2) {
                    min_ring_luma =
                        min_ring_luma.min(signed_luminance(frame.rgb[y * w as usize + x]));
                }
            }
        }
        assert!(
            min_ring_luma >= nebula_luma - 1e-4,
            "dark Gibbs ring dug below nebula floor (fwhm={fwhm}): min={min_ring_luma}, nebula={nebula_luma}"
        );
    }
}

#[test]
fn wavelet_denoise_reduces_noise_monotonically_while_preserving_stars_and_edges() {
    let stop = AtomicBool::new(false);
    let bg = [0.025, 0.020, 0.018];
    let mut base = noisy_background(220, 180, bg, 0.008, 29);

    // Add bright and medium stars.
    let bright = SyntheticStar {
        x: 60.0,
        y: 55.0,
        peak: [0.65, 0.55, 0.45],
        fwhm: 2.8,
    };
    let medium = SyntheticStar {
        x: 155.0,
        y: 55.0,
        peak: [0.16, 0.14, 0.12],
        fwhm: 2.8,
    };
    add_star(&mut base, bright);
    add_star(&mut base, medium);

    // Add a sharp nebula ridge / step edge in the lower-right quadrant.
    for y in 115..160usize {
        for x in 120..200usize {
            let px = &mut base.rgb[y * 220 + x];
            px[0] += 0.14;
            px[1] += 0.09;
            px[2] += 0.06;
        }
    }

    let (_, rms_raw, rgb_rms_raw) = region_stats(&base, 12, 110, 96, 170);
    let bright_before = measure_star(&base, bright.x, bright.y, 10, bg);
    let edge_before =
        region_stats(&base, 130, 125, 190, 150).0[0] - region_stats(&base, 12, 125, 90, 150).0[0];

    let mut rms_levels = Vec::new();
    for strength in [0.35f32, 0.70, 1.0] {
        let mut frame = base.clone();
        apply(&mut frame, 2.8, 0, strength, &stop).unwrap();
        assert_all_finite(&frame);

        let (mean, rms, rgb_rms) = region_stats(&frame, 12, 110, 96, 170);
        rms_levels.push(rms);

        for c in 0..3 {
            assert!(
                (mean[c] - bg[c]).abs() < 0.0025,
                "denoise={strength} biased sky ch {c}: got {}, expected {}",
                mean[c],
                bg[c]
            );
            assert!(
                rgb_rms[c] < rgb_rms_raw[c],
                "denoise={strength} did not reduce ch {c} noise"
            );
        }

        if strength >= 0.70 {
            let bright_after = measure_star(&frame, bright.x, bright.y, 10, bg);
            assert!(
                bright_after.peak_luma > bright_before.peak_luma * 0.94,
                "denoise={strength} eroded bright star peak: before={}, after={}",
                bright_before.peak_luma,
                bright_after.peak_luma
            );
            let flux_err =
                (bright_after.flux_luma - bright_before.flux_luma).abs() / bright_before.flux_luma;
            assert!(
                flux_err < 0.06,
                "denoise={strength} altered bright star flux by {:.2}% (before={:.4}, after={:.4}, peak {:.4}->{:.4})",
                flux_err * 100.0,
                bright_before.flux_luma,
                bright_after.flux_luma,
                bright_before.peak_luma,
                bright_after.peak_luma
            );

            let edge_after = region_stats(&frame, 130, 125, 190, 150).0[0]
                - region_stats(&frame, 12, 125, 90, 150).0[0];
            assert!(
                edge_after > edge_before * 0.90,
                "denoise={strength} flattened nebula contrast: before={edge_before}, after={edge_after}"
            );
        }
    }

    assert!(
        rms_levels[0] < rms_raw * 0.85,
        "denoise=0.35 insufficient reduction: raw={rms_raw}, after={}",
        rms_levels[0]
    );
    assert!(
        rms_levels[1] < rms_raw * 0.48 && rms_levels[1] < rms_levels[0],
        "denoise=0.70 insufficient or non-monotonic: raw={rms_raw}, levels={rms_levels:?}"
    );
    assert!(
        rms_levels[2] < rms_raw * 0.30 && rms_levels[2] < rms_levels[1],
        "denoise=1.0 insufficient or non-monotonic: raw={rms_raw}, levels={rms_levels:?}"
    );
}

#[test]
fn combined_deconvolution_and_denoise_sharpens_and_denoises_together() {
    let stop = AtomicBool::new(false);
    let bg = [0.022, 0.020, 0.018];
    let mut frame = noisy_background(200, 180, bg, 0.005, 53);
    let star = SyntheticStar {
        x: 100.0,
        y: 65.0,
        peak: [0.95, 0.85, 0.70],
        fwhm: 3.6,
    };
    add_star(&mut frame, star);

    let before = measure_star(&frame, star.x, star.y, 11, bg);
    let (_, sky_rms_before, _) = region_stats(&frame, 16, 110, 184, 168);

    apply(&mut frame, 3.6, 5, 0.65, &stop).unwrap();
    assert_all_finite(&frame);

    let after = measure_star(&frame, star.x, star.y, 11, bg);
    let (_, sky_rms_after, _) = region_stats(&frame, 16, 110, 184, 168);

    assert!(
        after.peak_luma > before.peak_luma * 1.30 && after.fwhm < before.fwhm * 0.88,
        "combined mode failed to sharpen: peak {}->{}, fwhm {}->{}",
        before.peak_luma,
        after.peak_luma,
        before.fwhm,
        after.fwhm
    );
    assert!(
        sky_rms_after < sky_rms_before * 0.55,
        "combined mode failed to denoise sky: {sky_rms_before} -> {sky_rms_after}"
    );
    let flux_err = (after.flux_luma - before.flux_luma).abs() / before.flux_luma;
    assert!(
        flux_err < 0.08,
        "combined mode drifted star flux by {:.2}%",
        flux_err * 100.0
    );
}

#[test]
fn signed_negative_sky_and_hdr_highlights_are_preserved() {
    let stop = AtomicBool::new(false);
    let bg = [-0.040, -0.025, -0.050];
    let mut base = noisy_background(192, 160, bg, 0.006, 71);
    let hdr_star = SyntheticStar {
        x: 96.0,
        y: 60.0,
        peak: [45.0, 30.0, 18.0],
        fwhm: 3.0,
    };
    add_star(&mut base, hdr_star);
    let before = measure_star(&base, hdr_star.x, hdr_star.y, 10, bg);
    let (_, rms_before, _) = region_stats(&base, 12, 105, 180, 150);

    for (iterations, denoise) in [(5u8, 0.0f32), (0, 0.75), (5, 0.75)] {
        let mut frame = base.clone();
        apply(&mut frame, 3.0, iterations, denoise, &stop).unwrap();
        assert_all_finite(&frame);

        let (mean, rms, _) = region_stats(&frame, 12, 105, 180, 150);
        for c in 0..3 {
            assert!(
                mean[c] < 0.0 && (mean[c] - bg[c]).abs() < 0.003,
                "signed negative sky lost (iter={iterations}, denoise={denoise}) ch {c}: got {}, expected {}",
                mean[c],
                bg[c]
            );
        }
        if denoise > 0.0 {
            assert!(
                rms < rms_before * 0.50,
                "negative-sky noise not reduced (iter={iterations}, denoise={denoise}): {rms_before} -> {rms}"
            );
        }

        let after = measure_star(&frame, hdr_star.x, hdr_star.y, 10, bg);
        assert!(
            after.peak_luma > 25.0,
            "HDR peak clipped or collapsed (iter={iterations}, denoise={denoise}): {}",
            after.peak_luma
        );
        if iterations > 0 {
            assert!(
                after.peak_luma > before.peak_luma * 1.25,
                "HDR star failed to sharpen: before={}, after={}",
                before.peak_luma,
                after.peak_luma
            );
        }
        let flux_err = (after.flux_luma - before.flux_luma).abs() / before.flux_luma;
        assert!(
            flux_err < 0.06,
            "HDR star flux drifted by {:.2}% (iter={iterations}, denoise={denoise})",
            flux_err * 100.0
        );
    }
}

#[test]
fn flat_fields_and_tiny_frames_are_stable_fixed_points() {
    let stop = AtomicBool::new(false);
    let levels = [
        [0.0, 0.0, 0.0],
        [0.25, 0.15, 0.08],
        [-0.08, -0.03, -0.12],
        [120.0, 85.0, 40.0],
    ];

    for bg in levels {
        for fwhm in [MIN_FWHM, 3.0, MAX_FWHM] {
            let mut frame = LinearFrame {
                width: 64,
                height: 48,
                rgb: vec![bg; 64 * 48],
            };
            apply(&mut frame, fwhm, 8, 0.9, &stop).unwrap();
            assert_all_finite(&frame);
            for (idx, px) in frame.rgb.iter().enumerate() {
                for c in 0..3 {
                    let tol = 1e-5 * bg[c].abs().max(1.0);
                    assert!(
                        (px[c] - bg[c]).abs() <= tol,
                        "flat field {bg:?} drifted at idx {idx} ch {c} (fwhm={fwhm}): got {}",
                        px[c]
                    );
                }
            }
        }
    }

    // Degenerate tiny extents must never panic or produce non-finite output.
    for (w, h) in [(1u32, 1u32), (1, 7), (7, 1), (3, 5)] {
        let mut frame = noisy_background(w, h, [0.05, 0.04, 0.03], 0.01, 101);
        apply(&mut frame, 10.0, 6, 0.8, &stop).unwrap();
        assert_all_finite(&frame);
    }
}

#[test]
fn tile_and_band_boundaries_are_seamless() {
    let stop = AtomicBool::new(false);
    let (w, h) = (384u32, 384u32);
    let bg = [0.02, 0.022, 0.025];

    // Place four identical star + local-texture patches:
    // (64, 64)   -> deep inside tile (0, 0), band 0
    // (256, 64)  -> directly on vertical tile seam x = 256
    // (64, 256)  -> directly on horizontal band seam y = 256 (rolling commit)
    // (256, 256) -> directly on 4-way tile + band corner (256, 256)
    let centers = [(64usize, 64usize), (256, 64), (64, 256), (256, 256)];

    let build_tiled_scene = || {
        let mut frame = LinearFrame {
            width: w,
            height: h,
            rgb: vec![bg; (w * h) as usize],
        };
        // Stamp identical deterministic local noise + star around each center so
        // every patch sees the exact same neighborhood up to radius 48.
        let mut patch_noise = vec![[0.0f32; 3]; 97 * 97];
        let mut rng = Rng::new(909);
        for px in &mut patch_noise {
            *px = [
                0.002 * rng.normal(),
                0.002 * rng.normal(),
                0.002 * rng.normal(),
            ];
        }
        for &(cx, cy) in &centers {
            for dy in -48isize..=48 {
                let y = (cy as isize + dy) as usize;
                for dx in -48isize..=48 {
                    let x = (cx as isize + dx) as usize;
                    let n = patch_noise[((dy + 48) * 97 + (dx + 48)) as usize];
                    let dst = &mut frame.rgb[y * w as usize + x];
                    for c in 0..3 {
                        dst[c] = bg[c] + n[c];
                    }
                }
            }
            add_star(
                &mut frame,
                SyntheticStar {
                    x: cx as f32,
                    y: cy as f32,
                    peak: [1.5, 1.2, 0.9],
                    fwhm: 3.2,
                },
            );
        }
        frame
    };

    let assert_patches_match = |frame: &LinearFrame, tol: f32, label: &str| {
        let (rx, ry) = centers[0];
        for &(cx, cy) in &centers[1..] {
            let mut max_diff = 0.0f32;
            for dy in -10isize..=10 {
                for dx in -10isize..=10 {
                    let p_ref = frame.rgb
                        [((ry as isize + dy) as usize) * w as usize + (rx as isize + dx) as usize];
                    let p_cur = frame.rgb
                        [((cy as isize + dy) as usize) * w as usize + (cx as isize + dx) as usize];
                    for c in 0..3 {
                        max_diff = max_diff.max((p_ref[c] - p_cur[c]).abs());
                    }
                }
            }
            assert!(
                max_diff <= tol,
                "{label}: tile seam mismatch at ({cx}, {cy}): max_diff={max_diff} > {tol}"
            );
        }
    };

    // Wavelet denoise alone has exact overlap (PAD_WAVELET = 38) -> machine precision.
    let mut wave = build_tiled_scene();
    apply(&mut wave, 3.2, 0, 0.8, &stop).unwrap();
    assert_patches_match(&wave, 1e-5, "wavelet");

    // Regularized RL deconvolution across vertical, horizontal, and corner seams.
    let mut rl = build_tiled_scene();
    apply(&mut rl, 3.2, 6, 0.0, &stop).unwrap();
    assert_patches_match(&rl, 2e-4, "deconvolution");

    // Combined RL + wavelet denoise across seams.
    let mut both = build_tiled_scene();
    apply(&mut both, 3.2, 6, 0.65, &stop).unwrap();
    assert_patches_match(&both, 2e-4, "combined");
}

#[test]
fn invalid_inputs_return_display_errors_without_mutating_frame() {
    let stop = AtomicBool::new(false);

    // Invalid dimensions and mismatched buffers.
    let mut zero_w = LinearFrame::zeros(0, 8);
    let err = apply(&mut zero_w, 2.0, 2, 0.5, &stop).unwrap_err();
    assert!(matches!(err, Error::InvalidDimensions { .. }));
    assert!(!err.to_string().is_empty());

    let mut zero_h = LinearFrame::zeros(8, 0);
    assert!(matches!(
        apply(&mut zero_h, 2.0, 2, 0.5, &stop),
        Err(Error::InvalidDimensions { .. })
    ));

    let mut huge = LinearFrame {
        width: MAX_DIMENSION + 1,
        height: 1,
        rgb: Vec::new(),
    };
    assert!(matches!(
        apply(&mut huge, 2.0, 0, 0.0, &stop),
        Err(Error::InvalidDimensions { .. })
    ));

    let mut too_many = LinearFrame {
        width: 20_000,
        height: 10_000,
        rgb: Vec::new(),
    };
    assert!(matches!(
        apply(&mut too_many, 2.0, 0, 0.0, &stop),
        Err(Error::InvalidDimensions { .. })
    ));

    let mut bad_len = LinearFrame {
        width: 8,
        height: 8,
        rgb: vec![[0.0; 3]; 10],
    };
    let err = apply(&mut bad_len, 2.0, 2, 0.5, &stop).unwrap_err();
    assert!(matches!(
        err,
        Error::InvalidPixelBuffer {
            expected: 64,
            actual: 10
        }
    ));
    assert!(!err.to_string().is_empty());

    // Invalid parameter ranges.
    let mut valid = noisy_background(16, 16, [0.02; 3], 0.002, 5);
    let snap = valid.rgb.clone();
    for bad_fwhm in [0.0, 0.49, -1.0, 12.01, f32::NAN, f32::INFINITY] {
        let err = apply(&mut valid, bad_fwhm, 2, 0.0, &stop).unwrap_err();
        assert_eq!(err, Error::InvalidParameter { parameter: "fwhm" });
        assert!(!String::from(err).is_empty());
    }
    for bad_iter in [MAX_ITERATIONS + 1, u8::MAX] {
        let err = apply(&mut valid, 2.5, bad_iter, 0.0, &stop).unwrap_err();
        assert_eq!(
            err,
            Error::InvalidParameter {
                parameter: "iterations"
            }
        );
    }
    for bad_denoise in [-0.01, 1.01, f32::NAN, f32::NEG_INFINITY] {
        let err = apply(&mut valid, 2.5, 0, bad_denoise, &stop).unwrap_err();
        assert_eq!(
            err,
            Error::InvalidParameter {
                parameter: "denoise"
            }
        );
    }
    assert_eq!(valid.rgb, snap);

    // Non-finite and extreme overflow-prone pixels must be rejected without mutating the frame.
    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e25] {
        let mut frame = noisy_background(24, 24, [0.03; 3], 0.002, 9);
        frame.rgb[100][1] = bad_val;
        let before_bits: Vec<[u32; 3]> = frame.rgb.iter().map(|p| p.map(f32::to_bits)).collect();
        let err = apply(&mut frame, 2.5, 3, 0.5, &stop).unwrap_err();
        assert_eq!(err, Error::InvalidPixel);
        assert!(!err.to_string().is_empty());
        let after_bits: Vec<[u32; 3]> = frame.rgb.iter().map(|p| p.map(f32::to_bits)).collect();
        assert_eq!(before_bits, after_bits);
    }
}

#[test]
fn cancellation_aborts_upfront_and_mid_tile_processing() {
    // Upfront pre-set cancellation leaves the frame unmodified in all modes.
    let pre_stop = AtomicBool::new(true);
    for (iterations, denoise) in [(0u8, 0.0f32), (4, 0.0), (0, 0.6), (4, 0.6)] {
        let mut frame = noisy_background(32, 32, [0.05; 3], 0.004, 13);
        let original = frame.rgb.clone();
        let err = apply(&mut frame, 2.5, iterations, denoise, &pre_stop).unwrap_err();
        assert_eq!(err, Error::Cancelled);
        assert!(!err.to_string().is_empty());
        assert_eq!(frame.rgb, original);
    }

    // Deterministic mid-run cancellation inside tiled multi-band processing.
    let mid_stop = AtomicBool::new(false);
    let visited = AtomicUsize::new(0);
    let mut big = LinearFrame::zeros(300, 300);
    let err = process_tiled(&mut big, 16, &mid_stop, |_src, _rect, out, cancel| {
        check(cancel)?;
        if visited.fetch_add(1, Ordering::AcqRel) == 0 {
            cancel.store(true, Ordering::Release);
        }
        out.fill([1.0; 3]);
        Ok(())
    })
    .unwrap_err();
    assert_eq!(err, Error::Cancelled);
    // Band 0 never committed because cancellation triggered before band 1 finished.
    assert!(
        big.rgb.iter().all(|&p| p == [0.0; 3]),
        "cancelled first band should not have been committed"
    );
}
