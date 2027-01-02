use super::sketch::{RobustPixel, decode_m2, encode_m2};
use super::{Maps, RobustStack, Sample, Stack, StackError, Warp};
use crate::LinearFrame;
use crate::astro::distortion;
use crate::astro::stars::{Alignment, Report, Star};
use std::sync::atomic::{AtomicBool, Ordering};

fn constant_frame(w: u32, h: u32, rgb: [f32; 3]) -> LinearFrame {
    LinearFrame {
        width: w,
        height: h,
        rgb: vec![rgb; (w as usize) * (h as usize)],
    }
}

fn plain_sample<'a>(frame: &'a LinearFrame) -> Sample<'a> {
    Sample {
        frame,
        warp: None,
        sky: &[],
        gain: 1.0,
        offset: [0.0; 3],
        weight: 1.0,
    }
}

fn shifted_warp(width: u32, height: u32, dx: f32, dy: f32) -> Warp {
    Warp {
        transform: Alignment {
            a: 1.0,
            b: 0.0,
            dx,
            dy,
            matches: 12,
            rms: 0.0,
        },
        distortion: None,
        original: [width, height],
    }
}

fn stack_1d_values(
    values: &[f32],
    weights: &[f32],
    noise: f32,
    sigma: f32,
) -> (f32, u16, u16, u16) {
    let stop = AtomicBool::new(false);
    let base = constant_frame(1, 1, [0.0; 3]);
    let mut stack = RobustStack::new(1, 1, noise, sigma).unwrap();
    for (&v, &w) in values.iter().zip(weights.iter()) {
        let frame = constant_frame(1, 1, [v; 3]);
        stack
            .push(
                Sample {
                    frame: &frame,
                    warp: None,
                    sky: &[],
                    gain: 1.0,
                    offset: [0.0; 3],
                    weight: w,
                },
                &stop,
            )
            .unwrap();
    }
    let (out, maps) = stack.finish(&base, &stop).unwrap();
    (out.rgb[0][0], maps.high[0], maps.low[0], maps.coverage[0])
}

/// Deterministic LCG-based Box-Muller Gaussian generator for reproducible tests.
struct Rng(u64);

impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 + 0.5) / ((1u32 << 24) as f32)
    }

    fn gauss(&mut self, mean: f32, std: f32) -> f32 {
        let u1 = self.next_f32().clamp(1e-7, 1.0 - 1e-7);
        let u2 = self.next_f32();
        let z = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
        mean + std * z
    }
}

#[test]
fn astro_gaps_12_frame_case_rejects_single_double_high_and_single_low() {
    let stop = AtomicBool::new(false);
    let (w, h) = (128u32, 96u32);
    let base = constant_frame(w, h, [0.01; 3]);
    let mut stack = RobustStack::new(w, h, 0.0002, 3.0).unwrap();

    // Four test columns matching docs/ASTRO_GAPS.md:
    // x=0: clean, x=1: one 0.90, x=2: two 0.90, x=3: one 0.0
    for frame_idx in 0..12 {
        let mut frame = constant_frame(w, h, [0.01; 3]);
        if frame_idx == 0 {
            frame.rgb[1] = [0.90; 3];
            frame.rgb[2] = [0.90; 3];
            frame.rgb[3] = [0.0; 3];
        } else if frame_idx == 1 {
            frame.rgb[2] = [0.90; 3];
        }
        stack.push(plain_sample(&frame), &stop).unwrap();
    }

    let (out, maps) = stack.finish(&base, &stop).unwrap();
    assert_eq!(maps.high.len(), (w * h) as usize);
    assert_eq!(maps.low.len(), (w * h) as usize);
    assert_eq!(maps.coverage.len(), (w * h) as usize);

    for (idx, exp_hi, exp_lo, exp_cov) in [
        (0usize, 0u16, 0u16, 12u16),
        (1, 1, 0, 11),
        (2, 2, 0, 10),
        (3, 0, 1, 11),
    ] {
        for (c, &val) in out.rgb[idx].iter().enumerate() {
            assert!(
                (val - 0.01).abs() < 1e-6,
                "pixel {idx} ch {c}: got {val}, expected 0.01",
            );
        }
        assert_eq!(
            (maps.high[idx], maps.low[idx], maps.coverage[idx]),
            (exp_hi, exp_lo, exp_cov),
            "pixel {idx} maps mismatch"
        );
    }
}

#[test]
fn repeated_high_and_low_outliers_are_rejected_in_any_order() {
    let cases: &[(&str, Vec<f32>, u16, u16, u16)] = &[
        (
            "2_hi_first",
            vec![
                0.90, 0.90, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01,
            ],
            2,
            0,
            10,
        ),
        (
            "2_hi_last",
            vec![
                0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.90, 0.90,
            ],
            2,
            0,
            10,
        ),
        (
            "2_hi_alt",
            vec![
                0.90, 0.01, 0.01, 0.90, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01,
            ],
            2,
            0,
            10,
        ),
        (
            "4_hi_first",
            vec![
                0.95, 0.85, 0.70, 0.60, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01,
            ],
            4,
            0,
            8,
        ),
        (
            "3_lo_first",
            vec![
                0.0, -0.02, 0.001, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01,
            ],
            0,
            3,
            9,
        ),
        (
            "3_hi_2_lo_first",
            vec![
                0.9, 0.8, 0.7, 0.0, -0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01,
            ],
            3,
            2,
            7,
        ),
        (
            "3_hi_2_lo_interleaved",
            vec![
                0.01, 0.9, 0.0, 0.01, 0.8, 0.01, -0.01, 0.01, 0.7, 0.01, 0.01, 0.01,
            ],
            3,
            2,
            7,
        ),
    ];
    for (name, vals, exp_hi, exp_lo, exp_cov) in cases {
        let ws = vec![1.0; vals.len()];
        let (mean, hi, lo, cov) = stack_1d_values(vals, &ws, 0.0002, 3.0);
        assert!(
            (mean - 0.01).abs() < 1e-6 && (hi, lo, cov) == (*exp_hi, *exp_lo, *exp_cov),
            "{name}: got mean={mean} ({hi},{lo},{cov}), expected 0.01 ({exp_hi},{exp_lo},{exp_cov})"
        );
    }
}

#[test]
fn small_n_edge_cases_and_permutations() {
    // N = 1 and N = 2 never reject
    let (m1, h1, l1, c1) = stack_1d_values(&[0.5], &[1.0], 0.0002, 3.0);
    assert!((m1 - 0.5).abs() < 1e-6 && (h1, l1, c1) == (0, 0, 1));

    let (m2, h2, l2, c2) = stack_1d_values(&[0.01, 0.90], &[1.0, 1.0], 0.0002, 3.0);
    assert!((m2 - 0.455).abs() < 1e-6 && (h2, l2, c2) == (0, 0, 2));

    // N = 3 high outlier in every order
    for vals in [[1.0, 0.10, 0.12], [0.12, 1.0, 0.10], [0.10, 0.12, 1.0]] {
        let (m, hi, lo, cov) = stack_1d_values(&vals, &[1.0; 3], 0.01, 3.0);
        assert!((m - 0.11).abs() < 1e-5 && (hi, lo, cov) == (1, 0, 2));
    }

    // N = 3 low outlier in every order
    for vals in [[0.0, 0.10, 0.105], [0.10, 0.0, 0.105], [0.105, 0.10, 0.0]] {
        let (m, hi, lo, cov) = stack_1d_values(&vals, &[1.0; 3], 0.001, 3.0);
        assert!((m - 0.1025).abs() < 1e-5 && (hi, lo, cov) == (0, 1, 2));
    }

    // N = 4 50/50 split has no majority -> keep all 4 in any order
    for vals in [
        [0.01, 0.01, 0.90, 0.90],
        [0.90, 0.01, 0.90, 0.01],
        [0.90, 0.90, 0.01, 0.01],
    ] {
        let (m, hi, lo, cov) = stack_1d_values(&vals, &[1.0; 4], 0.0002, 3.0);
        assert!((m - 0.455).abs() < 1e-5 && (hi, lo, cov) == (0, 0, 4));
    }

    // N = 5 with 2 high outliers arriving first
    let (m5, h5, l5, c5) =
        stack_1d_values(&[0.90, 0.85, 0.01, 0.0101, 0.0099], &[1.0; 5], 0.0002, 3.0);
    assert!((m5 - 0.01).abs() < 1e-5 && (h5, l5, c5) == (2, 0, 3));
}

#[test]
fn preserves_bright_dim_and_clipped_stars_while_rejecting_star_transients() {
    // Small-N repeated bright star
    let (ms, hs, ls, cs) = stack_1d_values(&[0.98, 1.00, 1.02], &[1.0; 3], 0.0002, 3.0);
    assert!((ms - 1.0).abs() < 1e-6 && (hs, ls, cs) == (0, 0, 3));

    // 12-frame bright star with 3% seeing jitter + sky noise floor 0.0002
    let star_12 = [
        0.97, 0.98, 0.99, 1.00, 1.01, 1.02, 1.03, 0.995, 1.005, 0.985, 1.015, 1.00,
    ];
    let (m, hi, lo, cov) = stack_1d_values(&star_12, &[1.0; 12], 0.0002, 3.0);
    assert!((m - 1.0).abs() < 1e-4 && (hi, lo, cov) == (0, 0, 12));

    // Same bright star hit by 2 cosmic rays and 1 dead-pixel drop
    let mut hit = star_12.to_vec();
    hit[0] = 5.0;
    hit[1] = 4.5;
    hit[2] = 0.0;
    let (m, hi, lo, cov) = stack_1d_values(&hit, &[1.0; 12], 0.0002, 3.0);
    assert!((m - 1.0033).abs() < 0.01 && (hi, lo, cov) == (2, 1, 9));

    // Dim star slightly above background (0.015 vs noise 0.0002)
    let dim = [
        0.0148, 0.0150, 0.0152, 0.0149, 0.0151, 0.0150, 0.0149, 0.0151, 0.0150, 0.0152, 0.0148,
        0.0150,
    ];
    let (md, hd, ld, cd) = stack_1d_values(&dim, &[1.0; 12], 0.0002, 3.0);
    assert!((md - 0.015).abs() < 1e-5 && (hd, ld, cd) == (0, 0, 12));

    // Clipped saturated star core (10 saturated + 2 gain-scaled to 1.05): no dark hole
    let clipped = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.05, 1.05];
    let (mc, hc, lc, cc) = stack_1d_values(&clipped, &[1.0; 12], 0.0002, 3.0);
    assert!((mc - 1.0).abs() < 1e-6 && (hc, lc, cc) == (2, 0, 10));

    // Well-sampled Gaussian star (FWHM = 2.5 px) warped across 12 dithered shifts
    // preserves the star core without false clipping while rejecting an injected hit.
    let stop = AtomicBool::new(false);
    let (w, h) = (9u32, 9u32);
    let psf_sig = 2.5f32 / 2.35482;
    let shifts: [(f32, f32); 12] = [
        (0.0, 0.0),
        (0.06, -0.05),
        (-0.12, 0.08),
        (0.18, 0.14),
        (-0.22, -0.18),
        (0.28, -0.12),
        (-0.30, 0.25),
        (0.35, 0.22),
        (-0.15, -0.35),
        (0.40, -0.30),
        (-0.42, 0.35),
        (0.45, 0.42),
    ];
    let make_star = |cx: f32, cy: f32| {
        let mut frame = constant_frame(w, h, [0.01; 3]);
        for y in 0..h {
            for x in 0..w {
                let d2 = (x as f32 - cx).powi(2) + (y as f32 - cy).powi(2);
                let v = 0.01 + (-d2 / (2.0 * psf_sig * psf_sig)).exp();
                frame.rgb[(y * w + x) as usize] = [v; 3];
            }
        }
        frame
    };
    let base = make_star(4.0, 4.0);
    let mut star_stack = RobustStack::new(w, h, 0.0002, 3.0).unwrap();
    for (idx, &(dx, dy)) in shifts.iter().enumerate() {
        let mut donor = make_star(4.0 + dx, 4.0 + dy);
        if idx == 3 {
            donor.rgb[0] = [0.95; 3]; // satellite hit in sky corner
        }
        let warp = if dx == 0.0 && dy == 0.0 {
            None
        } else {
            Some(shifted_warp(w, h, dx, dy))
        };
        star_stack
            .push(
                Sample {
                    frame: &donor,
                    warp,
                    sky: &[],
                    gain: 1.0,
                    offset: [0.0; 3],
                    weight: 1.0,
                },
                &stop,
            )
            .unwrap();
    }
    let (star_out, star_maps) = star_stack.finish(&base, &stop).unwrap();
    let center = (4 * w + 4) as usize;
    assert_eq!(star_maps.high[center], 0);
    assert_eq!(star_maps.low[center], 0);
    assert_eq!(star_maps.coverage[center], 12);
    assert!(star_out.rgb[center][0] > 0.85);
    assert_eq!(star_maps.high[0], 1);
    assert!((star_out.rgb[0][0] - 0.01).abs() < 1e-4);
}

#[test]
fn normalization_applies_before_rejection_and_weights_affect_accepted_mean_only() {
    let stop = AtomicBool::new(false);
    let base = constant_frame(2, 1, [0.01; 3]);
    let mut stack = RobustStack::new(2, 1, 0.0002, 3.0).unwrap();

    // 10 frames with varying haze (gain/offset) that normalize to ~0.01 at px 0
    // and varying clean values [0.01, 0.0102] with different weights at px 1,
    // plus 2 high-weight outliers at px 0 that must be rejected despite huge weight.
    struct FrameSpec {
        weight: f32,
        gain: f32,
        offset: [f32; 3],
        p0: [f32; 3],
        p1: [f32; 3],
    }

    let specs = [
        FrameSpec {
            weight: 1000.0,
            gain: 1.0,
            offset: [0.0; 3],
            p0: [0.90; 3],
            p1: [0.0100; 3],
        },
        FrameSpec {
            weight: 500.0,
            gain: 2.0,
            offset: [-0.01; 3],
            p0: [0.50; 3],
            p1: [0.0100; 3],
        },
        FrameSpec {
            weight: 1.0,
            gain: 1.0,
            offset: [0.0; 3],
            p0: [0.01; 3],
            p1: [0.0100; 3],
        },
        FrameSpec {
            weight: 4.0,
            gain: 2.0,
            offset: [-0.01; 3],
            p0: [0.01; 3],
            p1: [0.0101; 3],
        },
        FrameSpec {
            weight: 1.0,
            gain: 0.5,
            offset: [0.005; 3],
            p0: [0.01; 3],
            p1: [0.0100; 3],
        },
        FrameSpec {
            weight: 4.0,
            gain: 0.5,
            offset: [0.005; 3],
            p0: [0.01; 3],
            p1: [0.0104; 3],
        },
        FrameSpec {
            weight: 1.0,
            gain: 1.0,
            offset: [0.0; 3],
            p0: [0.01; 3],
            p1: [0.0100; 3],
        },
        FrameSpec {
            weight: 4.0,
            gain: 1.0,
            offset: [0.0; 3],
            p0: [0.01; 3],
            p1: [0.0102; 3],
        },
        FrameSpec {
            weight: 1.0,
            gain: 1.0,
            offset: [0.0; 3],
            p0: [0.01; 3],
            p1: [0.0100; 3],
        },
        FrameSpec {
            weight: 4.0,
            gain: 1.0,
            offset: [0.0; 3],
            p0: [0.01; 3],
            p1: [0.0102; 3],
        },
    ];

    for spec in &specs {
        let mut frame = constant_frame(2, 1, [0.0; 3]);
        frame.rgb[0] = spec.p0;
        frame.rgb[1] = spec.p1;
        stack
            .push(
                Sample {
                    frame: &frame,
                    warp: None,
                    sky: &[],
                    gain: spec.gain,
                    offset: spec.offset,
                    weight: spec.weight,
                },
                &stop,
            )
            .unwrap();
    }

    let (out, maps) = stack.finish(&base, &stop).unwrap();
    // px 0: both huge-weight outliers rejected -> exact 0.01
    assert!((out.rgb[0][0] - 0.01).abs() < 1e-6);
    assert_eq!((maps.high[0], maps.low[0], maps.coverage[0]), (2, 0, 8));

    // px 1: all 10 accepted (0.0100 with w=1504, 0.0102 with w=16)
    let expected_px1 = (1504.0 * 0.0100 + 16.0 * 0.0102) / 1520.0;
    assert!(
        (out.rgb[1][0] - expected_px1).abs() < 1e-6,
        "got {}, expected {expected_px1}",
        out.rgb[1][0]
    );
    assert_eq!((maps.high[1], maps.low[1], maps.coverage[1]), (0, 0, 10));
}

#[test]
fn weighted_mean_and_extreme_weight_scales() {
    // Distinct clean values with weights [1, 3, 1, 3, 1, 3] plus rejected outlier
    let vals = [0.90, 0.0100, 0.0104, 0.0100, 0.0104, 0.0100, 0.0104];
    let ws = [10.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0];
    let (m, hi, lo, cov) = stack_1d_values(&vals, &ws, 0.0005, 3.0);
    let expected = (3.0 * 0.0100 + 9.0 * 0.0104) / 12.0;
    assert!((m - expected).abs() < 1e-6 && (hi, lo, cov) == (1, 0, 6));

    // Uniform tiny and huge weights
    for scale in [1e-20f32, 1e20f32] {
        let scaled_ws: Vec<f32> = ws.iter().map(|&w| w * scale).collect();
        let (ms, hs, ls, cs) = stack_1d_values(&vals, &scaled_ws, 0.0005, 3.0);
        assert!(
            (ms - expected).abs() < 1e-6 && (hs, ls, cs) == (1, 0, 6),
            "scale={scale}: got {ms} ({hs},{ls},{cs})"
        );
    }

    // Extreme weight jump triggering internal rescaling (1e-18 then 1.0)
    let jump_vals = [0.0100, 0.0102, 0.0102, 0.0102, 0.90];
    let jump_ws = [1e-18, 1.0, 1.0, 1.0, 1.0];
    let (mj, hj, lj, cj) = stack_1d_values(&jump_vals, &jump_ws, 0.0005, 3.0);
    assert!((mj - 0.0102).abs() < 1e-6 && (hj, lj, cj) == (1, 0, 4));
}

#[test]
fn sigma_zero_disables_rejection_while_preserving_normalization_and_weights() {
    let stop = AtomicBool::new(false);
    let base = constant_frame(2, 1, [-0.25; 3]);
    let mut stack = RobustStack::new(2, 1, 0.0002, 0.0).unwrap();

    let f0 = LinearFrame {
        width: 2,
        height: 1,
        rgb: vec![[0.01; 3], [0.01; 3]],
    };
    let f1 = LinearFrame {
        width: 2,
        height: 1,
        rgb: vec![[0.90; 3], [0.0; 3]],
    };
    let f2 = LinearFrame {
        width: 2,
        height: 1,
        rgb: vec![[0.02; 3], [-0.02; 3]],
    };

    stack
        .push(
            Sample {
                frame: &f0,
                warp: None,
                sky: &[255, 0],
                gain: 1.0,
                offset: [0.0; 3],
                weight: 1.0,
            },
            &stop,
        )
        .unwrap();
    stack
        .push(
            Sample {
                frame: &f1,
                warp: None,
                sky: &[255, 0],
                gain: 1.0,
                offset: [0.0; 3],
                weight: 2.0,
            },
            &stop,
        )
        .unwrap();
    stack
        .push(
            Sample {
                frame: &f2,
                warp: None,
                sky: &[255, 0],
                gain: 2.0,
                offset: [-0.01; 3], // 2 * 0.02 - 0.01 = 0.03
                weight: 1.0,
            },
            &stop,
        )
        .unwrap();

    let (out, maps) = stack.finish(&base, &stop).unwrap();
    let expected = (1.0 * 0.01 + 2.0 * 0.90 + 1.0 * 0.03) / 4.0;
    assert!((out.rgb[0][0] - expected).abs() < 1e-6);
    assert_eq!(out.rgb[1], [-0.25; 3]); // ground falls back to signed base
    assert_eq!(maps.high, vec![0, 0]);
    assert_eq!(maps.low, vec![0, 0]);
    assert_eq!(maps.coverage, vec![3, 0]);
}

#[test]
fn preserves_signed_negative_data_and_rejects_negative_low_outliers() {
    let stop = AtomicBool::new(false);
    let base = constant_frame(3, 1, [-0.05, -0.02, -0.01]);
    let mut stack = RobustStack::new(3, 1, 0.0002, 3.0).unwrap();
    let sky = [255u8, 255, 0];

    for i in 0..12 {
        let mut frame = constant_frame(3, 1, [-0.001, -0.002, -0.0005]);
        if i == 0 {
            frame.rgb[0] = [-0.40; 3]; // low negative outlier
            frame.rgb[1] = [0.50; 3]; // high positive outlier
        } else if i == 1 {
            frame.rgb[0] = [-0.35; 3]; // second low negative outlier
        }
        stack
            .push(
                Sample {
                    frame: &frame,
                    warp: None,
                    sky: &sky,
                    gain: 1.0,
                    offset: [-0.001, 0.0, 0.0005],
                    weight: 1.0,
                },
                &stop,
            )
            .unwrap();
    }

    let (out, maps) = stack.finish(&base, &stop).unwrap();
    // px 0: normalized inliers = [-0.002, -0.002, 0.0], 2 low outliers rejected
    assert!((out.rgb[0][0] - (-0.002)).abs() < 1e-6);
    assert!((out.rgb[0][1] - (-0.002)).abs() < 1e-6);
    assert!((out.rgb[0][2] - 0.0).abs() < 1e-6);
    assert_eq!((maps.high[0], maps.low[0], maps.coverage[0]), (0, 2, 10));

    // px 1: 1 high outlier rejected
    assert!((out.rgb[1][0] - (-0.002)).abs() < 1e-6);
    assert_eq!((maps.high[1], maps.low[1], maps.coverage[1]), (1, 0, 11));

    // px 2: ground -> negative base preserved untouched
    assert_eq!(out.rgb[2], [-0.05, -0.02, -0.01]);
    assert_eq!((maps.high[2], maps.low[2], maps.coverage[2]), (0, 0, 0));
}

#[test]
fn warp_ground_mask_and_edges_match_fast_stack_and_track_coverage() {
    let stop = AtomicBool::new(false);
    let mut donor = LinearFrame::zeros(5, 1);
    donor.rgb[2] = [0.4; 3];
    donor.rgb[3] = [1.0; 3]; // behind ground mask (sky[3] == 0)
    let base = LinearFrame::zeros(5, 1);
    let sky = [255, 255, 255, 0, 0];
    let warp = shifted_warp(10, 1, 2.0, 0.0);

    let mut fast = Stack::new(5, 1, false, 0.0).unwrap();
    fast.push(&base, None, &[], &stop).unwrap();
    fast.push(&donor, Some(warp), &sky, &stop).unwrap();
    let fast_out = fast.finish(&base, &stop).unwrap();

    let mut robust = RobustStack::new(5, 1, 0.0, 3.0).unwrap();
    robust.push(plain_sample(&base), &stop).unwrap();
    robust
        .push(
            Sample {
                frame: &donor,
                warp: Some(warp),
                sky: &sky,
                gain: 1.0,
                offset: [0.0; 3],
                weight: 1.0,
            },
            &stop,
        )
        .unwrap();
    let (rob_out, maps) = robust.finish(&base, &stop).unwrap();

    assert_eq!(rob_out.rgb, fast_out.rgb);
    // x=0: donor u=1 (sky 255, val 0) -> cov 2
    // x=1: donor u=2 (sky 255, val 0.4) -> cov 2
    // x=2: donor u=3 (sky 0 < 128 -> skipped!) -> cov 1
    // x=3,4: sky == 0 -> skipped on donor, only base contributed -> cov 1
    assert_eq!(maps.coverage, vec![2, 2, 1, 1, 1]);
    assert_eq!(maps.high, vec![0; 5]);
    assert_eq!(maps.low, vec![0; 5]);

    // Edge coverage test with progressive shifts across 5 frames
    let base6 = constant_frame(6, 1, [0.1; 3]);
    let mut edge_stack = RobustStack::new(6, 1, 0.001, 3.0).unwrap();
    for shift in 0..5 {
        let mut frame = constant_frame(6, 1, [0.1; 3]);
        if shift == 0 {
            frame.rgb[0] = [0.9; 3]; // transient at x=0 (covered by all 5)
            frame.rgb[5] = [0.9; 3]; // at x=5, only shift=0 covers x=5 (cov=1 -> kept!)
        }
        let w = if shift == 0 {
            None
        } else {
            Some(shifted_warp(6, 1, shift as f32, 0.0))
        };
        edge_stack
            .push(
                Sample {
                    frame: &frame,
                    warp: w,
                    sky: &[],
                    gain: 1.0,
                    offset: [0.0; 3],
                    weight: 1.0,
                },
                &stop,
            )
            .unwrap();
    }
    let (edge_out, edge_maps) = edge_stack.finish(&base6, &stop).unwrap();
    // x=0 gets shifts 0..=4 (5 samples, 1 high rejected -> cov=4)
    // x=1 gets shifts 0..=4 (5 samples, 0 rejected -> cov=5)
    // x=2 gets shifts 0..=3 (4 samples)
    // x=3 gets shifts 0..=2 (3 samples)
    // x=4 gets shifts 0..=1 (2 samples -> <3 no rejection)
    // x=5 gets shift 0 only (1 sample -> kept)
    assert_eq!(edge_maps.high, vec![1, 0, 0, 0, 0, 0]);
    assert_eq!(edge_maps.coverage, vec![4, 5, 4, 3, 2, 1]);
    assert!((edge_out.rgb[0][0] - 0.1).abs() < 1e-6);
    assert!((edge_out.rgb[5][0] - 0.9).abs() < 1e-6);
}

#[test]
fn warp_uses_distortion_model_when_present() {
    let stop = AtomicBool::new(false);
    let (w, h) = (64u32, 64u32);
    let base_align = Alignment {
        a: 1.0,
        b: 0.0,
        dx: 0.0,
        dy: 0.0,
        matches: 49,
        rms: 0.0,
    };

    // Build a 7x7 grid of stars with radial barrel distortion so distortion::fit accepts a Model
    let mut ref_stars = Vec::new();
    let mut donor_stars = Vec::new();
    let cx = 31.5f32;
    let cy = 31.5f32;
    let inv_r = 1.0 / (0.5 * (w as f32).hypot(h as f32));
    for gy in 0..7 {
        for gx in 0..7 {
            let x = 5.0 + gx as f32 * 9.0;
            let y = 5.0 + gy as f32 * 9.0;
            let u = (x - cx) * inv_r;
            let v = (y - cy) * inv_r;
            let r2 = u * u + v * v;
            let dx = 2.0 * u * r2;
            let dy = 2.0 * v * r2;
            ref_stars.push(Star {
                x,
                y,
                flux: 100.0,
                fwhm: 2.0,
                elongation: 1.0,
            });
            donor_stars.push(Star {
                x: x + dx,
                y: y + dy,
                flux: 100.0,
                fwhm: 2.0,
                elongation: 1.0,
            });
        }
    }

    let make_report = |stars: Vec<Star>| Report {
        width: w,
        height: h,
        stars,
        fwhm: 2.0,
        elongation: 1.0,
        background: 0.01,
        noise: 0.0002,
        quality: 1.0,
        streaks: Vec::new(),
    };
    let model = distortion::fit(
        &make_report(ref_stars),
        &make_report(donor_stars),
        base_align,
        &stop,
    )
    .unwrap()
    .expect("synthetic radial distortion should produce a model");

    let warp_with = Warp {
        transform: base_align,
        distortion: Some(model),
        original: [w, h],
    };
    let warp_without = Warp {
        transform: base_align,
        distortion: None,
        original: [w, h],
    };

    // Verify Warp::map dispatches to distortion::Model vs Alignment
    assert_eq!(warp_with.map(5.0, 5.0), model.map(5.0, 5.0));
    assert_eq!(warp_without.map(5.0, 5.0), base_align.map(5.0, 5.0));
    let [mx, my] = warp_with.map(5.0, 5.0);
    assert!((mx - 5.0).hypot(my - 5.0) > 0.5);

    // Verify both Stack and RobustStack sample through distortion::Model
    let mut donor = LinearFrame::zeros(w, h);
    for y in 0..h {
        for x in 0..w {
            donor.rgb[(y * w + x) as usize] = [x as f32 / w as f32, y as f32 / h as f32, 0.0];
        }
    }
    let base = LinearFrame::zeros(w, h);

    let mut fast = Stack::new(w, h, false, 0.0).unwrap();
    fast.push(&donor, Some(warp_with), &[], &stop).unwrap();
    let fast_out = fast.finish(&base, &stop).unwrap();

    let mut robust = RobustStack::new(w, h, 0.0, 0.0).unwrap();
    robust
        .push(
            Sample {
                frame: &donor,
                warp: Some(warp_with),
                sky: &[],
                gain: 1.0,
                offset: [0.0; 3],
                weight: 1.0,
            },
            &stop,
        )
        .unwrap();
    let (rob_out, _) = robust.finish(&base, &stop).unwrap();

    assert_eq!(fast_out.rgb, rob_out.rgb);
    // At corner (5, 5), warped coordinates differ significantly from identity (5/64, 5/64)
    let corner = rob_out.rgb[(5 * w + 5) as usize];
    assert!((corner[0] - mx / w as f32).abs() < 1e-4);
    assert!((corner[1] - my / h as f32).abs() < 1e-4);
}

#[test]
fn large_512_frame_stack_rejects_repeated_outliers_with_bounded_state() {
    assert_eq!(std::mem::size_of::<RobustPixel>(), 100);
    let stop = AtomicBool::new(false);
    let mut rng = Rng(0xDEAD_BEEF_1234_5678);

    // 100-frame adversarial case: 20 high outliers arriving FIRST before 80 clean frames
    let mut adv_vals = Vec::with_capacity(100);
    for i in 0..20 {
        adv_vals.push(0.20 + 0.03 * i as f32);
    }
    for _ in 0..80 {
        adv_vals.push(rng.gauss(0.01, 0.0002));
    }
    let adv_ws = vec![1.0; 100];
    let (m_adv, hi_adv, lo_adv, cov_adv) = stack_1d_values(&adv_vals, &adv_ws, 0.0002, 3.0);
    assert!((m_adv - 0.01).abs() < 1e-4, "adversarial mean={m_adv}");
    assert_eq!(hi_adv, 20);
    assert_eq!(lo_adv, 0);
    assert_eq!(cov_adv, 80);

    // Full 512-frame sequence across 4 pixels: clean sky, 30 high + 20 low, bright star, signed sky
    let base = constant_frame(4, 1, [0.0; 3]);
    let mut stack = RobustStack::new(4, 1, 0.0002, 3.0).unwrap();
    for i in 0..512 {
        let mut frame = constant_frame(4, 1, [0.0; 3]);
        frame.rgb[0] = [rng.gauss(0.01, 0.0002); 3];
        frame.rgb[1] = if i < 30 {
            [0.30 + 0.02 * (i as f32); 3]
        } else if i < 50 {
            [-0.05; 3]
        } else {
            [rng.gauss(0.01, 0.0002); 3]
        };
        frame.rgb[2] = [rng.gauss(1.0, 0.02); 3];
        frame.rgb[3] = if i % 25 == 0 {
            [-0.20; 3]
        } else {
            [rng.gauss(-0.001, 0.0002); 3]
        };
        stack
            .push(
                Sample {
                    frame: &frame,
                    warp: None,
                    sky: &[],
                    gain: 1.0,
                    offset: [0.0; 3],
                    weight: 0.5 + (i % 5) as f32 * 0.25,
                },
                &stop,
            )
            .unwrap();
    }

    let (out, maps) = stack.finish(&base, &stop).unwrap();
    assert!((out.rgb[0][0] - 0.01).abs() < 1e-4);
    assert!(maps.coverage[0] >= 505);

    assert!((out.rgb[1][0] - 0.01).abs() < 1e-4);
    assert!(maps.high[1] >= 30 && maps.high[1] <= 34);
    assert!(maps.low[1] >= 20 && maps.low[1] <= 24);
    assert_eq!(maps.high[1] + maps.low[1] + maps.coverage[1], 512);

    assert!((out.rgb[2][0] - 1.0).abs() < 0.01);
    assert!(maps.coverage[2] >= 500);

    assert!((out.rgb[3][0] - (-0.001)).abs() < 1e-4);
    assert!(maps.low[3] >= 21 && maps.low[3] <= 25);
    assert_eq!(maps.high[3] + maps.low[3] + maps.coverage[3], 512);
}

#[test]
fn validation_non_finite_skipping_and_cancellation() {
    let stop = AtomicBool::new(false);

    // Invalid constructor parameters
    assert!(matches!(
        RobustStack::new(0, 10, 0.0, 3.0),
        Err(StackError::Invalid)
    ));
    assert!(matches!(
        RobustStack::new(10, 0, 0.0, 3.0),
        Err(StackError::Invalid)
    ));
    assert!(matches!(
        RobustStack::new(10000, 10000, 0.0, 3.0),
        Err(StackError::Invalid)
    ));
    assert!(matches!(
        RobustStack::new(4, 4, -0.1, 3.0),
        Err(StackError::Invalid)
    ));
    assert!(matches!(
        RobustStack::new(4, 4, f32::NAN, 3.0),
        Err(StackError::Invalid)
    ));
    assert!(matches!(
        RobustStack::new(4, 4, 0.0, -1.0),
        Err(StackError::Invalid)
    ));
    assert!(matches!(
        RobustStack::new(4, 4, 0.0, 1.99),
        Err(StackError::Invalid)
    ));
    assert!(matches!(
        RobustStack::new(4, 4, 0.0, 6.01),
        Err(StackError::Invalid)
    ));
    assert!(matches!(
        RobustStack::new(4, 4, 0.0, f32::NAN),
        Err(StackError::Invalid)
    ));
    assert!(matches!(
        RobustStack::new(4, 4, 0.0, f32::INFINITY),
        Err(StackError::Invalid)
    ));
    assert!(RobustStack::new(4, 4, 0.0, 0.0).is_ok());
    assert!(RobustStack::new(4, 4, 0.0, 2.0).is_ok());
    assert!(RobustStack::new(4, 4, 0.0, 6.0).is_ok());

    // Empty finish
    let frame = constant_frame(4, 4, [0.1; 3]);
    let empty = RobustStack::new(4, 4, 0.0, 3.0).unwrap();
    assert!(matches!(
        empty.finish(&frame, &stop),
        Err(StackError::Empty)
    ));

    // Invalid sample parameters
    let mut stack = RobustStack::new(4, 4, 0.001, 3.0).unwrap();
    assert!(matches!(
        stack.push(
            Sample {
                sky: &[255],
                ..plain_sample(&frame)
            },
            &stop
        ),
        Err(StackError::Invalid)
    ));
    assert!(matches!(
        stack.push(
            Sample {
                gain: 0.0,
                ..plain_sample(&frame)
            },
            &stop
        ),
        Err(StackError::Invalid)
    ));
    assert!(matches!(
        stack.push(
            Sample {
                gain: -1.0,
                ..plain_sample(&frame)
            },
            &stop
        ),
        Err(StackError::Invalid)
    ));
    assert!(matches!(
        stack.push(
            Sample {
                offset: [0.0, f32::NAN, 0.0],
                ..plain_sample(&frame)
            },
            &stop
        ),
        Err(StackError::Invalid)
    ));
    assert!(matches!(
        stack.push(
            Sample {
                weight: 0.0,
                ..plain_sample(&frame)
            },
            &stop
        ),
        Err(StackError::Invalid)
    ));
    assert!(matches!(
        stack.push(
            Sample {
                weight: -2.0,
                ..plain_sample(&frame)
            },
            &stop
        ),
        Err(StackError::Invalid)
    ));

    // Non-finite pixel values in donor are skipped without poisoning valid samples
    let mut nan_frame = constant_frame(4, 4, [0.1; 3]);
    nan_frame.rgb[0] = [f32::NAN, 0.1, 0.1];
    nan_frame.rgb[1] = [0.1, f32::INFINITY, 0.1];
    stack.push(plain_sample(&nan_frame), &stop).unwrap();
    stack.push(plain_sample(&frame), &stop).unwrap();

    // Pre-cancelled push returns Cancelled without corrupting stack
    stop.store(true, Ordering::Relaxed);
    assert!(matches!(
        stack.push(plain_sample(&frame), &stop),
        Err(StackError::Cancelled)
    ));
    stop.store(false, Ordering::Relaxed);
    stack.push(plain_sample(&frame), &stop).unwrap();

    // Invalid base dimensions on finish
    let wrong_base = constant_frame(2, 2, [0.0; 3]);
    let mut s_bad_base = RobustStack::new(4, 4, 0.0, 3.0).unwrap();
    s_bad_base.push(plain_sample(&frame), &stop).unwrap();
    assert!(matches!(
        s_bad_base.finish(&wrong_base, &stop),
        Err(StackError::Invalid)
    ));

    // Cancelled finish
    let mut s_cancel = RobustStack::new(4, 4, 0.0, 3.0).unwrap();
    s_cancel.push(plain_sample(&frame), &stop).unwrap();
    stop.store(true, Ordering::Relaxed);
    assert!(matches!(
        s_cancel.finish(&frame, &stop),
        Err(StackError::Cancelled)
    ));

    // Finalize original stack (clean after pre-cancel retry) and check non-finite skip counts
    stop.store(false, Ordering::Relaxed);
    let (out, maps) = stack.finish(&frame, &stop).unwrap();
    assert_eq!(maps.coverage[0], 2);
    assert_eq!(maps.coverage[1], 2);
    assert_eq!(maps.coverage[2], 3);
    assert!((out.rgb[0][0] - 0.1).abs() < 1e-6);

    // m2 codec invariants: never produces NaN or Inf
    assert_eq!(decode_m2(encode_m2(0.0)), 0.0);
    assert_eq!(decode_m2(encode_m2(-1.0)), 0.0);
    assert_eq!(decode_m2(encode_m2(f64::NAN)), 0.0);
    assert_eq!(decode_m2(encode_m2(f64::INFINITY)), 0.0);
    let huge_dec = decode_m2(encode_m2(1e38));
    assert!(huge_dec.is_finite() && huge_dec > 1e37);
    let small_dec = decode_m2(encode_m2(4e-8));
    assert!((small_dec - 4e-8).abs() / 4e-8 < 0.005);
}

#[test]
fn maps_type_and_invariants_across_sigma_bounds() {
    for sigma in [2.0f32, 3.0, 3.5, 6.0] {
        let stop = AtomicBool::new(false);
        let base = constant_frame(2, 1, [0.01; 3]);
        let mut stack = RobustStack::new(2, 1, 0.0002, sigma).unwrap();
        for i in 0..8 {
            let mut f = constant_frame(2, 1, [0.01; 3]);
            if i == 0 {
                f.rgb[0] = [0.50; 3];
                f.rgb[1] = [-0.50; 3];
            }
            stack.push(plain_sample(&f), &stop).unwrap();
        }
        let (out, maps): (LinearFrame, Maps) = stack.finish(&base, &stop).unwrap();
        assert!((out.rgb[0][0] - 0.01).abs() < 1e-6);
        assert!((out.rgb[1][0] - 0.01).abs() < 1e-6);
        assert_eq!(maps.high, vec![1, 0]);
        assert_eq!(maps.low, vec![0, 1]);
        assert_eq!(maps.coverage, vec![7, 7]);
    }
}

#[test]
fn banded_stack_matches_full_with_warp_sky_and_rejects_invalid_ranges() {
    let stop = AtomicBool::new(false);
    let (w, h, split) = (8u32, 6u32, 3u32);

    // Invalid band ranges
    for (first, rows) in [(0, 0), (6, 1), (4, 3), (u32::MAX, 1), (1, u32::MAX)] {
        assert!(matches!(
            RobustStack::band(w, h, first, rows, 0.0002, 3.0),
            Err(StackError::Invalid)
        ));
    }

    // Sky mask with top 4 rows sky and bottom 2 rows ground
    let mut sky = vec![255u8; (w * h) as usize];
    sky[(4 * w) as usize..].fill(0);

    let mut base = constant_frame(w, h, [-0.02, 0.01, 0.03]);
    for y in 0..h {
        for x in 0..w {
            base.rgb[(y * w + x) as usize] = [
                0.01 + 0.001 * x as f32,
                0.01 + 0.002 * y as f32,
                -0.005 + 0.0005 * (x + y) as f32,
            ];
        }
    }

    let mut frames = Vec::new();
    for i in 0..6 {
        let mut f = base.clone();
        if i == 0 {
            f.rgb[(w + 2) as usize] = [0.95; 3]; // high outlier in band 0
            f.rgb[(3 * w + 3) as usize] = [-0.50; 3]; // low outlier in band 1
        }
        frames.push(f);
    }

    for sigma in [0.0f32, 3.0f32] {
        let mut full = RobustStack::new(w, h, 0.0002, sigma).unwrap();
        let mut top = RobustStack::band(w, h, 0, split, 0.0002, sigma).unwrap();
        let mut bot = RobustStack::band(w, h, split, h - split, 0.0002, sigma).unwrap();

        for (i, frame) in frames.iter().enumerate() {
            let warp = (i > 0).then(|| shifted_warp(w * 2, h * 2, (i % 3) as f32 * 0.5, 0.5));
            let sample = Sample {
                frame,
                warp,
                sky: &sky,
                gain: 1.0 + 0.05 * (i % 2) as f32,
                offset: [-0.001, 0.0, 0.001],
                weight: 1.0 + (i % 3) as f32,
            };
            full.push(sample, &stop).unwrap();
            top.push(sample, &stop).unwrap();
            bot.push(sample, &stop).unwrap();
        }

        let (full_out, full_maps) = full.finish(&base, &stop).unwrap();
        let (top_out, top_maps) = top.finish(&base, &stop).unwrap();
        let (bot_out, bot_maps) = bot.finish(&base, &stop).unwrap();

        assert_eq!((top_out.width, top_out.height), (w, split));
        assert_eq!((bot_out.width, bot_out.height), (w, h - split));
        assert_eq!(top_maps.coverage.len(), (w * split) as usize);
        assert_eq!(bot_maps.coverage.len(), (w * (h - split)) as usize);

        let mut merged_rgb = top_out.rgb;
        merged_rgb.extend_from_slice(&bot_out.rgb);
        let mut merged_hi = top_maps.high;
        merged_hi.extend_from_slice(&bot_maps.high);
        let mut merged_lo = top_maps.low;
        merged_lo.extend_from_slice(&bot_maps.low);
        let mut merged_cov = top_maps.coverage;
        merged_cov.extend_from_slice(&bot_maps.coverage);

        assert_eq!(merged_rgb, full_out.rgb);
        assert_eq!(merged_hi, full_maps.high);
        assert_eq!(merged_lo, full_maps.low);
        assert_eq!(merged_cov, full_maps.coverage);
    }
}
