use super::*;
use crate::{LinearFrame, rec2020_luminance};
use std::sync::atomic::AtomicBool;

fn solid_frame(w: u32, h: u32, rgb: [f32; 3]) -> LinearFrame {
    LinearFrame {
        width: w,
        height: h,
        rgb: vec![rgb; (w as usize) * (h as usize)],
    }
}

fn add_pixel(frame: &mut LinearFrame, x: u32, y: u32, delta: [f32; 3]) {
    let idx = (y as usize) * (frame.width as usize) + (x as usize);
    for c in 0..3 {
        frame.rgb[idx][c] += delta[c];
    }
}

fn add_gaussian_star(frame: &mut LinearFrame, cx: f32, cy: f32, amp: [f32; 3], sigma: f32) {
    let radius = (sigma * 3.0).ceil() as i32;
    let w = frame.width as i32;
    let h = frame.height as i32;
    let ix = cx.round() as i32;
    let iy = cy.round() as i32;
    let inv2s2 = 0.5 / (sigma * sigma);

    for dy in -radius..=radius {
        let py = iy + dy;
        if py < 0 || py >= h {
            continue;
        }
        for dx in -radius..=radius {
            let px = ix + dx;
            if px < 0 || px >= w {
                continue;
            }
            let d2 = (px as f32 - cx).powi(2) + (py as f32 - cy).powi(2);
            let falloff = (-d2 * inv2s2).exp();
            let idx = (py as usize) * (frame.width as usize) + (px as usize);
            for c in 0..3 {
                frame.rgb[idx][c] += amp[c] * falloff;
            }
        }
    }
}

/// Deterministic zero-mean pseudo-Gaussian noise for reproducible tests.
fn det_noise(seed: u64, sigma: f32) -> f32 {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut sum = 0.0f32;
    for _ in 0..6 {
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        let u = ((x >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
        sum += u;
    }
    // Sum of 6 Uniform[0, 1) has mean 3.0 and variance 0.5 -> std = sqrt(0.5).
    (sum - 3.0) * std::f32::consts::SQRT_2 * sigma
}

fn assert_serde_traits<T: serde::Serialize + for<'de> serde::Deserialize<'de>>() {}

#[test]
fn settings_defaults_and_validation_reject_invalid_inputs() {
    assert_serde_traits::<Settings>();
    let defaults = Settings::default();
    assert_eq!(
        defaults,
        Settings {
            fade: 0.0,
            gap: 0.0
        }
    );

    assert!(matches!(
        Trails::new(0, 16, defaults),
        Err(TrailError::InvalidDimensions {
            width: 0,
            height: 16
        })
    ));
    assert!(matches!(
        Trails::new(16, 0, defaults),
        Err(TrailError::InvalidDimensions {
            width: 16,
            height: 0
        })
    ));
    assert!(matches!(
        Trails::new(20_000, 20_000, defaults),
        Err(TrailError::InvalidDimensions { .. })
    ));

    for bad_fade in [-1.01, 1.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(matches!(
            Trails::new(
                8,
                8,
                Settings {
                    fade: bad_fade,
                    gap: 0.0
                }
            ),
            Err(TrailError::InvalidFade { .. })
        ));
    }
    for bad_gap in [-0.01, 1.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(matches!(
            Trails::new(
                8,
                8,
                Settings {
                    fade: 0.0,
                    gap: bad_gap
                }
            ),
            Err(TrailError::InvalidGap { .. })
        ));
    }

    let cancel = AtomicBool::new(false);
    let mut trails = Trails::new(8, 8, defaults).unwrap();
    let ok_frame = solid_frame(8, 8, [0.05; 3]);

    for bad_pos in [-0.01, 1.01, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            trails.push(&ok_frame, bad_pos, &cancel),
            Err(TrailError::InvalidPosition { .. })
        ));
    }

    let wrong_dims = solid_frame(4, 8, [0.05; 3]);
    assert!(matches!(
        trails.push(&wrong_dims, 0.5, &cancel),
        Err(TrailError::DimensionMismatch { role: "frame", .. })
    ));

    let short_buf = LinearFrame {
        width: 8,
        height: 8,
        rgb: vec![[0.0; 3]; 10],
    };
    assert!(matches!(
        trails.push(&short_buf, 0.5, &cancel),
        Err(TrailError::InvalidPixelBuffer { role: "frame", .. })
    ));

    // Finishing with zero pushed frames fails cleanly.
    let empty_trails = Trails::new(8, 8, defaults).unwrap();
    assert!(matches!(
        empty_trails.finish(&ok_frame, &[], &cancel),
        Err(TrailError::NoFrames)
    ));

    // Base dimension, base buffer, and sky mask mismatches fail cleanly.
    trails.push(&ok_frame, 0.0, &cancel).unwrap();
    let err = trails.finish(&wrong_dims, &[], &cancel).unwrap_err();
    assert!(matches!(
        err,
        TrailError::DimensionMismatch { role: "base", .. }
    ));
    assert!(!err.to_string().is_empty());

    let mut trails2 = Trails::new(8, 8, defaults).unwrap();
    trails2.push(&ok_frame, 0.0, &cancel).unwrap();
    assert!(matches!(
        trails2.finish(&short_buf, &[], &cancel),
        Err(TrailError::InvalidPixelBuffer { role: "base", .. })
    ));

    let mut trails3 = Trails::new(8, 8, defaults).unwrap();
    trails3.push(&ok_frame, 0.0, &cancel).unwrap();
    let bad_mask = vec![255u8; 7];
    let mask_err = trails3.finish(&ok_frame, &bad_mask, &cancel).unwrap_err();
    assert!(matches!(
        mask_err,
        TrailError::InvalidSkyMask {
            expected: 64,
            actual: 7
        }
    ));
    assert!(mask_err.to_string().contains("64"));
}

#[test]
fn preserves_star_color_hdr_headroom_and_clean_noisy_static_sky() {
    let w = 32;
    let h = 24;
    let true_sky = [0.03, 0.05, 0.09];
    let warm_star = [2.4, 0.96, 0.24]; // HDR > 1.0 warm orange star
    let cool_star = [0.25, 0.60, 1.80]; // HDR > 1.0 cool blue star
    let noise_sigma = 0.004;
    let cancel = AtomicBool::new(false);

    let mut trails = Trails::new(w, h, Settings::default()).unwrap();
    let num_frames = 40;
    for f in 0..num_frames {
        let mut frame = solid_frame(w, h, true_sky);
        for (i, px) in frame.rgb.iter_mut().enumerate() {
            for (c, ch) in px.iter_mut().enumerate() {
                let seed = ((f as u64) << 24) ^ ((i as u64) << 3) ^ (c as u64 + 1);
                *ch = (*ch + det_noise(seed, noise_sigma)).max(0.0);
            }
        }
        // Move stars smoothly along two rows so each star touches distinct x positions.
        let sx = 4 + (f / 2) as u32;
        if sx < w - 2 {
            add_pixel(&mut frame, sx, 6, warm_star);
            add_pixel(&mut frame, sx, 16, cool_star);
        }
        let pos = f as f32 / (num_frames - 1) as f32;
        trails.push(&frame, pos, &cancel).unwrap();
    }

    let base = solid_frame(w, h, true_sky);
    let out = trails.finish(&base, &[], &cancel).unwrap();

    // Check star chromaticity & HDR preservation at mid-trail pixels.
    let warm_px = out.get(12, 6);
    let warm_ex = [
        warm_px[0] - true_sky[0],
        warm_px[1] - true_sky[1],
        warm_px[2] - true_sky[2],
    ];
    assert!(
        warm_px[0] > 2.0,
        "expected HDR highlight > 2.0, got {warm_px:?}"
    );
    assert!(
        (warm_ex[0] / warm_ex[1] - warm_star[0] / warm_star[1]).abs() < 0.08,
        "warm star R/G ratio drifted: {warm_ex:?}"
    );
    assert!(
        (warm_ex[1] / warm_ex[2] - warm_star[1] / warm_star[2]).abs() < 0.15,
        "warm star G/B ratio drifted: {warm_ex:?}"
    );

    let cool_px = out.get(12, 16);
    let cool_ex = [
        cool_px[0] - true_sky[0],
        cool_px[1] - true_sky[1],
        cool_px[2] - true_sky[2],
    ];
    assert!(cool_px[2] > 1.5, "expected HDR blue > 1.5, got {cool_px:?}");
    assert!(
        (cool_ex[2] / cool_ex[0] - cool_star[2] / cool_star[0]).abs() < 0.25,
        "cool star B/R ratio drifted: {cool_ex:?}"
    );

    // Check untouched static sky region: must stay close to true_sky without +3*sigma lift.
    let mut sum_err = [0.0f32; 3];
    let mut count = 0usize;
    for y in 0..4 {
        for x in 0..w {
            let px = out.get(x, y);
            for c in 0..3 {
                sum_err[c] += px[c] - true_sky[c];
            }
            count += 1;
        }
    }
    for (c, &err) in sum_err.iter().enumerate() {
        let mean_bias = (err / count as f32).abs();
        assert!(
            mean_bias < 0.002,
            "static sky channel {c} lifted by {mean_bias:.5} (naive max would lift ~0.009)"
        );
    }
}

#[test]
fn directional_fade_supports_zero_positive_negative_and_partial_strengths() {
    let w = 24;
    let h = 12;
    let sky = [0.04, 0.06, 0.10];
    let star = [1.0, 0.5, 0.2];
    let cancel = AtomicBool::new(false);

    let run = |fade: f32| -> LinearFrame {
        let mut trails = Trails::new(w, h, Settings { fade, gap: 0.0 }).unwrap();
        let positions = [0.0, 0.25, 0.5, 0.75, 1.0];
        for (i, &pos) in positions.iter().enumerate() {
            let mut frame = solid_frame(w, h, sky);
            add_pixel(&mut frame, 4 + (i as u32) * 3, 6, star);
            trails.push(&frame, pos, &cancel).unwrap();
        }
        let base = solid_frame(w, h, sky);
        trails.finish(&base, &[], &cancel).unwrap()
    };

    let no_fade = run(0.0);
    let fwd_full = run(1.0);
    let rev_full = run(-1.0);
    let fwd_half = run(0.5);

    let xs = [4u32, 7, 10, 13, 16];
    let lumas = |f: &LinearFrame| -> Vec<f32> {
        xs.iter().map(|&x| rec2020_luminance(f.get(x, 6))).collect()
    };

    let l_none = lumas(&no_fade);
    let l_fwd = lumas(&fwd_full);
    let l_rev = lumas(&rev_full);
    let l_half = lumas(&fwd_half);
    let sky_y = rec2020_luminance(sky);
    let full_y = rec2020_luminance([sky[0] + star[0], sky[1] + star[1], sky[2] + star[2]]);

    // fade == 0.0: uniform full brightness across every position.
    for &l in &l_none {
        assert!(
            (l - full_y).abs() < 1e-4,
            "expected uniform full star, got {l_none:?}"
        );
    }

    // fade == +1.0: fades from static sky at pos=0.0 up to full brightness at pos=1.0.
    assert!(
        (l_fwd[0] - sky_y).abs() < 1e-4,
        "tail tip should blend to sky: {l_fwd:?}"
    );
    assert!(
        (l_fwd[4] - full_y).abs() < 1e-4,
        "comet head should be full: {l_fwd:?}"
    );
    for pair in l_fwd.windows(2) {
        assert!(
            pair[1] > pair[0],
            "forward fade must strictly increase: {l_fwd:?}"
        );
    }

    // fade == -1.0: exact mirror symmetry of fade == +1.0.
    for i in 0..xs.len() {
        assert!(
            (l_fwd[i] - l_rev[xs.len() - 1 - i]).abs() < 1e-4,
            "reverse fade should mirror forward fade: fwd={l_fwd:?}, rev={l_rev:?}"
        );
    }

    // fade == +0.5: partial fade keeps tail strictly between sky and full brightness.
    assert!(l_half[0] > sky_y + 0.05 && l_half[0] < full_y - 0.1);
    assert!((l_half[4] - full_y).abs() < 1e-4);

    // Chromaticity of the fading star excess stays constant along the tail.
    let mid_px = fwd_full.get(10, 6);
    let mid_ex = [mid_px[0] - sky[0], mid_px[1] - sky[1], mid_px[2] - sky[2]];
    assert!((mid_ex[0] / mid_ex[1] - 2.0).abs() < 1e-3);
    assert!((mid_ex[0] / mid_ex[2] - 5.0).abs() < 1e-3);
}

#[test]
fn directional_gap_reduction_fills_along_trail_and_avoids_parallel_or_arbitrary_bridges() {
    let w = 40;
    let h = 24;
    let sky = [0.02, 0.03, 0.05];
    let orange = [1.0, 0.45, 0.10];
    let blue = [0.10, 0.40, 1.0];
    let cancel = AtomicBool::new(false);

    // Two parallel identical-color dashed trails separated by ONLY 1 dark pixel row (y=6 and y=8,
    // dark lane at y=7), plus an unrelated blue star near the top right at a different frame.
    let run = |gap: f32, fade: f32| -> LinearFrame {
        let mut trails = Trails::new(w, h, Settings { fade, gap }).unwrap();
        let steps = 6;
        for f in 0..steps {
            let mut frame = solid_frame(w, h, sky);
            let x = 4 + (f as u32) * 3; // 2-pixel gap between consecutive exposures
            add_pixel(&mut frame, x, 6, orange);
            add_pixel(&mut frame, x, 8, orange);
            // Stationary/unrelated blue star on frame 5 only, 2 pixels above trail 1.
            if f == steps - 1 {
                add_pixel(&mut frame, 7, 4, blue);
            }
            let pos = f as f32 / (steps - 1) as f32;
            trails.push(&frame, pos, &cancel).unwrap();
        }
        let base = solid_frame(w, h, sky);
        trails.finish(&base, &[], &cancel).unwrap()
    };

    let out_0 = run(0.0, 0.0);
    let out_half = run(0.5, 0.0);
    let out_full = run(1.0, 0.0);
    let sky_y = rec2020_luminance(sky);
    let full_y = rec2020_luminance([sky[0] + orange[0], sky[1] + orange[1], sky[2] + orange[2]]);

    // Gap pixel (5, 6) between (4, 6) and (7, 6): scales monotonically with `gap`.
    let g0 = rec2020_luminance(out_0.get(5, 6));
    let gh = rec2020_luminance(out_half.get(5, 6));
    let gf = rec2020_luminance(out_full.get(5, 6));
    assert!(
        (g0 - sky_y).abs() < 1e-4,
        "gap=0 should leave gap untouched"
    );
    assert!(
        gh > g0 + 0.1 && gh < gf - 0.1,
        "gap=0.5 should be intermediate: {g0}, {gh}, {gf}"
    );
    assert!(
        (gf - full_y).abs() < 1e-3,
        "gap=1.0 should bridge cleanly: got {gf}, expected {full_y}"
    );

    // Gap fill preserves exact orange star chromaticity.
    let gap_px = out_full.get(5, 6);
    let gap_ex = [gap_px[0] - sky[0], gap_px[1] - sky[1], gap_px[2] - sky[2]];
    assert!((gap_ex[0] / gap_ex[1] - orange[0] / orange[1]).abs() < 1e-2);

    // Parallel dark lane y=7 between trail 1 (y=6) and trail 2 (y=8) must remain 100% untouched.
    for x in 0..w {
        let lane_y = rec2020_luminance(out_full.get(x, 7));
        assert!(
            (lane_y - sky_y).abs() < 1e-4,
            "parallel dark lane bridged at ({x}, 7): got {lane_y}, sky {sky_y}"
        );
    }

    // No fake bridge before trail start (x=3) or after trail end (x=20), and no bridge to blue star.
    assert!((rec2020_luminance(out_full.get(3, 6)) - sky_y).abs() < 1e-4);
    assert!((rec2020_luminance(out_full.get(20, 6)) - sky_y).abs() < 1e-4);
    assert!((rec2020_luminance(out_full.get(7, 5)) - sky_y).abs() < 1e-4);

    // Gap reduction combined with directional fade interpolates smoothly along the fade ramp.
    let out_faded = run(1.0, 1.0);
    let a_y = rec2020_luminance(out_faded.get(10, 6));
    let mid_y = rec2020_luminance(out_faded.get(11, 6));
    let b_y = rec2020_luminance(out_faded.get(13, 6));
    assert!(
        mid_y > a_y && mid_y < b_y,
        "faded gap bridge should interpolate smoothly between endpoints: {a_y} < {mid_y} < {b_y}"
    );
}

#[test]
fn diagonal_and_curved_trails_fill_sharply_and_preserve_recorded_detail() {
    let w = 48;
    let h = 48;
    let sky = [0.02, 0.02, 0.04];
    let star = [0.9, 0.85, 0.6];
    let cancel = AtomicBool::new(false);

    // 45-degree dashed trail: (8, 8) -> (11, 11) -> (14, 14) -> (17, 17).
    let mut diag = Trails::new(
        w,
        h,
        Settings {
            fade: 0.0,
            gap: 1.0,
        },
    )
    .unwrap();
    for f in 0..4u32 {
        let mut frame = solid_frame(w, h, sky);
        let p = 8 + f * 3;
        add_pixel(&mut frame, p, p, star);
        diag.push(&frame, f as f32 / 3.0, &cancel).unwrap();
    }
    let base = solid_frame(w, h, sky);
    let out_diag = diag.finish(&base, &[], &cancel).unwrap();
    let sky_y = rec2020_luminance(sky);
    let full_y = rec2020_luminance([sky[0] + star[0], sky[1] + star[1], sky[2] + star[2]]);

    // On-diagonal gap pixels are filled; adjacent off-diagonal pixels remain sharp sky.
    assert!((rec2020_luminance(out_diag.get(9, 9)) - full_y).abs() < 1e-2);
    assert!((rec2020_luminance(out_diag.get(10, 10)) - full_y).abs() < 1e-2);
    assert!(
        (rec2020_luminance(out_diag.get(9, 10)) - sky_y).abs() < 1e-4,
        "off-diagonal pixel should not be blurred"
    );
    assert!(
        (rec2020_luminance(out_diag.get(10, 9)) - sky_y).abs() < 1e-4,
        "off-diagonal pixel should not be blurred"
    );

    // Continuous recorded trail with a bright sparkle must preserve exact recorded detail.
    let mut cont = Trails::new(
        w,
        h,
        Settings {
            fade: 0.0,
            gap: 1.0,
        },
    )
    .unwrap();
    let sparkle = [3.5, 2.0, 0.5];
    for f in 0..10u32 {
        let mut frame = solid_frame(w, h, sky);
        let col = if f == 5 { sparkle } else { star };
        add_pixel(&mut frame, 10 + f, 30, col);
        cont.push(&frame, f as f32 / 9.0, &cancel).unwrap();
    }
    let out_cont = cont.finish(&base, &[], &cancel).unwrap();
    let rec_sparkle = out_cont.get(15, 30);
    assert!((rec_sparkle[0] - (sky[0] + sparkle[0])).abs() < 1e-4);
    assert!((rec_sparkle[1] - (sky[1] + sparkle[1])).abs() < 1e-4);
    assert!((rec_sparkle[2] - (sky[2] + sparkle[2])).abs() < 1e-4);
    // Neighboring rows around continuous trail must stay completely crisp.
    assert!((rec2020_luminance(out_cont.get(15, 29)) - sky_y).abs() < 1e-4);
    assert!((rec2020_luminance(out_cont.get(15, 31)) - sky_y).abs() < 1e-4);
}

#[test]
fn sky_mask_protects_ground_feathers_horizon_and_blocks_ground_leakage() {
    let w = 24;
    let h = 16;
    let sky_col = [0.02, 0.04, 0.08];
    let ground_base = [0.22, 0.14, 0.07];
    let star = [1.2, 0.9, 0.5];
    let headlight = [4.0, 3.8, 3.2];
    let cancel = AtomicBool::new(false);

    let mut trails = Trails::new(
        w,
        h,
        Settings {
            fade: 0.0,
            gap: 1.0,
        },
    )
    .unwrap();
    for f in 0..5u32 {
        let mut frame = solid_frame(w, h, sky_col);
        // Star moving across sky near horizon (y=6), plus bright car headlight in ground (y=10..12).
        add_pixel(&mut frame, 3 + f * 3, 6, star);
        add_pixel(&mut frame, 3 + f * 3, 8, star); // On feathered horizon row (y=8).
        add_pixel(&mut frame, 3 + f * 3, 10, headlight); // Ground row right below horizon.
        trails.push(&frame, f as f32 / 4.0, &cancel).unwrap();
    }

    let mut base = solid_frame(w, h, sky_col);
    let mut sky_mask = vec![255u8; (w as usize) * (h as usize)];
    for y in 0..h {
        for x in 0..w {
            let idx = (y as usize) * (w as usize) + (x as usize);
            if y == 8 {
                sky_mask[idx] = 128; // Soft horizon feather
                base.rgb[idx] = ground_base;
            } else if y > 8 {
                sky_mask[idx] = 0; // Ground protected
                base.rgb[idx] = ground_base;
            }
        }
    }

    let out = trails.finish(&base, &sky_mask, &cancel).unwrap();

    // Every ground pixel (y > 8) must match `base` bit-for-bit despite headlights and gap=1.0.
    for y in 9..h {
        for x in 0..w {
            assert_eq!(
                out.get(x, y),
                ground_base,
                "ground pixel ({x}, {y}) was modified"
            );
        }
    }

    // Sky star trail (y=6) is intact and gap-filled.
    let sky_star = out.get(4, 6);
    assert!(rec2020_luminance(sky_star) > 0.8);

    // Feathered horizon pixel (y=8, mask=128) blends base and star trail smoothly.
    let horizon = out.get(3, 8);
    let alpha = 128.0 / 255.0;
    let expected_r = ground_base[0] * (1.0 - alpha) + (sky_col[0] + star[0]) * alpha;
    assert!(
        (horizon[0] - expected_r).abs() < 1e-3,
        "feathered horizon mismatch: got {}, expected {}",
        horizon[0],
        expected_r
    );
}

#[test]
fn cancellation_aborts_push_and_finish_cleanly() {
    let w = 16;
    let h = 16;
    let frame = solid_frame(w, h, [0.05; 3]);

    // Cancelled before push.
    let cancel_push = AtomicBool::new(true);
    let mut t1 = Trails::new(w, h, Settings::default()).unwrap();
    assert_eq!(
        t1.push(&frame, 0.0, &cancel_push),
        Err(TrailError::Cancelled)
    );

    // Cancelled before finish (with gap=0 and gap=1).
    let ok = AtomicBool::new(false);
    let stop = AtomicBool::new(true);
    let mut t2 = Trails::new(
        w,
        h,
        Settings {
            fade: 0.5,
            gap: 1.0,
        },
    )
    .unwrap();
    t2.push(&frame, 0.0, &ok).unwrap();
    t2.push(&frame, 1.0, &ok).unwrap();
    assert!(matches!(
        t2.finish(&frame, &[], &stop),
        Err(TrailError::Cancelled)
    ));
}

#[test]
fn long_streaming_polar_sequence_produces_clean_curved_trails_with_bounded_state() {
    let w = 48;
    let h = 48;
    let cx = 24.0f32;
    let cy = 24.0f32;
    let radius = 15.0f32;
    let sky = [0.02, 0.03, 0.05];
    let star = [0.7, 0.9, 1.3];
    let cancel = AtomicBool::new(false);

    let mut trails = Trails::new(
        w,
        h,
        Settings {
            fade: 0.6,
            gap: 0.8,
        },
    )
    .unwrap();
    let total_frames = 220;
    for f in 0..total_frames {
        // Simulate occasional dropped frames to exercise curved gap bridging.
        if f == 110 || f == 111 {
            continue;
        }
        let pos = f as f32 / (total_frames - 1) as f32;
        let angle = pos * std::f32::consts::FRAC_PI_2;
        let sx = cx + radius * angle.cos();
        let sy = cy + radius * angle.sin();
        let mut frame = solid_frame(w, h, sky);
        add_gaussian_star(&mut frame, sx, sy, star, 0.75);
        trails.push(&frame, pos, &cancel).unwrap();
    }

    let base = solid_frame(w, h, sky);
    let out = trails.finish(&base, &[], &cancel).unwrap();

    // Verify early arc point is dimmer than late arc point (fade=0.6) and dropped gap filled.
    let early = out.get((cx + radius).round() as u32, cy.round() as u32);
    let mid_angle = std::f32::consts::FRAC_PI_4;
    let mid = out.get(
        (cx + radius * mid_angle.cos()).round() as u32,
        (cy + radius * mid_angle.sin()).round() as u32,
    );
    let late = out.get(cx.round() as u32, (cy + radius).round() as u32);
    let sky_y = rec2020_luminance(sky);

    assert!(rec2020_luminance(early) > sky_y + 0.05);
    assert!(rec2020_luminance(mid) > rec2020_luminance(early));
    assert!(rec2020_luminance(late) > rec2020_luminance(mid));
    // Pole interior far from the arc remains untouched static sky.
    assert!((rec2020_luminance(out.get(24, 24)) - sky_y).abs() < 1e-4);
}

#[test]
fn non_finite_pixels_are_sanitized_without_nan_propagation() {
    let w = 8;
    let h = 8;
    let cancel = AtomicBool::new(false);
    let mut trails = Trails::new(
        w,
        h,
        Settings {
            fade: 0.5,
            gap: 0.5,
        },
    )
    .unwrap();

    let mut f0 = solid_frame(w, h, [0.05, 0.05, 0.05]);
    f0.rgb[0] = [f32::NAN, f32::INFINITY, -0.5];
    let mut f1 = solid_frame(w, h, [0.05, 0.05, 0.05]);
    f1.rgb[1] = [f32::NEG_INFINITY, 0.5, f32::NAN];
    trails.push(&f0, 0.0, &cancel).unwrap();
    trails.push(&f1, 1.0, &cancel).unwrap();

    let mut base = solid_frame(w, h, [0.1, 0.1, 0.1]);
    base.rgb[2] = [f32::NAN, 0.2, 0.3];
    let mut mask = vec![255u8; (w * h) as usize];
    mask[2] = 0;

    let out = trails.finish(&base, &mask, &cancel).unwrap();
    for px in &out.rgb {
        for &c in px {
            assert!(c.is_finite(), "non-finite output pixel: {px:?}");
        }
    }
}

#[test]
fn curved_arc_multi_pixel_gap_fills_along_arc_without_radial_blur() {
    let w = 64;
    let h = 64;
    let cx = 12.0f32;
    let cy = 12.0f32;
    let radius = 32.0f32;
    let sky = [0.02, 0.03, 0.05];
    let star = [0.95, 0.85, 0.55];
    let cancel = AtomicBool::new(false);

    let run = |gap: f32| -> LinearFrame {
        let mut trails = Trails::new(w, h, Settings { fade: 0.0, gap }).unwrap();
        let total = 24usize;
        for f in 0..total {
            // Drop 2 consecutive frames in the middle of the arc (~4-pixel curved gap).
            if f == 11 || f == 12 {
                continue;
            }
            let pos = f as f32 / (total - 1) as f32;
            let angle = 0.1 + pos * 1.3;
            let sx = cx + radius * angle.cos();
            let sy = cy + radius * angle.sin();
            let mut frame = solid_frame(w, h, sky);
            add_gaussian_star(&mut frame, sx, sy, star, 0.8);
            trails.push(&frame, pos, &cancel).unwrap();
        }
        let base = solid_frame(w, h, sky);
        trails.finish(&base, &[], &cancel).unwrap()
    };

    let out_0 = run(0.0);
    let out_1 = run(1.0);
    let sky_y = rec2020_luminance(sky);

    // Midpoint of the dropped 2-frame gap (f = 11.5).
    let mid_angle: f32 = 0.1 + (11.5 / 23.0) * 1.3;
    let gx = (cx + radius * mid_angle.cos()).round() as u32;
    let gy = (cy + radius * mid_angle.sin()).round() as u32;
    let g0 = rec2020_luminance(out_0.get(gx, gy));
    let g1 = rec2020_luminance(out_1.get(gx, gy));
    assert!(g0 < sky_y + 0.15, "expected real gap at gap=0, got {g0}");
    assert!(
        g1 > g0 + 0.35,
        "expected curved gap to fill at gap=1: gap0={g0}, gap1={g1}"
    );

    // Pixels radially offset 4 pixels inside and outside the arc stay clean static sky.
    let inner_x = (cx + (radius - 4.0) * mid_angle.cos()).round() as u32;
    let inner_y = (cy + (radius - 4.0) * mid_angle.sin()).round() as u32;
    let outer_x = (cx + (radius + 4.0) * mid_angle.cos()).round() as u32;
    let outer_y = (cy + (radius + 4.0) * mid_angle.sin()).round() as u32;
    assert!((rec2020_luminance(out_1.get(inner_x, inner_y)) - sky_y).abs() < 1e-3);
    assert!((rec2020_luminance(out_1.get(outer_x, outer_y)) - sky_y).abs() < 1e-3);
}

#[test]
fn different_color_collinear_stars_are_not_falsely_bridged() {
    let w = 24;
    let h = 16;
    let sky = [0.02, 0.02, 0.04];
    let orange = [1.0, 0.35, 0.05];
    let blue = [0.05, 0.35, 1.0];
    let cancel = AtomicBool::new(false);

    let mut trails = Trails::new(
        w,
        h,
        Settings {
            fade: 0.0,
            gap: 1.0,
        },
    )
    .unwrap();
    // Establish horizontal motion with an orange star, then place an unrelated blue star
    // collinearly ahead of an orange dot on the next frame.
    let mut f0 = solid_frame(w, h, sky);
    add_pixel(&mut f0, 4, 4, orange);
    add_pixel(&mut f0, 6, 10, orange);
    let mut f1 = solid_frame(w, h, sky);
    add_pixel(&mut f1, 7, 4, orange);
    add_pixel(&mut f1, 10, 10, blue);
    let mut f2 = solid_frame(w, h, sky);
    add_pixel(&mut f2, 10, 4, orange);

    trails.push(&f0, 0.0, &cancel).unwrap();
    trails.push(&f1, 0.5, &cancel).unwrap();
    trails.push(&f2, 1.0, &cancel).unwrap();

    let base = solid_frame(w, h, sky);
    let out = trails.finish(&base, &[], &cancel).unwrap();
    let sky_y = rec2020_luminance(sky);

    // Same-color orange trail (y=4) bridges cleanly at x=5..6.
    assert!(rec2020_luminance(out.get(5, 4)) > 0.3);
    // Orange (6, 10) -> Blue (10, 10) must NOT be bridged at (8, 10).
    assert!(
        (rec2020_luminance(out.get(8, 10)) - sky_y).abs() < 1e-4,
        "different-color stars should not be bridged"
    );
}

#[test]
fn tiny_canvases_and_all_error_display_messages_work_cleanly() {
    let cancel = AtomicBool::new(false);

    // 1x1 canvas round-trip.
    let mut t1 = Trails::new(
        1,
        1,
        Settings {
            fade: 0.5,
            gap: 1.0,
        },
    )
    .unwrap();
    let p0 = solid_frame(1, 1, [0.2, 0.3, 0.4]);
    t1.push(&p0, 0.0, &cancel).unwrap();
    let out1 = t1.finish(&p0, &[], &cancel).unwrap();
    assert_eq!(out1.get(0, 0), [0.2, 0.3, 0.4]);

    // 1x10 vertical dashed trail.
    let sky = [0.02; 3];
    let star = [0.8, 0.8, 0.8];
    let mut tv = Trails::new(
        1,
        10,
        Settings {
            fade: 0.0,
            gap: 1.0,
        },
    )
    .unwrap();
    for f in 0..3u32 {
        let mut frame = solid_frame(1, 10, sky);
        add_pixel(&mut frame, 0, 1 + f * 3, star);
        tv.push(&frame, f as f32 / 2.0, &cancel).unwrap();
    }
    let outv = tv.finish(&solid_frame(1, 10, sky), &[], &cancel).unwrap();
    assert!(rec2020_luminance(outv.get(0, 2)) > 0.6);

    // Verify all TrailError variants format into actionable non-empty Display strings.
    let errors = [
        TrailError::Cancelled,
        TrailError::Interrupted,
        TrailError::InvalidDimensions {
            width: 0,
            height: 0,
        },
        TrailError::InvalidFade { value: 2.0 },
        TrailError::InvalidGap { value: -0.5 },
        TrailError::InvalidPosition { value: 1.5 },
        TrailError::DimensionMismatch {
            role: "frame",
            expected_w: 10,
            expected_h: 10,
            got_w: 8,
            got_h: 8,
        },
        TrailError::InvalidPixelBuffer {
            role: "base",
            expected: 100,
            actual: 50,
        },
        TrailError::InvalidSkyMask {
            expected: 100,
            actual: 99,
        },
        TrailError::NoFrames,
        TrailError::TooManyFrames { max: u32::MAX },
    ];
    for err in errors {
        let msg = err.to_string();
        assert!(!msg.trim().is_empty(), "empty Display for {err:?}");
    }
}
