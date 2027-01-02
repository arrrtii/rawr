use super::*;
use crate::astro::edit::Prepared;

fn scene(width: u32, height: u32, sample: impl Fn(f32, f32) -> [f32; 3]) -> LinearFrame {
    let mut frame = LinearFrame::zeros(width, height);
    let w = width as usize;
    for (i, p) in frame.rgb.iter_mut().enumerate() {
        *p = sample((i % w) as f32, (i / w) as f32);
    }
    frame
}

fn gaussian(x: f32, y: f32, cx: f32, cy: f32, sigma: f32) -> f32 {
    (-0.5 * ((x - cx).powi(2) + (y - cy).powi(2)) / sigma.powi(2)).exp()
}

fn tilted_sky(x: f32, y: f32) -> [f32; 3] {
    [
        0.02 + 0.0006 * x + 0.00015 * y,
        0.014 + 0.00025 * x + 0.0003 * y,
        0.01 + 0.0001 * x + 0.00045 * y,
    ]
}

fn assert_rgb_close(got: [f32; 3], expected: [f32; 3], tol: f32) {
    for c in 0..3 {
        assert!(
            (got[c] - expected[c]).abs() <= tol,
            "channel {c}: got {got:?}, expected {expected:?}, tol {tol}"
        );
    }
}

fn max_channel_diff(a: &LinearFrame, b: &LinearFrame) -> f32 {
    a.rgb
        .iter()
        .zip(&b.rgb)
        .map(|(p, q)| {
            (p[0] - q[0])
                .abs()
                .max((p[1] - q[1]).abs())
                .max((p[2] - q[2]).abs())
        })
        .fold(0.0f32, f32::max)
}

#[test]
fn synthetic_gaussian_stars_on_tilted_gradients_are_removed_cleanly() {
    let stop = AtomicBool::new(false);
    let stars_spec: [(f32, f32, f32, f32, [f32; 3]); 4] = [
        (42.0, 48.0, 2.4, 1.4, [0.75, 0.90, 1.0]),
        (124.0, 42.0, 0.45, 2.1, [1.0, 0.85, 0.55]),
        (88.0, 110.0, 6.0, 1.8, [1.0, 1.0, 0.95]),
        (152.0, 116.0, 0.08, 1.2, [0.85, 0.92, 1.0]),
    ];

    let background = scene(192, 160, tilted_sky);
    let frame = scene(192, 160, |x, y| {
        let mut rgb = tilted_sky(x, y);
        for &(cx, cy, peak, sigma, color) in &stars_spec {
            let g = peak * gaussian(x, y, cx, cy, sigma);
            for c in 0..3 {
                rgb[c] += g * color[c];
            }
        }
        rgb
    });

    // Mode 1: automatic PSF-aware detection (`stars = &[]`).
    let auto_sl = starless(&frame, &[], &stop).unwrap();
    let auto_err = max_channel_diff(&auto_sl, &background);
    assert!(
        auto_err < 2e-3,
        "expected clean linear gradient recovery without halos, max err = {auto_err}"
    );
    for &(cx, cy, _, _, _) in &stars_spec {
        assert_rgb_close(auto_sl.get(cx as u32, cy as u32), tilted_sky(cx, cy), 2e-3);
    }
    // Distant sky pixels stay bit-for-bit untouched.
    assert_eq!(auto_sl.get(10, 10), frame.get(10, 10));
    assert_eq!(auto_sl.get(180, 14), frame.get(180, 14));

    // Mode 2: seeded from `edit::Prepared::masks()[0]`.
    let prepared = Prepared::new(frame.clone(), 0.5, &stop).unwrap();
    let seeded_sl = starless(prepared.original(), prepared.masks()[0], &stop).unwrap();
    let seeded_err = max_channel_diff(&seeded_sl, &background);
    assert!(
        seeded_err < 2e-3,
        "expected clean Prepared-seeded recovery without wing halos, max err = {seeded_err}"
    );
}

#[test]
fn separable_faint_extended_object_is_preserved_even_with_superposed_star() {
    let stop = AtomicBool::new(false);
    let nebula_only = |x: f32, y: f32| -> [f32; 3] {
        let base = tilted_sky(x, y);
        let faint_cloud = (-0.5
            * ((x - 110.0).powi(2) / 16.0f32.powi(2) + (y - 80.0).powi(2) / 12.0f32.powi(2)))
        .exp();
        let bright_cloud = gaussian(x, y, 48.0, 112.0, 10.0);
        [
            base[0] + 0.014 * faint_cloud + 0.14 * bright_cloud,
            base[1] + 0.005 * faint_cloud + 0.12 * bright_cloud,
            base[2] + 0.002 * faint_cloud + 0.10 * bright_cloud,
        ]
    };

    let frame = scene(192, 160, |x, y| {
        let mut rgb = nebula_only(x, y);
        // Star right on top of the faint nebula, plus an isolated star.
        let s1 = 0.85 * gaussian(x, y, 118.0, 76.0, 1.4);
        let s2 = 1.60 * gaussian(x, y, 42.0, 40.0, 1.5);
        for c in 0..3 {
            rgb[c] += [0.7, 0.9, 1.0][c] * s1 + [1.0, 0.92, 0.8][c] * s2;
        }
        rgb
    });

    let sl = starless(&frame, &[], &stop).unwrap();

    // Extended faint nebula center (away from the star) and bright cloud are untouched.
    assert_eq!(sl.get(100, 84), frame.get(100, 84));
    assert_eq!(sl.get(48, 112), frame.get(48, 112));

    // Isolated star is removed back to the tilted gradient.
    assert_rgb_close(sl.get(42, 40), tilted_sky(42.0, 40.0), 2e-3);

    // Superposed star is removed while the underlying nebula brightness remains.
    let expected_under = nebula_only(118.0, 76.0);
    assert_rgb_close(sl.get(118, 76), expected_under, 4e-3);
    assert!(
        sl.get(118, 76)[0] > tilted_sky(118.0, 76.0)[0] + 0.006,
        "nebula flux beneath removed star should be preserved, got {:?}",
        sl.get(118, 76)
    );
}

#[test]
fn mask_override_honors_exclusions_all_zero_and_manual_paint_additions() {
    let stop = AtomicBool::new(false);
    let w = 160u32;
    let h = 128u32;
    let frame = scene(w, h, |x, y| {
        let mut rgb = tilted_sky(x, y);
        let star_a = 2.0 * gaussian(x, y, 40.0, 64.0, 1.4);
        let star_b = 2.0 * gaussian(x, y, 120.0, 64.0, 1.4);
        // Broad smooth bump ignored by auto-detection.
        let bump = 0.05 * gaussian(x, y, 80.0, 96.0, 9.0);
        for channel in &mut rgb {
            *channel += star_a + star_b + bump;
        }
        rgb
    });

    // 1. All-zero mask override preserves every pixel bit-for-bit.
    let all_zero = vec![0u8; (w * h) as usize];
    let untouched = starless(&frame, &all_zero, &stop).unwrap();
    assert_eq!(untouched.rgb, frame.rgb);

    // 2. Erase Star B from `Prepared::masks()[0]`: Star A removed, Star B preserved bit-for-bit.
    let mut prepared = Prepared::new(frame.clone(), 0.5, &stop).unwrap();
    let mut erase_b = vec![0u8; (w * h) as usize];
    for y in 48..=80usize {
        for x in 104..=136usize {
            erase_b[y * w as usize + x] = 255;
        }
    }
    prepared.paint_mask(0, &erase_b, true).unwrap();
    let selective = starless(prepared.original(), prepared.masks()[0], &stop).unwrap();
    assert_rgb_close(selective.get(40, 64), tilted_sky(40.0, 64.0), 3e-3);
    assert_eq!(selective.get(120, 64), frame.get(120, 64));

    // 3. Manual paint addition over the broad non-star bump removes it via interpolation.
    let auto_sl = starless(&frame, &[], &stop).unwrap();
    assert_eq!(auto_sl.get(80, 96), frame.get(80, 96));

    let mut manual_mask = vec![0u8; (w * h) as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let d = ((x as f32 - 80.0).powi(2) + (y as f32 - 96.0).powi(2)).sqrt();
            if d <= 18.0 {
                manual_mask[y * w as usize + x] = 255;
            }
        }
    }
    let painted_sl = starless(&frame, &manual_mask, &stop).unwrap();
    assert!(
        painted_sl.get(80, 96)[0] < frame.get(80, 96)[0] - 0.035,
        "manual mask paint should reconstruct across painted region, got {:?}",
        painted_sl.get(80, 96)
    );
    // Unpainted stars remain untouched when using the manual-only mask.
    assert_eq!(painted_sl.get(40, 64), frame.get(40, 64));
}

#[test]
fn hard_edges_are_preserved_and_bright_star_radius_is_capped() {
    let stop = AtomicBool::new(false);

    // 1. Noisy hard step edge and 90-degree bright corner yield zero false star removals.
    let mut seed = 1337u32;
    let mut edge_frame = scene(160, 128, |x, y| {
        if x >= 80.0 && y >= 40.0 {
            [0.85, 0.80, 0.75]
        } else {
            [0.02, 0.02, 0.02]
        }
    });
    for px in &mut edge_frame.rgb {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let n = ((seed >> 8) as f32 / 16_777_216.0 - 0.5) * 0.002;
        for c in px.iter_mut() {
            *c += n;
        }
    }
    let edge_sl = starless(&edge_frame, &[], &stop).unwrap();
    assert_eq!(
        edge_sl.rgb, edge_frame.rgb,
        "hard step edge and corner must not be detected as stars"
    );

    // 2. Star sitting 6 px above a hard bright horizon is removed without crossing the edge.
    let horizon_frame = scene(160, 128, |x, y| {
        if y >= 70.0 {
            [0.90, 0.85, 0.80]
        } else {
            let s = 2.0 * gaussian(x, y, 80.0, 64.0, 1.3);
            [0.02 + s, 0.02 + s, 0.02 + s]
        }
    });
    let horizon_sl = starless(&horizon_frame, &[], &stop).unwrap();
    assert_rgb_close(horizon_sl.get(80, 64), [0.02; 3], 0.02);
    for x in 60..=100u32 {
        assert_eq!(
            horizon_sl.get(x, 70),
            horizon_frame.get(x, 70),
            "hard bright horizon edge at ({x}, 70) must remain untouched"
        );
    }

    // 2b. Star sitting 6 px above a sharp dark silhouette (twilight sky) does not cross the cliff.
    let dark_cliff = scene(160, 128, |x, y| {
        if y >= 70.0 {
            [0.002, 0.002, 0.003]
        } else {
            let s = 2.0 * gaussian(x, y, 80.0, 64.0, 1.3);
            [0.30 + s, 0.28 + s, 0.34 + s]
        }
    });
    let dark_sl = starless(&dark_cliff, &[], &stop).unwrap();
    assert_rgb_close(dark_sl.get(80, 64), [0.30, 0.28, 0.34], 0.02);
    for x in 60..=100u32 {
        assert_eq!(
            dark_sl.get(x, 70),
            dark_cliff.get(x, 70),
            "hard dark silhouette edge at ({x}, 70) must remain untouched"
        );
    }

    // 3. Extremely bright wide star stays strictly inside `MAX_STAR_RADIUS`.
    let bright = scene(160, 160, |x, y| {
        let s = 500.0 * gaussian(x, y, 80.0, 80.0, 3.8);
        [0.02 + s; 3]
    });
    let bright_sl = starless(&bright, &[], &stop).unwrap();
    assert!(bright_sl.get(80, 80)[0] < 5.0);
    let outside = 80 + MAX_STAR_RADIUS as u32 + 2;
    assert_eq!(bright_sl.get(outside, 80), bright.get(outside, 80));
    assert_eq!(bright_sl.get(80, outside), bright.get(80, outside));
}

#[test]
fn hdr_signed_values_survive_starless_residual_and_mix_without_clamping() {
    let stop = AtomicBool::new(false);
    let signed_bg = |x: f32, y: f32| -> [f32; 3] {
        [
            -0.25 + 0.0008 * x,
            -0.15 + 0.0004 * y,
            -0.30 + 0.0003 * x - 0.0002 * y,
        ]
    };

    let frame = scene(160, 128, |x, y| {
        let mut rgb = signed_bg(x, y);
        // Bright HDR > 1.0 star and dim star whose peak stays strictly negative.
        let hdr_star = 48.0 * gaussian(x, y, 48.0, 60.0, 1.6);
        let neg_star = 0.10 * gaussian(x, y, 112.0, 70.0, 1.3);
        rgb[0] += hdr_star * 1.0 + neg_star * 0.8;
        rgb[1] += hdr_star * 0.85 + neg_star * 0.9;
        rgb[2] += hdr_star * 0.6 + neg_star * 1.0;
        rgb
    });

    assert!(frame.get(112, 70)[0] < 0.0 && frame.get(48, 60)[0] > 40.0);

    let sl = starless(&frame, &[], &stop).unwrap();
    assert_rgb_close(sl.get(48, 60), signed_bg(48.0, 60.0), 5e-3);
    assert_rgb_close(sl.get(112, 70), signed_bg(112.0, 70.0), 2e-3);
    assert!(sl.get(48, 60)[0] < 0.0, "negative baseline must not clamp");

    let res = residual(&frame, &sl, &stop).unwrap();
    assert_rgb_close(res.get(48, 60), [48.0, 40.8, 28.8], 5e-3);
    assert_rgb_close(res.get(112, 70), [0.08, 0.09, 0.10], 2e-3);
    assert_eq!(res.get(10, 10), [0.0; 3]);

    // Verify signed negative residual directly when starless > frame.
    let mut higher_sl = sl.clone();
    higher_sl.rgb[0] = [0.5, 0.5, 0.5];
    let signed_res = residual(&frame, &higher_sl, &stop).unwrap();
    assert!(signed_res.rgb[0][0] < -0.7);

    // Enhanced HDR mix (`amount = 2.0`) doubles the HDR star while keeping negative sky exact.
    let mut enhanced = frame.clone();
    mix(&mut enhanced, &sl, 2.0, &stop).unwrap();
    assert_eq!(enhanced.get(10, 10), frame.get(10, 10));
    assert!(enhanced.get(48, 60)[0] > 95.0);
}

#[test]
fn exact_recomposition_mix_modes_and_residual_match_within_f32() {
    let stop = AtomicBool::new(false);
    let frame = scene(160, 128, |x, y| {
        let mut rgb = tilted_sky(x, y);
        let s = 3.5 * gaussian(x, y, 72.0, 56.0, 1.5);
        rgb[0] += s * 0.9;
        rgb[1] += s * 0.95;
        rgb[2] += s * 1.1;
        rgb
    });

    let sl = starless(&frame, &[], &stop).unwrap();
    let res = residual(&frame, &sl, &stop).unwrap();

    // `starless + residual` reconstructs `frame` within f32 precision at every pixel.
    for (i, ((&orig, &base), &diff)) in frame.rgb.iter().zip(&sl.rgb).zip(&res.rgb).enumerate() {
        for c in 0..3 {
            let recomposed = base[c] + diff[c];
            let scale = orig[c].abs().max(base[c].abs()).max(1.0);
            let tol = 4.0 * f32::EPSILON * scale;
            assert!(
                (recomposed - orig[c]).abs() <= tol,
                "pixel {i} ch {c}: recomposed {recomposed} != orig {orig:?} (base={base:?}, diff={diff:?})"
            );
        }
    }

    // `amount = 0.0` is bit-for-bit `starless`.
    let mut zero = frame.clone();
    mix(&mut zero, &sl, 0.0, &stop).unwrap();
    assert_eq!(zero.rgb, sl.rgb);

    // `amount = 1.0` is EXACT bit-for-bit identity.
    let mut identity = frame.clone();
    mix(&mut identity, &sl, 1.0, &stop).unwrap();
    assert_eq!(identity.rgb, frame.rgb);
    for (a, b) in identity.rgb.iter().zip(&frame.rgb) {
        for c in 0..3 {
            assert_eq!(a[c].to_bits(), b[c].to_bits());
        }
    }

    // `amount = 0.5` sits midway between `starless` and `frame`.
    let mut half = frame.clone();
    mix(&mut half, &sl, 0.5, &stop).unwrap();
    let peak_mid = std::array::from_fn(|c| 0.5 * (sl.get(72, 56)[c] + frame.get(72, 56)[c]));
    assert_rgb_close(half.get(72, 56), peak_mid, 1e-5);
    assert_eq!(half.get(5, 5), frame.get(5, 5));

    // `amount = 2.0` doubles the star residual and leaves unmasked sky unchanged.
    let mut doubled = frame.clone();
    mix(&mut doubled, &sl, 2.0, &stop).unwrap();
    let peak_enh = std::array::from_fn(|c| frame.get(72, 56)[c] + res.get(72, 56)[c]);
    assert_rgb_close(doubled.get(72, 56), peak_enh, 1e-5);
    assert_eq!(doubled.get(5, 5), frame.get(5, 5));
}

#[test]
fn cancellation_stops_all_entrypoints_without_mutating_frame() {
    let stop = AtomicBool::new(true);
    let frame = scene(64, 64, tilted_sky);
    let sl = frame.clone();

    assert_eq!(starless(&frame, &[], &stop).unwrap_err(), Error::Cancelled);
    assert_eq!(residual(&frame, &sl, &stop).unwrap_err(), Error::Cancelled);

    let mut target = frame.clone();
    assert_eq!(
        mix(&mut target, &sl, 0.0, &stop).unwrap_err(),
        Error::Cancelled
    );
    assert_eq!(target.rgb, frame.rgb);
}

#[test]
fn invalid_dimensions_buffers_masks_amounts_and_non_finite_fail_closed() {
    let stop = AtomicBool::new(false);
    let valid = scene(16, 16, tilted_sky);

    // Invalid dimensions (zero, > MAX_DIMENSION, > MAX_PIXELS, u32::MAX overflow).
    let zero_w = LinearFrame {
        width: 0,
        height: 16,
        rgb: Vec::new(),
    };
    let zero_h = LinearFrame {
        width: 16,
        height: 0,
        rgb: Vec::new(),
    };
    let too_wide = LinearFrame {
        width: 70_000,
        height: 1,
        rgb: Vec::new(),
    };
    let too_many = LinearFrame {
        width: 10_000,
        height: 10_000,
        rgb: Vec::new(),
    };
    let overflow = LinearFrame {
        width: u32::MAX,
        height: 2,
        rgb: Vec::new(),
    };
    for bad in [zero_w, zero_h, too_wide, too_many, overflow] {
        let err = starless(&bad, &[], &stop).unwrap_err();
        assert!(matches!(err, Error::InvalidDimensions { .. }));
        assert!(!err.to_string().is_empty());
    }

    // Mismatched pixel buffer length.
    let bad_buf = LinearFrame {
        width: 16,
        height: 16,
        rgb: vec![[0.0; 3]; 10],
    };
    let err = starless(&bad_buf, &[], &stop).unwrap_err();
    assert!(matches!(err, Error::InvalidPixelBuffer { .. }));
    assert!(!err.to_string().is_empty());

    // Mismatched star mask length.
    let err = starless(&valid, &[0u8; 5], &stop).unwrap_err();
    assert_eq!(
        err,
        Error::InvalidMask {
            expected: 256,
            actual: 5
        }
    );
    assert!(!err.to_string().is_empty());

    // Dimension mismatch between frame and starless.
    let other_size = scene(16, 12, tilted_sky);
    let err = residual(&valid, &other_size, &stop).unwrap_err();
    assert!(matches!(err, Error::DimensionMismatch { .. }));
    assert!(!err.to_string().is_empty());

    let mut mix_target = valid.clone();
    assert!(matches!(
        mix(&mut mix_target, &other_size, 0.5, &stop).unwrap_err(),
        Error::DimensionMismatch { .. }
    ));

    // Non-finite pixels fail closed without mutating `mix` target.
    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e35] {
        let mut corrupt = valid.clone();
        corrupt.rgb[17][1] = bad_val;
        let err = starless(&corrupt, &[], &stop).unwrap_err();
        assert_eq!(err, Error::InvalidPixel { role: "frame" });
        assert!(!err.to_string().is_empty());

        assert_eq!(
            residual(&valid, &corrupt, &stop).unwrap_err(),
            Error::InvalidPixel { role: "starless" }
        );

        let mut untouched = valid.clone();
        assert_eq!(
            mix(&mut untouched, &corrupt, 0.0, &stop).unwrap_err(),
            Error::InvalidPixel { role: "starless" }
        );
        assert_eq!(untouched.rgb, valid.rgb);
    }

    // Invalid mix amounts.
    for bad_amount in [-0.01, 2.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut target = valid.clone();
        let err = mix(&mut target, &valid, bad_amount, &stop).unwrap_err();
        assert!(matches!(err, Error::InvalidAmount { .. }));
        assert!(!err.to_string().is_empty());
        assert_eq!(target.rgb, valid.rgb);
    }
}

#[test]
fn edge_cases_small_frames_all_masked_and_saturated_star() {
    let stop = AtomicBool::new(false);

    // 1x1 frame works with empty or full mask.
    let one = scene(1, 1, |_, _| [0.1, 0.2, 0.3]);
    assert_eq!(starless(&one, &[], &stop).unwrap().rgb, one.rgb);
    assert_eq!(starless(&one, &[255], &stop).unwrap().rgb, one.rgb);

    // 3x3 frame with center masked recovers the exact 4-neighbor average.
    let mut three = scene(3, 3, |_, _| [0.2, 0.4, 0.6]);
    three.rgb[4] = [5.0, 5.0, 5.0];
    let mut center_mask = [0u8; 9];
    center_mask[4] = 255;
    let three_sl = starless(&three, &center_mask, &stop).unwrap();
    assert_rgb_close(three_sl.rgb[4], [0.2, 0.4, 0.6], 1e-6);

    // Flat-topped saturated star is centered and removed cleanly.
    let sat = scene(128, 128, |x, y| {
        let base = tilted_sky(x, y);
        let star = (8.0 * gaussian(x, y, 64.0, 64.0, 1.8)).min(1.0);
        [base[0] + star, base[1] + star, base[2] + star]
    });
    let sat_sl = starless(&sat, &[], &stop).unwrap();
    assert_rgb_close(sat_sl.get(64, 64), tilted_sky(64.0, 64.0), 3e-3);
}

#[test]
fn parallel_band_sor_is_seamless_and_deterministic_across_band_boundaries() {
    let stop = AtomicBool::new(false);
    let w = 320u32;
    let h = 320u32;
    let bg = scene(w, h, tilted_sky);

    // Dense grid of stars including one centered right on the y=256 SOR band boundary,
    // plus a manual mask crossing y=256 so active masked pixels exceed the 8192 parallel threshold.
    let mut frame = bg.clone();
    let mut mask = vec![0u8; (w * h) as usize];
    for y in 190..290usize {
        for x in 110..210usize {
            let idx = y * w as usize + x;
            mask[idx] = 255;
            frame.rgb[idx][0] += 0.5;
            frame.rgb[idx][1] += 0.3;
            frame.rgb[idx][2] += 0.2;
        }
    }
    let sl_a = starless(&frame, &mask, &stop).unwrap();
    let sl_b = starless(&frame, &mask, &stop).unwrap();
    assert_eq!(sl_a.rgb, sl_b.rgb, "parallel SOR must be bit-deterministic");

    let err = max_channel_diff(&sl_a, &bg);
    assert!(
        err < 5e-3,
        "parallel band-halo multi-grid SOR should reconstruct tilted gradient across y=256, max err = {err}"
    );
    assert_rgb_close(sl_a.get(160, 255), tilted_sky(160.0, 255.0), 3e-3);
    assert_rgb_close(sl_a.get(160, 256), tilted_sky(160.0, 256.0), 3e-3);
}
