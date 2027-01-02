use super::*;
use rawr_core::PhotoMetadata;
const W: usize = 193;
const H: usize = 139;
fn scene(x: f32, y: f32) -> f32 {
    0.32 + 0.09 * (x * 0.17 + y * 0.07).sin()
        + 0.065 * (y * 0.28 - x * 0.02).cos()
        + 0.05 * (x * x * 0.0018 + y * y * 0.002).sin()
        + if x > 108. && y < 55. { 0.17 } else { 0. }
}
fn image(mut value: impl FnMut(usize, usize) -> f32) -> DecodedImage {
    let mut frame = LinearFrame::zeros(W as u32, H as u32);
    for (i, p) in frame.rgb.iter_mut().enumerate() {
        *p = [value(i % W, i / W); 3];
    }
    frame.to_decoded(PhotoMetadata::default())
}
fn noise(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    ((*seed >> 8) as f32 / 16_777_216. - 0.5) * 0.064
}
fn fresh(img: DecodedImage) -> FusionStack {
    FusionStack::new(img, Options::default(), &AtomicBool::new(false)).unwrap()
}

#[test]
fn portrait_preview_and_output_use_the_same_upright_coordinates() {
    let stop = AtomicBool::new(false);
    for (orientation, expected, origin) in [
        (Orientation::Rotate90Cw, (H, W), (H - 1) * W),
        (Orientation::Rotate180, (W, H), W * H - 1),
        (Orientation::Rotate270Cw, (H, W), W - 1),
    ] {
        let mut frame = image(|x, y| scene(x as f32, y as f32));
        frame.metadata.orientation = orientation;
        let mut stack = fresh(frame.clone());
        stack.push(frame, &stop).unwrap();
        assert_eq!(
            stack.output_dimensions(),
            (expected.0 as u32, expected.1 as u32)
        );
        let (a, b) = stack.review_pixel(0, 0).unwrap();
        assert_eq!(a, stack.reference().rgb[origin]);
        assert!(stack.review_pixel(expected.0, expected.1).is_none());
        let (pixels, ev) = stack.pack_linear_u16(&stop).unwrap();
        assert_eq!(pixels[0], (b[0] * 65535. / ev.exp2()).round() as u16);
    }
}

#[test]
fn raw_mosaic_burst_keeps_sensor_dimensions_and_clipped_reference_regions() {
    let stop = AtomicBool::new(false);
    let mut stack = fresh(rawr_decode::generate_synthetic_bayer_raw(256, 192));
    let outcome = stack
        .push(rawr_decode::generate_synthetic_bayer_raw(256, 192), &stop)
        .unwrap();
    assert!(
        matches!(
            outcome,
            Outcome::Accepted {
                recovered_pixels: 0,
                ..
            }
        ),
        "{outcome:?}"
    );
    let (rgb, ev) = stack.pack_linear_u16(&stop).unwrap();
    assert_eq!(rgb.len(), 256 * 192 * 3);
    assert!(ev.is_finite() && ev >= 0.);
}

#[test]
fn translated_bayer_chart_rejects_spurious_rotation() {
    check_shifted_chart(1536, 1024, &[(14, -6, 1.)]);
}

#[test]
#[ignore = "24 MP synthetic Bayer burst for release-mode registration and timing"]
fn measure_handheld_bayer_fusion() {
    check_shifted_chart(6000, 4000, &[(14, -6, 1.), (-8, 10, 0.65), (6, 2, 1.05)]);
}

fn check_shifted_chart(w: u32, h: u32, exposures: &[(i32, i32, f32)]) {
    let stop = AtomicBool::new(false);
    let base = rawr_decode::generate_synthetic_bayer_raw(w, h);
    let DecodedPixels::RawMosaic {
        samples: original, ..
    } = &base.pixels
    else {
        unreachable!()
    };
    let mut seed = 2u32;
    let mut make = |dx: i32, dy: i32, scale: f32| {
        let mut frame = base.clone();
        let DecodedPixels::RawMosaic { samples, .. } = &mut frame.pixels else {
            unreachable!()
        };
        // Even shifts keep RGGB sites in phase. Add independent sensor noise
        // after exposure compensation around the chart's 14-bit black point.
        for (i, dst) in samples.iter_mut().enumerate() {
            let x = (i as i32 % w as i32 - dx).rem_euclid(w as i32);
            let y = (i as i32 / w as i32 - dy).rem_euclid(h as i32);
            let original = f32::from(original[y as usize * w as usize + x as usize]);
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = ((seed >> 24) as f32 - 127.5) * 0.45;
            *dst = (512. + (original - 512.) * scale + noise).clamp(512., 16383.) as u16;
        }
        frame
    };
    let first = make(0, 0, 1.);
    let start = std::time::Instant::now();
    let mut stack = fresh(first);
    let mut elapsed = start.elapsed();
    for &(dx, dy, scale) in exposures {
        let frame = make(dx, dy, scale);
        let start = std::time::Instant::now();
        let outcome = stack.push(frame, &stop).unwrap();
        elapsed += start.elapsed();
        let Outcome::Accepted {
            shift,
            angle_degrees,
            gain,
            ..
        } = outcome
        else {
            panic!("{outcome:?}")
        };
        assert!(
            (shift[0] - dx as f32).abs() < 0.5 && (shift[1] - dy as f32).abs() < 0.5,
            "{outcome:?}"
        );
        assert!(
            angle_degrees.abs() < 0.03 && (gain * scale - 1.).abs() < 0.02,
            "{outcome:?}"
        );
    }
    let start = std::time::Instant::now();
    let (packed, _) = stack.pack_linear_u16(&stop).unwrap();
    elapsed += start.elapsed();
    assert_eq!(packed.len(), w as usize * h as usize * 3);
    eprintln!(
        "{} frames at {w} x {h}, fusion and 16-bit packing {elapsed:?}",
        exposures.len() + 1
    );
}

#[test]
fn handheld_subpixel_shift_rotation_exposure_and_motion_protection() {
    let mut s = fresh(image(|x, y| scene(x as f32, y as f32)));
    let stop = AtomicBool::new(false);
    let view = image(|x, y| {
        let u = x as f32 - 5.45;
        let v = y as f32 + 3.3;
        let xp = u + (v - 69.) * 0.019;
        let yp = v - (u - 96.) * 0.019;
        if x > 74 && x < 91 && y > 65 && y < 80 {
            0.012
        } else {
            scene(xp, yp) * 0.5
        }
    });
    let outcome = s.push(view, &stop).unwrap();
    let Outcome::Accepted {
        shift,
        gain,
        coverage,
        angle_degrees,
        ..
    } = outcome
    else {
        panic!("{outcome:?}")
    };
    assert!(
        (shift[0] - 5.45).abs() < 0.45 && (shift[1] + 3.3).abs() < 0.45,
        "{outcome:?}"
    );
    assert!((angle_degrees - 1.09).abs() < 0.40, "{outcome:?}");
    assert!((gain - 2.).abs() < 0.04 && coverage > 0.80, "{outcome:?}");
    let center = 75 * W + 75;
    assert_eq!(s.merged(center).unwrap(), s.reference().rgb[center]);
    assert_eq!(s.merged(0).unwrap(), s.reference().rgb[0]);
}

#[test]
fn noisy_burst_reduces_variance_and_rejects_unrelated_or_ambiguous_frames() {
    let stop = AtomicBool::new(false);
    let mut seed = 78;
    let mut next = || image(|x, y| scene(x as f32, y as f32) + noise(&mut seed));
    let mut s = fresh(next());
    for _ in 1..5 {
        let r = s.push(next(), &stop).unwrap();
        assert!(matches!(r, Outcome::Accepted { .. }), "{r:?}");
    }
    let mut a = 0.;
    let mut b = 0.;
    for i in 0..W * H {
        let target = scene((i % W) as f32, (i / W) as f32);
        a += (s.reference().rgb[i][0] - target).powi(2);
        b += (s.merged(i).unwrap()[0] - target).powi(2);
    }
    assert!(b / a < 0.45, "ratio = {}", b / a);
    let blank = image(|_, _| 0.15);
    assert_eq!(s.push(blank, &stop).unwrap(), Outcome::AlignmentRejected);
    let other = image(|_, _| 0.36 + noise(&mut seed) * 5.);
    assert_eq!(s.push(other, &stop).unwrap(), Outcome::AlignmentRejected);
    assert_eq!(s.accepted(), 4);
}

#[test]
fn clipped_detail_survives_linear_u16_packing_and_can_be_disabled() {
    let stop = AtomicBool::new(false);
    let radiance = |x: usize, y: usize| {
        if (35..55).contains(&x) && (20..40).contains(&y) {
            1.15 + (x - 35) as f32 * 0.02
        } else {
            scene(x as f32, y as f32)
        }
    };
    for enabled in [true, false] {
        let base = image(|x, y| radiance(x, y).min(1.));
        let mut s = FusionStack::new(
            base,
            Options {
                recover_highlights: enabled,
                ..Default::default()
            },
            &stop,
        )
        .unwrap();
        let other = image(|x, y| radiance(x, y) * 0.5);
        let outcome = s.push(other, &stop).unwrap();
        let Outcome::Accepted {
            recovered_pixels, ..
        } = outcome
        else {
            panic!("{outcome:?}")
        };
        let i = 30 * W + 41;
        let (rgb, ev) = s.pack_linear_u16(&stop).unwrap();
        assert_eq!(rgb.len(), W * H * 3);
        if enabled {
            assert!(recovered_pixels > 300);
            assert!(ev > 0.4);
            assert!(rgb[(i + 7) * 3] > rgb[i * 3] + 2500);
        } else {
            assert_eq!(ev, 0.);
            assert_eq!(recovered_pixels, 0);
            assert_eq!(rgb[i * 3], 65535);
        }
    }
}

#[test]
fn cancellation_bad_inputs_and_unusable_stacks_do_not_produce_an_image() {
    let mut s = fresh(image(|_, _| 0.35));
    let stop = AtomicBool::new(false);
    let mut bad = image(|_, _| 0.25);
    bad.width -= 1;
    assert_eq!(s.push(bad.clone(), &stop).unwrap(), Outcome::SizeMismatch);
    assert!(matches!(
        FusionStack::new(bad.clone(), Options::default(), &stop),
        Err(FusionError::Conversion(_))
    ));
    bad.width = u32::MAX;
    assert!(matches!(
        FusionStack::new(bad, Options::default(), &stop),
        Err(FusionError::Size { .. })
    ));
    stop.store(true, Ordering::Release);
    assert!(matches!(
        s.push(image(|_, _| 0.25), &stop),
        Err(FusionError::Cancelled)
    ));
    stop.store(false, Ordering::Release);
    assert!(matches!(
        s.pack_linear_u16(&stop),
        Err(FusionError::NoContributors)
    ));
}
