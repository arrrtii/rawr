use super::exposure::exposure_sample_stride;
use super::mtb::mtb_pyramid_levels;
use super::{HdrMergeOptions, estimate_mtb_shift, merge_hdr_brackets, merge_hdr_brackets_owned};
use crate::MergeError;
use crate::linear::{LinearFrame, rec2020_luminance};
use rawr_core::PhotoMetadata;
use rawr_decode::{DecodedImage, generate_synthetic_bayer_raw};

/// Generates a rich synthetic unbounded HDR Linear Rec.2020 landscape scene with:
/// - Asymmetric mountain ridges, architectural tower & horizon silhouette crossing the median
/// - High-dynamic-range specular sun (`~3.0` radiance, clipped at 0 EV)
/// - Deep shadow checkerboard detail (`0.006` vs `0.015`) in the foreground
fn make_synthetic_hdr_scene(w: u32, h: u32) -> LinearFrame {
    let mut frame = LinearFrame::zeros(w, h);
    for y in 0..h {
        let v = y as f32 / h as f32;
        for x in 0..w {
            let u = x as f32 / w as f32;

            // Non-periodic mountain horizon + tall lighthouse/tower silhouette
            let mut ridge = 0.42 + 0.14 * (u * 5.2 - 0.6).sin() + 0.08 * (u * 11.7 + 1.1).cos()
                - 0.16 * (-((u - 0.28) / 0.09).powi(2)).exp()
                - 0.12 * (-((u - 0.76) / 0.06).powi(2)).exp();
            if (0.43..0.48).contains(&u) {
                ridge = ridge.min(0.24);
            }

            let rgb = if v > 0.74 {
                // Deep shadow foreground with fine checkerboard detail (`0.006` vs `0.015`)
                let checker = ((x / 8) + (y / 8)) % 2;
                let l = if checker == 0 { 0.006 } else { 0.015 };
                [l * 0.9, l, l * 1.1]
            } else if v < ridge {
                // Bright HDR sky with specular sun (> 1.0 radiance) + soft cloud bands
                let dx = u - 0.62;
                let dy = v - 0.18;
                let dist = (dx * dx + dy * dy).sqrt();
                let sun = (-dist * dist * 160.0).exp() * 2.85;
                let cloud = 0.08 * (u * 7.5 + v * 4.0).sin().max(0.0);
                let base = 0.28 + 0.18 * v + cloud;
                [
                    base * 1.05 + sun * 1.1,
                    base * 0.95 + sun * 0.95,
                    base * 1.15 + sun * 0.7,
                ]
            } else {
                // Midtone/shadow terrain with lit windows & rocky patches
                let patch = 0.05
                    + 0.08 * (u * 9.0 + v * 13.0).sin().abs()
                    + 0.04 * (u * 17.0 - v * 7.0).cos().abs();
                // Bright lit window inside the tower silhouette
                let in_window = (0.445..0.468).contains(&u) && (0.32..0.39).contains(&v);
                if in_window {
                    [0.45, 0.42, 0.36]
                } else {
                    [patch * 0.95, patch, patch * 1.08]
                }
            };

            frame.rgb[(y * w + x) as usize] = rgb;
        }
    }
    frame
}

/// Simulates capturing an exposure bracket shifted by `(shift_x, shift_y)` pixels
/// with sensor clipping at `1.0` and realistic 10-bit shadow quantization noise floor.
fn capture_bracket(
    scene: &LinearFrame,
    ev: f32,
    shift_x: i32,
    shift_y: i32,
    quantize_shadows: bool,
) -> DecodedImage {
    let w = scene.width;
    let h = scene.height;
    let gain = 2.0f32.powf(ev);
    let mut frame = LinearFrame::zeros(w, h);

    for y in 0..h {
        for x in 0..w {
            // Content shifted by `(shift_x, shift_y)` -> `frame(x, y) = scene(x - shift_x, y - shift_y)`
            // so `frame(x + shift_x, y + shift_y) == scene(x, y)`.
            let sx = (x as i32 - shift_x).clamp(0, (w - 1) as i32) as u32;
            let sy = (y as i32 - shift_y).clamp(0, (h - 1) as i32) as u32;
            let src = scene.get(sx, sy);
            let mut px = [
                (src[0] * gain).clamp(0.0, 1.0),
                (src[1] * gain).clamp(0.0, 1.0),
                (src[2] * gain).clamp(0.0, 1.0),
            ];
            if quantize_shadows {
                // Coarse sensor readout floor that crushes shadows below 0.01 in dark frames.
                for ch in &mut px {
                    *ch = (*ch * 128.0).floor() / 128.0;
                }
            }
            frame.rgb[(y * w + x) as usize] = px;
        }
    }

    let meta = PhotoMetadata {
        display_name: format!("bracket_{ev:+.1}EV.raw"),
        width: w,
        height: h,
        ..Default::default()
    };
    frame.to_decoded(meta)
}

#[test]
fn hdr_mtb_alignment_recovers_pixel_shift_across_ev_brackets() {
    let w = 192;
    let h = 144;
    let scene = make_synthetic_hdr_scene(w, h);

    // -2 EV shifted by (6, -4), 0 EV reference at (0, 0), +2 EV shifted by (-5, 3)
    let b_dark = capture_bracket(&scene, -2.0, 6, -4, true);
    let b_mid = capture_bracket(&scene, 0.0, 0, 0, true);
    let b_bright = capture_bracket(&scene, 2.0, -5, 3, true);

    let lin_dark = LinearFrame::from_decoded(&b_dark).unwrap();
    let lin_mid = LinearFrame::from_decoded(&b_mid).unwrap();
    let lin_bright = LinearFrame::from_decoded(&b_bright).unwrap();

    let (dx_dark, dy_dark) = estimate_mtb_shift(&lin_mid, &lin_dark);
    let (dx_bright, dy_bright) = estimate_mtb_shift(&lin_mid, &lin_bright);

    assert!(
        (dx_dark - 6).abs() <= 1 && (dy_dark - (-4)).abs() <= 1,
        "expected MTB shift near (6, -4) for -2 EV bracket, got ({dx_dark}, {dy_dark})"
    );
    assert!(
        (dx_bright - (-5)).abs() <= 1 && (dy_bright - 3).abs() <= 1,
        "expected MTB shift near (-5, 3) for +2 EV bracket, got ({dx_bright}, {dy_bright})"
    );

    let merged_img =
        merge_hdr_brackets(&[b_dark, b_mid, b_bright], &HdrMergeOptions::default()).unwrap();
    let merged = LinearFrame::from_decoded(&merged_img).unwrap();

    // 1. Verify clipped HDR sun peak (> 1.0 radiance) is cleanly recovered from -2 EV bracket!
    let sun_x = (w as f32 * 0.62) as u32;
    let sun_y = (h as f32 * 0.18) as u32;
    let true_sun = scene.get(sun_x, sun_y);
    let merged_sun = merged.get(sun_x, sun_y);
    let mid_sun = lin_mid.get(sun_x, sun_y);

    assert!(
        mid_sun[0] <= 1.01,
        "0 EV reference sun should be clipped at 1.0, got {mid_sun:?}"
    );
    assert!(
        merged_sun[0] > 2.2,
        "merged HDR sun should preserve >2.2 unbounded headroom, got {merged_sun:?} (true {true_sun:?})"
    );
    assert!(
        (merged_sun[0] - true_sun[0]).abs() < 0.25,
        "merged HDR sun radiance {merged_sun:?} should closely match true {true_sun:?}"
    );

    // 2. Verify deep shadow checkerboard detail is recovered from +2 EV bracket
    // (0 EV quantized 0.006 -> 0.0 and 0.015 -> 0.0078; +2 EV resolves both cleanly).
    let mut dark_sq_sum = 0.0f32;
    let mut dark_sq_cnt = 0;
    let mut light_sq_sum = 0.0f32;
    let mut light_sq_cnt = 0;
    for y in (h * 3 / 4)..(h - 10) {
        for x in 12..(w - 12) {
            let checker = ((x / 8) + (y / 8)) % 2;
            let lum = rec2020_luminance(merged.get(x, y));
            if checker == 0 {
                dark_sq_sum += lum;
                dark_sq_cnt += 1;
            } else {
                light_sq_sum += lum;
                light_sq_cnt += 1;
            }
        }
    }
    let dark_avg = dark_sq_sum / dark_sq_cnt as f32;
    let light_avg = light_sq_sum / light_sq_cnt as f32;
    assert!(
        light_avg > dark_avg * 1.8 && dark_avg > 0.003,
        "shadow checkerboard detail should be recovered: dark={dark_avg:.5}, light={light_avg:.5}"
    );

    // 3. Also confirm MTB tracks across extreme ±3 EV brackets.
    let b_minus3 = capture_bracket(&scene, -3.0, 6, -4, false);
    let b_plus3 = capture_bracket(&scene, 3.0, -4, 5, false);
    let lin_m3 = LinearFrame::from_decoded(&b_minus3).unwrap();
    let lin_p3 = LinearFrame::from_decoded(&b_plus3).unwrap();
    let (dx_m3, dy_m3) = estimate_mtb_shift(&lin_mid, &lin_m3);
    let (dx_p3, dy_p3) = estimate_mtb_shift(&lin_mid, &lin_p3);
    assert!(
        (dx_m3 - 6).abs() <= 1 && (dy_m3 - (-4)).abs() <= 1,
        "expected -3 EV MTB shift near (6, -4), got ({dx_m3}, {dy_m3})"
    );
    assert!(
        (dx_p3 - (-4)).abs() <= 1 && (dy_p3 - 5).abs() <= 1,
        "expected +3 EV MTB shift near (-4, 5), got ({dx_p3}, {dy_p3})"
    );
}

#[test]
fn hdr_uses_exif_exposure_metadata_when_available() {
    let scene = make_synthetic_hdr_scene(96, 72);
    let mut b_dark = capture_bracket(&scene, -2.0, 0, 0, false);
    let mut b_mid = capture_bracket(&scene, 0.0, 0, 0, false);
    let mut b_bright = capture_bracket(&scene, 2.0, 0, 0, false);

    b_dark.metadata.shutter_speed = Some("1/1000s".to_owned());
    b_dark.metadata.aperture = Some(2.8);
    b_dark.metadata.iso = Some(100);

    b_mid.metadata.shutter_speed = Some("1/250s".to_owned());
    b_mid.metadata.aperture = Some(2.8);
    b_mid.metadata.iso = Some(100);

    b_bright.metadata.shutter_speed = Some("1/62.5s".to_owned());
    b_bright.metadata.aperture = Some(2.8);
    b_bright.metadata.iso = Some(100);

    let merged =
        merge_hdr_brackets(&[b_dark, b_mid, b_bright], &HdrMergeOptions::default()).unwrap();
    let lin = LinearFrame::from_decoded(&merged).unwrap();
    let sun = lin.get((96.0 * 0.62) as u32, (72.0 * 0.18) as u32);
    assert!(
        sun[0] > 2.2,
        "EXIF-calibrated HDR sun should exceed 2.2, got {sun:?}"
    );
}

#[test]
fn hdr_deghosting_suppresses_moving_object() {
    let w = 128;
    let h = 96;
    let scene = make_synthetic_hdr_scene(w, h);

    let b_dark = capture_bracket(&scene, -2.0, 0, 0, false);
    let b_mid = capture_bracket(&scene, 0.0, 0, 0, false);
    let mut b_bright_lin =
        LinearFrame::from_decoded(&capture_bracket(&scene, 2.0, 0, 0, false)).unwrap();

    // Inject a bright moving outlier in the +2 EV bracket inside a well-exposed midtone box.
    let box_x = 40..64;
    let box_y = 40..56;
    for y in box_y.clone() {
        for x in box_x.clone() {
            b_bright_lin.rgb[(y * w + x) as usize] = [0.90, 0.88, 0.85];
        }
    }
    let b_bright = b_bright_lin.to_decoded(PhotoMetadata {
        display_name: "bright_ghost.raw".to_owned(),
        ..Default::default()
    });

    let no_deghost = merge_hdr_brackets(
        &[b_dark.clone(), b_mid.clone(), b_bright.clone()],
        &HdrMergeOptions {
            auto_align: false,
            deghost_strength: 0.0,
            exposure_offsets_ev: Some(vec![-2.0, 0.0, 2.0]),
        },
    )
    .unwrap();
    let with_deghost = merge_hdr_brackets(
        &[b_dark, b_mid.clone(), b_bright],
        &HdrMergeOptions {
            auto_align: false,
            deghost_strength: 0.8,
            exposure_offsets_ev: Some(vec![-2.0, 0.0, 2.0]),
        },
    )
    .unwrap();

    let lin_ref = LinearFrame::from_decoded(&b_mid).unwrap();
    let lin_no = LinearFrame::from_decoded(&no_deghost).unwrap();
    let lin_yes = LinearFrame::from_decoded(&with_deghost).unwrap();

    // Measure mean error vs reference inside the ghosted region where reference is ~0.14.
    let mut err_no = 0.0f32;
    let mut err_yes = 0.0f32;
    let mut count = 0usize;
    for y in box_y {
        for x in box_x.clone() {
            let r = rec2020_luminance(lin_ref.get(x, y));
            if r < 0.16 {
                err_no += (rec2020_luminance(lin_no.get(x, y)) - r).abs();
                err_yes += (rec2020_luminance(lin_yes.get(x, y)) - r).abs();
                count += 1;
            }
        }
    }
    assert!(count > 0);
    let mean_no = err_no / count as f32;
    let mean_yes = err_yes / count as f32;

    assert!(
        mean_yes < 0.008 && mean_yes < mean_no * 0.25,
        "deghosting should suppress outlier cleanly: mean_err_with={mean_yes:.5}, mean_err_without={mean_no:.5}"
    );
}

#[test]
fn hdr_validates_errors_and_handles_bayer_raw_input() {
    let raw = generate_synthetic_bayer_raw(96, 64);
    assert!(matches!(
        merge_hdr_brackets(std::slice::from_ref(&raw), &HdrMergeOptions::default()),
        Err(MergeError::InsufficientFrames { .. })
    ));

    let raw2 = generate_synthetic_bayer_raw(128, 64);
    assert!(matches!(
        merge_hdr_brackets(&[raw.clone(), raw2], &HdrMergeOptions::default()),
        Err(MergeError::DimensionMismatch { .. })
    ));

    let merged = merge_hdr_brackets(
        &[raw.clone(), raw],
        &HdrMergeOptions {
            auto_align: true,
            deghost_strength: 0.5,
            exposure_offsets_ev: Some(vec![0.0, 0.0]),
        },
    )
    .unwrap();
    assert_eq!(merged.width, 96);
    assert_eq!(merged.height, 64);
}

#[test]
fn hdr_exposure_stride_samples_large_images_accurately() {
    // 60 MP (9504 x 6336) should yield stride ~30, sampling ~66,000 pixels (NOT ~77!).
    let w = 9504i32;
    let h = 6336i32;
    let stride = exposure_sample_stride(w, h);
    let sampled_x = (w + stride - 1) / stride;
    let sampled_y = (h + stride - 1) / stride;
    let total_samples = (sampled_x as u64) * (sampled_y as u64);
    assert!(
        (40_000..=100_000).contains(&total_samples),
        "expected ~65,536 samples at 60 MP, got stride={stride} -> {total_samples} samples"
    );

    // Verify dynamic MTB pyramid depth scales across resolutions.
    assert_eq!(mtb_pyramid_levels(1920, 1080), 4);
    assert_eq!(mtb_pyramid_levels(4000, 3000), 5);
    assert_eq!(mtb_pyramid_levels(9504, 6336), 6);

    // Verify `merge_hdr_brackets_owned` produces matching HDR headroom.
    let scene = make_synthetic_hdr_scene(128, 96);
    let f_dark = LinearFrame::from_decoded(&capture_bracket(&scene, -2.0, 0, 0, false)).unwrap();
    let f_mid = LinearFrame::from_decoded(&capture_bracket(&scene, 0.0, 0, 0, false)).unwrap();
    let f_bright = LinearFrame::from_decoded(&capture_bracket(&scene, 2.0, 0, 0, false)).unwrap();
    let merged =
        merge_hdr_brackets_owned(vec![f_dark, f_mid, f_bright], &HdrMergeOptions::default())
            .unwrap();
    let lin = LinearFrame::from_decoded(&merged).unwrap();
    let sun = lin.get((128.0 * 0.62) as u32, (96.0 * 0.18) as u32);
    assert!(sun[0] > 2.2, "owned HDR merge should preserve sun headroom");
}
