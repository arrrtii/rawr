use super::align::{
    BREATHING_MAX_DIM, downsample_log_luma, estimate_breathing_scale, shift_frame_clamped,
    warp_frame_scale_shift_bilinear,
};
use super::sharpness::{compute_focus_sharpness_map, separable_box_blur};
use super::{
    FocusStackOptions, merge_focus_stack, merge_focus_stack_decoded,
    merge_focus_stack_decoded_owned, merge_focus_stack_owned,
};
use crate::MergeError;
use crate::linear::{LinearFrame, rec2020_luminance};
use rawr_core::PhotoMetadata;
use rawr_decode::DecodedImage;

/// Computes mean unsmoothed Laplacian + Sobel sharpness over an `[x0..x1) × [y0..y1)` ROI.
fn mean_sharpness_roi(frame: &LinearFrame, x0: usize, x1: usize, y0: usize, y1: usize) -> f32 {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let map = compute_focus_sharpness_map(&frame.rgb, w, h, 0);
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            sum += f64::from(map[y * w + x]);
            count += 1;
        }
    }
    (sum / count.max(1) as f64) as f32
}

/// Generates a synthetic 128×96 scene with three depth zones:
/// - Left third (`x < 42`), Middle third (`42..86`), Right third (`x >= 86`)
///
/// Each frame is sharp in `sharp_zone` (0, 1, or 2) and heavily defocused elsewhere.
fn make_three_zone_focus_bracket(sharp_zone: usize) -> LinearFrame {
    let w = 128usize;
    let h = 96usize;

    // Sharp all-in-focus ground truth: subtle shared asymmetric background + crisp 2×2
    // high-frequency checkerboard across all three zones.
    let mut sharp_rgb = vec![[0.0f32; 3]; w * h];
    for y in 0..h {
        let v = y as f32 / h as f32;
        for x in 0..w {
            let u = x as f32 / w as f32;
            let base = 0.25 + 0.25 * (u * 3.1 + 0.4).sin().max(0.0) + 0.2 * v;
            let checker = ((x / 2) + (y / 2)) % 2;
            let detail = if checker == 0 { -0.18 } else { 0.28 };
            let r = (base + detail).max(0.02);
            let g = (base * 0.96 + detail * 0.92).max(0.02);
            let b = (base * 1.05 + detail * 0.85).max(0.02);
            sharp_rgb[y * w + x] = [r, g, b];
        }
    }

    // Defocus version via two passes of radius-4 separable box blur (approximates Gaussian DoF).
    let blur_channel = |ch: usize| -> Vec<f32> {
        let plane: Vec<f32> = sharp_rgb.iter().map(|px| px[ch]).collect();
        let b1 = separable_box_blur(&plane, w, h, 4);
        separable_box_blur(&b1, w, h, 4)
    };
    let br = blur_channel(0);
    let bg = blur_channel(1);
    let bb = blur_channel(2);

    let mut rgb = vec![[0.0f32; 3]; w * h];
    for y in 0..h {
        for x in 0..w {
            let zone = if x < 42 {
                0
            } else if x < 86 {
                1
            } else {
                2
            };
            let idx = y * w + x;
            rgb[idx] = if zone == sharp_zone {
                sharp_rgb[idx]
            } else {
                [br[idx], bg[idx], bb[idx]]
            };
        }
    }

    LinearFrame {
        width: w as u32,
        height: h as u32,
        rgb,
    }
}

#[test]
fn focus_stack_merges_three_depth_zones_sharper_than_any_single_frame() {
    let frames = vec![
        make_three_zone_focus_bracket(0),
        make_three_zone_focus_bracket(1),
        make_three_zone_focus_bracket(2),
    ];

    let individual_global: Vec<f32> = frames
        .iter()
        .map(|f| mean_sharpness_roi(f, 2, 126, 2, 94))
        .collect();
    let best_single_global = individual_global.iter().copied().fold(0.0f32, f32::max);

    for use_pyramid in [true, false] {
        let opts = FocusStackOptions {
            use_pyramid_fusion: use_pyramid,
            ..FocusStackOptions::default()
        };
        let merged = merge_focus_stack(&frames, &opts).expect("focus stack should succeed");
        assert_eq!(merged.width, 128);
        assert_eq!(merged.height, 96);

        let merged_global = mean_sharpness_roi(&merged, 2, 126, 2, 94);
        assert!(
            merged_global > best_single_global * 1.9,
            "pyramid={use_pyramid}: merged global sharpness ({merged_global:.4}) should beat \
             every single frame (best={best_single_global:.4})"
        );

        // Verify every single depth zone retained sharp contrast simultaneously.
        let zones = [(4, 38, 0), (46, 82, 1), (90, 124, 2)];
        for (x0, x1, sharp_idx) in zones {
            let ref_sharp = mean_sharpness_roi(&frames[sharp_idx], x0, x1, 4, 92);
            let out_sharp = mean_sharpness_roi(&merged, x0, x1, 4, 92);
            assert!(
                out_sharp > ref_sharp * 0.85,
                "pyramid={use_pyramid}: zone {sharp_idx} sharpness ({out_sharp:.4}) dropped \
                 too far below in-focus frame ({ref_sharp:.4})"
            );
        }
    }
}

#[test]
fn focus_stack_preserves_hdr_highlights_and_aligns_shifted_frame() {
    let w = 128usize;
    let h = 96usize;

    // Build asymmetric landscape with rich 2D silhouettes crossing the luminance median,
    // plus an HDR specular beacon (> 1.0) on the right and sharp foreground texture on the left.
    let mut sharp_scene = LinearFrame::zeros(w as u32, h as u32);
    for y in 0..h {
        let v = y as f32 / h as f32;
        for x in 0..w {
            let u = x as f32 / w as f32;
            let mut ridge = 0.58 + 0.14 * (u * 5.2 - 0.6).sin() + 0.08 * (u * 11.7 + 1.1).cos()
                - 0.16 * (-((u - 0.28) / 0.09).powi(2)).exp()
                - 0.14 * (-((u - 0.76) / 0.07).powi(2)).exp();
            // Tall vertical tower silhouette for strong horizontal alignment lock.
            if (0.42..0.50).contains(&u) {
                ridge = ridge.min(0.24);
            }

            let mut rgb = if v < ridge {
                [0.36 + 0.12 * v, 0.34 + 0.12 * v, 0.44 + 0.12 * v]
            } else {
                let patch = 0.06
                    + 0.07 * (u * 9.0 + v * 11.0).sin().abs()
                    + 0.05 * (u * 15.0 - v * 7.0).cos().abs();
                [patch * 0.95, patch, patch * 1.06]
            };

            // High-frequency foreground pattern on the left (`x < 64`).
            if (12..52).contains(&x) && (60..88).contains(&y) {
                let checker = ((x / 2) + (y / 2)) % 2;
                let delta = if checker == 0 { 0.03 } else { 0.18 };
                rgb = [delta * 0.95, delta, delta * 1.05];
            }

            // Unbounded HDR highlight (> 1.0) with crisp inner pattern on the right (`x >= 64`).
            let dx = (x as f32) - 96.0;
            let dy = (y as f32) - 28.0;
            let dist = dx.hypot(dy);
            if dist < 10.0 {
                let ring = if ((x / 2) + (y / 2)).is_multiple_of(2) {
                    3.2
                } else {
                    1.4
                };
                rgb = [ring * 1.05, ring, ring * 0.85];
            }

            sharp_scene.rgb[y * w + x] = rgb;
        }
    }

    let blur_rgb = |src: &LinearFrame| -> Vec<[f32; 3]> {
        let ch = |c: usize| -> Vec<f32> {
            let p: Vec<f32> = src.rgb.iter().map(|px| px[c]).collect();
            let b1 = separable_box_blur(&p, w, h, 4);
            separable_box_blur(&b1, w, h, 4)
        };
        let (r, g, b) = (ch(0), ch(1), ch(2));
        (0..w * h).map(|i| [r[i], g[i], b[i]]).collect()
    };
    let blurred = blur_rgb(&sharp_scene);

    // Frame 0 (reference when 2 frames? ref_idx = 2/2 = 1, so put reference at index 1):
    // Frame 0: sharp HDR highlight on right, blurred left, shifted by (+3, -2) in sensor coords.
    let mut frame0_unshifted = LinearFrame::zeros(w as u32, h as u32);
    let mut frame1_ref = LinearFrame::zeros(w as u32, h as u32);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if x < 64 {
                frame1_ref.rgb[i] = sharp_scene.rgb[i];
                frame0_unshifted.rgb[i] = blurred[i];
            } else {
                frame1_ref.rgb[i] = blurred[i];
                frame0_unshifted.rgb[i] = sharp_scene.rgb[i];
            }
        }
    }

    // Shift frame 0's scene content by (+3, -2): pixel `(x, y)` comes from `(x - 3, y + 2)`.
    let shifted_rgb = shift_frame_clamped(&frame0_unshifted.rgb, w, h, -3, 2);
    let frame0_shifted = LinearFrame {
        width: w as u32,
        height: h as u32,
        rgb: shifted_rgb,
    };

    let est = crate::hdr::estimate_mtb_shift(&frame1_ref, &frame0_shifted);
    assert!(
        (est.0 - 3).abs() <= 1 && (est.1 - (-2)).abs() <= 1,
        "expected Ward MTB shift near (3, -2), got {est:?}"
    );

    let merged = merge_focus_stack(
        &[frame0_shifted.clone(), frame1_ref.clone()],
        &FocusStackOptions::default(),
    )
    .expect("aligned HDR focus stack should succeed");

    // HDR highlight (> 1.0) must survive Laplacian pyramid fusion intact.
    let max_hdr_luma = merged
        .rgb
        .iter()
        .map(|&px| rec2020_luminance(px))
        .fold(0.0f32, f32::max);
    assert!(
        max_hdr_luma > 2.2,
        "expected unbounded HDR highlight > 2.2 luminance, got {max_hdr_luma:.3}"
    );

    // Clamp-to-edge alignment must prevent black borders along shifted edges.
    for x in 0..w {
        assert!(
            rec2020_luminance(merged.rgb[x]) > 0.05,
            "top border pixel x={x} should not go black after alignment"
        );
        assert!(
            rec2020_luminance(merged.rgb[(h - 1) * w + x]) > 0.02,
            "bottom border pixel x={x} should not go black after alignment"
        );
    }

    // Both the reference left pattern and the aligned right HDR highlight must be sharp.
    let left_sharp = mean_sharpness_roi(&merged, 14, 50, 62, 86);
    let right_sharp = mean_sharpness_roi(&merged, 84, 108, 16, 40);
    let ref_right_blurred = mean_sharpness_roi(&frame1_ref, 84, 108, 16, 40);
    assert!(
        left_sharp > 0.5,
        "expected sharp foreground on left, got {left_sharp:.4}"
    );
    assert!(
        right_sharp > ref_right_blurred * 1.8,
        "expected aligned right HDR target ({right_sharp:.4}) much sharper than blurred ref ({ref_right_blurred:.4})"
    );

    // Verify DecodedImage wrapper updates metadata cleanly and preserves HDR values.
    let meta = PhotoMetadata {
        display_name: "macro_shot.dng".to_owned(),
        ..Default::default()
    };
    let d0 = frame0_shifted.to_decoded(meta.clone());
    let d1 = frame1_ref.to_decoded(meta);
    let decoded_merged = merge_focus_stack_decoded(&[d0, d1], &FocusStackOptions::default())
        .expect("decoded focus stack should succeed");
    assert_eq!(
        decoded_merged.metadata.decoder_backend,
        "Focus Stack (2 frames)"
    );
    assert_eq!(
        decoded_merged.metadata.display_name,
        "macro_shot_FocusStack"
    );
}

#[test]
fn focus_stack_compensates_focus_breathing_scale_shift() {
    let w = 192usize;
    let h = 144usize;
    let cx = (w - 1) as f32 * 0.5;
    let cy = (h - 1) as f32 * 0.5;
    let breathing_zoom = 1.025f32;

    assert!(
        FocusStackOptions::default().compensate_breathing,
        "compensate_breathing must default to true"
    );

    // Ground-truth all-in-focus scene with radial/angular mid-frequency structure across
    // both center and outer zones plus crisp high-frequency texture in both zones.
    let mut sharp_scene = LinearFrame::zeros(w as u32, h as u32);
    for y in 0..h {
        for x in 0..w {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let r = dx.hypot(dy);
            let theta = dy.atan2(dx);

            // Multi-scale structural features (rings + spokes + landmarks) that survive DoF
            // blur well enough to lock radial magnification cleanly.
            let rings = 0.16 * (r * 0.32).cos();
            let spokes = 0.14 * (theta * 6.0 + r * 0.03).sin() * (r / 20.0).min(1.0);
            let quad_block = if (dx.abs() - 48.0).abs() < 12.0 && (dy.abs() - 32.0).abs() < 10.0 {
                0.22
            } else {
                0.0
            };
            let base = 0.34 + rings + spokes + quad_block;

            // Crisp high-frequency 2x2 texture in both the center zone and outer zone.
            let checker = ((x / 2) + (y / 2)) % 2;
            let fine = if checker == 0 { -0.14 } else { 0.18 };
            let detail_mask = if r < 34.0 || (40.0..66.0).contains(&r) {
                1.0
            } else {
                0.25
            };
            let val = (base + fine * detail_mask).max(0.02);
            sharp_scene.rgb[y * w + x] = [val * 1.02, val, val * 0.96];
        }
    }

    let blur_rgb = |src: &LinearFrame| -> Vec<[f32; 3]> {
        let ch = |c: usize| -> Vec<f32> {
            let p: Vec<f32> = src.rgb.iter().map(|px| px[c]).collect();
            let b1 = separable_box_blur(&p, w, h, 4);
            separable_box_blur(&b1, w, h, 4)
        };
        let (r, g, b) = (ch(0), ch(1), ch(2));
        (0..w * h).map(|i| [r[i], g[i], b[i]]).collect()
    };
    let blurred = blur_rgb(&sharp_scene);

    // Frame 0: sharp in the center (`r < 36`), defocused in the outer zone, unzoomed (1.0x).
    // Frame 1 (pre-zoom): defocused in the center, sharp in the outer zone.
    let mut frame0 = LinearFrame::zeros(w as u32, h as u32);
    let mut frame1_unzoomed = LinearFrame::zeros(w as u32, h as u32);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let r = (x as f32 - cx).hypot(y as f32 - cy);
            if r < 36.0 {
                frame0.rgb[i] = sharp_scene.rgb[i];
                frame1_unzoomed.rgb[i] = blurred[i];
            } else {
                frame0.rgb[i] = blurred[i];
                frame1_unzoomed.rgb[i] = sharp_scene.rgb[i];
            }
        }
    }

    // Simulate 1.025x lens focus breathing on frame 1: objects expand radially by 1.025x
    // around the image center, so pixel `(x, y)` samples unzoomed coords at `1 / 1.025`.
    let frame1 = LinearFrame {
        width: w as u32,
        height: h as u32,
        rgb: warp_frame_scale_shift_bilinear(
            &frame1_unzoomed.rgb,
            w,
            h,
            0.0,
            0.0,
            1.0 / breathing_zoom,
        ),
    };

    // Ground-truth all-in-focus image in frame 1's (reference) coordinate system.
    let gt_in_ref_geom =
        warp_frame_scale_shift_bilinear(&sharp_scene.rgb, w, h, 0.0, 0.0, 1.0 / breathing_zoom);

    // Verify direct radial scale estimator accuracy in both directions and on unzoomed input.
    let (dw, dh, s0) = downsample_log_luma(&frame0.rgb, w, h, BREATHING_MAX_DIM);
    let (_, _, s1) = downsample_log_luma(&frame1.rgb, w, h, BREATHING_MAX_DIM);
    let (_, _, s1_unzoomed) = downsample_log_luma(&frame1_unzoomed.rgb, w, h, BREATHING_MAX_DIM);

    let est_f0_to_f1 = estimate_breathing_scale(&s1, &s0, dw, dh, w, h, (0, 0));
    let expected_inv = 1.0 / breathing_zoom;
    assert!(
        (est_f0_to_f1 - expected_inv).abs() < 0.0025,
        "expected scale aligning frame0->frame1 near {expected_inv:.5}, got {est_f0_to_f1:.5}"
    );

    let est_f1_to_f0 = estimate_breathing_scale(&s0, &s1, dw, dh, w, h, (0, 0));
    assert!(
        (est_f1_to_f0 - breathing_zoom).abs() < 0.0025,
        "expected scale aligning frame1->frame0 near {breathing_zoom:.5}, got {est_f1_to_f0:.5}"
    );

    let est_unzoomed = estimate_breathing_scale(&s1_unzoomed, &s0, dw, dh, w, h, (0, 0));
    assert!(
        (est_unzoomed - 1.0).abs() < 1e-6,
        "unzoomed tripod frames should return exact 1.0 no-op scale, got {est_unzoomed:.5}"
    );

    // Run full focus stack merge with breathing compensation ON (default) vs OFF.
    let merged_comp = merge_focus_stack(
        &[frame0.clone(), frame1.clone()],
        &FocusStackOptions::default(),
    )
    .expect("breathing-compensated focus stack should succeed");

    let merged_nocomp = merge_focus_stack(
        &[frame0.clone(), frame1.clone()],
        &FocusStackOptions {
            compensate_breathing: false,
            ..FocusStackOptions::default()
        },
    )
    .expect("uncompensated focus stack should succeed");

    // 1. Both center and outer zones must be sharp in the compensated fused output.
    let center_sharp = mean_sharpness_roi(&merged_comp, 72, 120, 48, 96);
    let center_ref_blurred = mean_sharpness_roi(&frame1, 72, 120, 48, 96);
    assert!(
        center_sharp > center_ref_blurred * 1.8,
        "compensated center sharpness ({center_sharp:.4}) should strongly beat defocused frame 1 ({center_ref_blurred:.4})"
    );

    let outer_sharp = mean_sharpness_roi(&merged_comp, 24, 56, 48, 96);
    let outer_f0_blurred = mean_sharpness_roi(&frame0, 24, 56, 48, 96);
    assert!(
        outer_sharp > outer_f0_blurred * 1.8,
        "compensated outer sharpness ({outer_sharp:.4}) should strongly beat defocused frame 0 ({outer_f0_blurred:.4})"
    );

    // 2. Compare RMSE against ground truth in the interior (`margin=12` avoids border clamp):
    //    breathing compensation must dramatically suppress ghosting / double-edge error.
    let interior_rmse = |rgb: &[[f32; 3]]| -> f64 {
        let mut sum_sq = 0.0f64;
        let mut count = 0usize;
        for y in 12..(h - 12) {
            for x in 12..(w - 12) {
                let i = y * w + x;
                let a = rgb[i];
                let b = gt_in_ref_geom[i];
                for c in 0..3 {
                    let d = f64::from(a[c] - b[c]);
                    sum_sq += d * d;
                    count += 1;
                }
            }
        }
        (sum_sq / count as f64).sqrt()
    };

    let rmse_comp = interior_rmse(&merged_comp.rgb);
    let rmse_nocomp = interior_rmse(&merged_nocomp.rgb);
    assert!(
        rmse_comp < rmse_nocomp * 0.72,
        "breathing compensation should sharply reduce ghosting RMSE vs ground truth \
         (comp={rmse_comp:.4}, nocomp={rmse_nocomp:.4})"
    );
    assert!(
        rmse_comp < 0.075,
        "compensated focus stack should closely match ground truth (rmse={rmse_comp:.4})"
    );
}

#[test]
fn focus_stack_rejects_fewer_than_two_frames_and_dimension_mismatch() {
    let opts = FocusStackOptions::default();

    let err_empty = merge_focus_stack(&[], &opts).unwrap_err();
    assert!(matches!(
        err_empty,
        MergeError::InsufficientFrames {
            required: 2,
            actual: 0
        }
    ));

    let f1 = LinearFrame::zeros(32, 24);
    let err_single = merge_focus_stack(std::slice::from_ref(&f1), &opts).unwrap_err();
    assert!(matches!(
        err_single,
        MergeError::InsufficientFrames {
            required: 2,
            actual: 1
        }
    ));

    let f_diff = LinearFrame::zeros(64, 24);
    let err_dim = merge_focus_stack(&[f1.clone(), f_diff], &opts).unwrap_err();
    assert!(matches!(
        err_dim,
        MergeError::DimensionMismatch {
            index: 1,
            expected_w: 32,
            expected_h: 24,
            got_w: 64,
            got_h: 24
        }
    ));

    let bad_buf = LinearFrame {
        width: 32,
        height: 24,
        rgb: vec![[0.0; 3]; 10],
    };
    let err_buf = merge_focus_stack(&[f1.clone(), bad_buf], &opts).unwrap_err();
    assert!(matches!(
        err_buf,
        MergeError::InvalidPixelBuffer {
            index: 1,
            expected: 768,
            actual: 10
        }
    ));

    let err_owned_empty = merge_focus_stack_owned(Vec::new(), &opts).unwrap_err();
    assert!(matches!(
        err_owned_empty,
        MergeError::InsufficientFrames {
            required: 2,
            actual: 0
        }
    ));

    let err_decoded_owned_single =
        merge_focus_stack_decoded_owned(vec![f1.to_decoded(PhotoMetadata::default())], &opts)
            .unwrap_err();
    assert!(matches!(
        err_decoded_owned_single,
        MergeError::InsufficientFrames {
            required: 2,
            actual: 1
        }
    ));
}

#[test]
fn focus_stack_owned_matches_slice_api_within_1e6() {
    let mut f0 = make_three_zone_focus_bracket(0);
    let f1 = make_three_zone_focus_bracket(1);
    let mut f2 = make_three_zone_focus_bracket(2);
    let w = f1.width as usize;
    let h = f1.height as usize;

    // Apply translation to frame 0 and mild breathing zoom to frame 2 so both warp &
    // shift in-place paths are exercised alongside the unwarped reference frame.
    f0.rgb = shift_frame_clamped(&f0.rgb, w, h, -2, 1);
    f2.rgb = warp_frame_scale_shift_bilinear(&f2.rgb, w, h, 1.0, -1.0, 1.015);
    let frames = vec![f0, f1, f2];

    for use_pyramid in [true, false] {
        for align_frames in [true, false] {
            for smooth_radius in [0, 3] {
                let opts = FocusStackOptions {
                    align_frames,
                    compensate_breathing: align_frames,
                    smooth_radius,
                    sharpness_power: 3.0,
                    use_pyramid_fusion: use_pyramid,
                };

                let from_slice =
                    merge_focus_stack(&frames, &opts).expect("slice focus stack should succeed");
                let from_owned = merge_focus_stack_owned(frames.clone(), &opts)
                    .expect("owned focus stack should succeed");

                assert_eq!(from_slice.width, from_owned.width);
                assert_eq!(from_slice.height, from_owned.height);
                assert_eq!(from_slice.rgb.len(), from_owned.rgb.len());

                let mut max_diff = 0.0f32;
                for (a, b) in from_slice.rgb.iter().zip(from_owned.rgb.iter()) {
                    for c in 0..3 {
                        max_diff = max_diff.max((a[c] - b[c]).abs());
                    }
                }
                assert!(
                    max_diff <= 1e-6,
                    "pyramid={use_pyramid}, align={align_frames}, smooth={smooth_radius}: \
                     owned vs slice max diff {max_diff:.3e} exceeded 1e-6"
                );
            }
        }
    }

    // Also verify `merge_focus_stack_decoded_owned` matches `merge_focus_stack_decoded`.
    let meta = PhotoMetadata {
        display_name: "stack_frame.arw".to_owned(),
        ..Default::default()
    };
    let decoded_frames: Vec<DecodedImage> =
        frames.iter().map(|f| f.to_decoded(meta.clone())).collect();
    let opts = FocusStackOptions::default();
    let dec_slice = merge_focus_stack_decoded(&decoded_frames, &opts)
        .expect("decoded slice focus stack should succeed");
    let dec_owned = merge_focus_stack_decoded_owned(decoded_frames, &opts)
        .expect("decoded owned focus stack should succeed");

    assert_eq!(dec_slice.width, dec_owned.width);
    assert_eq!(dec_slice.height, dec_owned.height);
    assert_eq!(
        dec_slice.metadata.display_name,
        dec_owned.metadata.display_name
    );
    assert_eq!(
        dec_slice.metadata.decoder_backend,
        dec_owned.metadata.decoder_backend
    );
    match (&dec_slice.pixels, &dec_owned.pixels) {
        (
            rawr_decode::DecodedPixels::LinearRec2020F16 { rgba_f16: a },
            rawr_decode::DecodedPixels::LinearRec2020F16 { rgba_f16: b },
        ) => assert_eq!(a, b),
        _ => panic!("expected LinearRec2020F16 output from decoded focus stack"),
    }
}
