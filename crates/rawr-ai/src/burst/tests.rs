use super::*;
use crate::DetectedFace;
use image::Rgba;

fn face(x: f32, identity: [f32; 2]) -> DetectedFace {
    DetectedFace {
        box_uv: [x, 0.2, x + 0.20, 0.55],
        embedding: [1.; 16],
        neural_embedding: Some(identity.to_vec()),
    }
}

#[test]
fn burst_matches_identity_across_motion_without_reusing_or_guessing() {
    let a = face(0.10, [1., 0.]);
    let b = face(0.42, [0., 1.]);
    let base = [a.clone(), b.clone()];
    let moved = [face(0.17, [0., 1.]), face(0.32, [1., 0.])];
    assert_eq!(match_faces(&base, &moved), vec![(0, 1), (1, 0)]);
    assert_eq!(match_faces(&base, &[a.clone(), a, b]), vec![(1, 2)]);
    assert!(match_faces(&base, &[face(0.1, [0., 0.])]).is_empty());
}

#[test]
fn burst_prefers_open_eyes_smile_and_detail() {
    let portrait = |open, smile| {
        RgbaImage::from_fn(64, 64, |x, y| {
            let eye = (x.abs_diff(19) < 5 || x.abs_diff(45) < 5)
                && y.abs_diff(27) <= if open { 2 } else { 0 };
            let mouth =
                x.abs_diff(32) < 14 && y == if smile && x.abs_diff(32) > 6 { 46 } else { 50 };
            if eye || mouth {
                Rgba([40, 20, 20, 255])
            } else {
                Rgba([205, 165, 155, 255])
            }
        })
    };
    let score = |img| expression(&img, [0., 0., 1., 1.]).unwrap();
    let best = score(portrait(true, true));
    let blink = score(portrait(false, true));
    let flat = score(portrait(true, false));
    let soft = score(image::imageops::blur(&portrait(true, true), 2.));
    assert!(best.eyes > blink.eyes && best.score() > blink.score());
    assert!(best.smile > flat.smile && best.score() > flat.score());
    assert!(best.sharpness > soft.sharpness);
    assert!(expression(&portrait(true, true), [1., 0., 0., 1.]).is_none());
}

#[test]
fn burst_aligns_translated_background_and_rejects_bad_donors() {
    let bg = |x: u32, y: u32| {
        let z = ((x * 3 + y * 5 + x / 8 * 17 + y / 7 * 11) % 160) as u8;
        Rgba([z, z + 32, z + 60, 255])
    };
    let base = RgbaImage::from_fn(200, 200, |x, y| {
        if (74..126).contains(&x) && (74..126).contains(&y) {
            Rgba([208, 34, 73, 255])
        } else {
            bg(x, y)
        }
    });
    let shifted = RgbaImage::from_fn(200, 200, |x, y| bg(x.saturating_sub(5), y + 4));
    let area = [0.35, 0.35, 0.65, 0.65];
    let patch = align_background(&base, &shifted, area).unwrap();
    let [u, v] = patch.map([0.5, 0.5]);
    assert!(
        (u - 0.525).abs() < 0.003 && (v - 0.48).abs() < 0.003,
        "{patch:?}"
    );
    let layer = patch.layer(&shifted, "donor".into()).unwrap();
    let mask = layer.mask.unwrap();
    assert_eq!(mask.alpha_r8[30 * 60 + 30], 255);
    assert!(mask.alpha_r8[0] < 32);
    assert!(align_background(&base, &base, area).is_none());
    let unrelated = RgbaImage::from_pixel(100, 100, Rgba([255, 0, 0, 255]));
    assert!(align_background(&base, &unrelated, area).is_none());
    assert!(align_background(&base, &shifted, [0., 0., f32::NAN, 1.]).is_none());
}

#[derive(Clone, Copy)]
struct EyeSpec {
    shift: (f32, f32),
    angle_deg: f32,
    bias: [i32; 3],
    closed: bool,
    gaze_dx: f32,
    occluded: bool,
}

impl Default for EyeSpec {
    fn default() -> Self {
        Self {
            shift: (0.0, 0.0),
            angle_deg: 0.0,
            bias: [0, 0, 0],
            closed: false,
            gaze_dx: 0.0,
            occluded: false,
        }
    }
}

fn eye_scene(w: u32, h: u32, spec: EyeSpec) -> RgbaImage {
    let cx = w as f32 * 0.5 + spec.shift.0;
    let cy = h as f32 * 0.5 + spec.shift.1;
    let (sin, cos) = spec.angle_deg.to_radians().sin_cos();
    let scale = w.min(h) as f32 / 200.0;
    RgbaImage::from_fn(w, h, |x, y| {
        let rx = (x as f32 - cx) / scale;
        let ry = (y as f32 - cy) / scale;
        let lx = cos * rx + sin * ry;
        let ly = -sin * rx + cos * ry;

        // Skin + soft orbital shading + arched eyebrow above the eye.
        let shade = ((lx * 0.09).sin() * 9.0 + (ly * 0.11).cos() * 7.0) as i32;
        let mut rgb = [208 + shade, 166 + shade, 142 + shade];
        let brow_y = -21.0 + (lx * 0.06).powi(2) * 4.5;
        if lx.abs() < 34.0 && (ly - brow_y).abs() < 3.6 {
            let hair = if ((lx * 1.4 + ly * 0.6).round() as i32).rem_euclid(3) == 0 {
                -18
            } else {
                0
            };
            rgb = [72 + hair, 52 + hair, 44 + hair];
        }
        // Subtle nose bridge landmark on the left and temple texture on the right.
        if (-52.0..-36.0).contains(&lx) && ly > -8.0 && ly < 32.0 {
            rgb = [184 + shade, 144 + shade, 122 + shade];
        }

        // Eye aperture centered at (0, 0): almond shape ~42px wide, ~18px tall.
        let ex = lx / 21.0;
        let ey = ly / 9.5;
        let almond = ex * ex + ey * ey;
        if spec.closed {
            // Closed eyelid with horizontal dark lash curve.
            let lid_y = 2.0 + 3.0 * ex * ex;
            if lx.abs() < 22.0 && (ly - lid_y).abs() < 1.8 {
                rgb = [45, 32, 30];
            } else if almond < 1.05 {
                rgb = [196 + shade / 2, 154 + shade / 2, 132 + shade / 2];
            }
        } else if almond < 1.0 {
            // White sclera.
            rgb = [234, 229, 226];
            // Colored iris + crisp pupil + specular catchlight.
            let ix = lx - spec.gaze_dx;
            let iy = ly;
            let ir = ix.hypot(iy);
            if ir < 8.4 {
                let spoke = (((iy.atan2(ix) * 9.0).sin()) * 14.0) as i32;
                rgb = [58 + spoke, 112 + spoke, 148 + spoke];
                if ir > 6.8 {
                    rgb = [32, 56, 76];
                }
            }
            if ir < 3.6 {
                rgb = [22, 18, 22];
            }
            if (ix + 2.4).hypot(iy + 2.2) < 1.5 {
                rgb = [252, 252, 255];
            }
        } else if almond < 1.32 && ly < 1.0 {
            // Upper eyelash border.
            rgb = [42, 30, 28];
        }
        // Upper eyelid crease.
        let crease_y = -11.0 + 5.0 * ex * ex;
        if lx.abs() < 22.0 && (ly - crease_y).abs() < 1.1 {
            rgb = [132, 96, 82];
        }
        if spec.occluded && (lx - ly * 0.45 + 3.0).abs() < 4.5 {
            rgb = [36, 28, 24];
        }

        Rgba([
            (rgb[0] + spec.bias[0]).clamp(0, 255) as u8,
            (rgb[1] + spec.bias[1]).clamp(0, 255) as u8,
            (rgb[2] + spec.bias[2]).clamp(0, 255) as u8,
            255,
        ])
    })
}

fn horizontal_motion_blur(src: &RgbaImage, radius: i32) -> RgbaImage {
    let (w, h) = src.dimensions();
    let count = (radius * 2 + 1) as f32;
    RgbaImage::from_fn(w, h, |x, y| {
        let mut acc = [0.0f32; 3];
        for dx in -radius..=radius {
            let px = (x as i32 + dx).clamp(0, w as i32 - 1) as u32;
            let p = src.get_pixel(px, y);
            for k in 0..3 {
                acc[k] += p[k] as f32;
            }
        }
        Rgba([
            (acc[0] / count).round() as u8,
            (acc[1] / count).round() as u8,
            (acc[2] / count).round() as u8,
            255,
        ])
    })
}

fn add_grain(src: &RgbaImage, amplitude: i32) -> RgbaImage {
    let (w, h) = src.dimensions();
    RgbaImage::from_fn(w, h, |x, y| {
        let p = src.get_pixel(x, y);
        let mut state = x.wrapping_mul(73856093) ^ y.wrapping_mul(19349663) ^ 0x9e3779b9;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            ((state % (amplitude as u32 * 2 + 1)) as i32) - amplitude
        };
        Rgba([
            (p[0] as i32 + next()).clamp(0, 255) as u8,
            (p[1] as i32 + next()).clamp(0, 255) as u8,
            (p[2] as i32 + next()).clamp(0, 255) as u8,
            255,
        ])
    })
}

#[test]
fn detail_aligns_shifted_rotated_exposed_sharp_eye_and_preserves_crisp_layer() {
    let sharp_base = eye_scene(240, 240, EyeSpec::default());
    let soft_base = image::imageops::blur(&sharp_base, 1.8);
    let donor = eye_scene(
        240,
        240,
        EyeSpec {
            shift: (7.0, -5.0),
            angle_deg: 2.2,
            bias: [10, 6, -4],
            ..Default::default()
        },
    );
    let area = [0.34, 0.36, 0.66, 0.62];
    let matched = align_detail(&soft_base, &donor, area).expect("should align sharp eye");
    let [u, v] = matched.patch.map([0.5, 0.49]);
    let expected_u = 0.5 + 7.0 / 240.0;
    let expected_v = 0.49 - 5.0 / 240.0;
    assert!(
        (u - expected_u).abs() < 0.008 && (v - expected_v).abs() < 0.008,
        "mapped ({u}, {v}) vs expected ({expected_u}, {expected_v}), patch={:?}",
        matched.patch
    );
    assert!(
        matched.metrics.sharpness_ratio > 1.30,
        "{:?}",
        matched.metrics
    );
    assert!(matched.metrics.similarity > 0.70, "{:?}", matched.metrics);
    let layer = matched.patch.layer(&donor, "Detail".into()).unwrap();
    let mask = layer.mask.unwrap();
    let center = (mask.height / 2 * mask.width + mask.width / 2) as usize;
    assert_eq!(mask.alpha_r8[center], 255);
    assert_eq!(mask.alpha_r8[0], 0);
}

#[test]
fn detail_handles_mild_motion_blurred_base_against_sharp_donor() {
    let sharp_base = eye_scene(240, 240, EyeSpec::default());
    let shaken_base = horizontal_motion_blur(&sharp_base, 2);
    let donor = eye_scene(
        240,
        240,
        EyeSpec {
            shift: (-5.0, 4.0),
            ..Default::default()
        },
    );
    let area = [0.34, 0.36, 0.66, 0.62];
    let matched = align_detail(&shaken_base, &donor, area).expect("should recover shaken detail");
    assert!(
        matched.metrics.sharpness_ratio > 1.20,
        "{:?}",
        matched.metrics
    );
}

#[test]
fn detail_rejects_blink_gaze_shift_occlusion_and_expression_change() {
    let sharp_base = eye_scene(240, 240, EyeSpec::default());
    let soft_base = image::imageops::blur(&sharp_base, 1.8);
    let area = [0.34, 0.36, 0.66, 0.62];

    let blink = eye_scene(
        240,
        240,
        EyeSpec {
            closed: true,
            ..Default::default()
        },
    );
    assert_eq!(
        align_detail(&soft_base, &blink, area).unwrap_err(),
        DetailRejection::ContentChanged
    );

    let gaze = eye_scene(
        240,
        240,
        EyeSpec {
            gaze_dx: 6.0,
            ..Default::default()
        },
    );
    assert_eq!(
        align_detail(&soft_base, &gaze, area).unwrap_err(),
        DetailRejection::ContentChanged
    );

    let occluded = eye_scene(
        240,
        240,
        EyeSpec {
            occluded: true,
            ..Default::default()
        },
    );
    assert_eq!(
        align_detail(&soft_base, &occluded, area).unwrap_err(),
        DetailRejection::ContentChanged
    );

    // Changed mouth expression: neutral closed mouth vs wide open smile with teeth.
    let mouth_scene = |open_smile: bool| {
        RgbaImage::from_fn(200, 200, |x, y| {
            let dx = x as f32 - 100.0;
            let dy = y as f32 - 100.0;
            let mut rgb = [205u8, 162, 140];
            if open_smile {
                let mouth = (dx / 24.0).powi(2) + ((dy - 2.0) / 11.0).powi(2);
                if mouth < 1.0 {
                    rgb = if dy < 3.0 {
                        [244, 242, 236]
                    } else {
                        [92, 28, 36]
                    };
                } else if mouth < 1.3 {
                    rgb = [178, 76, 84];
                }
            } else if dx.abs() < 20.0 && dy.abs() < 2.5 {
                rgb = [152, 74, 80];
            }
            Rgba([rgb[0], rgb[1], rgb[2], 255])
        })
    };
    let soft_neutral = image::imageops::blur(&mouth_scene(false), 1.6);
    let sharp_smile = mouth_scene(true);
    assert_eq!(
        align_detail(&soft_neutral, &sharp_smile, [0.32, 0.36, 0.68, 0.64]).unwrap_err(),
        DetailRejection::ContentChanged
    );
}

#[test]
fn detail_rejects_identical_softer_motion_blurred_and_noisy_donors() {
    let sharp_base = eye_scene(240, 240, EyeSpec::default());
    let soft_base = image::imageops::blur(&sharp_base, 1.8);
    let area = [0.34, 0.36, 0.66, 0.62];

    assert_eq!(
        align_detail(&soft_base, &soft_base, area).unwrap_err(),
        DetailRejection::NotSharper
    );
    let softer = image::imageops::blur(&sharp_base, 3.0);
    assert_eq!(
        align_detail(&soft_base, &softer, area).unwrap_err(),
        DetailRejection::NotSharper
    );
    let slightly_soft = image::imageops::blur(&sharp_base, 0.9);
    let smeared = horizontal_motion_blur(&sharp_base, 4);
    assert_eq!(
        align_detail(&slightly_soft, &smeared, area).unwrap_err(),
        DetailRejection::NotSharper
    );
    let noisy_soft = add_grain(&soft_base, 14);
    assert_eq!(
        align_detail(&soft_base, &noisy_soft, area).unwrap_err(),
        DetailRejection::NotSharper
    );
}

#[test]
fn detail_ranks_tack_sharp_above_mildly_sharp_and_rejects_invalid() {
    let sharp_base = eye_scene(240, 240, EyeSpec::default());
    let soft_base = image::imageops::blur(&sharp_base, 2.4);
    let area = [0.34, 0.36, 0.66, 0.62];

    let tack_sharp = eye_scene(
        240,
        240,
        EyeSpec {
            shift: (4.0, -3.0),
            ..Default::default()
        },
    );
    let mild_sharp = image::imageops::blur(
        &eye_scene(
            240,
            240,
            EyeSpec {
                shift: (-3.0, 2.0),
                ..Default::default()
            },
        ),
        1.0,
    );
    let best = align_detail(&soft_base, &tack_sharp, area).expect("tack sharp");
    let mid = align_detail(&soft_base, &mild_sharp, area).expect("mild sharp");
    assert!(
        best.metrics.score > mid.metrics.score
            && best.metrics.donor_sharpness > mid.metrics.donor_sharpness,
        "best={:?} mid={:?}",
        best.metrics,
        mid.metrics
    );
    assert!(
        (detail_sharpness(&soft_base, area).unwrap() - best.metrics.base_sharpness).abs() < 1e-5
    );
    assert_eq!(
        align_detail(&soft_base, &tack_sharp, [0.5, 0.5, 0.2, 0.2]).unwrap_err(),
        DetailRejection::InvalidRegion
    );
    assert_eq!(
        align_detail(&soft_base, &tack_sharp, [0.0, 0.0, f32::NAN, 1.0]).unwrap_err(),
        DetailRejection::InvalidRegion
    );
    let unrelated = RgbaImage::from_pixel(240, 240, Rgba([20, 220, 40, 255]));
    assert!(align_detail(&soft_base, &unrelated, area).is_err());
}

#[test]
fn detail_refine_patch_polishes_full_res_alignment() {
    let full_sharp = eye_scene(480, 480, EyeSpec::default());
    let full_soft = image::imageops::blur(&full_sharp, 2.2);
    let full_donor = eye_scene(
        480,
        480,
        EyeSpec {
            shift: (9.0, -7.0),
            ..Default::default()
        },
    );
    let area = [0.34, 0.36, 0.66, 0.62];
    let mut approx = align_detail(
        &image::imageops::thumbnail(&full_soft, 240, 240),
        &image::imageops::thumbnail(&full_donor, 240, 240),
        area,
    )
    .expect("preview match")
    .patch;
    // Perturb by ~1.5 full-res pixels to simulate preview quantization error.
    approx.origin[0] += 1.5 / 480.0;
    approx.origin[1] -= 1.5 / 480.0;
    let err_before = {
        let [u, v] = approx.map([0.5, 0.49]);
        (u - (0.5 + 9.0 / 480.0)).hypot(v - (0.49 - 7.0 / 480.0))
    };
    let polished = refine_detail_patch(&full_soft, &full_donor, approx);
    let err_after = {
        let [u, v] = polished.map([0.5, 0.49]);
        (u - (0.5 + 9.0 / 480.0)).hypot(v - (0.49 - 7.0 / 480.0))
    };
    assert!(
        err_after < err_before && err_after < 1.5 / 480.0,
        "before={err_before} after={err_after}"
    );
}

#[test]
fn detail_tracks_selected_eye_in_two_eye_portrait_with_local_head_motion() {
    let portrait = |head_dx: f32, head_dy: f32| {
        RgbaImage::from_fn(320, 200, |x, y| {
            let fx = x as f32;
            let fy = y as f32;
            let hx = fx - (160.0 + head_dx);
            let hy = fy - (100.0 + head_dy);
            // Static textured background outside the head ellipse.
            if (hx / 82.0).powi(2) + (hy / 88.0).powi(2) > 1.0 {
                let pat = (((x / 8 + y / 8) % 2) * 55 + 60) as u8;
                return Rgba([pat, pat + 20, pat + 45, 255]);
            }
            let mut rgb = [206i32, 162, 138];
            // Nose bridge shadow along vertical centerline (breaks left/right symmetry).
            if hx.abs() < 6.0 && (-12.0..28.0).contains(&hy) {
                rgb = [174, 134, 112];
            }
            // Left eye at hx = -30, right eye at hx = +30 (distinct outer brow slant).
            for (ex_c, side) in [(-30.0f32, -1.0f32), (30.0f32, 1.0f32)] {
                let lx = hx - ex_c;
                let ly = hy + 6.0;
                let brow_y = -15.0 + side * lx * 0.12;
                if lx.abs() < 18.0 && (ly - brow_y).abs() < 2.4 {
                    rgb = [68, 48, 40];
                }
                let almond = (lx / 14.0).powi(2) + (ly / 6.5).powi(2);
                if almond < 1.0 {
                    rgb = [234, 229, 226];
                    let ir = lx.hypot(ly);
                    if ir < 5.6 {
                        rgb = if side < 0.0 {
                            [52, 110, 146]
                        } else {
                            [56, 114, 148]
                        };
                    }
                    if ir < 2.4 {
                        rgb = [22, 18, 22];
                    }
                    if (lx + 1.6).hypot(ly + 1.5) < 1.1 {
                        rgb = [252, 252, 255];
                    }
                } else if almond < 1.32 && ly < 1.0 {
                    rgb = [42, 30, 28];
                }
            }
            Rgba([rgb[0] as u8, rgb[1] as u8, rgb[2] as u8, 255])
        })
    };
    let soft_base = image::imageops::blur(&portrait(0.0, 0.0), 1.8);
    let sharp_moved_head = portrait(8.0, -3.0);
    // Select ONLY the left eye (center around x = 130/320 = 0.40625, y = 94/200 = 0.47).
    let left_eye = [0.33, 0.36, 0.49, 0.56];
    let matched =
        align_detail(&soft_base, &sharp_moved_head, left_eye).expect("should track moved left eye");
    let [u, v] = matched.patch.map([0.41, 0.46]);
    let expected_u = 0.41 + 8.0 / 320.0;
    let expected_v = 0.46 - 3.0 / 200.0;
    assert!(
        (u - expected_u).abs() < 0.008 && (v - expected_v).abs() < 0.008,
        "mapped ({u}, {v}) vs expected ({expected_u}, {expected_v}), patch={:?}",
        matched.patch
    );
    assert!(
        matched.metrics.sharpness_ratio > 1.30,
        "{:?}",
        matched.metrics
    );
}
