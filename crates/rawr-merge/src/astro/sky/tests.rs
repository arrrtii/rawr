use super::{SkyError, detect, horizon};
use crate::LinearFrame;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

/// Deterministic xorshift32 PRNG for reproducible synthetic nightscapes.
struct Rng(u32);

impl Rng {
    fn new(seed: u32) -> Self {
        Self(seed.max(1))
    }

    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        (x as f32) / (u32::MAX as f32)
    }

    fn signed(&mut self) -> f32 {
        self.next_f32() * 2.0 - 1.0
    }
}

/// Paints a small Gaussian star into `frame` and returns its center.
fn add_star(frame: &mut LinearFrame, cx: f32, cy: f32, peak: f32, color: [f32; 3]) -> [f32; 2] {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let x0 = (cx.floor() as isize - 3).max(0) as usize;
    let x1 = (cx.ceil() as isize + 3).min(w as isize - 1) as usize;
    let y0 = (cy.floor() as isize - 3).max(0) as usize;
    let y1 = (cy.ceil() as isize + 3).min(h as isize - 1) as usize;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let wgt = (-0.5 * (dx * dx + dy * dy) / 1.1).exp() * peak;
            let px = &mut frame.rgb[y * w + x];
            px[0] += wgt * color[0];
            px[1] += wgt * color[1];
            px[2] += wgt * color[2];
        }
    }
    [cx, cy]
}

/// Builds a synthetic landscape frame from a column-wise horizon `horizon_y(x)` and optional
/// twilight gradient + stars. Returns `(frame, stars, expected_sky_mask)`.
fn build_landscape(
    dims: (u32, u32),
    sky_top: [f32; 3],
    sky_bot: [f32; 3],
    ground: [f32; 3],
    horizon_fn: impl Fn(usize) -> usize,
    noise_amp: f32,
    star_count: usize,
) -> (LinearFrame, Vec<[f32; 2]>, Vec<bool>) {
    let (w, h) = dims;
    let wu = w as usize;
    let hu = h as usize;
    let mut frame = LinearFrame::zeros(w, h);
    let mut expected = vec![false; wu * hu];
    let mut rng = Rng::new(0x5EED_CAFE);

    for x in 0..wu {
        let hy = horizon_fn(x).clamp(1, hu);
        for y in 0..hu {
            let is_sky = y < hy;
            expected[y * wu + x] = is_sky;
            let base = if is_sky {
                let t = y as f32 / hu.max(1) as f32;
                [
                    sky_top[0] + (sky_bot[0] - sky_top[0]) * t,
                    sky_top[1] + (sky_bot[1] - sky_top[1]) * t,
                    sky_top[2] + (sky_bot[2] - sky_top[2]) * t,
                ]
            } else {
                ground
            };
            let n = rng.signed() * noise_amp;
            frame.rgb[y * wu + x] = [
                (base[0] + n).max(0.0),
                (base[1] + n).max(0.0),
                (base[2] + n).max(0.0),
            ];
        }
    }

    let mut stars = Vec::new();
    for _ in 0..star_count {
        let sx = 3.0 + rng.next_f32() * (wu.saturating_sub(6) as f32);
        let hy = horizon_fn(sx as usize).clamp(4, hu);
        if hy <= 6 {
            continue;
        }
        let sy = 2.0 + rng.next_f32() * ((hy - 5) as f32);
        let peak = 0.4 + rng.next_f32() * 1.5;
        stars.push(add_star(&mut frame, sx, sy, peak, [1.0, 0.96, 0.92]));
    }

    (frame, stars, expected)
}

fn mask_iou(mask: &[u8], expected_sky: &[bool]) -> f32 {
    let mut inter = 0usize;
    let mut union = 0usize;
    for (&m, &exp) in mask.iter().zip(expected_sky.iter()) {
        let pred = m >= 128;
        if pred && exp {
            inter += 1;
        }
        if pred || exp {
            union += 1;
        }
    }
    if union == 0 {
        1.0
    } else {
        inter as f32 / union as f32
    }
}

#[test]
fn detects_diverse_horizon_shapes() {
    let cancel = AtomicBool::new(false);
    let w = 240u32;
    let h = 160u32;
    let sky_top = [0.0025, 0.0040, 0.0095];
    let sky_bot = [0.0120, 0.0110, 0.0160];
    let ground = [0.0003, 0.00035, 0.0004];

    // 1. Flat horizon with twilight gradient and stars.
    let (flat, stars, exp) = build_landscape((w, h), sky_top, sky_bot, ground, |_| 96, 0.0002, 40);
    let mask = detect(&flat, &stars, &cancel).unwrap();
    assert_eq!(mask.len(), (w * h) as usize);
    assert!(mask[..w as usize].iter().all(|&v| v == 255));
    let iou = mask_iou(&mask, &exp);
    assert!(iou > 0.97, "flat horizon IoU too low: {iou:.4}");

    // 2. Mountain ridge (sine + peaks) with empty stars slice.
    let (mtn, _, exp_mtn) = build_landscape(
        (w, h),
        sky_top,
        sky_bot,
        ground,
        |x| {
            let u = x as f32 / w as f32;
            let ridge = 0.56 - 0.22 * (u * std::f32::consts::PI * 2.5).sin().abs()
                + 0.08 * (u * 13.0).cos();
            (ridge * h as f32).round() as usize
        },
        0.0002,
        0,
    );
    let mask_mtn = detect(&mtn, &[], &cancel).unwrap();
    let iou_mtn = mask_iou(&mask_mtn, &exp_mtn);
    assert!(iou_mtn > 0.96, "mountain ridge IoU too low: {iou_mtn:.4}");

    // 3. Steeply sloped horizon (left high mountain dropping into right valley).
    let (slope, stars_s, exp_s) = build_landscape(
        (w, h),
        sky_top,
        sky_bot,
        ground,
        |x| {
            let u = x as f32 / (w - 1) as f32;
            ((0.28 + 0.52 * u) * h as f32).round() as usize
        },
        0.0002,
        35,
    );
    let mask_s = detect(&slope, &stars_s, &cancel).unwrap();
    let iou_s = mask_iou(&mask_s, &exp_s);
    assert!(iou_s > 0.96, "sloped horizon IoU too low: {iou_s:.4}");

    // 4. Stepped urban skyline with sharp vertical building cliffs.
    let (city, stars_c, exp_c) = build_landscape(
        (w, h),
        sky_top,
        sky_bot,
        ground,
        |x| match x {
            0..=45 => 112,
            46..=88 => 52,
            89..=130 => 104,
            131..=165 => 40,
            166..=195 => 96,
            _ => 118,
        },
        0.00015,
        30,
    );
    let mask_c = detect(&city, &stars_c, &cancel).unwrap();
    let iou_c = mask_iou(&mask_c, &exp_c);
    assert!(iou_c > 0.95, "stepped skyline IoU too low: {iou_c:.4}");

    // 5. Low horizon (ground only in bottom 12%).
    let (low, stars_l, exp_l) =
        build_landscape((w, h), sky_top, sky_bot, ground, |_| 140, 0.0001, 45);
    let mask_l = detect(&low, &stars_l, &cancel).unwrap();
    let iou_l = mask_iou(&mask_l, &exp_l);
    assert!(iou_l > 0.96, "low horizon IoU too low: {iou_l:.4}");

    // 6. High horizon (sky only in top 18%).
    let (high, stars_h, exp_h) =
        build_landscape((w, h), sky_top, sky_bot, ground, |_| 28, 0.0001, 15);
    let mask_h = detect(&high, &stars_h, &cancel).unwrap();
    let iou_h = mask_iou(&mask_h, &exp_h);
    assert!(iou_h > 0.92, "high horizon IoU too low: {iou_h:.4}");
}

#[test]
fn detects_fine_tree_branches_and_sky_gaps() {
    let cancel = AtomicBool::new(false);
    let w = 240usize;
    let h = 160usize;
    let sky = [0.008, 0.012, 0.024];
    let fg = [0.0003, 0.0003, 0.0003];

    let mut frame = LinearFrame::zeros(w as u32, h as u32);
    let mut expected = vec![true; w * h];

    // Fill sky and base ground (y >= 115).
    for y in 0..h {
        for x in 0..w {
            if y >= 115 {
                frame.rgb[y * w + x] = fg;
                expected[y * w + x] = false;
            } else {
                frame.rgb[y * w + x] = sky;
            }
        }
    }

    // Add a thin vertical pine trunk + 2px fine branches sticking well into the sky.
    for y in 42..115 {
        for x in 78..82 {
            frame.rgb[y * w + x] = fg;
            expected[y * w + x] = false;
        }
    }
    // 2px-thick diagonal side branches protruding left and right.
    for step in 0..24usize {
        for dy in 0..2usize {
            let y = 55 + step / 2 + dy;
            let xl = 78 - step;
            let xr = 82 + step;
            frame.rgb[y * w + xl] = fg;
            expected[y * w + xl] = false;
            frame.rgb[y * w + xr] = fg;
            expected[y * w + xr] = false;
        }
    }

    // Add a rock arch on the right (x = 140..215, top y = 62) with a large sky gap underneath.
    for y in 62..115 {
        for x in 140..215 {
            let in_hole = (158..198).contains(&x) && (78..108).contains(&y);
            if !in_hole {
                frame.rgb[y * w + x] = fg;
                expected[y * w + x] = false;
            }
        }
    }

    let stars = vec![
        add_star(&mut frame, 30.0, 25.0, 0.8, [1.0, 1.0, 1.0]),
        add_star(&mut frame, 120.0, 30.0, 0.7, [1.0, 0.95, 0.9]),
        add_star(&mut frame, 178.0, 92.0, 0.6, [1.0, 1.0, 1.0]), // Star inside arch gap!
    ];

    let mask = detect(&frame, &stars, &cancel).unwrap();

    // Verify fine protruding trunk & diagonal branches are masked as foreground (low alpha).
    assert!(
        mask[50 * w + 80] < 40,
        "thin tree top should be foreground, got {}",
        mask[50 * w + 80]
    );
    assert!(
        mask[62 * w + 64] < 64,
        "fine left branch should be foreground, got {}",
        mask[62 * w + 64]
    );
    assert!(
        mask[62 * w + 96] < 64,
        "fine right branch should be foreground, got {}",
        mask[62 * w + 96]
    );

    // Verify arch bridge is foreground and enclosed sky hole underneath is sky.
    assert!(
        mask[70 * w + 178] < 40,
        "rock arch bridge should be foreground, got {}",
        mask[70 * w + 178]
    );
    assert!(
        mask[92 * w + 178] > 220,
        "sky gap inside rock arch should be sky, got {}",
        mask[92 * w + 178]
    );

    let iou = mask_iou(&mask, &expected);
    assert!(iou > 0.95, "fine branches & arch gap IoU too low: {iou:.4}");
}

#[test]
fn preserves_full_resolution_fine_branches_when_downsampled() {
    let cancel = AtomicBool::new(false);
    // Large enough to force >3x downsampling (longest side > MAX_COARSE_DIM = 384).
    let w = 1200usize;
    let h = 800usize;
    let sky = [0.010, 0.014, 0.028];
    let fg = [0.0004, 0.0004, 0.0005];

    let mut frame = LinearFrame::zeros(w as u32, h as u32);
    for y in 0..h {
        let row = y * w;
        let px = if y < 520 { sky } else { fg };
        frame.rgb[row..row + w].fill(px);
    }

    // Draw a thin 3px-wide spire/branch extending 140 native pixels above the horizon
    // (less than 1 coarse pixel wide at 3.125x downsampling!).
    for y in 380..520 {
        for x in 599..602 {
            frame.rgb[y * w + x] = fg;
        }
    }

    // Draw a 4px-wide sky gap inside a canopy block below the horizon.
    for y in 470..520 {
        for x in 260..340 {
            frame.rgb[y * w + x] = fg;
        }
    }
    for y in 482..508 {
        for x in 298..302 {
            frame.rgb[y * w + x] = sky;
        }
    }

    let mask = detect(&frame, &[], &cancel).unwrap();
    assert_eq!(mask.len(), w * h);

    // Native-resolution 3px branch must be resolved sharply as foreground, while adjacent sky stays 255.
    assert!(
        mask[430 * w + 600] < 48,
        "3px native branch center should be foreground, got {}",
        mask[430 * w + 600]
    );
    assert!(
        mask[430 * w + 595] > 235 && mask[430 * w + 605] > 235,
        "sky right next to 3px branch should stay pure sky, got ({}, {})",
        mask[430 * w + 595],
        mask[430 * w + 605]
    );

    // Native-resolution 4px canopy gap must remain sky while surrounding canopy stays foreground.
    assert!(
        mask[495 * w + 300] > 210,
        "4px native canopy sky gap should be sky, got {}",
        mask[495 * w + 300]
    );
    assert!(
        mask[495 * w + 285] < 40 && mask[495 * w + 315] < 40,
        "canopy surrounding gap should be foreground, got ({}, {})",
        mask[495 * w + 285],
        mask[495 * w + 315]
    );
}

#[test]
fn handles_all_sky_frames_without_false_horizon() {
    let cancel = AtomicBool::new(false);
    let w = 200u32;
    let h = 150u32;

    // 1. Uniform night sky (empty stars).
    let mut uniform = LinearFrame::zeros(w, h);
    uniform.rgb.fill([0.005, 0.008, 0.018]);
    let mask_u = detect(&uniform, &[], &cancel).unwrap();
    assert!(
        mask_u.iter().all(|&v| v == 255),
        "uniform sky must be all 255"
    );

    // 2. Smooth vertical twilight gradient sky with no ground.
    let mut grad = LinearFrame::zeros(w, h);
    for y in 0..h as usize {
        let t = y as f32 / (h - 1) as f32;
        let px = [0.003 + 0.05 * t, 0.006 + 0.03 * t, 0.02 + 0.01 * t];
        grad.rgb[y * w as usize..(y + 1) * w as usize].fill(px);
    }
    let mask_g = detect(&grad, &[], &cancel).unwrap();
    assert!(
        mask_g.iter().all(|&v| v == 255),
        "smooth twilight gradient all-sky must be all 255"
    );

    // 3. Starry deep sky with diffuse Milky Way band across the center.
    let mut mw = LinearFrame::zeros(w, h);
    let mut rng = Rng::new(42);
    for y in 0..h as usize {
        for x in 0..w as usize {
            let yn = y as f32 / h as f32;
            let xn = x as f32 / w as f32;
            let d = (yn - (0.35 + 0.30 * xn)) / 0.16;
            let band = (-0.5 * d * d).exp();
            let n = rng.signed() * 0.0002;
            mw.rgb[y * w as usize + x] = [
                (0.004 + 0.014 * band + n).max(0.0),
                (0.006 + 0.015 * band + n).max(0.0),
                (0.012 + 0.018 * band + n).max(0.0),
            ];
        }
    }
    let mut stars = Vec::new();
    for _ in 0..80 {
        let sx = 4.0 + rng.next_f32() * (w as f32 - 8.0);
        let sy = 4.0 + rng.next_f32() * (h as f32 - 8.0);
        stars.push(add_star(&mut mw, sx, sy, 0.7, [1.0, 0.98, 0.95]));
    }
    let mask_mw_stars = detect(&mw, &stars, &cancel).unwrap();
    assert!(
        mask_mw_stars.iter().all(|&v| v == 255),
        "Milky Way all-sky with stars must be all 255"
    );
    let mask_mw_empty = detect(&mw, &[], &cancel).unwrap();
    assert!(
        mask_mw_empty.iter().all(|&v| v == 255),
        "Milky Way all-sky without stars must be all 255"
    );
}

#[test]
fn handles_isoluminant_color_horizon_and_bright_moonlit_foreground() {
    let cancel = AtomicBool::new(false);
    let w = 200u32;
    let h = 140u32;

    // 1. Iso-luminant blue sky vs warm reddish foreground (identical Rec.2020 luminance!).
    // Rec.2020 Y = 0.2627*R + 0.6780*G + 0.0593*B.
    // Sky: [0.004, 0.012, 0.064] -> Y = 0.01298
    // Fg:  [0.036, 0.0051, 0.001] -> Y = 0.01297
    let (iso, _, exp_iso) = build_landscape(
        (w, h),
        [0.004, 0.012, 0.064],
        [0.004, 0.012, 0.064],
        [0.036, 0.0051, 0.001],
        |x| 75 + ((x as f32 * 0.05).sin() * 14.0).round() as usize,
        0.0001,
        0,
    );
    let mask_iso = detect(&iso, &[], &cancel).unwrap();
    let iou_iso = mask_iou(&mask_iso, &exp_iso);
    assert!(
        iou_iso > 0.96,
        "iso-luminant color horizon IoU too low: {iou_iso:.4}"
    );

    // 2. Moonlit snow foreground BRIGHTER than night sky, with bright stars in sky.
    let (snow, stars, exp_snow) = build_landscape(
        (w, h),
        [0.003, 0.005, 0.012],
        [0.004, 0.007, 0.015],
        [0.09, 0.10, 0.12],
        |x| 82 - ((x as f32 * 0.04).cos() * 12.0).round() as usize,
        0.0002,
        30,
    );
    let mask_snow = detect(&snow, &stars, &cancel).unwrap();
    let iou_snow = mask_iou(&mask_snow, &exp_snow);
    assert!(
        iou_snow > 0.95,
        "bright moonlit snow foreground IoU too low: {iou_snow:.4}"
    );
    // Bright stars in the darker sky must remain 255 (never inverted to ground!).
    for &[sx, sy] in &stars {
        let idx = (sy.round() as usize).min(h as usize - 1) * w as usize
            + (sx.round() as usize).min(w as usize - 1);
        assert_eq!(
            mask_snow[idx], 255,
            "star at ({sx}, {sy}) must remain sky 255 over bright snow"
        );
    }
}

#[test]
fn resists_spurious_ground_lights_in_star_catalog() {
    let cancel = AtomicBool::new(false);
    let w = 220u32;
    let h = 150u32;
    let (mut frame, mut stars, exp) = build_landscape(
        (w, h),
        [0.004, 0.006, 0.014],
        [0.010, 0.011, 0.018],
        [0.0003, 0.0003, 0.0004],
        |_| 86,
        0.00015,
        35,
    );

    // Inject a few spurious bright city lights well inside the foreground.
    for &(lx, ly) in &[(40.0, 125.0), (110.0, 132.0), (175.0, 120.0)] {
        stars.push(add_star(&mut frame, lx, ly, 1.2, [1.0, 0.6, 0.2]));
    }

    let mask = detect(&frame, &stars, &cancel).unwrap();
    let iou = mask_iou(&mask, &exp);
    assert!(
        iou > 0.95,
        "horizon should resist sparse spurious ground lights, IoU={iou:.4}"
    );
}

#[test]
fn manual_horizon_respects_height_feather_and_extremes() {
    let cancel = AtomicBool::new(false);
    let frame = LinearFrame::zeros(64, 100);

    // Sharp split at 0.5 with zero feather.
    let sharp = horizon(&frame, 0.5, 0.0, &cancel).unwrap();
    assert_eq!(sharp.len(), 64 * 100);
    for y in 0..50 {
        assert_eq!(sharp[y * 64], 255, "row {y} should be sky");
    }
    for y in 50..100 {
        assert_eq!(sharp[y * 64], 0, "row {y} should be ground");
    }

    // Smooth monotonic feather of 0.2 centered at 0.5 (transition band rows 40..60).
    let soft = horizon(&frame, 0.5, 0.2, &cancel).unwrap();
    assert_eq!(soft[0], 255);
    assert_eq!(soft[38 * 64], 255);
    assert!(soft[45 * 64] > 180 && soft[45 * 64] < 255);
    assert!(soft[55 * 64] > 0 && soft[55 * 64] < 75);
    assert_eq!(soft[62 * 64], 0);
    assert_eq!(soft[99 * 64], 0);
    for y in 1..100 {
        assert!(
            soft[y * 64] <= soft[(y - 1) * 64],
            "feathered horizon must be monotonically non-increasing at row {y}"
        );
    }

    // Extremes: height = 0.0 (all ground), height = 1.0 (all sky).
    let all_ground = horizon(&frame, 0.0, 0.1, &cancel).unwrap();
    assert!(all_ground.iter().all(|&v| v == 0));
    let all_sky = horizon(&frame, 1.0, 0.1, &cancel).unwrap();
    assert!(all_sky.iter().all(|&v| v == 255));

    // Non-finite parameters return typed Display errors.
    let err = horizon(&frame, f32::NAN, 0.05, &cancel).unwrap_err();
    assert!(matches!(err, SkyError::InvalidHorizon { .. }));
    assert!(!err.to_string().is_empty());

    let err_inf = horizon(&frame, 0.5, f32::INFINITY, &cancel).unwrap_err();
    assert!(matches!(err_inf, SkyError::InvalidHorizon { .. }));
}

#[test]
fn cancellation_aborts_detect_and_horizon() {
    let pre_cancelled = AtomicBool::new(true);
    let frame = LinearFrame::zeros(128, 96);

    assert_eq!(
        detect(&frame, &[], &pre_cancelled),
        Err(SkyError::Cancelled)
    );
    assert_eq!(
        horizon(&frame, 0.5, 0.05, &pre_cancelled),
        Err(SkyError::Cancelled)
    );
    assert!(
        SkyError::Cancelled
            .to_string()
            .to_ascii_lowercase()
            .contains("cancel")
    );

    // Concurrent cancellation flag set from another thread before/during large frame work.
    let large = LinearFrame::zeros(1600, 1000);
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_bg = Arc::clone(&cancel);
    let handle = thread::spawn(move || {
        cancel_bg.store(true, Ordering::Release);
    });
    handle.join().unwrap();
    assert_eq!(detect(&large, &[], &cancel), Err(SkyError::Cancelled));
    assert_eq!(horizon(&large, 0.5, 0.1, &cancel), Err(SkyError::Cancelled));
}

#[test]
fn rejects_lake_reflection_and_handles_ultradark_raw_scale() {
    let cancel = AtomicBool::new(false);
    let w = 220usize;
    let h = 150usize;

    // 1. Mountain silhouette above a glassy lake reflecting the night sky color.
    let sky = [0.006, 0.010, 0.024];
    let mountain = [0.0003, 0.0003, 0.0004];
    let lake = [0.005, 0.0085, 0.020];
    let mut frame = LinearFrame::zeros(w as u32, h as u32);
    let mut expected = vec![false; w * h];
    for x in 0..w {
        let ridge = 72 - (((x as f32 * 0.045).sin().abs()) * 18.0).round() as usize;
        for y in 0..h {
            let idx = y * w + x;
            if y < ridge {
                frame.rgb[idx] = sky;
                expected[idx] = true;
            } else if y < 108 {
                frame.rgb[idx] = mountain;
            } else {
                frame.rgb[idx] = lake;
            }
        }
    }
    let mask_lake = detect(&frame, &[], &cancel).unwrap();
    assert!(
        mask_lake[130 * w + 110] < 32,
        "lake reflection touching bottom must stay foreground, got {}",
        mask_lake[130 * w + 110]
    );
    let iou_lake = mask_iou(&mask_lake, &expected);
    assert!(
        iou_lake > 0.95,
        "lake reflection scene IoU too low: {iou_lake:.4}"
    );

    // 2. Ultra-dark linear night RAW values (~1e-4) with warm light-pollution dome.
    let (dark_raw, stars_d, exp_d) = build_landscape(
        (200, 140),
        [0.00025, 0.00035, 0.00075],
        [0.0022, 0.0014, 0.0009],
        [0.00003, 0.00003, 0.00004],
        |x| 84 - ((x as f32 * 0.03).sin() * 16.0).round() as usize,
        0.00002,
        30,
    );
    let mask_dark = detect(&dark_raw, &stars_d, &cancel).unwrap();
    let iou_dark = mask_iou(&mask_dark, &exp_d);
    assert!(
        iou_dark > 0.95,
        "ultra-dark linear RAW IoU too low: {iou_dark:.4}"
    );
}

#[test]
fn validates_dimensions_buffers_and_non_finite_pixels() {
    let cancel = AtomicBool::new(false);

    // Zero dimensions.
    let empty = LinearFrame {
        width: 0,
        height: 10,
        rgb: Vec::new(),
    };
    assert!(matches!(
        detect(&empty, &[], &cancel),
        Err(SkyError::InvalidDimensions {
            width: 0,
            height: 10
        })
    ));

    // Buffer length mismatch.
    let bad_buf = LinearFrame {
        width: 16,
        height: 16,
        rgb: vec![[0.0; 3]; 10],
    };
    let err = detect(&bad_buf, &[], &cancel).unwrap_err();
    assert_eq!(
        err,
        SkyError::InvalidPixelBuffer {
            expected: 256,
            actual: 10
        }
    );
    assert!(err.to_string().contains("256"));

    // 1x1 tiny frame succeeds cleanly.
    let tiny = LinearFrame {
        width: 1,
        height: 1,
        rgb: vec![[0.01, 0.02, 0.03]],
    };
    assert_eq!(detect(&tiny, &[], &cancel).unwrap(), vec![255]);

    // Non-finite pixels (NaN / Inf / negative) do not panic or corrupt output.
    let (mut dirty, _, exp) = build_landscape(
        (96, 64),
        [0.01, 0.015, 0.03],
        [0.02, 0.02, 0.03],
        [0.0005, 0.0005, 0.0005],
        |_| 36,
        0.0001,
        0,
    );
    dirty.rgb[5 * 96 + 10] = [f32::NAN, f32::INFINITY, -5.0];
    dirty.rgb[50 * 96 + 40] = [f32::NEG_INFINITY, f32::NAN, 0.0];
    let mask = detect(&dirty, &[[f32::NAN, 10.0], [-5.0, 20.0]], &cancel).unwrap();
    assert!(mask_iou(&mask, &exp) > 0.94);
}
