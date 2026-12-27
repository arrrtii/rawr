use super::{make_synthetic_linear_image, require_headless_gpu};
use crate::OverlayOptions;
use rawr_color::{Lut3D, Mat3};
use rawr_core::{EditRecipe, SpotPatch};
use rawr_decode::generate_synthetic_bayer_raw;

#[test]
fn headless_gpu_rcd_demosaic_and_histogram() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };

    let raw = generate_synthetic_bayer_raw(512, 340);
    let neutral = EditRecipe::default();
    gpu.pipeline.load_decoded_image(
        &gpu.device,
        &gpu.queue,
        &raw,
        &neutral,
        OverlayOptions::default(),
    );
    assert!(gpu.pipeline.poll_histogram(&gpu.device, true));

    let hist = gpu.pipeline.histogram().clone();
    assert_eq!(hist.total_pixels, 512 * 340);
    let luma_sum: u64 = hist.luma.iter().map(|&v| u64::from(v)).sum();
    assert_eq!(luma_sum, 512 * 340, "every pixel must land in a luma bin");

    // Sample middle of the neutral EV step wedge (y ~ 59% height, x ~ 64% -> ~0 EV 18% gray)
    let mid_neutral = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 328, 200)
        .expect("should read back mid-gray pixel");
    assert!(
        (mid_neutral[0] - mid_neutral[1]).abs() < 0.03
            && (mid_neutral[1] - mid_neutral[2]).abs() < 0.03,
        "neutral step wedge should stay color-neutral after RCD demosaic + WB + AgX: {mid_neutral:?}"
    );

    // Increase exposure by +1.5 EV and confirm pixel brightens cleanly
    let brighter = EditRecipe {
        exposure: 1.5,
        ..Default::default()
    };
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &brighter,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    let mid_bright = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 328, 200)
        .expect("should read back brightened pixel");
    assert!(
        mid_bright[1] > mid_neutral[1] + 0.10,
        "exposure +1.5 EV should lift luminance significantly: {mid_neutral:?} -> {mid_bright:?}"
    );
}

#[test]
fn headless_gpu_multiscale_hsl_bw_and_curve() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };

    let raw = generate_synthetic_bayer_raw(256, 170);
    let neutral = EditRecipe::default();
    assert!(
        !gpu.pipeline.has_full_ai_masks_texture(),
        "ai_masks_tex must stay a 1x1x16 placeholder until a raster mask is uploaded"
    );
    gpu.pipeline.load_decoded_image(
        &gpu.device,
        &gpu.queue,
        &raw,
        &neutral,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    assert!(
        !gpu.pipeline.has_full_ai_masks_texture(),
        "neutral develop without raster masks must not eagerly allocate 16 MB ai_masks_tex"
    );

    // Shadow region on left of neutral EV ramp (u=0.15 -> -3.45 EV, v=0.59)
    let shadow_base = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 38, 100)
        .expect("shadow baseline");
    // Bright highlight region in solar sky (u=0.72, v=0.28)
    let highlight_base = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 184, 48)
        .expect("highlight baseline");
    // Mid-gray baseline (u=0.64, v=0.59)
    let mid_base = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 164, 100)
        .expect("mid baseline");

    // 1. Multi-scale Shadows +80, Highlights -80, Clarity +50
    let tone_recipe = EditRecipe {
        shadows: 80.0,
        highlights: -80.0,
        clarity: 50.0,
        ..Default::default()
    };
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &tone_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);

    let shadow_lifted = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 38, 100)
        .expect("shadow lifted");
    let highlight_pulled = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 184, 48)
        .expect("highlight pulled");
    assert!(
        shadow_lifted[1] > shadow_base[1] + 0.04,
        "shadows +80 should lift dark tones: {shadow_base:?} -> {shadow_lifted:?}"
    );
    assert!(
        highlight_pulled[1] < highlight_base[1] - 0.02,
        "highlights -80 should recover bright sky: {highlight_base:?} -> {highlight_pulled:?}"
    );

    // 2. B&W mode makes RGB channels equal (R == G == B) on colorful swatch (orange swatch, bottom row col 0: u~0.06, v~0.91)
    let mut bw_recipe = EditRecipe::default();
    bw_recipe.bw.enabled = true;
    bw_recipe.bw.mix[0] = 35.0; // boost red channel luminance in B&W
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &bw_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);

    let bw_px = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 16, 152)
        .expect("bw color swatch pixel");
    assert!(
        (bw_px[0] - bw_px[1]).abs() < 0.006 && (bw_px[1] - bw_px[2]).abs() < 0.006,
        "B&W mode must produce neutral R==G==B output on saturated color swatch: {bw_px:?}"
    );

    // 3. Tone Curve LUT lifts midtones cleanly
    let mut curve_recipe = EditRecipe::default();
    curve_recipe.tone_curve.master_points = vec![[0.0, 0.0], [0.5, 0.78], [1.0, 1.0]];
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &curve_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);

    let mid_curved = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 164, 100)
        .expect("curved mid-gray");
    assert!(
        mid_curved[1] > mid_base[1] + 0.15,
        "lifted master tone curve LUT should brighten mid-gray significantly: {mid_base:?} -> {mid_curved:?}"
    );

    // 4. Creative 3D LUT upload & blending
    let mut warm_lut = Lut3D::identity();
    for rgb in &mut warm_lut.data {
        rgb[0] = (rgb[0] * 1.15).min(1.0);
        rgb[2] *= 0.65;
    }
    gpu.pipeline
        .set_cube_lut(&gpu.device, &gpu.queue, Some(&warm_lut));
    assert!(gpu.pipeline.has_cube_lut());
    let lut_recipe = EditRecipe {
        lut_strength: 100.0,
        ..Default::default()
    };
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &lut_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    let mid_lut = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 164, 100)
        .expect("lut mid-gray");
    assert!(
        mid_lut[0] > mid_lut[2] + 0.10,
        "warm 3D LUT should shift neutral gray warmer (R > B): {mid_lut:?}"
    );
    gpu.pipeline.set_cube_lut(&gpu.device, &gpu.queue, None);
    assert!(!gpu.pipeline.has_cube_lut());
}

#[test]
fn headless_gpu_spot_heal_and_full_readback() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };

    let raw = generate_synthetic_bayer_raw(256, 170);

    // Baseline full readback without spots
    let (bw, bh, base_px) = gpu
        .pipeline
        .render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, &raw, &EditRecipe::default())
        .expect("baseline full readback should succeed");
    assert_eq!((bw, bh), (256, 170));
    assert_eq!(base_px.len(), 256 * 170 * 4);

    // Clone bright right ramp region (u=0.85, v=0.59) onto dark left ramp region (u=0.12, v=0.59)
    let mut spot_recipe = EditRecipe::default();
    spot_recipe.spots.push(SpotPatch {
        id: "spot_1".to_owned(),
        target: [0.12, 0.59],
        source: [0.85, 0.59],
        radius: 0.06,
        feather: 0.25,
        opacity: 1.0,
        is_heal: false,
    });

    let (w, h, pixels) = gpu
        .pipeline
        .render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, &raw, &spot_recipe)
        .expect("spot-patched full readback should succeed");
    assert_eq!((w, h), (256, 170));
    assert_eq!(pixels.len(), 256 * 170 * 4);

    // Verify valid non-zero content and opaque alpha
    let max_g = pixels.iter().skip(1).step_by(4).copied().max().unwrap_or(0);
    let sum_g: u64 = pixels
        .iter()
        .skip(1)
        .step_by(4)
        .map(|&v| u64::from(v))
        .sum();
    let mean_g = sum_g / (256 * 170);
    assert!(
        max_g > 30_000,
        "image should have bright highlights: max_g={max_g}"
    );
    assert!(
        mean_g > 5_000,
        "image should have non-zero midtone content: mean_g={mean_g}"
    );
    assert_eq!(pixels[3], 65535, "alpha channel should be opaque 65535");

    // Verify target spot pixel brightened significantly after spot patch
    let tx = (0.12 * 256.0) as usize;
    let ty = (0.59 * 170.0) as usize;
    let idx = (ty * 256 + tx) * 4;
    assert!(
        pixels[idx + 1] > base_px[idx + 1].saturating_add(10_000),
        "spot patch should replace dark target pixel with bright source: {} -> {}",
        base_px[idx + 1],
        pixels[idx + 1]
    );

    // Verify seamless Heal mode (is_heal = true), DCP matrix override, and shader hot-reload
    let mut heal_recipe = EditRecipe::default();
    heal_recipe.spots.push(SpotPatch {
        id: "heal_1".to_owned(),
        target: [0.12, 0.59],
        source: [0.85, 0.59],
        radius: 0.05,
        feather: 0.4,
        opacity: 1.0,
        is_heal: true,
    });
    gpu.pipeline
        .reload_shaders_from_disk(&gpu.device)
        .expect("reloading all 6 WGSL shaders from disk should succeed");
    gpu.pipeline
        .set_dcp_matrix(&gpu.device, &gpu.queue, Some(Mat3::IDENTITY));
    let (hw, hh, heal_px) = gpu
        .pipeline
        .render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, &raw, &heal_recipe)
        .expect("heal full readback should succeed");
    assert_eq!((hw, hh), (256, 170));
    assert_eq!(heal_px.len(), 256 * 170 * 4);
    gpu.pipeline.set_dcp_matrix(&gpu.device, &gpu.queue, None);
}

#[test]
fn headless_gpu_lensfun_2d_field_applies_vignette_and_distortion_correction() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };

    let mut raw = generate_synthetic_bayer_raw(256, 170);
    raw.metadata.make = "Canon".to_owned();
    raw.metadata.model = "Canon EOS 5D Mark IV".to_owned();
    raw.metadata.lens = Some("Canon EF 24-70mm f/2.8L II USM".to_owned());
    raw.metadata.focal_length_mm = Some(24.0);
    raw.metadata.aperture = Some(2.8);
    raw.metadata.is_raw = true;

    // 1. Render with Auto Lens Profile OFF
    let mut off_recipe = EditRecipe::default();
    off_recipe.optics.enable_lens_profile = false;
    gpu.pipeline.load_decoded_image(
        &gpu.device,
        &gpu.queue,
        &raw,
        &off_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    let corner_off = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 4, 4)
        .expect("corner off");

    // 2. Render with Auto Lens Profile ON (full Lensfun DB + 2D GPU optics field)
    let on_recipe = EditRecipe::default();
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &on_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    assert!(gpu.pipeline.last_optics_info().matched);
    let corner_on = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 4, 4)
        .expect("corner on");

    assert!(
        corner_on[1] > corner_off[1] + 0.01,
        "Lensfun 2D vignetting field should brighten image corner: off={corner_off:?} -> on={corner_on:?}"
    );
}

#[test]
fn headless_gpu_lens_blur_depth_map_blurs_out_of_focus_region() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };

    // Crisp 2px alternating bright/dark vertical stripes across the entire 128x128 frame
    let img = make_synthetic_linear_image(128, 128, |x, _y| {
        if (x / 2).is_multiple_of(2) {
            [0.85, 0.85, 0.85]
        } else {
            [0.02, 0.02, 0.02]
        }
    });

    let neutral = EditRecipe::default();
    gpu.pipeline.load_decoded_image(
        &gpu.device,
        &gpu.queue,
        &img,
        &neutral,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    assert!(!gpu.pipeline.has_lens_blur_depth_map());

    // Upload a 128x128 R8 depth map: left half = 255 (near/in-focus), right half = 0 (far/blurry)
    let mut depth_r8 = vec![0u8; 128 * 128];
    for y in 0..128usize {
        for x in 0..64usize {
            depth_r8[y * 128 + x] = 255;
        }
    }
    gpu.pipeline
        .set_lens_blur_depth_map(&gpu.device, &gpu.queue, 128, 128, &depth_r8);
    assert!(gpu.pipeline.has_lens_blur_depth_map());

    let mut lb_recipe = EditRecipe {
        lens_blur: rawr_core::LensBlurSettings {
            enabled: true,
            blur_amount: 85.0,
            focal_depth: 1.0,
            focal_range: 0.15,
            bokeh_boost: 30.0,
            blade_count: 7,
            visualize_depth: false,
        },
        ..Default::default()
    };
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &lb_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);

    // Compare bright stripe (x % 4 == 0) vs dark stripe (x % 4 == 2) in left (in-focus) vs right (out-of-focus)
    let left_bright = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 24, 64)
        .expect("left bright");
    let left_dark = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 26, 64)
        .expect("left dark");
    let right_bright = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 96, 64)
        .expect("right bright");
    let right_dark = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 98, 64)
        .expect("right dark");

    let left_contrast = (left_bright[1] - left_dark[1]).abs();
    let right_contrast = (right_bright[1] - right_dark[1]).abs();

    assert!(
        left_contrast > 0.45,
        "in-focus left half must preserve crisp stripe contrast: {left_bright:?} vs {left_dark:?}"
    );
    assert!(
        right_contrast < left_contrast * 0.35,
        "out-of-focus right half must blur stripes strongly: left_contrast={left_contrast:.3}, right_contrast={right_contrast:.3} ({right_bright:?} vs {right_dark:?})"
    );

    // Depth visualizer: in-focus left half should be near-white focal band, far right half cool blue
    lb_recipe.lens_blur.visualize_depth = true;
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &lb_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    let viz_focal = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 24, 64)
        .expect("viz focal");
    let viz_far = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 96, 64)
        .expect("viz far");
    assert!(
        viz_focal[0] > 0.85 && viz_focal[1] > 0.85 && viz_focal[2] > 0.85,
        "focal plane band should render crisp white: {viz_focal:?}"
    );
    assert!(
        viz_far[2] > viz_far[0] + 0.3,
        "far region should render cool blue: {viz_far:?}"
    );

    // Clear depth map cleanly
    gpu.pipeline
        .clear_lens_blur_depth_map(&gpu.device, &gpu.queue);
    assert!(!gpu.pipeline.has_lens_blur_depth_map());
}

#[test]
fn headless_gpu_red_eye_desaturates_red_spot() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };

    // 128x128 synthetic image: neutral mid-gray background with a bright red pupil disc at (0.5, 0.5)
    // and a second control red disc at (0.2, 0.2) outside the red-eye patch.
    let img = make_synthetic_linear_image(128, 128, |x, y| {
        let u = (x as f32 + 0.5) / 128.0;
        let v = (y as f32 + 0.5) / 128.0;
        let d_target = ((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt();
        let d_ctrl = ((u - 0.2).powi(2) + (v - 0.2).powi(2)).sqrt();
        if d_target < 0.04 || d_ctrl < 0.04 {
            [0.65, 0.06, 0.06]
        } else {
            [0.45, 0.45, 0.45]
        }
    });

    gpu.pipeline.load_decoded_image(
        &gpu.device,
        &gpu.queue,
        &img,
        &EditRecipe::default(),
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);

    let target_base = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 64)
        .expect("target red spot baseline");
    let ctrl_base = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 25, 25)
        .expect("control red spot baseline");
    let sclera_base = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 70, 64)
        .expect("neutral surround baseline");

    assert!(
        target_base[0] > target_base[1] + 0.30,
        "baseline target must be strongly red: {target_base:?}"
    );

    let mut re_recipe = EditRecipe::default();
    re_recipe.red_eyes.push(rawr_core::RedEyePatch {
        center: [0.5, 0.5],
        radius: 0.08,
        pupil_darken: 70.0,
    });

    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &re_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);

    let target_fixed = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 64)
        .expect("target red spot fixed");
    let ctrl_after = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 25, 25)
        .expect("control red spot after");
    let sclera_after = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 70, 64)
        .expect("neutral surround inside circle after");

    assert!(
        (target_fixed[0] - target_fixed[1]).abs() < 0.03
            && (target_fixed[1] - target_fixed[2]).abs() < 0.03,
        "red-eye removal must desaturate red pupil to neutral gray: {target_base:?} -> {target_fixed:?}"
    );
    assert!(
        target_fixed[0] < target_base[0] - 0.30 && target_fixed[1] < target_base[1],
        "red-eye removal must darken the pupil: {target_base:?} -> {target_fixed:?}"
    );
    assert!(
        (ctrl_after[0] - ctrl_base[0]).abs() < 0.01 && (ctrl_after[1] - ctrl_base[1]).abs() < 0.01,
        "red spot outside red-eye patch must remain unchanged: {ctrl_base:?} -> {ctrl_after:?}"
    );
    assert!(
        (sclera_after[0] - sclera_base[0]).abs() < 0.01
            && (sclera_after[1] - sclera_base[1]).abs() < 0.01,
        "neutral surround pixels inside patch circle must remain untouched: {sclera_base:?} -> {sclera_after:?}"
    );
}
