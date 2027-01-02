use super::{make_synthetic_linear_image, require_headless_gpu};
use crate::OverlayOptions;
use crate::uniforms::{DevelopUniforms, MaskAdjustGpu};
use rawr_core::EditRecipe;
use rawr_decode::generate_synthetic_bayer_raw;

#[test]
fn headless_gpu_point_color_shifts_target_hue_only() {
    assert_eq!(std::mem::size_of::<DevelopUniforms>(), 1200);
    assert_eq!(std::mem::size_of::<MaskAdjustGpu>(), 128);

    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };

    // Synthetic Bayer chart has Moderate Red at bottom-row col 2 (x=77, y=155)
    // and Purplish Blue at bottom-row col 1 (x=46, y=155).
    let raw = generate_synthetic_bayer_raw(256, 170);
    gpu.pipeline.load_decoded_image(
        &gpu.device,
        &gpu.queue,
        &raw,
        &EditRecipe::default(),
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);

    let red_base = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 77, 155)
        .expect("red swatch baseline");
    let blue_base = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 46, 155)
        .expect("blue swatch baseline");

    // Target Red (OKLCH ~27 deg) and rotate hue strongly toward green/yellow (+65)
    let mut pc_recipe = EditRecipe::default();
    pc_recipe.point_colors.push(rawr_core::PointColorSwatch {
        enabled: true,
        src_hue_deg: 27.0,
        src_sat: 0.70,
        src_luma: 0.55,
        hue_shift: 65.0,
        sat_shift: 10.0,
        luma_shift: 0.0,
        range: 45.0,
        visualize_range: false,
    });

    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &pc_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);

    let red_shifted = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 77, 155)
        .expect("red swatch shifted");
    let blue_after = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 46, 155)
        .expect("blue swatch after");

    assert!(
        red_shifted[1] > red_base[1] + 0.10 && red_shifted[0] < red_base[0] - 0.06,
        "target red swatch should shift strongly toward yellow/green: {red_base:?} -> {red_shifted:?}"
    );
    assert!(
        (blue_after[0] - blue_base[0]).abs() < 0.015
            && (blue_after[1] - blue_base[1]).abs() < 0.015
            && (blue_after[2] - blue_base[2]).abs() < 0.015,
        "unrelated blue swatch must stay untouched: {blue_base:?} -> {blue_after:?}"
    );

    // Verify Point Color range visualizer desaturates non-matching blue while keeping target vivid
    pc_recipe.point_colors[0].visualize_range = true;
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &pc_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);

    let red_viz = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 77, 155)
        .expect("red viz");
    let blue_viz = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 46, 155)
        .expect("blue viz");
    let red_chroma = (red_viz[0] - red_viz[1])
        .abs()
        .max((red_viz[1] - red_viz[2]).abs());
    let blue_chroma = (blue_viz[0] - blue_viz[1])
        .abs()
        .max((blue_viz[1] - blue_viz[2]).abs());
    assert!(
        red_chroma > 0.10 && blue_chroma < 0.02,
        "range visualizer should keep target vivid and desaturate non-matching pixels: red={red_viz:?} blue={blue_viz:?}"
    );
}

#[test]
fn headless_gpu_camera_profiles_monochrome_velvia_and_classic_chrome() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };

    // 4 quadrants: TL=foliage green (in-gamut), TR=blue sky, BL=vivid red, BR=neutral mid-gray
    let img = make_synthetic_linear_image(128, 128, |x, y| match (x < 64, y < 64) {
        (true, true) => [0.14, 0.26, 0.15],
        (false, true) => [0.09, 0.18, 0.42],
        (true, false) => [0.42, 0.14, 0.12],
        (false, false) => [0.18, 0.18, 0.18],
    });

    let base_recipe = EditRecipe::default();
    gpu.pipeline.load_decoded_image(
        &gpu.device,
        &gpu.queue,
        &img,
        &base_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);

    let green_base = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 32, 32)
        .expect("green base");
    let blue_base = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 96, 32)
        .expect("blue base");

    let chroma_span = |px: [f32; 4]| px[0].max(px[1]).max(px[2]) - px[0].min(px[1]).min(px[2]);

    // 1. Adobe Monochrome produces strictly neutral grayscale (R == G == B) on colorful patches
    let mono_recipe = EditRecipe {
        camera_profile: rawr_core::CameraProfileId::AdobeMonochrome,
        ..Default::default()
    };
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &mono_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    let green_mono = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 32, 32)
        .expect("green mono");
    let blue_mono = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 96, 32)
        .expect("blue mono");
    assert!(
        chroma_span(green_mono) < 0.005 && chroma_span(blue_mono) < 0.005,
        "Adobe Monochrome must output neutral grayscale: green={green_mono:?} blue={blue_mono:?}"
    );

    // 2. Fuji Acros B&W outputs neutral grayscale and deepens blue skies more dramatically than Adobe Monochrome
    let acros_recipe = EditRecipe {
        camera_profile: rawr_core::CameraProfileId::FujiAcros,
        ..Default::default()
    };
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &acros_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    let blue_acros = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 96, 32)
        .expect("blue acros");
    assert!(
        chroma_span(blue_acros) < 0.005,
        "Fuji Acros must output neutral grayscale: {blue_acros:?}"
    );
    assert!(
        blue_acros[1] < blue_mono[1] - 0.02,
        "Fuji Acros should darken blue sky more dramatically than Adobe Monochrome: mono={blue_mono:?} acros={blue_acros:?}"
    );

    // 3. Fuji Velvia boosts saturation notably above Adobe Color
    let velvia_recipe = EditRecipe {
        camera_profile: rawr_core::CameraProfileId::FujiVelvia,
        ..Default::default()
    };
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &velvia_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    let green_velvia = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 32, 32)
        .expect("green velvia");
    assert!(
        chroma_span(green_velvia) > chroma_span(green_base) + 0.06,
        "Fuji Velvia should significantly boost foliage chroma: base={green_base:?} velvia={green_velvia:?}"
    );

    // 4. Fuji Classic Chrome mutes foliage saturation below Adobe Color
    let chrome_recipe = EditRecipe {
        camera_profile: rawr_core::CameraProfileId::FujiClassicChrome,
        ..Default::default()
    };
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &chrome_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    let green_chrome = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 32, 32)
        .expect("green chrome");
    assert!(
        chroma_span(green_chrome) < chroma_span(green_base) - 0.05,
        "Fuji Classic Chrome should mute foliage chroma below Adobe Color: base={green_base:?} chrome={green_chrome:?}"
    );
    assert!(
        chroma_span(blue_base) > 0.15,
        "sanity check baseline blue sky had real chroma: {blue_base:?}"
    );
}

#[test]
fn headless_gpu_calibration_shadows_tint_shifts_shadows_only() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };

    // Top half: deep neutral shadows [0.025, 0.025, 0.025]; bottom half: bright neutral highlights [0.75, 0.75, 0.75]
    let img = make_synthetic_linear_image(128, 128, |_x, y| {
        if y < 64 {
            [0.025, 0.025, 0.025]
        } else {
            [0.75, 0.75, 0.75]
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

    // +85 Shadows Tint -> Magenta in shadows (R & B > G), highlights stay neutral
    let mut mag_recipe = EditRecipe::default();
    mag_recipe.calibration.shadows_tint = 85.0;
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &mag_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    let sh_mag = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 32)
        .expect("shadow magenta");
    let hi_mag = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 96)
        .expect("highlight after shadow magenta");

    assert!(
        sh_mag[0] > sh_mag[1] + 0.03 && sh_mag[2] > sh_mag[1] + 0.03,
        "positive shadows_tint should push shadows magenta (R,B > G): {sh_mag:?}"
    );
    assert!(
        (hi_mag[0] - hi_mag[1]).abs() < 0.01 && (hi_mag[1] - hi_mag[2]).abs() < 0.01,
        "highlights must remain neutral when shadows_tint is adjusted: {hi_mag:?}"
    );

    // -85 Shadows Tint -> Green in shadows (G > R & B), highlights stay neutral
    let mut grn_recipe = EditRecipe::default();
    grn_recipe.calibration.shadows_tint = -85.0;
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &grn_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    let sh_grn = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 32)
        .expect("shadow green");
    let hi_grn = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 96)
        .expect("highlight after shadow green");

    assert!(
        sh_grn[1] > sh_grn[0] + 0.03 && sh_grn[1] > sh_grn[2] + 0.03,
        "negative shadows_tint should push shadows green (G > R,B): {sh_grn:?}"
    );
    assert!(
        (hi_grn[0] - hi_grn[1]).abs() < 0.01 && (hi_grn[1] - hi_grn[2]).abs() < 0.01,
        "highlights must remain neutral when negative shadows_tint is adjusted: {hi_grn:?}"
    );
}

#[test]
fn headless_gpu_neutral_black_pixels_never_produce_nan_under_camera_profiles() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };

    // Top half: pure black [0.0, 0.0, 0.0] (OKLab a=0, b=0 -> raw atan2(0,0) would be NaN!).
    // Bottom half: exact neutral gray [0.18, 0.18, 0.18] (also a=0, b=0).
    let img = make_synthetic_linear_image(32, 32, |_x, y| {
        if y < 16 {
            [0.0, 0.0, 0.0]
        } else {
            [0.18, 0.18, 0.18]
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

    for profile in rawr_core::CameraProfileId::ALL {
        let mut recipe = EditRecipe {
            camera_profile: profile,
            vibrance: 45.0,
            saturation: 25.0,
            ..Default::default()
        };
        recipe.hsl.hue[0] = 35.0;
        recipe.hsl.saturation[3] = 40.0;
        recipe.point_colors.push(rawr_core::PointColorSwatch {
            enabled: true,
            src_hue_deg: 27.0,
            src_sat: 0.5,
            src_luma: 0.5,
            range: 0.5,
            hue_shift: 30.0,
            sat_shift: 25.0,
            luma_shift: 10.0,
            visualize_range: false,
        });

        gpu.pipeline
            .update_develop(&gpu.device, &gpu.queue, &recipe, OverlayOptions::default());
        gpu.pipeline.poll_histogram(&gpu.device, true);

        let black_px = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 8, 8)
            .expect("black pixel readback");
        let gray_px = gpu
            .pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, 8, 24)
            .expect("neutral gray pixel readback");

        for (label, px) in [("black", black_px), ("neutral_gray", gray_px)] {
            for (ch, &v) in px.iter().enumerate() {
                assert!(
                    v.is_finite() && v >= 0.0,
                    "profile {profile:?} produced non-finite/negative {label} channel {ch}: {px:?}"
                );
            }
        }
    }
}
