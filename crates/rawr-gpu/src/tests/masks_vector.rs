use super::{make_synthetic_linear_image, require_headless_gpu};
use crate::OverlayOptions;
use rawr_core::{EditRecipe, LocalAdjustments, LocalMask, MaskCombineOp, SubMask};
use rawr_decode::generate_synthetic_bayer_raw;

#[test]
fn headless_gpu_local_mask_linear_gradient() {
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

    // Left side (x=26 -> u~0.10, y=100 -> neutral EV ramp) and right side (x=204 -> u~0.80, y=100)
    let left_base = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 26, 100)
        .expect("left baseline");
    let right_base = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 204, 100)
        .expect("right baseline");

    // Linear Gradient mask from x=0.0 to x=0.5 with +2.0 EV local exposure
    let mut masked_recipe = EditRecipe::default();
    masked_recipe.masks.push(LocalMask {
        id: "grad_1".to_owned(),
        name: "Left Brighten".to_owned(),
        enabled: true,
        inverted: false,
        opacity: 1.0,
        sub_masks: vec![SubMask::LinearGradient {
            start: [0.0, 0.5],
            end: [0.5, 0.5],
            op: MaskCombineOp::Add,
        }],
        adjustments: LocalAdjustments {
            exposure: 2.0,
            ..Default::default()
        },
        ..Default::default()
    });

    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &masked_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    assert!(
        !gpu.pipeline.has_full_ai_masks_texture(),
        "vector gradient mask must not allocate full 1024x1024x16 ai_masks_tex"
    );

    let left_masked = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 26, 100)
        .expect("left masked");
    let right_masked = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 204, 100)
        .expect("right masked");

    assert!(
        left_masked[1] > left_base[1] + 0.12,
        "left side inside +2 EV gradient should brighten significantly: {left_base:?} -> {left_masked:?}"
    );
    assert!(
        (right_masked[1] - right_base[1]).abs() < 0.01,
        "right side outside gradient must stay near baseline: {right_base:?} -> {right_masked:?}"
    );
}

#[test]
fn headless_gpu_local_mask_adj3_and_hdr_headroom() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };

    // Top half: specular HDR highlight [3.5, 3.5, 3.5]; bottom half: red midtone [0.35, 0.08, 0.08]
    let img = make_synthetic_linear_image(128, 128, |_x, y| {
        if y < 64 {
            [3.5, 3.5, 3.5]
        } else {
            [0.35, 0.08, 0.08]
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

    let hi_sdr = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 32)
        .expect("sdr specular");
    let mid_base = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 118)
        .expect("midtone base");
    assert!(
        hi_sdr[0] <= 1.001,
        "SDR specular must stay <= 1.0: {hi_sdr:?}"
    );

    // Enable HDR edit headroom + local mask on bottom half with curve_midtone & hue_shift
    let mut recipe = EditRecipe {
        hdr_edit: true,
        ..Default::default()
    };
    recipe.masks.push(LocalMask {
        id: "local_adj3".to_owned(),
        name: "Bottom Curve+Hue".to_owned(),
        enabled: true,
        inverted: false,
        opacity: 1.0,
        sub_masks: vec![SubMask::LinearGradient {
            start: [0.5, 0.95],
            end: [0.5, 0.50],
            op: MaskCombineOp::Add,
        }],
        adjustments: LocalAdjustments {
            curve_midtone: 40.0,
            hue_shift: 50.0,
            sharpen: 25.0,
            denoise: 10.0,
            ..Default::default()
        },
        ..Default::default()
    });

    gpu.pipeline
        .update_develop(&gpu.device, &gpu.queue, &recipe, OverlayOptions::default());
    gpu.pipeline.poll_histogram(&gpu.device, true);

    let hi_hdr = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 32)
        .expect("hdr specular");
    let mid_masked = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 118)
        .expect("masked midtone");

    assert!(
        hi_hdr[0] > 1.10 && hi_hdr[0] > hi_sdr[0] + 0.15 && hi_hdr[1] > 1.10,
        "HDR edit mode should lift specular highlight above 1.0: sdr={hi_sdr:?} -> hdr={hi_hdr:?}"
    );
    assert!(
        mid_masked[1] > mid_base[1] + 0.12 && mid_masked[0] < mid_base[0] - 0.10,
        "local mask curve_midtone + hue_shift should lift & shift red toward green/yellow: {mid_base:?} -> {mid_masked:?}"
    );
}

#[test]
fn headless_gpu_brush_auto_mask_snaps_to_object_boundary() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };

    // Crisp vertical edge at x = 64: left = dark blue subject, right = bright warm background
    let img = make_synthetic_linear_image(128, 128, |x, _y| {
        if x < 64 {
            [0.04, 0.10, 0.35]
        } else {
            [0.52, 0.42, 0.22]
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

    // Sample points: x=54 (left side, same region as dab center u=0.42 -> x=54) and x=72 (right side, inside dab radius!)
    let left_base = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 54, 64)
        .expect("left base");
    let right_base = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 72, 64)
        .expect("right base");

    let make_brush_recipe = |auto_mask: bool| {
        let mut r = EditRecipe::default();
        r.masks.push(LocalMask {
            id: "brush_1".to_owned(),
            name: "Auto-Mask Brush".to_owned(),
            enabled: true,
            inverted: false,
            opacity: 1.0,
            sub_masks: vec![SubMask::Brush {
                dabs: vec![rawr_core::BrushDab {
                    pos: [0.42, 0.50],
                    radius: 0.25,
                    feather: 0.25,
                    flow: 1.0,
                }],
                auto_mask,
                op: MaskCombineOp::Add,
            }],
            adjustments: LocalAdjustments {
                exposure: 2.0,
                ..Default::default()
            },
            ..Default::default()
        });
        r
    };

    // 1. With auto_mask = false, dab crosses the edge and brightens BOTH left and right sides
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &make_brush_recipe(false),
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    let left_unmasked = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 54, 64)
        .expect("left unmasked");
    let right_unmasked = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 72, 64)
        .expect("right unmasked");
    assert!(
        left_unmasked[2] > left_base[2] + 0.15 && right_unmasked[0] > right_base[0] + 0.12,
        "without auto_mask, brush dab must brighten both sides across edge: left {left_base:?}->{left_unmasked:?}, right {right_base:?}->{right_unmasked:?}"
    );

    // 2. With auto_mask = true, dab brightens matching left side strongly while snapping at the edge (right side untouched)
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &make_brush_recipe(true),
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    let left_automask = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 54, 64)
        .expect("left automask");
    let right_automask = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 72, 64)
        .expect("right automask");
    assert!(
        left_automask[2] > left_base[2] + 0.15,
        "with auto_mask, matching dab region must still brighten strongly: {left_base:?} -> {left_automask:?}"
    );
    assert!(
        (right_automask[0] - right_base[0]).abs() < 0.025
            && (right_automask[1] - right_base[1]).abs() < 0.025,
        "with auto_mask, contrasting side across object edge must be protected from bleed: base={right_base:?} automask={right_automask:?}"
    );
}

#[test]
fn headless_gpu_submask_invert_flips_linear_and_raster_coverage() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };

    // Uniform neutral gray 128x128 image
    let img = make_synthetic_linear_image(128, 128, |_x, _y| [0.18, 0.18, 0.18]);
    gpu.pipeline.load_decoded_image(
        &gpu.device,
        &gpu.queue,
        &img,
        &EditRecipe::default(),
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);

    let base = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 16, 64)
        .expect("baseline");

    // 1. LinearGradient covering left side (full effect x<=0.2, zero effect x>=0.6),
    // with submask 0 inverted -> far-left stays baseline, right side brightens!
    let mut lin_mask = LocalMask {
        id: "sub_inv_lin".to_owned(),
        name: "Inverted Linear SubMask".to_owned(),
        sub_masks: vec![SubMask::LinearGradient {
            start: [0.2, 0.5],
            end: [0.6, 0.5],
            op: MaskCombineOp::Add,
        }],
        adjustments: LocalAdjustments {
            exposure: 2.0,
            ..Default::default()
        },
        ..Default::default()
    };
    lin_mask.set_submask_inverted(0, true);
    let lin_recipe = EditRecipe {
        masks: vec![lin_mask],
        ..Default::default()
    };

    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &lin_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);

    let left_lin = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 8, 64)
        .expect("left inverted linear");
    let right_lin = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 112, 64)
        .expect("right inverted linear");

    assert!(
        (left_lin[1] - base[1]).abs() < 0.02,
        "inverted left linear gradient should leave far-left near baseline: base={base:?} left={left_lin:?}"
    );
    assert!(
        right_lin[1] > base[1] + 0.18,
        "inverted left linear gradient should brighten right half strongly: base={base:?} right={right_lin:?}"
    );

    // 2. Raster AI mask covering top half (y < 64), with submask 0 inverted -> bottom half brightens!
    let mut alpha_r8 = vec![0u8; 128 * 128];
    for y in 0..64usize {
        for x in 0..128usize {
            alpha_r8[y * 128 + x] = 255;
        }
    }
    let mut raster_mask = LocalMask {
        id: "sub_inv_raster".to_owned(),
        name: "Inverted Raster SubMask".to_owned(),
        sub_masks: vec![SubMask::Raster {
            subject_edges: None,
            depth_selection: None,
            label: "Sky".to_owned(),
            width: 128,
            height: 128,
            alpha_r8,
            op: MaskCombineOp::Add,
            source: None,
        }],
        adjustments: LocalAdjustments {
            exposure: 2.0,
            ..Default::default()
        },
        ..Default::default()
    };
    raster_mask.set_submask_inverted(0, true);
    let raster_recipe = EditRecipe {
        masks: vec![raster_mask],
        ..Default::default()
    };

    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &raster_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);

    let top_ras = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 24)
        .expect("top inverted raster");
    let bot_ras = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 104)
        .expect("bottom inverted raster");

    assert!(
        (top_ras[1] - base[1]).abs() < 0.015,
        "inverted top raster mask must keep top half at baseline: base={base:?} top={top_ras:?}"
    );
    assert!(
        bot_ras[1] > base[1] + 0.18,
        "inverted top raster mask must brighten bottom half strongly: base={base:?} bot={bot_ras:?}"
    );
}
