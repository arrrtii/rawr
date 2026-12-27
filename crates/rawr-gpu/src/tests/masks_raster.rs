use super::{make_synthetic_linear_image, require_headless_gpu};
use crate::masks_pack::{fast_alpha_fingerprint, resample_alpha_r8_to_mask_dim};
use crate::{OverlayOptions, RASTER_MASK_DIM};
use rawr_core::{EditRecipe, LocalAdjustments, LocalMask, MaskCombineOp, PhotoMetadata, SubMask};
use rawr_decode::{DecodedImage, DecodedPixels, generate_synthetic_bayer_raw};

#[test]
fn headless_gpu_raster_ai_mask_brightens_masked_region() {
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

    // Top half pixel (y=34, u=0.5, v=0.2) and bottom half pixel (y=136, u=0.5, v=0.8)
    let top_base = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 34)
        .expect("top baseline");
    let bot_base = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 136)
        .expect("bottom baseline");

    // Build a 128x128 raster AI mask (top half = 255, bottom half = 0) to also test resampling
    let mw = 128u32;
    let mh = 128u32;
    let mut alpha_r8 = vec![0u8; (mw * mh) as usize];
    for y in 0..(mh / 2) {
        for x in 0..mw {
            alpha_r8[(y * mw + x) as usize] = 255;
        }
    }

    let mut masked_recipe = EditRecipe::default();
    masked_recipe.masks.push(LocalMask {
        id: "ai_sky_1".to_owned(),
        name: "AI Sky".to_owned(),
        enabled: true,
        inverted: false,
        opacity: 1.0,
        sub_masks: vec![SubMask::Raster {
            label: "Sky".to_owned(),
            width: mw,
            height: mh,
            alpha_r8,
            op: MaskCombineOp::Add,
            source: None,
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
        gpu.pipeline.has_full_ai_masks_texture(),
        "uploading a raster AI mask must lazily allocate full 1024x1024x16 ai_masks_tex"
    );

    let top_masked = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 34)
        .expect("top masked");
    let bot_masked = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 136)
        .expect("bottom masked");

    assert!(
        top_masked[1] > top_base[1] + 0.12,
        "top half inside +2.0 EV raster AI mask should brighten significantly: {top_base:?} -> {top_masked:?}"
    );
    assert!(
        (bot_masked[1] - bot_base[1]).abs() < 0.01,
        "bottom half outside raster AI mask must stay unchanged: {bot_base:?} -> {bot_masked:?}"
    );
}

#[test]
fn headless_gpu_raster_mask_localized_edit_invalidates_cache_and_feather_expand_skips_reupload() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };

    // Uniform 18% linear Rec.2020 mid-gray 256x256 image so single-texel mask changes at
    // the center produce an unambiguous brightness change.
    let w = 256u32;
    let h = 256u32;
    let gray_f16 = half::f16::from_f32(0.18).to_bits();
    let one_f16 = half::f16::from_f32(1.0).to_bits();
    let mut rgba_f16 = Vec::with_capacity((w * h * 4) as usize);
    for _ in 0..(w * h) {
        rgba_f16.extend_from_slice(&[gray_f16, gray_f16, gray_f16, one_f16]);
    }
    let img = DecodedImage {
        width: w,
        height: h,
        pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
        metadata: PhotoMetadata::default(),
    };

    let dim = RASTER_MASK_DIM as usize;
    let alpha_r8 = vec![0u8; dim * dim];
    let mut recipe = EditRecipe::default();
    recipe.masks.push(LocalMask {
        id: "ai_edit_test".to_owned(),
        name: "Localized Edit".to_owned(),
        enabled: true,
        inverted: false,
        opacity: 1.0,
        raster_feather: 0.0,
        raster_expand: 0.0,
        sub_masks: vec![SubMask::Raster {
            label: "Edit".to_owned(),
            width: RASTER_MASK_DIM,
            height: RASTER_MASK_DIM,
            alpha_r8,
            op: MaskCombineOp::Add,
            source: None,
        }],
        adjustments: LocalAdjustments {
            exposure: 3.0,
            ..Default::default()
        },
        ..Default::default()
    });

    gpu.pipeline.load_decoded_image(
        &gpu.device,
        &gpu.queue,
        &img,
        &recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    assert_eq!(
        gpu.pipeline.raster_mask_upload_count(),
        1,
        "initial raster mask should upload exactly once"
    );
    let center_before = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 128)
        .expect("center before edit");

    // Changing feather/expand is evaluated purely on the GPU and must NOT trigger re-upload.
    recipe.masks[0].raster_feather = 0.5;
    recipe.masks[0].raster_expand = 0.35;
    gpu.pipeline
        .update_develop(&gpu.device, &gpu.queue, &recipe, OverlayOptions::default());
    gpu.pipeline.poll_histogram(&gpu.device, true);
    assert_eq!(
        gpu.pipeline.raster_mask_upload_count(),
        1,
        "changing raster_feather/raster_expand must not trigger redundant GPU re-upload"
    );

    // Reset feather/expand and mutate a single localized pixel in the middle of the 1024x1024
    // mask IN-PLACE (keeping alpha_ptr and alpha_len identical). Pixel (128, 128) on a 256x256
    // image maps to uv=(128.5/256, 128.5/256) => bilinear center (513.5, 513.5) in 1024x1024.
    recipe.masks[0].raster_feather = 0.0;
    recipe.masks[0].raster_expand = 0.0;
    let target_idx = 513 * dim + 513;
    if let SubMask::Raster { alpha_r8, .. } = &mut recipe.masks[0].sub_masks[0] {
        let ptr_before = alpha_r8.as_ptr();
        let hash_before = fast_alpha_fingerprint(alpha_r8);
        alpha_r8[target_idx] = 255;
        assert_eq!(alpha_r8.as_ptr(), ptr_before, "edit must happen in-place");
        assert_ne!(
            fast_alpha_fingerprint(alpha_r8),
            hash_before,
            "full-slice fingerprint must detect single-pixel edit in middle of 1024x1024 mask"
        );
    } else {
        panic!("expected SubMask::Raster");
    }

    gpu.pipeline
        .update_develop(&gpu.device, &gpu.queue, &recipe, OverlayOptions::default());
    gpu.pipeline.poll_histogram(&gpu.device, true);
    assert_eq!(
        gpu.pipeline.raster_mask_upload_count(),
        2,
        "localized in-place pixel edit must invalidate upload cache and re-upload"
    );

    let center_after = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 128)
        .expect("center after edit");
    assert!(
        center_after[1] > center_before[1] + 0.05,
        "single localized mask pixel edit must brighten center pixel on GPU: {center_before:?} -> {center_after:?}"
    );
}

#[test]
fn headless_gpu_raster_mask_refine_expand_contract_and_feather() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };

    // Uniform neutral gray 256x256 image for clean edge distance measurement
    let img = make_synthetic_linear_image(256, 256, |_x, _y| [0.18, 0.18, 0.18]);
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
        .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 220)
        .expect("baseline");

    // Sharp binary raster mask: top half (y < 128) = 255, bottom half (y >= 128) = 0
    let mut alpha_r8 = vec![0u8; 256 * 256];
    for y in 0..128usize {
        for x in 0..256usize {
            alpha_r8[y * 256 + x] = 255;
        }
    }

    let make_recipe = |expand: f32, feather: f32| EditRecipe {
        masks: vec![LocalMask {
            id: "ai_refine".to_owned(),
            name: "AI Refine".to_owned(),
            sub_masks: vec![SubMask::Raster {
                label: "Subject".to_owned(),
                width: 256,
                height: 256,
                alpha_r8: alpha_r8.clone(),
                op: MaskCombineOp::Add,
                source: None,
            }],
            raster_expand: expand,
            raster_feather: feather,
            adjustments: LocalAdjustments {
                exposure: 2.0,
                ..Default::default()
            },
            ..Default::default()
        }],
        ..Default::default()
    };

    // Sample points relative to sharp edge at y=128:
    // y=125 (3px inside), y=131 (3px outside), y=220 (far outside)
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &make_recipe(0.0, 0.0),
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    let sharp_in = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 125)
        .expect("sharp inside");
    let sharp_out = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 131)
        .expect("sharp outside");
    assert!(
        sharp_in[1] > base[1] + 0.18 && (sharp_out[1] - base[1]).abs() < 0.015,
        "unrefined sharp edge should brighten y=125 and leave y=131 untouched: in={sharp_in:?} out={sharp_out:?} base={base:?}"
    );

    // 1. Positive raster_expand (+0.9) grows mask outward to cover y=131 while far y=220 stays baseline
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &make_recipe(0.9, 0.0),
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    let exp_out = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 131)
        .expect("expanded outside");
    let exp_far = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 220)
        .expect("expanded far");
    assert!(
        exp_out[1] > base[1] + 0.15,
        "positive raster_expand should grow mask past y=128 to brighten y=131: base={base:?} exp_out={exp_out:?}"
    );
    assert!(
        (exp_far[1] - base[1]).abs() < 0.015,
        "positive raster_expand must not bleed into far background: base={base:?} exp_far={exp_far:?}"
    );

    // 2. Negative raster_expand (-0.9) contracts mask inward so y=125 returns to baseline
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &make_recipe(-0.9, 0.0),
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    let con_in = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 125)
        .expect("contracted inside");
    let con_deep = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 40)
        .expect("contracted deep inside");
    assert!(
        (con_in[1] - base[1]).abs() < 0.015,
        "negative raster_expand should contract mask past y=125: base={base:?} con_in={con_in:?}"
    );
    assert!(
        con_deep[1] > base[1] + 0.18,
        "negative raster_expand should keep deep interior brightened: base={base:?} con_deep={con_deep:?}"
    );

    // 3. raster_feather (0.9) produces smooth intermediate falloff across the edge
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &make_recipe(0.0, 0.9),
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    let feath_in = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 125)
        .expect("feathered inside");
    let feath_out = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 131)
        .expect("feathered outside");
    let feath_far = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 128, 220)
        .expect("feathered far");
    assert!(
        feath_out[1] > base[1] + 0.03 && feath_out[1] < sharp_in[1] - 0.03,
        "raster_feather should produce smooth partial coverage at y=131: base={base:?} feath_out={feath_out:?} sharp_in={sharp_in:?}"
    );
    assert!(
        feath_in[1] > feath_out[1] && feath_in[1] < sharp_in[1] - 0.02,
        "raster_feather should soften y=125 smoothly below full sharp value: feath_in={feath_in:?} feath_out={feath_out:?} sharp_in={sharp_in:?}"
    );
    assert!(
        (feath_far[1] - base[1]).abs() < 0.015,
        "raster_feather must keep far background untouched: base={base:?} feath_far={feath_far:?}"
    );
}

#[test]
fn raster_mask_resampling_fast_path_and_bilinear_smoothness() {
    let dim = RASTER_MASK_DIM as usize;
    assert_eq!(dim, 1024);

    // 1. Exact 1024x1024 mask hits zero-copy Cow::Borrowed fast path
    let exact: Vec<u8> = (0..(dim * dim)).map(|i| (i & 0xFF) as u8).collect();
    let fast = resample_alpha_r8_to_mask_dim(RASTER_MASK_DIM, RASTER_MASK_DIM, &exact);
    assert!(
        matches!(fast, std::borrow::Cow::Borrowed(_)),
        "exact 1024x1024 raster mask must use zero-copy fast path"
    );
    assert_eq!(fast.as_ref(), exact.as_slice());

    // 2. Legacy 256x256 step mask upsamples smoothly via bilinear filtering (no stair-step jump)
    let mut legacy = vec![0u8; 256 * 256];
    for y in 0..128usize {
        for x in 0..256usize {
            legacy[y * 256 + x] = 255;
        }
    }
    let up_legacy = resample_alpha_r8_to_mask_dim(256, 256, &legacy);
    assert_eq!(up_legacy.len(), dim * dim);
    assert_eq!(up_legacy[100 * dim + 512], 255);
    assert_eq!(up_legacy[900 * dim + 512], 0);
    let seam_vals: Vec<u8> = (508..516).map(|y| up_legacy[y * dim + 512]).collect();
    assert!(
        seam_vals.iter().any(|&v| v > 0 && v < 255),
        "bilinear upsampling of legacy 256x256 mask should produce smooth seam values: {seam_vals:?}"
    );

    // 3. Non-square aspect-preserving 1024x683 mask resamples cleanly to 1024x1024
    let (nw, nh) = (1024usize, 683usize);
    let mut nonsquare = vec![0u8; nw * nh];
    for y in 0..nh {
        for x in 0..(nw / 2) {
            nonsquare[y * nw + x] = 255;
        }
    }
    let up_ns = resample_alpha_r8_to_mask_dim(nw as u32, nh as u32, &nonsquare);
    assert_eq!(up_ns.len(), dim * dim);
    assert_eq!(up_ns[512 * dim + 100], 255);
    assert_eq!(up_ns[512 * dim + 900], 0);
}

#[test]
fn headless_gpu_local_skin_smooth_and_texture_reduce_blemish_while_preserving_uniform_skin() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };

    // 128x128 synthetic portrait skin patch:
    // - Left half: clean uniform warm skin [0.36, 0.24, 0.18]
    // - Right half: same warm skin with a 3px-radius red/darker blemish at (96, 64)
    //   and a sharp dark eyebrow bar at y = 20..26.
    let img = make_synthetic_linear_image(128, 128, |x, y| {
        let dx = x as f32 - 96.0;
        let dy = y as f32 - 64.0;
        let in_blemish = dx * dx + dy * dy <= 9.0;
        let in_brow = (80..=112).contains(&x) && (20..=26).contains(&y);
        if in_brow {
            [0.03, 0.025, 0.02]
        } else if in_blemish {
            [0.34, 0.14, 0.12]
        } else {
            [0.36, 0.24, 0.18]
        }
    });
    gpu.pipeline.load_decoded_image(
        &gpu.device,
        &gpu.queue,
        &img,
        &EditRecipe::default(),
        OverlayOptions::default(),
    );

    let full_mask = vec![255u8; 64 * 64];
    let base_recipe = EditRecipe::default();
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &base_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    let base_clean = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 32, 64)
        .expect("base clean skin");
    let base_blemish = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 96, 64)
        .expect("base blemish");
    let base_brow = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 96, 23)
        .expect("base brow");

    let smooth_recipe = EditRecipe {
        masks: vec![LocalMask {
            id: "mask_skin".to_owned(),
            name: "Auto: Smooth Skin".to_owned(),
            enabled: true,
            opacity: 1.0,
            sub_masks: vec![SubMask::Raster {
                label: "Face Skin".to_owned(),
                width: 64,
                height: 64,
                alpha_r8: full_mask,
                op: MaskCombineOp::Add,
                source: None,
            }],
            adjustments: LocalAdjustments {
                texture: -35.0,
                skin_smooth: 75.0,
                ..Default::default()
            },
            ..Default::default()
        }],
        ..Default::default()
    };
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &smooth_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    let smooth_clean = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 32, 64)
        .expect("smooth clean skin");
    let smooth_blemish = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 96, 64)
        .expect("smooth blemish");
    let smooth_brow = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 96, 23)
        .expect("smooth brow");

    let diff_rgb = |a: [f32; 4], b: [f32; 4]| -> f32 {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    };

    // 1. Clean uniform skin stays virtually unchanged (no color cast or exposure drift).
    let clean_drift = diff_rgb(base_clean, smooth_clean);
    assert!(
        clean_drift < 0.015,
        "uniform skin should not drift under skin smoothing: base={base_clean:?} smooth={smooth_clean:?}"
    );

    // 2. Red/dark blemish moves significantly closer to surrounding healthy skin.
    let base_blemish_err = diff_rgb(base_blemish, base_clean);
    let smooth_blemish_err = diff_rgb(smooth_blemish, smooth_clean);
    assert!(
        smooth_blemish_err < base_blemish_err * 0.78,
        "skin smoothing should visibly attenuate blemish contrast & redness: before={base_blemish_err:.4} after={smooth_blemish_err:.4}"
    );

    // 3. Sharp high-contrast eyebrow remains dark and crisp (bilateral edge stopping).
    assert!(
        smooth_brow[1] < base_brow[1] + 0.08,
        "sharp dark eyebrow edge must remain crisp: base={base_brow:?} smooth={smooth_brow:?}"
    );

    // 4. Local Whites, Blacks, and Dehaze work cleanly via adj4 on the GPU.
    let tone_recipe = EditRecipe {
        masks: vec![LocalMask {
            id: "mask_tone".to_owned(),
            name: "Local Tone".to_owned(),
            enabled: true,
            opacity: 1.0,
            sub_masks: vec![SubMask::Raster {
                label: "Full".to_owned(),
                width: 64,
                height: 64,
                alpha_r8: vec![255u8; 64 * 64],
                op: MaskCombineOp::Add,
                source: None,
            }],
            adjustments: LocalAdjustments {
                whites: 40.0,
                blacks: -45.0,
                dehaze: 35.0,
                ..Default::default()
            },
            ..Default::default()
        }],
        ..Default::default()
    };
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &tone_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    let tone_brow = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 96, 23)
        .expect("local blacks/dehaze brow");
    assert!(
        tone_brow[1] < base_brow[1],
        "negative local blacks + positive dehaze should deepen dark pixels: base={base_brow:?} after={tone_brow:?}"
    );
}
