use super::{make_synthetic_linear_image, require_headless_gpu};
use crate::uniforms::{
    DemosaicUniforms, DevelopUniforms, DownsampleUniforms, HistUniforms, MaskAdjustGpu,
    OpticsDenoiseUniforms, PyramidUniforms, SpotGpu, SubMaskGpu, ViewportUniforms,
};
use crate::{GpuError, OverlayOptions, RawrGpuPipeline};
use rawr_color::{Lut3D, Mat3};
use rawr_core::{CfaPattern, EditRecipe, PhotoMetadata, SpotPatch};
use rawr_decode::{DecodedImage, DecodedPixels, generate_synthetic_bayer_raw};
use std::path::Path;

#[test]
fn headless_gpu_render_decoded_clears_stale_dcp_and_lut_between_photos() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };

    let raw = generate_synthetic_bayer_raw(128, 96);
    let neutral = EditRecipe::default();

    // 1. Clean baseline render with neither DCP nor LUT.
    let (bw, bh, base_px) = gpu
        .pipeline
        .render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, &raw, &neutral)
        .expect("baseline render");
    assert_eq!((bw, bh), (128, 96));

    // 2. Write a strongly red-tinted temporary 2x2x2 .cube LUT to disk for photo #1
    //    and also install a stale DCP override matrix beforehand.
    let lut_path =
        std::env::temp_dir().join(format!("rawr_test_lut_leak_{}.cube", std::process::id()));
    let cube_src = "\
TITLE \"Test Warm Shift\"
LUT_3D_SIZE 2
0.20 0.00 0.00
1.00 0.10 0.05
0.20 0.65 0.00
1.00 0.70 0.05
0.20 0.00 0.50
1.00 0.10 0.55
0.20 0.65 0.50
1.00 0.70 0.55
";
    std::fs::write(&lut_path, cube_src).expect("write temp .cube LUT");

    let mut photo1_recipe = EditRecipe {
        lut_path: Some(lut_path.to_string_lossy().into_owned()),
        lut_strength: 100.0,
        ..Default::default()
    };
    let dcp_tint = Mat3([[1.6, 0.0, 0.0], [0.0, 0.7, 0.0], [0.0, 0.0, 0.6]]);
    gpu.pipeline
        .set_dcp_matrix(&gpu.device, &gpu.queue, Some(dcp_tint));

    let (_, _, photo1_px) = gpu
        .pipeline
        .render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, &raw, &photo1_recipe)
        .expect("photo #1 render with LUT");
    let _ = std::fs::remove_file(&lut_path);

    assert_ne!(
        photo1_px, base_px,
        "photo #1 with .cube LUT must visibly differ from baseline"
    );
    assert!(
        gpu.pipeline.dcp_matrix().is_none(),
        "photo #1 had dcp_path=None, so stale DCP matrix must already be cleared"
    );

    // Re-inject both a stale DCP and a stale custom LUT directly, then render photo #2
    // with a clean recipe (dcp_path=None, lut_path=None).
    let warm_lut = Lut3D::parse_cube(cube_src).expect("parse temp LUT");
    gpu.pipeline
        .set_dcp_matrix(&gpu.device, &gpu.queue, Some(dcp_tint));
    gpu.pipeline
        .set_cube_lut(&gpu.device, &gpu.queue, Some(&warm_lut));
    photo1_recipe.lut_path = None;
    photo1_recipe.lut_strength = 100.0;

    let (_, _, photo2_px) = gpu
        .pipeline
        .render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, &raw, &neutral)
        .expect("photo #2 clean render");

    assert!(
        gpu.pipeline.dcp_matrix().is_none(),
        "DCP matrix must be cleared when photo #2 has no dcp_path"
    );
    assert!(
        !gpu.pipeline.has_custom_lut3d,
        "custom 3D LUT must be cleared when photo #2 has no lut_path"
    );
    assert_eq!(
        photo2_px, base_px,
        "photo #2 must match clean baseline bit-for-bit with zero stale DCP/LUT leak"
    );
}

#[test]
fn headless_gpu_optics_denoise_workgroup_tile_preserves_healed_spots() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };

    // Uniform neutral gray 64x64 linear image with two bright red blemishes:
    // blemish #1 at center (32, 32) and blemish #2 at (48, 48) (healed by spot #39
    // to simultaneously prove >32 dynamic spots buffer resizing).
    let img = make_synthetic_linear_image(64, 64, |x, y| {
        let d1 = (x as i32 - 32).abs().max((y as i32 - 32).abs());
        let d2 = (x as i32 - 48).abs().max((y as i32 - 48).abs());
        if d1 <= 2 || d2 <= 1 {
            [4.0, 0.0, 0.0]
        } else {
            [0.25, 0.25, 0.25]
        }
    });

    let mut recipe = EditRecipe::default();
    recipe.detail.denoise_luma = 85.0;
    recipe.detail.denoise_chroma = 85.0;
    // Spot #0 heals the center blemish (32, 32) -> uv (0.5, 0.5) from clean gray (0.15, 0.15)
    recipe.spots.push(SpotPatch {
        id: "heal_center".to_owned(),
        target: [0.5, 0.5],
        source: [0.15, 0.15],
        radius: 0.10,
        feather: 0.15,
        opacity: 1.0,
        is_heal: false,
    });
    // Add 38 harmless off-center spots so spot #39 exceeds the initial 32-spot capacity
    for i in 1..39 {
        recipe.spots.push(SpotPatch {
            id: format!("pad_{i}"),
            target: [0.10, 0.10],
            source: [0.15, 0.15],
            radius: 0.01,
            feather: 0.2,
            opacity: 1.0,
            is_heal: false,
        });
    }
    // Spot #39 heals blemish #2 at (48, 48) -> uv (48.5/64, 48.5/64)
    recipe.spots.push(SpotPatch {
        id: "heal_over_32".to_owned(),
        target: [48.5 / 64.0, 48.5 / 64.0],
        source: [0.15, 0.15],
        radius: 0.08,
        feather: 0.15,
        opacity: 1.0,
        is_heal: false,
    });

    gpu.pipeline.load_decoded_image(
        &gpu.device,
        &gpu.queue,
        &img,
        &recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);

    let clean_px = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 10, 10)
        .expect("clean gray pixel");
    let healed_center = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 32, 32)
        .expect("healed center pixel");
    let healed_39 = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 48, 48)
        .expect("healed spot #39 pixel");

    // With the 20x20 workgroup tile caching post-spot pixels, bilateral denoise must NOT
    // bleed the un-healed red blemish back into the healed center!
    assert!(
        (healed_center[0] - healed_center[1]).abs() < 0.02
            && (healed_center[0] - clean_px[0]).abs() < 0.02,
        "bilateral denoise must not bleed un-healed blemish into healed center: center={healed_center:?} clean={clean_px:?}"
    );
    assert!(
        (healed_39[0] - healed_39[1]).abs() < 0.02 && (healed_39[0] - clean_px[0]).abs() < 0.02,
        "spot #39 (>32) must dynamically resize spots buffer and heal cleanly: spot39={healed_39:?} clean={clean_px:?}"
    );
}

#[test]
fn wgsl_workgroup_barriers_are_top_level_for_dx12_warp_safety() {
    // Windows DX12 WARP (Microsoft Basic Render Driver, used by headless CI) crashes with
    // STATUS_ACCESS_VIOLATION in d3d10warp.dll when workgroupBarrier()/storageBarrier() is
    // emitted inside a conditional or loop block. Dynamically scan EVERY shader in `shaders/`
    // (plus all embedded shader constants) character-by-character so same-line conditionals
    // like `if (x) { workgroupBarrier(); }` are also caught.
    let shaders_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .join("shaders");

    let mut shaders: Vec<(String, String)> = Vec::new();
    for entry in std::fs::read_dir(&shaders_dir).expect("read workspace shaders directory") {
        let path = entry.expect("read shader entry").path();
        if path.extension().and_then(|e| e.to_str()) == Some("wgsl") {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .expect("valid shader filename")
                .to_owned();
            let src = std::fs::read_to_string(&path).expect("read WGSL shader");
            shaders.push((name, src));
        }
    }
    shaders.sort_by(|a, b| a.0.cmp(&b.0));
    assert!(
        shaders.len() >= 8,
        "expected all workspace WGSL shaders (including compose.wgsl & downsample.wgsl), found {}",
        shaders.len()
    );
    for required in ["compose.wgsl", "downsample.wgsl", "develop.wgsl"] {
        assert!(
            shaders.iter().any(|(n, _)| n == required),
            "missing expected shader {required} in shaders/"
        );
    }

    for (name, src) in &shaders {
        assert_wgsl_barriers_top_level(name, src);
    }
}

fn assert_wgsl_barriers_top_level(name: &str, src: &str) {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut brace_depth: i32 = 0;
    let mut in_block_comment = false;

    while i < len {
        let b = bytes[i];
        if b == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        if in_block_comment {
            if b == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                in_block_comment = false;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            in_block_comment = true;
            i += 2;
            continue;
        }
        if b == b'{' {
            brace_depth += 1;
            i += 1;
            continue;
        }
        if b == b'}' {
            brace_depth -= 1;
            i += 1;
            continue;
        }

        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &src[start..i];
            if matches!(ident, "workgroupBarrier" | "storageBarrier") {
                let mut j = i;
                while j < len && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < len && bytes[j] == b'(' {
                    assert_eq!(
                        brace_depth, 1,
                        "{name}:{line} places {ident}() at brace depth {brace_depth}; \
                         keep barriers in unconditional top-level control flow for DX12 WARP compatibility",
                    );
                }
            }
            continue;
        }

        i += 1;
    }
}

#[test]
fn forced_fallback_adapter_initializes_without_silent_skip() {
    let _ = require_headless_gpu();
}

#[test]
fn gpu_uniform_and_storage_struct_layouts_match_wgsl_alignment() {
    use std::mem::{align_of, offset_of, size_of};

    // DemosaicUniforms (256 bytes, 16-byte aligned uniform)
    assert_eq!(size_of::<DemosaicUniforms>(), 256);
    assert_eq!(size_of::<DemosaicUniforms>() % 16, 0);
    assert!(align_of::<DemosaicUniforms>() >= 4);
    assert_eq!(offset_of!(DemosaicUniforms, width), 0);
    assert_eq!(offset_of!(DemosaicUniforms, height), 4);
    assert_eq!(offset_of!(DemosaicUniforms, mode), 8);
    assert_eq!(offset_of!(DemosaicUniforms, cfa_width), 12);
    assert_eq!(offset_of!(DemosaicUniforms, black_level), 16);
    assert_eq!(offset_of!(DemosaicUniforms, white_level), 32);
    assert_eq!(offset_of!(DemosaicUniforms, wb_coeffs), 48);
    assert_eq!(offset_of!(DemosaicUniforms, cam_to_rec2020_r0), 64);
    assert_eq!(offset_of!(DemosaicUniforms, cam_to_rec2020_r1), 80);
    assert_eq!(offset_of!(DemosaicUniforms, cam_to_rec2020_r2), 96);
    assert_eq!(offset_of!(DemosaicUniforms, cfa_packed), 112);

    // SpotGpu (32 bytes, vec4-aligned storage array element)
    assert_eq!(size_of::<SpotGpu>(), 32);
    assert_eq!(size_of::<SpotGpu>() % 16, 0);
    assert!(align_of::<SpotGpu>() >= 4);
    assert_eq!(offset_of!(SpotGpu, target_source), 0);
    assert_eq!(offset_of!(SpotGpu, params), 16);

    // OpticsDenoiseUniforms (128 bytes)
    assert_eq!(size_of::<OpticsDenoiseUniforms>(), 128);
    assert_eq!(size_of::<OpticsDenoiseUniforms>() % 16, 0);
    assert!(align_of::<OpticsDenoiseUniforms>() >= 4);
    assert_eq!(offset_of!(OpticsDenoiseUniforms, width), 0);
    assert_eq!(offset_of!(OpticsDenoiseUniforms, height), 4);
    assert_eq!(offset_of!(OpticsDenoiseUniforms, spot_count), 8);
    assert_eq!(offset_of!(OpticsDenoiseUniforms, flags), 12);
    assert_eq!(offset_of!(OpticsDenoiseUniforms, distortion_abcd), 16);
    assert_eq!(offset_of!(OpticsDenoiseUniforms, vignette_k123), 32);
    assert_eq!(offset_of!(OpticsDenoiseUniforms, tca_defringe), 48);
    assert_eq!(offset_of!(OpticsDenoiseUniforms, denoise), 64);
    assert_eq!(offset_of!(OpticsDenoiseUniforms, geom_r0), 80);
    assert_eq!(offset_of!(OpticsDenoiseUniforms, geom_r1), 96);
    assert_eq!(offset_of!(OpticsDenoiseUniforms, geom_r2), 112);

    // PyramidUniforms (16 bytes)
    assert_eq!(size_of::<PyramidUniforms>(), 16);
    assert_eq!(size_of::<PyramidUniforms>() % 16, 0);
    assert!(align_of::<PyramidUniforms>() >= 4);
    assert_eq!(offset_of!(PyramidUniforms, width), 0);
    assert_eq!(offset_of!(PyramidUniforms, height), 4);
    assert_eq!(offset_of!(PyramidUniforms, pass_dir), 8);
    assert_eq!(offset_of!(PyramidUniforms, _pad0), 12);

    // SubMaskGpu (48 bytes)
    assert_eq!(size_of::<SubMaskGpu>(), 48);
    assert_eq!(size_of::<SubMaskGpu>() % 16, 0);
    assert!(align_of::<SubMaskGpu>() >= 4);
    assert_eq!(offset_of!(SubMaskGpu, header), 0);
    assert_eq!(offset_of!(SubMaskGpu, p0), 16);
    assert_eq!(offset_of!(SubMaskGpu, p1), 32);

    // MaskAdjustGpu (128 bytes)
    assert_eq!(size_of::<MaskAdjustGpu>(), 128);
    assert_eq!(size_of::<MaskAdjustGpu>() % 16, 0);
    assert!(align_of::<MaskAdjustGpu>() >= 4);
    assert_eq!(offset_of!(MaskAdjustGpu, header), 0);
    assert_eq!(offset_of!(MaskAdjustGpu, adj0), 16);
    assert_eq!(offset_of!(MaskAdjustGpu, adj1), 32);
    assert_eq!(offset_of!(MaskAdjustGpu, adj2), 48);
    assert_eq!(offset_of!(MaskAdjustGpu, adj3), 64);
    assert_eq!(offset_of!(MaskAdjustGpu, adj4), 80);
    assert_eq!(offset_of!(MaskAdjustGpu, replace_target), 96);
    assert_eq!(offset_of!(MaskAdjustGpu, replace_source), 112);

    // DevelopUniforms (1200 bytes)
    assert_eq!(size_of::<DevelopUniforms>(), 1200);
    assert_eq!(size_of::<DevelopUniforms>() % 16, 0);
    assert!(align_of::<DevelopUniforms>() >= 4);
    assert_eq!(offset_of!(DevelopUniforms, dims), 0);
    assert_eq!(offset_of!(DevelopUniforms, mask_meta), 16);
    assert_eq!(offset_of!(DevelopUniforms, light0), 32);
    assert_eq!(offset_of!(DevelopUniforms, light1), 48);
    assert_eq!(offset_of!(DevelopUniforms, presence), 64);
    assert_eq!(offset_of!(DevelopUniforms, color0), 80);
    assert_eq!(offset_of!(DevelopUniforms, effects), 96);
    assert_eq!(offset_of!(DevelopUniforms, effects1), 112);
    assert_eq!(offset_of!(DevelopUniforms, hsl_h0), 128);
    assert_eq!(offset_of!(DevelopUniforms, hsl_h1), 144);
    assert_eq!(offset_of!(DevelopUniforms, hsl_s0), 160);
    assert_eq!(offset_of!(DevelopUniforms, hsl_s1), 176);
    assert_eq!(offset_of!(DevelopUniforms, hsl_l0), 192);
    assert_eq!(offset_of!(DevelopUniforms, hsl_l1), 208);
    assert_eq!(offset_of!(DevelopUniforms, bw_m0), 224);
    assert_eq!(offset_of!(DevelopUniforms, bw_m1), 240);
    assert_eq!(offset_of!(DevelopUniforms, grade_shadows), 256);
    assert_eq!(offset_of!(DevelopUniforms, grade_midtones), 272);
    assert_eq!(offset_of!(DevelopUniforms, grade_highlights), 288);
    assert_eq!(offset_of!(DevelopUniforms, calib0), 304);
    assert_eq!(offset_of!(DevelopUniforms, calib1), 320);
    assert_eq!(offset_of!(DevelopUniforms, extra_meta), 336);
    assert_eq!(offset_of!(DevelopUniforms, lens_blur0), 352);
    assert_eq!(offset_of!(DevelopUniforms, lens_blur1), 368);
    assert_eq!(offset_of!(DevelopUniforms, pc_src), 384);
    assert_eq!(offset_of!(DevelopUniforms, pc_shift), 512);
    assert_eq!(offset_of!(DevelopUniforms, red_eyes), 640);
    assert_eq!(offset_of!(DevelopUniforms, scene_meta), 896);
    assert_eq!(offset_of!(DevelopUniforms, light_positions), 912);
    assert_eq!(offset_of!(DevelopUniforms, light_colors), 1008);
    assert_eq!(offset_of!(DevelopUniforms, light_axes), 1104);

    // HistUniforms (16 bytes)
    assert_eq!(size_of::<HistUniforms>(), 16);
    assert_eq!(size_of::<HistUniforms>() % 16, 0);
    assert!(align_of::<HistUniforms>() >= 4);
    assert_eq!(offset_of!(HistUniforms, width), 0);
    assert_eq!(offset_of!(HistUniforms, height), 4);
    assert_eq!(offset_of!(HistUniforms, _pad0), 8);
    assert_eq!(offset_of!(HistUniforms, _pad1), 12);

    // ViewportUniforms (48 bytes)
    assert_eq!(size_of::<ViewportUniforms>(), 48);
    assert_eq!(size_of::<ViewportUniforms>() % 16, 0);
    assert!(align_of::<ViewportUniforms>() >= 4);
    assert_eq!(offset_of!(ViewportUniforms, canvas_size), 0);
    assert_eq!(offset_of!(ViewportUniforms, image_size), 8);
    assert_eq!(offset_of!(ViewportUniforms, pan_offset), 16);
    assert_eq!(offset_of!(ViewportUniforms, zoom), 24);
    assert_eq!(offset_of!(ViewportUniforms, split_x), 28);
    assert_eq!(offset_of!(ViewportUniforms, compare_mode), 32);
    assert_eq!(offset_of!(ViewportUniforms, surface_mode), 36);
    assert_eq!(offset_of!(ViewportUniforms, color_flags), 40);
    assert_eq!(offset_of!(ViewportUniforms, edr_max_linear), 44);

    // DownsampleUniforms (16 bytes)
    assert_eq!(size_of::<DownsampleUniforms>(), 16);
    assert_eq!(size_of::<DownsampleUniforms>() % 16, 0);
    assert!(align_of::<DownsampleUniforms>() >= 4);
    assert_eq!(offset_of!(DownsampleUniforms, src_w), 0);
    assert_eq!(offset_of!(DownsampleUniforms, src_h), 4);
    assert_eq!(offset_of!(DownsampleUniforms, dst_w), 8);
    assert_eq!(offset_of!(DownsampleUniforms, dst_h), 12);
}

#[test]
fn full_res_validation_rejects_oversized_dimensions_and_short_buffers_without_cropping() {
    let oversized = DecodedImage {
        width: 20_000,
        height: 12_000,
        pixels: DecodedPixels::RawMosaic {
            samples: vec![0u16; 16],
            cfa: CfaPattern::RGGB,
            black_level: [0.0; 4],
            white_level: [16383.0; 4],
            wb_coeffs: [1.0; 4],
            cam_to_rec2020: Mat3::IDENTITY,
        },
        metadata: PhotoMetadata::default(),
    };
    let err = RawrGpuPipeline::validate_full_res_decoded_for_limit(&oversized, 16_384)
        .expect_err("oversized full-res render must fail instead of silently cropping");
    assert!(matches!(
        err,
        GpuError::UnsupportedDimensions {
            width: 20_000,
            height: 12_000,
            max_dim: 16_384
        }
    ));

    let short_linear = DecodedImage {
        width: 32,
        height: 32,
        pixels: DecodedPixels::LinearRec2020F16 {
            rgba_f16: vec![0u16; 16],
        },
        metadata: PhotoMetadata::default(),
    };
    let err_buf = RawrGpuPipeline::validate_full_res_decoded_for_limit(&short_linear, 16_384)
        .expect_err("truncated pixel buffer must fail validation");
    assert!(matches!(
        err_buf,
        GpuError::InvalidPixelBuffer {
            width: 32,
            height: 32,
            expected: 4096,
            actual: 16
        }
    ));
}

#[test]
fn try_render_decoded_rejects_missing_dcp_and_lut_profiles() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };
    let img = generate_synthetic_bayer_raw(32, 24);

    let bad_dcp = EditRecipe {
        dcp_path: Some("nonexistent_camera_profile_999.dcp".to_owned()),
        ..Default::default()
    };
    let dcp_err =
        gpu.pipeline
            .try_render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, &img, &bad_dcp);
    assert!(
        matches!(
            dcp_err,
            Err(GpuError::ColorTransformLoad {
                kind: "DCP profile",
                ..
            })
        ),
        "missing DCP profile must return ColorTransformLoad error, got: {dcp_err:?}"
    );

    let bad_lut = EditRecipe {
        lut_path: Some("nonexistent_look_999.cube".to_owned()),
        ..Default::default()
    };
    let lut_err =
        gpu.pipeline
            .try_render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, &img, &bad_lut);
    assert!(
        matches!(
            lut_err,
            Err(GpuError::ColorTransformLoad { kind: "3D LUT", .. })
        ),
        "missing 3D LUT must return ColorTransformLoad error, got: {lut_err:?}"
    );
}

#[test]
#[ignore = "hardware-dependent detector snapshot timings"]
fn measure_mask_readback() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };
    let img = make_synthetic_linear_image(3840, 2160, |x, y| {
        [x as f32 / 3840., y as f32 / 2160., 0.24]
    });
    gpu.pipeline.load_decoded_image_with_proxy_limit(
        &gpu.device,
        &gpu.queue,
        &img,
        &EditRecipe::default(),
        OverlayOptions::default(),
        None,
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    for limit in [640, crate::AUTO_PROXY_MAX_DIM, 4096] {
        let mut submit_times = Vec::new();
        let mut total_times = Vec::new();
        for i in 0..21 {
            let start = std::time::Instant::now();
            let snapshot = gpu
                .pipeline
                .begin_mask_readback(&gpu.device, &gpu.queue, limit)
                .unwrap();
            let submit = start.elapsed().as_secs_f64() * 1000.;
            let (w, h, pixels) = snapshot.finish().unwrap();
            assert_eq!(pixels.len(), (w * h * 4) as usize);
            if i > 0 {
                submit_times.push(submit);
                total_times.push(start.elapsed().as_secs_f64() * 1000.);
            }
        }
        submit_times.sort_by(f64::total_cmp);
        total_times.sort_by(f64::total_cmp);
        println!(
            "{} 3840x2160 limit {limit}, submit median {:.2} ms p95 {:.2} ms, with readback median {:.2} ms",
            gpu.pipeline.adapter_label(),
            submit_times[10],
            submit_times[18],
            total_times[10]
        );
    }
}

#[test]
fn mask_readback_captures_clicked_frame_and_preserves_aspect_and_padding() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };
    let img = make_synthetic_linear_image(273, 47, |x, y| [x as f32 / 273., y as f32 / 47., 0.24]);
    gpu.pipeline.load_decoded_image(
        &gpu.device,
        &gpu.queue,
        &img,
        &EditRecipe::default(),
        OverlayOptions::default(),
    );
    let expected = gpu
        .pipeline
        .readback_after_rgba16_srgb(&gpu.device, &gpu.queue)
        .unwrap();
    let full = gpu
        .pipeline
        .begin_mask_readback(&gpu.device, &gpu.queue, 512)
        .unwrap();
    let proxy = gpu
        .pipeline
        .begin_mask_readback(&gpu.device, &gpu.queue, 137)
        .unwrap();
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &EditRecipe {
            exposure: 2.,
            ..Default::default()
        },
        OverlayOptions::default(),
    );
    let frame = std::thread::spawn(move || full.finish())
        .join()
        .unwrap()
        .unwrap();
    assert_eq!(frame, expected);
    let (w, h, pixels) = proxy.finish().unwrap();
    assert_eq!((w, h), (137, 24));
    assert_eq!(pixels.len(), (w * h * 4) as usize);
    assert!(pixels[0] < pixels[136 * 4]);
    assert!(pixels[1] < pixels[23 * 137 * 4 + 1]);
    assert!(pixels[3] > 65000);
}

#[test]
fn eyedropper_tiles_match_developed_readback_at_edges_and_across_tiles() {
    use std::task::Poll;
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };
    let img = make_synthetic_linear_image(273, 47, |x, y| [x as f32 / 273., y as f32 / 47., 0.24]);
    gpu.pipeline.load_decoded_image(
        &gpu.device,
        &gpu.queue,
        &img,
        &EditRecipe::default(),
        OverlayOptions::default(),
    );
    let (w, h, full) = gpu
        .pipeline
        .readback_after_rgba16_srgb(&gpu.device, &gpu.queue)
        .unwrap();
    let mut tile = None;
    for (x, y) in [(0, 0), (12, 21), (127, 24), (w - 1, h - 1)] {
        let uv = [x as f32 / (w - 1) as f32, y as f32 / (h - 1) as f32];
        let mut sample = |wait| {
            gpu.pipeline
                .sample_color_patch(&gpu.device, &gpu.queue, &mut tile, uv, wait)
        };
        let hover = sample(false);
        let Poll::Ready(Some(patch)) = sample(true) else {
            panic!("missing color patch")
        };
        if hover.is_ready() {
            assert_eq!(hover, Poll::Ready(Some(patch)));
        }
        assert_eq!(sample(false), Poll::Ready(Some(patch)));
        for (dy, row) in patch.iter().enumerate() {
            for (dx, pixel) in row.iter().enumerate() {
                let px = (x as i32 + dx as i32 - 4).clamp(0, w as i32 - 1) as u32;
                let py = (y as i32 + dy as i32 - 4).clamp(0, h as i32 - 1) as u32;
                let offset = ((py * w + px) * 4) as usize;
                assert_eq!(pixel, &full[offset..offset + 3]);
            }
        }
    }
}
