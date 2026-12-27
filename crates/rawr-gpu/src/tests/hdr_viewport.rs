use super::{make_synthetic_linear_image, require_headless_gpu};
use crate::uniforms::ViewportUniforms;
use crate::{
    AUTO_PROXY_MAX_DIM, CompareMode, OverlayOptions, ViewportProxyMode, is_hdr_surface_format, wgpu,
};
use rawr_color::Mat3;
use rawr_core::{EditRecipe, SpotPatch};
use rawr_decode::generate_synthetic_bayer_raw;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

#[test]
fn headless_gpu_display_icc_and_soft_proof_viewport_pass() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };

    let raw = generate_synthetic_bayer_raw(128, 96);
    gpu.pipeline.load_decoded_image(
        &gpu.device,
        &gpu.queue,
        &raw,
        &EditRecipe::default(),
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);

    assert!(!gpu.pipeline.has_display_icc_lut());
    assert!(!gpu.pipeline.is_soft_proofing());
    assert!(!gpu.pipeline.is_gamut_warning());

    // Install Display P3 ICC LUT and a soft-proof + gamut warning LUT
    let p3_icc = rawr_color::OutputColorSpace::DisplayP3
        .encode_icc_bytes()
        .expect("Display P3 ICC encode");
    let display_lut =
        rawr_color::build_display_lut_from_icc(&p3_icc, 17).expect("build display LUT");
    let proof = rawr_color::build_soft_proof_for_space(rawr_color::OutputColorSpace::Srgb, 17)
        .expect("build soft proof LUT");

    gpu.pipeline
        .set_display_icc_lut(&gpu.device, &gpu.queue, Some(&display_lut));
    assert!(gpu.pipeline.has_display_icc_lut());

    gpu.pipeline
        .set_soft_proof(&gpu.device, &gpu.queue, Some(&proof), true);
    assert!(gpu.pipeline.is_soft_proofing());
    assert!(gpu.pipeline.is_gamut_warning());

    // Execute an offscreen viewport render pass to validate all 8 viewport bindings in wgpu
    let rt = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rawr_test_viewport_rt"),
        size: wgpu::Extent3d {
            width: 128,
            height: 96,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Bgra8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let rt_view = rt.create_view(&wgpu::TextureViewDescriptor::default());

    let uniforms = ViewportUniforms {
        canvas_size: [128.0, 96.0],
        image_size: [128.0, 96.0],
        pan_offset: [0.0, 0.0],
        zoom: 1.0,
        split_x: 0.5,
        compare_mode: CompareMode::After.as_u32(),
        surface_mode: gpu.pipeline.surface_mode,
        color_flags: 1 | 2 | 4,
        edr_max_linear: 0.0,
    };
    gpu.queue.write_buffer(
        &gpu.pipeline.viewport_uniform_buf,
        0,
        bytemuck::bytes_of(&uniforms),
    );

    let loaded = gpu.pipeline.loaded.as_ref().expect("image loaded");
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rawr_test_viewport_encoder"),
        });
    {
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("rawr_test_viewport_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &rt_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rpass.set_pipeline(&gpu.pipeline.viewport_pipeline);
        rpass.set_bind_group(0, &loaded.viewport_bind_group, &[]);
        rpass.draw(0..3, 0..1);
    }
    gpu.queue.submit(Some(encoder.finish()));
    let _ = gpu.device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });

    // Toggle gamut warning & clear LUTs cleanly
    gpu.pipeline.set_gamut_warning(false);
    assert!(!gpu.pipeline.is_gamut_warning());
    gpu.pipeline
        .set_soft_proof(&gpu.device, &gpu.queue, None, false);
    assert!(!gpu.pipeline.is_soft_proofing());
    gpu.pipeline
        .set_display_icc_lut(&gpu.device, &gpu.queue, None);
    assert!(!gpu.pipeline.has_display_icc_lut());
}

#[test]
fn headless_gpu_hdr_histogram_populates_hdr_bins_only_when_hdr_edit_enabled() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };

    // 128x128 synthetic image: top half bright linear highlights [2.0, 2.0, 2.0], bottom half mid-gray [0.18, 0.18, 0.18]
    let img = make_synthetic_linear_image(128, 128, |_x, y| {
        if y < 64 {
            [2.0, 2.0, 2.0]
        } else {
            [0.18, 0.18, 0.18]
        }
    });

    // 1. SDR mode with high exposure (+2.5 EV): after_tex stays clamped <= 1.0 -> hdr_bins all zero
    let sdr_recipe = EditRecipe {
        exposure: 2.5,
        hdr_edit: false,
        ..Default::default()
    };
    gpu.pipeline.load_decoded_image(
        &gpu.device,
        &gpu.queue,
        &img,
        &sdr_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);

    let sdr_hdr_total: u32 = gpu.pipeline.histogram().hdr_bins.iter().sum();
    assert_eq!(
        sdr_hdr_total, 0,
        "SDR mode must leave hdr_bins empty, got {sdr_hdr_total}"
    );

    // 2. HDR mode with high exposure (+2.5 EV): bright top half exceeds 1.0 and populates hdr_bins
    let hdr_recipe = EditRecipe {
        exposure: 2.5,
        hdr_edit: true,
        ..Default::default()
    };
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &hdr_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);

    let hdr_bins = gpu.pipeline.histogram().hdr_bins;
    let hdr_total: u32 = hdr_bins.iter().sum();
    assert!(
        hdr_total >= 128 * 64 / 2,
        "HDR mode with high exposure must populate hdr_bins substantially (got {hdr_total}, bins={hdr_bins:?})"
    );
    // Should land well above 1 stop (> bin 16) for 2.0 * 2^2.5 = 11.3 linear highlights
    let high_stop_total: u32 = hdr_bins[16..].iter().sum();
    assert!(
        high_stop_total > 0,
        "bright HDR highlights should populate multi-stop HDR histogram bins: {hdr_bins:?}"
    );
}

#[test]
fn headless_gpu_hdr_visualization_color_codes_headroom_stops() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };

    // 4 horizontal bands covering SDR + progressively stronger HDR stops:
    // band 0 (y < 32): SDR midtone [0.18]
    // band 1 (32..64): ~0..1 stop HDR [2.0] -> Cyan
    // band 2 (64..96): ~1..2 stops HDR [4.0] -> Green
    // band 3 (96..128): ~3+ stops HDR [28.0] -> Red
    let img = make_synthetic_linear_image(128, 128, |_x, y| {
        if y < 32 {
            [0.18, 0.18, 0.18]
        } else if y < 64 {
            [2.0, 2.0, 2.0]
        } else if y < 96 {
            [4.0, 4.0, 4.0]
        } else {
            [28.0, 28.0, 28.0]
        }
    });

    let hdr_recipe = EditRecipe {
        hdr_edit: true,
        ..Default::default()
    };
    gpu.pipeline.load_decoded_image(
        &gpu.device,
        &gpu.queue,
        &img,
        &hdr_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);

    let sdr_plain = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 16)
        .expect("sdr plain");
    let b1_plain = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 48)
        .expect("band1 plain");
    let b2_plain = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 80)
        .expect("band2 plain");
    let b3_plain = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 112)
        .expect("band3 plain");

    assert!(
        b1_plain[0] > 1.0 && b1_plain[0] < 2.0,
        "band1 expected 0..1 stop: {b1_plain:?}"
    );
    assert!(
        b2_plain[0] >= 2.0 && b2_plain[0] < 4.0,
        "band2 expected 1..2 stops: {b2_plain:?}"
    );
    assert!(b3_plain[0] >= 8.0, "band3 expected 3+ stops: {b3_plain:?}");

    // Enable HDR headroom visualization overlay
    let hdr_viz = OverlayOptions {
        show_hdr_visualization: true,
        ..Default::default()
    };
    gpu.pipeline
        .update_develop(&gpu.device, &gpu.queue, &hdr_recipe, hdr_viz);
    gpu.pipeline.poll_histogram(&gpu.device, true);

    let sdr_viz = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 16)
        .expect("sdr viz");
    let b1_viz = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 48)
        .expect("band1 viz");
    let b2_viz = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 80)
        .expect("band2 viz");
    let b3_viz = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 64, 112)
        .expect("band3 viz");

    // SDR band stays unchanged
    assert!(
        (sdr_viz[0] - sdr_plain[0]).abs() < 0.01
            && (sdr_viz[1] - sdr_plain[1]).abs() < 0.01
            && (sdr_viz[2] - sdr_plain[2]).abs() < 0.01,
        "SDR pixel must not be tinted by HDR visualization: plain={sdr_plain:?} viz={sdr_viz:?}"
    );
    // Band 1 (0..1 stop): Cyan (B & G >> R)
    assert!(
        b1_viz[2] > b1_viz[0] + 0.45 && b1_viz[1] > b1_viz[0] + 0.40,
        "0..1 stop HDR pixel must visualize cyan: {b1_viz:?}"
    );
    // Band 2 (1..2 stops): Green (G >> R & B)
    assert!(
        b2_viz[1] > b2_viz[0] + 0.35 && b2_viz[1] > b2_viz[2] + 0.25,
        "1..2 stops HDR pixel must visualize green: {b2_viz:?}"
    );
    // Band 3 (3+ stops): Red (R >> G & B)
    assert!(
        b3_viz[0] > b3_viz[1] + 0.40 && b3_viz[0] > b3_viz[2] + 0.40,
        "3+ stops HDR pixel must visualize red: {b3_viz:?}"
    );
}

#[test]
fn headless_gpu_hdr_viewport_preserves_extended_linear_headroom_above_one() {
    assert!(is_hdr_surface_format(wgpu::TextureFormat::Rgba16Float));
    assert!(is_hdr_surface_format(wgpu::TextureFormat::Rgb10a2Unorm));
    assert!(!is_hdr_surface_format(wgpu::TextureFormat::Bgra8UnormSrgb));
    assert!(!is_hdr_surface_format(wgpu::TextureFormat::Rgba8Unorm));

    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };

    // Bright synthetic 64x64 linear Rec.2020 image developed in HDR Edit mode at +2.5 EV
    let img = make_synthetic_linear_image(64, 64, |_x, _y| [1.5, 1.5, 1.5]);
    let hdr_recipe = EditRecipe {
        exposure: 2.5,
        hdr_edit: true,
        ..Default::default()
    };
    gpu.pipeline.load_decoded_image(
        &gpu.device,
        &gpu.queue,
        &img,
        &hdr_recipe,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);

    // Create an offscreen Rgba16Float HDR/EDR render target (64x64)
    let rt = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rawr_test_hdr_viewport_rt"),
        size: wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let rt_view = rt.create_view(&wgpu::TextureViewDescriptor::default());

    gpu.pipeline.render_to_hdr_surface(
        &gpu.device,
        &gpu.queue,
        &rt_view,
        [64.0, 64.0],
        1.0,
        [0.0, 0.0],
        CompareMode::After,
        0.5,
        4.0,
    );

    // Read back the center pixel (32, 32) from the Rgba16Float HDR render target
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rawr_test_hdr_viewport_readback"),
        size: wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rawr_test_hdr_viewport_readback_encoder"),
        });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &rt,
            mip_level: 0,
            origin: wgpu::Origin3d { x: 32, y: 32, z: 0 },
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
                rows_per_image: Some(1),
            },
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue.submit(Some(encoder.finish()));

    let ready = Arc::new(AtomicBool::new(false));
    let ready_clone = Arc::clone(&ready);
    staging
        .slice(0..8)
        .map_async(wgpu::MapMode::Read, move |res| {
            if res.is_ok() {
                ready_clone.store(true, Ordering::Release);
            }
        });
    let _ = gpu.device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    assert!(
        ready.load(Ordering::Acquire),
        "HDR render target readback failed"
    );

    let rgba = {
        let view = staging
            .slice(0..8)
            .get_mapped_range()
            .expect("mapped HDR readback range");
        let halves: &[u16] = bytemuck::cast_slice(&view);
        [
            half::f16::from_bits(halves[0]).to_f32(),
            half::f16::from_bits(halves[1]).to_f32(),
            half::f16::from_bits(halves[2]).to_f32(),
            half::f16::from_bits(halves[3]).to_f32(),
        ]
    };
    staging.unmap();

    assert!(
        rgba[0].is_finite() && rgba[1].is_finite() && rgba[2].is_finite(),
        "HDR viewport output must be finite: {rgba:?}"
    );
    assert!(
        rgba[0] > 1.25 && rgba[1] > 1.25 && rgba[2] > 1.25,
        "Extended-linear HDR viewport must preserve highlights strictly above 1.25 linear: {rgba:?}"
    );
    assert!(
        rgba[0] <= 4.01 && rgba[1] <= 4.01 && rgba[2] <= 4.01,
        "Extended-linear HDR viewport must respect edr_headroom=4.0 cap: {rgba:?}"
    );
    assert!(
        (rgba[3] - 1.0).abs() < 1e-2,
        "HDR viewport alpha should be 1.0: {rgba:?}"
    );
}

#[test]
fn headless_gpu_lazy_before_tex_allocates_on_compare_and_matches_base() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };

    let raw = generate_synthetic_bayer_raw(256, 170);

    // 1. Capture ground-truth neutral baseline pixel with EditRecipe::default().
    let neutral = EditRecipe::default();
    gpu.pipeline.load_decoded_image(
        &gpu.device,
        &gpu.queue,
        &raw,
        &neutral,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    assert!(
        !gpu.pipeline.has_before_texture(),
        "before_tex must NOT be allocated in default CompareMode::After"
    );
    let expected_neutral = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 164, 100)
        .expect("neutral baseline pixel");

    // 2. Load with an edited recipe (including custom tone curve & spot patch) in CompareMode::After.
    let mut edited = EditRecipe {
        exposure: 1.6,
        contrast: 25.0,
        shadows: 40.0,
        ..Default::default()
    };
    edited.tone_curve.master_points = vec![[0.0, 0.0], [0.5, 0.72], [1.0, 1.0]];
    edited.spots.push(SpotPatch {
        id: "spot_lazy_before".to_owned(),
        target: [0.12, 0.59],
        source: [0.85, 0.59],
        radius: 0.05,
        feather: 0.25,
        opacity: 1.0,
        is_heal: false,
    });

    gpu.pipeline.load_decoded_image(
        &gpu.device,
        &gpu.queue,
        &raw,
        &edited,
        OverlayOptions::default(),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    assert!(
        !gpu.pipeline.has_before_texture(),
        "before_tex must remain unallocated while CompareMode::After is active"
    );
    assert!(
        gpu.pipeline
            .readback_before_pixel_f32(&gpu.device, &gpu.queue, 164, 100)
            .is_none(),
        "readback_before_pixel_f32 should be None before lazy materialization"
    );

    let after_px = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 164, 100)
        .expect("edited after pixel");
    assert!(
        after_px[1] > expected_neutral[1] + 0.15,
        "edited after pixel should be significantly brighter than neutral: neutral={expected_neutral:?} after={after_px:?}"
    );

    // 3. Switch to CompareMode::Split -> lazily allocates and populates before_tex!
    gpu.pipeline
        .set_compare_mode(&gpu.device, &gpu.queue, CompareMode::Split);
    assert!(
        gpu.pipeline.has_before_texture(),
        "switching to CompareMode::Split must materialize before_tex"
    );

    let before_px = gpu
        .pipeline
        .readback_before_pixel_f32(&gpu.device, &gpu.queue, 164, 100)
        .expect("materialized before pixel");
    for ch in 0..3 {
        assert!(
            (before_px[ch] - expected_neutral[ch]).abs() < 0.004,
            "lazy before_tex channel {ch} must match neutral baseline: before={before_px:?} expected={expected_neutral:?}"
        );
    }

    // 4. Subsequent update_develop with edited recipe must still preserve spot/curve edits cleanly.
    edited.exposure = 1.8;
    gpu.pipeline
        .update_develop(&gpu.device, &gpu.queue, &edited, OverlayOptions::default());
    gpu.pipeline.poll_histogram(&gpu.device, true);
    let after_updated = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 164, 100)
        .expect("updated after pixel");
    assert!(
        after_updated[1] > after_px[1],
        "after_tex should keep updating cleanly after lazy before_tex materialization: {after_px:?} -> {after_updated:?}"
    );
    let before_still = gpu
        .pipeline
        .readback_before_pixel_f32(&gpu.device, &gpu.queue, 164, 100)
        .expect("before pixel remains cached");
    for ch in 0..3 {
        assert!(
            (before_still[ch] - expected_neutral[ch]).abs() < 0.004,
            "before_tex must remain unmodified after further edits: {before_still:?}"
        );
    }
}

#[test]
fn headless_gpu_proxy_downsample_preserves_color_and_export_stays_full_res() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };

    assert_eq!(gpu.pipeline.proxy_mode(), ViewportProxyMode::AutoProxy);
    assert_eq!(AUTO_PROXY_MAX_DIM, 2560);

    let raw = generate_synthetic_bayer_raw(128, 96);
    let recipe = EditRecipe {
        exposure: 0.4,
        contrast: 15.0,
        vibrance: 10.0,
        ..Default::default()
    };

    // 1. Reference full-resolution render (max_working_dim = None)
    gpu.pipeline.load_decoded_image_with_proxy_limit(
        &gpu.device,
        &gpu.queue,
        &raw,
        &recipe,
        OverlayOptions::default(),
        None,
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    assert!(!gpu.pipeline.is_active_image_proxy());
    assert_eq!(gpu.pipeline.image_dimensions(), Some((128, 96)));
    assert_eq!(gpu.pipeline.native_image_dimensions(), Some((128, 96)));

    let (fw, fh, full_px) = gpu
        .pipeline
        .readback_after_rgba16_srgb(&gpu.device, &gpu.queue)
        .expect("full-res readback");
    assert_eq!((fw, fh), (128, 96));

    let mean_rgb = |pixels: &[u16]| -> [f64; 3] {
        let count = (pixels.len() / 4).max(1) as f64;
        let mut sum = [0.0f64; 3];
        for px in pixels.as_chunks::<4>().0 {
            sum[0] += f64::from(px[0]) / 65535.0;
            sum[1] += f64::from(px[1]) / 65535.0;
            sum[2] += f64::from(px[2]) / 65535.0;
        }
        [sum[0] / count, sum[1] / count, sum[2] / count]
    };
    let full_mean = mean_rgb(&full_px);

    // 2. Proxy render with max_working_dim = Some(64) on the 128x96 raw photo
    gpu.pipeline.load_decoded_image_with_proxy_limit(
        &gpu.device,
        &gpu.queue,
        &raw,
        &recipe,
        OverlayOptions::default(),
        Some(64),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    assert!(
        gpu.pipeline.is_active_image_proxy(),
        "64px working limit on 128x96 image must activate proxy mode"
    );
    assert_eq!(gpu.pipeline.image_dimensions(), Some((64, 48)));
    assert_eq!(
        gpu.pipeline.native_image_dimensions(),
        Some((128, 96)),
        "native_image_dimensions must preserve original full sensor dimensions"
    );

    let (pw, ph, proxy_px) = gpu
        .pipeline
        .readback_after_rgba16_srgb(&gpu.device, &gpu.queue)
        .expect("proxy readback");
    assert_eq!((pw, ph), (64, 48));
    let proxy_mean = mean_rgb(&proxy_px);

    for ch in 0..3 {
        assert!(
            (proxy_mean[ch] - full_mean[ch]).abs() < 0.015,
            "proxy mean RGB channel {ch} must match full-res closely: proxy={proxy_mean:?} full={full_mean:?}"
        );
    }

    // Verify DCP override re-demosaic + downsample works cleanly while proxy is active
    gpu.pipeline
        .set_dcp_matrix(&gpu.device, &gpu.queue, Some(Mat3::IDENTITY));
    gpu.pipeline
        .update_develop(&gpu.device, &gpu.queue, &recipe, OverlayOptions::default());
    gpu.pipeline.poll_histogram(&gpu.device, true);
    assert!(gpu.pipeline.is_active_image_proxy());
    gpu.pipeline.set_dcp_matrix(&gpu.device, &gpu.queue, None);

    // 3. Export path (`render_decoded_to_rgba16_srgb`) MUST always stay 100% full native resolution
    let (ew, eh, export_px) = gpu
        .pipeline
        .render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, &raw, &recipe)
        .expect("export readback");
    assert_eq!(
        (ew, eh),
        (128, 96),
        "render_decoded_to_rgba16_srgb must always render at full native resolution"
    );
    assert_eq!(export_px.len(), 128 * 96 * 4);
    assert!(!gpu.pipeline.is_active_image_proxy());

    // 4. Unbounded linear HDR values (> 1.0) survive proxy downsampling cleanly
    let hdr_img = make_synthetic_linear_image(128, 96, |_x, _y| [4.0, 4.0, 4.0]);
    let hdr_recipe = EditRecipe {
        hdr_edit: true,
        ..Default::default()
    };
    gpu.pipeline.load_decoded_image_with_proxy_limit(
        &gpu.device,
        &gpu.queue,
        &hdr_img,
        &hdr_recipe,
        OverlayOptions::default(),
        Some(64),
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    assert!(gpu.pipeline.is_active_image_proxy());
    let hdr_px = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, 32, 24)
        .expect("hdr proxy pixel");
    assert!(
        hdr_px[0] > 1.5 && hdr_px[1] > 1.5 && hdr_px[2] > 1.5,
        "proxy downsample must preserve unbounded linear HDR values > 1.0: {hdr_px:?}"
    );

    // 5. Proxy mode setter round-trips cleanly
    gpu.pipeline
        .set_proxy_mode(ViewportProxyMode::AlwaysFullRes);
    assert_eq!(gpu.pipeline.proxy_mode(), ViewportProxyMode::AlwaysFullRes);
}
