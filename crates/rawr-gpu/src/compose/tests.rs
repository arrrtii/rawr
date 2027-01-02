use super::blur::{boxes_for_gauss, gaussian_blur_rgba_f32};
use super::cpu_blend::f32_to_u8;
use super::gpu_blender::ComposeUniformParams;
use super::text::resolve_text_font;
use super::*;
use ab_glyph::{Font, GlyphId};
use rawr_core::{
    BlendIfChannel, BlendIfSettings, BlendMode, BuiltinSkyPreset, CanvasCropSpec,
    ComposeAdjustment, ComposeDocument, ComposeLayer, ComposeLayerKind, ComposeLayerMask,
    LayerEffects, LayerTransform, LiquifyMesh, LiquifyTool, RetouchStroke, RetouchStrokeKind,
    SkyReplacementSpec, SmartFilter, TextAlign, TextLayerSpec, ToneRange, VectorShapeKind,
};
use std::fs;
use std::sync::Arc;

#[test]
fn compose_all_16_blend_modes_gpu_matches_cpu_reference() {
    let Some(gpu) = crate::tests::require_headless_gpu() else {
        return;
    };

    let mut blender = ComposeGpuBlender::new();
    assert!(
        !blender.is_gpu_initialized(),
        "ComposeGpuBlender must allocate 0 VRAM before ensure_gpu_initialized"
    );
    blender.ensure_gpu_initialized(&gpu.device);
    assert!(blender.is_gpu_initialized());

    let (w, h) = (32u32, 32u32);
    let mut dst = vec![0u8; (w * h * 4) as usize];
    let mut src = vec![0u8; (w * h * 4) as usize];
    let mut mask = vec![0u8; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) as usize;
            let p = i * 4;
            dst[p] = ((x * 8) & 0xFF) as u8;
            dst[p + 1] = ((y * 8) & 0xFF) as u8;
            dst[p + 2] = (((x + y) * 4) & 0xFF) as u8;
            dst[p + 3] = 230;

            src[p] = ((255 - x * 7) & 0xFF) as u8;
            src[p + 1] = (((x * 5 + y * 3) % 256) as u8).max(12);
            src[p + 2] = ((y * 8) & 0xFF) as u8;
            src[p + 3] = if x < 4 { 128 } else { 245 };

            mask[i] = if y < 16 { 255 } else { 140 };
        }
    }

    let xform = LayerTransform {
        offset_uv: [0.03, -0.02],
        scale: [1.1, 0.95],
        rotation_deg: 12.0,
        flip_h: false,
        flip_v: false,
        skew: [0.05, 0.0],
    };

    for mode in BlendMode::ALL {
        let gpu_out = blender
            .blend_layer_gpu(
                &gpu.device,
                &gpu.queue,
                &dst,
                &src,
                w,
                h,
                mode,
                0.85,
                0.9,
                false,
                &xform,
                Some((&mask, w, h, false)),
            )
            .expect("GPU blend should succeed");

        let cpu_out = blend_layer_cpu(
            &dst,
            &src,
            w,
            h,
            mode,
            0.85,
            0.9,
            false,
            &xform,
            Some((&mask, w, h, false)),
        );

        assert_eq!(gpu_out.len(), cpu_out.len());
        let mut max_diff = 0i32;
        for (&g, &c) in gpu_out.iter().zip(cpu_out.iter()) {
            max_diff = max_diff.max((i32::from(g) - i32::from(c)).abs());
        }
        assert!(
            max_diff <= 2,
            "GPU vs CPU mismatch for blend mode {mode:?}: max_diff={max_diff} (> 2/255)"
        );
    }

    // Also verify clip_to_below + inverted mask parity on GPU vs CPU.
    let gpu_clip = blender
        .blend_layer_gpu(
            &gpu.device,
            &gpu.queue,
            &dst,
            &src,
            w,
            h,
            BlendMode::Overlay,
            0.8,
            1.0,
            true,
            &LayerTransform::default(),
            Some((&mask, w, h, true)),
        )
        .expect("GPU clipped blend should succeed");
    let cpu_clip = blend_layer_cpu(
        &dst,
        &src,
        w,
        h,
        BlendMode::Overlay,
        0.8,
        1.0,
        true,
        &LayerTransform::default(),
        Some((&mask, w, h, true)),
    );
    let clip_diff = gpu_clip
        .iter()
        .zip(cpu_clip.iter())
        .map(|(&g, &c)| (i32::from(g) - i32::from(c)).abs())
        .max()
        .unwrap_or(0);
    assert!(
        clip_diff <= 2,
        "GPU vs CPU clipped/inverted mismatch: {clip_diff}"
    );

    // Verify VRAM release resets lazy state cleanly.
    blender.release_gpu();
    assert!(!blender.is_gpu_initialized());
}

#[test]
fn compose_selection_lasso_magic_wand_feather_expand_and_mask_roundtrip() {
    let (w, h) = (64u32, 64u32);

    // 1. Lasso polygon fill covering the center square [0.25..0.75] x [0.25..0.75]
    let poly = [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]];
    let mut lasso = SelectionState::from_lasso(w, h, &poly);
    assert!(!lasso.is_empty());
    assert_eq!(lasso.alpha_r8[(32 * w + 32) as usize], 255);
    assert_eq!(lasso.alpha_r8[(4 * w + 4) as usize], 0);

    // Expand grows outward; contract shrinks inward.
    let count_before = lasso.alpha_r8.iter().filter(|&&a| a > 127).count();
    lasso.expand_contract(4);
    let count_expanded = lasso.alpha_r8.iter().filter(|&&a| a > 127).count();
    assert!(count_expanded > count_before);
    lasso.expand_contract(-8);
    let count_contracted = lasso.alpha_r8.iter().filter(|&&a| a > 127).count();
    assert!(count_contracted < count_before);

    // Feather introduces smooth intermediate edge values (0 < a < 255).
    lasso.feather(3.0);
    assert!(
        lasso.alpha_r8.iter().any(|&a| a > 10 && a < 245),
        "feathered selection must have soft anti-aliased transition values"
    );

    // 2. Magic Wand contiguous vs non-contiguous on a two-island red image
    let mut img = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let p = ((y * w + x) * 4) as usize;
            let is_left_red = (4..20).contains(&x) && (10..54).contains(&y);
            let is_right_red = (44..60).contains(&x) && (10..54).contains(&y);
            if is_left_red || is_right_red {
                img[p] = 220;
                img[p + 1] = 35;
                img[p + 2] = 35;
            } else {
                img[p] = 30;
                img[p + 1] = 160;
                img[p + 2] = 210;
            }
            img[p + 3] = 255;
        }
    }
    let wand_contig = SelectionState::from_magic_wand(&img, w, h, [0.18, 0.5], 0.15, true);
    assert_eq!(wand_contig.alpha_r8[(32 * w + 12) as usize], 255);
    assert_eq!(
        wand_contig.alpha_r8[(32 * w + 52) as usize],
        0,
        "contiguous magic wand must NOT jump to disconnected right island"
    );

    let wand_global = SelectionState::from_magic_wand(&img, w, h, [0.18, 0.5], 0.15, false);
    assert_eq!(wand_global.alpha_r8[(32 * w + 12) as usize], 255);
    assert_eq!(
        wand_global.alpha_r8[(32 * w + 52) as usize],
        255,
        "non-contiguous magic wand must select both matching islands"
    );

    // 3. Boolean ops, invert, and ComposeLayerMask roundtrip
    let mut combined = wand_global.clone();
    combined.combine(&wand_contig, SelectionOp::Subtract);
    assert_eq!(combined.alpha_r8[(32 * w + 12) as usize], 0);
    assert_eq!(combined.alpha_r8[(32 * w + 52) as usize], 255);

    let mut inv = combined.clone();
    inv.invert();
    assert_eq!(inv.alpha_r8[(32 * w + 12) as usize], 255);
    assert_eq!(inv.alpha_r8[(32 * w + 52) as usize], 0);

    let mask = combined.to_layer_mask();
    assert_eq!(mask.width, w);
    assert_eq!(mask.height, h);
    assert_eq!(mask.alpha_r8.as_slice(), combined.alpha_r8.as_slice());
}

#[test]
fn compose_smart_filters_liquify_retouch_and_sky_replacement_work_end_to_end() {
    let (w, h) = (64u32, 64u32);
    let mut base = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let p = ((y * w + x) * 4) as usize;
            let sharp_stripe = if x >= 32 { 220 } else { 40 };
            base[p] = sharp_stripe;
            base[p + 1] = 100;
            base[p + 2] = 140;
            base[p + 3] = 255;
        }
    }

    // 1. All 6 SmartFilters execute cleanly and produce expected visual effects.
    let mut gb = base.clone();
    apply_smart_filter(&mut gb, w, h, &SmartFilter::GaussianBlur { radius_px: 3.0 });
    assert!(gb[(32 * w + 31) as usize * 4] > 45);
    assert!(gb[(32 * w + 32) as usize * 4] < 215);

    let mut mb = base.clone();
    apply_smart_filter(
        &mut mb,
        w,
        h,
        &SmartFilter::MotionBlur {
            radius_px: 5.0,
            angle_deg: 0.0,
        },
    );
    assert_ne!(mb, base);

    let mut rb = base.clone();
    apply_smart_filter(
        &mut rb,
        w,
        h,
        &SmartFilter::RadialBlur {
            strength: 0.6,
            center_uv: [0.5, 0.5],
        },
    );
    assert_eq!(rb.len(), base.len());

    let mut hp = base.clone();
    apply_smart_filter(&mut hp, w, h, &SmartFilter::HighPass { radius_px: 3.0 });
    // Flat region far from edge should be near mid-gray 128.
    let flat_r = hp[(32 * w + 4) as usize * 4];
    assert!(
        (i32::from(flat_r) - 128).abs() <= 2,
        "HighPass flat region should be ~128, got {flat_r}"
    );

    let mut usm = base.clone();
    apply_smart_filter(
        &mut usm,
        w,
        h,
        &SmartFilter::UnsharpMask {
            amount: 1.5,
            radius_px: 2.0,
            threshold: 0.02,
        },
    );
    assert!(usm[(32 * w + 32) as usize * 4] >= base[(32 * w + 32) as usize * 4]);

    let mut sb = base.clone();
    apply_smart_filter(
        &mut sb,
        w,
        h,
        &SmartFilter::SurfaceBlur {
            radius_px: 3.0,
            threshold: 0.1,
        },
    );
    assert_eq!(sb.len(), base.len());

    // 2. Liquify mesh warps pixels when non-identity and fast-copies when identity.
    let mut mesh = LiquifyMesh::default();
    assert_eq!(apply_liquify_mesh(&base, w, h, &mesh), base);
    mesh.apply_stroke(LiquifyTool::Push, [0.42, 0.5], [0.58, 0.5], 0.25, 1.0);
    let warped = apply_liquify_mesh(&base, w, h, &mesh);
    assert_ne!(warped, base);

    // 3. Retouch strokes (Dodge, Burn, Sponge, Clone, Heal, Paint, Erase, PatchTransfer)
    let mut retouched = base.clone();
    let strokes = vec![
        RetouchStroke::new(
            1,
            RetouchStrokeKind::Dodge {
                range: ToneRange::Midtones,
                exposure: 0.7,
            },
            vec![[0.2, 0.5], [0.25, 0.5]],
            0.1,
            0.5,
        ),
        RetouchStroke::new(
            2,
            RetouchStrokeKind::Burn {
                range: ToneRange::Midtones,
                exposure: 0.7,
            },
            vec![[0.75, 0.5]],
            0.1,
            0.5,
        ),
        RetouchStroke::new(
            3,
            RetouchStrokeKind::Sponge {
                saturate: true,
                flow: 0.8,
            },
            vec![[0.2, 0.2]],
            0.08,
            0.4,
        ),
        RetouchStroke::new(
            4,
            RetouchStrokeKind::CloneStamp {
                source_uv: [0.8, 0.2],
                opacity: 1.0,
            },
            vec![[0.2, 0.8]],
            0.08,
            0.8,
        ),
        RetouchStroke::new(
            5,
            RetouchStrokeKind::HealBrush {
                source_uv: [0.8, 0.8],
                opacity: 1.0,
            },
            vec![[0.35, 0.8]],
            0.08,
            0.5,
        ),
        RetouchStroke::new(
            6,
            RetouchStrokeKind::Paint {
                color_rgba: [0.1, 0.9, 0.2, 1.0],
                opacity: 0.9,
            },
            vec![[0.5, 0.15]],
            0.06,
            0.9,
        ),
        RetouchStroke::new(
            7,
            RetouchStrokeKind::Erase { opacity: 0.8 },
            vec![[0.9, 0.9]],
            0.06,
            0.8,
        ),
        RetouchStroke::new(
            8,
            RetouchStrokeKind::PatchTransfer {
                lasso_uv: vec![[0.55, 0.65], [0.7, 0.65], [0.7, 0.8], [0.55, 0.8]],
                target_offset_uv: [-0.35, 0.0],
                move_mode: false,
            },
            Vec::new(),
            0.0,
            0.0,
        ),
        RetouchStroke::new(
            9,
            RetouchStrokeKind::PatchTransfer {
                lasso_uv: vec![[0.6, 0.1], [0.72, 0.1], [0.72, 0.22], [0.6, 0.22]],
                target_offset_uv: [0.15, 0.1],
                move_mode: true,
            },
            Vec::new(),
            0.0,
            0.0,
        ),
    ];
    apply_retouch_strokes(&mut retouched, w, h, &strokes);
    // Dodge brightened left region; Burn darkened right region; Clone copied bright R to dark left.
    assert!(retouched[(32 * w + 13) as usize * 4 + 1] > base[(32 * w + 13) as usize * 4 + 1]);
    assert!(retouched[(32 * w + 48) as usize * 4] < base[(32 * w + 48) as usize * 4]);
    assert!(retouched[(51 * w + 13) as usize * 4] > base[(51 * w + 13) as usize * 4] + 80);
    assert!(retouched[(58 * w + 58) as usize * 4 + 3] < 200);

    // 4. All 5 procedural sky presets render distinct non-empty buffers and tints.
    let mut prev_first: Option<Vec<u8>> = None;
    for preset in BuiltinSkyPreset::ALL {
        let spec = SkyReplacementSpec {
            builtin_sky: preset,
            foreground_match: 0.6,
            temperature_shift: 0.15,
            brightness: 0.1,
            ..Default::default()
        };
        let res = render_sky_replacement_layer(&spec, w, h, None);
        assert_eq!(res.rgba8.len(), (w * h * 4) as usize);
        assert!(res.foreground_match_strength > 0.5);
        if let Some(prev) = &prev_first {
            assert_ne!(prev, &res.rgba8, "preset {preset:?} should look distinct");
        }
        prev_first = Some(res.rgba8);
    }

    // 5. End-to-end ComposeRenderer with SkyReplacement + Adjustment + Liquify
    let mut doc = ComposeDocument {
        liquify: mesh,
        ..Default::default()
    };
    doc.layers.push(ComposeLayer {
        id: "sky_1".to_owned(),
        name: "Golden Sky".to_owned(),
        kind: ComposeLayerKind::SkyReplacement(SkyReplacementSpec {
            builtin_sky: BuiltinSkyPreset::GoldenSunset,
            foreground_match: 0.7,
            ..Default::default()
        }),
        ..Default::default()
    });
    doc.layers.push(ComposeLayer {
        id: "adj_1".to_owned(),
        name: "Contrast".to_owned(),
        kind: ComposeLayerKind::Adjustment(ComposeAdjustment::BrightnessContrast {
            brightness: 0.05,
            contrast: 0.2,
        }),
        ..Default::default()
    });
    let mut renderer = ComposeRenderer::new();
    let out = renderer.render_document(&doc, &base, w, h, None);
    assert_eq!(out.rgba8.len(), (w * h * 4) as usize);
    assert_eq!(out.merged_rgb8.len(), (w * h * 3) as usize);
    assert_ne!(out.rgba8, base);
}

#[test]
fn compose_text_shape_and_psd_layer_extraction_produce_valid_buffers() {
    let (w, h) = (128u32, 96u32);
    let base = vec![96u8; (w * h * 4) as usize];

    // 1. Vector shapes: Rectangle, Ellipse, Line
    for shape in [
        VectorShapeKind::Rectangle {
            corner_radius_uv: 0.06,
        },
        VectorShapeKind::Ellipse,
        VectorShapeKind::Line {
            thickness_px: 4.0,
            start_uv: [0.15, 0.5],
            end_uv: [0.85, 0.5],
        },
    ] {
        let rgba = render_shape_layer(
            &shape,
            [0.2, 0.6, 0.9, 0.85],
            [1.0, 1.0, 1.0, 1.0],
            2.0,
            w,
            h,
        );
        assert_eq!(rgba.len(), (w * h * 4) as usize);
        assert!(
            rgba.as_chunks::<4>().0.iter().any(|px| px[3] > 200),
            "shape {shape:?} should rasterize visible opaque pixels"
        );
        assert!(
            rgba.as_chunks::<4>().0.iter().any(|px| px[3] == 0),
            "shape {shape:?} should leave transparent margins"
        );
    }

    // 2. Multi-line typography with stroke + shadow covering full ASCII subset
    let text_spec = TextLayerSpec {
        text: "RAWr 2026!\nStudio: a-z #1".to_owned(),
        font_size_px: 18.0,
        color_rgba: [1.0, 0.95, 0.9, 1.0],
        align: TextAlign::Center,
        letter_spacing: 1.0,
        stroke_width_px: 1.5,
        stroke_color_rgba: [0.05, 0.05, 0.08, 1.0],
        shadow_offset_px: [2.0, 2.0],
        shadow_color_rgba: [0.0, 0.0, 0.0, 0.6],
        ..Default::default()
    };
    let text_rgba = render_text_layer(&text_spec, w, h);
    assert_eq!(text_rgba.len(), (w * h * 4) as usize);
    let visible_px = text_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[3] > 180)
        .count();
    assert!(
        visible_px > 100,
        "rendered text should contain >100 opaque glyph pixels, got {visible_px}"
    );

    // Verify all printable ASCII glyphs 33..=126 resolve and outline cleanly in the TTF font.
    let resolved_font = resolve_text_font("Sans", false, false);
    for code in 33u8..=126u8 {
        let ch = code as char;
        let gid = resolved_font.font.glyph_id(ch);
        assert_ne!(
            gid,
            GlyphId(0),
            "ASCII glyph '{ch}' ({code}) must exist in loaded TTF font"
        );
    }

    // 3. Multi-layer PSD layer extraction
    let mut doc = ComposeDocument::default();
    doc.layers.push(ComposeLayer {
        id: "shape_layer".to_owned(),
        name: "Accent Frame".to_owned(),
        blend_mode: BlendMode::Screen,
        opacity: 0.75,
        mask: Some(ComposeLayerMask::solid(32, 24, 200)),
        kind: ComposeLayerKind::Shape {
            kind: VectorShapeKind::Rectangle {
                corner_radius_uv: 0.04,
            },
            fill_rgba: [0.0, 0.0, 0.0, 0.0],
            stroke_rgba: [1.0, 1.0, 1.0, 1.0],
            stroke_width_px: 3.0,
        },
        ..Default::default()
    });
    doc.layers.push(ComposeLayer {
        id: "text_layer".to_owned(),
        name: "Watermark".to_owned(),
        blend_mode: BlendMode::Overlay,
        opacity: 0.9,
        kind: ComposeLayerKind::Text(text_spec),
        ..Default::default()
    });

    let mut renderer = ComposeRenderer::new();
    let (out_w, out_h, psd_layers, merged_rgb8) = renderer.render_layers_for_psd(&doc, &base, w, h);
    assert_eq!((out_w, out_h), (w, h));
    assert_eq!(psd_layers.len(), 3);
    assert_eq!(merged_rgb8.len(), (w * h * 3) as usize);

    assert_eq!(psd_layers[0].name, "RAW Base");
    assert_eq!(psd_layers[0].blend_mode_key, *b"norm");
    assert_eq!(psd_layers[0].rgba8.len(), (w * h * 4) as usize);
    assert!(psd_layers[0].mask_r8.is_none());

    assert_eq!(psd_layers[1].name, "Accent Frame");
    assert_eq!(psd_layers[1].blend_mode_key, *b"scrn");
    assert_eq!(psd_layers[1].rgba8.len(), (w * h * 4) as usize);
    assert_eq!(
        psd_layers[1].mask_r8.as_ref().map(Vec::len),
        Some((w * h) as usize),
        "PSD mask must be resampled cleanly to full canvas dimensions"
    );

    assert_eq!(psd_layers[2].name, "Watermark");
    assert_eq!(psd_layers[2].blend_mode_key, *b"over");
    assert_eq!(psd_layers[2].rgba8.len(), (w * h * 4) as usize);
}

#[test]
fn compose_clipping_group_isolates_against_base_layer_not_opaque_canvas() {
    let (w, h) = (64u32, 64u32);
    // Opaque dark-green RAW Base canvas everywhere.
    let mut base = vec![0u8; (w * h * 4) as usize];
    for px in base.as_chunks_mut::<4>().0 {
        *px = [20, 120, 40, 255];
    }

    // Small centered ellipse (scale 0.5) on a transparent layer, followed by a
    // solid bright-blue layer AND an Invert adjustment BOTH clipped to the ellipse.
    let mut doc = ComposeDocument::default();
    doc.layers.push(ComposeLayer {
        id: "circle_base".to_owned(),
        name: "Circle Base".to_owned(),
        transform: LayerTransform {
            scale: [0.45, 0.45],
            ..Default::default()
        },
        kind: ComposeLayerKind::Shape {
            kind: VectorShapeKind::Ellipse,
            fill_rgba: [1.0, 0.0, 0.0, 1.0],
            stroke_rgba: [0.0, 0.0, 0.0, 0.0],
            stroke_width_px: 0.0,
        },
        ..Default::default()
    });
    doc.layers.push(ComposeLayer {
        id: "clipped_blue".to_owned(),
        name: "Clipped Blue".to_owned(),
        clip_to_below: true,
        kind: ComposeLayerKind::SolidFill {
            color_rgba: [0.0, 0.2, 1.0, 1.0],
        },
        ..Default::default()
    });

    let mut renderer = ComposeRenderer::new();
    let cpu_out = renderer.render_document(&doc, &base, w, h, None);

    // Corner pixel (4, 4) is OUTSIDE the ellipse -> MUST remain untouched RAW Base green!
    let corner_i = (4 * w + 4) as usize * 4;
    assert_eq!(
        &cpu_out.rgba8[corner_i..corner_i + 4],
        &[20, 120, 40, 255],
        "clipped layer must NOT bleed onto opaque RAW Base outside base layer alpha"
    );

    // Center pixel (32, 32) is INSIDE the ellipse -> MUST be clipped blue!
    let center_i = (32 * w + 32) as usize * 4;
    assert!(
        cpu_out.rgba8[center_i + 2] > 230 && cpu_out.rgba8[center_i] < 30,
        "clipped blue layer must paint inside ellipse center, got {:?}",
        &cpu_out.rgba8[center_i..center_i + 4]
    );

    // Also verify linked mask moves with layer transform (P0-9) and GPU ping-pong parity!
    let mut mask_left = vec![0u8; (w * h) as usize];
    for y in 0..h {
        for x in 0..(w / 2) {
            mask_left[(y * w + x) as usize] = 255;
        }
    }
    let mut mask_doc = ComposeDocument::default();
    mask_doc.layers.push(ComposeLayer {
        id: "shifted_masked".to_owned(),
        name: "Shifted Masked".to_owned(),
        transform: LayerTransform {
            offset_uv: [0.25, 0.0],
            ..Default::default()
        },
        mask: Some(ComposeLayerMask {
            develop_id: None,
            width: w,
            height: h,
            inverted: false,
            feather_px: 0.0,
            alpha_r8: Arc::new(mask_left.clone()),
        }),
        mask_linked: true,
        kind: ComposeLayerKind::SolidFill {
            color_rgba: [1.0, 0.0, 0.0, 1.0],
        },
        ..Default::default()
    });
    let linked_out = renderer.render_document(&mask_doc, &base, w, h, None);
    // At u = 0.625 (x = 40), dst_u > 0.5 (unlinked mask would be 0),
    // but src_u = 0.625 - 0.25 = 0.375 < 0.5 -> linked mask is 255 -> red!
    let p_mid_right = (32 * w + 40) as usize * 4;
    assert!(
        linked_out.rgba8[p_mid_right] > 220,
        "linked mask must follow layer offset, got {:?}",
        &linked_out.rgba8[p_mid_right..p_mid_right + 4]
    );

    // Unlinked mask stays anchored to canvas left half (x = 40 stays RAW Base green).
    mask_doc.layers[1].mask_linked = false;
    let unlinked_out = renderer.render_document(&mask_doc, &base, w, h, None);
    assert_eq!(
        &unlinked_out.rgba8[p_mid_right..p_mid_right + 4],
        &[20, 120, 40, 255],
        "unlinked mask must remain anchored in canvas space"
    );

    // Verify GPU ping-pong multi-layer path matches CPU reference if an adapter is available.
    if let Some(gpu) = crate::tests::require_headless_gpu() {
        let gpu_out = renderer.render_document(&doc, &base, w, h, Some((&gpu.device, &gpu.queue)));
        let max_diff = gpu_out
            .rgba8
            .iter()
            .zip(cpu_out.rgba8.iter())
            .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs())
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 2,
            "GPU ping-pong clipping group mismatch vs CPU: {max_diff}"
        );
        renderer.release_gpu();
        assert!(!renderer.is_gpu_initialized());
    }
}

#[test]
fn compose_layer_effects_fill_opacity_and_blend_if_work_end_to_end() {
    use rawr_core::{
        ColorOverlayEffect, DropShadowEffect, InnerGlowEffect, OuterGlowEffect, StrokeEffect,
    };

    let (w, h) = (64u32, 64u32);
    // Horizontal luminance ramp background (black on left -> white on right).
    let mut bg = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let v = ((x as f32 / (w - 1) as f32) * 255.0).round() as u8;
            let p = (y * w + x) as usize * 4;
            bg[p] = v;
            bg[p + 1] = v;
            bg[p + 2] = v;
            bg[p + 3] = 255;
        }
    }

    // Centered solid white square [20..44) x [20..44) on transparent layer.
    let mut sq = vec![0u8; (w * h * 4) as usize];
    for y in 20..44 {
        for x in 20..44 {
            let p = (y * w + x) as usize * 4;
            sq[p..p + 4].copy_from_slice(&[240, 240, 240, 255]);
        }
    }

    // 1. Fill Opacity = 0.0 with DropShadow + OuterGlow + Stroke MUST keep effects visible
    //    while making the interior fill transparent!
    let effects = LayerEffects {
        drop_shadow: DropShadowEffect {
            enabled: true,
            color_rgba: [0.0, 0.0, 0.0, 1.0],
            offset_px: [5.0, 5.0],
            blur_px: 2.0,
            spread_px: 0.0,
            opacity: 0.9,
        },
        outer_glow: OuterGlowEffect {
            enabled: true,
            color_rgba: [1.0, 0.9, 0.0, 1.0],
            blur_px: 3.0,
            spread_px: 1.0,
            opacity: 0.8,
        },
        inner_glow: InnerGlowEffect::default(),
        stroke: StrokeEffect {
            enabled: true,
            color_rgba: [1.0, 0.0, 0.0, 1.0],
            width_px: 2.0,
            opacity: 1.0,
        },
        color_overlay: ColorOverlayEffect::default(),
    };
    let styled_zero_fill = apply_layer_effects(&sq, w, h, &effects, 0.0);
    // Just outside top edge (x = 32, y = 19): Stroke should be bright red & opaque!
    let stroke_px = (19 * w + 32) as usize * 4;
    assert!(
        styled_zero_fill[stroke_px] > 200 && styled_zero_fill[stroke_px + 3] > 200,
        "stroke must remain fully visible at fill_opacity=0.0, got {:?}",
        &styled_zero_fill[stroke_px..stroke_px + 4]
    );
    // Far center interior (x = 32, y = 32): interior body alpha is 0, only shifted shadow/glow behind!
    // Specifically with ColorOverlay + InnerGlow at fill_opacity = 1.0:
    let effects_inner = LayerEffects {
        inner_glow: InnerGlowEffect {
            enabled: true,
            color_rgba: [0.0, 1.0, 1.0, 1.0],
            blur_px: 3.0,
            opacity: 0.9,
        },
        color_overlay: ColorOverlayEffect {
            enabled: true,
            color_rgba: [0.0, 0.0, 1.0, 1.0],
            opacity: 1.0,
        },
        ..Default::default()
    };
    let styled_inner = apply_layer_effects(&sq, w, h, &effects_inner, 1.0);
    let center_p = (32 * w + 32) as usize * 4;
    assert!(
        styled_inner[center_p + 2] > 230 && styled_inner[center_p] < 20,
        "ColorOverlay should tint interior blue, got {:?}",
        &styled_inner[center_p..center_p + 4]
    );
    // Inner edge pixel (x = 20, y = 32) gets cyan InnerGlow (green channel lifted inside edge).
    let edge_p = (32 * w + 20) as usize * 4;
    assert!(
        styled_inner[edge_p + 1] > styled_inner[center_p + 1] + 20,
        "InnerGlow should illuminate inner boundary"
    );
    // Outside square (x = 5, y = 5) remains transparent.
    assert_eq!(styled_inner[(5 * w + 5) as usize * 4 + 3], 0);

    // 2. Blend-If underlying white ramp hides red overlay on bright right half of `bg`.
    let bif = BlendIfSettings {
        channel: BlendIfChannel::Gray,
        this_black: [0.0, 0.0],
        this_white: [1.0, 1.0],
        underlying_black: [0.0, 0.0],
        underlying_white: [0.4, 0.6],
    };
    let mut doc = ComposeDocument::default();
    doc.layers.push(ComposeLayer {
        id: "bif_red".to_owned(),
        name: "Shadow Red".to_owned(),
        blend_if: bif,
        kind: ComposeLayerKind::SolidFill {
            color_rgba: [1.0, 0.0, 0.0, 1.0],
        },
        ..Default::default()
    });
    let mut renderer = ComposeRenderer::new();
    let bif_cpu = renderer.render_document(&doc, &bg, w, h, None);
    // Left side (dark bg < 0.4): fully red!
    let left_p = (32 * w + 6) as usize * 4;
    assert!(bif_cpu.rgba8[left_p] > 240 && bif_cpu.rgba8[left_p + 1] < 15);
    // Right side (bright bg > 0.6): untouched bright gray bg!
    let right_p = (32 * w + 58) as usize * 4;
    assert_eq!(
        &bif_cpu.rgba8[right_p..right_p + 3],
        &bg[right_p..right_p + 3]
    );

    // Verify Blend-If GPU parity if adapter available.
    if let Some(gpu) = crate::tests::require_headless_gpu() {
        let bif_gpu = renderer.render_document(&doc, &bg, w, h, Some((&gpu.device, &gpu.queue)));
        let max_diff = bif_gpu
            .rgba8
            .iter()
            .zip(bif_cpu.rgba8.iter())
            .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs())
            .max()
            .unwrap_or(0);
        assert!(max_diff <= 2, "GPU vs CPU Blend-If mismatch: {max_diff}");
        renderer.release_gpu();
    }

    // 3. Layer Groups: pass-through vs isolated vs hidden group visibility inheritance.
    let mut grp_doc = ComposeDocument::default();
    grp_doc.layers.push(ComposeLayer {
        id: "grp_1".to_owned(),
        name: "Adjustments".to_owned(),
        kind: ComposeLayerKind::Group {
            pass_through: true,
            expanded: true,
        },
        ..Default::default()
    });
    grp_doc.layers.push(ComposeLayer {
        id: "child_inv".to_owned(),
        name: "Child Invert".to_owned(),
        parent_group_id: Some("grp_1".to_owned()),
        kind: ComposeLayerKind::Adjustment(ComposeAdjustment::Invert),
        ..Default::default()
    });
    let pass_out = renderer.render_document(&grp_doc, &bg, w, h, None);
    // Pass-through group allows Invert adjustment to invert bg (left dark -> bright!).
    assert!(pass_out.rgba8[left_p] > 200);

    // Non-pass-through isolated group does NOT invert underlying bg (nothing inside group below Invert).
    grp_doc.layers[1].kind = ComposeLayerKind::Group {
        pass_through: false,
        expanded: true,
    };
    let iso_out = renderer.render_document(&grp_doc, &bg, w, h, None);
    assert_eq!(&iso_out.rgba8[left_p..left_p + 3], &bg[left_p..left_p + 3]);

    // Hidden group skips children completely.
    grp_doc.layers[1].kind = ComposeLayerKind::Group {
        pass_through: true,
        expanded: true,
    };
    grp_doc.layers[1].visible = false;
    let hidden_out = renderer.render_document(&grp_doc, &bg, w, h, None);
    assert_eq!(hidden_out.rgba8, bg);
}

#[test]
fn compose_all_new_adjustments_frequency_separation_and_bucket_fill() {
    use rawr_core::GradientStop;

    let (w, h) = (48u32, 48u32);
    let mut img = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) as usize * 4;
            img[p] = ((x * 5) % 256) as u8;
            img[p + 1] = ((y * 5) % 256) as u8;
            img[p + 2] = (((x + y) * 3) % 256) as u8;
            img[p + 3] = 255;
        }
    }

    // Write a tiny valid 2x2x2 inverting .cube LUT file in temp dir for ColorLookup3D test.
    let lut_path =
        std::env::temp_dir().join(format!("rawr_compose_lut_test_{}.cube", std::process::id()));
    let cube_src = "\
TITLE \"InvertTest\"
LUT_3D_SIZE 2
0.0 0.0 1.0
1.0 0.0 1.0
0.0 1.0 1.0
1.0 1.0 1.0
0.0 0.0 0.0
1.0 0.0 0.0
0.0 1.0 0.0
1.0 1.0 0.0
";
    fs::write(&lut_path, cube_src).expect("write temp .cube LUT");

    let adjustments = vec![
        ComposeAdjustment::Curves {
            rgb: vec![[0.0, 0.0], [0.5, 0.72], [1.0, 1.0]],
            red: vec![[0.0, 0.0], [1.0, 0.9]],
            green: vec![],
            blue: vec![],
        },
        ComposeAdjustment::Exposure {
            exposure_ev: 0.75,
            offset: 0.02,
            gamma: 1.1,
        },
        ComposeAdjustment::Vibrance {
            vibrance: 0.65,
            saturation: 0.15,
        },
        ComposeAdjustment::GradientMap {
            stops: vec![
                GradientStop {
                    pos: 1.0,
                    rgba: [1.0, 0.9, 0.3, 1.0],
                },
                GradientStop {
                    pos: 0.0,
                    rgba: [0.05, 0.1, 0.4, 1.0],
                },
            ],
        },
        ComposeAdjustment::ColorLookup3D {
            lut_path: Some(lut_path.clone()),
            intensity: 0.8,
        },
        ComposeAdjustment::ChannelMixer {
            monochrome: true,
            red_out: [0.4, 0.4, 0.2],
            green_out: [0.0, 1.0, 0.0],
            blue_out: [0.0, 0.0, 1.0],
        },
        ComposeAdjustment::PhotoFilter {
            color_rgb: [1.0, 0.55, 0.1],
            density: 0.5,
            preserve_luminosity: true,
        },
        ComposeAdjustment::Threshold { level: 128 },
        ComposeAdjustment::Posterize { levels: 4 },
    ];

    for adj in &adjustments {
        let mut buf = img.clone();
        apply_compose_adjustment(&mut buf, w, h, adj);
        assert_ne!(buf, img, "adjustment {:?} should modify image", adj.label());
        // Alpha preserved everywhere.
        assert!(buf.as_chunks::<4>().0.iter().all(|px| px[3] == 255));
    }

    // Verify Threshold produces strictly 0 or 255 RGB values.
    let mut thr_buf = img.clone();
    apply_compose_adjustment(
        &mut thr_buf,
        w,
        h,
        &ComposeAdjustment::Threshold { level: 120 },
    );
    assert!(
        thr_buf
            .as_chunks::<4>()
            .0
            .iter()
            .all(|px| (px[0] == 0 || px[0] == 255) && px[0] == px[1] && px[1] == px[2])
    );

    // Verify Posterize(4) produces only {0, 85, 170, 255}.
    let mut post_buf = img.clone();
    apply_compose_adjustment(
        &mut post_buf,
        w,
        h,
        &ComposeAdjustment::Posterize { levels: 4 },
    );
    assert!(
        post_buf
            .as_chunks::<4>()
            .0
            .iter()
            .all(|px| [0u8, 85, 170, 255].contains(&px[0]))
    );

    let _ = fs::remove_file(&lut_path);

    // Frequency Separation: Low + High (LinearLight) must mathematically reconstruct original!
    let (low_layer, high_layer) = build_frequency_separation_layers(&img, w, h, 3.0, false);
    assert_eq!(low_layer.blend_mode, BlendMode::Normal);
    assert_eq!(high_layer.blend_mode, BlendMode::LinearLight);
    let fs_doc = ComposeDocument {
        layers: vec![low_layer, high_layer],
        ..Default::default()
    };
    let mut renderer = ComposeRenderer::new();
    let recon = renderer.render_document(&fs_doc, &img, w, h, None);
    let max_recon_err = recon
        .rgba8
        .iter()
        .zip(img.iter())
        .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs())
        .max()
        .unwrap_or(0);
    assert!(
        max_recon_err <= 3,
        "Frequency Separation LinearLight reconstruction error too large: {max_recon_err}"
    );

    // Paint Bucket flood fill (contiguous + selection clipped).
    let mut bucket_img = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) as usize * 4;
            if x == 24 {
                bucket_img[p..p + 4].copy_from_slice(&[0, 0, 0, 255]); // vertical barrier
            } else {
                bucket_img[p..p + 4].copy_from_slice(&[200, 200, 200, 255]);
            }
        }
    }
    flood_fill_rgba8(
        &mut bucket_img,
        w,
        h,
        [0.2, 0.5],
        [255, 20, 40, 255],
        0.1,
        true,
        None,
    );
    assert_eq!(
        &bucket_img[(24 * w + 10) as usize * 4..(24 * w + 10) as usize * 4 + 4],
        &[255, 20, 40, 255]
    );
    assert_eq!(
        &bucket_img[(24 * w + 36) as usize * 4..(24 * w + 36) as usize * 4 + 4],
        &[200, 200, 200, 255],
        "contiguous flood fill must not cross barrier"
    );

    // BlurBrush, SharpenBrush, SmudgeBrush + selection clipping.
    let mut brush_img = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) as usize * 4;
            let v = if x < 24 { 240 } else { 20 };
            brush_img[p..p + 4].copy_from_slice(&[v, 100, 255 - v, 255]);
        }
    }
    let orig_brush = brush_img.clone();
    let brush_strokes = vec![
        RetouchStroke::new(
            10,
            RetouchStrokeKind::BlurBrush { strength: 0.9 },
            vec![[0.5, 0.25]],
            0.15,
            0.6,
        ),
        RetouchStroke::new(
            11,
            RetouchStrokeKind::SharpenBrush { strength: 0.9 },
            vec![[0.5, 0.5]],
            0.15,
            0.6,
        ),
        RetouchStroke::new(
            12,
            RetouchStrokeKind::SmudgeBrush { strength: 0.85 },
            vec![[0.35, 0.75], [0.65, 0.75]],
            0.12,
            0.5,
        ),
    ];
    apply_retouch_strokes_ex(&mut brush_img, w, h, &brush_strokes, None, None);
    assert_ne!(brush_img, orig_brush);
    // Smudge dragged bright white/red from left (x < 24) across boundary into dark right at y=36!
    assert!(
        brush_img[(36 * w + 26) as usize * 4] > orig_brush[(36 * w + 26) as usize * 4] + 30,
        "SmudgeBrush should carry bright left pixels rightward across seam"
    );

    // Canvas Crop & Straighten changes output dimensions cleanly.
    let crop_doc = ComposeDocument {
        canvas: CanvasCropSpec {
            crop_uv: Some([0.25, 0.25, 0.75, 0.75]),
            straighten_deg: 2.0,
            canvas_size_override: None,
            guides_h: vec![0.5],
            guides_v: vec![0.5],
            snap_to_guides: true,
        },
        ..Default::default()
    };
    let cropped = renderer.render_document(&crop_doc, &img, w, h, None);
    assert_eq!((cropped.width, cropped.height), (24, 24));
    assert_eq!(cropped.rgba8.len(), 24 * 24 * 4);
}

#[test]
fn compose_unicode_ttf_text_bezier_path_and_marquee_color_range_refine() {
    use rawr_core::{BezierAnchor, VectorPath};

    let (w, h) = (160u32, 96u32);

    // 1. Real TTF/OTF Unicode typography (© é ü ñ — ™) + Bold / Italic / Mono / Serif
    let unicode_spec = TextLayerSpec {
        text: "Café ©2026\nÜber — Niño™".to_owned(),
        font_size_px: 22.0,
        color_rgba: [1.0, 1.0, 1.0, 1.0],
        align: TextAlign::Center,
        letter_spacing: 0.5,
        stroke_width_px: 1.0,
        stroke_color_rgba: [0.0, 0.0, 0.0, 1.0],
        shadow_offset_px: [2.0, 2.0],
        shadow_color_rgba: [0.0, 0.0, 0.0, 0.5],
        font_family: "Sans".to_owned(),
        bold: true,
        italic: true,
    };
    let text_rgba = render_text_layer(&unicode_spec, w, h);
    let opaque_count = text_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[3] > 180)
        .count();
    assert!(
        opaque_count > 300,
        "Unicode TTF text must render crisp filled glyphs, got only {opaque_count} opaque px"
    );
    // Verify Serif & Mono families also render cleanly.
    let mono_rgba = render_text_layer(
        &TextLayerSpec {
            text: "0123 ©".to_owned(),
            font_family: "Mono".to_owned(),
            font_size_px: 20.0,
            ..Default::default()
        },
        w,
        h,
    );
    assert!(mono_rgba.as_chunks::<4>().0.iter().any(|px| px[3] > 200));

    // 2. Exact Rectangle full-bounds geometry (P0-10) & CustomPath cubic Bezier fill + stroke
    let full_rect = render_shape_layer(
        &VectorShapeKind::Rectangle {
            corner_radius_uv: 0.0,
        },
        [0.9, 0.3, 0.2, 1.0],
        [0.0, 0.0, 0.0, 0.0],
        0.0,
        64,
        64,
    );
    // Pixel (1, 1) near border MUST be opaque (no 20% shrink!).
    assert!(
        full_rect[(64 + 1) * 4 + 3] > 200,
        "Rectangle must fill 100% of layer bounds (P0-10)"
    );

    let bezier = VectorPath {
        anchors: vec![
            BezierAnchor {
                pos_uv: [0.2, 0.2],
                in_handle_uv: [0.2, 0.2],
                out_handle_uv: [0.5, 0.05],
            },
            BezierAnchor {
                pos_uv: [0.8, 0.2],
                in_handle_uv: [0.5, 0.05],
                out_handle_uv: [0.9, 0.5],
            },
            BezierAnchor::corner([0.5, 0.85]),
        ],
        closed: true,
    };
    let path_rgba = render_shape_layer(
        &VectorShapeKind::CustomPath(bezier),
        [0.2, 0.8, 0.4, 1.0],
        [1.0, 1.0, 1.0, 1.0],
        3.0,
        64,
        64,
    );
    // Interior center (32, 32) is filled green; far corner (2, 2) is transparent.
    assert!(path_rgba[(32 * 64 + 32) * 4 + 1] > 180);
    assert_eq!(path_rgba[(2 * 64 + 2) * 4 + 3], 0);

    // 3. Pro Selection Suite: rect marquee, ellipse marquee, color range, refine_edge,
    //    decontaminate_edges, transform.
    let rect_sel = SelectionState::from_rect_marquee(64, 64, [0.25, 0.25, 0.75, 0.75], 1.5);
    assert_eq!(rect_sel.alpha_r8[32 * 64 + 32], 255);
    assert_eq!(rect_sel.alpha_r8[2 * 64 + 2], 0);

    let mut ell_sel = SelectionState::from_ellipse_marquee(64, 64, [0.2, 0.2, 0.8, 0.8], 0.0);
    assert_eq!(ell_sel.alpha_r8[32 * 64 + 32], 255);
    assert_eq!(ell_sel.alpha_r8[14 * 64 + 14], 0);

    ell_sel.refine_edge(1.5, 2.0, 0.6, 2);
    assert!(ell_sel.alpha_r8[32 * 64 + 32] > 240);

    let moved_sel = ell_sel.transform(&LayerTransform {
        offset_uv: [0.25, 0.0],
        ..Default::default()
    });
    assert!(moved_sel.alpha_r8[32 * 64 + 48] > 200);
    assert!(moved_sel.alpha_r8[32 * 64 + 10] < 20);

    // Color Range + Decontaminate Edges on green-screen fringe cutout.
    let mut cutout = vec![0u8; 64 * 64 * 4];
    let mut mask = SelectionState::empty(64, 64);
    for y in 0..64usize {
        for x in 0..64usize {
            let p = (y * 64 + x) * 4;
            if x < 30 {
                // Clean red foreground
                cutout[p..p + 4].copy_from_slice(&[230, 30, 30, 255]);
                mask.alpha_r8[y * 64 + x] = 255;
            } else if x == 30 {
                // Semi-transparent fringe polluted by green spill
                cutout[p..p + 4].copy_from_slice(&[90, 200, 60, 255]);
                mask.alpha_r8[y * 64 + x] = 110;
            } else {
                // Green screen background
                cutout[p..p + 4].copy_from_slice(&[20, 220, 30, 255]);
                mask.alpha_r8[y * 64 + x] = 0;
            }
        }
    }
    let color_sel = SelectionState::from_color_range(&cutout, 64, 64, [230, 30, 30], 0.25);
    assert_eq!(color_sel.alpha_r8[32 * 64 + 10], 255);
    assert_eq!(color_sel.alpha_r8[32 * 64 + 50], 0);

    let fringe_before_r = cutout[(32 * 64 + 30) * 4];
    let fringe_before_g = cutout[(32 * 64 + 30) * 4 + 1];
    SelectionState::decontaminate_edges(&mut cutout, 64, 64, &mask, 1.0);
    assert!(
        cutout[(32 * 64 + 30) * 4] > fringe_before_r + 30
            && cutout[(32 * 64 + 30) * 4 + 1] < fringe_before_g - 30,
        "decontaminate_edges should push red foreground onto green-spilled fringe"
    );

    // 4. PSD extraction emits clipping, fill_opacity, and Sky foreground harmonization layer!
    let mut psd_doc = ComposeDocument::default();
    psd_doc.layers.push(ComposeLayer {
        id: "sky_psd".to_owned(),
        name: "Sunset Sky".to_owned(),
        fill_opacity: 0.75,
        clip_to_below: false,
        kind: ComposeLayerKind::SkyReplacement(SkyReplacementSpec {
            builtin_sky: BuiltinSkyPreset::GoldenSunset,
            foreground_match: 0.65,
            ..Default::default()
        }),
        ..Default::default()
    });
    let mut renderer = ComposeRenderer::new();
    let (out_w, out_h, psd_layers, _) = renderer.render_layers_for_psd(&psd_doc, &cutout, 64, 64);
    assert_eq!((out_w, out_h), (64, 64));
    assert_eq!(
        psd_layers.len(),
        3,
        "SkyReplacement with foreground_match > 0.01 must emit extra clipped harmonization layer"
    );
    assert!(psd_layers[1].clipping);
    assert_eq!(psd_layers[1].blend_mode_key, BlendMode::Color.psd_key());
    assert_eq!(psd_layers[2].fill_opacity, f32_to_u8(0.75));
}

#[test]
fn retouch_stroke_selection_mask_clips_on_raw_base_and_transformed_layers() {
    let (w, h) = (64u32, 64u32);
    // Uniform mid-gray opaque RAW Base.
    let mut base = vec![0u8; (w * h * 4) as usize];
    for px in base.as_chunks_mut::<4>().0 {
        *px = [100, 100, 100, 255];
    }

    // Canvas-space selection mask: only the right half (x >= 32) is selected.
    let mut right_half_mask = ComposeLayerMask::solid(w, h, 0);
    {
        let alpha = right_half_mask.alpha_mut();
        for y in 0..h as usize {
            for x in 32..w as usize {
                alpha[y * w as usize + x] = 255;
            }
        }
    }
    right_half_mask.feather_px = 0.0;

    // 1. Paint stroke across the full horizontal center of RAW Base, clipped by right_half_mask.
    let mut raw_stroke = RetouchStroke::new(
        1,
        RetouchStrokeKind::Paint {
            color_rgba: [1.0, 0.0, 0.0, 1.0],
            opacity: 1.0,
        },
        vec![[0.15, 0.5], [0.85, 0.5]],
        0.12,
        1.0,
    );
    raw_stroke.selection_mask = Some(right_half_mask.clone());

    let mut doc = ComposeDocument::default();
    doc.retouch_strokes.push(raw_stroke);

    // Also verify scaled_for_resolution scales stroke.selection_mask.feather_px.
    let mut feather_doc = doc.clone();
    feather_doc.retouch_strokes[0]
        .selection_mask
        .as_mut()
        .unwrap()
        .feather_px = 3.0;
    let scaled_doc = feather_doc.scaled_for_resolution(2.0);
    assert!(
        (scaled_doc.retouch_strokes[0]
            .selection_mask
            .as_ref()
            .unwrap()
            .feather_px
            - 6.0)
            .abs()
            < 1e-4
    );

    let mut renderer = ComposeRenderer::new();
    let out = renderer.render_document(&doc, &base, w, h, None);
    // Inside selection (x=48, y=32): painted bright red.
    let p_in = (32 * w as usize + 48) * 4;
    assert!(
        out.rgba8[p_in] > 230 && out.rgba8[p_in + 1] < 20,
        "stroke inside selection_mask must paint red, got {:?}",
        &out.rgba8[p_in..p_in + 4]
    );
    // Outside selection (x=16, y=32): untouched mid-gray.
    let p_out = (32 * w as usize + 16) * 4;
    assert_eq!(
        &out.rgba8[p_out..p_out + 4],
        &[100, 100, 100, 255],
        "stroke outside selection_mask must be completely clipped"
    );

    // 2. Transformed PixelLayer (shifted +0.25 in X): canvas-space stroke & selection_mask
    //    must align in canvas coordinates!
    let mut xform_doc = ComposeDocument::default();
    xform_doc.layers.push(ComposeLayer {
        id: "shifted_px".to_owned(),
        name: "Shifted Paint".to_owned(),
        transform: LayerTransform {
            offset_uv: [0.25, 0.0],
            ..Default::default()
        },
        kind: ComposeLayerKind::PixelLayer {
            width: w,
            height: h,
            rgba8: Arc::new(vec![0u8; (w * h * 4) as usize]),
        },
        ..Default::default()
    });
    let mut layer_stroke = RetouchStroke::new(
        2,
        RetouchStrokeKind::Paint {
            color_rgba: [0.0, 0.0, 1.0, 1.0],
            opacity: 1.0,
        },
        vec![[0.35, 0.5], [0.80, 0.5]],
        0.10,
        1.0,
    );
    layer_stroke.target_layer_id = Some("shifted_px".to_owned());
    layer_stroke.selection_mask = Some(right_half_mask);
    xform_doc.retouch_strokes.push(layer_stroke);

    let out_xf = renderer.render_document(&xform_doc, &base, w, h, None);
    // Canvas x=48 (u=0.75, inside right-half selection & covered by shifted layer): blue!
    let xf_in = (32 * w as usize + 48) * 4;
    assert!(
        out_xf.rgba8[xf_in + 2] > 230 && out_xf.rgba8[xf_in] < 20,
        "transformed layer stroke inside canvas selection must be blue, got {:?}",
        &out_xf.rgba8[xf_in..xf_in + 4]
    );
    // Canvas x=24 (u=0.375, covered by stroke & shifted layer, but outside right-half selection):
    // must remain untouched RAW Base gray!
    let xf_out = (32 * w as usize + 24) * 4;
    assert_eq!(
        &out_xf.rgba8[xf_out..xf_out + 4],
        &[100, 100, 100, 255],
        "transformed layer stroke outside canvas selection must be clipped"
    );
}

#[test]
fn heal_brush_and_clone_stamp_on_blank_pixel_layer_produce_opaque_halo_free_pixels() {
    let (w, h) = (64u32, 64u32);
    // Bright uniform warm-white source image [240, 220, 200, 255] with a dark blemish at (44, 32)
    // on the right half so we can verify both CloneStamp and HealBrush onto a blank PixelLayer.
    let mut bg = vec![0u8; (w * h * 4) as usize];
    for px in bg.as_chunks_mut::<4>().0 {
        *px = [240, 220, 200, 255];
    }

    // 1. Soft CloneStamp onto a completely blank transparent PixelLayer with sample_all_layers.
    let mut clone_layer = vec![0u8; (w * h * 4) as usize];
    let mut clone_stroke = RetouchStroke::new(
        10,
        RetouchStrokeKind::CloneStamp {
            source_uv: [0.25, 0.5],
            opacity: 1.0,
        },
        vec![[0.5, 0.5]],
        0.20,
        0.0, // fully soft brush edge to test halo-free straight-alpha compositing!
    );
    clone_stroke.sample_all_layers = true;
    apply_retouch_strokes_ex(&mut clone_layer, w, h, &[clone_stroke], Some(&bg), None);

    let center = (32 * w as usize + 32) * 4;
    assert!(
        clone_layer[center + 3] > 240,
        "CloneStamp center on blank layer must be opaque, got alpha {}",
        clone_layer[center + 3]
    );
    // Check a soft-edge pixel where alpha is partial (e.g. 20..200): its straight RGB MUST
    // stay ~[240, 220, 200] with ZERO dark halo!
    let mut checked_soft_edge = false;
    for y in 0..h as usize {
        for x in 0..w as usize {
            let p = (y * w as usize + x) * 4;
            let a = clone_layer[p + 3];
            if (20..=200).contains(&a) {
                checked_soft_edge = true;
                assert!(
                    clone_layer[p] >= 235 && clone_layer[p + 1] >= 215 && clone_layer[p + 2] >= 195,
                    "CloneStamp soft edge at ({x},{y}) a={a} must be halo-free ~[240,220,200], got {:?}",
                    &clone_layer[p..p + 4]
                );
            }
        }
    }
    assert!(
        checked_soft_edge,
        "expected partial-alpha soft brush edge pixels on CloneStamp"
    );

    // 2. HealBrush onto a completely blank transparent PixelLayer with sample_all_layers.
    let mut heal_layer = vec![0u8; (w * h * 4) as usize];
    let mut heal_stroke = RetouchStroke::new(
        11,
        RetouchStrokeKind::HealBrush {
            source_uv: [0.25, 0.5],
            opacity: 1.0,
        },
        vec![[0.65, 0.5]],
        0.16,
        0.0, // soft edge
    );
    heal_stroke.sample_all_layers = true;
    apply_retouch_strokes_ex(&mut heal_layer, w, h, &[heal_stroke], Some(&bg), None);

    let heal_center = (32 * w as usize + 42) * 4;
    assert!(
        heal_layer[heal_center + 3] > 230,
        "HealBrush center on blank PixelLayer must write opaque alpha, got {}",
        heal_layer[heal_center + 3]
    );
    assert!(
        heal_layer[heal_center] >= 230
            && heal_layer[heal_center + 1] >= 210
            && heal_layer[heal_center + 2] >= 190,
        "HealBrush on blank PixelLayer must match underlying lighting ~[240,220,200], got {:?}",
        &heal_layer[heal_center..heal_center + 4]
    );
    // Soft edge of HealBrush must also be halo-free!
    let mut checked_heal_edge = false;
    for y in 0..h as usize {
        for x in 0..w as usize {
            let p = (y * w as usize + x) * 4;
            let a = heal_layer[p + 3];
            if (20..=200).contains(&a) {
                checked_heal_edge = true;
                assert!(
                    heal_layer[p] >= 230 && heal_layer[p + 1] >= 210 && heal_layer[p + 2] >= 190,
                    "HealBrush soft edge at ({x},{y}) a={a} must be halo-free, got {:?}",
                    &heal_layer[p..p + 4]
                );
            }
        }
    }
    assert!(
        checked_heal_edge,
        "expected partial-alpha soft brush edge pixels on HealBrush"
    );
}

#[test]
fn cropped_uv_roundtrip_and_psd_layers_respect_canvas_crop_and_group_z_order() {
    let (w, h) = (80u32, 60u32);
    let canvas = CanvasCropSpec {
        crop_uv: Some([0.2, 0.15, 0.8, 0.85]),
        straighten_deg: 12.5,
        canvas_size_override: None,
        ..Default::default()
    };

    // 1. Exact UV round-trip for cropped_uv_to_base_uv <-> base_uv_to_cropped_uv.
    for &[cu, cv] in &[[0.0, 0.0], [0.25, 0.75], [0.5, 0.5], [0.9, 0.1]] {
        let base_uv = cropped_uv_to_base_uv([cu, cv], w, h, &canvas);
        let back_uv = base_uv_to_cropped_uv(base_uv, w, h, &canvas);
        assert!(
            (back_uv[0] - cu).abs() < 1e-5 && (back_uv[1] - cv).abs() < 1e-5,
            "UV roundtrip mismatch for [{cu},{cv}]: base={base_uv:?}, back={back_uv:?}"
        );
    }
    // Identity canvas returns UV unchanged.
    let ident = CanvasCropSpec::default();
    assert_eq!(cropped_uv_to_base_uv([0.3, 0.7], w, h, &ident), [0.3, 0.7]);
    assert_eq!(base_uv_to_cropped_uv([0.3, 0.7], w, h, &ident), [0.3, 0.7]);

    // 2. Build a document where a Group sits BELOW a top-level Red layer, but the Group's
    //    Green child is appended AFTER the Red layer in `doc.layers`!
    //    True tree z-order (bottom-to-top) MUST be: RAW Base -> Green Child -> Top Red!
    let mut base = vec![0u8; (w * h * 4) as usize];
    for px in base.as_chunks_mut::<4>().0 {
        *px = [30, 30, 30, 255];
    }
    let mut doc = ComposeDocument {
        canvas: CanvasCropSpec {
            crop_uv: Some([0.25, 0.25, 0.75, 0.75]),
            straighten_deg: 0.0,
            canvas_size_override: None,
            ..Default::default()
        },
        ..Default::default()
    };
    doc.layers.push(ComposeLayer {
        id: "grp_bottom".to_owned(),
        name: "Bottom Group".to_owned(),
        kind: ComposeLayerKind::Group {
            pass_through: true,
            expanded: true,
        },
        ..Default::default()
    });
    doc.layers.push(ComposeLayer {
        id: "top_red".to_owned(),
        name: "Top Red".to_owned(),
        mask: Some(ComposeLayerMask::solid(w, h, 200)),
        kind: ComposeLayerKind::SolidFill {
            color_rgba: [1.0, 0.0, 0.0, 1.0],
        },
        ..Default::default()
    });
    doc.layers.push(ComposeLayer {
        id: "child_green".to_owned(),
        name: "Group Green Child".to_owned(),
        parent_group_id: Some("grp_bottom".to_owned()),
        kind: ComposeLayerKind::SolidFill {
            color_rgba: [0.0, 1.0, 0.0, 1.0],
        },
        ..Default::default()
    });

    // Verify shared tree order: [0 (RAW Base), 3 (Green Child), 1 (Bottom Group), 2 (Top Red)].
    let tree_order = compose_layer_tree_order_bottom_to_top(&doc.layers);
    assert_eq!(tree_order, vec![0, 3, 1, 2]);

    let mut renderer = ComposeRenderer::new();
    let uncropped = renderer.render_document_uncropped(&doc, &base, w, h, None);
    assert_eq!((uncropped.width, uncropped.height), (w, h));

    let cropped = renderer.render_document(&doc, &base, w, h, None);
    let (psd_w, psd_h, psd_layers, merged_rgb8) = renderer.render_layers_for_psd(&doc, &base, w, h);

    assert_eq!((psd_w, psd_h), (40, 30));
    assert_eq!((psd_w, psd_h), (cropped.width, cropped.height));
    assert_eq!(merged_rgb8.len(), (psd_w * psd_h * 3) as usize);
    assert_eq!(psd_layers.len(), 3);
    assert_eq!(psd_layers[0].name, "RAW Base");
    assert_eq!(
        psd_layers[1].name, "Group Green Child",
        "Group child must precede Top Red in PSD z-order (P1-1)"
    );
    assert_eq!(psd_layers[2].name, "Top Red");

    for l in &psd_layers {
        assert_eq!(
            l.rgba8.len(),
            (psd_w * psd_h * 4) as usize,
            "PSD layer '{}' must be cropped to {}x{}",
            l.name,
            psd_w,
            psd_h
        );
        if let Some(m) = l.mask_r8.as_ref() {
            assert_eq!(
                m.len(),
                (psd_w * psd_h) as usize,
                "PSD layer '{}' mask must be cropped to {}x{}",
                l.name,
                psd_w,
                psd_h
            );
        }
    }
}

#[test]
fn pass_through_group_with_opacity_and_mask_applies_inner_adjustment_layers() {
    let (w, h) = (64u32, 64u32);
    // Uniform dark gray RAW Base [60, 60, 60, 255]. Invert turns it into [195, 195, 195, 255].
    let mut base = vec![0u8; (w * h * 4) as usize];
    for px in base.as_chunks_mut::<4>().0 {
        *px = [60, 60, 60, 255];
    }

    // Mask revealing only the left half (x < 32).
    let mut left_mask = ComposeLayerMask::solid(w, h, 0);
    {
        let alpha = left_mask.alpha_mut();
        for y in 0..h as usize {
            for x in 0..32usize {
                alpha[y * w as usize + x] = 255;
            }
        }
    }

    let mut doc = ComposeDocument::default();
    doc.layers.push(ComposeLayer {
        id: "pt_grp".to_owned(),
        name: "Pass-Through Adj Group".to_owned(),
        opacity: 0.5,
        mask: Some(left_mask),
        kind: ComposeLayerKind::Group {
            pass_through: true,
            expanded: true,
        },
        ..Default::default()
    });
    doc.layers.push(ComposeLayer {
        id: "inner_invert".to_owned(),
        name: "Inner Invert".to_owned(),
        parent_group_id: Some("pt_grp".to_owned()),
        kind: ComposeLayerKind::Adjustment(ComposeAdjustment::Invert),
        ..Default::default()
    });

    let mut renderer = ComposeRenderer::new();
    let out = renderer.render_document(&doc, &base, w, h, None);

    // Left half (revealed by mask, 50% opacity): lerp(60, 195, 0.5) = 127..128!
    let p_left = (32 * w as usize + 16) * 4;
    assert!(
        (124..=131).contains(&out.rgba8[p_left]),
        "Pass-Through group at 50% opacity must apply inner Invert (~128), got {:?}",
        &out.rgba8[p_left..p_left + 4]
    );
    // Right half (masked out): untouched [60, 60, 60, 255]!
    let p_right = (32 * w as usize + 48) * 4;
    assert_eq!(
        &out.rgba8[p_right..p_right + 4],
        &[60, 60, 60, 255],
        "Pass-Through group masked-out half must remain untouched"
    );
}

#[test]
fn compose_renderer_layer_cache_reuses_unchanged_layers_and_blur_matches_exact() {
    let (w, h) = (96u32, 80u32);
    let mut base = vec![0u8; (w * h * 4) as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let p = (y * w as usize + x) * 4;
            base[p] = ((x * 2) % 256) as u8;
            base[p + 1] = ((y * 3) % 256) as u8;
            base[p + 2] = 120;
            base[p + 3] = 255;
        }
    }

    // Feathered half-canvas mask to verify feathered mask caching.
    let mut half_mask = ComposeLayerMask::solid(w, h, 0);
    {
        let alpha = half_mask.alpha_mut();
        for y in 0..h as usize {
            for x in 0..(w as usize / 2) {
                alpha[y * w as usize + x] = 255;
            }
        }
    }
    half_mask.feather_px = 4.0;

    let mut doc = ComposeDocument::default();
    doc.layers.push(ComposeLayer {
        id: "blurred_shape".to_owned(),
        name: "Blurred Shape".to_owned(),
        opacity: 0.9,
        mask: Some(half_mask),
        filters: vec![SmartFilter::GaussianBlur { radius_px: 3.0 }],
        kind: ComposeLayerKind::Shape {
            kind: VectorShapeKind::Ellipse,
            fill_rgba: [0.95, 0.25, 0.2, 1.0],
            stroke_rgba: [1.0, 1.0, 1.0, 1.0],
            stroke_width_px: 2.0,
        },
        ..Default::default()
    });
    doc.layers.push(ComposeLayer {
        id: "top_solid".to_owned(),
        name: "Top Solid".to_owned(),
        opacity: 0.25,
        kind: ComposeLayerKind::SolidFill {
            color_rgba: [0.1, 0.4, 0.9, 1.0],
        },
        ..Default::default()
    });

    let mut renderer = ComposeRenderer::new();
    assert_eq!(renderer.layer_cache_hits(), 0);
    assert_eq!(renderer.mask_cache_hits(), 0);

    // 1. First render populates per-layer raster cache + feathered mask cache.
    let out_first = renderer.render_document(&doc, &base, w, h, None);
    assert_eq!(out_first.merged_rgb8.len(), (w * h * 3) as usize);
    assert_eq!(renderer.layer_cache_hits(), 0);
    assert_eq!(renderer.mask_cache_hits(), 0);

    // 2. Render via `render_document_rgba8` with ONLY `top_solid.opacity` tweaked:
    //    both `blurred_shape` AND `top_solid` (content unchanged, only opacity changed!)
    //    AND the feathered mask MUST hit cache, while `merged_rgb8` is skipped!
    doc.layers[2].opacity = 0.65;
    let out_rgba_only = renderer.render_document_rgba8(&doc, &base, w, h, None);
    assert!(
        out_rgba_only.merged_rgb8.is_empty(),
        "render_document_rgba8 must skip allocating merged_rgb8"
    );
    assert!(
        renderer.layer_cache_hits() >= 2,
        "expected >= 2 layer cache hits on unchanged layers, got {}",
        renderer.layer_cache_hits()
    );
    assert!(
        renderer.mask_cache_hits() >= 1,
        "expected >= 1 feathered mask cache hit, got {}",
        renderer.mask_cache_hits()
    );
    assert_ne!(
        out_rgba_only.rgba8, out_first.rgba8,
        "tweaking top_solid opacity must still update composited output"
    );

    // Full `render_document` at the same state must match `render_document_rgba8` bit-for-bit.
    let out_full_same = renderer.render_document(&doc, &base, w, h, None);
    assert_eq!(out_full_same.rgba8, out_rgba_only.rgba8);
    assert_eq!(out_full_same.merged_rgb8.len(), (w * h * 3) as usize);

    // 3. Mutating a layer's content (`fill_rgba`) and mutating its feathered mask via
    //    `alpha_mut()` MUST cleanly invalidate their respective caches!
    let hits_before_edit = renderer.layer_cache_hits();
    let mask_hits_before_edit = renderer.mask_cache_hits();
    doc.layers[1].kind = ComposeLayerKind::Shape {
        kind: VectorShapeKind::Ellipse,
        fill_rgba: [0.1, 0.95, 0.2, 1.0],
        stroke_rgba: [1.0, 1.0, 1.0, 1.0],
        stroke_width_px: 2.0,
    };
    if let Some(m) = doc.layers[1].mask.as_mut() {
        m.alpha_mut().fill(255);
    }
    let out_edited = renderer.render_document_rgba8(&doc, &base, w, h, None);
    assert_ne!(
        out_edited.rgba8, out_rgba_only.rgba8,
        "mutating cached layer shape and mask must invalidate cache and re-render"
    );
    // `top_solid` still hit cache (+1), while `blurred_shape` and its mask missed!
    assert_eq!(renderer.layer_cache_hits(), hits_before_edit + 1);
    assert_eq!(renderer.mask_cache_hits(), mask_hits_before_edit);

    // 4. Verify in-place ping-pong `gaussian_blur_rgba_f32` invariants:
    //    (a) Uniform field is preserved exactly (zero boundary bias).
    let (bw, bh) = (73usize, 145usize); // deliberately non-multiple of 64 to exercise partial tiles + multiple bands!
    let mut uniform = vec![0u8; bw * bh * 4];
    for px in uniform.as_chunks_mut::<4>().0 {
        *px = [102, 153, 204, 255];
    }
    let blurred_uniform = gaussian_blur_rgba_f32(&uniform, bw, bh, 6.5, false);
    for px in &blurred_uniform {
        assert!((px[0] - 102.0 / 255.0).abs() < 1e-4);
        assert!((px[1] - 153.0 / 255.0).abs() < 1e-4);
        assert!((px[2] - 204.0 / 255.0).abs() < 1e-4);
        assert!((px[3] - 1.0).abs() < 1e-4);
    }

    //    (b) Centered impulse preserves total mass and 4-way mirror symmetry.
    let mut impulse = vec![0u8; bw * bh * 4];
    let cx = bw / 2;
    let cy = bh / 2;
    let c_idx = (cy * bw + cx) * 4;
    impulse[c_idx..c_idx + 4].copy_from_slice(&[255, 255, 255, 255]);
    let blurred_imp = gaussian_blur_rgba_f32(&impulse, bw, bh, 4.0, false);
    let mass: f64 = blurred_imp.iter().map(|p| f64::from(p[0])).sum();
    assert!(
        (mass - 1.0).abs() < 1e-3,
        "in-place Gaussian blur must conserve impulse mass (~1.0), got {mass}"
    );
    let center_val = blurred_imp[cy * bw + cx][0];
    assert!(center_val > 0.0 && center_val < 0.2);
    for d in 1..=8 {
        let left = blurred_imp[cy * bw + (cx - d)][0];
        let right = blurred_imp[cy * bw + (cx + d)][0];
        let up = blurred_imp[(cy - d) * bw + cx][0];
        let down = blurred_imp[(cy + d) * bw + cx][0];
        assert!(
            (left - right).abs() < 1e-5 && (up - down).abs() < 1e-5,
            "impulse blur must be symmetric at offset {d}: L={left} R={right} U={up} D={down}"
        );
        assert!(
            (left - up).abs() < 1e-5,
            "isotropic impulse blur must match horizontally & vertically at offset {d}: H={left} V={up}"
        );
    }

    //    (c) Direct exact match against naive reference 1D-separable box blur passes.
    let mut pattern = vec![0u8; bw * bh * 4];
    for y in 0..bh {
        for x in 0..bw {
            let p = (y * bw + x) * 4;
            pattern[p] = ((x * 13 + y * 7) % 256) as u8;
            pattern[p + 1] = ((x * 5 + y * 19) % 256) as u8;
            pattern[p + 2] = ((x * 23 + y * 3) % 256) as u8;
            pattern[p + 3] = 255;
        }
    }
    let sigma = 5.0f32;
    let fast_blurred = gaussian_blur_rgba_f32(&pattern, bw, bh, sigma, false);
    let boxes = boxes_for_gauss(sigma, 3);
    let mut ref_buf: Vec<[f32; 4]> = pattern
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| {
            [
                f32::from(p[0]) / 255.0,
                f32::from(p[1]) / 255.0,
                f32::from(p[2]) / 255.0,
                f32::from(p[3]) / 255.0,
            ]
        })
        .collect();
    for b_sz in boxes {
        let r = (b_sz - 1) / 2;
        if r == 0 {
            continue;
        }
        let denom = (2 * r + 1) as f32;
        let mut h_out = vec![[0.0f32; 4]; bw * bh];
        for y in 0..bh {
            for x in 0..bw {
                let mut sum = [0.0f32; 4];
                for dx in -(r as isize)..=(r as isize) {
                    let sx = (x as isize + dx).clamp(0, bw as isize - 1) as usize;
                    let px = ref_buf[y * bw + sx];
                    for c in 0..4 {
                        sum[c] += px[c];
                    }
                }
                h_out[y * bw + x] = [
                    sum[0] / denom,
                    sum[1] / denom,
                    sum[2] / denom,
                    sum[3] / denom,
                ];
            }
        }
        let mut v_out = vec![[0.0f32; 4]; bw * bh];
        for y in 0..bh {
            for x in 0..bw {
                let mut sum = [0.0f32; 4];
                for dy in -(r as isize)..=(r as isize) {
                    let sy = (y as isize + dy).clamp(0, bh as isize - 1) as usize;
                    let px = h_out[sy * bw + x];
                    for c in 0..4 {
                        sum[c] += px[c];
                    }
                }
                v_out[y * bw + x] = [
                    sum[0] / denom,
                    sum[1] / denom,
                    sum[2] / denom,
                    sum[3] / denom,
                ];
            }
        }
        ref_buf = v_out;
    }
    let max_blur_err = fast_blurred
        .iter()
        .zip(ref_buf.iter())
        .flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs()))
        .fold(0.0f32, f32::max);
    assert!(
        max_blur_err < 1e-4,
        "in-place ping-pong Gaussian blur must match naive reference exactly, max_err={max_blur_err}"
    );

    // 5. Verify `clear_image_cache()` clears per-layer caches cleanly.
    renderer.clear_image_cache();
    let hits_after_clear = renderer.layer_cache_hits();
    let _ = renderer.render_document_rgba8(&doc, &base, w, h, None);
    assert_eq!(
        renderer.layer_cache_hits(),
        hits_after_clear,
        "clear_image_cache must flush per-layer raster cache"
    );

    // 6. Verify `bump_base_revision()` invalidates SmartRawBase cache on in-place edits
    //    and turning off feathering evicts old feathered mask cache entries immediately.
    let mut rev_doc = ComposeDocument::default();
    rev_doc.layers[0]
        .filters
        .push(SmartFilter::GaussianBlur { radius_px: 1.5 });
    let mut rev_base = vec![90u8; (w * h * 4) as usize];
    for px in rev_base.as_chunks_mut::<4>().0 {
        px[3] = 255;
    }
    let mut rev_renderer = ComposeRenderer::new();
    let _ = rev_renderer.render_document_rgba8(&rev_doc, &rev_base, w, h, None);
    let hits_before = rev_renderer.layer_cache_hits();
    let _ = rev_renderer.render_document_rgba8(&rev_doc, &rev_base, w, h, None);
    assert!(
        rev_renderer.layer_cache_hits() > hits_before,
        "unchanged SmartRawBase must hit layer cache"
    );
    let hits_after_hit = rev_renderer.layer_cache_hits();
    rev_renderer.bump_base_revision();
    let _ = rev_renderer.render_document_rgba8(&rev_doc, &rev_base, w, h, None);
    assert_eq!(
        rev_renderer.layer_cache_hits(),
        hits_after_hit,
        "bump_base_revision must invalidate SmartRawBase cache even when bytes unchanged"
    );

    // Mask cache eviction when feather_px drops <= 0.25
    let mut mask = ComposeLayerMask::new(w, h, vec![255u8; (w * h) as usize]);
    mask.feather_px = 4.0;
    let _ = rev_renderer.prepare_layer_mask_cached("m_layer", Some(&mask));
    assert_eq!(rev_renderer.mask_cache.len(), 1);
    mask.feather_px = 0.0;
    let _ = rev_renderer.prepare_layer_mask_cached("m_layer", Some(&mask));
    assert!(
        rev_renderer.mask_cache.is_empty(),
        "feather_px <= 0.25 must evict stale feathered mask cache entry immediately"
    );
}

#[test]
fn compose_uniform_params_layout_matches_wgsl() {
    use std::mem::{align_of, offset_of, size_of};

    assert_eq!(size_of::<ComposeUniformParams>(), 112);
    assert_eq!(size_of::<ComposeUniformParams>() % 16, 0);
    assert!(align_of::<ComposeUniformParams>() >= 4);
    assert_eq!(offset_of!(ComposeUniformParams, width), 0);
    assert_eq!(offset_of!(ComposeUniformParams, height), 4);
    assert_eq!(offset_of!(ComposeUniformParams, src_width), 8);
    assert_eq!(offset_of!(ComposeUniformParams, src_height), 12);
    assert_eq!(offset_of!(ComposeUniformParams, mask_width), 16);
    assert_eq!(offset_of!(ComposeUniformParams, mask_height), 20);
    assert_eq!(offset_of!(ComposeUniformParams, blend_mode), 24);
    assert_eq!(offset_of!(ComposeUniformParams, flags), 28);
    assert_eq!(offset_of!(ComposeUniformParams, opacity), 32);
    assert_eq!(offset_of!(ComposeUniformParams, fill_opacity), 36);
    assert_eq!(offset_of!(ComposeUniformParams, offset_x), 40);
    assert_eq!(offset_of!(ComposeUniformParams, offset_y), 44);
    assert_eq!(offset_of!(ComposeUniformParams, scale_x), 48);
    assert_eq!(offset_of!(ComposeUniformParams, scale_y), 52);
    assert_eq!(offset_of!(ComposeUniformParams, rotation_rad), 56);
    assert_eq!(offset_of!(ComposeUniformParams, skew_x), 60);
    assert_eq!(offset_of!(ComposeUniformParams, skew_y), 64);
    assert_eq!(offset_of!(ComposeUniformParams, blend_if_channel), 68);
    assert_eq!(offset_of!(ComposeUniformParams, _pad0), 72);
    assert_eq!(offset_of!(ComposeUniformParams, _pad1), 76);
    assert_eq!(offset_of!(ComposeUniformParams, this_black), 80);
    assert_eq!(offset_of!(ComposeUniformParams, this_white), 88);
    assert_eq!(offset_of!(ComposeUniformParams, under_black), 96);
    assert_eq!(offset_of!(ComposeUniformParams, under_white), 104);
}

#[test]
fn compose_gpu_blender_rejects_oversized_dimensions_without_panic() {
    let Some(gpu) = crate::tests::require_headless_gpu() else {
        return;
    };
    let max_dim = gpu.device.limits().max_texture_dimension_2d;
    assert!(ComposeGpuBlender::can_handle_dimensions(
        &gpu.device,
        64,
        64
    ));
    assert!(
        !ComposeGpuBlender::can_handle_dimensions(&gpu.device, max_dim.saturating_add(1), 64),
        "width exceeding max_texture_dimension_2d must return false"
    );
    assert!(
        !ComposeGpuBlender::can_handle_dimensions(&gpu.device, 64, max_dim.saturating_add(1)),
        "height exceeding max_texture_dimension_2d must return false"
    );
    let mut blender = ComposeGpuBlender::new();
    let res =
        blender.upload_canvas_gpu(&gpu.device, &gpu.queue, &[], max_dim.saturating_add(1), 64);
    assert!(
        res.is_err(),
        "upload_canvas_gpu must return Err cleanly for oversized dimensions"
    );
}

#[test]
fn compose_gpu_readback_failure_recovers_full_layers_via_cpu_rerender() {
    let Some(gpu) = crate::tests::require_headless_gpu() else {
        return;
    };

    let (w, h) = (32u32, 32u32);
    let base_rgba8 = [60u8, 80, 100, 255].repeat((w * h) as usize);
    let mut doc = ComposeDocument::default();
    let mut overlay = ComposeLayer::smart_raw_base();
    overlay.id = "warm_fill".to_owned();
    overlay.name = "Warm Fill".to_owned();
    overlay.opacity = 0.5;
    overlay.kind = ComposeLayerKind::SolidFill {
        color_rgba: [220.0 / 255.0, 90.0 / 255.0, 40.0 / 255.0, 1.0],
    };
    doc.layers.push(overlay);

    let mut cpu_renderer = ComposeRenderer::new();
    let expected_cpu = cpu_renderer.render_document(&doc, &base_rgba8, w, h, None);

    let mut gpu_renderer = ComposeRenderer::new();
    gpu_renderer.force_readback_failure_for_test = true;
    let recovered =
        gpu_renderer.render_document(&doc, &base_rgba8, w, h, Some((&gpu.device, &gpu.queue)));

    assert_eq!(recovered.width, expected_cpu.width);
    assert_eq!(recovered.height, expected_cpu.height);
    assert_eq!(
        recovered.rgba8, expected_cpu.rgba8,
        "injected GPU readback failure must recover exact composited layers via CPU re-render (never blank/stale pixels)"
    );
}

#[test]
fn compose_render_rgba16_srgb_preserves_16bit_base_precision_and_geometry() {
    let (w, h) = (16u32, 16u32);
    // Construct a subtle 16-bit tonal ramp where adjacent pixels differ by only 10 u16 codes
    // (sub-8-bit step; an 8-bit roundtrip would quantize them identically!).
    let mut base16 = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = 30_000u16 + (x as u16) * 10;
            let g = 20_000u16 + (y as u16) * 10;
            let b = 15_000u16;
            base16.extend_from_slice(&[r, g, b, 65_535]);
        }
    }

    // 1. Pure canvas crop over unmodified SmartRawBase stays native 16-bit.
    let mut crop_doc = ComposeDocument::default();
    crop_doc.canvas.crop_uv = Some([0.0, 0.0, 0.5, 0.5]);
    let mut renderer = ComposeRenderer::new();
    let (cw, ch, cropped16) =
        renderer.render_document_rgba16_srgb(&crop_doc, base16.clone(), w, h, None);
    assert_eq!((cw, ch), (8, 8));
    assert_ne!(
        cropped16[0], cropped16[4],
        "16-bit sub-LSB ramp must not collapse to identical 8-bit quantized values"
    );

    // 2. Masked overlay covering only the right half leaves left half bit-exact 16-bit!
    let mut masked_doc = ComposeDocument::default();
    let mut fill = ComposeLayer::smart_raw_base();
    fill.id = "right_tint".to_owned();
    fill.name = "Right Tint".to_owned();
    fill.kind = ComposeLayerKind::SolidFill {
        color_rgba: [1.0, 0.0, 0.0, 1.0],
    };
    let mut mask_alpha = vec![0u8; (w * h) as usize];
    for y in 0..h {
        for x in (w / 2)..w {
            mask_alpha[(y * w + x) as usize] = 255;
        }
    }
    fill.mask = Some(rawr_core::ComposeLayerMask::new(w, h, mask_alpha));
    masked_doc.layers.push(fill);
    let (_, _, masked16) =
        renderer.render_document_rgba16_srgb(&masked_doc, base16.clone(), w, h, None);
    // Untouched left pixel (x=1, y=0) matches original 16-bit value bit-for-bit!
    assert_eq!(masked16[4..8], base16[4..8]);
    // Covered right pixel (x=12, y=0) reflects the red overlay!
    let right_idx = 12 * 4;
    assert_eq!(masked16[right_idx], 65_535);
    assert_eq!(masked16[right_idx + 1], 0);

    // 3. Native 16-bit Exposure adjustment + 50% SolidFill overlay over a subtle +10 u16 ramp
    //    must preserve distinct sub-8-bit tonal steps without collapsing to 8-bit multiples!
    let mut adj_doc = ComposeDocument::default();
    let mut exp_layer = ComposeLayer::smart_raw_base();
    exp_layer.id = "exp_16".to_owned();
    exp_layer.name = "Exposure +0.5".to_owned();
    exp_layer.kind = ComposeLayerKind::Adjustment(rawr_core::ComposeAdjustment::Exposure {
        exposure_ev: 0.5,
        offset: 0.0,
        gamma: 1.0,
    });
    let mut tint_layer = ComposeLayer::smart_raw_base();
    tint_layer.id = "tint_50".to_owned();
    tint_layer.name = "Half Tint".to_owned();
    tint_layer.opacity = 0.5;
    tint_layer.kind = ComposeLayerKind::SolidFill {
        color_rgba: [0.2, 0.4, 0.6, 1.0],
    };
    adj_doc.layers.push(exp_layer);
    adj_doc.layers.push(tint_layer);

    let (_, _, adj16) = renderer
        .try_render_document_rgba16_srgb(&adj_doc, base16, w, h, None)
        .expect("valid native 16-bit adjustment + overlay render should succeed");
    assert_ne!(
        adj16[0], adj16[4],
        "adjacent sub-8-bit base pixels must stay distinct after native 16-bit adjustment + 50% overlay"
    );
    assert!(
        adj16[4] > adj16[0] && adj16[8] > adj16[4],
        "native 16-bit ramp must remain strictly monotonic: {:?}",
        [adj16[0], adj16[4], adj16[8]]
    );

    // 4. Missing Compose 3D LUT file must fail strictly instead of silently dropping the LUT.
    let mut bad_lut_doc = ComposeDocument::default();
    let mut lut_layer = ComposeLayer::smart_raw_base();
    lut_layer.id = "bad_lut".to_owned();
    lut_layer.kind = ComposeLayerKind::Adjustment(rawr_core::ComposeAdjustment::ColorLookup3D {
        lut_path: Some(std::path::PathBuf::from("nonexistent_missing_lut_999.cube")),
        intensity: 1.0,
    });
    bad_lut_doc.layers.push(lut_layer);
    let lut_err = renderer.try_render_document_rgba16_srgb(
        &bad_lut_doc,
        vec![32_768u16; (w * h * 4) as usize],
        w,
        h,
        None,
    );
    assert!(
        matches!(lut_err, Err(crate::GpuError::ColorTransformLoad { .. })),
        "missing Compose 3D LUT must return ColorTransformLoad error, got: {lut_err:?}"
    );

    // 5. Base-layer opacity, transform, mask, and document-level liquify MUST all be honored
    //    natively in 16-bit (never skipped by a passthrough predicate).
    let mut base_edit_doc = ComposeDocument::default();
    base_edit_doc.layers[0].opacity = 0.5;
    base_edit_doc.layers[0].mask = Some(ComposeLayerMask::new(
        w,
        h,
        (0..(w * h))
            .map(|i| if (i % w) < w / 2 { 255 } else { 0 })
            .collect(),
    ));
    let mut flat16 = vec![0u16; (w * h * 4) as usize];
    for px in flat16.as_chunks_mut::<4>().0 {
        *px = [40_000, 30_000, 20_000, 65_535];
    }
    let (_, _, edited16) = renderer
        .try_render_document_rgba16_srgb(&base_edit_doc, flat16.clone(), w, h, None)
        .expect("base-layer opacity+mask 16-bit render should succeed");
    assert!(
        (i32::from(edited16[3]) - 32_768).abs() <= 2,
        "left pixel alpha should reflect base opacity 0.5: {}",
        edited16[3]
    );
    assert_eq!(
        edited16[(w as usize - 1) * 4 + 3],
        0,
        "masked-out right pixel of SmartRawBase must have 0 alpha"
    );

    // 6. Complex Compose stack (SmartFilter GaussianBlur + ColorOverlay LayerEffect) must
    //    preserve true sub-8-bit 16-bit tonal ramps without 8-bit x257 quantization!
    let mut complex_doc = ComposeDocument::default();
    complex_doc.layers[0]
        .filters
        .push(SmartFilter::GaussianBlur { radius_px: 1.5 });
    complex_doc.layers[0].effects.color_overlay.enabled = true;
    complex_doc.layers[0].effects.color_overlay.opacity = 0.25;
    complex_doc.layers[0].effects.color_overlay.color_rgba = [0.5, 0.5, 0.5, 1.0];
    let mut ramp16 = vec![0u16; (w * h * 4) as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let v = 30_000u16 + (x as u16) * 20;
            let idx = (y * w as usize + x) * 4;
            ramp16[idx] = v;
            ramp16[idx + 1] = v;
            ramp16[idx + 2] = v;
            ramp16[idx + 3] = 65_535;
        }
    }
    let (_, _, complex16) = renderer
        .try_render_document_rgba16_srgb(&complex_doc, ramp16, w, h, None)
        .expect("complex 16-bit SmartFilter+LayerEffect render should succeed");
    let non_8bit_multiples = (0..w as usize)
        .filter(|&x| complex16[x * 4] % 257 != 0)
        .count();
    assert!(
        non_8bit_multiples >= 4,
        "complex SmartFilter+LayerEffect stack must output native 16-bit precision, not 8-bit x257 multiples"
    );

    // 7. Missing visible ImageFile layer must fail strictly in BOTH 16-bit flattened export
    //    AND strict multi-layer PSD export instead of silently skipping.
    let mut bad_img_doc = ComposeDocument::default();
    let mut img_layer = ComposeLayer::smart_raw_base();
    img_layer.id = "missing_img".to_owned();
    img_layer.kind = ComposeLayerKind::ImageFile {
        path: std::path::PathBuf::from("nonexistent_overlay_image_999.png"),
    };
    bad_img_doc.layers.push(img_layer);
    let img_err =
        renderer.try_render_document_rgba16_srgb(&bad_img_doc, flat16.clone(), w, h, None);
    assert!(
        matches!(img_err, Err(crate::GpuError::ColorTransformLoad { .. })),
        "missing visible ImageFile layer must return ColorTransformLoad error, got: {img_err:?}"
    );
    let base8 = vec![128u8; (w * h * 4) as usize];
    let psd_img_err = renderer.try_render_layers_for_psd(&bad_img_doc, &base8, w, h);
    assert!(
        matches!(psd_img_err, Err(crate::GpuError::ColorTransformLoad { .. })),
        "try_render_layers_for_psd must fail strictly on missing visible ImageFile, got: {psd_img_err:?}"
    );

    // 8. Hidden parent group containing a missing LUT/ImageFile must NOT fail strict export!
    let mut hidden_grp_doc = ComposeDocument::default();
    let mut grp = ComposeLayer::smart_raw_base();
    grp.id = "hidden_grp".to_owned();
    grp.visible = false;
    grp.kind = ComposeLayerKind::Group {
        pass_through: true,
        expanded: true,
    };
    hidden_grp_doc.layers.push(grp);
    let mut child_lut = ComposeLayer::smart_raw_base();
    child_lut.id = "child_missing_lut".to_owned();
    child_lut.parent_group_id = Some("hidden_grp".to_owned());
    child_lut.kind = ComposeLayerKind::Adjustment(ComposeAdjustment::ColorLookup3D {
        lut_path: Some(std::path::PathBuf::from("nonexistent_hidden_lut_999.cube")),
        intensity: 1.0,
    });
    hidden_grp_doc.layers.push(child_lut);
    assert!(
        renderer
            .try_render_document_rgba16_srgb(&hidden_grp_doc, flat16.clone(), w, h, None)
            .is_ok(),
        "missing asset inside hidden parent group must not fail strict 16-bit export"
    );
    assert!(
        renderer
            .try_render_layers_for_psd(&hidden_grp_doc, &base8, w, h)
            .is_ok(),
        "missing asset inside hidden parent group must not fail strict PSD export"
    );

    // 9. SolidFill with 50% white ColorOverlay over black must apply ColorOverlay ONCE (~50%,
    //    ~32768), NEVER twice (~75%, ~49151)!
    let mut overlay_doc = ComposeDocument::default();
    let mut solid = ComposeLayer::smart_raw_base();
    solid.id = "solid_black".to_owned();
    solid.kind = ComposeLayerKind::SolidFill {
        color_rgba: [0.0, 0.0, 0.0, 1.0],
    };
    solid.effects.color_overlay.enabled = true;
    solid.effects.color_overlay.opacity = 0.5;
    solid.effects.color_overlay.color_rgba = [1.0, 1.0, 1.0, 1.0];
    overlay_doc.layers.push(solid);
    let (_, _, overlay16) = renderer
        .try_render_document_rgba16_srgb(&overlay_doc, flat16.clone(), w, h, None)
        .expect("SolidFill + ColorOverlay render should succeed");
    assert!(
        (i32::from(overlay16[0]) - 32_768).abs() <= 400,
        "SolidFill with 50% white ColorOverlay must be ~32768 (applied ONCE, not doubled to ~49151), got {}",
        overlay16[0]
    );

    // 10. Native 16-bit GradientFill and native 16-bit Retouch Dodge stroke must preserve
    //     sub-8-bit tonal precision (not quantized to 8-bit x257 multiples).
    let mut grad_doc = ComposeDocument::default();
    let mut grad = ComposeLayer::smart_raw_base();
    grad.id = "grad16".to_owned();
    grad.kind = ComposeLayerKind::GradientFill {
        start_rgba: [0.40, 0.40, 0.40, 1.0],
        end_rgba: [0.41, 0.41, 0.41, 1.0],
        start_uv: [0.0, 0.5],
        end_uv: [1.0, 0.5],
        radial: false,
    };
    grad_doc.layers.push(grad);
    let (_, _, grad16) = renderer
        .try_render_document_rgba16_srgb(&grad_doc, flat16.clone(), w, h, None)
        .expect("native 16-bit GradientFill render should succeed");
    let grad_non8 = (0..w as usize)
        .filter(|&x| grad16[x * 4] % 257 != 0)
        .count();
    assert!(
        grad_non8 >= 4,
        "GradientFill must preserve native 16-bit precision without 8-bit quantization"
    );

    let flat16 = [120u16 * 257, 120 * 257, 120 * 257, u16::MAX].repeat((w * h) as usize);
    assert!(flat16.iter().all(|v| v % 257 == 0));
    let mut retouch_doc = ComposeDocument::default();
    retouch_doc.retouch_strokes.push(rawr_core::RetouchStroke {
        id: 1,
        target_layer_id: None,
        points_uv: vec![[0.5, 0.5]],
        radius_uv: 0.4,
        hardness: 0.2,
        sample_all_layers: false,
        selection_mask: None,
        kind: rawr_core::RetouchStrokeKind::Dodge {
            range: rawr_core::ToneRange::Midtones,
            exposure: 0.35,
        },
    });
    let (_, _, retouched16) = renderer
        .try_render_document_rgba16_srgb(&retouch_doc, flat16, w, h, None)
        .expect("native 16-bit Retouch render should succeed");
    let retouch_non8 = (0..(w * h) as usize)
        .filter(|&i| retouched16[i * 4] % 257 != 0)
        .count();
    assert!(
        retouch_non8 >= 4,
        "16-bit retouch stroke must operate natively in 16-bit without 8-bit x257 quantization"
    );
}

#[test]
fn psd_keeps_filtered_hidden_image_and_rejects_malformed_pixel_layers() {
    let path = std::env::temp_dir().join(format!("rawr-psd-hidden-{}.png", std::process::id()));
    image::RgbaImage::from_pixel(4, 4, image::Rgba([90, 40, 20, 255]))
        .save(&path)
        .unwrap();
    let mut doc = ComposeDocument::default();
    let mut layer = ComposeLayer::smart_raw_base();
    layer.id = "hidden-file".into();
    layer.name = "Hidden".into();
    layer.visible = false;
    layer.kind = ComposeLayerKind::ImageFile { path: path.clone() };
    layer
        .filters
        .push(SmartFilter::GaussianBlur { radius_px: 1.0 });
    doc.layers.push(layer);
    let mut renderer = ComposeRenderer::new();
    let (_, _, layers, _) = renderer
        .try_render_layers_for_psd(&doc, &[0; 64], 4, 4)
        .unwrap();
    let hidden = layers.iter().find(|l| l.name == "Hidden").unwrap();
    assert!(!hidden.visible);
    assert_eq!(hidden.rgba8, [90, 40, 20, 255].repeat(16));
    assert!(renderer.image_cache.is_empty());
    fs::remove_file(path).unwrap();
    assert!(
        renderer
            .try_render_layers_for_psd(&doc, &[0; 64], 4, 4)
            .is_ok()
    );
    for (width, height, len) in [
        (0, 1, 0),
        (1, 0, 0),
        (2, 2, 15),
        (2, 2, 17),
        (u32::MAX, u32::MAX, 0),
    ] {
        let layer = doc.layers.last_mut().unwrap();
        layer.filters.clear();
        layer.visible = true;
        layer.kind = ComposeLayerKind::PixelLayer {
            width,
            height,
            rgba8: Arc::new(vec![1; len]),
        };
        assert!(matches!(
            renderer.try_render_layers_for_psd(&doc, &[0; 64], 4, 4),
            Err(crate::GpuError::InvalidComposePixels { .. })
        ));
        assert!(
            renderer
                .try_render_document_rgba16_srgb(&doc, vec![0; 64], 4, 4, None)
                .is_err()
        );
        let (_, _, layers, _) = renderer.render_layers_for_psd(&doc, &[0; 64], 4, 4);
        assert!(
            layers
                .iter()
                .find(|l| l.name == "Hidden")
                .unwrap()
                .rgba8
                .iter()
                .all(|v| *v == 0)
        );
    }
}

#[test]
fn psd_preloads_hidden_sky_and_lut_but_only_requires_visible_assets() {
    let root = std::env::temp_dir().join(format!("rawr-psd-hidden-assets-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    let sky = root.join("sky.png");
    let lut = root.join("grade.cube");
    image::RgbaImage::from_pixel(2, 2, image::Rgba([92, 63, 255, 255]))
        .save(&sky)
        .unwrap();
    fs::write(
        &lut,
        "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n",
    )
    .unwrap();
    let mut doc = ComposeDocument::default();
    for kind in [
        ComposeLayerKind::SkyReplacement(SkyReplacementSpec {
            custom_sky_path: Some(sky.clone()),
            ..Default::default()
        }),
        ComposeLayerKind::Adjustment(ComposeAdjustment::ColorLookup3D {
            lut_path: Some(lut.clone()),
            intensity: 1.0,
        }),
    ] {
        let mut layer = ComposeLayer::smart_raw_base();
        layer.id = format!("linked-{}", doc.layers.len());
        layer.visible = false;
        layer.kind = kind;
        doc.layers.push(layer);
    }
    let assets = super::assets::resolve_compose_assets(&doc, true, true).unwrap();
    assert!(assets.custom_skies16.contains_key(&sky));
    assert!(assets.luts.contains_key(&lut));
    fs::remove_dir_all(&root).unwrap();
    assert!(super::assets::resolve_compose_assets(&doc, true, true).is_ok());
    for idx in 1..doc.layers.len() {
        doc.layers[idx].visible = true;
        assert!(super::assets::resolve_compose_assets(&doc, true, true).is_err());
        doc.layers[idx].visible = false;
    }
}

#[test]
fn psd_visibility_matches_flattened_for_zero_opacity_and_zero_fill_groups() {
    let (w, h) = (4u32, 4u32);
    let base_rgba8 = [40u8, 60, 80, 255].repeat((w * h) as usize);
    let mut doc = ComposeDocument::default();

    // Group A: visible=true, opacity=0.0 -> child must be invisible in PSD and NOT affect acc16.
    let mut group_zero_op = ComposeLayer::smart_raw_base();
    group_zero_op.id = "grp-zero-op".into();
    group_zero_op.name = "ZeroOpacityGroup".into();
    group_zero_op.kind = ComposeLayerKind::Group {
        expanded: true,
        pass_through: false,
    };
    group_zero_op.visible = true;
    group_zero_op.opacity = 0.0;
    doc.layers.push(group_zero_op);

    let mut child_zero_op = ComposeLayer::smart_raw_base();
    child_zero_op.id = "child-zero-op".into();
    child_zero_op.name = "ChildUnderZeroOpacity".into();
    child_zero_op.parent_group_id = Some("grp-zero-op".into());
    child_zero_op.visible = true;
    child_zero_op.opacity = 1.0;
    child_zero_op.kind = ComposeLayerKind::PixelLayer {
        width: w,
        height: h,
        rgba8: Arc::new([250u8, 10, 10, 255].repeat((w * h) as usize)),
    };
    doc.layers.push(child_zero_op);

    // Group B: visible=true, opacity=1.0, fill_opacity=0.0, no effects -> child invisible.
    let mut group_zero_fill = ComposeLayer::smart_raw_base();
    group_zero_fill.id = "grp-zero-fill".into();
    group_zero_fill.name = "ZeroFillGroup".into();
    group_zero_fill.kind = ComposeLayerKind::Group {
        expanded: true,
        pass_through: false,
    };
    group_zero_fill.visible = true;
    group_zero_fill.opacity = 1.0;
    group_zero_fill.fill_opacity = 0.0;
    doc.layers.push(group_zero_fill);

    let mut child_zero_fill = ComposeLayer::smart_raw_base();
    child_zero_fill.id = "child-zero-fill".into();
    child_zero_fill.name = "ChildUnderZeroFill".into();
    child_zero_fill.parent_group_id = Some("grp-zero-fill".into());
    child_zero_fill.visible = true;
    child_zero_fill.opacity = 1.0;
    child_zero_fill.kind = ComposeLayerKind::PixelLayer {
        width: w,
        height: h,
        rgba8: Arc::new([10u8, 250, 10, 255].repeat((w * h) as usize)),
    };
    doc.layers.push(child_zero_fill);

    // Group C: visible=true, opacity=1.0, fill_opacity=0.0, WITH effect -> child remains visible.
    let mut group_zero_fill_fx = ComposeLayer::smart_raw_base();
    group_zero_fill_fx.id = "grp-zero-fill-fx".into();
    group_zero_fill_fx.name = "ZeroFillWithEffectsGroup".into();
    group_zero_fill_fx.kind = ComposeLayerKind::Group {
        expanded: true,
        pass_through: false,
    };
    group_zero_fill_fx.visible = true;
    group_zero_fill_fx.opacity = 1.0;
    group_zero_fill_fx.fill_opacity = 0.0;
    group_zero_fill_fx.effects.drop_shadow.enabled = true;
    doc.layers.push(group_zero_fill_fx);

    let mut child_zero_fill_fx = ComposeLayer::smart_raw_base();
    child_zero_fill_fx.id = "child-zero-fill-fx".into();
    child_zero_fill_fx.name = "ChildUnderZeroFillFx".into();
    child_zero_fill_fx.parent_group_id = Some("grp-zero-fill-fx".into());
    child_zero_fill_fx.visible = true;
    child_zero_fill_fx.opacity = 1.0;
    child_zero_fill_fx.kind = ComposeLayerKind::PixelLayer {
        width: w,
        height: h,
        rgba8: Arc::new([20u8, 30, 220, 255].repeat((w * h) as usize)),
    };
    doc.layers.push(child_zero_fill_fx);

    // Adjustment layer above the hidden groups (verifies acc16 wasn't polluted by red/green children).
    let mut adj = ComposeLayer::smart_raw_base();
    adj.id = "adj-invert".into();
    adj.name = "InvertAboveGroups".into();
    adj.kind = ComposeLayerKind::Adjustment(ComposeAdjustment::Invert);
    doc.layers.push(adj);

    let mut renderer = ComposeRenderer::new();
    let (_, _, layers, _) = renderer
        .try_render_layers_for_psd(&doc, &base_rgba8, w, h)
        .unwrap();

    let find_layer = |name: &str| layers.iter().find(|l| l.name == name).unwrap();
    assert!(
        !find_layer("ChildUnderZeroOpacity").visible,
        "child of 0%-opacity group must be exported as hidden in PSD"
    );
    assert!(
        !find_layer("ChildUnderZeroFill").visible,
        "child of 0%-fill-opacity group without effects must be exported as hidden in PSD"
    );
    assert!(
        find_layer("ChildUnderZeroFillFx").visible,
        "child of 0%-fill-opacity group WITH effects must remain visible in PSD"
    );

    // Verify Invert adjustment saw the blue child (20,30,220 -> inverted 235,225,35), NOT
    // the hidden red (250,10,10) or green (10,250,10) layers.
    let inv_px = &find_layer("InvertAboveGroups").rgba8[0..4];
    assert!(
        inv_px[0] > 200 && inv_px[1] > 180 && inv_px[2] < 60,
        "Invert adjustment acc16 was contaminated by hidden zero-opacity/zero-fill group child: {:?}",
        inv_px
    );
}
