use super::*;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[test]
fn blend_mode_all_16_have_unique_psd_keys_and_ids() {
    assert_eq!(BlendMode::ALL.len(), 16);
    let mut ids = HashSet::new();
    let mut keys = HashSet::new();
    let mut labels = HashSet::new();
    for mode in BlendMode::ALL {
        assert!(ids.insert(mode.as_u32()), "duplicate id for {mode:?}");
        assert!(
            keys.insert(mode.psd_key()),
            "duplicate PSD key for {mode:?}"
        );
        assert!(labels.insert(mode.label()), "duplicate label for {mode:?}");
        assert!(!mode.label().is_empty());
    }
    assert_eq!(BlendMode::default(), BlendMode::Normal);
    assert_eq!(BlendMode::Normal.psd_key(), *b"norm");
    assert_eq!(BlendMode::Luminosity.psd_key(), *b"lum ");
}

#[test]
fn layer_transform_inverse_map_handles_scale_rotate_flip_offset() {
    let identity = LayerTransform::default();
    assert!(identity.is_identity());
    let uv = identity.inverse_map_uv([0.23, 0.77]);
    assert!((uv[0] - 0.23).abs() < 1e-6);
    assert!((uv[1] - 0.77).abs() < 1e-6);

    // Offset: layer shifted by (+0.1, -0.2), so canvas [0.6, 0.3] maps to center [0.5, 0.5].
    let translated = LayerTransform {
        offset_uv: [0.1, -0.2],
        ..Default::default()
    };
    assert!(!translated.is_identity());
    let mapped = translated.inverse_map_uv([0.6, 0.3]);
    assert!((mapped[0] - 0.5).abs() < 1e-6);
    assert!((mapped[1] - 0.5).abs() < 1e-6);

    // Scale 2x around center: canvas [0.75, 0.25] maps to [0.625, 0.375].
    let scaled = LayerTransform {
        scale: [2.0, 2.0],
        ..Default::default()
    };
    let mapped = scaled.inverse_map_uv([0.75, 0.25]);
    assert!((mapped[0] - 0.625).abs() < 1e-6);
    assert!((mapped[1] - 0.375).abs() < 1e-6);

    // Flip horizontally and vertically around center.
    let flipped = LayerTransform {
        flip_h: true,
        flip_v: true,
        ..Default::default()
    };
    let mapped = flipped.inverse_map_uv([0.8, 0.3]);
    assert!((mapped[0] - 0.2).abs() < 1e-6);
    assert!((mapped[1] - 0.7).abs() < 1e-6);

    // Clockwise 90-degree rotation: forward maps [0.8, 0.5] (+0.3, 0) -> [0.5, 0.8] (0, +0.3).
    let rotated = LayerTransform {
        rotation_deg: 90.0,
        ..Default::default()
    };
    let mapped = rotated.inverse_map_uv([0.5, 0.8]);
    assert!((mapped[0] - 0.8).abs() < 1e-5);
    assert!((mapped[1] - 0.5).abs() < 1e-5);

    // Combined flip + scale + skew + rotate + offset roundtrip against forward formula.
    let combined = LayerTransform {
        offset_uv: [0.07, -0.04],
        scale: [1.5, 0.8],
        rotation_deg: 33.0,
        flip_h: true,
        flip_v: false,
        skew: [0.2, -0.1],
    };
    let src = [0.68_f32, 0.34_f32];
    let mut x = src[0] - 0.5;
    let mut y = src[1] - 0.5;
    if combined.flip_h {
        x = -x;
    }
    if combined.flip_v {
        y = -y;
    }
    x *= combined.scale[0];
    y *= combined.scale[1];
    let sx = x + combined.skew[0] * y;
    let sy = combined.skew[1] * x + y;
    let rad = combined.rotation_deg.to_radians();
    let rx = sx * rad.cos() - sy * rad.sin();
    let ry = sx * rad.sin() + sy * rad.cos();
    let dst = [
        rx + 0.5 + combined.offset_uv[0],
        ry + 0.5 + combined.offset_uv[1],
    ];
    let recovered = combined.inverse_map_uv(dst);
    assert!((recovered[0] - src[0]).abs() < 1e-5);
    assert!((recovered[1] - src[1]).abs() < 1e-5);
}

#[test]
fn liquify_mesh_push_bloat_freeze_and_reconstruct() {
    let mut mesh = LiquifyMesh::default();
    assert_eq!(mesh.grid_w as usize, LIQUIFY_GRID_DIM);
    assert_eq!(mesh.grid_h as usize, LIQUIFY_GRID_DIM);
    assert!(mesh.is_identity());
    assert_eq!(mesh.sample_displacement(-0.2, 1.4), [0.0, 0.0]);

    // Push rightward: inverse-pull displacement points in +x direction along drag.
    mesh.apply_stroke(LiquifyTool::Push, [0.45, 0.5], [0.55, 0.5], 0.15, 1.0);
    assert!(!mesh.is_identity());
    let pushed = mesh.sample_displacement(0.5, 0.5);
    assert!(
        pushed[0] > 0.05,
        "expected positive x push displacement, got {pushed:?}"
    );
    assert!(pushed[1].abs() < 1e-4);
    assert_eq!(mesh.sample_displacement(0.05, 0.05), [0.0, 0.0]);

    // Reconstruct decays displacement back toward zero.
    let before_reconstruct = pushed[0].abs();
    mesh.apply_stroke(LiquifyTool::Reconstruct, [0.5, 0.5], [0.5, 0.5], 0.2, 0.75);
    let after_reconstruct = mesh.sample_displacement(0.5, 0.5)[0].abs();
    assert!(after_reconstruct < before_reconstruct * 0.5);

    // Bloat pushes radially outward from stroke center.
    mesh.reset();
    assert!(mesh.is_identity());
    mesh.apply_stroke(LiquifyTool::Bloat, [0.5, 0.5], [0.5, 0.5], 0.2, 1.0);
    let right = mesh.sample_displacement(0.58, 0.5);
    let left = mesh.sample_displacement(0.42, 0.5);
    let down = mesh.sample_displacement(0.5, 0.58);
    assert!(right[0] > 0.005);
    assert!(left[0] < -0.005);
    assert!(down[1] > 0.005);

    // Twirl CW rotates tangentially (+y on the right side in UV space).
    mesh.reset();
    mesh.apply_stroke(LiquifyTool::TwirlCw, [0.5, 0.5], [0.5, 0.5], 0.2, 1.0);
    let twirl_right = mesh.sample_displacement(0.58, 0.5);
    assert!(twirl_right[1] > 0.005);

    // Freeze blocks subsequent warps; Thaw restores responsiveness.
    mesh.reset();
    mesh.apply_stroke(LiquifyTool::Freeze, [0.5, 0.5], [0.5, 0.5], 0.2, 1.0);
    mesh.apply_stroke(LiquifyTool::Freeze, [0.5, 0.5], [0.5, 0.5], 0.2, 1.0);
    mesh.apply_stroke(LiquifyTool::Push, [0.5, 0.5], [0.55, 0.5], 0.08, 1.0);
    let frozen_disp = mesh.sample_displacement(0.5, 0.5);
    assert!(
        frozen_disp[0].abs() < 1e-3,
        "frozen region should resist push, got {frozen_disp:?}"
    );

    mesh.apply_stroke(LiquifyTool::Thaw, [0.5, 0.5], [0.5, 0.5], 0.2, 1.0);
    mesh.apply_stroke(LiquifyTool::Push, [0.5, 0.5], [0.55, 0.5], 0.08, 1.0);
    let thawed_disp = mesh.sample_displacement(0.5, 0.5);
    assert!(thawed_disp[0] > 0.01);
    mesh.clear_freeze();
    assert!(mesh.freeze.iter().all(|&f| f == 0.0));
}

#[test]
fn compose_document_roundtrips_zlib_masks_and_pixel_layers_atomically() {
    let default_doc = ComposeDocument::default();
    assert_eq!(default_doc.layers.len(), 1);
    assert_eq!(default_doc.layers[0].name, "RAW Base");
    assert_eq!(default_doc.layers[0].kind, ComposeLayerKind::SmartRawBase);
    assert!(!default_doc.has_non_default_edits());

    let sidecar = ComposeDocument::sidecar_path_for(Path::new("photos/DSC0001.ARW"));
    assert_eq!(sidecar, PathBuf::from("photos/DSC0001.ARW.rawrcomp"));

    let mut doc = default_doc;
    doc.base_photo_path = Some(PathBuf::from("photos/DSC0001.ARW"));
    doc.layers[0].filters.push(SmartFilter::UnsharpMask {
        amount: 1.25,
        radius_px: 2.0,
        threshold: 0.02,
    });

    let mask_w = 64u32;
    let mask_h = 64u32;
    let alpha_r8: Vec<u8> = (0..(mask_w * mask_h) as usize)
        .map(|i| if i % 64 < 32 { 255 } else { 0 })
        .collect();

    let pix_w = 32u32;
    let pix_h = 32u32;
    let mut rgba8 = Vec::with_capacity((pix_w * pix_h * 4) as usize);
    for y in 0..pix_h {
        for x in 0..pix_w {
            rgba8.extend_from_slice(&[(x * 8) as u8, (y * 8) as u8, 180, 255]);
        }
    }

    doc.layers.push(ComposeLayer {
        id: "layer_pixels".to_owned(),
        name: "Retouch Paint".to_owned(),
        visible: true,
        locked: false,
        blend_mode: BlendMode::SoftLight,
        opacity: 0.85,
        fill_opacity: 0.9,
        clip_to_below: true,
        transform: LayerTransform {
            offset_uv: [0.02, -0.01],
            scale: [1.05, 1.05],
            rotation_deg: 3.5,
            flip_h: false,
            flip_v: false,
            skew: [0.0, 0.0],
        },
        mask: Some(ComposeLayerMask {
            develop_id: None,
            width: mask_w,
            height: mask_h,
            inverted: false,
            feather_px: 4.0,
            alpha_r8: Arc::new(alpha_r8),
        }),
        mask_linked: true,
        filters: vec![SmartFilter::GaussianBlur { radius_px: 3.0 }],
        effects: LayerEffects::default(),
        blend_if: BlendIfSettings::default(),
        parent_group_id: None,
        liquify: None,
        generative_fill: None,
        kind: ComposeLayerKind::PixelLayer {
            width: pix_w,
            height: pix_h,
            rgba8: Arc::new(rgba8),
        },
    });

    doc.layers.push(ComposeLayer {
        id: "layer_sky".to_owned(),
        name: "Golden Sky".to_owned(),
        kind: ComposeLayerKind::SkyReplacement(SkyReplacementSpec::default()),
        ..Default::default()
    });
    doc.layers.push(ComposeLayer {
        id: "layer_adj".to_owned(),
        name: "Levels".to_owned(),
        kind: ComposeLayerKind::Adjustment(ComposeAdjustment::Levels {
            black_in: 0.02,
            gamma: 1.05,
            white_in: 0.98,
            black_out: 0.0,
            white_out: 1.0,
        }),
        ..Default::default()
    });
    doc.layers.push(ComposeLayer {
        id: "layer_text".to_owned(),
        name: "Watermark".to_owned(),
        kind: ComposeLayerKind::Text(TextLayerSpec {
            text: "RAWr Studio".to_owned(),
            align: TextAlign::Center,
            ..Default::default()
        }),
        ..Default::default()
    });
    doc.layers.push(ComposeLayer {
        id: "layer_shape".to_owned(),
        name: "Frame".to_owned(),
        kind: ComposeLayerKind::Shape {
            kind: VectorShapeKind::Rectangle {
                corner_radius_uv: 0.02,
            },
            fill_rgba: [0.0, 0.0, 0.0, 0.0],
            stroke_rgba: [1.0, 1.0, 1.0, 0.9],
            stroke_width_px: 3.0,
        },
        ..Default::default()
    });

    doc.liquify
        .apply_stroke(LiquifyTool::Push, [0.4, 0.4], [0.44, 0.41], 0.12, 0.6);
    doc.retouch_strokes.push(RetouchStroke {
        id: 1,
        kind: RetouchStrokeKind::Dodge {
            range: ToneRange::Midtones,
            exposure: 0.25,
        },
        points_uv: vec![[0.3, 0.3], [0.35, 0.32]],
        radius_uv: 0.04,
        hardness: 0.5,
        target_layer_id: None,
        sample_all_layers: false,
        selection_mask: None,
    });
    assert!(doc.has_non_default_edits());

    // Verify zlib+base64 compression prefix is emitted in serialized JSON.
    let json = doc.to_json_pretty().unwrap();
    assert!(json.contains("\"z8:"));

    // Atomic write & reload from a temporary path.
    let tmp_dir = std::env::temp_dir().join(format!("rawr_compose_test_{}", std::process::id()));
    let target_path = tmp_dir.join("sample.ARW.rawrcomp");
    doc.save_to_path(&target_path).unwrap();
    // Overwrite existing file atomically to verify replace semantics.
    doc.save_to_path(&target_path).unwrap();

    let reloaded = ComposeDocument::load_from_path(&target_path).unwrap();
    assert_eq!(doc, reloaded);

    // Cleanup test directory.
    let _ = fs::remove_file(&target_path);
    let _ = fs::remove_dir(&tmp_dir);
}

#[test]
fn blend_if_split_sliders_evaluate_smooth_ramps() {
    let identity = BlendIfSettings::default();
    assert!(identity.is_identity());
    assert!((identity.evaluate([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]) - 1.0).abs() < 1e-6);
    assert!((identity.evaluate([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]) - 1.0).abs() < 1e-6);
    assert!((identity.evaluate([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]) - 1.0).abs() < 1e-6);

    // Split black and white ramps on this layer.
    let this_split = BlendIfSettings {
        channel: BlendIfChannel::Gray,
        this_black: [0.2, 0.4],
        this_white: [0.6, 0.8],
        underlying_black: [0.0, 0.0],
        underlying_white: [1.0, 1.0],
    };
    assert!(!this_split.is_identity());
    assert!((this_split.evaluate([0.1, 0.1, 0.1], [0.5, 0.5, 0.5]) - 0.0).abs() < 1e-6);
    assert!((this_split.evaluate([0.2, 0.2, 0.2], [0.5, 0.5, 0.5]) - 0.0).abs() < 1e-6);
    assert!((this_split.evaluate([0.3, 0.3, 0.3], [0.5, 0.5, 0.5]) - 0.5).abs() < 1e-5);
    assert!((this_split.evaluate([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]) - 1.0).abs() < 1e-6);
    assert!((this_split.evaluate([0.7, 0.7, 0.7], [0.5, 0.5, 0.5]) - 0.5).abs() < 1e-5);
    assert!((this_split.evaluate([0.8, 0.8, 0.8], [0.5, 0.5, 0.5]) - 0.0).abs() < 1e-6);
    assert!((this_split.evaluate([0.95, 0.95, 0.95], [0.5, 0.5, 0.5]) - 0.0).abs() < 1e-6);

    // Underlying ramp multiplies smoothly with this-layer ramp, using Blue channel.
    let combined = BlendIfSettings {
        channel: BlendIfChannel::Blue,
        this_black: [0.2, 0.4],
        this_white: [1.0, 1.0],
        underlying_black: [0.0, 0.0],
        underlying_white: [0.6, 0.8],
    };
    // src blue = 0.3 -> 0.5; dst blue = 0.7 -> 0.5; product = 0.25.
    let alpha = combined.evaluate([0.0, 0.0, 0.3], [1.0, 1.0, 0.7]);
    assert!((alpha - 0.25).abs() < 1e-5, "expected 0.25, got {alpha}");

    // Unsplit threshold produces a clean step.
    let hard = BlendIfSettings {
        channel: BlendIfChannel::Red,
        this_black: [0.3, 0.3],
        this_white: [1.0, 1.0],
        underlying_black: [0.0, 0.0],
        underlying_white: [1.0, 1.0],
    };
    assert!((hard.evaluate([0.29, 0.9, 0.9], [0.5, 0.5, 0.5]) - 0.0).abs() < 1e-6);
    assert!((hard.evaluate([0.30, 0.0, 0.0], [0.5, 0.5, 0.5]) - 1.0).abs() < 1e-6);

    assert_eq!(BlendIfChannel::ALL.len(), 4);
    assert_eq!(BlendIfChannel::Gray.label(), "Gray");
    assert_eq!(BlendIfChannel::Red.label(), "Red");
    assert_eq!(BlendIfChannel::Green.label(), "Green");
    assert_eq!(BlendIfChannel::Blue.label(), "Blue");
}

#[test]
fn curves_monotone_cubic_evaluator_preserves_endpoints_and_s_curve() {
    // Empty curve acts as identity.
    for i in 0..=10 {
        let x = i as f32 / 10.0;
        assert!((evaluate_curve_points(&[], x) - x).abs() < 1e-6);
    }

    // Classic contrast S-curve.
    let s_curve = [
        [0.0, 0.0],
        [0.25, 0.15],
        [0.5, 0.5],
        [0.75, 0.85],
        [1.0, 1.0],
    ];
    for &[px, py] in &s_curve {
        let y = evaluate_curve_points(&s_curve, px);
        assert!(
            (y - py).abs() < 1e-5,
            "control point ({px}, {py}) evaluated to {y}"
        );
    }

    // Verify monotonicity and S-curve contrast shaping across 256 samples.
    let mut prev = -1.0f32;
    for i in 0..=255 {
        let x = i as f32 / 255.0;
        let y = evaluate_curve_points(&s_curve, x);
        assert!(
            (0.0..=1.0).contains(&y),
            "output out of [0,1] at x={x}: y={y}"
        );
        assert!(
            y >= prev - 1e-6,
            "monotonicity violated at x={x}: prev={prev}, y={y}"
        );
        prev = y;
    }
    assert!(evaluate_curve_points(&s_curve, 0.25) < 0.25);
    assert!(evaluate_curve_points(&s_curve, 0.75) > 0.75);

    // Lifted black / compressed white endpoints (passed unsorted).
    let matte = [[1.0, 0.92], [0.0, 0.08], [0.5, 0.52]];
    assert!((evaluate_curve_points(&matte, 0.0) - 0.08).abs() < 1e-5);
    assert!((evaluate_curve_points(&matte, 0.5) - 0.52).abs() < 1e-5);
    assert!((evaluate_curve_points(&matte, 1.0) - 0.92).abs() < 1e-5);
    assert!((ComposeAdjustment::evaluate_curve_points(&matte, 0.5) - 0.52).abs() < 1e-5);
}

#[test]
fn vector_path_bezier_sampling_and_transform_forward_inverse_roundtrip() {
    // Open 1-segment cubic Bezier curve from (0.1, 0.5) to (0.9, 0.5) with arched handles.
    let open = VectorPath {
        anchors: vec![
            BezierAnchor {
                pos_uv: [0.1, 0.5],
                in_handle_uv: [0.1, 0.5],
                out_handle_uv: [0.3, 0.1],
            },
            BezierAnchor {
                pos_uv: [0.9, 0.5],
                in_handle_uv: [0.7, 0.1],
                out_handle_uv: [0.9, 0.5],
            },
        ],
        closed: false,
    };
    let poly = open.sample_polyline(16);
    assert_eq!(poly.len(), 17);
    assert_eq!(poly[0], [0.1, 0.5]);
    assert!((poly[16][0] - 0.9).abs() < 1e-5);
    assert!((poly[16][1] - 0.5).abs() < 1e-5);
    // At t = 0.5: B(0.5) = 0.125*p0 + 0.375*p1 + 0.375*p2 + 0.125*p3 = [0.5, 0.2].
    assert!((poly[8][0] - 0.5).abs() < 1e-5);
    assert!((poly[8][1] - 0.2).abs() < 1e-5);

    // Closed triangle path returns to its starting vertex.
    let closed = VectorPath {
        anchors: vec![
            BezierAnchor::corner([0.2, 0.2]),
            BezierAnchor::corner([0.8, 0.2]),
            BezierAnchor::corner([0.5, 0.8]),
        ],
        closed: true,
    };
    let closed_poly = closed.sample_polyline(8);
    assert_eq!(closed_poly.len(), 1 + 3 * 8);
    assert!((closed_poly[0][0] - closed_poly.last().unwrap()[0]).abs() < 1e-5);
    assert!((closed_poly[0][1] - closed_poly.last().unwrap()[1]).abs() < 1e-5);

    // LayerTransform forward_map_uv <-> inverse_map_uv exact roundtrip.
    let xform = LayerTransform {
        offset_uv: [0.11, -0.07],
        scale: [1.35, 0.72],
        rotation_deg: -41.5,
        flip_h: true,
        flip_v: true,
        skew: [0.18, -0.12],
    };
    for src in [[0.15, 0.25], [0.5, 0.5], [0.82, 0.71], [0.0, 1.0]] {
        let dst = xform.forward_map_uv(src);
        let recovered = xform.inverse_map_uv(dst);
        assert!(
            (recovered[0] - src[0]).abs() < 1e-5 && (recovered[1] - src[1]).abs() < 1e-5,
            "forward->inverse roundtrip failed for {src:?}: dst={dst:?}, recovered={recovered:?}"
        );
        let roundtrip_dst = xform.forward_map_uv(recovered);
        assert!(
            (roundtrip_dst[0] - dst[0]).abs() < 1e-5 && (roundtrip_dst[1] - dst[1]).abs() < 1e-5
        );
    }
}

#[test]
fn compose_document_scaled_for_resolution_scales_all_pixel_units() {
    let mut doc = ComposeDocument::default();
    doc.layers[0].mask = Some(ComposeLayerMask {
        develop_id: None,
        width: 16,
        height: 16,
        inverted: false,
        feather_px: 6.0,
        alpha_r8: Arc::new(vec![255; 256]),
    });
    doc.layers[0].filters = vec![
        SmartFilter::GaussianBlur { radius_px: 4.0 },
        SmartFilter::MotionBlur {
            radius_px: 10.0,
            angle_deg: 45.0,
        },
        SmartFilter::RadialBlur {
            strength: 0.3,
            center_uv: [0.5, 0.5],
        },
        SmartFilter::HighPass { radius_px: 2.0 },
        SmartFilter::UnsharpMask {
            amount: 1.5,
            radius_px: 3.0,
            threshold: 0.05,
        },
        SmartFilter::SurfaceBlur {
            radius_px: 5.0,
            threshold: 0.1,
        },
    ];
    doc.layers[0].effects = LayerEffects {
        drop_shadow: DropShadowEffect {
            enabled: true,
            color_rgba: [0.0, 0.0, 0.0, 1.0],
            offset_px: [4.0, -6.0],
            blur_px: 8.0,
            spread_px: 2.0,
            opacity: 0.75,
        },
        outer_glow: OuterGlowEffect {
            enabled: true,
            color_rgba: [1.0, 0.9, 0.5, 1.0],
            blur_px: 12.0,
            spread_px: 3.0,
            opacity: 0.6,
        },
        inner_glow: InnerGlowEffect {
            enabled: true,
            color_rgba: [1.0, 1.0, 1.0, 1.0],
            blur_px: 5.0,
            opacity: 0.4,
        },
        stroke: StrokeEffect {
            enabled: true,
            color_rgba: [1.0, 0.0, 0.0, 1.0],
            width_px: 3.0,
            opacity: 1.0,
        },
        color_overlay: ColorOverlayEffect {
            enabled: true,
            color_rgba: [0.0, 0.5, 1.0, 1.0],
            opacity: 0.3,
        },
    };
    assert!(!doc.layers[0].effects.is_empty());

    doc.layers.push(ComposeLayer {
        id: "text_1".to_owned(),
        name: "Title".to_owned(),
        kind: ComposeLayerKind::Text(TextLayerSpec {
            text: "Hello".to_owned(),
            font_size_px: 40.0,
            letter_spacing: 2.0,
            stroke_width_px: 2.5,
            shadow_offset_px: [3.0, 5.0],
            font_family: "Serif".to_owned(),
            bold: true,
            italic: true,
            ..Default::default()
        }),
        ..Default::default()
    });
    doc.layers.push(ComposeLayer {
        id: "line_1".to_owned(),
        name: "Diagonal".to_owned(),
        kind: ComposeLayerKind::Shape {
            kind: VectorShapeKind::Line {
                thickness_px: 4.0,
                start_uv: [0.1, 0.2],
                end_uv: [0.9, 0.8],
            },
            fill_rgba: [0.0, 0.0, 0.0, 0.0],
            stroke_rgba: [1.0, 1.0, 1.0, 1.0],
            stroke_width_px: 2.0,
        },
        ..Default::default()
    });

    let scale = 2.5f32;
    let scaled = doc.scaled_for_resolution(scale);

    // Mask feather
    assert!((scaled.layers[0].mask.as_ref().unwrap().feather_px - 15.0).abs() < 1e-5);

    // SmartFilters
    assert_eq!(
        scaled.layers[0].filters[0],
        SmartFilter::GaussianBlur { radius_px: 10.0 }
    );
    assert_eq!(
        scaled.layers[0].filters[1],
        SmartFilter::MotionBlur {
            radius_px: 25.0,
            angle_deg: 45.0,
        }
    );
    assert_eq!(
        scaled.layers[0].filters[2],
        SmartFilter::RadialBlur {
            strength: 0.3,
            center_uv: [0.5, 0.5],
        }
    );
    assert_eq!(
        scaled.layers[0].filters[3],
        SmartFilter::HighPass { radius_px: 5.0 }
    );
    assert_eq!(
        scaled.layers[0].filters[4],
        SmartFilter::UnsharpMask {
            amount: 1.5,
            radius_px: 7.5,
            threshold: 0.05,
        }
    );
    assert_eq!(
        scaled.layers[0].filters[5],
        SmartFilter::SurfaceBlur {
            radius_px: 12.5,
            threshold: 0.1,
        }
    );

    // LayerEffects
    let fx = &scaled.layers[0].effects;
    assert!((fx.drop_shadow.offset_px[0] - 10.0).abs() < 1e-5);
    assert!((fx.drop_shadow.offset_px[1] + 15.0).abs() < 1e-5);
    assert!((fx.drop_shadow.blur_px - 20.0).abs() < 1e-5);
    assert!((fx.drop_shadow.spread_px - 5.0).abs() < 1e-5);
    assert!((fx.drop_shadow.opacity - 0.75).abs() < 1e-5);
    assert!((fx.outer_glow.blur_px - 30.0).abs() < 1e-5);
    assert!((fx.outer_glow.spread_px - 7.5).abs() < 1e-5);
    assert!((fx.inner_glow.blur_px - 12.5).abs() < 1e-5);
    assert!((fx.stroke.width_px - 7.5).abs() < 1e-5);

    // Text layer
    if let ComposeLayerKind::Text(spec) = &scaled.layers[1].kind {
        assert!((spec.font_size_px - 100.0).abs() < 1e-5);
        assert!((spec.letter_spacing - 5.0).abs() < 1e-5);
        assert!((spec.stroke_width_px - 6.25).abs() < 1e-5);
        assert!((spec.shadow_offset_px[0] - 7.5).abs() < 1e-5);
        assert!((spec.shadow_offset_px[1] - 12.5).abs() < 1e-5);
    } else {
        panic!("expected Text layer");
    }

    // Line shape
    if let ComposeLayerKind::Shape {
        kind:
            VectorShapeKind::Line {
                thickness_px,
                start_uv,
                end_uv,
            },
        stroke_width_px,
        ..
    } = &scaled.layers[2].kind
    {
        assert!((*thickness_px - 10.0).abs() < 1e-5);
        assert!((*stroke_width_px - 5.0).abs() < 1e-5);
        assert_eq!(*start_uv, [0.1, 0.2]);
        assert_eq!(*end_uv, [0.9, 0.8]);
    } else {
        panic!("expected Line shape layer");
    }

    // Original document was not mutated.
    assert!((doc.layers[0].effects.drop_shadow.blur_px - 8.0).abs() < 1e-5);
}

#[test]
fn legacy_rawrcomp_json_deserializes_cleanly_and_liquify_respects_selection() {
    // Minimal v1 JSON missing every newly added field (effects, blend_if, mask_linked,
    // parent_group_id, layer liquify, canvas, RetouchStroke target/sample fields,
    // Line start_uv/end_uv, TextLayerSpec font_family/bold/italic).
    let legacy_json = r#"{
            "schema_version": 1,
            "base_photo_path": null,
            "layers": [
                {
                    "id": "raw_base",
                    "name": "RAW Base",
                    "visible": true,
                    "locked": false,
                    "blend_mode": "normal",
                    "opacity": 1.0,
                    "fill_opacity": 1.0,
                    "clip_to_below": false,
                    "transform": {},
                    "mask": null,
                    "filters": [],
                    "kind": "smart_raw_base"
                },
                {
                    "id": "old_line",
                    "name": "Line",
                    "kind": {
                        "shape": {
                            "kind": { "line": { "thickness_px": 5.0 } },
                            "fill_rgba": [0.0, 0.0, 0.0, 0.0],
                            "stroke_rgba": [1.0, 1.0, 1.0, 1.0],
                            "stroke_width_px": 2.0
                        }
                    }
                },
                {
                    "id": "old_text",
                    "name": "Label",
                    "kind": {
                        "text": {
                            "text": "Legacy",
                            "font_size_px": 32.0
                        }
                    }
                }
            ],
            "retouch_strokes": [
                {
                    "id": 7,
                    "kind": { "erase": { "opacity": 0.8 } },
                    "points_uv": [[0.5, 0.5]],
                    "radius_uv": 0.05,
                    "hardness": 0.5
                }
            ]
        }"#;

    let parsed = ComposeDocument::from_json(legacy_json).expect("legacy json should parse");
    assert_eq!(parsed.layers.len(), 3);
    assert!(parsed.layers[0].mask_linked);
    assert!(parsed.layers[0].effects.is_empty());
    assert!(parsed.layers[0].blend_if.is_identity());
    assert!(parsed.layers[0].parent_group_id.is_none());
    assert!(parsed.layers[0].liquify.is_none());
    assert!(parsed.canvas.is_identity());
    assert_eq!(parsed.retouch_strokes[0].target_layer_id, None);
    assert!(!parsed.retouch_strokes[0].sample_all_layers);

    if let ComposeLayerKind::Shape {
        kind:
            VectorShapeKind::Line {
                thickness_px,
                start_uv,
                end_uv,
            },
        ..
    } = &parsed.layers[1].kind
    {
        assert!((*thickness_px - 5.0).abs() < 1e-5);
        assert_eq!(*start_uv, [0.15, 0.5]);
        assert_eq!(*end_uv, [0.85, 0.5]);
    } else {
        panic!("expected legacy Line shape");
    }

    if let ComposeLayerKind::Text(spec) = &parsed.layers[2].kind {
        assert_eq!(spec.font_family, "Sans");
        assert!(!spec.bold);
        assert!(!spec.italic);
    } else {
        panic!("expected legacy Text layer");
    }

    // Liquify selection mask: only right half (u >= 0.5) is selected.
    let sel_w = 32u32;
    let sel_h = 32u32;
    let mut sel = vec![0u8; (sel_w * sel_h) as usize];
    for y in 0..sel_h {
        for x in (sel_w / 2)..sel_w {
            sel[(y * sel_w + x) as usize] = 255;
        }
    }
    let mut mesh = LiquifyMesh::default();
    mesh.apply_stroke_with_selection(
        LiquifyTool::Push,
        [0.45, 0.5],
        [0.55, 0.5],
        0.25,
        1.0,
        Some((&sel, sel_w, sel_h)),
    );
    let inside = mesh.sample_displacement(0.6, 0.5);
    let outside = mesh.sample_displacement(0.35, 0.5);
    assert!(
        inside[0] > 0.02,
        "expected warp inside selection, got {inside:?}"
    );
    assert!(
        outside[0].abs() < 1e-5,
        "expected zero warp outside selection, got {outside:?}"
    );
}

#[test]
fn compose_document_clone_shares_pixel_and_mask_arc_buffers() {
    let mut doc = ComposeDocument::default();
    doc.layers[0].mask = Some(ComposeLayerMask::new(8, 8, vec![200u8; 64]));
    doc.layers.push(ComposeLayer {
        id: "pixel_cow".to_owned(),
        name: "Pixel CoW".to_owned(),
        mask: Some(ComposeLayerMask::solid(4, 4, 128)),
        kind: ComposeLayerKind::PixelLayer {
            width: 4,
            height: 4,
            rgba8: Arc::new(vec![42u8; 4 * 4 * 4]),
        },
        ..Default::default()
    });

    let mut cloned = doc.clone();

    // Cloned document shares the exact underlying Arc allocations for masks and pixel layers.
    let orig_base_mask = doc.layers[0].mask.as_ref().unwrap();
    let clone_base_mask = cloned.layers[0].mask.as_ref().unwrap();
    assert!(Arc::ptr_eq(
        &orig_base_mask.alpha_r8,
        &clone_base_mask.alpha_r8
    ));

    let orig_pix_mask = doc.layers[1].mask.as_ref().unwrap();
    let clone_pix_mask = cloned.layers[1].mask.as_ref().unwrap();
    assert!(Arc::ptr_eq(
        &orig_pix_mask.alpha_r8,
        &clone_pix_mask.alpha_r8
    ));

    let orig_rgba = match &doc.layers[1].kind {
        ComposeLayerKind::PixelLayer { rgba8, .. } => rgba8,
        _ => panic!("expected PixelLayer"),
    };
    let clone_rgba = match &cloned.layers[1].kind {
        ComposeLayerKind::PixelLayer { rgba8, .. } => rgba8,
        _ => panic!("expected PixelLayer"),
    };
    assert!(Arc::ptr_eq(orig_rgba, clone_rgba));

    // Copy-on-write on mask via alpha_mut() detaches only the mutated mask buffer.
    cloned.layers[0].mask.as_mut().unwrap().alpha_mut()[0] = 17;
    assert!(!Arc::ptr_eq(
        &doc.layers[0].mask.as_ref().unwrap().alpha_r8,
        &cloned.layers[0].mask.as_ref().unwrap().alpha_r8
    ));
    assert_eq!(doc.layers[0].mask.as_ref().unwrap().alpha_r8[0], 200);
    assert_eq!(cloned.layers[0].mask.as_ref().unwrap().alpha_r8[0], 17);
    // Unmutated layer mask and pixel buffer remain shared.
    assert!(Arc::ptr_eq(
        &doc.layers[1].mask.as_ref().unwrap().alpha_r8,
        &cloned.layers[1].mask.as_ref().unwrap().alpha_r8
    ));

    // Copy-on-write on pixel layer via Arc::make_mut detaches cleanly without affecting doc.
    if let ComposeLayerKind::PixelLayer { rgba8, .. } = &mut cloned.layers[1].kind {
        Arc::make_mut(rgba8)[0] = 255;
    }
    let (orig_rgba, clone_rgba) = match (&doc.layers[1].kind, &cloned.layers[1].kind) {
        (
            ComposeLayerKind::PixelLayer { rgba8: a, .. },
            ComposeLayerKind::PixelLayer { rgba8: b, .. },
        ) => (a, b),
        _ => panic!("expected PixelLayer"),
    };
    assert!(!Arc::ptr_eq(orig_rgba, clone_rgba));
    assert_eq!(orig_rgba[0], 42);
    assert_eq!(clone_rgba[0], 255);

    // Wire format stays 100% backwards-compatible with both "z8:..." and legacy u8 arrays.
    let json = doc.to_json_pretty().unwrap();
    assert!(json.contains("\"z8:"));
    let reloaded = ComposeDocument::from_json(&json).unwrap();
    assert_eq!(reloaded, doc);

    let legacy_mask_json = r#"{
            "width": 2,
            "height": 2,
            "inverted": false,
            "feather_px": 0.0,
            "alpha_r8": [0, 64, 192, 255]
        }"#;
    let legacy_mask: ComposeLayerMask = serde_json::from_str(legacy_mask_json).unwrap();
    assert_eq!(legacy_mask.alpha_r8.as_slice(), &[0, 64, 192, 255]);
}

#[test]
fn canvas_crop_spec_has_geometry_transform_ignores_guides() {
    let mut canvas = CanvasCropSpec::default();
    assert!(canvas.is_identity());
    assert!(!canvas.has_geometry_transform());

    // Ruler guides and snapping do not constitute a geometric pixel transform.
    canvas.guides_h.push(0.333);
    canvas.guides_v.push(0.666);
    canvas.snap_to_guides = false;
    assert!(!canvas.is_identity());
    assert!(!canvas.has_geometry_transform());

    // Sub-epsilon straighten angle is ignored.
    canvas.straighten_deg = 5e-5;
    assert!(!canvas.has_geometry_transform());

    // Non-zero straighten angle triggers geometry transform.
    canvas.straighten_deg = -1.25;
    assert!(canvas.has_geometry_transform());

    // Crop rectangle triggers geometry transform.
    let crop_only = CanvasCropSpec {
        crop_uv: Some([0.1, 0.1, 0.9, 0.9]),
        ..Default::default()
    };
    assert!(crop_only.has_geometry_transform());

    // Canvas size override triggers geometry transform.
    let size_only = CanvasCropSpec {
        canvas_size_override: Some([1920, 1080]),
        ..Default::default()
    };
    assert!(size_only.has_geometry_transform());
}

#[test]
fn compose_zlib_bomb_exceeding_limit_is_rejected() {
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use std::io::Write;

    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    let chunk = vec![0u8; 1024 * 1024];
    for _ in 0..256 {
        encoder.write_all(&chunk).unwrap();
    }
    encoder.write_all(&[0u8; 64]).unwrap();
    let compressed = encoder.finish().unwrap();

    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut b64 = String::with_capacity(compressed.len().div_ceil(3) * 4);
    let (chunks, rem) = compressed.as_chunks::<3>();
    for c in chunks {
        let n = (u32::from(c[0]) << 16) | (u32::from(c[1]) << 8) | u32::from(c[2]);
        b64.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        b64.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        b64.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        b64.push(TABLE[(n & 0x3F) as usize] as char);
    }
    if rem.len() == 1 {
        let n = u32::from(rem[0]) << 16;
        b64.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        b64.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        b64.push_str("==");
    } else if rem.len() == 2 {
        let n = (u32::from(rem[0]) << 16) | (u32::from(rem[1]) << 8);
        b64.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        b64.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        b64.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        b64.push('=');
    }

    let json = format!(
        r#"{{"width":1,"height":1,"inverted":false,"feather_px":0.0,"alpha_r8":"z8:{b64}"}}"#
    );
    let err = serde_json::from_str::<ComposeLayerMask>(&json)
        .expect_err("compose zlib bomb must be rejected");
    assert!(
        err.to_string().contains("exceeds limit"),
        "unexpected error: {err}"
    );
}

#[test]
fn generative_fill_layer_variants_switch_and_roundtrip_rawrcomp() {
    let v0 = Arc::new(vec![10u8; 4 * 4 * 4]);
    let v1 = Arc::new(vec![200u8; 4 * 4 * 4]);
    let mut layer = ComposeLayer {
        id: "gen_fill_1".to_owned(),
        name: "Gen Fill: red cabin".to_owned(),
        generative_fill: Some(GenerativeFillLayerData {
            prompt: "red cabin in snow".to_owned(),
            negative_prompt: "blurry".to_owned(),
            engine_label: "ONNX Realistic Vision V5.1".to_owned(),
            steps: 20,
            guidance_scale: 7.5,
            active_variant: 0,
            variants: vec![
                GenerativeFillVariant {
                    seed: 42,
                    rgba8: Arc::clone(&v0),
                },
                GenerativeFillVariant {
                    seed: 43,
                    rgba8: Arc::clone(&v1),
                },
            ],
        }),
        kind: ComposeLayerKind::PixelLayer {
            width: 4,
            height: 4,
            rgba8: Arc::clone(&v0),
        },
        ..Default::default()
    };

    assert!(layer.select_generative_fill_variant(1));
    assert!(!layer.select_generative_fill_variant(1));
    assert!(!layer.select_generative_fill_variant(99));
    if let ComposeLayerKind::PixelLayer { rgba8, .. } = &layer.kind {
        assert!(Arc::ptr_eq(rgba8, &v1));
    } else {
        panic!("expected PixelLayer");
    }

    let mut doc = ComposeDocument::default();
    doc.layers.push(layer);
    let json = serde_json::to_string(&doc).unwrap();
    let parsed: ComposeDocument = serde_json::from_str(&json).unwrap();
    assert_eq!(doc, parsed);
    let gf = parsed.layers[1].generative_fill.as_ref().unwrap();
    assert_eq!(gf.prompt, "red cabin in snow");
    assert_eq!(gf.active_variant, 1);
    assert_eq!(gf.variants.len(), 2);
}
