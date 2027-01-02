use super::*;
use std::collections::HashSet;
use std::fs;

#[test]
fn people_mask_part_all_has_unique_labels_and_twelve_parts() {
    assert_eq!(PeopleMaskPart::ALL.len(), 12);
    let mut labels = HashSet::new();
    let mut shorts = HashSet::new();
    for part in PeopleMaskPart::ALL {
        assert!(labels.insert(part.label()), "duplicate label {:?}", part);
        assert!(
            shorts.insert(part.short_label()),
            "duplicate short label {:?}",
            part
        );
    }
}

#[test]
fn compressed_raster_mask_roundtrips_and_accepts_legacy_u8_array() {
    let w = 512u32;
    let h = 512u32;
    let mut alpha = vec![0u8; (w * h) as usize];
    for y in 128..384 {
        for x in 128..384 {
            alpha[y * w as usize + x] = 255;
        }
    }
    let mask = crate::LocalMask {
        id: "m1".to_owned(),
        name: "Face Skin".to_owned(),
        sub_masks: vec![crate::SubMask::Raster {
            subject_edges: None,
            depth_selection: None,
            label: "Face Skin".to_owned(),
            width: w,
            height: h,
            alpha_r8: alpha,
            op: crate::MaskCombineOp::Add,
            source: Some(AiMaskSource::People {
                parts: vec![PeopleMaskPart::FaceSkin],
                person_index: Some(0),
            }),
        }],
        ..Default::default()
    };
    let json = serde_json::to_string(&mask).expect("serialize compressed raster mask");
    assert!(json.contains("\"z8:"), "expected z8 compressed payload");
    assert!(
        json.len() < 4096,
        "512x512 binary mask JSON should be tiny (<4 KB), got {} bytes",
        json.len()
    );
    let roundtrip: crate::LocalMask = serde_json::from_str(&json).expect("deserialize z8");
    assert_eq!(roundtrip, mask);

    let legacy = r#"{
            "kind": "raster",
            "label": "Legacy",
            "width": 2,
            "height": 2,
            "alpha_r8": [0, 128, 255, 64],
            "op": "add"
        }"#;
    let parsed: crate::SubMask = serde_json::from_str(legacy).expect("legacy array parses");
    match parsed {
        crate::SubMask::Raster {
            alpha_r8, source, ..
        } => {
            assert_eq!(alpha_r8, vec![0, 128, 255, 64]);
            assert_eq!(source, None);
        }
        _ => panic!("expected Raster submask"),
    }
}

#[test]
fn user_adaptive_preset_captures_and_roundtrips_semantic_masks() {
    let masks = vec![
        crate::LocalMask {
            id: "m1".to_owned(),
            name: "Retouch: Face Skin".to_owned(),
            enabled: true,
            raster_feather: 0.15,
            sub_masks: vec![crate::SubMask::Raster {
                subject_edges: None,
                depth_selection: None,
                label: "Face Skin".to_owned(),
                width: 4,
                height: 4,
                alpha_r8: vec![255; 16],
                op: crate::MaskCombineOp::Add,
                source: Some(AiMaskSource::People {
                    parts: vec![PeopleMaskPart::FaceSkin],
                    person_index: None,
                }),
            }],
            adjustments: LocalAdjustments {
                skin_smooth: 44.0,
                texture: -20.0,
                ..Default::default()
            },
            ..Default::default()
        },
        crate::LocalMask {
            id: "m2".to_owned(),
            name: "Manual Brush".to_owned(),
            enabled: true,
            sub_masks: vec![],
            ..Default::default()
        },
    ];
    let preset = UserAdaptivePreset::from_recipe_masks(
        "My Studio Portrait".to_owned(),
        "Adaptive: User".to_owned(),
        &masks,
    )
    .expect("captures semantic mask");
    assert_eq!(preset.layers.len(), 1);
    assert_eq!(preset.layers[0].name, "Retouch: Face Skin");
    assert!((preset.layers[0].adjustments.skin_smooth - 44.0).abs() < 1e-6);

    let dir = std::env::temp_dir().join(format!("rawr_test_user_adaptive_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    save_user_adaptive_presets(&dir, std::slice::from_ref(&preset)).expect("save");
    let loaded = load_user_adaptive_presets(&dir);
    assert_eq!(loaded, vec![preset]);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn builtin_auto_retouch_presets_have_unique_ids_and_valid_layers() {
    let presets = builtin_auto_retouch_presets();
    assert!(presets.len() >= 10);
    let mut ids = HashSet::new();
    for preset in &presets {
        assert!(ids.insert(preset.id), "duplicate preset id {}", preset.id);
        assert!(!preset.layers.is_empty());
        assert!(find_auto_retouch_preset(preset.id).is_some());
        for layer in &preset.layers {
            assert!(!layer.parts.is_empty());
            assert!((0.0..=1.0).contains(&layer.opacity));
            assert!((0.0..=1.0).contains(&layer.raster_feather));
            assert!((-1.0..=1.0).contains(&layer.raster_expand));
        }
        assert!(!preset.required_parts().is_empty());
    }
}

#[test]
fn local_adjustments_scaled_clamps_skin_smooth_and_texture() {
    let base = LocalAdjustments {
        exposure: 0.3,
        texture: -30.0,
        skin_smooth: 60.0,
        saturation: -55.0,
        ..Default::default()
    };
    let half = base.scaled(0.5);
    assert!((half.exposure - 0.15).abs() < 1e-6);
    assert!((half.texture - (-15.0)).abs() < 1e-6);
    assert!((half.skin_smooth - 30.0).abs() < 1e-6);
    assert!((half.saturation - (-27.5)).abs() < 1e-6);

    let double = base.scaled(2.0);
    assert!((double.skin_smooth - 100.0).abs() < 1e-6);
    assert!((double.saturation - (-100.0)).abs() < 1e-6);
}

#[test]
fn local_mask_deserializes_legacy_json_without_new_fields() {
    let legacy = r#"{
            "id": "mask_1",
            "name": "Face",
            "enabled": true,
            "inverted": false,
            "opacity": 1.0,
            "sub_masks": [],
            "adjustments": { "exposure": 0.25, "clarity": -10.0 }
        }"#;
    let parsed: crate::LocalMask = serde_json::from_str(legacy).expect("legacy json parses");
    assert_eq!(parsed.auto_group, None);
    assert_eq!(parsed.adjustments.texture, 0.0);
    assert_eq!(parsed.adjustments.skin_smooth, 0.0);
    assert!((parsed.adjustments.clarity - (-10.0)).abs() < 1e-6);
}
