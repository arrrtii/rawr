use super::{make_synthetic_linear_image, require_headless_gpu};
use crate::OverlayOptions;
use rawr_core::{AiMaskSource, BrushDab, EditRecipe, LocalMask, MaskCombineOp, SubMask};

#[test]
fn subject_strands_follow_curves_reject_detached_lines_and_reuse_coverage() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };
    let (w, h) = (800, 640);
    let curve = |x: u32| 144.0 + (x as f32 - 476.).powi(2) * 0.002;
    let image = make_synthetic_linear_image(w, h, |x, y| {
        let hair = (1. - (y as f32 - curve(x)).abs() * 0.72).max(0.);
        let l = if x >= 480 {
            0.3
        } else if x >= 360 {
            0.16 + hair * 0.12 - if y == 320 { 0.1 } else { 0. }
        } else {
            0.16
        };
        if y == 480 && (260..=392).contains(&x) {
            [0.3; 3]
        } else {
            [l; 3]
        }
    });
    let mut recipe = EditRecipe::default();
    recipe.masks.push(LocalMask {
        sub_masks: vec![SubMask::Raster {
            source: Some(AiMaskSource::Target {
                target_id: "subject".into(),
            }),
            width: w,
            height: 1,
            alpha_r8: (0..w).map(|x| if x >= 480 { 255 } else { 0 }).collect(),
            op: MaskCombineOp::Add,
            label: "Subject".into(),
            subject_edges: Some(Box::default()),
            depth_selection: None,
        }],
        ..Default::default()
    });
    let overlay = OverlayOptions {
        selected_mask_overlay: Some(0),
        ..Default::default()
    };
    gpu.pipeline
        .load_decoded_image(&gpu.device, &gpu.queue, &image, &recipe, overlay);
    let evidence = gpu
        .pipeline
        .readback_matting_strands(&gpu.device, &gpu.queue)
        .unwrap();
    let at = |x: u32, y: u32| evidence[(y * w + x) as usize];
    let mut found = 0;
    for x in 370..456 {
        let y = curve(x).round() as u32;
        found += u32::from(at(x, y) > 50);
        assert!(at(x, 320) > 80);
        assert_eq!(at(x, y + 9), 0);
        assert_eq!(at(x, 480), 0);
    }
    assert!(found >= 80, "only {found} of 86 curve samples detected");
    let draws = gpu.pipeline.strands.draws;
    assert_eq!(draws, 1);
    let SubMask::Raster {
        subject_edges: Some(edges),
        ..
    } = &mut recipe.masks[0].sub_masks[0]
    else {
        unreachable!()
    };
    edges.settings.recovery = 1.;
    edges.settings.radius = 0.03;
    edges.settings.strokes.push(BrushDab {
        pos: [0.5, 0.5],
        radius: 0.03,
        feather: 0.5,
        flow: 1.,
    });
    gpu.pipeline
        .update_develop(&gpu.device, &gpu.queue, &recipe, overlay);
    assert_eq!(gpu.pipeline.strands.draws, draws);
    let SubMask::Raster {
        alpha_r8,
        source: Some(AiMaskSource::Target { target_id }),
        ..
    } = &mut recipe.masks[0].sub_masks[0]
    else {
        unreachable!()
    };
    *target_id = "background".into();
    for a in alpha_r8 {
        *a = 255 - *a;
    }
    gpu.pipeline
        .update_develop(&gpu.device, &gpu.queue, &recipe, overlay);
    let complement = gpu
        .pipeline
        .readback_matting_strands(&gpu.device, &gpu.queue)
        .unwrap();
    assert!(
        complement == evidence,
        "background must follow the same strands"
    );
    assert_eq!(gpu.pipeline.strands.draws, draws + 1);
    recipe.detail.denoise_luma = 20.;
    gpu.pipeline
        .update_develop(&gpu.device, &gpu.queue, &recipe, overlay);
    assert_eq!(gpu.pipeline.strands.draws, draws + 2);
}
