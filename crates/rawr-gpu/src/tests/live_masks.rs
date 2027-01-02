use super::{make_synthetic_linear_image, require_headless_gpu};
use crate::{GpuError, OverlayOptions};
use rawr_core::{ComposeDocument, ComposeLayerMask, EditRecipe, LocalMask, MaskCombineOp, SubMask};

#[test]
fn live_masks_share_final_coverage_and_protect_grading() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };
    let image = make_synthetic_linear_image(64, 32, |_, _| [0.2; 3]);
    let mut recipe = EditRecipe::default();
    let (_, _, neutral) = gpu
        .pipeline
        .try_render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, &image, &recipe)
        .unwrap();
    recipe.masks.push(LocalMask {
        id: "sky".into(),
        sub_masks: vec![SubMask::LinearGradient {
            start: [0.25, 0.5],
            end: [0.75, 0.5],
            op: MaskCombineOp::Add,
        }],
        ..Default::default()
    });
    recipe.masks.push(LocalMask {
        id: "land".into(),
        sub_masks: vec![SubMask::Linked {
            mask_id: "sky".into(),
            op: MaskCombineOp::Add,
        }],
        sub_mask_inverted: vec![true],
        ..Default::default()
    });
    recipe.masks[1].adjustments.protect_grading = true;
    recipe.color_grading.shadows.luminance = 90.;
    recipe.color_grading.midtones.luminance = 90.;
    recipe.color_grading.highlights.luminance = 90.;
    let (_, _, pixels) = gpu
        .pipeline
        .try_render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, &image, &recipe)
        .unwrap();
    assert!(pixels[0].abs_diff(neutral[0]) > 50);
    assert!(pixels[252].abs_diff(neutral[252]) < 10);
    let mut doc = ComposeDocument::default();
    let mut mask = ComposeLayerMask::solid(1, 1, 128);
    mask.develop_id = Some("land".into());
    doc.layers[0].mask = Some(mask);
    gpu.resolve_live_masks(&recipe, &mut doc).unwrap();
    let mask = doc.layers[0].mask.as_ref().unwrap();
    assert_eq!((mask.width, mask.height), (64, 32));
    assert_eq!(mask.alpha_r8[0], 0);
    assert_eq!(mask.alpha_r8[63], 255);
    recipe.masks[0].opacity = 0.5;
    gpu.resolve_live_masks(&recipe, &mut doc).unwrap();
    assert_eq!(doc.layers[0].mask.as_ref().unwrap().alpha_r8[0], 128);
    recipe.masks[0].opacity = 1.;
    gpu.pipeline.update_develop(
        &gpu.device,
        &gpu.queue,
        &recipe,
        OverlayOptions {
            mask_backdrop: Some([15, 20, 255]),
            selected_mask_overlay: Some(1),
            ..Default::default()
        },
    );
    let (_, _, proof) = gpu
        .pipeline
        .readback_after_rgba16_srgb(&gpu.device, &gpu.queue)
        .unwrap();
    assert!(proof[0].abs_diff(15 * 257) < 10);
    assert_eq!(proof[2], 65535);
    recipe.masks.remove(0);
    assert!(matches!(
        gpu.resolve_live_masks(&recipe, &mut doc),
        Err(GpuError::InvalidMaskLink(_))
    ));
}
