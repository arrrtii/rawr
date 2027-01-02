use super::{make_synthetic_linear_image, require_headless_gpu};
use rawr_core::{ColorReplacement, EditRecipe, LocalMask, MaskCombineOp, SubMask};

#[test]
fn replace_color_tracks_the_sample_preserves_shading_and_respects_mask() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };
    let raw = make_synthetic_linear_image(128, 64, |x, y| {
        if y >= 48 {
            return [0.02, 0.06, 0.42];
        }
        let k = if x < 20 { 0.45 } else { 1.0 };
        [0.38 * k, 0.12 * k, 0.05 * k]
    });
    let mut recipe = EditRecipe::default();
    gpu.pipeline
        .load_decoded_image(&gpu.device, &gpu.queue, &raw, &recipe, Default::default());
    let read = |gpu: &crate::HeadlessGpu, x, y| {
        gpu.pipeline
            .readback_pixel_f32(&gpu.device, &gpu.queue, x, y)
            .unwrap()
    };
    let base = read(&gpu, 36, 24);
    let outside = read(&gpu, 104, 24);
    let other = read(&gpu, 36, 56);
    let target = [38, 182, 146];
    let mut mask = LocalMask {
        sub_masks: vec![SubMask::LinearGradient {
            start: [0.45, 0.5],
            end: [0.6, 0.5],
            op: MaskCombineOp::Add,
        }],
        ..Default::default()
    };
    mask.adjustments.replacement = Some(ColorReplacement {
        source: std::array::from_fn(|i| (base[i] * 255.0).round() as u8),
        target,
        range: 48,
        amount: 100,
    });
    recipe.masks.push(mask);
    gpu.pipeline
        .update_develop(&gpu.device, &gpu.queue, &recipe, Default::default());
    let recolored = read(&gpu, 36, 24);
    let shadow = read(&gpu, 8, 24);
    for i in 0..3 {
        assert!(
            (recolored[i] - f32::from(target[i]) / 255.0).abs() < 0.025,
            "{base:?} -> {recolored:?}"
        );
    }
    assert!(
        shadow[1] < recolored[1] - 0.03 && shadow[1] > shadow[0],
        "{shadow:?}"
    );
    assert_eq!(read(&gpu, 104, 24), outside);
    assert_eq!(read(&gpu, 36, 56), other);
    recipe.masks[0]
        .adjustments
        .replacement
        .as_mut()
        .unwrap()
        .amount = 0;
    gpu.pipeline
        .update_develop(&gpu.device, &gpu.queue, &recipe, Default::default());
    assert_eq!(read(&gpu, 36, 24), base);
}
