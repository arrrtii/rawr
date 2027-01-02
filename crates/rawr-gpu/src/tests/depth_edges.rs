use super::{make_synthetic_linear_image, require_headless_gpu};
use crate::OverlayOptions;
use rawr_core::{AiMaskSource, DepthSelection, EditRecipe, LocalMask, MaskCombineOp, SubMask};

#[test]
fn depth_pin_keeps_mixed_edge_pixels_and_single_pixel_strands_on_both_planes() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };
    let (w, h) = (1024, 160);
    // Measure coverage via the overlay against constant grey. A distant flat
    // object and a half-covered silhouette both have depth 128. Only the
    // silhouette should respond to either the foreground or background pin.
    let image = make_synthetic_linear_image(w, h, |_, _| [0.18; 3]);
    let mut alpha_r8 = Vec::new();
    for y in 0..h {
        for x in 0..w {
            alpha_r8.push(match (x, y) {
                (32..=96, _) => 128,
                (180..=509, 52) => 105,  // fine strand over the background
                (513..=880, 108) => 150, // gap between foreground hairs
                (0..=509, _) => 25,
                (510, _) => 76,
                (511, _) => 128,
                (512, _) => 179,
                _ => 230,
            });
        }
    }
    let overlay = OverlayOptions {
        selected_mask_overlay: Some(0),
        ..Default::default()
    };
    let mut recipe = EditRecipe::default();
    recipe.masks.push(LocalMask {
        sub_masks: vec![SubMask::Raster {
            label: "AI Depth".into(),
            width: w,
            height: h,
            alpha_r8,
            op: MaskCombineOp::Add,
            depth_selection: None,
            subject_edges: None,
            source: Some(AiMaskSource::Target {
                target_id: "depth".into(),
            }),
        }],
        ..Default::default()
    });
    gpu.pipeline
        .load_decoded_image(&gpu.device, &gpu.queue, &image, &recipe, overlay);
    let mut render = |selection| {
        let SubMask::Raster {
            depth_selection, ..
        } = &mut recipe.masks[0].sub_masks[0]
        else {
            unreachable!()
        };
        *depth_selection = selection;
        gpu.pipeline
            .update_develop(&gpu.device, &gpu.queue, &recipe, overlay);
        gpu.pipeline.poll_histogram(&gpu.device, true);
        let (_, _, buf) = gpu
            .pipeline
            .readback_after_rgba16_srgb(&gpu.device, &gpu.queue)
            .unwrap();
        assert_eq!(gpu.pipeline.raster_mask_upload_count(), 1);
        [
            (256, 80),
            (510, 80),
            (511, 80),
            (512, 80),
            (768, 80),
            (64, 80),
            (256, 52),
            (768, 108),
        ]
        .map(|(x, y)| f32::from(buf[(y * w as usize + x) * 4]))
    };
    let original = render(None);
    let near = render(Some(DepthSelection {
        point: [0.75, 0.5],
        ..Default::default()
    }));
    let far = render(Some(DepthSelection {
        point: [0.25, 0.5],
        ..Default::default()
    }));
    assert!(near[4] > near[0] + 5000. && far[0] > far[4] + 5000.);
    for plane in [near, far] {
        assert!((plane[5] - near[0]).abs() < 150., "{plane:?}");
        for (i, expected) in [(1, 0.25), (2, 0.5), (3, 0.75), (6, 0.39), (7, 0.61)] {
            let coverage = (plane[i] - plane[0]) / (plane[4] - plane[0]);
            assert!(
                (coverage - expected).abs() < 0.12,
                "index {i}: {coverage} in {plane:?}"
            );
        }
    }
    assert_eq!(render(None), original);
}
