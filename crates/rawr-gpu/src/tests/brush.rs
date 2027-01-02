use super::{make_synthetic_linear_image, require_headless_gpu};
use crate::OverlayOptions;
use rawr_core::{BrushDab, EditRecipe, LocalAdjustments, LocalMask, MaskCombineOp, SubMask};

fn brush_dab(i: usize) -> BrushDab {
    // Back-and-forth strokes at roughly the default spacing in a 3:2 photo.
    let x = i % 200;
    BrushDab {
        pos: [
            0.075 + x.min(200 - x) as f32 * 0.0085,
            0.06 + (i / 100 % 23) as f32 * 0.04,
        ],
        radius: 0.04,
        feather: 0.5,
        flow: 0.85,
    }
}

fn brush_recipe(dabs: Vec<BrushDab>) -> EditRecipe {
    let mut recipe = EditRecipe::default();
    recipe.masks.push(LocalMask {
        enabled: true,
        opacity: 1.0,
        sub_masks: vec![SubMask::Brush {
            dabs,
            auto_mask: false,
            op: MaskCombineOp::Add,
        }],
        adjustments: LocalAdjustments {
            exposure: 1.5,
            ..Default::default()
        },
        ..Default::default()
    });
    recipe
}

/// Manual measurement. Wait for a finished render and histogram on every iteration
/// so queue submission time alone cannot hide a slow shader.
#[test]
#[ignore = "hardware-dependent brush timings"]
fn measure_develop_brush() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };
    let img = make_synthetic_linear_image(1920, 1280, |x, y| {
        [x as f32 / 1920., y as f32 / 1280., 0.18]
    });
    let overlay = OverlayOptions {
        selected_mask_overlay: Some(0),
        ..Default::default()
    };
    gpu.pipeline.load_decoded_image(
        &gpu.device,
        &gpu.queue,
        &img,
        &EditRecipe::default(),
        overlay,
    );
    gpu.pipeline.poll_histogram(&gpu.device, true);
    println!("1920x1280, {}", gpu.pipeline.adapter_label());
    for count in [1, 32, 256, 1024, 4096] {
        let mut recipe = brush_recipe((0..count).map(brush_dab).collect());
        let mut ms = Vec::new();
        for i in 0..10 {
            if let SubMask::Brush { dabs, .. } = &mut recipe.masks[0].sub_masks[0] {
                dabs.push(brush_dab(count + i));
            }
            let start = std::time::Instant::now();
            gpu.pipeline
                .update_develop(&gpu.device, &gpu.queue, &recipe, overlay);
            gpu.pipeline.poll_histogram(&gpu.device, true);
            if i > 0 {
                ms.push(start.elapsed().as_secs_f64() * 1000.);
            }
        }
        ms.sort_by(f64::total_cmp);
        println!("{count} prior dabs, median {:.2} ms", ms[ms.len() / 2]);
        if ms[ms.len() / 2] > 160. {
            break;
        }
    }
}

#[test]
fn long_brush_skips_distant_dabs_without_reordering_the_stroke() {
    // Deterministic work bound, independent of GPU speed or a loaded CI runner.
    let recipe = brush_recipe((0..4096).map(brush_dab).collect());
    let (_, count, _, records, _) = crate::masks_pack::pack_masks(&recipe.masks, 1.5);
    assert_eq!(count as usize, records.len());
    for (i, record) in records.iter().filter(|r| r.header[0] == 2).enumerate() {
        let d = brush_dab(i);
        assert_eq!(record.p0, [d.pos[0], d.pos[1], d.radius, d.feather]);
        assert_eq!(record.p1[0], d.flow);
    }
    assert_eq!(records.iter().filter(|r| r.header[0] == 2).count(), 4096);

    for y in 0..21 {
        for x in 0..31 {
            let (u, v) = (x as f32 / 30., y as f32 / 20.);
            let mut cursor = 0;
            let mut visited = 0;
            while cursor < records.len() {
                let r = records[cursor];
                cursor += 1;
                visited += 1;
                let [left, top, right, bottom] = r.p0;
                if r.header[0] == 6 && (u < left || v < top || u > right || v > bottom) {
                    cursor += r.header[2] as usize;
                }
            }
            assert_eq!(cursor, records.len());
            assert!(visited < 512, "{visited} records visited at {u}, {v}");
        }
    }
}

#[test]
fn headless_gpu_brush_bounds_match_individual_dabs() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };
    let overlay = OverlayOptions {
        selected_mask_overlay: Some(0),
        ..Default::default()
    };
    for (w, h) in [(97, 53), (51, 101)] {
        let img = make_synthetic_linear_image(w, h, |x, y| {
            [x as f32 / w as f32, y as f32 / h as f32, 0.18]
        });
        gpu.pipeline.load_decoded_image(
            &gpu.device,
            &gpu.queue,
            &img,
            &EditRecipe::default(),
            overlay,
        );
        let mut render = |recipe: &EditRecipe| {
            gpu.pipeline
                .update_develop(&gpu.device, &gpu.queue, recipe, overlay);
            gpu.pipeline.poll_histogram(&gpu.device, true);
            gpu.pipeline
                .readback_after_rgba16_srgb(&gpu.device, &gpu.queue)
                .unwrap()
                .2
        };
        let mut dabs: Vec<_> = (0..317)
            .map(|i| {
                let mut dab = brush_dab(i);
                dab.pos[1] += 0.32;
                dab.radius *= 0.7 + (i % 5) as f32 * 0.25;
                dab.flow = 0.2 + 0.12 * (i % 7) as f32;
                dab.feather = (i % 9) as f32 / 8.;
                dab
            })
            .collect();
        dabs[0].pos = [0., 0.];
        dabs[316].pos = [1., 1.];
        for (op, inverted, auto_mask) in [
            (MaskCombineOp::Add, false, false),
            (MaskCombineOp::Add, false, true),
            (MaskCombineOp::Subtract, false, true),
            (MaskCombineOp::Intersect, true, false),
            (MaskCombineOp::Add, true, false),
            (MaskCombineOp::Subtract, true, false),
            (MaskCombineOp::Intersect, false, true),
        ] {
            let brush = |dabs| SubMask::Brush {
                dabs,
                auto_mask,
                op,
            };
            let mut recipe = brush_recipe(Vec::new());
            let mask = &mut recipe.masks[0];
            mask.sub_masks.clear();
            if op != MaskCombineOp::Add || inverted {
                mask.sub_masks.push(SubMask::LinearGradient {
                    start: [0., 0.],
                    end: [1., 1.],
                    op: MaskCombineOp::Add,
                });
            }
            let start = mask.sub_masks.len();
            mask.sub_masks.push(brush(dabs.clone()));
            mask.set_submask_inverted(start, inverted);
            // A later operation catches a jump over the end of the component.
            mask.sub_masks.push(SubMask::LinearGradient {
                start: [0., 0.85],
                end: [1., 0.6],
                op: MaskCombineOp::Subtract,
            });
            let actual = render(&recipe);
            // Single-dab components use the original straight-line evaluation.
            let mask = &mut recipe.masks[0];
            mask.sub_masks
                .splice(start..=start, dabs.iter().map(|d| brush(vec![*d])));
            mask.sub_mask_inverted.resize(start + dabs.len(), inverted);
            let expected = render(&recipe);
            let mismatch = actual.iter().zip(&expected).position(|(a, b)| a != b);
            assert_eq!(
                mismatch, None,
                "{w}x{h} {op:?} inverted={inverted} auto={auto_mask}"
            );
        }
    }
}
