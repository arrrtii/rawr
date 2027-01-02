use super::{make_synthetic_linear_image, require_headless_gpu};
use crate::{HeadlessGpu, OverlayOptions};
use rawr_core::{ColorAnchor, EditRecipe};

fn pixel(gpu: &HeadlessGpu, x: u32) -> [f32; 3] {
    let c = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, x, 40)
        .unwrap();
    [c[0], c[1], c[2]]
}

fn close(a: [f32; 3], b: [f32; 3]) {
    for (x, y) in a.into_iter().zip(b) {
        assert!((x - y).abs() < 0.003, "{a:?} differs from {b:?}");
    }
}

#[test]
fn color_anchors_follow_the_source_through_later_edits_and_respect_scope() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };
    let image = make_synthetic_linear_image(160, 81, |x, _| {
        if x < 100 {
            [0.4, 0.12, 0.12]
        } else {
            [0.08, 0.12, 0.42]
        }
    });
    let base = EditRecipe::default();
    let mut recipe = EditRecipe {
        exposure: 0.8,
        temperature: 36.,
        saturation: -55.,
        ..Default::default()
    };
    let update = |gpu: &mut HeadlessGpu, recipe: &EditRecipe| {
        gpu.pipeline
            .update_develop(&gpu.device, &gpu.queue, recipe, OverlayOptions::default());
    };
    gpu.pipeline.load_decoded_image(
        &gpu.device,
        &gpu.queue,
        &image,
        &base,
        OverlayOptions::default(),
    );
    let red = pixel(&gpu, 24);
    let blue = pixel(&gpu, 132);
    update(&mut gpu, &recipe);
    let red_edited = pixel(&gpu, 24);
    let blue_edited = pixel(&gpu, 132);
    assert!((red[1] - red_edited[1]).abs() > 0.03);
    assert!((blue[0] - blue_edited[0]).abs() > 0.03);

    recipe
        .color_anchors
        .push(ColorAnchor::new([24. / 159., 0.5], red));
    update(&mut gpu, &recipe);
    close(pixel(&gpu, 24), red);
    close(pixel(&gpu, 75), red);
    close(pixel(&gpu, 132), blue_edited);

    recipe.color_anchors[0].radius = 25.;
    recipe
        .color_anchors
        .push(ColorAnchor::new([132. / 159., 0.5], blue));
    update(&mut gpu, &recipe);
    close(pixel(&gpu, 24), red);
    close(pixel(&gpu, 75), red_edited);
    close(pixel(&gpu, 132), blue);

    recipe.color_anchors[0].strength = 50.;
    recipe.color_anchors[1].tone = 0.;
    update(&mut gpu, &recipe);
    close(
        pixel(&gpu, 24),
        std::array::from_fn(|i| (red[i] + red_edited[i]) * 0.5),
    );
    let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    assert!((luma(pixel(&gpu, 132)) - luma(blue_edited)).abs() < 0.003);

    for a in &mut recipe.color_anchors {
        a.enabled = false;
    }
    update(&mut gpu, &recipe);
    assert_eq!(pixel(&gpu, 24), red_edited);
    assert_eq!(pixel(&gpu, 132), blue_edited);

    // Exercise the final probe lane and ensure overlapping protection is not
    // cumulative. Sampling a corner also tests clamped 5x5 read coordinates.
    recipe.color_anchors = vec![ColorAnchor::new([0., 0.], red); rawr_core::MAX_COLOR_ANCHORS - 1];
    recipe.color_anchors.push(ColorAnchor::new([1., 1.], blue));
    update(&mut gpu, &recipe);
    close(pixel(&gpu, 24), red);
    close(pixel(&gpu, 132), blue);
    let (_, _, pixels) = gpu
        .pipeline
        .readback_after_rgba16_srgb(&gpu.device, &gpu.queue)
        .unwrap();
    let i = (40 * 160 + 24) * 4;
    close(
        std::array::from_fn(|c| f32::from(pixels[i + c]) / 65535.),
        red,
    );

    // HDR picks retain headroom above the SDR limit. Changing exposure must
    // preserve that bright target too, even though its UI swatch is clipped.
    let mut hdr = EditRecipe {
        hdr_edit: true,
        exposure: 3.,
        ..Default::default()
    };
    update(&mut gpu, &hdr);
    let uv = [24. / 159., 0.5];
    let mut tile = None;
    let poll = |cache: &mut _| {
        gpu.pipeline
            .poll_anchor_rgb(&gpu.device, &gpu.queue, cache, uv)
    };
    let initial = poll(&mut tile);
    gpu.device
        .poll(crate::wgpu::PollType::wait_indefinitely())
        .unwrap();
    let std::task::Poll::Ready(Some(target)) = poll(&mut tile) else {
        panic!("missing HDR anchor");
    };
    if initial.is_ready() {
        assert_eq!(initial, std::task::Poll::Ready(Some(target)));
    }
    assert!(target.iter().any(|&v| v > 1.), "{target:?}");
    hdr.color_anchors.push(ColorAnchor::new(uv, target));
    hdr.exposure = 0.;
    update(&mut gpu, &hdr);
    close(pixel(&gpu, 24), target);
}

#[test]
#[ignore = "hardware-dependent interactive color anchor timings"]
fn measure_color_anchor_drag() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };
    let image =
        make_synthetic_linear_image(1920, 1280, |x, y| [x as f32 / 1920., y as f32 / 1280., 0.2]);
    let mut recipe = EditRecipe::default();
    gpu.pipeline.load_decoded_image(
        &gpu.device,
        &gpu.queue,
        &image,
        &recipe,
        OverlayOptions::default(),
    );
    for count in [0, 1, rawr_core::MAX_COLOR_ANCHORS] {
        recipe.color_anchors = (0..count)
            .map(|i| {
                let x = 0.1 + i as f32 * 0.1;
                ColorAnchor::new([x, 0.5], [x, 0.5, 0.2])
            })
            .collect();
        let mut ms = Vec::new();
        for i in 0..31 {
            recipe.temperature = (i - 15) as f32;
            let start = std::time::Instant::now();
            gpu.pipeline.update_develop(
                &gpu.device,
                &gpu.queue,
                &recipe,
                OverlayOptions::default(),
            );
            gpu.pipeline.poll_histogram(&gpu.device, true);
            if i > 0 {
                ms.push(start.elapsed().as_secs_f64() * 1000.);
            }
        }
        ms.sort_by(f64::total_cmp);
        println!(
            "{} 1920x1280, {count} anchors, median {:.2} ms, p95 {:.2} ms",
            gpu.pipeline.adapter_label(),
            ms[15],
            ms[28]
        );
    }
}
