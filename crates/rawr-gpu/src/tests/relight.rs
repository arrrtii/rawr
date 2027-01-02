use super::{make_synthetic_linear_image, require_headless_gpu};
use crate::{HeadlessGpu, OverlayOptions};
use rawr_core::{EditRecipe, LightStyle, RelightDepth, Relighting, VirtualLight};

fn sample(gpu: &mut HeadlessGpu, recipe: &EditRecipe, x: u32) -> [f32; 3] {
    gpu.pipeline
        .update_develop(&gpu.device, &gpu.queue, recipe, OverlayOptions::default());
    let c = gpu
        .pipeline
        .readback_pixel_f32(&gpu.device, &gpu.queue, x, 64)
        .unwrap();
    [c[0], c[1], c[2]]
}

#[test]
fn relight_reuses_depth_and_renders_occlusion_multiple_lights_and_bypass() {
    let Some(mut gpu) = require_headless_gpu() else {
        return;
    };
    let image = make_synthetic_linear_image(128, 128, |x, _| {
        [if x.is_multiple_of(2) { 0.1 } else { 0.06 }; 3]
    });
    let mut recipe = EditRecipe::default();
    gpu.pipeline.load_decoded_image(
        &gpu.device,
        &gpu.queue,
        &image,
        &recipe,
        OverlayOptions::default(),
    );
    let baseline = sample(&mut gpu, &recipe, 32);
    let mut light = VirtualLight::preset(LightStyle::Softbox);
    light.position = [0.75, 0.5];
    light.direction_deg = 180.;
    light.distance = 20.;
    let mut scene = Relighting {
        enabled: true,
        geometry: Default::default(),
        depth: RelightDepth::new(128, 1, vec![32; 128]).unwrap(),
        lights: vec![light],
    };
    recipe.relight = Some(Box::new(scene.clone()));
    let exposed = sample(&mut gpu, &recipe, 32);
    assert!(
        exposed[1] > baseline[1] + 0.03,
        "{baseline:?} -> {exposed:?}"
    );
    let view = gpu.pipeline.relight_depth_view.clone();
    scene.lights[0].position = [0.26, 0.5];
    recipe.relight = Some(Box::new(scene.clone()));
    let near = sample(&mut gpu, &recipe, 32);
    assert!(near[1] > exposed[1] + 0.02);
    assert_eq!(view, gpu.pipeline.relight_depth_view);
    assert!(sample(&mut gpu, &recipe, 33)[1] < near[1] - 0.04);
    scene
        .lights
        .push(VirtualLight::preset(LightStyle::GoldenHour));
    recipe.relight = Some(Box::new(scene.clone()));
    let combined = sample(&mut gpu, &recipe, 32);
    assert!(combined[0] > near[0] + 0.02 && combined[0] > combined[2]);
    scene.lights = vec![light];
    let mut ridge = vec![32; 128];
    ridge[43..60].fill(255);
    scene.depth = RelightDepth::new(128, 1, ridge).unwrap();
    recipe.relight = Some(Box::new(scene));
    let shadow = sample(&mut gpu, &recipe, 32);
    assert!(shadow[1] < exposed[1] - 0.02, "{exposed:?} -> {shadow:?}");
    assert_ne!(view, gpu.pipeline.relight_depth_view);
    // Export restores the scene from a fresh sidecar allocation and runs at
    // full precision through the same GPU path as the interactive preview.
    let restored = EditRecipe::from_json(&recipe.to_json_pretty().unwrap()).unwrap();
    let (w, h, rgba) = gpu
        .pipeline
        .try_render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, &image, &restored)
        .unwrap();
    assert_eq!((w, h), (128, 128));
    let green = f32::from(rgba[(64 * 128 + 32) * 4 + 1]) / 65535.;
    assert!((shadow[1] - green).abs() < 0.001);
    recipe.relight.as_mut().unwrap().enabled = false;
    assert_eq!(sample(&mut gpu, &recipe, 32), baseline);
}

#[test]
#[ignore = "hardware-dependent interactive lighting timings"]
fn measure_relight_drag() {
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
    let map = RelightDepth::new(
        1024,
        768,
        (0..1024 * 768).map(|i| (i % 251) as u8).collect::<Vec<_>>(),
    )
    .unwrap();
    for count in [1, rawr_core::MAX_RELIGHT_LIGHTS] {
        recipe.relight = Some(Box::new(Relighting {
            enabled: true,
            geometry: Default::default(),
            depth: map.clone(),
            lights: vec![VirtualLight::preset(LightStyle::Softbox); count],
        }));
        let mut ms = Vec::new();
        for i in 0..31 {
            recipe.relight.as_mut().unwrap().lights[0].position = [0.25 + i as f32 * 0.01, 0.5];
            let t = std::time::Instant::now();
            gpu.pipeline.update_develop(
                &gpu.device,
                &gpu.queue,
                &recipe,
                OverlayOptions::default(),
            );
            gpu.pipeline.poll_histogram(&gpu.device, true);
            if i > 0 {
                ms.push(t.elapsed().as_secs_f64() * 1000.);
            }
        }
        ms.sort_by(f64::total_cmp);
        println!(
            "{} 1920x1280, {count} light(s), median {:.2} ms, p95 {:.2} ms",
            gpu.pipeline.adapter_label(),
            ms[15],
            ms[28]
        );
    }
}
