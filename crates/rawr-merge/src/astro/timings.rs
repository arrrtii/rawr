//! Opt-in timings for algorithm work on the preview grid. These exclude
//! file decoding, UI composition, GPU upload and the cost of frame analysis.
use super::{
    layers, restore,
    stack::{RobustStack, Sample},
};
use crate::LinearFrame;
use std::{sync::atomic::AtomicBool, time::Instant};

#[test]
#[ignore = "measure Astro integration, restoration and cached star amount in release mode"]
fn measure_preview_processing() {
    let stop = AtomicBool::new(false);
    let mut image = LinearFrame::zeros(1024, 684);
    let mut mask = vec![0; image.rgb.len()];
    let mut seed = 2039u32;
    for (i, p) in image.rgb.iter_mut().enumerate() {
        let x = (i % 1024) as f32;
        let y = (i / 1024) as f32;
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let d = (x % 48. - 24.).powi(2) + (y % 39. - 19.).powi(2);
        let star = (-d / 4.).exp();
        mask[i] = (star * 255.) as u8;
        *p = [0.009 + x * 1e-5 + 0.001 * (seed as f32 / u32::MAX as f32) + 0.4 * star; 3];
    }
    let start = Instant::now();
    let mut robust = RobustStack::new(image.width, image.height, 0.0002, 3.5).unwrap();
    for n in 0..12 {
        let drift = (n as f32 - 5.) * 0.00003;
        robust
            .push(
                Sample {
                    frame: &image,
                    warp: None,
                    sky: &[],
                    gain: 1.,
                    offset: [drift; 3],
                    weight: 1.,
                },
                &stop,
            )
            .unwrap();
    }
    let (mut output, counts) = robust.finish(&image, &stop).unwrap();
    eprintln!(
        "1024 x 684, 12 lights, robust integration {:?}",
        start.elapsed()
    );
    assert_eq!(counts.coverage[0], 12);
    let start = Instant::now();
    restore::apply(&mut output, 3., 3, 0.5, &stop).unwrap();
    eprintln!("Denoise and 3 iterations {:?}", start.elapsed());
    let start = Instant::now();
    let clean = layers::starless(&output, &mask, &stop).unwrap();
    eprintln!("Star reconstruction {:?}", start.elapsed());
    let mut samples = Vec::new();
    for i in 0..32 {
        let mut frame = output.clone();
        let start = Instant::now();
        layers::mix(&mut frame, &clean, i as f32 / 32., &stop).unwrap();
        samples.push(start.elapsed());
        std::hint::black_box(&frame);
    }
    samples.sort();
    eprintln!(
        "Cached star layer mix, median {:?}, p95 {:?}",
        samples[16], samples[30]
    );
}
