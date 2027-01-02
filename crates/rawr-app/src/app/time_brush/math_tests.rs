use super::{
    alignment,
    blend::{self, Backing, Effect, Mode, Plan},
    mask::{Brush, Paint},
};
use image::{Rgba, RgbaImage};
use rawr_core::ComposeLayerKind;
use std::sync::atomic::AtomicBool;

fn one(mode: Mode, src: &[[u8; 4]]) -> [u8; 4] {
    let mut out = [0; 4];
    let refs = src.chunks(1).collect::<Vec<_>>();
    blend::mix(&refs, mode, &mut out, &AtomicBool::new(false)).unwrap();
    out
}

#[test]
fn shutter_average_is_linear_and_trails_keep_one_samples_hue() {
    let dark = [0, 0, 0, 255];
    let light = [255; 4];
    assert_eq!(one(Mode::Smooth, &[dark, light]), [188, 188, 188, 255]);
    assert_eq!(
        one(Mode::Trails, &[[240, 10, 10, 255], [10, 230, 20, 255]]),
        [10, 230, 20, 255]
    );
    assert_eq!(one(Mode::Freeze, &[light]), light);
    assert_eq!(one(Mode::Clean, &[dark, light, dark]), dark);
    assert_eq!(
        one(Mode::Clean, &[dark, light, dark, light]),
        [128, 128, 128, 255]
    );
    assert_eq!(one(Mode::Smooth, &[dark, [0; 4]]), [0; 4]);
    assert_eq!(one(Mode::Clean, &[dark, light, [0; 4]]), [0; 4]);
    assert_eq!(
        one(Mode::Smooth, &[dark, [0; 4], light]),
        [188, 188, 188, 255]
    );
}

#[test]
fn sparse_and_dense_strokes_agree_and_undo_tracks_native_replay() {
    let size = [160, 80];
    let mut a = Paint::new(size);
    let mut b = Paint::new(size);
    let brush = Brush::default();
    a.draw(brush, [0.1, 0.5]);
    a.draw(brush, [0.9, 0.5]);
    for n in 10..=90 {
        b.draw(brush, [n as f32 / 100., 0.5]);
    }
    assert!(
        a.coverage
            .alpha
            .iter()
            .zip(&b.coverage.alpha)
            .all(|(&x, &y)| x.abs_diff(y) <= 1)
    );
    let center = 40 * 160 + 80;
    assert_eq!(a.coverage.alpha[center], 255);
    a.drawing = false;
    a.draw(
        Brush {
            erase: true,
            ..brush
        },
        [0.5, 0.5],
    );
    assert_eq!(a.coverage.alpha[center], 0);
    a.undo();
    assert_eq!(a.coverage.alpha[center], 255);
    a.redo();
    assert_eq!(a.coverage.alpha[center], 0);
    let native = a.path.raster([640, 320], &AtomicBool::new(false)).unwrap();
    assert_eq!(native.alpha[160 * 640 + 320], 0);
    assert_eq!(native.alpha[160 * 640 + 160], 255);
    a.fill(0);
    assert!(a.coverage.empty());
    a.undo();
    assert!(!a.coverage.empty());
    assert_eq!(
        a.path.raster(size, &AtomicBool::new(false)).unwrap().alpha,
        a.coverage.alpha
    );
}

#[test]
fn estimates_a_translation_and_rejects_flat_or_unrelated_photos() {
    let stop = AtomicBool::new(false);
    let scene = RgbaImage::from_fn(144, 96, |x, y| {
        let v = (((x / 9) * 61 + (y / 6) * 47 + (x / 9) * (y / 6) * 19) % 223) as u8;
        Rgba([v, v, v, 255])
    });
    let flat = RgbaImage::from_pixel(144, 96, Rgba([179, 179, 179, 255]));
    let shifted = RgbaImage::from_fn(144, 96, |x, y| {
        if x >= 4 && y < 93 {
            *scene.get_pixel(x - 4, y + 3)
        } else {
            Rgba([0, 0, 0, 255])
        }
    });
    let m = alignment::estimate(&scene, &shifted, &stop).unwrap();
    let corrected = alignment::warp(&shifted, m, &stop).unwrap();
    assert_eq!(corrected.get_pixel(55, 56), scene.get_pixel(55, 56));
    assert_eq!(corrected.get_pixel(143, 55)[3], 0);
    assert_eq!(corrected.get_pixel(55, 0)[3], 0);
    assert!(alignment::estimate(&flat, &flat, &stop).is_none());
    assert!(alignment::estimate(&scene, &flat, &stop).is_none());
}

#[test]
fn crop_native_mask_and_temp_backed_mix_match_at_offset() {
    let mut paint = Paint::new([128, 64]);
    paint.draw(Brush::default(), [0.25, 0.5]);
    let plan = || Plan {
        effect: Effect::all(2),
        strokes: paint.path.clone(),
        strength: 65,
    };
    let mut frames = [
        Some(Backing::store([0, 0, 0, 255].repeat(256 * 128), false).unwrap()),
        Some(Backing::store(vec![255; 256 * 128 * 4], true).unwrap()),
    ];
    let stop = AtomicBool::new(false);
    assert!(blend::layer(&mut frames, [256, 128], plan(), &mut 4, &stop).is_err());
    let layer = blend::layer(&mut frames, [256, 128], plan(), &mut 1_000_000, &stop).unwrap();
    let ComposeLayerKind::PixelLayer {
        width,
        height,
        rgba8,
    } = layer.kind
    else {
        panic!("expected a pixel layer");
    };
    assert!(width < 128 && height < 128);
    assert_eq!(&rgba8[..4], &[188, 188, 188, 255]);
    assert_eq!(layer.opacity, 0.65);
    let mask = layer.mask.unwrap();
    let center = (height / 2 * width + width / 2) as usize;
    assert_eq!(mask.alpha_r8[center], 255);
    assert_eq!(mask.alpha_r8[0], 0);
    assert!((layer.transform.offset_uv[0] + 0.25).abs() < 0.005);
    assert!((layer.transform.offset_uv[1]).abs() < 0.005);
}

#[test]
fn cancellation_stops_strokes_warp_and_blend() {
    let stop = AtomicBool::new(true);
    let mut paint = Paint::new([128, 64]);
    paint.draw(Brush::default(), [0.2, 0.5]);
    assert!(paint.path.raster([160, 128], &stop).is_none());
    assert!(alignment::warp(&RgbaImage::new(64, 48), Default::default(), &stop).is_none());
    assert!(blend::mix(&[&[[1; 4]]], Mode::Freeze, &mut [0; 4], &stop).is_none());
}
