//! Offline checks for downloaded weights. Point RAWR_TEST_MODELS_DIR at a
//! directory containing the four catalog files, then run
//! cargo test -p rawr-ai --test verify_catalog_live -- --ignored --test-threads=1
#![cfg(feature = "onnx")]

use half::f16;
use rawr_ai::{
    AiModelKind, ModelManager, ModelTier, clear_all_cached_sessions, inpaint_object_removal,
    super_resolution_2x,
};
use rawr_core::PhotoMetadata;
use rawr_decode::{DecodedImage, DecodedPixels};

fn manager(tier: ModelTier) -> ModelManager {
    let dir = std::env::var_os("RAWR_TEST_MODELS_DIR").expect("set RAWR_TEST_MODELS_DIR");
    ModelManager::new(dir.into()).with_preferred_tier(tier)
}

fn check_lama(tier: ModelTier) {
    let mgr = manager(tier);
    let spec = ModelManager::spec_for_tier(AiModelKind::ObjectRemove, tier);
    let (w, h) = (256usize, 192usize);
    let mut rgb = vec![];
    let mut mask = vec![];
    for y in 0..h {
        for x in 0..w {
            let is_object = x.abs_diff(w / 2) < 13 && y.abs_diff(h / 2) < 13;
            let is_mask = x.abs_diff(w / 2) < 17 && y.abs_diff(h / 2) < 17;
            rgb.extend(if is_object {
                [62000, 3000, 500, 65535]
            } else {
                [14000, 32000, 49000, 65535]
            });
            mask.push(if is_mask { 255 } else { 0 });
        }
    }
    // Exercise both initial execution and reuse after any provider retry.
    for _ in 0..2 {
        let result = inpaint_object_removal(&rgb, w as _, h as _, &mask, w as _, h as _, &mgr);
        let out = &result.rgba16_srgb;
        let i = 4 * (h / 2 * w + w / 2);
        println!(
            "{:?}: {} center {:?}",
            tier,
            result.engine_label,
            &out[i..i + 4]
        );
        assert!(
            result
                .engine_label
                .starts_with(&format!("ONNX {} • ", spec.name))
        );
        assert_eq!(out.len(), rgb.len());
        assert!(out[i] < 30000 && out[i + 1] > 20000 && out[i + 2] > 35000);
        for (n, p) in out.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(p[3], 65535);
            // The compositor feathers up to three pixels beyond the mask.
            if (n % w).abs_diff(w / 2) > 19 || (n / w).abs_diff(h / 2) > 19 {
                assert_eq!(p, &rgb[n * 4..n * 4 + 4]);
            }
        }
    }
    clear_all_cached_sessions();
}

fn check_sr(tier: ModelTier) {
    let mgr = manager(tier);
    let spec = ModelManager::spec_for_tier(AiModelKind::SuperResolution, tier);
    let (w, h) = (537u32, 89u32);
    let mut buf = vec![];
    for _ in 0..h {
        for x in 0..w {
            let a = if x < 180 {
                0.12
            } else if x < 390 {
                0.6
            } else {
                1.8
            };
            buf.extend([a, a, a, 1.].map(|v| f16::from_f32(v).to_bits()));
        }
    }
    let img = DecodedImage {
        width: w,
        height: h,
        pixels: DecodedPixels::LinearRec2020F16 { rgba_f16: buf },
        metadata: PhotoMetadata {
            width: w,
            height: h,
            display_name: "test.dng".into(),
            ..Default::default()
        },
    };
    let (out, label) = super_resolution_2x(&img, &mgr).expect("super_resolution_2x should succeed");
    println!("{tier:?}: {label} {}x{}", out.width, out.height);
    assert!(label.starts_with(&format!("ONNX {} • ", spec.name)));
    assert_eq!((out.width, out.height), (w * 2, h * 2));
    let DecodedPixels::LinearRec2020F16 { rgba_f16: data } = out.pixels else {
        panic!()
    };
    assert_eq!(data.len(), (w * h * 16) as usize);
    for p in data.as_chunks::<4>().0 {
        assert_eq!(p[3], f16::ONE.to_bits());
        assert!(p.iter().all(|v| f16::from_bits(*v).is_finite()));
    }
    for (x, val) in [(45, 0.12), (250, 0.6), (480, 1.8)] {
        let i = ((h * w * 2 + 2 * x) * 4) as usize;
        let px = data[i..i + 3]
            .iter()
            .map(|v| f16::from_bits(*v).to_f32())
            .collect::<Vec<_>>();
        println!("sample {x}: {px:?}");
        assert!(px.iter().all(|v| (*v - val).abs() < 0.15));
    }
    clear_all_cached_sessions();
}

#[test]
#[ignore = "requires downloaded ONNX weights"]
fn infer_lama_std() {
    check_lama(ModelTier::Standard)
}

#[test]
#[ignore = "requires downloaded ONNX weights"]
fn infer_lama_fp16() {
    check_lama(ModelTier::NvidiaCuda)
}

#[test]
#[ignore = "requires downloaded ONNX weights"]
fn infer_sr_std() {
    check_sr(ModelTier::Standard)
}

#[test]
#[ignore = "requires downloaded ONNX weights"]
fn infer_sr_fp16() {
    check_sr(ModelTier::NvidiaCuda)
}
