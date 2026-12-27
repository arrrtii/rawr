use super::denoise::sanitize_denoise_gain;
use super::denoise_raw::recover_rawnind_gain;
use super::faces::letterbox_rgb8_to_bgr_nchw_f32;
use super::preprocess::resize_mask_maxpool_or_bilinear;
use super::session_pool::{SessionLease, epoch_ns_to_instant, get_ort_env, session_now_ns};
use super::tensors::{create_typed_tensor_from_slice, extract_tensor_as_f32};
use ort::session::SessionInputValue;
use ort::value::{Shape, SymbolicDimensions, TensorElementType, ValueType};
use std::sync::atomic::{AtomicU64, Ordering, fence};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[test]
fn session_lease_refreshes_last_used_on_completion_drop() {
    let acquired_ns = session_now_ns();
    let last_used_ns = Arc::new(AtomicU64::new(acquired_ns));
    let cached = Arc::new(Mutex::new(()));

    let lease = SessionLease {
        cached: Arc::clone(&cached),
        last_used_ns: Arc::clone(&last_used_ns),
    };
    assert_eq!(Arc::strong_count(&cached), 2);
    // Deref lets callers lock the underlying session seamlessly.
    let _guard = lease
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    drop(_guard);

    // Simulate a long-running inference exceeding the idle threshold.
    std::thread::sleep(Duration::from_millis(35));
    assert_eq!(last_used_ns.load(Ordering::Acquire), acquired_ns);

    // Dropping the lease at inference completion refreshes `last_used_ns` atomically.
    drop(lease);
    assert_eq!(Arc::strong_count(&cached), 1);
    fence(Ordering::Acquire);
    let completed_ns = last_used_ns.load(Ordering::Acquire);
    assert!(
        completed_ns > acquired_ns,
        "expected completion timestamp ({completed_ns}) > acquisition timestamp ({acquired_ns})"
    );

    let completed_at = epoch_ns_to_instant(completed_ns);
    // Idle time measured from completion is tiny (far below the 35 ms inference duration).
    assert!(
        completed_at.elapsed() < Duration::from_millis(25),
        "session should appear freshly used immediately after lease drop"
    );
}

#[test]
fn sam_embedding_arc_slice_creates_zero_copy_fp32_and_typed_tensors() {
    let _ = get_ort_env().expect("ORT env should initialize");

    let emb = Arc::new(vec![1.25f32, -2.5, 3.75, 4.0]);
    let emb_hit = Arc::clone(&emb);
    assert!(Arc::ptr_eq(&emb, &emb_hit));

    let fp32_dtype = ValueType::Tensor {
        ty: TensorElementType::Float32,
        shape: Shape::new([1, 2, 2]),
        dimension_symbols: SymbolicDimensions::new([String::new(), String::new(), String::new()]),
    };
    let fp32_val = create_typed_tensor_from_slice(&fp32_dtype, vec![1, 2, 2], emb_hit.as_slice())
        .expect("FP32 tensor view creation should succeed");
    assert!(
        matches!(fp32_val, SessionInputValue::View(_)),
        "FP32 slice should produce a zero-copy borrowed TensorRef view"
    );
    let (shape, extracted) = extract_tensor_as_f32(&fp32_val).expect("extract FP32 view");
    assert_eq!(shape, vec![1, 2, 2]);
    assert_eq!(extracted, *emb);

    let fp16_dtype = ValueType::Tensor {
        ty: TensorElementType::Float16,
        shape: Shape::new([1, 2, 2]),
        dimension_symbols: SymbolicDimensions::new([String::new(), String::new(), String::new()]),
    };
    let fp16_val = create_typed_tensor_from_slice(&fp16_dtype, vec![1, 2, 2], emb_hit.as_slice())
        .expect("FP16 tensor creation should succeed");
    let (shape16, extracted16) = extract_tensor_as_f32(&fp16_val).expect("extract FP16");
    assert_eq!(shape16, vec![1, 2, 2]);
    assert_eq!(extracted16, *emb);
}

#[test]
fn rawnind_gain_clamps_extreme_values() {
    let pw = 8usize;
    let ph = 8usize;
    let packed_plane = pw * ph;
    let out_w = pw * 2;
    let out_h = ph * 2;
    let out_plane = out_w * out_h;
    let bounds = (0, 0, pw, ph);

    // Source Bayer CFA sites all at 0.5.
    let packed_input = vec![0.5f32; 4 * packed_plane];

    // Case 1: Model output tiny (5e-8) -> raw LS gain = 1e7 -> clamped to 1e4.
    let mut out_tiny = vec![5e-8f32; 3 * out_plane];
    let g_high = recover_rawnind_gain(&packed_input, &mut out_tiny, pw, ph, bounds).unwrap();
    assert!(
        (g_high - 1e4).abs() < 1e-6,
        "expected runaway high RawNIND gain clamped to 1e4, got {g_high}"
    );

    // Case 2: Model output huge (1e10) -> raw LS gain = 5e-11 -> clamped to 1e-9.
    let mut out_huge = vec![1e10f32; 3 * out_plane];
    let g_low = recover_rawnind_gain(&packed_input, &mut out_huge, pw, ph, bounds).unwrap();
    assert!(
        (g_low - 1e-9).abs() < 1e-15,
        "expected extreme tiny RawNIND gain clamped to 1e-9, got {g_low:e}"
    );

    // Case 3: Extreme negative model output (-5e-8) -> raw LS gain = -1e7 -> clamped to -1e4.
    let mut out_neg = vec![-5e-8f32; 3 * out_plane];
    let g_neg = recover_rawnind_gain(&packed_input, &mut out_neg, pw, ph, bounds).unwrap();
    assert!(
        (g_neg + 1e4).abs() < 1e-6,
        "expected runaway negative RawNIND gain clamped to -1e4, got {g_neg}"
    );

    // Case 4: Linear Rec.2020 denoise gain sanitizer strictly guards (0, inf) into [0.1, 10.0].
    assert_eq!(sanitize_denoise_gain(f64::NAN), 1.0);
    assert_eq!(sanitize_denoise_gain(f64::INFINITY), 1.0);
    assert_eq!(sanitize_denoise_gain(0.0), 1.0);
    assert_eq!(sanitize_denoise_gain(-3.0), 1.0);
    assert_eq!(sanitize_denoise_gain(0.005), 0.1);
    assert_eq!(sanitize_denoise_gain(500.0), 10.0);
    assert!((sanitize_denoise_gain(2.25) - 2.25).abs() < 1e-12);
}

#[test]
fn maxpool_mask_downsample_preserves_one_pixel_wire() {
    let src_w = 1024usize;
    let src_h = 1024usize;
    let mut mask = vec![0.0f32; src_w * src_h];
    // Draw a 1px horizontal wire across y = 511.
    for x in 0..src_w {
        mask[511 * src_w + x] = 1.0;
    }
    let down = resize_mask_maxpool_or_bilinear(&mask, src_w, src_h, 256, 256);
    let max_on_row = (0..256).map(|x| down[127 * 256 + x]).fold(0.0f32, f32::max);
    assert_eq!(
        max_on_row, 1.0,
        "1px wire must survive 4x downsampling via max-pooling"
    );
}

#[test]
fn yunet_letterbox_preserves_aspect_ratio() {
    // 640x320 (2:1 landscape) into 320x320 -> scaled 320x160, pad_x=0, pad_y=80.
    let rgb8 = vec![128u8; 640 * 320 * 3];
    let (tensor, pad_x, pad_y, scaled_w, scaled_h) =
        letterbox_rgb8_to_bgr_nchw_f32(&rgb8, 640, 320, 320, 320);
    assert_eq!(tensor.len(), 3 * 320 * 320);
    assert_eq!(pad_x, 0.0);
    assert_eq!(pad_y, 80.0);
    assert_eq!(scaled_w, 320.0);
    assert_eq!(scaled_h, 160.0);
    // Top padding bar must be 0, interior must be ~128.
    assert_eq!(tensor[0], 0.0);
    assert!((tensor[160 * 320 + 160] - 128.0).abs() < 1e-3);
}
