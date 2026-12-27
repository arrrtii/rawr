//! ONNX neural object-removal inpainting (`LaMa-512` / `LaMa-512 FP16`) with DirectML CPU retry.

use super::preprocess::{resize_mask_maxpool_or_bilinear, resize_rgb_f32_bilinear};
use super::providers::{ModelSource, build_cpu_session};
use super::tensors::{create_input_tensor_at_index, resolve_input_hw, validate_rgb_nchw_output};
use super::{CachedSession, extract_tensor_as_f32, get_or_load_session};
use crate::models::{AiError, AiExecutionProvider, ModelSpec};
use ort::session::Session;
use ort::value::ValueType;
use std::path::Path;
use tracing::warn;

fn run_inpaint(
    session: &mut Session,
    spec: &ModelSpec,
    resized_rgb: &[[f32; 3]],
    resized_mask: &[f32],
    in_w: usize,
    in_h: usize,
) -> Result<(Vec<i64>, Vec<f32>), AiError> {
    let (mean, std) = spec.normalization.mean_std();
    let inv_std = [1.0 / std[0], 1.0 / std[1], 1.0 / std[2]];

    let hw = in_w * in_h;

    let separate_mask = session.inputs().len() >= 2;
    let packed_mask = !separate_mask
        && matches!(
            session.inputs().first().map(|o| o.dtype()),
            Some(ValueType::Tensor { shape, .. }) if shape.len() == 4 && shape[1] == 4
        );
    let channels = if packed_mask { 4 } else { 3 };
    let mut image = vec![0.0f32; channels * hw];
    let mut mask = Vec::with_capacity(if separate_mask { hw } else { 0 });
    for i in 0..hw {
        let m = if resized_mask[i] >= 0.25 { 1.0 } else { 0.0 };
        for c in 0..3 {
            image[c * hw + i] = (resized_rgb[i][c] * (1.0 - m) - mean[c]) * inv_std[c];
        }
        if separate_mask {
            mask.push(m);
        } else if packed_mask {
            image[3 * hw + i] = m;
        }
    }

    let image = create_input_tensor_at_index(session, 0, [1, channels, in_h, in_w], image)?;
    let outputs = if separate_mask {
        let mask = create_input_tensor_at_index(session, 1, [1, 1, in_h, in_w], mask)?;
        session.run(ort::inputs![image, mask])
    } else {
        session.run(ort::inputs![image])
    }
    .map_err(|e| AiError::Inference(format!("{} inpaint run failed: {e}", spec.name)))?;
    if outputs.len() == 0 {
        return Err(AiError::Inference(
            "Inpaint model returned zero outputs".to_owned(),
        ));
    }
    extract_tensor_as_f32(&outputs[0])
}

/// Runs ONNX neural object-removal inpainting (`LaMa-512` / `LaMa-512 FP16`) on a context ROI.
///
/// Supports both 2-input `(image [1, 3, H, W], mask [1, 1, H, W])` graphs and 1-input
/// (`[1, 3, H, W]` or `[1, 4, H, W]`) graphs in FP32 or FP16.
pub(crate) fn infer_inpaint_roi(
    roi_rgb: &[[f32; 3]],
    roi_mask: &[f32],
    roi_w: usize,
    roi_h: usize,
    spec: &ModelSpec,
    model_path: &Path,
) -> Result<(Vec<[f32; 3]>, String), AiError> {
    let cached = get_or_load_session(model_path)?;
    let mut guard = cached
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let (in_w, in_h) = resolve_input_hw(
        &guard.session,
        spec.input_width as usize,
        spec.input_height as usize,
    );
    let resized_rgb = resize_rgb_f32_bilinear(roi_rgb, roi_w, roi_h, in_w, in_h);
    let resized_mask = resize_mask_maxpool_or_bilinear(roi_mask, roi_w, roi_h, in_w, in_h);
    let run =
        |session: &mut Session| run_inpaint(session, spec, &resized_rgb, &resized_mask, in_w, in_h);
    // DirectML can load LaMa but reject a Fourier block's MatMul at run time.
    // Retry once and keep the working session for subsequent strokes.
    let (shape, data) = match run(&mut guard.session) {
        Err(err) if guard.provider == AiExecutionProvider::DirectML => {
            warn!(
                "DirectML inpainting failed for {} ({err}); retrying on CPU",
                spec.name
            );
            let (mut session, provider) =
                build_cpu_session(&spec.name, ModelSource::File(model_path))?;
            let result = run(&mut session)?;
            *guard = CachedSession { session, provider };
            result
        }
        result => result?,
    };
    let provider = guard.provider.label();
    drop(guard);

    let (out_w, out_h) = validate_rgb_nchw_output(&shape, data.len())?;
    let out_hw = out_w * out_h;

    // Auto-detect [0, 255] vs [-1, 1] vs [0, 1] output convention.
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &v in &data[..3 * out_hw] {
        if v.is_finite() {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
    }
    let map_val = |v: f32| -> f32 {
        if !v.is_finite() {
            return 0.0;
        }
        if max_v > 2.0 {
            (v / 255.0).clamp(0.0, 1.0)
        } else if min_v < -0.15 {
            (v * 0.5 + 0.5).clamp(0.0, 1.0)
        } else {
            v.clamp(0.0, 1.0)
        }
    };

    let mut out_rgb_model = vec![[0.0f32; 3]; out_hw];
    for i in 0..out_hw {
        out_rgb_model[i] = [
            map_val(data[i]),
            map_val(data[out_hw + i]),
            map_val(data[2 * out_hw + i]),
        ];
    }

    let filled_roi = resize_rgb_f32_bilinear(&out_rgb_model, out_w, out_h, roi_w, roi_h);
    let label = format!("ONNX {} • {provider}", spec.name);
    Ok((filled_roi, label))
}
