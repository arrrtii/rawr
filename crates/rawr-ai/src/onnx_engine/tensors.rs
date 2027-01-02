//! Dynamic FP16/FP32/Int tensor creation and extraction, output validation,
//! probability/depth normalization, and cosine-feathered tile grid helpers.

use crate::models::AiError;
use half::f16;
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Tensor, TensorElementType, TensorRef, Value, ValueType};
use rawr_color::REC2020_TO_SRGB;
use rayon::prelude::*;
use std::f32::consts::PI;

/// Returns `true` if `session`'s `input_idx`-th input tensor expects IEEE-754 `float16`.
fn session_input_expects_fp16(session: &Session, input_idx: usize) -> bool {
    matches!(
        session.inputs().get(input_idx).map(|o| o.dtype()),
        Some(ValueType::Tensor {
            ty: TensorElementType::Float16,
            ..
        })
    )
}

/// Returns `true` if `session`'s first input tensor expects IEEE-754 `float16`.
#[cfg(test)]
pub(crate) fn session_expects_fp16_input(session: &Session) -> bool {
    session_input_expects_fp16(session, 0)
}

/// Constructs an ONNX Runtime input [`DynValue`] matching `session`'s `input_idx`-th input dtype
/// (`Float16` via `half::f16` or `Float32`).
pub(super) fn create_input_tensor_at_index(
    session: &Session,
    input_idx: usize,
    shape: [usize; 4],
    data_f32: Vec<f32>,
) -> Result<DynValue, AiError> {
    if session_input_expects_fp16(session, input_idx) {
        let data_f16: Vec<f16> = data_f32.into_par_iter().map(f16::from_f32).collect();
        Tensor::from_array((shape, data_f16))
            .map(Value::into_dyn)
            .map_err(|e| AiError::Inference(format!("FP16 input tensor creation failed: {e}")))
    } else {
        Tensor::from_array((shape, data_f32))
            .map(Value::into_dyn)
            .map_err(|e| AiError::Inference(format!("FP32 input tensor creation failed: {e}")))
    }
}

/// Constructs a 2D `[1, 1]` conditioning tensor matching `session`'s `input_idx`-th input dtype
/// (`Float16` or `Float32`) for ISO-conditioned RAW models such as RawForge TreeNet.
pub(super) fn create_cond_tensor_at_index(
    session: &Session,
    input_idx: usize,
    value: f32,
) -> Result<DynValue, AiError> {
    if session_input_expects_fp16(session, input_idx) {
        Tensor::from_array(([1usize, 1usize], vec![f16::from_f32(value)]))
            .map(Value::into_dyn)
            .map_err(|e| AiError::Inference(format!("FP16 cond tensor creation failed: {e}")))
    } else {
        Tensor::from_array(([1usize, 1usize], vec![value]))
            .map(Value::into_dyn)
            .map_err(|e| AiError::Inference(format!("FP32 cond tensor creation failed: {e}")))
    }
}

/// Constructs an ONNX Runtime input [`DynValue`] matching `session`'s first input dtype
/// (`Float16` via `half::f16` or `Float32`).
pub(crate) fn create_input_tensor_for_session(
    session: &Session,
    shape: [usize; 4],
    data_f32: Vec<f32>,
) -> Result<DynValue, AiError> {
    create_input_tensor_at_index(session, 0, shape, data_f32)
}

/// Extracts an ONNX Runtime output tensor (`Float16` or `Float32`) uniformly into `(shape, Vec<f32>)`.
pub(crate) fn extract_tensor_as_f32(value: &DynValue) -> Result<(Vec<i64>, Vec<f32>), AiError> {
    match value.dtype() {
        ValueType::Tensor {
            ty: TensorElementType::Float16,
            ..
        } => {
            let (shape, data) = value.try_extract_tensor::<f16>().map_err(|e| {
                AiError::Inference(format!("Failed to extract FP16 output tensor: {e}"))
            })?;
            let f32_data: Vec<f32> = data.par_iter().map(|v| v.to_f32()).collect();
            Ok((shape.iter().copied().collect(), f32_data))
        }
        _ => {
            let (shape, data) = value.try_extract_tensor::<f32>().map_err(|e| {
                AiError::Inference(format!("Failed to extract FP32 output tensor: {e}"))
            })?;
            Ok((shape.iter().copied().collect(), data.to_vec()))
        }
    }
}

/// Resolves `(width, height)` from the session's first input tensor if static `[N, C, H, W]`,
/// falling back to `(default_w, default_h)` for dynamic dimensions.
pub(super) fn resolve_input_hw(
    session: &Session,
    default_w: usize,
    default_h: usize,
) -> (usize, usize) {
    if let Some(outlet) = session.inputs().first()
        && let ValueType::Tensor { shape, .. } = outlet.dtype()
        && shape.len() == 4
    {
        let h = if shape[2] > 0 {
            (shape[2] as usize).min(4096)
        } else {
            default_h
        };
        let w = if shape[3] > 0 {
            (shape[3] as usize).min(4096)
        } else {
            default_w
        };
        return (w.max(1), h.max(1));
    }
    (default_w.max(1), default_h.max(1))
}

/// Constructs an arbitrary-rank ONNX Runtime [`DynValue`] matching an input outlet's dtype
/// (`Float16`, `Float32`, `Int64`, or `Int32`).
pub(crate) fn create_typed_tensor(
    dtype: &ValueType,
    shape: Vec<usize>,
    data_f32: Vec<f32>,
) -> Result<DynValue, AiError> {
    match dtype {
        ValueType::Tensor {
            ty: TensorElementType::Float16,
            ..
        } => {
            let data_f16: Vec<f16> = data_f32.into_par_iter().map(f16::from_f32).collect();
            Tensor::from_array((shape, data_f16))
                .map(Value::into_dyn)
                .map_err(|e| AiError::Inference(format!("FP16 tensor creation failed: {e}")))
        }
        ValueType::Tensor {
            ty: TensorElementType::Int64,
            ..
        } => {
            let data_i64: Vec<i64> = data_f32.into_iter().map(|v| v.round() as i64).collect();
            Tensor::from_array((shape, data_i64))
                .map(Value::into_dyn)
                .map_err(|e| AiError::Inference(format!("Int64 tensor creation failed: {e}")))
        }
        ValueType::Tensor {
            ty: TensorElementType::Int32,
            ..
        } => {
            let data_i32: Vec<i32> = data_f32.into_iter().map(|v| v.round() as i32).collect();
            Tensor::from_array((shape, data_i32))
                .map(Value::into_dyn)
                .map_err(|e| AiError::Inference(format!("Int32 tensor creation failed: {e}")))
        }
        _ => Tensor::from_array((shape, data_f32))
            .map(Value::into_dyn)
            .map_err(|e| AiError::Inference(format!("FP32 tensor creation failed: {e}"))),
    }
}

/// Constructs an arbitrary-rank ONNX Runtime [`SessionInputValue`] from a borrowed `f32`
/// slice matching an input outlet's dtype: zero-copy [`TensorRef`] view for `Float32`, or
/// direct conversion for `Float16` / `Int64` / `Int32` without cloning the source slice.
pub(super) fn create_typed_tensor_from_slice<'a>(
    dtype: &ValueType,
    shape: Vec<usize>,
    data_f32: &'a [f32],
) -> Result<SessionInputValue<'a>, AiError> {
    match dtype {
        ValueType::Tensor {
            ty: TensorElementType::Float16,
            ..
        } => {
            let data_f16: Vec<f16> = data_f32.par_iter().map(|&v| f16::from_f32(v)).collect();
            Tensor::from_array((shape, data_f16))
                .map(SessionInputValue::from)
                .map_err(|e| AiError::Inference(format!("FP16 tensor creation failed: {e}")))
        }
        ValueType::Tensor {
            ty: TensorElementType::Int64,
            ..
        } => {
            let data_i64: Vec<i64> = data_f32.iter().map(|&v| v.round() as i64).collect();
            Tensor::from_array((shape, data_i64))
                .map(SessionInputValue::from)
                .map_err(|e| AiError::Inference(format!("Int64 tensor creation failed: {e}")))
        }
        ValueType::Tensor {
            ty: TensorElementType::Int32,
            ..
        } => {
            let data_i32: Vec<i32> = data_f32.iter().map(|&v| v.round() as i32).collect();
            Tensor::from_array((shape, data_i32))
                .map(SessionInputValue::from)
                .map_err(|e| AiError::Inference(format!("Int32 tensor creation failed: {e}")))
        }
        _ => TensorRef::from_array_view((shape, data_f32))
            .map(SessionInputValue::from)
            .map_err(|e| AiError::Inference(format!("FP32 tensor view creation failed: {e}"))),
    }
}

/// Extracts `(width, height, slice)` for a single-channel 2D/3D/4D output tensor (`[H, W]`,
/// `[1, H, W]`, or `[1, 1, H, W]`).
pub(super) fn extract_single_channel_map<'a>(
    shape: &[i64],
    data: &'a [f32],
) -> Result<(usize, usize, &'a [f32]), AiError> {
    let (h, w) = match shape.len() {
        4 => (shape[2], shape[3]),
        3 => (shape[1], shape[2]),
        2 => (shape[0], shape[1]),
        _ => {
            return Err(AiError::Inference(format!(
                "Unexpected output tensor rank {} (shape {:?})",
                shape.len(),
                shape
            )));
        }
    };

    if h <= 0 || w <= 0 {
        return Err(AiError::Inference(format!(
            "Invalid output tensor spatial dims: {:?})",
            shape
        )));
    }
    let (w, h) = (w as usize, h as usize);
    let hw = w.checked_mul(h).ok_or_else(|| {
        AiError::Inference(format!(
            "Output tensor spatial dimensions overflow: {:?}",
            shape
        ))
    })?;
    if data.len() < hw {
        return Err(AiError::Inference(format!(
            "Output tensor buffer too small: got {}, expected at least {}",
            data.len(),
            hw
        )));
    }
    Ok((w, h, &data[..hw]))
}

/// Normalizes raw mask predictions into `[0, 1]`: applies exact sigmoid `1 / (1 + exp(-v))`
/// when values fall outside `[-0.05, 1.05]` (unbounded logits such as BiRefNet-Lite / BEN2),
/// and passes calibrated `[0, 1]` probabilities (such as RMBG-1.4) through cleanly.
pub(crate) fn normalize_probability_map(raw: &[f32]) -> Vec<f32> {
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &v in raw {
        if v.is_finite() {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
    }

    if !min_v.is_finite() || !max_v.is_finite() {
        return vec![0.0; raw.len()];
    }

    if min_v < -0.05 || max_v > 1.05 {
        raw.iter()
            .map(|&v| {
                if v.is_finite() {
                    1.0 / (1.0 + (-v.clamp(-40.0, 40.0)).exp())
                } else {
                    0.0
                }
            })
            .collect()
    } else {
        raw.iter()
            .map(|&v| {
                if v.is_finite() {
                    v.clamp(0.0, 1.0)
                } else {
                    0.0
                }
            })
            .collect()
    }
}

/// Normalizes a continuous depth map using 2nd–98th percentile bounds so outliers
/// never crush the mid-range depth gradient.
pub(super) fn normalize_percentile_2_98(raw: &[f32]) -> Vec<f32> {
    let mut finite: Vec<f32> = raw.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return vec![0.0; raw.len()];
    }
    finite.sort_by(|a, b| a.total_cmp(b));
    let n = finite.len();
    let lo = finite[(n as f32 * 0.02) as usize];
    let hi = finite[((n as f32 * 0.98) as usize).min(n.saturating_sub(1))];
    let span = hi - lo;

    if span > 1e-5 {
        raw.iter()
            .map(|&v| {
                if v.is_finite() {
                    ((v - lo) / span).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            })
            .collect()
    } else {
        vec![0.5; raw.len()]
    }
}

pub(super) fn validate_rgb_nchw_output(
    shape: &[i64],
    data_len: usize,
) -> Result<(usize, usize), AiError> {
    if shape.len() != 4 || shape[1] != 3 || shape[2] <= 0 || shape[3] <= 0 {
        return Err(AiError::Inference(format!(
            "Expected [1, 3, H, W] RGB denoise output, got {:?}",
            shape
        )));
    }
    let h = shape[2] as usize;
    let w = shape[3] as usize;
    let expected = h
        .checked_mul(w)
        .and_then(|hw| hw.checked_mul(3))
        .ok_or_else(|| {
            AiError::Inference(format!(
                "Denoise output tensor dimensions overflow: {:?}",
                shape
            ))
        })?;
    if data_len < expected {
        return Err(AiError::Inference(format!(
            "Denoise output tensor too small: got {}, expected {}",
            data_len, expected
        )));
    }
    Ok((w, h))
}

pub(super) fn tile_starts(dim: usize, tile: usize, stride: usize) -> Vec<usize> {
    if dim <= tile {
        return vec![0];
    }
    let mut starts = Vec::new();
    let mut pos = 0usize;
    while pos + tile < dim {
        starts.push(pos);
        pos += stride;
    }
    let last = dim - tile;
    if starts.last().copied() != Some(last) {
        starts.push(last);
    }
    starts
}

/// Builds 1D cosine-feathered tile weights along one axis.
///
/// Edges that touch an adjacent tile fade smoothly from ~0 to 1 across `overlap` pixels,
/// while edges on the image boundary stay at full `1.0` weight.
pub(super) fn make_tile_axis_weights(
    tile_len: usize,
    overlap: usize,
    fade_start: bool,
    fade_end: bool,
) -> Vec<f32> {
    let mut w = vec![1.0f32; tile_len];
    if overlap == 0 {
        return w;
    }
    let ramp = overlap.min(tile_len);
    if fade_start {
        for (i, slot) in w.iter_mut().enumerate().take(ramp) {
            let t = (i as f32 + 0.5) / ramp as f32;
            *slot *= (0.5 - 0.5 * (PI * t).cos()).max(1e-4);
        }
    }
    if fade_end {
        for i in 0..ramp {
            let t = (i as f32 + 0.5) / ramp as f32;
            let idx = tile_len - 1 - i;
            w[idx] *= (0.5 - 0.5 * (PI * t).cos()).max(1e-4);
        }
    }
    w
}

/// Sanitizes a single normalized ONNX output value into `[0.0, 1.0]`, replacing any
/// non-finite (`NaN`, `±Inf`) values with `0.0`.
#[inline]
pub(super) fn sanitize_unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Sanitizes a Linear Rec.2020 radiance channel for IEEE-754 `f16` packing (`[0.0, 65504.0]`).
#[inline]
pub(super) fn sanitize_f16_bits(v: f32) -> u16 {
    let clean = if v.is_finite() {
        v.clamp(0.0, 65504.0)
    } else {
        0.0
    };
    f16::from_f32(clean).to_bits()
}

/// Computes the out-of-gamut / HDR linear-sRGB residual `v - clamp(v, 0, 1)` for a Linear
/// Rec.2020 pixel on the fly without allocating a separate full-resolution residual buffer.
#[inline]
pub(super) fn linear_srgb_residual(rec: [f32; 3]) -> [f32; 3] {
    let lin_srgb = REC2020_TO_SRGB.mul_vec(rec);
    let res = |v: f32| {
        if v.is_finite() {
            v - v.clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    [res(lin_srgb[0]), res(lin_srgb[1]), res(lin_srgb[2])]
}
