//! Neural photo denoising dispatch, Linear Rec.2020 gain-matched pipeline,
//! and tiled sRGB restoration pipeline.

use super::denoise_raw::{infer_packed_bayer_denoise, infer_rawforge_linear_denoise};
use super::providers::provider_supports_large_tiles;
use super::tensors::{
    linear_srgb_residual, make_tile_axis_weights, resolve_input_hw, sanitize_f16_bits,
    sanitize_unit, tile_starts, validate_rgb_nchw_output,
};
use super::{create_input_tensor_for_session, extract_tensor_as_f32, get_or_load_session};
use crate::denoise::{decoded_to_linear_rec2020, pack_linear_rec2020_f16};
use crate::models::{
    AiError, AiExecutionProvider, DenoiseModelId, DenoiseModelSpec, DenoisePipelineKind, ModelSpec,
};
use half::f16;
use rawr_color::{REC2020_TO_SRGB, SRGB_TO_REC2020, linear_to_srgb, srgb_to_linear};
use rawr_core::CfaPattern;
use rawr_decode::{DecodedImage, DecodedPixels};
use rayon::prelude::*;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use tracing::info;

/// Runs tiled neural photo denoising (`NAFNet-SIDD-width64` or `SCUNet-PSNR`) over a [`DecodedImage`].
///
/// Uses `512x512` tiles on NVIDIA CUDA / TensorRT-RTX and Apple Silicon WebGPU/Metal (and `256x256`
/// tiles on DirectML / Linux WebGPU / CoreML / CPU) with `32px` cosine-feathered overlap so
/// full-res 45–60 MP RAWs denoise seamlessly with bounded VRAM, then converts back to Linear
/// Rec.2020 and blends by `strength`.
pub fn infer_neural_denoise(
    decoded: &DecodedImage,
    strength: f32,
    spec: &ModelSpec,
    model_path: &Path,
) -> Result<DecodedImage, AiError> {
    let cancel = AtomicBool::new(false);
    infer_neural_denoise_with_progress(decoded, strength, spec, model_path, &cancel, |_, _| {})
}

/// Runs tiled neural photo denoising with cooperative cancellation and per-tile progress callbacks.
///
/// Backwards-compatible wrapper accepting a legacy [`ModelSpec`] (sRGB tiled restoration).
pub fn infer_neural_denoise_with_progress(
    decoded: &DecodedImage,
    strength: f32,
    spec: &ModelSpec,
    model_path: &Path,
    cancel: &AtomicBool,
    on_progress: impl FnMut(usize, usize),
) -> Result<DecodedImage, AiError> {
    let denoise_spec = DenoiseModelSpec {
        id: DenoiseModelId::Auto,
        name: spec.name.clone(),
        filename: spec.filename.clone(),
        approx_size_mb: spec.approx_size_mb,
        description: spec.description.clone(),
        download_url: spec.download_url.clone(),
        pipeline: DenoisePipelineKind::SrgbTiled,
        tile_size: spec.recommended_tile_size,
        tile_overlap: 32,
        requires_bayer: false,
        normalization: spec.normalization,
        license: spec.license.clone(),
    };
    infer_denoise_spec_with_progress(
        decoded,
        strength,
        &denoise_spec,
        model_path,
        cancel,
        on_progress,
    )
}

/// Dispatches tiled neural denoising across all supported RAW-native and sRGB pipelines:
/// - [`DenoisePipelineKind::RawForgeLinearRec2020Iso`] (Linear Rec.2020 FP16 + EXIF ISO cond)
/// - [`DenoisePipelineKind::PackedBayerJointDemosaic`] (4-ch Bayer RGGB joint demosaic + denoise)
/// - [`DenoisePipelineKind::LinearRec2020GainMatched`] (Linear Rec.2020 with gain matching)
/// - [`DenoisePipelineKind::SrgbTiled`] (Post-demosaic sRGB tiled restoration)
pub fn infer_denoise_spec_with_progress(
    decoded: &DecodedImage,
    strength: f32,
    spec: &DenoiseModelSpec,
    model_path: &Path,
    cancel: &AtomicBool,
    on_progress: impl FnMut(usize, usize),
) -> Result<DecodedImage, AiError> {
    if cancel.load(Ordering::Acquire) {
        return Err(AiError::Cancelled);
    }

    match spec.pipeline {
        DenoisePipelineKind::RawForgeLinearRec2020Iso => {
            infer_rawforge_linear_denoise(decoded, strength, spec, model_path, cancel, on_progress)
        }
        DenoisePipelineKind::PackedBayerJointDemosaic => {
            infer_packed_bayer_denoise(decoded, strength, spec, model_path, cancel, on_progress)
        }
        DenoisePipelineKind::LinearRec2020GainMatched => {
            infer_linear_rec2020_denoise(decoded, strength, spec, model_path, cancel, on_progress)
        }
        DenoisePipelineKind::SrgbTiled => {
            infer_srgb_tiled_denoise(decoded, strength, spec, model_path, cancel, on_progress)
        }
    }
}

/// Builds the final denoised [`DecodedImage`] directly from an already-packed `rgba_f16` buffer,
/// avoiding an extra full-resolution Linear Rec.2020 `f32` intermediate allocation.
#[allow(clippy::too_many_arguments)]
pub(super) fn finalize_denoised_rgba_f16(
    decoded: &DecodedImage,
    rgba_f16: Vec<u16>,
    spec: &DenoiseModelSpec,
    provider: &str,
    tile_grid: (usize, usize),
    tile_dims: (usize, usize),
    strength: f32,
    elapsed_ms: f32,
) -> DecodedImage {
    let backend_tag = format!("ONNX {} • {provider}", spec.name);
    let mut metadata = decoded.metadata.clone();
    metadata.cfa_label = CfaPattern::LinearRgb.label().to_owned();
    metadata.decoder_backend = if metadata.decoder_backend.is_empty() {
        backend_tag.clone()
    } else if metadata.decoder_backend.contains(&backend_tag) {
        metadata.decoder_backend.clone()
    } else {
        format!("{} + {}", metadata.decoder_backend, backend_tag)
    };

    info!(
        "Neural denoised {} ({}x{}, {}x{} tiles @ {}x{}, strength={:.2}) in {:.1} ms via {}",
        metadata.display_name,
        decoded.width,
        decoded.height,
        tile_grid.0,
        tile_grid.1,
        tile_dims.0,
        tile_dims.1,
        strength,
        elapsed_ms,
        backend_tag
    );

    DecodedImage {
        width: decoded.width,
        height: decoded.height,
        pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
        metadata,
    }
}

/// Guards least-squares per-tile scalar gain recovery in Linear Rec.2020 denoise against
/// non-finite, non-positive, or extreme outlier factors by requiring `gain.is_finite() && gain > 0.0`
/// and clamping positive finite gains to `[0.1, 10.0]` (falling back to `1.0` otherwise).
#[inline]
pub(super) fn sanitize_denoise_gain(gain: f64) -> f64 {
    if gain.is_finite() && gain > 0.0 {
        gain.clamp(0.1, 10.0)
    } else {
        1.0
    }
}

/// Linear Rec.2020 gain-matched pipeline (`Okeinla 1.2 Linear` — supports Bayer, X-Trans, and Linear DNGs).
fn infer_linear_rec2020_denoise(
    decoded: &DecodedImage,
    strength: f32,
    spec: &DenoiseModelSpec,
    model_path: &Path,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(usize, usize),
) -> Result<DecodedImage, AiError> {
    let start = Instant::now();
    let w = decoded.width as usize;
    let h = decoded.height as usize;
    let strength = strength.clamp(0.0, 1.0);

    let orig_linear = decoded_to_linear_rec2020(decoded);
    if w == 0 || h == 0 || strength <= 1e-4 {
        let rgba_f16 = pack_linear_rec2020_f16(&orig_linear);
        let mut metadata = decoded.metadata.clone();
        metadata.cfa_label = CfaPattern::LinearRgb.label().to_owned();
        return Ok(DecodedImage {
            width: decoded.width,
            height: decoded.height,
            pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
            metadata,
        });
    }

    if cancel.load(Ordering::Acquire) {
        return Err(AiError::Cancelled);
    }

    let cached = get_or_load_session(model_path)?;
    let mut guard = cached
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let provider = guard.provider.label();

    let default_tile = spec.tile_size.max(64) as usize;
    let (tile_w, tile_h) = resolve_input_hw(&guard.session, default_tile, default_tile);
    let overlap_x = (spec.tile_overlap as usize).min(tile_w / 4);
    let overlap_y = (spec.tile_overlap as usize).min(tile_h / 4);
    let stride_x = (tile_w - overlap_x).max(1);
    let stride_y = (tile_h - overlap_y).max(1);

    let n = w * h;
    let xs = tile_starts(w, tile_w, stride_x);
    let ys = tile_starts(h, tile_h, stride_y);
    let total_tiles = xs.len() * ys.len();
    on_progress(0, total_tiles);

    let mut accum = vec![[0.0f32; 3]; n];
    let mut weight_sum = vec![0.0f32; n];
    let tile_hw = tile_w * tile_h;
    let mut completed_tiles = 0usize;

    for &ty in &ys {
        let valid_h = tile_h.min(h.saturating_sub(ty));
        let wy = make_tile_axis_weights(tile_h, overlap_y, ty > 0, ty + tile_h < h);

        for &tx in &xs {
            if cancel.load(Ordering::Acquire) {
                return Err(AiError::Cancelled);
            }

            let valid_w = tile_w.min(w.saturating_sub(tx));
            let wx = make_tile_axis_weights(tile_w, overlap_x, tx > 0, tx + tile_w < w);

            // Clamp Linear Rec.2020 inputs to [0, 1] on-the-fly per tile so no full-image
            // `lin_in` or `lin_residual` buffers are allocated alongside the accumulators.
            let mut tile_in = vec![0.0f32; 3 * tile_hw];
            for ly in 0..tile_h {
                let sy = (ty + ly).min(h - 1);
                let row_off = sy * w;
                let dst_row = ly * tile_w;
                for lx in 0..tile_w {
                    let sx = (tx + lx).min(w - 1);
                    let rec = orig_linear[row_off + sx];
                    let dst_idx = dst_row + lx;
                    tile_in[dst_idx] = rec[0].max(0.0).clamp(0.0, 1.0);
                    tile_in[tile_hw + dst_idx] = rec[1].max(0.0).clamp(0.0, 1.0);
                    tile_in[2 * tile_hw + dst_idx] = rec[2].max(0.0).clamp(0.0, 1.0);
                }
            }

            let input_tensor =
                create_input_tensor_for_session(&guard.session, [1, 3, tile_h, tile_w], tile_in)?;
            let outputs = guard
                .session
                .run(ort::inputs![input_tensor])
                .map_err(|e| AiError::Inference(format!("{} tile run failed: {e}", spec.name)))?;

            if outputs.len() == 0 {
                return Err(AiError::Inference(
                    "Linear denoise model returned zero outputs".to_owned(),
                ));
            }
            let (shape, mut data) = extract_tensor_as_f32(&outputs[0])?;
            let (out_w, out_h) = validate_rgb_nchw_output(&shape, data.len())?;
            let out_hw = out_w * out_h;
            let copy_w = valid_w.min(out_w);
            let copy_h = valid_h.min(out_h);

            // Match output scalar gain to input linear radiance over valid interior pixels.
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            let mut cnt = 0usize;
            for c in 0..3usize {
                for ly in 0..copy_h {
                    let row_off = (ty + ly) * w;
                    for lx in 0..copy_w {
                        let s = orig_linear[row_off + tx + lx][c].max(0.0).clamp(0.0, 1.0);
                        if s > 0.001 && s < 0.999 {
                            let p = data[c * out_hw + ly * out_w + lx] as f64;
                            if p.is_finite() {
                                num += p * (s as f64);
                                den += p * p;
                                cnt += 1;
                            }
                        }
                    }
                }
            }
            let gain = if cnt >= 16 && den > 1e-18 {
                sanitize_denoise_gain(num / den)
            } else {
                1.0
            };
            if (gain - 1.0).abs() > 1e-4 {
                for v in &mut data {
                    *v = ((*v as f64) * gain) as f32;
                }
            }

            for (ly, &w_y) in wy.iter().enumerate().take(copy_h) {
                let dy = ty + ly;
                let dst_row = dy * w;
                let src_row = ly * out_w;
                for (lx, &w_x) in wx.iter().enumerate().take(copy_w) {
                    let dx = tx + lx;
                    let w_xy = w_x * w_y;
                    let s_idx = src_row + lx;
                    let d_idx = dst_row + dx;
                    accum[d_idx][0] += sanitize_unit(data[s_idx]) * w_xy;
                    accum[d_idx][1] += sanitize_unit(data[out_hw + s_idx]) * w_xy;
                    accum[d_idx][2] += sanitize_unit(data[2 * out_hw + s_idx]) * w_xy;
                    weight_sum[d_idx] += w_xy;
                }
            }

            completed_tiles += 1;
            on_progress(completed_tiles, total_tiles);
        }
    }

    // Release session lock before parallel finalization.
    drop(guard);

    // Recompute HDR clamping residuals on-the-fly and pack directly into `rgba_f16` without
    // allocating an intermediate full-resolution `out_linear` buffer.
    let inv_strength = 1.0 - strength;
    let mut rgba_f16 = vec![0u16; n * 4];
    let one_f16 = f16::from_f32(1.0).to_bits();
    rgba_f16
        .par_chunks_exact_mut(4)
        .enumerate()
        .for_each(|(i, dst)| {
            let inv_w = 1.0 / weight_sum[i].max(1e-6);
            let orig = orig_linear[i];
            for c in 0..3 {
                let v = orig[c].max(0.0);
                let res = v - v.clamp(0.0, 1.0);
                let den = sanitize_unit(accum[i][c] * inv_w) + res;
                dst[c] = sanitize_f16_bits((orig[c] * inv_strength + den * strength).max(0.0));
            }
            dst[3] = one_f16;
        });

    drop(accum);
    drop(weight_sum);
    drop(orig_linear);

    Ok(finalize_denoised_rgba_f16(
        decoded,
        rgba_f16,
        spec,
        provider,
        (xs.len(), ys.len()),
        (tile_w, tile_h),
        strength,
        start.elapsed().as_secs_f32() * 1000.0,
    ))
}

/// Post-demosaic sRGB `[0, 1]` tiled restoration pipeline (`SCUNet-GAN`, `NAFNet-SIDD-w64`, `SCUNet-PSNR`).
fn infer_srgb_tiled_denoise(
    decoded: &DecodedImage,
    strength: f32,
    spec: &DenoiseModelSpec,
    model_path: &Path,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(usize, usize),
) -> Result<DecodedImage, AiError> {
    if cancel.load(Ordering::Acquire) {
        return Err(AiError::Cancelled);
    }

    let start = Instant::now();
    let w = decoded.width as usize;
    let h = decoded.height as usize;
    let strength = strength.clamp(0.0, 1.0);

    let orig_linear = decoded_to_linear_rec2020(decoded);
    if w == 0 || h == 0 || strength <= 1e-4 {
        let rgba_f16 = pack_linear_rec2020_f16(&orig_linear);
        let mut metadata = decoded.metadata.clone();
        metadata.cfa_label = CfaPattern::LinearRgb.label().to_owned();
        return Ok(DecodedImage {
            width: decoded.width,
            height: decoded.height,
            pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
            metadata,
        });
    }

    if cancel.load(Ordering::Acquire) {
        return Err(AiError::Cancelled);
    }

    let cached = get_or_load_session(model_path)?;
    let mut guard = cached
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let provider = guard.provider.label();

    let default_tile = if cfg!(target_os = "macos") && guard.provider == AiExecutionProvider::WebGpu
    {
        // Apple Silicon unified memory + Dawn/Metal GPU benefits from 512x512 tiles across both
        // NAFNet and SCUNet (4x fewer tiles/seams and higher pixel throughput than 256x256).
        spec.tile_size.max(512) as usize
    } else if spec.tile_size > 256 && !provider_supports_large_tiles(guard.provider) {
        256
    } else {
        spec.tile_size.max(64) as usize
    };
    let (tile_w, tile_h) = resolve_input_hw(&guard.session, default_tile, default_tile);
    let overlap_x = (spec.tile_overlap as usize).min(tile_w / 4);
    let overlap_y = (spec.tile_overlap as usize).min(tile_h / 4);
    let stride_x = (tile_w - overlap_x).max(1);
    let stride_y = (tile_h - overlap_y).max(1);

    let n = w * h;
    let xs = tile_starts(w, tile_w, stride_x);
    let ys = tile_starts(h, tile_h, stride_y);
    let total_tiles = xs.len() * ys.len();
    on_progress(0, total_tiles);

    let mut accum = vec![[0.0f32; 3]; n];
    let mut weight_sum = vec![0.0f32; n];
    let tile_hw = tile_w * tile_h;
    let (mean, std) = spec.normalization.mean_std();
    let inv_std = [1.0 / std[0], 1.0 / std[1], 1.0 / std[2]];
    let mut completed_tiles = 0usize;

    for &ty in &ys {
        let valid_h = tile_h.min(h.saturating_sub(ty));
        let wy = make_tile_axis_weights(tile_h, overlap_y, ty > 0, ty + tile_h < h);

        for &tx in &xs {
            if cancel.load(Ordering::Acquire) {
                return Err(AiError::Cancelled);
            }

            let valid_w = tile_w.min(w.saturating_sub(tx));
            let wx = make_tile_axis_weights(tile_w, overlap_x, tx > 0, tx + tile_w < w);

            // Convert Linear Rec.2020 -> sRGB on-the-fly per tile and pack into [1, 3, tile_h, tile_w]
            // NCHW with clamp-to-edge padding, avoiding full-image `srgb_in`/`srgb_residual` buffers.
            let mut tile_in = vec![0.0f32; 3 * tile_hw];
            for ly in 0..tile_h {
                let sy = (ty + ly).min(h - 1);
                let row_off = sy * w;
                let dst_row = ly * tile_w;
                for lx in 0..tile_w {
                    let sx = (tx + lx).min(w - 1);
                    let lin_srgb = REC2020_TO_SRGB.mul_vec(orig_linear[row_off + sx]);
                    let px = [
                        linear_to_srgb(sanitize_unit(lin_srgb[0])),
                        linear_to_srgb(sanitize_unit(lin_srgb[1])),
                        linear_to_srgb(sanitize_unit(lin_srgb[2])),
                    ];
                    let dst_idx = dst_row + lx;
                    tile_in[dst_idx] = (px[0] - mean[0]) * inv_std[0];
                    tile_in[tile_hw + dst_idx] = (px[1] - mean[1]) * inv_std[1];
                    tile_in[2 * tile_hw + dst_idx] = (px[2] - mean[2]) * inv_std[2];
                }
            }

            let input_tensor =
                create_input_tensor_for_session(&guard.session, [1, 3, tile_h, tile_w], tile_in)?;
            let outputs = guard
                .session
                .run(ort::inputs![input_tensor])
                .map_err(|e| AiError::Inference(format!("{} tile run failed: {e}", spec.name)))?;

            if outputs.len() == 0 {
                return Err(AiError::Inference(
                    "Denoise model returned zero outputs".to_owned(),
                ));
            }
            let (shape, data) = extract_tensor_as_f32(&outputs[0])?;

            let (out_w, out_h) = validate_rgb_nchw_output(&shape, data.len())?;
            let out_hw = out_w * out_h;
            let copy_w = valid_w.min(out_w);
            let copy_h = valid_h.min(out_h);

            for (ly, &w_y) in wy.iter().enumerate().take(copy_h) {
                let dy = ty + ly;
                let dst_row = dy * w;
                let src_row = ly * out_w;
                for (lx, &w_x) in wx.iter().enumerate().take(copy_w) {
                    let dx = tx + lx;
                    let w_xy = w_x * w_y;
                    let s_idx = src_row + lx;
                    let d_idx = dst_row + dx;
                    let r = sanitize_unit(data[s_idx]);
                    let g = sanitize_unit(data[out_hw + s_idx]);
                    let b = sanitize_unit(data[2 * out_hw + s_idx]);
                    accum[d_idx][0] += r * w_xy;
                    accum[d_idx][1] += g * w_xy;
                    accum[d_idx][2] += b * w_xy;
                    weight_sum[d_idx] += w_xy;
                }
            }

            completed_tiles += 1;
            on_progress(completed_tiles, total_tiles);
        }
    }

    // Release session lock before parallel finalization.
    drop(guard);

    // Normalize blended tiles, recompute HDR/wide-gamut residuals on-the-fly, convert denoised
    // sRGB -> Linear Rec.2020, blend by strength, and pack directly into `rgba_f16`.
    let inv_strength = 1.0 - strength;
    let mut rgba_f16 = vec![0u16; n * 4];
    let one_f16 = f16::from_f32(1.0).to_bits();
    rgba_f16
        .par_chunks_exact_mut(4)
        .enumerate()
        .for_each(|(i, dst)| {
            let inv_w = 1.0 / weight_sum[i].max(1e-6);
            let den_srgb = [
                sanitize_unit(accum[i][0] * inv_w),
                sanitize_unit(accum[i][1] * inv_w),
                sanitize_unit(accum[i][2] * inv_w),
            ];
            let orig = orig_linear[i];
            let res = linear_srgb_residual(orig);
            let den_lin_srgb = [
                srgb_to_linear(den_srgb[0]) + res[0],
                srgb_to_linear(den_srgb[1]) + res[1],
                srgb_to_linear(den_srgb[2]) + res[2],
            ];
            let den_rec = SRGB_TO_REC2020.mul_vec(den_lin_srgb);
            dst[0] = sanitize_f16_bits((orig[0] * inv_strength + den_rec[0] * strength).max(0.0));
            dst[1] = sanitize_f16_bits((orig[1] * inv_strength + den_rec[1] * strength).max(0.0));
            dst[2] = sanitize_f16_bits((orig[2] * inv_strength + den_rec[2] * strength).max(0.0));
            dst[3] = one_f16;
        });

    drop(accum);
    drop(weight_sum);
    drop(orig_linear);

    Ok(finalize_denoised_rgba_f16(
        decoded,
        rgba_f16,
        spec,
        provider,
        (xs.len(), ys.len()),
        (tile_w, tile_h),
        strength,
        start.elapsed().as_secs_f32() * 1000.0,
    ))
}
