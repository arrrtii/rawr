//! Tiled 2x ONNX Super Resolution (`Real-ESRGAN x2plus`) with cosine overlap and HDR residual preservation.

use super::preprocess::resize_rgb_f32_bilinear;
use super::providers::provider_supports_large_tiles;
use super::tensors::{
    linear_srgb_residual, make_tile_axis_weights, resolve_input_hw, sanitize_f16_bits,
    sanitize_unit, tile_starts, validate_rgb_nchw_output,
};
use super::{create_input_tensor_for_session, extract_tensor_as_f32, get_or_load_session};
use crate::models::{AiError, ModelSpec};
use crate::upscale::build_sr_metadata;
use half::f16;
use rawr_color::{REC2020_TO_SRGB, SRGB_TO_REC2020, linear_to_srgb, srgb_to_linear};
use rawr_decode::{DecodedImage, DecodedPixels};
use rayon::prelude::*;
use std::path::Path;
use std::time::Instant;
use tracing::info;

/// Runs tiled 2x ONNX Super Resolution (`Real-ESRGAN x2plus` / `FP16`) over a Linear Rec.2020
/// image with cosine-feathered tile overlap and preserved HDR residual.
pub(crate) fn infer_super_resolution_2x(
    decoded: &DecodedImage,
    orig_linear: &[[f32; 3]],
    spec: &ModelSpec,
    model_path: &Path,
) -> Result<(DecodedImage, String), AiError> {
    let start = Instant::now();
    let w = decoded.width as usize;
    let h = decoded.height as usize;
    let out_w = w * 2;
    let out_h = h * 2;

    let cached = get_or_load_session(model_path)?;
    let mut guard = cached
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let provider = guard.provider.label();

    let default_tile =
        if spec.recommended_tile_size > 256 && !provider_supports_large_tiles(guard.provider) {
            256
        } else {
            spec.recommended_tile_size.max(64) as usize
        };
    let (tile_w, tile_h) = resolve_input_hw(&guard.session, default_tile, default_tile);
    let overlap_x = 16usize.min(tile_w / 4);
    let overlap_y = 16usize.min(tile_h / 4);
    let stride_x = (tile_w - overlap_x).max(1);
    let stride_y = (tile_h - overlap_y).max(1);

    let xs = tile_starts(w, tile_w, stride_x);
    let ys = tile_starts(h, tile_h, stride_y);
    let out_n = out_w * out_h;
    let mut accum = vec![[0.0f32; 3]; out_n];
    let mut weight_sum = vec![0.0f32; out_n];

    let tile_hw = tile_w * tile_h;
    let (mean, std) = spec.normalization.mean_std();
    let inv_std = [1.0 / std[0], 1.0 / std[1], 1.0 / std[2]];

    for &ty in &ys {
        let valid_h = tile_h.min(h.saturating_sub(ty));
        let wy = make_tile_axis_weights(tile_h * 2, overlap_y * 2, ty > 0, ty + tile_h < h);

        for &tx in &xs {
            let valid_w = tile_w.min(w.saturating_sub(tx));
            let wx = make_tile_axis_weights(tile_w * 2, overlap_x * 2, tx > 0, tx + tile_w < w);

            // Convert Linear Rec.2020 -> sRGB on-the-fly per tile so no full-image `srgb_in`
            // buffer is kept alive alongside the 2x output accumulators.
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
            let outputs = guard.session.run(ort::inputs![input_tensor]).map_err(|e| {
                AiError::Inference(format!("{} SR tile run failed: {e}", spec.name))
            })?;
            if outputs.len() == 0 {
                return Err(AiError::Inference(
                    "Super Resolution model returned zero outputs".to_owned(),
                ));
            }

            let (shape, data) = extract_tensor_as_f32(&outputs[0])?;
            let (raw_ow, raw_oh) = validate_rgb_nchw_output(&shape, data.len())?;
            let raw_hw = raw_ow * raw_oh;
            let mut tile_rgb = vec![[0.0f32; 3]; raw_hw];
            for i in 0..raw_hw {
                tile_rgb[i] = [
                    sanitize_unit(data[i]),
                    sanitize_unit(data[raw_hw + i]),
                    sanitize_unit(data[2 * raw_hw + i]),
                ];
            }

            // Normalize any 1x/4x model output smoothly to exact 2x tile resolution.
            let target_tw = tile_w * 2;
            let target_th = tile_h * 2;
            let tile_2x = if raw_ow == target_tw && raw_oh == target_th {
                tile_rgb
            } else {
                resize_rgb_f32_bilinear(&tile_rgb, raw_ow, raw_oh, target_tw, target_th)
            };

            let copy_w = (valid_w * 2).min(out_w.saturating_sub(tx * 2));
            let copy_h = (valid_h * 2).min(out_h.saturating_sub(ty * 2));
            for (ly, &w_y) in wy.iter().enumerate().take(copy_h) {
                let dy = ty * 2 + ly;
                let dst_row = dy * out_w;
                let src_row = ly * target_tw;
                for (lx, &w_x) in wx.iter().enumerate().take(copy_w) {
                    let dx = tx * 2 + lx;
                    let w_xy = w_x * w_y;
                    let px = tile_2x[src_row + lx];
                    let d_idx = dst_row + dx;
                    accum[d_idx][0] += px[0] * w_xy;
                    accum[d_idx][1] += px[1] * w_xy;
                    accum[d_idx][2] += px[2] * w_xy;
                    weight_sum[d_idx] += w_xy;
                }
            }
        }
    }

    // Release session lock before parallel finalization.
    drop(guard);

    // Sample HDR residual bilinearly on-the-fly and pack `rgba_f16` directly from
    // `accum`/`weight_sum` in parallel without allocating `res_2x` or `out_linear`.
    let mut rgba_f16 = vec![0u16; out_n * 4];
    let one_f16 = f16::from_f32(1.0).to_bits();
    let scale_x = w as f32 / out_w as f32;
    let scale_y = h as f32 / out_h as f32;
    let max_src_x = w.saturating_sub(1) as f32;
    let max_src_y = h.saturating_sub(1) as f32;

    rgba_f16
        .par_chunks_exact_mut(out_w * 4)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_src_y);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(h - 1);
            let wy = fy - y0 as f32;
            let wy0 = 1.0 - wy;
            let r0 = y0 * w;
            let r1 = y1 * w;
            let out_row = y * out_w;

            for x in 0..out_w {
                let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_src_x);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(w - 1);
                let wx = fx - x0 as f32;
                let wx0 = 1.0 - wx;
                let w00 = wx0 * wy0;
                let w10 = wx * wy0;
                let w01 = wx0 * wy;
                let w11 = wx * wy;

                let c00 = linear_srgb_residual(orig_linear[r0 + x0]);
                let c10 = linear_srgb_residual(orig_linear[r0 + x1]);
                let c01 = linear_srgb_residual(orig_linear[r1 + x0]);
                let c11 = linear_srgb_residual(orig_linear[r1 + x1]);
                let res = [
                    c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
                    c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
                    c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
                ];

                let i = out_row + x;
                let inv_w = 1.0 / weight_sum[i].max(1e-6);
                let sr_srgb = [
                    sanitize_unit(accum[i][0] * inv_w),
                    sanitize_unit(accum[i][1] * inv_w),
                    sanitize_unit(accum[i][2] * inv_w),
                ];
                let lin_srgb = [
                    srgb_to_linear(sr_srgb[0]) + res[0],
                    srgb_to_linear(sr_srgb[1]) + res[1],
                    srgb_to_linear(sr_srgb[2]) + res[2],
                ];
                let rec = SRGB_TO_REC2020.mul_vec(lin_srgb);
                let d = x * 4;
                dst_row[d] = sanitize_f16_bits(rec[0]);
                dst_row[d + 1] = sanitize_f16_bits(rec[1]);
                dst_row[d + 2] = sanitize_f16_bits(rec[2]);
                dst_row[d + 3] = one_f16;
            }
        });

    drop(accum);
    drop(weight_sum);

    let engine_label = format!("ONNX {} • {provider}", spec.name);
    let metadata = build_sr_metadata(&decoded.metadata, out_w as u32, out_h as u32, &engine_label);

    info!(
        "Neural Super Resolution 2x {} ({}x{} -> {}x{}) in {:.1} ms via {}",
        metadata.display_name,
        decoded.width,
        decoded.height,
        out_w,
        out_h,
        start.elapsed().as_secs_f32() * 1000.0,
        engine_label
    );

    let out_img = DecodedImage {
        width: out_w as u32,
        height: out_h as u32,
        pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
        metadata,
    };
    Ok((out_img, engine_label))
}
