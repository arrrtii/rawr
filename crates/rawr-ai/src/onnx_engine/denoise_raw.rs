//! RAW-native neural denoising pipelines: RawForge TreeNet ISO-conditioned Linear Rec.2020
//! and pre-demosaic packed Bayer joint demosaic+denoise (RawNIND / Okeinla Bayer).

use super::denoise::finalize_denoised_rgba_f16;
use super::providers::provider_supports_large_tiles;
use super::tensors::{
    create_cond_tensor_at_index, create_input_tensor_at_index, make_tile_axis_weights,
    resolve_input_hw, sanitize_f16_bits, sanitize_unit, tile_starts, validate_rgb_nchw_output,
};
use super::{create_input_tensor_for_session, extract_tensor_as_f32, get_or_load_session};
use crate::denoise::{
    apply_wb_and_highlight_reconstruction, decoded_to_linear_rec2020, mirror_coord,
    pack_linear_rec2020_f16,
};
use crate::models::{AiError, DenoiseModelSpec};
use half::f16;
use rawr_core::CfaPattern;
use rawr_decode::{DecodedImage, DecodedPixels};
use rayon::prelude::*;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Guards RawNIND / Okeinla Bayer least-squares gain recovery against non-finite, near-zero,
/// or runaway gains while preserving sign and real `~1e6`-scale unnormalized RawNIND outputs
/// (`|gain|` clamped to `[1e-9, 1e4]`, falling back to `1.0` if non-finite or `|gain| < 1e-12`).
#[inline]
fn sanitize_rawnind_gain(gain: f64) -> f64 {
    if !gain.is_finite() || gain.abs() < 1e-12 {
        return 1.0;
    }
    gain.signum() * gain.abs().clamp(1e-9, 1e4)
}

/// RawForge TreeNet pipeline: operates natively in scene-linear Rec.2020 FP16 with EXIF ISO
/// conditioning (`cond = min(effective_iso, 65535) / 6400`), preserving HDR highlights > 1.0.
pub(super) fn infer_rawforge_linear_denoise(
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

    // Resolve input slot indices for ("input", "cond") cleanly even if reordered.
    let (img_idx, cond_idx) = {
        let inputs = guard.session.inputs();
        let mut img_i = 0usize;
        let mut cond_i: Option<usize> = None;
        for (i, inp) in inputs.iter().enumerate() {
            let name = inp.name();
            if name == "cond" || name.contains("cond") {
                cond_i = Some(i);
            } else if name == "input" || i == 0 {
                img_i = i;
            }
        }
        (img_i, cond_i)
    };

    // TreeNet accepts dynamic HxW; use 512x512 on large-tile GPUs (Apple Silicon WebGPU / NVIDIA)
    // to reduce tile count by ~4x, and 256x256 elsewhere.
    let preferred_tile = if provider_supports_large_tiles(guard.provider) {
        spec.tile_size.max(512) as usize
    } else {
        spec.tile_size.max(64) as usize
    };
    let (tile_w, tile_h) = resolve_input_hw(&guard.session, preferred_tile, preferred_tile);
    let overlap_x = (spec.tile_overlap as usize).min(tile_w / 4);
    let overlap_y = (spec.tile_overlap as usize).min(tile_h / 4);
    let stride_x = (tile_w - overlap_x).max(1);
    let stride_y = (tile_h - overlap_y).max(1);

    // Effective EXIF ISO conditioning: scales smoothly around camera EXIF ISO (default 3200).
    let base_iso = decoded.metadata.iso.unwrap_or(3200).max(100) as f32;
    let effective_iso = (base_iso * (0.35 + 1.15 * strength)).clamp(100.0, 65535.0);
    let cond_scalar = effective_iso / 6400.0;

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

            let input_tensor = create_input_tensor_at_index(
                &guard.session,
                img_idx,
                [1, 3, tile_h, tile_w],
                tile_in,
            )?;

            let outputs = if let Some(ci) = cond_idx {
                let cond_tensor = create_cond_tensor_at_index(&guard.session, ci, cond_scalar)?;
                let run_res = if img_idx < ci {
                    guard.session.run(ort::inputs![input_tensor, cond_tensor])
                } else {
                    guard.session.run(ort::inputs![cond_tensor, input_tensor])
                };
                run_res.map_err(|e| {
                    AiError::Inference(format!("{} tile run failed: {e}", spec.name))
                })?
            } else {
                guard.session.run(ort::inputs![input_tensor]).map_err(|e| {
                    AiError::Inference(format!("{} tile run failed: {e}", spec.name))
                })?
            };

            if outputs.len() == 0 {
                return Err(AiError::Inference(
                    "RawForge denoise model returned zero outputs".to_owned(),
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

/// True pre-demosaic Bayer RAW joint demosaic + denoise pipeline (`RawNIND Bayer`, `Okeinla 1.2 Bayer`).
///
/// Packs raw Bayer mosaic into 4 RGGB half-res channels `[1, 4, 512, 512]`, runs the network to
/// produce jointly demosaiced + denoised camera-RGB `[1, 3, 1024, 1024]`, recovers exact per-tile
/// scalar gain against valid interior CFA sites, and transforms into white-balanced Linear Rec.2020.
pub(super) fn infer_packed_bayer_denoise(
    decoded: &DecodedImage,
    strength: f32,
    spec: &DenoiseModelSpec,
    model_path: &Path,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(usize, usize),
) -> Result<DecodedImage, AiError> {
    let DecodedPixels::RawMosaic {
        samples,
        cfa,
        black_level,
        white_level,
        wb_coeffs,
        cam_to_rec2020,
    } = &decoded.pixels
    else {
        return Err(AiError::InvalidModel(format!(
            "{} requires an un-demosaiced Bayer RAW photo",
            spec.name
        )));
    };
    let CfaPattern::Bayer2x2(pattern) = cfa else {
        return Err(AiError::InvalidModel(format!(
            "{} only supports 2x2 Bayer CFA sensors",
            spec.name
        )));
    };

    let start = Instant::now();
    let w = decoded.width as usize;
    let h = decoded.height as usize;
    let strength = strength.clamp(0.0, 1.0);

    let orig_linear = decoded_to_linear_rec2020(decoded);
    if w < 2 || h < 2 || strength <= 1e-4 {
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

    // Locate the Red site offset within the 2x2 Bayer cell so packed tiles are RGGB-aligned.
    let (red_ox, red_oy) = (0usize..4)
        .find(|&idx| pattern[idx] == 0)
        .map(|idx| (idx % 2, idx / 2))
        .ok_or_else(|| AiError::InvalidModel("Bayer CFA pattern missing Red channel".to_owned()))?;

    let cached = get_or_load_session(model_path)?;
    let mut guard = cached
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let provider = guard.provider.label();

    let default_packed = spec.tile_size.max(64) as usize;
    let (packed_w_tile, packed_h_tile) =
        resolve_input_hw(&guard.session, default_packed, default_packed);
    let packed_overlap_x = (spec.tile_overlap as usize).min(packed_w_tile / 4);
    let packed_overlap_y = (spec.tile_overlap as usize).min(packed_h_tile / 4);
    let packed_stride_x = (packed_w_tile - packed_overlap_x).max(1);
    let packed_stride_y = (packed_h_tile - packed_overlap_y).max(1);

    // Shift origin <= 0 while preserving Red parity so row/col 0 are always covered.
    let work_x0: isize = if red_ox == 0 { 0 } else { red_ox as isize - 2 };
    let work_y0: isize = if red_oy == 0 { 0 } else { red_oy as isize - 2 };
    let total_packed_w = ((w as isize - work_x0 + 1) / 2).max(1) as usize;
    let total_packed_h = ((h as isize - work_y0 + 1) / 2).max(1) as usize;

    let pxs = tile_starts(total_packed_w, packed_w_tile, packed_stride_x);
    let pys = tile_starts(total_packed_h, packed_h_tile, packed_stride_y);
    let total_tiles = pxs.len() * pys.len();
    on_progress(0, total_tiles);

    let n = w * h;
    let mut accum = vec![[0.0f32; 3]; n];
    let mut weight_sum = vec![0.0f32; n];
    let packed_hw = packed_w_tile * packed_h_tile;
    let mut completed_tiles = 0usize;

    for &py_start in &pys {
        let sensor_origin_y = work_y0 + 2 * py_start as isize;
        let has_top = py_start > 0;
        let has_bottom = py_start + packed_h_tile < total_packed_h;

        for &px_start in &pxs {
            if cancel.load(Ordering::Acquire) {
                return Err(AiError::Cancelled);
            }

            let sensor_origin_x = work_x0 + 2 * px_start as isize;
            let has_left = px_start > 0;
            let has_right = px_start + packed_w_tile < total_packed_w;

            // Pack [1, 4, packed_h_tile, packed_w_tile] in RGGB channel order without WB.
            let mut tile_in = vec![0.0f32; 4 * packed_hw];
            for py in 0..packed_h_tile {
                let y0 = sensor_origin_y + 2 * py as isize;
                let row_dst = py * packed_w_tile;
                for px in 0..packed_w_tile {
                    let x0 = sensor_origin_x + 2 * px as isize;
                    let dst_idx = row_dst + px;
                    for k in 0..4usize {
                        let dx = (k & 1) as isize;
                        let dy = ((k >> 1) & 1) as isize;
                        let sx = mirror_coord(x0 + dx, w);
                        let sy = mirror_coord(y0 + dy, h);
                        let c = (cfa.color_at(sx, sy) as usize).min(2);
                        let bl = black_level[c];
                        let wl = white_level[c].max(bl + 1.0);
                        let raw_v = samples.get(sy * w + sx).copied().unwrap_or(0) as f32;
                        tile_in[k * packed_hw + dst_idx] = ((raw_v - bl) / (wl - bl)).max(0.0);
                    }
                }
            }

            let input_tensor = create_input_tensor_for_session(
                &guard.session,
                [1, 4, packed_h_tile, packed_w_tile],
                tile_in.clone(),
            )?;
            let outputs = guard.session.run(ort::inputs![input_tensor]).map_err(|e| {
                AiError::Inference(format!("{} Bayer tile run failed: {e}", spec.name))
            })?;

            if outputs.len() == 0 {
                return Err(AiError::Inference(
                    "Bayer denoise model returned zero outputs".to_owned(),
                ));
            }
            let (shape, mut data) = extract_tensor_as_f32(&outputs[0])?;
            let (out_w, out_h) = validate_rgb_nchw_output(&shape, data.len())?;
            if out_w != packed_w_tile * 2 || out_h != packed_h_tile * 2 {
                return Err(AiError::Inference(format!(
                    "{} returned {}x{} output for {}x{} packed Bayer input",
                    spec.name, out_w, out_h, packed_w_tile, packed_h_tile
                )));
            }

            // Compute interior non-mirrored packed bounds for accurate least-squares gain recovery.
            let valid_left = if sensor_origin_x < 0 {
                ((-sensor_origin_x + 1) / 2) as usize
            } else {
                0
            };
            let valid_top = if sensor_origin_y < 0 {
                ((-sensor_origin_y + 1) / 2) as usize
            } else {
                0
            };
            let valid_right =
                (((w as isize - sensor_origin_x) / 2).max(0) as usize).min(packed_w_tile);
            let valid_bottom =
                (((h as isize - sensor_origin_y) / 2).max(0) as usize).min(packed_h_tile);

            recover_rawnind_gain(
                &tile_in,
                &mut data,
                packed_w_tile,
                packed_h_tile,
                (valid_left, valid_top, valid_right, valid_bottom),
            )?;

            let wx = make_tile_axis_weights(out_w, packed_overlap_x * 2, has_left, has_right);
            let wy = make_tile_axis_weights(out_h, packed_overlap_y * 2, has_top, has_bottom);
            let out_hw = out_w * out_h;

            let wb3 = [wb_coeffs[0], wb_coeffs[1], wb_coeffs[2]];
            for (ly, &w_y) in wy.iter().enumerate() {
                let sy = sensor_origin_y + ly as isize;
                if sy < 0 || sy >= h as isize {
                    continue;
                }
                let dst_row = sy as usize * w;
                let src_row = ly * out_w;
                let py_cell = (ly / 2).min(packed_h_tile - 1);
                let cell_row = py_cell * packed_w_tile;
                for (lx, &w_x) in wx.iter().enumerate() {
                    let sx = sensor_origin_x + lx as isize;
                    if sx < 0 || sx >= w as isize {
                        continue;
                    }
                    let w_xy = w_x * w_y;
                    let s_idx = src_row + lx;
                    let d_idx = dst_row + sx as usize;
                    let px_cell = (lx / 2).min(packed_w_tile - 1);
                    let p_idx = cell_row + px_cell;
                    let raw_max = [
                        tile_in[p_idx],
                        tile_in[packed_hw + p_idx].max(tile_in[2 * packed_hw + p_idx]),
                        tile_in[3 * packed_hw + p_idx],
                    ];
                    let cam_raw = [
                        data[s_idx].max(0.0),
                        data[out_hw + s_idx].max(0.0),
                        data[2 * out_hw + s_idx].max(0.0),
                    ];
                    let cam_wb = apply_wb_and_highlight_reconstruction(cam_raw, raw_max, wb3);
                    let rec = cam_to_rec2020.mul_vec(cam_wb);
                    accum[d_idx][0] += rec[0].max(0.0) * w_xy;
                    accum[d_idx][1] += rec[1].max(0.0) * w_xy;
                    accum[d_idx][2] += rec[2].max(0.0) * w_xy;
                    weight_sum[d_idx] += w_xy;
                }
            }

            completed_tiles += 1;
            on_progress(completed_tiles, total_tiles);
        }
    }

    // Release session lock before parallel finalization.
    drop(guard);

    let inv_strength = 1.0 - strength;
    let mut rgba_f16 = vec![0u16; n * 4];
    let one_f16 = f16::from_f32(1.0).to_bits();
    rgba_f16
        .par_chunks_exact_mut(4)
        .enumerate()
        .for_each(|(i, dst)| {
            let orig = orig_linear[i];
            let den = if weight_sum[i] > 1e-6 {
                let inv_w = 1.0 / weight_sum[i];
                [
                    (accum[i][0] * inv_w).max(0.0),
                    (accum[i][1] * inv_w).max(0.0),
                    (accum[i][2] * inv_w).max(0.0),
                ]
            } else {
                orig
            };
            dst[0] = sanitize_f16_bits((orig[0] * inv_strength + den[0] * strength).max(0.0));
            dst[1] = sanitize_f16_bits((orig[1] * inv_strength + den[1] * strength).max(0.0));
            dst[2] = sanitize_f16_bits((orig[2] * inv_strength + den[2] * strength).max(0.0));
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
        (pxs.len(), pys.len()),
        (packed_w_tile * 2, packed_h_tile * 2),
        strength,
        start.elapsed().as_secs_f32() * 1000.0,
    ))
}

/// Least-squares per-tile gain recovery for RawNIND / Okeinla Bayer outputs against un-clipped
/// interior CFA sites (`R`, `G1`, `G2`, `B`).
pub(crate) fn recover_rawnind_gain(
    packed_input: &[f32],
    model_output: &mut [f32],
    packed_w: usize,
    packed_h: usize,
    valid_bounds: (usize, usize, usize, usize),
) -> Result<f64, AiError> {
    if !model_output.iter().all(|v| v.is_finite()) {
        return Err(AiError::Inference(
            "Bayer denoiser produced non-finite output".to_owned(),
        ));
    }
    let (left, top, right, bottom) = valid_bounds;
    let packed_plane = packed_w * packed_h;
    let out_w = packed_w * 2;
    let out_plane = out_w * (packed_h * 2);
    const CHANNELS: [usize; 4] = [0, 1, 1, 2];

    let mut numerator = 0.0f64;
    let mut denominator = 0.0f64;
    let mut valid_samples = 0usize;

    for (k, &ch) in CHANNELS.iter().enumerate() {
        let dx = k & 1;
        let dy = k >> 1;
        for py in top..bottom {
            let model_y = 2 * py + dy;
            for px in left..right {
                let src = packed_input[k * packed_plane + py * packed_w + px];
                if !src.is_finite() || src <= 0.001 || src >= 0.90 {
                    continue;
                }
                let model_x = 2 * px + dx;
                let pred = model_output[ch * out_plane + model_y * out_w + model_x] as f64;
                numerator += pred * (src as f64);
                denominator += pred * pred;
                valid_samples += 1;
            }
        }
    }

    if valid_samples < 16 || denominator <= 1e-18 {
        return Ok(1.0);
    }
    let gain = sanitize_rawnind_gain(numerator / denominator);

    for v in model_output.iter_mut() {
        *v = ((*v as f64) * gain) as f32;
    }
    Ok(gain)
}
