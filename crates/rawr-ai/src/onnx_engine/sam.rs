//! Two-stage promptable MobileSAM object selection (cached ViT embeddings + mask decoder)
//! and padded box-crop subject segmentation fallback.

use super::preprocess::{
    resize_f32_map_bilinear, resize_rgba16_aspect_hwc_255_f32, resize_rgba16_aspect_pad_nchw_f32,
    resize_rgba16_crop_to_nchw_f32, sample_f32_map_bilinear,
};
use super::session_pool::{CachedSamEmbedding, SAM_EMBEDDING_CACHE_CAPACITY, sam_embedding_cache};
use super::tensors::{
    create_typed_tensor_from_slice, extract_single_channel_map, resolve_input_hw,
};
use super::{
    create_input_tensor_for_session, create_typed_tensor, extract_tensor_as_f32,
    get_or_load_session, normalize_probability_map,
};
use crate::masks::{
    AiMaskTarget, GeneratedMask, compute_target_dims, extract_rgb_preview, guided_filter_rgb,
    quantize_u8,
};
use crate::models::{AiError, ModelSpec};
use ort::session::SessionInputValue;
use ort::value::ValueType;
use rawr_core::ObjectPromptPoint;
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// Computes a fast 64-bit FNV-1a content fingerprint over ~4096 strided RGBA16 pixel samples
/// (taking `< 0.1 ms`) so the MobileSAM ViT image-embedding cache safely distinguishes images
/// without hashing the entire full-resolution pixel buffer.
pub(crate) fn compute_sam_image_fingerprint(
    rgba16_srgb: &[u16],
    src_width: u32,
    src_height: u32,
) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    #[inline]
    fn mix_u64(mut hash: u64, val: u64) -> u64 {
        for b in val.to_le_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        hash
    }

    let mut hash = FNV_OFFSET;
    hash = mix_u64(hash, u64::from(src_width));
    hash = mix_u64(hash, u64::from(src_height));
    hash = mix_u64(hash, rgba16_srgb.len() as u64);

    let avail_pixels = rgba16_srgb.len() / 4;
    let total_pixels = (src_width as usize)
        .saturating_mul(src_height as usize)
        .min(avail_pixels);
    if total_pixels == 0 {
        return hash;
    }

    let sample_count = total_pixels.min(4096);
    for k in 0..sample_count {
        let px = if sample_count == total_pixels {
            k
        } else {
            (k * (total_pixels - 1)) / (sample_count - 1).max(1)
        };
        let base = px * 4;
        let packed = u64::from(rgba16_srgb[base])
            | (u64::from(rgba16_srgb[base + 1]) << 16)
            | (u64::from(rgba16_srgb[base + 2]) << 32)
            | (u64::from(rgba16_srgb[base + 3]) << 48);
        hash = mix_u64(hash, packed);
    }

    hash
}

/// Encodes optional UV bounding box and positive/negative click points into official SAM ONNX
/// `point_coords` (`[1, N, 2]` flattened) and `point_labels` (`[1, N]`) vectors in resized
/// encoder coordinates `(new_w, new_h)`.
///
/// Official SAM ONNX label mapping:
/// - Positive foreground point: `1.0`
/// - Negative background point: `0.0`
/// - Box top-left corner: `2.0`, bottom-right corner: `3.0`
/// - Points-only padding rule: when `box_uv.is_none()`, appends one dummy `(0.0, 0.0)` point
///   with label `-1.0` (omitted whenever `box_uv.is_some()`).
pub(crate) fn encode_sam_prompt_tensors(
    box_uv: Option<[f32; 4]>,
    points: &[ObjectPromptPoint],
    new_w: usize,
    new_h: usize,
) -> (Vec<f32>, Vec<f32>) {
    let wf = new_w as f32;
    let hf = new_h as f32;
    let extra = if box_uv.is_some() { 2 } else { 1 };
    let cap = points.len() + extra;
    let mut coords = Vec::with_capacity(cap * 2);
    let mut labels = Vec::with_capacity(cap);

    for pt in points {
        let u = pt.uv[0].clamp(0.0, 1.0);
        let v = pt.uv[1].clamp(0.0, 1.0);
        coords.push((u * wf).clamp(0.0, wf));
        coords.push((v * hf).clamp(0.0, hf));
        labels.push(if pt.positive { 1.0 } else { 0.0 });
    }

    if let Some(b) = box_uv {
        let u0 = b[0].min(b[2]).clamp(0.0, 1.0);
        let v0 = b[1].min(b[3]).clamp(0.0, 1.0);
        let u1 = b[0].max(b[2]).clamp(0.0, 1.0);
        let v1 = b[1].max(b[3]).clamp(0.0, 1.0);
        coords.push((u0 * wf).clamp(0.0, wf));
        coords.push((v0 * hf).clamp(0.0, hf));
        labels.push(2.0);
        coords.push((u1 * wf).clamp(0.0, wf));
        coords.push((v1 * hf).clamp(0.0, hf));
        labels.push(3.0);
    } else {
        // SAM ONNX decoder requires a trailing (-1.0) padding token for points-only prompts.
        coords.push(0.0);
        coords.push(0.0);
        labels.push(-1.0);
    }

    (coords, labels)
}

fn derive_fallback_crop_box(
    box_uv: Option<[f32; 4]>,
    points: &[ObjectPromptPoint],
) -> Option<[f32; 4]> {
    if let Some(b) = box_uv {
        return Some([
            b[0].min(b[2]).clamp(0.0, 1.0),
            b[1].min(b[3]).clamp(0.0, 1.0),
            b[0].max(b[2]).clamp(0.0, 1.0),
            b[1].max(b[3]).clamp(0.0, 1.0),
        ]);
    }
    let pos_pts: Vec<[f32; 2]> = points
        .iter()
        .filter(|p| p.positive)
        .map(|p| [p.uv[0].clamp(0.0, 1.0), p.uv[1].clamp(0.0, 1.0)])
        .collect();
    if pos_pts.is_empty() {
        return None;
    }
    let mut min_u = 1.0f32;
    let mut min_v = 1.0f32;
    let mut max_u = 0.0f32;
    let mut max_v = 0.0f32;
    for [u, v] in pos_pts {
        min_u = min_u.min(u);
        min_v = min_v.min(v);
        max_u = max_u.max(u);
        max_v = max_v.max(v);
    }
    let pad_u = ((max_u - min_u) * 0.35).clamp(0.14, 0.28);
    let pad_v = ((max_v - min_v) * 0.35).clamp(0.14, 0.28);
    Some([
        (min_u - pad_u).clamp(0.0, 1.0),
        (min_v - pad_v).clamp(0.0, 1.0),
        (max_u + pad_u).clamp(0.0, 1.0),
        (max_v + pad_v).clamp(0.0, 1.0),
    ])
}

/// Runs true 2-stage promptable `MobileSAM` (`mobile_sam_image_encoder.onnx` +
/// `sam_mask_decoder_single.onnx`) conditioned on an optional UV bounding box and/or
/// positive/negative click points, caching ViT image embeddings per image (LRU capacity 2)
/// so interactive `+`/`-` refinements execute only the lightweight SAM mask decoder.
///
/// If the installed `ObjectSelect` file lacks `sam_mask_decoder_single.onnx`, falls back to
/// [`infer_subject_on_box_crop`] when no negative points conflict (otherwise returns an error
/// so the caller can invoke the offline prompt solver).
#[allow(clippy::too_many_arguments)]
pub(crate) fn infer_object_prompt_mask(
    rgba16_srgb: &[u16],
    src_width: u32,
    src_height: u32,
    box_uv: Option<[f32; 4]>,
    points: &[ObjectPromptPoint],
    mask_dim: u32,
    spec: &ModelSpec,
    model_path: &Path,
) -> Result<GeneratedMask, AiError> {
    if box_uv.is_none() && points.is_empty() {
        return Err(AiError::Inference(
            "MobileSAM prompt requires at least a bounding box or one point".to_owned(),
        ));
    }

    let has_negative_points = points.iter().any(|p| !p.positive);
    let decoder_path = model_path
        .parent()
        .map(|d| d.join("sam_mask_decoder_single.onnx"))
        .filter(|p| p.is_file());

    let Some(dec_path) = decoder_path else {
        if !has_negative_points && let Some(fallback_box) = derive_fallback_crop_box(box_uv, points)
        {
            return infer_subject_on_box_crop(
                rgba16_srgb,
                src_width,
                src_height,
                fallback_box,
                mask_dim,
                spec,
                model_path,
            );
        }
        return Err(AiError::InvalidModel(
            "sam_mask_decoder_single.onnx is missing for point-prompted MobileSAM".to_owned(),
        ));
    };

    let start = Instant::now();
    let sw = src_width as usize;
    let sh = src_height as usize;
    let (mask_w, mask_h) = compute_target_dims(src_width, src_height, mask_dim);
    let (mean, std) = spec.normalization.mean_std();
    let fingerprint = compute_sam_image_fingerprint(rgba16_srgb, src_width, src_height);

    // Stage 1: Lookup cached MobileSAM ViT image embedding (LRU, capacity 2), or run encoder.
    let cached_hit = {
        let mut cache = sam_embedding_cache()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(pos) = cache.iter().position(|e| {
            e.model_path == model_path
                && e.src_width == src_width
                && e.src_height == src_height
                && e.content_fingerprint == fingerprint
        }) {
            let entry = cache.remove(pos);
            let cloned = (
                entry.emb_shape.clone(),
                Arc::clone(&entry.emb_data),
                entry.in_w,
                entry.in_h,
                entry.new_w,
                entry.new_h,
                entry.provider_label.clone(),
            );
            cache.push(entry);
            Some(cloned)
        } else {
            None
        }
    };

    let (emb_shape, emb_data, in_w, in_h, new_w, new_h, enc_provider, cache_hit) =
        if let Some((emb_shape, emb_data, in_w, in_h, new_w, new_h, provider)) = cached_hit {
            (
                emb_shape, emb_data, in_w, in_h, new_w, new_h, provider, true,
            )
        } else {
            let (emb_shape, emb_data, in_w, in_h, new_w, new_h, enc_provider) = {
                let cached = get_or_load_session(model_path)?;
                let mut guard = cached
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let provider = guard.provider.label().to_owned();
                let first_input_dtype = guard.session.inputs().first().map(|o| o.dtype().clone());
                let (input_tensor, in_w, in_h, new_w, new_h) = if let Some(dtype) =
                    first_input_dtype.as_ref().filter(
                        |dt| matches!(dt, ValueType::Tensor { shape, .. } if shape.len() == 3),
                    ) {
                    // Rank-3 HWC MobileSAM encoder (e.g. Acly/MobileSAM `input_image: [H, W, 3]` in
                    // 0..255 sRGB): normalization, HWC->CHW transpose, and 1024x1024 padding happen in-graph.
                    let target_w = spec.input_width as usize;
                    let target_h = spec.input_height as usize;
                    let (hwc_data, new_w, new_h) =
                        resize_rgba16_aspect_hwc_255_f32(rgba16_srgb, sw, sh, target_w, target_h);
                    let tensor = create_typed_tensor(dtype, vec![new_h, new_w, 3], hwc_data)?;
                    (tensor, target_w, target_h, new_w, new_h)
                } else {
                    let (in_w, in_h) = resolve_input_hw(
                        &guard.session,
                        spec.input_width as usize,
                        spec.input_height as usize,
                    );
                    let (input_data, new_w, new_h) = resize_rgba16_aspect_pad_nchw_f32(
                        rgba16_srgb,
                        sw,
                        sh,
                        in_w,
                        in_h,
                        mean,
                        std,
                    );
                    let tensor = create_input_tensor_for_session(
                        &guard.session,
                        [1, 3, in_h, in_w],
                        input_data,
                    )?;
                    (tensor, in_w, in_h, new_w, new_h)
                };
                let outputs = guard.session.run(ort::inputs![input_tensor]).map_err(|e| {
                    AiError::Inference(format!("{} encoder run failed: {e}", spec.name))
                })?;
                if outputs.len() == 0 {
                    return Err(AiError::Inference(
                        "MobileSAM encoder returned zero outputs".to_owned(),
                    ));
                }
                let (shape, data) = extract_tensor_as_f32(&outputs[0])?;
                (shape, data, in_w, in_h, new_w, new_h, provider)
            };

            // If the model isn't a 256-channel SAM ViT encoder, fall back to single-channel box crop.
            if emb_shape.len() != 4 || emb_shape[1] != 256 || emb_shape[2] <= 0 || emb_shape[3] <= 0
            {
                if !has_negative_points
                    && let Some(fallback_box) = derive_fallback_crop_box(box_uv, points)
                {
                    return infer_subject_on_box_crop(
                        rgba16_srgb,
                        src_width,
                        src_height,
                        fallback_box,
                        mask_dim,
                        spec,
                        model_path,
                    );
                }
                return Err(AiError::InvalidModel(format!(
                    "{} did not output 256-channel SAM image embeddings",
                    spec.name
                )));
            }

            let emb_data = Arc::new(emb_data);

            {
                let mut cache = sam_embedding_cache()
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                cache.retain(|e| {
                    !(e.model_path == model_path
                        && e.src_width == src_width
                        && e.src_height == src_height
                        && e.content_fingerprint == fingerprint)
                });
                if cache.len() >= SAM_EMBEDDING_CACHE_CAPACITY {
                    cache.remove(0);
                }
                cache.push(CachedSamEmbedding {
                    model_path: model_path.to_path_buf(),
                    src_width,
                    src_height,
                    content_fingerprint: fingerprint,
                    emb_shape: emb_shape.clone(),
                    emb_data: Arc::clone(&emb_data),
                    in_w,
                    in_h,
                    new_w,
                    new_h,
                    provider_label: enc_provider.clone(),
                });
            }

            (
                emb_shape,
                emb_data,
                in_w,
                in_h,
                new_w,
                new_h,
                enc_provider,
                false,
            )
        };

    let emb_c = emb_shape[1] as usize;
    let emb_h = emb_shape[2] as usize;
    let emb_w = emb_shape[3] as usize;

    // Stage 2: SAM Mask Decoder with combined box + positive/negative point prompts.
    let (point_coords, point_labels) = encode_sam_prompt_tensors(box_uv, points, new_w, new_h);
    let num_prompt_pts = point_labels.len();

    let (mask_shape, mask_data, iou_scores) = {
        let dec_cached = get_or_load_session(&dec_path)?;
        let mut dec_guard = dec_cached
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let input_specs: Vec<(String, ValueType)> = dec_guard
            .session
            .inputs()
            .iter()
            .map(|o| (o.name().to_owned(), o.dtype().clone()))
            .collect();
        let output_names: Vec<String> = dec_guard
            .session
            .outputs()
            .iter()
            .map(|o| o.name().to_owned())
            .collect();

        let mut dec_inputs: Vec<(String, SessionInputValue<'_>)> =
            Vec::with_capacity(input_specs.len());
        for (name, dtype) in &input_specs {
            let lower = name.to_ascii_lowercase();
            let tensor: SessionInputValue<'_> = if lower == "image_embeddings"
                || lower.contains("embed")
            {
                create_typed_tensor_from_slice(
                    dtype,
                    vec![1, emb_c, emb_h, emb_w],
                    emb_data.as_slice(),
                )?
            } else if lower == "point_coords" || lower.contains("coord") {
                create_typed_tensor_from_slice(
                    dtype,
                    vec![1, num_prompt_pts, 2],
                    point_coords.as_slice(),
                )?
            } else if lower == "point_labels" || lower.contains("label") {
                create_typed_tensor_from_slice(
                    dtype,
                    vec![1, num_prompt_pts],
                    point_labels.as_slice(),
                )?
            } else if lower == "has_mask_input" || lower.contains("has_mask") {
                create_typed_tensor(dtype, vec![1], vec![0.0])?.into()
            } else if lower == "mask_input" || lower.contains("mask_in") {
                create_typed_tensor(dtype, vec![1, 1, 256, 256], vec![0.0; 256 * 256])?.into()
            } else if lower == "orig_im_size" || lower.contains("orig_im") || lower.contains("size")
            {
                create_typed_tensor(dtype, vec![2], vec![new_h as f32, new_w as f32])?.into()
            } else {
                return Err(AiError::Inference(format!(
                    "Unsupported MobileSAM decoder input '{name}'"
                )));
            };
            dec_inputs.push((name.clone(), tensor));
        }

        let dec_outputs = dec_guard.session.run(dec_inputs).map_err(|e| {
            AiError::Inference(format!("{} mask decoder run failed: {e}", spec.name))
        })?;
        if dec_outputs.len() == 0 {
            return Err(AiError::Inference(
                "MobileSAM mask decoder returned zero outputs".to_owned(),
            ));
        }

        let mut best_mask: Option<(bool, Vec<i64>, Vec<f32>)> = None;
        let mut iou_vec: Option<Vec<f32>> = None;

        for idx in 0..dec_outputs.len() {
            let out_name = output_names
                .get(idx)
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();
            let Ok((sh_vec, vals)) = extract_tensor_as_f32(&dec_outputs[idx]) else {
                continue;
            };
            if sh_vec.len() == 4 && sh_vec[1] > 0 && sh_vec[2] > 0 && sh_vec[3] > 0 {
                let is_primary =
                    out_name == "masks" || (out_name.contains("mask") && !out_name.contains("low"));
                let replace = match &best_mask {
                    None => true,
                    Some((prev_primary, prev_sh, _)) => {
                        (is_primary && !prev_primary)
                            || (is_primary == *prev_primary
                                && sh_vec[2] * sh_vec[3] > prev_sh[2] * prev_sh[3])
                    }
                };
                if replace {
                    best_mask = Some((is_primary, sh_vec, vals));
                }
            } else if out_name.contains("iou") || (iou_vec.is_none() && sh_vec.len() <= 2) {
                iou_vec = Some(vals);
            }
        }

        let Some((_, m_shape, m_data)) = best_mask else {
            return Err(AiError::Inference(
                "MobileSAM decoder did not return a rank-4 mask tensor".to_owned(),
            ));
        };
        (m_shape, m_data, iou_vec)
    };

    let num_masks = mask_shape[1] as usize;
    let out_h = mask_shape[2] as usize;
    let out_w = mask_shape[3] as usize;
    let out_hw = out_w * out_h;
    if mask_data.len() < num_masks * out_hw {
        return Err(AiError::Inference(format!(
            "MobileSAM mask tensor too small: got {}, expected {}",
            mask_data.len(),
            num_masks * out_hw
        )));
    }

    // Pick highest-IoU mask channel (or channel 0 if single-mask decoder).
    let best_ch = if let Some(ious) = iou_scores
        && num_masks > 1
    {
        (0..num_masks.min(ious.len()))
            .filter(|&i| ious[i].is_finite())
            .max_by(|&a, &b| ious[a].total_cmp(&ious[b]))
            .unwrap_or(0)
    } else {
        0
    };

    let ch_slice = &mask_data[best_ch * out_hw..(best_ch + 1) * out_hw];
    let prob_full: Vec<f32> = ch_slice
        .par_iter()
        .map(|&v| {
            if v.is_finite() {
                1.0 / (1.0 + (-v.clamp(-40.0, 40.0)).exp())
            } else {
                0.0
            }
        })
        .collect();

    // If decoder returned a square padded mask (e.g. [1, N, 256, 256]) for a non-square image,
    // crop to the proportional active (new_w/in_w, new_h/in_h) top-left region; if it already
    // unpadded to (new_w, new_h) or (sw, sh), use the full output directly.
    let already_unpadded =
        (out_w.abs_diff(new_w) <= 2 && out_h.abs_diff(new_h) <= 2) || (out_w == sw && out_h == sh);
    let (active_w, active_h, active_prob) =
        if !already_unpadded && out_w == out_h && (new_w != in_w || new_h != in_h) {
            let aw = ((out_w as f32 * new_w as f32 / in_w.max(1) as f32).round() as usize)
                .clamp(1, out_w);
            let ah = ((out_h as f32 * new_h as f32 / in_h.max(1) as f32).round() as usize)
                .clamp(1, out_h);
            let mut cropped = vec![0.0f32; aw * ah];
            for y in 0..ah {
                cropped[y * aw..(y + 1) * aw]
                    .copy_from_slice(&prob_full[y * out_w..y * out_w + aw]);
            }
            (aw, ah, cropped)
        } else {
            (out_w, out_h, prob_full)
        };

    let resized = resize_f32_map_bilinear(&active_prob, active_w, active_h, mask_w, mask_h);
    let rgb_guide = extract_rgb_preview(rgba16_srgb, sw, sh, mask_w, mask_h);
    let radius = (mask_w.min(mask_h) / 64).clamp(4, 12);
    let refined = guided_filter_rgb(&rgb_guide, &resized, mask_w, mask_h, radius, 0.0015);

    let model_label = if spec.name.starts_with("MobileSAM") {
        "MobileSAM"
    } else {
        spec.name.as_str()
    };
    let pt_count = points.len();
    let mode_label = match (cache_hit, box_uv.is_some(), pt_count) {
        (true, true, 0) => "Cached Encoder + Box".to_owned(),
        (true, false, 0) => "Cached Encoder".to_owned(),
        (true, _, n) => format!("Cached Encoder + {n} pts"),
        (false, true, 0) => "Box Prompt".to_owned(),
        (false, true, n) => format!("Box + {n} pts"),
        (false, false, n) => format!("{n} pts"),
    };

    Ok(GeneratedMask {
        target: AiMaskTarget::Subject,
        width: mask_w as u32,
        height: mask_h as u32,
        alpha_r8: quantize_u8(&refined),
        engine_label: format!("ONNX {model_label} ({mode_label}) • {enc_provider}"),
        elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
    })
}

/// Runs true 2-stage box-prompted `MobileSAM` (`mobile_sam_image_encoder.onnx` +
/// `sam_mask_decoder_single.onnx`) conditioned on `box_uv`.
///
/// If the installed `ObjectSelect` file is instead a single-stage binary segmentation model
/// without a SAM decoder companion, falls back cleanly to [`infer_subject_on_box_crop`].
#[allow(dead_code)]
pub(crate) fn infer_object_box_mask(
    rgba16_srgb: &[u16],
    src_width: u32,
    src_height: u32,
    box_uv: [f32; 4],
    mask_dim: u32,
    spec: &ModelSpec,
    model_path: &Path,
) -> Result<GeneratedMask, AiError> {
    infer_object_prompt_mask(
        rgba16_srgb,
        src_width,
        src_height,
        Some(box_uv),
        &[],
        mask_dim,
        spec,
        model_path,
    )
}

/// Runs a single-channel foreground segmentation model (`BiRefNet-Lite`, `BEN2`, `RMBG-1.4`,
/// or a custom single-stage model) on a padded crop around `box_uv`, projecting the matte
/// back into the full frame and refining edges with 3-channel RGB color-guided filtering.
pub(crate) fn infer_subject_on_box_crop(
    rgba16_srgb: &[u16],
    src_width: u32,
    src_height: u32,
    box_uv: [f32; 4],
    mask_dim: u32,
    spec: &ModelSpec,
    model_path: &Path,
) -> Result<GeneratedMask, AiError> {
    let start = Instant::now();
    let (mask_w, mask_h) = compute_target_dims(src_width, src_height, mask_dim);
    let cached = get_or_load_session(model_path)?;
    let mut guard = cached
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let provider = guard.provider.label();
    let (in_w, in_h) = resolve_input_hw(
        &guard.session,
        spec.input_width as usize,
        spec.input_height as usize,
    );
    let (mean, std) = spec.normalization.mean_std();

    // Crop a padded window around `box_uv` so subject segmentation isolates the target object.
    let sw = src_width as usize;
    let sh = src_height as usize;
    let bx0 = ((box_uv[0] * sw as f32).floor() as usize).min(sw.saturating_sub(1));
    let by0 = ((box_uv[1] * sh as f32).floor() as usize).min(sh.saturating_sub(1));
    let bx1 = ((box_uv[2] * sw as f32).ceil() as usize).clamp(bx0 + 1, sw);
    let by1 = ((box_uv[3] * sh as f32).ceil() as usize).clamp(by0 + 1, sh);
    let pad_x = ((bx1 - bx0) / 4).max(8);
    let pad_y = ((by1 - by0) / 4).max(8);
    let cx0 = bx0.saturating_sub(pad_x);
    let cy0 = by0.saturating_sub(pad_y);
    let cx1 = (bx1 + pad_x).min(sw);
    let cy1 = (by1 + pad_y).min(sh);
    let cw = (cx1 - cx0).max(1);
    let ch = (cy1 - cy0).max(1);

    let crop_uv = [
        cx0 as f32 / sw as f32,
        cy0 as f32 / sh as f32,
        cx1 as f32 / sw as f32,
        cy1 as f32 / sh as f32,
    ];
    let input_data =
        resize_rgba16_crop_to_nchw_f32(rgba16_srgb, sw, sh, crop_uv, in_w, in_h, mean, std);
    let input_tensor =
        create_input_tensor_for_session(&guard.session, [1, 3, in_h, in_w], input_data)?;
    let outputs = guard
        .session
        .run(ort::inputs![input_tensor])
        .map_err(|e| AiError::Inference(format!("{} box-crop run failed: {e}", spec.name)))?;
    if outputs.len() == 0 {
        return Err(AiError::Inference(
            "Object select model returned zero outputs".to_owned(),
        ));
    }

    let (shape, data) = extract_tensor_as_f32(&outputs[0])?;
    drop(outputs);
    drop(guard);
    if shape.len() == 4 && shape[1] > 4 {
        return Err(AiError::InvalidModel(format!(
            "{} produced {}-channel embeddings instead of a single-channel mask (missing decoder)",
            spec.name, shape[1]
        )));
    }
    let (out_w, out_h, raw_map) = extract_single_channel_map(&shape, &data)?;
    let norm_crop = normalize_probability_map(raw_map);

    // Project crop mask back into full `(mask_w, mask_h)` frame with bilinear sampling inside `box_uv`.
    let mut full_mask = vec![0.0f32; mask_w * mask_h];
    let mx0 = ((box_uv[0] * mask_w as f32).floor() as usize).min(mask_w.saturating_sub(1));
    let my0 = ((box_uv[1] * mask_h as f32).floor() as usize).min(mask_h.saturating_sub(1));
    let mx1 = ((box_uv[2] * mask_w as f32).ceil() as usize).clamp(mx0 + 1, mask_w);
    let my1 = ((box_uv[3] * mask_h as f32).ceil() as usize).clamp(my0 + 1, mask_h);

    let u_crop0 = cx0 as f32 / sw as f32;
    let v_crop0 = cy0 as f32 / sh as f32;
    let u_crop_span = (cw as f32 / sw as f32).max(1e-5);
    let v_crop_span = (ch as f32 / sh as f32).max(1e-5);

    for y in my0..my1 {
        let v = (y as f32 + 0.5) / mask_h as f32;
        let cv = ((v - v_crop0) / v_crop_span).clamp(0.0, 1.0);
        for x in mx0..mx1 {
            let u = (x as f32 + 0.5) / mask_w as f32;
            let cu = ((u - u_crop0) / u_crop_span).clamp(0.0, 1.0);
            full_mask[y * mask_w + x] = sample_f32_map_bilinear(&norm_crop, out_w, out_h, cu, cv);
        }
    }

    let rgb_guide = extract_rgb_preview(rgba16_srgb, sw, sh, mask_w, mask_h);
    let radius = (mask_w.min(mask_h) / 64).clamp(4, 12);
    let refined = guided_filter_rgb(&rgb_guide, &full_mask, mask_w, mask_h, radius, 0.0015);

    Ok(GeneratedMask {
        target: AiMaskTarget::Subject,
        width: mask_w as u32,
        height: mask_h as u32,
        alpha_r8: quantize_u8(&refined),
        engine_label: format!("ONNX {} (Box Crop) • {provider}", spec.name),
        elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
    })
}
