//! OpenCV Zoo YuNet neural face detection and SFace 128-D neural face identity embeddings.

use super::tensors::resolve_input_hw;
use super::{create_input_tensor_for_session, extract_tensor_as_f32, get_or_load_session};
use crate::culling::{DetectedFace, compute_face_embedding_16_from_rgb8};
use crate::models::AiError;
use std::path::Path;

/// Runs OpenCV Zoo YuNet (`face_detection_yunet_2023mar.onnx`) neural face detection on an
/// `rgb8` image and returns normalized `[u0, v0, u1, v1]` face detections after IoU NMS (`0.35`).
pub(crate) fn infer_yunet_faces(
    rgb8: &[u8],
    width: u32,
    height: u32,
    model_path: &Path,
    score_thresh: f32,
) -> Result<Vec<DetectedFace>, AiError> {
    let boxes = infer_yunet_boxes(rgb8, width, height, model_path, score_thresh)?;
    let mut faces: Vec<_> = boxes
        .into_iter()
        .map(|(_, box_uv)| DetectedFace {
            box_uv,
            embedding: compute_face_embedding_16_from_rgb8(rgb8, width, height, box_uv),
            neural_embedding: None,
        })
        .collect();
    faces.sort_by(|a, b| {
        a.box_uv[0]
            .total_cmp(&b.box_uv[0])
            .then_with(|| a.box_uv[1].total_cmp(&b.box_uv[1]))
    });
    Ok(faces)
}

/// Masking only needs locations and confidence. Skip identity descriptors and recognition.
pub(crate) fn infer_yunet_boxes(
    rgb8: &[u8],
    width: u32,
    height: u32,
    model_path: &Path,
    score_thresh: f32,
) -> Result<Vec<(f32, [f32; 4])>, AiError> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgb8.len() < w.saturating_mul(h).saturating_mul(3) {
        return Ok(Vec::new());
    }

    let cached = get_or_load_session(model_path)?;
    let mut guard = cached
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let (in_w, in_h) = resolve_input_hw(&guard.session, 320, 320);

    // YuNet expects BGR float32 in [0..255] NCHW layout; letterbox non-square images
    // into (in_w, in_h) preserving aspect ratio so faces are never distorted.
    let (bgr_nchw, pad_x, pad_y, scaled_w, scaled_h) =
        letterbox_rgb8_to_bgr_nchw_f32(rgb8, w, h, in_w, in_h);
    let output_names: Vec<String> = guard
        .session
        .outputs()
        .iter()
        .map(|o| o.name().to_owned())
        .collect();

    let input_tensor =
        create_input_tensor_for_session(&guard.session, [1, 3, in_h, in_w], bgr_nchw)?;
    let outputs = guard
        .session
        .run(ort::inputs![input_tensor])
        .map_err(|e| AiError::Inference(format!("YuNet face detection run failed: {e}")))?;

    if outputs.len() < 9 {
        return Err(AiError::Inference(format!(
            "YuNet expected at least 9 output tensors (cls/obj/bbox across strides 8/16/32), got {}",
            outputs.len()
        )));
    }

    let find_output_idx = |expected_name: &str, fallback_idx: usize| -> Option<usize> {
        output_names
            .iter()
            .position(|name| name == expected_name)
            .or_else(|| (fallback_idx < outputs.len()).then_some(fallback_idx))
    };

    let thresh = score_thresh.clamp(0.01, 0.999);
    let mut candidates: Vec<(f32, [f32; 4])> = Vec::new();
    let strides = [8usize, 16, 32];

    for (s_idx, &stride) in strides.iter().enumerate() {
        let Some(cls_idx) = find_output_idx(&format!("cls_{stride}"), s_idx) else {
            continue;
        };
        let Some(obj_idx) = find_output_idx(&format!("obj_{stride}"), 3 + s_idx) else {
            continue;
        };
        let Some(bbox_idx) = find_output_idx(&format!("bbox_{stride}"), 6 + s_idx) else {
            continue;
        };

        let (_, cls_data) = extract_tensor_as_f32(&outputs[cls_idx])?;
        let (_, obj_data) = extract_tensor_as_f32(&outputs[obj_idx])?;
        let (_, bbox_data) = extract_tensor_as_f32(&outputs[bbox_idx])?;

        let cols = in_w.div_ceil(stride).max(1);
        let rows = in_h.div_ceil(stride).max(1);
        let anchor_count = (rows * cols)
            .min(cls_data.len())
            .min(obj_data.len())
            .min(bbox_data.len() / 4);
        let stride_f = stride as f32;
        let inv_scaled_w = 1.0 / scaled_w.max(1.0);
        let inv_scaled_h = 1.0 / scaled_h.max(1.0);

        for idx in 0..anchor_count {
            let cls_v = cls_data[idx];
            let obj_v = obj_data[idx];
            if !cls_v.is_finite() || !obj_v.is_finite() {
                continue;
            }
            let score = (cls_v.clamp(0.0, 1.0) * obj_v.clamp(0.0, 1.0)).sqrt();
            if score < thresh {
                continue;
            }

            let anchor_x = (idx % cols) as f32;
            let anchor_y = (idx / cols) as f32;
            let b = idx * 4;
            let dx = bbox_data[b];
            let dy = bbox_data[b + 1];
            let dw = bbox_data[b + 2];
            let dh = bbox_data[b + 3];
            if !(dx.is_finite() && dy.is_finite() && dw.is_finite() && dh.is_finite()) {
                continue;
            }

            let cx = (anchor_x + dx) * stride_f;
            let cy = (anchor_y + dy) * stride_f;
            let bw = dw.clamp(-10.0, 10.0).exp() * stride_f;
            let bh = dh.clamp(-10.0, 10.0).exp() * stride_f;

            let u0 = (((cx - 0.5 * bw) - pad_x) * inv_scaled_w).clamp(0.0, 1.0);
            let v0 = (((cy - 0.5 * bh) - pad_y) * inv_scaled_h).clamp(0.0, 1.0);
            let u1 = (((cx + 0.5 * bw) - pad_x) * inv_scaled_w).clamp(0.0, 1.0);
            let v1 = (((cy + 0.5 * bh) - pad_y) * inv_scaled_h).clamp(0.0, 1.0);

            if u1 > u0 + 1e-4 && v1 > v0 + 1e-4 {
                candidates.push((score, [u0, v0, u1, v1]));
            }
        }
    }

    Ok(nms_boxes_uv(candidates, 0.35, 64))
}

/// Runs OpenCV Zoo SFace (`face_recognition_sface_2021dec.onnx`) on a face crop defined by
/// normalized UV coordinates `bbox_uv = [u0, v0, u1, v1]`, returning an L2-normalized 128-D
/// neural identity embedding.
pub(crate) fn infer_sface_embedding(
    rgb8: &[u8],
    width: u32,
    height: u32,
    bbox_uv: [f32; 4],
    model_path: &Path,
) -> Result<Vec<f32>, AiError> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgb8.len() < w.saturating_mul(h).saturating_mul(3) {
        return Err(AiError::Inference(
            "Invalid or empty RGB8 image buffer for SFace embedding".to_owned(),
        ));
    }

    let u0 = bbox_uv[0].clamp(0.0, 1.0);
    let v0 = bbox_uv[1].clamp(0.0, 1.0);
    let u1 = bbox_uv[2].clamp(0.0, 1.0);
    let v1 = bbox_uv[3].clamp(0.0, 1.0);
    if u1 <= u0 + 1e-5 || v1 <= v0 + 1e-5 {
        return Err(AiError::Inference(
            "Degenerate face bounding box for SFace embedding".to_owned(),
        ));
    }

    let cached = get_or_load_session(model_path)?;
    let mut guard = cached
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let (in_w, in_h) = resolve_input_hw(&guard.session, 112, 112);

    // SFace expects 112x112 BGR float32 [0..255] NCHW.
    let bgr_nchw = resize_rgb8_crop_to_bgr_nchw_f32(rgb8, w, h, [u0, v0, u1, v1], in_w, in_h);
    let input_tensor =
        create_input_tensor_for_session(&guard.session, [1, 3, in_h, in_w], bgr_nchw)?;
    let outputs = guard
        .session
        .run(ort::inputs![input_tensor])
        .map_err(|e| AiError::Inference(format!("SFace embedding run failed: {e}")))?;

    if outputs.len() == 0 {
        return Err(AiError::Inference(
            "SFace model returned zero outputs".to_owned(),
        ));
    }

    let (_, mut embedding) = extract_tensor_as_f32(&outputs[0])?;
    if embedding.is_empty() {
        return Err(AiError::Inference(
            "SFace model returned an empty embedding vector".to_owned(),
        ));
    }

    let mut norm_sq = 0.0f32;
    for v in &mut embedding {
        if !v.is_finite() {
            *v = 0.0;
        }
        norm_sq += *v * *v;
    }
    let norm = norm_sq.sqrt();
    if norm <= 1e-8 {
        return Err(AiError::Inference(
            "SFace model produced a zero-norm embedding".to_owned(),
        ));
    }
    let inv_norm = 1.0 / norm;
    for v in &mut embedding {
        *v *= inv_norm;
    }

    Ok(embedding)
}

/// Letterboxes an `rgb8` image into a `(dst_w, dst_h)` **BGR float32 `[0.0 ..= 255.0]` NCHW**
/// tensor preserving aspect ratio with centered black padding.
///
/// Returns `(bgr_nchw, pad_x, pad_y, scaled_w, scaled_h)` in destination pixel coordinates so
/// detected boxes can be mapped cleanly back to `[0..1]` UV coordinates in the original image.
pub(super) fn letterbox_rgb8_to_bgr_nchw_f32(
    rgb8: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> (Vec<f32>, f32, f32, f32, f32) {
    let hw = dst_w * dst_h;
    let mut out = vec![0.0f32; 3 * hw];
    let scale = (dst_w as f32 / src_w.max(1) as f32).min(dst_h as f32 / src_h.max(1) as f32);
    let scaled_w = ((src_w as f32 * scale).round() as usize).clamp(1, dst_w);
    let scaled_h = ((src_h as f32 * scale).round() as usize).clamp(1, dst_h);
    let pad_x = (dst_w - scaled_w) / 2;
    let pad_y = (dst_h - scaled_h) / 2;

    let max_x = src_w.saturating_sub(1) as f32;
    let max_y = src_h.saturating_sub(1) as f32;
    let inv_scale_x = src_w as f32 / scaled_w as f32;
    let inv_scale_y = src_h as f32 / scaled_h as f32;

    for y in 0..scaled_h {
        let fy = ((y as f32 + 0.5) * inv_scale_y - 0.5).clamp(0.0, max_y);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = fy - y0 as f32;
        let wy0 = 1.0 - wy;
        let row0 = y0 * src_w;
        let row1 = y1 * src_w;
        let dst_row = (pad_y + y) * dst_w;

        for x in 0..scaled_w {
            let fx = ((x as f32 + 0.5) * inv_scale_x - 0.5).clamp(0.0, max_x);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = fx - x0 as f32;
            let wx0 = 1.0 - wx;

            let w00 = wx0 * wy0;
            let w10 = wx * wy0;
            let w01 = wx0 * wy;
            let w11 = wx * wy;

            let i00 = (row0 + x0) * 3;
            let i10 = (row0 + x1) * 3;
            let i01 = (row1 + x0) * 3;
            let i11 = (row1 + x1) * 3;

            let r = rgb8[i00] as f32 * w00
                + rgb8[i10] as f32 * w10
                + rgb8[i01] as f32 * w01
                + rgb8[i11] as f32 * w11;
            let g = rgb8[i00 + 1] as f32 * w00
                + rgb8[i10 + 1] as f32 * w10
                + rgb8[i01 + 1] as f32 * w01
                + rgb8[i11 + 1] as f32 * w11;
            let b = rgb8[i00 + 2] as f32 * w00
                + rgb8[i10 + 2] as f32 * w10
                + rgb8[i01 + 2] as f32 * w01
                + rgb8[i11 + 2] as f32 * w11;

            let dst_idx = dst_row + pad_x + x;
            out[dst_idx] = b;
            out[hw + dst_idx] = g;
            out[2 * hw + dst_idx] = r;
        }
    }

    (
        out,
        pad_x as f32,
        pad_y as f32,
        scaled_w as f32,
        scaled_h as f32,
    )
}

/// Bilinearly samples a normalized UV sub-rectangle `[u0, v0, u1, v1]` from an `rgb8` image
/// into a `(dst_w, dst_h)` **BGR float32 `[0.0 ..= 255.0]` NCHW** tensor (`[1, 3, dst_h, dst_w]`).
fn resize_rgb8_crop_to_bgr_nchw_f32(
    rgb8: &[u8],
    src_w: usize,
    src_h: usize,
    crop_uv: [f32; 4],
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    let hw = dst_w * dst_h;
    let mut out = vec![0.0f32; 3 * hw];

    let x_start = crop_uv[0].clamp(0.0, 1.0) * src_w as f32;
    let y_start = crop_uv[1].clamp(0.0, 1.0) * src_h as f32;
    let crop_w =
        ((crop_uv[2].clamp(0.0, 1.0) - crop_uv[0].clamp(0.0, 1.0)).max(1e-5)) * src_w as f32;
    let crop_h =
        ((crop_uv[3].clamp(0.0, 1.0) - crop_uv[1].clamp(0.0, 1.0)).max(1e-5)) * src_h as f32;

    let max_x = (src_w.saturating_sub(1)) as f32;
    let max_y = (src_h.saturating_sub(1)) as f32;
    let scale_x = crop_w / dst_w.max(1) as f32;
    let scale_y = crop_h / dst_h.max(1) as f32;

    for y in 0..dst_h {
        let fy = (y_start + (y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = fy - y0 as f32;
        let wy0 = 1.0 - wy;
        let row0 = y0 * src_w;
        let row1 = y1 * src_w;
        let dst_row = y * dst_w;

        for x in 0..dst_w {
            let fx = (x_start + (x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = fx - x0 as f32;
            let wx0 = 1.0 - wx;

            let w00 = wx0 * wy0;
            let w10 = wx * wy0;
            let w01 = wx0 * wy;
            let w11 = wx * wy;

            let i00 = (row0 + x0) * 3;
            let i10 = (row0 + x1) * 3;
            let i01 = (row1 + x0) * 3;
            let i11 = (row1 + x1) * 3;

            let r = rgb8[i00] as f32 * w00
                + rgb8[i10] as f32 * w10
                + rgb8[i01] as f32 * w01
                + rgb8[i11] as f32 * w11;
            let g = rgb8[i00 + 1] as f32 * w00
                + rgb8[i10 + 1] as f32 * w10
                + rgb8[i01 + 1] as f32 * w01
                + rgb8[i11 + 1] as f32 * w11;
            let b = rgb8[i00 + 2] as f32 * w00
                + rgb8[i10 + 2] as f32 * w10
                + rgb8[i01 + 2] as f32 * w01
                + rgb8[i11 + 2] as f32 * w11;

            let dst_idx = dst_row + x;
            // BGR order in [0..255]
            out[dst_idx] = b;
            out[hw + dst_idx] = g;
            out[2 * hw + dst_idx] = r;
        }
    }

    out
}

fn iou_uv(a: [f32; 4], b: [f32; 4]) -> f32 {
    let ix0 = a[0].max(b[0]);
    let iy0 = a[1].max(b[1]);
    let ix1 = a[2].min(b[2]);
    let iy1 = a[3].min(b[3]);
    let inter = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union > 1e-8 { inter / union } else { 0.0 }
}

fn nms_boxes_uv(
    mut candidates: Vec<(f32, [f32; 4])>,
    iou_thresh: f32,
    max_keep: usize,
) -> Vec<(f32, [f32; 4])> {
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut kept: Vec<(f32, [f32; 4])> = Vec::new();
    for (score, cand) in candidates {
        if kept
            .iter()
            .all(|&(_, prev)| iou_uv(prev, cand) <= iou_thresh)
        {
            kept.push((score, cand));
            if kept.len() >= max_keep {
                break;
            }
        }
    }
    kept
}
