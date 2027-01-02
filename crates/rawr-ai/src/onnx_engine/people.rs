//! Multi-part portrait face parsing (`SegFormer-B5 Face Parsing`) and full-body human/clothes
//! parsing (`SegFormer-B2 Human/Clothes`) with per-person corridor gating.

use super::preprocess::{
    resize_f32_map_bilinear, resize_rgba16_crop_to_nchw_f32, resize_rgba16_to_nchw_f32,
    sample_f32_map_bilinear,
};
use super::tensors::{extract_single_channel_map, resolve_input_hw};
use super::{
    create_input_tensor_for_session, extract_tensor_as_f32, get_or_load_session,
    normalize_probability_map,
};
use crate::masks::smoothstep;
use crate::models::{AiError, AiModelKind, ModelSpec};
use crate::object_people::{PeopleMaskPart, people_part_class_indices};
use ort::value::ValueType;
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;

/// Runs ONNX multi-part human/portrait parsing (`SegFormer-B5 Face Parsing` / `SegFormer-B2 Human/Clothes`)
/// ONCE per detected face crop (or once full-frame) and extracts upscaled `(mask_w × mask_h)`
/// probability maps for ALL requested `parts`.
///
/// When `person_box_uv` is `Some(box_uv)`, scopes face-parsing to ONLY that detected person
/// and applies a smooth spatial person corridor to full-frame human/clothes outputs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn infer_people_parts_batch_prob_maps(
    rgba16_srgb: &[u16],
    src_width: u32,
    src_height: u32,
    parts: &[PeopleMaskPart],
    person_box_uv: Option<[f32; 4]>,
    mask_w: usize,
    mask_h: usize,
    spec: &ModelSpec,
    model_path: &Path,
    faces: &[[f32; 4]],
) -> Result<HashMap<PeopleMaskPart, (Vec<f32>, String)>, AiError> {
    if parts.is_empty() {
        return Ok(HashMap::new());
    }
    let sw = src_width as usize;
    let sh = src_height as usize;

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

    let static_out_classes = guard
        .session
        .outputs()
        .first()
        .and_then(|o| match o.dtype() {
            ValueType::Tensor { shape, .. } if shape.len() == 4 && shape[1] > 0 => {
                Some(shape[1] as usize)
            }
            _ => None,
        });
    let use_face_crops = !faces.is_empty()
        && spec.kind == AiModelKind::PeopleSegment
        && static_out_classes != Some(18)
        && !spec.filename.contains("clothes")
        && !spec.filename.contains("human");

    if use_face_crops {
        let mut canvases: HashMap<PeopleMaskPart, Vec<f32>> = parts
            .iter()
            .copied()
            .map(|p| (p, vec![0.0f32; mask_w * mask_h]))
            .collect();

        for &face in faces {
            let crop_uv = compute_face_head_crop_uv(face, sw, sh);
            let input_data =
                resize_rgba16_crop_to_nchw_f32(rgba16_srgb, sw, sh, crop_uv, in_w, in_h, mean, std);
            let input_tensor =
                create_input_tensor_for_session(&guard.session, [1, 3, in_h, in_w], input_data)?;
            let outputs = guard.session.run(ort::inputs![input_tensor]).map_err(|e| {
                AiError::Inference(format!("{} face-crop parse run failed: {e}", spec.name))
            })?;
            if outputs.len() == 0 {
                return Err(AiError::Inference(
                    "People parsing model returned zero outputs".to_owned(),
                ));
            }
            let (shape, data) = extract_tensor_as_f32(&outputs[0])?;

            let [cu0, cv0, cu1, cv1] = crop_uv;
            let cu_span = (cu1 - cu0).max(1e-5);
            let cv_span = (cv1 - cv0).max(1e-5);
            let mx0 = ((cu0 * mask_w as f32).floor() as usize).min(mask_w.saturating_sub(1));
            let my0 = ((cv0 * mask_h as f32).floor() as usize).min(mask_h.saturating_sub(1));
            let mx1 = ((cu1 * mask_w as f32).ceil() as usize).clamp(mx0 + 1, mask_w);
            let my1 = ((cv1 * mask_h as f32).ceil() as usize).clamp(my0 + 1, mask_h);
            const BORDER_FADE: f32 = 0.06;

            for &part in parts {
                let (out_w, out_h, part_prob) =
                    extract_people_part_probability_map(&shape, &data, part)?;
                let Some(canvas) = canvases.get_mut(&part) else {
                    continue;
                };
                for y in my0..my1 {
                    let v = (y as f32 + 0.5) / mask_h as f32;
                    let lv = ((v - cv0) / cv_span).clamp(0.0, 1.0);
                    let mut fade_y = 1.0f32;
                    if cv0 > 1e-3 {
                        fade_y = fade_y.min((lv / BORDER_FADE).clamp(0.0, 1.0));
                    }
                    if cv1 < 1.0 - 1e-3 {
                        fade_y = fade_y.min(((1.0 - lv) / BORDER_FADE).clamp(0.0, 1.0));
                    }

                    let row = y * mask_w;
                    for x in mx0..mx1 {
                        let u = (x as f32 + 0.5) / mask_w as f32;
                        let lu = ((u - cu0) / cu_span).clamp(0.0, 1.0);
                        let mut fade = fade_y;
                        if cu0 > 1e-3 {
                            fade = fade.min((lu / BORDER_FADE).clamp(0.0, 1.0));
                        }
                        if cu1 < 1.0 - 1e-3 {
                            fade = fade.min(((1.0 - lu) / BORDER_FADE).clamp(0.0, 1.0));
                        }
                        if part == PeopleMaskPart::FacialHair {
                            // The parser merges beard candidates with scalp hair and skin.
                            // Restrict each person independently before merging the maps.
                            let dx = ((u - face[0]) / (face[2] - face[0]).max(1e-5) - 0.5).abs();
                            let dy = (v - face[1]) / (face[3] - face[1]).max(1e-5);
                            fade *= smoothstep(0.42, 0.57, dy)
                                * smoothstep(1.25, 1.0, dy)
                                * smoothstep(0.60, 0.40, dx);
                        }
                        let p = sample_f32_map_bilinear(&part_prob, out_w, out_h, lu, lv) * fade;
                        let dst = &mut canvas[row + x];
                        if p > *dst {
                            *dst = p;
                        }
                    }
                }
            }
        }

        let n_faces = faces.len();
        let suffix = if n_faces == 1 { "face" } else { "faces" };
        let mut out = HashMap::with_capacity(canvases.len());
        for (part, canvas) in canvases {
            let label = format!(
                "ONNX {} ({}, {} {suffix}) • {provider}",
                spec.name,
                part.label(),
                n_faces
            );
            out.insert(part, (canvas, label));
        }
        return Ok(out);
    }

    // Full-frame inference (when 0 faces detected or running full-body HumanParsing).
    let input_data = resize_rgba16_to_nchw_f32(rgba16_srgb, sw, sh, in_w, in_h, mean, std);
    let input_tensor =
        create_input_tensor_for_session(&guard.session, [1, 3, in_h, in_w], input_data)?;
    let outputs = guard
        .session
        .run(ort::inputs![input_tensor])
        .map_err(|e| AiError::Inference(format!("{} people parse run failed: {e}", spec.name)))?;
    if outputs.len() == 0 {
        return Err(AiError::Inference(
            "People parsing model returned zero outputs".to_owned(),
        ));
    }

    let (shape, data) = extract_tensor_as_f32(&outputs[0])?;
    drop(outputs);
    drop(guard);
    let mut out = HashMap::with_capacity(parts.len());
    for &part in parts {
        let (out_w, out_h, part_prob) = extract_people_part_probability_map(&shape, &data, part)?;
        let mut resized = resize_f32_map_bilinear(&part_prob, out_w, out_h, mask_w, mask_h);
        if part == PeopleMaskPart::FacialHair {
            // Full-frame fallback without face crops. Estimate the lower face
            // from the extent of the parser's skin/hair response.
            let Some(top) = resized.iter().position(|&v| v > 0.30) else {
                out.insert(
                    part,
                    (
                        vec![0.0; mask_w * mask_h],
                        format!("ONNX {} • {provider}", spec.name),
                    ),
                );
                continue;
            };
            let bottom = resized.iter().rposition(|&v| v > 0.30).unwrap_or(top);
            let first = (top / mask_w) as f32;
            let span = ((bottom / mask_w) as f32 - first).max(1.0);
            for (y, row) in resized.chunks_exact_mut(mask_w).enumerate() {
                let weight = smoothstep(0.54, 0.68, (y as f32 - first) / span);
                for p in row {
                    *p *= weight;
                }
            }
        }
        if let Some(box_uv) = person_box_uv {
            apply_person_corridor_gate(&mut resized, mask_w, mask_h, box_uv);
        }
        let label = format!("ONNX {} ({}) • {provider}", spec.name, part.label());
        out.insert(part, (resized, label));
    }
    Ok(out)
}

/// Applies a smooth body/head spatial corridor gate centered on `box_uv` so per-person
/// full-frame segmentation (Body Skin / Clothes / Entire Person) isolates that individual.
fn apply_person_corridor_gate(prob: &mut [f32], w: usize, h: usize, box_uv: [f32; 4]) {
    let cx = 0.5 * (box_uv[0] + box_uv[2]);
    let cy = 0.5 * (box_uv[1] + box_uv[3]);
    let fw = (box_uv[2] - box_uv[0]).max(0.05);
    let fh = (box_uv[3] - box_uv[1]).max(0.05);
    let half_w = (fw * 2.1).clamp(0.14, 0.45);
    let top_v = (cy - fh * 1.4).max(0.0);
    let wf = w.max(1) as f32;
    let hf = h.max(1) as f32;

    for y in 0..h {
        let v = (y as f32 + 0.5) / hf;
        let vy = if v >= top_v {
            1.0
        } else {
            ((v - (top_v - fh * 0.6)) / (fh * 0.6).max(0.01)).clamp(0.0, 1.0)
        };
        let row = y * w;
        for x in 0..w {
            let u = (x as f32 + 0.5) / wf;
            let du = (u - cx).abs();
            let hx = if du <= half_w * 0.72 {
                1.0
            } else {
                (1.0 - (du - half_w * 0.72) / (half_w * 0.55).max(0.01)).clamp(0.0, 1.0)
            };
            prob[row + x] *= hx * vy;
        }
    }
}

/// Include hair and neck, sliding the crop into the image near a border.
fn compute_face_head_crop_uv(box_uv: [f32; 4], w: usize, h: usize) -> [f32; 4] {
    // The parser expects a square head crop in pixels, even on wide group photos.
    let (w, h) = (w as f32, h as f32);
    let fw = (box_uv[2] - box_uv[0]).max(0.01);
    let fh = (box_uv[3] - box_uv[1]).max(0.01);
    let side = ((fw * w).max(fh * h) * 2.6).min(w.min(h));
    let (du, dv) = (side / w, side / h);
    let cx = 0.5 * (box_uv[0] + box_uv[2]);
    let cy = 0.5 * (box_uv[1] + box_uv[3]) + 0.10 * fh;
    let u0 = (cx - 0.5 * du).clamp(0.0, 1.0 - du);
    let v0 = (cy - 0.5 * dv).clamp(0.0, 1.0 - dv);
    [u0, v0, u0 + du, v0 + dv]
}

#[test]
fn parser_crop_is_square_in_pixels_even_at_frame_edges() {
    for (w, h) in [(1920, 1080), (1080, 1920), (1024, 1024)] {
        for face in [
            [0.0, 0.05, 0.12, 0.20],
            [0.44, 0.35, 0.55, 0.53],
            [0.87, 0.81, 1.0, 1.0],
        ] {
            let [l, t, r, b] = compute_face_head_crop_uv(face, w, h);
            assert!(l >= 0.0 && t >= 0.0 && r <= 1.0 && b <= 1.0);
            assert!(l <= face[0] && t <= face[1] && r >= face[2] && b >= face[3]);
            assert!(((r - l) * w as f32 - (b - t) * h as f32).abs() < 0.001);
        }
    }
}

fn extract_people_part_probability_map(
    shape: &[i64],
    data: &[f32],
    part: PeopleMaskPart,
) -> Result<(usize, usize, Vec<f32>), AiError> {
    if shape.len() == 4 && shape[1] >= 3 {
        let classes = shape[1] as usize;
        let h = shape[2];
        let w = shape[3];
        if h <= 0 || w <= 0 {
            return Err(AiError::Inference(format!(
                "Invalid people parsing output dims: {:?}",
                shape
            )));
        }
        let (w, h) = (w as usize, h as usize);
        let hw = w * h;
        if data.len() < classes * hw {
            return Err(AiError::Inference(format!(
                "People parsing output buffer too small: got {}, expected {}",
                data.len(),
                classes * hw
            )));
        }

        if let Some(target_classes) = people_part_class_indices(classes, part) {
            return Ok((w, h, softmax_class_sum(data, classes, hw, target_classes)));
        }

        let idx = (match part {
            PeopleMaskPart::EntirePerson => 1,
            PeopleMaskPart::FaceSkin => 1,
            PeopleMaskPart::BodySkin => 2,
            PeopleMaskPart::Eyebrows => 6,
            PeopleMaskPart::Eyes | PeopleMaskPart::EyeSclera | PeopleMaskPart::IrisPupil => 3,
            PeopleMaskPart::Lips => 4,
            PeopleMaskPart::Teeth => 10,
            PeopleMaskPart::Hair | PeopleMaskPart::FacialHair => 5,
            PeopleMaskPart::Clothes => 6,
        })
        .min(classes - 1);
        Ok((w, h, softmax_class_sum(data, classes, hw, &[idx])))
    } else {
        let (w, h, slice) = extract_single_channel_map(shape, data)?;
        Ok((w, h, normalize_probability_map(slice)))
    }
}

fn softmax_class_sum(
    data: &[f32],
    classes: usize,
    hw: usize,
    target_classes: &[usize],
) -> Vec<f32> {
    let mut probs = vec![0.0f32; hw];
    probs.par_iter_mut().enumerate().for_each(|(idx, dst)| {
        let mut max_logit = f32::NEG_INFINITY;
        for c in 0..classes {
            let v = data[c * hw + idx];
            if v.is_finite() && v > max_logit {
                max_logit = v;
            }
        }
        if !max_logit.is_finite() {
            *dst = 0.0;
            return;
        }
        let mut sum_exp = 0.0f32;
        for c in 0..classes {
            let v = data[c * hw + idx];
            if v.is_finite() {
                sum_exp += (v - max_logit).exp();
            }
        }
        if sum_exp <= 0.0 {
            *dst = 0.0;
            return;
        }
        let mut target_exp = 0.0f32;
        for &tc in target_classes {
            if tc < classes {
                let v = data[tc * hw + idx];
                if v.is_finite() {
                    target_exp += (v - max_logit).exp();
                }
            }
        }
        *dst = (target_exp / sum_exp).clamp(0.0, 1.0);
    });
    probs
}
