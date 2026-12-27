use super::people_offline::OfflinePortraitContext;
use super::{downsample_rgba16_rgb_luma, skin_likelihood};
use crate::masks::{
    AiMaskTarget, GeneratedMask, box_blur, compute_target_dims, quantize_u8, smoothstep,
};
#[cfg(feature = "onnx")]
use crate::masks::{extract_rgb_preview, guided_filter_rgb};
use crate::models::{AiModelKind, ModelManager};
use rawr_core::PeopleMaskPart;
use std::collections::HashMap;
use std::time::Instant;
use tracing::debug;

#[cfg_attr(not(feature = "onnx"), allow(dead_code))]
pub(crate) fn people_part_class_indices(
    num_classes: usize,
    part: PeopleMaskPart,
) -> Option<&'static [usize]> {
    match num_classes {
        19 => Some(match part {
            PeopleMaskPart::EntirePerson => &[
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
            ],
            PeopleMaskPart::FaceSkin => &[1, 2],
            PeopleMaskPart::BodySkin => &[17],
            PeopleMaskPart::Eyebrows => &[6, 7],
            PeopleMaskPart::Eyes | PeopleMaskPart::EyeSclera | PeopleMaskPart::IrisPupil => &[4, 5],
            PeopleMaskPart::Lips => &[11, 12],
            PeopleMaskPart::Teeth => &[10],
            PeopleMaskPart::Hair => &[13],
            PeopleMaskPart::FacialHair => &[1, 13],
            PeopleMaskPart::Clothes => &[18],
        }),
        18 => Some(match part {
            PeopleMaskPart::EntirePerson => {
                &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
            }
            PeopleMaskPart::FaceSkin
            | PeopleMaskPart::Eyebrows
            | PeopleMaskPart::EyeSclera
            | PeopleMaskPart::IrisPupil
            | PeopleMaskPart::Lips
            | PeopleMaskPart::Teeth
            | PeopleMaskPart::FacialHair => &[11],
            PeopleMaskPart::BodySkin => &[12, 13, 14, 15],
            PeopleMaskPart::Eyes => &[3, 11],
            PeopleMaskPart::Hair => &[2],
            PeopleMaskPart::Clothes => &[4, 5, 6, 7, 8, 9, 10, 17],
        }),
        _ => None,
    }
}

#[cfg_attr(not(feature = "onnx"), allow(dead_code))]
pub(crate) fn refine_people_subpart_prob(
    rgb: &[[f32; 3]],
    base_prob: &[f32],
    w: usize,
    h: usize,
    part: PeopleMaskPart,
) -> Vec<f32> {
    let n = base_prob.len().min(rgb.len());
    match part {
        PeopleMaskPart::EyeSclera | PeopleMaskPart::IrisPupil => {
            let mut min_y = 1.0f32;
            let mut max_y = 0.0f32;
            let mut has_eye = false;
            for i in 0..n {
                if base_prob[i] > 0.25 {
                    let [r, g, b] = rgb[i];
                    let y = 0.299 * r + 0.587 * g + 0.114 * b;
                    min_y = min_y.min(y);
                    max_y = max_y.max(y);
                    has_eye = true;
                }
            }
            if !has_eye {
                return vec![0.0; n];
            }
            let span = (max_y - min_y).max(0.14);
            let mut out = vec![0.0f32; n];
            for i in 0..n {
                let p = base_prob[i];
                if p <= 1e-3 {
                    continue;
                }
                let [r, g, b] = rgb[i];
                let y = 0.299 * r + 0.587 * g + 0.114 * b;
                let max_c = r.max(g).max(b);
                let min_c = r.min(g).min(b);
                let chroma = max_c - min_c;
                let rel_y = ((y - min_y) / span).clamp(0.0, 1.0);

                let sclera_cue = smoothstep(0.42, 0.78, rel_y)
                    * smoothstep(0.22, 0.45, y)
                    * (1.0 - smoothstep(0.14, 0.34, chroma));

                out[i] = match part {
                    PeopleMaskPart::EyeSclera => (p * sclera_cue).clamp(0.0, 1.0),
                    PeopleMaskPart::IrisPupil => {
                        let iris_cue = (1.0 - sclera_cue * 0.90)
                            * smoothstep(0.95, 0.52, rel_y)
                                .max(smoothstep(0.08, 0.24, chroma))
                                .max(0.18);
                        (p * iris_cue).clamp(0.0, 1.0)
                    }
                    _ => p,
                };
            }
            out
        }
        PeopleMaskPart::Teeth => {
            let mut out = vec![0.0f32; n];
            for i in 0..n {
                let p = base_prob[i];
                if p <= 1e-3 {
                    continue;
                }
                let [r, g, b] = rgb[i];
                let y = 0.299 * r + 0.587 * g + 0.114 * b;
                let max_c = r.max(g).max(b);
                let min_c = r.min(g).min(b);
                let chroma = max_c - min_c;
                let luma_ok = smoothstep(0.32, 0.58, y);
                let not_lip_or_tongue = 1.0 - smoothstep(0.10, 0.24, r - g);
                let not_oversat = 1.0 - smoothstep(0.32, 0.54, chroma);
                out[i] = (p * luma_ok * not_lip_or_tongue * not_oversat).clamp(0.0, 1.0);
            }
            out
        }
        PeopleMaskPart::FacialHair => {
            let mut min_y = h;
            let mut max_y = 0usize;
            for y in 0..h {
                for x in 0..w {
                    if base_prob[y * w + x] > 0.30 {
                        min_y = min_y.min(y);
                        max_y = max_y.max(y);
                    }
                }
            }
            if max_y <= min_y {
                return vec![0.0; n];
            }
            let span_y = (max_y - min_y) as f32;
            let lower_start = min_y as f32 + span_y * 0.54;
            let lower_full = min_y as f32 + span_y * 0.68;
            let luma: Vec<f32> = rgb
                .iter()
                .map(|c| 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2])
                .collect();
            let blur = box_blur(&luma, w, h, (w.min(h) / 48).clamp(1, 3));
            let mut out = vec![0.0f32; n];
            for y in 0..h {
                let lower_w = smoothstep(lower_start, lower_full, y as f32);
                if lower_w <= 1e-3 {
                    continue;
                }
                for x in 0..w {
                    let i = y * w + x;
                    let p = base_prob[i];
                    if p <= 1e-3 {
                        continue;
                    }
                    let [r, g, b] = rgb[i];
                    let skin_p = skin_likelihood([r, g, b]);
                    let dark_beard = smoothstep(0.54, 0.18, luma[i]);
                    let tex = ((luma[i] - blur[i]).abs() * 8.0).clamp(0.0, 1.0);
                    let not_lip = 1.0 - smoothstep(0.14, 0.28, r - g);
                    let beard_cue =
                        (0.50 * dark_beard + 0.30 * (1.0 - skin_p) + 0.20 * tex).clamp(0.0, 1.0);
                    out[i] =
                        (p * lower_w * not_lip * smoothstep(0.32, 0.65, beard_cue)).clamp(0.0, 1.0);
                }
            }
            out
        }
        _ => base_prob[..n].to_vec(),
    }
}

/// Generates a soft portrait/people semantic mask for a specific [`PeopleMaskPart`]
/// (`FaceSkin`, `BodySkin`, `Eyebrows`, `Eyes`, `EyeSclera`, `IrisPupil`, `Lips`,
/// `Teeth`, `Hair`, or `Clothes`).
pub fn generate_people_part_mask(
    rgba16_srgb: &[u16],
    width: u32,
    height: u32,
    part: PeopleMaskPart,
    mask_dim: u32,
    models: &ModelManager,
) -> GeneratedMask {
    let mut batch =
        generate_people_parts_batch(rgba16_srgb, width, height, &[part], mask_dim, models);
    batch
        .pop()
        .map(|(_, mask)| mask)
        .unwrap_or_else(|| GeneratedMask {
            target: AiMaskTarget::Subject,
            width: 1,
            height: 1,
            alpha_r8: vec![0],
            engine_label: format!("Offline People {} (Empty Input)", part.label()),
            elapsed_ms: 0.0,
        })
}

/// Generates multiple portrait/people anatomical masks in a **single shared inference pass**.
pub fn generate_people_parts_batch(
    rgba16_srgb: &[u16],
    width: u32,
    height: u32,
    parts: &[PeopleMaskPart],
    mask_dim: u32,
    models: &ModelManager,
) -> Vec<(PeopleMaskPart, GeneratedMask)> {
    generate_people_parts_batch_for_person(
        rgba16_srgb,
        width,
        height,
        parts,
        None,
        mask_dim,
        models,
    )
}

/// Generates multiple portrait/people anatomical masks in a **single shared inference pass**,
/// optionally scoped to a specific detected person's `person_box_uv` (per-person mode).
pub fn generate_people_parts_batch_for_person(
    rgba16_srgb: &[u16],
    width: u32,
    height: u32,
    parts: &[PeopleMaskPart],
    person_box_uv: Option<[f32; 4]>,
    mask_dim: u32,
    models: &ModelManager,
) -> Vec<(PeopleMaskPart, GeneratedMask)> {
    let start = Instant::now();
    let mut unique_parts = Vec::with_capacity(parts.len());
    for &part in parts {
        if !unique_parts.contains(&part) {
            unique_parts.push(part);
        }
    }
    if unique_parts.is_empty() {
        return Vec::new();
    }

    let expected_len = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    if width == 0 || height == 0 || rgba16_srgb.len() < expected_len {
        let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
        return unique_parts
            .into_iter()
            .map(|part| {
                (
                    part,
                    GeneratedMask {
                        target: AiMaskTarget::Subject,
                        width: 1,
                        height: 1,
                        alpha_r8: vec![0],
                        engine_label: format!("Offline People {} (Empty Input)", part.label()),
                        elapsed_ms,
                    },
                )
            })
            .collect();
    }

    let (mask_w, mask_h) = compute_target_dims(width, height, mask_dim);
    let mut resolved: HashMap<PeopleMaskPart, GeneratedMask> = HashMap::new();

    #[cfg(feature = "onnx")]
    {
        let face_model = models.resolve_installed(AiModelKind::PeopleSegment);
        let human_model = models.resolve_installed(AiModelKind::HumanParsing);

        let mut face_parts: Vec<PeopleMaskPart> = Vec::new();
        let mut human_parts: Vec<PeopleMaskPart> = Vec::new();

        for &part in &unique_parts {
            match part {
                PeopleMaskPart::Clothes => {
                    if human_model.is_some() {
                        human_parts.push(part);
                    } else if face_model.is_some() {
                        face_parts.push(part);
                    }
                }
                PeopleMaskPart::BodySkin | PeopleMaskPart::EntirePerson => {
                    if human_model.is_some() {
                        human_parts.push(part);
                    }
                    if face_model.is_some() {
                        face_parts.push(part);
                    }
                }
                _ => {
                    if face_model.is_some() {
                        face_parts.push(part);
                    } else if human_model.is_some() {
                        human_parts.push(part);
                    }
                }
            }
        }

        let mut face_maps: HashMap<PeopleMaskPart, (Vec<f32>, String)> = HashMap::new();
        if !face_parts.is_empty()
            && let Some((spec, model_path)) = &face_model
        {
            match crate::onnx_engine::infer_people_parts_batch_prob_maps(
                rgba16_srgb,
                width,
                height,
                &face_parts,
                person_box_uv,
                mask_w,
                mask_h,
                spec,
                model_path,
                models,
            ) {
                Ok(maps) => face_maps = maps,
                Err(err) => {
                    tracing::warn!(
                        "ONNX batch PeopleSegment failed using {} ({err}); trying fallback",
                        model_path.display()
                    );
                    if human_model.is_some() {
                        for p in &face_parts {
                            if !human_parts.contains(p) {
                                human_parts.push(*p);
                            }
                        }
                    }
                }
            }
        }

        let mut human_maps: HashMap<PeopleMaskPart, (Vec<f32>, String)> = HashMap::new();
        if !human_parts.is_empty()
            && let Some((spec, model_path)) = &human_model
        {
            match crate::onnx_engine::infer_people_parts_batch_prob_maps(
                rgba16_srgb,
                width,
                height,
                &human_parts,
                person_box_uv,
                mask_w,
                mask_h,
                spec,
                model_path,
                models,
            ) {
                Ok(maps) => human_maps = maps,
                Err(err) => {
                    tracing::warn!(
                        "ONNX batch HumanParsing failed using {} ({err})",
                        model_path.display()
                    );
                }
            }
        }

        if !face_maps.is_empty() || !human_maps.is_empty() {
            let rgb_guide =
                extract_rgb_preview(rgba16_srgb, width as usize, height as usize, mask_w, mask_h);
            let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;

            for &part in &unique_parts {
                let prob_and_label: Option<(Vec<f32>, String)> = match part {
                    PeopleMaskPart::BodySkin | PeopleMaskPart::EntirePerson => {
                        match (human_maps.remove(&part), face_maps.remove(&part)) {
                            (Some((mut body_prob, body_label)), Some((head_prob, _))) => {
                                for (b, &h_val) in body_prob.iter_mut().zip(head_prob.iter()) {
                                    *b = b.max(h_val);
                                }
                                let tag = if part == PeopleMaskPart::EntirePerson {
                                    "Head"
                                } else {
                                    "Neck"
                                };
                                Some((body_prob, format!("{body_label} + {tag}")))
                            }
                            (Some(res), None) | (None, Some(res)) => Some(res),
                            (None, None) => None,
                        }
                    }
                    PeopleMaskPart::Clothes => {
                        human_maps.remove(&part).or_else(|| face_maps.remove(&part))
                    }
                    _ => face_maps.remove(&part).or_else(|| human_maps.remove(&part)),
                };

                if let Some((raw_prob, engine_label)) = prob_and_label {
                    let sub_prob =
                        refine_people_subpart_prob(&rgb_guide, &raw_prob, mask_w, mask_h, part);
                    let radius = match part {
                        PeopleMaskPart::Eyes
                        | PeopleMaskPart::EyeSclera
                        | PeopleMaskPart::IrisPupil
                        | PeopleMaskPart::Eyebrows
                        | PeopleMaskPart::Lips
                        | PeopleMaskPart::Teeth => (mask_w.min(mask_h) / 96).clamp(2, 5),
                        _ => (mask_w.min(mask_h) / 64).clamp(3, 10),
                    };
                    let refined =
                        guided_filter_rgb(&rgb_guide, &sub_prob, mask_w, mask_h, radius, 0.0015);
                    resolved.insert(
                        part,
                        GeneratedMask {
                            target: AiMaskTarget::Subject,
                            width: mask_w as u32,
                            height: mask_h as u32,
                            alpha_r8: quantize_u8(&refined),
                            engine_label,
                            elapsed_ms,
                        },
                    );
                }
            }
        }
    }

    #[cfg(not(feature = "onnx"))]
    let _ = (AiModelKind::PeopleSegment, models);

    let missing_parts: Vec<PeopleMaskPart> = unique_parts
        .iter()
        .copied()
        .filter(|p| !resolved.contains_key(p))
        .collect();

    if !missing_parts.is_empty() {
        let (rgb, luma) = downsample_rgba16_rgb_luma(
            rgba16_srgb,
            width as usize,
            height as usize,
            mask_w,
            mask_h,
        );
        let ctx = OfflinePortraitContext::new(&rgb, &luma, mask_w, mask_h, person_box_uv);
        let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;

        for part in missing_parts {
            let prob = ctx.compute_part(part);
            let alpha_r8 = quantize_u8(&prob);
            let engine_label = format!("Offline YCbCr/OKLab People {} Engine", part.label());
            debug!(
                "Generated People {:?} mask ({}x{}) in {:.2} ms via {}",
                part, mask_w, mask_h, elapsed_ms, engine_label
            );
            resolved.insert(
                part,
                GeneratedMask {
                    target: AiMaskTarget::Subject,
                    width: mask_w as u32,
                    height: mask_h as u32,
                    alpha_r8,
                    engine_label,
                    elapsed_ms,
                },
            );
        }
    }

    unique_parts
        .into_iter()
        .filter_map(|p| resolved.remove(&p).map(|m| (p, m)))
        .collect()
}
