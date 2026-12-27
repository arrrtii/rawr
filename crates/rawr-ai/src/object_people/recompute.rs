use super::object_select::{
    ObjectPromptInput, generate_object_box_mask, generate_object_prompt_mask,
};
use super::people_parts::{generate_people_parts_batch, generate_people_parts_batch_for_person};
use super::portrait::{DetectedPerson, detect_portrait_people, generate_under_eyes_mask};
use crate::masks::{AiMaskTarget, GeneratedMask, generate_semantic_mask_with_models};
use crate::models::ModelManager;
use rawr_core::{AiMaskSource, PeopleMaskPart};
use std::collections::HashMap;

/// Returns the fraction of pixels in `alpha_r8` whose coverage is at least `threshold`.
pub fn mask_coverage_fraction(alpha_r8: &[u8], threshold: u8) -> f32 {
    if alpha_r8.is_empty() {
        return 0.0;
    }
    let count = alpha_r8.iter().filter(|&&v| v >= threshold).count();
    count as f32 / alpha_r8.len() as f32
}

/// Combines one or more [`GeneratedMask`]s pixel-wise using maximum (union) blending into
/// a single seamless raster alpha mask.
pub fn union_generated_masks(masks: &[&GeneratedMask], label: &str) -> GeneratedMask {
    let Some(first) = masks.first() else {
        return GeneratedMask {
            target: AiMaskTarget::Subject,
            width: 1,
            height: 1,
            alpha_r8: vec![0],
            engine_label: format!("{label} (Empty)"),
            elapsed_ms: 0.0,
        };
    };
    if masks.len() == 1 {
        return (*first).clone();
    }

    let w = first.width.max(1);
    let h = first.height.max(1);
    let mut alpha_r8 = first.alpha_r8.clone();
    let total = (w as usize) * (h as usize);
    if alpha_r8.len() < total {
        alpha_r8.resize(total, 0);
    }

    let mut total_ms = first.elapsed_ms;
    for m in &masks[1..] {
        total_ms += m.elapsed_ms;
        if m.width == w && m.height == h && m.alpha_r8.len() >= total {
            for (dst, &src) in alpha_r8.iter_mut().zip(m.alpha_r8.iter()) {
                if src > *dst {
                    *dst = src;
                }
            }
        } else if m.width > 0 && m.height > 0 && !m.alpha_r8.is_empty() {
            let sw = m.width as usize;
            let sh = m.height as usize;
            for y in 0..h as usize {
                let sy = ((y * sh) / h as usize).min(sh - 1);
                for x in 0..w as usize {
                    let sx = ((x * sw) / w as usize).min(sw - 1);
                    let src = m.alpha_r8[sy * sw + sx];
                    let dst = &mut alpha_r8[y * w as usize + x];
                    if src > *dst {
                        *dst = src;
                    }
                }
            }
        }
    }

    GeneratedMask {
        target: AiMaskTarget::Subject,
        width: w,
        height: h,
        alpha_r8,
        engine_label: format!("{} ({label})", first.engine_label),
        elapsed_ms: total_ms,
    }
}

/// Recomputes every stale semantic AI mask (`mask.ai_stale && mask.has_ai_source()`)
/// inside `recipe` in-place using a single batched portrait pass when applicable.
/// Returns the number of masks updated.
pub fn recompute_stale_ai_masks_for_recipe(
    rgba16_srgb: &[u16],
    width: u32,
    height: u32,
    recipe: &mut rawr_core::EditRecipe,
    mask_dim: u32,
    models: &ModelManager,
) -> usize {
    let stale_indices: Vec<usize> = recipe
        .masks
        .iter()
        .enumerate()
        .filter_map(|(i, m)| (m.ai_stale && m.has_ai_source()).then_some(i))
        .collect();
    if stale_indices.is_empty() {
        return 0;
    }

    let needs_people = stale_indices.iter().any(|&i| {
        recipe.masks[i].sub_masks.iter().any(|sm| {
            matches!(
                sm.ai_source(),
                Some(AiMaskSource::People {
                    person_index: Some(_),
                    ..
                }) | Some(AiMaskSource::UnderEyes {
                    person_index: Some(_)
                })
            )
        })
    });
    let detected_people = if needs_people {
        detect_portrait_people(rgba16_srgb, width, height, models)
    } else {
        Vec::new()
    };

    // Pre-batch all global All-People parts in ONE pass.
    let mut global_parts = Vec::new();
    for &i in &stale_indices {
        for sm in &recipe.masks[i].sub_masks {
            match sm.ai_source() {
                Some(AiMaskSource::People {
                    parts,
                    person_index: None,
                }) => {
                    for &p in parts {
                        if !global_parts.contains(&p) {
                            global_parts.push(p);
                        }
                    }
                }
                Some(AiMaskSource::UnderEyes { person_index: None }) => {
                    for p in [PeopleMaskPart::Eyes, PeopleMaskPart::FaceSkin] {
                        if !global_parts.contains(&p) {
                            global_parts.push(p);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let global_map: HashMap<PeopleMaskPart, GeneratedMask> = if global_parts.is_empty() {
        HashMap::new()
    } else {
        generate_people_parts_batch(rgba16_srgb, width, height, &global_parts, mask_dim, models)
            .into_iter()
            .collect()
    };

    let mut updated = 0usize;
    for m_idx in stale_indices {
        let mask = &mut recipe.masks[m_idx];
        let mut changed = false;
        for sm in &mut mask.sub_masks {
            let Some(src) = sm.ai_source().cloned() else {
                continue;
            };
            let generated = match &src {
                AiMaskSource::People {
                    parts,
                    person_index: None,
                } => {
                    let refs: Vec<&GeneratedMask> =
                        parts.iter().filter_map(|p| global_map.get(p)).collect();
                    if !refs.is_empty() {
                        union_generated_masks(&refs, "People")
                    } else {
                        recompute_ai_mask_from_source(
                            rgba16_srgb,
                            width,
                            height,
                            &src,
                            &detected_people,
                            mask_dim,
                            models,
                        )
                    }
                }
                AiMaskSource::UnderEyes { person_index: None } => match (
                    global_map.get(&PeopleMaskPart::Eyes),
                    global_map.get(&PeopleMaskPart::FaceSkin),
                ) {
                    (Some(eyes), Some(face)) => {
                        generate_under_eyes_mask(rgba16_srgb, width, height, eyes, face)
                    }
                    _ => recompute_ai_mask_from_source(
                        rgba16_srgb,
                        width,
                        height,
                        &src,
                        &detected_people,
                        mask_dim,
                        models,
                    ),
                },
                _ => recompute_ai_mask_from_source(
                    rgba16_srgb,
                    width,
                    height,
                    &src,
                    &detected_people,
                    mask_dim,
                    models,
                ),
            };
            if let rawr_core::SubMask::Raster {
                width: rw,
                height: rh,
                alpha_r8,
                ..
            } = sm
            {
                *rw = generated.width;
                *rh = generated.height;
                *alpha_r8 = generated.alpha_r8;
                changed = true;
            }
        }
        if changed {
            mask.ai_stale = false;
            updated += 1;
        }
    }
    updated
}

/// Recomputes a fresh [`GeneratedMask`] from any persisted semantic [`AiMaskSource`].
pub fn recompute_ai_mask_from_source(
    rgba16_srgb: &[u16],
    width: u32,
    height: u32,
    source: &AiMaskSource,
    detected_people: &[DetectedPerson],
    mask_dim: u32,
    models: &ModelManager,
) -> GeneratedMask {
    match source {
        AiMaskSource::Target { target_id } => {
            let target = AiMaskTarget::from_target_id(target_id).unwrap_or(AiMaskTarget::Subject);
            generate_semantic_mask_with_models(rgba16_srgb, width, height, target, mask_dim, models)
        }
        AiMaskSource::ObjectBox { box_uv } => {
            generate_object_box_mask(rgba16_srgb, width, height, *box_uv, mask_dim, models)
        }
        AiMaskSource::ObjectPrompt {
            box_uv,
            points,
            brush_strokes,
        } => {
            let prompt = ObjectPromptInput {
                box_uv: *box_uv,
                points: points.clone(),
                brush_strokes: brush_strokes.clone(),
            };
            generate_object_prompt_mask(rgba16_srgb, width, height, &prompt, mask_dim, models)
        }
        AiMaskSource::People {
            parts,
            person_index,
        } => {
            let person_box = person_index
                .and_then(|idx| detected_people.get(idx))
                .map(|p| p.face_box_uv);
            let generated = generate_people_parts_batch_for_person(
                rgba16_srgb,
                width,
                height,
                parts,
                person_box,
                mask_dim,
                models,
            );
            let refs: Vec<&GeneratedMask> = generated.iter().map(|(_, m)| m).collect();
            union_generated_masks(&refs, "People")
        }
        AiMaskSource::UnderEyes { person_index } => {
            let person_box = person_index
                .and_then(|idx| detected_people.get(idx))
                .map(|p| p.face_box_uv);
            let batch = generate_people_parts_batch_for_person(
                rgba16_srgb,
                width,
                height,
                &[PeopleMaskPart::Eyes, PeopleMaskPart::FaceSkin],
                person_box,
                mask_dim,
                models,
            );
            let map: HashMap<PeopleMaskPart, GeneratedMask> = batch.into_iter().collect();
            match (
                map.get(&PeopleMaskPart::Eyes),
                map.get(&PeopleMaskPart::FaceSkin),
            ) {
                (Some(eyes), Some(face)) => {
                    generate_under_eyes_mask(rgba16_srgb, width, height, eyes, face)
                }
                _ => GeneratedMask {
                    target: AiMaskTarget::Subject,
                    width: 1,
                    height: 1,
                    alpha_r8: vec![0],
                    engine_label: "Under-Eyes Engine (Empty)".to_owned(),
                    elapsed_ms: 0.0,
                },
            }
        }
    }
}
