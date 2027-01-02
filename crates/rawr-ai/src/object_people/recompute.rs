use super::object_select::{
    ObjectPromptInput, generate_object_box_mask, generate_object_prompt_mask,
};
use super::people_parts::generate_people_parts_batch_for_person;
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

    let sources: Vec<_> = stale_indices
        .iter()
        .flat_map(|&i| {
            recipe.masks[i]
                .sub_masks
                .iter()
                .filter_map(|s| s.ai_source())
        })
        .collect();
    let mut generated =
        recompute_ai_masks_from_sources(rgba16_srgb, width, height, &sources, mask_dim, models)
            .into_iter();
    let mut updated = 0usize;
    for m_idx in stale_indices {
        let mask = &mut recipe.masks[m_idx];
        let mut changed = false;
        for sm in &mut mask.sub_masks {
            if sm.ai_source().is_none() {
                continue;
            }
            let Some(generated) = generated.next() else {
                break;
            };
            if let rawr_core::SubMask::Raster {
                width: rw,
                height: rh,
                alpha_r8,
                subject_edges,
                ..
            } = sm
            {
                *rw = generated.width;
                *rh = generated.height;
                *alpha_r8 = generated.alpha_r8;
                if let Some(edges) = subject_edges {
                    edges.matte = None;
                }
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

/// Rebuild sources in order. Collect all requested parts for each person first so
/// a preset with many layers runs each portrait parser only once per person.
pub fn recompute_ai_masks_from_sources(
    rgba16_srgb: &[u16],
    width: u32,
    height: u32,
    sources: &[&AiMaskSource],
    mask_dim: u32,
    models: &ModelManager,
) -> Vec<GeneratedMask> {
    let mut groups = std::collections::BTreeMap::<Option<usize>, Vec<PeopleMaskPart>>::new();
    for &source in sources {
        match source {
            AiMaskSource::People {
                parts,
                person_index,
            } => {
                groups.entry(*person_index).or_default().extend(parts);
            }
            AiMaskSource::UnderEyes { person_index } => {
                groups
                    .entry(*person_index)
                    .or_default()
                    .extend([PeopleMaskPart::Eyes, PeopleMaskPart::FaceSkin]);
            }
            _ => {}
        }
    }
    let people = if groups.keys().any(Option::is_some) {
        detect_portrait_people(rgba16_srgb, width, height, models)
    } else {
        Vec::new()
    };
    let mut cache = HashMap::new();
    sources
        .iter()
        .map(|&source| {
            let person = match source {
                AiMaskSource::People { person_index, .. }
                | AiMaskSource::UnderEyes { person_index } => *person_index,
                _ => {
                    return recompute_ai_mask_from_source(
                        rgba16_srgb,
                        width,
                        height,
                        source,
                        &people,
                        mask_dim,
                        models,
                    );
                }
            };
            if let Some(parts) = groups.remove(&person) {
                let face = person.and_then(|i| people.get(i)).map(|p| p.face_box_uv);
                if person.is_none() || face.is_some() {
                    for (part, mask) in generate_people_parts_batch_for_person(
                        rgba16_srgb,
                        width,
                        height,
                        &parts,
                        face,
                        mask_dim,
                        models,
                    ) {
                        cache.insert((person, part), mask);
                    }
                }
            }
            let get = |&part: &PeopleMaskPart| cache.get(&(person, part));
            match source {
                AiMaskSource::People { parts, .. } => {
                    let masks: Vec<_> = parts.iter().filter_map(get).collect();
                    if !masks.is_empty() {
                        return union_generated_masks(&masks, "People");
                    }
                }
                AiMaskSource::UnderEyes { .. } => {
                    if let (Some(eyes), Some(skin)) =
                        (get(&PeopleMaskPart::Eyes), get(&PeopleMaskPart::FaceSkin))
                    {
                        return generate_under_eyes_mask(rgba16_srgb, width, height, eyes, skin);
                    }
                }
                _ => {}
            }
            recompute_ai_mask_from_source(
                rgba16_srgb,
                width,
                height,
                source,
                &people,
                mask_dim,
                models,
            )
        })
        .collect()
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
    // A vanished person must never broaden a targeted adjustment to everyone.
    if let AiMaskSource::People {
        person_index: Some(i),
        ..
    }
    | AiMaskSource::UnderEyes {
        person_index: Some(i),
    } = source
        && detected_people.get(*i).is_none()
    {
        let (w, h) = crate::masks::compute_target_dims(width, height, mask_dim);
        return GeneratedMask {
            target: AiMaskTarget::Subject,
            width: w as u32,
            height: h as u32,
            alpha_r8: vec![0; w * h],
            engine_label: "People (Missing Person)".into(),
            elapsed_ms: 0.0,
        };
    }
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
