//! Keep identities local to one review. Never copy a raster or guess by position.
mod tracking;
pub(super) use tracking::{Matches, Reference};

use super::{Image, check_capacity};
use crate::i18n::tr;
use rawr_ai::{DetectedPerson, ModelManager};
use rawr_core::{AiMaskSource, EditRecipe, LocalMask, SubMask};
use std::collections::BTreeMap;

pub(super) struct Portraits {
    pub faces: Vec<DetectedPerson>,
    descriptors: Vec<Option<Vec<f32>>>,
}

impl Portraits {
    pub fn scan(frame: &Image, models: &ModelManager) -> Self {
        let faces = frame.faces(models);
        let rgb = frame.rgb();
        let descriptors = faces
            .iter()
            .map(|person| {
                rawr_ai::object_people::portrait_descriptor(&rgb, frame.w, frame.h, person, models)
                    .unwrap_or_else(|e| {
                        tracing::warn!(%e,"Face matching unavailable for this portrait");
                        None
                    })
            })
            .collect();
        Self { faces, descriptors }
    }

    pub fn suggest(&self, other: &Self) -> Vec<Option<usize>> {
        let scores: Vec<Vec<f32>> = self
            .descriptors
            .iter()
            .map(|a| {
                other
                    .descriptors
                    .iter()
                    .map(|b| match (a, b) {
                        (Some(a), Some(b)) if a.len() == b.len() && !a.is_empty() => {
                            let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
                            a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>()
                                / (norm(a) * norm(b)).max(1e-8)
                        }
                        _ => -1.,
                    })
                    .collect()
            })
            .collect();
        reciprocal(&scores)
    }
}

fn reciprocal(scores: &[Vec<f32>]) -> Vec<Option<usize>> {
    fn winner(xs: impl Iterator<Item = f32>) -> Option<usize> {
        let mut best = (-1., 0);
        let mut runner = -1.;
        for (i, x) in xs.enumerate() {
            if x > best.0 {
                runner = best.0;
                best = (x, i);
            } else if x > runner {
                runner = x;
            }
        }
        (best.0 >= 0.55 && best.0 - runner >= 0.10).then_some(best.1)
    }
    scores
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let j = winner(row.iter().copied())?;
            (winner(scores.iter().map(|r| r[j])) == Some(i)).then_some(j)
        })
        .collect()
}

pub(super) fn painted(mask: &LocalMask) -> bool {
    mask.sub_masks.iter().any(|part| {
        matches!(part, SubMask::Brush { dabs, .. } if !dabs.is_empty())
            || part.subject_edges().is_some_and(|edges| {
                !edges.settings.strokes.is_empty() || !edges.settings.background_samples.is_empty()
            })
    })
}

// Require the entire dependency chain to refer to one face. A free-standing
// brush or painted subject has no person index, so require a single portrait.
pub(super) fn templates(recipe: &EditRecipe, count: usize, track: bool) -> Vec<Vec<LocalMask>> {
    let mut groups = vec![Vec::new(); count];
    let mut owners = BTreeMap::new();
    for mask in &recipe.masks {
        if mask.ai_stale || rawr_core::mask_index(&recipe.masks, &mask.id).is_none() {
            continue;
        }
        let mut owner = None;
        let with_paint = track && painted(mask);
        let ok = mask.sub_masks.iter().all(|part| {
            let index = match part {
                SubMask::Brush { .. } if with_paint => return true,
                _ if with_paint && part.supports_subject_edges() => (count == 1).then_some(0),
                SubMask::Linked { mask_id, .. } => owners.get(mask_id).copied(),
                _ => match part.ai_source() {
                    Some(
                        AiMaskSource::People { person_index, .. }
                        | AiMaskSource::UnderEyes { person_index },
                    ) => person_index.or_else(|| (count == 1).then_some(0)),
                    _ => None,
                },
            };
            let Some(i) = index else { return false };
            i < count && *owner.get_or_insert(i) == i
        });
        if ok && let Some(i) = owner.or_else(|| (with_paint && count == 1).then_some(0)) {
            owners.insert(mask.id.clone(), i);
            let mut template = mask.clone();
            for component in &mut template.sub_masks {
                if let SubMask::Raster {
                    alpha_r8,
                    depth_selection,
                    subject_edges,
                    source,
                    ..
                } = component
                {
                    *alpha_r8 = Vec::new();
                    *depth_selection = None;
                    if !matches!(source, Some(AiMaskSource::Target { .. })) {
                        *subject_edges = None;
                    }
                }
            }
            groups[i].push(template);
        }
    }
    groups
}

pub(super) fn rebuild(
    recipe: &mut EditRecipe,
    groups: &[Vec<LocalMask>],
    mapping: &[Option<usize>],
    expected: &[[f32; 4]],
    image: &Image,
    models: &ModelManager,
    tracking: &Matches,
) -> Result<Vec<(usize, usize)>, String> {
    let current = image.faces(models);
    if current.len() != expected.len()
        || current.iter().zip(expected).any(|(a, b)| {
            a.face_box_uv
                .iter()
                .zip(b)
                .any(|(x, y)| (x - y).abs() > 0.01)
        })
    {
        return Err(tr("Detected faces changed. Review matches again.").into());
    }
    let mut additions = Vec::new();
    let mut mattes = Vec::new();
    let mut used = std::collections::HashSet::new();
    for (from, (group, dest)) in groups.iter().zip(mapping).enumerate() {
        let Some(index) = *dest else { continue };
        if index >= current.len() || !used.insert(index) {
            return Err(tr("Invalid or duplicate face assignment.").into());
        }
        let mut projected = group.clone();
        if projected.iter().any(painted) {
            tracking
                .motion(from, index)
                .and_then(|motion| motion.project(&mut projected))
                .ok_or_else(|| {
                    tr("Brush tracking could not be verified. Skipped this photo.").to_owned()
                })?;
        }
        let mut links = BTreeMap::new();
        for mut m in projected {
            let id = LocalMask::fresh_id();
            links.insert(m.id, id.clone());
            m.id = id;
            m.ai_stale = true;
            m.auto_group = None;
            for (sub, part) in m.sub_masks.iter_mut().enumerate() {
                match part {
                    SubMask::Brush { .. } if tracking.motion(from, index).is_some() => {}
                    _ if part.supports_subject_edges()
                        && current.len() == 1
                        && tracking.motion(from, index).is_some() =>
                    {
                        if let SubMask::Raster {
                            subject_edges: Some(edges),
                            ..
                        } = part
                            && (edges.matte.take().is_some()
                                || !edges.settings.background_samples.is_empty())
                        {
                            mattes.push((recipe.masks.len() + additions.len(), sub));
                        }
                    }
                    SubMask::Linked { mask_id, .. } => {
                        *mask_id = links
                            .get(mask_id)
                            .ok_or_else(|| tr("Missing linked portrait layer.").to_owned())?
                            .clone();
                    }
                    SubMask::Raster {
                        source:
                            Some(
                                AiMaskSource::People { person_index, .. }
                                | AiMaskSource::UnderEyes { person_index },
                            ),
                        label,
                        ..
                    } => {
                        *person_index = Some(index);
                        *label = tr_format!("Person {0}", index + 1);
                    }
                    _ => return Err(tr("This mask cannot follow a person.").into()),
                }
            }
            m.ai_stale = m.has_ai_source();
            additions.push(m);
        }
    }
    check_capacity(recipe, &additions)?;
    let mut temp = EditRecipe {
        masks: additions,
        ..Default::default()
    };
    rawr_ai::recompute_stale_ai_masks_for_recipe(
        &image.pixels,
        image.w,
        image.h,
        &mut temp,
        super::AI_MASK_DIM,
        models,
    );
    if temp.masks.is_empty()
        || temp.masks.iter().any(|m| {
            m.ai_stale
                || m.sub_masks.iter().any(
                    |p| matches!(p,SubMask::Raster{alpha_r8,..} if !alpha_r8.iter().any(|&a|a>16)),
                )
        })
    {
        return Err(tr("Could not isolate every selected part. Skipped this photo.").into());
    }
    recipe.masks.extend(temp.masks);
    Ok(mattes)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reversed_order_ambiguous_faces_and_missing_models() {
        assert_eq!(
            reciprocal(&[vec![0.1, 0.82], vec![0.8, 0.3]]),
            [Some(1), Some(0)]
        );
        assert_eq!(reciprocal(&[vec![0.81, 0.8], vec![-1., -1.]]), [None, None]);
        assert_eq!(reciprocal(&[vec![0.81], vec![0.8]]), [None, None]);
        assert_eq!(reciprocal(&[vec![], vec![]]), [None, None]);
    }
}
