//! Semantic mask inference (Subject, Background, Sky, ADE20K Landscape classes, and Depth).

use super::preprocess::{resize_f32_map_bilinear, resize_rgba16_to_nchw_f32};
use super::tensors::{extract_single_channel_map, normalize_percentile_2_98, resolve_input_hw};
use super::{
    create_input_tensor_for_session, extract_tensor_as_f32, get_or_load_session,
    normalize_probability_map,
};
use crate::masks::{
    AiMaskTarget, GeneratedMask, compute_target_dims, extract_rgb_preview, guided_filter_rgb,
    quantize_u8,
};
use crate::models::{AiError, ModelSpec};
use rayon::prelude::*;
use std::path::Path;
use std::time::Instant;
use tracing::debug;

fn scene_logits(
    session: &mut ort::session::Session,
    spec: &ModelSpec,
    rgba16_srgb: &[u16],
    src_width: u32,
    src_height: u32,
) -> Result<(Vec<i64>, Vec<f32>), AiError> {
    let (mean, std) = spec.normalization.mean_std();
    let (in_w, in_h) = resolve_input_hw(
        session,
        spec.input_width as usize,
        spec.input_height as usize,
    );
    let input_data = resize_rgba16_to_nchw_f32(
        rgba16_srgb,
        src_width as usize,
        src_height as usize,
        in_w,
        in_h,
        mean,
        std,
    );

    let input_tensor = create_input_tensor_for_session(session, [1, 3, in_h, in_w], input_data)?;
    let outputs = session
        .run(ort::inputs![input_tensor])
        .map_err(|e| AiError::Inference(format!("{} run failed: {e}", spec.name)))?;

    if outputs.len() == 0 {
        return Err(AiError::Inference("Model returned zero outputs".to_owned()));
    }
    let (shape, data) = extract_tensor_as_f32(&outputs[0])?;
    drop(outputs);
    Ok((shape, data))
}

/// Confirm an empty portrait scan with an independent, whole-scene detector.
/// This preserves back-facing or obscured people while rejecting non-portrait objects.
pub(crate) fn scene_contains_person(
    rgba16_srgb: &[u16],
    width: u32,
    height: u32,
    spec: &ModelSpec,
    path: &Path,
) -> Result<bool, AiError> {
    let cached = get_or_load_session(path)?;
    let mut guard = cached
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let (shape, data) = scene_logits(&mut guard.session, spec, rgba16_srgb, width, height)?;
    drop(guard);
    let (_, _, person) = extract_ade20k_classes_probability_map(&shape, &data, &[12], false)?;
    // Ignore isolated uncertain responses. Keep small, high-confidence people.
    Ok(person.iter().any(|&p| p > 0.90)
        || person.iter().filter(|&&p| p > 0.60).count() >= (person.len() / 1000).max(4))
}

/// Runs real ONNX semantic mask inference (`Subject`, `Background`, `Sky`, or `Depth`)
/// using the resolved [`ModelSpec`] and weight file at `model_path`.
pub fn infer_semantic_mask(
    rgba16_srgb: &[u16],
    src_width: u32,
    src_height: u32,
    target: AiMaskTarget,
    mask_size: u32,
    spec: &ModelSpec,
    model_path: &Path,
) -> Result<GeneratedMask, AiError> {
    let start = Instant::now();
    let expected_len = (src_width as usize)
        .saturating_mul(src_height as usize)
        .saturating_mul(4);
    if src_width == 0 || src_height == 0 || rgba16_srgb.len() < expected_len {
        return Err(AiError::Inference(
            "Invalid or empty input RGBA16 image buffer".to_owned(),
        ));
    }

    let (mask_w, mask_h) = compute_target_dims(src_width, src_height, mask_size);
    let cached = get_or_load_session(model_path)?;
    let mut guard = cached
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let provider = guard.provider.label();
    let (mean, std) = spec.normalization.mean_std();

    let (alpha_r8, engine_label) = match target {
        AiMaskTarget::Subject | AiMaskTarget::Background => {
            let (in_w, in_h) = resolve_input_hw(
                &guard.session,
                spec.input_width as usize,
                spec.input_height as usize,
            );
            let input_data = resize_rgba16_to_nchw_f32(
                rgba16_srgb,
                src_width as usize,
                src_height as usize,
                in_w,
                in_h,
                mean,
                std,
            );

            let input_tensor =
                create_input_tensor_for_session(&guard.session, [1, 3, in_h, in_w], input_data)?;
            let outputs = guard
                .session
                .run(ort::inputs![input_tensor])
                .map_err(|e| AiError::Inference(format!("{} run failed: {e}", spec.name)))?;

            if outputs.len() == 0 {
                return Err(AiError::Inference("Model returned zero outputs".to_owned()));
            }
            let (shape, data) = extract_tensor_as_f32(&outputs[0])?;
            drop(outputs);
            drop(guard);

            let (out_w, out_h, raw_map) = extract_single_channel_map(&shape, &data)?;
            let normalized = normalize_probability_map(raw_map);
            let resized = resize_f32_map_bilinear(&normalized, out_w, out_h, mask_w, mask_h);
            let mut alpha = quantize_u8(&resized);
            if target == AiMaskTarget::Background {
                for a in &mut alpha {
                    *a = 255u8.saturating_sub(*a);
                }
            }
            let label = if target == AiMaskTarget::Background {
                format!("ONNX {} Background • {provider}", spec.name)
            } else {
                format!("ONNX {} • {provider}", spec.name)
            };
            (alpha, label)
        }
        AiMaskTarget::Sky
        | AiMaskTarget::LandscapeMountains
        | AiMaskTarget::LandscapeWater
        | AiMaskTarget::LandscapeVegetation
        | AiMaskTarget::LandscapeArchitecture => {
            let (shape, data) =
                scene_logits(&mut guard.session, spec, rgba16_srgb, src_width, src_height)?;
            drop(guard);
            let (out_w, out_h, target_prob) = match target {
                AiMaskTarget::Sky => extract_sky_probability_map(&shape, &data)?,
                AiMaskTarget::LandscapeMountains => {
                    // ADE20K classes: mountain(16), rock(34), hill(68).
                    extract_ade20k_classes_probability_map(&shape, &data, &[16, 34, 68], true)?
                }
                AiMaskTarget::LandscapeWater => {
                    // ADE20K classes: water, sea, river, swimming pool, waterfall, lake.
                    extract_ade20k_classes_probability_map(
                        &shape,
                        &data,
                        &[21, 26, 60, 109, 113, 128],
                        true,
                    )?
                }
                AiMaskTarget::LandscapeVegetation => {
                    // ADE20K classes: tree(4), grass(9), plant(17), field(29), flower(66), palm(72).
                    extract_ade20k_classes_probability_map(
                        &shape,
                        &data,
                        &[4, 9, 17, 29, 66, 72],
                        true,
                    )?
                }
                AiMaskTarget::LandscapeArchitecture => {
                    // ADE20K classes: wall(0), building(1), house(25), fence(32), skyscraper(48), bridge(61), tower(84).
                    extract_ade20k_classes_probability_map(
                        &shape,
                        &data,
                        &[0, 1, 25, 32, 48, 61, 84],
                        true,
                    )?
                }
                _ => unreachable!(),
            };
            let resized = resize_f32_map_bilinear(&target_prob, out_w, out_h, mask_w, mask_h);

            // Refine mask edges crisply against the full 3-channel RGB preview so both
            // chromatic and luminance boundaries snap tightly at up to 1024px.
            let rgb_guide = extract_rgb_preview(
                rgba16_srgb,
                src_width as usize,
                src_height as usize,
                mask_w,
                mask_h,
            );
            let radius = (mask_w.min(mask_h) / 64).clamp(4, 14);
            let refined = guided_filter_rgb(&rgb_guide, &resized, mask_w, mask_h, radius, 0.0015);

            (
                quantize_u8(&refined),
                format!("ONNX {} ({}) • {provider}", spec.name, target.short_label()),
            )
        }
        AiMaskTarget::Depth => {
            let (in_w, in_h) = resolve_input_hw(
                &guard.session,
                spec.input_width as usize,
                spec.input_height as usize,
            );
            let input_data = resize_rgba16_to_nchw_f32(
                rgba16_srgb,
                src_width as usize,
                src_height as usize,
                in_w,
                in_h,
                mean,
                std,
            );

            let input_tensor =
                create_input_tensor_for_session(&guard.session, [1, 3, in_h, in_w], input_data)?;
            let outputs = guard
                .session
                .run(ort::inputs![input_tensor])
                .map_err(|e| AiError::Inference(format!("{} run failed: {e}", spec.name)))?;

            if outputs.len() == 0 {
                return Err(AiError::Inference("Model returned zero outputs".to_owned()));
            }
            let (shape, data) = extract_tensor_as_f32(&outputs[0])?;
            drop(outputs);
            drop(guard);

            let (out_w, out_h, raw_depth) = extract_single_channel_map(&shape, &data)?;
            let normalized = normalize_percentile_2_98(raw_depth);
            let resized = resize_f32_map_bilinear(&normalized, out_w, out_h, mask_w, mask_h);

            // Light 3-channel RGB guided refinement keeps Lens Blur depth edges crisp along silhouettes.
            let rgb_guide = extract_rgb_preview(
                rgba16_srgb,
                src_width as usize,
                src_height as usize,
                mask_w,
                mask_h,
            );
            let radius = (mask_w.min(mask_h) / 80).clamp(3, 10);
            let refined = guided_filter_rgb(&rgb_guide, &resized, mask_w, mask_h, radius, 0.002);
            (
                quantize_u8(&refined),
                format!("ONNX {} • {provider}", spec.name),
            )
        }
    };

    let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
    debug!(
        "Generated {:?} mask ({}x{}) in {:.1} ms via {}",
        target, mask_w, mask_h, elapsed_ms, engine_label
    );

    Ok(GeneratedMask {
        target,
        width: mask_w as u32,
        height: mask_h as u32,
        alpha_r8,
        engine_label,
        elapsed_ms,
    })
}

/// Extracts per-pixel sky probability from either a multi-class ADE20K logits tensor
/// `[1, C, H, W]` (`C >= 3`, taking softmax probability of class `2 = sky`) or a single-channel
/// binary sky mask `[1, 1, H, W]` / `[1, H, W]`.
fn extract_sky_probability_map(
    shape: &[i64],
    data: &[f32],
) -> Result<(usize, usize, Vec<f32>), AiError> {
    if shape.len() == 4 && shape[1] >= 3 {
        let classes = shape[1] as usize;
        let h = shape[2];
        let w = shape[3];
        if h <= 0 || w <= 0 {
            return Err(AiError::Inference(format!(
                "Invalid SegFormer output dims: {:?}",
                shape
            )));
        }
        let (w, h) = (w as usize, h as usize);
        let hw = w * h;
        if data.len() < classes * hw {
            return Err(AiError::Inference(format!(
                "SegFormer output buffer too small: got {}, expected {}",
                data.len(),
                classes * hw
            )));
        }

        const ADE20K_SKY_CLASS: usize = 2;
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
            let sky_logit = data[ADE20K_SKY_CLASS * hw + idx];
            if sky_logit.is_finite() && sum_exp > 0.0 {
                *dst = ((sky_logit - max_logit).exp() / sum_exp).clamp(0.0, 1.0);
            } else {
                *dst = 0.0;
            }
        });

        Ok((w, h, probs))
    } else {
        let (w, h, slice) = extract_single_channel_map(shape, data)?;
        Ok((w, h, normalize_probability_map(slice)))
    }
}

/// Sums softmax probabilities across a set of ADE20K class indices from a `[1, C, H, W]`
/// SegFormer logits tensor (`C >= 130`), optionally suppressing sky (class `2`) bleed.
fn extract_ade20k_classes_probability_map(
    shape: &[i64],
    data: &[f32],
    target_classes: &[usize],
    suppress_sky: bool,
) -> Result<(usize, usize, Vec<f32>), AiError> {
    if shape.len() != 4 || shape[1] < 130 {
        return Err(AiError::Inference(format!(
            "Landscape semantic classes require a 150-class ADE20K SegFormer model, got shape {:?}",
            shape
        )));
    }
    let classes = shape[1] as usize;
    let h = shape[2];
    let w = shape[3];
    if h <= 0 || w <= 0 {
        return Err(AiError::Inference(format!(
            "Invalid SegFormer output dims: {:?}",
            shape
        )));
    }
    let (w, h) = (w as usize, h as usize);
    let hw = w * h;
    if data.len() < classes * hw {
        return Err(AiError::Inference(format!(
            "SegFormer output buffer too small: got {}, expected {}",
            data.len(),
            classes * hw
        )));
    }

    const ADE20K_SKY_CLASS: usize = 2;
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
        for &c in target_classes {
            if c < classes {
                let v = data[c * hw + idx];
                if v.is_finite() {
                    target_exp += (v - max_logit).exp();
                }
            }
        }
        let mut p = (target_exp / sum_exp).clamp(0.0, 1.0);
        if suppress_sky && ADE20K_SKY_CLASS < classes {
            let sv = data[ADE20K_SKY_CLASS * hw + idx];
            if sv.is_finite() {
                let sky_p = ((sv - max_logit).exp() / sum_exp).clamp(0.0, 1.0);
                p *= 1.0 - sky_p;
            }
        }
        *dst = p.clamp(0.0, 1.0);
    });

    Ok((w, h, probs))
}
