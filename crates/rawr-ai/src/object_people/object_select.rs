use super::grabcut::{compute_box_grabcut_mask, compute_prompt_grabcut_mask};
use super::{downsample_rgba16_rgb_luma, normalize_box_uv};
use crate::masks::{AiMaskTarget, GeneratedMask, compute_target_dims, quantize_u8};
use crate::models::{AiModelKind, ModelManager};
use rawr_core::ObjectPromptPoint;
use std::time::Instant;
use tracing::debug;

/// Combined prompt specification for interactive object selection:
/// an optional UV bounding box, positive (`+`) / negative (`-`) click points,
/// and/or freehand brush strokes painted over the target object.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ObjectPromptInput {
    pub box_uv: Option<[f32; 4]>,
    pub points: Vec<ObjectPromptPoint>,
    pub brush_strokes: Vec<Vec<[f32; 2]>>,
}

const MAX_BRUSH_SAMPLED_POINTS: usize = 12;

/// Converts freehand `brush_strokes` into a padded UV bounding box (unioned with any explicit
/// `box_uv`) plus up to 12 evenly arc-length-sampled positive foreground [`ObjectPromptPoint`]s
/// appended to `prompt.points`.
pub(crate) fn prepare_object_prompt(
    prompt: &ObjectPromptInput,
) -> (Option<[f32; 4]>, Vec<ObjectPromptPoint>) {
    let mut merged_box = prompt.box_uv.map(normalize_box_uv);
    let mut points: Vec<ObjectPromptPoint> = prompt
        .points
        .iter()
        .map(|p| ObjectPromptPoint {
            uv: [p.uv[0].clamp(0.0, 1.0), p.uv[1].clamp(0.0, 1.0)],
            positive: p.positive,
        })
        .collect();

    let clean_strokes: Vec<Vec<[f32; 2]>> = prompt
        .brush_strokes
        .iter()
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.iter()
                .map(|p| [p[0].clamp(0.0, 1.0), p[1].clamp(0.0, 1.0)])
                .collect()
        })
        .collect();

    if !clean_strokes.is_empty() {
        let mut min_u = 1.0f32;
        let mut min_v = 1.0f32;
        let mut max_u = 0.0f32;
        let mut max_v = 0.0f32;
        for stroke in &clean_strokes {
            for &[u, v] in stroke {
                min_u = min_u.min(u);
                min_v = min_v.min(v);
                max_u = max_u.max(u);
                max_v = max_v.max(v);
            }
        }
        let span_u = (max_u - min_u).max(0.02);
        let span_v = (max_v - min_v).max(0.02);
        let pad_u = (span_u * 0.25).clamp(0.04, 0.14);
        let pad_v = (span_v * 0.25).clamp(0.04, 0.14);
        let stroke_box = [
            (min_u - pad_u).clamp(0.0, 1.0),
            (min_v - pad_v).clamp(0.0, 1.0),
            (max_u + pad_u).clamp(0.0, 1.0),
            (max_v + pad_v).clamp(0.0, 1.0),
        ];
        merged_box = Some(match merged_box {
            Some(b) => [
                b[0].min(stroke_box[0]),
                b[1].min(stroke_box[1]),
                b[2].max(stroke_box[2]),
                b[3].max(stroke_box[3]),
            ],
            None => stroke_box,
        });

        let sampled = sample_brush_strokes_arc_length(&clean_strokes, MAX_BRUSH_SAMPLED_POINTS);
        points.extend(
            sampled
                .into_iter()
                .map(|uv| ObjectPromptPoint { uv, positive: true }),
        );
    }

    (merged_box, points)
}

fn sample_brush_strokes_arc_length(strokes: &[Vec<[f32; 2]>], max_points: usize) -> Vec<[f32; 2]> {
    if strokes.is_empty() || max_points == 0 {
        return Vec::new();
    }

    let lengths: Vec<f32> = strokes
        .iter()
        .map(|s| {
            s.windows(2)
                .map(|w| {
                    let du = w[1][0] - w[0][0];
                    let dv = w[1][1] - w[0][1];
                    (du * du + dv * dv).sqrt()
                })
                .sum::<f32>()
        })
        .collect();

    // If there are more strokes than our budget, pick evenly spaced strokes (1 point each).
    if strokes.len() > max_points {
        let mut out = Vec::with_capacity(max_points);
        for k in 0..max_points {
            let s_idx = (k * (strokes.len() - 1)) / (max_points - 1).max(1);
            let s = &strokes[s_idx];
            out.push(sample_single_polyline_at(s, 0.5));
        }
        return out;
    }

    // Allocate at least 1 point per stroke, distributing remaining budget proportionally to length.
    let mut counts = vec![1usize; strokes.len()];
    let mut remaining = max_points.saturating_sub(strokes.len());
    let total_len: f32 = lengths.iter().sum();

    if remaining > 0 {
        if total_len > 1e-5 {
            let mut fracs: Vec<(usize, f32)> = Vec::with_capacity(strokes.len());
            for (i, &len) in lengths.iter().enumerate() {
                let exact = (len / total_len) * remaining as f32;
                let whole = exact.floor() as usize;
                counts[i] += whole;
                fracs.push((i, exact - whole as f32));
            }
            let used: usize = counts.iter().sum();
            let mut leftover = max_points.saturating_sub(used);
            fracs.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (idx, _) in fracs {
                if leftover == 0 {
                    break;
                }
                counts[idx] += 1;
                leftover -= 1;
            }
        } else {
            // Zero-length dot strokes: one point per stroke is already exact.
            remaining = 0;
            let _ = remaining;
        }
    }

    let mut out = Vec::with_capacity(max_points);
    for (stroke, &k) in strokes.iter().zip(counts.iter()) {
        if k == 0 {
            continue;
        }
        if k == 1 {
            out.push(sample_single_polyline_at(stroke, 0.5));
        } else {
            for j in 0..k {
                let t = j as f32 / (k - 1) as f32;
                out.push(sample_single_polyline_at(stroke, t));
            }
        }
    }
    out.truncate(max_points);
    out
}

fn sample_single_polyline_at(stroke: &[[f32; 2]], t: f32) -> [f32; 2] {
    if stroke.len() == 1 {
        return stroke[0];
    }
    let total_len: f32 = stroke
        .windows(2)
        .map(|w| {
            let du = w[1][0] - w[0][0];
            let dv = w[1][1] - w[0][1];
            (du * du + dv * dv).sqrt()
        })
        .sum();
    if total_len <= 1e-6 {
        return stroke[stroke.len() / 2];
    }
    let target = t.clamp(0.0, 1.0) * total_len;
    let mut accum = 0.0f32;
    for w in stroke.windows(2) {
        let du = w[1][0] - w[0][0];
        let dv = w[1][1] - w[0][1];
        let seg = (du * du + dv * dv).sqrt();
        if seg > 1e-6 && accum + seg >= target {
            let local_t = ((target - accum) / seg).clamp(0.0, 1.0);
            return [w[0][0] + du * local_t, w[0][1] + dv * local_t];
        }
        accum += seg;
    }
    *stroke.last().unwrap_or(&stroke[0])
}

/// Generates an object selection alpha mask from a combined [`ObjectPromptInput`]
/// (optional UV bounding box, `+`/`-` click points, and/or freehand brush strokes).
///
/// Prefers the installed 2-stage `ObjectSelect` ONNX model (`MobileSAM` with cached ViT
/// image embeddings so subsequent `+`/`-` refinements skip the encoder), falls back to
/// `SubjectSegmentation` box-crop when no negative exclusion points conflict, and finally
/// falls back to an offline prompt-seeded GrabCut + connected-component + guided solver
/// that respects both `+` foreground and `-` background seeds as well as brush strokes.
pub fn generate_object_prompt_mask(
    rgba16_srgb: &[u16],
    width: u32,
    height: u32,
    prompt: &ObjectPromptInput,
    mask_dim: u32,
    models: &ModelManager,
) -> GeneratedMask {
    let start = Instant::now();
    let expected_len = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);

    if width == 0 || height == 0 || rgba16_srgb.len() < expected_len {
        return GeneratedMask {
            target: AiMaskTarget::Subject,
            width: 1,
            height: 1,
            alpha_r8: vec![0],
            engine_label: "Offline Object Prompt Select (Empty Input)".to_owned(),
            elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
        };
    }

    let (merged_box, merged_points) = prepare_object_prompt(prompt);
    if merged_box.is_none() && merged_points.is_empty() {
        return GeneratedMask {
            target: AiMaskTarget::Subject,
            width: 1,
            height: 1,
            alpha_r8: vec![0],
            engine_label: "Offline Object Prompt Select (Empty Prompt)".to_owned(),
            elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
        };
    }

    let has_negative_points = merged_points.iter().any(|p| !p.positive);

    #[cfg(feature = "onnx")]
    {
        if let Some((spec, model_path)) = models.resolve_installed(AiModelKind::ObjectSelect) {
            match crate::onnx_engine::infer_object_prompt_mask(
                rgba16_srgb,
                width,
                height,
                merged_box,
                &merged_points,
                mask_dim,
                &spec,
                &model_path,
            ) {
                Ok(mask) => return mask,
                Err(err) => {
                    tracing::warn!(
                        "ONNX object prompt select failed using {} ({err}); trying fallback",
                        model_path.display()
                    );
                }
            }
        }

        if !has_negative_points
            && let Some((spec, model_path)) =
                models.resolve_installed(AiModelKind::SubjectSegmentation)
            && let Some(crop_box) = merged_box.or_else(|| positive_points_bbox(&merged_points))
        {
            match crate::onnx_engine::infer_subject_on_box_crop(
                rgba16_srgb,
                width,
                height,
                crop_box,
                mask_dim,
                &spec,
                &model_path,
            ) {
                Ok(mask) => return mask,
                Err(err) => {
                    tracing::warn!(
                        "ONNX subject box-crop fallback failed using {} ({err}); falling back to offline GrabCut solver",
                        model_path.display()
                    );
                }
            }
        }
    }

    #[cfg(not(feature = "onnx"))]
    let _ = (AiModelKind::ObjectSelect, models, has_negative_points);

    let (w, h) = compute_target_dims(width, height, mask_dim);
    let (rgb, luma) =
        downsample_rgba16_rgb_luma(rgba16_srgb, width as usize, height as usize, w, h);

    let (prob, engine_label) = if let Some(bbox) =
        merged_box.filter(|_| merged_points.is_empty() && prompt.brush_strokes.is_empty())
    {
        (
            compute_box_grabcut_mask(&rgb, &luma, w, h, bbox),
            "Offline Box-Seeded GrabCut + Guided Object Engine".to_owned(),
        )
    } else {
        (
            compute_prompt_grabcut_mask(
                &rgb,
                &luma,
                w,
                h,
                merged_box,
                &merged_points,
                &prompt.brush_strokes,
            ),
            "Offline Prompt-Seeded GrabCut + Guided Object Engine".to_owned(),
        )
    };

    let alpha_r8 = quantize_u8(&prob);
    let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;

    debug!(
        "Generated Object Prompt mask ({}x{}) in {:.2} ms via {}",
        w, h, elapsed_ms, engine_label
    );

    GeneratedMask {
        target: AiMaskTarget::Subject,
        width: w as u32,
        height: h as u32,
        alpha_r8,
        engine_label,
        elapsed_ms,
    }
}

#[cfg(feature = "onnx")]
fn positive_points_bbox(points: &[ObjectPromptPoint]) -> Option<[f32; 4]> {
    let mut min_u = 1.0f32;
    let mut min_v = 1.0f32;
    let mut max_u = 0.0f32;
    let mut max_v = 0.0f32;
    let mut found = false;
    for p in points.iter().filter(|p| p.positive) {
        min_u = min_u.min(p.uv[0].clamp(0.0, 1.0));
        min_v = min_v.min(p.uv[1].clamp(0.0, 1.0));
        max_u = max_u.max(p.uv[0].clamp(0.0, 1.0));
        max_v = max_v.max(p.uv[1].clamp(0.0, 1.0));
        found = true;
    }
    if !found {
        return None;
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

/// Generates an object selection alpha mask seeded by a normalized UV bounding box
/// `box_uv = [u0, v0, u1, v1]` in `[0.0, 1.0]`.
///
/// Delegates to [`generate_object_prompt_mask`] so box-only selection shares MobileSAM's
/// cached ViT image encoder and fallback chain with zero breaking changes.
pub fn generate_object_box_mask(
    rgba16_srgb: &[u16],
    width: u32,
    height: u32,
    box_uv: [f32; 4],
    mask_dim: u32,
    models: &ModelManager,
) -> GeneratedMask {
    let prompt = ObjectPromptInput {
        box_uv: Some(box_uv),
        points: Vec::new(),
        brush_strokes: Vec::new(),
    };
    generate_object_prompt_mask(rgba16_srgb, width, height, &prompt, mask_dim, models)
}
