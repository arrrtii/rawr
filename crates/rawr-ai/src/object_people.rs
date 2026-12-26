//! Promptable bounding-box Object Selection (`MobileSAM` / `SubjectSegmentation` box-crop)
//! and dual-model multi-part Portrait/People semantic masking (`SegFormer-B5 Face Parsing`
//! with YuNet high-res face cropping + `SegFormer-B2 Human/Clothes`), each with fast,
//! edge-aware pure-Rust offline fallbacks.

use crate::culling::detect_faces_with_models;
use crate::masks::{
    AiMaskTarget, GeneratedMask, box_blur, compute_target_dims, generate_semantic_mask_with_models,
    guided_filter, quantize_u8, smoothstep,
};
#[cfg(feature = "onnx")]
use crate::masks::{extract_rgb_preview, guided_filter_rgb};
use crate::models::{AiModelKind, ModelManager};
use rawr_core::{AiMaskSource, SpotPatch};
pub use rawr_core::{ObjectPromptPoint, PeopleMaskPart};
use std::collections::{HashMap, VecDeque};
use std::time::Instant;
use tracing::debug;

/// A single detected person in a portrait or group shot, with a normalized face bounding box
/// and a compact `48×48` RGBA8 face thumbnail for studio-style per-person UI chips.
#[derive(Debug, Clone, PartialEq)]
pub struct DetectedPerson {
    /// 0-based person index sorted left-to-right across the frame.
    pub index: usize,
    /// Normalized face bounding box `[u0, v0, u1, v1]` in `[0.0, 1.0]`.
    pub face_box_uv: [f32; 4],
    /// Detection confidence `[0.0, 1.0]`.
    pub confidence: f32,
    pub thumb_w: u32,
    pub thumb_h: u32,
    pub thumb_rgba8: Vec<u8>,
}

/// Detects up to 8 individual people in a photo (using YuNet when installed, with a
/// multi-cluster offline skin-blob detector fallback), sorted left-to-right and paired
/// with `48×48` RGBA8 face thumbnails for studio-style per-person selection.
pub fn detect_portrait_people(
    rgba16_srgb: &[u16],
    width: u32,
    height: u32,
    models: &ModelManager,
) -> Vec<DetectedPerson> {
    let expected = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    if width == 0 || height == 0 || rgba16_srgb.len() < expected {
        return Vec::new();
    }

    let (pw, ph) = compute_target_dims(width, height, 640);
    let (rgb, _luma) =
        downsample_rgba16_rgb_luma(rgba16_srgb, width as usize, height as usize, pw, ph);
    let mut rgb8 = Vec::with_capacity(pw * ph * 3);
    for px in &rgb {
        rgb8.push((px[0].clamp(0.0, 1.0) * 255.0).round() as u8);
        rgb8.push((px[1].clamp(0.0, 1.0) * 255.0).round() as u8);
        rgb8.push((px[2].clamp(0.0, 1.0) * 255.0).round() as u8);
    }

    let (detected, _) = detect_faces_with_models(&rgb8, pw as u32, ph as u32, models);
    let mut boxes: Vec<([f32; 4], f32)> = detected
        .into_iter()
        .map(|f| (normalize_box_uv(f.box_uv), 0.90f32))
        .collect();

    if boxes.is_empty() {
        boxes = detect_skin_face_clusters_offline(&rgb, pw, ph);
    }

    boxes.sort_by(|a, b| {
        let cx_a: f32 = 0.5 * (a.0[0] + a.0[2]);
        let cx_b: f32 = 0.5 * (b.0[0] + b.0[2]);
        cx_a.total_cmp(&cx_b)
    });
    boxes.truncate(8);

    const THUMB_DIM: u32 = 48;
    boxes
        .into_iter()
        .enumerate()
        .map(|(index, (face_box_uv, confidence))| {
            let thumb_rgba8 = crop_face_thumb_rgba8(
                rgba16_srgb,
                width as usize,
                height as usize,
                face_box_uv,
                THUMB_DIM as usize,
            );
            DetectedPerson {
                index,
                face_box_uv,
                confidence,
                thumb_w: THUMB_DIM,
                thumb_h: THUMB_DIM,
                thumb_rgba8,
            }
        })
        .collect()
}

fn detect_skin_face_clusters_offline(rgb: &[[f32; 3]], w: usize, h: usize) -> Vec<([f32; 4], f32)> {
    let n = w * h;
    if n == 0 {
        return Vec::new();
    }
    let skin: Vec<bool> = rgb.iter().map(|&c| skin_likelihood(c) > 0.42).collect();
    let mut visited = vec![false; n];
    let mut clusters: Vec<([f32; 4], f32, usize)> = Vec::new();
    let mut stack = Vec::new();
    let wf = w as f32;
    let hf = h as f32;
    let min_area = (n / 350).max(16);

    for sy in 0..h {
        let v = (sy as f32 + 0.5) / hf;
        if v > 0.78 {
            continue;
        }
        for sx in 0..w {
            let start = sy * w + sx;
            if !skin[start] || visited[start] {
                continue;
            }
            visited[start] = true;
            stack.clear();
            stack.push((sx, sy));
            let mut min_x = sx;
            let mut max_x = sx;
            let mut min_y = sy;
            let mut max_y = sy;
            let mut count = 0usize;

            while let Some((cx, cy)) = stack.pop() {
                count += 1;
                min_x = min_x.min(cx);
                max_x = max_x.max(cx);
                min_y = min_y.min(cy);
                max_y = max_y.max(cy);
                for (nx, ny) in [
                    (cx.wrapping_sub(1), cy),
                    (cx + 1, cy),
                    (cx, cy.wrapping_sub(1)),
                    (cx, cy + 1),
                ] {
                    if nx < w && ny < h {
                        let idx = ny * w + nx;
                        if skin[idx] && !visited[idx] {
                            visited[idx] = true;
                            stack.push((nx, ny));
                        }
                    }
                }
            }

            if count >= min_area {
                let u0 = min_x as f32 / wf;
                let u1 = (max_x + 1) as f32 / wf;
                let v0 = min_y as f32 / hf;
                let raw_v1 = (max_y + 1) as f32 / hf;
                let bw = (u1 - u0).max(0.04);
                let max_face_h = (bw * 1.45 * (wf / hf.max(1.0))).max(0.10);
                let v1 = raw_v1.min(v0 + max_face_h).min(1.0);
                let conf = ((count as f32) / (n as f32 * 0.04)).clamp(0.45, 0.95);
                clusters.push(([u0, v0, u1, v1], conf, count));
            }
        }
    }

    clusters.sort_by_key(|a| std::cmp::Reverse(a.2));
    clusters.truncate(8);
    clusters.into_iter().map(|(b, c, _)| (b, c)).collect()
}

fn crop_face_thumb_rgba8(
    rgba16_srgb: &[u16],
    src_w: usize,
    src_h: usize,
    box_uv: [f32; 4],
    dim: usize,
) -> Vec<u8> {
    let fw = (box_uv[2] - box_uv[0]).max(0.02);
    let fh = (box_uv[3] - box_uv[1]).max(0.02);
    let side = (fw.max(fh) * 1.45).clamp(0.06, 1.0);
    let half = 0.5 * side;
    let cx = 0.5 * (box_uv[0] + box_uv[2]);
    let cy = 0.5 * (box_uv[1] + box_uv[3]);
    let u0 = (cx - half).clamp(0.0, (1.0 - side).max(0.0));
    let v0 = (cy - half).clamp(0.0, (1.0 - side).max(0.0));
    let u1 = (u0 + side).min(1.0);
    let v1 = (v0 + side).min(1.0);

    let mut out = vec![255u8; dim * dim * 4];
    for y in 0..dim {
        let v = v0 + ((y as f32 + 0.5) / dim as f32) * (v1 - v0);
        let sy = ((v * src_h as f32).floor() as usize).min(src_h.saturating_sub(1));
        for x in 0..dim {
            let u = u0 + ((x as f32 + 0.5) / dim as f32) * (u1 - u0);
            let sx = ((u * src_w as f32).floor() as usize).min(src_w.saturating_sub(1));
            let sidx = (sy * src_w + sx) * 4;
            let didx = (y * dim + x) * 4;
            out[didx] = (rgba16_srgb[sidx] >> 8) as u8;
            out[didx + 1] = (rgba16_srgb[sidx + 1] >> 8) as u8;
            out[didx + 2] = (rgba16_srgb[sidx + 2] >> 8) as u8;
            out[didx + 3] = 255;
        }
    }
    out
}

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

    let is_box_only =
        merged_box.is_some() && merged_points.is_empty() && prompt.brush_strokes.is_empty();
    let (prob, engine_label) = if is_box_only {
        (
            compute_box_grabcut_mask(&rgb, &luma, w, h, merged_box.unwrap()),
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

/// Generates a soft crescent under-eye dark-circle / tear-trough mask directly beneath
/// the detected `eyes_mask`, strictly inside `face_skin_mask` and excluding eyelashes/eyes.
pub fn generate_under_eyes_mask(
    rgba16_srgb: &[u16],
    width: u32,
    height: u32,
    eyes_mask: &GeneratedMask,
    face_skin_mask: &GeneratedMask,
) -> GeneratedMask {
    let start = Instant::now();
    let w = face_skin_mask.width.max(1) as usize;
    let h = face_skin_mask.height.max(1) as usize;
    let n = w * h;
    if width == 0 || height == 0 || face_skin_mask.alpha_r8.len() < n {
        return GeneratedMask {
            target: AiMaskTarget::Subject,
            width: 1,
            height: 1,
            alpha_r8: vec![0],
            engine_label: "Under-Eyes Engine (Empty)".to_owned(),
            elapsed_ms: 0.0,
        };
    }

    let mut eyes_f = vec![0.0f32; n];
    let ew = eyes_mask.width.max(1) as usize;
    let eh = eyes_mask.height.max(1) as usize;
    if eyes_mask.alpha_r8.len() >= ew * eh {
        for y in 0..h {
            let sy = ((y * eh) / h).min(eh - 1);
            for x in 0..w {
                let sx = ((x * ew) / w).min(ew - 1);
                eyes_f[y * w + x] = f32::from(eyes_mask.alpha_r8[sy * ew + sx]) / 255.0;
            }
        }
    }
    let skin_f: Vec<f32> = face_skin_mask.alpha_r8[..n]
        .iter()
        .map(|&v| f32::from(v) / 255.0)
        .collect();

    let mut min_ey = h;
    let mut max_ey = 0usize;
    for y in 0..h {
        for x in 0..w {
            if eyes_f[y * w + x] > 0.25 {
                min_ey = min_ey.min(y);
                max_ey = max_ey.max(y);
            }
        }
    }
    let eye_h = if max_ey > min_ey {
        (max_ey - min_ey + 1).clamp(2, (h / 8).max(4))
    } else {
        (h / 28).max(2)
    };
    let shift_min = (eye_h as f32 * 0.65).round().max(1.0) as usize;
    let shift_max = (eye_h as f32 * 1.95).round().max(shift_min as f32 + 1.0) as usize;

    let mut band = vec![0.0f32; n];
    for y in 0..h {
        for x in 0..w {
            let mut best = 0.0f32;
            for dy in shift_min..=shift_max {
                if y >= dy {
                    let t = (dy - shift_min) as f32 / (shift_max - shift_min).max(1) as f32;
                    let bell = (1.0 - (2.0 * t - 1.0).powi(2)).max(0.0);
                    let src = eyes_f[(y - dy) * w + x] * bell;
                    if src > best {
                        best = src;
                    }
                }
            }
            let not_eye = 1.0 - smoothstep(0.08, 0.35, eyes_f[y * w + x]);
            band[y * w + x] = (best * skin_f[y * w + x] * not_eye).clamp(0.0, 1.0);
        }
    }

    let (_rgb, luma) =
        downsample_rgba16_rgb_luma(rgba16_srgb, width as usize, height as usize, w, h);
    let local_mean = box_blur(&luma, w, h, (eye_h * 2).clamp(3, 18));
    for i in 0..n {
        if band[i] > 1e-3 {
            let dip = (local_mean[i] - luma[i]).max(0.0);
            let dark_boost = 0.60 + 0.40 * smoothstep(0.01, 0.14, dip);
            band[i] = (band[i] * dark_boost).clamp(0.0, 1.0);
        }
    }

    let smooth_r = (eye_h / 2).clamp(1, 5);
    let feathered = box_blur(&band, w, h, smooth_r);
    let refined = guided_filter(&luma, &feathered, w, h, smooth_r, 0.0025);

    GeneratedMask {
        target: AiMaskTarget::Subject,
        width: w as u32,
        height: h as u32,
        alpha_r8: quantize_u8(&refined),
        engine_label: format!("Under-Eyes Tear-Trough ({})", eyes_mask.engine_label),
        elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
    }
}

/// Automatically detects discrete circular skin blemishes/acne inside `face_skin_mask`
/// and produces ready-to-apply non-destructive [`SpotPatch`] heal patches paired with
/// clean nearby skin donor coordinates.
pub fn detect_face_blemish_spots(
    rgba16_srgb: &[u16],
    width: u32,
    height: u32,
    face_skin_mask: &GeneratedMask,
    max_spots: usize,
) -> Vec<SpotPatch> {
    if max_spots == 0 || width == 0 || height == 0 {
        return Vec::new();
    }
    let (w, h) = compute_target_dims(width, height, 384);
    let n = w * h;
    let (rgb, luma) =
        downsample_rgba16_rgb_luma(rgba16_srgb, width as usize, height as usize, w, h);

    let mut skin_bin = vec![false; n];
    let sw = face_skin_mask.width.max(1) as usize;
    let sh = face_skin_mask.height.max(1) as usize;
    if face_skin_mask.alpha_r8.len() >= sw * sh {
        for y in 0..h {
            let sy = ((y * sh) / h).min(sh - 1);
            for x in 0..w {
                let sx = ((x * sw) / w).min(sw - 1);
                skin_bin[y * w + x] = face_skin_mask.alpha_r8[sy * sw + sx] >= 180;
            }
        }
    }
    let erode_r = (w.min(h) / 96).clamp(2, 5);
    let mut safe_skin = vec![false; n];
    for y in erode_r..h.saturating_sub(erode_r) {
        for x in erode_r..w.saturating_sub(erode_r) {
            if !skin_bin[y * w + x] {
                continue;
            }
            let mut all_in = true;
            'erode: for dy in [-(erode_r as isize), 0, erode_r as isize] {
                for dx in [-(erode_r as isize), 0, erode_r as isize] {
                    let nx = (x as isize + dx) as usize;
                    let ny = (y as isize + dy) as usize;
                    if !skin_bin[ny * w + nx] {
                        all_in = false;
                        break 'erode;
                    }
                }
            }
            safe_skin[y * w + x] = all_in;
        }
    }

    let redness: Vec<f32> = rgb
        .iter()
        .map(|c| (c[0] - 0.5 * (c[1] + c[2])).max(0.0))
        .collect();
    let fine_luma = box_blur(&luma, w, h, 1);
    let surr_luma = box_blur(&luma, w, h, (w.min(h) / 36).clamp(4, 10));
    let fine_red = box_blur(&redness, w, h, 1);
    let surr_red = box_blur(&redness, w, h, (w.min(h) / 36).clamp(4, 10));

    let mut anomaly = vec![0.0f32; n];
    for y in 2..h.saturating_sub(2) {
        for x in 2..w.saturating_sub(2) {
            let i = y * w + x;
            if !safe_skin[i] {
                continue;
            }
            let dark_dip = (surr_luma[i] - fine_luma[i]).max(0.0);
            let red_spike = (fine_red[i] - surr_red[i]).max(0.0);
            let gx = (luma[i + 1] - luma[i - 1]).abs();
            let gy = (luma[i + w] - luma[i - w]).abs();
            let edge_aniso = (gx - gy).abs() / (gx + gy + 0.03);
            let circularity = 1.0 - 0.55 * smoothstep(0.45, 0.90, edge_aniso);
            anomaly[i] = (dark_dip * 1.15 + red_spike * 1.65) * circularity;
        }
    }

    let mut candidates: Vec<(f32, usize, usize)> = Vec::new();
    let thresh = 0.085f32;
    for y in 3..h.saturating_sub(3) {
        for x in 3..w.saturating_sub(3) {
            let i = y * w + x;
            let score = anomaly[i];
            if score < thresh {
                continue;
            }
            let mut is_max = true;
            'nms: for dy in -2isize..=2 {
                for dx in -2isize..=2 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let ni = ((y as isize + dy) as usize) * w + ((x as isize + dx) as usize);
                    if anomaly[ni] > score {
                        is_max = false;
                        break 'nms;
                    }
                }
            }
            if is_max {
                candidates.push((score, x, y));
            }
        }
    }

    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));

    let min_dist_px = (w.min(h) as f32 * 0.032).max(6.0);
    let min_dist2 = min_dist_px * min_dist_px;
    let mut chosen: Vec<(usize, usize, f32)> = Vec::new();
    for (score, cx, cy) in candidates {
        if chosen.len() >= max_spots {
            break;
        }
        let too_close = chosen.iter().any(|&(px, py, _)| {
            let dx = px as f32 - cx as f32;
            let dy = py as f32 - cy as f32;
            dx * dx + dy * dy < min_dist2
        });
        if !too_close {
            chosen.push((cx, cy, score));
        }
    }

    let wf = w as f32;
    let hf = h as f32;
    let mut patches = Vec::with_capacity(chosen.len());
    for (idx, (cx, cy, score)) in chosen.into_iter().enumerate() {
        let half_peak = score * 0.30;
        let mut est_r = 2.0f32;
        for r in 2..=9usize {
            let mut active = 0;
            for (dx, dy) in [
                (r as isize, 0),
                (-(r as isize), 0),
                (0, r as isize),
                (0, -(r as isize)),
            ] {
                let nx = (cx as isize + dx).clamp(0, w as isize - 1) as usize;
                let ny = (cy as isize + dy).clamp(0, h as isize - 1) as usize;
                if anomaly[ny * w + nx] >= half_peak {
                    active += 1;
                }
            }
            if active >= 2 {
                est_r = r as f32;
            } else {
                break;
            }
        }
        let radius_px = (est_r * 1.45).clamp(3.0, 12.0);
        let radius_norm = (radius_px / hf).clamp(0.008, 0.045);

        let donor_dist = (radius_px * 2.6).clamp(6.0, 26.0);
        let mut best_donor = (cx, cy);
        let mut best_cost = f32::INFINITY;
        for k in 0..8 {
            let ang = (k as f32) * std::f32::consts::FRAC_PI_4;
            let sx = (cx as f32 + ang.cos() * donor_dist).round() as isize;
            let sy = (cy as f32 + ang.sin() * donor_dist).round() as isize;
            if sx < 2 || sy < 2 || sx >= w as isize - 2 || sy >= h as isize - 2 {
                continue;
            }
            let (ux, uy) = (sx as usize, sy as usize);
            let si = uy * w + ux;
            if !safe_skin[si] {
                continue;
            }
            let luma_diff = (luma[si] - surr_luma[cy * w + cx]).abs();
            let cost = anomaly[si] * 3.0 + luma_diff;
            if cost < best_cost {
                best_cost = cost;
                best_donor = (ux, uy);
            }
        }
        if best_cost.is_infinite() {
            let sx = (cx + (donor_dist.round() as usize)).min(w - 1);
            best_donor = (sx, cy);
        }

        patches.push(SpotPatch {
            id: format!("auto_blemish_{}", idx + 1),
            target: [(cx as f32 + 0.5) / wf, (cy as f32 + 0.5) / hf],
            source: [
                (best_donor.0 as f32 + 0.5) / wf,
                (best_donor.1 as f32 + 0.5) / hf,
            ],
            radius: radius_norm,
            feather: 0.45,
            opacity: 0.90,
            is_heal: true,
        });
    }

    patches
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

fn normalize_box_uv(box_uv: [f32; 4]) -> [f32; 4] {
    let u0 = box_uv[0].min(box_uv[2]).clamp(0.0, 1.0);
    let v0 = box_uv[1].min(box_uv[3]).clamp(0.0, 1.0);
    let u1 = box_uv[0].max(box_uv[2]).clamp(0.0, 1.0);
    let v1 = box_uv[1].max(box_uv[3]).clamp(0.0, 1.0);
    [u0, v0, u1, v1]
}

fn downsample_rgba16_rgb_luma(
    rgba16_srgb: &[u16],
    src_w: usize,
    src_h: usize,
    w: usize,
    h: usize,
) -> (Vec<[f32; 3]>, Vec<f32>) {
    let n = w * h;
    let mut rgb = vec![[0.0f32; 3]; n];
    let mut luma = vec![0.0f32; n];
    let inv_u16 = 1.0 / 65535.0;

    for y in 0..h {
        let y0 = (y * src_h) / h;
        let y1 = (((y + 1) * src_h) / h).max(y0 + 1).min(src_h);
        for x in 0..w {
            let x0 = (x * src_w) / w;
            let x1 = (((x + 1) * src_w) / w).max(x0 + 1).min(src_w);

            let mut sum = [0.0f32; 3];
            let mut count = 0.0f32;
            for sy in y0..y1 {
                let row_base = sy * src_w;
                for sx in x0..x1 {
                    let idx = (row_base + sx) * 4;
                    sum[0] += rgba16_srgb[idx] as f32;
                    sum[1] += rgba16_srgb[idx + 1] as f32;
                    sum[2] += rgba16_srgb[idx + 2] as f32;
                    count += 1.0;
                }
            }

            let scale = inv_u16 / count.max(1.0);
            let r = (sum[0] * scale).clamp(0.0, 1.0);
            let g = (sum[1] * scale).clamp(0.0, 1.0);
            let b = (sum[2] * scale).clamp(0.0, 1.0);
            let i = y * w + x;
            rgb[i] = [r, g, b];
            luma[i] = 0.299 * r + 0.587 * g + 0.114 * b;
        }
    }

    (rgb, luma)
}

#[derive(Clone, Copy)]
struct DiagGaussian {
    mean: [f32; 3],
    inv_var: [f32; 3],
}

impl DiagGaussian {
    fn from_samples(samples: &[[f32; 3]], min_var: f32) -> Self {
        if samples.is_empty() {
            return Self {
                mean: [0.5; 3],
                inv_var: [1.0 / min_var; 3],
            };
        }
        let inv_n = 1.0 / samples.len() as f32;
        let mut mean = [0.0f32; 3];
        for s in samples {
            mean[0] += s[0];
            mean[1] += s[1];
            mean[2] += s[2];
        }
        mean[0] *= inv_n;
        mean[1] *= inv_n;
        mean[2] *= inv_n;

        let mut var = [0.0f32; 3];
        for s in samples {
            for c in 0..3 {
                let d = s[c] - mean[c];
                var[c] += d * d;
            }
        }
        Self {
            mean,
            inv_var: [
                1.0 / (var[0] * inv_n).max(min_var),
                1.0 / (var[1] * inv_n).max(min_var),
                1.0 / (var[2] * inv_n).max(min_var),
            ],
        }
    }

    fn from_weighted(rgb: &[[f32; 3]], weights: &[f32], min_var: f32) -> Self {
        let mut w_sum = 0.0f32;
        let mut mean = [0.0f32; 3];
        for (c, &wt) in rgb.iter().zip(weights.iter()) {
            if wt > 1e-5 {
                w_sum += wt;
                mean[0] += c[0] * wt;
                mean[1] += c[1] * wt;
                mean[2] += c[2] * wt;
            }
        }
        if w_sum <= 1e-5 {
            return Self {
                mean: [0.5; 3],
                inv_var: [1.0 / min_var; 3],
            };
        }
        let inv_w = 1.0 / w_sum;
        mean[0] *= inv_w;
        mean[1] *= inv_w;
        mean[2] *= inv_w;

        let mut var = [0.0f32; 3];
        for (c, &wt) in rgb.iter().zip(weights.iter()) {
            if wt > 1e-5 {
                for ch in 0..3 {
                    let d = c[ch] - mean[ch];
                    var[ch] += wt * d * d;
                }
            }
        }
        Self {
            mean,
            inv_var: [
                1.0 / (var[0] * inv_w).max(min_var),
                1.0 / (var[1] * inv_w).max(min_var),
                1.0 / (var[2] * inv_w).max(min_var),
            ],
        }
    }

    #[inline]
    fn dist(&self, c: [f32; 3]) -> f32 {
        let mut d2 = 0.0f32;
        for ch in 0..3 {
            let d = c[ch] - self.mean[ch];
            d2 += d * d * self.inv_var[ch];
        }
        d2.sqrt()
    }
}

/// Box-seeded foreground/background GrabCut-style segmentation with bilateral guided refinement.
fn compute_box_grabcut_mask(
    rgb: &[[f32; 3]],
    luma: &[f32],
    w: usize,
    h: usize,
    box_uv: [f32; 4],
) -> Vec<f32> {
    let n = w * h;
    let x0 = ((box_uv[0] * w as f32).floor() as usize).min(w.saturating_sub(1));
    let y0 = ((box_uv[1] * h as f32).floor() as usize).min(h.saturating_sub(1));
    let x1 = ((box_uv[2] * w as f32).ceil() as usize).clamp(x0 + 1, w);
    let y1 = ((box_uv[3] * h as f32).ceil() as usize).clamp(y0 + 1, h);

    let bw = x1 - x0;
    let bh = y1 - y0;
    if bw == 0 || bh == 0 {
        return vec![0.0; n];
    }

    // Sample background from an outer ring surrounding the box.
    let ring_x = (bw / 3).clamp(3, 28);
    let ring_y = (bh / 3).clamp(3, 28);
    let rx0 = x0.saturating_sub(ring_x);
    let ry0 = y0.saturating_sub(ring_y);
    let rx1 = (x1 + ring_x).min(w);
    let ry1 = (y1 + ring_y).min(h);

    let mut bg_samples = Vec::new();
    for y in ry0..ry1 {
        for x in rx0..rx1 {
            let inside = x >= x0 && x < x1 && y >= y0 && y < y1;
            if !inside {
                bg_samples.push(rgb[y * w + x]);
            }
        }
    }
    // Fallback if box covers the entire image: sample thin outer frame border.
    if bg_samples.is_empty() {
        for x in 0..w {
            bg_samples.push(rgb[x]);
            bg_samples.push(rgb[(h - 1) * w + x]);
        }
        for y in 0..h {
            bg_samples.push(rgb[y * w]);
            bg_samples.push(rgb[y * w + (w - 1)]);
        }
    }

    // Sample foreground seed from the inner core of the box (inset 15%).
    let inset_x = (bw as f32 * 0.15).floor() as usize;
    let inset_y = (bh as f32 * 0.15).floor() as usize;
    let cx0 = (x0 + inset_x).min(x1 - 1);
    let cy0 = (y0 + inset_y).min(y1 - 1);
    let cx1 = x1.saturating_sub(inset_x).max(cx0 + 1);
    let cy1 = y1.saturating_sub(inset_y).max(cy0 + 1);

    let mut fg_samples = Vec::new();
    for y in cy0..cy1 {
        for x in cx0..cx1 {
            fg_samples.push(rgb[y * w + x]);
        }
    }

    let min_var = 0.0025;
    let mut bg_model = DiagGaussian::from_samples(&bg_samples, min_var);
    let mut fg_model = DiagGaussian::from_samples(&fg_samples, min_var);

    // Initialize probability inside box using FG vs BG color affinity.
    let mut prob = vec![0.0f32; n];
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = y * w + x;
            let d_fg = fg_model.dist(rgb[idx]);
            let d_bg = bg_model.dist(rgb[idx]);
            prob[idx] = (d_bg / (d_fg + d_bg + 1e-4)).clamp(0.0, 1.0);
        }
    }

    // 3 GrabCut-style EM refinement iterations + edge-aware guided smoothing.
    let radius = (bw.min(bh) / 14).clamp(2, 5);
    let mut fg_w = vec![0.0f32; n];
    let mut bg_w = vec![0.0f32; n];

    for _ in 0..3 {
        for i in 0..n {
            fg_w[i] = 0.0;
            bg_w[i] = 0.0;
        }
        for y in ry0..ry1 {
            for x in rx0..rx1 {
                let idx = y * w + x;
                let inside = x >= x0 && x < x1 && y >= y0 && y < y1;
                if inside {
                    let p = prob[idx];
                    fg_w[idx] = p * p;
                    bg_w[idx] = (1.0 - p) * (1.0 - p);
                } else {
                    bg_w[idx] = 1.0;
                }
            }
        }

        fg_model = DiagGaussian::from_weighted(rgb, &fg_w, min_var);
        bg_model = DiagGaussian::from_weighted(rgb, &bg_w, min_var);

        for y in y0..y1 {
            for x in x0..x1 {
                let idx = y * w + x;
                let d_fg = fg_model.dist(rgb[idx]);
                let d_bg = bg_model.dist(rgb[idx]);
                let color_p = (d_bg / (d_fg + d_bg + 1e-4)).clamp(0.0, 1.0);
                prob[idx] = 0.40 * prob[idx] + 0.60 * color_p;
            }
        }

        prob = guided_filter(luma, &prob, w, h, radius, 0.002);

        // Hard-clamp pixels well outside the user box to 0 so selection never leaks across frame.
        for y in 0..h {
            let out_y = y + 1 < y0 || y > y1;
            for x in 0..w {
                if out_y || x + 1 < x0 || x > x1 {
                    prob[y * w + x] = 0.0;
                }
            }
        }
    }

    // Crisp contrast ramp while preserving smooth feathered edge transitions.
    let ramped: Vec<f32> = prob
        .into_iter()
        .map(|v| smoothstep(0.22, 0.72, v))
        .collect();
    let final_r = (bw.min(bh) / 24).clamp(1, 3);
    let mut refined = guided_filter(luma, &ramped, w, h, final_r, 0.0012);
    for y in 0..h {
        let out_y = y + 1 < y0 || y > y1;
        for x in 0..w {
            if out_y || x + 1 < x0 || x > x1 {
                refined[y * w + x] = 0.0;
            }
        }
    }
    refined
}

fn sample_disc_colors(
    rgb: &[[f32; 3]],
    w: usize,
    h: usize,
    cx: usize,
    cy: usize,
    radius: usize,
    out: &mut Vec<[f32; 3]>,
) {
    let r2 = (radius * radius) as isize;
    let x0 = cx.saturating_sub(radius);
    let y0 = cy.saturating_sub(radius);
    let x1 = (cx + radius + 1).min(w);
    let y1 = (cy + radius + 1).min(h);
    for y in y0..y1 {
        let dy = y as isize - cy as isize;
        for x in x0..x1 {
            let dx = x as isize - cx as isize;
            if dx * dx + dy * dy <= r2 {
                out.push(rgb[y * w + x]);
            }
        }
    }
}

/// Interactive prompt-seeded foreground/background GrabCut solver supporting `+` foreground
/// points, `-` background exclusion points, optional UV bounding box, and freehand brush strokes.
fn compute_prompt_grabcut_mask(
    rgb: &[[f32; 3]],
    luma: &[f32],
    w: usize,
    h: usize,
    box_uv: Option<[f32; 4]>,
    points: &[ObjectPromptPoint],
    brush_strokes: &[Vec<[f32; 2]>],
) -> Vec<f32> {
    let n = w * h;
    if n == 0 {
        return Vec::new();
    }

    let wf = w as f32;
    let hf = h as f32;
    let min_dim = w.min(h);
    let seed_r = (min_dim / 48).clamp(2, 5);
    let min_var = 0.0022f32;

    let mut pos_pts: Vec<(f32, f32)> = Vec::new();
    let mut neg_pts: Vec<(f32, f32)> = Vec::new();
    let mut fg_anchor_models: Vec<DiagGaussian> = Vec::new();
    let mut bg_anchor_models: Vec<DiagGaussian> = Vec::new();
    let mut all_fg_samples: Vec<[f32; 3]> = Vec::new();

    for pt in points {
        let px = (pt.uv[0].clamp(0.0, 1.0) * (wf - 1.0)).clamp(0.0, wf - 1.0);
        let py = (pt.uv[1].clamp(0.0, 1.0) * (hf - 1.0)).clamp(0.0, hf - 1.0);
        let mut patch = Vec::new();
        sample_disc_colors(
            rgb,
            w,
            h,
            px.round() as usize,
            py.round() as usize,
            seed_r,
            &mut patch,
        );
        if pt.positive {
            pos_pts.push((px, py));
            all_fg_samples.extend_from_slice(&patch);
            if !patch.is_empty() {
                fg_anchor_models.push(DiagGaussian::from_samples(&patch, min_var));
            }
        } else {
            neg_pts.push((px, py));
            if !patch.is_empty() {
                bg_anchor_models.push(DiagGaussian::from_samples(&patch, min_var));
            }
        }
    }

    // Rasterize brush stroke segments to add foreground color samples and spatial seeds.
    let mut stroke_seed_pixels: Vec<(usize, usize)> = Vec::new();
    let mut stroke_samples: Vec<[f32; 3]> = Vec::new();
    for stroke in brush_strokes {
        if stroke.is_empty() {
            continue;
        }
        if stroke.len() == 1 {
            let px = (stroke[0][0].clamp(0.0, 1.0) * (wf - 1.0)).round() as usize;
            let py = (stroke[0][1].clamp(0.0, 1.0) * (hf - 1.0)).round() as usize;
            stroke_seed_pixels.push((px, py));
            sample_disc_colors(rgb, w, h, px, py, seed_r, &mut stroke_samples);
        } else {
            for seg in stroke.windows(2) {
                let x0 = seg[0][0].clamp(0.0, 1.0) * (wf - 1.0);
                let y0 = seg[0][1].clamp(0.0, 1.0) * (hf - 1.0);
                let x1 = seg[1][0].clamp(0.0, 1.0) * (wf - 1.0);
                let y1 = seg[1][1].clamp(0.0, 1.0) * (hf - 1.0);
                let dist = ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt();
                let steps = (dist / 2.0).ceil().max(1.0) as usize;
                for s in 0..=steps {
                    let t = s as f32 / steps as f32;
                    let px = (x0 + (x1 - x0) * t).round().clamp(0.0, wf - 1.0) as usize;
                    let py = (y0 + (y1 - y0) * t).round().clamp(0.0, hf - 1.0) as usize;
                    stroke_seed_pixels.push((px, py));
                    sample_disc_colors(rgb, w, h, px, py, seed_r.min(3), &mut stroke_samples);
                }
            }
        }
    }
    if !stroke_samples.is_empty() {
        all_fg_samples.extend_from_slice(&stroke_samples);
        fg_anchor_models.push(DiagGaussian::from_samples(&stroke_samples, min_var));
    }

    // Active ROI bounds: full image for points-only prompts, or box expanded to cover `+` seeds.
    let (mut x0, mut y0, mut x1, mut y1, has_roi_clamp) = if let Some(b) = box_uv {
        let bx0 = ((b[0] * wf).floor() as usize).min(w.saturating_sub(1));
        let by0 = ((b[1] * hf).floor() as usize).min(h.saturating_sub(1));
        let bx1 = ((b[2] * wf).ceil() as usize).clamp(bx0 + 1, w);
        let by1 = ((b[3] * hf).ceil() as usize).clamp(by0 + 1, h);
        (bx0, by0, bx1, by1, true)
    } else {
        (0, 0, w, h, false)
    };

    if has_roi_clamp {
        let pad = (min_dim / 16).max(4);
        for &(px, py) in &pos_pts {
            let ux = px.round() as usize;
            let uy = py.round() as usize;
            if ux < x0 {
                x0 = ux.saturating_sub(pad);
            }
            if uy < y0 {
                y0 = uy.saturating_sub(pad);
            }
            if ux >= x1 {
                x1 = (ux + pad + 1).min(w);
            }
            if uy >= y1 {
                y1 = (uy + pad + 1).min(h);
            }
        }
    }

    let bw = x1.saturating_sub(x0);
    let bh = y1.saturating_sub(y0);
    if bw == 0 || bh == 0 {
        return vec![0.0; n];
    }

    // Build background context samples (outer ring around ROI box, or image frame border).
    let near_pos_r2 = ((min_dim as f32 * 0.08).max(6.0)).powi(2);
    let is_near_pos = |x: usize, y: usize| -> bool {
        let fx = x as f32;
        let fy = y as f32;
        pos_pts
            .iter()
            .any(|&(px, py)| (fx - px).powi(2) + (fy - py).powi(2) < near_pos_r2)
    };

    let mut ring_bg_samples = Vec::new();
    let (rx0, ry0, rx1, ry1) = if has_roi_clamp {
        let ring_x = (bw / 3).clamp(3, 28);
        let ring_y = (bh / 3).clamp(3, 28);
        let rx0 = x0.saturating_sub(ring_x);
        let ry0 = y0.saturating_sub(ring_y);
        let rx1 = (x1 + ring_x).min(w);
        let ry1 = (y1 + ring_y).min(h);
        for y in ry0..ry1 {
            for x in rx0..rx1 {
                let inside = x >= x0 && x < x1 && y >= y0 && y < y1;
                if !inside && !is_near_pos(x, y) {
                    ring_bg_samples.push(rgb[y * w + x]);
                }
            }
        }
        (rx0, ry0, rx1, ry1)
    } else {
        (0, 0, w, h)
    };

    if ring_bg_samples.is_empty() {
        for x in 0..w {
            if !is_near_pos(x, 0) {
                ring_bg_samples.push(rgb[x]);
            }
            if !is_near_pos(x, h - 1) {
                ring_bg_samples.push(rgb[(h - 1) * w + x]);
            }
        }
        for y in 0..h {
            if !is_near_pos(0, y) {
                ring_bg_samples.push(rgb[y * w]);
            }
            if !is_near_pos(w - 1, y) {
                ring_bg_samples.push(rgb[y * w + (w - 1)]);
            }
        }
    }

    // If no positive points/strokes were provided (e.g. box + negative points only),
    // seed foreground from the inner core of the box away from negative seeds.
    if fg_anchor_models.is_empty() {
        let inset_x = (bw as f32 * 0.15).floor() as usize;
        let inset_y = (bh as f32 * 0.15).floor() as usize;
        let cx0 = (x0 + inset_x).min(x1 - 1);
        let cy0 = (y0 + inset_y).min(y1 - 1);
        let cx1 = x1.saturating_sub(inset_x).max(cx0 + 1);
        let cy1 = y1.saturating_sub(inset_y).max(cy0 + 1);
        let neg_excl_r2 = ((min_dim as f32 * 0.10).max(6.0)).powi(2);
        for y in cy0..cy1 {
            for x in cx0..cx1 {
                let near_neg = neg_pts.iter().any(|&(nx, ny)| {
                    (x as f32 - nx).powi(2) + (y as f32 - ny).powi(2) < neg_excl_r2
                });
                if !near_neg {
                    all_fg_samples.push(rgb[y * w + x]);
                }
            }
        }
        if !all_fg_samples.is_empty() {
            fg_anchor_models.push(DiagGaussian::from_samples(&all_fg_samples, min_var));
        }
    }

    let mut global_fg = DiagGaussian::from_samples(&all_fg_samples, min_var);
    let mut global_bg = DiagGaussian::from_samples(&ring_bg_samples, min_var);

    // Precompute spatial repulsion map around `-` points and distance to nearest `+`/`-` seed.
    let repulse_r = (min_dim as f32 * 0.085).max(5.0);
    let mut spatial_neg_gate = vec![1.0f32; n];
    let mut voronoi_fg_bias = vec![1.0f32; n];
    if !neg_pts.is_empty() {
        for y in y0..y1 {
            let fy = y as f32;
            for x in x0..x1 {
                let fx = x as f32;
                let d_neg = neg_pts
                    .iter()
                    .map(|&(nx, ny)| ((fx - nx).powi(2) + (fy - ny).powi(2)).sqrt())
                    .fold(f32::INFINITY, f32::min);
                let idx = y * w + x;
                spatial_neg_gate[idx] = smoothstep(0.45 * repulse_r, 1.45 * repulse_r, d_neg);

                if !pos_pts.is_empty() {
                    let d_pos = pos_pts
                        .iter()
                        .map(|&(px, py)| ((fx - px).powi(2) + (fy - py).powi(2)).sqrt())
                        .fold(f32::INFINITY, f32::min);
                    let ratio = d_neg / (d_pos + d_neg + 1e-4);
                    voronoi_fg_bias[idx] = smoothstep(0.28, 0.65, ratio);
                }
            }
        }
    }

    let eval_color_prob =
        |c: [f32; 3], g_fg: &DiagGaussian, g_bg: &DiagGaussian, idx: usize| -> f32 {
            let mut d_fg = g_fg.dist(c);
            for m in &fg_anchor_models {
                d_fg = d_fg.min(m.dist(c));
            }
            let mut d_bg = g_bg.dist(c);
            for m in &bg_anchor_models {
                // Give user-clicked `-` exclusion color models crisp authority.
                d_bg = d_bg.min(m.dist(c) * 0.85);
            }
            let color_p = (d_bg / (d_fg + d_bg + 1e-4)).clamp(0.0, 1.0);
            if neg_pts.is_empty() {
                color_p
            } else {
                // When color alone is ambiguous between a `+` and `-` region, use Voronoi spatial bias.
                let ambig = (-((d_fg - d_bg).abs() * 0.55)).exp();
                let spatial_mod = spatial_neg_gate[idx]
                    * (1.0 - ambig * 0.75 + ambig * 0.75 * voronoi_fg_bias[idx]);
                (color_p * spatial_mod).clamp(0.0, 1.0)
            }
        };

    let mut prob = vec![0.0f32; n];
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = y * w + x;
            prob[idx] = eval_color_prob(rgb[idx], &global_fg, &global_bg, idx);
        }
    }

    // 3 GrabCut-style EM iterations while keeping `+`/`-` user anchor models pinned.
    let radius = (bw.min(bh) / 16).clamp(2, 5);
    let mut fg_w = vec![0.0f32; n];
    let mut bg_w = vec![0.0f32; n];

    for _ in 0..3 {
        fg_w.fill(0.0);
        bg_w.fill(0.0);
        for y in ry0..ry1 {
            for x in rx0..rx1 {
                let idx = y * w + x;
                let inside = x >= x0 && x < x1 && y >= y0 && y < y1;
                if inside {
                    let p = prob[idx];
                    fg_w[idx] = p * p;
                    bg_w[idx] = (1.0 - p) * (1.0 - p);
                } else {
                    bg_w[idx] = 1.0;
                }
            }
        }

        global_fg = DiagGaussian::from_weighted(rgb, &fg_w, min_var);
        global_bg = DiagGaussian::from_weighted(rgb, &bg_w, min_var);

        for y in y0..y1 {
            for x in x0..x1 {
                let idx = y * w + x;
                let color_p = eval_color_prob(rgb[idx], &global_fg, &global_bg, idx);
                prob[idx] = (0.38 * prob[idx] + 0.62 * color_p) * spatial_neg_gate[idx];
            }
        }

        prob = guided_filter(luma, &prob, w, h, radius, 0.002);

        if has_roi_clamp {
            for y in 0..h {
                let out_y = y + 1 < y0 || y > y1;
                for x in 0..w {
                    if out_y || x + 1 < x0 || x > x1 {
                        prob[y * w + x] = 0.0;
                    }
                }
            }
        }
    }

    // Connected-component gating from positive `+` points and brush strokes so disconnected
    // regions of similar color elsewhere in the frame are excluded.
    let has_pos_seeds = !pos_pts.is_empty() || !stroke_seed_pixels.is_empty();
    if has_pos_seeds {
        let mut reachable = vec![false; n];
        let mut queue = VecDeque::new();
        let neg_hard_r2 = (repulse_r * 0.65).powi(2);

        let is_hard_neg = |x: usize, y: usize| -> bool {
            let fx = x as f32;
            let fy = y as f32;
            neg_pts
                .iter()
                .any(|&(nx, ny)| (fx - nx).powi(2) + (fy - ny).powi(2) <= neg_hard_r2)
        };

        let mut push_seed = |sx: usize, sy: usize| {
            let x_lo = sx.saturating_sub(2);
            let y_lo = sy.saturating_sub(2);
            let x_hi = (sx + 3).min(w);
            let y_hi = (sy + 3).min(h);
            for y in y_lo..y_hi {
                for x in x_lo..x_hi {
                    let idx = y * w + x;
                    if !reachable[idx] && !is_hard_neg(x, y) {
                        reachable[idx] = true;
                        queue.push_back((x, y));
                    }
                }
            }
        };

        for &(px, py) in &pos_pts {
            push_seed(px.round() as usize, py.round() as usize);
        }
        for &(sx, sy) in &stroke_seed_pixels {
            push_seed(sx, sy);
        }

        while let Some((cx, cy)) = queue.pop_front() {
            for (nx, ny) in [
                (cx.wrapping_sub(1), cy),
                (cx + 1, cy),
                (cx, cy.wrapping_sub(1)),
                (cx, cy + 1),
            ] {
                if nx < w && ny < h {
                    let ni = ny * w + nx;
                    if !reachable[ni] && prob[ni] >= 0.30 && !is_hard_neg(nx, ny) {
                        reachable[ni] = true;
                        queue.push_back((nx, ny));
                    }
                }
            }
        }

        for i in 0..n {
            if !reachable[i] {
                prob[i] *= 0.04;
            }
        }
    }

    let ramped: Vec<f32> = prob
        .into_iter()
        .enumerate()
        .map(|(i, v)| smoothstep(0.24, 0.72, v) * spatial_neg_gate[i])
        .collect();
    let final_r = (bw.min(bh) / 24).clamp(1, 3);
    let mut refined = guided_filter(luma, &ramped, w, h, final_r, 0.0012);
    for i in 0..n {
        refined[i] *= spatial_neg_gate[i];
    }
    if has_roi_clamp {
        for y in 0..h {
            let out_y = y + 1 < y0 || y > y1;
            for x in 0..w {
                if out_y || x + 1 < x0 || x > x1 {
                    refined[y * w + x] = 0.0;
                }
            }
        }
    }
    refined
}

/// Converts sRGB `[0, 1]` to approximate YCbCr (`Y in 0..255`, `Cb/Cr in 0..255`) and soft skin probability.
#[inline]
fn skin_likelihood(rgb: [f32; 3]) -> f32 {
    let r = rgb[0] * 255.0;
    let g = rgb[1] * 255.0;
    let b = rgb[2] * 255.0;

    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    let cb = 128.0 - 0.168_736 * r - 0.331_264 * g + 0.5 * b;
    let cr = 128.0 + 0.5 * r - 0.418_688 * g - 0.081_312 * b;

    // Soft Gaussian around canonical skin chrominance cluster (Cb ~ 103, Cr ~ 152).
    let d_cb = (cb - 103.0) / 21.0;
    let d_cr = (cr - 152.0) / 19.0;
    let chroma_p = (-0.5 * (d_cb * d_cb + d_cr * d_cr)).exp();
    let luma_ok = smoothstep(28.0, 62.0, y) * (1.0 - smoothstep(240.0, 255.0, y));
    let warm_ok = smoothstep(-8.0, 14.0, r - b);

    (chroma_p * luma_ok * warm_ok).clamp(0.0, 1.0)
}

/// Shared offline portrait analysis context so multi-part batch retouching computes
/// skin likelihoods, face ellipse estimation, border background statistics, and local
/// luma contrast only once across all 10 [`PeopleMaskPart`] targets.
struct OfflinePortraitContext<'a> {
    rgb: &'a [[f32; 3]],
    luma: &'a [f32],
    w: usize,
    h: usize,
    skin_raw: Vec<f32>,
    fx: f32,
    fy: f32,
    rx: f32,
    ry: f32,
    bg_model: DiagGaussian,
    blur_luma: Vec<f32>,
}

impl<'a> OfflinePortraitContext<'a> {
    fn new(
        rgb: &'a [[f32; 3]],
        luma: &'a [f32],
        w: usize,
        h: usize,
        person_box_uv: Option<[f32; 4]>,
    ) -> Self {
        let n = w * h;
        let wf = w.max(1) as f32;
        let hf = h.max(1) as f32;

        let skin_raw: Vec<f32> = rgb.iter().map(|&c| skin_likelihood(c)).collect();

        let (fx, fy, rx, ry) = if let Some(b) = person_box_uv {
            let cx = 0.5 * (b[0] + b[2]);
            let cy = 0.5 * (b[1] + b[3]);
            let sx = ((b[2] - b[0]) * 0.58).clamp(0.05, 0.30);
            let sy = ((b[3] - b[1]) * 0.58).clamp(0.06, 0.34);
            (cx, cy, sx, sy)
        } else {
            let mut sum_w = 0.0f32;
            let mut sum_x = 0.0f32;
            let mut sum_y = 0.0f32;

            for y in 0..h {
                let v = (y as f32 + 0.5) / hf;
                if !(0.05..=0.68).contains(&v) {
                    continue;
                }
                for x in 0..w {
                    let u = (x as f32 + 0.5) / wf;
                    if !(0.15..=0.85).contains(&u) {
                        continue;
                    }
                    let sp = skin_raw[y * w + x];
                    if sp > 0.35 {
                        let wt = sp * sp;
                        sum_w += wt;
                        sum_x += u * wt;
                        sum_y += v * wt;
                    }
                }
            }

            if sum_w > (n as f32 * 0.008) {
                let cx = sum_x / sum_w;
                let cy = sum_y / sum_w;
                let mut var_x = 0.0f32;
                let mut var_y = 0.0f32;
                for y in 0..h {
                    let v = (y as f32 + 0.5) / hf;
                    if !(0.05..=0.68).contains(&v) {
                        continue;
                    }
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / wf;
                        if !(0.15..=0.85).contains(&u) {
                            continue;
                        }
                        let sp = skin_raw[y * w + x];
                        if sp > 0.35 {
                            let wt = sp * sp;
                            var_x += wt * (u - cx) * (u - cx);
                            var_y += wt * (v - cy) * (v - cy);
                        }
                    }
                }
                let sx = ((var_x / sum_w).sqrt() * 1.9).clamp(0.10, 0.28);
                let sy = ((var_y / sum_w).sqrt() * 1.9).clamp(0.12, 0.32);
                (cx, cy, sx, sy)
            } else {
                (0.50, 0.34, 0.18, 0.22)
            }
        };

        // Estimate average border background color to separate hair/clothes from backdrop.
        let mut border_samples = Vec::with_capacity(2 * (w + h));
        for x in 0..w {
            border_samples.push(rgb[x]);
            border_samples.push(rgb[(h - 1) * w + x]);
        }
        for y in 0..h {
            border_samples.push(rgb[y * w]);
            border_samples.push(rgb[y * w + (w - 1)]);
        }
        let bg_model = DiagGaussian::from_samples(&border_samples, 0.005);

        // Local luma contrast map for eyes, brows & hair texture cues.
        let blur_luma = box_blur(luma, w, h, (w.min(h) / 36).clamp(1, 4));

        Self {
            rgb,
            luma,
            w,
            h,
            skin_raw,
            fx,
            fy,
            rx,
            ry,
            bg_model,
            blur_luma,
        }
    }

    fn compute_part(&self, part: PeopleMaskPart) -> Vec<f32> {
        let w = self.w;
        let h = self.h;
        let n = w * h;
        let wf = w.max(1) as f32;
        let hf = h.max(1) as f32;
        let (fx, fy, rx, ry) = (self.fx, self.fy, self.rx, self.ry);
        let mut raw_mask = vec![0.0f32; n];

        match part {
            PeopleMaskPart::EntirePerson => {
                let torso_rx = (rx * 2.4).clamp(0.22, 0.48);
                for y in 0..h {
                    let v = (y as f32 + 0.5) / hf;
                    let dy_head = (v - (fy - ry * 0.10)) / (ry * 1.45);
                    let below_head = smoothstep(fy + ry * 0.35, fy + ry * 0.95, v);
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / wf;
                        let dx_head = (u - fx) / (rx * 1.45);
                        let head_p =
                            smoothstep(1.25, 0.60, (dx_head * dx_head + dy_head * dy_head).sqrt());
                        let torso_p = below_head
                            * smoothstep(torso_rx * 1.25, torso_rx * 0.55, (u - fx).abs());
                        let i = y * w + x;
                        let bg_contrast = 1.0 - (-self.bg_model.dist(self.rgb[i]) * 0.65).exp();
                        let fg_cue = self.skin_raw[i].max(bg_contrast);
                        raw_mask[i] =
                            (head_p.max(torso_p) * (0.25 + 0.75 * fg_cue)).clamp(0.0, 1.0);
                    }
                }
            }
            PeopleMaskPart::FaceSkin => {
                for y in 0..h {
                    let v = (y as f32 + 0.5) / hf;
                    let dy = (v - fy) / (ry * 1.35);
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / wf;
                        let dx = (u - fx) / (rx * 1.35);
                        let dist = (dx * dx + dy * dy).sqrt();
                        let face_prior = smoothstep(1.35, 0.65, dist);
                        let i = y * w + x;
                        raw_mask[i] = (self.skin_raw[i] * face_prior).clamp(0.0, 1.0);
                    }
                }
            }
            PeopleMaskPart::BodySkin => {
                for y in 0..h {
                    let v = (y as f32 + 0.5) / hf;
                    let dy = (v - fy) / (ry * 1.15);
                    let below_chin = smoothstep(fy + ry * 0.55, fy + ry * 1.05, v);
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / wf;
                        let dx = (u - fx) / (rx * 1.15);
                        let outside_face = smoothstep(0.95, 1.30, (dx * dx + dy * dy).sqrt());
                        let i = y * w + x;
                        raw_mask[i] = (self.skin_raw[i] * below_chin.max(outside_face * 0.85))
                            .clamp(0.0, 1.0);
                    }
                }
            }
            PeopleMaskPart::Eyebrows => {
                let brow_y = fy - ry * 0.36;
                let brow_lx = fx - rx * 0.36;
                let brow_rx = fx + rx * 0.36;
                let brow_rad_x = (rx * 0.34).max(0.032);
                let brow_rad_y = (ry * 0.12).max(0.018);

                for y in 0..h {
                    let v = (y as f32 + 0.5) / hf;
                    let dy = (v - brow_y) / brow_rad_y;
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / wf;
                        let dxl = (u - brow_lx) / brow_rad_x;
                        let dxr = (u - brow_rx) / brow_rad_x;
                        let lobe_l = (-0.5 * (dxl * dxl + dy * dy)).exp();
                        let lobe_r = (-0.5 * (dxr * dxr + dy * dy)).exp();
                        let brow_prior = lobe_l.max(lobe_r);

                        let i = y * w + x;
                        let dark_hair = smoothstep(0.58, 0.18, self.luma[i]);
                        let local_dark = smoothstep(0.02, 0.16, self.blur_luma[i] - self.luma[i]);
                        let non_skin = 1.0 - 0.70 * self.skin_raw[i];
                        let brow_cue = (0.45 * dark_hair + 0.35 * local_dark + 0.20 * non_skin)
                            .clamp(0.0, 1.0);
                        raw_mask[i] = (brow_prior * (0.20 + 0.80 * brow_cue)).clamp(0.0, 1.0);
                    }
                }
            }
            PeopleMaskPart::Eyes | PeopleMaskPart::EyeSclera | PeopleMaskPart::IrisPupil => {
                let eye_y = fy - ry * 0.16;
                let eye_lx = fx - rx * 0.36;
                let eye_rx = fx + rx * 0.36;
                let eye_rad_x = (rx * 0.30).max(0.03);
                let eye_rad_y = (ry * 0.18).max(0.025);

                for y in 0..h {
                    let v = (y as f32 + 0.5) / hf;
                    let dy = (v - eye_y) / eye_rad_y;
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / wf;
                        let dxl = (u - eye_lx) / eye_rad_x;
                        let dxr = (u - eye_rx) / eye_rad_x;
                        let lobe_l = (-0.5 * (dxl * dxl + dy * dy)).exp();
                        let lobe_r = (-0.5 * (dxr * dxr + dy * dy)).exp();
                        let eye_prior = lobe_l.max(lobe_r);

                        let i = y * w + x;
                        let [r, g, b] = self.rgb[i];
                        let chroma = r.max(g).max(b) - r.min(g).min(b);
                        let contrast =
                            ((self.luma[i] - self.blur_luma[i]).abs() * 6.0).clamp(0.0, 1.0);
                        let dark_iris = smoothstep(0.48, 0.14, self.luma[i]);
                        let bright_sclera = smoothstep(0.62, 0.88, self.luma[i])
                            * (1.0 - smoothstep(0.10, 0.26, chroma));
                        let non_skin = 1.0 - 0.65 * self.skin_raw[i];

                        raw_mask[i] = match part {
                            PeopleMaskPart::Eyes => {
                                let eye_cue =
                                    (0.45 * contrast + 0.35 * dark_iris + 0.20 * bright_sclera)
                                        .max(0.25 * non_skin);
                                (eye_prior * (0.35 + 0.65 * eye_cue)).clamp(0.0, 1.0)
                            }
                            PeopleMaskPart::EyeSclera => {
                                (eye_prior * bright_sclera * (0.35 + 0.65 * non_skin))
                                    .clamp(0.0, 1.0)
                            }
                            PeopleMaskPart::IrisPupil => {
                                let iris_cue = (0.60 * dark_iris + 0.40 * contrast)
                                    * (1.0 - 0.85 * bright_sclera);
                                (eye_prior * non_skin.max(0.35) * (0.20 + 0.80 * iris_cue))
                                    .clamp(0.0, 1.0)
                            }
                            _ => 0.0,
                        };
                    }
                }
            }
            PeopleMaskPart::Lips => {
                let lip_y = fy + ry * 0.42;
                let lip_rad_x = (rx * 0.42).max(0.035);
                let lip_rad_y = (ry * 0.18).max(0.025);

                for y in 0..h {
                    let v = (y as f32 + 0.5) / hf;
                    let dy = (v - lip_y) / lip_rad_y;
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / wf;
                        let dx = (u - fx) / lip_rad_x;
                        let lip_prior = (-0.5 * (dx * dx + dy * dy)).exp();

                        let i = y * w + x;
                        let [r, g, b] = self.rgb[i];
                        let chroma = r.max(g).max(b) - r.min(g).min(b);
                        let teeth_like = smoothstep(0.55, 0.78, self.luma[i])
                            * (1.0 - smoothstep(0.08, 0.20, r - g))
                            * (1.0 - smoothstep(0.22, 0.40, chroma));
                        // Elevated red-magenta chroma relative to green/blue, excluding teeth.
                        let redness = smoothstep(0.04, 0.24, r - 0.5 * (g + b))
                            * smoothstep(0.02, 0.18, r - g);
                        raw_mask[i] =
                            (lip_prior * (0.25 + 0.75 * redness) * (1.0 - 0.90 * teeth_like))
                                .clamp(0.0, 1.0);
                    }
                }
            }
            PeopleMaskPart::Teeth => {
                let mouth_y = fy + ry * 0.42;
                let mouth_rad_x = (rx * 0.38).max(0.032);
                let mouth_rad_y = (ry * 0.18).max(0.025);

                for y in 0..h {
                    let v = (y as f32 + 0.5) / hf;
                    let dy = (v - mouth_y) / mouth_rad_y;
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / wf;
                        let dx = (u - fx) / mouth_rad_x;
                        let mouth_prior = (-0.5 * (dx * dx + dy * dy)).exp();

                        let i = y * w + x;
                        let [r, g, b] = self.rgb[i];
                        let chroma = r.max(g).max(b) - r.min(g).min(b);
                        // Teeth are bright & neutral-to-ivory (low r - g and low chroma),
                        // strictly excluding both red lips and warm skin (high r - g).
                        let bright_enamel = smoothstep(0.56, 0.80, self.luma[i]);
                        let not_red_or_skin = 1.0 - smoothstep(0.06, 0.16, r - g);
                        let low_chroma = 1.0 - smoothstep(0.18, 0.34, chroma);
                        raw_mask[i] = (mouth_prior * bright_enamel * not_red_or_skin * low_chroma)
                            .clamp(0.0, 1.0);
                    }
                }
            }
            PeopleMaskPart::Hair => {
                let crown_y = (fy - ry * 0.32).max(0.05);
                for y in 0..h {
                    let v = (y as f32 + 0.5) / hf;
                    let dy_crown = (v - crown_y) / (ry * 1.35);
                    let dy_face = (v - fy) / (ry * 0.92);
                    let upper_band = smoothstep(fy + ry * 0.85, fy - ry * 0.15, v);
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / wf;
                        let dx_crown = (u - fx) / (rx * 1.55);
                        let dx_face = (u - fx) / (rx * 0.88);
                        let in_head_halo = smoothstep(
                            1.30,
                            0.55,
                            (dx_crown * dx_crown + dy_crown * dy_crown).sqrt(),
                        );
                        let out_face_core =
                            smoothstep(0.70, 1.10, (dx_face * dx_face + dy_face * dy_face).sqrt());

                        let i = y * w + x;
                        let non_skin = 1.0 - smoothstep(0.35, 0.75, self.skin_raw[i]);
                        let bg_contrast = 1.0 - (-self.bg_model.dist(self.rgb[i]) * 0.55).exp();
                        let dark_or_textured = smoothstep(0.55, 0.15, self.luma[i])
                            .max(((self.luma[i] - self.blur_luma[i]).abs() * 5.0).clamp(0.0, 1.0));
                        let hair_cue =
                            (0.55 * bg_contrast + 0.45 * dark_or_textured).clamp(0.0, 1.0);
                        raw_mask[i] = (in_head_halo
                            * out_face_core
                            * upper_band
                            * non_skin
                            * (0.35 + 0.65 * hair_cue))
                            .clamp(0.0, 1.0);
                    }
                }
            }
            PeopleMaskPart::FacialHair => {
                let chin_y = fy + ry * 0.60;
                let lip_y = fy + ry * 0.42;
                let beard_rx = (rx * 0.95).max(0.05);
                let beard_ry = (ry * 0.48).max(0.04);
                let lip_rx = (rx * 0.42).max(0.032);
                let lip_ry = (ry * 0.16).max(0.02);

                for y in 0..h {
                    let v = (y as f32 + 0.5) / hf;
                    let dy = (v - chin_y) / beard_ry;
                    let dy_lip = (v - lip_y) / lip_ry;
                    let below_nose = smoothstep(fy + ry * 0.12, fy + ry * 0.28, v);
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / wf;
                        let dx = (u - fx) / beard_rx;
                        let dx_lip = (u - fx) / lip_rx;
                        let chin_prior = (-0.5 * (dx * dx + dy * dy)).exp() * below_nose;
                        let not_lip_zone = 1.0 - (-0.5 * (dx_lip * dx_lip + dy_lip * dy_lip)).exp();
                        let i = y * w + x;
                        let [r, g, _b] = self.rgb[i];
                        let dark_hair = smoothstep(0.55, 0.16, self.luma[i]);
                        let tex = ((self.luma[i] - self.blur_luma[i]).abs() * 7.0).clamp(0.0, 1.0);
                        let non_skin = 1.0 - 0.65 * self.skin_raw[i];
                        let not_red_lip = 1.0 - smoothstep(0.14, 0.28, r - g);
                        let cue = (0.48 * dark_hair + 0.30 * non_skin + 0.22 * tex).clamp(0.0, 1.0);
                        raw_mask[i] = (chin_prior * not_lip_zone.max(0.15) * not_red_lip * cue)
                            .clamp(0.0, 1.0);
                    }
                }
            }
            PeopleMaskPart::Clothes => {
                let torso_top = (fy + ry * 0.80).clamp(0.25, 0.85);
                let torso_rx = (rx * 2.4).clamp(0.24, 0.48);
                for y in 0..h {
                    let v = (y as f32 + 0.5) / hf;
                    let lower_prior = smoothstep(torso_top - 0.06, torso_top + 0.12, v);
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / wf;
                        let horiz_prior =
                            smoothstep(torso_rx * 1.25, torso_rx * 0.55, (u - fx).abs());
                        let i = y * w + x;
                        let non_skin = 1.0 - smoothstep(0.35, 0.75, self.skin_raw[i]);
                        let bg_contrast = 1.0 - (-self.bg_model.dist(self.rgb[i]) * 0.55).exp();
                        raw_mask[i] =
                            (lower_prior * horiz_prior * non_skin * (0.30 + 0.70 * bg_contrast))
                                .clamp(0.0, 1.0);
                    }
                }
            }
        }

        let radius = match part {
            PeopleMaskPart::EyeSclera | PeopleMaskPart::IrisPupil | PeopleMaskPart::Teeth => {
                (w.min(h) / 112).clamp(1, 2)
            }
            PeopleMaskPart::Eyes | PeopleMaskPart::Eyebrows | PeopleMaskPart::Lips => {
                (w.min(h) / 64).clamp(1, 3)
            }
            _ => (w.min(h) / 42).clamp(2, 5),
        };
        guided_filter(self.luma, &raw_mask, w, h, radius, 0.0025)
    }
}
