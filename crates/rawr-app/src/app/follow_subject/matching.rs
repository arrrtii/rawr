//! Face detection enrichment (reusing existing People/Develop face hints),
//! anti-mixup identity matching via `rawr_ai::burst::{match_faces, align_face}`,
//! and eye/face anchor computation.

use super::eyes::{compute_descriptor_16, detect_eyes_in_face, face_thumb_rgba};
use super::types::{
    AnchorMode, CandidateChoice, ExistingFaceHint, FrameFace, MAX_FACES_PER_FRAME, MatchMethod,
    MatchState,
};
use crate::app::color_proof::rgba8_to_rgb8;
use crate::i18n::tr;
use image::RgbaImage;
use rawr_ai::burst::{Expression, Patch, align_face, detail_sharpness, match_faces};
use rawr_ai::{DetectedFace, DetectedPerson, ModelManager, detect_faces_with_models};

const FACE_THUMB_DIM: u32 = 48;

/// Outcome of matching one candidate frame against the selected reference subject.
pub(super) struct SubjectMatchOutput {
    pub state: MatchState,
    pub aligned_patch: Option<Patch>,
    pub sharpness: Option<f32>,
    pub expression: Option<Expression>,
    pub blink_likely: bool,
}

pub(super) fn box_center([u0, v0, u1, v1]: [f32; 4]) -> [f32; 2] {
    [0.5 * (u0 + u1), 0.5 * (v0 + v1)]
}

pub(super) fn box_size([u0, v0, u1, v1]: [f32; 4]) -> [f32; 2] {
    [(u1 - u0).max(1e-4), (v1 - v0).max(1e-4)]
}

pub(super) fn box_iou(a: [f32; 4], b: [f32; 4]) -> f32 {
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

fn valid_face_box(box_uv: [f32; 4], w: u32, h: u32) -> bool {
    let [u0, v0, u1, v1] = box_uv;
    u0.is_finite()
        && v0.is_finite()
        && u1.is_finite()
        && v1.is_finite()
        && u0 >= 0.0
        && v0 >= 0.0
        && u1 <= 1.0
        && v1 <= 1.0
        && (u1 - u0) * w as f32 >= 12.0
        && (v1 - v0) * h as f32 >= 12.0
}

/// Detects faces in `frame` using `rawr_ai::detect_faces_with_models`, merges valid
/// existing face hints from People/Develop scans, and localizes eyes and expression cues.
pub(super) fn detect_and_enrich_faces(
    frame: &RgbaImage,
    models: &ModelManager,
    hints: &[ExistingFaceHint],
    geometry_neutral: bool,
) -> (Vec<FrameFace>, &'static str, bool) {
    let w = frame.width();
    let h = frame.height();
    if w < 16 || h < 16 {
        return (Vec::new(), "Built-in Heuristic", false);
    }
    let rgb8 = rgba8_to_rgb8(frame.as_raw());
    let (mut detected, engine) = detect_faces_with_models(&rgb8, w, h, models);
    detected.retain(|f| valid_face_box(f.box_uv, w, h));

    let mut cluster_ids: Vec<Option<usize>> = vec![None; detected.len()];

    // Merge existing detected face hints (from People clusters or Develop portrait scan).
    for hint in hints {
        if !hint.from_developed && !geometry_neutral {
            continue;
        }
        if !valid_face_box(hint.box_uv, w, h) {
            continue;
        }
        if let Some((idx, _)) = detected
            .iter()
            .enumerate()
            .map(|(i, f)| (i, box_iou(f.box_uv, hint.box_uv)))
            .filter(|&(_, iou)| iou >= 0.35)
            .max_by(|a, b| a.1.total_cmp(&b.1))
        {
            if cluster_ids[idx].is_none() {
                cluster_ids[idx] = hint.cluster_id;
            }
            continue;
        }
        let embedding = compute_descriptor_16(frame, hint.box_uv);
        let probe_person = DetectedPerson {
            index: detected.len(),
            face_box_uv: hint.box_uv,
            confidence: 0.85,
            thumb_w: 0,
            thumb_h: 0,
            thumb_rgba8: Vec::new(),
        };
        let neural_embedding =
            rawr_ai::object_people::portrait_descriptor(&rgb8, w, h, &probe_person, models)
                .ok()
                .flatten();
        detected.push(DetectedFace {
            box_uv: hint.box_uv,
            embedding,
            neural_embedding,
        });
        cluster_ids.push(hint.cluster_id);
    }

    let mut combined: Vec<(DetectedFace, Option<usize>)> =
        detected.into_iter().zip(cluster_ids).collect();
    combined.sort_by(|(a, _), (b, _)| {
        let ca = box_center(a.box_uv);
        let cb = box_center(b.box_uv);
        ca[0]
            .total_cmp(&cb[0])
            .then_with(|| ca[1].total_cmp(&cb[1]))
    });
    combined.truncate(MAX_FACES_PER_FRAME);

    let mut has_sface = false;
    let faces = combined
        .into_iter()
        .map(|(face, cluster_id)| {
            if face.neural_embedding.is_some() {
                has_sface = true;
            }
            let (eyes, expression) = detect_eyes_in_face(frame, face.box_uv);
            let (thumb_w, thumb_h, thumb_rgba) =
                face_thumb_rgba(frame, face.box_uv, FACE_THUMB_DIM);
            FrameFace {
                detected: face,
                eyes,
                expression,
                cluster_id,
                thumb_w,
                thumb_h,
                thumb_rgba,
            }
        })
        .collect();

    (faces, engine, has_sface)
}

/// Computes the normalized anchor UV and feature span `[w, h]` for a face and anchor mode.
pub(super) fn anchor_for_face(face: &FrameFace, mode: AnchorMode) -> ([f32; 2], [f32; 2]) {
    let [bw, bh] = box_size(face.detected.box_uv);
    match mode {
        AnchorMode::BothEyes => {
            let eye_span = (face.eyes.inter_ocular_norm * 1.45).clamp(bw * 0.45, bw * 1.10);
            (face.eyes.center_uv, [eye_span, bh * 0.48])
        }
        AnchorMode::LeftEye => (face.eyes.left_uv, [bw * 0.42, bh * 0.34]),
        AnchorMode::RightEye => (face.eyes.right_uv, [bw * 0.42, bh * 0.34]),
        AnchorMode::Face => (box_center(face.detected.box_uv), [bw, bh]),
        AnchorMode::CustomDetail {
            ref_uv,
            half_extent_uv,
        } => (ref_uv, [half_extent_uv[0] * 2.0, half_extent_uv[1] * 2.0]),
    }
}

/// Computes face/eye sharpness for a given face and anchor mode.
pub(super) fn face_sharpness_for_mode(
    frame: &RgbaImage,
    face: &FrameFace,
    mode: AnchorMode,
) -> f32 {
    let [bw, bh] = box_size(face.detected.box_uv);
    match mode {
        AnchorMode::BothEyes => face.eyes.eye_sharpness,
        AnchorMode::LeftEye => {
            let box_uv = centered_box(face.eyes.left_uv, bw * 0.22, bh * 0.16);
            detail_sharpness(frame, box_uv).unwrap_or(face.eyes.eye_sharpness)
        }
        AnchorMode::RightEye => {
            let box_uv = centered_box(face.eyes.right_uv, bw * 0.22, bh * 0.16);
            detail_sharpness(frame, box_uv).unwrap_or(face.eyes.eye_sharpness)
        }
        AnchorMode::Face => {
            detail_sharpness(frame, face.detected.box_uv).unwrap_or(face.expression.sharpness)
        }
        AnchorMode::CustomDetail {
            ref_uv,
            half_extent_uv,
        } => {
            let box_uv = centered_box(ref_uv, half_extent_uv[0], half_extent_uv[1]);
            detail_sharpness(frame, box_uv).unwrap_or(0.0)
        }
    }
}

fn centered_box(center: [f32; 2], half_w: f32, half_h: f32) -> [f32; 4] {
    let hw = half_w.clamp(0.008, 0.45);
    let hh = half_h.clamp(0.008, 0.45);
    let u0 = (center[0] - hw).clamp(0.0, 0.98);
    let v0 = (center[1] - hh).clamp(0.0, 0.98);
    let u1 = (center[0] + hw).clamp(u0 + 0.01, 1.0);
    let v1 = (center[1] + hh).clamp(v0 + 0.01, 1.0);
    [u0, v0, u1, v1]
}

fn cosine(a: &[f32], b: &[f32]) -> Option<f32> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-8 {
        return None;
    }
    let sim = dot / denom;
    sim.is_finite().then_some(sim.clamp(-1.0, 1.0))
}

#[derive(Clone, Copy)]
struct PairScore {
    score: f32,
    raw_sim: f32,
    neural: bool,
    burst_agreed: bool,
}

fn pair_affinity(a: &FrameFace, b: &FrameFace, burst_agreed: bool) -> Option<PairScore> {
    let ca = box_center(a.detected.box_uv);
    let cb = box_center(b.detected.box_uv);
    let [aw, ah] = box_size(a.detected.box_uv);
    let [bw, bh] = box_size(b.detected.box_uv);
    let scale_diff = ((bw / aw).ln().abs() + (bh / ah).ln().abs()) * 0.5;
    let dist = (ca[0] - cb[0]).hypot(ca[1] - cb[1]) / aw.max(ah).max(0.02);
    let same_cluster = a.cluster_id.is_some() && a.cluster_id == b.cluster_id;

    match (&a.detected.neural_embedding, &b.detected.neural_embedding) {
        (Some(na), Some(nb)) => {
            let sim = cosine(na, nb)?;
            if scale_diff > 0.85 {
                return None;
            }
            let bonus =
                if same_cluster { 0.03 } else { 0.0 } + if burst_agreed { 0.02 } else { 0.0 };
            let score = (sim - 0.06 * scale_diff + bonus).clamp(-1.0, 1.0);
            Some(PairScore {
                score,
                raw_sim: sim,
                neural: true,
                burst_agreed,
            })
        }
        _ => {
            let sim = cosine(&a.detected.embedding, &b.detected.embedding)?;
            if scale_diff > 0.65 {
                return None;
            }
            let bonus =
                if same_cluster { 0.05 } else { 0.0 } + if burst_agreed { 0.04 } else { 0.0 };
            let score = (sim - 0.14 * dist.min(2.5) - 0.22 * scale_diff + bonus).clamp(-1.0, 1.0);
            Some(PairScore {
                score,
                raw_sim: sim,
                neural: false,
                burst_agreed,
            })
        }
    }
}

/// Estimates scale ratio between aligned donor and reference around `ref_uv` using `Patch::map`.
pub(super) fn patch_scale_ratio(
    patch: &Patch,
    ref_dims: [u32; 2],
    dst_dims: [u32; 2],
    ref_uv: [f32; 2],
) -> f32 {
    let eps = 0.01f32;
    let p0 = patch.map(ref_uv);
    let px = patch.map([ref_uv[0] + eps, ref_uv[1]]);
    let py = patch.map([ref_uv[0], ref_uv[1] + eps]);
    let jxx = (px[0] - p0[0]) / eps;
    let jyx = (px[1] - p0[1]) / eps;
    let jxy = (py[0] - p0[0]) / eps;
    let jyy = (py[1] - p0[1]) / eps;
    let det = (jxx * jyy - jxy * jyx).abs();
    let area_ratio = (dst_dims[0].max(1) as f32 * dst_dims[1].max(1) as f32)
        / (ref_dims[0].max(1) as f32 * ref_dims[1].max(1) as f32);
    let ratio = (det * area_ratio).sqrt();
    if ratio.is_finite() && ratio > 0.05 {
        ratio.clamp(0.4, 2.5)
    } else {
        1.0
    }
}

/// Runs `rawr_ai::burst::align_face` and verifies the registered center agrees with `target_box`
/// so repetitive facial textures never produce a false periodic lock.
pub(super) fn verified_face_patch(
    ref_img: &RgbaImage,
    target_img: &RgbaImage,
    ref_box: [f32; 4],
    target_box: [f32; 4],
) -> Option<Patch> {
    let patch = align_face(ref_img, target_img, ref_box, target_box)?;
    if patch.quality < 0.15 {
        return None;
    }
    let projected = patch.map(box_center(ref_box));
    let target_c = box_center(target_box);
    let [tw, th] = box_size(target_box);
    let err = (projected[0] - target_c[0]).hypot(projected[1] - target_c[1]);
    if err > tw.max(th) * 0.35 + 0.02 {
        return None;
    }
    Some(patch)
}

/// Resolves the anchor UV on `target_face` combining eye localization with `align_face` patch.
/// When a subject blinks in the candidate frame, `align_face` locks onto rigid facial
/// features (cheeks/nose/forehead) and projects the reference eye anchor accurately.
pub(super) fn resolve_face_anchor_with_patch(
    ref_face: &FrameFace,
    target_face: &FrameFace,
    anchor_mode: AnchorMode,
    patch: Option<&Patch>,
) -> ([f32; 2], [f32; 2]) {
    let (ref_anchor, _) = anchor_for_face(ref_face, anchor_mode);
    let (target_anchor, target_feature) = anchor_for_face(target_face, anchor_mode);
    let Some(patch) = patch else {
        return (target_anchor, target_feature);
    };
    let projected = patch.map(ref_anchor);
    if !(0.0..=1.0).contains(&projected[0]) || !(0.0..=1.0).contains(&projected[1]) {
        return (target_anchor, target_feature);
    }
    let [tw, th] = box_size(target_face.detected.box_uv);
    let max_drift = tw.max(th) * 0.22;

    match anchor_mode {
        AnchorMode::Face => (projected, target_feature),
        AnchorMode::BothEyes => {
            if !target_face.eyes.estimated_fallback
                && !target_face.eyes.blink_likely
                && (target_anchor[0] - projected[0]).hypot(target_anchor[1] - projected[1])
                    <= max_drift
            {
                // Slight blend keeps lock directly on localized irises while avoiding jitter.
                (
                    [
                        0.75 * target_anchor[0] + 0.25 * projected[0],
                        0.75 * target_anchor[1] + 0.25 * projected[1],
                    ],
                    target_feature,
                )
            } else {
                (projected, target_feature)
            }
        }
        AnchorMode::LeftEye => {
            if target_face.eyes.left_conf >= 0.25
                && !target_face.eyes.blink_likely
                && (target_anchor[0] - projected[0]).hypot(target_anchor[1] - projected[1])
                    <= max_drift
            {
                (
                    [
                        0.80 * target_anchor[0] + 0.20 * projected[0],
                        0.80 * target_anchor[1] + 0.20 * projected[1],
                    ],
                    target_feature,
                )
            } else {
                (projected, target_feature)
            }
        }
        AnchorMode::RightEye => {
            if target_face.eyes.right_conf >= 0.25
                && !target_face.eyes.blink_likely
                && (target_anchor[0] - projected[0]).hypot(target_anchor[1] - projected[1])
                    <= max_drift
            {
                (
                    [
                        0.80 * target_anchor[0] + 0.20 * projected[0],
                        0.80 * target_anchor[1] + 0.20 * projected[1],
                    ],
                    target_feature,
                )
            } else {
                (projected, target_feature)
            }
        }
        AnchorMode::CustomDetail { .. } => (projected, target_feature),
    }
}

/// Matches the selected reference face against all faces in `target_faces`, enforcing
/// reciprocal uniqueness and confidence margins to avoid identity mixups.
pub(super) fn match_subject_frame(
    ref_img: &RgbaImage,
    target_img: &RgbaImage,
    ref_faces: &[FrameFace],
    target_faces: &[FrameFace],
    subject_idx: usize,
    anchor_mode: AnchorMode,
) -> SubjectMatchOutput {
    let Some(ref_face) = ref_faces.get(subject_idx) else {
        return SubjectMatchOutput {
            state: MatchState::Missing {
                reason: tr("No face selected on the reference frame.").to_owned(),
            },
            aligned_patch: None,
            sharpness: None,
            expression: None,
            blink_likely: false,
        };
    };
    if target_faces.is_empty() {
        return SubjectMatchOutput {
            state: MatchState::Missing {
                reason: tr("No faces detected in this frame.").to_owned(),
            },
            aligned_patch: None,
            sharpness: None,
            expression: None,
            blink_likely: false,
        };
    }

    let ref_det: Vec<DetectedFace> = ref_faces.iter().map(|f| f.detected.clone()).collect();
    let tgt_det: Vec<DetectedFace> = target_faces.iter().map(|f| f.detected.clone()).collect();
    let burst_pairs = match_faces(&ref_det, &tgt_det);

    let matrix: Vec<Vec<Option<PairScore>>> = ref_faces
        .iter()
        .enumerate()
        .map(|(i, rf)| {
            target_faces
                .iter()
                .enumerate()
                .map(|(j, tf)| {
                    let agreed = burst_pairs.contains(&(i, j));
                    pair_affinity(rf, tf, agreed)
                })
                .collect()
        })
        .collect();

    let row = &matrix[subject_idx];
    let mut ranked: Vec<(usize, PairScore)> = row
        .iter()
        .enumerate()
        .filter_map(|(j, opt)| opt.map(|p| (j, p)))
        .collect();
    ranked.sort_by(|a, b| b.1.score.total_cmp(&a.1.score));

    let make_candidates = |ranked: &[(usize, PairScore)]| -> Vec<CandidateChoice> {
        ranked
            .iter()
            .take(4)
            .map(|&(j, p)| {
                let (anchor_uv, _) = anchor_for_face(&target_faces[j], anchor_mode);
                CandidateChoice {
                    label: tr_format!("Face {0}", j + 1),
                    anchor_uv,
                    box_uv: Some(target_faces[j].detected.box_uv),
                    face_idx: Some(j),
                    score: p.score.clamp(0.0, 1.0),
                }
            })
            .collect()
    };

    let Some(&(best_j, best)) = ranked.first() else {
        return SubjectMatchOutput {
            state: MatchState::Missing {
                reason: tr("No matching face scale or appearance found.").to_owned(),
            },
            aligned_patch: None,
            sharpness: None,
            expression: None,
            blink_likely: false,
        };
    };

    let second_score = ranked.get(1).map_or(-1.0, |(_, p)| p.score);
    let multi_person = ref_faces.len() > 1 || target_faces.len() > 1;
    let margin = if best.neural {
        if multi_person { 0.065 } else { 0.045 }
    } else if multi_person {
        0.075
    } else {
        0.05
    };

    // A positional bonus can separate two nearly identical descriptors when
    // people exchange places. Require an appearance margin in both directions.
    let appearance_tie = !best.neural
        && ranked
            .iter()
            .skip(1)
            .any(|(_, p)| !p.neural && p.raw_sim + 0.045 >= best.raw_sim);
    let claimed_by_other = matrix.iter().enumerate().any(|(other_i, other_row)| {
        other_i != subject_idx
            && other_row[best_j].is_some_and(|p| {
                p.score + margin >= best.score
                    || (!best.neural && !p.neural && p.raw_sim + 0.045 >= best.raw_sim)
            })
    });

    let patch = verified_face_patch(
        ref_img,
        target_img,
        ref_face.detected.box_uv,
        target_faces[best_j].detected.box_uv,
    );

    let confident = if best.neural {
        let min_sim = if best.burst_agreed { 0.36 } else { 0.40 };
        best.raw_sim >= min_sim && (best.score - second_score) >= margin && !claimed_by_other
    } else if multi_person {
        // Without neural SFace in a group photo, enforce strict descriptor + margin + visual check.
        let visual_ok = best.burst_agreed || patch.as_ref().is_some_and(|p| p.quality >= 0.35);
        best.raw_sim >= 0.82
            && best.score >= 0.72
            && !appearance_tie
            && (best.score - second_score) >= margin
            && !claimed_by_other
            && visual_ok
    } else {
        // Single-person shot without SFace: still reject unrelated faces.
        let strong_desc = best.raw_sim >= 0.72;
        let visual_confirm =
            best.raw_sim >= 0.62 && patch.as_ref().is_some_and(|p| p.quality >= 0.30);
        (strong_desc || visual_confirm || best.burst_agreed) && !claimed_by_other
    };

    if confident {
        let target_face = &target_faces[best_j];
        let (anchor_uv, feature_uv) =
            resolve_face_anchor_with_patch(ref_face, target_face, anchor_mode, patch.as_ref());
        let scale_ratio = if let Some(ref p) = patch {
            patch_scale_ratio(
                p,
                [ref_img.width(), ref_img.height()],
                [target_img.width(), target_img.height()],
                box_center(ref_face.detected.box_uv),
            )
        } else {
            let [rw, rh] = box_size(ref_face.detected.box_uv);
            let [tw, th] = box_size(target_face.detected.box_uv);
            ((tw * th) / (rw * rh).max(1e-6)).sqrt().clamp(0.4, 2.5)
        };
        let confidence = if best.neural {
            ((best.raw_sim - 0.25) / 0.55).clamp(0.35, 0.99)
        } else {
            best.raw_sim.clamp(0.35, 0.95)
        };
        let method = if best.neural {
            MatchMethod::NeuralSface
        } else {
            MatchMethod::HeuristicAligned
        };
        let sharpness = Some(face_sharpness_for_mode(
            target_img,
            target_face,
            anchor_mode,
        ));
        return SubjectMatchOutput {
            state: MatchState::Matched {
                anchor_uv,
                feature_uv,
                face_idx: Some(best_j),
                confidence,
                scale_ratio,
                method,
            },
            aligned_patch: patch,
            sharpness,
            expression: Some(target_face.expression),
            blink_likely: target_face.eyes.blink_likely,
        };
    }

    // Distinguish Ambiguous (plausible candidates worth 1-click confirmation) from Missing.
    let plausible = if best.neural {
        best.raw_sim >= 0.26
    } else {
        best.raw_sim >= 0.52 || (multi_person && !ranked.is_empty())
    };

    if plausible {
        let reason = if claimed_by_other {
            tr("Multiple people in the reference compete for this face — choose manually to avoid an identity mixup.")
                .to_owned()
        } else if appearance_tie || (ranked.len() > 1 && (best.score - second_score) < margin) {
            if !best.neural && multi_person {
                tr("Multiple faces are close in appearance (install SFace for neural identity matching) — pick the right person.")
                    .to_owned()
            } else {
                tr("Ambiguous face match — pick the matching person below.").to_owned()
            }
        } else {
            tr("Low-confidence face match — confirm the person or place the anchor manually.")
                .to_owned()
        };
        let candidates = make_candidates(&ranked);
        SubjectMatchOutput {
            state: MatchState::Ambiguous { candidates, reason },
            aligned_patch: None,
            sharpness: None,
            expression: None,
            blink_likely: false,
        }
    } else {
        SubjectMatchOutput {
            state: MatchState::Missing {
                reason: tr("Subject face not found in this frame.").to_owned(),
            },
            aligned_patch: None,
            sharpness: None,
            expression: None,
            blink_likely: false,
        }
    }
}
