use crate::culling::detect_faces_with_models;
use crate::inpaint::{InpaintResult, inpaint_object_removal};
use crate::masks::{
    AiMaskTarget, box_blur, compute_target_dims, generate_semantic_mask_with_models, smoothstep,
};
use crate::models::ModelManager;
use rayon::prelude::*;
use std::collections::VecDeque;

const BYSTANDER_ANALYSIS_MAX_DIM: u32 = 640;
const BYSTANDER_MASK_DIM: u32 = 256;

/// Output mask and detection summary for automatic background bystander removal.
#[derive(Debug, Clone)]
pub struct BackgroundPeopleMask {
    pub width: u32,
    pub height: u32,
    /// Row-major `width * height` removal mask (`0` = keep, `255` = remove bystander).
    pub mask_r8: Vec<u8>,
    pub bystander_count: usize,
    pub engine_label: String,
}

/// Detects background bystanders in an sRGB `RGBA16` image while protecting the main
/// foreground subject(s), returning a feathered `256x256` `R8` removal mask.
pub fn detect_background_people_mask(
    rgba16_srgb: &[u16],
    width: u32,
    height: u32,
    models: &ModelManager,
) -> BackgroundPeopleMask {
    let mask_w = BYSTANDER_MASK_DIM as usize;
    let mask_h = BYSTANDER_MASK_DIM as usize;
    let expected_len = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);

    if width == 0 || height == 0 || rgba16_srgb.len() < expected_len {
        return BackgroundPeopleMask {
            width: BYSTANDER_MASK_DIM,
            height: BYSTANDER_MASK_DIM,
            mask_r8: vec![0u8; mask_w * mask_h],
            bystander_count: 0,
            engine_label: "Background People (Empty Input)".to_owned(),
        };
    }

    // 1. Downscale RGBA16 sRGB to a clean RGB8 analysis frame (max 640px) and detect faces.
    let (sw, sh) = compute_target_dims(width, height, BYSTANDER_ANALYSIS_MAX_DIM);
    let rgb8 = downsample_rgba16_to_rgb8(rgba16_srgb, width as usize, height as usize, sw, sh);
    let (faces, face_engine) = detect_faces_with_models(&rgb8, sw as u32, sh as u32, models);

    // 2. Generate foreground subject mask (256px max edge, aspect-preserving).
    let subject_mask = generate_semantic_mask_with_models(
        rgba16_srgb,
        width,
        height,
        AiMaskTarget::Subject,
        BYSTANDER_MASK_DIM,
        models,
    );

    let engine_label = format!(
        "Background People ({face_engine} + {})",
        subject_mask.engine_label
    );

    if faces.is_empty() {
        return BackgroundPeopleMask {
            width: BYSTANDER_MASK_DIM,
            height: BYSTANDER_MASK_DIM,
            mask_r8: vec![0u8; mask_w * mask_h],
            bystander_count: 0,
            engine_label,
        };
    }

    // 3. Classify faces into background bystanders vs main foreground subject(s).
    let face_metrics: Vec<([f32; 4], f32, f32, f32)> = faces
        .iter()
        .map(|face| {
            let b = sanitize_box_uv(face.box_uv);
            let area = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
            let subj_alpha = sample_box_subject_alpha(
                &subject_mask.alpha_r8,
                subject_mask.width as usize,
                subject_mask.height as usize,
                b,
            );
            let cu = 0.5 * (b[0] + b[2]);
            let cv = 0.5 * (b[1] + b[3]);
            let dist_center = ((cu - 0.5).powi(2) + (cv - 0.5).powi(2)).sqrt();
            (b, area, subj_alpha, dist_center)
        })
        .collect();

    let mut bystander_boxes = Vec::new();
    let mut main_subject_boxes = Vec::new();

    if face_metrics.len() >= 2 {
        let max_area = face_metrics
            .iter()
            .map(|(_, area, _, _)| *area)
            .fold(0.0f32, f32::max);

        for &(box_uv, area, subj_alpha, dist_center) in &face_metrics {
            let is_much_smaller = max_area > 0.0 && area < 0.45 * max_area;
            let is_outside_main_subject = subj_alpha < 90.0 && dist_center > 0.22;
            if is_much_smaller || is_outside_main_subject {
                bystander_boxes.push(box_uv);
            } else {
                main_subject_boxes.push(box_uv);
            }
        }
    } else if let Some(&(box_uv, area, subj_alpha, _)) = face_metrics.first() {
        if area < 0.008 && subj_alpha < 80.0 {
            bystander_boxes.push(box_uv);
        } else {
            main_subject_boxes.push(box_uv);
        }
    }

    let bystander_count = bystander_boxes.len();
    if bystander_count == 0 {
        return BackgroundPeopleMask {
            width: BYSTANDER_MASK_DIM,
            height: BYSTANDER_MASK_DIM,
            mask_r8: vec![0u8; mask_w * mask_h],
            bystander_count: 0,
            engine_label,
        };
    }

    // 4. Resample subject alpha onto the 256x256 output grid and identify protected
    // foreground subject pixels so we NEVER paint over the main subject while allowing
    // disconnected bystander blobs (which saliency/human models may also mark) to be removed.
    let subj_grid = resample_alpha_u8_to_grid(
        &subject_mask.alpha_r8,
        subject_mask.width as usize,
        subject_mask.height as usize,
        mask_w,
        mask_h,
    );
    let protected_subject = build_protected_subject_map(
        &subj_grid,
        mask_w,
        mask_h,
        &main_subject_boxes,
        &bystander_boxes,
    );

    // Paint realistic head-and-torso silhouettes for each bystander.
    let mut raw_sil = vec![0.0f32; mask_w * mask_h];
    for &b in &bystander_boxes {
        paint_head_and_torso_silhouette(&mut raw_sil, mask_w, mask_h, b);
    }

    // Smooth feathered borders before clipping against protected foreground subject pixels.
    let feathered = box_blur(&raw_sil, mask_w, mask_h, 3);

    let mut mask_r8 = vec![0u8; mask_w * mask_h];
    for i in 0..(mask_w * mask_h) {
        let mut a = raw_sil[i].max(feathered[i]).clamp(0.0, 1.0);
        if a <= 1e-4 {
            continue;
        }
        let prot_alpha = protected_subject[i];
        if prot_alpha >= 170.0 {
            a = 0.0;
        } else if prot_alpha > 110.0 {
            a *= 1.0 - smoothstep(110.0, 170.0, prot_alpha);
        }
        mask_r8[i] = (a.clamp(0.0, 1.0) * 255.0).round() as u8;
    }

    BackgroundPeopleMask {
        width: BYSTANDER_MASK_DIM,
        height: BYSTANDER_MASK_DIM,
        mask_r8,
        bystander_count,
        engine_label,
    }
}

/// One-click background people removal: detects peripheral / distant bystanders and inpaints
/// them away seamlessly while preserving the main foreground subject(s).
///
/// Returns `None` without modifying the image when no background bystanders are detected.
pub fn remove_background_people(
    rgba16_srgb: &[u16],
    width: u32,
    height: u32,
    models: &ModelManager,
) -> Option<(InpaintResult, usize)> {
    let bg = detect_background_people_mask(rgba16_srgb, width, height, models);
    if bg.bystander_count == 0 || !bg.mask_r8.iter().any(|&a| a >= 16) {
        return None;
    }

    let inpaint_res = inpaint_object_removal(
        rgba16_srgb,
        width,
        height,
        &bg.mask_r8,
        bg.width,
        bg.height,
        models,
    );
    Some((inpaint_res, bg.bystander_count))
}

fn downsample_rgba16_to_rgb8(
    rgba16_srgb: &[u16],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; dst_w * dst_h * 3];
    let scale_u8 = 255.0 / 65535.0;

    out.par_chunks_exact_mut(dst_w * 3)
        .enumerate()
        .for_each(|(dy, row_out)| {
            let y0 = (dy * src_h) / dst_h;
            let y1 = (((dy + 1) * src_h) / dst_h).max(y0 + 1).min(src_h);
            for dx in 0..dst_w {
                let x0 = (dx * src_w) / dst_w;
                let x1 = (((dx + 1) * src_w) / dst_w).max(x0 + 1).min(src_w);

                let mut sum = [0.0f32; 3];
                let mut cnt = 0.0f32;
                for sy in y0..y1 {
                    let row_base = sy * src_w;
                    for sx in x0..x1 {
                        let base = (row_base + sx) * 4;
                        sum[0] += rgba16_srgb[base] as f32;
                        sum[1] += rgba16_srgb[base + 1] as f32;
                        sum[2] += rgba16_srgb[base + 2] as f32;
                        cnt += 1.0;
                    }
                }
                let inv = scale_u8 / cnt.max(1.0);
                let dst = dx * 3;
                row_out[dst] = (sum[0] * inv).clamp(0.0, 255.0).round() as u8;
                row_out[dst + 1] = (sum[1] * inv).clamp(0.0, 255.0).round() as u8;
                row_out[dst + 2] = (sum[2] * inv).clamp(0.0, 255.0).round() as u8;
            }
        });

    out
}

fn sanitize_box_uv(box_uv: [f32; 4]) -> [f32; 4] {
    let u0 = box_uv[0].min(box_uv[2]).clamp(0.0, 1.0);
    let v0 = box_uv[1].min(box_uv[3]).clamp(0.0, 1.0);
    let u1 = box_uv[0].max(box_uv[2]).clamp(0.0, 1.0);
    let v1 = box_uv[1].max(box_uv[3]).clamp(0.0, 1.0);
    [u0, v0, u1, v1]
}

fn sample_alpha_bilinear(alpha: &[u8], w: usize, h: usize, u: f32, v: f32) -> f32 {
    if w == 0 || h == 0 || alpha.len() < w * h {
        return 0.0;
    }
    let fx = (u.clamp(0.0, 1.0) * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (v.clamp(0.0, 1.0) * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let wx = fx - x0 as f32;
    let wy = fy - y0 as f32;
    let wx0 = 1.0 - wx;
    let wy0 = 1.0 - wy;

    alpha[y0 * w + x0] as f32 * (wx0 * wy0)
        + alpha[y0 * w + x1] as f32 * (wx * wy0)
        + alpha[y1 * w + x0] as f32 * (wx0 * wy)
        + alpha[y1 * w + x1] as f32 * (wx * wy)
}

fn sample_box_subject_alpha(alpha: &[u8], w: usize, h: usize, box_uv: [f32; 4]) -> f32 {
    let fw = box_uv[2] - box_uv[0];
    let fh = box_uv[3] - box_uv[1];
    let mut sum = 0.0f32;
    for gy in 0..3 {
        let tv = 0.25 + 0.25 * gy as f32;
        let v = box_uv[1] + tv * fh;
        for gx in 0..3 {
            let tu = 0.25 + 0.25 * gx as f32;
            let u = box_uv[0] + tu * fw;
            sum += sample_alpha_bilinear(alpha, w, h, u, v);
        }
    }
    sum / 9.0
}

fn resample_alpha_u8_to_grid(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; dst_w * dst_h];
    for y in 0..dst_h {
        let v = (y as f32 + 0.5) / dst_h as f32;
        for x in 0..dst_w {
            let u = (x as f32 + 0.5) / dst_w as f32;
            out[y * dst_w + x] = sample_alpha_bilinear(src, src_w, src_h, u, v);
        }
    }
    out
}

/// Builds a foreground-subject protection map on the `256x256` mask grid.
///
/// Any high-confidence subject component (`alpha >= 170`) that contains a main foreground face
/// (or contains no bystander face, e.g. a non-human main subject) is fully protected so the
/// bystander removal mask NEVER paints over the foreground subject. If the subject segmentation
/// model also segmented a disconnected background bystander as a separate human blob, that
/// disconnected bystander blob is excluded from protection so the bystander can be removed.
fn build_protected_subject_map(
    subj_grid: &[f32],
    w: usize,
    h: usize,
    main_subject_boxes: &[[f32; 4]],
    bystander_boxes: &[[f32; 4]],
) -> Vec<f32> {
    let n = w * h;
    let mut labels = vec![0u32; n];
    let mut next_label = 1u32;
    let mut comp_has_main = vec![false];
    let mut comp_has_bystander = vec![false];
    let mut queue = VecDeque::new();

    // Label 4-connected foreground regions where subject_alpha >= 110.
    for start in 0..n {
        if subj_grid[start] < 110.0 || labels[start] != 0 {
            continue;
        }
        let lbl = next_label;
        next_label += 1;
        comp_has_main.push(false);
        comp_has_bystander.push(false);

        labels[start] = lbl;
        queue.push_back(start);

        while let Some(cur) = queue.pop_front() {
            let cx = cur % w;
            let cy = cur / w;
            let u = (cx as f32 + 0.5) / w as f32;
            let v = (cy as f32 + 0.5) / h as f32;

            for &mb in main_subject_boxes {
                if u >= mb[0] && u <= mb[2] && v >= mb[1] && v <= mb[3] {
                    comp_has_main[lbl as usize] = true;
                }
            }
            for &bb in bystander_boxes {
                if u >= bb[0] && u <= bb[2] && v >= bb[1] && v <= bb[3] {
                    comp_has_bystander[lbl as usize] = true;
                }
            }

            let neighbors = [
                (cx > 0).then(|| cur - 1),
                (cx + 1 < w).then(|| cur + 1),
                (cy > 0).then(|| cur - w),
                (cy + 1 < h).then(|| cur + w),
            ];
            for nb in neighbors.into_iter().flatten() {
                if subj_grid[nb] >= 110.0 && labels[nb] == 0 {
                    labels[nb] = lbl;
                    queue.push_back(nb);
                }
            }
        }
    }

    let mut protected = vec![0.0f32; n];
    for i in 0..n {
        let lbl = labels[i] as usize;
        if lbl == 0 {
            continue;
        }
        let has_main = comp_has_main[lbl];
        let has_bystander = comp_has_bystander[lbl];

        if !has_bystander {
            // Pure foreground subject component (main person or non-human foreground object).
            protected[i] = subj_grid[i];
        } else if has_main {
            // Shared touching component (e.g., bystander overlapping behind main subject's shoulder):
            // protect pixels closer to a main subject face than to any bystander face.
            let u = ((i % w) as f32 + 0.5) / w as f32;
            let v = ((i / w) as f32 + 0.5) / h as f32;
            let d_main = min_normalized_face_dist(u, v, main_subject_boxes);
            let d_byst = min_normalized_face_dist(u, v, bystander_boxes);
            if d_main <= d_byst {
                protected[i] = subj_grid[i];
            }
        }
        // Else: disconnected component belonging solely to a bystander -> leave unprotected (0.0)
        // so the bystander can actually be masked and inpainted away.
    }

    // Always unconditionally protect every main foreground subject's own face & torso envelope.
    for &mb in main_subject_boxes {
        let mut main_sil = vec![0.0f32; n];
        paint_head_and_torso_silhouette(&mut main_sil, w, h, mb);
        for i in 0..n {
            if main_sil[i] > 0.35 {
                protected[i] = protected[i].max(subj_grid[i]).max(main_sil[i] * 255.0);
            }
        }
    }

    protected
}

fn min_normalized_face_dist(u: f32, v: f32, boxes: &[[f32; 4]]) -> f32 {
    boxes
        .iter()
        .map(|b| {
            let fw = (b[2] - b[0]).max(0.02);
            let fh = (b[3] - b[1]).max(0.02);
            let cx = 0.5 * (b[0] + b[2]);
            let cy = 0.5 * (b[1] + b[3]) + 0.5 * fh;
            let dx = (u - cx) / (1.2 * fw);
            let dy = (v - cy) / (2.0 * fh);
            (dx * dx + dy * dy).sqrt()
        })
        .fold(f32::INFINITY, f32::min)
}

/// Paints a smooth head-and-torso silhouette for a detected face box `[u0, v0, u1, v1]`
/// (`width * 2.4`, extending `0.35 * fh` above the head and `3.8 * fh` below the chin).
fn paint_head_and_torso_silhouette(buf: &mut [f32], w: usize, h: usize, face_box: [f32; 4]) {
    let [u0, v0, u1, v1] = face_box;
    let fw = (u1 - u0).max(0.01);
    let fh = (v1 - v0).max(0.01);
    let cx = 0.5 * (u0 + u1);

    let head_top = (v0 - 0.35 * fh).max(0.0);
    let head_bot = (v1 + 0.12 * fh).min(1.0);
    let head_cy = 0.5 * (head_top + head_bot);
    let head_rx = 0.78 * fw;
    let head_ry = (0.5 * (head_bot - head_top)).max(0.01);

    let neck_cy = v1 + 0.20 * fh;
    let neck_rx = 0.45 * fw;
    let neck_ry = 0.28 * fh;

    let torso_top = v1 + 0.22 * fh;
    let torso_bot = (v1 + 3.8 * fh).min(1.0);
    let torso_half_w = 1.2 * fw; // total width = 2.4 * fw

    let min_x = (((cx - torso_half_w - 0.03).max(0.0)) * w as f32).floor() as usize;
    let max_x = (((cx + torso_half_w + 0.03).min(1.0)) * w as f32).ceil() as usize;
    let min_y = (((head_top - 0.03).max(0.0)) * h as f32).floor() as usize;
    let max_y = (((torso_bot + 0.03).min(1.0)) * h as f32).ceil() as usize;

    for y in min_y..max_y.min(h) {
        let v = (y as f32 + 0.5) / h as f32;
        let row = y * w;
        for x in min_x..max_x.min(w) {
            let u = (x as f32 + 0.5) / w as f32;

            // 1. Head + hair oval.
            let hd = (((u - cx) / head_rx).powi(2) + ((v - head_cy) / head_ry).powi(2)).sqrt();
            let head_cov = 1.0 - smoothstep(0.88, 1.10, hd);

            // 2. Neck bridge.
            let nd = (((u - cx) / neck_rx).powi(2) + ((v - neck_cy) / neck_ry).powi(2)).sqrt();
            let neck_cov = 1.0 - smoothstep(0.85, 1.10, nd);

            // 3. Shoulders + torso rounded silhouette spanning torso_top..torso_bot.
            let torso_cov = if torso_bot > torso_top + 1e-4 {
                let t = ((v - torso_top) / (torso_bot - torso_top)).clamp(0.0, 1.0);
                // Rounded shoulder roll-in at top, slight natural taper toward waist/hips.
                let shoulder_curve = smoothstep(0.0, 0.16, t);
                let width_factor = (0.55 + 0.45 * shoulder_curve) * (1.0 - 0.10 * t);
                let cur_hw = (torso_half_w * width_factor).max(0.01);
                let dx = (u - cx).abs() / cur_hw;

                let horiz = 1.0 - smoothstep(0.88, 1.08, dx);
                let vert_top = smoothstep(torso_top - 0.10 * fh, torso_top + 0.08 * fh, v);
                let vert_bot = if torso_bot >= 0.995 {
                    1.0
                } else {
                    1.0 - smoothstep(torso_bot - 0.12 * fh, torso_bot + 0.06 * fh, v)
                };
                horiz * vert_top * vert_bot
            } else {
                0.0
            };

            let cov = head_cov.max(neck_cov).max(torso_cov);
            if cov > buf[row + x] {
                buf[row + x] = cov;
            }
        }
    }
}
