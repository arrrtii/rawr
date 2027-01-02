use super::{downsample_rgba16_rgb_luma, normalize_box_uv, skin_likelihood};
use crate::culling::detect_faces;
use crate::masks::{
    AiMaskTarget, GeneratedMask, box_blur, compute_target_dims, guided_filter, quantize_u8,
    smoothstep,
};
use crate::models::ModelManager;
use rawr_core::SpotPatch;
use std::time::Instant;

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

    let (boxes, _) = portrait_boxes(rgba16_srgb, width, height, models);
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

/// Describe the exact face box used for a People mask. A second detector pass
/// with another threshold can silently shift every index in a group portrait.
/// A missing model must never cause a heuristic identity match.
pub fn portrait_descriptor(
    rgb: &[u8],
    width: u32,
    height: u32,
    person: &DetectedPerson,
    models: &ModelManager,
) -> Result<Option<Vec<f32>>, crate::AiError> {
    #[cfg(feature = "onnx")]
    {
        let id = crate::FaceModelId::SFaceRecognizer;
        if models.is_face_model_installed(id) {
            return crate::onnx_engine::infer_sface_embedding(
                rgb,
                width,
                height,
                person.face_box_uv,
                &models.face_model_path(id),
            )
            .map(Some);
        }
    }
    #[cfg(not(feature = "onnx"))]
    let _ = (rgb, width, height, person, models);
    Ok(None)
}

pub(super) fn portrait_boxes(
    rgba16_srgb: &[u16],
    width: u32,
    height: u32,
    models: &ModelManager,
) -> (Vec<([f32; 4], f32)>, bool) {
    let (pw, ph) = compute_target_dims(width, height, 640);
    let (rgb, _luma) =
        downsample_rgba16_rgb_luma(rgba16_srgb, width as usize, height as usize, pw, ph);
    let mut rgb8 = Vec::with_capacity(pw * ph * 3);
    for px in &rgb {
        rgb8.push((px[0].clamp(0.0, 1.0) * 255.0).round() as u8);
        rgb8.push((px[1].clamp(0.0, 1.0) * 255.0).round() as u8);
        rgb8.push((px[2].clamp(0.0, 1.0) * 255.0).round() as u8);
    }

    let neural = mask_face_boxes(&rgb8, pw, ph, models);
    let used_detector = neural.is_some();
    let mut boxes = neural.unwrap_or_else(|| {
        let detected = detect_faces(&rgb8, pw as u32, ph as u32);
        if detected.is_empty() {
            detect_skin_face_clusters_offline(&rgb, pw, ph)
        } else {
            detected
                .into_iter()
                .map(|f| (normalize_box_uv(f.box_uv), 0.90))
                .collect()
        }
    });

    boxes.sort_by(|a, b| {
        let cx_a: f32 = 0.5 * (a.0[0] + a.0[2]);
        let cx_b: f32 = 0.5 * (b.0[0] + b.0[2]);
        cx_a.total_cmp(&cx_b)
    });
    boxes.truncate(8);

    (boxes, used_detector)
}

// Some(empty) is a valid negative detection. Only missing or failed models need a fallback.
fn mask_face_boxes(
    rgb8: &[u8],
    w: usize,
    h: usize,
    models: &ModelManager,
) -> Option<Vec<([f32; 4], f32)>> {
    #[cfg(feature = "onnx")]
    {
        use crate::models::FaceModelId;
        if models.is_face_model_installed(FaceModelId::YuNetDetector) {
            let path = models.face_model_path(FaceModelId::YuNetDetector);
            // False positives here also shift every subsequent saved person index.
            match crate::onnx_engine::infer_yunet_boxes(rgb8, w as u32, h as u32, &path, 0.75) {
                Ok(boxes) => return Some(boxes.into_iter().map(|(score, b)| (b, score)).collect()),
                Err(err) => {
                    tracing::warn!("YuNet scan failed ({err}), using offline face detection")
                }
            }
        }
    }
    #[cfg(not(feature = "onnx"))]
    let _ = (rgb8, w, h, models);
    None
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
