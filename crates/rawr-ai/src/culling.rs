//! Smart photo culling: Focus/Blink quality scoring, 64-bit perceptual dHash
//! duplicate grouping, and local face detection + agglomerative person clustering.

#[cfg(feature = "onnx")]
use crate::models::FaceModelId;
use crate::models::ModelManager;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::PathBuf;

/// Focus sharpness and blink quality assessment for a single photo.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhotoQualityScore {
    /// Normalized sharpness score in `0.0..=100.0` (higher = sharper).
    pub focus_score: f32,
    /// `true` when focus energy falls below the blur threshold.
    pub is_blurry: bool,
    /// `true` when an upper-center face/eye region exhibits closed-eye / blink signatures.
    pub possible_blink: bool,
}

/// Detected face bounding box in normalized UV coordinates `[u0, v0, u1, v1]`
/// paired with a 16-dimensional L2-normalized appearance descriptor and an
/// optional 128-dimensional neural SFace identity embedding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectedFace {
    pub box_uv: [f32; 4],
    pub embedding: [f32; 16],
    #[serde(default)]
    pub neural_embedding: Option<Vec<f32>>,
}

/// Evaluates photo sharpness (`focus_score` `0..=100`, `is_blurry`) via normalized
/// patch-wise Laplacian variance + Tenengrad focus energy over high-salience patches,
/// and inspects the upper-center eye region for `possible_blink`.
pub fn evaluate_photo_quality(rgb8: &[u8], width: u32, height: u32) -> PhotoQualityScore {
    let w = width as usize;
    let h = height as usize;
    if w < 3 || h < 3 || rgb8.len() < w.saturating_mul(h).saturating_mul(3) {
        return PhotoQualityScore {
            focus_score: 0.0,
            is_blurry: true,
            possible_blink: false,
        };
    }

    // Work at a bounded resolution (cap long edge at 384px) for consistent focus calibration.
    let (ww, wh, luma, work_rgb) = downsample_rgb8_for_culling(rgb8, w, h, 384);

    // Compute per-pixel Laplacian and Tenengrad (Sobel) magnitude squared.
    let mut lap = vec![0.0f32; ww * wh];
    let mut ten = vec![0.0f32; ww * wh];

    for y in 1..(wh - 1) {
        let ym = (y - 1) * ww;
        let yc = y * ww;
        let yp = (y + 1) * ww;
        for x in 1..(ww - 1) {
            let c = luma[yc + x];
            let l = luma[yc + x - 1];
            let r = luma[yc + x + 1];
            let u = luma[ym + x];
            let d = luma[yp + x];
            lap[yc + x] = 4.0 * c - l - r - u - d;

            let tl = luma[ym + x - 1];
            let tr = luma[ym + x + 1];
            let bl = luma[yp + x - 1];
            let br = luma[yp + x + 1];
            let gx = -tl + tr - 2.0 * l + 2.0 * r - bl + br;
            let gy = -tl - 2.0 * u - tr + bl + 2.0 * d + br;
            ten[yc + x] = (gx * gx + gy * gy) * (1.0 / 16.0);
        }
    }

    // Evaluate Laplacian variance + Tenengrad energy over a patch grid and average top 25%
    // highest-salience patches so shallow depth-of-field sharp subjects score high.
    let grid_x = if ww >= 32 { 8 } else { 4.min(ww / 2).max(1) };
    let grid_y = if wh >= 32 { 8 } else { 4.min(wh / 2).max(1) };
    let mut patch_scores = Vec::with_capacity(grid_x * grid_y);

    for gy_i in 0..grid_y {
        let y0 = ((gy_i * wh) / grid_y).max(1);
        let y1 = (((gy_i + 1) * wh) / grid_y).min(wh - 1);
        if y1 <= y0 {
            continue;
        }
        for gx_i in 0..grid_x {
            let x0 = ((gx_i * ww) / grid_x).max(1);
            let x1 = (((gx_i + 1) * ww) / grid_x).min(ww - 1);
            if x1 <= x0 {
                continue;
            }

            let mut lap_sum = 0.0f32;
            let mut lap_sq_sum = 0.0f32;
            let mut ten_sum = 0.0f32;
            let mut cnt = 0.0f32;

            for y in y0..y1 {
                let row = y * ww;
                for x in x0..x1 {
                    let lv = lap[row + x];
                    lap_sum += lv;
                    lap_sq_sum += lv * lv;
                    ten_sum += ten[row + x];
                    cnt += 1.0;
                }
            }

            if cnt > 0.0 {
                let inv = 1.0 / cnt;
                let mean_l = lap_sum * inv;
                let lap_var = (lap_sq_sum * inv - mean_l * mean_l).max(0.0);
                let ten_mean = ten_sum * inv;
                // Combined RMS sharpness metric for this patch.
                let patch_energy = 0.60 * lap_var.sqrt() + 0.40 * ten_mean.sqrt();
                patch_scores.push(patch_energy);
            }
        }
    }

    let focus_score = if patch_scores.is_empty() {
        0.0
    } else {
        patch_scores.sort_by(|a, b| b.total_cmp(a));
        let top_k = (patch_scores.len() / 4).max(1);
        let top_mean = patch_scores[..top_k].iter().sum::<f32>() / top_k as f32;
        // Smooth saturating calibration into [0, 100]:
        // - flat/blurred scenes (top_mean ~ 0.01..0.06) -> ~5..28
        // - crisp photos & sharp edges (top_mean ~ 0.15..0.80+) -> ~55..99
        (100.0 * (1.0 - (-top_mean * 6.5).exp())).clamp(0.0, 100.0)
    };

    let is_blurry = focus_score < 32.0;
    let possible_blink = check_upper_center_blink(&work_rgb, &luma, ww, wh);

    PhotoQualityScore {
        focus_score,
        is_blurry,
        possible_blink,
    }
}

/// Checks whether an upper-center face/eye region exhibits closed-eye / blink characteristics
/// (strong horizontal lid crease relative to muted vertical iris/sclera contrast).
fn check_upper_center_blink(rgb: &[[f32; 3]], luma: &[f32], w: usize, h: usize) -> bool {
    // Check if there is a portrait skin presence in the upper-center region first so
    // non-portrait landscapes do not falsely trigger blink flags.
    let ux0 = (w as f32 * 0.22) as usize;
    let ux1 = ((w as f32 * 0.78) as usize).max(ux0 + 1).min(w);
    let uy0 = (h as f32 * 0.10) as usize;
    let uy1 = ((h as f32 * 0.62) as usize).max(uy0 + 1).min(h);

    let mut skin_cnt = 0usize;
    let mut total_cnt = 0usize;
    let mut sx_min = ux1;
    let mut sx_max = ux0;
    let mut sy_min = uy1;
    let mut sy_max = uy0;

    for y in uy0..uy1 {
        let row = y * w;
        for x in ux0..ux1 {
            total_cnt += 1;
            if is_skin_pixel_f32(rgb[row + x]) {
                skin_cnt += 1;
                sx_min = sx_min.min(x);
                sx_max = sx_max.max(x);
                sy_min = sy_min.min(y);
                sy_max = sy_max.max(y);
            }
        }
    }

    if total_cnt == 0 || (skin_cnt as f32 / total_cnt as f32) < 0.08 {
        return false;
    }

    let fw = sx_max.saturating_sub(sx_min) + 1;
    let fh = sy_max.saturating_sub(sy_min) + 1;
    if fw < 8 || fh < 8 {
        return false;
    }

    // Eye band sits at roughly 25%..48% down the face bounding box, inset 12% horizontally.
    let ex0 = (sx_min + fw / 8).clamp(1, w.saturating_sub(2));
    let ex1 = (sx_max.saturating_sub(fw / 8)).clamp(ex0 + 1, w.saturating_sub(1));
    let ey0 = (sy_min + (fh * 24) / 100).clamp(1, h.saturating_sub(2));
    let ey1 = (sy_min + (fh * 48) / 100).clamp(ey0 + 1, h.saturating_sub(1));

    let mut gx_sum = 0.0f32;
    let mut gy_sum = 0.0f32;
    let mut bright_sclera = 0usize;
    let mut dark_pupil = 0usize;
    let mut cnt = 0usize;

    for y in ey0..ey1 {
        let row = y * w;
        for x in ex0..ex1 {
            let l = luma[row + x];
            let gx = (luma[row + x + 1] - luma[row + x - 1]).abs();
            let gy = (luma[(y + 1) * w + x] - luma[(y - 1) * w + x]).abs();
            gx_sum += gx;
            gy_sum += gy;
            if l > 0.78 {
                bright_sclera += 1;
            }
            if l < 0.18 {
                dark_pupil += 1;
            }
            cnt += 1;
        }
    }

    if cnt == 0 {
        return false;
    }

    let mean_gx = gx_sum / cnt as f32;
    let mean_gy = gy_sum / cnt as f32;
    let sclera_ratio = bright_sclera as f32 / cnt as f32;
    let pupil_ratio = dark_pupil as f32 / cnt as f32;

    // Closed eyes produce horizontal eyelid crease (gy > gx * 1.45) without open sclera+pupil contrast.
    mean_gy > 0.025 && mean_gy > mean_gx * 1.45 && (sclera_ratio < 0.02 || pupil_ratio < 0.01)
}

/// Computes a 64-bit perceptual difference hash (`dHash`) by area-averaging the image
/// to a `9x8` grayscale grid and comparing adjacent horizontal pixels.
pub fn compute_dhash64(rgb8: &[u8], width: u32, height: u32) -> u64 {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgb8.len() < w.saturating_mul(h).saturating_mul(3) {
        return 0;
    }

    const GW: usize = 9;
    const GH: usize = 8;
    let mut grid = [0.0f32; GW * GH];

    for gy in 0..GH {
        let y0 = (gy * h) / GH;
        let y1 = (((gy + 1) * h) / GH).max(y0 + 1).min(h);
        for gx in 0..GW {
            let x0 = (gx * w) / GW;
            let x1 = (((gx + 1) * w) / GW).max(x0 + 1).min(w);

            let mut sum = 0.0f32;
            let mut cnt = 0.0f32;
            for y in y0..y1 {
                let row = y * w;
                for x in x0..x1 {
                    let idx = (row + x) * 3;
                    let luma = 0.299 * rgb8[idx] as f32
                        + 0.587 * rgb8[idx + 1] as f32
                        + 0.114 * rgb8[idx + 2] as f32;
                    sum += luma;
                    cnt += 1.0;
                }
            }
            grid[gy * GW + gx] = sum / cnt.max(1.0);
        }
    }

    let mut hash = 0u64;
    let mut bit = 0u32;
    for gy in 0..GH {
        let row = gy * GW;
        for gx in 0..8 {
            if grid[row + gx] > grid[row + gx + 1] {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    hash
}

/// Computes the Hamming distance (`0..=64`) between two 64-bit perceptual hashes.
#[inline]
pub fn hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Groups visually similar photos whose dHash Hamming distance is `<= max_hamming`
/// via connected components, returning only groups containing at least 2 photos.
pub fn group_visual_duplicates(items: &[(PathBuf, u64)], max_hamming: u32) -> Vec<Vec<PathBuf>> {
    let n = items.len();
    if n < 2 {
        return Vec::new();
    }

    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    fn union(parent: &mut [usize], a: usize, b: usize) {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra != rb {
            if ra < rb {
                parent[rb] = ra;
            } else {
                parent[ra] = rb;
            }
        }
    }

    for (i, (_, hi)) in items.iter().enumerate() {
        for (j, (_, hj)) in items.iter().enumerate().skip(i + 1) {
            if hamming_distance(*hi, *hj) <= max_hamming {
                union(&mut parent, i, j);
            }
        }
    }

    let mut buckets: Vec<Vec<PathBuf>> = vec![Vec::new(); n];
    for (i, (path, _)) in items.iter().enumerate() {
        let root = find(&mut parent, i);
        buckets[root].push(path.clone());
    }

    buckets.into_iter().filter(|g| g.len() >= 2).collect()
}

/// Detects candidate portrait faces using YCbCr skin-chroma connected-component analysis
/// with aspect-ratio, fill-density, and internal eye/mouth contrast validation, extracting
/// a 16-dimensional L2-normalized appearance embedding for each face.
pub fn detect_faces(rgb8: &[u8], width: u32, height: u32) -> Vec<DetectedFace> {
    let w = width as usize;
    let h = height as usize;
    if w < 12 || h < 12 || rgb8.len() < w.saturating_mul(h).saturating_mul(3) {
        return Vec::new();
    }

    let (ww, wh, luma, rgb) = downsample_rgb8_for_culling(rgb8, w, h, 160);
    let n = ww * wh;

    // Step 1: Skin-chroma mask in YCbCr space + 3x3 majority smoothing to remove speckles.
    let raw_skin: Vec<bool> = rgb.iter().map(|&c| is_skin_pixel_f32(c)).collect();
    let mut skin = vec![false; n];
    for y in 0..wh {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(wh - 1);
        for x in 0..ww {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(ww - 1);
            let mut cnt = 0u8;
            for ny in ym..=yp {
                let r = ny * ww;
                for nx in xm..=xp {
                    if raw_skin[r + nx] {
                        cnt += 1;
                    }
                }
            }
            skin[y * ww + x] = cnt >= 5;
        }
    }

    // Step 2: 8-connected component labeling via BFS.
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    let mut faces = Vec::new();
    let min_area = ((n as f32 * 0.005).round() as usize).max(16);
    let max_area = ((n as f32 * 0.72).round() as usize).max(min_area + 1);

    for start_idx in 0..n {
        if !skin[start_idx] || visited[start_idx] {
            continue;
        }
        visited[start_idx] = true;
        queue.push_back(start_idx);

        let mut area = 0usize;
        let mut min_x = ww;
        let mut min_y = wh;
        let mut max_x = 0usize;
        let mut max_y = 0usize;

        while let Some(cur) = queue.pop_front() {
            let cx = cur % ww;
            let cy = cur / ww;
            area += 1;
            min_x = min_x.min(cx);
            min_y = min_y.min(cy);
            max_x = max_x.max(cx);
            max_y = max_y.max(cy);

            let ym = cy.saturating_sub(1);
            let yp = (cy + 1).min(wh - 1);
            let xm = cx.saturating_sub(1);
            let xp = (cx + 1).min(ww - 1);
            for ny in ym..=yp {
                let row = ny * ww;
                for nx in xm..=xp {
                    let nb = row + nx;
                    if skin[nb] && !visited[nb] {
                        visited[nb] = true;
                        queue.push_back(nb);
                    }
                }
            }
        }

        if area < min_area || area > max_area {
            continue;
        }

        let bw = max_x - min_x + 1;
        let bh = max_y - min_y + 1;
        if bw < 5 || bh < 6 {
            continue;
        }

        let aspect = bw as f32 / bh as f32;
        if !(0.45..=1.60).contains(&aspect) {
            continue;
        }

        let fill_ratio = area as f32 / (bw * bh) as f32;
        if fill_ratio < 0.35 {
            continue;
        }

        // Validate internal eye/mouth contrast inside the candidate face bounding box
        // so flat tan backgrounds or uniform patches are rejected.
        if !has_face_internal_contrast(&rgb, &luma, ww, min_x, min_y, max_x, max_y) {
            continue;
        }

        let box_uv = [
            min_x as f32 / ww as f32,
            min_y as f32 / wh as f32,
            (max_x + 1) as f32 / ww as f32,
            (max_y + 1) as f32 / wh as f32,
        ];
        let embedding = compute_face_embedding_16(&rgb, &luma, ww, min_x, min_y, max_x, max_y);
        faces.push(DetectedFace {
            box_uv,
            embedding,
            neural_embedding: None,
        });
    }

    faces.sort_by(|a, b| {
        a.box_uv[0]
            .total_cmp(&b.box_uv[0])
            .then_with(|| a.box_uv[1].total_cmp(&b.box_uv[1]))
    });
    faces
}

/// Detects faces and extracts identity embeddings using installed ONNX face models
/// (`YuNet` detector + `SFace` 128-D recognizer) when available and compiled with the
/// `onnx` feature, gracefully falling back to the built-in heuristic detector otherwise.
///
/// Returns `(detected_faces, engine_label)` where `engine_label` is one of:
/// `"ONNX YuNet + SFace"`, `"ONNX YuNet"`, `"Heuristic + ONNX SFace"`, or `"Built-in Heuristic"`.
pub fn detect_faces_with_models(
    rgb8: &[u8],
    width: u32,
    height: u32,
    models: &ModelManager,
) -> (Vec<DetectedFace>, &'static str) {
    #[cfg(feature = "onnx")]
    {
        let mut used_yunet = false;
        let mut used_sface = false;

        let mut faces = if models.is_face_model_installed(FaceModelId::YuNetDetector) {
            let yunet_path = models.face_model_path(FaceModelId::YuNetDetector);
            match crate::onnx_engine::infer_yunet_faces(rgb8, width, height, &yunet_path, 0.6) {
                Ok(detected) => {
                    used_yunet = true;
                    detected
                }
                Err(err) => {
                    tracing::warn!(
                        "ONNX YuNet face detection failed using {} ({err}); falling back to heuristic detector",
                        yunet_path.display()
                    );
                    detect_faces(rgb8, width, height)
                }
            }
        } else {
            detect_faces(rgb8, width, height)
        };

        if !faces.is_empty() && models.is_face_model_installed(FaceModelId::SFaceRecognizer) {
            let sface_path = models.face_model_path(FaceModelId::SFaceRecognizer);
            for face in &mut faces {
                match crate::onnx_engine::infer_sface_embedding(
                    rgb8,
                    width,
                    height,
                    face.box_uv,
                    &sface_path,
                ) {
                    Ok(emb) => {
                        face.neural_embedding = Some(emb);
                        used_sface = true;
                    }
                    Err(err) => {
                        tracing::warn!(
                            "ONNX SFace embedding failed using {} ({err}); keeping 16-D fallback descriptor",
                            sface_path.display()
                        );
                        break;
                    }
                }
            }
        }

        let engine_label = match (used_yunet, used_sface) {
            (true, true) => "ONNX YuNet + SFace",
            (true, false) => "ONNX YuNet",
            (false, true) => "Heuristic + ONNX SFace",
            (false, false) => "Built-in Heuristic",
        };

        (faces, engine_label)
    }

    #[cfg(not(feature = "onnx"))]
    {
        let _ = models;
        (detect_faces(rgb8, width, height), "Built-in Heuristic")
    }
}

/// Clusters detected faces across photos using agglomerative centroid cosine-similarity
/// clustering, returning person clusters sorted largest-first.
///
/// When both faces carry 128-D L2-normalized neural SFace embeddings (`neural_embedding`),
/// cosine similarity is evaluated against the standard SFace identity threshold (~`0.363`,
/// modulated cleanly by `similarity_threshold`). Otherwise, it falls back to the built-in
/// 16-D appearance descriptor against `similarity_threshold`.
pub fn cluster_faces(
    faces: &[(PathBuf, DetectedFace)],
    similarity_threshold: f32,
) -> Vec<Vec<(PathBuf, [f32; 4])>> {
    if faces.is_empty() {
        return Vec::new();
    }

    // OpenCV SFace official cosine similarity threshold is ~0.363 for same-identity faces.
    // Modulate cleanly around typical heuristic thresholds (~0.75..0.78).
    let neural_threshold = (0.363 + (similarity_threshold - 0.78) * 0.5).clamp(0.20, 0.90);

    #[derive(Clone)]
    struct FaceCluster {
        active: bool,
        members: Vec<usize>,
        sum_emb: [f32; 16],
        norm_emb: f32,
        sum_neural: Option<Vec<f32>>,
        norm_neural: f32,
    }

    impl FaceCluster {
        fn from_face(idx: usize, f: &DetectedFace) -> Self {
            let sum_neural = f
                .neural_embedding
                .as_ref()
                .filter(|v| !v.is_empty())
                .cloned();
            let norm_neural = sum_neural.as_deref().map(l2_norm_slice).unwrap_or(0.0);
            Self {
                active: true,
                members: vec![idx],
                sum_emb: f.embedding,
                norm_emb: l2_norm_slice(&f.embedding),
                sum_neural,
                norm_neural,
            }
        }

        #[inline]
        fn margin(&self, other: &Self, similarity_threshold: f32, neural_threshold: f32) -> f32 {
            match (&self.sum_neural, &other.sum_neural) {
                (Some(a), Some(b)) if a.len() == b.len() && !a.is_empty() => {
                    let denom = self.norm_neural * other.norm_neural;
                    let sim = if denom > 1e-6 {
                        (dot_slice(a, b) / denom).clamp(-1.0, 1.0)
                    } else {
                        0.0
                    };
                    sim - neural_threshold
                }
                _ => {
                    let denom = self.norm_emb * other.norm_emb;
                    let sim = if denom > 1e-6 {
                        (dot_16(&self.sum_emb, &other.sum_emb) / denom).clamp(-1.0, 1.0)
                    } else {
                        0.0
                    };
                    sim - similarity_threshold
                }
            }
        }

        fn absorb(&mut self, other: &mut Self) {
            self.members.append(&mut other.members);
            for k in 0..16 {
                self.sum_emb[k] += other.sum_emb[k];
            }
            self.norm_emb = l2_norm_slice(&self.sum_emb);
            match (&mut self.sum_neural, other.sum_neural.take()) {
                (Some(dst), Some(src)) if dst.len() == src.len() => {
                    for (d, s) in dst.iter_mut().zip(src.iter()) {
                        *d += *s;
                    }
                    self.norm_neural = l2_norm_slice(dst);
                }
                _ => {
                    self.sum_neural = None;
                    self.norm_neural = 0.0;
                }
            }
            other.active = false;
        }
    }

    // Exact agglomerative clustering using a cached symmetric pairwise margin matrix
    // + per-cluster best-partner tracking: only the merged row/column is updated per merge
    // (O(N^2) instead of O(N^3)).
    let agglomerative_cached = |clusters: &mut [FaceCluster]| {
        let n = clusters.len();
        if n <= 1 {
            return;
        }

        let mut margins = vec![f32::NEG_INFINITY; n * n];
        let mut best_partner: Vec<Option<(usize, f32)>> = vec![None; n];

        for i in 0..n {
            for j in (i + 1)..n {
                let m = clusters[i].margin(&clusters[j], similarity_threshold, neural_threshold);
                margins[i * n + j] = m;
                margins[j * n + i] = m;
                if m >= 0.0 {
                    if best_partner[i].is_none_or(|(_, bm)| m > bm) {
                        best_partner[i] = Some((j, m));
                    }
                    if best_partner[j].is_none_or(|(_, bm)| m > bm) {
                        best_partner[j] = Some((i, m));
                    }
                }
            }
        }

        let recompute_best =
            |row: usize,
             clusters: &[FaceCluster],
             margins: &[f32],
             best_partner: &mut [Option<(usize, f32)>]| {
                let base = row * n;
                let mut best: Option<(usize, f32)> = None;
                for (k, c) in clusters.iter().enumerate() {
                    if k == row || !c.active {
                        continue;
                    }
                    let m = margins[base + k];
                    if m >= 0.0 && best.is_none_or(|(_, bm)| m > bm) {
                        best = Some((k, m));
                    }
                }
                best_partner[row] = best;
            };

        loop {
            let mut best_pair: Option<(usize, usize)> = None;
            let mut best_margin = f32::NEG_INFINITY;

            for (i, partner) in best_partner.iter().enumerate() {
                if !clusters[i].active {
                    continue;
                }
                if let Some((j, m)) = *partner
                    && clusters[j].active
                    && m >= 0.0
                    && m > best_margin
                {
                    best_margin = m;
                    best_pair = Some((i.min(j), i.max(j)));
                }
            }

            let Some((i, j)) = best_pair else {
                break;
            };

            // Merge `j` into `i` (`i < j`).
            let (left, right) = clusters.split_at_mut(j);
            left[i].absorb(&mut right[0]);
            best_partner[j] = None;

            // Update ONLY row/column `i` in the cached margin matrix.
            let mut best_i: Option<(usize, f32)> = None;
            for k in 0..n {
                if k == i || !clusters[k].active {
                    margins[i * n + k] = f32::NEG_INFINITY;
                    margins[k * n + i] = f32::NEG_INFINITY;
                    continue;
                }
                let m = clusters[i].margin(&clusters[k], similarity_threshold, neural_threshold);
                margins[i * n + k] = m;
                margins[k * n + i] = m;
                if m >= 0.0 && best_i.is_none_or(|(_, bm)| m > bm) {
                    best_i = Some((k, m));
                }
            }
            best_partner[i] = best_i;

            // Refresh best partner for active clusters: O(1) unless their old best was `i` or `j`.
            for k in 0..n {
                if k == i || !clusters[k].active {
                    continue;
                }
                match best_partner[k] {
                    Some((p, _)) if p == i || p == j => {
                        recompute_best(k, clusters, &margins, &mut best_partner);
                    }
                    Some((_, bm)) => {
                        let m = margins[k * n + i];
                        if m >= 0.0 && m > bm {
                            best_partner[k] = Some((i, m));
                        }
                    }
                    None => {
                        let m = margins[k * n + i];
                        if m >= 0.0 {
                            best_partner[k] = Some((i, m));
                        }
                    }
                }
            }
        }
    };

    const EXACT_AGGLOMERATIVE_LIMIT: usize = 500;

    let mut clusters: Vec<FaceCluster> = if faces.len() <= EXACT_AGGLOMERATIVE_LIMIT {
        let mut init: Vec<FaceCluster> = faces
            .iter()
            .enumerate()
            .map(|(i, (_, f))| FaceCluster::from_face(i, f))
            .collect();
        agglomerative_cached(&mut init);
        init
    } else {
        // Fast greedy centroid clustering for large catalogs (>500 faces), followed by
        // exact cached-matrix consolidation when the reduced centroid count fits within budget.
        let mut greedy: Vec<FaceCluster> = Vec::new();
        for (idx, (_, face)) in faces.iter().enumerate() {
            let mut single = FaceCluster::from_face(idx, face);
            let mut best_c: Option<(usize, f32)> = None;
            for (ci, existing) in greedy.iter().enumerate() {
                let m = existing.margin(&single, similarity_threshold, neural_threshold);
                if m >= 0.0 && best_c.is_none_or(|(_, bm)| m > bm) {
                    best_c = Some((ci, m));
                }
            }
            if let Some((ci, _)) = best_c {
                greedy[ci].absorb(&mut single);
            } else {
                greedy.push(single);
            }
        }
        if greedy.len() <= EXACT_AGGLOMERATIVE_LIMIT {
            agglomerative_cached(&mut greedy);
        }
        greedy
    };

    clusters.retain(|c| c.active && !c.members.is_empty());
    for c in &mut clusters {
        c.members.sort_unstable();
    }
    clusters.sort_by(|a, b| {
        b.members
            .len()
            .cmp(&a.members.len())
            .then_with(|| a.members.first().cmp(&b.members.first()))
    });

    clusters
        .into_iter()
        .map(|c| {
            c.members
                .into_iter()
                .map(|idx| (faces[idx].0.clone(), faces[idx].1.box_uv))
                .collect()
        })
        .collect()
}

/// Computes the 16-D fallback appearance descriptor for an arbitrary normalized UV face box
/// `[u0, v0, u1, v1]` in an `rgb8` image.
#[cfg(feature = "onnx")]
pub(crate) fn compute_face_embedding_16_from_rgb8(
    rgb8: &[u8],
    width: u32,
    height: u32,
    box_uv: [f32; 4],
) -> [f32; 16] {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgb8.len() < w.saturating_mul(h).saturating_mul(3) {
        let mut fallback = [0.0f32; 16];
        fallback[0] = 1.0;
        return fallback;
    }

    let (ww, wh, luma, rgb) = downsample_rgb8_for_culling(rgb8, w, h, 160);
    let min_x = ((box_uv[0].clamp(0.0, 1.0) * ww as f32).floor() as usize).min(ww - 1);
    let min_y = ((box_uv[1].clamp(0.0, 1.0) * wh as f32).floor() as usize).min(wh - 1);
    let max_x = ((box_uv[2].clamp(0.0, 1.0) * ww as f32).ceil() as usize)
        .saturating_sub(1)
        .clamp(min_x, ww - 1);
    let max_y = ((box_uv[3].clamp(0.0, 1.0) * wh as f32).ceil() as usize)
        .saturating_sub(1)
        .clamp(min_y, wh - 1);

    compute_face_embedding_16(&rgb, &luma, ww, min_x, min_y, max_x, max_y)
}

fn downsample_rgb8_for_culling(
    rgb8: &[u8],
    src_w: usize,
    src_h: usize,
    max_dim: usize,
) -> (usize, usize, Vec<f32>, Vec<[f32; 3]>) {
    let long_edge = src_w.max(src_h).max(1);
    let (w, h) = if long_edge <= max_dim {
        (src_w, src_h)
    } else {
        let scale = max_dim as f32 / long_edge as f32;
        (
            ((src_w as f32 * scale).round() as usize).max(3),
            ((src_h as f32 * scale).round() as usize).max(3),
        )
    };

    let n = w * h;
    let mut rgb = vec![[0.0f32; 3]; n];
    let mut luma = vec![0.0f32; n];
    let inv_255 = 1.0 / 255.0;

    for y in 0..h {
        let y0 = (y * src_h) / h;
        let y1 = (((y + 1) * src_h) / h).max(y0 + 1).min(src_h);
        for x in 0..w {
            let x0 = (x * src_w) / w;
            let x1 = (((x + 1) * src_w) / w).max(x0 + 1).min(src_w);

            let mut sum = [0.0f32; 3];
            let mut cnt = 0.0f32;
            for sy in y0..y1 {
                let row = sy * src_w;
                for sx in x0..x1 {
                    let base = (row + sx) * 3;
                    sum[0] += rgb8[base] as f32;
                    sum[1] += rgb8[base + 1] as f32;
                    sum[2] += rgb8[base + 2] as f32;
                    cnt += 1.0;
                }
            }
            let scale = inv_255 / cnt.max(1.0);
            let r = (sum[0] * scale).clamp(0.0, 1.0);
            let g = (sum[1] * scale).clamp(0.0, 1.0);
            let b = (sum[2] * scale).clamp(0.0, 1.0);
            let idx = y * w + x;
            rgb[idx] = [r, g, b];
            luma[idx] = 0.299 * r + 0.587 * g + 0.114 * b;
        }
    }

    (w, h, luma, rgb)
}

#[inline]
fn is_skin_pixel_f32(rgb: [f32; 3]) -> bool {
    let r = rgb[0] * 255.0;
    let g = rgb[1] * 255.0;
    let b = rgb[2] * 255.0;
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    let cb = 128.0 - 0.168_736 * r - 0.331_264 * g + 0.5 * b;
    let cr = 128.0 + 0.5 * r - 0.418_688 * g - 0.081_312 * b;
    y > 42.0 && (75.0..=129.0).contains(&cb) && (131.0..=176.0).contains(&cr) && r > b + 6.0
}

/// Validates that a skin blob contains internal facial feature contrast (eyes/brows/mouth)
/// rather than being a completely flat uniformly colored region.
fn has_face_internal_contrast(
    rgb: &[[f32; 3]],
    luma: &[f32],
    w: usize,
    min_x: usize,
    min_y: usize,
    max_x: usize,
    max_y: usize,
) -> bool {
    let bw = max_x - min_x + 1;
    let bh = max_y - min_y + 1;

    // Inspect interior (12% inset) so background corners of the oval bbox don't spoof contrast.
    let ix0 = min_x + (bw / 8);
    let ix1 = max_x.saturating_sub(bw / 8).max(ix0);
    let eye_y0 = min_y + (bh * 18) / 100;
    let eye_y1 = (min_y + (bh * 55) / 100).min(max_y);
    let mouth_y0 = min_y + (bh * 58) / 100;
    let mouth_y1 = (min_y + (bh * 90) / 100).min(max_y);

    let region_range = |y0: usize, y1: usize| -> (f32, f32) {
        let mut min_l = f32::INFINITY;
        let mut max_l = f32::NEG_INFINITY;
        let mut min_rg = f32::INFINITY;
        let mut max_rg = f32::NEG_INFINITY;
        for y in y0..=y1 {
            let row = y * w;
            for x in ix0..=ix1 {
                let l = luma[row + x];
                let rg = rgb[row + x][0] - rgb[row + x][1];
                min_l = min_l.min(l);
                max_l = max_l.max(l);
                min_rg = min_rg.min(rg);
                max_rg = max_rg.max(rg);
            }
        }
        ((max_l - min_l).max(0.0), (max_rg - min_rg).max(0.0))
    };

    let (eye_l_span, eye_c_span) = region_range(eye_y0, eye_y1);
    let (mouth_l_span, mouth_c_span) = region_range(mouth_y0, mouth_y1);

    let eye_ok = eye_l_span >= 0.08 || eye_c_span >= 0.06;
    let mouth_ok = mouth_l_span >= 0.06 || mouth_c_span >= 0.05;
    eye_ok && mouth_ok
}

/// Extracts a 16-dimensional L2-normalized descriptor across 4 horizontal facial bands
/// (forehead, eyes, mid-face/cheeks, mouth/chin), encoding mean centered RGB and gradient
/// energy per band for strong person discrimination.
fn compute_face_embedding_16(
    rgb: &[[f32; 3]],
    luma: &[f32],
    w: usize,
    min_x: usize,
    min_y: usize,
    max_x: usize,
    max_y: usize,
) -> [f32; 16] {
    let bh = (max_y - min_y + 1).max(1);
    let mut emb = [0.0f32; 16];

    for band in 0..4 {
        let y0 = min_y + (band * bh) / 4;
        let y1 = (min_y + ((band + 1) * bh) / 4).max(y0 + 1).min(max_y + 1);

        let mut sum_r = 0.0f32;
        let mut sum_g = 0.0f32;
        let mut sum_b = 0.0f32;
        let mut sum_grad = 0.0f32;
        let mut cnt = 0.0f32;

        for y in y0..y1 {
            let row = y * w;
            let yp = (y + 1).min(max_y) * w;
            for x in min_x..=max_x {
                let px = rgb[row + x];
                sum_r += px[0];
                sum_g += px[1];
                sum_b += px[2];
                let xp = (x + 1).min(max_x);
                let gx = luma[row + xp] - luma[row + x];
                let gy = luma[yp + x] - luma[row + x];
                sum_grad += (gx * gx + gy * gy).sqrt();
                cnt += 1.0;
            }
        }

        let inv = 1.0 / cnt.max(1.0);
        let base = band * 4;
        // Center RGB around neutral mid-gray so distinct complexions & features separate cleanly
        // under cosine similarity rather than clustering in the positive orthant.
        emb[base] = (sum_r * inv - 0.5) * 2.0;
        emb[base + 1] = (sum_g * inv - 0.5) * 2.0;
        emb[base + 2] = (sum_b * inv - 0.5) * 2.0;
        emb[base + 3] = (sum_grad * inv * 4.0) - 0.25;
    }

    let norm = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 1e-6 {
        let inv_n = 1.0 / norm;
        for v in &mut emb {
            *v *= inv_n;
        }
    } else {
        emb[0] = 1.0;
    }
    emb
}

#[inline]
fn l2_norm_slice(v: &[f32]) -> f32 {
    v.iter().map(|&x| x * x).sum::<f32>().sqrt()
}

#[inline]
fn dot_16(a: &[f32; 16], b: &[f32; 16]) -> f32 {
    let mut dot = 0.0f32;
    for k in 0..16 {
        dot += a[k] * b[k];
    }
    dot
}

#[inline]
fn dot_slice(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn cluster_faces_handles_large_catalog_quickly() {
        // 400 faces spanning 8 distinct synthetic identities (50 faces each) + verify < 100ms.
        let mut faces = Vec::with_capacity(400);
        for person in 0..8usize {
            let mut base = [0.0f32; 16];
            base[person * 2] = 1.0;
            base[person * 2 + 1] = 0.25;
            let norm = l2_norm_slice(&base);
            for v in &mut base {
                *v /= norm;
            }
            for sample in 0..50usize {
                let mut emb = base;
                let jitter = ((sample as f32) - 25.0) * 0.002;
                emb[(person * 2 + 1) % 16] += jitter;
                let n = l2_norm_slice(&emb);
                for v in &mut emb {
                    *v /= n;
                }
                faces.push((
                    PathBuf::from(format!("img_{person}_{sample}.raw")),
                    DetectedFace {
                        box_uv: [0.2, 0.2, 0.4, 0.4],
                        embedding: emb,
                        neural_embedding: None,
                    },
                ));
            }
        }

        let start = Instant::now();
        let clusters = cluster_faces(&faces, 0.85);
        let elapsed = start.elapsed();

        assert_eq!(clusters.len(), 8, "expected 8 distinct person clusters");
        assert!(
            clusters.iter().all(|c| c.len() == 50),
            "expected 50 faces per cluster"
        );
        assert!(
            elapsed.as_millis() < 100,
            "400-face clustering took {} ms (budget < 100 ms)",
            elapsed.as_millis()
        );

        // Also smoke-test the >500 greedy centroid path (1,200 faces -> 12 identities).
        let mut large_faces = Vec::with_capacity(1200);
        for person in 0..12usize {
            let mut base = [0.0f32; 16];
            base[person] = 1.0;
            base[(person + 4) % 16] = 0.15;
            let norm = l2_norm_slice(&base);
            for v in &mut base {
                *v /= norm;
            }
            for sample in 0..100usize {
                large_faces.push((
                    PathBuf::from(format!("big_{person}_{sample}.raw")),
                    DetectedFace {
                        box_uv: [0.1, 0.1, 0.3, 0.3],
                        embedding: base,
                        neural_embedding: None,
                    },
                ));
            }
        }
        let start_big = Instant::now();
        let big_clusters = cluster_faces(&large_faces, 0.85);
        assert_eq!(big_clusters.len(), 12);
        assert!(big_clusters.iter().all(|c| c.len() == 100));
        assert!(
            start_big.elapsed().as_millis() < 100,
            "1200-face clustering took {} ms",
            start_big.elapsed().as_millis()
        );
    }
}
