use super::filters::{FeatureImage, box_blur, box_blur_channel, guided_filter, smoothstep};
use std::collections::VecDeque;

/// Top-connected sky segmentation combining luminance, blue/sunset/overcast chroma,
/// smoothness prior, horizon-respecting BFS flood-fill from top border, and guided feathering.
pub(super) fn compute_sky_mask(feat: &FeatureImage) -> Vec<f32> {
    let w = feat.w;
    let h = feat.h;
    let n = w * h;

    // Step 1: Per-pixel sky likelihood.
    let mut sky_prob = vec![0.0f32; n];
    for y in 0..h {
        let y_norm = y as f32 / (h.saturating_sub(1)).max(1) as f32;
        let v_prior = smoothstep(0.92, 0.28, y_norm);

        for x in 0..w {
            let i = y * w + x;
            let [r, g, b] = feat.rgb[i];
            let lum = feat.luma[i];
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            let sat = max_c - min_c;

            // Brightness prior: sky is brighter than dark silhouettes/ground.
            let luma_score = smoothstep(0.16, 0.42, lum);

            // Sky chroma cues: blue sky, sunset orange/gold, or bright overcast/sun disc.
            let blue_sky = smoothstep(-0.02, 0.14, b - 0.5 * (r + g)) * smoothstep(0.15, 0.35, b);
            let warm_sunset = smoothstep(0.02, 0.18, r - b)
                * smoothstep(0.32, 0.62, lum)
                * smoothstep(0.18, 0.45, g);
            let bright_neutral = smoothstep(0.50, 0.80, lum) * (1.0 - smoothstep(0.18, 0.45, sat));
            let color_score = blue_sky.max(warm_sunset).max(bright_neutral);

            // Foliage penalty (strong green dominance usually indicates trees/grass).
            let green_excess = (g - r.max(b)).max(0.0);
            let foliage_penalty = 1.0 - smoothstep(0.04, 0.16, green_excess);

            // Low-texture smoothness prior.
            let smooth_score = 1.0 - smoothstep(0.08, 0.26, feat.texture[i]);

            let mut prob = (0.44 * luma_score + 0.36 * color_score + 0.20 * smooth_score)
                * (0.35 + 0.65 * v_prior)
                * foliage_penalty;

            // Strongly suppress dark silhouettes and dark ground.
            if lum < 0.22 {
                prob *= smoothstep(0.08, 0.22, lum);
            }

            sky_prob[i] = prob.clamp(0.0, 1.0);
        }
    }

    // Step 2: Top-connected BFS flood-fill from the top border so bright objects
    // below a dark horizon / mountain ridge never falsely trigger as sky.
    let mut visited = vec![false; n];
    let mut queue = VecDeque::with_capacity(w * 2);

    let seed_thresh = 0.36f32;
    for x in 0..w {
        if sky_prob[x] >= seed_thresh {
            visited[x] = true;
            queue.push_back(x);
        }
    }

    // Fallback: if top row is dark (e.g. heavy vignette), try slightly lower threshold on top 2 rows.
    if queue.is_empty() {
        let seed_rows = h.min(2);
        for y in 0..seed_rows {
            for x in 0..w {
                let idx = y * w + x;
                if sky_prob[idx] >= 0.24 && !visited[idx] {
                    visited[idx] = true;
                    queue.push_back(idx);
                }
            }
        }
    }

    let step_thresh = 0.38f32;
    while let Some(cur) = queue.pop_front() {
        let cx = cur % w;
        let cy = cur / w;
        let cur_lum = feat.luma[cur];
        let cur_rgb = feat.rgb[cur];

        let neighbors = [
            (cx > 0).then(|| cur - 1),
            (cx + 1 < w).then(|| cur + 1),
            (cy > 0).then(|| cur - w),
            (cy + 1 < h).then(|| cur + w),
        ];

        for next in neighbors.into_iter().flatten() {
            if visited[next] || sky_prob[next] < step_thresh {
                continue;
            }
            let next_lum = feat.luma[next];
            let next_rgb = feat.rgb[next];
            let lum_drop = cur_lum - next_lum;
            let rgb_diff = ((cur_rgb[0] - next_rgb[0]).powi(2)
                + (cur_rgb[1] - next_rgb[1]).powi(2)
                + (cur_rgb[2] - next_rgb[2]).powi(2))
            .sqrt();

            // Block crossing sharp horizon boundaries (bright sky -> dark ridge/ground or
            // mid-tone sunlit mountains/buildings, while allowing bright white clouds).
            if lum_drop > 0.22 && next_lum < 0.36 {
                continue;
            }
            if rgb_diff > 0.34 && next_lum < 0.68 {
                continue;
            }
            visited[next] = true;
            queue.push_back(next);
        }
    }

    // Step 3: Build raw connected sky alpha and refine with edge-aware guided filter.
    let mut raw_mask = vec![0.0f32; n];
    for i in 0..n {
        if visited[i] {
            raw_mask[i] = 0.78 + 0.22 * smoothstep(0.35, 0.72, sky_prob[i]);
        }
    }

    let radius = (w.min(h) / 48).clamp(2, 6);
    let guided = guided_filter(&feat.luma, &raw_mask, w, h, radius, 0.0025);
    guided
        .into_iter()
        .map(|v| smoothstep(0.08, 0.90, v))
        .collect()
}

/// Color distribution stats (mean + diagonal variance) for a region.
#[derive(Clone, Copy)]
struct ColorStats {
    mean: [f32; 3],
    inv_var: [f32; 3],
}

impl ColorStats {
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
        let inv_var = [
            1.0 / (var[0] * inv_n).max(min_var),
            1.0 / (var[1] * inv_n).max(min_var),
            1.0 / (var[2] * inv_n).max(min_var),
        ];
        Self { mean, inv_var }
    }

    #[inline]
    fn mahalanobis_sq(&self, rgb: [f32; 3]) -> f32 {
        let mut d2 = 0.0f32;
        for c in 0..3 {
            let d = rgb[c] - self.mean[c];
            d2 += d * d * self.inv_var[c];
        }
        d2
    }
}

/// Subject segmentation via outer-10% border background modeling, Mahalanobis color
/// contrast, edge/detail saliency, gentle center prior, and iterative guided refinement.
pub(super) fn compute_subject_mask(feat: &FeatureImage) -> Vec<f32> {
    let w = feat.w;
    let h = feat.h;
    let n = w * h;

    // Step 1: Model outer 10% border background distribution (global + per-edge strips).
    let bx = ((w as f32 * 0.10).round() as usize).clamp(1, (w / 4).max(1));
    let by = ((h as f32 * 0.10).round() as usize).clamp(1, (h / 4).max(1));

    let mut all_border = Vec::new();
    let mut top_border = Vec::new();
    let mut bottom_border = Vec::new();
    let mut left_border = Vec::new();
    let mut right_border = Vec::new();

    for y in 0..h {
        for x in 0..w {
            let is_top = y < by;
            let is_bottom = y >= h.saturating_sub(by);
            let is_left = x < bx;
            let is_right = x >= w.saturating_sub(bx);
            if is_top || is_bottom || is_left || is_right {
                let c = feat.rgb[y * w + x];
                all_border.push(c);
                if is_top {
                    top_border.push(c);
                }
                if is_bottom {
                    bottom_border.push(c);
                }
                if is_left {
                    left_border.push(c);
                }
                if is_right {
                    right_border.push(c);
                }
            }
        }
    }

    let min_var = 0.0035;
    let global_bg = ColorStats::from_samples(&all_border, min_var);
    let edge_bgs = [
        ColorStats::from_samples(&top_border, min_var),
        ColorStats::from_samples(&bottom_border, min_var),
        ColorStats::from_samples(&left_border, min_var),
        ColorStats::from_samples(&right_border, min_var),
    ];

    // Multi-scale local contrast against broad blurred surroundings.
    let broad_r = (w.min(h) / 10).clamp(3, 18);
    let blur_r = box_blur_channel(&feat.rgb, 0, w, h, broad_r);
    let blur_g = box_blur_channel(&feat.rgb, 1, w, h, broad_r);
    let blur_b = box_blur_channel(&feat.rgb, 2, w, h, broad_r);

    // Step 2: Initial saliency = Mahalanobis color contrast + detail saliency + center prior.
    let mut prob = vec![0.0f32; n];
    let mut center_priors = vec![0.0f32; n];

    for y in 0..h {
        let dy = (y as f32 / (h.saturating_sub(1)).max(1) as f32 - 0.5) * 2.0;
        for x in 0..w {
            let dx = (x as f32 / (w.saturating_sub(1)).max(1) as f32 - 0.5) * 2.0;
            let i = y * w + x;
            let rgb = feat.rgb[i];

            let center_prior = (-0.5 * (dx * dx + dy * dy) / (0.68 * 0.68)).exp();
            center_priors[i] = center_prior;

            let d2_global = global_bg.mahalanobis_sq(rgb);
            let d2_edge = edge_bgs
                .iter()
                .map(|bg| bg.mahalanobis_sq(rgb))
                .fold(f32::INFINITY, f32::min);
            // Blend minimum edge distance with global distance so gradient backdrops stay suppressed.
            let d2 = 0.55 * d2_edge + 0.45 * d2_global;
            let color_contrast = 1.0 - (-d2 / 6.5).exp();

            let detail_saliency = (feat.texture[i] * 4.5).clamp(0.0, 1.0);
            let local_contrast = ((rgb[0] - blur_r[i]).powi(2)
                + (rgb[1] - blur_g[i]).powi(2)
                + (rgb[2] - blur_b[i]).powi(2))
            .sqrt()
                * 2.2;
            let local_contrast = local_contrast.clamp(0.0, 1.0);

            let combined = 0.72 * color_contrast + 0.16 * local_contrast + 0.12 * detail_saliency;
            prob[i] = (combined * (0.28 + 0.72 * center_prior)).clamp(0.0, 1.0);
        }
    }

    // Step 3: Iterative edge-preserving GrabCut-style foreground/background refinement.
    let refine_r = (w.min(h) / 42).clamp(2, 6);
    for _ in 0..2 {
        let (fg_stats, bg_stats, fg_ratio) = estimate_weighted_fg_bg(&feat.rgb, &prob, min_var);
        if fg_ratio > 0.015 && fg_ratio < 0.92 {
            for i in 0..n {
                let d_fg = fg_stats.mahalanobis_sq(feat.rgb[i]).sqrt();
                let d_bg = bg_stats.mahalanobis_sq(feat.rgb[i]).sqrt();
                let affinity = d_bg / (d_fg + d_bg + 1e-4);
                let spatial = 0.25 + 0.75 * center_priors[i];
                prob[i] = (0.52 * prob[i] + 0.48 * affinity * spatial).clamp(0.0, 1.0);
            }
        }
        prob = guided_filter(&feat.luma, &prob, w, h, refine_r, 0.0025);
    }

    // Step 4: Clean contrast ramp + final subtle edge-preserving feathering.
    let stretched: Vec<f32> = prob
        .into_iter()
        .map(|v| smoothstep(0.18, 0.68, v))
        .collect();
    let final_r = (w.min(h) / 56).clamp(1, 4);
    guided_filter(&feat.luma, &stretched, w, h, final_r, 0.0015)
}

fn estimate_weighted_fg_bg(
    rgb: &[[f32; 3]],
    prob: &[f32],
    min_var: f32,
) -> (ColorStats, ColorStats, f32) {
    let mut fg_w = 0.0f32;
    let mut bg_w = 0.0f32;
    let mut fg_mean = [0.0f32; 3];
    let mut bg_mean = [0.0f32; 3];

    for (c, &p) in rgb.iter().zip(prob.iter()) {
        let wf = p * p;
        let wb = (1.0 - p) * (1.0 - p);
        fg_w += wf;
        bg_w += wb;
        for ch in 0..3 {
            fg_mean[ch] += wf * c[ch];
            bg_mean[ch] += wb * c[ch];
        }
    }

    let inv_fg = 1.0 / fg_w.max(1e-5);
    let inv_bg = 1.0 / bg_w.max(1e-5);
    for ch in 0..3 {
        fg_mean[ch] *= inv_fg;
        bg_mean[ch] *= inv_bg;
    }

    let mut fg_var = [0.0f32; 3];
    let mut bg_var = [0.0f32; 3];
    for (c, &p) in rgb.iter().zip(prob.iter()) {
        let wf = p * p;
        let wb = (1.0 - p) * (1.0 - p);
        for ch in 0..3 {
            let df = c[ch] - fg_mean[ch];
            let db = c[ch] - bg_mean[ch];
            fg_var[ch] += wf * df * df;
            bg_var[ch] += wb * db * db;
        }
    }

    let fg = ColorStats {
        mean: fg_mean,
        inv_var: [
            1.0 / (fg_var[0] * inv_fg).max(min_var),
            1.0 / (fg_var[1] * inv_fg).max(min_var),
            1.0 / (fg_var[2] * inv_fg).max(min_var),
        ],
    };
    let bg = ColorStats {
        mean: bg_mean,
        inv_var: [
            1.0 / (bg_var[0] * inv_bg).max(min_var),
            1.0 / (bg_var[1] * inv_bg).max(min_var),
            1.0 / (bg_var[2] * inv_bg).max(min_var),
        ],
    };
    let fg_ratio = fg_w / (fg_w + bg_w).max(1e-5);
    (fg, bg, fg_ratio)
}

/// Continuous monocular depth estimate (`1.0` = near/sharp foreground, `0.0` = distant/hazy sky).
pub(super) fn compute_depth_mask(feat: &FeatureImage) -> Vec<f32> {
    let w = feat.w;
    let h = feat.h;
    let n = w * h;

    // Local sharpness & micro-contrast (standard deviation of luma).
    let stat_r = (w.min(h) / 28).clamp(2, 8);
    let mean_l = box_blur(&feat.luma, w, h, stat_r);
    let luma_sq: Vec<f32> = feat.luma.iter().map(|&v| v * v).collect();
    let mean_l2 = box_blur(&luma_sq, w, h, stat_r);
    let local_grad = box_blur(&feat.grad, w, h, stat_r);

    // Dark-channel atmospheric haze estimate.
    let dark_raw: Vec<f32> = feat.rgb.iter().map(|c| c[0].min(c[1]).min(c[2])).collect();
    let dark_channel = box_blur(&dark_raw, w, h, (stat_r / 2).max(1));

    // Reuse sky mask to push distant sky pixels toward infinity (0.0).
    let sky = compute_sky_mask(feat);

    let mut depth = vec![0.0f32; n];
    for y in 0..h {
        let y_norm = y as f32 / (h.saturating_sub(1)).max(1) as f32;
        let persp = y_norm.powf(0.85);

        for x in 0..w {
            let i = y * w + x;
            let [r, _g, b] = feat.rgb[i];
            let local_std = (mean_l2[i] - mean_l[i] * mean_l[i]).max(0.0).sqrt();
            let micro_contrast = (local_std * 5.0).clamp(0.0, 1.0);
            let sharpness = (local_grad[i] * 6.5).clamp(0.0, 1.0);
            let detail_near = 0.5 * sharpness + 0.5 * micro_contrast;

            let blue_shift = (b - r).max(0.0);
            let haze = (blue_shift * 1.4 + dark_channel[i] * 0.65).clamp(0.0, 1.0);
            let clear_near = 1.0 - haze;

            let raw_near = 0.48 * persp + 0.28 * detail_near + 0.24 * clear_near;
            depth[i] = (raw_near * (1.0 - 0.85 * sky[i])).clamp(0.0, 1.0);
        }
    }

    // Edge-aware guided smoothing so depth respects object boundaries.
    let smooth_r = (w.min(h) / 22).clamp(3, 10);
    let smoothed = guided_filter(&feat.luma, &depth, w, h, smooth_r, 0.008);

    // Soft percentile normalization so valid scenes span a continuous [0..1] depth range.
    let mut sorted = smoothed.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let lo = sorted[(n as f32 * 0.02) as usize];
    let hi = sorted[((n as f32 * 0.98) as usize).min(n.saturating_sub(1))];
    let span = hi - lo;

    if span > 0.05 {
        smoothed
            .into_iter()
            .map(|v| ((v - lo) / span).clamp(0.0, 1.0))
            .collect()
    } else {
        smoothed
    }
}
