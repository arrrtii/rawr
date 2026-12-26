//! Fast, offline semantic mask generation (Subject, Sky, Background, Depth, and
//! Landscape: Mountains, Water, Vegetation, Architecture).
//!
//! Operates directly on developed sRGB `RGBA16` previews by downsampling with
//! area averaging to a compact working resolution (e.g., 256 px long edge),
//! extracting perceptual luminance/chroma/directional-gradient/texture cues,
//! running target-specific region & saliency analysis, and refining alpha edges
//! with an O(N) edge-aware guided filter.

use crate::models::{AiModelKind, ModelManager};
use rawr_core::{MaskCombineOp, SubMask};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::time::Instant;
use tracing::debug;

/// Semantic target for automatic AI raster mask generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AiMaskTarget {
    Subject,
    Sky,
    Background,
    Depth,
    LandscapeMountains,
    LandscapeWater,
    LandscapeVegetation,
    LandscapeArchitecture,
}

impl AiMaskTarget {
    /// Core primary semantic mask targets (`Subject`, `Sky`, `Background`, `Depth`).
    pub const PRIMARY: [Self; 4] = [Self::Subject, Self::Sky, Self::Background, Self::Depth];

    /// Studio AI Select Landscape semantic mask targets.
    pub const LANDSCAPE: [Self; 4] = [
        Self::LandscapeMountains,
        Self::LandscapeWater,
        Self::LandscapeVegetation,
        Self::LandscapeArchitecture,
    ];

    /// All supported semantic mask targets in canonical UI order.
    pub const ALL: [Self; 8] = [
        Self::Subject,
        Self::Sky,
        Self::Background,
        Self::Depth,
        Self::LandscapeMountains,
        Self::LandscapeWater,
        Self::LandscapeVegetation,
        Self::LandscapeArchitecture,
    ];

    /// Returns `true` for the 4 AI Select Landscape variants.
    pub fn is_landscape(self) -> bool {
        matches!(
            self,
            Self::LandscapeMountains
                | Self::LandscapeWater
                | Self::LandscapeVegetation
                | Self::LandscapeArchitecture
        )
    }

    /// Human-readable label attached to generated [`SubMask::Raster`] entries.
    pub fn label(self) -> &'static str {
        match self {
            Self::Subject => "AI Subject",
            Self::Sky => "AI Sky",
            Self::Background => "AI Background",
            Self::Depth => "AI Depth",
            Self::LandscapeMountains => "AI Mountains",
            Self::LandscapeWater => "AI Water",
            Self::LandscapeVegetation => "AI Vegetation",
            Self::LandscapeArchitecture => "AI Architecture",
        }
    }

    /// Stable snake_case identifier for persisting and recomputing semantic AI masks.
    pub fn target_id(self) -> &'static str {
        match self {
            Self::Subject => "subject",
            Self::Sky => "sky",
            Self::Background => "background",
            Self::Depth => "depth",
            Self::LandscapeMountains => "landscape_mountains",
            Self::LandscapeWater => "landscape_water",
            Self::LandscapeVegetation => "landscape_vegetation",
            Self::LandscapeArchitecture => "landscape_architecture",
        }
    }

    /// Parses a persisted [`AiMaskTarget::target_id`] string back into an [`AiMaskTarget`].
    pub fn from_target_id(id: &str) -> Option<Self> {
        match id {
            "subject" => Some(Self::Subject),
            "sky" => Some(Self::Sky),
            "background" => Some(Self::Background),
            "depth" => Some(Self::Depth),
            "landscape_mountains" => Some(Self::LandscapeMountains),
            "landscape_water" => Some(Self::LandscapeWater),
            "landscape_vegetation" => Some(Self::LandscapeVegetation),
            "landscape_architecture" => Some(Self::LandscapeArchitecture),
            _ => None,
        }
    }

    /// Compact button label for grouped UI rows (e.g. `"Mountains"` inside an `"AI Landscape:"` row).
    pub fn short_label(self) -> &'static str {
        match self {
            Self::Subject => "Subject",
            Self::Sky => "Sky",
            Self::Background => "Background",
            Self::Depth => "Depth",
            Self::LandscapeMountains => "Mountains",
            Self::LandscapeWater => "Water",
            Self::LandscapeVegetation => "Vegetation",
            Self::LandscapeArchitecture => "Architecture",
        }
    }
}

/// Generated raster alpha mask ready to convert into a [`SubMask::Raster`].
#[derive(Debug, Clone)]
pub struct GeneratedMask {
    pub target: AiMaskTarget,
    pub width: u32,
    pub height: u32,
    /// Row-major `width * height` alpha coverage bytes (`0` = transparent, `255` = full effect).
    pub alpha_r8: Vec<u8>,
    pub engine_label: String,
    pub elapsed_ms: f32,
}

impl GeneratedMask {
    /// Wraps this raster mask into a [`SubMask::Raster`] with the requested boolean op,
    /// tagging its semantic [`rawr_core::AiMaskSource::Target`] for later recomputation.
    pub fn into_submask(self, op: MaskCombineOp) -> SubMask {
        let source = rawr_core::AiMaskSource::Target {
            target_id: self.target.target_id().to_owned(),
        };
        self.into_submask_with_source(op, Some(source))
    }

    /// Wraps this raster mask into a [`SubMask::Raster`] with an explicit semantic
    /// [`rawr_core::AiMaskSource`] (e.g. `People`, `UnderEyes`, or `ObjectBox`).
    pub fn into_submask_with_source(
        self,
        op: MaskCombineOp,
        source: Option<rawr_core::AiMaskSource>,
    ) -> SubMask {
        SubMask::Raster {
            label: self.target.label().to_owned(),
            width: self.width,
            height: self.height,
            alpha_r8: self.alpha_r8,
            op,
            source,
        }
    }
}

/// Compact working image features extracted from the downsampled preview.
struct FeatureImage {
    w: usize,
    h: usize,
    rgb: Vec<[f32; 3]>,
    luma: Vec<f32>,
    grad: Vec<f32>,
    grad_x: Vec<f32>,
    grad_y: Vec<f32>,
    texture: Vec<f32>,
}

/// Generates an offline semantic alpha mask (`Subject`, `Sky`, `Background`, `Depth`,
/// or `Landscape*`) from an sRGB `RGBA16` image buffer (`0..=65535` per channel).
///
/// The output dimensions preserve the source aspect ratio with the long edge
/// capped at `mask_size` (e.g. `256`).
pub fn generate_semantic_mask(
    rgba16_srgb: &[u16],
    src_width: u32,
    src_height: u32,
    target: AiMaskTarget,
    mask_size: u32,
) -> GeneratedMask {
    let start = Instant::now();
    let expected_len = (src_width as usize)
        .saturating_mul(src_height as usize)
        .saturating_mul(4);

    if src_width == 0 || src_height == 0 || rgba16_srgb.len() < expected_len {
        return GeneratedMask {
            target,
            width: 1,
            height: 1,
            alpha_r8: vec![0],
            engine_label: "Offline Heuristic (Empty Input)".to_owned(),
            elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
        };
    }

    let (w, h) = compute_target_dims(src_width, src_height, mask_size);
    let feat = extract_features(rgba16_srgb, src_width as usize, src_height as usize, w, h);

    let alpha_r8 = match target {
        AiMaskTarget::Sky => quantize_u8(&compute_sky_mask(&feat)),
        AiMaskTarget::Subject => quantize_u8(&compute_subject_mask(&feat)),
        AiMaskTarget::Background => {
            let subject = quantize_u8(&compute_subject_mask(&feat));
            subject
                .into_iter()
                .map(|a| 255u8.saturating_sub(a))
                .collect()
        }
        AiMaskTarget::Depth => quantize_u8(&compute_depth_mask(&feat)),
        AiMaskTarget::LandscapeMountains => {
            let sky = compute_sky_mask(&feat);
            quantize_u8(&compute_landscape_mountains_mask(&feat, &sky))
        }
        AiMaskTarget::LandscapeWater => {
            let sky = compute_sky_mask(&feat);
            quantize_u8(&compute_landscape_water_mask(&feat, &sky))
        }
        AiMaskTarget::LandscapeVegetation => {
            let sky = compute_sky_mask(&feat);
            quantize_u8(&compute_landscape_vegetation_mask(&feat, &sky))
        }
        AiMaskTarget::LandscapeArchitecture => {
            let sky = compute_sky_mask(&feat);
            quantize_u8(&compute_landscape_architecture_mask(&feat, &sky))
        }
    };

    let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
    let engine_label = match target {
        AiMaskTarget::Sky => "Offline Horizon-BFS + Guided Sky Engine".to_owned(),
        AiMaskTarget::Subject => "Offline Border-Contrast + Guided Subject Engine".to_owned(),
        AiMaskTarget::Background => "Offline Complement Background Engine".to_owned(),
        AiMaskTarget::Depth => "Offline Multi-Cue Perspective/Haze Depth Engine".to_owned(),
        AiMaskTarget::LandscapeMountains => {
            "Offline Horizon-Band + Guided Mountains Engine".to_owned()
        }
        AiMaskTarget::LandscapeWater => {
            "Offline Surface-Coherence + Guided Water Engine".to_owned()
        }
        AiMaskTarget::LandscapeVegetation => {
            "Offline Botanical-Index + Guided Vegetation Engine".to_owned()
        }
        AiMaskTarget::LandscapeArchitecture => {
            "Offline Rectilinear-Structure + Guided Architecture Engine".to_owned()
        }
    };

    debug!(
        "Generated {:?} mask ({}x{}) in {:.2} ms via {}",
        target, w, h, elapsed_ms, engine_label
    );

    GeneratedMask {
        target,
        width: w as u32,
        height: h as u32,
        alpha_r8,
        engine_label,
        elapsed_ms,
    }
}

/// Generates a semantic alpha mask using installed local ONNX models when available
/// (and compiled with the `onnx` feature), automatically falling back to the built-in
/// pure-Rust offline CV engine if the model is not installed or inference fails.
pub fn generate_semantic_mask_with_models(
    rgba16_srgb: &[u16],
    src_width: u32,
    src_height: u32,
    target: AiMaskTarget,
    mask_size: u32,
    models: &ModelManager,
) -> GeneratedMask {
    let kind = match target {
        AiMaskTarget::Subject | AiMaskTarget::Background => AiModelKind::SubjectSegmentation,
        AiMaskTarget::Sky
        | AiMaskTarget::LandscapeMountains
        | AiMaskTarget::LandscapeWater
        | AiMaskTarget::LandscapeVegetation
        | AiMaskTarget::LandscapeArchitecture => AiModelKind::SkySegmentation,
        AiMaskTarget::Depth => AiModelKind::DepthEstimation,
    };

    #[cfg(feature = "onnx")]
    if let Some((spec, model_path)) = models.resolve_installed(kind) {
        match crate::onnx_engine::infer_semantic_mask(
            rgba16_srgb,
            src_width,
            src_height,
            target,
            mask_size,
            &spec,
            &model_path,
        ) {
            Ok(mask) => return mask,
            Err(err) => {
                tracing::warn!(
                    "ONNX {:?} inference failed using {} ({err}); falling back to built-in CV engine",
                    target,
                    model_path.display()
                );
            }
        }
    }

    #[cfg(not(feature = "onnx"))]
    let _ = (kind, models);

    generate_semantic_mask(rgba16_srgb, src_width, src_height, target, mask_size)
}

pub(crate) fn compute_target_dims(src_w: u32, src_h: u32, mask_size: u32) -> (usize, usize) {
    let cap = mask_size.clamp(16, 1024);
    let max_dim = src_w.max(src_h).max(1);
    if max_dim <= cap {
        (src_w.max(1) as usize, src_h.max(1) as usize)
    } else {
        let scale = cap as f32 / max_dim as f32;
        let w = ((src_w as f32 * scale).round() as usize).max(1);
        let h = ((src_h as f32 * scale).round() as usize).max(1);
        (w, h)
    }
}

/// Area-averaging downsample + perceptual luminance, RGB Sobel gradient, and texture map.
fn extract_features(
    rgba16_srgb: &[u16],
    src_w: usize,
    src_h: usize,
    w: usize,
    h: usize,
) -> FeatureImage {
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

    // 3x3 Sobel gradient magnitude (total + directional |Gx|, |Gy|) across RGB channels.
    let mut grad = vec![0.0f32; n];
    let mut grad_x = vec![0.0f32; n];
    let mut grad_y = vec![0.0f32; n];
    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);

            let tl = rgb[ym * w + xm];
            let tc = rgb[ym * w + x];
            let tr = rgb[ym * w + xp];
            let ml = rgb[y * w + xm];
            let mr = rgb[y * w + xp];
            let bl = rgb[yp * w + xm];
            let bc = rgb[yp * w + x];
            let br = rgb[yp * w + xp];

            let mut gx_sq = 0.0f32;
            let mut gy_sq = 0.0f32;
            for c in 0..3 {
                let gx = -tl[c] + tr[c] - 2.0 * ml[c] + 2.0 * mr[c] - bl[c] + br[c];
                let gy = -tl[c] - 2.0 * tc[c] - tr[c] + bl[c] + 2.0 * bc[c] + br[c];
                gx_sq += (gx * gx) * (1.0 / 16.0);
                gy_sq += (gy * gy) * (1.0 / 16.0);
            }
            let idx = y * w + x;
            grad_x[idx] = (gx_sq / 3.0).sqrt();
            grad_y[idx] = (gy_sq / 3.0).sqrt();
            grad[idx] = ((gx_sq + gy_sq) / 3.0).sqrt();
        }
    }

    let tex_radius = (w.min(h) / 64).clamp(1, 3);
    let texture = box_blur(&grad, w, h, tex_radius);

    FeatureImage {
        w,
        h,
        rgb,
        luma,
        grad,
        grad_x,
        grad_y,
        texture,
    }
}

/// Top-connected sky segmentation combining luminance, blue/sunset/overcast chroma,
/// smoothness prior, horizon-respecting BFS flood-fill from top border, and guided feathering.
fn compute_sky_mask(feat: &FeatureImage) -> Vec<f32> {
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
fn compute_subject_mask(feat: &FeatureImage) -> Vec<f32> {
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
fn compute_depth_mask(feat: &FeatureImage) -> Vec<f32> {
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

/// Estimates per-column normalized sky-bottom horizon `y_horizon(x)` in `[0, 1]`.
/// Returns `(horizon_per_col, has_sky)`.
fn estimate_sky_horizon(sky: &[f32], w: usize, h: usize) -> (Vec<f32>, bool) {
    let mut horizon = vec![0.0f32; w];
    let mut cols_with_sky = 0usize;
    let max_scan_y = ((h as f32 * 0.85).ceil() as usize).min(h);
    let inv_h = 1.0 / (h.saturating_sub(1)).max(1) as f32;

    for x in 0..w {
        let mut last_sky_y: Option<usize> = None;
        for y in 0..max_scan_y {
            if sky[y * w + x] >= 0.45 {
                last_sky_y = Some(y);
            }
        }
        if let Some(sy) = last_sky_y {
            cols_with_sky += 1;
            horizon[x] = ((sy + 1).min(h.saturating_sub(1)) as f32) * inv_h;
        }
    }

    let has_sky = cols_with_sky * 10 >= w.max(1);
    if !has_sky {
        return (vec![0.0; w], false);
    }

    // Light 1D horizontal smoothing to suppress single-column sky jitter.
    let rad = (w / 48).clamp(1, 4);
    let mut smoothed = vec![0.0f32; w];
    for (x, dst) in smoothed.iter_mut().enumerate() {
        let x0 = x.saturating_sub(rad);
        let x1 = (x + rad).min(w - 1);
        let sum: f32 = horizon[x0..=x1].iter().sum();
        *dst = sum / (x1 - x0 + 1) as f32;
    }
    (smoothed, true)
}

/// Computes local horizontal, vertical, and diagonal edge densities via Sobel `|Gx|`, `|Gy|`
/// structure alignment so rectilinear architecture separates cleanly from organic slopes/foliage.
fn compute_orthogonal_structure(feat: &FeatureImage) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let w = feat.w;
    let h = feat.h;
    let n = w * h;
    let mut v_edge = vec![0.0f32; n];
    let mut h_edge = vec![0.0f32; n];
    let mut d_edge = vec![0.0f32; n];

    for i in 0..n {
        let gx = feat.grad_x[i];
        let gy = feat.grad_y[i];
        let align = (gx - gy).abs() / (gx + gy + 1e-4);
        let align_w = smoothstep(0.46, 0.82, align);
        v_edge[i] = (gx - 0.60 * gy).max(0.0) * align_w;
        h_edge[i] = (gy - 0.60 * gx).max(0.0) * align_w;
        d_edge[i] = gx.min(gy) * std::f32::consts::SQRT_2;
    }

    let struct_r = (w.min(h) / 14).clamp(4, 14);
    let v_dens = box_blur(&v_edge, w, h, struct_r);
    let h_dens = box_blur(&h_edge, w, h, struct_r);
    let d_dens = box_blur(&d_edge, w, h, struct_r);
    (v_dens, h_dens, d_dens)
}

#[inline]
fn rgb_hue_deg(r: f32, g: f32, b: f32) -> f32 {
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let delta = max_c - min_c;
    if delta < 1e-5 {
        return 0.0;
    }
    let h = if (max_c - r).abs() < 1e-6 {
        ((g - b) / delta).rem_euclid(6.0)
    } else if (max_c - g).abs() < 1e-6 {
        (b - r) / delta + 2.0
    } else {
        (r - g) / delta + 4.0
    };
    (h * 60.0).rem_euclid(360.0)
}

#[inline]
fn rgb_dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dr = a[0] - b[0];
    let dg = a[1] - b[1];
    let db = a[2] - b[2];
    (dr * dr + dg * dg + db * db).sqrt()
}

/// Offline AI Landscape Mountains segmentation:
/// Targets non-sky pixels in the upper-to-mid band below the sky horizon (`y >= y_horizon - 0.05`
/// and `y < 0.78`) with rocky/slate/atmospheric-haze/alpine-snow chroma and topographic
/// ridgeline texture while suppressing lush foreground foliage, flat lower water, and
/// rectilinear architecture.
fn compute_landscape_mountains_mask(feat: &FeatureImage, sky: &[f32]) -> Vec<f32> {
    let w = feat.w;
    let h = feat.h;
    let n = w * h;

    let (y_horizon, has_sky) = estimate_sky_horizon(sky, w, h);
    let broad_r = (w.min(h) / 18).clamp(2, 8);
    let broad_tex = box_blur(&feat.grad, w, h, broad_r);
    let (v_dens, h_dens, d_dens) = compute_orthogonal_structure(feat);

    let inv_h = 1.0 / (h.saturating_sub(1)).max(1) as f32;
    let mut raw = vec![0.0f32; n];

    for y in 0..h {
        let y_norm = y as f32 * inv_h;
        let upper_mid = smoothstep(0.80, 0.58, y_norm);

        for (x, &yh) in y_horizon.iter().enumerate() {
            let i = y * w + x;
            let non_sky = smoothstep(0.60, 0.12, sky[i]);
            if non_sky <= 1e-3 || upper_mid <= 1e-3 {
                continue;
            }

            let below_horizon = if has_sky {
                smoothstep(yh - 0.06, yh + 0.015, y_norm)
            } else {
                1.0
            };
            let band = below_horizon * upper_mid;

            let [r, g, b] = feat.rgb[i];
            let lum = feat.luma[i];
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            let sat = max_c - min_c;

            // Suppress lush green vegetation.
            let green_dom = (g - r.max(b)).max(0.0);
            let exg = 2.0 * g - r - b;
            let not_lush_green =
                (1.0 - smoothstep(0.03, 0.12, green_dom)) * (1.0 - smoothstep(0.07, 0.22, exg));

            // Rocky/slate/granite neutral, cool atmospheric alpine haze, or sunlit alpine rock/snow.
            let neutral_rock = (1.0 - smoothstep(0.22, 0.44, sat)) * smoothstep(0.04, 0.16, lum);
            let hazy_alpine = smoothstep(-0.02, 0.14, b - r)
                * (1.0 - smoothstep(0.28, 0.46, b - r))
                * (1.0 - smoothstep(0.26, 0.46, sat))
                * smoothstep(0.14, 0.36, lum);
            let warm_rock = smoothstep(0.01, 0.14, r - b)
                * (1.0 - smoothstep(0.32, 0.54, sat))
                * smoothstep(0.12, 0.32, lum);
            let rock_chroma = neutral_rock.max(hazy_alpine).max(warm_rock) * not_lush_green;

            // Topographic gradient / ridgeline texture (suppresses completely flat surfaces).
            let local_topo = broad_tex[i].max(feat.texture[i] * 1.25);
            let topo_factor = 0.28 + 0.72 * smoothstep(0.006, 0.038, local_topo);

            // Suppress flat/smooth cool water in mid-lower frame.
            let flat_water = smoothstep(0.45, 0.62, y_norm)
                * (1.0 - smoothstep(0.012, 0.04, feat.texture[i]))
                * smoothstep(0.06, 0.22, b - r);
            let not_water = 1.0 - 0.90 * flat_water;

            // Gently suppress strongly rectilinear architecture.
            let hv_geo = (v_dens[i] * h_dens[i]).sqrt();
            let ortho_sum = v_dens[i] + h_dens[i];
            let rect_ratio = ortho_sum / (ortho_sum + 1.8 * d_dens[i] + 0.008);
            let arch_cue = smoothstep(0.012, 0.036, hv_geo) * smoothstep(0.66, 0.84, rect_ratio);
            let not_arch = 1.0 - 0.85 * arch_cue;

            raw[i] =
                (non_sky * band * rock_chroma * topo_factor * not_water * not_arch).clamp(0.0, 1.0);
        }
    }

    let refine_r = (w.min(h) / 40).clamp(2, 6);
    let guided = guided_filter(&feat.luma, &raw, w, h, refine_r, 0.0025);
    guided
        .into_iter()
        .enumerate()
        .map(|(i, v)| smoothstep(0.28, 0.66, v) * smoothstep(0.72, 0.22, sky[i]))
        .collect()
}

/// Offline AI Landscape Water segmentation:
/// Excludes sky; targets mid-to-lower frame pixels (`y > 0.35`) with low horizontal variation /
/// calm or horizontally rippled surface signatures, cool blue/teal/cyan or neutral specular
/// sky-reflection chroma, low green-vegetation excess, spatial coherence, and guided refinement.
fn compute_landscape_water_mask(feat: &FeatureImage, sky: &[f32]) -> Vec<f32> {
    let w = feat.w;
    let h = feat.h;
    let n = w * h;

    // Estimate mean sky color for specular reflection matching.
    let mut sky_sum = [0.0f32; 3];
    let mut sky_w = 0.0f32;
    for i in 0..n {
        if sky[i] > 0.60 {
            let wt = sky[i];
            sky_sum[0] += feat.rgb[i][0] * wt;
            sky_sum[1] += feat.rgb[i][1] * wt;
            sky_sum[2] += feat.rgb[i][2] * wt;
            sky_w += wt;
        }
    }
    let has_sky = sky_w >= (n as f32 * 0.02);
    let sky_mean = if has_sky {
        [sky_sum[0] / sky_w, sky_sum[1] / sky_w, sky_sum[2] / sky_w]
    } else {
        [0.55, 0.62, 0.72]
    };
    let sky_lum = (0.299 * sky_mean[0] + 0.587 * sky_mean[1] + 0.114 * sky_mean[2]).max(0.15);

    let stat_r = (w.min(h) / 32).clamp(2, 6);
    let local_gx = box_blur(&feat.grad_x, w, h, stat_r);
    let local_gy = box_blur(&feat.grad_y, w, h, stat_r);
    let broad_gx = box_blur(&feat.grad_x, w, h, (stat_r * 2).clamp(3, 12));

    let inv_h = 1.0 / (h.saturating_sub(1)).max(1) as f32;
    let mut raw = vec![0.0f32; n];
    let mut non_sky_buf = vec![0.0f32; n];
    let mut not_veg_buf = vec![0.0f32; n];

    for y in 0..h {
        let y_norm = y as f32 * inv_h;
        let v_prior = smoothstep(0.32, 0.44, y_norm);

        for x in 0..w {
            let i = y * w + x;
            let non_sky = smoothstep(0.60, 0.12, sky[i]);
            non_sky_buf[i] = non_sky;

            let [r, g, b] = feat.rgb[i];
            let lum = feat.luma[i];
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            let sat = max_c - min_c;

            // Low green-vegetation excess (allows teal/turquoise where B ~= G).
            let veg_excess = (g - r.max(b)).max(0.0);
            let not_veg = 1.0 - smoothstep(0.03, 0.11, veg_excess);
            not_veg_buf[i] = not_veg;

            if non_sky <= 1e-3 || v_prior <= 1e-3 || not_veg <= 1e-3 {
                continue;
            }

            // Calm or horizontally rippled surface: low horizontal change (|Gx|),
            // moderate-to-low vertical change (|Gy|).
            let horiz_smooth = 1.0 - smoothstep(0.020, 0.085, local_gx[i]);
            let calm_vert = 1.0 - smoothstep(0.055, 0.15, local_gy[i]);
            let ripple_aniso = smoothstep(-0.015, 0.025, local_gy[i] - local_gx[i] * 0.75)
                * (1.0 - smoothstep(0.09, 0.18, local_gy[i]));
            let surface_score =
                horiz_smooth * (0.78 * calm_vert + 0.22 * calm_vert.max(ripple_aniso));

            // Cool blue / teal / cyan water signature.
            let cool_water = smoothstep(0.02, 0.14, b - r)
                * smoothstep(-0.03, 0.08, b - g * 0.85)
                * smoothstep(0.04, 0.14, b);

            // Neutral specular sky-reflection signature (requires broad horizontal smoothness
            // so vertical architectural facades do not false-trigger).
            let no_nearby_vert = 1.0 - smoothstep(0.014, 0.048, broad_gx[i]);
            let sky_refl = if has_sky {
                let lum_ratio = lum / sky_lum;
                let refl_lum_ok =
                    smoothstep(0.32, 0.55, lum_ratio) * smoothstep(1.25, 1.05, lum_ratio);
                let l_safe = lum.max(0.08);
                let refl_diff = ((r / l_safe - sky_mean[0] / sky_lum).powi(2)
                    + (g / l_safe - sky_mean[1] / sky_lum).powi(2)
                    + (b / l_safe - sky_mean[2] / sky_lum).powi(2))
                .sqrt();
                refl_lum_ok
                    * (1.0 - smoothstep(0.22, 0.55, refl_diff))
                    * no_nearby_vert
                    * smoothstep(0.42, 0.55, y_norm)
            } else {
                0.0
            };

            let neutral_spec = (1.0 - smoothstep(0.08, 0.20, sat))
                * smoothstep(0.45, 0.65, lum)
                * smoothstep(-0.02, 0.04, b - r)
                * no_nearby_vert
                * smoothstep(0.48, 0.62, y_norm);

            let chroma_score = cool_water.max(sky_refl * 0.92).max(neutral_spec * 0.85);
            raw[i] = (non_sky * v_prior * surface_score * not_veg * chroma_score).clamp(0.0, 1.0);
        }
    }

    // Spatial coherence pass to unify contiguous water bodies and reject isolated specks.
    let coh_r = (w.min(h) / 24).clamp(2, 6);
    let coh = box_blur(&raw, w, h, coh_r);
    let mut coherent = vec![0.0f32; n];
    for i in 0..n {
        coherent[i] =
            ((0.65 * raw[i] + 0.35 * coh[i]) * non_sky_buf[i] * not_veg_buf[i]).clamp(0.0, 1.0);
    }

    let refine_r = (w.min(h) / 40).clamp(2, 6);
    let guided = guided_filter(&feat.luma, &coherent, w, h, refine_r, 0.0025);
    guided
        .into_iter()
        .enumerate()
        .map(|(i, v)| smoothstep(0.24, 0.66, v) * smoothstep(0.72, 0.22, sky[i]))
        .collect()
}

/// Offline AI Landscape Vegetation segmentation:
/// Excludes sky; combines Excess Green (`2G - R - B`), normalized Green-Red difference
/// `(G - R) / (G + R + eps)`, foliage hue/chroma window (including deep pine greens and warm
/// olive/autumn foliage while rejecting neutral concrete/gray and blue sky/water), and
/// organic texture with guided edge refinement.
fn compute_landscape_vegetation_mask(feat: &FeatureImage, sky: &[f32]) -> Vec<f32> {
    let w = feat.w;
    let h = feat.h;
    let n = w * h;

    let (v_dens, h_dens, _d_dens) = compute_orthogonal_structure(feat);
    let mut raw = vec![0.0f32; n];

    for i in 0..n {
        let non_sky = smoothstep(0.60, 0.12, sky[i]);
        if non_sky <= 1e-3 {
            continue;
        }

        let [r, g, b] = feat.rgb[i];
        let max_c = r.max(g).max(b);
        let min_c = r.min(g).min(b);
        let sat = max_c - min_c;
        let hsv_sat = if max_c > 1e-4 { sat / max_c } else { 0.0 };

        // Reject neutral concrete/gray and bright blue sky / teal-blue water.
        let has_chroma = smoothstep(0.12, 0.26, hsv_sat) * smoothstep(0.025, 0.065, sat);
        let not_blue = 1.0 - smoothstep(-0.01, 0.09, b - g);

        // Botanical indices: Excess Green (absolute + brightness-normalized for deep pines) & NGRDI.
        let exg = 2.0 * g - r - b;
        let exg_norm = exg / (r + g + b + 0.08);
        let exg_score = smoothstep(0.03, 0.17, exg)
            .max(smoothstep(0.10, 0.30, exg_norm) * smoothstep(0.03, 0.09, g));

        let ngrdi = (g - r) / (g + r + 0.02);
        let ngrdi_score = smoothstep(0.01, 0.20, ngrdi);

        let hue = rgb_hue_deg(r, g, b);

        // 1. Lush greens & deep pine needles (hue ~68°..162°).
        let green_hue = smoothstep(56.0, 74.0, hue) * (1.0 - smoothstep(152.0, 172.0, hue));
        let green_foliage = green_hue
            * has_chroma
            * not_blue
            * (0.45 * exg_score + 0.35 * ngrdi_score + 0.20 * smoothstep(0.02, 0.12, g - b));

        // 2. Warm olive / yellow-green foliage (hue ~48°..78°).
        let olive_hue = smoothstep(42.0, 54.0, hue) * (1.0 - smoothstep(74.0, 88.0, hue));
        let olive_foliage = olive_hue
            * smoothstep(0.22, 0.40, hsv_sat)
            * smoothstep(0.06, 0.14, g - b)
            * (0.55 + 0.45 * smoothstep(0.010, 0.045, feat.texture[i]));

        // 3. Textured warm autumn gold/amber foliage (hue ~24°..52°); requires organic texture
        // and low orthogonal grid density so smooth brick/terracotta facades stay excluded.
        let autumn_hue = smoothstep(20.0, 28.0, hue) * (1.0 - smoothstep(48.0, 58.0, hue));
        let not_ortho_wall = 1.0 - smoothstep(0.012, 0.036, (v_dens[i] * h_dens[i]).sqrt());
        let autumn_foliage = autumn_hue
            * smoothstep(0.38, 0.58, hsv_sat)
            * smoothstep(0.16, 0.32, sat)
            * smoothstep(0.018, 0.055, feat.texture[i])
            * not_ortho_wall;

        let tex_boost = 0.80 + 0.20 * smoothstep(0.008, 0.045, feat.texture[i]);
        let botanical = (green_foliage * tex_boost)
            .max(olive_foliage * 0.92)
            .max(autumn_foliage * 0.88);

        raw[i] = (non_sky * botanical).clamp(0.0, 1.0);
    }

    let refine_r = (w.min(h) / 44).clamp(2, 5);
    let guided = guided_filter(&feat.luma, &raw, w, h, refine_r, 0.0020);
    guided
        .into_iter()
        .enumerate()
        .map(|(i, v)| smoothstep(0.22, 0.65, v) * smoothstep(0.72, 0.22, sky[i]))
        .collect()
}

/// Offline AI Landscape Architecture segmentation:
/// Excludes sky and strong green vegetation; detects strong orthogonal (horizontal + vertical)
/// edge density via Sobel `|Gx|`, `|Gy|` structure alignment combined with concrete/stone/brick/
/// glass facade plausibility, grows cleanly across bounded structural blocks, and edge-refines.
fn compute_landscape_architecture_mask(feat: &FeatureImage, sky: &[f32]) -> Vec<f32> {
    let w = feat.w;
    let h = feat.h;
    let n = w * h;

    let (v_dens, h_dens, d_dens) = compute_orthogonal_structure(feat);

    let mut seed_score = vec![0.0f32; n];
    let mut material_buf = vec![0.0f32; n];
    let mut not_veg_buf = vec![0.0f32; n];

    for i in 0..n {
        let non_sky = smoothstep(0.60, 0.12, sky[i]);
        let [r, g, b] = feat.rgb[i];
        let lum = feat.luma[i];
        let max_c = r.max(g).max(b);
        let min_c = r.min(g).min(b);
        let sat = max_c - min_c;

        // Exclude strong green vegetation.
        let green_dom = (g - r.max(b)).max(0.0);
        let exg = 2.0 * g - r - b;
        let not_veg =
            (1.0 - smoothstep(0.04, 0.14, green_dom)) * (1.0 - smoothstep(0.08, 0.24, exg));
        not_veg_buf[i] = not_veg;

        // Facade materials: low-saturation concrete/stone/glass or warm brick/sandstone.
        let concrete_glass = (1.0 - smoothstep(0.24, 0.46, sat)) * smoothstep(0.03, 0.12, lum);
        let brick_stone = smoothstep(0.02, 0.16, r - b)
            * (1.0 - smoothstep(0.44, 0.68, sat))
            * smoothstep(0.06, 0.18, lum);
        let material_ok = concrete_glass.max(brick_stone) * not_veg;
        material_buf[i] = material_ok;

        if non_sky <= 1e-3 || material_ok <= 1e-3 {
            continue;
        }

        // Orthogonal rectilinear structure: co-occurring horizontal + vertical edges dominating
        // diagonal/organic edge energy.
        let hv_geo = (v_dens[i] * h_dens[i]).sqrt();
        let hv_cooccur = smoothstep(0.005, 0.026, hv_geo);
        let ortho_sum = v_dens[i] + h_dens[i];
        let ortho_strength = smoothstep(0.012, 0.055, ortho_sum);
        let rect_ratio = ortho_sum / (ortho_sum + 1.8 * d_dens[i] + 0.006);
        let rect_purity = smoothstep(0.54, 0.80, rect_ratio);

        let ortho_score = (0.65 * hv_cooccur + 0.35 * ortho_strength) * rect_purity;
        seed_score[i] = (non_sky * material_ok * ortho_score).clamp(0.0, 1.0);
    }

    // Grow cleanly across bounded uniform facade blocks from high-confidence structural seeds.
    let mut grown = seed_score.clone();
    let mut visited = vec![false; n];
    let mut queue: VecDeque<(usize, [f32; 3], u16)> = VecDeque::new();
    let max_dist = (w.min(h) / 5).clamp(8, 36) as u16;

    for i in 0..n {
        if seed_score[i] >= 0.48 {
            visited[i] = true;
            grown[i] = grown[i].max(0.86);
            queue.push_back((i, feat.rgb[i], 0));
        }
    }

    while let Some((cur, seed_rgb, dist)) = queue.pop_front() {
        if dist >= max_dist {
            continue;
        }
        let cx = cur % w;
        let cy = cur / w;
        let cur_rgb = feat.rgb[cur];

        let neighbors = [
            (cx > 0).then(|| cur - 1),
            (cx + 1 < w).then(|| cur + 1),
            (cy > 0).then(|| cur - w),
            (cy + 1 < h).then(|| cur + w),
        ];

        for next in neighbors.into_iter().flatten() {
            if visited[next] || sky[next] >= 0.45 || material_buf[next] < 0.45 {
                continue;
            }
            let next_rgb = feat.rgb[next];
            let step_diff = rgb_dist(cur_rgb, next_rgb);
            let origin_diff = rgb_dist(seed_rgb, next_rgb);

            let smooth_panel = step_diff < 0.09 && origin_diff < 0.16 && feat.grad[next] < 0.14;
            let structural_link = seed_score[next] >= 0.30 && step_diff < 0.20;
            if !smooth_panel && !structural_link {
                continue;
            }

            visited[next] = true;
            let falloff = 1.0 - 0.22 * (dist as f32 / max_dist as f32);
            let fill_val = (0.80 * material_buf[next] * falloff).clamp(0.0, 1.0);
            grown[next] = grown[next].max(fill_val);
            queue.push_back((next, seed_rgb, dist + 1));
        }
    }

    let refine_r = (w.min(h) / 44).clamp(2, 5);
    let guided = guided_filter(&feat.luma, &grown, w, h, refine_r, 0.0020);
    guided
        .into_iter()
        .enumerate()
        .map(|(i, v)| smoothstep(0.22, 0.64, v) * smoothstep(0.72, 0.22, sky[i]) * not_veg_buf[i])
        .collect()
}

/// Extracts a downsampled perceptual luminance preview in `[0, 1]` for guided edge refinement.
#[cfg(feature = "onnx")]
#[allow(dead_code)]
pub(crate) fn extract_luma_preview(
    rgba16_srgb: &[u16],
    src_w: usize,
    src_h: usize,
    w: usize,
    h: usize,
) -> Vec<f32> {
    let mut luma = vec![0.0f32; w * h];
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
            luma[y * w + x] = 0.299 * r + 0.587 * g + 0.114 * b;
        }
    }

    luma
}

/// Extracts an area-averaged (when downsampling) or bilinearly sampled (when upsampling)
/// sRGB `[0, 1]` 3-channel RGB preview from an `RGBA16` image buffer.
#[cfg_attr(not(feature = "onnx"), allow(dead_code))]
pub(crate) fn extract_rgb_preview(
    rgba16_srgb: &[u16],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<[f32; 3]> {
    let n = dst_w.saturating_mul(dst_h);
    if src_w == 0
        || src_h == 0
        || dst_w == 0
        || dst_h == 0
        || rgba16_srgb.len() < src_w.saturating_mul(src_h).saturating_mul(4)
    {
        return vec![[0.0; 3]; n];
    }

    let mut rgb = vec![[0.0f32; 3]; n];
    let inv_u16 = 1.0 / 65535.0;

    if dst_w <= src_w && dst_h <= src_h {
        // Area-averaging downsample prevents aliasing on fine edges and foliage.
        rgb.par_chunks_exact_mut(dst_w)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let y0 = (y * src_h) / dst_h;
                let y1 = (((y + 1) * src_h) / dst_h).max(y0 + 1).min(src_h);
                for (x, dst) in dst_row.iter_mut().enumerate() {
                    let x0 = (x * src_w) / dst_w;
                    let x1 = (((x + 1) * src_w) / dst_w).max(x0 + 1).min(src_w);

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
                    *dst = [
                        (sum[0] * scale).clamp(0.0, 1.0),
                        (sum[1] * scale).clamp(0.0, 1.0),
                        (sum[2] * scale).clamp(0.0, 1.0),
                    ];
                }
            });
    } else {
        // Bilinear sampling when upscaling or mixed-axis resizing.
        let scale_x = src_w as f32 / dst_w as f32;
        let scale_y = src_h as f32 / dst_h as f32;
        let max_x = (src_w - 1) as f32;
        let max_y = (src_h - 1) as f32;

        rgb.par_chunks_exact_mut(dst_w)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
                let y0 = fy.floor() as usize;
                let y1 = (y0 + 1).min(src_h - 1);
                let wy = fy - y0 as f32;
                let wy0 = 1.0 - wy;
                let r0 = y0 * src_w;
                let r1 = y1 * src_w;

                for (x, dst) in dst_row.iter_mut().enumerate() {
                    let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
                    let x0 = fx.floor() as usize;
                    let x1 = (x0 + 1).min(src_w - 1);
                    let wx = fx - x0 as f32;
                    let wx0 = 1.0 - wx;

                    let w00 = wx0 * wy0;
                    let w10 = wx * wy0;
                    let w01 = wx0 * wy;
                    let w11 = wx * wy;

                    let i00 = (r0 + x0) * 4;
                    let i10 = (r0 + x1) * 4;
                    let i01 = (r1 + x0) * 4;
                    let i11 = (r1 + x1) * 4;

                    let r = (rgba16_srgb[i00] as f32 * w00
                        + rgba16_srgb[i10] as f32 * w10
                        + rgba16_srgb[i01] as f32 * w01
                        + rgba16_srgb[i11] as f32 * w11)
                        * inv_u16;
                    let g = (rgba16_srgb[i00 + 1] as f32 * w00
                        + rgba16_srgb[i10 + 1] as f32 * w10
                        + rgba16_srgb[i01 + 1] as f32 * w01
                        + rgba16_srgb[i11 + 1] as f32 * w11)
                        * inv_u16;
                    let b = (rgba16_srgb[i00 + 2] as f32 * w00
                        + rgba16_srgb[i10 + 2] as f32 * w10
                        + rgba16_srgb[i01 + 2] as f32 * w01
                        + rgba16_srgb[i11 + 2] as f32 * w11)
                        * inv_u16;

                    *dst = [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)];
                }
            });
    }

    rgb
}

/// Full 3-channel O(N) RGB Color-Guided Filter (He et al. 2013) with exact closed-form
/// 3×3 symmetric positive-definite covariance inversion `(Sigma_k + eps * I)^(-1)` per pixel.
///
/// Snaps coarse neural probability maps onto sharp chromatic AND luminance boundaries,
/// including iso-luminant color transitions that single-channel luminance filters miss.
#[cfg_attr(not(feature = "onnx"), allow(dead_code))]
pub(crate) fn guided_filter_rgb(
    guide_rgb: &[[f32; 3]],
    p: &[f32],
    w: usize,
    h: usize,
    radius: usize,
    eps: f32,
) -> Vec<f32> {
    let n = w.saturating_mul(h);
    if n == 0 || guide_rgb.len() < n || p.len() < n {
        return p.to_vec();
    }

    let mut ir = vec![0.0f32; n];
    let mut ig = vec![0.0f32; n];
    let mut ib = vec![0.0f32; n];
    for i in 0..n {
        ir[i] = guide_rgb[i][0];
        ig[i] = guide_rgb[i][1];
        ib[i] = guide_rgb[i][2];
    }

    let mean_r = box_blur(&ir, w, h, radius);
    let mean_g = box_blur(&ig, w, h, radius);
    let mean_b = box_blur(&ib, w, h, radius);
    let mean_p = box_blur(p, w, h, radius);

    let mut rr = vec![0.0f32; n];
    let mut rg = vec![0.0f32; n];
    let mut rb = vec![0.0f32; n];
    let mut gg = vec![0.0f32; n];
    let mut gb = vec![0.0f32; n];
    let mut bb = vec![0.0f32; n];
    let mut rp = vec![0.0f32; n];
    let mut gp = vec![0.0f32; n];
    let mut bp = vec![0.0f32; n];

    for i in 0..n {
        let r = ir[i];
        let g = ig[i];
        let b = ib[i];
        let pv = p[i];
        rr[i] = r * r;
        rg[i] = r * g;
        rb[i] = r * b;
        gg[i] = g * g;
        gb[i] = g * b;
        bb[i] = b * b;
        rp[i] = r * pv;
        gp[i] = g * pv;
        bp[i] = b * pv;
    }

    let mean_rr = box_blur(&rr, w, h, radius);
    let mean_rg = box_blur(&rg, w, h, radius);
    let mean_rb = box_blur(&rb, w, h, radius);
    let mean_gg = box_blur(&gg, w, h, radius);
    let mean_gb = box_blur(&gb, w, h, radius);
    let mean_bb = box_blur(&bb, w, h, radius);
    let mean_rp = box_blur(&rp, w, h, radius);
    let mean_gp = box_blur(&gp, w, h, radius);
    let mean_bp = box_blur(&bp, w, h, radius);

    let eps64 = (eps as f64).max(1e-8);
    let mut a_r = vec![0.0f32; n];
    let mut a_g = vec![0.0f32; n];
    let mut a_b = vec![0.0f32; n];
    let mut b_coeff = vec![0.0f32; n];

    for i in 0..n {
        let mr = mean_r[i] as f64;
        let mg = mean_g[i] as f64;
        let mb = mean_b[i] as f64;
        let mp = mean_p[i] as f64;

        // Symmetric 3x3 regularized covariance matrix (Sigma_k + eps * I).
        let v_rr = (mean_rr[i] as f64 - mr * mr).max(0.0) + eps64;
        let v_rg = mean_rg[i] as f64 - mr * mg;
        let v_rb = mean_rb[i] as f64 - mr * mb;
        let v_gg = (mean_gg[i] as f64 - mg * mg).max(0.0) + eps64;
        let v_gb = mean_gb[i] as f64 - mg * mb;
        let v_bb = (mean_bb[i] as f64 - mb * mb).max(0.0) + eps64;

        let c_rp = mean_rp[i] as f64 - mr * mp;
        let c_gp = mean_gp[i] as f64 - mg * mp;
        let c_bp = mean_bp[i] as f64 - mb * mp;

        // Exact symmetric adjugate (cofactor) entries of (Sigma_k + eps * I).
        let cof_rr = v_gg * v_bb - v_gb * v_gb;
        let cof_rg = v_gb * v_rb - v_rg * v_bb;
        let cof_rb = v_rg * v_gb - v_gg * v_rb;
        let cof_gg = v_rr * v_bb - v_rb * v_rb;
        let cof_gb = v_rg * v_rb - v_rr * v_gb;
        let cof_bb = v_rr * v_gg - v_rg * v_rg;

        let det = v_rr * cof_rr + v_rg * cof_rg + v_rb * cof_rb;
        if det.abs() > 1e-18 {
            let inv_det = 1.0 / det;
            let ar = ((cof_rr * c_rp + cof_rg * c_gp + cof_rb * c_bp) * inv_det) as f32;
            let ag = ((cof_rg * c_rp + cof_gg * c_gp + cof_gb * c_bp) * inv_det) as f32;
            let ab = ((cof_rb * c_rp + cof_gb * c_gp + cof_bb * c_bp) * inv_det) as f32;
            a_r[i] = ar;
            a_g[i] = ag;
            a_b[i] = ab;
            b_coeff[i] = mean_p[i] - (ar * mean_r[i] + ag * mean_g[i] + ab * mean_b[i]);
        } else {
            b_coeff[i] = mean_p[i];
        }
    }

    let mean_ar = box_blur(&a_r, w, h, radius);
    let mean_ag = box_blur(&a_g, w, h, radius);
    let mean_ab = box_blur(&a_b, w, h, radius);
    let mean_b_coeff = box_blur(&b_coeff, w, h, radius);

    let mut out = vec![0.0f32; n];
    for i in 0..n {
        out[i] = (mean_ar[i] * ir[i] + mean_ag[i] * ig[i] + mean_ab[i] * ib[i] + mean_b_coeff[i])
            .clamp(0.0, 1.0);
    }
    out
}

/// Fast O(N) edge-aware Guided Filter (He et al. 2013).
pub(crate) fn guided_filter(
    guide: &[f32],
    src: &[f32],
    w: usize,
    h: usize,
    radius: usize,
    eps: f32,
) -> Vec<f32> {
    let n = w * h;
    let mean_i = box_blur(guide, w, h, radius);
    let mean_p = box_blur(src, w, h, radius);

    let mut ii = vec![0.0f32; n];
    let mut ip = vec![0.0f32; n];
    for idx in 0..n {
        ii[idx] = guide[idx] * guide[idx];
        ip[idx] = guide[idx] * src[idx];
    }

    let corr_i = box_blur(&ii, w, h, radius);
    let corr_ip = box_blur(&ip, w, h, radius);

    let mut a = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    for idx in 0..n {
        let var_i = (corr_i[idx] - mean_i[idx] * mean_i[idx]).max(0.0);
        let cov_ip = corr_ip[idx] - mean_i[idx] * mean_p[idx];
        a[idx] = cov_ip / (var_i + eps);
        b[idx] = mean_p[idx] - a[idx] * mean_i[idx];
    }

    let mean_a = box_blur(&a, w, h, radius);
    let mean_b = box_blur(&b, w, h, radius);

    let mut out = vec![0.0f32; n];
    for idx in 0..n {
        out[idx] = (mean_a[idx] * guide[idx] + mean_b[idx]).clamp(0.0, 1.0);
    }
    out
}

/// Separable O(N) box blur with clamp-to-edge boundary handling.
pub(crate) fn box_blur(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let n = w * h;
    let mut tmp = vec![0.0f32; n];
    let mut out = vec![0.0f32; n];
    let r = radius as isize;
    let wi = w as isize;
    let hi = h as isize;
    let inv_win = 1.0 / (2 * radius + 1) as f32;

    // Horizontal pass using running sum.
    for y in 0..h {
        let row = y * w;
        let mut sum = 0.0f32;
        for dx in -r..=r {
            let sx = dx.clamp(0, wi - 1) as usize;
            sum += src[row + sx];
        }
        tmp[row] = sum * inv_win;
        for x in 1..w {
            let add_x = (x as isize + r).clamp(0, wi - 1) as usize;
            let rem_x = (x as isize - r - 1).clamp(0, wi - 1) as usize;
            sum += src[row + add_x] - src[row + rem_x];
            tmp[row + x] = sum * inv_win;
        }
    }

    // Vertical pass using running sum.
    for x in 0..w {
        let mut sum = 0.0f32;
        for dy in -r..=r {
            let sy = dy.clamp(0, hi - 1) as usize;
            sum += tmp[sy * w + x];
        }
        out[x] = sum * inv_win;
        for y in 1..h {
            let add_y = (y as isize + r).clamp(0, hi - 1) as usize;
            let rem_y = (y as isize - r - 1).clamp(0, hi - 1) as usize;
            sum += tmp[add_y * w + x] - tmp[rem_y * w + x];
            out[y * w + x] = sum * inv_win;
        }
    }

    out
}

fn box_blur_channel(
    rgb: &[[f32; 3]],
    channel: usize,
    w: usize,
    h: usize,
    radius: usize,
) -> Vec<f32> {
    let ch: Vec<f32> = rgb.iter().map(|p| p[channel]).collect();
    box_blur(&ch, w, h, radius)
}

#[inline]
pub(crate) fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub(crate) fn quantize_u8(src: &[f32]) -> Vec<u8> {
    src.iter()
        .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect()
}
