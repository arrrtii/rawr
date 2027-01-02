//! Fast, offline semantic mask generation (Subject, Sky, Background, Depth, and
//! Landscape: Mountains, Water, Vegetation, Architecture).
//!
//! Operates directly on developed sRGB `RGBA16` previews by downsampling with
//! area averaging to a compact working resolution (e.g., 256 px long edge),
//! extracting perceptual luminance/chroma/directional-gradient/texture cues,
//! running target-specific region & saliency analysis, and refining alpha edges
//! with an O(N) edge-aware guided filter.

mod filters;
mod landscape;
mod segmentation;

pub(crate) use filters::{box_blur, compute_target_dims, guided_filter, quantize_u8, smoothstep};
#[cfg(any(feature = "onnx", test))]
pub(crate) use filters::{extract_rgb_preview, guided_filter_rgb};

use crate::models::{AiModelKind, ModelManager};
use filters::extract_features;
use landscape::{
    compute_landscape_architecture_mask, compute_landscape_mountains_mask,
    compute_landscape_vegetation_mask, compute_landscape_water_mask,
};
use rawr_core::{MaskCombineOp, SubMask};
use segmentation::{compute_depth_mask, compute_sky_mask, compute_subject_mask};
use serde::{Deserialize, Serialize};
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
            subject_edges: matches!(&source, Some(rawr_core::AiMaskSource::Target { target_id })
                if matches!(target_id.as_str(), "subject" | "background"))
            .then(Box::default),
            depth_selection: None,
            label: self.target.label().to_owned(),
            width: self.width,
            height: self.height,
            alpha_r8: self.alpha_r8,
            op,
            source,
        }
    }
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
