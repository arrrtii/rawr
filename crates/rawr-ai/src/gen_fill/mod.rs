//! Local AI Generative Fill (prompt-driven inpainting with multiple variations).
//!
//! Supports two self-contained, opt-in local engines inside `rawr`:
//! - **Default (`OnnxRealisticVisionV51`)**: Runs directly inside RAWr's existing ONNX Runtime
//!   (`ort`) GPU engine (CUDA / TensorRT-RTX / DirectML / WebGPU / CoreML / CPU) using a staged
//!   9-channel latent diffusion pipeline (CLIP BPE tokenizer -> CLIP text encoder -> VAE encoder ->
//!   DDIM CFG UNet denoising loop -> VAE decoder) so VRAM usage stays bounded.
//! - **Optional HQ (`SdCppFlux1FillQ4`)**: Runs quantized FLUX.1 Fill GGUF weights via an
//!   opt-in on-demand `stable-diffusion.cpp` (`sd-cli`) runtime stored inside `models_dir`.
//!
//! When the prompt is empty, automatically routes to [`crate::inpaint::inpaint_object_removal`]
//! (`LaMa-512` / offline multi-scale inpaint) for fast, hallucination-free object removal.

#[cfg(any(feature = "onnx", test))]
mod onnx_pipeline;
mod postprocess;
mod roi;
#[cfg(any(feature = "onnx", test))]
mod scheduler;
mod sdcpp_pipeline;
#[cfg(test)]
mod tests;

#[cfg(feature = "onnx")]
pub(crate) use onnx_pipeline::{
    clear_gen_fill_sessions, evict_gen_fill_sessions_for_dir, evict_idle_gen_fill_sessions,
    gen_fill_session_stats, with_gen_fill_load_lock,
};
#[cfg(any(feature = "onnx", test))]
pub(crate) use scheduler::DpmPlusPlus2MKarrasScheduler;

use crate::host_spec::HostHardwareSpec;
use crate::inpaint::inpaint_object_removal;
use crate::models::{AiError, GenerativeFillBackend, GenerativeFillModelId, ModelManager};
#[cfg(feature = "onnx")]
use onnx_pipeline::run_onnx_inpaint_pipeline;
use postprocess::{
    composite_roi_feathered, enhance_sharpness_and_grain, match_border_color_subtly,
};
use roi::{compute_generative_roi, resample_mask_bilinear};
use sdcpp_pipeline::run_sdcpp_flux_fill_pipeline;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use tracing::info;

pub(super) type RoiVariantsResult = Result<(Vec<(u64, Vec<[f32; 3]>)>, String), AiError>;

/// Parameters controlling a local Generative Fill request.
#[derive(Debug, Clone)]
pub struct GenerativeFillRequest {
    pub prompt: String,
    pub negative_prompt: String,
    pub model_id: GenerativeFillModelId,
    /// When `true`, automatically picks the best installed model for the detected host GPU/VRAM
    /// (falling back to `model_id` or whichever pack is installed).
    pub auto_select_model: bool,
    /// Number of variations to generate (`1..=4`, default `3`).
    pub num_variations: usize,
    /// Base random seed (`variation_i` uses `seed.wrapping_add(i as u64)`).
    pub seed: u64,
    /// Denoising steps (`4..=50`, default `20`).
    pub steps: u32,
    /// Classifier-Free Guidance scale (default `7.5` for ONNX SD1.5; FLUX uses distilled guidance).
    pub guidance_scale: f32,
}

impl Default for GenerativeFillRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            negative_prompt: "blurry, out of focus, soft focus, smooth, painterly, cgi, 3d render, lowres, artifacts, smudge, haze, watermark"
                .to_owned(),
            model_id: GenerativeFillModelId::OnnxRealisticVisionV51,
            auto_select_model: false,
            num_variations: 3,
            seed: 42,
            steps: 20,
            guidance_scale: 7.5,
        }
    }
}

/// Single generated candidate variation composited at full image resolution.
#[derive(Debug, Clone)]
pub struct GenerativeFillCandidate {
    pub seed: u64,
    /// Row-major `width * height * 4` sRGB `RGBA16` output pixels (`0..=65535`).
    pub rgba16_srgb: Vec<u16>,
}

/// Result of a Generative Fill operation containing 1..=4 full-resolution variations.
#[derive(Debug, Clone)]
pub struct GenerativeFillResult {
    pub width: u32,
    pub height: u32,
    pub variants: Vec<GenerativeFillCandidate>,
    pub engine_label: String,
}

/// Progress update emitted during Generative Fill inference.
#[derive(Debug, Clone)]
pub struct GenerativeFillProgress {
    pub variation_index: usize,
    pub variation_count: usize,
    pub step: u32,
    pub total_steps: u32,
    pub stage: String,
}

/// Runs local AI Generative Fill over the masked region of an sRGB `RGBA16` image.
///
/// - Empty prompt: delegates directly to [`inpaint_object_removal`] (LaMa-512 / built-in fallback).
/// - Non-empty prompt: resolves `request.model_id` (defaulting to ONNX Realistic Vision V5.1, or
///   optional FLUX.1 Fill GGUF when selected/installed) and returns `1..=4` feathered full-res
///   variations. Pixels outside the feathered selection remain bit-exact.
#[allow(clippy::too_many_arguments)]
pub fn generative_fill(
    rgba16_srgb: &[u16],
    width: u32,
    height: u32,
    mask_r8: &[u8],
    mask_w: u32,
    mask_h: u32,
    request: &GenerativeFillRequest,
    models: &ModelManager,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(GenerativeFillProgress),
) -> Result<GenerativeFillResult, AiError> {
    if cancel.load(Ordering::Acquire) {
        return Err(AiError::Cancelled);
    }

    let w = width as usize;
    let h = height as usize;
    let expected_rgba = w.saturating_mul(h).saturating_mul(4);
    let expected_mask = (mask_w as usize).saturating_mul(mask_h as usize);
    if w == 0
        || h == 0
        || rgba16_srgb.len() < expected_rgba
        || mask_w == 0
        || mask_h == 0
        || mask_r8.len() < expected_mask
    {
        return Err(AiError::InvalidModel(
            "Empty image or selection mask for Generative Fill".to_owned(),
        ));
    }

    let prompt = request.prompt.trim();
    if prompt.is_empty() {
        // 1. Prefer LaMa-512 when installed (fast, sharp neural object removal).
        // 2. Otherwise, if a Generative Fill diffusion pack is installed, run it with a
        //    neutral background-continuation prompt so we get crisp texture instead of a
        //    blurry harmonic-diffusion smudge.
        // 3. Fall back to the built-in offline inpaint solver only if neither is installed.
        let lama_installed = models
            .resolve_installed(crate::models::AiModelKind::ObjectRemove)
            .is_some();
        if lama_installed || models.resolve_generative_fill(request.model_id).is_none() {
            on_progress(GenerativeFillProgress {
                variation_index: 1,
                variation_count: 1,
                step: 1,
                total_steps: 1,
                stage: "Removing masked region (LaMa / Inpaint)...".to_owned(),
            });
            let res =
                inpaint_object_removal(rgba16_srgb, width, height, mask_r8, mask_w, mask_h, models);
            return Ok(GenerativeFillResult {
                width: res.width,
                height: res.height,
                variants: vec![GenerativeFillCandidate {
                    seed: request.seed,
                    rgba16_srgb: res.rgba16_srgb,
                }],
                engine_label: res.engine_label,
            });
        }
    }

    let effective_prompt = if prompt.is_empty() {
        "sharp detailed natural photograph, crisp focus, matching surrounding texture and lighting, fine natural detail"
    } else {
        prompt
    };
    let effective_neg = if prompt.is_empty() {
        "blurry, out of focus, soft, smudge, smooth, fog, haze, object, person, text, watermark, artifacts, seam"
    } else {
        request.negative_prompt.trim()
    };

    let host_profile = HostHardwareSpec::detect().generative_fill_profile();
    let preferred_model = if request.auto_select_model {
        host_profile.recommended_model
    } else {
        request.model_id
    };

    let spec = models
        .resolve_generative_fill(preferred_model)
        .ok_or_else(|| {
            AiError::InvalidModel(format!(
                "{} is not installed yet. Download it from AI Models or the Generative Fill bar.",
                preferred_model.label()
            ))
        })?;

    // Resample selection mask to full image resolution and compute a generous context ROI
    // so diffusion understands surrounding scene lighting, horizon, and perspective.
    let full_mask = resample_mask_bilinear(mask_r8, mask_w as usize, mask_h as usize, w, h);
    let Some(roi) = compute_generative_roi(&full_mask, w, h) else {
        return Err(AiError::InvalidModel(
            "Selection mask is empty; draw a selection before running Generative Fill.".to_owned(),
        ));
    };

    let mut roi_rgb = vec![[0.0f32; 3]; roi.w * roi.h];
    let mut roi_mask = vec![0.0f32; roi.w * roi.h];
    let inv_u16 = 1.0 / 65535.0;
    for ry in 0..roi.h {
        let sy = roi.y0 + ry;
        let src_row = sy * w;
        let dst_row = ry * roi.w;
        for rx in 0..roi.w {
            let sx = roi.x0 + rx;
            let s_idx = (src_row + sx) * 4;
            roi_rgb[dst_row + rx] = [
                rgba16_srgb[s_idx] as f32 * inv_u16,
                rgba16_srgb[s_idx + 1] as f32 * inv_u16,
                rgba16_srgb[s_idx + 2] as f32 * inv_u16,
            ];
            roi_mask[dst_row + rx] = full_mask[src_row + sx];
        }
    }

    let num_variations = request.num_variations.clamp(1, 4);
    let steps = request.steps.clamp(4, 50);
    let start = Instant::now();

    let (roi_variants, engine_label) = match spec.backend {
        GenerativeFillBackend::Onnx => {
            #[cfg(feature = "onnx")]
            {
                let guidance_scale = request.guidance_scale.clamp(1.0, 20.0);
                run_onnx_inpaint_pipeline(
                    &roi_rgb,
                    &roi_mask,
                    roi.w,
                    roi.h,
                    effective_prompt,
                    effective_neg,
                    num_variations,
                    request.seed,
                    steps,
                    guidance_scale,
                    &models.generative_fill_dir(spec.id),
                    &spec.name,
                    &host_profile,
                    cancel,
                    &mut on_progress,
                )?
            }
            #[cfg(not(feature = "onnx"))]
            {
                return Err(AiError::Inference(
                    "ONNX Runtime feature is disabled in this build.".to_owned(),
                ));
            }
        }
        GenerativeFillBackend::SdCppGguf => run_sdcpp_flux_fill_pipeline(
            &roi_rgb,
            &roi_mask,
            roi.w,
            roi.h,
            effective_prompt,
            effective_neg,
            num_variations,
            request.seed,
            steps,
            models,
            spec.id,
            &spec.name,
            &host_profile,
            cancel,
            &mut on_progress,
        )?,
    };

    let mut variants = Vec::with_capacity(roi_variants.len());
    for (seed, mut filled_roi) in roi_variants {
        match_border_color_subtly(&roi_rgb, &mut filled_roi, &roi_mask, roi.w, roi.h);
        enhance_sharpness_and_grain(&roi_rgb, &mut filled_roi, &roi_mask, roi.w, roi.h, seed);
        let composited = composite_roi_feathered(
            rgba16_srgb,
            w,
            roi.x0,
            roi.y0,
            roi.w,
            roi.h,
            &filled_roi,
            &roi_mask,
        );
        variants.push(GenerativeFillCandidate {
            seed,
            rgba16_srgb: composited,
        });
    }

    info!(
        "Generative Fill produced {} variation(s) on {}x{} ROI in {:.2}s via {}",
        variants.len(),
        roi.w,
        roi.h,
        start.elapsed().as_secs_f32(),
        engine_label
    );

    Ok(GenerativeFillResult {
        width,
        height,
        variants,
        engine_label,
    })
}
