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

use crate::host_spec::{GenerativeFillAutoProfile, HostHardwareSpec};
use crate::inpaint::inpaint_object_removal;
use crate::masks::box_blur;
use crate::models::{AiError, GenerativeFillBackend, GenerativeFillModelId, ModelManager};
use rayon::prelude::*;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "onnx")]
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use tracing::{debug, info};

#[cfg(feature = "onnx")]
use crate::clip_bpe::{CLIP_MAX_TOKENS, ClipBpeTokenizer};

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
    let guidance_scale = request.guidance_scale.clamp(1.0, 20.0);
    let start = Instant::now();

    let (roi_variants, engine_label) = match spec.backend {
        GenerativeFillBackend::Onnx => {
            #[cfg(feature = "onnx")]
            {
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

#[derive(Debug, Clone, Copy)]
struct RoiBounds {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
}

/// Computes a generous, aspect-balanced context ROI around active mask pixels.
fn compute_generative_roi(full_mask: &[f32], w: usize, h: usize) -> Option<RoiBounds> {
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut active = 0usize;

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            if full_mask[row + x] >= 0.05 {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                active += 1;
            }
        }
    }
    if active == 0 {
        return None;
    }

    let mask_bw = max_x - min_x + 1;
    let mask_bh = max_y - min_y + 1;
    // Diffusion benefits from ample context (~0.75x mask span, clamped 64..=320px).
    let pad_x = ((mask_bw * 3) / 4).clamp(64, 320);
    let pad_y = ((mask_bh * 3) / 4).clamp(64, 320);

    let mut x0 = min_x.saturating_sub(pad_x);
    let mut y0 = min_y.saturating_sub(pad_y);
    let mut x1 = (max_x + pad_x + 1).min(w);
    let mut y1 = (max_y + pad_y + 1).min(h);
    let mut rw = x1 - x0;
    let mut rh = y1 - y0;

    // Keep ROI reasonably close to square (<= 1.6:1) whenever image bounds permit so
    // square diffusion canvases avoid anisotropic distortion.
    if rw * 10 > rh * 16 {
        let target_h = ((rw * 10) / 16).min(h);
        let extra = target_h.saturating_sub(rh);
        y0 = y0.saturating_sub(extra / 2);
        y1 = (y1 + (extra - extra / 2)).min(h);
        let shortfall = target_h.saturating_sub(y1 - y0);
        if shortfall > 0 {
            if y0 > 0 {
                y0 = y0.saturating_sub(shortfall);
            } else {
                y1 = (y1 + shortfall).min(h);
            }
        }
        rh = y1 - y0;
    } else if rh * 10 > rw * 16 {
        let target_w = ((rh * 10) / 16).min(w);
        let extra = target_w.saturating_sub(rw);
        x0 = x0.saturating_sub(extra / 2);
        x1 = (x1 + (extra - extra / 2)).min(w);
        let shortfall = target_w.saturating_sub(x1 - x0);
        if shortfall > 0 {
            if x0 > 0 {
                x0 = x0.saturating_sub(shortfall);
            } else {
                x1 = (x1 + shortfall).min(w);
            }
        }
        rw = x1 - x0;
    }

    Some(RoiBounds {
        x0,
        y0,
        w: rw.max(1),
        h: rh.max(1),
    })
}

/// Computes model input dimensions (multiples of 64, preserving aspect ratio around `target_edge`).
fn choose_model_dimensions(roi_w: usize, roi_h: usize, target_edge: usize) -> (usize, usize) {
    let rw = roi_w.max(1) as f32;
    let rh = roi_h.max(1) as f32;
    let (mw, mh) = if rw >= rh {
        let scale = target_edge as f32 / rw;
        (target_edge as f32, (rh * scale).max(384.0))
    } else {
        let scale = target_edge as f32 / rh;
        ((rw * scale).max(384.0), target_edge as f32)
    };
    let round64 = |v: f32| -> usize { ((v / 64.0).round() as usize * 64).clamp(384, target_edge) };
    (round64(mw), round64(mh))
}

/// Aligns the mean RGB offset of generated pixels strictly from the **local boundary ring**
/// immediately outside the mask (`2..16 px`) so global ROI colors (e.g. dark trees or bright
/// peaks elsewhere in the crop) cannot skew smooth sky or backdrop blending.
fn match_border_color_subtly(
    orig: &[[f32; 3]],
    filled: &mut [[f32; 3]],
    mask: &[f32],
    w: usize,
    h: usize,
) {
    // Identify pixels inside a 14px dilated band around the mask, then sample only the
    // unmasked outer ring (`mask < 0.05` inside the dilated band).
    let ring_r = (w.min(h) / 24).clamp(6, 16);
    let dilated = box_blur(mask, w, h, ring_r);

    let mut orig_sum = [0.0f64; 3];
    let mut fill_sum = [0.0f64; 3];
    let mut w_sum = 0.0f64;

    for i in 0..mask.len() {
        if mask[i] < 0.05 && dilated[i] > 0.02 {
            let wt = dilated[i] as f64;
            for c in 0..3 {
                orig_sum[c] += orig[i][c] as f64 * wt;
                fill_sum[c] += filled[i][c] as f64 * wt;
            }
            w_sum += wt;
        }
    }
    if w_sum < 8.0 {
        return;
    }

    let inv = 1.0 / w_sum;
    let mut delta = [0.0f32; 3];
    for c in 0..3 {
        delta[c] = ((orig_sum[c] - fill_sum[c]) * inv * 0.85).clamp(-0.10, 0.10) as f32;
    }

    for px in filled.iter_mut() {
        for c in 0..3 {
            px[c] = (px[c] + delta[c]).clamp(0.0, 1.0);
        }
    }
}

/// Restores micro-contrast (subtle unsharp mask) and matches the local high-frequency film grain
/// of the surrounding unmasked ring so VAE-decoded patches match real camera RAW crispness.
fn enhance_sharpness_and_grain(
    orig: &[[f32; 3]],
    filled: &mut [[f32; 3]],
    mask: &[f32],
    w: usize,
    h: usize,
    seed: u64,
) {
    let n = w * h;
    if n == 0 {
        return;
    }

    // 1. Measure fine high-frequency luma detail (radius 1) on the surrounding unmasked ring
    //    vs inside the generated mask.
    let ring_r = (w.min(h) / 24).clamp(6, 16);
    let dilated = box_blur(mask, w, h, ring_r);

    let orig_luma: Vec<f32> = orig
        .iter()
        .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
        .collect();
    let fill_luma: Vec<f32> = filled
        .iter()
        .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
        .collect();
    let orig_blur1 = box_blur(&orig_luma, w, h, 1);
    let fill_blur1 = box_blur(&fill_luma, w, h, 1);

    let mut orig_hf_sq = 0.0f64;
    let mut orig_cnt = 0usize;
    let mut fill_hf_sq = 0.0f64;
    let mut fill_cnt = 0usize;
    for i in 0..n {
        if mask[i] < 0.05 && dilated[i] > 0.02 {
            let d = (orig_luma[i] - orig_blur1[i]) as f64;
            orig_hf_sq += d * d;
            orig_cnt += 1;
        } else if mask[i] >= 0.5 {
            let d = (fill_luma[i] - fill_blur1[i]) as f64;
            fill_hf_sq += d * d;
            fill_cnt += 1;
        }
    }

    let orig_hf_std = if orig_cnt >= 32 {
        (orig_hf_sq / orig_cnt as f64).sqrt() as f32
    } else {
        0.015
    };
    let fill_hf_std = if fill_cnt >= 32 {
        (fill_hf_sq / fill_cnt as f64).sqrt() as f32
    } else {
        orig_hf_std
    };

    // Adaptive unsharp strength: boost micro-contrast more when the patch is softer than
    // its surrounding photo texture, clamped to prevent haloing.
    let ratio = (orig_hf_std / fill_hf_std.max(0.004)).clamp(1.0, 2.2);
    let usm_amount = (0.35 + (ratio - 1.0) * 0.45).clamp(0.35, 0.85);

    // Subtle matched luma sensor grain only if surrounding photo has real high-freq texture
    // above what the VAE produced.
    let grain_sigma = ((orig_hf_std - fill_hf_std) * 0.40).clamp(0.0, 0.014);

    let blurred_rgb = box_blur_rgb(filled, w, h, 1);
    let mut rng_state = seed ^ 0xA24B_AED4_963E_E407;
    let mut next_grain = || -> f32 {
        rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // Triangular approximate Gaussian in [-1, 1]
        let a = ((z & 0xFFFF) as f32) / 65535.0;
        let b = (((z >> 16) & 0xFFFF) as f32) / 65535.0;
        (a + b - 1.0) * 1.22
    };

    for i in 0..n {
        let g = if grain_sigma > 1e-4 {
            next_grain() * grain_sigma
        } else {
            0.0
        };
        for c in 0..3 {
            let hp = filled[i][c] - blurred_rgb[i][c];
            filled[i][c] = (filled[i][c] + hp * usm_amount + g).clamp(0.0, 1.0);
        }
    }
}

/// Bilinearly resamples an `R8` mask from `(src_w, src_h)` to `(dst_w, dst_h)` in `[0.0, 1.0]`.
fn resample_mask_bilinear(
    mask_r8: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    let inv_255 = 1.0 / 255.0;
    if src_w == dst_w && src_h == dst_h {
        return mask_r8[..dst_w * dst_h]
            .par_iter()
            .map(|&v| v as f32 * inv_255)
            .collect();
    }
    let mut out = vec![0.0f32; dst_w * dst_h];
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;

    out.par_chunks_exact_mut(dst_w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (src_h - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(src_h - 1);
            let wy = fy - y0 as f32;
            let wy0 = 1.0 - wy;
            let r0 = y0 * src_w;
            let r1 = y1 * src_w;

            for (x, dst) in dst_row.iter_mut().enumerate() {
                let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(src_w - 1);
                let wx = fx - x0 as f32;
                let wx0 = 1.0 - wx;
                let v = mask_r8[r0 + x0] as f32 * (wx0 * wy0)
                    + mask_r8[r0 + x1] as f32 * (wx * wy0)
                    + mask_r8[r1 + x0] as f32 * (wx0 * wy)
                    + mask_r8[r1 + x1] as f32 * (wx * wy);
                *dst = (v * inv_255).clamp(0.0, 1.0);
            }
        });
    out
}

fn resize_rgb_bilinear(
    src: &[[f32; 3]],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<[f32; 3]> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    let mut out = vec![[0.0f32; 3]; dst_w * dst_h];
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;
    out.par_chunks_exact_mut(dst_w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (src_h - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(src_h - 1);
            let wy = fy - y0 as f32;
            let wy0 = 1.0 - wy;
            for (x, dst) in dst_row.iter_mut().enumerate() {
                let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(src_w - 1);
                let wx = fx - x0 as f32;
                let wx0 = 1.0 - wx;
                let p00 = src[y0 * src_w + x0];
                let p10 = src[y0 * src_w + x1];
                let p01 = src[y1 * src_w + x0];
                let p11 = src[y1 * src_w + x1];
                for c in 0..3 {
                    dst[c] = p00[c] * (wx0 * wy0)
                        + p10[c] * (wx * wy0)
                        + p01[c] * (wx0 * wy)
                        + p11[c] * (wx * wy);
                }
            }
        });
    out
}

fn resize_mask_f32_bilinear(
    src: &[f32],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    let mut out = vec![0.0f32; dst_w * dst_h];
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;
    for y in 0..dst_h {
        let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = fy - y0 as f32;
        let wy0 = 1.0 - wy;
        for x in 0..dst_w {
            let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = fx - x0 as f32;
            let wx0 = 1.0 - wx;
            out[y * dst_w + x] = (src[y0 * src_w + x0] * (wx0 * wy0)
                + src[y0 * src_w + x1] * (wx * wy0)
                + src[y1 * src_w + x0] * (wx0 * wy)
                + src[y1 * src_w + x1] * (wx * wy))
                .clamp(0.0, 1.0);
        }
    }
    out
}

fn catmull_rom_weight(t: f32) -> f32 {
    let a = t.abs();
    if a < 1.0 {
        1.5 * a * a * a - 2.5 * a * a + 1.0
    } else if a < 2.0 {
        -0.5 * a * a * a + 2.5 * a * a - 4.0 * a + 2.0
    } else {
        0.0
    }
}

/// Crisp Catmull-Rom bicubic resampling for restoring model output to full ROI resolution
/// without bilinear blurring.
fn resize_rgb_bicubic(
    src: &[[f32; 3]],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<[f32; 3]> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    let mut out = vec![[0.0f32; 3]; dst_w * dst_h];
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;
    let max_x = (src_w - 1) as isize;
    let max_y = (src_h - 1) as isize;

    out.par_chunks_exact_mut(dst_w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let fy = (y as f32 + 0.5) * scale_y - 0.5;
            let iy = fy.floor() as isize;
            let ty = fy - iy as f32;
            let wy = [
                catmull_rom_weight(ty + 1.0),
                catmull_rom_weight(ty),
                catmull_rom_weight(ty - 1.0),
                catmull_rom_weight(ty - 2.0),
            ];
            let ys = [
                (iy - 1).clamp(0, max_y) as usize,
                iy.clamp(0, max_y) as usize,
                (iy + 1).clamp(0, max_y) as usize,
                (iy + 2).clamp(0, max_y) as usize,
            ];

            for (x, dst) in dst_row.iter_mut().enumerate() {
                let fx = (x as f32 + 0.5) * scale_x - 0.5;
                let ix = fx.floor() as isize;
                let tx = fx - ix as f32;
                let wx = [
                    catmull_rom_weight(tx + 1.0),
                    catmull_rom_weight(tx),
                    catmull_rom_weight(tx - 1.0),
                    catmull_rom_weight(tx - 2.0),
                ];
                let xs = [
                    (ix - 1).clamp(0, max_x) as usize,
                    ix.clamp(0, max_x) as usize,
                    (ix + 1).clamp(0, max_x) as usize,
                    (ix + 2).clamp(0, max_x) as usize,
                ];

                let mut acc = [0.0f32; 3];
                for j in 0..4 {
                    let row_off = ys[j] * src_w;
                    let wj = wy[j];
                    for i in 0..4 {
                        let w_ij = wx[i] * wj;
                        let px = src[row_off + xs[i]];
                        acc[0] += px[0] * w_ij;
                        acc[1] += px[1] * w_ij;
                        acc[2] += px[2] * w_ij;
                    }
                }
                *dst = [
                    acc[0].clamp(0.0, 1.0),
                    acc[1].clamp(0.0, 1.0),
                    acc[2].clamp(0.0, 1.0),
                ];
            }
        });
    out
}

fn box_blur_rgb(src: &[[f32; 3]], w: usize, h: usize, radius: usize) -> Vec<[f32; 3]> {
    let n = w * h;
    let mut r = vec![0.0f32; n];
    let mut g = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    for (i, px) in src.iter().enumerate() {
        r[i] = px[0];
        g[i] = px[1];
        b[i] = px[2];
    }
    let br = box_blur(&r, w, h, radius);
    let bg = box_blur(&g, w, h, radius);
    let bb = box_blur(&b, w, h, radius);
    (0..n).map(|i| [br[i], bg[i], bb[i]]).collect()
}

/// Two-band frequency-separated blending (Burt-Adelson style):
/// - **Low frequencies** (lighting, sky gradients, exposure) blend smoothly over a wide feather
///   so there is no visible oval halo on smooth skies.
/// - **High frequencies** (sharp object edges, foliage, fine detail) transition over a tight 2px
///   rim so borders stay crisp with zero ghosted/blurred edge overlap.
#[allow(clippy::too_many_arguments)]
fn composite_roi_feathered(
    orig_rgba16: &[u16],
    full_w: usize,
    roi_x0: usize,
    roi_y0: usize,
    roi_w: usize,
    roi_h: usize,
    filled_roi: &[[f32; 3]],
    roi_mask: &[f32],
) -> Vec<u16> {
    let mut out = orig_rgba16.to_vec();
    let inv_u16 = 1.0 / 65535.0;

    // Extract original ROI RGB for frequency decomposition.
    let mut orig_roi = vec![[0.0f32; 3]; roi_w * roi_h];
    for ry in 0..roi_h {
        let sy = roi_y0 + ry;
        let full_row = sy * full_w;
        let roi_row = ry * roi_w;
        for rx in 0..roi_w {
            let sx = roi_x0 + rx;
            let base = (full_row + sx) * 4;
            orig_roi[roi_row + rx] = [
                orig_rgba16[base] as f32 * inv_u16,
                orig_rgba16[base + 1] as f32 * inv_u16,
                orig_rgba16[base + 2] as f32 * inv_u16,
            ];
        }
    }

    let low_r = (roi_w.min(roi_h) / 36).clamp(4, 8);
    let orig_low = box_blur_rgb(&orig_roi, roi_w, roi_h, low_r);
    let fill_low = box_blur_rgb(filled_roi, roi_w, roi_h, low_r);

    // Wide smooth mask for low-frequency color/lighting continuity.
    let wide_p1 = box_blur(roi_mask, roi_w, roi_h, low_r);
    let wide_mask = box_blur(&wide_p1, roi_w, roi_h, low_r);
    // Tight 2px mask for crisp high-frequency texture/edge transition (eliminates edge blur).
    let tight_mask = box_blur(roi_mask, roi_w, roi_h, 2);

    for ry in 0..roi_h {
        let sy = roi_y0 + ry;
        let full_row = sy * full_w;
        let roi_row = ry * roi_w;
        for rx in 0..roi_w {
            let r_idx = roi_row + rx;
            let raw_low = if roi_mask[r_idx] >= 0.99 && wide_mask[r_idx] >= 0.95 {
                1.0
            } else {
                wide_mask[r_idx].clamp(0.0, 1.0)
            };
            let a_low = raw_low * raw_low * (3.0 - 2.0 * raw_low);
            let a_hi = if roi_mask[r_idx] >= 0.95 {
                1.0
            } else {
                tight_mask[r_idx].clamp(0.0, 1.0)
            };
            if a_low <= 1e-4 && a_hi <= 1e-4 {
                continue;
            }
            let sx = roi_x0 + rx;
            let dst_base = (full_row + sx) * 4;
            for c in 0..3 {
                let low = orig_low[r_idx][c] * (1.0 - a_low) + fill_low[r_idx][c] * a_low;
                let orig_hi = orig_roi[r_idx][c] - orig_low[r_idx][c];
                let fill_hi = filled_roi[r_idx][c] - fill_low[r_idx][c];
                let hi = orig_hi * (1.0 - a_hi) + fill_hi * a_hi;
                out[dst_base + c] = ((low + hi).clamp(0.0, 1.0) * 65535.0).round() as u16;
            }
        }
    }

    out
}

/// 2nd-order DPM++ 2M Karras scheduler (`algorithm_type = "dpmsolver++"`, `use_karras_sigmas = true`)
/// matching Stable Diffusion 1.5 / Realistic Vision V5.1 (`beta_start = 0.00085`, `beta_end = 0.012`,
/// `scaled_linear`, `num_train_timesteps = 1000`, `prediction_type = epsilon`).
///
/// Produces noticeably crisper textures and finer detail than DDIM at the same step count.
#[derive(Debug, Clone)]
pub(crate) struct DpmPlusPlus2MKarrasScheduler {
    timesteps: Vec<f32>,
    alphas: Vec<f32>,
    sigmas: Vec<f32>,
    lambdas: Vec<f32>,
    prev_model_output: Option<Vec<f32>>,
    prev_h: f32,
}

impl DpmPlusPlus2MKarrasScheduler {
    pub(crate) fn new(num_inference_steps: u32) -> Self {
        const TRAIN_STEPS: usize = 1000;
        let beta_start = 0.00085f64.sqrt();
        let beta_end = 0.012f64.sqrt();
        let mut train_sigmas = Vec::with_capacity(TRAIN_STEPS);
        let mut acc = 1.0f64;
        for i in 0..TRAIN_STEPS {
            let frac = i as f64 / (TRAIN_STEPS - 1) as f64;
            let beta = (beta_start + frac * (beta_end - beta_start)).powi(2);
            acc *= 1.0 - beta;
            let sigma = ((1.0 - acc) / acc).sqrt();
            train_sigmas.push(sigma);
        }

        let steps = (num_inference_steps as usize).clamp(1, TRAIN_STEPS);
        let sigma_min = train_sigmas[0];
        let sigma_max = train_sigmas[TRAIN_STEPS - 1];
        let rho = 7.0f64;
        let inv_rho = 1.0 / rho;
        let min_inv = sigma_min.powf(inv_rho);
        let max_inv = sigma_max.powf(inv_rho);

        let mut karras_sigmas = Vec::with_capacity(steps + 1);
        for i in 0..steps {
            let ramp = if steps == 1 {
                0.0
            } else {
                i as f64 / (steps - 1) as f64
            };
            let s = (max_inv + ramp * (min_inv - max_inv)).powf(rho);
            karras_sigmas.push(s);
        }
        karras_sigmas.push(0.0);

        // Map each Karras sigma back to its exact continuous training timestep via log-sigma search.
        let mut timesteps = Vec::with_capacity(steps);
        for &s in &karras_sigmas[..steps] {
            let t = sigma_to_timestep(s, &train_sigmas);
            timesteps.push(t as f32);
        }

        // Convert Karras noise levels s = sigma_vp / alpha_vp into Variance-Preserving
        // (alpha, sigma) with alpha^2 + sigma^2 = 1 and half-log-SNR lambda = -ln(s).
        let mut alphas = Vec::with_capacity(steps + 1);
        let mut sigmas = Vec::with_capacity(steps + 1);
        let mut lambdas = Vec::with_capacity(steps + 1);
        for &s in &karras_sigmas {
            if s <= 0.0 {
                alphas.push(1.0);
                sigmas.push(0.0);
                lambdas.push(f32::INFINITY);
            } else {
                let denom = (s * s + 1.0).sqrt();
                let a = (1.0 / denom) as f32;
                let sig = (s / denom) as f32;
                alphas.push(a);
                sigmas.push(sig);
                lambdas.push((-s.ln()) as f32);
            }
        }

        Self {
            timesteps,
            alphas,
            sigmas,
            lambdas,
            prev_model_output: None,
            prev_h: 0.0,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.prev_model_output = None;
        self.prev_h = 0.0;
    }

    pub(crate) fn timesteps(&self) -> &[f32] {
        &self.timesteps
    }

    /// Performs one DPM++ 2M step (1st-order on step 0, 2nd-order multistep thereafter, exact
    /// clean-data projection on the final step where `sigma_next == 0`).
    pub(crate) fn step(&mut self, sample: &mut [f32], noise_pred: &[f32], step_index: usize) {
        let alpha_t = self.alphas[step_index];
        let sigma_t = self.sigmas[step_index];
        let alpha_next = self.alphas[step_index + 1];
        let sigma_next = self.sigmas[step_index + 1];

        // Predicted clean latent x0 = (x - sigma_t * eps) / alpha_t
        let inv_alpha_t = 1.0 / alpha_t.max(1e-6);
        let x0_pred: Vec<f32> = sample
            .iter()
            .zip(noise_pred.iter())
            .map(|(&x, &eps)| (x - sigma_t * eps) * inv_alpha_t)
            .collect();

        if sigma_next <= 1e-7 || step_index + 1 >= self.timesteps.len() {
            sample.copy_from_slice(&x0_pred);
            self.prev_model_output = Some(x0_pred);
            return;
        }

        let h = self.lambdas[step_index + 1] - self.lambdas[step_index];
        let sigma_ratio = sigma_next / sigma_t.max(1e-6);
        let exp_neg_h_minus_1 = (-h).exp() - 1.0;

        if let Some(prev_d) = &self.prev_model_output
            && self.prev_h > 1e-6
        {
            let r = self.prev_h / h.max(1e-6);
            let c1 = 1.0 + 0.5 / r;
            let c2 = 0.5 / r;
            for ((x, &d_cur), &d_prev) in sample.iter_mut().zip(x0_pred.iter()).zip(prev_d.iter()) {
                let d_bar = c1 * d_cur - c2 * d_prev;
                *x = sigma_ratio * (*x) - alpha_next * exp_neg_h_minus_1 * d_bar;
            }
        } else {
            for (x, &d_cur) in sample.iter_mut().zip(x0_pred.iter()) {
                *x = sigma_ratio * (*x) - alpha_next * exp_neg_h_minus_1 * d_cur;
            }
        }

        self.prev_model_output = Some(x0_pred);
        self.prev_h = h;
    }
}

fn sigma_to_timestep(sigma: f64, train_sigmas: &[f64]) -> f64 {
    let log_s = sigma.max(1e-8).ln();
    let idx = train_sigmas.partition_point(|&v| v < sigma);
    if idx == 0 {
        return 0.0;
    }
    if idx >= train_sigmas.len() {
        return (train_sigmas.len() - 1) as f64;
    }
    let lo = train_sigmas[idx - 1].max(1e-8).ln();
    let hi = train_sigmas[idx].max(1e-8).ln();
    let w = ((log_s - lo) / (hi - lo).max(1e-8)).clamp(0.0, 1.0);
    (idx - 1) as f64 + w
}

/// Deterministic SplitMix64 + Box-Muller standard normal `N(0, 1)` latent sampler.
fn sample_standard_normal(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut next_unit = || -> f64 {
        // Uniform in (1e-12, 1.0)
        let bits = next_u64() >> 11;
        ((bits as f64) / ((1u64 << 53) as f64)).max(1e-12)
    };

    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1 = next_unit();
        let u2 = next_unit();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < len {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}

#[cfg(feature = "onnx")]
struct CachedGenFillPack {
    pack_dir: PathBuf,
    tokenizer: ClipBpeTokenizer,
    text_encoder: ort::session::Session,
    vae_encoder: ort::session::Session,
    unet: ort::session::Session,
    vae_decoder: ort::session::Session,
    provider_label: String,
    last_used: Instant,
}

#[cfg(feature = "onnx")]
static GEN_FILL_CACHE: OnceLock<Mutex<Option<CachedGenFillPack>>> = OnceLock::new();

#[cfg(feature = "onnx")]
fn gen_fill_cache() -> &'static Mutex<Option<CachedGenFillPack>> {
    GEN_FILL_CACHE.get_or_init(|| Mutex::new(None))
}

/// Drops the cached Generative Fill ONNX sessions if idle for at least `max_idle`.
#[cfg(feature = "onnx")]
pub(crate) fn evict_idle_gen_fill_sessions(max_idle: Duration) -> usize {
    let mut guard = gen_fill_cache().lock().unwrap_or_else(|p| p.into_inner());
    if let Some(pack) = guard.as_ref()
        && pack.last_used.elapsed() >= max_idle
    {
        *guard = None;
        info!("Evicted idle Generative Fill ONNX sessions");
        return 1;
    }
    0
}

/// Immediately drops all cached Generative Fill ONNX sessions to release VRAM/RAM.
#[cfg(feature = "onnx")]
pub(crate) fn clear_gen_fill_sessions() -> usize {
    let mut guard = gen_fill_cache().lock().unwrap_or_else(|p| p.into_inner());
    usize::from(guard.take().is_some())
}

type RoiVariantsResult = Result<(Vec<(u64, Vec<[f32; 3]>)>, String), AiError>;

/// Option A (Default): In-process ONNX Runtime 9-channel latent diffusion inpainting with
/// warm session reuse (automatically evicted after idle timeout or on GPU memory release).
#[cfg(feature = "onnx")]
#[allow(clippy::too_many_arguments)]
fn run_onnx_inpaint_pipeline(
    roi_rgb: &[[f32; 3]],
    roi_mask: &[f32],
    roi_w: usize,
    roi_h: usize,
    prompt: &str,
    negative_prompt: &str,
    num_variations: usize,
    base_seed: u64,
    steps: u32,
    guidance_scale: f32,
    pack_dir: &Path,
    model_name: &str,
    host_profile: &GenerativeFillAutoProfile,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(GenerativeFillProgress),
) -> RoiVariantsResult {
    use crate::onnx_engine::{build_session_from_file, create_typed_tensor, extract_tensor_as_f32};

    const VAE_SCALE: f32 = 0.18215;

    let target_edge = if roi_w.max(roi_h) >= 576 {
        host_profile.onnx_max_edge
    } else {
        512
    };
    let (model_w, model_h) = choose_model_dimensions(roi_w, roi_h, target_edge);
    let lat_w = model_w / 8;
    let lat_h = model_h / 8;
    let lat_hw = lat_w * lat_h;

    let mut cache_guard = gen_fill_cache().lock().unwrap_or_else(|p| p.into_inner());
    let need_load = cache_guard.as_ref().is_none_or(|c| c.pack_dir != pack_dir);
    if need_load {
        *cache_guard = None;
        on_progress(GenerativeFillProgress {
            variation_index: 1,
            variation_count: num_variations,
            step: 0,
            total_steps: steps,
            stage: "Loading Generative Fill ONNX models...".to_owned(),
        });
        let tokenizer = ClipBpeTokenizer::from_files(
            &pack_dir.join("tokenizer/vocab.json"),
            &pack_dir.join("tokenizer/merges.txt"),
        )?;
        let (text_encoder, _) = build_session_from_file(&pack_dir.join("text_encoder/model.onnx"))?;
        if cancel.load(Ordering::Acquire) {
            return Err(AiError::Cancelled);
        }
        let (vae_encoder, _) = build_session_from_file(&pack_dir.join("vae_encoder/model.onnx"))?;
        if cancel.load(Ordering::Acquire) {
            return Err(AiError::Cancelled);
        }
        let (unet, unet_provider) = build_session_from_file(&pack_dir.join("unet/model.onnx"))?;
        if cancel.load(Ordering::Acquire) {
            return Err(AiError::Cancelled);
        }
        let (vae_decoder, _) = build_session_from_file(&pack_dir.join("vae_decoder/model.onnx"))?;
        *cache_guard = Some(CachedGenFillPack {
            pack_dir: pack_dir.to_path_buf(),
            tokenizer,
            text_encoder,
            vae_encoder,
            unet,
            vae_decoder,
            provider_label: unet_provider.label().to_owned(),
            last_used: Instant::now(),
        });
    }

    let pack = cache_guard.as_mut().expect("cached pack loaded");
    pack.last_used = Instant::now();

    // 1. Tokenize & encode positive + negative prompts with CLIP.
    on_progress(GenerativeFillProgress {
        variation_index: 1,
        variation_count: num_variations,
        step: 0,
        total_steps: steps,
        stage: "Encoding prompt (CLIP)...".to_owned(),
    });
    let uncond_ids = pack.tokenizer.encode_padded(negative_prompt);
    let cond_ids = pack.tokenizer.encode_padded(prompt);
    if cancel.load(Ordering::Acquire) {
        return Err(AiError::Cancelled);
    }

    let mut token_batch_f32 = Vec::with_capacity(2 * CLIP_MAX_TOKENS);
    token_batch_f32.extend(uncond_ids.iter().map(|&id| id as f32));
    token_batch_f32.extend(cond_ids.iter().map(|&id| id as f32));

    let te_input_name = pack
        .text_encoder
        .inputs()
        .first()
        .map(|i| i.name().to_owned())
        .unwrap_or_else(|| "input_ids".to_owned());
    let te_dtype = pack
        .text_encoder
        .inputs()
        .first()
        .ok_or_else(|| AiError::Inference("CLIP text encoder has no inputs".to_owned()))?
        .dtype()
        .clone();
    let te_tensor = create_typed_tensor(&te_dtype, vec![2, CLIP_MAX_TOKENS], token_batch_f32)?;
    let te_outputs = pack
        .text_encoder
        .run(vec![(te_input_name, te_tensor)])
        .map_err(|e| AiError::Inference(format!("CLIP text encoder failed: {e}")))?;
    let (emb_shape, text_embeds) = extract_tensor_as_f32(&te_outputs[0])?;
    drop(te_outputs);

    let embed_dim = *emb_shape.last().unwrap_or(&768) as usize;
    debug!(
        "CLIP text embeddings: shape={:?}, provider={}",
        emb_shape, pack.provider_label
    );
    if cancel.load(Ordering::Acquire) {
        return Err(AiError::Cancelled);
    }

    // 2. Encode masked image context with VAE encoder (slightly dilate mask by 2px so generated
    // pixels cleanly extend beneath the feathered compositing rim).
    on_progress(GenerativeFillProgress {
        variation_index: 1,
        variation_count: num_variations,
        step: 0,
        total_steps: steps,
        stage: "Encoding image context (VAE)...".to_owned(),
    });
    let resized_rgb = resize_rgb_bilinear(roi_rgb, roi_w, roi_h, model_w, model_h);
    let raw_resized_mask = resize_mask_f32_bilinear(roi_mask, roi_w, roi_h, model_w, model_h);
    let dilated_mask = box_blur(&raw_resized_mask, model_w, model_h, 2);
    let binary_mask: Vec<f32> = raw_resized_mask
        .iter()
        .zip(dilated_mask.iter())
        .map(|(&m, &d)| if m >= 0.45 || d >= 0.15 { 1.0 } else { 0.0 })
        .collect();
    let mask_lat = resize_mask_f32_bilinear(&binary_mask, model_w, model_h, lat_w, lat_h)
        .into_iter()
        .map(|v| if v >= 0.35 { 1.0f32 } else { 0.0f32 })
        .collect::<Vec<_>>();

    let hw = model_w * model_h;
    let mut masked_img_nchw = vec![0.0f32; 3 * hw];
    for i in 0..hw {
        let keep = 1.0 - binary_mask[i];
        let px = resized_rgb[i];
        masked_img_nchw[i] = (px[0] * 2.0 - 1.0) * keep;
        masked_img_nchw[hw + i] = (px[1] * 2.0 - 1.0) * keep;
        masked_img_nchw[2 * hw + i] = (px[2] * 2.0 - 1.0) * keep;
    }

    let vae_enc_in_name = pack
        .vae_encoder
        .inputs()
        .first()
        .map(|i| i.name().to_owned())
        .unwrap_or_else(|| "sample".to_owned());
    let vae_enc_dtype = pack
        .vae_encoder
        .inputs()
        .first()
        .ok_or_else(|| AiError::Inference("VAE encoder has no inputs".to_owned()))?
        .dtype()
        .clone();
    let vae_enc_tensor = create_typed_tensor(
        &vae_enc_dtype,
        vec![1, 3, model_h, model_w],
        masked_img_nchw,
    )?;
    let vae_enc_out = pack
        .vae_encoder
        .run(vec![(vae_enc_in_name, vae_enc_tensor)])
        .map_err(|e| AiError::Inference(format!("VAE encoder failed: {e}")))?;
    let (_lat_shape, raw_masked_latents) = extract_tensor_as_f32(&vae_enc_out[0])?;
    drop(vae_enc_out);

    let masked_latents: Vec<f32> = raw_masked_latents[..4 * lat_hw]
        .iter()
        .map(|&v| v * VAE_SCALE)
        .collect();
    if cancel.load(Ordering::Acquire) {
        return Err(AiError::Cancelled);
    }

    // 3. Denoise all variations with DDIM + CFG on cached 9-channel UNet.
    let provider_label = pack.provider_label.clone();
    let unet_inputs_meta: Vec<(String, ort::value::ValueType)> = pack
        .unet
        .inputs()
        .iter()
        .map(|i| (i.name().to_owned(), i.dtype().clone()))
        .collect();

    let mut scheduler = DpmPlusPlus2MKarrasScheduler::new(steps);
    let timesteps_snapshot: Vec<f32> = scheduler.timesteps().to_vec();
    let mut denoised_latents: Vec<(u64, Vec<f32>)> = Vec::with_capacity(num_variations);

    for var_idx in 0..num_variations {
        scheduler.reset();
        let seed = base_seed.wrapping_add(var_idx as u64);
        let mut latents = sample_standard_normal(4 * lat_hw, seed);

        for (step_idx, &timestep) in timesteps_snapshot.iter().enumerate() {
            if cancel.load(Ordering::Acquire) {
                return Err(AiError::Cancelled);
            }
            on_progress(GenerativeFillProgress {
                variation_index: var_idx + 1,
                variation_count: num_variations,
                step: (step_idx + 1) as u32,
                total_steps: steps,
                stage: format!(
                    "Variation {}/{} · Step {}/{}",
                    var_idx + 1,
                    num_variations,
                    step_idx + 1,
                    steps
                ),
            });

            let mut sample_in = Vec::with_capacity(2 * 9 * lat_hw);
            for _ in 0..2 {
                sample_in.extend_from_slice(&latents);
                sample_in.extend_from_slice(&mask_lat);
                sample_in.extend_from_slice(&masked_latents);
            }

            let mut run_inputs = Vec::with_capacity(unet_inputs_meta.len());
            for (name, dtype) in &unet_inputs_meta {
                let lower = name.to_ascii_lowercase();
                let tensor = if lower.contains("timestep") {
                    let shape = match dtype {
                        ort::value::ValueType::Tensor { shape, .. } if shape.is_empty() => {
                            Vec::new()
                        }
                        ort::value::ValueType::Tensor { shape, .. }
                            if shape.len() == 1 && shape[0] == 2 =>
                        {
                            vec![2]
                        }
                        _ => vec![1],
                    };
                    let len = if shape.is_empty() { 1 } else { shape[0] };
                    create_typed_tensor(dtype, shape, vec![timestep; len])?
                } else if lower.contains("encoder") || lower.contains("hidden") {
                    create_typed_tensor(
                        dtype,
                        vec![2, CLIP_MAX_TOKENS, embed_dim],
                        text_embeds.clone(),
                    )?
                } else {
                    create_typed_tensor(dtype, vec![2, 9, lat_h, lat_w], sample_in.clone())?
                };
                run_inputs.push((name.clone(), tensor));
            }

            let outputs = pack
                .unet
                .run(run_inputs)
                .map_err(|e| AiError::Inference(format!("UNet step {step_idx} failed: {e}")))?;
            let (_, pred_all) = extract_tensor_as_f32(&outputs[0])?;
            drop(outputs);

            let single_len = 4 * lat_hw;
            let uncond = &pred_all[..single_len];
            let cond = &pred_all[single_len..2 * single_len];
            let mut guided = vec![0.0f32; single_len];
            for i in 0..single_len {
                guided[i] = uncond[i] + guidance_scale * (cond[i] - uncond[i]);
            }

            scheduler.step(&mut latents, &guided, step_idx);
        }

        denoised_latents.push((seed, latents));
    }

    if cancel.load(Ordering::Acquire) {
        return Err(AiError::Cancelled);
    }

    // 4. Decode all variations back to RGB ROI with cached VAE decoder.
    on_progress(GenerativeFillProgress {
        variation_index: num_variations,
        variation_count: num_variations,
        step: steps,
        total_steps: steps,
        stage: "Decoding pixels (VAE)...".to_owned(),
    });
    let vae_dec_in_name = pack
        .vae_decoder
        .inputs()
        .first()
        .map(|i| i.name().to_owned())
        .unwrap_or_else(|| "latent_sample".to_owned());
    let vae_dec_dtype = pack
        .vae_decoder
        .inputs()
        .first()
        .ok_or_else(|| AiError::Inference("VAE decoder has no inputs".to_owned()))?
        .dtype()
        .clone();

    let mut roi_results = Vec::with_capacity(denoised_latents.len());
    for (seed, latents) in denoised_latents {
        let scaled: Vec<f32> = latents.iter().map(|&v| v / VAE_SCALE).collect();
        let dec_tensor = create_typed_tensor(&vae_dec_dtype, vec![1, 4, lat_h, lat_w], scaled)?;
        let dec_out = pack
            .vae_decoder
            .run(vec![(vae_dec_in_name.clone(), dec_tensor)])
            .map_err(|e| AiError::Inference(format!("VAE decoder failed: {e}")))?;
        let (_, img_nchw) = extract_tensor_as_f32(&dec_out[0])?;
        drop(dec_out);

        let mut model_rgb = vec![[0.0f32; 3]; hw];
        for i in 0..hw {
            model_rgb[i] = [
                (img_nchw[i] * 0.5 + 0.5).clamp(0.0, 1.0),
                (img_nchw[hw + i] * 0.5 + 0.5).clamp(0.0, 1.0),
                (img_nchw[2 * hw + i] * 0.5 + 0.5).clamp(0.0, 1.0),
            ];
        }
        let filled_roi = resize_rgb_bicubic(&model_rgb, model_w, model_h, roi_w, roi_h);
        roi_results.push((seed, filled_roi));
    }

    pack.last_used = Instant::now();
    let label = format!("ONNX {model_name} • {provider_label}");
    Ok((roi_results, label))
}

/// Option B (Optional HQ): Invokes the opt-in `stable-diffusion.cpp` (`sd-cli`) binary on
/// quantized FLUX.1 Fill GGUF weights stored inside `models_dir`.
#[allow(clippy::too_many_arguments)]
fn run_sdcpp_flux_fill_pipeline(
    roi_rgb: &[[f32; 3]],
    roi_mask: &[f32],
    roi_w: usize,
    roi_h: usize,
    prompt: &str,
    negative_prompt: &str,
    num_variations: usize,
    base_seed: u64,
    steps: u32,
    models: &ModelManager,
    model_id: GenerativeFillModelId,
    model_name: &str,
    host_profile: &GenerativeFillAutoProfile,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(GenerativeFillProgress),
) -> RoiVariantsResult {
    let exe = models.find_sdcpp_executable().ok_or_else(|| {
        AiError::InvalidModel(
            "stable-diffusion.cpp runtime (sd-cli) is not installed. Download the HQ FLUX.1 Fill pack in AI Models.".to_owned(),
        )
    })?;
    let pack_dir = models.generative_fill_dir(model_id);
    let diffusion_path = pack_dir.join("flux1-fill-dev-Q4_K_S.gguf");
    let clip_l_path = pack_dir.join("clip_l.safetensors");
    let t5xxl_path = pack_dir.join("t5-v1_1-xxl-encoder-Q4_K_M.gguf");
    let vae_path = pack_dir.join("ae.safetensors");

    let run_once = |target_edge: usize,
                    offload_to_cpu: bool,
                    vae_tiling: bool,
                    on_progress: &mut dyn FnMut(GenerativeFillProgress)|
     -> RoiVariantsResult {
        let (model_w, model_h) = choose_model_dimensions(roi_w, roi_h, target_edge);
        let resized_rgb = resize_rgb_bilinear(roi_rgb, roi_w, roi_h, model_w, model_h);
        let resized_mask = resize_mask_f32_bilinear(roi_mask, roi_w, roi_h, model_w, model_h);

        let tmp_dir = std::env::temp_dir().join(format!(
            "rawr_genfill_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&tmp_dir)?;
        struct TempDirGuard(PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _guard = TempDirGuard(tmp_dir.clone());

        let init_png = tmp_dir.join("init.png");
        let mask_png = tmp_dir.join("mask.png");
        let out_base_png = tmp_dir.join("out.png");
        write_rgb_png(&init_png, &resized_rgb, model_w as u32, model_h as u32)?;
        write_mask_png(&mask_png, &resized_mask, model_w as u32, model_h as u32)?;

        if cancel.load(Ordering::Acquire) {
            return Err(AiError::Cancelled);
        }

        let mode_note = if offload_to_cpu {
            "low-VRAM"
        } else {
            "full GPU"
        };
        on_progress(GenerativeFillProgress {
            variation_index: 1,
            variation_count: num_variations,
            step: 0,
            total_steps: steps,
            stage: format!(
                "FLUX.1 Fill ({num_variations} var · {steps} steps · {model_w}x{model_h} {mode_note})..."
            ),
        });

        let mut cmd = Command::new(&exe);
        cmd.arg("--diffusion-model")
            .arg(&diffusion_path)
            .arg("--clip_l")
            .arg(&clip_l_path)
            .arg("--t5xxl")
            .arg(&t5xxl_path)
            .arg("--vae")
            .arg(&vae_path)
            .arg("--init-img")
            .arg(&init_png)
            .arg("--mask")
            .arg(&mask_png)
            .arg("-p")
            .arg(prompt)
            .arg("--cfg-scale")
            .arg("1.0")
            .arg("--guidance")
            .arg("30.0")
            .arg("--strength")
            .arg("1.0")
            .arg("--sampling-method")
            .arg("euler")
            .arg("--steps")
            .arg(steps.to_string())
            .arg("--batch-count")
            .arg(num_variations.to_string())
            .arg("--seed")
            .arg((base_seed % i64::MAX as u64).to_string())
            .arg("-W")
            .arg(model_w.to_string())
            .arg("-H")
            .arg(model_h.to_string())
            .arg("-o")
            .arg(&out_base_png)
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        if offload_to_cpu {
            cmd.arg("--offload-to-cpu");
        }
        if vae_tiling {
            cmd.arg("--vae-tiling");
        }
        if !negative_prompt.is_empty() {
            cmd.arg("-n").arg(negative_prompt);
        }

        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = cmd.spawn().map_err(|e| {
            AiError::Inference(format!(
                "Failed to launch stable-diffusion.cpp ({}): {e}",
                exe.display()
            ))
        })?;

        let status = loop {
            if cancel.load(Ordering::Acquire) {
                let _ = child.kill();
                let _ = child.wait();
                return Err(AiError::Cancelled);
            }
            if let Some(st) = child.try_wait()? {
                break st;
            }
            std::thread::sleep(Duration::from_millis(120));
        };

        if !status.success() {
            let mut stderr_buf = String::new();
            if let Some(mut err_pipe) = child.stderr.take() {
                use std::io::Read;
                let _ = err_pipe.read_to_string(&mut stderr_buf);
            }
            let tail: String = stderr_buf
                .lines()
                .rev()
                .take(6)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect::<Vec<_>>()
                .join(" | ");
            return Err(AiError::Inference(format!(
                "stable-diffusion.cpp exited with {status}: {tail}"
            )));
        }

        let mut roi_results = Vec::with_capacity(num_variations);
        for var_idx in 0..num_variations {
            let seed = base_seed.wrapping_add(var_idx as u64);
            let candidate_paths = if num_variations == 1 {
                vec![
                    out_base_png.clone(),
                    tmp_dir.join("out_0.png"),
                    tmp_dir.join("out_1.png"),
                ]
            } else {
                vec![
                    tmp_dir.join(format!("out_{var_idx}.png")),
                    tmp_dir.join(format!("out_{}.png", var_idx + 1)),
                ]
            };
            let out_png = candidate_paths
                .iter()
                .find(|p| p.is_file())
                .ok_or_else(|| {
                    AiError::Inference(format!(
                        "stable-diffusion.cpp did not produce output image for variation {}",
                        var_idx + 1
                    ))
                })?;
            let decoded = image::open(out_png)
                .map_err(|e| AiError::Inference(format!("Failed to read sd-cli output PNG: {e}")))?
                .to_rgb8();
            let (ow, oh) = decoded.dimensions();
            let model_rgb: Vec<[f32; 3]> = decoded
                .pixels()
                .map(|p| {
                    [
                        p[0] as f32 / 255.0,
                        p[1] as f32 / 255.0,
                        p[2] as f32 / 255.0,
                    ]
                })
                .collect();
            let filled_roi = resize_rgb_bicubic(&model_rgb, ow as usize, oh as usize, roi_w, roi_h);
            roi_results.push((seed, filled_roi));
        }

        let label = if offload_to_cpu {
            format!("GGUF {model_name} • stable-diffusion.cpp (low-VRAM)")
        } else {
            format!("GGUF {model_name} • stable-diffusion.cpp")
        };
        Ok((roi_results, label))
    };

    match run_once(
        host_profile.hq_max_edge,
        host_profile.hq_offload_to_cpu,
        host_profile.hq_vae_tiling,
        on_progress,
    ) {
        Ok(res) => Ok(res),
        Err(AiError::Cancelled) => Err(AiError::Cancelled),
        Err(err) if !host_profile.hq_offload_to_cpu => {
            tracing::warn!(
                "FLUX.1 Fill full-GPU run failed ({err}); retrying automatically in low-VRAM offload mode"
            );
            run_once(768, true, true, on_progress)
        }
        Err(err) => Err(err),
    }
}

fn write_rgb_png(path: &Path, rgb: &[[f32; 3]], w: u32, h: u32) -> Result<(), AiError> {
    let mut raw = Vec::with_capacity((w as usize) * (h as usize) * 3);
    for px in rgb {
        raw.push((px[0].clamp(0.0, 1.0) * 255.0).round() as u8);
        raw.push((px[1].clamp(0.0, 1.0) * 255.0).round() as u8);
        raw.push((px[2].clamp(0.0, 1.0) * 255.0).round() as u8);
    }
    let img = image::RgbImage::from_raw(w, h, raw)
        .ok_or_else(|| AiError::Inference("Failed to construct RGB PNG buffer".to_owned()))?;
    img.save(path)
        .map_err(|e| AiError::Inference(format!("Failed to write PNG {}: {e}", path.display())))
}

fn write_mask_png(path: &Path, mask: &[f32], w: u32, h: u32) -> Result<(), AiError> {
    let raw: Vec<u8> = mask
        .iter()
        .map(|&v| if v >= 0.5 { 255u8 } else { 0u8 })
        .collect();
    let img = image::GrayImage::from_raw(w, h, raw)
        .ok_or_else(|| AiError::Inference("Failed to construct mask PNG buffer".to_owned()))?;
    img.save(path).map_err(|e| {
        AiError::Inference(format!("Failed to write mask PNG {}: {e}", path.display()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dpmpp_2m_karras_decreases_timesteps_and_updates_latents() {
        let mut sched = DpmPlusPlus2MKarrasScheduler::new(20);
        assert_eq!(sched.timesteps().len(), 20);
        assert!(sched.timesteps().windows(2).all(|w| w[0] > w[1]));

        let mut latents = sample_standard_normal(64, 123);
        let before = latents.clone();
        let eps = vec![0.1f32; 64];
        sched.step(&mut latents, &eps, 0);
        sched.step(&mut latents, &eps, 1);
        assert!(latents.iter().all(|v| v.is_finite()));
        assert_ne!(latents, before);
    }

    #[test]
    fn empty_prompt_routes_to_object_removal_inpaint() {
        let w = 64u32;
        let h = 64u32;
        let mut rgba16 = vec![0u16; (w * h * 4) as usize];
        let mut mask = vec![0u8; (w * h) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = (y * w as usize + x) * 4;
                let inside = x.abs_diff(32) < 6 && y.abs_diff(32) < 6;
                rgba16[idx] = if inside { 60000 } else { 12000 };
                rgba16[idx + 1] = if inside { 2000 } else { 32000 };
                rgba16[idx + 2] = if inside { 2000 } else { 48000 };
                rgba16[idx + 3] = 65535;
                if x.abs_diff(32) < 8 && y.abs_diff(32) < 8 {
                    mask[y * w as usize + x] = 255;
                }
            }
        }
        let mgr = ModelManager::new(PathBuf::from("nonexistent_genfill_empty_prompt_dir"));
        let cancel = AtomicBool::new(false);
        let req = GenerativeFillRequest {
            prompt: "   ".to_owned(),
            ..Default::default()
        };
        let res = generative_fill(&rgba16, w, h, &mask, w, h, &req, &mgr, &cancel, |_| {})
            .expect("empty prompt should fall back cleanly to LaMa/offline inpaint");
        assert_eq!(res.variants.len(), 1);
        assert_eq!(res.variants[0].rgba16_srgb.len(), rgba16.len());
    }

    #[test]
    fn prompted_fill_without_installed_pack_returns_actionable_error() {
        let w = 32u32;
        let h = 32u32;
        let rgba16 = vec![32768u16; (w * h * 4) as usize];
        let mask = vec![255u8; (w * h) as usize];
        let mgr = ModelManager::new(PathBuf::from("nonexistent_genfill_prompt_dir"));
        let cancel = AtomicBool::new(false);
        let req = GenerativeFillRequest {
            prompt: "golden retriever sitting on grass".to_owned(),
            ..Default::default()
        };
        let err = generative_fill(&rgba16, w, h, &mask, w, h, &req, &mgr, &cancel, |_| {})
            .expect_err("missing optional pack should error cleanly");
        assert!(err.to_string().contains("not installed"));
    }
}
