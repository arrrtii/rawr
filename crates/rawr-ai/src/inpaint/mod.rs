//! Neural object removal / inpainting (`LaMa` ONNX GPU, optional `LaMa + FLUX.1 Fill`
//! two-stage Generative Remove, and multi-scale offline fallback).
//!
//! Operates on developed sRGB `RGBA16` images and an `R8` removal mask (`0` = keep,
//! `255` = remove). When the `ObjectRemove` ONNX model is installed and the `onnx` feature
//! is enabled, inference runs on a generous, square-balanced region of interest (ROI) with
//! area-averaged downsampling, adaptive model-space mask dilation (eliminating dark edge
//! and contact-shadow bleed), Catmull-Rom bicubic upsampling, and matched sensor grain.
//! In [`ObjectRemoveMode::Generative`], when `FLUX.1 Fill Q4` + `sd-cli` are installed,
//! Stage 2 refines the LaMa-erased region via diffusion for photorealistic high-frequency
//! texture reconstruction without hallucinating replacement objects.

mod composite;
mod offline;

use crate::gen_fill::run_sdcpp_flux_fill_pipeline;
use crate::host_spec::HostHardwareSpec;
use crate::models::{
    AiError, AiModelKind, FLUX_OBJECT_REMOVAL_LORA_NAME, GenerativeFillModelId, ModelManager,
};
pub(crate) use composite::coarse_dirichlet_hallucination_score;
use composite::{
    apply_matched_sensor_grain, build_composite_alpha, composite_roi_with_alpha,
    resample_mask_bilinear,
};
use offline::multiscale_inpaint_rgb;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use tracing::{debug, warn};

/// Engine mode for AI object removal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ObjectRemoveMode {
    /// Fast single-stage neural inpainting (`LaMa-512` ONNX or offline multi-scale solver).
    #[default]
    Fast,
    /// Two-stage Generative Object Removal: `LaMa-512` structurally erases the object first,
    /// then `FLUX.1 Fill Q4` refines the erased region with photorealistic matching texture.
    /// Falls back gracefully to [`Self::Fast`] if FLUX.1 Fill is not installed.
    Generative,
}

/// Result of an object-removal inpainting operation.
#[derive(Debug, Clone)]
pub struct InpaintResult {
    pub width: u32,
    pub height: u32,
    /// Row-major `width * height * 4` sRGB `RGBA16` output pixels (`0..=65535`).
    pub rgba16_srgb: Vec<u16>,
    pub engine_label: String,
}

/// Removes masked objects from an sRGB `RGBA16` image using either the installed
/// `ObjectRemove` ONNX model (`LaMa-512` / `LaMa-512 FP16`) or the built-in multi-scale
/// inward-marching + harmonic diffusion inpainting engine.
pub fn inpaint_object_removal(
    rgba16_srgb: &[u16],
    width: u32,
    height: u32,
    mask_r8: &[u8],
    mask_w: u32,
    mask_h: u32,
    models: &ModelManager,
) -> InpaintResult {
    let never_cancel = AtomicBool::new(false);
    inpaint_object_removal_with_options(
        rgba16_srgb,
        width,
        height,
        mask_r8,
        mask_w,
        mask_h,
        ObjectRemoveMode::Fast,
        models,
        &never_cancel,
        |_| {},
    )
    .unwrap_or_else(|_| InpaintResult {
        width,
        height,
        rgba16_srgb: rgba16_srgb.to_vec(),
        engine_label: "Offline Inpaint (Cancelled)".to_owned(),
    })
}

/// Removes masked objects with selectable [`ObjectRemoveMode`], cooperative cancellation,
/// and stage progress updates.
#[allow(clippy::too_many_arguments)]
pub fn inpaint_object_removal_with_options(
    rgba16_srgb: &[u16],
    width: u32,
    height: u32,
    mask_r8: &[u8],
    mask_w: u32,
    mask_h: u32,
    mode: ObjectRemoveMode,
    models: &ModelManager,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(String),
) -> Result<InpaintResult, AiError> {
    if cancel.load(Ordering::Acquire) {
        return Err(AiError::Cancelled);
    }

    let start = Instant::now();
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
        return Ok(InpaintResult {
            width,
            height,
            rgba16_srgb: rgba16_srgb.to_vec(),
            engine_label: "Offline Inpaint (Empty Input)".to_owned(),
        });
    }

    // Resample mask_r8 -> image (w x h) in [0, 1].
    let full_mask = resample_mask_bilinear(mask_r8, mask_w as usize, mask_h as usize, w, h);

    // Find bounding box of active mask pixels.
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut active_count = 0usize;

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            if full_mask[row + x] >= 0.05 {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                active_count += 1;
            }
        }
    }

    if active_count == 0 {
        return Ok(InpaintResult {
            width,
            height,
            rgba16_srgb: rgba16_srgb.to_vec(),
            engine_label: "Offline Inpaint (Empty Mask)".to_owned(),
        });
    }

    let mask_bw = max_x - min_x + 1;
    let mask_bh = max_y - min_y + 1;

    #[cfg(feature = "onnx")]
    let onnx_installed = models.resolve_installed(AiModelKind::ObjectRemove);
    #[cfg(not(feature = "onnx"))]
    let onnx_installed: Option<()> = {
        let _ = AiModelKind::ObjectRemove;
        None
    };

    let want_generative =
        mode == ObjectRemoveMode::Generative && models.is_flux_fill_remove_ready();
    let has_flux_remove_lora = want_generative && models.is_flux_object_removal_lora_installed();

    // Direct Single-Stage Generative Object Removal: when `FLUX.1 Fill Q4` + the dedicated
    // `ObjectRemoval v2` LoRA are installed, run directly on the crisp focused ROI (~2x higher
    // pixel density than full-frame) with 2 variations and pick the cleanest candidate using
    // unmasked-border-gamut + harmonic hallucination scoring. Skipping Stage 1 LaMa avoids both
    // CPU latency and LaMa shadow-smudge carry-over while still falling back to LaMa on error.
    if has_flux_remove_lora {
        if cancel.load(Ordering::Acquire) {
            return Err(AiError::Cancelled);
        }
        let (f_x0, f_y0, f_w, f_h) =
            compute_flux_remove_roi_bounds(w, h, min_x, min_y, max_x, max_y);
        let (f_orig_rgb, f_mask) =
            extract_roi_rgb_and_mask(rgba16_srgb, &full_mask, w, f_x0, f_y0, f_w, f_h);
        // Generous isotropic dilation (up to 9px in 512px space => ~14px in 1024px space)
        // ensures dark object rims and contact shadows sit completely inside the mask.
        let f_comp_alpha =
            build_composite_alpha(&f_mask, f_w, f_h, mask_bw, mask_bh, Some((512, 512, 9)));
        let host_profile = HostHardwareSpec::detect().generative_fill_profile();
        let flux_spec = ModelManager::generative_fill_spec(GenerativeFillModelId::SdCppFlux1FillQ4);
        let lora_dir = models.flux_object_removal_lora_dir();
        let remove_prompt = format!(
            "<lora:{FLUX_OBJECT_REMOVAL_LORA_NAME}:1.0> remove object, seamless natural background"
        );
        let mut gen_progress = |p: crate::gen_fill::GenerativeFillProgress| {
            on_progress(format!("AI Object Removal: {}", p.stage));
        };
        match run_sdcpp_flux_fill_pipeline(
            &f_orig_rgb,
            &f_comp_alpha,
            f_w,
            f_h,
            &remove_prompt,
            "",
            2,
            42,
            16,
            1.0,
            Some(lora_dir.as_path()),
            models,
            GenerativeFillModelId::SdCppFlux1FillQ4,
            &flux_spec.name,
            &host_profile,
            cancel,
            &mut gen_progress,
        ) {
            Ok((variants, flux_label)) => {
                let mut best: Option<(f64, Vec<[f32; 3]>)> = None;
                let safety_path = models.generative_fill_safety_path();
                for (_seed, cand) in variants {
                    if safety_path.is_file() {
                        match crate::safety::check_rgb_image_safety(&cand, f_w, f_h, &safety_path) {
                            Ok(scores) if !scores.is_nsfw() => {}
                            Ok(_) => {
                                warn!("Blocked FLUX.1 Fill removal candidate on safety check");
                                continue;
                            }
                            Err(err) => {
                                warn!("Safety check failed during Generative Remove ({err})");
                                continue;
                            }
                        }
                    }
                    let score = coarse_dirichlet_hallucination_score(
                        &cand,
                        &f_orig_rgb,
                        &f_comp_alpha,
                        f_w,
                        f_h,
                    );
                    debug!("Generative Remove candidate Dirichlet hallucination score: {score:.5}");
                    if best.as_ref().is_none_or(|(best_s, _)| score < *best_s) {
                        best = Some((score, cand));
                    }
                }
                if let Some((_score, mut flux_roi)) = best {
                    apply_matched_sensor_grain(&f_orig_rgb, &mut flux_roi, &f_comp_alpha, f_w, f_h);
                    let out_rgba = composite_roi_with_alpha(
                        rgba16_srgb,
                        w,
                        f_x0,
                        f_y0,
                        f_w,
                        f_h,
                        &flux_roi,
                        &f_comp_alpha,
                    );
                    let engine_label = format!("{flux_label} + ObjectRemoval LoRA");
                    debug!(
                        "Inpainted {}x{} ROI ({} masked px) in {:.1} ms via {}",
                        f_w,
                        f_h,
                        active_count,
                        start.elapsed().as_secs_f32() * 1000.0,
                        engine_label
                    );
                    return Ok(InpaintResult {
                        width,
                        height,
                        rgba16_srgb: out_rgba,
                        engine_label,
                    });
                }
            }
            Err(AiError::Cancelled) => return Err(AiError::Cancelled),
            Err(err) => {
                warn!(
                    "FLUX.1 Fill + ObjectRemoval LoRA failed ({err}); falling back to LaMa / offline inpaint"
                );
            }
        }
    }

    let use_generous_roi = onnx_installed.is_some() || (want_generative && !has_flux_remove_lora);

    let (roi_x0, roi_y0, roi_w, roi_h) =
        compute_inpaint_roi_bounds(w, h, min_x, min_y, max_x, max_y, use_generous_roi);

    let (roi_rgb, roi_mask) =
        extract_roi_rgb_and_mask(rgba16_srgb, &full_mask, w, roi_x0, roi_y0, roi_w, roi_h);

    // Stage 1: Neural ONNX LaMa-512 structural erasure (or offline multi-scale fallback).
    #[cfg(feature = "onnx")]
    let (stage1_filled, stage1_label, model_dilation_hint) = if let Some((spec, model_path)) =
        onnx_installed
    {
        if want_generative && !has_flux_remove_lora {
            on_progress("Stage 1/2: Erasing object (LaMa)...".to_owned());
        } else {
            on_progress("AI Object Removal (LaMa)...".to_owned());
        }
        match crate::onnx_engine::infer_inpaint_roi(
            &roi_rgb,
            &roi_mask,
            roi_w,
            roi_h,
            &spec,
            &model_path,
        ) {
            Ok(out) => (
                Some(out.filled_roi),
                out.engine_label,
                Some((out.model_w, out.model_h, out.input_dilation_px)),
            ),
            Err(err) => {
                warn!(
                    "ONNX object removal failed using {} ({err}); falling back to offline multi-scale inpaint",
                    model_path.display()
                );
                (None, String::new(), None)
            }
        }
    } else {
        (None, String::new(), None)
    };
    #[cfg(not(feature = "onnx"))]
    let stage1_filled: Option<Vec<[f32; 3]>> = None;
    #[cfg(not(feature = "onnx"))]
    let stage1_label = String::new();
    #[cfg(not(feature = "onnx"))]
    let model_dilation_hint: Option<(usize, usize, usize)> = None;

    if cancel.load(Ordering::Acquire) {
        return Err(AiError::Cancelled);
    }

    let (mut filled_roi, engine_label) = match stage1_filled {
        Some(filled) => (filled, stage1_label),
        None => {
            // If we computed a huge ROI for FLUX/ONNX and fell back to CPU offline inpaint,
            // run offline diffusion on a compact ROI when not refining with FLUX.
            if !(want_generative && !has_flux_remove_lora) && use_generous_roi {
                let (cx0, cy0, cw, ch) =
                    compute_inpaint_roi_bounds(w, h, min_x, min_y, max_x, max_y, false);
                let (c_rgb, c_mask) =
                    extract_roi_rgb_and_mask(rgba16_srgb, &full_mask, w, cx0, cy0, cw, ch);
                let hole: Vec<bool> = c_mask.iter().map(|&m| m >= 0.20).collect();
                let c_filled = multiscale_inpaint_rgb(&c_rgb, &hole, cw, ch, 0);
                let comp_alpha = build_composite_alpha(&c_mask, cw, ch, mask_bw, mask_bh, None);
                let out_rgba = composite_roi_with_alpha(
                    rgba16_srgb,
                    w,
                    cx0,
                    cy0,
                    cw,
                    ch,
                    &c_filled,
                    &comp_alpha,
                );
                let engine_label = "Offline Multi-Scale Directional + Harmonic Inpaint".to_owned();
                debug!(
                    "Inpainted {}x{} ROI ({} masked px) in {:.1} ms via {}",
                    cw,
                    ch,
                    active_count,
                    start.elapsed().as_secs_f32() * 1000.0,
                    engine_label
                );
                return Ok(InpaintResult {
                    width,
                    height,
                    rgba16_srgb: out_rgba,
                    engine_label,
                });
            }
            let hole: Vec<bool> = roi_mask.iter().map(|&m| m >= 0.20).collect();
            let filled = multiscale_inpaint_rgb(&roi_rgb, &hole, roi_w, roi_h, 0);
            (
                filled,
                "Offline Multi-Scale Directional + Harmonic Inpaint".to_owned(),
            )
        }
    };

    // Build smooth composite alpha mask (zero extra dilation on small <48px masks so
    // tiny spots stay tight; proportional smooth dilation strictly inside LaMa's input
    // dilation on larger objects so dark rims/contact shadows disappear cleanly).
    let comp_alpha = build_composite_alpha(
        &roi_mask,
        roi_w,
        roi_h,
        mask_bw,
        mask_bh,
        model_dilation_hint,
    );

    // Stage 2 (Fallback Generative Remove without ObjectRemoval LoRA): Refine the LaMa-erased
    // ROI at strength 0.78 with base FLUX.1 Fill Q4 so base FLUX does not hallucinate an object.
    if want_generative && !has_flux_remove_lora {
        if cancel.load(Ordering::Acquire) {
            return Err(AiError::Cancelled);
        }
        let stage1_full = composite_roi_with_alpha(
            rgba16_srgb,
            w,
            roi_x0,
            roi_y0,
            roi_w,
            roi_h,
            &filled_roi,
            &comp_alpha,
        );
        let (f_x0, f_y0, f_w, f_h) =
            compute_flux_remove_roi_bounds(w, h, min_x, min_y, max_x, max_y);
        let (f_lama_ref, f_mask) =
            extract_roi_rgb_and_mask(&stage1_full, &full_mask, w, f_x0, f_y0, f_w, f_h);
        let (f_orig_rgb, _) =
            extract_roi_rgb_and_mask(rgba16_srgb, &full_mask, w, f_x0, f_y0, f_w, f_h);
        let f_comp_alpha =
            build_composite_alpha(&f_mask, f_w, f_h, mask_bw, mask_bh, Some((512, 512, 9)));

        let host_profile = HostHardwareSpec::detect().generative_fill_profile();
        let flux_spec = ModelManager::generative_fill_spec(GenerativeFillModelId::SdCppFlux1FillQ4);
        let remove_prompt = "seamless empty background continuation, crisp matching surrounding texture, pattern, lighting and camera grain, natural photograph, no objects";
        let remove_neg = "object, device, dark rectangle, shadow blob, blurry, smudge, artifacts, text, watermark";
        let mut stage2_progress = |p: crate::gen_fill::GenerativeFillProgress| {
            on_progress(format!("Stage 2/2: {}", p.stage));
        };
        match run_sdcpp_flux_fill_pipeline(
            &f_lama_ref,
            &f_comp_alpha,
            f_w,
            f_h,
            remove_prompt,
            remove_neg,
            1,
            42,
            16,
            0.78,
            None,
            models,
            GenerativeFillModelId::SdCppFlux1FillQ4,
            &flux_spec.name,
            &host_profile,
            cancel,
            &mut stage2_progress,
        ) {
            Ok((mut variants, flux_label)) => {
                if let Some((_seed, mut flux_roi)) = variants.pop() {
                    let safety_path = models.generative_fill_safety_path();
                    let safe = if safety_path.is_file() {
                        match crate::safety::check_rgb_image_safety(
                            &flux_roi,
                            f_w,
                            f_h,
                            &safety_path,
                        ) {
                            Ok(scores) => !scores.is_nsfw(),
                            Err(err) => {
                                warn!("Safety check failed during Generative Remove ({err})");
                                false
                            }
                        }
                    } else {
                        true
                    };
                    if safe {
                        apply_matched_sensor_grain(
                            &f_orig_rgb,
                            &mut flux_roi,
                            &f_comp_alpha,
                            f_w,
                            f_h,
                        );
                        let out_rgba = composite_roi_with_alpha(
                            rgba16_srgb,
                            w,
                            f_x0,
                            f_y0,
                            f_w,
                            f_h,
                            &flux_roi,
                            &f_comp_alpha,
                        );
                        let engine_label = format!("{engine_label} + {flux_label}");
                        debug!(
                            "Inpainted {}x{} ROI ({} masked px) in {:.1} ms via {}",
                            f_w,
                            f_h,
                            active_count,
                            start.elapsed().as_secs_f32() * 1000.0,
                            engine_label
                        );
                        return Ok(InpaintResult {
                            width,
                            height,
                            rgba16_srgb: out_rgba,
                            engine_label,
                        });
                    }
                    warn!("Blocked FLUX.1 Fill removal candidate on safety check");
                }
            }
            Err(AiError::Cancelled) => return Err(AiError::Cancelled),
            Err(err) => {
                warn!(
                    "FLUX.1 Fill generative removal refinement failed ({err}); returning Stage 1 LaMa result"
                );
            }
        }
    }

    // Match local camera sensor grain when neural upsampling produced a noticeably smoother
    // patch than the surrounding high-ISO photo (zero grain added on clean/synthetic regions).
    if model_dilation_hint.is_some() {
        apply_matched_sensor_grain(&roi_rgb, &mut filled_roi, &comp_alpha, roi_w, roi_h);
    }

    let out_rgba = composite_roi_with_alpha(
        rgba16_srgb,
        w,
        roi_x0,
        roi_y0,
        roi_w,
        roi_h,
        &filled_roi,
        &comp_alpha,
    );

    let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
    debug!(
        "Inpainted {}x{} ROI ({} masked px) in {:.1} ms via {}",
        roi_w, roi_h, active_count, elapsed_ms, engine_label
    );

    Ok(InpaintResult {
        width,
        height,
        rgba16_srgb: out_rgba,
        engine_label,
    })
}

/// Computes `(roi_x0, roi_y0, roi_w, roi_h)` around the masked bounding box.
///
/// For neural inference (`generous = true`), uses resolution-independent proportional context
/// padding (`0.75 * mask_span`, min `64 px`) and expands toward a square aspect ratio so
/// fixed-512 / diffusion models receive ample surrounding texture without anisotropic squashing.
/// For the pure-Rust CPU offline fallback (`generous = false`), caps padding to keep full-res
/// harmonic diffusion fast.
pub(crate) fn compute_inpaint_roi_bounds(
    w: usize,
    h: usize,
    min_x: usize,
    min_y: usize,
    max_x: usize,
    max_y: usize,
    generous: bool,
) -> (usize, usize, usize, usize) {
    let mask_bw = max_x - min_x + 1;
    let mask_bh = max_y - min_y + 1;
    let (pad_x, pad_y) = if generous {
        let span = mask_bw.max(mask_bh);
        (
            ((mask_bw * 3) / 4).max(span / 2).max(64),
            ((mask_bh * 3) / 4).max(span / 2).max(64),
        )
    } else {
        ((mask_bw / 2).clamp(24, 160), (mask_bh / 2).clamp(24, 160))
    };

    let mut roi_x0 = min_x.saturating_sub(pad_x);
    let mut roi_y0 = min_y.saturating_sub(pad_y);
    let mut roi_x1 = (max_x + pad_x + 1).min(w);
    let mut roi_y1 = (max_y + pad_y + 1).min(h);
    let mut roi_w = roi_x1 - roi_x0;
    let mut roi_h = roi_y1 - roi_y0;

    if generous {
        // Keep neural ROI close to square (1:1) whenever image bounds permit so square
        // models do not anisotropically stretch fabric/architecture patterns.
        if roi_w > roi_h {
            let target_h = roi_w.min(h);
            let extra = target_h.saturating_sub(roi_h);
            roi_y0 = roi_y0.saturating_sub(extra / 2);
            roi_y1 = (roi_y1 + (extra - extra / 2)).min(h);
            let shortfall = target_h.saturating_sub(roi_y1 - roi_y0);
            if shortfall > 0 {
                if roi_y0 > 0 {
                    roi_y0 = roi_y0.saturating_sub(shortfall);
                } else {
                    roi_y1 = (roi_y1 + shortfall).min(h);
                }
            }
            roi_h = roi_y1 - roi_y0;
        } else if roi_h > roi_w {
            let target_w = roi_h.min(w);
            let extra = target_w.saturating_sub(roi_w);
            roi_x0 = roi_x0.saturating_sub(extra / 2);
            roi_x1 = (roi_x1 + (extra - extra / 2)).min(w);
            let shortfall = target_w.saturating_sub(roi_x1 - roi_x0);
            if shortfall > 0 {
                if roi_x0 > 0 {
                    roi_x0 = roi_x0.saturating_sub(shortfall);
                } else {
                    roi_x1 = (roi_x1 + shortfall).min(w);
                }
            }
            roi_w = roi_x1 - roi_x0;
        }
    } else if roi_w > roi_h * 2 {
        let target_h = roi_w.div_ceil(2).min(h);
        let extra = target_h.saturating_sub(roi_h);
        roi_y0 = roi_y0.saturating_sub(extra / 2);
        roi_y1 = (roi_y1 + (extra - extra / 2)).min(h);
        let shortfall = target_h.saturating_sub(roi_y1 - roi_y0);
        if shortfall > 0 {
            if roi_y0 > 0 {
                roi_y0 = roi_y0.saturating_sub(shortfall);
            } else {
                roi_y1 = (roi_y1 + shortfall).min(h);
            }
        }
        roi_h = roi_y1 - roi_y0;
    } else if roi_h > roi_w * 2 {
        let target_w = roi_h.div_ceil(2).min(w);
        let extra = target_w.saturating_sub(roi_w);
        roi_x0 = roi_x0.saturating_sub(extra / 2);
        roi_x1 = (roi_x1 + (extra - extra / 2)).min(w);
        let shortfall = target_w.saturating_sub(roi_x1 - roi_x0);
        if shortfall > 0 {
            if roi_x0 > 0 {
                roi_x0 = roi_x0.saturating_sub(shortfall);
            } else {
                roi_x1 = (roi_x1 + shortfall).min(w);
            }
        }
        roi_w = roi_x1 - roi_x0;
    }

    (roi_x0, roi_y0, roi_w.max(1), roi_h.max(1))
}

/// Computes a focused high-resolution ROI for direct `FLUX.1 Fill` + ObjectRemoval LoRA
/// inference (~0.45x horizontal / ~0.75x vertical context, capped to <= 1.65:1 aspect ratio)
/// so the masked region receives ~2x higher pixel density inside FLUX's 1024px canvas.
pub(crate) fn compute_flux_remove_roi_bounds(
    w: usize,
    h: usize,
    min_x: usize,
    min_y: usize,
    max_x: usize,
    max_y: usize,
) -> (usize, usize, usize, usize) {
    let mask_bw = max_x - min_x + 1;
    let mask_bh = max_y - min_y + 1;
    let pad_x = ((mask_bw * 9) / 20).max(mask_bh / 2).max(96);
    let pad_y = ((mask_bh * 3) / 4).max(mask_bw / 2).max(96);

    let mut roi_x0 = min_x.saturating_sub(pad_x);
    let mut roi_y0 = min_y.saturating_sub(pad_y);
    let mut roi_x1 = (max_x + pad_x + 1).min(w);
    let mut roi_y1 = (max_y + pad_y + 1).min(h);
    let mut roi_w = roi_x1 - roi_x0;
    let mut roi_h = roi_y1 - roi_y0;

    if roi_w * 10 > roi_h * 16 {
        let target_h = ((roi_w * 10) / 16).min(h);
        let extra = target_h.saturating_sub(roi_h);
        roi_y0 = roi_y0.saturating_sub(extra / 2);
        roi_y1 = (roi_y1 + (extra - extra / 2)).min(h);
        let shortfall = target_h.saturating_sub(roi_y1 - roi_y0);
        if shortfall > 0 {
            if roi_y0 > 0 {
                roi_y0 = roi_y0.saturating_sub(shortfall);
            } else {
                roi_y1 = (roi_y1 + shortfall).min(h);
            }
        }
        roi_h = roi_y1 - roi_y0;
    } else if roi_h * 10 > roi_w * 16 {
        let target_w = ((roi_h * 10) / 16).min(w);
        let extra = target_w.saturating_sub(roi_w);
        roi_x0 = roi_x0.saturating_sub(extra / 2);
        roi_x1 = (roi_x1 + (extra - extra / 2)).min(w);
        let shortfall = target_w.saturating_sub(roi_x1 - roi_x0);
        if shortfall > 0 {
            if roi_x0 > 0 {
                roi_x0 = roi_x0.saturating_sub(shortfall);
            } else {
                roi_x1 = (roi_x1 + shortfall).min(w);
            }
        }
        roi_w = roi_x1 - roi_x0;
    }

    (roi_x0, roi_y0, roi_w.max(1), roi_h.max(1))
}

#[allow(clippy::too_many_arguments)]
fn extract_roi_rgb_and_mask(
    rgba16_srgb: &[u16],
    full_mask: &[f32],
    full_w: usize,
    roi_x0: usize,
    roi_y0: usize,
    roi_w: usize,
    roi_h: usize,
) -> (Vec<[f32; 3]>, Vec<f32>) {
    let mut roi_rgb = vec![[0.0f32; 3]; roi_w * roi_h];
    let mut roi_mask = vec![0.0f32; roi_w * roi_h];
    let inv_u16 = 1.0 / 65535.0;

    roi_rgb
        .par_chunks_exact_mut(roi_w)
        .zip(roi_mask.par_chunks_exact_mut(roi_w))
        .enumerate()
        .for_each(|(ry, (rgb_row, mask_row))| {
            let sy = roi_y0 + ry;
            let src_row = sy * full_w;
            for rx in 0..roi_w {
                let sx = roi_x0 + rx;
                let s_idx = (src_row + sx) * 4;
                rgb_row[rx] = [
                    rgba16_srgb[s_idx] as f32 * inv_u16,
                    rgba16_srgb[s_idx + 1] as f32 * inv_u16,
                    rgba16_srgb[s_idx + 2] as f32 * inv_u16,
                ];
                mask_row[rx] = full_mask[src_row + sx];
            }
        });

    (roi_rgb, roi_mask)
}
