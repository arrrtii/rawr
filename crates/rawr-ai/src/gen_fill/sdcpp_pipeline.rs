//! Optional `stable-diffusion.cpp` (`sd-cli`) GGUF FLUX.1 Fill subprocess pipeline.

use super::roi::{
    choose_model_dimensions, resize_mask_f32_bilinear, resize_rgb_area_or_bilinear,
    resize_rgb_bicubic,
};
use super::{GenerativeFillProgress, RoiVariantsResult};
use crate::host_spec::GenerativeFillAutoProfile;
use crate::models::{AiError, GenerativeFillModelId, ModelManager};
use rawr_platform::{CommandRunOptions, run_command_cancellable, silent_command};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

pub(super) fn resolve_sdcpp_variation_outputs(
    tmp_dir: &Path,
    out_base_png: &Path,
    num_variations: usize,
) -> Result<Vec<PathBuf>, AiError> {
    if num_variations == 0 {
        return Err(AiError::InvalidModel(
            "Generative Fill variation count must be at least 1".to_owned(),
        ));
    }
    if num_variations == 1 {
        let candidates = [
            out_base_png.to_path_buf(),
            tmp_dir.join("out_0.png"),
            tmp_dir.join("out_1.png"),
        ];
        let found = candidates
            .into_iter()
            .find(|p| p.is_file())
            .ok_or_else(|| {
                AiError::Inference(
                    "stable-diffusion.cpp did not produce output image for variation 1".to_owned(),
                )
            })?;
        return Ok(vec![found]);
    }

    let zero_based: Vec<PathBuf> = (0..num_variations)
        .map(|i| tmp_dir.join(format!("out_{i}.png")))
        .collect();
    if zero_based.iter().all(|p| p.is_file()) {
        return Ok(zero_based);
    }

    let one_based: Vec<PathBuf> = (1..=num_variations)
        .map(|i| tmp_dir.join(format!("out_{i}.png")))
        .collect();
    if one_based.iter().all(|p| p.is_file()) {
        return Ok(one_based);
    }

    Err(AiError::Inference(format!(
        "stable-diffusion.cpp did not produce all {num_variations} expected variation images (checked 0-based out_0..out_{} and 1-based out_1..out_{num_variations})",
        num_variations - 1
    )))
}

/// Option B (Optional HQ): Invokes the opt-in `stable-diffusion.cpp` (`sd-cli`) binary on
/// quantized FLUX.1 Fill GGUF weights stored inside `models_dir`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_sdcpp_flux_fill_pipeline(
    roi_rgb: &[[f32; 3]],
    roi_mask: &[f32],
    roi_w: usize,
    roi_h: usize,
    prompt: &str,
    negative_prompt: &str,
    num_variations: usize,
    base_seed: u64,
    steps: u32,
    strength: f32,
    lora_dir: Option<&Path>,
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
        let resized_rgb = resize_rgb_area_or_bilinear(roi_rgb, roi_w, roi_h, model_w, model_h);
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

        let mut cmd = silent_command(exe.to_string_lossy().as_ref());
        cmd.arg("--diffusion-model")
            .arg(&diffusion_path)
            .arg("--clip_l")
            .arg(&clip_l_path)
            .arg("--t5xxl")
            .arg(&t5xxl_path)
            .arg("--vae")
            .arg(&vae_path);
        if let Some(dir) = lora_dir {
            cmd.arg("--lora-model-dir").arg(dir);
        }
        cmd.arg("--init-img")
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
            .arg(format!("{:.2}", strength.clamp(0.15, 1.0)))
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
            .arg(&out_base_png);

        if offload_to_cpu {
            cmd.arg("--offload-to-cpu");
        }
        if vae_tiling {
            cmd.arg("--vae-tiling");
        }
        if !negative_prompt.is_empty() {
            cmd.arg("-n").arg(negative_prompt);
        }

        let output = run_command_cancellable(
            &mut cmd,
            CommandRunOptions {
                timeout: Duration::from_secs(30 * 60),
                max_stdout_bytes: Some(0),
                max_stderr_bytes: Some(64 * 1024),
            },
            Some(cancel),
        )
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::Interrupted => AiError::Cancelled,
            _ => AiError::Inference(format!(
                "Failed to execute stable-diffusion.cpp ({}): {e}",
                exe.display()
            )),
        })?;

        if !output.status.success() {
            let stderr_buf = String::from_utf8_lossy(&output.stderr);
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
                "stable-diffusion.cpp exited with {}: {tail}",
                output.status
            )));
        }

        let output_paths =
            resolve_sdcpp_variation_outputs(&tmp_dir, &out_base_png, num_variations)?;
        let mut roi_results = Vec::with_capacity(num_variations);
        for (var_idx, out_png) in output_paths.iter().enumerate() {
            let seed = base_seed.wrapping_add(var_idx as u64);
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

    // When a forward-applied LoRA is active alongside FLUX.1 Fill Q4 + T5 + VAE:
    // 1. Offloading inactive weights prevents VRAM spilling during VAE encode (0.3s vs 19s on 16 GB).
    // 2. Disabling `--vae-tiling` prevents tile-boundary GroupNorm distortion across masked black
    //    regions during FLUX.1 Fill conditioning encode (which otherwise triggers purple/dark blob
    //    hallucinations). Because `--offload-to-cpu` unloads the diffusion transformer before VAE
    //    encode/decode, full-frame 1024px VAE only needs ~1.2 GB VRAM.
    let initial_offload = host_profile.hq_offload_to_cpu || lora_dir.is_some();
    let initial_vae_tiling = host_profile.hq_vae_tiling && lora_dir.is_none();
    match run_once(
        host_profile.hq_max_edge,
        initial_offload,
        initial_vae_tiling,
        on_progress,
    ) {
        Ok(res) => Ok(res),
        Err(AiError::Cancelled) => Err(AiError::Cancelled),
        Err(err) if !initial_offload || !initial_vae_tiling => {
            tracing::warn!(
                "FLUX.1 Fill primary run failed ({err}); retrying automatically in low-VRAM tiled offload mode"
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
