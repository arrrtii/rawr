//! Selectable neural denoise model catalog (RawForge TreeNet, RawNIND, Okeinla, SCUNet, NAFNet).

use super::download::{evict_session_if_enabled, part_path_for};
use super::{
    AiError, AiModelKind, DenoiseModelId, DenoiseModelSpec, DenoisePipelineKind, DownloadProgress,
    InputNormalization, ModelManager, ModelTier,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use tracing::info;

impl ModelManager {
    /// Returns the full catalog of selectable downloadable AI Denoise models.
    pub fn denoise_catalog() -> Vec<DenoiseModelSpec> {
        vec![
            DenoiseModelSpec {
                id: DenoiseModelId::RawForgeTreeNetHeavy,
                name: "TreeNet RAW Heavy (FP16)".to_owned(),
                filename: "rawforge_treenet_heavy.onnx".to_owned(),
                approx_size_mb: 21,
                description: "RawForge ShadowWeightedL1 Heavy: native Linear Rec.2020 FP16 + EXIF ISO conditioning (recommended speed & RAW fidelity).".to_owned(),
                download_url: "https://huggingface.co/AyedaOk/rawlab-models/resolve/main/models/rawdenoise-rawforge-shadowweightedl1-heavy/1.0/model.onnx".to_owned(),
                pipeline: DenoisePipelineKind::RawForgeLinearRec2020Iso,
                tile_size: 256,
                tile_overlap: 64,
                requires_bayer: false,
                normalization: InputNormalization::UnitRange,
                license: "MIT".to_owned(),
            },
            DenoiseModelSpec {
                id: DenoiseModelId::RawForgeTreeNet,
                name: "TreeNet RAW Standard (FP16)".to_owned(),
                filename: "rawforge_treenet.onnx".to_owned(),
                approx_size_mb: 10,
                description: "RawForge ShadowWeightedL1 Standard: ultra-fast 10 MB Linear Rec.2020 FP16 + EXIF ISO-conditioned RAW denoiser.".to_owned(),
                download_url: "https://huggingface.co/AyedaOk/rawlab-models/resolve/main/models/rawdenoise-rawforge-shadowweightedl1/1.0/model.onnx".to_owned(),
                pipeline: DenoisePipelineKind::RawForgeLinearRec2020Iso,
                tile_size: 256,
                tile_overlap: 64,
                requires_bayer: false,
                normalization: InputNormalization::UnitRange,
                license: "MIT".to_owned(),
            },
            DenoiseModelSpec {
                id: DenoiseModelId::RawForgeTreeNetLight,
                name: "TreeNet RAW Light (FP16)".to_owned(),
                filename: "rawforge_treenet_light.onnx".to_owned(),
                approx_size_mb: 2,
                description: "RawForge ShadowWeightedL1 Light: 1.5 MB instant Linear Rec.2020 FP16 denoiser for rapid batch cleanup.".to_owned(),
                download_url: "https://huggingface.co/AyedaOk/rawlab-models/resolve/main/models/rawdenoise-rawforge-shadowweightedl1-light/1.0/model.onnx".to_owned(),
                pipeline: DenoisePipelineKind::RawForgeLinearRec2020Iso,
                tile_size: 256,
                tile_overlap: 64,
                requires_bayer: false,
                normalization: InputNormalization::UnitRange,
                license: "MIT".to_owned(),
            },
            DenoiseModelSpec {
                id: DenoiseModelId::RawNindBayer,
                name: "RawNIND Bayer (UtNet2)".to_owned(),
                filename: "rawnind_bayer.onnx".to_owned(),
                approx_size_mb: 30,
                description: "True pre-demosaic Bayer RAW joint demosaic + denoise trained on real DSLR/mirrorless ISO pairs (1024px output tiles).".to_owned(),
                download_url: "https://huggingface.co/AyedaOk/rawlab-models/resolve/main/models/rawdenoise-nind/1.0/model_bayer.onnx".to_owned(),
                pipeline: DenoisePipelineKind::PackedBayerJointDemosaic,
                tile_size: 512,
                tile_overlap: 32,
                requires_bayer: true,
                normalization: InputNormalization::UnitRange,
                license: "GPL-3.0".to_owned(),
            },
            DenoiseModelSpec {
                id: DenoiseModelId::OkeinlaBayerV12,
                name: "Okeinla 1.2 Bayer (NAFNet)".to_owned(),
                filename: "okeinla_bayer_v1_2.onnx".to_owned(),
                approx_size_mb: 112,
                description: "High-precision NAFNet pre-demosaic Bayer RAW joint demosaic + denoise trained on RawNIND + Okeinla real camera RAWs.".to_owned(),
                download_url: "https://huggingface.co/AyedaOk/rawlab-models/resolve/main/models/rawdenoise-okeinla-v1.2/1.2/model_bayer.onnx".to_owned(),
                pipeline: DenoisePipelineKind::PackedBayerJointDemosaic,
                tile_size: 512,
                tile_overlap: 32,
                requires_bayer: true,
                normalization: InputNormalization::UnitRange,
                license: "GPL-3.0".to_owned(),
            },
            DenoiseModelSpec {
                id: DenoiseModelId::OkeinlaLinearV12,
                name: "Okeinla 1.2 Linear (Rec.2020)".to_owned(),
                filename: "okeinla_linear_v1_2.onnx".to_owned(),
                approx_size_mb: 112,
                description: "NAFNet denoiser operating in demosaiced Linear Rec.2020 — ideal for Fuji X-Trans, Linear DNGs, and Bayer RAWs.".to_owned(),
                download_url: "https://huggingface.co/AyedaOk/rawlab-models/resolve/main/models/rawdenoise-okeinla-linear-v1.2/1.2/model_linear.onnx".to_owned(),
                pipeline: DenoisePipelineKind::LinearRec2020GainMatched,
                tile_size: 512,
                tile_overlap: 32,
                requires_bayer: false,
                normalization: InputNormalization::UnitRange,
                license: "GPL-3.0".to_owned(),
            },
            DenoiseModelSpec {
                id: DenoiseModelId::ScunetGan,
                name: "SCUNet-GAN".to_owned(),
                filename: "scunet_gan.onnx".to_owned(),
                approx_size_mb: 87,
                description: "Perceptual GAN Swin-Conv UNet denoiser that retains sharper fine texture than SCUNet-PSNR.".to_owned(),
                download_url: "https://huggingface.co/deepghs/image_restoration/resolve/main/SCUNet-GAN.onnx".to_owned(),
                pipeline: DenoisePipelineKind::SrgbTiled,
                tile_size: 256,
                tile_overlap: 32,
                requires_bayer: false,
                normalization: InputNormalization::UnitRange,
                license: "Apache-2.0".to_owned(),
            },
            DenoiseModelSpec {
                id: DenoiseModelId::NafnetSiddW64,
                name: "NAFNet-SIDD-width64".to_owned(),
                filename: "nafnet_sidd_w64.onnx".to_owned(),
                approx_size_mb: 446,
                description: "Heavy studio sRGB NAFNet width-64 denoiser trained on SIDD real sensor noise.".to_owned(),
                download_url: "https://huggingface.co/deepghs/image_restoration/resolve/main/NAFNet-SIDD-width64_v1.onnx".to_owned(),
                pipeline: DenoisePipelineKind::SrgbTiled,
                tile_size: 512,
                tile_overlap: 32,
                requires_bayer: false,
                normalization: InputNormalization::UnitRange,
                license: "MIT".to_owned(),
            },
            DenoiseModelSpec {
                id: DenoiseModelId::ScunetPsnr,
                name: "SCUNet-PSNR".to_owned(),
                filename: "scunet_psnr.onnx".to_owned(),
                approx_size_mb: 87,
                description: "Smooth PSNR-optimized Swin-Conv UNet blind sRGB denoiser.".to_owned(),
                download_url: "https://huggingface.co/deepghs/image_restoration/resolve/main/SCUNet-PSNR.onnx".to_owned(),
                pipeline: DenoisePipelineKind::SrgbTiled,
                tile_size: 256,
                tile_overlap: 32,
                requires_bayer: false,
                normalization: InputNormalization::UnitRange,
                license: "Apache-2.0".to_owned(),
            },
        ]
    }

    /// Returns the catalog descriptor for a downloadable [`DenoiseModelId`], or `None` for
    /// `Auto` / `BuiltinNlm`.
    pub fn denoise_spec(id: DenoiseModelId) -> Option<DenoiseModelSpec> {
        Self::denoise_catalog().into_iter().find(|s| s.id == id)
    }

    /// Returns the expected filesystem path for a downloadable denoise model inside `models_dir`.
    pub fn denoise_model_path(&self, id: DenoiseModelId) -> Option<PathBuf> {
        Self::denoise_spec(id).map(|spec| self.models_dir.join(spec.filename))
    }

    /// Returns `true` if `id` is installed on disk (always `false` for `Auto` / `BuiltinNlm`).
    pub fn is_denoise_model_installed(&self, id: DenoiseModelId) -> bool {
        self.denoise_model_path(id)
            .is_some_and(|path| path.is_file())
    }

    /// Returns the on-disk size in bytes of an installed denoise model, if present.
    pub fn installed_denoise_size_bytes(&self, id: DenoiseModelId) -> Option<u64> {
        let path = self.denoise_model_path(id)?;
        fs::metadata(path)
            .ok()
            .filter(|m| m.is_file())
            .map(|m| m.len())
    }

    /// Resolves the active `(DenoiseModelSpec, PathBuf)` for a requested [`DenoiseModelId`],
    /// taking into account whether the active photo is a Bayer RAW mosaic (`is_bayer`).
    ///
    /// - `BuiltinNlm` always resolves to `None` (explicit offline NLM).
    /// - `Auto` detects the active photo type:
    ///   - For 2x2 Bayer RAW files (`is_bayer == true`): defaults to `RawNIND Bayer`
    ///     (fast joint demosaic + denoise), then `Okeinla 1.2 Bayer`, then `TreeNet RAW Standard`,
    ///     `TreeNet RAW Heavy`, `Okeinla 1.2 Linear`, `TreeNet RAW Light`, `SCUNet-GAN`, and legacy sRGB.
    ///   - For non-Bayer images (Fuji X-Trans, Linear DNG / ProRAW, JPEG/PNG/TIFF, or already-denoised):
    ///     skips Bayer-only models and defaults to `TreeNet RAW Standard`, then `TreeNet RAW Heavy`,
    ///     `Okeinla 1.2 Linear`, `TreeNet RAW Light`, `SCUNet-GAN`, and legacy sRGB.
    /// - Any explicit model resolves directly if installed (falling back to `None` if missing).
    pub fn resolve_denoise_model(
        &self,
        selected: DenoiseModelId,
        is_bayer: bool,
    ) -> Option<(DenoiseModelSpec, PathBuf)> {
        match selected {
            DenoiseModelId::BuiltinNlm => None,
            DenoiseModelId::Auto => {
                let mut priority = vec![
                    DenoiseModelId::RawNindBayer,
                    DenoiseModelId::OkeinlaBayerV12,
                    DenoiseModelId::RawForgeTreeNet,
                    DenoiseModelId::RawForgeTreeNetHeavy,
                    DenoiseModelId::OkeinlaLinearV12,
                    DenoiseModelId::RawForgeTreeNetLight,
                    DenoiseModelId::ScunetGan,
                ];
                if self.preferred_tier == ModelTier::NvidiaCuda {
                    priority.push(DenoiseModelId::NafnetSiddW64);
                    priority.push(DenoiseModelId::ScunetPsnr);
                } else {
                    priority.push(DenoiseModelId::ScunetPsnr);
                    priority.push(DenoiseModelId::NafnetSiddW64);
                }
                for id in priority {
                    if let Some(spec) = Self::denoise_spec(id) {
                        if spec.requires_bayer && !is_bayer {
                            continue;
                        }
                        let path = self.models_dir.join(&spec.filename);
                        if path.is_file() {
                            return Some((spec, path));
                        }
                    }
                }
                None
            }
            explicit => {
                let spec = Self::denoise_spec(explicit)?;
                let path = self.models_dir.join(&spec.filename);
                path.is_file().then_some((spec, path))
            }
        }
    }

    /// Streams and downloads a selectable denoise model into `models_dir`.
    pub fn download_denoise_model(
        &self,
        id: DenoiseModelId,
        cancel: &AtomicBool,
        on_progress: impl FnMut(DownloadProgress),
    ) -> Result<PathBuf, AiError> {
        let spec = Self::denoise_spec(id).ok_or_else(|| {
            AiError::InvalidModel(format!("{} is not a downloadable ONNX model", id.label()))
        })?;
        let final_path = self.models_dir.join(&spec.filename);
        let tier = match id {
            DenoiseModelId::NafnetSiddW64 => ModelTier::NvidiaCuda,
            _ => ModelTier::Standard,
        };
        self.download_url_to_path(
            &spec.name,
            &spec.download_url,
            &final_path,
            AiModelKind::NeuralDenoise,
            tier,
            Some(id),
            cancel,
            on_progress,
        )
    }

    /// Imports a local `.onnx` file into `models_dir` for a selectable denoise model.
    pub fn import_local_denoise_model(
        &self,
        id: DenoiseModelId,
        source_path: &Path,
    ) -> Result<PathBuf, AiError> {
        let spec = Self::denoise_spec(id).ok_or_else(|| {
            AiError::InvalidModel(format!("{} is not a downloadable ONNX model", id.label()))
        })?;
        let dest_path = self.models_dir.join(&spec.filename);
        self.import_file_to_path(&spec.name, source_path, &dest_path)
    }

    /// Deletes the installed `.onnx` file for a selectable denoise model and evicts its session.
    pub fn delete_denoise_model(&self, id: DenoiseModelId) -> Result<(), AiError> {
        let Some(spec) = Self::denoise_spec(id) else {
            return Ok(());
        };
        let path = self.models_dir.join(&spec.filename);
        evict_session_if_enabled(&path);

        let part_path = part_path_for(&path);
        if part_path.exists() {
            let _ = fs::remove_file(&part_path);
        }

        if path.exists() {
            fs::remove_file(&path)?;
            info!("Deleted {} model at {}", spec.name, path.display());
        }
        Ok(())
    }
}
