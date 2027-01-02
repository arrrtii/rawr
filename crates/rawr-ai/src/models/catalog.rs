//! Dual-tier core ONNX model catalog (Standard + NVIDIA CUDA), legacy fallback resolution,
//! and model download/import/delete operations.

use super::download::{evict_session_if_enabled, part_path_for};
use super::{
    AiError, AiModelKind, DenoiseModelId, DownloadProgress, InputNormalization, ModelManager,
    ModelSpec, ModelTier,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use tracing::info;

impl ModelManager {
    /// Returns the catalog of supported opt-in local ONNX models for the given [`ModelTier`].
    pub fn catalog_for_tier(tier: ModelTier) -> Vec<ModelSpec> {
        let matte = ModelSpec {
            kind: AiModelKind::SubjectMatting,
            tier,
            name: "ViTMatte Small".to_owned(),
            filename: "vitmatte_small.onnx".to_owned(),
            approx_size_mb: 104,
            description: "Refine hair and fur".to_owned(),
            download_url: "https://huggingface.co/Xenova/vitmatte-small-composition-1k/resolve/6bc1297f6140f055a227b6d2cfe8c093281f35d2/onnx/model.onnx".to_owned(),
            input_width: 512,
            input_height: 512,
            recommended_tile_size: 512,
            normalization: InputNormalization::SignedUnit,
            license: "Apache-2.0".to_owned(),
        };
        match tier {
            ModelTier::Standard => vec![
                ModelSpec {
                    kind: AiModelKind::SubjectSegmentation,
                    tier: ModelTier::Standard,
                    name: "BiRefNet-Lite (FP16)".to_owned(),
                    filename: "birefnet_lite_fp16.onnx".to_owned(),
                    approx_size_mb: 109,
                    description:
                        "High-precision FP16 dichotomous subject and hair matte segmentation."
                            .to_owned(),
                    download_url:
                        "https://huggingface.co/onnx-community/BiRefNet_lite-ONNX/resolve/main/onnx/model_fp16.onnx"
                            .to_owned(),
                    input_width: 1024,
                    input_height: 1024,
                    recommended_tile_size: 1024,
                    normalization: InputNormalization::ImageNet,
                    license: "MIT".to_owned(),
                },
                ModelSpec {
                    kind: AiModelKind::SkySegmentation,
                    tier: ModelTier::Standard,
                    name: "SegFormer-B2 ADE20K (FP16)".to_owned(),
                    filename: "segformer_b2_ade_fp16.onnx".to_owned(),
                    approx_size_mb: 53,
                    description:
                        "Horizon-aware ADE20K Sky + Landscape (Mountains, Water, Vegetation, Architecture) segmentation."
                            .to_owned(),
                    download_url:
                        "https://huggingface.co/Xenova/segformer-b2-finetuned-ade-512-512/resolve/main/onnx/model_fp16.onnx"
                            .to_owned(),
                    input_width: 512,
                    input_height: 512,
                    recommended_tile_size: 512,
                    normalization: InputNormalization::ImageNet,
                    license: "Apache-2.0".to_owned(),
                },
                ModelSpec {
                    kind: AiModelKind::DepthEstimation,
                    tier: ModelTier::Standard,
                    name: "Depth Anything V2 Small (FP16)".to_owned(),
                    filename: "depth_anything_v2_small_fp16.onnx".to_owned(),
                    approx_size_mb: 47,
                    description:
                        "FP16 monocular relative depth map estimation for atmospheric and lens blur masks."
                            .to_owned(),
                    download_url:
                        "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_fp16.onnx"
                            .to_owned(),
                    input_width: 518,
                    input_height: 518,
                    recommended_tile_size: 518,
                    normalization: InputNormalization::ImageNet,
                    license: "Apache-2.0".to_owned(),
                },
                ModelSpec {
                    kind: AiModelKind::NeuralDenoise,
                    tier: ModelTier::Standard,
                    name: "SCUNet-PSNR".to_owned(),
                    filename: "scunet_psnr.onnx".to_owned(),
                    approx_size_mb: 87,
                    description: "Neural blind photo denoiser trained on realistic sensor noise."
                        .to_owned(),
                    download_url:
                        "https://huggingface.co/deepghs/image_restoration/resolve/main/SCUNet-PSNR.onnx"
                            .to_owned(),
                    input_width: 256,
                    input_height: 256,
                    recommended_tile_size: 256,
                    normalization: InputNormalization::UnitRange,
                    license: "Apache-2.0".to_owned(),
                },
                ModelSpec {
                    kind: AiModelKind::ObjectRemove,
                    tier: ModelTier::Standard,
                    name: "LaMa-512 (ONNX)".to_owned(),
                    filename: "lama_512.onnx".to_owned(),
                    approx_size_mb: 198,
                    description:
                        "Fourier-convolution neural object removal and background inpainting."
                            .to_owned(),
                    download_url:
                        "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"
                            .to_owned(),
                    input_width: 512,
                    input_height: 512,
                    recommended_tile_size: 512,
                    normalization: InputNormalization::UnitRange,
                    license: "Apache-2.0".to_owned(),
                },
                ModelSpec {
                    kind: AiModelKind::ObjectSelect,
                    tier: ModelTier::Standard,
                    name: "MobileSAM (Encoder + Decoder)".to_owned(),
                    filename: "mobile_sam_image_encoder.onnx".to_owned(),
                    approx_size_mb: 43,
                    description:
                        "Two-stage box-prompted MobileSAM encoder + mask decoder for precise object selection."
                            .to_owned(),
                    download_url:
                        "https://huggingface.co/Acly/MobileSAM/resolve/main/mobile_sam_image_encoder.onnx"
                            .to_owned(),
                    input_width: 1024,
                    input_height: 1024,
                    recommended_tile_size: 1024,
                    normalization: InputNormalization::ImageNet,
                    license: "Apache-2.0".to_owned(),
                },
                ModelSpec {
                    kind: AiModelKind::PeopleSegment,
                    tier: ModelTier::Standard,
                    name: "SegFormer-B5 Face Parsing (FP16)".to_owned(),
                    filename: "face_parsing_fp16.onnx".to_owned(),
                    approx_size_mb: 164,
                    description:
                        "19-class SegFormer-B5 portrait face parsing (face skin, eyes, lips, hair, neck)."
                            .to_owned(),
                    download_url:
                        "https://huggingface.co/Xenova/face-parsing/resolve/main/onnx/model_fp16.onnx"
                            .to_owned(),
                    input_width: 512,
                    input_height: 512,
                    recommended_tile_size: 512,
                    normalization: InputNormalization::ImageNet,
                    license: "MIT".to_owned(),
                },
                ModelSpec {
                    kind: AiModelKind::HumanParsing,
                    tier: ModelTier::Standard,
                    name: "SegFormer-B2 Human/Clothes (FP16)".to_owned(),
                    filename: "segformer_b2_clothes_fp16.onnx".to_owned(),
                    approx_size_mb: 53,
                    description:
                        "18-class SegFormer-B2 human body and clothing parsing (clothes, arms, legs, hair, face)."
                            .to_owned(),
                    download_url:
                        "https://huggingface.co/Xenova/segformer_b2_clothes/resolve/main/onnx/model_fp16.onnx"
                            .to_owned(),
                    input_width: 512,
                    input_height: 512,
                    recommended_tile_size: 512,
                    normalization: InputNormalization::ImageNet,
                    license: "MIT".to_owned(),
                },
                ModelSpec {
                    kind: AiModelKind::SuperResolution,
                    tier: ModelTier::Standard,
                    name: "Real-ESRGAN x2plus".to_owned(),
                    filename: "realesrgan_x2_compact.onnx".to_owned(),
                    approx_size_mb: 64,
                    description:
                        "2x neural photo super resolution with fine texture preservation."
                            .to_owned(),
                    download_url:
                        "https://huggingface.co/skillsafe-ai/realesrgan-x2plus/resolve/8166b63ed4baafea3c2867a01050c6af919527d7/model.onnx"
                            .to_owned(),
                    input_width: 256,
                    input_height: 256,
                    recommended_tile_size: 256,
                    normalization: InputNormalization::UnitRange,
                    license: "BSD-3-Clause".to_owned(),
                },
                matte,
            ],
            ModelTier::NvidiaCuda => vec![
                ModelSpec {
                    kind: AiModelKind::SubjectSegmentation,
                    tier: ModelTier::NvidiaCuda,
                    name: "BEN2 (FP16)".to_owned(),
                    filename: "ben2_fp16.onnx".to_owned(),
                    approx_size_mb: 209,
                    description:
                        "Studio-grade FP16 BEN2 confidence-guided subject and fine hair matte segmentation."
                            .to_owned(),
                    download_url:
                        "https://huggingface.co/onnx-community/BEN2-ONNX/resolve/main/onnx/model_fp16.onnx"
                            .to_owned(),
                    input_width: 1024,
                    input_height: 1024,
                    recommended_tile_size: 1024,
                    normalization: InputNormalization::ImageNet,
                    license: "MIT".to_owned(),
                },
                ModelSpec {
                    kind: AiModelKind::SkySegmentation,
                    tier: ModelTier::NvidiaCuda,
                    name: "SegFormer-B5 ADE20K 640 (FP16)".to_owned(),
                    filename: "segformer_b5_ade_fp16.onnx".to_owned(),
                    approx_size_mb: 164,
                    description:
                        "High-capacity 640px SegFormer-B5 ADE20K Sky + Landscape (Mountains, Water, Vegetation, Architecture) segmentation."
                            .to_owned(),
                    download_url:
                        "https://huggingface.co/Xenova/segformer-b5-finetuned-ade-640-640/resolve/main/onnx/model_fp16.onnx"
                            .to_owned(),
                    input_width: 640,
                    input_height: 640,
                    recommended_tile_size: 640,
                    normalization: InputNormalization::ImageNet,
                    license: "Apache-2.0".to_owned(),
                },
                ModelSpec {
                    kind: AiModelKind::DepthEstimation,
                    tier: ModelTier::NvidiaCuda,
                    name: "Depth Anything V2 Base (FP16)".to_owned(),
                    filename: "depth_anything_v2_base_fp16.onnx".to_owned(),
                    approx_size_mb: 186,
                    description:
                        "High-precision FP16 ViT-Base monocular depth estimation for fine bokeh and haze masks."
                            .to_owned(),
                    download_url:
                        "https://huggingface.co/onnx-community/depth-anything-v2-base/resolve/main/onnx/model_fp16.onnx"
                            .to_owned(),
                    input_width: 518,
                    input_height: 518,
                    recommended_tile_size: 518,
                    normalization: InputNormalization::ImageNet,
                    license: "Apache-2.0".to_owned(),
                },
                ModelSpec {
                    kind: AiModelKind::NeuralDenoise,
                    tier: ModelTier::NvidiaCuda,
                    name: "NAFNet-SIDD-width64".to_owned(),
                    filename: "nafnet_sidd_w64.onnx".to_owned(),
                    approx_size_mb: 446,
                    description:
                        "Studio-grade NAFNet width-64 neural photo denoiser (512px GPU tiles on NVIDIA)."
                            .to_owned(),
                    download_url:
                        "https://huggingface.co/deepghs/image_restoration/resolve/main/NAFNet-SIDD-width64_v1.onnx"
                            .to_owned(),
                    input_width: 512,
                    input_height: 512,
                    recommended_tile_size: 512,
                    normalization: InputNormalization::UnitRange,
                    license: "MIT".to_owned(),
                },
                ModelSpec {
                    kind: AiModelKind::ObjectRemove,
                    tier: ModelTier::NvidiaCuda,
                    name: "LaMa-512 FP16".to_owned(),
                    filename: "lama_big_fp16.onnx".to_owned(),
                    approx_size_mb: 102,
                    description:
                        "FP16 object removal and background inpainting."
                            .to_owned(),
                    download_url:
                        "https://huggingface.co/g-ronimo/lama/resolve/7be723c92809c3b52f1bc11c1c403081b5243656/lama_512_fp16.onnx"
                            .to_owned(),
                    input_width: 512,
                    input_height: 512,
                    recommended_tile_size: 512,
                    normalization: InputNormalization::UnitRange,
                    license: "Apache-2.0".to_owned(),
                },
                ModelSpec {
                    kind: AiModelKind::ObjectSelect,
                    tier: ModelTier::NvidiaCuda,
                    name: "MobileSAM (Encoder + Decoder)".to_owned(),
                    filename: "mobile_sam_image_encoder.onnx".to_owned(),
                    approx_size_mb: 43,
                    description:
                        "Two-stage box-prompted MobileSAM encoder + mask decoder for precise object selection."
                            .to_owned(),
                    download_url:
                        "https://huggingface.co/Acly/MobileSAM/resolve/main/mobile_sam_image_encoder.onnx"
                            .to_owned(),
                    input_width: 1024,
                    input_height: 1024,
                    recommended_tile_size: 1024,
                    normalization: InputNormalization::ImageNet,
                    license: "Apache-2.0".to_owned(),
                },
                ModelSpec {
                    kind: AiModelKind::PeopleSegment,
                    tier: ModelTier::NvidiaCuda,
                    name: "SegFormer-B5 Face Parsing (FP16)".to_owned(),
                    filename: "face_parsing_fp16.onnx".to_owned(),
                    approx_size_mb: 164,
                    description:
                        "19-class SegFormer-B5 portrait face parsing (face skin, eyes, lips, hair, neck)."
                            .to_owned(),
                    download_url:
                        "https://huggingface.co/Xenova/face-parsing/resolve/main/onnx/model_fp16.onnx"
                            .to_owned(),
                    input_width: 512,
                    input_height: 512,
                    recommended_tile_size: 512,
                    normalization: InputNormalization::ImageNet,
                    license: "MIT".to_owned(),
                },
                ModelSpec {
                    kind: AiModelKind::HumanParsing,
                    tier: ModelTier::NvidiaCuda,
                    name: "SegFormer-B2 Human/Clothes (FP16)".to_owned(),
                    filename: "segformer_b2_clothes_fp16.onnx".to_owned(),
                    approx_size_mb: 53,
                    description:
                        "18-class SegFormer-B2 human body and clothing parsing (clothes, arms, legs, hair, face)."
                            .to_owned(),
                    download_url:
                        "https://huggingface.co/Xenova/segformer_b2_clothes/resolve/main/onnx/model_fp16.onnx"
                            .to_owned(),
                    input_width: 512,
                    input_height: 512,
                    recommended_tile_size: 512,
                    normalization: InputNormalization::ImageNet,
                    license: "MIT".to_owned(),
                },
                ModelSpec {
                    kind: AiModelKind::SuperResolution,
                    tier: ModelTier::NvidiaCuda,
                    name: "Real-ESRGAN x2plus FP16".to_owned(),
                    filename: "realesrgan_x2_fp16.onnx".to_owned(),
                    approx_size_mb: 32,
                    description:
                        "High-precision FP16 Real-ESRGAN 2x neural super resolution (512px GPU tiles)."
                            .to_owned(),
                    download_url:
                        "https://huggingface.co/skillsafe-ai/realesrgan-x2plus/resolve/8166b63ed4baafea3c2867a01050c6af919527d7/model_fp16.onnx"
                            .to_owned(),
                    input_width: 256,
                    input_height: 256,
                    recommended_tile_size: 512,
                    normalization: InputNormalization::UnitRange,
                    license: "BSD-3-Clause".to_owned(),
                },
                matte,
            ],
        }
    }

    /// Returns the default [`ModelTier::Standard`] catalog of supported opt-in local ONNX models.
    pub fn catalog() -> Vec<ModelSpec> {
        Self::catalog_for_tier(ModelTier::Standard)
    }

    /// Returns the catalog specification for a specific model kind and tier.
    pub fn spec_for_tier(kind: AiModelKind, tier: ModelTier) -> ModelSpec {
        Self::catalog_for_tier(tier)
            .into_iter()
            .find(|spec| spec.kind == kind)
            .expect("all AiModelKind variants are registered in ModelManager::catalog_for_tier")
    }

    /// Returns the catalog specification for a specific model kind in [`ModelTier::Standard`].
    pub fn spec_for(kind: AiModelKind) -> ModelSpec {
        Self::spec_for_tier(kind, ModelTier::Standard)
    }

    /// Returns the expected filesystem path for `(kind, tier)` inside `models_dir`.
    pub fn model_path_for_tier(&self, kind: AiModelKind, tier: ModelTier) -> PathBuf {
        self.models_dir
            .join(Self::spec_for_tier(kind, tier).filename)
    }

    /// Returns the expected filesystem path for `kind` in `self.preferred_tier`.
    pub fn model_path(&self, kind: AiModelKind) -> PathBuf {
        self.model_path_for_tier(kind, self.preferred_tier)
    }

    /// Returns `true` if the `.onnx` weight file (and any required companion files)
    /// for `(kind, tier)` exist on disk.
    pub fn is_installed_for_tier(&self, kind: AiModelKind, tier: ModelTier) -> bool {
        let spec = Self::spec_for_tier(kind, tier);
        if !self.models_dir.join(&spec.filename).is_file() {
            return false;
        }
        spec.companion_downloads()
            .into_iter()
            .all(|(companion_file, _)| self.models_dir.join(companion_file).is_file())
    }

    /// Returns `true` if the `.onnx` weight file for `kind` in `self.preferred_tier` exists on disk.
    pub fn is_installed(&self, kind: AiModelKind) -> bool {
        self.is_installed_for_tier(kind, self.preferred_tier)
    }

    /// Returns the total on-disk size in bytes of the installed model (plus companions) for `(kind, tier)`, if present.
    pub fn installed_size_bytes_for_tier(&self, kind: AiModelKind, tier: ModelTier) -> Option<u64> {
        if !self.is_installed_for_tier(kind, tier) {
            return None;
        }
        let spec = Self::spec_for_tier(kind, tier);
        let mut total = fs::metadata(self.models_dir.join(&spec.filename))
            .ok()
            .filter(|m| m.is_file())?
            .len();
        for (companion_file, _) in spec.companion_downloads() {
            if let Ok(meta) = fs::metadata(self.models_dir.join(companion_file))
                && meta.is_file()
            {
                total = total.saturating_add(meta.len());
            }
        }
        Some(total)
    }

    /// Returns the on-disk size in bytes of the installed model for `kind` in `self.preferred_tier`.
    pub fn installed_size_bytes(&self, kind: AiModelKind) -> Option<u64> {
        self.installed_size_bytes_for_tier(kind, self.preferred_tier)
    }

    /// Returns backwards-compatible legacy model descriptors so weights downloaded by earlier
    /// versions of RAWr continue to resolve seamlessly until replaced with upgraded FP16 models.
    fn legacy_specs_for(kind: AiModelKind) -> Vec<ModelSpec> {
        match kind {
            AiModelKind::SubjectSegmentation => vec![ModelSpec {
                kind: AiModelKind::SubjectSegmentation,
                tier: ModelTier::Standard,
                name: "RMBG-1.4 (INT8 Legacy)".to_owned(),
                filename: "rmbg_1_4_quant.onnx".to_owned(),
                approx_size_mb: 42,
                description: "Legacy RMBG-1.4 INT8 subject segmentation model.".to_owned(),
                download_url:
                    "https://huggingface.co/briaai/RMBG-1.4/resolve/main/onnx/model_quantized.onnx"
                        .to_owned(),
                input_width: 1024,
                input_height: 1024,
                recommended_tile_size: 1024,
                normalization: InputNormalization::ZeroCentered,
                license: "BRIA Non-Commercial".to_owned(),
            }],
            AiModelKind::SkySegmentation => vec![
                ModelSpec {
                    kind: AiModelKind::SkySegmentation,
                    tier: ModelTier::NvidiaCuda,
                    name: "SegFormer-B2 ADE20K (FP32 Legacy)".to_owned(),
                    filename: "segformer_b2_ade_fp32.onnx".to_owned(),
                    approx_size_mb: 105,
                    description: "Legacy SegFormer-B2 ADE20K FP32 sky/landscape model.".to_owned(),
                    download_url:
                        "https://huggingface.co/Xenova/segformer-b2-finetuned-ade-512-512/resolve/main/onnx/model.onnx"
                            .to_owned(),
                    input_width: 512,
                    input_height: 512,
                    recommended_tile_size: 512,
                    normalization: InputNormalization::ImageNet,
                    license: "Apache-2.0".to_owned(),
                },
                ModelSpec {
                    kind: AiModelKind::SkySegmentation,
                    tier: ModelTier::Standard,
                    name: "SegFormer-B0 ADE20K (INT8 Legacy)".to_owned(),
                    filename: "segformer_b0_ade_quant.onnx".to_owned(),
                    approx_size_mb: 4,
                    description: "Legacy SegFormer-B0 ADE20K INT8 sky/landscape model.".to_owned(),
                    download_url:
                        "https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512/resolve/main/onnx/model_quantized.onnx"
                            .to_owned(),
                    input_width: 512,
                    input_height: 512,
                    recommended_tile_size: 512,
                    normalization: InputNormalization::ImageNet,
                    license: "Apache-2.0".to_owned(),
                },
            ],
            AiModelKind::DepthEstimation => vec![ModelSpec {
                kind: AiModelKind::DepthEstimation,
                tier: ModelTier::Standard,
                name: "Depth Anything V2 Small (INT8 Legacy)".to_owned(),
                filename: "depth_anything_v2_small_quant.onnx".to_owned(),
                approx_size_mb: 26,
                description: "Legacy Depth Anything V2 Small INT8 depth model.".to_owned(),
                download_url:
                    "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx"
                        .to_owned(),
                input_width: 518,
                input_height: 518,
                recommended_tile_size: 518,
                normalization: InputNormalization::ImageNet,
                license: "Apache-2.0".to_owned(),
            }],
            AiModelKind::PeopleSegment => vec![
                ModelSpec {
                    kind: AiModelKind::PeopleSegment,
                    tier: ModelTier::Standard,
                    name: "BiSeNet Portrait (Legacy)".to_owned(),
                    filename: "bisenet_portrait.onnx".to_owned(),
                    approx_size_mb: 48,
                    description: "Legacy BiSeNet portrait face parsing model.".to_owned(),
                    download_url:
                        "https://huggingface.co/Xenova/face-parsing/resolve/main/onnx/model_fp16.onnx"
                            .to_owned(),
                    input_width: 512,
                    input_height: 512,
                    recommended_tile_size: 512,
                    normalization: InputNormalization::ImageNet,
                    license: "MIT".to_owned(),
                },
                ModelSpec {
                    kind: AiModelKind::PeopleSegment,
                    tier: ModelTier::NvidiaCuda,
                    name: "SegFormer-Human (FP16 Legacy)".to_owned(),
                    filename: "segformer_human_fp16.onnx".to_owned(),
                    approx_size_mb: 164,
                    description: "Legacy SegFormer human parsing model.".to_owned(),
                    download_url:
                        "https://huggingface.co/Xenova/segformer_b2_clothes/resolve/main/onnx/model_fp16.onnx"
                            .to_owned(),
                    input_width: 512,
                    input_height: 512,
                    recommended_tile_size: 512,
                    normalization: InputNormalization::ImageNet,
                    license: "MIT".to_owned(),
                },
            ],
            AiModelKind::HumanParsing => vec![ModelSpec {
                kind: AiModelKind::HumanParsing,
                tier: ModelTier::Standard,
                name: "SegFormer-Human (FP16 Legacy)".to_owned(),
                filename: "segformer_human_fp16.onnx".to_owned(),
                approx_size_mb: 164,
                description: "Legacy SegFormer human/clothes parsing model.".to_owned(),
                download_url:
                    "https://huggingface.co/Xenova/segformer_b2_clothes/resolve/main/onnx/model_fp16.onnx"
                        .to_owned(),
                input_width: 512,
                input_height: 512,
                recommended_tile_size: 512,
                normalization: InputNormalization::ImageNet,
                license: "MIT".to_owned(),
            }],
            AiModelKind::ObjectSelect => vec![ModelSpec {
                kind: AiModelKind::ObjectSelect,
                tier: ModelTier::Standard,
                name: "MobileSAM (Legacy)".to_owned(),
                filename: "mobile_sam.onnx".to_owned(),
                approx_size_mb: 38,
                description: "Legacy MobileSAM encoder + decoder.".to_owned(),
                download_url:
                    "https://huggingface.co/Acly/MobileSAM/resolve/main/mobile_sam_image_encoder.onnx"
                        .to_owned(),
                input_width: 1024,
                input_height: 1024,
                recommended_tile_size: 1024,
                normalization: InputNormalization::ImageNet,
                license: "Apache-2.0".to_owned(),
            }],
            _ => Vec::new(),
        }
    }

    /// Resolves the best installed `(ModelSpec, PathBuf)` for `kind`, preferring
    /// `self.preferred_tier`, transparently falling back to the alternate tier, and
    /// finally checking backwards-compatible legacy filenames already on disk.
    pub fn resolve_installed(&self, kind: AiModelKind) -> Option<(ModelSpec, PathBuf)> {
        for tier in [self.preferred_tier, self.preferred_tier.other()] {
            if self.is_installed_for_tier(kind, tier) {
                return Some((
                    Self::spec_for_tier(kind, tier),
                    self.model_path_for_tier(kind, tier),
                ));
            }
        }
        for legacy in Self::legacy_specs_for(kind) {
            let path = self.models_dir.join(&legacy.filename);
            if !path.is_file() {
                continue;
            }
            let companions_ok = legacy
                .companion_downloads()
                .into_iter()
                .all(|(companion_file, _)| self.models_dir.join(companion_file).is_file());
            if companions_ok {
                return Some((legacy, path));
            }
        }
        None
    }

    /// Returns all model kinds installed for `tier` in `models_dir`.
    pub fn installed_models_for_tier(&self, tier: ModelTier) -> Vec<AiModelKind> {
        AiModelKind::ALL
            .into_iter()
            .filter(|&kind| self.is_installed_for_tier(kind, tier))
            .collect()
    }

    /// Returns all model kinds currently present in `models_dir` for `self.preferred_tier`.
    pub fn installed_models(&self) -> Vec<AiModelKind> {
        self.installed_models_for_tier(self.preferred_tier)
    }

    /// Streams and downloads the verified open-source ONNX weights for `(kind, tier)` into `models_dir`.
    ///
    /// Downloads to a temporary `.part` file in 64 KB chunks, invokes `on_progress` roughly
    /// every 128 KB, checks `cancel` on every chunk (cleaning up `.part` if cancelled),
    /// verifies the file is larger than 1024 bytes, and atomically replaces the final `.onnx` file.
    pub fn download_model_for_tier(
        &self,
        kind: AiModelKind,
        tier: ModelTier,
        cancel: &AtomicBool,
        mut on_progress: impl FnMut(DownloadProgress),
    ) -> Result<PathBuf, AiError> {
        let spec = Self::spec_for_tier(kind, tier);
        let final_path = self.model_path_for_tier(kind, tier);
        let denoise_model = match (kind, tier) {
            (AiModelKind::NeuralDenoise, ModelTier::Standard) => Some(DenoiseModelId::ScunetPsnr),
            (AiModelKind::NeuralDenoise, ModelTier::NvidiaCuda) => {
                Some(DenoiseModelId::NafnetSiddW64)
            }
            _ => None,
        };
        let installed_path = self.download_url_to_path(
            &spec.name,
            &spec.download_url,
            &final_path,
            kind,
            tier,
            denoise_model,
            cancel,
            &mut on_progress,
        )?;

        for (companion_filename, companion_url) in spec.companion_downloads() {
            if cancel.load(Ordering::Acquire) {
                return Err(AiError::Cancelled);
            }
            let companion_path = self.models_dir.join(companion_filename);
            let companion_label = format!("{} ({})", spec.name, companion_filename);
            self.download_url_to_path(
                &companion_label,
                companion_url,
                &companion_path,
                kind,
                tier,
                denoise_model,
                cancel,
                &mut on_progress,
            )?;
        }

        Ok(installed_path)
    }

    /// Streams and downloads the verified ONNX weights for `kind` in `self.preferred_tier`.
    pub fn download_model(
        &self,
        kind: AiModelKind,
        cancel: &AtomicBool,
        on_progress: impl FnMut(DownloadProgress),
    ) -> Result<PathBuf, AiError> {
        self.download_model_for_tier(kind, self.preferred_tier, cancel, on_progress)
    }

    /// Imports a user-supplied local `.onnx` file into `models_dir` for `(kind, tier)`.
    pub fn import_local_model_for_tier(
        &self,
        kind: AiModelKind,
        tier: ModelTier,
        source_path: &Path,
    ) -> Result<PathBuf, AiError> {
        let dest_path = self.model_path_for_tier(kind, tier);
        let label = format!("{} [{}]", kind.label(), tier.short_label());
        self.import_file_to_path(&label, source_path, &dest_path)
    }

    /// Imports a user-supplied local `.onnx` file into `models_dir` for `kind` in `self.preferred_tier`.
    pub fn import_local_model(
        &self,
        kind: AiModelKind,
        source_path: &Path,
    ) -> Result<PathBuf, AiError> {
        self.import_local_model_for_tier(kind, self.preferred_tier, source_path)
    }

    /// Deletes the installed `.onnx` file (and any companion files) for `(kind, tier)`
    /// and evicts any cached ONNX sessions.
    pub fn delete_model_for_tier(&self, kind: AiModelKind, tier: ModelTier) -> Result<(), AiError> {
        let spec = Self::spec_for_tier(kind, tier);
        let path = self.model_path_for_tier(kind, tier);
        evict_session_if_enabled(&path);

        let part_path = part_path_for(&path);
        if part_path.exists() {
            let _ = fs::remove_file(&part_path);
        }

        if path.exists() {
            fs::remove_file(&path)?;
            info!(
                "Deleted {} [{}] model at {}",
                kind.label(),
                tier.short_label(),
                path.display()
            );
        }

        for (companion_filename, _) in spec.companion_downloads() {
            let companion_path = self.models_dir.join(companion_filename);
            evict_session_if_enabled(&companion_path);
            let companion_part = part_path_for(&companion_path);
            if companion_part.exists() {
                let _ = fs::remove_file(&companion_part);
            }
            if companion_path.exists() {
                fs::remove_file(&companion_path)?;
                info!(
                    "Deleted {} companion file at {}",
                    kind.label(),
                    companion_path.display()
                );
            }
        }

        Ok(())
    }

    /// Deletes the installed `.onnx` file for `kind` in `self.preferred_tier` and evicts any cached session.
    pub fn delete_model(&self, kind: AiModelKind) -> Result<(), AiError> {
        self.delete_model_for_tier(kind, self.preferred_tier)
    }
}
