//! Opt-in local AI model registry, streaming downloader, and execution-provider discovery.
//!
//! Models are strictly opt-in and stored locally inside a user-configured directory.
//! When no `.onnx` weights are installed (or when built without the optional `onnx`
//! feature), `rawr-ai` transparently falls back to its built-in pure-Rust offline
//! semantic masking and Non-Local Means denoising engines.

use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;
use thiserror::Error;
use tracing::info;

/// Errors returned by local AI model management and ONNX inference operations.
#[derive(Debug, Error)]
pub enum AiError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("HTTP download error: {0}")]
    Http(String),
    #[error("Operation cancelled")]
    Cancelled,
    #[error("Invalid model: {0}")]
    InvalidModel(String),
    #[error("ONNX inference error: {0}")]
    Inference(String),
}

/// Supported local AI model families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AiModelKind {
    SubjectSegmentation,
    SkySegmentation,
    DepthEstimation,
    NeuralDenoise,
    ObjectRemove,
    ObjectSelect,
    PeopleSegment,
    HumanParsing,
    SuperResolution,
}

impl AiModelKind {
    /// All known model kinds in canonical UI order.
    pub const ALL: [Self; 9] = [
        Self::SubjectSegmentation,
        Self::SkySegmentation,
        Self::DepthEstimation,
        Self::NeuralDenoise,
        Self::ObjectRemove,
        Self::ObjectSelect,
        Self::PeopleSegment,
        Self::HumanParsing,
        Self::SuperResolution,
    ];

    /// Short human-readable label for UI display.
    pub fn label(self) -> &'static str {
        match self {
            Self::SubjectSegmentation => "Subject Segmentation",
            Self::SkySegmentation => "Sky Segmentation",
            Self::DepthEstimation => "Depth Estimation",
            Self::NeuralDenoise => "Neural Denoise",
            Self::ObjectRemove => "AI Remove (Inpainting)",
            Self::ObjectSelect => "AI Object Select",
            Self::PeopleSegment => "AI People Parsing",
            Self::HumanParsing => "AI Human / Clothes Parsing",
            Self::SuperResolution => "AI Super Resolution 2x",
        }
    }
}

/// Quality / hardware tier for the dual-tier local ONNX model catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ModelTier {
    #[default]
    Standard,
    NvidiaCuda,
}

impl ModelTier {
    /// All supported catalog tiers in canonical UI order.
    pub const ALL: [Self; 2] = [Self::Standard, Self::NvidiaCuda];

    /// Full human-readable tier label for segmented controls and settings.
    pub fn label(self) -> &'static str {
        match self {
            Self::Standard => "Standard (Compact)",
            Self::NvidiaCuda => "NVIDIA CUDA (HQ / FP16)",
        }
    }

    /// Compact tier label for inline status badges.
    pub fn short_label(self) -> &'static str {
        match self {
            Self::Standard => "Standard",
            Self::NvidiaCuda => "CUDA HQ",
        }
    }

    /// Returns the complementary tier for graceful cross-tier resolution.
    pub fn other(self) -> Self {
        match self {
            Self::Standard => Self::NvidiaCuda,
            Self::NvidiaCuda => Self::Standard,
        }
    }
}

/// RGB input normalization convention required by an ONNX vision model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputNormalization {
    /// `(x - 0.5) / 1.0` -> `[-0.5, 0.5]` (e.g. RMBG-1.4).
    ZeroCentered,
    /// `(x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]` (ImageNet standard).
    ImageNet,
    /// `[0.0, 1.0]` unit sRGB range (e.g. SCUNet-PSNR, NAFNet-SIDD).
    UnitRange,
}

impl InputNormalization {
    /// Returns per-channel `(mean, std)` normalization parameters.
    pub fn mean_std(self) -> ([f32; 3], [f32; 3]) {
        match self {
            Self::ZeroCentered => ([0.5, 0.5, 0.5], [1.0, 1.0, 1.0]),
            Self::ImageNet => ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            Self::UnitRange => ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
        }
    }
}

/// Hardware execution provider for optional ONNX Runtime inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AiExecutionProvider {
    Cuda,
    TensorRtRtx,
    DirectML,
    CoreML,
    WebGpu,
    Vulkan,
    Cpu,
}

impl AiExecutionProvider {
    /// Returns the recommended local hardware execution provider for the host OS.
    pub fn recommended_for_host() -> Self {
        #[cfg(feature = "cuda")]
        {
            Self::Cuda
        }
        #[cfg(all(not(feature = "cuda"), target_os = "windows"))]
        {
            Self::DirectML
        }
        #[cfg(all(not(feature = "cuda"), target_os = "macos", target_arch = "aarch64"))]
        {
            Self::WebGpu
        }
        #[cfg(all(
            not(feature = "cuda"),
            target_os = "macos",
            not(target_arch = "aarch64")
        ))]
        {
            Self::CoreML
        }
        #[cfg(all(not(feature = "cuda"), target_os = "linux", target_arch = "x86_64"))]
        {
            Self::WebGpu
        }
        #[cfg(all(
            not(feature = "cuda"),
            not(any(
                target_os = "windows",
                target_os = "macos",
                all(target_os = "linux", target_arch = "x86_64")
            ))
        ))]
        {
            Self::Cpu
        }
    }

    /// Returns `true` for dedicated NVIDIA GPU execution providers (`CUDA` or `TensorRT-RTX`).
    pub fn is_nvidia_gpu(self) -> bool {
        matches!(self, Self::Cuda | Self::TensorRtRtx)
    }

    /// Human-readable name for status indicators and preferences.
    pub fn label(self) -> &'static str {
        match self {
            Self::Cuda => "CUDA (GPU)",
            Self::TensorRtRtx => "TensorRT-RTX (GPU)",
            Self::DirectML => "DirectML (GPU)",
            Self::CoreML => "CoreML / Metal (GPU)",
            Self::WebGpu => {
                #[cfg(target_os = "macos")]
                {
                    "WebGPU / Metal (GPU)"
                }
                #[cfg(not(target_os = "macos"))]
                {
                    "WebGPU / Vulkan (GPU)"
                }
            }
            Self::Vulkan => "Vulkan (GPU)",
            Self::Cpu => "CPU",
        }
    }
}

/// Progress snapshot emitted while streaming a model download from disk/network.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DownloadProgress {
    pub kind: AiModelKind,
    pub tier: ModelTier,
    pub denoise_model: Option<DenoiseModelId>,
    pub bytes_downloaded: u64,
    pub total_bytes: Option<u64>,
}

/// How a neural denoise model consumes pixels and produces denoised Linear Rec.2020 output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DenoisePipelineKind {
    /// Native Linear Rec.2020 FP16 + EXIF ISO conditioning (`cond = min(iso, 65535) / 6400`),
    /// using Malvar-He-Cutler 5x5 gradient-corrected Bayer demosaicing (RawForge TreeNet).
    RawForgeLinearRec2020Iso,
    /// True pre-demosaic 4-channel packed Bayer RGGB `[1, 4, 512, 512] -> [1, 3, 1024, 1024]`
    /// joint demosaic + denoise with per-tile least-squares gain recovery (RawNIND / Okeinla Bayer).
    PackedBayerJointDemosaic,
    /// Scene-linear Rec.2020 RGB `[1, 3, 512, 512]` with per-tile gain matching (Okeinla Linear â€”
    /// supports Bayer, Fuji X-Trans, and linear DNGs).
    LinearRec2020GainMatched,
    /// Post-demosaic sRGB `[0, 1]` tiled restoration (SCUNet-GAN / NAFNet-SIDD / SCUNet-PSNR).
    SrgbTiled,
}

/// User-selectable AI Denoise model catalog entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DenoiseModelId {
    /// Automatic: picks the best installed RAW-native / ONNX model for the active photo, else Built-in NLM.
    #[default]
    Auto,
    /// RawForge TreeNet Heavy (~21 MB FP16, MIT) â€” Linear Rec.2020 + ISO-conditioned (Recommended).
    RawForgeTreeNetHeavy,
    /// RawForge TreeNet Standard (~10 MB FP16, MIT) â€” Fast Linear Rec.2020 + ISO-conditioned.
    RawForgeTreeNet,
    /// RawForge TreeNet Light (~1.5 MB FP16, MIT) â€” Instant Linear Rec.2020 + ISO-conditioned.
    RawForgeTreeNetLight,
    /// RawNIND Bayer UtNet2 (~31 MB FP32, GPL-3.0) â€” True pre-demosaic Bayer joint demosaic+denoise.
    RawNindBayer,
    /// Okeinla 1.2 Bayer (~112 MB FP32, GPL-3.0) â€” NAFNet pre-demosaic Bayer joint demosaic+denoise.
    OkeinlaBayerV12,
    /// Okeinla 1.2 Linear (~112 MB FP32, GPL-3.0) â€” NAFNet Linear Rec.2020 (X-Trans + Bayer).
    OkeinlaLinearV12,
    /// SCUNet-GAN (~87 MB FP32, Apache-2.0) â€” Perceptual GAN sRGB denoiser with crisp texture.
    ScunetGan,
    /// NAFNet-SIDD-width64 (~446 MB FP32, MIT) â€” Heavy sRGB denoiser.
    NafnetSiddW64,
    /// SCUNet-PSNR (~87 MB FP32, Apache-2.0) â€” Smooth sRGB PSNR denoiser.
    ScunetPsnr,
    /// Built-in pure-Rust offline Non-Local Means denoiser (always available, zero download).
    BuiltinNlm,
}

impl DenoiseModelId {
    /// All downloadable ONNX denoise models in recommended UI order.
    pub const DOWNLOADABLE: [Self; 9] = [
        Self::RawForgeTreeNetHeavy,
        Self::RawForgeTreeNet,
        Self::RawForgeTreeNetLight,
        Self::RawNindBayer,
        Self::OkeinlaBayerV12,
        Self::OkeinlaLinearV12,
        Self::ScunetGan,
        Self::NafnetSiddW64,
        Self::ScunetPsnr,
    ];

    /// All selector options shown in the Detail -> AI Denoise dropdown.
    pub const ALL_OPTIONS: [Self; 11] = [
        Self::Auto,
        Self::RawForgeTreeNetHeavy,
        Self::RawForgeTreeNet,
        Self::RawForgeTreeNetLight,
        Self::RawNindBayer,
        Self::OkeinlaBayerV12,
        Self::OkeinlaLinearV12,
        Self::ScunetGan,
        Self::NafnetSiddW64,
        Self::ScunetPsnr,
        Self::BuiltinNlm,
    ];

    /// Stable string ID for persisting in `AppPreferences`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::RawForgeTreeNetHeavy => "raw_forge_tree_net_heavy",
            Self::RawForgeTreeNet => "raw_forge_tree_net",
            Self::RawForgeTreeNetLight => "raw_forge_tree_net_light",
            Self::RawNindBayer => "raw_nind_bayer",
            Self::OkeinlaBayerV12 => "okeinla_bayer_v12",
            Self::OkeinlaLinearV12 => "okeinla_linear_v12",
            Self::ScunetGan => "scunet_gan",
            Self::NafnetSiddW64 => "nafnet_sidd_w64",
            Self::ScunetPsnr => "scunet_psnr",
            Self::BuiltinNlm => "builtin_nlm",
        }
    }

    /// Parses a persisted preference string back into a [`DenoiseModelId`].
    pub fn from_str_opt(s: &str) -> Option<Self> {
        Self::ALL_OPTIONS.into_iter().find(|id| id.as_str() == s)
    }

    /// Concise display name for dropdowns and inline badges.
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (Best Installed)",
            Self::RawForgeTreeNetHeavy => "TreeNet RAW Heavy",
            Self::RawForgeTreeNet => "TreeNet RAW Standard",
            Self::RawForgeTreeNetLight => "TreeNet RAW Light",
            Self::RawNindBayer => "RawNIND Bayer",
            Self::OkeinlaBayerV12 => "Okeinla 1.2 Bayer",
            Self::OkeinlaLinearV12 => "Okeinla 1.2 Linear",
            Self::ScunetGan => "SCUNet-GAN",
            Self::NafnetSiddW64 => "NAFNet-SIDD-w64",
            Self::ScunetPsnr => "SCUNet-PSNR",
            Self::BuiltinNlm => "Built-in NLM (CPU)",
        }
    }

    /// Short capability tag shown next to the model name in menus.
    pub fn badge(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::RawForgeTreeNetHeavy => "RAW FP16 Â· Best",
            Self::RawForgeTreeNet => "RAW FP16 Â· Fast",
            Self::RawForgeTreeNetLight => "RAW FP16 Â· Instant",
            Self::RawNindBayer => "Bayer Joint Â· Fast",
            Self::OkeinlaBayerV12 => "Bayer Joint Â· HQ",
            Self::OkeinlaLinearV12 => "Linear RAW Â· X-Trans",
            Self::ScunetGan => "sRGB Â· Crisp",
            Self::NafnetSiddW64 => "sRGB Â· Heavy",
            Self::ScunetPsnr => "sRGB Â· Smooth",
            Self::BuiltinNlm => "Offline",
        }
    }
}

/// Full catalog descriptor for a downloadable selectable AI Denoise ONNX model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DenoiseModelSpec {
    pub id: DenoiseModelId,
    pub name: String,
    pub filename: String,
    pub approx_size_mb: u32,
    pub description: String,
    pub download_url: String,
    pub pipeline: DenoisePipelineKind,
    pub tile_size: u32,
    pub tile_overlap: u32,
    pub requires_bayer: bool,
    pub normalization: InputNormalization,
    pub license: String,
}

/// Downloadable ONNX neural face detection and recognition model identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FaceModelId {
    /// OpenCV Zoo YuNet (`face_detection_yunet_2023mar.onnx`, ~0.23 MB, MIT).
    YuNetDetector,
    /// OpenCV Zoo SFace 128-D recognizer (`face_recognition_sface_2021dec.onnx`, ~36.9 MB, Apache-2.0).
    SFaceRecognizer,
}

impl FaceModelId {
    /// All downloadable face models in canonical UI order.
    pub const ALL: [Self; 2] = [Self::YuNetDetector, Self::SFaceRecognizer];

    /// Stable string ID for persistence.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::YuNetDetector => "yunet_detector",
            Self::SFaceRecognizer => "sface_recognizer",
        }
    }

    /// Short human-readable label for UI display.
    pub fn label(self) -> &'static str {
        match self {
            Self::YuNetDetector => "YuNet Face Detector",
            Self::SFaceRecognizer => "SFace 128-D Recognizer",
        }
    }
}

/// Catalog descriptor for a downloadable ONNX neural face model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FaceModelSpec {
    pub id: FaceModelId,
    pub name: String,
    pub filename: String,
    pub approx_size_mb: u32,
    pub description: String,
    pub download_url: String,
    pub license: String,
}

/// Optional local AI Generative Fill backend engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum GenerativeFillBackend {
    /// Default: in-process ONNX Runtime (`ort`) diffusion inpainting (~2.0 GB).
    #[default]
    Onnx,
    /// Optional HQ: `stable-diffusion.cpp` (`sd-cli`) + quantized GGUF weights (~9.8 GB).
    SdCppGguf,
}

impl GenerativeFillBackend {
    pub fn label(self) -> &'static str {
        match self {
            Self::Onnx => "ONNX Runtime (Default)",
            Self::SdCppGguf => "stable-diffusion.cpp GGUF (Optional HQ)",
        }
    }
}

/// Optional downloadable AI Generative Fill model pack identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum GenerativeFillModelId {
    /// Default: Realistic Vision V5.1 Inpainting FP16 ONNX (~2.0 GB, runs in-process via `ort`).
    #[default]
    OnnxRealisticVisionV51,
    /// Optional HQ: FLUX.1 Fill [dev] Q4_K_S GGUF + optional `stable-diffusion.cpp` runtime (~9.8 GB).
    SdCppFlux1FillQ4,
}

impl GenerativeFillModelId {
    /// All downloadable generative fill model packs in canonical UI order.
    pub const ALL: [Self; 2] = [Self::OnnxRealisticVisionV51, Self::SdCppFlux1FillQ4];

    /// Stable string ID for persistence.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OnnxRealisticVisionV51 => "onnx_realistic_vision_v51",
            Self::SdCppFlux1FillQ4 => "sdcpp_flux1_fill_q4",
        }
    }

    /// Parses a persisted preference string back into a [`GenerativeFillModelId`].
    pub fn from_str_opt(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|id| id.as_str() == s)
    }

    /// Execution backend for this model pack.
    pub fn backend(self) -> GenerativeFillBackend {
        match self {
            Self::OnnxRealisticVisionV51 => GenerativeFillBackend::Onnx,
            Self::SdCppFlux1FillQ4 => GenerativeFillBackend::SdCppGguf,
        }
    }

    /// Short human-readable label for UI display.
    pub fn label(self) -> &'static str {
        match self {
            Self::OnnxRealisticVisionV51 => "Realistic Vision V5.1 Inpaint (ONNX Â· Default)",
            Self::SdCppFlux1FillQ4 => "FLUX.1 Fill Q4 GGUF (Optional HQ)",
        }
    }

    /// Short capability badge for menus and status readouts.
    pub fn badge(self) -> &'static str {
        match self {
            Self::OnnxRealisticVisionV51 => "ONNX Â· ~2.0 GB",
            Self::SdCppFlux1FillQ4 => "GGUF HQ Â· ~9.8 GB",
        }
    }
}

/// Single downloadable file inside a multi-file generative fill pack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerativeFillPackFile {
    /// Relative path inside the model pack directory (forward slashes).
    pub relative_path: String,
    pub download_url: String,
    pub approx_size_mb: u32,
    /// `true` for plain text / JSON tokenizer assets served with `text/plain` or `application/json`.
    pub allow_text_content_type: bool,
}

/// Catalog descriptor for an opt-in multi-file local AI Generative Fill pack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerativeFillModelSpec {
    pub id: GenerativeFillModelId,
    pub backend: GenerativeFillBackend,
    pub name: String,
    /// Relative subdirectory inside `ModelManager::models_dir`.
    pub subdir: String,
    pub approx_size_mb: u32,
    pub description: String,
    pub license: String,
    pub files: Vec<GenerativeFillPackFile>,
}

/// Progress snapshot emitted while streaming a multi-file generative fill download.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerativeFillDownloadProgress {
    pub model_id: GenerativeFillModelId,
    pub file_index: usize,
    pub file_count: usize,
    pub file_label: String,
    pub bytes_downloaded: u64,
    pub total_bytes: Option<u64>,
}

/// Descriptor for an opt-in downloadable local ONNX model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub kind: AiModelKind,
    pub tier: ModelTier,
    pub name: String,
    pub filename: String,
    pub approx_size_mb: u32,
    pub description: String,
    pub download_url: String,
    pub input_width: u32,
    pub input_height: u32,
    pub recommended_tile_size: u32,
    pub normalization: InputNormalization,
    pub license: String,
}

impl ModelSpec {
    /// Returns any companion `.onnx` files `(filename, download_url)` that must be
    /// downloaded alongside the primary model (for example, MobileSAM's mask decoder).
    pub fn companion_downloads(&self) -> Vec<(&'static str, &'static str)> {
        match self.kind {
            AiModelKind::ObjectSelect => vec![(
                "sam_mask_decoder_single.onnx",
                "https://huggingface.co/Acly/MobileSAM/resolve/main/sam_mask_decoder_single.onnx",
            )],
            _ => Vec::new(),
        }
    }
}

/// Manages discovery, streaming downloads, local imports, and deletion of opt-in `.onnx` weights.
#[derive(Debug, Clone)]
pub struct ModelManager {
    pub models_dir: PathBuf,
    pub preferred_tier: ModelTier,
}

impl ModelManager {
    /// Creates a new manager rooted at `models_dir` defaulting to [`ModelTier::Standard`].
    pub fn new(models_dir: PathBuf) -> Self {
        Self {
            models_dir,
            preferred_tier: ModelTier::Standard,
        }
    }

    /// Configures the preferred catalog tier used for model resolution and default operations.
    pub fn with_preferred_tier(mut self, tier: ModelTier) -> Self {
        self.preferred_tier = tier;
        self
    }

    /// Returns the catalog of supported opt-in local ONNX models for the given [`ModelTier`].
    pub fn catalog_for_tier(tier: ModelTier) -> Vec<ModelSpec> {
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
                description: "NAFNet denoiser operating in demosaiced Linear Rec.2020 â€” ideal for Fuji X-Trans, Linear DNGs, and Bayer RAWs.".to_owned(),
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

    /// Returns the catalog of downloadable ONNX neural face detection & recognition models.
    pub fn face_catalog() -> Vec<FaceModelSpec> {
        vec![
            FaceModelSpec {
                id: FaceModelId::YuNetDetector,
                name: "YuNet Face Detector (ONNX)".to_owned(),
                filename: "face_detection_yunet_2023mar.onnx".to_owned(),
                approx_size_mb: 1,
                description: "Lightweight real-time ONNX neural face detector (OpenCV Zoo YuNet 2023mar, ~0.23 MB)."
                    .to_owned(),
                download_url: "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"
                    .to_owned(),
                license: "MIT".to_owned(),
            },
            FaceModelSpec {
                id: FaceModelId::SFaceRecognizer,
                name: "SFace 128-D Recognizer (ONNX)".to_owned(),
                filename: "face_recognition_sface_2021dec.onnx".to_owned(),
                approx_size_mb: 37,
                description: "128-D neural face identity embedding extractor for accurate People clustering (OpenCV Zoo SFace 2021dec, ~36.9 MB)."
                    .to_owned(),
                download_url: "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx"
                    .to_owned(),
                license: "Apache-2.0".to_owned(),
            },
        ]
    }

    /// Returns the catalog specification for a specific [`FaceModelId`].
    pub fn face_spec(id: FaceModelId) -> FaceModelSpec {
        Self::face_catalog()
            .into_iter()
            .find(|spec| spec.id == id)
            .expect("all FaceModelId variants are registered in ModelManager::face_catalog")
    }

    /// Returns the expected filesystem path for a face model inside `models_dir`.
    pub fn face_model_path(&self, id: FaceModelId) -> PathBuf {
        self.models_dir.join(Self::face_spec(id).filename)
    }

    /// Returns `true` if the `.onnx` weight file for `id` exists on disk.
    pub fn is_face_model_installed(&self, id: FaceModelId) -> bool {
        self.face_model_path(id).is_file()
    }

    /// Returns the on-disk size in bytes of an installed face model, if present.
    pub fn installed_face_size_bytes(&self, id: FaceModelId) -> Option<u64> {
        fs::metadata(self.face_model_path(id))
            .ok()
            .filter(|m| m.is_file())
            .map(|m| m.len())
    }

    /// Streams and downloads the ONNX weights for a neural face model into `models_dir`.
    pub fn download_face_model(
        &self,
        id: FaceModelId,
        cancel: &AtomicBool,
        mut on_progress: impl FnMut(u64, Option<u64>),
    ) -> Result<PathBuf, AiError> {
        let spec = Self::face_spec(id);
        let final_path = self.face_model_path(id);
        self.download_url_to_path(
            &spec.name,
            &spec.download_url,
            &final_path,
            AiModelKind::PeopleSegment,
            ModelTier::Standard,
            None,
            cancel,
            |p| on_progress(p.bytes_downloaded, p.total_bytes),
        )
    }

    /// Imports a local `.onnx` file into `models_dir` for a neural face model.
    pub fn import_local_face_model(
        &self,
        id: FaceModelId,
        source_path: &Path,
    ) -> Result<PathBuf, AiError> {
        let spec = Self::face_spec(id);
        let dest_path = self.face_model_path(id);
        self.import_file_to_path(&spec.name, source_path, &dest_path)
    }

    /// Deletes the installed `.onnx` file for a neural face model and evicts its cached session.
    pub fn delete_face_model(&self, id: FaceModelId) -> Result<(), AiError> {
        let spec = Self::face_spec(id);
        let path = self.face_model_path(id);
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

    /// Returns the catalog of optional downloadable local AI Generative Fill packs.
    ///
    /// - [`GenerativeFillModelId::OnnxRealisticVisionV51`] (Default): Pure ONNX Runtime FP16
    ///   photorealistic 9-channel inpainting pack (~2.0 GB), zero external runtime required.
    /// - [`GenerativeFillModelId::SdCppFlux1FillQ4`] (Optional HQ): Quantized FLUX.1 Fill [dev]
    ///   Q4_K_S GGUF + CLIP-L + T5-XXL Q4 + VAE (~9.8 GB) powered by an optional on-demand
    ///   `stable-diffusion.cpp` (`sd-cli`) runtime binary downloaded into `models_dir`.
    pub fn generative_fill_catalog() -> Vec<GenerativeFillModelSpec> {
        const RV_BASE: &str =
            "https://huggingface.co/RanaLLC/Realistic_Vision_V5.1-inpainting-onnx-fp16/resolve/main";
        vec![
            GenerativeFillModelSpec {
                id: GenerativeFillModelId::OnnxRealisticVisionV51,
                backend: GenerativeFillBackend::Onnx,
                name: "Realistic Vision V5.1 Inpaint (ONNX FP16)".to_owned(),
                subdir: "gen_fill/realistic_vision_v51_inpaint".to_owned(),
                approx_size_mb: 2036,
                description: "Default local Generative Fill pack running directly inside RAWr's ONNX Runtime GPU engine (no external runtime required).".to_owned(),
                license: "CreativeML OpenRAIL-M".to_owned(),
                files: vec![
                    GenerativeFillPackFile {
                        relative_path: "tokenizer/vocab.json".to_owned(),
                        download_url: format!("{RV_BASE}/tokenizer/vocab.json"),
                        approx_size_mb: 1,
                        allow_text_content_type: true,
                    },
                    GenerativeFillPackFile {
                        relative_path: "tokenizer/merges.txt".to_owned(),
                        download_url: format!("{RV_BASE}/tokenizer/merges.txt"),
                        approx_size_mb: 1,
                        allow_text_content_type: true,
                    },
                    GenerativeFillPackFile {
                        relative_path: "text_encoder/model.onnx".to_owned(),
                        download_url: format!("{RV_BASE}/text_encoder/model.onnx"),
                        approx_size_mb: 235,
                        allow_text_content_type: false,
                    },
                    GenerativeFillPackFile {
                        relative_path: "vae_encoder/model.onnx".to_owned(),
                        download_url: format!("{RV_BASE}/vae_encoder/model.onnx"),
                        approx_size_mb: 65,
                        allow_text_content_type: false,
                    },
                    GenerativeFillPackFile {
                        relative_path: "vae_decoder/model.onnx".to_owned(),
                        download_url: format!("{RV_BASE}/vae_decoder/model.onnx"),
                        approx_size_mb: 95,
                        allow_text_content_type: false,
                    },
                    GenerativeFillPackFile {
                        relative_path: "unet/model.onnx".to_owned(),
                        download_url: format!("{RV_BASE}/unet/model.onnx"),
                        approx_size_mb: 1640,
                        allow_text_content_type: false,
                    },
                ],
            },
            GenerativeFillModelSpec {
                id: GenerativeFillModelId::SdCppFlux1FillQ4,
                backend: GenerativeFillBackend::SdCppGguf,
                name: "FLUX.1 Fill [dev] Q4 GGUF (Optional HQ)".to_owned(),
                subdir: "gen_fill/flux1_fill_q4".to_owned(),
                approx_size_mb: 9840,
                description: "Optional studio-grade FLUX.1 Fill GGUF pack + on-demand stable-diffusion.cpp GPU engine (Vulkan/Metal) stored inside RAWr's models folder.".to_owned(),
                license: "FLUX.1 [dev] Non-Commercial".to_owned(),
                files: vec![
                    GenerativeFillPackFile {
                        relative_path: "clip_l.safetensors".to_owned(),
                        download_url: "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors".to_owned(),
                        approx_size_mb: 235,
                        allow_text_content_type: false,
                    },
                    GenerativeFillPackFile {
                        relative_path: "ae.safetensors".to_owned(),
                        download_url: "https://huggingface.co/Comfy-Org/Lumina_Image_2.0_Repackaged/resolve/main/split_files/vae/ae.safetensors".to_owned(),
                        approx_size_mb: 320,
                        allow_text_content_type: false,
                    },
                    GenerativeFillPackFile {
                        relative_path: "t5-v1_1-xxl-encoder-Q4_K_M.gguf".to_owned(),
                        download_url: "https://huggingface.co/city96/t5-v1_1-xxl-encoder-gguf/resolve/main/t5-v1_1-xxl-encoder-Q4_K_M.gguf".to_owned(),
                        approx_size_mb: 2762,
                        allow_text_content_type: false,
                    },
                    GenerativeFillPackFile {
                        relative_path: "flux1-fill-dev-Q4_K_S.gguf".to_owned(),
                        download_url: "https://huggingface.co/YarvixPA/FLUX.1-Fill-dev-gguf/resolve/main/flux1-fill-dev-Q4_K_S.gguf".to_owned(),
                        approx_size_mb: 6495,
                        allow_text_content_type: false,
                    },
                ],
            },
        ]
    }

    /// Returns the catalog descriptor for a [`GenerativeFillModelId`].
    pub fn generative_fill_spec(id: GenerativeFillModelId) -> GenerativeFillModelSpec {
        Self::generative_fill_catalog()
            .into_iter()
            .find(|spec| spec.id == id)
            .expect("all GenerativeFillModelId variants are registered in generative_fill_catalog")
    }

    /// Returns the root directory for a generative fill pack inside `models_dir`.
    pub fn generative_fill_dir(&self, id: GenerativeFillModelId) -> PathBuf {
        self.models_dir.join(Self::generative_fill_spec(id).subdir)
    }

    /// Returns the directory where RAWr stores the optional `stable-diffusion.cpp` runtime binary.
    pub fn sdcpp_runtime_dir(&self) -> PathBuf {
        self.models_dir.join("gen_fill").join("sdcpp_bin")
    }

    /// Searches RAWr's managed `sdcpp_bin` directory (and then `PATH`) for `sd-cli` / `sd`.
    pub fn find_sdcpp_executable(&self) -> Option<PathBuf> {
        let exe_names: &[&str] = if cfg!(target_os = "windows") {
            &["sd-cli.exe", "sd.exe"]
        } else {
            &["sd-cli", "sd"]
        };

        let managed = self.sdcpp_runtime_dir();
        if let Some(found) = find_executable_in_dir(&managed, exe_names, 3) {
            return Some(found);
        }

        if let Some(path_var) = std::env::var_os("PATH") {
            for dir in std::env::split_paths(&path_var) {
                for name in exe_names {
                    let cand = dir.join(name);
                    if cand.is_file() {
                        return Some(cand);
                    }
                }
            }
        }
        None
    }

    /// Returns the pinned official `stable-diffusion.cpp` release archive `(filename, url, approx_mb)`
    /// for the current host OS and architecture (Vulkan on Windows/Linux for universal NVIDIA/AMD/Intel
    /// GPU support; Metal on Apple Silicon macOS).
    pub fn sdcpp_runtime_download_for_host() -> Option<(&'static str, &'static str, u32)> {
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            Some((
                "sd-master-a70c685-bin-win-vulkan-x64.zip",
                concat!(
                    "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1346-a70c685/",
                    "sd-master-a70c685-bin-win-vulkan-x64.zip"
                ),
                23,
            ))
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            Some((
                "sd-master-a70c685-bin-Darwin-macOS-26.7.3-arm64.zip",
                concat!(
                    "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1346-a70c685/",
                    "sd-master-a70c685-bin-Darwin-macOS-26.7.3-arm64.zip"
                ),
                48,
            ))
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            Some((
                "sd-master-a70c685-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip",
                concat!(
                    "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1346-a70c685/",
                    "sd-master-a70c685-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip"
                ),
                39,
            ))
        }
        #[cfg(not(any(
            all(target_os = "windows", target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64"),
            all(target_os = "linux", target_arch = "x86_64")
        )))]
        {
            None
        }
    }

    /// Returns `true` when every required weight file (and runtime binary for `SdCppGguf`)
    /// for `id` is installed on disk.
    pub fn is_generative_fill_installed(&self, id: GenerativeFillModelId) -> bool {
        let spec = Self::generative_fill_spec(id);
        let root = self.models_dir.join(&spec.subdir);
        let weights_ok = spec
            .files
            .iter()
            .all(|f| root.join(&f.relative_path).is_file());
        if !weights_ok {
            return false;
        }
        match spec.backend {
            GenerativeFillBackend::Onnx => true,
            GenerativeFillBackend::SdCppGguf => self.find_sdcpp_executable().is_some(),
        }
    }

    /// Returns the total on-disk size in bytes of an installed generative fill pack, if complete.
    pub fn installed_generative_fill_size_bytes(&self, id: GenerativeFillModelId) -> Option<u64> {
        if !self.is_generative_fill_installed(id) {
            return None;
        }
        let spec = Self::generative_fill_spec(id);
        let root = self.models_dir.join(&spec.subdir);
        let mut total = 0u64;
        for f in &spec.files {
            if let Ok(meta) = fs::metadata(root.join(&f.relative_path))
                && meta.is_file()
            {
                total = total.saturating_add(meta.len());
            }
        }
        if spec.backend == GenerativeFillBackend::SdCppGguf {
            total = total.saturating_add(dir_size_bytes(&self.sdcpp_runtime_dir()));
        }
        Some(total)
    }

    /// Resolves the best installed generative fill pack, preferring `preferred`, or falling back
    /// to any other installed pack.
    pub fn resolve_generative_fill(
        &self,
        preferred: GenerativeFillModelId,
    ) -> Option<GenerativeFillModelSpec> {
        if self.is_generative_fill_installed(preferred) {
            return Some(Self::generative_fill_spec(preferred));
        }
        for id in GenerativeFillModelId::ALL {
            if id != preferred && self.is_generative_fill_installed(id) {
                return Some(Self::generative_fill_spec(id));
            }
        }
        None
    }

    /// Streams and downloads all missing files for a generative fill pack (skipping files
    /// already present on disk so interrupted multi-GB downloads resume cleanly).
    pub fn download_generative_fill_model(
        &self,
        id: GenerativeFillModelId,
        cancel: &AtomicBool,
        mut on_progress: impl FnMut(GenerativeFillDownloadProgress),
    ) -> Result<PathBuf, AiError> {
        let spec = Self::generative_fill_spec(id);
        let root = self.models_dir.join(&spec.subdir);
        fs::create_dir_all(&root)?;

        let need_sdcpp_bin = spec.backend == GenerativeFillBackend::SdCppGguf
            && self.find_sdcpp_executable().is_none();
        let file_count = spec.files.len() + usize::from(need_sdcpp_bin);
        let mut step_idx = 0usize;

        if need_sdcpp_bin {
            step_idx += 1;
            let (archive_name, archive_url, _) = Self::sdcpp_runtime_download_for_host()
                .ok_or_else(|| {
                    AiError::InvalidModel(
                        "No prebuilt stable-diffusion.cpp binary is available for this platform; install sd-cli on PATH.".to_owned(),
                    )
                })?;
            let runtime_dir = self.sdcpp_runtime_dir();
            fs::create_dir_all(&runtime_dir)?;
            let archive_path = runtime_dir.join(archive_name);
            let label = format!("stable-diffusion.cpp ({archive_name})");
            self.download_raw_url_to_path(
                &label,
                archive_url,
                &archive_path,
                false,
                cancel,
                |bytes_downloaded, total_bytes| {
                    on_progress(GenerativeFillDownloadProgress {
                        model_id: id,
                        file_index: step_idx,
                        file_count,
                        file_label: label.clone(),
                        bytes_downloaded,
                        total_bytes,
                    });
                },
            )?;
            extract_zip_to_dir(&archive_path, &runtime_dir)?;
            let _ = fs::remove_file(&archive_path);
            if self.find_sdcpp_executable().is_none() {
                return Err(AiError::InvalidModel(
                    "Extracted stable-diffusion.cpp archive did not contain sd-cli/sd executable"
                        .to_owned(),
                ));
            }
        }

        for pack_file in &spec.files {
            step_idx += 1;
            if cancel.load(Ordering::Acquire) {
                return Err(AiError::Cancelled);
            }
            let dest = root.join(&pack_file.relative_path);
            if dest.is_file() && fs::metadata(&dest).is_ok_and(|m| m.len() > 1024) {
                continue;
            }
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent)?;
            }
            let label = pack_file.relative_path.clone();
            self.download_raw_url_to_path(
                &format!("{} ({})", spec.name, label),
                &pack_file.download_url,
                &dest,
                pack_file.allow_text_content_type,
                cancel,
                |bytes_downloaded, total_bytes| {
                    on_progress(GenerativeFillDownloadProgress {
                        model_id: id,
                        file_index: step_idx,
                        file_count,
                        file_label: label.clone(),
                        bytes_downloaded,
                        total_bytes,
                    });
                },
            )?;
        }

        Ok(root)
    }

    /// Deletes a generative fill pack (and its managed `sdcpp_bin` runtime when deleting the
    /// `SdCppGguf` pack) and evicts any cached ONNX sessions inside it.
    pub fn delete_generative_fill_model(&self, id: GenerativeFillModelId) -> Result<(), AiError> {
        let spec = Self::generative_fill_spec(id);
        let root = self.models_dir.join(&spec.subdir);
        for f in &spec.files {
            let p = root.join(&f.relative_path);
            evict_session_if_enabled(&p);
        }
        if root.exists() {
            fs::remove_dir_all(&root)?;
            info!("Deleted {} pack at {}", spec.name, root.display());
        }
        if spec.backend == GenerativeFillBackend::SdCppGguf {
            let bin_dir = self.sdcpp_runtime_dir();
            if bin_dir.exists() {
                let _ = fs::remove_dir_all(&bin_dir);
            }
        }
        Ok(())
    }

    /// Returns the number of distinct [`AiModelKind`] capabilities ready across any tier.
    pub fn ready_capability_count(&self) -> usize {
        AiModelKind::ALL
            .into_iter()
            .filter(|&kind| {
                if kind == AiModelKind::NeuralDenoise {
                    self.resolve_denoise_model(DenoiseModelId::Auto, true)
                        .is_some()
                } else {
                    self.resolve_installed(kind).is_some()
                }
            })
            .count()
    }

    /// Returns whether this build was compiled with the optional `onnx` feature enabled.
    pub fn onnx_feature_enabled() -> bool {
        cfg!(feature = "onnx")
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

    #[allow(clippy::too_many_arguments)]
    fn download_url_to_path(
        &self,
        display_name: &str,
        download_url: &str,
        final_path: &Path,
        kind: AiModelKind,
        tier: ModelTier,
        denoise_model: Option<DenoiseModelId>,
        cancel: &AtomicBool,
        mut on_progress: impl FnMut(DownloadProgress),
    ) -> Result<PathBuf, AiError> {
        if cancel.load(Ordering::Acquire) {
            return Err(AiError::Cancelled);
        }

        fs::create_dir_all(&self.models_dir)?;

        let part_path = unique_part_path_for(final_path);

        info!("Downloading {} from {}", display_name, download_url);

        let agent = ureq::Agent::new_with_config(
            ureq::config::Config::builder()
                .timeout_connect(Some(Duration::from_secs(30)))
                .timeout_recv_response(Some(Duration::from_secs(60)))
                .timeout_per_read(Some(Duration::from_secs(60)))
                .user_agent("rawr-ai/0.1")
                .build(),
        );

        let response = agent
            .get(download_url)
            .call()
            .map_err(|e| AiError::Http(e.to_string()))?;

        if let Some(content_type) = response
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
        {
            validate_download_content_type(content_type, display_name)?;
        }

        let total_bytes = response.body().content_length();
        on_progress(DownloadProgress {
            kind,
            tier,
            denoise_model,
            bytes_downloaded: 0,
            total_bytes,
        });

        let mut reader = response.into_body().into_reader();
        let file = File::create(&part_path)?;
        let mut writer = BufWriter::with_capacity(64 * 1024, file);
        let mut buf = vec![0u8; 64 * 1024];
        let mut header_bytes = Vec::with_capacity(64);
        let mut bytes_downloaded: u64 = 0;
        let mut last_reported: u64 = 0;
        const PROGRESS_STEP_BYTES: u64 = 128 * 1024;

        let stream_result: Result<(), AiError> = (|| {
            loop {
                if cancel.load(Ordering::Acquire) {
                    return Err(AiError::Cancelled);
                }

                let n = reader.read(&mut buf)?;
                if n == 0 {
                    break;
                }

                if header_bytes.len() < 64 {
                    let take = (64 - header_bytes.len()).min(n);
                    header_bytes.extend_from_slice(&buf[..take]);
                }

                writer.write_all(&buf[..n])?;
                bytes_downloaded += n as u64;

                if bytes_downloaded.saturating_sub(last_reported) >= PROGRESS_STEP_BYTES {
                    last_reported = bytes_downloaded;
                    on_progress(DownloadProgress {
                        kind,
                        tier,
                        denoise_model,
                        bytes_downloaded,
                        total_bytes,
                    });
                }
            }

            if cancel.load(Ordering::Acquire) {
                return Err(AiError::Cancelled);
            }

            writer.flush()?;
            Ok(())
        })();

        drop(writer);

        if let Err(err) = stream_result {
            let _ = fs::remove_file(&part_path);
            return Err(err);
        }

        if let Some(expected) = total_bytes
            && bytes_downloaded != expected
        {
            let _ = fs::remove_file(&part_path);
            return Err(AiError::InvalidModel(format!(
                "Incomplete download for {}: received {} of {} bytes",
                display_name, bytes_downloaded, expected
            )));
        }

        if bytes_downloaded <= 1024 {
            let _ = fs::remove_file(&part_path);
            return Err(AiError::InvalidModel(format!(
                "Downloaded weights for {} are unexpectedly small ({bytes_downloaded} bytes)",
                display_name
            )));
        }

        if is_onnx_file_path(final_path)
            && let Err(err) = validate_onnx_protobuf_header(&header_bytes, display_name)
        {
            let _ = fs::remove_file(&part_path);
            return Err(err);
        }

        if bytes_downloaded != last_reported {
            on_progress(DownloadProgress {
                kind,
                tier,
                denoise_model,
                bytes_downloaded,
                total_bytes,
            });
        }

        evict_session_if_enabled(final_path);
        replace_file_atomically(&part_path, final_path)?;

        info!(
            "Installed {} ({} bytes) at {}",
            display_name,
            bytes_downloaded,
            final_path.display()
        );

        Ok(final_path.to_path_buf())
    }

    /// Streams a single URL to `final_path` with optional text content-type allowance (for
    /// tokenizer `.json`/`.txt` assets) and ONNX header validation on `.onnx` files.
    #[allow(clippy::too_many_arguments)]
    fn download_raw_url_to_path(
        &self,
        display_name: &str,
        download_url: &str,
        final_path: &Path,
        allow_text_content_type: bool,
        cancel: &AtomicBool,
        mut on_progress: impl FnMut(u64, Option<u64>),
    ) -> Result<PathBuf, AiError> {
        if cancel.load(Ordering::Acquire) {
            return Err(AiError::Cancelled);
        }
        if let Some(parent) = final_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let part_path = unique_part_path_for(final_path);
        info!("Downloading {} from {}", display_name, download_url);

        let agent = ureq::Agent::new_with_config(
            ureq::config::Config::builder()
                .timeout_connect(Some(Duration::from_secs(30)))
                .timeout_recv_response(Some(Duration::from_secs(60)))
                .timeout_per_read(Some(Duration::from_secs(60)))
                .user_agent("rawr-ai/0.1")
                .build(),
        );

        let response = agent
            .get(download_url)
            .call()
            .map_err(|e| AiError::Http(e.to_string()))?;

        if let Some(content_type) = response
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
        {
            if allow_text_content_type {
                let media_type = content_type
                    .split(';')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_ascii_lowercase();
                if media_type.starts_with("text/html") {
                    return Err(AiError::InvalidModel(format!(
                        "Rejected HTML HTTP Content-Type '{content_type}' while downloading {display_name}"
                    )));
                }
            } else {
                validate_download_content_type(content_type, display_name)?;
            }
        }

        let total_bytes = response.body().content_length();
        on_progress(0, total_bytes);

        let mut reader = response.into_body().into_reader();
        let file = File::create(&part_path)?;
        let mut writer = BufWriter::with_capacity(64 * 1024, file);
        let mut buf = vec![0u8; 64 * 1024];
        let mut header_bytes = Vec::with_capacity(64);
        let mut bytes_downloaded: u64 = 0;
        let mut last_reported: u64 = 0;
        const PROGRESS_STEP_BYTES: u64 = 256 * 1024;

        let stream_result: Result<(), AiError> = (|| {
            loop {
                if cancel.load(Ordering::Acquire) {
                    return Err(AiError::Cancelled);
                }
                let n = reader.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                if header_bytes.len() < 64 {
                    let take = (64 - header_bytes.len()).min(n);
                    header_bytes.extend_from_slice(&buf[..take]);
                }
                writer.write_all(&buf[..n])?;
                bytes_downloaded += n as u64;
                if bytes_downloaded.saturating_sub(last_reported) >= PROGRESS_STEP_BYTES {
                    last_reported = bytes_downloaded;
                    on_progress(bytes_downloaded, total_bytes);
                }
            }
            if cancel.load(Ordering::Acquire) {
                return Err(AiError::Cancelled);
            }
            writer.flush()?;
            Ok(())
        })();

        drop(writer);
        if let Err(err) = stream_result {
            let _ = fs::remove_file(&part_path);
            return Err(err);
        }

        if let Some(expected) = total_bytes
            && bytes_downloaded != expected
        {
            let _ = fs::remove_file(&part_path);
            return Err(AiError::InvalidModel(format!(
                "Incomplete download for {display_name}: received {bytes_downloaded} of {expected} bytes"
            )));
        }
        if bytes_downloaded <= 1024 {
            let _ = fs::remove_file(&part_path);
            return Err(AiError::InvalidModel(format!(
                "Downloaded file for {display_name} is unexpectedly small ({bytes_downloaded} bytes)"
            )));
        }
        if is_onnx_file_path(final_path)
            && let Err(err) = validate_onnx_protobuf_header(&header_bytes, display_name)
        {
            let _ = fs::remove_file(&part_path);
            return Err(err);
        }
        if bytes_downloaded != last_reported {
            on_progress(bytes_downloaded, total_bytes);
        }

        evict_session_if_enabled(final_path);
        replace_file_atomically(&part_path, final_path)?;
        info!(
            "Installed {} ({} bytes) at {}",
            display_name,
            bytes_downloaded,
            final_path.display()
        );
        Ok(final_path.to_path_buf())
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

    fn import_file_to_path(
        &self,
        label: &str,
        source_path: &Path,
        dest_path: &Path,
    ) -> Result<PathBuf, AiError> {
        let meta = fs::metadata(source_path).map_err(|_| {
            AiError::InvalidModel(format!(
                "Model file does not exist: {}",
                source_path.display()
            ))
        })?;

        if !meta.is_file() {
            return Err(AiError::InvalidModel(format!(
                "Model path is not a regular file: {}",
                source_path.display()
            )));
        }

        if meta.len() == 0 {
            return Err(AiError::InvalidModel(format!(
                "Model file is empty: {}",
                source_path.display()
            )));
        }

        fs::create_dir_all(&self.models_dir)?;

        // Avoid truncating the file when importing a file already sitting at `dest_path`.
        let same_file = match (fs::canonicalize(source_path), fs::canonicalize(dest_path)) {
            (Ok(a), Ok(b)) => a == b,
            _ => source_path == dest_path,
        };

        evict_session_if_enabled(dest_path);

        if !same_file {
            let part_path = unique_part_path_for(dest_path);
            if let Err(err) = fs::copy(source_path, &part_path) {
                let _ = fs::remove_file(&part_path);
                return Err(AiError::Io(err));
            }
            if let Err(err) = replace_file_atomically(&part_path, dest_path) {
                let _ = fs::remove_file(&part_path);
                return Err(err);
            }
        }

        info!(
            "Imported local {} model ({} bytes) to {}",
            label,
            meta.len(),
            dest_path.display()
        );

        Ok(dest_path.to_path_buf())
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

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

fn part_path_for(final_path: &Path) -> PathBuf {
    let mut os = final_path.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

fn unique_part_path_for(final_path: &Path) -> PathBuf {
    let pid = std::process::id();
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut os = final_path.as_os_str().to_os_string();
    os.push(format!(".{pid}.{seq}.part"));
    PathBuf::from(os)
}

fn unique_backup_path_for(final_path: &Path) -> PathBuf {
    let pid = std::process::id();
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut os = final_path.as_os_str().to_os_string();
    os.push(format!(".{pid}.{seq}.bak"));
    PathBuf::from(os)
}

fn is_onnx_file_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("onnx"))
}

fn validate_download_content_type(content_type: &str, display_name: &str) -> Result<(), AiError> {
    let media_type = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if media_type.starts_with("text/html") || media_type.starts_with("text/plain") {
        return Err(AiError::InvalidModel(format!(
            "Rejected non-binary HTTP Content-Type '{content_type}' while downloading {display_name}"
        )));
    }
    Ok(())
}

/// Validates that the leading bytes of a downloaded `.onnx` file decode as a valid
/// ONNX `ModelProto` protobuf field tag + varint value/length rather than an HTML/JSON error page.
fn validate_onnx_protobuf_header(head: &[u8], display_name: &str) -> Result<(), AiError> {
    if head.len() < 4 {
        return Err(AiError::InvalidModel(format!(
            "Downloaded ONNX file for {display_name} is truncated ({} bytes)",
            head.len()
        )));
    }

    // Reject obvious HTML / XML / JSON / ASCII text responses upfront.
    let first = head[0];
    if matches!(
        first,
        b'<' | b'{' | b'[' | b'"' | b' ' | b'\t' | b'\r' | b'\n'
    ) {
        return Err(AiError::InvalidModel(format!(
            "Downloaded ONNX file for {display_name} does not start with binary protobuf data"
        )));
    }

    let (tag, consumed) = decode_protobuf_varint(head).ok_or_else(|| {
        AiError::InvalidModel(format!(
            "Downloaded ONNX file for {display_name} has an invalid leading protobuf varint tag"
        ))
    })?;
    let field_number = tag >> 3;
    let wire_type = tag & 0x7;

    // Valid top-level ONNX ModelProto fields and their protobuf wire types:
    // 1=ir_version(0), 2=producer_name(2), 3=producer_version(2), 4=domain(2),
    // 5=model_version(0), 6=doc_string(2), 7=graph(2), 8=opset_import(2),
    // 14=metadata_props(2), 20=training_info(2), 25=functions(2), 26=configuration(2).
    let valid_model_proto_field = matches!(
        (field_number, wire_type),
        (1, 0)
            | (2, 2)
            | (3, 2)
            | (4, 2)
            | (5, 0)
            | (6, 2)
            | (7, 2)
            | (8, 2)
            | (14, 2)
            | (20, 2)
            | (25, 2)
            | (26, 2)
    );
    if !valid_model_proto_field {
        return Err(AiError::InvalidModel(format!(
            "Downloaded ONNX file for {display_name} has invalid ModelProto header tag (field={field_number}, wire={wire_type})"
        )));
    }

    // Also verify the immediately following varint (ir_version/model_version value or field length).
    let (next_val, _) = decode_protobuf_varint(&head[consumed..]).ok_or_else(|| {
        AiError::InvalidModel(format!(
            "Downloaded ONNX file for {display_name} has a truncated leading protobuf field"
        ))
    })?;
    if field_number == 1 && (next_val == 0 || next_val > 100) {
        return Err(AiError::InvalidModel(format!(
            "Downloaded ONNX file for {display_name} reports implausible ONNX ir_version={next_val}"
        )));
    }

    Ok(())
}

fn decode_protobuf_varint(bytes: &[u8]) -> Option<(u64, usize)> {
    let mut value = 0u64;
    let mut shift = 0u32;
    for (idx, &b) in bytes.iter().take(10).enumerate() {
        value |= u64::from(b & 0x7f) << shift;
        if (b & 0x80) == 0 {
            return Some((value, idx + 1));
        }
        shift += 7;
        if shift >= 64 {
            return None;
        }
    }
    None
}

fn replace_file_atomically(part_path: &Path, final_path: &Path) -> Result<(), AiError> {
    if let Err(rename_err) = fs::rename(part_path, final_path) {
        if final_path.exists() {
            let backup_path = unique_backup_path_for(final_path);
            if let Err(bak_err) = fs::rename(final_path, &backup_path) {
                let _ = fs::remove_file(part_path);
                return Err(AiError::Io(bak_err));
            }
            match fs::rename(part_path, final_path) {
                Ok(()) => {
                    let _ = fs::remove_file(&backup_path);
                }
                Err(err) => {
                    let _ = fs::rename(&backup_path, final_path);
                    let _ = fs::remove_file(part_path);
                    return Err(AiError::Io(err));
                }
            }
        } else {
            let _ = fs::remove_file(part_path);
            return Err(AiError::Io(rename_err));
        }
    }
    Ok(())
}

fn evict_session_if_enabled(path: &Path) {
    #[cfg(feature = "onnx")]
    {
        crate::onnx_engine::evict_cached_session(path);
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = path;
    }
}

fn find_executable_in_dir(dir: &Path, names: &[&str], max_depth: usize) -> Option<PathBuf> {
    if !dir.is_dir() {
        return None;
    }
    for name in names {
        let p = dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    if max_depth == 0 {
        return None;
    }
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir()
            && let Some(found) = find_executable_in_dir(&p, names, max_depth - 1)
        {
            return Some(found);
        }
    }
    None
}

fn dir_size_bytes(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            total = total.saturating_add(dir_size_bytes(&p));
        } else if let Ok(meta) = entry.metadata() {
            total = total.saturating_add(meta.len());
        }
    }
    total
}

/// Minimal pure-Rust ZIP archive extractor (supports Stored method 0 and Deflate method 8 via
/// `flate2`) with path-traversal protection for unpacking `stable-diffusion.cpp` release archives.
fn extract_zip_to_dir(archive_path: &Path, dest_dir: &Path) -> Result<(), AiError> {
    let data = fs::read(archive_path)?;
    if data.len() < 22 {
        return Err(AiError::InvalidModel("ZIP archive is truncated".to_owned()));
    }

    // Locate End of Central Directory (EOCD) record signature 0x06054b50 from the tail.
    let search_start = data.len().saturating_sub(65_557);
    let mut eocd_pos = None;
    for i in (search_start..=data.len() - 22).rev() {
        if &data[i..i + 4] == b"PK\x05\x06" {
            eocd_pos = Some(i);
            break;
        }
    }
    let eocd = eocd_pos.ok_or_else(|| {
        AiError::InvalidModel("Missing ZIP End-of-Central-Directory record".to_owned())
    })?;

    let cd_entries = u16::from_le_bytes([data[eocd + 10], data[eocd + 11]]) as usize;
    let cd_offset =
        u32::from_le_bytes([data[eocd + 16], data[eocd + 17], data[eocd + 18], data[eocd + 19]])
            as usize;

    let mut cursor = cd_offset;
    for _ in 0..cd_entries {
        if cursor + 46 > data.len() || &data[cursor..cursor + 4] != b"PK\x01\x02" {
            return Err(AiError::InvalidModel(
                "Malformed ZIP central directory entry".to_owned(),
            ));
        }
        let method = u16::from_le_bytes([data[cursor + 10], data[cursor + 11]]);
        let comp_size = u32::from_le_bytes([
            data[cursor + 20],
            data[cursor + 21],
            data[cursor + 22],
            data[cursor + 23],
        ]) as usize;
        let name_len = u16::from_le_bytes([data[cursor + 28], data[cursor + 29]]) as usize;
        let extra_len = u16::from_le_bytes([data[cursor + 30], data[cursor + 31]]) as usize;
        let comment_len = u16::from_le_bytes([data[cursor + 32], data[cursor + 33]]) as usize;
        let local_header_off = u32::from_le_bytes([
            data[cursor + 42],
            data[cursor + 43],
            data[cursor + 44],
            data[cursor + 45],
        ]) as usize;

        if cursor + 46 + name_len > data.len() {
            return Err(AiError::InvalidModel("Truncated ZIP entry name".to_owned()));
        }
        let entry_name = String::from_utf8_lossy(&data[cursor + 46..cursor + 46 + name_len])
            .replace('\\', "/");
        cursor += 46 + name_len + extra_len + comment_len;

        // Sanitize path against Zip Slip traversal.
        let mut rel = PathBuf::new();
        for comp in Path::new(&entry_name).components() {
            if let std::path::Component::Normal(part) = comp {
                rel.push(part);
            }
        }
        if rel.as_os_str().is_empty() || entry_name.ends_with('/') {
            continue;
        }

        if local_header_off + 30 > data.len()
            || &data[local_header_off..local_header_off + 4] != b"PK\x03\x04"
        {
            return Err(AiError::InvalidModel(
                "Malformed ZIP local file header".to_owned(),
            ));
        }
        let l_name_len =
            u16::from_le_bytes([data[local_header_off + 26], data[local_header_off + 27]]) as usize;
        let l_extra_len =
            u16::from_le_bytes([data[local_header_off + 28], data[local_header_off + 29]]) as usize;
        let data_start = local_header_off + 30 + l_name_len + l_extra_len;
        let data_end = data_start.saturating_add(comp_size);
        if data_end > data.len() {
            return Err(AiError::InvalidModel(
                "Truncated ZIP entry payload".to_owned(),
            ));
        }

        let out_path = dest_dir.join(&rel);
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }

        match method {
            0 => {
                fs::write(&out_path, &data[data_start..data_end])?;
            }
            8 => {
                let mut decoder = flate2::read::DeflateDecoder::new(&data[data_start..data_end]);
                let mut out_file = BufWriter::new(File::create(&out_path)?);
                std::io::copy(&mut decoder, &mut out_file)?;
                out_file.flush()?;
            }
            other => {
                return Err(AiError::InvalidModel(format!(
                    "Unsupported ZIP compression method {other} for {entry_name}"
                )));
            }
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let fname = out_path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if matches!(fname, "sd-cli" | "sd") {
                let _ = fs::set_permissions(&out_path, fs::Permissions::from_mode(0o755));
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn onnx_header_and_content_type_reject_html_and_json() {
        assert!(validate_download_content_type("text/html; charset=utf-8", "test").is_err());
        assert!(validate_download_content_type("text/plain", "test").is_err());
        assert!(validate_download_content_type("application/octet-stream", "test").is_ok());

        assert!(validate_onnx_protobuf_header(b"<!DOCTYPE html><html>", "test").is_err());
        assert!(validate_onnx_protobuf_header(b"{\"error\":\"rate limited\"}", "test").is_err());
        assert!(validate_onnx_protobuf_header(b"429 Too Many Requests", "test").is_err());
        // Valid ONNX ModelProto starting with ir_version = 8 (0x08 0x08) + producer_name
        assert!(
            validate_onnx_protobuf_header(
                &[0x08, 0x08, 0x12, 0x04, b'o', b'n', b'n', b'x'],
                "test"
            )
            .is_ok()
        );
    }

    #[test]
    fn generative_fill_catalog_install_resolve_and_delete() {
        let catalog = ModelManager::generative_fill_catalog();
        assert_eq!(catalog.len(), 2);
        assert_eq!(catalog[0].id, GenerativeFillModelId::OnnxRealisticVisionV51);
        assert_eq!(catalog[0].backend, GenerativeFillBackend::Onnx);
        assert_eq!(catalog[1].id, GenerativeFillModelId::SdCppFlux1FillQ4);
        assert_eq!(catalog[1].backend, GenerativeFillBackend::SdCppGguf);
        assert_eq!(
            GenerativeFillModelId::default(),
            GenerativeFillModelId::OnnxRealisticVisionV51
        );

        for spec in &catalog {
            assert!(!spec.license.is_empty());
            assert!(spec.approx_size_mb >= 1000);
            assert!(!spec.files.is_empty());
            for f in &spec.files {
                assert!(f.download_url.starts_with("https://huggingface.co/"));
            }
        }

        let unique = format!(
            "rawr_genfill_models_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let root = std::env::temp_dir().join(unique);
        let mgr = ModelManager::new(root.clone());

        assert!(!mgr.is_generative_fill_installed(GenerativeFillModelId::OnnxRealisticVisionV51));
        assert!(!mgr.is_generative_fill_installed(GenerativeFillModelId::SdCppFlux1FillQ4));
        assert_eq!(
            mgr.resolve_generative_fill(GenerativeFillModelId::OnnxRealisticVisionV51),
            None
        );

        // Populate all ONNX pack files and verify installation + resolution + deletion.
        let onnx_spec = ModelManager::generative_fill_spec(GenerativeFillModelId::OnnxRealisticVisionV51);
        let onnx_dir = mgr.generative_fill_dir(GenerativeFillModelId::OnnxRealisticVisionV51);
        for f in &onnx_spec.files {
            let p = onnx_dir.join(&f.relative_path);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, b"synthetic-onnx-pack-file").unwrap();
        }
        assert!(mgr.is_generative_fill_installed(GenerativeFillModelId::OnnxRealisticVisionV51));
        assert!(
            mgr.installed_generative_fill_size_bytes(GenerativeFillModelId::OnnxRealisticVisionV51)
                .is_some_and(|b| b > 0)
        );
        // Requesting optional HQ falls back to installed ONNX default if HQ is not installed.
        let resolved = mgr
            .resolve_generative_fill(GenerativeFillModelId::SdCppFlux1FillQ4)
            .expect("should fall back to installed ONNX pack");
        assert_eq!(resolved.id, GenerativeFillModelId::OnnxRealisticVisionV51);

        // Pre-cancelled download returns Cancelled cleanly without hitting network.
        let cancel = AtomicBool::new(true);
        assert!(matches!(
            mgr.download_generative_fill_model(
                GenerativeFillModelId::SdCppFlux1FillQ4,
                &cancel,
                |_| {}
            ),
            Err(AiError::Cancelled)
        ));

        mgr.delete_generative_fill_model(GenerativeFillModelId::OnnxRealisticVisionV51)
            .unwrap();
        assert!(!mgr.is_generative_fill_installed(GenerativeFillModelId::OnnxRealisticVisionV51));
        let _ = fs::remove_dir_all(&root);
    }
}
