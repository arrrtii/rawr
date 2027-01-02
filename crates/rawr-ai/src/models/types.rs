//! Public enums, error types, and catalog specification structs for local AI models.

use serde::{Deserialize, Serialize};
use thiserror::Error;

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
    #[error("{0}")]
    ContentBlocked(String),
}

/// Supported local AI model families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AiModelKind {
    SubjectSegmentation,
    SubjectMatting,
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
    pub const ALL: [Self; 10] = [
        Self::SubjectSegmentation,
        Self::SubjectMatting,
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
            Self::SubjectMatting => "AI Matting",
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
    SignedUnit,
    /// `(x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]` (ImageNet standard).
    ImageNet,
    /// `[0.0, 1.0]` unit sRGB range (e.g. SCUNet-PSNR, NAFNet-SIDD).
    UnitRange,
}

impl InputNormalization {
    /// Returns per-channel `(mean, std)` normalization parameters.
    pub fn mean_std(self) -> ([f32; 3], [f32; 3]) {
        match self {
            Self::SignedUnit => ([0.5; 3], [0.5; 3]),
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
    /// Scene-linear Rec.2020 RGB `[1, 3, 512, 512]` with per-tile gain matching (Okeinla Linear —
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
    /// RawForge TreeNet Heavy (~21 MB FP16, MIT) — Linear Rec.2020 + ISO-conditioned (Recommended).
    RawForgeTreeNetHeavy,
    /// RawForge TreeNet Standard (~10 MB FP16, MIT) — Fast Linear Rec.2020 + ISO-conditioned.
    RawForgeTreeNet,
    /// RawForge TreeNet Light (~1.5 MB FP16, MIT) — Instant Linear Rec.2020 + ISO-conditioned.
    RawForgeTreeNetLight,
    /// RawNIND Bayer UtNet2 (~31 MB FP32, GPL-3.0) — True pre-demosaic Bayer joint demosaic+denoise.
    RawNindBayer,
    /// Okeinla 1.2 Bayer (~112 MB FP32, GPL-3.0) — NAFNet pre-demosaic Bayer joint demosaic+denoise.
    OkeinlaBayerV12,
    /// Okeinla 1.2 Linear (~112 MB FP32, GPL-3.0) — NAFNet Linear Rec.2020 (X-Trans + Bayer).
    OkeinlaLinearV12,
    /// SCUNet-GAN (~87 MB FP32, Apache-2.0) — Perceptual GAN sRGB denoiser with crisp texture.
    ScunetGan,
    /// NAFNet-SIDD-width64 (~446 MB FP32, MIT) — Heavy sRGB denoiser.
    NafnetSiddW64,
    /// SCUNet-PSNR (~87 MB FP32, Apache-2.0) — Smooth sRGB PSNR denoiser.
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
            Self::RawForgeTreeNetHeavy => "RAW FP16 · Best",
            Self::RawForgeTreeNet => "RAW FP16 · Fast",
            Self::RawForgeTreeNetLight => "RAW FP16 · Instant",
            Self::RawNindBayer => "Bayer Joint · Fast",
            Self::OkeinlaBayerV12 => "Bayer Joint · HQ",
            Self::OkeinlaLinearV12 => "Linear RAW · X-Trans",
            Self::ScunetGan => "sRGB · Crisp",
            Self::NafnetSiddW64 => "sRGB · Heavy",
            Self::ScunetPsnr => "sRGB · Smooth",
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
            Self::OnnxRealisticVisionV51 => "Realistic Vision V5.1 Inpaint (ONNX · Default)",
            Self::SdCppFlux1FillQ4 => "FLUX.1 Fill Q4 GGUF (Optional HQ)",
        }
    }

    /// Short capability badge for menus and status readouts.
    pub fn badge(self) -> &'static str {
        match self {
            Self::OnnxRealisticVisionV51 => "ONNX · ~2.2 GB",
            Self::SdCppFlux1FillQ4 => "GGUF HQ · ~10.0 GB",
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
