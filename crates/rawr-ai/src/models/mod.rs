//! Opt-in local AI model registry, streaming downloader, and execution-provider discovery.
//!
//! Models are strictly opt-in and stored locally inside a user-configured directory.
//! When no `.onnx` weights are installed (or when built without the optional `onnx`
//! feature), `rawr-ai` transparently falls back to its built-in pure-Rust offline
//! semantic masking and Non-Local Means denoising engines.

mod catalog;
mod denoise_catalog;
mod download;
mod face_catalog;
mod gen_fill_catalog;
#[cfg(test)]
mod tests;
mod types;
mod zip_extract;

pub use gen_fill_catalog::{
    FLUX_OBJECT_REMOVAL_LORA_NAME, FLUX_OBJECT_REMOVAL_LORA_REL_PATH, FLUX_OBJECT_REMOVAL_LORA_URL,
};
pub use types::{
    AiError, AiExecutionProvider, AiModelKind, DenoiseModelId, DenoiseModelSpec,
    DenoisePipelineKind, DownloadProgress, FaceModelId, FaceModelSpec, GenerativeFillBackend,
    GenerativeFillDownloadProgress, GenerativeFillModelId, GenerativeFillModelSpec,
    GenerativeFillPackFile, InputNormalization, ModelSpec, ModelTier,
};

use std::path::PathBuf;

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
}
