//! Hardware-accelerated local ONNX Runtime inference engine (`ort` 2.0).
//!
//! Provides a process-wide cached session pool with automatic execution provider
//! selection (`CUDA` -> `TensorRT-RTX` -> `DirectML` on Windows x64; `WebGPU` (Metal via Dawn)
//! on macOS arm64; `CoreML` on Intel macOS; `CUDA` -> `TensorRT-RTX` or `WebGPU` on Linux x64;
//! multi-threaded `CPU` fallback), dynamic `FP16`/`FP32` tensor dispatch, and full pre/post-processing pipelines for:
//! - Subject / Background segmentation (`BiRefNet Lite FP16` / `RMBG-1.4 INT8`)
//! - Sky segmentation (`SegFormer-B2` / `SegFormer-B0 ADE20K` or single-channel binary sky models)
//! - Monocular depth estimation (`Depth Anything V2 Base FP16` / `Small INT8`)
//! - Tiled neural photo denoising (`NAFNet-SIDD-width64` / `SCUNet-PSNR`)

mod denoise;
mod denoise_raw;
mod faces;
mod inpaint;
pub(crate) mod matting;
mod people;
mod preprocess;
mod providers;
mod sam;
mod segmentation;
mod session_pool;
mod tensors;
#[cfg(test)]
mod tests;
mod upscale;
#[cfg(any(
    test,
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "linux", target_arch = "x86_64")
))]
mod webgpu_sanitize;

pub use denoise::{
    infer_denoise_spec_with_progress, infer_neural_denoise, infer_neural_denoise_with_progress,
};
pub use segmentation::infer_semantic_mask;
pub(crate) use segmentation::scene_contains_person;
pub use session_pool::{
    clear_all_cached_sessions, evict_cached_session, evict_idle_sessions, loaded_session_stats,
};

pub(crate) use faces::{infer_sface_embedding, infer_yunet_boxes, infer_yunet_faces};
pub(crate) use inpaint::infer_inpaint_roi;
pub(crate) use people::infer_people_parts_batch_prob_maps;
pub(crate) use providers::build_session_from_file;
#[cfg(test)]
pub(crate) use providers::build_session_from_memory;
pub(crate) use sam::{infer_object_prompt_mask, infer_subject_on_box_crop};
pub(crate) use session_pool::{CachedSession, get_or_load_session, get_ort_env};
#[cfg(test)]
pub(crate) use tensors::session_expects_fp16_input;
pub(crate) use tensors::{
    create_input_tensor_for_session, create_typed_tensor, extract_tensor_as_f32,
    normalize_probability_map,
};
pub(crate) use upscale::infer_super_resolution_2x;
#[cfg(any(
    test,
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "linux", target_arch = "x86_64")
))]
pub(crate) use webgpu_sanitize::{collect_webgpu_force_cpu_nodes, sanitize_onnx_for_webgpu};

#[cfg(test)]
pub(crate) use denoise_raw::recover_rawnind_gain;
#[cfg(test)]
pub(crate) use sam::{compute_sam_image_fingerprint, encode_sam_prompt_tensors};
#[cfg(test)]
pub(crate) use session_pool::{
    LruCacheCandidate, MAX_CACHED_SESSION_BYTES, MAX_CACHED_SESSIONS,
    select_lru_eviction_candidates,
};
