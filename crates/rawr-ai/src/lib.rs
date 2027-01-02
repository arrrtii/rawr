//! Local offline AI semantic masking, neural object removal, object/people selection,
//! 2x super resolution, smart quality/duplicate/face culling, edge-preserving Non-Local Means
//! denoising, hardware-accelerated ONNX Runtime inference, and opt-in ONNX model management for `rawr`.

pub mod burst;
pub mod cache;
pub mod clip_bpe;
pub mod culling;
pub mod denoise;
pub mod distractions;
pub mod gen_fill;
pub mod host_spec;
pub mod inpaint;
pub mod masks;
pub mod matting;
pub mod models;
pub mod object_people;
#[cfg(feature = "onnx")]
pub mod onnx_engine;
pub mod safety;
pub mod upscale;

pub use cache::{
    cache_filename_for_media, cache_filename_for_media_generation, delete_cached_ai_file,
    delete_owned_ai_cache_file, load_enhanced_image_cache, resolve_ai_cache_path,
    resolve_owned_ai_cache_path, save_enhanced_image_cache, validate_ai_cache_filename,
    validate_ai_cache_ownership,
};
pub use culling::{
    DetectedFace, PhotoQualityScore, cluster_faces, compute_dhash64, detect_faces,
    detect_faces_with_models, evaluate_photo_quality, group_visual_duplicates, hamming_distance,
};
pub use denoise::{
    denoise_decoded_image, denoise_decoded_image_with_models,
    denoise_decoded_image_with_models_progress, denoise_decoded_image_with_selection,
    is_bayer_decoded,
};
pub use distractions::{
    BackgroundPeopleMask, detect_background_people_mask, remove_background_people,
    remove_window_reflections,
};
pub use gen_fill::{
    GenerativeFillCandidate, GenerativeFillProgress, GenerativeFillRequest, GenerativeFillResult,
    generative_fill,
};
pub use host_spec::{GenerativeFillAutoProfile, HostHardwareSpec};
pub use inpaint::{
    InpaintResult, ObjectRemoveMode, inpaint_object_removal, inpaint_object_removal_with_options,
};
pub use masks::{
    AiMaskTarget, GeneratedMask, generate_semantic_mask, generate_semantic_mask_with_models,
};
pub use models::{
    AiError, AiExecutionProvider, AiModelKind, DenoiseModelId, DenoiseModelSpec,
    DenoisePipelineKind, DownloadProgress, FaceModelId, FaceModelSpec, GenerativeFillBackend,
    GenerativeFillDownloadProgress, GenerativeFillModelId, GenerativeFillModelSpec,
    GenerativeFillPackFile, InputNormalization, ModelManager, ModelSpec, ModelTier,
};
pub use object_people::{
    DetectedPerson, ObjectPromptInput, PeopleMaskPart, detect_face_blemish_spots,
    detect_portrait_people, generate_object_box_mask, generate_object_prompt_mask,
    generate_people_part_mask, generate_people_parts_batch, generate_people_parts_batch_for_person,
    generate_under_eyes_mask, mask_coverage_fraction, recompute_ai_mask_from_source,
    recompute_ai_masks_from_sources, recompute_stale_ai_masks_for_recipe, union_generated_masks,
};
pub use rawr_core::ObjectPromptPoint;
pub use safety::{
    ImageSafetyScores, SAFETY_CHECKER_APPROX_MB, SAFETY_CHECKER_REL_PATH, SAFETY_CHECKER_URL,
    check_rgb_image_safety, harden_negative_prompt, validate_prompt,
};
pub use upscale::super_resolution_2x;

#[cfg(feature = "onnx")]
pub use onnx_engine::{
    clear_all_cached_sessions, evict_cached_session, evict_idle_sessions, loaded_session_stats,
};

/// No-op stub when the `onnx` feature is disabled.
#[cfg(not(feature = "onnx"))]
pub fn evict_cached_session(_path: &std::path::Path) {}

/// No-op stub when the `onnx` feature is disabled.
#[cfg(not(feature = "onnx"))]
pub fn evict_idle_sessions(_max_idle: std::time::Duration) -> usize {
    0
}

/// No-op stub when the `onnx` feature is disabled.
#[cfg(not(feature = "onnx"))]
pub fn clear_all_cached_sessions() -> usize {
    0
}

/// No-op stub when the `onnx` feature is disabled.
#[cfg(not(feature = "onnx"))]
pub fn loaded_session_stats() -> (usize, u64) {
    (0, 0)
}

#[cfg(test)]
mod unit_tests;
