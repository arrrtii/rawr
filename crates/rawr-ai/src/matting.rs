//! Trimap-guided subject refinement. Model input never includes the mask overlay.
//! Work in overlapping tiles and preserve known regions exactly.
use crate::{AiError, ModelManager};
use rawr_core::{SubMask, SubjectMatte};
use std::sync::atomic::{AtomicBool, Ordering};

pub fn refine_subject(
    rgba: &[u16],
    size: (u32, u32),
    sub: &SubMask,
    models: &ModelManager,
    cancel: &AtomicBool,
    progress: impl FnMut(usize, usize),
) -> Result<SubjectMatte, AiError> {
    refine_subject_with_strands(rgba, size, sub, None, models, cancel, progress)
}

/// Optional image-space strand coverage rescues fine lines that would
/// otherwise be locked out of inference as definite background.
pub fn refine_subject_with_strands(
    rgba: &[u16],
    size: (u32, u32),
    sub: &SubMask,
    strands: Option<&[u8]>,
    models: &ModelManager,
    cancel: &AtomicBool,
    progress: impl FnMut(usize, usize),
) -> Result<SubjectMatte, AiError> {
    if cancel.load(Ordering::Acquire) {
        return Err(AiError::Cancelled);
    }
    #[cfg(feature = "onnx")]
    {
        crate::onnx_engine::matting::run(rgba, size, sub, strands, models, cancel, progress)
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = (rgba, size, sub, strands, models, progress);
        Err(AiError::Inference("ViTMatte requires ONNX support".into()))
    }
}
