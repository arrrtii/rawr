//! Multi-shot focus stacking in unbounded Linear Rec.2020:
//! - Optional Ward (2003) MTB pyramid translation alignment + coarse-to-fine NCC focus-breathing
//!   radial scale compensation with single-pass clamp-to-edge bilinear warping
//! - Log-luminance 3×3 Laplacian + Sobel focus sharpness maps with `O(N)` separable box smoothing
//! - Power-weighted normalized focus masks with flat-region uniform fallback
//! - Burt-Adelson multi-scale Laplacian pyramid fusion for halo-free depth transitions

mod align;
mod fusion;
mod pyramid;
mod sharpness;
#[cfg(test)]
mod tests;

use crate::MergeError;
use crate::linear::LinearFrame;
use align::{
    BREATHING_APPLY_THRESHOLD, estimate_alignment, shift_frame_clamped,
    warp_frame_scale_shift_bilinear,
};
use fusion::{fuse_direct, fuse_laplacian_pyramid};
use rawr_decode::DecodedImage;
use serde::{Deserialize, Serialize};
use sharpness::{compute_focus_sharpness_map, normalize_weights_in_place};
use std::borrow::Cow;
use tracing::info;

fn default_true() -> bool {
    true
}

/// Configuration for [`merge_focus_stack`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FocusStackOptions {
    /// Align frames via Ward MTB pyramid translation before focus fusion (compensates for
    /// slight handheld drift / tripod micro-shift between focus steps).
    pub align_frames: bool,
    /// Compensate for lens focus breathing (radial magnification shift between focus planes)
    /// via coarse-to-fine NCC isotropic scale estimation around the image center (default `true`).
    /// Only active when [`Self::align_frames`] is `true`.
    #[serde(default = "default_true")]
    pub compensate_breathing: bool,
    /// Spatial smoothing radius (in pixels) applied to focus sharpness maps to prevent
    /// single-pixel noise speckles and halo seams.
    pub smooth_radius: usize,
    /// Sharpness selectivity exponent (`1.0..=6.0`, default `3.0`). Higher values pick the
    /// sharpest plane more aggressively; lower values blend softly across depth transitions.
    pub sharpness_power: f32,
    /// Enable multi-scale Laplacian pyramid fusion (default `true`) for halo-free seamless
    /// transitions across high-contrast out-of-focus boundaries.
    pub use_pyramid_fusion: bool,
}

impl Default for FocusStackOptions {
    fn default() -> Self {
        Self {
            align_frames: true,
            compensate_breathing: true,
            smooth_radius: 3,
            sharpness_power: 3.0,
            use_pyramid_fusion: true,
        }
    }
}

/// Fuses 2 or more focus-bracketed [`LinearFrame`]s into a single all-in-focus unbounded
/// Linear Rec.2020 [`LinearFrame`], preserving HDR highlight headroom (`> 1.0`).
pub fn merge_focus_stack(
    frames: &[LinearFrame],
    opts: &FocusStackOptions,
) -> Result<LinearFrame, MergeError> {
    let (ref_w, ref_h) = validate_linear_frames(frames)?;
    let w = ref_w as usize;
    let h = ref_h as usize;
    if w == 0 || h == 0 {
        return Ok(LinearFrame::zeros(ref_w, ref_h));
    }

    let (ref_idx, shifts, scales) = estimate_alignment(frames, w, h, opts);
    let aligned: Vec<Cow<'_, [[f32; 3]]>> = frames
        .iter()
        .zip(shifts.iter().zip(scales.iter()))
        .map(|(frame, (&(dx, dy), &scale))| {
            let needs_scale = (scale - 1.0).abs() > BREATHING_APPLY_THRESHOLD;
            if needs_scale {
                // Single combined bilinear warp applying (dx, dy, scale) in one pass.
                Cow::Owned(warp_frame_scale_shift_bilinear(
                    &frame.rgb, w, h, dx as f32, dy as f32, scale,
                ))
            } else if dx == 0 && dy == 0 {
                Cow::Borrowed(frame.rgb.as_slice())
            } else {
                Cow::Owned(shift_frame_clamped(&frame.rgb, w, h, dx, dy))
            }
        })
        .collect();

    Ok(merge_aligned_frames(aligned, ref_w, ref_h, ref_idx, opts))
}

/// Consumes 2 or more focus-bracketed [`LinearFrame`]s and fuses them in-place into a single
/// all-in-focus unbounded Linear Rec.2020 [`LinearFrame`], preserving HDR highlight headroom
/// (`> 1.0`).
///
/// Compared to [`merge_focus_stack`], this owned entry point replaces shifted/warped frames
/// in-place, reuses frame 0's buffer for pyramid level 0, and drops each frame immediately
/// after folding it into the blended pyramid — dramatically reducing peak RAM on large stacks.
pub fn merge_focus_stack_owned(
    mut frames: Vec<LinearFrame>,
    opts: &FocusStackOptions,
) -> Result<LinearFrame, MergeError> {
    let (ref_w, ref_h) = validate_linear_frames(&frames)?;
    let w = ref_w as usize;
    let h = ref_h as usize;
    if w == 0 || h == 0 {
        return Ok(LinearFrame::zeros(ref_w, ref_h));
    }

    let (ref_idx, shifts, scales) = estimate_alignment(&frames, w, h, opts);

    // Replace each shifted/warped frame in-place so we never hold both the original stack and
    // a full aligned copy in memory simultaneously.
    for (frame, (&(dx, dy), &scale)) in frames.iter_mut().zip(shifts.iter().zip(scales.iter())) {
        let needs_scale = (scale - 1.0).abs() > BREATHING_APPLY_THRESHOLD;
        if needs_scale {
            frame.rgb =
                warp_frame_scale_shift_bilinear(&frame.rgb, w, h, dx as f32, dy as f32, scale);
        } else if dx != 0 || dy != 0 {
            frame.rgb = shift_frame_clamped(&frame.rgb, w, h, dx, dy);
        }
    }

    let aligned: Vec<Cow<'static, [[f32; 3]]>> = frames
        .into_iter()
        .map(|frame| Cow::Owned(frame.rgb))
        .collect();

    Ok(merge_aligned_frames(aligned, ref_w, ref_h, ref_idx, opts))
}

fn validate_linear_frames(frames: &[LinearFrame]) -> Result<(u32, u32), MergeError> {
    if frames.len() < 2 {
        return Err(MergeError::InsufficientFrames {
            required: 2,
            actual: frames.len(),
        });
    }

    let ref_w = frames[0].width;
    let ref_h = frames[0].height;
    let expected_pixels = (ref_w as usize).saturating_mul(ref_h as usize);

    for (idx, frame) in frames.iter().enumerate() {
        if idx > 0 && (frame.width != ref_w || frame.height != ref_h) {
            return Err(MergeError::DimensionMismatch {
                index: idx,
                expected_w: ref_w,
                expected_h: ref_h,
                got_w: frame.width,
                got_h: frame.height,
            });
        }
        if frame.rgb.len() != expected_pixels {
            return Err(MergeError::InvalidPixelBuffer {
                index: idx,
                expected: expected_pixels,
                actual: frame.rgb.len(),
            });
        }
    }

    Ok((ref_w, ref_h))
}

fn merge_aligned_frames<'a>(
    aligned: Vec<Cow<'a, [[f32; 3]]>>,
    ref_w: u32,
    ref_h: u32,
    ref_idx: usize,
    opts: &FocusStackOptions,
) -> LinearFrame {
    let w = ref_w as usize;
    let h = ref_h as usize;
    let frame_count = aligned.len();

    // Step 2: Compute smoothed log-luminance focus sharpness map per frame.
    let mut sharpness_maps: Vec<Vec<f32>> = aligned
        .iter()
        .map(|rgb| compute_focus_sharpness_map(rgb, w, h, opts.smooth_radius))
        .collect();

    // Step 3: Normalize pixelwise focus weights in-place directly inside `sharpness_maps`
    // with smooth uniform fallback in flat zones.
    let power = if opts.sharpness_power.is_finite() {
        opts.sharpness_power.clamp(1.0, 6.0)
    } else {
        3.0
    };
    normalize_weights_in_place(&mut sharpness_maps, power);
    let weights = sharpness_maps;

    // Step 4: Fuse frames via multi-scale Laplacian pyramid or direct weighted blend,
    // consuming each frame and weight map so buffers are freed immediately after folding.
    let rgb = if opts.use_pyramid_fusion {
        fuse_laplacian_pyramid(aligned, weights, w, h)
    } else {
        fuse_direct(aligned, weights, w * h)
    };

    info!(
        "Merged focus stack ({} frames, {}x{}, ref={}, align={}, breathing={}, smooth_radius={}, power={:.2}, pyramid={})",
        frame_count,
        ref_w,
        ref_h,
        ref_idx,
        opts.align_frames,
        opts.compensate_breathing,
        opts.smooth_radius,
        power,
        opts.use_pyramid_fusion
    );

    LinearFrame {
        width: ref_w,
        height: ref_h,
        rgb,
    }
}

fn build_focus_stack_metadata(
    ref_meta: &rawr_core::PhotoMetadata,
    frame_count: usize,
) -> rawr_core::PhotoMetadata {
    let mut meta = ref_meta.clone();
    meta.display_name = format!(
        "{}_FocusStack",
        meta.display_name
            .rsplit_once('.')
            .map_or(meta.display_name.as_str(), |(stem, _)| stem)
    );
    meta.decoder_backend = format!("Focus Stack ({frame_count} frames)");
    meta
}

/// Decodes 2 or more focus-bracketed [`DecodedImage`] frames into Linear Rec.2020,
/// fuses them with [`merge_focus_stack_owned`], and packs the result back into a GPU-ready
/// [`DecodedImage`] with updated focus-stack metadata.
pub fn merge_focus_stack_decoded(
    frames: &[DecodedImage],
    opts: &FocusStackOptions,
) -> Result<DecodedImage, MergeError> {
    if frames.len() < 2 {
        return Err(MergeError::InsufficientFrames {
            required: 2,
            actual: frames.len(),
        });
    }

    let ref_w = frames[0].width;
    let ref_h = frames[0].height;
    for (idx, frame) in frames.iter().enumerate().skip(1) {
        if frame.width != ref_w || frame.height != ref_h {
            return Err(MergeError::DimensionMismatch {
                index: idx,
                expected_w: ref_w,
                expected_h: ref_h,
                got_w: frame.width,
                got_h: frame.height,
            });
        }
    }

    let linear_frames: Vec<LinearFrame> = frames
        .iter()
        .enumerate()
        .map(|(idx, img)| LinearFrame::from_decoded_indexed(img, idx))
        .collect::<Result<Vec<_>, _>>()?;

    let ref_idx = frames.len() / 2;
    let meta = build_focus_stack_metadata(&frames[ref_idx].metadata, frames.len());
    let merged = merge_focus_stack_owned(linear_frames, opts)?;

    Ok(merged.to_decoded(meta))
}

/// Consumes 2 or more focus-bracketed [`DecodedImage`] frames, converting each to Linear
/// Rec.2020 one at a time and dropping each source [`DecodedImage`] immediately before fusing
/// in-place via [`merge_focus_stack_owned`].
///
/// Preferred over [`merge_focus_stack_decoded`] on high-megapixel stacks because source
/// decoded buffers are freed immediately as each [`LinearFrame`] is created.
pub fn merge_focus_stack_decoded_owned(
    frames: Vec<DecodedImage>,
    opts: &FocusStackOptions,
) -> Result<DecodedImage, MergeError> {
    if frames.len() < 2 {
        return Err(MergeError::InsufficientFrames {
            required: 2,
            actual: frames.len(),
        });
    }

    let ref_w = frames[0].width;
    let ref_h = frames[0].height;
    for (idx, frame) in frames.iter().enumerate().skip(1) {
        if frame.width != ref_w || frame.height != ref_h {
            return Err(MergeError::DimensionMismatch {
                index: idx,
                expected_w: ref_w,
                expected_h: ref_h,
                got_w: frame.width,
                got_h: frame.height,
            });
        }
    }

    let frame_count = frames.len();
    let ref_idx = frame_count / 2;
    let meta = build_focus_stack_metadata(&frames[ref_idx].metadata, frame_count);

    let mut linear_frames = Vec::with_capacity(frame_count);
    for (idx, img) in frames.into_iter().enumerate() {
        let linear = LinearFrame::from_decoded_indexed(&img, idx)?;
        drop(img);
        linear_frames.push(linear);
    }

    let merged = merge_focus_stack_owned(linear_frames, opts)?;
    Ok(merged.to_decoded(meta))
}
