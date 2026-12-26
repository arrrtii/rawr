//! Multi-shot focus stacking in unbounded Linear Rec.2020:
//! - Optional Ward (2003) MTB pyramid translation alignment + coarse-to-fine NCC focus-breathing
//!   radial scale compensation with single-pass clamp-to-edge bilinear warping
//! - Log-luminance 3×3 Laplacian + Sobel focus sharpness maps with `O(N)` separable box smoothing
//! - Power-weighted normalized focus masks with flat-region uniform fallback
//! - Burt-Adelson multi-scale Laplacian pyramid fusion for halo-free depth transitions

use crate::MergeError;
use crate::hdr::MtbPyramid;
use crate::linear::{LinearFrame, rec2020_luminance};
use rawr_decode::DecodedImage;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use tracing::{debug, info};

/// Maximum number of levels in the multi-scale Gaussian/Laplacian fusion pyramid.
const MAX_PYRAMID_LEVELS: usize = 5;

/// Minimum level dimension required before stopping further pyramid downsampling.
const MIN_PYRAMID_DIM: usize = 16;

/// Softness scale for transitioning flat/out-of-focus regions smoothly to uniform weights.
const FLAT_REGION_SIGMA: f32 = 5e-5;

/// Tile width used by the cache-friendly vertical sliding-window box blur.
const VERTICAL_BLUR_TILE: usize = 64;

/// Maximum image dimension used for downsampled grayscale NCC focus-breathing estimation.
const BREATHING_MAX_DIM: usize = 256;

/// Lower and upper bounds for radial focus-breathing isotropic scale search.
const BREATHING_MIN_SCALE: f32 = 0.96;
const BREATHING_MAX_SCALE: f32 = 1.04;

/// Coarse grid step for Stage 1 of the focus-breathing scale search (17 samples over `[0.96, 1.04]`).
const BREATHING_COARSE_STEP: f32 = 0.005;

/// Golden-section termination bracket width for Stage 2 refinement (`< 0.0005` precision).
const BREATHING_REFINE_TOL: f32 = 0.0004;

/// Minimum radial scale deviation from `1.0` required before applying bilinear resampling
/// (avoids unnecessary softening on perfectly matched tripod/telecentric frames).
const BREATHING_APPLY_THRESHOLD: f32 = 0.0015;

/// Minimum NCC correlation gain over `scale = 1.0` required to accept a non-unit scale
/// (prevents flat/gradient-dominated or slight-MTB-jitter frames from triggering spurious warping).
const BREATHING_MIN_NCC_GAIN: f64 = 1.5e-3;

/// Minimum interior ROI dimension required for reliable focus-breathing NCC estimation.
const BREATHING_MIN_ROI_DIM: usize = 8;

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

/// Step 1: Select middle frame as geometry reference and optionally estimate Ward MTB
/// translation + coarse-to-fine NCC focus-breathing radial scale compensation.
fn estimate_alignment(
    frames: &[LinearFrame],
    w: usize,
    h: usize,
    opts: &FocusStackOptions,
) -> (usize, Vec<(i32, i32)>, Vec<f32>) {
    let ref_idx = frames.len() / 2;
    let shifts: Vec<(i32, i32)> = if opts.align_frames {
        let ref_pyr = MtbPyramid::from_frame(&frames[ref_idx]);
        (0..frames.len())
            .map(|i| {
                if i == ref_idx {
                    (0, 0)
                } else {
                    let tgt_pyr = MtbPyramid::from_frame(&frames[i]);
                    ref_pyr.align(&tgt_pyr)
                }
            })
            .collect()
    } else {
        vec![(0, 0); frames.len()]
    };

    let scales: Vec<f32> = if opts.align_frames && opts.compensate_breathing {
        let (dw, dh, ref_small) =
            downsample_log_luma(&frames[ref_idx].rgb, w, h, BREATHING_MAX_DIM);
        (0..frames.len())
            .map(|i| {
                if i == ref_idx {
                    1.0
                } else {
                    let (_, _, tgt_small) =
                        downsample_log_luma(&frames[i].rgb, w, h, BREATHING_MAX_DIM);
                    estimate_breathing_scale(&ref_small, &tgt_small, dw, dh, w, h, shifts[i])
                }
            })
            .collect()
    } else {
        vec![1.0; frames.len()]
    };

    debug!(
        "Focus stack ref_idx={ref_idx}, align_frames={}, compensate_breathing={}, MTB shifts={shifts:?}, scales={scales:?}",
        opts.align_frames, opts.compensate_breathing
    );

    (ref_idx, shifts, scales)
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

/// Translates `rgb` by `(dx, dy)` using clamp-to-edge sampling so border pixels never go black.
/// Matches the Ward MTB convention: output `(x, y)` samples input `(x + dx, y + dy)`.
fn shift_frame_clamped(rgb: &[[f32; 3]], w: usize, h: usize, dx: i32, dy: i32) -> Vec<[f32; 3]> {
    let max_x = (w as i32) - 1;
    let max_y = (h as i32) - 1;
    let mut out = vec![[0.0f32; 3]; w * h];

    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let sy = ((y as i32) + dy).clamp(0, max_y) as usize;
            let src_row = &rgb[sy * w..(sy + 1) * w];
            for (x, dst) in dst_row.iter_mut().enumerate() {
                let sx = ((x as i32) + dx).clamp(0, max_x) as usize;
                *dst = src_row[sx];
            }
        });

    out
}

/// Applies a single combined isotropic radial scale around the image center plus translation
/// `(dx, dy)` using `rayon`-parallel clamp-to-edge bilinear interpolation.
/// Output pixel `(x, y)` samples input at `(cx + (x - cx) * scale + dx, cy + (y - cy) * scale + dy)`.
fn warp_frame_scale_shift_bilinear(
    rgb: &[[f32; 3]],
    w: usize,
    h: usize,
    dx: f32,
    dy: f32,
    scale: f32,
) -> Vec<[f32; 3]> {
    let cx = (w.saturating_sub(1) as f32) * 0.5;
    let cy = (h.saturating_sub(1) as f32) * 0.5;
    let max_x = (w - 1) as f32;
    let max_y = (h - 1) as f32;
    let mut out = vec![[0.0f32; 3]; w * h];

    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let sy = (cy + (y as f32 - cy) * scale + dy).clamp(0.0, max_y);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(h - 1);
            let fy = sy - y0 as f32;
            let one_fy = 1.0 - fy;

            let row0 = &rgb[y0 * w..(y0 + 1) * w];
            let row1 = &rgb[y1 * w..(y1 + 1) * w];

            for (x, dst) in dst_row.iter_mut().enumerate() {
                let sx = (cx + (x as f32 - cx) * scale + dx).clamp(0.0, max_x);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(w - 1);
                let fx = sx - x0 as f32;
                let one_fx = 1.0 - fx;

                let w00 = one_fx * one_fy;
                let w10 = fx * one_fy;
                let w01 = one_fx * fy;
                let w11 = fx * fy;

                let p00 = row0[x0];
                let p10 = row0[x1];
                let p01 = row1[x0];
                let p11 = row1[x1];

                *dst = [
                    w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0],
                    w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1],
                    w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2],
                ];
            }
        });

    out
}

/// Downsamples an RGB Linear Rec.2020 frame into a `<= max_dim` grayscale plane for NCC
/// focus-breathing estimation.
///
/// Band-limiting Gaussian smoothing is performed in **linear luminance** before log compression
/// (`ln(1 + 16 * Y)`): optical defocus conserves mean linear radiance, whereas applying `ln`
/// before smoothing would introduce a Jensen's-inequality brightness drop in sharp textured zones
/// relative to defocused zones.
fn downsample_log_luma(
    rgb: &[[f32; 3]],
    w: usize,
    h: usize,
    max_dim: usize,
) -> (usize, usize, Vec<f32>) {
    let (dw, dh) = if w <= max_dim && h <= max_dim {
        (w, h)
    } else if w >= h {
        let dw = max_dim;
        let dh = ((h as u64 * max_dim as u64) / (w as u64)).max(1) as usize;
        (dw, dh)
    } else {
        let dh = max_dim;
        let dw = ((w as u64 * max_dim as u64) / (h as u64)).max(1) as usize;
        (dw, dh)
    };

    let mut linear_small = vec![0.0f32; dw * dh];
    if dw == w && dh == h {
        linear_small
            .par_iter_mut()
            .zip(rgb.par_iter())
            .for_each(|(dst, &px)| {
                let y = rec2020_luminance(px);
                *dst = if y.is_finite() { y.max(0.0) } else { 0.0 };
            });
    } else {
        linear_small
            .par_chunks_exact_mut(dw)
            .enumerate()
            .for_each(|(oy, dst_row)| {
                let y0 = (oy * h) / dh;
                let y1 = (((oy + 1) * h) / dh).max(y0 + 1).min(h);
                for (ox, dst) in dst_row.iter_mut().enumerate() {
                    let x0 = (ox * w) / dw;
                    let x1 = (((ox + 1) * w) / dw).max(x0 + 1).min(w);
                    let mut sum = 0.0f64;
                    let mut count = 0usize;
                    for sy in y0..y1 {
                        let src_row = &rgb[sy * w..(sy + 1) * w];
                        for &px in &src_row[x0..x1] {
                            let y = rec2020_luminance(px);
                            if y.is_finite() && y > 0.0 {
                                sum += f64::from(y);
                            }
                            count += 1;
                        }
                    }
                    *dst = (sum / count.max(1) as f64) as f32;
                }
            });
    }

    // Two passes of separable 5-tap `[1, 4, 6, 4, 1] / 16` Gaussian smoothing (`sigma ≈ 1.41px`)
    // in linear light remove sharp-vs-blurred DoF texture mismatch while conserving exact mean
    // radiance, then log-compress so specular HDR highlights cannot dominate NCC variance.
    let pass1 = smooth_gaussian_5tap(&linear_small, dw, dh);
    let mut smoothed = smooth_gaussian_5tap(&pass1, dw, dh);
    for v in &mut smoothed {
        *v = (16.0 * v.max(0.0)).ln_1p();
    }
    (dw, dh, smoothed)
}

/// Single-pass separable 5-tap `[1, 4, 6, 4, 1] / 16` Gaussian smoothing with clamp-to-edge.
fn smooth_gaussian_5tap(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let max_x = (w as isize) - 1;
    let max_y = (h as isize) - 1;

    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        let src_row = &src[y * w..(y + 1) * w];
        let dst_row = &mut tmp[y * w..(y + 1) * w];
        for (x, dst) in dst_row.iter_mut().enumerate() {
            let ix = x as isize;
            let s = |o: isize| src_row[(ix + o).clamp(0, max_x) as usize];
            *dst = 0.0625 * (s(-2) + s(2)) + 0.25 * (s(-1) + s(1)) + 0.375 * s(0);
        }
    }

    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let iy = y as isize;
        let r_m2 = &tmp[(iy - 2).clamp(0, max_y) as usize * w..];
        let r_m1 = &tmp[(iy - 1).clamp(0, max_y) as usize * w..];
        let r_0 = &tmp[y * w..];
        let r_p1 = &tmp[(iy + 1).clamp(0, max_y) as usize * w..];
        let r_p2 = &tmp[(iy + 2).clamp(0, max_y) as usize * w..];
        let dst_row = &mut out[y * w..(y + 1) * w];
        for (x, dst) in dst_row.iter_mut().enumerate() {
            *dst = 0.0625 * (r_m2[x] + r_p2[x]) + 0.25 * (r_m1[x] + r_p1[x]) + 0.375 * r_0[x];
        }
    }

    out
}

/// Estimates the optimal isotropic radial focus-breathing scale `s in [0.96, 1.04]` around the
/// image center that maximizes Zero-Mean Normalized Cross-Correlation (NCC) between `ref_small`
/// and `tgt_small` (after applying MTB shift `(dx, dy)` mapped into downsampled coordinates).
///
/// Uses a 2-stage coarse grid (`0.005` step) + golden-section refinement (`< 0.0005` precision).
/// Returns `1.0` when `|s - 1.0| <= 0.0015` or when correlation does not meaningfully improve.
fn estimate_breathing_scale(
    ref_small: &[f32],
    tgt_small: &[f32],
    dw: usize,
    dh: usize,
    full_w: usize,
    full_h: usize,
    mtb_shift: (i32, i32),
) -> f32 {
    if dw < BREATHING_MIN_ROI_DIM || dh < BREATHING_MIN_ROI_DIM {
        return 1.0;
    }

    let dx_s = (mtb_shift.0 as f32) * (dw as f32 / full_w as f32);
    let dy_s = (mtb_shift.1 as f32) * (dh as f32 / full_h as f32);
    let cx = ((dw - 1) as f32) * 0.5;
    let cy = ((dh - 1) as f32) * 0.5;
    let max_x = (dw - 1) as f32;
    let max_y = (dh - 1) as f32;

    // Fixed interior ROI guaranteed to sample strictly in-bounds across all `s in [0.96, 1.04]`,
    // eliminating clamp-to-edge border bias during NCC evaluation.
    let valid_axis = |center: f32, max_c: f32, shift: f32| -> Option<(usize, usize)> {
        let mut lo = 0.0f32;
        let mut hi = max_c;
        for s in [BREATHING_MIN_SCALE, BREATHING_MAX_SCALE] {
            let u_lo = center - (center + shift) / s;
            let u_hi = center + (max_c - center - shift) / s;
            lo = lo.max(u_lo);
            hi = hi.min(u_hi);
        }
        let i_lo = lo.ceil().max(0.0) as usize;
        let hi_floor = hi.floor().min(max_c);
        if !hi_floor.is_finite() || hi_floor < i_lo as f32 {
            return None;
        }
        let i_hi = hi_floor as usize;
        if i_hi + 1 - i_lo < BREATHING_MIN_ROI_DIM {
            None
        } else {
            Some((i_lo, i_hi))
        }
    };

    let Some((x0, x1)) = valid_axis(cx, max_x, dx_s) else {
        return 1.0;
    };
    let Some((y0, y1)) = valid_axis(cy, max_y, dy_s) else {
        return 1.0;
    };

    let roi_w = x1 - x0 + 1;
    let roi_h = y1 - y0 + 1;
    let n = (roi_w * roi_h) as f64;

    // Precompute zero-mean reference ROI and its sum of squares once.
    let mut ref_sum = 0.0f64;
    for y in y0..=y1 {
        let row = &ref_small[y * dw..(y + 1) * dw];
        for &v in &row[x0..=x1] {
            ref_sum += f64::from(v);
        }
    }
    let ref_mean = ref_sum / n;

    let mut ref_zm = Vec::with_capacity(roi_w * roi_h);
    let mut ref_ss = 0.0f64;
    for y in y0..=y1 {
        let row = &ref_small[y * dw..(y + 1) * dw];
        for &v in &row[x0..=x1] {
            let d = f64::from(v) - ref_mean;
            ref_zm.push(d);
            ref_ss += d * d;
        }
    }
    if ref_ss <= 1e-12 {
        return 1.0;
    }

    let eval_ncc = |scale: f32| -> f64 {
        let mut sum_t = 0.0f64;
        let mut sum_t2 = 0.0f64;
        let mut sum_rt = 0.0f64;
        let mut idx = 0usize;

        for y in y0..=y1 {
            let sy = (cy + (y as f32 - cy) * scale + dy_s).clamp(0.0, max_y);
            let iy0 = sy.floor() as usize;
            let iy1 = (iy0 + 1).min(dh - 1);
            let fy = sy - iy0 as f32;
            let one_fy = 1.0 - fy;

            let row0 = &tgt_small[iy0 * dw..(iy0 + 1) * dw];
            let row1 = &tgt_small[iy1 * dw..(iy1 + 1) * dw];

            for x in x0..=x1 {
                let sx = (cx + (x as f32 - cx) * scale + dx_s).clamp(0.0, max_x);
                let ix0 = sx.floor() as usize;
                let ix1 = (ix0 + 1).min(dw - 1);
                let fx = sx - ix0 as f32;
                let one_fx = 1.0 - fx;

                let top = row0[ix0] * one_fx + row0[ix1] * fx;
                let bot = row1[ix0] * one_fx + row1[ix1] * fx;
                let t = f64::from(top * one_fy + bot * fy);

                sum_t += t;
                sum_t2 += t * t;
                sum_rt += ref_zm[idx] * t;
                idx += 1;
            }
        }

        let tgt_ss = (sum_t2 - (sum_t * sum_t) / n).max(0.0);
        if tgt_ss <= 1e-12 {
            0.0
        } else {
            sum_rt / (ref_ss * tgt_ss).sqrt()
        }
    };

    // Stage 1: Coarse grid search over `[0.96, 1.04]` in `0.005` steps (17 samples, includes `1.0`).
    let num_steps =
        ((BREATHING_MAX_SCALE - BREATHING_MIN_SCALE) / BREATHING_COARSE_STEP).round() as usize;
    let mut best_scale = 1.0f32;
    let mut best_ncc = f64::NEG_INFINITY;
    let mut base_ncc = 0.0f64;

    for step in 0..=num_steps {
        let s = if step == num_steps / 2 {
            1.0
        } else {
            (BREATHING_MIN_SCALE + step as f32 * BREATHING_COARSE_STEP)
                .clamp(BREATHING_MIN_SCALE, BREATHING_MAX_SCALE)
        };
        let score = eval_ncc(s);
        if (s - 1.0).abs() < 1e-6 {
            base_ncc = score;
        }
        if score > best_ncc {
            best_ncc = score;
            best_scale = s;
        }
    }

    // Stage 2: Golden-section refinement around the coarse winner down to `< 0.0005` precision.
    let mut lo = (best_scale - BREATHING_COARSE_STEP).max(BREATHING_MIN_SCALE);
    let mut hi = (best_scale + BREATHING_COARSE_STEP).min(BREATHING_MAX_SCALE);
    let inv_phi: f32 = 0.618_034;

    let mut c = hi - inv_phi * (hi - lo);
    let mut d = lo + inv_phi * (hi - lo);
    let mut fc = eval_ncc(c);
    let mut fd = eval_ncc(d);

    while (hi - lo) > BREATHING_REFINE_TOL {
        if fc > fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - inv_phi * (hi - lo);
            fc = eval_ncc(c);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + inv_phi * (hi - lo);
            fd = eval_ncc(d);
        }
    }

    let mid = 0.5 * (lo + hi);
    for (cand_s, cand_score) in [(c, fc), (d, fd), (mid, eval_ncc(mid))] {
        if cand_score > best_ncc {
            best_ncc = cand_score;
            best_scale = cand_s;
        }
    }

    if (best_scale - 1.0).abs() <= BREATHING_APPLY_THRESHOLD
        || best_ncc <= base_ncc + BREATHING_MIN_NCC_GAIN
    {
        1.0
    } else {
        best_scale
    }
}

/// Computes per-pixel focus sharpness on log-compressed Rec.2020 luminance `ln(1 + 16*Y)`
/// combining 3×3 Laplacian magnitude + normalized Sobel gradient magnitude, smoothed by
/// a separable `O(N)` sliding-window box filter of `smooth_radius`.
fn compute_focus_sharpness_map(
    rgb: &[[f32; 3]],
    w: usize,
    h: usize,
    smooth_radius: usize,
) -> Vec<f32> {
    let mut raw = vec![0.0f32; w * h];
    if w == 0 || h == 0 {
        return raw;
    }

    let max_x = w - 1;
    let max_y = h - 1;
    let target_bands = (rayon::current_num_threads() * 4).max(1);
    let band_rows = h.div_ceil(target_bands).clamp(16, 128);

    // Compute log-luminance per horizontal band (with 1-row halo top & bottom) so we never
    // allocate a separate full-frame `log_y` plane alongside `raw`.
    raw.par_chunks_mut(band_rows * w).enumerate().for_each_init(
        || vec![0.0f32; (band_rows + 2) * w],
        |log_band, (band_idx, dst_band)| {
            let y_start = band_idx * band_rows;
            let band_h = dst_band.len() / w;
            let src_y0 = y_start.saturating_sub(1);
            let src_y1 = (y_start + band_h).min(max_y);
            let halo_rows = src_y1 - src_y0 + 1;

            for r in 0..halo_rows {
                let sy = src_y0 + r;
                let src_row = &rgb[sy * w..(sy + 1) * w];
                let log_row = &mut log_band[r * w..(r + 1) * w];
                for (dst, &px) in log_row.iter_mut().zip(src_row.iter()) {
                    let y = rec2020_luminance(px);
                    *dst = if y.is_finite() {
                        (16.0 * y).ln_1p()
                    } else {
                        0.0
                    };
                }
            }

            for local_y in 0..band_h {
                let y = y_start + local_y;
                let ym = y.saturating_sub(1) - src_y0;
                let yc = y - src_y0;
                let yp = (y + 1).min(max_y) - src_y0;

                let row_t = &log_band[ym * w..(ym + 1) * w];
                let row_c = &log_band[yc * w..(yc + 1) * w];
                let row_b = &log_band[yp * w..(yp + 1) * w];
                let dst_row = &mut dst_band[local_y * w..(local_y + 1) * w];

                for (x, dst) in dst_row.iter_mut().enumerate() {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(max_x);

                    let tl = row_t[xm];
                    let t = row_t[x];
                    let tr = row_t[xp];
                    let l = row_c[xm];
                    let c = row_c[x];
                    let r = row_c[xp];
                    let bl = row_b[xm];
                    let b = row_b[x];
                    let br = row_b[xp];

                    let lap = (4.0 * c - l - r - t - b).abs();
                    let gx = ((tr + 2.0 * r + br) - (tl + 2.0 * l + bl)) * 0.25;
                    let gy = ((bl + 2.0 * b + br) - (tl + 2.0 * t + tr)) * 0.25;
                    let sobel = gx.hypot(gy);

                    *dst = lap + sobel;
                }
            }
        },
    );

    if smooth_radius == 0 {
        raw
    } else {
        box_blur_horizontal_in_place(&mut raw, w, smooth_radius);
        box_blur_vertical(&raw, w, h, smooth_radius)
    }
}

/// Fast `O(N)` horizontal sliding-window box blur applied in-place per row using a tiny
/// per-thread scratch row (`w * 4` bytes) and `f64` accumulators.
fn box_blur_horizontal_in_place(buf: &mut [f32], w: usize, radius: usize) {
    if w == 0 || buf.is_empty() || radius == 0 {
        return;
    }

    let win = (2 * radius + 1) as f64;
    let inv_win = 1.0 / win;
    let r_isize = radius as isize;
    let max_x = (w as isize) - 1;

    buf.par_chunks_exact_mut(w).for_each_init(
        || vec![0.0f32; w],
        |src_row, dst_row| {
            src_row.copy_from_slice(dst_row);
            let mut sum = 0.0f64;
            for k in -r_isize..=r_isize {
                let sx = k.clamp(0, max_x) as usize;
                sum += f64::from(src_row[sx]);
            }
            dst_row[0] = (sum * inv_win).max(0.0) as f32;

            for (x, dst) in dst_row.iter_mut().enumerate().skip(1) {
                let ix = x as isize;
                let rem = (ix - 1 - r_isize).clamp(0, max_x) as usize;
                let add = (ix + r_isize).clamp(0, max_x) as usize;
                sum += f64::from(src_row[add]) - f64::from(src_row[rem]);
                *dst = (sum * inv_win).max(0.0) as f32;
            }
        },
    );
}

/// Fast `O(N)` vertical sliding-window box blur writing directly into `out` via parallel
/// horizontal row bands with cache-friendly column tiles (no duplicate full-frame tile buffer).
fn box_blur_vertical(horiz: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    if radius == 0 {
        return horiz.to_vec();
    }

    let win = (2 * radius + 1) as f64;
    let inv_win = 1.0 / win;
    let r_isize = radius as isize;
    let max_y = (h as isize) - 1;

    let mut out = vec![0.0f32; w * h];
    let target_bands = (rayon::current_num_threads() * 4).max(1);
    let band_rows = h.div_ceil(target_bands).clamp(32, 256);

    out.par_chunks_mut(band_rows * w)
        .enumerate()
        .for_each(|(band_idx, dst_band)| {
            let y_start = band_idx * band_rows;
            let band_h = dst_band.len() / w;
            let mut sums = [0.0f64; VERTICAL_BLUR_TILE];

            for x0 in (0..w).step_by(VERTICAL_BLUR_TILE) {
                let x1 = (x0 + VERTICAL_BLUR_TILE).min(w);
                let tw = x1 - x0;
                let sums_slice = &mut sums[..tw];
                sums_slice.fill(0.0);

                let y0_isize = y_start as isize;
                for k in -r_isize..=r_isize {
                    let sy = (y0_isize + k).clamp(0, max_y) as usize;
                    let row = &horiz[sy * w + x0..sy * w + x1];
                    for (acc, &v) in sums_slice.iter_mut().zip(row.iter()) {
                        *acc += f64::from(v);
                    }
                }
                for (dst, &acc) in dst_band[x0..x1].iter_mut().zip(sums_slice.iter()) {
                    *dst = (acc * inv_win).max(0.0) as f32;
                }

                for local_y in 1..band_h {
                    let iy = (y_start + local_y) as isize;
                    let rem_y = (iy - 1 - r_isize).clamp(0, max_y) as usize;
                    let add_y = (iy + r_isize).clamp(0, max_y) as usize;
                    let rem_row = &horiz[rem_y * w + x0..rem_y * w + x1];
                    let add_row = &horiz[add_y * w + x0..add_y * w + x1];
                    let dst_row = &mut dst_band[local_y * w + x0..local_y * w + x1];

                    for (((acc, dst), &add_v), &rem_v) in sums_slice
                        .iter_mut()
                        .zip(dst_row.iter_mut())
                        .zip(add_row.iter())
                        .zip(rem_row.iter())
                    {
                        *acc += f64::from(add_v) - f64::from(rem_v);
                        *dst = (*acc * inv_win).max(0.0) as f32;
                    }
                }
            }
        });

    out
}

/// Fast `O(N)` separable box blur using `f64` sliding-window accumulators (clamp-to-edge)
/// to avoid floating-point cancellation drift on wide images.
#[cfg(test)]
fn separable_box_blur(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let mut horiz = src.to_vec();
    if radius == 0 {
        return horiz;
    }
    box_blur_horizontal_in_place(&mut horiz, w, radius);
    box_blur_vertical(&horiz, w, h, radius)
}

/// Normalizes pixelwise focus weights `w_i(x, y)` **in-place** directly inside `sharpness_maps`
/// such that `sum_i w_i == 1.0`, smoothly falling back to uniform `1 / N` weights in flat or
/// out-of-focus regions so skies and bokeh stay noise-free.
fn normalize_weights_in_place(sharpness_maps: &mut [Vec<f32>], power: f32) {
    let n_frames = sharpness_maps.len();
    if n_frames == 0 {
        return;
    }
    let n_pixels = sharpness_maps[0].len();
    if n_pixels == 0 {
        return;
    }
    let uniform = 1.0 / (n_frames as f32);

    let chunk_size = 16_384usize;
    let num_chunks = n_pixels.div_ceil(chunk_size);

    let mut chunk_iters: Vec<_> = sharpness_maps
        .iter_mut()
        .map(|m| m.chunks_mut(chunk_size))
        .collect();

    let mut strips: Vec<Vec<&mut [f32]>> = Vec::with_capacity(num_chunks);
    for _ in 0..num_chunks {
        let mut strip = Vec::with_capacity(n_frames);
        for iter in &mut chunk_iters {
            strip.push(
                iter.next()
                    .expect("all sharpness maps have identical length"),
            );
        }
        strips.push(strip);
    }

    strips.into_par_iter().for_each_init(
        || vec![0.0f32; n_frames],
        |raw, mut strip| {
            let len = strip[0].len();

            for offset in 0..len {
                let mut max_s = 0.0f32;
                for frame_slice in &strip {
                    let s = frame_slice[offset];
                    if s.is_finite() && s > max_s {
                        max_s = s;
                    }
                }

                if max_s <= 1e-7 {
                    for frame_slice in &mut strip {
                        frame_slice[offset] = uniform;
                    }
                    continue;
                }

                let inv_max = 1.0 / max_s;
                let mut sum_raw = 0.0f32;
                for (r_slot, frame_slice) in raw.iter_mut().zip(strip.iter()) {
                    let s = frame_slice[offset];
                    let rel = if s.is_finite() && s > 0.0 {
                        (s * inv_max).min(1.0)
                    } else {
                        0.0
                    };
                    let r = rel.powf(power);
                    *r_slot = r;
                    sum_raw += r;
                }

                // Smooth blend toward uniform weights when max sharpness approaches zero.
                let alpha = max_s / (max_s + FLAT_REGION_SIGMA);
                let inv_sum = if sum_raw > 0.0 { 1.0 / sum_raw } else { 0.0 };
                for (frame_slice, &r) in strip.iter_mut().zip(raw.iter()) {
                    let focus_w = if inv_sum > 0.0 { r * inv_sum } else { uniform };
                    frame_slice[offset] = alpha * focus_w + (1.0 - alpha) * uniform;
                }
            }
        },
    );
}

/// Direct pixelwise weighted fusion in unbounded Linear Rec.2020.
/// Consumes each frame and weight map in turn so buffers are freed immediately after folding.
fn fuse_direct(
    aligned: Vec<Cow<'_, [[f32; 3]]>>,
    weights: Vec<Vec<f32>>,
    n_pixels: usize,
) -> Vec<[f32; 3]> {
    let mut out: Option<Vec<[f32; 3]>> = None;

    for (frame, w_map) in aligned.into_iter().zip(weights) {
        match out.as_mut() {
            None => {
                let first = match frame {
                    Cow::Owned(mut buf) => {
                        buf.par_iter_mut()
                            .zip(w_map.par_iter())
                            .for_each(|(px, &w)| {
                                px[0] *= w;
                                px[1] *= w;
                                px[2] *= w;
                            });
                        buf
                    }
                    Cow::Borrowed(slice) => {
                        let mut buf = vec![[0.0f32; 3]; n_pixels];
                        buf.par_iter_mut()
                            .zip(slice.par_iter().zip(w_map.par_iter()))
                            .for_each(|(dst, (&px, &w))| {
                                *dst = [w * px[0], w * px[1], w * px[2]];
                            });
                        buf
                    }
                };
                out = Some(first);
            }
            Some(acc_buf) => {
                acc_buf
                    .par_iter_mut()
                    .zip(frame.par_iter().zip(w_map.par_iter()))
                    .for_each(|(acc, (&px, &w))| {
                        acc[0] += w * px[0];
                        acc[1] += w * px[1];
                        acc[2] += w * px[2];
                    });
                drop(frame);
            }
        }
        drop(w_map);
    }

    let mut out = out.unwrap_or_else(|| vec![[0.0f32; 3]; n_pixels]);
    out.par_iter_mut().for_each(|px| {
        px[0] = sanitize_non_negative(px[0]);
        px[1] = sanitize_non_negative(px[1]);
        px[2] = sanitize_non_negative(px[2]);
    });
    out
}

/// Multi-scale Burt-Adelson Laplacian pyramid fusion in unbounded Linear Rec.2020.
/// Streams one frame at a time into the blended pyramid accumulator, reuses frame 0's owned
/// buffer for level 0 when available, and drops each frame and weight map immediately after
/// folding to keep peak RAM minimal on high-megapixel stacks.
fn fuse_laplacian_pyramid(
    aligned: Vec<Cow<'_, [[f32; 3]]>>,
    weights: Vec<Vec<f32>>,
    w: usize,
    h: usize,
) -> Vec<[f32; 3]> {
    let dims = compute_pyramid_dims(w, h);
    let num_levels = dims.len();
    if num_levels <= 1 {
        return fuse_direct(aligned, weights, w * h);
    }

    let mut blended: Vec<Vec<[f32; 3]>> = dims
        .iter()
        .enumerate()
        .map(|(level, &(lw, lh))| {
            if level == 0 {
                // Populated on frame 0 (reusing frame 0's owned buffer when available).
                Vec::new()
            } else {
                vec![[0.0f32; 3]; lw * lh]
            }
        })
        .collect();

    for (frame_idx, (frame, w_map)) in aligned.into_iter().zip(weights).enumerate() {
        let g_rgb_1 = {
            let mut g_rgb = build_gaussian_pyramid_rgb(&frame, &dims);
            let g_w = build_gaussian_pyramid_scalar(&w_map, &dims);

            // Fold coarse levels `1..num_levels` first while `g_rgb[0]` borrows `frame`.
            for level in 1..num_levels {
                let (lw, _lh) = dims[level];
                let w_lvl = &g_w[level];
                let dst_lvl = &mut blended[level];

                if level + 1 < num_levels {
                    let (cw, ch) = dims[level + 1];
                    let cur = &g_rgb[level];
                    upsample_rgb_apply(dst_lvl, &g_rgb[level + 1], cw, ch, lw, |dy, x, acc, u| {
                        let i = dy * lw + x;
                        let wt = w_lvl[i];
                        let c = cur[i];
                        acc[0] += wt * (c[0] - u[0]);
                        acc[1] += wt * (c[1] - u[1]);
                        acc[2] += wt * (c[2] - u[2]);
                    });
                } else {
                    let cur = &g_rgb[level];
                    dst_lvl.par_iter_mut().enumerate().for_each(|(i, acc)| {
                        let wt = w_lvl[i];
                        let c = cur[i];
                        acc[0] += wt * c[0];
                        acc[1] += wt * c[1];
                        acc[2] += wt * c[2];
                    });
                }
            }

            // Retain only owned level 1 so `g_rgb` (borrowing `frame` at level 0) and `g_w`
            // drop immediately before level-0 folding.
            g_rgb.swap_remove(1).into_owned()
        };

        let (lw, lh) = dims[0];
        let (cw, ch) = dims[1];
        if frame_idx == 0 {
            blended[0] = match frame {
                Cow::Owned(mut buf) => {
                    upsample_rgb_apply(&mut buf, &g_rgb_1, cw, ch, lw, |dy, x, px, u| {
                        let wt = w_map[dy * lw + x];
                        let c = *px;
                        *px = [wt * (c[0] - u[0]), wt * (c[1] - u[1]), wt * (c[2] - u[2])];
                    });
                    buf
                }
                Cow::Borrowed(slice) => {
                    let mut dst = vec![[0.0f32; 3]; lw * lh];
                    upsample_rgb_apply(&mut dst, &g_rgb_1, cw, ch, lw, |dy, x, acc, u| {
                        let i = dy * lw + x;
                        let wt = w_map[i];
                        let c = slice[i];
                        *acc = [wt * (c[0] - u[0]), wt * (c[1] - u[1]), wt * (c[2] - u[2])];
                    });
                    dst
                }
            };
        } else {
            upsample_rgb_apply(&mut blended[0], &g_rgb_1, cw, ch, lw, |dy, x, acc, u| {
                let i = dy * lw + x;
                let wt = w_map[i];
                let c = frame[i];
                acc[0] += wt * (c[0] - u[0]);
                acc[1] += wt * (c[1] - u[1]);
                acc[2] += wt * (c[2] - u[2]);
            });
            drop(frame);
        }

        drop(g_rgb_1);
        drop(w_map);
    }

    // Collapse blended Laplacian pyramid in-place from coarsest level back to full resolution.
    let mut current = blended.pop().expect("pyramid has at least one level");
    for level in (0..num_levels - 1).rev() {
        let (cw, ch) = dims[level + 1];
        let (dw, _dh) = dims[level];
        let mut lap = blended.pop().expect("pyramid level exists");
        upsample_rgb_apply(&mut lap, &current, cw, ch, dw, |_dy, _x, l, u| {
            l[0] += u[0];
            l[1] += u[1];
            l[2] += u[2];
        });
        current = lap;
    }

    current.par_iter_mut().for_each(|px| {
        px[0] = sanitize_non_negative(px[0]);
        px[1] = sanitize_non_negative(px[1]);
        px[2] = sanitize_non_negative(px[2]);
    });

    current
}

fn compute_pyramid_dims(w: usize, h: usize) -> Vec<(usize, usize)> {
    let mut dims = Vec::with_capacity(MAX_PYRAMID_LEVELS);
    let mut cw = w;
    let mut ch = h;
    dims.push((cw, ch));

    while dims.len() < MAX_PYRAMID_LEVELS && cw >= MIN_PYRAMID_DIM && ch >= MIN_PYRAMID_DIM {
        let nw = cw.div_ceil(2);
        let nh = ch.div_ceil(2);
        if nw == cw && nh == ch {
            break;
        }
        dims.push((nw, nh));
        cw = nw;
        ch = nh;
    }

    dims
}

fn build_gaussian_pyramid_scalar<'a>(
    base: &'a [f32],
    dims: &[(usize, usize)],
) -> Vec<Cow<'a, [f32]>> {
    let mut pyr = Vec::with_capacity(dims.len());
    pyr.push(Cow::Borrowed(base));
    for level in 1..dims.len() {
        let (pw, ph) = dims[level - 1];
        let (nw, nh) = dims[level];
        let down = downsample_scalar(pyr.last().expect("non-empty pyramid"), pw, ph, nw, nh);
        pyr.push(Cow::Owned(down));
    }
    pyr
}

fn build_gaussian_pyramid_rgb<'a>(
    base: &'a [[f32; 3]],
    dims: &[(usize, usize)],
) -> Vec<Cow<'a, [[f32; 3]]>> {
    let mut pyr = Vec::with_capacity(dims.len());
    pyr.push(Cow::Borrowed(base));
    for level in 1..dims.len() {
        let (pw, ph) = dims[level - 1];
        let (nw, nh) = dims[level];
        let down = downsample_rgb(pyr.last().expect("non-empty pyramid"), pw, ph, nw, nh);
        pyr.push(Cow::Owned(down));
    }
    pyr
}

/// Separable 5-tap `[1, 4, 6, 4, 1] / 16` Gaussian blur + 2× decimation for scalar planes.
fn downsample_scalar(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let max_x = (sw as isize) - 1;
    let max_y = (sh as isize) - 1;

    let mut tmp = vec![0.0f32; dw * sh];
    tmp.par_chunks_exact_mut(dw)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &src[y * sw..(y + 1) * sw];
            for (dx, dst) in dst_row.iter_mut().enumerate() {
                let cx = ((2 * dx) as isize).min(max_x);
                let s = |o: isize| src_row[(cx + o).clamp(0, max_x) as usize];
                *dst = 0.0625 * (s(-2) + s(2)) + 0.25 * (s(-1) + s(1)) + 0.375 * s(0);
            }
        });

    let mut out = vec![0.0f32; dw * dh];
    out.par_chunks_exact_mut(dw)
        .enumerate()
        .for_each(|(dy, dst_row)| {
            let cy = ((2 * dy) as isize).min(max_y);
            let r_m2 = &tmp[(cy - 2).clamp(0, max_y) as usize * dw..];
            let r_m1 = &tmp[(cy - 1).clamp(0, max_y) as usize * dw..];
            let r_0 = &tmp[cy as usize * dw..];
            let r_p1 = &tmp[(cy + 1).clamp(0, max_y) as usize * dw..];
            let r_p2 = &tmp[(cy + 2).clamp(0, max_y) as usize * dw..];
            for (x, dst) in dst_row.iter_mut().enumerate() {
                *dst = 0.0625 * (r_m2[x] + r_p2[x]) + 0.25 * (r_m1[x] + r_p1[x]) + 0.375 * r_0[x];
            }
        });

    out
}

/// Separable 5-tap `[1, 4, 6, 4, 1] / 16` Gaussian blur + 2× decimation for RGB planes,
/// streamed in horizontal bands to avoid allocating a full `dw * sh` intermediate buffer.
fn downsample_rgb(src: &[[f32; 3]], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<[f32; 3]> {
    let mut out = vec![[0.0f32; 3]; dw * dh];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return out;
    }

    let max_x = (sw as isize) - 1;
    let max_y = (sh as isize) - 1;
    let target_bands = (rayon::current_num_threads() * 4).max(1);
    let band_rows = dh.div_ceil(target_bands).clamp(16, 64);
    let max_tmp_rows = 2 * band_rows + 4;

    out.par_chunks_mut(band_rows * dw)
        .enumerate()
        .for_each_init(
            || vec![[0.0f32; 3]; max_tmp_rows * dw],
            |tmp_band, (band_idx, dst_band)| {
                let y_start = band_idx * band_rows;
                let band_h = dst_band.len() / dw;
                let cy_first = ((2 * y_start) as isize).min(max_y);
                let cy_last = ((2 * (y_start + band_h - 1)) as isize).min(max_y);
                let sy_min = (cy_first - 2).clamp(0, max_y) as usize;
                let sy_max = (cy_last + 2).clamp(0, max_y) as usize;

                for (local_r, sy) in (sy_min..=sy_max).enumerate() {
                    let src_row = &src[sy * sw..(sy + 1) * sw];
                    let tmp_row = &mut tmp_band[local_r * dw..(local_r + 1) * dw];
                    for (dx, dst) in tmp_row.iter_mut().enumerate() {
                        let cx = ((2 * dx) as isize).min(max_x);
                        let p_m2 = src_row[(cx - 2).clamp(0, max_x) as usize];
                        let p_m1 = src_row[(cx - 1).clamp(0, max_x) as usize];
                        let p_0 = src_row[cx as usize];
                        let p_p1 = src_row[(cx + 1).clamp(0, max_x) as usize];
                        let p_p2 = src_row[(cx + 2).clamp(0, max_x) as usize];
                        *dst = [
                            0.0625 * (p_m2[0] + p_p2[0])
                                + 0.25 * (p_m1[0] + p_p1[0])
                                + 0.375 * p_0[0],
                            0.0625 * (p_m2[1] + p_p2[1])
                                + 0.25 * (p_m1[1] + p_p1[1])
                                + 0.375 * p_0[1],
                            0.0625 * (p_m2[2] + p_p2[2])
                                + 0.25 * (p_m1[2] + p_p1[2])
                                + 0.375 * p_0[2],
                        ];
                    }
                }

                for local_y in 0..band_h {
                    let cy = ((2 * (y_start + local_y)) as isize).min(max_y);
                    let row_at = |offset: isize| {
                        let ry = ((cy + offset).clamp(0, max_y) as usize) - sy_min;
                        &tmp_band[ry * dw..(ry + 1) * dw]
                    };
                    let r_m2 = row_at(-2);
                    let r_m1 = row_at(-1);
                    let r_0 = row_at(0);
                    let r_p1 = row_at(1);
                    let r_p2 = row_at(2);
                    let dst_row = &mut dst_band[local_y * dw..(local_y + 1) * dw];
                    for (x, dst) in dst_row.iter_mut().enumerate() {
                        let p_m2 = r_m2[x];
                        let p_m1 = r_m1[x];
                        let p_0 = r_0[x];
                        let p_p1 = r_p1[x];
                        let p_p2 = r_p2[x];
                        *dst = [
                            0.0625 * (p_m2[0] + p_p2[0])
                                + 0.25 * (p_m1[0] + p_p1[0])
                                + 0.375 * p_0[0],
                            0.0625 * (p_m2[1] + p_p2[1])
                                + 0.25 * (p_m1[1] + p_p1[1])
                                + 0.375 * p_0[1],
                            0.0625 * (p_m2[2] + p_p2[2])
                                + 0.25 * (p_m1[2] + p_p1[2])
                                + 0.375 * p_0[2],
                        ];
                    }
                }
            },
        );

    out
}

/// Horizontal half of Burt-Adelson 2× expand (`[1, 4, 6, 4, 1] / 8` zero-interleaved) for a
/// single row: expands `sw -> dw` while preserving exact constant DC levels on odd dimensions.
#[inline]
fn upsample_rgb_horizontal_row(src_row: &[[f32; 3]], dst_row: &mut [[f32; 3]], max_sx: usize) {
    for (dx, dst) in dst_row.iter_mut().enumerate() {
        let k = (dx / 2).min(max_sx);
        if dx.is_multiple_of(2) {
            let pm = src_row[k.saturating_sub(1)];
            let p0 = src_row[k];
            let pp = src_row[(k + 1).min(max_sx)];
            *dst = [
                0.125 * (pm[0] + pp[0]) + 0.75 * p0[0],
                0.125 * (pm[1] + pp[1]) + 0.75 * p0[1],
                0.125 * (pm[2] + pp[2]) + 0.75 * p0[2],
            ];
        } else {
            let p0 = src_row[k];
            let p1 = src_row[(k + 1).min(max_sx)];
            *dst = [
                0.5 * (p0[0] + p1[0]),
                0.5 * (p0[1] + p1[1]),
                0.5 * (p0[2] + p1[2]),
            ];
        }
    }
}

/// Burt-Adelson separable 2× expand (`[1, 4, 6, 4, 1] / 8` zero-interleaved) fused with a
/// per-pixel operation on `dst`, streaming in cache-sized horizontal bands so neither a full
/// intermediate `tmp` buffer nor a full-resolution `up` buffer is ever allocated.
fn upsample_rgb_apply<F>(
    dst: &mut [[f32; 3]],
    src: &[[f32; 3]],
    sw: usize,
    sh: usize,
    dw: usize,
    op: F,
) where
    F: Fn(usize, usize, &mut [f32; 3], [f32; 3]) + Sync,
{
    if dw == 0 || dst.is_empty() || sw == 0 || sh == 0 {
        return;
    }

    let dh = dst.len() / dw;
    let max_sx = sw - 1;
    let max_sy = sh - 1;
    let target_bands = (rayon::current_num_threads() * 4).max(1);
    let band_rows = dh.div_ceil(target_bands).clamp(16, 64);
    let max_tmp_rows = band_rows / 2 + 4;

    dst.par_chunks_mut(band_rows * dw)
        .enumerate()
        .for_each_init(
            || vec![[0.0f32; 3]; max_tmp_rows * dw],
            |tmp_band, (band_idx, dst_band)| {
                let y_start = band_idx * band_rows;
                let band_h = dst_band.len() / dw;
                let y_end = y_start + band_h - 1;
                let k_min = (y_start / 2).min(max_sy).saturating_sub(1);
                let k_max = ((y_end / 2).min(max_sy) + 1).min(max_sy);

                for (local_k, sy) in (k_min..=k_max).enumerate() {
                    let src_row = &src[sy * sw..(sy + 1) * sw];
                    let tmp_row = &mut tmp_band[local_k * dw..(local_k + 1) * dw];
                    upsample_rgb_horizontal_row(src_row, tmp_row, max_sx);
                }

                for local_y in 0..band_h {
                    let dy = y_start + local_y;
                    let k = (dy / 2).min(max_sy);
                    let dst_row = &mut dst_band[local_y * dw..(local_y + 1) * dw];

                    if dy.is_multiple_of(2) {
                        let rm = &tmp_band[(k.saturating_sub(1) - k_min) * dw..];
                        let r0 = &tmp_band[(k - k_min) * dw..];
                        let rp = &tmp_band[((k + 1).min(max_sy) - k_min) * dw..];
                        for (x, dst_px) in dst_row.iter_mut().enumerate() {
                            let pm = rm[x];
                            let p0 = r0[x];
                            let pp = rp[x];
                            let u = [
                                0.125 * (pm[0] + pp[0]) + 0.75 * p0[0],
                                0.125 * (pm[1] + pp[1]) + 0.75 * p0[1],
                                0.125 * (pm[2] + pp[2]) + 0.75 * p0[2],
                            ];
                            op(dy, x, dst_px, u);
                        }
                    } else {
                        let r0 = &tmp_band[(k - k_min) * dw..];
                        let r1 = &tmp_band[((k + 1).min(max_sy) - k_min) * dw..];
                        for (x, dst_px) in dst_row.iter_mut().enumerate() {
                            let p0 = r0[x];
                            let p1 = r1[x];
                            let u = [
                                0.5 * (p0[0] + p1[0]),
                                0.5 * (p0[1] + p1[1]),
                                0.5 * (p0[2] + p1[2]),
                            ];
                            op(dy, x, dst_px, u);
                        }
                    }
                }
            },
        );
}

#[inline]
fn sanitize_non_negative(v: f32) -> f32 {
    if v.is_finite() { v.max(0.0) } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rawr_core::PhotoMetadata;

    /// Computes mean unsmoothed Laplacian + Sobel sharpness over an `[x0..x1) × [y0..y1)` ROI.
    fn mean_sharpness_roi(frame: &LinearFrame, x0: usize, x1: usize, y0: usize, y1: usize) -> f32 {
        let w = frame.width as usize;
        let h = frame.height as usize;
        let map = compute_focus_sharpness_map(&frame.rgb, w, h, 0);
        let mut sum = 0.0f64;
        let mut count = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                sum += f64::from(map[y * w + x]);
                count += 1;
            }
        }
        (sum / count.max(1) as f64) as f32
    }

    /// Generates a synthetic 128×96 scene with three depth zones:
    /// - Left third (`x < 42`), Middle third (`42..86`), Right third (`x >= 86`)
    ///
    /// Each frame is sharp in `sharp_zone` (0, 1, or 2) and heavily defocused elsewhere.
    fn make_three_zone_focus_bracket(sharp_zone: usize) -> LinearFrame {
        let w = 128usize;
        let h = 96usize;

        // Sharp all-in-focus ground truth: subtle shared asymmetric background + crisp 2×2
        // high-frequency checkerboard across all three zones.
        let mut sharp_rgb = vec![[0.0f32; 3]; w * h];
        for y in 0..h {
            let v = y as f32 / h as f32;
            for x in 0..w {
                let u = x as f32 / w as f32;
                let base = 0.25 + 0.25 * (u * 3.1 + 0.4).sin().max(0.0) + 0.2 * v;
                let checker = ((x / 2) + (y / 2)) % 2;
                let detail = if checker == 0 { -0.18 } else { 0.28 };
                let r = (base + detail).max(0.02);
                let g = (base * 0.96 + detail * 0.92).max(0.02);
                let b = (base * 1.05 + detail * 0.85).max(0.02);
                sharp_rgb[y * w + x] = [r, g, b];
            }
        }

        // Defocus version via two passes of radius-4 separable box blur (approximates Gaussian DoF).
        let blur_channel = |ch: usize| -> Vec<f32> {
            let plane: Vec<f32> = sharp_rgb.iter().map(|px| px[ch]).collect();
            let b1 = separable_box_blur(&plane, w, h, 4);
            separable_box_blur(&b1, w, h, 4)
        };
        let br = blur_channel(0);
        let bg = blur_channel(1);
        let bb = blur_channel(2);

        let mut rgb = vec![[0.0f32; 3]; w * h];
        for y in 0..h {
            for x in 0..w {
                let zone = if x < 42 {
                    0
                } else if x < 86 {
                    1
                } else {
                    2
                };
                let idx = y * w + x;
                rgb[idx] = if zone == sharp_zone {
                    sharp_rgb[idx]
                } else {
                    [br[idx], bg[idx], bb[idx]]
                };
            }
        }

        LinearFrame {
            width: w as u32,
            height: h as u32,
            rgb,
        }
    }

    #[test]
    fn focus_stack_merges_three_depth_zones_sharper_than_any_single_frame() {
        let frames = vec![
            make_three_zone_focus_bracket(0),
            make_three_zone_focus_bracket(1),
            make_three_zone_focus_bracket(2),
        ];

        let individual_global: Vec<f32> = frames
            .iter()
            .map(|f| mean_sharpness_roi(f, 2, 126, 2, 94))
            .collect();
        let best_single_global = individual_global.iter().copied().fold(0.0f32, f32::max);

        for use_pyramid in [true, false] {
            let opts = FocusStackOptions {
                use_pyramid_fusion: use_pyramid,
                ..FocusStackOptions::default()
            };
            let merged = merge_focus_stack(&frames, &opts).expect("focus stack should succeed");
            assert_eq!(merged.width, 128);
            assert_eq!(merged.height, 96);

            let merged_global = mean_sharpness_roi(&merged, 2, 126, 2, 94);
            assert!(
                merged_global > best_single_global * 1.9,
                "pyramid={use_pyramid}: merged global sharpness ({merged_global:.4}) should beat \
                 every single frame (best={best_single_global:.4})"
            );

            // Verify every single depth zone retained sharp contrast simultaneously.
            let zones = [(4, 38, 0), (46, 82, 1), (90, 124, 2)];
            for (x0, x1, sharp_idx) in zones {
                let ref_sharp = mean_sharpness_roi(&frames[sharp_idx], x0, x1, 4, 92);
                let out_sharp = mean_sharpness_roi(&merged, x0, x1, 4, 92);
                assert!(
                    out_sharp > ref_sharp * 0.85,
                    "pyramid={use_pyramid}: zone {sharp_idx} sharpness ({out_sharp:.4}) dropped \
                     too far below in-focus frame ({ref_sharp:.4})"
                );
            }
        }
    }

    #[test]
    fn focus_stack_preserves_hdr_highlights_and_aligns_shifted_frame() {
        let w = 128usize;
        let h = 96usize;

        // Build asymmetric landscape with rich 2D silhouettes crossing the luminance median,
        // plus an HDR specular beacon (> 1.0) on the right and sharp foreground texture on the left.
        let mut sharp_scene = LinearFrame::zeros(w as u32, h as u32);
        for y in 0..h {
            let v = y as f32 / h as f32;
            for x in 0..w {
                let u = x as f32 / w as f32;
                let mut ridge = 0.58 + 0.14 * (u * 5.2 - 0.6).sin() + 0.08 * (u * 11.7 + 1.1).cos()
                    - 0.16 * (-((u - 0.28) / 0.09).powi(2)).exp()
                    - 0.14 * (-((u - 0.76) / 0.07).powi(2)).exp();
                // Tall vertical tower silhouette for strong horizontal alignment lock.
                if (0.42..0.50).contains(&u) {
                    ridge = ridge.min(0.24);
                }

                let mut rgb = if v < ridge {
                    [0.36 + 0.12 * v, 0.34 + 0.12 * v, 0.44 + 0.12 * v]
                } else {
                    let patch = 0.06
                        + 0.07 * (u * 9.0 + v * 11.0).sin().abs()
                        + 0.05 * (u * 15.0 - v * 7.0).cos().abs();
                    [patch * 0.95, patch, patch * 1.06]
                };

                // High-frequency foreground pattern on the left (`x < 64`).
                if (12..52).contains(&x) && (60..88).contains(&y) {
                    let checker = ((x / 2) + (y / 2)) % 2;
                    let delta = if checker == 0 { 0.03 } else { 0.18 };
                    rgb = [delta * 0.95, delta, delta * 1.05];
                }

                // Unbounded HDR highlight (> 1.0) with crisp inner pattern on the right (`x >= 64`).
                let dx = (x as f32) - 96.0;
                let dy = (y as f32) - 28.0;
                let dist = dx.hypot(dy);
                if dist < 10.0 {
                    let ring = if ((x / 2) + (y / 2)).is_multiple_of(2) {
                        3.2
                    } else {
                        1.4
                    };
                    rgb = [ring * 1.05, ring, ring * 0.85];
                }

                sharp_scene.rgb[y * w + x] = rgb;
            }
        }

        let blur_rgb = |src: &LinearFrame| -> Vec<[f32; 3]> {
            let ch = |c: usize| -> Vec<f32> {
                let p: Vec<f32> = src.rgb.iter().map(|px| px[c]).collect();
                let b1 = separable_box_blur(&p, w, h, 4);
                separable_box_blur(&b1, w, h, 4)
            };
            let (r, g, b) = (ch(0), ch(1), ch(2));
            (0..w * h).map(|i| [r[i], g[i], b[i]]).collect()
        };
        let blurred = blur_rgb(&sharp_scene);

        // Frame 0 (reference when 2 frames? ref_idx = 2/2 = 1, so put reference at index 1):
        // Frame 0: sharp HDR highlight on right, blurred left, shifted by (+3, -2) in sensor coords.
        let mut frame0_unshifted = LinearFrame::zeros(w as u32, h as u32);
        let mut frame1_ref = LinearFrame::zeros(w as u32, h as u32);
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if x < 64 {
                    frame1_ref.rgb[i] = sharp_scene.rgb[i];
                    frame0_unshifted.rgb[i] = blurred[i];
                } else {
                    frame1_ref.rgb[i] = blurred[i];
                    frame0_unshifted.rgb[i] = sharp_scene.rgb[i];
                }
            }
        }

        // Shift frame 0's scene content by (+3, -2): pixel `(x, y)` comes from `(x - 3, y + 2)`.
        let shifted_rgb = shift_frame_clamped(&frame0_unshifted.rgb, w, h, -3, 2);
        let frame0_shifted = LinearFrame {
            width: w as u32,
            height: h as u32,
            rgb: shifted_rgb,
        };

        let est = crate::hdr::estimate_mtb_shift(&frame1_ref, &frame0_shifted);
        assert!(
            (est.0 - 3).abs() <= 1 && (est.1 - (-2)).abs() <= 1,
            "expected Ward MTB shift near (3, -2), got {est:?}"
        );

        let merged = merge_focus_stack(
            &[frame0_shifted.clone(), frame1_ref.clone()],
            &FocusStackOptions::default(),
        )
        .expect("aligned HDR focus stack should succeed");

        // HDR highlight (> 1.0) must survive Laplacian pyramid fusion intact.
        let max_hdr_luma = merged
            .rgb
            .iter()
            .map(|&px| rec2020_luminance(px))
            .fold(0.0f32, f32::max);
        assert!(
            max_hdr_luma > 2.2,
            "expected unbounded HDR highlight > 2.2 luminance, got {max_hdr_luma:.3}"
        );

        // Clamp-to-edge alignment must prevent black borders along shifted edges.
        for x in 0..w {
            assert!(
                rec2020_luminance(merged.rgb[x]) > 0.05,
                "top border pixel x={x} should not go black after alignment"
            );
            assert!(
                rec2020_luminance(merged.rgb[(h - 1) * w + x]) > 0.02,
                "bottom border pixel x={x} should not go black after alignment"
            );
        }

        // Both the reference left pattern and the aligned right HDR highlight must be sharp.
        let left_sharp = mean_sharpness_roi(&merged, 14, 50, 62, 86);
        let right_sharp = mean_sharpness_roi(&merged, 84, 108, 16, 40);
        let ref_right_blurred = mean_sharpness_roi(&frame1_ref, 84, 108, 16, 40);
        assert!(
            left_sharp > 0.5,
            "expected sharp foreground on left, got {left_sharp:.4}"
        );
        assert!(
            right_sharp > ref_right_blurred * 1.8,
            "expected aligned right HDR target ({right_sharp:.4}) much sharper than blurred ref ({ref_right_blurred:.4})"
        );

        // Verify DecodedImage wrapper updates metadata cleanly and preserves HDR values.
        let meta = PhotoMetadata {
            display_name: "macro_shot.dng".to_owned(),
            ..Default::default()
        };
        let d0 = frame0_shifted.to_decoded(meta.clone());
        let d1 = frame1_ref.to_decoded(meta);
        let decoded_merged = merge_focus_stack_decoded(&[d0, d1], &FocusStackOptions::default())
            .expect("decoded focus stack should succeed");
        assert_eq!(
            decoded_merged.metadata.decoder_backend,
            "Focus Stack (2 frames)"
        );
        assert_eq!(
            decoded_merged.metadata.display_name,
            "macro_shot_FocusStack"
        );
    }

    #[test]
    fn focus_stack_compensates_focus_breathing_scale_shift() {
        let w = 192usize;
        let h = 144usize;
        let cx = (w - 1) as f32 * 0.5;
        let cy = (h - 1) as f32 * 0.5;
        let breathing_zoom = 1.025f32;

        assert!(
            FocusStackOptions::default().compensate_breathing,
            "compensate_breathing must default to true"
        );

        // Ground-truth all-in-focus scene with radial/angular mid-frequency structure across
        // both center and outer zones plus crisp high-frequency texture in both zones.
        let mut sharp_scene = LinearFrame::zeros(w as u32, h as u32);
        for y in 0..h {
            for x in 0..w {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let r = dx.hypot(dy);
                let theta = dy.atan2(dx);

                // Multi-scale structural features (rings + spokes + landmarks) that survive DoF
                // blur well enough to lock radial magnification cleanly.
                let rings = 0.16 * (r * 0.32).cos();
                let spokes = 0.14 * (theta * 6.0 + r * 0.03).sin() * (r / 20.0).min(1.0);
                let quad_block = if (dx.abs() - 48.0).abs() < 12.0 && (dy.abs() - 32.0).abs() < 10.0
                {
                    0.22
                } else {
                    0.0
                };
                let base = 0.34 + rings + spokes + quad_block;

                // Crisp high-frequency 2x2 texture in both the center zone and outer zone.
                let checker = ((x / 2) + (y / 2)) % 2;
                let fine = if checker == 0 { -0.14 } else { 0.18 };
                let detail_mask = if r < 34.0 || (40.0..66.0).contains(&r) {
                    1.0
                } else {
                    0.25
                };
                let val = (base + fine * detail_mask).max(0.02);
                sharp_scene.rgb[y * w + x] = [val * 1.02, val, val * 0.96];
            }
        }

        let blur_rgb = |src: &LinearFrame| -> Vec<[f32; 3]> {
            let ch = |c: usize| -> Vec<f32> {
                let p: Vec<f32> = src.rgb.iter().map(|px| px[c]).collect();
                let b1 = separable_box_blur(&p, w, h, 4);
                separable_box_blur(&b1, w, h, 4)
            };
            let (r, g, b) = (ch(0), ch(1), ch(2));
            (0..w * h).map(|i| [r[i], g[i], b[i]]).collect()
        };
        let blurred = blur_rgb(&sharp_scene);

        // Frame 0: sharp in the center (`r < 36`), defocused in the outer zone, unzoomed (1.0x).
        // Frame 1 (pre-zoom): defocused in the center, sharp in the outer zone.
        let mut frame0 = LinearFrame::zeros(w as u32, h as u32);
        let mut frame1_unzoomed = LinearFrame::zeros(w as u32, h as u32);
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let r = (x as f32 - cx).hypot(y as f32 - cy);
                if r < 36.0 {
                    frame0.rgb[i] = sharp_scene.rgb[i];
                    frame1_unzoomed.rgb[i] = blurred[i];
                } else {
                    frame0.rgb[i] = blurred[i];
                    frame1_unzoomed.rgb[i] = sharp_scene.rgb[i];
                }
            }
        }

        // Simulate 1.025x lens focus breathing on frame 1: objects expand radially by 1.025x
        // around the image center, so pixel `(x, y)` samples unzoomed coords at `1 / 1.025`.
        let frame1 = LinearFrame {
            width: w as u32,
            height: h as u32,
            rgb: warp_frame_scale_shift_bilinear(
                &frame1_unzoomed.rgb,
                w,
                h,
                0.0,
                0.0,
                1.0 / breathing_zoom,
            ),
        };

        // Ground-truth all-in-focus image in frame 1's (reference) coordinate system.
        let gt_in_ref_geom =
            warp_frame_scale_shift_bilinear(&sharp_scene.rgb, w, h, 0.0, 0.0, 1.0 / breathing_zoom);

        // Verify direct radial scale estimator accuracy in both directions and on unzoomed input.
        let (dw, dh, s0) = downsample_log_luma(&frame0.rgb, w, h, BREATHING_MAX_DIM);
        let (_, _, s1) = downsample_log_luma(&frame1.rgb, w, h, BREATHING_MAX_DIM);
        let (_, _, s1_unzoomed) =
            downsample_log_luma(&frame1_unzoomed.rgb, w, h, BREATHING_MAX_DIM);

        let est_f0_to_f1 = estimate_breathing_scale(&s1, &s0, dw, dh, w, h, (0, 0));
        let expected_inv = 1.0 / breathing_zoom;
        assert!(
            (est_f0_to_f1 - expected_inv).abs() < 0.0025,
            "expected scale aligning frame0->frame1 near {expected_inv:.5}, got {est_f0_to_f1:.5}"
        );

        let est_f1_to_f0 = estimate_breathing_scale(&s0, &s1, dw, dh, w, h, (0, 0));
        assert!(
            (est_f1_to_f0 - breathing_zoom).abs() < 0.0025,
            "expected scale aligning frame1->frame0 near {breathing_zoom:.5}, got {est_f1_to_f0:.5}"
        );

        let est_unzoomed = estimate_breathing_scale(&s1_unzoomed, &s0, dw, dh, w, h, (0, 0));
        assert!(
            (est_unzoomed - 1.0).abs() < 1e-6,
            "unzoomed tripod frames should return exact 1.0 no-op scale, got {est_unzoomed:.5}"
        );

        // Run full focus stack merge with breathing compensation ON (default) vs OFF.
        let merged_comp = merge_focus_stack(
            &[frame0.clone(), frame1.clone()],
            &FocusStackOptions::default(),
        )
        .expect("breathing-compensated focus stack should succeed");

        let merged_nocomp = merge_focus_stack(
            &[frame0.clone(), frame1.clone()],
            &FocusStackOptions {
                compensate_breathing: false,
                ..FocusStackOptions::default()
            },
        )
        .expect("uncompensated focus stack should succeed");

        // 1. Both center and outer zones must be sharp in the compensated fused output.
        let center_sharp = mean_sharpness_roi(&merged_comp, 72, 120, 48, 96);
        let center_ref_blurred = mean_sharpness_roi(&frame1, 72, 120, 48, 96);
        assert!(
            center_sharp > center_ref_blurred * 1.8,
            "compensated center sharpness ({center_sharp:.4}) should strongly beat defocused frame 1 ({center_ref_blurred:.4})"
        );

        let outer_sharp = mean_sharpness_roi(&merged_comp, 24, 56, 48, 96);
        let outer_f0_blurred = mean_sharpness_roi(&frame0, 24, 56, 48, 96);
        assert!(
            outer_sharp > outer_f0_blurred * 1.8,
            "compensated outer sharpness ({outer_sharp:.4}) should strongly beat defocused frame 0 ({outer_f0_blurred:.4})"
        );

        // 2. Compare RMSE against ground truth in the interior (`margin=12` avoids border clamp):
        //    breathing compensation must dramatically suppress ghosting / double-edge error.
        let interior_rmse = |rgb: &[[f32; 3]]| -> f64 {
            let mut sum_sq = 0.0f64;
            let mut count = 0usize;
            for y in 12..(h - 12) {
                for x in 12..(w - 12) {
                    let i = y * w + x;
                    let a = rgb[i];
                    let b = gt_in_ref_geom[i];
                    for c in 0..3 {
                        let d = f64::from(a[c] - b[c]);
                        sum_sq += d * d;
                        count += 1;
                    }
                }
            }
            (sum_sq / count as f64).sqrt()
        };

        let rmse_comp = interior_rmse(&merged_comp.rgb);
        let rmse_nocomp = interior_rmse(&merged_nocomp.rgb);
        assert!(
            rmse_comp < rmse_nocomp * 0.72,
            "breathing compensation should sharply reduce ghosting RMSE vs ground truth \
             (comp={rmse_comp:.4}, nocomp={rmse_nocomp:.4})"
        );
        assert!(
            rmse_comp < 0.075,
            "compensated focus stack should closely match ground truth (rmse={rmse_comp:.4})"
        );
    }

    #[test]
    fn focus_stack_rejects_fewer_than_two_frames_and_dimension_mismatch() {
        let opts = FocusStackOptions::default();

        let err_empty = merge_focus_stack(&[], &opts).unwrap_err();
        assert!(matches!(
            err_empty,
            MergeError::InsufficientFrames {
                required: 2,
                actual: 0
            }
        ));

        let f1 = LinearFrame::zeros(32, 24);
        let err_single = merge_focus_stack(std::slice::from_ref(&f1), &opts).unwrap_err();
        assert!(matches!(
            err_single,
            MergeError::InsufficientFrames {
                required: 2,
                actual: 1
            }
        ));

        let f_diff = LinearFrame::zeros(64, 24);
        let err_dim = merge_focus_stack(&[f1.clone(), f_diff], &opts).unwrap_err();
        assert!(matches!(
            err_dim,
            MergeError::DimensionMismatch {
                index: 1,
                expected_w: 32,
                expected_h: 24,
                got_w: 64,
                got_h: 24
            }
        ));

        let bad_buf = LinearFrame {
            width: 32,
            height: 24,
            rgb: vec![[0.0; 3]; 10],
        };
        let err_buf = merge_focus_stack(&[f1.clone(), bad_buf], &opts).unwrap_err();
        assert!(matches!(
            err_buf,
            MergeError::InvalidPixelBuffer {
                index: 1,
                expected: 768,
                actual: 10
            }
        ));

        let err_owned_empty = merge_focus_stack_owned(Vec::new(), &opts).unwrap_err();
        assert!(matches!(
            err_owned_empty,
            MergeError::InsufficientFrames {
                required: 2,
                actual: 0
            }
        ));

        let err_decoded_owned_single =
            merge_focus_stack_decoded_owned(vec![f1.to_decoded(PhotoMetadata::default())], &opts)
                .unwrap_err();
        assert!(matches!(
            err_decoded_owned_single,
            MergeError::InsufficientFrames {
                required: 2,
                actual: 1
            }
        ));
    }

    #[test]
    fn focus_stack_owned_matches_slice_api_within_1e6() {
        let mut f0 = make_three_zone_focus_bracket(0);
        let f1 = make_three_zone_focus_bracket(1);
        let mut f2 = make_three_zone_focus_bracket(2);
        let w = f1.width as usize;
        let h = f1.height as usize;

        // Apply translation to frame 0 and mild breathing zoom to frame 2 so both warp &
        // shift in-place paths are exercised alongside the unwarped reference frame.
        f0.rgb = shift_frame_clamped(&f0.rgb, w, h, -2, 1);
        f2.rgb = warp_frame_scale_shift_bilinear(&f2.rgb, w, h, 1.0, -1.0, 1.015);
        let frames = vec![f0, f1, f2];

        for use_pyramid in [true, false] {
            for align_frames in [true, false] {
                for smooth_radius in [0, 3] {
                    let opts = FocusStackOptions {
                        align_frames,
                        compensate_breathing: align_frames,
                        smooth_radius,
                        sharpness_power: 3.0,
                        use_pyramid_fusion: use_pyramid,
                    };

                    let from_slice = merge_focus_stack(&frames, &opts)
                        .expect("slice focus stack should succeed");
                    let from_owned = merge_focus_stack_owned(frames.clone(), &opts)
                        .expect("owned focus stack should succeed");

                    assert_eq!(from_slice.width, from_owned.width);
                    assert_eq!(from_slice.height, from_owned.height);
                    assert_eq!(from_slice.rgb.len(), from_owned.rgb.len());

                    let mut max_diff = 0.0f32;
                    for (a, b) in from_slice.rgb.iter().zip(from_owned.rgb.iter()) {
                        for c in 0..3 {
                            max_diff = max_diff.max((a[c] - b[c]).abs());
                        }
                    }
                    assert!(
                        max_diff <= 1e-6,
                        "pyramid={use_pyramid}, align={align_frames}, smooth={smooth_radius}: \
                         owned vs slice max diff {max_diff:.3e} exceeded 1e-6"
                    );
                }
            }
        }

        // Also verify `merge_focus_stack_decoded_owned` matches `merge_focus_stack_decoded`.
        let meta = PhotoMetadata {
            display_name: "stack_frame.arw".to_owned(),
            ..Default::default()
        };
        let decoded_frames: Vec<DecodedImage> =
            frames.iter().map(|f| f.to_decoded(meta.clone())).collect();
        let opts = FocusStackOptions::default();
        let dec_slice = merge_focus_stack_decoded(&decoded_frames, &opts)
            .expect("decoded slice focus stack should succeed");
        let dec_owned = merge_focus_stack_decoded_owned(decoded_frames, &opts)
            .expect("decoded owned focus stack should succeed");

        assert_eq!(dec_slice.width, dec_owned.width);
        assert_eq!(dec_slice.height, dec_owned.height);
        assert_eq!(
            dec_slice.metadata.display_name,
            dec_owned.metadata.display_name
        );
        assert_eq!(
            dec_slice.metadata.decoder_backend,
            dec_owned.metadata.decoder_backend
        );
        match (&dec_slice.pixels, &dec_owned.pixels) {
            (
                rawr_decode::DecodedPixels::LinearRec2020F16 { rgba_f16: a },
                rawr_decode::DecodedPixels::LinearRec2020F16 { rgba_f16: b },
            ) => assert_eq!(a, b),
            _ => panic!("expected LinearRec2020F16 output from decoded focus stack"),
        }
    }
}
