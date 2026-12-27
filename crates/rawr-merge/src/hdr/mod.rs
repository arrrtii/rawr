//! Multi-frame HDR bracket merge with Ward (2003) MTB pyramid alignment,
//! automatic/EXIF exposure-ratio calibration, and deghosted unbounded Linear Rec.2020 fusion.

mod exposure;
mod mtb;
#[cfg(test)]
mod tests;

pub use mtb::{MtbPyramid, estimate_mtb_shift};

use crate::MergeError;
use crate::linear::{LinearFrame, rec2020_luminance};
use exposure::{estimate_exposure_ratios, select_middle_exposure_index};
use rawr_core::PhotoMetadata;
use rawr_decode::DecodedImage;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tracing::{debug, info};

/// Configuration for [`merge_hdr_brackets`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HdrMergeOptions {
    /// Align brackets to the middle reference exposure using Ward (2003) MTB pyramids.
    pub auto_align: bool,
    /// Deghosting strength in `[0.0, 1.0]` (`0.0` disables deghosting).
    pub deghost_strength: f32,
    /// Optional explicit EV offsets per frame (e.g. `Some(vec![-2.0, 0.0, 2.0])`).
    /// When `None`, EXIF exposure parameters or midtone pixel ratios are used.
    pub exposure_offsets_ev: Option<Vec<f32>>,
}

impl Default for HdrMergeOptions {
    fn default() -> Self {
        Self {
            auto_align: true,
            deghost_strength: 0.5,
            exposure_offsets_ev: None,
        }
    }
}

/// Merges 2 or more exposure-bracketed frames into a single unbounded Linear Rec.2020
/// HDR [`DecodedImage`] (`DecodedPixels::LinearRec2020F16`), preserving `> 1.0` highlight headroom.
pub fn merge_hdr_brackets(
    frames: &[DecodedImage],
    options: &HdrMergeOptions,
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

    if let Some(offsets) = &options.exposure_offsets_ev
        && offsets.len() != frames.len()
    {
        return Err(MergeError::InvalidExposureOffsets {
            expected: frames.len(),
            actual: offsets.len(),
        });
    }

    // Step 1: Convert all brackets into Linear Rec.2020.
    let linear_frames: Vec<LinearFrame> = frames
        .iter()
        .enumerate()
        .map(|(idx, img)| LinearFrame::from_decoded_indexed(img, idx))
        .collect::<Result<Vec<_>, _>>()?;
    let metadatas: Vec<PhotoMetadata> = frames.iter().map(|f| f.metadata.clone()).collect();

    merge_hdr_brackets_inner(linear_frames, Some(&metadatas), options)
}

/// Merges 2 or more owned [`LinearFrame`] exposure brackets into a single unbounded
/// Linear Rec.2020 HDR [`DecodedImage`], dropping `frames` cleanly before packing `rgba_f16`
/// to minimize peak memory usage on high-megapixel stacks.
pub fn merge_hdr_brackets_owned(
    frames: Vec<LinearFrame>,
    opts: &HdrMergeOptions,
) -> Result<DecodedImage, MergeError> {
    merge_hdr_brackets_inner(frames, None, opts)
}

fn merge_hdr_brackets_inner(
    linear_frames: Vec<LinearFrame>,
    metadatas: Option<&[PhotoMetadata]>,
    options: &HdrMergeOptions,
) -> Result<DecodedImage, MergeError> {
    let frame_count = linear_frames.len();
    if frame_count < 2 {
        return Err(MergeError::InsufficientFrames {
            required: 2,
            actual: frame_count,
        });
    }

    let ref_w = linear_frames[0].width;
    let ref_h = linear_frames[0].height;
    let expected_pixels = (ref_w as usize).saturating_mul(ref_h as usize);
    for (idx, frame) in linear_frames.iter().enumerate() {
        if frame.width != ref_w || frame.height != ref_h {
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

    if let Some(offsets) = &options.exposure_offsets_ev
        && offsets.len() != frame_count
    {
        return Err(MergeError::InvalidExposureOffsets {
            expected: frame_count,
            actual: offsets.len(),
        });
    }

    let luma_frames: Vec<Vec<f32>> = linear_frames.iter().map(LinearFrame::luminance).collect();

    // Step 2: Select the middle-exposure frame as the alignment and deghosting reference.
    let ref_idx = select_middle_exposure_index(
        metadatas,
        &luma_frames,
        options.exposure_offsets_ev.as_deref(),
    );

    // Step 3: Ward (2003) MTB pyramid alignment relative to `ref_idx`.
    let shifts: Vec<(i32, i32)> = if options.auto_align {
        let ref_pyr = MtbPyramid::from_luma(&luma_frames[ref_idx], ref_w, ref_h);
        (0..frame_count)
            .map(|i| {
                if i == ref_idx {
                    (0, 0)
                } else {
                    let tgt_pyr = MtbPyramid::from_luma(&luma_frames[i], ref_w, ref_h);
                    ref_pyr.align(&tgt_pyr)
                }
            })
            .collect()
    } else {
        vec![(0, 0); frame_count]
    };

    debug!(
        "HDR merge ref_idx={ref_idx}, MTB shifts={shifts:?}, auto_align={}",
        options.auto_align
    );

    // Step 4: Determine relative exposure ratios `k_i` (with `k[ref_idx] == 1.0`).
    let ratios = estimate_exposure_ratios(
        metadatas,
        &luma_frames,
        &shifts,
        ref_idx,
        options.exposure_offsets_ev.as_deref(),
        ref_w,
        ref_h,
    );

    // Release luminance buffers before allocating the full-resolution fused output.
    drop(luma_frames);

    debug!("HDR merge exposure ratios={ratios:?}");

    // Identify darkest (lowest k) and brightest (highest k) brackets for clipped/black fallbacks.
    let mut order_by_k: Vec<usize> = (0..frame_count).collect();
    order_by_k.sort_by(|&a, &b| ratios[a].total_cmp(&ratios[b]));

    // Step 5: Deghosted Linear Rec.2020 radiance fusion.
    let deghost_strength = options.deghost_strength.clamp(0.0, 1.0);
    let w = ref_w as usize;
    let h = ref_h as usize;
    let mut out_rgb = vec![[0.0f32; 3]; w * h];

    out_rgb
        .par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let iy = y as i32;
            for (x, dst) in dst_row.iter_mut().enumerate() {
                let ix = x as i32;
                let ref_rgb = linear_frames[ref_idx].rgb[y * w + x];
                let ref_lum = rec2020_luminance(ref_rgb);
                let ref_max = ref_rgb[0].max(ref_rgb[1]).max(ref_rgb[2]);
                let ref_trust =
                    smoothstep(0.008, 0.03, ref_lum) * (1.0 - smoothstep(0.85, 0.94, ref_max));

                let mut acc = [0.0f32; 3];
                let mut w_sum = 0.0f32;

                for i in 0..frame_count {
                    let (dx, dy) = shifts[i];
                    let sx = ix + dx;
                    let sy = iy + dy;
                    if sx < 0 || sy < 0 || sx >= ref_w as i32 || sy >= ref_h as i32 {
                        continue;
                    }
                    let val = linear_frames[i].rgb[(sy as usize) * w + (sx as usize)];
                    let k = ratios[i];
                    let rad = [val[0] / k, val[1] / k, val[2] / k];

                    let mut weight = sensor_reliability_weight(val);
                    if weight <= 0.0 {
                        continue;
                    }

                    // Favor higher-exposure (higher SNR) frames slightly in linear light when
                    // unclipped, while keeping well-balanced multi-bracket fusion.
                    weight *= k.sqrt().clamp(0.35, 3.0);

                    if deghost_strength > 0.0 && i != ref_idx && ref_trust > 0.0 {
                        let ghost_w = deghost_weight(rad, ref_rgb, ref_trust, deghost_strength);
                        weight *= ghost_w;
                    }

                    acc[0] += weight * rad[0];
                    acc[1] += weight * rad[1];
                    acc[2] += weight * rad[2];
                    w_sum += weight;
                }

                if w_sum > 1e-6 {
                    let inv = 1.0 / w_sum;
                    *dst = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
                } else {
                    // Fallback when all valid brackets are clipped (>0.96) or dead black (<0.002):
                    // pick darkest valid bracket if reference is bright/clipped, otherwise brightest valid.
                    *dst = fallback_pixel(
                        &linear_frames,
                        &shifts,
                        &ratios,
                        &order_by_k,
                        ref_idx,
                        ix,
                        iy,
                        ref_w as i32,
                        ref_h as i32,
                        ref_max >= 0.5,
                    );
                }
            }
        });

    // Drop input linear frames before packing `rgba_f16` so peak RAM does not hold both
    // the full input bracket stack and the final half-float output buffer simultaneously.
    drop(linear_frames);

    let merged = LinearFrame {
        width: ref_w,
        height: ref_h,
        rgb: out_rgb,
    };

    let mut meta = metadatas
        .and_then(|m| m.get(ref_idx))
        .cloned()
        .unwrap_or_else(|| PhotoMetadata {
            display_name: "HDR".to_owned(),
            width: ref_w,
            height: ref_h,
            ..Default::default()
        });
    meta.display_name = format!(
        "{}_HDR",
        meta.display_name
            .rsplit_once('.')
            .map_or(meta.display_name.as_str(), |(stem, _)| stem)
    );
    meta.decoder_backend = format!("rawr-merge-hdr ({frame_count} frames)");

    info!(
        "Merged {} HDR brackets ({}x{}, ref={}, auto_align={}, deghost={:.2})",
        frame_count, ref_w, ref_h, ref_idx, options.auto_align, deghost_strength
    );

    Ok(merged.to_decoded(meta))
}

/// Bell-shaped sensor reliability curve penalizing clipped highlights (`> 0.92`)
/// and noisy deep shadows (`< 0.02`).
#[inline]
fn sensor_reliability_weight(rgb: [f32; 3]) -> f32 {
    let max_c = rgb[0].max(rgb[1]).max(rgb[2]);
    let lum = rec2020_luminance(rgb);

    if max_c >= 0.97 || lum <= 1e-4 {
        return 0.0;
    }

    let shadow_w = smoothstep(0.002, 0.035, lum);
    let highlight_w = 1.0 - smoothstep(0.84, 0.96, max_c);
    // Gentle Gaussian bell peaking around mid-tones (`0.42`).
    let z = (lum.clamp(0.0, 1.0) - 0.42) / 0.48;
    let bell = 0.25 + 0.75 * (-z * z).exp();

    shadow_w * highlight_w * bell
}

#[inline]
fn deghost_weight(rad: [f32; 3], ref_rgb: [f32; 3], ref_trust: f32, strength: f32) -> f32 {
    let eps = 0.01f32;
    let mut max_ev_diff = 0.0f32;
    for c in 0..3 {
        let ev = ((rad[c] + eps) / (ref_rgb[c] + eps)).log2().abs();
        if ev > max_ev_diff {
            max_ev_diff = ev;
        }
    }

    // Small deadzone (`0.15 EV`) preserves multi-frame noise reduction on static pixels.
    let excess = (max_ev_diff - 0.15).max(0.0);
    if excess <= 0.0 {
        return 1.0;
    }

    let sharpness = 1.5 + 4.5 * strength;
    let x = excess * sharpness;
    let decay = (-x * x).exp();
    1.0 - ref_trust * (1.0 - decay)
}

#[allow(clippy::too_many_arguments)]
fn fallback_pixel(
    frames: &[LinearFrame],
    shifts: &[(i32, i32)],
    ratios: &[f32],
    order_by_k: &[usize],
    ref_idx: usize,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    prefer_darkest: bool,
) -> [f32; 3] {
    let len = order_by_k.len();
    for step in 0..len {
        let idx = if prefer_darkest {
            order_by_k[step]
        } else {
            order_by_k[len - 1 - step]
        };
        let (dx, dy) = shifts[idx];
        let sx = x + dx;
        let sy = y + dy;
        if sx >= 0 && sy >= 0 && sx < w && sy < h {
            let val = frames[idx].rgb[(sy as usize) * (w as usize) + (sx as usize)];
            let k = ratios[idx];
            return [val[0] / k, val[1] / k, val[2] / k];
        }
    }

    frames[ref_idx].rgb[(y as usize) * (w as usize) + (x as usize)]
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
