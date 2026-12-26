//! Multi-frame HDR bracket merge with Ward (2003) MTB pyramid alignment,
//! automatic/EXIF exposure-ratio calibration, and deghosted unbounded Linear Rec.2020 fusion.

use crate::MergeError;
use crate::linear::{LinearFrame, rec2020_luminance};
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

/// Reusable Ward (2003) luminance pyramid for Median Threshold Bitmap (MTB) alignment.
///
/// Building the reference pyramid once via [`MtbPyramid::from_frame`] avoids rebuilding it
/// for every bracket or focus-stack slice.
pub struct MtbPyramid {
    levels: Vec<LumaLevel>,
}

impl MtbPyramid {
    /// Builds a reusable MTB luminance pyramid from a [`LinearFrame`].
    pub fn from_frame(frame: &LinearFrame) -> Self {
        let luma = frame.luminance();
        Self::from_luma(&luma, frame.width, frame.height)
    }

    /// Builds a reusable MTB luminance pyramid from a precomputed luminance plane.
    pub fn from_luma(luma: &[f32], width: u32, height: u32) -> Self {
        let max_levels = mtb_pyramid_levels(width, height);
        Self {
            levels: build_luma_pyramid(luma, width, height, max_levels),
        }
    }

    /// Returns the number of pyramid levels in this pyramid.
    pub fn levels(&self) -> usize {
        self.levels.len()
    }

    /// Estimates the integer pixel shift `(dx, dy)` aligning `target` onto `self`.
    pub fn align(&self, target: &Self) -> (i32, i32) {
        align_mtb_pyramids(&self.levels, &target.levels)
    }
}

/// Estimates the integer pixel shift `(dx, dy)` between two frames using
/// Greg Ward's (2003) dynamic-depth (4–6 level) Median Threshold Bitmap (MTB) image pyramid.
///
/// Sign convention: `target(x + dx, y + dy)` aligns with `reference(x, y)`.
/// Equivalently, if the scene content in `target` was shifted by `(+dx, +dy)` relative
/// to `reference`, this function returns `(+dx, +dy)`.
pub fn estimate_mtb_shift(reference: &LinearFrame, target: &LinearFrame) -> (i32, i32) {
    if reference.width != target.width
        || reference.height != target.height
        || reference.width == 0
        || reference.height == 0
    {
        return (0, 0);
    }
    let ref_pyr = MtbPyramid::from_frame(reference);
    let tgt_pyr = MtbPyramid::from_frame(target);
    ref_pyr.align(&tgt_pyr)
}

#[inline]
fn mtb_pyramid_levels(width: u32, height: u32) -> usize {
    let long_edge = width.max(height);
    if long_edge >= 6000 {
        6
    } else if long_edge >= 3000 {
        5
    } else {
        4
    }
}

struct LumaLevel {
    width: usize,
    height: usize,
    data: Vec<f32>,
}

struct MtbBitmaps {
    width: usize,
    height: usize,
    /// `1` where pixel luminance > median, `0` otherwise.
    tb: Vec<u8>,
    /// `1` where pixel is well separated from the median (included in XOR error), `0` if excluded.
    eb: Vec<u8>,
}

fn build_luma_pyramid(luma: &[f32], width: u32, height: u32, max_levels: usize) -> Vec<LumaLevel> {
    let mut levels = Vec::with_capacity(max_levels);
    levels.push(LumaLevel {
        width: width as usize,
        height: height as usize,
        data: luma.to_vec(),
    });

    while levels.len() < max_levels {
        let prev = levels.last().expect("pyramid has at least level 0");
        let nw = prev.width / 2;
        let nh = prev.height / 2;
        if nw < 8 || nh < 8 {
            break;
        }
        let mut next = vec![0.0f32; nw * nh];
        next.par_chunks_exact_mut(nw)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let r0 = (2 * y) * prev.width;
                let r1 = (2 * y + 1) * prev.width;
                for (x, dst) in dst_row.iter_mut().enumerate() {
                    let x0 = 2 * x;
                    *dst = 0.25
                        * (prev.data[r0 + x0]
                            + prev.data[r0 + x0 + 1]
                            + prev.data[r1 + x0]
                            + prev.data[r1 + x0 + 1]);
                }
            });
        levels.push(LumaLevel {
            width: nw,
            height: nh,
            data: next,
        });
    }

    levels
}

/// Selects a shared quantile `q` (defaulting to `0.5` for standard Ward MTB) that
/// lies strictly inside the unclipped, non-zero intensity range of BOTH frames so
/// extreme ±3 EV brackets trace the exact same iso-luminance contour.
fn select_common_mtb_quantile(ref_level: &LumaLevel, tgt_level: &LumaLevel) -> f32 {
    let bounds = |data: &[f32]| -> (f32, f32) {
        if data.is_empty() {
            return (0.0, 1.0);
        }
        let step = (data.len() / 65_536).max(1);
        let mut zeros = 0usize;
        let mut clipped = 0usize;
        let mut total = 0usize;
        for &v in data.iter().step_by(step) {
            if v <= 1e-4 {
                zeros += 1;
            } else if v >= 0.95 {
                clipped += 1;
            }
            total += 1;
        }
        let n = total.max(1) as f32;
        (zeros as f32 / n, 1.0 - clipped as f32 / n)
    };

    let (r_lo, r_hi) = bounds(&ref_level.data);
    let (t_lo, t_hi) = bounds(&tgt_level.data);
    let q_lo = r_lo.max(t_lo);
    let q_hi = r_hi.min(t_hi);

    if q_hi > q_lo + 0.16 {
        0.5f32.clamp(q_lo + 0.08, q_hi - 0.08)
    } else if q_hi > q_lo + 0.04 {
        (0.5 * (q_lo + q_hi)).clamp(0.05, 0.95)
    } else {
        0.5
    }
}

/// Fast quantile estimator using a bounded `<= 65,536`-sample strided pass instead of
/// cloning and sorting tens of millions of floats on a single thread.
fn estimate_luma_quantile(data: &[f32], quantile: f32) -> f32 {
    let n = data.len();
    if n == 0 {
        return 0.0;
    }
    const MAX_QUANTILE_SAMPLES: usize = 65_536;
    let step = (n / MAX_QUANTILE_SAMPLES).max(1);
    let mut sample: Vec<f32> = if step == 1 {
        data.to_vec()
    } else {
        data.iter().step_by(step).copied().collect()
    };
    let m = sample.len();
    let idx = ((quantile.clamp(0.02, 0.98) * (m - 1) as f32).round() as usize).min(m - 1);
    let (_, threshold_ref, _) = sample.select_nth_unstable_by(idx, f32::total_cmp);
    *threshold_ref
}

fn build_mtb(level: &LumaLevel, quantile: f32) -> MtbBitmaps {
    let n = level.data.len();
    if n == 0 {
        return MtbBitmaps {
            width: level.width,
            height: level.height,
            tb: Vec::new(),
            eb: Vec::new(),
        };
    }

    let threshold = estimate_luma_quantile(&level.data, quantile);

    let log_thr = (threshold + 1e-5).log2();
    let mut tb = vec![0u8; n];
    let mut eb = vec![0u8; n];

    let excl_ev = 0.08f32;
    let included: usize = tb
        .par_iter_mut()
        .zip(eb.par_iter_mut())
        .zip(level.data.par_iter())
        .map(|((dst_tb, dst_eb), &v)| {
            *dst_tb = u8::from(v > threshold);
            let dist = ((v + 1e-5).log2() - log_thr).abs();
            let keep = dist > excl_ev;
            *dst_eb = u8::from(keep);
            usize::from(keep)
        })
        .sum();

    // If the scene is very low contrast and too many pixels were excluded, tighten tolerance.
    if included * 10 < n {
        eb.par_iter_mut()
            .zip(level.data.par_iter())
            .for_each(|(dst_eb, &v)| {
                let dist = ((v + 1e-5).log2() - log_thr).abs();
                *dst_eb = u8::from(dist > 0.015);
            });
    }

    MtbBitmaps {
        width: level.width,
        height: level.height,
        tb,
        eb,
    }
}

fn align_mtb_pyramids(ref_pyr: &[LumaLevel], tgt_pyr: &[LumaLevel]) -> (i32, i32) {
    let num_levels = ref_pyr.len().min(tgt_pyr.len());
    if num_levels == 0 {
        return (0, 0);
    }

    let mut shift_x = 0i32;
    let mut shift_y = 0i32;

    for lvl in (0..num_levels).rev() {
        let q = select_common_mtb_quantile(&ref_pyr[lvl], &tgt_pyr[lvl]);
        let ref_mtb = build_mtb(&ref_pyr[lvl], q);
        let tgt_mtb = build_mtb(&tgt_pyr[lvl], q);

        // Double accumulated shift when descending from a coarser level.
        if lvl + 1 < num_levels {
            shift_x *= 2;
            shift_y *= 2;
        }

        // Allow wider search at the coarsest level:
        // 4 levels (radius 2) -> ±23 px, 5 levels -> ±47 px, 6 levels (radius 3) -> ±127 px.
        let radius = if lvl + 1 == num_levels {
            if num_levels >= 6 { 3 } else { 2 }
        } else {
            1
        };
        let max_sx = ((ref_mtb.width as i32) / 4).max(1);
        let max_sy = ((ref_mtb.height as i32) / 4).max(1);

        let mut best_err = f64::INFINITY;
        let mut best_dx = shift_x;
        let mut best_dy = shift_y;

        for dy in -radius..=radius {
            let cy = (shift_y + dy).clamp(-max_sy, max_sy);
            for dx in -radius..=radius {
                let cx = (shift_x + dx).clamp(-max_sx, max_sx);
                let err = mtb_xor_error(&ref_mtb, &tgt_mtb, cx, cy);
                if err < best_err
                    || ((err - best_err).abs() < 1e-12
                        && (cx * cx + cy * cy) < (best_dx * best_dx + best_dy * best_dy))
                {
                    best_err = err;
                    best_dx = cx;
                    best_dy = cy;
                }
            }
        }

        shift_x = best_dx;
        shift_y = best_dy;
    }

    (shift_x, shift_y)
}

fn mtb_xor_error(reference: &MtbBitmaps, target: &MtbBitmaps, dx: i32, dy: i32) -> f64 {
    let w = reference.width as i32;
    let h = reference.height as i32;

    let x_start = (-dx).max(0);
    let x_end = (w - dx).min(w);
    let y_start = (-dy).max(0);
    let y_end = (h - dy).min(h);

    if x_start >= x_end || y_start >= y_end {
        return 1.0;
    }

    let width = reference.width;
    let (mismatch, valid): (u64, u64) = (y_start..y_end)
        .into_par_iter()
        .map(|y| {
            let r_row = (y as usize) * width;
            let t_row = ((y + dy) as usize) * width;
            let mut row_mis = 0u64;
            let mut row_val = 0u64;
            for x in x_start..x_end {
                let ri = r_row + (x as usize);
                let ti = t_row + ((x + dx) as usize);
                let mask = reference.eb[ri] & target.eb[ti];
                row_val += u64::from(mask);
                row_mis += u64::from((reference.tb[ri] ^ target.tb[ti]) & mask);
            }
            (row_mis, row_val)
        })
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));

    if valid == 0 {
        1.0
    } else {
        (mismatch as f64) / (valid as f64)
    }
}

fn select_middle_exposure_index(
    metadatas: Option<&[PhotoMetadata]>,
    lumas: &[Vec<f32>],
    offsets_ev: Option<&[f32]>,
) -> usize {
    let scores: Vec<f32> = if let Some(ev) = offsets_ev {
        ev.to_vec()
    } else if let Some(exif_ev) = metadatas.and_then(extract_exif_relative_exposures) {
        exif_ev
    } else {
        lumas
            .iter()
            .map(|l| {
                if l.is_empty() {
                    0.0
                } else {
                    let sum: f64 = l.iter().map(|&v| f64::from(v)).sum();
                    (sum / l.len() as f64) as f32
                }
            })
            .collect()
    };

    let mut indices: Vec<usize> = (0..lumas.len()).collect();
    indices.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    indices[indices.len() / 2]
}

fn estimate_exposure_ratios(
    metadatas: Option<&[PhotoMetadata]>,
    lumas: &[Vec<f32>],
    shifts: &[(i32, i32)],
    ref_idx: usize,
    offsets_ev: Option<&[f32]>,
    width: u32,
    height: u32,
) -> Vec<f32> {
    if let Some(ev) = offsets_ev {
        let ref_ev = ev[ref_idx];
        return ev.iter().map(|&e| 2.0f32.powf(e - ref_ev)).collect();
    }

    if let Some(exif_exp) = metadatas.and_then(extract_exif_relative_exposures) {
        let ref_e = exif_exp[ref_idx].max(1e-9);
        let ratios: Vec<f32> = exif_exp.iter().map(|&e| e / ref_e).collect();
        // Only trust EXIF ratios if they actually differ across brackets (synthetic/stripped
        // files may share identical placeholder EXIF while differing in pixel brightness).
        let has_exif_spread = ratios.iter().any(|&r| r.log2().abs() > 0.05);
        if has_exif_spread {
            return ratios;
        }
    }

    let mut ratios = vec![1.0f32; lumas.len()];
    for i in 0..lumas.len() {
        if i == ref_idx {
            continue;
        }
        ratios[i] =
            estimate_pair_exposure_ratio(&lumas[ref_idx], &lumas[i], shifts[i], width, height);
    }
    ratios
}

#[inline]
fn exposure_sample_stride(ov_w: i32, ov_h: i32) -> i32 {
    let area = (ov_w.max(0) as i64) * (ov_h.max(0) as i64);
    (((area as f64) / 65_536.0).sqrt().round() as i32).max(1)
}

fn estimate_pair_exposure_ratio(
    ref_luma: &[f32],
    tgt_luma: &[f32],
    shift: (i32, i32),
    width: u32,
    height: u32,
) -> f32 {
    let w = width as i32;
    let h = height as i32;
    let (dx, dy) = shift;

    let x_start = (-dx).max(0);
    let x_end = (w - dx).min(w);
    let y_start = (-dy).max(0);
    let y_end = (h - dy).min(h);

    if x_start >= x_end || y_start >= y_end {
        return 1.0;
    }

    let collect_ratios = |lo: f32, hi: f32| -> Vec<f32> {
        let stride = exposure_sample_stride(x_end - x_start, y_end - y_start);
        let mut samples = Vec::new();
        let uw = width as usize;
        let mut y = y_start;
        while y < y_end {
            let r_row = (y as usize) * uw;
            let t_row = ((y + dy) as usize) * uw;
            let mut x = x_start;
            while x < x_end {
                let rv = ref_luma[r_row + (x as usize)];
                let tv = tgt_luma[t_row + ((x + dx) as usize)];
                if rv >= lo && rv <= hi && tv >= lo && tv <= hi {
                    samples.push(tv / rv);
                }
                x += stride;
            }
            y += stride;
        }
        samples
    };

    // Primary window: well-exposed midtones `0.05..0.80`.
    let mut samples = collect_ratios(0.05, 0.80);
    if samples.len() < 32 {
        // Fallback widened window for extreme ±4 EV brackets.
        samples = collect_ratios(0.01, 0.92);
    }

    if samples.is_empty() {
        // Last-resort mean ratio.
        let r_mean: f64 =
            ref_luma.iter().map(|&v| f64::from(v)).sum::<f64>() / (ref_luma.len().max(1) as f64);
        let t_mean: f64 =
            tgt_luma.iter().map(|&v| f64::from(v)).sum::<f64>() / (tgt_luma.len().max(1) as f64);
        if r_mean > 1e-6 && t_mean > 1e-6 {
            return ((t_mean / r_mean) as f32).clamp(1e-3, 1e3);
        }
        return 1.0;
    }

    let mid = samples.len() / 2;
    let (_, med, _) = samples.select_nth_unstable_by(mid, f32::total_cmp);
    med.clamp(1e-3, 1e3)
}

fn extract_exif_relative_exposures(metadatas: &[PhotoMetadata]) -> Option<Vec<f32>> {
    let mut values = Vec::with_capacity(metadatas.len());
    let all_have_aperture = metadatas.iter().all(|m| m.aperture.is_some());
    let all_have_iso = metadatas.iter().all(|m| m.iso.is_some());

    for meta in metadatas {
        let shutter = meta
            .shutter_speed
            .as_deref()
            .and_then(parse_shutter_seconds)?;
        let iso = if all_have_iso {
            meta.iso.unwrap_or(100).max(1) as f32
        } else {
            100.0
        };
        let aperture = if all_have_aperture {
            meta.aperture.unwrap_or(2.8).max(0.5)
        } else {
            2.8
        };
        let exposure = shutter * (iso / 100.0) / (aperture * aperture);
        if !exposure.is_finite() || exposure <= 0.0 {
            return None;
        }
        values.push(exposure);
    }

    Some(values)
}

fn parse_shutter_seconds(raw: &str) -> Option<f32> {
    let s = raw.trim().trim_end_matches('s').trim();
    if let Some((num, den)) = s.split_once('/') {
        let n: f32 = num.trim().parse().ok()?;
        let d: f32 = den.trim().parse().ok()?;
        if d > 0.0 && n > 0.0 {
            Some(n / d)
        } else {
            None
        }
    } else {
        let v: f32 = s.parse().ok()?;
        if v > 0.0 { Some(v) } else { None }
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use rawr_decode::generate_synthetic_bayer_raw;

    /// Generates a rich synthetic unbounded HDR Linear Rec.2020 landscape scene with:
    /// - Asymmetric mountain ridges, architectural tower & horizon silhouette crossing the median
    /// - High-dynamic-range specular sun (`~3.0` radiance, clipped at 0 EV)
    /// - Deep shadow checkerboard detail (`0.006` vs `0.015`) in the foreground
    fn make_synthetic_hdr_scene(w: u32, h: u32) -> LinearFrame {
        let mut frame = LinearFrame::zeros(w, h);
        for y in 0..h {
            let v = y as f32 / h as f32;
            for x in 0..w {
                let u = x as f32 / w as f32;

                // Non-periodic mountain horizon + tall lighthouse/tower silhouette
                let mut ridge = 0.42 + 0.14 * (u * 5.2 - 0.6).sin() + 0.08 * (u * 11.7 + 1.1).cos()
                    - 0.16 * (-((u - 0.28) / 0.09).powi(2)).exp()
                    - 0.12 * (-((u - 0.76) / 0.06).powi(2)).exp();
                if (0.43..0.48).contains(&u) {
                    ridge = ridge.min(0.24);
                }

                let rgb = if v > 0.74 {
                    // Deep shadow foreground with fine checkerboard detail (`0.006` vs `0.015`)
                    let checker = ((x / 8) + (y / 8)) % 2;
                    let l = if checker == 0 { 0.006 } else { 0.015 };
                    [l * 0.9, l, l * 1.1]
                } else if v < ridge {
                    // Bright HDR sky with specular sun (> 1.0 radiance) + soft cloud bands
                    let dx = u - 0.62;
                    let dy = v - 0.18;
                    let dist = (dx * dx + dy * dy).sqrt();
                    let sun = (-dist * dist * 160.0).exp() * 2.85;
                    let cloud = 0.08 * (u * 7.5 + v * 4.0).sin().max(0.0);
                    let base = 0.28 + 0.18 * v + cloud;
                    [
                        base * 1.05 + sun * 1.1,
                        base * 0.95 + sun * 0.95,
                        base * 1.15 + sun * 0.7,
                    ]
                } else {
                    // Midtone/shadow terrain with lit windows & rocky patches
                    let patch = 0.05
                        + 0.08 * (u * 9.0 + v * 13.0).sin().abs()
                        + 0.04 * (u * 17.0 - v * 7.0).cos().abs();
                    // Bright lit window inside the tower silhouette
                    let in_window = (0.445..0.468).contains(&u) && (0.32..0.39).contains(&v);
                    if in_window {
                        [0.45, 0.42, 0.36]
                    } else {
                        [patch * 0.95, patch, patch * 1.08]
                    }
                };

                frame.rgb[(y * w + x) as usize] = rgb;
            }
        }
        frame
    }

    /// Simulates capturing an exposure bracket shifted by `(shift_x, shift_y)` pixels
    /// with sensor clipping at `1.0` and realistic 10-bit shadow quantization noise floor.
    fn capture_bracket(
        scene: &LinearFrame,
        ev: f32,
        shift_x: i32,
        shift_y: i32,
        quantize_shadows: bool,
    ) -> DecodedImage {
        let w = scene.width;
        let h = scene.height;
        let gain = 2.0f32.powf(ev);
        let mut frame = LinearFrame::zeros(w, h);

        for y in 0..h {
            for x in 0..w {
                // Content shifted by `(shift_x, shift_y)` -> `frame(x, y) = scene(x - shift_x, y - shift_y)`
                // so `frame(x + shift_x, y + shift_y) == scene(x, y)`.
                let sx = (x as i32 - shift_x).clamp(0, (w - 1) as i32) as u32;
                let sy = (y as i32 - shift_y).clamp(0, (h - 1) as i32) as u32;
                let src = scene.get(sx, sy);
                let mut px = [
                    (src[0] * gain).clamp(0.0, 1.0),
                    (src[1] * gain).clamp(0.0, 1.0),
                    (src[2] * gain).clamp(0.0, 1.0),
                ];
                if quantize_shadows {
                    // Coarse sensor readout floor that crushes shadows below 0.01 in dark frames.
                    for ch in &mut px {
                        *ch = (*ch * 128.0).floor() / 128.0;
                    }
                }
                frame.rgb[(y * w + x) as usize] = px;
            }
        }

        let meta = PhotoMetadata {
            display_name: format!("bracket_{ev:+.1}EV.raw"),
            width: w,
            height: h,
            ..Default::default()
        };
        frame.to_decoded(meta)
    }

    #[test]
    fn hdr_mtb_alignment_recovers_pixel_shift_across_ev_brackets() {
        let w = 192;
        let h = 144;
        let scene = make_synthetic_hdr_scene(w, h);

        // -2 EV shifted by (6, -4), 0 EV reference at (0, 0), +2 EV shifted by (-5, 3)
        let b_dark = capture_bracket(&scene, -2.0, 6, -4, true);
        let b_mid = capture_bracket(&scene, 0.0, 0, 0, true);
        let b_bright = capture_bracket(&scene, 2.0, -5, 3, true);

        let lin_dark = LinearFrame::from_decoded(&b_dark).unwrap();
        let lin_mid = LinearFrame::from_decoded(&b_mid).unwrap();
        let lin_bright = LinearFrame::from_decoded(&b_bright).unwrap();

        let (dx_dark, dy_dark) = estimate_mtb_shift(&lin_mid, &lin_dark);
        let (dx_bright, dy_bright) = estimate_mtb_shift(&lin_mid, &lin_bright);

        assert!(
            (dx_dark - 6).abs() <= 1 && (dy_dark - (-4)).abs() <= 1,
            "expected MTB shift near (6, -4) for -2 EV bracket, got ({dx_dark}, {dy_dark})"
        );
        assert!(
            (dx_bright - (-5)).abs() <= 1 && (dy_bright - 3).abs() <= 1,
            "expected MTB shift near (-5, 3) for +2 EV bracket, got ({dx_bright}, {dy_bright})"
        );

        let merged_img =
            merge_hdr_brackets(&[b_dark, b_mid, b_bright], &HdrMergeOptions::default()).unwrap();
        let merged = LinearFrame::from_decoded(&merged_img).unwrap();

        // 1. Verify clipped HDR sun peak (> 1.0 radiance) is cleanly recovered from -2 EV bracket!
        let sun_x = (w as f32 * 0.62) as u32;
        let sun_y = (h as f32 * 0.18) as u32;
        let true_sun = scene.get(sun_x, sun_y);
        let merged_sun = merged.get(sun_x, sun_y);
        let mid_sun = lin_mid.get(sun_x, sun_y);

        assert!(
            mid_sun[0] <= 1.01,
            "0 EV reference sun should be clipped at 1.0, got {mid_sun:?}"
        );
        assert!(
            merged_sun[0] > 2.2,
            "merged HDR sun should preserve >2.2 unbounded headroom, got {merged_sun:?} (true {true_sun:?})"
        );
        assert!(
            (merged_sun[0] - true_sun[0]).abs() < 0.25,
            "merged HDR sun radiance {merged_sun:?} should closely match true {true_sun:?}"
        );

        // 2. Verify deep shadow checkerboard detail is recovered from +2 EV bracket
        // (0 EV quantized 0.006 -> 0.0 and 0.015 -> 0.0078; +2 EV resolves both cleanly).
        let mut dark_sq_sum = 0.0f32;
        let mut dark_sq_cnt = 0;
        let mut light_sq_sum = 0.0f32;
        let mut light_sq_cnt = 0;
        for y in (h * 3 / 4)..(h - 10) {
            for x in 12..(w - 12) {
                let checker = ((x / 8) + (y / 8)) % 2;
                let lum = rec2020_luminance(merged.get(x, y));
                if checker == 0 {
                    dark_sq_sum += lum;
                    dark_sq_cnt += 1;
                } else {
                    light_sq_sum += lum;
                    light_sq_cnt += 1;
                }
            }
        }
        let dark_avg = dark_sq_sum / dark_sq_cnt as f32;
        let light_avg = light_sq_sum / light_sq_cnt as f32;
        assert!(
            light_avg > dark_avg * 1.8 && dark_avg > 0.003,
            "shadow checkerboard detail should be recovered: dark={dark_avg:.5}, light={light_avg:.5}"
        );

        // 3. Also confirm MTB tracks across extreme ±3 EV brackets.
        let b_minus3 = capture_bracket(&scene, -3.0, 6, -4, false);
        let b_plus3 = capture_bracket(&scene, 3.0, -4, 5, false);
        let lin_m3 = LinearFrame::from_decoded(&b_minus3).unwrap();
        let lin_p3 = LinearFrame::from_decoded(&b_plus3).unwrap();
        let (dx_m3, dy_m3) = estimate_mtb_shift(&lin_mid, &lin_m3);
        let (dx_p3, dy_p3) = estimate_mtb_shift(&lin_mid, &lin_p3);
        assert!(
            (dx_m3 - 6).abs() <= 1 && (dy_m3 - (-4)).abs() <= 1,
            "expected -3 EV MTB shift near (6, -4), got ({dx_m3}, {dy_m3})"
        );
        assert!(
            (dx_p3 - (-4)).abs() <= 1 && (dy_p3 - 5).abs() <= 1,
            "expected +3 EV MTB shift near (-4, 5), got ({dx_p3}, {dy_p3})"
        );
    }

    #[test]
    fn hdr_uses_exif_exposure_metadata_when_available() {
        let scene = make_synthetic_hdr_scene(96, 72);
        let mut b_dark = capture_bracket(&scene, -2.0, 0, 0, false);
        let mut b_mid = capture_bracket(&scene, 0.0, 0, 0, false);
        let mut b_bright = capture_bracket(&scene, 2.0, 0, 0, false);

        b_dark.metadata.shutter_speed = Some("1/1000s".to_owned());
        b_dark.metadata.aperture = Some(2.8);
        b_dark.metadata.iso = Some(100);

        b_mid.metadata.shutter_speed = Some("1/250s".to_owned());
        b_mid.metadata.aperture = Some(2.8);
        b_mid.metadata.iso = Some(100);

        b_bright.metadata.shutter_speed = Some("1/62.5s".to_owned());
        b_bright.metadata.aperture = Some(2.8);
        b_bright.metadata.iso = Some(100);

        let merged =
            merge_hdr_brackets(&[b_dark, b_mid, b_bright], &HdrMergeOptions::default()).unwrap();
        let lin = LinearFrame::from_decoded(&merged).unwrap();
        let sun = lin.get((96.0 * 0.62) as u32, (72.0 * 0.18) as u32);
        assert!(
            sun[0] > 2.2,
            "EXIF-calibrated HDR sun should exceed 2.2, got {sun:?}"
        );
    }

    #[test]
    fn hdr_deghosting_suppresses_moving_object() {
        let w = 128;
        let h = 96;
        let scene = make_synthetic_hdr_scene(w, h);

        let b_dark = capture_bracket(&scene, -2.0, 0, 0, false);
        let b_mid = capture_bracket(&scene, 0.0, 0, 0, false);
        let mut b_bright_lin =
            LinearFrame::from_decoded(&capture_bracket(&scene, 2.0, 0, 0, false)).unwrap();

        // Inject a bright moving outlier in the +2 EV bracket inside a well-exposed midtone box.
        let box_x = 40..64;
        let box_y = 40..56;
        for y in box_y.clone() {
            for x in box_x.clone() {
                b_bright_lin.rgb[(y * w + x) as usize] = [0.90, 0.88, 0.85];
            }
        }
        let b_bright = b_bright_lin.to_decoded(PhotoMetadata {
            display_name: "bright_ghost.raw".to_owned(),
            ..Default::default()
        });

        let no_deghost = merge_hdr_brackets(
            &[b_dark.clone(), b_mid.clone(), b_bright.clone()],
            &HdrMergeOptions {
                auto_align: false,
                deghost_strength: 0.0,
                exposure_offsets_ev: Some(vec![-2.0, 0.0, 2.0]),
            },
        )
        .unwrap();
        let with_deghost = merge_hdr_brackets(
            &[b_dark, b_mid.clone(), b_bright],
            &HdrMergeOptions {
                auto_align: false,
                deghost_strength: 0.8,
                exposure_offsets_ev: Some(vec![-2.0, 0.0, 2.0]),
            },
        )
        .unwrap();

        let lin_ref = LinearFrame::from_decoded(&b_mid).unwrap();
        let lin_no = LinearFrame::from_decoded(&no_deghost).unwrap();
        let lin_yes = LinearFrame::from_decoded(&with_deghost).unwrap();

        // Measure mean error vs reference inside the ghosted region where reference is ~0.14.
        let mut err_no = 0.0f32;
        let mut err_yes = 0.0f32;
        let mut count = 0usize;
        for y in box_y {
            for x in box_x.clone() {
                let r = rec2020_luminance(lin_ref.get(x, y));
                if r < 0.16 {
                    err_no += (rec2020_luminance(lin_no.get(x, y)) - r).abs();
                    err_yes += (rec2020_luminance(lin_yes.get(x, y)) - r).abs();
                    count += 1;
                }
            }
        }
        assert!(count > 0);
        let mean_no = err_no / count as f32;
        let mean_yes = err_yes / count as f32;

        assert!(
            mean_yes < 0.008 && mean_yes < mean_no * 0.25,
            "deghosting should suppress outlier cleanly: mean_err_with={mean_yes:.5}, mean_err_without={mean_no:.5}"
        );
    }

    #[test]
    fn hdr_validates_errors_and_handles_bayer_raw_input() {
        let raw = generate_synthetic_bayer_raw(96, 64);
        assert!(matches!(
            merge_hdr_brackets(std::slice::from_ref(&raw), &HdrMergeOptions::default()),
            Err(MergeError::InsufficientFrames { .. })
        ));

        let raw2 = generate_synthetic_bayer_raw(128, 64);
        assert!(matches!(
            merge_hdr_brackets(&[raw.clone(), raw2], &HdrMergeOptions::default()),
            Err(MergeError::DimensionMismatch { .. })
        ));

        let merged = merge_hdr_brackets(
            &[raw.clone(), raw],
            &HdrMergeOptions {
                auto_align: true,
                deghost_strength: 0.5,
                exposure_offsets_ev: Some(vec![0.0, 0.0]),
            },
        )
        .unwrap();
        assert_eq!(merged.width, 96);
        assert_eq!(merged.height, 64);
    }

    #[test]
    fn hdr_exposure_stride_samples_large_images_accurately() {
        // 60 MP (9504 x 6336) should yield stride ~30, sampling ~66,000 pixels (NOT ~77!).
        let w = 9504i32;
        let h = 6336i32;
        let stride = exposure_sample_stride(w, h);
        let sampled_x = (w + stride - 1) / stride;
        let sampled_y = (h + stride - 1) / stride;
        let total_samples = (sampled_x as u64) * (sampled_y as u64);
        assert!(
            (40_000..=100_000).contains(&total_samples),
            "expected ~65,536 samples at 60 MP, got stride={stride} -> {total_samples} samples"
        );

        // Verify dynamic MTB pyramid depth scales across resolutions.
        assert_eq!(mtb_pyramid_levels(1920, 1080), 4);
        assert_eq!(mtb_pyramid_levels(4000, 3000), 5);
        assert_eq!(mtb_pyramid_levels(9504, 6336), 6);

        // Verify `merge_hdr_brackets_owned` produces matching HDR headroom.
        let scene = make_synthetic_hdr_scene(128, 96);
        let f_dark =
            LinearFrame::from_decoded(&capture_bracket(&scene, -2.0, 0, 0, false)).unwrap();
        let f_mid = LinearFrame::from_decoded(&capture_bracket(&scene, 0.0, 0, 0, false)).unwrap();
        let f_bright =
            LinearFrame::from_decoded(&capture_bracket(&scene, 2.0, 0, 0, false)).unwrap();
        let merged =
            merge_hdr_brackets_owned(vec![f_dark, f_mid, f_bright], &HdrMergeOptions::default())
                .unwrap();
        let lin = LinearFrame::from_decoded(&merged).unwrap();
        let sun = lin.get((128.0 * 0.62) as u32, (96.0 * 0.18) as u32);
        assert!(sun[0] > 2.2, "owned HDR merge should preserve sun headroom");
    }
}
