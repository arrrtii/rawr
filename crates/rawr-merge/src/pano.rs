//! Multi-frame panorama stitching with coarse-to-fine Normalized Cross-Correlation (NCC)
//! alignment, exposure gain equalization, and cosine-feathered distance-transform blending.

use crate::MergeError;
use crate::linear::LinearFrame;
use rawr_core::PhotoMetadata;
use rawr_decode::DecodedImage;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f32::consts::FRAC_PI_2;
use tracing::{debug, info};

/// Configuration for [`stitch_panorama`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PanoramaOptions {
    /// Equalize frame brightness across overlap strips so seams match seamlessly.
    pub equalize_exposure: bool,
    /// Width of the cosine feather ramp relative to `min(width, height)` (`0.05..=1.0`).
    pub feather_width_ratio: f32,
}

impl Default for PanoramaOptions {
    fn default() -> Self {
        Self {
            equalize_exposure: true,
            feather_width_ratio: 0.35,
        }
    }
}

/// Stitches 2 or more horizontally overlapping frames (left-to-right or right-to-left)
/// into a single Linear Rec.2020 [`DecodedImage`] (`DecodedPixels::LinearRec2020F16`),
/// cleanly cropped to the valid stitched bounding box.
pub fn stitch_panorama(
    frames: &[DecodedImage],
    options: &PanoramaOptions,
) -> Result<DecodedImage, MergeError> {
    if frames.len() < 2 {
        return Err(MergeError::InsufficientFrames {
            required: 2,
            actual: frames.len(),
        });
    }

    // Step 1: Convert all input frames into Linear Rec.2020.
    let linear_frames: Vec<LinearFrame> = frames
        .iter()
        .enumerate()
        .map(|(idx, img)| LinearFrame::from_decoded_indexed(img, idx))
        .collect::<Result<Vec<_>, _>>()?;

    stitch_panorama_inner(linear_frames, Some(frames[0].metadata.clone()), options)
}

/// Stitches 2 or more owned [`LinearFrame`]s into a single Linear Rec.2020 [`DecodedImage`],
/// dropping `frames` cleanly before packing `rgba_f16` to reduce peak memory on large panoramas.
pub fn stitch_panorama_owned(
    frames: Vec<LinearFrame>,
    opts: &PanoramaOptions,
) -> Result<DecodedImage, MergeError> {
    stitch_panorama_inner(frames, None, opts)
}

fn stitch_panorama_inner(
    linear_frames: Vec<LinearFrame>,
    base_metadata: Option<PhotoMetadata>,
    options: &PanoramaOptions,
) -> Result<DecodedImage, MergeError> {
    let frame_count = linear_frames.len();
    if frame_count < 2 {
        return Err(MergeError::InsufficientFrames {
            required: 2,
            actual: frame_count,
        });
    }

    for (idx, frame) in linear_frames.iter().enumerate() {
        let expected = (frame.width as usize).saturating_mul(frame.height as usize);
        if frame.rgb.len() != expected {
            return Err(MergeError::InvalidPixelBuffer {
                index: idx,
                expected,
                actual: frame.rgb.len(),
            });
        }
    }

    let luma_frames: Vec<Vec<f32>> = linear_frames.iter().map(LinearFrame::luminance).collect();

    // Step 2: Coarse-to-fine NCC alignment for each consecutive pair `(i, i + 1)`.
    // Build each frame's NCC pyramid only ONCE by carrying `prev_pyr` forward.
    let mut positions: Vec<(f32, f32)> = Vec::with_capacity(frame_count);
    positions.push((0.0, 0.0));

    let mut pair_offsets: Vec<(f32, f32)> = Vec::with_capacity(frame_count - 1);
    let mut prev_pyr = build_ncc_pyramid(
        &luma_frames[0],
        linear_frames[0].width,
        linear_frames[0].height,
    );
    for i in 0..(frame_count - 1) {
        let next_pyr = build_ncc_pyramid(
            &luma_frames[i + 1],
            linear_frames[i + 1].width,
            linear_frames[i + 1].height,
        );
        let (dx, dy) = align_pyramids_ncc(&prev_pyr, &next_pyr)?;
        debug!(
            "Panorama pair {i}->{} aligned offset=({dx:.2}, {dy:.2})",
            i + 1
        );
        pair_offsets.push((dx, dy));
        let prev = positions[i];
        positions.push((prev.0 + dx, prev.1 + dy));
        prev_pyr = next_pyr;
    }
    drop(prev_pyr);

    // Step 3: Exposure gain equalization across overlap strips.
    let gains = if options.equalize_exposure {
        compute_exposure_gains(&linear_frames, &luma_frames, &pair_offsets)
    } else {
        vec![1.0f32; frame_count]
    };

    // Release luminance buffers right after pairwise alignment & gain calibration.
    drop(luma_frames);

    debug!("Panorama exposure gains={gains:?}");

    // Step 4: Determine cleanly cropped valid stitched bounding box.
    let min_x = positions
        .iter()
        .map(|p| p.0.ceil() as i32)
        .min()
        .unwrap_or(0);
    let max_x = positions
        .iter()
        .zip(linear_frames.iter())
        .map(|(p, f)| (p.0 + f.width as f32).floor() as i32)
        .max()
        .unwrap_or(0);

    let crop_top = positions
        .iter()
        .map(|p| p.1.ceil() as i32)
        .max()
        .unwrap_or(0);
    let crop_bottom = positions
        .iter()
        .zip(linear_frames.iter())
        .map(|(p, f)| (p.1 + f.height as f32).floor() as i32)
        .min()
        .unwrap_or(0);

    // Fall back to union vertical bounds only if extreme drift leaves no common vertical strip.
    let (min_y, max_y) = if crop_bottom > crop_top + 4 {
        (crop_top, crop_bottom)
    } else {
        let utop = positions
            .iter()
            .map(|p| p.1.floor() as i32)
            .min()
            .unwrap_or(0);
        let ubot = positions
            .iter()
            .zip(linear_frames.iter())
            .map(|(p, f)| (p.1 + f.height as f32).ceil() as i32)
            .max()
            .unwrap_or(0);
        (utop, ubot)
    };

    if max_x <= min_x || max_y <= min_y {
        return Err(MergeError::AlignmentFailed(
            "stitched canvas has empty dimensions".to_owned(),
        ));
    }

    let out_w = (max_x - min_x) as u32;
    let out_h = (max_y - min_y) as u32;
    let feather_ratio = options.feather_width_ratio.clamp(0.02, 1.0);

    // Precompute per-frame canvas placement metadata and internal-seam flags.
    struct PlacedFrame<'a> {
        frame: &'a LinearFrame,
        origin_x: f32,
        origin_y: f32,
        gain: f32,
        feather_px: f32,
        left_internal: bool,
        right_internal: bool,
        top_internal: bool,
        bottom_internal: bool,
        exact_integer: bool,
    }

    let placed: Vec<PlacedFrame<'_>> = linear_frames
        .iter()
        .enumerate()
        .map(|(i, frame)| {
            let ox = positions[i].0;
            let oy = positions[i].1;
            let fw = frame.width as f32;
            let fh = frame.height as f32;
            let feather_px = (fw.min(fh) * feather_ratio).max(2.0);
            let exact_integer = (ox - ox.round()).abs() < 1e-3 && (oy - oy.round()).abs() < 1e-3;
            PlacedFrame {
                frame,
                origin_x: ox,
                origin_y: oy,
                gain: gains[i],
                feather_px,
                left_internal: ox > (min_x as f32) + 0.5,
                right_internal: ox + fw < (max_x as f32) - 0.5,
                top_internal: oy > (min_y as f32) + 0.5,
                bottom_internal: oy + fh < (max_y as f32) - 0.5,
                exact_integer,
            }
        })
        .collect();

    // Step 5: Cosine-feathered distance-transform blending onto unified canvas.
    let uw = out_w as usize;
    let uh = out_h as usize;
    let mut out_rgb = vec![[0.0f32; 3]; uw * uh];

    out_rgb
        .par_chunks_exact_mut(uw)
        .enumerate()
        .for_each(|(row, dst_row)| {
            let cy = (min_y + row as i32) as f32;
            for (col, dst) in dst_row.iter_mut().enumerate() {
                let cx = (min_x + col as i32) as f32;

                let mut acc = [0.0f32; 3];
                let mut w_sum = 0.0f32;

                for pf in &placed {
                    let lx = cx - pf.origin_x;
                    let ly = cy - pf.origin_y;
                    let max_lx = (pf.frame.width - 1) as f32;
                    let max_ly = (pf.frame.height - 1) as f32;
                    if lx < 0.0 || ly < 0.0 || lx > max_lx || ly > max_ly {
                        continue;
                    }

                    // Distance to the nearest internal seam border (edges flush with the
                    // cropped canvas boundary do not act as seams).
                    let mut dist = f32::INFINITY;
                    if pf.left_internal {
                        dist = dist.min(lx);
                    }
                    if pf.right_internal {
                        dist = dist.min(max_lx - lx);
                    }
                    if pf.top_internal {
                        dist = dist.min(ly);
                    }
                    if pf.bottom_internal {
                        dist = dist.min(max_ly - ly);
                    }

                    let weight = if dist.is_infinite() {
                        1.0
                    } else {
                        let t = (dist / pf.feather_px).clamp(0.0, 1.0);
                        let s = (t * FRAC_PI_2).sin();
                        (s * s).max(1e-5)
                    };

                    let sample = if pf.exact_integer {
                        pf.frame.get(lx.round() as u32, ly.round() as u32)
                    } else {
                        pf.frame.sample_bilinear(lx, ly)
                    };

                    let wg = weight * pf.gain;
                    acc[0] += wg * sample[0];
                    acc[1] += wg * sample[1];
                    acc[2] += wg * sample[2];
                    w_sum += weight;
                }

                if w_sum > 0.0 {
                    let inv = 1.0 / w_sum;
                    *dst = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
                }
            }
        });

    // Drop input frames before packing the final `rgba_f16` output buffer.
    drop(placed);
    drop(linear_frames);

    let stitched = LinearFrame {
        width: out_w,
        height: out_h,
        rgb: out_rgb,
    };

    let mut meta = base_metadata.unwrap_or_else(|| PhotoMetadata {
        display_name: "Panorama".to_owned(),
        width: out_w,
        height: out_h,
        ..Default::default()
    });
    meta.display_name = format!(
        "{}_Pano",
        meta.display_name
            .rsplit_once('.')
            .map_or(meta.display_name.as_str(), |(stem, _)| stem)
    );
    meta.decoder_backend = format!("rawr-merge-pano ({frame_count} frames)");

    info!(
        "Stitched {} panorama frames into {}x{} (equalize={}, feather={:.2})",
        frame_count, out_w, out_h, options.equalize_exposure, feather_ratio
    );

    Ok(stitched.to_decoded(meta))
}

/// Estimates the `(dx, dy)` canvas placement offset of frame `b` relative to frame `a`
/// using coarse-to-fine luminance Normalized Cross-Correlation (NCC).
///
/// Positive `dx` indicates `b` sits to the right of `a` (left-to-right panorama);
/// negative `dx` indicates `b` sits to the left of `a` (right-to-left panorama).
pub fn estimate_pairwise_offset(
    a: &LinearFrame,
    b: &LinearFrame,
) -> Result<(f32, f32), MergeError> {
    let la = a.luminance();
    let lb = b.luminance();
    align_pair_ncc(&la, a.width, a.height, &lb, b.width, b.height)
}

struct LumaImg {
    w: usize,
    h: usize,
    data: Vec<f32>,
}

fn downsample_2x(img: &LumaImg) -> LumaImg {
    let nw = img.w / 2;
    let nh = img.h / 2;
    let mut data = vec![0.0f32; nw * nh];
    data.par_chunks_exact_mut(nw)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let r0 = (2 * y) * img.w;
            let r1 = (2 * y + 1) * img.w;
            for (x, dst) in dst_row.iter_mut().enumerate() {
                let x0 = 2 * x;
                *dst = 0.25
                    * (img.data[r0 + x0]
                        + img.data[r0 + x0 + 1]
                        + img.data[r1 + x0]
                        + img.data[r1 + x0 + 1]);
            }
        });
    LumaImg { w: nw, h: nh, data }
}

fn build_ncc_pyramid(luma: &[f32], w: u32, h: u32) -> Vec<LumaImg> {
    let mut pyr = vec![LumaImg {
        w: w as usize,
        h: h as usize,
        data: luma.to_vec(),
    }];
    loop {
        let last = pyr.last().expect("pyramid non-empty");
        if last.w <= 128 || last.w / 2 < 24 || last.h / 2 < 16 {
            break;
        }
        pyr.push(downsample_2x(last));
    }
    pyr
}

fn align_pair_ncc(
    la: &[f32],
    wa: u32,
    ha: u32,
    lb: &[f32],
    wb: u32,
    hb: u32,
) -> Result<(f32, f32), MergeError> {
    if wa < 8 || ha < 8 || wb < 8 || hb < 8 {
        return Err(MergeError::AlignmentFailed(
            "frames are too small for NCC alignment".to_owned(),
        ));
    }

    let pyr_a = build_ncc_pyramid(la, wa, ha);
    let pyr_b = build_ncc_pyramid(lb, wb, hb);
    align_pyramids_ncc(&pyr_a, &pyr_b)
}

fn align_pyramids_ncc(pyr_a: &[LumaImg], pyr_b: &[LumaImg]) -> Result<(f32, f32), MergeError> {
    let levels = pyr_a.len().min(pyr_b.len());
    if levels == 0 || pyr_a[0].w < 8 || pyr_a[0].h < 8 || pyr_b[0].w < 8 || pyr_b[0].h < 8 {
        return Err(MergeError::AlignmentFailed(
            "frames are too small for NCC alignment".to_owned(),
        ));
    }

    // Coarse search on the top (coarsest) pyramid level across 10%..70% horizontal overlap
    // (both left-to-right and right-to-left) and ±12% vertical drift.
    let top = levels - 1;
    let ca = &pyr_a[top];
    let cb = &pyr_b[top];

    let min_w = ca.w.min(cb.w) as i32;
    let min_h = ca.h.min(cb.h) as i32;
    let min_ov = ((min_w as f32 * 0.10).round() as i32).max(4);
    let max_ov = ((min_w as f32 * 0.70).round() as i32)
        .min(min_w - 1)
        .max(min_ov);
    let max_dy = ((min_h as f32 * 0.12).round() as i32).max(2);

    let mut candidates: Vec<(i32, i32)> = Vec::new();
    for dy in -max_dy..=max_dy {
        // Left-to-right: `b` starts at `dx = wa - ov`
        for ov in min_ov..=max_ov {
            candidates.push((ca.w as i32 - ov, dy));
        }
        // Right-to-left: `b` starts at `dx = ov - wb`
        for ov in min_ov..=max_ov {
            candidates.push((ov - cb.w as i32, dy));
        }
    }

    let coarse_best = candidates
        .par_iter()
        .filter_map(|&(dx, dy)| {
            let score = compute_zncc(ca, cb, dx, dy, 1)?;
            Some((score, dx, dy))
        })
        .reduce(
            || (f64::NEG_INFINITY, 0, 0),
            |best, cur| if cur.0 > best.0 { cur } else { best },
        );

    if !coarse_best.0.is_finite() {
        return Err(MergeError::AlignmentFailed(
            "no valid overlapping region with texture found".to_owned(),
        ));
    }

    let mut best_dx = coarse_best.1;
    let mut best_dy = coarse_best.2;

    // Coarse-to-fine local refinement down to full resolution.
    // On >24 MP frames, use stride 2 at full resolution (`lvl == 0`) to keep refinement fast.
    let full_step = if (pyr_a[0].w * pyr_a[0].h).max(pyr_b[0].w * pyr_b[0].h) > 24_000_000 {
        2
    } else {
        1
    };

    for lvl in (0..top).rev() {
        best_dx *= 2;
        best_dy *= 2;

        let img_a = &pyr_a[lvl];
        let img_b = &pyr_b[lvl];
        let step = if lvl == 0 { full_step } else { 1 };
        let radius = 3i32;

        let mut local_cand = Vec::with_capacity(((2 * radius + 1) * (2 * radius + 1)) as usize);
        for ddy in -radius..=radius {
            for ddx in -radius..=radius {
                local_cand.push((best_dx + ddx, best_dy + ddy));
            }
        }

        let refined = local_cand
            .par_iter()
            .filter_map(|&(dx, dy)| {
                let score = compute_zncc(img_a, img_b, dx, dy, step)?;
                Some((score, dx, dy))
            })
            .reduce(
                || (f64::NEG_INFINITY, best_dx, best_dy),
                |best, cur| if cur.0 > best.0 { cur } else { best },
            );

        if refined.0.is_finite() {
            best_dx = refined.1;
            best_dy = refined.2;
        }
    }

    // Sub-pixel parabolic refinement at full resolution (snapped when essentially integer).
    let full_a = &pyr_a[0];
    let full_b = &pyr_b[0];
    let c0 = compute_zncc(full_a, full_b, best_dx, best_dy, full_step).unwrap_or(0.0);
    let sub_x = parabolic_subpixel_offset(
        compute_zncc(full_a, full_b, best_dx - 1, best_dy, full_step).unwrap_or(c0),
        c0,
        compute_zncc(full_a, full_b, best_dx + 1, best_dy, full_step).unwrap_or(c0),
    );
    let sub_y = parabolic_subpixel_offset(
        compute_zncc(full_a, full_b, best_dx, best_dy - 1, full_step).unwrap_or(c0),
        c0,
        compute_zncc(full_a, full_b, best_dx, best_dy + 1, full_step).unwrap_or(c0),
    );

    let final_dx = best_dx as f32 + if sub_x.abs() < 0.06 { 0.0 } else { sub_x };
    let final_dy = best_dy as f32 + if sub_y.abs() < 0.06 { 0.0 } else { sub_y };

    Ok((final_dx, final_dy))
}

#[inline]
fn parabolic_subpixel_offset(left: f64, center: f64, right: f64) -> f32 {
    let denom = 2.0 * (left - 2.0 * center + right);
    if denom.abs() < 1e-9 || center < left || center < right {
        return 0.0;
    }
    let delta = (left - right) / denom;
    (delta as f32).clamp(-0.5, 0.5)
}

/// Zero-mean Normalized Cross-Correlation (ZNCC) over the overlapping rectangle
/// when frame `b` is placed at `(dx, dy)` relative to frame `a`'s origin `(0, 0)`.
fn compute_zncc(a: &LumaImg, b: &LumaImg, dx: i32, dy: i32, step: i32) -> Option<f64> {
    let x0 = dx.max(0);
    let x1 = (a.w as i32).min(dx + b.w as i32);
    let y0 = dy.max(0);
    let y1 = (a.h as i32).min(dy + b.h as i32);

    let ov_w = x1 - x0;
    let ov_h = y1 - y0;
    if ov_w < 4 || ov_h < 4 {
        return None;
    }

    let step = step.max(1);
    let mut sum_a = 0.0f64;
    let mut sum_b = 0.0f64;
    let mut sum_aa = 0.0f64;
    let mut sum_bb = 0.0f64;
    let mut sum_ab = 0.0f64;
    let mut count = 0u64;

    let mut y = y0;
    while y < y1 {
        let row_a = (y as usize) * a.w;
        let row_b = ((y - dy) as usize) * b.w;
        let mut x = x0;
        while x < x1 {
            let va = f64::from(a.data[row_a + (x as usize)]);
            let vb = f64::from(b.data[row_b + ((x - dx) as usize)]);
            sum_a += va;
            sum_b += vb;
            sum_aa += va * va;
            sum_bb += vb * vb;
            sum_ab += va * vb;
            count += 1;
            x += step;
        }
        y += step;
    }

    if count < 16 {
        return None;
    }

    let n = count as f64;
    let mean_a = sum_a / n;
    let mean_b = sum_b / n;
    let var_a = (sum_aa - n * mean_a * mean_a).max(0.0);
    let var_b = (sum_bb - n * mean_b * mean_b).max(0.0);
    let denom = (var_a * var_b).sqrt();
    if denom < 1e-10 {
        return None;
    }

    let cov = sum_ab - n * mean_a * mean_b;
    Some((cov / denom).clamp(-1.0, 1.0))
}

/// Computes smooth per-frame multiplicative exposure gains so overlapping strips
/// match in average luminance, normalized to unit geometric mean to prevent drift.
fn compute_exposure_gains(
    frames: &[LinearFrame],
    lumas: &[Vec<f32>],
    pair_offsets: &[(f32, f32)],
) -> Vec<f32> {
    let n = frames.len();
    let mut gains = vec![1.0f32; n];

    for i in 0..(n - 1) {
        let (dx_f, dy_f) = pair_offsets[i];
        let dx = dx_f.round() as i32;
        let dy = dy_f.round() as i32;

        let wa = frames[i].width as i32;
        let ha = frames[i].height as i32;
        let wb = frames[i + 1].width as i32;
        let hb = frames[i + 1].height as i32;

        let x0 = dx.max(0);
        let x1 = wa.min(dx + wb);
        let y0 = dy.max(0);
        let y1 = ha.min(dy + hb);

        let mut sum_a = 0.0f64;
        let mut sum_b = 0.0f64;
        let mut count = 0usize;

        let mut sum_a_all = 0.0f64;
        let mut sum_b_all = 0.0f64;
        let mut count_all = 0usize;

        if x1 > x0 && y1 > y0 {
            let uwa = frames[i].width as usize;
            let uwb = frames[i + 1].width as usize;
            for y in y0..y1 {
                let ra = (y as usize) * uwa;
                let rb = ((y - dy) as usize) * uwb;
                for x in x0..x1 {
                    let va = f64::from(lumas[i][ra + (x as usize)]);
                    let vb = f64::from(lumas[i + 1][rb + ((x - dx) as usize)]);
                    sum_a_all += va;
                    sum_b_all += vb;
                    count_all += 1;
                    if (1e-3..0.95).contains(&va) && (1e-3..0.95).contains(&vb) {
                        sum_a += va;
                        sum_b += vb;
                        count += 1;
                    }
                }
            }
        }

        let rel_gain = if count >= 16 && sum_b > 1e-6 {
            (sum_a / sum_b) as f32
        } else if count_all > 0 && sum_b_all > 1e-6 {
            (sum_a_all / sum_b_all) as f32
        } else {
            1.0
        };

        gains[i + 1] = gains[i] * rel_gain.clamp(0.25, 4.0);
    }

    // Normalize geometric mean gain to 1.0 so overall panorama exposure stays balanced.
    let log_mean: f32 = gains.iter().map(|g| g.ln()).sum::<f32>() / (n as f32);
    let norm = (-log_mean).exp();
    for g in &mut gains {
        *g *= norm;
    }

    gains
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::rec2020_luminance;
    use rawr_core::PhotoMetadata;

    /// Generates a wide synthetic landscape with sky, clouds, jagged mountain peaks,
    /// and textured foreground features so NCC has strong horizontal & vertical landmarks.
    fn make_synthetic_landscape(w: u32, h: u32) -> LinearFrame {
        let mut frame = LinearFrame::zeros(w, h);
        for y in 0..h {
            let v = y as f32 / h as f32;
            for x in 0..w {
                let u = x as f32 / w as f32;

                // Distinct mountain ridge profile with multiple spatial frequencies
                let ridge = 0.44
                    + 0.11 * (u * 13.0).sin()
                    + 0.06 * (u * 29.0 + 0.7).cos()
                    + 0.03 * (u * 53.0 - 1.1).sin();

                let rgb = if v < ridge {
                    // Sky + localized clouds
                    let cloud = (0.5
                        + 0.5 * (u * 24.0 + v * 9.0).sin() * (u * 37.0 - v * 14.0).cos())
                    .powf(3.0);
                    let base_r = 0.18 + 0.25 * v + 0.35 * cloud;
                    let base_g = 0.28 + 0.22 * v + 0.35 * cloud;
                    let base_b = 0.52 - 0.12 * v + 0.28 * cloud;
                    [base_r, base_g, base_b]
                } else {
                    // Mountain slope & textured meadow/trees
                    let tex = 0.5
                        + 0.25 * (u * 71.0 + v * 33.0).sin()
                        + 0.25 * (u * 113.0 - v * 47.0).cos();
                    let band = if v < ridge + 0.08 { 0.35 } else { 0.16 };
                    let r = (band + 0.18 * tex) * 0.75;
                    let g = (band + 0.24 * tex) * 1.05;
                    let b = (band + 0.12 * tex) * 0.65;
                    [r, g, b]
                };

                frame.rgb[(y * w + x) as usize] = rgb;
            }
        }
        frame
    }

    fn crop_subframe(
        src: &LinearFrame,
        x0: u32,
        y0: u32,
        w: u32,
        h: u32,
        exposure_scale: f32,
        name: &str,
    ) -> DecodedImage {
        let mut sub = LinearFrame::zeros(w, h);
        for y in 0..h {
            for x in 0..w {
                let p = src.get(x0 + x, y0 + y);
                sub.rgb[(y * w + x) as usize] = [
                    p[0] * exposure_scale,
                    p[1] * exposure_scale,
                    p[2] * exposure_scale,
                ];
            }
        }
        sub.to_decoded(PhotoMetadata {
            display_name: name.to_owned(),
            width: w,
            height: h,
            ..Default::default()
        })
    }

    #[test]
    fn panorama_stitch_aligns_and_blends_overlapping_frames() {
        let full_w = 280;
        let full_h = 120;
        let landscape = make_synthetic_landscape(full_w, full_h);

        // Two overlapping 180x110 frames:
        // Frame 0 at (0, 0), exposure 1.0
        // Frame 1 at (100, 3) (80px overlap, 3px vertical drift), exposure 0.85x
        let f0 = crop_subframe(&landscape, 0, 0, 180, 110, 1.0, "pano_0.raw");
        let f1 = crop_subframe(&landscape, 100, 3, 180, 110, 0.85, "pano_1.raw");

        let l0 = LinearFrame::from_decoded(&f0).unwrap();
        let l1 = LinearFrame::from_decoded(&f1).unwrap();
        let (dx, dy) = estimate_pairwise_offset(&l0, &l1).unwrap();

        assert!(
            (dx - 100.0).abs() <= 1.0 && (dy - 3.0).abs() <= 1.0,
            "expected panorama offset near (100, 3), got ({dx:.2}, {dy:.2})"
        );

        let stitched_img = stitch_panorama(&[f0, f1], &PanoramaOptions::default()).unwrap();
        let stitched = LinearFrame::from_decoded(&stitched_img).unwrap();

        assert!(
            stitched.width >= 278 && stitched.width <= 282,
            "stitched width should be ~280, got {}",
            stitched.width
        );
        assert!(
            stitched.height >= 105 && stitched.height <= 108,
            "stitched height should be cleanly cropped to ~107, got {}",
            stitched.height
        );

        // Verify exposure equalization & seamless reconstruction against ground truth
        // (scaled by the geometric mean gain sqrt(0.85)).
        let expected_scale = 0.85f32.sqrt();
        let mut sq_err = 0.0f64;
        let mut count = 0usize;
        let check_w = stitched.width.min(full_w);
        let check_h = stitched.height.min(full_h - 3);
        for y in 0..check_h {
            for x in 0..check_w {
                let got = rec2020_luminance(stitched.get(x, y));
                let truth = rec2020_luminance(landscape.get(x, y + 3)) * expected_scale;
                let diff = f64::from(got - truth);
                sq_err += diff * diff;
                count += 1;
            }
        }
        let rmse = (sq_err / count as f64).sqrt();
        assert!(
            rmse < 0.012,
            "stitched panorama should seamlessly match ground truth (RMSE={rmse:.5})"
        );

        // Verify there is no step discontinuity across the seam edges (x=99..101 and x=179..181).
        let mut seam_err = 0.0f64;
        let mut seam_n = 0usize;
        for &sx in &[100u32, 140, 179] {
            for y in 0..check_h {
                let got = rec2020_luminance(stitched.get(sx, y));
                let truth = rec2020_luminance(landscape.get(sx, y + 3)) * expected_scale;
                seam_err += f64::from((got - truth).abs());
                seam_n += 1;
            }
        }
        let mean_seam_err = seam_err / seam_n as f64;
        assert!(
            mean_seam_err < 0.01,
            "seam transition should be smooth and exposure-matched (mean err={mean_seam_err:.5})"
        );
    }

    #[test]
    fn panorama_supports_right_to_left_and_three_frames() {
        let landscape = make_synthetic_landscape(360, 120);

        // Right-to-left 2-frame stitch
        let right = crop_subframe(&landscape, 160, 2, 160, 108, 1.0, "rtl_0.raw");
        let left = crop_subframe(&landscape, 60, 0, 160, 108, 0.90, "rtl_1.raw");
        let rtl = stitch_panorama(&[right, left], &PanoramaOptions::default()).unwrap();
        assert!(
            rtl.width >= 258 && rtl.width <= 262,
            "RTL stitched width should be ~260, got {}",
            rtl.width
        );

        // 3-frame left-to-right panorama
        let a = crop_subframe(&landscape, 0, 0, 160, 110, 1.0, "p0.raw");
        let b = crop_subframe(&landscape, 100, 2, 160, 110, 0.92, "p1.raw");
        let c = crop_subframe(&landscape, 200, 4, 160, 110, 1.08, "p2.raw");
        let pano3 = stitch_panorama(&[a, b, c], &PanoramaOptions::default()).unwrap();
        assert!(
            pano3.width >= 356 && pano3.width <= 362,
            "3-frame panorama width should be ~360, got {}",
            pano3.width
        );
        assert!(
            pano3.height >= 104 && pano3.height <= 107,
            "3-frame panorama height should be ~106, got {}",
            pano3.height
        );
    }

    #[test]
    fn panorama_rejects_insufficient_frames() {
        let landscape = make_synthetic_landscape(120, 80);
        let single = crop_subframe(&landscape, 0, 0, 120, 80, 1.0, "only.raw");
        assert!(matches!(
            stitch_panorama(&[single], &PanoramaOptions::default()),
            Err(MergeError::InsufficientFrames { .. })
        ));
    }

    #[test]
    fn pano_pyramid_reaches_128px_coarse_level_for_60mp() {
        // 60 MP (9504 x 6336) must downsample past the old 5-level cap all the way to <= 128 px wide.
        let w = 9504u32;
        let h = 6336u32;
        let luma = vec![0.25f32; (w as usize) * (h as usize)];
        let pyr = build_ncc_pyramid(&luma, w, h);
        let coarsest = pyr.last().expect("pyramid has at least one level");
        assert!(
            pyr.len() > 5,
            "expected >5 pyramid levels for 60 MP, got {}",
            pyr.len()
        );
        assert!(
            coarsest.w <= 128,
            "coarsest pyramid level must be <= 128 px wide, got {}x{}",
            coarsest.w,
            coarsest.h
        );
        assert!(
            coarsest.w >= 24 && coarsest.h >= 16,
            "coarsest pyramid level too small: {}x{}",
            coarsest.w,
            coarsest.h
        );

        // Also smoke-test `stitch_panorama_owned`.
        let landscape = make_synthetic_landscape(280, 120);
        let f0 = LinearFrame::from_decoded(&crop_subframe(
            &landscape,
            0,
            0,
            180,
            110,
            1.0,
            "owned_0.raw",
        ))
        .unwrap();
        let f1 = LinearFrame::from_decoded(&crop_subframe(
            &landscape,
            100,
            3,
            180,
            110,
            0.9,
            "owned_1.raw",
        ))
        .unwrap();
        let stitched = stitch_panorama_owned(vec![f0, f1], &PanoramaOptions::default()).unwrap();
        assert!(
            stitched.width >= 278 && stitched.width <= 282,
            "owned panorama width should be ~280, got {}",
            stitched.width
        );
    }
}
