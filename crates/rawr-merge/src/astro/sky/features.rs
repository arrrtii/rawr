//! Exposure-adaptive tone mapping and bounded coarse feature extraction.

use super::{MAX_COARSE_DIM, SkyError, check_cancelled};
use crate::{LinearFrame, rec2020_luminance};
use rayon::prelude::*;
use std::sync::atomic::AtomicBool;

/// Maximum linear multiple above the exposure anchor before highlight saturation.
const TONE_HEADROOM: f32 = 128.0;

/// Exposure-adaptive logarithmic tone curve for unbounded Linear Rec.2020 pixels.
///
/// Maps scene-linear radiance into `[0, 1]` with uniform contrast sensitivity across
/// ~10 stops below the sky/upper-midtone anchor while gently compressing bright stars.
#[derive(Debug, Clone, Copy)]
pub(super) struct ToneMapper {
    scale: f32,
    inv_log_max: f32,
}

impl ToneMapper {
    /// Estimates an exposure anchor from top-band sky pixels and frame luminance percentiles.
    pub(super) fn from_frame(frame: &LinearFrame) -> Self {
        let w = frame.width as usize;
        let h = frame.height as usize;

        // Top band sample (sky side) to remain well-exposed even on high-horizon frames.
        let top_h = (h / 12).clamp(1, h);
        let top_sx = (w / 64).max(1);
        let top_sy = (top_h / 16).max(1);
        let mut top_samples = Vec::with_capacity(1024);
        let mut y = 0;
        while y < top_h {
            let row = y * w;
            let mut x = 0;
            while x < w {
                top_samples.push(rec2020_luminance(sanitize_rgb(frame.rgb[row + x])));
                x += top_sx;
            }
            y += top_sy;
        }
        let top_med = percentile_in_place(&mut top_samples, 0.50);

        // Full-frame subsample for global upper-quartile and bright-tail anchors.
        let step_x = (w / 64).max(1);
        let step_y = (h / 64).max(1);
        let mut samples = Vec::with_capacity(4096);
        let mut sy = 0;
        while sy < h {
            let row = sy * w;
            let mut sx = 0;
            while sx < w {
                samples.push(rec2020_luminance(sanitize_rgb(frame.rgb[row + sx])));
                sx += step_x;
            }
            sy += step_y;
        }
        let p75 = percentile_in_place(&mut samples, 0.75);
        let p95 = percentile_in_place(&mut samples, 0.95);

        let anchor = top_med.max(p75).max(p95 * 0.25).max(1e-5);
        Self {
            scale: 8.0 / anchor,
            inv_log_max: 1.0 / (1.0 + TONE_HEADROOM).ln(),
        }
    }

    #[inline]
    pub(super) fn map_channel(self, v: f32) -> f32 {
        let s = sanitize_channel(v);
        (1.0 + (s * self.scale).min(TONE_HEADROOM)).ln() * self.inv_log_max
    }

    #[inline]
    pub(super) fn map_rgb(self, rgb: [f32; 3]) -> [f32; 3] {
        [
            self.map_channel(rgb[0]),
            self.map_channel(rgb[1]),
            self.map_channel(rgb[2]),
        ]
    }
}

/// Compact coarse-resolution feature bundle for horizon inference and mask refinement.
pub(super) struct CoarseFrame {
    pub(super) w: usize,
    pub(super) h: usize,
    pub(super) src_w: usize,
    pub(super) src_h: usize,
    /// Tone-mapped area-averaged RGB per coarse pixel in `[0, 1]^3`.
    pub(super) rgb: Vec<[f32; 3]>,
    /// 3x3 median star-suppressed RGB used for macro horizon and trend modeling.
    pub(super) clean_rgb: Vec<[f32; 3]>,
    /// 2nd-minimum channel values per coarse cell (detects sub-pixel dark branches/gaps).
    pub(super) min2_rgb: Vec<[f32; 3]>,
    /// 2nd-maximum channel values per coarse cell (detects sub-pixel bright branches/gaps).
    pub(super) max2_rgb: Vec<[f32; 3]>,
    /// Sobel gradient magnitude on `clean_rgb`.
    pub(super) edge_mag: Vec<f32>,
    /// Estimated vertical step noise floor on `clean_rgb` in the upper sky band.
    pub(super) clean_noise: f32,
    /// Estimated noise floor on unfiltered `rgb` for native-resolution deadband gating.
    pub(super) raw_noise: f32,
    /// Credibility-weighted star density mapped onto the coarse grid.
    pub(super) star_weights: Vec<f32>,
    /// Coarse cells containing at least one valid detected star.
    pub(super) star_mask: Vec<bool>,
}

/// Extracts bounded coarse features in parallel with cancellation checks.
pub(super) fn extract_coarse(
    frame: &LinearFrame,
    stars: &[[f32; 2]],
    cancel: &AtomicBool,
) -> Result<(ToneMapper, CoarseFrame), SkyError> {
    check_cancelled(cancel)?;
    let src_w = frame.width as usize;
    let src_h = frame.height as usize;
    let (cw, ch) = compute_coarse_dims(src_w, src_h);
    let tone = ToneMapper::from_frame(frame);
    check_cancelled(cancel)?;

    let n = cw * ch;
    let mut rgb = vec![[0.0f32; 3]; n];
    let mut min2_rgb = vec![[0.0f32; 3]; n];
    let mut max2_rgb = vec![[0.0f32; 3]; n];

    // Single parallel pass over the input frame collecting mean RGB and 2nd-order envelopes.
    rgb.par_chunks_exact_mut(cw)
        .zip(min2_rgb.par_chunks_exact_mut(cw))
        .zip(max2_rgb.par_chunks_exact_mut(cw))
        .enumerate()
        .try_for_each(|(cy, ((dst_rgb, dst_min2), dst_max2))| {
            check_cancelled(cancel)?;
            let y0 = (cy * src_h) / ch;
            let y1 = (((cy + 1) * src_h) / ch).max(y0 + 1).min(src_h);
            for cx in 0..cw {
                let x0 = (cx * src_w) / cw;
                let x1 = (((cx + 1) * src_w) / cw).max(x0 + 1).min(src_w);
                let (mean, min2, max2) = sample_coarse_cell(frame, tone, x0..x1, y0..y1);
                dst_rgb[cx] = mean;
                dst_min2[cx] = min2;
                dst_max2[cx] = max2;
            }
            Ok(())
        })?;

    check_cancelled(cancel)?;
    let mut clean_rgb = median_3x3_rgb(&rgb, cw, ch);
    suppress_point_stars(&mut clean_rgb, cw, ch, stars, src_w, src_h);
    check_cancelled(cancel)?;
    let edge_mag = sobel_magnitude_rgb(&clean_rgb, cw, ch);
    let clean_noise = estimate_top_noise(&clean_rgb, cw, ch);
    let raw_noise = estimate_top_noise(&rgb, cw, ch);

    let (star_weights, star_mask) =
        project_stars(stars, src_w, src_h, cw, ch, &clean_rgb, &edge_mag);
    check_cancelled(cancel)?;

    Ok((
        tone,
        CoarseFrame {
            w: cw,
            h: ch,
            src_w,
            src_h,
            rgb,
            clean_rgb,
            min2_rgb,
            max2_rgb,
            edge_mag,
            clean_noise,
            raw_noise,
            star_weights,
            star_mask,
        },
    ))
}

fn compute_coarse_dims(src_w: usize, src_h: usize) -> (usize, usize) {
    let longest = src_w.max(src_h);
    if longest <= MAX_COARSE_DIM {
        return (src_w, src_h);
    }
    let scale = MAX_COARSE_DIM as f32 / longest as f32;
    let cw = ((src_w as f32 * scale).round() as usize).max(1);
    let ch = ((src_h as f32 * scale).round() as usize).max(1);
    (cw, ch)
}

fn sample_coarse_cell(
    frame: &LinearFrame,
    tone: ToneMapper,
    xs: std::ops::Range<usize>,
    ys: std::ops::Range<usize>,
) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let src_w = frame.width as usize;
    let mut sum = [0.0f32; 3];
    let mut min1 = [f32::INFINITY; 3];
    let mut min2 = [f32::INFINITY; 3];
    let mut max1 = [f32::NEG_INFINITY; 3];
    let mut max2 = [f32::NEG_INFINITY; 3];
    let mut count = 0u32;

    for sy in ys {
        let row = sy * src_w;
        for sx in xs.clone() {
            let p = tone.map_rgb(frame.rgb[row + sx]);
            for c in 0..3 {
                let v = p[c];
                sum[c] += v;
                if v < min1[c] {
                    min2[c] = min1[c];
                    min1[c] = v;
                } else if v < min2[c] {
                    min2[c] = v;
                }
                if v > max1[c] {
                    max2[c] = max1[c];
                    max1[c] = v;
                } else if v > max2[c] {
                    max2[c] = v;
                }
            }
            count += 1;
        }
    }

    let inv = 1.0 / (count.max(1) as f32);
    let mean = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
    if count <= 1 {
        (mean, min1, max1)
    } else {
        (mean, min2, max2)
    }
}

/// 3x3 per-channel median filter that erases point stars while keeping sharp horizon edges intact.
fn median_3x3_rgb(src: &[[f32; 3]], w: usize, h: usize) -> Vec<[f32; 3]> {
    if w < 3 || h < 3 {
        return src.to_vec();
    }
    let mut out = vec![[0.0f32; 3]; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(h - 1);
            for (x, dst) in dst_row.iter_mut().enumerate() {
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(w - 1);
                let neighbors = [
                    src[ym * w + xm],
                    src[ym * w + x],
                    src[ym * w + xp],
                    src[y * w + xm],
                    src[y * w + x],
                    src[y * w + xp],
                    src[yp * w + xm],
                    src[yp * w + x],
                    src[yp * w + xp],
                ];
                let mut med = [0.0f32; 3];
                for c in 0..3 {
                    let mut vals = [
                        neighbors[0][c],
                        neighbors[1][c],
                        neighbors[2][c],
                        neighbors[3][c],
                        neighbors[4][c],
                        neighbors[5][c],
                        neighbors[6][c],
                        neighbors[7][c],
                        neighbors[8][c],
                    ];
                    vals.sort_unstable_by(f32::total_cmp);
                    med[c] = vals[4];
                }
                *dst = med;
            }
        });
    out
}

/// Suppresses compact bright point sources (stars with multi-pixel PSFs that survive a 3x3
/// median) in `clean_rgb` without disturbing step edges, ridges, or diffuse sky gradients.
fn suppress_point_stars(
    clean_rgb: &mut [[f32; 3]],
    w: usize,
    h: usize,
    stars: &[[f32; 2]],
    src_w: usize,
    src_h: usize,
) {
    if w < 9 || h < 9 {
        return;
    }

    let orig = clean_rgb.to_vec();
    let ring_offsets = ring_8_offsets(4);

    // 1. Blind point-source suppression at radius 4: catches 5x5..7x7 bright star blooms even
    //    when `stars` is empty, while leaving step edges and landscape ridges intact.
    for y in 0..h {
        for x in 0..w {
            let cur_l = rec2020_luminance(orig[y * w + x]);
            let (ring_rgb, med_l, darker) = sample_ring_8(
                &orig,
                (w, h),
                (x as isize, y as isize),
                &ring_offsets,
                cur_l,
                0.04,
            );
            if darker >= 6 && cur_l > med_l + 0.05 {
                let med = median_8_rgb(&ring_rgb);
                clean_rgb[y * w + x] = med;
                if cur_l > med_l + 0.08 {
                    inpaint_bright_footprint(
                        clean_rgb,
                        (w, h),
                        (x as isize, y as isize),
                        3,
                        med,
                        med_l + 0.02,
                    );
                }
            }
        }
    }

    // 2. Explicit inpainting at provided star positions (cleans full star halo footprints).
    if stars.is_empty() || src_w == 0 || src_h == 0 {
        return;
    }
    let sx_scale = w as f32 / src_w as f32;
    let sy_scale = h as f32 / src_h as f32;
    let inpaint_r = ((4.0 * sx_scale.max(sy_scale)).ceil() as isize).clamp(2, 4);
    let star_ring = ring_8_offsets(inpaint_r + 1);

    for &[sx, sy] in stars {
        if !sx.is_finite() || !sy.is_finite() || sx < 0.0 || sy < 0.0 {
            continue;
        }
        if sx >= src_w as f32 || sy >= src_h as f32 {
            continue;
        }
        let cx = ((sx * sx_scale).floor() as isize).clamp(0, w as isize - 1);
        let cy = ((sy * sy_scale).floor() as isize).clamp(0, h as isize - 1);
        let center_l = rec2020_luminance(orig[cy as usize * w + cx as usize]);
        let (ring_rgb, _, darker) =
            sample_ring_8(&orig, (w, h), (cx, cy), &star_ring, center_l, 0.04);
        if darker < 5 {
            continue;
        }
        let med = median_8_rgb(&ring_rgb);
        let thresh = rec2020_luminance(med) + 0.02;
        inpaint_bright_footprint(clean_rgb, (w, h), (cx, cy), inpaint_r, med, thresh);
    }
}

#[inline]
fn ring_8_offsets(r: isize) -> [(isize, isize); 8] {
    [
        (-r, 0),
        (r, 0),
        (0, -r),
        (0, r),
        (-r, -r),
        (r, -r),
        (-r, r),
        (r, r),
    ]
}

fn sample_ring_8(
    src: &[[f32; 3]],
    dims: (usize, usize),
    center: (isize, isize),
    offsets: &[(isize, isize); 8],
    center_l: f32,
    delta: f32,
) -> ([[f32; 3]; 8], f32, usize) {
    let (w, h) = dims;
    let (cx, cy) = center;
    let mut ring_rgb = [[0.0f32; 3]; 8];
    let mut ring_l = [0.0f32; 8];
    let mut darker = 0usize;
    for (k, &(dx, dy)) in offsets.iter().enumerate() {
        let nx = (cx + dx).clamp(0, w as isize - 1) as usize;
        let ny = (cy + dy).clamp(0, h as isize - 1) as usize;
        let p = src[ny * w + nx];
        let pl = rec2020_luminance(p);
        ring_rgb[k] = p;
        ring_l[k] = pl;
        if center_l > pl + delta {
            darker += 1;
        }
    }
    ring_l.sort_unstable_by(f32::total_cmp);
    (ring_rgb, ring_l[3], darker)
}

fn inpaint_bright_footprint(
    dst: &mut [[f32; 3]],
    dims: (usize, usize),
    center: (isize, isize),
    radius: isize,
    fill: [f32; 3],
    luma_thresh: f32,
) {
    let (w, h) = dims;
    let (cx, cy) = center;
    for dy in -radius..=radius {
        let ny = cy + dy;
        if ny < 0 || ny >= h as isize {
            continue;
        }
        for dx in -radius..=radius {
            let nx = cx + dx;
            if nx < 0 || nx >= w as isize {
                continue;
            }
            let idx = ny as usize * w + nx as usize;
            if rec2020_luminance(dst[idx]) > luma_thresh {
                dst[idx] = fill;
            }
        }
    }
}

#[inline]
fn median_8_rgb(ring: &[[f32; 3]; 8]) -> [f32; 3] {
    let mut med = [0.0f32; 3];
    for c in 0..3 {
        let mut vals = [
            ring[0][c], ring[1][c], ring[2][c], ring[3][c], ring[4][c], ring[5][c], ring[6][c],
            ring[7][c],
        ];
        vals.sort_unstable_by(f32::total_cmp);
        med[c] = 0.5 * (vals[3] + vals[4]);
    }
    med
}

/// Computes normalized 3-channel RGB Sobel gradient magnitude on the coarse image.
fn sobel_magnitude_rgb(src: &[[f32; 3]], w: usize, h: usize) -> Vec<f32> {
    let mut mag = vec![0.0f32; w * h];
    if w < 2 || h < 2 {
        return mag;
    }
    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let tl = src[ym * w + xm];
            let tc = src[ym * w + x];
            let tr = src[ym * w + xp];
            let ml = src[y * w + xm];
            let mr = src[y * w + xp];
            let bl = src[yp * w + xm];
            let bc = src[yp * w + x];
            let br = src[yp * w + xp];

            let mut sum_sq = 0.0f32;
            for c in 0..3 {
                let gx = (-tl[c] + tr[c] - 2.0 * ml[c] + 2.0 * mr[c] - bl[c] + br[c]) * 0.25;
                let gy = (-tl[c] - 2.0 * tc[c] - tr[c] + bl[c] + 2.0 * bc[c] + br[c]) * 0.25;
                sum_sq += gx * gx + gy * gy;
            }
            mag[y * w + x] = sum_sq.sqrt();
        }
    }
    mag
}

/// Robustly estimates the vertical step noise/gradient floor from the top band.
fn estimate_top_noise(src: &[[f32; 3]], w: usize, h: usize) -> f32 {
    if h < 2 || w == 0 {
        return 0.0;
    }
    let band_h = (h / 8).clamp(2, h);
    let mut diffs = Vec::with_capacity(w * (band_h - 1));
    for y in 1..band_h {
        let row_cur = y * w;
        let row_prev = (y - 1) * w;
        for x in 0..w {
            diffs.push(rgb_dist(src[row_cur + x], src[row_prev + x]));
        }
    }
    percentile_in_place(&mut diffs, 0.50)
}

/// Projects detected native-coordinate stars onto the coarse grid with local credibility weights.
fn project_stars(
    stars: &[[f32; 2]],
    src_w: usize,
    src_h: usize,
    cw: usize,
    ch: usize,
    clean_rgb: &[[f32; 3]],
    edge_mag: &[f32],
) -> (Vec<f32>, Vec<bool>) {
    let mut weights = vec![0.0f32; cw * ch];
    let mut mask = vec![false; cw * ch];
    if stars.is_empty() || src_w == 0 || src_h == 0 {
        return (weights, mask);
    }

    let scale_x = cw as f32 / src_w as f32;
    let scale_y = ch as f32 / src_h as f32;

    for &[sx, sy] in stars {
        if !sx.is_finite() || !sy.is_finite() || sx < 0.0 || sy < 0.0 {
            continue;
        }
        if sx >= src_w as f32 || sy >= src_h as f32 {
            continue;
        }
        let cx = ((sx * scale_x).floor() as usize).min(cw - 1);
        let cy = ((sy * scale_y).floor() as usize).min(ch - 1);
        let idx = cy * cw + cx;
        mask[idx] = true;

        // Downweight detections sitting inside cluttered high-gradient ground structures
        // (e.g., distant city window lights) while keeping full weight for sky stars.
        let local_clutter = local_ring_clutter(clean_rgb, edge_mag, cw, ch, cx, cy);
        let cred = if local_clutter > 0.20 { 0.25 } else { 1.0 };
        weights[idx] = (weights[idx] + cred).min(2.0);
    }

    (weights, mask)
}

fn local_ring_clutter(
    clean_rgb: &[[f32; 3]],
    edge_mag: &[f32],
    w: usize,
    h: usize,
    cx: usize,
    cy: usize,
) -> f32 {
    let r = 2isize;
    let mut edge_sum = 0.0f32;
    let mut mean = [0.0f32; 3];
    let mut count = 0.0f32;

    for dy in -r..=r {
        let ny = cy as isize + dy;
        if ny < 0 || ny >= h as isize {
            continue;
        }
        for dx in -r..=r {
            let nx = cx as isize + dx;
            if nx < 0 || nx >= w as isize || (dx == 0 && dy == 0) {
                continue;
            }
            let i = ny as usize * w + nx as usize;
            edge_sum += edge_mag[i];
            for c in 0..3 {
                mean[c] += clean_rgb[i][c];
            }
            count += 1.0;
        }
    }
    if count <= 0.0 {
        return 0.0;
    }
    let avg_edge = edge_sum / count;
    let inv = 1.0 / count;
    mean = [mean[0] * inv, mean[1] * inv, mean[2] * inv];

    let mut spread = 0.0f32;
    for dy in -r..=r {
        let ny = cy as isize + dy;
        if ny < 0 || ny >= h as isize {
            continue;
        }
        for dx in -r..=r {
            let nx = cx as isize + dx;
            if nx < 0 || nx >= w as isize || (dx == 0 && dy == 0) {
                continue;
            }
            let i = ny as usize * w + nx as usize;
            spread += rgb_dist(clean_rgb[i], mean);
        }
    }
    avg_edge * 0.6 + (spread * inv) * 0.4
}

#[inline]
pub(super) fn sanitize_channel(v: f32) -> f32 {
    if v.is_finite() { v.max(0.0) } else { 0.0 }
}

#[inline]
pub(super) fn sanitize_rgb(rgb: [f32; 3]) -> [f32; 3] {
    [
        sanitize_channel(rgb[0]),
        sanitize_channel(rgb[1]),
        sanitize_channel(rgb[2]),
    ]
}

#[inline]
pub(super) fn rgb_dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dr = a[0] - b[0];
    let dg = a[1] - b[1];
    let db = a[2] - b[2];
    (dr * dr + dg * dg + db * db).sqrt()
}

pub(super) fn percentile_in_place(values: &mut [f32], q: f32) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let idx = ((values.len() - 1) as f32 * q.clamp(0.0, 1.0)).round() as usize;
    let (_, nth, _) = values.select_nth_unstable_by(idx, f32::total_cmp);
    *nth
}
