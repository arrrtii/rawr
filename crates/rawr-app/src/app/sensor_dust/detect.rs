//! Single-frame sensor-space analysis: bounded perceptual luminance extraction,
//! O(1)-per-pixel Summed Area Table multi-scale dust detection with radial enclosure
//! and circularity verification, plus native-resolution hot/dead pixel impulse detection.

use super::detect_impulses::detect_native_impulses;
use super::model::{DefectKind, ScanOptions, SensorPreviewImage};
use rawr_color::{REC2020_TO_SRGB, linear_to_srgb};
use rawr_decode::{DecodedImage, DecodedPixels};
use std::sync::atomic::{AtomicBool, Ordering};

/// Maximum edge length of the compact analysis luminance grid kept per scanned frame.
const ANALYSIS_MAX_EDGE: u32 = 768;
/// Maximum edge length of the optional RGB preview image kept for the cleanest frame.
pub(super) const PREVIEW_MAX_EDGE: u32 = 480;
/// Compact scene-diversity fingerprint grid dimensions (`32 x 24 = 768` samples).
pub(super) const THUMB_W: usize = 32;
pub(super) const THUMB_H: usize = 24;

const MAX_FRAME_DUST: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DetectError {
    Cancelled,
    InvalidImage,
}

/// Compact `32 x 24` luminance fingerprint for inter-frame scene diversity clustering.
#[derive(Debug, Clone)]
pub(super) struct SceneThumb {
    pub luma: [f32; THUMB_W * THUMB_H],
    pub mean: f32,
    pub std_dev: f32,
}

/// Single-frame candidate defect in normalized `[0, 1]` physical sensor coordinates.
#[derive(Debug, Clone, Copy)]
pub(super) struct FrameCandidate {
    pub kind: DefectKind,
    pub sensor_uv: [f32; 2],
    /// Radius relative to sensor height.
    pub radius: f32,
    /// Relative darkening (dust/dead) or impulse excess (hot pixel).
    pub contrast: f32,
    /// Local signal-to-noise ratio.
    pub snr: f32,
    /// Radial symmetry quality in `[0, 1]`.
    pub symmetry: f32,
}

/// Compact analysis summary retained per scanned frame (roughly ~400 KB at 768px).
#[derive(Debug, Clone)]
pub(super) struct FrameAnalysis {
    pub sensor_width: u32,
    pub sensor_height: u32,
    pub grid_w: u32,
    pub grid_h: u32,
    /// Quantized perceptual luminance `[0..=255]` in uncropped sensor coordinates.
    pub luma_u8: Vec<u8>,
    pub thumb: SceneThumb,
    pub candidates: Vec<FrameCandidate>,
    /// Fraction of smooth, mid-bright area suitable for visually inspecting sensor dust.
    pub smooth_sky_score: f32,
    /// Optional compact RGB preview (only retained for representative inspection frame).
    pub preview: Option<SensorPreviewImage>,
}

/// Analyzes one decoded image in physical sensor coordinates with cooperative cancellation.
pub(super) fn analyze_decoded_frame(
    img: &DecodedImage,
    source_name: String,
    options: ScanOptions,
    keep_preview: bool,
    cancel: &AtomicBool,
) -> Result<FrameAnalysis, DetectError> {
    let w = img.width as usize;
    let h = img.height as usize;
    let total_px = w.checked_mul(h).ok_or(DetectError::InvalidImage)?;
    if w < 16 || h < 16 || total_px == 0 {
        return Err(DetectError::InvalidImage);
    }
    if cancel.load(Ordering::Acquire) {
        return Err(DetectError::Cancelled);
    }

    let (gw, gh) = scaled_dims(img.width, img.height, ANALYSIS_MAX_EDGE);
    let (luma_f32, rgb_opt) = build_analysis_grid(img, gw, gh, keep_preview, cancel)?;
    if cancel.load(Ordering::Acquire) {
        return Err(DetectError::Cancelled);
    }

    let thumb = build_scene_thumb(&luma_f32, gw as usize, gh as usize);
    let mut candidates = Vec::new();
    let mut smooth_sky_score = 0.0f32;

    if options.detect_dust {
        let (dust, smooth_score) = detect_dust_blobs(&luma_f32, gw, gh, options, cancel)?;
        candidates.extend(dust);
        smooth_sky_score = smooth_score;
    }
    if options.detect_hot_pixels {
        let impulses = detect_native_impulses(img, options, cancel)?;
        candidates.extend(impulses);
    }

    let luma_u8: Vec<u8> = luma_f32
        .iter()
        .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();

    let preview = rgb_opt.map(|rgb_grid| {
        let (pw, ph) = scaled_dims(gw, gh, PREVIEW_MAX_EDGE);
        let rgb8 = if pw == gw && ph == gh {
            rgb_grid
        } else {
            downsample_rgb8(
                &rgb_grid,
                gw as usize,
                gh as usize,
                pw as usize,
                ph as usize,
            )
        };
        SensorPreviewImage {
            source_name: source_name.clone(),
            width: pw,
            height: ph,
            rgb8,
        }
    });

    Ok(FrameAnalysis {
        sensor_width: img.width,
        sensor_height: img.height,
        grid_w: gw,
        grid_h: gh,
        luma_u8,
        thumb,
        candidates,
        smooth_sky_score,
        preview,
    })
}

pub(super) fn scaled_dims(w: u32, h: u32, max_edge: u32) -> (u32, u32) {
    let max_side = w.max(h).max(1);
    if max_side <= max_edge {
        return (w.max(1), h.max(1));
    }
    let scale = f64::from(max_edge) / f64::from(max_side);
    let dw = ((f64::from(w) * scale).round() as u32).clamp(16, max_edge);
    let dh = ((f64::from(h) * scale).round() as u32).clamp(16, max_edge);
    (dw, dh)
}

fn build_analysis_grid(
    img: &DecodedImage,
    gw: u32,
    gh: u32,
    want_rgb: bool,
    cancel: &AtomicBool,
) -> Result<(Vec<f32>, Option<Vec<u8>>), DetectError> {
    let w = img.width as usize;
    let h = img.height as usize;
    let dw = gw as usize;
    let dh = gh as usize;
    let cell_count = dw.checked_mul(dh).ok_or(DetectError::InvalidImage)?;
    let mut luma = vec![0.0f32; cell_count];
    let mut rgb8 = want_rgb.then(|| vec![0u8; cell_count * 3]);

    match &img.pixels {
        DecodedPixels::LinearRec2020F16 { rgba_f16 } => {
            let expected = w
                .checked_mul(h)
                .and_then(|n| n.checked_mul(4))
                .ok_or(DetectError::InvalidImage)?;
            if rgba_f16.len() < expected {
                return Err(DetectError::InvalidImage);
            }
            for gy in 0..dh {
                if gy.is_multiple_of(32) && cancel.load(Ordering::Acquire) {
                    return Err(DetectError::Cancelled);
                }
                let y0 = gy * h / dh;
                let y1 = ((gy + 1) * h / dh).max(y0 + 1).min(h);
                for gx in 0..dw {
                    let x0 = gx * w / dw;
                    let x1 = ((gx + 1) * w / dw).max(x0 + 1).min(w);
                    let mut sum = [0.0f32; 3];
                    let mut cnt = 0u32;
                    for sy in y0..y1 {
                        let row_base = sy * w;
                        for sx in x0..x1 {
                            let b = (row_base + sx) * 4;
                            sum[0] += half::f16::from_bits(rgba_f16[b]).to_f32().max(0.0);
                            sum[1] += half::f16::from_bits(rgba_f16[b + 1]).to_f32().max(0.0);
                            sum[2] += half::f16::from_bits(rgba_f16[b + 2]).to_f32().max(0.0);
                            cnt += 1;
                        }
                    }
                    let inv = 1.0 / cnt.max(1) as f32;
                    let srgb = rec2020_to_srgb([sum[0] * inv, sum[1] * inv, sum[2] * inv]);
                    let idx = gy * dw + gx;
                    luma[idx] = srgb_luma(srgb);
                    if let Some(buf) = rgb8.as_mut() {
                        let o = idx * 3;
                        buf[o] = (srgb[0] * 255.0).round() as u8;
                        buf[o + 1] = (srgb[1] * 255.0).round() as u8;
                        buf[o + 2] = (srgb[2] * 255.0).round() as u8;
                    }
                }
            }
        }
        DecodedPixels::RawMosaic {
            samples,
            cfa,
            black_level,
            white_level,
            wb_coeffs,
            cam_to_rec2020,
        } => {
            let expected = w.checked_mul(h).ok_or(DetectError::InvalidImage)?;
            if samples.len() < expected {
                return Err(DetectError::InvalidImage);
            }
            let inv_range = [
                1.0 / (white_level[0] - black_level[0]).max(1.0),
                1.0 / (white_level[1] - black_level[1]).max(1.0),
                1.0 / (white_level[2] - black_level[2]).max(1.0),
            ];
            for gy in 0..dh {
                if gy.is_multiple_of(32) && cancel.load(Ordering::Acquire) {
                    return Err(DetectError::Cancelled);
                }
                let y0 = gy * h / dh;
                let y1 = ((gy + 1) * h / dh).max(y0 + 1).min(h);
                for gx in 0..dw {
                    let x0 = gx * w / dw;
                    let x1 = ((gx + 1) * w / dw).max(x0 + 1).min(w);
                    let (sy0, sy1, sx0, sx1) = if y1 - y0 < 2 || x1 - x0 < 2 {
                        (
                            y0.saturating_sub(1),
                            (y1 + 1).min(h),
                            x0.saturating_sub(1),
                            (x1 + 1).min(w),
                        )
                    } else {
                        (y0, y1, x0, x1)
                    };
                    let mut ch_sum = [0.0f32; 3];
                    let mut ch_cnt = [0u32; 3];
                    for sy in sy0..sy1 {
                        let row = sy * w;
                        for sx in sx0..sx1 {
                            let c = usize::from(cfa.color_at(sx, sy).min(2));
                            let v = ((f32::from(samples[row + sx]) - black_level[c])
                                * inv_range[c])
                                .max(0.0);
                            ch_sum[c] += v * wb_coeffs[c];
                            ch_cnt[c] += 1;
                        }
                    }
                    let cam = [
                        if ch_cnt[0] > 0 {
                            ch_sum[0] / ch_cnt[0] as f32
                        } else {
                            0.0
                        },
                        if ch_cnt[1] > 0 {
                            ch_sum[1] / ch_cnt[1] as f32
                        } else {
                            0.0
                        },
                        if ch_cnt[2] > 0 {
                            ch_sum[2] / ch_cnt[2] as f32
                        } else {
                            0.0
                        },
                    ];
                    let srgb = rec2020_to_srgb(cam_to_rec2020.mul_vec(cam));
                    let idx = gy * dw + gx;
                    luma[idx] = srgb_luma(srgb);
                    if let Some(buf) = rgb8.as_mut() {
                        let o = idx * 3;
                        buf[o] = (srgb[0] * 255.0).round() as u8;
                        buf[o + 1] = (srgb[1] * 255.0).round() as u8;
                        buf[o + 2] = (srgb[2] * 255.0).round() as u8;
                    }
                }
            }
        }
    }

    Ok((luma, rgb8))
}

#[inline]
pub(super) fn rec2020_to_srgb(rec: [f32; 3]) -> [f32; 3] {
    let lin = REC2020_TO_SRGB.mul_vec(rec);
    [
        linear_to_srgb(lin[0].clamp(0.0, 1.0)),
        linear_to_srgb(lin[1].clamp(0.0, 1.0)),
        linear_to_srgb(lin[2].clamp(0.0, 1.0)),
    ]
}

#[inline]
pub(super) fn srgb_luma(rgb: [f32; 3]) -> f32 {
    (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]).clamp(0.0, 1.0)
}

fn downsample_rgb8(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut dst = vec![0u8; dw * dh * 3];
    for dy in 0..dh {
        let y0 = dy * sh / dh;
        let y1 = ((dy + 1) * sh / dh).max(y0 + 1).min(sh);
        for dx in 0..dw {
            let x0 = dx * sw / dw;
            let x1 = ((dx + 1) * sw / dw).max(x0 + 1).min(sw);
            let mut sum = [0u32; 3];
            let mut cnt = 0u32;
            for sy in y0..y1 {
                let row = sy * sw;
                for sx in x0..x1 {
                    let b = (row + sx) * 3;
                    sum[0] += u32::from(src[b]);
                    sum[1] += u32::from(src[b + 1]);
                    sum[2] += u32::from(src[b + 2]);
                    cnt += 1;
                }
            }
            let c = cnt.max(1);
            let out = (dy * dw + dx) * 3;
            dst[out] = (sum[0] / c) as u8;
            dst[out + 1] = (sum[1] / c) as u8;
            dst[out + 2] = (sum[2] / c) as u8;
        }
    }
    dst
}

fn build_scene_thumb(luma: &[f32], w: usize, h: usize) -> SceneThumb {
    let mut grid = [0.0f32; THUMB_W * THUMB_H];
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for ty in 0..THUMB_H {
        let y0 = ty * h / THUMB_H;
        let y1 = ((ty + 1) * h / THUMB_H).max(y0 + 1).min(h);
        for tx in 0..THUMB_W {
            let x0 = tx * w / THUMB_W;
            let x1 = ((tx + 1) * w / THUMB_W).max(x0 + 1).min(w);
            let mut acc = 0.0f64;
            let mut cnt = 0u32;
            for sy in y0..y1 {
                let row = sy * w;
                for sx in x0..x1 {
                    acc += f64::from(luma[row + sx]);
                    cnt += 1;
                }
            }
            let v = (acc / f64::from(cnt.max(1))) as f32;
            grid[ty * THUMB_W + tx] = v;
            sum += f64::from(v);
            sum_sq += f64::from(v) * f64::from(v);
        }
    }
    let n = (THUMB_W * THUMB_H) as f64;
    let mean = (sum / n) as f32;
    let var = (sum_sq / n - f64::from(mean) * f64::from(mean)).max(0.0);
    SceneThumb {
        luma: grid,
        mean,
        std_dev: var.sqrt() as f32,
    }
}

struct SummedAreaTable {
    stride: usize,
    sum: Vec<f64>,
    sq: Vec<f64>,
}

impl SummedAreaTable {
    fn build(luma: &[f32], w: usize, h: usize) -> Self {
        let stride = w + 1;
        let mut sum = vec![0.0f64; stride * (h + 1)];
        let mut sq = vec![0.0f64; stride * (h + 1)];
        for y in 0..h {
            let mut row_sum = 0.0f64;
            let mut row_sq = 0.0f64;
            let src_row = y * w;
            let prev = y * stride;
            let curr = (y + 1) * stride;
            for x in 0..w {
                let v = f64::from(luma[src_row + x]);
                row_sum += v;
                row_sq += v * v;
                sum[curr + x + 1] = sum[prev + x + 1] + row_sum;
                sq[curr + x + 1] = sq[prev + x + 1] + row_sq;
            }
        }
        Self { stride, sum, sq }
    }

    #[inline]
    fn box_sums(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> (f64, f64, f64) {
        let a = y0 * self.stride + x0;
        let b = y0 * self.stride + x1;
        let c = y1 * self.stride + x0;
        let d = y1 * self.stride + x1;
        let s = self.sum[d] - self.sum[b] - self.sum[c] + self.sum[a];
        let q = self.sq[d] - self.sq[b] - self.sq[c] + self.sq[a];
        let n = ((x1 - x0) * (y1 - y0)) as f64;
        (s, q, n)
    }
}

struct RawDustHit {
    x: usize,
    y: usize,
    r_px: usize,
    score: f32,
}

fn dust_scales(w: usize, h: usize) -> Vec<usize> {
    let min_side = w.min(h);
    let max_r = (min_side / 8).clamp(4, 32);
    let fracs = [0.006f32, 0.010, 0.016, 0.024, 0.035, 0.048];
    let mut scales = Vec::with_capacity(fracs.len());
    for f in fracs {
        let r = ((f * h as f32).round() as usize).clamp(2, max_r);
        if !scales.contains(&r) {
            scales.push(r);
        }
    }
    if scales.is_empty() {
        scales.push(2);
    }
    scales
}

fn detect_dust_blobs(
    luma: &[f32],
    gw: u32,
    gh: u32,
    options: ScanOptions,
    cancel: &AtomicBool,
) -> Result<(Vec<FrameCandidate>, f32), DetectError> {
    let w = gw as usize;
    let h = gh as usize;
    let sat = SummedAreaTable::build(luma, w, h);
    let s = options.sensitivity.clamp(0.0, 1.0);
    let min_rel_drop = 0.065 - 0.035 * s;
    let min_abs_drop = 0.022 - 0.010 * s;
    let min_snr = 3.2 - 1.0 * s;
    let max_ring_std = 0.065 + 0.025 * s;

    let scales = dust_scales(w, h);
    let mut hits: Vec<RawDustHit> = Vec::new();
    let mut smooth_samples = 0u64;
    let mut total_samples = 0u64;

    for (scale_idx, &r_px) in scales.iter().enumerate() {
        if cancel.load(Ordering::Acquire) {
            return Err(DetectError::Cancelled);
        }
        let inner_r = ((r_px * 3) / 4).max(1);
        let mid_r = ((r_px * 5) / 4).max(inner_r + 1);
        let outer_r = (r_px * 2).max(mid_r + 2);
        let margin = outer_r + 1;
        if w <= margin * 2 || h <= margin * 2 {
            continue;
        }
        let step = (r_px / 2).max(1);
        for y in (margin..(h - margin)).step_by(step) {
            if y.is_multiple_of(64) && cancel.load(Ordering::Acquire) {
                return Err(DetectError::Cancelled);
            }
            for x in (margin..(w - margin)).step_by(step) {
                let (in_s, _, in_n) =
                    sat.box_sums(x - inner_r, y - inner_r, x + inner_r + 1, y + inner_r + 1);
                let (mid_s, mid_q, mid_n) =
                    sat.box_sums(x - mid_r, y - mid_r, x + mid_r + 1, y + mid_r + 1);
                let (out_s, out_q, out_n) =
                    sat.box_sums(x - outer_r, y - outer_r, x + outer_r + 1, y + outer_r + 1);

                let ring_n = (out_n - mid_n).max(1.0);
                let ring_mean = ((out_s - mid_s) / ring_n) as f32;
                let ring_var = ((out_q - mid_q) / ring_n - f64::from(ring_mean).powi(2)).max(0.0);
                let ring_std = ring_var.sqrt() as f32;

                if scale_idx == 1 || (scales.len() == 1 && scale_idx == 0) {
                    total_samples += 1;
                    if (0.20..=0.95).contains(&ring_mean) && ring_std <= 0.045 {
                        smooth_samples += 1;
                    }
                }

                if !(0.10..=0.985).contains(&ring_mean) || ring_std > max_ring_std {
                    continue;
                }
                let inner_mean = (in_s / in_n.max(1.0)) as f32;
                let drop = ring_mean - inner_mean;
                if drop < min_abs_drop {
                    continue;
                }
                let rel_drop = drop / ring_mean.max(0.10);
                let snr = drop / ring_std.max(0.006);
                if rel_drop >= min_rel_drop && snr >= min_snr {
                    hits.push(RawDustHit {
                        x,
                        y,
                        r_px,
                        score: rel_drop * snr.min(12.0),
                    });
                }
            }
        }
    }

    hits.sort_by(|a, b| b.score.total_cmp(&a.score));

    // Non-maximum suppression followed by 8-spoke radial enclosure & circularity verification.
    let mut kept: Vec<(f32, f32, f32)> = Vec::new();
    let mut verified: Vec<FrameCandidate> = Vec::new();

    for hit in hits {
        if verified.len() >= MAX_FRAME_DUST {
            break;
        }
        let hx = hit.x as f32;
        let hy = hit.y as f32;
        let hr = hit.r_px as f32;
        if kept
            .iter()
            .any(|&(kx, ky, kr)| (hx - kx).hypot(hy - ky) < hr.max(kr) * 1.4)
        {
            continue;
        }
        if let Some(cand) =
            verify_dust_candidate(luma, w, h, &hit, min_abs_drop, min_rel_drop, min_snr)
        {
            let cx = cand.sensor_uv[0] * w as f32;
            let cy = cand.sensor_uv[1] * h as f32;
            let cr = cand.radius * h as f32;
            if !kept
                .iter()
                .any(|&(kx, ky, kr)| (cx - kx).hypot(cy - ky) < cr.max(kr) * 1.1)
            {
                kept.push((cx, cy, cr));
                verified.push(cand);
            }
        }
    }

    let smooth_sky_score = if total_samples > 0 {
        (smooth_samples as f32 / total_samples as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };
    Ok((verified, smooth_sky_score))
}

fn verify_dust_candidate(
    luma: &[f32],
    w: usize,
    h: usize,
    hit: &RawDustHit,
    min_abs_drop: f32,
    min_rel_drop: f32,
    min_snr: f32,
) -> Option<FrameCandidate> {
    let r = hit.r_px as f32;
    let ring_r = (r * 1.75).max(3.0);
    let search = (hit.r_px as isize).clamp(1, 10);

    // Estimate local ring mean first around coarse peak so centroid weighting is clean.
    let mut ring_vals = [0.0f32; 8];
    for (k, slot) in ring_vals.iter_mut().enumerate() {
        let a = (k as f32) * (std::f32::consts::TAU / 8.0);
        *slot = sample_luma(
            luma,
            w,
            h,
            hit.x as f32 + a.cos() * ring_r,
            hit.y as f32 + a.sin() * ring_r,
        );
    }
    let coarse_ring = ring_vals.iter().sum::<f32>() / 8.0;

    // Refine centroid to intensity-weighted center of darkening within +/- search px.
    let mut wx = 0.0f32;
    let mut wy = 0.0f32;
    let mut w_sum = 0.0f32;
    for dy in -search..=search {
        let py = hit.y as isize + dy;
        if py < 1 || py >= (h as isize - 1) {
            continue;
        }
        for dx in -search..=search {
            let px = hit.x as isize + dx;
            if px < 1 || px >= (w as isize - 1) {
                continue;
            }
            if (dx * dx + dy * dy) as f32 > (r * 1.25).powi(2) {
                continue;
            }
            let deficit = (coarse_ring - luma[py as usize * w + px as usize]).max(0.0);
            if deficit > 0.005 {
                let wt = deficit * deficit;
                wx += (px as f32) * wt;
                wy += (py as f32) * wt;
                w_sum += wt;
            }
        }
    }
    if w_sum <= 1e-8 {
        return None;
    }
    let cx = wx / w_sum;
    let cy = wy / w_sum;

    // Re-sample 8 ring spokes around refined center.
    for (k, slot) in ring_vals.iter_mut().enumerate() {
        let a = (k as f32) * (std::f32::consts::TAU / 8.0);
        *slot = sample_luma(luma, w, h, cx + a.cos() * ring_r, cy + a.sin() * ring_r);
    }
    let ring_mean = ring_vals.iter().sum::<f32>() / 8.0;
    let ring_var = ring_vals
        .iter()
        .map(|&v| (v - ring_mean).powi(2))
        .sum::<f32>()
        / 8.0;
    let ring_std = ring_var.sqrt();

    let center_val = sample_luma(luma, w, h, cx, cy);
    let inner_r = (r * 0.45).max(0.75);
    let mut inner_sum = center_val;
    for k in 0..4 {
        let a = (k as f32) * std::f32::consts::FRAC_PI_2;
        inner_sum += sample_luma(luma, w, h, cx + a.cos() * inner_r, cy + a.sin() * inner_r);
    }
    let core_mean = inner_sum / 5.0;
    let drop = ring_mean - core_mean;
    let rel_drop = drop / ring_mean.max(0.10);
    let snr = drop / ring_std.max(0.006);
    if drop < min_abs_drop || rel_drop < min_rel_drop || snr < min_snr * 0.9 {
        return None;
    }

    // 8-spoke radial enclosure check (kills edges, horizons, wires, and text strokes).
    let enclosure_thresh = core_mean + drop * 0.38;
    let enclosed = ring_vals.iter().filter(|&&v| v >= enclosure_thresh).count();
    if enclosed < 7 {
        return None;
    }

    // Opposite-spoke step-edge rejection.
    let max_opp_diff = (0..4)
        .map(|k| (ring_vals[k] - ring_vals[k + 4]).abs())
        .fold(0.0f32, f32::max);
    if max_opp_diff > drop * 2.4 + 0.08 {
        return None;
    }

    // Estimate radial half-maximum extent along 4 axes to measure circularity and size.
    let half_target = ring_mean - (ring_mean - center_val).max(drop) * 0.45;
    let max_probe = (r * 2.4).clamp(4.0, 48.0);
    let mut axis_radii = [r; 4];
    for (axis, slot) in axis_radii.iter_mut().enumerate() {
        let a = (axis as f32) * std::f32::consts::FRAC_PI_4;
        let dx = a.cos();
        let dy = a.sin();
        // A missing crossing is an open line or edge. Substituting the
        // nominal filter radius here makes wire ends look circular.
        let mut r_pos = None;
        let mut r_neg = None;
        let mut d = 1.0f32;
        while d <= max_probe {
            if sample_luma(luma, w, h, cx + dx * d, cy + dy * d) >= half_target {
                r_pos = Some(d);
                break;
            }
            d += 0.75;
        }
        d = 1.0;
        while d <= max_probe {
            if sample_luma(luma, w, h, cx - dx * d, cy - dy * d) >= half_target {
                r_neg = Some(d);
                break;
            }
            d += 0.75;
        }
        *slot = 0.5 * (r_pos? + r_neg?);
    }
    let min_ax = axis_radii
        .iter()
        .copied()
        .fold(f32::INFINITY, f32::min)
        .max(0.75);
    let max_ax = axis_radii.iter().copied().fold(0.0f32, f32::max);
    let elongation = max_ax / min_ax;
    if elongation > 2.4 {
        return None;
    }

    let mean_r_px = axis_radii.iter().sum::<f32>() / 4.0;
    // Pad radius slightly so the seamless heal feather covers the soft dust penumbra.
    let radius_norm = ((mean_r_px * 1.45) / (h as f32)).max(0.005);
    if radius_norm > 0.065 {
        return None;
    }
    let symmetry = ((enclosed as f32 / 8.0) * (1.0 - ((elongation - 1.0) / 1.8).clamp(0.0, 0.6)))
        .clamp(0.0, 1.0);

    Some(FrameCandidate {
        kind: DefectKind::Dust,
        sensor_uv: [(cx + 0.5) / w as f32, (cy + 0.5) / h as f32],
        radius: radius_norm,
        contrast: rel_drop,
        snr,
        symmetry,
    })
}

#[inline]
fn sample_luma(luma: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let fx = x.clamp(0.0, (w - 1) as f32);
    let fy = y.clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let wx = fx - x0 as f32;
    let wy = fy - y0 as f32;
    let c00 = luma[y0 * w + x0];
    let c10 = luma[y0 * w + x1];
    let c01 = luma[y1 * w + x0];
    let c11 = luma[y1 * w + x1];
    let top = c00 + (c10 - c00) * wx;
    let bot = c01 + (c11 - c01) * wx;
    top + (bot - top) * wy
}
