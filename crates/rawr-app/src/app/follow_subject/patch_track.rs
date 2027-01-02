//! Click-to-track arbitrary detail alignment across frames using a fast,
//! exposure-invariant multi-scale ZNCC pyramid with ambiguity and flat-region rejection.

use super::types::{CandidateChoice, MatchMethod, MatchState};
use crate::i18n::tr;
use image::RgbaImage;
use rawr_ai::burst::detail_sharpness;
use std::sync::atomic::{AtomicBool, Ordering};

const GRID_SIDE: usize = 9;
const GRID_LEN: usize = GRID_SIDE * GRID_SIDE;
const COARSE_MAX_EDGE: u32 = 160;
const MID_MAX_EDGE: u32 = 480;

/// Outcome of tracking a clicked local detail patch into one target frame.
pub(super) struct DetailTrackOutput {
    pub state: MatchState,
    pub sharpness: Option<f32>,
}

struct PatchTemplate {
    /// Zero-mean unit-norm luminance samples.
    luma: [f32; GRID_LEN],
    /// Zero-mean unit-norm RG chroma samples.
    rg: [f32; GRID_LEN],
    /// Zero-mean unit-norm BY chroma samples.
    by: [f32; GRID_LEN],
    has_chroma: bool,
    /// Relative offsets from center in normalized UV units.
    offsets: [[f32; 2]; GRID_LEN],
}

#[derive(Clone, Copy)]
struct Peak {
    uv: [f32; 2],
    scale: f32,
    score: f32,
}

fn inside(uv: [f32; 2]) -> bool {
    (0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1])
}

fn sample_rgb(img: &RgbaImage, uv: [f32; 2]) -> [f32; 3] {
    let w = img.width();
    let h = img.height();
    if w == 0 || h == 0 {
        return [0.0; 3];
    }
    let x = (uv[0] * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let y = (uv[1] * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = x.floor() as u32;
    let y0 = y.floor() as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let wx = x - x0 as f32;
    let wy = y - y0 as f32;
    let p00 = img.get_pixel(x0, y0).0;
    let p10 = img.get_pixel(x1, y0).0;
    let p01 = img.get_pixel(x0, y1).0;
    let p11 = img.get_pixel(x1, y1).0;
    std::array::from_fn(|k| {
        let top = f32::from(p00[k]) * (1.0 - wx) + f32::from(p10[k]) * wx;
        let bot = f32::from(p01[k]) * (1.0 - wx) + f32::from(p11[k]) * wx;
        top * (1.0 - wy) + bot * wy
    })
}

#[inline]
fn rgb_to_luma_chroma([r, g, b]: [f32; 3]) -> (f32, f32, f32) {
    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let rg = r - g;
    let by = b - 0.5 * (r + g);
    (y, rg, by)
}

fn normalize_zero_mean(arr: &mut [f32; GRID_LEN], min_std: f32) -> bool {
    let mean = arr.iter().sum::<f32>() / GRID_LEN as f32;
    let mut var = 0.0f32;
    for v in arr.iter_mut() {
        *v -= mean;
        var += *v * *v;
    }
    let std = (var / GRID_LEN as f32).sqrt();
    if !std.is_finite() || std < min_std {
        arr.fill(0.0);
        return false;
    }
    let inv = 1.0 / var.sqrt();
    for v in arr.iter_mut() {
        *v *= inv;
    }
    true
}

impl PatchTemplate {
    fn extract(img: &RgbaImage, center_uv: [f32; 2], half_extent_uv: [f32; 2]) -> Option<Self> {
        let mut luma = [0.0f32; GRID_LEN];
        let mut rg = [0.0f32; GRID_LEN];
        let mut by = [0.0f32; GRID_LEN];
        let mut offsets = [[0.0f32; 2]; GRID_LEN];
        let half_grid = (GRID_SIDE / 2) as f32;

        for j in 0..GRID_SIDE {
            let ny = (j as f32 - half_grid) / half_grid;
            for i in 0..GRID_SIDE {
                let nx = (i as f32 - half_grid) / half_grid;
                let off = [nx * half_extent_uv[0], ny * half_extent_uv[1]];
                let uv = [center_uv[0] + off[0], center_uv[1] + off[1]];
                let clamped = [uv[0].clamp(0.0, 1.0), uv[1].clamp(0.0, 1.0)];
                let (y, c1, c2) = rgb_to_luma_chroma(sample_rgb(img, clamped));
                let idx = j * GRID_SIDE + i;
                luma[idx] = y;
                rg[idx] = c1;
                by[idx] = c2;
                offsets[idx] = off;
            }
        }

        // Reject completely flat regions (blank wall/sky) with almost no texture energy.
        let luma_ok = normalize_zero_mean(&mut luma, 4.5);
        let rg_ok = normalize_zero_mean(&mut rg, 5.0);
        let by_ok = normalize_zero_mean(&mut by, 5.0);
        if !luma_ok && !rg_ok && !by_ok {
            return None;
        }
        Some(Self {
            luma,
            rg,
            by,
            has_chroma: rg_ok || by_ok,
            offsets,
        })
    }

    /// Evaluates exposure-invariant zero-mean normalized cross-correlation in `[-1, 1]`.
    fn score(&self, target: &RgbaImage, center_uv: [f32; 2], scale: f32) -> f32 {
        let mut ly = [0.0f32; GRID_LEN];
        let mut lrg = [0.0f32; GRID_LEN];
        let mut lby = [0.0f32; GRID_LEN];
        let mut inside_count = 0usize;

        for (idx, &offset) in self.offsets.iter().enumerate() {
            let uv = [
                center_uv[0] + offset[0] * scale,
                center_uv[1] + offset[1] * scale,
            ];
            if !inside(uv) {
                continue;
            }
            inside_count += 1;
            let (y, c1, c2) = rgb_to_luma_chroma(sample_rgb(target, uv));
            ly[idx] = y;
            lrg[idx] = c1;
            lby[idx] = c2;
        }
        if inside_count * 4 < GRID_LEN * 3 {
            return -1.0;
        }

        let corr = |tpl: &[f32; GRID_LEN], buf: &[f32; GRID_LEN], min_std: f32| -> Option<f32> {
            let mean = buf.iter().sum::<f32>() / GRID_LEN as f32;
            let mut var = 0.0f32;
            let mut dot = 0.0f32;
            for (&a, &b) in tpl.iter().zip(buf.iter()) {
                let d = b - mean;
                var += d * d;
                dot += a * d;
            }
            let std = (var / GRID_LEN as f32).sqrt();
            if std < min_std {
                return None;
            }
            Some((dot / var.sqrt()).clamp(-1.0, 1.0))
        };

        let y_corr = corr(&self.luma, &ly, 3.0).unwrap_or(-1.0);
        if !self.has_chroma {
            return y_corr;
        }
        let rg_corr = corr(&self.rg, &lrg, 3.5);
        let by_corr = corr(&self.by, &lby, 3.5);
        match (rg_corr, by_corr) {
            (Some(a), Some(b)) => 0.72 * y_corr + 0.14 * a + 0.14 * b,
            (Some(a), None) | (None, Some(a)) => 0.80 * y_corr + 0.20 * a,
            (None, None) => y_corr,
        }
    }
}

fn downsample(img: &RgbaImage, max_edge: u32) -> RgbaImage {
    let (w, h) = img.dimensions();
    if w.max(h) <= max_edge {
        return img.clone();
    }
    let scale = max_edge as f32 / w.max(h) as f32;
    let nw = (w as f32 * scale).round().max(16.0) as u32;
    let nh = (h as f32 * scale).round().max(16.0) as u32;
    image::imageops::thumbnail(img, nw, nh)
}

fn coarse_global_shift(base_small: &RgbaImage, target_small: &RgbaImage) -> [f32; 2] {
    let (sw, sh) = (base_small.width() as i32, base_small.height() as i32);
    let (tw, th) = (target_small.width() as i32, target_small.height() as i32);
    if sw < 16 || sh < 16 || tw < 16 || th < 16 {
        return [0.0, 0.0];
    }
    let mut pts = Vec::with_capacity(100);
    let mut mean_b = 0.0f32;
    for gy in 0..10 {
        for gx in 0..10 {
            let x = ((gx as f32 + 0.5) / 10.0 * 0.70 + 0.15) * (sw - 1) as f32;
            let y = ((gy as f32 + 0.5) / 10.0 * 0.70 + 0.15) * (sh - 1) as f32;
            let ix = x.round() as i32;
            let iy = y.round() as i32;
            let p = base_small.get_pixel(ix as u32, iy as u32).0;
            let (lum, _, _) =
                rgb_to_luma_chroma([f32::from(p[0]), f32::from(p[1]), f32::from(p[2])]);
            mean_b += lum;
            pts.push((ix, iy, lum));
        }
    }
    mean_b /= pts.len() as f32;

    let range = (sw.min(sh) / 8).clamp(4, 12);
    let mut best = f32::INFINITY;
    let mut best_shift = [0.0f32, 0.0f32];
    for dy in (-range..=range).step_by(2) {
        for dx in (-range..=range).step_by(2) {
            let mut mean_t = 0.0f32;
            let mut cnt = 0usize;
            for &(x, y, _) in &pts {
                let nx = x + dx;
                let ny = y + dy;
                if (0..tw).contains(&nx) && (0..th).contains(&ny) {
                    let p = target_small.get_pixel(nx as u32, ny as u32).0;
                    mean_t += 0.2126 * f32::from(p[0])
                        + 0.7152 * f32::from(p[1])
                        + 0.0722 * f32::from(p[2]);
                    cnt += 1;
                }
            }
            if cnt * 4 < pts.len() * 3 {
                continue;
            }
            mean_t /= cnt as f32;
            let mut err = 0.0f32;
            for &(x, y, lb) in &pts {
                let nx = x + dx;
                let ny = y + dy;
                if (0..tw).contains(&nx) && (0..th).contains(&ny) {
                    let p = target_small.get_pixel(nx as u32, ny as u32).0;
                    let lt = 0.2126 * f32::from(p[0])
                        + 0.7152 * f32::from(p[1])
                        + 0.0722 * f32::from(p[2]);
                    err += ((lb - mean_b) - (lt - mean_t)).abs().min(48.0);
                } else {
                    err += 48.0;
                }
            }
            let cost = err / pts.len() as f32 + 0.02 * (dx.abs() + dy.abs()) as f32;
            if cost < best {
                best = cost;
                best_shift = [dx as f32 / tw as f32, dy as f32 / th as f32];
            }
        }
    }
    best_shift
}

fn push_distinct_peak(list: &mut Vec<Peak>, peak: Peak, min_sep: [f32; 2], limit: usize) {
    if !peak.score.is_finite() || peak.score <= -0.5 {
        return;
    }
    if let Some(existing) = list.iter_mut().find(|p| {
        (p.uv[0] - peak.uv[0]).abs() < min_sep[0] && (p.uv[1] - peak.uv[1]).abs() < min_sep[1]
    }) {
        if peak.score > existing.score {
            *existing = peak;
        }
        return;
    }
    list.push(peak);
    list.sort_by(|a, b| b.score.total_cmp(&a.score));
    list.truncate(limit);
}

fn detail_box_uv(center: [f32; 2], half_extent: [f32; 2], scale: f32) -> [f32; 4] {
    let hw = (half_extent[0] * scale).clamp(0.01, 0.40);
    let hh = (half_extent[1] * scale).clamp(0.01, 0.40);
    let u0 = (center[0] - hw).clamp(0.0, 0.98);
    let v0 = (center[1] - hh).clamp(0.0, 0.98);
    let u1 = (center[0] + hw).clamp(u0 + 0.01, 1.0);
    let v1 = (center[1] + hh).clamp(v0 + 0.01, 1.0);
    [u0, v0, u1, v1]
}

/// Computes normalized detail box half-extents for a square pixel patch around a point.
pub(super) fn square_patch_half_extent(dims: [u32; 2], frac_short_edge: f32) -> [f32; 2] {
    let w = dims[0].max(1) as f32;
    let h = dims[1].max(1) as f32;
    let short = w.min(h);
    let half_px = (short * frac_short_edge.clamp(0.03, 0.22)).max(10.0);
    [
        (half_px / w).clamp(0.02, 0.25),
        (half_px / h).clamp(0.02, 0.25),
    ]
}

/// Tracks a clicked local detail patch from `ref_img` into `target_img`.
/// Returns `Matched`, `Ambiguous` (with competing candidate peaks), or `Missing`.
pub(super) fn track_detail_patch(
    ref_img: &RgbaImage,
    target_img: &RgbaImage,
    ref_uv: [f32; 2],
    half_extent_uv: [f32; 2],
    prior_seeds: &[[f32; 2]],
    cancel: &AtomicBool,
) -> DetailTrackOutput {
    if !inside(ref_uv)
        || ref_img.width().min(ref_img.height()) < 24
        || target_img.width().min(target_img.height()) < 24
    {
        return DetailTrackOutput {
            state: MatchState::Missing {
                reason: tr("Detail location is outside image bounds.").to_owned(),
            },
            sharpness: None,
        };
    }

    let ref_small = downsample(ref_img, COARSE_MAX_EDGE);
    let tgt_small = downsample(target_img, COARSE_MAX_EDGE);

    let Some(coarse_tpl) = PatchTemplate::extract(&ref_small, ref_uv, half_extent_uv) else {
        return DetailTrackOutput {
            state: MatchState::Missing {
                reason: tr("Selected detail has too little texture to track reliably.").to_owned(),
            },
            sharpness: None,
        };
    };
    let Some(fine_tpl) = PatchTemplate::extract(ref_img, ref_uv, half_extent_uv) else {
        return DetailTrackOutput {
            state: MatchState::Missing {
                reason: tr("Selected detail has too little texture to track reliably.").to_owned(),
            },
            sharpness: None,
        };
    };

    // Build initial seeds: original location + global camera shift + any face-alignment priors.
    let global = coarse_global_shift(&ref_small, &tgt_small);
    let mut seeds = vec![ref_uv];
    let global_uv = [ref_uv[0] + global[0], ref_uv[1] + global[1]];
    if inside(global_uv) && global[0].hypot(global[1]) > 0.006 {
        seeds.push(global_uv);
    }
    for &seed in prior_seeds {
        if inside(seed) {
            seeds.push(seed);
        }
    }

    let step_coarse = [
        (half_extent_uv[0] * 0.45).clamp(0.012, 0.032),
        (half_extent_uv[1] * 0.45).clamp(0.012, 0.032),
    ];
    let sep_coarse = [
        (half_extent_uv[0] * 1.25).max(0.035),
        (half_extent_uv[1] * 1.25).max(0.035),
    ];
    let mut coarse_peaks: Vec<Peak> = Vec::new();

    for seed in seeds {
        if cancel.load(Ordering::Acquire) {
            return DetailTrackOutput {
                state: MatchState::Missing {
                    reason: tr("Cancelled").to_owned(),
                },
                sharpness: None,
            };
        }
        for j in -10i32..=10 {
            for i in -10i32..=10 {
                let uv = [
                    seed[0] + i as f32 * step_coarse[0],
                    seed[1] + j as f32 * step_coarse[1],
                ];
                if !inside(uv) {
                    continue;
                }
                let score = coarse_tpl.score(&tgt_small, uv, 1.0);
                push_distinct_peak(
                    &mut coarse_peaks,
                    Peak {
                        uv,
                        scale: 1.0,
                        score,
                    },
                    sep_coarse,
                    5,
                );
            }
        }
    }

    // Light full-frame coarse sweep so large reframing and distant repeating motifs are found.
    let sweep_step = [
        (half_extent_uv[0] * 0.85).clamp(0.04, 0.08),
        (half_extent_uv[1] * 0.85).clamp(0.04, 0.08),
    ];
    let mut sv = half_extent_uv[1].min(0.45);
    while sv <= 1.0 - half_extent_uv[1].min(0.45) + 1e-4 {
        if cancel.load(Ordering::Acquire) {
            return DetailTrackOutput {
                state: MatchState::Missing {
                    reason: tr("Cancelled").to_owned(),
                },
                sharpness: None,
            };
        }
        let mut su = half_extent_uv[0].min(0.45);
        while su <= 1.0 - half_extent_uv[0].min(0.45) + 1e-4 {
            let score = coarse_tpl.score(&tgt_small, [su, sv], 1.0);
            push_distinct_peak(
                &mut coarse_peaks,
                Peak {
                    uv: [su, sv],
                    scale: 1.0,
                    score,
                },
                sep_coarse,
                6,
            );
            su += sweep_step[0];
        }
        sv += sweep_step[1];
    }

    if coarse_peaks.is_empty() {
        return DetailTrackOutput {
            state: MatchState::Missing {
                reason: tr("Detail not found in this frame.").to_owned(),
            },
            sharpness: None,
        };
    }

    // Level 2: Medium-resolution local translation + scale search around top coarse peaks.
    let ref_mid = downsample(ref_img, MID_MAX_EDGE);
    let tgt_mid = downsample(target_img, MID_MAX_EDGE);
    let mid_tpl = PatchTemplate::extract(&ref_mid, ref_uv, half_extent_uv).unwrap_or(coarse_tpl);
    let step_mid = [
        (step_coarse[0] * 0.35).max(1.5 / tgt_mid.width() as f32),
        (step_coarse[1] * 0.35).max(1.5 / tgt_mid.height() as f32),
    ];
    let mut mid_peaks: Vec<Peak> = Vec::new();
    for peak in coarse_peaks {
        if cancel.load(Ordering::Acquire) {
            return DetailTrackOutput {
                state: MatchState::Missing {
                    reason: tr("Cancelled").to_owned(),
                },
                sharpness: None,
            };
        }
        let mut best_local = Peak {
            uv: peak.uv,
            scale: 1.0,
            score: -1.0,
        };
        for scale in [0.91f32, 1.0, 1.10] {
            for j in -3i32..=3 {
                for i in -3i32..=3 {
                    let uv = [
                        peak.uv[0] + i as f32 * step_mid[0],
                        peak.uv[1] + j as f32 * step_mid[1],
                    ];
                    if !inside(uv) {
                        continue;
                    }
                    let score = mid_tpl.score(&tgt_mid, uv, scale);
                    if score > best_local.score {
                        best_local = Peak { uv, scale, score };
                    }
                }
            }
        }
        push_distinct_peak(&mut mid_peaks, best_local, sep_coarse, 4);
    }

    // Level 3: Full analysis resolution fine subpixel + scale polish.
    let inv_w = 1.0 / target_img.width() as f32;
    let inv_h = 1.0 / target_img.height() as f32;
    let mut fine_peaks: Vec<Peak> = Vec::new();
    for cand in mid_peaks {
        if cancel.load(Ordering::Acquire) {
            return DetailTrackOutput {
                state: MatchState::Missing {
                    reason: tr("Cancelled").to_owned(),
                },
                sharpness: None,
            };
        }
        let mut best = Peak {
            uv: cand.uv,
            scale: cand.scale,
            score: fine_tpl.score(target_img, cand.uv, cand.scale),
        };
        for step_px in [3.0f32, 1.25, 0.45] {
            let center = best.uv;
            for j in -2i32..=2 {
                for i in -2i32..=2 {
                    let uv = [
                        center[0] + i as f32 * step_px * inv_w,
                        center[1] + j as f32 * step_px * inv_h,
                    ];
                    if !inside(uv) {
                        continue;
                    }
                    let score = fine_tpl.score(target_img, uv, best.scale);
                    if score > best.score {
                        best = Peak {
                            uv,
                            scale: best.scale,
                            score,
                        };
                    }
                }
            }
        }
        // Small scale polish at converged position.
        let base_scale = best.scale;
        for ds in [-0.04f32, 0.04] {
            let s = (base_scale + ds).clamp(0.75, 1.35);
            let score = fine_tpl.score(target_img, best.uv, s);
            if score > best.score {
                best.scale = s;
                best.score = score;
            }
        }
        push_distinct_peak(&mut fine_peaks, best, sep_coarse, 3);
    }

    let Some(winner) = fine_peaks.first().copied() else {
        return DetailTrackOutput {
            state: MatchState::Missing {
                reason: tr("Detail not found in this frame.").to_owned(),
            },
            sharpness: None,
        };
    };

    let runner_score = fine_peaks.get(1).map_or(-1.0, |p| p.score);
    let ambiguous_peak = (runner_score >= 0.70 && runner_score >= winner.score - 0.045)
        || (runner_score >= winner.score - 0.06 && winner.score < 0.88);

    if winner.score < 0.56 {
        return DetailTrackOutput {
            state: MatchState::Missing {
                reason: tr("Detail could not be matched (occluded, out of frame, or changed).")
                    .to_owned(),
            },
            sharpness: None,
        };
    }

    if ambiguous_peak || winner.score < 0.70 {
        let candidates = fine_peaks
            .iter()
            .take(3)
            .enumerate()
            .map(|(idx, p)| CandidateChoice {
                label: tr_format!("Match {0}", idx + 1),
                anchor_uv: p.uv,
                box_uv: Some(detail_box_uv(p.uv, half_extent_uv, p.scale)),
                face_idx: None,
                score: p.score.clamp(0.0, 1.0),
            })
            .collect();
        let reason = if ambiguous_peak {
            tr("Repeating pattern or similar detail found in multiple places — pick the right match.")
                .to_owned()
        } else {
            tr("Low-confidence detail match — confirm a candidate or place manually.").to_owned()
        };
        return DetailTrackOutput {
            state: MatchState::Ambiguous { candidates, reason },
            sharpness: None,
        };
    }

    let matched_box = detail_box_uv(winner.uv, half_extent_uv, winner.scale);
    let sharpness = detail_sharpness(target_img, matched_box);
    DetailTrackOutput {
        state: MatchState::Matched {
            anchor_uv: winner.uv,
            feature_uv: [
                half_extent_uv[0] * 2.0 * winner.scale,
                half_extent_uv[1] * 2.0 * winner.scale,
            ],
            face_idx: None,
            confidence: winner.score.clamp(0.0, 1.0),
            scale_ratio: winner.scale.clamp(0.5, 2.0),
            method: MatchMethod::LocalPatch,
        },
        sharpness,
    }
}
