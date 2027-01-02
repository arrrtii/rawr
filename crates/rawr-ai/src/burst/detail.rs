//! Local detail recovery registration and ranking across neighboring burst frames.
use super::detail_eval::{measure_sharpness, sharpness_grid_size, verify_content};
use super::{Patch, geometry, luma, sample, valid};
use image::RgbaImage;

/// Measured detail recovery evaluation comparing an aligned donor patch against
/// the selected base region.
#[derive(Clone, Copy, Debug)]
pub struct DetailMetrics {
    /// Sharpness estimate of the base region in `[0, 1]` (higher = sharper).
    pub base_sharpness: f32,
    /// Sharpness estimate of the aligned donor region in `[0, 1]` (higher = sharper).
    pub donor_sharpness: f32,
    /// Relative sharpness gain of the donor over the base (`donor / base`).
    pub sharpness_ratio: f32,
    /// Scale-matched structural similarity between base and donor in `[0, 1]`.
    pub similarity: f32,
    /// Combined ranking score in `[0, 1]`.
    pub score: f32,
}

/// Reason a candidate frame was rejected during detail recovery alignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DetailRejection {
    /// Selection or image bounds are invalid or too small.
    InvalidRegion,
    /// Donor could not be aligned or mapped outside image bounds.
    AlignmentFailed,
    /// Content inside the region changed (motion, occlusion, or expression change).
    ContentChanged,
    /// Donor is not meaningfully sharper than the base region.
    NotSharper,
}

/// Successful aligned detail recovery candidate.
#[derive(Clone, Copy, Debug)]
pub struct DetailMatch {
    pub patch: Patch,
    pub metrics: DetailMetrics,
}

struct DetailProbe {
    uv: [f32; 2],
    rgb: [f32; 3],
    weight: f32,
}

struct RefineConfig {
    step: [f32; 2],
    smooth_delta: [f32; 2],
    angle_base: f32,
    scale_base: f32,
    rounds: i32,
    shift_penalty: f32,
}

fn inside([x, y]: [f32; 2]) -> bool {
    (0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y)
}

fn valid_detail_area(base: &RgbaImage, area: [f32; 4]) -> bool {
    if !valid(area) || base.width().min(base.height()) < 16 {
        return false;
    }
    let [_, _, bw, bh] = geometry(area);
    let px_w = bw * base.width() as f32;
    let px_h = bh * base.height() as f32;
    px_w >= 6.0 && px_h >= 6.0 && bw * bh <= 0.65
}

fn sample_smooth(frame: &RgbaImage, uv: [f32; 2], delta: [f32; 2]) -> [f32; 3] {
    let c = sample(frame, uv);
    let offsets = [
        [-delta[0], 0.0],
        [delta[0], 0.0],
        [0.0, -delta[1]],
        [0.0, delta[1]],
    ];
    let mut acc = c.map(|v| v * 2.0);
    let mut w = 2.0f32;
    for [dx, dy] in offsets {
        let p = [uv[0] + dx, uv[1] + dy];
        if inside(p) {
            let rgb = sample(frame, p);
            for k in 0..3 {
                acc[k] += rgb[k];
            }
            w += 1.0;
        }
    }
    acc.map(|v| v / w)
}

fn build_probes(
    base: &RgbaImage,
    area: [f32; 4],
    radius: i32,
    extent: f32,
    smooth_delta: Option<[f32; 2]>,
) -> Vec<DetailProbe> {
    let [cx, cy, bw, bh] = geometry(area);
    let denom = radius.max(1) as f32;
    let mut probes = Vec::with_capacity(((radius * 2 + 1) * (radius * 2 + 1)) as usize);
    for j in -radius..=radius {
        for i in -radius..=radius {
            let nx = i as f32 / denom * extent;
            let ny = j as f32 / denom * extent;
            let uv = [cx + bw * 0.5 * nx, cy + bh * 0.5 * ny];
            if !inside(uv) {
                continue;
            }
            let rgb = match smooth_delta {
                Some(delta) => sample_smooth(base, uv, delta),
                None => sample(base, uv),
            };
            let weight = if nx.abs() <= 1.0 && ny.abs() <= 1.0 {
                1.6
            } else {
                1.0
            };
            probes.push(DetailProbe { uv, rgb, weight });
        }
    }
    probes
}

fn probe_cost(
    probes: &[DetailProbe],
    donor: &RgbaImage,
    patch: &Patch,
    smooth_delta: [f32; 2],
    shift_penalty: f32,
) -> f32 {
    let mut b_mean = [0.0f32; 3];
    let mut d_mean = [0.0f32; 3];
    let mut w_in = 0.0f32;
    let mut w_total = 0.0f32;
    let mut sampled = Vec::with_capacity(probes.len());
    for probe in probes {
        w_total += probe.weight;
        let uv = patch.map(probe.uv);
        if inside(uv) {
            let rgb = sample_smooth(donor, uv, smooth_delta);
            w_in += probe.weight;
            for k in 0..3 {
                b_mean[k] += probe.rgb[k] * probe.weight;
                d_mean[k] += rgb[k] * probe.weight;
            }
            sampled.push((probe, Some(rgb)));
        } else {
            sampled.push((probe, None));
        }
    }
    if w_in < w_total * 0.75 {
        return 1e6;
    }
    for k in 0..3 {
        b_mean[k] /= w_in;
        d_mean[k] /= w_in;
    }
    let mut sum = 0.0f32;
    for (probe, rgb) in sampled {
        let err = if let Some(rgb) = rgb {
            let bl = luma(std::array::from_fn(|k| probe.rgb[k] - b_mean[k]));
            let dl = luma(std::array::from_fn(|k| rgb[k] - d_mean[k]));
            let luma_err = (bl - dl).abs().min(48.0);
            let rgb_err = (0..3)
                .map(|k| ((probe.rgb[k] - b_mean[k]) - (rgb[k] - d_mean[k])).abs())
                .sum::<f32>()
                / 3.0;
            luma_err * 0.65 + rgb_err.min(48.0) * 0.35
        } else {
            48.0
        };
        sum += err * probe.weight;
    }
    let [cx, cy, _, _] = geometry(patch.area);
    let shift = (patch.origin[0] - cx).hypot(patch.origin[1] - cy);
    sum / w_total + shift * shift_penalty
}

fn coarse_global_shift(base: &RgbaImage, donor: &RgbaImage) -> [f32; 2] {
    let down = |img: &RgbaImage| {
        let (w, h) = img.dimensions();
        let k = (96.0 / w.max(h) as f32).min(1.0);
        image::imageops::thumbnail(
            img,
            (w as f32 * k).round().max(16.0) as u32,
            (h as f32 * k).round().max(16.0) as u32,
        )
    };
    let sb = down(base);
    let sd = down(donor);
    let (sw, sh) = (sb.width() as i32, sb.height() as i32);
    let mut pts = Vec::with_capacity(144);
    let mut mean_b = 0.0f32;
    for gy in 0..12 {
        for gx in 0..12 {
            let x = ((gx as f32 + 0.5) / 12.0 * 0.70 + 0.15) * (sw - 1) as f32;
            let y = ((gy as f32 + 0.5) / 12.0 * 0.70 + 0.15) * (sh - 1) as f32;
            let ix = x.round() as i32;
            let iy = y.round() as i32;
            let p = sb.get_pixel(ix as u32, iy as u32);
            let lum = luma([p[0] as f32, p[1] as f32, p[2] as f32]);
            mean_b += lum;
            pts.push((ix, iy, lum));
        }
    }
    mean_b /= pts.len() as f32;
    let range = (sw.min(sh) / 9).clamp(4, 10);
    let mut best = f32::INFINITY;
    let mut best_shift = [0.0f32, 0.0f32];
    for dy in -range..=range {
        for dx in -range..=range {
            let mut mean_d = 0.0f32;
            let mut count = 0usize;
            for &(x, y, _) in &pts {
                let nx = x + dx;
                let ny = y + dy;
                if (0..sd.width() as i32).contains(&nx) && (0..sd.height() as i32).contains(&ny) {
                    let p = sd.get_pixel(nx as u32, ny as u32);
                    mean_d += luma([p[0] as f32, p[1] as f32, p[2] as f32]);
                    count += 1;
                }
            }
            if count * 4 < pts.len() * 3 {
                continue;
            }
            mean_d /= count as f32;
            let mut err = 0.0f32;
            for &(x, y, lb) in &pts {
                let nx = x + dx;
                let ny = y + dy;
                if (0..sd.width() as i32).contains(&nx) && (0..sd.height() as i32).contains(&ny) {
                    let p = sd.get_pixel(nx as u32, ny as u32);
                    let ld = luma([p[0] as f32, p[1] as f32, p[2] as f32]);
                    err += ((lb - mean_b) - (ld - mean_d)).abs().min(48.0);
                } else {
                    err += 48.0;
                }
            }
            let cost = err / pts.len() as f32 + 0.02 * (dx.abs() + dy.abs()) as f32;
            if cost < best {
                best = cost;
                best_shift = [
                    dx as f32 / sd.width() as f32,
                    dy as f32 / sd.height() as f32,
                ];
            }
        }
    }
    best_shift
}

fn push_distinct_candidate(
    list: &mut Vec<(f32, [f32; 2])>,
    cost: f32,
    origin: [f32; 2],
    min_sep: [f32; 2],
    limit: usize,
) {
    if !cost.is_finite() || cost >= 1e5 {
        return;
    }
    if let Some(existing) = list.iter_mut().find(|(_, p)| {
        (p[0] - origin[0]).abs() < min_sep[0] && (p[1] - origin[1]).abs() < min_sep[1]
    }) {
        if cost < existing.0 {
            *existing = (cost, origin);
        }
        return;
    }
    list.push((cost, origin));
    list.sort_by(|a, b| a.0.total_cmp(&b.0));
    list.truncate(limit);
}

fn coarse_candidates(base: &RgbaImage, donor: &RgbaImage, template: Patch) -> Vec<Patch> {
    let [cx, cy, bw, bh] = geometry(template.area);
    let global = coarse_global_shift(base, donor);
    let mut seeds = vec![[cx, cy]];
    if global[0].hypot(global[1]) > 0.004 {
        let shifted = [cx + global[0], cy + global[1]];
        if inside(shifted) {
            seeds.push(shifted);
        }
    }
    let wide_smooth = [bw * 0.09, bh * 0.09];
    let wide_probes = build_probes(base, template.area, 4, 1.32, Some(wide_smooth));
    let wide_step = [
        (bw * 0.25).clamp(0.006, 0.014),
        (bh * 0.25).clamp(0.006, 0.014),
    ];
    let mut level_a = Vec::new();
    for seed in seeds {
        for j in -7i32..=7 {
            for i in -7i32..=7 {
                let mut cand = template;
                cand.origin = [
                    seed[0] + i as f32 * wide_step[0],
                    seed[1] + j as f32 * wide_step[1],
                ];
                if !inside(cand.origin) {
                    continue;
                }
                let cost = probe_cost(&wide_probes, donor, &cand, wide_smooth, 4.0);
                push_distinct_candidate(
                    &mut level_a,
                    cost,
                    cand.origin,
                    [wide_step[0] * 1.4, wide_step[1] * 1.4],
                    4,
                );
            }
        }
    }
    if level_a.is_empty() {
        level_a.push((0.0, [cx, cy]));
    }
    let med_smooth = [bw * 0.055, bh * 0.055];
    let med_probes = build_probes(base, template.area, 5, 1.30, Some(med_smooth));
    let med_step = [
        (bw / 9.0)
            .min(wide_step[0] * 0.45)
            .max(1.0 / donor.width() as f32),
        (bh / 9.0)
            .min(wide_step[1] * 0.45)
            .max(1.0 / donor.height() as f32),
    ];
    let mut level_b = Vec::new();
    for (_, origin) in level_a {
        for j in -4i32..=4 {
            for i in -4i32..=4 {
                let mut cand = template;
                cand.origin = [
                    origin[0] + i as f32 * med_step[0],
                    origin[1] + j as f32 * med_step[1],
                ];
                if !inside(cand.origin) {
                    continue;
                }
                let cost = probe_cost(&med_probes, donor, &cand, med_smooth, 2.0);
                push_distinct_candidate(
                    &mut level_b,
                    cost,
                    cand.origin,
                    [med_step[0] * 1.5, med_step[1] * 1.5],
                    2,
                );
            }
        }
    }
    level_b
        .into_iter()
        .map(|(_, origin)| {
            let mut p = template;
            p.origin = origin;
            p
        })
        .collect()
}

fn refine_similarity(
    probes: &[DetailProbe],
    donor: &RgbaImage,
    mut patch: Patch,
    cfg: &RefineConfig,
) -> (Patch, f32) {
    let min_step = [0.15 / donor.width() as f32, 0.15 / donor.height() as f32];
    let mut step = cfg.step;
    let mut best = probe_cost(probes, donor, &patch, cfg.smooth_delta, cfg.shift_penalty);
    for round in 0..cfg.rounds {
        let range = if round == 0 { 3 } else { 2 };
        let mut winner = patch;
        for j in -range..=range {
            for i in -range..=range {
                let mut cand = patch;
                cand.origin[0] += i as f32 * step[0];
                cand.origin[1] += j as f32 * step[1];
                let cost = probe_cost(probes, donor, &cand, cfg.smooth_delta, cfg.shift_penalty);
                if cost < best {
                    best = cost;
                    winner = cand;
                }
            }
        }
        patch = winner;
        let a_delta = cfg.angle_base * 0.5f32.powi(round);
        let s_delta = cfg.scale_base * 0.5f32.powi(round);
        let a_range = if round == 0 && cfg.angle_base >= 0.02 {
            2
        } else {
            1
        };
        let mut winner = patch;
        for a in -a_range..=a_range {
            for s in -1..=1 {
                if a == 0 && s == 0 {
                    continue;
                }
                let mut cand = patch;
                cand.angle += a as f32 * a_delta;
                let factor = 1.0 + s as f32 * s_delta;
                cand.scale = [patch.scale[0] * factor, patch.scale[1] * factor];
                if cand.angle.abs() > 0.22 || !(0.82..=1.22).contains(&cand.scale[0]) {
                    continue;
                }
                let cost = probe_cost(probes, donor, &cand, cfg.smooth_delta, cfg.shift_penalty);
                if cost < best {
                    best = cost;
                    winner = cand;
                }
            }
        }
        patch = winner;
        step = [
            (step[0] * 0.4).max(min_step[0]),
            (step[1] * 0.4).max(min_step[1]),
        ];
    }
    // Final translation polish after rotation/scale settle.
    let mut winner = patch;
    for j in -1i32..=1 {
        for i in -1i32..=1 {
            let mut cand = patch;
            cand.origin[0] += i as f32 * step[0];
            cand.origin[1] += j as f32 * step[1];
            let cost = probe_cost(probes, donor, &cand, cfg.smooth_delta, cfg.shift_penalty);
            if cost < best {
                best = cost;
                winner = cand;
            }
        }
    }
    (winner, best)
}

fn corners_inside(patch: &Patch) -> bool {
    let [cx, cy, bw, bh] = geometry(patch.area);
    for sx in [-0.5, 0.5] {
        for sy in [-0.5, 0.5] {
            if !inside(patch.map([cx + sx * bw, cy + sy * bh])) {
                return false;
            }
        }
    }
    true
}

fn fit_bias(probes: &[DetailProbe], donor: &RgbaImage, patch: &mut Patch) -> bool {
    let mut residuals = Vec::with_capacity(probes.len());
    for probe in probes {
        let uv = patch.map(probe.uv);
        if inside(uv) {
            let rgb = sample(donor, uv);
            residuals.push(std::array::from_fn::<_, 3, _>(|k| probe.rgb[k] - rgb[k]));
        }
    }
    if residuals.len() * 4 < probes.len() * 3 {
        return false;
    }
    for k in 0..3 {
        residuals.sort_unstable_by(|a, b| a[k].total_cmp(&b[k]));
        patch.bias[k] = residuals[residuals.len() / 2][k].clamp(-22.0, 22.0);
    }
    true
}

/// Measure noise-compensated sharpness in `[0, 1]` for a selected detail region.
pub fn detail_sharpness(frame: &RgbaImage, area: [f32; 4]) -> Option<f32> {
    if !valid_detail_area(frame, area) {
        return None;
    }
    let patch = Patch::from_detail(area)?;
    let grid = sharpness_grid_size(frame, area);
    Some(measure_sharpness(frame, &patch, grid).norm)
}

/// Align a neighboring frame to recover a sharper version of the selected detail.
/// Rejects motion, occlusion, expression changes, poor seams, and frames that
/// are not meaningfully sharper than the base.
pub fn align_detail(
    base: &RgbaImage,
    donor: &RgbaImage,
    area: [f32; 4],
) -> Result<DetailMatch, DetailRejection> {
    if !valid_detail_area(base, area) || donor.width().min(donor.height()) < 16 {
        return Err(DetailRejection::InvalidRegion);
    }
    let mut template = Patch::from_detail(area).ok_or(DetailRejection::InvalidRegion)?;
    template.aspect = donor.width() as f32 / donor.height() as f32;

    let candidates = coarse_candidates(base, donor, template);
    let fine_smooth = [1.0 / donor.width() as f32, 1.0 / donor.height() as f32];
    let fine_probes = build_probes(base, area, 8, 1.28, Some(fine_smooth));
    if fine_probes.len() < 36 {
        return Err(DetailRejection::InvalidRegion);
    }
    let [_, _, bw, bh] = geometry(area);
    let cfg = RefineConfig {
        step: [
            (bw / 14.0).min(0.008).max(1.5 / donor.width() as f32),
            (bh / 14.0).min(0.008).max(1.5 / donor.height() as f32),
        ],
        smooth_delta: fine_smooth,
        angle_base: 0.036,
        scale_base: 0.025,
        rounds: 4,
        shift_penalty: 0.5,
    };
    let mut best_fit: Option<(Patch, f32)> = None;
    for candidate in candidates {
        let (refined, cost) = refine_similarity(&fine_probes, donor, candidate, &cfg);
        if best_fit.as_ref().is_none_or(|(_, best)| cost < *best) {
            best_fit = Some((refined, cost));
        }
    }
    let (mut patch, cost) = best_fit.ok_or(DetailRejection::AlignmentFailed)?;
    if !cost.is_finite() || cost >= 1e5 || !corners_inside(&patch) {
        return Err(DetailRejection::AlignmentFailed);
    }
    let bias_probes = build_probes(base, area, 7, 1.24, None);
    if !fit_bias(&bias_probes, donor, &mut patch) {
        return Err(DetailRejection::AlignmentFailed);
    }
    let content = verify_content(base, donor, &patch).ok_or(DetailRejection::ContentChanged)?;

    let grid = sharpness_grid_size(base, area);
    let identity = Patch::from_detail(area).ok_or(DetailRejection::InvalidRegion)?;
    let base_sharp = measure_sharpness(base, &identity, grid);
    let donor_sharp = measure_sharpness(donor, &patch, grid);
    let sharpness_ratio = donor_sharp.raw / base_sharp.raw.max(1e-3);
    let axis_degraded = base_sharp
        .axes
        .iter()
        .zip(donor_sharp.axes.iter())
        .any(|(&b, &d)| b >= 3.0 && d < b * 0.90);
    if sharpness_ratio < 1.08 || donor_sharp.raw - base_sharp.raw < 1.2 || axis_degraded {
        return Err(DetailRejection::NotSharper);
    }

    let gain = (sharpness_ratio - 1.0).max(0.0);
    let sharp_component = gain / (gain + 0.55);
    let seam_quality = (1.0 - content.seam_diff / 15.0).clamp(0.0, 1.0);
    let score =
        (0.55 * sharp_component + 0.30 * content.similarity + 0.15 * seam_quality).clamp(0.0, 1.0);
    patch.quality = score;

    Ok(DetailMatch {
        patch,
        metrics: DetailMetrics {
            base_sharpness: base_sharp.norm,
            donor_sharpness: donor_sharp.norm,
            sharpness_ratio,
            similarity: content.similarity,
            score,
        },
    })
}

/// Polish an already-accepted detail patch at full native resolution.
/// Falls back to the original patch if refinement does not improve alignment.
pub fn refine_detail_patch(base: &RgbaImage, donor: &RgbaImage, mut patch: Patch) -> Patch {
    if base
        .width()
        .min(base.height())
        .min(donor.width())
        .min(donor.height())
        < 16
    {
        return patch;
    }
    patch.aspect = donor.width() as f32 / donor.height() as f32;
    let smooth_delta = [1.0 / donor.width() as f32, 1.0 / donor.height() as f32];
    let probes = build_probes(base, patch.area, 8, 1.24, Some(smooth_delta));
    if probes.len() < 36 {
        return patch;
    }
    let baseline = probe_cost(&probes, donor, &patch, smooth_delta, 0.0);
    let cfg = RefineConfig {
        step: [2.0 / donor.width() as f32, 2.0 / donor.height() as f32],
        smooth_delta,
        angle_base: 0.006,
        scale_base: 0.005,
        rounds: 3,
        shift_penalty: 0.0,
    };
    let (mut refined, cost) = refine_similarity(&probes, donor, patch, &cfg);
    let bias_probes = build_probes(base, patch.area, 7, 1.24, None);
    if cost <= baseline && corners_inside(&refined) && fit_bias(&bias_probes, donor, &mut refined) {
        refined
    } else {
        patch
    }
}
