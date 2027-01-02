//! Coarse non-monotonic sky/foreground mask refinement (branches, spires, canopy gaps, arches).

use super::features::{CoarseFrame, rgb_dist};
use super::horizon::HorizonEstimate;
use super::upsample::{box_blur, dilate_binary, guided_filter_rgb};
use super::{SkyError, check_cancelled};
use crate::rec2020_luminance;
use std::collections::VecDeque;
use std::sync::atomic::AtomicBool;

/// Coarse-grid refinement output consumed by full-resolution detail upsampling.
pub(super) struct CoarseMaskPlan {
    /// Refined coarse sky alpha in `[0, 1]`.
    pub(super) alpha: Vec<f32>,
    /// Smooth local expected sky RGB in tone-mapped space.
    pub(super) sky_field: Vec<[f32; 3]>,
    /// Per-column representative local foreground RGB near the horizon.
    pub(super) fg_col: Vec<[f32; 3]>,
    /// Detail-matting activation mask in `[0, 1]` covering edges, branches, and gaps.
    pub(super) detail_band: Vec<f32>,
}

/// Builds the refined coarse alpha mask, handling protruding branches, enclosed sky gaps,
/// star protection, and transition-band RGB guided filtering.
pub(super) fn build_coarse_mask(
    coarse: &CoarseFrame,
    est: &HorizonEstimate,
    cancel: &AtomicBool,
) -> Result<CoarseMaskPlan, SkyError> {
    check_cancelled(cancel)?;
    let w = coarse.w;
    let h = coarse.h;
    let n = w * h;

    let sky_field = evaluate_sky_field(coarse, est);
    let fg_col = estimate_foreground_columns(coarse, est, &sky_field);
    check_cancelled(cancel)?;

    let min_sep = (3.0 * coarse.clean_noise).max(0.055);
    let mut alpha = vec![0.0f32; n];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            alpha[row + x] = if y < est.y[x] { 1.0 } else { 0.0 };
        }
    }

    // 1. Recover 8-connected foreground protrusions above the macro horizon (branches, spires).
    let subpixel_protrusion = grow_foreground_protrusions(
        coarse, est, &sky_field, &fg_col, min_sep, &mut alpha, cancel,
    )?;

    // 2. Recover enclosed sky gaps below the macro horizon (canopy holes, rock arches) while
    //    topologically rejecting bottom-edge reflections (e.g. lakes).
    let subpixel_gaps = recover_sky_gaps(
        coarse, est, &sky_field, &fg_col, min_sep, &mut alpha, cancel,
    )?;

    // 3. Protect stars lying inside the sky from accidental darkening.
    protect_coarse_stars(coarse, est, &mut alpha);

    // 4. Transition-band RGB guided filter keeps deep sky cleanly 1.0 and deep ground 0.0.
    let macro_band = build_boundary_band(&alpha, w, h, 3);
    check_cancelled(cancel)?;
    let guided = guided_filter_rgb(&coarse.rgb, &alpha, w, h, 2, 1.2e-3);
    for i in 0..n {
        let b = macro_band[i];
        if b > 0.0 {
            alpha[i] = alpha[i] * (1.0 - b) + guided[i] * b;
        }
    }
    protect_coarse_stars(coarse, est, &mut alpha);

    // 5. Build detail-matting activation band combining boundary + sub-pixel branches & gaps.
    let mut seed = vec![0.0f32; n];
    for i in 0..n {
        if macro_band[i] > 0.01 || subpixel_protrusion[i] || subpixel_gaps[i] {
            seed[i] = 1.0;
        }
    }
    let detail_band = box_blur(&dilate_binary(&seed, w, h, 2), w, h, 1);

    Ok(CoarseMaskPlan {
        alpha,
        sky_field,
        fg_col,
        detail_band,
    })
}

/// Evaluates the smooth 2D sky RGB field from per-column vertical trends, clamping below `h[x]`.
fn evaluate_sky_field(coarse: &CoarseFrame, est: &HorizonEstimate) -> Vec<[f32; 3]> {
    let w = coarse.w;
    let h = coarse.h;
    let mut field = vec![[0.0f32; 3]; w * h];
    let ext = (h as f32 * 0.04).max(1.0);

    for y in 0..h {
        let row = y * w;
        let yf = y as f32;
        for x in 0..w {
            let (a, b) = est.sky_trend[x];
            let clamp_y = yf.min(est.y[x] as f32 + ext);
            field[row + x] = [
                (a[0] + b[0] * clamp_y).clamp(0.0, 1.0),
                (a[1] + b[1] * clamp_y).clamp(0.0, 1.0),
                (a[2] + b[2] * clamp_y).clamp(0.0, 1.0),
            ];
        }
    }
    field
}

/// Estimates per-column foreground color just below `h[x]` using the half of pixels farthest from
/// local sky so sparse canopies with sky gaps do not dilute the foreground color estimate.
fn estimate_foreground_columns(
    coarse: &CoarseFrame,
    est: &HorizonEstimate,
    sky_field: &[[f32; 3]],
) -> Vec<[f32; 3]> {
    let w = coarse.w;
    let h = coarse.h;
    let fg_band = (h / 10).clamp(4, 24);
    let mut raw_fg = vec![[0.0f32; 3]; w];
    let mut has_fg = vec![false; w];
    let mut scored: Vec<(f32, [f32; 3])> = Vec::with_capacity(fg_band * 3);

    for x in 0..w {
        let hy = est.y[x];
        if hy >= h {
            continue;
        }
        let sky_ref = sky_field[hy.saturating_sub(1) * w + x];
        let y_end = (hy + fg_band).min(h);
        let x0 = x.saturating_sub(1);
        let x1 = (x + 1).min(w - 1);

        scored.clear();
        for y in hy..y_end {
            let row = y * w;
            for nx in x0..=x1 {
                let p = coarse.rgb[row + nx];
                scored.push((rgb_dist(p, sky_ref), p));
            }
        }
        if scored.is_empty() {
            continue;
        }

        // Keep the top half farthest from the local sky color.
        let keep_start = scored.len() / 2;
        scored.select_nth_unstable_by(keep_start, |a, b| a.0.total_cmp(&b.0));
        let top = &scored[keep_start..];
        let mut sum = [0.0f32; 3];
        for &(_, p) in top {
            for c in 0..3 {
                sum[c] += p[c];
            }
        }
        let inv = 1.0 / top.len() as f32;
        raw_fg[x] = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
        has_fg[x] = true;
    }

    // Fill any all-sky columns from nearest foreground column.
    let mut last_valid: Option<[f32; 3]> = None;
    for x in 0..w {
        if has_fg[x] {
            last_valid = Some(raw_fg[x]);
        } else if let Some(v) = last_valid {
            raw_fg[x] = v;
            has_fg[x] = true;
        }
    }
    last_valid = None;
    for x in (0..w).rev() {
        if has_fg[x] {
            last_valid = Some(raw_fg[x]);
        } else if let Some(v) = last_valid {
            raw_fg[x] = v;
        }
    }

    // Mild horizontal smoothing to reduce column jitter without crossing sharp materials.
    let radius = (w / 64).clamp(1, 5);
    let mut smoothed = vec![[0.0f32; 3]; w];
    for (x, dst) in smoothed.iter_mut().enumerate() {
        let x0 = x.saturating_sub(radius);
        let x1 = (x + radius + 1).min(w);
        let mut sum = [0.0f32; 3];
        for p in &raw_fg[x0..x1] {
            for c in 0..3 {
                sum[c] += p[c];
            }
        }
        let inv = 1.0 / (x1 - x0) as f32;
        *dst = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
    }
    smoothed
}

/// Orthogonal projection of `pixel` onto the `(fg, sky)` color segment.
/// Returns `(alpha_clamped, raw_proj, perp_dist, sep)`.
#[inline]
pub(super) fn project_color(pixel: [f32; 3], sky: [f32; 3], fg: [f32; 3]) -> (f32, f32, f32, f32) {
    let dir = [sky[0] - fg[0], sky[1] - fg[1], sky[2] - fg[2]];
    let sep2 = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
    let sep = sep2.sqrt();
    if sep < 1e-6 {
        return (0.5, 0.5, 0.0, 0.0);
    }
    let rel = [pixel[0] - fg[0], pixel[1] - fg[1], pixel[2] - fg[2]];
    let t_raw = (rel[0] * dir[0] + rel[1] * dir[1] + rel[2] * dir[2]) / sep2;
    let t = t_raw.clamp(0.0, 1.0);
    let pr = rel[0] - t * dir[0];
    let pg = rel[1] - t * dir[1];
    let pb = rel[2] - t * dir[2];
    let perp = (pr * pr + pg * pg + pb * pb).sqrt();
    (t, t_raw, perp, sep)
}

/// Returns the channel-wise sub-pixel extreme inside a coarse cell closest to `target`.
#[inline]
fn extreme_toward(
    min2: [f32; 3],
    max2: [f32; 3],
    target: [f32; 3],
    opposite: [f32; 3],
) -> [f32; 3] {
    [
        if target[0] <= opposite[0] {
            min2[0]
        } else {
            max2[0]
        },
        if target[1] <= opposite[1] {
            min2[1]
        } else {
            max2[1]
        },
        if target[2] <= opposite[2] {
            min2[2]
        } else {
            max2[2]
        },
    ]
}

/// 8-connected BFS upward from the macro horizon to capture thin branches, trees, and spires.
/// Also flags sub-pixel branch cells (via `min2_rgb`/`max2_rgb`) for native-res matting.
fn grow_foreground_protrusions(
    coarse: &CoarseFrame,
    est: &HorizonEstimate,
    sky_field: &[[f32; 3]],
    fg_col: &[[f32; 3]],
    min_sep: f32,
    alpha: &mut [f32],
    cancel: &AtomicBool,
) -> Result<Vec<bool>, SkyError> {
    let w = coarse.w;
    let h = coarse.h;
    let max_protrude = (h * 48 / 100).max(8);

    let mut visited = vec![false; w * h];
    let mut subpixel_flag = vec![false; w * h];
    let mut queue = VecDeque::new();

    // Seed BFS from every macro-foreground pixel adjacent to macro-sky (top horizon AND
    // vertical side walls of trunks, cliffs, and spires so lateral branches are reached).
    for x in 0..w {
        let hy = est.y[x];
        if hy >= h {
            continue;
        }
        let left_hy = if x > 0 { est.y[x - 1] } else { hy };
        let right_hy = if x + 1 < w { est.y[x + 1] } else { hy };
        let side_bot = left_hy.max(right_hy).min(h);
        for y in hy..=side_bot.min(h - 1) {
            if y == hy || y < left_hy || y < right_hy {
                let idx = y * w + x;
                if !visited[idx] {
                    visited[idx] = true;
                    queue.push_back((x, y));
                }
            }
        }
    }

    let mut steps = 0usize;
    while let Some((cx, cy)) = queue.pop_front() {
        steps += 1;
        if steps.is_multiple_of(4096) {
            check_cancelled(cancel)?;
        }

        for dy in -1isize..=1 {
            let ny_i = cy as isize + dy;
            // Keep top row (y == 0) reserved as sky.
            if ny_i < 1 || ny_i >= h as isize {
                continue;
            }
            let ny = ny_i as usize;
            for dx in -1isize..=1 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let nx_i = cx as isize + dx;
                if nx_i < 0 || nx_i >= w as isize {
                    continue;
                }
                let nx = nx_i as usize;
                let hy = est.y[nx];
                if ny >= hy || ny < hy.saturating_sub(max_protrude) {
                    continue;
                }
                let nidx = ny * w + nx;
                if visited[nidx] || coarse.star_mask[nidx] {
                    continue;
                }

                let sky = sky_field[nidx];
                let fg = fg_col[nx];
                let (t_mean, t_raw, perp_mean, sep) = project_color(coarse.rgb[nidx], sky, fg);
                if sep < min_sep {
                    continue;
                }

                // Protect bright star/point peaks even when foreground is brighter than sky.
                let px_luma = rec2020_luminance(coarse.rgb[nidx]);
                let sky_luma = rec2020_luminance(sky);
                let fg_luma = rec2020_luminance(fg);
                if px_luma > sky_luma.max(fg_luma) + 0.10 {
                    continue;
                }

                let mean_is_fg = t_mean < 0.58 && t_raw > -0.65 && perp_mean < 0.55 * sep;

                // Sub-pixel branch check using cell 2nd-extreme toward foreground.
                let best_fg = extreme_toward(coarse.min2_rgb[nidx], coarse.max2_rgb[nidx], fg, sky);
                let (t_ext, _, perp_ext, _) = project_color(best_fg, sky, fg);
                let ext_is_fg = t_ext < 0.42
                    && perp_ext < 0.55 * sep
                    && rgb_dist(best_fg, sky) > (0.45 * sep).max(3.0 * coarse.raw_noise);

                if mean_is_fg || ext_is_fg {
                    visited[nidx] = true;
                    subpixel_flag[nidx] = true;
                    if mean_is_fg {
                        alpha[nidx] = alpha[nidx].min(t_mean);
                    }
                    queue.push_back((nx, ny));
                }
            }
        }
    }

    Ok(subpixel_flag)
}

/// Recovers enclosed sky gaps below `h[x]` (tree canopy holes, rock arches) while rejecting
/// any candidate component that touches the bottom row `y == h - 1` (e.g. lake reflections).
fn recover_sky_gaps(
    coarse: &CoarseFrame,
    est: &HorizonEstimate,
    sky_field: &[[f32; 3]],
    fg_col: &[[f32; 3]],
    min_sep: f32,
    alpha: &mut [f32],
    cancel: &AtomicBool,
) -> Result<Vec<bool>, SkyError> {
    let w = coarse.w;
    let h = coarse.h;
    let n = w * h;
    let max_gap_depth = (h * 45 / 100).max(8);

    let mut is_gap_cand = vec![false; n];
    let mut gap_alpha = vec![0.0f32; n];
    let mut subpixel_gap = vec![false; n];

    for y in 0..h {
        if y.is_multiple_of(32) {
            check_cancelled(cancel)?;
        }
        let row = y * w;
        for x in 0..w {
            let hy = est.y[x];
            if hy >= h || y < hy {
                continue;
            }
            let idx = row + x;
            let sky = sky_field[idx];
            let fg = fg_col[x];
            // Use star-suppressed background at detected stars or bright point peaks so a star
            // shining through an arch or canopy gap is recognized as sky rather than rejected.
            let raw_px = coarse.rgb[idx];
            let clean_px = coarse.clean_rgb[idx];
            let px_l = rec2020_luminance(raw_px);
            let clean_l = rec2020_luminance(clean_px);
            let probe = if coarse.star_mask[idx] || px_l > clean_l + 0.12 {
                clean_px
            } else {
                raw_px
            };

            let (t_mean, t_raw, _, sep) = project_color(probe, sky, fg);
            if sep < min_sep {
                continue;
            }

            let dist_to_sky = rgb_dist(probe, sky);
            let sky_tol = (0.38 * sep).max(0.035);
            if t_mean > 0.52 && t_raw < 1.35 && dist_to_sky < sky_tol {
                is_gap_cand[idx] = true;
                gap_alpha[idx] = t_mean;
            }

            // Sub-pixel canopy opening check via cell 2nd-extreme toward sky (within gap band).
            if y < (hy + max_gap_depth).min(h) && y + 1 < h {
                let best_sky = extreme_toward(coarse.min2_rgb[idx], coarse.max2_rgb[idx], sky, fg);
                let (t_ext, _, _, _) = project_color(best_sky, sky, fg);
                if t_ext > 0.60 && rgb_dist(best_sky, sky) < sky_tol {
                    subpixel_gap[idx] = true;
                }
            }
        }
    }

    // Connected-component filter: keep only enclosed gap regions not touching the bottom edge.
    let mut visited = vec![false; n];
    let mut component = Vec::new();
    let mut queue = VecDeque::new();

    for start in 0..n {
        if !is_gap_cand[start] || visited[start] {
            continue;
        }
        component.clear();
        visited[start] = true;
        queue.push_back(start);
        let mut touches_bottom = false;

        while let Some(idx) = queue.pop_front() {
            let x = idx % w;
            let y = idx / w;
            if y == h - 1 {
                touches_bottom = true;
            }
            component.push(idx);

            let neighbors = [
                (x > 0).then(|| idx - 1),
                (x + 1 < w).then(|| idx + 1),
                (y > 0).then(|| idx - w),
                (y + 1 < h).then(|| idx + w),
            ];
            for nb in neighbors.into_iter().flatten() {
                if is_gap_cand[nb] && !visited[nb] {
                    visited[nb] = true;
                    queue.push_back(nb);
                }
            }
        }

        if !touches_bottom {
            for &idx in &component {
                let x = idx % w;
                let y = idx / w;
                if y < (est.y[x] + max_gap_depth).min(h) {
                    alpha[idx] = alpha[idx].max(gap_alpha[idx]);
                    subpixel_gap[idx] = true;
                }
            }
        } else {
            for &idx in &component {
                subpixel_gap[idx] = false;
            }
        }
    }

    Ok(subpixel_gap)
}

/// Ensures stars (and their compact PSF halos) inside sky or recovered sky gaps stay 1.0.
fn protect_coarse_stars(coarse: &CoarseFrame, est: &HorizonEstimate, alpha: &mut [f32]) {
    let w = coarse.w;
    let h = coarse.h;
    let r = ((2.0 * (w as f32 / coarse.src_w.max(1) as f32)).ceil() as isize).clamp(1, 2);
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if !coarse.star_mask[idx] || (y >= est.y[x] && alpha[idx] < 0.5) {
                continue;
            }
            for dy in -r..=r {
                let ny = y as isize + dy;
                if ny < 0 || ny >= h as isize {
                    continue;
                }
                for dx in -r..=r {
                    let nx = x as isize + dx;
                    if nx < 0 || nx >= w as isize || dx * dx + dy * dy > r * r {
                        continue;
                    }
                    let ux = nx as usize;
                    let uy = ny as usize;
                    if uy < est.y[ux] || alpha[uy * w + ux] >= 0.5 {
                        alpha[uy * w + ux] = 1.0;
                    }
                }
            }
        }
    }
}

/// Marks coarse pixels within `radius` of any sky/foreground transition.
fn build_boundary_band(alpha: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    let mut seed = vec![0.0f32; w * h];
    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let idx = y * w + x;
            let a = alpha[idx];
            if a > 0.02 && a < 0.98 {
                seed[idx] = 1.0;
                continue;
            }
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let side = a >= 0.5;
            let differs = (alpha[ym * w + x] >= 0.5) != side
                || (alpha[yp * w + x] >= 0.5) != side
                || (alpha[y * w + xm] >= 0.5) != side
                || (alpha[y * w + xp] >= 0.5) != side;
            if differs {
                seed[idx] = 1.0;
            }
        }
    }
    let dilated = dilate_binary(&seed, w, h, radius);
    box_blur(&dilated, w, h, 1)
}
