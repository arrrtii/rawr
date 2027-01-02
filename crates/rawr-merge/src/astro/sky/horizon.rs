//! Landscape horizon inference via O(W*H) dynamic programming and manual horizon override.

use super::features::{CoarseFrame, percentile_in_place, rgb_dist};
use super::{SkyError, check_cancelled};
use crate::rec2020_luminance;
use rayon::prelude::*;
use std::sync::atomic::AtomicBool;

/// Inferred macro landscape horizon on the coarse analysis grid.
pub(super) struct HorizonEstimate {
    /// Column-wise horizon row `y` in `1..=coarse.h` (`coarse.h` means all-sky column).
    pub(super) y: Vec<usize>,
    /// True when the entire frame is classified as sky with no landscape foreground.
    pub(super) all_sky: bool,
    /// Per-column sky linear vertical trend `(intercept, slope_per_row)` in tone-mapped RGB.
    pub(super) sky_trend: Vec<([f32; 3], [f32; 3])>,
    /// Mean sharp boundary jump along detected foreground columns (diagnostic & gating).
    pub(super) boundary_strength: f32,
}

/// Holds prefix sums for a single column (`length = h + 1`).
struct ColStats {
    sum_v: Vec<[f64; 3]>,
    sum_vv: Vec<[f64; 3]>,
    sum_tv: Vec<[f64; 3]>,
}

impl ColStats {
    fn from_column(clean_rgb: &[[f32; 3]], w: usize, h: usize, x: usize) -> Self {
        let mut sum_v = vec![[0.0f64; 3]; h + 1];
        let mut sum_vv = vec![[0.0f64; 3]; h + 1];
        let mut sum_tv = vec![[0.0f64; 3]; h + 1];

        for y in 0..h {
            let p = clean_rgb[y * w + x];
            let tf = y as f64;
            for c in 0..3 {
                let v = p[c] as f64;
                sum_v[y + 1][c] = sum_v[y][c] + v;
                sum_vv[y + 1][c] = sum_vv[y][c] + v * v;
                sum_tv[y + 1][c] = sum_tv[y][c] + tf * v;
            }
        }

        Self {
            sum_v,
            sum_vv,
            sum_tv,
        }
    }

    /// Computes exact clamped-slope linear trend `(intercept, slope, sse)` over rows `0..len`.
    fn sky_linear_fit(&self, len: usize, max_slope: f64) -> ([f32; 3], [f32; 3], f64) {
        if len == 0 {
            return ([0.0; 3], [0.0; 3], 0.0);
        }
        let n = len as f64;
        let mean_t = (len - 1) as f64 * 0.5;
        // Exact variance sum_i (i - mean_t)^2 = n * (n^2 - 1) / 12.
        let var_t = n * (n * n - 1.0) / 12.0;

        let mut intercept = [0.0f32; 3];
        let mut slope = [0.0f32; 3];
        let mut sse_total = 0.0f64;

        for c in 0..3 {
            let sv = self.sum_v[len][c];
            let svv = self.sum_vv[len][c];
            let stv = self.sum_tv[len][c];
            let mean_v = sv / n;
            let var_v = (svv - sv * mean_v).max(0.0);

            let b = if len >= 6 && var_t > 1e-6 {
                let cov_tv = stv - mean_t * sv;
                (cov_tv / var_t).clamp(-max_slope, max_slope)
            } else {
                0.0
            };
            let cov_tv = stv - mean_t * sv;
            let sse = (var_v - 2.0 * b * cov_tv + b * b * var_t).max(0.0);
            let a = mean_v - b * mean_t;

            intercept[c] = a as f32;
            slope[c] = b as f32;
            sse_total += sse;
        }

        (intercept, slope, sse_total)
    }

    /// Computes exact constant-mean squared error over foreground rows `start..h`.
    fn fg_constant_sse(&self, start: usize, h: usize) -> f64 {
        if start >= h {
            return 0.0;
        }
        let n = (h - start) as f64;
        let mut sse_total = 0.0f64;
        for c in 0..3 {
            let sv = self.sum_v[h][c] - self.sum_v[start][c];
            let svv = self.sum_vv[h][c] - self.sum_vv[start][c];
            sse_total += (svv - (sv * sv) / n).max(0.0);
        }
        sse_total
    }
}

/// Infers a smooth-yet-cliff-capable landscape horizon curve `y(x)` on the coarse grid.
pub(super) fn infer_horizon(
    coarse: &CoarseFrame,
    stars_native: &[[f32; 2]],
    cancel: &AtomicBool,
) -> Result<HorizonEstimate, SkyError> {
    check_cancelled(cancel)?;
    let w = coarse.w;
    let h = coarse.h;

    if h < 3 {
        return Ok(HorizonEstimate {
            y: vec![h; w],
            all_sky: true,
            sky_trend: vec![([0.0; 3], [0.0; 3]); w],
            boundary_strength: 0.0,
        });
    }

    let star_suffix = build_star_suffix_penalty(coarse);
    check_cancelled(cancel)?;

    let states = h + 1; // valid horizon states are 1..=h
    let mut backptr = vec![0u16; w * states];
    let mut prev_dp = vec![0.0f32; states];
    let mut cur_dp = vec![0.0f32; states];
    let mut env = vec![0.0f32; states];
    let mut env_src = vec![0u16; states];

    // Scale-invariant truncated-L1 horizontal smoothness prior.
    let lambda_slope = 0.0042 * (256.0 / h as f32).clamp(0.5, 4.0);
    let max_jump_cost = 0.085f32;
    let max_sky_slope = 0.85 / h as f64;
    let edge_baseline = 2.2 * coarse.clean_noise + 0.016;
    let inv_h = 1.0 / h as f64;

    let mut col_stats_all = Vec::with_capacity(w);
    for x in 0..w {
        if x % 32 == 0 {
            check_cancelled(cancel)?;
        }
        let stats = ColStats::from_column(&coarse.clean_rgb, w, h, x);

        if x > 0 {
            compute_truncated_l1_envelope(&prev_dp, &mut env, &mut env_src, lambda_slope);
        }

        let (best_prev_y, best_prev_val) = if x > 0 {
            argmin_slice(&prev_dp[1..=h])
        } else {
            (1, 0.0)
        };
        let jump_floor = best_prev_val + max_jump_cost;

        for y in 1..=h {
            let unary = column_unary_cost(
                coarse,
                &stats,
                &star_suffix,
                UnaryCtx {
                    x,
                    y,
                    max_sky_slope,
                    edge_baseline,
                    inv_h,
                },
            );

            if x == 0 {
                cur_dp[y] = unary;
                backptr[y] = y as u16;
            } else if env[y] <= jump_floor {
                cur_dp[y] = unary + env[y];
                backptr[x * states + y] = env_src[y];
            } else {
                cur_dp[y] = unary + jump_floor;
                backptr[x * states + y] = best_prev_y as u16;
            }
        }

        std::mem::swap(&mut prev_dp, &mut cur_dp);
        col_stats_all.push(stats);
    }

    check_cancelled(cancel)?;
    let (mut cur_y, _) = argmin_slice(&prev_dp[1..=h]);
    let mut path = vec![h; w];
    for x in (0..w).rev() {
        path[x] = cur_y;
        cur_y = backptr[x * states + cur_y] as usize;
    }

    let (all_sky, boundary_strength) = verify_all_sky(coarse, &path, stars_native);
    let sky_trend = fit_smoothed_sky_trends(&col_stats_all, &path, max_sky_slope);

    Ok(HorizonEstimate {
        y: path,
        all_sky,
        sky_trend,
        boundary_strength,
    })
}

struct UnaryCtx {
    x: usize,
    y: usize,
    max_sky_slope: f64,
    edge_baseline: f32,
    inv_h: f64,
}

fn column_unary_cost(
    coarse: &CoarseFrame,
    stats: &ColStats,
    star_suffix: &[f32],
    ctx: UnaryCtx,
) -> f32 {
    let h = coarse.h;
    let (_, _, sky_sse) = stats.sky_linear_fit(ctx.y, ctx.max_sky_slope);
    let fg_sse = stats.fg_constant_sse(ctx.y, h);
    // Sky is smoothly varying while foreground can be heterogeneous (e.g. dark mountains above
    // a bright lake reflection or lit town), so penalize sky discontinuities more strongly than
    // internal foreground variance.
    let fit_err = ((2.2 * sky_sse + 0.40 * fg_sse) * ctx.inv_h) as f32;

    if ctx.y == h {
        return (sky_sse * ctx.inv_h) as f32;
    }

    let (step1, step3, luma_drop) =
        vertical_boundary_steps(&coarse.clean_rgb, coarse.w, h, ctx.x, ctx.y);
    let raw_edge = 0.55 * step1 + 0.45 * step3;
    let sobel_here = coarse.edge_mag[ctx.y * coarse.w + ctx.x]
        .max(coarse.edge_mag[(ctx.y - 1) * coarse.w + ctx.x]);
    let sobel_excess = (sobel_here - 2.0 * coarse.clean_noise - 0.02).max(0.0);

    let polarity = if luma_drop >= 0.0 { 1.12 } else { 0.94 };
    let edge_reward =
        (((raw_edge - ctx.edge_baseline).max(0.0) + 0.14 * sobel_excess) * polarity).min(0.85);

    let stars_below = star_suffix[ctx.x * (h + 1) + ctx.y];
    let split_penalty = 0.018f32;
    let border_bias = if ctx.y == 1 { 0.012 } else { 0.0 };

    fit_err - 0.28 * edge_reward + 0.045 * stars_below + split_penalty + border_bias
}

/// Computes short-scale (1-row) and medium-scale (up to 3-row) color step across `(y - 1) <-> y`.
pub(super) fn vertical_boundary_steps(
    clean_rgb: &[[f32; 3]],
    w: usize,
    h: usize,
    x: usize,
    y: usize,
) -> (f32, f32, f32) {
    let above1 = clean_rgb[(y - 1) * w + x];
    let below1 = clean_rgb[y * w + x];
    let step1 = rgb_dist(above1, below1);

    let d = 3usize.min(y).min(h - y);
    let mut sum_a = [0.0f32; 3];
    let mut sum_b = [0.0f32; 3];
    for k in 0..d {
        let pa = clean_rgb[(y - 1 - k) * w + x];
        let pb = clean_rgb[(y + k) * w + x];
        for c in 0..3 {
            sum_a[c] += pa[c];
            sum_b[c] += pb[c];
        }
    }
    let inv = 1.0 / d as f32;
    let mean_a = [sum_a[0] * inv, sum_a[1] * inv, sum_a[2] * inv];
    let mean_b = [sum_b[0] * inv, sum_b[1] * inv, sum_b[2] * inv];
    let step3 = rgb_dist(mean_a, mean_b);
    let luma_drop = rec2020_luminance(mean_a) - rec2020_luminance(mean_b);
    (step1, step3, luma_drop)
}

/// Horizontally diffuses star weights and builds per-column suffix sums `stars_below[x, y]`.
fn build_star_suffix_penalty(coarse: &CoarseFrame) -> Vec<f32> {
    let w = coarse.w;
    let h = coarse.h;
    let mut suffix = vec![0.0f32; w * (h + 1)];
    if !coarse.star_mask.iter().any(|&m| m) {
        return suffix;
    }

    let rx = (w / 48).clamp(2, 6);
    let mut kernel_sum = 0.0f32;
    for dx in -(rx as isize)..=(rx as isize) {
        kernel_sum += (rx + 1 - dx.unsigned_abs()) as f32;
    }
    let inv_k = 1.0 / kernel_sum;

    let mut diffused = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let sw = coarse.star_weights[row + x];
            if sw <= 0.0 {
                continue;
            }
            for dx in -(rx as isize)..=(rx as isize) {
                let nx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                let kw = (rx + 1 - dx.unsigned_abs()) as f32 * inv_k;
                diffused[row + nx] += sw * kw;
            }
        }
    }

    for x in 0..w {
        let base = x * (h + 1);
        let mut acc = 0.0f32;
        for y in (0..h).rev() {
            acc += diffused[y * w + x];
            suffix[base + y] = acc;
        }
    }
    suffix
}

/// Exact linear-time L1 lower envelope for `1..=h` transitions.
fn compute_truncated_l1_envelope(prev: &[f32], env: &mut [f32], src: &mut [u16], lambda: f32) {
    let h = prev.len() - 1;
    env[1] = prev[1];
    src[1] = 1;
    for y in 2..=h {
        let from_up = env[y - 1] + lambda;
        if from_up < prev[y] {
            env[y] = from_up;
            src[y] = src[y - 1];
        } else {
            env[y] = prev[y];
            src[y] = y as u16;
        }
    }
    for y in (1..h).rev() {
        let from_down = env[y + 1] + lambda;
        if from_down < env[y] {
            env[y] = from_down;
            src[y] = src[y + 1];
        }
    }
}

/// Returns `(1-based index into full array, minimum value)` over slice corresponding to `1..=h`.
fn argmin_slice(slice_from_1: &[f32]) -> (usize, f32) {
    let mut best_idx = 0usize;
    let mut best_val = f32::INFINITY;
    for (i, &v) in slice_from_1.iter().enumerate() {
        if v < best_val {
            best_val = v;
            best_idx = i;
        }
    }
    (best_idx + 1, best_val)
}

/// Verifies whether the inferred horizon represents a true landscape or an all-sky frame.
fn verify_all_sky(coarse: &CoarseFrame, path: &[usize], stars_native: &[[f32; 2]]) -> (bool, f32) {
    let w = coarse.w;
    let h = coarse.h;

    let mut step1_vals = Vec::with_capacity(w);
    let mut step3_vals = Vec::with_capacity(w);
    let mut sky_area = 0usize;
    let mut fg_area = 0usize;

    for (x, &hy) in path.iter().enumerate() {
        sky_area += hy;
        fg_area += h - hy;
        if hy < h {
            let (s1, s3, _) = vertical_boundary_steps(&coarse.clean_rgb, w, h, x, hy);
            step1_vals.push(s1);
            step3_vals.push(s3);
        }
    }

    let fg_cols = step1_vals.len();
    if fg_cols == 0 || fg_area == 0 {
        return (true, 0.0);
    }

    // Use medians along the horizon path so isolated stars/artifacts cannot fake an edge.
    let med_step1 = percentile_in_place(&mut step1_vals, 0.50);
    let med_step3 = percentile_in_place(&mut step3_vals, 0.50);
    let fg_col_frac = fg_cols as f32 / w as f32;

    // 1. Tiny foreground sliver: reject if edge is weak OR if the supposed foreground
    //    bottom matches the open-sky columns beside it (e.g. a bright star cluster artifact).
    if fg_col_frac < 0.12 && med_step1 < 0.08 && med_step3 < 0.10 {
        return (true, med_step1);
    }
    if fg_col_frac < 0.25 && fg_cols < w {
        let mut fg_sum = [0.0f32; 3];
        let mut fg_cnt = 0.0f32;
        let mut sky_bot_sum = [0.0f32; 3];
        let mut sky_bot_cnt = 0.0f32;
        let bot_start = (h * 3) / 4;
        for (x, &hy) in path.iter().enumerate() {
            if hy < h {
                for y in hy.max(bot_start)..h {
                    let p = coarse.clean_rgb[y * w + x];
                    for c in 0..3 {
                        fg_sum[c] += p[c];
                    }
                    fg_cnt += 1.0;
                }
            } else {
                for y in bot_start..h {
                    let p = coarse.clean_rgb[y * w + x];
                    for c in 0..3 {
                        sky_bot_sum[c] += p[c];
                    }
                    sky_bot_cnt += 1.0;
                }
            }
        }
        if fg_cnt > 0.0 && sky_bot_cnt > 0.0 {
            let fg_mean = [fg_sum[0] / fg_cnt, fg_sum[1] / fg_cnt, fg_sum[2] / fg_cnt];
            let sky_mean = [
                sky_bot_sum[0] / sky_bot_cnt,
                sky_bot_sum[1] / sky_bot_cnt,
                sky_bot_sum[2] / sky_bot_cnt,
            ];
            if rgb_dist(fg_mean, sky_mean) < (3.0 * coarse.clean_noise).max(0.055) {
                return (true, med_step1);
            }
        }
    }

    // 2. Smooth gradient or diffuse Milky Way nebula with no sharp horizon discontinuity.
    let step1_min = (2.5 * coarse.clean_noise).max(0.036);
    let step3_min = (4.0 * coarse.clean_noise).max(0.075);
    if med_step1 < step1_min && med_step3 < step3_min {
        return (true, med_step1);
    }

    // 3. Star density check: dense stars distributed well below the candidate horizon indicate
    //    that the lower region is also open sky (unless overridden by a crisp silhouette edge).
    if stars_native.len() >= 6 && med_step1 < 0.16 {
        let sx_scale = w as f32 / coarse.src_w as f32;
        let sy_scale = h as f32 / coarse.src_h as f32;
        let margin = (h as f32 * 0.03).max(2.0);
        let mut above = 0usize;
        let mut deep_below = 0usize;

        for &[sx, sy] in stars_native {
            if !sx.is_finite() || !sy.is_finite() || sx < 0.0 || sy < 0.0 {
                continue;
            }
            if sx >= coarse.src_w as f32 || sy >= coarse.src_h as f32 {
                continue;
            }
            let cx = ((sx * sx_scale).floor() as usize).min(w - 1);
            let cy = sy * sy_scale;
            let hy = path[cx] as f32;
            if cy < hy {
                above += 1;
            } else if cy >= hy + margin {
                deep_below += 1;
            }
        }

        if deep_below >= 3 && sky_area > 0 {
            let dens_above = above as f32 / sky_area as f32;
            let dens_below = deep_below as f32 / fg_area as f32;
            if dens_below >= 0.45 * dens_above.max(1e-6) {
                return (true, med_step1);
            }
        }
    }

    (false, med_step1)
}

/// Fits smooth horizontally-regularized vertical sky trends above the macro horizon.
fn fit_smoothed_sky_trends(
    col_stats: &[ColStats],
    path: &[usize],
    max_sky_slope: f64,
) -> Vec<([f32; 3], [f32; 3])> {
    let w = path.len();
    let mut raw_intercept = vec![[0.0f32; 3]; w];
    let mut raw_slope = vec![[0.0f32; 3]; w];
    let mut col_weight = vec![0.0f32; w];

    for x in 0..w {
        let hy = path[x];
        // Leave a tiny safety trim above the horizon edge so edge transition pixels do not tilt
        // the sky trend model.
        let trim_len = hy.saturating_sub(2).max(1);
        let (a, b, _) = col_stats[x].sky_linear_fit(trim_len, max_sky_slope);
        raw_intercept[x] = a;
        raw_slope[x] = b;
        col_weight[x] = (trim_len as f32).max(1.0);
    }

    let radius = (w / 10).clamp(2, 32);
    let mut out = Vec::with_capacity(w);
    for x in 0..w {
        let x0 = x.saturating_sub(radius);
        let x1 = (x + radius + 1).min(w);
        let mut sum_a = [0.0f32; 3];
        let mut sum_b = [0.0f32; 3];
        let mut wsum = 0.0f32;
        for nx in x0..x1 {
            let wt = col_weight[nx];
            for c in 0..3 {
                sum_a[c] += raw_intercept[nx][c] * wt;
                sum_b[c] += raw_slope[nx][c] * wt;
            }
            wsum += wt;
        }
        let inv = 1.0 / wsum.max(1e-6);
        out.push((
            [sum_a[0] * inv, sum_a[1] * inv, sum_a[2] * inv],
            [sum_b[0] * inv, sum_b[1] * inv, sum_b[2] * inv],
        ));
    }
    out
}

/// Generates an analytical horizontal sky/ground override mask with smoothstep feathering.
pub(super) fn generate_manual_horizon(
    w: usize,
    h: usize,
    height: f32,
    feather: f32,
    cancel: &AtomicBool,
) -> Result<Vec<u8>, SkyError> {
    check_cancelled(cancel)?;
    let mut mask = vec![0u8; w * h];

    if height <= 0.0 {
        return Ok(mask);
    }
    if height >= 1.0 {
        mask.par_chunks_mut(w * 64).try_for_each(|chunk| {
            check_cancelled(cancel)?;
            chunk.fill(255u8);
            Ok(())
        })?;
        return Ok(mask);
    }

    let inv_h = 1.0 / h as f32;
    let half_f = 0.5 * feather;
    let edge_top = height - half_f;

    mask.par_chunks_exact_mut(w)
        .enumerate()
        .try_for_each(|(y, row)| {
            if y % 32 == 0 {
                check_cancelled(cancel)?;
            }
            let yn = (y as f32 + 0.5) * inv_h;
            let alpha_u8 = if feather <= 1e-6 {
                if yn <= height { 255u8 } else { 0u8 }
            } else {
                let t = ((yn - edge_top) / feather).clamp(0.0, 1.0);
                let s = t * t * (3.0 - 2.0 * t);
                ((1.0 - s) * 255.0).round() as u8
            };
            row.fill(alpha_u8);
            Ok(())
        })?;

    check_cancelled(cancel)?;
    Ok(mask)
}
