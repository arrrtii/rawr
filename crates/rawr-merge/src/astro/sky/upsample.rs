//! Full-resolution detail-preserving upsampling and coarse spatial filtering primitives.

use super::features::{CoarseFrame, ToneMapper, rgb_dist};
use super::refine::{CoarseMaskPlan, project_color};
use super::{SkyError, check_cancelled};
use crate::{LinearFrame, rec2020_luminance};
use rayon::prelude::*;
use std::sync::atomic::AtomicBool;

/// Streams native-resolution detail matting directly into the output `Vec<u8>` buffer.
pub(super) fn upsample_to_full_res(
    frame: &LinearFrame,
    tone: &ToneMapper,
    coarse: &CoarseFrame,
    plan: &CoarseMaskPlan,
    stars: &[[f32; 2]],
    cancel: &AtomicBool,
) -> Result<Vec<u8>, SkyError> {
    check_cancelled(cancel)?;
    let w = frame.width as usize;
    let h = frame.height as usize;
    let cw = coarse.w;
    let ch = coarse.h;

    let star_grid = build_sky_star_buckets(stars, coarse, &plan.alpha);
    let min_sep = (2.5 * coarse.raw_noise).max(0.055);
    let strong_sep = (6.0 * coarse.raw_noise).max(0.14);
    let sx_scale = cw as f32 / w as f32;
    let sy_scale = ch as f32 / h as f32;

    let mut out = vec![0u8; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .try_for_each(|(y, row_out)| {
            if y.is_multiple_of(16) {
                check_cancelled(cancel)?;
            }
            let fy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (ch - 1) as f32);
            let row_src = &frame.rgb[y * w..(y + 1) * w];

            for (x, dst) in row_out.iter_mut().enumerate() {
                if y == 0 {
                    *dst = 255u8;
                    continue;
                }
                let fx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (cw - 1) as f32);
                let a_coarse = sample_bilinear_f32(&plan.alpha, cw, ch, fx, fy);
                let band = sample_bilinear_f32(&plan.detail_band, cw, ch, fx, fy);

                // Fast path outside the boundary/detail zone (deep sky and deep ground).
                if band < 0.01 {
                    *dst = (a_coarse.clamp(0.0, 1.0) * 255.0).round() as u8;
                    continue;
                }

                // Protected detected stars in the sky always stay 255.
                if is_near_sky_star(&star_grid, cw, ch, fx, fy, x as f32, y as f32) {
                    *dst = 255u8;
                    continue;
                }

                let sky = sample_bilinear_rgb(&plan.sky_field, cw, ch, fx, fy);
                let fg = sample_linear_col_rgb(&plan.fg_col, cw, fx);
                let px = tone.map_rgb(row_src[x]);
                let (t_clamped, t_raw, perp, sep) = project_color(px, sky, fg);

                let final_alpha = if sep <= min_sep {
                    a_coarse
                } else {
                    let px_luma = rec2020_luminance(px);
                    let sky_luma = rec2020_luminance(sky);
                    let fg_luma = rec2020_luminance(fg);

                    let detail = if a_coarse > 0.65 && px_luma > sky_luma.max(fg_luma) + 0.12 {
                        // Isolated bright star/point source in sky above bright foreground.
                        1.0
                    } else if a_coarse < 0.25
                        && (perp > 0.42 * sep || rgb_dist(px, sky) > 0.45 * sep)
                    {
                        // Lit foreground object (window, lamp, campfire) inside ground.
                        a_coarse
                    } else if a_coarse < 0.5
                        && t_clamped > 0.5
                        && rgb_dist(px, sky) > (0.45 * sep).max(0.04)
                    {
                        // Guard against mid-tone ground pixels opening false sky gaps.
                        a_coarse
                    } else if a_coarse > 0.5
                        && t_clamped < 0.5
                        && (perp > 0.55 * sep || t_raw < -0.70)
                    {
                        // Guard against out-of-gamut sky phenomena (aurora/stars) turning foreground.
                        a_coarse
                    } else {
                        let margin = (2.0 * coarse.raw_noise / sep).clamp(0.05, 0.22);
                        smooth_deadband(t_clamped, margin)
                    };

                    let conf = smoothstep(min_sep, strong_sep, sep);
                    let w_detail = (band * conf).clamp(0.0, 1.0);
                    a_coarse * (1.0 - w_detail) + detail * w_detail
                };

                *dst = (final_alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
            Ok(())
        })?;

    check_cancelled(cancel)?;
    Ok(out)
}

/// Coarse-cell bucketed list of sky stars for O(1) native-resolution star protection.
struct SkyStarBuckets {
    cells: Vec<Vec<[f32; 2]>>,
    radius_sq: f32,
}

fn build_sky_star_buckets(
    stars: &[[f32; 2]],
    coarse: &CoarseFrame,
    alpha_coarse: &[f32],
) -> SkyStarBuckets {
    let cw = coarse.w;
    let ch = coarse.h;
    let radius = ((coarse.src_w.max(coarse.src_h) as f32) / 512.0).clamp(2.5, 6.0);
    if stars.is_empty() {
        return SkyStarBuckets {
            cells: Vec::new(),
            radius_sq: radius * radius,
        };
    }

    let mut cells = vec![Vec::new(); cw * ch];
    let sx_scale = cw as f32 / coarse.src_w as f32;
    let sy_scale = ch as f32 / coarse.src_h as f32;

    for &[sx, sy] in stars {
        if !sx.is_finite() || !sy.is_finite() || sx < 0.0 || sy < 0.0 {
            continue;
        }
        if sx >= coarse.src_w as f32 || sy >= coarse.src_h as f32 {
            continue;
        }
        let cx = ((sx * sx_scale).floor() as usize).min(cw - 1);
        let cy = ((sy * sy_scale).floor() as usize).min(ch - 1);
        if alpha_coarse[cy * cw + cx] >= 0.5 {
            cells[cy * cw + cx].push([sx, sy]);
        }
    }

    SkyStarBuckets {
        cells,
        radius_sq: radius * radius,
    }
}

fn is_near_sky_star(
    buckets: &SkyStarBuckets,
    cw: usize,
    ch: usize,
    fx: f32,
    fy: f32,
    px: f32,
    py: f32,
) -> bool {
    if buckets.cells.is_empty() {
        return false;
    }
    let cx = (fx.round() as isize).clamp(0, cw as isize - 1);
    let cy = (fy.round() as isize).clamp(0, ch as isize - 1);
    for dy in -1..=1 {
        let ny = cy + dy;
        if ny < 0 || ny >= ch as isize {
            continue;
        }
        for dx in -1..=1 {
            let nx = cx + dx;
            if nx < 0 || nx >= cw as isize {
                continue;
            }
            for &[sx, sy] in &buckets.cells[ny as usize * cw + nx as usize] {
                let ddx = px - sx;
                let ddy = py - sy;
                if ddx * ddx + ddy * ddy <= buckets.radius_sq {
                    return true;
                }
            }
        }
    }
    false
}

/// Full 3-channel O(N) RGB Guided Filter (He et al. 2013) on the coarse grid.
pub(super) fn guided_filter_rgb(
    guide: &[[f32; 3]],
    p: &[f32],
    w: usize,
    h: usize,
    radius: usize,
    eps: f32,
) -> Vec<f32> {
    let n = w * h;
    if n == 0 || radius == 0 {
        return p.to_vec();
    }

    let mut ir = vec![0.0f32; n];
    let mut ig = vec![0.0f32; n];
    let mut ib = vec![0.0f32; n];
    for i in 0..n {
        ir[i] = guide[i][0];
        ig[i] = guide[i][1];
        ib[i] = guide[i][2];
    }

    let mean_r = box_blur(&ir, w, h, radius);
    let mean_g = box_blur(&ig, w, h, radius);
    let mean_b = box_blur(&ib, w, h, radius);
    let mean_p = box_blur(p, w, h, radius);

    let mul_blur = |a: &[f32], b: &[f32]| -> Vec<f32> {
        let prod: Vec<f32> = a.iter().zip(b).map(|(&x, &y)| x * y).collect();
        box_blur(&prod, w, h, radius)
    };

    let mean_rr = mul_blur(&ir, &ir);
    let mean_rg = mul_blur(&ir, &ig);
    let mean_rb = mul_blur(&ir, &ib);
    let mean_gg = mul_blur(&ig, &ig);
    let mean_gb = mul_blur(&ig, &ib);
    let mean_bb = mul_blur(&ib, &ib);
    let mean_rp = mul_blur(&ir, p);
    let mean_gp = mul_blur(&ig, p);
    let mean_bp = mul_blur(&ib, p);

    let eps64 = (eps as f64).max(1e-8);
    let mut a_r = vec![0.0f32; n];
    let mut a_g = vec![0.0f32; n];
    let mut a_b = vec![0.0f32; n];
    let mut b_coeff = vec![0.0f32; n];

    for i in 0..n {
        let mr = mean_r[i] as f64;
        let mg = mean_g[i] as f64;
        let mb = mean_b[i] as f64;
        let mp = mean_p[i] as f64;

        let v_rr = (mean_rr[i] as f64 - mr * mr).max(0.0) + eps64;
        let v_rg = mean_rg[i] as f64 - mr * mg;
        let v_rb = mean_rb[i] as f64 - mr * mb;
        let v_gg = (mean_gg[i] as f64 - mg * mg).max(0.0) + eps64;
        let v_gb = mean_gb[i] as f64 - mg * mb;
        let v_bb = (mean_bb[i] as f64 - mb * mb).max(0.0) + eps64;

        let c_rp = mean_rp[i] as f64 - mr * mp;
        let c_gp = mean_gp[i] as f64 - mg * mp;
        let c_bp = mean_bp[i] as f64 - mb * mp;

        let cof_rr = v_gg * v_bb - v_gb * v_gb;
        let cof_rg = v_gb * v_rb - v_rg * v_bb;
        let cof_rb = v_rg * v_gb - v_gg * v_rb;
        let cof_gg = v_rr * v_bb - v_rb * v_rb;
        let cof_gb = v_rg * v_rb - v_rr * v_gb;
        let cof_bb = v_rr * v_gg - v_rg * v_rg;

        let det = v_rr * cof_rr + v_rg * cof_rg + v_rb * cof_rb;
        if det.abs() > 1e-18 {
            let inv_det = 1.0 / det;
            let ar = ((cof_rr * c_rp + cof_rg * c_gp + cof_rb * c_bp) * inv_det) as f32;
            let ag = ((cof_rg * c_rp + cof_gg * c_gp + cof_gb * c_bp) * inv_det) as f32;
            let ab = ((cof_rb * c_rp + cof_gb * c_gp + cof_bb * c_bp) * inv_det) as f32;
            a_r[i] = ar;
            a_g[i] = ag;
            a_b[i] = ab;
            b_coeff[i] = mean_p[i] - (ar * mean_r[i] + ag * mean_g[i] + ab * mean_b[i]);
        } else {
            b_coeff[i] = mean_p[i];
        }
    }

    let mean_ar = box_blur(&a_r, w, h, radius);
    let mean_ag = box_blur(&a_g, w, h, radius);
    let mean_ab = box_blur(&a_b, w, h, radius);
    let mean_b_c = box_blur(&b_coeff, w, h, radius);

    let mut out = vec![0.0f32; n];
    for i in 0..n {
        out[i] = (mean_ar[i] * ir[i] + mean_ag[i] * ig[i] + mean_ab[i] * ib[i] + mean_b_c[i])
            .clamp(0.0, 1.0);
    }
    out
}

/// Separable O(N) box blur with clamp-to-edge boundaries.
pub(super) fn box_blur(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let n = w * h;
    let mut tmp = vec![0.0f32; n];
    let mut out = vec![0.0f32; n];
    let r = radius as isize;
    let wi = w as isize;
    let hi = h as isize;
    let inv_win = 1.0 / (2 * radius + 1) as f32;

    for y in 0..h {
        let row = y * w;
        let mut sum = 0.0f32;
        for dx in -r..=r {
            sum += src[row + dx.clamp(0, wi - 1) as usize];
        }
        tmp[row] = sum * inv_win;
        for x in 1..w {
            let add_x = (x as isize + r).clamp(0, wi - 1) as usize;
            let rem_x = (x as isize - r - 1).clamp(0, wi - 1) as usize;
            sum += src[row + add_x] - src[row + rem_x];
            tmp[row + x] = sum * inv_win;
        }
    }

    let mut sums = vec![0.0f32; w];
    let row_slice = |y: isize| {
        let start = y.clamp(0, hi - 1) as usize * w;
        &tmp[start..start + w]
    };
    for dy in -r..=r {
        for (s, &v) in sums.iter_mut().zip(row_slice(dy)) {
            *s += v;
        }
    }
    for (y, dst) in out.chunks_exact_mut(w).enumerate() {
        if y != 0 {
            let add = row_slice(y as isize + r);
            let rem = row_slice(y as isize - r - 1);
            for ((s, &a), &b) in sums.iter_mut().zip(add).zip(rem) {
                *s += a - b;
            }
        }
        for (px, &s) in dst.iter_mut().zip(&sums) {
            *px = s * inv_win;
        }
    }
    out
}

/// Separable morphological dilation for binary/non-negative masks.
pub(super) fn dilate_binary(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0f32; w * h];
    let mut out = vec![0.0f32; w * h];

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius + 1).min(w);
            let mut m = 0.0f32;
            for &v in &src[row + x0..row + x1] {
                m = m.max(v);
            }
            tmp[row + x] = m;
        }
    }
    for y in 0..h {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius + 1).min(h);
        for x in 0..w {
            let mut m = 0.0f32;
            for ny in y0..y1 {
                m = m.max(tmp[ny * w + x]);
            }
            out[y * w + x] = m;
        }
    }
    out
}

#[inline]
fn sample_bilinear_f32(buf: &[f32], w: usize, h: usize, fx: f32, fy: f32) -> f32 {
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let wx = fx - x0 as f32;
    let wy = fy - y0 as f32;
    let top = buf[y0 * w + x0] * (1.0 - wx) + buf[y0 * w + x1] * wx;
    let bot = buf[y1 * w + x0] * (1.0 - wx) + buf[y1 * w + x1] * wx;
    top * (1.0 - wy) + bot * wy
}

#[inline]
fn sample_bilinear_rgb(buf: &[[f32; 3]], w: usize, h: usize, fx: f32, fy: f32) -> [f32; 3] {
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let wx = fx - x0 as f32;
    let wy = fy - y0 as f32;
    let p00 = buf[y0 * w + x0];
    let p10 = buf[y0 * w + x1];
    let p01 = buf[y1 * w + x0];
    let p11 = buf[y1 * w + x1];
    let w00 = (1.0 - wx) * (1.0 - wy);
    let w10 = wx * (1.0 - wy);
    let w01 = (1.0 - wx) * wy;
    let w11 = wx * wy;
    [
        p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11,
        p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11,
        p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11,
    ]
}

#[inline]
fn sample_linear_col_rgb(cols: &[[f32; 3]], w: usize, fx: f32) -> [f32; 3] {
    let x0 = fx.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let wx = fx - x0 as f32;
    let a = cols[x0];
    let b = cols[x1];
    [
        a[0] * (1.0 - wx) + b[0] * wx,
        a[1] * (1.0 - wx) + b[1] * wx,
        a[2] * (1.0 - wx) + b[2] * wx,
    ]
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn smooth_deadband(v: f32, margin: f32) -> f32 {
    let span = (1.0 - 2.0 * margin).max(1e-4);
    ((v - margin) / span).clamp(0.0, 1.0)
}
