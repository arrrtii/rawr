//! Bounded regularized Richardson-Lucy PSF deconvolution for linear astro frames.

use super::filters::{b3_convolve_2d, convolve_gaussian_2d, min_filter_2d};
use super::{
    Error, FWHM_TO_SIGMA, FrameStats, MAX_ABS_SAMPLE, NOISE_EPS, TileRect, check, process_tiled,
    sanitize_output, signed_luminance, smoothstep,
};
use crate::LinearFrame;
use std::sync::atomic::AtomicBool;

const MAX_RL_PAD: usize = 64;
/// `sqrt(2 / pi)`: `E[|Z|]` for standard normal `Z ~ N(0, 1)`.
const SQRT_2_OVER_PI: f32 = 0.797_884_6;

struct DeconvParams {
    kernel: Vec<f32>,
    radius: usize,
    pad: usize,
    iterations: u8,
    stats: FrameStats,
    mu_noise_res: f32,
}

struct TvStepConfig {
    bw: usize,
    bh: usize,
    lambda_tv: f32,
    eps_tv: f32,
}

pub(super) fn apply_deconvolution(
    frame: &mut LinearFrame,
    fwhm: f32,
    iterations: u8,
    stats: &FrameStats,
    stop: &AtomicBool,
) -> Result<(), Error> {
    let sigma = fwhm * FWHM_TO_SIGMA;
    let radius = (3.0 * sigma).ceil().clamp(1.0, 16.0) as usize;
    let kernel = build_gaussian_half_kernel(sigma, radius);
    let pad = ((3.2 * sigma * (2.0 * f32::from(iterations)).sqrt()).ceil() as usize + radius)
        .clamp(radius * 2, MAX_RL_PAD);

    let k0 = f64::from(kernel[0]);
    let mut sum_k2 = k0 * k0;
    for &km in &kernel[1..] {
        sum_k2 += 2.0 * f64::from(km) * f64::from(km);
    }
    let c_psf = (1.0 - 2.0 * k0 * k0 + sum_k2 * sum_k2).max(0.0).sqrt() as f32;
    let mu_noise_res = SQRT_2_OVER_PI * stats.noise_luma * c_psf;

    let params = DeconvParams {
        kernel,
        radius,
        pad,
        iterations,
        stats: *stats,
        mu_noise_res,
    };
    process_tiled(frame, pad, stop, |src, rect, out, cancel| {
        deconvolve_tile(src, rect, out, &params, cancel)
    })
}

fn build_gaussian_half_kernel(sigma: f32, radius: usize) -> Vec<f32> {
    let inv_2s2 = 0.5 / (f64::from(sigma) * f64::from(sigma));
    let mut weights = vec![0.0f64; radius + 1];
    weights[0] = 1.0;
    let mut sum = 1.0f64;
    for (m, dst) in weights.iter_mut().enumerate().skip(1) {
        let d = m as f64;
        let w = (-d * d * inv_2s2).exp();
        *dst = w;
        sum += 2.0 * w;
    }
    weights.into_iter().map(|w| (w / sum) as f32).collect()
}

fn deconvolve_tile(
    frame: &LinearFrame,
    rect: TileRect,
    out: &mut [[f32; 3]],
    params: &DeconvParams,
    stop: &AtomicBool,
) -> Result<(), Error> {
    check(stop)?;
    let (fw, fh) = (frame.width as usize, frame.height as usize);
    let pad = params.pad;
    let (bw, bh) = (rect.width + 2 * pad, rect.height + 2 * pad);
    let n = bw * bh;

    let mut d_obs = vec![0.0f32; n];
    for by in 0..bh {
        let gy = (rect.y0 as isize + by as isize - pad as isize).clamp(0, fh as isize - 1) as usize;
        let src_row = &frame.rgb[gy * fw..(gy + 1) * fw];
        let dst_row = &mut d_obs[by * bw..(by + 1) * bw];
        for (bx, dst) in dst_row.iter_mut().enumerate() {
            let gx =
                (rect.x0 as isize + bx as isize - pad as isize).clamp(0, fw as isize - 1) as usize;
            *dst = (signed_luminance(src_row[gx]) - params.stats.ref_floor).max(0.0);
        }
    }

    let mut scratch_a = vec![0.0f32; n];
    let mut scratch_b = vec![0.0f32; n];
    let mut model = vec![0.0f32; n];
    let mut floor_der = vec![0.0f32; n];
    let mut support = vec![1.0f32; n];

    min_filter_2d(
        &d_obs,
        &mut scratch_a,
        &mut floor_der,
        bw,
        bh,
        params.radius.max(2),
    );
    convolve_gaussian_2d(&d_obs, &mut scratch_a, &mut model, bw, bh, &params.kernel);
    compute_rl_support(
        &d_obs,
        &model,
        &mut scratch_a,
        &mut scratch_b,
        &mut support,
        (bw, bh),
        params,
    );

    let mut u_est = d_obs.clone();
    let eps_div = (1e-4 * params.stats.noise_luma)
        .max(1e-7 * params.stats.signal_scale)
        .max(NOISE_EPS);
    let eps_tv = (0.1 * params.stats.noise_luma)
        .max(1e-6 * params.stats.signal_scale)
        .max(NOISE_EPS);
    let lambda_tv = if params.stats.noise_luma > 0.0 {
        0.002
    } else {
        0.0005
    };

    for iter in 0..params.iterations {
        check(stop)?;
        if iter > 0 {
            convolve_gaussian_2d(&u_est, &mut scratch_a, &mut model, bw, bh, &params.kernel);
        }
        for (((dst, &s), &d), &m) in scratch_b.iter_mut().zip(&support).zip(&d_obs).zip(&model) {
            *dst = if s <= 0.0 || (d <= 0.0 && m <= 0.0) {
                1.0
            } else {
                let raw = (d + eps_div) / (m + eps_div);
                (1.0 + s * (raw - 1.0)).clamp(0.25, 4.0)
            };
        }
        convolve_gaussian_2d(
            &scratch_b,
            &mut scratch_a,
            &mut model,
            bw,
            bh,
            &params.kernel,
        );
        rl_tv_step(
            &u_est,
            &model,
            &support,
            &floor_der,
            &mut scratch_b,
            TvStepConfig {
                bw,
                bh,
                lambda_tv,
                eps_tv,
            },
        );
        std::mem::swap(&mut u_est, &mut scratch_b);
    }

    reconstruct_deconv_rgb(frame, rect, &d_obs, &u_est, out, params);
    Ok(())
}

fn compute_rl_support(
    d_obs: &[f32],
    model0: &[f32],
    scratch_a: &mut [f32],
    scratch_b: &mut [f32],
    support: &mut [f32],
    (bw, bh): (usize, usize),
    params: &DeconvParams,
) {
    if params.mu_noise_res <= 1e-18 {
        return;
    }
    for ((dst, &d), &m) in scratch_b.iter_mut().zip(d_obs).zip(model0) {
        *dst = (d - m).abs();
    }
    convolve_gaussian_2d(scratch_b, scratch_a, support, bw, bh, &params.kernel);
    b3_convolve_2d(support, scratch_a, scratch_b, bw, bh, 1);
    let inv_mu = params.mu_noise_res.recip();
    for (s, &env) in support.iter_mut().zip(scratch_b.iter()) {
        *s = smoothstep(((env * inv_mu) - 1.45) / (2.35 - 1.45));
    }
}

fn rl_tv_step(
    u_est: &[f32],
    corr: &[f32],
    support: &[f32],
    floor_der: &[f32],
    dst: &mut [f32],
    cfg: TvStepConfig,
) {
    let (bw, bh) = (cfg.bw, cfg.bh);
    for y in 0..bh {
        let row = y * bw;
        let interior_y = y > 0 && y + 1 < bh;
        for x in 0..bw {
            let i = row + x;
            let s = support[i];
            let tv_denom = if interior_y && x > 0 && x + 1 < bw && s > 0.0 {
                let div = tv_divergence_at(u_est, bw, x, y, cfg.eps_tv);
                (1.0 - cfg.lambda_tv * s * div).clamp(0.92, 1.10)
            } else {
                1.0
            };
            let next = (u_est[i] * corr[i]) / tv_denom;
            let lo = floor_der[i];
            let hi = lo.max(2.0 * MAX_ABS_SAMPLE);
            dst[i] = if next.is_finite() {
                next.clamp(lo, hi)
            } else {
                u_est[i]
            };
        }
    }
}

#[inline]
fn unit_grad(dx: f32, dy: f32, eps: f32) -> (f32, f32) {
    let inv = (f64::from(dx) * f64::from(dx)
        + f64::from(dy) * f64::from(dy)
        + f64::from(eps) * f64::from(eps))
    .sqrt()
    .recip() as f32;
    (dx * inv, dy * inv)
}

#[inline]
fn tv_divergence_at(u: &[f32], bw: usize, x: usize, y: usize, eps: f32) -> f32 {
    let i = y * bw + x;
    let uc = u[i];
    let (px_c, py_c) = unit_grad(u[i + 1] - uc, u[i + bw] - uc, eps);
    let ul = u[i - 1];
    let px_l = unit_grad(uc - ul, u[i + bw - 1] - ul, eps).0;
    let uu = u[i - bw];
    let py_u = unit_grad(u[i - bw + 1] - uu, uc - uu, eps).1;
    (px_c - px_l) + (py_c - py_u)
}

fn reconstruct_deconv_rgb(
    frame: &LinearFrame,
    rect: TileRect,
    d_obs: &[f32],
    u_est: &[f32],
    out: &mut [[f32; 3]],
    params: &DeconvParams,
) {
    let fw = frame.width as usize;
    let pad = params.pad;
    let bw = rect.width + 2 * pad;
    let ref_rgb = params.stats.ref_rgb;
    let eps_chroma = (0.25 * params.stats.noise_luma)
        .max(1e-6 * params.stats.signal_scale)
        .max(NOISE_EPS);

    for dy in 0..rect.height {
        let src_row = &frame.rgb[(rect.y0 + dy) * fw..(rect.y0 + dy + 1) * fw];
        let d_row = &d_obs[(dy + pad) * bw..(dy + pad + 1) * bw];
        let u_row = &u_est[(dy + pad) * bw..(dy + pad + 1) * bw];
        let dst_row = &mut out[dy * rect.width..(dy + 1) * rect.width];
        for dx in 0..rect.width {
            let rgb = src_row[rect.x0 + dx];
            let delta_l = u_row[dx + pad] - d_row[dx + pad];
            if delta_l == 0.0 || !delta_l.is_finite() {
                dst_row[dx] = rgb;
                continue;
            }
            let above = std::array::from_fn(|c| (rgb[c] - ref_rgb[c]).max(0.0));
            let d_pos = signed_luminance(above);
            let w_mult = if d_pos > 0.0 {
                d_pos / (d_pos + eps_chroma)
            } else {
                0.0
            };
            let ratio_delta = if d_pos > 0.0 {
                (delta_l / d_pos).clamp(-1.0, 15.0)
            } else {
                0.0
            };
            let add_part = (1.0 - w_mult) * delta_l;
            dst_row[dx] = std::array::from_fn(|c| {
                sanitize_output(rgb[c] + w_mult * above[c] * ratio_delta + add_part, rgb[c])
            });
        }
    }
}
