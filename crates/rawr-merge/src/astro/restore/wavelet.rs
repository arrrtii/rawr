//! Star- and edge-preserving 4-scale isotropic `B_3`-spline à trous wavelet denoising.

use super::filters::b3_convolve_2d;
use super::{
    Error, NOISE_EPS, TileRect, check, process_tiled, rgb_to_ycc, sanitize_output, ycc_to_rgb,
};
use crate::LinearFrame;
use std::sync::atomic::AtomicBool;

/// Exact halo for 4 à trous `B_3` scales (`2+4+8+16 = 30`) plus `B_3(step = 8)`
/// multiscale support smoothing (+16) and one adjacent support pixel.
const PAD_WAVELET: usize = 47;
const WAVELET_SCALES: usize = 4;
/// `sqrt(2 / pi)`: `E[|Z|]` for `Z ~ N(0, 1)`.
const SQRT_2_OVER_PI: f32 = 0.797_884_6;

/// Exact white-noise standard deviation ratio `sigma_j / sigma` for 2D separable
/// `B_3`-spline à trous wavelets at scales `j = 0..4`.
pub(super) const WAVELET_SIGMA: [f32; WAVELET_SCALES] =
    [0.890_796_3, 0.200_663_9, 0.085_507_5, 0.041_217_4];
const LUMA_AMOUNT: [f32; WAVELET_SCALES] = [1.0, 0.88, 0.72, 0.55];
const CHROMA_AMOUNT: [f32; WAVELET_SCALES] = [1.0, 0.95, 0.88, 0.78];
const LUMA_K: [f32; WAVELET_SCALES] = [3.2, 2.8, 2.4, 2.0];
const CHROMA_K: [f32; WAVELET_SCALES] = [3.5, 3.2, 2.8, 2.4];

struct WaveletParams {
    sigma_ycc: [f32; 3],
    amount_y: [f32; WAVELET_SCALES],
    amount_c: [f32; WAVELET_SCALES],
    k_y: [f32; WAVELET_SCALES],
    k_c: [f32; WAVELET_SCALES],
}

pub(super) fn apply_wavelet_denoise(
    frame: &mut LinearFrame,
    denoise: f32,
    sigma_ycc: [f32; 3],
    stop: &AtomicBool,
) -> Result<(), Error> {
    let luma_strength = (denoise.powf(0.75) * 0.95).min(0.96);
    let chroma_strength = (denoise.powf(0.65) * 0.97).min(0.97);
    let luma_k_scale = 0.65 + 0.55 * denoise;
    let chroma_k_scale = 0.70 + 0.55 * denoise;

    let params = WaveletParams {
        sigma_ycc,
        amount_y: std::array::from_fn(|j| (luma_strength * LUMA_AMOUNT[j]).min(0.96)),
        amount_c: std::array::from_fn(|j| (chroma_strength * CHROMA_AMOUNT[j]).min(0.97)),
        k_y: std::array::from_fn(|j| LUMA_K[j] * luma_k_scale),
        k_c: std::array::from_fn(|j| CHROMA_K[j] * chroma_k_scale),
    };

    process_tiled(frame, PAD_WAVELET, stop, |src, rect, out, cancel| {
        denoise_tile(src, rect, out, &params, cancel)
    })
}

fn denoise_tile(
    frame: &LinearFrame,
    rect: TileRect,
    out: &mut [[f32; 3]],
    params: &WaveletParams,
    stop: &AtomicBool,
) -> Result<(), Error> {
    check(stop)?;
    let (fw, fh) = (frame.width as usize, frame.height as usize);
    let pad = PAD_WAVELET;
    let (bw, bh) = (rect.width + 2 * pad, rect.height + 2 * pad);
    let n = bw * bh;

    let mut approx: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0f32; n]);
    for by in 0..bh {
        let gy = (rect.y0 as isize + by as isize - pad as isize).clamp(0, fh as isize - 1) as usize;
        let src_row = &frame.rgb[gy * fw..(gy + 1) * fw];
        let row_off = by * bw;
        for bx in 0..bw {
            let gx =
                (rect.x0 as isize + bx as isize - pad as isize).clamp(0, fw as isize - 1) as usize;
            let ycc = rgb_to_ycc(src_row[gx]);
            for c in 0..3 {
                approx[c][row_off + bx] = ycc[c];
            }
        }
    }

    let mut accum: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0f32; rect.width * rect.height]);
    let mut detail: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0f32; n]);
    let mut env: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0f32; n]);
    let mut tmp = vec![0.0f32; n];
    let mut next = vec![0.0f32; n];

    for (j, &tau) in WAVELET_SIGMA.iter().enumerate() {
        check(stop)?;
        let step = 1usize << j;
        for c in 0..3 {
            b3_convolve_2d(&approx[c], &mut tmp, &mut next, bw, bh, step);
            for ((d, &a), &nx) in detail[c].iter_mut().zip(&approx[c]).zip(&next) {
                *d = a - nx;
            }
            std::mem::swap(&mut approx[c], &mut next);

            let sig = params.sigma_ycc[c] * tau;
            if sig > NOISE_EPS {
                let inv_mean = (SQRT_2_OVER_PI * sig).recip();
                // Carry only excess above noise across scales so stars and edges
                // protect both their positive core and matching negative surround
                // lobe without elevating the empty-sky noise floor.
                for ((dst, &prev), &d) in next.iter_mut().zip(&env[c]).zip(&detail[c]) {
                    let carry = (prev - 1.5).max(0.0);
                    *dst = carry.max(d.abs() * inv_mean);
                }
                b3_convolve_2d(&next, &mut tmp, &mut env[c], bw, bh, step);
            }
        }
        shrink_wavelet_scale(&detail, &env, &mut accum, rect, bw, j, params);
    }

    for dy in 0..rect.height {
        let src_row = &frame.rgb[(rect.y0 + dy) * fw..(rect.y0 + dy + 1) * fw];
        let by = dy + pad;
        let out_row = dy * rect.width;
        for dx in 0..rect.width {
            let idx = by * bw + dx + pad;
            let oidx = out_row + dx;
            let ycc = std::array::from_fn(|c| approx[c][idx] + accum[c][oidx]);
            let rec = ycc_to_rgb(ycc);
            let orig = src_row[rect.x0 + dx];
            out[oidx] = std::array::from_fn(|c| sanitize_output(rec[c], orig[c]));
        }
    }
    Ok(())
}

fn shrink_wavelet_scale(
    detail: &[Vec<f32>; 3],
    env: &[Vec<f32>; 3],
    accum: &mut [Vec<f32>; 3],
    rect: TileRect,
    bw: usize,
    scale: usize,
    params: &WaveletParams,
) {
    let tau = WAVELET_SIGMA[scale];
    let sig: [f32; 3] = std::array::from_fn(|c| params.sigma_ycc[c] * tau);
    let amt = [
        params.amount_y[scale],
        params.amount_c[scale],
        params.amount_c[scale],
    ];
    let k = [params.k_y[scale], params.k_c[scale], params.k_c[scale]];

    for dy in 0..rect.height {
        let by = dy + PAD_WAVELET;
        let out_row = dy * rect.width;
        for dx in 0..rect.width {
            let idx = by * bw + dx + PAD_WAVELET;
            let oidx = out_row + dx;

            let snr: [f32; 3] = std::array::from_fn(|c| {
                if sig[c] > NOISE_EPS {
                    // Negative coefficients at the edge of a bright core
                    // carry real stellar flux. Extend strong support to the
                    // immediate surround, leaving flat-sky shrinkage alone.
                    let e = &env[c];
                    let adjacent = e[idx - 1].max(e[idx + 1]).max(e[idx - bw]).max(e[idx + bw]);
                    e[idx].max((adjacent - 1.5).max(0.))
                } else {
                    f32::INFINITY
                }
            });
            let s_chroma = snr[1].max(snr[2]);
            let eff_snr = [
                if s_chroma.is_finite() {
                    snr[0].max(0.65 * s_chroma)
                } else {
                    snr[0]
                },
                snr[1],
                snr[2],
            ];

            for c in 0..3 {
                let gain = if sig[c] > NOISE_EPS {
                    1.0 - amt[c] * (1.0 - wiener4_gain(eff_snr[c], k[c]))
                } else {
                    1.0
                };
                accum[c][oidx] += gain * detail[c][idx];
            }
        }
    }
}

#[inline]
fn wiener4_gain(snr: f32, threshold: f32) -> f32 {
    if !snr.is_finite() || threshold <= 0.0 {
        return 1.0;
    }
    if snr <= 0.0 {
        return 0.0;
    }
    if snr >= threshold {
        let r = threshold / snr;
        let r2 = r * r;
        1.0 / (1.0 + r2 * r2)
    } else {
        let r = snr / threshold;
        let r2 = r * r;
        let r4 = r2 * r2;
        r4 / (1.0 + r4)
    }
}
