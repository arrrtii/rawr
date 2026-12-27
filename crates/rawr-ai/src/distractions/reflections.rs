use crate::denoise::{decoded_to_linear_rec2020, pack_linear_rec2020_f16};
use crate::masks::smoothstep;
use rawr_core::CfaPattern;
use rawr_decode::{DecodedImage, DecodedPixels};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::time::Instant;
use tracing::info;

const REFLECTION_PROXY_MAX_DIM: usize = 768;
const LOG_SCALE: f32 = 12.0;

/// One-click window/glass reflection removal operating natively in **Linear Rec.2020**.
///
/// Estimates the additive reflection veil `R(x, y)` (both neutral veiling haze and smooth
/// chromatic ghost reflections) across wide (`~3%`) and medium (`~1%`) spatial scales using
/// fast separable minimum filters, local saturation/gradient cues, and Fast Guided Filter
/// edge-aware smoothing so crisp transmitted scene edges and HDR highlights are preserved.
///
/// `strength` in `[0.0, 1.0]` controls reflection suppression intensity (`0.0` = bypass/convert
/// only, `1.0` = full suppression).
pub fn remove_window_reflections(decoded: &DecodedImage, strength: f32) -> DecodedImage {
    let start = Instant::now();
    let w = decoded.width as usize;
    let h = decoded.height as usize;
    let strength = strength.clamp(0.0, 1.0);

    let linear = decoded_to_linear_rec2020(decoded);

    let processed = if w == 0 || h == 0 || strength <= 1e-4 {
        linear
    } else {
        remove_reflections_linear_rec2020(&linear, w, h, strength)
    };

    let rgba_f16 = pack_linear_rec2020_f16(&processed);
    let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;

    let mut metadata = decoded.metadata.clone();
    metadata.cfa_label = CfaPattern::LinearRgb.label().to_owned();
    metadata.decoder_backend = if metadata.decoder_backend.is_empty() {
        "AI Reflection Removal".to_owned()
    } else if metadata.decoder_backend.contains("AI Reflection Removal") {
        metadata.decoder_backend.clone()
    } else {
        format!("{} + AI Reflection Removal", metadata.decoder_backend)
    };

    info!(
        "Removed window reflections on {} ({}x{}, strength={:.2}) in {:.1} ms",
        metadata.display_name, decoded.width, decoded.height, strength, elapsed_ms
    );

    DecodedImage {
        width: decoded.width,
        height: decoded.height,
        pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
        metadata,
    }
}

#[inline]
fn linear_to_perceptual(v: f32) -> f32 {
    let v = v.max(0.0);
    (1.0 + LOG_SCALE * v).ln() / (1.0 + LOG_SCALE).ln()
}

#[inline]
fn perceptual_to_linear(p: f32) -> f32 {
    let p = p.max(0.0);
    ((p * (1.0 + LOG_SCALE).ln()).exp() - 1.0).max(0.0) / LOG_SCALE
}

#[inline]
fn rec2020_luma(rgb: [f32; 3]) -> f32 {
    0.2627 * rgb[0] + 0.6780 * rgb[1] + 0.0593 * rgb[2]
}

fn remove_reflections_linear_rec2020(
    src: &[[f32; 3]],
    w: usize,
    h: usize,
    strength: f32,
) -> Vec<[f32; 3]> {
    // 1. Build proxy grid (capped at REFLECTION_PROXY_MAX_DIM long edge) for fast O(N)
    // multi-scale minimum filtering + Fast Guided Filter coefficient estimation.
    let long_edge = w.max(h);
    let (pw, ph, proxy_lin) = if long_edge <= REFLECTION_PROXY_MAX_DIM {
        (w, h, src.to_vec())
    } else {
        let scale = REFLECTION_PROXY_MAX_DIM as f32 / long_edge as f32;
        let pw = ((w as f32 * scale).round() as usize).max(1);
        let ph = ((h as f32 * scale).round() as usize).max(1);
        (pw, ph, downsample_linear_rgb(src, w, h, pw, ph))
    };

    let pn = pw * ph;
    let pdim = pw.max(ph);
    let r_wide = ((pdim as f32 * 0.03).round() as usize).clamp(3, 48);
    let r_med = ((pdim as f32 * 0.01).round() as usize).clamp(1, 18);

    // Perceptual log-compressed RGB channels, guide luminance, dark channel, and saturation.
    let mut g_r = vec![0.0f32; pn];
    let mut g_g = vec![0.0f32; pn];
    let mut g_b = vec![0.0f32; pn];
    let mut luma_p = vec![0.0f32; pn];
    let mut dark_p = vec![0.0f32; pn];
    let mut sat_p = vec![0.0f32; pn];

    g_r.par_iter_mut()
        .zip(g_g.par_iter_mut())
        .zip(g_b.par_iter_mut())
        .zip(luma_p.par_iter_mut())
        .zip(dark_p.par_iter_mut())
        .zip(sat_p.par_iter_mut())
        .zip(proxy_lin.par_iter())
        .for_each(|((((((pr, pg), pb), lp), dp), sp), lin)| {
            let r = linear_to_perceptual(lin[0]);
            let g = linear_to_perceptual(lin[1]);
            let b = linear_to_perceptual(lin[2]);
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            *pr = r;
            *pg = g;
            *pb = b;
            *lp = rec2020_luma([r, g, b]);
            *dp = min_c;
            *sp = (max_c - min_c) / (max_c + 0.05);
        });

    // Multi-scale local minimum (dark-channel + per-channel veiling glare floor).
    let dark_min_wide = separable_min_filter(&dark_p, pw, ph, r_wide);
    let dark_min_med = separable_min_filter(&dark_p, pw, ph, r_med);

    let ch_min_wide = [
        separable_min_filter(&g_r, pw, ph, r_wide),
        separable_min_filter(&g_g, pw, ph, r_wide),
        separable_min_filter(&g_b, pw, ph, r_wide),
    ];
    let ch_min_med = [
        separable_min_filter(&g_r, pw, ph, r_med),
        separable_min_filter(&g_g, pw, ph, r_med),
        separable_min_filter(&g_b, pw, ph, r_med),
    ];

    // 2. Local color saturation and local gradient energy cues.
    let local_sat = parallel_box_blur(&sat_p, pw, ph, r_med.max(2));
    let grad_p = compute_sobel_gradient(&luma_p, pw, ph);
    let local_grad = parallel_box_blur(&grad_p, pw, ph, r_med.max(2));

    // Estimate raw linear reflection veil per channel + glass-reflection probability map.
    let mut raw_r = vec![0.0f32; pn];
    let mut raw_g = vec![0.0f32; pn];
    let mut raw_b = vec![0.0f32; pn];
    let mut refl_prob = vec![0.0f32; pn];

    raw_r
        .par_iter_mut()
        .zip(raw_g.par_iter_mut())
        .zip(raw_b.par_iter_mut())
        .zip(refl_prob.par_iter_mut())
        .enumerate()
        .for_each(|(i, (((rr, rg), rb), prob_out))| {
            // Blend wide (~3%) and medium (~1%) local minimum floors.
            let floor_dark = 0.58 * dark_min_wide[i] + 0.42 * dark_min_med[i];

            // Three physical reflection cues:
            // (a) elevated local veiling glare floor,
            // (b) reduced local color saturation from additive glare,
            // (c) smooth low-gradient veil relative to sharp transmitted textures.
            let veil_cue = smoothstep(0.06, 0.36, floor_dark);
            let low_sat_cue = 1.0 - smoothstep(0.32, 0.82, local_sat[i]);
            let smooth_cue = 1.0 - smoothstep(0.18, 0.58, local_grad[i]);

            let prob = veil_cue * (0.38 + 0.62 * low_sat_cue) * (0.48 + 0.52 * smooth_cue);
            *prob_out = prob;

            if prob <= 1e-4 {
                *rr = 0.0;
                *rg = 0.0;
                *rb = 0.0;
                return;
            }

            // Allow smooth chromatic ghost reflections (warm lamp / blue sky tint) while
            // protecting vivid transmitted scene colors via a saturation-aware chromatic bound.
            let chroma_ghost_w = (1.0 - smoothstep(0.12, 0.35, local_sat[i])) * 0.65;
            let max_chroma_delta = 0.35 * floor_dark;

            let mut est_lin = [0.0f32; 3];
            for c in 0..3 {
                let floor_c = 0.58 * ch_min_wide[c][i] + 0.42 * ch_min_med[c][i];
                let chroma_delta = (floor_c - floor_dark).clamp(0.0, max_chroma_delta);
                let veil_p = floor_dark + chroma_ghost_w * chroma_delta;
                // Convert perceptual floor back to scene-linear Rec.2020 radiance.
                est_lin[c] = perceptual_to_linear(veil_p) * prob * 0.88;
            }

            *rr = est_lin[0];
            *rg = est_lin[1];
            *rb = est_lin[2];
        });

    // 3. Edge-aware guided smoothing of R(x, y) (Fast Guided Filter coefficients).
    let guide_r = r_med.max(3);
    let guide_eps = 0.015;
    let (mean_a_r, mean_b_r) = guided_filter_coeffs(&luma_p, &raw_r, pw, ph, guide_r, guide_eps);
    let (mean_a_g, mean_b_g) = guided_filter_coeffs(&luma_p, &raw_g, pw, ph, guide_r, guide_eps);
    let (mean_a_b, mean_b_b) = guided_filter_coeffs(&luma_p, &raw_b, pw, ph, guide_r, guide_eps);
    let smooth_prob = parallel_box_blur(&refl_prob, pw, ph, guide_r);

    // 4. Subtract strength * R(x, y) from full-resolution Linear Rec.2020 with C1 soft-floor
    // shadow protection + subtle Fresnel transmittance contrast restoration.
    let mut out = vec![[0.0f32; 3]; w * h];
    let exact_res = pw == w && ph == h;
    let sx_scale = pw as f32 / w as f32;
    let sy_scale = ph as f32 / h as f32;

    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            let src_row = &src[y * w..(y + 1) * w];
            let (py0, py1, wy0, wy1) = if exact_res {
                (y, y, 1.0f32, 0.0f32)
            } else {
                let fy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (ph - 1) as f32);
                let y0 = fy.floor() as usize;
                let y1 = (y0 + 1).min(ph - 1);
                let wy = fy - y0 as f32;
                (y0, y1, 1.0 - wy, wy)
            };
            let row0 = py0 * pw;
            let row1 = py1 * pw;

            for (x, dst) in out_row.iter_mut().enumerate() {
                let lin = src_row[x];
                let (ar, br, ag, bg, ab, bb, prob) = if exact_res {
                    let idx = row0 + x;
                    (
                        mean_a_r[idx],
                        mean_b_r[idx],
                        mean_a_g[idx],
                        mean_b_g[idx],
                        mean_a_b[idx],
                        mean_b_b[idx],
                        smooth_prob[idx],
                    )
                } else {
                    let fx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (pw - 1) as f32);
                    let x0 = fx.floor() as usize;
                    let x1 = (x0 + 1).min(pw - 1);
                    let wx1 = fx - x0 as f32;
                    let wx0 = 1.0 - wx1;

                    let w00 = wx0 * wy0;
                    let w10 = wx1 * wy0;
                    let w01 = wx0 * wy1;
                    let w11 = wx1 * wy1;
                    let i00 = row0 + x0;
                    let i10 = row0 + x1;
                    let i01 = row1 + x0;
                    let i11 = row1 + x1;

                    let bilerp = |buf: &[f32]| -> f32 {
                        buf[i00] * w00 + buf[i10] * w10 + buf[i01] * w01 + buf[i11] * w11
                    };
                    (
                        bilerp(&mean_a_r),
                        bilerp(&mean_b_r),
                        bilerp(&mean_a_g),
                        bilerp(&mean_b_g),
                        bilerp(&mean_a_b),
                        bilerp(&mean_b_b),
                        bilerp(&smooth_prob),
                    )
                };

                let lp = rec2020_luma([
                    linear_to_perceptual(lin[0]),
                    linear_to_perceptual(lin[1]),
                    linear_to_perceptual(lin[2]),
                ]);

                let r_est = [
                    (ar * lp + br).max(0.0),
                    (ag * lp + bg).max(0.0),
                    (ab * lp + bb).max(0.0),
                ];

                // Gentle Fresnel transmittance restoration (tapers smoothly on HDR speculars).
                let lin_lum = rec2020_luma(lin);
                let hdr_taper = 1.0 - smoothstep(1.2, 3.0, lin_lum);
                let fresnel_gain = 1.0 + 0.14 * strength * prob.clamp(0.0, 1.0) * hdr_taper;

                let mut res = [0.0f32; 3];
                for c in 0..3 {
                    let v = lin[c].max(0.0);
                    let sub = strength * r_est[c];
                    let cleaned = subtract_with_soft_floor(v, sub);
                    let boosted = cleaned * fresnel_gain;
                    res[c] = if boosted.is_finite() {
                        boosted.max(0.0)
                    } else {
                        v
                    };
                }
                *dst = res;
            }
        });

    out
}

/// C1-continuous soft-floor subtraction: exact linear subtraction when `sub <= 0.65 * val`,
/// smoothly rolling off asymptotically below `0.88 * val` so true shadows never crush to black.
#[inline]
fn subtract_with_soft_floor(val: f32, sub: f32) -> f32 {
    if val <= 1e-7 || sub <= 0.0 {
        return val.max(0.0);
    }
    const KNEE: f32 = 0.65;
    const MAX_FRAC: f32 = 0.88;
    const HEADROOM: f32 = MAX_FRAC - KNEE;

    let ratio = sub / val;
    let frac = if ratio <= KNEE {
        ratio
    } else {
        let excess = ratio - KNEE;
        KNEE + HEADROOM * (excess / (HEADROOM + excess))
    };
    (val * (1.0 - frac)).max(0.0)
}

fn downsample_linear_rgb(
    src: &[[f32; 3]],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<[f32; 3]> {
    let mut out = vec![[0.0f32; 3]; dst_w * dst_h];
    out.par_chunks_exact_mut(dst_w)
        .enumerate()
        .for_each(|(dy, row)| {
            let y0 = (dy * src_h) / dst_h;
            let y1 = (((dy + 1) * src_h) / dst_h).max(y0 + 1).min(src_h);
            for (dx, dst) in row.iter_mut().enumerate() {
                let x0 = (dx * src_w) / dst_w;
                let x1 = (((dx + 1) * src_w) / dst_w).max(x0 + 1).min(src_w);

                let mut sum = [0.0f32; 3];
                let mut cnt = 0.0f32;
                for sy in y0..y1 {
                    let srow = sy * src_w;
                    for sx in x0..x1 {
                        let px = src[srow + sx];
                        sum[0] += px[0];
                        sum[1] += px[1];
                        sum[2] += px[2];
                        cnt += 1.0;
                    }
                }
                let inv = 1.0 / cnt.max(1.0);
                *dst = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
            }
        });
    out
}

/// Fast O(N) separable 2D sliding-window minimum filter using monotonic deque (Lemire's algorithm),
/// parallelized across rows and transposed columns with `rayon`.
fn separable_min_filter(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }

    // Horizontal pass: w x h -> w x h
    let mut horiz = vec![0.0f32; w * h];
    horiz
        .par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &src[y * w..(y + 1) * w];
            min_filter_1d(src_row, dst_row, radius);
        });

    // Transpose (w x h -> h x w) so the vertical pass executes contiguously in L1 cache.
    let mut trans = vec![0.0f32; w * h];
    trans
        .par_chunks_exact_mut(h)
        .enumerate()
        .for_each(|(x, col_dst)| {
            for (y, dst) in col_dst.iter_mut().enumerate() {
                *dst = horiz[y * w + x];
            }
        });

    // Vertical pass on transposed buffer (h x w -> h x w).
    let mut vert_t = vec![0.0f32; w * h];
    vert_t
        .par_chunks_exact_mut(h)
        .enumerate()
        .for_each(|(x, dst_col)| {
            let src_col = &trans[x * h..(x + 1) * h];
            min_filter_1d(src_col, dst_col, radius);
        });

    // Transpose back (h x w -> w x h).
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            for (x, dst) in out_row.iter_mut().enumerate() {
                *dst = vert_t[x * h + y];
            }
        });
    out
}

/// O(N) 1D sliding-window minimum with clamped boundaries.
fn min_filter_1d(src: &[f32], dst: &mut [f32], radius: usize) {
    let len = src.len();
    if len == 0 {
        return;
    }
    let mut deque: VecDeque<usize> = VecDeque::with_capacity((2 * radius + 2).min(len + 1));
    let init_end = radius.min(len - 1);
    for (j, &v) in src.iter().enumerate().take(init_end + 1) {
        while let Some(&back) = deque.back() {
            if src[back] >= v {
                deque.pop_back();
            } else {
                break;
            }
        }
        deque.push_back(j);
    }

    for (i, out_slot) in dst.iter_mut().enumerate() {
        if i > 0 {
            let right = i + radius;
            if right < len {
                let v = src[right];
                while let Some(&back) = deque.back() {
                    if src[back] >= v {
                        deque.pop_back();
                    } else {
                        break;
                    }
                }
                deque.push_back(right);
            }
            let left = i.saturating_sub(radius);
            while let Some(&front) = deque.front() {
                if front < left {
                    deque.pop_front();
                } else {
                    break;
                }
            }
        }
        *out_slot = src[*deque.front().unwrap_or(&i)];
    }
}

/// Parallel O(N) separable box blur with clamp-to-edge boundary handling.
fn parallel_box_blur(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let r = radius as isize;
    let wi = w as isize;
    let hi = h as isize;
    let inv_win = 1.0 / (2 * radius + 1) as f32;

    let mut tmp = vec![0.0f32; w * h];
    tmp.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &src[y * w..(y + 1) * w];
            let mut sum = 0.0f32;
            for dx in -r..=r {
                sum += src_row[dx.clamp(0, wi - 1) as usize];
            }
            dst_row[0] = sum * inv_win;
            for (x, slot) in dst_row.iter_mut().enumerate().skip(1) {
                let add_x = (x as isize + r).clamp(0, wi - 1) as usize;
                let rem_x = (x as isize - r - 1).clamp(0, wi - 1) as usize;
                sum += src_row[add_x] - src_row[rem_x];
                *slot = sum * inv_win;
            }
        });

    // Transpose -> horizontal blur -> transpose back for cache-optimal parallel vertical pass.
    let mut trans = vec![0.0f32; w * h];
    trans
        .par_chunks_exact_mut(h)
        .enumerate()
        .for_each(|(x, col)| {
            for (y, dst) in col.iter_mut().enumerate() {
                *dst = tmp[y * w + x];
            }
        });

    let mut vert_t = vec![0.0f32; w * h];
    vert_t
        .par_chunks_exact_mut(h)
        .enumerate()
        .for_each(|(x, dst_col)| {
            let src_col = &trans[x * h..(x + 1) * h];
            let mut sum = 0.0f32;
            for dy in -r..=r {
                sum += src_col[dy.clamp(0, hi - 1) as usize];
            }
            dst_col[0] = sum * inv_win;
            for (y, slot) in dst_col.iter_mut().enumerate().skip(1) {
                let add_y = (y as isize + r).clamp(0, hi - 1) as usize;
                let rem_y = (y as isize - r - 1).clamp(0, hi - 1) as usize;
                sum += src_col[add_y] - src_col[rem_y];
                *slot = sum * inv_win;
            }
        });

    let mut out = vec![0.0f32; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            for (x, dst) in out_row.iter_mut().enumerate() {
                *dst = vert_t[x * h + y];
            }
        });
    out
}

/// Computes unbounded Guided Filter linear coefficients `(mean_a, mean_b)` suitable for
/// Fast Guided Filter upsampling without clipping HDR linear radiance values.
fn guided_filter_coeffs(
    guide: &[f32],
    src: &[f32],
    w: usize,
    h: usize,
    radius: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let n = w * h;
    let mean_i = parallel_box_blur(guide, w, h, radius);
    let mean_p = parallel_box_blur(src, w, h, radius);

    let mut ii = vec![0.0f32; n];
    let mut ip = vec![0.0f32; n];
    ii.par_iter_mut()
        .zip(ip.par_iter_mut())
        .enumerate()
        .for_each(|(idx, (ii_slot, ip_slot))| {
            let g = guide[idx];
            *ii_slot = g * g;
            *ip_slot = g * src[idx];
        });

    let corr_i = parallel_box_blur(&ii, w, h, radius);
    let corr_ip = parallel_box_blur(&ip, w, h, radius);

    let mut a = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    a.par_iter_mut()
        .zip(b.par_iter_mut())
        .enumerate()
        .for_each(|(idx, (a_slot, b_slot))| {
            let mi = mean_i[idx];
            let mp = mean_p[idx];
            let var_i = (corr_i[idx] - mi * mi).max(0.0);
            let cov_ip = corr_ip[idx] - mi * mp;
            let ai = cov_ip / (var_i + eps);
            *a_slot = ai;
            *b_slot = mp - ai * mi;
        });

    let mean_a = parallel_box_blur(&a, w, h, radius);
    let mean_b = parallel_box_blur(&b, w, h, radius);
    (mean_a, mean_b)
}

fn compute_sobel_gradient(luma: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut grad = vec![0.0f32; w * h];
    grad.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(h - 1);
            for (x, dst) in out_row.iter_mut().enumerate() {
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(w - 1);

                let tl = luma[ym * w + xm];
                let tc = luma[ym * w + x];
                let tr = luma[ym * w + xp];
                let ml = luma[y * w + xm];
                let mr = luma[y * w + xp];
                let bl = luma[yp * w + xm];
                let bc = luma[yp * w + x];
                let br = luma[yp * w + xp];

                let gx = (-tl + tr - 2.0 * ml + 2.0 * mr - bl + br) * 0.25;
                let gy = (-tl - 2.0 * tc - tr + bl + 2.0 * bc + br) * 0.25;
                *dst = (gx * gx + gy * gy).sqrt();
            }
        });
    grad
}
