use rayon::prelude::*;

/// Compact working image features extracted from the downsampled preview.
pub(super) struct FeatureImage {
    pub(super) w: usize,
    pub(super) h: usize,
    pub(super) rgb: Vec<[f32; 3]>,
    pub(super) luma: Vec<f32>,
    pub(super) grad: Vec<f32>,
    pub(super) grad_x: Vec<f32>,
    pub(super) grad_y: Vec<f32>,
    pub(super) texture: Vec<f32>,
}

pub(crate) fn compute_target_dims(src_w: u32, src_h: u32, mask_size: u32) -> (usize, usize) {
    let cap = mask_size.clamp(16, 1024);
    let max_dim = src_w.max(src_h).max(1);
    if max_dim <= cap {
        (src_w.max(1) as usize, src_h.max(1) as usize)
    } else {
        let scale = cap as f32 / max_dim as f32;
        let w = ((src_w as f32 * scale).round() as usize).max(1);
        let h = ((src_h as f32 * scale).round() as usize).max(1);
        (w, h)
    }
}

/// Area-averaging downsample + perceptual luminance, RGB Sobel gradient, and texture map.
pub(super) fn extract_features(
    rgba16_srgb: &[u16],
    src_w: usize,
    src_h: usize,
    w: usize,
    h: usize,
) -> FeatureImage {
    let n = w * h;
    let mut rgb = vec![[0.0f32; 3]; n];
    let mut luma = vec![0.0f32; n];
    let inv_u16 = 1.0 / 65535.0;

    for y in 0..h {
        let y0 = (y * src_h) / h;
        let y1 = (((y + 1) * src_h) / h).max(y0 + 1).min(src_h);
        for x in 0..w {
            let x0 = (x * src_w) / w;
            let x1 = (((x + 1) * src_w) / w).max(x0 + 1).min(src_w);

            let mut sum = [0.0f32; 3];
            let mut count = 0.0f32;
            for sy in y0..y1 {
                let row_base = sy * src_w;
                for sx in x0..x1 {
                    let idx = (row_base + sx) * 4;
                    sum[0] += rgba16_srgb[idx] as f32;
                    sum[1] += rgba16_srgb[idx + 1] as f32;
                    sum[2] += rgba16_srgb[idx + 2] as f32;
                    count += 1.0;
                }
            }

            let scale = inv_u16 / count.max(1.0);
            let r = (sum[0] * scale).clamp(0.0, 1.0);
            let g = (sum[1] * scale).clamp(0.0, 1.0);
            let b = (sum[2] * scale).clamp(0.0, 1.0);
            let i = y * w + x;
            rgb[i] = [r, g, b];
            luma[i] = 0.299 * r + 0.587 * g + 0.114 * b;
        }
    }

    // 3x3 Sobel gradient magnitude (total + directional |Gx|, |Gy|) across RGB channels.
    let mut grad = vec![0.0f32; n];
    let mut grad_x = vec![0.0f32; n];
    let mut grad_y = vec![0.0f32; n];
    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);

            let tl = rgb[ym * w + xm];
            let tc = rgb[ym * w + x];
            let tr = rgb[ym * w + xp];
            let ml = rgb[y * w + xm];
            let mr = rgb[y * w + xp];
            let bl = rgb[yp * w + xm];
            let bc = rgb[yp * w + x];
            let br = rgb[yp * w + xp];

            let mut gx_sq = 0.0f32;
            let mut gy_sq = 0.0f32;
            for c in 0..3 {
                let gx = -tl[c] + tr[c] - 2.0 * ml[c] + 2.0 * mr[c] - bl[c] + br[c];
                let gy = -tl[c] - 2.0 * tc[c] - tr[c] + bl[c] + 2.0 * bc[c] + br[c];
                gx_sq += (gx * gx) * (1.0 / 16.0);
                gy_sq += (gy * gy) * (1.0 / 16.0);
            }
            let idx = y * w + x;
            grad_x[idx] = (gx_sq / 3.0).sqrt();
            grad_y[idx] = (gy_sq / 3.0).sqrt();
            grad[idx] = ((gx_sq + gy_sq) / 3.0).sqrt();
        }
    }

    let tex_radius = (w.min(h) / 64).clamp(1, 3);
    let texture = box_blur(&grad, w, h, tex_radius);

    FeatureImage {
        w,
        h,
        rgb,
        luma,
        grad,
        grad_x,
        grad_y,
        texture,
    }
}

/// Extracts a downsampled perceptual luminance preview in `[0, 1]` for guided edge refinement.
#[cfg(feature = "onnx")]
#[allow(dead_code)]
pub(crate) fn extract_luma_preview(
    rgba16_srgb: &[u16],
    src_w: usize,
    src_h: usize,
    w: usize,
    h: usize,
) -> Vec<f32> {
    let mut luma = vec![0.0f32; w * h];
    let inv_u16 = 1.0 / 65535.0;

    for y in 0..h {
        let y0 = (y * src_h) / h;
        let y1 = (((y + 1) * src_h) / h).max(y0 + 1).min(src_h);
        for x in 0..w {
            let x0 = (x * src_w) / w;
            let x1 = (((x + 1) * src_w) / w).max(x0 + 1).min(src_w);

            let mut sum = [0.0f32; 3];
            let mut count = 0.0f32;
            for sy in y0..y1 {
                let row_base = sy * src_w;
                for sx in x0..x1 {
                    let idx = (row_base + sx) * 4;
                    sum[0] += rgba16_srgb[idx] as f32;
                    sum[1] += rgba16_srgb[idx + 1] as f32;
                    sum[2] += rgba16_srgb[idx + 2] as f32;
                    count += 1.0;
                }
            }

            let scale = inv_u16 / count.max(1.0);
            let r = (sum[0] * scale).clamp(0.0, 1.0);
            let g = (sum[1] * scale).clamp(0.0, 1.0);
            let b = (sum[2] * scale).clamp(0.0, 1.0);
            luma[y * w + x] = 0.299 * r + 0.587 * g + 0.114 * b;
        }
    }

    luma
}

/// Extracts an area-averaged (when downsampling) or bilinearly sampled (when upsampling)
/// sRGB `[0, 1]` 3-channel RGB preview from an `RGBA16` image buffer.
#[cfg_attr(not(feature = "onnx"), allow(dead_code))]
pub(crate) fn extract_rgb_preview(
    rgba16_srgb: &[u16],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<[f32; 3]> {
    let n = dst_w.saturating_mul(dst_h);
    if src_w == 0
        || src_h == 0
        || dst_w == 0
        || dst_h == 0
        || rgba16_srgb.len() < src_w.saturating_mul(src_h).saturating_mul(4)
    {
        return vec![[0.0; 3]; n];
    }

    let mut rgb = vec![[0.0f32; 3]; n];
    let inv_u16 = 1.0 / 65535.0;

    if dst_w <= src_w && dst_h <= src_h {
        // Area-averaging downsample prevents aliasing on fine edges and foliage.
        rgb.par_chunks_exact_mut(dst_w)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let y0 = (y * src_h) / dst_h;
                let y1 = (((y + 1) * src_h) / dst_h).max(y0 + 1).min(src_h);
                for (x, dst) in dst_row.iter_mut().enumerate() {
                    let x0 = (x * src_w) / dst_w;
                    let x1 = (((x + 1) * src_w) / dst_w).max(x0 + 1).min(src_w);

                    let mut sum = [0.0f32; 3];
                    let mut count = 0.0f32;
                    for sy in y0..y1 {
                        let row_base = sy * src_w;
                        for sx in x0..x1 {
                            let idx = (row_base + sx) * 4;
                            sum[0] += rgba16_srgb[idx] as f32;
                            sum[1] += rgba16_srgb[idx + 1] as f32;
                            sum[2] += rgba16_srgb[idx + 2] as f32;
                            count += 1.0;
                        }
                    }

                    let scale = inv_u16 / count.max(1.0);
                    *dst = [
                        (sum[0] * scale).clamp(0.0, 1.0),
                        (sum[1] * scale).clamp(0.0, 1.0),
                        (sum[2] * scale).clamp(0.0, 1.0),
                    ];
                }
            });
    } else {
        // Bilinear sampling when upscaling or mixed-axis resizing.
        let scale_x = src_w as f32 / dst_w as f32;
        let scale_y = src_h as f32 / dst_h as f32;
        let max_x = (src_w - 1) as f32;
        let max_y = (src_h - 1) as f32;

        rgb.par_chunks_exact_mut(dst_w)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
                let y0 = fy.floor() as usize;
                let y1 = (y0 + 1).min(src_h - 1);
                let wy = fy - y0 as f32;
                let wy0 = 1.0 - wy;
                let r0 = y0 * src_w;
                let r1 = y1 * src_w;

                for (x, dst) in dst_row.iter_mut().enumerate() {
                    let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
                    let x0 = fx.floor() as usize;
                    let x1 = (x0 + 1).min(src_w - 1);
                    let wx = fx - x0 as f32;
                    let wx0 = 1.0 - wx;

                    let w00 = wx0 * wy0;
                    let w10 = wx * wy0;
                    let w01 = wx0 * wy;
                    let w11 = wx * wy;

                    let i00 = (r0 + x0) * 4;
                    let i10 = (r0 + x1) * 4;
                    let i01 = (r1 + x0) * 4;
                    let i11 = (r1 + x1) * 4;

                    let r = (rgba16_srgb[i00] as f32 * w00
                        + rgba16_srgb[i10] as f32 * w10
                        + rgba16_srgb[i01] as f32 * w01
                        + rgba16_srgb[i11] as f32 * w11)
                        * inv_u16;
                    let g = (rgba16_srgb[i00 + 1] as f32 * w00
                        + rgba16_srgb[i10 + 1] as f32 * w10
                        + rgba16_srgb[i01 + 1] as f32 * w01
                        + rgba16_srgb[i11 + 1] as f32 * w11)
                        * inv_u16;
                    let b = (rgba16_srgb[i00 + 2] as f32 * w00
                        + rgba16_srgb[i10 + 2] as f32 * w10
                        + rgba16_srgb[i01 + 2] as f32 * w01
                        + rgba16_srgb[i11 + 2] as f32 * w11)
                        * inv_u16;

                    *dst = [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)];
                }
            });
    }

    rgb
}

/// Full 3-channel O(N) RGB Color-Guided Filter (He et al. 2013) with exact closed-form
/// 3×3 symmetric positive-definite covariance inversion `(Sigma_k + eps * I)^(-1)` per pixel.
///
/// Snaps coarse neural probability maps onto sharp chromatic AND luminance boundaries,
/// including iso-luminant color transitions that single-channel luminance filters miss.
#[cfg_attr(not(feature = "onnx"), allow(dead_code))]
pub(crate) fn guided_filter_rgb(
    guide_rgb: &[[f32; 3]],
    p: &[f32],
    w: usize,
    h: usize,
    radius: usize,
    eps: f32,
) -> Vec<f32> {
    let n = w.saturating_mul(h);
    if n == 0 || guide_rgb.len() < n || p.len() < n {
        return p.to_vec();
    }

    let mut ir = vec![0.0f32; n];
    let mut ig = vec![0.0f32; n];
    let mut ib = vec![0.0f32; n];
    for i in 0..n {
        ir[i] = guide_rgb[i][0];
        ig[i] = guide_rgb[i][1];
        ib[i] = guide_rgb[i][2];
    }

    let mean_r = box_blur(&ir, w, h, radius);
    let mean_g = box_blur(&ig, w, h, radius);
    let mean_b = box_blur(&ib, w, h, radius);
    let mean_p = box_blur(p, w, h, radius);

    let mut rr = vec![0.0f32; n];
    let mut rg = vec![0.0f32; n];
    let mut rb = vec![0.0f32; n];
    let mut gg = vec![0.0f32; n];
    let mut gb = vec![0.0f32; n];
    let mut bb = vec![0.0f32; n];
    let mut rp = vec![0.0f32; n];
    let mut gp = vec![0.0f32; n];
    let mut bp = vec![0.0f32; n];

    for i in 0..n {
        let r = ir[i];
        let g = ig[i];
        let b = ib[i];
        let pv = p[i];
        rr[i] = r * r;
        rg[i] = r * g;
        rb[i] = r * b;
        gg[i] = g * g;
        gb[i] = g * b;
        bb[i] = b * b;
        rp[i] = r * pv;
        gp[i] = g * pv;
        bp[i] = b * pv;
    }

    let mean_rr = box_blur(&rr, w, h, radius);
    let mean_rg = box_blur(&rg, w, h, radius);
    let mean_rb = box_blur(&rb, w, h, radius);
    let mean_gg = box_blur(&gg, w, h, radius);
    let mean_gb = box_blur(&gb, w, h, radius);
    let mean_bb = box_blur(&bb, w, h, radius);
    let mean_rp = box_blur(&rp, w, h, radius);
    let mean_gp = box_blur(&gp, w, h, radius);
    let mean_bp = box_blur(&bp, w, h, radius);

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

        // Symmetric 3x3 regularized covariance matrix (Sigma_k + eps * I).
        let v_rr = (mean_rr[i] as f64 - mr * mr).max(0.0) + eps64;
        let v_rg = mean_rg[i] as f64 - mr * mg;
        let v_rb = mean_rb[i] as f64 - mr * mb;
        let v_gg = (mean_gg[i] as f64 - mg * mg).max(0.0) + eps64;
        let v_gb = mean_gb[i] as f64 - mg * mb;
        let v_bb = (mean_bb[i] as f64 - mb * mb).max(0.0) + eps64;

        let c_rp = mean_rp[i] as f64 - mr * mp;
        let c_gp = mean_gp[i] as f64 - mg * mp;
        let c_bp = mean_bp[i] as f64 - mb * mp;

        // Exact symmetric adjugate (cofactor) entries of (Sigma_k + eps * I).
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
    let mean_b_coeff = box_blur(&b_coeff, w, h, radius);

    let mut out = vec![0.0f32; n];
    for i in 0..n {
        out[i] = (mean_ar[i] * ir[i] + mean_ag[i] * ig[i] + mean_ab[i] * ib[i] + mean_b_coeff[i])
            .clamp(0.0, 1.0);
    }
    out
}

/// Fast O(N) edge-aware Guided Filter (He et al. 2013).
pub(crate) fn guided_filter(
    guide: &[f32],
    src: &[f32],
    w: usize,
    h: usize,
    radius: usize,
    eps: f32,
) -> Vec<f32> {
    let n = w * h;
    let mean_i = box_blur(guide, w, h, radius);
    let mean_p = box_blur(src, w, h, radius);

    let mut ii = vec![0.0f32; n];
    let mut ip = vec![0.0f32; n];
    for idx in 0..n {
        ii[idx] = guide[idx] * guide[idx];
        ip[idx] = guide[idx] * src[idx];
    }

    let corr_i = box_blur(&ii, w, h, radius);
    let corr_ip = box_blur(&ip, w, h, radius);

    let mut a = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    for idx in 0..n {
        let var_i = (corr_i[idx] - mean_i[idx] * mean_i[idx]).max(0.0);
        let cov_ip = corr_ip[idx] - mean_i[idx] * mean_p[idx];
        a[idx] = cov_ip / (var_i + eps);
        b[idx] = mean_p[idx] - a[idx] * mean_i[idx];
    }

    let mean_a = box_blur(&a, w, h, radius);
    let mean_b = box_blur(&b, w, h, radius);

    let mut out = vec![0.0f32; n];
    for idx in 0..n {
        out[idx] = (mean_a[idx] * guide[idx] + mean_b[idx]).clamp(0.0, 1.0);
    }
    out
}

/// Separable O(N) box blur with clamp-to-edge boundary handling.
pub(crate) fn box_blur(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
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

    // Horizontal pass using running sum.
    for y in 0..h {
        let row = y * w;
        let mut sum = 0.0f32;
        for dx in -r..=r {
            let sx = dx.clamp(0, wi - 1) as usize;
            sum += src[row + sx];
        }
        tmp[row] = sum * inv_win;
        for x in 1..w {
            let add_x = (x as isize + r).clamp(0, wi - 1) as usize;
            let rem_x = (x as isize - r - 1).clamp(0, wi - 1) as usize;
            sum += src[row + add_x] - src[row + rem_x];
            tmp[row + x] = sum * inv_win;
        }
    }

    // Keep a running sum per column. Walking contiguous rows preserves the
    // accumulation order without striding down 1024-wide maps for every channel.
    let mut sums = vec![0.0f32; w];
    let row = |y: isize| {
        let start = y.clamp(0, hi - 1) as usize * w;
        &tmp[start..start + w]
    };
    for dy in -r..=r {
        for (sum, &v) in sums.iter_mut().zip(row(dy)) {
            *sum += v;
        }
    }
    for (y, dst) in out.chunks_exact_mut(w).enumerate() {
        if y != 0 {
            let add = row(y as isize + r);
            let remove = row(y as isize - r - 1);
            for ((sum, &a), &b) in sums.iter_mut().zip(add).zip(remove) {
                *sum += a - b;
            }
        }
        for (pixel, &sum) in dst.iter_mut().zip(&sums) {
            *pixel = sum * inv_win;
        }
    }

    out
}

pub(super) fn box_blur_channel(
    rgb: &[[f32; 3]],
    channel: usize,
    w: usize,
    h: usize,
    radius: usize,
) -> Vec<f32> {
    let ch: Vec<f32> = rgb.iter().map(|p| p[channel]).collect();
    box_blur(&ch, w, h, radius)
}

#[inline]
pub(crate) fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub(crate) fn quantize_u8(src: &[f32]) -> Vec<u8> {
    src.iter()
        .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect()
}
