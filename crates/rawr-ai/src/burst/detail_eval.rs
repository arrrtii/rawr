//! Scale-matched same-content verification and noise-compensated sharpness
//! measurement for cross-frame detail recovery.
use super::{Patch, geometry, luma, sample, sample_bicubic};
use image::RgbaImage;
use std::f32::consts::FRAC_1_SQRT_2;

pub(super) struct SharpnessStats {
    pub raw: f32,
    pub norm: f32,
    pub axes: [f32; 4],
}

pub(super) struct ContentCheck {
    pub similarity: f32,
    pub seam_diff: f32,
}

struct MatchedCrops {
    gw: usize,
    gh: usize,
    fw: usize,
    b_ref: Vec<[f32; 3]>,
    d_best: Vec<[f32; 3]>,
}

const VERIFY_PAD: usize = 5;

const BLUR_KERNELS: [(f32, f32); 11] = [
    (0.0, 0.0),
    (0.7, 0.7),
    (1.15, 1.15),
    (1.65, 1.65),
    (2.3, 2.3),
    (3.2, 3.2),
    (4.3, 4.3),
    (2.0, 0.6),
    (0.6, 2.0),
    (3.2, 0.7),
    (0.7, 3.2),
];

fn gaussian_kernel(sigma: f32) -> Vec<f32> {
    if sigma <= 0.15 {
        return vec![1.0];
    }
    let radius = (sigma * 2.5).ceil().clamp(1.0, 5.0) as i32;
    let inv2 = 0.5 / (sigma * sigma);
    let mut weights = Vec::with_capacity((radius * 2 + 1) as usize);
    let mut sum = 0.0f32;
    for i in -radius..=radius {
        let v = (-(i * i) as f32 * inv2).exp();
        sum += v;
        weights.push(v);
    }
    for w in &mut weights {
        *w /= sum;
    }
    weights
}

fn blur_rgb(src: &[[f32; 3]], w: usize, h: usize, sx: f32, sy: f32) -> Vec<[f32; 3]> {
    if sx <= 0.15 && sy <= 0.15 {
        return src.to_vec();
    }
    let kx = gaussian_kernel(sx);
    let rx = (kx.len() / 2) as i32;
    let mut tmp = vec![[0.0f32; 3]; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            for (ki, &kw) in kx.iter().enumerate() {
                let xi = (x as i32 + ki as i32 - rx).clamp(0, w as i32 - 1) as usize;
                let p = src[row + xi];
                for c in 0..3 {
                    acc[c] += p[c] * kw;
                }
            }
            tmp[row + x] = acc;
        }
    }
    let ky = gaussian_kernel(sy);
    let ry = (ky.len() / 2) as i32;
    let mut out = vec![[0.0f32; 3]; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            for (ki, &kw) in ky.iter().enumerate() {
                let yi = (y as i32 + ki as i32 - ry).clamp(0, h as i32 - 1) as usize;
                let p = tmp[yi * w + x];
                for c in 0..3 {
                    acc[c] += p[c] * kw;
                }
            }
            out[y * w + x] = acc;
        }
    }
    out
}

fn sample_matched_crops(
    base: &RgbaImage,
    donor: &RgbaImage,
    patch: &Patch,
) -> Option<MatchedCrops> {
    let [cx, cy, bw, bh] = geometry(patch.area);
    let px_w = bw * base.width() as f32;
    let px_h = bh * base.height() as f32;
    let max_px = px_w.max(px_h).max(1.0);
    let gw = ((px_w / max_px) * 48.0).round().clamp(16.0, 48.0) as usize;
    let gh = ((px_h / max_px) * 48.0).round().clamp(16.0, 48.0) as usize;
    let fw = gw + VERIFY_PAD * 2;
    let fh = gh + VERIFY_PAD * 2;
    let mut b_raw = vec![[0.0f32; 3]; fw * fh];
    let mut d_raw = vec![[0.0f32; 3]; fw * fh];
    for y in 0..fh {
        let ny = (y as f32 - VERIFY_PAD as f32 + 0.5) / gh as f32 - 0.5;
        for x in 0..fw {
            let nx = (x as f32 - VERIFY_PAD as f32 + 0.5) / gw as f32 - 0.5;
            let uv = [
                (cx + nx * bw).clamp(0.0, 1.0),
                (cy + ny * bh).clamp(0.0, 1.0),
            ];
            let mapped = patch.map(uv);
            let mapped_clamped = [mapped[0].clamp(0.0, 1.0), mapped[1].clamp(0.0, 1.0)];
            let idx = y * fw + x;
            b_raw[idx] = sample(base, uv);
            let drgb = sample(donor, mapped_clamped);
            d_raw[idx] = std::array::from_fn(|k| (drgb[k] + patch.bias[k]).clamp(0.0, 255.0));
        }
    }
    let b_ref = blur_rgb(&b_raw, fw, fh, 0.55, 0.55);
    let mut best_blur: Option<(f32, Vec<[f32; 3]>)> = None;
    for &(sx, sy) in &BLUR_KERNELS {
        let d_blur = blur_rgb(&d_raw, fw, fh, sx, sy);
        let mut sum = 0.0f32;
        let mut count = 0usize;
        for y in 0..gh {
            let ry = 2.0 * ((y as f32 + 0.5) / gh as f32 - 0.5);
            for x in 0..gw {
                let rx = 2.0 * ((x as f32 + 0.5) / gw as f32 - 0.5);
                if rx.hypot(ry) > 1.0 {
                    continue;
                }
                let idx = (y + VERIFY_PAD) * fw + (x + VERIFY_PAD);
                let a = b_ref[idx];
                let b = d_blur[idx];
                sum += ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0;
                count += 1;
            }
        }
        let avg = sum / count.max(1) as f32;
        if best_blur.as_ref().is_none_or(|(best, _)| avg < *best) {
            best_blur = Some((avg, d_blur));
        }
    }
    let (_, d_best) = best_blur?;
    Some(MatchedCrops {
        gw,
        gh,
        fw,
        b_ref,
        d_best,
    })
}

fn gradient_orientation_cosine(crops: &MatchedCrops) -> (f32, f32, f32) {
    let fh = crops.gh + VERIFY_PAD * 2;
    let b_smooth = blur_rgb(&crops.b_ref, crops.fw, fh, 0.8, 0.8);
    let d_smooth = blur_rgb(&crops.d_best, crops.fw, fh, 0.8, 0.8);
    let mut g_dot = 0.0f32;
    let mut g_b2 = 0.0f32;
    let mut g_d2 = 0.0f32;
    let mut g_cnt = 0usize;
    for y in 1..crops.gh - 1 {
        let ry = 2.0 * ((y as f32 + 0.5) / crops.gh as f32 - 0.5);
        for x in 1..crops.gw - 1 {
            let rx = 2.0 * ((x as f32 + 0.5) / crops.gw as f32 - 0.5);
            if rx.hypot(ry) > 0.95 {
                continue;
            }
            let at = |buf: &[[f32; 3]], ox: isize, oy: isize| {
                let xx = (x + VERIFY_PAD) as isize + ox;
                let yy = (y + VERIFY_PAD) as isize + oy;
                luma(buf[yy as usize * crops.fw + xx as usize])
            };
            let sobel = |buf: &[[f32; 3]]| {
                let gx = (-at(buf, -1, -1) + at(buf, 1, -1) - 2.0 * at(buf, -1, 0)
                    + 2.0 * at(buf, 1, 0)
                    - at(buf, -1, 1)
                    + at(buf, 1, 1))
                    * 0.25;
                let gy = (-at(buf, -1, -1) - 2.0 * at(buf, 0, -1) - at(buf, 1, -1)
                    + at(buf, -1, 1)
                    + 2.0 * at(buf, 0, 1)
                    + at(buf, 1, 1))
                    * 0.25;
                (gx, gy)
            };
            let (bgx, bgy) = sobel(&b_smooth);
            let (dgx, dgy) = sobel(&d_smooth);
            g_dot += bgx * dgx + bgy * dgy;
            g_b2 += bgx * bgx + bgy * bgy;
            g_d2 += dgx * dgx + dgy * dgy;
            g_cnt += 1;
        }
    }
    let g_rms_b = (g_b2 / g_cnt.max(1) as f32).sqrt();
    let g_rms_d = (g_d2 / g_cnt.max(1) as f32).sqrt();
    let grad_cos = if g_rms_b >= 2.5 && g_rms_d >= 2.5 {
        (g_dot / (g_b2 * g_d2).sqrt().max(1e-6)).clamp(-1.0, 1.0)
    } else {
        1.0
    };
    (grad_cos, g_rms_b, g_rms_d)
}

pub(super) fn verify_content(
    base: &RgbaImage,
    donor: &RgbaImage,
    patch: &Patch,
) -> Option<ContentCheck> {
    let crops = sample_matched_crops(base, donor, patch)?;
    let (gw, gh, fw) = (crops.gw, crops.gh, crops.fw);
    let mut diffs = Vec::with_capacity(gw * gh);
    let mut b_lumas = Vec::with_capacity(gw * gh);
    let mut d_lumas = Vec::with_capacity(gw * gh);
    let mut cell_sum = [0.0f32; 9];
    let mut cell_cnt = [0usize; 9];
    let mut seam_sum = 0.0f32;
    let mut seam_cnt = 0usize;

    for y in 0..gh {
        let fy = (y as f32 + 0.5) / gh as f32;
        let ry = 2.0 * (fy - 0.5);
        for x in 0..gw {
            let fx = (x as f32 + 0.5) / gw as f32;
            let rx = 2.0 * (fx - 0.5);
            let rad = rx.hypot(ry);
            let idx = (y + VERIFY_PAD) * fw + (x + VERIFY_PAD);
            let a = crops.b_ref[idx];
            let b = crops.d_best[idx];
            let diff = ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0;
            if (0.72..=1.08).contains(&rad) {
                seam_sum += diff;
                seam_cnt += 1;
            }
            if rad <= 1.0 {
                diffs.push(diff);
                b_lumas.push(luma(a));
                d_lumas.push(luma(b));
                let cx_i = ((fx * 3.0).floor() as usize).min(2);
                let cy_i = ((fy * 3.0).floor() as usize).min(2);
                let ci = cy_i * 3 + cx_i;
                cell_sum[ci] += diff;
                cell_cnt[ci] += 1;
            }
        }
    }
    if diffs.len() < 16 {
        return None;
    }
    let mean_diff = diffs.iter().sum::<f32>() / diffs.len() as f32;
    let mut sorted_diffs = diffs;
    sorted_diffs.sort_unstable_by(f32::total_cmp);
    let p90_diff = sorted_diffs[(sorted_diffs.len() * 9 / 10).min(sorted_diffs.len() - 1)];
    let max_cell_diff = (0..9)
        .filter(|&i| cell_cnt[i] >= 4)
        .map(|i| cell_sum[i] / cell_cnt[i] as f32)
        .fold(0.0f32, f32::max);
    let seam_diff = seam_sum / seam_cnt.max(1) as f32;

    let mut sorted_b = b_lumas.clone();
    sorted_b.sort_unstable_by(f32::total_cmp);
    let p05 = sorted_b[sorted_b.len() / 20];
    let p95 = sorted_b[(sorted_b.len() * 19 / 20).min(sorted_b.len() - 1)];
    let contrast = (p95 - p05).max(32.0);

    let mean_b = b_lumas.iter().sum::<f32>() / b_lumas.len() as f32;
    let mean_d = d_lumas.iter().sum::<f32>() / d_lumas.len() as f32;
    let mut cov = 0.0f32;
    let mut var_b = 0.0f32;
    let mut var_d = 0.0f32;
    for (&bl, &dl) in b_lumas.iter().zip(&d_lumas) {
        let db = bl - mean_b;
        let dd = dl - mean_d;
        cov += db * dd;
        var_b += db * db;
        var_d += dd * dd;
    }
    let std_b = (var_b / b_lumas.len() as f32).sqrt();
    let std_d = (var_d / d_lumas.len() as f32).sqrt();
    let ncc = if std_b >= 5.0 && std_d >= 5.0 {
        (cov / (var_b * var_d).sqrt().max(1e-6)).clamp(-1.0, 1.0)
    } else {
        (1.0 - mean_diff / 32.0).clamp(0.0, 1.0)
    };
    let (grad_cos, g_rms_b, g_rms_d) = gradient_orientation_cosine(&crops);

    if mean_diff > 14.0
        || mean_diff / contrast > 0.14
        || p90_diff > 28.0
        || p90_diff / contrast > 0.28
        || max_cell_diff > 25.0
        || max_cell_diff / contrast > 0.25
        || (std_b >= 5.0 && std_d >= 5.0 && ncc < 0.78)
        || (g_rms_b >= 2.5 && g_rms_d >= 2.5 && grad_cos < 0.55)
        || seam_diff > 15.0
    {
        return None;
    }

    let resid_sim = (1.0 - (mean_diff / 14.0).max(max_cell_diff / 25.0)).clamp(0.0, 1.0);
    let ncc_sim = ((ncc - 0.65) / 0.35).clamp(0.0, 1.0);
    let grad_sim = ((grad_cos - 0.45) / 0.55).clamp(0.0, 1.0);
    let similarity = (0.45 * ncc_sim + 0.35 * resid_sim + 0.20 * grad_sim).clamp(0.0, 1.0);
    Some(ContentCheck {
        similarity,
        seam_diff,
    })
}

pub(super) fn sharpness_grid_size(base: &RgbaImage, area: [f32; 4]) -> (usize, usize) {
    let [_, _, bw, bh] = geometry(area);
    let mut sw = (bw * base.width() as f32).round().max(16.0);
    let mut sh = (bh * base.height() as f32).round().max(16.0);
    let max_dim = sw.max(sh);
    if max_dim > 256.0 {
        let scale = 256.0 / max_dim;
        sw = (sw * scale).round().max(16.0);
        sh = (sh * scale).round().max(16.0);
    }
    (sw as usize, sh as usize)
}

pub(super) fn measure_sharpness(
    frame: &RgbaImage,
    patch: &Patch,
    (sw, sh): (usize, usize),
) -> SharpnessStats {
    let [x0, y0, x1, y1] = patch.area;
    let bw = x1 - x0;
    let bh = y1 - y0;
    let mut lum = vec![0.0f32; sw * sh];
    for y in 0..sh {
        let v = y0 + (y as f32 + 0.5) / sh as f32 * bh;
        for x in 0..sw {
            let u = x0 + (x as f32 + 0.5) / sw as f32 * bw;
            let mapped = patch.map([u, v]);
            let clamped = [mapped[0].clamp(0.0, 1.0), mapped[1].clamp(0.0, 1.0)];
            lum[y * sw + x] = luma(sample_bicubic(frame, clamped));
        }
    }
    let mut w_sum = 0.0f32;
    let mut g2_sum = 0.0f32;
    let mut lap2_sum = 0.0f32;
    let mut axes2 = [0.0f32; 4];
    let mut imm = Vec::with_capacity(sw * sh);
    for y in 1..sh - 1 {
        let ry = 2.0 * ((y as f32 + 0.5) / sh as f32 - 0.5);
        for x in 1..sw - 1 {
            let rx = 2.0 * ((x as f32 + 0.5) / sw as f32 - 0.5);
            let r2 = rx * rx + ry * ry;
            if r2 > 1.0 {
                continue;
            }
            let w = (1.0 - r2).max(0.05);
            let p = |ox: isize, oy: isize| {
                lum[(y as isize + oy) as usize * sw + (x as isize + ox) as usize]
            };
            let tl = p(-1, -1);
            let tc = p(0, -1);
            let tr = p(1, -1);
            let ml = p(-1, 0);
            let mc = p(0, 0);
            let mr = p(1, 0);
            let bl = p(-1, 1);
            let bc = p(0, 1);
            let br = p(1, 1);
            let gx = (-tl + tr - 2.0 * ml + 2.0 * mr - bl + br) * 0.25;
            let gy = (-tl - 2.0 * tc - tr + bl + 2.0 * bc + br) * 0.25;
            let gd1 = (gx + gy) * FRAC_1_SQRT_2;
            let gd2 = (gx - gy) * FRAC_1_SQRT_2;
            let lap = (4.0 * mc - tc - bc - ml - mr) * 0.25;
            let noise_tap = (4.0 * mc - 2.0 * (tc + bc + ml + mr) + (tl + tr + bl + br)).abs();
            imm.push(noise_tap);
            w_sum += w;
            g2_sum += (gx * gx + gy * gy) * w;
            lap2_sum += lap * lap * w;
            axes2[0] += gx * gx * w;
            axes2[1] += gy * gy * w;
            axes2[2] += gd1 * gd1 * w;
            axes2[3] += gd2 * gd2 * w;
        }
    }
    if w_sum <= 0.0 || imm.is_empty() {
        return SharpnessStats {
            raw: 0.0,
            norm: 0.0,
            axes: [0.0; 4],
        };
    }
    imm.sort_unstable_by(f32::total_cmp);
    // Immerkaer's cross-derivative operator is zero on flat areas and straight
    // edges, isolating uncorrelated sensor grain via its lower quartile.
    let sigma_n = imm[imm.len() / 4] / 1.91;
    let n2 = sigma_n * sigma_n;
    let grad_rms = (g2_sum / w_sum - 1.5 * n2).max(0.0).sqrt();
    let lap_rms = (lap2_sum / w_sum - 1.25 * n2).max(0.0).sqrt();
    let axes = axes2.map(|sum| (sum / w_sum - 0.75 * n2).max(0.0).sqrt());
    let raw = grad_rms + 0.35 * lap_rms;
    SharpnessStats {
        raw,
        norm: raw / (raw + 24.0),
        axes,
    }
}
