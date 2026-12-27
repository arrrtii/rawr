//! Border color alignment, micro-contrast/grain matching, and frequency-separated ROI compositing.

use crate::masks::box_blur;

/// Aligns the mean RGB offset of generated pixels strictly from the **local boundary ring**
/// immediately outside the mask (`2..16 px`) so global ROI colors (e.g. dark trees or bright
/// peaks elsewhere in the crop) cannot skew smooth sky or backdrop blending.
pub(super) fn match_border_color_subtly(
    orig: &[[f32; 3]],
    filled: &mut [[f32; 3]],
    mask: &[f32],
    w: usize,
    h: usize,
) {
    // Identify pixels inside a 14px dilated band around the mask, then sample only the
    // unmasked outer ring (`mask < 0.05` inside the dilated band).
    let ring_r = (w.min(h) / 24).clamp(6, 16);
    let dilated = box_blur(mask, w, h, ring_r);

    let mut orig_sum = [0.0f64; 3];
    let mut fill_sum = [0.0f64; 3];
    let mut w_sum = 0.0f64;

    for i in 0..mask.len() {
        if mask[i] < 0.05 && dilated[i] > 0.02 {
            let wt = dilated[i] as f64;
            for c in 0..3 {
                orig_sum[c] += orig[i][c] as f64 * wt;
                fill_sum[c] += filled[i][c] as f64 * wt;
            }
            w_sum += wt;
        }
    }
    if w_sum < 8.0 {
        return;
    }

    let inv = 1.0 / w_sum;
    let mut delta = [0.0f32; 3];
    for c in 0..3 {
        delta[c] = ((orig_sum[c] - fill_sum[c]) * inv * 0.85).clamp(-0.10, 0.10) as f32;
    }

    for px in filled.iter_mut() {
        for c in 0..3 {
            px[c] = (px[c] + delta[c]).clamp(0.0, 1.0);
        }
    }
}

/// Restores micro-contrast (subtle unsharp mask) and matches the local high-frequency film grain
/// of the surrounding unmasked ring so VAE-decoded patches match real camera RAW crispness.
pub(super) fn enhance_sharpness_and_grain(
    orig: &[[f32; 3]],
    filled: &mut [[f32; 3]],
    mask: &[f32],
    w: usize,
    h: usize,
    seed: u64,
) {
    let n = w * h;
    if n == 0 {
        return;
    }

    // 1. Measure fine high-frequency luma detail (radius 1) on the surrounding unmasked ring
    //    vs inside the generated mask.
    let ring_r = (w.min(h) / 24).clamp(6, 16);
    let dilated = box_blur(mask, w, h, ring_r);

    let orig_luma: Vec<f32> = orig
        .iter()
        .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
        .collect();
    let fill_luma: Vec<f32> = filled
        .iter()
        .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
        .collect();
    let orig_blur1 = box_blur(&orig_luma, w, h, 1);
    let fill_blur1 = box_blur(&fill_luma, w, h, 1);

    let mut orig_hf_sq = 0.0f64;
    let mut orig_cnt = 0usize;
    let mut fill_hf_sq = 0.0f64;
    let mut fill_cnt = 0usize;
    for i in 0..n {
        if mask[i] < 0.05 && dilated[i] > 0.02 {
            let d = (orig_luma[i] - orig_blur1[i]) as f64;
            orig_hf_sq += d * d;
            orig_cnt += 1;
        } else if mask[i] >= 0.5 {
            let d = (fill_luma[i] - fill_blur1[i]) as f64;
            fill_hf_sq += d * d;
            fill_cnt += 1;
        }
    }

    let orig_hf_std = if orig_cnt >= 32 {
        (orig_hf_sq / orig_cnt as f64).sqrt() as f32
    } else {
        0.015
    };
    let fill_hf_std = if fill_cnt >= 32 {
        (fill_hf_sq / fill_cnt as f64).sqrt() as f32
    } else {
        orig_hf_std
    };

    // Adaptive unsharp strength: boost micro-contrast more when the patch is softer than
    // its surrounding photo texture, clamped to prevent haloing.
    let ratio = (orig_hf_std / fill_hf_std.max(0.004)).clamp(1.0, 2.2);
    let usm_amount = (0.35 + (ratio - 1.0) * 0.45).clamp(0.35, 0.85);

    // Subtle matched luma sensor grain only if surrounding photo has real high-freq texture
    // above what the VAE produced.
    let grain_sigma = ((orig_hf_std - fill_hf_std) * 0.40).clamp(0.0, 0.014);

    let blurred_rgb = box_blur_rgb(filled, w, h, 1);
    let mut rng_state = seed ^ 0xA24B_AED4_963E_E407;
    let mut next_grain = || -> f32 {
        rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // Triangular approximate Gaussian in [-1, 1]
        let a = ((z & 0xFFFF) as f32) / 65535.0;
        let b = (((z >> 16) & 0xFFFF) as f32) / 65535.0;
        (a + b - 1.0) * 1.22
    };

    for i in 0..n {
        let g = if grain_sigma > 1e-4 {
            next_grain() * grain_sigma
        } else {
            0.0
        };
        for c in 0..3 {
            let hp = filled[i][c] - blurred_rgb[i][c];
            filled[i][c] = (filled[i][c] + hp * usm_amount + g).clamp(0.0, 1.0);
        }
    }
}

fn box_blur_rgb(src: &[[f32; 3]], w: usize, h: usize, radius: usize) -> Vec<[f32; 3]> {
    let n = w * h;
    let mut r = vec![0.0f32; n];
    let mut g = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    for (i, px) in src.iter().enumerate() {
        r[i] = px[0];
        g[i] = px[1];
        b[i] = px[2];
    }
    let br = box_blur(&r, w, h, radius);
    let bg = box_blur(&g, w, h, radius);
    let bb = box_blur(&b, w, h, radius);
    (0..n).map(|i| [br[i], bg[i], bb[i]]).collect()
}

/// Two-band frequency-separated blending (Burt-Adelson style):
/// - **Low frequencies** (lighting, sky gradients, exposure) blend smoothly over a wide feather
///   so there is no visible oval halo on smooth skies.
/// - **High frequencies** (sharp object edges, foliage, fine detail) transition over a tight 2px
///   rim so borders stay crisp with zero ghosted/blurred edge overlap.
#[allow(clippy::too_many_arguments)]
pub(super) fn composite_roi_feathered(
    orig_rgba16: &[u16],
    full_w: usize,
    roi_x0: usize,
    roi_y0: usize,
    roi_w: usize,
    roi_h: usize,
    filled_roi: &[[f32; 3]],
    roi_mask: &[f32],
) -> Vec<u16> {
    let mut out = orig_rgba16.to_vec();
    let inv_u16 = 1.0 / 65535.0;

    // Extract original ROI RGB for frequency decomposition.
    let mut orig_roi = vec![[0.0f32; 3]; roi_w * roi_h];
    for ry in 0..roi_h {
        let sy = roi_y0 + ry;
        let full_row = sy * full_w;
        let roi_row = ry * roi_w;
        for rx in 0..roi_w {
            let sx = roi_x0 + rx;
            let base = (full_row + sx) * 4;
            orig_roi[roi_row + rx] = [
                orig_rgba16[base] as f32 * inv_u16,
                orig_rgba16[base + 1] as f32 * inv_u16,
                orig_rgba16[base + 2] as f32 * inv_u16,
            ];
        }
    }

    let low_r = (roi_w.min(roi_h) / 36).clamp(4, 8);
    let orig_low = box_blur_rgb(&orig_roi, roi_w, roi_h, low_r);
    let fill_low = box_blur_rgb(filled_roi, roi_w, roi_h, low_r);

    // Wide smooth mask for low-frequency color/lighting continuity.
    let wide_p1 = box_blur(roi_mask, roi_w, roi_h, low_r);
    let wide_mask = box_blur(&wide_p1, roi_w, roi_h, low_r);
    // Tight 2px mask for crisp high-frequency texture/edge transition (eliminates edge blur).
    let tight_mask = box_blur(roi_mask, roi_w, roi_h, 2);

    for ry in 0..roi_h {
        let sy = roi_y0 + ry;
        let full_row = sy * full_w;
        let roi_row = ry * roi_w;
        for rx in 0..roi_w {
            let r_idx = roi_row + rx;
            let raw_low = if roi_mask[r_idx] >= 0.99 && wide_mask[r_idx] >= 0.95 {
                1.0
            } else {
                wide_mask[r_idx].clamp(0.0, 1.0)
            };
            let a_low = raw_low * raw_low * (3.0 - 2.0 * raw_low);
            let a_hi = if roi_mask[r_idx] >= 0.95 {
                1.0
            } else {
                tight_mask[r_idx].clamp(0.0, 1.0)
            };
            if a_low <= 1e-4 && a_hi <= 1e-4 {
                continue;
            }
            let sx = roi_x0 + rx;
            let dst_base = (full_row + sx) * 4;
            for c in 0..3 {
                let low = orig_low[r_idx][c] * (1.0 - a_low) + fill_low[r_idx][c] * a_low;
                let orig_hi = orig_roi[r_idx][c] - orig_low[r_idx][c];
                let fill_hi = filled_roi[r_idx][c] - fill_low[r_idx][c];
                let hi = orig_hi * (1.0 - a_hi) + fill_hi * a_hi;
                out[dst_base + c] = ((low + hi).clamp(0.0, 1.0) * 65535.0).round() as u16;
            }
        }
    }

    out
}
