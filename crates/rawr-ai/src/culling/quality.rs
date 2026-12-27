use super::{downsample_rgb8_for_culling, is_skin_pixel_f32};

/// Focus sharpness and blink quality assessment for a single photo.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhotoQualityScore {
    /// Normalized sharpness score in `0.0..=100.0` (higher = sharper).
    pub focus_score: f32,
    /// `true` when focus energy falls below the blur threshold.
    pub is_blurry: bool,
    /// `true` when an upper-center face/eye region exhibits closed-eye / blink signatures.
    pub possible_blink: bool,
}

/// Evaluates photo sharpness (`focus_score` `0..=100`, `is_blurry`) via normalized
/// patch-wise Laplacian variance + Tenengrad focus energy over high-salience patches,
/// and inspects the upper-center eye region for `possible_blink`.
pub fn evaluate_photo_quality(rgb8: &[u8], width: u32, height: u32) -> PhotoQualityScore {
    let w = width as usize;
    let h = height as usize;
    if w < 3 || h < 3 || rgb8.len() < w.saturating_mul(h).saturating_mul(3) {
        return PhotoQualityScore {
            focus_score: 0.0,
            is_blurry: true,
            possible_blink: false,
        };
    }

    // Work at a bounded resolution (cap long edge at 384px) for consistent focus calibration.
    let (ww, wh, luma, work_rgb) = downsample_rgb8_for_culling(rgb8, w, h, 384);

    // Compute per-pixel Laplacian and Tenengrad (Sobel) magnitude squared.
    let mut lap = vec![0.0f32; ww * wh];
    let mut ten = vec![0.0f32; ww * wh];

    for y in 1..(wh - 1) {
        let ym = (y - 1) * ww;
        let yc = y * ww;
        let yp = (y + 1) * ww;
        for x in 1..(ww - 1) {
            let c = luma[yc + x];
            let l = luma[yc + x - 1];
            let r = luma[yc + x + 1];
            let u = luma[ym + x];
            let d = luma[yp + x];
            lap[yc + x] = 4.0 * c - l - r - u - d;

            let tl = luma[ym + x - 1];
            let tr = luma[ym + x + 1];
            let bl = luma[yp + x - 1];
            let br = luma[yp + x + 1];
            let gx = -tl + tr - 2.0 * l + 2.0 * r - bl + br;
            let gy = -tl - 2.0 * u - tr + bl + 2.0 * d + br;
            ten[yc + x] = (gx * gx + gy * gy) * (1.0 / 16.0);
        }
    }

    // Evaluate Laplacian variance + Tenengrad energy over a patch grid and average top 25%
    // highest-salience patches so shallow depth-of-field sharp subjects score high.
    let grid_x = if ww >= 32 { 8 } else { 4.min(ww / 2).max(1) };
    let grid_y = if wh >= 32 { 8 } else { 4.min(wh / 2).max(1) };
    let mut patch_scores = Vec::with_capacity(grid_x * grid_y);

    for gy_i in 0..grid_y {
        let y0 = ((gy_i * wh) / grid_y).max(1);
        let y1 = (((gy_i + 1) * wh) / grid_y).min(wh - 1);
        if y1 <= y0 {
            continue;
        }
        for gx_i in 0..grid_x {
            let x0 = ((gx_i * ww) / grid_x).max(1);
            let x1 = (((gx_i + 1) * ww) / grid_x).min(ww - 1);
            if x1 <= x0 {
                continue;
            }

            let mut lap_sum = 0.0f32;
            let mut lap_sq_sum = 0.0f32;
            let mut ten_sum = 0.0f32;
            let mut cnt = 0.0f32;

            for y in y0..y1 {
                let row = y * ww;
                for x in x0..x1 {
                    let lv = lap[row + x];
                    lap_sum += lv;
                    lap_sq_sum += lv * lv;
                    ten_sum += ten[row + x];
                    cnt += 1.0;
                }
            }

            if cnt > 0.0 {
                let inv = 1.0 / cnt;
                let mean_l = lap_sum * inv;
                let lap_var = (lap_sq_sum * inv - mean_l * mean_l).max(0.0);
                let ten_mean = ten_sum * inv;
                // Combined RMS sharpness metric for this patch.
                let patch_energy = 0.60 * lap_var.sqrt() + 0.40 * ten_mean.sqrt();
                patch_scores.push(patch_energy);
            }
        }
    }

    let focus_score = if patch_scores.is_empty() {
        0.0
    } else {
        patch_scores.sort_by(|a, b| b.total_cmp(a));
        let top_k = (patch_scores.len() / 4).max(1);
        let top_mean = patch_scores[..top_k].iter().sum::<f32>() / top_k as f32;
        // Smooth saturating calibration into [0, 100]:
        // - flat/blurred scenes (top_mean ~ 0.01..0.06) -> ~5..28
        // - crisp photos & sharp edges (top_mean ~ 0.15..0.80+) -> ~55..99
        (100.0 * (1.0 - (-top_mean * 6.5).exp())).clamp(0.0, 100.0)
    };

    let is_blurry = focus_score < 32.0;
    let possible_blink = check_upper_center_blink(&work_rgb, &luma, ww, wh);

    PhotoQualityScore {
        focus_score,
        is_blurry,
        possible_blink,
    }
}

/// Checks whether an upper-center face/eye region exhibits closed-eye / blink characteristics
/// (strong horizontal lid crease relative to muted vertical iris/sclera contrast).
fn check_upper_center_blink(rgb: &[[f32; 3]], luma: &[f32], w: usize, h: usize) -> bool {
    // Check if there is a portrait skin presence in the upper-center region first so
    // non-portrait landscapes do not falsely trigger blink flags.
    let ux0 = (w as f32 * 0.22) as usize;
    let ux1 = ((w as f32 * 0.78) as usize).max(ux0 + 1).min(w);
    let uy0 = (h as f32 * 0.10) as usize;
    let uy1 = ((h as f32 * 0.62) as usize).max(uy0 + 1).min(h);

    let mut skin_cnt = 0usize;
    let mut total_cnt = 0usize;
    let mut sx_min = ux1;
    let mut sx_max = ux0;
    let mut sy_min = uy1;
    let mut sy_max = uy0;

    for y in uy0..uy1 {
        let row = y * w;
        for x in ux0..ux1 {
            total_cnt += 1;
            if is_skin_pixel_f32(rgb[row + x]) {
                skin_cnt += 1;
                sx_min = sx_min.min(x);
                sx_max = sx_max.max(x);
                sy_min = sy_min.min(y);
                sy_max = sy_max.max(y);
            }
        }
    }

    if total_cnt == 0 || (skin_cnt as f32 / total_cnt as f32) < 0.08 {
        return false;
    }

    let fw = sx_max.saturating_sub(sx_min) + 1;
    let fh = sy_max.saturating_sub(sy_min) + 1;
    if fw < 8 || fh < 8 {
        return false;
    }

    // Eye band sits at roughly 25%..48% down the face bounding box, inset 12% horizontally.
    let ex0 = (sx_min + fw / 8).clamp(1, w.saturating_sub(2));
    let ex1 = (sx_max.saturating_sub(fw / 8)).clamp(ex0 + 1, w.saturating_sub(1));
    let ey0 = (sy_min + (fh * 24) / 100).clamp(1, h.saturating_sub(2));
    let ey1 = (sy_min + (fh * 48) / 100).clamp(ey0 + 1, h.saturating_sub(1));

    let mut gx_sum = 0.0f32;
    let mut gy_sum = 0.0f32;
    let mut bright_sclera = 0usize;
    let mut dark_pupil = 0usize;
    let mut cnt = 0usize;

    for y in ey0..ey1 {
        let row = y * w;
        for x in ex0..ex1 {
            let l = luma[row + x];
            let gx = (luma[row + x + 1] - luma[row + x - 1]).abs();
            let gy = (luma[(y + 1) * w + x] - luma[(y - 1) * w + x]).abs();
            gx_sum += gx;
            gy_sum += gy;
            if l > 0.78 {
                bright_sclera += 1;
            }
            if l < 0.18 {
                dark_pupil += 1;
            }
            cnt += 1;
        }
    }

    if cnt == 0 {
        return false;
    }

    let mean_gx = gx_sum / cnt as f32;
    let mean_gy = gy_sum / cnt as f32;
    let sclera_ratio = bright_sclera as f32 / cnt as f32;
    let pupil_ratio = dark_pupil as f32 / cnt as f32;

    // Closed eyes produce horizontal eyelid crease (gy > gx * 1.45) without open sclera+pupil contrast.
    mean_gy > 0.025 && mean_gy > mean_gx * 1.45 && (sclera_ratio < 0.02 || pupil_ratio < 0.01)
}
