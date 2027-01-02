//! Fast offline border-contrast & sharpness saliency focal estimation and cue fusion.

use super::{SmartFocalAnalysis, clamp_uv};

/// Maximum working long edge used by the fast saliency/focal analyzer.
const SALIENCY_MAX_EDGE: u32 = 128;

/// Pure-Rust fast border-contrast + sharpness saliency focal analyzer for 16-bit sRGB RGBA.
pub fn analyze_focal_from_rgba16_srgb(
    rgba16: &[u16],
    width: u32,
    height: u32,
) -> SmartFocalAnalysis {
    let expected = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    if width < 2 || height < 2 || rgba16.len() < expected {
        return SmartFocalAnalysis::default();
    }
    let (gw, gh) = working_grid_dims(width, height, SALIENCY_MAX_EDGE);
    let rgb = downsample_to_f32_rgb(width as usize, height as usize, gw, gh, |sx, sy| {
        let idx = (sy * width as usize + sx) * 4;
        [
            f32::from(rgba16[idx]) / 65535.0,
            f32::from(rgba16[idx + 1]) / 65535.0,
            f32::from(rgba16[idx + 2]) / 65535.0,
        ]
    });
    analyze_saliency_grid(&rgb, gw, gh)
}

/// Pure-Rust fast border-contrast + sharpness saliency focal analyzer for 8-bit sRGB RGBA.
pub fn analyze_focal_from_rgba8(rgba8: &[u8], width: u32, height: u32) -> SmartFocalAnalysis {
    let expected = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    if width < 2 || height < 2 || rgba8.len() < expected {
        return SmartFocalAnalysis::default();
    }
    let (gw, gh) = working_grid_dims(width, height, SALIENCY_MAX_EDGE);
    let rgb = downsample_to_f32_rgb(width as usize, height as usize, gw, gh, |sx, sy| {
        let idx = (sy * width as usize + sx) * 4;
        [
            f32::from(rgba8[idx]) / 255.0,
            f32::from(rgba8[idx + 1]) / 255.0,
            f32::from(rgba8[idx + 2]) / 255.0,
        ]
    });
    analyze_saliency_grid(&rgb, gw, gh)
}

/// Fuses visual saliency with optional semantic subject alpha mask and portrait face boxes.
pub fn combine_focal_cues(
    saliency: SmartFocalAnalysis,
    subject_mask: Option<(&[u8], u32, u32)>,
    face_boxes_uv: &[[f32; 4]],
) -> SmartFocalAnalysis {
    // 1. Portrait faces take highest priority: keep all detected faces safely framed with headroom.
    let valid_faces: Vec<[f32; 4]> = face_boxes_uv
        .iter()
        .copied()
        .filter_map(sanitize_box_uv)
        .collect();
    if !valid_faces.is_empty() {
        let mut w_sum = 0.0f64;
        let mut cx_sum = 0.0f64;
        let mut cy_sum = 0.0f64;
        let mut u0 = 1.0f32;
        let mut v0 = 1.0f32;
        let mut u1 = 0.0f32;
        let mut v1 = 0.0f32;
        for b in &valid_faces {
            let bw = f64::from(b[2] - b[0]);
            let bh = f64::from(b[3] - b[1]);
            let area = (bw * bh).max(1e-5);
            let fcx = 0.5 * f64::from(b[0] + b[2]);
            let fcy = 0.5 * f64::from(b[1] + b[3]);
            // Favor larger faces mildly while keeping group portraits balanced.
            let dist2 = (fcx - 0.5).powi(2) + (fcy - 0.45).powi(2);
            let weight = area.sqrt() * (1.0 / (1.0 + 0.6 * dist2));
            w_sum += weight;
            cx_sum += fcx * weight;
            cy_sum += fcy * weight;
            u0 = u0.min(b[0]);
            v0 = v0.min(b[1]);
            u1 = u1.max(b[2]);
            v1 = v1.max(b[3]);
        }
        let focal_uv = if w_sum > 0.0 {
            clamp_uv([(cx_sum / w_sum) as f32, (cy_sum / w_sum) as f32])
        } else {
            [0.5 * (u0 + u1), 0.5 * (v0 + v1)]
        };
        return SmartFocalAnalysis {
            focal_uv,
            subject_box_uv: Some([u0, v0, u1, v1]),
            has_face: true,
            confidence: 0.95,
        };
    }

    // 2. Semantic Subject alpha mask (when covering a well-formed foreground region 1.2%..85%).
    if let Some((alpha, mw, mh)) = subject_mask
        && let Some(mask_focal) = analyze_subject_alpha_mask(alpha, mw, mh)
    {
        if saliency.confidence > 0.25 {
            // Blend subject mask centroid with sharpness/contrast peak for crisp focal anchoring.
            let m_w = 0.72f32;
            let s_w = 1.0 - m_w;
            return SmartFocalAnalysis {
                focal_uv: clamp_uv([
                    mask_focal.focal_uv[0] * m_w + saliency.focal_uv[0] * s_w,
                    mask_focal.focal_uv[1] * m_w + saliency.focal_uv[1] * s_w,
                ]),
                subject_box_uv: mask_focal.subject_box_uv,
                has_face: false,
                confidence: mask_focal.confidence.max(saliency.confidence),
            };
        }
        return mask_focal;
    }

    // 3. Pure saliency fallback.
    saliency
}

fn sanitize_box_uv(b: [f32; 4]) -> Option<[f32; 4]> {
    if !b.iter().all(|v| v.is_finite()) {
        return None;
    }
    let u0 = b[0].min(b[2]).clamp(0.0, 1.0);
    let u1 = b[0].max(b[2]).clamp(0.0, 1.0);
    let v0 = b[1].min(b[3]).clamp(0.0, 1.0);
    let v1 = b[1].max(b[3]).clamp(0.0, 1.0);
    if u1 - u0 < 0.01 || v1 - v0 < 0.01 {
        return None;
    }
    Some([u0, v0, u1, v1])
}

fn working_grid_dims(width: u32, height: u32, max_edge: u32) -> (usize, usize) {
    let long = width.max(height);
    if long <= max_edge {
        return (width.max(2) as usize, height.max(2) as usize);
    }
    let scale = f64::from(max_edge) / f64::from(long);
    let gw = ((f64::from(width) * scale).round() as usize).max(2);
    let gh = ((f64::from(height) * scale).round() as usize).max(2);
    (gw, gh)
}

fn downsample_to_f32_rgb(
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    sample: impl Fn(usize, usize) -> [f32; 3],
) -> Vec<[f32; 3]> {
    let mut out = vec![[0.0f32; 3]; dst_w * dst_h];
    for y in 0..dst_h {
        let sy0 = (y * src_h) / dst_h;
        let sy1 = (((y + 1) * src_h) / dst_h).max(sy0 + 1).min(src_h);
        let step_y = ((sy1 - sy0) / 2).max(1);
        for x in 0..dst_w {
            let sx0 = (x * src_w) / dst_w;
            let sx1 = (((x + 1) * src_w) / dst_w).max(sx0 + 1).min(src_w);
            let step_x = ((sx1 - sx0) / 2).max(1);
            let mut acc = [0.0f32; 3];
            let mut cnt = 0.0f32;
            let mut sy = sy0;
            while sy < sy1 {
                let mut sx = sx0;
                while sx < sx1 {
                    let c = sample(sx, sy);
                    acc[0] += c[0];
                    acc[1] += c[1];
                    acc[2] += c[2];
                    cnt += 1.0;
                    sx += step_x;
                }
                sy += step_y;
            }
            let inv = if cnt > 0.0 { 1.0 / cnt } else { 0.0 };
            out[y * dst_w + x] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
        }
    }
    out
}

fn analyze_saliency_grid(rgb: &[[f32; 3]], w: usize, h: usize) -> SmartFocalAnalysis {
    let n = w * h;
    if n < 4 || rgb.len() < n {
        return SmartFocalAnalysis::default();
    }

    let luma: Vec<f32> = rgb
        .iter()
        .map(|c| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])
        .collect();

    let avg_slice = |iter: &mut dyn Iterator<Item = [f32; 3]>| -> [f32; 3] {
        let mut s = [0.0f32; 3];
        let mut k = 0.0f32;
        for c in iter {
            s[0] += c[0];
            s[1] += c[1];
            s[2] += c[2];
            k += 1.0;
        }
        if k > 0.0 {
            [s[0] / k, s[1] / k, s[2] / k]
        } else {
            [0.0; 3]
        }
    };
    let bgs = [
        avg_slice(&mut (0..w).map(|x| rgb[x])),
        avg_slice(&mut (0..w).map(|x| rgb[(h - 1) * w + x])),
        avg_slice(&mut (0..h).map(|y| rgb[y * w])),
        avg_slice(&mut (0..h).map(|y| rgb[y * w + (w - 1)])),
    ];

    let mut color_contrast = vec![0.0f32; n];
    let mut edge_energy = vec![0.0f32; n];
    let mut max_contrast = 0.0f32;
    let mut max_edge = 0.0f32;

    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let idx = y * w + x;
            let c = rgb[idx];
            let mut min_d = f32::MAX;
            for bg in &bgs {
                let dr = c[0] - bg[0];
                let dg = c[1] - bg[1];
                let db = c[2] - bg[2];
                let d = (0.30 * dr * dr + 0.59 * dg * dg + 0.11 * db * db).sqrt();
                if d < min_d {
                    min_d = d;
                }
            }
            color_contrast[idx] = min_d;
            max_contrast = max_contrast.max(min_d);

            let gx = (luma[y * w + xp] - luma[y * w + xm]).abs();
            let gy = (luma[yp * w + x] - luma[ym * w + x]).abs();
            let e = gx + gy;
            edge_energy[idx] = e;
            max_edge = max_edge.max(e);
        }
    }

    if max_contrast < 0.035 && max_edge < 0.035 {
        return SmartFocalAnalysis::default();
    }

    let mut smooth_edge = vec![0.0f32; n];
    let mut max_smooth_edge = 0.0f32;
    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let mut sum = 0.0f32;
            let mut cnt = 0.0f32;
            for ny in ym..=yp {
                let row = ny * w;
                for nx in xm..=xp {
                    sum += edge_energy[row + nx];
                    cnt += 1.0;
                }
            }
            let val = sum / cnt;
            smooth_edge[y * w + x] = val;
            max_smooth_edge = max_smooth_edge.max(val);
        }
    }

    let inv_c = if max_contrast > 1e-4 {
        1.0 / max_contrast
    } else {
        0.0
    };
    let inv_e = if max_smooth_edge > 1e-4 {
        1.0 / max_smooth_edge
    } else {
        0.0
    };

    let mut sal = vec![0.0f32; n];
    let mut max_sal = 0.0f32;
    let mut sum_sal = 0.0f64;
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let idx = y * w + x;
            let dist2 = (u - 0.5).powi(2) + (v - 0.5).powi(2);
            let prior = 0.72 + 0.28 * (-dist2 / 0.35).exp();
            let s = (0.58 * color_contrast[idx] * inv_c + 0.42 * smooth_edge[idx] * inv_e) * prior;
            sal[idx] = s;
            max_sal = max_sal.max(s);
            sum_sal += f64::from(s);
        }
    }

    if max_sal < 1e-4 {
        return SmartFocalAnalysis::default();
    }

    let mean_sal = (sum_sal / n as f64) as f32;
    let threshold = (0.48 * max_sal).max(mean_sal * 1.15);
    let mut col_weights = vec![0.0f64; w];
    let mut row_weights = vec![0.0f64; h];
    let mut total_w = 0.0f64;
    let mut sum_u = 0.0f64;
    let mut sum_v = 0.0f64;
    let mut active_pixels = 0usize;

    for (y, row_w) in row_weights.iter_mut().enumerate() {
        let v = (y as f64 + 0.5) / h as f64;
        let row = y * w;
        for (x, col_w) in col_weights.iter_mut().enumerate() {
            let s = sal[row + x];
            if s >= threshold {
                let u = (x as f64 + 0.5) / w as f64;
                let wt = f64::from((s - threshold * 0.5).max(0.0)).powi(2);
                total_w += wt;
                sum_u += u * wt;
                sum_v += v * wt;
                *col_w += wt;
                *row_w += wt;
                active_pixels += 1;
            }
        }
    }

    if total_w <= 1e-9 || active_pixels == 0 {
        return SmartFocalAnalysis::default();
    }

    let focal_u = (sum_u / total_w).clamp(0.0, 1.0) as f32;
    let focal_v = (sum_v / total_w).clamp(0.0, 1.0) as f32;
    let u0 = weighted_quantile(&col_weights, total_w, 0.08);
    let u1 = weighted_quantile(&col_weights, total_w, 0.92);
    let v0 = weighted_quantile(&row_weights, total_w, 0.08);
    let v1 = weighted_quantile(&row_weights, total_w, 0.92);

    let area_frac = active_pixels as f32 / n as f32;
    let contrast_signal = ((max_sal - mean_sal) / max_sal.max(1e-4)).clamp(0.0, 1.0);
    let raw_strength = max_contrast.max(max_edge).clamp(0.0, 1.0);
    let confidence = (contrast_signal * (0.4 + 0.6 * raw_strength)).clamp(0.0, 0.9);
    let subject_box_uv = if (0.004..=0.88).contains(&area_frac) && u1 > u0 + 0.01 && v1 > v0 + 0.01
    {
        Some([u0, v0, u1, v1])
    } else {
        None
    };

    SmartFocalAnalysis {
        focal_uv: [focal_u, focal_v],
        subject_box_uv,
        has_face: false,
        confidence,
    }
}

fn analyze_subject_alpha_mask(alpha: &[u8], w: u32, h: u32) -> Option<SmartFocalAnalysis> {
    let ww = w as usize;
    let hh = h as usize;
    let n = ww.checked_mul(hh)?;
    if ww < 2 || hh < 2 || alpha.len() < n {
        return None;
    }

    let mut col_weights = vec![0.0f64; ww];
    let mut row_weights = vec![0.0f64; hh];
    let mut total_w = 0.0f64;
    let mut sum_u = 0.0f64;
    let mut sum_v = 0.0f64;
    let mut covered = 0usize;

    for (y, row_w) in row_weights.iter_mut().enumerate() {
        let v = (y as f64 + 0.5) / hh as f64;
        let row = y * ww;
        for (x, col_w) in col_weights.iter_mut().enumerate() {
            let a = alpha[row + x];
            if a >= 96 {
                let wt = f64::from(a) / 255.0;
                let u = (x as f64 + 0.5) / ww as f64;
                total_w += wt;
                sum_u += u * wt;
                sum_v += v * wt;
                *col_w += wt;
                *row_w += wt;
                covered += 1;
            }
        }
    }

    let coverage = covered as f32 / n as f32;
    if !(0.012..=0.85).contains(&coverage) || total_w <= 1e-6 {
        return None;
    }

    let focal_u = (sum_u / total_w).clamp(0.0, 1.0) as f32;
    let focal_v = (sum_v / total_w).clamp(0.0, 1.0) as f32;
    let u0 = weighted_quantile(&col_weights, total_w, 0.06);
    let u1 = weighted_quantile(&col_weights, total_w, 0.94);
    let v0 = weighted_quantile(&row_weights, total_w, 0.06);
    let v1 = weighted_quantile(&row_weights, total_w, 0.94);

    Some(SmartFocalAnalysis {
        focal_uv: [focal_u, focal_v],
        subject_box_uv: (u1 > u0 + 0.01 && v1 > v0 + 0.01).then_some([u0, v0, u1, v1]),
        has_face: false,
        confidence: 0.85,
    })
}

fn weighted_quantile(weights: &[f64], total: f64, q: f64) -> f32 {
    if weights.is_empty() || total <= 0.0 {
        return 0.5;
    }
    let target = (total * q.clamp(0.0, 1.0)).max(0.0);
    let mut acc = 0.0f64;
    for (idx, &w) in weights.iter().enumerate() {
        acc += w;
        if acc >= target {
            return ((idx as f64 + 0.5) / weights.len() as f64).clamp(0.0, 1.0) as f32;
        }
    }
    1.0
}
