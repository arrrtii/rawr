//! Eye & iris localization, eye-region sharpness measurement, blink estimation,
//! face thumbnail cropping, and 16-D appearance descriptor extraction.

use super::types::EyeDetection;
use image::RgbaImage;
use rawr_ai::burst::{Expression, detail_sharpness, expression};

const FACE_GRID: usize = 64;

#[inline]
fn luma(px: [u8; 4]) -> f32 {
    0.2126 * f32::from(px[0]) + 0.7152 * f32::from(px[1]) + 0.0722 * f32::from(px[2])
}

fn sample_rgb_bilinear(frame: &RgbaImage, u: f32, v: f32) -> [f32; 3] {
    let w = frame.width();
    let h = frame.height();
    if w == 0 || h == 0 {
        return [0.0; 3];
    }
    let x = (u * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let y = (v * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = x.floor() as u32;
    let y0 = y.floor() as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let wx = x - x0 as f32;
    let wy = y - y0 as f32;
    let p00 = frame.get_pixel(x0, y0).0;
    let p10 = frame.get_pixel(x1, y0).0;
    let p01 = frame.get_pixel(x0, y1).0;
    let p11 = frame.get_pixel(x1, y1).0;
    std::array::from_fn(|k| {
        let top = f32::from(p00[k]) * (1.0 - wx) + f32::from(p10[k]) * wx;
        let bot = f32::from(p01[k]) * (1.0 - wx) + f32::from(p11[k]) * wx;
        top * (1.0 - wy) + bot * wy
    })
}

fn valid_box([u0, v0, u1, v1]: [f32; 4]) -> bool {
    u0.is_finite()
        && v0.is_finite()
        && u1.is_finite()
        && v1.is_finite()
        && u0 >= 0.0
        && v0 >= 0.0
        && u1 <= 1.0
        && v1 <= 1.0
        && u1 - u0 > 0.002
        && v1 - v0 > 0.002
}

/// Localizes left and right eyes inside `box_uv` (`[u0, v0, u1, v1]`) and evaluates
/// eye sharpness and blink likelihood.
pub(super) fn detect_eyes_in_face(
    frame: &RgbaImage,
    box_uv: [f32; 4],
) -> (EyeDetection, Expression) {
    let expr = expression(frame, box_uv).unwrap_or_default();
    let fallback = canonical_eyes(frame, box_uv, expr);
    if !valid_box(box_uv) || frame.width().min(frame.height()) < 16 {
        return (fallback, expr);
    }

    let [u0, v0, u1, v1] = box_uv;
    let bw = u1 - u0;
    let bh = v1 - v0;
    let mut grid = [[0.0f32; FACE_GRID]; FACE_GRID];
    for (gy, row) in grid.iter_mut().enumerate() {
        let v = v0 + (gy as f32 + 0.5) / FACE_GRID as f32 * bh;
        for (gx, cell) in row.iter_mut().enumerate() {
            let u = u0 + (gx as f32 + 0.5) / FACE_GRID as f32 * bw;
            let rgb = sample_rgb_bilinear(frame, u, v);
            *cell = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
        }
    }

    // Search left and right eye zones inside the upper-mid face (excluding brows & nostrils).
    let (lx, ly, l_conf) = find_eye_peak(&grid, 8..30, 14..35, 19.0, 24.0);
    let (rx, ry, r_conf) = find_eye_peak(&grid, 34..56, 14..35, 45.0, 24.0);

    let min_conf = 0.22;
    let pair_dx = rx - lx;
    let pair_dy = (ry - ly).abs();
    let geom_ok = (14.0..=42.0).contains(&pair_dx) && pair_dy <= 14.0;

    let (left_g, right_g, left_conf, right_conf, estimated_fallback) =
        if l_conf >= min_conf && r_conf >= min_conf && geom_ok {
            ([lx, ly], [rx, ry], l_conf, r_conf, false)
        } else if l_conf >= min_conf * 1.3 && l_conf > r_conf {
            // Single visible eye (three-quarter or profile): mirror across face centerline.
            let mx = (FACE_GRID as f32 - 1.0 - lx).clamp(36.0, 54.0);
            ([lx, ly], [mx, ly], l_conf, 0.0, false)
        } else if r_conf >= min_conf * 1.3 {
            let mx = (FACE_GRID as f32 - 1.0 - rx).clamp(10.0, 28.0);
            ([mx, ry], [rx, ry], 0.0, r_conf, false)
        } else {
            return (fallback, expr);
        };

    let to_uv = |[gx, gy]: [f32; 2]| {
        [
            (u0 + (gx + 0.5) / FACE_GRID as f32 * bw).clamp(0.0, 1.0),
            (v0 + (gy + 0.5) / FACE_GRID as f32 * bh).clamp(0.0, 1.0),
        ]
    };
    let left_uv = to_uv(left_g);
    let right_uv = to_uv(right_g);
    let center_uv = [
        0.5 * (left_uv[0] + right_uv[0]),
        0.5 * (left_uv[1] + right_uv[1]),
    ];

    let aspect = frame.width() as f32 / frame.height().max(1) as f32;
    let dx_norm = (right_uv[0] - left_uv[0]) * aspect;
    let dy_norm = right_uv[1] - left_uv[1];
    let inter_ocular_norm = dx_norm.hypot(dy_norm).max(0.01);

    let mut det = EyeDetection {
        left_uv,
        right_uv,
        center_uv,
        inter_ocular_norm,
        left_conf,
        right_conf,
        eye_sharpness: expr.sharpness,
        blink_likely: false,
        estimated_fallback,
    };
    det.eye_sharpness = measure_eye_sharpness(frame, &det, box_uv);
    det.blink_likely = estimate_blink(&grid, left_g, right_g, expr);
    (det, expr)
}

fn canonical_eyes(frame: &RgbaImage, box_uv: [f32; 4], expr: Expression) -> EyeDetection {
    let [u0, v0, u1, v1] = box_uv;
    let bw = (u1 - u0).max(0.01);
    let bh = (v1 - v0).max(0.01);
    let left_uv = [u0 + 0.30 * bw, v0 + 0.38 * bh];
    let right_uv = [u0 + 0.70 * bw, v0 + 0.38 * bh];
    let center_uv = [u0 + 0.50 * bw, v0 + 0.38 * bh];
    let aspect = frame.width() as f32 / frame.height().max(1) as f32;
    let inter_ocular_norm = ((right_uv[0] - left_uv[0]) * aspect).max(0.01);
    let mut det = EyeDetection {
        left_uv,
        right_uv,
        center_uv,
        inter_ocular_norm,
        left_conf: 0.0,
        right_conf: 0.0,
        eye_sharpness: expr.sharpness,
        blink_likely: expr.eyes < 0.24,
        estimated_fallback: true,
    };
    if valid_box(box_uv) && frame.width().min(frame.height()) >= 16 {
        det.eye_sharpness = measure_eye_sharpness(frame, &det, box_uv);
    }
    det
}

fn find_eye_peak(
    grid: &[[f32; FACE_GRID]; FACE_GRID],
    x_range: std::ops::Range<usize>,
    y_range: std::ops::Range<usize>,
    prior_x: f32,
    prior_y: f32,
) -> (f32, f32, f32) {
    let mut score_map = [[0.0f32; FACE_GRID]; FACE_GRID];
    let mut best_x = prior_x as usize;
    let mut best_y = prior_y as usize;
    let mut best_val = 0.0f32;

    for y in y_range.clone() {
        if !(4..FACE_GRID - 4).contains(&y) {
            continue;
        }
        for x in x_range.clone() {
            if !(5..FACE_GRID - 5).contains(&x) {
                continue;
            }
            // Center iris/pupil mean (3x3) vs surrounding orbital skin/sclera ring.
            let mut center_sum = 0.0f32;
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    center_sum += grid[(y as isize + dy) as usize][(x as isize + dx) as usize];
                }
            }
            let center_mean = center_sum / 9.0;

            let left_flank = 0.5 * (grid[y][x - 4] + grid[y][x - 3]);
            let right_flank = 0.5 * (grid[y][x + 3] + grid[y][x + 4]);
            let upper_flank = 0.5 * (grid[y - 3][x] + grid[y - 4][x]);
            let lower_flank = 0.5 * (grid[y + 3][x] + grid[y + 4][x]);

            let dark_vs_flanks = (0.5 * (left_flank + right_flank) - center_mean).max(0.0);
            let dark_vs_vert = (0.5 * (upper_flank + lower_flank) - center_mean).max(0.0);
            let gx = (grid[y][x + 2] - grid[y][x - 2]).abs();
            let gy = (grid[y + 2][x] - grid[y - 2][x]).abs();
            let local_edge = 0.5 * (gx + gy);

            // Soft Gaussian spatial prior favoring expected eye sockets over eyebrows/nostrils.
            let dxp = (x as f32 - prior_x) / 9.5;
            let dyp = (y as f32 - prior_y) / 7.0;
            let prior = (-0.5 * (dxp * dxp + dyp * dyp)).exp();

            let raw = (0.48 * dark_vs_flanks + 0.34 * dark_vs_vert + 0.18 * local_edge) * prior;
            score_map[y][x] = raw;
            if raw > best_val {
                best_val = raw;
                best_x = x;
                best_y = y;
            }
        }
    }

    // Subpixel parabolic refinement around peak.
    let mut sub_x = best_x as f32;
    let mut sub_y = best_y as f32;
    if best_val > 0.0 && best_x > x_range.start && best_x + 1 < x_range.end {
        let l = score_map[best_y][best_x - 1];
        let c = score_map[best_y][best_x];
        let r = score_map[best_y][best_x + 1];
        let denom = 2.0 * (l - 2.0 * c + r);
        if denom.abs() > 1e-4 {
            sub_x += ((l - r) / denom).clamp(-0.5, 0.5);
        }
    }
    if best_val > 0.0 && best_y > y_range.start && best_y + 1 < y_range.end {
        let u = score_map[best_y - 1][best_x];
        let c = score_map[best_y][best_x];
        let d = score_map[best_y + 1][best_x];
        let denom = 2.0 * (u - 2.0 * c + d);
        if denom.abs() > 1e-4 {
            sub_y += ((u - d) / denom).clamp(-0.5, 0.5);
        }
    }

    let conf = (best_val / 28.0).clamp(0.0, 1.0);
    (sub_x, sub_y, conf)
}

fn estimate_blink(
    grid: &[[f32; FACE_GRID]; FACE_GRID],
    left: [f32; 2],
    right: [f32; 2],
    expr: Expression,
) -> bool {
    let eye_aperture = |[cx, cy]: [f32; 2]| -> f32 {
        let x0 = (cx.round() as isize - 4).clamp(1, FACE_GRID as isize - 2) as usize;
        let x1 = (cx.round() as isize + 4).clamp(x0 as isize + 1, FACE_GRID as isize - 1) as usize;
        let y0 = (cy.round() as isize - 4).clamp(1, FACE_GRID as isize - 2) as usize;
        let y1 = (cy.round() as isize + 4).clamp(y0 as isize + 1, FACE_GRID as isize - 1) as usize;

        let mut rows = Vec::with_capacity(y1 - y0 + 1);
        for row in &grid[y0..=y1] {
            let sum: f32 = row[x0..=x1].iter().sum();
            rows.push(sum / (x1 - x0 + 1) as f32);
        }
        let bright = rows.iter().copied().fold(0.0f32, f32::max);
        let dark = rows.iter().copied().fold(255.0f32, f32::min);
        let contrast = bright - dark;
        if contrast < 10.0 {
            return 0.0;
        }
        let mut longest = 0usize;
        let mut run = 0usize;
        for v in rows {
            if v < dark + 0.48 * contrast {
                run += 1;
                longest = longest.max(run);
            } else {
                run = 0;
            }
        }
        ((longest as f32 - 1.0) / 3.5).clamp(0.0, 1.0) * (contrast / 26.0).min(1.0)
    };

    let local_open = eye_aperture(left).min(eye_aperture(right));
    let combined = 0.55 * expr.eyes + 0.45 * local_open;
    combined < 0.24
}

/// Measures noise-compensated sharpness focused specifically on the localized eye regions.
pub(super) fn measure_eye_sharpness(
    frame: &RgbaImage,
    eyes: &EyeDetection,
    box_uv: [f32; 4],
) -> f32 {
    let bw = (box_uv[2] - box_uv[0]).max(0.02);
    let bh = (box_uv[3] - box_uv[1]).max(0.02);
    let half_w = (bw * 0.20).clamp(0.012, 0.14);
    let half_h = (bh * 0.14).clamp(0.010, 0.10);

    let eye_box = |[cx, cy]: [f32; 2]| {
        [
            (cx - half_w).clamp(0.0, 0.98),
            (cy - half_h).clamp(0.0, 0.98),
            (cx + half_w).clamp(0.02, 1.0),
            (cy + half_h).clamp(0.02, 1.0),
        ]
    };

    let ls = detail_sharpness(frame, eye_box(eyes.left_uv));
    let rs = detail_sharpness(frame, eye_box(eyes.right_uv));
    match (ls, rs) {
        (Some(a), Some(b)) => a.max(b) * 0.6 + a.min(b) * 0.4,
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => detail_sharpness(frame, box_uv).unwrap_or(0.0),
    }
}

/// Measures noise-compensated native sharpness inside the central detail region of a 1:1 tile.
pub(super) fn measure_tile_sharpness(tile: &RgbaImage) -> Option<f32> {
    if tile.width().min(tile.height()) < 24 {
        return None;
    }
    let edges = detail_sharpness(tile, [0.22, 0.22, 0.78, 0.78]).unwrap_or_default();
    // The resampled Sobel score cancels alternating one-pixel lines. Recover
    // coherent native high frequencies by comparing one- and two-pixel
    // contrast. Random noise contributes roughly equally to both measurements.
    let width = tile.width().min(128);
    let height = tile.height().min(128);
    let x0 = (tile.width() - width) / 2;
    let y0 = (tile.height() - height) / 2;
    let mut contrast = [0.0f32; 2];
    for y in y0..y0 + height - 2 {
        for x in x0..x0 + width - 2 {
            let l = luma(tile.get_pixel(x, y).0);
            for (i, delta) in contrast.iter_mut().enumerate() {
                let d = i as u32 + 1;
                *delta += (l - luma(tile.get_pixel(x + d, y).0)).abs()
                    + (l - luma(tile.get_pixel(x, y + d).0)).abs();
            }
        }
    }
    let alternating = (contrast[0] - contrast[1]) / (510.0 * ((width - 2) * (height - 2)) as f32);
    Some(edges.max(alternating))
}

/// Crops a padded square RGBA8 face thumbnail for subject selector chips.
pub(super) fn face_thumb_rgba(
    frame: &RgbaImage,
    box_uv: [f32; 4],
    dim: u32,
) -> (u32, u32, Vec<u8>) {
    let dim = dim.clamp(16, 128);
    let fw = (box_uv[2] - box_uv[0]).max(0.02);
    let fh = (box_uv[3] - box_uv[1]).max(0.02);
    let side = (fw.max(fh) * 1.45).clamp(0.06, 1.0);
    let half = 0.5 * side;
    let cx = 0.5 * (box_uv[0] + box_uv[2]);
    let cy = 0.5 * (box_uv[1] + box_uv[3]);
    let u0 = (cx - half).clamp(0.0, (1.0 - side).max(0.0));
    let v0 = (cy - half).clamp(0.0, (1.0 - side).max(0.0));
    let u1 = (u0 + side).min(1.0);
    let v1 = (v0 + side).min(1.0);

    let mut out = vec![255u8; (dim as usize) * (dim as usize) * 4];
    for y in 0..dim {
        let v = v0 + (y as f32 + 0.5) / dim as f32 * (v1 - v0);
        for x in 0..dim {
            let u = u0 + (x as f32 + 0.5) / dim as f32 * (u1 - u0);
            let rgb = sample_rgb_bilinear(frame, u, v);
            let idx = (y as usize * dim as usize + x as usize) * 4;
            out[idx] = rgb[0].round().clamp(0.0, 255.0) as u8;
            out[idx + 1] = rgb[1].round().clamp(0.0, 255.0) as u8;
            out[idx + 2] = rgb[2].round().clamp(0.0, 255.0) as u8;
            out[idx + 3] = 255;
        }
    }
    (dim, dim, out)
}

/// Computes a 16-D L2-normalized facial band descriptor matching `rawr-ai`'s fallback layout
/// so existing face hints from People/Develop can be matched alongside freshly detected faces.
pub(super) fn compute_descriptor_16(frame: &RgbaImage, box_uv: [f32; 4]) -> [f32; 16] {
    let mut emb = [0.0f32; 16];
    if !valid_box(box_uv) || frame.width().min(frame.height()) < 8 {
        emb[0] = 1.0;
        return emb;
    }
    let w = frame.width() as usize;
    let h = frame.height() as usize;
    let x0 = ((box_uv[0] * w as f32).floor() as usize).min(w - 1);
    let y0 = ((box_uv[1] * h as f32).floor() as usize).min(h - 1);
    let x1 = ((box_uv[2] * w as f32).ceil() as usize)
        .saturating_sub(1)
        .clamp(x0, w - 1);
    let y1 = ((box_uv[3] * h as f32).ceil() as usize)
        .saturating_sub(1)
        .clamp(y0, h - 1);
    let bh = (y1 - y0 + 1).max(1);
    let step_x = ((x1 - x0 + 1) / 24).max(1);
    let step_y = (bh / 24).max(1);

    for band in 0..4 {
        let by0 = y0 + (band * bh) / 4;
        let by1 = (y0 + ((band + 1) * bh) / 4).clamp(by0 + 1, y1 + 1);
        let mut sr = 0.0f32;
        let mut sg = 0.0f32;
        let mut sb = 0.0f32;
        let mut sgrad = 0.0f32;
        let mut cnt = 0.0f32;
        let mut y = by0;
        while y < by1 {
            let yn = (y + 1).min(y1) as u32;
            let mut x = x0;
            while x <= x1 {
                let xn = (x + 1).min(x1) as u32;
                let p = frame.get_pixel(x as u32, y as u32).0;
                let px = frame.get_pixel(xn, y as u32).0;
                let py = frame.get_pixel(x as u32, yn).0;
                sr += f32::from(p[0]) / 255.0;
                sg += f32::from(p[1]) / 255.0;
                sb += f32::from(p[2]) / 255.0;
                let gx = (luma(px) - luma(p)) / 255.0;
                let gy = (luma(py) - luma(p)) / 255.0;
                sgrad += gx.hypot(gy);
                cnt += 1.0;
                x += step_x;
            }
            y += step_y;
        }
        let inv = 1.0 / cnt.max(1.0);
        let base = band * 4;
        emb[base] = (sr * inv - 0.5) * 2.0;
        emb[base + 1] = (sg * inv - 0.5) * 2.0;
        emb[base + 2] = (sb * inv - 0.5) * 2.0;
        emb[base + 3] = (sgrad * inv * 4.0) - 0.25;
    }

    let norm = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 1e-6 {
        for v in &mut emb {
            *v /= norm;
        }
    } else {
        emb[0] = 1.0;
    }
    emb
}
