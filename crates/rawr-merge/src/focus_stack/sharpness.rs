//! Log-luminance Laplacian + Sobel focus sharpness maps, box smoothing, and weight normalization.

use crate::linear::rec2020_luminance;
use rayon::prelude::*;

/// Softness scale for transitioning flat/out-of-focus regions smoothly to uniform weights.
const FLAT_REGION_SIGMA: f32 = 5e-5;

/// Tile width used by the cache-friendly vertical sliding-window box blur.
const VERTICAL_BLUR_TILE: usize = 64;

/// Computes per-pixel focus sharpness on log-compressed Rec.2020 luminance `ln(1 + 16*Y)`
/// combining 3×3 Laplacian magnitude + normalized Sobel gradient magnitude, smoothed by
/// a separable `O(N)` sliding-window box filter of `smooth_radius`.
pub(super) fn compute_focus_sharpness_map(
    rgb: &[[f32; 3]],
    w: usize,
    h: usize,
    smooth_radius: usize,
) -> Vec<f32> {
    let mut raw = vec![0.0f32; w * h];
    if w == 0 || h == 0 {
        return raw;
    }

    let max_x = w - 1;
    let max_y = h - 1;
    let target_bands = (rayon::current_num_threads() * 4).max(1);
    let band_rows = h.div_ceil(target_bands).clamp(16, 128);

    // Compute log-luminance per horizontal band (with 1-row halo top & bottom) so we never
    // allocate a separate full-frame `log_y` plane alongside `raw`.
    raw.par_chunks_mut(band_rows * w).enumerate().for_each_init(
        || vec![0.0f32; (band_rows + 2) * w],
        |log_band, (band_idx, dst_band)| {
            let y_start = band_idx * band_rows;
            let band_h = dst_band.len() / w;
            let src_y0 = y_start.saturating_sub(1);
            let src_y1 = (y_start + band_h).min(max_y);
            let halo_rows = src_y1 - src_y0 + 1;

            for r in 0..halo_rows {
                let sy = src_y0 + r;
                let src_row = &rgb[sy * w..(sy + 1) * w];
                let log_row = &mut log_band[r * w..(r + 1) * w];
                for (dst, &px) in log_row.iter_mut().zip(src_row.iter()) {
                    let y = rec2020_luminance(px);
                    *dst = if y.is_finite() {
                        (16.0 * y).ln_1p()
                    } else {
                        0.0
                    };
                }
            }

            for local_y in 0..band_h {
                let y = y_start + local_y;
                let ym = y.saturating_sub(1) - src_y0;
                let yc = y - src_y0;
                let yp = (y + 1).min(max_y) - src_y0;

                let row_t = &log_band[ym * w..(ym + 1) * w];
                let row_c = &log_band[yc * w..(yc + 1) * w];
                let row_b = &log_band[yp * w..(yp + 1) * w];
                let dst_row = &mut dst_band[local_y * w..(local_y + 1) * w];

                for (x, dst) in dst_row.iter_mut().enumerate() {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(max_x);

                    let tl = row_t[xm];
                    let t = row_t[x];
                    let tr = row_t[xp];
                    let l = row_c[xm];
                    let c = row_c[x];
                    let r = row_c[xp];
                    let bl = row_b[xm];
                    let b = row_b[x];
                    let br = row_b[xp];

                    let lap = (4.0 * c - l - r - t - b).abs();
                    let gx = ((tr + 2.0 * r + br) - (tl + 2.0 * l + bl)) * 0.25;
                    let gy = ((bl + 2.0 * b + br) - (tl + 2.0 * t + tr)) * 0.25;
                    let sobel = gx.hypot(gy);

                    *dst = lap + sobel;
                }
            }
        },
    );

    if smooth_radius == 0 {
        raw
    } else {
        box_blur_horizontal_in_place(&mut raw, w, smooth_radius);
        box_blur_vertical(&raw, w, h, smooth_radius)
    }
}

/// Fast `O(N)` horizontal sliding-window box blur applied in-place per row using a tiny
/// per-thread scratch row (`w * 4` bytes) and `f64` accumulators.
fn box_blur_horizontal_in_place(buf: &mut [f32], w: usize, radius: usize) {
    if w == 0 || buf.is_empty() || radius == 0 {
        return;
    }

    let win = (2 * radius + 1) as f64;
    let inv_win = 1.0 / win;
    let r_isize = radius as isize;
    let max_x = (w as isize) - 1;

    buf.par_chunks_exact_mut(w).for_each_init(
        || vec![0.0f32; w],
        |src_row, dst_row| {
            src_row.copy_from_slice(dst_row);
            let mut sum = 0.0f64;
            for k in -r_isize..=r_isize {
                let sx = k.clamp(0, max_x) as usize;
                sum += f64::from(src_row[sx]);
            }
            dst_row[0] = (sum * inv_win).max(0.0) as f32;

            for (x, dst) in dst_row.iter_mut().enumerate().skip(1) {
                let ix = x as isize;
                let rem = (ix - 1 - r_isize).clamp(0, max_x) as usize;
                let add = (ix + r_isize).clamp(0, max_x) as usize;
                sum += f64::from(src_row[add]) - f64::from(src_row[rem]);
                *dst = (sum * inv_win).max(0.0) as f32;
            }
        },
    );
}

/// Fast `O(N)` vertical sliding-window box blur writing directly into `out` via parallel
/// horizontal row bands with cache-friendly column tiles (no duplicate full-frame tile buffer).
fn box_blur_vertical(horiz: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    if radius == 0 {
        return horiz.to_vec();
    }

    let win = (2 * radius + 1) as f64;
    let inv_win = 1.0 / win;
    let r_isize = radius as isize;
    let max_y = (h as isize) - 1;

    let mut out = vec![0.0f32; w * h];
    let target_bands = (rayon::current_num_threads() * 4).max(1);
    let band_rows = h.div_ceil(target_bands).clamp(32, 256);

    out.par_chunks_mut(band_rows * w)
        .enumerate()
        .for_each(|(band_idx, dst_band)| {
            let y_start = band_idx * band_rows;
            let band_h = dst_band.len() / w;
            let mut sums = [0.0f64; VERTICAL_BLUR_TILE];

            for x0 in (0..w).step_by(VERTICAL_BLUR_TILE) {
                let x1 = (x0 + VERTICAL_BLUR_TILE).min(w);
                let tw = x1 - x0;
                let sums_slice = &mut sums[..tw];
                sums_slice.fill(0.0);

                let y0_isize = y_start as isize;
                for k in -r_isize..=r_isize {
                    let sy = (y0_isize + k).clamp(0, max_y) as usize;
                    let row = &horiz[sy * w + x0..sy * w + x1];
                    for (acc, &v) in sums_slice.iter_mut().zip(row.iter()) {
                        *acc += f64::from(v);
                    }
                }
                for (dst, &acc) in dst_band[x0..x1].iter_mut().zip(sums_slice.iter()) {
                    *dst = (acc * inv_win).max(0.0) as f32;
                }

                for local_y in 1..band_h {
                    let iy = (y_start + local_y) as isize;
                    let rem_y = (iy - 1 - r_isize).clamp(0, max_y) as usize;
                    let add_y = (iy + r_isize).clamp(0, max_y) as usize;
                    let rem_row = &horiz[rem_y * w + x0..rem_y * w + x1];
                    let add_row = &horiz[add_y * w + x0..add_y * w + x1];
                    let dst_row = &mut dst_band[local_y * w + x0..local_y * w + x1];

                    for (((acc, dst), &add_v), &rem_v) in sums_slice
                        .iter_mut()
                        .zip(dst_row.iter_mut())
                        .zip(add_row.iter())
                        .zip(rem_row.iter())
                    {
                        *acc += f64::from(add_v) - f64::from(rem_v);
                        *dst = (*acc * inv_win).max(0.0) as f32;
                    }
                }
            }
        });

    out
}

/// Fast `O(N)` separable box blur using `f64` sliding-window accumulators (clamp-to-edge)
/// to avoid floating-point cancellation drift on wide images.
#[cfg(test)]
pub(super) fn separable_box_blur(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let mut horiz = src.to_vec();
    if radius == 0 {
        return horiz;
    }
    box_blur_horizontal_in_place(&mut horiz, w, radius);
    box_blur_vertical(&horiz, w, h, radius)
}

/// Normalizes pixelwise focus weights `w_i(x, y)` **in-place** directly inside `sharpness_maps`
/// such that `sum_i w_i == 1.0`, smoothly falling back to uniform `1 / N` weights in flat or
/// out-of-focus regions so skies and bokeh stay noise-free.
pub(super) fn normalize_weights_in_place(sharpness_maps: &mut [Vec<f32>], power: f32) {
    let n_frames = sharpness_maps.len();
    if n_frames == 0 {
        return;
    }
    let n_pixels = sharpness_maps[0].len();
    if n_pixels == 0 {
        return;
    }
    let uniform = 1.0 / (n_frames as f32);

    let chunk_size = 16_384usize;
    let num_chunks = n_pixels.div_ceil(chunk_size);

    let mut chunk_iters: Vec<_> = sharpness_maps
        .iter_mut()
        .map(|m| m.chunks_mut(chunk_size))
        .collect();

    let mut strips: Vec<Vec<&mut [f32]>> = Vec::with_capacity(num_chunks);
    for _ in 0..num_chunks {
        let mut strip = Vec::with_capacity(n_frames);
        for iter in &mut chunk_iters {
            strip.push(
                iter.next()
                    .expect("all sharpness maps have identical length"),
            );
        }
        strips.push(strip);
    }

    strips.into_par_iter().for_each_init(
        || vec![0.0f32; n_frames],
        |raw, mut strip| {
            let len = strip[0].len();

            for offset in 0..len {
                let mut max_s = 0.0f32;
                for frame_slice in &strip {
                    let s = frame_slice[offset];
                    if s.is_finite() && s > max_s {
                        max_s = s;
                    }
                }

                if max_s <= 1e-7 {
                    for frame_slice in &mut strip {
                        frame_slice[offset] = uniform;
                    }
                    continue;
                }

                let inv_max = 1.0 / max_s;
                let mut sum_raw = 0.0f32;
                for (r_slot, frame_slice) in raw.iter_mut().zip(strip.iter()) {
                    let s = frame_slice[offset];
                    let rel = if s.is_finite() && s > 0.0 {
                        (s * inv_max).min(1.0)
                    } else {
                        0.0
                    };
                    let r = rel.powf(power);
                    *r_slot = r;
                    sum_raw += r;
                }

                // Smooth blend toward uniform weights when max sharpness approaches zero.
                let alpha = max_s / (max_s + FLAT_REGION_SIGMA);
                let inv_sum = if sum_raw > 0.0 { 1.0 / sum_raw } else { 0.0 };
                for (frame_slice, &r) in strip.iter_mut().zip(raw.iter()) {
                    let focus_w = if inv_sum > 0.0 { r * inv_sum } else { uniform };
                    frame_slice[offset] = alpha * focus_w + (1.0 - alpha) * uniform;
                }
            }
        },
    );
}
