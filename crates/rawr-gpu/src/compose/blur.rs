use rayon::prelude::*;

// ============================================================================
// Fast O(N) 3-Pass Separable Box-Gaussian Blur (R8 & RGBA8)
// ============================================================================

pub(super) fn boxes_for_gauss(sigma: f32, n: usize) -> [usize; 3] {
    let w_ideal = ((12.0 * sigma * sigma / n as f32) + 1.0).sqrt();
    let mut wl = w_ideal.floor() as usize;
    if wl.is_multiple_of(2) {
        wl = wl.saturating_sub(1);
    }
    let wl = wl.max(1);
    let wu = wl + 2;
    let m_ideal =
        (12.0 * sigma * sigma - (n * wl * wl) as f32 - (4 * n * wl) as f32 - (3 * n) as f32)
            / (-4.0 * wl as f32 - 4.0);
    let m = (m_ideal.round() as isize).clamp(0, n as isize) as usize;
    [
        if 0 < m { wl } else { wu },
        if 1 < m { wl } else { wu },
        if 2 < m { wl } else { wu },
    ]
}

/// In-place ping-pong R8 separable box blur pass:
/// horizontal blur writes `a -> b`, then a 64-column tiled vertical sliding window writes `b -> a`
/// with zero temporary full-resolution allocations.
fn box_blur_r8_pass(a: &mut [u8], b: &mut [u8], width: usize, height: usize, radius: usize) {
    if radius == 0 || width == 0 || height == 0 {
        return;
    }
    let inv = 1.0 / (2 * radius + 1) as f32;

    // Horizontal pass: a -> b (parallel over rows)
    b.par_chunks_exact_mut(width)
        .enumerate()
        .for_each(|(y, out_row)| {
            let in_row = &a[y * width..(y + 1) * width];
            let first = f32::from(in_row[0]);
            let last = f32::from(in_row[width - 1]);
            let mut acc = first * (radius + 1) as f32;
            for i in 1..=radius {
                acc += f32::from(in_row[i.min(width - 1)]);
            }
            for (x, out_px) in out_row.iter_mut().enumerate().take(width) {
                *out_px = (acc * inv).round().clamp(0.0, 255.0) as u8;
                let add_x = x + radius + 1;
                let sub_x = x as isize - radius as isize;
                let add_v = if add_x < width {
                    f32::from(in_row[add_x])
                } else {
                    last
                };
                let sub_v = if sub_x >= 0 {
                    f32::from(in_row[sub_x as usize])
                } else {
                    first
                };
                acc += add_v - sub_v;
            }
        });

    // Vertical pass: b -> a directly via 64-column tiled sliding window (parallel over row bands)
    const COL_TILE: usize = 64;
    let band_rows = height.div_ceil(rayon::current_num_threads().max(1)).max(64);
    let hi_lim = height as isize - 1;

    a.par_chunks_mut(band_rows * width)
        .enumerate()
        .for_each(|(band_idx, a_band)| {
            let y0 = band_idx * band_rows;
            let rows_in_band = a_band.len() / width;
            let y1 = y0 + rows_in_band;
            let lo = y0 as isize - radius as isize;
            let hi = y0 as isize + radius as isize;
            let first_cnt = (-lo).max(0) as f32;
            let last_cnt = (hi - hi_lim).max(0) as f32;
            let r_start = lo.max(0) as usize;
            let r_end = hi.min(hi_lim) as usize;

            for x0 in (0..width).step_by(COL_TILE) {
                let tile_w = (width - x0).min(COL_TILE);
                let mut acc = [0.0f32; COL_TILE];

                if first_cnt > 0.0 {
                    let row0 = &b[x0..x0 + tile_w];
                    for k in 0..tile_w {
                        acc[k] += f32::from(row0[k]) * first_cnt;
                    }
                }
                for ry in r_start..=r_end {
                    let row = &b[ry * width + x0..ry * width + x0 + tile_w];
                    for k in 0..tile_w {
                        acc[k] += f32::from(row[k]);
                    }
                }
                if last_cnt > 0.0 {
                    let row_last =
                        &b[(height - 1) * width + x0..(height - 1) * width + x0 + tile_w];
                    for k in 0..tile_w {
                        acc[k] += f32::from(row_last[k]) * last_cnt;
                    }
                }

                for y in y0..y1 {
                    let dst_off = (y - y0) * width + x0;
                    let dst_slice = &mut a_band[dst_off..dst_off + tile_w];
                    for k in 0..tile_w {
                        dst_slice[k] = (acc[k] * inv).round().clamp(0.0, 255.0) as u8;
                    }
                    if y + 1 < y1 {
                        let add_y = (y + radius + 1).min(height - 1);
                        let sub_y = (y as isize - radius as isize).max(0) as usize;
                        let add_row = &b[add_y * width + x0..add_y * width + x0 + tile_w];
                        let sub_row = &b[sub_y * width + x0..sub_y * width + x0 + tile_w];
                        for k in 0..tile_w {
                            acc[k] += f32::from(add_row[k]) - f32::from(sub_row[k]);
                        }
                    }
                }
            }
        });
}

pub(super) fn gaussian_blur_r8_in_place(alpha: &mut [u8], width: u32, height: u32, sigma: f32) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || alpha.len() != w * h || !sigma.is_finite() || sigma <= 0.25 {
        return;
    }
    let boxes = boxes_for_gauss(sigma.clamp(0.25, 250.0), 3);
    let mut scratch = vec![0u8; w * h];
    box_blur_r8_pass(alpha, &mut scratch, w, h, (boxes[0] - 1) / 2);
    box_blur_r8_pass(alpha, &mut scratch, w, h, (boxes[1] - 1) / 2);
    box_blur_r8_pass(alpha, &mut scratch, w, h, (boxes[2] - 1) / 2);
}

/// In-place ping-pong RGBA f32 separable box blur pass:
/// horizontal blur writes `a -> b`, and a 64-column tiled vertical sliding window writes `b -> a`
/// directly — zero full-resolution `tmp` or `cols_t` allocations (halves peak 45 MP blur RAM).
fn box_blur_rgba_f32_pass(
    a: &mut [[f32; 4]],
    b: &mut [[f32; 4]],
    width: usize,
    height: usize,
    radius: usize,
) {
    if radius == 0 || width == 0 || height == 0 {
        return;
    }
    let inv = 1.0 / (2 * radius + 1) as f32;

    // Horizontal pass: a -> b
    b.par_chunks_exact_mut(width)
        .enumerate()
        .for_each(|(y, out_row)| {
            let in_row = &a[y * width..(y + 1) * width];
            let first = in_row[0];
            let last = in_row[width - 1];
            let mut acc = [
                first[0] * (radius + 1) as f32,
                first[1] * (radius + 1) as f32,
                first[2] * (radius + 1) as f32,
                first[3] * (radius + 1) as f32,
            ];
            for i in 1..=radius {
                let p = in_row[i.min(width - 1)];
                for c in 0..4 {
                    acc[c] += p[c];
                }
            }
            for (x, out_px) in out_row.iter_mut().enumerate().take(width) {
                *out_px = [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv];
                let add_x = x + radius + 1;
                let sub_x = x as isize - radius as isize;
                let add_p = if add_x < width { in_row[add_x] } else { last };
                let sub_p = if sub_x >= 0 {
                    in_row[sub_x as usize]
                } else {
                    first
                };
                for c in 0..4 {
                    acc[c] += add_p[c] - sub_p[c];
                }
            }
        });

    // Vertical pass: b -> a directly via 64-column tiled sliding window (parallel over row bands)
    const COL_TILE: usize = 64;
    let band_rows = height.div_ceil(rayon::current_num_threads().max(1)).max(64);
    let hi_lim = height as isize - 1;

    a.par_chunks_mut(band_rows * width)
        .enumerate()
        .for_each(|(band_idx, a_band)| {
            let y0 = band_idx * band_rows;
            let rows_in_band = a_band.len() / width;
            let y1 = y0 + rows_in_band;
            let lo = y0 as isize - radius as isize;
            let hi = y0 as isize + radius as isize;
            let first_cnt = (-lo).max(0) as f32;
            let last_cnt = (hi - hi_lim).max(0) as f32;
            let r_start = lo.max(0) as usize;
            let r_end = hi.min(hi_lim) as usize;

            for x0 in (0..width).step_by(COL_TILE) {
                let tile_w = (width - x0).min(COL_TILE);
                let mut acc = [[0.0f32; 4]; COL_TILE];

                if first_cnt > 0.0 {
                    let row0 = &b[x0..x0 + tile_w];
                    for k in 0..tile_w {
                        for c in 0..4 {
                            acc[k][c] += row0[k][c] * first_cnt;
                        }
                    }
                }
                for ry in r_start..=r_end {
                    let row = &b[ry * width + x0..ry * width + x0 + tile_w];
                    for k in 0..tile_w {
                        for c in 0..4 {
                            acc[k][c] += row[k][c];
                        }
                    }
                }
                if last_cnt > 0.0 {
                    let row_last =
                        &b[(height - 1) * width + x0..(height - 1) * width + x0 + tile_w];
                    for k in 0..tile_w {
                        for c in 0..4 {
                            acc[k][c] += row_last[k][c] * last_cnt;
                        }
                    }
                }

                for y in y0..y1 {
                    let dst_off = (y - y0) * width + x0;
                    let dst_slice = &mut a_band[dst_off..dst_off + tile_w];
                    for k in 0..tile_w {
                        dst_slice[k] = [
                            acc[k][0] * inv,
                            acc[k][1] * inv,
                            acc[k][2] * inv,
                            acc[k][3] * inv,
                        ];
                    }
                    if y + 1 < y1 {
                        let add_y = (y + radius + 1).min(height - 1);
                        let sub_y = (y as isize - radius as isize).max(0) as usize;
                        let add_row = &b[add_y * width + x0..add_y * width + x0 + tile_w];
                        let sub_row = &b[sub_y * width + x0..sub_y * width + x0 + tile_w];
                        for k in 0..tile_w {
                            for c in 0..4 {
                                acc[k][c] += add_row[k][c] - sub_row[k][c];
                            }
                        }
                    }
                }
            }
        });
}

pub(super) fn gaussian_blur_rgba_f32(
    rgba: &[u8],
    width: usize,
    height: usize,
    sigma: f32,
    premultiply_alpha: bool,
) -> Vec<[f32; 4]> {
    let count = width * height;
    let mut a = vec![[0.0f32; 4]; count];
    a.par_iter_mut().enumerate().for_each(|(i, dst)| {
        let p = i * 4;
        let r = f32::from(rgba[p]) / 255.0;
        let g = f32::from(rgba[p + 1]) / 255.0;
        let b = f32::from(rgba[p + 2]) / 255.0;
        let al = f32::from(rgba[p + 3]) / 255.0;
        if premultiply_alpha {
            *dst = [r * al, g * al, b * al, al];
        } else {
            *dst = [r, g, b, al];
        }
    });
    if !sigma.is_finite() || sigma <= 0.25 {
        return a;
    }
    let boxes = boxes_for_gauss(sigma.clamp(0.25, 250.0), 3);
    let mut b = vec![[0.0f32; 4]; count];
    box_blur_rgba_f32_pass(&mut a, &mut b, width, height, (boxes[0] - 1) / 2);
    box_blur_rgba_f32_pass(&mut a, &mut b, width, height, (boxes[1] - 1) / 2);
    box_blur_rgba_f32_pass(&mut a, &mut b, width, height, (boxes[2] - 1) / 2);
    a
}

pub(super) fn gaussian_blur_rgba16_f32(
    rgba16: &[u16],
    width: usize,
    height: usize,
    sigma: f32,
    premultiply_alpha: bool,
) -> Vec<[f32; 4]> {
    let count = width * height;
    let mut a = vec![[0.0f32; 4]; count];
    a.par_iter_mut().enumerate().for_each(|(i, dst)| {
        let p = i * 4;
        let r = f32::from(rgba16[p]) / 65_535.0;
        let g = f32::from(rgba16[p + 1]) / 65_535.0;
        let b = f32::from(rgba16[p + 2]) / 65_535.0;
        let al = f32::from(rgba16[p + 3]) / 65_535.0;
        if premultiply_alpha {
            *dst = [r * al, g * al, b * al, al];
        } else {
            *dst = [r, g, b, al];
        }
    });
    if !sigma.is_finite() || sigma <= 0.25 {
        return a;
    }
    let boxes = boxes_for_gauss(sigma.clamp(0.25, 250.0), 3);
    let mut b = vec![[0.0f32; 4]; count];
    box_blur_rgba_f32_pass(&mut a, &mut b, width, height, (boxes[0] - 1) / 2);
    box_blur_rgba_f32_pass(&mut a, &mut b, width, height, (boxes[1] - 1) / 2);
    box_blur_rgba_f32_pass(&mut a, &mut b, width, height, (boxes[2] - 1) / 2);
    a
}
