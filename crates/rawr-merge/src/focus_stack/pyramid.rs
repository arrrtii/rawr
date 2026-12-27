//! Multi-scale Gaussian pyramid construction and Burt-Adelson 2× expand kernels.

use rayon::prelude::*;
use std::borrow::Cow;

/// Maximum number of levels in the multi-scale Gaussian/Laplacian fusion pyramid.
const MAX_PYRAMID_LEVELS: usize = 5;

/// Minimum level dimension required before stopping further pyramid downsampling.
const MIN_PYRAMID_DIM: usize = 16;

pub(super) fn compute_pyramid_dims(w: usize, h: usize) -> Vec<(usize, usize)> {
    let mut dims = Vec::with_capacity(MAX_PYRAMID_LEVELS);
    let mut cw = w;
    let mut ch = h;
    dims.push((cw, ch));

    while dims.len() < MAX_PYRAMID_LEVELS && cw >= MIN_PYRAMID_DIM && ch >= MIN_PYRAMID_DIM {
        let nw = cw.div_ceil(2);
        let nh = ch.div_ceil(2);
        if nw == cw && nh == ch {
            break;
        }
        dims.push((nw, nh));
        cw = nw;
        ch = nh;
    }

    dims
}

pub(super) fn build_gaussian_pyramid_scalar<'a>(
    base: &'a [f32],
    dims: &[(usize, usize)],
) -> Vec<Cow<'a, [f32]>> {
    let mut pyr = Vec::with_capacity(dims.len());
    pyr.push(Cow::Borrowed(base));
    for level in 1..dims.len() {
        let (pw, ph) = dims[level - 1];
        let (nw, nh) = dims[level];
        let down = downsample_scalar(pyr.last().expect("non-empty pyramid"), pw, ph, nw, nh);
        pyr.push(Cow::Owned(down));
    }
    pyr
}

pub(super) fn build_gaussian_pyramid_rgb<'a>(
    base: &'a [[f32; 3]],
    dims: &[(usize, usize)],
) -> Vec<Cow<'a, [[f32; 3]]>> {
    let mut pyr = Vec::with_capacity(dims.len());
    pyr.push(Cow::Borrowed(base));
    for level in 1..dims.len() {
        let (pw, ph) = dims[level - 1];
        let (nw, nh) = dims[level];
        let down = downsample_rgb(pyr.last().expect("non-empty pyramid"), pw, ph, nw, nh);
        pyr.push(Cow::Owned(down));
    }
    pyr
}

/// Separable 5-tap `[1, 4, 6, 4, 1] / 16` Gaussian blur + 2× decimation for scalar planes.
fn downsample_scalar(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let max_x = (sw as isize) - 1;
    let max_y = (sh as isize) - 1;

    let mut tmp = vec![0.0f32; dw * sh];
    tmp.par_chunks_exact_mut(dw)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &src[y * sw..(y + 1) * sw];
            for (dx, dst) in dst_row.iter_mut().enumerate() {
                let cx = ((2 * dx) as isize).min(max_x);
                let s = |o: isize| src_row[(cx + o).clamp(0, max_x) as usize];
                *dst = 0.0625 * (s(-2) + s(2)) + 0.25 * (s(-1) + s(1)) + 0.375 * s(0);
            }
        });

    let mut out = vec![0.0f32; dw * dh];
    out.par_chunks_exact_mut(dw)
        .enumerate()
        .for_each(|(dy, dst_row)| {
            let cy = ((2 * dy) as isize).min(max_y);
            let r_m2 = &tmp[(cy - 2).clamp(0, max_y) as usize * dw..];
            let r_m1 = &tmp[(cy - 1).clamp(0, max_y) as usize * dw..];
            let r_0 = &tmp[cy as usize * dw..];
            let r_p1 = &tmp[(cy + 1).clamp(0, max_y) as usize * dw..];
            let r_p2 = &tmp[(cy + 2).clamp(0, max_y) as usize * dw..];
            for (x, dst) in dst_row.iter_mut().enumerate() {
                *dst = 0.0625 * (r_m2[x] + r_p2[x]) + 0.25 * (r_m1[x] + r_p1[x]) + 0.375 * r_0[x];
            }
        });

    out
}

/// Separable 5-tap `[1, 4, 6, 4, 1] / 16` Gaussian blur + 2× decimation for RGB planes,
/// streamed in horizontal bands to avoid allocating a full `dw * sh` intermediate buffer.
fn downsample_rgb(src: &[[f32; 3]], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<[f32; 3]> {
    let mut out = vec![[0.0f32; 3]; dw * dh];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return out;
    }

    let max_x = (sw as isize) - 1;
    let max_y = (sh as isize) - 1;
    let target_bands = (rayon::current_num_threads() * 4).max(1);
    let band_rows = dh.div_ceil(target_bands).clamp(16, 64);
    let max_tmp_rows = 2 * band_rows + 4;

    out.par_chunks_mut(band_rows * dw)
        .enumerate()
        .for_each_init(
            || vec![[0.0f32; 3]; max_tmp_rows * dw],
            |tmp_band, (band_idx, dst_band)| {
                let y_start = band_idx * band_rows;
                let band_h = dst_band.len() / dw;
                let cy_first = ((2 * y_start) as isize).min(max_y);
                let cy_last = ((2 * (y_start + band_h - 1)) as isize).min(max_y);
                let sy_min = (cy_first - 2).clamp(0, max_y) as usize;
                let sy_max = (cy_last + 2).clamp(0, max_y) as usize;

                for (local_r, sy) in (sy_min..=sy_max).enumerate() {
                    let src_row = &src[sy * sw..(sy + 1) * sw];
                    let tmp_row = &mut tmp_band[local_r * dw..(local_r + 1) * dw];
                    for (dx, dst) in tmp_row.iter_mut().enumerate() {
                        let cx = ((2 * dx) as isize).min(max_x);
                        let p_m2 = src_row[(cx - 2).clamp(0, max_x) as usize];
                        let p_m1 = src_row[(cx - 1).clamp(0, max_x) as usize];
                        let p_0 = src_row[cx as usize];
                        let p_p1 = src_row[(cx + 1).clamp(0, max_x) as usize];
                        let p_p2 = src_row[(cx + 2).clamp(0, max_x) as usize];
                        *dst = [
                            0.0625 * (p_m2[0] + p_p2[0])
                                + 0.25 * (p_m1[0] + p_p1[0])
                                + 0.375 * p_0[0],
                            0.0625 * (p_m2[1] + p_p2[1])
                                + 0.25 * (p_m1[1] + p_p1[1])
                                + 0.375 * p_0[1],
                            0.0625 * (p_m2[2] + p_p2[2])
                                + 0.25 * (p_m1[2] + p_p1[2])
                                + 0.375 * p_0[2],
                        ];
                    }
                }

                for local_y in 0..band_h {
                    let cy = ((2 * (y_start + local_y)) as isize).min(max_y);
                    let row_at = |offset: isize| {
                        let ry = ((cy + offset).clamp(0, max_y) as usize) - sy_min;
                        &tmp_band[ry * dw..(ry + 1) * dw]
                    };
                    let r_m2 = row_at(-2);
                    let r_m1 = row_at(-1);
                    let r_0 = row_at(0);
                    let r_p1 = row_at(1);
                    let r_p2 = row_at(2);
                    let dst_row = &mut dst_band[local_y * dw..(local_y + 1) * dw];
                    for (x, dst) in dst_row.iter_mut().enumerate() {
                        let p_m2 = r_m2[x];
                        let p_m1 = r_m1[x];
                        let p_0 = r_0[x];
                        let p_p1 = r_p1[x];
                        let p_p2 = r_p2[x];
                        *dst = [
                            0.0625 * (p_m2[0] + p_p2[0])
                                + 0.25 * (p_m1[0] + p_p1[0])
                                + 0.375 * p_0[0],
                            0.0625 * (p_m2[1] + p_p2[1])
                                + 0.25 * (p_m1[1] + p_p1[1])
                                + 0.375 * p_0[1],
                            0.0625 * (p_m2[2] + p_p2[2])
                                + 0.25 * (p_m1[2] + p_p1[2])
                                + 0.375 * p_0[2],
                        ];
                    }
                }
            },
        );

    out
}

/// Horizontal half of Burt-Adelson 2× expand (`[1, 4, 6, 4, 1] / 8` zero-interleaved) for a
/// single row: expands `sw -> dw` while preserving exact constant DC levels on odd dimensions.
#[inline]
fn upsample_rgb_horizontal_row(src_row: &[[f32; 3]], dst_row: &mut [[f32; 3]], max_sx: usize) {
    for (dx, dst) in dst_row.iter_mut().enumerate() {
        let k = (dx / 2).min(max_sx);
        if dx.is_multiple_of(2) {
            let pm = src_row[k.saturating_sub(1)];
            let p0 = src_row[k];
            let pp = src_row[(k + 1).min(max_sx)];
            *dst = [
                0.125 * (pm[0] + pp[0]) + 0.75 * p0[0],
                0.125 * (pm[1] + pp[1]) + 0.75 * p0[1],
                0.125 * (pm[2] + pp[2]) + 0.75 * p0[2],
            ];
        } else {
            let p0 = src_row[k];
            let p1 = src_row[(k + 1).min(max_sx)];
            *dst = [
                0.5 * (p0[0] + p1[0]),
                0.5 * (p0[1] + p1[1]),
                0.5 * (p0[2] + p1[2]),
            ];
        }
    }
}

/// Burt-Adelson separable 2× expand (`[1, 4, 6, 4, 1] / 8` zero-interleaved) fused with a
/// per-pixel operation on `dst`, streaming in cache-sized horizontal bands so neither a full
/// intermediate `tmp` buffer nor a full-resolution `up` buffer is ever allocated.
pub(super) fn upsample_rgb_apply<F>(
    dst: &mut [[f32; 3]],
    src: &[[f32; 3]],
    sw: usize,
    sh: usize,
    dw: usize,
    op: F,
) where
    F: Fn(usize, usize, &mut [f32; 3], [f32; 3]) + Sync,
{
    if dw == 0 || dst.is_empty() || sw == 0 || sh == 0 {
        return;
    }

    let dh = dst.len() / dw;
    let max_sx = sw - 1;
    let max_sy = sh - 1;
    let target_bands = (rayon::current_num_threads() * 4).max(1);
    let band_rows = dh.div_ceil(target_bands).clamp(16, 64);
    let max_tmp_rows = band_rows / 2 + 4;

    dst.par_chunks_mut(band_rows * dw)
        .enumerate()
        .for_each_init(
            || vec![[0.0f32; 3]; max_tmp_rows * dw],
            |tmp_band, (band_idx, dst_band)| {
                let y_start = band_idx * band_rows;
                let band_h = dst_band.len() / dw;
                let y_end = y_start + band_h - 1;
                let k_min = (y_start / 2).min(max_sy).saturating_sub(1);
                let k_max = ((y_end / 2).min(max_sy) + 1).min(max_sy);

                for (local_k, sy) in (k_min..=k_max).enumerate() {
                    let src_row = &src[sy * sw..(sy + 1) * sw];
                    let tmp_row = &mut tmp_band[local_k * dw..(local_k + 1) * dw];
                    upsample_rgb_horizontal_row(src_row, tmp_row, max_sx);
                }

                for local_y in 0..band_h {
                    let dy = y_start + local_y;
                    let k = (dy / 2).min(max_sy);
                    let dst_row = &mut dst_band[local_y * dw..(local_y + 1) * dw];

                    if dy.is_multiple_of(2) {
                        let rm = &tmp_band[(k.saturating_sub(1) - k_min) * dw..];
                        let r0 = &tmp_band[(k - k_min) * dw..];
                        let rp = &tmp_band[((k + 1).min(max_sy) - k_min) * dw..];
                        for (x, dst_px) in dst_row.iter_mut().enumerate() {
                            let pm = rm[x];
                            let p0 = r0[x];
                            let pp = rp[x];
                            let u = [
                                0.125 * (pm[0] + pp[0]) + 0.75 * p0[0],
                                0.125 * (pm[1] + pp[1]) + 0.75 * p0[1],
                                0.125 * (pm[2] + pp[2]) + 0.75 * p0[2],
                            ];
                            op(dy, x, dst_px, u);
                        }
                    } else {
                        let r0 = &tmp_band[(k - k_min) * dw..];
                        let r1 = &tmp_band[((k + 1).min(max_sy) - k_min) * dw..];
                        for (x, dst_px) in dst_row.iter_mut().enumerate() {
                            let p0 = r0[x];
                            let p1 = r1[x];
                            let u = [
                                0.5 * (p0[0] + p1[0]),
                                0.5 * (p0[1] + p1[1]),
                                0.5 * (p0[2] + p1[2]),
                            ];
                            op(dy, x, dst_px, u);
                        }
                    }
                }
            },
        );
}
