//! Sparse span-based Red-Black SOR Laplace relaxation for harmonic background
//! reconstruction across masked star footprints.

use super::{BAND_ROWS, Error, add_rgb, check};
use rayon::prelude::*;
use std::sync::atomic::AtomicBool;

pub(super) type RowSpans = Vec<Vec<(usize, usize)>>;

#[derive(Clone, Copy)]
pub(super) struct SorIters {
    pub sor: usize,
    pub gs: usize,
}

#[derive(Clone, Copy)]
struct SorBandCtx<'a> {
    w: usize,
    y_start: usize,
    full_h: usize,
    top_halo: Option<&'a [[f32; 3]]>,
    bot_halo: Option<&'a [[f32; 3]]>,
    row_spans: &'a RowSpans,
    parity: usize,
    omega: f32,
}

/// Extracts contiguous unknown-pixel runs `(x0, x1)` per row.
///
/// When `zero_is_hole` is true, `mask[i] == 0` marks an unknown pixel (`known` buffer);
/// otherwise `mask[i] > 0` marks an unknown pixel (`blend_alpha` buffer).
pub(super) fn build_row_spans(
    mask: &[u8],
    w: usize,
    zero_is_hole: bool,
    stop: &AtomicBool,
) -> Result<RowSpans, Error> {
    mask.par_chunks_exact(w)
        .map(|row| {
            check(stop)?;
            let mut spans = Vec::new();
            let mut x = 0usize;
            while x < w {
                let is_hole = if zero_is_hole {
                    row[x] == 0
                } else {
                    row[x] > 0
                };
                if !is_hole {
                    x += 1;
                    continue;
                }
                let start = x;
                x += 1;
                while x < w
                    && (if zero_is_hole {
                        row[x] == 0
                    } else {
                        row[x] > 0
                    })
                {
                    x += 1;
                }
                spans.push((start, x));
            }
            Ok(spans)
        })
        .collect()
}

pub(super) fn relax_sor(
    grid: &mut [[f32; 3]],
    w: usize,
    h: usize,
    row_spans: &RowSpans,
    iters: SorIters,
    stop: &AtomicBool,
) -> Result<(), Error> {
    let active_pixels: usize = row_spans
        .iter()
        .map(|row| row.iter().map(|&(a, b)| b - a).sum::<usize>())
        .sum();
    if active_pixels == 0 {
        return Ok(());
    }

    let total_iters = iters.sor + iters.gs;
    let use_parallel = active_pixels >= 8_192 && h >= BAND_ROWS * 2;
    if !use_parallel {
        for iter in 0..total_iters {
            check(stop)?;
            let omega = if iter < iters.sor { 1.55 } else { 1.0 };
            for parity in 0..2 {
                sor_pass_band(
                    grid,
                    SorBandCtx {
                        w,
                        y_start: 0,
                        full_h: h,
                        top_halo: None,
                        bot_halo: None,
                        row_spans,
                        parity,
                        omega,
                    },
                );
            }
        }
        return Ok(());
    }

    let band_h = 256usize;
    let num_bands = h.div_ceil(band_h);
    let band_active: Vec<bool> = (0..num_bands)
        .map(|b| {
            let y0 = b * band_h;
            let y1 = (y0 + band_h).min(h);
            row_spans[y0..y1].iter().any(|r| !r.is_empty())
        })
        .collect();
    let mut top_halos = vec![vec![[0.0f32; 3]; w]; num_bands];
    let mut bot_halos = vec![vec![[0.0f32; 3]; w]; num_bands];

    for iter in 0..total_iters {
        check(stop)?;
        let omega = if iter < iters.sor { 1.55 } else { 1.0 };
        for parity in 0..2 {
            for b in 0..num_bands {
                if !band_active[b] {
                    continue;
                }
                let y0 = b * band_h;
                let y1 = (y0 + band_h).min(h);
                if y0 > 0 {
                    top_halos[b].copy_from_slice(&grid[(y0 - 1) * w..y0 * w]);
                }
                if y1 < h {
                    bot_halos[b].copy_from_slice(&grid[y1 * w..(y1 + 1) * w]);
                }
            }

            grid.par_chunks_mut(band_h * w)
                .enumerate()
                .try_for_each(|(b, band)| {
                    check(stop)?;
                    if !band_active[b] {
                        return Ok(());
                    }
                    let y0 = b * band_h;
                    let y1 = (y0 + band_h).min(h);
                    let top_halo = if y0 > 0 {
                        Some(top_halos[b].as_slice())
                    } else {
                        None
                    };
                    let bot_halo = if y1 < h {
                        Some(bot_halos[b].as_slice())
                    } else {
                        None
                    };
                    sor_pass_band(
                        band,
                        SorBandCtx {
                            w,
                            y_start: y0,
                            full_h: h,
                            top_halo,
                            bot_halo,
                            row_spans,
                            parity,
                            omega,
                        },
                    );
                    Ok(())
                })?;
        }
    }
    Ok(())
}

fn sor_pass_band(band: &mut [[f32; 3]], ctx: SorBandCtx<'_>) {
    let w = ctx.w;
    let band_rows = band.len() / w;
    for ly in 0..band_rows {
        let y = ctx.y_start + ly;
        let spans = &ctx.row_spans[y];
        if spans.is_empty() {
            continue;
        }
        let (before, rest) = band.split_at_mut(ly * w);
        let (cur_row, after) = rest.split_at_mut(w);
        let up_row = if ly > 0 {
            Some(&before[(ly - 1) * w..])
        } else {
            ctx.top_halo
        };
        let dn_row = if ly + 1 < band_rows {
            Some(&after[..w])
        } else if y + 1 < ctx.full_h {
            ctx.bot_halo
        } else {
            None
        };

        let omega = ctx.omega;
        for &(x0, x1) in spans {
            let mut x = x0 + (((x0 ^ y) & 1) ^ ctx.parity);
            while x < x1 {
                if let (Some(up), Some(dn)) = (up_row, dn_row)
                    && x > 0
                    && x + 1 < w
                {
                    let l = cur_row[x - 1];
                    let r = cur_row[x + 1];
                    let u = up[x];
                    let d = dn[x];
                    let cur = cur_row[x];
                    cur_row[x] = [
                        cur[0] + omega * (0.25 * (l[0] + r[0] + u[0] + d[0]) - cur[0]),
                        cur[1] + omega * (0.25 * (l[1] + r[1] + u[1] + d[1]) - cur[1]),
                        cur[2] + omega * (0.25 * (l[2] + r[2] + u[2] + d[2]) - cur[2]),
                    ];
                } else {
                    let mut sum = [0.0f32; 3];
                    let mut cnt = 0u32;
                    if x > 0 {
                        add_rgb(&mut sum, cur_row[x - 1]);
                        cnt += 1;
                    }
                    if x + 1 < w {
                        add_rgb(&mut sum, cur_row[x + 1]);
                        cnt += 1;
                    }
                    if let Some(up) = up_row {
                        add_rgb(&mut sum, up[x]);
                        cnt += 1;
                    }
                    if let Some(dn) = dn_row {
                        add_rgb(&mut sum, dn[x]);
                        cnt += 1;
                    }
                    if cnt > 0 {
                        let inv = 1.0 / cnt as f32;
                        let cur = cur_row[x];
                        cur_row[x] = [
                            cur[0] + omega * (sum[0] * inv - cur[0]),
                            cur[1] + omega * (sum[1] * inv - cur[1]),
                            cur[2] + omega * (sum[2] * inv - cur[2]),
                        ];
                    }
                }
                x += 2;
            }
        }
    }
}
