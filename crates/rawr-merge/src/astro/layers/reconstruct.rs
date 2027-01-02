//! Coarse-to-fine pyramid pull-push initialization and partial mask blending
//! for [`super::starless`].

use super::sor::{SorIters, build_row_spans, relax_sor};
use super::{Error, add_rgb, check, sample_rgb_in_bounds};
use crate::LinearFrame;
use rayon::prelude::*;
use std::sync::atomic::AtomicBool;

/// Maximum coarse pyramid levels built for multi-grid initialization.
const MAX_PYRAMID_LEVELS: usize = 7;

#[derive(Clone, Copy)]
pub(super) struct MaskSummary {
    pub hole_count: usize,
    pub has_partial: bool,
    /// Padded active region `[x0, y0, x1, y1]` (exclusive upper bounds).
    pub region: [usize; 4],
}

pub(super) fn scan_mask(
    mask: &[u8],
    w: usize,
    h: usize,
    stop: &AtomicBool,
) -> Result<MaskSummary, Error> {
    let row_stats = mask
        .par_chunks_exact(w)
        .enumerate()
        .map(|(y, row)| {
            check(stop)?;
            let mut count = 0usize;
            let mut partial = false;
            let mut min_x = w;
            let mut max_x = 0usize;
            for (x, &a) in row.iter().enumerate() {
                if a > 0 {
                    count += 1;
                    partial |= a < 255;
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                }
            }
            Ok::<_, Error>((y, count, partial, min_x, max_x))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut hole_count = 0usize;
    let mut has_partial = false;
    let mut bx0 = w;
    let mut bx1 = 0usize;
    let mut by0 = h;
    let mut by1 = 0usize;
    for (y, count, partial, min_x, max_x) in row_stats {
        if count > 0 {
            hole_count += count;
            has_partial |= partial;
            bx0 = bx0.min(min_x);
            bx1 = bx1.max(max_x);
            by0 = by0.min(y);
            by1 = by1.max(y);
        }
    }
    let region = if hole_count > 0 {
        [
            bx0.saturating_sub(4),
            by0.saturating_sub(4),
            (bx1 + 5).min(w),
            (by1 + 5).min(h),
        ]
    } else {
        [0, 0, 0, 0]
    };
    Ok(MaskSummary {
        hole_count,
        has_partial,
        region,
    })
}

struct PyramidLevel {
    w: usize,
    h: usize,
    rgb: Vec<[f32; 3]>,
    known: Vec<u8>,
}

pub(super) fn reconstruct_background(
    frame: &LinearFrame,
    blend_alpha: &[u8],
    summary: MaskSummary,
    out: &mut LinearFrame,
    stop: &AtomicBool,
) -> Result<(), Error> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let [rx0, ry0, rx1, ry1] = summary.region;
    let rw = rx1 - rx0;
    let rh = ry1 - ry0;

    // Build coarse pyramid levels (`1..=L`) until holes vanish or max depth is reached.
    let mut levels: Vec<PyramidLevel> = Vec::with_capacity(MAX_PYRAMID_LEVELS);
    if rw > 2 || rh > 2 {
        let (lvl1, has_holes) = pull_level0(frame, blend_alpha, summary.region, stop)?;
        levels.push(lvl1);
        let mut need_more = has_holes;
        while need_more && levels.len() < MAX_PYRAMID_LEVELS {
            let Some(prev) = levels.last() else {
                break;
            };
            if prev.w.max(prev.h) <= 4 {
                break;
            }
            let (next, still_holes) = pull_coarse(prev, stop)?;
            levels.push(next);
            need_more = still_holes;
        }
    }

    // Solve coarsest level and push coarse-to-fine back down to full resolution.
    if let Some(mut parent) = levels.pop() {
        fill_coarsest(&mut parent, stop)?;
        while let Some(mut child) = levels.pop() {
            upsample_into_coarse(&parent, &mut child, stop)?;
            drop(parent);
            let spans = build_row_spans(&child.known, child.w, true, stop)?;
            relax_sor(
                &mut child.rgb,
                child.w,
                child.h,
                &spans,
                SorIters { sor: 10, gs: 2 },
                stop,
            )?;
            parent = child;
        }
        upsample_into_level0(&parent, blend_alpha, summary.region, w, &mut out.rgb, stop)?;
    }

    let spans = build_row_spans(blend_alpha, w, false, stop)?;
    relax_sor(
        &mut out.rgb,
        w,
        h,
        &spans,
        SorIters { sor: 14, gs: 4 },
        stop,
    )?;
    Ok(())
}

fn pull_level0(
    frame: &LinearFrame,
    blend_alpha: &[u8],
    region: [usize; 4],
    stop: &AtomicBool,
) -> Result<(PyramidLevel, bool), Error> {
    let w = frame.width as usize;
    let [rx0, ry0, rx1, ry1] = region;
    let rw = rx1 - rx0;
    let rh = ry1 - ry0;
    let lw = rw.div_ceil(2);
    let lh = rh.div_ceil(2);
    let mut rgb = vec![[0.0f32; 3]; lw * lh];
    let mut known = vec![0u8; lw * lh];

    let has_holes = rgb
        .par_chunks_exact_mut(lw)
        .zip(known.par_chunks_exact_mut(lw))
        .enumerate()
        .map(|(cy, (rgb_row, k_row))| {
            check(stop)?;
            let ly0 = cy * 2;
            let ly1 = (ly0 + 2).min(rh);
            let mut row_hole = false;
            for cx in 0..lw {
                let lx0 = cx * 2;
                let lx1 = (lx0 + 2).min(rw);
                let mut sum = [0.0f32; 3];
                let mut cnt = 0u32;
                for ly in ly0..ly1 {
                    let row_off = (ry0 + ly) * w + rx0;
                    for lx in lx0..lx1 {
                        let idx = row_off + lx;
                        if blend_alpha[idx] == 0 {
                            add_rgb(&mut sum, frame.rgb[idx]);
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    let inv = 1.0 / cnt as f32;
                    rgb_row[cx] = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
                    k_row[cx] = 1;
                } else {
                    row_hole = true;
                }
            }
            Ok::<_, Error>(row_hole)
        })
        .try_reduce(|| false, |a, b| Ok(a || b))?;

    Ok((
        PyramidLevel {
            w: lw,
            h: lh,
            rgb,
            known,
        },
        has_holes,
    ))
}

fn pull_coarse(prev: &PyramidLevel, stop: &AtomicBool) -> Result<(PyramidLevel, bool), Error> {
    let lw = prev.w.div_ceil(2);
    let lh = prev.h.div_ceil(2);
    let mut rgb = vec![[0.0f32; 3]; lw * lh];
    let mut known = vec![0u8; lw * lh];

    let has_holes = rgb
        .par_chunks_exact_mut(lw)
        .zip(known.par_chunks_exact_mut(lw))
        .enumerate()
        .map(|(cy, (rgb_row, k_row))| {
            check(stop)?;
            let py0 = cy * 2;
            let py1 = (py0 + 2).min(prev.h);
            let mut row_hole = false;
            for cx in 0..lw {
                let px0 = cx * 2;
                let px1 = (px0 + 2).min(prev.w);
                let mut sum = [0.0f32; 3];
                let mut cnt = 0u32;
                for py in py0..py1 {
                    let row_off = py * prev.w;
                    for px in px0..px1 {
                        let idx = row_off + px;
                        if prev.known[idx] != 0 {
                            add_rgb(&mut sum, prev.rgb[idx]);
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    let inv = 1.0 / cnt as f32;
                    rgb_row[cx] = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
                    k_row[cx] = 1;
                } else {
                    row_hole = true;
                }
            }
            Ok::<_, Error>(row_hole)
        })
        .try_reduce(|| false, |a, b| Ok(a || b))?;

    Ok((
        PyramidLevel {
            w: lw,
            h: lh,
            rgb,
            known,
        },
        has_holes,
    ))
}

fn fill_coarsest(level: &mut PyramidLevel, stop: &AtomicBool) -> Result<(), Error> {
    let w = level.w;
    let h = level.h;
    if !level.known.contains(&0) || !level.known.contains(&1) {
        return Ok(());
    }

    let mut filled = level.known.clone();
    let mut next_rgb = level.rgb.clone();
    let mut next_filled = filled.clone();
    let max_passes = w + h;

    for _ in 0..max_passes {
        check(stop)?;
        let mut changed = false;
        let mut remaining = 0usize;
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let idx = row + x;
                if filled[idx] != 0 {
                    continue;
                }
                let mut sum = [0.0f32; 3];
                let mut cnt = 0u32;
                if x > 0 && filled[idx - 1] != 0 {
                    add_rgb(&mut sum, level.rgb[idx - 1]);
                    cnt += 1;
                }
                if x + 1 < w && filled[idx + 1] != 0 {
                    add_rgb(&mut sum, level.rgb[idx + 1]);
                    cnt += 1;
                }
                if y > 0 && filled[idx - w] != 0 {
                    add_rgb(&mut sum, level.rgb[idx - w]);
                    cnt += 1;
                }
                if y + 1 < h && filled[idx + w] != 0 {
                    add_rgb(&mut sum, level.rgb[idx + w]);
                    cnt += 1;
                }
                if cnt > 0 {
                    let inv = 1.0 / cnt as f32;
                    next_rgb[idx] = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
                    next_filled[idx] = 1;
                    changed = true;
                } else {
                    remaining += 1;
                }
            }
        }
        level.rgb.copy_from_slice(&next_rgb);
        filled.copy_from_slice(&next_filled);
        if !changed || remaining == 0 {
            break;
        }
    }

    let spans = build_row_spans(&level.known, w, true, stop)?;
    relax_sor(
        &mut level.rgb,
        w,
        h,
        &spans,
        SorIters { sor: 18, gs: 4 },
        stop,
    )?;
    Ok(())
}

fn upsample_into_coarse(
    parent: &PyramidLevel,
    child: &mut PyramidLevel,
    stop: &AtomicBool,
) -> Result<(), Error> {
    let cw = child.w;
    let pw = parent.w;
    let ph = parent.h;
    let max_px = (pw - 1) as f32;
    let max_py = (ph - 1) as f32;

    child
        .rgb
        .par_chunks_exact_mut(cw)
        .zip(child.known.par_chunks_exact(cw))
        .enumerate()
        .try_for_each(|(y, (rgb_row, k_row))| {
            check(stop)?;
            let py = ((y as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, max_py);
            for x in 0..cw {
                if k_row[x] == 0 {
                    let px = ((x as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, max_px);
                    if let Some(v) = sample_rgb_in_bounds(&parent.rgb, pw, ph, px, py) {
                        rgb_row[x] = v;
                    }
                }
            }
            Ok(())
        })
}

fn upsample_into_level0(
    parent: &PyramidLevel,
    blend_alpha: &[u8],
    region: [usize; 4],
    full_w: usize,
    out_rgb: &mut [[f32; 3]],
    stop: &AtomicBool,
) -> Result<(), Error> {
    let [rx0, ry0, rx1, ry1] = region;
    let rw = rx1 - rx0;
    let pw = parent.w;
    let ph = parent.h;
    let max_px = (pw - 1) as f32;
    let max_py = (ph - 1) as f32;

    out_rgb[ry0 * full_w..ry1 * full_w]
        .par_chunks_exact_mut(full_w)
        .enumerate()
        .try_for_each(|(ly, dst_row)| {
            check(stop)?;
            let alpha_row = &blend_alpha[(ry0 + ly) * full_w + rx0..][..rw];
            let py = ((ly as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, max_py);
            for (lx, &a) in alpha_row.iter().enumerate() {
                if a > 0 {
                    let px = ((lx as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, max_px);
                    if let Some(v) = sample_rgb_in_bounds(&parent.rgb, pw, ph, px, py) {
                        dst_row[rx0 + lx] = v;
                    }
                }
            }
            Ok(())
        })
}

pub(super) fn apply_partial_blend(
    frame: &LinearFrame,
    blend_alpha: &[u8],
    out_rgb: &mut [[f32; 3]],
    w: usize,
    stop: &AtomicBool,
) -> Result<(), Error> {
    const INV_255: f32 = 1.0 / 255.0;
    out_rgb
        .par_chunks_exact_mut(w)
        .zip(frame.rgb.par_chunks_exact(w))
        .zip(blend_alpha.par_chunks_exact(w))
        .try_for_each(|((dst_row, src_row), alpha_row)| {
            check(stop)?;
            for ((dst, &orig), &a) in dst_row.iter_mut().zip(src_row).zip(alpha_row) {
                if a > 0 && a < 255 {
                    let t = f32::from(a) * INV_255;
                    *dst = [
                        orig[0] + (dst[0] - orig[0]) * t,
                        orig[1] + (dst[1] - orig[1]) * t,
                        orig[2] + (dst[2] - orig[2]) * t,
                    ];
                }
            }
            Ok(())
        })
}
