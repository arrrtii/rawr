//! Deterministic band/tile parallel drizzle accumulation for both axis-aligned
//! translations and general rotated/distorted drop footprints.

use super::geometry::{clip_axis_range, clip_index_range, polygon_area, quad_bounds};
use super::warp::{FrameWarp, TileRect};
use super::{CANCEL_STRIDE, Error, check_stop};
use crate::LinearFrame;
use std::sync::atomic::AtomicBool;

pub(super) const TILE: usize = 64;
const MIN_OVERLAP_AREA: f64 = 1e-9;

pub(super) struct PushCtx<'a> {
    pub(super) frame: &'a LinearFrame,
    pub(super) warp: &'a FrameWarp,
    pub(super) w: usize,
    pub(super) h: usize,
    pub(super) out_w: usize,
    pub(super) half_pixfrac: f64,
    pub(super) gain: f64,
    pub(super) offset: [f64; 3],
    pub(super) weight: f64,
}

pub(super) fn push_band(
    ctx: &PushCtx<'_>,
    y0: usize,
    band: &mut [[f32; 4]],
    stop: &AtomicBool,
) -> Result<(), Error> {
    check_stop(stop)?;
    let y1 = y0 + band.len() / ctx.out_w;
    let axis_aligned = ctx.warp.is_axis_aligned();
    for x0 in (0..ctx.out_w).step_by(TILE) {
        check_stop(stop)?;
        let tile = TileRect {
            x0,
            x1: (x0 + TILE).min(ctx.out_w),
            y0,
            y1,
        };
        if axis_aligned {
            accumulate_tile_axis_aligned(ctx, tile, y0, band, stop)?;
        } else {
            accumulate_tile_quad(ctx, tile, y0, band, stop)?;
        }
    }
    Ok(())
}

fn accumulate_tile_axis_aligned(
    ctx: &PushCtx<'_>,
    tile: TileRect,
    y0: usize,
    band: &mut [[f32; 4]],
    stop: &AtomicBool,
) -> Result<(), Error> {
    let Some(([u_start, u_end], [v_start, v_end])) =
        ctx.warp
            .donor_range_for_tile(tile, ctx.half_pixfrac, ctx.w, ctx.h)
    else {
        return Ok(());
    };
    let m = ctx.warp.affine.m;
    let (hx, hy) = (
        (m[0][0] * ctx.half_pixfrac).abs(),
        (m[1][1] * ctx.half_pixfrac).abs(),
    );
    let mut visited = 0usize;

    for v in v_start..v_end {
        let cy = m[1][1] * v as f64 + m[1][2];
        let (qy0, qy1) = (cy - hy, cy + hy);
        let Some((oy_start, oy_end)) = clip_index_range(qy0, qy1, tile.y0, tile.y1) else {
            continue;
        };
        let src_row = &ctx.frame.rgb[v * ctx.w..(v + 1) * ctx.w];
        for (off, &raw) in src_row[u_start..u_end].iter().enumerate() {
            visited += 1;
            if visited.is_multiple_of(CANCEL_STRIDE) {
                check_stop(stop)?;
            }
            let Some(norm) = normalize_rgb(raw, ctx.gain, ctx.offset) else {
                continue;
            };
            let cx = m[0][0] * (u_start + off) as f64 + m[0][2];
            let (qx0, qx1) = (cx - hx, cx + hx);
            let Some((ox_start, ox_end)) = clip_index_range(qx0, qx1, tile.x0, tile.x1) else {
                continue;
            };
            for oy in oy_start..oy_end {
                let oy_f = oy as f64;
                let ov_y = (qy1.min(oy_f + 1.0) - qy0.max(oy_f)).max(0.0);
                if ov_y <= 0.0 {
                    continue;
                }
                let row_base = (oy - y0) * ctx.out_w;
                for ox in ox_start..ox_end {
                    let ox_f = ox as f64;
                    let overlap = (qx1.min(ox_f + 1.0) - qx0.max(ox_f)).max(0.0) * ov_y;
                    if overlap > MIN_OVERLAP_AREA {
                        accumulate_pixel(&mut band[row_base + ox], norm, ctx.weight * overlap);
                    }
                }
            }
        }
    }
    Ok(())
}

fn accumulate_tile_quad(
    ctx: &PushCtx<'_>,
    tile: TileRect,
    y0: usize,
    band: &mut [[f32; 4]],
    stop: &AtomicBool,
) -> Result<(), Error> {
    let Some(([u_start, u_end], [v_start, v_end])) =
        ctx.warp
            .donor_range_for_tile(tile, ctx.half_pixfrac, ctx.w, ctx.h)
    else {
        return Ok(());
    };
    let (tx0_f, tx1_f) = (tile.x0 as f64, tile.x1 as f64);
    let mut visited = 0usize;

    for v in v_start..v_end {
        let src_row = &ctx.frame.rgb[v * ctx.w..(v + 1) * ctx.w];
        let v_f = v as f64;
        for (off, &raw) in src_row[u_start..u_end].iter().enumerate() {
            visited += 1;
            if visited.is_multiple_of(CANCEL_STRIDE) {
                check_stop(stop)?;
            }
            let Some(norm) = normalize_rgb(raw, ctx.gain, ctx.offset) else {
                continue;
            };
            let quad = ctx
                .warp
                .map_drop_quad((u_start + off) as f64, v_f, ctx.half_pixfrac);
            let Some((qx_min, qx_max, qy_min, qy_max)) = quad_bounds(&quad) else {
                continue;
            };
            if qx_max <= tx0_f || qx_min >= tx1_f {
                continue;
            }
            let Some((oy_start, oy_end)) = clip_index_range(qy_min, qy_max, tile.y0, tile.y1)
            else {
                continue;
            };
            for oy in oy_start..oy_end {
                let oy_f = oy as f64;
                let (strip_pts, strip_len) = clip_axis_range(&quad, 1, oy_f, oy_f + 1.0);
                if strip_len < 3 {
                    continue;
                }
                let strip = &strip_pts[..strip_len];
                let (mut sx_min, mut sx_max) = (f64::INFINITY, f64::NEG_INFINITY);
                for &[px, _] in strip {
                    sx_min = sx_min.min(px);
                    sx_max = sx_max.max(px);
                }
                let Some((ox_start, ox_end)) = clip_index_range(sx_min, sx_max, tile.x0, tile.x1)
                else {
                    continue;
                };
                let row_base = (oy - y0) * ctx.out_w;
                for ox in ox_start..ox_end {
                    let ox_f = ox as f64;
                    let overlap = if ox_f <= sx_min && sx_max <= ox_f + 1.0 {
                        polygon_area(strip)
                    } else {
                        let (cell_pts, cell_len) = clip_axis_range(strip, 0, ox_f, ox_f + 1.0);
                        polygon_area(&cell_pts[..cell_len])
                    }
                    .clamp(0.0, 1.0);
                    if overlap > MIN_OVERLAP_AREA {
                        accumulate_pixel(&mut band[row_base + ox], norm, ctx.weight * overlap);
                    }
                }
            }
        }
    }
    Ok(())
}

#[inline]
fn accumulate_pixel(slot: &mut [f32; 4], norm: [f64; 3], w_eff: f64) {
    if !w_eff.is_finite() || w_eff <= 0.0 {
        return;
    }
    let next = [
        (f64::from(slot[0]) + norm[0] * w_eff) as f32,
        (f64::from(slot[1]) + norm[1] * w_eff) as f32,
        (f64::from(slot[2]) + norm[2] * w_eff) as f32,
        (f64::from(slot[3]) + w_eff) as f32,
    ];
    if next.iter().all(|v| v.is_finite()) {
        *slot = next;
    }
}

#[inline]
fn normalize_rgb(c: [f32; 3], gain: f64, offset: [f64; 3]) -> Option<[f64; 3]> {
    if !c.iter().all(|v| v.is_finite()) {
        return None;
    }
    let out = [
        f64::from(c[0]) * gain + offset[0],
        f64::from(c[1]) * gain + offset[1],
        f64::from(c[2]) * gain + offset[2],
    ];
    out.iter().all(|v| v.is_finite()).then_some(out)
}
