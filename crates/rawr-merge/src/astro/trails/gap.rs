//! Directional star-trail gap reduction.
//!
//! Estimates the local chronological star-motion vector field from consecutive
//! frame indices and bridges gaps strictly along that local direction while
//! enforcing chronological progression (`frame_b > frame_a`), color similarity,
//! intrinsic brightness consistency, and sub-pixel chord alignment so parallel
//! trails, isolated stars, and recorded detail are never blurred or falsely bridged.

use super::{MIN_STAR_LUMA, TrailError, check_cancel};
use crate::rec2020_luminance;
use rayon::prelude::*;
use std::sync::atomic::AtomicBool;

/// Minimum local vector-field directional coherence required to bridge a gap.
const MIN_FLOW_COHERENCE: f32 = 0.45;
/// Minimum cosine similarity between bridge chord and local forward motion direction.
const MIN_CHORD_ALIGNMENT: f32 = 0.85;
/// Maximum perpendicular distance (in pixels) from pixel center to the `A -> B` chord.
const MAX_PERP_DISTANCE: f32 = 0.65;
/// Minimum intrinsic (unweighted) brightness ratio between gap endpoints `A` and `B`.
const MIN_BRIGHTNESS_RATIO: f32 = 0.30;
/// Minimum cosine similarity between star RGB chromaticities at `A` and `B`.
const MIN_COLOR_COSINE: f32 = 0.90;

pub(super) struct GapInputs<'a> {
    pub width: usize,
    pub height: usize,
    pub gap: f32,
    pub faded_excess: &'a [[f32; 3]],
    pub intrinsic_y: &'a [f32],
    pub trail_frame: &'a [u32],
    pub sky: &'a [u8],
}

#[derive(Clone, Copy)]
struct GapParams {
    max_span: i32,
    max_reach: i32,
    max_frame_jump: u32,
    fill_strength: f32,
}

impl GapParams {
    fn from_setting(gap: f32) -> Self {
        let max_span = (2.0 + 10.0 * gap).round().clamp(3.0, 12.0) as i32;
        let max_reach = (max_span - 1).max(2);
        let max_frame_jump = (1.0 + 5.0 * gap).round().clamp(1.0, 6.0) as u32;
        Self {
            max_span,
            max_reach,
            max_frame_jump,
            fill_strength: gap,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct FlowCell {
    vx: f32,
    vy: f32,
    weight: f32,
}

struct FlowField {
    tile: usize,
    gw: usize,
    gh: usize,
    cells: Vec<FlowCell>,
}

#[derive(Clone, Copy)]
struct Endpoint {
    x: usize,
    y: usize,
    idx: usize,
    intrinsic_y: f32,
    frame: u32,
}

/// Fills directional gaps in `out_excess` without degrading any already-recorded pixels.
pub(super) fn reduce_gaps(
    inputs: &GapInputs<'_>,
    out_excess: &mut [[f32; 3]],
    cancel: &AtomicBool,
) -> Result<(), TrailError> {
    if inputs.width < 2 && inputs.height < 2 {
        return Ok(());
    }
    let params = GapParams::from_setting(inputs.gap);
    let flow = FlowField::estimate(inputs, params, cancel)?;
    check_cancel(cancel)?;

    let w = inputs.width;
    out_excess
        .par_chunks_exact_mut(w)
        .enumerate()
        .try_for_each(|(y, dst_row)| {
            check_cancel(cancel)?;
            let row_start = y * w;
            let mask_row = if inputs.sky.is_empty() {
                None
            } else {
                Some(&inputs.sky[row_start..row_start + w])
            };

            for (x, dst) in dst_row.iter_mut().enumerate() {
                if mask_row.is_some_and(|m| m[x] == 0) {
                    continue;
                }
                let Some((dir_x, dir_y)) = flow.sample_direction(x, y) else {
                    continue;
                };
                if let Some(filled) = try_bridge_pixel(inputs, params, x, y, dir_x, dir_y, *dst) {
                    *dst = filled;
                }
            }
            Ok::<_, TrailError>(())
        })
}

impl FlowField {
    fn estimate(
        inputs: &GapInputs<'_>,
        params: GapParams,
        cancel: &AtomicBool,
    ) -> Result<Self, TrailError> {
        let tile = if inputs.width.min(inputs.height) < 128 {
            8
        } else {
            16
        };
        let gw = inputs.width.div_ceil(tile).max(1);
        let gh = inputs.height.div_ceil(tile).max(1);
        let search_r = params.max_span;
        let flow_max_df = params.max_frame_jump.min(4);

        // Compute per-tile-row votes in parallel, then merge midpoint spillover cleanly.
        let row_votes: Vec<Vec<(usize, FlowCell)>> = (0..gh)
            .into_par_iter()
            .map(|ty| {
                check_cancel(cancel)?;
                let mut local = Vec::new();
                let y_start = ty * tile;
                let y_end = (y_start + tile).min(inputs.height);

                for y in y_start..y_end {
                    let row = y * inputs.width;
                    for x in 0..inputs.width {
                        let idx = row + x;
                        let frame = inputs.trail_frame[idx];
                        if frame == 0 || inputs.intrinsic_y[idx] <= MIN_STAR_LUMA {
                            continue;
                        }
                        if !is_frame_boundary(inputs, x, y, frame) {
                            continue;
                        }
                        if let Some((dx, dy, vote_w)) =
                            find_next_frame_vector(inputs, x, y, frame, search_r, flow_max_df)
                        {
                            let dist = dx.hypot(dy);
                            if dist <= 1e-4 {
                                continue;
                            }
                            let cell = FlowCell {
                                vx: (dx / dist) * vote_w,
                                vy: (dy / dist) * vote_w,
                                weight: vote_w,
                            };
                            let tx = x / tile;
                            let cell_idx = ty * gw + tx;
                            local.push((cell_idx, cell));

                            let mid_x = (x as f32 + dx * 0.5).clamp(0.0, (inputs.width - 1) as f32)
                                as usize;
                            let mid_y = (y as f32 + dy * 0.5).clamp(0.0, (inputs.height - 1) as f32)
                                as usize;
                            let mid_idx = (mid_y / tile) * gw + (mid_x / tile);
                            if mid_idx != cell_idx {
                                local.push((mid_idx, cell));
                            }
                        }
                    }
                }
                Ok(local)
            })
            .collect::<Result<Vec<_>, TrailError>>()?;

        let mut cells = vec![FlowCell::default(); gw * gh];
        for votes in row_votes {
            for (cell_idx, vote) in votes {
                let dst = &mut cells[cell_idx];
                dst.vx += vote.vx;
                dst.vy += vote.vy;
                dst.weight += vote.weight;
            }
        }

        // Smooth and diffuse votes across neighboring tiles while keeping local
        // tile tangents crisp on tight polar arcs.
        for _ in 0..2 {
            check_cancel(cancel)?;
            cells = diffuse_cells(&cells, gw, gh);
        }

        Ok(Self {
            tile,
            gw,
            gh,
            cells,
        })
    }

    fn sample_direction(&self, x: usize, y: usize) -> Option<(f32, f32)> {
        let fx = ((x as f32 + 0.5) / self.tile as f32 - 0.5).clamp(0.0, (self.gw - 1) as f32);
        let fy = ((y as f32 + 0.5) / self.tile as f32 - 0.5).clamp(0.0, (self.gh - 1) as f32);

        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(self.gw - 1);
        let y1 = (y0 + 1).min(self.gh - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let c00 = self.cells[y0 * self.gw + x0];
        let c10 = self.cells[y0 * self.gw + x1];
        let c01 = self.cells[y1 * self.gw + x0];
        let c11 = self.cells[y1 * self.gw + x1];

        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;

        let vx = c00.vx * w00 + c10.vx * w10 + c01.vx * w01 + c11.vx * w11;
        let vy = c00.vy * w00 + c10.vy * w10 + c01.vy * w01 + c11.vy * w11;
        let weight = c00.weight * w00 + c10.weight * w10 + c01.weight * w01 + c11.weight * w11;

        if weight <= 1e-8 {
            return None;
        }
        let mag = vx.hypot(vy);
        if mag <= 1e-8 || mag / weight < MIN_FLOW_COHERENCE {
            return None;
        }
        Some((vx / mag, vy / mag))
    }
}

fn diffuse_cells(cells: &[FlowCell], gw: usize, gh: usize) -> Vec<FlowCell> {
    let mut next = vec![FlowCell::default(); gw * gh];
    for ty in 0..gh {
        let y0 = ty.saturating_sub(1);
        let y1 = (ty + 1).min(gh - 1);
        for tx in 0..gw {
            let x0 = tx.saturating_sub(1);
            let x1 = (tx + 1).min(gw - 1);
            let mut acc = FlowCell::default();
            for ny in y0..=y1 {
                for nx in x0..=x1 {
                    let k = if nx == tx && ny == ty {
                        8.0
                    } else if nx == tx || ny == ty {
                        2.0
                    } else {
                        1.0
                    };
                    let src = cells[ny * gw + nx];
                    acc.vx += src.vx * k;
                    acc.vy += src.vy * k;
                    acc.weight += src.weight * k;
                }
            }
            next[ty * gw + tx] = acc;
        }
    }
    next
}

#[inline]
fn is_frame_boundary(inputs: &GapInputs<'_>, x: usize, y: usize, frame: u32) -> bool {
    let w = inputs.width;
    let h = inputs.height;
    let y0 = y.saturating_sub(1);
    let y1 = (y + 1).min(h - 1);
    let x0 = x.saturating_sub(1);
    let x1 = (x + 1).min(w - 1);
    for ny in y0..=y1 {
        let row = ny * w;
        for nx in x0..=x1 {
            if inputs.trail_frame[row + nx] != frame {
                return true;
            }
        }
    }
    false
}

/// Finds the strongest color-consistent next-frame match around `(x, y)` by expanding
/// Chebyshev rings outward so adjacent frames take priority over distant stars.
fn find_next_frame_vector(
    inputs: &GapInputs<'_>,
    x: usize,
    y: usize,
    frame: u32,
    search_r: i32,
    max_df: u32,
) -> Option<(f32, f32, f32)> {
    let w = inputs.width as i32;
    let h = inputs.height as i32;
    let ix = x as i32;
    let iy = y as i32;
    let src_idx = y * inputs.width + x;
    let src_y = inputs.intrinsic_y[src_idx];
    let src_rgb = inputs.faded_excess[src_idx];

    let mut best_step1: Option<(f32, f32, f32)> = None;
    let mut best_multi: Option<(f32, f32, f32)> = None;

    for r in 1..=search_r {
        for dy in -r..=r {
            let ny = iy + dy;
            if ny < 0 || ny >= h {
                continue;
            }
            for dx in -r..=r {
                if dx.abs() != r && dy.abs() != r {
                    continue;
                }
                let nx = ix + dx;
                if nx < 0 || nx >= w {
                    continue;
                }
                let n_idx = (ny as usize) * inputs.width + (nx as usize);
                let nf = inputs.trail_frame[n_idx];
                if nf <= frame {
                    continue;
                }
                let df = nf - frame;
                if df > max_df {
                    continue;
                }

                let dst_y = inputs.intrinsic_y[n_idx];
                if dst_y <= MIN_STAR_LUMA {
                    continue;
                }
                let bright_ratio = src_y.min(dst_y) / src_y.max(dst_y).max(1e-12);
                if bright_ratio < MIN_BRIGHTNESS_RATIO {
                    continue;
                }
                let color_sim = color_cosine(src_rgb, inputs.faded_excess[n_idx]);
                if color_sim < MIN_COLOR_COSINE {
                    continue;
                }

                let dist2 = (dx * dx + dy * dy) as f32;
                let vote_w = src_y.min(dst_y) * color_sim * bright_ratio / (df as f32 * dist2);
                let slot = if df == 1 {
                    &mut best_step1
                } else {
                    &mut best_multi
                };
                if slot.is_none_or(|cur| vote_w > cur.2) {
                    *slot = Some((dx as f32, dy as f32, vote_w));
                }
            }
        }
        // Stop expanding as soon as an immediate `frame + 1` match is found in this ring.
        if best_step1.is_some() {
            break;
        }
    }

    best_step1.or(best_multi)
}

fn try_bridge_pixel(
    inputs: &GapInputs<'_>,
    params: GapParams,
    x: usize,
    y: usize,
    dir_x: f32,
    dir_y: f32,
    cur_rgb: [f32; 3],
) -> Option<[f32; 3]> {
    let idx = y * inputs.width + x;
    let cur_intrinsic_y = inputs.intrinsic_y[idx];
    let min_endpoint_y = cur_intrinsic_y * 1.15 + MIN_STAR_LUMA;

    let ep_a = find_endpoint(
        inputs,
        x,
        y,
        -dir_x,
        -dir_y,
        params.max_reach,
        min_endpoint_y,
    )?;
    let ep_b = find_endpoint(inputs, x, y, dir_x, dir_y, params.max_reach, min_endpoint_y)?;

    // Gate 1: Chronological frame progression (`A` strictly earlier than `B`, bounded jump).
    if ep_b.frame <= ep_a.frame || ep_b.frame - ep_a.frame > params.max_frame_jump {
        return None;
    }

    // Gate 2: Bounded bridge span along the local forward trail direction.
    let chord_x = ep_b.x as f32 - ep_a.x as f32;
    let chord_y = ep_b.y as f32 - ep_a.y as f32;
    let chord_len = chord_x.hypot(chord_y);
    if chord_len < 1.5 || chord_len > params.max_span as f32 + 0.5 {
        return None;
    }
    let cos_align = (chord_x * dir_x + chord_y * dir_y) / chord_len;
    if cos_align < MIN_CHORD_ALIGNMENT {
        return None;
    }

    // Gate 3: Pixel lies strictly inside the `A -> B` segment within sub-pixel chord width.
    let gx = x as f32 - ep_a.x as f32;
    let gy = y as f32 - ep_a.y as f32;
    let t = (gx * chord_x + gy * chord_y) / (chord_len * chord_len);
    if t <= 0.02 || t >= 0.98 {
        return None;
    }
    let d_perp = (gx * chord_y - gy * chord_x).abs() / chord_len;
    if d_perp >= MAX_PERP_DISTANCE {
        return None;
    }

    // Gate 4: Intrinsic star brightness and chromaticity consistency across the gap.
    let bright_ratio =
        ep_a.intrinsic_y.min(ep_b.intrinsic_y) / ep_a.intrinsic_y.max(ep_b.intrinsic_y).max(1e-12);
    if bright_ratio < MIN_BRIGHTNESS_RATIO {
        return None;
    }
    let rgb_a = inputs.faded_excess[ep_a.idx];
    let rgb_b = inputs.faded_excess[ep_b.idx];
    if color_cosine(rgb_a, rgb_b) < MIN_COLOR_COSINE {
        return None;
    }

    let interp = [
        rgb_a[0] + (rgb_b[0] - rgb_a[0]) * t,
        rgb_a[1] + (rgb_b[1] - rgb_a[1]) * t,
        rgb_a[2] + (rgb_b[2] - rgb_a[2]) * t,
    ];
    if rec2020_luminance(interp) <= rec2020_luminance(cur_rgb) {
        return None;
    }

    let aa = if d_perp <= 0.20 {
        1.0
    } else {
        ((MAX_PERP_DISTANCE - d_perp) / (MAX_PERP_DISTANCE - 0.20)).clamp(0.0, 1.0)
    };
    let conf = params.fill_strength * aa;
    Some([
        cur_rgb[0] + conf * (interp[0] - cur_rgb[0]).max(0.0),
        cur_rgb[1] + conf * (interp[1] - cur_rgb[1]).max(0.0),
        cur_rgb[2] + conf * (interp[2] - cur_rgb[2]).max(0.0),
    ])
}

/// Searches along ray `(step_x, step_y)` from `(x, y)` for the nearest brighter star ridge
/// within sub-pixel proximity (`perp <= MAX_PERP_DISTANCE`).
fn find_endpoint(
    inputs: &GapInputs<'_>,
    x: usize,
    y: usize,
    step_x: f32,
    step_y: f32,
    max_reach: i32,
    min_y: f32,
) -> Option<Endpoint> {
    let w = inputs.width as i32;
    let h = inputs.height as i32;
    let mut best: Option<(Endpoint, f32)> = None;
    let mut first_hit_step: Option<i32> = None;

    for step in 1..=max_reach {
        if let Some(hit) = first_hit_step
            && step > hit + 1
        {
            break;
        }
        let rx = x as f32 + step_x * step as f32;
        let ry = y as f32 + step_y * step as f32;
        if rx < -0.5 || ry < -0.5 || rx > (w - 1) as f32 + 0.5 || ry > (h - 1) as f32 + 0.5 {
            break;
        }

        let x0 = rx.floor() as i32;
        let y0 = ry.floor() as i32;
        for cy in y0..=y0 + 1 {
            if cy < 0 || cy >= h {
                continue;
            }
            for cx in x0..=x0 + 1 {
                if cx < 0 || cx >= w || (cx as usize == x && cy as usize == y) {
                    continue;
                }
                let px = cx as f32 - x as f32;
                let py = cy as f32 - y as f32;
                let along = px * step_x + py * step_y;
                if along < 0.5 {
                    continue;
                }
                let perp = (px * step_y - py * step_x).abs();
                if perp > MAX_PERP_DISTANCE {
                    continue;
                }

                let c_idx = (cy as usize) * inputs.width + (cx as usize);
                let frame = inputs.trail_frame[c_idx];
                if frame == 0 {
                    continue;
                }
                let iy = inputs.intrinsic_y[c_idx];
                if iy <= min_y {
                    continue;
                }

                if first_hit_step.is_none() {
                    first_hit_step = Some(step);
                }
                let score = iy * (1.0 - 0.5 * perp);
                if best.is_none_or(|(_, cur)| score > cur) {
                    best = Some((
                        Endpoint {
                            x: cx as usize,
                            y: cy as usize,
                            idx: c_idx,
                            intrinsic_y: iy,
                            frame,
                        },
                        score,
                    ));
                }
            }
        }
    }

    best.map(|(ep, _)| ep)
}

/// Cosine similarity of two non-negative RGB vectors. Returns `1.0` when either vector
/// has faded all the way to zero so fully-faded comet tips remain smooth.
#[inline]
fn color_cosine(a: [f32; 3], b: [f32; 3]) -> f32 {
    let na2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
    let nb2 = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
    if na2 <= 1e-14 || nb2 <= 1e-14 {
        return 1.0;
    }
    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    (dot / (na2 * nb2).sqrt()).clamp(0.0, 1.0)
}
