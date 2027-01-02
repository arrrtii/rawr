//! Proxy-scaled similarity affine transforms, bounded damped Newton-Raphson
//! inverse distortion solving, and coarse inverse-distortion lookup grids.

use super::super::stack::Warp;
use super::geometry::donor_index_range;
use super::{Error, check_stop, try_alloc_vec};
use rayon::prelude::*;
use std::sync::atomic::AtomicBool;

const MIN_DET: f64 = 1e-8;
const MAX_DET: f64 = 1e8;
const NEWTON_ITERS: usize = 8;
const NEWTON_TOL_SQ: f64 = 1e-6;

#[derive(Clone, Copy)]
pub(super) struct TileRect {
    pub(super) x0: usize,
    pub(super) x1: usize,
    pub(super) y0: usize,
    pub(super) y1: usize,
}

#[derive(Clone, Copy)]
pub(super) struct BaseAffine {
    /// Donor working coords -> 2x output edge coords: `[[m00, m01, tx], [m10, m11, ty]]`.
    pub(super) m: [[f64; 3]; 2],
    scale: [f64; 2],
    inv_scale: [f64; 2],
    ab: [f64; 2],
    dxy: [f64; 2],
    inv_det: f64,
    base_det: f64,
    orig_edge: f64,
}

impl BaseAffine {
    fn identity(w: usize, h: usize) -> Self {
        Self {
            m: [[2.0, 0.0, 1.0], [0.0, 2.0, 1.0]],
            scale: [1.0, 1.0],
            inv_scale: [1.0, 1.0],
            ab: [1.0, 0.0],
            dxy: [0.0, 0.0],
            inv_det: 1.0,
            base_det: 1.0,
            orig_edge: w.max(h) as f64,
        }
    }

    pub(super) fn from_warp(warp: Warp, w: usize, h: usize) -> Result<Self, Error> {
        let t = warp.transform;
        if warp.original.contains(&0) || ![t.a, t.b, t.dx, t.dy].into_iter().all(f32::is_finite) {
            return Err(Error::InvalidWarp);
        }
        let (a, b, dx, dy) = (
            f64::from(t.a),
            f64::from(t.b),
            f64::from(t.dx),
            f64::from(t.dy),
        );
        let base_det = a * a + b * b;
        if !base_det.is_finite() || !(MIN_DET..=MAX_DET).contains(&base_det) {
            return Err(Error::InvalidWarp);
        }
        let inv_det = 1.0 / base_det;
        let (orig_w, orig_h) = (f64::from(warp.original[0]), f64::from(warp.original[1]));
        let (sx, sy) = (orig_w / w as f64, orig_h / h as f64);
        let (inv_sx, inv_sy) = (w as f64 / orig_w, h as f64 / orig_h);
        let (c_u, c_v) = (0.5 * (sx - 1.0) - dx, 0.5 * (sy - 1.0) - dy);
        let m = [
            [
                2.0 * a * inv_det,
                2.0 * b * inv_det * (sy * inv_sx),
                2.0 * inv_sx * (inv_det * (a * c_u + b * c_v) + 0.5),
            ],
            [
                -2.0 * b * inv_det * (sx * inv_sy),
                2.0 * a * inv_det,
                2.0 * inv_sy * (inv_det * (-b * c_u + a * c_v) + 0.5),
            ],
        ];
        if !m.iter().flatten().all(|v| v.is_finite()) {
            return Err(Error::InvalidWarp);
        }
        Ok(Self {
            m,
            scale: [sx, sy],
            inv_scale: [inv_sx, inv_sy],
            ab: [a, b],
            dxy: [dx, dy],
            inv_det,
            base_det,
            orig_edge: orig_w.max(orig_h),
        })
    }

    #[inline]
    fn is_axis_aligned(&self) -> bool {
        self.m[0][1] == 0.0 && self.m[1][0] == 0.0
    }

    #[inline]
    pub(super) fn base_inv_orig(&self, u_orig: f64, v_orig: f64) -> [f64; 2] {
        let (rx, ry) = (u_orig - self.dxy[0], v_orig - self.dxy[1]);
        [
            (self.ab[0] * rx + self.ab[1] * ry) * self.inv_det,
            (-self.ab[1] * rx + self.ab[0] * ry) * self.inv_det,
        ]
    }

    #[inline]
    fn donor_to_out_base(&self, u: f64, v: f64) -> [f64; 2] {
        [
            self.m[0][0] * u + self.m[0][1] * v + self.m[0][2],
            self.m[1][0] * u + self.m[1][1] * v + self.m[1][2],
        ]
    }
}

struct InverseDistortionGrid {
    inv_step: f64,
    cells_x: usize,
    cells_y: usize,
    gw: usize,
    residuals: Vec<[f64; 2]>,
}

impl InverseDistortionGrid {
    fn build(
        warp: Warp,
        affine: &BaseAffine,
        w: usize,
        h: usize,
        stop: &AtomicBool,
    ) -> Result<Self, Error> {
        let max_edge = w.max(h);
        let step = match max_edge {
            ..=64 => 1,
            65..=256 => 2,
            257..=1024 => 4,
            _ => 8.max(max_edge.div_ceil(4096)),
        };
        let (cells_x, cells_y) = ((w + 1).div_ceil(step), (h + 1).div_ceil(step));
        let (gw, gh) = (cells_x + 1, cells_y + 1);
        let total = gw.checked_mul(gh).ok_or(Error::InvalidDimensions {
            width: w as u32,
            height: h as u32,
        })?;
        let mut residuals = try_alloc_vec(total, [0.0f64; 2])?;

        residuals
            .par_chunks_mut(gw)
            .enumerate()
            .try_for_each(|(gy, row)| {
                check_stop(stop)?;
                let v_orig = (-1.0 + (gy * step) as f64 + 0.5) * affine.scale[1] - 0.5;
                for (gx, dst) in row.iter_mut().enumerate() {
                    let u_orig = (-1.0 + (gx * step) as f64 + 0.5) * affine.scale[0] - 0.5;
                    let [x0, y0] = affine.base_inv_orig(u_orig, v_orig);
                    let [x, y] = invert_warp_point(warp, affine, u_orig, v_orig);
                    *dst = [
                        2.0 * (x - x0) * affine.inv_scale[0],
                        2.0 * (y - y0) * affine.inv_scale[1],
                    ];
                }
                Ok(())
            })?;

        Ok(Self {
            inv_step: 1.0 / step as f64,
            cells_x,
            cells_y,
            gw,
            residuals,
        })
    }

    #[inline]
    fn sample(&self, u: f64, v: f64) -> [f64; 2] {
        let fx = ((u + 1.0) * self.inv_step).clamp(0.0, self.cells_x as f64);
        let fy = ((v + 1.0) * self.inv_step).clamp(0.0, self.cells_y as f64);
        let gx0 = (fx.floor() as usize).min(self.cells_x - 1);
        let gy0 = (fy.floor() as usize).min(self.cells_y - 1);
        let (tx, ty) = (fx - gx0 as f64, fy - gy0 as f64);
        let i00 = gy0 * self.gw + gx0;
        let i01 = i00 + self.gw;
        let (r00, r10) = (self.residuals[i00], self.residuals[i00 + 1]);
        let (r01, r11) = (self.residuals[i01], self.residuals[i01 + 1]);
        let (w00, w10) = ((1.0 - tx) * (1.0 - ty), tx * (1.0 - ty));
        let (w01, w11) = ((1.0 - tx) * ty, tx * ty);
        [
            r00[0] * w00 + r10[0] * w10 + r01[0] * w01 + r11[0] * w11,
            r00[1] * w00 + r10[1] * w10 + r01[1] * w01 + r11[1] * w11,
        ]
    }
}

/// Solves `warp.map(x, y) == [u_orig, v_orig]` via damped Newton-Raphson with
/// bounded single steps, bounded total correction relative to the base
/// similarity inverse, and monotone residual backtracking.
pub(super) fn invert_warp_point(
    warp: Warp,
    affine: &BaseAffine,
    u_orig: f64,
    v_orig: f64,
) -> [f64; 2] {
    let [x0, y0] = affine.base_inv_orig(u_orig, v_orig);
    if warp.distortion.is_none() {
        return [x0, y0];
    }
    let [fx0, fy0] = warp.map(x0 as f32, y0 as f32);
    if !fx0.is_finite() || !fy0.is_finite() {
        return [x0, y0];
    }

    let (mut x, mut y) = (x0, y0);
    let (mut rx, mut ry) = (u_orig - f64::from(fx0), v_orig - f64::from(fy0));
    let mut err2 = rx * rx + ry * ry;
    if err2 <= NEWTON_TOL_SQ {
        return [x, y];
    }

    let h = (affine.orig_edge * 0.001).clamp(0.125, 1.0);
    let inv_2h = 0.5 / h;
    let max_step = (affine.orig_edge * 0.10).max(4.0);
    let max_total_cap = (affine.orig_edge * 0.50).max(4.0);
    let max_total = (affine.orig_edge * 0.20 / affine.base_det.sqrt()).clamp(4.0, max_total_cap);
    let (min_j_det, max_j_det) = (0.20 * affine.base_det, 5.0 * affine.base_det);

    for _ in 0..NEWTON_ITERS {
        let [fxp, fyp] = warp.map((x + h) as f32, y as f32);
        let [fxm, fym] = warp.map((x - h) as f32, y as f32);
        let [gxp, gyp] = warp.map(x as f32, (y + h) as f32);
        let [gxm, gym] = warp.map(x as f32, (y - h) as f32);
        if ![fxp, fyp, fxm, fym, gxp, gyp, gxm, gym]
            .into_iter()
            .all(f32::is_finite)
        {
            break;
        }
        let j00 = (f64::from(fxp) - f64::from(fxm)) * inv_2h;
        let j10 = (f64::from(fyp) - f64::from(fym)) * inv_2h;
        let j01 = (f64::from(gxp) - f64::from(gxm)) * inv_2h;
        let j11 = (f64::from(gyp) - f64::from(gym)) * inv_2h;
        let j_det = j00 * j11 - j01 * j10;
        let (mut sx, mut sy) = if j_det.is_finite() && (min_j_det..=max_j_det).contains(&j_det) {
            (
                (j11 * rx - j01 * ry) / j_det,
                (-j10 * rx + j00 * ry) / j_det,
            )
        } else {
            (
                (affine.ab[0] * rx + affine.ab[1] * ry) * affine.inv_det,
                (-affine.ab[1] * rx + affine.ab[0] * ry) * affine.inv_det,
            )
        };
        if !sx.is_finite() || !sy.is_finite() {
            break;
        }
        let step_len = sx.hypot(sy);
        if step_len > max_step {
            let s = max_step / step_len;
            sx *= s;
            sy *= s;
        }

        let mut improved = false;
        let mut alpha = 1.0;
        for _ in 0..4 {
            let (mut nx, mut ny) = (x + alpha * sx, y + alpha * sy);
            let (dx_tot, dy_tot) = (nx - x0, ny - y0);
            let tot_len = dx_tot.hypot(dy_tot);
            if tot_len > max_total {
                let s = max_total / tot_len;
                nx = x0 + dx_tot * s;
                ny = y0 + dy_tot * s;
            }
            let [nfx, nfy] = warp.map(nx as f32, ny as f32);
            if nfx.is_finite() && nfy.is_finite() {
                let (nrx, nry) = (u_orig - f64::from(nfx), v_orig - f64::from(nfy));
                let nerr2 = nrx * nrx + nry * nry;
                if nerr2 < err2 {
                    (x, y, rx, ry, err2) = (nx, ny, nrx, nry, nerr2);
                    improved = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if !improved || err2 <= NEWTON_TOL_SQ {
            break;
        }
    }
    [x, y]
}

pub(super) struct FrameWarp {
    raw: Option<Warp>,
    pub(super) affine: BaseAffine,
    inv_grid: Option<InverseDistortionGrid>,
}

impl FrameWarp {
    pub(super) fn prepare(
        warp: Option<Warp>,
        w: usize,
        h: usize,
        stop: &AtomicBool,
    ) -> Result<Self, Error> {
        let Some(raw) = warp else {
            return Ok(Self {
                raw: None,
                affine: BaseAffine::identity(w, h),
                inv_grid: None,
            });
        };
        let affine = BaseAffine::from_warp(raw, w, h)?;
        let inv_grid = if let Some(model) = raw.distortion {
            let (mx, my) = ((raw.original[0] - 1) as f32, (raw.original[1] - 1) as f32);
            for [px, py] in [
                [0.0, 0.0],
                [mx, 0.0],
                [0.0, my],
                [mx, my],
                [0.5 * mx, 0.5 * my],
            ] {
                let [ux, vy] = model.map(px, py);
                if !ux.is_finite() || !vy.is_finite() {
                    return Err(Error::InvalidWarp);
                }
            }
            Some(InverseDistortionGrid::build(raw, &affine, w, h, stop)?)
        } else {
            None
        };
        Ok(Self {
            raw: Some(raw),
            affine,
            inv_grid,
        })
    }

    #[inline]
    pub(super) fn is_axis_aligned(&self) -> bool {
        self.inv_grid.is_none() && self.affine.is_axis_aligned()
    }

    #[inline]
    fn out_to_donor_forward(&self, ox: f64, oy: f64) -> [f64; 2] {
        let Some(raw) = self.raw else {
            return [0.5 * ox - 0.5, 0.5 * oy - 0.5];
        };
        let a = &self.affine;
        let (x_orig, y_orig) = (0.5 * ox * a.scale[0] - 0.5, 0.5 * oy * a.scale[1] - 0.5);
        let [u_orig, v_orig] = if raw.distortion.is_some() {
            let [u, v] = raw.map(x_orig as f32, y_orig as f32);
            [f64::from(u), f64::from(v)]
        } else {
            [
                a.ab[0] * x_orig - a.ab[1] * y_orig + a.dxy[0],
                a.ab[1] * x_orig + a.ab[0] * y_orig + a.dxy[1],
            ]
        };
        [
            (u_orig + 0.5) * a.inv_scale[0] - 0.5,
            (v_orig + 0.5) * a.inv_scale[1] - 0.5,
        ]
    }

    pub(super) fn donor_range_for_tile(
        &self,
        tile: TileRect,
        hp: f64,
        w: usize,
        h: usize,
    ) -> Option<([usize; 2], [usize; 2])> {
        let steps = if self.inv_grid.is_some() {
            4usize
        } else {
            1usize
        };
        let inv_steps = 1.0 / steps as f64;
        let (mut u_min, mut u_max) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut v_min, mut v_max) = (f64::INFINITY, f64::NEG_INFINITY);
        let mut any_finite = false;

        for gy in 0..=steps {
            let oy = tile.y0 as f64 + (gy as f64 * inv_steps) * (tile.y1 - tile.y0) as f64;
            for gx in 0..=steps {
                let ox = tile.x0 as f64 + (gx as f64 * inv_steps) * (tile.x1 - tile.x0) as f64;
                let [u, v] = self.out_to_donor_forward(ox, oy);
                if u.is_finite() && v.is_finite() {
                    u_min = u_min.min(u);
                    u_max = u_max.max(u);
                    v_min = v_min.min(v);
                    v_max = v_max.max(v);
                    any_finite = true;
                }
            }
        }
        if !any_finite {
            return None;
        }
        let pad = if self.inv_grid.is_some() {
            hp + (2.0 * self.affine.base_det.sqrt().max(1.0)).min(64.0)
        } else {
            hp
        };
        let (u0, u1) = donor_index_range(u_min, u_max, pad, w)?;
        let (v0, v1) = donor_index_range(v_min, v_max, pad, h)?;
        Some(([u0, u1], [v0, v1]))
    }

    #[inline]
    pub(super) fn map_drop_quad(&self, u: f64, v: f64, hp: f64) -> [[f64; 2]; 4] {
        let a = &self.affine;
        if let Some(grid) = &self.inv_grid {
            [
                [u - hp, v - hp],
                [u + hp, v - hp],
                [u + hp, v + hp],
                [u - hp, v + hp],
            ]
            .map(|[cu, cv]| {
                let [bx, by] = a.donor_to_out_base(cu, cv);
                let [rx, ry] = grid.sample(cu, cv);
                [bx + rx, by + ry]
            })
        } else {
            let [cx, cy] = a.donor_to_out_base(u, v);
            let (dux, duy) = (a.m[0][0] * hp, a.m[1][0] * hp);
            let (dvx, dvy) = (a.m[0][1] * hp, a.m[1][1] * hp);
            [
                [cx - dux - dvx, cy - duy - dvy],
                [cx + dux - dvx, cy + duy - dvy],
                [cx + dux + dvx, cy + duy + dvy],
                [cx - dux + dvx, cy - duy + dvy],
            ]
        }
    }
}
