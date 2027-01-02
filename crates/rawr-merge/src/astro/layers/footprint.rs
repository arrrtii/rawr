//! Bounded, edge-conservative 16-sector PSF wing footprint expansion for
//! confirmed star cores.

use super::detect::{
    DIRS_8, MAX_MEASURE_R, MeasuredStar, Plane2D, fit_ring_plane, sample_ring_luma,
};
use super::{
    MAX_STAR_RADIUS, median_slice, sample_luma_in_bounds, sample_rgb_in_bounds,
    signed_detection_luma,
};
use crate::LinearFrame;
use std::f32::consts::{FRAC_1_SQRT_2, TAU};

const COS_22_5: f32 = 0.923_879_5;
const SIN_22_5: f32 = 0.382_683_43;

/// 16 evenly spaced unit vectors starting from `+X` (angle `0`) counter-clockwise.
const DIRS_16: [[f32; 2]; 16] = [
    [1.0, 0.0],
    [COS_22_5, SIN_22_5],
    [FRAC_1_SQRT_2, FRAC_1_SQRT_2],
    [SIN_22_5, COS_22_5],
    [0.0, 1.0],
    [-SIN_22_5, COS_22_5],
    [-FRAC_1_SQRT_2, FRAC_1_SQRT_2],
    [-COS_22_5, SIN_22_5],
    [-1.0, 0.0],
    [-COS_22_5, -SIN_22_5],
    [-FRAC_1_SQRT_2, -FRAC_1_SQRT_2],
    [-SIN_22_5, -COS_22_5],
    [0.0, -1.0],
    [SIN_22_5, -COS_22_5],
    [FRAC_1_SQRT_2, -FRAC_1_SQRT_2],
    [COS_22_5, -SIN_22_5],
];

#[derive(Clone, Copy)]
pub(super) struct ExpandEnv<'a> {
    pub frame: &'a LinearFrame,
    pub luma: &'a [f32],
    pub w: usize,
    pub h: usize,
    pub noise: f32,
}

struct LocalPlanes {
    luma: Plane2D,
    rgb: [Plane2D; 3],
    active_ch: [bool; 3],
    peak_luma: f32,
    peak_max: f32,
}

struct BandSlice<'a> {
    buf: &'a mut [u8],
    top: usize,
    bottom: usize,
}

pub(super) fn expand_star(
    env: &ExpandEnv<'_>,
    star: &MeasuredStar,
    band: &mut [u8],
    top: usize,
    bottom: usize,
) {
    let Some(planes) = fit_local_planes(env, star) else {
        return;
    };
    let (sector_r, max_r) = trace_sector_radii(env, star, &planes);
    if max_r >= 0.5 {
        let mut target = BandSlice {
            buf: band,
            top,
            bottom,
        };
        stamp_footprint(env, star, &planes, &sector_r, max_r, &mut target);
    }
}

fn fit_local_planes(env: &ExpandEnv<'_>, star: &MeasuredStar) -> Option<LocalPlanes> {
    let center_rgb = sample_rgb_in_bounds(&env.frame.rgb, env.w, env.h, star.cx, star.cy)?;

    // Anchor per-channel planes right outside the theoretical Gaussian wings
    // (clamped to `max_r`) so bright HDR wings do not bias the background plane
    // and stars atop diffuse nebulae anchor tightly to the local nebula surface.
    let init_tau = (0.6 * env.noise).max(1e-5 * star.peak_ex).max(1e-7);
    let init_r_psf = star.sigma * (2.0 * (star.peak_ex / init_tau).max(1.0).ln()).sqrt();
    let r_plane = (init_r_psf.ceil() as usize)
        .clamp(5, star.max_r.min(MAX_MEASURE_R))
        .max(star.r_bg.min(star.max_r));
    let rf = r_plane as f32;

    let ring_luma = sample_ring_luma(env.luma, env.w, env.h, star.cx, star.cy, r_plane);
    let luma = fit_ring_plane(&ring_luma, rf, env.noise).unwrap_or(star.plane);
    let ring_rgb: [Option<[f32; 3]>; 8] = std::array::from_fn(|d| {
        let [ux, uy] = DIRS_8[d];
        sample_rgb_in_bounds(
            &env.frame.rgb,
            env.w,
            env.h,
            star.cx + ux * rf,
            star.cy + uy * rf,
        )
    });
    let rgb: [Plane2D; 3] = std::array::from_fn(|c| {
        let ch_ring: [Option<f32>; 8] = std::array::from_fn(|d| ring_rgb[d].map(|px| px[c]));
        fit_ring_plane(&ch_ring, rf, env.noise).unwrap_or(Plane2D {
            b0: center_rgb[c] - star.peak_ex,
            gx: 0.0,
            gy: 0.0,
        })
    });

    let peak_luma = (signed_detection_luma(center_rgb) - luma.b0).max(star.peak_ex);
    let peak_rgb = [
        (center_rgb[0] - rgb[0].b0).max(0.0),
        (center_rgb[1] - rgb[1].b0).max(0.0),
        (center_rgb[2] - rgb[2].b0).max(0.0),
    ];
    let active_ch = [
        peak_rgb[0] > 3.0 * env.noise,
        peak_rgb[1] > 3.0 * env.noise,
        peak_rgb[2] > 3.0 * env.noise,
    ];
    let peak_max = peak_rgb[0].max(peak_rgb[1]).max(peak_rgb[2]).max(peak_luma);

    Some(LocalPlanes {
        luma,
        rgb,
        active_ch,
        peak_luma,
        peak_max,
    })
}

fn trace_sector_radii(
    env: &ExpandEnv<'_>,
    star: &MeasuredStar,
    planes: &LocalPlanes,
) -> ([f32; 16], f32) {
    let tau = (0.6 * env.noise).max(1e-5 * planes.peak_max).max(1e-7);
    let r_psf = star.sigma * (2.0 * (planes.peak_max / tau).max(1.0).ln()).sqrt();
    let r_cap = (r_psf * 1.25 + 2.0)
        .ceil()
        .clamp(3.0, MAX_STAR_RADIUS as f32) as usize;
    let wing_stop = (1.2 * env.noise).max(2e-5 * planes.peak_max).max(1e-6);
    let dark_cliff = -(3.5 * env.noise + 0.08 * planes.peak_luma);
    let rise_margin = 3.0 * env.noise + 0.04 * planes.peak_max;

    let mut sector_r = [r_cap as f32; 16];
    for (s, &[ux, uy]) in DIRS_16.iter().enumerate() {
        let mut min_ex = planes.peak_max;
        let mut ray_r = r_cap;
        for r in 1..=r_cap {
            let dx = ux * r as f32;
            let dy = uy * r as f32;
            let sx = star.cx + dx;
            let sy = star.cy + dy;
            let (Some(lv), Some(rgb)) = (
                sample_luma_in_bounds(env.luma, env.w, env.h, sx, sy),
                sample_rgb_in_bounds(&env.frame.rgb, env.w, env.h, sx, sy),
            ) else {
                ray_r = r.saturating_sub(1);
                break;
            };
            let ex_l = lv - planes.luma.at(dx, dy);
            if r >= 2 && ex_l < dark_cliff {
                // Leave a clean 1 px buffer before a sharp dark cliff.
                ray_r = r.saturating_sub(2);
                break;
            }
            let mut ex = ex_l;
            for c in 0..3 {
                if planes.active_ch[c] {
                    ex = ex.max(rgb[c] - planes.rgb[c].at(dx, dy));
                }
            }
            if r >= 2 && ex > min_ex + rise_margin {
                // Stop cleanly before a bright step edge or adjacent star.
                ray_r = r.saturating_sub(2).max(1);
                break;
            }
            min_ex = min_ex.min(ex);
            if r as f32 >= (0.90 * r_psf).max(2.0) && ex <= wing_stop {
                let mut pad_r = r;
                if r < r_cap {
                    let ndx = ux * (r + 1) as f32;
                    let ndy = uy * (r + 1) as f32;
                    if let Some(nl) =
                        sample_luma_in_bounds(env.luma, env.w, env.h, star.cx + ndx, star.cy + ndy)
                    {
                        let nex = nl - planes.luma.at(ndx, ndy);
                        if nex.abs() <= 3.5 * env.noise + 0.08 * planes.peak_luma {
                            pad_r = r + 1;
                        }
                    }
                }
                ray_r = pad_r;
                break;
            }
        }
        sector_r[s] = ray_r as f32;
    }

    let mut sorted = sector_r;
    let med_r = median_slice(&mut sorted);
    let cap_r = (med_r * 1.45 + 2.0).min(MAX_STAR_RADIUS as f32);
    let mut max_r = 0.0f32;
    for r in &mut sector_r {
        *r = (*r).min(cap_r);
        max_r = max_r.max(*r);
    }
    (sector_r, max_r)
}

fn stamp_footprint(
    env: &ExpandEnv<'_>,
    star: &MeasuredStar,
    planes: &LocalPlanes,
    sector_r: &[f32; 16],
    max_r: f32,
    target: &mut BandSlice<'_>,
) {
    let bound = max_r.ceil() as usize;
    let cy_i = star.cy.round() as usize;
    let cx_i = star.cx.round() as usize;
    let y0 = cy_i.saturating_sub(bound).max(target.top);
    let y1 = (cy_i + bound + 1).min(target.bottom);
    let x0 = cx_i.saturating_sub(bound);
    let x1 = (cx_i + bound + 1).min(env.w);
    let px_cliff = -(3.5 * env.noise + 0.12 * planes.peak_luma);

    for y in y0..y1 {
        let dy = y as f32 - star.cy;
        let dst_row = &mut target.buf[(y - target.top) * env.w..][..env.w];
        let luma_row = &env.luma[y * env.w..][..env.w];
        for x in x0..x1 {
            let dx = x as f32 - star.cx;
            let dist = dx.hypot(dy);
            if dist > max_r {
                continue;
            }
            let mut angle = dy.atan2(dx);
            if angle < 0.0 {
                angle += TAU;
            }
            let pos = (angle * (16.0 / TAU)).rem_euclid(16.0);
            let s0 = (pos.floor() as usize) & 15;
            let s1 = (s0 + 1) & 15;
            let frac = pos - pos.floor();
            let r_lim = sector_r[s0] + (sector_r[s1] - sector_r[s0]) * frac;
            if dist <= r_lim {
                if dist >= 1.5 && luma_row[x] - planes.luma.at(dx, dy) < px_cliff {
                    continue;
                }
                dst_row[x] = 255;
            }
        }
    }
}
