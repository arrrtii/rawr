//! Evaluators for manufacturer-embedded RAW lens correction metadata.
//!
//! Supports:
//! - Adobe DNG `OpcodeList3`: `WarpRectilinear`, `WarpRectilinear2`, `WarpFisheye`,
//!   `FixVignetteRadial`
//! - Adobe DNG `OpcodeList2`: `GainMap` (2D non-radial sensor shading grid)
//! - Sony `.ARW` 16-knot radial tables (`0x7031–0x7037`)
//! - Fujifilm `.RAF` `FujiIFD` radial knot tables (`0xf00b`, `0xf00f`, `0xf010`)
//! - Panasonic `.RW2` `0x0119` distortion polynomial
//! - Olympus / OM System `.ORF` distortion & CA polynomials

use crate::field::{OpticsField, compute_auto_scale};
use rawr_core::{
    DngFixVignetteRadial, DngGainMap, DngWarpRectilinearPlane, EmbeddedOpticsData,
    FujiEmbeddedOptics, OlympusEmbeddedOptics, OpticsSettings, PanasonicEmbeddedOptics,
    SonyEmbeddedOptics,
};

/// Evaluates embedded manufacturer RAW optical metadata into a unified `128 × 128` GPU field.
pub fn bake_embedded_field(
    embedded: &EmbeddedOpticsData,
    width: u32,
    height: u32,
    settings: &OpticsSettings,
) -> OpticsField {
    if embedded.is_empty() || width == 0 || height == 0 {
        return OpticsField::identity();
    }

    let w = width.max(2) as f64;
    let h = height.max(2) as f64;

    let do_dist = settings.correct_distortion && embedded.has_distortion();
    let do_tca = settings.correct_tca && embedded.has_tca();
    let do_vig = settings.correct_vignette && embedded.has_vignette();

    if !do_dist && !do_tca && !do_vig {
        return OpticsField::identity();
    }

    // Green-channel (luminance) geometric warp before auto-scale.
    let warp_green = |u: f64, v: f64| -> [f64; 2] {
        if !do_dist {
            return [u, v];
        }
        if let Some(dng) = &embedded.dng_warp_rectilinear {
            return match dng_plane_for_channel(&dng.planes, 1) {
                Some(plane) => eval_dng_rectilinear(u, v, w, h, dng.center, dng.reciprocal, plane),
                None => [u, v],
            };
        }
        if let Some(fish) = &embedded.dng_warp_fisheye {
            let coeffs = dng_fisheye_plane(&fish.planes, 1);
            return eval_dng_fisheye(u, v, w, h, fish.center, coeffs);
        }
        if let Some(sony) = &embedded.sony
            && let Some(knots) = &sony.distortion_knots
        {
            return eval_sony_radial_warp(u, v, w, h, knots, 16384.0);
        }
        if let Some(fuji) = &embedded.fuji
            && let Some(knots) = &fuji.distortion_knots
        {
            return eval_fuji_distortion(u, v, w, h, knots);
        }
        if let Some(pana) = &embedded.panasonic {
            return eval_panasonic_distortion(u, v, w, h, pana);
        }
        if let Some(oly) = &embedded.olympus
            && let Some(dist) = oly.distortion
        {
            return eval_olympus_distortion(u, v, w, h, dist);
        }
        [u, v]
    };

    let auto_scale = if settings.auto_scale && do_dist {
        compute_auto_scale(warp_green)
    } else {
        1.0
    };
    let inv_scale = 1.0 / auto_scale;

    OpticsField::bake(|u, v| {
        let su = 0.5 + (u - 0.5) * inv_scale;
        let sv = 0.5 + (v - 0.5) * inv_scale;

        let g_uv = warp_green(su, sv);
        let (r_uv, b_uv) = eval_embedded_rb(embedded, su, sv, g_uv, w, h, do_dist, do_tca);

        let vig = if do_vig {
            eval_embedded_vignette(embedded, g_uv[0], g_uv[1], w, h)
        } else {
            1.0
        };

        (r_uv, g_uv, b_uv, vig)
    })
}

#[allow(clippy::too_many_arguments)]
fn eval_embedded_rb(
    embedded: &EmbeddedOpticsData,
    su: f64,
    sv: f64,
    g_uv: [f64; 2],
    w: f64,
    h: f64,
    do_dist: bool,
    do_tca: bool,
) -> ([f64; 2], [f64; 2]) {
    if !do_tca {
        return (g_uv, g_uv);
    }

    // DNG multi-plane WarpRectilinear / WarpFisheye encode both distortion and TCA per plane.
    if let Some(dng) = &embedded.dng_warp_rectilinear
        && dng.planes.len() >= 3
    {
        if do_dist {
            let r = eval_dng_rectilinear(su, sv, w, h, dng.center, dng.reciprocal, &dng.planes[0]);
            let b = eval_dng_rectilinear(su, sv, w, h, dng.center, dng.reciprocal, &dng.planes[2]);
            return (r, b);
        }
        // TCA-only: apply relative R-vs-G and B-vs-G offset on undistorted coordinates.
        let r_full = eval_dng_rectilinear(su, sv, w, h, dng.center, dng.reciprocal, &dng.planes[0]);
        let g_full = eval_dng_rectilinear(su, sv, w, h, dng.center, dng.reciprocal, &dng.planes[1]);
        let b_full = eval_dng_rectilinear(su, sv, w, h, dng.center, dng.reciprocal, &dng.planes[2]);
        return (
            [su + (r_full[0] - g_full[0]), sv + (r_full[1] - g_full[1])],
            [su + (b_full[0] - g_full[0]), sv + (b_full[1] - g_full[1])],
        );
    }

    if let Some(fish) = &embedded.dng_warp_fisheye
        && fish.planes.len() >= 3
    {
        if do_dist {
            let r = eval_dng_fisheye(su, sv, w, h, fish.center, fish.planes[0]);
            let b = eval_dng_fisheye(su, sv, w, h, fish.center, fish.planes[2]);
            return (r, b);
        }
        let r_full = eval_dng_fisheye(su, sv, w, h, fish.center, fish.planes[0]);
        let g_full = eval_dng_fisheye(su, sv, w, h, fish.center, fish.planes[1]);
        let b_full = eval_dng_fisheye(su, sv, w, h, fish.center, fish.planes[2]);
        return (
            [su + (r_full[0] - g_full[0]), sv + (r_full[1] - g_full[1])],
            [su + (b_full[0] - g_full[0]), sv + (b_full[1] - g_full[1])],
        );
    }

    // Sony 16-knot CA tables (applied relative to green distorted coordinates).
    if let Some(sony) = &embedded.sony {
        let r = sony
            .ca_red_knots
            .as_deref()
            .map(|k| eval_sony_radial_warp(g_uv[0], g_uv[1], w, h, k, 32768.0))
            .unwrap_or(g_uv);
        let b = sony
            .ca_blue_knots
            .as_deref()
            .map(|k| eval_sony_radial_warp(g_uv[0], g_uv[1], w, h, k, 32768.0))
            .unwrap_or(g_uv);
        return (r, b);
    }

    // Fujifilm RAF CA knots.
    if let Some(fuji) = &embedded.fuji
        && let Some(knots) = &fuji.ca_knots
    {
        return eval_fuji_ca(g_uv[0], g_uv[1], w, h, knots);
    }

    // Olympus ORF lateral CA polynomials.
    if let Some(oly) = &embedded.olympus {
        return eval_olympus_ca(g_uv[0], g_uv[1], w, h, oly);
    }

    (g_uv, g_uv)
}

fn eval_embedded_vignette(
    embedded: &EmbeddedOpticsData,
    u_src: f64,
    v_src: f64,
    w: f64,
    h: f64,
) -> f64 {
    let mut gain = 1.0_f64;

    if let Some(vig) = &embedded.dng_vignette_radial {
        gain *= eval_dng_vignette_radial(u_src, v_src, w, h, vig);
    }
    if let Some(gm) = &embedded.dng_gain_map {
        gain *= eval_dng_gain_map(u_src, v_src, gm);
    }
    if let Some(sony) = &embedded.sony
        && let Some(knots) = &sony.vignette_knots
    {
        gain *= eval_sony_vignette(u_src, v_src, w, h, knots);
    }
    if let Some(fuji) = &embedded.fuji
        && let Some(knots) = &fuji.vignette_knots
    {
        gain *= eval_fuji_vignette(u_src, v_src, w, h, knots);
    }

    gain.clamp(0.25, 4.0)
}

fn dng_plane_for_channel(
    planes: &[DngWarpRectilinearPlane],
    ch: usize,
) -> Option<&DngWarpRectilinearPlane> {
    planes.get(ch).or_else(|| planes.first())
}

fn dng_fisheye_plane(planes: &[[f64; 4]], ch: usize) -> [f64; 4] {
    planes
        .get(ch)
        .or_else(|| planes.first())
        .copied()
        .unwrap_or([1.0, 0.0, 0.0, 0.0])
}

/// DNG Spec 1.4/1.6 `WarpRectilinear` / `WarpRectilinear2` evaluation.
fn eval_dng_rectilinear(
    u: f64,
    v: f64,
    w: f64,
    h: f64,
    center: [f64; 2],
    reciprocal: bool,
    plane: &DngWarpRectilinearPlane,
) -> [f64; 2] {
    let cx = center[0] * w;
    let cy = center[1] * h;
    let mx = center[0].max(1.0 - center[0]) * w;
    let my = center[1].max(1.0 - center[1]) * h;
    let m = mx.hypot(my).max(1.0);

    let dx = (u * w - cx) / m;
    let dy = (v * h - cy) / m;
    let r2 = dx * dx + dy * dy;

    let poly = if let Some(kr_all) = &plane.kr_all {
        let r = r2.sqrt();
        let mut p = 0.0_f64;
        let mut rp = 1.0_f64;
        for &c in kr_all {
            p += c * rp;
            rp *= r;
        }
        p
    } else {
        let r4 = r2 * r2;
        let r6 = r4 * r2;
        let r8 = r4 * r4;
        let r10 = r8 * r2;
        let kr = &plane.kr;
        kr[0] + kr[1] * r2 + kr[2] * r4 + kr[3] * r6 + kr[4] * r8 + kr[5] * r10
    };

    let f = if reciprocal && poly.abs() > 1e-6 {
        1.0 / poly
    } else {
        poly
    };
    let dx_r = dx * f;
    let dy_r = dy * f;

    let kt0 = plane.kt[0];
    let kt1 = plane.kt[1];
    let dx_t = kt0 * (2.0 * dx * dy) + kt1 * (r2 + 2.0 * dx * dx);
    let dy_t = kt1 * (2.0 * dx * dy) + kt0 * (r2 + 2.0 * dy * dy);

    let px = cx + m * (dx_r + dx_t);
    let py = cy + m * (dy_r + dy_t);
    [px / w, py / h]
}

/// DNG Spec `WarpFisheye` evaluation.
fn eval_dng_fisheye(u: f64, v: f64, w: f64, h: f64, center: [f64; 2], k: [f64; 4]) -> [f64; 2] {
    let cx = center[0] * w;
    let cy = center[1] * h;
    let mx = center[0].max(1.0 - center[0]) * w;
    let my = center[1].max(1.0 - center[1]) * h;
    let m = mx.hypot(my).max(1.0);

    let dx = (u * w - cx) / m;
    let dy = (v * h - cy) / m;
    let r = dx.hypot(dy);
    let scale = if r < 1e-9 {
        k[0]
    } else {
        let t = r.atan();
        let t2 = t * t;
        let t_d = t * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3])));
        t_d / r
    };

    [(cx + m * dx * scale) / w, (cy + m * dy * scale) / h]
}

/// DNG Spec `FixVignetteRadial` evaluation.
fn eval_dng_vignette_radial(u: f64, v: f64, w: f64, h: f64, vig: &DngFixVignetteRadial) -> f64 {
    let cx = vig.center[0] * w;
    let cy = vig.center[1] * h;
    let mx = vig.center[0].max(1.0 - vig.center[0]) * w;
    let my = vig.center[1].max(1.0 - vig.center[1]) * h;
    let m2 = (mx * mx + my * my).max(1.0);

    let dx = u * w - cx;
    let dy = v * h - cy;
    let r2 = (dx * dx + dy * dy) / m2;
    let r4 = r2 * r2;
    let r6 = r4 * r2;
    let r8 = r4 * r4;
    let r10 = r8 * r2;

    1.0 + vig.k[0] * r2 + vig.k[1] * r4 + vig.k[2] * r6 + vig.k[3] * r8 + vig.k[4] * r10
}

/// DNG Spec `GainMap` 2D bilinear shading grid evaluation.
fn eval_dng_gain_map(u: f64, v: f64, gm: &DngGainMap) -> f64 {
    let Some(expected_len) = (gm.cols as usize).checked_mul(gm.rows as usize) else {
        return 1.0;
    };
    if gm.cols == 0 || gm.rows == 0 || gm.gains.len() < expected_len {
        return 1.0;
    }
    let [top, left, bottom, right] = gm.region;
    let rw = (right - left).max(1e-5) as f64;
    let rh = (bottom - top).max(1e-5) as f64;
    let gu = ((u - left as f64) / rw).clamp(0.0, 1.0);
    let gv = ((v - top as f64) / rh).clamp(0.0, 1.0);

    let fx = gu * (gm.cols.saturating_sub(1)) as f64;
    let fy = gv * (gm.rows.saturating_sub(1)) as f64;
    let x0 = (fx.floor() as u32).min(gm.cols - 1);
    let y0 = (fy.floor() as u32).min(gm.rows - 1);
    let x1 = (x0 + 1).min(gm.cols - 1);
    let y1 = (y0 + 1).min(gm.rows - 1);
    let tx = fx - x0 as f64;
    let ty = fy - y0 as f64;

    let cols = gm.cols as usize;
    let at = |x: u32, y: u32| -> f64 { gm.gains[(y as usize) * cols + (x as usize)] as f64 };
    let top_v = at(x0, y0) * (1.0 - tx) + at(x1, y0) * tx;
    let bot_v = at(x0, y1) * (1.0 - tx) + at(x1, y1) * tx;
    top_v * (1.0 - ty) + bot_v * ty
}

/// Evaluates uniformly-spaced 1D radial knots over `r ∈ [0, 1]` (half-diagonal).
fn interp_uniform_knots(knots: &[f32], r_norm: f64) -> f64 {
    if knots.is_empty() {
        return 0.0;
    }
    if knots.len() == 1 {
        return knots[0] as f64;
    }
    let pos = (r_norm.clamp(0.0, 1.0)) * (knots.len() - 1) as f64;
    let i0 = (pos.floor() as usize).min(knots.len() - 2);
    let t = pos - i0 as f64;
    knots[i0] as f64 * (1.0 - t) + knots[i0 + 1] as f64 * t
}

/// Evaluates explicit `(r_norm, value)` knot pairs sorted by `r_norm`.
fn interp_xy_knots(knots: &[[f32; 2]], r_norm: f64) -> f64 {
    if knots.is_empty() {
        return 0.0;
    }
    let r = r_norm.clamp(0.0, 1.25);
    if r <= knots[0][0] as f64 {
        // Interpolate smoothly from 0 at center when the first knot is at r > 0.
        let r0 = knots[0][0] as f64;
        if r0 > 1e-5 {
            return knots[0][1] as f64 * (r / r0);
        }
        return knots[0][1] as f64;
    }
    for win in knots.windows(2) {
        let r0 = win[0][0] as f64;
        let r1 = win[1][0] as f64;
        if r <= r1 {
            let span = (r1 - r0).max(1e-6);
            let t = ((r - r0) / span).clamp(0.0, 1.0);
            return win[0][1] as f64 * (1.0 - t) + win[1][1] as f64 * t;
        }
    }
    knots.last().map(|k| k[1] as f64).unwrap_or(0.0)
}

fn eval_sony_radial_warp(u: f64, v: f64, w: f64, h: f64, knots: &[f32], divisor: f64) -> [f64; 2] {
    let dx = (u - 0.5) * w;
    let dy = (v - 0.5) * h;
    let half_diag = (0.5 * w).hypot(0.5 * h).max(1.0);
    let r_norm = dx.hypot(dy) / half_diag;
    let val = interp_uniform_knots(knots, r_norm);
    let scale = 1.0 + val / divisor;
    [0.5 + (dx * scale) / w, 0.5 + (dy * scale) / h]
}

fn eval_sony_vignette(u: f64, v: f64, w: f64, h: f64, knots: &[f32]) -> f64 {
    let dx = (u - 0.5) * w;
    let dy = (v - 0.5) * h;
    let half_diag = (0.5 * w).hypot(0.5 * h).max(1.0);
    let r_norm = dx.hypot(dy) / half_diag;
    let val = interp_uniform_knots(knots, r_norm);
    // Sony ARW `0x7032` encoding: relative brightness factor `2^((1 + v/16384)^2 - 1)`
    let t = 1.0 + val / 16384.0;
    2.0_f64.powf(t * t - 1.0)
}

fn eval_fuji_distortion(u: f64, v: f64, w: f64, h: f64, knots: &[[f32; 2]]) -> [f64; 2] {
    let dx = (u - 0.5) * w;
    let dy = (v - 0.5) * h;
    let half_diag = (0.5 * w).hypot(0.5 * h).max(1.0);
    let r_norm = dx.hypot(dy) / half_diag;
    let pct = interp_xy_knots(knots, r_norm);
    let scale = 1.0 + pct / 100.0;
    [0.5 + (dx * scale) / w, 0.5 + (dy * scale) / h]
}

fn eval_fuji_ca(u: f64, v: f64, w: f64, h: f64, knots: &[[f32; 3]]) -> ([f64; 2], [f64; 2]) {
    let (Some(first), Some(last)) = (knots.first(), knots.last()) else {
        return ([u, v], [u, v]);
    };
    let dx = (u - 0.5) * w;
    let dy = (v - 0.5) * h;
    let half_diag = (0.5 * w).hypot(0.5 * h).max(1.0);
    let r = (dx.hypot(dy) / half_diag).clamp(0.0, 1.25);

    let (sr, sb) = if r <= first[0] as f64 {
        let t = if first[0] > 1e-5 {
            r / first[0] as f64
        } else {
            1.0
        };
        (first[1] as f64 * t, first[2] as f64 * t)
    } else {
        let mut out = (last[1] as f64, last[2] as f64);
        for win in knots.windows(2) {
            let r0 = win[0][0] as f64;
            let r1 = win[1][0] as f64;
            if r <= r1 {
                let t = ((r - r0) / (r1 - r0).max(1e-6)).clamp(0.0, 1.0);
                out = (
                    win[0][1] as f64 * (1.0 - t) + win[1][1] as f64 * t,
                    win[0][2] as f64 * (1.0 - t) + win[1][2] as f64 * t,
                );
                break;
            }
        }
        out
    };

    let scale_r = 1.0 + sr;
    let scale_b = 1.0 + sb;
    (
        [0.5 + (dx * scale_r) / w, 0.5 + (dy * scale_r) / h],
        [0.5 + (dx * scale_b) / w, 0.5 + (dy * scale_b) / h],
    )
}

fn eval_fuji_vignette(u: f64, v: f64, w: f64, h: f64, knots: &[[f32; 2]]) -> f64 {
    let (Some(first), Some(last)) = (knots.first(), knots.last()) else {
        return 1.0;
    };
    let dx = (u - 0.5) * w;
    let dy = (v - 0.5) * h;
    let half_diag = (0.5 * w).hypot(0.5 * h).max(1.0);
    let r = (dx.hypot(dy) / half_diag).clamp(0.0, 1.25);

    // At center (r = 0), transmission is 100%; interpolate smoothly to first knot.
    let pct = if r <= first[0] as f64 {
        let r0 = first[0] as f64;
        if r0 > 1e-5 {
            100.0 + (first[1] as f64 - 100.0) * (r / r0)
        } else {
            first[1] as f64
        }
    } else {
        let mut out = last[1] as f64;
        for win in knots.windows(2) {
            let r0 = win[0][0] as f64;
            let r1 = win[1][0] as f64;
            if r <= r1 {
                let t = ((r - r0) / (r1 - r0).max(1e-6)).clamp(0.0, 1.0);
                out = win[0][1] as f64 * (1.0 - t) + win[1][1] as f64 * t;
                break;
            }
        }
        out
    };

    if pct > 10.0 { 100.0 / pct } else { 1.0 }
}

/// Panasonic `.RW2` tag `0x0119` rational radial distortion formula:
/// `r_src = r * (1 + a*r^2 + b*r^4 + c*r^6) / scale`, normalized to half-diagonal.
fn eval_panasonic_distortion(
    u: f64,
    v: f64,
    w: f64,
    h: f64,
    p: &PanasonicEmbeddedOptics,
) -> [f64; 2] {
    let dx = (u - 0.5) * w;
    let dy = (v - 0.5) * h;
    let half_diag = (0.5 * w).hypot(0.5 * h).max(1.0);
    let r2 = (dx * dx + dy * dy) / (half_diag * half_diag);
    let r4 = r2 * r2;
    let r6 = r4 * r2;
    let denom = (p.scale as f64).max(0.25);
    let factor = (1.0 + p.a as f64 * r2 + p.b as f64 * r4 + p.c as f64 * r6) / denom;
    [0.5 + (dx * factor) / w, 0.5 + (dy * factor) / h]
}

fn eval_olympus_distortion(u: f64, v: f64, w: f64, h: f64, dist: [f32; 3]) -> [f64; 2] {
    let dx = (u - 0.5) * w;
    let dy = (v - 0.5) * h;
    let half_diag = (0.5 * w).hypot(0.5 * h).max(1.0);
    let r2 = (dx * dx + dy * dy) / (half_diag * half_diag);
    let r4 = r2 * r2;
    let r6 = r4 * r2;
    let factor = 1.0 + dist[0] as f64 * r2 + dist[1] as f64 * r4 + dist[2] as f64 * r6;
    [0.5 + (dx * factor) / w, 0.5 + (dy * factor) / h]
}

fn eval_olympus_ca(
    u: f64,
    v: f64,
    w: f64,
    h: f64,
    oly: &OlympusEmbeddedOptics,
) -> ([f64; 2], [f64; 2]) {
    let dx = (u - 0.5) * w;
    let dy = (v - 0.5) * h;
    let half_diag = (0.5 * w).hypot(0.5 * h).max(1.0);
    let r2 = (dx * dx + dy * dy) / (half_diag * half_diag);

    let scale_r = oly
        .ca_red
        .map(|[c0, c1]| 1.0 + c0 as f64 + c1 as f64 * r2)
        .unwrap_or(1.0);
    let scale_b = oly
        .ca_blue
        .map(|[c0, c1]| 1.0 + c0 as f64 + c1 as f64 * r2)
        .unwrap_or(1.0);

    (
        [0.5 + (dx * scale_r) / w, 0.5 + (dy * scale_r) / h],
        [0.5 + (dx * scale_b) / w, 0.5 + (dy * scale_b) / h],
    )
}

#[allow(dead_code)]
fn _assert_types_used(_: (&SonyEmbeddedOptics, &FujiEmbeddedOptics)) {}

#[cfg(test)]
mod tests {
    use super::*;
    use rawr_core::DngWarpRectilinear;

    #[test]
    fn dng_plane_for_channel_empty_planes_returns_none_and_bake_is_identity() {
        assert!(dng_plane_for_channel(&[], 1).is_none());

        let embedded = EmbeddedOpticsData {
            label: "Empty Planes DNG".to_owned(),
            dng_warp_rectilinear: Some(DngWarpRectilinear {
                center: [0.5, 0.5],
                planes: Vec::new(),
                reciprocal: false,
            }),
            ..Default::default()
        };
        let settings = OpticsSettings {
            enable_lens_profile: true,
            correct_distortion: true,
            correct_tca: true,
            correct_vignette: true,
            auto_scale: false,
            ..Default::default()
        };

        let field = bake_embedded_field(&embedded, 4000, 3000, &settings);
        assert!(field.is_identity);
        assert!(
            field
                .field_a
                .iter()
                .all(|v| v.iter().all(|c| c.abs() < 1e-6))
        );
        assert!(
            field
                .field_b
                .iter()
                .all(|v| v[0].abs() < 1e-6 && v[1].abs() < 1e-6 && (v[2] - 1.0).abs() < 1e-6)
        );

        // Also ensure auto_scale: true does not panic on empty planes.
        let settings_auto = OpticsSettings {
            auto_scale: true,
            ..settings
        };
        let _ = bake_embedded_field(&embedded, 4000, 3000, &settings_auto);
    }

    #[test]
    fn eval_dng_gain_map_handles_overflowing_dimensions_without_panicking() {
        let gm = DngGainMap {
            region: [0.0, 0.0, 1.0, 1.0],
            cols: u32::MAX,
            rows: u32::MAX,
            gains: vec![1.5],
        };
        assert!((eval_dng_gain_map(0.5, 0.5, &gm) - 1.0).abs() < 1e-9);
    }
}
