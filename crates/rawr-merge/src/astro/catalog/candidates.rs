//! Initial astrometric hypothesis generation for seeded plate solving.
//!
//! Combines `stars::register` on a 1x-FOV centered tangent projection (for both
//! normal and reflected optical parity) with a wider oriented tangent-plane
//! triangle voter that tolerates center offsets and wider pixel-scale errors.

use super::solver::{InitialCandidate, MAX_CANDIDATE_TRIALS, SolveContext, mul_2x2, wcs_distinct};
use super::wcs::{TanWcs, TangentFrame};
use super::{CatalogError, check_cancel};
use crate::astro::stars::{self, MAX_STARS, Report, Star};
use std::sync::atomic::AtomicBool;

const DET_ANCHORS: usize = 36;
const CAT_ANCHORS: usize = 60;

pub(super) fn generate_candidates(
    ctx: &SolveContext<'_>,
    cancel: &AtomicBool,
) -> Result<Vec<InitialCandidate>, CatalogError> {
    let mut all = Vec::new();
    let parities: &[bool] = if ctx.options.allow_reflection {
        &[false, true]
    } else {
        &[false]
    };

    for &mirrored in parities {
        check_cancel(cancel)?;

        // 1. Seeded identity hypothesis (covers exact/near-seed pointings even with few stars).
        if let Some(wcs) =
            wcs_from_similarity(ctx, 1.0, 0.0, center_x(ctx), center_y(ctx), mirrored)
        {
            let score = score_wcs_coarse(ctx, &wcs, ctx.coarse_radius);
            if score > 0.0 {
                all.push(InitialCandidate {
                    score,
                    wcs,
                    mirrored,
                });
            }
        }

        // 2. Fast path reusing `stars::register` on a 1x-FOV centered catalog report.
        if let Some(cand) = try_stars_register(ctx, mirrored, cancel)? {
            all.push(cand);
        }

        // 3. General tangent-plane oriented triangle voting (supports offset centers and wider scales).
        let voted = triangle_vote_candidates(ctx, mirrored, cancel)?;
        all.extend(voted);
    }

    all.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));

    // Deduplicate near-identical initial hypotheses before iterative spherical refinement.
    let mut distinct = Vec::new();
    for cand in all {
        if distinct
            .iter()
            .any(|kept: &InitialCandidate| !wcs_distinct(&kept.wcs, &cand.wcs, ctx.coarse_radius))
        {
            continue;
        }
        distinct.push(cand);
        if distinct.len() >= MAX_CANDIDATE_TRIALS * 2 {
            break;
        }
    }
    Ok(distinct)
}

fn try_stars_register(
    ctx: &SolveContext<'_>,
    mirrored: bool,
    cancel: &AtomicBool,
) -> Result<Option<InitialCandidate>, CatalogError> {
    let cx = center_x(ctx);
    let cy = center_y(ctx);
    let w = f64::from(ctx.report.width);
    let h = f64::from(ctx.report.height);
    let s_seed = ctx.seed.scale.deg_per_pixel();
    let sign = if mirrored { 1.0 } else { -1.0 };

    let mut cat_stars = Vec::new();
    let g_min = ctx.pool.first().map_or(0.0, |s| s.g_mag);
    for p in ctx.pool.iter().take(MAX_STARS) {
        let x = cx + sign * p.xi_deg / s_seed;
        let y = cy - p.eta_deg / s_seed;
        if (0.0..w).contains(&x) && (0.0..h).contains(&y) {
            let flux = 10.0f64.powf(-0.4 * (p.g_mag - g_min).clamp(0.0, 15.0)) as f32;
            cat_stars.push(Star {
                x: x as f32,
                y: y as f32,
                flux: flux.max(1.0e-6),
                fwhm: 2.5,
                elongation: 1.0,
            });
        }
    }
    if cat_stars.len() < 4 {
        return Ok(None);
    }

    let cat_report = Report {
        width: ctx.report.width,
        height: ctx.report.height,
        stars: cat_stars,
        fwhm: 2.5,
        elongation: 1.0,
        background: 0.0,
        noise: 1.0e-4,
        quality: 1.0,
        streaks: Vec::new(),
    };

    match stars::register(&cat_report, ctx.report, cancel) {
        Ok(align) => {
            let a = f64::from(align.a);
            let b = f64::from(align.b);
            let dx_u = f64::from(align.dx) + a * cx - b * cy;
            let dy_u = f64::from(align.dy) + b * cx + a * cy;
            let Some(wcs) = wcs_from_similarity(ctx, a, b, dx_u, dy_u, mirrored) else {
                return Ok(None);
            };
            let score = score_wcs_coarse(ctx, &wcs, ctx.coarse_radius);
            Ok(Some(InitialCandidate {
                score,
                wcs,
                mirrored,
            }))
        }
        Err(_) => {
            check_cancel(cancel)?;
            Ok(None)
        }
    }
}

#[derive(Clone, Copy)]
struct Pt {
    x: f64,
    y: f64,
}

#[derive(Clone, Copy)]
struct Tri {
    v: [usize; 3],
    longest: f64,
    sides: [f64; 2],
}

fn build_triangles(pts: &[Pt], min_edge: f64, max_edge: f64) -> Vec<Tri> {
    let min_sq = min_edge * min_edge;
    let max_sq = max_edge * max_edge;
    let mut tris = Vec::new();
    for i in 0..pts.len() {
        for j in (i + 1)..pts.len() {
            let dij = dist_sq(pts[i], pts[j]);
            for k in (j + 1)..pts.len() {
                let dik = dist_sq(pts[i], pts[k]);
                let djk = dist_sq(pts[j], pts[k]);
                let (mut v, den) = if dij >= dik.max(djk) {
                    ([i, j, k], dij)
                } else if dik >= djk {
                    ([i, k, j], dik)
                } else {
                    ([j, k, i], djk)
                };
                if den < min_sq || den > max_sq {
                    continue;
                }
                let [a, b, c] = [pts[v[0]], pts[v[1]], pts[v[2]]];
                let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
                if area.abs() < 0.08 * den {
                    continue;
                }
                if area < 0.0 {
                    v.swap(0, 1);
                }
                let longest = den.sqrt();
                let s0 = dist_sq(pts[v[0]], pts[v[2]]).sqrt() / longest;
                let s1 = dist_sq(pts[v[1]], pts[v[2]]).sqrt() / longest;
                tris.push(Tri {
                    v,
                    longest,
                    sides: [s0, s1],
                });
            }
        }
    }
    tris
}

fn triangle_vote_candidates(
    ctx: &SolveContext<'_>,
    mirrored: bool,
    cancel: &AtomicBool,
) -> Result<Vec<InitialCandidate>, CatalogError> {
    let s_seed = ctx.seed.scale.deg_per_pixel();
    let sign = if mirrored { 1.0 } else { -1.0 };

    let det_pts: Vec<Pt> = ctx
        .report
        .stars
        .iter()
        .take(DET_ANCHORS)
        .map(|s| Pt {
            x: f64::from(s.x),
            y: f64::from(s.y),
        })
        .collect();
    let cat_pts: Vec<Pt> = ctx
        .pool
        .iter()
        .take(CAT_ANCHORS)
        .map(|p| Pt {
            x: sign * p.xi_deg / s_seed,
            y: -p.eta_deg / s_seed,
        })
        .collect();

    let min_edge = (0.06 * ctx.diag_px).max(8.0);
    let tol = ctx.options.scale_tolerance;
    let det_tris = build_triangles(&det_pts, min_edge, ctx.diag_px * 1.05);
    let mut cat_tris = build_triangles(
        &cat_pts,
        min_edge * (1.0 - tol).max(0.4),
        ctx.diag_px * (1.0 + tol + 0.08),
    );
    cat_tris.sort_unstable_by(|a, b| a.sides[0].total_cmp(&b.sides[0]));

    let mut votes = vec![0.0f64; det_pts.len() * cat_pts.len()];
    let min_scale_ratio = (1.0 - tol - 0.04).max(0.45);
    let max_scale_ratio = 1.0 + tol + 0.04;

    for (idx, dt) in det_tris.iter().enumerate() {
        if idx.is_multiple_of(128) {
            check_cancel(cancel)?;
        }
        let ratio_tol = (ctx.coarse_radius / dt.longest).clamp(0.002, 0.05);
        let start = cat_tris.partition_point(|ct| ct.sides[0] < dt.sides[0] - ratio_tol);
        for ct in &cat_tris[start..] {
            let d0 = ct.sides[0] - dt.sides[0];
            if d0 > ratio_tol {
                break;
            }
            let d1 = ct.sides[1] - dt.sides[1];
            if d1.abs() > ratio_tol {
                continue;
            }
            let scale_ratio = ct.longest / dt.longest;
            if !(min_scale_ratio..=max_scale_ratio).contains(&scale_ratio) {
                continue;
            }
            let resid = (d0 * d0 + d1 * d1) / (ratio_tol * ratio_tol);
            let weight = dt.longest / (1.0 + 8.0 * resid);
            for (&di, &ci) in dt.v.iter().zip(ct.v.iter()) {
                votes[di * cat_pts.len() + ci] += weight;
            }
        }
    }

    let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
    for di in 0..det_pts.len() {
        for ci in 0..cat_pts.len() {
            let v = votes[di * cat_pts.len() + ci];
            if v > 0.0 {
                pairs.push((v, di, ci));
            }
        }
    }
    pairs.sort_unstable_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    pairs.truncate(36);

    let min_pair_sq = (0.05 * ctx.diag_px).max(6.0).powi(2);
    let mut cands = Vec::new();
    for (i, &(_, d1, c1)) in pairs.iter().enumerate() {
        check_cancel(cancel)?;
        for &(_, d2, c2) in &pairs[(i + 1)..] {
            if d1 == d2 || c1 == c2 {
                continue;
            }
            let p1 = cat_pts[c1];
            let p2 = cat_pts[c2];
            let q1 = det_pts[d1];
            let q2 = det_pts[d2];
            if dist_sq(q1, q2) < min_pair_sq {
                continue;
            }
            let (ux, uy) = (p2.x - p1.x, p2.y - p1.y);
            let norm = ux * ux + uy * uy;
            if norm < 1.0 {
                continue;
            }
            let (vx, vy) = (q2.x - q1.x, q2.y - q1.y);
            let a = (ux * vx + uy * vy) / norm;
            let b = (ux * vy - uy * vx) / norm;
            let mag = a.hypot(b);
            if mag <= 1.0e-9 {
                continue;
            }
            let scale_ratio = 1.0 / mag;
            if !(min_scale_ratio..=max_scale_ratio).contains(&scale_ratio) {
                continue;
            }
            let dx_u = q1.x - (a * p1.x - b * p1.y);
            let dy_u = q1.y - (b * p1.x + a * p1.y);
            let Some(wcs) = wcs_from_similarity(ctx, a, b, dx_u, dy_u, mirrored) else {
                continue;
            };
            let score = score_wcs_coarse(ctx, &wcs, ctx.coarse_radius);
            if score > 2.0 {
                cands.push(InitialCandidate {
                    score,
                    wcs,
                    mirrored,
                });
            }
        }
    }
    cands.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
    cands.truncate(MAX_CANDIDATE_TRIALS);
    Ok(cands)
}

fn wcs_from_similarity(
    ctx: &SolveContext<'_>,
    a: f64,
    b: f64,
    dx_u: f64,
    dy_u: f64,
    mirrored: bool,
) -> Option<TanWcs> {
    let s2 = a * a + b * b;
    if !s2.is_finite() || s2 <= 1.0e-12 {
        return None;
    }
    let s_seed = ctx.seed.scale.deg_per_pixel();
    let sign = if mirrored { 1.0 } else { -1.0 };
    let k = s_seed / s2;

    let cx = center_x(ctx);
    let cy = center_y(ctx);
    let rx = cx - dx_u;
    let ry = cy - dy_u;
    let xi_c = sign * k * (a * rx + b * ry);
    let eta_c = k * (b * rx - a * ry);
    let crval_sky = ctx.seed_frame.deproject(xi_c, eta_c)?;

    let cd_seed = [[sign * k * a, sign * k * b], [k * b, -k * a]];
    let next_frame = TangentFrame::new(crval_sky);
    let jac = ctx.seed_frame.transport_jacobian(&next_frame, xi_c, eta_c);
    let cd = mul_2x2(jac, cd_seed);

    TanWcs::new(
        ctx.report.width,
        ctx.report.height,
        [cx + 1.0, cy + 1.0],
        [crval_sky.ra_deg, crval_sky.dec_deg],
        cd,
    )
    .ok()
}

fn score_wcs_coarse(ctx: &SolveContext<'_>, wcs: &TanWcs, radius: f64) -> f64 {
    let limit = 160usize;
    let r2_max = radius * radius;
    let w = f64::from(ctx.report.width);
    let h = f64::from(ctx.report.height);

    let mut used = vec![false; ctx.report.stars.len().min(limit)];
    let mut score = 0.0;
    let mut count = 0usize;

    for p in ctx.pool.iter().take(limit * 2) {
        let cat_star = &ctx.catalog.stars[p.catalog_index];
        let Some([px, py]) = wcs.sky_to_pixel(cat_star.sky.ra_deg, cat_star.sky.dec_deg) else {
            continue;
        };
        if !(-radius..=w + radius).contains(&px) || !(-radius..=h + radius).contains(&py) {
            continue;
        }
        let mut best_i = None;
        let mut best_d2 = r2_max;
        for (di, det) in ctx.report.stars.iter().take(limit).enumerate() {
            if used[di] {
                continue;
            }
            let d2 = (f64::from(det.x) - px).powi(2) + (f64::from(det.y) - py).powi(2);
            if d2 < best_d2 {
                best_d2 = d2;
                best_i = Some(di);
            }
        }
        if let Some(di) = best_i {
            used[di] = true;
            count += 1;
            score += 1.0 - best_d2 / r2_max;
        }
    }
    if count < 4 { 0.0 } else { score }
}

#[inline]
fn center_x(ctx: &SolveContext<'_>) -> f64 {
    (f64::from(ctx.report.width) - 1.0) * 0.5
}

#[inline]
fn center_y(ctx: &SolveContext<'_>) -> f64 {
    (f64::from(ctx.report.height) - 1.0) * 0.5
}

#[inline]
fn dist_sq(a: Pt, b: Pt) -> f64 {
    (a.x - b.x).powi(2) + (a.y - b.y).powi(2)
}
