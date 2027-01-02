//! TAN spherical geometry, union canvas planning, and overlap reachability for
//! [`super::Mosaic`].

use super::{Error, MAX_EDGE, MAX_PIXELS, check_cancel};
use crate::astro::catalog::{SkyCoord, TanWcs};
use std::sync::atomic::AtomicBool;

const MIN_SCALE_DEG_PER_PX: f64 = 1.0e-6;
const MAX_SCALE_DEG_PER_PX: f64 = 2.0;
const MAX_ASPECT_RATIO: f64 = 2.0;
const MAX_SKEW_DEG: f64 = 25.0;
const MAX_SCALE_RATIO: f64 = 8.0;
/// Cosine of the 75-degree gnomonic tangent-plane radius limit.
const MIN_TAN_COS: f64 = 0.258_819_045_102_520_7;
pub(super) const MIN_PROJ_W: f64 = 1.0e-6;
const SNAP_EPS: f64 = 1.0e-6;
pub(super) const COORD_EPS: f64 = 1.0e-6;
const MIN_OVERLAP_AREA: f64 = 4.0;
const MIN_OVERLAP_INRADIUS: f64 = 0.75;
const FEATHER_FRACTION: f64 = 0.25;

pub(super) type Mat3 = [[f64; 3]; 3];
pub(super) type Quad = [[f64; 2]; 4];

pub(super) struct PanelPlan {
    pub width: u32,
    pub height: u32,
    pub out_to_panel: Mat3,
    pub canvas_bbox: [usize; 4],
    pub feather_px: f64,
    pub prior_overlaps: Vec<[usize; 4]>,
}

pub(super) struct ValidatedPanel {
    wcs: TanWcs,
    tan: TanMatrix,
    corners_unit: [[f64; 3]; 4],
}

#[derive(Clone, Copy)]
struct TangentBasis {
    r0: [f64; 3],
    e_east: [f64; 3],
    e_north: [f64; 3],
}

impl TangentBasis {
    fn new(center: SkyCoord) -> Self {
        let (sin_ra, cos_ra) = center.ra_deg.to_radians().sin_cos();
        let (sin_dec, cos_dec) = center.dec_deg.to_radians().sin_cos();
        Self {
            r0: [cos_dec * cos_ra, cos_dec * sin_ra, sin_dec],
            e_east: [-sin_ra, cos_ra, 0.0],
            e_north: [-sin_dec * cos_ra, -sin_dec * sin_ra, cos_dec],
        }
    }
}

#[derive(Clone, Copy)]
struct TanMatrix {
    pixel_to_ray: Mat3,
    ray_to_pixel: Mat3,
}

impl TanMatrix {
    fn from_wcs(wcs: &TanWcs) -> Option<Self> {
        let basis = TangentBasis::new(SkyCoord::new(wcs.crval[0], wcs.crval[1]).ok()?);
        let [c00, c01] = wcs.cd[0].map(f64::to_radians);
        let [c10, c11] = wcs.cd[1].map(f64::to_radians);
        let det = c00 * c11 - c01 * c10;
        if !det.is_finite() || det.abs() <= 1.0e-30 {
            return None;
        }
        let (ox, oy) = (1.0 - wcs.crpix[0], 1.0 - wcs.crpix[1]);
        let (xi0, eta0) = (c00 * ox + c01 * oy, c10 * ox + c11 * oy);
        let pixel_to_ray = std::array::from_fn(|k| {
            [
                c00 * basis.e_east[k] + c10 * basis.e_north[k],
                c01 * basis.e_east[k] + c11 * basis.e_north[k],
                basis.r0[k] + xi0 * basis.e_east[k] + eta0 * basis.e_north[k],
            ]
        });
        let (i00, i01, i10, i11) = (c11 / det, -c01 / det, -c10 / det, c00 / det);
        let ray_to_pixel = [
            std::array::from_fn(|k| {
                i00 * basis.e_east[k] + i01 * basis.e_north[k] - ox * basis.r0[k]
            }),
            std::array::from_fn(|k| {
                i10 * basis.e_east[k] + i11 * basis.e_north[k] - oy * basis.r0[k]
            }),
            basis.r0,
        ];
        pixel_to_ray
            .iter()
            .chain(&ray_to_pixel)
            .flatten()
            .all(|v| v.is_finite())
            .then_some(Self {
                pixel_to_ray,
                ray_to_pixel,
            })
    }

    fn unit_ray_within_tan_limit(&self, x: f64, y: f64) -> Option<[f64; 3]> {
        let p = std::array::from_fn(|r| {
            self.pixel_to_ray[r][0] * x + self.pixel_to_ray[r][1] * y + self.pixel_to_ray[r][2]
        });
        let norm = norm3(p);
        (norm.is_finite() && norm > 1.0e-12 && (1.0 / norm) >= MIN_TAN_COS)
            .then(|| p.map(|v| v / norm))
    }
}

pub(super) fn validate_panels(
    solutions: &[TanWcs],
    stop: &AtomicBool,
) -> Result<Vec<ValidatedPanel>, Error> {
    let mut validated = Vec::with_capacity(solutions.len());
    for (idx, wcs) in solutions.iter().enumerate() {
        check_cancel(stop)?;
        validated.push(validate_panel(idx, wcs)?);
    }
    let ref_scale = validated[0].wcs.pixel_scale_deg();
    for (idx, panel) in validated.iter().enumerate().skip(1) {
        let ratio = panel.wcs.pixel_scale_deg() / ref_scale;
        if !ratio.is_finite() || !(1.0 / MAX_SCALE_RATIO..=MAX_SCALE_RATIO).contains(&ratio) {
            return Err(Error::InvalidPanel {
                index: idx,
                reason: "pixel scale diverges too far from first panel",
            });
        }
    }
    Ok(validated)
}

fn validate_panel(index: usize, raw: &TanWcs) -> Result<ValidatedPanel, Error> {
    let bad = |reason| Error::InvalidPanel { index, reason };
    if raw.width < 2 || raw.height < 2 || raw.width > MAX_EDGE || raw.height > MAX_EDGE {
        return Err(bad("dimensions must be in 2..=65535"));
    }
    let wcs = TanWcs::new(raw.width, raw.height, raw.crpix, raw.crval, raw.cd)
        .map_err(|_| bad("non-finite, out-of-range, or singular TAN WCS"))?;
    let [sx, sy] = wcs.axis_scales_deg();
    if ![sx, sy]
        .into_iter()
        .all(|s| s.is_finite() && (MIN_SCALE_DEG_PER_PX..=MAX_SCALE_DEG_PER_PX).contains(&s))
    {
        return Err(bad("pixel scale outside supported range"));
    }
    let (aspect, skew) = (wcs.aspect_ratio(), wcs.skew_deg());
    if !aspect.is_finite() || aspect > MAX_ASPECT_RATIO || !skew.is_finite() || skew > MAX_SKEW_DEG
    {
        return Err(bad("excessive pixel aspect ratio or axis skew"));
    }
    let tan = TanMatrix::from_wcs(&wcs).ok_or_else(|| bad("singular TAN projection matrix"))?;
    let (mx, my) = (f64::from(wcs.width - 1), f64::from(wcs.height - 1));
    let mut corners_unit = [[0.0; 3]; 4];
    for (dst, [x, y]) in corners_unit
        .iter_mut()
        .zip([[0.0, 0.0], [mx, 0.0], [mx, my], [0.0, my]])
    {
        *dst = tan
            .unit_ray_within_tan_limit(x, y)
            .ok_or_else(|| bad("panel corners exceed 75-degree TAN radius"))?;
    }
    if tan.unit_ray_within_tan_limit(0.5 * mx, 0.5 * my).is_none() {
        return Err(bad("panel center exceeds 75-degree TAN radius"));
    }
    Ok(ValidatedPanel {
        wcs,
        tan,
        corners_unit,
    })
}

pub(super) fn plan_union_canvas(
    validated: &[ValidatedPanel],
    stop: &AtomicBool,
) -> Result<(TanWcs, Vec<Quad>, Vec<PanelPlan>), Error> {
    let unproj = |reason| Error::UnprojectableGeometry { reason };
    let corners: Vec<[f64; 3]> = validated
        .iter()
        .flat_map(|p| p.corners_unit.iter().copied())
        .collect();
    let center_out = find_minimax_center(&corners)
        .ok_or_else(|| unproj("panels exceed 75-degree TAN hemisphere limit"))?;
    let cd_out = output_cd_from_first(&validated[0].wcs, &TangentBasis::new(center_out))
        .ok_or_else(|| unproj("failed to transport reference orientation to mosaic center"))?;
    let crval = [center_out.ra_deg, center_out.dec_deg];
    let prov_wcs = TanWcs::new(1, 1, [1.0, 1.0], crval, cd_out)
        .map_err(|_| unproj("provisional output TAN WCS is degenerate"))?;
    let prov_mat =
        TanMatrix::from_wcs(&prov_wcs).ok_or_else(|| unproj("output TAN matrix is singular"))?;

    let mut prov_quads = Vec::with_capacity(validated.len());
    let (mut min_x, mut max_x, mut min_y, mut max_y) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for (idx, panel) in validated.iter().enumerate() {
        check_cancel(stop)?;
        let to_prov = mat_mul3(prov_mat.ray_to_pixel, panel.tan.pixel_to_ray);
        let (mu, mv) = (
            f64::from(panel.wcs.width - 1),
            f64::from(panel.wcs.height - 1),
        );
        let mut quad = [[0.0; 2]; 4];
        for (dst, [u, v]) in quad
            .iter_mut()
            .zip([[0.0, 0.0], [mu, 0.0], [mu, mv], [0.0, mv]])
        {
            let pt = project_point(&to_prov, u, v)
                .ok_or_else(|| unproj("panel corner lies near or behind output tangent horizon"))?;
            *dst = pt;
            (min_x, max_x) = (min_x.min(pt[0]), max_x.max(pt[0]));
            (min_y, max_y) = (min_y.min(pt[1]), max_y.max(pt[1]));
        }
        prov_quads.push(normalize_convex_quad(quad).ok_or(Error::InvalidPanel {
            index: idx,
            reason: "projected panel footprint is degenerate or non-convex",
        })?);
    }

    if ![min_x, max_x, min_y, max_y]
        .into_iter()
        .all(|v| v.is_finite() && v.abs() <= 1.0e9)
    {
        return Err(unproj(
            "projected canvas bounds overflow finite coordinates",
        ));
    }
    let span_x = max_x - min_x;
    let span_y = max_y - min_y;
    if !span_x.is_finite() || !span_y.is_finite() || span_x < 0.0 || span_y < 0.0 {
        return Err(unproj("projected union canvas is empty"));
    }
    let uw64 = span_x.round() as u64 + 1;
    let uh64 = span_y.round() as u64 + 1;
    if uw64 > u64::from(MAX_EDGE)
        || uh64 > u64::from(MAX_EDGE)
        || uw64.saturating_mul(uh64) > MAX_PIXELS as u64
    {
        return Err(Error::CanvasTooLarge {
            width: uw64,
            height: uh64,
        });
    }

    let (out_w, out_h) = (uw64 as u32, uh64 as u32);
    let origin_x = 0.5 * (min_x + max_x) - 0.5 * f64::from(out_w - 1);
    let origin_y = 0.5 * (min_y + max_y) - 0.5 * f64::from(out_h - 1);
    let output_wcs = TanWcs::new(
        out_w,
        out_h,
        [1.0 - origin_x, 1.0 - origin_y],
        crval,
        cd_out,
    )
    .map_err(|_| unproj("final output TAN WCS is degenerate"))?;
    let out_mat = TanMatrix::from_wcs(&output_wcs)
        .ok_or_else(|| unproj("final output TAN matrix is singular"))?;

    let mut quads = Vec::with_capacity(validated.len());
    let mut plans = Vec::with_capacity(validated.len());
    for (idx, (panel, q)) in validated.iter().zip(prov_quads).enumerate() {
        let shifted: Quad = q.map(|[x, y]| [x - origin_x, y - origin_y]);
        let canvas_bbox = poly_bbox(&shifted, out_w as usize, out_h as usize, false, 1).ok_or(
            Error::InvalidPanel {
                index: idx,
                reason: "panel projects outside output canvas",
            },
        )?;
        let out_to_panel = mat_mul3(panel.tan.ray_to_pixel, out_mat.pixel_to_ray);
        if !out_to_panel.iter().flatten().all(|v| v.is_finite()) {
            return Err(unproj("non-finite panel reprojection homography"));
        }
        let min_edge = f64::from((panel.wcs.width - 1).min(panel.wcs.height - 1));
        plans.push(PanelPlan {
            width: panel.wcs.width,
            height: panel.wcs.height,
            out_to_panel,
            canvas_bbox,
            feather_px: (FEATHER_FRACTION * min_edge).max(1.0),
            prior_overlaps: Vec::new(),
        });
        quads.push(shifted);
    }
    Ok((output_wcs, quads, plans))
}

fn find_minimax_center(vectors: &[[f64; 3]]) -> Option<SkyCoord> {
    if vectors.is_empty() {
        return None;
    }
    let sum = vectors
        .iter()
        .fold([0.0; 3], |a, v| [a[0] + v[0], a[1] + v[1], a[2] + v[2]]);
    let mut r = normalize3(sum)?;
    let worst = |axis: [f64; 3]| -> (f64, [f64; 3]) {
        vectors
            .iter()
            .copied()
            .map(|v| (dot3(v, axis), v))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap_or((f64::INFINITY, vectors[0]))
    };

    let (mut best_min, far_a) = worst(r);
    let (_, far_b) = worst(far_a);
    if let Some(mid) = normalize3(std::array::from_fn(|i| far_a[i] + far_b[i])) {
        let mid_min = worst(mid).0;
        if mid_min > best_min {
            (r, best_min) = (mid, mid_min);
        }
    }

    let mut step = 0.5_f64;
    for _ in 0..40 {
        let far = worst(r).1;
        if let Some(next_r) = normalize3(std::array::from_fn(|i| r[i] + step * far[i])) {
            let next_min = worst(next_r).0;
            if next_min > best_min + 1.0e-12 {
                (r, best_min) = (next_r, next_min);
                continue;
            }
        }
        step *= 0.5;
        if step < 1.0e-6 {
            break;
        }
    }
    (best_min.is_finite() && best_min >= MIN_TAN_COS)
        .then(|| SkyCoord::from_unit_vector(r))
        .flatten()
}

fn output_cd_from_first(first: &TanWcs, out_basis: &TangentBasis) -> Option<[[f64; 2]; 2]> {
    let crval_b = TangentBasis::new(SkyCoord::new(first.crval[0], first.crval[1]).ok()?);
    let center_b = TangentBasis::new(first.center_sky()?);
    let dx = 0.5 * f64::from(first.width - 1) + 1.0 - first.crpix[0];
    let dy = 0.5 * f64::from(first.height - 1) + 1.0 - first.crpix[1];
    let xi = (first.cd[0][0] * dx + first.cd[0][1] * dy).to_radians();
    let eta = (first.cd[1][0] * dx + first.cd[1][1] * dy).to_radians();
    let inv_norm = (1.0 + xi * xi + eta * eta).sqrt().recip();
    let jac = [
        [
            dot3(center_b.e_east, crval_b.e_east) * inv_norm,
            dot3(center_b.e_east, crval_b.e_north) * inv_norm,
        ],
        [
            dot3(center_b.e_north, crval_b.e_east) * inv_norm,
            dot3(center_b.e_north, crval_b.e_north) * inv_norm,
        ],
    ];
    let cd_loc: [[f64; 2]; 2] = std::array::from_fn(|r| {
        std::array::from_fn(|c| jac[r][0] * first.cd[0][c] + jac[r][1] * first.cd[1][c])
    });
    let vx0 = std::array::from_fn(|k| {
        cd_loc[0][0] * center_b.e_east[k] + cd_loc[1][0] * center_b.e_north[k]
    });
    let vy0 = std::array::from_fn(|k| {
        cd_loc[0][1] * center_b.e_east[k] + cd_loc[1][1] * center_b.e_north[k]
    });
    let vx = parallel_transport(vx0, center_b.r0, out_basis.r0)?;
    let vy = parallel_transport(vy0, center_b.r0, out_basis.r0)?;
    let cd_out = [
        [dot3(vx, out_basis.e_east), dot3(vy, out_basis.e_east)],
        [dot3(vx, out_basis.e_north), dot3(vy, out_basis.e_north)],
    ];
    cd_out
        .iter()
        .flatten()
        .all(|v| v.is_finite())
        .then_some(cd_out)
}

fn parallel_transport(u: [f64; 3], from: [f64; 3], to: [f64; 3]) -> Option<[f64; 3]> {
    let denom = 1.0 + dot3(from, to);
    (denom.is_finite() && denom > 1.0e-9).then(|| {
        let k = dot3(u, to) / denom;
        std::array::from_fn(|i| u[i] - k * (from[i] + to[i]))
    })
}

pub(super) fn build_overlap_order(
    quads: &[Quad],
    plans: &mut [PanelPlan],
    out_w: usize,
    out_h: usize,
    stop: &AtomicBool,
) -> Result<Vec<usize>, Error> {
    let n = quads.len();
    let mut adj: Vec<Vec<(usize, f64, [usize; 4])>> = vec![Vec::new(); n];
    for i in 0..n {
        check_cancel(stop)?;
        let bi = plans[i].canvas_bbox;
        for j in (i + 1)..n {
            let bj = plans[j].canvas_bbox;
            if bi[2] < bj[0] || bj[2] < bi[0] || bi[3] < bj[1] || bj[3] < bi[1] {
                continue;
            }
            if let Some((area, bbox)) = quad_overlap(&quads[i], &quads[j], out_w, out_h) {
                adj[i].push((j, area, bbox));
                adj[j].push((i, area, bbox));
            }
        }
    }

    let (mut visited, mut score, mut order) =
        (vec![false; n], vec![0.0f64; n], Vec::with_capacity(n));
    visited[0] = true;
    order.push(0);
    for &(nb, area, _) in &adj[0] {
        score[nb] += area;
    }
    while order.len() < n {
        let Some((next, _)) = visited
            .iter()
            .zip(score.iter())
            .enumerate()
            .filter(|&(_, (&seen, &sc))| !seen && sc > 0.0)
            .fold(None, |best: Option<(usize, f64)>, (idx, (_, &sc))| {
                if best.is_none_or(|(_, b)| sc > b) {
                    Some((idx, sc))
                } else {
                    best
                }
            })
        else {
            return Err(Error::DisconnectedPanels {
                reachable: order.len(),
                total: n,
            });
        };
        visited[next] = true;
        order.push(next);
        for &(nb, area, _) in &adj[next] {
            if !visited[nb] {
                score[nb] += area;
            }
        }
    }

    let mut rank = vec![0usize; n];
    for (pos, &idx) in order.iter().enumerate() {
        rank[idx] = pos;
    }
    for (idx, (plan, edges)) in plans.iter_mut().zip(adj).enumerate() {
        let my_rank = rank[idx];
        let mut prior: Vec<(f64, [usize; 4])> = edges
            .into_iter()
            .filter_map(|(nb, area, bbox)| (rank[nb] < my_rank).then_some((area, bbox)))
            .collect();
        prior.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        plan.prior_overlaps = prior.into_iter().map(|(_, bbox)| bbox).collect();
    }
    Ok(order)
}

fn normalize_convex_quad(mut q: Quad) -> Option<Quad> {
    let twice = polygon_twice_area(&q);
    if !twice.is_finite() || twice.abs() <= 1.0e-6 {
        return None;
    }
    if twice < 0.0 {
        q.reverse();
    }
    (0..4)
        .all(|k| {
            cross2(
                sub2(q[(k + 1) % 4], q[k]),
                sub2(q[(k + 2) % 4], q[(k + 1) % 4]),
            ) > 1.0e-9
        })
        .then_some(q)
}

fn quad_overlap(a: &Quad, b: &Quad, out_w: usize, out_h: usize) -> Option<(f64, [usize; 4])> {
    let mut poly: Vec<[f64; 2]> = a.to_vec();
    let mut next: Vec<[f64; 2]> = Vec::with_capacity(8);
    for k in 0..4 {
        if poly.len() < 3 {
            return None;
        }
        let (e0, edge) = (b[k], sub2(b[(k + 1) % 4], b[k]));
        next.clear();
        let len = poly.len();
        for i in 0..len {
            let (s, t) = (poly[i], poly[(i + 1) % len]);
            let (ds, dt) = (cross2(edge, sub2(s, e0)), cross2(edge, sub2(t, e0)));
            let lerp = || {
                let alpha = ds / (ds - dt);
                [s[0] + alpha * (t[0] - s[0]), s[1] + alpha * (t[1] - s[1])]
            };
            match (ds >= 0.0, dt >= 0.0) {
                (true, true) => next.push(t),
                (true, false) => next.push(lerp()),
                (false, true) => {
                    next.push(lerp());
                    next.push(t);
                }
                (false, false) => {}
            }
        }
        std::mem::swap(&mut poly, &mut next);
    }
    if poly.len() < 3 {
        return None;
    }
    let area = 0.5 * polygon_twice_area(&poly);
    let perim: f64 = (0..poly.len())
        .map(|i| {
            let d = sub2(poly[(i + 1) % poly.len()], poly[i]);
            d[0].hypot(d[1])
        })
        .sum();
    if !area.is_finite()
        || area < MIN_OVERLAP_AREA
        || perim <= 0.0
        || (2.0 * area / perim) < MIN_OVERLAP_INRADIUS
    {
        return None;
    }
    Some((area, poly_bbox(&poly, out_w, out_h, true, 0)?))
}

fn poly_bbox(
    pts: &[[f64; 2]],
    out_w: usize,
    out_h: usize,
    snap: bool,
    pad: i64,
) -> Option<[usize; 4]> {
    let (mut min_x, mut max_x, mut min_y, mut max_y) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for &[x, y] in pts {
        (min_x, max_x) = (min_x.min(x), max_x.max(x));
        (min_y, max_y) = (min_y.min(y), max_y.max(y));
    }
    if !(min_x.is_finite() && max_x.is_finite() && min_y.is_finite() && max_y.is_finite()) {
        return None;
    }
    let eps = if snap { SNAP_EPS } else { 0.0 };
    let (max_cx, max_cy) = ((out_w - 1) as i64, (out_h - 1) as i64);
    let x0 = ((min_x + eps).floor() as i64 - pad).clamp(0, max_cx);
    let y0 = ((min_y + eps).floor() as i64 - pad).clamp(0, max_cy);
    let x1 = ((max_x - eps).ceil() as i64 + pad).clamp(0, max_cx);
    let y1 = ((max_y - eps).ceil() as i64 + pad).clamp(0, max_cy);
    (x0 <= x1 && y0 <= y1).then_some([x0 as usize, y0 as usize, x1 as usize, y1 as usize])
}

#[inline]
fn project_point(h: &Mat3, x: f64, y: f64) -> Option<[f64; 2]> {
    let hw = h[2][0] * x + h[2][1] * y + h[2][2];
    if !hw.is_finite() || hw <= MIN_PROJ_W {
        return None;
    }
    let inv = 1.0 / hw;
    let (u, v) = (
        (h[0][0] * x + h[0][1] * y + h[0][2]) * inv,
        (h[1][0] * x + h[1][1] * y + h[1][2]) * inv,
    );
    (u.is_finite() && v.is_finite()).then_some([u, v])
}

fn mat_mul3(a: Mat3, b: Mat3) -> Mat3 {
    std::array::from_fn(|r| {
        std::array::from_fn(|c| a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c])
    })
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3(v: [f64; 3]) -> f64 {
    v[0].hypot(v[1]).hypot(v[2])
}

#[inline]
fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    let n = norm3(v);
    (n.is_finite() && n > 1.0e-12).then(|| v.map(|c| c / n))
}

#[inline]
fn sub2(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
fn cross2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn polygon_twice_area(poly: &[[f64; 2]]) -> f64 {
    (0..poly.len())
        .map(|i| {
            let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
            a[0] * b[1] - b[0] * a[1]
        })
        .sum()
}
