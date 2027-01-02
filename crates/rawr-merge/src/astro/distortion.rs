//! Optional low-order distortion refinement on top of [`super::stars::Alignment`].
//!
//! Fits a smooth residual warp from matched star centroids in normalized
//! reference sensor coordinates while guarding against overfitting, poor
//! spatial coverage, gross outliers, and unstable corner extrapolation.
//!
//! Evaluates four nested model families and picks the most parsimonious model
//! passing exact leave-one-out cross-validation (LOO-CV), spatial spread,
//! BIC significance, and full-frame Jacobian invertibility:
//! - **Radial** (6 DOF): residual similarity + `k1 * r^2 + k2 * r^4` radial terms.
//! - **Quadratic** (12 DOF): full 2nd-order 2D polynomial residual per axis.
//! - **QuadRadial** (14 DOF): full 2nd-order polynomial + coupled `r^2, r^4` radial terms.
//! - **Cubic** (20 DOF): full 3rd-order 2D polynomial residual per axis.
//!
//! Returns `Ok(None)` when there are too few well-distributed matches or no
//! candidate yields a reliable out-of-sample improvement over `base`.

#[cfg(test)]
mod tests;

use super::stars::{Alignment, MAX_STARS, Report, Star};
use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};
use thiserror::Error;
use tracing::debug;

const MAX_DIM: usize = 14;
const MAX_FRAME_EDGE: u32 = 65_535;
const RAYLEIGH_MEDIAN: f64 = 1.177_410_022_515_474_7;
const RIDGE_NONLINEAR: f64 = 1e-8;
const MAX_LEVERAGE: f64 = 0.85;
const MIN_LOO_RATIO: f64 = 0.85;
const MIN_LOO_GAIN_PX: f64 = 0.08;
const MIN_BIC_GAIN: f64 = 10.0;
const BIC_RMS_FLOOR: f64 = 1e-3;
const MIN_PIVOT_RATIO: f64 = 1e-5;

type Mat = [[f64; MAX_DIM]; MAX_DIM];
type VecD = [f64; MAX_DIM];

/// Typed errors returned by [`fit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum Error {
    #[error("Astro distortion refinement cancelled")]
    Cancelled,
    #[error("Invalid star catalog for Astro distortion refinement")]
    InvalidCatalog,
    #[error("Invalid base alignment for Astro distortion refinement")]
    InvalidAlignment,
}

impl From<Error> for String {
    fn from(error: Error) -> Self {
        error.to_string()
    }
}

/// Fitted low-order distortion refinement composing [`Alignment`] with a
/// smooth residual warp in normalized reference sensor coordinates.
#[derive(Clone, Copy, Debug)]
pub struct Model {
    /// Root mean square residual in donor pixels over the validated inliers.
    pub rms: f32,
    /// Number of unique validated star correspondences used for the fit.
    pub matches: usize,
    base: Alignment,
    center: [f32; 2],
    inv_scale: f32,
    px: [f32; 10],
    py: [f32; 10],
    q4x: [f32; 2],
    q4y: [f32; 2],
}

impl Model {
    /// Maps a reference sensor pixel `(x, y)` to its donor sensor pixel `[u, v]`,
    /// including the base similarity transform and fitted residual distortion.
    #[inline]
    pub fn map(&self, x: f32, y: f32) -> [f32; 2] {
        let [bx, by] = self.base.map(x, y);
        let [dx, dy] = self.residual(x, y);
        [bx + dx, by + dy]
    }

    #[inline]
    fn residual(&self, x: f32, y: f32) -> [f32; 2] {
        let u = (x - self.center[0]) * self.inv_scale;
        let v = (y - self.center[1]) * self.inv_scale;
        let (u2, uv, v2) = (u * u, u * v, v * v);
        let r4 = (u2 + v2) * (u2 + v2);
        let eval = |p: &[f32; 10], q4: &[f32; 2]| {
            p[0] + p[1] * u
                + p[2] * v
                + p[3] * u2
                + p[4] * uv
                + p[5] * v2
                + p[6] * u2 * u
                + p[7] * u2 * v
                + p[8] * u * v2
                + p[9] * v2 * v
                + (q4[0] * u + q4[1] * v) * r4
        };
        [eval(&self.px, &self.q4x), eval(&self.py, &self.q4y)]
    }

    fn jacobian_det(&self, x: f32, y: f32) -> f64 {
        let s = f64::from(self.inv_scale);
        let (u, v) = (
            f64::from(x - self.center[0]) * s,
            f64::from(y - self.center[1]) * s,
        );
        let (u2, uv, v2) = (u * u, u * v, v * v);
        let (r2, r4) = (u2 + v2, (u2 + v2).powi(2));
        let partials = |p: &[f32; 10], q4: &[f32; 2]| {
            let (q0, q1) = (f64::from(q4[0]), f64::from(q4[1]));
            let qd = q0 * u + q1 * v;
            let f = |i: usize| f64::from(p[i]);
            let du =
                f(1) + 2.0 * f(3) * u + f(4) * v + 3.0 * f(6) * u2 + 2.0 * f(7) * uv + f(8) * v2;
            let dv =
                f(2) + f(4) * u + 2.0 * f(5) * v + f(7) * u2 + 2.0 * f(8) * uv + 3.0 * f(9) * v2;
            (
                du + q0 * r4 + 4.0 * u * r2 * qd,
                dv + q1 * r4 + 4.0 * v * r2 * qd,
            )
        };
        let (dx_du, dx_dv) = partials(&self.px, &self.q4x);
        let (dy_du, dy_dv) = partials(&self.py, &self.q4y);
        let (a, b) = (f64::from(self.base.a), f64::from(self.base.b));
        (a + s * dx_du) * (a + s * dy_dv) - (-b + s * dx_dv) * (b + s * dy_du)
    }
}

#[inline]
fn check_cancel(stop: &AtomicBool) -> Result<(), Error> {
    if stop.load(Ordering::Relaxed) {
        return Err(Error::Cancelled);
    }
    Ok(())
}

fn validate_inputs(reference: &Report, donor: &Report, base: Alignment) -> Result<f64, Error> {
    for r in [reference, donor] {
        let (w, h) = (r.width as f32, r.height as f32);
        let bad = r.width.min(r.height) == 0
            || r.width.max(r.height) > MAX_FRAME_EDGE
            || r.stars.len() > MAX_STARS
            || r.stars
                .iter()
                .any(|s| !(0.0..w).contains(&s.x) || !(0.0..h).contains(&s.y));
        if bad {
            return Err(Error::InvalidCatalog);
        }
    }
    if ![base.a, base.b, base.dx, base.dy]
        .into_iter()
        .all(f32::is_finite)
    {
        return Err(Error::InvalidAlignment);
    }
    let scale = f64::from(base.a).hypot(f64::from(base.b));
    if !scale.is_finite() || !(1e-4..=1e4).contains(&scale) {
        return Err(Error::InvalidAlignment);
    }
    Ok(scale)
}

/// Fits an optional low-order distortion refinement on top of `base`.
///
/// Returns `Ok(None)` when star support is insufficient, poorly distributed,
/// or does not produce a statistically reliable out-of-sample improvement.
pub fn fit(
    reference: &Report,
    donor: &Report,
    base: Alignment,
    stop: &AtomicBool,
) -> Result<Option<Model>, Error> {
    check_cancel(stop)?;
    let base_scale = validate_inputs(reference, donor, base)?;
    let min_stars = Tier::Radial.min_inliers();
    if reference.stars.len() < min_stars || donor.stars.len() < min_stars {
        return Ok(None);
    }

    let norm = FrameNorm::new(reference, donor, base, base_scale);
    let donor_index = DonorIndex::new(&donor.stars);
    let r_base = (norm.donor_edge * 0.00055).clamp(1.7, 3.8);
    let base_support = donor_index
        .match_mutual(&reference.stars, |x, y| base.map(x, y), r_base, &norm)
        .len();

    let area = norm.donor_size[0] * norm.donor_size[1];
    let avg_spacing = (area / donor.stars.len().max(1) as f32).sqrt();
    let r_init = (norm.donor_edge * 0.025)
        .clamp(8.0, 48.0)
        .min((avg_spacing * 0.56).max(3.5));
    let initial_pairs =
        donor_index.match_mutual(&reference.stars, |x, y| base.map(x, y), r_init, &norm);
    check_cancel(stop)?;
    if initial_pairs.len() < min_stars {
        return Ok(None);
    }

    let ctx = FitContext {
        reference: &reference.stars,
        donor_index: &donor_index,
        norm: &norm,
        r_init,
        base_support,
        ref_count: reference.stars.len(),
        donor_count: donor.stars.len(),
    };
    let mut candidates = Vec::with_capacity(4);
    let mut seeds = Vec::with_capacity(3);
    for tier in [Tier::Radial, Tier::Quadratic, Tier::QuadRadial, Tier::Cubic] {
        check_cancel(stop)?;
        if initial_pairs.len() < tier.min_inliers() && seeds.is_empty() {
            continue;
        }
        if let Some((cand, rough)) = fit_tier_robust(tier, &ctx, &initial_pairs, &seeds, stop)? {
            if seeds.len() < 3 {
                seeds.push(rough);
            }
            if let Some(accepted) = cand {
                candidates.push(accepted);
            }
        }
    }

    let Some(w) = candidates
        .into_iter()
        .min_by(|a, b| a.score.total_cmp(&b.score))
    else {
        return Ok(None);
    };
    debug!(
        tier = ?w.tier,
        matches = w.model.matches,
        base_rms = w.base_rms,
        model_rms = w.model.rms,
        loo_rms = w.loo_rms,
        "Accepted Astro distortion refinement"
    );
    Ok(Some(w.model))
}

#[derive(Clone, Copy, Debug)]
enum Tier {
    Radial = 0,
    Quadratic = 1,
    QuadRadial = 2,
    Cubic = 3,
}

struct TierSpec {
    /// `[dof, dim, min_inliers, sample, trials, min_cells, min_quads]`
    counts: [usize; 7],
    /// `[min_span_x, min_span_y, min_minor_std, min_r_span]`
    spatial: [f64; 4],
    coupled: bool,
}

const TIER_SPECS: [TierSpec; 4] = [
    TierSpec {
        counts: [6, 6, 12, 4, 96, 5, 2],
        spatial: [0.45, 0.35, 0.10, 0.35],
        coupled: true,
    },
    TierSpec {
        counts: [12, 6, 20, 7, 128, 6, 2],
        spatial: [0.50, 0.40, 0.12, 0.0],
        coupled: false,
    },
    TierSpec {
        counts: [14, 14, 28, 8, 96, 7, 3],
        spatial: [0.55, 0.45, 0.14, 0.40],
        coupled: true,
    },
    TierSpec {
        counts: [20, 10, 40, 12, 96, 7, 4],
        spatial: [0.60, 0.50, 0.16, 0.0],
        coupled: false,
    },
];

impl Tier {
    const fn spec(self) -> &'static TierSpec {
        &TIER_SPECS[self as usize]
    }
    const fn dof(self) -> usize {
        self.spec().counts[0]
    }
    const fn dim(self) -> usize {
        self.spec().counts[1]
    }
    const fn min_inliers(self) -> usize {
        self.spec().counts[2]
    }
    const fn is_nonlinear(self, i: usize) -> bool {
        match self {
            Self::Radial => i >= 4,
            Self::Quadratic | Self::Cubic => i >= 3,
            Self::QuadRadial => (i >= 3 && i < 6) || i >= 9,
        }
    }
}

struct FrameNorm {
    ref_size: [f32; 2],
    donor_size: [f32; 2],
    donor_edge: f32,
    center: [f32; 2],
    inv_scale: f32,
    base: Alignment,
    base_scale_sq: f64,
    rot: [f64; 2],
}

impl FrameNorm {
    fn new(reference: &Report, donor: &Report, base: Alignment, base_scale: f64) -> Self {
        let ref_size = [reference.width as f32, reference.height as f32];
        let donor_size = [donor.width as f32, donor.height as f32];
        Self {
            ref_size,
            donor_size,
            donor_edge: donor_size[0].max(donor_size[1]),
            center: [0.5 * (ref_size[0] - 1.0), 0.5 * (ref_size[1] - 1.0)],
            inv_scale: 1.0 / (0.5 * ref_size[0].hypot(ref_size[1])).max(1.0),
            base,
            base_scale_sq: base_scale * base_scale,
            rot: [
                f64::from(base.a) / base_scale,
                f64::from(base.b) / base_scale,
            ],
        }
    }

    fn zero_model(&self) -> Model {
        Model {
            rms: 0.0,
            matches: 0,
            base: self.base,
            center: self.center,
            inv_scale: self.inv_scale,
            px: [0.0; 10],
            py: [0.0; 10],
            q4x: [0.0; 2],
            q4y: [0.0; 2],
        }
    }
}

#[derive(Clone, Copy)]
struct Pair {
    r: [f32; 2],
    d: [f32; 2],
    uv: [f64; 2],
    e: [f64; 2],
    q: f64,
}

struct DonorIndex {
    by_x: Vec<Star>,
}

impl DonorIndex {
    fn new(stars: &[Star]) -> Self {
        let mut by_x = stars.to_vec();
        by_x.sort_unstable_by(|a, b| a.x.total_cmp(&b.x));
        Self { by_x }
    }

    fn match_mutual<F>(
        &self,
        ref_stars: &[Star],
        map_fn: F,
        radius: f32,
        norm: &FrameNorm,
    ) -> Vec<Pair>
    where
        F: Fn(f32, f32) -> [f32; 2],
    {
        let limit_sq = radius * radius;
        let mut best_for_donor: Vec<Option<(usize, f32)>> = vec![None; self.by_x.len()];
        for (ri, star) in ref_stars.iter().enumerate() {
            let [px, py] = map_fn(star.x, star.y);
            if !px.is_finite() || !py.is_finite() {
                continue;
            }
            let begin = self.by_x.partition_point(|d| d.x < px - radius);
            let (mut best_j, mut best_d2) = (None, limit_sq);
            for (offset, d) in self.by_x[begin..].iter().enumerate() {
                if d.x > px + radius {
                    break;
                }
                let d2 = (d.x - px).powi(2) + (d.y - py).powi(2);
                if d2 < best_d2 {
                    (best_d2, best_j) = (d2, Some(begin + offset));
                }
            }
            if let Some(j) = best_j
                && best_for_donor[j].is_none_or(|(_, prev)| best_d2 < prev)
            {
                best_for_donor[j] = Some((ri, best_d2));
            }
        }

        best_for_donor
            .into_iter()
            .enumerate()
            .filter_map(|(j, entry)| {
                let (ri, _) = entry?;
                let (r, d) = (ref_stars[ri], self.by_x[j]);
                let [bx, by] = norm.base.map(r.x, r.y);
                let elong = r.elongation.max(d.elongation);
                let excess = if elong.is_finite() {
                    (elong - 1.5).max(0.0)
                } else {
                    0.0
                };
                Some(Pair {
                    r: [r.x, r.y],
                    d: [d.x, d.y],
                    uv: [
                        f64::from(r.x - norm.center[0]) * f64::from(norm.inv_scale),
                        f64::from(r.y - norm.center[1]) * f64::from(norm.inv_scale),
                    ],
                    e: [f64::from(d.x - bx), f64::from(d.y - by)],
                    q: 1.0 / (1.0 + f64::from(excess * excess)),
                })
            })
            .collect()
    }
}

struct FitContext<'a> {
    reference: &'a [Star],
    donor_index: &'a DonorIndex,
    norm: &'a FrameNorm,
    r_init: f32,
    base_support: usize,
    ref_count: usize,
    donor_count: usize,
}

struct Candidate {
    tier: Tier,
    model: Model,
    base_rms: f64,
    loo_rms: f64,
    score: f64,
}

#[derive(Clone, Copy)]
struct FitSolution {
    model: Model,
    chol: Mat,
    dim: usize,
}

fn decoupled_basis([u, v]: [f64; 2], dim: usize) -> VecD {
    let (u2, uv, v2) = (u * u, u * v, v * v);
    let mut row = [0.0; MAX_DIM];
    row[..6].copy_from_slice(&[1.0, u, v, u2, uv, v2]);
    if dim == 10 {
        row[6..10].copy_from_slice(&[u2 * u, u2 * v, u * v2, v2 * v]);
    }
    row
}

fn coupled_basis(tier: Tier, [u, v]: [f64; 2], [a_hat, b_hat]: [f64; 2]) -> (VecD, VecD) {
    let (r2, ur, vr) = (u * u + v * v, a_hat * u - b_hat * v, b_hat * u + a_hat * v);
    let r4 = r2 * r2;
    let (mut rx, mut ry) = ([0.0; MAX_DIM], [0.0; MAX_DIM]);
    match tier {
        Tier::Radial => {
            rx[..6].copy_from_slice(&[1.0, 0.0, u, -v, ur * r2, ur * r4]);
            ry[..6].copy_from_slice(&[0.0, 1.0, v, u, vr * r2, vr * r4]);
        }
        Tier::QuadRadial => {
            let q = [1.0, u, v, u * u, u * v, v * v];
            rx[..6].copy_from_slice(&q);
            ry[6..12].copy_from_slice(&q);
            rx[12..14].copy_from_slice(&[ur * r2, ur * r4]);
            ry[12..14].copy_from_slice(&[vr * r2, vr * r4]);
        }
        Tier::Quadratic | Tier::Cubic => {}
    }
    (rx, ry)
}

fn cholesky(a: &Mat, dim: usize) -> Option<Mat> {
    let mut l = [[0.0; MAX_DIM]; MAX_DIM];
    let (mut min_d, mut max_d) = (f64::INFINITY, 0.0f64);
    for i in 0..dim {
        for j in 0..=i {
            let sum = a[i][j] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
            if i == j {
                if !sum.is_finite() || sum <= 1e-18 {
                    return None;
                }
                let root = sum.sqrt();
                l[i][j] = root;
                (min_d, max_d) = (min_d.min(root), max_d.max(root));
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    (max_d > 0.0 && min_d / max_d >= MIN_PIVOT_RATIO).then_some(l)
}

fn forward_solve(l: &Mat, rhs: &VecD, dim: usize) -> VecD {
    let mut y = [0.0; MAX_DIM];
    for i in 0..dim {
        let sum = rhs[i] - (0..i).map(|k| l[i][k] * y[k]).sum::<f64>();
        y[i] = sum / l[i][i];
    }
    y
}

fn solve_cholesky(l: &Mat, rhs: &VecD, dim: usize) -> VecD {
    let y = forward_solve(l, rhs, dim);
    let mut x = [0.0; MAX_DIM];
    for i in (0..dim).rev() {
        let sum = y[i] - ((i + 1)..dim).map(|k| l[k][i] * x[k]).sum::<f64>();
        x[i] = sum / l[i][i];
    }
    x
}

fn build_model(tier: Tier, tx: &VecD, ty: &VecD, norm: &FrameNorm) -> Option<Model> {
    let mut m = norm.zero_model();
    let [a_hat, b_hat] = norm.rot;
    let add_radial = |m: &mut Model, k1: f64, k2: f64| {
        let (k1a, k1b) = ((k1 * a_hat) as f32, (k1 * b_hat) as f32);
        m.px[6..10].copy_from_slice(&[k1a, -k1b, k1a, -k1b]);
        m.py[6..10].copy_from_slice(&[k1b, k1a, k1b, k1a]);
        m.q4x = [(k2 * a_hat) as f32, (-k2 * b_hat) as f32];
        m.q4y = [(k2 * b_hat) as f32, (k2 * a_hat) as f32];
    };
    match tier {
        Tier::Radial => {
            m.px[..3].copy_from_slice(&[tx[0] as f32, tx[2] as f32, -tx[3] as f32]);
            m.py[..3].copy_from_slice(&[tx[1] as f32, tx[3] as f32, tx[2] as f32]);
            add_radial(&mut m, tx[4], tx[5]);
        }
        Tier::Quadratic | Tier::Cubic => {
            for i in 0..tier.dim() {
                (m.px[i], m.py[i]) = (tx[i] as f32, ty[i] as f32);
            }
        }
        Tier::QuadRadial => {
            for i in 0..6 {
                (m.px[i], m.py[i]) = (tx[i] as f32, tx[i + 6] as f32);
            }
            add_radial(&mut m, tx[12], tx[13]);
        }
    }
    let ok =
        m.px.iter()
            .chain(&m.py)
            .chain(&m.q4x)
            .chain(&m.q4y)
            .all(|v| v.is_finite());
    ok.then_some(m)
}

fn fit_weighted(
    tier: Tier,
    pairs: &[Pair],
    weights: &[f64],
    norm: &FrameNorm,
) -> Option<FitSolution> {
    let (dim, coupled) = (tier.dim(), tier.spec().coupled);
    let mut a = [[0.0; MAX_DIM]; MAX_DIM];
    let (mut bx, mut by, mut w_sum) = ([0.0; MAX_DIM], [0.0; MAX_DIM], 0.0);

    for (p, &w) in pairs.iter().zip(weights.iter()) {
        if w <= 0.0 {
            continue;
        }
        w_sum += w;
        if coupled {
            let (rx, ry) = coupled_basis(tier, p.uv, norm.rot);
            for i in 0..dim {
                let (wxi, wyi) = (w * rx[i], w * ry[i]);
                bx[i] += wxi * p.e[0] + wyi * p.e[1];
                for j in 0..=i {
                    a[i][j] += wxi * rx[j] + wyi * ry[j];
                }
            }
        } else {
            let row = decoupled_basis(p.uv, dim);
            for i in 0..dim {
                let wi = w * row[i];
                bx[i] += wi * p.e[0];
                by[i] += wi * p.e[1];
                for j in 0..=i {
                    a[i][j] += wi * row[j];
                }
            }
        }
    }
    if w_sum <= 0.0 {
        return None;
    }

    let ridge = RIDGE_NONLINEAR * w_sum;
    for (i, row) in a.iter_mut().enumerate().take(dim) {
        if tier.is_nonlinear(i) {
            row[i] += ridge;
        }
    }
    for i in 0..dim {
        for j in (i + 1)..dim {
            a[i][j] = a[j][i];
        }
    }

    let chol = cholesky(&a, dim)?;
    let tx = solve_cholesky(&chol, &bx, dim);
    let ty = if coupled {
        [0.0; MAX_DIM]
    } else {
        solve_cholesky(&chol, &by, dim)
    };
    Some(FitSolution {
        model: build_model(tier, &tx, &ty, norm)?,
        chol,
        dim,
    })
}

#[inline]
fn pair_err(model: &Model, p: &Pair) -> [f64; 2] {
    let [mx, my] = model.map(p.r[0], p.r[1]);
    [f64::from(p.d[0] - mx), f64::from(p.d[1] - my)]
}

#[inline]
fn pair_err_sq(model: &Model, p: &Pair) -> f64 {
    let [ex, ey] = pair_err(model, p);
    ex * ex + ey * ey
}

fn spatial_weights(pairs: &[Pair], norm: &FrameNorm) -> Vec<f64> {
    let mut counts = [0u32; 16];
    let cell = |p: &Pair| {
        ((p.r[1] / norm.ref_size[1]) * 4.0).clamp(0.0, 3.999) as usize * 4
            + ((p.r[0] / norm.ref_size[0]) * 4.0).clamp(0.0, 3.999) as usize
    };
    for p in pairs {
        counts[cell(p)] += 1;
    }
    pairs
        .iter()
        .map(|p| p.q / f64::from(counts[cell(p)].max(1)).sqrt())
        .collect()
}

fn refine_irls(
    tier: Tier,
    pairs: &[Pair],
    mut current: Model,
    norm: &FrameNorm,
    iterations: usize,
) -> Option<(FitSolution, f64)> {
    let base_w = spatial_weights(pairs, norm);
    let (mut weights, mut residuals) = (vec![0.0; pairs.len()], vec![0.0; pairs.len()]);
    let (mut last_sol, mut last_sigma) = (None, 0.0);

    for iter in 0..iterations {
        for (r, p) in residuals.iter_mut().zip(pairs.iter()) {
            *r = pair_err_sq(&current, p).sqrt();
        }
        let mut scratch = residuals.clone();
        let mid = scratch.len() / 2;
        let med = *scratch.select_nth_unstable_by(mid, f64::total_cmp).1;
        let sigma = (med / RAYLEIGH_MEDIAN).max(0.05);
        let eff = sigma.max(0.15);
        last_sigma = sigma;

        let mut active = 0usize;
        for (i, &r) in residuals.iter().enumerate() {
            let rob = if iter < 2 {
                1.0 / (1.0 + (r / (2.5 * eff)).powi(2))
            } else {
                let t = r / (4.685 * eff);
                if t < 1.0 { (1.0 - t * t).powi(2) } else { 0.0 }
            };
            weights[i] = base_w[i] * rob;
            active += usize::from(weights[i] > 1e-6);
        }
        if active < tier.min_inliers() {
            break;
        }
        let Some(sol) = fit_weighted(tier, pairs, &weights, norm) else {
            break;
        };
        current = sol.model;
        last_sol = Some(sol);
    }
    last_sol.map(|s| (s, last_sigma))
}

fn ransac_seed(
    tier: Tier,
    pairs: &[Pair],
    norm: &FrameNorm,
    tau_sq: f64,
    extra_seeds: &[Model],
    stop: &AtomicBool,
) -> Result<Option<Model>, Error> {
    let [dof, _, _, sample, trials, _, _] = tier.spec().counts;
    let score = |m: &Model| {
        pairs
            .iter()
            .map(|p| pair_err_sq(m, p).min(tau_sq))
            .sum::<f64>()
    };
    let base_model = norm.zero_model();
    let (mut best_model, mut best_loss) = (Some(base_model), score(&base_model));
    for &seed in extra_seeds {
        let loss = score(&seed);
        if loss < best_loss {
            (best_loss, best_model) = (loss, Some(seed));
        }
    }
    if pairs.len() < sample {
        return Ok(best_model);
    }

    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15 ^ ((dof as u64) << 32) ^ (pairs.len() as u64);
    let (mut sub, mut w, mut picked) = ([pairs[0]; 12], [1.0; 12], [0usize; 12]);
    for trial in 0..trials {
        if trial % 16 == 0 {
            check_cancel(stop)?;
        }
        for slot in 0..sample {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let mut idx = (rng as usize) % pairs.len();
            while picked[..slot].contains(&idx) {
                idx = (idx + 1) % pairs.len();
            }
            picked[slot] = idx;
            (sub[slot], w[slot]) = (pairs[idx], pairs[idx].q);
        }
        if let Some(sol) = fit_weighted(tier, &sub[..sample], &w[..sample], norm) {
            let loss = score(&sol.model);
            if loss < best_loss {
                (best_loss, best_model) = (loss, Some(sol.model));
            }
        }
    }
    Ok(best_model)
}

fn evaluate_loo(
    tier: Tier,
    pairs: &[Pair],
    weights: &[f64],
    norm: &FrameNorm,
    sol: &FitSolution,
) -> Option<f64> {
    let mut loo_sum = 0.0;
    if tier.spec().coupled {
        for (p, &w) in pairs.iter().zip(weights.iter()) {
            let (rx, ry) = coupled_basis(tier, p.uv, norm.rot);
            let (zx, zy) = (
                forward_solve(&sol.chol, &rx, sol.dim),
                forward_solve(&sol.chol, &ry, sol.dim),
            );
            let h00 = w * zx[..sol.dim].iter().map(|v| v * v).sum::<f64>();
            let h11 = w * zy[..sol.dim].iter().map(|v| v * v).sum::<f64>();
            let h01 = w * zx[..sol.dim]
                .iter()
                .zip(&zy[..sol.dim])
                .map(|(a, b)| a * b)
                .sum::<f64>();
            let lam_max = 0.5 * ((h00 + h11) + ((h00 - h11).powi(2) + 4.0 * h01 * h01).sqrt());
            let (a, d) = (1.0 - h00, 1.0 - h11);
            let det = a * d - h01 * h01;
            if !lam_max.is_finite() || lam_max >= MAX_LEVERAGE || det <= 1e-6 {
                return None;
            }
            let [ex, ey] = pair_err(&sol.model, p);
            let (lx, ly) = ((d * ex + h01 * ey) / det, (h01 * ex + a * ey) / det);
            loo_sum += lx * lx + ly * ly;
        }
    } else {
        for (p, &w) in pairs.iter().zip(weights.iter()) {
            let z = forward_solve(&sol.chol, &decoupled_basis(p.uv, sol.dim), sol.dim);
            let h = w * z[..sol.dim].iter().map(|v| v * v).sum::<f64>();
            if !h.is_finite() || h >= MAX_LEVERAGE {
                return None;
            }
            loo_sum += pair_err_sq(&sol.model, p) / (1.0 - h).powi(2);
        }
    }
    let rms = (loo_sum / pairs.len() as f64).sqrt();
    rms.is_finite().then_some(rms)
}

fn check_spatial_distribution(tier: Tier, pairs: &[Pair], norm: &FrameNorm) -> bool {
    let [_, _, _, _, _, min_cells, min_quads] = tier.spec().counts;
    let [min_sx, min_sy, min_std, min_r] = tier.spec().spatial;
    let (mut cells, mut quads) = ([false; 9], [false; 4]);
    let (mut lo_x, mut hi_x, mut lo_y, mut hi_y) = (1.0f64, 0.0f64, 1.0f64, 0.0f64);
    let (mut lo_r, mut hi_r, mut sx, mut sy) = (f64::INFINITY, 0.0f64, 0.0, 0.0);

    for p in pairs {
        let fx = f64::from(p.r[0] / norm.ref_size[0]).clamp(0.0, 1.0);
        let fy = f64::from(p.r[1] / norm.ref_size[1]).clamp(0.0, 1.0);
        (lo_x, hi_x, lo_y, hi_y) = (lo_x.min(fx), hi_x.max(fx), lo_y.min(fy), hi_y.max(fy));
        (sx, sy) = (sx + fx, sy + fy);
        let r = p.uv[0].hypot(p.uv[1]);
        (lo_r, hi_r) = (lo_r.min(r), hi_r.max(r));
        cells[(fy * 3.0).min(2.999) as usize * 3 + (fx * 3.0).min(2.999) as usize] = true;
        quads[usize::from(fy >= 0.5) * 2 + usize::from(fx >= 0.5)] = true;
    }
    if cells.into_iter().filter(|&b| b).count() < min_cells
        || quads.into_iter().filter(|&b| b).count() < min_quads
        || (hi_x - lo_x) < min_sx
        || (hi_y - lo_y) < min_sy
        || (hi_r - lo_r) < min_r
    {
        return false;
    }

    let n = pairs.len() as f64;
    let (mx, my) = (sx / n, sy / n);
    let (mut cxx, mut cxy, mut cyy) = (0.0, 0.0, 0.0);
    for p in pairs {
        let dx = f64::from(p.r[0] / norm.ref_size[0]) - mx;
        let dy = f64::from(p.r[1] / norm.ref_size[1]) - my;
        (cxx, cxy, cyy) = (cxx + dx * dx, cxy + dx * dy, cyy + dy * dy);
    }
    let (cxx, cxy, cyy) = (cxx / n, cxy / n, cyy / n);
    let lam_min = 0.5 * ((cxx + cyy) - ((cxx - cyy).powi(2) + 4.0 * cxy * cxy).sqrt());
    lam_min > 0.0 && lam_min.sqrt() >= min_std
}

fn check_geometry(model: &Model, pairs: &[Pair], norm: &FrameNorm) -> bool {
    let max_inlier_shift = pairs.iter().fold(0.0f64, |acc, p| {
        let [dx, dy] = model.residual(p.r[0], p.r[1]);
        acc.max(f64::from(dx).hypot(f64::from(dy)))
    });
    let edge = f64::from(norm.donor_edge);
    let max_shift = (max_inlier_shift * 3.5).max(edge * 0.04).min(edge * 0.12);
    let max_x = (norm.ref_size[0] - 1.0).max(0.0);
    let max_y = (norm.ref_size[1] - 1.0).max(0.0);

    for gy in 0..9 {
        let y = max_y * (gy as f32 / 8.0);
        for gx in 0..9 {
            let x = max_x * (gx as f32 / 8.0);
            let [mx, my] = model.map(x, y);
            let [dx, dy] = model.residual(x, y);
            let shift = f64::from(dx).hypot(f64::from(dy));
            let det_ratio = model.jacobian_det(x, y) / norm.base_scale_sq;
            if !mx.is_finite()
                || !my.is_finite()
                || !shift.is_finite()
                || shift > max_shift
                || !(0.50..=2.00).contains(&det_ratio)
            {
                return false;
            }
        }
    }
    true
}

fn bic(rms: f64, n: usize, dof: f64) -> f64 {
    let n2 = 2.0 * n as f64;
    n2 * rms.max(BIC_RMS_FLOOR).powi(2).ln() + dof * n2.ln()
}

fn fit_tier_robust(
    tier: Tier,
    ctx: &FitContext<'_>,
    initial_pairs: &[Pair],
    seeds: &[Model],
    stop: &AtomicBool,
) -> Result<Option<(Option<Candidate>, Model)>, Error> {
    let min_inliers = tier.min_inliers();
    let tau = f64::from((ctx.norm.donor_edge * 0.0025).clamp(1.5, 4.0));
    let Some(seed) = ransac_seed(tier, initial_pairs, ctx.norm, tau * tau, seeds, stop)? else {
        return Ok(None);
    };
    check_cancel(stop)?;

    let Some((rough, rough_sigma)) = refine_irls(tier, initial_pairs, seed, ctx.norm, 8) else {
        return Ok(None);
    };
    let r_refine = (4.5 * rough_sigma as f32).clamp(2.5, ctx.r_init);
    let rematched = ctx.donor_index.match_mutual(
        ctx.reference,
        |x, y| rough.model.map(x, y),
        r_refine,
        ctx.norm,
    );
    check_cancel(stop)?;
    if rematched.len() < min_inliers {
        return Ok(Some((None, rough.model)));
    }

    let Some((refined, refined_sigma)) = refine_irls(tier, &rematched, rough.model, ctx.norm, 5)
    else {
        return Ok(Some((None, rough.model)));
    };
    let max_err = f64::from((ctx.norm.donor_edge * 0.003).clamp(2.0, 6.0));
    let thresh = (3.5 * refined_sigma).clamp(0.35, max_err);
    let inliers: Vec<Pair> = rematched
        .into_iter()
        .filter(|p| pair_err_sq(&refined.model, p) <= thresh * thresh)
        .collect();

    let area = (f64::from(ctx.norm.donor_size[0]) * f64::from(ctx.norm.donor_size[1])).max(1.0);
    let chance = (ctx.ref_count * ctx.donor_count) as f64 * PI * thresh * thresh / area;
    let min_sig = (chance + 5.0 * chance.sqrt()).ceil() as usize;
    let min_req = min_inliers.max(ctx.base_support * 85 / 100).max(min_sig);
    if inliers.len() < min_req || !check_spatial_distribution(tier, &inliers, ctx.norm) {
        return Ok(Some((None, refined.model)));
    }

    let weights = spatial_weights(&inliers, ctx.norm);
    let Some(final_sol) = fit_weighted(tier, &inliers, &weights, ctx.norm) else {
        return Ok(Some((None, refined.model)));
    };
    let Some(loo_rms) = evaluate_loo(tier, &inliers, &weights, ctx.norm, &final_sol) else {
        return Ok(Some((None, refined.model)));
    };

    let n = inliers.len();
    let base_rms = (inliers
        .iter()
        .map(|p| p.e[0].powi(2) + p.e[1].powi(2))
        .sum::<f64>()
        / n as f64)
        .sqrt();
    let model_rms = (inliers
        .iter()
        .map(|p| pair_err_sq(&final_sol.model, p))
        .sum::<f64>()
        / n as f64)
        .sqrt();
    let max_good = f64::from((ctx.norm.donor_edge * 0.002).clamp(1.5, 4.0));
    let dof = tier.dof() as f64;
    let bic_gain = bic(base_rms, n, 4.0) - bic(loo_rms, n, dof);

    let accepted = loo_rms <= max_good
        && loo_rms <= base_rms * MIN_LOO_RATIO
        && (base_rms - loo_rms) >= MIN_LOO_GAIN_PX
        && loo_rms <= model_rms.max(0.05) * 1.50
        && bic_gain >= MIN_BIC_GAIN
        && check_geometry(&final_sol.model, &inliers, ctx.norm);
    if !accepted {
        return Ok(Some((None, refined.model)));
    }

    let mut model = final_sol.model;
    model.rms = model_rms as f32;
    model.matches = n;
    Ok(Some((
        Some(Candidate {
            tier,
            model,
            base_rms,
            loo_rms,
            score: bic(loo_rms, n, dof) / (2.0 * n as f64),
        }),
        model,
    )))
}
