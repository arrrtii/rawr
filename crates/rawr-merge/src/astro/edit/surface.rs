//! Robust per-channel 2D planar and curved surface regression on normalized
//! sky samples, with rank-revealing curvature selection and extrapolation guards.
use super::{
    EditError, check,
    gradient::{Rgb, Sky, max_abs, median},
    samples::NormSample,
};
use std::sync::atomic::AtomicBool;

/// Minimum 2D covariance minor eigenvalue for noncollinear sample points.
const MIN_COVAR_EIG: f64 = 1e-4;
/// Minimum ratio of minor to major 2D covariance eigenvalue for noncollinear points.
const MIN_COVAR_RATIO: f64 = 1e-3;
/// Minimum eigenvalue of a whitened, residualized quadratic mode to be considered supported.
const MIN_QUAD_EIG: f64 = 0.08;
/// Minimum fraction of visible sky span required on both axes before enabling curvature.
const MIN_CURVE_COVERAGE: f64 = 0.35;

/// Per-channel 2D quadratic surface in normalized `[0, 1]^2` image coordinates:
/// `a0 + au*u + av*v + auu*u^2 + auv*u*v + avv*v^2`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Poly2D {
    a0: [f64; 3],
    au: [f64; 3],
    av: [f64; 3],
    auu: [f64; 3],
    auv: [f64; 3],
    avv: [f64; 3],
}

impl Poly2D {
    pub(super) fn eval(&self, u: f64, v: f64) -> Rgb {
        std::array::from_fn(|c| {
            (self.a0[c]
                + self.au[c] * u
                + self.av[c] * v
                + self.auu[c] * u * u
                + self.auv[c] * u * v
                + self.avv[c] * v * v) as f32
        })
    }

    pub(super) fn residual(&self, sample: &NormSample) -> f32 {
        let expected = self.eval(sample.u, sample.v);
        max_abs(std::array::from_fn(|c| sample.rgb[c] - expected[c]))
    }

    pub(super) fn to_sky(self, width: usize, height: usize, noise: f32) -> Sky {
        let du = 1.0 / width as f64;
        let dv = 1.0 / height as f64;
        let u0 = 0.5 * du;
        let v0 = 0.5 * dv;
        let origin = std::array::from_fn(|c| {
            (self.a0[c]
                + self.au[c] * u0
                + self.av[c] * v0
                + self.auu[c] * u0 * u0
                + self.auv[c] * u0 * v0
                + self.avv[c] * v0 * v0) as f32
        });
        let dx = std::array::from_fn(|c| {
            ((self.au[c] + 2.0 * self.auu[c] * u0 + self.auv[c] * v0) * du) as f32
        });
        let dy = std::array::from_fn(|c| {
            ((self.av[c] + self.auv[c] * u0 + 2.0 * self.avv[c] * v0) * dv) as f32
        });
        let dxx = std::array::from_fn(|c| (self.auu[c] * du * du) as f32);
        let dxy = std::array::from_fn(|c| (self.auv[c] * du * dv) as f32);
        let dyy = std::array::from_fn(|c| (self.avv[c] * dv * dv) as f32);
        Sky::from_terms(origin, dx, dy, dxx, dxy, dyy, noise)
    }
}

struct Whiten2D {
    w_sum: f64,
    s_pu: f64,
    t_p: f64,
    s_qu: f64,
    s_qv: f64,
    t_q: f64,
}

impl Whiten2D {
    fn from_samples(samples: &[NormSample], weights: &[f64]) -> Option<Self> {
        let (w_sum, u0, v0, suu, suv, svv) = covariance_2d(samples, weights)?;
        if !is_well_conditioned_2d(suu, suv, svv, MIN_COVAR_EIG * 0.5, MIN_COVAR_RATIO * 0.5) {
            return None;
        }
        let l00 = suu.sqrt();
        let l10 = suv / l00;
        let l11_sq = svv - l10 * l10;
        if l11_sq <= 1e-10 {
            return None;
        }
        let l11 = l11_sq.sqrt();
        let s_pu = 1.0 / l00;
        let t_p = -u0 / l00;
        Some(Self {
            w_sum,
            s_pu,
            t_p,
            s_qu: -l10 * s_pu / l11,
            s_qv: 1.0 / l11,
            t_q: (-v0 - l10 * t_p) / l11,
        })
    }

    #[inline]
    fn map(&self, u: f64, v: f64) -> (f64, f64) {
        (
            self.s_pu * u + self.t_p,
            self.s_qu * u + self.s_qv * v + self.t_q,
        )
    }

    fn expand_channel(&self, k0: f64, kp: f64, kq: f64, [kpp, kpq, kqq]: [f64; 3]) -> [f64; 6] {
        let a0 = k0
            + kp * self.t_p
            + kq * self.t_q
            + kpp * self.t_p * self.t_p
            + kpq * self.t_p * self.t_q
            + kqq * self.t_q * self.t_q;
        let au = kp * self.s_pu
            + kq * self.s_qu
            + kpp * 2.0 * self.s_pu * self.t_p
            + kpq * (self.s_pu * self.t_q + self.t_p * self.s_qu)
            + kqq * 2.0 * self.s_qu * self.t_q;
        let av = kq * self.s_qv + kpq * (self.t_p * self.s_qv) + kqq * 2.0 * self.s_qv * self.t_q;
        let auu = kpp * self.s_pu * self.s_pu
            + kpq * (self.s_pu * self.s_qu)
            + kqq * self.s_qu * self.s_qu;
        let auv = kpq * (self.s_pu * self.s_qv) + kqq * 2.0 * self.s_qu * self.s_qv;
        let avv = kqq * self.s_qv * self.s_qv;
        [a0, au, av, auu, auv, avv]
    }
}

pub(super) fn fit_plane(
    samples: &[NormSample],
    noise: f32,
    cancel: &AtomicBool,
) -> Result<Option<Poly2D>, EditError> {
    let n = samples.len();
    let ones = vec![1.0f64; n];
    let Some(ols) = solve_weighted_plane(samples, &ones, MIN_COVAR_EIG, MIN_COVAR_RATIO) else {
        return Ok(None);
    };
    if n == 3 {
        return Ok(Some(ols));
    }
    let mut plane = if n >= 5 {
        init_robust_plane(samples, cancel)?.unwrap_or(ols)
    } else {
        ols
    };
    let delta = f64::from((0.5 * noise).max(1e-7));
    let mut weights = vec![1.0f64; n];
    for _ in 0..6 {
        check(cancel)?;
        for (w, s) in weights.iter_mut().zip(samples) {
            *w = 1.0 / f64::from(plane.residual(s)).hypot(delta);
        }
        let Some(next) = solve_weighted_plane(
            samples,
            &weights,
            MIN_COVAR_EIG * 0.5,
            MIN_COVAR_RATIO * 0.5,
        ) else {
            break;
        };
        plane = next;
    }
    if n >= 5 {
        let mut errs = Vec::with_capacity(n);
        for _ in 0..6 {
            check(cancel)?;
            errs.clear();
            errs.extend(samples.iter().map(|s| plane.residual(s)));
            let cutoff = (3.5 * median(&mut errs)).max(4.5 * noise);
            let active = tukey_weights(samples, &plane, cutoff, &mut weights);
            if active < 3.5 {
                break;
            }
            let Some(next) =
                solve_weighted_plane(samples, &weights, MIN_COVAR_EIG, MIN_COVAR_RATIO * 0.5)
            else {
                break;
            };
            plane = next;
        }
    }
    Ok(Some(plane))
}

pub(super) fn fit_quadratic(
    samples: &[NormSample],
    plane: Poly2D,
    sky_bounds: [f64; 4],
    noise: f32,
    cancel: &AtomicBool,
) -> Result<Option<Poly2D>, EditError> {
    let n = samples.len();
    if n < 6 {
        return Ok(None);
    }
    let mut plane_errs: Vec<f32> = samples.iter().map(|s| plane.residual(s)).collect();
    plane_errs.sort_unstable_by(f32::total_cmp);
    let plane_med = plane_errs[n / 2];
    let plane_hi = plane_errs[n - 2];
    let needs_curve = if n == 6 {
        plane_hi > 2.5 * noise
    } else {
        plane_med > 2.0 * noise || plane_errs[n - 3] > 2.5 * noise
    };
    if !needs_curve || !has_curve_coverage(samples, sky_bounds) {
        return Ok(None);
    }

    let mut weights = vec![1.0f64; n];
    let Some((mut quad, mut d_eff)) = solve_weighted_quadratic(samples, &weights) else {
        return Ok(None);
    };
    let delta = f64::from((0.5 * noise).max(1e-7));
    for _ in 0..8 {
        check(cancel)?;
        for (w, s) in weights.iter_mut().zip(samples) {
            *w = 1.0 / f64::from(quad.residual(s)).hypot(delta);
        }
        let Some((next, next_d)) = solve_weighted_quadratic(samples, &weights) else {
            break;
        };
        if next_d < d_eff {
            break;
        }
        quad = next;
        d_eff = next_d;
    }
    if n >= 3 + d_eff + 2 {
        let mut errs = Vec::with_capacity(n);
        for _ in 0..6 {
            check(cancel)?;
            errs.clear();
            errs.extend(samples.iter().map(|s| quad.residual(s)));
            let cutoff = (3.5 * median(&mut errs)).max(4.5 * noise);
            let active = tukey_weights(samples, &quad, cutoff, &mut weights);
            if active < (3 + d_eff) as f64 + 0.5 {
                break;
            }
            let Some((next, next_d)) = solve_weighted_quadratic(samples, &weights) else {
                break;
            };
            if next_d < d_eff {
                break;
            }
            quad = next;
        }
    }

    let mut quad_errs: Vec<f32> = samples.iter().map(|s| quad.residual(s)).collect();
    quad_errs.sort_unstable_by(f32::total_cmp);
    let quad_med = quad_errs[n / 2];
    let quad_hi = quad_errs[n - 2];
    let improved = if n == 6 {
        quad_hi < 0.6 * plane_hi
    } else {
        (plane_med > 2.0 * noise && quad_med < 0.65 * plane_med)
            || (plane_errs[n - 3] > 2.5 * noise && quad_errs[n - 3] < 0.6 * plane_errs[n - 3])
    };
    if !improved || !within_extrapolation_bounds(&quad, samples, sky_bounds, quad_med, noise) {
        return Ok(None);
    }
    Ok(Some(quad))
}

fn has_curve_coverage(samples: &[NormSample], sky_bounds: [f64; 4]) -> bool {
    let (mut u_min, mut u_max, mut v_min, mut v_max) = (1.0f64, 0.0f64, 1.0f64, 0.0f64);
    for s in samples {
        u_min = u_min.min(s.u);
        u_max = u_max.max(s.u);
        v_min = v_min.min(s.v);
        v_max = v_max.max(s.v);
    }
    let sky_u_span = (sky_bounds[1] - sky_bounds[0]).max(1e-6);
    let sky_v_span = (sky_bounds[3] - sky_bounds[2]).max(1e-6);
    (u_max - u_min) >= MIN_CURVE_COVERAGE * sky_u_span
        && (v_max - v_min) >= MIN_CURVE_COVERAGE * sky_v_span
}

fn tukey_weights(samples: &[NormSample], poly: &Poly2D, cutoff: f32, weights: &mut [f64]) -> f64 {
    let mut active = 0.0;
    for (w, s) in weights.iter_mut().zip(samples) {
        let r = f64::from(poly.residual(s) / cutoff);
        *w = if r >= 1.0 { 0.0 } else { (1.0 - r * r).powi(2) };
        active += *w;
    }
    active
}

fn covariance_2d(
    samples: &[NormSample],
    weights: &[f64],
) -> Option<(f64, f64, f64, f64, f64, f64)> {
    let (mut w_sum, mut u_sum, mut v_sum) = (0.0, 0.0, 0.0);
    for (s, &w) in samples.iter().zip(weights) {
        w_sum += w;
        u_sum += w * s.u;
        v_sum += w * s.v;
    }
    if w_sum <= 0.0 {
        return None;
    }
    let u0 = u_sum / w_sum;
    let v0 = v_sum / w_sum;
    let (mut suu, mut suv, mut svv) = (0.0, 0.0, 0.0);
    for (s, &w) in samples.iter().zip(weights) {
        let du = s.u - u0;
        let dv = s.v - v0;
        suu += w * du * du;
        suv += w * du * dv;
        svv += w * dv * dv;
    }
    Some((w_sum, u0, v0, suu / w_sum, suv / w_sum, svv / w_sum))
}

fn is_well_conditioned_2d(suu: f64, suv: f64, svv: f64, min_eig: f64, min_ratio: f64) -> bool {
    let trace = suu + svv;
    let disc = ((suu - svv).powi(2) + 4.0 * suv * suv).sqrt();
    let lam_min = 0.5 * (trace - disc);
    let lam_max = 0.5 * (trace + disc);
    lam_min >= min_eig && lam_max > 0.0 && (lam_min / lam_max) >= min_ratio
}

fn solve_weighted_plane(
    samples: &[NormSample],
    weights: &[f64],
    min_eig: f64,
    min_ratio: f64,
) -> Option<Poly2D> {
    let (w_sum, u0, v0, suu, suv, svv) = covariance_2d(samples, weights)?;
    if !is_well_conditioned_2d(suu, suv, svv, min_eig, min_ratio) {
        return None;
    }
    let det = suu * svv - suv * suv;
    if det <= 1e-12 {
        return None;
    }
    let mut z0 = [0.0f64; 3];
    for (s, &w) in samples.iter().zip(weights) {
        for c in 0..3 {
            z0[c] += w * f64::from(s.rgb[c]);
        }
    }
    for z in &mut z0 {
        *z /= w_sum;
    }
    let (mut suz, mut svz) = ([0.0f64; 3], [0.0f64; 3]);
    for (s, &w) in samples.iter().zip(weights) {
        let du = s.u - u0;
        let dv = s.v - v0;
        for c in 0..3 {
            let dz = f64::from(s.rgb[c]) - z0[c];
            suz[c] += w * du * dz;
            svz[c] += w * dv * dz;
        }
    }
    let (mut a0, mut au, mut av) = ([0.0f64; 3], [0.0f64; 3], [0.0f64; 3]);
    for c in 0..3 {
        let ux = suz[c] / w_sum;
        let vy = svz[c] / w_sum;
        au[c] = (ux * svv - vy * suv) / det;
        av[c] = (vy * suu - ux * suv) / det;
        a0[c] = z0[c] - au[c] * u0 - av[c] * v0;
    }
    Some(Poly2D {
        a0,
        au,
        av,
        auu: [0.0; 3],
        auv: [0.0; 3],
        avv: [0.0; 3],
    })
}

fn plane_from_triangle(a: &NormSample, b: &NormSample, c: &NormSample) -> Option<Poly2D> {
    let (du1, dv1) = (b.u - a.u, b.v - a.v);
    let (du2, dv2) = (c.u - a.u, c.v - a.v);
    let det = du1 * dv2 - du2 * dv1;
    if det.abs() < 1e-3 {
        return None;
    }
    let inv = 1.0 / det;
    let (mut a0, mut au, mut av) = ([0.0; 3], [0.0; 3], [0.0; 3]);
    for ch in 0..3 {
        let dz1 = f64::from(b.rgb[ch]) - f64::from(a.rgb[ch]);
        let dz2 = f64::from(c.rgb[ch]) - f64::from(a.rgb[ch]);
        au[ch] = (dz1 * dv2 - dz2 * dv1) * inv;
        av[ch] = (du1 * dz2 - du2 * dz1) * inv;
        a0[ch] = f64::from(a.rgb[ch]) - au[ch] * a.u - av[ch] * a.v;
    }
    Some(Poly2D {
        a0,
        au,
        av,
        auu: [0.0; 3],
        auv: [0.0; 3],
        avv: [0.0; 3],
    })
}

fn init_robust_plane(
    samples: &[NormSample],
    cancel: &AtomicBool,
) -> Result<Option<Poly2D>, EditError> {
    let n = samples.len();
    let k_rank = 3 + (n - 4) / 2;
    let mut residuals = Vec::with_capacity(n);
    let mut best: Option<(f32, Poly2D)> = None;
    let mut eval_triple = |i: usize, j: usize, k: usize| {
        let Some(candidate) = plane_from_triangle(&samples[i], &samples[j], &samples[k]) else {
            return;
        };
        residuals.clear();
        residuals.extend(samples.iter().map(|s| candidate.residual(s)));
        let score = *residuals.select_nth_unstable_by(k_rank, f32::total_cmp).1;
        if best.is_none_or(|(best_score, _)| score < best_score) {
            best = Some((score, candidate));
        }
    };
    if n <= 18 {
        for i in 0..n {
            check(cancel)?;
            for j in (i + 1)..n {
                for k in (j + 1)..n {
                    eval_triple(i, j, k);
                }
            }
        }
    } else {
        for t in 0..200usize {
            check(cancel)?;
            let i = (t * 7) % n;
            let j = (i + 1 + (t * 13) % (n - 1)) % n;
            let mut k = (j + 1 + (t * 29) % (n - 1)) % n;
            if k == i {
                k = (k + 1) % n;
            }
            if k == j {
                k = (k + 1) % n;
            }
            if i != j && j != k && i != k {
                eval_triple(i, j, k);
            }
        }
    }
    Ok(best.map(|(_, p)| p))
}

fn solve_weighted_quadratic(samples: &[NormSample], weights: &[f64]) -> Option<(Poly2D, usize)> {
    let whiten = Whiten2D::from_samples(samples, weights)?;
    let n = samples.len();
    let mut pq = Vec::with_capacity(n);
    let (mut c0, mut cp, mut cq) = ([0.0f64; 3], [0.0f64; 3], [0.0f64; 3]);
    for (s, &w) in samples.iter().zip(weights) {
        let (p, q) = whiten.map(s.u, s.v);
        pq.push((p, q));
        let m = [p * p, p * q, q * q];
        for k in 0..3 {
            c0[k] += w * m[k];
            cp[k] += w * p * m[k];
            cq[k] += w * q * m[k];
        }
    }
    for k in 0..3 {
        c0[k] /= whiten.w_sum;
        cp[k] /= whiten.w_sum;
        cq[k] /= whiten.w_sum;
    }

    let mut gram = [[0.0f64; 3]; 3];
    let (mut b0, mut bp, mut bq) = ([0.0f64; 3], [0.0f64; 3], [0.0f64; 3]);
    let mut rhs = [[0.0f64; 3]; 3];
    for ((&(p, q), s), &w) in pq.iter().zip(samples).zip(weights) {
        if w <= 0.0 {
            continue;
        }
        let m = [p * p, p * q, q * q];
        let r = std::array::from_fn::<f64, 3, _>(|k| m[k] - c0[k] - cp[k] * p - cq[k] * q);
        for a in 0..3 {
            for b in 0..3 {
                gram[a][b] += w * r[a] * r[b];
            }
        }
        for ch in 0..3 {
            let z = f64::from(s.rgb[ch]);
            b0[ch] += w * z;
            bp[ch] += w * p * z;
            bq[ch] += w * q * z;
            for k in 0..3 {
                rhs[ch][k] += w * r[k] * z;
            }
        }
    }
    for row in &mut gram {
        for cell in row {
            *cell /= whiten.w_sum;
        }
    }
    for ch in 0..3 {
        b0[ch] /= whiten.w_sum;
        bp[ch] /= whiten.w_sum;
        bq[ch] /= whiten.w_sum;
        for cell in &mut rhs[ch] {
            *cell /= whiten.w_sum;
        }
    }

    let (eigs, vecs) = jacobi_eigen_3x3(gram);
    let supported = eigs.iter().filter(|&&lam| lam >= MIN_QUAD_EIG).count();
    if supported == 0 {
        return None;
    }

    let mut poly = Poly2D {
        a0: [0.0; 3],
        au: [0.0; 3],
        av: [0.0; 3],
        auu: [0.0; 3],
        auv: [0.0; 3],
        avv: [0.0; 3],
    };
    for ch in 0..3 {
        let mut gamma = [0.0f64; 3];
        for j in 0..3 {
            if eigs[j] < MIN_QUAD_EIG {
                continue;
            }
            let proj = (0..3).map(|k| vecs[k][j] * rhs[ch][k]).sum::<f64>() / eigs[j];
            for k in 0..3 {
                gamma[k] += proj * vecs[k][j];
            }
        }
        let k0 = b0[ch] - dot3(gamma, c0);
        let kp = bp[ch] - dot3(gamma, cp);
        let kq = bq[ch] - dot3(gamma, cq);
        let [a0, au, av, auu, auv, avv] = whiten.expand_channel(k0, kp, kq, gamma);
        poly.a0[ch] = a0;
        poly.au[ch] = au;
        poly.av[ch] = av;
        poly.auu[ch] = auu;
        poly.auv[ch] = auv;
        poly.avv[ch] = avv;
    }
    Some((poly, supported))
}

fn within_extrapolation_bounds(
    quad: &Poly2D,
    samples: &[NormSample],
    sky_bounds: [f64; 4],
    quad_med: f32,
    noise: f32,
) -> bool {
    let inlier_limit = (4.0 * quad_med).max(6.0 * noise);
    let mut s_min = [f32::INFINITY; 3];
    let mut s_max = [f32::NEG_INFINITY; 3];
    let mut used = 0usize;
    for s in samples {
        if quad.residual(s) <= inlier_limit {
            for c in 0..3 {
                s_min[c] = s_min[c].min(s.rgb[c]);
                s_max[c] = s_max[c].max(s.rgb[c]);
            }
            used += 1;
        }
    }
    if used < 3 {
        for s in samples {
            for c in 0..3 {
                s_min[c] = s_min[c].min(s.rgb[c]);
                s_max[c] = s_max[c].max(s.rgb[c]);
            }
        }
    }
    let margin = std::array::from_fn::<f32, 3, _>(|c| {
        let spread = (s_max[c] - s_min[c]).max(noise);
        2.5 * spread + 8.0 * noise
    });
    for iy in 0..=4 {
        let v = sky_bounds[2] + (iy as f64 / 4.0) * (sky_bounds[3] - sky_bounds[2]);
        for ix in 0..=4 {
            let u = sky_bounds[0] + (ix as f64 / 4.0) * (sky_bounds[1] - sky_bounds[0]);
            let val = quad.eval(u, v);
            for c in 0..3 {
                if !val[c].is_finite()
                    || val[c] > s_max[c] + margin[c]
                    || val[c] < s_min[c] - margin[c]
                {
                    return false;
                }
            }
        }
    }
    true
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn jacobi_eigen_3x3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..18 {
        let (mut p, mut q) = (0usize, 1usize);
        let mut best = a[0][1].abs();
        if a[0][2].abs() > best {
            best = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > best {
            best = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if best <= 1e-14 {
            break;
        }
        let tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let apq = a[p][q];
        a[p][p] -= t * apq;
        a[q][q] += t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        let r = 3 - p - q;
        let (arp, arq) = (a[r][p], a[r][q]);
        a[r][p] = c * arp - s * arq;
        a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq;
        a[q][r] = a[r][q];
        for row in &mut v {
            let (vp, vq) = (row[p], row[q]);
            row[p] = c * vp - s * vq;
            row[q] = s * vp + c * vq;
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}
