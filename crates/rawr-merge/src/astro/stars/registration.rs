//! Blind registration from bright star geometry. Rank possible partners by
//! matching oriented triangles, then verify the transform against independent
//! points before least-squares fitting on a much larger catalog.
use super::{Alignment, MAX_STARS, Report, Star, check};
use std::sync::atomic::AtomicBool;

const ANCHORS: usize = 32;
const REJECT: &str = "No reliable star alignment";

#[derive(Clone, Copy)]
struct Triangle {
    vertex: [usize; 3],
    length: f32,
    sides: [f32; 2],
}

fn distance(a: Star, b: Star) -> f32 {
    (a.x - b.x).powi(2) + (a.y - b.y).powi(2)
}

fn triangles(stars: &[Star], edge: f32) -> Vec<Triangle> {
    let mut list = Vec::new();
    for i in 0..stars.len() {
        for j in i + 1..stars.len() {
            let ij = distance(stars[i], stars[j]);
            for k in j + 1..stars.len() {
                let ik = distance(stars[i], stars[k]);
                let jk = distance(stars[j], stars[k]);
                let (mut vertex, den) = if ij >= ik.max(jk) {
                    ([i, j, k], ij)
                } else if ik >= jk {
                    ([i, k, j], ik)
                } else {
                    ([j, k, i], jk)
                };
                if den < (0.07 * edge).max(8.).powi(2) {
                    continue;
                }
                let [a, b, c] = vertex.map(|v| stars[v]);
                let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
                if area.abs() < 0.09 * den {
                    continue;
                }
                if area < 0. {
                    vertex.swap(0, 1);
                }
                let sides = [vertex[0], vertex[1]].map(|v| (distance(stars[v], c) / den).sqrt());
                list.push(Triangle {
                    vertex,
                    length: den.sqrt(),
                    sides,
                });
            }
        }
    }
    list
}

fn votes(
    source: &[Star],
    target: &[Star],
    params: &Params,
    cancel: &AtomicBool,
) -> Result<Vec<(usize, usize)>, String> {
    let src = triangles(source, params.edge / params.scale);
    let mut dst = triangles(target, params.edge);
    dst.sort_unstable_by(|a, b| a.sides[0].total_cmp(&b.sides[0]));
    let mut votes = [[0f32; ANCHORS]; ANCHORS];
    for (i, t) in src.iter().enumerate() {
        if i % 64 == 0 {
            check(cancel)?;
        }
        let length = t.length * params.scale;
        let tolerance = (params.radius / length).clamp(0.0015, 0.038);
        let start = dst.partition_point(|v| v.sides[0] < t.sides[0] - tolerance);
        for u in &dst[start..] {
            let d0 = u.sides[0] - t.sides[0];
            if d0 > tolerance {
                break;
            }
            let d1 = u.sides[1] - t.sides[1];
            if d1.abs() > tolerance || (length - u.length).abs() > 0.15 * length {
                continue;
            }
            let residual = (d0 * d0 + d1 * d1) / (tolerance * tolerance);
            let weight = length / (1. + 8. * residual);
            for (s, d) in t.vertex.into_iter().zip(u.vertex) {
                votes[s][d] += weight;
            }
        }
    }
    let mut candidates = Vec::new();
    for (i, row) in votes.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            if v > 0. {
                candidates.push((v, i, j));
            }
        }
    }
    candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    Ok(candidates
        .into_iter()
        .take(32)
        .map(|(_, i, j)| (i, j))
        .collect())
}

struct Params {
    scale: f32,
    edge: f32,
    radius: f32,
}

impl Params {
    fn plausible(&self, t: Alignment) -> bool {
        let scale = (t.a * t.a + t.b * t.b).sqrt() / self.scale;
        (0.85..=1.15).contains(&scale)
    }
}

fn seed([p, q]: [Star; 2], [r, s]: [Star; 2]) -> Alignment {
    let (x, y) = (q.x - p.x, q.y - p.y);
    let (u, v) = (s.x - r.x, s.y - r.y);
    let n = x * x + y * y;
    let a = (x * u + y * v) / n;
    let b = (x * v - y * u) / n;
    Alignment {
        a,
        b,
        dx: r.x - a * p.x + b * p.y,
        dy: r.y - b * p.x - a * p.y,
        matches: 0,
        rms: 0.,
    }
}

#[derive(Clone, Copy)]
struct Pair {
    base: Star,
    donor: Star,
}

fn fit(pairs: &[Pair]) -> Option<Alignment> {
    if pairs.len() < 4 {
        return None;
    }
    let n = pairs.len() as f64;
    let (mut x, mut y, mut u, mut v) = (0., 0., 0., 0.);
    let (mut sum, mut dot, mut cross) = (0., 0., 0.);
    for pair in pairs {
        let px = f64::from(pair.base.x);
        let py = f64::from(pair.base.y);
        let qx = f64::from(pair.donor.x);
        let qy = f64::from(pair.donor.y);
        x += px;
        y += py;
        u += qx;
        v += qy;
        sum += px * px + py * py;
        dot += px * qx + py * qy;
        cross += px * qy - py * qx;
    }
    let den = sum - (x * x + y * y) / n;
    if den < n * 4. {
        return None;
    }
    let a = (dot - (x * u + y * v) / n) / den;
    let b = (cross - (x * v - y * u) / n) / den;
    let dx = (u - a * x + b * y) / n;
    let dy = (v - b * x - a * y) / n;
    let mut t = Alignment {
        a: a as f32,
        b: b as f32,
        dx: dx as f32,
        dy: dy as f32,
        matches: pairs.len(),
        rms: 0.,
    };
    let mut residual = 0.;
    let mut farthest = 0f32;
    let mut spread = 0f32;
    let mut axis = [0.; 2];
    let center = [(u / n) as f32, (v / n) as f32];
    for pair in pairs {
        let [xp, yp] = t.map(pair.base.x, pair.base.y);
        residual += (xp - pair.donor.x).powi(2) + (yp - pair.donor.y).powi(2);
        let du = pair.donor.x - center[0];
        let dv = pair.donor.y - center[1];
        if du * du + dv * dv > farthest {
            farthest = du * du + dv * dv;
            axis = [du, dv];
        }
    }
    for pair in pairs {
        let du = pair.donor.x - center[0];
        let dv = pair.donor.y - center[1];
        spread = spread.max((du * axis[1] - dv * axis[0]).abs());
    }
    if spread < 0.08 * farthest || farthest < 16. {
        return None;
    }
    t.rms = (residual / pairs.len() as f32).sqrt();
    Some(t)
}

struct Matcher<'a> {
    base: &'a [Star],
    by_x: Vec<Star>,
    pairs: Vec<Pair>,
}

impl<'a> Matcher<'a> {
    fn new(base: &'a [Star], donor: &[Star], limit: usize) -> Self {
        let mut by_x = donor.iter().copied().take(limit).collect::<Vec<_>>();
        by_x.sort_unstable_by(|a, b| a.x.total_cmp(&b.x));
        Self {
            base: &base[..limit.min(base.len())],
            by_x,
            pairs: Vec::with_capacity(limit),
        }
    }

    fn score(&mut self, model: Alignment, radius: f32) -> f32 {
        let mut used = [false; MAX_STARS];
        let mut score = 0.;
        let limit = radius * radius;
        self.pairs.clear();
        for &base in self.base {
            let [x, y] = model.map(base.x, base.y);
            let begin = self.by_x.partition_point(|p| p.x < x - radius);
            let mut nearest = None;
            let mut best = limit;
            for (n, p) in self.by_x[begin..].iter().enumerate() {
                if p.x > x + radius {
                    break;
                }
                let r = (p.x - x).powi(2) + (p.y - y).powi(2);
                if r < best && !used[n + begin] {
                    nearest = Some(n + begin);
                    best = r;
                }
            }
            if let Some(i) = nearest {
                used[i] = true;
                self.pairs.push(Pair {
                    base,
                    donor: self.by_x[i],
                });
                score += 1. - best / limit;
            }
        }
        score
    }
}

fn distinct(a: Alignment, b: Alignment, width: f32, height: f32, radius: f32) -> bool {
    [[0., 0.], [width, 0.], [0., height], [width, height]]
        .iter()
        .any(|&[x, y]| {
            let [xa, ya] = a.map(x, y);
            let [xb, yb] = b.map(x, y);
            (xa - xb).powi(2) + (ya - yb).powi(2) > radius * radius
        })
}

fn validate(report: &Report) -> Result<(), String> {
    if report.width.min(report.height) == 0
        || report.width.max(report.height) > 65535
        || report.stars.len() > MAX_STARS
        || report.stars.iter().any(|s| {
            !(0.0..report.width as f32).contains(&s.x)
                || !(0.0..report.height as f32).contains(&s.y)
        })
    {
        return Err("Invalid star catalog".into());
    }
    if report.stars.len() < 4 {
        return Err("Need at least four stars to register an exposure".into());
    }
    Ok(())
}

// On dense previews, a random translation can land dozens of sources on
// unrelated neighbors. Account for the expected number of coincidences in
// the donor search disks, not just the absolute number of matches.
fn minimum_support(base: &Report, donor: &Report, radius: f32) -> usize {
    let count = base.stars.len().min(donor.stars.len());
    let area = donor.width as f32 * donor.height as f32;
    let chance =
        (base.stars.len() * donor.stars.len()) as f32 * std::f32::consts::PI * radius * radius
            / area;
    let significant = (chance + 5. * chance.sqrt()).ceil() as usize;
    significant
        .min(count * 2 / 3)
        .max(count.div_ceil(10))
        .max(count.div_ceil(4).clamp(4, 18))
}

/// Solve a reference-to-donor similarity transform. Triangle voting allows
/// arbitrary roll. A blind match must also have unique, well distributed
/// inliers, reasonable scale and a small final residual.
pub fn register(base: &Report, donor: &Report, cancel: &AtomicBool) -> Result<Alignment, String> {
    check(cancel)?;
    validate(base)?;
    validate(donor)?;
    let edge = donor.width.max(donor.height) as f32;
    let scale = edge / base.width.max(base.height) as f32;
    let params = Params {
        scale,
        edge,
        radius: (edge * 0.00055).clamp(1.7, 3.8),
    };
    let src = &base.stars[..base.stars.len().min(ANCHORS)];
    let dst = &donor.stars[..donor.stars.len().min(ANCHORS)];
    let likely = votes(src, dst, &params, cancel)?;
    let mut matcher = Matcher::new(&base.stars, &donor.stars, 128);
    let mut trials = Vec::new();
    let mut test = |t| {
        if params.plausible(t) {
            let score = matcher.score(t, params.radius);
            if matcher.pairs.len() >= 4 {
                trials.push((score, t));
            }
        }
    };
    test(Alignment {
        a: scale,
        b: 0.,
        dx: 0.,
        dy: 0.,
        matches: 0,
        rms: 0.,
    });
    for (i, &(s1, d1)) in likely.iter().enumerate() {
        check(cancel)?;
        for &(s2, d2) in &likely[i + 1..] {
            if d1 == d2 || distance(src[s1], src[s2]) < (0.05 * edge / scale).max(6.).powi(2) {
                continue;
            }
            test(seed([src[s1], src[s2]], [dst[d1], dst[d2]]));
        }
    }
    trials.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mut refined: Vec<(f32, Alignment)> = Vec::new();
    let mut full = Matcher::new(&base.stars, &donor.stars, MAX_STARS);
    let radius = (params.radius * 0.65).max(1.2);
    let min_matches = minimum_support(base, donor, radius);
    let mut best = 0.;
    for (rough, t) in trials {
        check(cancel)?;
        if rough < best * 0.65 || refined.len() >= 10 {
            break;
        }
        if refined
            .iter()
            .any(|(_, q)| !distinct(*q, t, base.width as f32, base.height as f32, params.radius))
        {
            continue;
        }
        best = best.max(rough);
        full.score(t, params.radius);
        let Some(t) = fit(&full.pairs) else { continue };
        let score = full.score(t, radius);
        let Some(t) = fit(&full.pairs) else { continue };
        if !params.plausible(t) || t.rms > radius * 0.68 {
            continue;
        }
        if t.matches < min_matches {
            continue;
        }
        refined.push((score, t));
    }
    refined.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let Some(&(score, winner)) = refined.first() else {
        return Err(REJECT.into());
    };
    if refined[1..].iter().any(|(s, t)| {
        *s >= score * 0.93
            && distinct(
                *t,
                winner,
                base.width as f32,
                base.height as f32,
                params.radius,
            )
    }) {
        return Err("Ambiguous star alignment".into());
    }
    check(cancel)?;
    Ok(winner)
}
