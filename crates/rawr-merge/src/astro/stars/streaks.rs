//! Candidate trails are traced from narrow, high-contrast ridges in two
//! orientations. Limit the Hough accumulator to one slope at a time.
use super::{Streak, check, detect::Tile};
use std::sync::atomic::AtomicBool;

#[derive(Clone, Copy)]
pub(super) struct Ridge {
    x: f32,
    y: f32,
    strength: f32,
    vertical: bool,
}

pub(super) fn sample(tile: &Tile, stride: usize, noise: f32) -> Vec<Ridge> {
    let mut peaks = Vec::new();
    for vertical in [false, true] {
        let [w, h] = tile.bounds;
        let (u0, v0, width, height, edge, across) = if vertical {
            (tile.y0, tile.x0, tile.height, tile.width, h, w)
        } else {
            (tile.x0, tile.y0, tile.width, tile.height, w, h)
        };
        let mut axis = Vec::new();
        for u in ((stride - u0 % stride) % stride..width).step_by(stride) {
            if u0 + u < 4 || u0 + u + 4 >= edge {
                continue;
            }
            for v in 0..height {
                if v0 + v < 6 || v0 + v + 6 >= across {
                    continue;
                }
                let at = |du: isize, dv: isize| {
                    if vertical {
                        tile.offset(v, u, dv, du)
                    } else {
                        tile.offset(u, v, du, dv)
                    }
                };
                let z = at(0, 0);
                if z <= at(0, -1) || z < at(0, 1) {
                    continue;
                }
                let sky = at(0, -5).max(at(0, 5));
                let strength = z - sky;
                if strength <= (4. * noise).max(1e-12) {
                    continue;
                }
                // Require a ridge rather than a local peak. Nearby rows may
                // shift by up to one pixel per pixel for this orientation.
                let supported = |d: isize| (-4..=4).any(|p| at(d, p) > sky + strength * 0.52);
                if !supported(-4) || !supported(4) {
                    continue;
                }
                axis.push(Ridge {
                    x: (u0 + u) as f32,
                    y: (v0 + v) as f32,
                    strength,
                    vertical,
                });
            }
        }
        let cap = 2 * super::detect::TILE.div_ceil(stride);
        if axis.len() > cap {
            axis.select_nth_unstable_by(cap, |a, b| b.strength.total_cmp(&a.strength));
            axis.truncate(cap);
        }
        peaks.extend(axis);
    }
    peaks
}

#[derive(Clone, Copy)]
struct Line {
    slope: f32,
    offset: f32,
}

impl Line {
    fn y(self, x: f32) -> f32 {
        x * self.slope + self.offset
    }
    fn fit(samples: &[Ridge]) -> Option<Self> {
        let n = samples.len() as f64;
        let (mut x, mut y, mut xx, mut xy) = (0., 0., 0., 0.);
        for p in samples {
            let u = f64::from(p.x);
            let v = f64::from(p.y);
            x += u;
            y += v;
            xx += u * u;
            xy += u * v;
        }
        let d = n * xx - x * x;
        if d < 1. {
            return None;
        }
        let slope = (n * xy - x * y) / d;
        Some(Self {
            slope: slope as f32,
            offset: ((y - slope * x) / n) as f32,
        })
    }
}

fn support(points: &[Ridge], line: Line, band: f32) -> Vec<Ridge> {
    let mut found: Vec<Ridge> = Vec::new();
    for &p in points {
        let residual = (p.y - line.y(p.x)).abs();
        if residual > band {
            continue;
        }
        if let Some(last) = found.last_mut()
            && last.x == p.x
        {
            if (last.y - line.y(last.x)).abs() > residual {
                *last = p;
            }
        } else {
            found.push(p);
        }
    }
    found
}

fn trace(points: &[Ridge], guess: Line, stride: f32, edge: f32) -> Option<Streak> {
    let rough = support(points, guess, stride.max(2.) * 1.25);
    let line = Line::fit(&rough)?;
    let near = support(points, line, 2.);
    let best = Line::fit(&near)?;
    let close = support(points, best, 1.35);
    // Split at large empty gaps. Require frequent support along the track,
    // with room for occasional missing segments or a flashing aircraft.
    let mut longest = &close[0..0];
    for run in close.chunk_by(|a, b| b.x - a.x <= stride * 6.) {
        if run.len() > longest.len() {
            longest = run;
        }
    }
    let a = longest.first()?;
    let b = longest.last()?;
    let span = b.x - a.x;
    if longest.len() < 14
        || span < (edge * 0.0625).max(24.)
        || longest.len() as f32 * stride < 0.56 * span
    {
        return None;
    }
    let fitted = Line::fit(longest)?;
    let mut start = [a.x, fitted.y(a.x)];
    let mut end = [b.x, fitted.y(b.x)];
    if a.vertical {
        start.swap(0, 1);
        end.swap(0, 1);
    }
    Some(Streak { start, end })
}

fn search_axis(
    points: &mut Vec<Ridge>,
    edge: usize,
    cancel: &AtomicBool,
    out: &mut Vec<Streak>,
) -> Result<(), String> {
    let stride = edge.div_ceil(512);
    if points.len() > 4096 {
        points.select_nth_unstable_by(4096, |a, b| b.strength.total_cmp(&a.strength));
        points.truncate(4096);
    }
    points.sort_unstable_by(|a, b| a.x.total_cmp(&b.x));
    let bin = stride.max(2) as f32;
    let steps = (edge as f32 / bin).ceil() as i32;
    let mut votes = vec![(0u16, -1f32); 3 * steps as usize + 2];
    let mut peaks = Vec::new();
    for j in -steps..=steps {
        if j % 16 == 0 {
            check(cancel)?;
        }
        let slope = j as f32 / steps as f32;
        for p in points.iter() {
            let index = ((p.y - p.x * slope + edge as f32) / bin) as usize;
            if votes[index].1 != p.x {
                votes[index].0 += 1;
                votes[index].1 = p.x;
            }
        }
        for (i, (count, x)) in votes.iter_mut().enumerate() {
            if *count >= 12 {
                peaks.push((
                    *count,
                    Line {
                        slope,
                        offset: (i as f32 + 0.5) * bin - edge as f32,
                    },
                ));
            }
            *count = 0;
            *x = -1.;
        }
        if peaks.len() > 256 {
            peaks.select_nth_unstable_by(96, |a, b| b.0.cmp(&a.0));
            peaks.truncate(96);
        }
    }
    peaks.sort_by_key(|peak| std::cmp::Reverse(peak.0));
    for (_, line) in peaks.into_iter().take(96) {
        check(cancel)?;
        if let Some(streak) = trace(points, line, stride as f32, edge as f32)
            && !out.iter().any(|q| same_track(q, &streak, bin))
        {
            out.push(streak);
            if out.len() == 8 {
                break;
            }
        }
    }
    Ok(())
}

fn same_track(a: &Streak, b: &Streak, bin: f32) -> bool {
    let dx = a.end[0] - a.start[0];
    let dy = a.end[1] - a.start[1];
    let limit = (dx * dx + dy * dy).sqrt() * bin.max(3.);
    [b.start, b.end]
        .iter()
        .all(|p| ((p[0] - a.start[0]) * dy - (p[1] - a.start[1]) * dx).abs() <= limit)
}

pub(super) fn find(
    ridges: Vec<Ridge>,
    edge: usize,
    cancel: &AtomicBool,
) -> Result<Vec<Streak>, String> {
    let mut out = Vec::new();
    let (a, b): (Vec<_>, Vec<_>) = ridges.into_iter().partition(|p| p.vertical);
    for mut group in [a, b] {
        if group.len() >= 14 && out.len() < 8 {
            search_axis(&mut group, edge, cancel, &mut out)?;
        }
    }
    Ok(out)
}
