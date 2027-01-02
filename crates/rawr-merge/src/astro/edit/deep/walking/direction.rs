//! Streaks have greater spatial correlation along their axis than across it.
//! Compare orthogonal pixel pairs at identical distances. A single bright
//! filament or a region of nebulosity must not choose the angle for a frame.
use super::{EditError, Grid, check};
use rayon::prelude::*;
use std::sync::atomic::AtomicBool;

const BINS: usize = 36;
const MARGIN: usize = 10;
const REGIONS: usize = 4;
const STEP_DEG: f32 = 180. / BINS as f32;

struct Pair {
    along: isize,
    across: isize,
    bin: usize,
}

fn pairs(w: usize) -> Vec<Pair> {
    let edge = MARGIN as isize;
    let mut result = Vec::new();
    for x in 1..=edge {
        for y in 0..=edge {
            if !(9..=100).contains(&(x * x + y * y)) {
                continue;
            }
            let bin = ((y as f32).atan2(x as f32).to_degrees() / STEP_DEG).round() as usize;
            result.push(Pair {
                along: y * w as isize + x,
                across: x * w as isize - y,
                bin,
            });
        }
    }
    result
}

fn score(
    grid: &Grid,
    offsets: &[Pair],
    region: usize,
    stop: &AtomicBool,
) -> Result<Option<[f32; BINS]>, EditError> {
    let range = |k, dim| {
        let start = |i: usize| MARGIN + (dim - 2 * MARGIN) * i / REGIONS;
        start(k)..start(k + 1)
    };
    let xs = range(region % REGIONS, grid.w);
    let ys = range(region / REGIONS, grid.h);
    let stride = if xs.len() * ys.len() > 16_384 { 3 } else { 1 };
    let mut sums = vec![0.; offsets.len()];
    let mut energy = 0.;
    let mut count = 0;
    for y in ys {
        check(stop)?;
        let first = xs.start + y % stride;
        for x in (first..xs.end).step_by(stride) {
            let i = y * grid.w + x;
            let v = grid.data[i];
            energy += v * v;
            count += 1;
            for (p, s) in offsets.iter().zip(&mut sums) {
                let at = |d: isize| grid.data[(i as isize + d) as usize];
                *s += v * (at(p.along) - at(p.across));
            }
        }
    }
    if energy < 0.01 * count as f32 {
        return Ok(None);
    }
    let mut weights = [0.; BINS];
    let mut scores = [0.; BINS];
    for (p, sum) in offsets.iter().zip(sums) {
        for (k, weight) in [1., 2., 3., 2., 1.].into_iter().enumerate() {
            let i = (p.bin + BINS + k - 2) % BINS;
            let j = (i + BINS / 2) % BINS;
            scores[i] += weight * sum;
            scores[j] -= weight * sum;
            weights[i] += weight;
            weights[j] += weight;
        }
    }
    Ok(Some(std::array::from_fn(|i| {
        scores[i] / (weights[i] * energy)
    })))
}

pub(super) fn detect(grid: &Grid, stop: &AtomicBool) -> Result<Option<f32>, EditError> {
    check(stop)?;
    let offsets = pairs(grid.w);
    let scores = (0..REGIONS * REGIONS)
        .into_par_iter()
        .map(|r| score(grid, &offsets, r, stop))
        .collect::<Result<Vec<_>, _>>()?;
    let regions: Vec<_> = scores.into_iter().flatten().collect();
    if regions.len() < 8 {
        return Ok(None);
    }
    let mut best = None;
    let area = (grid.w - 2 * MARGIN) * (grid.h - 2 * MARGIN);
    // Raise the evidence threshold when the field is too small to average
    // out chance alignments. Ignore the two strongest and weakest regions.
    let mut peak = (3.0 / (area as f32).sqrt()).max(0.009);
    let mut values = Vec::with_capacity(regions.len());
    for i in 0..BINS {
        values.clear();
        values.extend(regions.iter().map(|r| r[i]));
        values.sort_unstable_by(f32::total_cmp);
        if values[values.len() / 4] <= 0. {
            continue;
        }
        let middle = &values[2..values.len() - 2];
        let value = middle.iter().sum::<f32>() / middle.len() as f32;
        if value > peak {
            peak = value;
            let angle = i as f32 * STEP_DEG;
            best = Some(if angle > 90. { angle - 180. } else { angle });
        }
    }
    check(stop)?;
    Ok(best)
}
