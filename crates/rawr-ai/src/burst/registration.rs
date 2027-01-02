use super::{Patch, PatchKind, geometry, luma, sample, valid};
use image::RgbaImage;

struct Probe {
    uv: [f32; 2],
    rgb: [f32; 3],
}

fn inside([x, y]: [f32; 2]) -> bool {
    (0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y)
}

fn probes(base: &RgbaImage, patch: Patch) -> Vec<Probe> {
    let [x, y, w, h] = geometry(patch.area);
    let is_face = patch.kind == PatchKind::Face;
    let mut samples = Vec::new();
    for j in -11i32..=11 {
        for i in -11i32..=11 {
            if is_face {
                // Fit to relatively stable cheeks, nose and forehead. Exclude
                // the expression itself from the registration objective.
                if i * i + j * j > 92
                    || (-4..=0).contains(&j) && i.abs() > 2
                    || (3..=7).contains(&j) && i.abs() <= 5
                {
                    continue;
                }
            } else if i.abs().max(j.abs()) <= 8 {
                // A background match must be supported by pixels *outside*
                // the obstruction. The inside is tested separately below.
                continue;
            }
            let step = if is_face { 0.05 } else { 0.0625 };
            let uv = [x + w * i as f32 * step, y + h * j as f32 * step];
            if inside(uv) {
                samples.push(Probe {
                    uv,
                    rgb: sample(base, uv),
                });
            }
        }
    }
    samples
}

fn error(points: &[Probe], donor: &RgbaImage, patch: &Patch) -> f32 {
    let mut sum = 0.;
    for point in points {
        let uv = patch.map(point.uv);
        sum += if inside(uv) {
            let rgb = sample(donor, uv);
            (luma(point.rgb) - luma(rgb)).abs().min(48.)
        } else {
            48.
        };
    }
    sum / points.len() as f32
}

fn refine(points: &[Probe], donor: &RgbaImage, patch: &mut Patch, step: [f32; 2], range: i32) {
    let mut best = error(points, donor, patch);
    let mut winner = *patch;
    for j in -range..=range {
        for i in -range..=range {
            let mut candidate = *patch;
            candidate.origin[0] += i as f32 * step[0];
            candidate.origin[1] += j as f32 * step[1];
            let cost = error(points, donor, &candidate);
            if cost < best {
                best = cost;
                winner = candidate;
            }
        }
    }
    *patch = winner;
}

fn fit(base: &RgbaImage, donor: &RgbaImage, mut patch: Patch) -> Option<Patch> {
    let w = donor.width();
    let h = donor.height();
    if base.width().min(base.height()).min(w).min(h) < 8 {
        return None;
    }
    let is_face = patch.kind == PatchKind::Face;
    patch.aspect = w as f32 / h as f32;
    let [_, _, bw, bh] = geometry(patch.area);
    let mut step = if is_face {
        [bw * 0.022, bh * 0.022]
    } else {
        [1. / w as f32, 1. / h as f32]
    };
    // Use a low-pass first pass to avoid locking onto isolated edges at the
    // wrong pixel phase. Later stages fit to the original, down to subpixel.
    if !is_face && w.max(h) > 280 {
        let small = |img: &RgbaImage| {
            let (w, h) = img.dimensions();
            let k = 220. / w.max(h) as f32;
            image::imageops::thumbnail(
                img,
                (w as f32 * k).max(1.) as u32,
                (h as f32 * k).max(1.) as u32,
            )
        };
        let points = probes(&small(base), patch);
        if points.len() < 36 {
            return None;
        }
        let low = small(donor);
        step = [1. / low.width() as f32, 1. / low.height() as f32];
        refine(&points, &low, &mut patch, step, 12);
        step = step.map(|s| s * 0.25);
    }
    let points = probes(base, patch);
    if points.len() < 36 {
        return None;
    }
    for round in 0..4 {
        refine(
            &points,
            donor,
            &mut patch,
            step,
            if round == 0 { 7 } else { 2 },
        );
        let mut best = error(&points, donor, &patch);
        let mut winner = patch;
        let delta = if is_face { 0.045 } else { 0.008 } * 0.5f32.powi(round);
        for a in -1..=1 {
            for b in -1..=1 {
                let mut candidate = patch;
                candidate.angle += a as f32 * delta;
                candidate.scale = patch.scale.map(|s| s * (1. + b as f32 * delta));
                let cost = error(&points, donor, &candidate);
                if cost < best {
                    winner = candidate;
                    best = cost;
                }
            }
        }
        patch = winner;
        step = step.map(|s| s * 0.35);
    }
    // A small bounded channel offset harmonizes color across the feather.
    let mut residuals = Vec::new();
    for point in &points {
        let uv = patch.map(point.uv);
        if inside(uv) {
            let rgb = sample(donor, uv);
            residuals.push(std::array::from_fn::<_, 3, _>(|k| point.rgb[k] - rgb[k]));
        }
    }
    if residuals.len() * 4 < points.len() * 3 {
        return None;
    }
    for k in 0..3 {
        residuals.sort_unstable_by(|a, b| a[k].total_cmp(&b[k]));
        patch.bias[k] = residuals[residuals.len() / 2][k].clamp(-18., 18.);
    }
    let seam = residuals
        .iter()
        .map(|d| (0..3).map(|k| (d[k] - patch.bias[k]).abs()).sum::<f32>() / 3.)
        .sum::<f32>()
        / residuals.len() as f32;
    let limit = if is_face { 34. } else { 15. };
    if seam > limit {
        return None;
    }
    patch.quality = 1. - seam / limit;
    Some(patch)
}

pub fn align_face(
    base: &RgbaImage,
    donor: &RgbaImage,
    area: [f32; 4],
    other: [f32; 4],
) -> Option<Patch> {
    if !valid(other) {
        return None;
    }
    let mut patch = Patch::from_fill(area)?;
    let [_, _, w, h] = geometry(area);
    let [x, y, s, t] = geometry(other);
    patch.kind = PatchKind::Face;
    patch.origin = [x, y];
    patch.scale = [s / w, t / h];
    fit(base, donor, patch)
}

/// Fit background alignment around the selection. Reject candidates with a
/// poor seam, missing donor pixels, or an effectively unchanged interior.
pub fn align_background(base: &RgbaImage, donor: &RgbaImage, area: [f32; 4]) -> Option<Patch> {
    let mut patch = fit(base, donor, Patch::from_fill(area)?)?;
    let [x, y, w, h] = geometry(area);
    for i in [-0.5, 0.5] {
        for j in [-0.5, 0.5] {
            if !inside(patch.map([x + i * w, y + j * h])) {
                return None;
            }
        }
    }
    let mut change = 0.;
    let mut affected = 0;
    let seam = 15. * (1. - patch.quality);
    for i in -9..=9 {
        for j in -9..=9 {
            let uv = [x + i as f32 * w * 0.05, y + j as f32 * h * 0.05];
            let a = sample(base, uv);
            let b = sample(donor, patch.map(uv));
            let delta = (0..3)
                .map(|k| (a[k] - b[k] - patch.bias[k]).abs())
                .sum::<f32>()
                / 3.;
            change += delta;
            if delta > 15. + seam * 2. {
                affected += 1;
            }
        }
    }
    change /= 361.;
    if affected < 20 || change < seam * 1.6 + 3. {
        return None;
    }
    patch.quality = 0.75 * patch.quality + 0.25 * ((change - seam) / 35.).min(1.);
    Some(patch)
}
