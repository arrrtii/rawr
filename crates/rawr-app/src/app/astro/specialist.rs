//! Operations on individual calibrated frames, before any appearance edits.
use super::{
    Recipe, check,
    groups::Calibration,
    integrate::{Fit, Registration},
    recipe::{Integration, Mode, Role},
    scan::Scan,
};
use crate::i18n::tr;
use rawr_decode::{FitsOutput, FitsProduct};
use rawr_merge::{
    LinearFrame,
    astro::{aperture, catalog::TanWcs, mosaic::Mosaic, stars::Alignment},
};
use std::{fmt::Write as _, path::Path, sync::atomic::AtomicBool};

fn inputs(recipe: &Recipe) -> Result<Vec<usize>, String> {
    let c = &recipe.stack;
    if c.mode != Mode::Deep || c.composing() || c.drizzling() || c.tracking() {
        return Err(tr("Select regular Deep Sky stacking for this operation.").into());
    }
    let frames: Vec<_> = recipe
        .roles
        .iter()
        .enumerate()
        .filter_map(|(i, &t)| (t == Role::Light && c.active(i)).then_some(i))
        .collect();
    if frames.len() < 2 {
        return Err(tr("Include at least two lights.").into());
    }
    Ok(frames)
}

pub(super) fn motion(scan: &Scan, cfg: &Integration) -> Result<Vec<Alignment>, String> {
    let track = cfg
        .comet
        .ok_or_else(|| tr("Mark the comet in two frames.").to_owned())?;
    let [start, end] = track.frames;
    let active: Vec<_> = scan
        .lights
        .iter()
        .enumerate()
        .filter_map(|(i, l)| (l.is_some() && cfg.active(i)).then_some(i))
        .collect();
    if active.len() < 2
        || start >= end
        || active.first() != Some(&start)
        || active.last() != Some(&end)
    {
        return Err(tr("Mark the comet in the first and last included lights again.").into());
    }
    let report = &scan.light(cfg.reference)?.report;
    for i in [start, end] {
        let f = scan.light(i)?;
        if (f.report.width, f.report.height, f.orientation)
            != (
                report.width,
                report.height,
                scan.light(cfg.reference)?.orientation,
            )
        {
            return Err(
                tr("Comet anchors must share the reference dimensions and orientation.").into(),
            );
        }
    }
    let timestamps = active
        .iter()
        .map(|&i| scan.metadata[i].timestamp)
        .collect::<Option<Vec<_>>>();
    let time = timestamps
        .as_ref()
        .filter(|v| v.windows(2).all(|p| p[1] > p[0]) || v.windows(2).all(|p| p[1] < p[0]));
    let mut phase = vec![0.; scan.paths.len()];
    for (n, &i) in active.iter().enumerate() {
        phase[i] = if let Some(ts) = time {
            (ts[n] - ts[0]) as f64 / (ts[ts.len() - 1] - ts[0]) as f64
        } else {
            // Unknown cadence. Use light ordinals, preserving skipped lights.
            let count = |last| scan.lights[start..last].iter().flatten().count();
            count(i) as f64 / count(end) as f64
        };
    }
    let reference = phase[cfg.reference];
    let [a, b] = track.points;
    Ok(phase
        .into_iter()
        .map(|p| {
            let dt = (p - reference) as f32;
            Alignment {
                a: 1.,
                b: 0.,
                dx: dt * (b[0] - a[0]) * report.width as f32,
                dy: dt * (b[1] - a[1]) * report.height as f32,
                matches: 0,
                rms: 0.,
            }
        })
        .collect())
}

pub(super) fn mosaic(
    scan: &Scan,
    r: &Recipe,
    stop: &AtomicBool,
    progress: &dyn Fn(&Path),
) -> Result<(LinearFrame, FitsOutput), String> {
    let mut slots = inputs(r)?;
    slots.sort_by_key(|&i| i != r.stack.reference);
    let mut observation = scan.metadata[slots[0]].observation.clone();
    let mut solutions = Vec::with_capacity(slots.len());
    for &i in &slots {
        let f = &scan.light(i)?.report;
        let obs = &scan.metadata[i].observation;
        let Some([x, y, ra, dec, a, b, c, d]) = obs.tan() else {
            return Err(tr_format!(
                "Frame {0} needs a solved TAN FITS header.",
                i + 1
            ));
        };
        observation.intersect(obs);
        solutions.push(
            TanWcs::new(f.width, f.height, [x, y], [ra, dec], [[a, b], [c, d]])
                .map_err(|e| e.to_string())?,
        );
    }
    let mut canvas = Mosaic::new(&solutions, stop).map_err(|e| e.to_string())?;
    let masters = Calibration::new(r);
    for k in canvas.order().to_vec() {
        let i = slots[k];
        let (image, _) = masters.load(&scan.paths, i, stop, progress)?;
        canvas.push(k, &image, stop).map_err(|e| e.to_string())?;
    }
    let (frame, wcs, holes) = canvas.finish(stop).map_err(|e| e.to_string())?;
    let [x, y] = wcs.crpix;
    let [ra, dec] = wcs.crval;
    let [[a, b], [c, d]] = wcs.cd;
    let info = FitsOutput {
        product: FitsProduct::Edited,
        observation,
        lights: slots.len(),
        tan: Some([x, y, ra, dec, a, b, c, d]),
        history: vec![
            "RAWr Astro TAN mosaic. Matched sky offsets and feathered overlaps.".into(),
            format!("{holes} uncovered pixels filled with zero. No display stretch."),
        ],
    };
    Ok((frame, info))
}

pub(super) fn photometry(
    scan: &Scan,
    r: &Recipe,
    reg: &Registration,
    stop: &AtomicBool,
    progress: &dyn Fn(&Path),
) -> Result<String, String> {
    let frames = inputs(r)?;
    let p = r.photometry;
    let (Some(target), Some(comparison)) = (p.target, p.comparison) else {
        return Err(tr("Choose a target and comparison star on the reference.").into());
    };
    let masters = Calibration::new(r);
    let base = &scan.light(r.stack.reference)?.report;
    let native = |[x, y]: [f32; 2]| [x * base.width as f32 - 0.5, y * base.height as f32 - 0.5];
    let [tx, ty] = native(target);
    let [cx, cy] = native(comparison);
    if (tx - cx).hypot(ty - cy) <= 2. * p.radius {
        return Err(tr("Choose separate, non-overlapping stellar apertures.").into());
    }
    // Numeric data and fixed status values only. Filenames never become
    // spreadsheet expressions. Time is blank when capture metadata is missing.
    let mut csv = String::from(
        "frame,unix_seconds,target_flux,comparison_flux,delta_mag,estimated_error_mag,radius_px,status\n",
    );
    let mut valid = 0;
    for i in frames {
        check(stop)?;
        let time = scan.metadata[i]
            .timestamp
            .map(|v| v.to_string())
            .unwrap_or_default();
        let _ = write!(csv, "{},{time},", i + 1);
        if matches!(reg.fits[i], Fit::Failed(_) | Fit::Off) {
            let _ = writeln!(csv, ",,,,{:.3},unaligned", p.radius);
            continue;
        }
        let (image, _) = masters.load(&scan.paths, i, stop, progress)?;
        let flux = |[x, y]: [f32; 2]| {
            let center = match (&reg.fits[i], &reg.distortions[i]) {
                (_, Some(model)) => model.map(x, y),
                (Fit::Aligned(t), _) => t.map(x, y),
                _ => [x, y],
            };
            aperture::measure(&image, center, p.radius, p.saturation, stop)
        };
        let row = flux([tx, ty]).and_then(|a| {
            let b = flux([cx, cy])?;
            let [mag, err] = aperture::differential(&a, &b)?;
            Ok((a.signal, b.signal, mag, err))
        });
        check(stop)?;
        match row {
            Ok((a, b, mag, err)) => {
                let _ = writeln!(
                    csv,
                    "{a:.10e},{b:.10e},{mag:.8},{err:.8},{:.3},ok",
                    p.radius
                );
                valid += 1;
            }
            Err(_) => {
                let _ = writeln!(csv, ",,,,{:.3},invalid_aperture", p.radius);
            }
        }
    }
    if valid < 2 {
        return Err(tr("Fewer than two usable measurements. Check the positions, saturation, aperture size and alignment.").into());
    }
    Ok(csv)
}
