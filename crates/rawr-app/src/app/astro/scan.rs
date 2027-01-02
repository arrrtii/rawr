//! Decode each source once during inspection, retaining a bounded set of
//! small linear previews and native pixel coordinates for star registration.
use super::{
    check, groups, label,
    recipe::{Recipe, Role},
};
use crate::{app::smart_fusion::worker::Stamp, i18n::tr};
use rawr_core::Orientation;
use rawr_merge::{
    LinearFrame,
    astro::{
        calibration::Masters,
        stars::{self, Report},
    },
};
use rayon::prelude::*;
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
};

pub(super) struct Light {
    pub preview: LinearFrame,
    pub report: Arc<Report>,
    pub orientation: Orientation,
}

pub(super) struct Scan {
    pub paths: Vec<PathBuf>,
    pub lights: Vec<Option<Light>>,
    stamps: Vec<Option<Stamp>>,
    pub metadata: Vec<groups::Capture>,
}

#[derive(Clone)]
pub(super) struct Review {
    pub mono: Vec<bool>,
    pub tan: Vec<bool>,
    pub reports: Vec<Option<Arc<Report>>>,
    pub warnings: Vec<String>,
}

impl Review {
    fn new(lights: &[Option<Light>], metadata: &[groups::Capture]) -> Self {
        let reports: Vec<_> = lights
            .iter()
            .map(|l| l.as_ref().map(|v| v.report.clone()))
            .collect();
        let best = reports
            .iter()
            .flatten()
            .map(|r| r.stars.len())
            .max()
            .unwrap_or_default();
        let sharp = reports
            .iter()
            .flatten()
            .filter(|r| r.fwhm > 0.)
            .map(|r| r.fwhm)
            .fold(f32::INFINITY, f32::min);
        let mut sky: Vec<_> = reports.iter().flatten().map(|r| r.background).collect();
        sky.sort_by(f32::total_cmp);
        let normal = sky.get(sky.len() / 2).copied().unwrap_or_default();
        let warnings = reports
            .iter()
            .map(|r| {
                let Some(r) = r else { return String::new() };
                let mut notes = Vec::new();
                if r.stars.len() < 4 {
                    notes.push(tr("Few stars"))
                }
                if r.elongation > 1.45 {
                    notes.push(tr("Trailing"))
                }
                if r.fwhm > 6. || r.fwhm > sharp * 1.6 {
                    notes.push(tr("Soft focus"))
                }
                if (best >= 12 && r.stars.len() * 3 < best)
                    || (r.background > normal * 2. && r.background > normal + 0.005)
                {
                    notes.push(tr("Possible cloud or haze"))
                }
                if !r.streaks.is_empty() {
                    notes.push(tr("Linear streak"))
                }
                notes.join(" · ")
            })
            .collect();
        let mono = lights
            .iter()
            .zip(metadata)
            .map(|(light, c)| light.is_some() && c.observation.is_mono())
            .collect();
        let tan = lights
            .iter()
            .zip(metadata)
            .map(|(light, c)| light.is_some() && c.observation.tan().is_some())
            .collect();
        Self {
            reports,
            warnings,
            mono,
            tan,
        }
    }
}

impl Scan {
    pub fn original(&self, i: usize, stop: &AtomicBool) -> Result<LinearFrame, String> {
        let light = self.light(i)?;
        let stamp = self.stamps[i]
            .as_ref()
            .ok_or_else(|| tr("Missing light.").to_owned())?;
        stamp.verify().map_err(|e| e.to_string())?;
        let (frame, orientation) = decode(&Masters::default(), &self.paths[i], stop)?;
        stamp.verify().map_err(|e| e.to_string())?;
        if orientation != light.orientation
            || (frame.width, frame.height) != (light.report.width, light.report.height)
        {
            return Err(tr("Source changed. Inspect the selection again.").into());
        }
        Ok(frame)
    }
    pub fn read(
        paths: Vec<PathBuf>,
        recipe: &Recipe,
        stop: &AtomicBool,
        mut progress: impl FnMut(&Path),
    ) -> Result<(Self, Review), String> {
        recipe.validate(paths.len())?;
        let mut seen = HashSet::new();
        let mut stamps = Vec::new();
        for (path, role) in paths.iter().zip(&recipe.roles) {
            check(stop)?;
            if *role == Role::Ignore {
                stamps.push(None);
                continue;
            }
            let stamp = Stamp::read(path)
                .map_err(|e| tr_format!("Cannot inspect {0} ({1}).", label(path), e))?;
            if !seen.insert(stamp.identity.clone()) {
                return Err(tr("The same file appears twice in this sequence.").into());
            }
            stamps.push(Some(stamp));
        }
        let metadata = groups::headers(&paths, recipe, stop)?;
        groups::validate(&paths, recipe, &metadata)?;
        let masters = groups::Calibration::new(recipe);
        let count = recipe.roles.iter().filter(|&&r| r == Role::Light).count();
        let edge = (((180 * 1024 * 1024) / (12 * count)) as f32)
            .sqrt()
            .floor()
            .min(1120.) as usize;
        let mut order: Vec<_> = (0..paths.len())
            .filter(|&i| recipe.roles[i] == Role::Light)
            .collect();
        order.sort_by_key(|&i| recipe.groups[i]);
        let mut lights: Vec<_> = (0..paths.len()).map(|_| None).collect();
        for i in order {
            check(stop)?;
            let (f, orientation) = masters.load(&paths, i, stop, &mut progress)?;
            let report = Arc::new(stars::inspect(&f, stop)?);
            let preview = reduce(f, edge, stop)?;
            lights[i] = Some(Light {
                preview,
                report,
                orientation,
            });
        }
        let review = Review::new(&lights, &metadata);
        let scan = Self {
            paths,
            lights,
            stamps,
            metadata,
        };
        scan.verify(stop)?;
        if let Some(solution) = &recipe.solution {
            if solution.reference != recipe.stack.reference {
                return Err(tr("The saved solution refers to a different light.").into());
            }
            solution.verify(&scan)?;
        }
        Ok((scan, review))
    }
    pub fn verify(&self, stop: &AtomicBool) -> Result<(), String> {
        for stamp in self.stamps.iter().flatten() {
            check(stop)?;
            stamp.verify().map_err(|e| e.to_string())?;
        }
        Ok(())
    }
    pub fn light(&self, index: usize) -> Result<&Light, String> {
        self.lights
            .get(index)
            .and_then(Option::as_ref)
            .ok_or_else(|| tr("Choose a light frame.").to_owned())
    }
}

pub(super) fn decode(
    masters: &Masters,
    path: &Path,
    stop: &AtomicBool,
) -> Result<(LinearFrame, Orientation), String> {
    let (frame, orientation) = masters
        .load(path, stop)
        .map_err(|e| tr_format!("Cannot load {0} ({1}).", label(path), e))?;
    check(stop)?;
    if frame.width.min(frame.height) == 0
        || frame.width.max(frame.height) > 65535
        || u64::from(frame.width) * u64::from(frame.height) > 64_000_000
        || frame.rgb.len() != frame.width as usize * frame.height as usize
        || frame
            .rgb
            .par_iter()
            .any(|rgb| rgb.iter().any(|v| !v.is_finite() || v.abs() > 1e12))
    {
        return Err(tr_format!(
            "Invalid or oversized light frame ({0}).",
            label(path)
        ));
    }
    Ok((upright(frame, orientation, stop)?, orientation))
}

fn upright(
    mut frame: LinearFrame,
    orientation: Orientation,
    stop: &AtomicBool,
) -> Result<LinearFrame, String> {
    match orientation {
        Orientation::Normal => return Ok(frame),
        Orientation::Rotate180 => {
            frame.rgb.reverse();
            return Ok(frame);
        }
        _ => (),
    }
    let (w, h) = (frame.width as usize, frame.height as usize);
    let mut result = LinearFrame::zeros(frame.height, frame.width);
    result
        .rgb
        .par_chunks_mut(h)
        .enumerate()
        .try_for_each(|(y, row)| {
            check(stop)?;
            for (x, p) in row.iter_mut().enumerate() {
                *p = if orientation == Orientation::Rotate90Cw {
                    frame.rgb[(h - 1 - x) * w + y]
                } else {
                    frame.rgb[x * w + w - 1 - y]
                };
            }
            Ok::<_, String>(())
        })?;
    Ok(result)
}

fn reduce(frame: LinearFrame, edge: usize, stop: &AtomicBool) -> Result<LinearFrame, String> {
    let (w, h) = (frame.width as usize, frame.height as usize);
    if w.max(h) <= edge {
        return Ok(frame);
    }
    let sw = (w * edge / w.max(h)).max(1);
    let sh = (h * edge / w.max(h)).max(1);
    let mut out = LinearFrame::zeros(sw as u32, sh as u32);
    out.rgb
        .par_chunks_mut(sw)
        .enumerate()
        .try_for_each(|(y, row)| {
            check(stop)?;
            let ys = y * h / sh..(y + 1) * h / sh;
            for (x, p) in row.iter_mut().enumerate() {
                let xs = x * w / sw..(x + 1) * w / sw;
                let area = (xs.len() * ys.len()) as f32;
                for yy in ys.clone() {
                    for xx in xs.clone() {
                        let v = frame.rgb[yy * w + xx];
                        for c in 0..3 {
                            p[c] += v[c];
                        }
                    }
                }
                for c in p {
                    *c /= area
                }
            }
            Ok::<_, String>(())
        })?;
    Ok(out)
}
