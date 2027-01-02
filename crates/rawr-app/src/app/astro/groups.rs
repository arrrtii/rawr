//! Header-only grouping and bounded, per-session calibration. Group 0 is
//! the shared library. A group's own frames override it one role at a time.
use super::{
    check, label,
    recipe::{Recipe, Role},
    scan,
};
use crate::i18n::tr;
use rawr_core::Orientation;
use rawr_decode::{FitsObservation, FitsReader};
use rawr_merge::{
    LinearFrame,
    astro::calibration::{Groups, Masters},
};
use std::{
    cell::RefCell,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

#[derive(Debug, Default)]
pub(super) struct Capture {
    pub observation: FitsObservation,
    pub timestamp: Option<i64>,
    camera: Option<String>,
    night: Option<i64>,
    filter: Option<String>,
    gain: Option<String>,
    exposure_us: Option<u64>,
    bin: (Option<String>, Option<String>),
}

fn micros(value: &str) -> Option<u64> {
    let v = value
        .trim()
        .trim_end_matches('s')
        .trim()
        .replace(['d', 'D'], "E");
    let seconds = if let Some((a, b)) = v.split_once('/') {
        a.parse::<f64>().ok()? / b.parse::<f64>().ok()?
    } else {
        v.parse().ok()?
    };
    (seconds.is_finite() && seconds > 0.).then(|| (seconds * 1e6).round() as u64)
}

fn night(ts: i64) -> i64 {
    (ts - 43200).div_euclid(86400)
}

impl Capture {
    fn read(path: &Path, stop: &AtomicBool) -> Result<Self, String> {
        if rawr_decode::is_fits_file(path) {
            let f = FitsReader::open(path, stop).map_err(|e| e.to_string())?;
            let o = f.observation();
            let timestamp = o
                .value("DATE-OBS")
                .as_deref()
                .and_then(rawr_decode::parse_exif_datetime_to_unix);
            return Ok(Self {
                camera: o.value("INSTRUME"),
                timestamp,
                night: timestamp.map(night),
                filter: o.value("FILTER").map(|v| v.to_lowercase()),
                gain: o.value("GAIN").or_else(|| o.value("ISOSPEED")),
                exposure_us: o
                    .value("EXPTIME")
                    .or_else(|| o.value("EXPOSURE"))
                    .as_deref()
                    .and_then(micros),
                bin: (o.value("XBINNING"), o.value("YBINNING")),
                observation: o.clone(),
            });
        }
        let q = rawr_decode::extract_quick_exif(path);
        Ok(Self {
            camera: q.camera_model,
            timestamp: q.capture_timestamp_unix,
            night: q.capture_timestamp_unix.map(night),
            gain: q.iso.map(|v| v.to_string()),
            exposure_us: q.shutter.as_deref().and_then(micros),
            ..Default::default()
        })
    }

    fn same_group(&self, b: &Self) -> bool {
        self.camera == b.camera
            && self.night == b.night
            && self.gain == b.gain
            && self.bin == b.bin
            && self.exposure_us == b.exposure_us
            && self.filter == b.filter
    }

    fn matches(&self, b: &Self, role: Role) -> bool {
        fn compatible<T: PartialEq>(a: &Option<T>, b: &Option<T>) -> bool {
            a.is_none() || b.is_none() || a == b
        }
        compatible(&self.camera, &b.camera)
            && compatible(&self.gain, &b.gain)
            && compatible(&self.bin.0, &b.bin.0)
            && compatible(&self.bin.1, &b.bin.1)
            && (role != Role::Flat || compatible(&self.filter, &b.filter))
            && (!matches!(role, Role::Dark | Role::FlatDark)
                || compatible(&self.exposure_us, &b.exposure_us))
    }
}

pub(super) fn headers(
    paths: &[PathBuf],
    r: &Recipe,
    stop: &AtomicBool,
) -> Result<Vec<Capture>, String> {
    paths
        .iter()
        .zip(&r.roles)
        .map(|(path, &role)| {
            check(stop)?;
            if role == Role::Ignore {
                return Ok(Capture::default());
            }
            Capture::read(path, stop)
        })
        .collect()
}

pub(super) fn suggest(
    paths: &[PathBuf],
    r: &Recipe,
    stop: &AtomicBool,
) -> Result<Vec<u16>, String> {
    let captures = headers(paths, r, stop)?;
    let mut groups = vec![0; paths.len()];
    let mut keys: Vec<&Capture> = vec![];
    for (i, c) in captures.iter().enumerate() {
        if r.roles[i] != Role::Light {
            continue;
        }
        let n = keys
            .iter()
            .position(|k| k.same_group(c))
            .unwrap_or_else(|| {
                keys.push(c);
                keys.len() - 1
            });
        groups[i] = (n + 1) as u16;
    }
    if keys.is_empty() {
        return Err(tr("Select a light before grouping.").into());
    }
    for role in [Role::Flat, Role::Dark, Role::Bias, Role::FlatDark] {
        for (i, c) in captures.iter().enumerate() {
            if r.roles[i] != role {
                continue;
            }
            let mut candidates = Vec::new();
            for (g, k) in keys.iter().enumerate() {
                let id = (g + 1) as u16;
                let compatible = if role == Role::FlatDark {
                    captures.iter().enumerate().any(|(j, f)| {
                        r.roles[j] == Role::Flat
                            && (groups[j] == 0 || groups[j] == id)
                            && c.matches(f, role)
                    })
                } else {
                    c.matches(k, role)
                };
                if compatible {
                    candidates.push(id)
                }
            }
            if c.night.is_some()
                && candidates
                    .iter()
                    .any(|&id| keys[id as usize - 1].night == c.night)
            {
                candidates.retain(|&id| keys[id as usize - 1].night == c.night);
            }
            groups[i] = match candidates.as_slice() {
                [id] => *id,
                ids if ids.len() == keys.len() => 0,
                _ => {
                    return Err(tr_format!(
                        "Check the calibration group for {0}. No unambiguous match was found.",
                        label(&paths[i])
                    ));
                }
            }
        }
    }
    Ok(groups)
}

fn members(r: &Recipe, id: u16, role: Role) -> impl Iterator<Item = usize> + '_ {
    let exact = r
        .roles
        .iter()
        .zip(&r.groups)
        .any(|(&t, &g)| t == role && g == id);
    let source = if exact { id } else { 0 };
    r.roles
        .iter()
        .enumerate()
        .filter_map(move |(i, &t)| (t == role && r.groups[i] == source).then_some(i))
}

pub(super) fn validate(paths: &[PathBuf], r: &Recipe, metadata: &[Capture]) -> Result<(), String> {
    for (i, &role) in r.roles.iter().enumerate() {
        let id = r.groups[i];
        if role != Role::Ignore
            && id != 0
            && !r
                .roles
                .iter()
                .zip(&r.groups)
                .any(|(&t, &g)| t == Role::Light && g == id)
        {
            return Err(tr_format!("Group {0} has no light frames.", id));
        }
        if role != Role::Light {
            continue;
        }
        for t in [Role::Dark, Role::Bias, Role::Flat, Role::FlatDark] {
            for j in members(r, id, t) {
                let matched = if t == Role::FlatDark {
                    let mut flats = members(r, id, Role::Flat).peekable();
                    flats.peek().is_some() && flats.all(|f| metadata[j].matches(&metadata[f], t))
                } else {
                    metadata[i].matches(&metadata[j], t)
                };
                if !matched {
                    return Err(tr_format!(
                        "Calibration mismatch in group {0}. Check {1} against {2}.",
                        id,
                        label(&paths[j]),
                        label(&paths[i])
                    ));
                }
            }
        }
    }
    Ok(())
}

pub(super) struct Calibration<'a> {
    recipe: &'a Recipe,
    cached: RefCell<Option<(u16, Masters)>>,
}

impl<'a> Calibration<'a> {
    pub fn new(recipe: &'a Recipe) -> Self {
        Self {
            recipe,
            cached: RefCell::new(None),
        }
    }

    pub fn load(
        &self,
        paths: &[PathBuf],
        i: usize,
        stop: &AtomicBool,
        mut progress: impl FnMut(&Path),
    ) -> Result<(LinearFrame, Orientation), String> {
        let id = self.recipe.groups[i];
        let mut slot = self.cached.borrow_mut();
        if slot.as_ref().is_none_or(|(g, _)| *g != id) {
            // Release old full-resolution masters before allocating another set.
            *slot = None;
            let files = |role| {
                members(self.recipe, id, role)
                    .map(|j| paths[j].clone())
                    .collect::<Vec<_>>()
            };
            let masters = Masters::build_groups(
                Groups {
                    darks: &files(Role::Dark),
                    flats: &files(Role::Flat),
                    bias: &files(Role::Bias),
                    flat_darks: &files(Role::FlatDark),
                    cosmetic: self.recipe.cosmetic,
                },
                stop,
                &mut progress,
            )
            .map_err(|e| tr_format!("Group {0} · {1}", id, e))?;
            *slot = Some((id, masters));
        }
        let (_, masters) = slot
            .as_ref()
            .ok_or_else(|| tr("Missing calibration group.").to_owned())?;
        progress(&paths[i]);
        scan::decode(masters, &paths[i], stop)
    }
}
