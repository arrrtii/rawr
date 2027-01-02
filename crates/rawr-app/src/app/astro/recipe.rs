//! Editable recipe. Images are supplied by the user's current selection.
//! Imported setup files have no authority to open paths or pick destinations.
use super::check;
use crate::app::time_brush::mask::{Brush, Coverage};
use crate::i18n::tr;
use rawr_merge::astro::{edit, trails};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, atomic::AtomicBool};

pub(super) const MAX_FILES: usize = 512;
pub(super) const MAX_POINTS: usize = 100_000;
pub(super) const MAX_STROKES: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum Mode {
    Landscape,
    Deep,
    Trails,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum Role {
    Light,
    Dark,
    FlatDark,
    Flat,
    Bias,
    Ignore,
}

impl Role {
    pub fn label(self) -> &'static str {
        match self {
            Self::Light => tr("Light"),
            Self::Dark => tr("Dark"),
            Self::FlatDark => tr("Flat dark"),
            Self::Flat => tr("Flat"),
            Self::Bias => tr("Bias"),
            Self::Ignore => tr("Ignore"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum Boundary {
    Auto,
    Manual,
    All,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum Tool {
    Look,
    Sky,
    Ground,
    Patch,
    Stars,
    Nebula,
    Background,
    Protect,
}
impl Tool {
    pub fn channel(self) -> Option<usize> {
        match self {
            Self::Stars => Some(0),
            Self::Nebula => Some(1),
            Self::Background => Some(2),
            _ => None,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Look => tr("Inspect"),
            Self::Sky => tr("Sky"),
            Self::Ground => tr("Ground"),
            Self::Patch => tr("Paint from frame"),
            Self::Stars => tr("Stars"),
            Self::Nebula => tr("Nebula"),
            Self::Background => tr("Background"),
            Self::Protect => tr("Protect detail"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct Stroke {
    pub tool: Tool,
    pub source: usize,
    pub erase: bool,
    pub radius: f32,
    pub points: Vec<[f32; 2]>,
}

impl Stroke {
    pub fn raster(&self, size: [usize; 2], stop: &AtomicBool) -> Result<Vec<u8>, String> {
        let mut mask = Coverage::new(size);
        self.paint(&mut mask, false, stop)?;
        Ok(mask.alpha)
    }

    fn paint(&self, mask: &mut Coverage, erase: bool, stop: &AtomicBool) -> Result<(), String> {
        let brush = Brush {
            radius: self.radius,
            softness: 0.6,
            erase,
        };
        for (i, &p) in self.points.iter().enumerate() {
            check(stop)?;
            mask.segment(brush, self.points[i.saturating_sub(1)], p);
        }
        Ok(())
    }
}

fn default_sigma() -> f32 {
    3.5
}
fn default_pixfrac() -> f32 {
    0.8
}
fn default_star_mix() -> f32 {
    1.
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct Track {
    pub frames: [usize; 2],
    pub points: [[f32; 2]; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct Photometry {
    pub target: Option<[f32; 2]>,
    pub comparison: Option<[f32; 2]>,
    pub radius: f32,
    pub saturation: f32,
}

impl Default for Photometry {
    fn default() -> Self {
        Self {
            target: None,
            comparison: None,
            radius: 5.,
            saturation: 1.,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct Channels {
    pub sources: [usize; 3],
    pub weights: [[f32; 3]; 3],
    pub luminance: Option<usize>,
    pub amount: f32,
}

impl Channels {
    pub fn inputs(&self) -> impl Iterator<Item = usize> + '_ {
        self.sources.iter().copied().chain(self.luminance)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct Restoration {
    pub iterations: u8,
    pub denoise: f32,
    pub fwhm: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct Integration {
    pub mode: Mode,
    pub reference: usize,
    pub enabled: Vec<bool>,
    pub first: usize,
    pub last: usize,
    pub boundary: Boundary,
    pub horizon: f32,
    pub feather: f32,
    pub reject: bool,
    #[serde(default)]
    pub robust: bool,
    #[serde(default = "default_sigma")]
    pub sigma: f32,
    #[serde(default)]
    pub normalize: bool,
    #[serde(default)]
    pub weighted: bool,
    pub align: bool,
    #[serde(default)]
    pub distortion: bool,
    #[serde(default)]
    pub drizzle: bool,
    #[serde(default = "default_pixfrac")]
    pub pixfrac: f32,
    #[serde(default)]
    pub channels: Option<Channels>,
    #[serde(default)]
    pub comet: Option<Track>,
    pub trails: trails::Settings,
    pub strokes: Arc<Vec<Stroke>>,
}

impl Integration {
    pub fn sky_protection(&self, size: [usize; 2], stop: &AtomicBool) -> Result<Vec<u8>, String> {
        let mut mask = None;
        for stroke in self.strokes.iter().filter(|s| s.tool == Tool::Protect) {
            let mask = mask.get_or_insert_with(|| Coverage::new(size));
            stroke.paint(mask, stroke.erase, stop)?;
        }
        Ok(mask.map_or_else(Vec::new, |m| m.alpha))
    }

    pub fn tracking(&self) -> bool {
        self.mode == Mode::Deep && self.comet.is_some()
    }
    pub fn drizzling(&self) -> bool {
        self.mode == Mode::Deep && self.drizzle
    }
    pub fn composing(&self) -> bool {
        self.mode == Mode::Deep && self.channels.is_some()
    }
    pub fn active(&self, i: usize) -> bool {
        self.enabled[i]
            && ((self.mode != Mode::Trails && i == self.reference)
                || (self.first..=self.last).contains(&i))
    }
    pub fn push(&mut self, stroke: Stroke) -> Result<(), String> {
        if self.strokes.len() >= MAX_STROKES || self.points() + stroke.points.len() > MAX_POINTS {
            return Err(tr("Brush history is full. Undo some strokes before continuing.").into());
        }
        Arc::make_mut(&mut self.strokes).push(stroke);
        Ok(())
    }
    pub fn points(&self) -> usize {
        self.strokes.iter().map(|s| s.points.len()).sum()
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct Recipe {
    pub roles: Vec<Role>,
    #[serde(default)]
    pub groups: Vec<u16>,
    #[serde(default)]
    pub cosmetic: bool,
    pub stack: Integration,
    pub settings: edit::Settings,
    pub ground_ev: f32,
    #[serde(default)]
    pub samples: Vec<[f32; 2]>,
    #[serde(default)]
    pub star_color: Option<[f32; 3]>,
    #[serde(default)]
    pub solution: Option<Arc<super::astrometry::SolutionInfo>>,
    #[serde(default)]
    pub restoration: Restoration,
    #[serde(default = "default_star_mix")]
    pub star_mix: f32,
    #[serde(default)]
    pub photometry: Photometry,
    pub sky_ev: f32,
}

impl Recipe {
    pub fn new(n: usize, reference: usize) -> Self {
        Self {
            roles: vec![Role::Light; n],
            groups: vec![1; n],
            cosmetic: false,
            stack: Integration {
                mode: if n == 1 { Mode::Deep } else { Mode::Landscape },
                reference,
                enabled: vec![true; n],
                first: 0,
                last: n.saturating_sub(1),
                boundary: Boundary::Auto,
                horizon: 0.66,
                feather: 0.012,
                reject: true,
                robust: false,
                sigma: default_sigma(),
                normalize: false,
                weighted: false,
                align: true,
                distortion: false,
                drizzle: false,
                pixfrac: default_pixfrac(),
                channels: None,
                comet: None,
                trails: Default::default(),
                strokes: Default::default(),
            },
            settings: Default::default(),
            ground_ev: 0.,
            samples: vec![],
            star_color: None,
            solution: None,
            restoration: Restoration::default(),
            star_mix: default_star_mix(),
            photometry: Photometry::default(),
            sky_ev: 0.,
        }
    }

    pub fn validate(&self, n: usize) -> Result<(), String> {
        let c = &self.stack;
        let s = &self.settings;
        let in_range = |v: &f32| (0.0..=1.0).contains(v);
        if !(1..=MAX_FILES).contains(&n)
            || self.roles.len() != n
            || !(1.5..=40.).contains(&self.photometry.radius)
            || !(0.01..=1e6).contains(&self.photometry.saturation)
            || self
                .photometry
                .target
                .iter()
                .chain(&self.photometry.comparison)
                .flatten()
                .any(|v| !in_range(v))
            || c.comet.is_some_and(|track| {
                c.drizzle
                    || c.channels.is_some()
                    || track.frames[0] >= track.frames[1]
                    || track
                        .frames
                        .iter()
                        .any(|&i| self.roles.get(i) != Some(&Role::Light))
                    || track.points.iter().flatten().any(|v| !in_range(v))
            })
            || self.restoration.iterations > 12
            || !in_range(&self.restoration.denoise)
            || (self.restoration.fwhm != 0. && !(0.5..=12.).contains(&self.restoration.fwhm))
            || !(0.0..=2.).contains(&self.star_mix)
            || !(0.4..=1.).contains(&c.pixfrac)
            || c.channels.as_ref().is_some_and(|mix| {
                c.drizzle
                    || mix
                        .inputs()
                        .any(|i| self.roles.get(i) != Some(&Role::Light))
                    || !in_range(&mix.amount)
                    || mix
                        .weights
                        .iter()
                        .flatten()
                        .any(|v| !(0.0..=2.0).contains(v))
            })
            || self.samples.len() > 64
            || self.samples.iter().flatten().any(|v| !in_range(v))
            || self
                .star_color
                .is_some_and(|g| g.iter().any(|v| !(0.01..=100.0).contains(v)))
            || self.groups.len() != n
            || self
                .groups
                .iter()
                .zip(&self.roles)
                .any(|(&id, &role)| id > 999 || id == 0 && role == Role::Light)
            || !(2.0..=6.0).contains(&c.sigma)
            || !s.deep.is_valid()
            || c.enabled.len() != n
            || c.first > c.last
            || c.last >= n
            || c.reference >= n
            || ![
                s.stars_ev,
                s.nebula_ev,
                s.background_ev,
                self.ground_ev,
                self.sky_ev,
            ]
            .iter()
            .all(|v| (-4.0..=4.0).contains(v))
            || ![
                c.horizon,
                c.trails.gap,
                s.sensitivity,
                s.stretch,
                s.pollution,
            ]
            .iter()
            .all(in_range)
            || !(0.0..=0.2).contains(&c.feather)
            || !(-1.0..=1.0).contains(&c.trails.fade)
            || c.strokes.len() > MAX_STROKES
            || c.points() > MAX_POINTS
            || c.strokes.iter().any(|b| {
                b.source >= n
                    || b.points.is_empty()
                    || b.tool == Tool::Look
                    || !(0.001..=0.15).contains(&b.radius)
                    || b.points.iter().flatten().any(|v| !in_range(v))
                    || b.tool == Tool::Patch && self.roles[b.source] != Role::Light
            })
        {
            return Err(tr("Invalid Astro settings or brush data.").into());
        }
        if self.roles[c.reference] != Role::Light || !c.enabled[c.reference] {
            return Err(tr("Choose an included light as the reference.").into());
        }
        Ok(())
    }
}
