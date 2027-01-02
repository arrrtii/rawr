//! Same reference, registration and brush geometry for preview and export.
//! Full resolution reads at most one donor at a time.
use super::{
    check,
    files::Output,
    groups::Calibration,
    recipe::{Boundary, Integration, Mode, Recipe, Restoration, Tool},
    scan::Scan,
};
use crate::i18n::tr;
use rawr_merge::{
    LinearFrame,
    astro::{
        distortion::{self, Model},
        edit::Prepared,
        normalize::{self, Correction, Input},
        sky,
        stack::Maps,
        stars::{self, Alignment, Report},
        trails::Trails,
    },
};
use rayon::prelude::*;
use std::{borrow::Cow, path::Path, sync::atomic::AtomicBool};
mod combine;
mod finishing;

#[derive(Clone, Debug)]
pub(super) enum Fit {
    Off,
    Reference,
    Fixed,
    Aligned(Alignment),
    Failed(String),
}

#[derive(Default)]
pub(super) struct Registration {
    key: Option<Integration>,
    pub fits: Vec<Fit>,
    pub distortions: Vec<Option<Model>>,
    pub corrections: Vec<Correction>,
}

impl Registration {
    pub fn solve(
        &mut self,
        scan: &Scan,
        cfg: &Integration,
        stop: &AtomicBool,
    ) -> Result<(), String> {
        let idx = cfg.reference;
        let base = scan.light(idx)?;
        let align = cfg.align && cfg.mode != Mode::Trails;
        if self.key.as_ref().is_some_and(|p| same_registration(p, cfg)) {
            return Ok(());
        }
        let mut fits = vec![Fit::Off; scan.paths.len()];
        let mask = if cfg.mode == Mode::Landscape {
            boundary(&base.preview, &base.report, cfg, stop)?
        } else {
            Vec::new()
        };
        let filter = |report: &Report| {
            let mut r = report.clone();
            if !mask.is_empty() {
                let w = base.preview.width as usize;
                let h = base.preview.height as usize;
                r.stars.retain(|p| {
                    let x = (p.x * w as f32 / report.width as f32) as usize;
                    let y = (p.y * h as f32 / report.height as f32) as usize;
                    mask[y.min(h - 1) * w + x.min(w - 1)] >= 128
                });
            }
            r
        };
        let report = filter(&base.report);
        let motion = if cfg.tracking() {
            Some(super::specialist::motion(scan, cfg)?)
        } else {
            None
        };
        let mut distortions = vec![None; scan.paths.len()];
        fits.par_iter_mut()
            .zip(&mut distortions)
            .enumerate()
            .try_for_each(|(i, (f, model))| {
                check(stop)?;
                let Some(other) = &scan.lights[i] else {
                    return Ok(());
                };
                *f = if i == idx {
                    Fit::Reference
                } else if other.orientation != base.orientation
                    || (other.report.width, other.report.height) != (report.width, report.height)
                {
                    Fit::Failed(tr("Different dimensions or orientation").into())
                } else if let Some(track) = &motion {
                    Fit::Aligned(track[i])
                } else if !align {
                    Fit::Fixed
                } else {
                    let donor = filter(&other.report);
                    match stars::register(&report, &donor, stop) {
                        Ok(mut t) => {
                            if cfg.distortion {
                                *model = distortion::fit(&report, &donor, t, stop)?;
                                if let Some(refined) = model {
                                    t.rms = refined.rms;
                                    t.matches = refined.matches;
                                }
                            }
                            Fit::Aligned(t)
                        }
                        Err(err) => Fit::Failed(err),
                    }
                };
                Ok::<_, String>(())
            })?;
        check(stop)?;
        let corrections = fits
            .par_iter()
            .enumerate()
            .map(|(i, f)| {
                if !measure(cfg) || matches!(f, Fit::Off | Fit::Reference | Fit::Failed(_)) {
                    return Ok(Correction::default());
                }
                let other = scan.light(i)?;
                let transform = if let Fit::Aligned(t) = f {
                    Some(t)
                } else {
                    None
                };
                normalize::estimate(
                    Input {
                        image: &base.preview,
                        report: &report,
                    },
                    Input {
                        image: &other.preview,
                        report: &filter(&other.report),
                    },
                    transform,
                    &mask,
                    stop,
                )
                .map_err(|e| e.to_string())
            })
            .collect::<Result<Vec<_>, String>>()?;
        self.corrections = corrections;
        self.distortions = distortions;
        self.key = Some(cfg.clone());
        self.fits = fits;
        Ok(())
    }
}

fn measure(c: &Integration) -> bool {
    c.mode != Mode::Trails
        && !c.composing()
        && !c.tracking()
        && (c.robust || c.drizzling())
        && (c.weighted || c.normalize)
}

pub(super) fn same_registration(a: &Integration, b: &Integration) -> bool {
    a.reference == b.reference
        && a.mode == b.mode
        && a.align == b.align
        && a.distortion == b.distortion
        && a.comet == b.comet
        && (!a.tracking() || (a.enabled == b.enabled && a.first == b.first && a.last == b.last))
        && measure(a) == measure(b)
        && (a.mode != Mode::Landscape
            || (a.horizon == b.horizon
                && a.boundary == b.boundary
                && a.feather == b.feather
                && a.strokes
                    .iter()
                    .filter(|s| matches!(s.tool, Tool::Sky | Tool::Ground))
                    .eq(b
                        .strokes
                        .iter()
                        .filter(|s| matches!(s.tool, Tool::Sky | Tool::Ground)))))
}

fn boundary(
    base: &LinearFrame,
    report: &Report,
    cfg: &Integration,
    stop: &AtomicBool,
) -> Result<Vec<u8>, String> {
    let (w, h) = (base.width as usize, base.height as usize);
    let mut mask = match cfg.boundary {
        Boundary::All => vec![255; w * h],
        Boundary::Manual => {
            sky::horizon(base, cfg.horizon, cfg.feather, stop).map_err(|e| e.to_string())?
        }
        Boundary::Auto => {
            let stars = report
                .stars
                .iter()
                .map(|s| {
                    [
                        (s.x + 0.5) * w as f32 / report.width as f32 - 0.5,
                        (s.y + 0.5) * h as f32 / report.height as f32 - 0.5,
                    ]
                })
                .collect::<Vec<_>>();
            sky::detect(base, &stars, stop).map_err(|e| e.to_string())?
        }
    };
    for stroke in cfg
        .strokes
        .iter()
        .filter(|s| matches!(s.tool, Tool::Sky | Tool::Ground))
    {
        let add = (stroke.tool == Tool::Sky) != stroke.erase;
        let coverage = stroke.raster([w, h], stop)?;
        mask.par_iter_mut()
            .zip(coverage.par_iter())
            .for_each(|(v, &ink)| {
                *v = if add {
                    (*v).max(ink)
                } else {
                    (*v).min(255 - ink)
                }
            });
    }
    Ok(mask)
}

pub(super) struct Product {
    pub stack: Integration,
    pub sensitivity: f32,
    samples: Vec<[f32; 2]>,
    star_color: Option<[f32; 3]>,
    pub edit: Prepared,
    pub mask: Vec<u8>,
    pub used: usize,
    pub rejected: usize,
    pub maps: Option<Maps>,
    pub holes: usize,
    raw: Option<LinearFrame>,
    starless: Option<(rawr_merge::astro::edit::Settings, LinearFrame)>,
    restoration: Restoration,
    stellar_fwhm: f32,
    native_width: u32,
}

impl Product {
    /// Tone and mask adjustments must not register and integrate the entire
    /// sequence. Compare only the strokes that change coverage or pixels.
    pub fn refresh(&mut self, recipe: &Recipe, stop: &AtomicBool) -> Result<bool, String> {
        let cfg = &recipe.stack;
        let same_fit = self.sensitivity == recipe.settings.sensitivity
            && self.samples == recipe.samples
            && self.star_color == recipe.star_color
            && self.restoration == recipe.restoration;
        if self.stack != *cfg {
            let mut other = self.stack.clone();
            other.strokes = cfg.strokes.clone();
            if other != *cfg {
                return Ok(false);
            }
            let prev = self
                .stack
                .strokes
                .iter()
                .filter(|s| s.tool != Tool::Protect);
            let next = cfg.strokes.iter().filter(|s| s.tool != Tool::Protect);
            if same_fit && prev.clone().eq(next.clone()) {
                // Protection strokes only need a new matte. Keep the sky fit,
                // registration and directional analysis hot while painting.
                let image = self.edit.original();
                let size = [image.width as usize, image.height as usize];
                self.edit
                    .set_sky_protection(cfg.sky_protection(size, stop)?)?;
                self.stack = cfg.clone();
                self.starless = None;
                return Ok(true);
            }
            if !prev
                .filter(|s| s.tool.channel().is_none())
                .eq(next.filter(|s| s.tool.channel().is_none()))
            {
                return Ok(false);
            }
        } else if same_fit {
            return Ok(true);
        }
        self.starless = None;
        if self.star_color != recipe.star_color || self.restoration != recipe.restoration {
            let Some(frame) = &self.raw else {
                return Ok(false);
            };
            self.edit = finishing::prepare(
                frame.clone(),
                recipe,
                &self.mask,
                self.stellar_fwhm,
                self.native_width,
                stop,
            )?;
            self.star_color = recipe.star_color;
            self.restoration = recipe.restoration;
        } else {
            self.edit.resample(
                recipe.settings.sensitivity,
                &self.mask,
                &recipe.samples,
                stop,
            )?;
        }
        self.samples.clone_from(&recipe.samples);
        self.sensitivity = recipe.settings.sensitivity;
        self.stack = cfg.clone();
        self.replay(stop)?;
        Ok(true)
    }

    fn replay(&mut self, stop: &AtomicBool) -> Result<(), String> {
        let image = self.edit.original();
        let size = [image.width as usize, image.height as usize];
        self.edit
            .set_sky_protection(self.stack.sky_protection(size, stop)?)?;
        for stroke in self.stack.strokes.iter() {
            if let Some(channel) = stroke.tool.channel() {
                let coverage = stroke.raster(size, stop)?;
                self.edit.paint_mask(channel, &coverage, stroke.erase)?;
            }
        }
        Ok(())
    }
}

struct Combined {
    holes: usize,
    image: LinearFrame,
    mask: Vec<u8>,
    maps: Option<Maps>,
    used: usize,
    rejected: usize,
}

pub(super) struct Engine<'a> {
    pub scan: &'a Scan,
    pub fits: &'a [Fit],
    pub distortions: &'a [Option<Model>],
    pub corrections: &'a [Correction],
    pub native: Option<&'a Calibration<'a>>,
    pub stop: &'a AtomicBool,
    pub progress: &'a dyn Fn(&Path),
}

impl Engine<'_> {
    fn get(&self, idx: usize) -> Result<Cow<'_, LinearFrame>, String> {
        check(self.stop)?;
        let light = self.scan.light(idx)?;
        let Some(masters) = self.native else {
            return Ok(Cow::Borrowed(&light.preview));
        };
        let (frame, orientation) = masters.load(&self.scan.paths, idx, self.stop, self.progress)?;
        if orientation != light.orientation
            || (frame.width, frame.height) != (light.report.width, light.report.height)
        {
            return Err(tr("The source changed. Inspect the selection again.").into());
        }
        Ok(Cow::Owned(frame))
    }

    fn patches(&self, cfg: &Integration, image: &mut LinearFrame) -> Result<(), String> {
        let size = [image.width as usize, image.height as usize];
        let mut cached = None;
        for stroke in cfg.strokes.iter().filter(|s| s.tool == Tool::Patch) {
            let idx = stroke.source;
            if cached.as_ref().is_none_or(|(i, _)| *i != idx) {
                cached = Some((idx, self.get(idx)?));
            }
            let Some((_, frame)) = &cached else { continue };
            let doubled = cfg.drizzling()
                && (frame.width * 2, frame.height * 2) == (image.width, image.height);
            if !doubled && (frame.width, frame.height) != (image.width, image.height) {
                return Err(tr("Choose a patch frame with matching dimensions.").into());
            }
            let mask = stroke.raster(size, self.stop)?;
            image
                .rgb
                .par_iter_mut()
                .zip(&mask)
                .enumerate()
                .for_each(|(index, (dst, &a))| {
                    if a == 0 {
                        return;
                    }
                    let src = if doubled {
                        let w = size[0];
                        let x =
                            ((index % w) as f32 * 0.5 - 0.25).clamp(0., frame.width as f32 - 1.);
                        let y =
                            ((index / w) as f32 * 0.5 - 0.25).clamp(0., frame.height as f32 - 1.);
                        frame.sample_bilinear(x, y)
                    } else {
                        frame.rgb[index]
                    };
                    let alpha = f32::from(a) / 255.;
                    for i in 0..3 {
                        dst[i] += (src[i] - dst[i]) * alpha;
                    }
                });
        }
        Ok(())
    }

    fn combine(&self, recipe: &Recipe) -> Result<Combined, String> {
        let cfg = &recipe.stack;
        let base = self.get(cfg.reference)?;
        let data = &self.scan.light(cfg.reference)?.report;
        if let Some(channels) = cfg.channels.as_ref().filter(|_| cfg.composing()) {
            return self.channels(cfg, &base, data, channels);
        }
        let mask = if cfg.mode == Mode::Deep {
            vec![]
        } else {
            boundary(&base, data, cfg, self.stop)?
        };
        let mut donors = Vec::new();
        let mut rejected = 0;
        for (i, fit) in self.fits.iter().enumerate() {
            if !cfg.active(i) {
                continue;
            }
            match fit {
                Fit::Off => continue,
                Fit::Failed(_) => {
                    rejected += 1;
                    continue;
                }
                _ => donors.push(i),
            }
        }
        let used = donors.len();
        if used == 0 {
            return Err(tr("Choose at least one usable light inside the selected range.").into());
        }
        let (w, h) = (base.width, base.height);
        if cfg.drizzling() {
            donors.sort_by_key(|&i| recipe.groups[i]);
            return self.drizzle(cfg, &base, data, &donors, rejected);
        }
        let mut maps = None;
        let result = if cfg.mode == Mode::Trails {
            if used < 2 {
                return Err(tr("Star trails require at least two matching lights.").into());
            }
            let mut trails = Trails::new(w, h, cfg.trails).map_err(|e| e.to_string())?;
            for (n, &i) in donors.iter().enumerate() {
                let frame = if i == cfg.reference {
                    Cow::Borrowed(base.as_ref())
                } else {
                    self.get(i)?
                };
                trails
                    .push(&frame, n as f32 / (used - 1) as f32, self.stop)
                    .map_err(|e| e.to_string())?;
            }
            // Apply sky feathering exactly once, after all tonal adjustments.
            trails
                .finish(&base, &[], self.stop)
                .map_err(|e| e.to_string())?
        } else if used == 1 && !cfg.robust {
            base.into_owned()
        } else {
            // Ordered trails keep capture order. For integrations, visit each
            // calibration group in one pass so a master set fits in memory.
            donors.sort_by_key(|&i| recipe.groups[i]);
            let (image, counts) = self.integrate_lights(cfg, &base, &mask, data, &donors)?;
            maps = counts;
            image
        };
        Ok(Combined {
            image: result,
            mask,
            maps,
            used,
            rejected,
            holes: 0,
        })
    }

    pub fn master(&self, recipe: &Recipe) -> Result<LinearFrame, String> {
        if recipe.stack.composing() {
            return Err(tr("Use edited export for a channel mix.").into());
        }
        if recipe.stack.mode == Mode::Trails {
            return Err(tr("Use edited export for star trails.").into());
        }
        let Combined { image, mask, .. } = self.combine(recipe)?;
        self.blend(image, &mask, recipe.stack.reference, 1., 1.)
    }

    pub fn build(&self, recipe: &Recipe) -> Result<Product, String> {
        let cfg = &recipe.stack;
        let Combined {
            image: mut result,
            mask,
            mut maps,
            used,
            rejected,
            holes,
        } = self.combine(recipe)?;
        if self.native.is_some() {
            maps = None
        }
        self.patches(cfg, &mut result)?;
        let sensitivity = recipe.settings.sensitivity;
        let report = &self.scan.light(cfg.reference)?.report;
        let raw = self.native.is_none().then(|| result.clone());
        let edit = finishing::prepare(result, recipe, &mask, report.fwhm, report.width, self.stop)?;
        let mut product = Product {
            starless: None,
            raw,
            holes,
            restoration: recipe.restoration,
            stellar_fwhm: report.fwhm,
            native_width: report.width,
            stack: cfg.clone(),
            sensitivity,
            samples: recipe.samples.clone(),
            star_color: recipe.star_color,
            edit,
            mask,
            used,
            rejected,
            maps,
        };
        product.replay(self.stop)?;
        Ok(product)
    }

    pub fn render(&self, product: &mut Product, recipe: &Recipe) -> Result<LinearFrame, String> {
        if recipe.star_mix == 1. {
            return self.render_output(product, recipe, Output::Fits);
        }
        let mut frame = product.edit.render(recipe.settings, self.stop)?;
        // Amount, sky EV and display changes reuse the previous reconstruction.
        if product
            .starless
            .as_ref()
            .is_none_or(|(settings, _)| settings != &recipe.settings)
        {
            let clean =
                rawr_merge::astro::layers::starless(&frame, product.edit.masks()[0], self.stop)
                    .map_err(|e| e.to_string())?;
            product.starless = Some((recipe.settings, clean));
        }
        if let Some((_, clean)) = &product.starless {
            rawr_merge::astro::layers::mix(&mut frame, clean, recipe.star_mix, self.stop)
                .map_err(|e| e.to_string())?;
        }
        self.blend(
            frame,
            &product.mask,
            recipe.stack.reference,
            recipe.sky_ev.exp2(),
            recipe.ground_ev.exp2(),
        )
    }

    fn blend(
        &self,
        mut result: LinearFrame,
        mask: &[u8],
        reference: usize,
        sky_gain: f32,
        ground_gain: f32,
    ) -> Result<LinearFrame, String> {
        if mask.is_empty() && sky_gain == 1. {
            return Ok(result);
        }
        let base = if mask.is_empty() {
            None
        } else {
            Some(self.get(reference)?)
        };
        let stop = self.stop;
        result
            .rgb
            .par_chunks_mut(4096)
            .enumerate()
            .try_for_each(|(n, row)| {
                check(stop)?;
                for (j, p) in row.iter_mut().enumerate() {
                    let i = n * 4096 + j;
                    if let Some(base) = &base {
                        let alpha = f32::from(mask[i]) / 255.;
                        for (ch, c) in p.iter_mut().enumerate() {
                            *c = *c * sky_gain * alpha
                                + base.rgb[i][ch] * ground_gain * (1. - alpha);
                        }
                    } else if sky_gain != 1. {
                        *p = p.map(|v| v * sky_gain)
                    }
                }
                Ok::<_, String>(())
            })?;
        Ok(result)
    }
}
