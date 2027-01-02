//! Native integrates in row bands when the clipping state would be large.
//! Each band uses full-frame coordinates for registration and interpolation.
use super::super::recipe::Channels;
use super::{Combined, Engine, Fit, Integration, Report, check};
use crate::i18n::tr;
use rawr_merge::{
    LinearFrame,
    astro::{
        drizzle::Drizzle,
        stack::{Maps, RobustStack, Sample, Stack, Warp},
    },
};
use rayon::prelude::*;
use std::borrow::Cow;

impl Engine<'_> {
    fn warp(&self, i: usize, report: &Report) -> Option<Warp> {
        match self.fits[i] {
            Fit::Aligned(transform) => Some(Warp {
                transform,
                original: [report.width, report.height],
                distortion: self.distortions[i],
            }),
            _ => None,
        }
    }

    fn sample<'a>(
        &self,
        cfg: &Integration,
        i: usize,
        frame: &'a LinearFrame,
        mask: &'a [u8],
        report: &Report,
    ) -> Sample<'a> {
        let c = &self.corrections[i];
        Sample {
            frame,
            warp: self.warp(i, report),
            sky: mask,
            gain: if cfg.normalize { c.gain } else { 1. },
            offset: if cfg.normalize { c.offset } else { [0.; 3] },
            weight: if cfg.weighted { c.weight } else { 1. },
        }
    }

    pub(super) fn integrate_lights(
        &self,
        cfg: &Integration,
        base: &LinearFrame,
        mask: &[u8],
        data: &Report,
        donors: &[usize],
    ) -> Result<(LinearFrame, Option<Maps>), String> {
        let (w, h) = (base.width, base.height);
        let frame = |i| {
            if i == cfg.reference {
                Ok(Cow::Borrowed(base))
            } else {
                self.get(i)
            }
        };
        if !cfg.robust {
            let mut fast = Stack::new(w, h, cfg.reject, data.noise).map_err(|e| e.to_string())?;
            for &i in donors {
                let input = frame(i)?;
                fast.push(&input, self.warp(i, data), mask, self.stop)
                    .map_err(|e| e.to_string())?;
            }
            return fast
                .finish(base, self.stop)
                .map(|p| (p, None))
                .map_err(|e| e.to_string());
        }
        // Avoid allocating outlier state if the stack is too short to clip.
        let sigma = if cfg.reject && donors.len() >= 3 {
            cfg.sigma
        } else {
            0.
        };
        // The clipped accumulator uses 100 bytes per pixel, the weighted
        // mean 18. Keep each below 768 MiB. Previews fit in one band.
        let bytes = if sigma > 0. { 100 } else { 18 };
        let rows = (768 * 1024 * 1024 / bytes / w).clamp(1, h);
        let mut joined = Vec::new();
        if rows < h {
            joined
                .try_reserve_exact(base.rgb.len())
                .map_err(|_| tr("Insufficient memory for Astro output.").to_owned())?;
        }
        for y in (0..h).step_by(rows as usize) {
            check(self.stop)?;
            let mut stack = RobustStack::band(w, h, y, rows.min(h - y), data.noise, sigma)
                .map_err(|e| e.to_string())?;
            for &i in donors {
                let input = frame(i)?;
                let sample = self.sample(cfg, i, &input, mask, data);
                stack.push(sample, self.stop).map_err(|e| e.to_string())?;
            }
            let (band, maps) = stack.finish(base, self.stop).map_err(|e| e.to_string())?;
            if rows == h {
                return Ok((band, Some(maps)));
            }
            joined.extend_from_slice(&band.rgb);
        }
        Ok((
            LinearFrame {
                width: w,
                height: h,
                rgb: joined,
            },
            None,
        ))
    }

    pub(super) fn drizzle(
        &self,
        cfg: &Integration,
        base: &LinearFrame,
        data: &Report,
        donors: &[usize],
        rejected: usize,
    ) -> Result<Combined, String> {
        if !cfg.align || donors.len() < 2 {
            return Err(tr("Drizzle needs at least two aligned lights.").into());
        }
        if u64::from(data.width) * u64::from(data.height) > 16_000_000
            || data.width.max(data.height) > u16::MAX as u32 / 2
        {
            return Err(
                tr("2× drizzle supports inputs up to 16 MP and 32,767 pixels per side.").into(),
            );
        }
        let mut drizzle =
            Drizzle::new(base.width, base.height, cfg.pixfrac).map_err(|e| e.to_string())?;
        for &i in donors {
            let frame = if i == cfg.reference {
                Cow::Borrowed(base)
            } else {
                self.get(i)?
            };
            let s = self.sample(cfg, i, &frame, &[], data);
            drizzle
                .push(&frame, s.warp, s.gain, s.offset, s.weight, self.stop)
                .map_err(|e| e.to_string())?;
        }
        let (image, holes) = drizzle.finish(base, self.stop).map_err(|e| e.to_string())?;
        Ok(Combined {
            image,
            mask: vec![],
            maps: None,
            used: donors.len(),
            rejected,
            holes,
        })
    }

    pub(super) fn channels(
        &self,
        cfg: &Integration,
        base: &LinearFrame,
        report: &Report,
        mix: &Channels,
    ) -> Result<Combined, String> {
        let (w, h) = (base.width, base.height);
        let mut image = LinearFrame::zeros(w, h);
        let stop = self.stop;
        // Project each selected mono master directly to the reference grid.
        // Repeated source slots (e.g. HOO) cost just one decode.
        let mut seen = std::collections::BTreeSet::new();
        for (slot, i) in mix
            .sources
            .iter()
            .copied()
            .enumerate()
            .chain(mix.luminance.map(|i| (3, i)))
        {
            if !self.scan.metadata[i].observation.is_mono()
                || matches!(self.fits[i], Fit::Failed(_) | Fit::Off)
            {
                return Err(tr("Choose monochrome FITS masters that match the reference grid. Check Frames for alignment errors.").into());
            }
            if !seen.insert(i) && slot != 3 {
                continue;
            }
            let input = if i == cfg.reference {
                Cow::Borrowed(base)
            } else {
                self.get(i)?
            };
            let warp = self.warp(i, report);
            let sx = report.width as f32 / w as f32;
            let sy = report.height as f32 / h as f32;
            let factors = mix.weights.map(|row| {
                row.iter()
                    .zip(mix.sources)
                    .filter(|(_, idx)| *idx == i)
                    .map(|(v, _)| *v)
                    .sum::<f32>()
            });
            image
                .rgb
                .par_chunks_mut(w as usize)
                .enumerate()
                .try_for_each(|(y, row)| {
                    check(stop)?;
                    for (x, pixel) in row.iter_mut().enumerate() {
                        let v = if let Some(warp) = warp {
                            let [a, b] =
                                warp.map((x as f32 + 0.5) * sx - 0.5, (y as f32 + 0.5) * sy - 0.5);
                            let (u, v) = ((a + 0.5) / sx - 0.5, (b + 0.5) / sy - 0.5);
                            if !(u >= 0. && v >= 0. && u <= (w - 1) as f32 && v <= (h - 1) as f32) {
                                continue;
                            }
                            input.sample_bilinear(u, v)[0]
                        } else {
                            input.rgb[y * w as usize + x][0]
                        };
                        if slot == 3 {
                            let y = rawr_color::REC2020_TO_XYZ_D65.mul_vec(*pixel)[1];
                            let delta = (v - y) * mix.amount;
                            for c in pixel.iter_mut() {
                                *c += delta;
                            }
                        } else {
                            for (c, f) in pixel.iter_mut().zip(factors) {
                                *c += v * f;
                            }
                        }
                    }
                    Ok::<_, String>(())
                })?;
        }
        Ok(Combined {
            image,
            mask: vec![],
            maps: None,
            used: seen.len(),
            rejected: 0,
            holes: 0,
        })
    }
}
