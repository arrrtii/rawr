//! Scene-linear separation and stretching for astronomical images.
//!
//! The reusable state holds a fitted sky, the original and three bytes of
//! coverage per pixel. Exposure, gradient and stretch changes require just
//! one independent pass over the pixels, in the same order at either size.
mod deep;
mod gradient;
mod samples;
mod separation;
mod surface;
#[cfg(test)]
mod tests;

use crate::{LinearFrame, rec2020_luminance};
pub use deep::DeepStretch;
use gradient::Sky;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Exposure offsets in stops, in the range -4 through 4.
    pub stars_ev: f32,
    pub nebula_ev: f32,
    pub background_ev: f32,
    /// Fraction of the spatial sky gradient to subtract, from 0 to 1.
    pub pollution: f32,
    /// Normalized strength of a hue-preserving asinh stretch.
    pub stretch: f32,
    /// Higher values include fainter stars and diffuse structures.
    pub sensitivity: f32,
    /// Optional sky-referenced alternative to the standard gradient/asinh pass.
    pub deep: DeepStretch,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            stars_ev: 0.,
            nebula_ev: 0.,
            background_ev: 0.,
            pollution: 0.,
            stretch: 0.,
            sensitivity: 0.5,
            deep: DeepStretch::default(),
        }
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum EditError {
    #[error("Astro editing cancelled")]
    Cancelled,
    #[error("Invalid Astro image dimensions or pixel buffer ({0} × {1})")]
    Dimensions(u32, u32),
    #[error("Astro image contains invalid linear samples")]
    InvalidPixel,
    #[error("Invalid Astro mask channel or coverage length")]
    InvalidMask,
    #[error("Astro settings are outside the supported range")]
    InvalidSettings,
    #[error("Astro gradient sample points are outside the normalized image bounds")]
    InvalidSamples,
    #[error("Rebuild Astro masks after changing sensitivity")]
    StaleMasks,
}

impl From<EditError> for String {
    fn from(error: EditError) -> Self {
        error.to_string()
    }
}

fn check(cancel: &AtomicBool) -> Result<(), EditError> {
    if cancel.load(Ordering::Acquire) {
        return Err(EditError::Cancelled);
    }
    Ok(())
}

#[derive(Debug)]
pub struct Prepared {
    frame: LinearFrame,
    sky: Sky,
    sensitivity: f32,
    masks: [Vec<u8>; 3],
    sky_protection: Vec<u8>,
    deep: deep::Background,
}

impl Prepared {
    pub fn new(
        frame: LinearFrame,
        sensitivity: f32,
        cancel: &AtomicBool,
    ) -> Result<Self, EditError> {
        Self::with_sky(frame, sensitivity, &[], cancel)
    }

    /// Omit the foreground when estimating the color gradient, read noise
    /// and emission masks. An empty slice means the entire frame is sky.
    /// The caller composites the edited sky using the original soft matte.
    pub fn with_sky(
        frame: LinearFrame,
        sensitivity: f32,
        sky: &[u8],
        cancel: &AtomicBool,
    ) -> Result<Self, EditError> {
        Self::with_samples(frame, sensitivity, sky, &[], cancel)
    }

    /// Estimate the sky gradient from user-placed normalized `[0, 1]^2` points
    /// when at least three usable noncollinear sky points are provided; fall
    /// back to the automatic model when fewer than three points or a
    /// degenerate configuration is supplied.
    pub fn with_samples(
        frame: LinearFrame,
        sensitivity: f32,
        coverage: &[u8],
        points: &[[f32; 2]],
        cancel: &AtomicBool,
    ) -> Result<Self, EditError> {
        check(cancel)?;
        let pixels = u64::from(frame.width) * u64::from(frame.height);
        if pixels == 0
            || pixels != frame.rgb.len() as u64
            || pixels > crate::fusion::MAX_PIXELS as u64
            || frame.width.max(frame.height) > u16::MAX as u32
        {
            return Err(EditError::Dimensions(frame.width, frame.height));
        }
        let (sky, masks) = detect_with_samples(&frame, sensitivity, coverage, points, cancel)?;
        Ok(Self {
            deep: deep::Background::new(coverage, points),
            sky_protection: Vec::new(),
            frame,
            sky,
            sensitivity,
            masks,
        })
    }

    pub fn original(&self) -> &LinearFrame {
        &self.frame
    }

    /// Reset to automatic masks while retaining the integrated image.
    /// Replay brush corrections afterwards. Cancellation leaves the previous
    /// fit and all hand-painted masks intact.
    pub fn redetect(
        &mut self,
        sensitivity: f32,
        sky: &[u8],
        cancel: &AtomicBool,
    ) -> Result<(), EditError> {
        self.resample(sensitivity, sky, &[], cancel)
    }

    /// Refit the sky gradient from normalized user sample points and
    /// regenerate automatic separation masks while retaining the integrated
    /// image allocation. Replay brush corrections afterwards. Cancellation or
    /// validation failure leaves the previous fit and masks intact.
    pub fn resample(
        &mut self,
        sensitivity: f32,
        coverage: &[u8],
        points: &[[f32; 2]],
        cancel: &AtomicBool,
    ) -> Result<(), EditError> {
        let (sky, masks) = detect_with_samples(&self.frame, sensitivity, coverage, points, cancel)?;
        self.sky = sky;
        self.deep = deep::Background::new(coverage, points);
        self.sensitivity = sensitivity;
        self.masks = masks;
        Ok(())
    }

    /// Render the modeled scene-linear sky gradient field for visual inspection.
    pub fn gradient_preview(&self, cancel: &AtomicBool) -> Result<LinearFrame, EditError> {
        self.gradient_for(false, cancel)
    }

    /// Show the same fitted field that the selected stretch will subtract.
    pub fn gradient_for(&self, deep: bool, cancel: &AtomicBool) -> Result<LinearFrame, EditError> {
        check(cancel)?;
        let profile = deep.then(|| self.deep.profile(self, cancel)).transpose()?;
        let w = self.frame.width as usize;
        let mut output = LinearFrame::zeros(self.frame.width, self.frame.height);
        output
            .rgb
            .par_chunks_mut(w)
            .enumerate()
            .try_for_each(|(y, row)| {
                check(cancel)?;
                let base = self.sky.row(y);
                for (x, dst) in row.iter_mut().enumerate() {
                    *dst = self.sky.at(base, x);
                    if let Some(model) = profile {
                        *dst = model.field(*dst, x, y);
                    }
                }
                Ok(())
            })?;
        check(cancel)?;
        Ok(output)
    }

    /// Row-major weights for the compact, diffuse and background components
    /// of the signal above the fitted sky. They sum to 255 at each pixel.
    pub fn masks(&self) -> [&[u8]; 3] {
        self.masks.each_ref().map(Vec::as_slice)
    }

    /// Optional painted protection for Sky denoise only. Independent of
    /// component separation, exposure and refitting the sky gradient.
    pub fn sky_protection(&self) -> &[u8] {
        &self.sky_protection
    }

    /// Full coverage keeps the prior edit. Empty removes the override.
    pub fn set_sky_protection(&mut self, mask: Vec<u8>) -> Result<(), EditError> {
        if !mask.is_empty() && mask.len() != self.frame.rgb.len() {
            return Err(EditError::InvalidMask);
        }
        self.sky_protection = mask;
        Ok(())
    }

    /// Blend a brush stroke into one component, retaining the relative
    /// coverage of the others. Erasing a pure source reveals sky. Erasing
    /// pure sky reveals diffuse signal without inventing point sources.
    pub fn paint_mask(
        &mut self,
        channel: usize,
        coverage: &[u8],
        erase: bool,
    ) -> Result<(), EditError> {
        if channel >= self.masks.len() || coverage.len() != self.frame.rgb.len() {
            return Err(EditError::InvalidMask);
        }
        let [stars, nebula, sky] = &mut self.masks;
        let (target, other, fallback) = match channel {
            0 => (stars, nebula, sky),
            1 => (nebula, stars, sky),
            _ => (sky, stars, nebula),
        };
        target
            .par_chunks_mut(4096)
            .zip(other.par_chunks_mut(4096))
            .zip(fallback.par_chunks_mut(4096))
            .zip(coverage.par_chunks(4096))
            .for_each(|(((target, other), fallback), alpha)| {
                for (i, &amount) in alpha.iter().enumerate() {
                    if amount == 0 {
                        continue;
                    }
                    let old = u32::from(target[i]);
                    let alpha = u32::from(amount);
                    let goal = if erase { 0 } else { 255 };
                    let next = (old * (255 - alpha) + goal * alpha + 127) / 255;
                    let remaining = 255 - next;
                    let old_rest = 255 - old;
                    let share = (remaining * u32::from(other[i]) + old_rest / 2)
                        .checked_div(old_rest)
                        .unwrap_or(0);
                    target[i] = next as u8;
                    other[i] = share as u8;
                    fallback[i] = (remaining - share) as u8;
                }
            });
        Ok(())
    }

    pub fn render(
        &self,
        settings: Settings,
        cancel: &AtomicBool,
    ) -> Result<LinearFrame, EditError> {
        check(cancel)?;
        let gains = Gains::new(settings)?;
        if settings.sensitivity != self.sensitivity {
            return Err(EditError::StaleMasks);
        }
        if settings.deep.enabled {
            return self.render_deep(settings.deep, gains, cancel);
        }
        let w = self.frame.width as usize;
        let mut output = LinearFrame::zeros(self.frame.width, self.frame.height);
        output
            .rgb
            .par_chunks_mut(w)
            .enumerate()
            .try_for_each(|(y, row)| {
                check(cancel)?;
                let start = w * y;
                let source = &self.frame.rgb[start..start + w];
                if gains.uniform && gains.pollution == 0.0 && gains.curvature == 0.0 {
                    if gains.background == 1.0 {
                        row.copy_from_slice(source);
                    } else {
                        for (dst, rgb) in row.iter_mut().zip(source) {
                            *dst = rgb.map(|v| v * gains.background);
                        }
                    }
                    return Ok(());
                }
                let stars = &self.masks[0][start..start + w];
                let nebula = &self.masks[1][start..start + w];
                let base = self.sky.row(y);
                for (x, dst) in row.iter_mut().enumerate() {
                    let rgb = source[x];
                    let sky = self.sky.at(base, x);
                    let gain = gains.background
                        + gains.stars * f32::from(stars[x])
                        + gains.nebula * f32::from(nebula[x]);
                    // Split additive sky light from the source before applying
                    // exposure, so turning a bright star down cannot punch a
                    // dark hole into the background. Subtract the same fitted
                    // pollution underneath stars and diffuse regions too.
                    for c in 0..3 {
                        let signal = (rgb[c] - sky[c]).max(0.);
                        let floor = rgb[c] - signal;
                        let correction = (sky[c] - self.sky.minimum[c]).max(0.) * gains.pollution;
                        dst[c] = (floor - correction).max(0.) * gains.background + signal * gain;
                    }
                    if gains.curvature > 0. {
                        let luma = rec2020_luminance(*dst).max(f32::EPSILON);
                        let scale = (luma * gains.curvature).asinh() / luma * gains.normalizer;
                        *dst = dst.map(|v| v * scale);
                    }
                }
                Ok(())
            })?;
        check(cancel)?;
        Ok(output)
    }
}

fn detect_with_samples(
    frame: &LinearFrame,
    sensitivity: f32,
    coverage: &[u8],
    points: &[[f32; 2]],
    cancel: &AtomicBool,
) -> Result<(Sky, [Vec<u8>; 3]), EditError> {
    check(cancel)?;
    if !(0.0..=1.0).contains(&sensitivity) {
        return Err(EditError::InvalidSettings);
    }
    if !coverage.is_empty() && coverage.len() != frame.rgb.len() {
        return Err(EditError::InvalidMask);
    }
    samples::validate_points(points)?;
    let sky = Sky::fit_samples(frame, coverage, points, cancel)?;
    let masks = separation::separate(frame, &sky, coverage, sensitivity, cancel)?;
    check(cancel)?;
    Ok((sky, masks))
}

struct Gains {
    uniform: bool,
    stars: f32,
    nebula: f32,
    background: f32,
    pollution: f32,
    curvature: f32,
    normalizer: f32,
}

impl Gains {
    fn new(settings: Settings) -> Result<Self, EditError> {
        let evs = [
            settings.stars_ev,
            settings.nebula_ev,
            settings.background_ev,
        ];
        let amounts = [settings.pollution, settings.stretch, settings.sensitivity];
        if !evs.iter().all(|v| (-4.0..=4.0).contains(v))
            || !settings.deep.is_valid()
            || !amounts.iter().all(|v| (0.0..=1.0).contains(v))
        {
            return Err(EditError::InvalidSettings);
        }
        let [stars, nebula, background] = evs.map(f32::exp2);
        let curvature = if settings.stretch > f32::EPSILON {
            (settings.stretch * 10. * std::f32::consts::LN_2).exp_m1()
        } else {
            0.
        };
        Ok(Self {
            uniform: stars == background && nebula == background,
            stars: (stars - background) / 255.,
            nebula: (nebula - background) / 255.,
            background,
            pollution: settings.pollution,
            curvature,
            normalizer: if curvature > 0. {
                curvature.asinh().recip()
            } else {
                1.
            },
        })
    }
}
