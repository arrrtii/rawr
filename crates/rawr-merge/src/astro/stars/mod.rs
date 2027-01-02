//! Source finding and similarity registration for linear astronomical frames.
//!
//! Reports contain no input pixels. Coordinates denote pixel centers, with
//! (0, 0) at top left. All lengths are in the report's own pixel grid.
mod detect;
mod registration;
mod streaks;
#[cfg(test)]
mod tests;

use crate::LinearFrame;
use std::sync::atomic::{AtomicBool, Ordering};

pub use registration::register;

/// Keep the cost of retaining, displaying and matching catalogs bounded.
pub const MAX_STARS: usize = 1024;

#[derive(Clone, Copy, Debug)]
pub struct Star {
    pub x: f32,
    pub y: f32,
    /// Integrated signal above the fitted local sky level.
    pub flux: f32,
    /// Equivalent circular full width at half maximum in pixels.
    pub fwhm: f32,
    /// Major to minor axis ratio.
    pub elongation: f32,
}

/// A candidate narrow linear feature. A single frame cannot reliably
/// distinguish an aircraft, a satellite and a meteor.
#[derive(Clone, Copy, Debug)]
pub struct Streak {
    pub start: [f32; 2],
    pub end: [f32; 2],
}

#[derive(Clone, Debug)]
pub struct Report {
    pub width: u32,
    pub height: u32,
    /// Brightest compact sources, ordered by integrated signal.
    pub stars: Vec<Star>,
    /// Median FWHM of the bright sources, or zero with none detected.
    pub fwhm: f32,
    pub elongation: f32,
    /// Median sky estimate and high-frequency noise in linear luminance.
    pub background: f32,
    pub noise: f32,
    /// Relative ranking for exposures from the same setup, in 0..=1.
    pub quality: f32,
    pub streaks: Vec<Streak>,
}

#[derive(Clone, Copy, Debug)]
pub struct Alignment {
    pub a: f32,
    pub b: f32,
    pub dx: f32,
    pub dy: f32,
    /// Unique source matches after outlier rejection.
    pub matches: usize,
    /// Root mean square residual in donor pixels.
    pub rms: f32,
}

impl Alignment {
    /// Reference pixel to donor sampling location.
    #[inline]
    pub fn map(&self, x: f32, y: f32) -> [f32; 2] {
        [
            self.a * x - self.b * y + self.dx,
            self.b * x + self.a * y + self.dy,
        ]
    }
}

fn check(cancel: &AtomicBool) -> Result<(), String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("Astro inspection cancelled".into());
    }
    Ok(())
}

fn median(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.;
    }
    let index = values.len() / 2;
    *values.select_nth_unstable_by(index, f32::total_cmp).1
}

/// Inspect an exposure without allocating full-frame auxiliary planes.
/// A featureless field is a valid, zero-quality report, not a match.
pub fn inspect(frame: &LinearFrame, cancel: &AtomicBool) -> Result<Report, String> {
    check(cancel)?;
    let (w, h) = (frame.width, frame.height);
    if w.min(h) == 0
        || w.max(h) > 65535
        || u64::from(w) * u64::from(h) != frame.rgb.len() as u64
        || frame.rgb.len() > 160_000_000
    {
        return Err("Invalid frame dimensions for Astro inspection".into());
    }
    let measured = detect::catalog(frame, cancel)?;
    let stars = measured.stars;
    let streaks = streaks::find(measured.ridges, w.max(h) as usize, cancel)?;
    let mut values: Vec<_> = stars.iter().take(128).map(|s| s.fwhm).collect();
    let fwhm = median(&mut values);
    values.clear();
    values.extend(stars.iter().take(128).map(|s| s.elongation));
    let elongation = median(&mut values).max(1.);
    // Use signal relative to the background to penalize diffuse haze without
    // assuming a particular ADU scale or an identical exposure duration.
    values.clear();
    values.extend(stars.iter().take(128).map(|s| s.flux / s.fwhm.powi(2)));
    let signal = median(&mut values);
    let contrast = signal / (signal + measured.background * 0.5 + 6. * measured.noise + 1e-12);
    let count = stars.len() as f32;
    let quality = (count / (count + 9.)).sqrt()
        * (1. / (1. + (fwhm / 4.).powi(2))).sqrt()
        * elongation.recip()
        * (0.25 + 0.75 * contrast.sqrt())
        / (1. + streaks.len() as f32 * 0.15);
    check(cancel)?;
    Ok(Report {
        width: w,
        height: h,
        stars,
        fwhm,
        elongation,
        background: measured.background,
        noise: measured.noise,
        quality: quality.clamp(0., 1.),
        streaks,
    })
}
