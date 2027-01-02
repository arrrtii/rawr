//! A linked stretch for faint, already-integrated lights. Measure the sky
//! once per fit, independently of the nonlinear presentation parameters.
mod background;
mod detail;
mod walking;

use super::{EditError, Gains, Prepared, check, gradient::Rgb};
use crate::LinearFrame;
pub(super) use background::Background;
use rawr_color::{REC2020_TO_SRGB, REC2020_TO_XYZ_D65, srgb_to_linear};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::atomic::AtomicBool;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DeepStretch {
    pub enabled: bool,
    /// Fraction of spatial sky variation to subtract. The color pedestal
    /// itself is always neutralized while deep stretching is enabled.
    pub flatten: f32,
    /// Distance below the sky level, in robust standard deviations.
    pub black: f32,
    /// Target neutral sky brightness in display sRGB, before final sky EV.
    pub background: f32,
    pub contrast: f32,
    pub saturation: f32,
    /// Suppress chroma close to the estimated background noise floor.
    pub chroma: f32,
    /// Smooth fine luminance grain while retaining high contrast points.
    pub smoothing: f32,
    /// Reduce coherent streaks in faint sky before the nonlinear stretch.
    pub walking_noise: f32,
    /// Clockwise degrees from horizontal in image coordinates. None detects
    /// the dominant streak direction independently on each fitted frame.
    pub walking_angle: Option<f32>,
    /// Suppress grain in faint sky, preserving diffuse and painted detail.
    pub sky_denoise: f32,
    /// Boost resolved intermediate-scale structure.
    pub structure: f32,
    /// Local contrast of resolved luminance detail above the sky noise floor.
    pub fine_detail: f32,
    /// Warm/cool the signal above the sky, independently of the sky pedestal.
    pub warmth: f32,
    /// Balance green against magenta in the signal above the sky.
    pub tint: f32,
}

impl Default for DeepStretch {
    fn default() -> Self {
        Self {
            enabled: false,
            flatten: 1.,
            black: 5.7,
            background: 0.095,
            contrast: 1.75,
            saturation: 1.8,
            chroma: 0.96,
            smoothing: 0.85,
            walking_noise: 0.,
            walking_angle: None,
            sky_denoise: 0.,
            structure: 0.65,
            fine_detail: 0.,
            warmth: 0.,
            tint: 0.,
        }
    }
}

impl DeepStretch {
    pub fn is_valid(&self) -> bool {
        (0.0..=1.0).contains(&self.flatten)
            && (1.0..=8.0).contains(&self.black)
            && (0.03..=0.4).contains(&self.background)
            && (0.5..=2.0).contains(&self.contrast)
            && (0.0..=3.0).contains(&self.saturation)
            && (0.0..=1.0).contains(&self.chroma)
            && (0.0..=1.0).contains(&self.smoothing)
            && (0.0..=1.0).contains(&self.walking_noise)
            && (0.0..=1.0).contains(&self.sky_denoise)
            && self
                .walking_angle
                .is_none_or(|v| (-90.0..=90.0).contains(&v))
            && (0.0..=1.0).contains(&self.structure)
            && (0.0..=1.0).contains(&self.fine_detail)
            && (-1.0..=1.0).contains(&self.warmth)
            && (-1.0..=1.0).contains(&self.tint)
    }
}

// Use signed luminance until the shadow cutoff, including sub-sky noise.
#[inline]
fn light(rgb: Rgb) -> f32 {
    let weights = REC2020_TO_XYZ_D65.0[1];
    rgb[0] * weights[0] + rgb[1] * weights[1] + rgb[2] * weights[2]
}

struct Curve {
    params: DeepStretch,
    floor: f32,
    knee: f32,
}

impl Curve {
    fn new(params: DeepStretch, sigma: f32) -> Self {
        let target = srgb_to_linear(params.background);
        Self {
            params,
            floor: params.black * sigma,
            knee: (1. - target) / target,
        }
    }

    #[inline]
    fn map(&self, residual: Rgb, gain: f32, background: f32) -> Rgb {
        let y = light(residual);
        let x = background + y / self.floor * if y > 0. { gain } else { background };
        if x <= 0. {
            return [0.; 3];
        }
        // Pivot at the fitted sky. The rational shoulder approaches white
        // continuously even for HDR star cores well above the input white.
        // Saturated HDR outliers can exceed f32 after division by a tiny
        // noise floor. Bound them before computing chroma confidence.
        let x = x.min(1e12);
        let z = x.powf(self.params.contrast);
        let value = z / (self.knee + z);
        let signal = (x - background).max(0.);
        let confidence = signal / (signal + background);
        let strength = 1. - self.params.chroma * (1. - confidence * confidence);
        let scale = self.params.saturation * strength * gain / (self.floor * (signal + background));
        let color = residual.map(|v| ((v - y) * scale).clamp(-1e10, 1e10));
        // Keep the chroma direction even when a stretched star leaves the
        // output gamut. Do not hard clip individual color channels.
        limit_color(value, color, self.knee / z)
    }
}

fn limit_color(value: f32, color: Rgb, room: f32) -> Rgb {
    let [r, g, b] = REC2020_TO_SRGB.mul_vec(color);
    let high = r.max(g).max(b);
    let low = r.min(g).min(b);
    let mut saturation = 1.0f32;
    if high > room {
        saturation = room / high;
    }
    if low < -1. {
        saturation = saturation.min(-1. / low);
    }
    color.map(|v| value * (1. + v * saturation))
}

impl Prepared {
    /// Read the cached automatic direction after a walking noise render.
    /// Does not start an analysis on the caller's thread.
    pub fn detected_walking_angle(&self) -> Option<f32> {
        self.deep.walking.detected_angle()
    }

    pub(super) fn render_deep(
        &self,
        params: DeepStretch,
        gains: Gains,
        cancel: &AtomicBool,
    ) -> Result<LinearFrame, EditError> {
        let profile = self.deep.profile(self, cancel)?;
        let walking = self
            .deep
            .walking
            .correction(self, profile, params, cancel)?;
        let curve = Curve::new(params, profile.sigma);
        let w = self.frame.width as usize;
        let mut result = LinearFrame::zeros(self.frame.width, self.frame.height);
        result
            .rgb
            .par_chunks_mut(w)
            .enumerate()
            .try_for_each(|(y, row)| {
                check(cancel)?;
                let base = self.sky.row(y);
                let correction = walking.as_ref().map(|field| field.row(y));
                for (x, p) in row.iter_mut().enumerate() {
                    let i = y * w + x;
                    let sky = profile.field(self.sky.at(base, x), x, y);
                    let rgb = self.frame.rgb[i];
                    let mut residual = std::array::from_fn(|c| {
                        let center = profile.center[c];
                        rgb[c] - (center + params.flatten * (sky[c] - center))
                    });
                    if let Some(row) = &correction {
                        let adjustment =
                            row.adjustment(x, rgb, sky, profile.sigma) * params.walking_noise;
                        residual = residual.map(|v| v - adjustment);
                    }
                    residual[0] *= 1. + 0.16 * params.warmth;
                    residual[1] *= 1. - 0.20 * params.tint;
                    residual[2] *= 1. - 0.24 * params.warmth;
                    let gain = gains.background
                        + gains.stars * f32::from(self.masks[0][i])
                        + gains.nebula * f32::from(self.masks[1][i]);
                    *p = curve.map(residual, gain, gains.background);
                }
                Ok::<_, EditError>(())
            })?;
        let sky = curve.map([0.; 3], gains.background, gains.background)[0];
        detail::enhance(&mut result, params, self.sky_protection(), sky, cancel)?;
        check(cancel)?;
        Ok(result)
    }
}
