//! Noise and local contrast after stretching. In the square-root domain
//! equal differences have a similar visible weight in shadows and lights.
//! Work in overlapped tiles so a 60 MP file needs no more full-size planes.
use super::{DeepStretch, EditError, LinearFrame, Rgb, limit_color};
use crate::astro::restore::{self, rgb_to_ycc, smoothstep, ycc_to_rgb};
use std::sync::atomic::AtomicBool;

pub(super) fn enhance(
    frame: &mut LinearFrame,
    settings: DeepStretch,
    protection: &[u8],
    sky: f32,
    cancel: &AtomicBool,
) -> Result<(), EditError> {
    let standard = settings.structure > 0.
        || settings.smoothing > 0.
        || settings.chroma > 0.
        || settings.fine_detail > 0.;
    if !standard && settings.sky_denoise == 0. {
        return Ok(());
    }
    let cleanup = SkyDenoise::new(settings, sky);
    let long = frame.width.max(frame.height) as usize;
    let levels: usize = if long >= 3200 {
        5
    } else if long >= 1600 {
        4
    } else {
        3
    };
    let pad = (1 << levels) - 1;
    restore::process_tiled(frame, pad, cancel, |src, rect, out, stop| {
        // The rolling output band can contain pixels from an earlier tile.
        out.fill([0.; 3]);
        let w = rect.width + 2 * pad;
        let h = rect.height + 2 * pad;
        let mut a = Vec::with_capacity(w * h);
        let mut b = vec![[0.; 3]; w * h];
        let stride = src.width as usize;
        for y in 0..h {
            let row = (rect.y0 + y)
                .saturating_sub(pad)
                .min(src.height as usize - 1)
                * stride;
            for x in 0..w {
                let col = (rect.x0 + x).saturating_sub(pad).min(stride - 1);
                let [l, r, blue] = rgb_to_ycc(src.rgb[row + col]);
                let y = l.max(0.).sqrt();
                let scale = 1. / y.max(0.01);
                a.push([y, r * scale, blue * scale]);
            }
        }
        let mut margin = 0;
        for level in 0..levels {
            restore::check(stop)?;
            let step = 1 << level;
            margin += step;
            for y in margin..h - margin {
                for x in margin..w - margin {
                    let i = y * w + x;
                    b[i] = smooth(&a, i, w * step, step);
                }
            }
            for (y, row) in out.chunks_exact_mut(rect.width).enumerate() {
                let start = (y + pad) * w + pad;
                for (x, p) in row.iter_mut().enumerate() {
                    let i = start + x;
                    let delta = band(a[i], b[i], level, levels, settings);
                    for c in 0..3 {
                        p[c] += delta[c];
                    }
                    if settings.fine_detail > 0. {
                        let k = level + 5 - levels;
                        p[0] += settings.fine_detail * cleanup.detail(a[i][0], b[i][0], k);
                    }
                }
            }
            std::mem::swap(&mut a, &mut b);
        }
        for (y, row) in out.chunks_exact_mut(rect.width).enumerate() {
            let start = (y + pad) * w + pad;
            for (x, p) in row.iter_mut().enumerate() {
                let index = (y + rect.y0) * stride + rect.x0 + x;
                let orig = src.rgb[index];
                let [lum, r, blue] = rgb_to_ycc(orig);
                let l = lum.max(0.).sqrt();
                let coarse = a[start + x];
                let base = coarse[0];
                let weight = smoothstep((base - 0.045) * 7.);
                // Roll off enhancement at both ends so a contrast change
                // cannot clip a core or carve out a black halo.
                let delta = p[0] * (0.65 + 0.35 * weight);
                let headroom = if delta > 0. { 1. - l } else { l };
                let mut value = l + delta * headroom / headroom.hypot(delta).max(1e-8);
                let scale = l.max(0.01);
                let mut cr = r / scale + p[1];
                let mut cb = blue / scale + p[2];
                if settings.sky_denoise > 0. {
                    let protected = protection.get(index).copied().unwrap_or(0);
                    let amount = cleanup.amount(protected, l, base, b[start + x][0]);
                    if amount > 0. {
                        // The coarse layer is local and edge-aware. Retain its
                        // sky level and color instead of imposing a flat black.
                        // Keep more of the penultimate band when retaining fine
                        // detail. Faint outer arms can be close to the sky level.
                        let target = base + settings.fine_detail * (b[start + x][0] - base);
                        value += amount * (target - value);
                        cr += amount * (coarse[1] - cr);
                        cb += amount * (coarse[2] - cb);
                    } else if !standard {
                        *p = orig;
                        continue;
                    }
                }
                let color = ycc_to_rgb([0., cr, cb]).map(|v| v / value.max(0.01));
                *p = limit_color(value * value, color, 1. / (value * value).max(1e-8) - 1.);
            }
        }
        Ok(())
    })
    .map_err(|_| EditError::Cancelled)
}

// Estimate the scale of sky fluctuations from the derivative of the actual
// stretch at the sky pedestal, including background EV. Use the existing
// coarsest wavelet layer to protect diffuse light even in dark gaps between
// individual bright pixels. No additional image buffers or filter passes.
struct SkyDenoise {
    strength: f32,
    pivot: f32,
    inv_sigma: f32,
}

impl SkyDenoise {
    fn new(settings: DeepStretch, sky: f32) -> Self {
        let pivot = sky.sqrt();
        let sigma = pivot * (1. - sky) * settings.contrast / (2. * settings.black);
        Self {
            strength: 0.9 * settings.sky_denoise / 255.,
            pivot,
            inv_sigma: sigma.max(1e-6).recip(),
        }
    }

    #[inline]
    fn detail(&self, sample: f32, local: f32, band: usize) -> f32 {
        // Never enhance single-pixel noise. Use a soft threshold relative to
        // the stretched sky in each band and taper both sides of star edges.
        let boost = [0., 0.8, 2.4, 1.65, 0.45][band];
        let threshold = [1., 1.1, 0.67, 0.36, 0.22][band];
        let delta = sample - local;
        let signal = (local.min(sample) - self.pivot) * self.inv_sigma;
        let support = smoothstep((signal - 1.) / 6.);
        let contrast = delta.abs() * self.inv_sigma / threshold;
        let confidence = contrast * contrast / (1. + contrast * contrast);
        let edge = smoothstep((0.115 - delta.abs()) / 0.09);
        let highlights = smoothstep((0.93 - sample.max(local)) / 0.21);
        boost * delta * support * confidence * edge * highlights
    }

    #[inline]
    fn amount(&self, protected: u8, pixel: f32, base: f32, near: f32) -> f32 {
        let diffuse = (base - self.pivot).abs() * self.inv_sigma;
        let structure = (near - base).abs() * self.inv_sigma;
        // A dark isolated outlier is often grain driven to black by the
        // stretch. Protect dark lanes through spatial support, not peaks.
        let peak = (pixel - base) * self.inv_sigma;
        let sky = smoothstep((2. - diffuse) / 1.4);
        let smooth = smoothstep((1.35 - structure) / 1.1);
        let faint = smoothstep((6. - peak) / 2.5);
        self.strength * f32::from(255 - protected) * sky * smooth * faint
    }
}

#[inline]
fn smooth(src: &[Rgb], i: usize, dy: usize, dx: usize) -> Rgb {
    let c = src[i];
    let mut total = [0.; 3];
    let mut sum = 4.;
    for (j, weight) in [
        (i - dy - dx, 1.),
        (i - dy, 2.),
        (i - dy + dx, 1.),
        (i - dx, 2.),
        (i + dx, 2.),
        (i + dy - dx, 1.),
        (i + dy, 2.),
        (i + dy + dx, 1.),
    ] {
        let p = src[j];
        // Downweight stars and high-contrast boundaries in both directions.
        let diff = (p[0] - c[0]) * 5.;
        let w = weight / (1. + diff.powi(4));
        for k in 0..3 {
            total[k] += w * (p[k] - c[k]);
        }
        sum += w;
    }
    std::array::from_fn(|k| c[k] + total[k] / sum)
}

#[inline]
fn band(a: Rgb, b: Rgb, level: usize, levels: usize, s: DeepStretch) -> Rgb {
    let delta = a[0] - b[0];
    let signal = smoothstep((b[0] - 0.1) * 5.);
    let edge = smoothstep(delta.abs() * 10.);
    let k = level + 5 - levels;
    // At proxy resolution the smallest structure band is also the first
    // pixel band. Suppress grain there while keeping coarser contrast.
    let detail = [0., 0., 0.68, 1.55, 1.90][k] * s.structure * signal * (1. - edge);
    let denoise = [1.0_f32, 0.89, 0.32, 0., 0.][k].max(if level == 0 { 0.72 } else { 0. })
        * s.smoothing
        * (1. - edge);
    let color = [1., 1., 0.96, 0.67, 0.13][k] * s.chroma;
    [
        delta * (detail - denoise),
        (b[1] - a[1]) * color,
        (b[2] - a[2]) * color,
    ]
}
