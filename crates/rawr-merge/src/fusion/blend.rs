//! Noise-aware reconstruction at the reference photosites. Neighbors are evaluated
//! in linear light. Outliers, moving pixels and saturated samples carry no vote.
use super::{Image, Options, registration::Transform};
use crate::{LinearFrame, rec2020_luminance};

#[derive(Clone, Copy)]
pub(super) struct Calibration {
    pub gain: f32,
    pub confidence: f32,
    tolerance: f32,
}

fn median(values: &mut [f32]) -> f32 {
    let n = values.len() / 2;
    *values.select_nth_unstable_by(n, f32::total_cmp).1
}

impl Calibration {
    /// Estimate relative exposure in overlapping midtones, then estimate the
    /// residual noise in sqrt radiance (approximately variance stabilized).
    pub fn fit(reference: &Image, donor: &Image, t: Transform, options: Options) -> Option<Self> {
        let w = reference.linear.width as usize;
        let h = reference.linear.height as usize;
        let center = [(w - 1) as f32 * 0.5, (h - 1) as f32 * 0.5];
        let mut pairs = Vec::new();
        let stride = (w.max(h) / 128).max(1);
        for y in (1..h - 1).step_by(stride) {
            for x in (1..w - 1).step_by(stride) {
                let [u, v] = t.map(x as f32, y as f32, center);
                if u < 1. || v < 1. || u >= (w - 2) as f32 || v >= (h - 2) as f32 {
                    continue;
                }
                let i = y * w + x;
                let j = v.round() as usize * w + u.round() as usize;
                if reference.saturated[i] != 0 || donor.saturated[j] != 0 {
                    continue;
                }
                let a = rec2020_luminance(reference.linear.rgb[i]);
                let b = rec2020_luminance(donor.linear.sample_bilinear(u, v));
                if a.is_finite() && b.is_finite() && a > 0.001 && b > 0.001 {
                    pairs.push([a, b]);
                }
            }
        }
        if pairs.len() < 60 {
            return None;
        }
        let mut samples: Vec<_> = pairs.iter().map(|[a, b]| a / b).collect();
        let gain = median(&mut samples);
        if !(0.0625..=16.).contains(&gain) {
            return None;
        }
        for (res, [a, b]) in samples.iter_mut().zip(pairs) {
            *res = (a.sqrt() - (gain * b).sqrt()).abs();
        }
        // Avoid accepting a mismatched scene just because its measured noise is high.
        let noise = median(&mut samples);
        let confidence =
            samples.iter().filter(|&&d| d < 0.085).count() as f32 / samples.len() as f32;
        if confidence < 0.67 || noise > 0.065 {
            return None;
        }
        let tolerance =
            (noise * 4.5 + 0.009).clamp(0.018, 0.12) * (1.75 - options.motion_protection);
        Some(Self {
            gain,
            confidence,
            tolerance,
        })
    }

    /// The reference remains authoritative when there isn't a matching donor.
    /// A differently exposed donor can still measure a clipped highlight if
    /// the channels agree up to the reference's saturation point.
    pub fn add(
        self,
        reference: [f32; 3],
        donor: [f32; 3],
        recover: bool,
        sum: &mut [f32; 4],
    ) -> bool {
        let rgb = donor.map(|v| v * self.gain);
        let y = rec2020_luminance(reference);
        let dy = rec2020_luminance(rgb);
        if recover && (self.gain <= 1.03 || dy < y * 0.9) {
            return false;
        }
        let tolerance = self.tolerance * (y.sqrt() * 2. + 0.10);
        let mut error = 0.0f32;
        for c in 0..3 {
            let d = if recover {
                // In a clipped region the reference supplies a lower bound,
                // not an expectation that both images have the same intensity.
                (reference[c] - rgb[c]).max(0.)
            } else {
                (rgb[c] - reference[c]).abs()
            };
            error = error.max(d * 0.55);
        }
        if !recover {
            error = error.max((y - dy).abs());
        }
        let residual = error / tolerance;
        if residual >= 1. {
            return false;
        }
        let reliability = if residual <= 0.50 {
            1.
        } else {
            2. * (1. - residual)
        };
        let weight = reliability * self.gain.sqrt().recip().clamp(0.25, 2.);
        for k in 0..3 {
            sum[k] += rgb[k] * weight;
        }
        sum[3] += weight;
        true
    }
}

#[inline]
fn cubic(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        t2 - 0.5 * (t + t3),
        1. - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2. * t2 - 1.5 * t3,
        0.5 * (t3 - t2),
    ]
}

/// Resample the actual fractional offset of each photosite using a separable
/// cubic kernel. Limit ringing to the local 2x2 envelope before accumulation.
#[inline]
pub(super) fn reconstruct(img: &LinearFrame, u: f32, v: f32) -> [f32; 3] {
    let ix = u as usize;
    let iy = v as usize;
    let w = img.width as usize;
    let i = iy * w + ix;
    if u.fract() == 0. && v.fract() == 0. {
        return img.rgb[i];
    }
    if ix == 0 || iy == 0 || ix + 2 >= w || iy + 2 >= img.height as usize {
        return img.sample_bilinear(u, v);
    }
    let weights = cubic(u.fract());
    let mut out = [0.; 3];
    for (row, weight) in cubic(v.fract()).into_iter().enumerate() {
        let start = i - w - 1 + row * w;
        let [a, b, c, d] = img.rgb[start..start + 4].as_chunks::<4>().0[0];
        for k in 0..3 {
            out[k] += weight
                * (weights[0] * a[k] + weights[1] * b[k] + weights[2] * c[k] + weights[3] * d[k]);
        }
    }
    let [a, b, c, d] = [i, i + 1, i + w, i + w + 1].map(|idx| img.rgb[idx]);
    std::array::from_fn(|k| {
        out[k].clamp(
            a[k].min(b[k]).min(c[k]).min(d[k]),
            a[k].max(b[k]).max(c[k]).max(d[k]),
        )
    })
}
