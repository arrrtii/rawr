//! Linked RGB display auto-stretch for faint linear astronomical frames.
//!
//! Computes a robust black point and Midtones Transfer Function (MTF) from a
//! bounded luminance sample of a [`LinearFrame`] without mutating image data,
//! then applies a luminance- and hue-preserving stretch prior to linear-to-sRGB
//! conversion.

use rawr_color::REC2020_TO_XYZ_D65;
use rawr_merge::LinearFrame;

/// Maximum number of pixels sampled to estimate frame statistics.
const MAX_SAMPLES: usize = 16_384;

/// Gaussian-consistent scale factor converting MAD to standard deviation.
const MAD_TO_SIGMA: f32 = 1.4826;

/// Shadow clipping offset below the background median, in sigma units.
const SHADOW_SIGMA: f32 = 2.8;

/// Target stretched sky background in linear light (~0.235 after `linear_to_srgb`).
const TARGET_BG_LINEAR: f32 = 0.045;

/// Minimum luminance range required before treating a frame as non-flat.
const FLAT_EPSILON: f32 = 1e-7;

/// Lower bound for the MTF midtones parameter to avoid numerical degeneracy.
const MIN_MIDTONES: f32 = 1e-6;

/// Linked RGB display stretch parameters for linear Rec.2020 imagery.
///
/// [`Default::default`] produces an exact identity transform.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Stretch {
    active: bool,
    shadows: f32,
    span: f32,
    midtones: f32,
}

impl Default for Stretch {
    fn default() -> Self {
        Self {
            active: false,
            shadows: 0.0,
            span: 1.0,
            midtones: 0.5,
        }
    }
}

impl Stretch {
    /// Estimates a linked RGB auto-stretch from a bounded representative sample
    /// of `frame` without altering the underlying pixel buffer.
    pub fn auto(frame: &LinearFrame) -> Self {
        let mut samples = sample_luminance(frame);
        if samples.is_empty() {
            return Self::default();
        }

        let mut min_lum = f32::INFINITY;
        let mut max_lum = f32::NEG_INFINITY;
        for &v in &samples {
            min_lum = min_lum.min(v);
            max_lum = max_lum.max(v);
        }

        if !min_lum.is_finite() || !max_lum.is_finite() || (max_lum - min_lum) <= FLAT_EPSILON {
            return Self::default();
        }

        let median = quantile(&mut samples, 0.5);
        let p99 = quantile(&mut samples, 0.99);
        let p999 = quantile(&mut samples, 0.999);

        for v in &mut samples {
            *v = (*v - median).abs();
        }
        let mad = quantile(&mut samples, 0.5);
        let sigma = MAD_TO_SIGMA * mad;

        let high = if p999 > 0.0 {
            p999.max(1.0).max(median + 4.0 * sigma)
        } else {
            max_lum.max(median + 4.0 * sigma)
        };

        let (shadows, x_ref) = if sigma > FLAT_EPSILON {
            let s = (median - SHADOW_SIGMA * sigma).max(min_lum);
            let span = high - s;
            if span <= FLAT_EPSILON {
                return Self::default();
            }
            (s, ((median - s) / span).clamp(0.0, 1.0))
        } else {
            // Non-flat frame whose majority background is quantized or constant (MAD == 0).
            let spread = (p99 - median).max(p999 - median).max(median - min_lum);
            if spread <= FLAT_EPSILON {
                return Self::default();
            }
            let s = min_lum;
            let span = high - s;
            if span <= FLAT_EPSILON {
                return Self::default();
            }
            let ref_delta = if median > s { median - s } else { 0.1 * spread };
            (s, (ref_delta / span).clamp(0.0, 1.0))
        };

        let span = high - shadows;
        if span <= FLAT_EPSILON || !span.is_finite() {
            return Self::default();
        }

        let midtones = if x_ref > 0.0 && x_ref < TARGET_BG_LINEAR {
            mtf(TARGET_BG_LINEAR, x_ref).clamp(MIN_MIDTONES, 0.5)
        } else {
            0.5
        };

        if shadows.abs() <= FLAT_EPSILON
            && (span - 1.0).abs() <= FLAT_EPSILON
            && (midtones - 0.5).abs() <= FLAT_EPSILON
        {
            return Self::default();
        }

        Self {
            active: true,
            shadows,
            span,
            midtones,
        }
    }

    /// Applies the stretch to a linear Rec.2020 `[R, G, B]` pixel before
    /// linear-to-sRGB conversion, preserving luminance and hue.
    #[inline]
    pub fn apply(self, rgb: [f32; 3]) -> [f32; 3] {
        if !self.active {
            return rgb;
        }

        let hi = self.shadows + self.span;
        let dr = (sanitize_channel(rgb[0], hi) - self.shadows).max(0.0);
        let dg = (sanitize_channel(rgb[1], hi) - self.shadows).max(0.0);
        let db = (sanitize_channel(rgb[2], hi) - self.shadows).max(0.0);

        let dy = signed_luminance([dr, dg, db]);
        if dy <= 0.0 || !dy.is_finite() {
            return [0.0, 0.0, 0.0];
        }

        let x = (dy / self.span).clamp(0.0, 1.0);
        let y_out = mtf(self.midtones, x);
        if y_out <= 0.0 {
            return [0.0, 0.0, 0.0];
        }
        if y_out >= 1.0 {
            return [1.0, 1.0, 1.0];
        }

        let scale = y_out / dy;
        let out = [dr * scale, dg * scale, db * scale];
        let max_c = out[0].max(out[1]).max(out[2]);
        if max_c <= 1.0 {
            return out;
        }

        // Compress out-of-gamut highlight channels toward [y_out; 3], which keeps
        // both Rec.2020 luminance and RGB hue exact while staying in [0, 1].
        let t = ((1.0 - y_out) / (max_c - y_out)).clamp(0.0, 1.0);
        [
            (y_out + t * (out[0] - y_out)).clamp(0.0, 1.0),
            (y_out + t * (out[1] - y_out)).clamp(0.0, 1.0),
            (y_out + t * (out[2] - y_out)).clamp(0.0, 1.0),
        ]
    }
}

/// Signed Rec.2020 relative luminance (preserves negative pedestals/noise).
#[inline]
fn signed_luminance(rgb: [f32; 3]) -> f32 {
    let y = REC2020_TO_XYZ_D65.0[1];
    y[0] * rgb[0] + y[1] * rgb[1] + y[2] * rgb[2]
}

#[inline]
fn sanitize_channel(v: f32, pos_inf_fallback: f32) -> f32 {
    if v.is_finite() {
        v
    } else if v.is_infinite() && v.is_sign_positive() {
        pos_inf_fallback
    } else {
        0.0
    }
}

/// Midtones Transfer Function `MTF(m, x)` for `m in (0, 1)` and `x in [0, 1]`.
#[inline]
fn mtf(m: f32, x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let num = (1.0 - m) * x;
    let denom = m * (1.0 - x) + (1.0 - m) * x;
    if denom <= 0.0 || !denom.is_finite() {
        return x;
    }
    (num / denom).clamp(0.0, 1.0)
}

fn sample_luminance(frame: &LinearFrame) -> Vec<f32> {
    if frame.rgb.is_empty() {
        return Vec::new();
    }

    let w = frame.width as usize;
    let h = frame.height as usize;

    if w > 0 && h > 0 && w.checked_mul(h) == Some(frame.rgb.len()) {
        let total = w * h;
        if total <= MAX_SAMPLES {
            let mut out = Vec::with_capacity(total);
            for &rgb in &frame.rgb {
                if rgb[0].is_finite() && rgb[1].is_finite() && rgb[2].is_finite() {
                    out.push(signed_luminance(rgb));
                }
            }
            return out;
        }

        let step = ((total as f64 / MAX_SAMPLES as f64).sqrt().ceil() as usize).max(1);
        let x0 = (step / 2).min(w - 1);
        let y0 = (step / 2).min(h - 1);
        let mut out = Vec::with_capacity(MAX_SAMPLES);
        let mut y = y0;
        while y < h {
            let row = y * w;
            let mut x = x0;
            while x < w {
                let rgb = frame.rgb[row + x];
                if rgb[0].is_finite() && rgb[1].is_finite() && rgb[2].is_finite() {
                    out.push(signed_luminance(rgb));
                }
                x += step;
            }
            y += step;
        }
        return out;
    }

    let step = (frame.rgb.len() / MAX_SAMPLES).max(1);
    let mut out = Vec::with_capacity(frame.rgb.len().min(MAX_SAMPLES));
    for &rgb in frame.rgb.iter().step_by(step) {
        if rgb[0].is_finite() && rgb[1].is_finite() && rgb[2].is_finite() {
            out.push(signed_luminance(rgb));
        }
    }
    out
}

fn quantile(values: &mut [f32], q: f32) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let idx = ((values.len() - 1) as f32 * q.clamp(0.0, 1.0)).round() as usize;
    let (_, nth, _) = values.select_nth_unstable_by(idx, f32::total_cmp);
    *nth
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_faint_frame(width: u32, height: u32, base: f32, noise: f32) -> LinearFrame {
        let mut frame = LinearFrame::zeros(width, height);
        for (i, px) in frame.rgb.iter_mut().enumerate() {
            // Deterministic zero-mean pseudo-noise in [-noise, +noise].
            let h = ((i as u32)
                .wrapping_mul(747_796_405)
                .wrapping_add(2_891_336_453))
                >> 16;
            let n = ((h as f32 / 65_535.0) * 2.0 - 1.0) * noise;
            let v = base + n;
            *px = [v, v, v];
        }
        frame
    }

    #[test]
    fn default_is_exact_identity() {
        let stretch = Stretch::default();
        let samples = [
            [0.0, 0.0, 0.0],
            [-0.05, 0.0, 0.02],
            [0.12, 0.34, 0.56],
            [2.5, 10.0, 0.25],
        ];
        for rgb in samples {
            assert_eq!(stretch.apply(rgb), rgb);
        }
    }

    #[test]
    fn auto_stretches_faint_astro_frame_to_target_background() {
        let mut frame = synthetic_faint_frame(64, 64, 0.001, 0.0002);
        // Inject a faint nebula patch and a few bright stars.
        for px in &mut frame.rgb[200..400] {
            *px = [0.004, 0.0025, 0.002];
        }
        for px in &mut frame.rgb[500..520] {
            *px = [0.15, 0.12, 0.08];
        }

        let stretch = Stretch::auto(&frame);
        let sky = stretch.apply([0.001, 0.001, 0.001]);
        let nebula = stretch.apply([0.004, 0.0025, 0.002]);
        let star = stretch.apply([0.15, 0.12, 0.08]);

        let sky_y = signed_luminance(sky);
        let nebula_y = signed_luminance(nebula);
        let star_y = signed_luminance(star);

        assert!(
            (sky_y - TARGET_BG_LINEAR).abs() < 0.015,
            "expected stretched sky near {TARGET_BG_LINEAR}, got {sky_y}"
        );
        assert!(
            nebula_y > sky_y * 2.0,
            "nebula should lift clearly above sky"
        );
        assert!(star_y > nebula_y, "star should remain brighter than nebula");
        for rgb in [sky, nebula, star] {
            assert!(rgb.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)));
        }
    }

    #[test]
    fn preserves_star_color_and_hue_luminance() {
        let mut frame = synthetic_faint_frame(64, 64, 0.001, 0.0002);
        for px in &mut frame.rgb[0..40] {
            *px = [0.25, 0.15, 0.05];
        }
        let stretch = Stretch::auto(&frame);

        let blue_star = [0.006, 0.016, 0.066];
        let warm_star = [0.12, 0.07, 0.02];

        let blue_out = stretch.apply(blue_star);
        let warm_out = stretch.apply(warm_star);

        assert!(blue_out[2] > blue_out[1] && blue_out[1] > blue_out[0]);
        assert!(warm_out[0] > warm_out[1] && warm_out[1] > warm_out[2]);

        // Verify exact RGB hue ratio preservation relative to shadows, even under gamut compression.
        let s = stretch.shadows;
        let orig_ratio =
            ((blue_star[1] - s) - (blue_star[0] - s)) / ((blue_star[2] - s) - (blue_star[0] - s));
        let out_ratio = (blue_out[1] - blue_out[0]) / (blue_out[2] - blue_out[0]);
        assert!(
            (orig_ratio - out_ratio).abs() < 1e-4,
            "hue ratio drifted: orig={orig_ratio}, out={out_ratio}"
        );

        // Verify output luminance matches the MTF curve.
        let dy = signed_luminance([
            (blue_star[0] - s).max(0.0),
            (blue_star[1] - s).max(0.0),
            (blue_star[2] - s).max(0.0),
        ]);
        let expected_y = mtf(stretch.midtones, (dy / stretch.span).clamp(0.0, 1.0));
        let actual_y = signed_luminance(blue_out);
        assert!(
            (expected_y - actual_y).abs() < 1e-4,
            "luminance drifted: expected={expected_y}, actual={actual_y}"
        );
    }

    #[test]
    fn handles_negative_values_and_pedestal() {
        let mut frame = synthetic_faint_frame(64, 64, -0.005, 0.001);
        for px in &mut frame.rgb[100..150] {
            *px = [0.005, 0.003, 0.002];
        }

        let stretch = Stretch::auto(&frame);
        let sky = stretch.apply([-0.005, -0.005, -0.005]);
        let signal = stretch.apply([0.005, 0.003, 0.002]);
        let deep_neg = stretch.apply([-0.5, -0.2, -0.1]);

        assert!(signed_luminance(sky) > 0.02);
        assert!(signed_luminance(signal) > signed_luminance(sky));
        assert_eq!(deep_neg, [0.0, 0.0, 0.0]);
        for rgb in [sky, signal, deep_neg] {
            assert!(rgb.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)));
        }
    }

    #[test]
    fn handles_hdr_values_above_one() {
        let mut frame = synthetic_faint_frame(64, 64, 0.005, 0.001);
        for px in &mut frame.rgb[0..80] {
            *px = [12.0, 9.0, 6.0];
        }

        let stretch = Stretch::auto(&frame);
        let sky = stretch.apply([0.005, 0.005, 0.005]);
        let nebula = stretch.apply([0.04, 0.03, 0.02]);
        let star_mid = stretch.apply([2.0, 1.5, 1.0]);
        let star_hdr = stretch.apply([12.0, 9.0, 6.0]);

        assert!(signed_luminance(nebula) > signed_luminance(sky) * 2.0);
        assert!(signed_luminance(star_mid) > signed_luminance(nebula));
        assert!(signed_luminance(star_hdr) >= signed_luminance(star_mid));
        assert!(star_mid[0] > star_mid[1] && star_mid[1] > star_mid[2]);
        for rgb in [sky, nebula, star_mid, star_hdr] {
            assert!(rgb.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)));
        }
    }

    #[test]
    fn handles_dark_flat_empty_and_non_finite_frames() {
        let empty = LinearFrame::zeros(0, 0);
        assert_eq!(Stretch::auto(&empty), Stretch::default());

        let dark = LinearFrame::zeros(32, 32);
        assert_eq!(Stretch::auto(&dark), Stretch::default());

        let flat = LinearFrame {
            width: 32,
            height: 32,
            rgb: vec![[0.003, 0.003, 0.003]; 32 * 32],
        };
        assert_eq!(Stretch::auto(&flat), Stretch::default());

        let mut noisy = synthetic_faint_frame(32, 32, 0.001, 0.0002);
        noisy.rgb[0] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        let stretch = Stretch::auto(&noisy);
        let out = stretch.apply([f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
        assert!(out.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)));
    }

    #[test]
    fn handles_constant_background_with_stars_zero_mad() {
        let mut frame = LinearFrame {
            width: 64,
            height: 64,
            rgb: vec![[0.002, 0.002, 0.002]; 64 * 64],
        };
        for px in &mut frame.rgb[0..60] {
            *px = [0.08, 0.06, 0.04];
        }

        let stretch = Stretch::auto(&frame);
        let bg = stretch.apply([0.002, 0.002, 0.002]);
        let star = stretch.apply([0.08, 0.06, 0.04]);

        assert_eq!(bg, [0.0, 0.0, 0.0]);
        assert!(signed_luminance(star) > 0.2);
        assert!(star[0] > star[1] && star[1] > star[2]);
    }

    #[test]
    fn bounded_sampling_handles_large_frame() {
        let mut frame = synthetic_faint_frame(256, 256, 0.001, 0.0002);
        for px in frame.rgb.iter_mut().step_by(200) {
            *px = [0.2, 0.15, 0.1];
        }

        let samples = sample_luminance(&frame);
        assert!(samples.len() <= MAX_SAMPLES);
        assert!(samples.len() >= MAX_SAMPLES / 4);

        let stretch = Stretch::auto(&frame);
        let sky_y = signed_luminance(stretch.apply([0.001, 0.001, 0.001]));
        assert!((sky_y - TARGET_BG_LINEAR).abs() < 0.015);
    }
}
