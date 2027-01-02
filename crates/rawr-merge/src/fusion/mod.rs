//! Streaming Smart RAW Fusion. Pixels stay in scene-linear Rec.2020 until the
//! final 16-bit Linear DNG encoding. Memory scales with area, not burst length.
mod blend;
mod registration;
#[cfg(test)]
mod tests;

use crate::{LinearFrame, MergeError};
use blend::{Calibration, reconstruct};
use rawr_core::Orientation;
use rawr_decode::{DecodedImage, DecodedPixels};
use rayon::prelude::*;
use registration::Pyramid;
use std::sync::atomic::{AtomicBool, Ordering};
use thiserror::Error;

/// Cap the working set (two linear RGB images, two luminance pyramids,
/// clipping flags and one accumulation buffer) independently of burst length.
pub const MAX_PIXELS: usize = 80_000_000;
pub const MAX_FRAMES: usize = 32;

#[derive(Debug, Error)]
pub enum FusionError {
    #[error("Smart RAW Fusion cancelled")]
    Cancelled,
    #[error("invalid or oversized frame ({width} x {height})")]
    Size { width: u32, height: u32 },
    #[error("invalid input for Smart RAW Fusion")]
    InvalidInput,
    #[error("no compatible views contributed to the output")]
    NoContributors,
    #[error(transparent)]
    Conversion(#[from] MergeError),
}

fn check(stop: &AtomicBool) -> Result<(), FusionError> {
    if stop.load(Ordering::Acquire) {
        Err(FusionError::Cancelled)
    } else {
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Options {
    /// 0..1. Higher values prioritize preserving motion in the active photo.
    pub motion_protection: f32,
    pub recover_highlights: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            motion_protection: 0.75,
            recover_highlights: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Outcome {
    SizeMismatch,
    AlignmentRejected,
    ExposureRejected,
    Accepted {
        shift: [f32; 2],
        angle_degrees: f32,
        gain: f32,
        confidence: f32,
        coverage: f32,
        recovered_pixels: usize,
    },
}

struct Image {
    linear: LinearFrame,
    saturated: Vec<u8>,
}

impl Image {
    fn decode(decoded: DecodedImage, stop: &AtomicBool) -> Result<Self, FusionError> {
        Self::validate_size(decoded.width, decoded.height)?;
        check(stop)?;
        let linear = LinearFrame::from_decoded(&decoded)?;
        check(stop)?;
        let w = linear.width as usize;
        let h = linear.height as usize;
        let mut saturated = vec![0; w * h];
        match &decoded.pixels {
            DecodedPixels::LinearRec2020F16 { .. } => {
                saturated
                    .par_iter_mut()
                    .zip(&linear.rgb)
                    .for_each(|(s, p)| {
                        *s = u8::from(p.iter().any(|&v| v >= 0.992));
                    });
            }
            DecodedPixels::RawMosaic {
                samples,
                cfa,
                white_level,
                ..
            } => {
                // Detect sensor saturation before the as-shot matrix and white
                // balance. A saturated site also affects adjacent interpolated pixels.
                let whites = white_level.map(|v| v * 0.992);
                saturated
                    .par_chunks_mut(w)
                    .enumerate()
                    .for_each(|(y, row)| {
                        for (x, dst) in row.iter_mut().enumerate() {
                            let c = (cfa.color_at(x, y) as usize).min(2);
                            *dst = u8::from(f32::from(samples[y * w + x]) >= whites[c]);
                        }
                    });
                check(stop)?;
                let raw = std::mem::replace(&mut saturated, vec![0; w * h]);
                saturated
                    .par_chunks_mut(w)
                    .enumerate()
                    .for_each(|(y, row)| {
                        for line in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                            let input = &raw[line * w..][..w];
                            for (x, dst) in row.iter_mut().enumerate() {
                                *dst |= input[x.saturating_sub(1)]
                                    | input[x]
                                    | input[(x + 1).min(w - 1)];
                            }
                        }
                    });
            }
        }
        check(stop)?;
        Ok(Self { linear, saturated })
    }

    fn validate_size(width: u32, height: u32) -> Result<(), FusionError> {
        if width.min(height) < 16
            || width.max(height) > 65535
            || u64::from(width) * u64::from(height) > MAX_PIXELS as u64
        {
            return Err(FusionError::Size { width, height });
        }
        Ok(())
    }
}

/// Hold one reference and a weighted sum. Pass owned donors one at a time.
/// Cancellation during a push invalidates the partial accumulation.
pub struct FusionStack {
    reference: Image,
    orientation: Orientation,
    pyramid: Pyramid,
    sums: Vec<[f32; 4]>,
    options: Options,
    frames: usize,
    accepted: usize,
    interrupted: bool,
}

impl FusionStack {
    pub fn new(
        base: DecodedImage,
        options: Options,
        stop: &AtomicBool,
    ) -> Result<Self, FusionError> {
        if !(0.0..=1.0).contains(&options.motion_protection) {
            return Err(FusionError::InvalidInput);
        }
        let orientation = base.metadata.orientation;
        let reference = Image::decode(base, stop)?;
        let pyramid = Pyramid::new(&reference.linear, stop)?;
        check(stop)?;
        let sums = vec![[0.; 4]; reference.linear.rgb.len()];
        Ok(Self {
            reference,
            orientation,
            pyramid,
            sums,
            options,
            frames: 1,
            accepted: 0,
            interrupted: false,
        })
    }

    pub fn push(&mut self, frame: DecodedImage, stop: &AtomicBool) -> Result<Outcome, FusionError> {
        check(stop)?;
        if self.interrupted || self.frames >= MAX_FRAMES {
            return Err(FusionError::InvalidInput);
        }
        let base = &self.reference.linear;
        if base.width != frame.width || base.height != frame.height {
            return Ok(Outcome::SizeMismatch);
        }
        self.frames += 1;
        let donor = Image::decode(frame, stop)?;
        let pyramid = Pyramid::new(&donor.linear, stop)?;
        let Some((t, score)) = self.pyramid.register(&pyramid, stop)? else {
            return Ok(Outcome::AlignmentRejected);
        };
        drop(pyramid);
        check(stop)?;
        let Some(fit) = Calibration::fit(&self.reference, &donor, t, self.options) else {
            return Ok(Outcome::ExposureRejected);
        };
        let w = base.width as usize;
        let h = base.height as usize;
        let center = [(w - 1) as f32 * 0.5, (h - 1) as f32 * 0.5];
        self.interrupted = true;
        let (used, recovered) = self
            .sums
            .par_chunks_mut(w)
            .enumerate()
            .map(|(y, row)| {
                check(stop)?;
                let mut used = 0usize;
                let mut recovered = 0usize;
                for (x, sum) in row.iter_mut().enumerate() {
                    let [u, v] = t.map(x as f32, y as f32, center);
                    if u < 0. || v < 0. || u > (w - 1) as f32 || v > (h - 1) as f32 {
                        continue;
                    }
                    let i = y * w + x;
                    let j = v as usize * w + u as usize;
                    let right = usize::from(u.fract() > 0.);
                    let down = w * usize::from(v.fract() > 0.);
                    let flags = &donor.saturated;
                    if flags[j] | flags[j + right] | flags[j + down] | flags[j + right + down] != 0
                    {
                        continue;
                    }
                    let recover = self.reference.saturated[i] != 0;
                    if recover && !self.options.recover_highlights {
                        continue;
                    }
                    let val = reconstruct(&donor.linear, u, v);
                    if fit.add(base.rgb[i], val, recover, sum) {
                        used += 1;
                        recovered += usize::from(recover);
                    }
                }
                Ok((used, recovered))
            })
            .try_reduce(
                || (0, 0),
                |(a, b), (c, d)| Ok::<_, FusionError>((a + c, b + d)),
            )?;
        self.interrupted = false;
        if used == 0 {
            return Ok(Outcome::AlignmentRejected);
        }
        self.accepted += 1;
        Ok(Outcome::Accepted {
            shift: t.shift,
            angle_degrees: t.roll.atan2(1. + t.stretch).to_degrees(),
            gain: fit.gain,
            confidence: score.min(fit.confidence),
            coverage: used as f32 / self.sums.len() as f32,
            recovered_pixels: recovered,
        })
    }

    pub fn accepted(&self) -> usize {
        self.accepted
    }
    pub fn reference(&self) -> &LinearFrame {
        &self.reference.linear
    }

    /// Dimensions after applying the base photo's EXIF orientation. DNG pixels
    /// are stored upright so preview and output share the same coordinates.
    pub fn output_dimensions(&self) -> (u32, u32) {
        let (w, h) = (self.reference().width, self.reference().height);
        match self.orientation {
            Orientation::Rotate90Cw | Orientation::Rotate270Cw => (h, w),
            Orientation::Rotate180 | Orientation::Normal => (w, h),
        }
    }

    #[inline]
    fn sensor_index(&self, x: usize, y: usize) -> usize {
        let (w, h) = (
            self.reference().width as usize,
            self.reference().height as usize,
        );
        match self.orientation {
            Orientation::Normal => y * w + x,
            Orientation::Rotate90Cw => (h - 1 - x) * w + y,
            Orientation::Rotate180 => (h - 1 - y) * w + (w - 1 - x),
            Orientation::Rotate270Cw => x * w + (w - 1 - y),
        }
    }

    /// Before and after colors in the same upright coordinates as the DNG.
    pub fn review_pixel(&self, x: usize, y: usize) -> Option<([f32; 3], [f32; 3])> {
        let (w, h) = self.output_dimensions();
        if x >= w as usize || y >= h as usize {
            return None;
        }
        let i = self.sensor_index(x, y);
        Some((self.reference().rgb[i], self.merged(i)?))
    }

    /// Sample native before / after pixels for the zoomed review without making a
    /// second full-sized result. Uncovered areas use the unmodified reference.
    pub fn merged(&self, index: usize) -> Option<[f32; 3]> {
        if self.interrupted {
            return None;
        }
        let sum = *self.sums.get(index)?;
        let base = self.reference.linear.rgb[index];
        if sum[3] <= 0. {
            return Some(base);
        }
        let weight = if self.reference.saturated[index] != 0 {
            0.
        } else {
            1.
        };
        let norm = 1. / (sum[3] + weight);
        Some(std::array::from_fn(|k| (sum[k] + weight * base[k]) * norm))
    }

    /// Integer Linear DNG has no values above white. Apply one uniform exposure
    /// reduction instead of clipping the highlights just recovered. Return its EV.
    pub fn pack_linear_u16(self, stop: &AtomicBool) -> Result<(Vec<u16>, f32), FusionError> {
        check(stop)?;
        if self.interrupted || self.accepted == 0 {
            return Err(FusionError::NoContributors);
        }
        let w = self.reference.linear.width as usize;
        let peak = (0..self.sums.len() / w)
            .into_par_iter()
            .map(|y| {
                check(stop)?;
                let mut max = 1.0f32;
                for i in y * w..(y + 1) * w {
                    let [r, g, b] = self.merged(i).ok_or(FusionError::InvalidInput)?;
                    if !(r + g + b).is_finite() {
                        return Err(FusionError::InvalidInput);
                    }
                    max = max.max(r).max(g).max(b);
                }
                Ok(max)
            })
            .try_reduce(|| 1., |a, b| Ok::<_, FusionError>(a.max(b)))?;
        check(stop)?;
        let mut rgb = vec![0; self.sums.len() * 3];
        let scale = 65535. / peak;
        let output_width = self.output_dimensions().0 as usize;
        rgb.par_chunks_mut(output_width * 3)
            .enumerate()
            .try_for_each(|(y, row)| {
                check(stop)?;
                for (x, px) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    *px = self
                        .merged(self.sensor_index(x, y))
                        .ok_or(FusionError::InvalidInput)?
                        .map(|v| (v * scale).round() as u16);
                }
                Ok::<_, FusionError>(())
            })?;
        Ok((rgb, peak.log2()))
    }
}
