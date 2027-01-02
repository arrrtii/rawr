//! Registered integration. Fast mode holds out one bright candidate per pixel;
//! [`RobustStack`] tracks compact sorted luminance clusters for high and low
//! rejection with bounded memory independent of frame count.
mod robust;
#[cfg(test)]
mod robust_tests;
mod sketch;

pub use robust::{Maps, RobustStack, Sample};

use super::stars::Alignment;
use crate::{LinearFrame, rec2020_luminance};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use thiserror::Error;

const MAX_PIXELS: u64 = 64_000_000;
const MAX_FRAMES: usize = 1024;
const CANCEL_STRIDE: usize = 4096;

#[derive(Debug, Error)]
pub enum StackError {
    #[error("Invalid frame, transform or mask dimensions")]
    Invalid,
    #[error("Stack cancelled")]
    Cancelled,
    #[error("No lights were integrated")]
    Empty,
}

#[derive(Clone, Copy)]
struct ScaledWarp {
    warp: Warp,
    sx: f32,
    sy: f32,
}

struct SampleGrid<'a> {
    frame: &'a LinearFrame,
    sky: &'a [u8],
    warp: Option<ScaledWarp>,
    w: usize,
    h: usize,
}

impl SampleGrid<'_> {
    #[inline]
    fn sample(&self, x: usize, y: usize) -> Option<[f32; 3]> {
        let i = y * self.w + x;
        if !self.sky.is_empty() && self.sky[i] == 0 {
            return None;
        }
        let c = if let Some(scaled) = self.warp {
            let [u, v] = scaled.warp.map(
                (x as f32 + 0.5) * scaled.sx - 0.5,
                (y as f32 + 0.5) * scaled.sy - 0.5,
            );
            let u = (u + 0.5) / scaled.sx - 0.5;
            let v = (v + 0.5) / scaled.sy - 0.5;
            if !(u >= 0. && v >= 0. && u <= (self.w - 1) as f32 && v <= (self.h - 1) as f32) {
                return None;
            }
            if !self.sky.is_empty()
                && self.sky[(v.round() as usize) * self.w + u.round() as usize] < 128
            {
                return None;
            }
            self.frame.sample_bilinear(u, v)
        } else {
            self.frame.rgb[i]
        };
        c.iter().all(|v| v.is_finite()).then_some(c)
    }
}

fn prepare_warp(warp: Option<Warp>, w: usize, h: usize) -> Result<Option<ScaledWarp>, StackError> {
    let Some(warp) = warp else {
        return Ok(None);
    };
    let t = warp.transform;
    if warp.original.contains(&0) || ![t.a, t.b, t.dx, t.dy].into_iter().all(f32::is_finite) {
        return Err(StackError::Invalid);
    }
    Ok(Some(ScaledWarp {
        warp,
        sx: warp.original[0] as f32 / w as f32,
        sy: warp.original[1] as f32 / h as f32,
    }))
}

fn try_alloc_vec<T: Clone>(len: usize, value: T) -> Result<Vec<T>, StackError> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(len)
        .map_err(|_| StackError::Invalid)?;
    vec.resize(len, value);
    Ok(vec)
}

#[derive(Default, Clone, Copy)]
struct Pixel {
    sum: [f32; 3],
    count: u32,
    peak: [f32; 3],
    variance_sum: f32,
}

impl Pixel {
    #[inline]
    fn push(&mut self, mut value: [f32; 3], reject: bool) {
        if reject {
            if self.count == 0 {
                self.peak = value;
                self.count = 1;
                return;
            }
            if rec2020_luminance(value) > rec2020_luminance(self.peak) {
                std::mem::swap(&mut value, &mut self.peak);
            }
            let n = (self.count - 1) as f32;
            if n > 0. {
                let d = rec2020_luminance(value) - rec2020_luminance(self.sum) / n;
                self.variance_sum += d * d * n / (n + 1.);
            }
        }
        for (sum, c) in self.sum.iter_mut().zip(value) {
            *sum += c;
        }
        self.count += 1;
    }

    fn finish(self, base: [f32; 3], noise: f32, reject: bool) -> [f32; 3] {
        if self.count == 0 {
            return base;
        }
        if !reject {
            return self.sum.map(|c| c / self.count as f32);
        }
        let n = (self.count - 1) as f32;
        if n >= 2. {
            let mean = rec2020_luminance(self.sum) / n;
            let sigma = (self.variance_sum / (n - 1.)).sqrt().max(noise);
            if rec2020_luminance(self.peak) - mean > 3.5 * sigma + mean * 0.15 + 1e-7 {
                return self.sum.map(|c| c / n);
            }
        }
        std::array::from_fn(|i| (self.sum[i] + self.peak[i]) / (n + 1.))
    }
}

/// A warp solved on original pixels, also usable on a reduced preview.
#[derive(Clone, Copy)]
pub struct Warp {
    pub transform: Alignment,
    pub distortion: Option<super::distortion::Model>,
    pub original: [u32; 2],
}

impl Warp {
    /// Maps a reference pixel in original coordinates to a donor location,
    /// using the distortion refinement model when present.
    #[inline]
    pub fn map(&self, x: f32, y: f32) -> [f32; 2] {
        if let Some(model) = self.distortion {
            model.map(x, y)
        } else {
            self.transform.map(x, y)
        }
    }
}

pub struct Stack {
    w: usize,
    h: usize,
    pixels: Vec<Pixel>,
    reject: bool,
    frames: usize,
    noise: f32,
}

impl Stack {
    pub fn new(w: u32, h: u32, reject: bool, noise: f32) -> Result<Self, StackError> {
        if w.min(h) == 0
            || u64::from(w) * u64::from(h) > 64_000_000
            || !noise.is_finite()
            || noise < 0.
        {
            return Err(StackError::Invalid);
        }
        let (w, h) = (w as usize, h as usize);
        Ok(Self {
            w,
            h,
            pixels: vec![Pixel::default(); w * h],
            reject,
            noise,
            frames: 0,
        })
    }

    /// The sky mask is in stationary camera coordinates. Test the donor
    /// location too, so stars moving behind a ridge never sample the ridge.
    pub fn push(
        &mut self,
        frame: &LinearFrame,
        warp: Option<Warp>,
        sky: &[u8],
        stop: &AtomicBool,
    ) -> Result<(), StackError> {
        if self.frames >= 1024
            || (frame.width as usize, frame.height as usize) != (self.w, self.h)
            || frame.rgb.len() != self.pixels.len()
            || !sky.is_empty() && sky.len() != self.pixels.len()
        {
            return Err(StackError::Invalid);
        }
        let warp = prepare_warp(warp, self.w, self.h)?;
        let grid = SampleGrid {
            frame,
            sky,
            warp,
            w: self.w,
            h: self.h,
        };
        let w = self.w;
        self.pixels
            .par_chunks_mut(w)
            .enumerate()
            .try_for_each(|(y, row)| {
                if stop.load(Ordering::Relaxed) {
                    return Err(StackError::Cancelled);
                }
                for (x, p) in row.iter_mut().enumerate() {
                    if let Some(c) = grid.sample(x, y) {
                        p.push(c, self.reject);
                    }
                }
                Ok(())
            })?;
        self.frames += 1;
        Ok(())
    }

    /// Blending the ground is a separate step, after sky-only adjustments.
    pub fn finish(self, base: &LinearFrame, stop: &AtomicBool) -> Result<LinearFrame, StackError> {
        if self.frames == 0 {
            return Err(StackError::Empty);
        }
        if (base.width as usize, base.height as usize) != (self.w, self.h)
            || base.rgb.len() != self.pixels.len()
        {
            return Err(StackError::Invalid);
        }
        let mut frame = LinearFrame::zeros(base.width, base.height);
        frame
            .rgb
            .par_chunks_mut(self.w)
            .enumerate()
            .try_for_each(|(y, row)| {
                if stop.load(Ordering::Relaxed) {
                    return Err(StackError::Cancelled);
                }
                for (x, c) in row.iter_mut().enumerate() {
                    let i = y * self.w + x;
                    *c = self.pixels[i].finish(base.rgb[i], self.noise, self.reject);
                }
                Ok(())
            })?;
        Ok(frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn shifted(width: u32) -> Warp {
        Warp {
            transform: Alignment {
                a: 1.,
                b: 0.,
                dx: 2.,
                dy: 0.,
                matches: 10,
                rms: 0.,
            },
            distortion: None,
            original: [width, 1],
        }
    }
    #[test]
    fn coordinate_mapping_rejects_ground_and_falls_back_to_base() {
        let stop = AtomicBool::new(false);
        let mut donor = LinearFrame::zeros(5, 1);
        donor.rgb[2] = [0.4; 3];
        donor.rgb[3] = [1.; 3];
        let base = LinearFrame::zeros(5, 1);
        let mut stack = Stack::new(5, 1, false, 0.).unwrap();
        stack.push(&base, None, &[], &stop).unwrap();
        stack
            .push(&donor, Some(shifted(10)), &[255, 255, 255, 0, 0], &stop)
            .unwrap();
        let image = stack.finish(&base, &stop).unwrap();
        assert_eq!(
            image.rgb,
            vec![[0.; 3], [0.2; 3], [0.; 3], [0.; 3], [0.; 3]]
        );
    }
    #[test]
    fn rejection_is_independent_of_peak_position_and_preserves_a_repeated_star() {
        for samples in [[1., 0.1, 0.12], [0.12, 1., 0.1], [0.1, 0.12, 1.]] {
            let mut pixel = Pixel::default();
            for c in samples {
                pixel.push([c; 3], true);
            }
            assert!((pixel.finish([0.; 3], 0.01, true)[0] - 0.11).abs() < 0.0001);
        }
        let mut star = Pixel::default();
        for c in [0.98, 1., 1.02] {
            star.push([c; 3], true)
        }
        assert_eq!(star.finish([0.; 3], 0.01, true), [1.; 3]);
    }
    #[test]
    fn bad_masks_and_cancellation_stop_fusion() {
        let stop = AtomicBool::new(false);
        let mut stack = Stack::new(10, 10, true, 0.).unwrap();
        let frame = LinearFrame::zeros(10, 10);
        assert!(stack.push(&frame, None, &[255], &stop).is_err());
        stop.store(true, Ordering::Relaxed);
        assert!(matches!(
            stack.push(&frame, None, &[], &stop),
            Err(StackError::Cancelled)
        ));
    }
}
