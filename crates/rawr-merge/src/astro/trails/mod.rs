//! Streaming star trails compositor in unbounded Linear Rec.2020.
//!
//! Accumulates chronological unaligned exposures in bounded `O(W * H)` memory
//! independent of sequence length, preserving star chromaticity, static sky
//! background, directional comet fading, directional gap reduction along local
//! trail motion, and external sky-mask foreground protection.

mod gap;
#[cfg(test)]
mod tests;

use crate::{LinearFrame, rec2020_luminance};
use gap::{GapInputs, reduce_gaps};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use thiserror::Error;
use tracing::debug;

/// Maximum supported canvas pixel count, matching the crate's streaming memory cap.
pub const MAX_PIXELS: usize = 80_000_000;
const MAX_DIMENSION: u32 = 65_535;
/// Minimum intrinsic excess luminance treated as genuine star signal.
pub(crate) const MIN_STAR_LUMA: f32 = 1e-5;
/// Effective running-average cap for static sky estimation (8x SNR improvement
/// while remaining responsive to slow airglow or twilight drift).
const MAX_SKY_AVERAGING_WEIGHT: f32 = 64.0;
const MAX_MAD_AVERAGING_WEIGHT: f32 = 32.0;
/// `sqrt(2 / pi)`: converts Gaussian standard deviation to expected MAD.
const SIGMA_TO_MAD: f32 = 0.797_884_6;
/// `sqrt(pi / 2)`: converts Gaussian MAD back to standard deviation.
const MAD_TO_SIGMA: f32 = 1.253_314_1;
/// 25th percentile of `|N(0, 1)|` used for robust frame noise estimation.
const ABS_NORMAL_Q25: f32 = 0.318_639_36;

/// Configuration for streaming star trails compositing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct Settings {
    /// Directional trail fade in `-1.0..=1.0`.
    /// `0.0` disables fading; positive values brighten toward `position = 1.0`
    /// (fading the tail near `0.0`); negative values reverse the direction.
    pub fade: f32,
    /// Directional gap reduction strength in `0.0..=1.0` (`0.0` disables gap filling).
    pub gap: f32,
}

/// Typed errors returned by [`Trails`].
#[derive(Debug, Clone, PartialEq, Error)]
pub enum TrailError {
    #[error("star trails compositing was cancelled")]
    Cancelled,
    #[error("star trails accumulator was invalidated by an earlier cancellation")]
    Interrupted,
    #[error(
        "invalid star trails dimensions ({width}x{height}): expected at least 1x1 and at most {MAX_PIXELS} pixels"
    )]
    InvalidDimensions { width: u32, height: u32 },
    #[error("invalid fade setting ({value}): expected a finite value in -1.0..=1.0")]
    InvalidFade { value: f32 },
    #[error("invalid gap setting ({value}): expected a finite value in 0.0..=1.0")]
    InvalidGap { value: f32 },
    #[error("invalid frame position ({value}): expected a finite value in 0.0..=1.0")]
    InvalidPosition { value: f32 },
    #[error(
        "{role} dimensions ({got_w}x{got_h}) do not match trails canvas ({expected_w}x{expected_h})"
    )]
    DimensionMismatch {
        role: &'static str,
        expected_w: u32,
        expected_h: u32,
        got_w: u32,
        got_h: u32,
    },
    #[error("invalid {role} pixel buffer length: expected {expected} pixels, got {actual}")]
    InvalidPixelBuffer {
        role: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("invalid sky mask length: expected empty or {expected} bytes, got {actual}")]
    InvalidSkyMask { expected: usize, actual: usize },
    #[error("at least one frame must be pushed before finishing star trails")]
    NoFrames,
    #[error("frame limit ({max}) exceeded for star trails sequence")]
    TooManyFrames { max: u32 },
}

/// Streaming star trails accumulator with bounded `O(width * height)` memory.
pub struct Trails {
    width: u32,
    height: u32,
    settings: Settings,
    frames: u32,
    noise_sum: f32,
    interrupted: bool,
    /// Outlier-resistant streaming static sky RGB in Linear Rec.2020.
    sky_rgb: Vec<[f32; 3]>,
    /// Per-pixel robust sky luminance MAD for adaptive noise gating.
    sky_mad: Vec<f32>,
    /// Number of accepted static sky observations per pixel (saturating).
    sky_count: Vec<u16>,
    /// Unmodified Linear Rec.2020 RGB from the winning star frame at each pixel.
    trail_rgb: Vec<[f32; 3]>,
    /// Fade weight (`0.0..=1.0`) of the winning star frame at each pixel.
    trail_weight: Vec<f32>,
    /// 1-based chronological frame index of the winning star frame (`0` = none).
    trail_frame: Vec<u32>,
}

impl Trails {
    /// Creates a new streaming star trails accumulator for a `width x height` canvas.
    pub fn new(width: u32, height: u32, settings: Settings) -> Result<Self, TrailError> {
        let pixel_count = validate_dimensions(width, height)?;
        if !(-1.0..=1.0).contains(&settings.fade) {
            return Err(TrailError::InvalidFade {
                value: settings.fade,
            });
        }
        if !(0.0..=1.0).contains(&settings.gap) {
            return Err(TrailError::InvalidGap {
                value: settings.gap,
            });
        }

        Ok(Self {
            width,
            height,
            settings,
            frames: 0,
            noise_sum: 0.0,
            interrupted: false,
            sky_rgb: vec![[0.0; 3]; pixel_count],
            sky_mad: vec![0.0; pixel_count],
            sky_count: vec![0; pixel_count],
            trail_rgb: vec![[0.0; 3]; pixel_count],
            trail_weight: vec![0.0; pixel_count],
            trail_frame: vec![0; pixel_count],
        })
    }

    /// Streams one chronological Linear Rec.2020 frame into the accumulator.
    ///
    /// `position` is the frame's normalized position (`0.0..=1.0`) within the
    /// caller-selected trail interval.
    pub fn push(
        &mut self,
        frame: &LinearFrame,
        position: f32,
        cancel: &AtomicBool,
    ) -> Result<(), TrailError> {
        check_cancel(cancel)?;
        if self.interrupted {
            return Err(TrailError::Interrupted);
        }
        if !(0.0..=1.0).contains(&position) {
            return Err(TrailError::InvalidPosition { value: position });
        }
        validate_frame(frame, "frame", self.width, self.height)?;

        let Some(frame_id) = self.frames.checked_add(1) else {
            return Err(TrailError::TooManyFrames { max: u32::MAX });
        };

        let w = self.width as usize;
        let h = self.height as usize;
        let weight = fade_weight(position, self.settings.fade);
        let sigma_frame = estimate_frame_noise(&frame.rgb, w, h);
        check_cancel(cancel)?;

        let is_first = self.frames == 0;
        let ctx = RowUpdateCtx {
            weight,
            sigma_frame,
            frame_id,
        };
        self.interrupted = true;

        self.sky_rgb
            .par_chunks_exact_mut(w)
            .zip(self.sky_mad.par_chunks_exact_mut(w))
            .zip(self.sky_count.par_chunks_exact_mut(w))
            .zip(self.trail_rgb.par_chunks_exact_mut(w))
            .zip(self.trail_weight.par_chunks_exact_mut(w))
            .zip(self.trail_frame.par_chunks_exact_mut(w))
            .enumerate()
            .try_for_each(
                |(y, (((((sky_row, mad_row), cnt_row), tr_row), tw_row), tf_row))| {
                    check_cancel(cancel)?;
                    let src_row = &frame.rgb[y * w..(y + 1) * w];
                    let mut row = StreamRow {
                        sky_rgb: sky_row,
                        sky_mad: mad_row,
                        sky_count: cnt_row,
                        trail_rgb: tr_row,
                        trail_weight: tw_row,
                        trail_frame: tf_row,
                    };
                    if is_first {
                        init_first_row(src_row, &mut row, ctx);
                    } else {
                        update_stream_row(src_row, &mut row, ctx);
                    }
                    Ok::<_, TrailError>(())
                },
            )?;

        self.interrupted = false;
        self.frames = frame_id;
        self.noise_sum += sigma_frame;
        Ok(())
    }

    /// Finalizes the star trails composite, applying directional gap reduction
    /// and protecting ground pixels from `base` via `sky`.
    ///
    /// `sky` contains per-pixel sky weights in `0..=255` (`0` = ground from `base`,
    /// `255` = full sky) matching `width * height`, or an empty slice to treat the
    /// entire frame as sky.
    pub fn finish(
        mut self,
        base: &LinearFrame,
        sky: &[u8],
        cancel: &AtomicBool,
    ) -> Result<LinearFrame, TrailError> {
        check_cancel(cancel)?;
        if self.interrupted {
            return Err(TrailError::Interrupted);
        }
        if self.frames == 0 {
            return Err(TrailError::NoFrames);
        }
        validate_frame(base, "base", self.width, self.height)?;

        let pixel_count = (self.width as usize) * (self.height as usize);
        if !sky.is_empty() && sky.len() != pixel_count {
            return Err(TrailError::InvalidSkyMask {
                expected: pixel_count,
                actual: sky.len(),
            });
        }

        let w = self.width as usize;
        let h = self.height as usize;
        let avg_noise = self.noise_sum / self.frames as f32;

        // Stage 1: Compute noise-gated intrinsic luminance and overwrite `trail_rgb`
        // in-place with faded star excess above the converged static sky.
        let excess_ctx = ExcessCtx {
            sky_rgb: &self.sky_rgb,
            sky_mad: &self.sky_mad,
            trail_weight: &self.trail_weight,
            sky_mask: sky,
            w,
            h,
            frames: self.frames,
            avg_noise,
        };
        let mut intrinsic_y = extract_noise_gated_excess(
            &excess_ctx,
            &mut self.trail_rgb,
            &mut self.trail_frame,
            cancel,
        )?;

        // Release per-pixel streaming metadata no longer needed.
        self.sky_mad = Vec::new();
        self.sky_count = Vec::new();
        self.trail_weight = Vec::new();

        // Stage 2: Optional directional gap reduction along local trail motion.
        let mut sky_out = self.sky_rgb;
        if self.settings.gap > 0.0 {
            let mut filled_excess = self.trail_rgb.clone();
            let gap_inputs = GapInputs {
                width: w,
                height: h,
                gap: self.settings.gap,
                faded_excess: &self.trail_rgb,
                intrinsic_y: &intrinsic_y,
                trail_frame: &self.trail_frame,
                sky,
            };
            reduce_gaps(&gap_inputs, &mut filled_excess, cancel)?;
            self.trail_rgb = filled_excess;
        }

        // Drop auxiliary gap buffers before final in-place composite.
        intrinsic_y = Vec::new();
        let _ = intrinsic_y;
        self.trail_frame = Vec::new();

        // Stage 3: Add star trail excess onto static sky and blend with `base` using `sky`.
        composite_with_sky_mask(&mut sky_out, &self.trail_rgb, &base.rgb, sky, w, cancel)?;

        debug!(
            width = self.width,
            height = self.height,
            frames = self.frames,
            fade = self.settings.fade,
            gap = self.settings.gap,
            "Finished streaming star trails composite"
        );

        Ok(LinearFrame {
            width: self.width,
            height: self.height,
            rgb: sky_out,
        })
    }
}

#[derive(Clone, Copy)]
struct RowUpdateCtx {
    weight: f32,
    sigma_frame: f32,
    frame_id: u32,
}

struct StreamRow<'a> {
    sky_rgb: &'a mut [[f32; 3]],
    sky_mad: &'a mut [f32],
    sky_count: &'a mut [u16],
    trail_rgb: &'a mut [[f32; 3]],
    trail_weight: &'a mut [f32],
    trail_frame: &'a mut [u32],
}

struct ExcessCtx<'a> {
    sky_rgb: &'a [[f32; 3]],
    sky_mad: &'a [f32],
    trail_weight: &'a [f32],
    sky_mask: &'a [u8],
    w: usize,
    h: usize,
    frames: u32,
    avg_noise: f32,
}

fn init_first_row(src_row: &[[f32; 3]], row: &mut StreamRow<'_>, ctx: RowUpdateCtx) {
    let init_mad = ctx.sigma_frame * SIGMA_TO_MAD;
    for x in 0..src_row.len() {
        let rgb = sanitize_rgb(src_row[x]);
        row.sky_rgb[x] = rgb;
        row.sky_mad[x] = init_mad;
        row.sky_count[x] = 1;
        row.trail_rgb[x] = rgb;
        row.trail_weight[x] = ctx.weight;
        row.trail_frame[x] = ctx.frame_id;
    }
}

fn update_stream_row(src_row: &[[f32; 3]], row: &mut StreamRow<'_>, ctx: RowUpdateCtx) {
    let init_mad = ctx.sigma_frame * SIGMA_TO_MAD;
    for x in 0..src_row.len() {
        let rgb = sanitize_rgb(src_row[x]);
        let y = rec2020_luminance(rgb);

        let bg_rgb = row.sky_rgb[x];
        let bg_y = rec2020_luminance(bg_rgb);
        let cnt = row.sky_count[x];
        let mad = row.sky_mad[x];

        let sigma = (mad * MAD_TO_SIGMA).max(ctx.sigma_frame);
        let tau = (3.0 * sigma).max(1e-4);
        let diff = y - bg_y;

        if diff.abs() <= tau {
            let new_cnt = cnt.saturating_add(1);
            let eff = f32::from(new_cnt).min(MAX_SKY_AVERAGING_WEIGHT);
            row.sky_rgb[x] = lerp_rgb(bg_rgb, rgb, 1.0 / eff);
            let alpha_m = 1.0 / f32::from(new_cnt).min(MAX_MAD_AVERAGING_WEIGHT);
            row.sky_mad[x] = mad + alpha_m * (diff.abs() - mad);
            row.sky_count[x] = new_cnt;
        } else if diff < -tau {
            let drop = -diff;
            let scale = sigma.max(1e-4);
            if cnt <= 4 || (drop > 5.0 * scale && cnt <= 12) {
                // Early frame likely started on a passing star; reset to true dark sky.
                row.sky_rgb[x] = rgb;
                row.sky_count[x] = 1;
                row.sky_mad[x] = init_mad;
            } else if drop > 4.0 * scale {
                // Sustained drop (e.g. slow polar star finally moving off this pixel):
                // halve accumulated confidence so sky self-heals without reacting to blips.
                let decayed = (cnt / 2).max(1);
                let eff = (f32::from(decayed) + 1.0).min(MAX_MAD_AVERAGING_WEIGHT);
                row.sky_rgb[x] = lerp_rgb(bg_rgb, rgb, 1.0 / eff);
                row.sky_count[x] = decayed;
            } else {
                let eff = f32::from(cnt).clamp(4.0, MAX_SKY_AVERAGING_WEIGHT);
                row.sky_rgb[x] = lerp_rgb(bg_rgb, rgb, 0.25 / eff);
            }
        }
        // Bright outliers (`diff > tau`) are star signal and never pollute `sky_rgb`.

        let bg_y_now = rec2020_luminance(row.sky_rgb[x]);
        let old_y = rec2020_luminance(row.trail_rgb[x]);
        let old_excess = (old_y - bg_y_now).max(0.0);
        let new_excess = (y - bg_y_now).max(0.0);

        let take_new = if old_excess <= 1e-6 && new_excess <= 1e-6 {
            // Tie-breaker before dark sky separates below a star (or for a stationary polar star).
            ctx.weight * y > row.trail_weight[x] * old_y
        } else {
            ctx.weight * new_excess > row.trail_weight[x] * old_excess
        };

        if take_new {
            row.trail_rgb[x] = rgb;
            row.trail_weight[x] = ctx.weight;
            row.trail_frame[x] = ctx.frame_id;
        }
    }
}

fn extract_noise_gated_excess(
    ctx: &ExcessCtx<'_>,
    trail_rgb: &mut [[f32; 3]],
    trail_frame: &mut [u32],
    cancel: &AtomicBool,
) -> Result<Vec<f32>, TrailError> {
    let w = ctx.w;
    let h = ctx.h;
    let pixel_count = w * h;
    let mut raw_y = vec![0.0f32; pixel_count];

    // Pass 1: Compute unweighted positive excess RGB in-place and record its luminance.
    raw_y
        .par_chunks_exact_mut(w)
        .zip(trail_rgb.par_chunks_exact_mut(w))
        .enumerate()
        .try_for_each(|(y, (ry_row, tr_row))| {
            check_cancel(cancel)?;
            let sky_row = &ctx.sky_rgb[y * w..(y + 1) * w];
            for x in 0..w {
                let ex = [
                    (tr_row[x][0] - sky_row[x][0]).max(0.0),
                    (tr_row[x][1] - sky_row[x][1]).max(0.0),
                    (tr_row[x][2] - sky_row[x][2]).max(0.0),
                ];
                tr_row[x] = ex;
                ry_row[x] = rec2020_luminance(ex);
            }
            Ok::<_, TrailError>(())
        })?;

    check_cancel(cancel)?;

    let apply_noise_gate = ctx.frames >= 4;
    let k_max = if ctx.frames > 1 {
        (2.0 * (ctx.frames as f32).ln()).sqrt()
    } else {
        0.0
    };

    // Pass 2: Spatial-temporal coherence noise gating and directional fade weighting.
    let grid = CoherenceGrid {
        raw_y: &raw_y,
        trail_frame,
        w,
        h,
    };
    let mut intrinsic_y = vec![0.0f32; pixel_count];
    intrinsic_y
        .par_chunks_exact_mut(w)
        .zip(trail_rgb.par_chunks_exact_mut(w))
        .enumerate()
        .try_for_each(|(y, (iy_row, tr_row))| {
            check_cancel(cancel)?;
            let row_start = y * w;
            let mask_row = if ctx.sky_mask.is_empty() {
                None
            } else {
                Some(&ctx.sky_mask[row_start..row_start + w])
            };
            let mad_row = &ctx.sky_mad[row_start..row_start + w];
            let tw_row = &ctx.trail_weight[row_start..row_start + w];
            let tf_row = &trail_frame[row_start..row_start + w];

            for x in 0..w {
                if mask_row.is_some_and(|m| m[x] == 0) {
                    tr_row[x] = [0.0; 3];
                    iy_row[x] = 0.0;
                    continue;
                }

                let cur_y = raw_y[row_start + x];
                if cur_y <= MIN_STAR_LUMA {
                    tr_row[x] = [0.0; 3];
                    iy_row[x] = 0.0;
                    continue;
                }

                let gate = if apply_noise_gate {
                    let sigma = (mad_row[x] * MAD_TO_SIGMA).max(ctx.avg_noise);
                    if sigma > 1e-6 {
                        let coherent =
                            grid.has_coherent_neighbor(x, y, tf_row[x], (k_max + 0.2) * sigma);
                        let (t_low, t_high) = if coherent {
                            // Temporally and spatially coherent trail/PSF: preserve faint stars.
                            ((k_max - 0.1).max(2.0) * sigma, (k_max + 0.9) * sigma)
                        } else {
                            // Isolated single-pixel spike: suppress multi-frame max noise bias.
                            ((k_max + 0.8) * sigma, (k_max + 2.0) * sigma)
                        };
                        smoothstep(t_low, t_high, cur_y)
                    } else {
                        1.0
                    }
                } else {
                    1.0
                };

                let gated_y = cur_y * gate;
                if gated_y <= MIN_STAR_LUMA || gate < 0.05 {
                    tr_row[x] = [0.0; 3];
                    iy_row[x] = 0.0;
                } else {
                    let scale = gate * tw_row[x];
                    tr_row[x] = [
                        tr_row[x][0] * scale,
                        tr_row[x][1] * scale,
                        tr_row[x][2] * scale,
                    ];
                    iy_row[x] = gated_y;
                }
            }
            Ok::<_, TrailError>(())
        })?;

    trail_frame
        .par_iter_mut()
        .zip(intrinsic_y.par_iter())
        .for_each(|(tf, &iy)| {
            if iy <= MIN_STAR_LUMA {
                *tf = 0;
            }
        });

    Ok(intrinsic_y)
}

fn composite_with_sky_mask(
    sky_out: &mut [[f32; 3]],
    faded_excess: &[[f32; 3]],
    base_rgb: &[[f32; 3]],
    sky_mask: &[u8],
    w: usize,
    cancel: &AtomicBool,
) -> Result<(), TrailError> {
    const INV_255: f32 = 1.0 / 255.0;

    sky_out
        .par_chunks_exact_mut(w)
        .enumerate()
        .try_for_each(|(y, dst_row)| {
            check_cancel(cancel)?;
            let row_start = y * w;
            let ex_row = &faded_excess[row_start..row_start + w];
            let base_row = &base_rgb[row_start..row_start + w];

            if sky_mask.is_empty() {
                for x in 0..w {
                    dst_row[x] = [
                        dst_row[x][0] + ex_row[x][0],
                        dst_row[x][1] + ex_row[x][1],
                        dst_row[x][2] + ex_row[x][2],
                    ];
                }
            } else {
                let mask_row = &sky_mask[row_start..row_start + w];
                for x in 0..w {
                    let m = mask_row[x];
                    if m == 0 {
                        dst_row[x] = sanitize_finite_rgb(base_row[x]);
                    } else if m == 255 {
                        dst_row[x] = [
                            dst_row[x][0] + ex_row[x][0],
                            dst_row[x][1] + ex_row[x][1],
                            dst_row[x][2] + ex_row[x][2],
                        ];
                    } else {
                        let sky_px = [
                            dst_row[x][0] + ex_row[x][0],
                            dst_row[x][1] + ex_row[x][1],
                            dst_row[x][2] + ex_row[x][2],
                        ];
                        let base_px = sanitize_finite_rgb(base_row[x]);
                        dst_row[x] = lerp_rgb(base_px, sky_px, f32::from(m) * INV_255);
                    }
                }
            }
            Ok::<_, TrailError>(())
        })
}

/// Computes perceptual comet fade weight in linear light (`0.0..=1.0`).
#[inline]
pub(crate) fn fade_weight(position: f32, fade: f32) -> f32 {
    let strength = fade.abs();
    if strength <= 0.0 {
        return 1.0;
    }
    let t = if fade > 0.0 { position } else { 1.0 - position };
    let perceptual = (1.0 - strength) + strength * t;
    perceptual * perceptual
}

/// Estimates smooth-region sensor luminance noise sigma from strided horizontal
/// 2nd differences (immune to stars and textured foreground via the 25th percentile).
fn estimate_frame_noise(rgb: &[[f32; 3]], w: usize, h: usize) -> f32 {
    if w < 3 || h == 0 {
        return 0.0;
    }
    let usable_w = w - 2;
    let total = usable_w * h;
    let target_samples = 8_192usize;
    let stride = (total / target_samples).max(1);
    let inv_sqrt6 = 1.0 / 6.0f32.sqrt();

    let mut diffs = Vec::with_capacity(total.min(target_samples + 64));
    let mut idx = 0usize;
    while idx < total {
        let y = idx / usable_w;
        let x = idx % usable_w + 1;
        let row = y * w;
        let yl = rec2020_luminance(sanitize_rgb(rgb[row + x - 1]));
        let yc = rec2020_luminance(sanitize_rgb(rgb[row + x]));
        let yr = rec2020_luminance(sanitize_rgb(rgb[row + x + 1]));
        diffs.push((yl - 2.0 * yc + yr).abs() * inv_sqrt6);
        idx += stride;
    }

    if diffs.is_empty() {
        return 0.0;
    }
    let q25_idx = diffs.len() / 4;
    let (_, q25, _) = diffs.select_nth_unstable_by(q25_idx, f32::total_cmp);
    *q25 / ABS_NORMAL_Q25
}

struct CoherenceGrid<'a> {
    raw_y: &'a [f32],
    trail_frame: &'a [u32],
    w: usize,
    h: usize,
}

impl CoherenceGrid<'_> {
    /// Returns true if an 8-neighbor has strong excess luminance on the same or an
    /// adjacent frame, distinguishing faint real star PSFs/trails from uncorrelated noise.
    #[inline]
    fn has_coherent_neighbor(&self, x: usize, y: usize, cur_frame: u32, threshold: f32) -> bool {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(self.h - 1);
        let x0 = x.saturating_sub(1);
        let x1 = (x + 1).min(self.w - 1);
        for ny in y0..=y1 {
            let row = ny * self.w;
            for nx in x0..=x1 {
                if nx == x && ny == y {
                    continue;
                }
                let idx = row + nx;
                let nf = self.trail_frame[idx];
                if nf > 0 && cur_frame.abs_diff(nf) <= 1 && self.raw_y[idx] > threshold {
                    return true;
                }
            }
        }
        false
    }
}

#[inline]
pub(crate) fn check_cancel(cancel: &AtomicBool) -> Result<(), TrailError> {
    if cancel.load(Ordering::Acquire) {
        Err(TrailError::Cancelled)
    } else {
        Ok(())
    }
}

fn validate_dimensions(width: u32, height: u32) -> Result<usize, TrailError> {
    if width == 0 || height == 0 || width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(TrailError::InvalidDimensions { width, height });
    }
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .filter(|&n| n <= MAX_PIXELS)
        .ok_or(TrailError::InvalidDimensions { width, height })?;
    Ok(pixels)
}

fn validate_frame(
    frame: &LinearFrame,
    role: &'static str,
    expected_w: u32,
    expected_h: u32,
) -> Result<(), TrailError> {
    if frame.width != expected_w || frame.height != expected_h {
        return Err(TrailError::DimensionMismatch {
            role,
            expected_w,
            expected_h,
            got_w: frame.width,
            got_h: frame.height,
        });
    }
    let expected = (expected_w as usize) * (expected_h as usize);
    if frame.rgb.len() != expected {
        return Err(TrailError::InvalidPixelBuffer {
            role,
            expected,
            actual: frame.rgb.len(),
        });
    }
    Ok(())
}

#[inline]
fn sanitize_rgb(rgb: [f32; 3]) -> [f32; 3] {
    [
        if rgb[0].is_finite() {
            rgb[0].max(0.0)
        } else {
            0.0
        },
        if rgb[1].is_finite() {
            rgb[1].max(0.0)
        } else {
            0.0
        },
        if rgb[2].is_finite() {
            rgb[2].max(0.0)
        } else {
            0.0
        },
    ]
}

#[inline]
fn sanitize_finite_rgb(rgb: [f32; 3]) -> [f32; 3] {
    [
        if rgb[0].is_finite() { rgb[0] } else { 0.0 },
        if rgb[1].is_finite() { rgb[1] } else { 0.0 },
        if rgb[2].is_finite() { rgb[2] } else { 0.0 },
    ]
}

#[inline]
fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
