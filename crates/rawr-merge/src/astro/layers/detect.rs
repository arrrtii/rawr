//! Bounded, non-neural, PSF-aware local star detection and local plane fitting
//! for [`super::starless`].

use super::footprint::{self, ExpandEnv};
use super::{
    BAND_ROWS, Error, MAX_STAR_RADIUS, check, is_valid_rgb, median_slice, sample_luma_in_bounds,
    signed_detection_luma,
};
use crate::LinearFrame;
use rayon::prelude::*;
use std::f32::consts::FRAC_1_SQRT_2;
use std::sync::atomic::AtomicBool;

/// Maximum radial profile measurement radius in pixels.
pub(super) const MAX_MEASURE_R: usize = 16;
/// Maximum auto-detected star half-maximum radius (`FWHM <= ~12 px`).
const MAX_AUTO_R50: f32 = 6.0;
/// Maximum seeded star half-maximum radius (`FWHM <= ~15 px`).
const MAX_SEEDED_R50: f32 = 7.5;
/// Tile width for bounding candidate density in adversarial inputs.
const TILE_W: usize = 64;
/// Maximum full PSF expansions performed per `BAND_ROWS x TILE_W` tile.
const MAX_STARS_PER_TILE: usize = 256;
/// Stratified noise estimation grid size (`<= 4096` samples).
const NOISE_GRID: usize = 64;
/// Converts median absolute central 2nd difference to Gaussian noise sigma.
const SECOND_DIFF_TO_SIGMA: f32 = 1.652_15;
/// Ratio of Gaussian half-maximum radius to sigma (`sqrt(2 * ln 2)`).
const HWHM_PER_SIGMA: f32 = 1.177_41;
/// Minimum external mask probability that seeds PSF wing refinement.
const SEED_PROB_MIN: u8 = 32;

/// 8 compass unit vectors arranged as 4 opposite pairs:
/// `(E, W)`, `(S, N)`, `(SE, NW)`, `(SW, NE)`.
pub(super) const DIRS_8: [[f32; 2]; 8] = [
    [1.0, 0.0],
    [-1.0, 0.0],
    [0.0, 1.0],
    [0.0, -1.0],
    [FRAC_1_SQRT_2, FRAC_1_SQRT_2],
    [-FRAC_1_SQRT_2, -FRAC_1_SQRT_2],
    [-FRAC_1_SQRT_2, FRAC_1_SQRT_2],
    [FRAC_1_SQRT_2, -FRAC_1_SQRT_2],
];

/// Validates pixel finiteness and builds the per-pixel reconstruction alpha mask.
///
/// The temporary scalar luminance plane is dropped before returning so the
/// caller does not hold it alongside the output frame and reconstruction pyramid.
pub(super) fn build_star_mask(
    frame: &LinearFrame,
    stars: &[u8],
    w: usize,
    h: usize,
    stop: &AtomicBool,
) -> Result<Vec<u8>, Error> {
    let luma = build_luma_and_validate(frame, w, stop)?;
    let noise = estimate_noise(&luma, w, h, stop)?;

    let mut blend_alpha = vec![0u8; w * h];
    let detector = Detector {
        frame,
        luma: &luma,
        stars,
        w,
        h,
        noise,
    };
    blend_alpha
        .par_chunks_mut(BAND_ROWS * w)
        .enumerate()
        .try_for_each(|(band_idx, band)| detector.process_band(band, band_idx * BAND_ROWS, stop))?;
    Ok(blend_alpha)
}

fn build_luma_and_validate(
    frame: &LinearFrame,
    w: usize,
    stop: &AtomicBool,
) -> Result<Vec<f32>, Error> {
    let mut luma = vec![0.0f32; frame.rgb.len()];
    luma.par_chunks_exact_mut(w)
        .zip(frame.rgb.par_chunks_exact(w))
        .try_for_each(|(dst_row, src_row)| {
            check(stop)?;
            for (dst, &rgb) in dst_row.iter_mut().zip(src_row) {
                if !is_valid_rgb(rgb) {
                    return Err(Error::InvalidPixel { role: "frame" });
                }
                *dst = signed_detection_luma(rgb);
            }
            Ok(())
        })?;
    Ok(luma)
}

fn estimate_noise(luma: &[f32], w: usize, h: usize, stop: &AtomicBool) -> Result<f32, Error> {
    let step_x = w.div_ceil(NOISE_GRID);
    let step_y = h.div_ceil(NOISE_GRID);
    let mut mags = Vec::with_capacity(NOISE_GRID * NOISE_GRID);
    let mut diffs = Vec::with_capacity(NOISE_GRID * NOISE_GRID * 2);

    for (row, top) in (0..h).step_by(step_y).enumerate() {
        check(stop)?;
        let cell_h = step_y.min(h - top);
        for (col, left) in (0..w).step_by(step_x).enumerate() {
            let cell_w = step_x.min(w - left);
            let x = left + (row * 47 + col * 29) % cell_w;
            let y = top + (col * 37 + row * 17) % cell_h;
            let idx = y * w + x;
            let v = luma[idx];
            mags.push(v.abs());
            if x > 0 && x + 1 < w {
                diffs.push((luma[idx - 1] - 2.0 * v + luma[idx + 1]).abs());
            }
            if y > 0 && y + 1 < h {
                diffs.push((luma[idx - w] - 2.0 * v + luma[idx + w]).abs());
            }
        }
    }

    let bg_scale = median_slice(&mut mags);
    let measured = median_slice(&mut diffs) / SECOND_DIFF_TO_SIGMA;
    let floor = (bg_scale * 1e-5).max(1e-6);
    Ok(measured.max(floor))
}

#[inline]
fn manual_mask_alpha(prob: u8) -> u8 {
    if prob >= 128 {
        255
    } else if prob <= 24 {
        0
    } else {
        (((u32::from(prob - 24) * 255) + 52) / 104).min(255) as u8
    }
}

#[derive(Clone, Copy)]
pub(super) struct Plane2D {
    pub b0: f32,
    pub gx: f32,
    pub gy: f32,
}

impl Plane2D {
    #[inline]
    pub fn at(self, dx: f32, dy: f32) -> f32 {
        self.b0 + self.gx * dx + self.gy * dy
    }
}

pub(super) struct MeasuredStar {
    pub cx: f32,
    pub cy: f32,
    pub r_bg: usize,
    pub max_r: usize,
    pub sigma: f32,
    pub peak_ex: f32,
    pub plane: Plane2D,
}

#[derive(Clone, Copy)]
struct CandidateProbe {
    cx: f32,
    cy: f32,
    r_bg: usize,
    max_r: usize,
    seeded: bool,
}

struct Detector<'a> {
    frame: &'a LinearFrame,
    luma: &'a [f32],
    stars: &'a [u8],
    w: usize,
    h: usize,
    noise: f32,
}

impl Detector<'_> {
    fn process_band(&self, band: &mut [u8], top: usize, stop: &AtomicBool) -> Result<(), Error> {
        let band_h = band.len() / self.w;
        let bottom = top + band_h;
        let seeded = !self.stars.is_empty();

        if seeded {
            let src = &self.stars[top * self.w..bottom * self.w];
            for (dst, &prob) in band.iter_mut().zip(src) {
                *dst = manual_mask_alpha(prob);
            }
        }

        if self.w < 7 || self.h < 7 {
            return Ok(());
        }

        let scan_y0 = top.saturating_sub(MAX_STAR_RADIUS);
        let scan_y1 = (bottom + MAX_STAR_RADIUS).min(self.h);
        let tile_cols = self.w.div_ceil(TILE_W);
        let tile_rows = (scan_y1 - scan_y0).div_ceil(BAND_ROWS);
        let mut tile_counts = vec![0usize; tile_cols * tile_rows];
        let pre_thresh = if seeded {
            1.8 * self.noise
        } else {
            2.5 * self.noise
        };
        let env = ExpandEnv {
            frame: self.frame,
            luma: self.luma,
            w: self.w,
            h: self.h,
            noise: self.noise,
        };

        for y in scan_y0..scan_y1 {
            if (y - scan_y0).is_multiple_of(8) {
                check(stop)?;
            }
            let row_off = y * self.w;
            let ty = (y - scan_y0) / BAND_ROWS;
            for x in 0..self.w {
                if seeded && self.stars[row_off + x] < SEED_PROB_MIN {
                    continue;
                }
                let val = self.luma[row_off + x];
                if !self.is_local_peak(x, y, val) {
                    continue;
                }
                let ex3 = val - self.avg_cross(x, y, 3);
                let ex7 = val - self.avg_cross(x, y, 7);
                if ex3 < pre_thresh && ex7 < pre_thresh {
                    continue;
                }

                let tile_idx = ty * tile_cols + (x / TILE_W);
                if tile_counts[tile_idx] >= MAX_STARS_PER_TILE {
                    continue;
                }

                let (cx, cy) = self.refine_plateau_center(x, y, val);
                if let Some(star) = self.measure_star_psf(cx, cy, seeded) {
                    tile_counts[tile_idx] += 1;
                    footprint::expand_star(&env, &star, band, top, bottom);
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn is_local_peak(&self, x: usize, y: usize, val: f32) -> bool {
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
                let other = self.luma[row + nx];
                if other > val || (other == val && (ny, nx) < (y, x)) {
                    return false;
                }
            }
        }
        true
    }

    #[inline]
    fn avg_cross(&self, x: usize, y: usize, d: usize) -> f32 {
        let l = self.luma[y * self.w + x.saturating_sub(d)];
        let r = self.luma[y * self.w + (x + d).min(self.w - 1)];
        let u = self.luma[y.saturating_sub(d) * self.w + x];
        let b = self.luma[(y + d).min(self.h - 1) * self.w + x];
        0.25 * (l + r + u + b)
    }

    fn refine_plateau_center(&self, x: usize, y: usize, peak: f32) -> (f32, f32) {
        let tol = (peak.abs() * 1e-3).max(self.noise * 0.25);
        let floor = peak - tol;
        let y0 = y.saturating_sub(3);
        let y1 = (y + 3).min(self.h - 1);
        let x0 = x.saturating_sub(3);
        let x1 = (x + 3).min(self.w - 1);

        let mut sx = 0.0f32;
        let mut sy = 0.0f32;
        let mut count = 0u32;
        for ny in y0..=y1 {
            let row = ny * self.w;
            for nx in x0..=x1 {
                if self.luma[row + nx] >= floor {
                    sx += nx as f32;
                    sy += ny as f32;
                    count += 1;
                }
            }
        }
        if count <= 1 {
            (x as f32, y as f32)
        } else {
            (sx / count as f32, sy / count as f32)
        }
    }

    fn sample_luma(&self, x: f32, y: f32) -> Option<f32> {
        sample_luma_in_bounds(self.luma, self.w, self.h, x, y)
    }

    fn sample_ring_luma(&self, cx: f32, cy: f32, r: usize) -> [Option<f32>; 8] {
        sample_ring_luma(self.luma, self.w, self.h, cx, cy, r)
    }

    fn measure_star_psf(&self, cx: f32, cy: f32, seeded: bool) -> Option<MeasuredStar> {
        let center = self.sample_luma(cx, cy)?;
        let min_prom = if seeded {
            3.5 * self.noise
        } else {
            5.0 * self.noise
        };

        let mut prof = [center; MAX_MEASURE_R + 1];
        let mut max_r = 0usize;
        for (r, slot) in prof.iter_mut().enumerate().skip(1) {
            let ring = self.sample_ring_luma(cx, cy, r);
            let mut pairs = [0.0f32; 4];
            let mut n_pairs = 0usize;
            for k in 0..4 {
                if let (Some(a), Some(b)) = (ring[2 * k], ring[2 * k + 1]) {
                    pairs[n_pairs] = 0.5 * (a + b);
                    n_pairs += 1;
                }
            }
            if n_pairs >= 2 {
                *slot = median_slice(&mut pairs[..n_pairs]);
                max_r = r;
            } else {
                let mut valid = [0.0f32; 8];
                let mut n_valid = 0usize;
                for v in ring.into_iter().flatten() {
                    valid[n_valid] = v;
                    n_valid += 1;
                }
                if n_valid >= 3 {
                    *slot = median_slice(&mut valid[..n_valid]);
                    max_r = r;
                } else {
                    break;
                }
            }
        }
        if max_r < 4 {
            return None;
        }

        let mut r_bg = max_r;
        for r in 3..=max_r.saturating_sub(2) {
            let drop_so_far = center - prof[r];
            if drop_so_far < min_prom {
                continue;
            }
            let step1 = (prof[r] - prof[r + 1]).max(0.0);
            let step2 = (prof[r] - prof[r + 2]).max(0.0);
            if step1 <= 0.002 * drop_so_far + 0.6 * self.noise
                && step2 <= 0.004 * drop_so_far + self.noise
            {
                r_bg = (r + 1).min(max_r);
                break;
            }
        }

        let probe = CandidateProbe {
            cx,
            cy,
            r_bg,
            max_r,
            seeded,
        };
        if let Some(star) = self.validate_candidate_at(probe, &prof) {
            return Some(star);
        }

        // Secondary compact-scale probe recovers compact stars sitting on top
        // of a much brighter curved diffuse nebula.
        let r_compact = 6.min(max_r);
        if r_bg > r_compact {
            return self.validate_candidate_at(
                CandidateProbe {
                    r_bg: r_compact,
                    ..probe
                },
                &prof,
            );
        }
        None
    }

    fn validate_candidate_at(
        &self,
        probe: CandidateProbe,
        prof: &[f32; MAX_MEASURE_R + 1],
    ) -> Option<MeasuredStar> {
        let CandidateProbe {
            cx,
            cy,
            r_bg,
            max_r,
            seeded,
        } = probe;
        let min_prom = if seeded {
            3.5 * self.noise
        } else {
            5.0 * self.noise
        };
        let ring = self.sample_ring_luma(cx, cy, r_bg);
        let plane = fit_ring_plane(&ring, r_bg as f32, self.noise)?;
        let peak_ex = prof[0] - plane.b0;
        if peak_ex < min_prom {
            return None;
        }

        let r_half = (r_bg / 2).max(1);
        let ring_half = self.sample_ring_luma(cx, cy, r_half);

        // Azimuthal plane-fit consistency, flat-shelf veto, negative-outlier veto,
        // and ridge veto (rejects step edges, 90-degree bright corners, and ridges).
        let rf = r_bg as f32;
        let mut res = [None; 8];
        let mut abs_res = [0.0f32; 8];
        let mut n_valid = 0usize;
        let mut neg_outliers = 0usize;
        let mut flat_peak_rays = 0usize;
        let neg_lim = -(0.24 * peak_ex + 3.0 * self.noise);
        let shelf_tol = 0.14 * peak_ex + 3.0 * self.noise;
        for (d, (&sample, &[ux, uy])) in ring.iter().zip(&DIRS_8).enumerate() {
            if let Some(v) = sample {
                let r = v - plane.at(ux * rf, uy * rf);
                res[d] = Some(r);
                abs_res[n_valid] = r.abs();
                n_valid += 1;
                if r < neg_lim {
                    neg_outliers += 1;
                }
                if let Some(vh) = ring_half[d]
                    && (vh - prof[0]).abs() <= shelf_tol
                    && (v - prof[0]).abs() <= shelf_tol
                {
                    flat_peak_rays += 1;
                }
            }
        }
        if n_valid < 4 || neg_outliers >= 2 || flat_peak_rays >= 2 {
            return None;
        }
        abs_res[..n_valid].sort_unstable_by(f32::total_cmp);
        let q75_idx = ((n_valid * 3) / 4).saturating_sub(1);
        if abs_res[q75_idx] > 0.24 * peak_ex + 2.5 * self.noise {
            return None;
        }
        let ridge_lim = 0.40 * peak_ex + 2.5 * self.noise;
        for k in 0..4 {
            if let (Some(a), Some(b)) = (res[2 * k], res[2 * k + 1])
                && a > ridge_lim
                && b > ridge_lim
            {
                return None;
            }
        }

        // Inner cliff & continuity guard at r = 1.
        let mut core_pos = 0usize;
        let core_thresh = (0.025 * peak_ex).max(1.5 * self.noise);
        let cliff_floor = -(0.25 * peak_ex + 3.5 * self.noise);
        for &[ux, uy] in &DIRS_8[..4] {
            if let Some(v) = self.sample_luma(cx + ux, cy + uy) {
                let ex = v - plane.at(ux, uy);
                if ex < cliff_floor {
                    return None;
                }
                if ex >= core_thresh {
                    core_pos += 1;
                }
            }
        }
        if !seeded && core_pos < 2 {
            return None;
        }

        // Compactness vs extended diffuse nebula checks.
        let falloff = (prof[0] - prof[r_half]) / peak_ex;
        if !seeded && falloff < 0.45 {
            return None;
        }

        if r_bg + 2 <= max_r {
            let r_out = (r_bg + 3).min(max_r);
            let outer_drop = (prof[r_bg] - prof[r_out]).max(0.0);
            let r_bg_f = r_bg as f32;
            let r_out_f = r_out as f32;
            let dome_pred = (r_bg_f * r_bg_f / (r_out_f * r_out_f - r_bg_f * r_bg_f)) * outer_drop;
            let compact_ex = peak_ex - dome_pred;
            if !seeded && (compact_ex < 0.45 * peak_ex || compact_ex < min_prom) {
                return None;
            }
        }

        // Half-maximum radius estimate for PSF sigma.
        let half_target = 0.5 * peak_ex;
        let mut r_50 = r_bg as f32;
        let mut prev_ex = peak_ex;
        for (r, &val) in prof.iter().enumerate().take(r_bg + 1).skip(1) {
            let cur_ex = val - plane.b0;
            if cur_ex <= half_target {
                let span = (prev_ex - cur_ex).max(1e-12);
                let frac = ((prev_ex - half_target) / span).clamp(0.0, 1.0);
                r_50 = (r - 1) as f32 + frac;
                break;
            }
            prev_ex = cur_ex;
        }

        let max_r50 = if seeded { MAX_SEEDED_R50 } else { MAX_AUTO_R50 };
        if r_50 > max_r50 {
            return None;
        }
        let sigma = (r_50 / HWHM_PER_SIGMA).clamp(0.6, 5.5);

        Some(MeasuredStar {
            cx,
            cy,
            r_bg,
            max_r,
            sigma,
            peak_ex,
            plane,
        })
    }
}

pub(super) fn sample_ring_luma(
    luma: &[f32],
    w: usize,
    h: usize,
    cx: f32,
    cy: f32,
    r: usize,
) -> [Option<f32>; 8] {
    let rf = r as f32;
    std::array::from_fn(|d| {
        let [ux, uy] = DIRS_8[d];
        sample_luma_in_bounds(luma, w, h, cx + ux * rf, cy + uy * rf)
    })
}

pub(super) fn fit_ring_plane(ring: &[Option<f32>; 8], r: f32, noise: f32) -> Option<Plane2D> {
    let mut xs = [0.0f32; 8];
    let mut ys = [0.0f32; 8];
    let mut vs = [0.0f32; 8];
    let mut n = 0usize;
    for (&sample, &[ux, uy]) in ring.iter().zip(&DIRS_8) {
        if let Some(v) = sample {
            xs[n] = ux * r;
            ys[n] = uy * r;
            vs[n] = v;
            n += 1;
        }
    }
    if n < 4 {
        return None;
    }

    // Robust initial plane from opposite-pair centers and zero-cross-term slopes.
    let mut centers = [0.0f32; 4];
    let mut nc = 0usize;
    for k in 0..4 {
        if let (Some(a), Some(b)) = (ring[2 * k], ring[2 * k + 1]) {
            centers[nc] = 0.5 * (a + b);
            nc += 1;
        }
    }
    let b0 = if nc > 0 {
        median_slice(&mut centers[..nc])
    } else {
        let mut tmp = vs;
        median_slice(&mut tmp[..n])
    };

    let mut gxs = [0.0f32; 3];
    let mut ngx = 0usize;
    for (a, b, span) in [
        (0, 1, 2.0 * r),
        (4, 6, 2.0 * FRAC_1_SQRT_2 * r),
        (7, 5, 2.0 * FRAC_1_SQRT_2 * r),
    ] {
        if let (Some(va), Some(vb)) = (ring[a], ring[b]) {
            gxs[ngx] = (va - vb) / span;
            ngx += 1;
        }
    }
    let gx = if ngx > 0 {
        median_slice(&mut gxs[..ngx])
    } else {
        0.0
    };

    let mut gys = [0.0f32; 3];
    let mut ngy = 0usize;
    for (a, b, span) in [
        (2, 3, 2.0 * r),
        (4, 7, 2.0 * FRAC_1_SQRT_2 * r),
        (6, 5, 2.0 * FRAC_1_SQRT_2 * r),
    ] {
        if let (Some(va), Some(vb)) = (ring[a], ring[b]) {
            gys[ngy] = (va - vb) / span;
            ngy += 1;
        }
    }
    let gy = if ngy > 0 {
        median_slice(&mut gys[..ngy])
    } else {
        0.0
    };

    let init = Plane2D { b0, gx, gy };

    // Refine with ordinary least squares on inliers (rejecting up to 2 neighbor outliers).
    let mut errs = [0.0f32; 8];
    for i in 0..n {
        errs[i] = (vs[i] - init.at(xs[i], ys[i])).abs();
    }
    let mut sorted_errs = errs;
    let mad = median_slice(&mut sorted_errs[..n]);
    let cutoff = (2.5 * mad).max(3.0 * noise);

    let mut mx = 0.0f64;
    let mut my = 0.0f64;
    let mut mz = 0.0f64;
    let mut inliers = [false; 8];
    let mut m = 0usize;
    for i in 0..n {
        if errs[i] <= cutoff {
            inliers[i] = true;
            mx += f64::from(xs[i]);
            my += f64::from(ys[i]);
            mz += f64::from(vs[i]);
            m += 1;
        }
    }
    let min_inliers = n.saturating_sub(2).max(4);
    if m < min_inliers {
        return Some(init);
    }

    let inv_m = 1.0 / m as f64;
    mx *= inv_m;
    my *= inv_m;
    mz *= inv_m;

    let (mut sxx, mut sxy, mut syy, mut sxz, mut syz) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        if !inliers[i] {
            continue;
        }
        let dx = f64::from(xs[i]) - mx;
        let dy = f64::from(ys[i]) - my;
        let dz = f64::from(vs[i]) - mz;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
        sxz += dx * dz;
        syz += dy * dz;
    }
    let det = sxx * syy - sxy * sxy;
    if det <= 1e-10 {
        return Some(init);
    }
    let fgx = (sxz * syy - syz * sxy) / det;
    let fgy = (syz * sxx - sxz * sxy) / det;
    let fb0 = mz - fgx * mx - fgy * my;
    if !(fb0.is_finite() && fgx.is_finite() && fgy.is_finite()) {
        return Some(init);
    }
    Some(Plane2D {
        b0: fb0 as f32,
        gx: fgx as f32,
        gy: fgy as f32,
    })
}
