//! Depth sampling, separable edge-aware filters, and Develop local-adjustment
//! color mapping helpers shared by the atmosphere engine and preview renderer.

use super::settings::Point;
use rawr_color::{SRGB_TO_REC2020, srgb_to_linear};
use rawr_core::{LocalAdjustments, RelightDepth};
use std::sync::atomic::{AtomicBool, Ordering};

pub(super) type Rgb = [f32; 3];

#[derive(Clone, Copy)]
pub(super) struct ColorTransfer {
    pub(super) temperature: f32,
    pub(super) tint: f32,
    pub(super) sat_boost: f32,
    pub(super) veil_ev: f32,
    pub(super) tinted: bool,
}

#[inline]
pub(super) fn luma2020([r, g, b]: Rgb) -> f32 {
    0.2627 * r + 0.6780 * g + 0.0593 * b
}

#[inline]
pub(super) fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let span = edge1 - edge0;
    if span.abs() <= 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Bilinearly sample nearness in `[0.0, 1.0]` (`1.0` = near, `0.0` = far) from a `RelightDepth`.
pub(super) fn sample_relight_near(depth: &RelightDepth, uv: Point) -> f32 {
    let [w, h] = depth.size();
    let (w, h) = (w as usize, h as usize);
    let pixels = depth.pixels();
    if w == 0 || h == 0 || pixels.len() < w * h {
        return 0.5;
    }
    let fx = (uv[0].clamp(0.0, 1.0) * (w.saturating_sub(1)) as f32).clamp(0.0, (w - 1) as f32);
    let fy = (uv[1].clamp(0.0, 1.0) * (h.saturating_sub(1)) as f32).clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let s = |x: usize, y: usize| f32::from(pixels[y * w + x]) / 255.0;
    let top = s(x0, y0) + (s(x1, y0) - s(x0, y0)) * tx;
    let bot = s(x0, y1) + (s(x1, y1) - s(x0, y1)) * tx;
    (top + (bot - top) * ty).clamp(0.0, 1.0)
}

/// Sample relative distance (`0.0` = near, `1.0` = far) from a `RelightDepth`.
pub(super) fn sample_relight_distance(depth: &RelightDepth, uv: Point) -> f32 {
    (1.0 - sample_relight_near(depth, uv)).clamp(0.0, 0.96)
}

#[inline]
pub(super) fn sample_grid_bilinear(grid: &[f32], w: usize, h: usize, uv: Point) -> f32 {
    let fx = (uv[0].clamp(0.0, 1.0) * (w.saturating_sub(1)) as f32).clamp(0.0, (w - 1) as f32);
    let fy = (uv[1].clamp(0.0, 1.0) * (h.saturating_sub(1)) as f32).clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let r0 = y0 * w;
    let r1 = y1 * w;
    let top = grid[r0 + x0] + (grid[r0 + x1] - grid[r0 + x0]) * tx;
    let bot = grid[r1 + x0] + (grid[r1 + x1] - grid[r1 + x0]) * tx;
    top + (bot - top) * ty
}

/// Separable O(W*H) box blur using running sums.
pub(super) fn box_blur(
    src: &[f32],
    w: usize,
    h: usize,
    radius: usize,
    cancel: &AtomicBool,
) -> Option<Vec<f32>> {
    if radius == 0 || w == 0 || h == 0 || src.len() != w * h {
        return Some(src.to_vec());
    }
    let r = radius.min(w.max(h));
    let inv = 1.0 / (2 * r + 1) as f32;
    let mut horiz = vec![0.0f32; w * h];
    for y in 0..h {
        if y & 31 == 0 && cancel.load(Ordering::Acquire) {
            return None;
        }
        let row = &src[y * w..(y + 1) * w];
        let dst = &mut horiz[y * w..(y + 1) * w];
        let mut acc = row[0] * (r + 1) as f32;
        let init_end = r.min(w - 1);
        for &v in &row[1..=init_end] {
            acc += v;
        }
        if r >= w {
            acc += row[w - 1] * (r + 1 - w) as f32;
        }
        for (x, pixel) in dst.iter_mut().enumerate() {
            *pixel = acc * inv;
            let add_idx = (x + r + 1).min(w - 1);
            let sub_idx = x.saturating_sub(r);
            acc += row[add_idx] - row[sub_idx];
        }
    }
    let mut out = vec![0.0f32; w * h];
    for x in 0..w {
        if x & 63 == 0 && cancel.load(Ordering::Acquire) {
            return None;
        }
        let mut acc = horiz[x] * (r + 1) as f32;
        let init_end = r.min(h - 1);
        for y in 1..=init_end {
            acc += horiz[y * w + x];
        }
        if r >= h {
            acc += horiz[(h - 1) * w + x] * (r + 1 - h) as f32;
        }
        for y in 0..h {
            out[y * w + x] = acc * inv;
            let add_y = (y + r + 1).min(h - 1);
            let sub_y = y.saturating_sub(r);
            acc += horiz[add_y * w + x] - horiz[sub_y * w + x];
        }
    }
    Some(out)
}

/// 3-pass separable box approximation of a Gaussian blur.
pub(super) fn gaussian3(
    src: &[f32],
    w: usize,
    h: usize,
    radius: usize,
    cancel: &AtomicBool,
) -> Option<Vec<f32>> {
    if radius == 0 {
        return Some(src.to_vec());
    }
    let r = ((radius as f32) * 0.58).round().max(1.0) as usize;
    let p1 = box_blur(src, w, h, r, cancel)?;
    let p2 = box_blur(&p1, w, h, r, cancel)?;
    box_blur(&p2, w, h, r, cancel)
}

/// Fast single-channel edge-preserving guided filter so depth boundaries snap cleanly
/// to luminance silhouettes without haloing near subjects.
pub(super) fn guided_filter_1ch(
    guide: &[f32],
    src: &[f32],
    w: usize,
    h: usize,
    radius: usize,
    eps: f32,
    cancel: &AtomicBool,
) -> Option<Vec<f32>> {
    let mean_i = box_blur(guide, w, h, radius, cancel)?;
    let mean_p = box_blur(src, w, h, radius, cancel)?;
    let ii: Vec<f32> = guide.iter().map(|&v| v * v).collect();
    let ip: Vec<f32> = guide.iter().zip(src).map(|(&g, &p)| g * p).collect();
    let mean_ii = box_blur(&ii, w, h, radius, cancel)?;
    let mean_ip = box_blur(&ip, w, h, radius, cancel)?;

    let mut a = vec![0.0f32; w * h];
    let mut b = vec![0.0f32; w * h];
    for (i, (dst_a, dst_b)) in a.iter_mut().zip(&mut b).enumerate() {
        let var_i = (mean_ii[i] - mean_i[i] * mean_i[i]).max(0.0);
        let cov_ip = mean_ip[i] - mean_i[i] * mean_p[i];
        let coeff = cov_ip / (var_i + eps);
        *dst_a = coeff;
        *dst_b = mean_p[i] - coeff * mean_i[i];
    }
    let mean_a = box_blur(&a, w, h, radius, cancel)?;
    let mean_b = box_blur(&b, w, h, radius, cancel)?;
    Some(
        guide
            .iter()
            .enumerate()
            .map(|(i, &g)| (mean_a[i] * g + mean_b[i]).clamp(0.0, 1.0))
            .collect(),
    )
}

/// Closed-form inverse of `apply_wb_shift` in `shaders/develop.wgsl` so neutral
/// atmospheric airlight can be tinted to any user-chosen color via standard local controls.
pub(super) fn solve_color_transfer(color: [u8; 3], strength_pct: f32) -> ColorTransfer {
    let strength = (strength_pct / 100.0).clamp(0.0, 1.0);
    let lin = SRGB_TO_REC2020.mul_vec(color.map(|c| srgb_to_linear(f32::from(c) / 255.0)));
    let target_luma = luma2020(lin).clamp(0.08, 1.0);
    let veil_ev = ((target_luma / 0.55).log2() * 0.42).clamp(-0.65, 0.55);

    let [lr, lg, lb] = lin.map(|v| v.max(0.025).log2());
    let mut temperature = ((lr - lb) / 0.013) * strength;
    let mut tint = ((0.5 * (lr + lb) - lg) / 0.0055) * strength;
    let peak = temperature.abs().max(tint.abs());
    let mut sat_boost = 0.0f32;
    if peak > 100.0 {
        let s = 100.0 / peak;
        temperature *= s;
        tint *= s;
        sat_boost = ((peak / 100.0 - 1.0) * 65.0).clamp(0.0, 85.0);
    }
    let tinted = temperature.abs() >= 2.5 || tint.abs() >= 2.5;
    ColorTransfer {
        temperature,
        tint,
        sat_boost,
        veil_ev,
        tinted,
    }
}

pub(super) fn solve_glow_color(color: [u8; 3], strength_pct: f32) -> ColorTransfer {
    let eff_strength = strength_pct.max(35.0);
    let eff_color = if strength_pct < 5.0 {
        [252, 206, 138]
    } else {
        color
    };
    solve_color_transfer(eff_color, eff_strength)
}

pub(super) fn is_color_tinted(color: [u8; 3], strength_pct: f32) -> bool {
    solve_color_transfer(color, strength_pct).tinted
}

pub(super) fn fog_veil_adjustments(
    density: f32,
    aerial: f32,
    color: ColorTransfer,
) -> LocalAdjustments {
    let veil = density.max(aerial * 0.65);
    let persp = aerial.max(density * 0.45);
    LocalAdjustments {
        exposure: (color.veil_ev * (0.45 + 0.55 * density)).clamp(-0.75, 0.65),
        dehaze: -(48.0 + 52.0 * veil).clamp(0.0, 100.0),
        contrast: -(16.0 + 38.0 * persp).clamp(0.0, 100.0),
        shadows: (14.0 + 32.0 * veil).clamp(0.0, 100.0),
        blacks: (12.0 + 30.0 * veil).clamp(0.0, 100.0),
        saturation: -(18.0 + 44.0 * persp).clamp(0.0, 100.0),
        clarity: -(14.0 + 36.0 * persp).clamp(0.0, 100.0),
        texture: -(10.0 + 26.0 * persp).clamp(0.0, 100.0),
        ..Default::default()
    }
}

pub(super) fn fog_tint_adjustments(color: ColorTransfer) -> LocalAdjustments {
    LocalAdjustments {
        temperature: color.temperature.clamp(-100.0, 100.0),
        tint: color.tint.clamp(-100.0, 100.0),
        saturation: color.sat_boost.clamp(0.0, 100.0),
        ..Default::default()
    }
}

pub(super) fn sunset_glow_adjustments(amount: f32, color: ColorTransfer) -> LocalAdjustments {
    LocalAdjustments {
        exposure: (0.32 + 0.68 * amount).clamp(-4.0, 4.0),
        dehaze: -(12.0 + 22.0 * amount).clamp(0.0, 100.0),
        highlights: (14.0 + 20.0 * amount).clamp(-100.0, 100.0),
        curve_midtone: (16.0 + 26.0 * amount).clamp(-100.0, 100.0),
        clarity: -(14.0 + 22.0 * amount).clamp(0.0, 100.0),
        temperature: color.temperature.clamp(-100.0, 100.0),
        tint: color.tint.clamp(-100.0, 100.0),
        saturation: (18.0 * amount + color.sat_boost * 0.65).clamp(-100.0, 100.0),
        ..Default::default()
    }
}

pub(super) fn diffusion_adjustments(amount: f32, color: ColorTransfer) -> LocalAdjustments {
    LocalAdjustments {
        exposure: (0.30 + 0.60 * amount).clamp(-4.0, 4.0),
        dehaze: -(24.0 + 38.0 * amount).clamp(0.0, 100.0),
        clarity: -(28.0 + 40.0 * amount).clamp(0.0, 100.0),
        texture: -(18.0 + 30.0 * amount).clamp(0.0, 100.0),
        highlights: (10.0 + 18.0 * amount).clamp(-100.0, 100.0),
        curve_midtone: (12.0 + 22.0 * amount).clamp(-100.0, 100.0),
        temperature: (color.temperature * 0.5).clamp(-100.0, 100.0),
        tint: (color.tint * 0.5).clamp(-100.0, 100.0),
        ..Default::default()
    }
}

pub(super) fn volumetric_rays_adjustments(amount: f32, color: ColorTransfer) -> LocalAdjustments {
    LocalAdjustments {
        exposure: (0.62 + 0.92 * amount).clamp(-4.0, 4.0),
        dehaze: -(20.0 + 28.0 * amount).clamp(0.0, 100.0),
        shadows: (22.0 + 30.0 * amount).clamp(-100.0, 100.0),
        highlights: (14.0 + 18.0 * amount).clamp(-100.0, 100.0),
        curve_midtone: (20.0 + 28.0 * amount).clamp(-100.0, 100.0),
        clarity: -(12.0 + 18.0 * amount).clamp(0.0, 100.0),
        temperature: (color.temperature * 0.85).clamp(-100.0, 100.0),
        tint: (color.tint * 0.85).clamp(-100.0, 100.0),
        saturation: (16.0 * amount + color.sat_boost * 0.55).clamp(-100.0, 100.0),
        ..Default::default()
    }
}
