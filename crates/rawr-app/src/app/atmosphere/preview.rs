//! Develop-consistent CPU preview renderer for Depth-Aware Atmosphere.
//!
//! Mirrors `apply_local_masks` from `shaders/develop.wgsl` directly on the exact
//! `Vec<LocalMask>` layers that Apply commits, keeping interactive preview aligned
//! with the final Develop render without any schema or shader changes.

use super::super::types::MAX_LOCAL_MASKS;
use super::engine::{AlignedDepth, AtmosphereFields, Frame};
use super::filters::{Rgb, luma2020, smoothstep};
use super::settings::{Settings, View};
use egui::{Color32, ColorImage};
use rawr_color::{REC2020_TO_SRGB, linear_to_srgb};
use rawr_core::{LocalAdjustments, LocalMask, MaskCombineOp, SubMask, mask_index};
use rayon::prelude::*;
use std::f32::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};

/// Render the active preview mode (`Original`, `Atmosphere`, `DepthMap`, `EffectMask`).
pub(super) fn render_preview(
    frame: &Frame,
    depth: &AlignedDepth,
    settings: &Settings,
    high_quality: bool,
    cancel: &AtomicBool,
) -> Option<ColorImage> {
    match settings.view {
        View::Original => render_original(frame, cancel),
        View::DepthMap => render_depth_map(depth, settings.fog_start_depth, cancel),
        View::Atmosphere => {
            let (masks, _fields) = frame.build_masks(depth, settings, high_quality, cancel)?;
            render_local_masks(frame, &masks, cancel)
        }
        View::EffectMask => {
            let fields = frame.synthesize_fields(depth, settings, high_quality, cancel)?;
            render_effect_mask(frame, &fields, settings, cancel)
        }
    }
}

/// Evaluate a slice of Develop `LocalMask`s on `frame` using the same Rec.2020
/// white-balance, exposure, negative-dehaze airlight, multi-scale tone/detail,
/// and OKLab color math as `shaders/develop.wgsl`.
pub(super) fn render_local_masks(
    frame: &Frame,
    masks: &[LocalMask],
    cancel: &AtomicBool,
) -> Option<ColorImage> {
    let lut = srgb_lut();
    let count = masks.len().min(MAX_LOCAL_MASKS);
    let links = resolve_links(&masks[..count]);
    let mut pixels = vec![Color32::BLACK; frame.rgb.len()];
    let cancelled = AtomicBool::new(false);

    pixels
        .par_chunks_exact_mut(frame.width)
        .enumerate()
        .for_each(|(y, out_row)| {
            if cancel.load(Ordering::Acquire) {
                cancelled.store(true, Ordering::Release);
                return;
            }
            let row_base = y * frame.width;
            for (x, dst) in out_row.iter_mut().enumerate() {
                let idx = row_base + x;
                let mut c = frame.rgb[idx];
                let mut coverage = [0.0f32; MAX_LOCAL_MASKS];

                for m in 0..count {
                    let mask = &masks[m];
                    if !mask.enabled || mask.sub_masks.is_empty() {
                        continue;
                    }
                    let mut acc = 0.0f32;
                    let mut has_any = false;
                    for (s_idx, sub) in mask.sub_masks.iter().enumerate() {
                        let raw_val = match sub {
                            SubMask::Linked { .. } => {
                                let Some(src) = links[m].get(s_idx).copied().flatten() else {
                                    has_any = false;
                                    break;
                                };
                                coverage[src]
                            }
                            SubMask::Raster {
                                width,
                                height,
                                alpha_r8,
                                ..
                            } => sample_raster_alpha(
                                *width as usize,
                                *height as usize,
                                alpha_r8,
                                x,
                                y,
                                frame.width,
                                frame.height,
                            ),
                            _ => continue,
                        };
                        let val = if mask.is_submask_inverted(s_idx) {
                            1.0 - raw_val
                        } else {
                            raw_val
                        };
                        let op = sub.op();
                        if !has_any {
                            acc = if op == MaskCombineOp::Subtract {
                                0.0
                            } else {
                                val
                            };
                            has_any = true;
                        } else {
                            acc = match op {
                                MaskCombineOp::Add => (acc + val - acc * val).clamp(0.0, 1.0),
                                MaskCombineOp::Subtract => (acc * (1.0 - val)).clamp(0.0, 1.0),
                                MaskCombineOp::Intersect => (acc * val).clamp(0.0, 1.0),
                            };
                        }
                    }
                    if !has_any {
                        continue;
                    }
                    if mask.inverted {
                        acc = 1.0 - acc;
                    }
                    let alpha = (acc * mask.opacity).clamp(0.0, 1.0);
                    coverage[m] = alpha;
                    if alpha <= 1e-4 {
                        continue;
                    }
                    let local = apply_local_adjustments(
                        c,
                        &mask.adjustments,
                        frame.fine_base[idx],
                        frame.mid_base[idx],
                        frame.dark_veil[idx],
                    );
                    c = [
                        c[0] + (local[0] - c[0]) * alpha,
                        c[1] + (local[1] - c[1]) * alpha,
                        c[2] + (local[2] - c[2]) * alpha,
                    ];
                }
                *dst = rec2020_to_color32(c, &lut);
            }
        });
    if cancelled.load(Ordering::Acquire) || cancel.load(Ordering::Acquire) {
        return None;
    }
    Some(ColorImage::new([frame.width, frame.height], pixels))
}

fn render_original(frame: &Frame, cancel: &AtomicBool) -> Option<ColorImage> {
    let lut = srgb_lut();
    let mut pixels = Vec::with_capacity(frame.rgb.len());
    for (y, row) in frame.rgb.chunks_exact(frame.width).enumerate() {
        if y & 31 == 0 && cancel.load(Ordering::Acquire) {
            return None;
        }
        for &c in row {
            pixels.push(rec2020_to_color32(c, &lut));
        }
    }
    Some(ColorImage::new([frame.width, frame.height], pixels))
}

/// Visualize the AI depth map (warm amber = near foreground, deep blue = far sky)
/// with a crisp glowing contour marking the active Fog Start depth plane.
fn render_depth_map(
    depth: &AlignedDepth,
    fog_start_depth: f32,
    cancel: &AtomicBool,
) -> Option<ColorImage> {
    let mut pixels = Vec::with_capacity(depth.near.len());
    let d_start = fog_start_depth.clamp(0.0, 0.96);
    for (y, row) in depth.near.chunks_exact(depth.width).enumerate() {
        if y & 31 == 0 && cancel.load(Ordering::Acquire) {
            return None;
        }
        for &near in row {
            let d = (1.0 - near).clamp(0.0, 1.0);
            let mut rgb = depth_palette(near);
            // Highlight pixels beyond the fog-start plane subtly cooler and draw a crisp seam.
            let dist_from_seam = (d - d_start).abs();
            let seam = 1.0 - smoothstep(0.004, 0.018, dist_from_seam);
            if d >= d_start {
                rgb[0] *= 0.86;
                rgb[1] = (rgb[1] * 0.94 + 0.06).min(1.0);
                rgb[2] = (rgb[2] * 0.92 + 0.14).min(1.0);
            }
            if seam > 0.01 {
                let line = [0.22, 0.94, 0.96];
                for i in 0..3 {
                    rgb[i] += (line[i] - rgb[i]) * seam * 0.88;
                }
            }
            pixels.push(Color32::from_rgb(
                (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            ));
        }
    }
    Some(ColorImage::new([depth.width, depth.height], pixels))
}

/// Overlay fog (cyan), rays/sunset glow (amber), and diffusion (violet-white)
/// on the photo so photographers can verify near-subject protection at a glance.
fn render_effect_mask(
    frame: &Frame,
    fields: &AtmosphereFields,
    settings: &Settings,
    cancel: &AtomicBool,
) -> Option<ColorImage> {
    let lut = srgb_lut();
    let fog_s = (settings.density / 100.0)
        .max((settings.aerial_perspective / 100.0) * 0.75)
        .clamp(0.0, 1.0);
    let glow_s = (settings.sunset_glow / 100.0).clamp(0.0, 1.0);
    let diff_s = (settings.diffusion / 100.0).clamp(0.0, 1.0);
    let ray_s = (settings.rays_intensity / 100.0).clamp(0.0, 1.0);

    let mut pixels = Vec::with_capacity(frame.rgb.len());
    for (y, row) in frame.rgb.chunks_exact(frame.width).enumerate() {
        if y & 31 == 0 && cancel.load(Ordering::Acquire) {
            return None;
        }
        let row_base = y * frame.width;
        for (x, &rgb) in row.iter().enumerate() {
            let idx = row_base + x;
            let mut out = [rgb[0] * 0.78, rgb[1] * 0.78, rgb[2] * 0.78];
            let fog_w = (fields.fog[idx] * fog_s).clamp(0.0, 1.0);
            let light_w = (fields.rays[idx] * ray_s)
                .max(fields.glow[idx] * glow_s)
                .clamp(0.0, 1.0);
            let diff_w = (fields.diffusion[idx] * diff_s).clamp(0.0, 1.0);

            if fog_w > 1e-3 {
                let tint = [0.10, 0.66, 0.94];
                for i in 0..3 {
                    out[i] += (tint[i] - out[i]) * fog_w * 0.52;
                }
            }
            if diff_w > 1e-3 {
                let tint = [0.76, 0.64, 0.98];
                for i in 0..3 {
                    out[i] += (tint[i] - out[i]) * diff_w * 0.42;
                }
            }
            if light_w > 1e-3 {
                let tint = [1.0, 0.68, 0.14];
                for i in 0..3 {
                    out[i] += (tint[i] - out[i]) * light_w * 0.58;
                }
            }
            pixels.push(rec2020_to_color32(out, &lut));
        }
    }
    Some(ColorImage::new([frame.width, frame.height], pixels))
}

fn depth_palette(near: f32) -> [f32; 3] {
    let t = near.clamp(0.0, 1.0);
    // Deep indigo (far) -> slate teal (mid) -> warm copper-gold (near foreground)
    if t < 0.5 {
        let k = t * 2.0;
        [
            0.09 + (0.20 - 0.09) * k,
            0.13 + (0.46 - 0.13) * k,
            0.28 + (0.54 - 0.28) * k,
        ]
    } else {
        let k = (t - 0.5) * 2.0;
        [
            0.20 + (0.95 - 0.20) * k,
            0.46 + (0.68 - 0.46) * k,
            0.54 + (0.30 - 0.54) * k,
        ]
    }
}

fn resolve_links(masks: &[LocalMask]) -> Vec<Vec<Option<usize>>> {
    masks
        .iter()
        .enumerate()
        .map(|(m_idx, mask)| {
            mask.sub_masks
                .iter()
                .map(|sub| match sub {
                    SubMask::Linked { mask_id, .. } => {
                        mask_index(masks, mask_id).filter(|&src| src < m_idx && masks[src].enabled)
                    }
                    _ => None,
                })
                .collect()
        })
        .collect()
}

#[inline]
fn sample_raster_alpha(
    mw: usize,
    mh: usize,
    alpha_r8: &[u8],
    x: usize,
    y: usize,
    fw: usize,
    fh: usize,
) -> f32 {
    if mw == 0 || mh == 0 || alpha_r8.len() < mw * mh {
        return 0.0;
    }
    if mw == fw && mh == fh {
        return f32::from(alpha_r8[y * mw + x]) / 255.0;
    }
    let sx = ((x as f32 + 0.5) / fw as f32 * mw as f32 - 0.5).clamp(0.0, (mw - 1) as f32);
    let sy = ((y as f32 + 0.5) / fh as f32 * mh as f32 - 0.5).clamp(0.0, (mh - 1) as f32);
    let x0 = sx.floor() as usize;
    let y0 = sy.floor() as usize;
    let x1 = (x0 + 1).min(mw - 1);
    let y1 = (y0 + 1).min(mh - 1);
    let tx = sx - x0 as f32;
    let ty = sy - y0 as f32;
    let s = |px: usize, py: usize| f32::from(alpha_r8[py * mw + px]) / 255.0;
    let top = s(x0, y0) + (s(x1, y0) - s(x0, y0)) * tx;
    let bot = s(x0, y1) + (s(x1, y1) - s(x0, y1)) * tx;
    top + (bot - top) * ty
}

#[inline]
fn apply_wb_shift(c: Rgb, temp: f32, tint: f32) -> Rgb {
    if temp.abs() < 1e-4 && tint.abs() < 1e-4 {
        return c;
    }
    let t = temp * 0.0065;
    let g = tint * 0.0055;
    let mult = [
        (t + g * 0.45).exp2(),
        (-g * 0.55).exp2(),
        (-t + g * 0.45).exp2(),
    ];
    let inv = 1.0 / luma2020(mult).max(1e-4);
    [
        c[0] * mult[0] * inv,
        c[1] * mult[1] * inv,
        c[2] * mult[2] * inv,
    ]
}

#[inline]
fn cbrt_signed(x: f32) -> f32 {
    if x.abs() <= 1e-12 { 0.0 } else { x.cbrt() }
}

#[inline]
fn rec2020_to_oklab([r, g, b]: Rgb) -> Rgb {
    let l = 0.616_759_7 * r + 0.360_188 * g + 0.023_052_3 * b;
    let m = 0.265_131_6 * r + 0.635_851_6 * g + 0.099_016_8 * b;
    let s = 0.100_127_9 * r + 0.203_878_4 * g + 0.695_993_7 * b;
    let l_ = cbrt_signed(l);
    let m_ = cbrt_signed(m);
    let s_ = cbrt_signed(s);
    [
        0.210_454_26 * l_ + 0.793_617_8 * m_ - 0.004_072_047 * s_,
        1.977_998_5 * l_ - 2.428_592_2 * m_ + 0.450_593_7 * s_,
        0.025_904_037 * l_ + 0.782_771_77 * m_ - 0.808_675_77 * s_,
    ]
}

#[inline]
fn oklab_to_rec2020([l, a, b]: Rgb) -> Rgb {
    let l_ = l + 0.396_337_78 * a + 0.215_803_76 * b;
    let m_ = l - 0.105_561_35 * a - 0.063_854_17 * b;
    let s_ = l - 0.089_484_18 * a - 1.291_485_5 * b;
    let lc = l_ * l_ * l_;
    let mc = m_ * m_ * m_;
    let sc = s_ * s_ * s_;
    [
        2.094_274_8 * lc - 1.163_689_2 * mc + 0.069_414_4 * sc,
        -0.855_986_2 * lc + 2.104_673_8 * mc - 0.248_687_6 * sc,
        -0.050_773_1 * lc - 0.449_439_1 * mc + 1.500_212_2 * sc,
    ]
}

/// Exact CPU mirror of `apply_local_masks` per-mask grading in `shaders/develop.wgsl`.
pub(super) fn apply_local_adjustments(
    c: Rgb,
    adj: &LocalAdjustments,
    fine_base: f32,
    mid_base: f32,
    dark_veil_base: f32,
) -> Rgb {
    let mut local = apply_wb_shift(
        [c[0].max(0.0), c[1].max(0.0), c[2].max(0.0)],
        adj.temperature,
        adj.tint,
    );
    let exp_mult = adj.exposure.exp2();
    local = [
        local[0] * exp_mult,
        local[1] * exp_mult,
        local[2] * exp_mult,
    ];

    // Local Dark-Channel Dehaze / Atmospheric Airlight Veil
    let local_dehaze = adj.dehaze * 0.01;
    if local_dehaze.abs() > 1e-4 {
        let dark_veil = (dark_veil_base * exp_mult).clamp(0.0, 0.85);
        let t = (1.0 - local_dehaze * 0.72 * dark_veil).clamp(0.25, 1.85);
        const ATMO: f32 = 0.92;
        if local_dehaze > 0.0 {
            local = [
                ((local[0] - ATMO * (1.0 - t)) / t).max(0.0),
                ((local[1] - ATMO * (1.0 - t)) / t).max(0.0),
                ((local[2] - ATMO * (1.0 - t)) / t).max(0.0),
            ];
        } else {
            let mix_w = (-local_dehaze * 0.45).clamp(0.0, 0.65);
            let air = ATMO * 0.65;
            local = [
                local[0] + (air - local[0]) * mix_w,
                local[1] + (air - local[1]) * mix_w,
                local[2] + (air - local[2]) * mix_w,
            ];
        }
    }

    let ly = luma2020(local).max(1e-6);
    let ev = (ly / 0.18).log2();
    let sh_w = 1.0 - smoothstep(-3.5, 0.5, ev);
    let hi_w = smoothstep(-0.5, 3.0, ev);
    let blk_w = 1.0 - smoothstep(-5.2, -1.0, ev);
    let wht_w = smoothstep(0.6, 3.6, ev);

    let local_detail = (ly.log2() - (mid_base + adj.exposure)).clamp(-2.0, 2.0);
    let fine_hp = (ly.log2() - (fine_base + adj.exposure)).clamp(-1.8, 1.8);
    let mid_hp = (fine_base - mid_base).clamp(-2.2, 2.2);
    let local_sharp = adj.sharpen + adj.sharpness;

    let edge_mag = fine_hp.abs() + 0.65 * mid_hp.abs();
    let edge_protect = 1.0 - smoothstep(0.45, 1.30, edge_mag);
    let tex_delta_ev = if adj.texture < -1e-3 {
        let t_neg = (-adj.texture * 0.01).clamp(0.0, 1.0) * edge_protect;
        -(fine_hp * (0.76 * t_neg) + mid_hp * (0.36 * t_neg))
    } else if adj.texture > 1e-3 {
        (adj.texture * 0.011) * fine_hp
    } else {
        0.0
    };

    let delta_ev = (adj.shadows * 0.018) * sh_w
        + (adj.highlights * 0.016) * hi_w
        + (adj.whites * 0.014) * wht_w
        + (adj.blacks * 0.015) * blk_w
        + (adj.clarity * 0.011) * local_detail
        + (local_sharp * 0.012) * fine_hp
        + tex_delta_ev;
    let mut ly_out = ly * delta_ev.exp2();
    if adj.contrast.abs() > 1e-3 {
        ly_out = 0.18
            * (ly_out / 0.18)
                .max(1e-6)
                .powf((adj.contrast * 0.009).exp2());
    }

    if adj.curve_midtone.abs() > 1e-3 {
        let mid_t = (ly_out / (ly_out + 0.18)).clamp(0.0, 1.0);
        let mid_bell = 4.0 * mid_t * (1.0 - mid_t);
        ly_out *= ((adj.curve_midtone * 0.015) * mid_bell).exp2();
    }

    let ratio = (ly_out / ly).clamp(0.0, 16.0);
    local = [local[0] * ratio, local[1] * ratio, local[2] * ratio];

    if adj.saturation.abs() > 1e-3 || adj.hue_shift.abs() > 1e-3 {
        let sc = 1.0f32.max(local[0].max(local[1].max(local[2])));
        let mut llab = rec2020_to_oklab([local[0] / sc, local[1] / sc, local[2] / sc]);
        let smult = (1.0 + adj.saturation * 0.01).max(0.0);
        llab[1] *= smult;
        llab[2] *= smult;
        if adj.hue_shift.abs() > 1e-3 {
            let ang = adj.hue_shift * 0.01 * PI;
            let (sh, ch) = ang.sin_cos();
            let na = llab[1] * ch - llab[2] * sh;
            let nb = llab[1] * sh + llab[2] * ch;
            llab[1] = na;
            llab[2] = nb;
        }
        let rec = oklab_to_rec2020(llab);
        local = [
            (rec[0] * sc).max(0.0),
            (rec[1] * sc).max(0.0),
            (rec[2] * sc).max(0.0),
        ];
    }

    [local[0].max(0.0), local[1].max(0.0), local[2].max(0.0)]
}

fn srgb_lut() -> [u8; 4096] {
    std::array::from_fn(|i| (linear_to_srgb(i as f32 / 4095.0) * 255.0).round() as u8)
}

#[inline]
fn rec2020_to_color32(c: Rgb, lut: &[u8; 4096]) -> Color32 {
    let [r, g, b] = REC2020_TO_SRGB
        .mul_vec(c)
        .map(|v| lut[(v.clamp(0.0, 1.0) * 4095.0).round() as usize]);
    Color32::from_rgb(r, g, b)
}
