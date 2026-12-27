use super::cpu_blend::{f32_to_u8, f32_to_u16, w3c_lum, w3c_set_lum};
use rawr_color::Lut3D;
use rawr_core::{ComposeAdjustment, GradientStop, evaluate_curve_points};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::UNIX_EPOCH;

const LUT3D_CACHE_MAX_ENTRIES: usize = 8;

// ============================================================================
// Non-Destructive Adjustment Layer Operations
// ============================================================================

fn rgb_to_hsl(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let l = 0.5 * (max + min);
    let d = max - min;
    if d <= 1e-6 {
        return (0.0, 0.0, l);
    }
    let s = if l > 0.5 {
        d / (2.0 - max - min).max(1e-6)
    } else {
        d / (max + min).max(1e-6)
    };
    let mut h = if (max - r).abs() <= 1e-6 {
        (g - b) / d + if g < b { 6.0 } else { 0.0 }
    } else if (max - g).abs() <= 1e-6 {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    h /= 6.0;
    (h.rem_euclid(1.0), s.clamp(0.0, 1.0), l.clamp(0.0, 1.0))
}

fn hsl_to_rgb(h: f32, s: f32, l: f32) -> [f32; 3] {
    if s <= 1e-6 {
        return [l, l, l];
    }
    let q = if l < 0.5 {
        l * (1.0 + s)
    } else {
        l + s - l * s
    };
    let p = 2.0 * l - q;
    let hue_to_rgb = |mut t: f32| -> f32 {
        t = t.rem_euclid(1.0);
        if t < 1.0 / 6.0 {
            p + (q - p) * 6.0 * t
        } else if t < 0.5 {
            q
        } else if t < 2.0 / 3.0 {
            p + (q - p) * (2.0 / 3.0 - t) * 6.0
        } else {
            p
        }
    };
    [
        hue_to_rgb(h + 1.0 / 3.0),
        hue_to_rgb(h),
        hue_to_rgb(h - 1.0 / 3.0),
    ]
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LutCacheKey {
    path: PathBuf,
    len: u64,
    mtime_nanos: u128,
}

type LutCacheEntries = Vec<(LutCacheKey, Arc<Lut3D>)>;

pub(crate) fn get_or_load_lut3d(path: &Path) -> Option<Arc<Lut3D>> {
    static LUT_CACHE: OnceLock<Mutex<LutCacheEntries>> = OnceLock::new();
    let meta = fs::metadata(path).ok()?;
    let key = LutCacheKey {
        path: path.to_path_buf(),
        len: meta.len(),
        mtime_nanos: meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos()),
    };

    let cache = LUT_CACHE.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(mut guard) = cache.lock()
        && let Some(pos) = guard.iter().position(|(k, _)| *k == key)
    {
        let entry = guard.remove(pos);
        let arc = Arc::clone(&entry.1);
        guard.push(entry);
        return Some(arc);
    }

    let lut = Arc::new(Lut3D::from_file(path).ok()?);
    if let Ok(mut guard) = cache.lock() {
        if guard.len() >= LUT3D_CACHE_MAX_ENTRIES {
            guard.remove(0);
        }
        guard.push((key, Arc::clone(&lut)));
    }
    Some(lut)
}

fn eval_gradient_map_stops(sorted: &[GradientStop], t: f32) -> [f32; 4] {
    let t = t.clamp(0.0, 1.0);
    let col = if t <= sorted[0].pos {
        sorted[0].rgba
    } else if t >= sorted[sorted.len() - 1].pos {
        sorted[sorted.len() - 1].rgba
    } else {
        let mut c = sorted[sorted.len() - 1].rgba;
        for pair in sorted.windows(2) {
            if t >= pair[0].pos && t <= pair[1].pos {
                let span = (pair[1].pos - pair[0].pos).max(1e-6);
                let f = ((t - pair[0].pos) / span).clamp(0.0, 1.0);
                c = [
                    pair[0].rgba[0] + (pair[1].rgba[0] - pair[0].rgba[0]) * f,
                    pair[0].rgba[1] + (pair[1].rgba[1] - pair[0].rgba[1]) * f,
                    pair[0].rgba[2] + (pair[1].rgba[2] - pair[0].rgba[2]) * f,
                    pair[0].rgba[3] + (pair[1].rgba[3] - pair[0].rgba[3]) * f,
                ];
                break;
            }
        }
        c
    };
    [
        col[0].clamp(0.0, 1.0),
        col[1].clamp(0.0, 1.0),
        col[2].clamp(0.0, 1.0),
        col[3].clamp(0.0, 1.0),
    ]
}

#[inline]
fn eval_compose_adjustment_pixel(rgb: [f32; 3], adjustment: &ComposeAdjustment) -> [f32; 3] {
    let [mut r, mut g, mut b] = rgb;
    match *adjustment {
        ComposeAdjustment::BrightnessContrast {
            brightness,
            contrast,
        } => {
            let slope = (1.0 + contrast.clamp(-1.0, 2.0)).max(0.0);
            r = (r - 0.5) * slope + 0.5 + brightness;
            g = (g - 0.5) * slope + 0.5 + brightness;
            b = (b - 0.5) * slope + 0.5 + brightness;
        }
        ComposeAdjustment::HueSaturation {
            hue_deg,
            saturation,
            lightness,
        } => {
            let (h, s, l) = rgb_to_hsl(r, g, b);
            let nh = (h + hue_deg / 360.0).rem_euclid(1.0);
            let ns = (s * (1.0 + saturation.clamp(-1.0, 2.0))).clamp(0.0, 1.0);
            let nl = (l + lightness.clamp(-1.0, 1.0) * 0.5).clamp(0.0, 1.0);
            let [nr, ng, nb] = hsl_to_rgb(nh, ns, nl);
            r = nr;
            g = ng;
            b = nb;
        }
        ComposeAdjustment::ColorBalance {
            shadows_rgb,
            midtones_rgb,
            highlights_rgb,
        } => {
            let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let w_sh = (1.0 - l).powi(2);
            let w_mid = (4.0 * l * (1.0 - l)).clamp(0.0, 1.0);
            let w_hi = l.powi(2);
            r +=
                0.35 * (shadows_rgb[0] * w_sh + midtones_rgb[0] * w_mid + highlights_rgb[0] * w_hi);
            g +=
                0.35 * (shadows_rgb[1] * w_sh + midtones_rgb[1] * w_mid + highlights_rgb[1] * w_hi);
            b +=
                0.35 * (shadows_rgb[2] * w_sh + midtones_rgb[2] * w_mid + highlights_rgb[2] * w_hi);
        }
        ComposeAdjustment::Levels {
            black_in,
            gamma,
            white_in,
            black_out,
            white_out,
        } => {
            let denom = (white_in - black_in).max(1e-4);
            let inv_g = 1.0 / gamma.clamp(0.1, 10.0);
            let map_ch = |v: f32| -> f32 {
                let t = ((v - black_in) / denom).clamp(0.0, 1.0);
                black_out + t.powf(inv_g) * (white_out - black_out)
            };
            r = map_ch(r);
            g = map_ch(g);
            b = map_ch(b);
        }
        ComposeAdjustment::BlackAndWhite {
            weights_rgb,
            tint_rgb,
            tint_amount,
        } => {
            let w_sum = weights_rgb[0] + weights_rgb[1] + weights_rgb[2];
            let (wr, wg, wb) = if w_sum.abs() > 1e-4 {
                (
                    weights_rgb[0] / w_sum,
                    weights_rgb[1] / w_sum,
                    weights_rgb[2] / w_sum,
                )
            } else {
                (0.299, 0.587, 0.114)
            };
            let gray = (r * wr + g * wg + b * wb).clamp(0.0, 1.0);
            let ta = tint_amount.clamp(0.0, 1.0);
            r = gray * (1.0 - ta) + (gray * tint_rgb[0].clamp(0.0, 1.0)) * ta;
            g = gray * (1.0 - ta) + (gray * tint_rgb[1].clamp(0.0, 1.0)) * ta;
            b = gray * (1.0 - ta) + (gray * tint_rgb[2].clamp(0.0, 1.0)) * ta;
        }
        ComposeAdjustment::Invert => {
            r = 1.0 - r;
            g = 1.0 - g;
            b = 1.0 - b;
        }
        ComposeAdjustment::Exposure {
            exposure_ev,
            offset,
            gamma,
        } => {
            let gain = 2.0_f32.powf(exposure_ev.clamp(-10.0, 10.0));
            let inv_g = 1.0 / gamma.clamp(0.1, 10.0);
            r = (r * gain + offset).clamp(0.0, 1.0).powf(inv_g);
            g = (g * gain + offset).clamp(0.0, 1.0).powf(inv_g);
            b = (b * gain + offset).clamp(0.0, 1.0).powf(inv_g);
        }
        ComposeAdjustment::Vibrance {
            vibrance,
            saturation,
        } => {
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            let sat = (max_c - min_c).clamp(0.0, 1.0);
            let skin_w = if sat > 1e-4 && r > g && g >= b {
                let (h, _, _) = rgb_to_hsl(r, g, b);
                let hue_deg = h * 360.0;
                let dist_skin = (hue_deg - 24.0).abs().min(360.0 - (hue_deg - 24.0).abs());
                (1.0 - dist_skin / 32.0).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let skin_protect = if vibrance > 0.0 {
                1.0 - 0.65 * skin_w
            } else {
                1.0
            };
            let vib_boost = vibrance.clamp(-1.0, 2.0) * (1.0 - sat) * skin_protect;
            let mult = ((1.0 + saturation.clamp(-1.0, 2.0)) * (1.0 + vib_boost)).max(0.0);
            r = luma + (r - luma) * mult;
            g = luma + (g - luma) * mult;
            b = luma + (b - luma) * mult;
        }
        ComposeAdjustment::ChannelMixer {
            monochrome,
            red_out,
            green_out,
            blue_out,
        } => {
            if monochrome {
                let gray = (r * red_out[0] + g * red_out[1] + b * red_out[2]).clamp(0.0, 1.0);
                r = gray;
                g = gray;
                b = gray;
            } else {
                let nr = r * red_out[0] + g * red_out[1] + b * red_out[2];
                let ng = r * green_out[0] + g * green_out[1] + b * green_out[2];
                let nb = r * blue_out[0] + g * blue_out[1] + b * blue_out[2];
                r = nr;
                g = ng;
                b = nb;
            }
        }
        ComposeAdjustment::PhotoFilter {
            color_rgb,
            density,
            preserve_luminosity,
        } => {
            let d = density.clamp(0.0, 1.0);
            let orig = [r, g, b];
            let mut tinted = [
                r * color_rgb[0].clamp(0.0, 1.0),
                g * color_rgb[1].clamp(0.0, 1.0),
                b * color_rgb[2].clamp(0.0, 1.0),
            ];
            if preserve_luminosity {
                tinted = w3c_set_lum(tinted, w3c_lum(orig));
            }
            r = orig[0] * (1.0 - d) + tinted[0] * d;
            g = orig[1] * (1.0 - d) + tinted[1] * d;
            b = orig[2] * (1.0 - d) + tinted[2] * d;
        }
        ComposeAdjustment::Threshold { level } => {
            let thr = f32::from(level) / 255.0;
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let v = if luma >= thr { 1.0 } else { 0.0 };
            r = v;
            g = v;
            b = v;
        }
        ComposeAdjustment::Posterize { levels } => {
            let steps = f32::from(levels.clamp(2, 255)) - 1.0;
            r = (r * steps).round() / steps;
            g = (g * steps).round() / steps;
            b = (b * steps).round() / steps;
        }
        ComposeAdjustment::Curves { .. }
        | ComposeAdjustment::GradientMap { .. }
        | ComposeAdjustment::ColorLookup3D { .. } => unreachable!(),
    }
    [r, g, b]
}

/// Applies a [`ComposeAdjustment`] natively in 16-bit precision to an `RGBA16` buffer
/// using `preloaded_luts` (never re-reading `.cube` files from disk during pixel rendering).
pub(crate) fn apply_compose_adjustment_rgba16_with_luts(
    rgba16: &mut [u16],
    width: u32,
    height: u32,
    adjustment: &ComposeAdjustment,
    preloaded_luts: &HashMap<PathBuf, Arc<Lut3D>>,
) {
    let expected = (width as usize).saturating_mul(height as usize) * 4;
    if expected == 0 || rgba16.len() < expected {
        return;
    }
    let slice = &mut rgba16[..expected];

    match adjustment {
        ComposeAdjustment::Curves {
            rgb,
            red,
            green,
            blue,
        } => {
            slice.par_chunks_exact_mut(4).for_each(|px| {
                let r = f32::from(px[0]) / 65_535.0;
                let g = f32::from(px[1]) / 65_535.0;
                let b = f32::from(px[2]) / 65_535.0;
                px[0] = f32_to_u16(evaluate_curve_points(rgb, evaluate_curve_points(red, r)));
                px[1] = f32_to_u16(evaluate_curve_points(rgb, evaluate_curve_points(green, g)));
                px[2] = f32_to_u16(evaluate_curve_points(rgb, evaluate_curve_points(blue, b)));
            });
            return;
        }
        ComposeAdjustment::GradientMap { stops } => {
            if stops.is_empty() {
                return;
            }
            let mut sorted = stops.clone();
            for st in &mut sorted {
                st.pos = if st.pos.is_finite() {
                    st.pos.clamp(0.0, 1.0)
                } else {
                    0.0
                };
            }
            sorted.sort_by(|a, b| a.pos.total_cmp(&b.pos));
            slice.par_chunks_exact_mut(4).for_each(|px| {
                let r = f32::from(px[0]) / 65_535.0;
                let g = f32::from(px[1]) / 65_535.0;
                let b = f32::from(px[2]) / 65_535.0;
                let luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);
                let mapped = eval_gradient_map_stops(&sorted, luma);
                let a = mapped[3];
                px[0] = f32_to_u16(r * (1.0 - a) + mapped[0] * a);
                px[1] = f32_to_u16(g * (1.0 - a) + mapped[1] * a);
                px[2] = f32_to_u16(b * (1.0 - a) + mapped[2] * a);
            });
            return;
        }
        ComposeAdjustment::ColorLookup3D {
            lut_path,
            intensity,
        } => {
            let amt = intensity.clamp(0.0, 1.0);
            if amt <= 1e-5 {
                return;
            }
            let Some(path) = lut_path.as_deref() else {
                return;
            };
            let Some(lut) = preloaded_luts.get(path) else {
                return;
            };
            slice.par_chunks_exact_mut(4).for_each(|px| {
                let orig = [
                    f32::from(px[0]) / 65_535.0,
                    f32::from(px[1]) / 65_535.0,
                    f32::from(px[2]) / 65_535.0,
                ];
                let mapped = lut.sample(orig);
                px[0] = f32_to_u16(orig[0] * (1.0 - amt) + mapped[0] * amt);
                px[1] = f32_to_u16(orig[1] * (1.0 - amt) + mapped[1] * amt);
                px[2] = f32_to_u16(orig[2] * (1.0 - amt) + mapped[2] * amt);
            });
            return;
        }
        _ => {}
    }

    slice.par_chunks_exact_mut(4).for_each(|px| {
        let orig = [
            f32::from(px[0]) / 65_535.0,
            f32::from(px[1]) / 65_535.0,
            f32::from(px[2]) / 65_535.0,
        ];
        let [r, g, b] = eval_compose_adjustment_pixel(orig, adjustment);
        px[0] = f32_to_u16(r);
        px[1] = f32_to_u16(g);
        px[2] = f32_to_u16(b);
    });
}

/// Applies a [`ComposeAdjustment`] non-destructively to an `RGBA8` buffer (preserving alpha).
pub fn apply_compose_adjustment(
    rgba8: &mut [u8],
    width: u32,
    height: u32,
    adjustment: &ComposeAdjustment,
) {
    apply_compose_adjustment_with_luts(rgba8, width, height, adjustment, None);
}

/// Like [`apply_compose_adjustment`], optionally reading 3D LUTs exclusively from
/// `preloaded_luts` without touching the filesystem during pixel rendering.
pub(crate) fn apply_compose_adjustment_with_luts(
    rgba8: &mut [u8],
    width: u32,
    height: u32,
    adjustment: &ComposeAdjustment,
    preloaded_luts: Option<&HashMap<PathBuf, Arc<Lut3D>>>,
) {
    let expected = (width as usize).saturating_mul(height as usize) * 4;
    if expected == 0 || rgba8.len() != expected {
        return;
    }

    // Fast precomputed-LUT / cached-resource adjustment branches:
    match adjustment {
        ComposeAdjustment::Curves {
            rgb,
            red,
            green,
            blue,
        } => {
            let mut lut_r = [0u8; 256];
            let mut lut_g = [0u8; 256];
            let mut lut_b = [0u8; 256];
            for i in 0..256 {
                let x = i as f32 / 255.0;
                lut_r[i] = f32_to_u8(evaluate_curve_points(rgb, evaluate_curve_points(red, x)));
                lut_g[i] = f32_to_u8(evaluate_curve_points(rgb, evaluate_curve_points(green, x)));
                lut_b[i] = f32_to_u8(evaluate_curve_points(rgb, evaluate_curve_points(blue, x)));
            }
            rgba8.par_chunks_exact_mut(4).for_each(|px| {
                px[0] = lut_r[usize::from(px[0])];
                px[1] = lut_g[usize::from(px[1])];
                px[2] = lut_b[usize::from(px[2])];
            });
            return;
        }
        ComposeAdjustment::GradientMap { stops } => {
            if stops.is_empty() {
                return;
            }
            let mut sorted = stops.clone();
            for st in &mut sorted {
                st.pos = if st.pos.is_finite() {
                    st.pos.clamp(0.0, 1.0)
                } else {
                    0.0
                };
            }
            sorted.sort_by(|a, b| a.pos.total_cmp(&b.pos));
            let mut lut = [[0.0f32; 4]; 256];
            for (i, entry) in lut.iter_mut().enumerate() {
                let t = i as f32 / 255.0;
                let col = if t <= sorted[0].pos {
                    sorted[0].rgba
                } else if t >= sorted[sorted.len() - 1].pos {
                    sorted[sorted.len() - 1].rgba
                } else {
                    let mut c = sorted[sorted.len() - 1].rgba;
                    for pair in sorted.windows(2) {
                        if t >= pair[0].pos && t <= pair[1].pos {
                            let span = (pair[1].pos - pair[0].pos).max(1e-6);
                            let f = ((t - pair[0].pos) / span).clamp(0.0, 1.0);
                            c = [
                                pair[0].rgba[0] + (pair[1].rgba[0] - pair[0].rgba[0]) * f,
                                pair[0].rgba[1] + (pair[1].rgba[1] - pair[0].rgba[1]) * f,
                                pair[0].rgba[2] + (pair[1].rgba[2] - pair[0].rgba[2]) * f,
                                pair[0].rgba[3] + (pair[1].rgba[3] - pair[0].rgba[3]) * f,
                            ];
                            break;
                        }
                    }
                    c
                };
                *entry = [
                    col[0].clamp(0.0, 1.0),
                    col[1].clamp(0.0, 1.0),
                    col[2].clamp(0.0, 1.0),
                    col[3].clamp(0.0, 1.0),
                ];
            }
            rgba8.par_chunks_exact_mut(4).for_each(|px| {
                let r = f32::from(px[0]) / 255.0;
                let g = f32::from(px[1]) / 255.0;
                let b = f32::from(px[2]) / 255.0;
                let luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);
                let idx = (luma * 255.0).round() as usize;
                let mapped = lut[idx.min(255)];
                let a = mapped[3];
                px[0] = f32_to_u8(r * (1.0 - a) + mapped[0] * a);
                px[1] = f32_to_u8(g * (1.0 - a) + mapped[1] * a);
                px[2] = f32_to_u8(b * (1.0 - a) + mapped[2] * a);
            });
            return;
        }
        ComposeAdjustment::ColorLookup3D {
            lut_path,
            intensity,
        } => {
            let amt = intensity.clamp(0.0, 1.0);
            if amt <= 1e-5 {
                return;
            }
            let Some(path) = lut_path.as_deref() else {
                return;
            };
            let loaded_owned;
            let lut: &Lut3D = if let Some(luts) = preloaded_luts {
                let Some(entry) = luts.get(path) else {
                    return;
                };
                entry.as_ref()
            } else {
                let Some(entry) = get_or_load_lut3d(path) else {
                    return;
                };
                loaded_owned = entry;
                loaded_owned.as_ref()
            };
            rgba8.par_chunks_exact_mut(4).for_each(|px| {
                let orig = [
                    f32::from(px[0]) / 255.0,
                    f32::from(px[1]) / 255.0,
                    f32::from(px[2]) / 255.0,
                ];
                let mapped = lut.sample(orig);
                px[0] = f32_to_u8(orig[0] * (1.0 - amt) + mapped[0] * amt);
                px[1] = f32_to_u8(orig[1] * (1.0 - amt) + mapped[1] * amt);
                px[2] = f32_to_u8(orig[2] * (1.0 - amt) + mapped[2] * amt);
            });
            return;
        }
        _ => {}
    }

    rgba8.par_chunks_exact_mut(4).for_each(|px| {
        let orig = [
            f32::from(px[0]) / 255.0,
            f32::from(px[1]) / 255.0,
            f32::from(px[2]) / 255.0,
        ];
        let [r, g, b] = eval_compose_adjustment_pixel(orig, adjustment);
        px[0] = f32_to_u8(r);
        px[1] = f32_to_u8(g);
        px[2] = f32_to_u8(b);
    });
}
