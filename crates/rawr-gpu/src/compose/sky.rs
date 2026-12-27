use super::cpu_blend::{f32_to_u8, f32_to_u16, sample_bilinear_rgba8, sample_bilinear_rgba16};
use super::image_cache::{CachedImageLayer, ImageLayerCache};
use rawr_core::{BuiltinSkyPreset, SkyReplacementSpec};
use rayon::prelude::*;
use std::sync::Arc;

// ============================================================================
// One-Click AI Sky Replacement Renderer
// ============================================================================

/// Rendered sky layer pixels plus foreground lighting harmonization metadata.
#[derive(Debug, Clone)]
pub struct SkyLayerRenderResult {
    pub rgba8: Vec<u8>,
    /// Target sky ambient color tint (`[0..=1]` RGB) for harmonizing foreground lighting.
    pub foreground_tint_rgb: [f32; 3],
    /// Requested foreground color-match strength (`0..=1`).
    pub foreground_match_strength: f32,
}

/// Native 16-bit rendered sky layer plus foreground lighting harmonization metadata.
#[derive(Debug, Clone)]
pub(super) struct SkyLayerRenderResult16 {
    pub(super) rgba16: Vec<u16>,
    pub(super) foreground_tint_rgb: [f32; 3],
    pub(super) foreground_match_strength: f32,
}

#[inline]
fn hash2(ix: i32, iy: i32) -> f32 {
    let mut n = (ix.wrapping_mul(374_761_393)).wrapping_add(iy.wrapping_mul(668_265_263)) as u32;
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    n ^= n >> 16;
    (n & 0x00FF_FFFF) as f32 / 16_777_215.0
}

#[inline]
fn value_noise2(x: f32, y: f32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let a = hash2(ix, iy);
    let b = hash2(ix + 1, iy);
    let c = hash2(ix, iy + 1);
    let d = hash2(ix + 1, iy + 1);
    (a * (1.0 - ux) + b * ux) * (1.0 - uy) + (c * (1.0 - ux) + d * ux) * uy
}

fn fbm2(mut x: f32, mut y: f32, octaves: usize) -> f32 {
    let mut val = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    for _ in 0..octaves {
        val += amp * value_noise2(x, y);
        norm += amp;
        x = x * 2.03 + 17.1;
        y = y * 2.01 + 31.7;
        amp *= 0.5;
    }
    val / norm.max(1e-6)
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let tc = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * tc,
        a[1] + (b[1] - a[1]) * tc,
        a[2] + (b[2] - a[2]) * tc,
    ]
}

#[inline]
fn apply_sky_temp_brightness(rgb: [f32; 3], temp_shift: f32, brightness: f32) -> [f32; 3] {
    let t = temp_shift.clamp(-1.0, 1.0);
    let gain = 2.0_f32.powf(brightness.clamp(-2.0, 2.0));
    let r = (rgb[0] * (1.0 + 0.24 * t) * gain).clamp(0.0, 1.0);
    let g = (rgb[1] * (1.0 + 0.04 * t) * gain).clamp(0.0, 1.0);
    let b = (rgb[2] * (1.0 - 0.24 * t) * gain).clamp(0.0, 1.0);
    [r, g, b]
}

fn eval_procedural_sky_rgb(preset: BuiltinSkyPreset, u: f32, y_sky: f32, aspect: f32) -> [f32; 3] {
    match preset {
        BuiltinSkyPreset::GoldenSunset => {
            let base = if y_sky < 0.52 {
                lerp3([0.13, 0.16, 0.34], [0.88, 0.45, 0.33], y_sky / 0.52)
            } else {
                lerp3([0.88, 0.45, 0.33], [1.0, 0.80, 0.45], (y_sky - 0.52) / 0.48)
            };
            let dx = (u - 0.66) * aspect;
            let dy = y_sky - 0.72;
            let sun_d = (dx * dx + dy * dy).sqrt();
            let sun_halo = (-sun_d * 3.8).exp() * 0.55 + (-sun_d * 18.0).exp() * 0.85;
            let cloud = fbm2(u * 4.5 + 1.2, y_sky * 7.0 + 0.3, 5);
            let cloud_mask = ((cloud - 0.44) / 0.34).clamp(0.0, 1.0)
                * (1.0 - (y_sky - 0.85).max(0.0) * 4.0).clamp(0.0, 1.0);
            let cloud_col = lerp3([0.38, 0.22, 0.32], [1.0, 0.74, 0.46], y_sky.powf(0.7));
            let mixed = lerp3(base, cloud_col, cloud_mask * 0.72);
            [
                (mixed[0] + sun_halo * 1.0).clamp(0.0, 1.0),
                (mixed[1] + sun_halo * 0.76).clamp(0.0, 1.0),
                (mixed[2] + sun_halo * 0.38).clamp(0.0, 1.0),
            ]
        }
        BuiltinSkyPreset::DramaticClouds => {
            let base = lerp3([0.14, 0.21, 0.34], [0.56, 0.62, 0.70], y_sky.powf(0.85));
            let c1 = fbm2(u * 3.6 + 5.1, y_sky * 5.2 + 1.4, 5);
            let c2 = fbm2(u * 7.8 + 2.3, y_sky * 10.5 + 4.7, 4);
            let billow = ((c1 * 0.7 + c2 * 0.3 - 0.36) / 0.42).clamp(0.0, 1.0);
            let rim = ((c2 - 0.55) * 3.2).clamp(0.0, 1.0) * billow;
            let storm_col = lerp3([0.20, 0.23, 0.30], [0.85, 0.87, 0.90], rim);
            lerp3(base, storm_col, billow * 0.86)
        }
        BuiltinSkyPreset::ClearBlue => {
            let base = lerp3([0.10, 0.36, 0.78], [0.68, 0.86, 0.98], y_sky.powf(0.9));
            let cirrus = fbm2(u * 2.5 + 9.0, y_sky * 12.0 + 3.0, 4);
            let wisp = ((cirrus - 0.58) / 0.30).clamp(0.0, 1.0) * 0.28;
            lerp3(base, [0.96, 0.98, 1.0], wisp)
        }
        BuiltinSkyPreset::TwilightStars => {
            let base = if y_sky < 0.65 {
                lerp3([0.02, 0.03, 0.10], [0.10, 0.12, 0.28], y_sky / 0.65)
            } else {
                lerp3(
                    [0.10, 0.12, 0.28],
                    [0.36, 0.20, 0.38],
                    (y_sky - 0.65) / 0.35,
                )
            };
            let diag = (u * 0.8 + y_sky * 0.6 - 0.72).abs();
            let band = (-diag * 6.5).exp()
                * fbm2(u * 6.0 + 1.5, y_sky * 6.0 + 2.5, 4)
                * (1.0 - y_sky * 0.75);
            let gx = u * 96.0;
            let gy = y_sky * 64.0;
            let cell_x = gx.floor() as i32;
            let cell_y = gy.floor() as i32;
            let seed = hash2(cell_x, cell_y);
            let mut star = 0.0f32;
            if seed > 0.92 {
                let sx = hash2(cell_x + 31, cell_y + 17) * 0.7 + 0.15;
                let sy = hash2(cell_x + 73, cell_y + 41) * 0.7 + 0.15;
                let fx = gx - cell_x as f32 - sx;
                let fy = gy - cell_y as f32 - sy;
                let d2 = fx * fx + fy * fy;
                let brightness_s = (seed - 0.92) / 0.08;
                star = (-d2 * 55.0).exp()
                    * (0.45 + 0.55 * brightness_s)
                    * (1.0 - (y_sky - 0.72).max(0.0) * 3.5).clamp(0.0, 1.0);
            }
            [
                (base[0] + band * 0.18 + star * 0.95).clamp(0.0, 1.0),
                (base[1] + band * 0.20 + star * 0.96).clamp(0.0, 1.0),
                (base[2] + band * 0.32 + star * 1.0).clamp(0.0, 1.0),
            ]
        }
        BuiltinSkyPreset::OvercastSoft => {
            let base = lerp3([0.66, 0.70, 0.74], [0.90, 0.91, 0.92], y_sky.powf(0.8));
            let veil = fbm2(u * 3.8 + 4.0, y_sky * 6.5 + 8.0, 4);
            lerp3(
                base,
                [0.80, 0.82, 0.85],
                (veil - 0.35).clamp(0.0, 1.0) * 0.45,
            )
        }
    }
}

fn builtin_sky_base_tint(preset: BuiltinSkyPreset) -> [f32; 3] {
    match preset {
        BuiltinSkyPreset::GoldenSunset => [1.0, 0.78, 0.56],
        BuiltinSkyPreset::DramaticClouds => [0.72, 0.78, 0.88],
        BuiltinSkyPreset::ClearBlue => [0.78, 0.88, 1.0],
        BuiltinSkyPreset::TwilightStars => [0.55, 0.62, 0.88],
        BuiltinSkyPreset::OvercastSoft => [0.88, 0.89, 0.91],
    }
}

/// Native 16-bit sky replacement renderer (zero 8-bit quantization for both custom 16-bit
/// sky photos and procedural studio skies).
pub(super) fn render_sky_replacement_layer_rgba16(
    spec: &SkyReplacementSpec,
    width: u32,
    height: u32,
    custom_sky16: Option<&(u32, u32, Vec<u16>)>,
) -> SkyLayerRenderResult16 {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 {
        return SkyLayerRenderResult16 {
            rgba16: Vec::new(),
            foreground_tint_rgb: [1.0, 1.0, 1.0],
            foreground_match_strength: 0.0,
        };
    }

    let flip_h = spec.flip_horizontal;
    let h_shift = spec.horizon_shift_uv;
    let temp = spec.temperature_shift;
    let bright = spec.brightness;

    if let Some((sw, sh, pixels16)) = custom_sky16 {
        let mut out = vec![0u16; w * h * 4];
        let sum = out
            .par_chunks_exact_mut(w * 4)
            .enumerate()
            .map(|(y, out_row)| {
                let v = (y as f32 + 0.5) / height as f32;
                let sv = (v - h_shift).clamp(0.0, 1.0);
                let mut row_sum = [0.0f64; 3];
                for x in 0..w {
                    let mut u = (x as f32 + 0.5) / width as f32;
                    if flip_h {
                        u = 1.0 - u;
                    }
                    let s = sample_bilinear_rgba16(pixels16, *sw, *sh, u, sv);
                    let rgb = apply_sky_temp_brightness([s[0], s[1], s[2]], temp, bright);
                    let px = x * 4;
                    out_row[px] = f32_to_u16(rgb[0]);
                    out_row[px + 1] = f32_to_u16(rgb[1]);
                    out_row[px + 2] = f32_to_u16(rgb[2]);
                    out_row[px + 3] = 65_535;
                    row_sum[0] += f64::from(rgb[0]);
                    row_sum[1] += f64::from(rgb[1]);
                    row_sum[2] += f64::from(rgb[2]);
                }
                row_sum
            })
            .reduce(
                || [0.0f64; 3],
                |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
            );
        let inv = 1.0 / (w * h).max(1) as f64;
        return SkyLayerRenderResult16 {
            rgba16: out,
            foreground_tint_rgb: [
                (sum[0] * inv) as f32,
                (sum[1] * inv) as f32,
                (sum[2] * inv) as f32,
            ],
            foreground_match_strength: spec.foreground_match.clamp(0.0, 1.0),
        };
    }

    let aspect = width as f32 / height.max(1) as f32;
    let preset = spec.builtin_sky;
    let mut out = vec![0u16; w * h * 4];
    out.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            let v = (y as f32 + 0.5) / height as f32;
            let y_sky = (v - h_shift).clamp(0.0, 1.0);
            for x in 0..w {
                let mut u = (x as f32 + 0.5) / width as f32;
                if flip_h {
                    u = 1.0 - u;
                }
                let rgb = eval_procedural_sky_rgb(preset, u, y_sky, aspect);
                let graded = apply_sky_temp_brightness(rgb, temp, bright);
                let px = x * 4;
                out_row[px] = f32_to_u16(graded[0]);
                out_row[px + 1] = f32_to_u16(graded[1]);
                out_row[px + 2] = f32_to_u16(graded[2]);
                out_row[px + 3] = 65_535;
            }
        });

    SkyLayerRenderResult16 {
        rgba16: out,
        foreground_tint_rgb: apply_sky_temp_brightness(
            builtin_sky_base_tint(preset),
            temp,
            bright * 0.35,
        ),
        foreground_match_strength: spec.foreground_match.clamp(0.0, 1.0),
    }
}

/// Renders either a custom external sky photo or one of the 5 procedural studio skies
/// (`GoldenSunset`, `DramaticClouds`, `ClearBlue`, `TwilightStars`, `OvercastSoft`).
pub fn render_sky_replacement_layer(
    spec: &SkyReplacementSpec,
    width: u32,
    height: u32,
    image_cache: Option<&mut ImageLayerCache>,
) -> SkyLayerRenderResult {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 {
        return SkyLayerRenderResult {
            rgba8: Vec::new(),
            foreground_tint_rgb: [1.0, 1.0, 1.0],
            foreground_match_strength: 0.0,
        };
    }

    // Attempt custom sky image first if configured.
    if let Some(path) = &spec.custom_sky_path {
        let loaded = if let Some(cache) = image_cache {
            cache.get_or_load(path)
        } else {
            image::open(path).ok().map(|img| {
                let rgba = img.to_rgba8();
                let (sw, sh) = rgba.dimensions();
                Arc::new(CachedImageLayer {
                    width: sw,
                    height: sh,
                    rgba8: rgba.into_raw(),
                })
            })
        };

        if let Some(sky_img) = loaded {
            let mut out = vec![0u8; w * h * 4];
            let flip_h = spec.flip_horizontal;
            let h_shift = spec.horizon_shift_uv;
            let temp = spec.temperature_shift;
            let bright = spec.brightness;
            let sum = out
                .par_chunks_exact_mut(w * 4)
                .enumerate()
                .map(|(y, out_row)| {
                    let v = (y as f32 + 0.5) / height as f32;
                    let sv = (v - h_shift).clamp(0.0, 1.0);
                    let mut row_sum = [0.0f64; 3];
                    for x in 0..w {
                        let mut u = (x as f32 + 0.5) / width as f32;
                        if flip_h {
                            u = 1.0 - u;
                        }
                        let s = sample_bilinear_rgba8(
                            &sky_img.rgba8,
                            sky_img.width,
                            sky_img.height,
                            u,
                            sv,
                        );
                        let rgb = apply_sky_temp_brightness([s[0], s[1], s[2]], temp, bright);
                        let px = x * 4;
                        out_row[px] = f32_to_u8(rgb[0]);
                        out_row[px + 1] = f32_to_u8(rgb[1]);
                        out_row[px + 2] = f32_to_u8(rgb[2]);
                        out_row[px + 3] = 255;
                        row_sum[0] += f64::from(rgb[0]);
                        row_sum[1] += f64::from(rgb[1]);
                        row_sum[2] += f64::from(rgb[2]);
                    }
                    row_sum
                })
                .reduce(
                    || [0.0f64; 3],
                    |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
                );
            let inv = 1.0 / (w * h).max(1) as f64;
            return SkyLayerRenderResult {
                rgba8: out,
                foreground_tint_rgb: [
                    (sum[0] * inv) as f32,
                    (sum[1] * inv) as f32,
                    (sum[2] * inv) as f32,
                ],
                foreground_match_strength: spec.foreground_match.clamp(0.0, 1.0),
            };
        }
    }

    // Procedural built-in skies
    let aspect = width as f32 / height.max(1) as f32;
    let preset = spec.builtin_sky;
    let flip_h = spec.flip_horizontal;
    let h_shift = spec.horizon_shift_uv;
    let temp = spec.temperature_shift;
    let bright = spec.brightness;

    let mut out = vec![0u8; w * h * 4];
    out.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            let v = (y as f32 + 0.5) / height as f32;
            let y_sky = (v - h_shift).clamp(0.0, 1.0);
            for x in 0..w {
                let mut u = (x as f32 + 0.5) / width as f32;
                if flip_h {
                    u = 1.0 - u;
                }

                let rgb = eval_procedural_sky_rgb(preset, u, y_sky, aspect);
                let graded = apply_sky_temp_brightness(rgb, temp, bright);
                let px = x * 4;
                out_row[px] = f32_to_u8(graded[0]);
                out_row[px + 1] = f32_to_u8(graded[1]);
                out_row[px + 2] = f32_to_u8(graded[2]);
                out_row[px + 3] = 255;
            }
        });

    SkyLayerRenderResult {
        rgba8: out,
        foreground_tint_rgb: apply_sky_temp_brightness(
            builtin_sky_base_tint(preset),
            temp,
            bright * 0.35,
        ),
        foreground_match_strength: spec.foreground_match.clamp(0.0, 1.0),
    }
}
