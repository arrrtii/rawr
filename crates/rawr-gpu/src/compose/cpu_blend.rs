use super::BlendLayerOptions;
use rawr_core::{BlendIfSettings, BlendMode, LayerTransform};
use rayon::prelude::*;

// ============================================================================
// CPU Reference 16-Blend-Mode Compositor (bit-consistent with compose.wgsl)
// ============================================================================

#[inline]
fn blend_hard_light_ch(b: f32, s: f32) -> f32 {
    if s <= 0.5 {
        2.0 * b * s
    } else {
        1.0 - 2.0 * (1.0 - b) * (1.0 - s)
    }
}

#[inline]
fn blend_soft_light_ch(b: f32, s: f32) -> f32 {
    if s <= 0.5 {
        b - (1.0 - 2.0 * s) * b * (1.0 - b)
    } else {
        let d = if b <= 0.25 {
            ((16.0 * b - 12.0) * b + 4.0) * b
        } else {
            b.max(0.0).sqrt()
        };
        b + (2.0 * s - 1.0) * (d - b)
    }
}

#[inline]
fn blend_color_dodge_ch(b: f32, s: f32) -> f32 {
    if b <= 0.0 {
        0.0
    } else if s >= 1.0 {
        1.0
    } else {
        (b / (1.0 - s).max(1e-6)).min(1.0)
    }
}

#[inline]
fn blend_color_burn_ch(b: f32, s: f32) -> f32 {
    if b >= 1.0 {
        1.0
    } else if s <= 0.0 {
        0.0
    } else {
        1.0 - ((1.0 - b) / s.max(1e-6)).min(1.0)
    }
}

#[inline]
fn blend_linear_light_ch(b: f32, s: f32) -> f32 {
    (b + 2.0 * s - 1.0).clamp(0.0, 1.0)
}

#[inline]
pub(super) fn w3c_lum(c: [f32; 3]) -> f32 {
    0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

#[inline]
fn w3c_clip_color(mut c: [f32; 3]) -> [f32; 3] {
    let l = w3c_lum(c);
    let n = c[0].min(c[1]).min(c[2]);
    let x = c[0].max(c[1]).max(c[2]);
    if n < 0.0 {
        let denom = (l - n).max(1e-6);
        for ch in &mut c {
            *ch = l + ((*ch - l) * l) / denom;
        }
    }
    if x > 1.0 {
        let denom = (x - l).max(1e-6);
        for ch in &mut c {
            *ch = l + ((*ch - l) * (1.0 - l)) / denom;
        }
    }
    [
        c[0].clamp(0.0, 1.0),
        c[1].clamp(0.0, 1.0),
        c[2].clamp(0.0, 1.0),
    ]
}

#[inline]
pub(super) fn w3c_set_lum(c: [f32; 3], l: f32) -> [f32; 3] {
    let d = l - w3c_lum(c);
    w3c_clip_color([c[0] + d, c[1] + d, c[2] + d])
}

#[inline]
fn w3c_sat(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

#[inline]
fn w3c_set_sat(c: [f32; 3], s: f32) -> [f32; 3] {
    let c_min = c[0].min(c[1]).min(c[2]);
    let c_max = c[0].max(c[1]).max(c[2]);
    let span = c_max - c_min;
    if span <= 1e-6 {
        return [0.0, 0.0, 0.0];
    }
    [
        ((c[0] - c_min) * s) / span,
        ((c[1] - c_min) * s) / span,
        ((c[2] - c_min) * s) / span,
    ]
}

/// Evaluates any of the 16 W3C/PDF [`BlendMode`]s on normalized `[0..=1]` RGB triplets.
#[inline]
pub fn blend_rgb_cpu(cb: [f32; 3], cs: [f32; 3], mode: BlendMode) -> [f32; 3] {
    match mode {
        BlendMode::Normal => cs,
        BlendMode::Multiply => [cb[0] * cs[0], cb[1] * cs[1], cb[2] * cs[2]],
        BlendMode::Screen => [
            cb[0] + cs[0] - cb[0] * cs[0],
            cb[1] + cs[1] - cb[1] * cs[1],
            cb[2] + cs[2] - cb[2] * cs[2],
        ],
        BlendMode::Overlay => [
            blend_hard_light_ch(cs[0], cb[0]),
            blend_hard_light_ch(cs[1], cb[1]),
            blend_hard_light_ch(cs[2], cb[2]),
        ],
        BlendMode::SoftLight => [
            blend_soft_light_ch(cb[0], cs[0]),
            blend_soft_light_ch(cb[1], cs[1]),
            blend_soft_light_ch(cb[2], cs[2]),
        ],
        BlendMode::HardLight => [
            blend_hard_light_ch(cb[0], cs[0]),
            blend_hard_light_ch(cb[1], cs[1]),
            blend_hard_light_ch(cb[2], cs[2]),
        ],
        BlendMode::ColorDodge => [
            blend_color_dodge_ch(cb[0], cs[0]),
            blend_color_dodge_ch(cb[1], cs[1]),
            blend_color_dodge_ch(cb[2], cs[2]),
        ],
        BlendMode::ColorBurn => [
            blend_color_burn_ch(cb[0], cs[0]),
            blend_color_burn_ch(cb[1], cs[1]),
            blend_color_burn_ch(cb[2], cs[2]),
        ],
        BlendMode::LinearLight => [
            blend_linear_light_ch(cb[0], cs[0]),
            blend_linear_light_ch(cb[1], cs[1]),
            blend_linear_light_ch(cb[2], cs[2]),
        ],
        BlendMode::Darken => [cb[0].min(cs[0]), cb[1].min(cs[1]), cb[2].min(cs[2])],
        BlendMode::Lighten => [cb[0].max(cs[0]), cb[1].max(cs[1]), cb[2].max(cs[2])],
        BlendMode::Difference => [
            (cb[0] - cs[0]).abs(),
            (cb[1] - cs[1]).abs(),
            (cb[2] - cs[2]).abs(),
        ],
        BlendMode::Hue => w3c_set_lum(w3c_set_sat(cs, w3c_sat(cb)), w3c_lum(cb)),
        BlendMode::Saturation => w3c_set_lum(w3c_set_sat(cb, w3c_sat(cs)), w3c_lum(cb)),
        BlendMode::Color => w3c_set_lum(cs, w3c_lum(cb)),
        BlendMode::Luminosity => w3c_set_lum(cb, w3c_lum(cs)),
    }
}

#[inline]
pub(super) fn f32_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
pub(super) fn sample_bilinear_rgba8(rgba: &[u8], w: u32, h: u32, u: f32, v: f32) -> [f32; 4] {
    let wi = w as i32;
    let hi = h as i32;
    let fx = u * w as f32 - 0.5;
    let fy = v * h as f32 - 0.5;
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let cx0 = x0.clamp(0, wi - 1) as usize;
    let cx1 = (x0 + 1).clamp(0, wi - 1) as usize;
    let cy0 = y0.clamp(0, hi - 1) as usize;
    let cy1 = (y0 + 1).clamp(0, hi - 1) as usize;
    let wu = w as usize;

    let i00 = (cy0 * wu + cx0) * 4;
    let i10 = (cy0 * wu + cx1) * 4;
    let i01 = (cy1 * wu + cx0) * 4;
    let i11 = (cy1 * wu + cx1) * 4;

    let mut out = [0.0f32; 4];
    for c in 0..4 {
        let top = f32::from(rgba[i00 + c]) * (1.0 - tx) + f32::from(rgba[i10 + c]) * tx;
        let bot = f32::from(rgba[i01 + c]) * (1.0 - tx) + f32::from(rgba[i11 + c]) * tx;
        out[c] = (top * (1.0 - ty) + bot * ty) / 255.0;
    }
    out
}

#[inline]
pub(super) fn sample_bilinear_r8(alpha: &[u8], w: u32, h: u32, u: f32, v: f32) -> f32 {
    let wi = w as i32;
    let hi = h as i32;
    let fx = u * w as f32 - 0.5;
    let fy = v * h as f32 - 0.5;
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let cx0 = x0.clamp(0, wi - 1) as usize;
    let cx1 = (x0 + 1).clamp(0, wi - 1) as usize;
    let cy0 = y0.clamp(0, hi - 1) as usize;
    let cy1 = (y0 + 1).clamp(0, hi - 1) as usize;
    let wu = w as usize;

    let top = f32::from(alpha[cy0 * wu + cx0]) * (1.0 - tx) + f32::from(alpha[cy0 * wu + cx1]) * tx;
    let bot = f32::from(alpha[cy1 * wu + cx0]) * (1.0 - tx) + f32::from(alpha[cy1 * wu + cx1]) * tx;
    (top * (1.0 - ty) + bot * ty) / 255.0
}

/// CPU parallel reference layer blender matching `shaders/compose.wgsl`.
#[allow(clippy::too_many_arguments)]
pub fn blend_layer_cpu(
    dst_rgba8: &[u8],
    src_rgba8: &[u8],
    width: u32,
    height: u32,
    blend_mode: BlendMode,
    opacity: f32,
    fill_opacity: f32,
    clip_to_below: bool,
    transform: &LayerTransform,
    mask: Option<(&[u8], u32, u32, bool)>,
) -> Vec<u8> {
    blend_layer_cpu_sized(
        dst_rgba8,
        width,
        height,
        src_rgba8,
        width,
        height,
        blend_mode,
        opacity,
        fill_opacity,
        clip_to_below,
        transform,
        mask,
    )
}

/// CPU parallel layer blender supporting arbitrary source dimensions `(src_width, src_height)`.
#[allow(clippy::too_many_arguments)]
pub fn blend_layer_cpu_sized(
    dst_rgba8: &[u8],
    width: u32,
    height: u32,
    src_rgba8: &[u8],
    src_width: u32,
    src_height: u32,
    blend_mode: BlendMode,
    opacity: f32,
    fill_opacity: f32,
    clip_to_below: bool,
    transform: &LayerTransform,
    mask: Option<(&[u8], u32, u32, bool)>,
) -> Vec<u8> {
    let default_bif = BlendIfSettings::default();
    blend_layer_cpu_ex(
        dst_rgba8,
        width,
        height,
        src_rgba8,
        src_width,
        src_height,
        &BlendLayerOptions {
            blend_mode,
            opacity,
            fill_opacity,
            clip_to_below,
            transform,
            mask,
            mask_linked: false,
            blend_if: &default_bif,
        },
    )
}

/// CPU parallel reference layer blender with full [`BlendLayerOptions`] parity (`mask_linked`,
/// `BlendIfSettings`, affine transform, all 16 W3C/PDF blend modes).
#[allow(clippy::too_many_arguments)]
pub fn blend_layer_cpu_ex(
    dst_rgba8: &[u8],
    width: u32,
    height: u32,
    src_rgba8: &[u8],
    src_width: u32,
    src_height: u32,
    opts: &BlendLayerOptions<'_>,
) -> Vec<u8> {
    if width == 0 || height == 0 || src_width == 0 || src_height == 0 {
        return Vec::new();
    }
    let w = width as usize;
    let h = height as usize;
    let mut out = vec![0u8; w * h * 4];
    let op_mul = opts.opacity.clamp(0.0, 1.0) * opts.fill_opacity.clamp(0.0, 1.0);
    let identity_xform = opts.transform.is_identity();
    let identity_same_size = identity_xform && src_width == width && src_height == height;
    let has_blend_if = !opts.blend_if.is_identity();

    out.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            let dst_row = &dst_rgba8[y * w * 4..(y + 1) * w * 4];
            let dst_v = (y as f32 + 0.5) / height as f32;

            for x in 0..w {
                let px = x * 4;
                let dst = [
                    f32::from(dst_row[px]) / 255.0,
                    f32::from(dst_row[px + 1]) / 255.0,
                    f32::from(dst_row[px + 2]) / 255.0,
                    f32::from(dst_row[px + 3]) / 255.0,
                ];
                let dst_u = (x as f32 + 0.5) / width as f32;
                let [su, sv] = if identity_xform {
                    [dst_u, dst_v]
                } else {
                    opts.transform.inverse_map_uv([dst_u, dst_v])
                };

                let src = if identity_same_size {
                    let sidx = (y * w + x) * 4;
                    [
                        f32::from(src_rgba8[sidx]) / 255.0,
                        f32::from(src_rgba8[sidx + 1]) / 255.0,
                        f32::from(src_rgba8[sidx + 2]) / 255.0,
                        f32::from(src_rgba8[sidx + 3]) / 255.0,
                    ]
                } else if (0.0..=1.0).contains(&su) && (0.0..=1.0).contains(&sv) {
                    sample_bilinear_rgba8(src_rgba8, src_width, src_height, su, sv)
                } else {
                    [0.0, 0.0, 0.0, 0.0]
                };

                let mask_val = if let Some((m_bytes, mw, mh, inverted)) = opts.mask {
                    let [mu, mv] = if opts.mask_linked {
                        [su, sv]
                    } else {
                        [dst_u, dst_v]
                    };
                    let raw_m = if !(0.0..=1.0).contains(&mu) || !(0.0..=1.0).contains(&mv) {
                        0.0
                    } else if (!opts.mask_linked || identity_xform) && mw == width && mh == height {
                        f32::from(m_bytes[y * w + x]) / 255.0
                    } else {
                        sample_bilinear_r8(m_bytes, mw, mh, mu, mv)
                    };
                    if inverted { 1.0 - raw_m } else { raw_m }
                } else {
                    1.0
                };

                let cb = [dst[0], dst[1], dst[2]];
                let cs = [src[0], src[1], src[2]];
                let blend_if_val = if has_blend_if {
                    opts.blend_if.evaluate(cs, cb)
                } else {
                    1.0
                };

                let eff_alpha = (src[3] * mask_val * blend_if_val * op_mul).clamp(0.0, 1.0);
                if eff_alpha <= 1e-6 {
                    out_row[px..px + 4].copy_from_slice(&dst_row[px..px + 4]);
                    continue;
                }

                let ab = dst[3];
                let blended = blend_rgb_cpu(cb, cs, opts.blend_mode);
                let blended = [
                    blended[0].clamp(0.0, 1.0),
                    blended[1].clamp(0.0, 1.0),
                    blended[2].clamp(0.0, 1.0),
                ];

                let (out_rgb, out_a) = if opts.clip_to_below {
                    if ab > 1e-6 {
                        (
                            [
                                cb[0] * (1.0 - eff_alpha) + blended[0] * eff_alpha,
                                cb[1] * (1.0 - eff_alpha) + blended[1] * eff_alpha,
                                cb[2] * (1.0 - eff_alpha) + blended[2] * eff_alpha,
                            ],
                            ab,
                        )
                    } else {
                        ([0.0, 0.0, 0.0], 0.0)
                    }
                } else {
                    let oa = eff_alpha + ab * (1.0 - eff_alpha);
                    if oa > 1e-6 {
                        (
                            [
                                ((1.0 - ab) * eff_alpha * cs[0]
                                    + (1.0 - eff_alpha) * ab * cb[0]
                                    + eff_alpha * ab * blended[0])
                                    / oa,
                                ((1.0 - ab) * eff_alpha * cs[1]
                                    + (1.0 - eff_alpha) * ab * cb[1]
                                    + eff_alpha * ab * blended[1])
                                    / oa,
                                ((1.0 - ab) * eff_alpha * cs[2]
                                    + (1.0 - eff_alpha) * ab * cb[2]
                                    + eff_alpha * ab * blended[2])
                                    / oa,
                            ],
                            oa,
                        )
                    } else {
                        ([0.0, 0.0, 0.0], 0.0)
                    }
                };

                out_row[px] = f32_to_u8(out_rgb[0]);
                out_row[px + 1] = f32_to_u8(out_rgb[1]);
                out_row[px + 2] = f32_to_u8(out_rgb[2]);
                out_row[px + 3] = f32_to_u8(out_a);
            }
        });

    out
}

#[inline]
pub(super) fn f32_to_u16(v: f32) -> u16 {
    (v.clamp(0.0, 1.0) * 65_535.0 + 0.5) as u16
}

#[inline]
fn composite_pixel_f32(
    dst: [f32; 4],
    src: [f32; 4],
    mask_val: f32,
    op_mul: f32,
    opts: &BlendLayerOptions<'_>,
    has_blend_if: bool,
) -> Option<[f32; 4]> {
    let cb = [dst[0], dst[1], dst[2]];
    let cs = [src[0], src[1], src[2]];
    let blend_if_val = if has_blend_if {
        opts.blend_if.evaluate(cs, cb)
    } else {
        1.0
    };
    let eff_alpha = (src[3] * mask_val * blend_if_val * op_mul).clamp(0.0, 1.0);
    if eff_alpha <= 1e-6 {
        return None;
    }

    let ab = dst[3];
    let blended = blend_rgb_cpu(cb, cs, opts.blend_mode);
    let blended = [
        blended[0].clamp(0.0, 1.0),
        blended[1].clamp(0.0, 1.0),
        blended[2].clamp(0.0, 1.0),
    ];

    let (out_rgb, out_a) = if opts.clip_to_below {
        if ab > 1e-6 {
            (
                [
                    cb[0] * (1.0 - eff_alpha) + blended[0] * eff_alpha,
                    cb[1] * (1.0 - eff_alpha) + blended[1] * eff_alpha,
                    cb[2] * (1.0 - eff_alpha) + blended[2] * eff_alpha,
                ],
                ab,
            )
        } else {
            ([0.0, 0.0, 0.0], 0.0)
        }
    } else {
        let oa = eff_alpha + ab * (1.0 - eff_alpha);
        if oa > 1e-6 {
            (
                [
                    ((1.0 - ab) * eff_alpha * cs[0]
                        + (1.0 - eff_alpha) * ab * cb[0]
                        + eff_alpha * ab * blended[0])
                        / oa,
                    ((1.0 - ab) * eff_alpha * cs[1]
                        + (1.0 - eff_alpha) * ab * cb[1]
                        + eff_alpha * ab * blended[1])
                        / oa,
                    ((1.0 - ab) * eff_alpha * cs[2]
                        + (1.0 - eff_alpha) * ab * cb[2]
                        + eff_alpha * ab * blended[2])
                        / oa,
                ],
                oa,
            )
        } else {
            ([0.0, 0.0, 0.0], 0.0)
        }
    };

    Some([out_rgb[0], out_rgb[1], out_rgb[2], out_a])
}

pub(super) fn sample_bilinear_rgba16(
    src: &[u16],
    width: u32,
    height: u32,
    u: f32,
    v: f32,
) -> [f32; 4] {
    let w = width as i32;
    let h = height as i32;
    if w <= 0 || h <= 0 || src.len() < (w as usize) * (h as usize) * 4 {
        return [0.0; 4];
    }
    let fx = u * w as f32 - 0.5;
    let fy = v * h as f32 - 0.5;
    let x0 = (fx.floor() as i32).clamp(0, w - 1);
    let y0 = (fy.floor() as i32).clamp(0, h - 1);
    let x1 = (x0 + 1).clamp(0, w - 1);
    let y1 = (y0 + 1).clamp(0, h - 1);
    let tx = (fx - fx.floor()).clamp(0.0, 1.0);
    let ty = (fy - fy.floor()).clamp(0.0, 1.0);

    let read = |x: i32, y: i32| -> [f32; 4] {
        let i = ((y as usize) * (w as usize) + (x as usize)) * 4;
        [
            f32::from(src[i]) / 65_535.0,
            f32::from(src[i + 1]) / 65_535.0,
            f32::from(src[i + 2]) / 65_535.0,
            f32::from(src[i + 3]) / 65_535.0,
        ]
    };
    let p00 = read(x0, y0);
    let p10 = read(x1, y0);
    let p01 = read(x0, y1);
    let p11 = read(x1, y1);
    let mut out = [0.0f32; 4];
    for c in 0..4 {
        let top = p00[c] * (1.0 - tx) + p10[c] * tx;
        let bot = p01[c] * (1.0 - tx) + p11[c] * tx;
        out[c] = top * (1.0 - ty) + bot * ty;
    }
    out
}

/// Blends a 16-bit RGBA source buffer directly onto a 16-bit RGBA destination buffer in-place
/// in full `f32` precision (supporting arbitrary transforms, masks, Blend-If, and clipping).
pub(super) fn blend_rgba16_over_rgba16_in_place(
    dst_rgba16: &mut [u16],
    width: u32,
    height: u32,
    src_rgba16: &[u16],
    src_width: u32,
    src_height: u32,
    opts: &BlendLayerOptions<'_>,
) {
    let w = width as usize;
    let h = height as usize;
    let expected = w.saturating_mul(h).saturating_mul(4);
    if expected == 0
        || src_width == 0
        || src_height == 0
        || dst_rgba16.len() < expected
        || src_rgba16.len() < (src_width as usize).saturating_mul(src_height as usize) * 4
    {
        return;
    }
    let op_mul = opts.opacity.clamp(0.0, 1.0) * opts.fill_opacity.clamp(0.0, 1.0);
    let identity_xform = opts.transform.is_identity();
    let identity_same_size = identity_xform && src_width == width && src_height == height;
    let has_blend_if = !opts.blend_if.is_identity();

    dst_rgba16[..expected]
        .par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let dst_v = (y as f32 + 0.5) / height as f32;
            for x in 0..w {
                let px = x * 4;
                let dst_u = (x as f32 + 0.5) / width as f32;
                let [su, sv] = if identity_xform {
                    [dst_u, dst_v]
                } else {
                    opts.transform.inverse_map_uv([dst_u, dst_v])
                };
                let src = if identity_same_size {
                    let sidx = (y * w + x) * 4;
                    [
                        f32::from(src_rgba16[sidx]) / 65_535.0,
                        f32::from(src_rgba16[sidx + 1]) / 65_535.0,
                        f32::from(src_rgba16[sidx + 2]) / 65_535.0,
                        f32::from(src_rgba16[sidx + 3]) / 65_535.0,
                    ]
                } else if (0.0..=1.0).contains(&su) && (0.0..=1.0).contains(&sv) {
                    sample_bilinear_rgba16(src_rgba16, src_width, src_height, su, sv)
                } else {
                    [0.0, 0.0, 0.0, 0.0]
                };

                let mask_val = if let Some((m_bytes, mw, mh, inverted)) = opts.mask {
                    let [mu, mv] = if opts.mask_linked {
                        [su, sv]
                    } else {
                        [dst_u, dst_v]
                    };
                    let raw_m = if !(0.0..=1.0).contains(&mu) || !(0.0..=1.0).contains(&mv) {
                        0.0
                    } else if (!opts.mask_linked || identity_xform) && mw == width && mh == height {
                        f32::from(m_bytes[y * w + x]) / 255.0
                    } else {
                        sample_bilinear_r8(m_bytes, mw, mh, mu, mv)
                    };
                    if inverted { 1.0 - raw_m } else { raw_m }
                } else {
                    1.0
                };

                let dst = [
                    f32::from(dst_row[px]) / 65_535.0,
                    f32::from(dst_row[px + 1]) / 65_535.0,
                    f32::from(dst_row[px + 2]) / 65_535.0,
                    f32::from(dst_row[px + 3]) / 65_535.0,
                ];
                if let Some(out) =
                    composite_pixel_f32(dst, src, mask_val, op_mul, opts, has_blend_if)
                {
                    dst_row[px] = f32_to_u16(out[0]);
                    dst_row[px + 1] = f32_to_u16(out[1]);
                    dst_row[px + 2] = f32_to_u16(out[2]);
                    dst_row[px + 3] = f32_to_u16(out[3]);
                }
            }
        });
}

/// Blends a seeded Pass-Through group accumulator onto `dst_rgba16` in native `f32`/`u16`
/// precision using the group's opacity, fill opacity, mask, Blend-If, and clipping flag.
pub(super) fn blend_pass_through_rgba16_in_place(
    dst_rgba16: &mut [u16],
    group_acc: &[u16],
    width: u32,
    height: u32,
    opts: &BlendLayerOptions<'_>,
) {
    let w = width as usize;
    let h = height as usize;
    let expected = w.saturating_mul(h).saturating_mul(4);
    if expected == 0 || dst_rgba16.len() < expected || group_acc.len() < expected {
        return;
    }
    let op_mul = opts.opacity.clamp(0.0, 1.0) * opts.fill_opacity.clamp(0.0, 1.0);
    let has_blend_if = !opts.blend_if.is_identity();

    dst_rgba16[..expected]
        .par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let grp_row = &group_acc[y * w * 4..(y + 1) * w * 4];
            let dst_v = (y as f32 + 0.5) / height as f32;
            for x in 0..w {
                let mask_alpha = if let Some((m_bytes, mw, mh, inverted)) = opts.mask {
                    let raw = if mw == width && mh == height {
                        f32::from(m_bytes[y * w + x]) / 255.0
                    } else {
                        let dst_u = (x as f32 + 0.5) / width as f32;
                        sample_bilinear_r8(m_bytes, mw, mh, dst_u, dst_v)
                    };
                    if inverted { 1.0 - raw } else { raw }
                } else {
                    1.0
                };
                let px = x * 4;
                let cb = [
                    f32::from(dst_row[px]) / 65_535.0,
                    f32::from(dst_row[px + 1]) / 65_535.0,
                    f32::from(dst_row[px + 2]) / 65_535.0,
                ];
                let cs = [
                    f32::from(grp_row[px]) / 65_535.0,
                    f32::from(grp_row[px + 1]) / 65_535.0,
                    f32::from(grp_row[px + 2]) / 65_535.0,
                ];
                let blend_if_alpha = if has_blend_if {
                    opts.blend_if.evaluate(cs, cb)
                } else {
                    1.0
                };
                let alpha = (op_mul * mask_alpha * blend_if_alpha).clamp(0.0, 1.0);
                if alpha <= 1e-6 {
                    continue;
                }
                let a_d = f32::from(dst_row[px + 3]) / 65_535.0;
                let a_g = f32::from(grp_row[px + 3]) / 65_535.0;
                if opts.clip_to_below {
                    if a_d > 1e-6 {
                        for c in 0..3 {
                            dst_row[px + c] = f32_to_u16(cb[c] * (1.0 - alpha) + cs[c] * alpha);
                        }
                    }
                } else {
                    let out_a = a_d * (1.0 - alpha) + a_g * alpha;
                    if out_a > 1e-6 {
                        let wd = a_d * (1.0 - alpha);
                        let wg = a_g * alpha;
                        for c in 0..3 {
                            dst_row[px + c] = f32_to_u16((cb[c] * wd + cs[c] * wg) / out_a);
                        }
                        dst_row[px + 3] = f32_to_u16(out_a);
                    } else {
                        dst_row[px..px + 4].copy_from_slice(&[0, 0, 0, 0]);
                    }
                }
            }
        });
}
