use super::blur::gaussian_blur_r8_in_place;
use super::cpu_blend::{f32_to_u8, f32_to_u16, sample_bilinear_r8};
use super::selection::morph_r8_fractional;
use super::shapes::composite_over_rgba;
use rawr_core::LayerEffects;
use rayon::prelude::*;

// ============================================================================
// Layer Styles / Effects Engine (Drop Shadow, Glows, Stroke, Color Overlay)
// ============================================================================

/// Renders non-destructive [`LayerEffects`] (`DropShadow`, `OuterGlow`, `InnerGlow`, `Stroke`,
/// `ColorOverlay`) around a layer buffer while scaling **only** the interior layer pixels by
/// `fill_opacity` so effects remain at their own full opacity.
///
/// The returned RGBA8 buffer should then be composited onto the canvas with the layer's master
/// `opacity` and `fill_opacity = 1.0`.
pub fn apply_layer_effects(
    layer_rgba: &[u8],
    width: u32,
    height: u32,
    effects: &LayerEffects,
    fill_opacity: f32,
) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let count = w.saturating_mul(h);
    if count == 0 || layer_rgba.len() != count * 4 {
        return layer_rgba.to_vec();
    }
    let fill_op = fill_opacity.clamp(0.0, 1.0);
    if effects.is_empty() {
        if (fill_op - 1.0).abs() <= 1e-6 {
            return layer_rgba.to_vec();
        }
        let mut out = layer_rgba.to_vec();
        out.par_chunks_exact_mut(4).for_each(|px| {
            let a = (f32::from(px[3]) / 255.0) * fill_op;
            px[3] = f32_to_u8(a);
        });
        return out;
    }

    let orig_alpha: Vec<u8> = layer_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .map(|px| px[3])
        .collect();

    // Precompute Drop Shadow alpha map (shifted + spread + blurred).
    let drop_shadow_map: Option<Vec<u8>> =
        if effects.drop_shadow.enabled && effects.drop_shadow.opacity > 1e-5 {
            let mut m = if effects.drop_shadow.spread_px > 0.1 {
                morph_r8_fractional(
                    &orig_alpha,
                    width,
                    height,
                    effects.drop_shadow.spread_px,
                    true,
                )
            } else {
                orig_alpha.clone()
            };
            if effects.drop_shadow.blur_px > 0.25 {
                gaussian_blur_r8_in_place(&mut m, width, height, effects.drop_shadow.blur_px);
            }
            Some(m)
        } else {
            None
        };

    // Precompute Outer Glow alpha map (centered spread + blur).
    let outer_glow_map: Option<Vec<u8>> =
        if effects.outer_glow.enabled && effects.outer_glow.opacity > 1e-5 {
            let mut m = if effects.outer_glow.spread_px > 0.1 {
                morph_r8_fractional(
                    &orig_alpha,
                    width,
                    height,
                    effects.outer_glow.spread_px,
                    true,
                )
            } else {
                orig_alpha.clone()
            };
            if effects.outer_glow.blur_px > 0.25 {
                gaussian_blur_r8_in_place(&mut m, width, height, effects.outer_glow.blur_px);
            }
            Some(m)
        } else {
            None
        };

    // Precompute Inner Glow blurred inverted-alpha map (clipped inside orig_alpha).
    let inner_glow_map: Option<Vec<u8>> =
        if effects.inner_glow.enabled && effects.inner_glow.opacity > 1e-5 {
            let mut inv: Vec<u8> = orig_alpha.iter().map(|&a| 255 - a).collect();
            if effects.inner_glow.blur_px > 0.25 {
                gaussian_blur_r8_in_place(&mut inv, width, height, effects.inner_glow.blur_px);
            }
            Some(inv)
        } else {
            None
        };

    // Precompute Stroke dilated alpha map (outline = dilated - orig).
    let stroke_map: Option<Vec<u8>> =
        if effects.stroke.enabled && effects.stroke.width_px > 0.1 && effects.stroke.opacity > 1e-5
        {
            Some(morph_r8_fractional(
                &orig_alpha,
                width,
                height,
                effects.stroke.width_px,
                true,
            ))
        } else {
            None
        };

    let ds = effects.drop_shadow;
    let og = effects.outer_glow;
    let ig = effects.inner_glow;
    let st = effects.stroke;
    let co = effects.color_overlay;
    let wf = width as f32;
    let hf = height as f32;

    let mut out = vec![0u8; count * 4];
    out.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            for x in 0..w {
                let idx = y * w + x;
                let p = idx * 4;
                let mut col = [0.0f32; 4];

                // 1. Drop Shadow behind layer
                if let Some(ds_map) = &drop_shadow_map {
                    let sx = x as f32 + 0.5 - ds.offset_px[0];
                    let sy = y as f32 + 0.5 - ds.offset_px[1];
                    if sx >= 0.0 && sx <= wf && sy >= 0.0 && sy <= hf {
                        let a_map = sample_bilinear_r8(ds_map, width, height, sx / wf, sy / hf);
                        let a =
                            (a_map * ds.color_rgba[3].clamp(0.0, 1.0) * ds.opacity.clamp(0.0, 1.0))
                                .clamp(0.0, 1.0);
                        if a > 1e-5 {
                            col = composite_over_rgba(
                                col,
                                [
                                    ds.color_rgba[0].clamp(0.0, 1.0),
                                    ds.color_rgba[1].clamp(0.0, 1.0),
                                    ds.color_rgba[2].clamp(0.0, 1.0),
                                    a,
                                ],
                            );
                        }
                    }
                }

                // 2. Outer Glow behind layer
                if let Some(og_map) = &outer_glow_map {
                    let a_map = f32::from(og_map[idx]) / 255.0;
                    let a = (a_map * og.color_rgba[3].clamp(0.0, 1.0) * og.opacity.clamp(0.0, 1.0))
                        .clamp(0.0, 1.0);
                    if a > 1e-5 {
                        col = composite_over_rgba(
                            col,
                            [
                                og.color_rgba[0].clamp(0.0, 1.0),
                                og.color_rgba[1].clamp(0.0, 1.0),
                                og.color_rgba[2].clamp(0.0, 1.0),
                                a,
                            ],
                        );
                    }
                }

                // 3. Layer interior (scaled by fill_opacity) + Color Overlay
                let orig_a = f32::from(orig_alpha[idx]) / 255.0;
                if orig_a > 1e-5 {
                    let orig_rgb = [
                        f32::from(layer_rgba[p]) / 255.0,
                        f32::from(layer_rgba[p + 1]) / 255.0,
                        f32::from(layer_rgba[p + 2]) / 255.0,
                    ];
                    let co_a = if co.enabled && co.opacity > 1e-5 {
                        (co.color_rgba[3].clamp(0.0, 1.0) * co.opacity.clamp(0.0, 1.0))
                            .clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let body_weight = fill_op + co_a * (1.0 - fill_op);
                    if body_weight > 1e-5 {
                        let body_rgb = if co_a > 1e-5 {
                            let inv = 1.0 / body_weight;
                            [
                                (co.color_rgba[0].clamp(0.0, 1.0) * co_a
                                    + orig_rgb[0] * fill_op * (1.0 - co_a))
                                    * inv,
                                (co.color_rgba[1].clamp(0.0, 1.0) * co_a
                                    + orig_rgb[1] * fill_op * (1.0 - co_a))
                                    * inv,
                                (co.color_rgba[2].clamp(0.0, 1.0) * co_a
                                    + orig_rgb[2] * fill_op * (1.0 - co_a))
                                    * inv,
                            ]
                        } else {
                            orig_rgb
                        };
                        col = composite_over_rgba(
                            col,
                            [body_rgb[0], body_rgb[1], body_rgb[2], orig_a * body_weight],
                        );
                    }
                }

                // 4. Inner Glow clipped strictly inside layer's original alpha
                if let Some(ig_map) = &inner_glow_map
                    && orig_a > 1e-5
                {
                    let inv_blur = f32::from(ig_map[idx]) / 255.0;
                    let a = (inv_blur
                        * orig_a
                        * ig.color_rgba[3].clamp(0.0, 1.0)
                        * ig.opacity.clamp(0.0, 1.0))
                    .clamp(0.0, 1.0);
                    if a > 1e-5 {
                        col = composite_over_rgba(
                            col,
                            [
                                ig.color_rgba[0].clamp(0.0, 1.0),
                                ig.color_rgba[1].clamp(0.0, 1.0),
                                ig.color_rgba[2].clamp(0.0, 1.0),
                                a,
                            ],
                        );
                    }
                }

                // 5. Stroke outline (morphological dilated alpha minus interior alpha)
                if let Some(st_map) = &stroke_map {
                    let dilated_a = f32::from(st_map[idx]) / 255.0;
                    let outline_a = (dilated_a - orig_a).clamp(0.0, 1.0);
                    let a =
                        (outline_a * st.color_rgba[3].clamp(0.0, 1.0) * st.opacity.clamp(0.0, 1.0))
                            .clamp(0.0, 1.0);
                    if a > 1e-5 {
                        col = composite_over_rgba(
                            col,
                            [
                                st.color_rgba[0].clamp(0.0, 1.0),
                                st.color_rgba[1].clamp(0.0, 1.0),
                                st.color_rgba[2].clamp(0.0, 1.0),
                                a,
                            ],
                        );
                    }
                }

                let px = x * 4;
                out_row[px] = f32_to_u8(col[0]);
                out_row[px + 1] = f32_to_u8(col[1]);
                out_row[px + 2] = f32_to_u8(col[2]);
                out_row[px + 3] = f32_to_u8(col[3]);
            }
        });

    out
}

/// Native 16-bit variant of [`apply_layer_effects`] that preserves full `u16` layer RGB
/// precision inside the layer interior while compositing DropShadow, Glows, Stroke, and
/// ColorOverlay in `f32`.
pub(super) fn apply_layer_effects_rgba16(
    layer_rgba16: &[u16],
    width: u32,
    height: u32,
    effects: &LayerEffects,
    fill_opacity: f32,
) -> Vec<u16> {
    let w = width as usize;
    let h = height as usize;
    let count = w.saturating_mul(h);
    if count == 0 || layer_rgba16.len() != count * 4 {
        return layer_rgba16.to_vec();
    }
    let fill_op = fill_opacity.clamp(0.0, 1.0);
    if effects.is_empty() {
        if (fill_op - 1.0).abs() <= 1e-6 {
            return layer_rgba16.to_vec();
        }
        let mut out = layer_rgba16.to_vec();
        out.par_chunks_exact_mut(4).for_each(|px| {
            let a = (f32::from(px[3]) / 65_535.0) * fill_op;
            px[3] = f32_to_u16(a);
        });
        return out;
    }

    let orig_alpha_r8: Vec<u8> = layer_rgba16
        .as_chunks::<4>()
        .0
        .iter()
        .map(|px| ((u32::from(px[3]) * 255 + 32_767) / 65_535) as u8)
        .collect();

    let drop_shadow_map: Option<Vec<u8>> =
        if effects.drop_shadow.enabled && effects.drop_shadow.opacity > 1e-5 {
            let mut m = if effects.drop_shadow.spread_px > 0.1 {
                morph_r8_fractional(
                    &orig_alpha_r8,
                    width,
                    height,
                    effects.drop_shadow.spread_px,
                    true,
                )
            } else {
                orig_alpha_r8.clone()
            };
            if effects.drop_shadow.blur_px > 0.25 {
                gaussian_blur_r8_in_place(&mut m, width, height, effects.drop_shadow.blur_px);
            }
            Some(m)
        } else {
            None
        };

    let outer_glow_map: Option<Vec<u8>> =
        if effects.outer_glow.enabled && effects.outer_glow.opacity > 1e-5 {
            let mut m = if effects.outer_glow.spread_px > 0.1 {
                morph_r8_fractional(
                    &orig_alpha_r8,
                    width,
                    height,
                    effects.outer_glow.spread_px,
                    true,
                )
            } else {
                orig_alpha_r8.clone()
            };
            if effects.outer_glow.blur_px > 0.25 {
                gaussian_blur_r8_in_place(&mut m, width, height, effects.outer_glow.blur_px);
            }
            Some(m)
        } else {
            None
        };

    let inner_glow_map: Option<Vec<u8>> =
        if effects.inner_glow.enabled && effects.inner_glow.opacity > 1e-5 {
            let mut inv: Vec<u8> = orig_alpha_r8.iter().map(|&a| 255 - a).collect();
            if effects.inner_glow.blur_px > 0.25 {
                gaussian_blur_r8_in_place(&mut inv, width, height, effects.inner_glow.blur_px);
            }
            Some(inv)
        } else {
            None
        };

    let stroke_map: Option<Vec<u8>> =
        if effects.stroke.enabled && effects.stroke.width_px > 0.1 && effects.stroke.opacity > 1e-5
        {
            Some(morph_r8_fractional(
                &orig_alpha_r8,
                width,
                height,
                effects.stroke.width_px,
                true,
            ))
        } else {
            None
        };

    let ds = effects.drop_shadow;
    let og = effects.outer_glow;
    let ig = effects.inner_glow;
    let st = effects.stroke;
    let co = effects.color_overlay;
    let wf = width as f32;
    let hf = height as f32;

    let mut out = vec![0u16; count * 4];
    out.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            for x in 0..w {
                let idx = y * w + x;
                let p = idx * 4;
                let mut col = [0.0f32; 4];

                if let Some(ds_map) = &drop_shadow_map {
                    let sx = x as f32 + 0.5 - ds.offset_px[0];
                    let sy = y as f32 + 0.5 - ds.offset_px[1];
                    if sx >= 0.0 && sx <= wf && sy >= 0.0 && sy <= hf {
                        let a_map = sample_bilinear_r8(ds_map, width, height, sx / wf, sy / hf);
                        let a =
                            (a_map * ds.color_rgba[3].clamp(0.0, 1.0) * ds.opacity.clamp(0.0, 1.0))
                                .clamp(0.0, 1.0);
                        if a > 1e-5 {
                            col = composite_over_rgba(
                                col,
                                [
                                    ds.color_rgba[0].clamp(0.0, 1.0),
                                    ds.color_rgba[1].clamp(0.0, 1.0),
                                    ds.color_rgba[2].clamp(0.0, 1.0),
                                    a,
                                ],
                            );
                        }
                    }
                }

                if let Some(og_map) = &outer_glow_map {
                    let a_map = f32::from(og_map[idx]) / 255.0;
                    let a = (a_map * og.color_rgba[3].clamp(0.0, 1.0) * og.opacity.clamp(0.0, 1.0))
                        .clamp(0.0, 1.0);
                    if a > 1e-5 {
                        col = composite_over_rgba(
                            col,
                            [
                                og.color_rgba[0].clamp(0.0, 1.0),
                                og.color_rgba[1].clamp(0.0, 1.0),
                                og.color_rgba[2].clamp(0.0, 1.0),
                                a,
                            ],
                        );
                    }
                }

                let orig_a = f32::from(layer_rgba16[p + 3]) / 65_535.0;
                if orig_a > 1e-5 {
                    let orig_rgb = [
                        f32::from(layer_rgba16[p]) / 65_535.0,
                        f32::from(layer_rgba16[p + 1]) / 65_535.0,
                        f32::from(layer_rgba16[p + 2]) / 65_535.0,
                    ];
                    let co_a = if co.enabled && co.opacity > 1e-5 {
                        (co.color_rgba[3].clamp(0.0, 1.0) * co.opacity.clamp(0.0, 1.0))
                            .clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let body_weight = fill_op + co_a * (1.0 - fill_op);
                    if body_weight > 1e-5 {
                        let body_rgb = if co_a > 1e-5 {
                            let inv = 1.0 / body_weight;
                            [
                                (co.color_rgba[0].clamp(0.0, 1.0) * co_a
                                    + orig_rgb[0] * fill_op * (1.0 - co_a))
                                    * inv,
                                (co.color_rgba[1].clamp(0.0, 1.0) * co_a
                                    + orig_rgb[1] * fill_op * (1.0 - co_a))
                                    * inv,
                                (co.color_rgba[2].clamp(0.0, 1.0) * co_a
                                    + orig_rgb[2] * fill_op * (1.0 - co_a))
                                    * inv,
                            ]
                        } else {
                            orig_rgb
                        };
                        col = composite_over_rgba(
                            col,
                            [body_rgb[0], body_rgb[1], body_rgb[2], orig_a * body_weight],
                        );
                    }
                }

                if let Some(ig_map) = &inner_glow_map
                    && orig_a > 1e-5
                {
                    let inv_blur = f32::from(ig_map[idx]) / 255.0;
                    let a = (inv_blur
                        * orig_a
                        * ig.color_rgba[3].clamp(0.0, 1.0)
                        * ig.opacity.clamp(0.0, 1.0))
                    .clamp(0.0, 1.0);
                    if a > 1e-5 {
                        col = composite_over_rgba(
                            col,
                            [
                                ig.color_rgba[0].clamp(0.0, 1.0),
                                ig.color_rgba[1].clamp(0.0, 1.0),
                                ig.color_rgba[2].clamp(0.0, 1.0),
                                a,
                            ],
                        );
                    }
                }

                if let Some(st_map) = &stroke_map {
                    let dilated_a = f32::from(st_map[idx]) / 255.0;
                    let outline_a = (dilated_a - orig_a).clamp(0.0, 1.0);
                    let a =
                        (outline_a * st.color_rgba[3].clamp(0.0, 1.0) * st.opacity.clamp(0.0, 1.0))
                            .clamp(0.0, 1.0);
                    if a > 1e-5 {
                        col = composite_over_rgba(
                            col,
                            [
                                st.color_rgba[0].clamp(0.0, 1.0),
                                st.color_rgba[1].clamp(0.0, 1.0),
                                st.color_rgba[2].clamp(0.0, 1.0),
                                a,
                            ],
                        );
                    }
                }

                let px = x * 4;
                out_row[px] = f32_to_u16(col[0]);
                out_row[px + 1] = f32_to_u16(col[1]);
                out_row[px + 2] = f32_to_u16(col[2]);
                out_row[px + 3] = f32_to_u16(col[3]);
            }
        });

    out
}
