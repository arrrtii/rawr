use rawr_core::LayerTransform;
use rawr_gpu::SelectionState;

#[inline]
pub(super) fn f32_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

pub(super) fn sample_rgba8_nearest(
    rgba: &[u8],
    width: u32,
    height: u32,
    uv: [f32; 2],
) -> Option<[f32; 4]> {
    let expected = (width as usize).saturating_mul(height as usize) * 4;
    if width == 0 || height == 0 || rgba.len() < expected {
        return None;
    }
    let x = ((uv[0].clamp(0.0, 1.0) * width as f32).floor() as usize).min(width as usize - 1);
    let y = ((uv[1].clamp(0.0, 1.0) * height as f32).floor() as usize).min(height as usize - 1);
    let i = (y * width as usize + x) * 4;
    Some([
        f32::from(rgba[i]) / 255.0,
        f32::from(rgba[i + 1]) / 255.0,
        f32::from(rgba[i + 2]) / 255.0,
        f32::from(rgba[i + 3]) / 255.0,
    ])
}

#[inline]
fn point_segment_dist(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len_sq = abx * abx + aby * aby;
    let t = if len_sq > 1e-12 {
        (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = p[0] - (a[0] + t * abx);
    let dy = p[1] - (a[1] + t * aby);
    (dx * dx + dy * dy).sqrt()
}

#[inline]
fn brush_falloff(dist: f32, radius: f32, hardness: f32) -> f32 {
    if dist >= radius || radius <= 1e-6 {
        return 0.0;
    }
    let inner = radius * hardness.clamp(0.0, 0.99);
    if dist <= inner {
        return 1.0;
    }
    let t = ((dist - inner) / (radius - inner).max(1e-6)).clamp(0.0, 1.0);
    0.5 * (1.0 + (std::f32::consts::PI * t).cos())
}

#[inline]
pub(super) fn sample_selection_factor(selection: Option<&SelectionState>, u: f32, v: f32) -> f32 {
    let Some(sel) = selection else {
        return 1.0;
    };
    if sel.width == 0
        || sel.height == 0
        || sel.alpha_r8.len() != (sel.width as usize * sel.height as usize)
    {
        return 1.0;
    }
    if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
        return 0.0;
    }
    let x = ((u * sel.width as f32).floor() as usize).min(sel.width as usize - 1);
    let y = ((v * sel.height as f32).floor() as usize).min(sel.height as usize - 1);
    f32::from(sel.alpha_r8[y * sel.width as usize + x]) / 255.0
}

/// Resamples a canvas-space [`SelectionState`] into layer-local UV space by evaluating
/// `sel(xform.forward_map_uv([u, v]))` at every layer-local pixel.
pub(super) fn selection_in_layer_space(
    sel: &SelectionState,
    xform: &LayerTransform,
    width: u32,
    height: u32,
) -> SelectionState {
    let w = width.max(1) as usize;
    let h = height.max(1) as usize;
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let cuv = xform.forward_map_uv([u, v]);
            let f = sample_selection_factor(Some(sel), cuv[0], cuv[1]);
            out[y * w + x] = f32_to_u8(f);
        }
    }
    SelectionState {
        width: w as u32,
        height: h as u32,
        alpha_r8: out,
    }
}

pub(super) fn fill_rgba8_with_selection(
    rgba8: &mut [u8],
    width: u32,
    height: u32,
    xform: &LayerTransform,
    color_rgba: [f32; 4],
    selection: Option<&SelectionState>,
) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba8.len() != w * h * 4 {
        return;
    }
    let px = [
        f32_to_u8(color_rgba[0]),
        f32_to_u8(color_rgba[1]),
        f32_to_u8(color_rgba[2]),
        f32_to_u8(color_rgba[3]),
    ];
    if selection.is_none() {
        for chunk in rgba8.as_chunks_mut::<4>().0 {
            chunk.copy_from_slice(&px);
        }
        return;
    }
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let cuv = xform.forward_map_uv([u, v]);
            let sw = sample_selection_factor(selection, cuv[0], cuv[1]);
            if sw <= 1e-5 {
                continue;
            }
            let i = (y * w + x) * 4;
            if sw >= 1.0 - 1e-4 {
                rgba8[i..i + 4].copy_from_slice(&px);
            } else {
                let a = (color_rgba[3] * sw).clamp(0.0, 1.0);
                let da = f32::from(rgba8[i + 3]) / 255.0;
                let oa = a + da * (1.0 - a);
                if oa > 1e-5 {
                    for c in 0..3 {
                        let dc = f32::from(rgba8[i + c]) / 255.0;
                        rgba8[i + c] = f32_to_u8((color_rgba[c] * a + dc * da * (1.0 - a)) / oa);
                    }
                }
                rgba8[i + 3] = f32_to_u8(oa);
            }
        }
    }
}

pub(super) fn clear_rgba8_with_selection(
    rgba8: &mut [u8],
    width: u32,
    height: u32,
    xform: &LayerTransform,
    selection: Option<&SelectionState>,
) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba8.len() != w * h * 4 {
        return;
    }
    if selection.is_none() {
        rgba8.fill(0);
        return;
    }
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let cuv = xform.forward_map_uv([u, v]);
            let sw = sample_selection_factor(selection, cuv[0], cuv[1]);
            if sw <= 1e-5 {
                continue;
            }
            let i = (y * w + x) * 4;
            let da = f32::from(rgba8[i + 3]) / 255.0;
            rgba8[i + 3] = f32_to_u8(da * (1.0 - sw));
        }
    }
}

pub(super) fn paint_gradient_r8(
    alpha_r8: &mut [u8],
    width: u32,
    height: u32,
    start_uv: [f32; 2],
    end_uv: [f32; 2],
    radial: bool,
    selection: Option<&SelectionState>,
) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || alpha_r8.len() != w * h {
        return;
    }
    let dx = end_uv[0] - start_uv[0];
    let dy = end_uv[1] - start_uv[1];
    let len_sq = (dx * dx + dy * dy).max(1e-6);
    let len = len_sq.sqrt();
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let sel_w = sample_selection_factor(selection, u, v);
            if sel_w <= 1e-5 {
                continue;
            }
            let t = if radial {
                (((u - start_uv[0]).hypot(v - start_uv[1])) / len).clamp(0.0, 1.0)
            } else {
                (((u - start_uv[0]) * dx + (v - start_uv[1]) * dy) / len_sq).clamp(0.0, 1.0)
            };
            let target = 1.0 - t;
            let idx = y * w + x;
            let cur = f32::from(alpha_r8[idx]) / 255.0;
            alpha_r8[idx] = f32_to_u8(cur * (1.0 - sel_w) + target * sel_w);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dab_segment_r8(
    alpha_r8: &mut [u8],
    width: u32,
    height: u32,
    from_uv: [f32; 2],
    to_uv: [f32; 2],
    radius_uv: f32,
    hardness: f32,
    opacity: f32,
    target_val: f32,
    xform: &LayerTransform,
    selection: Option<&SelectionState>,
) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || alpha_r8.len() != w * h || radius_uv <= 1e-5 {
        return;
    }
    let min_u = (from_uv[0].min(to_uv[0]) - radius_uv).clamp(0.0, 1.0);
    let max_u = (from_uv[0].max(to_uv[0]) + radius_uv).clamp(0.0, 1.0);
    let min_v = (from_uv[1].min(to_uv[1]) - radius_uv).clamp(0.0, 1.0);
    let max_v = (from_uv[1].max(to_uv[1]) + radius_uv).clamp(0.0, 1.0);

    let x0 = (min_u * w as f32).floor() as usize;
    let x1 = ((max_u * w as f32).ceil() as usize).min(w);
    let y0 = (min_v * h as f32).floor() as usize;
    let y1 = ((max_v * h as f32).ceil() as usize).min(h);
    let op = opacity.clamp(0.0, 1.0);

    for y in y0..y1 {
        let v = (y as f32 + 0.5) / h as f32;
        for x in x0..x1 {
            let u = (x as f32 + 0.5) / w as f32;
            let dist = point_segment_dist([u, v], from_uv, to_uv);
            let f = brush_falloff(dist, radius_uv, hardness);
            if f <= 1e-5 {
                continue;
            }
            let cuv = xform.forward_map_uv([u, v]);
            let sel_w = sample_selection_factor(selection, cuv[0], cuv[1]);
            let a = (f * op * sel_w).clamp(0.0, 1.0);
            if a <= 1e-5 {
                continue;
            }
            let idx = y * w + x;
            let cur = f32::from(alpha_r8[idx]) / 255.0;
            let next = cur * (1.0 - a) + target_val * a;
            alpha_r8[idx] = f32_to_u8(next);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dab_segment_rgba8(
    rgba8: &mut [u8],
    width: u32,
    height: u32,
    from_uv: [f32; 2],
    to_uv: [f32; 2],
    radius_uv: f32,
    hardness: f32,
    opacity: f32,
    color_rgba: [f32; 4],
    is_eraser: bool,
    xform: &LayerTransform,
    selection: Option<&SelectionState>,
) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba8.len() != w * h * 4 || radius_uv <= 1e-5 {
        return;
    }
    let min_u = (from_uv[0].min(to_uv[0]) - radius_uv).clamp(0.0, 1.0);
    let max_u = (from_uv[0].max(to_uv[0]) + radius_uv).clamp(0.0, 1.0);
    let min_v = (from_uv[1].min(to_uv[1]) - radius_uv).clamp(0.0, 1.0);
    let max_v = (from_uv[1].max(to_uv[1]) + radius_uv).clamp(0.0, 1.0);

    let x0 = (min_u * w as f32).floor() as usize;
    let x1 = ((max_u * w as f32).ceil() as usize).min(w);
    let y0 = (min_v * h as f32).floor() as usize;
    let y1 = ((max_v * h as f32).ceil() as usize).min(h);
    let op = opacity.clamp(0.0, 1.0)
        * if is_eraser {
            1.0
        } else {
            color_rgba[3].clamp(0.0, 1.0)
        };

    for y in y0..y1 {
        let v = (y as f32 + 0.5) / h as f32;
        for x in x0..x1 {
            let u = (x as f32 + 0.5) / w as f32;
            let dist = point_segment_dist([u, v], from_uv, to_uv);
            let f = brush_falloff(dist, radius_uv, hardness);
            if f <= 1e-5 {
                continue;
            }
            let cuv = xform.forward_map_uv([u, v]);
            let sel_w = sample_selection_factor(selection, cuv[0], cuv[1]);
            let a = (f * op * sel_w).clamp(0.0, 1.0);
            if a <= 1e-5 {
                continue;
            }
            let idx = (y * w + x) * 4;
            let da = f32::from(rgba8[idx + 3]) / 255.0;
            if is_eraser {
                rgba8[idx + 3] = f32_to_u8(da * (1.0 - a));
            } else {
                let oa = a + da * (1.0 - a);
                if oa > 1e-5 {
                    for c in 0..3 {
                        let dc = f32::from(rgba8[idx + c]) / 255.0;
                        let out_c = (color_rgba[c] * a + dc * da * (1.0 - a)) / oa;
                        rgba8[idx + c] = f32_to_u8(out_c);
                    }
                }
                rgba8[idx + 3] = f32_to_u8(oa);
            }
        }
    }
}
