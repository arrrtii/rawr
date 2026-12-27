//! Direct weighted fusion and Burt-Adelson multi-scale Laplacian pyramid fusion.

use super::pyramid::{
    build_gaussian_pyramid_rgb, build_gaussian_pyramid_scalar, compute_pyramid_dims,
    upsample_rgb_apply,
};
use rayon::prelude::*;
use std::borrow::Cow;

/// Direct pixelwise weighted fusion in unbounded Linear Rec.2020.
/// Consumes each frame and weight map in turn so buffers are freed immediately after folding.
pub(super) fn fuse_direct(
    aligned: Vec<Cow<'_, [[f32; 3]]>>,
    weights: Vec<Vec<f32>>,
    n_pixels: usize,
) -> Vec<[f32; 3]> {
    let mut out: Option<Vec<[f32; 3]>> = None;

    for (frame, w_map) in aligned.into_iter().zip(weights) {
        match out.as_mut() {
            None => {
                let first = match frame {
                    Cow::Owned(mut buf) => {
                        buf.par_iter_mut()
                            .zip(w_map.par_iter())
                            .for_each(|(px, &w)| {
                                px[0] *= w;
                                px[1] *= w;
                                px[2] *= w;
                            });
                        buf
                    }
                    Cow::Borrowed(slice) => {
                        let mut buf = vec![[0.0f32; 3]; n_pixels];
                        buf.par_iter_mut()
                            .zip(slice.par_iter().zip(w_map.par_iter()))
                            .for_each(|(dst, (&px, &w))| {
                                *dst = [w * px[0], w * px[1], w * px[2]];
                            });
                        buf
                    }
                };
                out = Some(first);
            }
            Some(acc_buf) => {
                acc_buf
                    .par_iter_mut()
                    .zip(frame.par_iter().zip(w_map.par_iter()))
                    .for_each(|(acc, (&px, &w))| {
                        acc[0] += w * px[0];
                        acc[1] += w * px[1];
                        acc[2] += w * px[2];
                    });
                drop(frame);
            }
        }
        drop(w_map);
    }

    let mut out = out.unwrap_or_else(|| vec![[0.0f32; 3]; n_pixels]);
    out.par_iter_mut().for_each(|px| {
        px[0] = sanitize_non_negative(px[0]);
        px[1] = sanitize_non_negative(px[1]);
        px[2] = sanitize_non_negative(px[2]);
    });
    out
}

/// Multi-scale Burt-Adelson Laplacian pyramid fusion in unbounded Linear Rec.2020.
/// Streams one frame at a time into the blended pyramid accumulator, reuses frame 0's owned
/// buffer for level 0 when available, and drops each frame and weight map immediately after
/// folding to keep peak RAM minimal on high-megapixel stacks.
pub(super) fn fuse_laplacian_pyramid(
    aligned: Vec<Cow<'_, [[f32; 3]]>>,
    weights: Vec<Vec<f32>>,
    w: usize,
    h: usize,
) -> Vec<[f32; 3]> {
    let dims = compute_pyramid_dims(w, h);
    let num_levels = dims.len();
    if num_levels <= 1 {
        return fuse_direct(aligned, weights, w * h);
    }

    let mut blended: Vec<Vec<[f32; 3]>> = dims
        .iter()
        .enumerate()
        .map(|(level, &(lw, lh))| {
            if level == 0 {
                // Populated on frame 0 (reusing frame 0's owned buffer when available).
                Vec::new()
            } else {
                vec![[0.0f32; 3]; lw * lh]
            }
        })
        .collect();

    for (frame_idx, (frame, w_map)) in aligned.into_iter().zip(weights).enumerate() {
        let g_rgb_1 = {
            let mut g_rgb = build_gaussian_pyramid_rgb(&frame, &dims);
            let g_w = build_gaussian_pyramid_scalar(&w_map, &dims);

            // Fold coarse levels `1..num_levels` first while `g_rgb[0]` borrows `frame`.
            for level in 1..num_levels {
                let (lw, _lh) = dims[level];
                let w_lvl = &g_w[level];
                let dst_lvl = &mut blended[level];

                if level + 1 < num_levels {
                    let (cw, ch) = dims[level + 1];
                    let cur = &g_rgb[level];
                    upsample_rgb_apply(dst_lvl, &g_rgb[level + 1], cw, ch, lw, |dy, x, acc, u| {
                        let i = dy * lw + x;
                        let wt = w_lvl[i];
                        let c = cur[i];
                        acc[0] += wt * (c[0] - u[0]);
                        acc[1] += wt * (c[1] - u[1]);
                        acc[2] += wt * (c[2] - u[2]);
                    });
                } else {
                    let cur = &g_rgb[level];
                    dst_lvl.par_iter_mut().enumerate().for_each(|(i, acc)| {
                        let wt = w_lvl[i];
                        let c = cur[i];
                        acc[0] += wt * c[0];
                        acc[1] += wt * c[1];
                        acc[2] += wt * c[2];
                    });
                }
            }

            // Retain only owned level 1 so `g_rgb` (borrowing `frame` at level 0) and `g_w`
            // drop immediately before level-0 folding.
            g_rgb.swap_remove(1).into_owned()
        };

        let (lw, lh) = dims[0];
        let (cw, ch) = dims[1];
        if frame_idx == 0 {
            blended[0] = match frame {
                Cow::Owned(mut buf) => {
                    upsample_rgb_apply(&mut buf, &g_rgb_1, cw, ch, lw, |dy, x, px, u| {
                        let wt = w_map[dy * lw + x];
                        let c = *px;
                        *px = [wt * (c[0] - u[0]), wt * (c[1] - u[1]), wt * (c[2] - u[2])];
                    });
                    buf
                }
                Cow::Borrowed(slice) => {
                    let mut dst = vec![[0.0f32; 3]; lw * lh];
                    upsample_rgb_apply(&mut dst, &g_rgb_1, cw, ch, lw, |dy, x, acc, u| {
                        let i = dy * lw + x;
                        let wt = w_map[i];
                        let c = slice[i];
                        *acc = [wt * (c[0] - u[0]), wt * (c[1] - u[1]), wt * (c[2] - u[2])];
                    });
                    dst
                }
            };
        } else {
            upsample_rgb_apply(&mut blended[0], &g_rgb_1, cw, ch, lw, |dy, x, acc, u| {
                let i = dy * lw + x;
                let wt = w_map[i];
                let c = frame[i];
                acc[0] += wt * (c[0] - u[0]);
                acc[1] += wt * (c[1] - u[1]);
                acc[2] += wt * (c[2] - u[2]);
            });
            drop(frame);
        }

        drop(g_rgb_1);
        drop(w_map);
    }

    // Collapse blended Laplacian pyramid in-place from coarsest level back to full resolution.
    let mut current = blended.pop().expect("pyramid has at least one level");
    for level in (0..num_levels - 1).rev() {
        let (cw, ch) = dims[level + 1];
        let (dw, _dh) = dims[level];
        let mut lap = blended.pop().expect("pyramid level exists");
        upsample_rgb_apply(&mut lap, &current, cw, ch, dw, |_dy, _x, l, u| {
            l[0] += u[0];
            l[1] += u[1];
            l[2] += u[2];
        });
        current = lap;
    }

    current.par_iter_mut().for_each(|px| {
        px[0] = sanitize_non_negative(px[0]);
        px[1] = sanitize_non_negative(px[1]);
        px[2] = sanitize_non_negative(px[2]);
    });

    current
}

#[inline]
fn sanitize_non_negative(v: f32) -> f32 {
    if v.is_finite() { v.max(0.0) } else { 0.0 }
}
