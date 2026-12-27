use super::cpu_blend::f32_to_u8;
use super::retouch::point_segment_dist_uv;
use super::selection::SelectionState;
use rawr_core::VectorShapeKind;
use rayon::prelude::*;

// ============================================================================
// Vector Shape & Crisp Full-ASCII Typography Rasterizers
// ============================================================================

#[inline]
pub(super) fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub(super) fn composite_over_rgba(dst: [f32; 4], src: [f32; 4]) -> [f32; 4] {
    let a_s = src[3].clamp(0.0, 1.0);
    let a_d = dst[3].clamp(0.0, 1.0);
    let out_a = a_s + a_d * (1.0 - a_s);
    if out_a <= 1e-6 {
        return [0.0, 0.0, 0.0, 0.0];
    }
    [
        (src[0] * a_s + dst[0] * a_d * (1.0 - a_s)) / out_a,
        (src[1] * a_s + dst[1] * a_d * (1.0 - a_s)) / out_a,
        (src[2] * a_s + dst[2] * a_d * (1.0 - a_s)) / out_a,
        out_a,
    ]
}

/// Renders an anti-aliased vector shape (`Rectangle`, `Ellipse`, `Line`, or cubic Bezier
/// `CustomPath`) with exact full-bounds geometry, fill, and stroke.
pub fn render_shape_layer(
    kind: &VectorShapeKind,
    fill_rgba: [f32; 4],
    stroke_rgba: [f32; 4],
    stroke_width_px: f32,
    width: u32,
    height: u32,
) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let wf = width as f32;
    let hf = height as f32;
    let cx = wf * 0.5;
    let cy = hf * 0.5;
    let min_dim = wf.min(hf);
    let sw = stroke_width_px.max(0.0);

    // Custom cubic Bezier vector path: filled polygon (if closed) + anti-aliased stroked polyline.
    if let VectorShapeKind::CustomPath(path) = kind {
        let mut out = vec![0u8; w * h * 4];
        let poly_uv = path.sample_polyline(12);
        if poly_uv.len() < 2 {
            return out;
        }
        let fill_mask = if path.closed && fill_rgba[3] > 1e-5 && poly_uv.len() >= 3 {
            Some(SelectionState::from_lasso(width, height, &poly_uv))
        } else {
            None
        };
        let pts_px: Vec<[f32; 2]> = poly_uv.iter().map(|&[u, v]| [u * wf, v * hf]).collect();
        let draw_stroke = sw > 0.0 && stroke_rgba[3] > 1e-5;
        let half_sw = sw * 0.5;
        let (min_x, max_x, min_y, max_y) = if draw_stroke {
            let mut x0 = f32::INFINITY;
            let mut x1 = f32::NEG_INFINITY;
            let mut y0 = f32::INFINITY;
            let mut y1 = f32::NEG_INFINITY;
            for &[px, py] in &pts_px {
                x0 = x0.min(px);
                x1 = x1.max(px);
                y0 = y0.min(py);
                y1 = y1.max(py);
            }
            let pad = half_sw + 2.0;
            (x0 - pad, x1 + pad, y0 - pad, y1 + pad)
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

        out.par_chunks_exact_mut(w * 4)
            .enumerate()
            .for_each(|(y, out_row)| {
                let py = y as f32 + 0.5;
                let row_in_stroke_y = draw_stroke && py >= min_y && py <= max_y;
                for x in 0..w {
                    let mut col = [0.0f32; 4];
                    if let Some(ref fm) = fill_mask {
                        let cov = f32::from(fm.alpha_r8[y * w + x]) / 255.0;
                        if cov > 1e-5 {
                            col = [
                                fill_rgba[0].clamp(0.0, 1.0),
                                fill_rgba[1].clamp(0.0, 1.0),
                                fill_rgba[2].clamp(0.0, 1.0),
                                fill_rgba[3].clamp(0.0, 1.0) * cov,
                            ];
                        }
                    }
                    let px_f = x as f32 + 0.5;
                    if row_in_stroke_y && px_f >= min_x && px_f <= max_x {
                        let mut best = f32::INFINITY;
                        for seg in pts_px.windows(2) {
                            best = best.min(point_segment_dist_uv([px_f, py], seg[0], seg[1]));
                        }
                        if path.closed && pts_px.len() >= 3 {
                            best = best.min(point_segment_dist_uv(
                                [px_f, py],
                                *pts_px.last().expect("non-empty"),
                                pts_px[0],
                            ));
                        }
                        let stroke_cov = smoothstep(0.75, -0.75, best - half_sw);
                        if stroke_cov > 1e-5 {
                            let sc = [
                                stroke_rgba[0].clamp(0.0, 1.0),
                                stroke_rgba[1].clamp(0.0, 1.0),
                                stroke_rgba[2].clamp(0.0, 1.0),
                                stroke_rgba[3].clamp(0.0, 1.0) * stroke_cov,
                            ];
                            col = composite_over_rgba(col, sc);
                        }
                    }
                    let px = x * 4;
                    out_row[px] = f32_to_u8(col[0]);
                    out_row[px + 1] = f32_to_u8(col[1]);
                    out_row[px + 2] = f32_to_u8(col[2]);
                    out_row[px + 3] = f32_to_u8(col[3]);
                }
            });
        return out;
    }

    let stroke_inset = if sw > 0.0 && stroke_rgba[3] > 1e-5 {
        sw * 0.5
    } else {
        0.0
    };
    let is_line_stroke_only = matches!(kind, VectorShapeKind::Line { .. })
        && fill_rgba[3] <= 1e-5
        && stroke_rgba[3] > 1e-5;

    let mut out = vec![0u8; w * h * 4];
    out.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            let py = y as f32 + 0.5;
            for x in 0..w {
                let px_f = x as f32 + 0.5;
                let sd = match *kind {
                    VectorShapeKind::Rectangle { corner_radius_uv } => {
                        let hx = (wf * 0.5 - stroke_inset).max(0.5);
                        let hy = (hf * 0.5 - stroke_inset).max(0.5);
                        let r = (corner_radius_uv.max(0.0) * min_dim).clamp(0.0, hx.min(hy));
                        let qx = (px_f - cx).abs() - (hx - r);
                        let qy = (py - cy).abs() - (hy - r);
                        let ox = qx.max(0.0);
                        let oy = qy.max(0.0);
                        (ox * ox + oy * oy).sqrt() + qx.max(qy).min(0.0) - r
                    }
                    VectorShapeKind::Ellipse => {
                        let rx = (wf * 0.5 - stroke_inset).max(1.0);
                        let ry = (hf * 0.5 - stroke_inset).max(1.0);
                        let nx = (px_f - cx) / rx;
                        let ny = (py - cy) / ry;
                        let f = (nx * nx + ny * ny).sqrt() - 1.0;
                        let gx = nx / rx;
                        let gy = ny / ry;
                        let g = (gx * gx + gy * gy).sqrt();
                        if g > 1e-6 { f / g } else { -rx.min(ry) }
                    }
                    VectorShapeKind::Line {
                        thickness_px,
                        start_uv,
                        end_uv,
                    } => {
                        let half_t = (thickness_px * 0.5).max(0.5);
                        let a = [start_uv[0] * wf, start_uv[1] * hf];
                        let b = [end_uv[0] * wf, end_uv[1] * hf];
                        point_segment_dist_uv([px_f, py], a, b) - half_t
                    }
                    VectorShapeKind::CustomPath(_) => unreachable!(),
                };

                let fill_cov = smoothstep(0.75, -0.75, sd);
                let mut col = if is_line_stroke_only {
                    [
                        stroke_rgba[0].clamp(0.0, 1.0),
                        stroke_rgba[1].clamp(0.0, 1.0),
                        stroke_rgba[2].clamp(0.0, 1.0),
                        stroke_rgba[3].clamp(0.0, 1.0) * fill_cov,
                    ]
                } else {
                    [
                        fill_rgba[0].clamp(0.0, 1.0),
                        fill_rgba[1].clamp(0.0, 1.0),
                        fill_rgba[2].clamp(0.0, 1.0),
                        fill_rgba[3].clamp(0.0, 1.0) * fill_cov,
                    ]
                };

                if !is_line_stroke_only && sw > 0.0 && stroke_rgba[3] > 1e-5 {
                    let stroke_sd = sd.abs() - sw * 0.5;
                    let stroke_cov = smoothstep(0.75, -0.75, stroke_sd);
                    if stroke_cov > 1e-5 {
                        let sc = [
                            stroke_rgba[0].clamp(0.0, 1.0),
                            stroke_rgba[1].clamp(0.0, 1.0),
                            stroke_rgba[2].clamp(0.0, 1.0),
                            stroke_rgba[3].clamp(0.0, 1.0) * stroke_cov,
                        ];
                        col = composite_over_rgba(col, sc);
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
