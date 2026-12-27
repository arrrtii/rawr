use super::DiagGaussian;
use crate::masks::{guided_filter, smoothstep};
use rawr_core::ObjectPromptPoint;
use std::collections::VecDeque;

/// Box-seeded foreground/background GrabCut-style segmentation with bilateral guided refinement.
pub(super) fn compute_box_grabcut_mask(
    rgb: &[[f32; 3]],
    luma: &[f32],
    w: usize,
    h: usize,
    box_uv: [f32; 4],
) -> Vec<f32> {
    let n = w * h;
    let x0 = ((box_uv[0] * w as f32).floor() as usize).min(w.saturating_sub(1));
    let y0 = ((box_uv[1] * h as f32).floor() as usize).min(h.saturating_sub(1));
    let x1 = ((box_uv[2] * w as f32).ceil() as usize).clamp(x0 + 1, w);
    let y1 = ((box_uv[3] * h as f32).ceil() as usize).clamp(y0 + 1, h);

    let bw = x1 - x0;
    let bh = y1 - y0;
    if bw == 0 || bh == 0 {
        return vec![0.0; n];
    }

    // Sample background from an outer ring surrounding the box.
    let ring_x = (bw / 3).clamp(3, 28);
    let ring_y = (bh / 3).clamp(3, 28);
    let rx0 = x0.saturating_sub(ring_x);
    let ry0 = y0.saturating_sub(ring_y);
    let rx1 = (x1 + ring_x).min(w);
    let ry1 = (y1 + ring_y).min(h);

    let mut bg_samples = Vec::new();
    for y in ry0..ry1 {
        for x in rx0..rx1 {
            let inside = x >= x0 && x < x1 && y >= y0 && y < y1;
            if !inside {
                bg_samples.push(rgb[y * w + x]);
            }
        }
    }
    // Fallback if box covers the entire image: sample thin outer frame border.
    if bg_samples.is_empty() {
        for x in 0..w {
            bg_samples.push(rgb[x]);
            bg_samples.push(rgb[(h - 1) * w + x]);
        }
        for y in 0..h {
            bg_samples.push(rgb[y * w]);
            bg_samples.push(rgb[y * w + (w - 1)]);
        }
    }

    // Sample foreground seed from the inner core of the box (inset 15%).
    let inset_x = (bw as f32 * 0.15).floor() as usize;
    let inset_y = (bh as f32 * 0.15).floor() as usize;
    let cx0 = (x0 + inset_x).min(x1 - 1);
    let cy0 = (y0 + inset_y).min(y1 - 1);
    let cx1 = x1.saturating_sub(inset_x).max(cx0 + 1);
    let cy1 = y1.saturating_sub(inset_y).max(cy0 + 1);

    let mut fg_samples = Vec::new();
    for y in cy0..cy1 {
        for x in cx0..cx1 {
            fg_samples.push(rgb[y * w + x]);
        }
    }

    let min_var = 0.0025;
    let mut bg_model = DiagGaussian::from_samples(&bg_samples, min_var);
    let mut fg_model = DiagGaussian::from_samples(&fg_samples, min_var);

    // Initialize probability inside box using FG vs BG color affinity.
    let mut prob = vec![0.0f32; n];
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = y * w + x;
            let d_fg = fg_model.dist(rgb[idx]);
            let d_bg = bg_model.dist(rgb[idx]);
            prob[idx] = (d_bg / (d_fg + d_bg + 1e-4)).clamp(0.0, 1.0);
        }
    }

    // 3 GrabCut-style EM refinement iterations + edge-aware guided smoothing.
    let radius = (bw.min(bh) / 14).clamp(2, 5);
    let mut fg_w = vec![0.0f32; n];
    let mut bg_w = vec![0.0f32; n];

    for _ in 0..3 {
        for i in 0..n {
            fg_w[i] = 0.0;
            bg_w[i] = 0.0;
        }
        for y in ry0..ry1 {
            for x in rx0..rx1 {
                let idx = y * w + x;
                let inside = x >= x0 && x < x1 && y >= y0 && y < y1;
                if inside {
                    let p = prob[idx];
                    fg_w[idx] = p * p;
                    bg_w[idx] = (1.0 - p) * (1.0 - p);
                } else {
                    bg_w[idx] = 1.0;
                }
            }
        }

        fg_model = DiagGaussian::from_weighted(rgb, &fg_w, min_var);
        bg_model = DiagGaussian::from_weighted(rgb, &bg_w, min_var);

        for y in y0..y1 {
            for x in x0..x1 {
                let idx = y * w + x;
                let d_fg = fg_model.dist(rgb[idx]);
                let d_bg = bg_model.dist(rgb[idx]);
                let color_p = (d_bg / (d_fg + d_bg + 1e-4)).clamp(0.0, 1.0);
                prob[idx] = 0.40 * prob[idx] + 0.60 * color_p;
            }
        }

        prob = guided_filter(luma, &prob, w, h, radius, 0.002);

        // Hard-clamp pixels well outside the user box to 0 so selection never leaks across frame.
        for y in 0..h {
            let out_y = y + 1 < y0 || y > y1;
            for x in 0..w {
                if out_y || x + 1 < x0 || x > x1 {
                    prob[y * w + x] = 0.0;
                }
            }
        }
    }

    // Crisp contrast ramp while preserving smooth feathered edge transitions.
    let ramped: Vec<f32> = prob
        .into_iter()
        .map(|v| smoothstep(0.22, 0.72, v))
        .collect();
    let final_r = (bw.min(bh) / 24).clamp(1, 3);
    let mut refined = guided_filter(luma, &ramped, w, h, final_r, 0.0012);
    for y in 0..h {
        let out_y = y + 1 < y0 || y > y1;
        for x in 0..w {
            if out_y || x + 1 < x0 || x > x1 {
                refined[y * w + x] = 0.0;
            }
        }
    }
    refined
}

fn sample_disc_colors(
    rgb: &[[f32; 3]],
    w: usize,
    h: usize,
    cx: usize,
    cy: usize,
    radius: usize,
    out: &mut Vec<[f32; 3]>,
) {
    let r2 = (radius * radius) as isize;
    let x0 = cx.saturating_sub(radius);
    let y0 = cy.saturating_sub(radius);
    let x1 = (cx + radius + 1).min(w);
    let y1 = (cy + radius + 1).min(h);
    for y in y0..y1 {
        let dy = y as isize - cy as isize;
        for x in x0..x1 {
            let dx = x as isize - cx as isize;
            if dx * dx + dy * dy <= r2 {
                out.push(rgb[y * w + x]);
            }
        }
    }
}

/// Interactive prompt-seeded foreground/background GrabCut solver supporting `+` foreground
/// points, `-` background exclusion points, optional UV bounding box, and freehand brush strokes.
pub(super) fn compute_prompt_grabcut_mask(
    rgb: &[[f32; 3]],
    luma: &[f32],
    w: usize,
    h: usize,
    box_uv: Option<[f32; 4]>,
    points: &[ObjectPromptPoint],
    brush_strokes: &[Vec<[f32; 2]>],
) -> Vec<f32> {
    let n = w * h;
    if n == 0 {
        return Vec::new();
    }

    let wf = w as f32;
    let hf = h as f32;
    let min_dim = w.min(h);
    let seed_r = (min_dim / 48).clamp(2, 5);
    let min_var = 0.0022f32;

    let mut pos_pts: Vec<(f32, f32)> = Vec::new();
    let mut neg_pts: Vec<(f32, f32)> = Vec::new();
    let mut fg_anchor_models: Vec<DiagGaussian> = Vec::new();
    let mut bg_anchor_models: Vec<DiagGaussian> = Vec::new();
    let mut all_fg_samples: Vec<[f32; 3]> = Vec::new();

    for pt in points {
        let px = (pt.uv[0].clamp(0.0, 1.0) * (wf - 1.0)).clamp(0.0, wf - 1.0);
        let py = (pt.uv[1].clamp(0.0, 1.0) * (hf - 1.0)).clamp(0.0, hf - 1.0);
        let mut patch = Vec::new();
        sample_disc_colors(
            rgb,
            w,
            h,
            px.round() as usize,
            py.round() as usize,
            seed_r,
            &mut patch,
        );
        if pt.positive {
            pos_pts.push((px, py));
            all_fg_samples.extend_from_slice(&patch);
            if !patch.is_empty() {
                fg_anchor_models.push(DiagGaussian::from_samples(&patch, min_var));
            }
        } else {
            neg_pts.push((px, py));
            if !patch.is_empty() {
                bg_anchor_models.push(DiagGaussian::from_samples(&patch, min_var));
            }
        }
    }

    // Rasterize brush stroke segments to add foreground color samples and spatial seeds.
    let mut stroke_seed_pixels: Vec<(usize, usize)> = Vec::new();
    let mut stroke_samples: Vec<[f32; 3]> = Vec::new();
    for stroke in brush_strokes {
        if stroke.is_empty() {
            continue;
        }
        if stroke.len() == 1 {
            let px = (stroke[0][0].clamp(0.0, 1.0) * (wf - 1.0)).round() as usize;
            let py = (stroke[0][1].clamp(0.0, 1.0) * (hf - 1.0)).round() as usize;
            stroke_seed_pixels.push((px, py));
            sample_disc_colors(rgb, w, h, px, py, seed_r, &mut stroke_samples);
        } else {
            for seg in stroke.windows(2) {
                let x0 = seg[0][0].clamp(0.0, 1.0) * (wf - 1.0);
                let y0 = seg[0][1].clamp(0.0, 1.0) * (hf - 1.0);
                let x1 = seg[1][0].clamp(0.0, 1.0) * (wf - 1.0);
                let y1 = seg[1][1].clamp(0.0, 1.0) * (hf - 1.0);
                let dist = ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt();
                let steps = (dist / 2.0).ceil().max(1.0) as usize;
                for s in 0..=steps {
                    let t = s as f32 / steps as f32;
                    let px = (x0 + (x1 - x0) * t).round().clamp(0.0, wf - 1.0) as usize;
                    let py = (y0 + (y1 - y0) * t).round().clamp(0.0, hf - 1.0) as usize;
                    stroke_seed_pixels.push((px, py));
                    sample_disc_colors(rgb, w, h, px, py, seed_r.min(3), &mut stroke_samples);
                }
            }
        }
    }
    if !stroke_samples.is_empty() {
        all_fg_samples.extend_from_slice(&stroke_samples);
        fg_anchor_models.push(DiagGaussian::from_samples(&stroke_samples, min_var));
    }

    // Active ROI bounds: full image for points-only prompts, or box expanded to cover `+` seeds.
    let (mut x0, mut y0, mut x1, mut y1, has_roi_clamp) = if let Some(b) = box_uv {
        let bx0 = ((b[0] * wf).floor() as usize).min(w.saturating_sub(1));
        let by0 = ((b[1] * hf).floor() as usize).min(h.saturating_sub(1));
        let bx1 = ((b[2] * wf).ceil() as usize).clamp(bx0 + 1, w);
        let by1 = ((b[3] * hf).ceil() as usize).clamp(by0 + 1, h);
        (bx0, by0, bx1, by1, true)
    } else {
        (0, 0, w, h, false)
    };

    if has_roi_clamp {
        let pad = (min_dim / 16).max(4);
        for &(px, py) in &pos_pts {
            let ux = px.round() as usize;
            let uy = py.round() as usize;
            if ux < x0 {
                x0 = ux.saturating_sub(pad);
            }
            if uy < y0 {
                y0 = uy.saturating_sub(pad);
            }
            if ux >= x1 {
                x1 = (ux + pad + 1).min(w);
            }
            if uy >= y1 {
                y1 = (uy + pad + 1).min(h);
            }
        }
    }

    let bw = x1.saturating_sub(x0);
    let bh = y1.saturating_sub(y0);
    if bw == 0 || bh == 0 {
        return vec![0.0; n];
    }

    // Build background context samples (outer ring around ROI box, or image frame border).
    let near_pos_r2 = ((min_dim as f32 * 0.08).max(6.0)).powi(2);
    let is_near_pos = |x: usize, y: usize| -> bool {
        let fx = x as f32;
        let fy = y as f32;
        pos_pts
            .iter()
            .any(|&(px, py)| (fx - px).powi(2) + (fy - py).powi(2) < near_pos_r2)
    };

    let mut ring_bg_samples = Vec::new();
    let (rx0, ry0, rx1, ry1) = if has_roi_clamp {
        let ring_x = (bw / 3).clamp(3, 28);
        let ring_y = (bh / 3).clamp(3, 28);
        let rx0 = x0.saturating_sub(ring_x);
        let ry0 = y0.saturating_sub(ring_y);
        let rx1 = (x1 + ring_x).min(w);
        let ry1 = (y1 + ring_y).min(h);
        for y in ry0..ry1 {
            for x in rx0..rx1 {
                let inside = x >= x0 && x < x1 && y >= y0 && y < y1;
                if !inside && !is_near_pos(x, y) {
                    ring_bg_samples.push(rgb[y * w + x]);
                }
            }
        }
        (rx0, ry0, rx1, ry1)
    } else {
        (0, 0, w, h)
    };

    if ring_bg_samples.is_empty() {
        for x in 0..w {
            if !is_near_pos(x, 0) {
                ring_bg_samples.push(rgb[x]);
            }
            if !is_near_pos(x, h - 1) {
                ring_bg_samples.push(rgb[(h - 1) * w + x]);
            }
        }
        for y in 0..h {
            if !is_near_pos(0, y) {
                ring_bg_samples.push(rgb[y * w]);
            }
            if !is_near_pos(w - 1, y) {
                ring_bg_samples.push(rgb[y * w + (w - 1)]);
            }
        }
    }

    // If no positive points/strokes were provided (e.g. box + negative points only),
    // seed foreground from the inner core of the box away from negative seeds.
    if fg_anchor_models.is_empty() {
        let inset_x = (bw as f32 * 0.15).floor() as usize;
        let inset_y = (bh as f32 * 0.15).floor() as usize;
        let cx0 = (x0 + inset_x).min(x1 - 1);
        let cy0 = (y0 + inset_y).min(y1 - 1);
        let cx1 = x1.saturating_sub(inset_x).max(cx0 + 1);
        let cy1 = y1.saturating_sub(inset_y).max(cy0 + 1);
        let neg_excl_r2 = ((min_dim as f32 * 0.10).max(6.0)).powi(2);
        for y in cy0..cy1 {
            for x in cx0..cx1 {
                let near_neg = neg_pts.iter().any(|&(nx, ny)| {
                    (x as f32 - nx).powi(2) + (y as f32 - ny).powi(2) < neg_excl_r2
                });
                if !near_neg {
                    all_fg_samples.push(rgb[y * w + x]);
                }
            }
        }
        if !all_fg_samples.is_empty() {
            fg_anchor_models.push(DiagGaussian::from_samples(&all_fg_samples, min_var));
        }
    }

    let mut global_fg = DiagGaussian::from_samples(&all_fg_samples, min_var);
    let mut global_bg = DiagGaussian::from_samples(&ring_bg_samples, min_var);

    // Precompute spatial repulsion map around `-` points and distance to nearest `+`/`-` seed.
    let repulse_r = (min_dim as f32 * 0.085).max(5.0);
    let mut spatial_neg_gate = vec![1.0f32; n];
    let mut voronoi_fg_bias = vec![1.0f32; n];
    if !neg_pts.is_empty() {
        for y in y0..y1 {
            let fy = y as f32;
            for x in x0..x1 {
                let fx = x as f32;
                let d_neg = neg_pts
                    .iter()
                    .map(|&(nx, ny)| ((fx - nx).powi(2) + (fy - ny).powi(2)).sqrt())
                    .fold(f32::INFINITY, f32::min);
                let idx = y * w + x;
                spatial_neg_gate[idx] = smoothstep(0.45 * repulse_r, 1.45 * repulse_r, d_neg);

                if !pos_pts.is_empty() {
                    let d_pos = pos_pts
                        .iter()
                        .map(|&(px, py)| ((fx - px).powi(2) + (fy - py).powi(2)).sqrt())
                        .fold(f32::INFINITY, f32::min);
                    let ratio = d_neg / (d_pos + d_neg + 1e-4);
                    voronoi_fg_bias[idx] = smoothstep(0.28, 0.65, ratio);
                }
            }
        }
    }

    let eval_color_prob =
        |c: [f32; 3], g_fg: &DiagGaussian, g_bg: &DiagGaussian, idx: usize| -> f32 {
            let mut d_fg = g_fg.dist(c);
            for m in &fg_anchor_models {
                d_fg = d_fg.min(m.dist(c));
            }
            let mut d_bg = g_bg.dist(c);
            for m in &bg_anchor_models {
                // Give user-clicked `-` exclusion color models crisp authority.
                d_bg = d_bg.min(m.dist(c) * 0.85);
            }
            let color_p = (d_bg / (d_fg + d_bg + 1e-4)).clamp(0.0, 1.0);
            if neg_pts.is_empty() {
                color_p
            } else {
                // When color alone is ambiguous between a `+` and `-` region, use Voronoi spatial bias.
                let ambig = (-((d_fg - d_bg).abs() * 0.55)).exp();
                let spatial_mod = spatial_neg_gate[idx]
                    * (1.0 - ambig * 0.75 + ambig * 0.75 * voronoi_fg_bias[idx]);
                (color_p * spatial_mod).clamp(0.0, 1.0)
            }
        };

    let mut prob = vec![0.0f32; n];
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = y * w + x;
            prob[idx] = eval_color_prob(rgb[idx], &global_fg, &global_bg, idx);
        }
    }

    // 3 GrabCut-style EM iterations while keeping `+`/`-` user anchor models pinned.
    let radius = (bw.min(bh) / 16).clamp(2, 5);
    let mut fg_w = vec![0.0f32; n];
    let mut bg_w = vec![0.0f32; n];

    for _ in 0..3 {
        fg_w.fill(0.0);
        bg_w.fill(0.0);
        for y in ry0..ry1 {
            for x in rx0..rx1 {
                let idx = y * w + x;
                let inside = x >= x0 && x < x1 && y >= y0 && y < y1;
                if inside {
                    let p = prob[idx];
                    fg_w[idx] = p * p;
                    bg_w[idx] = (1.0 - p) * (1.0 - p);
                } else {
                    bg_w[idx] = 1.0;
                }
            }
        }

        global_fg = DiagGaussian::from_weighted(rgb, &fg_w, min_var);
        global_bg = DiagGaussian::from_weighted(rgb, &bg_w, min_var);

        for y in y0..y1 {
            for x in x0..x1 {
                let idx = y * w + x;
                let color_p = eval_color_prob(rgb[idx], &global_fg, &global_bg, idx);
                prob[idx] = (0.38 * prob[idx] + 0.62 * color_p) * spatial_neg_gate[idx];
            }
        }

        prob = guided_filter(luma, &prob, w, h, radius, 0.002);

        if has_roi_clamp {
            for y in 0..h {
                let out_y = y + 1 < y0 || y > y1;
                for x in 0..w {
                    if out_y || x + 1 < x0 || x > x1 {
                        prob[y * w + x] = 0.0;
                    }
                }
            }
        }
    }

    // Connected-component gating from positive `+` points and brush strokes so disconnected
    // regions of similar color elsewhere in the frame are excluded.
    let has_pos_seeds = !pos_pts.is_empty() || !stroke_seed_pixels.is_empty();
    if has_pos_seeds {
        let mut reachable = vec![false; n];
        let mut queue = VecDeque::new();
        let neg_hard_r2 = (repulse_r * 0.65).powi(2);

        let is_hard_neg = |x: usize, y: usize| -> bool {
            let fx = x as f32;
            let fy = y as f32;
            neg_pts
                .iter()
                .any(|&(nx, ny)| (fx - nx).powi(2) + (fy - ny).powi(2) <= neg_hard_r2)
        };

        let mut push_seed = |sx: usize, sy: usize| {
            let x_lo = sx.saturating_sub(2);
            let y_lo = sy.saturating_sub(2);
            let x_hi = (sx + 3).min(w);
            let y_hi = (sy + 3).min(h);
            for y in y_lo..y_hi {
                for x in x_lo..x_hi {
                    let idx = y * w + x;
                    if !reachable[idx] && !is_hard_neg(x, y) {
                        reachable[idx] = true;
                        queue.push_back((x, y));
                    }
                }
            }
        };

        for &(px, py) in &pos_pts {
            push_seed(px.round() as usize, py.round() as usize);
        }
        for &(sx, sy) in &stroke_seed_pixels {
            push_seed(sx, sy);
        }

        while let Some((cx, cy)) = queue.pop_front() {
            for (nx, ny) in [
                (cx.wrapping_sub(1), cy),
                (cx + 1, cy),
                (cx, cy.wrapping_sub(1)),
                (cx, cy + 1),
            ] {
                if nx < w && ny < h {
                    let ni = ny * w + nx;
                    if !reachable[ni] && prob[ni] >= 0.30 && !is_hard_neg(nx, ny) {
                        reachable[ni] = true;
                        queue.push_back((nx, ny));
                    }
                }
            }
        }

        for i in 0..n {
            if !reachable[i] {
                prob[i] *= 0.04;
            }
        }
    }

    let ramped: Vec<f32> = prob
        .into_iter()
        .enumerate()
        .map(|(i, v)| smoothstep(0.24, 0.72, v) * spatial_neg_gate[i])
        .collect();
    let final_r = (bw.min(bh) / 24).clamp(1, 3);
    let mut refined = guided_filter(luma, &ramped, w, h, final_r, 0.0012);
    for i in 0..n {
        refined[i] *= spatial_neg_gate[i];
    }
    if has_roi_clamp {
        for y in 0..h {
            let out_y = y + 1 < y0 || y > y1;
            for x in 0..w {
                if out_y || x + 1 < x0 || x > x1 {
                    refined[y * w + x] = 0.0;
                }
            }
        }
    }
    refined
}
