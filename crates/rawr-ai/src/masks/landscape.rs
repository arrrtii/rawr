use super::filters::{FeatureImage, box_blur, guided_filter, smoothstep};
use std::collections::VecDeque;

/// Estimates per-column normalized sky-bottom horizon `y_horizon(x)` in `[0, 1]`.
/// Returns `(horizon_per_col, has_sky)`.
fn estimate_sky_horizon(sky: &[f32], w: usize, h: usize) -> (Vec<f32>, bool) {
    let mut horizon = vec![0.0f32; w];
    let mut cols_with_sky = 0usize;
    let max_scan_y = ((h as f32 * 0.85).ceil() as usize).min(h);
    let inv_h = 1.0 / (h.saturating_sub(1)).max(1) as f32;

    for x in 0..w {
        let mut last_sky_y: Option<usize> = None;
        for y in 0..max_scan_y {
            if sky[y * w + x] >= 0.45 {
                last_sky_y = Some(y);
            }
        }
        if let Some(sy) = last_sky_y {
            cols_with_sky += 1;
            horizon[x] = ((sy + 1).min(h.saturating_sub(1)) as f32) * inv_h;
        }
    }

    let has_sky = cols_with_sky * 10 >= w.max(1);
    if !has_sky {
        return (vec![0.0; w], false);
    }

    // Light 1D horizontal smoothing to suppress single-column sky jitter.
    let rad = (w / 48).clamp(1, 4);
    let mut smoothed = vec![0.0f32; w];
    for (x, dst) in smoothed.iter_mut().enumerate() {
        let x0 = x.saturating_sub(rad);
        let x1 = (x + rad).min(w - 1);
        let sum: f32 = horizon[x0..=x1].iter().sum();
        *dst = sum / (x1 - x0 + 1) as f32;
    }
    (smoothed, true)
}

/// Computes local horizontal, vertical, and diagonal edge densities via Sobel `|Gx|`, `|Gy|`
/// structure alignment so rectilinear architecture separates cleanly from organic slopes/foliage.
fn compute_orthogonal_structure(feat: &FeatureImage) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let w = feat.w;
    let h = feat.h;
    let n = w * h;
    let mut v_edge = vec![0.0f32; n];
    let mut h_edge = vec![0.0f32; n];
    let mut d_edge = vec![0.0f32; n];

    for i in 0..n {
        let gx = feat.grad_x[i];
        let gy = feat.grad_y[i];
        let align = (gx - gy).abs() / (gx + gy + 1e-4);
        let align_w = smoothstep(0.46, 0.82, align);
        v_edge[i] = (gx - 0.60 * gy).max(0.0) * align_w;
        h_edge[i] = (gy - 0.60 * gx).max(0.0) * align_w;
        d_edge[i] = gx.min(gy) * std::f32::consts::SQRT_2;
    }

    let struct_r = (w.min(h) / 14).clamp(4, 14);
    let v_dens = box_blur(&v_edge, w, h, struct_r);
    let h_dens = box_blur(&h_edge, w, h, struct_r);
    let d_dens = box_blur(&d_edge, w, h, struct_r);
    (v_dens, h_dens, d_dens)
}

#[inline]
fn rgb_hue_deg(r: f32, g: f32, b: f32) -> f32 {
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let delta = max_c - min_c;
    if delta < 1e-5 {
        return 0.0;
    }
    let h = if (max_c - r).abs() < 1e-6 {
        ((g - b) / delta).rem_euclid(6.0)
    } else if (max_c - g).abs() < 1e-6 {
        (b - r) / delta + 2.0
    } else {
        (r - g) / delta + 4.0
    };
    (h * 60.0).rem_euclid(360.0)
}

#[inline]
fn rgb_dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dr = a[0] - b[0];
    let dg = a[1] - b[1];
    let db = a[2] - b[2];
    (dr * dr + dg * dg + db * db).sqrt()
}

/// Offline AI Landscape Mountains segmentation:
/// Targets non-sky pixels in the upper-to-mid band below the sky horizon (`y >= y_horizon - 0.05`
/// and `y < 0.78`) with rocky/slate/atmospheric-haze/alpine-snow chroma and topographic
/// ridgeline texture while suppressing lush foreground foliage, flat lower water, and
/// rectilinear architecture.
pub(super) fn compute_landscape_mountains_mask(feat: &FeatureImage, sky: &[f32]) -> Vec<f32> {
    let w = feat.w;
    let h = feat.h;
    let n = w * h;

    let (y_horizon, has_sky) = estimate_sky_horizon(sky, w, h);
    let broad_r = (w.min(h) / 18).clamp(2, 8);
    let broad_tex = box_blur(&feat.grad, w, h, broad_r);
    let (v_dens, h_dens, d_dens) = compute_orthogonal_structure(feat);

    let inv_h = 1.0 / (h.saturating_sub(1)).max(1) as f32;
    let mut raw = vec![0.0f32; n];

    for y in 0..h {
        let y_norm = y as f32 * inv_h;
        let upper_mid = smoothstep(0.80, 0.58, y_norm);

        for (x, &yh) in y_horizon.iter().enumerate() {
            let i = y * w + x;
            let non_sky = smoothstep(0.60, 0.12, sky[i]);
            if non_sky <= 1e-3 || upper_mid <= 1e-3 {
                continue;
            }

            let below_horizon = if has_sky {
                smoothstep(yh - 0.06, yh + 0.015, y_norm)
            } else {
                1.0
            };
            let band = below_horizon * upper_mid;

            let [r, g, b] = feat.rgb[i];
            let lum = feat.luma[i];
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            let sat = max_c - min_c;

            // Suppress lush green vegetation.
            let green_dom = (g - r.max(b)).max(0.0);
            let exg = 2.0 * g - r - b;
            let not_lush_green =
                (1.0 - smoothstep(0.03, 0.12, green_dom)) * (1.0 - smoothstep(0.07, 0.22, exg));

            // Rocky/slate/granite neutral, cool atmospheric alpine haze, or sunlit alpine rock/snow.
            let neutral_rock = (1.0 - smoothstep(0.22, 0.44, sat)) * smoothstep(0.04, 0.16, lum);
            let hazy_alpine = smoothstep(-0.02, 0.14, b - r)
                * (1.0 - smoothstep(0.28, 0.46, b - r))
                * (1.0 - smoothstep(0.26, 0.46, sat))
                * smoothstep(0.14, 0.36, lum);
            let warm_rock = smoothstep(0.01, 0.14, r - b)
                * (1.0 - smoothstep(0.32, 0.54, sat))
                * smoothstep(0.12, 0.32, lum);
            let rock_chroma = neutral_rock.max(hazy_alpine).max(warm_rock) * not_lush_green;

            // Topographic gradient / ridgeline texture (suppresses completely flat surfaces).
            let local_topo = broad_tex[i].max(feat.texture[i] * 1.25);
            let topo_factor = 0.28 + 0.72 * smoothstep(0.006, 0.038, local_topo);

            // Suppress flat/smooth cool water in mid-lower frame.
            let flat_water = smoothstep(0.45, 0.62, y_norm)
                * (1.0 - smoothstep(0.012, 0.04, feat.texture[i]))
                * smoothstep(0.06, 0.22, b - r);
            let not_water = 1.0 - 0.90 * flat_water;

            // Gently suppress strongly rectilinear architecture.
            let hv_geo = (v_dens[i] * h_dens[i]).sqrt();
            let ortho_sum = v_dens[i] + h_dens[i];
            let rect_ratio = ortho_sum / (ortho_sum + 1.8 * d_dens[i] + 0.008);
            let arch_cue = smoothstep(0.012, 0.036, hv_geo) * smoothstep(0.66, 0.84, rect_ratio);
            let not_arch = 1.0 - 0.85 * arch_cue;

            raw[i] =
                (non_sky * band * rock_chroma * topo_factor * not_water * not_arch).clamp(0.0, 1.0);
        }
    }

    let refine_r = (w.min(h) / 40).clamp(2, 6);
    let guided = guided_filter(&feat.luma, &raw, w, h, refine_r, 0.0025);
    guided
        .into_iter()
        .enumerate()
        .map(|(i, v)| smoothstep(0.28, 0.66, v) * smoothstep(0.72, 0.22, sky[i]))
        .collect()
}

/// Offline AI Landscape Water segmentation:
/// Excludes sky; targets mid-to-lower frame pixels (`y > 0.35`) with low horizontal variation /
/// calm or horizontally rippled surface signatures, cool blue/teal/cyan or neutral specular
/// sky-reflection chroma, low green-vegetation excess, spatial coherence, and guided refinement.
pub(super) fn compute_landscape_water_mask(feat: &FeatureImage, sky: &[f32]) -> Vec<f32> {
    let w = feat.w;
    let h = feat.h;
    let n = w * h;

    // Estimate mean sky color for specular reflection matching.
    let mut sky_sum = [0.0f32; 3];
    let mut sky_w = 0.0f32;
    for i in 0..n {
        if sky[i] > 0.60 {
            let wt = sky[i];
            sky_sum[0] += feat.rgb[i][0] * wt;
            sky_sum[1] += feat.rgb[i][1] * wt;
            sky_sum[2] += feat.rgb[i][2] * wt;
            sky_w += wt;
        }
    }
    let has_sky = sky_w >= (n as f32 * 0.02);
    let sky_mean = if has_sky {
        [sky_sum[0] / sky_w, sky_sum[1] / sky_w, sky_sum[2] / sky_w]
    } else {
        [0.55, 0.62, 0.72]
    };
    let sky_lum = (0.299 * sky_mean[0] + 0.587 * sky_mean[1] + 0.114 * sky_mean[2]).max(0.15);

    let stat_r = (w.min(h) / 32).clamp(2, 6);
    let local_gx = box_blur(&feat.grad_x, w, h, stat_r);
    let local_gy = box_blur(&feat.grad_y, w, h, stat_r);
    let broad_gx = box_blur(&feat.grad_x, w, h, (stat_r * 2).clamp(3, 12));

    let inv_h = 1.0 / (h.saturating_sub(1)).max(1) as f32;
    let mut raw = vec![0.0f32; n];
    let mut non_sky_buf = vec![0.0f32; n];
    let mut not_veg_buf = vec![0.0f32; n];

    for y in 0..h {
        let y_norm = y as f32 * inv_h;
        let v_prior = smoothstep(0.32, 0.44, y_norm);

        for x in 0..w {
            let i = y * w + x;
            let non_sky = smoothstep(0.60, 0.12, sky[i]);
            non_sky_buf[i] = non_sky;

            let [r, g, b] = feat.rgb[i];
            let lum = feat.luma[i];
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            let sat = max_c - min_c;

            // Low green-vegetation excess (allows teal/turquoise where B ~= G).
            let veg_excess = (g - r.max(b)).max(0.0);
            let not_veg = 1.0 - smoothstep(0.03, 0.11, veg_excess);
            not_veg_buf[i] = not_veg;

            if non_sky <= 1e-3 || v_prior <= 1e-3 || not_veg <= 1e-3 {
                continue;
            }

            // Calm or horizontally rippled surface: low horizontal change (|Gx|),
            // moderate-to-low vertical change (|Gy|).
            let horiz_smooth = 1.0 - smoothstep(0.020, 0.085, local_gx[i]);
            let calm_vert = 1.0 - smoothstep(0.055, 0.15, local_gy[i]);
            let ripple_aniso = smoothstep(-0.015, 0.025, local_gy[i] - local_gx[i] * 0.75)
                * (1.0 - smoothstep(0.09, 0.18, local_gy[i]));
            let surface_score =
                horiz_smooth * (0.78 * calm_vert + 0.22 * calm_vert.max(ripple_aniso));

            // Cool blue / teal / cyan water signature.
            let cool_water = smoothstep(0.02, 0.14, b - r)
                * smoothstep(-0.03, 0.08, b - g * 0.85)
                * smoothstep(0.04, 0.14, b);

            // Neutral specular sky-reflection signature (requires broad horizontal smoothness
            // so vertical architectural facades do not false-trigger).
            let no_nearby_vert = 1.0 - smoothstep(0.014, 0.048, broad_gx[i]);
            let sky_refl = if has_sky {
                let lum_ratio = lum / sky_lum;
                let refl_lum_ok =
                    smoothstep(0.32, 0.55, lum_ratio) * smoothstep(1.25, 1.05, lum_ratio);
                let l_safe = lum.max(0.08);
                let refl_diff = ((r / l_safe - sky_mean[0] / sky_lum).powi(2)
                    + (g / l_safe - sky_mean[1] / sky_lum).powi(2)
                    + (b / l_safe - sky_mean[2] / sky_lum).powi(2))
                .sqrt();
                refl_lum_ok
                    * (1.0 - smoothstep(0.22, 0.55, refl_diff))
                    * no_nearby_vert
                    * smoothstep(0.42, 0.55, y_norm)
            } else {
                0.0
            };

            let neutral_spec = (1.0 - smoothstep(0.08, 0.20, sat))
                * smoothstep(0.45, 0.65, lum)
                * smoothstep(-0.02, 0.04, b - r)
                * no_nearby_vert
                * smoothstep(0.48, 0.62, y_norm);

            let chroma_score = cool_water.max(sky_refl * 0.92).max(neutral_spec * 0.85);
            raw[i] = (non_sky * v_prior * surface_score * not_veg * chroma_score).clamp(0.0, 1.0);
        }
    }

    // Spatial coherence pass to unify contiguous water bodies and reject isolated specks.
    let coh_r = (w.min(h) / 24).clamp(2, 6);
    let coh = box_blur(&raw, w, h, coh_r);
    let mut coherent = vec![0.0f32; n];
    for i in 0..n {
        coherent[i] =
            ((0.65 * raw[i] + 0.35 * coh[i]) * non_sky_buf[i] * not_veg_buf[i]).clamp(0.0, 1.0);
    }

    let refine_r = (w.min(h) / 40).clamp(2, 6);
    let guided = guided_filter(&feat.luma, &coherent, w, h, refine_r, 0.0025);
    guided
        .into_iter()
        .enumerate()
        .map(|(i, v)| smoothstep(0.24, 0.66, v) * smoothstep(0.72, 0.22, sky[i]))
        .collect()
}

/// Offline AI Landscape Vegetation segmentation:
/// Excludes sky; combines Excess Green (`2G - R - B`), normalized Green-Red difference
/// `(G - R) / (G + R + eps)`, foliage hue/chroma window (including deep pine greens and warm
/// olive/autumn foliage while rejecting neutral concrete/gray and blue sky/water), and
/// organic texture with guided edge refinement.
pub(super) fn compute_landscape_vegetation_mask(feat: &FeatureImage, sky: &[f32]) -> Vec<f32> {
    let w = feat.w;
    let h = feat.h;
    let n = w * h;

    let (v_dens, h_dens, _d_dens) = compute_orthogonal_structure(feat);
    let mut raw = vec![0.0f32; n];

    for i in 0..n {
        let non_sky = smoothstep(0.60, 0.12, sky[i]);
        if non_sky <= 1e-3 {
            continue;
        }

        let [r, g, b] = feat.rgb[i];
        let max_c = r.max(g).max(b);
        let min_c = r.min(g).min(b);
        let sat = max_c - min_c;
        let hsv_sat = if max_c > 1e-4 { sat / max_c } else { 0.0 };

        // Reject neutral concrete/gray and bright blue sky / teal-blue water.
        let has_chroma = smoothstep(0.12, 0.26, hsv_sat) * smoothstep(0.025, 0.065, sat);
        let not_blue = 1.0 - smoothstep(-0.01, 0.09, b - g);

        // Botanical indices: Excess Green (absolute + brightness-normalized for deep pines) & NGRDI.
        let exg = 2.0 * g - r - b;
        let exg_norm = exg / (r + g + b + 0.08);
        let exg_score = smoothstep(0.03, 0.17, exg)
            .max(smoothstep(0.10, 0.30, exg_norm) * smoothstep(0.03, 0.09, g));

        let ngrdi = (g - r) / (g + r + 0.02);
        let ngrdi_score = smoothstep(0.01, 0.20, ngrdi);

        let hue = rgb_hue_deg(r, g, b);

        // 1. Lush greens & deep pine needles (hue ~68°..162°).
        let green_hue = smoothstep(56.0, 74.0, hue) * (1.0 - smoothstep(152.0, 172.0, hue));
        let green_foliage = green_hue
            * has_chroma
            * not_blue
            * (0.45 * exg_score + 0.35 * ngrdi_score + 0.20 * smoothstep(0.02, 0.12, g - b));

        // 2. Warm olive / yellow-green foliage (hue ~48°..78°).
        let olive_hue = smoothstep(42.0, 54.0, hue) * (1.0 - smoothstep(74.0, 88.0, hue));
        let olive_foliage = olive_hue
            * smoothstep(0.22, 0.40, hsv_sat)
            * smoothstep(0.06, 0.14, g - b)
            * (0.55 + 0.45 * smoothstep(0.010, 0.045, feat.texture[i]));

        // 3. Textured warm autumn gold/amber foliage (hue ~24°..52°); requires organic texture
        // and low orthogonal grid density so smooth brick/terracotta facades stay excluded.
        let autumn_hue = smoothstep(20.0, 28.0, hue) * (1.0 - smoothstep(48.0, 58.0, hue));
        let not_ortho_wall = 1.0 - smoothstep(0.012, 0.036, (v_dens[i] * h_dens[i]).sqrt());
        let autumn_foliage = autumn_hue
            * smoothstep(0.38, 0.58, hsv_sat)
            * smoothstep(0.16, 0.32, sat)
            * smoothstep(0.018, 0.055, feat.texture[i])
            * not_ortho_wall;

        let tex_boost = 0.80 + 0.20 * smoothstep(0.008, 0.045, feat.texture[i]);
        let botanical = (green_foliage * tex_boost)
            .max(olive_foliage * 0.92)
            .max(autumn_foliage * 0.88);

        raw[i] = (non_sky * botanical).clamp(0.0, 1.0);
    }

    let refine_r = (w.min(h) / 44).clamp(2, 5);
    let guided = guided_filter(&feat.luma, &raw, w, h, refine_r, 0.0020);
    guided
        .into_iter()
        .enumerate()
        .map(|(i, v)| smoothstep(0.22, 0.65, v) * smoothstep(0.72, 0.22, sky[i]))
        .collect()
}

/// Offline AI Landscape Architecture segmentation:
/// Excludes sky and strong green vegetation; detects strong orthogonal (horizontal + vertical)
/// edge density via Sobel `|Gx|`, `|Gy|` structure alignment combined with concrete/stone/brick/
/// glass facade plausibility, grows cleanly across bounded structural blocks, and edge-refines.
pub(super) fn compute_landscape_architecture_mask(feat: &FeatureImage, sky: &[f32]) -> Vec<f32> {
    let w = feat.w;
    let h = feat.h;
    let n = w * h;

    let (v_dens, h_dens, d_dens) = compute_orthogonal_structure(feat);

    let mut seed_score = vec![0.0f32; n];
    let mut material_buf = vec![0.0f32; n];
    let mut not_veg_buf = vec![0.0f32; n];

    for i in 0..n {
        let non_sky = smoothstep(0.60, 0.12, sky[i]);
        let [r, g, b] = feat.rgb[i];
        let lum = feat.luma[i];
        let max_c = r.max(g).max(b);
        let min_c = r.min(g).min(b);
        let sat = max_c - min_c;

        // Exclude strong green vegetation.
        let green_dom = (g - r.max(b)).max(0.0);
        let exg = 2.0 * g - r - b;
        let not_veg =
            (1.0 - smoothstep(0.04, 0.14, green_dom)) * (1.0 - smoothstep(0.08, 0.24, exg));
        not_veg_buf[i] = not_veg;

        // Facade materials: low-saturation concrete/stone/glass or warm brick/sandstone.
        let concrete_glass = (1.0 - smoothstep(0.24, 0.46, sat)) * smoothstep(0.03, 0.12, lum);
        let brick_stone = smoothstep(0.02, 0.16, r - b)
            * (1.0 - smoothstep(0.44, 0.68, sat))
            * smoothstep(0.06, 0.18, lum);
        let material_ok = concrete_glass.max(brick_stone) * not_veg;
        material_buf[i] = material_ok;

        if non_sky <= 1e-3 || material_ok <= 1e-3 {
            continue;
        }

        // Orthogonal rectilinear structure: co-occurring horizontal + vertical edges dominating
        // diagonal/organic edge energy.
        let hv_geo = (v_dens[i] * h_dens[i]).sqrt();
        let hv_cooccur = smoothstep(0.005, 0.026, hv_geo);
        let ortho_sum = v_dens[i] + h_dens[i];
        let ortho_strength = smoothstep(0.012, 0.055, ortho_sum);
        let rect_ratio = ortho_sum / (ortho_sum + 1.8 * d_dens[i] + 0.006);
        let rect_purity = smoothstep(0.54, 0.80, rect_ratio);

        let ortho_score = (0.65 * hv_cooccur + 0.35 * ortho_strength) * rect_purity;
        seed_score[i] = (non_sky * material_ok * ortho_score).clamp(0.0, 1.0);
    }

    // Grow cleanly across bounded uniform facade blocks from high-confidence structural seeds.
    let mut grown = seed_score.clone();
    let mut visited = vec![false; n];
    let mut queue: VecDeque<(usize, [f32; 3], u16)> = VecDeque::new();
    let max_dist = (w.min(h) / 5).clamp(8, 36) as u16;

    for i in 0..n {
        if seed_score[i] >= 0.48 {
            visited[i] = true;
            grown[i] = grown[i].max(0.86);
            queue.push_back((i, feat.rgb[i], 0));
        }
    }

    while let Some((cur, seed_rgb, dist)) = queue.pop_front() {
        if dist >= max_dist {
            continue;
        }
        let cx = cur % w;
        let cy = cur / w;
        let cur_rgb = feat.rgb[cur];

        let neighbors = [
            (cx > 0).then(|| cur - 1),
            (cx + 1 < w).then(|| cur + 1),
            (cy > 0).then(|| cur - w),
            (cy + 1 < h).then(|| cur + w),
        ];

        for next in neighbors.into_iter().flatten() {
            if visited[next] || sky[next] >= 0.45 || material_buf[next] < 0.45 {
                continue;
            }
            let next_rgb = feat.rgb[next];
            let step_diff = rgb_dist(cur_rgb, next_rgb);
            let origin_diff = rgb_dist(seed_rgb, next_rgb);

            let smooth_panel = step_diff < 0.09 && origin_diff < 0.16 && feat.grad[next] < 0.14;
            let structural_link = seed_score[next] >= 0.30 && step_diff < 0.20;
            if !smooth_panel && !structural_link {
                continue;
            }

            visited[next] = true;
            let falloff = 1.0 - 0.22 * (dist as f32 / max_dist as f32);
            let fill_val = (0.80 * material_buf[next] * falloff).clamp(0.0, 1.0);
            grown[next] = grown[next].max(fill_val);
            queue.push_back((next, seed_rgb, dist + 1));
        }
    }

    let refine_r = (w.min(h) / 44).clamp(2, 5);
    let guided = guided_filter(&feat.luma, &grown, w, h, refine_r, 0.0020);
    guided
        .into_iter()
        .enumerate()
        .map(|(i, v)| smoothstep(0.22, 0.64, v) * smoothstep(0.72, 0.22, sky[i]) * not_veg_buf[i])
        .collect()
}
