//! Guided and automatic Upright perspective & horizon leveling solver.
//!
//! Computes `straighten_deg`, `vertical_perspective`, and `horizontal_perspective`
//! compatible with [`crate::geometry_inverse_homography`].

/// A user-drawn guide line in normalized `[0.0, 1.0]` image coordinates
/// (`x` left-to-right, `y` top-to-bottom).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct UprightLine {
    pub start: [f32; 2],
    pub end: [f32; 2],
}

/// Solved Upright geometry correction parameters.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct UprightSolution {
    /// Horizon/roll straighten angle in degrees.
    pub straighten_deg: f32,
    /// Vertical keystone perspective correction (`-100.0..=100.0`).
    pub vertical_perspective: f32,
    /// Horizontal perspective correction (`-100.0..=100.0`).
    pub horizontal_perspective: f32,
    /// Confidence score in `0.0..=1.0`.
    pub confidence: f32,
}

/// Homography sensitivity factor matching [`crate::geometry_inverse_homography`]
/// (`pv = perspective_v * 0.0045`, `ph = perspective_h * 0.0045`).
const PERSPECTIVE_HOMOGRAPHY_SCALE: f32 = 0.0045;

/// Minimum normalized squared length for a non-degenerate guide line.
const MIN_LINE_LEN_SQ: f32 = 1e-6;

/// Minimum horizontal/vertical separation between paired guides to solve keystone perspective.
const MIN_GUIDE_SEPARATION: f32 = 0.08;

/// Maximum angle magnitude (degrees) accumulated by the Auto Upright edge histograms.
const AUTO_HIST_MAX_DEG: f32 = 18.0;
/// Bin width (degrees) for the Auto Upright edge histograms.
const AUTO_HIST_STEP_DEG: f32 = 0.5;
/// Number of histogram bins covering `[-18°, +18°]` inclusive at `0.5°` steps.
const AUTO_HIST_BINS: usize = 73;

#[derive(Debug, Clone, Copy)]
struct ClassifiedGuide {
    /// Signed tilt angle in radians wrapped to `[-pi/4, pi/4]`.
    /// - Horizontal guides: `atan2(dy, dx)` with `dx > 0`.
    /// - Vertical guides: `atan2(dx, dy)` with `dy > 0`.
    tilt_rad: f32,
    /// Midpoint coordinate along the perpendicular axis (`mid_y` for horizontal, `mid_x` for vertical).
    perp_pos: f32,
    /// Normalized Euclidean length of the guide (used as weight).
    length: f32,
}

/// Solves guided Upright straighten and keystone perspective corrections from user-drawn
/// horizontal and/or vertical guide lines in normalized `[0, 1]` coordinates.
///
/// - Each non-degenerate line is classified as **vertical** (`|dy| > |dx|`) or
///   **horizontal** (`|dx| >= |dy|`).
/// - **Horizontal guides** compute signed tilt relative to horizontal (`atan2(dy, dx)`
///   wrapped to `[-45°, 45°]`); their weighted mean determines `straighten_deg`
///   (clamped `-15..=15`). When `>= 2` horizontal guides are separated vertically
///   (`y_bottom - y_top > 0.08`), their angular divergence vs vertical separation
///   determines `horizontal_perspective` (clamped `-100..=100`).
/// - **Vertical guides** compute signed tilt relative to vertical (`atan2(dx, dy)`
///   wrapped to `[-45°, 45°]`). A single vertical guide (with no horizontal guides)
///   corrects `straighten_deg`; `>= 2` horizontally separated vertical guides
///   (`x_right - x_left > 0.08`) compute exact `vertical_perspective` keystone
///   correction (clamped `-100..=100`) and refine `straighten_deg` via their mean lean.
pub fn solve_guided_upright(lines: &[UprightLine]) -> UprightSolution {
    let mut horiz: Vec<ClassifiedGuide> = Vec::new();
    let mut vert: Vec<ClassifiedGuide> = Vec::new();

    for line in lines {
        if !line.start[0].is_finite()
            || !line.start[1].is_finite()
            || !line.end[0].is_finite()
            || !line.end[1].is_finite()
        {
            continue;
        }
        let raw_dx = line.end[0] - line.start[0];
        let raw_dy = line.end[1] - line.start[1];
        let len_sq = raw_dx * raw_dx + raw_dy * raw_dy;
        if len_sq < MIN_LINE_LEN_SQ {
            continue;
        }
        let length = len_sq.sqrt();

        if raw_dy.abs() > raw_dx.abs() {
            // Vertical guide: orient top-to-bottom (dy > 0) so atan2(dx, dy) is in [-45°, 45°].
            let (dx, dy) = if raw_dy < 0.0 {
                (-raw_dx, -raw_dy)
            } else {
                (raw_dx, raw_dy)
            };
            let tilt_rad = wrap_quarter_turn(dx.atan2(dy));
            let mid_x = 0.5 * (line.start[0] + line.end[0]);
            vert.push(ClassifiedGuide {
                tilt_rad,
                perp_pos: mid_x,
                length,
            });
        } else {
            // Horizontal guide: orient left-to-right (dx > 0) so atan2(dy, dx) is in [-45°, 45°].
            let (dx, dy) = if raw_dx < 0.0 {
                (-raw_dx, -raw_dy)
            } else {
                (raw_dx, raw_dy)
            };
            let tilt_rad = wrap_quarter_turn(dy.atan2(dx));
            let mid_y = 0.5 * (line.start[1] + line.end[1]);
            horiz.push(ClassifiedGuide {
                tilt_rad,
                perp_pos: mid_y,
                length,
            });
        }
    }

    if horiz.is_empty() && vert.is_empty() {
        return UprightSolution::default();
    }

    // Horizontal guides -> straighten estimate + optional horizontal perspective.
    let mut h_straighten: Option<(f32, f32)> = None;
    let mut horizontal_perspective = 0.0f32;
    let mut has_h_persp = false;

    if !horiz.is_empty() {
        let total_len: f32 = horiz.iter().map(|g| g.length).sum();
        let weighted_angle_deg: f32 = horiz
            .iter()
            .map(|g| g.tilt_rad.to_degrees() * g.length)
            .sum::<f32>()
            / total_len.max(1e-6);

        let mut h_str = weighted_angle_deg;

        if horiz.len() >= 2
            && let Some((slope_rate, center_slope)) = fit_perspective_slope(&horiz)
        {
            // For output horizontal lines y_B > y_T:
            // d/dx(src_y_B - src_y_T) = -(y_B - y_T) * ph, with ph = perspective_h * 0.0045.
            let ph = -slope_rate;
            horizontal_perspective = (ph / PERSPECTIVE_HOMOGRAPHY_SCALE).clamp(-100.0, 100.0);
            // Mean tilt evaluated at frame vertical center (y = 0.5) removes off-center bias.
            h_str = center_slope.atan().to_degrees();
            has_h_persp = true;
        }

        h_straighten = Some((h_str, total_len));
    }

    // Vertical guides -> optional vertical keystone perspective + straighten estimate.
    let mut v_straighten: Option<(f32, f32)> = None;
    let mut vertical_perspective = 0.0f32;
    let mut has_v_persp = false;

    if !vert.is_empty() {
        let total_len: f32 = vert.iter().map(|g| g.length).sum();
        // A scene rotated CW by +theta shifts vertical lines to dx/dy = -tan(theta),
        // so straighten_deg = -tilt_deg.
        let mean_tilt_deg: f32 = vert
            .iter()
            .map(|g| g.tilt_rad.to_degrees() * g.length)
            .sum::<f32>()
            / total_len.max(1e-6);

        if vert.len() == 1 {
            if horiz.is_empty() {
                v_straighten = Some((-mean_tilt_deg, total_len));
            }
        } else if let Some((slope_rate, center_slope)) = fit_perspective_slope(&vert) {
            // For output vertical lines x_R > x_L:
            // d/dy(src_x_R - src_x_L) = -(x_R - x_L) * pv, with pv = perspective_v * 0.0045.
            let pv = -slope_rate;
            vertical_perspective = (pv / PERSPECTIVE_HOMOGRAPHY_SCALE).clamp(-100.0, 100.0);
            let refined_deg = -center_slope.atan().to_degrees();
            v_straighten = Some((refined_deg, total_len));
            has_v_persp = true;
        } else {
            // Vertical guides are nearly collinear horizontally; still refine straighten.
            v_straighten = Some((-mean_tilt_deg, total_len));
        }
    }

    let straighten_deg = match (h_straighten, v_straighten) {
        (Some((hs, hw)), Some((vs, vw))) => {
            let denom = (hw + vw).max(1e-6);
            ((hs * hw + vs * vw) / denom).clamp(-15.0, 15.0)
        }
        (Some((hs, _)), None) => hs.clamp(-15.0, 15.0),
        (None, Some((vs, _))) => vs.clamp(-15.0, 15.0),
        (None, None) => 0.0,
    };

    // Confidence scales with guide count, normalized length coverage, and perspective pairing.
    let guide_count = horiz.len() + vert.len();
    let total_length: f32 = horiz
        .iter()
        .chain(vert.iter())
        .map(|g| g.length)
        .sum::<f32>();
    let length_factor = (total_length / 0.35).clamp(0.25, 1.0);
    let base_conf = match guide_count {
        0 => 0.0,
        1 => 0.72,
        2 => 0.88,
        _ => 0.96,
    };
    let persp_bonus = if has_v_persp || has_h_persp {
        0.08
    } else {
        0.0
    };
    let confidence = (base_conf * length_factor + persp_bonus).clamp(0.0, 1.0);

    UprightSolution {
        straighten_deg,
        vertical_perspective,
        horizontal_perspective,
        confidence,
    }
}

/// Automatically detects horizon roll (`straighten_deg`, clamped `-10..=10`) and
/// vertical keystone convergence (`vertical_perspective`, clamped `-60..=60`)
/// directly from a 16-bit RGBA image buffer.
///
/// Downsamples the image to a `<= 256 px` luminance grid, computes Sobel `(gx, gy)`
/// gradients, accumulates weighted orientation histograms for near-horizontal edges
/// (`±18°`) and left-half vs right-half near-vertical edges (`±18°`), and extracts
/// dominant peaks with sub-bin parabolic refinement.
pub fn detect_auto_upright(rgba16: &[u16], width: u32, height: u32) -> UprightSolution {
    let expected_samples = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    if width < 8 || height < 8 || rgba16.len() < expected_samples {
        return UprightSolution::default();
    }

    let (grid, gw, gh) = downsample_luminance_grid(rgba16, width, height, 256);
    if gw < 6 || gh < 6 {
        return UprightSolution::default();
    }

    let mut horiz_hist = [0.0f32; AUTO_HIST_BINS];
    let mut vert_left_hist = [0.0f32; AUTO_HIST_BINS];
    let mut vert_right_hist = [0.0f32; AUTO_HIST_BINS];
    let mut vert_left_u_sum = [0.0f32; AUTO_HIST_BINS];
    let mut vert_right_u_sum = [0.0f32; AUTO_HIST_BINS];

    let mid_x = gw / 2;
    let grad_threshold = 0.04f32;

    for y in 1..(gh - 1) {
        let row_prev = (y - 1) * gw;
        let row_curr = y * gw;
        let row_next = (y + 1) * gw;

        for x in 1..(gw - 1) {
            let tl = grid[row_prev + x - 1];
            let t = grid[row_prev + x];
            let tr = grid[row_prev + x + 1];
            let l = grid[row_curr + x - 1];
            let r = grid[row_curr + x + 1];
            let bl = grid[row_next + x - 1];
            let b = grid[row_next + x];
            let br = grid[row_next + x + 1];

            let gx = (-tl + tr - 2.0 * l + 2.0 * r - bl + br) * 0.25;
            let gy = (-tl - 2.0 * t - tr + bl + 2.0 * b + br) * 0.25;
            let mag = gx.hypot(gy);
            if mag < grad_threshold {
                continue;
            }

            if gy.abs() >= gx.abs() {
                // Near-horizontal edge: edge tangent angle dy/dx = -gx / gy.
                let angle_deg = (-gx / gy).atan().to_degrees();
                if angle_deg.abs() <= AUTO_HIST_MAX_DEG {
                    accumulate_hist(&mut horiz_hist, angle_deg, mag);
                }
            } else {
                // Near-vertical edge: edge tangent angle dx/dy = -gy / gx.
                let angle_deg = (-gy / gx).atan().to_degrees();
                if angle_deg.abs() <= AUTO_HIST_MAX_DEG {
                    let u = (x as f32 + 0.5) / gw as f32;
                    if x < mid_x {
                        accumulate_hist_with_pos(
                            &mut vert_left_hist,
                            &mut vert_left_u_sum,
                            angle_deg,
                            mag,
                            u,
                        );
                    } else {
                        accumulate_hist_with_pos(
                            &mut vert_right_hist,
                            &mut vert_right_u_sum,
                            angle_deg,
                            mag,
                            u,
                        );
                    }
                }
            }
        }
    }

    let mut vert_all_hist = [0.0f32; AUTO_HIST_BINS];
    for i in 0..AUTO_HIST_BINS {
        vert_all_hist[i] = vert_left_hist[i] + vert_right_hist[i];
    }

    let min_edge_weight = ((gw * gh) as f32).sqrt() * 0.35;
    let h_peak = find_dominant_peak(&horiz_hist, min_edge_weight);
    let vl_peak = find_dominant_peak(&vert_left_hist, min_edge_weight * 0.45);
    let vr_peak = find_dominant_peak(&vert_right_hist, min_edge_weight * 0.45);
    let va_peak = find_dominant_peak(&vert_all_hist, min_edge_weight);

    let mut vertical_perspective = 0.0f32;
    let mut v_straighten_est: Option<(f32, f32)> = None;
    let mut persp_strength = 0.0f32;

    if let (Some(lp), Some(rp)) = (vl_peak, vr_peak) {
        let u_left = peak_mean_position(&vert_left_hist, &vert_left_u_sum, lp.bin_idx, 0.25);
        let u_right = peak_mean_position(&vert_right_hist, &vert_right_u_sum, rp.bin_idx, 0.75);
        let sep = u_right - u_left;

        if sep > MIN_GUIDE_SEPARATION {
            // Convert square-pixel slope dx_px/dy_px to normalized UV slope du/dv = (dx/dy) * (H/W).
            let aspect_inv = gh as f32 / gw as f32;
            let slope_l = lp.angle_deg.to_radians().tan() * aspect_inv;
            let slope_r = rp.angle_deg.to_radians().tan() * aspect_inv;
            let pv = -(slope_r - slope_l) / sep;
            vertical_perspective = (pv / PERSPECTIVE_HOMOGRAPHY_SCALE).clamp(-60.0, 60.0);

            // Evaluate the interpolated vertical lean at u = 0.5 to separate roll from keystone.
            let t_center = (0.5 - u_left) / sep;
            let center_slope_norm = slope_l + (slope_r - slope_l) * t_center;
            let center_angle_deg = (center_slope_norm / aspect_inv).atan().to_degrees();
            persp_strength = lp.strength.min(rp.strength);
            v_straighten_est = Some((-center_angle_deg, persp_strength));
        }
    }

    if v_straighten_est.is_none()
        && let Some(vp) = va_peak
    {
        v_straighten_est = Some((-vp.angle_deg, vp.strength));
    }

    let h_straighten_est = h_peak.map(|hp| (hp.angle_deg, hp.strength));

    let (straighten_raw, best_strength) = match (h_straighten_est, v_straighten_est) {
        (Some((ha, hs)), Some((va, vs))) => {
            let denom = (hs + vs).max(1e-6);
            ((ha * hs + va * vs) / denom, hs.max(vs))
        }
        (Some((ha, hs)), None) => (ha, hs),
        (None, Some((va, vs))) => (va, vs),
        (None, None) => return UprightSolution::default(),
    };

    let overall_strength = best_strength.max(persp_strength);
    let confidence = overall_strength.clamp(0.0, 1.0);
    if confidence < 0.08 {
        return UprightSolution::default();
    }

    UprightSolution {
        straighten_deg: straighten_raw.clamp(-10.0, 10.0),
        vertical_perspective: vertical_perspective.clamp(-60.0, 60.0),
        horizontal_perspective: 0.0,
        confidence,
    }
}

/// Wraps an angle in radians into `[-pi/4, pi/4]`.
#[inline]
fn wrap_quarter_turn(mut rad: f32) -> f32 {
    let half_pi = std::f32::consts::FRAC_PI_2;
    let quarter_pi = std::f32::consts::FRAC_PI_4;
    while rad > quarter_pi {
        rad -= half_pi;
    }
    while rad < -quarter_pi {
        rad += half_pi;
    }
    rad
}

/// Fits `tan(tilt_rad) = slope_rate * (perp_pos - 0.5) + center_slope` across `guides`
/// using length-weighted least squares.
///
/// Returns `Some((slope_rate, center_slope))` only when the perpendicular span across
/// guides exceeds [`MIN_GUIDE_SEPARATION`].
fn fit_perspective_slope(guides: &[ClassifiedGuide]) -> Option<(f32, f32)> {
    let mut min_p = f32::INFINITY;
    let mut max_p = f32::NEG_INFINITY;
    for g in guides {
        min_p = min_p.min(g.perp_pos);
        max_p = max_p.max(g.perp_pos);
    }
    if max_p - min_p <= MIN_GUIDE_SEPARATION {
        return None;
    }

    let mut sum_w = 0.0f64;
    let mut sum_wx = 0.0f64;
    let mut sum_wy = 0.0f64;
    for g in guides {
        let w = f64::from(g.length.max(1e-4));
        let x = f64::from(g.perp_pos) - 0.5;
        let y = f64::from(g.tilt_rad.tan());
        sum_w += w;
        sum_wx += w * x;
        sum_wy += w * y;
    }
    if sum_w <= 1e-9 {
        return None;
    }
    let mean_x = sum_wx / sum_w;
    let mean_y = sum_wy / sum_w;

    let mut sxx = 0.0f64;
    let mut sxy = 0.0f64;
    for g in guides {
        let w = f64::from(g.length.max(1e-4));
        let dx = (f64::from(g.perp_pos) - 0.5) - mean_x;
        let dy = f64::from(g.tilt_rad.tan()) - mean_y;
        sxx += w * dx * dx;
        sxy += w * dx * dy;
    }
    if sxx <= 1e-9 {
        return None;
    }

    let slope_rate = sxy / sxx;
    let center_slope = mean_y - slope_rate * mean_x;
    Some((slope_rate as f32, center_slope as f32))
}

/// Area-averaged box downsample from 16-bit RGBA to a `[0.0, 1.0]` luminance grid
/// with `max(gw, gh) <= max_dim`.
fn downsample_luminance_grid(
    rgba16: &[u16],
    width: u32,
    height: u32,
    max_dim: u32,
) -> (Vec<f32>, usize, usize) {
    let w = width as usize;
    let h = height as usize;
    let max_side = width.max(height);
    let (gw, gh) = if max_side <= max_dim {
        (w, h)
    } else {
        let scale = max_dim as f64 / max_side as f64;
        (
            ((width as f64 * scale).round() as usize).clamp(4, max_dim as usize),
            ((height as f64 * scale).round() as usize).clamp(4, max_dim as usize),
        )
    };

    let mut grid = vec![0.0f32; gw * gh];
    let inv_u16 = 1.0 / 65_535.0f32;

    if gw == w && gh == h {
        for (dst, px) in grid.iter_mut().zip(rgba16.as_chunks::<4>().0) {
            let r = px[0] as f32 * inv_u16;
            let g = px[1] as f32 * inv_u16;
            let b = px[2] as f32 * inv_u16;
            *dst = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        }
        return (grid, gw, gh);
    }

    for gy in 0..gh {
        let y0 = (gy * h) / gh;
        let y1 = (((gy + 1) * h) / gh).max(y0 + 1).min(h);
        for gx in 0..gw {
            let x0 = (gx * w) / gw;
            let x1 = (((gx + 1) * w) / gw).max(x0 + 1).min(w);

            let mut sum = 0.0f32;
            let mut count = 0u32;
            for sy in y0..y1 {
                let row = sy * w;
                for sx in x0..x1 {
                    let idx = (row + sx) * 4;
                    let r = rgba16[idx] as f32 * inv_u16;
                    let g = rgba16[idx + 1] as f32 * inv_u16;
                    let b = rgba16[idx + 2] as f32 * inv_u16;
                    sum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
                    count += 1;
                }
            }
            grid[gy * gw + gx] = if count > 0 { sum / count as f32 } else { 0.0 };
        }
    }

    (grid, gw, gh)
}

#[inline]
fn accumulate_hist(hist: &mut [f32; AUTO_HIST_BINS], angle_deg: f32, weight: f32) {
    let pos = (angle_deg + AUTO_HIST_MAX_DEG) / AUTO_HIST_STEP_DEG;
    let idx0 = (pos.floor() as isize).clamp(0, (AUTO_HIST_BINS - 1) as isize) as usize;
    let frac = (pos - idx0 as f32).clamp(0.0, 1.0);
    hist[idx0] += weight * (1.0 - frac);
    if idx0 + 1 < AUTO_HIST_BINS {
        hist[idx0 + 1] += weight * frac;
    }
}

#[inline]
fn accumulate_hist_with_pos(
    hist: &mut [f32; AUTO_HIST_BINS],
    u_sum: &mut [f32; AUTO_HIST_BINS],
    angle_deg: f32,
    weight: f32,
    u: f32,
) {
    let pos = (angle_deg + AUTO_HIST_MAX_DEG) / AUTO_HIST_STEP_DEG;
    let idx0 = (pos.floor() as isize).clamp(0, (AUTO_HIST_BINS - 1) as isize) as usize;
    let frac = (pos - idx0 as f32).clamp(0.0, 1.0);
    let w0 = weight * (1.0 - frac);
    hist[idx0] += w0;
    u_sum[idx0] += w0 * u;
    if idx0 + 1 < AUTO_HIST_BINS {
        let w1 = weight * frac;
        hist[idx0 + 1] += w1;
        u_sum[idx0 + 1] += w1 * u;
    }
}

#[derive(Debug, Clone, Copy)]
struct HistPeak {
    angle_deg: f32,
    bin_idx: usize,
    strength: f32,
}

fn find_dominant_peak(hist: &[f32; AUTO_HIST_BINS], min_total_weight: f32) -> Option<HistPeak> {
    let total: f32 = hist.iter().sum();
    if total < min_total_weight || total <= 1e-5 {
        return None;
    }

    // 3-tap binomial smoothing to stabilize peak finding against grid quantization.
    let mut smooth = [0.0f32; AUTO_HIST_BINS];
    for i in 0..AUTO_HIST_BINS {
        let prev = if i > 0 { hist[i - 1] } else { hist[i] };
        let next = if i + 1 < AUTO_HIST_BINS {
            hist[i + 1]
        } else {
            hist[i]
        };
        smooth[i] = 0.25 * prev + 0.5 * hist[i] + 0.25 * next;
    }

    let mut best_idx = 0usize;
    let mut best_val = 0.0f32;
    for (i, &v) in smooth.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    if best_val <= 1e-6 {
        return None;
    }

    // Parabolic sub-bin interpolation around the dominant peak.
    let mut sub_offset = 0.0f32;
    if best_idx > 0 && best_idx + 1 < AUTO_HIST_BINS {
        let y_l = smooth[best_idx - 1];
        let y_c = smooth[best_idx];
        let y_r = smooth[best_idx + 1];
        let denom = y_l - 2.0 * y_c + y_r;
        if denom.abs() > 1e-6 {
            sub_offset = (0.5 * (y_l - y_r) / denom).clamp(-0.5, 0.5);
        }
    }

    let angle_deg = -AUTO_HIST_MAX_DEG + (best_idx as f32 + sub_offset) * AUTO_HIST_STEP_DEG;

    // Measure peak prominence: ratio of peak energy within ±1.5° (3 bins) vs mean bin density.
    let lo = best_idx.saturating_sub(3);
    let hi = (best_idx + 3).min(AUTO_HIST_BINS - 1);
    let peak_band: f32 = smooth[lo..=hi].iter().sum();
    let concentration = (peak_band / total).clamp(0.0, 1.0);
    let mean_bin = total / AUTO_HIST_BINS as f32;
    let snr = ((best_val / mean_bin.max(1e-6) - 1.5) / 8.0).clamp(0.0, 1.0);
    let weight_factor = (total / (min_total_weight * 3.0)).clamp(0.0, 1.0);
    let strength = (0.55 * snr + 0.45 * concentration) * weight_factor;

    if strength < 0.08 {
        return None;
    }

    Some(HistPeak {
        angle_deg,
        bin_idx: best_idx,
        strength,
    })
}

fn peak_mean_position(
    hist: &[f32; AUTO_HIST_BINS],
    u_sum: &[f32; AUTO_HIST_BINS],
    bin_idx: usize,
    fallback: f32,
) -> f32 {
    let lo = bin_idx.saturating_sub(2);
    let hi = (bin_idx + 2).min(AUTO_HIST_BINS - 1);
    let mut w = 0.0f32;
    let mut u = 0.0f32;
    for i in lo..=hi {
        w += hist[i];
        u += u_sum[i];
    }
    if w > 1e-6 { u / w } else { fallback }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry_inverse_homography;
    use rawr_core::GeometrySettings;

    fn apply_homography(h: &[[f32; 4]; 3], uv: [f32; 2]) -> [f32; 2] {
        let x = h[0][0] * uv[0] + h[0][1] * uv[1] + h[0][2];
        let y = h[1][0] * uv[0] + h[1][1] * uv[1] + h[1][2];
        let w = h[2][0] * uv[0] + h[2][1] * uv[1] + h[2][2];
        [x / w, y / w]
    }

    fn make_blank_rgba16(w: u32, h: u32, val: u16) -> Vec<u16> {
        let mut buf = vec![0u16; (w * h * 4) as usize];
        for px in buf.as_chunks_mut::<4>().0 {
            px[0] = val;
            px[1] = val;
            px[2] = val;
            px[3] = u16::MAX;
        }
        buf
    }

    /// Draws an anti-aliased bright line on a dark RGBA16 canvas for synthetic edge tests.
    fn draw_line_rgba16(
        buf: &mut [u16],
        w: u32,
        h: u32,
        start: [f32; 2],
        end: [f32; 2],
        half_width_px: f32,
    ) {
        let x0 = start[0] * w as f32;
        let y0 = start[1] * h as f32;
        let x1 = end[0] * w as f32;
        let y1 = end[1] * h as f32;
        let dx = x1 - x0;
        let dy = y1 - y0;
        let len_sq = (dx * dx + dy * dy).max(1e-6);

        for y in 0..h {
            let py = y as f32 + 0.5;
            for x in 0..w {
                let px = x as f32 + 0.5;
                let t = (((px - x0) * dx + (py - y0) * dy) / len_sq).clamp(0.0, 1.0);
                let cx = x0 + t * dx;
                let cy = y0 + t * dy;
                let dist = (px - cx).hypot(py - cy);
                let alpha = (1.0 - (dist - half_width_px).clamp(0.0, 1.5) / 1.5).clamp(0.0, 1.0);
                if alpha > 0.0 {
                    let idx = ((y * w + x) * 4) as usize;
                    let v = (alpha * 60_000.0) as u16;
                    buf[idx] = buf[idx].max(v);
                    buf[idx + 1] = buf[idx + 1].max(v);
                    buf[idx + 2] = buf[idx + 2].max(v);
                }
            }
        }
    }

    #[test]
    fn guided_upright_handles_empty_and_degenerate_lines() {
        let sol = solve_guided_upright(&[]);
        assert_eq!(sol, UprightSolution::default());

        let deg = solve_guided_upright(&[UprightLine {
            start: [0.5, 0.5],
            end: [0.5, 0.5],
        }]);
        assert_eq!(deg, UprightSolution::default());
    }

    #[test]
    fn guided_upright_solves_horizon_straighten_in_both_directions() {
        let angle_deg = 4.25f32;
        let dy = 0.6 * angle_deg.to_radians().tan();
        let line_lr = UprightLine {
            start: [0.2, 0.5 - 0.5 * dy],
            end: [0.8, 0.5 + 0.5 * dy],
        };
        let line_rl = UprightLine {
            start: line_lr.end,
            end: line_lr.start,
        };

        let sol_lr = solve_guided_upright(&[line_lr]);
        let sol_rl = solve_guided_upright(&[line_rl]);

        assert!(
            (sol_lr.straighten_deg - angle_deg).abs() < 0.05,
            "expected ~{angle_deg}, got {}",
            sol_lr.straighten_deg
        );
        assert!((sol_lr.straighten_deg - sol_rl.straighten_deg).abs() < 1e-4);
        assert_eq!(sol_lr.vertical_perspective, 0.0);
        assert_eq!(sol_lr.horizontal_perspective, 0.0);
        assert!(sol_lr.confidence > 0.6);
    }

    #[test]
    fn guided_upright_solves_dual_vertical_keystone_and_verifies_homography() {
        // Converging architectural walls: narrower at top (y=0.1), wider at bottom (y=0.9).
        let left_wall = UprightLine {
            start: [0.28, 0.10],
            end: [0.22, 0.90],
        };
        let right_wall = UprightLine {
            start: [0.72, 0.10],
            end: [0.78, 0.90],
        };

        let sol = solve_guided_upright(&[left_wall, right_wall]);
        assert!(
            sol.straighten_deg.abs() < 0.05,
            "symmetric converging walls should have ~0 straighten, got {}",
            sol.straighten_deg
        );
        // Expected: slope_L = -0.06/0.8 = -0.075, slope_R = +0.075, sep = 0.50
        // pv = -(0.15 / 0.50) = -0.30 -> perspective_v = -0.30 / 0.0045 = -66.67.
        assert!(
            (sol.vertical_perspective - (-66.6667)).abs() < 0.5,
            "expected ~-66.67, got {}",
            sol.vertical_perspective
        );
        assert!(sol.confidence > 0.85);

        // Verify with geometry_inverse_homography: top width sampled in source is narrower than bottom width!
        let geom = GeometrySettings {
            straighten_deg: sol.straighten_deg,
            perspective_v: sol.vertical_perspective,
            perspective_h: sol.horizontal_perspective,
            ..Default::default()
        };
        let h = geometry_inverse_homography(&geom, 1.0);
        let top_l = apply_homography(&h, [0.25, 0.10]);
        let top_r = apply_homography(&h, [0.75, 0.10]);
        let bot_l = apply_homography(&h, [0.25, 0.90]);
        let bot_r = apply_homography(&h, [0.75, 0.90]);
        let src_top_width = top_r[0] - top_l[0];
        let src_bot_width = bot_r[0] - bot_l[0];
        assert!(
            src_top_width < src_bot_width * 0.85,
            "inverse homography must sample narrower top ({src_top_width}) than bottom ({src_bot_width})"
        );
    }

    #[test]
    fn guided_upright_dual_vertical_with_roll_solves_both_keystone_and_straighten() {
        // Combine +3.0° CW camera roll with converging verticals.
        let roll_deg = 3.0f32;
        let left_tilt = (-5.0 - roll_deg).to_radians();
        let right_tilt = (5.0 - roll_deg).to_radians();
        let dy = 0.7f32;

        let left = UprightLine {
            start: [0.25 - 0.5 * dy * left_tilt.tan(), 0.15],
            end: [0.25 + 0.5 * dy * left_tilt.tan(), 0.85],
        };
        let right = UprightLine {
            start: [0.75 - 0.5 * dy * right_tilt.tan(), 0.15],
            end: [0.75 + 0.5 * dy * right_tilt.tan(), 0.85],
        };

        let sol = solve_guided_upright(&[left, right]);
        assert!(
            (sol.straighten_deg - roll_deg).abs() < 0.2,
            "expected straighten ~{roll_deg}, got {}",
            sol.straighten_deg
        );
        assert!(
            sol.vertical_perspective < -50.0,
            "expected negative vertical keystone correction, got {}",
            sol.vertical_perspective
        );
    }

    #[test]
    fn guided_upright_dual_horizontal_guides_solve_horizontal_perspective() {
        // Facade receding to the right: top slopes down (+3°), bottom slopes up (-3°).
        let dx = 0.6f32;
        let top_dy = dx * 3.0f32.to_radians().tan();
        let bot_dy = dx * (-3.0f32).to_radians().tan();

        let top = UprightLine {
            start: [0.2, 0.25 - 0.5 * top_dy],
            end: [0.8, 0.25 + 0.5 * top_dy],
        };
        let bottom = UprightLine {
            start: [0.2, 0.75 - 0.5 * bot_dy],
            end: [0.8, 0.75 + 0.5 * bot_dy],
        };

        let sol = solve_guided_upright(&[top, bottom]);
        assert!(sol.straighten_deg.abs() < 0.05);
        assert!(
            sol.horizontal_perspective > 30.0,
            "expected positive horizontal perspective, got {}",
            sol.horizontal_perspective
        );
    }

    #[test]
    fn auto_upright_returns_zero_on_flat_image() {
        let flat = make_blank_rgba16(128, 96, 20_000);
        let sol = detect_auto_upright(&flat, 128, 96);
        assert_eq!(sol, UprightSolution::default());
    }

    #[test]
    fn auto_upright_detects_synthetic_tilted_horizon_lines() {
        let (w, h) = (320, 240);
        let mut buf = make_blank_rgba16(w, h, 4_000);
        let true_deg = 4.5f32;
        let slope_px = true_deg.to_radians().tan();

        // Draw several parallel architectural floor/roof horizontal lines tilted by +4.5°.
        for &y_norm in &[0.25f32, 0.45, 0.65, 0.80] {
            let dy_norm = 0.8 * slope_px * (w as f32 / h as f32);
            draw_line_rgba16(
                &mut buf,
                w,
                h,
                [0.10, y_norm - 0.5 * dy_norm],
                [0.90, y_norm + 0.5 * dy_norm],
                1.5,
            );
        }

        let sol = detect_auto_upright(&buf, w, h);
        assert!(
            (sol.straighten_deg - true_deg).abs() < 0.75,
            "expected auto straighten ~{true_deg}°, got {:.2}° (conf={:.2})",
            sol.straighten_deg,
            sol.confidence
        );
        assert!(sol.confidence > 0.35, "low confidence: {}", sol.confidence);
    }

    #[test]
    fn auto_upright_detects_synthetic_converging_architectural_verticals() {
        let (w, h) = (256, 256);
        let mut buf = make_blank_rgba16(w, h, 3_000);

        // Left-side building pillars converging upward (top further right than bottom).
        for &x_base in &[0.18f32, 0.28, 0.36] {
            draw_line_rgba16(
                &mut buf,
                w,
                h,
                [x_base + 0.045, 0.08],
                [x_base - 0.045, 0.92],
                1.5,
            );
        }
        // Right-side building pillars converging upward (top further left than bottom).
        for &x_base in &[0.64f32, 0.72, 0.82] {
            draw_line_rgba16(
                &mut buf,
                w,
                h,
                [x_base - 0.045, 0.08],
                [x_base + 0.045, 0.92],
                1.5,
            );
        }

        let sol = detect_auto_upright(&buf, w, h);
        assert!(
            sol.straighten_deg.abs() < 1.0,
            "symmetric converging verticals should keep straighten near 0, got {:.2}°",
            sol.straighten_deg
        );
        assert!(
            sol.vertical_perspective < -25.0,
            "expected strong negative vertical keystone correction, got {:.2} (conf={:.2})",
            sol.vertical_perspective,
            sol.confidence
        );
        assert!(sol.confidence > 0.35, "low confidence: {}", sol.confidence);
    }
}
