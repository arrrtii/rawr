use crate::develop_panel::TatTarget;
use rawr_core::PointColorSwatch;

/// Computes a [`PointColorSwatch`] (`src_hue_deg`, `src_sat`, `src_luma`) from normalized RGB `[0.0..=1.0]`.
pub fn rgb_to_point_color_swatch(rgb: [f32; 3]) -> PointColorSwatch {
    if !rgb[0].is_finite() || !rgb[1].is_finite() || !rgb[2].is_finite() {
        return PointColorSwatch::default();
    }
    let r = rgb[0].clamp(0.0, 1.0);
    let g = rgb[1].clamp(0.0, 1.0);
    let b = rgb[2].clamp(0.0, 1.0);
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let delta = max_c - min_c;

    let src_hue_deg = if delta < 1e-6 {
        0.0
    } else if (max_c - r).abs() < 1e-6 {
        60.0 * ((g - b) / delta).rem_euclid(6.0)
    } else if (max_c - g).abs() < 1e-6 {
        60.0 * (((b - r) / delta) + 2.0)
    } else {
        60.0 * (((r - g) / delta) + 4.0)
    }
    .rem_euclid(360.0);

    let src_sat = if max_c > 1e-6 {
        (delta / max_c).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let src_luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);

    PointColorSwatch {
        src_hue_deg,
        src_sat,
        src_luma,
        ..PointColorSwatch::default()
    }
}

/// Computes adjusted `(temperature, tint)` from a sampled neutral gray RGB `[0.0..=1.0]` pixel.
pub fn compute_wb_from_neutral_rgb(
    rgb: [f32; 3],
    current_temp: f32,
    current_tint: f32,
) -> (f32, f32) {
    let cur_temp = current_temp.clamp(-100.0, 100.0);
    let cur_tint = current_tint.clamp(-100.0, 100.0);
    if !rgb[0].is_finite() || !rgb[1].is_finite() || !rgb[2].is_finite() {
        return (cur_temp, cur_tint);
    }
    let r = rgb[0].clamp(0.0, 1.0);
    let g = rgb[1].clamp(0.0, 1.0);
    let b = rgb[2].clamp(0.0, 1.0);
    if r.max(g).max(b) < 1e-4 {
        return (cur_temp, cur_tint);
    }
    let wb_diff = (b - r) / (r + b + 1e-4);
    let delta_temp = wb_diff * 85.0;
    let gm_diff = (g - 0.5 * (r + b)) / (r + g + b + 1e-4);
    let delta_tint = gm_diff * 120.0;
    (
        (cur_temp + delta_temp).clamp(-100.0, 100.0),
        (cur_tint + delta_tint).clamp(-100.0, 100.0),
    )
}

/// Converts RGB `[0.0..=1.0]` to smooth raised-cosine weights across the 8 studio HSL bands:
/// `[Red 0 deg, Orange 30 deg, Yellow 60 deg, Green 120 deg, Aqua 180 deg, Blue 240 deg, Purple 275 deg, Magenta 315 deg]`.
pub fn hsl_band_weights_from_rgb(rgb: [f32; 3]) -> [f32; 8] {
    if !rgb[0].is_finite() || !rgb[1].is_finite() || !rgb[2].is_finite() {
        return [0.0; 8];
    }
    let r = rgb[0].clamp(0.0, 1.0);
    let g = rgb[1].clamp(0.0, 1.0);
    let b = rgb[2].clamp(0.0, 1.0);
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let delta = max_c - min_c;
    let sat = if max_c > 1e-6 { delta / max_c } else { 0.0 };
    if sat < 0.04 || delta < 1e-6 {
        return [0.0; 8];
    }

    let hue = if (max_c - r).abs() < 1e-6 {
        60.0 * ((g - b) / delta).rem_euclid(6.0)
    } else if (max_c - g).abs() < 1e-6 {
        60.0 * (((b - r) / delta) + 2.0)
    } else {
        60.0 * (((r - g) / delta) + 4.0)
    }
    .rem_euclid(360.0);

    const CENTERS: [f32; 8] = [0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 275.0, 315.0];
    let mut weights = [0.0f32; 8];
    let sat_scale = ((sat - 0.04) / 0.12).clamp(0.0, 1.0);

    for i in 0..8 {
        let next = (i + 1) % 8;
        let start = CENTERS[i];
        let end = if next == 0 { 360.0 } else { CENTERS[next] };
        if hue >= start && hue <= end {
            let t = ((hue - start) / (end - start)).clamp(0.0, 1.0);
            let w_i = 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
            let w_next = 0.5 * (1.0 - (std::f32::consts::PI * t).cos());
            weights[i] = w_i * sat_scale;
            weights[next] = w_next * sat_scale;
            break;
        }
    }
    weights
}

/// Applies a Targeted Adjustment Tool delta across weighted HSL bands (`-100..=100`).
pub fn apply_tat_hsl(
    hsl: &mut rawr_core::HslSettings,
    target: TatTarget,
    weights: [f32; 8],
    delta: f32,
) -> bool {
    if !delta.is_finite() || delta.abs() < 1e-6 {
        return false;
    }
    let bands = match target {
        TatTarget::HslHue => &mut hsl.hue,
        TatTarget::HslSaturation => &mut hsl.saturation,
        TatTarget::HslLuminance => &mut hsl.luminance,
        TatTarget::ToneCurve => return false,
    };
    let mut changed = false;
    for (band, &w) in bands.iter_mut().zip(weights.iter()) {
        if w > 1e-5 {
            let next = (*band + delta * w).clamp(-100.0, 100.0);
            if (next - *band).abs() > 1e-6 {
                *band = next;
                changed = true;
            }
        }
    }
    changed
}

/// Smoothly distributes a Targeted Adjustment Tool delta across the 4 parametric tone curve zones.
pub fn apply_tat_tone_curve(
    curve: &mut rawr_core::ToneCurveSettings,
    luma: f32,
    delta: f32,
) -> bool {
    if !luma.is_finite() || !delta.is_finite() || delta.abs() < 1e-6 {
        return false;
    }
    let l = luma.clamp(0.0, 1.0);
    const CENTERS: [f32; 4] = [0.12, 0.35, 0.65, 0.88];
    const SIGMA: f32 = 0.15;
    let mut weights = [0.0f32; 4];
    let mut sum = 0.0f32;
    for (w, &c) in weights.iter_mut().zip(CENTERS.iter()) {
        let z = (l - c) / SIGMA;
        let v = (-0.5 * z * z).exp();
        *w = v;
        sum += v;
    }
    if sum <= 1e-6 {
        return false;
    }
    for w in &mut weights {
        *w /= sum;
    }
    let fields = [
        &mut curve.parametric_shadows,
        &mut curve.parametric_darks,
        &mut curve.parametric_lights,
        &mut curve.parametric_highlights,
    ];
    let mut changed = false;
    for (field, w) in fields.into_iter().zip(weights) {
        if w > 1e-3 {
            let next = (*field + delta * w).clamp(-100.0, 100.0);
            if (next - *field).abs() > 1e-6 {
                *field = next;
                changed = true;
            }
        }
    }
    changed
}
