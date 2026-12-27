use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Built-in procedural studio sky presets for [`SkyReplacementSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BuiltinSkyPreset {
    #[default]
    GoldenSunset,
    DramaticClouds,
    ClearBlue,
    TwilightStars,
    OvercastSoft,
}

impl BuiltinSkyPreset {
    /// All 5 built-in procedural sky presets.
    pub const ALL: [Self; 5] = [
        Self::GoldenSunset,
        Self::DramaticClouds,
        Self::ClearBlue,
        Self::TwilightStars,
        Self::OvercastSoft,
    ];

    /// Human-readable UI label.
    pub fn label(self) -> &'static str {
        match self {
            Self::GoldenSunset => "Golden Sunset",
            Self::DramaticClouds => "Dramatic Clouds",
            Self::ClearBlue => "Clear Blue",
            Self::TwilightStars => "Twilight Stars",
            Self::OvercastSoft => "Overcast Soft",
        }
    }
}

/// Configuration for a non-destructive sky replacement compositor layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SkyReplacementSpec {
    pub custom_sky_path: Option<PathBuf>,
    pub builtin_sky: BuiltinSkyPreset,
    pub horizon_shift_uv: f32,
    pub edge_fade: f32,
    pub foreground_match: f32,
    pub temperature_shift: f32,
    pub brightness: f32,
    pub flip_horizontal: bool,
}

impl Default for SkyReplacementSpec {
    fn default() -> Self {
        Self {
            custom_sky_path: None,
            builtin_sky: BuiltinSkyPreset::GoldenSunset,
            horizon_shift_uv: 0.0,
            edge_fade: 0.25,
            foreground_match: 0.5,
            temperature_shift: 0.0,
            brightness: 0.0,
            flip_horizontal: false,
        }
    }
}

/// Color stop for a [`ComposeAdjustment::GradientMap`] adjustment layer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GradientStop {
    /// Normalized stop position along `[0.0..=1.0]`.
    pub pos: f32,
    /// Stop RGBA color in `[0.0..=1.0]`.
    pub rgba: [f32; 4],
}

/// Evaluates a Fritsch-Carlson monotone cubic Hermite spline through control points `pts`
/// at normalized input `x` in `[0.0..=1.0]`.
///
/// Empty `pts` evaluates as the identity curve `f(x) = x`. Endpoints are preserved cleanly
/// without overshoot and monotonic control points guarantee a monotonic output curve.
pub fn evaluate_curve_points(pts: &[[f32; 2]], x: f32) -> f32 {
    let x = if x.is_finite() {
        x.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if pts.is_empty() {
        return x;
    }

    let mut sorted: Vec<[f32; 2]> = pts
        .iter()
        .copied()
        .filter(|p| p[0].is_finite() && p[1].is_finite())
        .map(|p| [p[0].clamp(0.0, 1.0), p[1].clamp(0.0, 1.0)])
        .collect();
    if sorted.is_empty() {
        return x;
    }
    sorted.sort_by(|a, b| a[0].total_cmp(&b[0]));

    // Deduplicate near-coincident X coordinates to prevent division by zero.
    let mut clean: Vec<[f32; 2]> = Vec::with_capacity(sorted.len());
    for pt in sorted {
        if let Some(last) = clean.last_mut()
            && (pt[0] - last[0]).abs() <= 1e-6
        {
            last[1] = pt[1];
            continue;
        }
        clean.push(pt);
    }

    let n = clean.len();
    if n == 1 {
        return clean[0][1];
    }
    if x <= clean[0][0] {
        return clean[0][1];
    }
    if x >= clean[n - 1][0] {
        return clean[n - 1][1];
    }
    if n == 2 {
        let t = (x - clean[0][0]) / (clean[1][0] - clean[0][0]);
        return (clean[0][1] + t * (clean[1][1] - clean[0][1])).clamp(0.0, 1.0);
    }

    // Compute segment widths and secant slopes.
    let mut h = Vec::with_capacity(n - 1);
    let mut delta = Vec::with_capacity(n - 1);
    for k in 0..(n - 1) {
        let dx = clean[k + 1][0] - clean[k][0];
        let dy = clean[k + 1][1] - clean[k][1];
        h.push(dx);
        delta.push(dy / dx);
    }

    // Initial tangents with zero slope at local extrema.
    let mut m = vec![0.0f32; n];
    m[0] = delta[0];
    m[n - 1] = delta[n - 2];
    for k in 1..(n - 1) {
        if delta[k - 1] * delta[k] <= 0.0 {
            m[k] = 0.0;
        } else {
            m[k] = 0.5 * (delta[k - 1] + delta[k]);
        }
    }

    // Fritsch-Carlson monotonicity constraint to eliminate cubic overshoot.
    for k in 0..(n - 1) {
        if delta[k].abs() <= 1e-8 {
            m[k] = 0.0;
            m[k + 1] = 0.0;
        } else {
            let mut alpha = m[k] / delta[k];
            let mut beta = m[k + 1] / delta[k];
            if alpha < 0.0 {
                m[k] = 0.0;
                alpha = 0.0;
            }
            if beta < 0.0 {
                m[k + 1] = 0.0;
                beta = 0.0;
            }
            let norm_sq = alpha * alpha + beta * beta;
            if norm_sq > 9.0 {
                let tau = 3.0 / norm_sq.sqrt();
                m[k] = tau * alpha * delta[k];
                m[k + 1] = tau * beta * delta[k];
            }
        }
    }

    // Locate segment k with clean[k][0] <= x <= clean[k+1][0].
    let mut seg = 0usize;
    for k in 0..(n - 1) {
        if x >= clean[k][0] && x <= clean[k + 1][0] {
            seg = k;
            break;
        }
    }

    let dx = h[seg];
    let t = ((x - clean[seg][0]) / dx).clamp(0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;

    let y =
        h00 * clean[seg][1] + h10 * dx * m[seg] + h01 * clean[seg + 1][1] + h11 * dx * m[seg + 1];
    y.clamp(0.0, 1.0)
}

/// Non-destructive color/tone adjustment layer operations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComposeAdjustment {
    BrightnessContrast {
        brightness: f32,
        contrast: f32,
    },
    HueSaturation {
        hue_deg: f32,
        saturation: f32,
        lightness: f32,
    },
    ColorBalance {
        shadows_rgb: [f32; 3],
        midtones_rgb: [f32; 3],
        highlights_rgb: [f32; 3],
    },
    Levels {
        black_in: f32,
        gamma: f32,
        white_in: f32,
        black_out: f32,
        white_out: f32,
    },
    BlackAndWhite {
        weights_rgb: [f32; 3],
        tint_rgb: [f32; 3],
        tint_amount: f32,
    },
    Invert,
    Curves {
        rgb: Vec<[f32; 2]>,
        #[serde(default)]
        red: Vec<[f32; 2]>,
        #[serde(default)]
        green: Vec<[f32; 2]>,
        #[serde(default)]
        blue: Vec<[f32; 2]>,
    },
    Exposure {
        exposure_ev: f32,
        offset: f32,
        gamma: f32,
    },
    Vibrance {
        vibrance: f32,
        saturation: f32,
    },
    GradientMap {
        stops: Vec<GradientStop>,
    },
    ColorLookup3D {
        lut_path: Option<PathBuf>,
        intensity: f32,
    },
    ChannelMixer {
        monochrome: bool,
        red_out: [f32; 3],
        green_out: [f32; 3],
        blue_out: [f32; 3],
    },
    PhotoFilter {
        color_rgb: [f32; 3],
        density: f32,
        preserve_luminosity: bool,
    },
    Threshold {
        level: u8,
    },
    Posterize {
        levels: u8,
    },
}

impl ComposeAdjustment {
    /// Human-readable adjustment layer label.
    pub fn label(&self) -> &'static str {
        match self {
            Self::BrightnessContrast { .. } => "Brightness / Contrast",
            Self::HueSaturation { .. } => "Hue / Saturation",
            Self::ColorBalance { .. } => "Color Balance",
            Self::Levels { .. } => "Levels",
            Self::BlackAndWhite { .. } => "Black & White",
            Self::Invert => "Invert",
            Self::Curves { .. } => "Curves",
            Self::Exposure { .. } => "Exposure",
            Self::Vibrance { .. } => "Vibrance",
            Self::GradientMap { .. } => "Gradient Map",
            Self::ColorLookup3D { .. } => "Color Lookup (3D LUT)",
            Self::ChannelMixer { .. } => "Channel Mixer",
            Self::PhotoFilter { .. } => "Photo Filter",
            Self::Threshold { .. } => "Threshold",
            Self::Posterize { .. } => "Posterize",
        }
    }

    /// Evaluates a monotone cubic Hermite tone curve at normalized input `x` in `[0.0..=1.0]`.
    pub fn evaluate_curve_points(pts: &[[f32; 2]], x: f32) -> f32 {
        evaluate_curve_points(pts, x)
    }
}
