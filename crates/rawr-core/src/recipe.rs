//! Full non-destructive `EditRecipe` schema covering Phases 0 through 4.

use crate::catalog_types::CopySyncMask;
use crate::masks::{LocalMask, SpotPatch};
use serde::{Deserialize, Serialize};

pub const RECIPE_SCHEMA_VERSION: u32 = 2;

/// Built-in camera-matching & filmic look profiles (industry-standard XMP `crs:CameraProfile`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CameraProfileId {
    #[default]
    AdobeColor,
    AdobeStandard,
    AdobePortrait,
    AdobeLandscape,
    AdobeVivid,
    AdobeNeutral,
    AdobeMonochrome,
    FujiClassicChrome,
    FujiVelvia,
    FujiAcros,
    CanonFaithful,
    SonyCreativeLookFL,
}

impl CameraProfileId {
    pub const ALL: [Self; 12] = [
        Self::AdobeColor,
        Self::AdobeStandard,
        Self::AdobePortrait,
        Self::AdobeLandscape,
        Self::AdobeVivid,
        Self::AdobeNeutral,
        Self::AdobeMonochrome,
        Self::FujiClassicChrome,
        Self::FujiVelvia,
        Self::FujiAcros,
        Self::CanonFaithful,
        Self::SonyCreativeLookFL,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::AdobeColor => "RAWr Color",
            Self::AdobeStandard => "RAWr Standard",
            Self::AdobePortrait => "RAWr Portrait",
            Self::AdobeLandscape => "RAWr Landscape",
            Self::AdobeVivid => "RAWr Vivid",
            Self::AdobeNeutral => "RAWr Neutral",
            Self::AdobeMonochrome => "RAWr Monochrome",
            Self::FujiClassicChrome => "Film: Documentary Chrome",
            Self::FujiVelvia => "Film: Vivid Slide",
            Self::FujiAcros => "Film: High-Contrast B&W",
            Self::CanonFaithful => "Camera: Faithful",
            Self::SonyCreativeLookFL => "Camera: Film Look FL",
        }
    }

    pub fn as_u32(self) -> u32 {
        match self {
            Self::AdobeColor => 0,
            Self::AdobeStandard => 1,
            Self::AdobePortrait => 2,
            Self::AdobeLandscape => 3,
            Self::AdobeVivid => 4,
            Self::AdobeNeutral => 5,
            Self::AdobeMonochrome => 6,
            Self::FujiClassicChrome => 7,
            Self::FujiVelvia => 8,
            Self::FujiAcros => 9,
            Self::CanonFaithful => 10,
            Self::SonyCreativeLookFL => 11,
        }
    }

    pub fn is_monochrome(self) -> bool {
        matches!(self, Self::AdobeMonochrome | Self::FujiAcros)
    }

    pub fn xmp_name(self) -> &'static str {
        match self {
            Self::AdobeColor => "Adobe Color",
            Self::AdobeStandard => "Adobe Standard",
            Self::AdobePortrait => "Adobe Portrait",
            Self::AdobeLandscape => "Adobe Landscape",
            Self::AdobeVivid => "Adobe Vivid",
            Self::AdobeNeutral => "Adobe Neutral",
            Self::AdobeMonochrome => "Adobe Monochrome",
            Self::FujiClassicChrome => "Camera CLASSIC CHROME",
            Self::FujiVelvia => "Camera Velvia/Vivid",
            Self::FujiAcros => "Camera ACROS",
            Self::CanonFaithful => "Camera Faithful",
            Self::SonyCreativeLookFL => "Camera FL",
        }
    }

    pub fn from_xmp_name(name: &str) -> Option<Self> {
        let norm = name.trim().to_ascii_lowercase();
        if norm.is_empty() {
            return None;
        }
        match norm.as_str() {
            "rawr color" | "adobe color" | "adobe_color" | "color" => Some(Self::AdobeColor),
            "rawr standard" | "adobe standard" | "adobe_standard" => Some(Self::AdobeStandard),
            "rawr portrait" | "adobe portrait" | "adobe_portrait" | "camera portrait" => {
                Some(Self::AdobePortrait)
            }
            "rawr landscape" | "adobe landscape" | "adobe_landscape" | "camera landscape" => {
                Some(Self::AdobeLandscape)
            }
            "rawr vivid" | "adobe vivid" | "adobe_vivid" | "camera vivid" => Some(Self::AdobeVivid),
            "rawr neutral" | "adobe neutral" | "adobe_neutral" | "camera neutral" => {
                Some(Self::AdobeNeutral)
            }
            "rawr monochrome" | "adobe monochrome" | "adobe_monochrome" | "monochrome"
            | "camera monochrome" => Some(Self::AdobeMonochrome),
            "camera fl"
            | "camera: film look fl"
            | "film look fl"
            | "creative look fl"
            | "sony_creative_look_fl"
            | "fl" => Some(Self::SonyCreativeLookFL),
            _ if norm.contains("documentary chrome")
                || norm.contains("classic chrome")
                || norm.contains("classic_chrome") =>
            {
                Some(Self::FujiClassicChrome)
            }
            _ if norm.contains("vivid slide") || norm.contains("velvia") => Some(Self::FujiVelvia),
            _ if norm.contains("high-contrast b&w") || norm.contains("acros") => {
                Some(Self::FujiAcros)
            }
            _ if norm.contains("faithful") => Some(Self::CanonFaithful),
            _ if norm.contains("creative look fl") || norm.contains("film look fl") => {
                Some(Self::SonyCreativeLookFL)
            }
            _ => None,
        }
    }
}

/// Display transform / filmic tone mapper converting scene-referred linear
/// Rec.2020 values into display-referred `[0, 1]` range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ToneMapper {
    #[default]
    AgX,
    Sigmoid,
    Neutral,
}

impl ToneMapper {
    pub const ALL: [Self; 3] = [Self::AgX, Self::Sigmoid, Self::Neutral];

    pub fn label(self) -> &'static str {
        match self {
            Self::AgX => "AgX (Filmic)",
            Self::Sigmoid => "Sigmoid",
            Self::Neutral => "Neutral",
        }
    }

    pub fn as_u32(self) -> u32 {
        match self {
            Self::AgX => 0,
            Self::Sigmoid => 1,
            Self::Neutral => 2,
        }
    }
}

/// Parametric + point spline tone curves (Master Luma, Red, Green, Blue).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ToneCurveSettings {
    pub parametric_highlights: f32,
    pub parametric_lights: f32,
    pub parametric_darks: f32,
    pub parametric_shadows: f32,
    /// Sorted `[x, y]` control points in `[0, 1]`.
    pub master_points: Vec<[f32; 2]>,
    pub red_points: Vec<[f32; 2]>,
    pub green_points: Vec<[f32; 2]>,
    pub blue_points: Vec<[f32; 2]>,
}

impl Default for ToneCurveSettings {
    fn default() -> Self {
        Self {
            parametric_highlights: 0.0,
            parametric_lights: 0.0,
            parametric_darks: 0.0,
            parametric_shadows: 0.0,
            master_points: vec![[0.0, 0.0], [1.0, 1.0]],
            red_points: vec![[0.0, 0.0], [1.0, 1.0]],
            green_points: vec![[0.0, 0.0], [1.0, 1.0]],
            blue_points: vec![[0.0, 0.0], [1.0, 1.0]],
        }
    }
}

impl ToneCurveSettings {
    pub fn is_identity(&self) -> bool {
        self.parametric_highlights.abs() < 1e-4
            && self.parametric_lights.abs() < 1e-4
            && self.parametric_darks.abs() < 1e-4
            && self.parametric_shadows.abs() < 1e-4
            && Self::is_linear_points(&self.master_points)
            && Self::is_linear_points(&self.red_points)
            && Self::is_linear_points(&self.green_points)
            && Self::is_linear_points(&self.blue_points)
    }

    fn is_linear_points(pts: &[[f32; 2]]) -> bool {
        pts.len() == 2
            && (pts[0][0]).abs() < 1e-4
            && (pts[0][1]).abs() < 1e-4
            && (pts[1][0] - 1.0).abs() < 1e-4
            && (pts[1][1] - 1.0).abs() < 1e-4
    }

    /// Evaluates a monotone Fritsch-Carlson cubic Hermite spline across 256 LUT entries.
    pub fn sample_channel_lut(points: &[[f32; 2]], parametric: Option<[f32; 4]>) -> [f32; 256] {
        let mut sorted = points.to_vec();
        if sorted.len() < 2 {
            sorted = vec![[0.0, 0.0], [1.0, 1.0]];
        }
        sorted.sort_by(|a, b| a[0].total_cmp(&b[0]));

        let n = sorted.len();
        let mut secants = vec![0.0f32; n - 1];
        for i in 0..n - 1 {
            let dx = (sorted[i + 1][0] - sorted[i][0]).max(1e-5);
            secants[i] = (sorted[i + 1][1] - sorted[i][1]) / dx;
        }

        let mut tangents = vec![0.0f32; n];
        tangents[0] = secants[0];
        tangents[n - 1] = secants[n - 2];
        for i in 1..n - 1 {
            if secants[i - 1] * secants[i] <= 0.0 {
                tangents[i] = 0.0;
            } else {
                tangents[i] = 0.5 * (secants[i - 1] + secants[i]);
            }
        }
        // Fritsch-Carlson monotonicity clamping prevents ringing/overshoot
        for i in 0..n - 1 {
            let d = secants[i];
            if d.abs() < 1e-6 {
                tangents[i] = 0.0;
                tangents[i + 1] = 0.0;
            } else {
                let a = tangents[i] / d;
                let b = tangents[i + 1] / d;
                let h = a * a + b * b;
                if h > 9.0 {
                    let tau = 3.0 / h.sqrt();
                    tangents[i] = tau * a * d;
                    tangents[i + 1] = tau * b * d;
                }
            }
        }

        let mut lut = [0.0f32; 256];
        for (idx, out) in lut.iter_mut().enumerate() {
            let x = idx as f32 / 255.0;
            let mut y = if x <= sorted[0][0] {
                sorted[0][1]
            } else if x >= sorted[n - 1][0] {
                sorted[n - 1][1]
            } else {
                let mut seg = 0;
                for i in 0..n - 1 {
                    if x >= sorted[i][0] && x <= sorted[i + 1][0] {
                        seg = i;
                        break;
                    }
                }
                let x0 = sorted[seg][0];
                let x1 = sorted[seg + 1][0];
                let dx = (x1 - x0).max(1e-5);
                let t = ((x - x0) / dx).clamp(0.0, 1.0);
                let t2 = t * t;
                let t3 = t2 * t;
                let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
                let h10 = t3 - 2.0 * t2 + t;
                let h01 = -2.0 * t3 + 3.0 * t2;
                let h11 = t3 - t2;
                h00 * sorted[seg][1]
                    + h10 * dx * tangents[seg]
                    + h01 * sorted[seg + 1][1]
                    + h11 * dx * tangents[seg + 1]
            };

            if let Some([p_shadows, p_darks, p_lights, p_highlights]) = parametric {
                // Four smooth overlapping tonal zone bell curves
                let w_sh = (-((x - 0.14) / 0.14).powi(2)).exp();
                let w_dk = (-((x - 0.36) / 0.18).powi(2)).exp();
                let w_lt = (-((x - 0.64) / 0.18).powi(2)).exp();
                let w_hi = (-((x - 0.86) / 0.14).powi(2)).exp();
                let delta =
                    (p_shadows * w_sh + p_darks * w_dk + p_lights * w_lt + p_highlights * w_hi)
                        * 0.0022;
                y += delta * (4.0 * x * (1.0 - x)).sqrt();
            }

            *out = y.clamp(0.0, 1.0);
        }
        lut
    }
}

/// 8-band perceptual OKLCH Hue / Saturation / Luminance mixer.
/// Order: `[Red, Orange, Yellow, Green, Aqua, Blue, Purple, Magenta]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct HslSettings {
    /// Hue shift per band `[-100, 100]`.
    pub hue: [f32; 8],
    /// Saturation shift per band `[-100, 100]`.
    pub saturation: [f32; 8],
    /// Luminance shift per band `[-100, 100]`.
    pub luminance: [f32; 8],
}

impl HslSettings {
    pub const BAND_NAMES: [&'static str; 8] = [
        "Red", "Orange", "Yellow", "Green", "Aqua", "Blue", "Purple", "Magenta",
    ];
    pub const BAND_RGB: [[u8; 3]; 8] = [
        [235, 68, 68],
        [242, 140, 48],
        [236, 206, 52],
        [68, 198, 92],
        [48, 196, 196],
        [66, 132, 245],
        [152, 92, 242],
        [226, 78, 178],
    ];
}

/// Single color grading wheel (Shadows, Midtones, or Highlights).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ColorWheel {
    /// Tint hue angle in degrees `[0, 360)`.
    pub hue_deg: f32,
    /// Tint intensity `[0, 100]`.
    pub saturation: f32,
    /// Luma lift/offset `[-100, 100]`.
    pub luminance: f32,
}

/// Studio 3-Way Color Grading wheels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ColorGradingSettings {
    pub shadows: ColorWheel,
    pub midtones: ColorWheel,
    pub highlights: ColorWheel,
    /// Overlap softness between tonal regions `[0, 100]`.
    pub blending: f32,
    /// Shifts midpoint toward shadows (`-100`) or highlights (`+100`).
    pub balance: f32,
}

impl Default for ColorGradingSettings {
    fn default() -> Self {
        Self {
            shadows: ColorWheel::default(),
            midtones: ColorWheel::default(),
            highlights: ColorWheel::default(),
            blending: 50.0,
            balance: 0.0,
        }
    }
}

/// Dedicated perceptual Black & White conversion & 8-hue channel mixer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct BwSettings {
    pub enabled: bool,
    /// Per-band B&W luminance boost/cut `[-100, 100]`.
    pub mix: [f32; 8],
}

/// Edge-preserving noise reduction & output-aware sharpening.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DetailSettings {
    pub sharpen_amount: f32,
    pub sharpen_radius: f32,
    pub sharpen_detail: f32,
    pub sharpen_masking: f32,
    pub denoise_luma: f32,
    pub denoise_chroma: f32,
}

impl Default for DetailSettings {
    fn default() -> Self {
        Self {
            sharpen_amount: 0.0,
            sharpen_radius: 1.0,
            sharpen_detail: 25.0,
            sharpen_masking: 0.0,
            denoise_luma: 0.0,
            denoise_chroma: 0.0,
        }
    }
}

/// Preferred profile source for automatic optical lens corrections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LensProfileSource {
    /// Prefer embedded RAW metadata (when present), otherwise Lensfun DB, otherwise custom `.lcp`.
    #[default]
    Auto,
    /// Force the Lensfun camera/lens database (auto-matched or manual camera/lens override).
    Lensfun,
    /// Force manufacturer-embedded RAW metadata (DNG OpcodeList2/3, Sony ARW, Fuji RAF, RW2, ORF).
    Embedded,
    /// Force a user-selected Adobe `.lcp` Lens Correction Profile file.
    CustomLcp,
}

impl LensProfileSource {
    pub const ALL: [Self; 4] = [Self::Auto, Self::Lensfun, Self::Embedded, Self::CustomLcp];

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (Embedded → Lensfun)",
            Self::Lensfun => "Lensfun Database",
            Self::Embedded => "Embedded RAW Metadata",
            Self::CustomLcp => "Custom Adobe .lcp",
        }
    }
}

/// Optical lens corrections & chromatic aberration defringing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OpticsSettings {
    pub enable_lens_profile: bool,
    /// Preferred correction source (`Auto`, `Lensfun`, `Embedded`, `CustomLcp`).
    pub profile_source: LensProfileSource,
    /// Apply geometric distortion correction from the matched profile.
    pub correct_distortion: bool,
    /// Apply Transverse Chromatic Aberration (R/B subpixel) correction from the matched profile.
    pub correct_tca: bool,
    /// Apply optical corner vignetting correction from the matched profile.
    pub correct_vignette: bool,
    /// Automatically scale/zoom after distortion correction so no black borders appear.
    pub auto_scale: bool,
    /// Convert fisheye lenses into rectilinear projection when supported by the matched profile.
    pub defish_projection: bool,
    /// Optional manual camera override key (`"Maker|Model"`) for unrecognized or adapted bodies.
    pub camera_override: Option<String>,
    /// Optional manual lens override key (`"Maker|Model"`) for vintage/manual or ambiguous lenses.
    pub lens_override: Option<String>,
    /// Optional user-selected Adobe `.lcp` file path.
    pub custom_lcp_path: Option<String>,
    /// Manual barrel/pincushion distortion `[-100, 100]`.
    pub distortion: f32,
    /// Optical corner vignetting compensation `[-100, 100]`.
    pub vignette_fix: f32,
    /// Transverse CA Red/Cyan fringe scale `[-100, 100]`.
    pub ca_red: f32,
    /// Transverse CA Blue/Yellow fringe scale `[-100, 100]`.
    pub ca_blue: f32,
    /// Axial purple defringe `[0, 100]`.
    pub defringe_purple: f32,
    /// Axial green defringe `[0, 100]`.
    pub defringe_green: f32,
}

impl Default for OpticsSettings {
    fn default() -> Self {
        Self {
            enable_lens_profile: true,
            profile_source: LensProfileSource::Auto,
            correct_distortion: true,
            correct_tca: true,
            correct_vignette: true,
            auto_scale: true,
            defish_projection: false,
            camera_override: None,
            lens_override: None,
            custom_lcp_path: None,
            distortion: 0.0,
            vignette_fix: 0.0,
            ca_red: 0.0,
            ca_blue: 0.0,
            defringe_purple: 0.0,
            defringe_green: 0.0,
        }
    }
}

/// Guided Upright perspective line segment in normalized image UV coordinates `[0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct UprightGuide {
    pub start: [f32; 2],
    pub end: [f32; 2],
}

/// Non-destructive crop, straighten, orientation, and perspective Upright transforms.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GeometrySettings {
    /// Normalized crop box `[left, top, right, bottom]` inside `[0, 1]`.
    pub crop_rect: [f32; 4],
    /// Fine straighten angle in degrees `[-45.0, 45.0]`.
    pub straighten_deg: f32,
    /// 90-degree clockwise steps (`0..=3`).
    pub rotate_90: u8,
    pub flip_h: bool,
    pub flip_v: bool,
    /// Vertical keystone perspective `[-100, 100]`.
    pub perspective_v: f32,
    /// Horizontal keystone perspective `[-100, 100]`.
    pub perspective_h: f32,
    /// Aspect ratio compensation `[-100, 100]`.
    pub perspective_aspect: f32,
    /// Scale zoom for Upright `[50, 150]`.
    pub perspective_scale: f32,
    /// Guided Upright perspective reference lines.
    #[serde(default)]
    pub upright_guides: Vec<UprightGuide>,
}

impl Default for GeometrySettings {
    fn default() -> Self {
        Self {
            crop_rect: [0.0, 0.0, 1.0, 1.0],
            straighten_deg: 0.0,
            rotate_90: 0,
            flip_h: false,
            flip_v: false,
            perspective_v: 0.0,
            perspective_h: 0.0,
            perspective_aspect: 0.0,
            perspective_scale: 100.0,
            upright_guides: Vec::new(),
        }
    }
}

impl GeometrySettings {
    pub fn is_cropped(&self) -> bool {
        self.crop_rect[0] > 1e-4
            || self.crop_rect[1] > 1e-4
            || (self.crop_rect[2] - 1.0).abs() > 1e-4
            || (self.crop_rect[3] - 1.0).abs() > 1e-4
    }
}

/// Post-crop creative vignette & organic film grain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EffectsSettings {
    /// Post-crop vignette amount `[-100, 100]` (negative darkens corners).
    pub vignette_amount: f32,
    /// Vignette midpoint `[0, 100]`.
    pub vignette_midpoint: f32,
    /// Vignette feather `[0, 100]`.
    pub vignette_feather: f32,
    /// Organic film grain amount `[0, 100]`.
    pub grain_amount: f32,
    /// Grain particle coarseness `[0, 100]`.
    pub grain_size: f32,
}

impl Default for EffectsSettings {
    fn default() -> Self {
        Self {
            vignette_amount: 0.0,
            vignette_midpoint: 50.0,
            vignette_feather: 50.0,
            grain_amount: 0.0,
            grain_size: 25.0,
        }
    }
}

/// RGB primary hue/saturation calibration + shadow tint (beloved by film/preset creators).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct CalibrationSettings {
    /// Green ↔ Magenta tint in shadow regions `[-100.0, 100.0]`.
    #[serde(default)]
    pub shadows_tint: f32,
    pub red_hue: f32,
    pub red_sat: f32,
    pub green_hue: f32,
    pub green_sat: f32,
    pub blue_hue: f32,
    pub blue_sat: f32,
}

/// Targeted perceptual Point Color swatch with hue/saturation/luminance shifts and range cone.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PointColorSwatch {
    pub enabled: bool,
    /// Source hue angle in degrees `[0, 360)`.
    pub src_hue_deg: f32,
    /// Source saturation in `[0, 1]`.
    pub src_sat: f32,
    /// Source luminance in `[0, 1]`.
    pub src_luma: f32,
    /// Target hue shift `[-100, 100]`.
    pub hue_shift: f32,
    /// Target saturation shift `[-100, 100]`.
    pub sat_shift: f32,
    /// Target luminance shift `[-100, 100]`.
    pub luma_shift: f32,
    /// Overall falloff cone width `[0, 100]`.
    pub range: f32,
    /// Overlay mask preview of pixels affected by this swatch.
    pub visualize_range: bool,
}

impl Default for PointColorSwatch {
    fn default() -> Self {
        Self {
            enabled: true,
            src_hue_deg: 0.0,
            src_sat: 0.5,
            src_luma: 0.5,
            hue_shift: 0.0,
            sat_shift: 0.0,
            luma_shift: 0.0,
            range: 50.0,
            visualize_range: false,
        }
    }
}

/// Depth-aware optical Lens Blur & specular bokeh simulation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LensBlurSettings {
    pub enabled: bool,
    /// Overall defocus blur strength `[0, 100]`.
    pub blur_amount: f32,
    /// In-focus depth plane `[0.0, 1.0]` (`0` = far, `1` = near).
    pub focal_depth: f32,
    /// Depth-of-field focal range half-width `[0.02, 0.5]`.
    pub focal_range: f32,
    /// Specular highlight bokeh boost `[0, 100]`.
    pub bokeh_boost: f32,
    /// Aperture iris blade count (`5..=9`).
    pub blade_count: u8,
    /// Overlay depth-map visualization for tuning focal plane & range.
    pub visualize_depth: bool,
}

impl Default for LensBlurSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            blur_amount: 45.0,
            focal_depth: 0.5,
            focal_range: 0.15,
            bokeh_boost: 35.0,
            blade_count: 7,
            visualize_depth: false,
        }
    }
}

/// Non-destructive circular Red-Eye removal patch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RedEyePatch {
    /// Pupil center in normalized image UV `[0, 1]`.
    pub center: [f32; 2],
    /// Normalized pupil radius.
    pub radius: f32,
    /// Pupil darkening intensity `[0, 100]`.
    pub pupil_darken: f32,
}

impl Default for RedEyePatch {
    fn default() -> Self {
        Self {
            center: [0.0, 0.0],
            radius: 0.018,
            pupil_darken: 55.0,
        }
    }
}

/// Complete non-destructive parametric edit recipe for a photo.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EditRecipe {
    pub schema_version: u32,
    pub tone_mapper: ToneMapper,
    #[serde(default)]
    pub camera_profile: CameraProfileId,

    // White Balance
    pub temperature: f32,
    pub tint: f32,

    // Light / Tone
    pub exposure: f32,
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub whites: f32,
    pub blacks: f32,

    // Presence (Multi-scale Laplacian Pyramid + OKLab Color)
    pub texture: f32,
    pub clarity: f32,
    pub dehaze: f32,
    pub vibrance: f32,
    pub saturation: f32,

    // Advanced Panels
    pub tone_curve: ToneCurveSettings,
    pub hsl: HslSettings,
    #[serde(default)]
    pub point_colors: Vec<PointColorSwatch>,
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "crate::color_anchors::deserialize"
    )]
    pub color_anchors: Vec<crate::ColorAnchor>,
    pub color_grading: ColorGradingSettings,
    pub bw: BwSettings,
    pub detail: DetailSettings,
    pub optics: OpticsSettings,
    pub geometry: GeometrySettings,
    pub effects: EffectsSettings,
    #[serde(default)]
    pub lens_blur: LensBlurSettings,
    /// Scene-specific lighting and depth stay with this photo, like local edits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relight: Option<Box<crate::Relighting>>,
    pub calibration: CalibrationSettings,

    // External Creative LUT / Camera DCP Profile paths (user-provided)
    pub lut_path: Option<String>,
    pub lut_strength: f32,
    pub dcp_path: Option<String>,

    // Local Edits (Phase 4)
    pub masks: Vec<LocalMask>,
    pub spots: Vec<SpotPatch>,
    #[serde(default)]
    pub red_eyes: Vec<RedEyePatch>,
    #[serde(default)]
    pub hdr_edit: bool,
}

impl Default for EditRecipe {
    fn default() -> Self {
        Self {
            schema_version: RECIPE_SCHEMA_VERSION,
            tone_mapper: ToneMapper::AgX,
            camera_profile: CameraProfileId::AdobeColor,
            temperature: 0.0,
            tint: 0.0,
            exposure: 0.0,
            contrast: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            whites: 0.0,
            blacks: 0.0,
            texture: 0.0,
            clarity: 0.0,
            dehaze: 0.0,
            vibrance: 0.0,
            saturation: 0.0,
            tone_curve: ToneCurveSettings::default(),
            hsl: HslSettings::default(),
            point_colors: Vec::new(),
            color_anchors: Vec::new(),
            color_grading: ColorGradingSettings::default(),
            bw: BwSettings::default(),
            detail: DetailSettings::default(),
            optics: OpticsSettings::default(),
            geometry: GeometrySettings::default(),
            effects: EffectsSettings::default(),
            lens_blur: LensBlurSettings::default(),
            relight: None,
            calibration: CalibrationSettings::default(),
            lut_path: None,
            lut_strength: 100.0,
            dcp_path: None,
            masks: Vec::new(),
            spots: Vec::new(),
            red_eyes: Vec::new(),
            hdr_edit: false,
        }
    }
}

impl EditRecipe {
    pub fn is_neutral(&self) -> bool {
        *self == Self::default()
    }

    pub fn reset_adjustments(&mut self) {
        let mapper = self.tone_mapper;
        *self = Self {
            tone_mapper: mapper,
            ..Self::default()
        };
    }

    /// Selectively copies parameter groups from `src` according to `mask` (Presets / Batch Sync).
    pub fn apply_selective(&mut self, src: &EditRecipe, mask: &CopySyncMask) {
        if mask.profile {
            self.tone_mapper = src.tone_mapper;
            self.camera_profile = src.camera_profile;
            self.lut_path = src.lut_path.clone();
            self.lut_strength = src.lut_strength;
            self.dcp_path = src.dcp_path.clone();
        }
        if mask.white_balance {
            self.temperature = src.temperature;
            self.tint = src.tint;
        }
        if mask.light {
            self.exposure = src.exposure;
            self.contrast = src.contrast;
            self.highlights = src.highlights;
            self.shadows = src.shadows;
            self.whites = src.whites;
            self.blacks = src.blacks;
            self.hdr_edit = src.hdr_edit;
        }
        if mask.presence {
            self.texture = src.texture;
            self.clarity = src.clarity;
            self.dehaze = src.dehaze;
            self.vibrance = src.vibrance;
            self.saturation = src.saturation;
        }
        if mask.tone_curve {
            self.tone_curve = src.tone_curve.clone();
        }
        if mask.hsl {
            self.hsl = src.hsl.clone();
        }
        if mask.point_color {
            self.point_colors = src.point_colors.clone();
        }
        if mask.color_grading {
            self.color_grading = src.color_grading.clone();
        }
        if mask.bw {
            self.bw = src.bw.clone();
        }
        if mask.detail {
            self.detail = src.detail.clone();
        }
        if mask.optics {
            self.optics = src.optics.clone();
        }
        if mask.geometry {
            self.geometry = src.geometry.clone();
        }
        if mask.effects {
            self.effects = src.effects.clone();
        }
        if mask.lens_blur {
            self.lens_blur = src.lens_blur.clone();
        }
        if mask.calibration {
            self.calibration = src.calibration.clone();
        }
        if mask.masks {
            self.masks = src.masks.clone();
            for m in &mut self.masks {
                if m.has_ai_source() {
                    m.ai_stale = true;
                    for sm in &mut m.sub_masks {
                        if let crate::SubMask::Raster {
                            subject_edges: Some(edges),
                            ..
                        } = sm
                        {
                            edges.matte = None;
                        }
                    }
                }
            }
            self.spots = src.spots.clone();
            self.red_eyes = src.red_eyes.clone();
        }
    }

    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn from_json(input: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(input)
    }
}
