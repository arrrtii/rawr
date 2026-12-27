use serde::{Deserialize, Serialize};

/// Standard 16 studio layer blend modes compatible with PSD export and GPU compositing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BlendMode {
    #[default]
    Normal,
    Multiply,
    Screen,
    Overlay,
    SoftLight,
    HardLight,
    ColorDodge,
    ColorBurn,
    LinearLight,
    Darken,
    Lighten,
    Difference,
    Hue,
    Saturation,
    Color,
    Luminosity,
}

impl BlendMode {
    /// All 16 blend modes in canonical studio menu order.
    pub const ALL: [Self; 16] = [
        Self::Normal,
        Self::Multiply,
        Self::Screen,
        Self::Overlay,
        Self::SoftLight,
        Self::HardLight,
        Self::ColorDodge,
        Self::ColorBurn,
        Self::LinearLight,
        Self::Darken,
        Self::Lighten,
        Self::Difference,
        Self::Hue,
        Self::Saturation,
        Self::Color,
        Self::Luminosity,
    ];

    /// Human-readable UI label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Normal => "Normal",
            Self::Multiply => "Multiply",
            Self::Screen => "Screen",
            Self::Overlay => "Overlay",
            Self::SoftLight => "Soft Light",
            Self::HardLight => "Hard Light",
            Self::ColorDodge => "Color Dodge",
            Self::ColorBurn => "Color Burn",
            Self::LinearLight => "Linear Light",
            Self::Darken => "Darken",
            Self::Lighten => "Lighten",
            Self::Difference => "Difference",
            Self::Hue => "Hue",
            Self::Saturation => "Saturation",
            Self::Color => "Color",
            Self::Luminosity => "Luminosity",
        }
    }

    /// Stable numeric ID for GPU uniform buffers and shaders.
    pub fn as_u32(self) -> u32 {
        match self {
            Self::Normal => 0,
            Self::Multiply => 1,
            Self::Screen => 2,
            Self::Overlay => 3,
            Self::SoftLight => 4,
            Self::HardLight => 5,
            Self::ColorDodge => 6,
            Self::ColorBurn => 7,
            Self::LinearLight => 8,
            Self::Darken => 9,
            Self::Lighten => 10,
            Self::Difference => 11,
            Self::Hue => 12,
            Self::Saturation => 13,
            Self::Color => 14,
            Self::Luminosity => 15,
        }
    }

    /// Standard 4-byte PSD layer blend mode key.
    pub fn psd_key(self) -> [u8; 4] {
        match self {
            Self::Normal => *b"norm",
            Self::Multiply => *b"mul ",
            Self::Screen => *b"scrn",
            Self::Overlay => *b"over",
            Self::SoftLight => *b"sLit",
            Self::HardLight => *b"hLit",
            Self::ColorDodge => *b"div ",
            Self::ColorBurn => *b"idiv",
            Self::LinearLight => *b"lLit",
            Self::Darken => *b"dark",
            Self::Lighten => *b"lite",
            Self::Difference => *b"diff",
            Self::Hue => *b"hue ",
            Self::Saturation => *b"sat ",
            Self::Color => *b"colr",
            Self::Luminosity => *b"lum ",
        }
    }
}

/// Non-destructive 2D affine transform for a [`ComposeLayer`] anchored around `[0.5, 0.5]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LayerTransform {
    /// Translation offset in normalized canvas UV coordinates.
    pub offset_uv: [f32; 2],
    /// Horizontal and vertical scale multipliers around the layer center.
    pub scale: [f32; 2],
    /// Clockwise rotation angle in degrees in screen UV space (`+x` right, `+y` down).
    pub rotation_deg: f32,
    /// Horizontal mirror flip around layer center.
    pub flip_h: bool,
    /// Vertical mirror flip around layer center.
    pub flip_v: bool,
    /// Shear factors `[skew_x, skew_y]` applied around layer center.
    pub skew: [f32; 2],
}

impl Default for LayerTransform {
    fn default() -> Self {
        Self {
            offset_uv: [0.0, 0.0],
            scale: [1.0, 1.0],
            rotation_deg: 0.0,
            flip_h: false,
            flip_v: false,
            skew: [0.0, 0.0],
        }
    }
}

impl LayerTransform {
    /// Returns `true` when this transform has no visual effect.
    pub fn is_identity(&self) -> bool {
        self.offset_uv[0].abs() <= 1e-6
            && self.offset_uv[1].abs() <= 1e-6
            && (self.scale[0] - 1.0).abs() <= 1e-6
            && (self.scale[1] - 1.0).abs() <= 1e-6
            && self.rotation_deg.abs() <= 1e-6
            && !self.flip_h
            && !self.flip_v
            && self.skew[0].abs() <= 1e-6
            && self.skew[1].abs() <= 1e-6
    }

    /// Maps a destination canvas UV coordinate `[0..1]` back into layer-local UV `[0..1]`.
    ///
    /// Forward transform order around pivot `[0.5, 0.5]`:
    /// flip -> scale -> skew -> rotate -> translate (`offset_uv`).
    /// This method evaluates the exact analytical inverse.
    pub fn inverse_map_uv(&self, dst_uv: [f32; 2]) -> [f32; 2] {
        // 1. Undo translation and center around pivot [0.5, 0.5].
        let dx = dst_uv[0] - 0.5 - self.offset_uv[0];
        let dy = dst_uv[1] - 0.5 - self.offset_uv[1];

        // 2. Undo clockwise rotation in UV space (+x right, +y down).
        let rad = self.rotation_deg.to_radians();
        let cos_r = rad.cos();
        let sin_r = rad.sin();
        let rx = dx * cos_r + dy * sin_r;
        let ry = -dx * sin_r + dy * cos_r;

        // 3. Undo skew matrix [[1, kx], [ky, 1]].
        let kx = self.skew[0];
        let ky = self.skew[1];
        let det = 1.0 - kx * ky;
        let (ux, uy) = if det.abs() > 1e-6 {
            ((rx - kx * ry) / det, (-ky * rx + ry) / det)
        } else {
            (rx, ry)
        };

        // 4. Undo scale (guarded against degenerate zero scale).
        let sx = if self.scale[0].abs() > 1e-6 {
            self.scale[0]
        } else {
            1e-6_f32.copysign(self.scale[0])
        };
        let sy = if self.scale[1].abs() > 1e-6 {
            self.scale[1]
        } else {
            1e-6_f32.copysign(self.scale[1])
        };
        let mut lx = ux / sx;
        let mut ly = uy / sy;

        // 5. Undo mirror flips.
        if self.flip_h {
            lx = -lx;
        }
        if self.flip_v {
            ly = -ly;
        }

        [lx + 0.5, ly + 0.5]
    }

    /// Maps a layer-local UV coordinate `[0..1]` forward into destination canvas UV `[0..1]`.
    ///
    /// Applies the exact forward transform order around pivot `[0.5, 0.5]`:
    /// flip -> scale -> skew -> rotate -> translate (`offset_uv`).
    /// Exact analytical inverse of [`Self::inverse_map_uv`].
    pub fn forward_map_uv(&self, src_uv: [f32; 2]) -> [f32; 2] {
        // 1. Center around pivot [0.5, 0.5].
        let mut x = src_uv[0] - 0.5;
        let mut y = src_uv[1] - 0.5;

        // 2. Apply mirror flips.
        if self.flip_h {
            x = -x;
        }
        if self.flip_v {
            y = -y;
        }

        // 3. Apply scale.
        x *= self.scale[0];
        y *= self.scale[1];

        // 4. Apply skew matrix [[1, kx], [ky, 1]].
        let sx = x + self.skew[0] * y;
        let sy = self.skew[1] * x + y;

        // 5. Apply clockwise rotation in UV space (+x right, +y down).
        let rad = self.rotation_deg.to_radians();
        let cos_r = rad.cos();
        let sin_r = rad.sin();
        let rx = sx * cos_r - sy * sin_r;
        let ry = sx * sin_r + sy * cos_r;

        // 6. Un-center and apply translation offset.
        [rx + 0.5 + self.offset_uv[0], ry + 0.5 + self.offset_uv[1]]
    }
}

/// Drop shadow layer style attached to a [`ComposeLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DropShadowEffect {
    pub enabled: bool,
    pub color_rgba: [f32; 4],
    pub offset_px: [f32; 2],
    pub blur_px: f32,
    pub spread_px: f32,
    pub opacity: f32,
}

impl Default for DropShadowEffect {
    fn default() -> Self {
        Self {
            enabled: false,
            color_rgba: [0.0, 0.0, 0.0, 1.0],
            offset_px: [4.0, 4.0],
            blur_px: 8.0,
            spread_px: 0.0,
            opacity: 0.75,
        }
    }
}

/// Outer glow layer style attached to a [`ComposeLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OuterGlowEffect {
    pub enabled: bool,
    pub color_rgba: [f32; 4],
    pub blur_px: f32,
    pub spread_px: f32,
    pub opacity: f32,
}

impl Default for OuterGlowEffect {
    fn default() -> Self {
        Self {
            enabled: false,
            color_rgba: [1.0, 0.95, 0.7, 1.0],
            blur_px: 12.0,
            spread_px: 0.0,
            opacity: 0.75,
        }
    }
}

/// Inner glow layer style attached to a [`ComposeLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InnerGlowEffect {
    pub enabled: bool,
    pub color_rgba: [f32; 4],
    pub blur_px: f32,
    pub opacity: f32,
}

impl Default for InnerGlowEffect {
    fn default() -> Self {
        Self {
            enabled: false,
            color_rgba: [1.0, 1.0, 1.0, 1.0],
            blur_px: 10.0,
            opacity: 0.5,
        }
    }
}

/// Outline stroke layer style attached to a [`ComposeLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StrokeEffect {
    pub enabled: bool,
    pub color_rgba: [f32; 4],
    pub width_px: f32,
    pub opacity: f32,
}

impl Default for StrokeEffect {
    fn default() -> Self {
        Self {
            enabled: false,
            color_rgba: [0.0, 0.0, 0.0, 1.0],
            width_px: 2.0,
            opacity: 1.0,
        }
    }
}

/// Solid color overlay layer style attached to a [`ComposeLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ColorOverlayEffect {
    pub enabled: bool,
    pub color_rgba: [f32; 4],
    pub opacity: f32,
}

impl Default for ColorOverlayEffect {
    fn default() -> Self {
        Self {
            enabled: false,
            color_rgba: [1.0, 0.0, 0.0, 1.0],
            opacity: 0.5,
        }
    }
}

/// Non-destructive layer styles / effects stack for a [`ComposeLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct LayerEffects {
    pub drop_shadow: DropShadowEffect,
    pub outer_glow: OuterGlowEffect,
    pub inner_glow: InnerGlowEffect,
    pub stroke: StrokeEffect,
    pub color_overlay: ColorOverlayEffect,
}

impl LayerEffects {
    /// Returns `true` when every layer style effect is disabled.
    pub fn is_empty(&self) -> bool {
        !self.drop_shadow.enabled
            && !self.outer_glow.enabled
            && !self.inner_glow.enabled
            && !self.stroke.enabled
            && !self.color_overlay.enabled
    }

    /// Returns a copy with all pixel-unit dimensions scaled by `scale_factor`.
    pub fn scaled(&self, scale_factor: f32) -> Self {
        let mut out = *self;
        out.drop_shadow.offset_px[0] *= scale_factor;
        out.drop_shadow.offset_px[1] *= scale_factor;
        out.drop_shadow.blur_px *= scale_factor;
        out.drop_shadow.spread_px *= scale_factor;
        out.outer_glow.blur_px *= scale_factor;
        out.outer_glow.spread_px *= scale_factor;
        out.inner_glow.blur_px *= scale_factor;
        out.stroke.width_px *= scale_factor;
        out
    }
}

/// Channel selector for tonal Blend-If compositing ramps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BlendIfChannel {
    #[default]
    Gray,
    Red,
    Green,
    Blue,
}

impl BlendIfChannel {
    /// All 4 Blend-If channels in canonical order.
    pub const ALL: [Self; 4] = [Self::Gray, Self::Red, Self::Green, Self::Blue];

    /// Human-readable UI label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Gray => "Gray",
            Self::Red => "Red",
            Self::Green => "Green",
            Self::Blue => "Blue",
        }
    }

    /// Extracts the normalized `[0.0..=1.0]` channel value from an RGB color.
    #[inline]
    pub fn sample(self, rgb: [f32; 3]) -> f32 {
        match self {
            Self::Gray => (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]).clamp(0.0, 1.0),
            Self::Red => rgb[0].clamp(0.0, 1.0),
            Self::Green => rgb[1].clamp(0.0, 1.0),
            Self::Blue => rgb[2].clamp(0.0, 1.0),
        }
    }
}

/// Non-destructive tonal Blend-If split-slider thresholds for a [`ComposeLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BlendIfSettings {
    pub channel: BlendIfChannel,
    pub this_black: [f32; 2],
    pub this_white: [f32; 2],
    pub underlying_black: [f32; 2],
    pub underlying_white: [f32; 2],
}

impl Default for BlendIfSettings {
    fn default() -> Self {
        Self {
            channel: BlendIfChannel::Gray,
            this_black: [0.0, 0.0],
            this_white: [1.0, 1.0],
            underlying_black: [0.0, 0.0],
            underlying_white: [1.0, 1.0],
        }
    }
}

impl BlendIfSettings {
    /// Returns `true` when all black/white thresholds are at their neutral endpoints.
    pub fn is_identity(&self) -> bool {
        self.this_black[0] <= 1e-6
            && self.this_black[1] <= 1e-6
            && self.this_white[0] >= 1.0 - 1e-6
            && self.this_white[1] >= 1.0 - 1e-6
            && self.underlying_black[0] <= 1e-6
            && self.underlying_black[1] <= 1e-6
            && self.underlying_white[0] >= 1.0 - 1e-6
            && self.underlying_white[1] >= 1.0 - 1e-6
    }

    /// Evaluates the smooth `[0.0..=1.0]` alpha multiplier from both this-layer and
    /// underlying-layer split black/white ramps.
    pub fn evaluate(&self, src_rgb: [f32; 3], dst_rgb: [f32; 3]) -> f32 {
        if self.is_identity() {
            return 1.0;
        }
        let src_v = self.channel.sample(src_rgb);
        let dst_v = self.channel.sample(dst_rgb);
        let a = blend_if_black_ramp(src_v, self.this_black)
            * blend_if_white_ramp(src_v, self.this_white)
            * blend_if_black_ramp(dst_v, self.underlying_black)
            * blend_if_white_ramp(dst_v, self.underlying_white);
        a.clamp(0.0, 1.0)
    }
}

#[inline]
fn blend_if_black_ramp(value: f32, range: [f32; 2]) -> f32 {
    let lo = range[0].min(range[1]).clamp(0.0, 1.0);
    let hi = range[0].max(range[1]).clamp(0.0, 1.0);
    if hi <= 1e-6 {
        return 1.0;
    }
    if value < lo {
        0.0
    } else if value >= hi {
        1.0
    } else {
        let span = hi - lo;
        if span <= 1e-6 {
            1.0
        } else {
            ((value - lo) / span).clamp(0.0, 1.0)
        }
    }
}

#[inline]
fn blend_if_white_ramp(value: f32, range: [f32; 2]) -> f32 {
    let lo = range[0].min(range[1]).clamp(0.0, 1.0);
    let hi = range[0].max(range[1]).clamp(0.0, 1.0);
    if lo >= 1.0 - 1e-6 {
        return 1.0;
    }
    if value <= lo {
        1.0
    } else if value > hi {
        0.0
    } else {
        let span = hi - lo;
        if span <= 1e-6 {
            0.0
        } else {
            ((hi - value) / span).clamp(0.0, 1.0)
        }
    }
}

/// Non-destructive smart filter attached to a [`ComposeLayer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SmartFilter {
    GaussianBlur {
        radius_px: f32,
    },
    MotionBlur {
        radius_px: f32,
        angle_deg: f32,
    },
    RadialBlur {
        strength: f32,
        center_uv: [f32; 2],
    },
    HighPass {
        radius_px: f32,
    },
    UnsharpMask {
        amount: f32,
        radius_px: f32,
        threshold: f32,
    },
    SurfaceBlur {
        radius_px: f32,
        threshold: f32,
    },
}

impl SmartFilter {
    /// Human-readable UI label for the filter stack.
    pub fn label(&self) -> &'static str {
        match self {
            Self::GaussianBlur { .. } => "Gaussian Blur",
            Self::MotionBlur { .. } => "Motion Blur",
            Self::RadialBlur { .. } => "Radial Blur",
            Self::HighPass { .. } => "High Pass",
            Self::UnsharpMask { .. } => "Unsharp Mask",
            Self::SurfaceBlur { .. } => "Surface Blur",
        }
    }
}
