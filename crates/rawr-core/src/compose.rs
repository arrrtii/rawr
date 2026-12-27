//! Non-destructive studio layer compositor data model: blend modes, transforms,
//! smart filters, liquify warp meshes, pixel retouch strokes, adjustments,
//! vector shapes, typography, sky replacement, and `.rawrcomp` sidecar persistence.

use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Current `.rawrcomp` sidecar schema version.
pub const COMPOSE_SCHEMA_VERSION: u32 = 1;

/// Default grid dimension (`64x64`) for non-destructive [`LiquifyMesh`] warp grids.
pub const LIQUIFY_GRID_DIM: usize = 64;

/// Maximum decompressed byte length allowed for a single zlib-compressed compose buffer (256 MiB).
pub const MAX_COMPOSE_DECOMPRESSED_BYTES: usize = 256 * 1024 * 1024;

/// Compact lossless zlib + base64 serde codec for raster masks and pixel layer buffers.
///
/// Serializes as `"z8:<base64(zlib(bytes))>"` so `.rawrcomp` sidecars remain compact on disk,
/// while transparently deserializing both `"z8:..."` strings and legacy JSON `u8` arrays.
mod compressed_bytes {
    use flate2::Compression;
    use flate2::read::ZlibDecoder;
    use flate2::write::ZlibEncoder;
    use serde::de::{self, SeqAccess, Visitor};
    use serde::{Deserializer, Serializer};
    use std::fmt;
    use std::io::{Read, Write};
    use std::sync::Arc;

    const B64_TABLE: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    fn encode_b64(input: &[u8]) -> String {
        let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
        let (chunks, rem) = input.as_chunks::<3>();
        for chunk in chunks {
            let n = (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8) | u32::from(chunk[2]);
            out.push(B64_TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(B64_TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push(B64_TABLE[((n >> 6) & 0x3F) as usize] as char);
            out.push(B64_TABLE[(n & 0x3F) as usize] as char);
        }
        if rem.len() == 1 {
            let n = u32::from(rem[0]) << 16;
            out.push(B64_TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(B64_TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push('=');
            out.push('=');
        } else if rem.len() == 2 {
            let n = (u32::from(rem[0]) << 16) | (u32::from(rem[1]) << 8);
            out.push(B64_TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(B64_TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push(B64_TABLE[((n >> 6) & 0x3F) as usize] as char);
            out.push('=');
        }
        out
    }

    fn decode_b64(input: &str) -> Result<Vec<u8>, String> {
        let mut out = Vec::with_capacity((input.len() / 4) * 3);
        let mut buf = 0u32;
        let mut bits = 0u32;
        for b in input.bytes() {
            if b == b'=' || b.is_ascii_whitespace() {
                continue;
            }
            let val = match b {
                b'A'..=b'Z' => b - b'A',
                b'a'..=b'z' => b - b'a' + 26,
                b'0'..=b'9' => b - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                _ => return Err(format!("invalid base64 byte: {b}")),
            };
            buf = (buf << 6) | u32::from(val);
            bits += 6;
            if bits >= 8 {
                bits -= 8;
                out.push(((buf >> bits) & 0xFF) as u8);
            }
        }
        Ok(out)
    }

    pub fn serialize<S>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
        encoder
            .write_all(bytes)
            .map_err(serde::ser::Error::custom)?;
        let compressed = encoder.finish().map_err(serde::ser::Error::custom)?;
        let mut tagged = String::with_capacity(3 + compressed.len().div_ceil(3) * 4);
        tagged.push_str("z8:");
        tagged.push_str(&encode_b64(&compressed));
        serializer.serialize_str(&tagged)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Arc<Vec<u8>>, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct BytesVisitor;

        impl<'de> Visitor<'de> for BytesVisitor {
            type Value = Vec<u8>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a z8-compressed base64 string or a legacy u8 array")
            }

            fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                let payload = value
                    .strip_prefix("z8:")
                    .ok_or_else(|| E::custom("expected z8: prefix for compressed layer buffer"))?;
                let compressed = decode_b64(payload).map_err(E::custom)?;
                let limit = super::MAX_COMPOSE_DECOMPRESSED_BYTES as u64;
                let mut decoder = ZlibDecoder::new(compressed.as_slice()).take(limit + 1);
                let mut out = Vec::new();
                decoder.read_to_end(&mut out).map_err(E::custom)?;
                if out.len() > super::MAX_COMPOSE_DECOMPRESSED_BYTES {
                    return Err(E::custom(format!(
                        "decompressed compose layer buffer exceeds limit of {} bytes",
                        super::MAX_COMPOSE_DECOMPRESSED_BYTES
                    )));
                }
                Ok(out)
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let cap = seq.size_hint().unwrap_or(0).min(1024 * 1024);
                let mut out = Vec::with_capacity(cap);
                while let Some(b) = seq.next_element::<u8>()? {
                    if out.len() >= super::MAX_COMPOSE_DECOMPRESSED_BYTES {
                        return Err(de::Error::custom(format!(
                            "compose layer buffer exceeds limit of {} bytes",
                            super::MAX_COMPOSE_DECOMPRESSED_BYTES
                        )));
                    }
                    out.push(b);
                }
                Ok(out)
            }
        }

        deserializer.deserialize_any(BytesVisitor).map(Arc::new)
    }
}

/// Helper for serde `#[serde(default = "default_true")]` boolean fields.
fn default_true() -> bool {
    true
}

fn default_line_start() -> [f32; 2] {
    [0.15, 0.5]
}

fn default_line_end() -> [f32; 2] {
    [0.85, 0.5]
}

fn default_font_family() -> String {
    "Sans".to_owned()
}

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

/// Interactive brush tool for sculpting a non-destructive [`LiquifyMesh`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LiquifyTool {
    #[default]
    Push,
    Bloat,
    Pucker,
    TwirlCw,
    TwirlCcw,
    Reconstruct,
    Freeze,
    Thaw,
}

impl LiquifyTool {
    /// All 8 liquify tools in canonical toolbar order.
    pub const ALL: [Self; 8] = [
        Self::Push,
        Self::Bloat,
        Self::Pucker,
        Self::TwirlCw,
        Self::TwirlCcw,
        Self::Reconstruct,
        Self::Freeze,
        Self::Thaw,
    ];

    /// Human-readable UI label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Push => "Push",
            Self::Bloat => "Bloat",
            Self::Pucker => "Pucker",
            Self::TwirlCw => "Twirl CW",
            Self::TwirlCcw => "Twirl CCW",
            Self::Reconstruct => "Reconstruct",
            Self::Freeze => "Freeze",
            Self::Thaw => "Thaw",
        }
    }
}

/// Non-destructive UV displacement grid and freeze mask for image warping.
///
/// Displacement vectors `(dx, dy)` are stored in inverse-pull convention so sampling
/// `source_uv = dst_uv - sample_displacement(dst_uv)` visually moves pixels in the
/// direction of the brush stroke.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LiquifyMesh {
    pub grid_w: u32,
    pub grid_h: u32,
    pub dx: Vec<f32>,
    pub dy: Vec<f32>,
    pub freeze: Vec<f32>,
}

impl Default for LiquifyMesh {
    fn default() -> Self {
        let count = LIQUIFY_GRID_DIM * LIQUIFY_GRID_DIM;
        Self {
            grid_w: LIQUIFY_GRID_DIM as u32,
            grid_h: LIQUIFY_GRID_DIM as u32,
            dx: vec![0.0; count],
            dy: vec![0.0; count],
            freeze: vec![0.0; count],
        }
    }
}

impl LiquifyMesh {
    /// Returns `true` when all warp displacement vectors are effectively zero.
    pub fn is_identity(&self) -> bool {
        self.dx.iter().all(|v| v.abs() <= 1e-6) && self.dy.iter().all(|v| v.abs() <= 1e-6)
    }

    /// Resets all displacements and freeze weights back to zero.
    pub fn reset(&mut self) {
        let count = (self.grid_w as usize).saturating_mul(self.grid_h as usize);
        if self.dx.len() != count {
            self.dx.resize(count, 0.0);
        }
        if self.dy.len() != count {
            self.dy.resize(count, 0.0);
        }
        if self.freeze.len() != count {
            self.freeze.resize(count, 0.0);
        }
        self.dx.fill(0.0);
        self.dy.fill(0.0);
        self.freeze.fill(0.0);
    }

    /// Clears only the freeze protection mask while preserving warp displacements.
    pub fn clear_freeze(&mut self) {
        self.freeze.fill(0.0);
    }

    /// Applies an interactive liquify brush stroke to the displacement / freeze grid.
    pub fn apply_stroke(
        &mut self,
        tool: LiquifyTool,
        from_uv: [f32; 2],
        to_uv: [f32; 2],
        radius_uv: f32,
        strength: f32,
    ) {
        self.apply_stroke_with_selection(tool, from_uv, to_uv, radius_uv, strength, None);
    }

    /// Applies an interactive liquify brush stroke to the displacement / freeze grid,
    /// optionally modulated by an R8 selection mask `(alpha_r8, width, height)`.
    pub fn apply_stroke_with_selection(
        &mut self,
        tool: LiquifyTool,
        from_uv: [f32; 2],
        to_uv: [f32; 2],
        radius_uv: f32,
        strength: f32,
        selection: Option<(&[u8], u32, u32)>,
    ) {
        let gw = self.grid_w as usize;
        let gh = self.grid_h as usize;
        let expected = gw.saturating_mul(gh);
        if gw < 2
            || gh < 2
            || self.dx.len() != expected
            || self.dy.len() != expected
            || self.freeze.len() != expected
        {
            return;
        }
        if !radius_uv.is_finite()
            || radius_uv <= 1e-5
            || !strength.is_finite()
            || strength <= 0.0
            || !from_uv[0].is_finite()
            || !from_uv[1].is_finite()
            || !to_uv[0].is_finite()
            || !to_uv[1].is_finite()
        {
            return;
        }

        let valid_selection = selection.filter(|(buf, w, h)| {
            *w > 0 && *h > 0 && buf.len() >= (*w as usize).saturating_mul(*h as usize)
        });

        let strength = strength.clamp(0.0, 1.0);
        let drag = [to_uv[0] - from_uv[0], to_uv[1] - from_uv[1]];
        let inv_w = 1.0 / (gw - 1) as f32;
        let inv_h = 1.0 / (gh - 1) as f32;

        // Restrict iteration to the grid bounding box covering the brush radius.
        let (min_u, max_u, min_v, max_v) = match tool {
            LiquifyTool::Push
            | LiquifyTool::Reconstruct
            | LiquifyTool::Freeze
            | LiquifyTool::Thaw => (
                from_uv[0].min(to_uv[0]) - radius_uv,
                from_uv[0].max(to_uv[0]) + radius_uv,
                from_uv[1].min(to_uv[1]) - radius_uv,
                from_uv[1].max(to_uv[1]) + radius_uv,
            ),
            LiquifyTool::Bloat
            | LiquifyTool::Pucker
            | LiquifyTool::TwirlCw
            | LiquifyTool::TwirlCcw => (
                to_uv[0] - radius_uv,
                to_uv[0] + radius_uv,
                to_uv[1] - radius_uv,
                to_uv[1] + radius_uv,
            ),
        };

        let x_start = ((min_u.clamp(0.0, 1.0)) * (gw - 1) as f32).floor() as usize;
        let x_end = (((max_u.clamp(0.0, 1.0)) * (gw - 1) as f32).ceil() as usize).min(gw - 1);
        let y_start = ((min_v.clamp(0.0, 1.0)) * (gh - 1) as f32).floor() as usize;
        let y_end = (((max_v.clamp(0.0, 1.0)) * (gh - 1) as f32).ceil() as usize).min(gh - 1);

        for gy in y_start..=y_end {
            let v = gy as f32 * inv_h;
            let row_offset = gy * gw;
            for gx in x_start..=x_end {
                let u = gx as f32 * inv_w;
                let idx = row_offset + gx;

                let sel_weight = match valid_selection {
                    Some((buf, sw, sh)) => sample_r8_bilinear(buf, sw, sh, u, v),
                    None => 1.0,
                };
                if sel_weight <= 1e-6 {
                    continue;
                }

                let dist = match tool {
                    LiquifyTool::Push
                    | LiquifyTool::Reconstruct
                    | LiquifyTool::Freeze
                    | LiquifyTool::Thaw => point_segment_distance([u, v], from_uv, to_uv),
                    LiquifyTool::Bloat
                    | LiquifyTool::Pucker
                    | LiquifyTool::TwirlCw
                    | LiquifyTool::TwirlCcw => {
                        let rx = u - to_uv[0];
                        let ry = v - to_uv[1];
                        (rx * rx + ry * ry).sqrt()
                    }
                };

                if dist >= radius_uv {
                    continue;
                }

                // Smooth C1 cosine bell falloff: 1 at center/segment, 0 at radius_uv.
                let t = (dist / radius_uv).clamp(0.0, 1.0);
                let falloff = 0.5 * (1.0 + (std::f32::consts::PI * t).cos()) * sel_weight;

                match tool {
                    LiquifyTool::Freeze => {
                        self.freeze[idx] = (self.freeze[idx] + falloff * strength).clamp(0.0, 1.0);
                    }
                    LiquifyTool::Thaw => {
                        self.freeze[idx] = (self.freeze[idx] - falloff * strength).clamp(0.0, 1.0);
                    }
                    LiquifyTool::Reconstruct => {
                        let unfreeze = (1.0 - self.freeze[idx]).clamp(0.0, 1.0);
                        let decay = (1.0 - falloff * strength * unfreeze).clamp(0.0, 1.0);
                        self.dx[idx] *= decay;
                        self.dy[idx] *= decay;
                    }
                    LiquifyTool::Push => {
                        let unfreeze = (1.0 - self.freeze[idx]).clamp(0.0, 1.0);
                        let w = falloff * strength * unfreeze;
                        self.dx[idx] = (self.dx[idx] + drag[0] * w).clamp(-0.5, 0.5);
                        self.dy[idx] = (self.dy[idx] + drag[1] * w).clamp(-0.5, 0.5);
                    }
                    LiquifyTool::Bloat => {
                        let unfreeze = (1.0 - self.freeze[idx]).clamp(0.0, 1.0);
                        let rx = u - to_uv[0];
                        let ry = v - to_uv[1];
                        let w = falloff * strength * unfreeze * 0.35;
                        self.dx[idx] = (self.dx[idx] + rx * w).clamp(-0.5, 0.5);
                        self.dy[idx] = (self.dy[idx] + ry * w).clamp(-0.5, 0.5);
                    }
                    LiquifyTool::Pucker => {
                        let unfreeze = (1.0 - self.freeze[idx]).clamp(0.0, 1.0);
                        let rx = u - to_uv[0];
                        let ry = v - to_uv[1];
                        let w = falloff * strength * unfreeze * 0.35;
                        self.dx[idx] = (self.dx[idx] - rx * w).clamp(-0.5, 0.5);
                        self.dy[idx] = (self.dy[idx] - ry * w).clamp(-0.5, 0.5);
                    }
                    LiquifyTool::TwirlCw | LiquifyTool::TwirlCcw => {
                        let unfreeze = (1.0 - self.freeze[idx]).clamp(0.0, 1.0);
                        let rx = u - to_uv[0];
                        let ry = v - to_uv[1];
                        let sign = if matches!(tool, LiquifyTool::TwirlCw) {
                            1.0
                        } else {
                            -1.0
                        };
                        let theta = sign * falloff * strength * unfreeze * 0.5;
                        let cos_t = theta.cos();
                        let sin_t = theta.sin();
                        // Inverse rotation rot(-theta, rel): sample_uv = p - disp = c + rot(-theta, rel)
                        let src_rx = rx * cos_t + ry * sin_t;
                        let src_ry = -rx * sin_t + ry * cos_t;
                        self.dx[idx] = (self.dx[idx] + (rx - src_rx)).clamp(-0.5, 0.5);
                        self.dy[idx] = (self.dy[idx] + (ry - src_ry)).clamp(-0.5, 0.5);
                    }
                }
            }
        }
    }

    /// Bilinearly samples the displacement vector `(dx, dy)` at normalized image UV `(u, v)`,
    /// cleanly clamped at image borders.
    pub fn sample_displacement(&self, u: f32, v: f32) -> [f32; 2] {
        let gw = self.grid_w as usize;
        let gh = self.grid_h as usize;
        let expected = gw.saturating_mul(gh);
        if gw < 2 || gh < 2 || self.dx.len() != expected || self.dy.len() != expected {
            return [0.0, 0.0];
        }

        let u_clamped = if u.is_finite() {
            u.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let v_clamped = if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let fx = u_clamped * (gw - 1) as f32;
        let fy = v_clamped * (gh - 1) as f32;
        let x0 = (fx.floor() as usize).min(gw - 1);
        let y0 = (fy.floor() as usize).min(gh - 1);
        let x1 = (x0 + 1).min(gw - 1);
        let y1 = (y0 + 1).min(gh - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let i00 = y0 * gw + x0;
        let i10 = y0 * gw + x1;
        let i01 = y1 * gw + x0;
        let i11 = y1 * gw + x1;

        let dx0 = self.dx[i00] * (1.0 - tx) + self.dx[i10] * tx;
        let dx1 = self.dx[i01] * (1.0 - tx) + self.dx[i11] * tx;
        let dy0 = self.dy[i00] * (1.0 - tx) + self.dy[i10] * tx;
        let dy1 = self.dy[i01] * (1.0 - tx) + self.dy[i11] * tx;

        [dx0 * (1.0 - ty) + dx1 * ty, dy0 * (1.0 - ty) + dy1 * ty]
    }
}

fn sample_r8_bilinear(buf: &[u8], width: u32, height: u32, u: f32, v: f32) -> f32 {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 {
        return 1.0;
    }
    let fx = u.clamp(0.0, 1.0) * (w.saturating_sub(1)) as f32;
    let fy = v.clamp(0.0, 1.0) * (h.saturating_sub(1)) as f32;
    let x0 = (fx.floor() as usize).min(w - 1);
    let y0 = (fy.floor() as usize).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let v00 = f32::from(buf[y0 * w + x0]);
    let v10 = f32::from(buf[y0 * w + x1]);
    let v01 = f32::from(buf[y1 * w + x0]);
    let v11 = f32::from(buf[y1 * w + x1]);
    let top = v00 * (1.0 - tx) + v10 * tx;
    let bot = v01 * (1.0 - tx) + v11 * tx;
    ((top * (1.0 - ty) + bot * ty) / 255.0).clamp(0.0, 1.0)
}

fn point_segment_distance(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len_sq = abx * abx + aby * aby;
    let t = if len_sq > 1e-12 {
        (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cx = a[0] + t * abx;
    let cy = a[1] + t * aby;
    let dx = p[0] - cx;
    let dy = p[1] - cy;
    (dx * dx + dy * dy).sqrt()
}

/// Tonal range target for non-destructive Dodge and Burn retouch brushes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ToneRange {
    Shadows,
    #[default]
    Midtones,
    Highlights,
}

impl ToneRange {
    /// All 3 tone ranges in canonical order.
    pub const ALL: [Self; 3] = [Self::Shadows, Self::Midtones, Self::Highlights];

    /// Human-readable UI label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Shadows => "Shadows",
            Self::Midtones => "Midtones",
            Self::Highlights => "Highlights",
        }
    }
}

/// Active pixel retouching brush tool selector for the compositor toolbar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RetouchTool {
    #[default]
    Dodge,
    Burn,
    Sponge,
    CloneStamp,
    HealBrush,
    Paint,
    Erase,
    PatchTransfer,
    BlurBrush,
    SharpenBrush,
    SmudgeBrush,
}

impl RetouchTool {
    /// All 11 retouch tools in canonical toolbar order.
    pub const ALL: [Self; 11] = [
        Self::Dodge,
        Self::Burn,
        Self::Sponge,
        Self::CloneStamp,
        Self::HealBrush,
        Self::Paint,
        Self::Erase,
        Self::PatchTransfer,
        Self::BlurBrush,
        Self::SharpenBrush,
        Self::SmudgeBrush,
    ];

    /// Human-readable UI label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Dodge => "Dodge",
            Self::Burn => "Burn",
            Self::Sponge => "Sponge",
            Self::CloneStamp => "Clone Stamp",
            Self::HealBrush => "Healing Brush",
            Self::Paint => "Paint Brush",
            Self::Erase => "Eraser",
            Self::PatchTransfer => "Patch / Move",
            Self::BlurBrush => "Blur Brush",
            Self::SharpenBrush => "Sharpen Brush",
            Self::SmudgeBrush => "Smudge Brush",
        }
    }
}

/// Operation parameters for a single non-destructive [`RetouchStroke`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetouchStrokeKind {
    Dodge {
        range: ToneRange,
        exposure: f32,
    },
    Burn {
        range: ToneRange,
        exposure: f32,
    },
    Sponge {
        saturate: bool,
        flow: f32,
    },
    CloneStamp {
        source_uv: [f32; 2],
        opacity: f32,
    },
    HealBrush {
        source_uv: [f32; 2],
        opacity: f32,
    },
    Paint {
        color_rgba: [f32; 4],
        opacity: f32,
    },
    Erase {
        opacity: f32,
    },
    PatchTransfer {
        lasso_uv: Vec<[f32; 2]>,
        target_offset_uv: [f32; 2],
        move_mode: bool,
    },
    BlurBrush {
        strength: f32,
    },
    SharpenBrush {
        strength: f32,
    },
    SmudgeBrush {
        strength: f32,
    },
}

impl RetouchStrokeKind {
    /// Returns the matching [`RetouchTool`] category for this stroke.
    pub fn tool(&self) -> RetouchTool {
        match self {
            Self::Dodge { .. } => RetouchTool::Dodge,
            Self::Burn { .. } => RetouchTool::Burn,
            Self::Sponge { .. } => RetouchTool::Sponge,
            Self::CloneStamp { .. } => RetouchTool::CloneStamp,
            Self::HealBrush { .. } => RetouchTool::HealBrush,
            Self::Paint { .. } => RetouchTool::Paint,
            Self::Erase { .. } => RetouchTool::Erase,
            Self::PatchTransfer { .. } => RetouchTool::PatchTransfer,
            Self::BlurBrush { .. } => RetouchTool::BlurBrush,
            Self::SharpenBrush { .. } => RetouchTool::SharpenBrush,
            Self::SmudgeBrush { .. } => RetouchTool::SmudgeBrush,
        }
    }

    /// Human-readable label for history and stroke inspection.
    pub fn label(&self) -> &'static str {
        self.tool().label()
    }
}

/// Non-destructive pixel retouch stroke stored in normalized image UV coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetouchStroke {
    pub id: u64,
    pub kind: RetouchStrokeKind,
    pub points_uv: Vec<[f32; 2]>,
    pub radius_uv: f32,
    pub hardness: f32,
    #[serde(default)]
    pub target_layer_id: Option<String>,
    #[serde(default)]
    pub sample_all_layers: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection_mask: Option<ComposeLayerMask>,
}

impl RetouchStroke {
    /// Constructs a new [`RetouchStroke`] targeting the default active/base layer.
    pub fn new(
        id: u64,
        kind: RetouchStrokeKind,
        points_uv: Vec<[f32; 2]>,
        radius_uv: f32,
        hardness: f32,
    ) -> Self {
        Self {
            id,
            kind,
            points_uv,
            radius_uv,
            hardness,
            target_layer_id: None,
            sample_all_layers: false,
            selection_mask: None,
        }
    }
}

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

/// Horizontal text alignment for a [`TextLayerSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TextAlign {
    #[default]
    Left,
    Center,
    Right,
}

impl TextAlign {
    /// All 3 text alignments.
    pub const ALL: [Self; 3] = [Self::Left, Self::Center, Self::Right];

    /// Human-readable UI label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Left => "Left",
            Self::Center => "Center",
            Self::Right => "Right",
        }
    }
}

/// Non-destructive vector typography layer descriptor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TextLayerSpec {
    pub text: String,
    pub font_size_px: f32,
    pub color_rgba: [f32; 4],
    pub align: TextAlign,
    pub letter_spacing: f32,
    pub stroke_width_px: f32,
    pub stroke_color_rgba: [f32; 4],
    pub shadow_offset_px: [f32; 2],
    pub shadow_color_rgba: [f32; 4],
    #[serde(default = "default_font_family")]
    pub font_family: String,
    #[serde(default)]
    pub bold: bool,
    #[serde(default)]
    pub italic: bool,
}

impl Default for TextLayerSpec {
    fn default() -> Self {
        Self {
            text: "Text".to_owned(),
            font_size_px: 48.0,
            color_rgba: [1.0, 1.0, 1.0, 1.0],
            align: TextAlign::Left,
            letter_spacing: 0.0,
            stroke_width_px: 0.0,
            stroke_color_rgba: [0.0, 0.0, 0.0, 1.0],
            shadow_offset_px: [0.0, 0.0],
            shadow_color_rgba: [0.0, 0.0, 0.0, 0.5],
            font_family: default_font_family(),
            bold: false,
            italic: false,
        }
    }
}

/// Control anchor for a cubic Bezier [`VectorPath`] in normalized `[0..1]` UV coordinates.
///
/// `in_handle_uv` and `out_handle_uv` are absolute control-point positions in canvas UV space
/// (equal to `pos_uv` for a sharp corner anchor; see [`Self::corner`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct BezierAnchor {
    pub pos_uv: [f32; 2],
    pub in_handle_uv: [f32; 2],
    pub out_handle_uv: [f32; 2],
}

impl BezierAnchor {
    /// Creates a sharp corner anchor whose incoming and outgoing handles coincide with `pos_uv`.
    pub fn corner(pos_uv: [f32; 2]) -> Self {
        Self {
            pos_uv,
            in_handle_uv: pos_uv,
            out_handle_uv: pos_uv,
        }
    }
}

/// Non-destructive cubic Bezier vector path stored in normalized `[0..1]` UV coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct VectorPath {
    pub anchors: Vec<BezierAnchor>,
    pub closed: bool,
}

impl VectorPath {
    /// Flattens this cubic Bezier path into a dense polyline with `steps_per_seg` subdivisions
    /// per cubic segment.
    pub fn sample_polyline(&self, steps_per_seg: usize) -> Vec<[f32; 2]> {
        let n = self.anchors.len();
        if n == 0 {
            return Vec::new();
        }
        if n == 1 {
            return vec![self.anchors[0].pos_uv];
        }

        let steps = steps_per_seg.max(1);
        let seg_count = if self.closed { n } else { n - 1 };
        let mut out = Vec::with_capacity(1 + seg_count * steps);
        out.push(self.anchors[0].pos_uv);

        for i in 0..seg_count {
            let a = self.anchors[i];
            let b = self.anchors[(i + 1) % n];
            let p0 = a.pos_uv;
            let p1 = a.out_handle_uv;
            let p2 = b.in_handle_uv;
            let p3 = b.pos_uv;

            for s in 1..=steps {
                let t = s as f32 / steps as f32;
                let mt = 1.0 - t;
                let mt2 = mt * mt;
                let t2 = t * t;
                let w0 = mt2 * mt;
                let w1 = 3.0 * mt2 * t;
                let w2 = 3.0 * mt * t2;
                let w3 = t2 * t;
                out.push([
                    w0 * p0[0] + w1 * p1[0] + w2 * p2[0] + w3 * p3[0],
                    w0 * p0[1] + w1 * p1[1] + w2 * p2[1] + w3 * p3[1],
                ]);
            }
        }

        out
    }
}

/// Vector primitive geometry for a shape compositor layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VectorShapeKind {
    Rectangle {
        corner_radius_uv: f32,
    },
    Ellipse,
    Line {
        thickness_px: f32,
        #[serde(default = "default_line_start")]
        start_uv: [f32; 2],
        #[serde(default = "default_line_end")]
        end_uv: [f32; 2],
    },
    CustomPath(VectorPath),
}

impl VectorShapeKind {
    /// Human-readable shape primitive label.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Rectangle { .. } => "Rectangle",
            Self::Ellipse => "Ellipse",
            Self::Line { .. } => "Line",
            Self::CustomPath(_) => "Custom Path",
        }
    }
}

/// Raster alpha mask attached to a [`ComposeLayer`], zlib-compressed in `.rawrcomp` sidecars.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ComposeLayerMask {
    pub width: u32,
    pub height: u32,
    pub inverted: bool,
    pub feather_px: f32,
    #[serde(with = "compressed_bytes")]
    pub alpha_r8: Arc<Vec<u8>>,
}

impl ComposeLayerMask {
    /// Creates a mask from an existing R8 alpha buffer, wrapping it in copy-on-write `Arc`.
    pub fn new(width: u32, height: u32, alpha_r8: Vec<u8>) -> Self {
        Self {
            width,
            height,
            inverted: false,
            feather_px: 0.0,
            alpha_r8: Arc::new(alpha_r8),
        }
    }

    /// Creates a uniform mask filled with `fill_alpha` (`0` = hidden, `255` = revealed).
    pub fn solid(width: u32, height: u32, fill_alpha: u8) -> Self {
        let len = (width as usize).saturating_mul(height as usize);
        Self::new(width, height, vec![fill_alpha; len])
    }

    /// Returns a mutable reference to the R8 alpha buffer, cloning on write only if shared.
    pub fn alpha_mut(&mut self) -> &mut Vec<u8> {
        Arc::make_mut(&mut self.alpha_r8)
    }
}

/// Content source / generator for a [`ComposeLayer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ComposeLayerKind {
    #[default]
    SmartRawBase,
    ImageFile {
        path: PathBuf,
    },
    PixelLayer {
        width: u32,
        height: u32,
        #[serde(with = "compressed_bytes")]
        rgba8: Arc<Vec<u8>>,
    },
    SolidFill {
        color_rgba: [f32; 4],
    },
    GradientFill {
        start_rgba: [f32; 4],
        end_rgba: [f32; 4],
        start_uv: [f32; 2],
        end_uv: [f32; 2],
        radial: bool,
    },
    Adjustment(ComposeAdjustment),
    Text(TextLayerSpec),
    Shape {
        kind: VectorShapeKind,
        fill_rgba: [f32; 4],
        stroke_rgba: [f32; 4],
        stroke_width_px: f32,
    },
    SkyReplacement(SkyReplacementSpec),
    Group {
        #[serde(default = "default_true")]
        pass_through: bool,
        #[serde(default = "default_true")]
        expanded: bool,
    },
}

impl ComposeLayerKind {
    /// Human-readable layer kind label.
    pub fn label(&self) -> &'static str {
        match self {
            Self::SmartRawBase => "RAW Base",
            Self::ImageFile { .. } => "Image Layer",
            Self::PixelLayer { .. } => "Pixel Layer",
            Self::SolidFill { .. } => "Solid Fill",
            Self::GradientFill { .. } => "Gradient Fill",
            Self::Adjustment(adj) => adj.label(),
            Self::Text(_) => "Text Layer",
            Self::Shape { kind, .. } => kind.label(),
            Self::SkyReplacement(_) => "Sky Replacement",
            Self::Group { .. } => "Group",
        }
    }
}

/// Single non-destructive Generative Fill candidate stored inside a [`ComposeLayer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerativeFillVariant {
    pub seed: u64,
    #[serde(with = "compressed_bytes")]
    pub rgba8: Arc<Vec<u8>>,
}

/// Non-destructive AI Generative Fill metadata and switchable candidate variations
/// attached to a Compose [`ComposeLayerKind::PixelLayer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerativeFillLayerData {
    pub prompt: String,
    #[serde(default)]
    pub negative_prompt: String,
    pub engine_label: String,
    pub steps: u32,
    pub guidance_scale: f32,
    pub active_variant: usize,
    pub variants: Vec<GenerativeFillVariant>,
}

/// Single layer entry inside a [`ComposeDocument`] layer stack (bottom-to-top order).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ComposeLayer {
    pub id: String,
    pub name: String,
    pub visible: bool,
    pub locked: bool,
    pub blend_mode: BlendMode,
    pub opacity: f32,
    pub fill_opacity: f32,
    pub clip_to_below: bool,
    pub transform: LayerTransform,
    pub mask: Option<ComposeLayerMask>,
    #[serde(default = "default_true")]
    pub mask_linked: bool,
    pub filters: Vec<SmartFilter>,
    #[serde(default)]
    pub effects: LayerEffects,
    #[serde(default)]
    pub blend_if: BlendIfSettings,
    #[serde(default)]
    pub parent_group_id: Option<String>,
    #[serde(default)]
    pub liquify: Option<LiquifyMesh>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generative_fill: Option<GenerativeFillLayerData>,
    pub kind: ComposeLayerKind,
}

impl Default for ComposeLayer {
    fn default() -> Self {
        Self::smart_raw_base()
    }
}

impl ComposeLayer {
    /// Constructs the default bottom `"RAW Base"` smart layer.
    pub fn smart_raw_base() -> Self {
        Self {
            id: "raw_base".to_owned(),
            name: "RAW Base".to_owned(),
            visible: true,
            locked: false,
            blend_mode: BlendMode::Normal,
            opacity: 1.0,
            fill_opacity: 1.0,
            clip_to_below: false,
            transform: LayerTransform::default(),
            mask: None,
            mask_linked: true,
            filters: Vec::new(),
            effects: LayerEffects::default(),
            blend_if: BlendIfSettings::default(),
            parent_group_id: None,
            liquify: None,
            generative_fill: None,
            kind: ComposeLayerKind::SmartRawBase,
        }
    }

    /// Switches the active Generative Fill variation in O(1) via shared `Arc` swap.
    /// Returns `true` if the active variant changed.
    pub fn select_generative_fill_variant(&mut self, variant_idx: usize) -> bool {
        let Some(gen_fill) = self.generative_fill.as_mut() else {
            return false;
        };
        if variant_idx >= gen_fill.variants.len() || gen_fill.active_variant == variant_idx {
            return false;
        }
        gen_fill.active_variant = variant_idx;
        let next_pixels = Arc::clone(&gen_fill.variants[variant_idx].rgba8);
        if let ComposeLayerKind::PixelLayer { rgba8, .. } = &mut self.kind {
            *rgba8 = next_pixels;
        }
        true
    }
}

/// Non-destructive canvas crop, straighten angle, explicit canvas dimensions, and studio guides.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CanvasCropSpec {
    /// Normalized crop rectangle `[x_min, y_min, x_max, y_max]` in `[0..1]` UV space.
    pub crop_uv: Option<[f32; 4]>,
    /// Clockwise straighten angle in degrees.
    pub straighten_deg: f32,
    /// Optional explicit canvas dimensions `[width, height]` in pixels.
    pub canvas_size_override: Option<[u32; 2]>,
    /// Horizontal guide positions in normalized `[0..1]` V coordinates.
    pub guides_h: Vec<f32>,
    /// Vertical guide positions in normalized `[0..1]` U coordinates.
    pub guides_v: Vec<f32>,
    /// Whether interactive drag/crop tools snap to active guides.
    pub snap_to_guides: bool,
}

impl Default for CanvasCropSpec {
    fn default() -> Self {
        Self {
            crop_uv: None,
            straighten_deg: 0.0,
            canvas_size_override: None,
            guides_h: Vec::new(),
            guides_v: Vec::new(),
            snap_to_guides: true,
        }
    }
}

impl CanvasCropSpec {
    /// Returns `true` when no crop, straighten rotation, size override, or guides are set.
    pub fn is_identity(&self) -> bool {
        self.crop_uv.is_none()
            && self.straighten_deg.abs() <= 1e-6
            && self.canvas_size_override.is_none()
            && self.guides_h.is_empty()
            && self.guides_v.is_empty()
    }

    /// Returns `true` when a crop rectangle, non-zero straighten angle, or explicit canvas
    /// size override requires geometric pixel resampling.
    ///
    /// Ignores visual ruler guides (`guides_h`, `guides_v`, `snap_to_guides`) so placing
    /// guides never triggers expensive full-resolution crop or mask buffer copies.
    pub fn has_geometry_transform(&self) -> bool {
        self.crop_uv.is_some()
            || self.straighten_deg.abs() > 1e-4
            || self.canvas_size_override.is_some()
    }
}

/// Complete non-destructive `.rawrcomp` layer compositor sidecar document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ComposeDocument {
    pub schema_version: u32,
    pub base_photo_path: Option<PathBuf>,
    pub layers: Vec<ComposeLayer>,
    pub liquify: LiquifyMesh,
    pub retouch_strokes: Vec<RetouchStroke>,
    #[serde(default)]
    pub canvas: CanvasCropSpec,
}

impl Default for ComposeDocument {
    fn default() -> Self {
        Self {
            schema_version: COMPOSE_SCHEMA_VERSION,
            base_photo_path: None,
            layers: vec![ComposeLayer::smart_raw_base()],
            liquify: LiquifyMesh::default(),
            retouch_strokes: Vec::new(),
            canvas: CanvasCropSpec::default(),
        }
    }
}

impl ComposeDocument {
    /// Returns the sidecar path `<photo>.rawrcomp` associated with `photo_path`.
    pub fn sidecar_path_for(photo_path: &Path) -> PathBuf {
        let mut os = photo_path.as_os_str().to_os_string();
        os.push(".rawrcomp");
        PathBuf::from(os)
    }

    /// Serializes this document to pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Deserializes a document from JSON.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }

    /// Atomically saves this document to `path` via a sibling temporary file and rename.
    pub fn save_to_path(&self, path: &Path) -> io::Result<()> {
        let payload = serde_json::to_vec_pretty(self)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
        crate::catalog_types::atomic_write_bytes(path, &payload)
    }

    /// Loads a [`ComposeDocument`] from `path`.
    pub fn load_from_path(path: &Path) -> io::Result<Self> {
        let raw = fs::read_to_string(path)?;
        serde_json::from_str(&raw).map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))
    }

    /// Returns a cloned document with all pixel-unit dimensions scaled by `scale_factor`
    /// (for full-resolution export parity relative to preview resolution).
    pub fn scaled_for_resolution(&self, scale_factor: f32) -> Self {
        let s = if scale_factor.is_finite() && scale_factor > 0.0 {
            scale_factor
        } else {
            1.0
        };
        if (s - 1.0).abs() <= 1e-6 {
            return self.clone();
        }

        let mut out = self.clone();
        for layer in &mut out.layers {
            if let Some(mask) = &mut layer.mask {
                mask.feather_px *= s;
            }
            for filter in &mut layer.filters {
                match filter {
                    SmartFilter::GaussianBlur { radius_px }
                    | SmartFilter::MotionBlur { radius_px, .. }
                    | SmartFilter::HighPass { radius_px }
                    | SmartFilter::UnsharpMask { radius_px, .. }
                    | SmartFilter::SurfaceBlur { radius_px, .. } => {
                        *radius_px *= s;
                    }
                    SmartFilter::RadialBlur { .. } => {}
                }
            }
            layer.effects = layer.effects.scaled(s);
            match &mut layer.kind {
                ComposeLayerKind::Text(spec) => {
                    spec.font_size_px *= s;
                    spec.letter_spacing *= s;
                    spec.stroke_width_px *= s;
                    spec.shadow_offset_px[0] *= s;
                    spec.shadow_offset_px[1] *= s;
                }
                ComposeLayerKind::Shape {
                    kind,
                    stroke_width_px,
                    ..
                } => {
                    *stroke_width_px *= s;
                    if let VectorShapeKind::Line { thickness_px, .. } = kind {
                        *thickness_px *= s;
                    }
                }
                _ => {}
            }
        }
        for stroke in &mut out.retouch_strokes {
            if let Some(mask) = &mut stroke.selection_mask {
                mask.feather_px *= s;
            }
        }
        out
    }

    /// Returns `true` when the document contains any non-default layers, transforms, masks,
    /// smart filters, layer effects, blend-if ramps, canvas crops/guides, liquify warps,
    /// or retouch strokes.
    pub fn has_non_default_edits(&self) -> bool {
        if !self.liquify.is_identity()
            || !self.retouch_strokes.is_empty()
            || !self.canvas.is_identity()
        {
            return true;
        }
        if self.layers.len() != 1 {
            return true;
        }
        let base = &self.layers[0];
        base.kind != ComposeLayerKind::SmartRawBase
            || !base.visible
            || base.blend_mode != BlendMode::Normal
            || (base.opacity - 1.0).abs() > 1e-6
            || (base.fill_opacity - 1.0).abs() > 1e-6
            || base.clip_to_below
            || !base.transform.is_identity()
            || base.mask.is_some()
            || !base.filters.is_empty()
            || !base.effects.is_empty()
            || !base.blend_if.is_identity()
            || base.parent_group_id.is_some()
            || base.liquify.as_ref().is_some_and(|m| !m.is_identity())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn blend_mode_all_16_have_unique_psd_keys_and_ids() {
        assert_eq!(BlendMode::ALL.len(), 16);
        let mut ids = HashSet::new();
        let mut keys = HashSet::new();
        let mut labels = HashSet::new();
        for mode in BlendMode::ALL {
            assert!(ids.insert(mode.as_u32()), "duplicate id for {mode:?}");
            assert!(
                keys.insert(mode.psd_key()),
                "duplicate PSD key for {mode:?}"
            );
            assert!(labels.insert(mode.label()), "duplicate label for {mode:?}");
            assert!(!mode.label().is_empty());
        }
        assert_eq!(BlendMode::default(), BlendMode::Normal);
        assert_eq!(BlendMode::Normal.psd_key(), *b"norm");
        assert_eq!(BlendMode::Luminosity.psd_key(), *b"lum ");
    }

    #[test]
    fn layer_transform_inverse_map_handles_scale_rotate_flip_offset() {
        let identity = LayerTransform::default();
        assert!(identity.is_identity());
        let uv = identity.inverse_map_uv([0.23, 0.77]);
        assert!((uv[0] - 0.23).abs() < 1e-6);
        assert!((uv[1] - 0.77).abs() < 1e-6);

        // Offset: layer shifted by (+0.1, -0.2), so canvas [0.6, 0.3] maps to center [0.5, 0.5].
        let translated = LayerTransform {
            offset_uv: [0.1, -0.2],
            ..Default::default()
        };
        assert!(!translated.is_identity());
        let mapped = translated.inverse_map_uv([0.6, 0.3]);
        assert!((mapped[0] - 0.5).abs() < 1e-6);
        assert!((mapped[1] - 0.5).abs() < 1e-6);

        // Scale 2x around center: canvas [0.75, 0.25] maps to [0.625, 0.375].
        let scaled = LayerTransform {
            scale: [2.0, 2.0],
            ..Default::default()
        };
        let mapped = scaled.inverse_map_uv([0.75, 0.25]);
        assert!((mapped[0] - 0.625).abs() < 1e-6);
        assert!((mapped[1] - 0.375).abs() < 1e-6);

        // Flip horizontally and vertically around center.
        let flipped = LayerTransform {
            flip_h: true,
            flip_v: true,
            ..Default::default()
        };
        let mapped = flipped.inverse_map_uv([0.8, 0.3]);
        assert!((mapped[0] - 0.2).abs() < 1e-6);
        assert!((mapped[1] - 0.7).abs() < 1e-6);

        // Clockwise 90-degree rotation: forward maps [0.8, 0.5] (+0.3, 0) -> [0.5, 0.8] (0, +0.3).
        let rotated = LayerTransform {
            rotation_deg: 90.0,
            ..Default::default()
        };
        let mapped = rotated.inverse_map_uv([0.5, 0.8]);
        assert!((mapped[0] - 0.8).abs() < 1e-5);
        assert!((mapped[1] - 0.5).abs() < 1e-5);

        // Combined flip + scale + skew + rotate + offset roundtrip against forward formula.
        let combined = LayerTransform {
            offset_uv: [0.07, -0.04],
            scale: [1.5, 0.8],
            rotation_deg: 33.0,
            flip_h: true,
            flip_v: false,
            skew: [0.2, -0.1],
        };
        let src = [0.68_f32, 0.34_f32];
        let mut x = src[0] - 0.5;
        let mut y = src[1] - 0.5;
        if combined.flip_h {
            x = -x;
        }
        if combined.flip_v {
            y = -y;
        }
        x *= combined.scale[0];
        y *= combined.scale[1];
        let sx = x + combined.skew[0] * y;
        let sy = combined.skew[1] * x + y;
        let rad = combined.rotation_deg.to_radians();
        let rx = sx * rad.cos() - sy * rad.sin();
        let ry = sx * rad.sin() + sy * rad.cos();
        let dst = [
            rx + 0.5 + combined.offset_uv[0],
            ry + 0.5 + combined.offset_uv[1],
        ];
        let recovered = combined.inverse_map_uv(dst);
        assert!((recovered[0] - src[0]).abs() < 1e-5);
        assert!((recovered[1] - src[1]).abs() < 1e-5);
    }

    #[test]
    fn liquify_mesh_push_bloat_freeze_and_reconstruct() {
        let mut mesh = LiquifyMesh::default();
        assert_eq!(mesh.grid_w as usize, LIQUIFY_GRID_DIM);
        assert_eq!(mesh.grid_h as usize, LIQUIFY_GRID_DIM);
        assert!(mesh.is_identity());
        assert_eq!(mesh.sample_displacement(-0.2, 1.4), [0.0, 0.0]);

        // Push rightward: inverse-pull displacement points in +x direction along drag.
        mesh.apply_stroke(LiquifyTool::Push, [0.45, 0.5], [0.55, 0.5], 0.15, 1.0);
        assert!(!mesh.is_identity());
        let pushed = mesh.sample_displacement(0.5, 0.5);
        assert!(
            pushed[0] > 0.05,
            "expected positive x push displacement, got {pushed:?}"
        );
        assert!(pushed[1].abs() < 1e-4);
        assert_eq!(mesh.sample_displacement(0.05, 0.05), [0.0, 0.0]);

        // Reconstruct decays displacement back toward zero.
        let before_reconstruct = pushed[0].abs();
        mesh.apply_stroke(LiquifyTool::Reconstruct, [0.5, 0.5], [0.5, 0.5], 0.2, 0.75);
        let after_reconstruct = mesh.sample_displacement(0.5, 0.5)[0].abs();
        assert!(after_reconstruct < before_reconstruct * 0.5);

        // Bloat pushes radially outward from stroke center.
        mesh.reset();
        assert!(mesh.is_identity());
        mesh.apply_stroke(LiquifyTool::Bloat, [0.5, 0.5], [0.5, 0.5], 0.2, 1.0);
        let right = mesh.sample_displacement(0.58, 0.5);
        let left = mesh.sample_displacement(0.42, 0.5);
        let down = mesh.sample_displacement(0.5, 0.58);
        assert!(right[0] > 0.005);
        assert!(left[0] < -0.005);
        assert!(down[1] > 0.005);

        // Twirl CW rotates tangentially (+y on the right side in UV space).
        mesh.reset();
        mesh.apply_stroke(LiquifyTool::TwirlCw, [0.5, 0.5], [0.5, 0.5], 0.2, 1.0);
        let twirl_right = mesh.sample_displacement(0.58, 0.5);
        assert!(twirl_right[1] > 0.005);

        // Freeze blocks subsequent warps; Thaw restores responsiveness.
        mesh.reset();
        mesh.apply_stroke(LiquifyTool::Freeze, [0.5, 0.5], [0.5, 0.5], 0.2, 1.0);
        mesh.apply_stroke(LiquifyTool::Freeze, [0.5, 0.5], [0.5, 0.5], 0.2, 1.0);
        mesh.apply_stroke(LiquifyTool::Push, [0.5, 0.5], [0.55, 0.5], 0.08, 1.0);
        let frozen_disp = mesh.sample_displacement(0.5, 0.5);
        assert!(
            frozen_disp[0].abs() < 1e-3,
            "frozen region should resist push, got {frozen_disp:?}"
        );

        mesh.apply_stroke(LiquifyTool::Thaw, [0.5, 0.5], [0.5, 0.5], 0.2, 1.0);
        mesh.apply_stroke(LiquifyTool::Push, [0.5, 0.5], [0.55, 0.5], 0.08, 1.0);
        let thawed_disp = mesh.sample_displacement(0.5, 0.5);
        assert!(thawed_disp[0] > 0.01);
        mesh.clear_freeze();
        assert!(mesh.freeze.iter().all(|&f| f == 0.0));
    }

    #[test]
    fn compose_document_roundtrips_zlib_masks_and_pixel_layers_atomically() {
        let default_doc = ComposeDocument::default();
        assert_eq!(default_doc.layers.len(), 1);
        assert_eq!(default_doc.layers[0].name, "RAW Base");
        assert_eq!(default_doc.layers[0].kind, ComposeLayerKind::SmartRawBase);
        assert!(!default_doc.has_non_default_edits());

        let sidecar = ComposeDocument::sidecar_path_for(Path::new("photos/DSC0001.ARW"));
        assert_eq!(sidecar, PathBuf::from("photos/DSC0001.ARW.rawrcomp"));

        let mut doc = default_doc;
        doc.base_photo_path = Some(PathBuf::from("photos/DSC0001.ARW"));
        doc.layers[0].filters.push(SmartFilter::UnsharpMask {
            amount: 1.25,
            radius_px: 2.0,
            threshold: 0.02,
        });

        let mask_w = 64u32;
        let mask_h = 64u32;
        let alpha_r8: Vec<u8> = (0..(mask_w * mask_h) as usize)
            .map(|i| if i % 64 < 32 { 255 } else { 0 })
            .collect();

        let pix_w = 32u32;
        let pix_h = 32u32;
        let mut rgba8 = Vec::with_capacity((pix_w * pix_h * 4) as usize);
        for y in 0..pix_h {
            for x in 0..pix_w {
                rgba8.extend_from_slice(&[(x * 8) as u8, (y * 8) as u8, 180, 255]);
            }
        }

        doc.layers.push(ComposeLayer {
            id: "layer_pixels".to_owned(),
            name: "Retouch Paint".to_owned(),
            visible: true,
            locked: false,
            blend_mode: BlendMode::SoftLight,
            opacity: 0.85,
            fill_opacity: 0.9,
            clip_to_below: true,
            transform: LayerTransform {
                offset_uv: [0.02, -0.01],
                scale: [1.05, 1.05],
                rotation_deg: 3.5,
                flip_h: false,
                flip_v: false,
                skew: [0.0, 0.0],
            },
            mask: Some(ComposeLayerMask {
                width: mask_w,
                height: mask_h,
                inverted: false,
                feather_px: 4.0,
                alpha_r8: Arc::new(alpha_r8),
            }),
            mask_linked: true,
            filters: vec![SmartFilter::GaussianBlur { radius_px: 3.0 }],
            effects: LayerEffects::default(),
            blend_if: BlendIfSettings::default(),
            parent_group_id: None,
            liquify: None,
            generative_fill: None,
            kind: ComposeLayerKind::PixelLayer {
                width: pix_w,
                height: pix_h,
                rgba8: Arc::new(rgba8),
            },
        });

        doc.layers.push(ComposeLayer {
            id: "layer_sky".to_owned(),
            name: "Golden Sky".to_owned(),
            kind: ComposeLayerKind::SkyReplacement(SkyReplacementSpec::default()),
            ..Default::default()
        });
        doc.layers.push(ComposeLayer {
            id: "layer_adj".to_owned(),
            name: "Levels".to_owned(),
            kind: ComposeLayerKind::Adjustment(ComposeAdjustment::Levels {
                black_in: 0.02,
                gamma: 1.05,
                white_in: 0.98,
                black_out: 0.0,
                white_out: 1.0,
            }),
            ..Default::default()
        });
        doc.layers.push(ComposeLayer {
            id: "layer_text".to_owned(),
            name: "Watermark".to_owned(),
            kind: ComposeLayerKind::Text(TextLayerSpec {
                text: "RAWr Studio".to_owned(),
                align: TextAlign::Center,
                ..Default::default()
            }),
            ..Default::default()
        });
        doc.layers.push(ComposeLayer {
            id: "layer_shape".to_owned(),
            name: "Frame".to_owned(),
            kind: ComposeLayerKind::Shape {
                kind: VectorShapeKind::Rectangle {
                    corner_radius_uv: 0.02,
                },
                fill_rgba: [0.0, 0.0, 0.0, 0.0],
                stroke_rgba: [1.0, 1.0, 1.0, 0.9],
                stroke_width_px: 3.0,
            },
            ..Default::default()
        });

        doc.liquify
            .apply_stroke(LiquifyTool::Push, [0.4, 0.4], [0.44, 0.41], 0.12, 0.6);
        doc.retouch_strokes.push(RetouchStroke {
            id: 1,
            kind: RetouchStrokeKind::Dodge {
                range: ToneRange::Midtones,
                exposure: 0.25,
            },
            points_uv: vec![[0.3, 0.3], [0.35, 0.32]],
            radius_uv: 0.04,
            hardness: 0.5,
            target_layer_id: None,
            sample_all_layers: false,
            selection_mask: None,
        });
        assert!(doc.has_non_default_edits());

        // Verify zlib+base64 compression prefix is emitted in serialized JSON.
        let json = doc.to_json_pretty().unwrap();
        assert!(json.contains("\"z8:"));

        // Atomic write & reload from a temporary path.
        let tmp_dir =
            std::env::temp_dir().join(format!("rawr_compose_test_{}", std::process::id()));
        let target_path = tmp_dir.join("sample.ARW.rawrcomp");
        doc.save_to_path(&target_path).unwrap();
        // Overwrite existing file atomically to verify replace semantics.
        doc.save_to_path(&target_path).unwrap();

        let reloaded = ComposeDocument::load_from_path(&target_path).unwrap();
        assert_eq!(doc, reloaded);

        // Cleanup test directory.
        let _ = fs::remove_file(&target_path);
        let _ = fs::remove_dir(&tmp_dir);
    }

    #[test]
    fn blend_if_split_sliders_evaluate_smooth_ramps() {
        let identity = BlendIfSettings::default();
        assert!(identity.is_identity());
        assert!((identity.evaluate([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!((identity.evaluate([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]) - 1.0).abs() < 1e-6);
        assert!((identity.evaluate([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]) - 1.0).abs() < 1e-6);

        // Split black and white ramps on this layer.
        let this_split = BlendIfSettings {
            channel: BlendIfChannel::Gray,
            this_black: [0.2, 0.4],
            this_white: [0.6, 0.8],
            underlying_black: [0.0, 0.0],
            underlying_white: [1.0, 1.0],
        };
        assert!(!this_split.is_identity());
        assert!((this_split.evaluate([0.1, 0.1, 0.1], [0.5, 0.5, 0.5]) - 0.0).abs() < 1e-6);
        assert!((this_split.evaluate([0.2, 0.2, 0.2], [0.5, 0.5, 0.5]) - 0.0).abs() < 1e-6);
        assert!((this_split.evaluate([0.3, 0.3, 0.3], [0.5, 0.5, 0.5]) - 0.5).abs() < 1e-5);
        assert!((this_split.evaluate([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]) - 1.0).abs() < 1e-6);
        assert!((this_split.evaluate([0.7, 0.7, 0.7], [0.5, 0.5, 0.5]) - 0.5).abs() < 1e-5);
        assert!((this_split.evaluate([0.8, 0.8, 0.8], [0.5, 0.5, 0.5]) - 0.0).abs() < 1e-6);
        assert!((this_split.evaluate([0.95, 0.95, 0.95], [0.5, 0.5, 0.5]) - 0.0).abs() < 1e-6);

        // Underlying ramp multiplies smoothly with this-layer ramp, using Blue channel.
        let combined = BlendIfSettings {
            channel: BlendIfChannel::Blue,
            this_black: [0.2, 0.4],
            this_white: [1.0, 1.0],
            underlying_black: [0.0, 0.0],
            underlying_white: [0.6, 0.8],
        };
        // src blue = 0.3 -> 0.5; dst blue = 0.7 -> 0.5; product = 0.25.
        let alpha = combined.evaluate([0.0, 0.0, 0.3], [1.0, 1.0, 0.7]);
        assert!((alpha - 0.25).abs() < 1e-5, "expected 0.25, got {alpha}");

        // Unsplit threshold produces a clean step.
        let hard = BlendIfSettings {
            channel: BlendIfChannel::Red,
            this_black: [0.3, 0.3],
            this_white: [1.0, 1.0],
            underlying_black: [0.0, 0.0],
            underlying_white: [1.0, 1.0],
        };
        assert!((hard.evaluate([0.29, 0.9, 0.9], [0.5, 0.5, 0.5]) - 0.0).abs() < 1e-6);
        assert!((hard.evaluate([0.30, 0.0, 0.0], [0.5, 0.5, 0.5]) - 1.0).abs() < 1e-6);

        assert_eq!(BlendIfChannel::ALL.len(), 4);
        assert_eq!(BlendIfChannel::Gray.label(), "Gray");
        assert_eq!(BlendIfChannel::Red.label(), "Red");
        assert_eq!(BlendIfChannel::Green.label(), "Green");
        assert_eq!(BlendIfChannel::Blue.label(), "Blue");
    }

    #[test]
    fn curves_monotone_cubic_evaluator_preserves_endpoints_and_s_curve() {
        // Empty curve acts as identity.
        for i in 0..=10 {
            let x = i as f32 / 10.0;
            assert!((evaluate_curve_points(&[], x) - x).abs() < 1e-6);
        }

        // Classic contrast S-curve.
        let s_curve = [
            [0.0, 0.0],
            [0.25, 0.15],
            [0.5, 0.5],
            [0.75, 0.85],
            [1.0, 1.0],
        ];
        for &[px, py] in &s_curve {
            let y = evaluate_curve_points(&s_curve, px);
            assert!(
                (y - py).abs() < 1e-5,
                "control point ({px}, {py}) evaluated to {y}"
            );
        }

        // Verify monotonicity and S-curve contrast shaping across 256 samples.
        let mut prev = -1.0f32;
        for i in 0..=255 {
            let x = i as f32 / 255.0;
            let y = evaluate_curve_points(&s_curve, x);
            assert!(
                (0.0..=1.0).contains(&y),
                "output out of [0,1] at x={x}: y={y}"
            );
            assert!(
                y >= prev - 1e-6,
                "monotonicity violated at x={x}: prev={prev}, y={y}"
            );
            prev = y;
        }
        assert!(evaluate_curve_points(&s_curve, 0.25) < 0.25);
        assert!(evaluate_curve_points(&s_curve, 0.75) > 0.75);

        // Lifted black / compressed white endpoints (passed unsorted).
        let matte = [[1.0, 0.92], [0.0, 0.08], [0.5, 0.52]];
        assert!((evaluate_curve_points(&matte, 0.0) - 0.08).abs() < 1e-5);
        assert!((evaluate_curve_points(&matte, 0.5) - 0.52).abs() < 1e-5);
        assert!((evaluate_curve_points(&matte, 1.0) - 0.92).abs() < 1e-5);
        assert!((ComposeAdjustment::evaluate_curve_points(&matte, 0.5) - 0.52).abs() < 1e-5);
    }

    #[test]
    fn vector_path_bezier_sampling_and_transform_forward_inverse_roundtrip() {
        // Open 1-segment cubic Bezier curve from (0.1, 0.5) to (0.9, 0.5) with arched handles.
        let open = VectorPath {
            anchors: vec![
                BezierAnchor {
                    pos_uv: [0.1, 0.5],
                    in_handle_uv: [0.1, 0.5],
                    out_handle_uv: [0.3, 0.1],
                },
                BezierAnchor {
                    pos_uv: [0.9, 0.5],
                    in_handle_uv: [0.7, 0.1],
                    out_handle_uv: [0.9, 0.5],
                },
            ],
            closed: false,
        };
        let poly = open.sample_polyline(16);
        assert_eq!(poly.len(), 17);
        assert_eq!(poly[0], [0.1, 0.5]);
        assert!((poly[16][0] - 0.9).abs() < 1e-5);
        assert!((poly[16][1] - 0.5).abs() < 1e-5);
        // At t = 0.5: B(0.5) = 0.125*p0 + 0.375*p1 + 0.375*p2 + 0.125*p3 = [0.5, 0.2].
        assert!((poly[8][0] - 0.5).abs() < 1e-5);
        assert!((poly[8][1] - 0.2).abs() < 1e-5);

        // Closed triangle path returns to its starting vertex.
        let closed = VectorPath {
            anchors: vec![
                BezierAnchor::corner([0.2, 0.2]),
                BezierAnchor::corner([0.8, 0.2]),
                BezierAnchor::corner([0.5, 0.8]),
            ],
            closed: true,
        };
        let closed_poly = closed.sample_polyline(8);
        assert_eq!(closed_poly.len(), 1 + 3 * 8);
        assert!((closed_poly[0][0] - closed_poly.last().unwrap()[0]).abs() < 1e-5);
        assert!((closed_poly[0][1] - closed_poly.last().unwrap()[1]).abs() < 1e-5);

        // LayerTransform forward_map_uv <-> inverse_map_uv exact roundtrip.
        let xform = LayerTransform {
            offset_uv: [0.11, -0.07],
            scale: [1.35, 0.72],
            rotation_deg: -41.5,
            flip_h: true,
            flip_v: true,
            skew: [0.18, -0.12],
        };
        for src in [[0.15, 0.25], [0.5, 0.5], [0.82, 0.71], [0.0, 1.0]] {
            let dst = xform.forward_map_uv(src);
            let recovered = xform.inverse_map_uv(dst);
            assert!(
                (recovered[0] - src[0]).abs() < 1e-5 && (recovered[1] - src[1]).abs() < 1e-5,
                "forward->inverse roundtrip failed for {src:?}: dst={dst:?}, recovered={recovered:?}"
            );
            let roundtrip_dst = xform.forward_map_uv(recovered);
            assert!(
                (roundtrip_dst[0] - dst[0]).abs() < 1e-5
                    && (roundtrip_dst[1] - dst[1]).abs() < 1e-5
            );
        }
    }

    #[test]
    fn compose_document_scaled_for_resolution_scales_all_pixel_units() {
        let mut doc = ComposeDocument::default();
        doc.layers[0].mask = Some(ComposeLayerMask {
            width: 16,
            height: 16,
            inverted: false,
            feather_px: 6.0,
            alpha_r8: Arc::new(vec![255; 256]),
        });
        doc.layers[0].filters = vec![
            SmartFilter::GaussianBlur { radius_px: 4.0 },
            SmartFilter::MotionBlur {
                radius_px: 10.0,
                angle_deg: 45.0,
            },
            SmartFilter::RadialBlur {
                strength: 0.3,
                center_uv: [0.5, 0.5],
            },
            SmartFilter::HighPass { radius_px: 2.0 },
            SmartFilter::UnsharpMask {
                amount: 1.5,
                radius_px: 3.0,
                threshold: 0.05,
            },
            SmartFilter::SurfaceBlur {
                radius_px: 5.0,
                threshold: 0.1,
            },
        ];
        doc.layers[0].effects = LayerEffects {
            drop_shadow: DropShadowEffect {
                enabled: true,
                color_rgba: [0.0, 0.0, 0.0, 1.0],
                offset_px: [4.0, -6.0],
                blur_px: 8.0,
                spread_px: 2.0,
                opacity: 0.75,
            },
            outer_glow: OuterGlowEffect {
                enabled: true,
                color_rgba: [1.0, 0.9, 0.5, 1.0],
                blur_px: 12.0,
                spread_px: 3.0,
                opacity: 0.6,
            },
            inner_glow: InnerGlowEffect {
                enabled: true,
                color_rgba: [1.0, 1.0, 1.0, 1.0],
                blur_px: 5.0,
                opacity: 0.4,
            },
            stroke: StrokeEffect {
                enabled: true,
                color_rgba: [1.0, 0.0, 0.0, 1.0],
                width_px: 3.0,
                opacity: 1.0,
            },
            color_overlay: ColorOverlayEffect {
                enabled: true,
                color_rgba: [0.0, 0.5, 1.0, 1.0],
                opacity: 0.3,
            },
        };
        assert!(!doc.layers[0].effects.is_empty());

        doc.layers.push(ComposeLayer {
            id: "text_1".to_owned(),
            name: "Title".to_owned(),
            kind: ComposeLayerKind::Text(TextLayerSpec {
                text: "Hello".to_owned(),
                font_size_px: 40.0,
                letter_spacing: 2.0,
                stroke_width_px: 2.5,
                shadow_offset_px: [3.0, 5.0],
                font_family: "Serif".to_owned(),
                bold: true,
                italic: true,
                ..Default::default()
            }),
            ..Default::default()
        });
        doc.layers.push(ComposeLayer {
            id: "line_1".to_owned(),
            name: "Diagonal".to_owned(),
            kind: ComposeLayerKind::Shape {
                kind: VectorShapeKind::Line {
                    thickness_px: 4.0,
                    start_uv: [0.1, 0.2],
                    end_uv: [0.9, 0.8],
                },
                fill_rgba: [0.0, 0.0, 0.0, 0.0],
                stroke_rgba: [1.0, 1.0, 1.0, 1.0],
                stroke_width_px: 2.0,
            },
            ..Default::default()
        });

        let scale = 2.5f32;
        let scaled = doc.scaled_for_resolution(scale);

        // Mask feather
        assert!((scaled.layers[0].mask.as_ref().unwrap().feather_px - 15.0).abs() < 1e-5);

        // SmartFilters
        assert_eq!(
            scaled.layers[0].filters[0],
            SmartFilter::GaussianBlur { radius_px: 10.0 }
        );
        assert_eq!(
            scaled.layers[0].filters[1],
            SmartFilter::MotionBlur {
                radius_px: 25.0,
                angle_deg: 45.0,
            }
        );
        assert_eq!(
            scaled.layers[0].filters[2],
            SmartFilter::RadialBlur {
                strength: 0.3,
                center_uv: [0.5, 0.5],
            }
        );
        assert_eq!(
            scaled.layers[0].filters[3],
            SmartFilter::HighPass { radius_px: 5.0 }
        );
        assert_eq!(
            scaled.layers[0].filters[4],
            SmartFilter::UnsharpMask {
                amount: 1.5,
                radius_px: 7.5,
                threshold: 0.05,
            }
        );
        assert_eq!(
            scaled.layers[0].filters[5],
            SmartFilter::SurfaceBlur {
                radius_px: 12.5,
                threshold: 0.1,
            }
        );

        // LayerEffects
        let fx = &scaled.layers[0].effects;
        assert!((fx.drop_shadow.offset_px[0] - 10.0).abs() < 1e-5);
        assert!((fx.drop_shadow.offset_px[1] + 15.0).abs() < 1e-5);
        assert!((fx.drop_shadow.blur_px - 20.0).abs() < 1e-5);
        assert!((fx.drop_shadow.spread_px - 5.0).abs() < 1e-5);
        assert!((fx.drop_shadow.opacity - 0.75).abs() < 1e-5);
        assert!((fx.outer_glow.blur_px - 30.0).abs() < 1e-5);
        assert!((fx.outer_glow.spread_px - 7.5).abs() < 1e-5);
        assert!((fx.inner_glow.blur_px - 12.5).abs() < 1e-5);
        assert!((fx.stroke.width_px - 7.5).abs() < 1e-5);

        // Text layer
        if let ComposeLayerKind::Text(spec) = &scaled.layers[1].kind {
            assert!((spec.font_size_px - 100.0).abs() < 1e-5);
            assert!((spec.letter_spacing - 5.0).abs() < 1e-5);
            assert!((spec.stroke_width_px - 6.25).abs() < 1e-5);
            assert!((spec.shadow_offset_px[0] - 7.5).abs() < 1e-5);
            assert!((spec.shadow_offset_px[1] - 12.5).abs() < 1e-5);
        } else {
            panic!("expected Text layer");
        }

        // Line shape
        if let ComposeLayerKind::Shape {
            kind:
                VectorShapeKind::Line {
                    thickness_px,
                    start_uv,
                    end_uv,
                },
            stroke_width_px,
            ..
        } = &scaled.layers[2].kind
        {
            assert!((*thickness_px - 10.0).abs() < 1e-5);
            assert!((*stroke_width_px - 5.0).abs() < 1e-5);
            assert_eq!(*start_uv, [0.1, 0.2]);
            assert_eq!(*end_uv, [0.9, 0.8]);
        } else {
            panic!("expected Line shape layer");
        }

        // Original document was not mutated.
        assert!((doc.layers[0].effects.drop_shadow.blur_px - 8.0).abs() < 1e-5);
    }

    #[test]
    fn legacy_rawrcomp_json_deserializes_cleanly_and_liquify_respects_selection() {
        // Minimal v1 JSON missing every newly added field (effects, blend_if, mask_linked,
        // parent_group_id, layer liquify, canvas, RetouchStroke target/sample fields,
        // Line start_uv/end_uv, TextLayerSpec font_family/bold/italic).
        let legacy_json = r#"{
            "schema_version": 1,
            "base_photo_path": null,
            "layers": [
                {
                    "id": "raw_base",
                    "name": "RAW Base",
                    "visible": true,
                    "locked": false,
                    "blend_mode": "normal",
                    "opacity": 1.0,
                    "fill_opacity": 1.0,
                    "clip_to_below": false,
                    "transform": {},
                    "mask": null,
                    "filters": [],
                    "kind": "smart_raw_base"
                },
                {
                    "id": "old_line",
                    "name": "Line",
                    "kind": {
                        "shape": {
                            "kind": { "line": { "thickness_px": 5.0 } },
                            "fill_rgba": [0.0, 0.0, 0.0, 0.0],
                            "stroke_rgba": [1.0, 1.0, 1.0, 1.0],
                            "stroke_width_px": 2.0
                        }
                    }
                },
                {
                    "id": "old_text",
                    "name": "Label",
                    "kind": {
                        "text": {
                            "text": "Legacy",
                            "font_size_px": 32.0
                        }
                    }
                }
            ],
            "retouch_strokes": [
                {
                    "id": 7,
                    "kind": { "erase": { "opacity": 0.8 } },
                    "points_uv": [[0.5, 0.5]],
                    "radius_uv": 0.05,
                    "hardness": 0.5
                }
            ]
        }"#;

        let parsed = ComposeDocument::from_json(legacy_json).expect("legacy json should parse");
        assert_eq!(parsed.layers.len(), 3);
        assert!(parsed.layers[0].mask_linked);
        assert!(parsed.layers[0].effects.is_empty());
        assert!(parsed.layers[0].blend_if.is_identity());
        assert!(parsed.layers[0].parent_group_id.is_none());
        assert!(parsed.layers[0].liquify.is_none());
        assert!(parsed.canvas.is_identity());
        assert_eq!(parsed.retouch_strokes[0].target_layer_id, None);
        assert!(!parsed.retouch_strokes[0].sample_all_layers);

        if let ComposeLayerKind::Shape {
            kind:
                VectorShapeKind::Line {
                    thickness_px,
                    start_uv,
                    end_uv,
                },
            ..
        } = &parsed.layers[1].kind
        {
            assert!((*thickness_px - 5.0).abs() < 1e-5);
            assert_eq!(*start_uv, [0.15, 0.5]);
            assert_eq!(*end_uv, [0.85, 0.5]);
        } else {
            panic!("expected legacy Line shape");
        }

        if let ComposeLayerKind::Text(spec) = &parsed.layers[2].kind {
            assert_eq!(spec.font_family, "Sans");
            assert!(!spec.bold);
            assert!(!spec.italic);
        } else {
            panic!("expected legacy Text layer");
        }

        // Liquify selection mask: only right half (u >= 0.5) is selected.
        let sel_w = 32u32;
        let sel_h = 32u32;
        let mut sel = vec![0u8; (sel_w * sel_h) as usize];
        for y in 0..sel_h {
            for x in (sel_w / 2)..sel_w {
                sel[(y * sel_w + x) as usize] = 255;
            }
        }
        let mut mesh = LiquifyMesh::default();
        mesh.apply_stroke_with_selection(
            LiquifyTool::Push,
            [0.45, 0.5],
            [0.55, 0.5],
            0.25,
            1.0,
            Some((&sel, sel_w, sel_h)),
        );
        let inside = mesh.sample_displacement(0.6, 0.5);
        let outside = mesh.sample_displacement(0.35, 0.5);
        assert!(
            inside[0] > 0.02,
            "expected warp inside selection, got {inside:?}"
        );
        assert!(
            outside[0].abs() < 1e-5,
            "expected zero warp outside selection, got {outside:?}"
        );
    }

    #[test]
    fn compose_document_clone_shares_pixel_and_mask_arc_buffers() {
        let mut doc = ComposeDocument::default();
        doc.layers[0].mask = Some(ComposeLayerMask::new(8, 8, vec![200u8; 64]));
        doc.layers.push(ComposeLayer {
            id: "pixel_cow".to_owned(),
            name: "Pixel CoW".to_owned(),
            mask: Some(ComposeLayerMask::solid(4, 4, 128)),
            kind: ComposeLayerKind::PixelLayer {
                width: 4,
                height: 4,
                rgba8: Arc::new(vec![42u8; 4 * 4 * 4]),
            },
            ..Default::default()
        });

        let mut cloned = doc.clone();

        // Cloned document shares the exact underlying Arc allocations for masks and pixel layers.
        let orig_base_mask = doc.layers[0].mask.as_ref().unwrap();
        let clone_base_mask = cloned.layers[0].mask.as_ref().unwrap();
        assert!(Arc::ptr_eq(
            &orig_base_mask.alpha_r8,
            &clone_base_mask.alpha_r8
        ));

        let orig_pix_mask = doc.layers[1].mask.as_ref().unwrap();
        let clone_pix_mask = cloned.layers[1].mask.as_ref().unwrap();
        assert!(Arc::ptr_eq(
            &orig_pix_mask.alpha_r8,
            &clone_pix_mask.alpha_r8
        ));

        let orig_rgba = match &doc.layers[1].kind {
            ComposeLayerKind::PixelLayer { rgba8, .. } => rgba8,
            _ => panic!("expected PixelLayer"),
        };
        let clone_rgba = match &cloned.layers[1].kind {
            ComposeLayerKind::PixelLayer { rgba8, .. } => rgba8,
            _ => panic!("expected PixelLayer"),
        };
        assert!(Arc::ptr_eq(orig_rgba, clone_rgba));

        // Copy-on-write on mask via alpha_mut() detaches only the mutated mask buffer.
        cloned.layers[0].mask.as_mut().unwrap().alpha_mut()[0] = 17;
        assert!(!Arc::ptr_eq(
            &doc.layers[0].mask.as_ref().unwrap().alpha_r8,
            &cloned.layers[0].mask.as_ref().unwrap().alpha_r8
        ));
        assert_eq!(doc.layers[0].mask.as_ref().unwrap().alpha_r8[0], 200);
        assert_eq!(cloned.layers[0].mask.as_ref().unwrap().alpha_r8[0], 17);
        // Unmutated layer mask and pixel buffer remain shared.
        assert!(Arc::ptr_eq(
            &doc.layers[1].mask.as_ref().unwrap().alpha_r8,
            &cloned.layers[1].mask.as_ref().unwrap().alpha_r8
        ));

        // Copy-on-write on pixel layer via Arc::make_mut detaches cleanly without affecting doc.
        if let ComposeLayerKind::PixelLayer { rgba8, .. } = &mut cloned.layers[1].kind {
            Arc::make_mut(rgba8)[0] = 255;
        }
        let (orig_rgba, clone_rgba) = match (&doc.layers[1].kind, &cloned.layers[1].kind) {
            (
                ComposeLayerKind::PixelLayer { rgba8: a, .. },
                ComposeLayerKind::PixelLayer { rgba8: b, .. },
            ) => (a, b),
            _ => panic!("expected PixelLayer"),
        };
        assert!(!Arc::ptr_eq(orig_rgba, clone_rgba));
        assert_eq!(orig_rgba[0], 42);
        assert_eq!(clone_rgba[0], 255);

        // Wire format stays 100% backwards-compatible with both "z8:..." and legacy u8 arrays.
        let json = doc.to_json_pretty().unwrap();
        assert!(json.contains("\"z8:"));
        let reloaded = ComposeDocument::from_json(&json).unwrap();
        assert_eq!(reloaded, doc);

        let legacy_mask_json = r#"{
            "width": 2,
            "height": 2,
            "inverted": false,
            "feather_px": 0.0,
            "alpha_r8": [0, 64, 192, 255]
        }"#;
        let legacy_mask: ComposeLayerMask = serde_json::from_str(legacy_mask_json).unwrap();
        assert_eq!(legacy_mask.alpha_r8.as_slice(), &[0, 64, 192, 255]);
    }

    #[test]
    fn canvas_crop_spec_has_geometry_transform_ignores_guides() {
        let mut canvas = CanvasCropSpec::default();
        assert!(canvas.is_identity());
        assert!(!canvas.has_geometry_transform());

        // Ruler guides and snapping do not constitute a geometric pixel transform.
        canvas.guides_h.push(0.333);
        canvas.guides_v.push(0.666);
        canvas.snap_to_guides = false;
        assert!(!canvas.is_identity());
        assert!(!canvas.has_geometry_transform());

        // Sub-epsilon straighten angle is ignored.
        canvas.straighten_deg = 5e-5;
        assert!(!canvas.has_geometry_transform());

        // Non-zero straighten angle triggers geometry transform.
        canvas.straighten_deg = -1.25;
        assert!(canvas.has_geometry_transform());

        // Crop rectangle triggers geometry transform.
        let crop_only = CanvasCropSpec {
            crop_uv: Some([0.1, 0.1, 0.9, 0.9]),
            ..Default::default()
        };
        assert!(crop_only.has_geometry_transform());

        // Canvas size override triggers geometry transform.
        let size_only = CanvasCropSpec {
            canvas_size_override: Some([1920, 1080]),
            ..Default::default()
        };
        assert!(size_only.has_geometry_transform());
    }

    #[test]
    fn compose_zlib_bomb_exceeding_limit_is_rejected() {
        use flate2::Compression;
        use flate2::write::ZlibEncoder;
        use std::io::Write;

        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
        let chunk = vec![0u8; 1024 * 1024];
        for _ in 0..256 {
            encoder.write_all(&chunk).unwrap();
        }
        encoder.write_all(&[0u8; 64]).unwrap();
        let compressed = encoder.finish().unwrap();

        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut b64 = String::with_capacity(compressed.len().div_ceil(3) * 4);
        let (chunks, rem) = compressed.as_chunks::<3>();
        for c in chunks {
            let n = (u32::from(c[0]) << 16) | (u32::from(c[1]) << 8) | u32::from(c[2]);
            b64.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
            b64.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
            b64.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
            b64.push(TABLE[(n & 0x3F) as usize] as char);
        }
        if rem.len() == 1 {
            let n = u32::from(rem[0]) << 16;
            b64.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
            b64.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
            b64.push_str("==");
        } else if rem.len() == 2 {
            let n = (u32::from(rem[0]) << 16) | (u32::from(rem[1]) << 8);
            b64.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
            b64.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
            b64.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
            b64.push('=');
        }

        let json = format!(
            r#"{{"width":1,"height":1,"inverted":false,"feather_px":0.0,"alpha_r8":"z8:{b64}"}}"#
        );
        let err = serde_json::from_str::<ComposeLayerMask>(&json)
            .expect_err("compose zlib bomb must be rejected");
        assert!(
            err.to_string().contains("exceeds limit"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn generative_fill_layer_variants_switch_and_roundtrip_rawrcomp() {
        let v0 = Arc::new(vec![10u8; 4 * 4 * 4]);
        let v1 = Arc::new(vec![200u8; 4 * 4 * 4]);
        let mut layer = ComposeLayer {
            id: "gen_fill_1".to_owned(),
            name: "Gen Fill: red cabin".to_owned(),
            generative_fill: Some(GenerativeFillLayerData {
                prompt: "red cabin in snow".to_owned(),
                negative_prompt: "blurry".to_owned(),
                engine_label: "ONNX Realistic Vision V5.1".to_owned(),
                steps: 20,
                guidance_scale: 7.5,
                active_variant: 0,
                variants: vec![
                    GenerativeFillVariant {
                        seed: 42,
                        rgba8: Arc::clone(&v0),
                    },
                    GenerativeFillVariant {
                        seed: 43,
                        rgba8: Arc::clone(&v1),
                    },
                ],
            }),
            kind: ComposeLayerKind::PixelLayer {
                width: 4,
                height: 4,
                rgba8: Arc::clone(&v0),
            },
            ..Default::default()
        };

        assert!(layer.select_generative_fill_variant(1));
        assert!(!layer.select_generative_fill_variant(1));
        assert!(!layer.select_generative_fill_variant(99));
        if let ComposeLayerKind::PixelLayer { rgba8, .. } = &layer.kind {
            assert!(Arc::ptr_eq(rgba8, &v1));
        } else {
            panic!("expected PixelLayer");
        }

        let mut doc = ComposeDocument::default();
        doc.layers.push(layer);
        let json = serde_json::to_string(&doc).unwrap();
        let parsed: ComposeDocument = serde_json::from_str(&json).unwrap();
        assert_eq!(doc, parsed);
        let gf = parsed.layers[1].generative_fill.as_ref().unwrap();
        assert_eq!(gf.prompt, "red cabin in snow");
        assert_eq!(gf.active_variant, 1);
        assert_eq!(gf.variants.len(), 2);
    }
}
