//! Unified studio local adjustment masks and non-destructive spot healing.

use crate::retouch::PeopleMaskPart;
use serde::{Deserialize, Serialize};

/// Maximum decompressed byte length allowed for a single zlib-compressed raster mask (64 MiB).
pub const MAX_MASK_DECOMPRESSED_BYTES: usize = 64 * 1024 * 1024;

/// Interactive click prompt point in normalized image UV coordinates `[0, 1]`
/// for promptable SAM object selection (`positive: true` = include foreground `+`,
/// `positive: false` = exclude background `-`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ObjectPromptPoint {
    /// Normalized image UV coordinate `[u, v]` in `[0.0, 1.0]`.
    pub uv: [f32; 2],
    /// `true` for foreground inclusion (`+`), `false` for background exclusion (`-`).
    pub positive: bool,
}

/// Semantic origin of an AI-generated [`SubMask::Raster`] layer so it can be automatically
/// recomputed on Copy/Paste, Batch Sync, Crop/Straighten/Upright changes, or `.xmp` import.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "source_kind", rename_all = "snake_case")]
pub enum AiMaskSource {
    /// Standard primary or landscape AI target identifier (e.g. `"subject"`, `"sky"`,
    /// `"background"`, `"depth"`, `"landscape_mountains"`, `"landscape_water"`,
    /// `"landscape_vegetation"`, `"landscape_architecture"`).
    Target { target_id: String },
    /// Promptable bounding-box object selection in normalized image UV coordinates `[u0, v0, u1, v1]`.
    ObjectBox { box_uv: [f32; 4] },
    /// Interactive promptable object selection combining an optional UV bounding box,
    /// positive (`+`) / negative (`-`) click points, and/or freehand brush strokes.
    ObjectPrompt {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        box_uv: Option<[f32; 4]>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        points: Vec<ObjectPromptPoint>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        brush_strokes: Vec<Vec<[f32; 2]>>,
    },
    /// One or more anatomical portrait/people parts unioned into this raster mask,
    /// optionally scoped to a specific detected person index (`None` = All People).
    People {
        parts: Vec<PeopleMaskPart>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        person_index: Option<usize>,
    },
    /// Automatic under-eye dark-circle / tear-trough region derived from `Eyes` + `FaceSkin`,
    /// optionally scoped to a specific detected person index (`None` = All People).
    UnderEyes {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        person_index: Option<usize>,
    },
}

/// Compact lossless zlib + base64 serde codec for [`SubMask::Raster::alpha_r8`].
///
/// Serializes as `"z8:<base64(zlib(bytes))>"` (~50–100× smaller than a JSON integer array)
/// while transparently deserializing both `"z8:..."` strings and legacy JSON integer arrays.
mod compressed_r8 {
    use flate2::Compression;
    use flate2::read::ZlibDecoder;
    use flate2::write::ZlibEncoder;
    use serde::de::{self, SeqAccess, Visitor};
    use serde::{Deserializer, Serializer};
    use std::fmt;
    use std::io::{Read, Write};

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

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Vec<u8>, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct AlphaVisitor;

        impl<'de> Visitor<'de> for AlphaVisitor {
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
                    .ok_or_else(|| E::custom("expected z8: prefix for compressed raster mask"))?;
                let compressed = decode_b64(payload).map_err(E::custom)?;
                let limit = super::MAX_MASK_DECOMPRESSED_BYTES as u64;
                let mut decoder = ZlibDecoder::new(compressed.as_slice()).take(limit + 1);
                let mut out = Vec::new();
                decoder.read_to_end(&mut out).map_err(E::custom)?;
                if out.len() > super::MAX_MASK_DECOMPRESSED_BYTES {
                    return Err(E::custom(format!(
                        "decompressed raster mask exceeds limit of {} bytes",
                        super::MAX_MASK_DECOMPRESSED_BYTES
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
                    if out.len() >= super::MAX_MASK_DECOMPRESSED_BYTES {
                        return Err(de::Error::custom(format!(
                            "raster mask exceeds limit of {} bytes",
                            super::MAX_MASK_DECOMPRESSED_BYTES
                        )));
                    }
                    out.push(b);
                }
                Ok(out)
            }
        }

        deserializer.deserialize_any(AlphaVisitor)
    }
}

/// Boolean composition operator inside a named [`LocalMask`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MaskCombineOp {
    #[default]
    Add,
    Subtract,
    Intersect,
}

impl MaskCombineOp {
    pub fn as_u32(self) -> u32 {
        match self {
            Self::Add => 0,
            Self::Subtract => 1,
            Self::Intersect => 2,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Add => "Add",
            Self::Subtract => "Subtract",
            Self::Intersect => "Intersect",
        }
    }
}

/// Single brush stamp dab stored in normalized image UV coordinates `[0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BrushDab {
    pub pos: [f32; 2],
    /// Radius relative to image height.
    pub radius: f32,
    /// Soft edge feather `[0.0, 1.0]`.
    pub feather: f32,
    /// Stroke flow `[0.0, 1.0]`.
    pub flow: f32,
}

/// Individual geometric or parametric sub-mask inside a [`LocalMask`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SubMask {
    LinearGradient {
        /// Full-effect start point (normalized image UV `[0, 1]`).
        start: [f32; 2],
        /// Zero-effect end point (normalized image UV `[0, 1]`).
        end: [f32; 2],
        op: MaskCombineOp,
    },
    RadialGradient {
        center: [f32; 2],
        /// Horizontal and vertical radii in normalized image coordinates.
        radius: [f32; 2],
        angle_rad: f32,
        feather: f32,
        invert_inner: bool,
        op: MaskCombineOp,
    },
    Brush {
        dabs: Vec<BrushDab>,
        auto_mask: bool,
        op: MaskCombineOp,
    },
    LuminanceRange {
        /// Target luminance range in perceptual `[0.0, 1.0]`.
        min_luma: f32,
        max_luma: f32,
        feather: f32,
        op: MaskCombineOp,
    },
    ColorRange {
        /// Target OKLab `[L, a, b]` center color.
        target_lab: [f32; 3],
        tolerance: f32,
        feather: f32,
        op: MaskCombineOp,
    },
    /// Semantic / AI raster alpha mask (Subject, Sky, Background, Depth Map, People parts).
    /// Compressed with zlib+base64 in `.rawr.json` sidecars and bilinearly sampled on GPU.
    Raster {
        label: String,
        width: u32,
        height: u32,
        /// Row-major `width * height` coverage bytes (`0` = transparent, `255` = full effect).
        #[serde(with = "compressed_r8")]
        alpha_r8: Vec<u8>,
        op: MaskCombineOp,
        /// Optional semantic AI origin allowing automatic recomputation on Paste/Sync/Crop.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source: Option<AiMaskSource>,
    },
}

impl SubMask {
    pub fn op(&self) -> MaskCombineOp {
        match self {
            Self::LinearGradient { op, .. }
            | Self::RadialGradient { op, .. }
            | Self::Brush { op, .. }
            | Self::LuminanceRange { op, .. }
            | Self::ColorRange { op, .. }
            | Self::Raster { op, .. } => *op,
        }
    }

    pub fn label(&self) -> &str {
        match self {
            Self::LinearGradient { .. } => "Linear Gradient",
            Self::RadialGradient { .. } => "Radial Gradient",
            Self::Brush { .. } => "Brush",
            Self::LuminanceRange { .. } => "Luminance Range",
            Self::ColorRange { .. } => "Color Range",
            Self::Raster { label, .. } => label.as_str(),
        }
    }

    pub fn ai_source(&self) -> Option<&AiMaskSource> {
        match self {
            Self::Raster { source, .. } => source.as_ref(),
            _ => None,
        }
    }
}

/// Local parametric develop controls applied inside a mask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct LocalAdjustments {
    pub exposure: f32,
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    #[serde(default)]
    pub whites: f32,
    #[serde(default)]
    pub blacks: f32,
    pub temperature: f32,
    pub tint: f32,
    pub saturation: f32,
    #[serde(default)]
    pub texture: f32,
    pub clarity: f32,
    #[serde(default)]
    pub dehaze: f32,
    pub sharpness: f32,
    #[serde(default)]
    pub sharpen: f32,
    #[serde(default)]
    pub denoise: f32,
    #[serde(default)]
    pub skin_smooth: f32,
    #[serde(default)]
    pub curve_midtone: f32,
    #[serde(default)]
    pub hue_shift: f32,
}

impl LocalAdjustments {
    /// Scales all continuous local develop sliders by `amount` (`0.0..=2.0`),
    /// clamped to each slider's valid studio range.
    pub fn scaled(&self, amount: f32) -> Self {
        let a = if amount.is_finite() {
            amount.clamp(0.0, 2.0)
        } else {
            1.0
        };
        Self {
            exposure: (self.exposure * a).clamp(-4.0, 4.0),
            contrast: (self.contrast * a).clamp(-100.0, 100.0),
            highlights: (self.highlights * a).clamp(-100.0, 100.0),
            shadows: (self.shadows * a).clamp(-100.0, 100.0),
            whites: (self.whites * a).clamp(-100.0, 100.0),
            blacks: (self.blacks * a).clamp(-100.0, 100.0),
            temperature: (self.temperature * a).clamp(-100.0, 100.0),
            tint: (self.tint * a).clamp(-100.0, 100.0),
            saturation: (self.saturation * a).clamp(-100.0, 100.0),
            texture: (self.texture * a).clamp(-100.0, 100.0),
            clarity: (self.clarity * a).clamp(-100.0, 100.0),
            dehaze: (self.dehaze * a).clamp(-100.0, 100.0),
            sharpness: (self.sharpness * a).clamp(-100.0, 100.0),
            sharpen: (self.sharpen * a).clamp(-100.0, 100.0),
            denoise: (self.denoise * a).clamp(0.0, 100.0),
            skin_smooth: (self.skin_smooth * a).clamp(0.0, 100.0),
            curve_midtone: (self.curve_midtone * a).clamp(-100.0, 100.0),
            hue_shift: (self.hue_shift * a).clamp(-100.0, 100.0),
        }
    }
}

/// Named local mask layer combining one or more [`SubMask`] components.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LocalMask {
    pub id: String,
    pub name: String,
    pub enabled: bool,
    pub inverted: bool,
    pub opacity: f32,
    pub sub_masks: Vec<SubMask>,
    /// Per-submask invert flags indexed parallel to `sub_masks`.
    #[serde(default)]
    pub sub_mask_inverted: Vec<bool>,
    /// Real-time GPU feathering (`0.0..=1.0`) for AI / semantic `SubMask::Raster` components.
    #[serde(default)]
    pub raster_feather: f32,
    /// Real-time GPU edge expansion/contraction (`-1.0..=1.0`) for `SubMask::Raster` components.
    #[serde(default)]
    pub raster_expand: f32,
    /// Optional automatic retouch suite group identifier (e.g. `"adaptive_portrait"`).
    /// Allows switching between Adaptive Portrait suites without duplicating old suite masks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_group: Option<String>,
    /// True when semantic AI raster sub-masks need recomputation (e.g. after Copy/Paste,
    /// Batch Sync, Crop/Straighten/Upright changes, or `.xmp` semantic import).
    #[serde(default)]
    pub ai_stale: bool,
    /// Baseline 100% local adjustments for live post-apply Adaptive Portrait Suite Amount scaling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_adjustments: Option<LocalAdjustments>,
    pub adjustments: LocalAdjustments,
}

impl Default for LocalMask {
    fn default() -> Self {
        Self {
            id: "mask_1".to_owned(),
            name: "Mask 1".to_owned(),
            enabled: true,
            inverted: false,
            opacity: 1.0,
            sub_masks: Vec::new(),
            sub_mask_inverted: Vec::new(),
            raster_feather: 0.0,
            raster_expand: 0.0,
            auto_group: None,
            ai_stale: false,
            base_adjustments: None,
            adjustments: LocalAdjustments::default(),
        }
    }
}

impl LocalMask {
    /// Returns whether this mask contains at least one semantic AI [`SubMask::Raster`].
    pub fn has_ai_source(&self) -> bool {
        self.sub_masks.iter().any(|s| s.ai_source().is_some())
    }

    /// Returns the first semantic [`AiMaskSource`] attached to any sub-mask in this layer.
    pub fn primary_ai_source(&self) -> Option<&AiMaskSource> {
        self.sub_masks.iter().find_map(|s| s.ai_source())
    }

    /// Rescales `self.adjustments` from `self.base_adjustments` (initializing it if absent).
    pub fn rescale_from_base(&mut self, amount: f32) {
        let base = self
            .base_adjustments
            .get_or_insert_with(|| self.adjustments.clone())
            .clone();
        self.adjustments = base.scaled(amount);
    }

    /// Returns whether the sub-mask at `idx` is individually inverted.
    pub fn is_submask_inverted(&self, idx: usize) -> bool {
        self.sub_mask_inverted.get(idx).copied().unwrap_or(false)
    }

    /// Sets the individual invert state for the sub-mask at `idx`.
    pub fn set_submask_inverted(&mut self, idx: usize, inv: bool) {
        if self.sub_mask_inverted.len() <= idx {
            self.sub_mask_inverted.resize(idx + 1, false);
        }
        self.sub_mask_inverted[idx] = inv;
    }

    /// Toggles the individual invert state for the sub-mask at `idx`, returning the new state.
    pub fn toggle_submask_inverted(&mut self, idx: usize) -> bool {
        let next = !self.is_submask_inverted(idx);
        self.set_submask_inverted(idx, next);
        next
    }

    /// Removes the sub-mask at `idx` while keeping `sub_mask_inverted` aligned.
    pub fn remove_submask(&mut self, idx: usize) -> Option<SubMask> {
        if idx >= self.sub_masks.len() {
            return None;
        }
        let removed = self.sub_masks.remove(idx);
        if idx < self.sub_mask_inverted.len() {
            self.sub_mask_inverted.remove(idx);
        }
        Some(removed)
    }
}

/// Non-destructive circular dust-spot healing / cloning patch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpotPatch {
    pub id: String,
    /// Destination center in normalized image UV `[0, 1]`.
    pub target: [f32; 2],
    /// Source patch center in normalized image UV `[0, 1]`.
    pub source: [f32; 2],
    /// Patch radius relative to image height.
    pub radius: f32,
    /// Feather softness `[0.0, 1.0]`.
    pub feather: f32,
    /// Opacity `[0.0, 1.0]`.
    pub opacity: f32,
    /// `true` = luminosity/color-matched seamless Heal; `false` = verbatim Clone.
    pub is_heal: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raster_mask_zlib_bomb_exceeding_limit_is_rejected() {
        use flate2::Compression;
        use flate2::write::ZlibEncoder;
        use std::io::Write;

        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
        let chunk = vec![0u8; 1024 * 1024];
        for _ in 0..64 {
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
            r#"{{"kind":"raster","label":"Bomb","width":1,"height":1,"alpha_r8":"z8:{b64}","op":"add"}}"#
        );
        let err = serde_json::from_str::<SubMask>(&json)
            .expect_err("raster mask zlib bomb must be rejected");
        assert!(
            err.to_string().contains("exceeds limit"),
            "unexpected error: {err}"
        );
    }
}
