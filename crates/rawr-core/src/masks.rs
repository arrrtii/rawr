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
pub(crate) mod compressed_r8 {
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

/// A selection within an AI depth map. The point is stored in image space
/// so rebuilding the map or syncing to a new photo samples its own depth.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DepthSelection {
    pub point: [f32; 2],
    /// Fully selected distance on either side of the sampled depth.
    pub range: f32,
    /// Additional depth distance over which coverage fades to zero.
    pub falloff: f32,
}

impl Default for DepthSelection {
    fn default() -> Self {
        Self {
            point: [0.5, 0.5],
            range: 0.10,
            falloff: 0.06,
        }
    }
}

impl DepthSelection {
    pub fn bounded(self) -> Self {
        let defaults = Self::default();
        let unit = |v: f32, fallback| {
            if v.is_finite() {
                v.clamp(0., 1.)
            } else {
                fallback
            }
        };
        Self {
            point: [unit(self.point[0], 0.5), unit(self.point[1], 0.5)],
            range: unit(self.range, defaults.range),
            falloff: unit(self.falloff, defaults.falloff),
        }
    }
}

/// A local background hint for the next matting pass. Only the location is
/// stored so a recomputed mask always samples the current photograph.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MatteBackgroundSample {
    pub point: [f32; 2],
    /// Radius as a fraction of image height.
    pub radius: f32,
}

pub const MAX_MATTE_SAMPLES: usize = 32;

impl MatteBackgroundSample {
    pub fn valid(&self) -> bool {
        self.point.iter().all(|v| (0.0..=1.0).contains(v)) && (0.005..=0.2).contains(&self.radius)
    }
}

/// Edit parameters are independent of the model prediction and stored in image space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SubjectSettings {
    pub recovery: f32,
    /// Fraction of image height, identical to the brush's coordinate system.
    pub radius: f32,
    pub contrast: f32,
    pub shift: f32,
    pub decontaminate: f32,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub strokes: Vec<BrushDab>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub background_samples: Vec<MatteBackgroundSample>,
}

impl Default for SubjectSettings {
    fn default() -> Self {
        Self {
            recovery: 0.65,
            radius: 0.012,
            contrast: 0.,
            shift: 0.,
            decontaminate: 0.,
            strokes: Vec::new(),
            background_samples: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SubjectEdges {
    #[serde(flatten)]
    pub settings: SubjectSettings,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matte: Option<SubjectMatte>,
}

pub const MAX_MATTE_DIM: u32 = 4096;

/// Immutable alpha is shared between the renderer, undo snapshots and async saves.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "MatteData")]
pub struct SubjectMatte {
    width: u32,
    height: u32,
    #[serde(serialize_with = "compressed_r8::serialize")]
    alpha: std::sync::Arc<[u8]>,
    /// Previous sample locations also need refreshing if a point is removed.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    applied_samples: Vec<MatteBackgroundSample>,
}

#[derive(Deserialize)]
struct MatteData {
    width: u32,
    height: u32,
    #[serde(with = "compressed_r8")]
    alpha: Vec<u8>,
    #[serde(default)]
    applied_samples: Vec<MatteBackgroundSample>,
}

impl TryFrom<MatteData> for SubjectMatte {
    type Error = &'static str;
    fn try_from(data: MatteData) -> Result<Self, Self::Error> {
        let matte = Self::new(data.width, data.height, data.alpha)
            .ok_or("invalid subject matte dimensions")?;
        if data.applied_samples.len() > MAX_MATTE_SAMPLES
            || !data
                .applied_samples
                .iter()
                .all(MatteBackgroundSample::valid)
        {
            return Err("invalid subject matte background samples");
        }
        Ok(matte.with_samples(&data.applied_samples))
    }
}

impl SubjectMatte {
    pub fn new(width: u32, height: u32, alpha: Vec<u8>) -> Option<Self> {
        if width == 0
            || height == 0
            || width.max(height) > MAX_MATTE_DIM
            || width.checked_mul(height)? as usize != alpha.len()
        {
            return None;
        }
        Some(Self {
            width,
            height,
            alpha: alpha.into(),
            applied_samples: Vec::new(),
        })
    }

    pub fn with_samples(mut self, samples: &[MatteBackgroundSample]) -> Self {
        self.applied_samples = samples
            .iter()
            .take(MAX_MATTE_SAMPLES)
            .copied()
            .filter(MatteBackgroundSample::valid)
            .collect();
        self
    }

    pub fn applied_samples(&self) -> &[MatteBackgroundSample] {
        &self.applied_samples
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn pixels(&self) -> &std::sync::Arc<[u8]> {
        &self.alpha
    }
}

/// Individual geometric or parametric sub-mask inside a [`LocalMask`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SubMask {
    /// Reuse a preceding mask's final coverage, including inversion and opacity.
    /// The reference is by stable ID, never by position or editable display name.
    Linked { mask_id: String, op: MaskCombineOp },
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
        /// Absent for the original continuous depth gradient and other masks.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        depth_selection: Option<DepthSelection>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        subject_edges: Option<Box<SubjectEdges>>,
    },
}

impl SubMask {
    pub fn supports_subject_edges(&self) -> bool {
        matches!(self.ai_source(), Some(AiMaskSource::Target { target_id })
            if matches!(target_id.as_str(), "subject" | "background"))
    }

    pub fn subject_edges(&self) -> Option<&SubjectEdges> {
        match self {
            Self::Raster { subject_edges, .. } if self.supports_subject_edges() => {
                subject_edges.as_deref()
            }
            _ => None,
        }
    }

    pub fn is_depth_map(&self) -> bool {
        matches!(self.ai_source(), Some(AiMaskSource::Target { target_id }) if target_id == "depth")
    }

    pub fn depth_selection(&self) -> Option<DepthSelection> {
        match self {
            Self::Raster {
                depth_selection: Some(selection),
                ..
            } if self.is_depth_map() => Some(selection.bounded()),
            _ => None,
        }
    }

    pub fn op(&self) -> MaskCombineOp {
        match self {
            Self::Linked { op, .. }
            | Self::LinearGradient { op, .. }
            | Self::RadialGradient { op, .. }
            | Self::Brush { op, .. }
            | Self::LuminanceRange { op, .. }
            | Self::ColorRange { op, .. }
            | Self::Raster { op, .. } => *op,
        }
    }

    pub fn label(&self) -> &str {
        match self {
            Self::Linked { .. } => "Live mask",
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

/// Display-referred sRGB swatches. Range and amount are percentages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColorReplacement {
    pub source: [u8; 3],
    pub target: [u8; 3],
    pub amount: u8,
    pub range: u8,
}

/// Local parametric develop controls applied inside a mask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct LocalAdjustments {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replacement: Option<ColorReplacement>,
    /// Attenuate the global three-way color grade using this mask's coverage.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub protect_grading: bool,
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
            replacement: self.replacement.map(|mut color| {
                color.amount = (f32::from(color.amount) * a).round().min(100.0) as u8;
                color
            }),
            protect_grading: self.protect_grading,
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
    /// Fresh IDs for new layers must survive delete + recreate without silently
    /// redirecting a stored Compose link to an unrelated mask.
    pub fn fresh_id() -> String {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let epoch = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        format!("mask_{epoch:x}_{:x}", NEXT.fetch_add(1, Ordering::Relaxed))
    }

    pub fn references(&self, id: &str) -> bool {
        self.sub_masks
            .iter()
            .any(|sub| matches!(sub, SubMask::Linked { mask_id, .. } if mask_id == id))
    }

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

/// A link resolves only if its ID is unambiguous in the recipe.
pub fn mask_index(masks: &[LocalMask], id: &str) -> Option<usize> {
    if id.is_empty() {
        return None;
    }
    let mut found = masks.iter().enumerate().filter(|(_, m)| m.id == id);
    let index = found.next()?.0;
    found.next().is_none().then_some(index)
}

/// Return an ordered, duplicate-free subset for copying a mask and its sources.
/// Reject missing, ambiguous or forward references (including cycles).
pub fn mask_dependencies(masks: &[LocalMask], idx: usize) -> Option<Vec<usize>> {
    masks.get(idx)?;
    let mut needed = vec![false; idx + 1];
    needed[idx] = true;
    for i in (0..=idx).rev() {
        if !needed[i] {
            continue;
        }
        for sub in &masks[i].sub_masks {
            if let SubMask::Linked { mask_id, .. } = sub {
                let source = mask_index(masks, mask_id)?;
                if source >= i {
                    return None;
                }
                needed[source] = true;
            }
        }
    }
    Some((0..=idx).filter(|&i| needed[i]).collect())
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
    fn live_mask_dependencies_are_ordered_and_reject_invalid_graphs() {
        let link = |id: &str| SubMask::Linked {
            mask_id: id.into(),
            op: MaskCombineOp::Subtract,
        };
        let mut stack: Vec<_> = ["subject", "unused", "sky", "result"]
            .map(|id| LocalMask {
                id: id.into(),
                ..Default::default()
            })
            .into();
        stack[2].sub_masks.push(link("subject"));
        stack[3].sub_masks.extend([link("sky"), link("subject")]);
        stack[3].adjustments.protect_grading = true;
        stack[3].adjustments.replacement = Some(ColorReplacement {
            source: [30, 70, 50],
            target: [90, 60, 200],
            amount: 67,
            range: 48,
        });
        stack[3].name = "renamed".into();
        assert_eq!(mask_dependencies(&stack, 3), Some(vec![0, 2, 3]));
        let json = serde_json::to_string(&stack).unwrap();
        assert_eq!(
            serde_json::from_str::<Vec<LocalMask>>(&json).unwrap(),
            stack
        );
        let xml = format!(
            "<x:xmpmeta><rdf:Description crs:Version=\"15.0\">{}</rdf:Description></x:xmpmeta>",
            crate::serialize_masks_to_xmp_xml(&stack)
        );
        let restored = crate::parse_xmp_develop_recipe(&xml).unwrap().masks;
        assert_eq!(mask_dependencies(&restored, 3), Some(vec![0, 2, 3]));
        assert!(restored[3].adjustments.protect_grading);
        assert_eq!(
            restored[3].adjustments.replacement,
            stack[3].adjustments.replacement
        );
        assert!(
            !serde_json::from_str::<LocalMask>("{}")
                .unwrap()
                .adjustments
                .protect_grading
        );
        stack[0].sub_masks.push(link("result"));
        assert!(mask_dependencies(&stack, 3).is_none());
        stack[0].sub_masks.clear();
        stack[1].id = "subject".into();
        assert!(mask_dependencies(&stack, 3).is_none());
        stack.remove(1);
        stack.remove(0);
        assert!(mask_dependencies(&stack, 1).is_none());
    }

    #[test]
    fn live_mask_compose_roundtrip_and_detach_preserve_pixels() {
        let mut mask = crate::ComposeLayerMask::new(2, 1, vec![111, 255]);
        let legacy = serde_json::to_string(&mask).unwrap();
        assert!(!legacy.contains("develop_id"));
        assert_eq!(
            serde_json::from_str::<crate::ComposeLayerMask>(&legacy).unwrap(),
            mask
        );
        mask.develop_id = Some("sky".into());
        let json = serde_json::to_string(&mask).unwrap();
        let mut loaded = serde_json::from_str::<crate::ComposeLayerMask>(&json).unwrap();
        assert_eq!(loaded, mask);
        loaded.alpha_mut()[1] = 127;
        assert!(loaded.develop_id.is_none());
        assert_eq!(mask.alpha_r8[1], 255);
    }

    #[test]
    fn depth_selection_is_optional_bounded_and_only_for_depth_maps() {
        let mut raster = SubMask::Raster {
            label: "AI Depth".into(),
            width: 2,
            height: 1,
            alpha_r8: vec![0, 255],
            op: MaskCombineOp::Add,
            source: Some(AiMaskSource::Target {
                target_id: "depth".into(),
            }),
            subject_edges: None,
            depth_selection: None,
        };
        let legacy = serde_json::to_value(&raster).unwrap();
        assert!(legacy.get("depth_selection").is_none());
        assert_eq!(serde_json::from_value::<SubMask>(legacy).unwrap(), raster);
        if let SubMask::Raster {
            depth_selection, ..
        } = &mut raster
        {
            *depth_selection = Some(DepthSelection {
                point: [-1., f32::NAN],
                range: 1.5,
                falloff: -0.5,
            });
        }
        assert_eq!(
            raster.depth_selection(),
            Some(DepthSelection {
                point: [0., 0.5],
                range: 1.,
                falloff: 0.
            })
        );
        if let SubMask::Raster { source, .. } = &mut raster {
            *source = Some(AiMaskSource::Target {
                target_id: "sky".into(),
            });
        }
        assert!(!raster.is_depth_map());
        assert_eq!(raster.depth_selection(), None);
    }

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
