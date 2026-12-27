//! Non-destructive studio layer compositor data model: blend modes, transforms,
//! smart filters, liquify warp meshes, pixel retouch strokes, adjustments,
//! vector shapes, typography, sky replacement, and `.rawrcomp` sidecar persistence.

mod adjustments;
mod document;
mod layers;
mod liquify;
mod strokes;
mod types;

#[cfg(test)]
mod tests;

pub use adjustments::{
    BuiltinSkyPreset, ComposeAdjustment, GradientStop, SkyReplacementSpec, evaluate_curve_points,
};
pub use document::{CanvasCropSpec, ComposeDocument};
pub use layers::{
    BezierAnchor, ComposeLayer, ComposeLayerKind, ComposeLayerMask, GenerativeFillLayerData,
    GenerativeFillVariant, TextAlign, TextLayerSpec, VectorPath, VectorShapeKind,
};
pub use liquify::{LiquifyMesh, LiquifyTool};
pub use strokes::{RetouchStroke, RetouchStrokeKind, RetouchTool, ToneRange};
pub use types::{
    BlendIfChannel, BlendIfSettings, BlendMode, ColorOverlayEffect, DropShadowEffect,
    InnerGlowEffect, LayerEffects, LayerTransform, OuterGlowEffect, SmartFilter, StrokeEffect,
};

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
