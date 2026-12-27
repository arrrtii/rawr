//! Pure-Rust **Adobe Photoshop PSD (Version 1)** reader and writer.
//!
//! Supports:
//! - Flat **16-bit/channel RGB** export ([`encode_psd_rgb16`], [`write_psd_rgb16`])
//! - Multi-layer **8-bit/channel RGBA** export with per-layer blend modes, opacity,
//!   fill opacity (`iOpa`), clipping masks, visibility, optional grayscale user masks,
//!   UTF-16BE `luni` layer names, smart PackBits RLE (`1`) with automatic Raw (`0`)
//!   fallback, and a pre-composited RGB8 merged preview ([`encode_psd_multilayer_rgba8`],
//!   [`write_psd_multilayer_rgba8`])
//! - Standards-compliant **Multi-Layer & Flat PSD (Version 1, 8-bit & 16-bit RGB)**
//!   decoding supporting both Raw (`0`) and PackBits RLE (`1`) compression, offset/cropped
//!   layer & mask rects, clipping masks, `iOpa` fill opacity, UTF-16BE `luni` Unicode
//!   layer names, and flat PSD fallback ([`decode_psd_multilayer_rgba8`],
//!   [`read_psd_multilayer_rgba8`]).
//!
//! Produces standards-compliant big-endian `.psd` files with:
//! - 26-byte File Header (`"8BPS"`, version `1`, 3 channels, 8- or 16-bit depth, RGB mode `3`)
//! - Empty Color Mode Data Section (`0` bytes)
//! - Image Resources Section with optional word-aligned `8BIM` blocks for
//!   **ICC Profile (`0x040F`)** and **XMP Metadata (`0x0424`)**
//! - Layer and Mask Information Section (empty for flat 16-bit export, or full PSD v1
//!   Layer Records + Channel Image Data + Global Layer Mask Info for multi-layer export)
//! - Planar big-endian Image Data Section (full R plane, then full G plane, then full B
//!   plane; Raw `0` for 16-bit flat export, smart PackBits RLE `1` / Raw `0` for
//!   multi-layer 8-bit export).

mod decode;
mod encode;
mod layers;
mod packbits;
#[cfg(test)]
mod tests;

pub use decode::{decode_psd_multilayer_rgba8, read_psd_multilayer_rgba8};
pub use encode::{
    PsdOutputTarget, encode_psd_multilayer_rgba8, encode_psd_rgb16, write_psd_multilayer_rgba8,
    write_psd_multilayer_rgba8_checked, write_psd_multilayer_to_writer, write_psd_rgb16,
    write_psd_rgb16_checked,
};
pub use packbits::{encode_packbits_row, encode_psd_channel_rle};

/// Adobe Photoshop PSD Version 1 maximum width / height per specification.
const PSD_V1_MAX_DIMENSION: u32 = 30_000;
/// Maximum number of layers accepted by the PSD decoder to guard against OOM/CPU bombs.
const MAX_PSD_LAYERS: usize = 512;
/// Maximum cumulative decoded pixel buffer budget (1 GiB) across `merged_rgb8`,
/// all layer `rgba8` buffers, and all layer `mask_r8` buffers.
const MAX_PSD_TOTAL_DECODED_BYTES: usize = 1024 * 1024 * 1024;
const PSD_COLOR_MODE_RGB: u16 = 3;
const PSD_COMPRESSION_RAW: u16 = 0;
const PSD_COMPRESSION_RLE: u16 = 1;

/// Photoshop Image Resource ID for embedded ICC profile.
pub const PSD_RESOURCE_ICC_PROFILE: u16 = 0x040F;
/// Photoshop Image Resource ID for embedded XMP metadata packet.
pub const PSD_RESOURCE_XMP_METADATA: u16 = 0x0424;

/// Decoded multi-layer (or flat) Photoshop PSD document in full-canvas 8-bit RGBA/RGB.
#[derive(Debug, Clone)]
pub struct DecodedPsdDocument {
    pub width: u32,
    pub height: u32,
    pub layers: Vec<PsdLayerInput>,
    pub merged_rgb8: Vec<u8>,
}

/// Input layer specification for multi-layer PSD (Version 1, 8-bit/channel RGBA) export.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PsdLayerInput {
    pub name: String,
    pub visible: bool,
    /// Opacity `0..=255`.
    pub opacity: u8,
    /// Fill opacity `0..=255` (stored in `8BIM` + `iOpa` tagged block when `< 255`).
    pub fill_opacity: u8,
    /// Clipping mask flag (`true` = clipped to base layer below, PSD byte `1`; `false` = base `0`).
    pub clipping: bool,
    /// 4-byte PSD blend mode key (e.g. `*b"norm"`, `*b"mul "`, `*b"scrn"`, `*b"over"`).
    pub blend_mode_key: [u8; 4],
    /// Full-canvas RGBA8 pixels (`width * height * 4`, straight alpha).
    pub rgba8: Vec<u8>,
    /// Optional full-canvas grayscale layer mask (`width * height`).
    pub mask_r8: Option<Vec<u8>>,
    /// Whether the optional mask is inverted.
    pub mask_inverted: bool,
}

impl Default for PsdLayerInput {
    fn default() -> Self {
        Self {
            name: String::new(),
            visible: true,
            opacity: 255,
            fill_opacity: 255,
            clipping: false,
            blend_mode_key: *b"norm",
            rgba8: Vec::new(),
            mask_r8: None,
            mask_inverted: false,
        }
    }
}
