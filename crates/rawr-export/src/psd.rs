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

use crate::{ExportError, write_file_atomic};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

static PSD_TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(1);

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

/// Encodes an interleaved 16-bit RGB buffer (`[R0, G0, B0, R1, G1, B1, ...]`) into a
/// standards-compliant **16-bit Photoshop PSD** (Version 1, planar big-endian RGB).
pub fn encode_psd_rgb16(
    width: u32,
    height: u32,
    rgb16: &[u16],
    icc_profile: Option<&[u8]>,
    xmp_packet: Option<&[u8]>,
) -> Result<Vec<u8>, ExportError> {
    let pixel_count = (width as usize).saturating_mul(height as usize);
    let expected_samples = pixel_count.saturating_mul(3);
    if width == 0 || height == 0 || rgb16.len() != expected_samples {
        return Err(ExportError::InvalidBuffer {
            width,
            height,
            expected: expected_samples,
            actual: rgb16.len(),
        });
    }
    if width > PSD_V1_MAX_DIMENSION || height > PSD_V1_MAX_DIMENSION {
        return Err(ExportError::Container(format!(
            "PSD v1 dimensions {width}x{height} exceed 30,000px maximum"
        )));
    }

    // Build Image Resources Section payload (each 8BIM block padded to even byte length).
    let mut resources = Vec::new();
    if let Some(icc) = icc_profile.filter(|b| !b.is_empty()) {
        append_image_resource_block(&mut resources, PSD_RESOURCE_ICC_PROFILE, icc)?;
    }
    if let Some(xmp) = xmp_packet.filter(|b| !b.is_empty()) {
        append_image_resource_block(&mut resources, PSD_RESOURCE_XMP_METADATA, xmp)?;
    }
    let resources_len = u32::try_from(resources.len()).map_err(|_| {
        ExportError::Container("PSD Image Resources section exceeds 4 GiB".to_owned())
    })?;

    let image_data_bytes = pixel_count
        .checked_mul(3)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| ExportError::Container("PSD image data size overflow".to_owned()))?;

    let total_len = 26 + 4 + 4 + resources.len() + 4 + 2 + image_data_bytes;
    let mut out = Vec::with_capacity(total_len);

    // 1. File Header Section (26 bytes, big-endian)
    out.extend_from_slice(b"8BPS");
    out.extend_from_slice(&1u16.to_be_bytes()); // Version 1
    out.extend_from_slice(&[0u8; 6]); // Reserved (must be zero)
    out.extend_from_slice(&3u16.to_be_bytes()); // Channels: 3 (RGB)
    out.extend_from_slice(&height.to_be_bytes()); // Height (rows)
    out.extend_from_slice(&width.to_be_bytes()); // Width (columns)
    out.extend_from_slice(&16u16.to_be_bytes()); // Depth: 16 bits per channel
    out.extend_from_slice(&PSD_COLOR_MODE_RGB.to_be_bytes()); // Color Mode: RGB (3)
    debug_assert_eq!(out.len(), 26);

    // 2. Color Mode Data Section (length = 0 for RGB)
    out.extend_from_slice(&0u32.to_be_bytes());

    // 3. Image Resources Section
    out.extend_from_slice(&resources_len.to_be_bytes());
    out.extend_from_slice(&resources);

    // 4. Layer and Mask Information Section (length = 0)
    out.extend_from_slice(&0u32.to_be_bytes());

    // 5. Image Data Section (Raw uncompressed, planar R then G then B, 16-bit big-endian)
    out.extend_from_slice(&PSD_COMPRESSION_RAW.to_be_bytes());
    for channel in 0..3usize {
        for px in rgb16.as_chunks::<3>().0 {
            out.extend_from_slice(&px[channel].to_be_bytes());
        }
    }

    debug_assert_eq!(out.len(), total_len);
    Ok(out)
}

/// Encodes a 16-bit RGB buffer as a **16-bit Photoshop PSD** and writes it atomically to `path`.
pub fn write_psd_rgb16(
    path: &Path,
    width: u32,
    height: u32,
    rgb16: &[u16],
    icc_profile: Option<&[u8]>,
    xmp_packet: Option<&[u8]>,
) -> Result<(), ExportError> {
    let bytes = encode_psd_rgb16(width, height, rgb16, icc_profile, xmp_packet)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    write_file_atomic(path, &bytes)
}

/// Validates inputs for multi-layer 8-bit RGBA PSD encoding and returns
/// `(pixel_count, layer_count)`.
fn validate_psd_multilayer_inputs(
    width: u32,
    height: u32,
    layers: &[PsdLayerInput],
    merged_rgb8: &[u8],
) -> Result<(usize, i16), ExportError> {
    let pixel_count = (width as usize).saturating_mul(height as usize);
    let expected_merged = pixel_count.saturating_mul(3);
    if width == 0 || height == 0 {
        return Err(ExportError::InvalidBuffer {
            width,
            height,
            expected: expected_merged,
            actual: merged_rgb8.len(),
        });
    }
    if width > PSD_V1_MAX_DIMENSION || height > PSD_V1_MAX_DIMENSION {
        return Err(ExportError::Container(format!(
            "PSD v1 dimensions {width}x{height} exceed 30,000px maximum"
        )));
    }
    if layers.is_empty() {
        return Err(ExportError::Container(
            "PSD multi-layer export requires at least one layer".to_owned(),
        ));
    }
    let layer_count = i16::try_from(layers.len()).map_err(|_| {
        ExportError::Container(format!(
            "PSD v1 layer count {} exceeds maximum {}",
            layers.len(),
            i16::MAX
        ))
    })?;
    if merged_rgb8.len() != expected_merged {
        return Err(ExportError::InvalidBuffer {
            width,
            height,
            expected: expected_merged,
            actual: merged_rgb8.len(),
        });
    }
    let expected_rgba = pixel_count
        .checked_mul(4)
        .ok_or_else(|| ExportError::Container("PSD layer buffer size overflow".to_owned()))?;
    for layer in layers {
        if layer.rgba8.len() != expected_rgba {
            return Err(ExportError::InvalidBuffer {
                width,
                height,
                expected: expected_rgba,
                actual: layer.rgba8.len(),
            });
        }
        if let Some(mask) = &layer.mask_r8
            && mask.len() != pixel_count
        {
            return Err(ExportError::InvalidBuffer {
                width,
                height,
                expected: pixel_count,
                actual: mask.len(),
            });
        }
    }
    Ok((pixel_count, layer_count))
}

/// Encoded channel representation used by [`write_psd_multilayer_to_writer`] to avoid
/// duplicating uncompressed raw planes in RAM when PackBits RLE falls back to Raw (`0`).
enum EncodedPsdChannel {
    /// Raw uncompressed (`0u16` + `raw_bytes`), streamed directly from source buffers.
    Raw { raw_bytes: usize },
    /// PackBits RLE (`1u16` + big-endian `u16` row byte counts + RLE payload).
    Rle {
        row_counts: Vec<u16>,
        payload: Vec<u8>,
    },
}

impl EncodedPsdChannel {
    fn encoded_len(&self) -> usize {
        match self {
            Self::Raw { raw_bytes } => 2usize.saturating_add(*raw_bytes),
            Self::Rle {
                row_counts,
                payload,
            } => 2usize
                .saturating_add(row_counts.len().saturating_mul(2))
                .saturating_add(payload.len()),
        }
    }
}

/// Attempts PackBits RLE encoding across `total_rows` scanlines of `width` bytes, returning
/// [`EncodedPsdChannel::Raw`] if any row exceeds `u16::MAX` or RLE is not strictly smaller
/// than Raw. Produces bit-identical output to [`encode_psd_channel_rle`].
fn encode_psd_rle_streaming(
    width: usize,
    total_rows: usize,
    mut encode_row: impl FnMut(usize, &mut Vec<u8>),
) -> EncodedPsdChannel {
    let Some(raw_bytes) = width.checked_mul(total_rows) else {
        return EncodedPsdChannel::Raw { raw_bytes: 0 };
    };
    let raw_len = 2usize.saturating_add(raw_bytes);
    if width == 0 || total_rows == 0 {
        return EncodedPsdChannel::Raw { raw_bytes };
    }
    let Some(table_bytes) = total_rows.checked_mul(2) else {
        return EncodedPsdChannel::Raw { raw_bytes };
    };
    let header_and_table = 2usize.saturating_add(table_bytes);
    if header_and_table >= raw_len {
        return EncodedPsdChannel::Raw { raw_bytes };
    }

    let max_payload = raw_len - header_and_table;
    let mut row_counts: Vec<u16> = Vec::with_capacity(total_rows);
    let mut rle_payload: Vec<u8> = Vec::with_capacity(max_payload.min(64 * 1024));

    for y in 0..total_rows {
        let before = rle_payload.len();
        encode_row(y, &mut rle_payload);
        let encoded_len = rle_payload.len() - before;
        let Ok(row_len_u16) = u16::try_from(encoded_len) else {
            return EncodedPsdChannel::Raw { raw_bytes };
        };
        if rle_payload.len() >= max_payload {
            return EncodedPsdChannel::Raw { raw_bytes };
        }
        row_counts.push(row_len_u16);
    }

    rle_payload.shrink_to_fit();
    EncodedPsdChannel::Rle {
        row_counts,
        payload: rle_payload,
    }
}

fn write_rle_channel<W: Write>(
    writer: &mut W,
    row_counts: &[u16],
    payload: &[u8],
    io_chunk_buf: &mut [u8],
) -> Result<(), ExportError> {
    writer.write_all(&PSD_COMPRESSION_RLE.to_be_bytes())?;
    let max_counts_per_chunk = (io_chunk_buf.len() / 2).max(1);
    for counts_chunk in row_counts.chunks(max_counts_per_chunk) {
        let byte_len = counts_chunk.len() * 2;
        for (dst, &count) in io_chunk_buf[..byte_len]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(counts_chunk)
        {
            *dst = count.to_be_bytes();
        }
        writer.write_all(&io_chunk_buf[..byte_len])?;
    }
    writer.write_all(payload)?;
    Ok(())
}

fn write_strided_channel_raw<W: Write, const STRIDE: usize>(
    writer: &mut W,
    interleaved: &[u8],
    channel: usize,
    io_chunk_buf: &mut [u8],
) -> Result<(), ExportError> {
    let pixels = interleaved.as_chunks::<STRIDE>().0;
    for pixel_chunk in pixels.chunks(io_chunk_buf.len()) {
        let dst_slice = &mut io_chunk_buf[..pixel_chunk.len()];
        for (dst, px) in dst_slice.iter_mut().zip(pixel_chunk) {
            *dst = px[channel];
        }
        writer.write_all(dst_slice)?;
    }
    Ok(())
}

/// Streams a stack of full-canvas 8-bit RGBA layers (bottom-to-top per PSD spec) plus a
/// pre-composited 8-bit RGB merged preview into `writer` as a standards-compliant
/// **Multi-Layer Photoshop PSD (Version 1, 8-bit/channel RGB)**.
///
/// Writes each section directly to `writer` and drops encoded channel buffers immediately
/// after streaming so large multi-layer exports avoid holding duplicate layer-info, merged
/// planar, and monolithic output buffers in RAM simultaneously.
pub fn write_psd_multilayer_to_writer<W: Write>(
    writer: &mut W,
    width: u32,
    height: u32,
    layers: &[PsdLayerInput],
    merged_rgb8: &[u8],
    icc_profile: Option<&[u8]>,
    xmp_packet: Option<&[u8]>,
) -> Result<(), ExportError> {
    let (_pixel_count, layer_count) =
        validate_psd_multilayer_inputs(width, height, layers, merged_rgb8)?;

    // Build Image Resources Section payload (each 8BIM block padded to even byte length).
    let mut resources = Vec::new();
    if let Some(icc) = icc_profile.filter(|b| !b.is_empty()) {
        append_image_resource_block(&mut resources, PSD_RESOURCE_ICC_PROFILE, icc)?;
    }
    if let Some(xmp) = xmp_packet.filter(|b| !b.is_empty()) {
        append_image_resource_block(&mut resources, PSD_RESOURCE_XMP_METADATA, xmp)?;
    }
    let resources_len = u32::try_from(resources.len()).map_err(|_| {
        ExportError::Container("PSD Image Resources section exceeds 4 GiB".to_owned())
    })?;

    // 1. File Header Section (26 bytes, big-endian).
    let mut header = [0u8; 26];
    header[0..4].copy_from_slice(b"8BPS");
    header[4..6].copy_from_slice(&1u16.to_be_bytes()); // Version 1
    // header[6..12] reserved zeros
    header[12..14].copy_from_slice(&3u16.to_be_bytes()); // Channels: 3 (RGB)
    header[14..18].copy_from_slice(&height.to_be_bytes()); // Height (rows)
    header[18..22].copy_from_slice(&width.to_be_bytes()); // Width (columns)
    header[22..24].copy_from_slice(&8u16.to_be_bytes()); // Depth: 8 bits per channel
    header[24..26].copy_from_slice(&PSD_COLOR_MODE_RGB.to_be_bytes()); // Color Mode: RGB (3)
    writer.write_all(&header)?;

    // 2. Color Mode Data Section (length = 0 for RGB).
    writer.write_all(&0u32.to_be_bytes())?;

    // 3. Image Resources Section.
    writer.write_all(&resources_len.to_be_bytes())?;
    writer.write_all(&resources)?;
    drop(resources);

    // Pre-encode every layer channel using smart PackBits RLE with automatic zero-copy Raw
    // fallback so each Layer Record can advertise exact per-channel byte lengths.
    let width_usize = width as usize;
    let height_usize = height as usize;
    let mut row_buf = vec![0u8; width_usize];
    let mut encoded_layer_channels: Vec<Vec<(i16, EncodedPsdChannel)>> =
        Vec::with_capacity(layers.len());
    for layer in layers {
        let has_mask = layer.mask_r8.is_some();
        let mut ch_list = Vec::with_capacity(if has_mask { 5 } else { 4 });
        // Channel order: -1 (Alpha = index 3), 0 (Red = 0), 1 (Green = 1), 2 (Blue = 2).
        for &(ch_id, rgba_channel) in &[(-1i16, 3usize), (0, 0), (1, 1), (2, 2)] {
            let encoded = encode_psd_rle_streaming(width_usize, height_usize, |y, out| {
                let row_start = y * width_usize * 4;
                let src_row = &layer.rgba8[row_start..row_start + width_usize * 4];
                for (dst, px) in row_buf.iter_mut().zip(src_row.as_chunks::<4>().0) {
                    *dst = px[rgba_channel];
                }
                encode_packbits_row_into(&row_buf, out);
            });
            ch_list.push((ch_id, encoded));
        }
        // Optional channel -2 (User Layer Mask).
        if let Some(mask) = &layer.mask_r8 {
            let encoded = encode_psd_rle_streaming(width_usize, height_usize, |y, out| {
                encode_packbits_row_into(&mask[y * width_usize..(y + 1) * width_usize], out);
            });
            ch_list.push((-2i16, encoded));
        }
        encoded_layer_channels.push(ch_list);
    }

    // Build Layer Info header + Layer Records (bottom-to-top order per PSD spec) while
    // tallying exact channel payload byte lengths without copying channel data.
    let mut layer_records = Vec::new();
    layer_records.extend_from_slice(&layer_count.to_be_bytes());

    let rect_bottom = height as i32;
    let rect_right = width as i32;
    let mut total_channel_bytes = 0usize;

    for (layer, channels) in layers.iter().zip(encoded_layer_channels.iter()) {
        // Layer bounding rectangle: top, left, bottom, right.
        layer_records.extend_from_slice(&0i32.to_be_bytes());
        layer_records.extend_from_slice(&0i32.to_be_bytes());
        layer_records.extend_from_slice(&rect_bottom.to_be_bytes());
        layer_records.extend_from_slice(&rect_right.to_be_bytes());

        // Channel count & channel info entries: -1 (A), 0 (R), 1 (G), 2 (B), optional -2 (Mask).
        let has_mask = layer.mask_r8.is_some();
        let channel_count = channels.len() as u16;
        layer_records.extend_from_slice(&channel_count.to_be_bytes());
        for (ch_id, encoded) in channels {
            let ch_len_usize = encoded.encoded_len();
            let ch_len = u32::try_from(ch_len_usize).map_err(|_| {
                ExportError::Container("PSD channel data exceeds 4 GiB limit".to_owned())
            })?;
            total_channel_bytes =
                total_channel_bytes
                    .checked_add(ch_len_usize)
                    .ok_or_else(|| {
                        ExportError::Container("PSD Layer Info section length overflow".to_owned())
                    })?;
            layer_records.extend_from_slice(&ch_id.to_be_bytes());
            layer_records.extend_from_slice(&ch_len.to_be_bytes());
        }

        // Blend mode signature ("8BIM") + 4-byte blend mode key.
        layer_records.extend_from_slice(b"8BIM");
        layer_records.extend_from_slice(&layer.blend_mode_key);

        // Opacity, clipping (0 = base, 1 = non-base / clipped to layer below),
        // flags (bit 1 = !visible), filler (0).
        layer_records.push(layer.opacity);
        layer_records.push(u8::from(layer.clipping));
        let flags: u8 = if layer.visible { 0x00 } else { 0x02 };
        layer_records.push(flags);
        layer_records.push(0u8);

        // Extra data field: Layer Mask Data + Blending Ranges + Pascal Name + `luni` + optional `iOpa`.
        let mut extra = Vec::new();

        // Layer mask data: 0 if none, or 20 bytes for full-canvas user mask.
        if has_mask {
            extra.extend_from_slice(&20u32.to_be_bytes());
            extra.extend_from_slice(&0i32.to_be_bytes());
            extra.extend_from_slice(&0i32.to_be_bytes());
            extra.extend_from_slice(&rect_bottom.to_be_bytes());
            extra.extend_from_slice(&rect_right.to_be_bytes());
            extra.push(255u8); // Default color (reveal outside mask rect)
            let mask_flags: u8 = if layer.mask_inverted { 0x04 } else { 0x00 };
            extra.push(mask_flags);
            extra.extend_from_slice(&0u16.to_be_bytes()); // 2-byte padding (size == 20)
        } else {
            extra.extend_from_slice(&0u32.to_be_bytes());
        }

        // Layer blending ranges data (empty).
        extra.extend_from_slice(&0u32.to_be_bytes());

        // Layer name: Pascal string (1-byte length <= 255 + bytes), padded to multiple of 4 bytes.
        let pascal_bytes = truncate_utf8_max_bytes(&layer.name, 255);
        extra.push(pascal_bytes.len() as u8);
        extra.extend_from_slice(pascal_bytes);
        let pascal_total = 1 + pascal_bytes.len();
        let pascal_pad = (4 - (pascal_total % 4)) % 4;
        extra.resize(extra.len() + pascal_pad, 0);

        // Additional Layer Info: `8BIM` + `luni` full UTF-16BE Unicode layer name.
        let utf16_units: Vec<u16> = layer.name.encode_utf16().collect();
        let utf16_count = u32::try_from(utf16_units.len()).map_err(|_| {
            ExportError::Container("PSD Unicode layer name exceeds 4 GiB limit".to_owned())
        })?;
        let luni_data_len = 4usize
            .checked_add(utf16_units.len().saturating_mul(2))
            .ok_or_else(|| {
                ExportError::Container("PSD Unicode layer name length overflow".to_owned())
            })?;
        let luni_padded_len = luni_data_len + (luni_data_len % 2);
        let luni_len_u32 = u32::try_from(luni_padded_len).map_err(|_| {
            ExportError::Container("PSD `luni` block exceeds 4 GiB limit".to_owned())
        })?;
        extra.extend_from_slice(b"8BIM");
        extra.extend_from_slice(b"luni");
        extra.extend_from_slice(&luni_len_u32.to_be_bytes());
        extra.extend_from_slice(&utf16_count.to_be_bytes());
        for unit in utf16_units {
            extra.extend_from_slice(&unit.to_be_bytes());
        }
        if !luni_data_len.is_multiple_of(2) {
            extra.push(0);
        }

        // Additional Layer Info: `8BIM` + `iOpa` fill opacity (4-byte aligned, written when < 255).
        if layer.fill_opacity < 255 {
            extra.extend_from_slice(b"8BIM");
            extra.extend_from_slice(b"iOpa");
            extra.extend_from_slice(&4u32.to_be_bytes());
            extra.extend_from_slice(&[layer.fill_opacity, 0, 0, 0]);
        }

        let extra_len = u32::try_from(extra.len()).map_err(|_| {
            ExportError::Container("PSD layer extra data exceeds 4 GiB limit".to_owned())
        })?;
        layer_records.extend_from_slice(&extra_len.to_be_bytes());
        layer_records.extend_from_slice(&extra);
    }

    // Layer Info payload length must be rounded up to an even byte count per PSD spec.
    let layer_info_unpadded_len = layer_records
        .len()
        .checked_add(total_channel_bytes)
        .ok_or_else(|| {
            ExportError::Container("PSD Layer Info section length overflow".to_owned())
        })?;
    let layer_info_needs_pad = !layer_info_unpadded_len.is_multiple_of(2);
    let layer_info_len_usize = layer_info_unpadded_len
        .checked_add(usize::from(layer_info_needs_pad))
        .ok_or_else(|| {
            ExportError::Container("PSD Layer Info section length overflow".to_owned())
        })?;
    let layer_info_len = u32::try_from(layer_info_len_usize).map_err(|_| {
        ExportError::Container("PSD Layer Info section exceeds 4 GiB limit".to_owned())
    })?;

    // Layer and Mask Information Section wraps Layer Info (4 + len) + Global Layer Mask Info (4).
    let layer_and_mask_len_usize = 4usize
        .checked_add(layer_info_len_usize)
        .and_then(|n| n.checked_add(4))
        .ok_or_else(|| {
            ExportError::Container("PSD Layer and Mask section length overflow".to_owned())
        })?;
    let layer_and_mask_len = u32::try_from(layer_and_mask_len_usize).map_err(|_| {
        ExportError::Container("PSD Layer and Mask section exceeds 4 GiB limit".to_owned())
    })?;

    // 4. Layer and Mask Information Section: write headers + Layer Records, then stream
    // each encoded channel buffer directly to `writer` and drop it immediately.
    writer.write_all(&layer_and_mask_len.to_be_bytes())?;
    writer.write_all(&layer_info_len.to_be_bytes())?;
    writer.write_all(&layer_records)?;
    drop(layer_records);

    let mut io_chunk_buf = vec![0u8; 64 * 1024];
    for (layer, channels) in layers.iter().zip(encoded_layer_channels) {
        for (ch_id, encoded) in channels {
            match encoded {
                EncodedPsdChannel::Rle {
                    row_counts,
                    payload,
                } => {
                    write_rle_channel(writer, &row_counts, &payload, &mut io_chunk_buf)?;
                }
                EncodedPsdChannel::Raw { .. } => {
                    writer.write_all(&PSD_COMPRESSION_RAW.to_be_bytes())?;
                    match ch_id {
                        -1 => write_strided_channel_raw::<_, 4>(
                            writer,
                            &layer.rgba8,
                            3,
                            &mut io_chunk_buf,
                        )?,
                        0 => write_strided_channel_raw::<_, 4>(
                            writer,
                            &layer.rgba8,
                            0,
                            &mut io_chunk_buf,
                        )?,
                        1 => write_strided_channel_raw::<_, 4>(
                            writer,
                            &layer.rgba8,
                            1,
                            &mut io_chunk_buf,
                        )?,
                        2 => write_strided_channel_raw::<_, 4>(
                            writer,
                            &layer.rgba8,
                            2,
                            &mut io_chunk_buf,
                        )?,
                        -2 => {
                            if let Some(mask) = &layer.mask_r8 {
                                writer.write_all(mask)?;
                            }
                        }
                        _ => unreachable!("unexpected PSD layer channel id"),
                    }
                }
            }
        }
    }

    if layer_info_needs_pad {
        writer.write_all(&[0u8])?;
    }
    writer.write_all(&0u32.to_be_bytes())?; // Global Layer Mask Info (empty)

    // 5. Merged Image Data Section (smart PackBits RLE or Raw fallback, planar R/G/B, 8-bit).
    // Encodes row-by-row reusing `row_buf` instead of materializing a full `merged_planar`
    // buffer alongside `merged_encoded`.
    let merged_encoded = encode_psd_rle_streaming(width_usize, height_usize * 3, |row_idx, out| {
        let ch = row_idx / height_usize;
        let y = row_idx % height_usize;
        let row_start = y * width_usize * 3;
        let src_row = &merged_rgb8[row_start..row_start + width_usize * 3];
        for (dst, px) in row_buf.iter_mut().zip(src_row.as_chunks::<3>().0) {
            *dst = px[ch];
        }
        encode_packbits_row_into(&row_buf, out);
    });
    drop(row_buf);

    match merged_encoded {
        EncodedPsdChannel::Rle {
            row_counts,
            payload,
        } => {
            write_rle_channel(writer, &row_counts, &payload, &mut io_chunk_buf)?;
        }
        EncodedPsdChannel::Raw { .. } => {
            writer.write_all(&PSD_COMPRESSION_RAW.to_be_bytes())?;
            for ch in 0..3usize {
                write_strided_channel_raw::<_, 3>(writer, merged_rgb8, ch, &mut io_chunk_buf)?;
            }
        }
    }

    Ok(())
}

/// Encodes a stack of full-canvas 8-bit RGBA layers (bottom-to-top per PSD spec) plus a
/// pre-composited 8-bit RGB merged preview into a standards-compliant **Multi-Layer
/// Photoshop PSD (Version 1, 8-bit/channel RGB)**.
pub fn encode_psd_multilayer_rgba8(
    width: u32,
    height: u32,
    layers: &[PsdLayerInput],
    merged_rgb8: &[u8],
    icc_profile: Option<&[u8]>,
    xmp_packet: Option<&[u8]>,
) -> Result<Vec<u8>, ExportError> {
    let mut out = Vec::new();
    write_psd_multilayer_to_writer(
        &mut out,
        width,
        height,
        layers,
        merged_rgb8,
        icc_profile,
        xmp_packet,
    )?;
    Ok(out)
}

/// Encodes a single scanline using standard TIFF/PSD PackBits RLE.
///
/// - Repeat runs of `2..=128` identical bytes emit `[257 - len, byte]`.
/// - Literal runs of `1..=128` bytes emit `[len - 1, bytes...]`.
pub fn encode_packbits_row(row: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(row.len());
    encode_packbits_row_into(row, &mut out);
    out
}

fn encode_packbits_row_into(row: &[u8], out: &mut Vec<u8>) {
    let len = row.len();
    let mut i = 0usize;
    while i < len {
        let byte = row[i];
        let mut run = 1usize;
        while i + run < len && run < 128 && row[i + run] == byte {
            run += 1;
        }
        if run >= 2 {
            out.push((257 - run) as u8);
            out.push(byte);
            i += run;
        } else {
            let start = i;
            i += 1;
            while i < len && (i - start) < 128 {
                if i + 2 < len && row[i] == row[i + 1] && row[i] == row[i + 2] {
                    break;
                }
                if (i - start) == 127 && i + 1 < len && row[i] == row[i + 1] {
                    break;
                }
                i += 1;
            }
            let lit_len = i - start;
            out.push((lit_len - 1) as u8);
            out.extend_from_slice(&row[start..i]);
        }
    }
}

/// Encodes an 8-bit planar PSD channel (`width * height` bytes) as PackBits RLE (`1u16` +
/// `height` big-endian `u16` row byte counts + RLE scanlines), automatically falling back to
/// Raw (`0u16` + raw bytes) if any encoded row exceeds `u16::MAX` or if RLE is not smaller
/// than Raw.
pub fn encode_psd_channel_rle(plane: &[u8], width: usize, height: usize) -> Vec<u8> {
    let raw_len = 2usize.saturating_add(plane.len());
    let encode_raw = || {
        let mut raw = Vec::with_capacity(raw_len);
        raw.extend_from_slice(&PSD_COMPRESSION_RAW.to_be_bytes());
        raw.extend_from_slice(plane);
        raw
    };

    if width == 0 || height == 0 || width.checked_mul(height) != Some(plane.len()) {
        return encode_raw();
    }

    let Some(table_bytes) = height.checked_mul(2) else {
        return encode_raw();
    };
    let header_and_table = 2usize.saturating_add(table_bytes);
    if header_and_table >= raw_len {
        return encode_raw();
    }

    let max_payload = raw_len - header_and_table;
    let mut row_counts: Vec<u16> = Vec::with_capacity(height);
    let mut rle_payload: Vec<u8> = Vec::with_capacity(max_payload.min(plane.len()));

    for y in 0..height {
        let row = &plane[y * width..(y + 1) * width];
        let before = rle_payload.len();
        encode_packbits_row_into(row, &mut rle_payload);
        let encoded_len = rle_payload.len() - before;
        let Ok(row_len_u16) = u16::try_from(encoded_len) else {
            return encode_raw();
        };
        if rle_payload.len() >= max_payload {
            return encode_raw();
        }
        row_counts.push(row_len_u16);
    }

    let mut out = Vec::with_capacity(header_and_table + rle_payload.len());
    out.extend_from_slice(&PSD_COMPRESSION_RLE.to_be_bytes());
    for count in row_counts {
        out.extend_from_slice(&count.to_be_bytes());
    }
    out.extend_from_slice(&rle_payload);
    out
}

/// Streams a multi-layer 8-bit RGBA Photoshop PSD (Version 1) directly into a temporary file
/// in `path`'s parent directory, flushes and syncs to disk, and atomically renames it to `path`.
pub fn write_psd_multilayer_rgba8(
    path: &Path,
    width: u32,
    height: u32,
    layers: &[PsdLayerInput],
    merged_rgb8: &[u8],
    icc_profile: Option<&[u8]>,
    xmp_packet: Option<&[u8]>,
) -> Result<(), ExportError> {
    validate_psd_multilayer_inputs(width, height, layers, merged_rgb8)?;

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("export.psd");
    let pid = std::process::id();
    let seq = PSD_TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{file_name}.{pid}.{seq}.tmp"));

    let write_res = (|| -> Result<(), ExportError> {
        let tmp_file = File::create(&tmp_path)?;
        let mut writer = BufWriter::with_capacity(256 * 1024, tmp_file);
        write_psd_multilayer_to_writer(
            &mut writer,
            width,
            height,
            layers,
            merged_rgb8,
            icc_profile,
            xmp_packet,
        )?;
        writer.flush()?;
        let tmp_file = writer.into_inner().map_err(|e| e.into_error())?;
        tmp_file.sync_all()?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    crate::replace_file_atomic(&tmp_path, path)?;

    Ok(())
}

/// Decodes a standards-compliant **Photoshop PSD (Version 1, 8-bit or 16-bit RGB)**
/// byte buffer into full-canvas 8-bit RGBA layers plus the pre-composited 8-bit RGB
/// merged image.
///
/// Supports both **Raw (`0`)** and **PackBits RLE (`1`)** compression for per-layer
/// channels (`-1` Alpha, `0` R, `1` G, `2` B, `-2` User Layer Mask) and merged image
/// planes, offset/cropped layer and mask bounding rectangles, and UTF-16BE `luni`
/// Unicode layer names. When the PSD contains no layers (flat PSD), a single
/// `"Background"` layer is synthesized from the merged RGB8 image.
pub fn decode_psd_multilayer_rgba8(bytes: &[u8]) -> Result<DecodedPsdDocument, ExportError> {
    let mut r = PsdReader::new(bytes);

    // 1. File Header Section (26 bytes, big-endian).
    let sig = r.read_array::<4>()?;
    if &sig != b"8BPS" {
        return Err(ExportError::Container(
            "invalid PSD signature (expected \"8BPS\")".to_owned(),
        ));
    }
    let version = r.read_u16_be()?;
    if version != 1 {
        return Err(ExportError::Container(format!(
            "unsupported PSD version {version} (only PSD v1 is supported)"
        )));
    }
    r.skip(6)?; // Reserved bytes
    let header_channels = r.read_u16_be()?;
    if header_channels < 3 {
        return Err(ExportError::Container(format!(
            "unsupported PSD channel count {header_channels} for RGB mode (expected >= 3)"
        )));
    }
    let height = r.read_u32_be()?;
    let width = r.read_u32_be()?;
    let depth = r.read_u16_be()?;
    let color_mode = r.read_u16_be()?;

    if width == 0 || height == 0 {
        return Err(ExportError::Container(format!(
            "invalid PSD dimensions {width}x{height} (must be non-zero)"
        )));
    }
    if width > PSD_V1_MAX_DIMENSION || height > PSD_V1_MAX_DIMENSION {
        return Err(ExportError::Container(format!(
            "PSD v1 dimensions {width}x{height} exceed 30,000px maximum"
        )));
    }
    if depth != 8 && depth != 16 {
        return Err(ExportError::Container(format!(
            "unsupported PSD bit depth {depth} (expected 8 or 16)"
        )));
    }
    if color_mode != PSD_COLOR_MODE_RGB {
        return Err(ExportError::Container(format!(
            "unsupported PSD color mode {color_mode} (only RGB mode 3 is supported)"
        )));
    }

    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| ExportError::Container("PSD canvas pixel count overflow".to_owned()))?;
    let merged_bytes = pixel_count
        .checked_mul(3)
        .ok_or_else(|| ExportError::Container("PSD merged RGB buffer size overflow".to_owned()))?;
    let rgba_bytes = pixel_count
        .checked_mul(4)
        .ok_or_else(|| ExportError::Container("PSD canvas RGBA buffer size overflow".to_owned()))?;

    let mut budget = PsdDecodeBudget::new();
    budget.reserve(merged_bytes, "merged RGB8 buffer")?;

    // 2. Color Mode Data Section (skip safely).
    let color_mode_len = r.read_u32_be()? as usize;
    r.skip(color_mode_len)?;

    // 3. Image Resources Section (skip safely).
    let resources_len = r.read_u32_be()? as usize;
    r.skip(resources_len)?;

    // 4. Layer and Mask Information Section.
    let lam_len = r.read_u32_be()? as usize;
    let lam_bytes = r.read_bytes(lam_len)?;
    let mut layers = parse_layer_and_mask_section(lam_bytes, width, height, depth, &mut budget)?;

    // 5. Merged Image Data Section.
    let merged_rgb8 = parse_merged_image_data(&mut r, width, height, header_channels, depth)?;

    // Flat PSD fallback: synthesize a single "Background" layer from merged RGB8.
    if layers.is_empty() {
        budget.reserve(rgba_bytes, "flat PSD Background RGBA8 buffer")?;
        let mut rgba8 = Vec::with_capacity(rgba_bytes);
        for px in merged_rgb8.as_chunks::<3>().0 {
            rgba8.push(px[0]);
            rgba8.push(px[1]);
            rgba8.push(px[2]);
            rgba8.push(255);
        }
        layers.push(PsdLayerInput {
            name: "Background".to_owned(),
            visible: true,
            opacity: 255,
            fill_opacity: 255,
            clipping: false,
            blend_mode_key: *b"norm",
            rgba8,
            mask_r8: None,
            mask_inverted: false,
        });
    }

    Ok(DecodedPsdDocument {
        width,
        height,
        layers,
        merged_rgb8,
    })
}

/// Tracks cumulative decoded pixel memory across `merged_rgb8`, per-layer `rgba8`, and
/// per-layer `mask_r8` buffers so crafted PSDs are rejected before allocation.
struct PsdDecodeBudget {
    used_bytes: usize,
}

impl PsdDecodeBudget {
    fn new() -> Self {
        Self { used_bytes: 0 }
    }

    fn reserve(&mut self, bytes: usize, context: &str) -> Result<(), ExportError> {
        let next = self.used_bytes.checked_add(bytes).ok_or_else(|| {
            ExportError::Container(format!(
                "PSD decoded pixel memory overflow while allocating {context}"
            ))
        })?;
        if next > MAX_PSD_TOTAL_DECODED_BYTES {
            return Err(ExportError::Container(format!(
                "PSD decoded pixel memory ({next} bytes) exceeds 1 GiB limit ({MAX_PSD_TOTAL_DECODED_BYTES} bytes) while allocating {context}"
            )));
        }
        self.used_bytes = next;
        Ok(())
    }
}

/// Reads a Photoshop PSD (Version 1) file from `path` and decodes its layers and merged
/// preview into a [`DecodedPsdDocument`].
pub fn read_psd_multilayer_rgba8(path: &Path) -> Result<DecodedPsdDocument, ExportError> {
    let bytes = fs::read(path)?;
    decode_psd_multilayer_rgba8(&bytes)
}

/// Bounds-checked big-endian byte reader for PSD containers.
struct PsdReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> PsdReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    #[inline]
    fn peek(&self, len: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(len)?;
        self.data.get(self.pos..end)
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], ExportError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| ExportError::Container("PSD offset overflow".to_owned()))?;
        let slice = self.data.get(self.pos..end).ok_or_else(|| {
            ExportError::Container(format!(
                "unexpected EOF in PSD at offset {} (needed {len} bytes, {} remaining)",
                self.pos,
                self.remaining()
            ))
        })?;
        self.pos = end;
        Ok(slice)
    }

    fn skip(&mut self, len: usize) -> Result<(), ExportError> {
        let _ = self.read_bytes(len)?;
        Ok(())
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N], ExportError> {
        let bytes = self.read_bytes(N)?;
        let mut out = [0u8; N];
        out.copy_from_slice(bytes);
        Ok(out)
    }

    fn read_u8(&mut self) -> Result<u8, ExportError> {
        Ok(self.read_array::<1>()?[0])
    }

    fn read_u16_be(&mut self) -> Result<u16, ExportError> {
        Ok(u16::from_be_bytes(self.read_array::<2>()?))
    }

    fn read_i16_be(&mut self) -> Result<i16, ExportError> {
        Ok(i16::from_be_bytes(self.read_array::<2>()?))
    }

    fn read_u32_be(&mut self) -> Result<u32, ExportError> {
        Ok(u32::from_be_bytes(self.read_array::<4>()?))
    }

    fn read_i32_be(&mut self) -> Result<i32, ExportError> {
        Ok(i32::from_be_bytes(self.read_array::<4>()?))
    }
}

struct ParsedLayerMaskInfo {
    top: i32,
    left: i32,
    bottom: i32,
    right: i32,
    default_color: u8,
    inverted: bool,
}

struct ParsedLayerRecord {
    top: i32,
    left: i32,
    bottom: i32,
    right: i32,
    channels: Vec<(i16, usize)>,
    blend_mode_key: [u8; 4],
    opacity: u8,
    fill_opacity: u8,
    clipping: bool,
    visible: bool,
    name: String,
    mask_info: Option<ParsedLayerMaskInfo>,
}

fn parse_layer_and_mask_section(
    lam_bytes: &[u8],
    canvas_w: u32,
    canvas_h: u32,
    depth: u16,
    budget: &mut PsdDecodeBudget,
) -> Result<Vec<PsdLayerInput>, ExportError> {
    if lam_bytes.is_empty() {
        return Ok(Vec::new());
    }
    let mut r = PsdReader::new(lam_bytes);
    let layer_info_len = r.read_u32_be()? as usize;
    if layer_info_len > 0 {
        let layer_info_bytes = r.read_bytes(layer_info_len)?;
        return parse_layer_info(layer_info_bytes, canvas_w, canvas_h, depth, budget);
    }

    // For 16-bit multi-layer PSDs, Photoshop may store an empty Layer Info section and place
    // the layer stack inside a tagged `Lr16` block following Global Layer Mask Info.
    if r.remaining() >= 4 {
        let global_mask_len = r.read_u32_be()? as usize;
        r.skip(global_mask_len)?;
        while r.remaining() >= 12 {
            let sig = r.read_array::<4>()?;
            if &sig != b"8BIM" && &sig != b"8B64" {
                break;
            }
            let key = r.read_array::<4>()?;
            let data_len = r.read_u32_be()? as usize;
            let data = r.read_bytes(data_len)?;
            if &key == b"Lr16" {
                return parse_layer_info(data, canvas_w, canvas_h, depth, budget);
            }
            skip_tagged_block_padding(&mut r, data_len)?;
        }
    }

    Ok(Vec::new())
}

fn skip_tagged_block_padding(r: &mut PsdReader<'_>, data_len: usize) -> Result<(), ExportError> {
    if !data_len.is_multiple_of(2) && r.remaining() >= 1 {
        r.skip(1)?;
    }
    if let Some(next4) = r.peek(4)
        && next4 != b"8BIM"
        && next4 != b"8B64"
        && next4[0] == 0
        && next4[1] == 0
    {
        r.skip(2)?;
    }
    Ok(())
}

fn parse_layer_info(
    layer_info_bytes: &[u8],
    canvas_w: u32,
    canvas_h: u32,
    depth: u16,
    budget: &mut PsdDecodeBudget,
) -> Result<Vec<PsdLayerInput>, ExportError> {
    if layer_info_bytes.is_empty() {
        return Ok(Vec::new());
    }
    let mut r = PsdReader::new(layer_info_bytes);
    let raw_layer_count = r.read_i16_be()?;
    let layer_count = raw_layer_count.unsigned_abs() as usize;
    if layer_count == 0 {
        return Ok(Vec::new());
    }
    if layer_count > MAX_PSD_LAYERS {
        return Err(ExportError::Container(format!(
            "PSD layer count {layer_count} exceeds maximum supported limit ({MAX_PSD_LAYERS})"
        )));
    }
    // Each Layer Record is at least 34 bytes (16 rect + 2 ch_count + 8 blend + 4 flags + 4 extra).
    if r.remaining() < layer_count.saturating_mul(34) {
        return Err(ExportError::Container(format!(
            "PSD layer count {layer_count} exceeds Layer Info payload size"
        )));
    }

    let mut records = Vec::with_capacity(layer_count);
    for _ in 0..layer_count {
        let top = r.read_i32_be()?;
        let left = r.read_i32_be()?;
        let bottom = r.read_i32_be()?;
        let right = r.read_i32_be()?;

        let channel_count = r.read_u16_be()? as usize;
        if r.remaining() < channel_count.saturating_mul(6) {
            return Err(ExportError::Container(format!(
                "PSD layer channel count {channel_count} exceeds remaining Layer Info data"
            )));
        }
        let mut channels = Vec::with_capacity(channel_count);
        for _ in 0..channel_count {
            let ch_id = r.read_i16_be()?;
            let ch_len = r.read_u32_be()? as usize;
            channels.push((ch_id, ch_len));
        }

        let blend_sig = r.read_array::<4>()?;
        if &blend_sig != b"8BIM" {
            return Err(ExportError::Container(
                "invalid PSD layer blend mode signature (expected \"8BIM\")".to_owned(),
            ));
        }
        let blend_mode_key = r.read_array::<4>()?;
        let opacity = r.read_u8()?;
        let clipping = r.read_u8()? != 0;
        let flags = r.read_u8()?;
        let _filler = r.read_u8()?;
        let visible = (flags & 0x02) == 0;

        let extra_len = r.read_u32_be()? as usize;
        let extra_bytes = r.read_bytes(extra_len)?;
        let (name, mask_info, fill_opacity) = parse_layer_extra_data(extra_bytes)?;

        records.push(ParsedLayerRecord {
            top,
            left,
            bottom,
            right,
            channels,
            blend_mode_key,
            opacity,
            fill_opacity,
            clipping,
            visible,
            name,
            mask_info,
        });
    }

    let canvas_w_usize = canvas_w as usize;
    let canvas_h_usize = canvas_h as usize;
    let pixel_count = canvas_w_usize
        .checked_mul(canvas_h_usize)
        .ok_or_else(|| ExportError::Container("PSD canvas pixel count overflow".to_owned()))?;
    let rgba_bytes = pixel_count
        .checked_mul(4)
        .ok_or_else(|| ExportError::Container("PSD canvas RGBA buffer size overflow".to_owned()))?;

    // Validate every layer's bounding rectangles and reserve total decoded pixel budget
    // BEFORE allocating any layer pixel or mask buffers.
    for rec in &records {
        let _ = rect_dimensions(rec.top, rec.left, rec.bottom, rec.right, pixel_count)?;
        budget.reserve(rgba_bytes, "layer RGBA8 buffer")?;
        if rec.channels.iter().any(|&(id, _)| id == -2) {
            let (m_top, m_left, m_bottom, m_right) = if let Some(mi) = &rec.mask_info {
                (mi.top, mi.left, mi.bottom, mi.right)
            } else {
                (rec.top, rec.left, rec.bottom, rec.right)
            };
            let _ = rect_dimensions(m_top, m_left, m_bottom, m_right, pixel_count)?;
            budget.reserve(pixel_count, "layer mask buffer")?;
        }
    }

    let mut layers = Vec::with_capacity(records.len());
    for rec in records {
        let (layer_w, layer_h) =
            rect_dimensions(rec.top, rec.left, rec.bottom, rec.right, pixel_count)?;
        let has_alpha = rec.channels.iter().any(|&(id, _)| id == -1);
        let has_mask_channel = rec.channels.iter().any(|&(id, _)| id == -2);

        let mut rgba8 = vec![0u8; rgba_bytes];
        if !has_alpha {
            // Layers without an explicit alpha channel are opaque within their bounding rect.
            fill_canvas_alpha_rect(
                &mut rgba8, canvas_w, canvas_h, rec.top, rec.left, rec.bottom, rec.right, 255,
            );
        }

        let (mut mask_r8, mask_rect, mask_inverted) = if has_mask_channel {
            if let Some(mi) = &rec.mask_info {
                (
                    Some(vec![mi.default_color; pixel_count]),
                    (mi.top, mi.left, mi.bottom, mi.right),
                    mi.inverted,
                )
            } else {
                (
                    Some(vec![255u8; pixel_count]),
                    (rec.top, rec.left, rec.bottom, rec.right),
                    false,
                )
            }
        } else {
            (None, (0, 0, 0, 0), false)
        };

        for &(ch_id, ch_len) in &rec.channels {
            let ch_bytes = r.read_bytes(ch_len)?;
            match ch_id {
                -1..=2 => {
                    let plane = decode_single_channel_plane(ch_bytes, layer_w, layer_h, depth)?;
                    let rgba_channel = match ch_id {
                        -1 => 3usize,
                        0 => 0usize,
                        1 => 1usize,
                        2 => 2usize,
                        _ => unreachable!(),
                    };
                    blit_channel_to_rgba(
                        &plane,
                        layer_w,
                        rec.top,
                        rec.left,
                        rec.bottom,
                        rec.right,
                        &mut rgba8,
                        canvas_w,
                        canvas_h,
                        rgba_channel,
                    );
                }
                -2 => {
                    let (m_top, m_left, m_bottom, m_right) = mask_rect;
                    let (mask_w, mask_h) =
                        rect_dimensions(m_top, m_left, m_bottom, m_right, pixel_count)?;
                    let plane = decode_single_channel_plane(ch_bytes, mask_w, mask_h, depth)?;
                    if let Some(dst_mask) = mask_r8.as_mut() {
                        blit_channel_to_mask(
                            &plane, mask_w, m_top, m_left, m_bottom, m_right, dst_mask, canvas_w,
                            canvas_h,
                        );
                    }
                }
                _ => {
                    // Ignore additional channels (e.g. real user+vector mask -3 or spot channels).
                }
            }
        }

        layers.push(PsdLayerInput {
            name: rec.name,
            visible: rec.visible,
            opacity: rec.opacity,
            fill_opacity: rec.fill_opacity,
            clipping: rec.clipping,
            blend_mode_key: rec.blend_mode_key,
            rgba8,
            mask_r8,
            mask_inverted,
        });
    }

    Ok(layers)
}

fn parse_layer_extra_data(
    extra_bytes: &[u8],
) -> Result<(String, Option<ParsedLayerMaskInfo>, u8), ExportError> {
    let mut er = PsdReader::new(extra_bytes);

    // 1. Layer Mask Data.
    let mask_data_len = er.read_u32_be()? as usize;
    let mask_bytes = er.read_bytes(mask_data_len)?;
    let mask_info = if mask_data_len >= 20 {
        let mut mr = PsdReader::new(mask_bytes);
        let top = mr.read_i32_be()?;
        let left = mr.read_i32_be()?;
        let bottom = mr.read_i32_be()?;
        let right = mr.read_i32_be()?;
        let default_color = mr.read_u8()?;
        let mask_flags = mr.read_u8()?;
        Some(ParsedLayerMaskInfo {
            top,
            left,
            bottom,
            right,
            default_color,
            inverted: (mask_flags & 0x04) != 0,
        })
    } else {
        None
    };

    // 2. Layer Blending Ranges Data (skip).
    let blending_ranges_len = er.read_u32_be()? as usize;
    er.skip(blending_ranges_len)?;

    // 3. Layer Name: Pascal string padded to a multiple of 4 bytes (including length byte).
    let pascal_len = er.read_u8()? as usize;
    let pascal_bytes = er.read_bytes(pascal_len)?;
    let pascal_name = String::from_utf8_lossy(pascal_bytes).into_owned();
    let pascal_pad = (4 - ((1 + pascal_len) % 4)) % 4;
    er.skip(pascal_pad)?;

    // 4. Additional Layer Information blocks: parse `luni` (UTF-16BE Unicode name) and
    //    `iOpa` (fill opacity, defaulting to 255 when absent).
    let mut unicode_name: Option<String> = None;
    let mut fill_opacity: u8 = 255;
    while er.remaining() >= 12 {
        let sig = er.read_array::<4>()?;
        if &sig != b"8BIM" && &sig != b"8B64" {
            break;
        }
        let key = er.read_array::<4>()?;
        let block_len = er.read_u32_be()? as usize;
        let block_data = er.read_bytes(block_len)?;
        if &key == b"luni" && block_data.len() >= 4 {
            let unit_count =
                u32::from_be_bytes([block_data[0], block_data[1], block_data[2], block_data[3]])
                    as usize;
            let byte_end = unit_count
                .checked_mul(2)
                .and_then(|n| n.checked_add(4))
                .ok_or_else(|| {
                    ExportError::Container("PSD `luni` Unicode name length overflow".to_owned())
                })?;
            if byte_end > block_data.len() {
                return Err(ExportError::Container(
                    "PSD `luni` Unicode name truncated".to_owned(),
                ));
            }
            let mut units = Vec::with_capacity(unit_count);
            for pair in block_data[4..byte_end].as_chunks::<2>().0 {
                units.push(u16::from_be_bytes(*pair));
            }
            let decoded = String::from_utf16_lossy(&units);
            unicode_name = Some(decoded.trim_end_matches('\0').to_owned());
        } else if &key == b"iOpa" && !block_data.is_empty() {
            fill_opacity = block_data[0];
        }
        skip_tagged_block_padding(&mut er, block_len)?;
    }

    Ok((unicode_name.unwrap_or(pascal_name), mask_info, fill_opacity))
}

fn rect_dimensions(
    top: i32,
    left: i32,
    bottom: i32,
    right: i32,
    canvas_pixels: usize,
) -> Result<(usize, usize), ExportError> {
    let h = i64::from(bottom) - i64::from(top);
    let w = i64::from(right) - i64::from(left);
    if w <= 0 || h <= 0 {
        return Ok((0, 0));
    }
    let max_dim = i64::from(PSD_V1_MAX_DIMENSION) * 4;
    if w > max_dim || h > max_dim {
        return Err(ExportError::Container(format!(
            "PSD layer rectangle dimensions {w}x{h} exceed safe maximum"
        )));
    }
    let rw = usize::try_from(w)
        .map_err(|_| ExportError::Container(format!("PSD layer rectangle width {w} overflow")))?;
    let rh = usize::try_from(h)
        .map_err(|_| ExportError::Container(format!("PSD layer rectangle height {h} overflow")))?;
    let rect_pixels = rw.checked_mul(rh).ok_or_else(|| {
        ExportError::Container(format!(
            "PSD layer rectangle pixel count {rw}x{rh} overflow"
        ))
    })?;
    let max_rect_pixels = canvas_pixels
        .saturating_mul(4)
        .clamp(16_777_216, MAX_PSD_TOTAL_DECODED_BYTES / 4);
    if rect_pixels > max_rect_pixels {
        return Err(ExportError::Container(format!(
            "PSD layer rectangle {rw}x{rh} ({rect_pixels} pixels) exceeds safe maximum ({max_rect_pixels} pixels)"
        )));
    }
    Ok((rw, rh))
}

fn decode_single_channel_plane(
    ch_bytes: &[u8],
    width: usize,
    height: usize,
    depth: u16,
) -> Result<Vec<u8>, ExportError> {
    if ch_bytes.len() < 2 {
        return Err(ExportError::Container(
            "PSD channel image data truncated before compression header".to_owned(),
        ));
    }
    if width == 0 || height == 0 {
        return Ok(Vec::new());
    }

    let compression = u16::from_be_bytes([ch_bytes[0], ch_bytes[1]]);
    let payload = &ch_bytes[2..];
    let bytes_per_sample = if depth == 16 { 2usize } else { 1usize };
    let plane_pixels = width
        .checked_mul(height)
        .ok_or_else(|| ExportError::Container("PSD channel pixel count overflow".to_owned()))?;
    if plane_pixels > MAX_PSD_TOTAL_DECODED_BYTES / 4 {
        return Err(ExportError::Container(format!(
            "PSD channel plane pixel count {plane_pixels} exceeds safe maximum"
        )));
    }
    let row_bytes = width
        .checked_mul(bytes_per_sample)
        .ok_or_else(|| ExportError::Container("PSD channel row byte size overflow".to_owned()))?;
    let expected_raw_bytes = height
        .checked_mul(row_bytes)
        .ok_or_else(|| ExportError::Container("PSD channel byte size overflow".to_owned()))?;

    match compression {
        PSD_COMPRESSION_RAW => {
            if payload.len() < expected_raw_bytes {
                return Err(ExportError::Container(format!(
                    "PSD Raw channel truncated: expected at least {expected_raw_bytes} bytes, got {}",
                    payload.len()
                )));
            }
            if depth == 8 {
                Ok(payload[..expected_raw_bytes].to_vec())
            } else {
                let mut out = Vec::with_capacity(plane_pixels);
                for pair in payload[..expected_raw_bytes].as_chunks::<2>().0 {
                    out.push(pair[0]); // Big-endian u16 >> 8
                }
                Ok(out)
            }
        }
        PSD_COMPRESSION_RLE => {
            let table_bytes = height.checked_mul(2).ok_or_else(|| {
                ExportError::Container("PSD PackBits row table size overflow".to_owned())
            })?;
            if payload.len() < table_bytes {
                return Err(ExportError::Container(
                    "PSD PackBits channel truncated in row length table".to_owned(),
                ));
            }
            let mut check_offset = table_bytes;
            for len_pair in payload[..table_bytes].as_chunks::<2>().0 {
                let comp_len = u16::from_be_bytes(*len_pair) as usize;
                check_offset = check_offset.checked_add(comp_len).ok_or_else(|| {
                    ExportError::Container("PSD PackBits channel offset overflow".to_owned())
                })?;
                if check_offset > payload.len() {
                    return Err(ExportError::Container(
                        "PSD PackBits channel truncated in compressed scanline".to_owned(),
                    ));
                }
            }
            let mut out = Vec::with_capacity(plane_pixels);
            let mut row_buf = Vec::with_capacity(row_bytes);
            let mut offset = table_bytes;
            for len_pair in payload[..table_bytes].as_chunks::<2>().0 {
                let comp_len = u16::from_be_bytes(*len_pair) as usize;
                let end = offset + comp_len;
                let comp_row = &payload[offset..end];
                offset = end;
                decode_packbits_row(comp_row, row_bytes, &mut row_buf)?;
                if depth == 8 {
                    out.extend_from_slice(&row_buf);
                } else {
                    for pair in row_buf.as_chunks::<2>().0 {
                        out.push(pair[0]); // Big-endian u16 >> 8
                    }
                }
            }
            Ok(out)
        }
        other => Err(ExportError::Container(format!(
            "unsupported PSD channel compression method {other}"
        ))),
    }
}

fn decode_packbits_row(
    compressed: &[u8],
    expected_len: usize,
    dst: &mut Vec<u8>,
) -> Result<(), ExportError> {
    dst.clear();
    let mut i = 0usize;
    while i < compressed.len() {
        let header = compressed[i] as i8;
        i += 1;
        if header >= 0 {
            let count = (header as usize) + 1;
            let end = i.checked_add(count).ok_or_else(|| {
                ExportError::Container("PSD PackBits literal run overflow".to_owned())
            })?;
            if end > compressed.len() {
                return Err(ExportError::Container(
                    "PSD PackBits literal run exceeds row data".to_owned(),
                ));
            }
            let new_len = dst.len().checked_add(count).ok_or_else(|| {
                ExportError::Container("PSD PackBits output length overflow".to_owned())
            })?;
            if new_len > expected_len {
                return Err(ExportError::Container(
                    "PSD PackBits literal run exceeds row width".to_owned(),
                ));
            }
            dst.extend_from_slice(&compressed[i..end]);
            i = end;
        } else if header != -128 {
            let count = (1 - i16::from(header)) as usize;
            if i >= compressed.len() {
                return Err(ExportError::Container(
                    "PSD PackBits repeat run truncated".to_owned(),
                ));
            }
            let value = compressed[i];
            i += 1;
            let new_len = dst.len().checked_add(count).ok_or_else(|| {
                ExportError::Container("PSD PackBits output length overflow".to_owned())
            })?;
            if new_len > expected_len {
                return Err(ExportError::Container(
                    "PSD PackBits repeat run exceeds row width".to_owned(),
                ));
            }
            dst.resize(new_len, value);
        }
        // header == -128 (0x80) is a PackBits no-op.
    }
    if dst.len() != expected_len {
        return Err(ExportError::Container(format!(
            "PSD PackBits decoded row length {} does not match expected {expected_len}",
            dst.len()
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn fill_canvas_alpha_rect(
    rgba8: &mut [u8],
    canvas_w: u32,
    canvas_h: u32,
    top: i32,
    left: i32,
    bottom: i32,
    right: i32,
    alpha: u8,
) {
    let cw = i64::from(canvas_w);
    let ch = i64::from(canvas_h);
    let y0 = i64::from(top).clamp(0, ch);
    let y1 = i64::from(bottom).clamp(0, ch);
    let x0 = i64::from(left).clamp(0, cw);
    let x1 = i64::from(right).clamp(0, cw);
    if y0 >= y1 || x0 >= x1 {
        return;
    }
    let cw_usize = canvas_w as usize;
    for y in y0..y1 {
        let row_base = (y as usize) * cw_usize;
        for x in x0..x1 {
            rgba8[(row_base + x as usize) * 4 + 3] = alpha;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn blit_channel_to_rgba(
    plane: &[u8],
    src_w: usize,
    top: i32,
    left: i32,
    bottom: i32,
    right: i32,
    dst_rgba8: &mut [u8],
    canvas_w: u32,
    canvas_h: u32,
    rgba_channel: usize,
) {
    if plane.is_empty() || src_w == 0 {
        return;
    }
    let cw = i64::from(canvas_w);
    let ch = i64::from(canvas_h);
    let top_i64 = i64::from(top);
    let left_i64 = i64::from(left);
    let y0 = top_i64.clamp(0, ch);
    let y1 = i64::from(bottom).clamp(0, ch);
    let x0 = left_i64.clamp(0, cw);
    let x1 = i64::from(right).clamp(0, cw);
    if y0 >= y1 || x0 >= x1 {
        return;
    }
    let cw_usize = canvas_w as usize;
    for y in y0..y1 {
        let src_row = ((y - top_i64) as usize) * src_w;
        let dst_row = (y as usize) * cw_usize;
        for x in x0..x1 {
            let src_x = (x - left_i64) as usize;
            let dst_x = x as usize;
            dst_rgba8[(dst_row + dst_x) * 4 + rgba_channel] = plane[src_row + src_x];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn blit_channel_to_mask(
    plane: &[u8],
    src_w: usize,
    top: i32,
    left: i32,
    bottom: i32,
    right: i32,
    dst_mask: &mut [u8],
    canvas_w: u32,
    canvas_h: u32,
) {
    if plane.is_empty() || src_w == 0 {
        return;
    }
    let cw = i64::from(canvas_w);
    let ch = i64::from(canvas_h);
    let top_i64 = i64::from(top);
    let left_i64 = i64::from(left);
    let y0 = top_i64.clamp(0, ch);
    let y1 = i64::from(bottom).clamp(0, ch);
    let x0 = left_i64.clamp(0, cw);
    let x1 = i64::from(right).clamp(0, cw);
    if y0 >= y1 || x0 >= x1 {
        return;
    }
    let cw_usize = canvas_w as usize;
    for y in y0..y1 {
        let src_row = ((y - top_i64) as usize) * src_w;
        let dst_row = (y as usize) * cw_usize;
        for x in x0..x1 {
            let src_x = (x - left_i64) as usize;
            let dst_x = x as usize;
            dst_mask[dst_row + dst_x] = plane[src_row + src_x];
        }
    }
}

fn parse_merged_image_data(
    r: &mut PsdReader<'_>,
    width: u32,
    height: u32,
    header_channels: u16,
    depth: u16,
) -> Result<Vec<u8>, ExportError> {
    let w = width as usize;
    let h = height as usize;
    let pixel_count = w * h;
    let bytes_per_sample = if depth == 16 { 2usize } else { 1usize };
    let row_bytes = w
        .checked_mul(bytes_per_sample)
        .ok_or_else(|| ExportError::Container("PSD merged row byte size overflow".to_owned()))?;
    let plane_bytes = h
        .checked_mul(row_bytes)
        .ok_or_else(|| ExportError::Container("PSD merged plane byte size overflow".to_owned()))?;

    let compression = r.read_u16_be()?;

    match compression {
        PSD_COMPRESSION_RAW => {
            let required_bytes = plane_bytes.checked_mul(3).ok_or_else(|| {
                ExportError::Container("PSD merged RGB payload size overflow".to_owned())
            })?;
            if r.remaining() < required_bytes {
                return Err(ExportError::Container(format!(
                    "PSD merged Raw image data truncated: needed {required_bytes} bytes, {} remaining",
                    r.remaining()
                )));
            }
            let mut merged_rgb8 = vec![0u8; pixel_count * 3];
            for ch in 0..3usize {
                let plane = r.read_bytes(plane_bytes)?;
                if depth == 8 {
                    for (px_idx, &sample) in plane.iter().enumerate() {
                        merged_rgb8[px_idx * 3 + ch] = sample;
                    }
                } else {
                    for (px_idx, pair) in plane.as_chunks::<2>().0.iter().enumerate() {
                        merged_rgb8[px_idx * 3 + ch] = pair[0]; // Big-endian u16 >> 8
                    }
                }
            }
            Ok(merged_rgb8)
        }
        PSD_COMPRESSION_RLE => {
            let total_rows = (header_channels as usize).checked_mul(h).ok_or_else(|| {
                ExportError::Container("PSD merged RLE row table count overflow".to_owned())
            })?;
            let table_bytes = total_rows.checked_mul(2).ok_or_else(|| {
                ExportError::Container("PSD merged RLE row table byte size overflow".to_owned())
            })?;
            let table_slice = r.read_bytes(table_bytes)?;
            let mut row_counts = Vec::with_capacity(total_rows);
            let mut rgb_comp_bytes = 0usize;
            for (idx, pair) in table_slice.as_chunks::<2>().0.iter().enumerate() {
                let comp_len = u16::from_be_bytes(*pair) as usize;
                if idx < 3 * h {
                    rgb_comp_bytes = rgb_comp_bytes.checked_add(comp_len).ok_or_else(|| {
                        ExportError::Container("PSD merged RLE byte length overflow".to_owned())
                    })?;
                }
                row_counts.push(comp_len);
            }
            if r.remaining() < rgb_comp_bytes {
                return Err(ExportError::Container(format!(
                    "PSD merged RLE image data truncated: needed {rgb_comp_bytes} bytes, {} remaining",
                    r.remaining()
                )));
            }

            let mut merged_rgb8 = vec![0u8; pixel_count * 3];
            let mut row_buf = Vec::with_capacity(row_bytes);
            for ch in 0..3usize {
                for y in 0..h {
                    let comp_len = row_counts[ch * h + y];
                    let comp_row = r.read_bytes(comp_len)?;
                    decode_packbits_row(comp_row, row_bytes, &mut row_buf)?;
                    let dst_row_base = y * w;
                    if depth == 8 {
                        for (x, &sample) in row_buf.iter().enumerate() {
                            merged_rgb8[(dst_row_base + x) * 3 + ch] = sample;
                        }
                    } else {
                        for (x, pair) in row_buf.as_chunks::<2>().0.iter().enumerate() {
                            merged_rgb8[(dst_row_base + x) * 3 + ch] = pair[0]; // Big-endian u16 >> 8
                        }
                    }
                }
            }
            Ok(merged_rgb8)
        }
        other => Err(ExportError::Container(format!(
            "unsupported PSD merged image compression method {other}"
        ))),
    }
}

/// Truncates `s` to at most `max_bytes` bytes without splitting a UTF-8 code point.
fn truncate_utf8_max_bytes(s: &str, max_bytes: usize) -> &[u8] {
    let bytes = s.as_bytes();
    if bytes.len() <= max_bytes {
        return bytes;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &bytes[..end]
}

/// Appends one Adobe Photoshop `8BIM` Image Resource Block with an empty Pascal name
/// (`[0, 0]`) and word-aligned (even) resource payload.
fn append_image_resource_block(
    dst: &mut Vec<u8>,
    resource_id: u16,
    data: &[u8],
) -> Result<(), ExportError> {
    let data_len = u32::try_from(data.len()).map_err(|_| {
        ExportError::Container(format!(
            "PSD resource 0x{resource_id:04X} exceeds 4 GiB limit"
        ))
    })?;
    dst.extend_from_slice(b"8BIM");
    dst.extend_from_slice(&resource_id.to_be_bytes());
    // Empty Pascal string padded to even length: length 0 + 1 pad byte.
    dst.extend_from_slice(&[0u8, 0u8]);
    dst.extend_from_slice(&data_len.to_be_bytes());
    dst.extend_from_slice(data);
    if !data.len().is_multiple_of(2) {
        dst.push(0);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rawr_color::OutputColorSpace;

    #[test]
    fn psd16_header_8bim_icc_xmp_and_planar_payload_are_exact() {
        let (w, h) = (5u32, 3u32);
        let mut rgb16 = Vec::with_capacity((w * h * 3) as usize);
        for i in 0..(w * h) {
            rgb16.push((i * 1000 + 1) as u16); // R
            rgb16.push((i * 1000 + 2) as u16); // G
            rgb16.push((i * 1000 + 3) as u16); // B
        }

        let icc = OutputColorSpace::ProPhotoRgb.encode_icc_bytes().unwrap();
        // Deliberately use an odd-length XMP payload to test word-alignment padding!
        let xmp = b"<?xpacket begin=\"\"?>abc".to_vec();
        assert_eq!(xmp.len() % 2, 1);

        let psd = encode_psd_rgb16(w, h, &rgb16, Some(&icc), Some(&xmp))
            .expect("PSD16 encoding should succeed");

        // Verify 26-byte header.
        assert_eq!(&psd[0..4], b"8BPS");
        assert_eq!(u16::from_be_bytes(psd[4..6].try_into().unwrap()), 1);
        assert_eq!(&psd[6..12], &[0u8; 6]);
        assert_eq!(u16::from_be_bytes(psd[12..14].try_into().unwrap()), 3);
        assert_eq!(u32::from_be_bytes(psd[14..18].try_into().unwrap()), h);
        assert_eq!(u32::from_be_bytes(psd[18..22].try_into().unwrap()), w);
        assert_eq!(u16::from_be_bytes(psd[22..24].try_into().unwrap()), 16);
        assert_eq!(u16::from_be_bytes(psd[24..26].try_into().unwrap()), 3);

        // Color Mode Data length = 0.
        assert_eq!(u32::from_be_bytes(psd[26..30].try_into().unwrap()), 0);

        // Image Resources Section.
        let res_len = u32::from_be_bytes(psd[30..34].try_into().unwrap()) as usize;
        let res_start = 34usize;
        let res_end = res_start + res_len;
        let mut cursor = res_start;
        let mut parsed_icc = None;
        let mut parsed_xmp = None;

        while cursor < res_end {
            assert_eq!(&psd[cursor..cursor + 4], b"8BIM");
            let id = u16::from_be_bytes(psd[cursor + 4..cursor + 6].try_into().unwrap());
            assert_eq!(&psd[cursor + 6..cursor + 8], &[0, 0]);
            let data_len =
                u32::from_be_bytes(psd[cursor + 8..cursor + 12].try_into().unwrap()) as usize;
            let data = &psd[cursor + 12..cursor + 12 + data_len];
            match id {
                PSD_RESOURCE_ICC_PROFILE => parsed_icc = Some(data.to_vec()),
                PSD_RESOURCE_XMP_METADATA => parsed_xmp = Some(data.to_vec()),
                other => panic!("unexpected resource id 0x{other:04X}"),
            }
            let padded_len = data_len + (data_len % 2);
            cursor += 12 + padded_len;
        }
        assert_eq!(cursor, res_end);
        assert_eq!(parsed_icc.as_deref(), Some(icc.as_slice()));
        assert_eq!(parsed_xmp.as_deref(), Some(xmp.as_slice()));

        // Layer and Mask Information Section length = 0.
        assert_eq!(
            u32::from_be_bytes(psd[res_end..res_end + 4].try_into().unwrap()),
            0
        );

        // Image Data Section: compression = 0 (Raw), then planar R, G, B in u16 BE.
        let img_start = res_end + 4;
        assert_eq!(
            u16::from_be_bytes(psd[img_start..img_start + 2].try_into().unwrap()),
            0
        );
        let payload = &psd[img_start + 2..];
        let pixel_count = (w * h) as usize;
        assert_eq!(payload.len(), pixel_count * 3 * 2);

        for ch in 0..3usize {
            for i in 0..pixel_count {
                let off = (ch * pixel_count + i) * 2;
                let sample = u16::from_be_bytes([payload[off], payload[off + 1]]);
                assert_eq!(sample, rgb16[i * 3 + ch]);
            }
        }
    }

    #[test]
    fn psd16_rejects_invalid_buffer_and_oversized_dimensions() {
        assert!(matches!(
            encode_psd_rgb16(4, 4, &[0u16; 10], None, None),
            Err(ExportError::InvalidBuffer { .. })
        ));
        assert!(matches!(
            encode_psd_rgb16(0, 4, &[], None, None),
            Err(ExportError::InvalidBuffer { .. })
        ));
    }

    #[test]
    fn encode_psd_multilayer_writes_valid_8bps_layers_masks_and_merged_preview() {
        // Odd pixel count (5x3 = 15) + 1 masked layer forces Layer Info payload to be odd
        // before even-byte rounding, exercising the PSD spec's 2-byte Layer Info padding.
        let (w, h) = (5u32, 3u32);
        let pixel_count = (w * h) as usize;

        let make_rgba = |seed: u8| -> Vec<u8> {
            let mut buf = Vec::with_capacity(pixel_count * 4);
            for i in 0..pixel_count {
                let idx = i as u8;
                buf.push(seed.wrapping_add(idx.wrapping_mul(3)));
                buf.push(seed.wrapping_add(idx.wrapping_mul(5)).wrapping_add(1));
                buf.push(seed.wrapping_add(idx.wrapping_mul(7)).wrapping_add(2));
                buf.push(200u8.wrapping_add(idx));
            }
            buf
        };

        let mask_bytes: Vec<u8> = (0..pixel_count)
            .map(|i| (i as u8).wrapping_mul(17).wrapping_add(9))
            .collect();

        // Non-ASCII + >255-byte name to verify both Pascal truncation/4-byte padding and
        // lossless UTF-16BE `luni` round-trip.
        let long_unicode_name = format!("Éclairage ☀️ — {}", "日本語レイヤー_".repeat(14));
        assert!(long_unicode_name.len() > 255);

        let layers = vec![
            PsdLayerInput {
                name: "Base".to_owned(),
                visible: true,
                opacity: 255,
                fill_opacity: 255,
                clipping: false,
                blend_mode_key: *b"norm",
                rgba8: make_rgba(10),
                mask_r8: None,
                mask_inverted: false,
            },
            PsdLayerInput {
                name: "Shadow Multiply".to_owned(),
                visible: false,
                opacity: 180,
                fill_opacity: 255,
                clipping: false,
                blend_mode_key: *b"mul ",
                rgba8: make_rgba(70),
                mask_r8: Some(mask_bytes.clone()),
                mask_inverted: true,
            },
            PsdLayerInput {
                name: long_unicode_name.clone(),
                visible: true,
                opacity: 215,
                fill_opacity: 255,
                clipping: false,
                blend_mode_key: *b"scrn",
                rgba8: make_rgba(140),
                mask_r8: None,
                mask_inverted: false,
            },
        ];

        let mut merged_rgb8 = Vec::with_capacity(pixel_count * 3);
        for i in 0..pixel_count {
            let idx = i as u8;
            merged_rgb8.push(idx.wrapping_mul(11).wrapping_add(1));
            merged_rgb8.push(idx.wrapping_mul(13).wrapping_add(2));
            merged_rgb8.push(idx.wrapping_mul(19).wrapping_add(3));
        }

        let icc = OutputColorSpace::Srgb.encode_icc_bytes().unwrap();
        let psd = encode_psd_multilayer_rgba8(w, h, &layers, &merged_rgb8, Some(&icc), None)
            .expect("multi-layer PSD encoding should succeed");

        let read_u16 = |data: &[u8], off: &mut usize| -> u16 {
            let v = u16::from_be_bytes(data[*off..*off + 2].try_into().unwrap());
            *off += 2;
            v
        };
        let read_i16 = |data: &[u8], off: &mut usize| -> i16 {
            let v = i16::from_be_bytes(data[*off..*off + 2].try_into().unwrap());
            *off += 2;
            v
        };
        let read_u32 = |data: &[u8], off: &mut usize| -> u32 {
            let v = u32::from_be_bytes(data[*off..*off + 4].try_into().unwrap());
            *off += 4;
            v
        };
        let read_i32 = |data: &[u8], off: &mut usize| -> i32 {
            let v = i32::from_be_bytes(data[*off..*off + 4].try_into().unwrap());
            *off += 4;
            v
        };

        // 1. Verify 26-byte File Header.
        let mut cursor = 0usize;
        assert_eq!(&psd[cursor..cursor + 4], b"8BPS");
        cursor += 4;
        assert_eq!(read_u16(&psd, &mut cursor), 1); // Version 1
        assert_eq!(&psd[cursor..cursor + 6], &[0u8; 6]); // Reserved
        cursor += 6;
        assert_eq!(read_u16(&psd, &mut cursor), 3); // Channels: RGB
        assert_eq!(read_u32(&psd, &mut cursor), h); // Height
        assert_eq!(read_u32(&psd, &mut cursor), w); // Width
        assert_eq!(read_u16(&psd, &mut cursor), 8); // Depth: 8-bit
        assert_eq!(read_u16(&psd, &mut cursor), 3); // Color mode: RGB
        assert_eq!(cursor, 26);

        // 2. Color Mode Data Section (length = 0).
        assert_eq!(read_u32(&psd, &mut cursor), 0);

        // 3. Image Resources Section (verify ICC profile 0x040F).
        let res_len = read_u32(&psd, &mut cursor) as usize;
        let res_end = cursor + res_len;
        let mut parsed_icc = None;
        while cursor < res_end {
            assert_eq!(&psd[cursor..cursor + 4], b"8BIM");
            cursor += 4;
            let id = read_u16(&psd, &mut cursor);
            assert_eq!(&psd[cursor..cursor + 2], &[0u8, 0u8]);
            cursor += 2;
            let data_len = read_u32(&psd, &mut cursor) as usize;
            let data = &psd[cursor..cursor + data_len];
            if id == PSD_RESOURCE_ICC_PROFILE {
                parsed_icc = Some(data.to_vec());
            } else {
                panic!("unexpected resource id 0x{id:04X}");
            }
            cursor += data_len + (data_len % 2);
        }
        assert_eq!(cursor, res_end);
        assert_eq!(parsed_icc.as_deref(), Some(icc.as_slice()));

        // 4. Layer and Mask Information Section.
        let lam_len = read_u32(&psd, &mut cursor) as usize;
        let lam_end = cursor + lam_len;

        let layer_info_len = read_u32(&psd, &mut cursor) as usize;
        assert_eq!(layer_info_len % 2, 0, "Layer Info length must be even");
        let layer_info_end = cursor + layer_info_len;

        let layer_count = read_i16(&psd, &mut cursor);
        assert_eq!(layer_count, 3);

        let mut parsed_layer_channels: Vec<Vec<(i16, usize)>> = Vec::with_capacity(3);
        for (idx, expected) in layers.iter().enumerate() {
            // Rect: top=0, left=0, bottom=h, right=w.
            assert_eq!(read_i32(&psd, &mut cursor), 0);
            assert_eq!(read_i32(&psd, &mut cursor), 0);
            assert_eq!(read_i32(&psd, &mut cursor), h as i32);
            assert_eq!(read_i32(&psd, &mut cursor), w as i32);

            let ch_count = read_u16(&psd, &mut cursor) as usize;
            let expected_ch_ids: Vec<i16> = if expected.mask_r8.is_some() {
                vec![-1, 0, 1, 2, -2]
            } else {
                vec![-1, 0, 1, 2]
            };
            assert_eq!(ch_count, expected_ch_ids.len());

            let mut ch_meta = Vec::with_capacity(ch_count);
            for expected_id in expected_ch_ids {
                let ch_id = read_i16(&psd, &mut cursor);
                let ch_len = read_u32(&psd, &mut cursor) as usize;
                assert_eq!(ch_id, expected_id);
                assert_eq!(ch_len, 2 + pixel_count);
                ch_meta.push((ch_id, ch_len));
            }
            parsed_layer_channels.push(ch_meta);

            // Blend mode signature + key.
            assert_eq!(&psd[cursor..cursor + 4], b"8BIM");
            cursor += 4;
            assert_eq!(&psd[cursor..cursor + 4], &expected.blend_mode_key);
            cursor += 4;

            // Opacity, clipping, flags, filler.
            let opacity = psd[cursor];
            let clipping = psd[cursor + 1];
            let flags = psd[cursor + 2];
            let filler = psd[cursor + 3];
            cursor += 4;
            assert_eq!(opacity, expected.opacity);
            assert_eq!(clipping, 0);
            let expected_flags = if expected.visible { 0x00 } else { 0x02 };
            assert_eq!(flags, expected_flags);
            assert_eq!(filler, 0);

            // Extra data field.
            let extra_len = read_u32(&psd, &mut cursor) as usize;
            let extra_end = cursor + extra_len;

            // Layer mask data.
            let mask_record_len = read_u32(&psd, &mut cursor);
            if expected.mask_r8.is_some() {
                assert_eq!(
                    mask_record_len, 20,
                    "layer {idx} mask record must be 20 bytes"
                );
                assert_eq!(read_i32(&psd, &mut cursor), 0);
                assert_eq!(read_i32(&psd, &mut cursor), 0);
                assert_eq!(read_i32(&psd, &mut cursor), h as i32);
                assert_eq!(read_i32(&psd, &mut cursor), w as i32);
                let default_color = psd[cursor];
                let mask_flags = psd[cursor + 1];
                cursor += 2;
                assert!(default_color == 0 || default_color == 255);
                assert_eq!(mask_flags, if expected.mask_inverted { 0x04 } else { 0x00 });
                assert_eq!(read_u16(&psd, &mut cursor), 0);
            } else {
                assert_eq!(mask_record_len, 0);
            }

            // Layer blending ranges data = 0.
            assert_eq!(read_u32(&psd, &mut cursor), 0);

            // Pascal layer name (padded to multiple of 4 bytes including length byte).
            let pascal_start = cursor;
            let pascal_len = psd[cursor] as usize;
            cursor += 1;
            let pascal_bytes = &psd[cursor..cursor + pascal_len];
            let expected_pascal = truncate_utf8_max_bytes(&expected.name, 255);
            assert_eq!(pascal_bytes, expected_pascal);
            cursor += pascal_len;
            let pascal_pad = (4 - ((1 + pascal_len) % 4)) % 4;
            assert_eq!(
                &psd[cursor..cursor + pascal_pad],
                vec![0u8; pascal_pad].as_slice()
            );
            cursor += pascal_pad;
            assert_eq!((cursor - pascal_start) % 4, 0);

            // `8BIM` + `luni` Unicode layer name block.
            assert_eq!(&psd[cursor..cursor + 4], b"8BIM");
            cursor += 4;
            assert_eq!(&psd[cursor..cursor + 4], b"luni");
            cursor += 4;
            let luni_len = read_u32(&psd, &mut cursor) as usize;
            assert_eq!(luni_len % 2, 0);
            let luni_end = cursor + luni_len;
            let utf16_chars = read_u32(&psd, &mut cursor) as usize;
            let mut utf16 = Vec::with_capacity(utf16_chars);
            for _ in 0..utf16_chars {
                utf16.push(read_u16(&psd, &mut cursor));
            }
            let decoded_name = String::from_utf16(&utf16).expect("valid UTF-16BE `luni` name");
            assert_eq!(decoded_name, expected.name);
            assert_eq!(cursor, luni_end);
            assert_eq!(cursor, extra_end);
        }

        // Verify Channel Image Data for every layer and every channel in exact order.
        for (layer, channels) in layers.iter().zip(parsed_layer_channels.iter()) {
            for &(ch_id, ch_len) in channels {
                assert_eq!(ch_len, 2 + pixel_count);
                assert_eq!(read_u16(&psd, &mut cursor), 0); // Raw compression
                let plane = &psd[cursor..cursor + pixel_count];
                cursor += pixel_count;

                let expected_plane: Vec<u8> = match ch_id {
                    -1 => layer
                        .rgba8
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|p| p[3])
                        .collect(),
                    0 => layer
                        .rgba8
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|p| p[0])
                        .collect(),
                    1 => layer
                        .rgba8
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|p| p[1])
                        .collect(),
                    2 => layer
                        .rgba8
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|p| p[2])
                        .collect(),
                    -2 => layer.mask_r8.clone().unwrap(),
                    other => panic!("unexpected channel id {other}"),
                };
                assert_eq!(plane, expected_plane.as_slice());
            }
        }

        // Verify optional 1-byte even-alignment padding at end of Layer Info section.
        let layer_info_pad = layer_info_end - cursor;
        assert_eq!(
            layer_info_pad, 1,
            "odd pixel count with 1 masked layer should require 1 byte of Layer Info padding"
        );
        assert_eq!(psd[cursor], 0);
        cursor = layer_info_end;

        // Global Layer Mask Info = 0.
        assert_eq!(read_u32(&psd, &mut cursor), 0);
        assert_eq!(cursor, lam_end);

        // 5. Merged Image Data Section: compression = 0, then planar R, G, B (8-bit).
        assert_eq!(read_u16(&psd, &mut cursor), 0);
        let merged_payload = &psd[cursor..];
        assert_eq!(merged_payload.len(), pixel_count * 3);
        for ch in 0..3usize {
            for i in 0..pixel_count {
                assert_eq!(
                    merged_payload[ch * pixel_count + i],
                    merged_rgb8[i * 3 + ch]
                );
            }
        }
    }

    #[test]
    fn encode_psd_multilayer_rejects_empty_layers_and_mismatched_buffers() {
        let valid_layer = PsdLayerInput {
            name: "Layer 1".to_owned(),
            visible: true,
            opacity: 255,
            fill_opacity: 255,
            clipping: false,
            blend_mode_key: *b"norm",
            rgba8: vec![0u8; 4 * 4 * 4],
            mask_r8: None,
            mask_inverted: false,
        };
        let valid_merged = vec![0u8; 4 * 4 * 3];

        // Empty layer list.
        assert!(matches!(
            encode_psd_multilayer_rgba8(4, 4, &[], &valid_merged, None, None),
            Err(ExportError::Container(_))
        ));

        // Zero width / height.
        assert!(matches!(
            encode_psd_multilayer_rgba8(0, 4, std::slice::from_ref(&valid_layer), &[], None, None),
            Err(ExportError::InvalidBuffer { .. })
        ));
        assert!(matches!(
            encode_psd_multilayer_rgba8(4, 0, std::slice::from_ref(&valid_layer), &[], None, None),
            Err(ExportError::InvalidBuffer { .. })
        ));

        // Oversized dimensions (> 30,000px PSD v1 limit).
        assert!(matches!(
            encode_psd_multilayer_rgba8(
                30_001,
                1,
                std::slice::from_ref(&valid_layer),
                &valid_merged,
                None,
                None,
            ),
            Err(ExportError::Container(_))
        ));

        // Mismatched merged_rgb8 length.
        assert!(matches!(
            encode_psd_multilayer_rgba8(
                4,
                4,
                std::slice::from_ref(&valid_layer),
                &[0u8; 10],
                None,
                None,
            ),
            Err(ExportError::InvalidBuffer { .. })
        ));

        // Mismatched layer rgba8 length.
        let mut bad_rgba_layer = valid_layer.clone();
        bad_rgba_layer.rgba8 = vec![0u8; 12];
        assert!(matches!(
            encode_psd_multilayer_rgba8(4, 4, &[bad_rgba_layer], &valid_merged, None, None),
            Err(ExportError::InvalidBuffer { .. })
        ));

        // Mismatched layer mask_r8 length.
        let mut bad_mask_layer = valid_layer;
        bad_mask_layer.mask_r8 = Some(vec![255u8; 5]);
        assert!(matches!(
            encode_psd_multilayer_rgba8(4, 4, &[bad_mask_layer], &valid_merged, None, None),
            Err(ExportError::InvalidBuffer { .. })
        ));
    }

    #[test]
    fn decode_psd_multilayer_roundtrips_encoded_layers_masks_and_unicode_names() {
        let (w, h) = (7u32, 5u32);
        let pixel_count = (w * h) as usize;

        let make_rgba = |seed: u8| -> Vec<u8> {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for i in 0..pixel_count {
                let idx = i as u8;
                out.push(seed.wrapping_add(idx.wrapping_mul(5)));
                out.push(seed.wrapping_add(idx.wrapping_mul(11)).wrapping_add(3));
                out.push(seed.wrapping_add(idx.wrapping_mul(17)).wrapping_add(7));
                out.push(180u8.wrapping_add(idx.wrapping_mul(3)));
            }
            out
        };

        let mask_a: Vec<u8> = (0..pixel_count)
            .map(|i| (i as u8).wrapping_mul(13).wrapping_add(5))
            .collect();
        let mask_b: Vec<u8> = (0..pixel_count)
            .map(|i| 255u8.wrapping_sub((i as u8).wrapping_mul(7)))
            .collect();

        let long_unicode_name = format!("Lumière ✨ — {}", "高解像度レイヤー_".repeat(12));
        assert!(long_unicode_name.len() > 255);

        let layers = vec![
            PsdLayerInput {
                name: "Base Photo".to_owned(),
                visible: true,
                opacity: 255,
                fill_opacity: 255,
                clipping: false,
                blend_mode_key: *b"norm",
                rgba8: make_rgba(12),
                mask_r8: None,
                mask_inverted: false,
            },
            PsdLayerInput {
                name: "Ombre 🎨".to_owned(),
                visible: false,
                opacity: 173,
                fill_opacity: 192,
                clipping: true,
                blend_mode_key: *b"mul ",
                rgba8: make_rgba(88),
                mask_r8: Some(mask_a),
                mask_inverted: true,
            },
            PsdLayerInput {
                name: long_unicode_name,
                visible: true,
                opacity: 210,
                fill_opacity: 255,
                clipping: false,
                blend_mode_key: *b"scrn",
                rgba8: make_rgba(165),
                mask_r8: Some(mask_b),
                mask_inverted: false,
            },
        ];

        let mut merged_rgb8 = Vec::with_capacity(pixel_count * 3);
        for i in 0..pixel_count {
            let idx = i as u8;
            merged_rgb8.push(idx.wrapping_mul(9).wrapping_add(2));
            merged_rgb8.push(idx.wrapping_mul(15).wrapping_add(4));
            merged_rgb8.push(idx.wrapping_mul(21).wrapping_add(6));
        }

        let icc = OutputColorSpace::DisplayP3.encode_icc_bytes().unwrap();
        let xmp = b"<?xpacket begin=\"\"?>roundtrip".to_vec();
        let encoded =
            encode_psd_multilayer_rgba8(w, h, &layers, &merged_rgb8, Some(&icc), Some(&xmp))
                .expect("multi-layer PSD encoding should succeed");

        let decoded =
            decode_psd_multilayer_rgba8(&encoded).expect("multi-layer PSD decoding should succeed");
        assert_eq!(decoded.width, w);
        assert_eq!(decoded.height, h);
        assert_eq!(decoded.merged_rgb8, merged_rgb8);
        assert_eq!(decoded.layers, layers);

        // Also exercise disk write + read round-trip via `read_psd_multilayer_rgba8`.
        let temp_path =
            std::env::temp_dir().join(format!("rawr_psd_roundtrip_{}.psd", std::process::id()));
        write_psd_multilayer_rgba8(
            &temp_path,
            w,
            h,
            &layers,
            &merged_rgb8,
            Some(&icc),
            Some(&xmp),
        )
        .expect("PSD disk write should succeed");
        let from_disk =
            read_psd_multilayer_rgba8(&temp_path).expect("PSD disk read should succeed");
        let _ = fs::remove_file(&temp_path);

        assert_eq!(from_disk.width, w);
        assert_eq!(from_disk.height, h);
        assert_eq!(from_disk.merged_rgb8, merged_rgb8);
        assert_eq!(from_disk.layers, layers);
    }

    fn encode_packbits_row_for_test(row: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < row.len() {
            // Look for runs of >= 3 identical bytes to exercise repeat packets.
            let mut run = 1usize;
            while i + run < row.len() && run < 128 && row[i + run] == row[i] {
                run += 1;
            }
            if run >= 3 {
                out.push(((1isize - run as isize) as i8) as u8);
                out.push(row[i]);
                i += run;
            } else {
                let start = i;
                while i < row.len() && (i - start) < 128 {
                    let mut next_run = 1usize;
                    while i + next_run < row.len() && next_run < 3 && row[i + next_run] == row[i] {
                        next_run += 1;
                    }
                    if next_run >= 3 {
                        break;
                    }
                    i += 1;
                }
                let lit_len = i - start;
                out.push((lit_len - 1) as u8);
                out.extend_from_slice(&row[start..i]);
            }
        }
        // Append a PackBits no-op byte (0x80 == -128) to confirm the decoder skips it cleanly.
        out.push(0x80);
        out
    }

    fn encode_rle_channel_for_test(plane: &[u8], width: usize, height: usize) -> Vec<u8> {
        assert_eq!(plane.len(), width * height);
        let mut rows = Vec::with_capacity(height);
        for y in 0..height {
            rows.push(encode_packbits_row_for_test(
                &plane[y * width..(y + 1) * width],
            ));
        }
        let mut out = Vec::new();
        out.extend_from_slice(&PSD_COMPRESSION_RLE.to_be_bytes());
        for row in &rows {
            out.extend_from_slice(&(row.len() as u16).to_be_bytes());
        }
        for row in rows {
            out.extend_from_slice(&row);
        }
        out
    }

    #[test]
    fn decode_psd_multilayer_handles_packbits_rle_and_flat_16bit_psd() {
        // Part A: Synthetic PackBits RLE 8-bit PSD with:
        // - 4 header channels (RGB + extra alpha in merged image data)
        // - negative layer_count (-2)
        // - Layer 0: full-canvas RGB-only (no -1 alpha channel -> opaque alpha = 255)
        // - Layer 1: smaller offset rect [top=1, left=2, bottom=3, right=5] with RGBA + offset
        //   inverted user mask [top=1, left=2, bottom=3, right=4] and default_color = 42
        let (w, h) = (6u32, 4u32);
        let (w_u, h_u) = (w as usize, h as usize);
        let canvas_pixels = w_u * h_u;

        // Layer 0 planes (full 6x4, repeating bytes to exercise PackBits repeat + literal runs).
        let l0_r: Vec<u8> = vec![
            10, 10, 10, 10, 20, 30, // row 0
            40, 41, 42, 42, 42, 42, // row 1
            50, 50, 50, 51, 52, 53, // row 2
            60, 61, 62, 63, 64, 65, // row 3
        ];
        let l0_g: Vec<u8> = (0..canvas_pixels).map(|i| 100 + (i as u8) * 2).collect();
        let l0_b: Vec<u8> = vec![77u8; canvas_pixels];
        let l0_r_rle = encode_rle_channel_for_test(&l0_r, w_u, h_u);
        let l0_g_rle = encode_rle_channel_for_test(&l0_g, w_u, h_u);
        let l0_b_rle = encode_rle_channel_for_test(&l0_b, w_u, h_u);

        // Layer 1 planes: offset 3x2 rect at (top=1, left=2, bottom=3, right=5).
        let (l1_w, l1_h) = (3usize, 2usize);
        let l1_a = vec![200, 200, 200, 128, 192, 255];
        let l1_r = vec![250, 240, 230, 220, 220, 220];
        let l1_g = vec![15, 25, 35, 45, 55, 65];
        let l1_b = vec![90, 90, 90, 90, 91, 92];
        // Mask rect: 2x2 at (top=1, left=2, bottom=3, right=4), default_color=42, inverted=true.
        let l1_mask = vec![11, 22, 33, 44];
        let l1_a_rle = encode_rle_channel_for_test(&l1_a, l1_w, l1_h);
        let l1_r_rle = encode_rle_channel_for_test(&l1_r, l1_w, l1_h);
        let l1_g_rle = encode_rle_channel_for_test(&l1_g, l1_w, l1_h);
        let l1_b_rle = encode_rle_channel_for_test(&l1_b, l1_w, l1_h);
        let l1_m_rle = encode_rle_channel_for_test(&l1_mask, 2, 2);

        let mut layer_info = Vec::new();
        layer_info.extend_from_slice(&(-2i16).to_be_bytes()); // Negative layer count -> 2 layers

        // Record 0: full canvas, 3 channels (0, 1, 2), no mask, Pascal name "Base RLE".
        layer_info.extend_from_slice(&0i32.to_be_bytes());
        layer_info.extend_from_slice(&0i32.to_be_bytes());
        layer_info.extend_from_slice(&(h as i32).to_be_bytes());
        layer_info.extend_from_slice(&(w as i32).to_be_bytes());
        layer_info.extend_from_slice(&3u16.to_be_bytes());
        for &(ch_id, len) in &[
            (0i16, l0_r_rle.len()),
            (1i16, l0_g_rle.len()),
            (2i16, l0_b_rle.len()),
        ] {
            layer_info.extend_from_slice(&ch_id.to_be_bytes());
            layer_info.extend_from_slice(&(len as u32).to_be_bytes());
        }
        layer_info.extend_from_slice(b"8BIMnorm");
        layer_info.extend_from_slice(&[255, 0, 0x00, 0]);
        let mut extra0 = Vec::new();
        extra0.extend_from_slice(&0u32.to_be_bytes()); // mask len = 0
        extra0.extend_from_slice(&0u32.to_be_bytes()); // blending ranges len = 0
        let name0 = b"Base RLE";
        extra0.push(name0.len() as u8);
        extra0.extend_from_slice(name0);
        extra0.resize(extra0.len() + ((4 - ((1 + name0.len()) % 4)) % 4), 0);
        layer_info.extend_from_slice(&(extra0.len() as u32).to_be_bytes());
        layer_info.extend_from_slice(&extra0);

        // Record 1: offset 3x2 layer with mask + `luni` Unicode name "Offset ✦".
        layer_info.extend_from_slice(&1i32.to_be_bytes()); // top
        layer_info.extend_from_slice(&2i32.to_be_bytes()); // left
        layer_info.extend_from_slice(&3i32.to_be_bytes()); // bottom
        layer_info.extend_from_slice(&5i32.to_be_bytes()); // right
        layer_info.extend_from_slice(&5u16.to_be_bytes());
        for &(ch_id, len) in &[
            (-1i16, l1_a_rle.len()),
            (0i16, l1_r_rle.len()),
            (1i16, l1_g_rle.len()),
            (2i16, l1_b_rle.len()),
            (-2i16, l1_m_rle.len()),
        ] {
            layer_info.extend_from_slice(&ch_id.to_be_bytes());
            layer_info.extend_from_slice(&(len as u32).to_be_bytes());
        }
        layer_info.extend_from_slice(b"8BIMover");
        layer_info.extend_from_slice(&[190, 0, 0x02, 0]); // hidden (flags bit 1)
        let mut extra1 = Vec::new();
        // 20-byte mask record: rect (1, 2, 3, 4), default_color=42, flags=0x04 (inverted).
        extra1.extend_from_slice(&20u32.to_be_bytes());
        extra1.extend_from_slice(&1i32.to_be_bytes());
        extra1.extend_from_slice(&2i32.to_be_bytes());
        extra1.extend_from_slice(&3i32.to_be_bytes());
        extra1.extend_from_slice(&4i32.to_be_bytes());
        extra1.push(42u8);
        extra1.push(0x04u8);
        extra1.extend_from_slice(&0u16.to_be_bytes());
        extra1.extend_from_slice(&0u32.to_be_bytes()); // blending ranges len = 0
        let pascal1 = b"Fallback";
        extra1.push(pascal1.len() as u8);
        extra1.extend_from_slice(pascal1);
        extra1.resize(extra1.len() + ((4 - ((1 + pascal1.len()) % 4)) % 4), 0);
        // `8BIM` + `luni` block with UTF-16BE "Offset ✦".
        let uni_name = "Offset ✦";
        let utf16: Vec<u16> = uni_name.encode_utf16().collect();
        let luni_len = (4 + utf16.len() * 2) as u32;
        extra1.extend_from_slice(b"8BIMluni");
        extra1.extend_from_slice(&luni_len.to_be_bytes());
        extra1.extend_from_slice(&(utf16.len() as u32).to_be_bytes());
        for u in utf16 {
            extra1.extend_from_slice(&u.to_be_bytes());
        }
        layer_info.extend_from_slice(&(extra1.len() as u32).to_be_bytes());
        layer_info.extend_from_slice(&extra1);

        // Append Channel Image Data in exact layer/channel order.
        layer_info.extend_from_slice(&l0_r_rle);
        layer_info.extend_from_slice(&l0_g_rle);
        layer_info.extend_from_slice(&l0_b_rle);
        layer_info.extend_from_slice(&l1_a_rle);
        layer_info.extend_from_slice(&l1_r_rle);
        layer_info.extend_from_slice(&l1_g_rle);
        layer_info.extend_from_slice(&l1_b_rle);
        layer_info.extend_from_slice(&l1_m_rle);
        if !layer_info.len().is_multiple_of(2) {
            layer_info.push(0);
        }

        // Merged Image Data: 4 channels (R, G, B, extra A), PackBits RLE.
        let merged_planes: [Vec<u8>; 4] = [
            (0..canvas_pixels).map(|i| 10 + i as u8).collect(),
            vec![123u8; canvas_pixels],
            (0..canvas_pixels).map(|i| 240 - i as u8).collect(),
            vec![255u8; canvas_pixels],
        ];
        let mut merged_rle_rows: Vec<Vec<u8>> = Vec::with_capacity(4 * h_u);
        for plane in &merged_planes {
            for y in 0..h_u {
                merged_rle_rows.push(encode_packbits_row_for_test(&plane[y * w_u..(y + 1) * w_u]));
            }
        }

        // Assemble full PSD byte stream.
        let mut rle_psd = Vec::new();
        rle_psd.extend_from_slice(b"8BPS");
        rle_psd.extend_from_slice(&1u16.to_be_bytes());
        rle_psd.extend_from_slice(&[0u8; 6]);
        rle_psd.extend_from_slice(&4u16.to_be_bytes()); // 4 channels in merged data
        rle_psd.extend_from_slice(&h.to_be_bytes());
        rle_psd.extend_from_slice(&w.to_be_bytes());
        rle_psd.extend_from_slice(&8u16.to_be_bytes());
        rle_psd.extend_from_slice(&PSD_COLOR_MODE_RGB.to_be_bytes());
        // Color Mode Data (empty) + dummy Image Resources (4 bytes)
        rle_psd.extend_from_slice(&0u32.to_be_bytes());
        rle_psd.extend_from_slice(&4u32.to_be_bytes());
        rle_psd.extend_from_slice(&[0u8; 4]);
        // Layer and Mask Information Section
        let lam_len = (4 + layer_info.len() + 4) as u32;
        rle_psd.extend_from_slice(&lam_len.to_be_bytes());
        rle_psd.extend_from_slice(&(layer_info.len() as u32).to_be_bytes());
        rle_psd.extend_from_slice(&layer_info);
        rle_psd.extend_from_slice(&0u32.to_be_bytes()); // Global Layer Mask Info
        // Merged Image Data Section (PackBits RLE)
        rle_psd.extend_from_slice(&PSD_COMPRESSION_RLE.to_be_bytes());
        for row in &merged_rle_rows {
            rle_psd.extend_from_slice(&(row.len() as u16).to_be_bytes());
        }
        for row in merged_rle_rows {
            rle_psd.extend_from_slice(&row);
        }

        let doc = decode_psd_multilayer_rgba8(&rle_psd)
            .expect("PackBits RLE multi-layer PSD decoding should succeed");
        assert_eq!(doc.width, w);
        assert_eq!(doc.height, h);
        assert_eq!(doc.layers.len(), 2);

        // Verify Layer 0 (full-canvas RGB-only -> alpha == 255).
        let d0 = &doc.layers[0];
        assert_eq!(d0.name, "Base RLE");
        assert!(d0.visible);
        assert_eq!(d0.opacity, 255);
        assert_eq!(d0.fill_opacity, 255);
        assert!(!d0.clipping);
        assert_eq!(d0.blend_mode_key, *b"norm");
        assert!(d0.mask_r8.is_none());
        for i in 0..canvas_pixels {
            assert_eq!(
                &d0.rgba8[i * 4..(i + 1) * 4],
                &[l0_r[i], l0_g[i], l0_b[i], 255]
            );
        }

        // Verify Layer 1 (offset 3x2 inside 6x4 + offset 2x2 mask with default_color = 42).
        let d1 = &doc.layers[1];
        assert_eq!(d1.name, "Offset ✦");
        assert!(!d1.visible);
        assert_eq!(d1.opacity, 190);
        assert_eq!(d1.blend_mode_key, *b"over");
        assert!(d1.mask_inverted);
        let d1_mask = d1.mask_r8.as_ref().expect("Layer 1 should have mask_r8");
        assert_eq!(d1_mask.len(), canvas_pixels);
        for y in 0..h_u {
            for x in 0..w_u {
                let dst_px = y * w_u + x;
                let got_rgba = &d1.rgba8[dst_px * 4..(dst_px + 1) * 4];
                if (1..3).contains(&y) && (2..5).contains(&x) {
                    let src_idx = (y - 1) * l1_w + (x - 2);
                    assert_eq!(
                        got_rgba,
                        &[l1_r[src_idx], l1_g[src_idx], l1_b[src_idx], l1_a[src_idx]]
                    );
                } else {
                    assert_eq!(got_rgba, &[0, 0, 0, 0]);
                }
                if (1..3).contains(&y) && (2..4).contains(&x) {
                    let m_idx = (y - 1) * 2 + (x - 2);
                    assert_eq!(d1_mask[dst_px], l1_mask[m_idx]);
                } else {
                    assert_eq!(d1_mask[dst_px], 42);
                }
            }
        }

        // Verify merged RLE RGB8 (first 3 planes of the 4-channel merged image).
        for i in 0..canvas_pixels {
            assert_eq!(
                &doc.merged_rgb8[i * 3..(i + 1) * 3],
                &[
                    merged_planes[0][i],
                    merged_planes[1][i],
                    merged_planes[2][i]
                ]
            );
        }

        // Part B: Flat 16-bit PSD encoded by `encode_psd_rgb16`.
        let (fw, fh) = (5u32, 3u32);
        let flat_pixels = (fw * fh) as usize;
        let mut rgb16 = Vec::with_capacity(flat_pixels * 3);
        for i in 0..flat_pixels {
            let base = (i as u16) * 4000;
            rgb16.push(base.wrapping_add(0x0512));
            rgb16.push(base.wrapping_add(0x2345));
            rgb16.push(base.wrapping_add(0xABCD));
        }
        let icc = OutputColorSpace::ProPhotoRgb.encode_icc_bytes().unwrap();
        let flat_psd = encode_psd_rgb16(fw, fh, &rgb16, Some(&icc), Some(b"<xmp/>"))
            .expect("flat 16-bit PSD encoding should succeed");

        let flat_doc = decode_psd_multilayer_rgba8(&flat_psd)
            .expect("flat 16-bit PSD decoding should succeed");
        assert_eq!(flat_doc.width, fw);
        assert_eq!(flat_doc.height, fh);
        assert_eq!(flat_doc.layers.len(), 1);

        let bg = &flat_doc.layers[0];
        assert_eq!(bg.name, "Background");
        assert!(bg.visible);
        assert_eq!(bg.opacity, 255);
        assert_eq!(bg.fill_opacity, 255);
        assert!(!bg.clipping);
        assert_eq!(bg.blend_mode_key, *b"norm");
        assert!(bg.mask_r8.is_none());
        assert!(!bg.mask_inverted);

        for i in 0..flat_pixels {
            let er = (rgb16[i * 3] >> 8) as u8;
            let eg = (rgb16[i * 3 + 1] >> 8) as u8;
            let eb = (rgb16[i * 3 + 2] >> 8) as u8;
            assert_eq!(&flat_doc.merged_rgb8[i * 3..(i + 1) * 3], &[er, eg, eb]);
            assert_eq!(&bg.rgba8[i * 4..(i + 1) * 4], &[er, eg, eb, 255]);
        }
    }

    #[test]
    fn decode_psd_multilayer_rejects_malformed_and_truncated_inputs() {
        // Empty and truncated headers must never panic.
        assert!(matches!(
            decode_psd_multilayer_rgba8(&[]),
            Err(ExportError::Container(_))
        ));
        assert!(matches!(
            decode_psd_multilayer_rgba8(b"8BPS\x00\x01"),
            Err(ExportError::Container(_))
        ));
        // Wrong signature.
        let mut bad_sig = [0u8; 32];
        bad_sig[0..4].copy_from_slice(b"NOPE");
        assert!(matches!(
            decode_psd_multilayer_rgba8(&bad_sig),
            Err(ExportError::Container(_))
        ));
        // Unsupported version 2 (PSB).
        let mut psb = encode_psd_rgb16(2, 2, &[0u16; 12], None, None).unwrap();
        psb[4..6].copy_from_slice(&2u16.to_be_bytes());
        assert!(matches!(
            decode_psd_multilayer_rgba8(&psb),
            Err(ExportError::Container(_))
        ));
        // Unsupported color mode (CMYK = 4).
        let mut cmyk = encode_psd_rgb16(2, 2, &[0u16; 12], None, None).unwrap();
        cmyk[24..26].copy_from_slice(&4u16.to_be_bytes());
        assert!(matches!(
            decode_psd_multilayer_rgba8(&cmyk),
            Err(ExportError::Container(_))
        ));
        // Truncated valid PSD at every byte offset returns Err without panicking.
        let valid = encode_psd_rgb16(2, 2, &[0x1234u16; 12], None, None).unwrap();
        for cut in 0..valid.len() {
            assert!(
                matches!(
                    decode_psd_multilayer_rgba8(&valid[..cut]),
                    Err(ExportError::Container(_))
                ),
                "truncated PSD of length {cut} should fail cleanly"
            );
        }
    }

    #[test]
    fn encode_and_decode_psd_preserves_clipping_fill_opacity_and_rle_compression() {
        // 1. Unit-test PackBits RLE row encoding/decoding across tricky boundary lengths.
        let row_cases: Vec<Vec<u8>> = vec![
            vec![],
            vec![42],
            vec![7, 7],
            vec![9; 128],
            vec![9; 129],
            vec![11; 300],
            (0u8..=135).collect(),
            vec![1, 2, 3, 5, 5, 6, 7, 8, 8, 8, 8, 9, 10, 10],
            {
                let mut v: Vec<u8> = (0u8..127).collect();
                v.extend_from_slice(&[200, 200, 201]);
                v
            },
        ];
        let mut decoded_row = Vec::new();
        for row in &row_cases {
            let encoded = encode_packbits_row(row);
            decode_packbits_row(&encoded, row.len(), &mut decoded_row)
                .expect("PackBits row should decode cleanly");
            assert_eq!(&decoded_row, row);
        }

        // 2. Verify smart RLE-or-Raw channel encoder shrinks uniform planes dramatically
        //    and falls back to Raw when data is uncompressible.
        let (w, h) = (128u32, 64u32);
        let (w_u, h_u) = (w as usize, h as usize);
        let pixel_count = w_u * h_u;

        let uniform_plane = vec![177u8; pixel_count];
        let encoded_uniform = encode_psd_channel_rle(&uniform_plane, w_u, h_u);
        assert_eq!(
            u16::from_be_bytes([encoded_uniform[0], encoded_uniform[1]]),
            PSD_COMPRESSION_RLE
        );
        assert!(
            encoded_uniform.len() * 20 < pixel_count,
            "uniform channel RLE ({} B) should achieve >20x compression vs raw ({} B)",
            encoded_uniform.len(),
            pixel_count
        );
        let decoded_uniform =
            decode_single_channel_plane(&encoded_uniform, w_u, h_u, 8).expect("decode uniform");
        assert_eq!(decoded_uniform, uniform_plane);

        let noisy_plane: Vec<u8> = (0..pixel_count)
            .map(|i| ((i.wrapping_mul(1103515245).wrapping_add(12345)) >> 16) as u8)
            .collect();
        let encoded_noisy = encode_psd_channel_rle(&noisy_plane, w_u, h_u);
        assert_eq!(
            u16::from_be_bytes([encoded_noisy[0], encoded_noisy[1]]),
            PSD_COMPRESSION_RAW
        );
        assert_eq!(encoded_noisy.len(), 2 + pixel_count);
        let decoded_noisy =
            decode_single_channel_plane(&encoded_noisy, w_u, h_u, 8).expect("decode noisy");
        assert_eq!(decoded_noisy, noisy_plane);

        // 3. End-to-end multi-layer PSD round-trip with clipping, partial fill_opacity,
        //    mask, and RLE compression.
        let mut base_rgba = Vec::with_capacity(pixel_count * 4);
        for _ in 0..pixel_count {
            base_rgba.extend_from_slice(&[32, 64, 96, 255]);
        }

        let mut clipped_rgba = Vec::with_capacity(pixel_count * 4);
        let mut mask_r8 = Vec::with_capacity(pixel_count);
        for y in 0..h_u {
            for x in 0..w_u {
                if x < w_u / 2 {
                    clipped_rgba.extend_from_slice(&[240, 120, 40, 255]);
                } else {
                    clipped_rgba.extend_from_slice(&[20, 180, 220, 200]);
                }
                mask_r8.push(if y < h_u / 2 { 255 } else { 0 });
            }
        }

        let mut merged_rgb8 = Vec::with_capacity(pixel_count * 3);
        for y in 0..h_u {
            for _ in 0..w_u {
                let g = if y < h_u / 2 { 110 } else { 64 };
                merged_rgb8.extend_from_slice(&[80, g, 96]);
            }
        }

        let layers = vec![
            PsdLayerInput {
                name: "Base Solid".to_owned(),
                visible: true,
                opacity: 255,
                fill_opacity: 255,
                clipping: false,
                blend_mode_key: *b"norm",
                rgba8: base_rgba,
                mask_r8: None,
                mask_inverted: false,
            },
            PsdLayerInput {
                name: "Clipped Grade".to_owned(),
                visible: true,
                opacity: 220,
                fill_opacity: 128,
                clipping: true,
                blend_mode_key: *b"over",
                rgba8: clipped_rgba,
                mask_r8: Some(mask_r8),
                mask_inverted: false,
            },
        ];

        let psd = encode_psd_multilayer_rgba8(w, h, &layers, &merged_rgb8, None, None)
            .expect("multi-layer RLE PSD encoding should succeed");

        // Total raw pixel bytes across 4 + 5 layer channels + 3 merged channels = 12 * w * h.
        let raw_pixel_bytes = 12 * pixel_count;
        assert!(
            psd.len() * 10 < raw_pixel_bytes,
            "RLE multi-layer PSD ({} B) should be >10x smaller than raw pixel payload ({} B)",
            psd.len(),
            raw_pixel_bytes
        );

        let decoded =
            decode_psd_multilayer_rgba8(&psd).expect("multi-layer RLE PSD decoding should succeed");
        assert_eq!(decoded.width, w);
        assert_eq!(decoded.height, h);
        assert_eq!(decoded.merged_rgb8, merged_rgb8);
        assert_eq!(decoded.layers, layers);
        assert!(!decoded.layers[0].clipping);
        assert_eq!(decoded.layers[0].fill_opacity, 255);
        assert!(decoded.layers[1].clipping);
        assert_eq!(decoded.layers[1].fill_opacity, 128);

        // 4. Verify `parse_layer_extra_data` accepts both length-1 (even/4-byte padded) and
        //    length-4 `iOpa` tagged blocks from third-party PSD writers.
        for &(block_len, payload) in &[
            (1u32, &[77u8, 0u8][..]),
            (1u32, &[91u8, 0u8, 0u8, 0u8][..]),
            (4u32, &[144u8, 0u8, 0u8, 0u8][..]),
        ] {
            let mut extra = Vec::new();
            extra.extend_from_slice(&0u32.to_be_bytes()); // mask data len = 0
            extra.extend_from_slice(&0u32.to_be_bytes()); // blending ranges len = 0
            extra.extend_from_slice(&[4u8, b'T', b'e', b's', b't', 0, 0, 0]); // Pascal name (8 B)
            extra.extend_from_slice(b"8BIMiOpa");
            extra.extend_from_slice(&block_len.to_be_bytes());
            extra.extend_from_slice(payload);
            // Append a trailing `luni` block to ensure padding skip aligns cleanly on `8BIM`.
            extra.extend_from_slice(b"8BIMluni");
            extra.extend_from_slice(&8u32.to_be_bytes());
            extra.extend_from_slice(&2u32.to_be_bytes());
            extra.extend_from_slice(&('O' as u16).to_be_bytes());
            extra.extend_from_slice(&('K' as u16).to_be_bytes());

            let (name, mask, fill_op) =
                parse_layer_extra_data(&extra).expect("iOpa extra data should parse");
            assert_eq!(name, "OK");
            assert!(mask.is_none());
            assert_eq!(fill_op, payload[0]);
        }
    }

    #[test]
    fn write_psd_multilayer_streams_bit_identical_bytes_to_encode() {
        let icc = OutputColorSpace::DisplayP3.encode_icc_bytes().unwrap();
        let xmp = b"<?xpacket begin=\"\"?>streaming-psd-bit-identical".to_vec();

        // Exercise both:
        // Case A: Mixed RLE-compressible + noisy Raw-fallback channels, odd pixel count
        //         (triggering 1-byte Layer Info even-alignment padding), clipping, partial
        //         fill_opacity, inverted & normal masks, and long UTF-16BE `luni` name,
        //         with Raw-fallback merged preview.
        // Case B: Highly compressible layers + RLE-compressed merged preview, overwriting
        //         the same destination path atomically.
        let test_dir = std::env::temp_dir().join(format!(
            "rawr_psd_stream_identical_{}_{}",
            std::process::id(),
            PSD_TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&test_dir).expect("create temp test dir");
        let out_path = test_dir.join("streamed_multilayer.psd");

        // --- Case A: odd canvas (37x23 = 851 pixels), mixed RLE + Raw channels, Raw merged ---
        {
            let (w, h) = (37u32, 23u32);
            let pixel_count = (w * h) as usize;

            // Layer 0: uncompressible pseudo-random RGBA (forces Raw fallback on all 4 channels).
            let mut noisy_rgba = Vec::with_capacity(pixel_count * 4);
            let mut state = 0x1234_5678u32;
            let mut next_u8 = || -> u8 {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            };
            for _ in 0..pixel_count {
                noisy_rgba.extend_from_slice(&[next_u8(), next_u8(), next_u8(), next_u8()]);
            }
            let noisy_mask: Vec<u8> = (0..pixel_count).map(|_| next_u8()).collect();

            // Layer 1: flat/banded RGBA + uniform mask (forces RLE compression on all 5 channels).
            let mut flat_rgba = Vec::with_capacity(pixel_count * 4);
            for y in 0..h {
                for _ in 0..w {
                    flat_rgba.extend_from_slice(&[20, (y * 10) as u8, 200, 255]);
                }
            }
            let flat_mask = vec![128u8; pixel_count];

            // Noisy merged preview (forces Raw fallback for merged section).
            let merged_rgb8: Vec<u8> = (0..pixel_count * 3).map(|_| next_u8()).collect();

            let long_unicode = format!("Streaming ✨ — {}", "レイヤーテスト_".repeat(14));
            assert!(long_unicode.len() > 255);

            let layers = vec![
                PsdLayerInput {
                    name: "Noisy Raw Base".to_owned(),
                    visible: true,
                    opacity: 255,
                    fill_opacity: 255,
                    clipping: false,
                    blend_mode_key: *b"norm",
                    rgba8: noisy_rgba,
                    mask_r8: Some(noisy_mask),
                    mask_inverted: true,
                },
                PsdLayerInput {
                    name: long_unicode,
                    visible: false,
                    opacity: 185,
                    fill_opacity: 140,
                    clipping: true,
                    blend_mode_key: *b"mul ",
                    rgba8: flat_rgba,
                    mask_r8: Some(flat_mask),
                    mask_inverted: false,
                },
            ];

            let expected =
                encode_psd_multilayer_rgba8(w, h, &layers, &merged_rgb8, Some(&icc), Some(&xmp))
                    .expect("in-memory encode should succeed");

            write_psd_multilayer_rgba8(
                &out_path,
                w,
                h,
                &layers,
                &merged_rgb8,
                Some(&icc),
                Some(&xmp),
            )
            .expect("streaming disk write should succeed");

            let on_disk = fs::read(&out_path).expect("read streamed PSD");
            assert_eq!(
                on_disk, expected,
                "streamed PSD (mixed RLE/Raw + odd pad + Raw merged) must be bit-identical"
            );

            // Round-trip decode sanity check.
            let decoded = decode_psd_multilayer_rgba8(&on_disk).expect("decode streamed PSD");
            assert_eq!(decoded.width, w);
            assert_eq!(decoded.height, h);
            assert_eq!(decoded.merged_rgb8, merged_rgb8);
            assert_eq!(decoded.layers, layers);
        }

        // --- Case B: RLE-compressed merged preview, overwriting `out_path` atomically ---
        {
            let (w, h) = (64u32, 32u32);
            let pixel_count = (w * h) as usize;
            let mut layer_rgba = Vec::with_capacity(pixel_count * 4);
            let mut merged_rgb8 = Vec::with_capacity(pixel_count * 3);
            for y in 0..h {
                let band = if y < h / 2 { 40u8 } else { 210u8 };
                for _ in 0..w {
                    layer_rgba.extend_from_slice(&[band, 120, 255 - band, 255]);
                    merged_rgb8.extend_from_slice(&[band, 120, 255 - band]);
                }
            }
            let layers = vec![PsdLayerInput {
                name: "RLE Overwrite".to_owned(),
                visible: true,
                opacity: 240,
                fill_opacity: 200,
                clipping: false,
                blend_mode_key: *b"scrn",
                rgba8: layer_rgba,
                mask_r8: None,
                mask_inverted: false,
            }];

            let expected = encode_psd_multilayer_rgba8(w, h, &layers, &merged_rgb8, None, None)
                .expect("in-memory RLE encode should succeed");

            write_psd_multilayer_rgba8(&out_path, w, h, &layers, &merged_rgb8, None, None)
                .expect("atomic overwrite streaming write should succeed");

            let on_disk = fs::read(&out_path).expect("read overwritten streamed PSD");
            assert_eq!(
                on_disk, expected,
                "streamed PSD (RLE merged + atomic overwrite) must be bit-identical"
            );
        }

        // Verify no leftover temporary files remain in `test_dir`.
        let remaining: Vec<_> = fs::read_dir(&test_dir)
            .expect("list temp test dir")
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(remaining, vec!["streamed_multilayer.psd"]);

        let _ = fs::remove_dir_all(&test_dir);
    }

    /// Helper that builds a tiny synthetic PSD declaring `width x height` and `layer_count`
    /// minimal layers with bounding rectangle `(top, left, bottom, right)`.
    fn build_crafted_psd_bomb(
        width: u32,
        height: u32,
        layer_count: i16,
        layer_rect: (i32, i32, i32, i32),
    ) -> Vec<u8> {
        let count_abs = layer_count.unsigned_abs() as usize;
        let mut layer_info = Vec::new();
        layer_info.extend_from_slice(&layer_count.to_be_bytes());
        for _ in 0..count_abs {
            layer_info.extend_from_slice(&layer_rect.0.to_be_bytes()); // top
            layer_info.extend_from_slice(&layer_rect.1.to_be_bytes()); // left
            layer_info.extend_from_slice(&layer_rect.2.to_be_bytes()); // bottom
            layer_info.extend_from_slice(&layer_rect.3.to_be_bytes()); // right
            layer_info.extend_from_slice(&1u16.to_be_bytes()); // 1 channel
            layer_info.extend_from_slice(&0i16.to_be_bytes()); // Red channel
            layer_info.extend_from_slice(&2u32.to_be_bytes()); // 2 bytes (compression header only)
            layer_info.extend_from_slice(b"8BIMnorm");
            layer_info.extend_from_slice(&[255, 0, 0, 0]);
            // Minimal extra data: mask=0 (4B), blending=0 (4B), empty Pascal name padded to 4B (4B).
            layer_info.extend_from_slice(&12u32.to_be_bytes());
            layer_info.extend_from_slice(&0u32.to_be_bytes());
            layer_info.extend_from_slice(&0u32.to_be_bytes());
            layer_info.extend_from_slice(&[0u8; 4]);
        }
        // Minimal 2-byte Raw compression headers for each layer's single channel.
        for _ in 0..count_abs {
            layer_info.extend_from_slice(&PSD_COMPRESSION_RAW.to_be_bytes());
        }
        if !layer_info.len().is_multiple_of(2) {
            layer_info.push(0);
        }

        let mut psd = Vec::new();
        psd.extend_from_slice(b"8BPS");
        psd.extend_from_slice(&1u16.to_be_bytes());
        psd.extend_from_slice(&[0u8; 6]);
        psd.extend_from_slice(&3u16.to_be_bytes());
        psd.extend_from_slice(&height.to_be_bytes());
        psd.extend_from_slice(&width.to_be_bytes());
        psd.extend_from_slice(&8u16.to_be_bytes());
        psd.extend_from_slice(&PSD_COLOR_MODE_RGB.to_be_bytes());
        psd.extend_from_slice(&0u32.to_be_bytes()); // Color Mode Data
        psd.extend_from_slice(&0u32.to_be_bytes()); // Image Resources
        let lam_len = (4 + layer_info.len() + 4) as u32;
        psd.extend_from_slice(&lam_len.to_be_bytes());
        psd.extend_from_slice(&(layer_info.len() as u32).to_be_bytes());
        psd.extend_from_slice(&layer_info);
        psd.extend_from_slice(&0u32.to_be_bytes()); // Global Layer Mask Info
        psd.extend_from_slice(&PSD_COMPRESSION_RAW.to_be_bytes());
        psd
    }

    #[test]
    fn decode_psd_rejects_oom_layer_bomb_without_allocating() {
        // 1. Crafted < 2 KB PSD declaring 30,000x30,000 canvas with 10 layers (~38 GiB).
        let bomb_30k = build_crafted_psd_bomb(30_000, 30_000, 10, (0, 0, 30_000, 30_000));
        assert!(
            bomb_30k.len() < 2048,
            "crafted 30k OOM bomb should be < 2 KB, got {} bytes",
            bomb_30k.len()
        );
        assert!(matches!(
            decode_psd_multilayer_rgba8(&bomb_30k),
            Err(ExportError::Container(_))
        ));

        // 2. Crafted PSD declaring > MAX_PSD_LAYERS (513 layers) on a tiny canvas.
        let bomb_many_layers =
            build_crafted_psd_bomb(16, 16, (MAX_PSD_LAYERS + 1) as i16, (0, 0, 16, 16));
        assert!(matches!(
            decode_psd_multilayer_rgba8(&bomb_many_layers),
            Err(ExportError::Container(_))
        ));

        // 3. Crafted 4096x4096 PSD with 20 layers (merged is 48 MiB, but total > 1 GiB).
        let bomb_budget = build_crafted_psd_bomb(4096, 4096, 20, (0, 0, 4096, 4096));
        assert!(bomb_budget.len() < 2048);
        assert!(matches!(
            decode_psd_multilayer_rgba8(&bomb_budget),
            Err(ExportError::Container(_))
        ));

        // 4. Crafted 16x16 PSD with a giant 20,000x20,000 layer rectangle (400M pixels).
        let bomb_giant_rect = build_crafted_psd_bomb(16, 16, 1, (0, 0, 20_000, 20_000));
        assert!(matches!(
            decode_psd_multilayer_rgba8(&bomb_giant_rect),
            Err(ExportError::Container(_))
        ));

        // 5. PackBits RLE row containing trailing packets exceeding expected row width.
        let mut decoded_row = Vec::new();
        // Two 2-byte literal runs = 4 bytes decoded, when row width is only 2.
        let overflow_rle = [1u8, 0x11, 0x22, 1u8, 0x33, 0x44];
        assert!(matches!(
            decode_packbits_row(&overflow_rle, 2, &mut decoded_row),
            Err(ExportError::Container(_))
        ));
    }
}
