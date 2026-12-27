//! Photoshop PSD (Version 1, 8-bit & 16-bit RGB) top-level decoder and merged image parser.

use super::layers::parse_layer_and_mask_section;
use super::packbits::decode_packbits_row;
use super::{
    DecodedPsdDocument, MAX_PSD_TOTAL_DECODED_BYTES, PSD_COLOR_MODE_RGB, PSD_COMPRESSION_RAW,
    PSD_COMPRESSION_RLE, PSD_V1_MAX_DIMENSION, PsdLayerInput,
};
use crate::ExportError;
use std::fs;
use std::path::Path;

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
pub(super) struct PsdDecodeBudget {
    used_bytes: usize,
}

impl PsdDecodeBudget {
    fn new() -> Self {
        Self { used_bytes: 0 }
    }

    pub(super) fn reserve(&mut self, bytes: usize, context: &str) -> Result<(), ExportError> {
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
pub(super) struct PsdReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> PsdReader<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    pub(super) fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    #[inline]
    pub(super) fn peek(&self, len: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(len)?;
        self.data.get(self.pos..end)
    }

    pub(super) fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], ExportError> {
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

    pub(super) fn skip(&mut self, len: usize) -> Result<(), ExportError> {
        let _ = self.read_bytes(len)?;
        Ok(())
    }

    pub(super) fn read_array<const N: usize>(&mut self) -> Result<[u8; N], ExportError> {
        let bytes = self.read_bytes(N)?;
        let mut out = [0u8; N];
        out.copy_from_slice(bytes);
        Ok(out)
    }

    pub(super) fn read_u8(&mut self) -> Result<u8, ExportError> {
        Ok(self.read_array::<1>()?[0])
    }

    pub(super) fn read_u16_be(&mut self) -> Result<u16, ExportError> {
        Ok(u16::from_be_bytes(self.read_array::<2>()?))
    }

    pub(super) fn read_i16_be(&mut self) -> Result<i16, ExportError> {
        Ok(i16::from_be_bytes(self.read_array::<2>()?))
    }

    pub(super) fn read_u32_be(&mut self) -> Result<u32, ExportError> {
        Ok(u32::from_be_bytes(self.read_array::<4>()?))
    }

    pub(super) fn read_i32_be(&mut self) -> Result<i32, ExportError> {
        Ok(i32::from_be_bytes(self.read_array::<4>()?))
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
