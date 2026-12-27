//! Flat 16-bit RGB and streaming multi-layer 8-bit RGBA Photoshop PSD encoders.

use super::packbits::{
    EncodedPsdChannel, encode_packbits_row_into, encode_psd_rle_streaming, write_rle_channel,
};
use super::{
    PSD_COLOR_MODE_RGB, PSD_COMPRESSION_RAW, PSD_RESOURCE_ICC_PROFILE, PSD_RESOURCE_XMP_METADATA,
    PSD_V1_MAX_DIMENSION, PsdLayerInput,
};
use crate::{ExportError, OutputOverwritePolicy, write_file_atomic};
use std::fs;
use std::io::Write;
use std::path::Path;

/// Destination path, optional protected source path, and atomic promotion policy for PSD writes.
#[derive(Debug, Clone, Copy)]
pub struct PsdOutputTarget<'a> {
    pub path: &'a Path,
    pub source_path: Option<&'a Path>,
    pub policy: OutputOverwritePolicy,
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
    write_psd_rgb16_checked(path, None, width, height, rgb16, icc_profile, xmp_packet)
}

/// Like [`write_psd_rgb16`], rejecting destinations that resolve to `source_path` so
/// exports can never overwrite original source photographs.
pub fn write_psd_rgb16_checked(
    path: &Path,
    source_path: Option<&Path>,
    width: u32,
    height: u32,
    rgb16: &[u16],
    icc_profile: Option<&[u8]>,
    xmp_packet: Option<&[u8]>,
) -> Result<(), ExportError> {
    if let Some(src) = source_path
        && crate::paths_refer_to_same_file(src, path)
    {
        return Err(ExportError::WouldOverwriteSource(path.to_path_buf()));
    }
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

fn write_strided_channel_raw<W: Write + ?Sized, const STRIDE: usize>(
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
pub fn write_psd_multilayer_to_writer<W: Write + ?Sized>(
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

/// Streams a multi-layer 8-bit RGBA Photoshop PSD (Version 1) directly into an exclusive
/// sibling temporary file via `rawr_platform::atomic_write_with`, flushes and syncs to disk,
/// and atomically replaces `path`.
pub fn write_psd_multilayer_rgba8(
    path: &Path,
    width: u32,
    height: u32,
    layers: &[PsdLayerInput],
    merged_rgb8: &[u8],
    icc_profile: Option<&[u8]>,
    xmp_packet: Option<&[u8]>,
) -> Result<(), ExportError> {
    write_psd_multilayer_rgba8_checked(
        PsdOutputTarget {
            path,
            source_path: None,
            policy: OutputOverwritePolicy::UserConfirmed,
        },
        width,
        height,
        layers,
        merged_rgb8,
        icc_profile,
        xmp_packet,
    )
}

/// Like [`write_psd_multilayer_rgba8`], rejecting destinations that resolve to `target.source_path`
/// and enforcing `target.policy` (`NoClobber`, `ReplaceOwned(sha256)`, or `UserConfirmed`)
/// during streaming atomic promotion.
pub fn write_psd_multilayer_rgba8_checked(
    target: PsdOutputTarget<'_>,
    width: u32,
    height: u32,
    layers: &[PsdLayerInput],
    merged_rgb8: &[u8],
    icc_profile: Option<&[u8]>,
    xmp_packet: Option<&[u8]>,
) -> Result<(), ExportError> {
    if let Some(src) = target.source_path
        && crate::paths_refer_to_same_file(src, target.path)
    {
        return Err(ExportError::WouldOverwriteSource(target.path.to_path_buf()));
    }
    validate_psd_multilayer_inputs(width, height, layers, merged_rgb8)?;

    let mut export_err: Option<ExportError> = None;
    let mut run_encode = |writer: &mut dyn Write| -> std::io::Result<()> {
        match write_psd_multilayer_to_writer(
            writer,
            width,
            height,
            layers,
            merged_rgb8,
            icc_profile,
            xmp_packet,
        ) {
            Ok(()) => Ok(()),
            Err(ExportError::Io(io_err)) => Err(io_err),
            Err(other) => {
                export_err = Some(other);
                Err(std::io::Error::other("PSD encoding failed"))
            }
        }
    };
    let io_res = match target.policy {
        OutputOverwritePolicy::NoClobber => rawr_platform::atomic_create_new_with(
            target.path,
            rawr_platform::Durability::Durable,
            |writer| run_encode(writer),
        ),
        OutputOverwritePolicy::ReplaceOwned(expected) => {
            rawr_platform::replace_matching_file_with(target.path, expected, |writer| {
                run_encode(writer)
            })
        }
        OutputOverwritePolicy::UserConfirmed => rawr_platform::atomic_write_with(
            target.path,
            rawr_platform::Durability::Durable,
            |writer| run_encode(writer),
        ),
    };
    if let Some(err) = export_err {
        return Err(err);
    }
    io_res.map_err(ExportError::Io)
}

/// Truncates `s` to at most `max_bytes` bytes without splitting a UTF-8 code point.
pub(super) fn truncate_utf8_max_bytes(s: &str, max_bytes: usize) -> &[u8] {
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
