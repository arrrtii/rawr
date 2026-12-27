//! PSD Layer and Mask Information parsing, channel plane decoding, and canvas blitting.

use super::decode::{PsdDecodeBudget, PsdReader};
use super::packbits::decode_packbits_row;
use super::{
    MAX_PSD_LAYERS, MAX_PSD_TOTAL_DECODED_BYTES, PSD_COMPRESSION_RAW, PSD_COMPRESSION_RLE,
    PSD_V1_MAX_DIMENSION, PsdLayerInput,
};
use crate::ExportError;

pub(super) struct ParsedLayerMaskInfo {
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

pub(super) fn parse_layer_and_mask_section(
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

pub(super) fn parse_layer_extra_data(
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

pub(super) fn decode_single_channel_plane(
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
