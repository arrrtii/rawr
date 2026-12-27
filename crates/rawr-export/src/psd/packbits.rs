//! TIFF/PSD PackBits RLE scanline and planar channel compression/decompression.

use super::{PSD_COMPRESSION_RAW, PSD_COMPRESSION_RLE};
use crate::ExportError;
use std::io::Write;

/// Encoded channel representation used by [`super::write_psd_multilayer_to_writer`] to avoid
/// duplicating uncompressed raw planes in RAM when PackBits RLE falls back to Raw (`0`).
pub(super) enum EncodedPsdChannel {
    /// Raw uncompressed (`0u16` + `raw_bytes`), streamed directly from source buffers.
    Raw { raw_bytes: usize },
    /// PackBits RLE (`1u16` + big-endian `u16` row byte counts + RLE payload).
    Rle {
        row_counts: Vec<u16>,
        payload: Vec<u8>,
    },
}

impl EncodedPsdChannel {
    pub(super) fn encoded_len(&self) -> usize {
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
pub(super) fn encode_psd_rle_streaming(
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

pub(super) fn write_rle_channel<W: Write + ?Sized>(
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

/// Encodes a single scanline using standard TIFF/PSD PackBits RLE.
///
/// - Repeat runs of `2..=128` identical bytes emit `[257 - len, byte]`.
/// - Literal runs of `1..=128` bytes emit `[len - 1, bytes...]`.
pub fn encode_packbits_row(row: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(row.len());
    encode_packbits_row_into(row, &mut out);
    out
}

pub(super) fn encode_packbits_row_into(row: &[u8], out: &mut Vec<u8>) {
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

pub(super) fn decode_packbits_row(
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
