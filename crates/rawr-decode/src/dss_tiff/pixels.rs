//! Streaming uncompressed strip decoder and bounded `image-rs` fallback for
//! 16-bit RGB DeepSkyStacker linear TIFFs.

use super::header::{DssTiffHeader, Endian, read_u32_array};
use super::{DssTiffError, check_cancel};
use image::{ColorType, DynamicImage, ImageDecoder, Limits};
use rawr_color::SRGB_TO_REC2020;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::sync::atomic::AtomicBool;

/// Scratch buffer cap for streaming uncompressed TIFF strips (4 MiB).
const MAX_STRIP_CHUNK_BYTES: usize = 4 * 1024 * 1024;
/// Pixel chunk stride for parallel conversion cancellation checks.
const CANCEL_STRIDE: usize = 4096;
/// Minimum pixel count in a strip chunk before fanning out across rayon threads.
const PARALLEL_THRESHOLD_PIXELS: usize = 16_384;

/// Converts a single linear sRGB `u16` triple directly into Linear Rec.2020 `f32`
/// without any transfer function or `f16` quantization.
#[inline]
pub(super) fn linear_srgb_u16_to_rec2020(r: u16, g: u16, b: u16) -> [f32; 3] {
    let lin_srgb = [
        f32::from(r) / f32::from(u16::MAX),
        f32::from(g) / f32::from(u16::MAX),
        f32::from(b) / f32::from(u16::MAX),
    ];
    SRGB_TO_REC2020.mul_vec(lin_srgb)
}

pub(super) fn decode_uncompressed_strips(
    file: &mut File,
    file_len: u64,
    header: &DssTiffHeader,
    pixel_count: usize,
    cancel: &AtomicBool,
) -> Result<Vec<[f32; 3]>, DssTiffError> {
    let width = header.width as usize;
    let height = header.height as usize;
    let rows_per_strip = header.rows_per_strip.unwrap_or(u32::MAX);
    if rows_per_strip == 0 {
        return Err(DssTiffError::Layout("RowsPerStrip must be non-zero"));
    }
    let rows_per_strip_usize = usize::try_from(rows_per_strip).unwrap_or(usize::MAX);
    let expected_strips = height.div_ceil(rows_per_strip_usize);

    let offsets_entry = header
        .strip_offsets
        .ok_or(DssTiffError::Layout("missing StripOffsets"))?;
    let counts_entry = header
        .strip_byte_counts
        .ok_or(DssTiffError::Layout("missing StripByteCounts"))?;
    if usize::try_from(offsets_entry.count) != Ok(expected_strips)
        || usize::try_from(counts_entry.count) != Ok(expected_strips)
    {
        return Err(DssTiffError::Layout(
            "strip count does not match image height and RowsPerStrip",
        ));
    }

    let offsets = read_u32_array(
        file,
        file_len,
        header.endian,
        offsets_entry,
        expected_strips,
    )?
    .ok_or(DssTiffError::Layout("invalid StripOffsets tag"))?;
    let byte_counts = read_u32_array(file, file_len, header.endian, counts_entry, expected_strips)?
        .ok_or(DssTiffError::Layout("invalid StripByteCounts tag"))?;

    let row_bytes = width
        .checked_mul(6)
        .ok_or(DssTiffError::Layout("row byte size overflow"))?;

    // Validate every strip range against file_len BEFORE allocating the pixel buffer.
    let mut remaining_rows = height;
    for (&offset, &byte_count) in offsets.iter().zip(byte_counts.iter()) {
        let strip_rows = remaining_rows.min(rows_per_strip_usize);
        let needed_bytes = strip_rows
            .checked_mul(row_bytes)
            .ok_or(DssTiffError::Layout("strip byte size overflow"))?;
        if u64::from(byte_count) < needed_bytes as u64 {
            return Err(DssTiffError::Truncated);
        }
        let end = u64::from(offset)
            .checked_add(needed_bytes as u64)
            .ok_or(DssTiffError::Truncated)?;
        if end > file_len {
            return Err(DssTiffError::Truncated);
        }
        remaining_rows -= strip_rows;
    }

    check_cancel(cancel)?;
    let mut rgb = try_alloc_rgb(pixel_count)?;

    let max_chunk_rows = (MAX_STRIP_CHUNK_BYTES / row_bytes).max(1).min(height);
    let scratch_bytes = max_chunk_rows
        .checked_mul(row_bytes)
        .ok_or(DssTiffError::Allocation { bytes: usize::MAX })?;
    let mut scratch = Vec::new();
    scratch
        .try_reserve_exact(scratch_bytes)
        .map_err(|_| DssTiffError::Allocation {
            bytes: scratch_bytes,
        })?;
    scratch.resize(scratch_bytes, 0u8);

    let mut current_pos = u64::MAX;
    let mut dst_y = 0usize;
    let endian = header.endian;

    for &offset in &offsets {
        check_cancel(cancel)?;
        let strip_offset = u64::from(offset);
        if current_pos != strip_offset {
            file.seek(SeekFrom::Start(strip_offset))?;
            current_pos = strip_offset;
        }
        let mut strip_rows_left = (height - dst_y).min(rows_per_strip_usize);
        while strip_rows_left > 0 {
            check_cancel(cancel)?;
            let chunk_rows = strip_rows_left.min(max_chunk_rows);
            let chunk_bytes = chunk_rows * row_bytes;
            let raw_slice = &mut scratch[..chunk_bytes];
            file.read_exact(raw_slice)?;
            current_pos += chunk_bytes as u64;

            let dst_start = dst_y * width;
            let dst_pixels = chunk_rows * width;
            let dst_slice = &mut rgb[dst_start..dst_start + dst_pixels];
            convert_raw_rgb16_bytes(raw_slice, dst_slice, endian, cancel)?;

            dst_y += chunk_rows;
            strip_rows_left -= chunk_rows;
        }
    }

    Ok(rgb)
}

fn convert_raw_rgb16_bytes(
    src_bytes: &[u8],
    dst: &mut [[f32; 3]],
    endian: Endian,
    cancel: &AtomicBool,
) -> Result<(), DssTiffError> {
    let convert_pixel = |raw: &[u8; 6]| {
        let r = endian.u16([raw[0], raw[1]]);
        let g = endian.u16([raw[2], raw[3]]);
        let b = endian.u16([raw[4], raw[5]]);
        linear_srgb_u16_to_rec2020(r, g, b)
    };

    if dst.len() >= PARALLEL_THRESHOLD_PIXELS {
        dst.par_chunks_mut(CANCEL_STRIDE)
            .zip(src_bytes.par_chunks(CANCEL_STRIDE * 6))
            .try_for_each(|(dst_chunk, src_chunk)| {
                check_cancel(cancel)?;
                for (out, raw) in dst_chunk.iter_mut().zip(src_chunk.as_chunks::<6>().0) {
                    *out = convert_pixel(raw);
                }
                Ok(())
            })
    } else {
        for (out, raw) in dst.iter_mut().zip(src_bytes.as_chunks::<6>().0) {
            *out = convert_pixel(raw);
        }
        Ok(())
    }
}

pub(super) fn decode_via_image_tiff(
    file: &mut File,
    header: &DssTiffHeader,
    pixel_count: usize,
    cancel: &AtomicBool,
) -> Result<Vec<[f32; 3]>, DssTiffError> {
    check_cancel(cancel)?;
    file.seek(SeekFrom::Start(0))?;
    let mut decoder = image::codecs::tiff::TiffDecoder::new(BufReader::new(file))?;
    let (dec_w, dec_h) = decoder.dimensions();
    if dec_w != header.width || dec_h != header.height {
        return Err(DssTiffError::Layout(
            "TIFF decoder dimensions disagree with IFD0 header",
        ));
    }
    if decoder.color_type() != ColorType::Rgb16 {
        return Err(DssTiffError::Layout(
            "expected 16-bit RGB TIFF samples from decoder",
        ));
    }

    let mut limits = Limits::default();
    limits.max_image_width = Some(header.width);
    limits.max_image_height = Some(header.height);
    limits.max_alloc = Some(
        (pixel_count as u64)
            .saturating_mul(16)
            .saturating_add(16 * 1024 * 1024),
    );
    decoder.set_limits(limits)?;
    check_cancel(cancel)?;

    let dynamic = DynamicImage::from_decoder(decoder)?;
    check_cancel(cancel)?;
    let DynamicImage::ImageRgb16(rgb16) = dynamic else {
        return Err(DssTiffError::Layout(
            "TIFF decoder did not return 16-bit RGB buffer",
        ));
    };
    let raw_u16 = rgb16.into_raw();
    let expected_samples = pixel_count
        .checked_mul(3)
        .ok_or(DssTiffError::Layout("sample count overflow"))?;
    if raw_u16.len() != expected_samples {
        return Err(DssTiffError::Truncated);
    }

    let mut rgb = try_alloc_rgb(pixel_count)?;
    rgb.par_chunks_mut(CANCEL_STRIDE)
        .zip(raw_u16.par_chunks(CANCEL_STRIDE * 3))
        .try_for_each(|(dst_chunk, src_chunk)| {
            check_cancel(cancel)?;
            for (out, &[r, g, b]) in dst_chunk.iter_mut().zip(src_chunk.as_chunks::<3>().0) {
                let rec = linear_srgb_u16_to_rec2020(r, g, b);
                if !rec.iter().all(|v| v.is_finite()) {
                    return Err(DssTiffError::InvalidPixel);
                }
                *out = rec;
            }
            Ok(())
        })?;

    Ok(rgb)
}

fn try_alloc_rgb(pixel_count: usize) -> Result<Vec<[f32; 3]>, DssTiffError> {
    let output_bytes = pixel_count
        .checked_mul(std::mem::size_of::<[f32; 3]>())
        .ok_or(DssTiffError::Allocation { bytes: usize::MAX })?;
    let mut rgb = Vec::new();
    rgb.try_reserve_exact(pixel_count)
        .map_err(|_| DssTiffError::Allocation {
            bytes: output_bytes,
        })?;
    rgb.resize(pixel_count, [0.0f32; 3]);
    Ok(rgb)
}
