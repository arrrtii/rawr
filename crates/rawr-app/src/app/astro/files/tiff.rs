//! Streaming 16-bit display-ready sRGB TIFF writer for full-resolution Astro exports.
//!
//! Converts edited linear Rec.2020 pixels directly to 16-bit sRGB without screen-only
//! auto-stretch or an 8-bit round-trip, embeds an sRGB ICC profile (tag 34675), and
//! streams bounded pixel chunks straight to the caller's writer so peak extra memory
//! stays O(1) even for large drizzled stacks.

use super::check;
use crate::i18n::tr;
use rawr_color::{OutputColorSpace, REC2020_TO_SRGB, linear_to_srgb};
use rawr_merge::LinearFrame;
use rayon::prelude::*;
use std::{
    io::{self, Write},
    sync::atomic::AtomicBool,
};

const BYTES_PER_PIXEL: usize = 6;
/// Target uncompressed strip size (~256 KiB) for TIFF 6.0 strip tables.
const TARGET_STRIP_BYTES: u64 = 256 * 1024;
/// Bounded streaming scratch buffer size (65,536 px = 384 KiB).
const CHUNK_PIXELS: usize = 65_536;

const TIFF_TYPE_ASCII: u16 = 2;
const TIFF_TYPE_SHORT: u16 = 3;
const TIFF_TYPE_LONG: u16 = 4;
const TIFF_TYPE_UNDEFINED: u16 = 7;

const TAG_IMAGE_WIDTH: u16 = 256;
const TAG_IMAGE_LENGTH: u16 = 257;
const TAG_BITS_PER_SAMPLE: u16 = 258;
const TAG_COMPRESSION: u16 = 259;
const TAG_PHOTOMETRIC_INTERPRETATION: u16 = 262;
const TAG_STRIP_OFFSETS: u16 = 273;
const TAG_ORIENTATION: u16 = 274;
const TAG_SAMPLES_PER_PIXEL: u16 = 277;
const TAG_ROWS_PER_STRIP: u16 = 278;
const TAG_STRIP_BYTE_COUNTS: u16 = 279;
const TAG_PLANAR_CONFIGURATION: u16 = 284;
const TAG_SOFTWARE: u16 = 305;
const TAG_SAMPLE_FORMAT: u16 = 339;
const TAG_ICC_PROFILE: u16 = 34_675;

struct IfdEntry {
    tag: u16,
    field_type: u16,
    count: u32,
    data: Vec<u8>,
}

fn cancelled_io(stop: &AtomicBool) -> io::Result<()> {
    check(stop).map_err(io::Error::other)
}

fn limit_error() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        tr("TIFF image exceeds the 4 GiB classic TIFF size limit."),
    )
}

/// Encodes the standard sRGB ICC profile payload for TIFF tag 34675.
pub(super) fn encode_srgb_icc() -> Result<Vec<u8>, String> {
    OutputColorSpace::Srgb
        .encode_icc_bytes()
        .map_err(|e| e.to_string())
}

/// Converts one finite linear Rec.2020 pixel to 16-bit display-ready sRGB.
///
/// Rejects non-finite input channels, converts via [`REC2020_TO_SRGB`], clamps
/// linear sRGB to SDR `[0.0, 1.0]`, applies [`linear_to_srgb`], and quantizes
/// directly to `u16` without an 8-bit intermediate.
#[inline]
pub(super) fn rec2020_to_srgb_u16(rgb: [f32; 3]) -> io::Result<[u16; 3]> {
    if !rgb[0].is_finite() || !rgb[1].is_finite() || !rgb[2].is_finite() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            tr("Cannot export non-finite pixel data to TIFF."),
        ));
    }
    let mut lin_srgb = REC2020_TO_SRGB.mul_vec(rgb);
    if !lin_srgb[0].is_finite() || !lin_srgb[1].is_finite() || !lin_srgb[2].is_finite() {
        // Avoid f32 overflow on extreme finite values (near f32::MAX) using
        // the exact same REC2020_TO_SRGB coefficients in f64 before clamping.
        let m = &REC2020_TO_SRGB.0;
        let [r, g, b] = [f64::from(rgb[0]), f64::from(rgb[1]), f64::from(rgb[2])];
        lin_srgb = [
            (f64::from(m[0][0]) * r + f64::from(m[0][1]) * g + f64::from(m[0][2]) * b)
                .clamp(0.0, 1.0) as f32,
            (f64::from(m[1][0]) * r + f64::from(m[1][1]) * g + f64::from(m[1][2]) * b)
                .clamp(0.0, 1.0) as f32,
            (f64::from(m[2][0]) * r + f64::from(m[2][1]) * g + f64::from(m[2][2]) * b)
                .clamp(0.0, 1.0) as f32,
        ];
    }
    Ok([
        linear_srgb_to_u16(lin_srgb[0]),
        linear_srgb_to_u16(lin_srgb[1]),
        linear_srgb_to_u16(lin_srgb[2]),
    ])
}

#[inline]
fn linear_srgb_to_u16(linear: f32) -> u16 {
    let encoded = linear_to_srgb(linear.clamp(0.0, 1.0));
    (encoded.clamp(0.0, 1.0) * 65_535.0)
        .round()
        .clamp(0.0, 65_535.0) as u16
}

struct StripLayout {
    rows_per_strip: u32,
    strip_byte_counts: Vec<u32>,
    pixel_bytes: u64,
}

fn strip_layout(width: u32, height: u32) -> io::Result<StripLayout> {
    if width == 0 || height == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            tr("Invalid TIFF image dimensions."),
        ));
    }
    let pixel_count = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(limit_error)?;
    let row_bytes = u64::from(width)
        .checked_mul(BYTES_PER_PIXEL as u64)
        .ok_or_else(limit_error)?;
    let pixel_bytes = pixel_count
        .checked_mul(BYTES_PER_PIXEL as u64)
        .filter(|&bytes| bytes <= u64::from(u32::MAX))
        .ok_or_else(limit_error)?;

    let rows_per_strip = (TARGET_STRIP_BYTES / row_bytes).clamp(1, u64::from(height)) as u32;
    let strip_count = height.div_ceil(rows_per_strip);
    let mut strip_byte_counts = Vec::with_capacity(strip_count as usize);
    let mut remaining_rows = height;
    for _ in 0..strip_count {
        let rows = remaining_rows.min(rows_per_strip);
        let bytes = u64::from(rows)
            .checked_mul(row_bytes)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(limit_error)?;
        strip_byte_counts.push(bytes);
        remaining_rows -= rows;
    }
    debug_assert_eq!(remaining_rows, 0);

    Ok(StripLayout {
        rows_per_strip,
        strip_byte_counts,
        pixel_bytes,
    })
}

fn build_entries(
    width: u32,
    height: u32,
    layout: &StripLayout,
    icc_profile: Option<&[u8]>,
) -> io::Result<Vec<IfdEntry>> {
    let strip_count = u32::try_from(layout.strip_byte_counts.len()).map_err(|_| limit_error())?;
    let strip_table_bytes = layout
        .strip_byte_counts
        .len()
        .checked_mul(4)
        .ok_or_else(limit_error)?;
    let mut strip_counts_raw = Vec::with_capacity(strip_table_bytes);
    for &count in &layout.strip_byte_counts {
        strip_counts_raw.extend_from_slice(&count.to_le_bytes());
    }

    let mut entries = vec![
        IfdEntry {
            tag: TAG_IMAGE_WIDTH,
            field_type: TIFF_TYPE_LONG,
            count: 1,
            data: width.to_le_bytes().to_vec(),
        },
        IfdEntry {
            tag: TAG_IMAGE_LENGTH,
            field_type: TIFF_TYPE_LONG,
            count: 1,
            data: height.to_le_bytes().to_vec(),
        },
        IfdEntry {
            tag: TAG_BITS_PER_SAMPLE,
            field_type: TIFF_TYPE_SHORT,
            count: 3,
            data: [16u16, 16, 16]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect(),
        },
        IfdEntry {
            tag: TAG_COMPRESSION,
            field_type: TIFF_TYPE_SHORT,
            count: 1,
            data: 1u16.to_le_bytes().to_vec(),
        },
        IfdEntry {
            tag: TAG_PHOTOMETRIC_INTERPRETATION,
            field_type: TIFF_TYPE_SHORT,
            count: 1,
            data: 2u16.to_le_bytes().to_vec(),
        },
        IfdEntry {
            tag: TAG_STRIP_OFFSETS,
            field_type: TIFF_TYPE_LONG,
            count: strip_count,
            data: vec![0u8; strip_table_bytes],
        },
        IfdEntry {
            tag: TAG_ORIENTATION,
            field_type: TIFF_TYPE_SHORT,
            count: 1,
            data: 1u16.to_le_bytes().to_vec(),
        },
        IfdEntry {
            tag: TAG_SAMPLES_PER_PIXEL,
            field_type: TIFF_TYPE_SHORT,
            count: 1,
            data: 3u16.to_le_bytes().to_vec(),
        },
        IfdEntry {
            tag: TAG_ROWS_PER_STRIP,
            field_type: TIFF_TYPE_LONG,
            count: 1,
            data: layout.rows_per_strip.to_le_bytes().to_vec(),
        },
        IfdEntry {
            tag: TAG_STRIP_BYTE_COUNTS,
            field_type: TIFF_TYPE_LONG,
            count: strip_count,
            data: strip_counts_raw,
        },
        IfdEntry {
            tag: TAG_PLANAR_CONFIGURATION,
            field_type: TIFF_TYPE_SHORT,
            count: 1,
            data: 1u16.to_le_bytes().to_vec(),
        },
        IfdEntry {
            tag: TAG_SOFTWARE,
            field_type: TIFF_TYPE_ASCII,
            count: 5,
            data: b"rawr\0".to_vec(),
        },
        IfdEntry {
            tag: TAG_SAMPLE_FORMAT,
            field_type: TIFF_TYPE_SHORT,
            count: 3,
            data: [1u16, 1, 1]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect(),
        },
    ];

    if let Some(icc) = icc_profile.filter(|bytes| !bytes.is_empty()) {
        let icc_len = u32::try_from(icc.len()).map_err(|_| limit_error())?;
        entries.push(IfdEntry {
            tag: TAG_ICC_PROFILE,
            field_type: TIFF_TYPE_UNDEFINED,
            count: icc_len,
            data: icc.to_vec(),
        });
    }

    debug_assert!(entries.windows(2).all(|w| w[0].tag < w[1].tag));
    Ok(entries)
}

pub(super) fn build_header(
    width: u32,
    height: u32,
    icc_profile: Option<&[u8]>,
) -> io::Result<Vec<u8>> {
    let layout = strip_layout(width, height)?;
    let entries = build_entries(width, height, &layout, icc_profile)?;

    let ifd_start = 8usize;
    let data_area_start = ifd_start + 2 + entries.len() * 12 + 4;
    let strip_table_bytes = layout.strip_byte_counts.len() * 4;
    let icc_extra = icc_profile.map_or(0, <[u8]>::len);
    let mut header = Vec::with_capacity(data_area_start + strip_table_bytes * 2 + icc_extra + 64);

    header.extend_from_slice(b"II");
    header.extend_from_slice(&42u16.to_le_bytes());
    header.extend_from_slice(&(ifd_start as u32).to_le_bytes());
    header.extend_from_slice(&(entries.len() as u16).to_le_bytes());

    let mut data_offset = data_area_start;
    let mut data_area = Vec::new();
    let mut strip_offsets_loc: Option<(bool, usize)> = None;

    for entry in &entries {
        header.extend_from_slice(&entry.tag.to_le_bytes());
        header.extend_from_slice(&entry.field_type.to_le_bytes());
        header.extend_from_slice(&entry.count.to_le_bytes());

        if entry.data.len() <= 4 {
            if entry.tag == TAG_STRIP_OFFSETS {
                strip_offsets_loc = Some((true, header.len()));
            }
            let mut inline = [0u8; 4];
            inline[..entry.data.len()].copy_from_slice(&entry.data);
            header.extend_from_slice(&inline);
        } else {
            if !data_offset.is_multiple_of(2) {
                data_area.push(0);
                data_offset += 1;
            }
            if entry.tag == TAG_STRIP_OFFSETS {
                strip_offsets_loc = Some((false, data_area.len()));
            }
            let off = u32::try_from(data_offset).map_err(|_| limit_error())?;
            header.extend_from_slice(&off.to_le_bytes());
            data_area.extend_from_slice(&entry.data);
            data_offset = data_offset
                .checked_add(entry.data.len())
                .ok_or_else(limit_error)?;
            if !data_offset.is_multiple_of(2) {
                data_area.push(0);
                data_offset += 1;
            }
        }
    }

    header.extend_from_slice(&0u32.to_le_bytes());
    debug_assert_eq!(header.len(), data_area_start);
    header.extend_from_slice(&data_area);
    if !header.len().is_multiple_of(2) {
        header.push(0);
    }

    let pixel_offset = u32::try_from(header.len()).map_err(|_| limit_error())?;
    let total_bytes = u64::from(pixel_offset)
        .checked_add(layout.pixel_bytes)
        .ok_or_else(limit_error)?;
    if total_bytes > u64::from(u32::MAX) {
        return Err(limit_error());
    }

    let slot_start = match strip_offsets_loc {
        Some((true, pos)) => pos,
        Some((false, rel)) => data_area_start + rel,
        None => {
            return Err(io::Error::other(tr(
                "Missing StripOffsets entry in TIFF header.",
            )));
        }
    };
    let mut cursor = pixel_offset;
    for (i, &count) in layout.strip_byte_counts.iter().enumerate() {
        let pos = slot_start + i * 4;
        header[pos..pos + 4].copy_from_slice(&cursor.to_le_bytes());
        cursor = cursor.checked_add(count).ok_or_else(limit_error)?;
    }

    Ok(header)
}

/// Streams a full-resolution 16-bit sRGB Baseline TIFF directly to `out`.
///
/// The caller owns staging, atomic publication, and flush. Peak extra memory is
/// bounded by the small IFD header plus a single 384 KiB chunk conversion buffer.
pub(super) fn write_srgb16_tiff(
    out: &mut impl Write,
    frame: &LinearFrame,
    icc_profile: Option<&[u8]>,
    stop: &AtomicBool,
) -> io::Result<()> {
    cancelled_io(stop)?;
    let expected_pixels = (frame.width as usize).checked_mul(frame.height as usize);
    if frame.width == 0 || frame.height == 0 || expected_pixels != Some(frame.rgb.len()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            tr("Invalid TIFF image dimensions or pixel buffer length."),
        ));
    }

    let header = build_header(frame.width, frame.height, icc_profile)?;
    cancelled_io(stop)?;
    out.write_all(&header)?;

    let mut scratch = vec![0u8; frame.rgb.len().min(CHUNK_PIXELS) * BYTES_PER_PIXEL];
    for chunk in frame.rgb.chunks(CHUNK_PIXELS) {
        cancelled_io(stop)?;
        let out_slice = &mut scratch[..chunk.len() * BYTES_PER_PIXEL];
        out_slice
            .par_chunks_exact_mut(BYTES_PER_PIXEL)
            .zip(chunk.par_iter())
            .try_for_each(|(dst, &px)| {
                let [r, g, b] = rec2020_to_srgb_u16(px)?;
                dst[0..2].copy_from_slice(&r.to_le_bytes());
                dst[2..4].copy_from_slice(&g.to_le_bytes());
                dst[4..6].copy_from_slice(&b.to_le_bytes());
                Ok::<_, io::Error>(())
            })?;
        cancelled_io(stop)?;
        out.write_all(out_slice)?;
    }

    cancelled_io(stop)
}
