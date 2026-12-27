//! Pure-Rust little-endian **Linear DNG 1.4** (`PhotometricInterpretation = 34892`)
//! encoder and file writer.
//!
//! Writes uncompressed 16-bit/channel chunky RGB linear pixel data in the scene-linear
//! **Rec.2020** working space, accompanied by standards-compliant DNG 1.4 colorimetric
//! tags (`ColorMatrix1` mapping CIE XYZ D50 -> Linear Rec.2020, `AsShotNeutral = [1, 1, 1]`,
//! `CalibrationIlluminant1 = 21 (D65)`), strictly ascending IFD tag IDs, optional XMP
//! (`Tag 700`), and optional ExifIFD (`Tag 34665`).

use crate::metadata::{
    ExportSourceMetadata, f64_to_rational, format_exif_datetime, parse_shutter_speed_rational,
};
use crate::{ExportError, build_xmp_packet};
use half::f16;
use rawr_color::{BRADFORD_D50_TO_D65, SRGB_TO_REC2020, XYZ_D65_TO_REC2020, srgb_to_linear};
use rayon::prelude::*;
use std::fs;
use std::path::Path;

// TIFF field types
const TIFF_TYPE_BYTE: u16 = 1;
const TIFF_TYPE_ASCII: u16 = 2;
const TIFF_TYPE_SHORT: u16 = 3;
const TIFF_TYPE_LONG: u16 = 4;
const TIFF_TYPE_RATIONAL: u16 = 5;
const TIFF_TYPE_SRATIONAL: u16 = 10;

// Baseline TIFF / IFD0 tags
const TAG_NEW_SUBFILE_TYPE: u16 = 254;
const TAG_IMAGE_WIDTH: u16 = 256;
const TAG_IMAGE_LENGTH: u16 = 257;
const TAG_BITS_PER_SAMPLE: u16 = 258;
const TAG_COMPRESSION: u16 = 259;
const TAG_PHOTOMETRIC_INTERPRETATION: u16 = 262;
const TAG_MAKE: u16 = 271;
const TAG_MODEL: u16 = 272;
const TAG_STRIP_OFFSETS: u16 = 273;
const TAG_ORIENTATION: u16 = 274;
const TAG_SAMPLES_PER_PIXEL: u16 = 277;
const TAG_ROWS_PER_STRIP: u16 = 278;
const TAG_STRIP_BYTE_COUNTS: u16 = 279;
const TAG_PLANAR_CONFIGURATION: u16 = 284;
const TAG_SOFTWARE: u16 = 305;
const TAG_DATE_TIME: u16 = 306;
const TAG_XMP: u16 = 700;
const TAG_EXIF_IFD: u16 = 34_665;

// ExifIFD tags
const TAG_EXPOSURE_TIME: u16 = 0x829A;
const TAG_F_NUMBER: u16 = 0x829D;
const TAG_ISO_SPEED_RATINGS: u16 = 0x8827;
const TAG_DATE_TIME_ORIGINAL: u16 = 0x9003;
const TAG_FOCAL_LENGTH: u16 = 0x920A;
const TAG_LENS_MODEL: u16 = 0xA434;

// DNG 1.4 tags
const TAG_DNG_VERSION: u16 = 50_706;
const TAG_DNG_BACKWARD_VERSION: u16 = 50_707;
const TAG_UNIQUE_CAMERA_MODEL: u16 = 50_708;
const TAG_BLACK_LEVEL: u16 = 50_714;
const TAG_WHITE_LEVEL: u16 = 50_717;
const TAG_COLOR_MATRIX_1: u16 = 50_721;
const TAG_AS_SHOT_NEUTRAL: u16 = 50_728;
const TAG_CALIBRATION_ILLUMINANT_1: u16 = 50_778;

const PHOTOMETRIC_LINEAR_RAW: u16 = 34_892;
const CALIBRATION_ILLUMINANT_D65: u16 = 21;
const COLOR_MATRIX_DENOM: i32 = 10_000;

#[derive(Debug, Clone)]
struct IfdEntry {
    tag: u16,
    field_type: u16,
    count: u32,
    data: Vec<u8>,
}

impl IfdEntry {
    fn bytes(tag: u16, values: &[u8]) -> Self {
        Self {
            tag,
            field_type: TIFF_TYPE_BYTE,
            count: values.len() as u32,
            data: values.to_vec(),
        }
    }

    fn ascii(tag: u16, value: &str) -> Self {
        let mut bytes: Vec<u8> = value.bytes().filter(|&b| b != 0).collect();
        bytes.push(0);
        Self {
            tag,
            field_type: TIFF_TYPE_ASCII,
            count: bytes.len() as u32,
            data: bytes,
        }
    }

    fn short(tag: u16, value: u16) -> Self {
        Self {
            tag,
            field_type: TIFF_TYPE_SHORT,
            count: 1,
            data: value.to_le_bytes().to_vec(),
        }
    }

    fn shorts(tag: u16, values: &[u16]) -> Self {
        let mut data = Vec::with_capacity(values.len() * 2);
        for &v in values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            tag,
            field_type: TIFF_TYPE_SHORT,
            count: values.len() as u32,
            data,
        }
    }

    fn long(tag: u16, value: u32) -> Self {
        Self {
            tag,
            field_type: TIFF_TYPE_LONG,
            count: 1,
            data: value.to_le_bytes().to_vec(),
        }
    }

    fn longs(tag: u16, values: &[u32]) -> Self {
        let mut data = Vec::with_capacity(values.len() * 4);
        for &v in values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            tag,
            field_type: TIFF_TYPE_LONG,
            count: values.len() as u32,
            data,
        }
    }

    fn rationals(tag: u16, values: &[(u32, u32)]) -> Self {
        let mut data = Vec::with_capacity(values.len() * 8);
        for &(num, den) in values {
            data.extend_from_slice(&num.to_le_bytes());
            data.extend_from_slice(&den.to_le_bytes());
        }
        Self {
            tag,
            field_type: TIFF_TYPE_RATIONAL,
            count: values.len() as u32,
            data,
        }
    }

    fn srationals(tag: u16, values: &[(i32, i32)]) -> Self {
        let mut data = Vec::with_capacity(values.len() * 8);
        for &(num, den) in values {
            data.extend_from_slice(&num.to_le_bytes());
            data.extend_from_slice(&den.to_le_bytes());
        }
        Self {
            tag,
            field_type: TIFF_TYPE_SRATIONAL,
            count: values.len() as u32,
            data,
        }
    }
}

/// Computes the 3×3 DNG `ColorMatrix1` mapping **CIE XYZ (D50) -> Linear Rec.2020**
/// as 9 signed rational `(numerator, denominator)` pairs in row-major order.
pub fn rec2020_color_matrix1_srationals() -> [(i32, i32); 9] {
    // DNG ColorMatrix1 maps XYZ (D50 PCS) -> Camera/LinearRGB.
    // Since linear Rec.2020 is D65-referenced: XYZ_D50 -> XYZ_D65 (Bradford) -> Linear Rec.2020.
    let xyz_d50_to_rec2020 = XYZ_D65_TO_REC2020.mul_mat(&BRADFORD_D50_TO_D65);
    let m = xyz_d50_to_rec2020.0;
    let scale = f64::from(COLOR_MATRIX_DENOM);
    let mut out = [(0i32, COLOR_MATRIX_DENOM); 9];
    for r in 0..3 {
        for c in 0..3 {
            let num = (f64::from(m[r][c]) * scale).round() as i32;
            out[r * 3 + c] = (num, COLOR_MATRIX_DENOM);
        }
    }
    out
}

/// Converts a 16-bit sRGB RGBA buffer (`[0, 65535]`) into a scene-linear Rec.2020 RGB16 buffer.
pub(crate) fn srgb_rgba16_to_linear_rec2020_rgb16(rgba16_srgb: &[u16]) -> Vec<u16> {
    let pixel_count = rgba16_srgb.len() / 4;
    let mut rgb = vec![0u16; pixel_count * 3];
    rgb.par_chunks_exact_mut(3)
        .zip(rgba16_srgb.par_chunks_exact(4))
        .for_each(|(dst, src)| {
            let r_lin = srgb_to_linear(f32::from(src[0]) / 65_535.0);
            let g_lin = srgb_to_linear(f32::from(src[1]) / 65_535.0);
            let b_lin = srgb_to_linear(f32::from(src[2]) / 65_535.0);
            let rec2020 = SRGB_TO_REC2020.mul_vec([r_lin, g_lin, b_lin]);
            dst[0] = (rec2020[0].clamp(0.0, 1.0) * 65_535.0).round() as u16;
            dst[1] = (rec2020[1].clamp(0.0, 1.0) * 65_535.0).round() as u16;
            dst[2] = (rec2020[2].clamp(0.0, 1.0) * 65_535.0).round() as u16;
        });
    rgb
}

/// Encodes a 16-bit scene-linear Rec.2020 RGB image into a standards-compliant
/// little-endian **Linear DNG 1.4** binary buffer.
pub fn encode_linear_dng_rgb16(
    width: u32,
    height: u32,
    rgb16_linear_rec2020: &[u16],
    metadata: Option<&ExportSourceMetadata>,
    xmp_bytes: Option<&[u8]>,
) -> Result<Vec<u8>, ExportError> {
    let expected_samples = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(3);
    if width == 0 || height == 0 || rgb16_linear_rec2020.len() != expected_samples {
        return Err(ExportError::InvalidBuffer {
            width,
            height,
            expected: expected_samples,
            actual: rgb16_linear_rec2020.len(),
        });
    }

    let pixel_byte_count = expected_samples
        .checked_mul(2)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| {
            ExportError::Container("Linear DNG pixel payload exceeds 32-bit TIFF limit".to_owned())
        })?;

    let make = metadata
        .and_then(|m| m.make.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let model = metadata
        .and_then(|m| m.model.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let exif_date = metadata
        .and_then(|m| m.capture_date.as_deref())
        .and_then(format_exif_datetime);
    let unique_camera_model = match (make, model) {
        (Some(mk), Some(md)) => {
            if md
                .to_ascii_lowercase()
                .starts_with(&mk.to_ascii_lowercase())
            {
                md.to_owned()
            } else {
                format!("{mk} {md}")
            }
        }
        (None, Some(md)) => md.to_owned(),
        (Some(mk), None) => mk.to_owned(),
        (None, None) => "rawr Linear Rec.2020".to_owned(),
    };

    // Build optional ExifIFD from exposure metadata.
    let exif_entries = metadata
        .map(|m| build_exif_subifd_entries(m, exif_date.as_deref()))
        .unwrap_or_default();

    let mut ifd0: Vec<IfdEntry> = Vec::with_capacity(28);
    ifd0.push(IfdEntry::long(TAG_NEW_SUBFILE_TYPE, 0));
    ifd0.push(IfdEntry::long(TAG_IMAGE_WIDTH, width));
    ifd0.push(IfdEntry::long(TAG_IMAGE_LENGTH, height));
    ifd0.push(IfdEntry::shorts(TAG_BITS_PER_SAMPLE, &[16, 16, 16]));
    ifd0.push(IfdEntry::short(TAG_COMPRESSION, 1)); // Uncompressed
    ifd0.push(IfdEntry::short(
        TAG_PHOTOMETRIC_INTERPRETATION,
        PHOTOMETRIC_LINEAR_RAW,
    ));
    if let Some(mk) = make {
        ifd0.push(IfdEntry::ascii(TAG_MAKE, mk));
    }
    if let Some(md) = model {
        ifd0.push(IfdEntry::ascii(TAG_MODEL, md));
    }
    // StripOffsets placeholder; backpatched once header + IFDs are laid out.
    ifd0.push(IfdEntry::long(TAG_STRIP_OFFSETS, 0));
    ifd0.push(IfdEntry::short(TAG_ORIENTATION, 1));
    ifd0.push(IfdEntry::short(TAG_SAMPLES_PER_PIXEL, 3));
    ifd0.push(IfdEntry::long(TAG_ROWS_PER_STRIP, height));
    ifd0.push(IfdEntry::long(TAG_STRIP_BYTE_COUNTS, pixel_byte_count));
    ifd0.push(IfdEntry::short(TAG_PLANAR_CONFIGURATION, 1));
    ifd0.push(IfdEntry::ascii(TAG_SOFTWARE, "rawr"));
    if let Some(ref dt) = exif_date {
        ifd0.push(IfdEntry::ascii(TAG_DATE_TIME, dt));
    }
    if let Some(xmp) = xmp_bytes.filter(|b| !b.is_empty()) {
        ifd0.push(IfdEntry::bytes(TAG_XMP, xmp));
    }
    if !exif_entries.is_empty() {
        // ExifIFD pointer placeholder; backpatched below.
        ifd0.push(IfdEntry::long(TAG_EXIF_IFD, 0));
    }
    ifd0.push(IfdEntry::bytes(TAG_DNG_VERSION, &[1, 4, 0, 0]));
    ifd0.push(IfdEntry::bytes(TAG_DNG_BACKWARD_VERSION, &[1, 1, 0, 0]));
    ifd0.push(IfdEntry::ascii(
        TAG_UNIQUE_CAMERA_MODEL,
        &unique_camera_model,
    ));
    ifd0.push(IfdEntry::longs(TAG_BLACK_LEVEL, &[0, 0, 0]));
    ifd0.push(IfdEntry::longs(TAG_WHITE_LEVEL, &[65_535, 65_535, 65_535]));
    ifd0.push(IfdEntry::srationals(
        TAG_COLOR_MATRIX_1,
        &rec2020_color_matrix1_srationals(),
    ));
    ifd0.push(IfdEntry::rationals(
        TAG_AS_SHOT_NEUTRAL,
        &[(1, 1), (1, 1), (1, 1)],
    ));
    ifd0.push(IfdEntry::short(
        TAG_CALIBRATION_ILLUMINANT_1,
        CALIBRATION_ILLUMINANT_D65,
    ));

    // Strictly ascending tag IDs are mandated by the TIFF 6.0 and DNG 1.4 specs.
    ifd0.sort_by_key(|e| e.tag);
    debug_assert!(ifd0.windows(2).all(|w| w[0].tag < w[1].tag));

    let xmp_len = xmp_bytes.map_or(0, <[u8]>::len);
    let mut out = Vec::with_capacity(1024 + xmp_len + pixel_byte_count as usize);

    // Little-endian TIFF header: "II", magic 42, IFD0 offset = 8.
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());

    let (strip_offset_slot, exif_ptr_slot) = write_ifd_le(
        &mut out,
        &ifd0,
        Some(TAG_STRIP_OFFSETS),
        if exif_entries.is_empty() {
            None
        } else {
            Some(TAG_EXIF_IFD)
        },
    )?;

    if !exif_entries.is_empty() {
        pad_to_word(&mut out);
        let exif_ifd_offset = u32::try_from(out.len()).map_err(|_| {
            ExportError::Container("Linear DNG ExifIFD offset exceeds 4 GiB".to_owned())
        })?;
        if let Some(slot) = exif_ptr_slot {
            out[slot..slot + 4].copy_from_slice(&exif_ifd_offset.to_le_bytes());
        }
        write_ifd_le(&mut out, &exif_entries, None, None)?;
    }

    pad_to_word(&mut out);
    let pixel_offset = u32::try_from(out.len()).map_err(|_| {
        ExportError::Container("Linear DNG pixel data offset exceeds 4 GiB".to_owned())
    })?;
    let total_size = out
        .len()
        .checked_add(pixel_byte_count as usize)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| {
            ExportError::Container("Linear DNG total file size exceeds 4 GiB".to_owned())
        })?;
    let _ = total_size;

    if let Some(slot) = strip_offset_slot {
        out[slot..slot + 4].copy_from_slice(&pixel_offset.to_le_bytes());
    }

    for &sample in rgb16_linear_rec2020 {
        out.extend_from_slice(&sample.to_le_bytes());
    }

    Ok(out)
}

/// Encodes a 16-bit linear Rec.2020 RGB buffer as a **Linear DNG 1.4** file and writes it
/// atomically to `path`.
pub fn write_linear_dng_rgb16(
    path: &Path,
    width: u32,
    height: u32,
    rgb16_linear_rec2020: &[u16],
    metadata: Option<&ExportSourceMetadata>,
    xmp_bytes: Option<&[u8]>,
) -> Result<(), ExportError> {
    let bytes = encode_linear_dng_rgb16(width, height, rgb16_linear_rec2020, metadata, xmp_bytes)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    rawr_platform::atomic_create_new_bytes(path, &bytes, rawr_platform::Durability::Durable)
        .map_err(ExportError::Io)
}

/// Converts a scene-linear Rec.2020 IEEE-754 binary16 RGBA buffer (`rgba_f16`, 4 `u16` bits
/// per pixel, matching `wgpu` `Rgba16Float` readbacks) into 16-bit linear Rec.2020 RGB and
/// atomically writes a standards-compliant **Linear DNG 1.4** file to `path`.
pub fn write_linear_dng_from_linear_rec2020_f16(
    path: &Path,
    width: u32,
    height: u32,
    rgba_f16: &[u16],
    metadata: Option<&ExportSourceMetadata>,
) -> Result<(), ExportError> {
    let expected = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    if width == 0 || height == 0 || rgba_f16.len() != expected {
        return Err(ExportError::InvalidBuffer {
            width,
            height,
            expected,
            actual: rgba_f16.len(),
        });
    }

    let pixel_count = (width as usize) * (height as usize);
    let mut rgb16 = vec![0u16; pixel_count * 3];
    rgb16
        .par_chunks_exact_mut(3)
        .zip(rgba_f16.par_chunks_exact(4))
        .for_each(|(dst, src)| {
            dst[0] = f16_bits_to_linear_u16(src[0]);
            dst[1] = f16_bits_to_linear_u16(src[1]);
            dst[2] = f16_bits_to_linear_u16(src[2]);
        });

    let xmp_bytes = metadata.and_then(build_xmp_packet);
    write_linear_dng_rgb16(path, width, height, &rgb16, metadata, xmp_bytes.as_deref())
}

#[inline]
fn f16_bits_to_linear_u16(bits: u16) -> u16 {
    let v = f16::from_bits(bits).to_f32();
    if v.is_nan() || v <= 0.0 {
        0
    } else if v >= 1.0 {
        u16::MAX
    } else {
        (v * 65_535.0).round() as u16
    }
}

fn build_exif_subifd_entries(
    meta: &ExportSourceMetadata,
    exif_date: Option<&str>,
) -> Vec<IfdEntry> {
    let mut entries = Vec::new();
    if let Some((num, den)) = meta
        .shutter_speed
        .as_deref()
        .and_then(parse_shutter_speed_rational)
    {
        entries.push(IfdEntry::rationals(TAG_EXPOSURE_TIME, &[(num, den)]));
    }
    if let Some((num, den)) = meta
        .aperture
        .filter(|v| v.is_finite() && *v > 0.0)
        .and_then(|v| f64_to_rational(f64::from(v), 100))
    {
        entries.push(IfdEntry::rationals(TAG_F_NUMBER, &[(num, den)]));
    }
    if let Some(iso) = meta
        .iso
        .filter(|&v| v > 0)
        .map(|v| v.min(u32::from(u16::MAX)) as u16)
    {
        entries.push(IfdEntry::short(TAG_ISO_SPEED_RATINGS, iso));
    }
    if let Some(dt) = exif_date {
        entries.push(IfdEntry::ascii(TAG_DATE_TIME_ORIGINAL, dt));
    }
    if let Some((num, den)) = meta
        .focal_length_mm
        .filter(|v| v.is_finite() && *v > 0.0)
        .and_then(|v| f64_to_rational(f64::from(v), 100))
    {
        entries.push(IfdEntry::rationals(TAG_FOCAL_LENGTH, &[(num, den)]));
    }
    if let Some(lens) = meta
        .lens
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        entries.push(IfdEntry::ascii(TAG_LENS_MODEL, lens));
    }
    entries.sort_by_key(|e| e.tag);
    debug_assert!(entries.windows(2).all(|w| w[0].tag < w[1].tag));
    entries
}

fn write_ifd_le(
    out: &mut Vec<u8>,
    entries: &[IfdEntry],
    track_tag_a: Option<u16>,
    track_tag_b: Option<u16>,
) -> Result<(Option<usize>, Option<usize>), ExportError> {
    pad_to_word(out);
    let ifd_start = out.len();
    let count = u16::try_from(entries.len())
        .map_err(|_| ExportError::Container("TIFF IFD entry count exceeds u16::MAX".to_owned()))?;
    out.extend_from_slice(&count.to_le_bytes());

    let table_len = 2 + entries.len() * 12 + 4;
    let mut data_offset = ifd_start + table_len;
    let mut data_area: Vec<u8> = Vec::new();
    let mut tracked_a = None;
    let mut tracked_b = None;

    for entry in entries {
        out.extend_from_slice(&entry.tag.to_le_bytes());
        out.extend_from_slice(&entry.field_type.to_le_bytes());
        out.extend_from_slice(&entry.count.to_le_bytes());

        let slot = out.len();
        if track_tag_a == Some(entry.tag) {
            tracked_a = Some(slot);
        }
        if track_tag_b == Some(entry.tag) {
            tracked_b = Some(slot);
        }

        if entry.data.len() <= 4 {
            let mut inline = [0u8; 4];
            inline[..entry.data.len()].copy_from_slice(&entry.data);
            out.extend_from_slice(&inline);
        } else {
            if !data_offset.is_multiple_of(2) {
                data_area.push(0);
                data_offset += 1;
            }
            let off_u32 = u32::try_from(data_offset).map_err(|_| {
                ExportError::Container("TIFF out-of-line tag offset exceeds 4 GiB".to_owned())
            })?;
            out.extend_from_slice(&off_u32.to_le_bytes());
            data_area.extend_from_slice(&entry.data);
            data_offset += entry.data.len();
            if !data_offset.is_multiple_of(2) {
                data_area.push(0);
                data_offset += 1;
            }
        }
    }

    // next_ifd = 0
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&data_area);

    Ok((tracked_a, tracked_b))
}

#[inline]
fn pad_to_word(buf: &mut Vec<u8>) {
    if !buf.len().is_multiple_of(2) {
        buf.push(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rawr_color::{Mat3, camera_to_rec2020_from_xyz_d50};
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    static DNG_TEST_COUNTER: AtomicU64 = AtomicU64::new(1);

    #[derive(Debug)]
    struct ParsedTag {
        tag: u16,
        field_type: u16,
        count: u32,
        value_or_offset: u32,
        inline: [u8; 4],
    }

    fn parse_ifd0_le(buf: &[u8]) -> Vec<ParsedTag> {
        assert!(buf.len() >= 10);
        assert_eq!(&buf[0..4], b"II\x2A\x00", "DNG must have II*\\0 magic");
        let ifd0_off = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
        let count = u16::from_le_bytes(buf[ifd0_off..ifd0_off + 2].try_into().unwrap()) as usize;
        let mut tags = Vec::with_capacity(count);
        for i in 0..count {
            let pos = ifd0_off + 2 + i * 12;
            let tag = u16::from_le_bytes(buf[pos..pos + 2].try_into().unwrap());
            let field_type = u16::from_le_bytes(buf[pos + 2..pos + 4].try_into().unwrap());
            let val_count = u32::from_le_bytes(buf[pos + 4..pos + 8].try_into().unwrap());
            let value_or_offset = u32::from_le_bytes(buf[pos + 8..pos + 12].try_into().unwrap());
            let inline: [u8; 4] = buf[pos + 8..pos + 12].try_into().unwrap();
            tags.push(ParsedTag {
                tag,
                field_type,
                count: val_count,
                value_or_offset,
                inline,
            });
        }
        tags
    }

    #[test]
    fn linear_dng_1_4_structure_tags_matrix_xmp_and_payload() {
        let (w, h) = (16u32, 12u32);
        let mut rgb16 = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                rgb16.push((x * 4000) as u16);
                rgb16.push((y * 5000) as u16);
                rgb16.push(((x + y) * 2000) as u16);
            }
        }
        let meta = ExportSourceMetadata {
            make: Some("Leica".to_owned()),
            model: Some("M11".to_owned()),
            lens: Some("Summilux-M 50mm f/1.4 ASPH".to_owned()),
            iso: Some(64),
            aperture: Some(2.0),
            focal_length_mm: Some(50.0),
            shutter_speed: Some("1/250s".to_owned()),
            capture_date: Some("2026-11-20 09:15:00".to_owned()),
            title: Some("Alpine Ridge".to_owned()),
            rating: 5,
            ..Default::default()
        };
        let xmp = build_xmp_packet(&meta).expect("XMP packet builds");

        let dng = encode_linear_dng_rgb16(w, h, &rgb16, Some(&meta), Some(&xmp))
            .expect("Linear DNG 1.4 encodes");

        let tags = parse_ifd0_le(&dng);
        // Strictly ascending tag IDs.
        assert!(
            tags.windows(2).all(|pair| pair[0].tag < pair[1].tag),
            "IFD0 tags must be strictly ascending: {:?}",
            tags.iter().map(|t| t.tag).collect::<Vec<_>>()
        );

        let by_id: BTreeMap<u16, &ParsedTag> = tags.iter().map(|t| (t.tag, t)).collect();

        // Dimensions & LinearRaw photometric
        assert_eq!(by_id[&TAG_IMAGE_WIDTH].value_or_offset, w);
        assert_eq!(by_id[&TAG_IMAGE_LENGTH].value_or_offset, h);
        assert_eq!(
            u16::from_le_bytes(by_id[&TAG_COMPRESSION].inline[0..2].try_into().unwrap()),
            1
        );
        assert_eq!(
            u16::from_le_bytes(
                by_id[&TAG_PHOTOMETRIC_INTERPRETATION].inline[0..2]
                    .try_into()
                    .unwrap()
            ),
            34_892
        );
        assert_eq!(
            u16::from_le_bytes(
                by_id[&TAG_SAMPLES_PER_PIXEL].inline[0..2]
                    .try_into()
                    .unwrap()
            ),
            3
        );
        assert_eq!(
            u16::from_le_bytes(by_id[&TAG_ORIENTATION].inline[0..2].try_into().unwrap()),
            1
        );
        assert_eq!(
            u16::from_le_bytes(
                by_id[&TAG_PLANAR_CONFIGURATION].inline[0..2]
                    .try_into()
                    .unwrap()
            ),
            1
        );

        // DNGVersion = [1, 4, 0, 0] and DNGBackwardVersion = [1, 1, 0, 0]
        assert_eq!(by_id[&TAG_DNG_VERSION].field_type, TIFF_TYPE_BYTE);
        assert_eq!(by_id[&TAG_DNG_VERSION].count, 4);
        assert_eq!(by_id[&TAG_DNG_VERSION].inline, [1, 4, 0, 0]);
        assert_eq!(by_id[&TAG_DNG_BACKWARD_VERSION].inline, [1, 1, 0, 0]);

        // CalibrationIlluminant1 = 21 (D65)
        assert_eq!(
            u16::from_le_bytes(
                by_id[&TAG_CALIBRATION_ILLUMINANT_1].inline[0..2]
                    .try_into()
                    .unwrap()
            ),
            21
        );

        // ColorMatrix1: 9 SRATIONALs mapping XYZ D50 -> Linear Rec.2020
        let cm1_tag = by_id[&TAG_COLOR_MATRIX_1];
        assert_eq!(cm1_tag.field_type, TIFF_TYPE_SRATIONAL);
        assert_eq!(cm1_tag.count, 9);
        let cm1_off = cm1_tag.value_or_offset as usize;
        let mut cm1 = [[0.0f32; 3]; 3];
        for i in 0..9 {
            let num = i32::from_le_bytes(
                dng[cm1_off + i * 8..cm1_off + i * 8 + 4]
                    .try_into()
                    .unwrap(),
            );
            let den = i32::from_le_bytes(
                dng[cm1_off + i * 8 + 4..cm1_off + i * 8 + 8]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!(den, COLOR_MATRIX_DENOM);
            cm1[i / 3][i % 3] = num as f32 / den as f32;
        }
        // Round-trip via rawr_color::camera_to_rec2020_from_xyz_d50 must yield Identity!
        let recovered = camera_to_rec2020_from_xyz_d50(cm1);
        for (r, row) in recovered.0.iter().enumerate() {
            for (c, &val) in row.iter().enumerate() {
                assert!(
                    (val - Mat3::IDENTITY.0[r][c]).abs() < 1e-3,
                    "ColorMatrix1 roundtrip mismatch at [{r}][{c}]: got {val}, expected {}",
                    Mat3::IDENTITY.0[r][c]
                );
            }
        }

        // AsShotNeutral = [1/1, 1/1, 1/1]
        let asn_tag = by_id[&TAG_AS_SHOT_NEUTRAL];
        assert_eq!(asn_tag.field_type, TIFF_TYPE_RATIONAL);
        assert_eq!(asn_tag.count, 3);
        let asn_off = asn_tag.value_or_offset as usize;
        for i in 0..3 {
            let num = u32::from_le_bytes(
                dng[asn_off + i * 8..asn_off + i * 8 + 4]
                    .try_into()
                    .unwrap(),
            );
            let den = u32::from_le_bytes(
                dng[asn_off + i * 8 + 4..asn_off + i * 8 + 8]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!((num, den), (1, 1));
        }

        // XMP tag 700 embedded cleanly
        let xmp_tag = by_id[&TAG_XMP];
        assert_eq!(xmp_tag.field_type, TIFF_TYPE_BYTE);
        let xmp_off = xmp_tag.value_or_offset as usize;
        let embedded_xmp = &dng[xmp_off..xmp_off + xmp_tag.count as usize];
        assert_eq!(embedded_xmp, xmp.as_slice());

        // ExifIFD pointer present and valid
        let exif_off = by_id[&TAG_EXIF_IFD].value_or_offset as usize;
        assert_eq!(exif_off % 2, 0);
        let exif_count = u16::from_le_bytes(dng[exif_off..exif_off + 2].try_into().unwrap());
        assert_eq!(exif_count, 6);

        // Pixel payload offset and exact byte count
        let strip_off = by_id[&TAG_STRIP_OFFSETS].value_or_offset as usize;
        let strip_bytes = by_id[&TAG_STRIP_BYTE_COUNTS].value_or_offset as usize;
        assert_eq!(strip_bytes, (w * h * 3 * 2) as usize);
        assert_eq!(strip_off + strip_bytes, dng.len());

        // Verify roundtrip pixel samples
        let payload = &dng[strip_off..strip_off + strip_bytes];
        for (idx, &expected_sample) in rgb16.iter().enumerate() {
            let actual = u16::from_le_bytes(payload[idx * 2..idx * 2 + 2].try_into().unwrap());
            assert_eq!(actual, expected_sample);
        }
    }

    #[test]
    fn write_linear_dng_from_linear_rec2020_f16_handles_special_values_and_writes_file() {
        let dir = std::env::temp_dir().join(format!(
            "rawr_dng_f16_test_{}_{}",
            std::process::id(),
            DNG_TEST_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let path = dir.join("enhanced.dng");

        let pixels_f16: Vec<u16> = vec![
            // Pixel 0: pure black + alpha
            f16::from_f32(0.0).to_bits(),
            f16::from_f32(-0.5).to_bits(), // negative clamped to 0
            f16::NAN.to_bits(),            // NaN clamped to 0
            f16::from_f32(1.0).to_bits(),
            // Pixel 1: mid-gray 0.5, HDR >1.0 clamped to 1.0, +Inf clamped to 1.0
            f16::from_f32(0.5).to_bits(),
            f16::from_f32(1.75).to_bits(),
            f16::INFINITY.to_bits(),
            f16::from_f32(1.0).to_bits(),
        ];

        write_linear_dng_from_linear_rec2020_f16(&path, 2, 1, &pixels_f16, None)
            .expect("f16 Linear DNG write succeeds");
        let bytes = fs::read(&path).unwrap();
        let tags = parse_ifd0_le(&bytes);
        let by_id: BTreeMap<u16, &ParsedTag> = tags.iter().map(|t| (t.tag, t)).collect();
        let strip_off = by_id[&TAG_STRIP_OFFSETS].value_or_offset as usize;
        let strip_len = by_id[&TAG_STRIP_BYTE_COUNTS].value_or_offset as usize;
        assert_eq!(strip_len, 2 * 3 * 2);

        let samples: Vec<u16> = bytes[strip_off..strip_off + strip_len]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        assert_eq!(samples[0], 0);
        assert_eq!(samples[1], 0);
        assert_eq!(samples[2], 0);
        assert!((samples[3] as i32 - 32_768).abs() <= 1);
        assert_eq!(samples[4], 65_535);
        assert_eq!(samples[5], 65_535);

        let _ = fs::remove_dir_all(&dir);
    }
}
