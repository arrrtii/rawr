//! Bounded classic TIFF IFD0 header inspection and conservative exact
//! DeepSkyStacker embedded-settings detection.

use super::{DssTiffError, check_cancel};
use rawr_core::Orientation;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::AtomicBool;

/// Exact TIFF `ImageDescription` written by DeepSkyStacker when adjustments are
/// embedded rather than applied to pixel values.
const DSS_EMBEDDED_DESCRIPTION: &str = "Picture saved with settings embedded.";

/// Maximum number of IFD0 entries parsed before declining the file.
const MAX_IFD_ENTRIES: usize = 1024;
/// Maximum byte length of inspected ASCII metadata tags (`Software`, `ImageDescription`, etc.).
const MAX_ASCII_TAG_BYTES: usize = 4096;

// Standard classic TIFF 6.0 tag IDs.
pub(super) const TAG_IMAGE_WIDTH: u16 = 256;
pub(super) const TAG_IMAGE_LENGTH: u16 = 257;
pub(super) const TAG_BITS_PER_SAMPLE: u16 = 258;
pub(super) const TAG_COMPRESSION: u16 = 259;
pub(super) const TAG_PHOTOMETRIC: u16 = 262;
pub(super) const TAG_FILL_ORDER: u16 = 266;
pub(super) const TAG_IMAGE_DESCRIPTION: u16 = 270;
pub(super) const TAG_MAKE: u16 = 271;
pub(super) const TAG_MODEL: u16 = 272;
pub(super) const TAG_STRIP_OFFSETS: u16 = 273;
pub(super) const TAG_ORIENTATION: u16 = 274;
pub(super) const TAG_SAMPLES_PER_PIXEL: u16 = 277;
pub(super) const TAG_ROWS_PER_STRIP: u16 = 278;
pub(super) const TAG_STRIP_BYTE_COUNTS: u16 = 279;
pub(super) const TAG_PLANAR_CONFIG: u16 = 284;
pub(super) const TAG_SOFTWARE: u16 = 305;
pub(super) const TAG_PREDICTOR: u16 = 317;
pub(super) const TAG_TILE_WIDTH: u16 = 322;
pub(super) const TAG_TILE_LENGTH: u16 = 323;
pub(super) const TAG_EXTRA_SAMPLES: u16 = 338;
pub(super) const TAG_SAMPLE_FORMAT: u16 = 339;
/// DeepSkyStacker private tag (`TIFFTAG_DSS_SETTINGSAPPLIED`): `0` = embedded, `1` = applied.
pub(super) const TAG_DSS_SETTINGS_APPLIED: u16 = 50003;

// TIFF field type codes.
const TYPE_BYTE: u16 = 1;
pub(super) const TYPE_ASCII: u16 = 2;
pub(super) const TYPE_SHORT: u16 = 3;
pub(super) const TYPE_LONG: u16 = 4;
const TYPE_SBYTE: u16 = 6;
const TYPE_SSHORT: u16 = 8;
const TYPE_SLONG: u16 = 9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Endian {
    Little,
    Big,
}

impl Endian {
    #[inline]
    pub(super) fn u16(self, bytes: [u8; 2]) -> u16 {
        match self {
            Self::Little => u16::from_le_bytes(bytes),
            Self::Big => u16::from_be_bytes(bytes),
        }
    }

    #[inline]
    pub(super) fn u32(self, bytes: [u8; 4]) -> u32 {
        match self {
            Self::Little => u32::from_le_bytes(bytes),
            Self::Big => u32::from_be_bytes(bytes),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct RawEntry {
    pub(super) field_type: u16,
    pub(super) count: u32,
    pub(super) value_bytes: [u8; 4],
}

#[derive(Debug)]
pub(super) struct DssTiffHeader {
    pub(super) endian: Endian,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) orientation: Orientation,
    pub(super) compression: u16,
    pub(super) planar_config: u16,
    pub(super) fill_order: u16,
    pub(super) predictor: u16,
    pub(super) has_tiles: bool,
    pub(super) rows_per_strip: Option<u32>,
    pub(super) strip_offsets: Option<RawEntry>,
    pub(super) strip_byte_counts: Option<RawEntry>,
    pub(super) software: String,
    pub(super) camera_make: Option<String>,
    pub(super) camera_model: Option<String>,
}

#[derive(Default)]
struct ParsedIfdEntries {
    width: Option<RawEntry>,
    height: Option<RawEntry>,
    bits_per_sample: Option<RawEntry>,
    compression: Option<RawEntry>,
    photometric: Option<RawEntry>,
    fill_order: Option<RawEntry>,
    image_description: Option<RawEntry>,
    make: Option<RawEntry>,
    model: Option<RawEntry>,
    strip_offsets: Option<RawEntry>,
    orientation: Option<RawEntry>,
    samples_per_pixel: Option<RawEntry>,
    rows_per_strip: Option<RawEntry>,
    strip_byte_counts: Option<RawEntry>,
    planar_config: Option<RawEntry>,
    software: Option<RawEntry>,
    predictor: Option<RawEntry>,
    sample_format: Option<RawEntry>,
    dss_settings_applied: Option<RawEntry>,
    has_tiles: bool,
    has_extra_samples: bool,
    has_duplicate_critical: bool,
}

pub(super) fn inspect_header(
    file: &mut File,
    file_len: u64,
    cancel: &AtomicBool,
) -> Result<Option<DssTiffHeader>, DssTiffError> {
    check_cancel(cancel)?;
    let Some((endian, table)) = read_classic_ifd0_table(file, file_len)? else {
        return Ok(None);
    };

    let entries = collect_ifd_entries(&table, endian);
    if entries.has_duplicate_critical || entries.has_extra_samples {
        return Ok(None);
    }

    // Validate cheap inline tags before seeking to out-of-line metadata strings.
    let (
        Some(width_e),
        Some(height_e),
        Some(bps_e),
        Some(photo_e),
        Some(spp_e),
        Some(sw_e),
        Some(desc_e),
    ) = (
        entries.width,
        entries.height,
        entries.bits_per_sample,
        entries.photometric,
        entries.samples_per_pixel,
        entries.software,
        entries.image_description,
    )
    else {
        return Ok(None);
    };

    let (Some(width), Some(height)) = (
        parse_single_u32(width_e, endian),
        parse_single_u32(height_e, endian),
    ) else {
        return Ok(None);
    };
    if parse_single_u16(spp_e, endian) != Some(3) || parse_single_u16(photo_e, endian) != Some(2) {
        return Ok(None);
    }
    if bps_e.field_type != TYPE_SHORT || bps_e.count != 3 {
        return Ok(None);
    }
    if let Some(applied_e) = entries.dss_settings_applied
        && parse_single_int_i64(applied_e, endian) != Some(0)
    {
        return Ok(None);
    }

    let Some(compression) = optional_u16(entries.compression, endian, 1) else {
        return Ok(None);
    };
    let Some(planar_config) =
        optional_u16(entries.planar_config, endian, 1).filter(|&v| v == 1 || v == 2)
    else {
        return Ok(None);
    };
    let Some(fill_order) = optional_u16(entries.fill_order, endian, 1) else {
        return Ok(None);
    };
    let Some(predictor) = optional_u16(entries.predictor, endian, 1) else {
        return Ok(None);
    };
    let Some(orientation_u16) = optional_u16(entries.orientation, endian, 1) else {
        return Ok(None);
    };
    let rows_per_strip = match entries.rows_per_strip {
        Some(e) => match parse_single_u32(e, endian) {
            Some(v) => Some(v),
            None => return Ok(None),
        },
        None => None,
    };

    check_cancel(cancel)?;
    let Some(software) = read_ascii_tag(file, file_len, endian, sw_e, true)? else {
        return Ok(None);
    };
    if !is_dss_software(&software) {
        return Ok(None);
    }

    let Some(description) = read_ascii_tag(file, file_len, endian, desc_e, true)? else {
        return Ok(None);
    };
    if description != DSS_EMBEDDED_DESCRIPTION {
        return Ok(None);
    }

    let Some(bps) = read_u16_array(file, file_len, endian, bps_e, 3)? else {
        return Ok(None);
    };
    if bps != [16, 16, 16] {
        return Ok(None);
    }

    if let Some(sf_e) = entries.sample_format {
        if sf_e.field_type != TYPE_SHORT || !matches!(sf_e.count, 1 | 3) {
            return Ok(None);
        }
        let Some(formats) = read_u16_array(file, file_len, endian, sf_e, 3)? else {
            return Ok(None);
        };
        if !formats.iter().all(|&f| f == 1) {
            return Ok(None);
        }
    }

    let camera_make = match entries.make {
        Some(e) => read_ascii_tag(file, file_len, endian, e, false)?
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty()),
        None => None,
    };
    let camera_model = match entries.model {
        Some(e) => read_ascii_tag(file, file_len, endian, e, false)?
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty()),
        None => None,
    };

    Ok(Some(DssTiffHeader {
        endian,
        width,
        height,
        orientation: Orientation::from_exif_u16(orientation_u16),
        compression,
        planar_config,
        fill_order,
        predictor,
        has_tiles: entries.has_tiles,
        rows_per_strip,
        strip_offsets: entries.strip_offsets,
        strip_byte_counts: entries.strip_byte_counts,
        software,
        camera_make,
        camera_model,
    }))
}

fn read_classic_ifd0_table(
    file: &mut File,
    file_len: u64,
) -> Result<Option<(Endian, Vec<u8>)>, DssTiffError> {
    if file_len < 8 {
        return Ok(None);
    }
    let mut hdr = [0u8; 8];
    file.read_exact(&mut hdr)?;
    let endian = match &hdr[0..2] {
        b"II" => Endian::Little,
        b"MM" => Endian::Big,
        _ => return Ok(None),
    };
    if endian.u16([hdr[2], hdr[3]]) != 42 {
        return Ok(None);
    }
    let ifd0_offset = u64::from(endian.u32([hdr[4], hdr[5], hdr[6], hdr[7]]));
    if ifd0_offset < 8 || ifd0_offset.checked_add(2).is_none_or(|end| end > file_len) {
        return Ok(None);
    }

    file.seek(SeekFrom::Start(ifd0_offset))?;
    let mut count_buf = [0u8; 2];
    file.read_exact(&mut count_buf)?;
    let entry_count = usize::from(endian.u16(count_buf));
    if entry_count == 0 || entry_count > MAX_IFD_ENTRIES {
        return Ok(None);
    }

    let table_bytes = entry_count * 12;
    if ifd0_offset
        .checked_add(2)
        .and_then(|v| v.checked_add(table_bytes as u64))
        .is_none_or(|end| end > file_len)
    {
        return Ok(None);
    }

    let mut table = Vec::new();
    table
        .try_reserve_exact(table_bytes)
        .map_err(|_| DssTiffError::Allocation { bytes: table_bytes })?;
    table.resize(table_bytes, 0);
    file.read_exact(&mut table)?;
    Ok(Some((endian, table)))
}

fn collect_ifd_entries(table: &[u8], endian: Endian) -> ParsedIfdEntries {
    let mut out = ParsedIfdEntries::default();
    for raw in table.as_chunks::<12>().0 {
        let tag = endian.u16([raw[0], raw[1]]);
        let entry = RawEntry {
            field_type: endian.u16([raw[2], raw[3]]),
            count: endian.u32([raw[4], raw[5], raw[6], raw[7]]),
            value_bytes: [raw[8], raw[9], raw[10], raw[11]],
        };
        let slot = match tag {
            TAG_IMAGE_WIDTH => &mut out.width,
            TAG_IMAGE_LENGTH => &mut out.height,
            TAG_BITS_PER_SAMPLE => &mut out.bits_per_sample,
            TAG_COMPRESSION => &mut out.compression,
            TAG_PHOTOMETRIC => &mut out.photometric,
            TAG_FILL_ORDER => &mut out.fill_order,
            TAG_IMAGE_DESCRIPTION => &mut out.image_description,
            TAG_STRIP_OFFSETS => &mut out.strip_offsets,
            TAG_ORIENTATION => &mut out.orientation,
            TAG_SAMPLES_PER_PIXEL => &mut out.samples_per_pixel,
            TAG_ROWS_PER_STRIP => &mut out.rows_per_strip,
            TAG_STRIP_BYTE_COUNTS => &mut out.strip_byte_counts,
            TAG_PLANAR_CONFIG => &mut out.planar_config,
            TAG_SOFTWARE => &mut out.software,
            TAG_PREDICTOR => &mut out.predictor,
            TAG_SAMPLE_FORMAT => &mut out.sample_format,
            TAG_DSS_SETTINGS_APPLIED => &mut out.dss_settings_applied,
            TAG_MAKE => {
                out.make.get_or_insert(entry);
                continue;
            }
            TAG_MODEL => {
                out.model.get_or_insert(entry);
                continue;
            }
            TAG_TILE_WIDTH | TAG_TILE_LENGTH => {
                out.has_tiles = true;
                continue;
            }
            TAG_EXTRA_SAMPLES => {
                out.has_extra_samples = true;
                continue;
            }
            _ => continue,
        };
        if slot.replace(entry).is_some() {
            out.has_duplicate_critical = true;
        }
    }
    out
}

fn optional_u16(entry: Option<RawEntry>, endian: Endian, default: u16) -> Option<u16> {
    match entry {
        Some(e) => parse_single_u16(e, endian),
        None => Some(default),
    }
}

fn parse_single_u16(entry: RawEntry, endian: Endian) -> Option<u16> {
    if entry.field_type == TYPE_SHORT && entry.count == 1 {
        Some(endian.u16([entry.value_bytes[0], entry.value_bytes[1]]))
    } else {
        None
    }
}

fn parse_single_u32(entry: RawEntry, endian: Endian) -> Option<u32> {
    if entry.count != 1 {
        return None;
    }
    match entry.field_type {
        TYPE_SHORT => Some(u32::from(
            endian.u16([entry.value_bytes[0], entry.value_bytes[1]]),
        )),
        TYPE_LONG => Some(endian.u32(entry.value_bytes)),
        _ => None,
    }
}

fn parse_single_int_i64(entry: RawEntry, endian: Endian) -> Option<i64> {
    if entry.count != 1 {
        return None;
    }
    match entry.field_type {
        TYPE_BYTE => Some(i64::from(entry.value_bytes[0])),
        TYPE_SHORT => Some(i64::from(
            endian.u16([entry.value_bytes[0], entry.value_bytes[1]]),
        )),
        TYPE_LONG => Some(i64::from(endian.u32(entry.value_bytes))),
        TYPE_SBYTE => Some(i64::from(entry.value_bytes[0] as i8)),
        TYPE_SSHORT => Some(i64::from(
            endian.u16([entry.value_bytes[0], entry.value_bytes[1]]) as i16,
        )),
        TYPE_SLONG => Some(i64::from(endian.u32(entry.value_bytes) as i32)),
        _ => None,
    }
}

fn read_entry_raw_bytes(
    file: &mut File,
    file_len: u64,
    endian: Endian,
    entry: RawEntry,
    elem_size: usize,
    max_bytes: usize,
) -> Result<Option<Vec<u8>>, DssTiffError> {
    let count = match usize::try_from(entry.count) {
        Ok(c) if c > 0 => c,
        _ => return Ok(None),
    };
    let Some(total_bytes) = count.checked_mul(elem_size) else {
        return Ok(None);
    };
    if total_bytes > max_bytes {
        return Ok(None);
    }

    let mut buf = Vec::new();
    buf.try_reserve_exact(total_bytes)
        .map_err(|_| DssTiffError::Allocation { bytes: total_bytes })?;
    buf.resize(total_bytes, 0);

    if total_bytes <= 4 {
        buf.copy_from_slice(&entry.value_bytes[..total_bytes]);
    } else {
        let offset = u64::from(endian.u32(entry.value_bytes));
        if offset
            .checked_add(total_bytes as u64)
            .is_none_or(|end| end > file_len)
        {
            return Ok(None);
        }
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut buf)?;
    }
    Ok(Some(buf))
}

fn read_ascii_tag(
    file: &mut File,
    file_len: u64,
    endian: Endian,
    entry: RawEntry,
    strict: bool,
) -> Result<Option<String>, DssTiffError> {
    if entry.field_type != TYPE_ASCII {
        return Ok(None);
    }
    let Some(mut bytes) =
        read_entry_raw_bytes(file, file_len, endian, entry, 1, MAX_ASCII_TAG_BYTES)?
    else {
        return Ok(None);
    };
    while bytes.last() == Some(&0) {
        bytes.pop();
    }
    if bytes.is_empty() {
        return Ok(None);
    }
    if strict && bytes.contains(&0) {
        return Ok(None);
    }
    if !strict && let Some(nul) = bytes.iter().position(|&b| b == 0) {
        bytes.truncate(nul);
    }
    match String::from_utf8(bytes) {
        Ok(text) => Ok(Some(text)),
        Err(_) => Ok(None),
    }
}

fn read_u16_array(
    file: &mut File,
    file_len: u64,
    endian: Endian,
    entry: RawEntry,
    max_elems: usize,
) -> Result<Option<Vec<u16>>, DssTiffError> {
    if entry.field_type != TYPE_SHORT {
        return Ok(None);
    }
    let max_bytes = max_elems.saturating_mul(2);
    let Some(bytes) = read_entry_raw_bytes(file, file_len, endian, entry, 2, max_bytes)? else {
        return Ok(None);
    };
    let values = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&chunk| endian.u16(chunk))
        .collect();
    Ok(Some(values))
}

pub(super) fn read_u32_array(
    file: &mut File,
    file_len: u64,
    endian: Endian,
    entry: RawEntry,
    max_elems: usize,
) -> Result<Option<Vec<u32>>, DssTiffError> {
    let elem_size = match entry.field_type {
        TYPE_SHORT => 2,
        TYPE_LONG => 4,
        _ => return Ok(None),
    };
    let Some(max_bytes) = max_elems.checked_mul(elem_size) else {
        return Ok(None);
    };
    let Some(bytes) = read_entry_raw_bytes(file, file_len, endian, entry, elem_size, max_bytes)?
    else {
        return Ok(None);
    };
    let count = bytes.len() / elem_size;
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| DssTiffError::Allocation {
            bytes: count * std::mem::size_of::<u32>(),
        })?;
    if elem_size == 2 {
        for &chunk in bytes.as_chunks::<2>().0 {
            out.push(u32::from(endian.u16(chunk)));
        }
    } else {
        for &chunk in bytes.as_chunks::<4>().0 {
            out.push(endian.u32(chunk));
        }
    }
    Ok(Some(out))
}

/// Conservative exact `Software` check matching `"DeepSkyStacker"` or
/// `"DeepSkyStacker <major>.<minor>[.<patch>...][ (Beta|RC|Alpha) <n>]"`.
pub(super) fn is_dss_software(software: &str) -> bool {
    if software == "DeepSkyStacker" {
        return true;
    }
    let Some(rest) = software.strip_prefix("DeepSkyStacker ") else {
        return false;
    };
    let mut parts = rest.split(' ');
    let Some(version) = parts.next() else {
        return false;
    };
    if !is_dotted_numeric_version(version) {
        return false;
    }
    match (parts.next(), parts.next(), parts.next()) {
        (None, None, None) => true,
        (Some(stage), Some(num), None)
            if matches!(stage, "Beta" | "RC" | "Alpha")
                && !num.is_empty()
                && num.bytes().all(|b| b.is_ascii_digit()) =>
        {
            true
        }
        _ => false,
    }
}

fn is_dotted_numeric_version(version: &str) -> bool {
    let mut segments = 0usize;
    for seg in version.split('.') {
        if seg.is_empty() || !seg.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        segments += 1;
    }
    segments >= 2
}
