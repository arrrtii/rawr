//! Pure-Rust EXIF TIFF & Adobe XMP metadata encoding, GPS stripping, and source
//! container EXIF extraction for color-managed export.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

/// Maximum EXIF payload size read from JPEG/PNG/WebP containers (8 MiB).
const MAX_EXIF_EXTRACT_BYTES: usize = 8 * 1024 * 1024;

/// TIFF ASCII data type (NUL-terminated 8-bit string).
const TIFF_TYPE_ASCII: u16 = 2;
/// TIFF SHORT data type (16-bit unsigned integer).
const TIFF_TYPE_SHORT: u16 = 3;
/// TIFF LONG data type (32-bit unsigned integer).
const TIFF_TYPE_LONG: u16 = 4;
/// TIFF RATIONAL data type (two 32-bit unsigned integers: numerator / denominator).
const TIFF_TYPE_RATIONAL: u16 = 5;

// IFD0 tags
const TAG_IMAGE_DESCRIPTION: u16 = 0x010E;
const TAG_MAKE: u16 = 0x010F;
const TAG_MODEL: u16 = 0x0110;
const TAG_SOFTWARE: u16 = 0x0131;
const TAG_DATE_TIME: u16 = 0x0132;
const TAG_EXIF_IFD_POINTER: u16 = 0x8769;
const TAG_GPS_INFO_IFD_POINTER: u16 = 0x8825;

// ExifIFD tags
const TAG_EXPOSURE_TIME: u16 = 0x829A;
const TAG_F_NUMBER: u16 = 0x829D;
const TAG_ISO_SPEED_RATINGS: u16 = 0x8827;
const TAG_DATE_TIME_ORIGINAL: u16 = 0x9003;
const TAG_FOCAL_LENGTH: u16 = 0x920A;
const TAG_LENS_MODEL: u16 = 0xA434;

/// Source photo metadata passed into the export pipeline for EXIF & XMP embedding.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExportSourceMetadata {
    pub make: Option<String>,
    pub model: Option<String>,
    pub lens: Option<String>,
    pub iso: Option<u32>,
    pub aperture: Option<f32>,
    pub focal_length_mm: Option<f32>,
    pub shutter_speed: Option<String>,
    pub capture_date: Option<String>,
    pub title: Option<String>,
    pub caption: Option<String>,
    pub keywords: Vec<String>,
    pub rating: u8,
    pub source_exif_raw: Option<Vec<u8>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TiffEndian {
    Little,
    Big,
}

impl TiffEndian {
    fn read_u16(self, buf: &[u8], offset: usize) -> Option<u16> {
        let end = offset.checked_add(2)?;
        let bytes: [u8; 2] = buf.get(offset..end)?.try_into().ok()?;
        Some(match self {
            Self::Little => u16::from_le_bytes(bytes),
            Self::Big => u16::from_be_bytes(bytes),
        })
    }

    fn read_u32(self, buf: &[u8], offset: usize) -> Option<u32> {
        let end = offset.checked_add(4)?;
        let bytes: [u8; 4] = buf.get(offset..end)?.try_into().ok()?;
        Some(match self {
            Self::Little => u32::from_le_bytes(bytes),
            Self::Big => u32::from_be_bytes(bytes),
        })
    }

    fn write_u16(self, buf: &mut [u8], offset: usize, value: u16) {
        let bytes = match self {
            Self::Little => value.to_le_bytes(),
            Self::Big => value.to_be_bytes(),
        };
        buf[offset..offset + 2].copy_from_slice(&bytes);
    }

    fn write_u32(self, buf: &mut [u8], offset: usize, value: u32) {
        let bytes = match self {
            Self::Little => value.to_le_bytes(),
            Self::Big => value.to_be_bytes(),
        };
        buf[offset..offset + 4].copy_from_slice(&bytes);
    }
}

/// Extracts raw TIFF/EXIF bytes from a JPEG, PNG, or WebP source file by walking
/// container segments/chunks with a strict 8 MiB payload cap, without decoding or
/// reading the entire image file into memory.
///
/// Returns `None` gracefully for RAW files, unsupported formats, missing files,
/// oversized EXIF blocks, or containers without an EXIF segment/chunk.
pub fn extract_source_exif_bytes(path: &Path) -> Option<Vec<u8>> {
    let file = File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    let mut header = [0u8; 12];
    let n = read_prefix(&mut reader, &mut header).ok()?;
    let hdr = &header[..n];

    if hdr.len() >= 2 && hdr[0] == 0xFF && hdr[1] == 0xD8 {
        extract_jpeg_exif(&mut reader)
    } else if hdr.len() >= 8 && hdr[..8] == [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A] {
        extract_png_exif(&mut reader)
    } else if hdr.len() >= 12 && &hdr[..4] == b"RIFF" && &hdr[8..12] == b"WEBP" {
        extract_webp_exif(&mut reader)
    } else {
        None
    }
}

fn read_prefix<R: Read>(reader: &mut R, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut total = 0usize;
    while total < buf.len() {
        match reader.read(&mut buf[total..])? {
            0 => break,
            k => total += k,
        }
    }
    Ok(total)
}

fn extract_jpeg_exif<R: Read + Seek>(reader: &mut R) -> Option<Vec<u8>> {
    const MAX_SEGMENTS: usize = 1024;
    reader.seek(SeekFrom::Start(2)).ok()?;

    let mut byte = [0u8; 1];
    for _ in 0..MAX_SEGMENTS {
        // Every JPEG segment must begin with a 0xFF marker prefix.
        reader.read_exact(&mut byte).ok()?;
        if byte[0] != 0xFF {
            return None;
        }
        // Skip any consecutive 0xFF fill bytes before the marker byte.
        let marker = loop {
            reader.read_exact(&mut byte).ok()?;
            if byte[0] != 0xFF {
                break byte[0];
            }
        };

        // SOS (0xDA), EOI (0xD9), or stuffed zero byte: stop before compressed image scan.
        if matches!(marker, 0x00 | 0xD9 | 0xDA) {
            return None;
        }
        // Standalone markers without a length field (TEM, RST0..RST7, SOI).
        if matches!(marker, 0x01 | 0xD0..=0xD8) {
            continue;
        }

        let mut len_buf = [0u8; 2];
        reader.read_exact(&mut len_buf).ok()?;
        let seg_len = u16::from_be_bytes(len_buf) as usize;
        if seg_len < 2 {
            return None;
        }
        let payload_len = seg_len - 2;

        if marker == 0xE1 && payload_len > 6 {
            let mut prefix = [0u8; 6];
            reader.read_exact(&mut prefix).ok()?;
            let remaining = payload_len - 6;
            if &prefix == b"Exif\0\0" {
                if remaining > MAX_EXIF_EXTRACT_BYTES {
                    return None;
                }
                let mut exif = vec![0u8; remaining];
                reader.read_exact(&mut exif).ok()?;
                return Some(exif);
            }
            reader.seek(SeekFrom::Current(remaining as i64)).ok()?;
        } else {
            reader.seek(SeekFrom::Current(payload_len as i64)).ok()?;
        }
    }
    None
}

fn extract_png_exif<R: Read + Seek>(reader: &mut R) -> Option<Vec<u8>> {
    const MAX_CHUNKS: usize = 8192;
    reader.seek(SeekFrom::Start(8)).ok()?;

    let mut hdr = [0u8; 8];
    for _ in 0..MAX_CHUNKS {
        reader.read_exact(&mut hdr).ok()?;
        let len = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let chunk_type = &hdr[4..8];

        if chunk_type == b"eXIf" {
            let len_usize = len as usize;
            if len_usize == 0 || len_usize > MAX_EXIF_EXTRACT_BYTES {
                return None;
            }
            let mut exif = vec![0u8; len_usize];
            reader.read_exact(&mut exif).ok()?;
            return Some(exif);
        }
        if chunk_type == b"IEND" {
            return None;
        }

        let skip = i64::from(len) + 4; // chunk data + CRC32
        reader.seek(SeekFrom::Current(skip)).ok()?;
    }
    None
}

fn extract_webp_exif<R: Read + Seek>(reader: &mut R) -> Option<Vec<u8>> {
    const MAX_CHUNKS: usize = 1024;
    reader.seek(SeekFrom::Start(12)).ok()?;

    let mut hdr = [0u8; 8];
    for _ in 0..MAX_CHUNKS {
        reader.read_exact(&mut hdr).ok()?;
        let fourcc = &hdr[0..4];
        let size = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);

        if fourcc == b"EXIF" {
            let size_usize = size as usize;
            if size_usize == 0 || size_usize > MAX_EXIF_EXTRACT_BYTES {
                return None;
            }
            let mut exif = vec![0u8; size_usize];
            reader.read_exact(&mut exif).ok()?;
            if exif.len() > 6
                && &exif[..6] == b"Exif\0\0"
                && detect_valid_tiff(&exif[6..]).is_some()
            {
                return Some(exif[6..].to_vec());
            }
            return Some(exif);
        }

        let padded = i64::from(size) + i64::from(size & 1);
        reader.seek(SeekFrom::Current(padded)).ok()?;
    }
    None
}

/// Builds a valid TIFF/EXIF payload from `meta`.
///
/// - When `meta.source_exif_raw` contains a valid TIFF header (`II*\0` or `MM\0*`):
///   - If `!strip_gps`, returns the raw TIFF payload verbatim.
///   - If `strip_gps`, parses IFD0 and cleanly removes any `GPSInfoIFDPointer`
///     (`0x8825`) entry in-place (preserving all camera/lens/exposure offsets and
///     updating the IFD0 entry count and `next_ifd` link).
/// - Otherwise synthesizes a little-endian EXIF TIFF (`II*\0` + IFD0 + optional
///   ExifIFD) from populated `meta` fields, returning `None` if no EXIF fields are set.
pub fn build_exif_payload(meta: &ExportSourceMetadata, strip_gps: bool) -> Option<Vec<u8>> {
    if let Some(raw) = meta.source_exif_raw.as_deref()
        && let Some(endian) = detect_valid_tiff(raw)
    {
        if !strip_gps {
            return Some(raw.to_vec());
        }
        if let Some(stripped) = strip_gps_from_tiff(raw, endian) {
            return Some(stripped);
        }
    }

    synthesize_exif_tiff(meta)
}

fn detect_valid_tiff(raw: &[u8]) -> Option<TiffEndian> {
    if raw.len() < 8 {
        return None;
    }
    let endian = match &raw[..4] {
        b"II\x2A\x00" => TiffEndian::Little,
        b"MM\x00\x2A" => TiffEndian::Big,
        _ => return None,
    };
    let ifd0_offset = endian.read_u32(raw, 4)? as usize;
    if ifd0_offset < 8 || ifd0_offset.checked_add(2)? > raw.len() {
        return None;
    }
    Some(endian)
}

/// Removes `GPSInfoIFDPointer` (`0x8825`) from IFD0 in-place so that all existing
/// TIFF offsets (ExifIFD, IFD1, MakerNotes, out-of-line values) remain valid.
fn strip_gps_from_tiff(raw: &[u8], endian: TiffEndian) -> Option<Vec<u8>> {
    let ifd0_offset = endian.read_u32(raw, 4)? as usize;
    let entry_count = endian.read_u16(raw, ifd0_offset)? as usize;
    let entries_start = ifd0_offset.checked_add(2)?;
    let entries_bytes = entry_count.checked_mul(12)?;
    let next_ifd_pos = entries_start.checked_add(entries_bytes)?;
    let ifd0_end = next_ifd_pos.checked_add(4)?;
    if ifd0_end > raw.len() {
        return None;
    }

    let mut kept_entries: Vec<[u8; 12]> = Vec::with_capacity(entry_count);
    let mut gps_ifd_offsets: Vec<usize> = Vec::new();
    let mut removed_any = false;

    for i in 0..entry_count {
        let pos = entries_start + i * 12;
        let entry: [u8; 12] = raw[pos..pos + 12].try_into().ok()?;
        let tag = endian.read_u16(&entry, 0)?;
        if tag == TAG_GPS_INFO_IFD_POINTER {
            removed_any = true;
            let field_type = endian.read_u16(&entry, 2)?;
            let count = endian.read_u32(&entry, 4)?;
            if field_type == TIFF_TYPE_LONG && count == 1 {
                let gps_off = endian.read_u32(&entry, 8)? as usize;
                gps_ifd_offsets.push(gps_off);
            }
        } else {
            kept_entries.push(entry);
        }
    }

    if !removed_any {
        return Some(raw.to_vec());
    }

    let next_ifd = endian.read_u32(raw, next_ifd_pos)?;
    let mut out = raw.to_vec();

    // Rewrite IFD0 header, remaining entries, and next_ifd pointer in-place.
    let new_count = u16::try_from(kept_entries.len()).ok()?;
    endian.write_u16(&mut out, ifd0_offset, new_count);
    for (idx, entry) in kept_entries.iter().enumerate() {
        let dst = entries_start + idx * 12;
        out[dst..dst + 12].copy_from_slice(entry);
    }
    let new_next_pos = entries_start + kept_entries.len() * 12;
    endian.write_u32(&mut out, new_next_pos, next_ifd);

    // Zero-fill the freed IFD0 slack bytes.
    let slack_start = new_next_pos + 4;
    if slack_start < ifd0_end {
        out[slack_start..ifd0_end].fill(0);
    }

    // Best-effort scrub of the GPS IFD table itself (if non-overlapping with header/IFD0).
    for gps_off in gps_ifd_offsets {
        scrub_gps_ifd(&mut out, endian, gps_off, ifd0_offset, ifd0_end);
    }

    Some(out)
}

fn scrub_gps_ifd(
    buf: &mut [u8],
    endian: TiffEndian,
    gps_off: usize,
    ifd0_start: usize,
    ifd0_end: usize,
) {
    if gps_off < 8 || gps_off.checked_add(2).is_none_or(|end| end > buf.len()) {
        return;
    }
    let Some(gps_count) = endian.read_u16(buf, gps_off).map(usize::from) else {
        return;
    };
    let Some(gps_entries_bytes) = gps_count.checked_mul(12) else {
        return;
    };
    let Some(gps_end) = gps_off
        .checked_add(2)
        .and_then(|v| v.checked_add(gps_entries_bytes))
        .and_then(|v| v.checked_add(4))
    else {
        return;
    };
    if gps_end > buf.len() {
        return;
    }
    // Never touch TIFF header or IFD0 range.
    if gps_off < ifd0_end && gps_end > ifd0_start {
        return;
    }

    // Scrub out-of-line GPS rational/ASCII values (> 4 bytes) when safely bounded.
    let mut out_of_line_ranges: Vec<(usize, usize)> = Vec::new();
    for i in 0..gps_count {
        let pos = gps_off + 2 + i * 12;
        let Some(field_type) = endian.read_u16(buf, pos + 2) else {
            continue;
        };
        let Some(count) = endian.read_u32(buf, pos + 4).map(|v| v as usize) else {
            continue;
        };
        let unit_size = match field_type {
            1 | 2 | 6 | 7 => 1usize,
            3 | 8 => 2usize,
            4 | 9 | 11 => 4usize,
            5 | 10 | 12 => 8usize,
            _ => continue,
        };
        let Some(byte_len) = count.checked_mul(unit_size) else {
            continue;
        };
        if byte_len > 4
            && let Some(val_off) = endian.read_u32(buf, pos + 8).map(|v| v as usize)
            && let Some(val_end) = val_off.checked_add(byte_len)
            && val_off >= 8
            && val_end <= buf.len()
            && !(val_off < ifd0_end && val_end > ifd0_start)
        {
            out_of_line_ranges.push((val_off, val_end));
        }
    }

    for (start, end) in out_of_line_ranges {
        buf[start..end].fill(0);
    }
    buf[gps_off..gps_end].fill(0);
}

#[derive(Debug, Clone)]
struct TiffEntry {
    tag: u16,
    field_type: u16,
    count: u32,
    data: Vec<u8>,
}

impl TiffEntry {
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

    fn long(tag: u16, value: u32) -> Self {
        Self {
            tag,
            field_type: TIFF_TYPE_LONG,
            count: 1,
            data: value.to_le_bytes().to_vec(),
        }
    }

    fn rational(tag: u16, num: u32, den: u32) -> Self {
        let mut data = Vec::with_capacity(8);
        data.extend_from_slice(&num.to_le_bytes());
        data.extend_from_slice(&den.to_le_bytes());
        Self {
            tag,
            field_type: TIFF_TYPE_RATIONAL,
            count: 1,
            data,
        }
    }
}

fn non_empty_trimmed(opt: Option<&str>) -> Option<&str> {
    opt.map(str::trim).filter(|s| !s.is_empty())
}

fn synthesize_exif_tiff(meta: &ExportSourceMetadata) -> Option<Vec<u8>> {
    let description = non_empty_trimmed(meta.caption.as_deref())
        .or_else(|| non_empty_trimmed(meta.title.as_deref()));
    let make = non_empty_trimmed(meta.make.as_deref());
    let model = non_empty_trimmed(meta.model.as_deref());
    let lens = non_empty_trimmed(meta.lens.as_deref());
    let exif_date = meta.capture_date.as_deref().and_then(format_exif_datetime);
    let exposure_time = meta
        .shutter_speed
        .as_deref()
        .and_then(parse_shutter_speed_rational);
    let f_number = meta
        .aperture
        .filter(|v| v.is_finite() && *v > 0.0)
        .and_then(|v| f64_to_rational(f64::from(v), 100));
    let iso = meta
        .iso
        .filter(|&v| v > 0)
        .map(|v| v.min(u32::from(u16::MAX)) as u16);
    let focal_length = meta
        .focal_length_mm
        .filter(|v| v.is_finite() && *v > 0.0)
        .and_then(|v| f64_to_rational(f64::from(v), 100));

    let has_any_field = description.is_some()
        || make.is_some()
        || model.is_some()
        || lens.is_some()
        || exif_date.is_some()
        || exposure_time.is_some()
        || f_number.is_some()
        || iso.is_some()
        || focal_length.is_some();

    if !has_any_field {
        return None;
    }

    let mut exif_entries: Vec<TiffEntry> = Vec::new();
    if let Some((num, den)) = exposure_time {
        exif_entries.push(TiffEntry::rational(TAG_EXPOSURE_TIME, num, den));
    }
    if let Some((num, den)) = f_number {
        exif_entries.push(TiffEntry::rational(TAG_F_NUMBER, num, den));
    }
    if let Some(iso_val) = iso {
        exif_entries.push(TiffEntry::short(TAG_ISO_SPEED_RATINGS, iso_val));
    }
    if let Some(ref dt) = exif_date {
        exif_entries.push(TiffEntry::ascii(TAG_DATE_TIME_ORIGINAL, dt));
    }
    if let Some((num, den)) = focal_length {
        exif_entries.push(TiffEntry::rational(TAG_FOCAL_LENGTH, num, den));
    }
    if let Some(lens_str) = lens {
        exif_entries.push(TiffEntry::ascii(TAG_LENS_MODEL, lens_str));
    }
    exif_entries.sort_by_key(|e| e.tag);

    let mut ifd0_entries: Vec<TiffEntry> = Vec::new();
    if let Some(desc) = description {
        ifd0_entries.push(TiffEntry::ascii(TAG_IMAGE_DESCRIPTION, desc));
    }
    if let Some(make_str) = make {
        ifd0_entries.push(TiffEntry::ascii(TAG_MAKE, make_str));
    }
    if let Some(model_str) = model {
        ifd0_entries.push(TiffEntry::ascii(TAG_MODEL, model_str));
    }
    ifd0_entries.push(TiffEntry::ascii(TAG_SOFTWARE, "rawr"));
    if let Some(ref dt) = exif_date {
        ifd0_entries.push(TiffEntry::ascii(TAG_DATE_TIME, dt));
    }
    let has_exif_ifd = !exif_entries.is_empty();
    if has_exif_ifd {
        // Placeholder offset; backpatched once IFD0 + its out-of-line data is written.
        ifd0_entries.push(TiffEntry::long(TAG_EXIF_IFD_POINTER, 0));
    }
    ifd0_entries.sort_by_key(|e| e.tag);

    let mut out = Vec::with_capacity(256);
    // TIFF little-endian header: "II", magic 42, IFD0 offset = 8.
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());

    let exif_ptr_value_pos = write_ifd_le(&mut out, &ifd0_entries, Some(TAG_EXIF_IFD_POINTER));

    if has_exif_ifd {
        pad_to_word(&mut out);
        let exif_ifd_offset = out.len() as u32;
        if let Some(ptr_pos) = exif_ptr_value_pos {
            out[ptr_pos..ptr_pos + 4].copy_from_slice(&exif_ifd_offset.to_le_bytes());
        }
        write_ifd_le(&mut out, &exif_entries, None);
    }

    Some(out)
}

/// Writes a sorted little-endian IFD (entry count, 12-byte entries, `next_ifd = 0`,
/// and word-aligned out-of-line values) at the current end of `out`.
///
/// If `track_tag` is `Some(tag)`, returns the byte offset of that tag's 4-byte
/// value/offset slot for backpatching.
fn write_ifd_le(out: &mut Vec<u8>, entries: &[TiffEntry], track_tag: Option<u16>) -> Option<usize> {
    pad_to_word(out);
    let ifd_start = out.len();
    let count = entries.len() as u16;
    out.extend_from_slice(&count.to_le_bytes());

    let table_len = 2 + entries.len() * 12 + 4;
    let mut data_offset = ifd_start + table_len;
    let mut data_area: Vec<u8> = Vec::new();
    let mut tracked_pos = None;

    for entry in entries {
        out.extend_from_slice(&entry.tag.to_le_bytes());
        out.extend_from_slice(&entry.field_type.to_le_bytes());
        out.extend_from_slice(&entry.count.to_le_bytes());

        let value_slot_pos = out.len();
        if track_tag == Some(entry.tag) {
            tracked_pos = Some(value_slot_pos);
        }

        if entry.data.len() <= 4 {
            let mut inline = [0u8; 4];
            inline[..entry.data.len()].copy_from_slice(&entry.data);
            out.extend_from_slice(&inline);
        } else {
            // Ensure out-of-line value starts at a word-aligned (even) TIFF offset.
            if !data_offset.is_multiple_of(2) {
                data_area.push(0);
                data_offset += 1;
            }
            out.extend_from_slice(&(data_offset as u32).to_le_bytes());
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

    tracked_pos
}

#[inline]
fn pad_to_word(buf: &mut Vec<u8>) {
    if !buf.len().is_multiple_of(2) {
        buf.push(0);
    }
}

/// Formats `YYYY-MM-DD` (or `YYYY-MM-DD HH:MM:SS` / ISO-8601) into the EXIF
/// `"YYYY:MM:DD HH:MM:SS"` timestamp representation.
pub(crate) fn format_exif_datetime(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let bytes = trimmed.as_bytes();
    if bytes.len() < 10 {
        return None;
    }
    let date_ok = bytes[0..4].iter().all(u8::is_ascii_digit)
        && matches!(bytes[4], b'-' | b':')
        && bytes[5..7].iter().all(u8::is_ascii_digit)
        && matches!(bytes[7], b'-' | b':')
        && bytes[8..10].iter().all(u8::is_ascii_digit);
    if !date_ok {
        return None;
    }

    let year = &trimmed[0..4];
    let month = &trimmed[5..7];
    let day = &trimmed[8..10];

    if bytes.len() >= 19
        && matches!(bytes[10], b' ' | b'T' | b't')
        && bytes[11..13].iter().all(u8::is_ascii_digit)
        && bytes[13] == b':'
        && bytes[14..16].iter().all(u8::is_ascii_digit)
        && bytes[16] == b':'
        && bytes[17..19].iter().all(u8::is_ascii_digit)
    {
        let time = &trimmed[11..19];
        return Some(format!("{year}:{month}:{day} {time}"));
    }

    Some(format!("{year}:{month}:{day} 12:00:00"))
}

/// Parses human-readable shutter speed strings such as `"1/500s"`, `"1/125"`,
/// `"1.5s"`, `"0.5 sec"`, or `"2\""` into a positive `(numerator, denominator)` rational.
pub(crate) fn parse_shutter_speed_rational(raw: &str) -> Option<(u32, u32)> {
    let mut s = raw.trim();
    if s.is_empty() {
        return None;
    }

    let lower = s.to_ascii_lowercase();
    for suffix in ["secs", "sec", "s", "\""] {
        if lower.ends_with(suffix) {
            s = s[..s.len() - suffix.len()].trim();
            break;
        }
    }
    if s.is_empty() {
        return None;
    }

    if let Some((num_str, den_str)) = s.split_once('/') {
        let num_str = num_str.trim();
        let den_str = den_str.trim();
        if let (Ok(num), Ok(den)) = (num_str.parse::<u32>(), den_str.parse::<u32>()) {
            if num > 0 && den > 0 {
                return Some((num, den));
            }
            return None;
        }
        let num = num_str.parse::<f64>().ok()?;
        let den = den_str.parse::<f64>().ok()?;
        if num.is_finite() && den.is_finite() && num > 0.0 && den > 0.0 {
            return f64_to_rational(num / den, 10_000);
        }
        return None;
    }

    let seconds = s.parse::<f64>().ok()?;
    if !seconds.is_finite() || seconds <= 0.0 {
        return None;
    }
    f64_to_rational(seconds, 10_000)
}

pub(crate) fn f64_to_rational(value: f64, scale: u32) -> Option<(u32, u32)> {
    if !value.is_finite() || value <= 0.0 {
        return None;
    }
    let scaled = (value * f64::from(scale)).round();
    if scaled < 1.0 || scaled > f64::from(u32::MAX) {
        return None;
    }
    let num = scaled as u32;
    let g = gcd(num, scale);
    Some((num / g, scale / g))
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a.max(1)
}

/// Builds a standards-compliant Adobe XMP RDF packet (`<?xpacket ...>`) from `meta`.
///
/// Includes `xmp:CreatorTool="rawr"`, `xmp:Rating`, `dc:title`, `dc:description`,
/// `dc:subject` (`<rdf:Bag>`), and `aux:Lens` when populated. Returns `None` if
/// `meta` carries no metadata fields at all.
pub fn build_xmp_packet(meta: &ExportSourceMetadata) -> Option<Vec<u8>> {
    let title = non_empty_trimmed(meta.title.as_deref());
    let caption = non_empty_trimmed(meta.caption.as_deref());
    let lens = non_empty_trimmed(meta.lens.as_deref());
    let keywords: Vec<&str> = meta
        .keywords
        .iter()
        .map(|k| k.trim())
        .filter(|k| !k.is_empty())
        .collect();

    let has_any_metadata = title.is_some()
        || caption.is_some()
        || lens.is_some()
        || !keywords.is_empty()
        || meta.rating > 0
        || non_empty_trimmed(meta.make.as_deref()).is_some()
        || non_empty_trimmed(meta.model.as_deref()).is_some()
        || meta.iso.is_some_and(|v| v > 0)
        || meta.aperture.is_some_and(|v| v.is_finite() && v > 0.0)
        || meta
            .focal_length_mm
            .is_some_and(|v| v.is_finite() && v > 0.0)
        || non_empty_trimmed(meta.shutter_speed.as_deref()).is_some()
        || non_empty_trimmed(meta.capture_date.as_deref()).is_some()
        || meta.source_exif_raw.as_ref().is_some_and(|b| !b.is_empty());

    if !has_any_metadata {
        return None;
    }

    let mut xml = String::with_capacity(512);
    xml.push_str("<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n");
    xml.push_str("<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"rawr\">\n");
    xml.push_str(" <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n");
    xml.push_str("  <rdf:Description rdf:about=\"\"\n");
    xml.push_str("    xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\"\n");
    xml.push_str("    xmlns:dc=\"http://purl.org/dc/elements/1.1/\"\n");
    xml.push_str("    xmlns:aux=\"http://ns.adobe.com/exif/1.0/aux/\"\n");
    xml.push_str("    xmp:CreatorTool=\"rawr\"");

    if meta.rating > 0 {
        let clamped_rating = meta.rating.min(5);
        xml.push_str(&format!("\n    xmp:Rating=\"{clamped_rating}\""));
    }
    if let Some(lens_str) = lens {
        xml.push_str("\n    aux:Lens=\"");
        push_xml_escaped(&mut xml, lens_str);
        xml.push('"');
    }

    let has_children = title.is_some() || caption.is_some() || !keywords.is_empty();
    if !has_children {
        xml.push_str("/>\n");
    } else {
        xml.push_str(">\n");

        if let Some(title_str) = title {
            xml.push_str("   <dc:title>\n");
            xml.push_str("    <rdf:Alt>\n");
            xml.push_str("     <rdf:li xml:lang=\"x-default\">");
            push_xml_escaped(&mut xml, title_str);
            xml.push_str("</rdf:li>\n");
            xml.push_str("    </rdf:Alt>\n");
            xml.push_str("   </dc:title>\n");
        }

        if let Some(caption_str) = caption {
            xml.push_str("   <dc:description>\n");
            xml.push_str("    <rdf:Alt>\n");
            xml.push_str("     <rdf:li xml:lang=\"x-default\">");
            push_xml_escaped(&mut xml, caption_str);
            xml.push_str("</rdf:li>\n");
            xml.push_str("    </rdf:Alt>\n");
            xml.push_str("   </dc:description>\n");
        }

        if !keywords.is_empty() {
            xml.push_str("   <dc:subject>\n");
            xml.push_str("    <rdf:Bag>\n");
            for kw in keywords {
                xml.push_str("     <rdf:li>");
                push_xml_escaped(&mut xml, kw);
                xml.push_str("</rdf:li>\n");
            }
            xml.push_str("    </rdf:Bag>\n");
            xml.push_str("   </dc:subject>\n");
        }

        xml.push_str("  </rdf:Description>\n");
    }

    xml.push_str(" </rdf:RDF>\n");
    xml.push_str("</x:xmpmeta>\n");
    xml.push_str("<?xpacket end=\"w\"?>");

    Some(xml.into_bytes())
}

fn push_xml_escaped(dst: &mut String, text: &str) {
    for ch in text.chars() {
        match ch {
            '&' => dst.push_str("&amp;"),
            '<' => dst.push_str("&lt;"),
            '>' => dst.push_str("&gt;"),
            '"' => dst.push_str("&quot;"),
            '\'' => dst.push_str("&apos;"),
            c if (c as u32) < 0x20 && !matches!(c, '\t' | '\n' | '\r') => {}
            c => dst.push(c),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct ParsedIfdEntry {
        tag: u16,
        field_type: u16,
        count: u32,
        value_or_offset: u32,
        raw_value_bytes: [u8; 4],
    }

    fn parse_ifd(buf: &[u8], endian: TiffEndian, offset: usize) -> (Vec<ParsedIfdEntry>, u32) {
        let count = endian.read_u16(buf, offset).unwrap() as usize;
        let mut entries = Vec::with_capacity(count);
        for i in 0..count {
            let pos = offset + 2 + i * 12;
            let tag = endian.read_u16(buf, pos).unwrap();
            let field_type = endian.read_u16(buf, pos + 2).unwrap();
            let val_count = endian.read_u32(buf, pos + 4).unwrap();
            let value_or_offset = endian.read_u32(buf, pos + 8).unwrap();
            let raw_value_bytes: [u8; 4] = buf[pos + 8..pos + 12].try_into().unwrap();
            entries.push(ParsedIfdEntry {
                tag,
                field_type,
                count: val_count,
                value_or_offset,
                raw_value_bytes,
            });
        }
        let next_ifd = endian.read_u32(buf, offset + 2 + count * 12).unwrap();
        (entries, next_ifd)
    }

    fn read_ascii(buf: &[u8], entry: &ParsedIfdEntry) -> String {
        assert_eq!(entry.field_type, TIFF_TYPE_ASCII);
        let len = entry.count as usize;
        let bytes = if len <= 4 {
            &entry.raw_value_bytes[..len]
        } else {
            let off = entry.value_or_offset as usize;
            assert_eq!(off % 2, 0, "TIFF ASCII offset must be word-aligned");
            &buf[off..off + len]
        };
        assert_eq!(bytes.last(), Some(&0), "TIFF ASCII must be NUL-terminated");
        String::from_utf8(bytes[..len - 1].to_vec()).unwrap()
    }

    fn read_rational(buf: &[u8], endian: TiffEndian, entry: &ParsedIfdEntry) -> (u32, u32) {
        assert_eq!(entry.field_type, TIFF_TYPE_RATIONAL);
        assert_eq!(entry.count, 1);
        let off = entry.value_or_offset as usize;
        assert_eq!(off % 2, 0, "TIFF RATIONAL offset must be word-aligned");
        let num = endian.read_u32(buf, off).unwrap();
        let den = endian.read_u32(buf, off + 4).unwrap();
        (num, den)
    }

    fn read_short(endian: TiffEndian, entry: &ParsedIfdEntry) -> u16 {
        assert_eq!(entry.field_type, TIFF_TYPE_SHORT);
        assert_eq!(entry.count, 1);
        endian.read_u16(&entry.raw_value_bytes, 0).unwrap()
    }

    #[test]
    fn synthesized_exif_tiff_is_valid_sorted_and_roundtrips_all_tags() {
        let meta = ExportSourceMetadata {
            make: Some("SONY".to_owned()),
            model: Some("ILCE-7RM5".to_owned()),
            lens: Some("FE 35mm F1.4 GM".to_owned()),
            iso: Some(800),
            aperture: Some(2.8),
            focal_length_mm: Some(35.0),
            shutter_speed: Some("1/500s".to_owned()),
            capture_date: Some("2026-07-19".to_owned()),
            title: Some("Alpine Ridge".to_owned()),
            caption: Some("Golden hour over the ridge".to_owned()),
            keywords: vec!["landscape".to_owned(), "mountains".to_owned()],
            rating: 5,
            source_exif_raw: None,
        };

        let tiff = build_exif_payload(&meta, false).expect("EXIF TIFF should be synthesized");
        assert_eq!(&tiff[0..4], b"II\x2A\x00");
        let ifd0_offset = u32::from_le_bytes(tiff[4..8].try_into().unwrap()) as usize;
        assert_eq!(ifd0_offset, 8);

        let (ifd0, ifd0_next) = parse_ifd(&tiff, TiffEndian::Little, ifd0_offset);
        assert_eq!(ifd0_next, 0);
        // Verify tags are strictly sorted in ascending order.
        assert!(ifd0.windows(2).all(|w| w[0].tag < w[1].tag));

        fn find(entries: &[ParsedIfdEntry], tag: u16) -> &ParsedIfdEntry {
            entries.iter().find(|e| e.tag == tag).unwrap()
        }

        assert_eq!(
            read_ascii(&tiff, find(&ifd0, TAG_IMAGE_DESCRIPTION)),
            "Golden hour over the ridge"
        );
        assert_eq!(read_ascii(&tiff, find(&ifd0, TAG_MAKE)), "SONY");
        assert_eq!(read_ascii(&tiff, find(&ifd0, TAG_MODEL)), "ILCE-7RM5");
        assert_eq!(read_ascii(&tiff, find(&ifd0, TAG_SOFTWARE)), "rawr");
        assert_eq!(
            read_ascii(&tiff, find(&ifd0, TAG_DATE_TIME)),
            "2026:07:19 12:00:00"
        );

        let exif_ifd_offset = find(&ifd0, TAG_EXIF_IFD_POINTER).value_or_offset as usize;
        assert_eq!(
            exif_ifd_offset % 2,
            0,
            "ExifIFD offset must be word-aligned"
        );

        let (exif_ifd, exif_next) = parse_ifd(&tiff, TiffEndian::Little, exif_ifd_offset);
        assert_eq!(exif_next, 0);
        assert!(exif_ifd.windows(2).all(|w| w[0].tag < w[1].tag));

        assert_eq!(
            read_rational(
                &tiff,
                TiffEndian::Little,
                find(&exif_ifd, TAG_EXPOSURE_TIME)
            ),
            (1, 500)
        );
        let (f_num, f_den) =
            read_rational(&tiff, TiffEndian::Little, find(&exif_ifd, TAG_F_NUMBER));
        assert!(((f_num as f64 / f_den as f64) - 2.8).abs() < 1e-4);
        assert_eq!(
            read_short(TiffEndian::Little, find(&exif_ifd, TAG_ISO_SPEED_RATINGS)),
            800
        );
        assert_eq!(
            read_ascii(&tiff, find(&exif_ifd, TAG_DATE_TIME_ORIGINAL)),
            "2026:07:19 12:00:00"
        );
        let (fl_num, fl_den) =
            read_rational(&tiff, TiffEndian::Little, find(&exif_ifd, TAG_FOCAL_LENGTH));
        assert!(((fl_num as f64 / fl_den as f64) - 35.0).abs() < 1e-4);
        assert_eq!(
            read_ascii(&tiff, find(&exif_ifd, TAG_LENS_MODEL)),
            "FE 35mm F1.4 GM"
        );
    }

    #[test]
    fn shutter_speed_decimal_and_empty_metadata_behavior() {
        assert_eq!(parse_shutter_speed_rational("1/500s"), Some((1, 500)));
        assert_eq!(parse_shutter_speed_rational("1.5s"), Some((3, 2)));
        assert_eq!(parse_shutter_speed_rational("0.25 sec"), Some((1, 4)));
        assert_eq!(parse_shutter_speed_rational("2\""), Some((2, 1)));
        assert_eq!(parse_shutter_speed_rational("0s"), None);
        assert_eq!(parse_shutter_speed_rational("invalid"), None);

        // Default empty metadata synthesizes neither EXIF nor XMP.
        let empty = ExportSourceMetadata::default();
        assert!(build_exif_payload(&empty, false).is_none());
        assert!(build_xmp_packet(&empty).is_none());
    }

    /// Helper to build a synthetic TIFF containing Make, Model, and a GPSInfoIFDPointer (0x8825)
    /// pointing to a real GPS IFD with latitude/longitude tags.
    fn build_tiff_with_gps(big_endian: bool) -> Vec<u8> {
        let endian = if big_endian {
            TiffEndian::Big
        } else {
            TiffEndian::Little
        };
        let mut buf = vec![0u8; 256];
        if big_endian {
            buf[0..4].copy_from_slice(b"MM\x00\x2A");
        } else {
            buf[0..4].copy_from_slice(b"II\x2A\x00");
        }
        // IFD0 at offset 8 with 3 entries: Make (0x010F), Model (0x0110), GPSInfoIFDPointer (0x8825)
        endian.write_u32(&mut buf, 4, 8);
        endian.write_u16(&mut buf, 8, 3);

        // Out-of-line strings at offset 64 and 80; GPS IFD at offset 128.
        let make_bytes = b"Canon\0";
        let model_bytes = b"EOS R5\0";
        buf[64..64 + make_bytes.len()].copy_from_slice(make_bytes);
        buf[80..80 + model_bytes.len()].copy_from_slice(model_bytes);

        // Entry 0: Make
        endian.write_u16(&mut buf, 10, TAG_MAKE);
        endian.write_u16(&mut buf, 12, TIFF_TYPE_ASCII);
        endian.write_u32(&mut buf, 14, make_bytes.len() as u32);
        endian.write_u32(&mut buf, 18, 64);

        // Entry 1: Model
        endian.write_u16(&mut buf, 22, TAG_MODEL);
        endian.write_u16(&mut buf, 24, TIFF_TYPE_ASCII);
        endian.write_u32(&mut buf, 26, model_bytes.len() as u32);
        endian.write_u32(&mut buf, 30, 80);

        // Entry 2: GPSInfoIFDPointer -> 128
        endian.write_u16(&mut buf, 34, TAG_GPS_INFO_IFD_POINTER);
        endian.write_u16(&mut buf, 36, TIFF_TYPE_LONG);
        endian.write_u32(&mut buf, 38, 1);
        endian.write_u32(&mut buf, 42, 128);

        // IFD0 next_ifd = 0 at offset 46..50
        endian.write_u32(&mut buf, 46, 0);

        // GPS IFD at offset 128: 1 entry (GPSLatitudeRef 0x0001 = "N\0")
        endian.write_u16(&mut buf, 128, 1);
        endian.write_u16(&mut buf, 130, 0x0001);
        endian.write_u16(&mut buf, 132, TIFF_TYPE_ASCII);
        endian.write_u32(&mut buf, 134, 2);
        buf[138..140].copy_from_slice(b"N\0");
        endian.write_u32(&mut buf, 142, 0);

        buf
    }

    #[test]
    fn strip_gps_removes_0x8825_while_preserving_make_and_model_both_endiannesses() {
        for big_endian in [false, true] {
            let endian = if big_endian {
                TiffEndian::Big
            } else {
                TiffEndian::Little
            };
            let raw = build_tiff_with_gps(big_endian);
            let meta = ExportSourceMetadata {
                source_exif_raw: Some(raw.clone()),
                ..Default::default()
            };

            // KeepAll preserves GPS pointer verbatim.
            let kept = build_exif_payload(&meta, false).unwrap();
            assert_eq!(kept, raw);
            let (kept_ifd0, _) = parse_ifd(&kept, endian, 8);
            assert!(kept_ifd0.iter().any(|e| e.tag == TAG_GPS_INFO_IFD_POINTER));

            // StripGps drops 0x8825 cleanly while preserving Make and Model offsets.
            let stripped = build_exif_payload(&meta, true).unwrap();
            let (stripped_ifd0, next_ifd) = parse_ifd(&stripped, endian, 8);
            assert_eq!(next_ifd, 0);
            assert_eq!(stripped_ifd0.len(), 2);
            assert!(
                !stripped_ifd0
                    .iter()
                    .any(|e| e.tag == TAG_GPS_INFO_IFD_POINTER)
            );

            let make_entry = stripped_ifd0.iter().find(|e| e.tag == TAG_MAKE).unwrap();
            let model_entry = stripped_ifd0.iter().find(|e| e.tag == TAG_MODEL).unwrap();
            assert_eq!(read_ascii(&stripped, make_entry), "Canon");
            assert_eq!(read_ascii(&stripped, model_entry), "EOS R5");
        }
    }

    #[test]
    fn build_xmp_packet_escapes_xml_and_includes_fields() {
        let meta = ExportSourceMetadata {
            lens: Some("RF 24-70mm f/2.8L <USM>".to_owned()),
            title: Some("Dawn & Dusk".to_owned()),
            caption: Some("Shot with \"rawr\" engine".to_owned()),
            keywords: vec!["nature".to_owned(), "a & b".to_owned()],
            rating: 4,
            ..Default::default()
        };

        let xmp_bytes = build_xmp_packet(&meta).expect("XMP should be generated");
        let xmp = String::from_utf8(xmp_bytes).unwrap();
        assert!(xmp.starts_with("<?xpacket begin=\"\u{feff}\""));
        assert!(xmp.ends_with("<?xpacket end=\"w\"?>"));
        assert!(xmp.contains("xmp:CreatorTool=\"rawr\""));
        assert!(xmp.contains("xmp:Rating=\"4\""));
        assert!(xmp.contains("aux:Lens=\"RF 24-70mm f/2.8L &lt;USM&gt;\""));
        assert!(xmp.contains("<rdf:li xml:lang=\"x-default\">Dawn &amp; Dusk</rdf:li>"));
        assert!(
            xmp.contains(
                "<rdf:li xml:lang=\"x-default\">Shot with &quot;rawr&quot; engine</rdf:li>"
            )
        );
        assert!(xmp.contains("<rdf:Bag>"));
        assert!(xmp.contains("<rdf:li>nature</rdf:li>"));
        assert!(xmp.contains("<rdf:li>a &amp; b</rdf:li>"));
    }

    #[test]
    fn extract_source_exif_bytes_rejects_oversized_png_exif_chunk_without_reading() {
        // Minimal PNG header + eXIf chunk header claiming > 8 MiB payload (no data follows).
        let mut png = Vec::new();
        png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        let oversized_len = (MAX_EXIF_EXTRACT_BYTES as u32) + 16;
        png.extend_from_slice(&oversized_len.to_be_bytes());
        png.extend_from_slice(b"eXIf");

        let tmp = std::env::temp_dir().join(format!(
            "rawr_export_oversized_exif_{}.png",
            std::process::id()
        ));
        std::fs::write(&tmp, &png).unwrap();
        let res = extract_source_exif_bytes(&tmp);
        let _ = std::fs::remove_file(&tmp);
        assert!(res.is_none());
    }

    #[test]
    fn extract_source_exif_bytes_rejects_malformed_jpeg_without_marker_prefix() {
        // Valid SOI (FF D8) followed by non-marker garbage, even if an APP1 Exif header appears later.
        let mut malformed = vec![0xFF, 0xD8, 0x00, 0x11, 0x22, 0x33];
        malformed.extend_from_slice(&[0xFF, 0xE1, 0x00, 0x10]);
        malformed.extend_from_slice(b"Exif\0\0II*\0\x08\0\0\0");

        let tmp = std::env::temp_dir().join(format!(
            "rawr_export_malformed_jpeg_{}.jpg",
            std::process::id()
        ));
        std::fs::write(&tmp, &malformed).unwrap();
        let res = extract_source_exif_bytes(&tmp);
        let _ = std::fs::remove_file(&tmp);
        assert!(res.is_none());
    }
}
