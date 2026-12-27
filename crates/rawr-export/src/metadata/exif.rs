//! EXIF TIFF synthesis, in-place GPS stripping, and EXIF date/rational formatting.

use super::{
    ExportSourceMetadata, TAG_DATE_TIME, TAG_DATE_TIME_ORIGINAL, TAG_EXIF_IFD_POINTER,
    TAG_EXPOSURE_TIME, TAG_F_NUMBER, TAG_FOCAL_LENGTH, TAG_GPS_INFO_IFD_POINTER,
    TAG_IMAGE_DESCRIPTION, TAG_ISO_SPEED_RATINGS, TAG_LENS_MODEL, TAG_MAKE, TAG_MODEL,
    TAG_SOFTWARE, TIFF_TYPE_ASCII, TIFF_TYPE_LONG, TIFF_TYPE_RATIONAL, TIFF_TYPE_SHORT, TiffEndian,
    detect_valid_tiff, non_empty_trimmed,
};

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
