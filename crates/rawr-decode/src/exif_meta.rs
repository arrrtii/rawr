//! Fast EXIF metadata extraction, date/GPS parsing, and camera optics metadata helpers.

use crate::is_raw_file;
use rawler::decoders::{RawDecodeParams, RawMetadata};
use rawler::rawsource::RawSource;
use rawr_core::{Orientation, PhotoMetadata};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

/// Lightweight header-only EXIF summary for fast catalog indexing and grid badges.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct QuickExif {
    pub camera_model: Option<String>,
    pub lens: Option<String>,
    pub iso: Option<u32>,
    pub aperture: Option<f32>,
    pub focal_mm: Option<f32>,
    pub shutter: Option<String>,
    pub capture_date: Option<String>,
    pub gps_lat: Option<f64>,
    pub gps_lon: Option<f64>,
    pub capture_timestamp_unix: Option<i64>,
}

/// Fast header-only EXIF extractor that never decodes full image pixels.
///
/// Uses `kamadak-exif` first (fast container header scan for JPEG, TIFF, DNG, ARW, NEF, CR2,
/// ORF, RW2, etc.) and falls back to `rawler` metadata-only parsing for RAW formats (such as
/// CR3/RAF) if key fields like `camera_model` or `capture_date` are still missing.
pub fn extract_quick_exif(path: &Path) -> QuickExif {
    if crate::is_fits_file(path) {
        return crate::fits::quick_exif(path);
    }
    let mut quick = QuickExif::default();

    if let Ok(file) = File::open(path) {
        let mut reader = BufReader::new(file);
        if let Ok(exif) = exif::Reader::new().read_from_container(&mut reader) {
            let make = exif_string(&exif, exif::Tag::Make);
            let model = exif_string(&exif, exif::Tag::Model);
            quick.camera_model = format_camera_model(make.as_deref(), model.as_deref());
            quick.lens = exif_string(&exif, exif::Tag::LensModel);
            quick.iso = exif
                .get_field(exif::Tag::PhotographicSensitivity, exif::In::PRIMARY)
                .and_then(|f| f.value.get_uint(0));
            quick.aperture = exif_rational_f32(&exif, exif::Tag::FNumber);
            quick.focal_mm = exif_rational_f32(&exif, exif::Tag::FocalLength);
            quick.shutter = exif_exposure_time(&exif);
            quick.capture_date = exif_capture_date(&exif);
            quick.capture_timestamp_unix = exif_capture_timestamp_unix(&exif);
            let (lat, lon) = exif_gps_coords(&exif);
            quick.gps_lat = lat;
            quick.gps_lon = lon;
        }
    }

    if is_raw_file(path)
        && (quick.camera_model.is_none() || quick.capture_date.is_none())
        && let Ok(raw_source) = RawSource::new(path)
        && let Ok(decoder) = rawler::get_decoder(&raw_source)
        && let Ok(raw_meta) = decoder.raw_metadata(&raw_source, &RawDecodeParams::default())
    {
        if quick.camera_model.is_none() {
            quick.camera_model =
                format_camera_model(Some(raw_meta.make.as_str()), Some(raw_meta.model.as_str()));
        }
        let ex = &raw_meta.exif;
        if quick.lens.is_none() {
            quick.lens = raw_meta
                .lens
                .as_ref()
                .map(|l| l.lens_name.trim().to_owned())
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    ex.lens_model
                        .as_deref()
                        .map(clean_exif_text)
                        .filter(|s| !s.is_empty())
                });
        }
        if quick.iso.is_none() {
            quick.iso = ex
                .iso_speed
                .or(ex.recommended_exposure_index)
                .or_else(|| ex.iso_speed_ratings.map(u32::from));
        }
        if quick.aperture.is_none() {
            quick.aperture = ex
                .fnumber
                .map(|r| r.as_f32())
                .filter(|&v| v.is_finite() && v > 0.0);
        }
        if quick.focal_mm.is_none() {
            quick.focal_mm = ex
                .focal_length
                .map(|r| r.as_f32())
                .filter(|&v| v.is_finite() && v > 0.0);
        }
        if quick.shutter.is_none() {
            quick.shutter = ex
                .exposure_time
                .and_then(|r| format_shutter_speed(r.n, r.d));
        }
        if quick.capture_date.is_none() {
            quick.capture_date = rawler_capture_date(&raw_meta);
        }
        if quick.capture_timestamp_unix.is_none() {
            quick.capture_timestamp_unix = rawler_capture_timestamp_unix(&raw_meta);
        }
        if quick.gps_lat.is_none() || quick.gps_lon.is_none() {
            let (lat, lon) = rawler_gps_coords(&raw_meta);
            if quick.gps_lat.is_none() {
                quick.gps_lat = lat;
            }
            if quick.gps_lon.is_none() {
                quick.gps_lon = lon;
            }
        }
    }

    quick
}

fn clean_exif_text(raw: &str) -> String {
    raw.trim()
        .trim_matches('"')
        .trim_matches('\0')
        .trim()
        .to_owned()
}

fn exif_string(exif: &exif::Exif, tag: exif::Tag) -> Option<String> {
    let field = exif.get_field(tag, exif::In::PRIMARY)?;
    let text = match &field.value {
        exif::Value::Ascii(vec) => vec
            .first()
            .map(|bytes| String::from_utf8_lossy(bytes).into_owned())
            .unwrap_or_default(),
        _ => field.display_value().to_string(),
    };
    let cleaned = clean_exif_text(&text);
    (!cleaned.is_empty()).then_some(cleaned)
}

fn exif_rational_f32(exif: &exif::Exif, tag: exif::Tag) -> Option<f32> {
    let field = exif.get_field(tag, exif::In::PRIMARY)?;
    let val = match &field.value {
        exif::Value::Rational(v) => v
            .first()
            .filter(|r| r.denom != 0)
            .map(|r| r.to_f64() as f32),
        exif::Value::SRational(v) => v
            .first()
            .filter(|r| r.denom != 0)
            .map(|r| r.to_f64() as f32),
        _ => None,
    }?;
    (val.is_finite() && val > 0.0).then_some(val)
}

fn exif_exposure_time(exif: &exif::Exif) -> Option<String> {
    let field = exif.get_field(exif::Tag::ExposureTime, exif::In::PRIMARY)?;
    match &field.value {
        exif::Value::Rational(v) => v.first().and_then(|r| format_shutter_speed(r.num, r.denom)),
        _ => None,
    }
}

fn exif_capture_date(exif: &exif::Exif) -> Option<String> {
    for tag in [
        exif::Tag::DateTimeOriginal,
        exif::Tag::DateTimeDigitized,
        exif::Tag::DateTime,
    ] {
        if let Some(raw) = exif_string(exif, tag)
            && let Some(date) = normalize_exif_date(&raw)
        {
            return Some(date);
        }
    }
    None
}

fn exif_capture_timestamp_unix(exif: &exif::Exif) -> Option<i64> {
    for tag in [
        exif::Tag::DateTimeOriginal,
        exif::Tag::DateTimeDigitized,
        exif::Tag::DateTime,
    ] {
        if let Some(raw) = exif_string(exif, tag)
            && let Some(ts) = parse_exif_datetime_to_unix(&raw)
        {
            return Some(ts);
        }
    }
    None
}

pub(crate) fn rawler_capture_date(raw_meta: &RawMetadata) -> Option<String> {
    raw_meta
        .exif
        .date_time_original
        .as_deref()
        .and_then(normalize_exif_date)
        .or_else(|| {
            raw_meta
                .exif
                .create_date
                .as_deref()
                .and_then(normalize_exif_date)
        })
        .or_else(|| {
            raw_meta
                .exif
                .modify_date
                .as_deref()
                .and_then(normalize_exif_date)
        })
}

pub(crate) fn rawler_capture_timestamp_unix(raw_meta: &RawMetadata) -> Option<i64> {
    raw_meta
        .exif
        .date_time_original
        .as_deref()
        .and_then(parse_exif_datetime_to_unix)
        .or_else(|| {
            raw_meta
                .exif
                .create_date
                .as_deref()
                .and_then(parse_exif_datetime_to_unix)
        })
        .or_else(|| {
            raw_meta
                .exif
                .modify_date
                .as_deref()
                .and_then(parse_exif_datetime_to_unix)
        })
}

/// Converts EXIF GPS DMS `(degrees, minutes, seconds)` and hemisphere reference
/// (`"N"`/`"S"` for latitude, `"E"`/`"W"` for longitude) into signed decimal degrees.
pub fn dms_to_decimal_degrees(
    degrees: f64,
    minutes: f64,
    seconds: f64,
    reference: Option<&str>,
    max_abs: f64,
) -> Option<f64> {
    if !degrees.is_finite()
        || !minutes.is_finite()
        || !seconds.is_finite()
        || degrees < 0.0
        || minutes < 0.0
        || seconds < 0.0
    {
        return None;
    }
    let mut dec = degrees + minutes / 60.0 + seconds / 3600.0;
    if let Some(r) = reference {
        let trimmed = clean_exif_text(r);
        let first = trimmed.chars().next().map(|c| c.to_ascii_uppercase());
        if matches!(first, Some('S' | 'W')) {
            dec = -dec;
        }
    }
    (dec.is_finite() && dec.abs() <= max_abs).then_some(dec)
}

fn exif_gps_dms(exif: &exif::Exif, tag: exif::Tag) -> Option<[f64; 3]> {
    let field = exif.get_field(tag, exif::In::PRIMARY)?;
    let exif::Value::Rational(v) = &field.value else {
        return None;
    };
    if v.len() < 3 || v[0].denom == 0 {
        return None;
    }
    let deg = v[0].to_f64();
    let min = if v[1].denom != 0 {
        v[1].to_f64()
    } else if v[1].num == 0 {
        0.0
    } else {
        return None;
    };
    let sec = if v[2].denom != 0 {
        v[2].to_f64()
    } else if v[2].num == 0 {
        0.0
    } else {
        return None;
    };
    Some([deg, min, sec])
}

fn exif_gps_coords(exif: &exif::Exif) -> (Option<f64>, Option<f64>) {
    let lat_ref = exif_string(exif, exif::Tag::GPSLatitudeRef);
    let lat = exif_gps_dms(exif, exif::Tag::GPSLatitude)
        .and_then(|[d, m, s]| dms_to_decimal_degrees(d, m, s, lat_ref.as_deref(), 90.0));

    let lon_ref = exif_string(exif, exif::Tag::GPSLongitudeRef);
    let lon = exif_gps_dms(exif, exif::Tag::GPSLongitude)
        .and_then(|[d, m, s]| dms_to_decimal_degrees(d, m, s, lon_ref.as_deref(), 180.0));

    (lat, lon)
}

pub(crate) fn rawler_gps_coords(raw_meta: &RawMetadata) -> (Option<f64>, Option<f64>) {
    let Some(gps) = raw_meta.exif.gps.as_ref() else {
        return (None, None);
    };
    let rational_dms = |r: [rawler::formats::tiff::Rational; 3]| -> Option<[f64; 3]> {
        if r[0].d == 0 {
            return None;
        }
        let d = r[0].n as f64 / r[0].d as f64;
        let m = if r[1].d != 0 {
            r[1].n as f64 / r[1].d as f64
        } else if r[1].n == 0 {
            0.0
        } else {
            return None;
        };
        let s = if r[2].d != 0 {
            r[2].n as f64 / r[2].d as f64
        } else if r[2].n == 0 {
            0.0
        } else {
            return None;
        };
        Some([d, m, s])
    };

    let lat = gps
        .gps_latitude
        .and_then(rational_dms)
        .and_then(|[d, m, s]| {
            dms_to_decimal_degrees(d, m, s, gps.gps_latitude_ref.as_deref(), 90.0)
        });
    let lon = gps
        .gps_longitude
        .and_then(rational_dms)
        .and_then(|[d, m, s]| {
            dms_to_decimal_degrees(d, m, s, gps.gps_longitude_ref.as_deref(), 180.0)
        });

    (lat, lon)
}

fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Converts a Gregorian civil date `(year, month, day)` to days since Unix epoch (`1970-01-01`).
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let m = month as i64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + (day as i64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Parses an EXIF / ISO datetime string (e.g. `"2025:08:14 19:42:10"` or `"2025-08-14T19:42:10Z"`)
/// into a Unix timestamp in seconds using pure-Rust Gregorian calendar arithmetic.
pub fn parse_exif_datetime_to_unix(raw: &str) -> Option<i64> {
    let s = clean_exif_text(raw);
    let bytes = s.as_bytes();
    if bytes.len() < 19 {
        return None;
    }

    let year: i64 = std::str::from_utf8(&bytes[0..4]).ok()?.parse().ok()?;
    let sep1 = bytes[4];
    let month: u32 = std::str::from_utf8(&bytes[5..7]).ok()?.parse().ok()?;
    let sep2 = bytes[7];
    let day: u32 = std::str::from_utf8(&bytes[8..10]).ok()?.parse().ok()?;
    let dt_sep = bytes[10];
    let hour: i64 = std::str::from_utf8(&bytes[11..13]).ok()?.parse().ok()?;
    let t_sep1 = bytes[13];
    let minute: i64 = std::str::from_utf8(&bytes[14..16]).ok()?.parse().ok()?;
    let t_sep2 = bytes[16];
    let second: i64 = std::str::from_utf8(&bytes[17..19]).ok()?.parse().ok()?;

    if !matches!(sep1, b':' | b'-' | b'/')
        || sep1 != sep2
        || !matches!(dt_sep, b' ' | b'T' | b't')
        || t_sep1 != b':'
        || t_sep2 != b':'
    {
        return None;
    }

    if !(1800..=2200).contains(&year)
        || !(1..=12).contains(&month)
        || day < 1
        || day > days_in_month(year, month)
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&minute)
        || !(0..=59).contains(&second)
    {
        return None;
    }

    let days = days_from_civil(year, month, day);
    Some(days * 86_400 + hour * 3_600 + minute * 60 + second)
}

pub(crate) fn format_shutter_speed(num: u32, den: u32) -> Option<String> {
    if num == 0 || den == 0 {
        return None;
    }
    let secs = num as f64 / den as f64;
    if secs >= 0.5 {
        Some(format!("{secs:.1}s"))
    } else if secs > 1e-6 {
        Some(format!("1/{}s", (1.0 / secs).round() as u32))
    } else {
        Some(format!("{num}/{den}s"))
    }
}

/// Combines EXIF Make + Model without duplicating a leading Make brand prefix.
pub(crate) fn format_camera_model(make: Option<&str>, model: Option<&str>) -> Option<String> {
    let make = make.map(clean_exif_text).filter(|s| !s.is_empty());
    let model = model.map(clean_exif_text).filter(|s| !s.is_empty());

    match (make, model) {
        (Some(mk), Some(md)) => {
            let mk_lower = mk.to_ascii_lowercase();
            let md_lower = md.to_ascii_lowercase();
            let first_word = mk_lower.split_whitespace().next().unwrap_or("");
            let starts_with_first_word = first_word.len() >= 2
                && md_lower.starts_with(first_word)
                && md_lower[first_word.len()..]
                    .chars()
                    .next()
                    .is_none_or(|c| c.is_whitespace() || c == '-' || c == '_');
            if md_lower.starts_with(&mk_lower) || starts_with_first_word {
                Some(md)
            } else {
                Some(format!("{mk} {md}"))
            }
        }
        (None, Some(md)) => Some(md),
        (Some(mk), None) => Some(mk),
        (None, None) => None,
    }
}

/// Normalizes EXIF / ISO datetime strings (e.g. `"2025:08:14 19:42:10"`) to ISO `"YYYY-MM-DD"`.
pub fn normalize_exif_date(raw: &str) -> Option<String> {
    let s = clean_exif_text(raw);
    let bytes = s.as_bytes();
    if bytes.len() < 10 {
        return None;
    }
    let year_str = std::str::from_utf8(&bytes[0..4]).ok()?;
    let sep1 = bytes[4];
    let month_str = std::str::from_utf8(&bytes[5..7]).ok()?;
    let sep2 = bytes[7];
    let day_str = std::str::from_utf8(&bytes[8..10]).ok()?;

    if !matches!(sep1, b':' | b'-' | b'/') || sep1 != sep2 {
        return None;
    }

    let year: u16 = year_str.parse().ok()?;
    let month: u8 = month_str.parse().ok()?;
    let day: u8 = day_str.parse().ok()?;

    if !(1800..=2200).contains(&year) || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }

    Some(format!("{year:04}-{month:02}-{day:02}"))
}

/// Supplements `rawler` metadata with EXIF tags not exposed by `rawler::Exif`
/// (notably `FocalLengthIn35mmFilm`, `FocalPlaneResolution`, `LensMake`, `LensSpecification`,
/// `SubjectDistance`, GPS coordinates, and capture timestamp) for cross-sensor crop-factor
/// inference, lens disambiguation, and catalog indexing.
pub(crate) fn populate_extra_optics_exif(path: &Path, meta: &mut PhotoMetadata) {
    let Ok(file) = File::open(path) else {
        return;
    };
    let mut reader = BufReader::new(file);
    let Ok(exif) = exif::Reader::new().read_from_container(&mut reader) else {
        return;
    };
    if meta.raw_make.is_none() {
        meta.raw_make = exif_string(&exif, exif::Tag::Make);
    }
    if meta.raw_model.is_none() {
        meta.raw_model = exif_string(&exif, exif::Tag::Model);
    }
    if meta.lens.is_none() {
        meta.lens = exif_string(&exif, exif::Tag::LensModel);
    }
    if meta.lens_make.is_none() {
        meta.lens_make = exif_string(&exif, exif::Tag::LensMake);
    }
    if meta.lens_spec.is_none() {
        meta.lens_spec = exif_lens_spec(&exif);
    }
    if meta.focal_length_mm.is_none() {
        meta.focal_length_mm = exif_rational_f32(&exif, exif::Tag::FocalLength);
    }
    if meta.focal_length_35mm.is_none() {
        meta.focal_length_35mm = exif
            .get_field(exif::Tag::FocalLengthIn35mmFilm, exif::In::PRIMARY)
            .and_then(|f| f.value.get_uint(0))
            .filter(|&v| v > 0)
            .map(|v| v as f32);
    }
    if meta.subject_distance_m.is_none() {
        meta.subject_distance_m = exif_rational_f32(&exif, exif::Tag::SubjectDistance)
            .filter(|&v| v > 0.0 && v < 10_000.0);
    }
    if meta.capture_date.is_none() {
        meta.capture_date = exif_capture_date(&exif);
    }
    if meta.capture_timestamp_unix.is_none() {
        meta.capture_timestamp_unix = exif_capture_timestamp_unix(&exif);
    }
    if meta.gps_lat.is_none() || meta.gps_lon.is_none() {
        let (lat, lon) = exif_gps_coords(&exif);
        if meta.gps_lat.is_none() {
            meta.gps_lat = lat;
        }
        if meta.gps_lon.is_none() {
            meta.gps_lon = lon;
        }
    }
    if meta.sensor_crop_factor.is_none() {
        meta.sensor_crop_factor = exif_crop_factor_from_focal_plane(&exif, meta.width, meta.height);
    }
}

pub(crate) fn finalize_sensor_crop_factor(meta: &mut PhotoMetadata) {
    if let (Some(f35), Some(f)) = (meta.focal_length_35mm, meta.focal_length_mm)
        && f > 0.5
        && f35 > 0.5
    {
        let cf = f35 / f;
        if (0.4..=10.0).contains(&cf) {
            meta.sensor_crop_factor = Some(cf);
        }
    }
}

fn exif_lens_spec(exif: &exif::Exif) -> Option<[f32; 4]> {
    let field = exif.get_field(exif::Tag::LensSpecification, exif::In::PRIMARY)?;
    let exif::Value::Rational(v) = &field.value else {
        return None;
    };
    if v.len() < 4 {
        return None;
    }
    let vals: [f32; 4] = std::array::from_fn(|i| {
        if v[i].denom != 0 {
            v[i].to_f64() as f32
        } else {
            0.0
        }
    });
    vals.iter().all(|x| x.is_finite()).then_some(vals)
}

fn exif_crop_factor_from_focal_plane(exif: &exif::Exif, width: u32, height: u32) -> Option<f32> {
    if width == 0 || height == 0 {
        return None;
    }
    let rx = exif_rational_f32(exif, exif::Tag::FocalPlaneXResolution)?;
    let ry = exif_rational_f32(exif, exif::Tag::FocalPlaneYResolution)?;
    let unit = exif
        .get_field(exif::Tag::FocalPlaneResolutionUnit, exif::In::PRIMARY)
        .and_then(|f| f.value.get_uint(0))
        .unwrap_or(2);
    let mm_per_unit = match unit {
        2 => 25.4_f32, // inch
        3 => 10.0_f32, // cm
        4 => 1.0_f32,  // mm
        5 => 0.001_f32,
        _ => return None,
    };
    let sensor_w_mm = (width as f32 / rx) * mm_per_unit;
    let sensor_h_mm = (height as f32 / ry) * mm_per_unit;
    let diag_mm = sensor_w_mm.hypot(sensor_h_mm);
    let cf = 36.0_f32.hypot(24.0) / diag_mm;
    (0.4..=10.0).contains(&cf).then_some(cf)
}

pub(crate) fn populate_exif_fallback(path: &Path, meta: &mut PhotoMetadata) {
    let Ok(file) = File::open(path) else {
        return;
    };
    let mut reader = BufReader::new(file);
    let Ok(exif) = exif::Reader::new().read_from_container(&mut reader) else {
        return;
    };
    if let Some(make) = exif_string(&exif, exif::Tag::Make) {
        meta.raw_make = Some(make.clone());
        meta.make = make;
    }
    if let Some(model) = exif_string(&exif, exif::Tag::Model) {
        meta.raw_model = Some(model.clone());
        meta.model = model;
    }
    if let Some(lens) = exif_string(&exif, exif::Tag::LensModel) {
        meta.lens = Some(lens);
    }
    if meta.lens_make.is_none() {
        meta.lens_make = exif_string(&exif, exif::Tag::LensMake);
    }
    if meta.lens_spec.is_none() {
        meta.lens_spec = exif_lens_spec(&exif);
    }
    if let Some(f) = exif.get_field(exif::Tag::Orientation, exif::In::PRIMARY)
        && let Some(ori) = f.value.get_uint(0)
        && let Ok(ori_u16) = u16::try_from(ori)
    {
        meta.orientation = Orientation::from_exif_u16(ori_u16);
    }
    if let Some(f) = exif.get_field(exif::Tag::PhotographicSensitivity, exif::In::PRIMARY)
        && let Some(iso) = f.value.get_uint(0)
    {
        meta.iso = Some(iso);
    }
    if meta.aperture.is_none() {
        meta.aperture = exif_rational_f32(&exif, exif::Tag::FNumber);
    }
    if meta.focal_length_mm.is_none() {
        meta.focal_length_mm = exif_rational_f32(&exif, exif::Tag::FocalLength);
    }
    if meta.focal_length_35mm.is_none() {
        meta.focal_length_35mm = exif
            .get_field(exif::Tag::FocalLengthIn35mmFilm, exif::In::PRIMARY)
            .and_then(|f| f.value.get_uint(0))
            .filter(|&v| v > 0)
            .map(|v| v as f32);
    }
    if meta.subject_distance_m.is_none() {
        meta.subject_distance_m = exif_rational_f32(&exif, exif::Tag::SubjectDistance)
            .filter(|&v| v > 0.0 && v < 10_000.0);
    }
    if meta.shutter_speed.is_none() {
        meta.shutter_speed = exif_exposure_time(&exif);
    }
    if meta.capture_date.is_none() {
        meta.capture_date = exif_capture_date(&exif);
    }
    if meta.capture_timestamp_unix.is_none() {
        meta.capture_timestamp_unix = exif_capture_timestamp_unix(&exif);
    }
    if meta.gps_lat.is_none() || meta.gps_lon.is_none() {
        let (lat, lon) = exif_gps_coords(&exif);
        if meta.gps_lat.is_none() {
            meta.gps_lat = lat;
        }
        if meta.gps_lon.is_none() {
            meta.gps_lon = lon;
        }
    }
    if meta.sensor_crop_factor.is_none() {
        meta.sensor_crop_factor = exif_crop_factor_from_focal_plane(&exif, meta.width, meta.height);
    }
    finalize_sensor_crop_factor(meta);
}
