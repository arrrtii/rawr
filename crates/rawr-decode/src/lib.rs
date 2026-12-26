//! Multi-backend RAW and image decoder crate for `rawr`.
//!
//! Designed to support **all modern mirrorless camera RAWs** (Canon CR3, Sony ARW,
//! Nikon NEF/NRW, Fujifilm RAF Bayer & X-Trans, Olympus/OM ORF, Panasonic RW2,
//! Leica RWL/DNG, Apple ProRAW DNG, Hasselblad 3FR/FFF, Phase One IIQ) as well as
//! **older DSLR RAWs** (Canon CR2/CRW, Pentax PEF, Minolta MRW, Samsung SRW,
//! Kodak DCR/KDC, Epson ERF, Sigma X3F, Mamiya MEF, Leaf MOS) and standard RGB
//! formats (JPEG, PNG, TIFF, WebP).
//!
//! Decoding is abstracted behind [`RawDecoder`] so the default pure-Rust
//! [`RawlerBackend`] compiles cleanly on Windows, Linux, and macOS with zero C
//! dependencies, while an optional `libraw` feature slot is reserved for day-0
//! proprietary compression fallbacks.

pub mod embedded_optics;

use half::f16;
use rawler::decoders::{Decoder, RawDecodeParams, RawMetadata};
use rawler::imgop::xyz::Illuminant;
use rawler::rawimage::{RawImage, RawImageData, RawPhotometricInterpretation};
use rawler::rawsource::RawSource;
use rawr_color::{Mat3, SRGB_TO_REC2020, camera_to_rec2020_from_xyz_d50, srgb_to_linear};
use rawr_core::{CfaPattern, Orientation, PhotoMetadata};
use rayon::prelude::*;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::time::Instant;
use thiserror::Error;
use tracing::{debug, info, warn};

/// All RAW extensions recognized by `rawr` (mirrorless, DSLR, medium format, cinema DNG).
pub const RAW_EXTENSIONS: &[&str] = &[
    "arw", "cr2", "cr3", "crw", "nef", "nrw", "raf", "orf", "ori", "rw2", "dng", "pef", "rwl",
    "srw", "3fr", "fff", "iiq", "x3f", "erf", "mef", "mos", "mrw", "kdc", "dcr", "dcs", "ari",
    "crm", "qtk", "raw",
];

/// Standard non-RAW photo extensions also supported for mixed-folder editing.
pub const STANDARD_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "tif", "tiff", "webp"];

/// Common video extensions recognized for mixed-folder media browsing.
pub const VIDEO_EXTENSIONS: &[&str] = &["mp4", "mov", "m4v", "avi", "mkv"];

/// Returns true if `path` has a supported RAW or standard photo extension.
pub fn is_supported_photo(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    RAW_EXTENSIONS.contains(&lower.as_str()) || STANDARD_EXTENSIONS.contains(&lower.as_str())
}

/// Returns true if `path` has a supported video extension.
pub fn is_video_file(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    VIDEO_EXTENSIONS.contains(&lower.as_str())
}

/// Returns true if `path` has a supported photo (RAW or standard) or video extension.
pub fn is_supported_media(path: &Path) -> bool {
    is_supported_photo(path) || is_video_file(path)
}

/// Returns true if `path` has a camera RAW extension.
pub fn is_raw_file(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    RAW_EXTENSIONS.contains(&lower.as_str())
}

#[derive(Debug, Error)]
pub enum DecodeError {
    #[error("file not found or unreadable: {0}")]
    Io(#[from] std::io::Error),
    #[error("unsupported or unrecognized image format: {0}")]
    UnsupportedFormat(String),
    #[error("RAW decoder error ({backend}): {message}")]
    RawDecode {
        backend: &'static str,
        message: String,
    },
    #[error("standard image decode error: {0}")]
    StandardImage(#[from] image::ImageError),
}

/// GPU-ready decoded pixel payload.
#[derive(Debug, Clone)]
pub enum DecodedPixels {
    /// Lossless single-channel 12/14/16-bit sensor mosaic ready for GPU demosaicing.
    RawMosaic {
        /// Row-major `width * height` unsigned 16-bit sensor samples.
        samples: Vec<u16>,
        /// Bayer 2x2 or Fujifilm X-Trans 6x6 pattern aligned to `(0, 0)` of `samples`.
        cfa: CfaPattern,
        /// Per-channel black level `[R, G, B, G2]`.
        black_level: [f32; 4],
        /// Per-channel white saturation level `[R, G, B, G2]`.
        white_level: [f32; 4],
        /// As-shot white balance multipliers normalized so Green == 1.0 (`[R, G, B, 1.0]`).
        wb_coeffs: [f32; 4],
        /// White-balanced `Camera Linear RGB -> Linear Rec.2020 (D65)` 3x3 matrix.
        cam_to_rec2020: Mat3,
    },
    /// Already-demosaiced Linear Rec.2020 `RGBA16F` (packed as `u16` IEEE-754 half floats).
    /// Used for Apple ProRAW Linear DNGs, 3-channel raw files, and standard TIFF/PNG/JPEG.
    LinearRec2020F16 {
        /// `width * height * 4` `f16` raw bit patterns (`RGBA`).
        rgba_f16: Vec<u16>,
    },
}

/// Full decoded photo ready to upload into `rawr-gpu`.
#[derive(Debug, Clone)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub pixels: DecodedPixels,
    pub metadata: PhotoMetadata,
}

/// Pluggable decoder trait allowing seamless pure-Rust + optional FFI backend chaining.
pub trait RawDecoder: Send + Sync {
    fn name(&self) -> &'static str;
    fn can_decode(&self, path: &Path) -> bool;
    fn decode(&self, path: &Path) -> Result<DecodedImage, DecodeError>;
}

/// Pure-Rust RAW decoder powered by `rawler` (modern mirrorless + legacy DSLR + medium format).
pub struct RawlerBackend;

impl RawDecoder for RawlerBackend {
    fn name(&self) -> &'static str {
        "rawler (pure Rust)"
    }

    fn can_decode(&self, path: &Path) -> bool {
        is_raw_file(path)
    }

    fn decode(&self, path: &Path) -> Result<DecodedImage, DecodeError> {
        let start = Instant::now();
        let raw_source = RawSource::new(path).map_err(|e| DecodeError::RawDecode {
            backend: self.name(),
            message: e.to_string(),
        })?;
        let decoder = rawler::get_decoder(&raw_source).map_err(|e| DecodeError::RawDecode {
            backend: self.name(),
            message: e.to_string(),
        })?;

        let params = RawDecodeParams::default();
        let raw_meta = decoder.raw_metadata(&raw_source, &params).ok();
        let raw_image = decoder
            .raw_image(&raw_source, &params, false)
            .map_err(|e| DecodeError::RawDecode {
                backend: self.name(),
                message: e.to_string(),
            })?;

        let mut decoded = convert_rawler_image(
            raw_image,
            raw_meta.as_ref(),
            decoder.as_ref(),
            &raw_source,
            path,
            self.name(),
        )?;
        decoded.metadata.decode_ms = start.elapsed().as_secs_f32() * 1000.0;
        info!(
            "Decoded RAW {} ({}x{}, {}) via {} in {:.1} ms",
            decoded.metadata.display_name,
            decoded.width,
            decoded.height,
            decoded.metadata.cfa_label,
            decoded.metadata.decoder_backend,
            decoded.metadata.decode_ms
        );
        Ok(decoded)
    }
}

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

fn rawler_capture_date(raw_meta: &RawMetadata) -> Option<String> {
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

fn rawler_capture_timestamp_unix(raw_meta: &RawMetadata) -> Option<i64> {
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

fn rawler_gps_coords(raw_meta: &RawMetadata) -> (Option<f64>, Option<f64>) {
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

fn format_shutter_speed(num: u32, den: u32) -> Option<String> {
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
fn format_camera_model(make: Option<&str>, model: Option<&str>) -> Option<String> {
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

/// Fast embedded JPEG preview extraction without decoding the full RAW sensor buffer.
/// Foundation for Phase 1's sub-15 ms culling workflow.
pub fn extract_embedded_preview(path: &Path) -> Option<image::DynamicImage> {
    let raw_source = RawSource::new(path).ok()?;
    let decoder = rawler::get_decoder(&raw_source).ok()?;
    let params = RawDecodeParams::default();

    if let Ok(Some(img)) = decoder.preview_image(&raw_source, &params) {
        return Some(img);
    }
    if let Ok(Some(img)) = decoder.full_image(&raw_source, &params) {
        return Some(img);
    }
    if let Ok(Some(img)) = decoder.thumbnail_image(&raw_source, &params) {
        return Some(img);
    }
    None
}

/// Maximum total pixel count permitted before allocating decoded image buffers (250 MP).
const MAX_DECODE_PIXELS: usize = 250_000_000;
/// Maximum single image dimension permitted by `image::Limits` (65,536 px).
const MAX_DECODE_DIMENSION: u32 = 65_536;
/// Maximum allocation permitted inside `image-rs` decoders (4 GiB, enough for 250 MP RGBA32F).
const MAX_DECODE_ALLOC_BYTES: u64 = (MAX_DECODE_PIXELS as u64) * 16;

/// Standard RGB image decoder (JPEG, PNG, 8/16-bit TIFF, WebP) converted to Linear Rec.2020.
pub struct StandardImageBackend;

impl RawDecoder for StandardImageBackend {
    fn name(&self) -> &'static str {
        "image-rs (standard)"
    }

    fn can_decode(&self, path: &Path) -> bool {
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            return false;
        };
        STANDARD_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str())
    }

    fn decode(&self, path: &Path) -> Result<DecodedImage, DecodeError> {
        let start = Instant::now();

        let mut probe_limits = image::Limits::default();
        probe_limits.max_image_width = Some(MAX_DECODE_DIMENSION);
        probe_limits.max_image_height = Some(MAX_DECODE_DIMENSION);
        probe_limits.max_alloc = Some(MAX_DECODE_ALLOC_BYTES);

        let mut probe_reader = image::ImageReader::open(path)?.with_guessed_format()?;
        probe_reader.limits(probe_limits.clone());
        let (probed_w, probed_h) = probe_reader.into_dimensions()?;

        let probed_pixels = (probed_w as usize)
            .checked_mul(probed_h as usize)
            .ok_or_else(|| DecodeError::RawDecode {
                backend: self.name(),
                message: "image dimensions overflow".to_owned(),
            })?;
        if probed_w == 0 || probed_h == 0 || probed_pixels == 0 {
            return Err(DecodeError::RawDecode {
                backend: self.name(),
                message: "image has zero pixels".to_owned(),
            });
        }
        if probed_pixels > MAX_DECODE_PIXELS {
            return Err(DecodeError::RawDecode {
                backend: self.name(),
                message: format!(
                    "image dimensions {probed_w}x{probed_h} ({probed_pixels} pixels) exceed maximum supported {MAX_DECODE_PIXELS} pixels"
                ),
            });
        }

        let mut decode_limits = probe_limits;
        decode_limits.max_image_width = Some(probed_w);
        decode_limits.max_image_height = Some(probed_h);

        let mut decode_reader = image::ImageReader::open(path)?.with_guessed_format()?;
        decode_reader.limits(decode_limits);
        let dyn_img = decode_reader.decode()?;
        let rgb_f32 = dyn_img.to_rgb32f();
        let (width, height) = rgb_f32.dimensions();
        let src = rgb_f32.as_raw();

        let pixel_count = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| DecodeError::RawDecode {
                backend: self.name(),
                message: "image dimensions overflow".to_owned(),
            })?;
        if pixel_count == 0 {
            return Err(DecodeError::RawDecode {
                backend: self.name(),
                message: "image has zero pixels".to_owned(),
            });
        }
        if pixel_count > MAX_DECODE_PIXELS {
            return Err(DecodeError::RawDecode {
                backend: self.name(),
                message: format!(
                    "image dimensions {width}x{height} ({pixel_count} pixels) exceed maximum supported {MAX_DECODE_PIXELS} pixels"
                ),
            });
        }
        let rgba_len = pixel_count
            .checked_mul(4)
            .ok_or_else(|| DecodeError::RawDecode {
                backend: self.name(),
                message: "image RGBA buffer size overflow".to_owned(),
            })?;
        let expected_src_len =
            pixel_count
                .checked_mul(3)
                .ok_or_else(|| DecodeError::RawDecode {
                    backend: self.name(),
                    message: "image RGB buffer size overflow".to_owned(),
                })?;
        if src.len() < expected_src_len {
            return Err(DecodeError::RawDecode {
                backend: self.name(),
                message: format!(
                    "truncated RGB buffer: got {} floats, expected at least {expected_src_len}",
                    src.len()
                ),
            });
        }

        let mut rgba_f16 = vec![0u16; rgba_len];
        let one_f16 = f16::from_f32(1.0).to_bits();

        // Convert sRGB-encoded pixels -> Linear sRGB -> Linear Rec.2020 in parallel.
        rgba_f16
            .par_chunks_exact_mut(4)
            .enumerate()
            .for_each(|(i, dst)| {
                let s = i * 3;
                let lin_srgb = [
                    srgb_to_linear(src[s]),
                    srgb_to_linear(src[s + 1]),
                    srgb_to_linear(src[s + 2]),
                ];
                let rec = SRGB_TO_REC2020.mul_vec(lin_srgb);
                dst[0] = f16::from_f32(rec[0].max(0.0)).to_bits();
                dst[1] = f16::from_f32(rec[1].max(0.0)).to_bits();
                dst[2] = f16::from_f32(rec[2].max(0.0)).to_bits();
                dst[3] = one_f16;
            });

        let mut metadata = PhotoMetadata {
            path: Some(path.to_path_buf()),
            display_name: path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "Untitled".to_owned()),
            make: "Standard Image".to_owned(),
            model: path
                .extension()
                .map(|e| e.to_string_lossy().to_ascii_uppercase())
                .unwrap_or_default(),
            width,
            height,
            bit_depth: 8,
            cfa_label: CfaPattern::LinearRgb.label().to_owned(),
            decoder_backend: self.name().to_owned(),
            decode_ms: start.elapsed().as_secs_f32() * 1000.0,
            ..Default::default()
        };

        populate_exif_fallback(path, &mut metadata);

        Ok(DecodedImage {
            width,
            height,
            pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
            metadata,
        })
    }
}

/// Ordered multi-backend decoding pipeline.
pub struct DecodeChain {
    backends: Vec<Box<dyn RawDecoder>>,
}

impl Default for DecodeChain {
    fn default() -> Self {
        Self::new()
    }
}

impl DecodeChain {
    pub fn new() -> Self {
        let backends: Vec<Box<dyn RawDecoder>> =
            vec![Box::new(RawlerBackend), Box::new(StandardImageBackend)];
        Self { backends }
    }

    /// Decodes any supported RAW or standard photo by walking registered backends.
    pub fn decode_path(&self, path: &Path) -> Result<DecodedImage, DecodeError> {
        let mut last_err: Option<DecodeError> = None;
        for backend in &self.backends {
            if backend.can_decode(path) {
                match backend.decode(path) {
                    Ok(img) => return Ok(img),
                    Err(err) => {
                        warn!("Backend '{}' failed on {:?}: {err}", backend.name(), path);
                        last_err = Some(err);
                    }
                }
            }
        }
        Err(last_err.unwrap_or_else(|| DecodeError::UnsupportedFormat(path.display().to_string())))
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_raw_crop_bounds(
    backend_name: &'static str,
    raw_width: usize,
    raw_height: usize,
    crop_x: usize,
    crop_y: usize,
    crop_w: usize,
    crop_h: usize,
    cpp: usize,
    data_len: usize,
) -> Result<usize, DecodeError> {
    let raw_err = |message: String| DecodeError::RawDecode {
        backend: backend_name,
        message,
    };

    if raw_width == 0 || raw_height == 0 || crop_w == 0 || crop_h == 0 || cpp == 0 {
        return Err(raw_err(format!(
            "invalid RAW dimensions: raw={raw_width}x{raw_height}, crop=({crop_x},{crop_y},{crop_w}x{crop_h}), cpp={cpp}"
        )));
    }

    let pixel_count = crop_w
        .checked_mul(crop_h)
        .ok_or_else(|| raw_err("RAW crop dimensions overflow".to_owned()))?;
    if pixel_count > MAX_DECODE_PIXELS {
        return Err(raw_err(format!(
            "RAW image ({crop_w}x{crop_h} = {pixel_count} pixels) exceeds maximum supported {MAX_DECODE_PIXELS} pixels"
        )));
    }

    let last_row = crop_y
        .checked_add(crop_h - 1)
        .ok_or_else(|| raw_err("RAW crop Y offset overflow".to_owned()))?;
    let required_pixels = last_row
        .checked_mul(raw_width)
        .and_then(|v| v.checked_add(crop_x))
        .and_then(|v| v.checked_add(crop_w))
        .ok_or_else(|| raw_err("RAW buffer offset overflow".to_owned()))?;
    let required_samples = required_pixels
        .checked_mul(cpp)
        .ok_or_else(|| raw_err("RAW sample buffer size overflow".to_owned()))?;

    if data_len < required_samples {
        return Err(raw_err(format!(
            "truncated RAW buffer: got {data_len} samples, need at least {required_samples}"
        )));
    }

    Ok(pixel_count)
}

#[allow(clippy::too_many_arguments)]
fn convert_linear_raw_to_rgba_f16(
    backend_name: &'static str,
    src_f32: &[f32],
    raw_width: usize,
    raw_height: usize,
    cpp: usize,
    crop_x: usize,
    crop_y: usize,
    crop_w: usize,
    crop_h: usize,
    bl: &[f32],
    wl: &[f32],
    wb_coeffs: [f32; 4],
    cam_to_rec2020: Mat3,
) -> Result<Vec<u16>, DecodeError> {
    let pixel_count = validate_raw_crop_bounds(
        backend_name,
        raw_width,
        raw_height,
        crop_x,
        crop_y,
        crop_w,
        crop_h,
        cpp,
        src_f32.len(),
    )?;
    let rgba_len = pixel_count
        .checked_mul(4)
        .ok_or_else(|| DecodeError::RawDecode {
            backend: backend_name,
            message: "RAW RGBA buffer size overflow".to_owned(),
        })?;
    let row_stride = crop_w
        .checked_mul(4)
        .ok_or_else(|| DecodeError::RawDecode {
            backend: backend_name,
            message: "RAW row stride overflow".to_owned(),
        })?;

    let one_f16 = f16::from_f32(1.0).to_bits();
    let mut rgba_f16 = vec![0u16; rgba_len];
    rgba_f16
        .par_chunks_exact_mut(row_stride)
        .enumerate()
        .for_each(|(row, dst_row)| {
            let sy = crop_y + row;
            for col in 0..crop_w {
                let sx = crop_x + col;
                let base = (sy * raw_width + sx) * cpp;
                let mut rgb = [0.0f32; 3];
                for c in 0..3 {
                    let ch_idx = c.min(cpp - 1);
                    let raw_v = src_f32.get(base + ch_idx).copied().unwrap_or(0.0);
                    let b = bl
                        .get(ch_idx)
                        .copied()
                        .or_else(|| bl.first().copied())
                        .unwrap_or(0.0);
                    let w = wl
                        .get(ch_idx)
                        .copied()
                        .or_else(|| wl.first().copied())
                        .unwrap_or(65535.0)
                        .max(b + 1.0);
                    rgb[c] = ((raw_v - b) / (w - b)).max(0.0) * wb_coeffs[c];
                }
                let rec = cam_to_rec2020.mul_vec(rgb);
                let d = col * 4;
                dst_row[d] = f16::from_f32(rec[0].max(0.0)).to_bits();
                dst_row[d + 1] = f16::from_f32(rec[1].max(0.0)).to_bits();
                dst_row[d + 2] = f16::from_f32(rec[2].max(0.0)).to_bits();
                dst_row[d + 3] = one_f16;
            }
        });

    Ok(rgba_f16)
}

#[allow(clippy::too_many_arguments)]
fn extract_mosaic_crop_samples(
    backend_name: &'static str,
    data: &RawImageData,
    raw_width: usize,
    raw_height: usize,
    crop_x: usize,
    crop_y: usize,
    crop_w: usize,
    crop_h: usize,
    white_level: [f32; 4],
) -> Result<Vec<u16>, DecodeError> {
    let data_len = match data {
        RawImageData::Integer(src) => src.len(),
        RawImageData::Float(src) => src.len(),
    };
    let pixel_count = validate_raw_crop_bounds(
        backend_name,
        raw_width,
        raw_height,
        crop_x,
        crop_y,
        crop_w,
        crop_h,
        1,
        data_len,
    )?;

    let mut samples = vec![0u16; pixel_count];
    match data {
        RawImageData::Integer(src) => {
            samples
                .par_chunks_exact_mut(crop_w)
                .enumerate()
                .for_each(|(row, dst_row)| {
                    let sy = crop_y + row;
                    let src_start = sy * raw_width + crop_x;
                    dst_row.copy_from_slice(&src[src_start..src_start + crop_w]);
                });
        }
        RawImageData::Float(src) => {
            // Scale float DNG mosaic into 16-bit unsigned integer while adjusting levels.
            let max_wl = white_level.iter().copied().fold(1.0f32, f32::max).max(1.0);
            let scale = if max_wl <= 1.5 { 65535.0 } else { 1.0 };
            samples
                .par_chunks_exact_mut(crop_w)
                .enumerate()
                .for_each(|(row, dst_row)| {
                    let sy = crop_y + row;
                    let src_start = sy * raw_width + crop_x;
                    for col in 0..crop_w {
                        let v = (src[src_start + col] * scale).clamp(0.0, 65535.0);
                        dst_row[col] = v as u16;
                    }
                });
        }
    }

    Ok(samples)
}

fn convert_rawler_image(
    raw: RawImage,
    raw_meta: Option<&RawMetadata>,
    decoder: &dyn Decoder,
    raw_source: &RawSource,
    path: &Path,
    backend_name: &'static str,
) -> Result<DecodedImage, DecodeError> {
    let cam_to_rec2020 = extract_camera_to_rec2020(&raw);
    let wb_coeffs = normalize_wb_coeffs(raw.wb_coeffs);
    let black_level = extract_channel_black_level(&raw);
    let white_level = extract_channel_white_level(&raw);

    let mut metadata = build_photo_metadata(&raw, raw_meta, path, backend_name);
    populate_extra_optics_exif(path, &mut metadata);

    // Handle already-demosaiced 3-channel RAWs (Apple ProRAW Linear DNG, Leica M Monochrom, sRAW).
    if raw.cpp >= 3 || matches!(raw.photometric, RawPhotometricInterpretation::LinearRaw) {
        let (crop_x, crop_y, crop_w, crop_h) = resolve_crop_rect(&raw, 1);
        let cpp = raw.cpp.max(1);
        let raw_data_len = match &raw.data {
            RawImageData::Integer(src) => src.len(),
            RawImageData::Float(src) => src.len(),
        };
        validate_raw_crop_bounds(
            backend_name,
            raw.width,
            raw.height,
            crop_x,
            crop_y,
            crop_w,
            crop_h,
            cpp,
            raw_data_len,
        )?;

        let src_f32 = raw.data.as_f32();
        let bl = raw.blacklevel.as_vec();
        let wl = raw.whitelevel.as_vec();
        let rgba_f16 = convert_linear_raw_to_rgba_f16(
            backend_name,
            &src_f32,
            raw.width,
            raw.height,
            cpp,
            crop_x,
            crop_y,
            crop_w,
            crop_h,
            &bl,
            &wl,
            wb_coeffs,
            cam_to_rec2020,
        )?;

        metadata.width = crop_w as u32;
        metadata.height = crop_h as u32;
        metadata.cfa_label = CfaPattern::LinearRgb.label().to_owned();
        metadata.embedded_optics = embedded_optics::extract_embedded_optics(
            decoder,
            raw_source,
            crop_w as u32,
            crop_h as u32,
        );
        finalize_sensor_crop_factor(&mut metadata, Some(&raw));

        return Ok(DecodedImage {
            width: crop_w as u32,
            height: crop_h as u32,
            pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
            metadata,
        });
    }

    // Mosaic CFA sensor (Bayer 2x2 or Fujifilm X-Trans 6x6).
    let (cfa_raw, cfa_period) = extract_cfa_pattern(&raw);
    let (crop_x, crop_y, crop_w, crop_h) = resolve_crop_rect(&raw, cfa_period);
    let cfa = shift_cfa(&cfa_raw, crop_x, crop_y);

    let samples = extract_mosaic_crop_samples(
        backend_name,
        &raw.data,
        raw.width,
        raw.height,
        crop_x,
        crop_y,
        crop_w,
        crop_h,
        white_level,
    )?;

    // Adjust float-scaled levels if RawImageData::Float was normalized to [0, 1].
    let (final_bl, final_wl) = match &raw.data {
        RawImageData::Float(_) => {
            let max_wl = white_level.iter().copied().fold(0.0f32, f32::max);
            if max_wl <= 1.5 {
                (
                    black_level.map(|v| v * 65535.0),
                    white_level.map(|v| (v * 65535.0).max(1.0)),
                )
            } else {
                (black_level, white_level)
            }
        }
        RawImageData::Integer(_) => (black_level, white_level),
    };

    metadata.width = crop_w as u32;
    metadata.height = crop_h as u32;
    metadata.cfa_label = cfa.label().to_owned();
    metadata.embedded_optics =
        embedded_optics::extract_embedded_optics(decoder, raw_source, crop_w as u32, crop_h as u32);
    finalize_sensor_crop_factor(&mut metadata, Some(&raw));

    debug!(
        "RAW params: wb={wb_coeffs:?}, bl={final_bl:?}, wl={final_wl:?}, crop=({crop_x},{crop_y},{crop_w}x{crop_h})"
    );

    Ok(DecodedImage {
        width: crop_w as u32,
        height: crop_h as u32,
        pixels: DecodedPixels::RawMosaic {
            samples,
            cfa,
            black_level: final_bl,
            white_level: final_wl,
            wb_coeffs,
            cam_to_rec2020,
        },
        metadata,
    })
}

fn extract_cfa_pattern(raw: &RawImage) -> (CfaPattern, usize) {
    let raw_cfa = match &raw.photometric {
        RawPhotometricInterpretation::Cfa(cfg) => &cfg.cfa,
        _ => &raw.camera.cfa,
    };

    if raw_cfa.width == 6 && raw_cfa.height == 6 {
        let mut pat = Vec::with_capacity(36);
        for y in 0..6 {
            for x in 0..6 {
                pat.push((raw_cfa.color_at(y, x) as u8).min(2));
            }
        }
        (CfaPattern::XTrans6x6(pat), 6)
    } else if raw_cfa.width == 2 && raw_cfa.height == 2 {
        let pat = [
            (raw_cfa.color_at(0, 0) as u8).min(2),
            (raw_cfa.color_at(0, 1) as u8).min(2),
            (raw_cfa.color_at(1, 0) as u8).min(2),
            (raw_cfa.color_at(1, 1) as u8).min(2),
        ];
        (CfaPattern::Bayer2x2(pat), 2)
    } else {
        (CfaPattern::RGGB, 2)
    }
}

fn shift_cfa(cfa: &CfaPattern, dx: usize, dy: usize) -> CfaPattern {
    match cfa {
        CfaPattern::Bayer2x2(p) => {
            let mut out = [0u8; 4];
            for y in 0..2 {
                for x in 0..2 {
                    out[y * 2 + x] = p[((y + dy) & 1) * 2 + ((x + dx) & 1)];
                }
            }
            CfaPattern::Bayer2x2(out)
        }
        CfaPattern::XTrans6x6(p) if p.len() == 36 => {
            let mut out = vec![0u8; 36];
            for y in 0..6 {
                for x in 0..6 {
                    out[y * 6 + x] = p[((y + dy) % 6) * 6 + ((x + dx) % 6)];
                }
            }
            CfaPattern::XTrans6x6(out)
        }
        other => other.clone(),
    }
}

fn resolve_crop_rect(raw: &RawImage, align: usize) -> (usize, usize, usize, usize) {
    let rect = raw.crop_area.or(raw.active_area);
    let align = align.max(1);
    let (mut x, mut y, mut w, mut h) = match rect {
        Some(r) if r.d.w > 0 && r.d.h > 0 => (r.p.x, r.p.y, r.d.w, r.d.h),
        _ => (0, 0, raw.width, raw.height),
    };
    // Align origin upward to a multiple of CFA period to preserve exact Bayer/X-Trans phase.
    let rem_x = x % align;
    if rem_x != 0 {
        let delta = align - rem_x;
        x = (x + delta).min(raw.width);
        w = w.saturating_sub(delta);
    }
    let rem_y = y % align;
    if rem_y != 0 {
        let delta = align - rem_y;
        y = (y + delta).min(raw.height);
        h = h.saturating_sub(delta);
    }
    w = w.min(raw.width.saturating_sub(x));
    h = h.min(raw.height.saturating_sub(y));
    // Floor dimensions to even multiples so downstream shaders stay cleanly aligned.
    w = (w / align) * align;
    h = (h / align) * align;
    if w == 0 || h == 0 {
        (0, 0, raw.width, raw.height)
    } else {
        (x, y, w, h)
    }
}

fn extract_camera_to_rec2020(raw: &RawImage) -> Mat3 {
    // Prefer D65 or D50 color matrix from `raw.color_matrix`, falling back to `raw.xyz_to_cam`.
    let preferred_flat = raw
        .color_matrix
        .get(&Illuminant::D65)
        .or_else(|| raw.color_matrix.get(&Illuminant::D50))
        .or_else(|| raw.color_matrix.values().next());

    if let Some(flat) = preferred_flat
        && flat.len() >= 9
    {
        let m = [
            [flat[0], flat[1], flat[2]],
            [flat[3], flat[4], flat[5]],
            [flat[6], flat[7], flat[8]],
        ];
        if Mat3(m).determinant().abs() > 1e-6 {
            return camera_to_rec2020_from_xyz_d50(m);
        }
    }

    let legacy = [raw.xyz_to_cam[0], raw.xyz_to_cam[1], raw.xyz_to_cam[2]];
    if Mat3(legacy).determinant().abs() > 1e-6 {
        camera_to_rec2020_from_xyz_d50(legacy)
    } else {
        SRGB_TO_REC2020
    }
}

fn normalize_wb_coeffs(wb: [f32; 4]) -> [f32; 4] {
    if !wb[0].is_finite() || !wb[1].is_finite() || !wb[2].is_finite() || wb[1] <= 1e-5 {
        return [1.0, 1.0, 1.0, 1.0];
    }
    let g = if wb[3].is_finite() && wb[3] > 1e-5 {
        0.5 * (wb[1] + wb[3])
    } else {
        wb[1]
    };
    let r = (wb[0] / g).clamp(0.25, 8.0);
    let b = (wb[2] / g).clamp(0.25, 8.0);
    [r, 1.0, b, 1.0]
}

fn extract_channel_black_level(raw: &RawImage) -> [f32; 4] {
    let arr = raw.blacklevel.as_bayer_array();
    // Map Bayer 2x2 black levels into RGB averages if 4-channel, otherwise uniform.
    let cfa = match &raw.photometric {
        RawPhotometricInterpretation::Cfa(cfg) => &cfg.cfa,
        _ => &raw.camera.cfa,
    };
    if cfa.width == 2 && cfa.height == 2 && raw.blacklevel.levels.len() == 4 {
        let mut sums = [0.0f32; 3];
        let mut counts = [0.0f32; 3];
        for (i, &val) in arr.iter().enumerate() {
            let col = (cfa.color_at(i / 2, i % 2)).min(2);
            sums[col] += val;
            counts[col] += 1.0;
        }
        [
            sums[0] / counts[0].max(1.0),
            sums[1] / counts[1].max(1.0),
            sums[2] / counts[2].max(1.0),
            sums[1] / counts[1].max(1.0),
        ]
    } else {
        let avg = arr.iter().sum::<f32>() * 0.25;
        [avg, avg, avg, avg]
    }
}

fn extract_channel_white_level(raw: &RawImage) -> [f32; 4] {
    let arr = raw.whitelevel.as_bayer_array();
    let fallback = ((1u32 << raw.bps.clamp(8, 16)) - 1) as f32;
    let valid = arr.map(|v| if v > 1.0 { v } else { fallback });
    [valid[0], valid[1], valid[2], valid[3]]
}

fn build_photo_metadata(
    raw: &RawImage,
    raw_meta: Option<&RawMetadata>,
    path: &Path,
    backend_name: &'static str,
) -> PhotoMetadata {
    let mut meta = PhotoMetadata {
        path: Some(path.to_path_buf()),
        display_name: path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "Untitled.RAW".to_owned()),
        make: if raw.clean_make.is_empty() {
            raw.make.clone()
        } else {
            raw.clean_make.clone()
        },
        model: if raw.clean_model.is_empty() {
            raw.model.clone()
        } else {
            raw.clean_model.clone()
        },
        raw_make: (!raw.make.is_empty()).then(|| raw.make.clone()),
        raw_model: (!raw.model.is_empty()).then(|| raw.model.clone()),
        width: raw.width as u32,
        height: raw.height as u32,
        bit_depth: raw.bps.clamp(8, 16) as u8,
        is_raw: true,
        orientation: map_rawler_orientation(raw.orientation),
        decoder_backend: backend_name.to_owned(),
        ..Default::default()
    };

    if let Some(rm) = raw_meta {
        let exif = &rm.exif;
        meta.lens = rm
            .lens
            .as_ref()
            .map(|l| l.lens_name.clone())
            .or_else(|| exif.lens_model.clone());
        meta.lens_make = rm
            .lens
            .as_ref()
            .map(|l| l.lens_make.clone())
            .filter(|s| !s.is_empty())
            .or_else(|| exif.lens_make.clone());
        meta.lens_mount = rm
            .lens
            .as_ref()
            .map(|l| l.mount.clone())
            .filter(|s| !s.is_empty());
        meta.lens_spec = rm
            .lens
            .as_ref()
            .map(|l| {
                [
                    l.focal_range[0].as_f32(),
                    l.focal_range[1].as_f32(),
                    l.aperture_range[0].as_f32(),
                    l.aperture_range[1].as_f32(),
                ]
            })
            .or_else(|| {
                exif.lens_spec.map(|sp| {
                    [
                        sp[0].as_f32(),
                        sp[1].as_f32(),
                        sp[2].as_f32(),
                        sp[3].as_f32(),
                    ]
                })
            });
        meta.iso = exif
            .iso_speed
            .or(exif.recommended_exposure_index)
            .or_else(|| exif.iso_speed_ratings.map(u32::from));
        meta.aperture = exif.fnumber.map(|r| r.as_f32());
        meta.focal_length_mm = exif.focal_length.map(|r| r.as_f32());
        meta.subject_distance_m = exif
            .subject_distance
            .map(|r| r.as_f32())
            .filter(|&v| v.is_finite() && v > 0.0 && v < 10_000.0);
        meta.capture_date = rawler_capture_date(rm);
        meta.capture_timestamp_unix = rawler_capture_timestamp_unix(rm);
        let (gps_lat, gps_lon) = rawler_gps_coords(rm);
        meta.gps_lat = gps_lat;
        meta.gps_lon = gps_lon;
        if let Some(ori) = exif.orientation {
            meta.orientation = Orientation::from_exif_u16(ori);
        }
    }

    meta
}

/// Supplements `rawler` metadata with EXIF tags not exposed by `rawler::Exif`
/// (notably `FocalLengthIn35mmFilm`, `FocalPlaneResolution`, `LensMake`, `LensSpecification`,
/// `SubjectDistance`, GPS coordinates, and capture timestamp) for cross-sensor crop-factor
/// inference, lens disambiguation, and catalog indexing.
fn populate_extra_optics_exif(path: &Path, meta: &mut PhotoMetadata) {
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

fn finalize_sensor_crop_factor(meta: &mut PhotoMetadata, _raw: Option<&RawImage>) {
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

fn map_rawler_orientation(ori: rawler::Orientation) -> Orientation {
    match ori {
        rawler::Orientation::Rotate90 => Orientation::Rotate90Cw,
        rawler::Orientation::Rotate180 => Orientation::Rotate180,
        rawler::Orientation::Rotate270 => Orientation::Rotate270Cw,
        _ => Orientation::Normal,
    }
}

fn populate_exif_fallback(path: &Path, meta: &mut PhotoMetadata) {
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
    finalize_sensor_crop_factor(meta, None);
}

/// Generates a mathematically calibrated 14-bit synthetic Bayer RGGB RAW test image.
///
/// Includes:
/// - Smooth HDR sunset sky + specular sun highlight (> 1.0 raw headroom for AgX / highlight tests)
/// - 18% middle-gray band and -4 EV to +3 EV dynamic-range step wedge
/// - 12 Macbeth-inspired ColorChecker swatches (including skin tones & deep primaries)
/// - High-frequency radial zone plate for inspecting Bayer demosaic sharpness
pub fn generate_synthetic_bayer_raw(width: u32, height: u32) -> DecodedImage {
    let start = Instant::now();
    // Ensure even dimensions for Bayer 2x2 alignment
    let w = (width & !1).max(64);
    let h = (height & !1).max(64);

    let black = 512.0f32;
    let white = 16383.0f32; // 14-bit sensor ceiling
    let range = white - black;
    // Typical daylight camera WB gains (inverse applied when simulating raw sensor exposure)
    let wb = [2.05f32, 1.0, 1.55, 1.0];

    let swatches: [[f32; 3]; 12] = [
        [0.19, 0.11, 0.08], // dark skin
        [0.54, 0.34, 0.25], // light skin
        [0.14, 0.22, 0.37], // blue sky
        [0.13, 0.19, 0.08], // foliage
        [0.26, 0.21, 0.42], // blue flower
        [0.17, 0.48, 0.42], // bluish green
        [0.64, 0.24, 0.05], // orange
        [0.10, 0.14, 0.46], // purplish blue
        [0.54, 0.11, 0.14], // moderate red
        [0.16, 0.07, 0.20], // purple
        [0.37, 0.51, 0.08], // yellow green
        [0.72, 0.42, 0.04], // orange yellow
    ];

    let mut samples = vec![0u16; (w as usize) * (h as usize)];
    samples
        .par_chunks_exact_mut(w as usize)
        .enumerate()
        .for_each(|(y, row)| {
            let v = y as f32 / h as f32;
            for (x, dst) in row.iter_mut().enumerate() {
                let u = x as f32 / w as f32;

                // Scene linear Rec.2020 radiance before sensor simulation
                let mut scene = if v < 0.52 {
                    // Sunset sky gradient + HDR solar disc + mountain silhouettes
                    let horizon = (v / 0.52).powf(1.4);
                    let mut sky = [
                        0.06 + 1.45 * horizon * horizon,
                        0.12 + 0.62 * horizon,
                        0.38 * (1.0 - horizon * 0.65) + 0.12 * horizon,
                    ];

                    // Bright HDR sun disc for testing AgX highlight roll-off & exposure recovery
                    let dx = (u - 0.72) * (w as f32 / h as f32);
                    let dy = v - 0.28;
                    let dist = (dx * dx + dy * dy).sqrt();
                    let sun = (-dist * dist * 160.0).exp() * 3.8 + (-dist * 10.0).exp() * 0.85;
                    sky[0] += sun * 1.15;
                    sky[1] += sun * 0.88;
                    sky[2] += sun * 0.55;

                    // Layered distant mountain ridges (shadow recovery test!)
                    let ridge1 = 0.41 + 0.055 * (u * 9.0).sin() + 0.025 * (u * 23.0).cos();
                    let ridge2 = 0.46 + 0.035 * (u * 14.0 + 1.3).sin() + 0.015 * (u * 37.0).cos();
                    if v > ridge2 {
                        let shade = 0.012 + 0.018 * (u * 60.0 + v * 40.0).sin().abs();
                        [shade * 0.85, shade * 0.95, shade * 1.15]
                    } else if v > ridge1 {
                        let haze = 0.045 + 0.03 * (1.0 - (v - ridge1) * 12.0).clamp(0.0, 1.0);
                        [haze * 0.9, haze * 0.95, haze * 1.35]
                    } else {
                        sky
                    }
                } else if v < 0.66 {
                    // 12-stop EV dynamic range ramp (-4.5 EV .. +2.5 EV around 0.18 gray)
                    let ev = -4.5 + u * 7.0;
                    let lum = 0.18 * 2.0f32.powf(ev);
                    [lum, lum, lum]
                } else {
                    // Bottom strip: 12 ColorChecker patches on left (0..0.72) + zone plate on right (0.72..1.0)
                    if u < 0.72 {
                        let gx = ((u / 0.72) * 6.0).floor() as usize;
                        let gy = (((v - 0.66) / 0.34) * 2.0).floor() as usize;
                        let cell_u = ((u / 0.72) * 6.0).fract();
                        let cell_v = (((v - 0.66) / 0.34) * 2.0).fract();
                        if cell_u < 0.08 || cell_u > 0.92 || cell_v < 0.10 || cell_v > 0.90 {
                            [0.025, 0.025, 0.025] // dark matte frame
                        } else {
                            let idx = (gy.min(1) * 6 + gx.min(5)).min(11);
                            SRGB_TO_REC2020.mul_vec(swatches[idx])
                        }
                    } else {
                        // Resolution test zone plate (concentric high-frequency rings)
                        let cx = (u - 0.86) * (w as f32 / h as f32);
                        let cy = v - 0.83;
                        let r2 = cx * cx + cy * cy;
                        let ring = 0.5 + 0.5 * (r2 * 2400.0).cos();
                        let val = 0.03 + 0.42 * ring;
                        [val, val, val]
                    }
                };

                // Simulate raw sensor exposure (divide by camera WB so GPU WB restores neutral)
                let c = CfaPattern::RGGB.color_at(x, y) as usize;
                scene[c] = (scene[c] / wb[c]).max(0.0);
                // Sensor clips at 1.0 raw ceiling (black..white)
                let sensor_val = (black + scene[c].clamp(0.0, 1.0) * range).round();
                *dst = sensor_val as u16;
            }
        });

    let metadata = PhotoMetadata {
        path: None,
        display_name: "Synthetic_14bit_Test.RAW".to_owned(),
        make: "RAWR Virtual Lab".to_owned(),
        model: "14-bit Calibration Sensor".to_owned(),
        raw_make: Some("RAWR Virtual Lab".to_owned()),
        raw_model: Some("14-bit Calibration Sensor".to_owned()),
        lens: Some("50mm f/1.4 Reference".to_owned()),
        lens_make: None,
        lens_mount: None,
        lens_spec: Some([50.0, 50.0, 1.4, 1.4]),
        width: w,
        height: h,
        bit_depth: 14,
        iso: Some(100),
        shutter_speed: Some("1/250s".to_owned()),
        aperture: Some(2.8),
        focal_length_mm: Some(50.0),
        focal_length_35mm: Some(50.0),
        subject_distance_m: Some(10.0),
        sensor_crop_factor: Some(1.0),
        is_raw: true,
        embedded_optics: None,
        capture_date: None,
        gps_lat: None,
        gps_lon: None,
        capture_timestamp_unix: None,
        orientation: Orientation::Normal,
        cfa_label: CfaPattern::RGGB.label().to_owned(),
        decoder_backend: "synthetic-bayer-14bit".to_owned(),
        decode_ms: start.elapsed().as_secs_f32() * 1000.0,
    };

    DecodedImage {
        width: w,
        height: h,
        pixels: DecodedPixels::RawMosaic {
            samples,
            cfa: CfaPattern::RGGB,
            black_level: [black; 4],
            white_level: [white; 4],
            wb_coeffs: wb,
            cam_to_rec2020: Mat3::IDENTITY,
        },
        metadata,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_modern_mirrorless_and_dslr_extensions() {
        for ext in [
            "CR3", "ARW", "NEF", "RAF", "ORF", "RW2", "DNG", "CR2", "PEF", "3FR", "IIQ", "SRW",
            "X3F", "jpg", "tiff",
        ] {
            let p = Path::new("photo").with_extension(ext);
            assert!(is_supported_photo(&p), "expected {ext} to be supported");
        }
        assert!(!is_supported_photo(Path::new("notes.txt")));
    }

    #[test]
    fn generates_valid_14bit_synthetic_bayer_raw() {
        let img = generate_synthetic_bayer_raw(640, 426);
        assert_eq!(img.width, 640);
        assert_eq!(img.height, 426);
        assert_eq!(img.metadata.bit_depth, 14);
        match img.pixels {
            DecodedPixels::RawMosaic {
                samples,
                black_level,
                white_level,
                ..
            } => {
                assert_eq!(samples.len(), 640 * 426);
                let min_v = *samples.iter().min().unwrap();
                let max_v = *samples.iter().max().unwrap();
                assert!(min_v >= black_level[0] as u16);
                assert!(max_v <= white_level[0] as u16);
                assert!(max_v > 10000, "HDR sun should reach near 14-bit ceiling");
            }
            _ => panic!("expected RawMosaic"),
        }
    }

    #[test]
    fn quick_exif_date_normalization_and_camera_model_formatting() {
        assert_eq!(
            normalize_exif_date("2025:08:14 19:42:10").as_deref(),
            Some("2025-08-14")
        );
        assert_eq!(
            normalize_exif_date("\"2025-08-14T19:42:10Z\"").as_deref(),
            Some("2025-08-14")
        );
        assert_eq!(
            normalize_exif_date("2025/08/14").as_deref(),
            Some("2025-08-14")
        );
        assert_eq!(normalize_exif_date("0000:00:00 00:00:00"), None);
        assert_eq!(normalize_exif_date("not-a-date"), None);
        assert_eq!(normalize_exif_date("2025:13:01 00:00:00"), None);

        assert_eq!(
            format_camera_model(Some("Sony"), Some("ILCE-7RM5")).as_deref(),
            Some("Sony ILCE-7RM5")
        );
        assert_eq!(
            format_camera_model(Some("Nikon"), Some("Z 8")).as_deref(),
            Some("Nikon Z 8")
        );
        assert_eq!(
            format_camera_model(Some("Canon"), Some("Canon EOS R5")).as_deref(),
            Some("Canon EOS R5")
        );
        assert_eq!(
            format_camera_model(Some("NIKON CORPORATION"), Some("NIKON Z 8")).as_deref(),
            Some("NIKON Z 8")
        );
        assert_eq!(format_shutter_speed(1, 500).as_deref(), Some("1/500s"));
        assert_eq!(format_shutter_speed(3, 2).as_deref(), Some("1.5s"));
        assert_eq!(format_shutter_speed(0, 100), None);
    }

    #[test]
    fn extract_quick_exif_non_exif_png_returns_graceful_empty() {
        let png_path =
            std::env::temp_dir().join(format!("rawr_decode_no_exif_{}.png", std::process::id()));
        let img = image::RgbImage::from_pixel(4, 4, image::Rgb([128, 64, 32]));
        img.save(&png_path).unwrap();

        let exif = extract_quick_exif(&png_path);
        assert_eq!(exif, QuickExif::default());

        let _ = std::fs::remove_file(&png_path);
    }

    #[test]
    fn video_and_supported_media_extensions() {
        for ext in ["mp4", "MOV", "m4v", "avi", "MKV"] {
            let p = Path::new("clip").with_extension(ext);
            assert!(is_video_file(&p), "expected {ext} to be a video file");
            assert!(
                is_supported_media(&p),
                "expected {ext} to be supported media"
            );
            assert!(
                !is_supported_photo(&p),
                "expected {ext} NOT to be a supported photo"
            );
        }

        let raw = Path::new("shot.ARW");
        assert!(!is_video_file(raw));
        assert!(is_supported_photo(raw));
        assert!(is_supported_media(raw));

        let jpg = Path::new("shot.jpg");
        assert!(!is_video_file(jpg));
        assert!(is_supported_photo(jpg));
        assert!(is_supported_media(jpg));

        let txt = Path::new("readme.txt");
        assert!(!is_video_file(txt));
        assert!(!is_supported_photo(txt));
        assert!(!is_supported_media(txt));
    }

    #[test]
    fn dms_gps_decimal_conversion() {
        // San Francisco: 37° 46' 29.64" N, 122° 25' 9.84" W
        let sf_lat = dms_to_decimal_degrees(37.0, 46.0, 29.64, Some("N"), 90.0).unwrap();
        let sf_lon = dms_to_decimal_degrees(122.0, 25.0, 9.84, Some("W"), 180.0).unwrap();
        assert!((sf_lat - 37.7749).abs() < 1e-4);
        assert!((sf_lon - (-122.4194)).abs() < 1e-4);

        // Sydney: 33° 52' 07.68" S, 151° 12' 33.48" E
        let syd_lat = dms_to_decimal_degrees(33.0, 52.0, 7.68, Some("S"), 90.0).unwrap();
        let syd_lon = dms_to_decimal_degrees(151.0, 12.0, 33.48, Some("E"), 180.0).unwrap();
        assert!((syd_lat - (-33.8688)).abs() < 1e-4);
        assert!((syd_lon - 151.2093).abs() < 1e-4);

        // Out-of-range / invalid values are rejected cleanly.
        assert_eq!(
            dms_to_decimal_degrees(95.0, 0.0, 0.0, Some("N"), 90.0),
            None
        );
        assert_eq!(
            dms_to_decimal_degrees(185.0, 0.0, 0.0, Some("E"), 180.0),
            None
        );
        assert_eq!(
            dms_to_decimal_degrees(-10.0, 0.0, 0.0, Some("N"), 90.0),
            None
        );
        assert_eq!(
            dms_to_decimal_degrees(f64::NAN, 0.0, 0.0, Some("N"), 90.0),
            None
        );
    }

    #[test]
    fn exif_datetime_to_unix_timestamp() {
        // Epoch
        assert_eq!(parse_exif_datetime_to_unix("1970:01:01 00:00:00"), Some(0));
        // Y2K
        assert_eq!(
            parse_exif_datetime_to_unix("2000:01:01 00:00:00"),
            Some(946_684_800)
        );
        // Leap day 2024-02-29 12:30:45
        assert_eq!(
            parse_exif_datetime_to_unix("2024:02:29 12:30:45"),
            Some(1_709_164_800 + 12 * 3600 + 30 * 60 + 45)
        );
        // ISO format with quotes & trailing Z
        assert_eq!(
            parse_exif_datetime_to_unix("\"2025-08-14T19:42:10Z\""),
            Some(1_755_200_530)
        );
        // Invalid dates & times rejected
        assert_eq!(parse_exif_datetime_to_unix("2023:02:29 00:00:00"), None); // not a leap year
        assert_eq!(parse_exif_datetime_to_unix("0000:00:00 00:00:00"), None);
        assert_eq!(parse_exif_datetime_to_unix("2025:08:14 25:00:00"), None);
        assert_eq!(parse_exif_datetime_to_unix("2025:08:14"), None);
    }

    #[test]
    fn raw_decode_handles_empty_levels_and_rejects_truncated_buffers_without_panicking() {
        // 1. Empty black/white level slices on linear RAW must fall back cleanly (0.0 / 65535.0) without panicking.
        let src_ok = vec![32768.0f32; 4 * 4 * 3];
        let rgba = convert_linear_raw_to_rgba_f16(
            "test",
            &src_ok,
            4,
            4,
            3,
            0,
            0,
            4,
            4,
            &[],
            &[],
            [1.0, 1.0, 1.0, 1.0],
            SRGB_TO_REC2020,
        )
        .expect("empty black/white levels should succeed with safe defaults");
        assert_eq!(rgba.len(), 4 * 4 * 4);

        // 2. Truncated linear RAW buffer returns Err instead of panicking.
        let src_short = vec![100.0f32; 10];
        assert!(matches!(
            convert_linear_raw_to_rgba_f16(
                "test",
                &src_short,
                4,
                4,
                3,
                0,
                0,
                4,
                4,
                &[],
                &[],
                [1.0, 1.0, 1.0, 1.0],
                SRGB_TO_REC2020,
            ),
            Err(DecodeError::RawDecode { .. })
        ));

        // 3. Zero crop dimensions or overflowing offsets return Err.
        assert!(matches!(
            validate_raw_crop_bounds("test", 4, 4, 0, 0, 0, 4, 1, 16),
            Err(DecodeError::RawDecode { .. })
        ));
        assert!(matches!(
            validate_raw_crop_bounds("test", usize::MAX, 4, 0, 1, 4, 4, 1, 16),
            Err(DecodeError::RawDecode { .. })
        ));

        // 4. Truncated mosaic RAW buffer (both integer and float) returns Err instead of panicking.
        let truncated_int = RawImageData::Integer(vec![0u16; 10]);
        assert!(matches!(
            extract_mosaic_crop_samples("test", &truncated_int, 8, 8, 0, 0, 8, 8, [65535.0; 4]),
            Err(DecodeError::RawDecode { .. })
        ));
        let truncated_float = RawImageData::Float(vec![0.0f32; 10]);
        assert!(matches!(
            extract_mosaic_crop_samples("test", &truncated_float, 8, 8, 0, 0, 8, 8, [1.0; 4]),
            Err(DecodeError::RawDecode { .. })
        ));
    }

    #[test]
    fn standard_image_backend_reads_portrait_exif_orientation() {
        use std::io::Cursor;

        // Encode a tiny 2x2 JPEG into memory, then inject a minimal APP1 Exif segment with Orientation = 6 (Rotate90Cw).
        let img = image::RgbImage::from_pixel(2, 2, image::Rgb([200, 100, 50]));
        let mut jpeg_buf = Cursor::new(Vec::new());
        img.write_to(&mut jpeg_buf, image::ImageFormat::Jpeg)
            .expect("encode tiny JPEG");
        let jpeg_raw = jpeg_buf.into_inner();
        assert_eq!(&jpeg_raw[0..2], &[0xFF, 0xD8]);

        // Minimal little-endian TIFF IFD0 containing a single Orientation (0x0112) SHORT = 6 tag.
        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"Exif\0\0");
        tiff.extend_from_slice(b"II"); // little-endian
        tiff.extend_from_slice(&42u16.to_le_bytes());
        tiff.extend_from_slice(&8u32.to_le_bytes()); // IFD0 offset
        tiff.extend_from_slice(&1u16.to_le_bytes()); // 1 IFD entry
        tiff.extend_from_slice(&0x0112u16.to_le_bytes()); // Tag: Orientation
        tiff.extend_from_slice(&3u16.to_le_bytes()); // Type: SHORT
        tiff.extend_from_slice(&1u32.to_le_bytes()); // Count: 1
        tiff.extend_from_slice(&6u16.to_le_bytes()); // Value: 6 (Rotate90Cw)
        tiff.extend_from_slice(&0u16.to_le_bytes()); // padding
        tiff.extend_from_slice(&0u32.to_le_bytes()); // Next IFD offset = 0

        let mut with_exif = Vec::with_capacity(jpeg_raw.len() + tiff.len() + 4);
        with_exif.extend_from_slice(&jpeg_raw[0..2]); // SOI
        with_exif.extend_from_slice(&[0xFF, 0xE1]); // APP1
        let app1_len = (tiff.len() + 2) as u16;
        with_exif.extend_from_slice(&app1_len.to_be_bytes());
        with_exif.extend_from_slice(&tiff);
        with_exif.extend_from_slice(&jpeg_raw[2..]);

        let tmp_path = std::env::temp_dir().join(format!(
            "rawr_decode_portrait_exif_{}.jpg",
            std::process::id()
        ));
        std::fs::write(&tmp_path, &with_exif).unwrap();

        let decoded = StandardImageBackend
            .decode(&tmp_path)
            .expect("should decode EXIF JPEG");
        let _ = std::fs::remove_file(&tmp_path);

        assert_eq!(decoded.metadata.orientation, Orientation::Rotate90Cw);
    }

    #[test]
    fn standard_image_backend_rejects_oversized_png_header_before_decode() {
        fn crc32_ieee(data: &[u8]) -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &byte in data {
                crc ^= u32::from(byte);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
                }
            }
            !crc
        }

        // Minimal PNG header claiming 20,000 x 20,000 (400 MP > MAX_DECODE_PIXELS) with no pixel payload.
        let mut png = Vec::new();
        png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        let mut ihdr = Vec::with_capacity(17);
        ihdr.extend_from_slice(b"IHDR");
        ihdr.extend_from_slice(&20_000u32.to_be_bytes());
        ihdr.extend_from_slice(&20_000u32.to_be_bytes());
        ihdr.push(8); // bit depth
        ihdr.push(2); // color type RGB
        ihdr.push(0); // compression
        ihdr.push(0); // filter
        ihdr.push(0); // interlace
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(&ihdr);
        png.extend_from_slice(&crc32_ieee(&ihdr).to_be_bytes());
        // Include an empty IDAT chunk so PNG header parsing reaches dimensions without pixel data.
        png.extend_from_slice(&0u32.to_be_bytes());
        png.extend_from_slice(b"IDAT");
        png.extend_from_slice(&crc32_ieee(b"IDAT").to_be_bytes());

        let tmp_path = std::env::temp_dir().join(format!(
            "rawr_decode_oversized_png_header_{}.png",
            std::process::id()
        ));
        std::fs::write(&tmp_path, &png).unwrap();

        let err = StandardImageBackend
            .decode(&tmp_path)
            .expect_err("oversized 400 MP PNG header must be rejected pre-decode");
        let _ = std::fs::remove_file(&tmp_path);

        match err {
            DecodeError::RawDecode { message, .. } => {
                assert!(
                    message.contains("exceed maximum supported"),
                    "unexpected error message: {message}"
                );
            }
            other => panic!("expected DecodeError::RawDecode for oversized PNG, got {other:?}"),
        }
    }
}
