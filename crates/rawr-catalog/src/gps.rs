//! GPX tracklog parser, timestamp interpolation, and batch auto-geotagging.

use crate::CatalogService;
use crate::db::CatalogEntry;
use quick_xml::Reader;
use quick_xml::events::Event;

/// A single timestamped GPS coordinate parsed from a GPX trackpoint or waypoint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpxPoint {
    pub lat: f64,
    pub lon: f64,
    pub timestamp_unix: i64,
}

/// Parses standard GPX `<trkpt lat="..." lon="..."><time>...</time></trkpt>` and
/// `<wpt lat="..." lon="..."><time>...</time></wpt>` elements, returning points
/// sorted ascending by `timestamp_unix`.
pub fn parse_gpx_track(xml: &str) -> Result<Vec<GpxPoint>, String> {
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(true);

    let mut buf = Vec::new();
    let mut points = Vec::new();
    let mut current_coords: Option<(f64, f64)> = None;
    let mut in_time = false;
    let mut current_time: Option<i64> = None;

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) => {
                let local = local_tag_name(e.name().as_ref());
                if local.eq_ignore_ascii_case("trkpt") || local.eq_ignore_ascii_case("wpt") {
                    current_coords = parse_lat_lon_attrs(e);
                    current_time = None;
                } else if current_coords.is_some() && local.eq_ignore_ascii_case("time") {
                    in_time = true;
                }
            }
            Ok(Event::Text(ref e)) => {
                if in_time
                    && let Ok(txt) = e.unescape()
                    && let Some(ts) = parse_iso8601_to_unix(&txt)
                {
                    current_time = Some(ts);
                }
            }
            Ok(Event::End(ref e)) => {
                let local = local_tag_name(e.name().as_ref());
                if local.eq_ignore_ascii_case("time") {
                    in_time = false;
                } else if local.eq_ignore_ascii_case("trkpt") || local.eq_ignore_ascii_case("wpt") {
                    if let (Some((lat, lon)), Some(timestamp_unix)) = (current_coords, current_time)
                    {
                        points.push(GpxPoint {
                            lat,
                            lon,
                            timestamp_unix,
                        });
                    }
                    current_coords = None;
                    current_time = None;
                    in_time = false;
                }
            }
            Ok(Event::Eof) => break,
            Err(err) => return Err(format!("Failed to parse GPX XML: {err}")),
            _ => {}
        }
        buf.clear();
    }

    points.sort_by_key(|p| p.timestamp_unix);
    Ok(points)
}

/// Matches a photo capture timestamp against a `timestamp_unix`-sorted GPX `track`.
///
/// - Exact timestamp match returns that point's `(lat, lon)`.
/// - When bracketed between two points both within `max_gap_secs`, linearly interpolates
///   `(lat, lon)` (including antimeridian `±180°` wraparound).
/// - When within `max_gap_secs` of a single endpoint (start/end of track or next to a gap),
///   snaps to the nearer point.
/// - Returns `None` if `track` is empty, `max_gap_secs < 0`, or no point is within `max_gap_secs`.
pub fn match_photo_to_gpx(
    photo_timestamp_unix: i64,
    track: &[GpxPoint],
    max_gap_secs: i64,
) -> Option<(f64, f64)> {
    if track.is_empty() || max_gap_secs < 0 {
        return None;
    }

    let idx = track.partition_point(|p| p.timestamp_unix < photo_timestamp_unix);

    if idx < track.len() && track[idx].timestamp_unix == photo_timestamp_unix {
        return Some((track[idx].lat, track[idx].lon));
    }

    if idx == 0 {
        let first = track[0];
        let gap = first.timestamp_unix.saturating_sub(photo_timestamp_unix);
        return (gap <= max_gap_secs).then_some((first.lat, first.lon));
    }

    if idx == track.len() {
        let last = track[track.len() - 1];
        let gap = photo_timestamp_unix.saturating_sub(last.timestamp_unix);
        return (gap <= max_gap_secs).then_some((last.lat, last.lon));
    }

    let before = track[idx - 1];
    let after = track[idx];
    let gap_before = photo_timestamp_unix.saturating_sub(before.timestamp_unix);
    let gap_after = after.timestamp_unix.saturating_sub(photo_timestamp_unix);

    if gap_before <= max_gap_secs && gap_after <= max_gap_secs {
        let span = after.timestamp_unix - before.timestamp_unix;
        if span <= 0 {
            return Some((before.lat, before.lon));
        }
        let t = (photo_timestamp_unix - before.timestamp_unix) as f64 / span as f64;
        let lat = before.lat + (after.lat - before.lat) * t;
        let lon = interpolate_lon(before.lon, after.lon, t);
        return Some((lat, lon));
    }

    if gap_before <= max_gap_secs && gap_before <= gap_after {
        return Some((before.lat, before.lon));
    }
    if gap_after <= max_gap_secs {
        return Some((after.lat, after.lon));
    }

    None
}

/// Matches `entries` against `track` using `capture_timestamp_unix.unwrap_or(mtime_unix)`,
/// writes matched `(gps_lat, gps_lon)` into each entry's sidecar + SQLite index via
/// [`CatalogService::update_curation_quick`], and returns the number of entries geotagged.
pub fn geotag_entries_from_gpx(
    service: &CatalogService,
    entries: &[CatalogEntry],
    track: &[GpxPoint],
    max_gap_secs: i64,
) -> usize {
    if track.is_empty() || max_gap_secs < 0 {
        return 0;
    }

    let mut sorted_buf: Vec<GpxPoint>;
    let ordered: &[GpxPoint] = if track
        .windows(2)
        .all(|w| w[0].timestamp_unix <= w[1].timestamp_unix)
    {
        track
    } else {
        sorted_buf = track.to_vec();
        sorted_buf.sort_by_key(|p| p.timestamp_unix);
        &sorted_buf
    };

    let mut tagged = 0usize;
    for entry in entries {
        let ts = entry.capture_timestamp_unix.unwrap_or(entry.mtime_unix);
        if let Some((lat, lon)) = match_photo_to_gpx(ts, ordered, max_gap_secs)
            && service
                .update_curation_quick(&entry.path, |c| {
                    c.gps_lat = Some(lat);
                    c.gps_lon = Some(lon);
                })
                .is_ok()
        {
            tagged += 1;
        }
    }
    tagged
}

fn interpolate_lon(lon0: f64, lon1: f64, t: f64) -> f64 {
    let mut delta = lon1 - lon0;
    if delta > 180.0 {
        delta -= 360.0;
    } else if delta < -180.0 {
        delta += 360.0;
    }
    let mut res = lon0 + delta * t;
    if res > 180.0 {
        res -= 360.0;
    } else if res < -180.0 {
        res += 360.0;
    }
    res
}

fn local_tag_name(raw: &[u8]) -> String {
    let s = String::from_utf8_lossy(raw);
    match s.rsplit_once(':') {
        Some((_, local)) => local.to_owned(),
        None => s.into_owned(),
    }
}

fn parse_lat_lon_attrs(e: &quick_xml::events::BytesStart<'_>) -> Option<(f64, f64)> {
    let mut lat: Option<f64> = None;
    let mut lon: Option<f64> = None;
    for attr in e.attributes().flatten() {
        let key = local_tag_name(attr.key.as_ref());
        let val = attr
            .unescape_value()
            .map(|v| v.into_owned())
            .unwrap_or_default();
        if key.eq_ignore_ascii_case("lat") {
            lat = val.trim().parse::<f64>().ok();
        } else if key.eq_ignore_ascii_case("lon") {
            lon = val.trim().parse::<f64>().ok();
        }
    }
    match (lat, lon) {
        (Some(la), Some(lo))
            if la.is_finite() && lo.is_finite() && la.abs() <= 90.0 && lo.abs() <= 180.0 =>
        {
            Some((la, lo))
        }
        _ => None,
    }
}

/// Parses ISO-8601 UTC / offset datetime strings like `"2025-08-14T10:30:00Z"`,
/// `"2025-08-14T10:30:00.250Z"`, or `"2025-08-14T12:30:00+02:00"` into Unix seconds.
fn parse_iso8601_to_unix(raw: &str) -> Option<i64> {
    let s = raw.trim();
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

    if sep1 != b'-'
        || sep2 != b'-'
        || !matches!(dt_sep, b'T' | b't' | b' ')
        || t_sep1 != b':'
        || t_sep2 != b':'
    {
        return None;
    }

    if !(1900..=2200).contains(&year)
        || !(1..=12).contains(&month)
        || day < 1
        || day > days_in_month(year, month)
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&minute)
        || !(0..=59).contains(&second)
    {
        return None;
    }

    let mut rest = &s[19..];
    // Skip optional fractional seconds (e.g., ".123")
    if let Some(after_dot) = rest.strip_prefix('.') {
        let frac_end = after_dot
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(after_dot.len());
        rest = &after_dot[frac_end..];
    }

    let offset_secs: i64 = if rest.is_empty() || rest.eq_ignore_ascii_case("Z") {
        0
    } else {
        let sign_char = rest.chars().next().filter(|&c| c == '+' || c == '-')?;
        let tz = &rest[1..];
        let (hh_str, mm_str) = if let Some((h, m)) = tz.split_once(':') {
            (h, m)
        } else if tz.len() == 4 && tz.is_ascii() {
            (&tz[..2], &tz[2..4])
        } else {
            return None;
        };
        let off_h: i64 = hh_str.parse().ok()?;
        let off_m: i64 = mm_str.parse().ok()?;
        if !(0..=23).contains(&off_h) || !(0..=59).contains(&off_m) {
            return None;
        }
        let mag = off_h * 3_600 + off_m * 60;
        if sign_char == '+' { mag } else { -mag }
    };

    let days = days_from_civil(year, month, day);
    Some(days * 86_400 + hour * 3_600 + minute * 60 + second - offset_secs)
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

fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let m = month as i64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + (day as i64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CatalogFilter, load_sidecar};

    #[test]
    fn parse_gpx_track_handles_trkpt_wpt_offsets_and_sorting() {
        let gpx = r#"<?xml version="1.0" encoding="UTF-8"?>
        <gpx version="1.1" creator="rawr-test">
          <wpt lat="46.0207" lon="7.7491">
            <time>2025-08-14T10:02:00Z</time>
          </wpt>
          <trk>
            <trkseg>
              <trkpt lat="46.0000" lon="7.7000">
                <ele>1600</ele>
                <time>2025-08-14T10:00:00Z</time>
              </trkpt>
              <trkpt lat="46.0400" lon="7.7800">
                <time>2025-08-14T12:04:00.500+02:00</time>
              </trkpt>
            </trkseg>
          </trk>
        </gpx>"#;

        let pts = parse_gpx_track(gpx).unwrap();
        assert_eq!(pts.len(), 3);
        assert!(pts[0].timestamp_unix < pts[1].timestamp_unix);
        assert!(pts[1].timestamp_unix < pts[2].timestamp_unix);
        assert_eq!(pts[1].timestamp_unix - pts[0].timestamp_unix, 120);
        assert_eq!(pts[2].timestamp_unix - pts[1].timestamp_unix, 120);
        assert!((pts[0].lat - 46.0).abs() < 1e-6);
        assert!((pts[2].lon - 7.78).abs() < 1e-6);
    }

    #[test]
    fn match_photo_to_gpx_interpolates_and_respects_max_gap() {
        let track = vec![
            GpxPoint {
                lat: 46.0,
                lon: 7.0,
                timestamp_unix: 1000,
            },
            GpxPoint {
                lat: 47.0,
                lon: 9.0,
                timestamp_unix: 1100,
            },
        ];

        // Exact match
        let exact = match_photo_to_gpx(1000, &track, 60).unwrap();
        assert!((exact.0 - 46.0).abs() < 1e-6 && (exact.1 - 7.0).abs() < 1e-6);

        // Linear interpolation at 25%
        let interp = match_photo_to_gpx(1025, &track, 120).unwrap();
        assert!((interp.0 - 46.25).abs() < 1e-6);
        assert!((interp.1 - 7.5).abs() < 1e-6);

        // Endpoint snap within max_gap_secs
        let snap = match_photo_to_gpx(1130, &track, 60).unwrap();
        assert!((snap.0 - 47.0).abs() < 1e-6);

        // Outside max_gap_secs returns None
        assert_eq!(match_photo_to_gpx(1500, &track, 60), None);
        assert_eq!(match_photo_to_gpx(500, &track, 60), None);

        // Antimeridian wraparound interpolation
        let anti = vec![
            GpxPoint {
                lat: 0.0,
                lon: 179.0,
                timestamp_unix: 100,
            },
            GpxPoint {
                lat: 0.0,
                lon: -179.0,
                timestamp_unix: 200,
            },
        ];
        let mid = match_photo_to_gpx(150, &anti, 100).unwrap();
        assert!((mid.1.abs() - 180.0).abs() < 1e-6);
    }

    #[test]
    fn geotag_entries_from_gpx_updates_sidecar_and_sqlite() {
        let root = std::env::temp_dir().join(format!("rawr_gps_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let photos = root.join("hike");
        let cache = root.join("cache");
        std::fs::create_dir_all(&photos).unwrap();

        let p1 = photos.join("HIKE_01.jpg");
        let p2 = photos.join("HIKE_02.jpg");
        for p in [&p1, &p2] {
            image::RgbImage::from_pixel(32, 24, image::Rgb([70, 90, 110]))
                .save(p)
                .unwrap();
        }

        let mut svc = CatalogService::new(&cache).unwrap();
        svc.open_folder(photos.clone()).unwrap();

        let mut entries = svc.query_active(&CatalogFilter::default()).unwrap();
        assert_eq!(entries.len(), 2);
        // Set synthetic capture timestamps on entries: p1 matches track midpoint, p2 is far outside.
        entries[0].capture_timestamp_unix = Some(1_755_165_650);
        entries[1].capture_timestamp_unix = Some(1_755_200_000);

        let track = vec![
            GpxPoint {
                lat: 46.0000,
                lon: 7.7000,
                timestamp_unix: 1_755_165_600,
            },
            GpxPoint {
                lat: 46.0200,
                lon: 7.7400,
                timestamp_unix: 1_755_165_700,
            },
        ];

        let tagged = geotag_entries_from_gpx(&svc, &entries, &track, 120);
        assert_eq!(tagged, 1);

        // Verify sidecar and SQLite both persisted interpolated GPS coordinates.
        let sc1 = load_sidecar(&entries[0].path);
        assert!((sc1.curation.gps_lat.unwrap() - 46.0100).abs() < 1e-6);
        assert!((sc1.curation.gps_lon.unwrap() - 7.7200).abs() < 1e-6);

        let sc2 = load_sidecar(&entries[1].path);
        assert_eq!(sc2.curation.gps_lat, None);
        assert_eq!(sc2.curation.gps_lon, None);

        let reloaded = svc.query_active(&CatalogFilter::default()).unwrap();
        let r1 = reloaded.iter().find(|e| e.path == entries[0].path).unwrap();
        assert!((r1.gps_lat.unwrap() - 46.0100).abs() < 1e-6);
        assert!((r1.gps_lon.unwrap() - 7.7200).abs() < 1e-6);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn parse_gpx_malformed_utf8_timezone_never_panics() {
        // Multi-byte UTF-8 timezone strings whose byte length is 4 (e.g. "aéa" = 1+2+1 bytes,
        // where byte index 2 falls inside 'é', or "éé" = 2+2 bytes) must return None cleanly.
        assert_eq!(parse_iso8601_to_unix("2025-08-14T10:30:00+aéa"), None);
        assert_eq!(parse_iso8601_to_unix("2025-08-14T10:30:00-éé"), None);
        assert_eq!(parse_iso8601_to_unix("2025-08-14T10:30:00+😀"), None);
        assert!(parse_iso8601_to_unix("2025-08-14T10:30:00+0200").is_some());

        let gpx = r#"<?xml version="1.0" encoding="UTF-8"?>
        <gpx version="1.1">
          <trk><trkseg>
            <trkpt lat="46.0" lon="7.7"><time>2025-08-14T10:30:00+aéa</time></trkpt>
            <trkpt lat="46.1" lon="7.8"><time>2025-08-14T10:30:00+0200</time></trkpt>
          </trkseg></trk>
        </gpx>"#;
        let pts = parse_gpx_track(gpx).unwrap();
        assert_eq!(pts.len(), 1);
        assert!((pts[0].lat - 46.1).abs() < 1e-6);
    }
}
