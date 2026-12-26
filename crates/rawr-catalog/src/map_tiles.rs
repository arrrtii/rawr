//! Live OpenStreetMap slippy-map Web Mercator tile cache and Nominatim reverse geocoding.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const PNG_MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const OSM_USER_AGENT: &str = "rawr-photo-editor/0.1 (desktop; https://github.com/rawr)";
const HTTP_TIMEOUT: Duration = Duration::from_secs(8);
const MAX_MERCATOR_LAT: f64 = 85.051_128_78;
const MAX_TILE_BYTES: u64 = 4 * 1024 * 1024;
const MAX_NOMINATIM_BYTES: u64 = 1024 * 1024;
const MAX_MAP_TILE_CACHE_BYTES: u64 = 256 * 1024 * 1024;
const MAX_MAP_TILE_CACHE_FILES: usize = 10_000;
const PRUNE_CHECK_INTERVAL: u64 = 64;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
static TILE_WRITE_COUNT: AtomicU64 = AtomicU64::new(0);

/// Converts geographic `(lat, lon)` in decimal degrees to fractional slippy-map
/// Web Mercator tile coordinates `(tx, ty)` at `zoom`.
pub fn lat_lon_to_tile_f64(lat: f64, lon: f64, zoom: u8) -> (f64, f64) {
    let n = 2.0_f64.powi(i32::from(zoom));
    let clamped_lat = lat.clamp(-MAX_MERCATOR_LAT, MAX_MERCATOR_LAT);
    let lat_rad = clamped_lat.to_radians();
    let tx = (lon + 180.0) / 360.0 * n;
    let ty = (1.0 - (lat_rad.tan() + 1.0 / lat_rad.cos()).ln() / std::f64::consts::PI) / 2.0 * n;
    (tx, ty)
}

/// Converts fractional slippy-map Web Mercator tile coordinates `(tx, ty)` at `zoom`
/// back to geographic `(lat, lon)` in decimal degrees.
pub fn tile_to_lat_lon(tx: f64, ty: f64, zoom: u8) -> (f64, f64) {
    let n = 2.0_f64.powi(i32::from(zoom));
    let lon = tx / n * 360.0 - 180.0;
    let lat_rad = (std::f64::consts::PI * (1.0 - 2.0 * ty / n)).sinh().atan();
    (lat_rad.to_degrees(), lon)
}

/// Wraps horizontal tile coordinate `x` modulo `2^zoom` and rejects out-of-range
/// vertical coordinates (`y < 0` or `y >= 2^zoom`).
pub fn clamp_tile_coords(x: i64, y: i64, zoom: u8) -> Option<(u32, u32)> {
    if zoom > 31 {
        return None;
    }
    let count = 1_i64 << zoom;
    if y < 0 || y >= count {
        return None;
    }
    let wrapped_x = x.rem_euclid(count);
    Some((wrapped_x as u32, y as u32))
}

/// Disk-backed cache for OpenStreetMap raster PNG map tiles (`cache_dir/{zoom}/{x}/{y}.png`).
#[derive(Debug, Clone)]
pub struct OsmTileCache {
    pub cache_dir: PathBuf,
}

impl OsmTileCache {
    pub fn new(cache_dir: PathBuf) -> Self {
        Self { cache_dir }
    }

    pub fn tile_path(&self, zoom: u8, x: u32, y: u32) -> PathBuf {
        self.cache_dir
            .join(zoom.to_string())
            .join(x.to_string())
            .join(format!("{y}.png"))
    }

    /// Loads cached PNG bytes from disk if present and starting with the valid PNG magic header.
    pub fn load_cached_png(&self, zoom: u8, x: u32, y: u32) -> Option<Vec<u8>> {
        let path = self.tile_path(zoom, x, y);
        let bytes = fs::read(path).ok()?;
        bytes.starts_with(PNG_MAGIC).then_some(bytes)
    }

    /// Returns cached PNG tile bytes if already on disk; otherwise downloads the tile from
    /// OpenStreetMap, validates the PNG header, atomically persists it, and returns the bytes.
    pub fn fetch_or_load_tile_png(&self, zoom: u8, x: u32, y: u32) -> Result<Vec<u8>, String> {
        if let Some(cached) = self.load_cached_png(zoom, x, y) {
            return Ok(cached);
        }

        let url = format!("https://tile.openstreetmap.org/{zoom}/{x}/{y}.png");
        let agent = http_agent();
        let mut response = agent
            .get(&url)
            .header("User-Agent", OSM_USER_AGENT)
            .call()
            .map_err(|e| format!("Failed to download OSM tile {zoom}/{x}/{y}: {e}"))?;

        let mut bytes = Vec::new();
        response
            .body_mut()
            .as_reader()
            .take(MAX_TILE_BYTES)
            .read_to_end(&mut bytes)
            .map_err(|e| format!("Failed reading OSM tile {zoom}/{x}/{y}: {e}"))?;

        if !bytes.starts_with(PNG_MAGIC) {
            return Err(format!(
                "OSM tile {zoom}/{x}/{y} did not return a valid PNG payload"
            ));
        }

        let path = self.tile_path(zoom, x, y);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "Failed to create tile cache dir '{}': {e}",
                    parent.display()
                )
            })?;
        }
        atomic_write_unique(&path, &bytes)
            .map_err(|e| format!("Failed to persist OSM tile '{}': {e}", path.display()))?;

        let writes = TILE_WRITE_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        if writes.is_multiple_of(PRUNE_CHECK_INTERVAL) {
            prune_tile_cache(
                &self.cache_dir,
                MAX_MAP_TILE_CACHE_BYTES,
                MAX_MAP_TILE_CACHE_FILES,
            );
        }

        Ok(bytes)
    }
}

/// Structured reverse-geocoding result returned by OpenStreetMap Nominatim.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReverseGeocodeResult {
    pub display_name: String,
    pub city: Option<String>,
    pub state: Option<String>,
    pub country: Option<String>,
}

/// Parses an OpenStreetMap Nominatim `format=jsonv2` reverse-geocode JSON payload.
pub fn parse_nominatim_json(json: &str) -> Result<ReverseGeocodeResult, String> {
    let value: serde_json::Value =
        serde_json::from_str(json).map_err(|e| format!("Invalid Nominatim JSON: {e}"))?;

    if let Some(err_msg) = value.get("error").and_then(|v| v.as_str()) {
        return Err(format!("Nominatim error: {err_msg}"));
    }

    let display_name = value
        .get("display_name")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "Nominatim response missing display_name".to_owned())?
        .to_owned();

    let address = value.get("address").and_then(|v| v.as_object());
    let pick_field = |keys: &[&str]| -> Option<String> {
        let addr = address?;
        for key in keys {
            if let Some(s) = addr
                .get(*key)
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                return Some(s.to_owned());
            }
        }
        None
    };

    let city = pick_field(&[
        "city",
        "town",
        "village",
        "municipality",
        "hamlet",
        "suburb",
        "county",
    ]);
    let state = pick_field(&["state", "region", "province", "state_district"]);
    let country = pick_field(&["country"]);

    Ok(ReverseGeocodeResult {
        display_name,
        city,
        state,
        country,
    })
}

/// Performs a live reverse-geocode lookup against OpenStreetMap Nominatim for `(lat, lon)`.
pub fn reverse_geocode_nominatim(lat: f64, lon: f64) -> Result<ReverseGeocodeResult, String> {
    if !lat.is_finite()
        || !lon.is_finite()
        || !(-90.0..=90.0).contains(&lat)
        || !(-180.0..=180.0).contains(&lon)
    {
        return Err(format!("Invalid GPS coordinates: ({lat}, {lon})"));
    }

    let url = format!(
        "https://nominatim.openstreetmap.org/reverse?format=jsonv2&lat={lat:.6}&lon={lon:.6}&zoom=10"
    );
    let agent = http_agent();
    let mut response = agent
        .get(&url)
        .header("User-Agent", OSM_USER_AGENT)
        .call()
        .map_err(|e| format!("Nominatim request failed: {e}"))?;

    let mut body = String::new();
    response
        .body_mut()
        .as_reader()
        .take(MAX_NOMINATIM_BYTES)
        .read_to_string(&mut body)
        .map_err(|e| format!("Failed reading Nominatim response: {e}"))?;

    parse_nominatim_json(&body)
}

fn http_agent() -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .timeout_global(Some(HTTP_TIMEOUT))
        .build();
    config.into()
}

fn atomic_write_unique(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("png.{}.{}.rawr_tmp", std::process::id(), seq));
    if let Err(err) = fs::write(&tmp, bytes) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        if path.is_file() {
            return Ok(());
        }
        return Err(err);
    }
    Ok(())
}

fn collect_tile_files(
    dir: &Path,
    out: &mut Vec<(PathBuf, u64, SystemTime)>,
    total_bytes: &mut u64,
) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.is_dir() {
            collect_tile_files(&path, out, total_bytes);
        } else if meta.is_file() {
            if path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".rawr_tmp"))
            {
                continue;
            }
            let len = meta.len();
            let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
            *total_bytes = total_bytes.saturating_add(len);
            out.push((path, len, mtime));
        }
    }
}

fn prune_tile_cache(cache_dir: &Path, max_bytes: u64, max_files: usize) {
    let mut entries: Vec<(PathBuf, u64, SystemTime)> = Vec::new();
    let mut total_bytes: u64 = 0;
    collect_tile_files(cache_dir, &mut entries, &mut total_bytes);

    let mut total_files = entries.len();
    if total_bytes <= max_bytes && total_files <= max_files {
        return;
    }

    entries.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.0.cmp(&b.0)));

    for (path, len, _) in entries {
        if total_bytes <= max_bytes && total_files <= max_files {
            break;
        }
        if fs::remove_file(&path).is_ok() {
            total_bytes = total_bytes.saturating_sub(len);
            total_files = total_files.saturating_sub(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn web_mercator_lat_lon_tile_roundtrip_and_clamping() {
        let coords = [
            (0.0, 0.0, 0u8),
            (37.7749, -122.4194, 12u8),
            (35.6762, 139.6503, 15u8),
            (-33.8688, 151.2093, 8u8),
            (64.1466, -21.9426, 10u8),
        ];

        for (lat, lon, zoom) in coords {
            let (tx, ty) = lat_lon_to_tile_f64(lat, lon, zoom);
            let (rt_lat, rt_lon) = tile_to_lat_lon(tx, ty, zoom);
            assert!(
                (rt_lat - lat).abs() < 1e-6,
                "lat mismatch for ({lat}, {lon}, z={zoom}): got {rt_lat}"
            );
            assert!(
                (rt_lon - lon).abs() < 1e-6,
                "lon mismatch for ({lat}, {lon}, z={zoom}): got {rt_lon}"
            );
        }

        // Clamping & horizontal wrapping
        assert_eq!(clamp_tile_coords(0, 0, 0), Some((0, 0)));
        assert_eq!(clamp_tile_coords(-1, 0, 0), Some((0, 0)));
        assert_eq!(clamp_tile_coords(0, 1, 0), None);
        assert_eq!(clamp_tile_coords(0, -1, 2), None);
        assert_eq!(clamp_tile_coords(0, 4, 2), None);
        assert_eq!(clamp_tile_coords(-1, 2, 2), Some((3, 2)));
        assert_eq!(clamp_tile_coords(5, 3, 2), Some((1, 3)));
    }

    #[test]
    fn osm_tile_cache_hits_valid_png_and_rejects_invalid_header() {
        let dir = std::env::temp_dir().join(format!("rawr_osm_tile_cache_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        let cache = OsmTileCache::new(dir.clone());
        let expected_path = dir.join("12").join("655").join("1583.png");
        assert_eq!(cache.tile_path(12, 655, 1583), expected_path);
        assert!(cache.load_cached_png(12, 655, 1583).is_none());

        fs::create_dir_all(expected_path.parent().unwrap()).unwrap();

        // Corrupt / non-PNG bytes must be rejected.
        fs::write(&expected_path, b"<html>429 Too Many Requests</html>").unwrap();
        assert!(cache.load_cached_png(12, 655, 1583).is_none());

        // Valid PNG magic header returns cached bytes without touching the network.
        let mut fake_png = PNG_MAGIC.to_vec();
        fake_png.extend_from_slice(&[0x00, 0x00, 0x00, 0x0D, b'I', b'H', b'D', b'R']);
        fs::write(&expected_path, &fake_png).unwrap();

        assert_eq!(cache.load_cached_png(12, 655, 1583), Some(fake_png.clone()));
        assert_eq!(
            cache.fetch_or_load_tile_png(12, 655, 1583).unwrap(),
            fake_png
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_nominatim_json_extracts_city_state_country_and_fallbacks() {
        let city_json = r#"{
            "place_id": 298090963,
            "display_name": "San Francisco, California, United States",
            "address": {
                "city": "San Francisco",
                "state": "California",
                "country": "United States",
                "country_code": "us"
            }
        }"#;
        let parsed = parse_nominatim_json(city_json).unwrap();
        assert_eq!(
            parsed,
            ReverseGeocodeResult {
                display_name: "San Francisco, California, United States".to_owned(),
                city: Some("San Francisco".to_owned()),
                state: Some("California".to_owned()),
                country: Some("United States".to_owned()),
            }
        );

        // Town fallback when `city` is absent
        let town_json = r#"{
            "display_name": "Chamonix-Mont-Blanc, Auvergne-Rhône-Alpes, France",
            "address": {
                "town": "Chamonix-Mont-Blanc",
                "state": "Auvergne-Rhône-Alpes",
                "country": "France"
            }
        }"#;
        let parsed_town = parse_nominatim_json(town_json).unwrap();
        assert_eq!(parsed_town.city.as_deref(), Some("Chamonix-Mont-Blanc"));
        assert_eq!(parsed_town.state.as_deref(), Some("Auvergne-Rhône-Alpes"));
        assert_eq!(parsed_town.country.as_deref(), Some("France"));

        // Error payload returns Err
        let err_json = r#"{"error": "Unable to geocode"}"#;
        assert!(parse_nominatim_json(err_json).is_err());

        // Missing display_name returns Err
        assert!(parse_nominatim_json(r#"{"address": {}}"#).is_err());
    }

    #[test]
    fn prune_tile_cache_removes_excess_nested_tiles() {
        let dir = std::env::temp_dir().join(format!("rawr_tile_prune_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        let cache = OsmTileCache::new(dir.clone());
        for y in 0..5u32 {
            let p = cache.tile_path(10, 512, y);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, vec![0x89; 200]).unwrap();
        }

        // Enforce 500 bytes max and 3 files max -> at most 2 tiles remain (400 bytes).
        prune_tile_cache(&dir, 500, 3);

        let mut remaining = Vec::new();
        let mut total = 0;
        collect_tile_files(&dir, &mut remaining, &mut total);
        assert!(remaining.len() <= 2);
        assert!(total <= 500);

        let _ = fs::remove_dir_all(&dir);
    }
}
