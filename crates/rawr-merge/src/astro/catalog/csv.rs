//! Streaming, resource-bounded local Gaia CSV catalog parser.
//!
//! Recognizes standard Gaia archive exports containing `source_id`, `ra`, `dec`,
//! `phot_g_mean_mag`, and optional `phot_bp_mean_mag`, `phot_rp_mean_mag`,
//! object name, and explicit reference RGB columns.

use super::wcs::SkyCoord;
use super::{CatalogError, ResourceLimitKind, check_cancel};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufRead, BufReader, Cursor};
use std::path::Path;
use std::sync::atomic::AtomicBool;
use tracing::debug;

/// Absolute upper bound on configurable `max_bytes` (256 MiB).
pub const HARD_MAX_FILE_BYTES: u64 = 256 * 1024 * 1024;
/// Absolute upper bound on configurable `max_stars` (1,000,000 stars).
pub const HARD_MAX_STARS: usize = 1_000_000;
/// Minimum plausible astronomical magnitude accepted from catalog CSVs.
const MIN_MAG: f64 = -30.0;
/// Maximum plausible astronomical magnitude accepted from catalog CSVs.
const MAX_MAG: f64 = 35.0;
/// Maximum finite reference RGB channel value accepted from CSVs.
const MAX_REF_RGB: f64 = 1.0e12;

/// Resource caps enforced while reading a local catalog CSV extract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogLimits {
    /// Maximum total bytes read from the stream (default: 32 MiB).
    pub max_bytes: u64,
    /// Maximum bytes allowed for any single CSV line (default: 16 KiB).
    pub max_line_bytes: usize,
    /// Maximum data rows scanned before rejecting the file (default: 250,000).
    pub max_rows: usize,
    /// Maximum stars retained in memory after optional filtering (default: 65,536).
    pub max_stars: usize,
    /// Maximum UTF-8 byte length of an optional object name (default: 128).
    pub max_name_bytes: usize,
}

impl Default for CatalogLimits {
    fn default() -> Self {
        Self {
            max_bytes: 32 * 1024 * 1024,
            max_line_bytes: 16 * 1024,
            max_rows: 250_000,
            max_stars: 65_536,
            max_name_bytes: 128,
        }
    }
}

impl CatalogLimits {
    pub(crate) fn validate(&self) -> Result<(), CatalogError> {
        if self.max_bytes == 0 || self.max_bytes > HARD_MAX_FILE_BYTES {
            return Err(CatalogError::InvalidInput {
                field: "limits.max_bytes",
                reason: format!("must be in 1..={HARD_MAX_FILE_BYTES}"),
            });
        }
        if self.max_line_bytes < 64 || self.max_line_bytes > 1024 * 1024 {
            return Err(CatalogError::InvalidInput {
                field: "limits.max_line_bytes",
                reason: "must be in 64..=1048576".to_owned(),
            });
        }
        if self.max_rows == 0 || self.max_rows > 10_000_000 {
            return Err(CatalogError::InvalidInput {
                field: "limits.max_rows",
                reason: "must be in 1..=10000000".to_owned(),
            });
        }
        if self.max_stars == 0 || self.max_stars > HARD_MAX_STARS {
            return Err(CatalogError::InvalidInput {
                field: "limits.max_stars",
                reason: format!("must be in 1..={HARD_MAX_STARS}"),
            });
        }
        if self.max_name_bytes == 0 || self.max_name_bytes > 1024 {
            return Err(CatalogError::InvalidInput {
                field: "limits.max_name_bytes",
                reason: "must be in 1..=1024".to_owned(),
            });
        }
        Ok(())
    }
}

/// Optional streaming filter applied while reading a local catalog extract so
/// regional files keep memory tightly bounded to the target field.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct CatalogFilter {
    /// Center of an optional sky cone filter.
    pub center: Option<SkyCoord>,
    /// Maximum angular separation in degrees from `center` (requires `center`).
    pub max_radius_deg: Option<f64>,
    /// Optional faintness cutoff on `phot_g_mean_mag` (retains `g <= max_g_mag`).
    pub max_g_mag: Option<f64>,
}

impl CatalogFilter {
    fn validate(&self) -> Result<(), CatalogError> {
        if let Some(radius) = self.max_radius_deg {
            if self.center.is_none() {
                return Err(CatalogError::InvalidInput {
                    field: "filter.max_radius_deg",
                    reason: "requires filter.center to be set".to_owned(),
                });
            }
            if !radius.is_finite() || !(0.0..=180.0).contains(&radius) || radius == 0.0 {
                return Err(CatalogError::InvalidInput {
                    field: "filter.max_radius_deg",
                    reason: "must be finite and in (0, 180] degrees".to_owned(),
                });
            }
        }
        if let Some(center) = self.center {
            center.validate("filter.center")?;
        }
        if let Some(max_mag) = self.max_g_mag
            && (!max_mag.is_finite() || !(MIN_MAG..=MAX_MAG).contains(&max_mag))
        {
            return Err(CatalogError::InvalidInput {
                field: "filter.max_g_mag",
                reason: format!("must be finite and in {MIN_MAG}..={MAX_MAG}"),
            });
        }
        Ok(())
    }

    #[inline]
    fn accepts(&self, sky: SkyCoord, g_mag: f64) -> bool {
        if let Some(max_mag) = self.max_g_mag
            && g_mag > max_mag
        {
            return false;
        }
        if let (Some(center), Some(max_r)) = (self.center, self.max_radius_deg)
            && center.angular_separation_deg(sky) > max_r
        {
            return false;
        }
        true
    }
}

/// Single validated catalog star entry parsed from a local Gaia CSV extract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatalogStar {
    pub source_id: u64,
    pub sky: SkyCoord,
    pub phot_g_mean_mag: f64,
    pub phot_bp_mean_mag: Option<f64>,
    pub phot_rp_mean_mag: Option<f64>,
    pub name: Option<String>,
    /// Optional explicit linear reference RGB ratios from CSV columns.
    pub reference_rgb: Option<[f32; 3]>,
}

impl CatalogStar {
    /// Returns the Gaia `BP - RP` color index in magnitudes when both bands are present.
    #[inline]
    pub fn bp_rp(&self) -> Option<f64> {
        Some(self.phot_bp_mean_mag? - self.phot_rp_mean_mag?)
    }
}

/// Summary statistics from parsing a local catalog CSV extract.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogLoadStats {
    pub bytes_read: u64,
    pub rows_scanned: usize,
    pub stars_retained: usize,
    pub stars_filtered_out: usize,
    pub stars_with_bp_rp: usize,
    pub stars_with_reference_rgb: usize,
    pub stars_with_name: usize,
}

/// Validated, in-memory star catalog loaded from a local Gaia CSV extract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Catalog {
    pub stars: Vec<CatalogStar>,
    pub stats: CatalogLoadStats,
}

impl Catalog {
    /// Validates an in-memory catalog (for callers constructing synthetic catalogs directly).
    pub fn from_stars(stars: Vec<CatalogStar>) -> Result<Self, CatalogError> {
        if stars.is_empty() {
            return Err(CatalogError::EmptyCatalog);
        }
        if stars.len() > HARD_MAX_STARS {
            return Err(CatalogError::ResourceLimit {
                kind: ResourceLimitKind::Stars,
                limit: HARD_MAX_STARS as u64,
                actual: stars.len() as u64,
            });
        }
        let mut stats = CatalogLoadStats {
            rows_scanned: stars.len(),
            stars_retained: stars.len(),
            ..CatalogLoadStats::default()
        };
        for (i, star) in stars.iter().enumerate() {
            let line = i + 1;
            star.sky.validate("catalog.sky")?;
            validate_mag(star.phot_g_mean_mag, line, "phot_g_mean_mag")?;
            if let Some(bp) = star.phot_bp_mean_mag {
                validate_mag(bp, line, "phot_bp_mean_mag")?;
            }
            if let Some(rp) = star.phot_rp_mean_mag {
                validate_mag(rp, line, "phot_rp_mean_mag")?;
            }
            if star.bp_rp().is_some() {
                stats.stars_with_bp_rp += 1;
            }
            if let Some(rgb) = star.reference_rgb {
                for &v in &rgb {
                    if !v.is_finite() || v <= 0.0 || f64::from(v) > MAX_REF_RGB {
                        return Err(CatalogError::MalformedRow {
                            line,
                            field: "reference_rgb",
                            reason: "channels must be finite and strictly positive".to_owned(),
                        });
                    }
                }
                stats.stars_with_reference_rgb += 1;
            }
            if let Some(name) = &star.name {
                validate_name(name, line, 1024)?;
                stats.stars_with_name += 1;
            }
        }
        Ok(Self { stars, stats })
    }
}

/// Loads and validates a local Gaia CSV catalog from disk with strict resource caps.
pub fn load_csv_file(
    path: &Path,
    limits: &CatalogLimits,
    filter: Option<&CatalogFilter>,
    cancel: &AtomicBool,
) -> Result<Catalog, CatalogError> {
    check_cancel(cancel)?;
    limits.validate()?;
    if let Some(f) = filter {
        f.validate()?;
    }
    let pre_meta = std::fs::metadata(path).map_err(|source| CatalogError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if !pre_meta.is_file() {
        return Err(CatalogError::Io {
            path: path.to_path_buf(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "catalog path must be a regular file",
            ),
        });
    }
    let file = File::open(path).map_err(|source| CatalogError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if let Ok(meta) = file.metadata()
        && meta.is_file()
        && meta.len() > limits.max_bytes
    {
        return Err(CatalogError::ResourceLimit {
            kind: ResourceLimitKind::FileBytes,
            limit: limits.max_bytes,
            actual: meta.len(),
        });
    }
    let reader = BufReader::with_capacity(64 * 1024, file);
    parse_csv_reader(reader, limits, filter, cancel).map_err(|err| match err {
        CatalogError::Io { source, .. } => CatalogError::Io {
            path: path.to_path_buf(),
            source,
        },
        other => other,
    })
}

/// Parses a Gaia CSV catalog from an in-memory string slice.
pub fn parse_csv_str(
    csv: &str,
    limits: &CatalogLimits,
    filter: Option<&CatalogFilter>,
    cancel: &AtomicBool,
) -> Result<Catalog, CatalogError> {
    parse_csv_reader(Cursor::new(csv.as_bytes()), limits, filter, cancel)
}

/// Streams and validates a Gaia CSV catalog from any buffered reader.
pub fn parse_csv_reader<R: BufRead>(
    mut reader: R,
    limits: &CatalogLimits,
    filter: Option<&CatalogFilter>,
    cancel: &AtomicBool,
) -> Result<Catalog, CatalogError> {
    check_cancel(cancel)?;
    limits.validate()?;
    if let Some(f) = filter {
        f.validate()?;
    }

    let mut line_buf = Vec::with_capacity(256);
    let mut fields = Vec::with_capacity(16);
    let mut total_bytes: u64 = 0;
    let mut line_no: usize = 0;

    // Locate the first non-empty, non-comment header line.
    let header_cols = loop {
        check_cancel(cancel)?;
        let Some(raw) = read_bounded_line(
            &mut reader,
            &mut line_buf,
            limits.max_line_bytes,
            &mut total_bytes,
            limits.max_bytes,
            line_no + 1,
        )?
        else {
            return Err(CatalogError::MalformedHeader {
                reason: "file is empty or has no header row".to_owned(),
            });
        };
        line_no += 1;
        let line = if line_no == 1 {
            raw.strip_prefix('\u{FEFF}').unwrap_or(raw)
        } else {
            raw
        };
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        split_csv_line(line, &mut fields).map_err(|reason| CatalogError::MalformedHeader {
            reason: format!("line {line_no}: {reason}"),
        })?;
        break HeaderMap::from_fields(&fields)?;
    };

    let mut stars = Vec::new();
    let mut stats = CatalogLoadStats::default();

    while let Some(raw) = read_bounded_line(
        &mut reader,
        &mut line_buf,
        limits.max_line_bytes,
        &mut total_bytes,
        limits.max_bytes,
        line_no + 1,
    )? {
        line_no += 1;
        if line_no.is_multiple_of(512) {
            check_cancel(cancel)?;
        }
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        stats.rows_scanned += 1;
        if stats.rows_scanned > limits.max_rows {
            return Err(CatalogError::ResourceLimit {
                kind: ResourceLimitKind::Rows,
                limit: limits.max_rows as u64,
                actual: stats.rows_scanned as u64,
            });
        }
        split_csv_line(raw, &mut fields).map_err(|reason| CatalogError::MalformedRow {
            line: line_no,
            field: "row",
            reason,
        })?;
        if fields.len() != header_cols.column_count {
            return Err(CatalogError::MalformedRow {
                line: line_no,
                field: "row",
                reason: format!(
                    "expected {} columns, found {}",
                    header_cols.column_count,
                    fields.len()
                ),
            });
        }

        let star = parse_star_row(&fields, &header_cols, line_no, limits.max_name_bytes)?;
        if let Some(f) = filter
            && !f.accepts(star.sky, star.phot_g_mean_mag)
        {
            stats.stars_filtered_out += 1;
            continue;
        }
        if stars.len() >= limits.max_stars {
            return Err(CatalogError::ResourceLimit {
                kind: ResourceLimitKind::Stars,
                limit: limits.max_stars as u64,
                actual: (stars.len() + 1) as u64,
            });
        }
        if star.bp_rp().is_some() {
            stats.stars_with_bp_rp += 1;
        }
        if star.reference_rgb.is_some() {
            stats.stars_with_reference_rgb += 1;
        }
        if star.name.is_some() {
            stats.stars_with_name += 1;
        }
        stars.push(star);
    }

    check_cancel(cancel)?;
    if stars.is_empty() {
        return Err(CatalogError::EmptyCatalog);
    }
    stats.bytes_read = total_bytes;
    stats.stars_retained = stars.len();
    debug!(
        bytes = stats.bytes_read,
        rows = stats.rows_scanned,
        retained = stats.stars_retained,
        bp_rp = stats.stars_with_bp_rp,
        ref_rgb = stats.stars_with_reference_rgb,
        "loaded local Gaia CSV catalog"
    );
    Ok(Catalog { stars, stats })
}

struct HeaderMap {
    column_count: usize,
    source_id: usize,
    ra: usize,
    dec: usize,
    g_mag: usize,
    bp_mag: Option<usize>,
    rp_mag: Option<usize>,
    name: Option<usize>,
    ref_rgb: Option<[usize; 3]>,
}

const NAME_COLUMNS: &[&str] = &[
    "object_name",
    "name",
    "common_name",
    "designation",
    "label",
    "object",
];

const RGB_GROUPS: &[(&str, [&str; 3])] = &[
    ("ref_r/ref_g/ref_b", ["ref_r", "ref_g", "ref_b"]),
    (
        "reference_r/reference_g/reference_b",
        ["reference_r", "reference_g", "reference_b"],
    ),
    ("rgb_r/rgb_g/rgb_b", ["rgb_r", "rgb_g", "rgb_b"]),
    ("color_r/color_g/color_b", ["color_r", "color_g", "color_b"]),
];

impl HeaderMap {
    fn from_fields(fields: &[String]) -> Result<Self, CatalogError> {
        if fields.is_empty() {
            return Err(CatalogError::MalformedHeader {
                reason: "header contains no columns".to_owned(),
            });
        }
        let lower: Vec<String> = fields
            .iter()
            .map(|f| f.trim().to_ascii_lowercase())
            .collect();

        let find_unique = |name: &'static str| -> Result<Option<usize>, CatalogError> {
            let mut found = None;
            for (idx, col) in lower.iter().enumerate() {
                if col == name {
                    if found.is_some() {
                        return Err(CatalogError::MalformedHeader {
                            reason: format!("duplicate column '{name}'"),
                        });
                    }
                    found = Some(idx);
                }
            }
            Ok(found)
        };

        let require = |name: &'static str| -> Result<usize, CatalogError> {
            find_unique(name)?.ok_or(CatalogError::MissingColumn { column: name })
        };

        let source_id = require("source_id")?;
        let ra = require("ra")?;
        let dec = require("dec")?;
        let g_mag = require("phot_g_mean_mag")?;
        let bp_mag = find_unique("phot_bp_mean_mag")?;
        let rp_mag = find_unique("phot_rp_mean_mag")?;

        let mut name = None;
        for &candidate in NAME_COLUMNS {
            if let Some(idx) = find_unique(candidate)? {
                name = Some(idx);
                break;
            }
        }

        let mut ref_rgb = None;
        for &(group, [r_col, g_col, b_col]) in RGB_GROUPS {
            let ri = find_unique(r_col)?;
            let gi = find_unique(g_col)?;
            let bi = find_unique(b_col)?;
            match (ri, gi, bi) {
                (Some(r), Some(g), Some(b)) => {
                    if ref_rgb.is_none() {
                        ref_rgb = Some([r, g, b]);
                    }
                }
                (None, None, None) => {}
                _ => return Err(CatalogError::IncompleteColorColumns { group }),
            }
        }

        Ok(Self {
            column_count: fields.len(),
            source_id,
            ra,
            dec,
            g_mag,
            bp_mag,
            rp_mag,
            name,
            ref_rgb,
        })
    }
}

fn parse_star_row(
    fields: &[String],
    cols: &HeaderMap,
    line: usize,
    max_name_bytes: usize,
) -> Result<CatalogStar, CatalogError> {
    let source_id_str = fields[cols.source_id].trim();
    let source_id = source_id_str
        .parse::<u64>()
        .map_err(|_| CatalogError::MalformedRow {
            line,
            field: "source_id",
            reason: format!("expected unsigned 64-bit integer, got '{source_id_str}'"),
        })?;

    let ra_raw = parse_f64(&fields[cols.ra], line, "ra")?;
    if !(0.0..=360.0).contains(&ra_raw) {
        return Err(CatalogError::MalformedRow {
            line,
            field: "ra",
            reason: format!("RA {ra_raw} out of [0, 360] degrees"),
        });
    }
    let ra_deg = if ra_raw == 360.0 { 0.0 } else { ra_raw };

    let dec_deg = parse_f64(&fields[cols.dec], line, "dec")?;
    if !(-90.0..=90.0).contains(&dec_deg) {
        return Err(CatalogError::MalformedRow {
            line,
            field: "dec",
            reason: format!("Dec {dec_deg} out of [-90, 90] degrees"),
        });
    }
    let sky = SkyCoord { ra_deg, dec_deg };

    let phot_g_mean_mag = parse_f64(&fields[cols.g_mag], line, "phot_g_mean_mag")?;
    validate_mag(phot_g_mean_mag, line, "phot_g_mean_mag")?;

    let phot_bp_mean_mag = match cols.bp_mag {
        Some(idx) => parse_optional_mag(&fields[idx], line, "phot_bp_mean_mag")?,
        None => None,
    };
    let phot_rp_mean_mag = match cols.rp_mag {
        Some(idx) => parse_optional_mag(&fields[idx], line, "phot_rp_mean_mag")?,
        None => None,
    };

    let name = match cols.name {
        Some(idx) => {
            let trimmed = fields[idx].trim();
            if trimmed.is_empty() {
                None
            } else {
                validate_name(trimmed, line, max_name_bytes)?;
                Some(trimmed.to_owned())
            }
        }
        None => None,
    };

    let reference_rgb = match cols.ref_rgb {
        Some([ri, gi, bi]) => parse_optional_rgb(
            fields[ri].trim(),
            fields[gi].trim(),
            fields[bi].trim(),
            line,
        )?,
        None => None,
    };

    Ok(CatalogStar {
        source_id,
        sky,
        phot_g_mean_mag,
        phot_bp_mean_mag,
        phot_rp_mean_mag,
        name,
        reference_rgb,
    })
}

fn parse_f64(raw: &str, line: usize, field: &'static str) -> Result<f64, CatalogError> {
    let trimmed = raw.trim();
    let v = trimmed
        .parse::<f64>()
        .map_err(|_| CatalogError::MalformedRow {
            line,
            field,
            reason: format!("expected finite number, got '{trimmed}'"),
        })?;
    if !v.is_finite() {
        return Err(CatalogError::MalformedRow {
            line,
            field,
            reason: format!("value must be finite, got '{trimmed}'"),
        });
    }
    Ok(v)
}

fn validate_mag(mag: f64, line: usize, field: &'static str) -> Result<(), CatalogError> {
    if !mag.is_finite() || !(MIN_MAG..=MAX_MAG).contains(&mag) {
        return Err(CatalogError::MalformedRow {
            line,
            field,
            reason: format!("magnitude {mag} out of [{MIN_MAG}, {MAX_MAG}]"),
        });
    }
    Ok(())
}

fn parse_optional_mag(
    raw: &str,
    line: usize,
    field: &'static str,
) -> Result<Option<f64>, CatalogError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let mag = parse_f64(trimmed, line, field)?;
    validate_mag(mag, line, field)?;
    Ok(Some(mag))
}

fn validate_name(name: &str, line: usize, max_name_bytes: usize) -> Result<(), CatalogError> {
    if name.len() > max_name_bytes {
        return Err(CatalogError::ResourceLimit {
            kind: ResourceLimitKind::NameBytes,
            limit: max_name_bytes as u64,
            actual: name.len() as u64,
        });
    }
    if name.bytes().any(|b| b < 0x20 || b == 0x7F) {
        return Err(CatalogError::MalformedRow {
            line,
            field: "name",
            reason: "object name contains control characters".to_owned(),
        });
    }
    Ok(())
}

fn parse_optional_rgb(
    r: &str,
    g: &str,
    b: &str,
    line: usize,
) -> Result<Option<[f32; 3]>, CatalogError> {
    if r.is_empty() && g.is_empty() && b.is_empty() {
        return Ok(None);
    }
    if r.is_empty() || g.is_empty() || b.is_empty() {
        return Err(CatalogError::MalformedRow {
            line,
            field: "reference_rgb",
            reason: "partial reference RGB triplet; provide all three channels or leave all empty"
                .to_owned(),
        });
    }
    let rv = parse_f64(r, line, "ref_r")?;
    let gv = parse_f64(g, line, "ref_g")?;
    let bv = parse_f64(b, line, "ref_b")?;
    for (ch, val) in [("ref_r", rv), ("ref_g", gv), ("ref_b", bv)] {
        if val <= 0.0 || val > MAX_REF_RGB {
            return Err(CatalogError::MalformedRow {
                line,
                field: ch,
                reason: format!("reference channel {val} must be in (0, {MAX_REF_RGB}]"),
            });
        }
    }
    Ok(Some([rv as f32, gv as f32, bv as f32]))
}

/// Reads a single `\n`-terminated line without ever allocating more than `max_line_bytes`
/// or consuming more than `max_total_bytes` across the stream.
fn read_bounded_line<'a, R: BufRead>(
    reader: &mut R,
    buf: &'a mut Vec<u8>,
    max_line_bytes: usize,
    total_bytes: &mut u64,
    max_total_bytes: u64,
    line_no: usize,
) -> Result<Option<&'a str>, CatalogError> {
    buf.clear();
    loop {
        let available = reader.fill_buf().map_err(|source| CatalogError::Io {
            path: std::path::PathBuf::new(),
            source,
        })?;
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }
        let newline_pos = available.iter().position(|&b| b == b'\n');
        let take = match newline_pos {
            Some(pos) => pos + 1,
            None => available.len(),
        };
        let next_total = total_bytes.saturating_add(take as u64);
        if next_total > max_total_bytes {
            return Err(CatalogError::ResourceLimit {
                kind: ResourceLimitKind::FileBytes,
                limit: max_total_bytes,
                actual: next_total,
            });
        }
        let next_line_len = buf.len().saturating_add(take);
        if next_line_len > max_line_bytes {
            return Err(CatalogError::ResourceLimit {
                kind: ResourceLimitKind::LineBytes,
                limit: max_line_bytes as u64,
                actual: next_line_len as u64,
            });
        }
        buf.extend_from_slice(&available[..take]);
        *total_bytes = next_total;
        reader.consume(take);
        if newline_pos.is_some() {
            break;
        }
    }

    while matches!(buf.last(), Some(b'\n' | b'\r')) {
        buf.pop();
    }
    let text = std::str::from_utf8(buf).map_err(|_| {
        if line_no <= 1 {
            CatalogError::MalformedHeader {
                reason: "catalog header is not valid UTF-8".to_owned(),
            }
        } else {
            CatalogError::MalformedRow {
                line: line_no,
                field: "row",
                reason: "row is not valid UTF-8".to_owned(),
            }
        }
    })?;
    Ok(Some(text))
}

/// Splits a single RFC-4180 CSV line supporting quoted fields and `""` escapes.
fn split_csv_line(line: &str, out: &mut Vec<String>) -> Result<(), String> {
    out.clear();
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut field = String::new();
    let mut in_quotes = false;
    let mut quote_closed = false;

    while i < bytes.len() {
        let b = bytes[i];
        if in_quotes {
            if b == b'"' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                    field.push('"');
                    i += 2;
                } else {
                    in_quotes = false;
                    quote_closed = true;
                    i += 1;
                }
            } else {
                let ch = line[i..].chars().next().ok_or("invalid UTF-8 boundary")?;
                field.push(ch);
                i += ch.len_utf8();
            }
        } else if b == b',' {
            out.push(std::mem::take(&mut field));
            quote_closed = false;
            i += 1;
        } else if b == b'"' && field.trim().is_empty() && !quote_closed {
            field.clear();
            in_quotes = true;
            i += 1;
        } else if quote_closed {
            if b == b' ' || b == b'\t' {
                i += 1;
            } else {
                return Err("unexpected character after closing quote".to_owned());
            }
        } else {
            let ch = line[i..].chars().next().ok_or("invalid UTF-8 boundary")?;
            field.push(ch);
            i += ch.len_utf8();
        }
    }

    if in_quotes {
        return Err("unterminated quoted field".to_owned());
    }
    out.push(field);
    Ok(())
}
