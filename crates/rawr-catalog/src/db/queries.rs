//! Catalog scope/filter querying, EXIF facet aggregation, hierarchical keyword & smart-rule
//! SQL predicates, and platform-consistent path normalization and prefix matching.

use super::{
    CatalogDb, CatalogEntry, CatalogFilter, CatalogScope, DbError, ExifFacets, SmartCollectionRule,
    SortField,
};
use crate::keywords::keyword_segments;
use rawr_core::{ColorLabel, PickFlag};
use rusqlite::{OptionalExtension, params, params_from_iter, types::Value};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

impl CatalogDb {
    // ── Queries & EXIF Facets ────────────────────────────────────────────────

    pub fn query_folder(
        &self,
        folder: &Path,
        filter: &CatalogFilter,
    ) -> Result<Vec<CatalogEntry>, DbError> {
        self.query_scope(&CatalogScope::Folder(folder.to_path_buf()), filter)
    }

    pub fn query_scope(
        &self,
        scope: &CatalogScope,
        filter: &CatalogFilter,
    ) -> Result<Vec<CatalogEntry>, DbError> {
        let mut clauses = Vec::new();
        let mut values = Vec::new();

        if !self.push_scope_clauses(scope, &mut clauses, &mut values)? {
            return Ok(Vec::new());
        }

        if filter.min_rating > 0 {
            clauses.push("p.rating >= ?".to_owned());
            values.push(Value::Integer(i64::from(filter.min_rating)));
        }
        if let Some(flag) = filter.flag {
            clauses.push("p.flag = ?".to_owned());
            values.push(Value::Integer(i64::from(flag.to_xmp_pick())));
        }
        if let Some(label) = filter.color_label {
            clauses.push("p.color_label = ?".to_owned());
            values.push(Value::Integer(i64::from(label.as_u8())));
        }
        if filter.edited_only {
            clauses.push("p.is_edited = 1".to_owned());
        }

        let search = filter.search_text.trim();
        if !search.is_empty() {
            let pattern = format!("%{}%", escape_like(search));
            clauses.push(
                "(p.file_name LIKE ? ESCAPE '!'
                  OR COALESCE(p.camera_model, '') LIKE ? ESCAPE '!'
                  OR COALESCE(p.lens, '') LIKE ? ESCAPE '!'
                  OR p.keywords LIKE ? ESCAPE '!'
                  OR COALESCE(p.title, '') LIKE ? ESCAPE '!'
                  OR COALESCE(p.caption, '') LIKE ? ESCAPE '!'
                  OR COALESCE(p.creator, '') LIKE ? ESCAPE '!'
                  OR COALESCE(p.copyright, '') LIKE ? ESCAPE '!')"
                    .to_owned(),
            );
            for _ in 0..8 {
                values.push(Value::Text(pattern.clone()));
            }
        }

        if let Some(cam) = filter
            .camera_model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            clauses.push("p.camera_model = ?".to_owned());
            values.push(Value::Text(cam.to_owned()));
        }
        if let Some(lens) = filter
            .lens
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            clauses.push("p.lens = ?".to_owned());
            values.push(Value::Text(lens.to_owned()));
        }
        if let Some(kw) = filter
            .keyword
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            push_hierarchical_keyword_clause(kw, &mut clauses, &mut values);
        }
        if let Some(date_prefix) = filter
            .capture_date
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let pattern = format!("{}%", escape_like(date_prefix));
            clauses.push("p.capture_date LIKE ? ESCAPE '!'".to_owned());
            values.push(Value::Text(pattern));
        }

        let dir = if filter.sort_desc { "DESC" } else { "ASC" };
        let order_expr = match filter.sort_by {
            SortField::FileName => format!("p.file_name COLLATE NOCASE {dir}"),
            SortField::CaptureDate => format!(
                "CASE WHEN p.capture_date IS NULL OR p.capture_date = '' THEN 1 ELSE 0 END ASC, \
                 p.capture_date {dir}, p.mtime_unix {dir}"
            ),
            SortField::ModifiedTime => format!("p.mtime_unix {dir}"),
            SortField::Rating => format!("p.rating {dir}"),
            SortField::FileSize => format!("p.file_size {dir}"),
        };

        let where_sql = if clauses.is_empty() {
            String::new()
        } else {
            format!("WHERE {}", clauses.join(" AND "))
        };

        let sql = format!(
            "SELECT p.path, p.folder, p.file_name, p.file_size, p.mtime_unix, p.rating, p.flag,
                    p.color_label, p.is_edited, p.camera_model, p.lens, p.iso, p.aperture,
                    p.focal_mm, p.shutter, p.capture_date, p.keywords, p.title, p.caption,
                    p.creator, p.copyright, p.in_quick_collection,
                    p.stack_id, p.stack_rank,
                    CASE
                        WHEN p.stack_id IS NOT NULL THEN COUNT(*) OVER (PARTITION BY p.stack_id)
                        ELSE 1
                    END AS stack_count,
                    p.gps_lat, p.gps_lon, p.capture_timestamp_unix, p.is_video,
                    p.has_smart_preview
             FROM photos p
             {where_sql}
             ORDER BY {order_expr}, p.stack_rank ASC, p.file_name COLLATE NOCASE ASC"
        );

        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(params_from_iter(values.iter()), |row| {
            let path_s: String = row.get(0)?;
            let folder_s: String = row.get(1)?;
            let kw_raw: String = row.get(16)?;
            Ok(CatalogEntry {
                path: PathBuf::from(path_s),
                folder: PathBuf::from(folder_s),
                file_name: row.get(2)?,
                file_size: row.get::<_, i64>(3)?.max(0) as u64,
                mtime_unix: row.get(4)?,
                rating: row.get::<_, i64>(5)?.clamp(0, 5) as u8,
                flag: PickFlag::from_xmp_pick(row.get(6)?),
                color_label: ColorLabel::from_u8(row.get::<_, i64>(7)?.clamp(0, 5) as u8),
                is_edited: row.get::<_, i64>(8)? != 0,
                camera_model: row.get(9)?,
                lens: row.get(10)?,
                iso: row.get::<_, Option<i64>>(11)?.map(|v| v.max(0) as u32),
                aperture: row.get::<_, Option<f64>>(12)?.map(|v| v as f32),
                focal_mm: row.get::<_, Option<f64>>(13)?.map(|v| v as f32),
                shutter: row.get(14)?,
                capture_date: row.get(15)?,
                keywords: decode_keywords(&kw_raw),
                title: row.get(17)?,
                caption: row.get(18)?,
                creator: row.get(19)?,
                copyright: row.get(20)?,
                in_quick_collection: row.get::<_, i64>(21)? != 0,
                stack_id: row.get(22)?,
                stack_rank: row.get(23)?,
                stack_count: row.get::<_, i64>(24)?.max(1) as usize,
                gps_lat: row.get(25)?,
                gps_lon: row.get(26)?,
                capture_timestamp_unix: row.get(27)?,
                is_video: row.get::<_, i64>(28)? != 0,
                has_smart_preview: row.get::<_, i64>(29)? != 0,
            })
        })?;

        let mut entries: Vec<CatalogEntry> = rows.collect::<Result<Vec<_>, _>>()?;

        if filter.collapse_stacks {
            let expanded: HashSet<i64> = filter.expanded_stacks.iter().copied().collect();
            let mut best_rank: HashMap<i64, i32> = HashMap::new();
            for e in &entries {
                if let Some(sid) = e.stack_id
                    && !expanded.contains(&sid)
                {
                    best_rank
                        .entry(sid)
                        .and_modify(|r| *r = (*r).min(e.stack_rank))
                        .or_insert(e.stack_rank);
                }
            }
            let mut emitted_stacks: HashSet<i64> = HashSet::new();
            entries.retain(|e| match e.stack_id {
                None => true,
                Some(sid) if expanded.contains(&sid) => true,
                Some(sid) => {
                    best_rank.get(&sid).copied() == Some(e.stack_rank) && emitted_stacks.insert(sid)
                }
            });
        }

        Ok(entries)
    }

    pub fn query_facets(&self, scope: &CatalogScope) -> Result<ExifFacets, DbError> {
        let mut clauses = Vec::new();
        let mut values = Vec::new();
        if !self.push_scope_clauses(scope, &mut clauses, &mut values)? {
            return Ok(ExifFacets::default());
        }

        let where_sql = if clauses.is_empty() {
            String::new()
        } else {
            format!("WHERE {}", clauses.join(" AND "))
        };
        let sql = format!(
            "SELECT p.camera_model, p.lens, p.keywords, p.capture_date FROM photos p {where_sql}"
        );

        let mut cameras = BTreeSet::new();
        let mut lenses = BTreeSet::new();
        let mut keywords = BTreeSet::new();
        let mut dates = BTreeSet::new();

        let mut stmt = self.conn.prepare(&sql)?;
        let mut rows = stmt.query(params_from_iter(values.iter()))?;
        while let Some(row) = rows.next()? {
            if let Some(cam) = row.get::<_, Option<String>>(0)? {
                let c = cam.trim();
                if !c.is_empty() {
                    cameras.insert(c.to_owned());
                }
            }
            if let Some(lens) = row.get::<_, Option<String>>(1)? {
                let l = lens.trim();
                if !l.is_empty() {
                    lenses.insert(l.to_owned());
                }
            }
            let kw_raw: String = row.get(2)?;
            for kw in decode_keywords(&kw_raw) {
                keywords.insert(kw);
            }
            if let Some(date) = row.get::<_, Option<String>>(3)? {
                let d = date.trim();
                if !d.is_empty() {
                    dates.insert(d.chars().take(10).collect());
                }
            }
        }

        Ok(ExifFacets {
            cameras: cameras.into_iter().collect(),
            lenses: lenses.into_iter().collect(),
            keywords: keywords.into_iter().collect(),
            dates: dates.into_iter().collect(),
        })
    }

    /// Appends scope WHERE clauses. Returns `Ok(false)` if the referenced Smart Collection
    /// does not exist (caller should return empty results).
    pub(super) fn push_scope_clauses(
        &self,
        scope: &CatalogScope,
        clauses: &mut Vec<String>,
        values: &mut Vec<Value>,
    ) -> Result<bool, DbError> {
        match scope {
            CatalogScope::Folder(folder) => {
                push_folder_exact_clause("p.folder", folder, clauses, values);
            }
            CatalogScope::FolderRecursive(folder) => {
                push_folder_recursive_clause("p.folder", folder, clauses, values);
            }
            CatalogScope::AllPhotos => {}
            CatalogScope::QuickCollection => {
                clauses.push("p.in_quick_collection != 0".to_owned());
            }
            CatalogScope::Album(album_id) => {
                clauses.push(
                    "EXISTS (SELECT 1 FROM collection_items ci WHERE ci.collection_id = ? AND ci.photo_path = p.path)"
                        .to_owned(),
                );
                values.push(Value::Integer(*album_id));
            }
            CatalogScope::SmartCollection(sc_id) => {
                let rule_json: Option<String> = self
                    .conn
                    .query_row(
                        "SELECT rule_json FROM smart_collections WHERE id = ?1",
                        params![sc_id],
                        |row| row.get(0),
                    )
                    .optional()?;
                let Some(json) = rule_json else {
                    return Ok(false);
                };
                let rule: SmartCollectionRule = serde_json::from_str(&json).unwrap_or_default();
                push_smart_rule_clauses(&rule, clauses, values);
            }
            CatalogScope::Person(person_id) => {
                clauses.push(
                    "EXISTS (SELECT 1 FROM photo_people pp WHERE pp.person_id = ? AND pp.photo_path = p.path)"
                        .to_owned(),
                );
                values.push(Value::Integer(*person_id));
            }
            CatalogScope::PublishService(service_id) => {
                clauses.push(
                    "EXISTS (SELECT 1 FROM publish_items pi WHERE pi.service_id = ? AND pi.photo_path = p.path)"
                        .to_owned(),
                );
                values.push(Value::Integer(*service_id));
            }
        }
        Ok(true)
    }
}

/// Appends a SQL WHERE clause that matches exact keywords AND hierarchical descendants
/// (e.g., filtering by `"Europe"` matches `"Europe"`, `"Europe > Alps"`, and `"Europe/Alps/Matterhorn"`,
/// without matching unrelated prefixes such as `"European"`).
fn push_hierarchical_keyword_clause(kw: &str, clauses: &mut Vec<String>, values: &mut Vec<Value>) {
    let segs = keyword_segments(kw);
    if segs.is_empty() {
        return;
    }
    let tight = segs
        .iter()
        .map(|s| s.to_ascii_lowercase())
        .collect::<Vec<_>>()
        .join(">");
    let escaped = escape_like(&tight);
    // Normalize `/` -> `>` and collapse spaces around `>` in SQLite for consistent hierarchy matching.
    const NORM_EXPR: &str = "REPLACE(REPLACE(REPLACE(REPLACE(LOWER(p.keywords), '/', '>'), ' >', '>'), '> ', '>'), ' >', '>')";
    clauses.push(format!(
        "({NORM_EXPR} LIKE ? ESCAPE '!' OR {NORM_EXPR} LIKE ? ESCAPE '!')"
    ));
    values.push(Value::Text(format!("%|{escaped}|%")));
    values.push(Value::Text(format!("%|{escaped}>%")));
}

/// Appends a platform-consistent exact-folder predicate for `col` (trimming trailing `/` and `\`,
/// normalizing separators + `COLLATE NOCASE` on Windows/macOS, case-sensitive on Linux).
pub(super) fn push_folder_exact_clause(
    col: &str,
    folder: &Path,
    clauses: &mut Vec<String>,
    values: &mut Vec<Value>,
) {
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    {
        let raw_norm = folder.to_string_lossy().replace('\\', "/");
        let trimmed = raw_norm.trim_end_matches('/');
        if trimmed.is_empty() && !raw_norm.is_empty() {
            clauses.push(format!("REPLACE({col}, '\\', '/') = '/'"));
        } else {
            clauses.push(format!(
                "RTRIM(REPLACE({col}, '\\', '/'), '/') = ? COLLATE NOCASE"
            ));
            values.push(Value::Text(trimmed.to_owned()));
        }
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        let raw = folder.to_string_lossy();
        let trimmed = raw.trim_end_matches(['/', '\\']);
        if trimmed.is_empty() && !raw.is_empty() {
            clauses.push(format!("{col} = ?"));
            values.push(Value::Text(raw[..1].to_owned()));
        } else {
            clauses.push(format!("RTRIM(RTRIM({col}, '/'), '\\') = ?"));
            values.push(Value::Text(trimmed.to_owned()));
        }
    }
}

/// Appends a platform-consistent recursive-folder predicate for `col`:
/// - On Windows/macOS: separator-normalized `COLLATE NOCASE` exact match or `LIKE` prefix.
/// - On Linux/other Unix: strictly case-sensitive SQLite `GLOB` with metacharacter escaping.
pub(super) fn push_folder_recursive_clause(
    col: &str,
    folder: &Path,
    clauses: &mut Vec<String>,
    values: &mut Vec<Value>,
) {
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    {
        let raw_norm = folder.to_string_lossy().replace('\\', "/");
        let trimmed = raw_norm.trim_end_matches('/');
        if trimmed.is_empty() {
            if !raw_norm.is_empty() {
                clauses.push(format!("REPLACE({col}, '\\', '/') LIKE '/%' ESCAPE '!'"));
            } else {
                clauses.push(format!("{col} = ''"));
            }
        } else {
            let escaped = escape_like(trimmed);
            clauses.push(format!(
                "(RTRIM(REPLACE({col}, '\\', '/'), '/') = ? COLLATE NOCASE OR REPLACE({col}, '\\', '/') LIKE ? ESCAPE '!')"
            ));
            values.push(Value::Text(trimmed.to_owned()));
            values.push(Value::Text(format!("{escaped}/%")));
        }
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        let raw = folder.to_string_lossy();
        let trimmed = raw.trim_end_matches(['/', '\\']);
        if trimmed.is_empty() {
            if raw.is_empty() {
                clauses.push(format!("{col} = ''"));
            } else {
                let escaped = escape_sql_glob(&raw[..1]);
                clauses.push(format!("{col} GLOB ?"));
                values.push(Value::Text(format!("{escaped}*")));
            }
        } else {
            let escaped = escape_sql_glob(trimmed);
            clauses.push(format!(
                "(RTRIM(RTRIM({col}, '/'), '\\') = ? OR {col} GLOB ? OR {col} GLOB ?)"
            ));
            values.push(Value::Text(trimmed.to_owned()));
            values.push(Value::Text(format!("{escaped}/*")));
            values.push(Value::Text(format!("{escaped}\\*")));
        }
    }
}

/// Appends a platform-consistent path-prefix predicate for descendant file paths under `dir`.
pub(super) fn push_path_prefix_clause(
    col: &str,
    dir: &Path,
    clauses: &mut Vec<String>,
    values: &mut Vec<Value>,
) {
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    {
        let raw_norm = dir.to_string_lossy().replace('\\', "/");
        let trimmed = raw_norm.trim_end_matches('/');
        if trimmed.is_empty() {
            if raw_norm.is_empty() {
                clauses.push(format!("{col} = ''"));
            } else {
                clauses.push(format!("REPLACE({col}, '\\', '/') LIKE '/%' ESCAPE '!'"));
            }
        } else {
            let escaped = escape_like(trimmed);
            clauses.push(format!("REPLACE({col}, '\\', '/') LIKE ? ESCAPE '!'"));
            values.push(Value::Text(format!("{escaped}/%")));
        }
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        let raw = dir.to_string_lossy();
        let trimmed = raw.trim_end_matches(['/', '\\']);
        if trimmed.is_empty() {
            if raw.is_empty() {
                clauses.push(format!("{col} = ''"));
            } else {
                let escaped = escape_sql_glob(&raw[..1]);
                clauses.push(format!("{col} GLOB ?"));
                values.push(Value::Text(format!("{escaped}*")));
            }
        } else {
            let escaped = escape_sql_glob(trimmed);
            clauses.push(format!("({col} GLOB ? OR {col} GLOB ?)"));
            values.push(Value::Text(format!("{escaped}/*")));
            values.push(Value::Text(format!("{escaped}\\*")));
        }
    }
}

pub(super) fn normalize_path_str(s: &str) -> String {
    let normalized = s.replace('\\', "/");
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    {
        normalized.to_ascii_lowercase()
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        normalized
    }
}

pub(crate) fn normalize_path_key(path: &Path) -> String {
    normalize_path_str(&path.to_string_lossy())
}

pub(super) fn replace_path_prefix(
    path_str: &str,
    old_prefix: &Path,
    new_prefix: &Path,
) -> Option<PathBuf> {
    let p = Path::new(path_str);
    if let Ok(rel) = p.strip_prefix(old_prefix) {
        return Some(if rel.as_os_str().is_empty() {
            new_prefix.to_path_buf()
        } else {
            new_prefix.join(rel)
        });
    }

    #[cfg(any(target_os = "windows", target_os = "macos"))]
    {
        let old_comps: Vec<_> = old_prefix.components().collect();
        let path_comps: Vec<_> = p.components().collect();
        if old_comps.is_empty() || path_comps.len() < old_comps.len() {
            return None;
        }
        let matches = old_comps.iter().zip(path_comps.iter()).all(|(a, b)| {
            a.as_os_str()
                .to_string_lossy()
                .eq_ignore_ascii_case(&b.as_os_str().to_string_lossy())
        });
        if !matches {
            return None;
        }
        let mut out = new_prefix.to_path_buf();
        for comp in &path_comps[old_comps.len()..] {
            out.push(comp.as_os_str());
        }
        Some(out)
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        None
    }
}

pub(super) fn push_smart_rule_clauses(
    rule: &SmartCollectionRule,
    clauses: &mut Vec<String>,
    values: &mut Vec<Value>,
) {
    if rule.min_rating > 0 {
        clauses.push("p.rating >= ?".to_owned());
        values.push(Value::Integer(i64::from(rule.min_rating)));
    }
    if let Some(flag) = rule.flag {
        clauses.push("p.flag = ?".to_owned());
        values.push(Value::Integer(i64::from(flag.to_xmp_pick())));
    }
    if let Some(label) = rule.color_label {
        clauses.push("p.color_label = ?".to_owned());
        values.push(Value::Integer(i64::from(label.as_u8())));
    }
    if rule.edited_only {
        clauses.push("p.is_edited = 1".to_owned());
    }
    if let Some(cam) = rule
        .camera_contains
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        clauses.push("LOWER(COALESCE(p.camera_model, '')) LIKE LOWER(?) ESCAPE '!'".to_owned());
        values.push(Value::Text(format!("%{}%", escape_like(cam))));
    }
    if let Some(lens) = rule
        .lens_contains
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        clauses.push("LOWER(COALESCE(p.lens, '')) LIKE LOWER(?) ESCAPE '!'".to_owned());
        values.push(Value::Text(format!("%{}%", escape_like(lens))));
    }
    if let Some(kw) = rule
        .keyword
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        push_hierarchical_keyword_clause(kw, clauses, values);
    }
    if let Some(min_iso) = rule.min_iso {
        clauses.push("p.iso IS NOT NULL AND p.iso >= ?".to_owned());
        values.push(Value::Integer(i64::from(min_iso)));
    }
    if let Some(max_iso) = rule.max_iso {
        clauses.push("p.iso IS NOT NULL AND p.iso <= ?".to_owned());
        values.push(Value::Integer(i64::from(max_iso)));
    }
}

pub(super) fn encode_keywords(keywords: &[String]) -> String {
    let mut cleaned: Vec<String> = Vec::new();
    let mut seen_lower: HashSet<String> = HashSet::new();
    for kw in keywords {
        let sanitized = kw.replace('|', " ");
        let trimmed = sanitized.trim();
        if trimmed.is_empty() {
            continue;
        }
        if seen_lower.insert(trimmed.to_ascii_lowercase()) {
            cleaned.push(trimmed.to_owned());
        }
    }
    if cleaned.is_empty() {
        String::new()
    } else {
        format!("|{}|", cleaned.join("|"))
    }
}

fn decode_keywords(encoded: &str) -> Vec<String> {
    encoded
        .split('|')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

fn escape_like(input: &str) -> String {
    input
        .replace('!', "!!")
        .replace('%', "!%")
        .replace('_', "!_")
}

#[cfg(any(not(any(target_os = "windows", target_os = "macos")), test))]
pub(super) fn escape_sql_glob(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '*' => out.push_str("[*]"),
            '?' => out.push_str("[?]"),
            '[' => out.push_str("[[]"),
            other => out.push(other),
        }
    }
    out
}
