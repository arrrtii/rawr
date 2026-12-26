//! Rebuildable SQLite WAL acceleration index for instant search, filtering,
//! sorting, albums, smart collections, photo stacks, and EXIF facets across large
//! photo libraries.
//!
//! Because `.rawr.json` + `.xmp` sidecars next to the RAW files are always the
//! source of truth, this SQLite database can be safely deleted and rebuilt at any time.

use crate::keywords::keyword_segments;
use crate::sidecar::load_sidecar;
use rawr_core::{ColorLabel, EditRecipe, PhotoCuration, PickFlag};
use rusqlite::{Connection, OptionalExtension, params, params_from_iter, types::Value};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use thiserror::Error;

/// Cached EXIF + stat fields loaded from SQLite before a folder rescan so unchanged
/// files skip expensive RAW header parsing while still refreshing sidecars.
#[derive(Debug, Clone)]
pub(crate) struct CachedFolderExif {
    pub file_size: u64,
    pub mtime_unix: i64,
    pub mtime_ns: u32,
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

const UPSERT_PHOTO_SQL: &str = "
    INSERT INTO photos (
        path, folder, file_name, file_size, mtime_unix,
        rating, flag, color_label, is_edited,
        camera_model, lens, iso, aperture, focal_mm, shutter,
        capture_date, keywords, title, caption, creator, copyright,
        in_quick_collection, stack_id, stack_rank,
        gps_lat, gps_lon, capture_timestamp_unix, is_video, has_smart_preview,
        mtime_ns
    ) VALUES (
        ?1, ?2, ?3, ?4, ?5,
        ?6, ?7, ?8, ?9,
        ?10, ?11, ?12, ?13, ?14, ?15,
        ?16, ?17, ?18, ?19, ?20, ?21,
        ?22, ?23, ?24,
        ?25, ?26, ?27, ?28, ?29,
        COALESCE(?30, 0)
    )
    ON CONFLICT(path) DO UPDATE SET
        folder                 = excluded.folder,
        file_name              = excluded.file_name,
        file_size              = excluded.file_size,
        mtime_unix             = excluded.mtime_unix,
        mtime_ns               = CASE
                                     WHEN ?30 IS NOT NULL THEN ?30
                                     WHEN excluded.mtime_unix = photos.mtime_unix THEN photos.mtime_ns
                                     ELSE 0
                                 END,
        rating                 = excluded.rating,
        flag                   = excluded.flag,
        color_label            = excluded.color_label,
        is_edited              = excluded.is_edited,
        camera_model           = COALESCE(excluded.camera_model, photos.camera_model),
        lens                   = COALESCE(excluded.lens, photos.lens),
        iso                    = COALESCE(excluded.iso, photos.iso),
        aperture               = COALESCE(excluded.aperture, photos.aperture),
        focal_mm               = COALESCE(excluded.focal_mm, photos.focal_mm),
        shutter                = COALESCE(excluded.shutter, photos.shutter),
        capture_date           = COALESCE(excluded.capture_date, photos.capture_date),
        keywords               = excluded.keywords,
        title                  = excluded.title,
        caption                = excluded.caption,
        creator                = excluded.creator,
        copyright              = excluded.copyright,
        in_quick_collection    = excluded.in_quick_collection,
        stack_id               = COALESCE(excluded.stack_id, photos.stack_id),
        stack_rank             = CASE
                                     WHEN excluded.stack_id IS NOT NULL THEN excluded.stack_rank
                                     ELSE photos.stack_rank
                                 END,
        gps_lat                = COALESCE(excluded.gps_lat, photos.gps_lat),
        gps_lon                = COALESCE(excluded.gps_lon, photos.gps_lon),
        capture_timestamp_unix = COALESCE(excluded.capture_timestamp_unix, photos.capture_timestamp_unix),
        is_video               = excluded.is_video,
        has_smart_preview      = excluded.has_smart_preview
";

#[derive(Debug, Error)]
pub enum DbError {
    #[error("SQLite error: {0}")]
    Sql(#[from] rusqlite::Error),
    #[error("Serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Invalid catalog operation: {0}")]
    InvalidArgument(String),
}

/// Lightweight photo record displayed in Library Grid, Filmstrip, and Search results.
#[derive(Debug, Clone)]
pub struct CatalogEntry {
    pub path: PathBuf,
    pub folder: PathBuf,
    pub file_name: String,
    pub file_size: u64,
    pub mtime_unix: i64,
    pub rating: u8,
    pub flag: PickFlag,
    pub color_label: ColorLabel,
    pub is_edited: bool,
    pub camera_model: Option<String>,
    pub lens: Option<String>,
    pub iso: Option<u32>,
    pub aperture: Option<f32>,
    pub focal_mm: Option<f32>,
    pub shutter: Option<String>,
    pub capture_date: Option<String>,
    pub keywords: Vec<String>,
    pub title: Option<String>,
    pub caption: Option<String>,
    pub creator: Option<String>,
    pub copyright: Option<String>,
    pub in_quick_collection: bool,
    pub stack_id: Option<i64>,
    pub stack_rank: i32,
    pub stack_count: usize,
    pub gps_lat: Option<f64>,
    pub gps_lon: Option<f64>,
    pub capture_timestamp_unix: Option<i64>,
    pub is_video: bool,
    pub has_smart_preview: bool,
}

/// Library navigation scope for querying entries or EXIF facets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CatalogScope {
    Folder(PathBuf),
    FolderRecursive(PathBuf),
    AllPhotos,
    QuickCollection,
    Album(i64),
    SmartCollection(i64),
    Person(i64),
    PublishService(i64),
}

/// Live publish status for an individual photo tracked by a Publish Service.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PublishItemStatus {
    /// Never published yet, or `published_output_path` is missing on disk.
    NewToPublish,
    /// Published previously, but the current recipe hash differs from `published_recipe_hash`.
    ModifiedToRepublish,
    /// Published output exists on disk and the recipe hash matches.
    UpToDate,
}

/// Tracked Hard Drive / Export Folder Publish Service record with aggregate counts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublishServiceRecord {
    pub id: i64,
    pub name: String,
    pub target_dir: PathBuf,
    pub export_settings_json: String,
    pub total_count: usize,
    pub pending_count: usize,
}

/// Persisted publish tracking record for a single photo in a Publish Service.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublishItemRecord {
    pub service_id: i64,
    pub photo_path: PathBuf,
    pub published_mtime: i64,
    pub published_recipe_hash: String,
    pub published_output_path: Option<PathBuf>,
}

/// Deterministically hashes an [`EditRecipe`] via 64-bit FNV-1a over its JSON
/// representation, formatted as a 16-character lowercase hex digest.
pub fn compute_recipe_hash(recipe: &EditRecipe) -> String {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    let json = serde_json::to_string(recipe).unwrap_or_default();
    let mut hash = FNV_OFFSET_BASIS;
    for &byte in json.as_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    format!("{hash:016x}")
}

/// Evaluates whether a publish item is new, modified since last publish, or up to date.
pub fn evaluate_publish_item_status(
    item: &PublishItemRecord,
    current_recipe_hash: &str,
) -> PublishItemStatus {
    if item.published_recipe_hash.is_empty()
        || item
            .published_output_path
            .as_deref()
            .is_none_or(|p| !p.is_file())
    {
        PublishItemStatus::NewToPublish
    } else if item.published_recipe_hash != current_recipe_hash {
        PublishItemStatus::ModifiedToRepublish
    } else {
        PublishItemStatus::UpToDate
    }
}

/// User-managed photo collection (virtual album).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Album {
    pub id: i64,
    pub name: String,
    pub photo_count: usize,
}

/// Named person tag with live photo count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersonRecord {
    pub id: i64,
    pub name: String,
    pub photo_count: usize,
}

/// Dynamic rule predicate defining a studio Smart Collection.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SmartCollectionRule {
    pub min_rating: u8,
    pub flag: Option<PickFlag>,
    pub color_label: Option<ColorLabel>,
    pub edited_only: bool,
    pub camera_contains: Option<String>,
    pub lens_contains: Option<String>,
    pub keyword: Option<String>,
    pub min_iso: Option<u32>,
    pub max_iso: Option<u32>,
}

/// Persisted dynamic collection with live match count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmartCollection {
    pub id: i64,
    pub name: String,
    pub rule: SmartCollectionRule,
    pub photo_count: usize,
}

/// Distinct sorted EXIF & metadata facets available in the current scope.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExifFacets {
    pub cameras: Vec<String>,
    pub lenses: Vec<String>,
    pub keywords: Vec<String>,
    pub dates: Vec<String>,
}

/// Active Library filter predicate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogFilter {
    pub min_rating: u8,
    pub flag: Option<PickFlag>,
    pub color_label: Option<ColorLabel>,
    pub edited_only: bool,
    pub search_text: String,
    pub sort_by: SortField,
    pub sort_desc: bool,
    pub camera_model: Option<String>,
    pub lens: Option<String>,
    pub keyword: Option<String>,
    pub capture_date: Option<String>,
    pub collapse_stacks: bool,
    pub expanded_stacks: Vec<i64>,
}

impl Default for CatalogFilter {
    fn default() -> Self {
        Self {
            min_rating: 0,
            flag: None,
            color_label: None,
            edited_only: false,
            search_text: String::new(),
            sort_by: SortField::default(),
            sort_desc: false,
            camera_model: None,
            lens: None,
            keyword: None,
            capture_date: None,
            collapse_stacks: true,
            expanded_stacks: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SortField {
    #[default]
    FileName,
    CaptureDate,
    ModifiedTime,
    Rating,
    FileSize,
}

impl SortField {
    pub const ALL: [Self; 5] = [
        Self::FileName,
        Self::CaptureDate,
        Self::ModifiedTime,
        Self::Rating,
        Self::FileSize,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::FileName => "Name",
            Self::CaptureDate => "Capture Date",
            Self::ModifiedTime => "Date Modified",
            Self::Rating => "Rating",
            Self::FileSize => "File Size",
        }
    }
}

pub struct CatalogDb {
    conn: Connection,
}

impl CatalogDb {
    pub fn open(db_path: &Path) -> Result<Self, DbError> {
        if let Some(parent) = db_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let conn = Connection::open(db_path)?;
        conn.busy_timeout(Duration::from_secs(5))?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.pragma_update(None, "temp_store", "MEMORY")?;
        Self::init_schema(&conn)?;
        Ok(Self { conn })
    }

    pub fn open_in_memory() -> Result<Self, DbError> {
        let conn = Connection::open_in_memory()?;
        Self::init_schema(&conn)?;
        Ok(Self { conn })
    }

    fn init_schema(conn: &Connection) -> Result<(), DbError> {
        conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS photos (
                path          TEXT PRIMARY KEY,
                folder        TEXT NOT NULL,
                file_name     TEXT NOT NULL,
                file_size     INTEGER NOT NULL,
                mtime_unix    INTEGER NOT NULL,
                rating        INTEGER NOT NULL DEFAULT 0,
                flag          INTEGER NOT NULL DEFAULT 0,
                color_label   INTEGER NOT NULL DEFAULT 0,
                is_edited     INTEGER NOT NULL DEFAULT 0,
                camera_model  TEXT,
                lens          TEXT,
                iso           INTEGER,
                aperture      REAL,
                focal_mm      REAL,
                shutter       TEXT,
                capture_date  TEXT,
                keywords      TEXT NOT NULL DEFAULT '',
                title                  TEXT,
                caption                TEXT,
                creator                TEXT,
                copyright              TEXT,
                in_quick_collection    INTEGER NOT NULL DEFAULT 0,
                stack_id               INTEGER,
                stack_rank             INTEGER NOT NULL DEFAULT 0,
                gps_lat                REAL,
                gps_lon                REAL,
                capture_timestamp_unix INTEGER,
                is_video               INTEGER NOT NULL DEFAULT 0,
                has_smart_preview      INTEGER NOT NULL DEFAULT 0,
                mtime_ns               INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_photos_folder ON photos(folder);
            CREATE INDEX IF NOT EXISTS idx_photos_rating ON photos(rating);
            CREATE INDEX IF NOT EXISTS idx_photos_flag   ON photos(flag);

            CREATE TABLE IF NOT EXISTS collections (
                id   INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE
            );
            CREATE TABLE IF NOT EXISTS collection_items (
                collection_id INTEGER NOT NULL,
                photo_path    TEXT NOT NULL,
                PRIMARY KEY (collection_id, photo_path)
            );
            CREATE INDEX IF NOT EXISTS idx_collection_items_path ON collection_items(photo_path);

            CREATE TABLE IF NOT EXISTS smart_collections (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                name      TEXT NOT NULL UNIQUE,
                rule_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS people (
                id   INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE
            );
            CREATE TABLE IF NOT EXISTS photo_people (
                person_id  INTEGER NOT NULL,
                photo_path TEXT NOT NULL,
                PRIMARY KEY (person_id, photo_path)
            );
            CREATE INDEX IF NOT EXISTS idx_photo_people_path ON photo_people(photo_path);

            CREATE TABLE IF NOT EXISTS publish_services (
                id                   INTEGER PRIMARY KEY AUTOINCREMENT,
                name                 TEXT NOT NULL UNIQUE,
                target_dir           TEXT NOT NULL,
                export_settings_json TEXT NOT NULL DEFAULT '{}',
                created_unix         INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS publish_items (
                service_id            INTEGER NOT NULL,
                photo_path            TEXT NOT NULL,
                published_mtime       INTEGER NOT NULL DEFAULT 0,
                published_recipe_hash TEXT NOT NULL DEFAULT '',
                published_output_path TEXT,
                PRIMARY KEY (service_id, photo_path)
            );
            CREATE INDEX IF NOT EXISTS idx_publish_items_path ON publish_items(photo_path);
            ",
        )?;

        // Graceful schema migration for existing SQLite databases created prior to these columns.
        for alter in [
            "ALTER TABLE photos ADD COLUMN capture_date TEXT",
            "ALTER TABLE photos ADD COLUMN keywords TEXT NOT NULL DEFAULT ''",
            "ALTER TABLE photos ADD COLUMN title TEXT",
            "ALTER TABLE photos ADD COLUMN caption TEXT",
            "ALTER TABLE photos ADD COLUMN creator TEXT",
            "ALTER TABLE photos ADD COLUMN copyright TEXT",
            "ALTER TABLE photos ADD COLUMN in_quick_collection INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE photos ADD COLUMN stack_id INTEGER",
            "ALTER TABLE photos ADD COLUMN stack_rank INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE photos ADD COLUMN gps_lat REAL",
            "ALTER TABLE photos ADD COLUMN gps_lon REAL",
            "ALTER TABLE photos ADD COLUMN capture_timestamp_unix INTEGER",
            "ALTER TABLE photos ADD COLUMN is_video INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE photos ADD COLUMN has_smart_preview INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE photos ADD COLUMN mtime_ns INTEGER NOT NULL DEFAULT 0",
        ] {
            if let Err(err) = conn.execute(alter, []) {
                let msg = err.to_string().to_ascii_lowercase();
                if !msg.contains("duplicate column") {
                    return Err(DbError::Sql(err));
                }
            }
        }

        conn.execute_batch(
            "
            CREATE INDEX IF NOT EXISTS idx_photos_capture_date     ON photos(capture_date);
            CREATE INDEX IF NOT EXISTS idx_photos_stack_id         ON photos(stack_id);
            CREATE INDEX IF NOT EXISTS idx_photos_quick_collection ON photos(in_quick_collection);
            CREATE INDEX IF NOT EXISTS idx_photos_is_edited        ON photos(is_edited);
            CREATE INDEX IF NOT EXISTS idx_photos_iso              ON photos(iso);
            CREATE INDEX IF NOT EXISTS idx_photos_camera_model     ON photos(camera_model);
            CREATE INDEX IF NOT EXISTS idx_photos_lens             ON photos(lens);
            CREATE INDEX IF NOT EXISTS idx_photos_color_label      ON photos(color_label);
            CREATE INDEX IF NOT EXISTS idx_photos_mtime_unix       ON photos(mtime_unix);
            ",
        )?;

        Ok(())
    }

    pub fn upsert_entry(&self, entry: &CatalogEntry) -> Result<(), DbError> {
        let mut stmt = self.conn.prepare_cached(UPSERT_PHOTO_SQL)?;
        execute_upsert_stmt(&mut stmt, entry, None)?;
        Ok(())
    }

    /// Upserts a slice of catalog entries in a single WAL transaction using a cached
    /// prepared statement, avoiding per-row fsync/commit overhead during bulk scans.
    pub fn upsert_entries_batch(&self, entries: &[CatalogEntry]) -> Result<(), DbError> {
        if entries.is_empty() {
            return Ok(());
        }
        let tx = self.conn.unchecked_transaction()?;
        {
            let mut stmt = tx.prepare_cached(UPSERT_PHOTO_SQL)?;
            for entry in entries {
                execute_upsert_stmt(&mut stmt, entry, None)?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Upserts a slice of `(CatalogEntry, subsec_mtime_ns)` pairs in a single WAL transaction.
    pub(crate) fn upsert_entries_batch_with_mtime_ns(
        &self,
        entries: &[(CatalogEntry, u32)],
    ) -> Result<(), DbError> {
        if entries.is_empty() {
            return Ok(());
        }
        let tx = self.conn.unchecked_transaction()?;
        {
            let mut stmt = tx.prepare_cached(UPSERT_PHOTO_SQL)?;
            for (entry, mtime_ns) in entries {
                execute_upsert_stmt(&mut stmt, entry, Some(*mtime_ns))?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Preloads `(file_size, mtime_unix, mtime_ns)` and cached EXIF metadata for all indexed photos
    /// inside `folder` (optionally including nested subfolders) keyed by normalized path.
    pub(crate) fn load_folder_exif_cache(
        &self,
        folder: &Path,
        recursive: bool,
    ) -> Result<HashMap<String, CachedFolderExif>, DbError> {
        let scope = if recursive {
            CatalogScope::FolderRecursive(folder.to_path_buf())
        } else {
            CatalogScope::Folder(folder.to_path_buf())
        };
        let mut clauses = Vec::new();
        let mut values = Vec::new();
        if !self.push_scope_clauses(&scope, &mut clauses, &mut values)? {
            return Ok(HashMap::new());
        }
        let where_sql = if clauses.is_empty() {
            String::new()
        } else {
            format!("WHERE {}", clauses.join(" AND "))
        };
        let sql = format!(
            "SELECT p.path, p.file_size, p.mtime_unix, p.mtime_ns, p.camera_model, p.lens, p.iso,
                    p.aperture, p.focal_mm, p.shutter, p.capture_date,
                    p.gps_lat, p.gps_lon, p.capture_timestamp_unix
             FROM photos p
             {where_sql}"
        );

        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt
            .query_map(params_from_iter(values.iter()), |row| {
                let path_s: String = row.get(0)?;
                Ok((
                    normalize_path_str(&path_s),
                    CachedFolderExif {
                        file_size: row.get::<_, i64>(1)?.max(0) as u64,
                        mtime_unix: row.get(2)?,
                        mtime_ns: row.get::<_, i64>(3)?.max(0) as u32,
                        camera_model: row.get(4)?,
                        lens: row.get(5)?,
                        iso: row.get::<_, Option<i64>>(6)?.map(|v| v.max(0) as u32),
                        aperture: row.get::<_, Option<f64>>(7)?.map(|v| v as f32),
                        focal_mm: row.get::<_, Option<f64>>(8)?.map(|v| v as f32),
                        shutter: row.get(9)?,
                        capture_date: row.get(10)?,
                        gps_lat: row.get(11)?,
                        gps_lon: row.get(12)?,
                        capture_timestamp_unix: row.get(13)?,
                    },
                ))
            })?
            .collect::<Result<HashMap<_, _>, _>>()?;
        Ok(rows)
    }

    pub fn update_curation_and_edit_state(
        &self,
        path: &Path,
        curation: &PhotoCuration,
        is_edited: bool,
    ) -> Result<(), DbError> {
        let encoded_keywords = encode_keywords(&curation.keywords);
        let title = clean_optional_text(curation.title.as_deref());
        let caption = clean_optional_text(curation.caption.as_deref());
        let creator = clean_optional_text(curation.creator.as_deref());
        let copyright = clean_optional_text(curation.copyright.as_deref());

        self.conn.execute(
            "UPDATE photos
             SET rating = ?1,
                 flag = ?2,
                 color_label = ?3,
                 is_edited = ?4,
                 keywords = ?5,
                 title = ?6,
                 caption = ?7,
                 creator = ?8,
                 copyright = ?9,
                 in_quick_collection = ?10,
                 gps_lat = COALESCE(?11, gps_lat),
                 gps_lon = COALESCE(?12, gps_lon)
             WHERE path = ?13",
            params![
                curation.rating as i64,
                curation.flag.to_xmp_pick(),
                curation.color_label.as_u8() as i64,
                i64::from(is_edited),
                encoded_keywords,
                title,
                caption,
                creator,
                copyright,
                i64::from(curation.in_quick_collection),
                curation.gps_lat,
                curation.gps_lon,
                path.to_string_lossy().as_ref(),
            ],
        )?;
        Ok(())
    }

    pub fn set_quick_collection(&self, path: &Path, in_quick: bool) -> Result<(), DbError> {
        self.conn.execute(
            "UPDATE photos SET in_quick_collection = ?1 WHERE path = ?2",
            params![i64::from(in_quick), path.to_string_lossy().as_ref()],
        )?;
        Ok(())
    }

    pub fn clear_quick_collection(&self) -> Result<(), DbError> {
        self.conn.execute(
            "UPDATE photos SET in_quick_collection = 0 WHERE in_quick_collection != 0",
            [],
        )?;
        Ok(())
    }

    pub fn quick_collection_count(&self) -> Result<usize, DbError> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM photos WHERE in_quick_collection != 0",
            [],
            |row| row.get(0),
        )?;
        Ok(count.max(0) as usize)
    }

    pub fn set_has_smart_preview(
        &self,
        path: &Path,
        has_smart_preview: bool,
    ) -> Result<(), DbError> {
        self.conn.execute(
            "UPDATE photos SET has_smart_preview = ?1 WHERE path = ?2",
            params![
                i64::from(has_smart_preview),
                path.to_string_lossy().as_ref()
            ],
        )?;
        Ok(())
    }

    pub fn remove_photo(&self, path: &Path) -> Result<(), DbError> {
        let path_str = path.to_string_lossy();
        let tx = self.conn.unchecked_transaction()?;
        tx.execute(
            "DELETE FROM collection_items WHERE photo_path = ?1",
            params![path_str.as_ref()],
        )?;
        tx.execute(
            "DELETE FROM photo_people WHERE photo_path = ?1",
            params![path_str.as_ref()],
        )?;
        tx.execute(
            "DELETE FROM publish_items WHERE photo_path = ?1",
            params![path_str.as_ref()],
        )?;
        tx.execute(
            "DELETE FROM photos WHERE path = ?1",
            params![path_str.as_ref()],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn list_folder_paths(&self, folder: &Path) -> Result<HashSet<String>, DbError> {
        let mut clauses = Vec::new();
        let mut values = Vec::new();
        push_folder_exact_clause("folder", folder, &mut clauses, &mut values);
        let sql = format!("SELECT path FROM photos WHERE {}", clauses.join(" AND "));
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt
            .query_map(params_from_iter(values.iter()), |row| {
                row.get::<_, String>(0)
            })?
            .collect::<Result<HashSet<_>, _>>()?;
        Ok(rows)
    }

    pub fn prune_folder_except(
        &self,
        folder: &Path,
        existing_paths: &[PathBuf],
    ) -> Result<(), DbError> {
        let mut clauses = Vec::new();
        let mut values = Vec::new();
        push_folder_exact_clause("folder", folder, &mut clauses, &mut values);
        let sql = format!("SELECT path FROM photos WHERE {}", clauses.join(" AND "));
        let mut stmt = self.conn.prepare(&sql)?;
        let rows: Vec<String> = stmt
            .query_map(params_from_iter(values.iter()), |row| row.get(0))?
            .collect::<Result<Vec<_>, _>>()?;
        drop(stmt);

        let existing_set: HashSet<String> = existing_paths
            .iter()
            .map(|p| normalize_path_key(p))
            .collect();

        let to_remove: Vec<String> = rows
            .into_iter()
            .filter(|p| !existing_set.contains(&normalize_path_str(p)))
            .collect();
        if to_remove.is_empty() {
            return Ok(());
        }

        self.delete_photo_paths_tx(&to_remove)?;
        Ok(())
    }

    /// Deletes any indexed photo under `root` (recursively, including deleted subdirectories)
    /// whose normalized path is not present in `keep_paths`, inside a single SQLite transaction.
    pub fn prune_folder_recursive_except(
        &self,
        root: &Path,
        keep_paths: &HashSet<PathBuf>,
    ) -> Result<usize, DbError> {
        let mut clauses = Vec::new();
        let mut values = Vec::new();
        push_folder_recursive_clause("folder", root, &mut clauses, &mut values);
        let sql = format!("SELECT path FROM photos WHERE {}", clauses.join(" AND "));
        let mut stmt = self.conn.prepare(&sql)?;
        let rows: Vec<String> = stmt
            .query_map(params_from_iter(values.iter()), |row| row.get(0))?
            .collect::<Result<Vec<_>, _>>()?;
        drop(stmt);

        let keep_keys: HashSet<String> = keep_paths.iter().map(|p| normalize_path_key(p)).collect();
        let to_remove: Vec<String> = rows
            .into_iter()
            .filter(|p| !keep_keys.contains(&normalize_path_str(p)))
            .collect();
        if to_remove.is_empty() {
            return Ok(0);
        }

        let removed = to_remove.len();
        self.delete_photo_paths_tx(&to_remove)?;
        Ok(removed)
    }

    fn delete_photo_paths_tx(&self, paths: &[String]) -> Result<(), DbError> {
        let tx = self.conn.unchecked_transaction()?;
        {
            let mut del_col =
                tx.prepare_cached("DELETE FROM collection_items WHERE photo_path = ?1")?;
            let mut del_ppl =
                tx.prepare_cached("DELETE FROM photo_people WHERE photo_path = ?1")?;
            let mut del_pub =
                tx.prepare_cached("DELETE FROM publish_items WHERE photo_path = ?1")?;
            let mut del_photo = tx.prepare_cached("DELETE FROM photos WHERE path = ?1")?;
            for p in paths {
                del_col.execute(params![p])?;
                del_ppl.execute(params![p])?;
                del_pub.execute(params![p])?;
                del_photo.execute(params![p])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Updates a photo's path in `photos`, `collection_items`, `photo_people`, and `publish_items` atomically.
    pub fn rename_photo_path(&self, old_path: &Path, new_path: &Path) -> Result<(), DbError> {
        self.rename_paths_batch(&[(old_path.to_path_buf(), new_path.to_path_buf())], false)
    }

    /// Updates a batch of `(old_path, new_path)` photo renames across `photos`,
    /// `collection_items`, `photo_people`, and `publish_items` inside ONE SQLite transaction.
    ///
    /// When `two_phase` is `true` (e.g. cyclic swaps `A <-> B` or overlapping sequence shifts),
    /// stages every renamed path through a unique transient key before committing the final
    /// target paths so primary-key uniqueness is preserved without splitting the transaction.
    pub fn rename_paths_batch(
        &self,
        pairs: &[(PathBuf, PathBuf)],
        two_phase: bool,
    ) -> Result<(), DbError> {
        let changing: Vec<(&Path, &Path)> = pairs
            .iter()
            .filter(|(old_p, new_p)| old_p != new_p)
            .map(|(old_p, new_p)| (old_p.as_path(), new_p.as_path()))
            .collect();
        if changing.is_empty() {
            return Ok(());
        }

        let tx = self.conn.unchecked_transaction()?;
        {
            let mut upd_photo = tx.prepare_cached(
                "UPDATE photos SET path = ?1, folder = ?2, file_name = ?3 WHERE path = ?4",
            )?;
            let mut upd_col = tx.prepare_cached(
                "UPDATE collection_items SET photo_path = ?1 WHERE photo_path = ?2",
            )?;
            let mut upd_ppl =
                tx.prepare_cached("UPDATE photo_people SET photo_path = ?1 WHERE photo_path = ?2")?;
            let mut upd_pub = tx
                .prepare_cached("UPDATE publish_items SET photo_path = ?1 WHERE photo_path = ?2")?;

            if two_phase {
                let pid = std::process::id();
                let mut staged: Vec<(String, &Path)> = Vec::with_capacity(changing.len());
                for (idx, &(old_path, new_path)) in changing.iter().enumerate() {
                    let old_str = old_path.to_string_lossy();
                    let stage_str = format!("{old_str}.__rawr_db_stage_{pid}_{idx}__");
                    let old_folder = old_path
                        .parent()
                        .map(|p| p.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    let old_file_name = old_path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    upd_photo.execute(params![
                        &stage_str,
                        &old_folder,
                        &old_file_name,
                        old_str.as_ref()
                    ])?;
                    upd_col.execute(params![&stage_str, old_str.as_ref()])?;
                    upd_ppl.execute(params![&stage_str, old_str.as_ref()])?;
                    upd_pub.execute(params![&stage_str, old_str.as_ref()])?;
                    staged.push((stage_str, new_path));
                }
                for (stage_str, new_path) in staged {
                    let new_str = new_path.to_string_lossy();
                    let new_folder = new_path
                        .parent()
                        .map(|p| p.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    let new_file_name = new_path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    upd_photo.execute(params![
                        new_str.as_ref(),
                        &new_folder,
                        &new_file_name,
                        &stage_str
                    ])?;
                    upd_col.execute(params![new_str.as_ref(), &stage_str])?;
                    upd_ppl.execute(params![new_str.as_ref(), &stage_str])?;
                    upd_pub.execute(params![new_str.as_ref(), &stage_str])?;
                }
            } else {
                for &(old_path, new_path) in &changing {
                    let old_str = old_path.to_string_lossy();
                    let new_str = new_path.to_string_lossy();
                    let new_folder = new_path
                        .parent()
                        .map(|p| p.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    let new_file_name = new_path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    upd_photo.execute(params![
                        new_str.as_ref(),
                        &new_folder,
                        &new_file_name,
                        old_str.as_ref()
                    ])?;
                    upd_col.execute(params![new_str.as_ref(), old_str.as_ref()])?;
                    upd_ppl.execute(params![new_str.as_ref(), old_str.as_ref()])?;
                    upd_pub.execute(params![new_str.as_ref(), old_str.as_ref()])?;
                }
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Rewrites all indexed paths & folder prefixes under `old_dir` to `new_dir` across
    /// `photos`, `collection_items`, `photo_people`, and `publish_items`, returning `(old_path, new_path)` pairs.
    pub fn rename_folder_prefix(
        &self,
        old_dir: &Path,
        new_dir: &Path,
    ) -> Result<Vec<(PathBuf, PathBuf)>, DbError> {
        let mut photo_clauses = Vec::new();
        let mut photo_values = Vec::new();
        push_folder_recursive_clause("folder", old_dir, &mut photo_clauses, &mut photo_values);

        let tx = self.conn.unchecked_transaction()?;

        let select_photos_sql = format!(
            "SELECT path, folder FROM photos WHERE {}",
            photo_clauses.join(" AND ")
        );
        let mut stmt = tx.prepare(&select_photos_sql)?;
        let affected_photos: Vec<(String, String)> = stmt
            .query_map(params_from_iter(photo_values.iter()), |row| {
                Ok((row.get(0)?, row.get(1)?))
            })?
            .collect::<Result<Vec<_>, _>>()?;
        drop(stmt);

        let mut renamed_pairs = Vec::with_capacity(affected_photos.len());
        for (old_path_s, old_folder_s) in affected_photos {
            let Some(new_path) = replace_path_prefix(&old_path_s, old_dir, new_dir) else {
                continue;
            };
            let new_folder = replace_path_prefix(&old_folder_s, old_dir, new_dir)
                .unwrap_or_else(|| new_dir.to_path_buf());
            let new_path_s = new_path.to_string_lossy().into_owned();
            let new_folder_s = new_folder.to_string_lossy().into_owned();

            tx.execute(
                "UPDATE photos SET path = ?1, folder = ?2 WHERE path = ?3",
                params![new_path_s, new_folder_s, old_path_s],
            )?;
            tx.execute(
                "UPDATE collection_items SET photo_path = ?1 WHERE photo_path = ?2",
                params![new_path_s, old_path_s],
            )?;
            tx.execute(
                "UPDATE photo_people SET photo_path = ?1 WHERE photo_path = ?2",
                params![new_path_s, old_path_s],
            )?;
            tx.execute(
                "UPDATE publish_items SET photo_path = ?1 WHERE photo_path = ?2",
                params![new_path_s, old_path_s],
            )?;
            renamed_pairs.push((PathBuf::from(old_path_s), new_path));
        }

        // Also update any remaining collection_items / photo_people / publish_items entries referencing old_dir.
        let mut extra_clauses = Vec::new();
        let mut extra_values = Vec::new();
        push_path_prefix_clause("photo_path", old_dir, &mut extra_clauses, &mut extra_values);
        let extra_where = extra_clauses.join(" AND ");
        for table in ["collection_items", "photo_people", "publish_items"] {
            let select_sql = format!("SELECT DISTINCT photo_path FROM {table} WHERE {extra_where}");
            let mut s = tx.prepare(&select_sql)?;
            let extra_paths: Vec<String> = s
                .query_map(params_from_iter(extra_values.iter()), |row| row.get(0))?
                .collect::<Result<Vec<_>, _>>()?;
            drop(s);

            let update_sql = format!("UPDATE {table} SET photo_path = ?1 WHERE photo_path = ?2");
            for old_p in extra_paths {
                if let Some(new_p) = replace_path_prefix(&old_p, old_dir, new_dir) {
                    tx.execute(
                        &update_sql,
                        params![new_p.to_string_lossy().as_ref(), old_p],
                    )?;
                }
            }
        }

        tx.commit()?;
        Ok(renamed_pairs)
    }

    pub fn count_all_photos(&self) -> Result<usize, DbError> {
        let count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM photos", [], |row| row.get(0))?;
        Ok(count.max(0) as usize)
    }

    // ── Albums (Collections) CRUD ────────────────────────────────────────────

    pub fn list_albums(&self) -> Result<Vec<Album>, DbError> {
        let mut stmt = self.conn.prepare(
            "SELECT c.id, c.name, COUNT(p.path)
             FROM collections c
             LEFT JOIN collection_items ci ON ci.collection_id = c.id
             LEFT JOIN photos p ON p.path = ci.photo_path
             GROUP BY c.id, c.name
             ORDER BY c.name COLLATE NOCASE ASC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(Album {
                id: row.get(0)?,
                name: row.get(1)?,
                photo_count: row.get::<_, i64>(2)?.max(0) as usize,
            })
        })?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    pub fn create_album(&self, name: &str) -> Result<i64, DbError> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(DbError::InvalidArgument(
                "Album name cannot be empty".to_owned(),
            ));
        }
        self.conn.execute(
            "INSERT INTO collections (name) VALUES (?1)",
            params![trimmed],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn rename_album(&self, album_id: i64, new_name: &str) -> Result<(), DbError> {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return Err(DbError::InvalidArgument(
                "Album name cannot be empty".to_owned(),
            ));
        }
        self.conn.execute(
            "UPDATE collections SET name = ?1 WHERE id = ?2",
            params![trimmed, album_id],
        )?;
        Ok(())
    }

    pub fn delete_album(&self, album_id: i64) -> Result<(), DbError> {
        let tx = self.conn.unchecked_transaction()?;
        tx.execute(
            "DELETE FROM collection_items WHERE collection_id = ?1",
            params![album_id],
        )?;
        tx.execute("DELETE FROM collections WHERE id = ?1", params![album_id])?;
        tx.commit()?;
        Ok(())
    }

    pub fn add_photos_to_album(&self, album_id: i64, paths: &[PathBuf]) -> Result<usize, DbError> {
        let tx = self.conn.unchecked_transaction()?;
        let mut added = 0usize;
        {
            let mut stmt = tx.prepare(
                "INSERT OR IGNORE INTO collection_items (collection_id, photo_path) VALUES (?1, ?2)",
            )?;
            for path in paths {
                added += stmt.execute(params![album_id, path.to_string_lossy().as_ref()])?;
            }
        }
        tx.commit()?;
        Ok(added)
    }

    pub fn remove_photos_from_album(
        &self,
        album_id: i64,
        paths: &[PathBuf],
    ) -> Result<usize, DbError> {
        let tx = self.conn.unchecked_transaction()?;
        let mut removed = 0usize;
        {
            let mut stmt = tx.prepare(
                "DELETE FROM collection_items WHERE collection_id = ?1 AND photo_path = ?2",
            )?;
            for path in paths {
                removed += stmt.execute(params![album_id, path.to_string_lossy().as_ref()])?;
            }
        }
        tx.commit()?;
        Ok(removed)
    }

    pub fn albums_for_photo(&self, path: &Path) -> Result<Vec<i64>, DbError> {
        let mut stmt = self.conn.prepare(
            "SELECT collection_id FROM collection_items
             WHERE photo_path = ?1
             ORDER BY collection_id ASC",
        )?;
        let rows = stmt.query_map(params![path.to_string_lossy().as_ref()], |row| row.get(0))?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    // ── People Tagging CRUD ──────────────────────────────────────────────────

    pub fn list_people(&self) -> Result<Vec<PersonRecord>, DbError> {
        let mut stmt = self.conn.prepare(
            "SELECT pe.id, pe.name, COUNT(p.path)
             FROM people pe
             LEFT JOIN photo_people pp ON pp.person_id = pe.id
             LEFT JOIN photos p ON p.path = pp.photo_path
             GROUP BY pe.id, pe.name
             ORDER BY pe.name COLLATE NOCASE ASC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(PersonRecord {
                id: row.get(0)?,
                name: row.get(1)?,
                photo_count: row.get::<_, i64>(2)?.max(0) as usize,
            })
        })?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    pub fn create_or_get_person(&self, name: &str) -> Result<i64, DbError> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(DbError::InvalidArgument(
                "Person name cannot be empty".to_owned(),
            ));
        }
        if let Some(existing_id) = self
            .conn
            .query_row(
                "SELECT id FROM people WHERE name = ?1 COLLATE NOCASE",
                params![trimmed],
                |row| row.get::<_, i64>(0),
            )
            .optional()?
        {
            return Ok(existing_id);
        }
        self.conn
            .execute("INSERT INTO people (name) VALUES (?1)", params![trimmed])?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn rename_person(&self, id: i64, name: &str) -> Result<(), DbError> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(DbError::InvalidArgument(
                "Person name cannot be empty".to_owned(),
            ));
        }
        self.conn.execute(
            "UPDATE people SET name = ?1 WHERE id = ?2",
            params![trimmed, id],
        )?;
        Ok(())
    }

    pub fn delete_person(&self, id: i64) -> Result<(), DbError> {
        let tx = self.conn.unchecked_transaction()?;
        tx.execute("DELETE FROM photo_people WHERE person_id = ?1", params![id])?;
        tx.execute("DELETE FROM people WHERE id = ?1", params![id])?;
        tx.commit()?;
        Ok(())
    }

    pub fn tag_person_on_photos(
        &self,
        person_id: i64,
        paths: &[PathBuf],
    ) -> Result<usize, DbError> {
        let tx = self.conn.unchecked_transaction()?;
        let mut tagged = 0usize;
        {
            let mut stmt = tx.prepare(
                "INSERT OR IGNORE INTO photo_people (person_id, photo_path) VALUES (?1, ?2)",
            )?;
            for path in paths {
                tagged += stmt.execute(params![person_id, path.to_string_lossy().as_ref()])?;
            }
        }
        tx.commit()?;
        Ok(tagged)
    }

    pub fn untag_person_from_photos(
        &self,
        person_id: i64,
        paths: &[PathBuf],
    ) -> Result<usize, DbError> {
        let tx = self.conn.unchecked_transaction()?;
        let mut removed = 0usize;
        {
            let mut stmt =
                tx.prepare("DELETE FROM photo_people WHERE person_id = ?1 AND photo_path = ?2")?;
            for path in paths {
                removed += stmt.execute(params![person_id, path.to_string_lossy().as_ref()])?;
            }
        }
        tx.commit()?;
        Ok(removed)
    }

    pub fn people_for_photo(&self, path: &Path) -> Result<Vec<i64>, DbError> {
        let mut stmt = self.conn.prepare(
            "SELECT person_id FROM photo_people
             WHERE photo_path = ?1
             ORDER BY person_id ASC",
        )?;
        let rows = stmt.query_map(params![path.to_string_lossy().as_ref()], |row| row.get(0))?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    // ── Publish Services (Hard Drive / Tracked Export Folder) CRUD ───────────

    pub fn create_publish_service(
        &self,
        name: &str,
        target_dir: &Path,
        export_settings_json: &str,
    ) -> Result<i64, DbError> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(DbError::InvalidArgument(
                "Publish service name cannot be empty".to_owned(),
            ));
        }
        let target_str = target_dir.to_string_lossy();
        if target_str.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "Publish service target directory cannot be empty".to_owned(),
            ));
        }
        let settings = if export_settings_json.trim().is_empty() {
            "{}"
        } else {
            export_settings_json
        };
        let created_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);

        self.conn.execute(
            "INSERT INTO publish_services (name, target_dir, export_settings_json, created_unix)
             VALUES (?1, ?2, ?3, ?4)",
            params![trimmed, target_str.as_ref(), settings, created_unix],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn update_publish_service(
        &self,
        id: i64,
        name: &str,
        target_dir: &Path,
        export_settings_json: &str,
    ) -> Result<(), DbError> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(DbError::InvalidArgument(
                "Publish service name cannot be empty".to_owned(),
            ));
        }
        let target_str = target_dir.to_string_lossy();
        if target_str.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "Publish service target directory cannot be empty".to_owned(),
            ));
        }
        let settings = if export_settings_json.trim().is_empty() {
            "{}"
        } else {
            export_settings_json
        };

        self.conn.execute(
            "UPDATE publish_services
             SET name = ?1, target_dir = ?2, export_settings_json = ?3
             WHERE id = ?4",
            params![trimmed, target_str.as_ref(), settings, id],
        )?;
        Ok(())
    }

    pub fn delete_publish_service(&self, id: i64) -> Result<(), DbError> {
        let tx = self.conn.unchecked_transaction()?;
        tx.execute(
            "DELETE FROM publish_items WHERE service_id = ?1",
            params![id],
        )?;
        tx.execute("DELETE FROM publish_services WHERE id = ?1", params![id])?;
        tx.commit()?;
        Ok(())
    }

    pub fn get_publish_service(&self, id: i64) -> Result<Option<PublishServiceRecord>, DbError> {
        let row = self
            .conn
            .query_row(
                "SELECT ps.id, ps.name, ps.target_dir, ps.export_settings_json,
                        COUNT(pi.photo_path) AS total_count,
                        COALESCE(SUM(CASE
                            WHEN pi.photo_path IS NOT NULL
                             AND (pi.published_recipe_hash = '' OR pi.published_output_path IS NULL OR pi.published_output_path = '')
                            THEN 1 ELSE 0 END), 0) AS pending_count
                 FROM publish_services ps
                 LEFT JOIN publish_items pi ON pi.service_id = ps.id
                 WHERE ps.id = ?1
                 GROUP BY ps.id, ps.name, ps.target_dir, ps.export_settings_json",
                params![id],
                |row| {
                    let target_s: String = row.get(2)?;
                    Ok(PublishServiceRecord {
                        id: row.get(0)?,
                        name: row.get(1)?,
                        target_dir: PathBuf::from(target_s),
                        export_settings_json: row.get(3)?,
                        total_count: row.get::<_, i64>(4)?.max(0) as usize,
                        pending_count: row.get::<_, i64>(5)?.max(0) as usize,
                    })
                },
            )
            .optional()?;
        Ok(row)
    }

    /// Lists all configured Publish Services ordered alphabetically by name.
    ///
    /// `pending_count` reflects SQL-level unpublished items (empty `published_recipe_hash` or
    /// missing `published_output_path`). Use [`Self::count_publish_service_pending_with_sidecars`]
    /// or [`Self::list_publish_items`] to evaluate live sidecar recipe diffs and disk presence.
    pub fn list_publish_services(&self) -> Result<Vec<PublishServiceRecord>, DbError> {
        let mut stmt = self.conn.prepare(
            "SELECT ps.id, ps.name, ps.target_dir, ps.export_settings_json,
                    COUNT(pi.photo_path) AS total_count,
                    COALESCE(SUM(CASE
                        WHEN pi.photo_path IS NOT NULL
                         AND (pi.published_recipe_hash = '' OR pi.published_output_path IS NULL OR pi.published_output_path = '')
                        THEN 1 ELSE 0 END), 0) AS pending_count
             FROM publish_services ps
             LEFT JOIN publish_items pi ON pi.service_id = ps.id
             GROUP BY ps.id, ps.name, ps.target_dir, ps.export_settings_json
             ORDER BY ps.name COLLATE NOCASE ASC",
        )?;
        let rows = stmt.query_map([], |row| {
            let target_s: String = row.get(2)?;
            Ok(PublishServiceRecord {
                id: row.get(0)?,
                name: row.get(1)?,
                target_dir: PathBuf::from(target_s),
                export_settings_json: row.get(3)?,
                total_count: row.get::<_, i64>(4)?.max(0) as usize,
                pending_count: row.get::<_, i64>(5)?.max(0) as usize,
            })
        })?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    /// Evaluates each item in `service_id` against its current sidecar recipe and output file
    /// on disk, returning the exact count of items that are `NewToPublish` or `ModifiedToRepublish`.
    pub fn count_publish_service_pending_with_sidecars(
        &self,
        service_id: i64,
    ) -> Result<usize, DbError> {
        let items = self.list_publish_items(service_id)?;
        let pending = items
            .iter()
            .filter(|item| {
                let sidecar = load_sidecar(&item.photo_path);
                let current_hash = compute_recipe_hash(sidecar.active_recipe());
                evaluate_publish_item_status(item, &current_hash) != PublishItemStatus::UpToDate
            })
            .count();
        Ok(pending)
    }

    pub fn add_photos_to_publish_service(
        &self,
        service_id: i64,
        paths: &[PathBuf],
    ) -> Result<usize, DbError> {
        let tx = self.conn.unchecked_transaction()?;
        let mut added = 0usize;
        {
            let mut stmt = tx.prepare(
                "INSERT OR IGNORE INTO publish_items (
                     service_id, photo_path, published_mtime, published_recipe_hash, published_output_path
                 ) VALUES (?1, ?2, 0, '', NULL)",
            )?;
            for path in paths {
                added += stmt.execute(params![service_id, path.to_string_lossy().as_ref()])?;
            }
        }
        tx.commit()?;
        Ok(added)
    }

    pub fn remove_photos_from_publish_service(
        &self,
        service_id: i64,
        paths: &[PathBuf],
    ) -> Result<usize, DbError> {
        let tx = self.conn.unchecked_transaction()?;
        let mut removed = 0usize;
        {
            let mut stmt =
                tx.prepare("DELETE FROM publish_items WHERE service_id = ?1 AND photo_path = ?2")?;
            for path in paths {
                removed += stmt.execute(params![service_id, path.to_string_lossy().as_ref()])?;
            }
        }
        tx.commit()?;
        Ok(removed)
    }

    pub fn list_publish_items(&self, service_id: i64) -> Result<Vec<PublishItemRecord>, DbError> {
        let mut stmt = self.conn.prepare(
            "SELECT service_id, photo_path, published_mtime, published_recipe_hash, published_output_path
             FROM publish_items
             WHERE service_id = ?1
             ORDER BY photo_path COLLATE NOCASE ASC",
        )?;
        let rows = stmt.query_map(params![service_id], |row| {
            let photo_s: String = row.get(1)?;
            let output_s: Option<String> = row.get(4)?;
            Ok(PublishItemRecord {
                service_id: row.get(0)?,
                photo_path: PathBuf::from(photo_s),
                published_mtime: row.get(2)?,
                published_recipe_hash: row.get(3)?,
                published_output_path: output_s.filter(|s| !s.trim().is_empty()).map(PathBuf::from),
            })
        })?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    pub fn mark_publish_item_published(
        &self,
        service_id: i64,
        photo_path: &Path,
        recipe_hash: &str,
        output_path: &Path,
        published_mtime: i64,
    ) -> Result<(), DbError> {
        self.conn.execute(
            "INSERT INTO publish_items (
                 service_id, photo_path, published_mtime, published_recipe_hash, published_output_path
             ) VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(service_id, photo_path) DO UPDATE SET
                 published_mtime       = excluded.published_mtime,
                 published_recipe_hash = excluded.published_recipe_hash,
                 published_output_path = excluded.published_output_path",
            params![
                service_id,
                photo_path.to_string_lossy().as_ref(),
                published_mtime,
                recipe_hash,
                output_path.to_string_lossy().as_ref(),
            ],
        )?;
        Ok(())
    }

    pub fn publish_services_for_photo(&self, path: &Path) -> Result<Vec<i64>, DbError> {
        let mut stmt = self.conn.prepare(
            "SELECT service_id FROM publish_items
             WHERE photo_path = ?1
             ORDER BY service_id ASC",
        )?;
        let rows = stmt.query_map(params![path.to_string_lossy().as_ref()], |row| row.get(0))?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    // ── Smart Collections CRUD ───────────────────────────────────────────────

    /// Seeds default Smart Collections (`"5-Star Picks"`, `"Edited Photos"`, `"High ISO (1600+)"`)
    /// only when the `smart_collections` table is empty.
    pub fn ensure_default_smart_collections(&self) -> Result<(), DbError> {
        let existing: i64 =
            self.conn
                .query_row("SELECT COUNT(*) FROM smart_collections", [], |row| {
                    row.get(0)
                })?;
        if existing > 0 {
            return Ok(());
        }

        let defaults = [
            (
                "5-Star Picks",
                SmartCollectionRule {
                    min_rating: 5,
                    ..Default::default()
                },
            ),
            (
                "Edited Photos",
                SmartCollectionRule {
                    edited_only: true,
                    ..Default::default()
                },
            ),
            (
                "High ISO (1600+)",
                SmartCollectionRule {
                    min_iso: Some(1600),
                    ..Default::default()
                },
            ),
        ];

        for (name, rule) in defaults {
            self.create_smart_collection(name, &rule)?;
        }
        Ok(())
    }

    pub fn list_smart_collections(&self) -> Result<Vec<SmartCollection>, DbError> {
        let mut stmt = self
            .conn
            .prepare("SELECT id, name, rule_json FROM smart_collections ORDER BY id ASC")?;
        let raw_rows: Vec<(i64, String, String)> = stmt
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?
            .collect::<Result<Vec<_>, _>>()?;
        drop(stmt);

        let mut out = Vec::with_capacity(raw_rows.len());
        for (id, name, rule_json) in raw_rows {
            let rule: SmartCollectionRule = serde_json::from_str(&rule_json).unwrap_or_default();
            let photo_count = self.count_matching_rule(&rule)?;
            out.push(SmartCollection {
                id,
                name,
                rule,
                photo_count,
            });
        }
        Ok(out)
    }

    pub fn create_smart_collection(
        &self,
        name: &str,
        rule: &SmartCollectionRule,
    ) -> Result<i64, DbError> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(DbError::InvalidArgument(
                "Smart collection name cannot be empty".to_owned(),
            ));
        }
        let rule_json = serde_json::to_string(rule)?;
        self.conn.execute(
            "INSERT INTO smart_collections (name, rule_json) VALUES (?1, ?2)",
            params![trimmed, rule_json],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn update_smart_collection(
        &self,
        id: i64,
        name: &str,
        rule: &SmartCollectionRule,
    ) -> Result<(), DbError> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(DbError::InvalidArgument(
                "Smart collection name cannot be empty".to_owned(),
            ));
        }
        let rule_json = serde_json::to_string(rule)?;
        self.conn.execute(
            "UPDATE smart_collections SET name = ?1, rule_json = ?2 WHERE id = ?3",
            params![trimmed, rule_json, id],
        )?;
        Ok(())
    }

    pub fn delete_smart_collection(&self, id: i64) -> Result<(), DbError> {
        self.conn
            .execute("DELETE FROM smart_collections WHERE id = ?1", params![id])?;
        Ok(())
    }

    pub fn get_smart_collection(&self, id: i64) -> Result<Option<SmartCollection>, DbError> {
        let row: Option<(i64, String, String)> = self
            .conn
            .query_row(
                "SELECT id, name, rule_json FROM smart_collections WHERE id = ?1",
                params![id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()?;
        let Some((id, name, rule_json)) = row else {
            return Ok(None);
        };
        let rule: SmartCollectionRule = serde_json::from_str(&rule_json).unwrap_or_default();
        let photo_count = self.count_matching_rule(&rule)?;
        Ok(Some(SmartCollection {
            id,
            name,
            rule,
            photo_count,
        }))
    }

    fn count_matching_rule(&self, rule: &SmartCollectionRule) -> Result<usize, DbError> {
        let mut clauses = Vec::new();
        let mut values = Vec::new();
        push_smart_rule_clauses(rule, &mut clauses, &mut values);

        let where_sql = if clauses.is_empty() {
            String::new()
        } else {
            format!(" WHERE {}", clauses.join(" AND "))
        };
        let sql = format!("SELECT COUNT(*) FROM photos p{where_sql}");
        let count: i64 = self
            .conn
            .query_row(&sql, params_from_iter(values.iter()), |row| row.get(0))?;
        Ok(count.max(0) as usize)
    }

    // ── Photo Stacks ─────────────────────────────────────────────────────────

    /// Groups 2 or more photos into a new stack in the provided order (`stack_rank = 0, 1, 2, ...`).
    pub fn stack_photos(&self, paths: &[PathBuf]) -> Result<i64, DbError> {
        let mut unique_paths: Vec<String> = Vec::new();
        let mut seen = HashSet::new();
        for p in paths {
            let s = p.to_string_lossy().into_owned();
            if seen.insert(s.clone()) {
                unique_paths.push(s);
            }
        }
        if unique_paths.len() < 2 {
            return Err(DbError::InvalidArgument(
                "Stacking requires at least 2 distinct photos".to_owned(),
            ));
        }

        let tx = self.conn.unchecked_transaction()?;

        // Record any previous stack IDs so we can clean up singletons afterward.
        let mut touched_old_stacks: HashSet<i64> = HashSet::new();
        {
            let mut q = tx.prepare("SELECT stack_id FROM photos WHERE path = ?1")?;
            for p in &unique_paths {
                if let Some(Some(old_sid)) = q
                    .query_row(params![p], |row| row.get::<_, Option<i64>>(0))
                    .optional()?
                {
                    touched_old_stacks.insert(old_sid);
                }
            }
        }

        let next_stack_id: i64 = tx.query_row(
            "SELECT COALESCE(MAX(stack_id), 0) + 1 FROM photos",
            [],
            |row| row.get(0),
        )?;

        {
            let mut upd =
                tx.prepare("UPDATE photos SET stack_id = ?1, stack_rank = ?2 WHERE path = ?3")?;
            for (rank, p) in unique_paths.iter().enumerate() {
                upd.execute(params![next_stack_id, rank as i32, p])?;
            }
        }

        // Re-pack or dissolve any old stacks that lost members.
        for old_sid in touched_old_stacks {
            let mut stmt = tx.prepare(
                "SELECT path FROM photos WHERE stack_id = ?1 ORDER BY stack_rank ASC, path ASC",
            )?;
            let remaining: Vec<String> = stmt
                .query_map(params![old_sid], |row| row.get(0))?
                .collect::<Result<Vec<_>, _>>()?;
            drop(stmt);
            if remaining.len() <= 1 {
                tx.execute(
                    "UPDATE photos SET stack_id = NULL, stack_rank = 0 WHERE stack_id = ?1",
                    params![old_sid],
                )?;
            } else {
                for (idx, rem_path) in remaining.iter().enumerate() {
                    tx.execute(
                        "UPDATE photos SET stack_rank = ?1 WHERE path = ?2",
                        params![idx as i32, rem_path],
                    )?;
                }
            }
        }

        tx.commit()?;
        Ok(next_stack_id)
    }

    /// Dissolves every stack containing any of the supplied `paths`.
    pub fn unstack_photos(&self, paths: &[PathBuf]) -> Result<(), DbError> {
        if paths.is_empty() {
            return Ok(());
        }
        let tx = self.conn.unchecked_transaction()?;
        let mut stack_ids: HashSet<i64> = HashSet::new();
        {
            let mut q = tx.prepare("SELECT stack_id FROM photos WHERE path = ?1")?;
            for p in paths {
                if let Some(Some(sid)) = q
                    .query_row(params![p.to_string_lossy().as_ref()], |row| {
                        row.get::<_, Option<i64>>(0)
                    })
                    .optional()?
                {
                    stack_ids.insert(sid);
                }
            }
        }
        for sid in stack_ids {
            tx.execute(
                "UPDATE photos SET stack_id = NULL, stack_rank = 0 WHERE stack_id = ?1",
                params![sid],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Promotes `path` to be the cover photo (`stack_rank = 0`) of its stack.
    pub fn promote_to_stack_top(&self, path: &Path) -> Result<(), DbError> {
        let target_str = path.to_string_lossy().into_owned();
        let tx = self.conn.unchecked_transaction()?;

        let stack_id: Option<i64> = tx
            .query_row(
                "SELECT stack_id FROM photos WHERE path = ?1",
                params![target_str],
                |row| row.get(0),
            )
            .optional()?
            .flatten();

        let Some(sid) = stack_id else {
            tx.commit()?;
            return Ok(());
        };

        let mut stmt = tx.prepare(
            "SELECT path FROM photos WHERE stack_id = ?1 ORDER BY stack_rank ASC, path ASC",
        )?;
        let mut members: Vec<String> = stmt
            .query_map(params![sid], |row| row.get(0))?
            .collect::<Result<Vec<_>, _>>()?;
        drop(stmt);

        if let Some(pos) = members.iter().position(|p| p == &target_str) {
            let promoted = members.remove(pos);
            members.insert(0, promoted);
            for (rank, member_path) in members.iter().enumerate() {
                tx.execute(
                    "UPDATE photos SET stack_rank = ?1 WHERE path = ?2",
                    params![rank as i32, member_path],
                )?;
            }
        }

        tx.commit()?;
        Ok(())
    }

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
    fn push_scope_clauses(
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

fn execute_upsert_stmt(
    stmt: &mut rusqlite::CachedStatement<'_>,
    entry: &CatalogEntry,
    mtime_ns: Option<u32>,
) -> Result<(), DbError> {
    let encoded_keywords = encode_keywords(&entry.keywords);
    let title = clean_optional_text(entry.title.as_deref());
    let caption = clean_optional_text(entry.caption.as_deref());
    let creator = clean_optional_text(entry.creator.as_deref());
    let copyright = clean_optional_text(entry.copyright.as_deref());
    let capture_date = clean_optional_text(entry.capture_date.as_deref());

    stmt.execute(params![
        entry.path.to_string_lossy().as_ref(),
        entry.folder.to_string_lossy().as_ref(),
        entry.file_name,
        entry.file_size as i64,
        entry.mtime_unix,
        entry.rating as i64,
        entry.flag.to_xmp_pick(),
        entry.color_label.as_u8() as i64,
        i64::from(entry.is_edited),
        entry.camera_model,
        entry.lens,
        entry.iso.map(i64::from),
        entry.aperture.map(f64::from),
        entry.focal_mm.map(f64::from),
        entry.shutter,
        capture_date,
        encoded_keywords,
        title,
        caption,
        creator,
        copyright,
        i64::from(entry.in_quick_collection),
        entry.stack_id,
        entry.stack_rank,
        entry.gps_lat,
        entry.gps_lon,
        entry.capture_timestamp_unix,
        i64::from(entry.is_video),
        i64::from(entry.has_smart_preview),
        mtime_ns.map(i64::from),
    ])?;
    Ok(())
}

/// Appends a platform-consistent exact-folder predicate for `col` (trimming trailing `/` and `\`,
/// normalizing separators + `COLLATE NOCASE` on Windows/macOS, case-sensitive on Linux).
fn push_folder_exact_clause(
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
fn push_folder_recursive_clause(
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
fn push_path_prefix_clause(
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

pub(crate) fn normalize_path_str(s: &str) -> String {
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

fn replace_path_prefix(path_str: &str, old_prefix: &Path, new_prefix: &Path) -> Option<PathBuf> {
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

fn push_smart_rule_clauses(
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

pub(crate) fn encode_keywords(keywords: &[String]) -> String {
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

pub(crate) fn decode_keywords(encoded: &str) -> Vec<String> {
    encoded
        .split('|')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

fn clean_optional_text(text: Option<&str>) -> Option<String> {
    text.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

fn escape_like(input: &str) -> String {
    input
        .replace('!', "!!")
        .replace('%', "!%")
        .replace('_', "!_")
}

#[cfg_attr(any(target_os = "windows", target_os = "macos"), allow(dead_code))]
fn escape_sql_glob(input: &str) -> String {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_entry(folder: &Path, name: &str) -> CatalogEntry {
        CatalogEntry {
            path: folder.join(name),
            folder: folder.to_path_buf(),
            file_name: name.to_owned(),
            file_size: 42_000_000,
            mtime_unix: 1_700_000_000,
            rating: 0,
            flag: PickFlag::Unflagged,
            color_label: ColorLabel::None,
            is_edited: false,
            camera_model: Some("Sony A7RV".to_owned()),
            lens: Some("FE 50mm F1.4 GM".to_owned()),
            iso: Some(400),
            aperture: Some(2.8),
            focal_mm: Some(50.0),
            shutter: Some("1/500s".to_owned()),
            capture_date: Some("2025-08-14".to_owned()),
            keywords: vec![],
            title: None,
            caption: None,
            creator: None,
            copyright: None,
            in_quick_collection: false,
            stack_id: None,
            stack_rank: 0,
            stack_count: 1,
            gps_lat: None,
            gps_lon: None,
            capture_timestamp_unix: None,
            is_video: false,
            has_smart_preview: false,
        }
    }

    #[test]
    fn sqlite_index_filters_and_sorts() {
        let db = CatalogDb::open_in_memory().unwrap();
        let folder = PathBuf::from("/shoots/tokyo");
        for (idx, (rating, flag, date)) in [
            (5, PickFlag::Picked, "2025-08-16"),
            (2, PickFlag::Unflagged, "2025-08-14"),
            (0, PickFlag::Rejected, "2025-08-15"),
        ]
        .into_iter()
        .enumerate()
        {
            let mut e = sample_entry(&folder, &format!("DSC000{idx}.ARW"));
            e.mtime_unix = 1_700_000_000 + idx as i64;
            e.rating = rating;
            e.flag = flag;
            e.is_edited = idx == 0;
            e.capture_date = Some(date.to_owned());
            db.upsert_entry(&e).unwrap();
        }

        let picked = db
            .query_folder(
                &folder,
                &CatalogFilter {
                    flag: Some(PickFlag::Picked),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(picked.len(), 1);
        assert_eq!(picked[0].rating, 5);

        let rated = db
            .query_folder(
                &folder,
                &CatalogFilter {
                    min_rating: 2,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(rated.len(), 2);

        let by_date = db
            .query_folder(
                &folder,
                &CatalogFilter {
                    sort_by: SortField::CaptureDate,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(by_date[0].capture_date.as_deref(), Some("2025-08-14"));
        assert_eq!(by_date[1].capture_date.as_deref(), Some("2025-08-15"));
        assert_eq!(by_date[2].capture_date.as_deref(), Some("2025-08-16"));
    }

    #[test]
    fn migrates_legacy_photos_schema_cleanly() {
        let dir = std::env::temp_dir().join(format!("rawr_migrate_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("legacy.sqlite");

        // Create legacy DB without new columns.
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "CREATE TABLE photos (
                    path TEXT PRIMARY KEY,
                    folder TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    mtime_unix INTEGER NOT NULL,
                    rating INTEGER NOT NULL DEFAULT 0,
                    flag INTEGER NOT NULL DEFAULT 0,
                    color_label INTEGER NOT NULL DEFAULT 0,
                    is_edited INTEGER NOT NULL DEFAULT 0,
                    camera_model TEXT,
                    lens TEXT,
                    iso INTEGER,
                    aperture REAL,
                    focal_mm REAL,
                    shutter TEXT
                );",
            )
            .unwrap();
            conn.execute(
                "INSERT INTO photos (path, folder, file_name, file_size, mtime_unix, rating)
                 VALUES ('/old/IMG_1.ARW', '/old', 'IMG_1.ARW', 1000, 100, 4)",
                [],
            )
            .unwrap();
        }

        let db = CatalogDb::open(&db_path).unwrap();
        let entries = db
            .query_scope(&CatalogScope::AllPhotos, &CatalogFilter::default())
            .unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].rating, 4);
        assert_eq!(entries[0].stack_count, 1);
        assert_eq!(entries[0].creator, None);
        assert_eq!(entries[0].copyright, None);
        assert!(!entries[0].in_quick_collection);

        // Migrated DB supports Quick Collection operations immediately.
        assert_eq!(db.quick_collection_count().unwrap(), 0);
        db.set_quick_collection(Path::new("/old/IMG_1.ARW"), true)
            .unwrap();
        assert_eq!(db.quick_collection_count().unwrap(), 1);
        let qc = db
            .query_scope(&CatalogScope::QuickCollection, &CatalogFilter::default())
            .unwrap();
        assert_eq!(qc.len(), 1);
        assert!(qc[0].in_quick_collection);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn quick_collection_scope_helpers_and_iptc_fields() {
        let db = CatalogDb::open_in_memory().unwrap();
        let folder = PathBuf::from("/shoots/editorial");

        let mut e1 = sample_entry(&folder, "ED_01.ARW");
        e1.camera_model = Some("Leica Q3".to_owned());
        e1.creator = Some("  Ansel Adams  ".to_owned());
        e1.copyright = Some("© 2025 Ansel Adams".to_owned());
        e1.in_quick_collection = true;

        let mut e2 = sample_entry(&folder, "ED_02.ARW");
        e2.camera_model = Some("Sony A7RV".to_owned());
        e2.creator = Some("   ".to_owned());
        e2.copyright = None;
        e2.in_quick_collection = false;

        let mut e3 = sample_entry(&folder, "ED_03.ARW");
        e3.camera_model = Some("Fujifilm GFX100 II".to_owned());
        e3.in_quick_collection = false;

        for e in [&e1, &e2, &e3] {
            db.upsert_entry(e).unwrap();
        }

        assert_eq!(db.quick_collection_count().unwrap(), 1);
        let qc = db
            .query_scope(&CatalogScope::QuickCollection, &CatalogFilter::default())
            .unwrap();
        assert_eq!(qc.len(), 1);
        assert_eq!(qc[0].file_name, "ED_01.ARW");
        assert_eq!(qc[0].creator.as_deref(), Some("Ansel Adams"));
        assert_eq!(qc[0].copyright.as_deref(), Some("© 2025 Ansel Adams"));
        assert!(qc[0].in_quick_collection);

        // Blank creator normalized to None.
        let all = db
            .query_scope(&CatalogScope::AllPhotos, &CatalogFilter::default())
            .unwrap();
        let ed2 = all.iter().find(|e| e.file_name == "ED_02.ARW").unwrap();
        assert_eq!(ed2.creator, None);
        assert!(!ed2.in_quick_collection);

        // Add ED_02 via set_quick_collection and verify facets & count.
        db.set_quick_collection(&e2.path, true).unwrap();
        assert_eq!(db.quick_collection_count().unwrap(), 2);

        let qc_facets = db.query_facets(&CatalogScope::QuickCollection).unwrap();
        assert_eq!(qc_facets.cameras, vec!["Leica Q3", "Sony A7RV"]);

        // Search text matches creator and copyright.
        let by_creator = db
            .query_scope(
                &CatalogScope::QuickCollection,
                &CatalogFilter {
                    search_text: "Ansel".to_owned(),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(by_creator.len(), 1);
        assert_eq!(by_creator[0].file_name, "ED_01.ARW");

        // update_curation_and_edit_state updates creator, copyright, and in_quick_collection.
        let curation = PhotoCuration {
            creator: Some("Dorothea Lange".to_owned()),
            copyright: Some("© 2025 Studio Archive".to_owned()),
            in_quick_collection: true,
            ..Default::default()
        };
        db.update_curation_and_edit_state(&e3.path, &curation, true)
            .unwrap();
        assert_eq!(db.quick_collection_count().unwrap(), 3);

        let qc_three = db
            .query_scope(&CatalogScope::QuickCollection, &CatalogFilter::default())
            .unwrap();
        let ed3 = qc_three
            .iter()
            .find(|e| e.file_name == "ED_03.ARW")
            .unwrap();
        assert_eq!(ed3.creator.as_deref(), Some("Dorothea Lange"));
        assert_eq!(ed3.copyright.as_deref(), Some("© 2025 Studio Archive"));
        assert!(ed3.in_quick_collection);

        // Remove single entry, then clear all.
        db.set_quick_collection(&e2.path, false).unwrap();
        assert_eq!(db.quick_collection_count().unwrap(), 2);

        db.clear_quick_collection().unwrap();
        assert_eq!(db.quick_collection_count().unwrap(), 0);
        assert!(
            db.query_scope(&CatalogScope::QuickCollection, &CatalogFilter::default())
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn albums_crud_and_membership() {
        let db = CatalogDb::open_in_memory().unwrap();
        let folder = PathBuf::from("/shoots/kyoto");
        let e1 = sample_entry(&folder, "A.ARW");
        let e2 = sample_entry(&folder, "B.ARW");
        db.upsert_entry(&e1).unwrap();
        db.upsert_entry(&e2).unwrap();

        let album_id = db.create_album("Favorites").unwrap();
        db.rename_album(album_id, "Kyoto Selects").unwrap();
        let added = db
            .add_photos_to_album(album_id, &[e1.path.clone(), e2.path.clone()])
            .unwrap();
        assert_eq!(added, 2);

        let albums = db.list_albums().unwrap();
        assert_eq!(albums.len(), 1);
        assert_eq!(albums[0].name, "Kyoto Selects");
        assert_eq!(albums[0].photo_count, 2);
        assert_eq!(db.albums_for_photo(&e1.path).unwrap(), vec![album_id]);

        let in_album = db
            .query_scope(&CatalogScope::Album(album_id), &CatalogFilter::default())
            .unwrap();
        assert_eq!(in_album.len(), 2);

        let removed = db
            .remove_photos_from_album(album_id, std::slice::from_ref(&e2.path))
            .unwrap();
        assert_eq!(removed, 1);
        assert_eq!(db.list_albums().unwrap()[0].photo_count, 1);

        db.delete_album(album_id).unwrap();
        assert!(db.list_albums().unwrap().is_empty());
    }

    #[test]
    fn smart_collections_rules_and_live_counts() {
        let db = CatalogDb::open_in_memory().unwrap();
        db.ensure_default_smart_collections().unwrap();
        // Calling twice must be idempotent.
        db.ensure_default_smart_collections().unwrap();
        assert_eq!(db.list_smart_collections().unwrap().len(), 3);

        let folder = PathBuf::from("/shoots/night");
        let mut e1 = sample_entry(&folder, "NIGHT_01.ARW");
        e1.rating = 5;
        e1.flag = PickFlag::Picked;
        e1.is_edited = true;
        e1.iso = Some(3200);
        e1.keywords = vec!["street".to_owned(), "neon".to_owned()];

        let mut e2 = sample_entry(&folder, "DAY_01.ARW");
        e2.rating = 3;
        e2.iso = Some(100);
        e2.camera_model = Some("Canon EOS R5".to_owned());
        e2.lens = Some("RF 28-70mm F2".to_owned());
        e2.keywords = vec!["portrait".to_owned()];

        db.upsert_entry(&e1).unwrap();
        db.upsert_entry(&e2).unwrap();

        let defaults = db.list_smart_collections().unwrap();
        assert_eq!(defaults[0].name, "5-Star Picks");
        assert_eq!(defaults[0].photo_count, 1);
        assert_eq!(defaults[1].name, "Edited Photos");
        assert_eq!(defaults[1].photo_count, 1);
        assert_eq!(defaults[2].name, "High ISO (1600+)");
        assert_eq!(defaults[2].photo_count, 1);

        let custom_id = db
            .create_smart_collection(
                "Canon Portraits",
                &SmartCollectionRule {
                    camera_contains: Some("canon".to_owned()),
                    lens_contains: Some("28-70".to_owned()),
                    keyword: Some("portrait".to_owned()),
                    max_iso: Some(400),
                    ..Default::default()
                },
            )
            .unwrap();
        let sc = db.get_smart_collection(custom_id).unwrap().unwrap();
        assert_eq!(sc.photo_count, 1);

        let matched = db
            .query_scope(
                &CatalogScope::SmartCollection(custom_id),
                &CatalogFilter::default(),
            )
            .unwrap();
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].file_name, "DAY_01.ARW");

        db.update_smart_collection(
            custom_id,
            "Sony Neon",
            &SmartCollectionRule {
                camera_contains: Some("sony".to_owned()),
                keyword: Some("neon".to_owned()),
                ..Default::default()
            },
        )
        .unwrap();
        let updated = db.get_smart_collection(custom_id).unwrap().unwrap();
        assert_eq!(updated.name, "Sony Neon");
        assert_eq!(updated.photo_count, 1);

        db.delete_smart_collection(custom_id).unwrap();
        assert!(db.get_smart_collection(custom_id).unwrap().is_none());
    }

    #[test]
    fn stacks_collapse_expand_promote_and_unstack() {
        let db = CatalogDb::open_in_memory().unwrap();
        let folder = PathBuf::from("/shoots/bracket");
        let e1 = sample_entry(&folder, "BRK_01.ARW");
        let e2 = sample_entry(&folder, "BRK_02.ARW");
        let e3 = sample_entry(&folder, "BRK_03.ARW");
        let solo = sample_entry(&folder, "SOLO.ARW");
        for e in [&e1, &e2, &e3, &solo] {
            db.upsert_entry(e).unwrap();
        }

        // Stacking fewer than 2 photos errors.
        assert!(db.stack_photos(std::slice::from_ref(&e1.path)).is_err());

        let sid = db
            .stack_photos(&[e1.path.clone(), e2.path.clone(), e3.path.clone()])
            .unwrap();

        // Default filter collapses stack to rank 0 cover photo + solo photo.
        let collapsed = db.query_folder(&folder, &CatalogFilter::default()).unwrap();
        assert_eq!(collapsed.len(), 2);
        let cover = collapsed.iter().find(|e| e.stack_id == Some(sid)).unwrap();
        assert_eq!(cover.file_name, "BRK_01.ARW");
        assert_eq!(cover.stack_rank, 0);
        assert_eq!(cover.stack_count, 3);

        // Expand stack via expanded_stacks.
        let expanded = db
            .query_folder(
                &folder,
                &CatalogFilter {
                    expanded_stacks: vec![sid],
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(expanded.len(), 4);

        // Promote BRK_03 to top of stack.
        db.promote_to_stack_top(&e3.path).unwrap();
        let after_promote = db.query_folder(&folder, &CatalogFilter::default()).unwrap();
        let new_cover = after_promote
            .iter()
            .find(|e| e.stack_id == Some(sid))
            .unwrap();
        assert_eq!(new_cover.file_name, "BRK_03.ARW");
        assert_eq!(new_cover.stack_rank, 0);
        assert_eq!(new_cover.stack_count, 3);

        // Unstacking using just the cover path dissolves the whole stack.
        db.unstack_photos(std::slice::from_ref(&e3.path)).unwrap();
        let after_unstack = db.query_folder(&folder, &CatalogFilter::default()).unwrap();
        assert_eq!(after_unstack.len(), 4);
        assert!(
            after_unstack
                .iter()
                .all(|e| e.stack_id.is_none() && e.stack_count == 1)
        );
    }

    #[test]
    fn scope_recursive_search_and_facets() {
        let db = CatalogDb::open_in_memory().unwrap();
        let root = PathBuf::from("/library/2025");
        let sub = root.join("august");
        let sibling = PathBuf::from("/library/2025_archive");

        let mut a = sample_entry(&root, "A.ARW");
        a.camera_model = Some("Sony A7RV".to_owned());
        a.lens = Some("FE 35mm F1.4 GM".to_owned());
        a.keywords = vec!["travel".to_owned(), "city".to_owned()];
        a.title = Some("Shibuya Dusk".to_owned());
        a.capture_date = Some("2025-08-10".to_owned());

        let mut b = sample_entry(&sub, "B.ARW");
        b.camera_model = Some("Fujifilm X-T5".to_owned());
        b.lens = Some("XF 23mm F1.4".to_owned());
        b.keywords = vec!["travel".to_owned(), "food".to_owned()];
        b.caption = Some("Ramen shop alley".to_owned());
        b.capture_date = Some("2025-08-12".to_owned());

        let mut c = sample_entry(&sibling, "C.ARW");
        c.camera_model = Some("Nikon Z8".to_owned());
        c.capture_date = Some("2025-01-01".to_owned());

        for e in [&a, &b, &c] {
            db.upsert_entry(e).unwrap();
        }

        assert_eq!(db.count_all_photos().unwrap(), 3);

        let rec = db
            .query_scope(
                &CatalogScope::FolderRecursive(root.clone()),
                &CatalogFilter::default(),
            )
            .unwrap();
        assert_eq!(rec.len(), 2);

        let facets = db
            .query_facets(&CatalogScope::FolderRecursive(root.clone()))
            .unwrap();
        assert_eq!(facets.cameras, vec!["Fujifilm X-T5", "Sony A7RV"]);
        assert_eq!(facets.lenses, vec!["FE 35mm F1.4 GM", "XF 23mm F1.4"]);
        assert_eq!(facets.keywords, vec!["city", "food", "travel"]);
        assert_eq!(facets.dates, vec!["2025-08-10", "2025-08-12"]);

        // Search across title, caption, keyword, and EXIF facet filter.
        let by_caption = db
            .query_scope(
                &CatalogScope::AllPhotos,
                &CatalogFilter {
                    search_text: "ramen".to_owned(),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(by_caption.len(), 1);
        assert_eq!(by_caption[0].file_name, "B.ARW");

        let by_date = db
            .query_scope(
                &CatalogScope::AllPhotos,
                &CatalogFilter {
                    capture_date: Some("2025-08".to_owned()),
                    keyword: Some("city".to_owned()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(by_date.len(), 1);
        assert_eq!(by_date[0].file_name, "A.ARW");
    }

    #[test]
    fn people_crud_and_person_scope() {
        let db = CatalogDb::open_in_memory().unwrap();
        let folder = PathBuf::from("/shoots/wedding");
        let e1 = sample_entry(&folder, "P1.ARW");
        let e2 = sample_entry(&folder, "P2.ARW");
        let e3 = sample_entry(&folder, "P3.ARW");
        for e in [&e1, &e2, &e3] {
            db.upsert_entry(e).unwrap();
        }

        let alice_id = db.create_or_get_person("Alice").unwrap();
        // Case-insensitive idempotent lookup returns same ID.
        assert_eq!(db.create_or_get_person("alice").unwrap(), alice_id);
        let bob_id = db.create_or_get_person("Bob").unwrap();
        assert_ne!(alice_id, bob_id);

        assert_eq!(
            db.tag_person_on_photos(alice_id, &[e1.path.clone(), e2.path.clone()])
                .unwrap(),
            2
        );
        assert_eq!(
            db.tag_person_on_photos(bob_id, std::slice::from_ref(&e2.path))
                .unwrap(),
            1
        );

        let people = db.list_people().unwrap();
        assert_eq!(people.len(), 2);
        assert_eq!(people[0].name, "Alice");
        assert_eq!(people[0].photo_count, 2);
        assert_eq!(people[1].name, "Bob");
        assert_eq!(people[1].photo_count, 1);

        let alice_photos = db
            .query_scope(&CatalogScope::Person(alice_id), &CatalogFilter::default())
            .unwrap();
        assert_eq!(alice_photos.len(), 2);
        assert_eq!(
            db.people_for_photo(&e2.path).unwrap(),
            vec![alice_id, bob_id]
        );

        db.rename_person(alice_id, "Alice Smith").unwrap();
        assert_eq!(db.list_people().unwrap()[0].name, "Alice Smith");

        assert_eq!(
            db.untag_person_from_photos(alice_id, std::slice::from_ref(&e1.path))
                .unwrap(),
            1
        );
        assert_eq!(db.list_people().unwrap()[0].photo_count, 1);

        db.delete_person(bob_id).unwrap();
        assert_eq!(db.list_people().unwrap().len(), 1);
        assert!(
            db.query_scope(&CatalogScope::Person(bob_id), &CatalogFilter::default())
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn hierarchical_keyword_query_matches_ancestors_without_false_positives() {
        let db = CatalogDb::open_in_memory().unwrap();
        let folder = PathBuf::from("/shoots/alps");

        let mut e1 = sample_entry(&folder, "EXACT.ARW");
        e1.keywords = vec!["Europe".to_owned()];

        let mut e2 = sample_entry(&folder, "CHILD_GT.ARW");
        e2.keywords = vec!["Europe > Alps > Matterhorn".to_owned()];

        let mut e3 = sample_entry(&folder, "CHILD_SLASH.ARW");
        e3.keywords = vec!["Europe/Alps/Eiger".to_owned()];

        let mut e4 = sample_entry(&folder, "UNRELATED.ARW");
        e4.keywords = vec!["European".to_owned()];

        for e in [&e1, &e2, &e3, &e4] {
            db.upsert_entry(e).unwrap();
        }

        let europe = db
            .query_scope(
                &CatalogScope::AllPhotos,
                &CatalogFilter {
                    keyword: Some("Europe".to_owned()),
                    ..Default::default()
                },
            )
            .unwrap();
        let names: Vec<&str> = europe.iter().map(|e| e.file_name.as_str()).collect();
        assert_eq!(names, vec!["CHILD_GT.ARW", "CHILD_SLASH.ARW", "EXACT.ARW"]);

        let alps = db
            .query_scope(
                &CatalogScope::AllPhotos,
                &CatalogFilter {
                    keyword: Some("Europe > Alps".to_owned()),
                    ..Default::default()
                },
            )
            .unwrap();
        let alps_names: Vec<&str> = alps.iter().map(|e| e.file_name.as_str()).collect();
        assert_eq!(alps_names, vec!["CHILD_GT.ARW", "CHILD_SLASH.ARW"]);

        let matterhorn = db
            .query_scope(
                &CatalogScope::AllPhotos,
                &CatalogFilter {
                    keyword: Some("Europe / Alps / Matterhorn".to_owned()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(matterhorn.len(), 1);
        assert_eq!(matterhorn[0].file_name, "CHILD_GT.ARW");
    }

    #[test]
    fn publish_services_crud_hashing_and_status_evaluation() {
        let db = CatalogDb::open_in_memory().unwrap();
        let root = std::env::temp_dir().join(format!("rawr_pub_db_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let export_dir = root.join("client_delivery");
        let export_dir_v2 = root.join("client_delivery_final");
        std::fs::create_dir_all(&export_dir).unwrap();

        // Validation rejects empty names or target directories.
        assert!(db.create_publish_service("   ", &export_dir, "{}").is_err());
        assert!(
            db.create_publish_service("Portfolio", Path::new(""), "{}")
                .is_err()
        );

        let svc_id = db
            .create_publish_service("Client Delivery", &export_dir, r#"{"quality":92}"#)
            .unwrap();
        let listed = db.list_publish_services().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, svc_id);
        assert_eq!(listed[0].name, "Client Delivery");
        assert_eq!(listed[0].target_dir, export_dir);
        assert_eq!(listed[0].export_settings_json, r#"{"quality":92}"#);
        assert_eq!(listed[0].total_count, 0);
        assert_eq!(listed[0].pending_count, 0);

        // Update name, target_dir, and export settings.
        db.update_publish_service(svc_id, "Web Portfolio", &export_dir_v2, "")
            .unwrap();
        let fetched = db.get_publish_service(svc_id).unwrap().unwrap();
        assert_eq!(fetched.name, "Web Portfolio");
        assert_eq!(fetched.target_dir, export_dir_v2);
        assert_eq!(fetched.export_settings_json, "{}");

        // Add photos (INSERT OR IGNORE is idempotent).
        let folder = PathBuf::from("/shoots/publish");
        let e1 = sample_entry(&folder, "PUB_01.ARW");
        let e2 = sample_entry(&folder, "PUB_02.ARW");
        db.upsert_entry(&e1).unwrap();
        db.upsert_entry(&e2).unwrap();

        assert_eq!(
            db.add_photos_to_publish_service(svc_id, &[e1.path.clone(), e2.path.clone()])
                .unwrap(),
            2
        );
        assert_eq!(
            db.add_photos_to_publish_service(svc_id, std::slice::from_ref(&e1.path))
                .unwrap(),
            0
        );
        assert_eq!(
            db.publish_services_for_photo(&e1.path).unwrap(),
            vec![svc_id]
        );

        let rec = db.get_publish_service(svc_id).unwrap().unwrap();
        assert_eq!(rec.total_count, 2);
        assert_eq!(rec.pending_count, 2);

        // Recipe hashing is deterministic, 16-char lowercase hex, and changes on edit.
        let base_recipe = EditRecipe::default();
        let hash_a = compute_recipe_hash(&base_recipe);
        let hash_b = compute_recipe_hash(&base_recipe);
        assert_eq!(hash_a, hash_b);
        assert_eq!(hash_a.len(), 16);
        assert!(
            hash_a
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        );

        let mut edited_recipe = base_recipe.clone();
        edited_recipe.exposure = 1.25;
        let edited_hash = compute_recipe_hash(&edited_recipe);
        assert_ne!(hash_a, edited_hash);

        // Never published -> NewToPublish.
        let items = db.list_publish_items(svc_id).unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(
            evaluate_publish_item_status(&items[0], &hash_a),
            PublishItemStatus::NewToPublish
        );

        // Mark PUB_01 published with a real output file on disk -> UpToDate.
        let out_file = export_dir.join("PUB_01.jpg");
        std::fs::write(&out_file, b"jpeg-bytes").unwrap();
        db.mark_publish_item_published(svc_id, &e1.path, &hash_a, &out_file, 1_750_000_000)
            .unwrap();

        let rec_after = db.get_publish_service(svc_id).unwrap().unwrap();
        assert_eq!(rec_after.total_count, 2);
        assert_eq!(rec_after.pending_count, 1);

        let items_after = db.list_publish_items(svc_id).unwrap();
        let item1 = items_after
            .iter()
            .find(|i| i.photo_path == e1.path)
            .unwrap();
        assert_eq!(item1.published_mtime, 1_750_000_000);
        assert_eq!(
            item1.published_output_path.as_deref(),
            Some(out_file.as_path())
        );
        assert_eq!(
            evaluate_publish_item_status(item1, &hash_a),
            PublishItemStatus::UpToDate
        );

        // Current recipe differs -> ModifiedToRepublish.
        assert_eq!(
            evaluate_publish_item_status(item1, &edited_hash),
            PublishItemStatus::ModifiedToRepublish
        );

        // Output file removed from disk -> NewToPublish.
        std::fs::remove_file(&out_file).unwrap();
        assert_eq!(
            evaluate_publish_item_status(item1, &hash_a),
            PublishItemStatus::NewToPublish
        );

        // Remove one photo from service, then delete service.
        assert_eq!(
            db.remove_photos_from_publish_service(svc_id, std::slice::from_ref(&e2.path))
                .unwrap(),
            1
        );
        assert_eq!(db.list_publish_items(svc_id).unwrap().len(), 1);

        db.delete_publish_service(svc_id).unwrap();
        assert!(db.list_publish_services().unwrap().is_empty());
        assert!(db.list_publish_items(svc_id).unwrap().is_empty());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn publish_service_scope_and_photo_lifecycle_sync() {
        let db = CatalogDb::open_in_memory().unwrap();
        let folder = PathBuf::from("/shoots/gallery");
        let mut e1 = sample_entry(&folder, "G1.ARW");
        e1.camera_model = Some("Leica M11".to_owned());
        let mut e2 = sample_entry(&folder, "G2.ARW");
        e2.camera_model = Some("Sony A7RV".to_owned());
        let e3 = sample_entry(&folder, "G3.ARW");
        for e in [&e1, &e2, &e3] {
            db.upsert_entry(e).unwrap();
        }

        let svc_id = db
            .create_publish_service("Gallery", Path::new("/exports/gallery"), "{}")
            .unwrap();
        db.add_photos_to_publish_service(svc_id, &[e1.path.clone(), e2.path.clone()])
            .unwrap();
        db.mark_publish_item_published(
            svc_id,
            &e1.path,
            "0123456789abcdef",
            Path::new("/exports/gallery/G1.jpg"),
            1_700_000_123,
        )
        .unwrap();

        // Scope query & facets return only photos belonging to the publish service.
        let scoped = db
            .query_scope(
                &CatalogScope::PublishService(svc_id),
                &CatalogFilter::default(),
            )
            .unwrap();
        assert_eq!(scoped.len(), 2);
        let facets = db
            .query_facets(&CatalogScope::PublishService(svc_id))
            .unwrap();
        assert_eq!(facets.cameras, vec!["Leica M11", "Sony A7RV"]);

        // rename_photo_path updates publish_items and preserves publish metadata.
        let renamed_g1 = folder.join("G1_renamed.ARW");
        db.rename_photo_path(&e1.path, &renamed_g1).unwrap();
        let items = db.list_publish_items(svc_id).unwrap();
        let tracked = items
            .iter()
            .find(|i| i.photo_path == renamed_g1)
            .expect("renamed photo should remain tracked in publish_items");
        assert_eq!(tracked.published_recipe_hash, "0123456789abcdef");
        assert_eq!(
            tracked.published_output_path.as_deref(),
            Some(Path::new("/exports/gallery/G1.jpg"))
        );

        // rename_folder_prefix rewrites publish_items paths cleanly.
        let new_folder = PathBuf::from("/shoots/gallery_2026");
        db.rename_folder_prefix(&folder, &new_folder).unwrap();
        let moved_g1 = new_folder.join("G1_renamed.ARW");
        let moved_g2 = new_folder.join("G2.ARW");
        let scoped_after_dir_rename = db
            .query_scope(
                &CatalogScope::PublishService(svc_id),
                &CatalogFilter::default(),
            )
            .unwrap();
        let paths: Vec<PathBuf> = scoped_after_dir_rename
            .into_iter()
            .map(|e| e.path)
            .collect();
        assert_eq!(paths, vec![moved_g1.clone(), moved_g2.clone()]);

        // remove_photo cleans up publish_items.
        db.remove_photo(&moved_g1).unwrap();
        let remaining = db.list_publish_items(svc_id).unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].photo_path, moved_g2);

        // prune_folder_except cleans up pruned photos from publish_items.
        db.prune_folder_except(&new_folder, &[]).unwrap();
        assert!(db.list_publish_items(svc_id).unwrap().is_empty());
        assert!(
            db.query_scope(
                &CatalogScope::PublishService(svc_id),
                &CatalogFilter::default(),
            )
            .unwrap()
            .is_empty()
        );
    }

    #[test]
    fn upsert_entries_batch_inserts_and_updates_in_single_transaction() {
        let db = CatalogDb::open_in_memory().unwrap();
        let folder = PathBuf::from("/shoots/batch");

        // Empty batch is a clean no-op.
        db.upsert_entries_batch(&[]).unwrap();
        assert_eq!(db.count_all_photos().unwrap(), 0);

        let entries: Vec<CatalogEntry> = (0..25)
            .map(|i| {
                let mut e = sample_entry(&folder, &format!("BATCH_{i:03}.ARW"));
                e.rating = (i % 6) as u8;
                e.iso = Some(100 * (i as u32 + 1));
                e
            })
            .collect();

        db.upsert_entries_batch(&entries).unwrap();
        assert_eq!(db.count_all_photos().unwrap(), 25);

        // Second batch updates existing rows in place without duplicating.
        let mut updated = entries[0].clone();
        updated.rating = 5;
        updated.is_edited = true;
        db.upsert_entries_batch(&[updated]).unwrap();
        assert_eq!(db.count_all_photos().unwrap(), 25);

        let queried = db.query_folder(&folder, &CatalogFilter::default()).unwrap();
        let first = queried
            .iter()
            .find(|e| e.file_name == "BATCH_000.ARW")
            .unwrap();
        assert_eq!(first.rating, 5);
        assert!(first.is_edited);
    }

    #[test]
    fn query_facets_handles_utf8_multibyte_capture_date_without_panic() {
        let db = CatalogDb::open_in_memory().unwrap();
        let folder = PathBuf::from("/shoots/utf8");

        // Byte index 10 falls right inside a multi-byte UTF-8 character (`月` = 3 bytes at 9..12).
        let mut e1 = sample_entry(&folder, "UTF8_1.ARW");
        e1.capture_date = Some("2025年08月14日 10:30:00".to_owned());

        let mut e2 = sample_entry(&folder, "UTF8_2.ARW");
        e2.capture_date = Some("2025-08-14T12:00:00Z".to_owned());

        db.upsert_entries_batch(&[e1, e2]).unwrap();

        let facets = db.query_facets(&CatalogScope::Folder(folder)).unwrap();
        assert_eq!(facets.dates, vec!["2025-08-14", "2025年08月14"]);
    }

    #[cfg(any(target_os = "windows", target_os = "macos"))]
    #[test]
    fn case_normalized_prune_and_replace_path_prefix() {
        let db = CatalogDb::open_in_memory().unwrap();
        let (
            folder,
            lower_existing_path,
            src_path,
            old_prefix,
            new_prefix,
            expected_replaced,
            trailing_folder,
        ) = if cfg!(target_os = "windows") {
            (
                PathBuf::from(r"C:\Shoots\CaseTest"),
                PathBuf::from("c:/shoots/casetest/img_001.arw"),
                r"C:\Shoots\CaseTest\Sub\IMG_001.ARW",
                Path::new("c:/shoots/casetest"),
                Path::new(r"D:\Archive\CaseTest"),
                PathBuf::from(r"D:\Archive\CaseTest\Sub\IMG_001.ARW"),
                Path::new("c:/shoots/casetest/"),
            )
        } else {
            (
                PathBuf::from("/Shoots/CaseTest"),
                PathBuf::from("/shoots/casetest/img_001.arw"),
                "/Shoots/CaseTest/Sub/IMG_001.ARW",
                Path::new("/shoots/casetest"),
                Path::new("/Archive/CaseTest"),
                PathBuf::from("/Archive/CaseTest/Sub/IMG_001.ARW"),
                Path::new("/shoots/casetest/"),
            )
        };

        let e1 = sample_entry(&folder, "IMG_001.ARW");
        db.upsert_entry(&e1).unwrap();

        // Different folder/drive casing must NOT accidentally prune the photo.
        let lower_existing = vec![lower_existing_path];
        db.prune_folder_except(&folder, &lower_existing).unwrap();
        assert_eq!(db.count_all_photos().unwrap(), 1);

        // Case-insensitive prefix replacement works across casing (and Windows separator) differences.
        let replaced = replace_path_prefix(src_path, old_prefix, new_prefix).unwrap();
        assert_eq!(replaced, expected_replaced);

        // Trailing separator + case/separator differences match consistently in Folder queries,
        // list_folder_paths, load_folder_exif_cache, and prune_folder_except.
        let queried = db
            .query_folder(trailing_folder, &CatalogFilter::default())
            .unwrap();
        assert_eq!(queried.len(), 1);
        assert_eq!(db.list_folder_paths(trailing_folder).unwrap().len(), 1);
        assert_eq!(
            db.load_folder_exif_cache(trailing_folder, false)
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn escape_sql_glob_and_case_sensitive_glob_matching() {
        assert_eq!(escape_sql_glob("/photos/trip"), "/photos/trip");
        assert_eq!(
            escape_sql_glob("/photos/shoot[1]?*"),
            "/photos/shoot[[]1][?][*]"
        );

        let db = CatalogDb::open_in_memory().unwrap();
        let lower_sub = PathBuf::from("/photos/trip/day1");
        let upper_sub = PathBuf::from("/photos/Trip/day1");
        let glob_sub = PathBuf::from("/photos/shoot[1]?*/sub");
        db.upsert_entry(&sample_entry(&lower_sub, "A.ARW")).unwrap();
        db.upsert_entry(&sample_entry(&upper_sub, "B.ARW")).unwrap();
        db.upsert_entry(&sample_entry(&glob_sub, "C.ARW")).unwrap();

        // Direct SQLite GLOB check verifying case sensitivity and metacharacter escaping.
        let pat_lower = format!("{}/*", escape_sql_glob("/photos/trip"));
        let matched_lower: Vec<String> = db
            .conn
            .prepare("SELECT file_name FROM photos WHERE folder GLOB ?1")
            .unwrap()
            .query_map(params![pat_lower], |r| r.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(matched_lower, vec!["A.ARW"]);

        let pat_meta = format!("{}/*", escape_sql_glob("/photos/shoot[1]?*"));
        let matched_meta: Vec<String> = db
            .conn
            .prepare("SELECT file_name FROM photos WHERE folder GLOB ?1")
            .unwrap()
            .query_map(params![pat_meta], |r| r.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(matched_meta, vec!["C.ARW"]);

        #[cfg(not(any(target_os = "windows", target_os = "macos")))]
        {
            let res = db
                .query_scope(
                    &CatalogScope::FolderRecursive(PathBuf::from("/photos/trip/")),
                    &CatalogFilter::default(),
                )
                .unwrap();
            assert_eq!(res.len(), 1);
            assert_eq!(res[0].file_name, "A.ARW");
        }
    }

    #[test]
    fn prune_folder_recursive_except_removes_deleted_subdirectories_in_one_tx() {
        let db = CatalogDb::open_in_memory().unwrap();
        let root = PathBuf::from("/shoots/festival");
        let day1 = root.join("day1");
        let deleted_sub = root.join("deleted_day2");
        let unrelated = PathBuf::from("/shoots/festival_other");

        let e_root = sample_entry(&root, "ROOT.ARW");
        let e_day1 = sample_entry(&day1, "D1.ARW");
        let e_del = sample_entry(&deleted_sub, "GHOST.ARW");
        let e_other = sample_entry(&unrelated, "OTHER.ARW");
        for e in [&e_root, &e_day1, &e_del, &e_other] {
            db.upsert_entry(e).unwrap();
        }
        let album = db.create_album("Festival").unwrap();
        db.add_photos_to_album(album, &[e_day1.path.clone(), e_del.path.clone()])
            .unwrap();

        let keep: HashSet<PathBuf> = [e_root.path.clone(), e_day1.path.clone()]
            .into_iter()
            .collect();
        let removed = db.prune_folder_recursive_except(&root, &keep).unwrap();
        assert_eq!(removed, 1);

        // Deleted subdir ghost row removed from both photos and collection_items,
        // while surviving subdir and sibling prefix `/shoots/festival_other` remain intact.
        assert_eq!(db.count_all_photos().unwrap(), 3);
        let in_album = db
            .query_scope(&CatalogScope::Album(album), &CatalogFilter::default())
            .unwrap();
        assert_eq!(in_album.len(), 1);
        assert_eq!(in_album[0].file_name, "D1.ARW");
    }

    #[test]
    fn rename_paths_batch_supports_cyclic_two_phase_swap_in_single_transaction() {
        let db = CatalogDb::open_in_memory().unwrap();
        let folder = PathBuf::from("/shoots/swap");
        let mut e1 = sample_entry(&folder, "A.ARW");
        e1.rating = 5;
        let mut e2 = sample_entry(&folder, "B.ARW");
        e2.rating = 2;
        db.upsert_entries_batch(&[e1.clone(), e2.clone()]).unwrap();

        let album = db.create_album("SwapAlbum").unwrap();
        db.add_photos_to_album(album, &[e1.path.clone()]).unwrap();

        let pairs = vec![
            (e1.path.clone(), e2.path.clone()),
            (e2.path.clone(), e1.path.clone()),
        ];
        db.rename_paths_batch(&pairs, true).unwrap();

        let entries = db.query_folder(&folder, &CatalogFilter::default()).unwrap();
        assert_eq!(entries.len(), 2);
        let a_now = entries.iter().find(|e| e.file_name == "A.ARW").unwrap();
        let b_now = entries.iter().find(|e| e.file_name == "B.ARW").unwrap();
        assert_eq!(a_now.rating, 2);
        assert_eq!(b_now.rating, 5);
        assert_eq!(db.albums_for_photo(&e2.path).unwrap(), vec![album]);
        assert!(db.albums_for_photo(&e1.path).unwrap().is_empty());
    }
}
