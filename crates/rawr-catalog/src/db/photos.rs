//! Photo index persistence, EXIF cache preloading, curation updates, pruning, atomic folder
//! synchronization, and path/folder rename transactions.

use super::queries::{
    encode_keywords, normalize_path_key, normalize_path_str, push_folder_exact_clause,
    push_folder_recursive_clause, push_path_prefix_clause, replace_path_prefix,
};
use super::{CachedFolderExif, CatalogDb, CatalogEntry, CatalogScope, DbError};
use rawr_core::PhotoCuration;
use rawr_platform::ai_cache::canonicalize_media_identity;
use rusqlite::{Transaction, TransactionBehavior, params, params_from_iter};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

fn bump_photos_write_gen_tx(tx: &Transaction<'_>) -> Result<(), DbError> {
    tx.execute(
        "UPDATE catalog_meta SET value = value + 1 WHERE key = 'photos_write_gen'",
        [],
    )?;
    Ok(())
}

fn path_is_under_excluded_prefix(norm_path: &str, excluded_norm_prefixes: &[String]) -> bool {
    excluded_norm_prefixes.iter().any(|prefix| {
        norm_path == prefix
            || (norm_path.starts_with(prefix.as_str())
                && norm_path.as_bytes().get(prefix.len()) == Some(&b'/'))
    })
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

impl CatalogDb {
    /// Returns the monotonic catalog photo-write generation stored in SQLite (`catalog_meta`),
    /// shared across all connections/threads to detect overlapping imports or renames during
    /// out-of-transaction filesystem scans.
    pub(crate) fn current_photos_write_generation(&self) -> Result<i64, DbError> {
        let write_gen: i64 = self.conn.query_row(
            "SELECT value FROM catalog_meta WHERE key = 'photos_write_gen'",
            [],
            |row| row.get(0),
        )?;
        Ok(write_gen)
    }

    /// Explicitly increments `photos_write_gen` inside an `IMMEDIATE` transaction before
    /// multi-phase filesystem relocations begin so any concurrent scan snapshot immediately
    /// becomes stale.
    pub(crate) fn bump_photos_write_generation(&self) -> Result<(), DbError> {
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        bump_photos_write_gen_tx(&tx)?;
        tx.commit()?;
        Ok(())
    }

    /// Resolves each requested source path to its exact stored SQLite `photos.path` key
    /// BEFORE filesystem mutation, matching across exact text, normalized path keys, and
    /// canonical filesystem identity (covering relative vs absolute, case/separator aliases,
    /// and symlinked parent aliases).
    ///
    /// Fails preflight if multiple SQLite rows alias the same physical file or if two
    /// distinct requested source paths resolve to the same catalog row.
    pub(crate) fn resolve_indexed_paths(
        &self,
        paths: &[PathBuf],
    ) -> Result<HashMap<PathBuf, Option<String>>, DbError> {
        let mut out = HashMap::with_capacity(paths.len());
        let mut claimed_rows = HashMap::<String, PathBuf>::new();
        let mut by_name_stmt = self
            .conn
            .prepare_cached("SELECT path FROM photos WHERE file_name = ?1 COLLATE NOCASE")?;

        for path in paths {
            let target_canon = canonicalize_media_identity(path);
            let target_norm = normalize_path_key(path);
            let mut matches = Vec::<String>::new();
            let mut seen_stored = HashSet::<String>::new();

            if let Some(name) = path.file_name().map(|n| n.to_string_lossy()) {
                let rows = by_name_stmt
                    .query_map(params![name.as_ref()], |row| row.get::<_, String>(0))?;
                for row_res in rows {
                    let stored = row_res?;
                    if !seen_stored.insert(stored.clone()) {
                        continue;
                    }
                    let stored_path = Path::new(&stored);
                    if stored == path.to_string_lossy().as_ref()
                        || normalize_path_str(&stored) == target_norm
                        || canonicalize_media_identity(stored_path) == target_canon
                    {
                        matches.push(stored);
                    }
                }
            }

            if matches.len() > 1 {
                return Err(DbError::InvalidArgument(format!(
                    "Multiple catalog rows alias the same file '{}': {}",
                    path.display(),
                    matches.join(", ")
                )));
            }
            let resolved = matches.into_iter().next();
            if let Some(ref stored_key) = resolved
                && let Some(prev) = claimed_rows.insert(stored_key.clone(), path.clone())
                && prev != *path
            {
                return Err(DbError::InvalidArgument(format!(
                    "Duplicate relocation sources '{}' and '{}' refer to the same indexed photo '{}'",
                    prev.display(),
                    path.display(),
                    stored_key
                )));
            }
            out.insert(path.clone(), resolved);
        }
        Ok(out)
    }

    /// Checks whether any destination path in `dests` collides with an existing SQLite
    /// `photos` row (including offline photos missing on disk and path aliases) outside
    /// `vacated_stored_keys`.
    pub(crate) fn find_indexed_destination_conflict(
        &self,
        dests: &[PathBuf],
        vacated_stored_keys: &HashSet<String>,
    ) -> Result<Option<(PathBuf, String)>, DbError> {
        let mut by_name_stmt = self
            .conn
            .prepare_cached("SELECT path FROM photos WHERE file_name = ?1 COLLATE NOCASE")?;
        for dst in dests {
            let dst_norm = normalize_path_key(dst);
            let dst_canon_norm = normalize_path_key(&canonicalize_media_identity(dst));
            if let Some(name) = dst.file_name().map(|n| n.to_string_lossy()) {
                let rows = by_name_stmt
                    .query_map(params![name.as_ref()], |row| row.get::<_, String>(0))?;
                for row_res in rows {
                    let stored = row_res?;
                    if vacated_stored_keys.contains(&stored) {
                        continue;
                    }
                    let stored_canon_norm =
                        normalize_path_key(&canonicalize_media_identity(Path::new(&stored)));
                    if stored == dst.to_string_lossy().as_ref()
                        || normalize_path_str(&stored) == dst_norm
                        || stored_canon_norm == dst_canon_norm
                    {
                        return Ok(Some((dst.clone(), stored)));
                    }
                }
            }
        }
        Ok(None)
    }

    /// Resolves all indexed catalog rows residing beneath `old_dir` (including rows stored
    /// via case, separator, relative, or parent-symlink aliases), returning exact stored
    /// `(stored_path, canonical_path)` pairs.
    pub(crate) fn list_folder_paths_canonical_under(
        &self,
        old_dir: &Path,
    ) -> Result<Vec<(String, PathBuf)>, DbError> {
        let dir_canon_norm = normalize_path_key(&canonicalize_media_identity(old_dir));
        let dir_norm_path = Path::new(&dir_canon_norm);
        let mut stmt = self.conn.prepare_cached("SELECT path FROM photos")?;
        let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
        let mut out = Vec::new();
        for row_res in rows {
            let stored = row_res?;
            let canon = canonicalize_media_identity(Path::new(&stored));
            let canon_norm = normalize_path_key(&canon);
            if Path::new(&canon_norm).starts_with(dir_norm_path) && canon_norm != dir_canon_norm {
                out.push((stored, canon));
            }
        }
        Ok(out)
    }

    /// Normalized canonical keys of indexed catalog rows beneath `dir` outside
    /// `vacated_stored_keys`, so ingest collision planning auto-suffixes around offline rows.
    pub(crate) fn indexed_dest_keys_under(
        &self,
        dir: &Path,
        vacated_stored_keys: &HashSet<String>,
    ) -> Result<HashSet<String>, DbError> {
        Ok(self
            .list_folder_paths_canonical_under(dir)?
            .into_iter()
            .filter(|(stored, _)| !vacated_stored_keys.contains(stored))
            .map(|(_, canon)| normalize_path_key(&canon))
            .collect())
    }

    pub fn upsert_entry(&self, entry: &CatalogEntry) -> Result<(), DbError> {
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        {
            let mut stmt = tx.prepare_cached(UPSERT_PHOTO_SQL)?;
            execute_upsert_stmt(&mut stmt, entry, None)?;
        }
        bump_photos_write_gen_tx(&tx)?;
        tx.commit()?;
        Ok(())
    }

    /// Upserts a slice of catalog entries in a single WAL transaction using a cached
    /// prepared statement, avoiding per-row fsync/commit overhead during bulk scans.
    pub fn upsert_entries_batch(&self, entries: &[CatalogEntry]) -> Result<(), DbError> {
        if entries.is_empty() {
            return Ok(());
        }
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        {
            let mut stmt = tx.prepare_cached(UPSERT_PHOTO_SQL)?;
            for entry in entries {
                execute_upsert_stmt(&mut stmt, entry, None)?;
            }
        }
        bump_photos_write_gen_tx(&tx)?;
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
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        {
            let mut stmt = tx.prepare_cached(UPSERT_PHOTO_SQL)?;
            for (entry, mtime_ns) in entries {
                execute_upsert_stmt(&mut stmt, entry, Some(*mtime_ns))?;
            }
        }
        bump_photos_write_gen_tx(&tx)?;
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

        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        tx.execute(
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
        bump_photos_write_gen_tx(&tx)?;
        tx.commit()?;
        Ok(())
    }

    pub fn set_quick_collection(&self, path: &Path, in_quick: bool) -> Result<(), DbError> {
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        tx.execute(
            "UPDATE photos SET in_quick_collection = ?1 WHERE path = ?2",
            params![i64::from(in_quick), path.to_string_lossy().as_ref()],
        )?;
        bump_photos_write_gen_tx(&tx)?;
        tx.commit()?;
        Ok(())
    }

    pub fn clear_quick_collection(&self) -> Result<(), DbError> {
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        tx.execute(
            "UPDATE photos SET in_quick_collection = 0 WHERE in_quick_collection != 0",
            [],
        )?;
        bump_photos_write_gen_tx(&tx)?;
        tx.commit()?;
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
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        tx.execute(
            "UPDATE photos SET has_smart_preview = ?1 WHERE path = ?2",
            params![
                i64::from(has_smart_preview),
                path.to_string_lossy().as_ref()
            ],
        )?;
        bump_photos_write_gen_tx(&tx)?;
        tx.commit()?;
        Ok(())
    }

    pub fn remove_photo(&self, path: &Path) -> Result<(), DbError> {
        let path_str = path.to_string_lossy();
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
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
        bump_photos_write_gen_tx(&tx)?;
        tx.commit()?;
        Ok(())
    }

    pub fn list_folder_paths_recursive(&self, folder: &Path) -> Result<Vec<PathBuf>, DbError> {
        let mut clauses = Vec::new();
        let mut values = Vec::new();
        push_folder_recursive_clause("folder", folder, &mut clauses, &mut values);
        let sql = format!("SELECT path FROM photos WHERE {}", clauses.join(" AND "));
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt
            .query_map(params_from_iter(values.iter()), |row| {
                row.get::<_, String>(0).map(PathBuf::from)
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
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

    /// Upserts scanned entries and prunes missing paths for `folder` (flat or recursive)
    /// inside a **single** `BEGIN IMMEDIATE` SQLite transaction so index state never observes
    /// a partial sync.
    ///
    /// Safety guarantees:
    /// - Any catalog path residing under `excluded_prefixes` (skipped hidden directories or
    ///   symlinked directories) is never pruned.
    /// - When `expected_generation` is `Some(gen)` and another writer modified `photos` while
    ///   this scan was enumerating disk (`live_gen != gen`), newly discovered entries are still
    ///   upserted while pruning is skipped so a stale scan can never delete concurrently
    ///   imported or renamed photos.
    pub(crate) fn sync_folder_entries_and_prune(
        &self,
        folder: &Path,
        recursive: bool,
        entries: &[(CatalogEntry, u32)],
        keep_paths: &HashSet<PathBuf>,
        excluded_prefixes: &[PathBuf],
        expected_generation: Option<i64>,
    ) -> Result<usize, DbError> {
        let mut clauses = Vec::new();
        let mut values = Vec::new();
        if recursive {
            push_folder_recursive_clause("folder", folder, &mut clauses, &mut values);
        } else {
            push_folder_exact_clause("folder", folder, &mut clauses, &mut values);
        }
        let select_sql = format!("SELECT path FROM photos WHERE {}", clauses.join(" AND "));

        let keep_keys: HashSet<String> = keep_paths.iter().map(|p| normalize_path_key(p)).collect();
        let excluded_keys: Vec<String> = excluded_prefixes
            .iter()
            .map(|p| normalize_path_key(p))
            .collect();

        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        {
            let live_gen: i64 = tx.query_row(
                "SELECT value FROM catalog_meta WHERE key = 'photos_write_gen'",
                [],
                |row| row.get(0),
            )?;

            // Reject stale scan snapshots BEFORE mutating any row so an overlapping
            // import, curation edit, deletion, or rename cannot be overwritten or resurrected.
            let is_fresh = expected_generation.is_none_or(|expected| live_gen == expected);
            if !is_fresh {
                return Err(DbError::StaleScan);
            }

            if !entries.is_empty() {
                let mut upsert_stmt = tx.prepare_cached(UPSERT_PHOTO_SQL)?;
                for (entry, mtime_ns) in entries {
                    execute_upsert_stmt(&mut upsert_stmt, entry, Some(*mtime_ns))?;
                }
            }

            let existing_rows: Vec<String> = {
                let mut select_stmt = tx.prepare(&select_sql)?;
                select_stmt
                    .query_map(params_from_iter(values.iter()), |row| row.get(0))?
                    .collect::<Result<Vec<_>, _>>()?
            };

            let to_remove: Vec<String> = existing_rows
                .into_iter()
                .filter(|p| {
                    let norm = normalize_path_str(p);
                    !keep_keys.contains(&norm)
                        && !path_is_under_excluded_prefix(&norm, &excluded_keys)
                })
                .collect();
            let removed = to_remove.len();
            if removed > 0 {
                let mut del_col =
                    tx.prepare_cached("DELETE FROM collection_items WHERE photo_path = ?1")?;
                let mut del_ppl =
                    tx.prepare_cached("DELETE FROM photo_people WHERE photo_path = ?1")?;
                let mut del_pub =
                    tx.prepare_cached("DELETE FROM publish_items WHERE photo_path = ?1")?;
                let mut del_photo = tx.prepare_cached("DELETE FROM photos WHERE path = ?1")?;
                for p in &to_remove {
                    del_col.execute(params![p])?;
                    del_ppl.execute(params![p])?;
                    del_pub.execute(params![p])?;
                    del_photo.execute(params![p])?;
                }
            }
            if !entries.is_empty() || removed > 0 {
                bump_photos_write_gen_tx(&tx)?;
            }
            tx.commit()?;
            Ok(removed)
        }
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
        if !paths.is_empty() {
            bump_photos_write_gen_tx(&tx)?;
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
        let keyed: Vec<(String, PathBuf)> = pairs
            .iter()
            .map(|(old_p, new_p)| (old_p.to_string_lossy().into_owned(), new_p.clone()))
            .collect();
        self.rename_paths_batch_keyed_verified(&keyed, two_phase, None)
    }

    /// Like [`rename_paths_batch`], operating on exact stored SQLite `old_key` strings and
    /// verifying inside an `IMMEDIATE` transaction that every path in `expected_indexed`
    /// still exists and updates exactly 1 `photos` row (returning [`DbError::StaleScan`] if
    /// any expected row vanished concurrently).
    pub(crate) fn rename_paths_batch_keyed_verified(
        &self,
        pairs: &[(String, PathBuf)],
        two_phase: bool,
        expected_indexed: Option<&HashSet<String>>,
    ) -> Result<(), DbError> {
        let changing: Vec<(&str, &Path)> = pairs
            .iter()
            .filter(|(old_key, new_p)| old_key.as_str() != new_p.to_string_lossy().as_ref())
            .map(|(old_key, new_p)| (old_key.as_str(), new_p.as_path()))
            .collect();
        if changing.is_empty() {
            return Ok(());
        }

        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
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
                let mut staged: Vec<(String, &Path, bool)> = Vec::with_capacity(changing.len());
                for (idx, &(old_str, new_path)) in changing.iter().enumerate() {
                    let must_exist = expected_indexed.is_some_and(|set| set.contains(old_str));
                    let stage_str = format!("{old_str}.__rawr_db_stage_{pid}_{idx}__");
                    let old_path = Path::new(old_str);
                    let old_folder = old_path
                        .parent()
                        .map(|p| p.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    let old_file_name = old_path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    let updated = upd_photo.execute(params![
                        &stage_str,
                        &old_folder,
                        &old_file_name,
                        old_str
                    ])?;
                    if must_exist && updated != 1 {
                        return Err(DbError::StaleScan);
                    }
                    upd_col.execute(params![&stage_str, old_str])?;
                    upd_ppl.execute(params![&stage_str, old_str])?;
                    upd_pub.execute(params![&stage_str, old_str])?;
                    staged.push((stage_str, new_path, must_exist));
                }
                for (stage_str, new_path, must_exist) in staged {
                    let new_str = new_path.to_string_lossy();
                    let new_folder = new_path
                        .parent()
                        .map(|p| p.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    let new_file_name = new_path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    let updated = upd_photo.execute(params![
                        new_str.as_ref(),
                        &new_folder,
                        &new_file_name,
                        &stage_str
                    ])?;
                    if must_exist && updated != 1 {
                        return Err(DbError::StaleScan);
                    }
                    upd_col.execute(params![new_str.as_ref(), &stage_str])?;
                    upd_ppl.execute(params![new_str.as_ref(), &stage_str])?;
                    upd_pub.execute(params![new_str.as_ref(), &stage_str])?;
                }
            } else {
                for &(old_str, new_path) in &changing {
                    let must_exist = expected_indexed.is_some_and(|set| set.contains(old_str));
                    let new_str = new_path.to_string_lossy();
                    let new_folder = new_path
                        .parent()
                        .map(|p| p.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    let new_file_name = new_path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    let updated = upd_photo.execute(params![
                        new_str.as_ref(),
                        &new_folder,
                        &new_file_name,
                        old_str
                    ])?;
                    if must_exist && updated != 1 {
                        return Err(DbError::StaleScan);
                    }
                    upd_col.execute(params![new_str.as_ref(), old_str])?;
                    upd_ppl.execute(params![new_str.as_ref(), old_str])?;
                    upd_pub.execute(params![new_str.as_ref(), old_str])?;
                }
            }
        }
        bump_photos_write_gen_tx(&tx)?;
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
        self.rename_folder_prefix_verified(old_dir, new_dir, None)
    }

    /// Like [`rename_folder_prefix`], verifying inside an `IMMEDIATE` transaction that every
    /// expected indexed path under `old_dir` is still present and updated.
    pub(crate) fn rename_folder_prefix_verified(
        &self,
        old_dir: &Path,
        new_dir: &Path,
        expected_indexed: Option<&HashSet<String>>,
    ) -> Result<Vec<(PathBuf, PathBuf)>, DbError> {
        let mut photo_clauses = Vec::new();
        let mut photo_values = Vec::new();
        push_folder_recursive_clause("folder", old_dir, &mut photo_clauses, &mut photo_values);

        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;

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

        if let Some(expected) = expected_indexed {
            let live_set: HashSet<&str> = affected_photos.iter().map(|(p, _)| p.as_str()).collect();
            if expected.iter().any(|p| !live_set.contains(p.as_str())) {
                return Err(DbError::StaleScan);
            }
        }

        let mut renamed_pairs = Vec::with_capacity(affected_photos.len());
        for (old_path_s, old_folder_s) in affected_photos {
            let Some(new_path) = replace_path_prefix(&old_path_s, old_dir, new_dir) else {
                return Err(DbError::InvalidArgument(format!(
                    "Indexed path '{old_path_s}' could not be remapped from '{}' to '{}'",
                    old_dir.display(),
                    new_dir.display()
                )));
            };
            let new_folder = replace_path_prefix(&old_folder_s, old_dir, new_dir)
                .unwrap_or_else(|| new_dir.to_path_buf());
            let new_path_s = new_path.to_string_lossy().into_owned();
            let new_folder_s = new_folder.to_string_lossy().into_owned();

            let updated = tx.execute(
                "UPDATE photos SET path = ?1, folder = ?2 WHERE path = ?3",
                params![new_path_s, new_folder_s, old_path_s],
            )?;
            if updated != 1 {
                return Err(DbError::StaleScan);
            }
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

        bump_photos_write_gen_tx(&tx)?;
        tx.commit()?;
        Ok(renamed_pairs)
    }

    pub fn count_all_photos(&self) -> Result<usize, DbError> {
        let count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM photos", [], |row| row.get(0))?;
        Ok(count.max(0) as usize)
    }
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

fn clean_optional_text(text: Option<&str>) -> Option<String> {
    text.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}
