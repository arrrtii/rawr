//! Publish Services (Hard Drive / Tracked Export Folder) types, recipe hashing, status
//! evaluation, and SQLite CRUD operations.

use super::{CatalogDb, DbError};
use crate::sidecar::load_sidecar;
use rawr_core::{EditRecipe, SidecarDocument};
use rusqlite::{OptionalExtension, params};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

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
    pub output_sha256: Option<[u8; 32]>,
    /// Monotonic membership generation assigned when the photo was added to this service,
    /// preventing late completions from stamping a removed-and-readded membership.
    pub item_generation: i64,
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

/// Deterministically hashes every output-affecting input for a Publish Service item:
/// the active develop [`EditRecipe`], the active [`rawr_core::AiEnhanceRecord`] toggles/cache
/// references, the service's target output directory, and `export_settings_json`.
pub fn compute_publish_render_hash(
    sidecar: &SidecarDocument,
    target_dir: &Path,
    export_settings_json: &str,
) -> String {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    let mut hash = FNV_OFFSET_BASIS;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        hash ^= 0xFF;
        hash = hash.wrapping_mul(FNV_PRIME);
    };

    let norm_target = target_dir.to_string_lossy().replace('\\', "/");
    let norm_target = norm_target.trim_end_matches('/');

    feed(b"v3");
    feed(
        serde_json::to_string(sidecar.active_recipe())
            .unwrap_or_default()
            .as_bytes(),
    );
    feed(
        serde_json::to_string(&sidecar.ai_enhance)
            .unwrap_or_default()
            .as_bytes(),
    );
    feed(norm_target.as_bytes());
    feed(export_settings_json.trim().as_bytes());
    format!("{hash:016x}")
}

/// Evaluates whether a publish item is new, modified since last publish, or up to date.
pub fn evaluate_publish_item_status(
    item: &PublishItemRecord,
    current_recipe_hash: &str,
) -> PublishItemStatus {
    let never = AtomicBool::new(false);
    evaluate_publish_item_status_cancellable(item, current_recipe_hash, &never)
        .unwrap_or(PublishItemStatus::NewToPublish)
}

/// Cancellable variant of [`evaluate_publish_item_status`] that threads `cancel` through the
/// SHA-256 read loop, returning `None` when cancelled (never conflating cancellation with
/// missing or modified outputs).
pub fn evaluate_publish_item_status_cancellable(
    item: &PublishItemRecord,
    current_recipe_hash: &str,
    cancel: &AtomicBool,
) -> Option<PublishItemStatus> {
    if cancel.load(Ordering::Acquire) {
        return None;
    }
    if item.published_recipe_hash.is_empty() {
        return Some(PublishItemStatus::NewToPublish);
    }
    let Some(output_path) = item.published_output_path.as_deref() else {
        return Some(PublishItemStatus::NewToPublish);
    };
    let Some(expected_hash) = item.output_sha256 else {
        return Some(PublishItemStatus::NewToPublish);
    };
    let disk_hash = match rawr_platform::file_sha256_cancellable(output_path, cancel) {
        Ok(Some(digest)) => Some(digest),
        Ok(None) => return None,
        Err(_) => None,
    };
    if disk_hash != Some(expected_hash) {
        Some(PublishItemStatus::NewToPublish)
    } else if item.published_recipe_hash != current_recipe_hash {
        Some(PublishItemStatus::ModifiedToRepublish)
    } else {
        Some(PublishItemStatus::UpToDate)
    }
}

impl CatalogDb {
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

        let tx = self.conn.unchecked_transaction()?;
        tx.execute(
            "UPDATE publish_services
             SET name = ?1, target_dir = ?2, export_settings_json = ?3
             WHERE id = ?4",
            params![trimmed, target_str.as_ref(), settings, id],
        )?;
        // Bump membership generations for all items in this service so any in-flight
        // publish worker using stale target_dir/settings cannot acknowledge old outputs.
        tx.execute(
            "UPDATE catalog_meta SET value = value + 1 WHERE key = 'publish_item_gen'",
            [],
        )?;
        let next_gen: i64 = tx.query_row(
            "SELECT value FROM catalog_meta WHERE key = 'publish_item_gen'",
            [],
            |row| row.get(0),
        )?;
        tx.execute(
            "UPDATE publish_items SET item_generation = ?1 WHERE service_id = ?2",
            params![next_gen, id],
        )?;
        tx.commit()?;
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
        let never = AtomicBool::new(false);
        Ok(self
            .count_publish_service_pending_cancellable(service_id, &never)?
            .unwrap_or(0))
    }

    /// Cancellable variant of [`Self::count_publish_service_pending_with_sidecars`], returning
    /// `Ok(None)` when cancelled mid-scan or mid-hash.
    pub fn count_publish_service_pending_cancellable(
        &self,
        service_id: i64,
        cancel: &AtomicBool,
    ) -> Result<Option<usize>, DbError> {
        if cancel.load(Ordering::Acquire) {
            return Ok(None);
        }
        let (target_dir, settings_json) = self
            .get_publish_service(service_id)?
            .map(|s| (s.target_dir, s.export_settings_json))
            .unwrap_or_else(|| (PathBuf::new(), "{}".to_owned()));
        let items = self.list_publish_items(service_id)?;
        let mut pending = 0usize;
        for item in &items {
            if cancel.load(Ordering::Acquire) {
                return Ok(None);
            }
            let sidecar = load_sidecar(&item.photo_path);
            let current_hash = compute_publish_render_hash(&sidecar, &target_dir, &settings_json);
            let Some(status) =
                evaluate_publish_item_status_cancellable(item, &current_hash, cancel)
            else {
                return Ok(None);
            };
            if status != PublishItemStatus::UpToDate {
                pending += 1;
            }
        }
        Ok(Some(pending))
    }

    pub fn add_photos_to_publish_service(
        &self,
        service_id: i64,
        paths: &[PathBuf],
    ) -> Result<usize, DbError> {
        let tx = self.conn.unchecked_transaction()?;
        let mut added = 0usize;
        {
            let mut bump_gen = tx.prepare(
                "UPDATE catalog_meta SET value = value + 1 WHERE key = 'publish_item_gen'",
            )?;
            let mut read_gen =
                tx.prepare("SELECT value FROM catalog_meta WHERE key = 'publish_item_gen'")?;
            let mut stmt = tx.prepare(
                "INSERT OR IGNORE INTO publish_items (
                     service_id, photo_path, published_mtime, published_recipe_hash,
                     published_output_path, item_generation
                 ) VALUES (?1, ?2, 0, '', NULL, ?3)",
            )?;
            for path in paths {
                bump_gen.execute([])?;
                let item_gen: i64 = read_gen.query_row([], |row| row.get(0))?;
                added += stmt.execute(params![
                    service_id,
                    path.to_string_lossy().as_ref(),
                    item_gen
                ])?;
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
            "SELECT service_id, photo_path, published_mtime, published_recipe_hash,
                    published_output_path, item_generation, output_sha256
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
                item_generation: row.get(5)?,
                output_sha256: row.get(6)?,
            })
        })?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    /// Updates publish completion metadata for an **existing** membership in an **existing**
    /// publish service.
    ///
    /// Returns `Ok(true)` if the row existed and was updated, or `Ok(false)` if the item was
    /// removed from the publish service or the service itself was deleted while publishing
    /// (preventing late background completions from resurrecting deleted associations).
    pub fn mark_publish_item_published(
        &self,
        service_id: i64,
        photo_path: &Path,
        recipe_hash: &str,
        output: &rawr_platform::PublishedFile,
        published_mtime: i64,
    ) -> Result<bool, DbError> {
        let affected = self.conn.execute(
            "UPDATE publish_items
             SET published_mtime       = ?3,
                 published_recipe_hash = ?4,
                 published_output_path = ?5,
                 output_sha256 = ?6
             WHERE service_id = ?1
               AND photo_path = ?2
               AND EXISTS (SELECT 1 FROM publish_services WHERE id = ?1)",
            params![
                service_id,
                photo_path.to_string_lossy().as_ref(),
                published_mtime,
                recipe_hash,
                output.path.to_string_lossy().as_ref(),
                output.sha256,
            ],
        )?;
        Ok(affected > 0)
    }

    /// Updates publish completion metadata only if the exact membership `expected_item_generation`
    /// is still present in an existing publish service (preventing both resurrection of removed
    /// items and stale updates after an item was removed and re-added mid-publish).
    pub fn mark_publish_item_published_for_generation(
        &self,
        service_id: i64,
        photo_path: &Path,
        expected_item_generation: i64,
        recipe_hash: &str,
        output: &rawr_platform::PublishedFile,
        published_mtime: i64,
    ) -> Result<bool, DbError> {
        let affected = self.conn.execute(
            "UPDATE publish_items
             SET published_mtime       = ?3,
                 published_recipe_hash = ?4,
                 published_output_path = ?5,
                 output_sha256 = ?7
             WHERE service_id = ?1
               AND photo_path = ?2
               AND item_generation = ?6
               AND EXISTS (SELECT 1 FROM publish_services WHERE id = ?1)",
            params![
                service_id,
                photo_path.to_string_lossy().as_ref(),
                published_mtime,
                recipe_hash,
                output.path.to_string_lossy().as_ref(),
                expected_item_generation,
                output.sha256,
            ],
        )?;
        Ok(affected > 0)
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
}
