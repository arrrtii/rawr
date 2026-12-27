//! Folder-first photo library, live filesystem watching, durable SQLite WAL
//! catalog (albums, smart collections, named people, stacks, publish services),
//! EXIF facets, SD-card ingest, safe batch renaming, standard `.xmp` + `.rawr.json`
//! sidecar persistence, thumbnail caching, and neighbor LRU prefetcher.

pub mod cache;
pub mod db;
pub mod gps;
pub mod ingest;
pub mod keywords;
pub mod map_tiles;
pub mod prefetch;
pub mod rename;
pub mod sidecar;
pub mod smart_previews;
pub mod xmp;

mod ai_relocation;
mod folder_ops;
mod scanner;
mod sidecar_ownership;

#[cfg(test)]
mod relocation_tests;
#[cfg(test)]
mod tests;

pub use cache::{ThumbnailCache, ThumbnailRgba};
pub use db::{
    Album, CatalogDb, CatalogEntry, CatalogFilter, CatalogScope, DbError, ExifFacets, PersonRecord,
    PublishItemRecord, PublishItemStatus, PublishServiceRecord, SmartCollection,
    SmartCollectionRule, SortField, compute_publish_render_hash, compute_recipe_hash,
    evaluate_publish_item_status, evaluate_publish_item_status_cancellable,
};
pub use folder_ops::{FolderRenameOutcome, RelocationError, RelocationOutcome};
pub use gps::{GpxPoint, geotag_entries_from_gpx, match_photo_to_gpx, parse_gpx_track};
pub use ingest::{
    FolderOrganization, IngestCandidate, IngestMode, IngestOptions, IngestProgress, execute_ingest,
    format_ingest_filename, scan_ingest_candidates,
};
pub use keywords::{
    KeywordNode, KeywordSet, build_keyword_tree, builtin_keyword_sets, expand_hierarchical_keyword,
};
pub use map_tiles::{
    OsmTileCache, ReverseGeocodeResult, clamp_tile_coords, lat_lon_to_tile_f64,
    reverse_geocode_nominatim, tile_to_lat_lon,
};
pub use prefetch::{DEFAULT_PREFETCH_MAX_BYTES, NeighborPrefetcher};
pub use rename::{
    BatchRenamePreview, execute_batch_rename, preview_batch_rename, preview_batch_rename_checked,
};
pub use sidecar::{
    LoadedSidecar, SidecarLoadError, SidecarPersistError, load_sidecar, load_sidecar_checked,
    save_sidecar, save_sidecar_staged, save_sidecar_with_recovery,
    save_sidecar_with_recovery_staged,
};
pub use smart_previews::{
    build_smart_preview, delete_smart_preview, has_smart_preview, resolve_editable_path,
    smart_preview_path,
};

use notify::RecommendedWatcher;
use rawr_core::{PhotoCuration, SidecarDocument};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

type FsWakeCallback = Arc<dyn Fn() + Send + Sync>;

/// Summary returned by [`CatalogService::sync_folder`] describing index changes against disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FolderSyncReport {
    pub added: usize,
    pub removed: usize,
    pub total: usize,
}

/// High-level folder-first catalog service.
pub struct CatalogService {
    cache_root: PathBuf,
    ai_cache_dir: PathBuf,
    relocation_cancel: Option<Arc<AtomicBool>>,
    db: CatalogDb,
    thumb_cache: ThumbnailCache,
    prefetcher: NeighborPrefetcher,
    active_folder: Option<PathBuf>,
    _watcher: Option<RecommendedWatcher>,
    fs_dirty: Arc<AtomicBool>,
    fs_wake: Arc<Mutex<Option<FsWakeCallback>>>,
}

impl CatalogService {
    pub fn new(cache_root: &Path) -> Result<Self, DbError> {
        let db = CatalogDb::open(&cache_root.join("catalog_index.sqlite"))?;
        db.ensure_default_smart_collections()?;
        let thumb_cache = ThumbnailCache::new(cache_root);
        let prefetcher = NeighborPrefetcher::with_budget(6, DEFAULT_PREFETCH_MAX_BYTES);
        Ok(Self {
            cache_root: cache_root.to_path_buf(),
            ai_cache_dir: cache_root.join("ai_enhance"),
            relocation_cancel: None,
            db,
            thumb_cache,
            prefetcher,
            active_folder: None,
            _watcher: None,
            fs_dirty: Arc::new(AtomicBool::new(false)),
            fs_wake: Arc::new(Mutex::new(None)),
        })
    }

    pub fn cache_root(&self) -> &Path {
        &self.cache_root
    }

    pub fn db(&self) -> &CatalogDb {
        &self.db
    }

    pub fn active_folder(&self) -> Option<&Path> {
        self.active_folder.as_deref()
    }

    pub fn thumbnail_cache(&self) -> &ThumbnailCache {
        &self.thumb_cache
    }

    pub fn prefetcher(&self) -> &NeighborPrefetcher {
        &self.prefetcher
    }

    /// Returns true if the OS filesystem watcher detected changes in the active folder.
    pub fn take_fs_dirty(&self) -> bool {
        self.fs_dirty.swap(false, Ordering::AcqRel)
    }

    /// Registers (or clears) a callback invoked immediately when the OS filesystem
    /// watcher detects a relevant media create/modify/remove event in the active folder.
    pub fn set_fs_wake_callback(&self, cb: Option<Arc<dyn Fn() + Send + Sync>>) {
        if let Ok(mut slot) = self.fs_wake.lock() {
            *slot = cb;
        }
    }

    // ── Smart Previews ───────────────────────────────────────────────────────

    /// Builds a 2560px high-quality Smart Preview for `path` and updates the SQLite flag.
    pub fn build_smart_preview_for(&self, path: &Path) -> Result<PathBuf, String> {
        self.build_smart_preview_with_max_edge(path, 2560)
    }

    /// Builds a Smart Preview for `path` constrained to `max_long_edge` (clamped `512..=2560`).
    pub fn build_smart_preview_with_max_edge(
        &self,
        path: &Path,
        max_long_edge: u32,
    ) -> Result<PathBuf, String> {
        let proxy = build_smart_preview(&self.cache_root, path, max_long_edge)?;
        let _ = self.db.set_has_smart_preview(path, true);
        Ok(proxy)
    }

    /// Deletes the Smart Preview for `path` if present and clears the SQLite flag.
    pub fn delete_smart_preview_for(&self, path: &Path) -> std::io::Result<bool> {
        let removed = delete_smart_preview(&self.cache_root, path)?;
        let _ = self.db.set_has_smart_preview(path, false);
        Ok(removed)
    }

    /// Returns `true` if a Smart Preview exists on disk for `path`.
    pub fn has_smart_preview(&self, path: &Path) -> bool {
        has_smart_preview(&self.cache_root, path)
    }

    /// Resolves `path` to the master file if online, or its offline Smart Preview if present.
    pub fn resolve_editable_path(&self, path: &Path) -> Option<(PathBuf, bool)> {
        resolve_editable_path(&self.cache_root, path)
    }

    pub fn query_active(&self, filter: &CatalogFilter) -> Result<Vec<CatalogEntry>, DbError> {
        let Some(folder) = &self.active_folder else {
            return Ok(Vec::new());
        };
        self.db.query_folder(folder, filter)
    }

    pub fn query_scope(
        &self,
        scope: &CatalogScope,
        filter: &CatalogFilter,
    ) -> Result<Vec<CatalogEntry>, DbError> {
        self.db.query_scope(scope, filter)
    }

    pub fn query_facets(&self, scope: &CatalogScope) -> Result<ExifFacets, DbError> {
        self.db.query_facets(scope)
    }

    pub fn count_all_photos(&self) -> Result<usize, DbError> {
        self.db.count_all_photos()
    }

    // ── Quick Collection ─────────────────────────────────────────────────────

    pub fn set_quick_collection(&self, path: &Path, in_quick: bool) -> Result<(), DbError> {
        self.db.set_quick_collection(path, in_quick)
    }

    pub fn clear_quick_collection(&self) -> Result<(), DbError> {
        self.db.clear_quick_collection()
    }

    pub fn quick_collection_count(&self) -> Result<usize, DbError> {
        self.db.quick_collection_count()
    }

    // ── Albums ───────────────────────────────────────────────────────────────

    pub fn list_albums(&self) -> Result<Vec<Album>, DbError> {
        self.db.list_albums()
    }

    pub fn create_album(&self, name: &str) -> Result<i64, DbError> {
        self.db.create_album(name)
    }

    pub fn rename_album(&self, album_id: i64, new_name: &str) -> Result<(), DbError> {
        self.db.rename_album(album_id, new_name)
    }

    pub fn delete_album(&self, album_id: i64) -> Result<(), DbError> {
        self.db.delete_album(album_id)
    }

    pub fn add_photos_to_album(&self, album_id: i64, paths: &[PathBuf]) -> Result<usize, DbError> {
        self.db.add_photos_to_album(album_id, paths)
    }

    pub fn remove_photos_from_album(
        &self,
        album_id: i64,
        paths: &[PathBuf],
    ) -> Result<usize, DbError> {
        self.db.remove_photos_from_album(album_id, paths)
    }

    pub fn albums_for_photo(&self, path: &Path) -> Result<Vec<i64>, DbError> {
        self.db.albums_for_photo(path)
    }

    // ── Smart Collections ────────────────────────────────────────────────────

    pub fn list_smart_collections(&self) -> Result<Vec<SmartCollection>, DbError> {
        self.db.list_smart_collections()
    }

    pub fn create_smart_collection(
        &self,
        name: &str,
        rule: &SmartCollectionRule,
    ) -> Result<i64, DbError> {
        self.db.create_smart_collection(name, rule)
    }

    pub fn update_smart_collection(
        &self,
        id: i64,
        name: &str,
        rule: &SmartCollectionRule,
    ) -> Result<(), DbError> {
        self.db.update_smart_collection(id, name, rule)
    }

    pub fn delete_smart_collection(&self, id: i64) -> Result<(), DbError> {
        self.db.delete_smart_collection(id)
    }

    pub fn get_smart_collection(&self, id: i64) -> Result<Option<SmartCollection>, DbError> {
        self.db.get_smart_collection(id)
    }

    // ── People Tagging ───────────────────────────────────────────────────────

    pub fn list_people(&self) -> Result<Vec<PersonRecord>, DbError> {
        self.db.list_people()
    }

    pub fn create_or_get_person(&self, name: &str) -> Result<i64, DbError> {
        self.db.create_or_get_person(name)
    }

    pub fn rename_person(&self, id: i64, name: &str) -> Result<(), DbError> {
        self.db.rename_person(id, name)
    }

    pub fn delete_person(&self, id: i64) -> Result<(), DbError> {
        self.db.delete_person(id)
    }

    pub fn tag_person_on_photos(
        &self,
        person_id: i64,
        paths: &[PathBuf],
    ) -> Result<usize, DbError> {
        self.db.tag_person_on_photos(person_id, paths)
    }

    pub fn untag_person_from_photos(
        &self,
        person_id: i64,
        paths: &[PathBuf],
    ) -> Result<usize, DbError> {
        self.db.untag_person_from_photos(person_id, paths)
    }

    pub fn people_for_photo(&self, path: &Path) -> Result<Vec<i64>, DbError> {
        self.db.people_for_photo(path)
    }

    // ── Publish Services ─────────────────────────────────────────────────────

    pub fn create_publish_service(
        &self,
        name: &str,
        target_dir: &Path,
        export_settings_json: &str,
    ) -> Result<i64, DbError> {
        self.db
            .create_publish_service(name, target_dir, export_settings_json)
    }

    pub fn update_publish_service(
        &self,
        id: i64,
        name: &str,
        target_dir: &Path,
        export_settings_json: &str,
    ) -> Result<(), DbError> {
        self.db
            .update_publish_service(id, name, target_dir, export_settings_json)
    }

    pub fn delete_publish_service(&self, id: i64) -> Result<(), DbError> {
        self.db.delete_publish_service(id)
    }

    pub fn get_publish_service(&self, id: i64) -> Result<Option<PublishServiceRecord>, DbError> {
        self.db.get_publish_service(id)
    }

    pub fn list_publish_services(&self) -> Result<Vec<PublishServiceRecord>, DbError> {
        self.db.list_publish_services()
    }

    pub fn count_publish_service_pending_with_sidecars(
        &self,
        service_id: i64,
    ) -> Result<usize, DbError> {
        self.db
            .count_publish_service_pending_with_sidecars(service_id)
    }

    pub fn add_photos_to_publish_service(
        &self,
        service_id: i64,
        paths: &[PathBuf],
    ) -> Result<usize, DbError> {
        self.db.add_photos_to_publish_service(service_id, paths)
    }

    pub fn remove_photos_from_publish_service(
        &self,
        service_id: i64,
        paths: &[PathBuf],
    ) -> Result<usize, DbError> {
        self.db
            .remove_photos_from_publish_service(service_id, paths)
    }

    pub fn list_publish_items(&self, service_id: i64) -> Result<Vec<PublishItemRecord>, DbError> {
        self.db.list_publish_items(service_id)
    }

    pub fn mark_publish_item_published(
        &self,
        service_id: i64,
        photo_path: &Path,
        recipe_hash: &str,
        output: &rawr_platform::PublishedFile,
        published_mtime: i64,
    ) -> Result<bool, DbError> {
        self.db.mark_publish_item_published(
            service_id,
            photo_path,
            recipe_hash,
            output,
            published_mtime,
        )
    }

    pub fn mark_publish_item_published_for_generation(
        &self,
        service_id: i64,
        photo_path: &Path,
        expected_item_generation: i64,
        recipe_hash: &str,
        output: &rawr_platform::PublishedFile,
        published_mtime: i64,
    ) -> Result<bool, DbError> {
        self.db.mark_publish_item_published_for_generation(
            service_id,
            photo_path,
            expected_item_generation,
            recipe_hash,
            output,
            published_mtime,
        )
    }

    pub fn publish_services_for_photo(&self, path: &Path) -> Result<Vec<i64>, DbError> {
        self.db.publish_services_for_photo(path)
    }

    /// Evaluates the live publish status (`NewToPublish`, `ModifiedToRepublish`, or `UpToDate`)
    /// for every photo in `service_id` by reading each photo's current sidecar recipe, AI
    /// enhancement settings, and the service's export settings, and checking whether its
    /// published output file exists on disk.
    pub fn publish_service_statuses(
        &self,
        service_id: i64,
    ) -> Result<Vec<(PublishItemRecord, PublishItemStatus)>, DbError> {
        let never = AtomicBool::new(false);
        Ok(self
            .publish_service_statuses_cancellable(service_id, &never)?
            .unwrap_or_default())
    }

    /// Cancellable variant of [`Self::publish_service_statuses`], returning `Ok(None)` when
    /// `cancel` fires during item evaluation or SHA-256 verification.
    pub fn publish_service_statuses_cancellable(
        &self,
        service_id: i64,
        cancel: &AtomicBool,
    ) -> Result<Option<Vec<(PublishItemRecord, PublishItemStatus)>>, DbError> {
        if cancel.load(Ordering::Acquire) {
            return Ok(None);
        }
        let (target_dir, settings_json) = self
            .db
            .get_publish_service(service_id)?
            .map(|s| (s.target_dir, s.export_settings_json))
            .unwrap_or_else(|| (PathBuf::new(), "{}".to_owned()));
        let items = self.db.list_publish_items(service_id)?;
        let mut statuses = Vec::with_capacity(items.len());
        for item in items {
            if cancel.load(Ordering::Acquire) {
                return Ok(None);
            }
            let sidecar = load_sidecar(&item.photo_path);
            let current_hash = compute_publish_render_hash(&sidecar, &target_dir, &settings_json);
            let Some(status) =
                evaluate_publish_item_status_cancellable(&item, &current_hash, cancel)
            else {
                return Ok(None);
            };
            statuses.push((item, status));
        }
        Ok(Some(statuses))
    }

    pub fn count_publish_service_pending_cancellable(
        &self,
        service_id: i64,
        cancel: &AtomicBool,
    ) -> Result<Option<usize>, DbError> {
        self.db
            .count_publish_service_pending_cancellable(service_id, cancel)
    }

    // ── Photo Stacks ─────────────────────────────────────────────────────────

    pub fn stack_photos(&self, paths: &[PathBuf]) -> Result<i64, DbError> {
        self.db.stack_photos(paths)
    }

    pub fn unstack_photos(&self, paths: &[PathBuf]) -> Result<(), DbError> {
        self.db.unstack_photos(paths)
    }

    pub fn promote_to_stack_top(&self, path: &Path) -> Result<(), DbError> {
        self.db.promote_to_stack_top(path)
    }

    /// Groups adjacent entries whose capture timestamps (falling back to `mtime_unix`)
    /// are within `max_gap_secs` into stacks, returning the number of stacks created.
    pub fn auto_stack_by_capture_time(
        &self,
        entries: &[CatalogEntry],
        max_gap_secs: i64,
    ) -> Result<usize, DbError> {
        if entries.len() < 2 || max_gap_secs < 0 {
            return Ok(0);
        }

        let mut ordered: Vec<(i64, &PathBuf)> = entries
            .iter()
            .map(|e| (e.capture_timestamp_unix.unwrap_or(e.mtime_unix), &e.path))
            .collect();
        ordered.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));

        let mut stacks_created = 0usize;
        let mut group: Vec<PathBuf> = vec![ordered[0].1.clone()];
        let mut prev_ts = ordered[0].0;

        for &(ts, path) in &ordered[1..] {
            if ts.saturating_sub(prev_ts) <= max_gap_secs {
                group.push(path.clone());
            } else {
                if group.len() >= 2 {
                    self.stack_photos(&group)?;
                    stacks_created += 1;
                }
                group.clear();
                group.push(path.clone());
            }
            prev_ts = ts;
        }
        if group.len() >= 2 {
            self.stack_photos(&group)?;
            stacks_created += 1;
        }

        Ok(stacks_created)
    }

    /// Configures the directory storing photo-owned `.rawrai` AI enhancement cache files so
    /// file moves and batch renames migrate AI cache ownership alongside sidecars.
    pub fn set_ai_cache_dir(&mut self, dir: PathBuf) {
        self.ai_cache_dir = dir;
    }

    pub fn ai_cache_dir(&self) -> &Path {
        &self.ai_cache_dir
    }

    /// Worker-owned cancellation is honored until the first irreversible filesystem step.
    pub fn set_relocation_cancel(&mut self, cancel: Arc<AtomicBool>) {
        self.relocation_cancel = Some(cancel);
    }

    pub(crate) fn check_relocation_cancel(&self) -> Result<(), RelocationError> {
        if self
            .relocation_cancel
            .as_ref()
            .is_some_and(|c| c.load(Ordering::Acquire))
        {
            return Err(RelocationError::Cancelled);
        }
        Ok(())
    }

    pub(crate) fn lock_relocation_exclusive(&self) -> Result<RelocationLock, RelocationError> {
        let lock_path = self.cache_root.join("catalog_relocation.lock");
        if let Some(parent) = lock_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|source| DbError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|source| DbError::Io {
                path: lock_path.clone(),
                source,
            })?;
        loop {
            self.check_relocation_cancel()?;
            match file.try_lock() {
                Ok(()) => break,
                Err(std::fs::TryLockError::WouldBlock) => {
                    std::thread::sleep(std::time::Duration::from_millis(20))
                }
                Err(std::fs::TryLockError::Error(source)) => {
                    return Err(DbError::Io {
                        path: lock_path,
                        source,
                    }
                    .into());
                }
            }
        }
        Ok(RelocationLock(file))
    }

    pub(crate) fn try_lock_scan_shared(&self) -> Result<ScanLock, DbError> {
        let lock_path = self.cache_root.join("catalog_relocation.lock");
        if let Some(parent) = lock_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|source| DbError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|source| DbError::Io {
                path: lock_path.clone(),
                source,
            })?;
        match file.try_lock_shared() {
            Ok(()) => Ok(ScanLock(file)),
            Err(std::fs::TryLockError::WouldBlock) => Err(DbError::StaleScan),
            Err(std::fs::TryLockError::Error(source)) => Err(DbError::Io {
                path: lock_path,
                source,
            }),
        }
    }

    // ── Sidecar Persistence & Index Removal ──────────────────────────────────

    /// Staged persistence returning [`SidecarPersistError`] so callers can distinguish
    /// pre-JSON failures from post-JSON secondary `.xmp` / SQLite sync failures.
    pub fn persist_sidecar_staged(
        &self,
        media_path: &Path,
        doc: &SidecarDocument,
    ) -> Result<(), SidecarPersistError> {
        save_sidecar_staged(media_path, doc)?;
        let is_edited = !doc.active_recipe().is_neutral() || !doc.virtual_copies.is_empty();
        self.db
            .update_curation_and_edit_state(media_path, &doc.curation, is_edited)
            .map_err(|err| SidecarPersistError::AfterJsonCommit {
                stage: "sqlite",
                source: std::io::Error::other(format!("SQLite catalog sync failed: {err}")),
            })
    }

    /// Staged explicit recovery save.
    pub fn persist_sidecar_with_recovery_staged(
        &self,
        media_path: &Path,
        doc: &SidecarDocument,
    ) -> Result<(), SidecarPersistError> {
        save_sidecar_with_recovery_staged(media_path, doc)?;
        let is_edited = !doc.active_recipe().is_neutral() || !doc.virtual_copies.is_empty();
        self.db
            .update_curation_and_edit_state(media_path, &doc.curation, is_edited)
            .map_err(|err| SidecarPersistError::AfterJsonCommit {
                stage: "sqlite",
                source: std::io::Error::other(format!("SQLite catalog sync failed: {err}")),
            })
    }

    /// Saves curation & edits to `.rawr.json` + `.xmp` and updates the SQLite index,
    /// propagating both sidecar and SQLite persistence failures.
    pub fn persist_sidecar(&self, media_path: &Path, doc: &SidecarDocument) -> std::io::Result<()> {
        self.persist_sidecar_staged(media_path, doc)
            .map_err(SidecarPersistError::into_io_error)
    }

    /// Explicit recovery save: durably backs up any damaged/unsupported `.rawr.json` first,
    /// persists `.rawr.json` + `.xmp`, and updates the SQLite index.
    pub fn persist_sidecar_with_recovery(
        &self,
        media_path: &Path,
        doc: &SidecarDocument,
    ) -> std::io::Result<()> {
        self.persist_sidecar_with_recovery_staged(media_path, doc)
            .map_err(SidecarPersistError::into_io_error)
    }

    /// Staged variant of [`Self::update_curation_quick`] so callers can distinguish pre-JSON
    /// failures from post-JSON secondary `.xmp` / SQLite sync errors.
    pub fn update_curation_quick_staged(
        &self,
        media_path: &Path,
        update: impl FnOnce(&mut PhotoCuration),
    ) -> Result<PhotoCuration, SidecarPersistError> {
        let loaded = load_sidecar_checked(media_path);
        if let Some(err) = loaded.rawr_json_error {
            return Err(SidecarPersistError::BeforeJsonCommit(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Cannot update curation while sidecar failed to load: {err}"),
            )));
        }
        let mut doc = loaded.doc;
        update(&mut doc.curation);
        self.persist_sidecar_staged(media_path, &doc)?;
        Ok(doc.curation)
    }

    pub fn update_curation_quick(
        &self,
        media_path: &Path,
        update: impl FnOnce(&mut PhotoCuration),
    ) -> std::io::Result<PhotoCuration> {
        self.update_curation_quick_staged(media_path, update)
            .map_err(SidecarPersistError::into_io_error)
    }

    pub fn remove_indexed(&self, media_path: &Path) {
        let _ = self.db.remove_photo(media_path);
    }
}

/// Exclusive OS file lock held across filesystem+SQLite relocations so concurrent background
/// folder scans cannot enumerate half-moved directories and prune relocated photos.
pub(crate) struct RelocationLock(std::fs::File);

impl Drop for RelocationLock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

/// Shared OS file lock held across folder scan enumeration + DB commit.
pub(crate) struct ScanLock(std::fs::File);

impl Drop for ScanLock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}
