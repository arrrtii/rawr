//! Folder-first photo library, live filesystem watching, rebuildable SQLite WAL
//! index, albums, smart collections, photo stacks, EXIF facets, SD-card ingest,
//! safe batch renaming, standard `.xmp` + `.rawr.json` sidecar persistence,
//! thumbnail caching, and neighbor LRU prefetcher.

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

pub use cache::{ThumbnailCache, ThumbnailRgba};
pub use db::{
    Album, CatalogDb, CatalogEntry, CatalogFilter, CatalogScope, DbError, ExifFacets, PersonRecord,
    PublishItemRecord, PublishItemStatus, PublishServiceRecord, SmartCollection,
    SmartCollectionRule, SortField, compute_recipe_hash, evaluate_publish_item_status,
};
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
pub use rename::{BatchRenamePreview, execute_batch_rename, preview_batch_rename};
pub use sidecar::{load_sidecar, save_sidecar};
pub use smart_previews::{
    build_smart_preview, delete_smart_preview, has_smart_preview, resolve_editable_path,
    smart_preview_path,
};

use crate::db::{CachedFolderExif, normalize_path_key};
use notify::{Event, RecommendedWatcher, RecursiveMode, Watcher};
use rawr_core::{PhotoCuration, SidecarDocument};
use rawr_decode::{QuickExif, extract_quick_exif, is_supported_media, is_video_file};
use rawr_platform::{default_sidecar_path, find_sidecar_case_aware};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::UNIX_EPOCH;
use tracing::{info, warn};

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

    /// Scans `folder` immediately (no forced import!), syncs sidecars & EXIF into SQLite,
    /// and attaches a live OS filesystem watcher.
    pub fn open_folder(&mut self, folder: PathBuf) -> Result<usize, DbError> {
        let count = self.scan_folder(&folder)?;
        self.active_folder = Some(folder.clone());
        self.attach_watcher(&folder);
        info!("Opened folder {:?} ({count} supported photos)", folder);
        Ok(count)
    }

    /// Re-scans a folder on disk and updates the SQLite index from sidecars & EXIF headers.
    pub fn scan_folder(&self, folder: &Path) -> Result<usize, DbError> {
        let Ok(read_dir) = std::fs::read_dir(folder) else {
            return Ok(0);
        };
        let media_paths: Vec<PathBuf> = read_dir
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file() && is_supported_media(p))
            .collect();

        // Preload cached EXIF metadata for unchanged files so rescans skip RAW header parsing
        // while still re-reading sidecars for external rating/edit changes.
        let cached_exif = self.db.load_folder_exif_cache(folder, false)?;

        // Parse sidecars, quick EXIF headers (when changed) & filesystem stat in parallel.
        let cache_root = &self.cache_root;
        let entries: Vec<(CatalogEntry, u32)> = media_paths
            .par_iter()
            .filter_map(|path| build_entry_from_disk(cache_root, folder, path, Some(&cached_exif)))
            .collect();

        self.db.upsert_entries_batch_with_mtime_ns(&entries)?;
        self.db.prune_folder_except(folder, &media_paths)?;
        Ok(entries.len())
    }

    /// Recursively scans `folder` and all non-hidden subdirectories into the SQLite index
    /// in a single bulk WAL transaction, pruning deleted files and deleted subdirectories.
    pub fn scan_folder_recursive(&self, folder: &Path) -> Result<usize, DbError> {
        let mut folders_to_scan: Vec<(PathBuf, Vec<PathBuf>)> = Vec::new();
        collect_folder_media_recursive(folder, &mut folders_to_scan);
        if folders_to_scan.is_empty() {
            return Ok(0);
        }

        let cached_exif = self.db.load_folder_exif_cache(folder, true)?;

        let all_items: Vec<(&Path, &Path)> = folders_to_scan
            .iter()
            .flat_map(|(dir, files)| {
                files
                    .iter()
                    .map(move |file| (dir.as_path(), file.as_path()))
            })
            .collect();

        let cache_root = &self.cache_root;
        let entries: Vec<(CatalogEntry, u32)> = all_items
            .par_iter()
            .filter_map(|(dir, path)| {
                build_entry_from_disk(cache_root, dir, path, Some(&cached_exif))
            })
            .collect();

        self.db.upsert_entries_batch_with_mtime_ns(&entries)?;
        let keep_paths: HashSet<PathBuf> = folders_to_scan
            .into_iter()
            .flat_map(|(_, files)| files)
            .collect();
        self.db.prune_folder_recursive_except(folder, &keep_paths)?;
        Ok(entries.len())
    }

    /// Indexes an explicit list of media file paths (e.g. immediately after ingest).
    pub fn index_paths(&self, paths: &[PathBuf]) -> Result<usize, DbError> {
        let cache_root = &self.cache_root;
        let entries: Vec<(CatalogEntry, u32)> = paths
            .par_iter()
            .filter(|p| p.is_file() && is_supported_media(p))
            .filter_map(|path| {
                let folder = path.parent()?;
                build_entry_from_disk(cache_root, folder, path, None)
            })
            .collect();

        self.db.upsert_entries_batch_with_mtime_ns(&entries)?;
        Ok(entries.len())
    }

    pub fn rename_indexed_photo(&self, old_path: &Path, new_path: &Path) -> Result<(), DbError> {
        self.db.rename_photo_path(old_path, new_path)?;
        smart_previews::relocate_smart_preview(&self.cache_root, old_path, new_path);
        Ok(())
    }

    /// Updates a batch of renamed photo paths in SQLite inside a single transaction,
    /// relocating any associated Smart Previews only after the transaction commits.
    pub fn rename_indexed_photos_batch(
        &self,
        pairs: &[(PathBuf, PathBuf)],
        two_phase: bool,
    ) -> Result<(), DbError> {
        self.db.rename_paths_batch(pairs, two_phase)?;
        if two_phase {
            let pid = std::process::id();
            let staged: Vec<(PathBuf, &PathBuf)> = pairs
                .iter()
                .enumerate()
                .filter(|(_, (old_p, new_p))| old_p != new_p)
                .map(|(idx, (old_p, new_p))| {
                    let stage_key = PathBuf::from(format!(
                        "{}.__rawr_sp_stage_{pid}_{idx}__",
                        old_p.to_string_lossy()
                    ));
                    smart_previews::relocate_smart_preview(&self.cache_root, old_p, &stage_key);
                    (stage_key, new_p)
                })
                .collect();
            for (stage_key, new_p) in staged {
                smart_previews::relocate_smart_preview(&self.cache_root, &stage_key, new_p);
            }
        } else {
            for (old_p, new_p) in pairs {
                if old_p != new_p {
                    smart_previews::relocate_smart_preview(&self.cache_root, old_p, new_p);
                }
            }
        }
        Ok(())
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
        output_path: &Path,
        published_mtime: i64,
    ) -> Result<(), DbError> {
        self.db.mark_publish_item_published(
            service_id,
            photo_path,
            recipe_hash,
            output_path,
            published_mtime,
        )
    }

    pub fn publish_services_for_photo(&self, path: &Path) -> Result<Vec<i64>, DbError> {
        self.db.publish_services_for_photo(path)
    }

    /// Evaluates the live publish status (`NewToPublish`, `ModifiedToRepublish`, or `UpToDate`)
    /// for every photo in `service_id` by reading each photo's current sidecar recipe and checking
    /// whether its published output file exists on disk.
    pub fn publish_service_statuses(
        &self,
        service_id: i64,
    ) -> Result<Vec<(PublishItemRecord, PublishItemStatus)>, DbError> {
        let items = self.db.list_publish_items(service_id)?;
        let statuses = items
            .into_iter()
            .map(|item| {
                let sidecar = load_sidecar(&item.photo_path);
                let current_hash = compute_recipe_hash(sidecar.active_recipe());
                let status = evaluate_publish_item_status(&item, &current_hash);
                (item, status)
            })
            .collect();
        Ok(statuses)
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

    // ── In-App Disk File Management & Sync Folder ────────────────────────────

    /// Creates a new immediate subfolder inside `parent`, rejecting path traversal or slashes.
    pub fn create_subfolder(parent: &Path, name: &str) -> std::io::Result<PathBuf> {
        let clean = validate_single_folder_name(name)
            .map_err(|msg| std::io::Error::new(std::io::ErrorKind::InvalidInput, msg))?;
        let target = parent.join(clean);
        std::fs::create_dir(&target)?;
        Ok(target)
    }

    /// Renames `old_dir` on disk to `new_name` within its parent directory and updates all
    /// SQLite `photos`, `collection_items`, `photo_people`, `publish_items`, and Smart Preview paths.
    pub fn rename_subfolder(&self, old_dir: &Path, new_name: &str) -> Result<PathBuf, String> {
        let clean = validate_single_folder_name(new_name)?;
        if !old_dir.is_dir() {
            return Err(format!(
                "Source folder does not exist: '{}'",
                old_dir.display()
            ));
        }
        let parent = old_dir
            .parent()
            .ok_or_else(|| format!("Cannot rename root folder '{}'", old_dir.display()))?;
        let new_dir = parent.join(clean);
        if old_dir == new_dir {
            return Ok(new_dir);
        }

        let same_case_insensitive = cfg!(any(target_os = "windows", target_os = "macos"))
            && old_dir
                .to_string_lossy()
                .eq_ignore_ascii_case(&new_dir.to_string_lossy());
        if new_dir.exists() && !same_case_insensitive {
            return Err(format!(
                "Destination folder already exists: '{}'",
                new_dir.display()
            ));
        }

        std::fs::rename(old_dir, &new_dir).map_err(|e| {
            format!(
                "Failed to rename folder '{}' to '{}': {e}",
                old_dir.display(),
                new_dir.display()
            )
        })?;

        let renamed_photos = self
            .db
            .rename_folder_prefix(old_dir, &new_dir)
            .map_err(|e| format!("Renamed folder on disk but failed to update catalog: {e}"))?;

        for (old_p, new_p) in &renamed_photos {
            smart_previews::relocate_smart_preview(&self.cache_root, old_p, new_p);
        }

        Ok(new_dir)
    }

    /// Moves media files along with their `.xmp` and `.rawr.json` sidecars into `dest_dir`
    /// (with cross-volume copy+remove fallback) and updates SQLite albums, people, stacks,
    /// and Smart Previews atomically.
    pub fn move_photos_to_folder(
        &self,
        paths: &[PathBuf],
        dest_dir: &Path,
    ) -> Result<Vec<(PathBuf, PathBuf)>, String> {
        if !dest_dir.exists() {
            std::fs::create_dir_all(dest_dir).map_err(|e| {
                format!(
                    "Failed to create destination folder '{}': {e}",
                    dest_dir.display()
                )
            })?;
        }
        if !dest_dir.is_dir() {
            return Err(format!(
                "Destination is not a folder: '{}'",
                dest_dir.display()
            ));
        }

        let mut moved = Vec::with_capacity(paths.len());
        for src in paths {
            if !src.is_file() {
                return Err(format!("Source file does not exist: '{}'", src.display()));
            }
            let file_name = src
                .file_name()
                .ok_or_else(|| format!("Invalid source file path: '{}'", src.display()))?;
            let dst = dest_dir.join(file_name);
            if src == &dst {
                moved.push((src.clone(), dst));
                continue;
            }
            if dst.exists() {
                return Err(format!(
                    "Destination file already exists: '{}'",
                    dst.display()
                ));
            }

            ingest::move_file_with_fallback(src, &dst)?;
            for ext in ["xmp", "rawr.json"] {
                if let Some(src_sc) = find_sidecar_case_aware(src, ext) {
                    let dst_sc = default_sidecar_path(&dst, ext);
                    let _ = ingest::move_file_with_fallback(&src_sc, &dst_sc);
                }
            }
            let src_comp = rawr_core::ComposeDocument::sidecar_path_for(src);
            if src_comp.is_file() {
                let dst_comp = rawr_core::ComposeDocument::sidecar_path_for(&dst);
                let _ = ingest::move_file_with_fallback(&src_comp, &dst_comp);
            }

            self.db.rename_photo_path(src, &dst).map_err(|e| {
                format!(
                    "Moved '{}' but failed to update catalog: {e}",
                    src.display()
                )
            })?;
            smart_previews::relocate_smart_preview(&self.cache_root, src, &dst);

            moved.push((src.clone(), dst));
        }

        Ok(moved)
    }

    /// Re-syncs `folder` against disk and reports how many items were added, removed, and indexed.
    pub fn sync_folder(&self, folder: &Path) -> Result<FolderSyncReport, DbError> {
        let before = self.db.list_folder_paths(folder)?;
        let total = self.scan_folder(folder)?;
        let after = self.db.list_folder_paths(folder)?;
        let added = after.difference(&before).count();
        let removed = before.difference(&after).count();
        Ok(FolderSyncReport {
            added,
            removed,
            total,
        })
    }

    /// Saves curation & edits to `.rawr.json` + `.xmp` and updates the SQLite index.
    pub fn persist_sidecar(&self, media_path: &Path, doc: &SidecarDocument) -> std::io::Result<()> {
        save_sidecar(media_path, doc)?;
        let is_edited = !doc.active_recipe().is_neutral() || !doc.virtual_copies.is_empty();
        if let Err(err) =
            self.db
                .update_curation_and_edit_state(media_path, &doc.curation, is_edited)
        {
            warn!("Failed to update SQLite index for {:?}: {err}", media_path);
        }
        Ok(())
    }

    pub fn update_curation_quick(
        &self,
        media_path: &Path,
        update: impl FnOnce(&mut PhotoCuration),
    ) -> std::io::Result<PhotoCuration> {
        let mut doc = load_sidecar(media_path);
        update(&mut doc.curation);
        self.persist_sidecar(media_path, &doc)?;
        Ok(doc.curation)
    }

    pub fn remove_indexed(&self, media_path: &Path) {
        let _ = self.db.remove_photo(media_path);
    }

    /// Lists immediate subdirectories inside `folder` for the left Folder Tree panel.
    pub fn list_subfolders(folder: &Path) -> Vec<PathBuf> {
        let Ok(rd) = std::fs::read_dir(folder) else {
            return Vec::new();
        };
        let mut dirs: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_dir()
                    && !p
                        .file_name()
                        .map(|n| n.to_string_lossy().starts_with('.'))
                        .unwrap_or(false)
            })
            .collect();
        dirs.sort();
        dirs
    }

    fn attach_watcher(&mut self, folder: &Path) {
        let dirty = Arc::clone(&self.fs_dirty);
        let wake = Arc::clone(&self.fs_wake);
        let watcher_res = notify::recommended_watcher(move |res: notify::Result<Event>| {
            if let Ok(ev) = res {
                handle_fs_event(&ev, &dirty, &wake);
            }
        });
        match watcher_res {
            Ok(mut watcher) => {
                if let Err(e) = watcher.watch(folder, RecursiveMode::NonRecursive) {
                    warn!("Failed to watch {:?}: {e}", folder);
                } else {
                    self._watcher = Some(watcher);
                }
            }
            Err(e) => warn!("Filesystem watcher unavailable: {e}"),
        }
    }
}

fn is_ignored_temp_path(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".rawr_tmp") || lower.ends_with(".tmp") || lower.ends_with(".bak")
}

fn is_sidecar_path(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".xmp") || lower.ends_with(".rawr.json") || lower.ends_with(".rawrcomp")
}

fn is_fs_change_event(ev: &Event) -> bool {
    matches!(
        ev.kind,
        notify::EventKind::Create(_)
            | notify::EventKind::Modify(_)
            | notify::EventKind::Remove(_)
            | notify::EventKind::Any
    ) && ev
        .paths
        .iter()
        .any(|p| !is_ignored_temp_path(p) && (is_supported_media(p) || is_sidecar_path(p)))
}

fn handle_fs_event(ev: &Event, dirty: &AtomicBool, wake: &Mutex<Option<FsWakeCallback>>) {
    if is_fs_change_event(ev) {
        dirty.store(true, Ordering::Release);
        let cb = wake.lock().ok().and_then(|slot| slot.clone());
        if let Some(cb) = cb {
            cb();
        }
    }
}

fn validate_single_folder_name(name: &str) -> Result<&str, String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err("Folder name cannot be empty".to_owned());
    }
    if trimmed == "." || trimmed == ".." {
        return Err("Folder name cannot be '.' or '..'".to_owned());
    }
    if trimmed.chars().any(|c| {
        matches!(
            c,
            '/' | '\\' | '\0' | ':' | '*' | '?' | '"' | '<' | '>' | '|'
        ) || c.is_control()
    }) {
        return Err(format!("Invalid characters in folder name '{trimmed}'"));
    }
    let mut comps = Path::new(trimmed).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(trimmed),
        _ => Err(format!(
            "Folder name must be a single clean name: '{trimmed}'"
        )),
    }
}

fn collect_folder_media_recursive(folder: &Path, out: &mut Vec<(PathBuf, Vec<PathBuf>)>) {
    let Ok(read_dir) = std::fs::read_dir(folder) else {
        return;
    };
    let mut media_paths = Vec::new();
    let mut subdirs = Vec::new();
    for entry in read_dir.flatten() {
        let path = entry.path();
        if path.is_file() {
            if is_supported_media(&path) {
                media_paths.push(path);
            }
        } else if path.is_dir()
            && !path
                .file_name()
                .map(|n| n.to_string_lossy().starts_with('.'))
                .unwrap_or(false)
        {
            subdirs.push(path);
        }
    }
    subdirs.sort();
    out.push((folder.to_path_buf(), media_paths));
    for sub in subdirs {
        collect_folder_media_recursive(&sub, out);
    }
}

fn build_entry_from_disk(
    cache_root: &Path,
    folder: &Path,
    path: &Path,
    cached_exif: Option<&HashMap<String, CachedFolderExif>>,
) -> Option<(CatalogEntry, u32)> {
    let meta = std::fs::metadata(path).ok()?;
    let file_size = meta.len();
    let (mtime_unix, mtime_ns) = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| (d.as_secs() as i64, d.subsec_nanos()))
        .unwrap_or((0, 0));
    let sidecar = load_sidecar(path);
    let is_edited = !sidecar.active_recipe().is_neutral() || !sidecar.virtual_copies.is_empty();
    let is_video = is_video_file(path);

    let quick_exif = if is_video {
        QuickExif::default()
    } else if let Some(cached) = cached_exif
        .and_then(|map| map.get(&normalize_path_key(path)))
        .filter(|c| {
            c.file_size == file_size && c.mtime_unix == mtime_unix && c.mtime_ns == mtime_ns
        })
    {
        QuickExif {
            camera_model: cached.camera_model.clone(),
            lens: cached.lens.clone(),
            iso: cached.iso,
            aperture: cached.aperture,
            focal_mm: cached.focal_mm,
            shutter: cached.shutter.clone(),
            capture_date: cached.capture_date.clone(),
            gps_lat: cached.gps_lat,
            gps_lon: cached.gps_lon,
            capture_timestamp_unix: cached.capture_timestamp_unix,
        }
    } else {
        extract_quick_exif(path)
    };
    let gps_lat = sidecar.curation.gps_lat.or(quick_exif.gps_lat);
    let gps_lon = sidecar.curation.gps_lon.or(quick_exif.gps_lon);
    let has_smart_preview = smart_previews::has_smart_preview(cache_root, path);

    Some((
        CatalogEntry {
            path: path.to_path_buf(),
            folder: folder.to_path_buf(),
            file_name: path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            file_size: meta.len(),
            mtime_unix,
            rating: sidecar.curation.rating,
            flag: sidecar.curation.flag,
            color_label: sidecar.curation.color_label,
            is_edited,
            camera_model: quick_exif.camera_model,
            lens: quick_exif.lens,
            iso: quick_exif.iso,
            aperture: quick_exif.aperture,
            focal_mm: quick_exif.focal_mm,
            shutter: quick_exif.shutter,
            capture_date: quick_exif.capture_date,
            keywords: sidecar.curation.keywords,
            title: sidecar.curation.title,
            caption: sidecar.curation.caption,
            creator: sidecar.curation.creator,
            copyright: sidecar.curation.copyright,
            in_quick_collection: sidecar.curation.in_quick_collection,
            stack_id: None,
            stack_rank: 0,
            stack_count: 1,
            gps_lat,
            gps_lon,
            capture_timestamp_unix: quick_exif.capture_timestamp_unix,
            is_video,
            has_smart_preview,
        },
        mtime_ns,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rawr_core::{ColorLabel, PickFlag};

    #[test]
    fn folder_scan_and_sidecar_roundtrip() {
        let root = std::env::temp_dir().join(format!("rawr_cat_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let photos = root.join("shoot");
        let nested = photos.join("day2");
        let cache = root.join("cache");
        std::fs::create_dir_all(&nested).unwrap();

        let img_path = photos.join("IMG_001.jpg");
        let nested_img = nested.join("IMG_002.jpg");
        image::RgbImage::from_pixel(64, 48, image::Rgb([120, 140, 160]))
            .save(&img_path)
            .unwrap();
        image::RgbImage::from_pixel(64, 48, image::Rgb([80, 100, 120]))
            .save(&nested_img)
            .unwrap();

        let mut svc = CatalogService::new(&cache).unwrap();
        // Default smart collections seeded on startup.
        assert_eq!(svc.list_smart_collections().unwrap().len(), 3);

        let count = svc.open_folder(photos.clone()).unwrap();
        assert_eq!(count, 1);

        svc.update_curation_quick(&img_path, |c| {
            c.rating = 4;
            c.flag = PickFlag::Picked;
            c.color_label = ColorLabel::Purple;
            c.keywords = vec!["studio".to_owned(), "portrait".to_owned()];
            c.title = Some("Window Light".to_owned());
            c.caption = Some("Natural soft light".to_owned());
            c.creator = Some("Maya Lin".to_owned());
            c.copyright = Some("© 2025 Maya Lin".to_owned());
            c.in_quick_collection = true;
        })
        .unwrap();

        let entries = svc.query_active(&CatalogFilter::default()).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].rating, 4);
        assert_eq!(entries[0].flag, PickFlag::Picked);
        assert_eq!(entries[0].color_label, ColorLabel::Purple);
        assert_eq!(entries[0].keywords, vec!["studio", "portrait"]);
        assert_eq!(entries[0].title.as_deref(), Some("Window Light"));
        assert_eq!(entries[0].caption.as_deref(), Some("Natural soft light"));
        assert_eq!(entries[0].creator.as_deref(), Some("Maya Lin"));
        assert_eq!(entries[0].copyright.as_deref(), Some("© 2025 Maya Lin"));
        assert!(entries[0].in_quick_collection);
        assert_eq!(svc.quick_collection_count().unwrap(), 1);

        // Re-scan from disk (`build_entry_from_disk`) preserves IPTC & Quick Collection.
        assert_eq!(svc.scan_folder(&photos).unwrap(), 1);
        let qc_entries = svc
            .query_scope(&CatalogScope::QuickCollection, &CatalogFilter::default())
            .unwrap();
        assert_eq!(qc_entries.len(), 1);
        assert_eq!(qc_entries[0].creator.as_deref(), Some("Maya Lin"));
        assert_eq!(qc_entries[0].copyright.as_deref(), Some("© 2025 Maya Lin"));
        assert!(qc_entries[0].in_quick_collection);

        // Recursive scan indexes nested directory too.
        let total = svc.scan_folder_recursive(&photos).unwrap();
        assert_eq!(total, 2);
        assert_eq!(svc.count_all_photos().unwrap(), 2);

        // Verify thumbnail generation & cache hit.
        let thumb = svc
            .thumbnail_cache()
            .get_or_generate(&img_path, 384)
            .unwrap();
        assert_eq!(thumb.width, 64);
        assert_eq!(thumb.height, 48);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn auto_stack_by_capture_time_groups_adjacent_bursts() {
        let root = std::env::temp_dir().join(format!("rawr_autostack_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let photos = root.join("burst");
        let cache = root.join("cache");
        std::fs::create_dir_all(&photos).unwrap();

        let names = ["B1.jpg", "B2.jpg", "B3.jpg", "SOLO.jpg", "B4.jpg", "B5.jpg"];
        let times = [1000i64, 1002, 1005, 1100, 1500, 1504];
        for n in names {
            image::RgbImage::from_pixel(16, 16, image::Rgb([50, 60, 70]))
                .save(photos.join(n))
                .unwrap();
        }

        let mut svc = CatalogService::new(&cache).unwrap();
        svc.open_folder(photos.clone()).unwrap();

        let mut entries = svc.query_active(&CatalogFilter::default()).unwrap();
        // Assign synthetic capture timestamps (reverse order to verify sorting).
        for (entry, &ts) in entries.iter_mut().zip(times.iter()) {
            entry.capture_timestamp_unix = Some(ts);
        }
        entries.reverse();

        let created = svc.auto_stack_by_capture_time(&entries, 5).unwrap();
        assert_eq!(created, 2);

        // Collapsed query: 1 cover for B1..B3, 1 SOLO, 1 cover for B4..B5 => 3 rows.
        let collapsed = svc.query_active(&CatalogFilter::default()).unwrap();
        assert_eq!(collapsed.len(), 3);
        let mut counts: Vec<usize> = collapsed.iter().map(|e| e.stack_count).collect();
        counts.sort();
        assert_eq!(counts, vec![1, 2, 3]);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn disk_file_management_create_rename_move_sync_and_smart_preview_service() {
        let root = std::env::temp_dir().join(format!("rawr_diskmgmt_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let photos = root.join("library");
        let cache = root.join("cache");
        std::fs::create_dir_all(&photos).unwrap();

        // Reject invalid folder names (path traversal / slashes / empty).
        assert!(CatalogService::create_subfolder(&photos, "").is_err());
        assert!(CatalogService::create_subfolder(&photos, "..").is_err());
        assert!(CatalogService::create_subfolder(&photos, "a/b").is_err());
        assert!(CatalogService::create_subfolder(&photos, "a\\b").is_err());

        let sub_a = CatalogService::create_subfolder(&photos, "day_one").unwrap();
        let sub_b = CatalogService::create_subfolder(&photos, "selects").unwrap();
        assert!(sub_a.is_dir());
        assert!(sub_b.is_dir());

        let p1 = sub_a.join("SHOT_01.jpg");
        let p2 = sub_a.join("SHOT_02.jpg");
        let vid = sub_a.join("CLIP_01.mp4");
        image::RgbImage::from_pixel(64, 48, image::Rgb([110, 120, 130]))
            .save(&p1)
            .unwrap();
        image::RgbImage::from_pixel(64, 48, image::Rgb([140, 150, 160]))
            .save(&p2)
            .unwrap();
        std::fs::write(&vid, b"dummy mp4").unwrap();

        let svc = CatalogService::new(&cache).unwrap();
        let count = svc.scan_folder(&sub_a).unwrap();
        assert_eq!(count, 3);

        // Video file is indexed with is_video = true.
        let scanned = svc
            .query_scope(
                &CatalogScope::Folder(sub_a.clone()),
                &CatalogFilter::default(),
            )
            .unwrap();
        assert!(
            scanned
                .iter()
                .any(|e| e.file_name == "CLIP_01.mp4" && e.is_video)
        );

        // Add curation sidecars, album, person, stack, and Smart Preview on SHOT_01.jpg.
        svc.update_curation_quick(&p1, |c| {
            c.rating = 5;
            c.title = Some("Cover".to_owned());
        })
        .unwrap();
        let album_id = svc.create_album("Best Of").unwrap();
        svc.add_photos_to_album(album_id, std::slice::from_ref(&p1))
            .unwrap();
        let person_id = svc.create_or_get_person("Maya").unwrap();
        svc.tag_person_on_photos(person_id, std::slice::from_ref(&p1))
            .unwrap();
        svc.build_smart_preview_for(&p1).unwrap();
        assert!(svc.has_smart_preview(&p1));

        // Move SHOT_01.jpg to selects/: sidecars (including .rawrcomp), album, person, and Smart Preview follow!
        let p1_comp = rawr_core::ComposeDocument::sidecar_path_for(&p1);
        std::fs::write(&p1_comp, r#"{"layers":["base"]}"#).unwrap();
        let moved = svc
            .move_photos_to_folder(std::slice::from_ref(&p1), &sub_b)
            .unwrap();
        assert_eq!(moved.len(), 1);
        let moved_p1 = sub_b.join("SHOT_01.jpg");
        let moved_comp = rawr_core::ComposeDocument::sidecar_path_for(&moved_p1);
        assert!(moved_p1.is_file());
        assert!(!p1.exists());
        assert!(!p1_comp.exists());
        assert!(moved_comp.is_file());
        assert_eq!(
            std::fs::read_to_string(&moved_comp).unwrap(),
            r#"{"layers":["base"]}"#
        );
        assert_eq!(load_sidecar(&moved_p1).curation.rating, 5);
        assert_eq!(
            load_sidecar(&moved_p1).curation.title.as_deref(),
            Some("Cover")
        );
        assert!(svc.has_smart_preview(&moved_p1));
        assert_eq!(svc.albums_for_photo(&moved_p1).unwrap(), vec![album_id]);
        assert_eq!(svc.people_for_photo(&moved_p1).unwrap(), vec![person_id]);

        // Rename subfolder `selects` -> `finals`: SQLite paths, album, person & Smart Preview update!
        let renamed_dir = svc.rename_subfolder(&sub_b, "finals").unwrap();
        assert!(renamed_dir.is_dir());
        let final_p1 = renamed_dir.join("SHOT_01.jpg");
        assert!(final_p1.is_file());
        assert!(svc.has_smart_preview(&final_p1));

        let in_album = svc
            .query_scope(&CatalogScope::Album(album_id), &CatalogFilter::default())
            .unwrap();
        assert_eq!(in_album.len(), 1);
        assert_eq!(in_album[0].path, final_p1);
        assert!(in_album[0].has_smart_preview);

        let for_person = svc
            .query_scope(&CatalogScope::Person(person_id), &CatalogFilter::default())
            .unwrap();
        assert_eq!(for_person.len(), 1);
        assert_eq!(for_person[0].path, final_p1);

        // Test offline Smart Preview fallback via CatalogService when master is deleted.
        std::fs::remove_file(&final_p1).unwrap();
        let (resolved, is_proxy) = svc.resolve_editable_path(&final_p1).unwrap();
        assert!(is_proxy);
        assert!(resolved.is_file());

        // Test sync_folder detecting additions and removals on disk.
        let p3 = sub_a.join("SHOT_03.jpg");
        image::RgbImage::from_pixel(32, 32, image::Rgb([10, 20, 30]))
            .save(&p3)
            .unwrap();
        std::fs::remove_file(&p2).unwrap();

        let report = svc.sync_folder(&sub_a).unwrap();
        assert_eq!(report.added, 1);
        assert_eq!(report.removed, 1);
        assert_eq!(report.total, 2); // CLIP_01.mp4 + SHOT_03.jpg

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn publish_service_end_to_end_dirty_tracking_with_sidecars() {
        let root = std::env::temp_dir().join(format!("rawr_pub_svc_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let photos = root.join("shoot");
        let export_dir = root.join("published_web");
        let cache = root.join("cache");
        std::fs::create_dir_all(&photos).unwrap();
        std::fs::create_dir_all(&export_dir).unwrap();

        let p1 = photos.join("IMG_A.jpg");
        let p2 = photos.join("IMG_B.jpg");
        image::RgbImage::from_pixel(32, 24, image::Rgb([100, 110, 120]))
            .save(&p1)
            .unwrap();
        image::RgbImage::from_pixel(32, 24, image::Rgb([130, 140, 150]))
            .save(&p2)
            .unwrap();

        let mut svc = CatalogService::new(&cache).unwrap();
        assert_eq!(svc.open_folder(photos.clone()).unwrap(), 2);

        let service_id = svc
            .create_publish_service("Web Portfolio", &export_dir, r#"{"max_edge":2048}"#)
            .unwrap();
        assert_eq!(
            svc.add_photos_to_publish_service(service_id, &[p1.clone(), p2.clone()])
                .unwrap(),
            2
        );

        // Both photos start as NewToPublish.
        let statuses = svc.publish_service_statuses(service_id).unwrap();
        assert_eq!(statuses.len(), 2);
        assert!(
            statuses
                .iter()
                .all(|(_, st)| *st == PublishItemStatus::NewToPublish)
        );
        assert_eq!(
            svc.count_publish_service_pending_with_sidecars(service_id)
                .unwrap(),
            2
        );

        // Publish IMG_A.jpg with real output file on disk -> UpToDate.
        let out_p1 = export_dir.join("IMG_A.jpg");
        std::fs::write(&out_p1, b"exported-jpeg").unwrap();
        let initial_hash = compute_recipe_hash(load_sidecar(&p1).active_recipe());
        svc.mark_publish_item_published(service_id, &p1, &initial_hash, &out_p1, 1_750_000_001)
            .unwrap();

        let statuses = svc.publish_service_statuses(service_id).unwrap();
        let st_p1 = statuses
            .iter()
            .find(|(item, _)| item.photo_path == p1)
            .unwrap()
            .1;
        let st_p2 = statuses
            .iter()
            .find(|(item, _)| item.photo_path == p2)
            .unwrap()
            .1;
        assert_eq!(st_p1, PublishItemStatus::UpToDate);
        assert_eq!(st_p2, PublishItemStatus::NewToPublish);
        assert_eq!(
            svc.count_publish_service_pending_with_sidecars(service_id)
                .unwrap(),
            1
        );

        // Modify IMG_A's .rawr.json recipe -> automatically becomes ModifiedToRepublish!
        let mut doc = load_sidecar(&p1);
        doc.active_recipe_mut().exposure = 0.85;
        doc.active_recipe_mut().contrast = 12.0;
        svc.persist_sidecar(&p1, &doc).unwrap();

        let statuses = svc.publish_service_statuses(service_id).unwrap();
        let st_p1_dirty = statuses
            .iter()
            .find(|(item, _)| item.photo_path == p1)
            .unwrap()
            .1;
        assert_eq!(st_p1_dirty, PublishItemStatus::ModifiedToRepublish);
        assert_eq!(
            svc.count_publish_service_pending_with_sidecars(service_id)
                .unwrap(),
            2
        );

        // Republish with updated recipe hash -> back to UpToDate.
        let updated_hash = compute_recipe_hash(load_sidecar(&p1).active_recipe());
        assert_ne!(initial_hash, updated_hash);
        svc.mark_publish_item_published(service_id, &p1, &updated_hash, &out_p1, 1_750_000_002)
            .unwrap();
        let statuses = svc.publish_service_statuses(service_id).unwrap();
        let st_p1_clean = statuses
            .iter()
            .find(|(item, _)| item.photo_path == p1)
            .unwrap()
            .1;
        assert_eq!(st_p1_clean, PublishItemStatus::UpToDate);

        // CatalogScope::PublishService query returns both photos.
        let scoped = svc
            .query_scope(
                &CatalogScope::PublishService(service_id),
                &CatalogFilter::default(),
            )
            .unwrap();
        assert_eq!(scoped.len(), 2);

        // Removing IMG_B from catalog index removes it from publish service cleanly.
        svc.remove_indexed(&p2);
        let remaining_scoped = svc
            .query_scope(
                &CatalogScope::PublishService(service_id),
                &CatalogFilter::default(),
            )
            .unwrap();
        assert_eq!(remaining_scoped.len(), 1);
        assert_eq!(remaining_scoped[0].path, p1);
        assert_eq!(
            svc.count_publish_service_pending_with_sidecars(service_id)
                .unwrap(),
            0
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn fs_wake_callback_fires_only_on_relevant_media_changes() {
        use notify::event::{AccessKind, CreateKind, ModifyKind, RemoveKind};
        use std::sync::atomic::AtomicUsize;

        let root = std::env::temp_dir().join(format!("rawr_fswake_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let cache = root.join("cache");
        std::fs::create_dir_all(&cache).unwrap();

        let svc = CatalogService::new(&cache).unwrap();
        let wake_count = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&wake_count);
        svc.set_fs_wake_callback(Some(Arc::new(move || {
            counter.fetch_add(1, Ordering::SeqCst);
        })));

        // Non-media file create should NOT mark dirty or wake.
        let txt_ev = Event {
            kind: notify::EventKind::Create(CreateKind::File),
            paths: vec![root.join("notes.txt")],
            attrs: Default::default(),
        };
        handle_fs_event(&txt_ev, &svc.fs_dirty, &svc.fs_wake);
        assert!(!svc.take_fs_dirty());
        assert_eq!(wake_count.load(Ordering::SeqCst), 0);

        // Read/access event on a RAW file should NOT mark dirty or wake.
        let access_ev = Event {
            kind: notify::EventKind::Access(AccessKind::Open(notify::event::AccessMode::Read)),
            paths: vec![root.join("DSC0001.ARW")],
            attrs: Default::default(),
        };
        handle_fs_event(&access_ev, &svc.fs_dirty, &svc.fs_wake);
        assert!(!svc.take_fs_dirty());
        assert_eq!(wake_count.load(Ordering::SeqCst), 0);

        // Create, modify, and remove events on supported media MUST mark dirty and wake.
        for kind in [
            notify::EventKind::Create(CreateKind::File),
            notify::EventKind::Modify(ModifyKind::Any),
            notify::EventKind::Remove(RemoveKind::File),
        ] {
            let ev = Event {
                kind,
                paths: vec![root.join("DSC0001.ARW")],
                attrs: Default::default(),
            };
            handle_fs_event(&ev, &svc.fs_dirty, &svc.fs_wake);
            assert!(svc.take_fs_dirty());
            assert!(!svc.take_fs_dirty());
        }
        assert_eq!(wake_count.load(Ordering::SeqCst), 3);

        // Clearing the wake callback stops invocations while still setting fs_dirty.
        svc.set_fs_wake_callback(None);
        let ev = Event {
            kind: notify::EventKind::Create(CreateKind::File),
            paths: vec![root.join("IMG_0002.CR3")],
            attrs: Default::default(),
        };
        handle_fs_event(&ev, &svc.fs_dirty, &svc.fs_wake);
        assert!(svc.take_fs_dirty());
        assert_eq!(wake_count.load(Ordering::SeqCst), 3);

        // External sidecar edits (.xmp, .rawr.json, .rawrcomp) MUST trigger is_fs_change_event.
        for sidecar_name in ["DSC0001.xmp", "DSC0001.rawr.json", "DSC0001.ARW.rawrcomp"] {
            let ev = Event {
                kind: notify::EventKind::Modify(ModifyKind::Any),
                paths: vec![root.join(sidecar_name)],
                attrs: Default::default(),
            };
            assert!(
                is_fs_change_event(&ev),
                "{sidecar_name} should trigger fs change event"
            );
        }

        // Atomic write temp/backup files MUST be ignored by is_fs_change_event.
        for temp_name in [
            "DSC0001.xmp.1234.0.rawr_tmp",
            "DSC0001.xmp.rawr_tmp",
            ".rawr_ren_1234_0_0_DSC0001.tmp",
            "DSC0001.xmp.1234.0.bak",
        ] {
            let ev = Event {
                kind: notify::EventKind::Create(CreateKind::File),
                paths: vec![root.join(temp_name)],
                attrs: Default::default(),
            };
            assert!(
                !is_fs_change_event(&ev),
                "{temp_name} must be ignored by fs watcher"
            );
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn incremental_scan_reuses_cached_exif_while_picking_up_sidecar_changes() {
        let root = std::env::temp_dir().join(format!("rawr_inc_scan_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let photos = root.join("shoot");
        let cache = root.join("cache");
        std::fs::create_dir_all(&photos).unwrap();

        let img = photos.join("FRAME_01.jpg");
        image::RgbImage::from_pixel(32, 24, image::Rgb([80, 100, 120]))
            .save(&img)
            .unwrap();

        let svc = CatalogService::new(&cache).unwrap();
        assert_eq!(svc.scan_folder(&photos).unwrap(), 1);

        // Seed synthetic cached EXIF directly in SQLite for the unchanged (file_size, mtime_unix).
        let mut entry = svc
            .query_scope(
                &CatalogScope::Folder(photos.clone()),
                &CatalogFilter::default(),
            )
            .unwrap()
            .pop()
            .unwrap();
        entry.camera_model = Some("Cached Camera X100".to_owned());
        entry.iso = Some(800);
        svc.db().upsert_entry(&entry).unwrap();

        // Write an external sidecar rating update without touching the photo's size/mtime.
        let mut sc = SidecarDocument::default();
        sc.curation.rating = 5;
        save_sidecar(&img, &sc).unwrap();

        // Rescan must reuse cached EXIF while still reflecting the new sidecar rating!
        assert_eq!(svc.scan_folder(&photos).unwrap(), 1);
        let rescanned = svc
            .query_scope(
                &CatalogScope::Folder(photos.clone()),
                &CatalogFilter::default(),
            )
            .unwrap();
        assert_eq!(rescanned.len(), 1);
        assert_eq!(
            rescanned[0].camera_model.as_deref(),
            Some("Cached Camera X100")
        );
        assert_eq!(rescanned[0].iso, Some(800));
        assert_eq!(rescanned[0].rating, 5);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn scan_folder_recursive_prunes_deleted_subdirectories() {
        let root =
            std::env::temp_dir().join(format!("rawr_rec_prune_subdir_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let photos = root.join("shoot");
        let sub = photos.join("deleted_sub");
        let cache = root.join("cache");
        std::fs::create_dir_all(&sub).unwrap();

        let p_root = photos.join("ROOT.jpg");
        let p_sub = sub.join("SUB.jpg");
        image::RgbImage::from_pixel(16, 16, image::Rgb([100, 110, 120]))
            .save(&p_root)
            .unwrap();
        image::RgbImage::from_pixel(16, 16, image::Rgb([130, 140, 150]))
            .save(&p_sub)
            .unwrap();

        let svc = CatalogService::new(&cache).unwrap();
        assert_eq!(svc.scan_folder_recursive(&photos).unwrap(), 2);
        assert_eq!(svc.count_all_photos().unwrap(), 2);

        // Delete the entire subdirectory on disk and re-scan recursively.
        std::fs::remove_dir_all(&sub).unwrap();
        assert_eq!(svc.scan_folder_recursive(&photos).unwrap(), 1);
        assert_eq!(svc.count_all_photos().unwrap(), 1);

        let remaining = svc
            .query_scope(
                &CatalogScope::FolderRecursive(photos.clone()),
                &CatalogFilter::default(),
            )
            .unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].file_name, "ROOT.jpg");

        let _ = std::fs::remove_dir_all(&root);
    }
}
