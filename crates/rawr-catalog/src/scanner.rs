//! Strict filesystem folder scanning, parallel disk-to-entry indexing with cached EXIF reuse,
//! folder synchronization, and live OS filesystem watching.

use crate::db::{CachedFolderExif, normalize_path_key};
use crate::sidecar::load_sidecar;
use crate::smart_previews;
use crate::{CatalogEntry, CatalogService, DbError, FolderSyncReport, FsWakeCallback};
use notify::{Event, RecursiveMode, Watcher};
use rawr_decode::{QuickExif, extract_quick_exif, is_supported_media, is_video_file};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::UNIX_EPOCH;
use tracing::{info, warn};

impl CatalogService {
    /// Scans `folder` immediately (no forced import!), syncs sidecars & EXIF into SQLite,
    /// and attaches a live OS filesystem watcher.
    pub fn open_folder(&mut self, folder: PathBuf) -> Result<usize, DbError> {
        let count = self.scan_folder(&folder)?;
        info!("Opened folder {:?} ({count} supported photos)", folder);
        self.watch_indexed_folder(folder);
        Ok(count)
    }

    /// Activate a folder whose scan has already committed on a background connection.
    pub fn watch_indexed_folder(&mut self, folder: PathBuf) {
        self.attach_watcher(&folder);
        self.active_folder = Some(folder);
    }

    /// Re-scans a folder on disk and updates the SQLite index from sidecars & EXIF headers.
    ///
    /// Propagates directory/entry I/O errors and never prunes indexed photos unless the
    /// directory was enumerated completely without errors.
    pub fn scan_folder(&self, folder: &Path) -> Result<usize, DbError> {
        self.scan_folder_with(folder, read_dir_entries_strict)
    }

    fn scan_folder_with<F>(&self, folder: &Path, mut read_dir_fn: F) -> Result<usize, DbError>
    where
        F: FnMut(&Path) -> Result<Vec<ScannedDirEntry>, DbError>,
    {
        let _scan_lock = self.try_lock_scan_shared()?;
        let scan_gen = self.db.current_photos_write_generation()?;
        let entries_on_disk = read_dir_fn(folder)?;
        let mut media_paths = Vec::new();
        let mut excluded_prefixes = Vec::new();
        for entry in entries_on_disk {
            match entry.kind {
                ScannedEntryKind::File if is_supported_media(&entry.path) => {
                    media_paths.push(entry.path);
                }
                ScannedEntryKind::ExcludedDirectory => {
                    excluded_prefixes.push(entry.path);
                }
                _ => {}
            }
        }

        // Preload cached EXIF metadata for unchanged files so rescans skip RAW header parsing
        // while still re-reading sidecars for external rating/edit changes.
        let cached_exif = self.db.load_folder_exif_cache(folder, false)?;

        // Parse sidecars, quick EXIF headers (when changed) & filesystem stat in parallel.
        let cache_root = &self.cache_root;
        let built: Result<Vec<(CatalogEntry, u32)>, DbError> = media_paths
            .par_iter()
            .map(|path| build_entry_from_disk_strict(cache_root, folder, path, Some(&cached_exif)))
            .collect();
        let entries = built?;

        let keep_paths: HashSet<PathBuf> = media_paths.into_iter().collect();
        self.db.sync_folder_entries_and_prune(
            folder,
            false,
            &entries,
            &keep_paths,
            &excluded_prefixes,
            Some(scan_gen),
        )?;
        Ok(entries.len())
    }

    /// Recursively scans `folder` and all non-hidden, non-symlink subdirectories into the
    /// SQLite index in a single bulk WAL transaction, pruning deleted files and deleted
    /// subdirectories **only** when complete recursive enumeration succeeds without I/O errors
    /// and without deleting rows inside excluded (hidden or symlinked) subtrees.
    pub fn scan_folder_recursive(&self, folder: &Path) -> Result<usize, DbError> {
        self.scan_folder_recursive_with(folder, read_dir_entries_strict)
    }

    pub(crate) fn scan_folder_recursive_with<F>(
        &self,
        folder: &Path,
        mut read_dir_fn: F,
    ) -> Result<usize, DbError>
    where
        F: FnMut(&Path) -> Result<Vec<ScannedDirEntry>, DbError>,
    {
        let _scan_lock = self.try_lock_scan_shared()?;
        let scan_gen = self.db.current_photos_write_generation()?;
        let mut folders_to_scan: Vec<(PathBuf, Vec<PathBuf>)> = Vec::new();
        let mut excluded_prefixes: Vec<PathBuf> = Vec::new();
        collect_folder_media_recursive_strict(
            folder,
            &mut read_dir_fn,
            &mut folders_to_scan,
            &mut excluded_prefixes,
        )?;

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
        let built: Result<Vec<(CatalogEntry, u32)>, DbError> = all_items
            .par_iter()
            .map(|(dir, path)| {
                build_entry_from_disk_strict(cache_root, dir, path, Some(&cached_exif))
            })
            .collect();
        let entries = built?;

        let keep_paths: HashSet<PathBuf> = folders_to_scan
            .into_iter()
            .flat_map(|(_, files)| files)
            .collect();
        self.db.sync_folder_entries_and_prune(
            folder,
            true,
            &entries,
            &keep_paths,
            &excluded_prefixes,
            Some(scan_gen),
        )?;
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

pub(crate) fn is_fs_change_event(ev: &Event) -> bool {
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

pub(crate) fn handle_fs_event(
    ev: &Event,
    dirty: &AtomicBool,
    wake: &Mutex<Option<FsWakeCallback>>,
) {
    if is_fs_change_event(ev) {
        dirty.store(true, Ordering::Release);
        let cb = wake.lock().ok().and_then(|slot| slot.clone());
        if let Some(cb) = cb {
            cb();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScannedEntryKind {
    File,
    Directory,
    /// Symlinked directory / junction: intentionally not descended to prevent cycles, and
    /// preserved as an excluded prefix so any pre-existing catalog rows beneath it survive.
    ExcludedDirectory,
    Other,
}

#[derive(Debug, Clone)]
pub(crate) struct ScannedDirEntry {
    pub(crate) path: PathBuf,
    pub(crate) kind: ScannedEntryKind,
}

/// Strictly enumerates a directory without silently discarding I/O errors or following
/// symlinked directories (preventing symlink cycles during recursive folder scans), while
/// still indexing symlinks that resolve to regular media files.
pub(crate) fn read_dir_entries_strict(folder: &Path) -> Result<Vec<ScannedDirEntry>, DbError> {
    let read_dir = std::fs::read_dir(folder).map_err(|source| DbError::Io {
        path: folder.to_path_buf(),
        source,
    })?;
    let mut out = Vec::new();
    for entry_res in read_dir {
        let entry = entry_res.map_err(|source| DbError::Io {
            path: folder.to_path_buf(),
            source,
        })?;
        let path = entry.path();
        let file_type = entry.file_type().map_err(|source| DbError::Io {
            path: path.clone(),
            source,
        })?;
        let kind = if file_type.is_symlink() {
            // Follow symlinks ONLY for metadata classification: regular file symlinks are
            // indexed normally; directory symlinks/junctions are excluded without descent
            // and protected from pruning.
            match std::fs::metadata(&path) {
                Ok(target_meta) if target_meta.is_file() => ScannedEntryKind::File,
                Ok(target_meta) if target_meta.is_dir() => ScannedEntryKind::ExcludedDirectory,
                Ok(_) => ScannedEntryKind::Other,
                // Protect dangling symlinks (e.g., temporarily offline removable/network targets)
                // as excluded prefixes so previously indexed files/subtrees beneath them are never pruned.
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    ScannedEntryKind::ExcludedDirectory
                }
                Err(source) => {
                    return Err(DbError::Io {
                        path: path.clone(),
                        source,
                    });
                }
            }
        } else if file_type.is_dir() {
            ScannedEntryKind::Directory
        } else if file_type.is_file() {
            ScannedEntryKind::File
        } else {
            ScannedEntryKind::Other
        };
        out.push(ScannedDirEntry { path, kind });
    }
    Ok(out)
}

fn collect_folder_media_recursive_strict<F>(
    folder: &Path,
    read_dir_fn: &mut F,
    out: &mut Vec<(PathBuf, Vec<PathBuf>)>,
    excluded_prefixes: &mut Vec<PathBuf>,
) -> Result<(), DbError>
where
    F: FnMut(&Path) -> Result<Vec<ScannedDirEntry>, DbError>,
{
    let dir_entries = read_dir_fn(folder)?;
    let mut media_paths = Vec::new();
    let mut subdirs = Vec::new();
    for entry in dir_entries {
        match entry.kind {
            ScannedEntryKind::File => {
                if is_supported_media(&entry.path) {
                    media_paths.push(entry.path);
                }
            }
            ScannedEntryKind::Directory => {
                let is_hidden = entry
                    .path
                    .file_name()
                    .map(|n| n.to_string_lossy().starts_with('.'))
                    .unwrap_or(false);
                if is_hidden {
                    excluded_prefixes.push(entry.path);
                } else {
                    subdirs.push(entry.path);
                }
            }
            ScannedEntryKind::ExcludedDirectory => {
                excluded_prefixes.push(entry.path);
            }
            ScannedEntryKind::Other => {}
        }
    }
    subdirs.sort();
    out.push((folder.to_path_buf(), media_paths));
    for sub in subdirs {
        collect_folder_media_recursive_strict(&sub, read_dir_fn, out, excluded_prefixes)?;
    }
    Ok(())
}

fn build_entry_from_disk_strict(
    cache_root: &Path,
    folder: &Path,
    path: &Path,
    cached_exif: Option<&HashMap<String, CachedFolderExif>>,
) -> Result<(CatalogEntry, u32), DbError> {
    let meta = std::fs::metadata(path).map_err(|source| DbError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(build_entry_with_metadata(
        cache_root,
        folder,
        path,
        &meta,
        cached_exif,
    ))
}

fn build_entry_from_disk(
    cache_root: &Path,
    folder: &Path,
    path: &Path,
    cached_exif: Option<&HashMap<String, CachedFolderExif>>,
) -> Option<(CatalogEntry, u32)> {
    let meta = std::fs::metadata(path).ok()?;
    Some(build_entry_with_metadata(
        cache_root,
        folder,
        path,
        &meta,
        cached_exif,
    ))
}

fn build_entry_with_metadata(
    cache_root: &Path,
    folder: &Path,
    path: &Path,
    meta: &std::fs::Metadata,
    cached_exif: Option<&HashMap<String, CachedFolderExif>>,
) -> (CatalogEntry, u32) {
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

    (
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
    )
}
