//! In-app disk folder & file management operations that keep SQLite relationships, sidecars,
//! AI caches, and Smart Previews synchronized transactionally across renames and moves.

pub(crate) use crate::ai_relocation::{
    StagedAiMigration, cleanup_staged_ai_migrations, commit_staged_ai_migrations,
    enforce_xmp_precedence_checks, snapshot_xmp_precedence, stage_ai_caches_for_relocation,
};
pub(crate) use crate::sidecar_ownership::{
    DirectorySnapshot, IncomingMediaPlan, PlannedSidecarDest, collect_owned_source_sidecars_strict,
    normalized_move_key, validate_final_directory_state,
};
use crate::{CatalogService, DbError, smart_previews};
use rawr_decode::is_supported_media;
use rawr_platform::MoveNoClobberError;
use rawr_platform::ai_cache::canonicalize_media_identity;
use std::collections::{HashMap, HashSet};
use std::path::{Component, Path, PathBuf};

#[derive(Debug, thiserror::Error)]
pub enum RelocationError {
    #[error("Relocation cancelled")]
    Cancelled,
    #[error("Catalog relocation failed: {0}")]
    Catalog(#[from] DbError),
    #[error("{0}")]
    Preflight(String),
    #[error("{0} (rolled back filesystem changes)")]
    RolledBack(String),
    #[error("{0}; INCOMPLETE ROLLBACK (staged AI caches preserved): {1}")]
    IncompleteRollback(String, String),
    #[error("Failed to rename folder '{path}': {source}")]
    RenameFolder {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

impl From<String> for RelocationError {
    fn from(message: String) -> Self {
        Self::Preflight(message)
    }
}

/// Committed result of a media move or batch rename operation.
///
/// `moved_pairs` always reflects the files that have already been committed on disk and in
/// SQLite. `warnings` is non-empty when post-commit AI cache sidecar synchronization failed
/// (in which case both old and new `.rawrai` generations are preserved on disk and callers
/// must still synchronize active session paths while surfacing the warning to the user).
#[derive(Debug, Clone, Default)]
pub struct RelocationOutcome {
    pub moved_pairs: Vec<(PathBuf, PathBuf)>,
    pub warnings: Vec<String>,
}

/// Committed result of renaming a subfolder on disk and in the catalog.
#[derive(Debug, Clone)]
pub struct FolderRenameOutcome {
    pub new_dir: PathBuf,
    pub moved_pairs: Vec<(PathBuf, PathBuf)>,
    pub warnings: Vec<String>,
}

/// Failure classification returned by [`move_recorded`] / [`record_move_result`] so callers
/// know whether a move left an uncleaned duplicate copy on disk (forcing `IncompleteRollback`).
#[derive(Debug)]
pub(crate) struct RecordedMoveFailure {
    pub(crate) message: String,
    pub(crate) orphaned_dest: Option<PathBuf>,
}

pub(crate) fn path_exists_strict(path: &Path) -> Result<bool, String> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(format!("Cannot inspect '{}': {err}", path.display())),
    }
}

/// Verifies `path` is an existing regular file (explicitly rejecting symlinks, directories,
/// and missing entries so relocations never break symlink targets or AI cache ownership).
pub(crate) fn ensure_regular_source_media(path: &Path) -> Result<(), RelocationError> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_file() => Ok(()),
        Ok(meta) if meta.file_type().is_symlink() => Err(RelocationError::Preflight(format!(
            "Refusing to relocate symlinked photo '{}'",
            path.display()
        ))),
        Ok(_) => Err(RelocationError::Preflight(format!(
            "Source path is not a regular file: '{}'",
            path.display()
        ))),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Err(RelocationError::Preflight(
            format!("Source file does not exist: '{}'", path.display()),
        )),
        Err(err) => Err(RelocationError::Preflight(format!(
            "Cannot inspect source file '{}': {err}",
            path.display()
        ))),
    }
}

pub(crate) fn move_recorded(
    src: &Path,
    dst: &Path,
    moved: &mut Vec<(PathBuf, PathBuf)>,
) -> Result<(), RecordedMoveFailure> {
    record_move_result(
        src,
        dst,
        moved,
        rawr_platform::move_file_no_clobber(src, dst),
    )
}

pub(crate) fn record_move_result(
    src: &Path,
    dst: &Path,
    moved: &mut Vec<(PathBuf, PathBuf)>,
    result: Result<(), MoveNoClobberError>,
) -> Result<(), RecordedMoveFailure> {
    match result {
        Ok(()) => {
            moved.push((src.to_owned(), dst.to_owned()));
            Ok(())
        }
        Err(MoveNoClobberError::BeforeMove(err)) => Err(RecordedMoveFailure {
            message: format!(
                "Failed to move '{}' to '{}': {err}",
                src.display(),
                dst.display()
            ),
            orphaned_dest: None,
        }),
        Err(MoveNoClobberError::AfterMoveDurability(err)) => {
            moved.push((src.to_owned(), dst.to_owned()));
            Err(RecordedMoveFailure {
                message: format!(
                    "Failed to sync move '{}' to '{}': {err}",
                    src.display(),
                    dst.display()
                ),
                orphaned_dest: None,
            })
        }
        Err(MoveNoClobberError::AfterCopyOrphanedDest { source, cleanup }) => {
            // Source is STILL intact; do NOT push `(src, dst)` onto `moved` (reversing onto an
            // existing source would fail). Record `orphaned_dest` so rollback reports incomplete.
            Err(RecordedMoveFailure {
                message: format!(
                    "Failed to move '{}' to '{}': {source} (orphaned copy cleanup failed: {cleanup})",
                    src.display(),
                    dst.display()
                ),
                orphaned_dest: Some(dst.to_owned()),
            })
        }
    }
}

/// Rolls back completed `(orig, moved_dst)` filesystem moves in reverse order, returning
/// explicit diagnostics for every move that failed to restore so callers never swallow
/// partial rollback failures or delete staged caches prematurely.
pub(crate) fn rollback_moves_checked(moved: &[(PathBuf, PathBuf)]) -> Result<(), Vec<String>> {
    let mut errs = Vec::new();
    for (orig, moved_dst) in moved.iter().rev() {
        if let Err(err) = rawr_platform::move_file_no_clobber(moved_dst, orig) {
            errs.push(format!(
                "rollback from '{1}' to '{0}' failed: {err}",
                orig.display(),
                moved_dst.display()
            ));
        }
    }
    if errs.is_empty() { Ok(()) } else { Err(errs) }
}

/// Plans transactional Smart Preview moves for a set of `(old_photo, new_photo)` pairs,
/// rejecting any unowned pre-existing destination preview even when the incoming photo lacks
/// a Smart Preview (so offline fallback can never display a stale wrong photograph).
pub(crate) fn plan_smart_preview_moves(
    cache_root: &Path,
    pairs: &[(PathBuf, PathBuf)],
) -> Result<Vec<(PathBuf, PathBuf)>, RelocationError> {
    let mut vacated = HashSet::<String>::new();
    let mut existing_sources = Vec::<(PathBuf, PathBuf)>::new();
    let mut all_dests = Vec::<PathBuf>::new();

    for (old_p, new_p) in pairs {
        let old_proxy = smart_previews::smart_preview_path(cache_root, old_p);
        let new_proxy = smart_previews::smart_preview_path(cache_root, new_p);
        if old_proxy == new_proxy {
            continue;
        }
        all_dests.push(new_proxy.clone());
        if path_exists_strict(&old_proxy)? {
            vacated.insert(normalized_move_key(&old_proxy));
            existing_sources.push((old_proxy, new_proxy));
        }
    }

    let mut reserved_dests = HashSet::<String>::new();
    for new_proxy in &all_dests {
        let key = normalized_move_key(new_proxy);
        if !reserved_dests.insert(key.clone())
            || (path_exists_strict(new_proxy)? && !vacated.contains(&key))
        {
            return Err(RelocationError::Preflight(format!(
                "Destination Smart Preview already exists or collides in batch: '{}'",
                new_proxy.display()
            )));
        }
    }
    Ok(existing_sources)
}

fn collect_media_under_dir_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let rd = std::fs::read_dir(dir)
        .map_err(|e| format!("Failed to read folder '{}': {e}", dir.display()))?;
    for entry_res in rd {
        let entry = entry_res
            .map_err(|e| format!("Failed to read entry inside '{}': {e}", dir.display()))?;
        let path = entry.path();
        let ft = entry
            .file_type()
            .map_err(|e| format!("Failed to inspect '{}': {e}", path.display()))?;
        if ft.is_symlink() {
            if is_supported_media(&path) {
                return Err(format!(
                    "Refusing to rename folder containing symlinked photo '{}'",
                    path.display()
                ));
            }
            continue;
        }
        if ft.is_dir() {
            collect_media_under_dir_recursive(&path, out)?;
        } else if ft.is_file() && is_supported_media(&path) {
            out.push(path);
        }
    }
    Ok(())
}

impl CatalogService {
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
        let keyed: Vec<(String, PathBuf)> = pairs
            .iter()
            .map(|(old_p, new_p)| (old_p.to_string_lossy().into_owned(), new_p.clone()))
            .collect();
        self.db
            .rename_paths_batch_keyed_verified(&keyed, two_phase, None)?;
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

    // ── In-App Disk File Management ──────────────────────────────────────────

    /// Creates a new immediate subfolder inside `parent`, rejecting path traversal or slashes.
    pub fn create_subfolder(parent: &Path, name: &str) -> std::io::Result<PathBuf> {
        let clean = validate_single_folder_name(name)
            .map_err(|msg| std::io::Error::new(std::io::ErrorKind::InvalidInput, msg))?;
        let target = parent.join(clean);
        std::fs::create_dir(&target)?;
        Ok(target)
    }

    /// Renames `old_dir` on disk to `new_name` within its parent directory and updates all
    /// SQLite `photos`, `collection_items`, `photo_people`, `publish_items`, AI caches, and
    /// Smart Previews transactionally while holding the cross-connection relocation lock.
    pub fn rename_subfolder(
        &self,
        old_dir: &Path,
        new_name: &str,
    ) -> Result<FolderRenameOutcome, RelocationError> {
        let _reloc_lock = self.lock_relocation_exclusive()?;

        let clean = validate_single_folder_name(new_name)?;
        let old_meta = std::fs::symlink_metadata(old_dir).map_err(|e| {
            RelocationError::Preflight(format!(
                "Source folder does not exist or cannot be inspected '{}': {e}",
                old_dir.display()
            ))
        })?;
        if old_meta.file_type().is_symlink() {
            return Err(RelocationError::Preflight(format!(
                "Refusing to rename symlinked folder '{}'",
                old_dir.display()
            )));
        }
        if !old_meta.file_type().is_dir() {
            return Err(RelocationError::Preflight(format!(
                "Source path is not a folder: '{}'",
                old_dir.display()
            )));
        }
        let parent = old_dir
            .parent()
            .ok_or_else(|| format!("Cannot rename root folder '{}'", old_dir.display()))?;
        let new_dir = parent.join(clean);
        if old_dir == new_dir {
            return Ok(FolderRenameOutcome {
                new_dir,
                moved_pairs: Vec::new(),
                warnings: Vec::new(),
            });
        }

        let same_case_insensitive = cfg!(any(target_os = "windows", target_os = "macos"))
            && old_dir
                .to_string_lossy()
                .eq_ignore_ascii_case(&new_dir.to_string_lossy());
        if path_exists_strict(&new_dir)? && !same_case_insensitive {
            return Err(RelocationError::Preflight(format!(
                "Destination folder already exists: '{}'",
                new_dir.display()
            )));
        }

        // 1. Build physical on-disk inventory FIRST (rejecting symlinked media files) so
        //    indexed path aliases can never suppress a valid physical file.
        let mut physical_media = Vec::new();
        collect_media_under_dir_recursive(old_dir, &mut physical_media)?;
        physical_media.sort();

        // 2. Associate ALL indexed catalog rows beneath `old_dir` (including aliases),
        //    detecting duplicate catalog rows pointing to the same physical file.
        let indexed_under = self.db.list_folder_paths_canonical_under(old_dir)?;
        let mut canon_to_stored = HashMap::<PathBuf, String>::new();
        let mut expected_indexed = HashSet::<String>::new();
        for (stored, canon) in indexed_under {
            if let Some(prev) = canon_to_stored.insert(canon.clone(), stored.clone()) {
                return Err(RelocationError::Preflight(format!(
                    "Multiple catalog rows alias the same photo under '{}': '{prev}' and '{stored}'",
                    old_dir.display()
                )));
            }
            expected_indexed.insert(stored);
        }
        if let Some((stored, _)) = self
            .db
            .list_folder_paths_canonical_under(&new_dir)?
            .into_iter()
            .find(|(stored, _)| !expected_indexed.contains(stored))
        {
            return Err(RelocationError::Preflight(format!(
                "Destination folder '{}' already has an indexed catalog entry ('{stored}')",
                new_dir.display()
            )));
        }

        // 3. Validate sidecar ownership per subdirectory and stage migrated AI caches BEFORE
        //    renaming the directory on disk.
        let mut by_subdir = HashMap::<PathBuf, Vec<PathBuf>>::new();
        for media in &physical_media {
            if let Some(dir) = media.parent() {
                by_subdir
                    .entry(dir.to_path_buf())
                    .or_default()
                    .push(media.clone());
            }
        }

        let mut staged_ai = Vec::new();
        let mut all_pairs = Vec::with_capacity(physical_media.len());
        let mut db_keyed_pairs = Vec::<(String, PathBuf)>::new();
        let mut matched_stored = HashSet::<String>::new();

        for (subdir, files) in &by_subdir {
            let snap = DirectorySnapshot::scan(subdir).map_err(|e| {
                RelocationError::Preflight(format!(
                    "Failed to inspect folder '{}': {e}",
                    subdir.display()
                ))
            })?;
            let relocating_keys: HashSet<String> =
                files.iter().map(|p| normalized_move_key(p)).collect();
            let mut incoming_plans = Vec::with_capacity(files.len());
            let mut vacated_sc_keys = HashSet::<String>::new();

            for old_photo in files {
                let rel = old_photo.strip_prefix(old_dir).map_err(|e| {
                    RelocationError::Preflight(format!(
                        "Failed to compute relative path for '{}': {e}",
                        old_photo.display()
                    ))
                })?;
                let new_photo = new_dir.join(rel);
                let old_canon = canonicalize_media_identity(old_photo);
                let migration = (|| -> Result<Option<StagedAiMigration>, String> {
                    let owned = collect_owned_source_sidecars_strict(
                        old_photo,
                        &new_photo,
                        &snap,
                        &relocating_keys,
                        true,
                    )?;
                    let mut exact = Vec::with_capacity(owned.len());
                    let mut planned_scs = Vec::with_capacity(owned.len());
                    for sc in &owned {
                        vacated_sc_keys.insert(normalized_move_key(&sc.src_path));
                        let sc_rel = sc
                            .src_path
                            .strip_prefix(old_dir)
                            .map_err(|e| e.to_string())?;
                        exact.push((sc.src_path.clone(), new_dir.join(sc_rel)));
                        planned_scs.push(PlannedSidecarDest {
                            dst_path: sc.src_path.clone(),
                            is_stem_only: sc.is_stem_only,
                        });
                    }
                    incoming_plans.push(IncomingMediaPlan {
                        dst_media: old_photo.clone(),
                        sidecars: planned_scs,
                    });
                    stage_ai_caches_for_relocation(
                        Some(&self.ai_cache_dir),
                        old_photo,
                        &old_canon,
                        &new_photo,
                        exact.iter().map(|(s, d)| (s, d)),
                    )
                })();
                match migration {
                    Ok(Some(m)) => staged_ai.push(m),
                    Ok(None) => {}
                    Err(err) => {
                        cleanup_staged_ai_migrations(&self.ai_cache_dir, &staged_ai);
                        return Err(err.into());
                    }
                }
                let reported_old = if let Some(stored_key) = canon_to_stored.get(&old_canon) {
                    matched_stored.insert(stored_key.clone());
                    db_keyed_pairs.push((stored_key.clone(), new_photo.clone()));
                    PathBuf::from(stored_key)
                } else {
                    old_photo.clone()
                };
                all_pairs.push((reported_old, new_photo));
            }

            if let Err(err) = validate_final_directory_state(
                subdir,
                &snap,
                &relocating_keys,
                &vacated_sc_keys,
                &incoming_plans,
                true,
            ) {
                cleanup_staged_ai_migrations(&self.ai_cache_dir, &staged_ai);
                return Err(err.into());
            }
        }

        // Remap any remaining indexed rows (e.g. offline photos whose master wasn't on disk).
        let old_dir_canon = canonicalize_media_identity(old_dir);
        for (canon, stored_key) in &canon_to_stored {
            if matched_stored.contains(stored_key) {
                continue;
            }
            let rel = canon.strip_prefix(&old_dir_canon).map_err(|_| {
                cleanup_staged_ai_migrations(&self.ai_cache_dir, &staged_ai);
                RelocationError::Preflight(format!(
                    "Indexed path '{stored_key}' could not be remapped under '{}'",
                    old_dir.display()
                ))
            })?;
            let new_photo = new_dir.join(rel);
            all_pairs.push((PathBuf::from(stored_key), new_photo.clone()));
            db_keyed_pairs.push((stored_key.clone(), new_photo));
        }

        // 4. Plan transactional Smart Preview moves (also guarding unowned destination previews).
        let preview_moves = match plan_smart_preview_moves(&self.cache_root, &all_pairs) {
            Ok(moves) => moves,
            Err(err) => {
                cleanup_staged_ai_migrations(&self.ai_cache_dir, &staged_ai);
                return Err(err);
            }
        };

        // 5. Invalidate any overlapping scan snapshot before touching disk.
        if let Err(e) = self.db.bump_photos_write_generation() {
            cleanup_staged_ai_migrations(&self.ai_cache_dir, &staged_ai);
            return Err(e.into());
        }
        self.check_relocation_cancel()
            .inspect_err(|_| cleanup_staged_ai_migrations(&self.ai_cache_dir, &staged_ai))?;

        if let Err(source) = std::fs::rename(old_dir, &new_dir) {
            cleanup_staged_ai_migrations(&self.ai_cache_dir, &staged_ai);
            return Err(RelocationError::RenameFolder {
                path: old_dir.to_owned(),
                source,
            });
        }

        // Move Smart Previews transactionally (2-phase via temp files so case-only swaps work).
        let mut completed_proxy_moves = Vec::new();
        for (old_proxy, new_proxy) in &preview_moves {
            if let Some(parent) = new_proxy.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            if let Err(fail) = move_recorded(old_proxy, new_proxy, &mut completed_proxy_moves) {
                return Err(finish_failed_subfolder_rename(
                    &self.ai_cache_dir,
                    old_dir,
                    &new_dir,
                    &completed_proxy_moves,
                    &staged_ai,
                    fail.message,
                    fail.orphaned_dest.is_some(),
                ));
            }
        }

        let db_res = if !db_keyed_pairs.is_empty() {
            self.db.rename_paths_batch_keyed_verified(
                &db_keyed_pairs,
                true,
                Some(&expected_indexed),
            )
        } else {
            Ok(())
        };
        if let Err(e) = db_res {
            return Err(finish_failed_subfolder_rename(
                &self.ai_cache_dir,
                old_dir,
                &new_dir,
                &completed_proxy_moves,
                &staged_ai,
                format!("Failed to update catalog for '{}': {e}", old_dir.display()),
                false,
            ));
        }

        let warnings = commit_staged_ai_migrations(&self.ai_cache_dir, staged_ai, true);
        Ok(FolderRenameOutcome {
            new_dir,
            moved_pairs: all_pairs,
            warnings,
        })
    }

    /// Moves media files along with ALL their owned `.xmp`, `.rawr.json`, and `.rawrcomp`
    /// sidecars and Smart Previews into `dest_dir` using non-replacing filesystem operations,
    /// pre-staged AI cache migration, and atomic SQLite updates with verified rollback on failure.
    pub fn move_photos_to_folder(
        &self,
        paths: &[PathBuf],
        dest_dir: &Path,
    ) -> Result<RelocationOutcome, RelocationError> {
        if !dest_dir.exists() {
            std::fs::create_dir_all(dest_dir).map_err(|e| {
                format!(
                    "Failed to create destination folder '{}': {e}",
                    dest_dir.display()
                )
            })?;
        }
        if !dest_dir.is_dir() {
            return Err(RelocationError::Preflight(format!(
                "Destination is not a folder: '{}'",
                dest_dir.display()
            )));
        }

        let pairs = paths
            .iter()
            .map(|src| {
                let name = src
                    .file_name()
                    .ok_or_else(|| format!("Invalid source file path: '{}'", src.display()))?;
                Ok::<_, RelocationError>((src.clone(), dest_dir.join(name)))
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.move_photo_pairs(&pairs, Some(&self.ai_cache_dir))
    }

    pub(crate) fn move_photo_pairs(
        &self,
        pairs: &[(PathBuf, PathBuf)],
        ai_cache_dir: Option<&Path>,
    ) -> Result<RelocationOutcome, RelocationError> {
        let _reloc_lock = self.lock_relocation_exclusive()?;
        if ai_cache_dir.is_some_and(|dir| dir != self.ai_cache_dir) {
            return Err(RelocationError::Preflight(
                "AI cache directory differs from the active catalog".into(),
            ));
        }

        struct PlannedFolderMove {
            src: PathBuf,
            old_canon: PathBuf,
            dst: PathBuf,
            stored_db_key: Option<String>,
            sidecars: Vec<(PathBuf, PathBuf)>,
        }

        // 1. Validate every source is a regular file (rejecting symlinks) and classify
        //    unchanged vs moving entries.
        let mut moving_pairs = Vec::new();
        let mut already_in_place = Vec::new();
        for (src, dst) in pairs {
            ensure_regular_source_media(src)?;
            if canonicalize_media_identity(src) == canonicalize_media_identity(dst) {
                already_in_place.push((src.clone(), dst.clone()));
            } else {
                moving_pairs.push((src.clone(), dst.clone()));
            }
        }

        // 2. Resolve exact stored SQLite keys BEFORE disk mutation (alias-safe!).
        let src_paths: Vec<PathBuf> = moving_pairs.iter().map(|(s, _)| s.clone()).collect();
        let resolved_db_keys = self.db.resolve_indexed_paths(&src_paths)?;
        let expected_indexed: HashSet<String> =
            resolved_db_keys.values().flatten().cloned().collect();

        // 3. Scan every source and destination directory once using the shared ownership model.
        let mut dir_snaps = HashMap::<PathBuf, DirectorySnapshot>::new();
        let mut relocating_by_src_dir = HashMap::<PathBuf, HashSet<String>>::new();
        for (src, dst) in &moving_pairs {
            let src_parent = src
                .parent()
                .ok_or_else(|| format!("Invalid source path: '{}'", src.display()))?
                .to_path_buf();
            let dst_parent = dst
                .parent()
                .ok_or_else(|| format!("Invalid destination path: '{}'", dst.display()))?
                .to_path_buf();
            relocating_by_src_dir
                .entry(src_parent.clone())
                .or_default()
                .insert(normalized_move_key(src));
            for d in [src_parent, dst_parent] {
                if let std::collections::hash_map::Entry::Vacant(slot) = dir_snaps.entry(d) {
                    let snap = DirectorySnapshot::scan(slot.key()).map_err(|e| {
                        RelocationError::Preflight(format!(
                            "Failed to inspect folder '{}': {e}",
                            slot.key().display()
                        ))
                    })?;
                    slot.insert(snap);
                }
            }
        }

        let mut plans = Vec::with_capacity(moving_pairs.len());
        let mut incoming_by_dst_dir = HashMap::<PathBuf, Vec<IncomingMediaPlan>>::new();
        let mut vacated_media_by_dir = HashMap::<PathBuf, HashSet<String>>::new();
        let mut vacated_sc_by_dir = HashMap::<PathBuf, HashSet<String>>::new();

        for (src, dst) in moving_pairs {
            let src_parent = src.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
            let dst_parent = dst.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
            let src_snap = &dir_snaps[&src_parent];
            let relocating_keys = &relocating_by_src_dir[&src_parent];
            let owned =
                collect_owned_source_sidecars_strict(&src, &dst, src_snap, relocating_keys, false)?;

            vacated_media_by_dir
                .entry(src_parent.clone())
                .or_default()
                .insert(normalized_move_key(&src));
            let mut sidecar_pairs = Vec::with_capacity(owned.len());
            let mut planned_scs = Vec::with_capacity(owned.len());
            for sc in owned {
                vacated_sc_by_dir
                    .entry(src_parent.clone())
                    .or_default()
                    .insert(normalized_move_key(&sc.src_path));
                planned_scs.push(PlannedSidecarDest {
                    dst_path: sc.dst_path.clone(),
                    is_stem_only: sc.is_stem_only,
                });
                sidecar_pairs.push((sc.src_path, sc.dst_path));
            }
            incoming_by_dst_dir
                .entry(dst_parent)
                .or_default()
                .push(IncomingMediaPlan {
                    dst_media: dst.clone(),
                    sidecars: planned_scs,
                });

            let stored_db_key = resolved_db_keys.get(&src).cloned().flatten();
            plans.push(PlannedFolderMove {
                old_canon: canonicalize_media_identity(&src),
                src,
                dst,
                stored_db_key,
                sidecars: sidecar_pairs,
            });
        }

        // Validate complete final directory membership for every destination directory
        // (including existing neighboring media, cross-name aliasing, and stem exclusivity).
        let empty_set = HashSet::new();
        for (dst_dir, incoming) in &incoming_by_dst_dir {
            let snap = &dir_snaps[dst_dir];
            let vac_media = vacated_media_by_dir.get(dst_dir).unwrap_or(&empty_set);
            let vac_sc = vacated_sc_by_dir.get(dst_dir).unwrap_or(&empty_set);
            validate_final_directory_state(dst_dir, snap, vac_media, vac_sc, incoming, false)?;
        }

        let dst_paths: Vec<PathBuf> = plans.iter().map(|p| p.dst.clone()).collect();
        if let Some((dst, stored)) = self
            .db
            .find_indexed_destination_conflict(&dst_paths, &expected_indexed)?
        {
            return Err(RelocationError::Preflight(format!(
                "Destination '{}' collides with existing catalog entry '{stored}'",
                dst.display()
            )));
        }

        // Also check destination Smart Previews across the batch (including photos without
        // a source preview, and resolving stored SQLite path aliases when a preview was built
        // under the indexed spelling).
        let photo_pairs: Vec<(PathBuf, PathBuf)> = plans
            .iter()
            .map(|p| {
                let effective_src = p
                    .stored_db_key
                    .as_deref()
                    .map(PathBuf::from)
                    .filter(|stored| {
                        smart_previews::smart_preview_path(&self.cache_root, stored).is_file()
                    })
                    .unwrap_or_else(|| p.src.clone());
                (effective_src, p.dst.clone())
            })
            .collect();
        let preview_moves = plan_smart_preview_moves(&self.cache_root, &photo_pairs)?;

        // 4. Stage all migrated AI caches BEFORE moving any media file.
        let mut staged_ai = Vec::new();
        let mut non_ai_xmp_checks = Vec::new();
        for plan in &plans {
            match stage_ai_caches_for_relocation(
                ai_cache_dir,
                &plan.src,
                &plan.old_canon,
                &plan.dst,
                plan.sidecars.iter().map(|(s, d)| (s, d)),
            ) {
                Ok(Some(m)) => staged_ai.push(m),
                Ok(None) => {
                    match snapshot_xmp_precedence(plan.sidecars.iter().map(|(s, d)| (s, d))) {
                        Ok(Some(chk)) => non_ai_xmp_checks.push(chk),
                        Ok(None) => {}
                        Err(err) => {
                            cleanup_staged_ai_migrations(&self.ai_cache_dir, &staged_ai);
                            return Err(err.into());
                        }
                    }
                }
                Err(err) => {
                    cleanup_staged_ai_migrations(&self.ai_cache_dir, &staged_ai);
                    return Err(err.into());
                }
            }
        }

        if let Err(e) = self.db.bump_photos_write_generation() {
            cleanup_staged_ai_migrations(&self.ai_cache_dir, &staged_ai);
            return Err(e.into());
        }
        self.check_relocation_cancel()
            .inspect_err(|_| cleanup_staged_ai_migrations(&self.ai_cache_dir, &staged_ai))?;

        let mut completed_fs_moves = Vec::new();
        for plan in &plans {
            for (src, dst) in std::iter::once((&plan.src, &plan.dst))
                .chain(plan.sidecars.iter().map(|(s, d)| (s, d)))
            {
                if let Err(fail) = move_recorded(src, dst, &mut completed_fs_moves) {
                    return Err(finish_failed_folder_move(
                        &self.ai_cache_dir,
                        &completed_fs_moves,
                        &staged_ai,
                        fail.message,
                        fail.orphaned_dest.is_some(),
                    ));
                }
            }
        }
        for (old_proxy, new_proxy) in &preview_moves {
            if let Some(parent) = new_proxy.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            if let Err(fail) = move_recorded(old_proxy, new_proxy, &mut completed_fs_moves) {
                return Err(finish_failed_folder_move(
                    &self.ai_cache_dir,
                    &completed_fs_moves,
                    &staged_ai,
                    fail.message,
                    fail.orphaned_dest.is_some(),
                ));
            }
        }

        let db_pairs: Vec<(String, PathBuf)> = plans
            .iter()
            .filter_map(|p| {
                p.stored_db_key
                    .as_ref()
                    .map(|stored| (stored.clone(), p.dst.clone()))
            })
            .collect();
        if !db_pairs.is_empty()
            && let Err(e) =
                self.db
                    .rename_paths_batch_keyed_verified(&db_pairs, false, Some(&expected_indexed))
        {
            return Err(finish_failed_folder_move(
                &self.ai_cache_dir,
                &completed_fs_moves,
                &staged_ai,
                format!("Failed to update catalog for folder move: {e}"),
                false,
            ));
        }

        let mut warnings = commit_staged_ai_migrations(&self.ai_cache_dir, staged_ai, true);
        enforce_xmp_precedence_checks(&non_ai_xmp_checks, &mut warnings);

        let mut moved_pairs = already_in_place;
        for plan in plans {
            let key_path = plan.stored_db_key.map(PathBuf::from).unwrap_or(plan.src);
            moved_pairs.push((key_path, plan.dst));
        }
        Ok(RelocationOutcome {
            moved_pairs,
            warnings,
        })
    }
}

fn finish_failed_folder_move(
    ai_cache_dir: &Path,
    completed_fs_moves: &[(PathBuf, PathBuf)],
    staged_ai: &[StagedAiMigration],
    primary_err: String,
    has_orphaned_dest: bool,
) -> RelocationError {
    match rollback_moves_checked(completed_fs_moves) {
        Ok(()) if !has_orphaned_dest => {
            cleanup_staged_ai_migrations(ai_cache_dir, staged_ai);
            RelocationError::RolledBack(primary_err)
        }
        Ok(()) => RelocationError::IncompleteRollback(
            primary_err,
            "destination copy could not be removed cleanly".to_owned(),
        ),
        Err(rb_errs) => RelocationError::IncompleteRollback(primary_err, rb_errs.join("; ")),
    }
}

fn finish_failed_subfolder_rename(
    ai_cache_dir: &Path,
    old_dir: &Path,
    new_dir: &Path,
    completed_proxy_moves: &[(PathBuf, PathBuf)],
    staged_ai: &[StagedAiMigration],
    primary_err: String,
    has_orphaned_dest: bool,
) -> RelocationError {
    let mut rb_errs = Vec::new();
    if let Err(errs) = rollback_moves_checked(completed_proxy_moves) {
        rb_errs.extend(errs);
    }
    if let Err(dir_err) = std::fs::rename(new_dir, old_dir) {
        rb_errs.push(format!(
            "Failed to restore '{}' to '{}': {dir_err}",
            new_dir.display(),
            old_dir.display()
        ));
    }
    if has_orphaned_dest {
        rb_errs.push("destination Smart Preview copy could not be removed cleanly".to_owned());
    }
    if rb_errs.is_empty() {
        cleanup_staged_ai_migrations(ai_cache_dir, staged_ai);
        RelocationError::RolledBack(primary_err)
    } else {
        RelocationError::IncompleteRollback(primary_err, rb_errs.join("; "))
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
