//! Safe 2-phase batch rename engine that moves media files + `.xmp`/`.rawr.json`/`.rawrcomp`
//! sidecars together while preserving SQLite catalog records, albums, and stacks.

use crate::CatalogService;
use crate::db::CatalogEntry;
use crate::folder_ops::{
    DirectorySnapshot, IncomingMediaPlan, PlannedSidecarDest, RelocationError, RelocationOutcome,
    StagedAiMigration, cleanup_staged_ai_migrations, collect_owned_source_sidecars_strict,
    commit_staged_ai_migrations, enforce_xmp_precedence_checks, ensure_regular_source_media,
    move_recorded, normalized_move_key, path_exists_strict, plan_smart_preview_moves,
    rollback_moves_checked, snapshot_xmp_precedence, stage_ai_caches_for_relocation,
    validate_final_directory_state,
};
use crate::ingest::{format_ingest_filename, unix_secs_to_ymd};
use rawr_platform::ai_cache::canonicalize_media_identity;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

const MAX_RENAME_TEMP_ATTEMPTS: usize = 10_000;

/// Preview row for a single file in a batch rename operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchRenamePreview {
    pub old_path: PathBuf,
    pub new_path: PathBuf,
    pub old_name: String,
    pub new_name: String,
    pub conflict: bool,
}

/// Computes target filenames for `entries` using `template` and `start_seq`, flagging
/// collisions within the batch or against existing unrelated files on disk.
pub fn preview_batch_rename(
    entries: &[CatalogEntry],
    template: &str,
    start_seq: usize,
) -> Vec<BatchRenamePreview> {
    preview_batch_rename_checked(entries, template, start_seq, None).unwrap_or_default()
}

/// Fallible, cancellable variant of [`preview_batch_rename`] for background UI threads that
/// propagates filesystem inspection errors instead of hiding unreadable directories.
pub fn preview_batch_rename_checked(
    entries: &[CatalogEntry],
    template: &str,
    start_seq: usize,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<BatchRenamePreview>, String> {
    let source_set: HashSet<String> = entries
        .iter()
        .map(|e| normalize_path_key(&e.path))
        .collect();

    let mut previews = Vec::with_capacity(entries.len());
    let mut target_counts: HashMap<String, usize> = HashMap::new();

    for (idx, entry) in entries.iter().enumerate() {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Ok(Vec::new());
        }
        let capture_date = entry
            .capture_date
            .clone()
            .unwrap_or_else(|| unix_secs_to_ymd(entry.mtime_unix));
        let new_name = format_ingest_filename(
            template,
            &entry.file_name,
            &capture_date,
            entry.camera_model.as_deref(),
            start_seq + idx,
        );
        let parent = entry.path.parent().unwrap_or(&entry.folder);
        let new_path = parent.join(&new_name);

        let key = normalize_path_key(&new_path);
        *target_counts.entry(key).or_insert(0) += 1;

        previews.push(BatchRenamePreview {
            old_path: entry.path.clone(),
            new_path,
            old_name: entry.file_name.clone(),
            new_name,
            conflict: false,
        });
    }

    for preview in &mut previews {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Ok(Vec::new());
        }
        let old_key = normalize_path_key(&preview.old_path);
        let new_key = normalize_path_key(&preview.new_path);
        let duplicate_in_batch = target_counts.get(&new_key).copied().unwrap_or(0) > 1;
        let collides_external = if new_key != old_key && !source_set.contains(&new_key) {
            path_exists_strict(&preview.new_path)?
        } else {
            false
        };
        let invalid_name = preview.new_name.trim().is_empty();

        preview.conflict = duplicate_in_batch || collides_external || invalid_name;
    }

    Ok(previews)
}

struct PlannedRename {
    old_path: PathBuf,
    old_canon: PathBuf,
    tmp_path: PathBuf,
    new_path: PathBuf,
    stored_db_key: Option<String>,
    sidecars: Vec<(PathBuf, PathBuf, PathBuf)>,
}

/// Executes a conflict-free batch rename using a safe 2-phase temp rename so cyclic
/// swaps (`A <-> B`), sequential shifts (`1 -> 2, 2 -> 3`), and case-only renames succeed
/// without overwriting files. Accompanying `.xmp`, `.rawr.json`, `.rawrcomp` sidecars,
/// AI caches, and Smart Previews are moved in lockstep, and the SQLite catalog is updated
/// atomically.
pub fn execute_batch_rename(
    service: &CatalogService,
    previews: &[BatchRenamePreview],
) -> Result<RelocationOutcome, RelocationError> {
    if let Some(bad) = previews.iter().find(|p| p.conflict) {
        return Err(RelocationError::Preflight(format!(
            "Cannot execute batch rename due to filename conflict on '{}'",
            bad.new_name
        )));
    }

    let _reloc_lock = service.lock_relocation_exclusive()?;
    let pid = std::process::id();

    let mut changing_previews = Vec::new();
    let mut results: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(previews.len());
    for preview in previews {
        if preview.old_path == preview.new_path {
            results.push((preview.old_path.clone(), preview.new_path.clone()));
            continue;
        }
        ensure_regular_source_media(&preview.old_path)?;
        changing_previews.push(preview);
    }

    // Even when all entries are unchanged, check directory snapshots for cross-name/case
    // collisions among included entries so preflight invariants remain consistent.
    if changing_previews.is_empty() {
        let mut by_dir = HashMap::<PathBuf, Vec<PathBuf>>::new();
        for (_, p) in &results {
            if let Some(dir) = p.parent() {
                by_dir.entry(dir.to_path_buf()).or_default().push(p.clone());
            }
        }
        for (dir, files) in by_dir {
            let snap = DirectorySnapshot::scan(&dir).map_err(|e| {
                RelocationError::Preflight(format!(
                    "Failed to inspect folder '{}': {e}",
                    dir.display()
                ))
            })?;
            let empty = HashSet::new();
            let mut full_seen = HashSet::<String>::new();
            let mut stems = HashSet::<String>::new();
            for p in &files {
                let full_l = p
                    .file_name()
                    .map(|n| n.to_string_lossy().to_ascii_lowercase())
                    .unwrap_or_default();
                let stem_l = p
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_ascii_lowercase())
                    .unwrap_or_default();
                if !full_seen.insert(full_l.clone()) {
                    return Err(RelocationError::Preflight(format!(
                        "Duplicate unchanged media entry '{}'",
                        p.display()
                    )));
                }
                stems.insert(stem_l);
            }
            for s in &stems {
                if full_seen.contains(s) {
                    return Err(RelocationError::Preflight(format!(
                        "Cross-filename sidecar alias conflict in '{}'",
                        dir.display()
                    )));
                }
            }
            validate_final_directory_state(&dir, &snap, &empty, &empty, &[], false)?;
        }
        return Ok(RelocationOutcome {
            moved_pairs: results,
            warnings: Vec::new(),
        });
    }

    // 1. Resolve exact stored SQLite keys BEFORE touching disk (alias-safe!).
    let old_paths: Vec<PathBuf> = changing_previews
        .iter()
        .map(|p| p.old_path.clone())
        .collect();
    let resolved_db_keys = service.db().resolve_indexed_paths(&old_paths)?;
    let expected_indexed: HashSet<String> = resolved_db_keys.values().flatten().cloned().collect();

    // 2. Scan every touched source and destination directory once.
    let mut dir_snaps = HashMap::<PathBuf, DirectorySnapshot>::new();
    let mut relocating_by_src_dir = HashMap::<PathBuf, HashSet<String>>::new();
    for preview in &changing_previews {
        let src_parent = preview
            .old_path
            .parent()
            .ok_or_else(|| format!("Invalid source path: '{}'", preview.old_path.display()))?
            .to_path_buf();
        let dst_parent = preview
            .new_path
            .parent()
            .ok_or_else(|| format!("Invalid destination path: '{}'", preview.new_path.display()))?
            .to_path_buf();
        relocating_by_src_dir
            .entry(src_parent.clone())
            .or_default()
            .insert(normalized_move_key(&preview.old_path));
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

    let mut plans: Vec<PlannedRename> = Vec::with_capacity(changing_previews.len());
    let mut incoming_by_dst_dir = HashMap::<PathBuf, Vec<IncomingMediaPlan>>::new();
    let mut vacated_media_by_dir = HashMap::<PathBuf, HashSet<String>>::new();
    let mut vacated_sc_by_dir = HashMap::<PathBuf, HashSet<String>>::new();

    for (idx, preview) in changing_previews.iter().enumerate() {
        let src_parent = preview
            .old_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        let dst_parent = preview
            .new_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        let tmp_path = unique_temp_path(&src_parent, pid, idx, &preview.old_name)?;

        let src_snap = &dir_snaps[&src_parent];
        let relocating_keys = &relocating_by_src_dir[&src_parent];
        let owned = collect_owned_source_sidecars_strict(
            &preview.old_path,
            &preview.new_path,
            src_snap,
            relocating_keys,
            false,
        )?;
        vacated_media_by_dir
            .entry(src_parent.clone())
            .or_default()
            .insert(normalized_move_key(&preview.old_path));

        let mut sidecars = Vec::with_capacity(owned.len());
        let mut planned_scs = Vec::with_capacity(owned.len());
        for (sc_idx, sc) in owned.into_iter().enumerate() {
            let tmp_sc = unique_temp_path(
                sc.src_path.parent().unwrap_or(&src_parent),
                pid,
                idx,
                &format!("sc{sc_idx}_{}", preview.old_name),
            )?;
            vacated_sc_by_dir
                .entry(src_parent.clone())
                .or_default()
                .insert(normalized_move_key(&sc.src_path));
            planned_scs.push(PlannedSidecarDest {
                dst_path: sc.dst_path.clone(),
                is_stem_only: sc.is_stem_only,
            });
            sidecars.push((sc.src_path, tmp_sc, sc.dst_path));
        }

        incoming_by_dst_dir
            .entry(dst_parent)
            .or_default()
            .push(IncomingMediaPlan {
                dst_media: preview.new_path.clone(),
                sidecars: planned_scs,
            });

        let stored_db_key = resolved_db_keys.get(&preview.old_path).cloned().flatten();
        plans.push(PlannedRename {
            old_path: preview.old_path.clone(),
            old_canon: canonicalize_media_identity(&preview.old_path),
            tmp_path,
            new_path: preview.new_path.clone(),
            stored_db_key,
            sidecars,
        });
    }

    // 3. Validate complete final directory membership for every touched directory.
    let empty_set = HashSet::new();
    for (dst_dir, incoming) in &incoming_by_dst_dir {
        let snap = &dir_snaps[dst_dir];
        let vac_media = vacated_media_by_dir.get(dst_dir).unwrap_or(&empty_set);
        let vac_sc = vacated_sc_by_dir.get(dst_dir).unwrap_or(&empty_set);
        validate_final_directory_state(dst_dir, snap, vac_media, vac_sc, incoming, false)?;
    }

    let new_paths: Vec<PathBuf> = plans.iter().map(|p| p.new_path.clone()).collect();
    if let Some((dst, stored)) = service
        .db()
        .find_indexed_destination_conflict(&new_paths, &expected_indexed)?
    {
        return Err(RelocationError::Preflight(format!(
            "Cannot execute batch rename: destination '{}' collides with existing catalog entry '{stored}'",
            dst.display()
        )));
    }

    // Revalidate ALL media destinations live against disk (defense in depth against non-media
    // files/directories at `new_path` that `DirectorySnapshot.media_files` wouldn't list).
    let old_media_keys: HashSet<String> = plans
        .iter()
        .map(|p| normalized_move_key(&p.old_path))
        .collect();
    let mut new_media_keys = HashSet::<String>::new();
    for plan in &plans {
        let key = normalized_move_key(&plan.new_path);
        if !new_media_keys.insert(key.clone())
            || (path_exists_strict(&plan.new_path)? && !old_media_keys.contains(&key))
        {
            return Err(RelocationError::Preflight(format!(
                "Cannot execute batch rename: destination '{}' already exists or collides in batch",
                plan.new_path.display()
            )));
        }
    }

    // 4. Plan transactional 2-phase Smart Preview moves (also guarding unowned dest previews
    //    and honoring previews keyed under the stored SQLite path alias).
    let photo_pairs: Vec<(PathBuf, PathBuf)> = plans
        .iter()
        .map(|p| {
            let effective_src = p
                .stored_db_key
                .as_deref()
                .map(PathBuf::from)
                .filter(|stored| {
                    crate::smart_previews::smart_preview_path(service.cache_root(), stored)
                        .is_file()
                })
                .unwrap_or_else(|| p.old_path.clone());
            (effective_src, p.new_path.clone())
        })
        .collect();
    let proxy_pairs = plan_smart_preview_moves(service.cache_root(), &photo_pairs)?;
    let mut planned_proxies: Vec<(PathBuf, PathBuf, PathBuf)> =
        Vec::with_capacity(proxy_pairs.len());
    for (idx, (old_proxy, new_proxy)) in proxy_pairs.into_iter().enumerate() {
        let sp_dir = old_proxy
            .parent()
            .ok_or_else(|| format!("Invalid Smart Preview path: '{}'", old_proxy.display()))?;
        let tmp_proxy = unique_temp_path(sp_dir, pid, idx, "sp")?;
        planned_proxies.push((old_proxy, tmp_proxy, new_proxy));
    }

    // 5. Stage all migrated AI caches BEFORE moving any media file.
    let mut staged_ai = Vec::new();
    let mut non_ai_xmp_checks = Vec::new();
    for plan in &plans {
        match stage_ai_caches_for_relocation(
            Some(service.ai_cache_dir()),
            &plan.old_path,
            &plan.old_canon,
            &plan.new_path,
            plan.sidecars.iter().map(|(s, _, d)| (s, d)),
        ) {
            Ok(Some(m)) => staged_ai.push(m),
            Ok(None) => {
                match snapshot_xmp_precedence(plan.sidecars.iter().map(|(s, _, d)| (s, d))) {
                    Ok(Some(chk)) => non_ai_xmp_checks.push(chk),
                    Ok(None) => {}
                    Err(err) => {
                        cleanup_staged_ai_migrations(service.ai_cache_dir(), &staged_ai);
                        return Err(err.into());
                    }
                }
            }
            Err(err) => {
                cleanup_staged_ai_migrations(service.ai_cache_dir(), &staged_ai);
                return Err(err.into());
            }
        }
    }

    if let Err(e) = service.db().bump_photos_write_generation() {
        cleanup_staged_ai_migrations(service.ai_cache_dir(), &staged_ai);
        return Err(e.into());
    }
    service
        .check_relocation_cancel()
        .inspect_err(|_| cleanup_staged_ai_migrations(service.ai_cache_dir(), &staged_ai))?;

    // Phase 1: Move all changing media files, sidecars, and Smart Previews to temp names.
    let mut moved_phase1: Vec<(PathBuf, PathBuf)> = Vec::new();
    for plan in &plans {
        if let Err(fail) = move_recorded(&plan.old_path, &plan.tmp_path, &mut moved_phase1) {
            return Err(finish_failed_rename(
                service.ai_cache_dir(),
                &[],
                &moved_phase1,
                &staged_ai,
                fail.message,
                fail.orphaned_dest.is_some(),
            ));
        }

        for (old_sc, tmp_sc, _) in &plan.sidecars {
            if let Err(fail) = move_recorded(old_sc, tmp_sc, &mut moved_phase1) {
                return Err(finish_failed_rename(
                    service.ai_cache_dir(),
                    &[],
                    &moved_phase1,
                    &staged_ai,
                    fail.message,
                    fail.orphaned_dest.is_some(),
                ));
            }
        }
    }
    for (old_proxy, tmp_proxy, _) in &planned_proxies {
        if let Err(fail) = move_recorded(old_proxy, tmp_proxy, &mut moved_phase1) {
            return Err(finish_failed_rename(
                service.ai_cache_dir(),
                &[],
                &moved_phase1,
                &staged_ai,
                fail.message,
                fail.orphaned_dest.is_some(),
            ));
        }
    }

    // Phase 2: Move all temporary media, sidecars, and Smart Previews into final paths.
    let mut moved_phase2: Vec<(PathBuf, PathBuf)> = Vec::new();
    for plan in &plans {
        if let Err(fail) = move_recorded(&plan.tmp_path, &plan.new_path, &mut moved_phase2) {
            return Err(finish_failed_rename(
                service.ai_cache_dir(),
                &moved_phase2,
                &moved_phase1,
                &staged_ai,
                fail.message,
                fail.orphaned_dest.is_some(),
            ));
        }

        for (_, tmp_sc, new_sc) in &plan.sidecars {
            if let Err(fail) = move_recorded(tmp_sc, new_sc, &mut moved_phase2) {
                return Err(finish_failed_rename(
                    service.ai_cache_dir(),
                    &moved_phase2,
                    &moved_phase1,
                    &staged_ai,
                    fail.message,
                    fail.orphaned_dest.is_some(),
                ));
            }
        }
    }
    for (_, tmp_proxy, new_proxy) in &planned_proxies {
        if let Err(fail) = move_recorded(tmp_proxy, new_proxy, &mut moved_phase2) {
            return Err(finish_failed_rename(
                service.ai_cache_dir(),
                &moved_phase2,
                &moved_phase1,
                &staged_ai,
                fail.message,
                fail.orphaned_dest.is_some(),
            ));
        }
    }

    // Phase 3: Update SQLite index inside ONE transaction using exact resolved stored keys,
    // rolling back BOTH filesystem phases (media, sidecars, AND Smart Previews) on failure.
    let needs_db_two_phase = plans
        .iter()
        .any(|p| old_media_keys.contains(&normalized_move_key(&p.new_path)));

    let db_pairs: Vec<(String, PathBuf)> = plans
        .iter()
        .filter_map(|p| {
            p.stored_db_key
                .as_ref()
                .map(|stored| (stored.clone(), p.new_path.clone()))
        })
        .collect();
    if !db_pairs.is_empty()
        && let Err(e) = service.db().rename_paths_batch_keyed_verified(
            &db_pairs,
            needs_db_two_phase,
            Some(&expected_indexed),
        )
    {
        return Err(finish_failed_rename(
            service.ai_cache_dir(),
            &moved_phase2,
            &moved_phase1,
            &staged_ai,
            format!("Failed to update catalog after rename: {e}"),
            false,
        ));
    }

    // Phase 4: Commit pre-staged AI cache migrations & verify non-AI XMP mtime precedence.
    let mut warnings = commit_staged_ai_migrations(service.ai_cache_dir(), staged_ai, true);
    enforce_xmp_precedence_checks(&non_ai_xmp_checks, &mut warnings);

    for plan in plans {
        let key_path = plan
            .stored_db_key
            .map(PathBuf::from)
            .unwrap_or(plan.old_path);
        results.push((key_path, plan.new_path));
    }

    Ok(RelocationOutcome {
        moved_pairs: results,
        warnings,
    })
}

fn finish_failed_rename(
    ai_cache_dir: &Path,
    moved_phase2: &[(PathBuf, PathBuf)],
    moved_phase1: &[(PathBuf, PathBuf)],
    staged_ai: &[StagedAiMigration],
    primary_err: String,
    has_orphaned_dest: bool,
) -> RelocationError {
    let mut rb_errs = Vec::new();
    if let Err(errs) = rollback_moves_checked(moved_phase2) {
        rb_errs.extend(errs);
    }
    if let Err(errs) = rollback_moves_checked(moved_phase1) {
        rb_errs.extend(errs);
    }
    if has_orphaned_dest {
        rb_errs.push("destination copy could not be removed cleanly".to_owned());
    }
    if rb_errs.is_empty() {
        cleanup_staged_ai_migrations(ai_cache_dir, staged_ai);
        RelocationError::RolledBack(primary_err)
    } else {
        RelocationError::IncompleteRollback(primary_err, rb_errs.join("; "))
    }
}

fn unique_temp_path(dir: &Path, pid: u32, idx: usize, hint: &str) -> Result<PathBuf, String> {
    let safe_hint: String = hint
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .take(32)
        .collect();
    for attempt in 0..MAX_RENAME_TEMP_ATTEMPTS {
        let candidate = dir.join(format!(".rawr_ren_{pid}_{idx}_{attempt}_{safe_hint}.tmp"));
        if !path_exists_strict(&candidate)? {
            return Ok(candidate);
        }
    }
    Err(format!(
        "Exhausted {MAX_RENAME_TEMP_ATTEMPTS} temporary rename path attempts in '{}'",
        dir.display()
    ))
}

fn normalize_path_key(path: &Path) -> String {
    let s = path.to_string_lossy().replace('\\', "/");
    if cfg!(any(target_os = "windows", target_os = "macos")) {
        s.to_ascii_lowercase()
    } else {
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CatalogFilter, CatalogScope, load_sidecar};
    use rawr_core::{ColorLabel, PickFlag};
    use rawr_platform::find_sidecar_case_aware;

    #[test]
    fn preview_and_execute_batch_rename_preserves_sidecars_albums_and_stacks() {
        let root = std::env::temp_dir().join(format!("rawr_rename_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let photos = root.join("shoot");
        let cache = root.join("cache");
        std::fs::create_dir_all(&photos).unwrap();

        let p1 = photos.join("IMG_001.jpg");
        let p2 = photos.join("IMG_002.jpg");
        let p3 = photos.join("EXISTING.jpg");
        for p in [&p1, &p2, &p3] {
            image::RgbImage::from_pixel(32, 24, image::Rgb([90, 110, 130]))
                .save(p)
                .unwrap();
        }

        let mut svc = CatalogService::new(&cache).unwrap();
        svc.open_folder(photos.clone()).unwrap();

        // Assign curation + sidecars, add to an album, and stack p1 + p2.
        svc.update_curation_quick(&p1, |c| {
            c.rating = 5;
            c.flag = PickFlag::Picked;
            c.color_label = ColorLabel::Blue;
            c.title = Some("Hero Shot".to_owned());
        })
        .unwrap();
        let album_id = svc.create_album("Client Delivery").unwrap();
        svc.add_photos_to_album(album_id, &[p1.clone(), p2.clone()])
            .unwrap();
        let stack_id = svc.stack_photos(&[p1.clone(), p2.clone()]).unwrap();

        let entries = svc
            .query_scope(
                &CatalogScope::Folder(photos.clone()),
                &CatalogFilter {
                    collapse_stacks: false,
                    ..Default::default()
                },
            )
            .unwrap();
        let batch: Vec<CatalogEntry> = entries
            .into_iter()
            .filter(|e| e.file_name.starts_with("IMG_"))
            .collect();
        assert_eq!(batch.len(), 2);

        // Collision against existing unrelated file should be flagged and rejected.
        let bad_previews = preview_batch_rename(&batch, "EXISTING", 1);
        assert!(bad_previews.iter().all(|p| p.conflict));
        assert!(execute_batch_rename(&svc, &bad_previews).is_err());

        // Valid template rename.
        let previews = preview_batch_rename(&batch, "Tokyo_{seq:03}", 1);
        assert!(previews.iter().all(|p| !p.conflict));
        assert_eq!(previews[0].new_name, "Tokyo_001.jpg");
        assert_eq!(previews[1].new_name, "Tokyo_002.jpg");

        let renamed = execute_batch_rename(&svc, &previews).unwrap();
        assert_eq!(renamed.moved_pairs.len(), 2);
        assert!(renamed.warnings.is_empty());

        let new_p1 = photos.join("Tokyo_001.jpg");
        let new_p2 = photos.join("Tokyo_002.jpg");
        assert!(new_p1.is_file());
        assert!(new_p2.is_file());
        assert!(!p1.exists());
        assert!(!p2.exists());

        // Sidecars moved cleanly with media file.
        let sc = load_sidecar(&new_p1);
        assert_eq!(sc.curation.rating, 5);
        assert_eq!(sc.curation.title.as_deref(), Some("Hero Shot"));
        assert!(find_sidecar_case_aware(&new_p1, "xmp").is_some());
        assert!(find_sidecar_case_aware(&new_p1, "rawr.json").is_some());

        // Album membership and stack preserved in SQLite.
        let album_entries = svc
            .query_scope(
                &CatalogScope::Album(album_id),
                &CatalogFilter {
                    collapse_stacks: false,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(album_entries.len(), 2);
        assert_eq!(album_entries[0].file_name, "Tokyo_001.jpg");
        assert_eq!(album_entries[0].stack_id, Some(stack_id));
        assert_eq!(album_entries[0].stack_count, 2);

        // Test cyclic swap (Tokyo_001.jpg <-> Tokyo_002.jpg) via 2-phase rename.
        let swap_previews = vec![
            BatchRenamePreview {
                old_path: new_p1.clone(),
                new_path: new_p2.clone(),
                old_name: "Tokyo_001.jpg".to_owned(),
                new_name: "Tokyo_002.jpg".to_owned(),
                conflict: false,
            },
            BatchRenamePreview {
                old_path: new_p2.clone(),
                new_path: new_p1.clone(),
                old_name: "Tokyo_002.jpg".to_owned(),
                new_name: "Tokyo_001.jpg".to_owned(),
                conflict: false,
            },
        ];
        execute_batch_rename(&svc, &swap_previews).unwrap();
        // Now Tokyo_002.jpg holds the 5-star Hero Shot sidecar!
        let swapped_sc = load_sidecar(&new_p2);
        assert_eq!(swapped_sc.curation.rating, 5);
        assert_eq!(swapped_sc.curation.title.as_deref(), Some("Hero Shot"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn batch_rename_migrates_rawrcomp_and_rolls_back_phase2_failures() {
        let root = std::env::temp_dir().join(format!(
            "rawr_rename_comp_rollback_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let photos = root.join("shoot");
        let cache = root.join("cache");
        std::fs::create_dir_all(&photos).unwrap();

        let p1 = photos.join("COMP_01.jpg");
        let p2 = photos.join("COMP_02.jpg");
        for p in [&p1, &p2] {
            image::RgbImage::from_pixel(16, 16, image::Rgb([60, 80, 100]))
                .save(p)
                .unwrap();
        }
        let comp1 = rawr_core::ComposeDocument::sidecar_path_for(&p1);
        std::fs::write(&comp1, r#"{"version":1,"layers":[]}"#).unwrap();

        let mut svc = CatalogService::new(&cache).unwrap();
        svc.open_folder(photos.clone()).unwrap();

        // 1) Force a Phase-2 failure on the second item (missing target directory) after
        //    the first item succeeds in Phase 2: both items and `.rawrcomp` must roll back.
        let failing_previews = vec![
            BatchRenamePreview {
                old_path: p1.clone(),
                new_path: photos.join("ROLLED_01.jpg"),
                old_name: "COMP_01.jpg".to_owned(),
                new_name: "ROLLED_01.jpg".to_owned(),
                conflict: false,
            },
            BatchRenamePreview {
                old_path: p2.clone(),
                new_path: photos.join("nonexistent_dir").join("ROLLED_02.jpg"),
                old_name: "COMP_02.jpg".to_owned(),
                new_name: "ROLLED_02.jpg".to_owned(),
                conflict: false,
            },
        ];
        assert!(execute_batch_rename(&svc, &failing_previews).is_err());
        assert!(p1.is_file(), "p1 must be rolled back after Phase-2 failure");
        assert!(p2.is_file(), "p2 must be rolled back after Phase-2 failure");
        assert!(
            comp1.is_file(),
            ".rawrcomp sidecar must be rolled back after Phase-2 failure"
        );
        assert!(!photos.join("ROLLED_01.jpg").exists());

        // 2) Valid rename migrates `.rawrcomp` in lockstep with the photo.
        let new_p1 = photos.join("FINAL_01.jpg");
        let valid_previews = vec![BatchRenamePreview {
            old_path: p1.clone(),
            new_path: new_p1.clone(),
            old_name: "COMP_01.jpg".to_owned(),
            new_name: "FINAL_01.jpg".to_owned(),
            conflict: false,
        }];
        execute_batch_rename(&svc, &valid_previews).unwrap();

        let new_comp1 = rawr_core::ComposeDocument::sidecar_path_for(&new_p1);
        assert!(new_p1.is_file());
        assert!(!comp1.exists());
        assert!(new_comp1.is_file());
        assert_eq!(
            std::fs::read_to_string(&new_comp1).unwrap(),
            r#"{"version":1,"layers":[]}"#
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
