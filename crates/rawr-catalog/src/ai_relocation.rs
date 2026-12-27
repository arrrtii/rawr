//! Preflight and commit AI cache ownership alongside catalog file moves.
use crate::{
    SidecarPersistError,
    sidecar::{inspect_existing_rawr_json, save_relocated_json_staged},
};
use rawr_core::{AiEnhanceRecord, PhotoMetadata};
use rawr_platform::ai_cache::{
    delete_owned_ai_cache_file, stage_migrated_ai_cache, validate_owned_ai_cache_file,
};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Pre-staged photo-owned AI cache migration ready to commit to `.rawr.json` once media
/// relocation and SQLite updates succeed.
pub(crate) struct StagedAiMigration {
    old_canon: PathBuf,
    new_media_path: PathBuf,
    json_path: PathBuf,
    original_json_mtime: SystemTime,
    sibling_xmp: Option<(PathBuf, bool)>,
    original: AiEnhanceRecord,
    updated: AiEnhanceRecord,
    entries: Vec<(&'static str, String, String)>,
}

/// Stages migrated `.rawrai` cache files for a photo BEFORE moving media on disk so
/// unreadable sidecars, missing/unowned cache files, or disk-full errors fail closed
/// before any file or SQLite mutation. Also snapshots the source JSON and XMP modification
/// times so post-move JSON updates preserve external XMP precedence faithfully.
pub(crate) fn stage_ai_caches_for_relocation<'a>(
    ai_cache_dir: Option<&Path>,
    src_media_path: &Path,
    old_canon_path: &Path,
    new_media_path: &Path,
    sidecars: impl Iterator<Item = (&'a PathBuf, &'a PathBuf)>,
) -> Result<Option<StagedAiMigration>, String> {
    let mut json_pair: Option<(&PathBuf, &PathBuf)> = None;
    let mut xmp_pair: Option<(&PathBuf, &PathBuf)> = None;
    for (src, dst) in sidecars {
        if src
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        {
            json_pair = Some((src, dst));
        } else if src
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("xmp"))
        {
            xmp_pair = Some((src, dst));
        }
    }
    let Some((source, json_path)) = json_pair else {
        return Ok(None);
    };
    let original_json_mtime = std::fs::metadata(source)
        .and_then(|m| m.modified())
        .map_err(|e| {
            format!(
                "Failed to read modification time for '{}': {e}",
                source.display()
            )
        })?;
    let sibling_xmp = match xmp_pair {
        Some((src_xmp, dst_xmp)) => {
            let xmp_mtime = std::fs::metadata(src_xmp)
                .and_then(|m| m.modified())
                .map_err(|e| {
                    format!(
                        "Failed to read modification time for '{}': {e}",
                        src_xmp.display()
                    )
                })?;
            Some((dst_xmp.clone(), xmp_mtime > original_json_mtime))
        }
        None => None,
    };

    let original = inspect_existing_rawr_json(source)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("Sidecar disappeared: {}", source.display()))?
        .ai_enhance;
    let mut updated = original.clone();
    let layers = [
        (
            "denoise",
            original.denoise_enabled,
            &mut updated.denoise_cache_file,
        ),
        (
            "remove",
            original.remove_enabled,
            &mut updated.remove_cache_file,
        ),
        (
            "super_res",
            original.super_res_enabled,
            &mut updated.super_res_cache_file,
        ),
    ];
    for (kind, enabled, slot) in &layers {
        if *enabled && slot.is_none() {
            return Err(format!(
                "Enabled AI {kind} has no cache file for '{}'",
                src_media_path.display()
            ));
        }
    }
    if layers.iter().all(|(_, _, slot)| slot.is_none()) {
        return Ok(None);
    }
    let ai_cache_dir = ai_cache_dir.ok_or_else(|| {
        format!(
            "Cannot migrate AI caches without a cache directory for '{}'",
            src_media_path.display()
        )
    })?;
    let mut entries: Vec<(&'static str, String, String)> = Vec::new();

    for (kind, _, slot) in layers {
        let Some(old_fname) = slot.clone() else {
            continue;
        };
        match stage_migrated_ai_cache::<PhotoMetadata>(
            ai_cache_dir,
            old_canon_path,
            new_media_path,
            kind,
            &old_fname,
        ) {
            Ok(new_fname) => {
                *slot = Some(new_fname.clone());
                entries.push((kind, old_fname, new_fname));
            }
            Err(err) => {
                for (staged_kind, _, staged_new) in entries {
                    let _ = delete_owned_ai_cache_file(
                        ai_cache_dir,
                        new_media_path,
                        staged_kind,
                        &staged_new,
                    );
                }
                return Err(format!(
                    "Failed to stage migrated AI {kind} cache '{old_fname}' for '{}' -> '{}': {err}",
                    src_media_path.display(),
                    new_media_path.display()
                ));
            }
        }
    }

    if entries.is_empty() {
        return Ok(None);
    }

    Ok(Some(StagedAiMigration {
        old_canon: old_canon_path.to_path_buf(),
        new_media_path: new_media_path.to_path_buf(),
        json_path: json_path.clone(),
        original_json_mtime,
        sibling_xmp,
        original,
        updated,
        entries,
    }))
}

pub(crate) fn cleanup_staged_ai_migrations(ai_cache_dir: &Path, staged: &[StagedAiMigration]) {
    for item in staged {
        for (kind, _, new_fname) in &item.entries {
            let _ = delete_owned_ai_cache_file(ai_cache_dir, &item.new_media_path, kind, new_fname);
        }
    }
}

/// Commits all staged migrated `.rawr.json` sidecars after media+SQLite relocation has
/// already succeeded.
///
/// Re-validates EVERY staged generation against the final on-disk `new_media_path` (checking
/// ownership, regular-file presence, and container header integrity) BEFORE rewriting JSON
/// or pruning old generations. On ANY validation or persistence error, retains BOTH old and
/// new `.rawrai` generations and surfaces actionable warnings.
pub(crate) fn commit_staged_ai_migrations(
    ai_cache_dir: &Path,
    staged: Vec<StagedAiMigration>,
    prune_old: bool,
) -> Vec<String> {
    let mut old_to_prune: Vec<(PathBuf, &'static str, String)> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    for item in staged {
        // Defense-in-depth: confirm every staged cache (enabled or disabled) still matches
        // the post-move canonical identity of `new_media_path` and passes container checks.
        let mut post_move_err: Option<String> = None;
        for (kind, _, new_fname) in &item.entries {
            if let Err(err) = validate_owned_ai_cache_file::<PhotoMetadata>(
                ai_cache_dir,
                &item.new_media_path,
                kind,
                new_fname,
            ) {
                post_move_err = Some(format!(
                    "Post-move AI {kind} cache validation failed for '{}' ({new_fname}): {err}",
                    item.new_media_path.display()
                ));
                break;
            }
        }
        if let Some(err) = post_move_err {
            warnings.push(format!(
                "Moved '{}', but preserved original JSON and both AI cache generations: {err}",
                item.new_media_path.display()
            ));
            continue;
        }

        let xmp_check = item
            .sibling_xmp
            .as_ref()
            .map(|(path, newer)| (path.as_path(), *newer));
        match save_relocated_json_staged(
            &item.json_path,
            &item.original,
            &item.updated,
            item.original_json_mtime,
            xmp_check,
        ) {
            Ok(()) => {
                if prune_old {
                    for (kind, old_fname, _) in item.entries {
                        old_to_prune.push((item.old_canon.clone(), kind, old_fname));
                    }
                }
            }
            Err(SidecarPersistError::BeforeJsonCommit(err)) => {
                warnings.push(format!(
                    "Moved '{}' but failed to update migrated AI cache sidecar (retained both cache generations): {err}",
                    item.new_media_path.display()
                ));
            }
            Err(SidecarPersistError::AfterJsonCommit { stage, source }) => {
                warnings.push(format!(
                    "Committed migrated AI cache JSON for '{}', but {stage} sync failed (retained both cache generations): {source}",
                    item.new_media_path.display()
                ));
            }
        }
    }

    for (old_canon, kind, old_fname) in &old_to_prune {
        let _ = delete_owned_ai_cache_file(ai_cache_dir, old_canon, kind, old_fname);
    }

    warnings
}

/// Snapshot of a relocated/copied `(dst_json, dst_xmp)` pair's pre-operation mtime ordering.
#[derive(Debug, Clone)]
pub(crate) struct XmpPrecedenceCheck {
    pub(crate) dst_json: PathBuf,
    pub(crate) dst_xmp: PathBuf,
    pub(crate) expected_xmp_newer: bool,
}

/// Snapshots whether a source `.xmp` was strictly newer than its paired `.rawr.json` before
/// a non-AI move, rename, or copy so coarse-timestamp destinations preserve external edits.
pub(crate) fn snapshot_xmp_precedence<'a>(
    sidecars: impl Iterator<Item = (&'a PathBuf, &'a PathBuf)>,
) -> Result<Option<XmpPrecedenceCheck>, String> {
    let mut json_pair: Option<(&PathBuf, &PathBuf)> = None;
    let mut xmp_pair: Option<(&PathBuf, &PathBuf)> = None;
    for (src, dst) in sidecars {
        if src
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("json"))
        {
            json_pair = Some((src, dst));
        } else if src
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("xmp"))
        {
            xmp_pair = Some((src, dst));
        }
    }
    let (Some((src_json, dst_json)), Some((src_xmp, dst_xmp))) = (json_pair, xmp_pair) else {
        return Ok(None);
    };
    let jm = std::fs::metadata(src_json)
        .and_then(|m| m.modified())
        .map_err(|e| {
            format!(
                "Failed to read modification time for '{}': {e}",
                src_json.display()
            )
        })?;
    let xm = std::fs::metadata(src_xmp)
        .and_then(|m| m.modified())
        .map_err(|e| {
            format!(
                "Failed to read modification time for '{}': {e}",
                src_xmp.display()
            )
        })?;
    Ok(Some(XmpPrecedenceCheck {
        dst_json: dst_json.clone(),
        dst_xmp: dst_xmp.clone(),
        expected_xmp_newer: xm > jm,
    }))
}

pub(crate) fn enforce_xmp_precedence_checks(
    checks: &[XmpPrecedenceCheck],
    warnings: &mut Vec<String>,
) {
    for check in checks {
        if let Err(err) = crate::sidecar::verify_or_repair_xmp_mtime_precedence(
            &check.dst_json,
            &check.dst_xmp,
            check.expected_xmp_newer,
        ) {
            warnings.push(err.to_string());
        }
    }
}
