//! Safe 2-phase batch rename engine that moves media files + `.xmp`/`.rawr.json`/`.rawrcomp`
//! sidecars together while preserving SQLite catalog records, albums, and stacks.

use crate::CatalogService;
use crate::db::CatalogEntry;
use crate::ingest::{format_ingest_filename, move_file_with_fallback, unix_secs_to_ymd};
use rawr_platform::{default_sidecar_path, find_sidecar_case_aware};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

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
    let source_set: HashSet<String> = entries
        .iter()
        .map(|e| normalize_path_key(&e.path))
        .collect();

    let mut previews = Vec::with_capacity(entries.len());
    let mut target_counts: HashMap<String, usize> = HashMap::new();

    for (idx, entry) in entries.iter().enumerate() {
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
        let old_key = normalize_path_key(&preview.old_path);
        let new_key = normalize_path_key(&preview.new_path);
        let duplicate_in_batch = target_counts.get(&new_key).copied().unwrap_or(0) > 1;
        let collides_external =
            new_key != old_key && preview.new_path.exists() && !source_set.contains(&new_key);
        let invalid_name = preview.new_name.trim().is_empty();

        preview.conflict = duplicate_in_batch || collides_external || invalid_name;
    }

    previews
}

struct PlannedRename {
    old_path: PathBuf,
    tmp_path: PathBuf,
    new_path: PathBuf,
    sidecars: Vec<(PathBuf, PathBuf, PathBuf)>,
}

/// Executes a conflict-free batch rename using a safe 2-phase temp rename so cyclic
/// swaps (`A <-> B`), sequential shifts (`1 -> 2, 2 -> 3`), and case-only renames succeed
/// without overwriting files. Accompanying `.xmp`, `.rawr.json`, and `.rawrcomp` sidecars
/// are moved in lockstep, and the SQLite catalog (including albums and stacks) is updated atomically.
pub fn execute_batch_rename(
    service: &CatalogService,
    previews: &[BatchRenamePreview],
) -> Result<Vec<(PathBuf, PathBuf)>, String> {
    if let Some(bad) = previews.iter().find(|p| p.conflict) {
        return Err(format!(
            "Cannot execute batch rename due to filename conflict on '{}'",
            bad.new_name
        ));
    }

    let pid = std::process::id();
    let mut plans: Vec<PlannedRename> = Vec::new();
    let mut results: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(previews.len());

    for (idx, preview) in previews.iter().enumerate() {
        if preview.old_path == preview.new_path {
            results.push((preview.old_path.clone(), preview.new_path.clone()));
            continue;
        }
        if !preview.old_path.exists() {
            return Err(format!(
                "Source file does not exist: '{}'",
                preview.old_path.display()
            ));
        }

        let parent = preview
            .old_path
            .parent()
            .ok_or_else(|| format!("Invalid source path: '{}'", preview.old_path.display()))?;
        let tmp_path = unique_temp_path(parent, pid, idx, &preview.old_name);

        let mut sidecars = Vec::new();
        for ext in ["xmp", "rawr.json"] {
            if let Some(old_sc) = find_sidecar_case_aware(&preview.old_path, ext) {
                let new_sc = default_sidecar_path(&preview.new_path, ext);
                let tmp_sc = unique_temp_path(
                    old_sc.parent().unwrap_or(parent),
                    pid,
                    idx,
                    &format!("sc_{ext}_{}", preview.old_name),
                );
                sidecars.push((old_sc, tmp_sc, new_sc));
            }
        }
        let old_comp = rawr_core::ComposeDocument::sidecar_path_for(&preview.old_path);
        if old_comp.is_file() {
            let new_comp = rawr_core::ComposeDocument::sidecar_path_for(&preview.new_path);
            let tmp_comp = unique_temp_path(
                old_comp.parent().unwrap_or(parent),
                pid,
                idx,
                &format!("sc_rawrcomp_{}", preview.old_name),
            );
            sidecars.push((old_comp, tmp_comp, new_comp));
        }

        plans.push(PlannedRename {
            old_path: preview.old_path.clone(),
            tmp_path,
            new_path: preview.new_path.clone(),
            sidecars,
        });
    }

    if plans.is_empty() {
        return Ok(results);
    }

    // Phase 1: Move all changing media files & sidecars to temporary names.
    let mut moved_phase1: Vec<(PathBuf, PathBuf)> = Vec::new();
    for plan in &plans {
        if let Err(err) = move_file_with_fallback(&plan.old_path, &plan.tmp_path) {
            rollback_moves(&moved_phase1);
            return Err(err);
        }
        moved_phase1.push((plan.old_path.clone(), plan.tmp_path.clone()));

        for (old_sc, tmp_sc, _) in &plan.sidecars {
            if let Err(err) = move_file_with_fallback(old_sc, tmp_sc) {
                rollback_moves(&moved_phase1);
                return Err(err);
            }
            moved_phase1.push((old_sc.clone(), tmp_sc.clone()));
        }
    }

    // Phase 2: Move all temporary files & sidecars into their final target paths.
    // Track every completed `(tmp -> new)` move so any failure cleanly rolls back
    // all Phase 2 moves (`new -> tmp`) and all Phase 1 moves (`tmp -> old`).
    let mut moved_phase2: Vec<(PathBuf, PathBuf)> = Vec::new();
    for plan in &plans {
        if let Err(err) = move_file_with_fallback(&plan.tmp_path, &plan.new_path) {
            rollback_moves(&moved_phase2);
            rollback_moves(&moved_phase1);
            return Err(err);
        }
        moved_phase2.push((plan.tmp_path.clone(), plan.new_path.clone()));

        for (_, tmp_sc, new_sc) in &plan.sidecars {
            if let Err(err) = move_file_with_fallback(tmp_sc, new_sc) {
                rollback_moves(&moved_phase2);
                rollback_moves(&moved_phase1);
                return Err(err);
            }
            moved_phase2.push((tmp_sc.clone(), new_sc.clone()));
        }
    }

    // Phase 3: Update SQLite index (albums & stacks preserved) inside ONE transaction,
    // using 2-phase DB paths when any destination overlaps another item's original path.
    let old_keys: HashSet<String> = plans
        .iter()
        .map(|p| normalize_path_key(&p.old_path))
        .collect();
    let needs_db_two_phase = plans
        .iter()
        .any(|p| old_keys.contains(&normalize_path_key(&p.new_path)));

    let rename_pairs: Vec<(PathBuf, PathBuf)> = plans
        .iter()
        .map(|p| (p.old_path.clone(), p.new_path.clone()))
        .collect();
    service
        .rename_indexed_photos_batch(&rename_pairs, needs_db_two_phase)
        .map_err(|e| format!("Failed to update catalog after rename: {e}"))?;

    for plan in plans {
        results.push((plan.old_path, plan.new_path));
    }

    Ok(results)
}

fn rollback_moves(moved: &[(PathBuf, PathBuf)]) {
    for (orig, tmp) in moved.iter().rev() {
        let _ = move_file_with_fallback(tmp, orig);
    }
}

fn unique_temp_path(dir: &Path, pid: u32, idx: usize, hint: &str) -> PathBuf {
    let safe_hint: String = hint
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .take(32)
        .collect();
    let mut attempt = 0usize;
    loop {
        let candidate = dir.join(format!(".rawr_ren_{pid}_{idx}_{attempt}_{safe_hint}.tmp"));
        if !candidate.exists() {
            return candidate;
        }
        attempt += 1;
    }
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
        assert_eq!(renamed.len(), 2);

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
