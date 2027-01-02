//! Deterministic batch & publish export destination planning and source-overwrite protection.

use crate::{
    ExportError, ExportSettings, render_filename_template, render_multi_crop_filename_template,
};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

const MAX_EXPORT_COLLISION_ATTEMPTS: u32 = 10_000;

/// Destination promotion policy for export file writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputOverwritePolicy {
    /// Enforce kernel-level atomic no-clobber (`hard_link` / `create_new`): fail with
    /// `AlreadyExists` if any file or directory exists at the destination at promotion time.
    /// Default for all newly allocated export destinations.
    NoClobber,
    /// Atomically replace an explicitly owned prior output (e.g., republishing a tracked
    /// Publish Service output with a persisted SHA-256 digest).
    ReplaceOwned([u8; 32]),
    /// Explicit, interactive Save As confirmation. Never used by automated jobs.
    UserConfirmed,
}

/// Input item for [`plan_batch_export_paths`] and [`plan_batch_export_paths_with_reserved`].
#[derive(Debug, Clone, Copy)]
pub struct ExportDestinationInput<'a> {
    pub source_name: &'a str,
    pub source_path: Option<&'a Path>,
}

/// Input item for [`plan_publish_service_paths`] representing a tracked Publish Service member
/// (both unchanged previously published items and pending items).
#[derive(Debug, Clone, Copy)]
pub struct PublishDestinationInput<'a> {
    pub source_name: &'a str,
    pub source_path: &'a Path,
    /// Previously persisted `published_output_path`, if any.
    pub existing_output_path: Option<&'a Path>,
    pub output_sha256: Option<[u8; 32]>,
    /// `true` when this photo is already up-to-date and will not be re-exported in this run.
    pub is_unchanged: bool,
}

impl PublishDestinationInput<'_> {
    fn verified_output(&self) -> Option<&Path> {
        let path = self.existing_output_path?;
        let expected = self.output_sha256?;
        (rawr_platform::file_sha256(path).ok() == Some(expected)).then_some(path)
    }
}

fn validate_output_dir(dir: &Path) -> Result<(), ExportError> {
    match fs::metadata(dir) {
        Ok(meta) if !meta.is_dir() => Err(io::Error::new(
            io::ErrorKind::NotADirectory,
            format!("Output path is not a directory: {}", dir.display()),
        )
        .into()),
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e.into()),
        _ => Ok(()),
    }
}

fn normalized_file_identity(path: &Path) -> String {
    let resolved = fs::canonicalize(path).unwrap_or_else(|_| {
        let parent_canon = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .and_then(|p| fs::canonicalize(p).ok());
        match (parent_canon, path.file_name()) {
            (Some(parent), Some(name)) => parent.join(name),
            _ => std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf()),
        }
    });
    let s = resolved.to_string_lossy().replace('\\', "/");
    let trimmed = s.strip_prefix("//?/").unwrap_or(&s);
    if cfg!(any(target_os = "windows", target_os = "macos")) {
        trimmed.to_ascii_lowercase()
    } else {
        trimmed.to_owned()
    }
}

fn path_is_inside_dir(path: &Path, dir: &Path) -> bool {
    let Some(parent) = path.parent() else {
        return false;
    };
    normalized_file_identity(parent) == normalized_file_identity(dir)
}

/// Returns `true` when `a` and `b` resolve to the same filesystem path (handling relative
/// paths, canonicalized parents, and Windows/macOS case insensitivity).
pub fn paths_refer_to_same_file(a: &Path, b: &Path) -> bool {
    normalized_file_identity(a) == normalized_file_identity(b)
}

fn candidate_exists_unowned_strict(candidate: &Path) -> Result<bool, ExportError> {
    match fs::symlink_metadata(candidate) {
        Ok(_) => Ok(true),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(ExportError::Io(err)),
    }
}

fn resolve_unique_export_path(
    base_stem: &str,
    ext: &str,
    settings: &ExportSettings,
    protected_sources: &HashSet<String>,
    reserved_outputs: &mut HashSet<String>,
    stem_counters: &mut HashMap<(String, bool), u32>,
) -> Result<PathBuf, ExportError> {
    let initial = settings.output_dir.join(format!("{base_stem}.{ext}"));
    let initial_key = normalized_file_identity(&initial);

    if !protected_sources.contains(&initial_key)
        && !reserved_outputs.contains(&initial_key)
        && !candidate_exists_unowned_strict(&initial)?
    {
        reserved_outputs.insert(initial_key);
        return Ok(initial);
    }

    let collides_with_source = protected_sources.contains(&initial_key);
    if collides_with_source {
        let candidate = settings
            .output_dir
            .join(format!("{base_stem}_export.{ext}"));
        let key = normalized_file_identity(&candidate);
        if !protected_sources.contains(&key)
            && !reserved_outputs.contains(&key)
            && !candidate_exists_unowned_strict(&candidate)?
        {
            reserved_outputs.insert(key);
            return Ok(candidate);
        }
    }

    let counter_key = (base_stem.to_ascii_lowercase(), collides_with_source);
    let suffix = stem_counters.entry(counter_key).or_insert(2);
    for _ in 0..MAX_EXPORT_COLLISION_ATTEMPTS {
        let candidate = if collides_with_source {
            settings
                .output_dir
                .join(format!("{base_stem}_export_{}.{}", *suffix, ext))
        } else {
            settings
                .output_dir
                .join(format!("{base_stem}_{}.{}", *suffix, ext))
        };
        let key = normalized_file_identity(&candidate);
        *suffix = suffix.saturating_add(1);
        if !protected_sources.contains(&key)
            && !reserved_outputs.contains(&key)
            && !candidate_exists_unowned_strict(&candidate)?
        {
            reserved_outputs.insert(key);
            return Ok(candidate);
        }
    }

    Err(ExportError::Io(io::Error::new(
        io::ErrorKind::AlreadyExists,
        format!(
            "exhausted {MAX_EXPORT_COLLISION_ATTEMPTS} collision-free export destination attempts for '{base_stem}.{ext}' in '{}'",
            settings.output_dir.display()
        ),
    )))
}

/// Fallible, bounded variant of [`plan_batch_export_paths`].
pub fn try_plan_batch_export_paths(
    items: &[ExportDestinationInput<'_>],
    settings: &ExportSettings,
) -> Result<Vec<PathBuf>, ExportError> {
    try_plan_batch_export_paths_with_reserved(items, settings, &[])
}

/// Fallible, bounded variant of [`plan_batch_export_paths_with_reserved`] that immediately
/// propagates filesystem inspection errors (e.g. permission denied or `ENAMETOOLONG`) and
/// caps collision suffixes instead of looping indefinitely.
pub fn try_plan_batch_export_paths_with_reserved(
    items: &[ExportDestinationInput<'_>],
    settings: &ExportSettings,
    pre_reserved: &[PathBuf],
) -> Result<Vec<PathBuf>, ExportError> {
    validate_output_dir(&settings.output_dir)?;
    let mut protected_sources = HashSet::<String>::with_capacity(items.len());
    for item in items {
        if let Some(src) = item.source_path {
            protected_sources.insert(normalized_file_identity(src));
        }
    }

    let mut reserved_outputs = HashSet::<String>::with_capacity(items.len() + pre_reserved.len());
    for reserved in pre_reserved {
        reserved_outputs.insert(normalized_file_identity(reserved));
    }

    let ext = settings.format.extension();
    let mut stem_counters = HashMap::<(String, bool), u32>::new();
    let mut planned = Vec::with_capacity(items.len());

    for (idx, item) in items.iter().enumerate() {
        let base_stem =
            render_filename_template(&settings.filename_template, item.source_name, idx + 1);
        let chosen = resolve_unique_export_path(
            &base_stem,
            ext,
            settings,
            &protected_sources,
            &mut reserved_outputs,
            &mut stem_counters,
        )?;
        planned.push(chosen);
    }

    Ok(planned)
}

pub use try_plan_batch_export_paths as plan_batch_export_paths;
pub use try_plan_batch_export_paths_with_reserved as plan_batch_export_paths_with_reserved;

/// Plans deterministic, collision-free, source-protecting destination paths for a Multi-Crop
/// batch producing `variant_tags.len()` deliverables per input photo.
pub fn try_plan_multi_crop_export_paths(
    items: &[ExportDestinationInput<'_>],
    variant_tags: &[String],
    settings: &ExportSettings,
) -> Result<Vec<Vec<PathBuf>>, ExportError> {
    try_plan_multi_crop_export_paths_with_reserved(items, variant_tags, settings, &[])
}

/// Like [`try_plan_multi_crop_export_paths`], also reserving `pre_reserved` destinations claimed
/// by concurrent queued export batches.
pub fn try_plan_multi_crop_export_paths_with_reserved(
    items: &[ExportDestinationInput<'_>],
    variant_tags: &[String],
    settings: &ExportSettings,
    pre_reserved: &[PathBuf],
) -> Result<Vec<Vec<PathBuf>>, ExportError> {
    validate_output_dir(&settings.output_dir)?;
    if variant_tags.is_empty() {
        return Ok(vec![Vec::new(); items.len()]);
    }

    let mut protected_sources = HashSet::<String>::with_capacity(items.len());
    for item in items {
        if let Some(src) = item.source_path {
            protected_sources.insert(normalized_file_identity(src));
        }
    }

    let total_outputs = items.len().saturating_mul(variant_tags.len());
    let mut reserved_outputs = HashSet::<String>::with_capacity(total_outputs + pre_reserved.len());
    for reserved in pre_reserved {
        reserved_outputs.insert(normalized_file_identity(reserved));
    }

    let ext = settings.format.extension();
    let mut stem_counters = HashMap::<(String, bool), u32>::new();
    let mut planned = Vec::with_capacity(items.len());

    for (idx, item) in items.iter().enumerate() {
        let mut per_photo = Vec::with_capacity(variant_tags.len());
        for tag in variant_tags {
            let base_stem = render_multi_crop_filename_template(
                &settings.filename_template,
                item.source_name,
                idx + 1,
                tag,
            );
            let chosen = resolve_unique_export_path(
                &base_stem,
                ext,
                settings,
                &protected_sources,
                &mut reserved_outputs,
                &mut stem_counters,
            )?;
            per_photo.push(chosen);
        }
        planned.push(per_photo);
    }

    Ok(planned)
}

/// Fallible, bounded variant of [`plan_publish_service_paths`] that immediately propagates
/// filesystem inspection errors and caps collision probing.
pub fn try_plan_publish_service_paths(
    all_items: &[PublishDestinationInput<'_>],
    settings: &ExportSettings,
) -> Result<Vec<PathBuf>, ExportError> {
    validate_output_dir(&settings.output_dir)?;
    let mut protected_sources = HashSet::<String>::with_capacity(all_items.len());
    for item in all_items {
        protected_sources.insert(normalized_file_identity(item.source_path));
    }

    let ext = settings.format.extension();
    let mut reserved_outputs = HashSet::<String>::with_capacity(all_items.len());
    let mut planned: Vec<Option<PathBuf>> = vec![None; all_items.len()];

    // Pass 1: Reserve persisted output paths for unchanged items first (strict ownership).
    for (idx, item) in all_items.iter().enumerate() {
        if item.is_unchanged
            && let Some(existing) = item.verified_output()
        {
            let key = normalized_file_identity(existing);
            if !protected_sources.contains(&key) && reserved_outputs.insert(key) {
                planned[idx] = Some(existing.to_path_buf());
            }
        }
    }

    // Pass 2: Preserve persisted output paths for modified items when still valid for the
    // current target directory and output format extension.
    for (idx, item) in all_items.iter().enumerate() {
        if planned[idx].is_some() {
            continue;
        }
        if let Some(existing) = item.verified_output() {
            let ext_matches = existing
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case(ext));
            if ext_matches && path_is_inside_dir(existing, &settings.output_dir) {
                let key = normalized_file_identity(existing);
                if !protected_sources.contains(&key) && reserved_outputs.insert(key) {
                    planned[idx] = Some(existing.to_path_buf());
                }
            }
        }
    }

    // Pass 3: Deterministically assign remaining items across the full service ordering.
    let mut stem_counters = HashMap::<(String, bool), u32>::new();
    for (idx, item) in all_items.iter().enumerate() {
        if planned[idx].is_some() {
            continue;
        }
        let base_stem =
            render_filename_template(&settings.filename_template, item.source_name, idx + 1);
        let chosen = resolve_unique_export_path(
            &base_stem,
            ext,
            settings,
            &protected_sources,
            &mut reserved_outputs,
            &mut stem_counters,
        )?;
        planned[idx] = Some(chosen);
    }

    planned
        .into_iter()
        .map(|p| {
            p.ok_or_else(|| {
                ExportError::Io(io::Error::other("Incomplete publish destination plan"))
            })
        })
        .collect()
}

pub use try_plan_publish_service_paths as plan_publish_service_paths;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ExportFormat;

    #[test]
    fn incremental_publish_preserves_duplicate_stem_ownership_and_unowned_files() {
        let root =
            std::env::temp_dir().join(format!("rawr_export_plan_publish_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dir_a = root.join("a");
        let dir_b = root.join("b");
        let out_dir = root.join("published");
        fs::create_dir_all(&dir_a).unwrap();
        fs::create_dir_all(&dir_b).unwrap();
        fs::create_dir_all(&out_dir).unwrap();

        let src_a = dir_a.join("photo.jpg");
        let src_b = dir_b.join("photo.jpg");
        fs::write(&src_a, b"raw-a").unwrap();
        fs::write(&src_b, b"raw-b").unwrap();

        let settings = ExportSettings {
            output_dir: out_dir.clone(),
            filename_template: "{orig}".to_owned(),
            format: ExportFormat::Jpeg,
            ..Default::default()
        };

        // Initial publish assigns photo.jpg to A and photo_2.jpg to B.
        let initial = plan_publish_service_paths(
            &[
                PublishDestinationInput {
                    source_name: "photo.jpg",
                    source_path: &src_a,
                    existing_output_path: None,
                    output_sha256: None,
                    is_unchanged: false,
                },
                PublishDestinationInput {
                    source_name: "photo.jpg",
                    source_path: &src_b,
                    existing_output_path: None,
                    output_sha256: None,
                    is_unchanged: false,
                },
            ],
            &settings,
        )
        .unwrap();
        assert_eq!(initial[0], out_dir.join("photo.jpg"));
        assert_eq!(initial[1], out_dir.join("photo_2.jpg"));
        fs::write(&initial[0], b"pub-a").unwrap();
        fs::write(&initial[1], b"pub-b").unwrap();

        // Incremental republish where ONLY B is modified: A's `photo.jpg` MUST stay reserved
        // and B MUST keep `photo_2.jpg` (never stealing `photo.jpg`).
        let incremental = plan_publish_service_paths(
            &[
                PublishDestinationInput {
                    source_name: "photo.jpg",
                    source_path: &src_a,
                    existing_output_path: Some(&initial[0]),
                    output_sha256: Some(rawr_platform::file_sha256(&initial[0]).unwrap()),
                    is_unchanged: true,
                },
                PublishDestinationInput {
                    source_name: "photo.jpg",
                    source_path: &src_b,
                    existing_output_path: Some(&initial[1]),
                    output_sha256: Some(rawr_platform::file_sha256(&initial[1]).unwrap()),
                    is_unchanged: false,
                },
            ],
            &settings,
        )
        .unwrap();
        assert_eq!(incremental[0], out_dir.join("photo.jpg"));
        assert_eq!(incremental[1], out_dir.join("photo_2.jpg"));

        // Source-folder export when an unrelated `photo_export.jpg` already exists on disk:
        // planner must skip `photo_export.jpg` and choose `photo_export_2.jpg`.
        let pre_existing_export = dir_a.join("photo_export.jpg");
        fs::write(&pre_existing_export, b"unrelated-existing").unwrap();
        let same_dir_settings = ExportSettings {
            output_dir: dir_a.clone(),
            filename_template: "{orig}".to_owned(),
            format: ExportFormat::Jpeg,
            ..Default::default()
        };
        let planned_same_dir = plan_batch_export_paths(
            &[ExportDestinationInput {
                source_name: "photo.jpg",
                source_path: Some(&src_a),
            }],
            &same_dir_settings,
        )
        .unwrap();
        assert_eq!(planned_same_dir[0], dir_a.join("photo_export_2.jpg"));

        // General export when an unrelated initial destination (`photo_Edit.tif`) already exists:
        // planner must preserve it and assign `photo_Edit_2.tif`.
        let pre_existing_edit = out_dir.join("photo_Edit.tif");
        fs::write(&pre_existing_edit, b"previous-external-edit").unwrap();
        let tiff_settings = ExportSettings {
            output_dir: out_dir.clone(),
            filename_template: "photo_Edit".to_owned(),
            format: ExportFormat::Tiff16,
            ..Default::default()
        };
        let planned_edit = plan_batch_export_paths(
            &[ExportDestinationInput {
                source_name: "photo_Edit",
                source_path: Some(&src_a),
            }],
            &tiff_settings,
        )
        .unwrap();
        assert_eq!(planned_edit[0], out_dir.join("photo_Edit_2.tif"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn try_plan_batch_export_fails_immediately_on_uninspectable_path() {
        let root =
            std::env::temp_dir().join(format!("rawr_export_plan_bounded_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        // A regular file treated as a parent directory causes non-NotFound inspection error
        // (ENOTDIR on Unix; invalid/not-directory path on Windows) and must NOT loop forever.
        let blocking_file = root.join("not_a_dir");
        fs::write(&blocking_file, b"file").unwrap();
        let settings = ExportSettings {
            output_dir: blocking_file.clone(),
            filename_template: "{orig}".to_owned(),
            format: ExportFormat::Jpeg,
            ..Default::default()
        };
        let res = try_plan_batch_export_paths(
            &[ExportDestinationInput {
                source_name: "photo.jpg",
                source_path: None,
            }],
            &settings,
        );
        assert!(
            matches!(res,Err(ExportError::Io(ref e)) if e.kind()==io::ErrorKind::NotADirectory)
        );

        // Overlong filename triggers immediate ENAMETOOLONG / path-length I/O error rather than spinning.
        let overlong = "a".repeat(4096);
        let long_settings = ExportSettings {
            output_dir: root.clone(),
            filename_template: overlong,
            format: ExportFormat::Jpeg,
            ..Default::default()
        };
        let long_res = try_plan_batch_export_paths(
            &[ExportDestinationInput {
                source_name: "photo.jpg",
                source_path: None,
            }],
            &long_settings,
        );
        assert!(
            matches!(long_res, Err(ExportError::Io(_))),
            "overlong template must fail immediately with ExportError::Io, got {long_res:?}"
        );

        let _ = fs::remove_dir_all(&root);
    }
}
