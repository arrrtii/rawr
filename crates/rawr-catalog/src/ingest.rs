//! SD card & folder import / ingest engine with date-based organization,
//! duplicate detection, template renaming, and on-ingest preset/metadata application.

use crate::folder_ops::{
    DirectorySnapshot, IncomingMediaPlan, PlannedSidecarDest, cleanup_staged_ai_migrations,
    collect_owned_source_sidecars_strict, commit_staged_ai_migrations,
    enforce_xmp_precedence_checks, ensure_regular_source_media, normalized_move_key,
    path_exists_strict, snapshot_xmp_precedence, stage_ai_caches_for_relocation,
    validate_final_directory_state,
};
#[cfg(test)]
use crate::sidecar::load_sidecar;
use crate::sidecar::{load_sidecar_checked, save_sidecar};
use rawr_core::{PickFlag, Preset};
use rawr_decode::{extract_quick_exif, is_supported_photo};
use rawr_platform::AtomicWriteError;
use rawr_platform::ai_cache::canonicalize_media_identity;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::UNIX_EPOCH;

const MAX_INGEST_COLLISION_ATTEMPTS: usize = 10_000;

/// How files are transferred during ingest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IngestMode {
    #[default]
    Copy,
    Move,
    AddInPlace,
}

impl IngestMode {
    pub const ALL: [Self; 3] = [Self::Copy, Self::Move, Self::AddInPlace];

    pub fn label(self) -> &'static str {
        match self {
            Self::Copy => "Copy to Destination",
            Self::Move => "Move to Destination",
            Self::AddInPlace => "Add in Place",
        }
    }
}

/// Destination subfolder layout for copied or moved photos.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FolderOrganization {
    Flat,
    #[default]
    ByDateYmd,
    ByDateYm,
}

impl FolderOrganization {
    pub const ALL: [Self; 3] = [Self::Flat, Self::ByDateYmd, Self::ByDateYm];

    pub fn label(self) -> &'static str {
        match self {
            Self::Flat => "Single Folder (Flat)",
            Self::ByDateYmd => "By Date (YYYY/YYYY-MM-DD)",
            Self::ByDateYm => "By Month (YYYY/YYYY-MM)",
        }
    }
}

/// Discovered photo candidate in a source folder or SD card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IngestCandidate {
    pub path: PathBuf,
    pub file_name: String,
    pub file_size: u64,
    pub capture_date: String,
    pub camera_model: Option<String>,
    pub is_duplicate: bool,
    pub selected: bool,
}

/// Configuration for running an ingest operation.
#[derive(Debug, Clone)]
pub struct IngestOptions {
    pub source_dir: PathBuf,
    pub dest_dir: PathBuf,
    pub mode: IngestMode,
    pub organization: FolderOrganization,
    pub include_subfolders: bool,
    pub skip_duplicates: bool,
    pub rename_template: Option<String>,
    pub apply_preset: Option<Preset>,
    pub add_keywords: Vec<String>,
    pub initial_rating: u8,
    pub initial_flag: PickFlag,
    pub target_album_id: Option<i64>,
    /// Optional AI enhancement cache directory so moving/copying photos with `.rawr.json`
    /// AI cache references migrates path-bound `.rawrai` ownership cleanly.
    pub ai_cache_dir: Option<PathBuf>,
}

impl Default for IngestOptions {
    fn default() -> Self {
        Self {
            source_dir: PathBuf::new(),
            dest_dir: PathBuf::new(),
            mode: IngestMode::Copy,
            organization: FolderOrganization::ByDateYmd,
            include_subfolders: true,
            skip_duplicates: true,
            rename_template: None,
            apply_preset: None,
            add_keywords: Vec::new(),
            initial_rating: 0,
            initial_flag: PickFlag::Unflagged,
            target_album_id: None,
            ai_cache_dir: None,
        }
    }
}

/// Live progress and completion report for an ingest batch.
#[derive(Debug, Clone, Default)]
pub struct IngestProgress {
    pub completed: usize,
    pub total: usize,
    pub imported_paths: Vec<PathBuf>,
    pub moved_pairs: Vec<(PathBuf, PathBuf)>,
    pub skipped_duplicates: usize,
    pub current_file: String,
    pub errors: Vec<String>,
    pub finished: bool,
}

impl IngestProgress {
    pub fn fraction(&self) -> f32 {
        if self.total == 0 {
            if self.finished { 1.0 } else { 0.0 }
        } else {
            (self.completed as f32 / self.total as f32).clamp(0.0, 1.0)
        }
    }
}

/// Scans `source_dir` for supported photos, extracts quick EXIF metadata in parallel,
/// and flags potential duplicates already present in `dest_dir` (matching filename + file size).
pub fn scan_ingest_candidates(
    source_dir: &Path,
    include_subfolders: bool,
    dest_dir: Option<&Path>,
) -> Vec<IngestCandidate> {
    let mut source_paths = Vec::new();
    collect_photo_files(source_dir, include_subfolders, &mut source_paths);

    let dest_signatures: HashSet<(String, u64)> = dest_dir
        .filter(|d| d.is_dir())
        .map(collect_dest_signatures)
        .unwrap_or_default();

    let mut candidates: Vec<IngestCandidate> = source_paths
        .par_iter()
        .filter_map(|path| {
            let meta = std::fs::metadata(path).ok()?;
            let file_size = meta.len();
            let file_name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let mtime_secs = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);

            let exif = extract_quick_exif(path);
            let capture_date = exif
                .capture_date
                .unwrap_or_else(|| unix_secs_to_ymd(mtime_secs));

            let is_duplicate =
                dest_signatures.contains(&(file_name.to_ascii_lowercase(), file_size));

            Some(IngestCandidate {
                path: path.clone(),
                file_name,
                file_size,
                capture_date,
                camera_model: exif.camera_model,
                is_duplicate,
                selected: !is_duplicate,
            })
        })
        .collect();

    candidates.sort_by(|a, b| {
        a.capture_date
            .cmp(&b.capture_date)
            .then_with(|| {
                a.file_name
                    .to_ascii_lowercase()
                    .cmp(&b.file_name.to_ascii_lowercase())
            })
            .then_with(|| a.file_name.cmp(&b.file_name))
    });

    candidates
}

/// Formats a target filename from a rename template, preserving the original extension.
///
/// Supported tokens:
/// - `{orig}`: original file stem (without extension)
/// - `{date}`: capture date (e.g. `2025-08-14`)
/// - `{camera}`: filesystem-sanitized camera model
/// - `{seq}`: sequence number
/// - `{seq:0N}`: zero-padded sequence number of width `N` (e.g. `{seq:04}` -> `0001`)
pub fn format_ingest_filename(
    template: &str,
    original_name: &str,
    capture_date: &str,
    camera: Option<&str>,
    seq: usize,
) -> String {
    let orig_path = Path::new(original_name);
    let orig_stem = orig_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| original_name.to_owned());
    let orig_ext = orig_path
        .extension()
        .map(|e| e.to_string_lossy().into_owned())
        .unwrap_or_default();

    let safe_date = sanitize_filename_component(capture_date.replace([':', '/'], "-").as_str());
    let safe_camera = camera
        .map(sanitize_filename_component)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Unknown".to_owned());

    let mut rendered = template
        .replace("{orig}", &orig_stem)
        .replace("{date}", &safe_date)
        .replace("{camera}", &safe_camera);

    rendered = replace_seq_tokens(&rendered, seq);
    let sanitized_stem = sanitize_filename_stem(&rendered);
    let final_stem = if sanitized_stem.is_empty() {
        orig_stem
    } else {
        sanitized_stem
    };

    if orig_ext.is_empty() {
        final_stem
    } else {
        let suffix = format!(".{orig_ext}");
        if final_stem
            .to_ascii_lowercase()
            .ends_with(&suffix.to_ascii_lowercase())
        {
            final_stem
        } else {
            format!("{final_stem}.{orig_ext}")
        }
    }
}

/// Executes a photo ingest batch, invoking `on_progress` after each item and honoring `cancel`.
pub fn execute_ingest(
    service: &crate::CatalogService,
    candidates: &[IngestCandidate],
    options: &IngestOptions,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(&IngestProgress),
) -> IngestProgress {
    let mut skipped_duplicates = 0usize;
    let mut selected_items: Vec<&IngestCandidate> = Vec::new();

    for c in candidates {
        if options.skip_duplicates && c.is_duplicate {
            skipped_duplicates += 1;
            continue;
        }
        if c.selected {
            selected_items.push(c);
        }
    }

    let mut progress = IngestProgress {
        completed: 0,
        total: selected_items.len(),
        imported_paths: Vec::with_capacity(selected_items.len()),
        moved_pairs: Vec::new(),
        skipped_duplicates,
        current_file: String::new(),
        errors: Vec::new(),
        finished: false,
    };

    let apply_metadata = options.apply_preset.is_some()
        || !options.add_keywords.is_empty()
        || options.initial_rating > 0
        || options.initial_flag != PickFlag::Unflagged;

    // Preplan all Copy/Move destinations across the entire batch BEFORE mutating disk or
    // writing metadata so RAW+JPEG pairs keep paired names while cross-name aliases and
    // existing destination neighbor sidecar conflicts get clean collision-free names.
    let mut src_snaps = HashMap::<PathBuf, DirectorySnapshot>::new();
    let mut dst_snaps = HashMap::<PathBuf, DirectorySnapshot>::new();
    let mut dst_indexed_keys = HashMap::<PathBuf, HashSet<String>>::new();
    let mut planned_by_dst_dir = HashMap::<PathBuf, Vec<IncomingMediaPlan>>::new();
    let mut relocating_by_src_dir = HashMap::<PathBuf, HashSet<String>>::new();
    let empty_vacated = HashSet::new();
    if options.mode != IngestMode::AddInPlace {
        for candidate in &selected_items {
            if let Some(p) = candidate.path.parent() {
                relocating_by_src_dir
                    .entry(p.to_path_buf())
                    .or_default()
                    .insert(normalized_move_key(&candidate.path));
            }
        }
    }

    let mut transfer_plan: Vec<Result<(&IngestCandidate, PathBuf), String>> =
        Vec::with_capacity(selected_items.len());
    for (idx, candidate) in selected_items.iter().enumerate() {
        match options.mode {
            IngestMode::AddInPlace => {
                let checked = ensure_regular_source_media(&candidate.path)
                    .map(|()| (*candidate, candidate.path.clone()))
                    .map_err(|e| e.to_string());
                transfer_plan.push(checked);
            }
            IngestMode::Copy | IngestMode::Move => {
                let target_dir = compute_target_dir(
                    &options.dest_dir,
                    options.organization,
                    &candidate.capture_date,
                );
                let target_name = match options
                    .rename_template
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    Some(tmpl) => format_ingest_filename(
                        tmpl,
                        &candidate.file_name,
                        &candidate.capture_date,
                        candidate.camera_model.as_deref(),
                        idx + 1,
                    ),
                    None => candidate.file_name.clone(),
                };
                let planned = (|| -> Result<PathBuf, String> {
                    ensure_regular_source_media(&candidate.path).map_err(|e| e.to_string())?;
                    let src_parent = candidate
                        .path
                        .parent()
                        .ok_or_else(|| {
                            format!("Invalid source path: {}", candidate.path.display())
                        })?
                        .to_path_buf();
                    if let std::collections::hash_map::Entry::Vacant(slot) =
                        src_snaps.entry(src_parent.clone())
                    {
                        let snap = DirectorySnapshot::scan(slot.key()).map_err(|e| {
                            format!("Failed to inspect '{}': {e}", slot.key().display())
                        })?;
                        slot.insert(snap);
                    }
                    if let std::collections::hash_map::Entry::Vacant(slot) =
                        dst_snaps.entry(target_dir.clone())
                    {
                        let snap = DirectorySnapshot::scan(slot.key()).map_err(|e| {
                            format!("Failed to inspect '{}': {e}", slot.key().display())
                        })?;
                        slot.insert(snap);
                    }
                    if let std::collections::hash_map::Entry::Vacant(slot) =
                        dst_indexed_keys.entry(target_dir.clone())
                    {
                        let keys = service
                            .db()
                            .indexed_dest_keys_under(slot.key(), &empty_vacated)
                            .map_err(|e| format!("Failed to inspect catalog entries: {e}"))?;
                        slot.insert(keys);
                    }
                    let incoming_list = planned_by_dst_dir.entry(target_dir.clone()).or_default();
                    let plan_ctx = IngestPlanCtx {
                        src_snap: &src_snaps[&src_parent],
                        relocating_keys: &relocating_by_src_dir[&src_parent],
                        dir: &target_dir,
                        dst_snap: &dst_snaps[&target_dir],
                        existing_planned: incoming_list,
                        blocked_indexed_keys: &dst_indexed_keys[&target_dir],
                    };
                    let (dest_path, incoming_plan) =
                        unique_dest_path_planned(&candidate.path, &target_name, &plan_ctx)?;
                    incoming_list.push(incoming_plan);
                    Ok(dest_path)
                })();
                transfer_plan.push(planned.map(|dst| (*candidate, dst)));
            }
        }
    }

    // Phase 1: Transfer all planned media & sidecars (publishing Move progress immediately
    // on each committed move before metadata persistence runs).
    let mut arrived_paths: Vec<PathBuf> = Vec::with_capacity(selected_items.len());
    for entry in transfer_plan {
        if cancel.load(Ordering::Acquire) {
            break;
        }
        match entry {
            Ok((candidate, dest_path)) => {
                progress.current_file = candidate.file_name.clone();
                let transfer_res: Result<Vec<String>, String> = match options.mode {
                    IngestMode::AddInPlace => Ok(Vec::new()),
                    IngestMode::Copy | IngestMode::Move => {
                        if let Some(parent) = dest_path.parent()
                            && let Err(err) = std::fs::create_dir_all(parent)
                        {
                            Err(format!(
                                "Failed to create directory '{}': {err}",
                                parent.display()
                            ))
                        } else {
                            match options.mode {
                                IngestMode::Copy => match service
                                    .db()
                                    .find_indexed_destination_conflict(
                                        std::slice::from_ref(&dest_path),
                                        &empty_vacated,
                                    ) {
                                    Ok(Some((_, stored))) => Err(format!(
                                        "Destination '{}' collides with existing catalog entry '{stored}'",
                                        dest_path.display()
                                    )),
                                    Ok(None) => copy_media_and_sidecars(
                                        &candidate.path,
                                        &dest_path,
                                        options.ai_cache_dir.as_deref(),
                                    ),
                                    Err(e) => Err(format!("Catalog conflict check failed: {e}")),
                                },
                                IngestMode::Move => {
                                    match service.move_photo_pairs(
                                        &[(candidate.path.clone(), dest_path.clone())],
                                        options.ai_cache_dir.as_deref(),
                                    ) {
                                        Ok(outcome) => {
                                            progress.moved_pairs.extend(outcome.moved_pairs);
                                            // Publish committed move immediately before any
                                            // subsequent fallible work (e.g. metadata writes).
                                            on_progress(&progress);
                                            Ok(outcome.warnings)
                                        }
                                        Err(e) => Err(e.to_string()),
                                    }
                                }
                                IngestMode::AddInPlace => unreachable!(),
                            }
                        }
                    }
                };
                match transfer_res {
                    Ok(warnings) => {
                        progress.errors.extend(warnings);
                        progress.imported_paths.push(dest_path.clone());
                        arrived_paths.push(dest_path);
                    }
                    Err(err) => {
                        progress.errors.push(err);
                    }
                }
            }
            Err(err) => {
                progress.errors.push(err);
            }
        }

        progress.completed += 1;
        on_progress(&progress);
    }

    // Phase 2: Apply on-ingest metadata AFTER all planned media files have arrived on disk so
    // same-stem RAW+JPEG pairs automatically resolve disambiguated full-filename sidecars.
    if apply_metadata {
        for dest_path in &arrived_paths {
            if cancel.load(Ordering::Acquire) {
                break;
            }
            if let Err(err) = apply_ingest_metadata(dest_path, options) {
                progress.errors.push(format!(
                    "Imported '{}' but failed to write sidecar metadata: {err}",
                    dest_path.display()
                ));
            }
        }
    }

    progress.finished = true;
    on_progress(&progress);
    progress
}

fn apply_ingest_metadata(dest_path: &Path, options: &IngestOptions) -> std::io::Result<()> {
    let loaded = load_sidecar_checked(dest_path);
    if let Some(err) = loaded.rawr_json_error {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            err.to_string(),
        ));
    }
    let mut doc = loaded.doc;
    if let Some(preset) = &options.apply_preset {
        preset.apply_to(doc.active_recipe_mut());
    }
    for kw in &options.add_keywords {
        let trimmed = kw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let exists = doc
            .curation
            .keywords
            .iter()
            .any(|k| k.eq_ignore_ascii_case(trimmed));
        if !exists {
            doc.curation.keywords.push(trimmed.to_owned());
        }
    }
    if options.initial_rating > 0 {
        doc.curation.rating = options.initial_rating.min(5);
    }
    if options.initial_flag != PickFlag::Unflagged {
        doc.curation.flag = options.initial_flag;
    }
    save_sidecar(dest_path, &doc)
}

enum CopyCreateFailure {
    BeforeCreate(String),
    AfterCreateDurability(String),
}

fn copy_file_no_clobber_preserving_mtime(src: &Path, dst: &Path) -> Result<(), CopyCreateFailure> {
    let src_mtime = std::fs::metadata(src)
        .and_then(|m| m.modified())
        .map_err(|e| {
            CopyCreateFailure::BeforeCreate(format!(
                "Failed to read modification time of '{}': {e}",
                src.display()
            ))
        })?;
    rawr_platform::atomic_create_new_with_status_mtime(
        dst,
        rawr_platform::Durability::Durable,
        Some(src_mtime),
        |writer| {
            let mut src_file = std::fs::File::open(src)?;
            std::io::copy(&mut src_file, writer)?;
            Ok(())
        },
    )
    .map_err(|err| match err {
        AtomicWriteError::BeforeReplace(e) => CopyCreateFailure::BeforeCreate(format!(
            "Failed to copy '{}' to '{}': {e}",
            src.display(),
            dst.display()
        )),
        AtomicWriteError::AfterReplaceDurability(e) => {
            CopyCreateFailure::AfterCreateDurability(format!(
                "Copied '{}' to '{}', but directory sync failed: {e}",
                src.display(),
                dst.display()
            ))
        }
    })
}

fn cleanup_created_copy_files(
    created: &[PathBuf],
    ai_cache_dir: Option<&Path>,
    staged_ai: Option<&crate::folder_ops::StagedAiMigration>,
    primary_err: String,
) -> String {
    let mut rb_errs = Vec::new();
    for p in created.iter().rev() {
        if let Err(rm_err) = std::fs::remove_file(p) {
            rb_errs.push(format!("failed to remove '{}': {rm_err}", p.display()));
        }
    }
    if rb_errs.is_empty() {
        if let (Some(cache_dir), Some(item)) = (ai_cache_dir, staged_ai) {
            cleanup_staged_ai_migrations(cache_dir, std::slice::from_ref(item));
        }
        primary_err
    } else {
        format!(
            "{primary_err}; INCOMPLETE CLEANUP (staged AI caches preserved): {}",
            rb_errs.join("; ")
        )
    }
}

fn copy_media_and_sidecars(
    src: &Path,
    dst: &Path,
    ai_cache_dir: Option<&Path>,
) -> Result<Vec<String>, String> {
    ensure_regular_source_media(src).map_err(|e| e.to_string())?;
    let src_parent = src
        .parent()
        .ok_or_else(|| format!("Invalid source path: '{}'", src.display()))?;
    let dst_parent = dst
        .parent()
        .ok_or_else(|| format!("Invalid destination path: '{}'", dst.display()))?;
    let src_snap = DirectorySnapshot::scan(src_parent)
        .map_err(|e| format!("Failed to inspect '{}': {e}", src_parent.display()))?;
    let dst_snap = DirectorySnapshot::scan(dst_parent)
        .map_err(|e| format!("Failed to inspect '{}': {e}", dst_parent.display()))?;
    let mut reloc_keys = HashSet::new();
    reloc_keys.insert(normalized_move_key(src));
    let owned = collect_owned_source_sidecars_strict(src, dst, &src_snap, &reloc_keys, false)?;

    let incoming = IncomingMediaPlan {
        dst_media: dst.to_path_buf(),
        sidecars: owned
            .iter()
            .map(|sc| PlannedSidecarDest {
                dst_path: sc.dst_path.clone(),
                is_stem_only: sc.is_stem_only,
            })
            .collect(),
    };
    let empty = HashSet::new();
    validate_final_directory_state(
        dst_parent,
        &dst_snap,
        &empty,
        &empty,
        std::slice::from_ref(&incoming),
        false,
    )?;

    let sidecars: Vec<(PathBuf, PathBuf)> = owned
        .into_iter()
        .map(|sc| (sc.src_path, sc.dst_path))
        .collect();
    let old_canon = canonicalize_media_identity(src);
    let staged_ai = stage_ai_caches_for_relocation(
        ai_cache_dir,
        src,
        &old_canon,
        dst,
        sidecars.iter().map(|(s, d)| (s, d)),
    )?;
    let non_ai_xmp_check = if staged_ai.is_none() {
        snapshot_xmp_precedence(sidecars.iter().map(|(s, d)| (s, d)))?
    } else {
        None
    };

    let mut created = Vec::new();
    match copy_file_no_clobber_preserving_mtime(src, dst) {
        Ok(()) => created.push(dst.to_path_buf()),
        Err(CopyCreateFailure::BeforeCreate(err)) => {
            return Err(cleanup_created_copy_files(
                &created,
                ai_cache_dir,
                staged_ai.as_ref(),
                err,
            ));
        }
        Err(CopyCreateFailure::AfterCreateDurability(err)) => {
            created.push(dst.to_path_buf());
            return Err(cleanup_created_copy_files(
                &created,
                ai_cache_dir,
                staged_ai.as_ref(),
                err,
            ));
        }
    }

    for (src_sc, dst_sc) in sidecars {
        match copy_file_no_clobber_preserving_mtime(&src_sc, &dst_sc) {
            Ok(()) => created.push(dst_sc),
            Err(CopyCreateFailure::BeforeCreate(err)) => {
                return Err(cleanup_created_copy_files(
                    &created,
                    ai_cache_dir,
                    staged_ai.as_ref(),
                    err,
                ));
            }
            Err(CopyCreateFailure::AfterCreateDurability(err)) => {
                created.push(dst_sc);
                return Err(cleanup_created_copy_files(
                    &created,
                    ai_cache_dir,
                    staged_ai.as_ref(),
                    err,
                ));
            }
        }
    }

    let mut warnings = match (ai_cache_dir, staged_ai) {
        (Some(cache_dir), Some(item)) => {
            // Ingest Copy keeps the source photo intact, so NEVER prune the source's cache!
            commit_staged_ai_migrations(cache_dir, vec![item], false)
        }
        _ => Vec::new(),
    };
    if let Some(chk) = non_ai_xmp_check {
        enforce_xmp_precedence_checks(&[chk], &mut warnings);
    }
    Ok(warnings)
}

fn compute_target_dir(
    dest_root: &Path,
    organization: FolderOrganization,
    capture_date: &str,
) -> PathBuf {
    match organization {
        FolderOrganization::Flat => dest_root.to_path_buf(),
        FolderOrganization::ByDateYmd => {
            if let Some((year, ymd)) = parse_ymd_parts(capture_date) {
                dest_root.join(year).join(ymd)
            } else {
                dest_root.join("Unknown Date")
            }
        }
        FolderOrganization::ByDateYm => {
            if let Some((year, ymd)) = parse_ymd_parts(capture_date) {
                dest_root.join(year).join(&ymd[..7])
            } else {
                dest_root.join("Unknown Date")
            }
        }
    }
}

fn parse_ymd_parts(date: &str) -> Option<(&str, &str)> {
    let trimmed = date.trim();
    if trimmed.len() < 10 {
        return None;
    }
    let b = trimmed.as_bytes();
    if b[0..4].iter().all(u8::is_ascii_digit)
        && b[4] == b'-'
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[7] == b'-'
        && b[8..10].iter().all(u8::is_ascii_digit)
    {
        Some((&trimmed[..4], &trimmed[..10]))
    } else {
        None
    }
}

struct IngestPlanCtx<'a> {
    src_snap: &'a DirectorySnapshot,
    relocating_keys: &'a HashSet<String>,
    dir: &'a Path,
    dst_snap: &'a DirectorySnapshot,
    existing_planned: &'a [IncomingMediaPlan],
    blocked_indexed_keys: &'a HashSet<String>,
}

fn try_candidate_in_plan(
    src_media: &Path,
    candidate: &Path,
    ctx: &IngestPlanCtx<'_>,
) -> Result<Option<IncomingMediaPlan>, String> {
    if path_exists_strict(candidate)?
        || ctx
            .blocked_indexed_keys
            .contains(&normalized_move_key(&canonicalize_media_identity(
                candidate,
            )))
    {
        return Ok(None);
    }
    let owned = collect_owned_source_sidecars_strict(
        src_media,
        candidate,
        ctx.src_snap,
        ctx.relocating_keys,
        false,
    )?;
    let incoming = IncomingMediaPlan {
        dst_media: candidate.to_path_buf(),
        sidecars: owned
            .into_iter()
            .map(|sc| PlannedSidecarDest {
                dst_path: sc.dst_path,
                is_stem_only: sc.is_stem_only,
            })
            .collect(),
    };
    let mut trial = ctx.existing_planned.to_vec();
    trial.push(incoming.clone());
    let empty = HashSet::new();
    match validate_final_directory_state(ctx.dir, ctx.dst_snap, &empty, &empty, &trial, false) {
        Ok(()) => Ok(Some(incoming)),
        Err(_) => Ok(None),
    }
}

fn unique_dest_path_planned(
    src_media: &Path,
    file_name: &str,
    ctx: &IngestPlanCtx<'_>,
) -> Result<(PathBuf, IncomingMediaPlan), String> {
    let candidate = ctx.dir.join(file_name);
    if let Some(plan) = try_candidate_in_plan(src_media, &candidate, ctx)? {
        return Ok((candidate, plan));
    }

    let p = Path::new(file_name);
    let stem = p
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| file_name.to_owned());
    let ext = p.extension().map(|e| e.to_string_lossy().into_owned());

    for counter in 1..=MAX_INGEST_COLLISION_ATTEMPTS {
        let next_name = match &ext {
            Some(e) if !e.is_empty() => format!("{stem}_{counter}.{e}"),
            _ => format!("{stem}_{counter}"),
        };
        let next_path = ctx.dir.join(next_name);
        if let Some(plan) = try_candidate_in_plan(src_media, &next_path, ctx)? {
            return Ok((next_path, plan));
        }
    }
    Err(format!(
        "Exhausted {MAX_INGEST_COLLISION_ATTEMPTS} collision-free destination attempts for '{}' in '{}'",
        file_name,
        ctx.dir.display()
    ))
}

fn collect_photo_files(dir: &Path, recursive: bool, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.file_type().is_file() {
            if is_supported_photo(&path) {
                out.push(path);
            }
        } else if recursive && meta.file_type().is_dir() && !is_hidden_dir(&path) {
            collect_photo_files(&path, true, out);
        }
    }
}

fn collect_dest_signatures(dir: &Path) -> HashSet<(String, u64)> {
    let mut paths = Vec::new();
    collect_photo_files(dir, true, &mut paths);
    paths
        .into_iter()
        .filter_map(|p| {
            let meta = std::fs::metadata(&p).ok()?;
            let name = p.file_name()?.to_string_lossy().to_ascii_lowercase();
            Some((name, meta.len()))
        })
        .collect()
}

pub(crate) fn is_hidden_dir(path: &Path) -> bool {
    path.file_name()
        .map(|n| n.to_string_lossy().starts_with('.'))
        .unwrap_or(false)
}

fn replace_seq_tokens(input: &str, seq: usize) -> String {
    let mut out = String::with_capacity(input.len() + 8);
    let mut rest = input;
    while let Some(idx) = rest.find("{seq") {
        out.push_str(&rest[..idx]);
        let after = &rest[idx + 4..];
        if let Some(rem) = after.strip_prefix('}') {
            out.push_str(&seq.to_string());
            rest = rem;
            continue;
        }
        if let Some(after_colon) = after.strip_prefix(':')
            && let Some(end_brace) = after_colon.find('}')
        {
            let spec = &after_colon[..end_brace];
            let width_str = spec.strip_prefix('0').unwrap_or(spec);
            if !width_str.is_empty()
                && width_str.bytes().all(|b| b.is_ascii_digit())
                && let Ok(width) = width_str.parse::<usize>()
            {
                let width = width.min(16);
                out.push_str(&format!("{seq:0width$}"));
                rest = &after_colon[end_brace + 1..];
                continue;
            }
        }
        // Not a valid seq token; emit literal prefix and advance.
        out.push_str("{seq");
        rest = after;
    }
    out.push_str(rest);
    out
}

fn sanitize_filename_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_sep = false;
    for ch in input.trim().chars() {
        let invalid =
            matches!(ch, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') || ch.is_control();
        if invalid || ch.is_whitespace() {
            if !out.is_empty() && !prev_sep {
                out.push('_');
                prev_sep = true;
            }
        } else {
            out.push(ch);
            prev_sep = false;
        }
    }
    out.trim_matches(['_', '.']).to_owned()
}

fn sanitize_filename_stem(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.trim().chars() {
        let invalid =
            matches!(ch, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') || ch.is_control();
        if invalid {
            out.push('_');
        } else {
            out.push(ch);
        }
    }
    out.trim_end_matches([' ', '.']).trim_start().to_owned()
}

/// Converts a UNIX timestamp in seconds (UTC) to ISO `"YYYY-MM-DD"` using Howard Hinnant's
/// civil-from-days algorithm.
pub(crate) fn unix_secs_to_ymd(secs: i64) -> String {
    let days = secs.div_euclid(86_400);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}")
}

#[cfg(test)]
#[path = "ingest_tests.rs"]
mod tests;
