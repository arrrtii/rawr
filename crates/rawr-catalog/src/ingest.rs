//! SD card & folder import / ingest engine with date-based organization,
//! duplicate detection, template renaming, and on-ingest preset/metadata application.

use crate::sidecar::{load_sidecar, save_sidecar};
use rawr_core::{PickFlag, Preset};
use rawr_decode::{extract_quick_exif, is_supported_photo};
use rawr_platform::{default_sidecar_path, find_sidecar_case_aware};
use rayon::prelude::*;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::UNIX_EPOCH;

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
        }
    }
}

/// Live progress and completion report for an ingest batch.
#[derive(Debug, Clone, Default)]
pub struct IngestProgress {
    pub completed: usize,
    pub total: usize,
    pub imported_paths: Vec<PathBuf>,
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
        skipped_duplicates,
        current_file: String::new(),
        errors: Vec::new(),
        finished: false,
    };

    let apply_metadata = options.apply_preset.is_some()
        || !options.add_keywords.is_empty()
        || options.initial_rating > 0
        || options.initial_flag != PickFlag::Unflagged;

    for (idx, candidate) in selected_items.iter().enumerate() {
        if cancel.load(Ordering::Acquire) {
            break;
        }

        progress.current_file = candidate.file_name.clone();

        let dest_result: Result<PathBuf, String> = match options.mode {
            IngestMode::AddInPlace => Ok(candidate.path.clone()),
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

                if let Err(err) = std::fs::create_dir_all(&target_dir) {
                    Err(format!(
                        "Failed to create directory '{}': {err}",
                        target_dir.display()
                    ))
                } else {
                    let dest_path = unique_dest_path(&target_dir, &target_name);
                    match options.mode {
                        IngestMode::Copy => {
                            copy_media_and_sidecars(&candidate.path, &dest_path).map(|()| dest_path)
                        }
                        IngestMode::Move => {
                            move_media_and_sidecars(&candidate.path, &dest_path).map(|()| dest_path)
                        }
                        IngestMode::AddInPlace => unreachable!(),
                    }
                }
            }
        };

        match dest_result {
            Ok(dest_path) => {
                if apply_metadata && let Err(err) = apply_ingest_metadata(&dest_path, options) {
                    progress.errors.push(format!(
                        "Imported '{}' but failed to write sidecar metadata: {err}",
                        dest_path.display()
                    ));
                }
                progress.imported_paths.push(dest_path);
            }
            Err(err) => {
                progress.errors.push(err);
            }
        }

        progress.completed += 1;
        on_progress(&progress);
    }

    progress.finished = true;
    on_progress(&progress);
    progress
}

fn apply_ingest_metadata(dest_path: &Path, options: &IngestOptions) -> std::io::Result<()> {
    let mut doc = load_sidecar(dest_path);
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

fn copy_media_and_sidecars(src: &Path, dst: &Path) -> Result<(), String> {
    std::fs::copy(src, dst).map_err(|e| {
        format!(
            "Failed to copy '{}' to '{}': {e}",
            src.display(),
            dst.display()
        )
    })?;
    for ext in ["xmp", "rawr.json"] {
        if let Some(src_sidecar) = find_sidecar_case_aware(src, ext) {
            let dst_sidecar = default_sidecar_path(dst, ext);
            let _ = std::fs::copy(&src_sidecar, &dst_sidecar);
        }
    }
    let src_comp = rawr_core::ComposeDocument::sidecar_path_for(src);
    if src_comp.is_file() {
        let dst_comp = rawr_core::ComposeDocument::sidecar_path_for(dst);
        let _ = std::fs::copy(&src_comp, &dst_comp);
    }
    Ok(())
}

fn move_media_and_sidecars(src: &Path, dst: &Path) -> Result<(), String> {
    move_file_with_fallback(src, dst)?;
    for ext in ["xmp", "rawr.json"] {
        if let Some(src_sidecar) = find_sidecar_case_aware(src, ext) {
            let dst_sidecar = default_sidecar_path(dst, ext);
            let _ = move_file_with_fallback(&src_sidecar, &dst_sidecar);
        }
    }
    let src_comp = rawr_core::ComposeDocument::sidecar_path_for(src);
    if src_comp.is_file() {
        let dst_comp = rawr_core::ComposeDocument::sidecar_path_for(dst);
        let _ = move_file_with_fallback(&src_comp, &dst_comp);
    }
    Ok(())
}

pub(crate) fn move_file_with_fallback(src: &Path, dst: &Path) -> Result<(), String> {
    if std::fs::rename(src, dst).is_ok() {
        return Ok(());
    }
    std::fs::copy(src, dst).map_err(|e| {
        format!(
            "Failed to move '{}' to '{}': {e}",
            src.display(),
            dst.display()
        )
    })?;
    std::fs::remove_file(src).map_err(|e| {
        format!(
            "Copied '{}' to '{}' but failed to remove source: {e}",
            src.display(),
            dst.display()
        )
    })?;
    Ok(())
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

fn unique_dest_path(dir: &Path, file_name: &str) -> PathBuf {
    let candidate = dir.join(file_name);
    if !candidate.exists() {
        return candidate;
    }

    let p = Path::new(file_name);
    let stem = p
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| file_name.to_owned());
    let ext = p.extension().map(|e| e.to_string_lossy().into_owned());

    let mut counter = 1usize;
    loop {
        let next_name = match &ext {
            Some(e) if !e.is_empty() => format!("{stem}_{counter}.{e}"),
            _ => format!("{stem}_{counter}"),
        };
        let next_path = dir.join(next_name);
        if !next_path.exists() {
            return next_path;
        }
        counter += 1;
    }
}

fn collect_photo_files(dir: &Path, recursive: bool, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        if path.is_file() {
            if is_supported_photo(&path) {
                out.push(path);
            }
        } else if recursive && path.is_dir() && !is_hidden_dir(&path) {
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
mod tests {
    use super::*;
    use rawr_core::builtin_presets;

    #[test]
    fn unix_secs_to_ymd_handles_epoch_and_leap_days() {
        assert_eq!(unix_secs_to_ymd(0), "1970-01-01");
        // 2024-02-29 00:00:00 UTC
        assert_eq!(unix_secs_to_ymd(1_709_164_800), "2024-02-29");
        // 2025-08-14 12:00:00 UTC
        assert_eq!(unix_secs_to_ymd(1_755_172_800), "2025-08-14");
    }

    #[test]
    fn format_ingest_filename_replaces_all_tokens_and_preserves_ext() {
        let name = format_ingest_filename(
            "{date}_{camera}_{orig}_{seq:04}",
            "DSC0042.ARW",
            "2025-08-14",
            Some("Sony ILCE-7RM5 / Pro"),
            7,
        );
        assert_eq!(name, "2025-08-14_Sony_ILCE-7RM5_Pro_DSC0042_0007.ARW");

        let unpadded = format_ingest_filename("shoot_{seq}", "IMG_1.jpg", "2025-08-14", None, 12);
        assert_eq!(unpadded, "shoot_12.jpg");
    }

    #[test]
    fn scan_and_execute_ingest_copy_by_date_skip_duplicates_and_apply_preset() {
        let root = std::env::temp_dir().join(format!("rawr_ingest_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let src = root.join("sd_card");
        let sub = src.join("DCIM");
        let dst = root.join("library");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::create_dir_all(&dst).unwrap();

        let p1 = sub.join("IMG_001.jpg");
        let p2 = sub.join("IMG_002.jpg");
        image::RgbImage::from_pixel(32, 32, image::Rgb([100, 120, 140]))
            .save(&p1)
            .unwrap();
        image::RgbImage::from_pixel(40, 30, image::Rgb([200, 180, 160]))
            .save(&p2)
            .unwrap();

        // Pre-populate destination with a duplicate of IMG_002.jpg (same filename + size).
        let existing_dup_dir = dst.join("existing");
        std::fs::create_dir_all(&existing_dup_dir).unwrap();
        std::fs::copy(&p2, existing_dup_dir.join("IMG_002.jpg")).unwrap();

        let candidates = scan_ingest_candidates(&src, true, Some(&dst));
        assert_eq!(candidates.len(), 2);
        let c1 = candidates
            .iter()
            .find(|c| c.file_name == "IMG_001.jpg")
            .unwrap();
        let c2 = candidates
            .iter()
            .find(|c| c.file_name == "IMG_002.jpg")
            .unwrap();
        assert!(!c1.is_duplicate && c1.selected);
        assert!(c2.is_duplicate && !c2.selected);

        let preset = builtin_presets().into_iter().next().unwrap();
        let options = IngestOptions {
            source_dir: src.clone(),
            dest_dir: dst.clone(),
            mode: IngestMode::Copy,
            organization: FolderOrganization::ByDateYmd,
            include_subfolders: true,
            skip_duplicates: true,
            rename_template: Some("{date}_{orig}_{seq:03}".to_owned()),
            apply_preset: Some(preset.clone()),
            add_keywords: vec!["travel".to_owned(), "Travel".to_owned(), "japan".to_owned()],
            initial_rating: 4,
            initial_flag: PickFlag::Picked,
            target_album_id: None,
        };

        let cancel = AtomicBool::new(false);
        let mut callback_calls = 0usize;
        let report = execute_ingest(&candidates, &options, &cancel, |_| {
            callback_calls += 1;
        });

        assert!(report.finished);
        assert_eq!(report.total, 1);
        assert_eq!(report.completed, 1);
        assert_eq!(report.skipped_duplicates, 1);
        assert!(report.errors.is_empty(), "errors: {:?}", report.errors);
        assert_eq!(report.imported_paths.len(), 1);
        assert!((report.fraction() - 1.0).abs() < 1e-5);
        assert!(callback_calls >= 2);

        let imported = &report.imported_paths[0];
        assert!(imported.is_file());
        // Verify YYYY/YYYY-MM-DD nesting.
        let date_dir = imported.parent().unwrap();
        let year_dir = date_dir.parent().unwrap();
        assert_eq!(
            date_dir.file_name().unwrap().to_string_lossy(),
            c1.capture_date
        );
        assert_eq!(
            year_dir.file_name().unwrap().to_string_lossy(),
            &c1.capture_date[..4]
        );

        // Verify preset, deduplicated keywords, rating, and flag were persisted to sidecar.
        let sidecar = load_sidecar(imported);
        assert_eq!(sidecar.curation.rating, 4);
        assert_eq!(sidecar.curation.flag, PickFlag::Picked);
        assert_eq!(sidecar.curation.keywords, vec!["travel", "japan"]);
        assert_eq!(sidecar.master.contrast, preset.recipe.contrast);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn ingest_copy_and_move_migrate_rawrcomp_sidecar() {
        let root =
            std::env::temp_dir().join(format!("rawr_ingest_comp_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let src = root.join("src");
        let dst_copy = root.join("dst_copy");
        let dst_move = root.join("dst_move");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::create_dir_all(&dst_copy).unwrap();
        std::fs::create_dir_all(&dst_move).unwrap();

        let p = src.join("COMP.jpg");
        image::RgbImage::from_pixel(16, 16, image::Rgb([10, 20, 30]))
            .save(&p)
            .unwrap();
        let src_comp = rawr_core::ComposeDocument::sidecar_path_for(&p);
        std::fs::write(&src_comp, r#"{"compose":true}"#).unwrap();

        let dst1 = dst_copy.join("COMP_COPIED.jpg");
        copy_media_and_sidecars(&p, &dst1).unwrap();
        let copied_comp = rawr_core::ComposeDocument::sidecar_path_for(&dst1);
        assert!(src_comp.is_file());
        assert!(copied_comp.is_file());
        assert_eq!(
            std::fs::read_to_string(&copied_comp).unwrap(),
            r#"{"compose":true}"#
        );

        let dst2 = dst_move.join("COMP_MOVED.jpg");
        move_media_and_sidecars(&p, &dst2).unwrap();
        let moved_comp = rawr_core::ComposeDocument::sidecar_path_for(&dst2);
        assert!(!src_comp.exists());
        assert!(moved_comp.is_file());
        assert_eq!(
            std::fs::read_to_string(&moved_comp).unwrap(),
            r#"{"compose":true}"#
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
