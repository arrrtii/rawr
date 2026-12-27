//! Single authoritative sidecar ownership resolver shared across sidecar loading,
//! saving, relocation source collection, destination directory validation, and ingest planning.
//!
//! Enforces consistent ownership semantics across Windows, macOS, and Linux:
//! - Standard RAW+JPEG pairs (`IMG_0001.CR3` + `IMG_0001.JPG`) with no sidecars or
//!   independent full-filename sidecars (`IMG_0001.CR3.rawr.json`) coexist and relocate cleanly.
//! - New sidecars created when same-stem siblings coexist automatically use disambiguated
//!   full-filename paths (`<file>.<ext>.rawr.json` / `<file>.<ext>.xmp`).
//! - Pre-existing ambiguous stem-only documents shared by multiple same-stem siblings or
//!   duplicate case variants are never silently overwritten, adopted, or stolen from a sibling.
//! - Cross-filename aliasing (`A.jpg` + `A.jpg.png`) and case-only media collisions (`A.jpg`
//!   + `a.JPG` on Linux) are detected across both batch entries and existing directory neighbors.

use crate::sidecar::inspect_existing_rawr_json;
use rawr_core::ComposeDocument;
use rawr_decode::is_supported_media;
use rawr_platform::{default_sidecar_path, full_filename_sidecar_path};
use std::collections::{HashMap, HashSet};
use std::io;
use std::path::{Path, PathBuf};

pub(crate) const SIDECAR_EXTS: [&str; 3] = ["xmp", "rawr.json", "rawrcomp"];

/// Platform-normalized filesystem key for media paths (case-folded on Windows/macOS,
/// case-sensitive on Linux, forward-slash normalized).
pub(crate) fn normalized_move_key(path: &Path) -> String {
    let s = path.to_string_lossy().replace('\\', "/");
    if cfg!(any(target_os = "windows", target_os = "macos")) {
        s.to_ascii_lowercase()
    } else {
        s
    }
}

/// Sidecar identity key folding ASCII in the basename (matching case-aware sidecar lookup
/// across all platforms) while preserving distinct case-sensitive parent directories on Linux.
pub(crate) fn sidecar_key(path: &Path) -> String {
    let mut key = normalized_move_key(path);
    let offset = key.rfind('/').map_or(0, |i| i + 1);
    key[offset..].make_ascii_lowercase();
    key
}

pub(crate) fn basename_lower(path: &Path) -> Option<String> {
    path.file_name()
        .map(|n| n.to_string_lossy().to_ascii_lowercase())
}

pub(crate) fn stem_lower(path: &Path) -> Option<String> {
    path.file_stem()
        .map(|s| s.to_string_lossy().to_ascii_lowercase())
}

fn sidecar_extension_of(name_lower: &str) -> Option<&'static str> {
    SIDECAR_EXTS.into_iter().find(|&ext| {
        name_lower.len() > ext.len() + 1
            && name_lower.ends_with(ext)
            && name_lower.as_bytes()[name_lower.len() - ext.len() - 1] == b'.'
    })
}

pub(crate) fn cross_name_or_case_collides(
    a_full_lower: &str,
    a_stem_lower: &str,
    b_full_lower: &str,
    b_stem_lower: &str,
) -> bool {
    a_full_lower == b_full_lower || a_full_lower == b_stem_lower || b_full_lower == a_stem_lower
}

/// Snapshot of existing supported media files and sidecar files in a single directory.
#[derive(Debug, Clone, Default)]
pub(crate) struct DirectorySnapshot {
    pub(crate) media_files: Vec<PathBuf>,
    pub(crate) sidecar_files: Vec<PathBuf>,
}

impl DirectorySnapshot {
    /// Strictly enumerates `dir`, returning an empty snapshot only if `dir` does not exist.
    pub(crate) fn scan(dir: &Path) -> io::Result<Self> {
        let rd = match std::fs::read_dir(dir) {
            Ok(rd) => rd,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(err) => return Err(err),
        };
        let mut media_files = Vec::new();
        let mut sidecar_files = Vec::new();
        for entry_res in rd {
            let entry = entry_res?;
            let path = entry.path();
            let Some(name_lower) = basename_lower(&path) else {
                continue;
            };
            if sidecar_extension_of(&name_lower).is_some() {
                sidecar_files.push(path);
                continue;
            }
            if is_supported_media(&path) {
                let ft = entry.file_type()?;
                let is_media_file = ft.is_file()
                    || (ft.is_symlink() && std::fs::metadata(&path).is_ok_and(|m| m.is_file()));
                if is_media_file {
                    media_files.push(path);
                }
            }
        }
        media_files.sort();
        sidecar_files.sort();
        Ok(Self {
            media_files,
            sidecar_files,
        })
    }

    /// Returns a colliding case-distinct sibling in `self.media_files` when two or more
    /// distinct filenames share `media_path`'s ASCII case-folded basename (e.g. `A.jpg` and
    /// `a.JPG` on Linux or case-sensitive APFS/NTFS).
    ///
    /// Because RAWr resolves sidecars case-insensitively by basename across platforms,
    /// case-distinct sibling media share the exact same full-filename and stem sidecar
    /// namespaces and cannot safely adopt, create, or relocate sidecars independently.
    pub(crate) fn case_only_media_conflict(&self, media_path: &Path) -> Option<&PathBuf> {
        let full_lower = basename_lower(media_path)?;
        let matching: Vec<&PathBuf> = self
            .media_files
            .iter()
            .filter(|other| basename_lower(other).as_deref() == Some(full_lower.as_str()))
            .collect();
        if matching.len() > 1 {
            return matching
                .iter()
                .copied()
                .find(|other| other.file_name() != media_path.file_name())
                .or_else(|| matching.first().copied());
        }
        #[cfg(not(any(target_os = "windows", target_os = "macos")))]
        if let Some(only) = matching.first()
            && only.file_name() != media_path.file_name()
        {
            return Some(*only);
        }
        None
    }

    fn media_matches_for(&self, media_path: &Path) -> (Vec<&PathBuf>, Vec<&PathBuf>) {
        let self_key = normalized_move_key(media_path);
        let Some(full_lower) = basename_lower(media_path) else {
            return (Vec::new(), Vec::new());
        };
        let Some(stem_l) = stem_lower(media_path) else {
            return (Vec::new(), Vec::new());
        };

        let mut same_stem_siblings = Vec::new();
        let mut cross_name_siblings = Vec::new();
        for other in &self.media_files {
            if normalized_move_key(other) == self_key {
                continue;
            }
            let (Some(o_full), Some(o_stem)) = (basename_lower(other), stem_lower(other)) else {
                continue;
            };
            if cross_name_or_case_collides(&full_lower, &stem_l, &o_full, &o_stem) {
                cross_name_siblings.push(other);
            } else if o_stem == stem_l {
                same_stem_siblings.push(other);
            }
        }
        (same_stem_siblings, cross_name_siblings)
    }

    /// Finds matching `(full_filename_matches, stem_only_matches)` for `media_path` and `ext`,
    /// excluding any `stem.<ext>` entry that actually matches another sibling media file's
    /// `full_filename.<ext>` (e.g. `A.jpg.rawr.json` belongs to `A.jpg`, never `A.jpg.png`).
    pub(crate) fn find_sidecar_matches(
        &self,
        media_path: &Path,
        ext: &str,
    ) -> (Vec<PathBuf>, Vec<PathBuf>) {
        let self_key = normalized_move_key(media_path);
        let Some(full_lower) = basename_lower(media_path) else {
            return (Vec::new(), Vec::new());
        };
        let Some(stem_l) = stem_lower(media_path) else {
            return (Vec::new(), Vec::new());
        };
        let ext_lower = ext.trim_start_matches('.').to_ascii_lowercase();
        let target_full = format!("{full_lower}.{ext_lower}");
        let target_stem = format!("{stem_l}.{ext_lower}");

        let sibling_owns_stem_as_full = self.media_files.iter().any(|other| {
            normalized_move_key(other) != self_key
                && basename_lower(other).as_deref() == Some(stem_l.as_str())
        });

        let mut full_matches = Vec::new();
        let mut stem_matches = Vec::new();
        for sc in &self.sidecar_files {
            let Some(name_lower) = basename_lower(sc) else {
                continue;
            };
            if name_lower == target_full {
                full_matches.push(sc.clone());
            } else if !sibling_owns_stem_as_full && name_lower == target_stem {
                stem_matches.push(sc.clone());
            }
        }
        (full_matches, stem_matches)
    }
}

/// Result of resolving sidecar ownership for a single media file on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SidecarResolution {
    /// An unambiguously owned sidecar file already exists on disk.
    Existing(PathBuf),
    /// No owned sidecar exists yet; `preferred_write` is the conflict-free destination path
    /// (automatically full-filename when same-stem or cross-name siblings coexist).
    Missing { preferred_write: PathBuf },
    /// Sidecar ownership is ambiguous (duplicate case variants, dual JSON spellings, or a
    /// stem-only document shared across multiple same-stem media siblings).
    Ambiguous(String),
}

pub(crate) fn preferred_new_sidecar_path(
    media_path: &Path,
    ext: &str,
    has_siblings: bool,
) -> PathBuf {
    if ext.eq_ignore_ascii_case("rawrcomp") {
        ComposeDocument::sidecar_path_for(media_path)
    } else if has_siblings {
        full_filename_sidecar_path(media_path, ext)
    } else {
        default_sidecar_path(media_path, ext)
    }
}

/// Authoritative ownership resolution for loading or saving a single photo's sidecar.
pub(crate) fn resolve_sidecar_ownership(
    media_path: &Path,
    ext: &str,
) -> io::Result<SidecarResolution> {
    let parent = media_path.parent().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("media path missing parent: {}", media_path.display()),
        )
    })?;
    let snap = DirectorySnapshot::scan(parent)?;
    Ok(resolve_sidecar_in_snapshot(media_path, ext, &snap))
}

pub(crate) fn resolve_sidecar_in_snapshot(
    media_path: &Path,
    ext: &str,
    snap: &DirectorySnapshot,
) -> SidecarResolution {
    let ext_lower = ext.trim_start_matches('.').to_ascii_lowercase();
    if let Some(conflict) = snap.case_only_media_conflict(media_path) {
        return SidecarResolution::Ambiguous(format!(
            "Ambiguous '{ext_lower}' sidecar ownership: case-distinct sibling media '{}' and '{}' share the same case-folded sidecar namespace",
            media_path.display(),
            conflict.display()
        ));
    }
    let (full_matches, stem_matches) = snap.find_sidecar_matches(media_path, &ext_lower);
    let (same_stem_siblings, cross_name_siblings) = snap.media_matches_for(media_path);

    if full_matches.len() > 1 {
        return SidecarResolution::Ambiguous(format!(
            "Ambiguous duplicate '{ext_lower}' sidecars for '{}'",
            media_path.display()
        ));
    }
    if stem_matches.len() > 1 {
        return SidecarResolution::Ambiguous(format!(
            "Ambiguous duplicate stem '{ext_lower}' sidecars for '{}'",
            media_path.display()
        ));
    }

    if let Some(full) = full_matches.into_iter().next() {
        if ext_lower != "xmp" && !stem_matches.is_empty() && same_stem_siblings.is_empty() {
            return SidecarResolution::Ambiguous(format!(
                "Ambiguous '{ext_lower}' sidecars (both stem and full-filename spellings exist) for '{}'",
                media_path.display()
            ));
        }
        return SidecarResolution::Existing(full);
    }

    if let Some(stem) = stem_matches.into_iter().next() {
        if !same_stem_siblings.is_empty() {
            return SidecarResolution::Ambiguous(format!(
                "Shared stem-only '{ext_lower}' sidecar '{}' belongs to multiple same-stem photos alongside '{}'",
                stem.display(),
                media_path.display()
            ));
        }
        return SidecarResolution::Existing(stem);
    }

    let has_siblings = !same_stem_siblings.is_empty() || !cross_name_siblings.is_empty();
    SidecarResolution::Missing {
        preferred_write: preferred_new_sidecar_path(media_path, &ext_lower, has_siblings),
    }
}

/// Owned sidecar collected from a source directory for relocation or ingest copy.
#[derive(Debug, Clone)]
pub(crate) struct OwnedSourceSidecar {
    pub(crate) src_path: PathBuf,
    pub(crate) dst_path: PathBuf,
    pub(crate) is_stem_only: bool,
}

/// Collects all sidecars owned by `src_media` using the shared directory ownership model.
///
/// - Never steals another sibling's full-filename sidecar (e.g. `A.jpg.png` never collects
///   `A.jpg.rawr.json` when `A.jpg` exists in `src_dir`).
/// - Rejects non-regular sidecars, duplicate case variants, and dual JSON/rawrcomp spellings.
/// - Rejects relocating a stem-only sidecar when an unselected same-stem sibling remains in
///   `src_dir` (or when multiple moving photos claim the same stem-only document outside an
///   intact non-AI folder rename).
pub(crate) fn collect_owned_source_sidecars_strict(
    src_media: &Path,
    dst_media: &Path,
    src_snap: &DirectorySnapshot,
    relocating_media_keys: &HashSet<String>,
    allow_intact_folder_shared_non_ai: bool,
) -> Result<Vec<OwnedSourceSidecar>, String> {
    let case_conflict = src_snap.case_only_media_conflict(src_media);
    let (same_stem_siblings, _) = src_snap.media_matches_for(src_media);
    let mut out = Vec::new();
    let mut seen_dst = HashSet::<String>::new();

    for ext in SIDECAR_EXTS {
        let (full_matches, stem_matches) = src_snap.find_sidecar_matches(src_media, ext);
        if let Some(conflict) = case_conflict
            && (!full_matches.is_empty() || !stem_matches.is_empty())
        {
            return Err(format!(
                "Ambiguous '{ext}' sidecar ownership between case-distinct sibling media '{}' and '{}'",
                src_media.display(),
                conflict.display()
            ));
        }
        if full_matches.len() > 1 || stem_matches.len() > 1 {
            return Err(format!(
                "Ambiguous duplicate '{ext}' sidecars for '{}'",
                src_media.display()
            ));
        }
        if ext != "xmp"
            && !full_matches.is_empty()
            && !stem_matches.is_empty()
            && same_stem_siblings.is_empty()
        {
            return Err(format!(
                "Ambiguous {ext} sidecars for '{}'",
                src_media.display()
            ));
        }

        // Handle full-filename sidecars (exclusively owned by `src_media`).
        for src_sc in full_matches {
            ensure_regular_sidecar(&src_sc)?;
            let dst_sc = full_filename_sidecar_path(dst_media, ext);
            if !seen_dst.insert(sidecar_key(&dst_sc)) {
                return Err(format!(
                    "Multiple source '{ext}' sidecars for '{}' collide at '{}'",
                    src_media.display(),
                    dst_sc.display()
                ));
            }
            out.push(OwnedSourceSidecar {
                src_path: src_sc,
                dst_path: dst_sc,
                is_stem_only: false,
            });
        }

        // Handle stem-only sidecars only when not unambiguously superseded by an independent
        // full-filename sidecar on a same-stem pair.
        for src_sc in stem_matches {
            if !same_stem_siblings.is_empty() {
                let any_unselected = same_stem_siblings
                    .iter()
                    .any(|sib| !relocating_media_keys.contains(&normalized_move_key(sib)));
                if any_unselected {
                    return Err(format!(
                        "Cannot relocate shared stem sidecar '{}' while same-stem sibling remains in folder",
                        src_sc.display()
                    ));
                }
                if !allow_intact_folder_shared_non_ai {
                    return Err(format!(
                        "Ambiguous shared stem sidecar '{}' across multiple relocated same-stem photos",
                        src_sc.display()
                    ));
                }
                ensure_regular_sidecar(&src_sc)?;
                if ext == "rawr.json" {
                    let doc = inspect_existing_rawr_json(&src_sc)
                        .map_err(|e| e.to_string())?
                        .ok_or_else(|| format!("Sidecar disappeared: {}", src_sc.display()))?;
                    let has_ai = doc.ai_enhance.denoise_cache_file.is_some()
                        || doc.ai_enhance.remove_cache_file.is_some()
                        || doc.ai_enhance.super_res_cache_file.is_some()
                        || doc.ai_enhance.denoise_enabled
                        || doc.ai_enhance.remove_enabled
                        || doc.ai_enhance.super_res_enabled;
                    if has_ai {
                        return Err(format!(
                            "Cannot rename folder: shared stem sidecar '{}' has ambiguous AI cache ownership across same-stem photos",
                            src_sc.display()
                        ));
                    }
                }
                // Intact folder rename moves the directory atomically without rewriting non-AI
                // shared stem sidecars; do not emit duplicate migration entries per sibling.
                continue;
            }

            ensure_regular_sidecar(&src_sc)?;
            let dst_sc = if ext == "rawrcomp" {
                ComposeDocument::sidecar_path_for(dst_media)
            } else {
                default_sidecar_path(dst_media, ext)
            };
            if !seen_dst.insert(sidecar_key(&dst_sc)) {
                return Err(format!(
                    "Multiple source '{ext}' sidecars for '{}' collide at '{}'",
                    src_media.display(),
                    dst_sc.display()
                ));
            }
            out.push(OwnedSourceSidecar {
                src_path: src_sc,
                dst_path: dst_sc,
                is_stem_only: ext != "rawrcomp",
            });
        }
    }
    Ok(out)
}

fn ensure_regular_sidecar(path: &Path) -> Result<(), String> {
    let meta = std::fs::symlink_metadata(path)
        .map_err(|e| format!("Failed to inspect sidecar '{}': {e}", path.display()))?;
    if !meta.file_type().is_file() {
        return Err(format!(
            "Refusing to relocate non-regular sidecar '{}'",
            path.display()
        ));
    }
    Ok(())
}

/// Planned incoming media file and its destination sidecars for final directory validation.
#[derive(Debug, Clone)]
pub(crate) struct IncomingMediaPlan {
    pub(crate) dst_media: PathBuf,
    pub(crate) sidecars: Vec<PlannedSidecarDest>,
}

#[derive(Debug, Clone)]
pub(crate) struct PlannedSidecarDest {
    pub(crate) dst_path: PathBuf,
    pub(crate) is_stem_only: bool,
}

/// Validates the complete post-relocation membership of a single destination directory
/// (existing neighbors minus vacated files plus incoming media & sidecars).
pub(crate) fn validate_final_directory_state(
    dst_dir: &Path,
    existing_snap: &DirectorySnapshot,
    vacated_media_keys: &HashSet<String>,
    vacated_sidecar_keys: &HashSet<String>,
    incoming: &[IncomingMediaPlan],
    allow_existing_shared_stem_in_folder_rename: bool,
) -> Result<(), String> {
    // 1. Assemble surviving media = existing (not vacated) + incoming.
    let mut final_media: Vec<(PathBuf, String, String, bool)> = Vec::new();
    let mut seen_exact_media = HashSet::<String>::new();
    for existing in &existing_snap.media_files {
        let key = normalized_move_key(existing);
        if vacated_media_keys.contains(&key) {
            continue;
        }
        if let (Some(full_l), Some(stem_l)) = (basename_lower(existing), stem_lower(existing)) {
            seen_exact_media.insert(key);
            final_media.push((existing.clone(), full_l, stem_l, false));
        }
    }
    for plan in incoming {
        let key = normalized_move_key(&plan.dst_media);
        if !seen_exact_media.insert(key) {
            return Err(format!(
                "Destination file already exists or collides in batch: '{}'",
                plan.dst_media.display()
            ));
        }
        let (Some(full_l), Some(stem_l)) =
            (basename_lower(&plan.dst_media), stem_lower(&plan.dst_media))
        else {
            return Err(format!(
                "Invalid destination filename: '{}'",
                plan.dst_media.display()
            ));
        };
        final_media.push((plan.dst_media.clone(), full_l, stem_l, true));
    }

    // 2. Reject cross-filename aliasing (`A.jpg` + `A.jpg.png`) and ASCII case collisions
    //    (`A.jpg` + `a.JPG` on Linux) across all surviving & incoming media.
    let mut full_names_seen: HashMap<&str, &Path> = HashMap::with_capacity(final_media.len());
    let mut stem_counts: HashMap<&str, usize> = HashMap::with_capacity(final_media.len());
    for (path, full_l, stem_l, _) in &final_media {
        if let Some(prev) = full_names_seen.insert(full_l.as_str(), path.as_path()) {
            return Err(format!(
                "Destination media case-collision between '{}' and '{}'",
                prev.display(),
                path.display()
            ));
        }
        *stem_counts.entry(stem_l.as_str()).or_insert(0) += 1;
    }
    for (path, _, stem_l, _) in &final_media {
        if let Some(aliased) = full_names_seen.get(stem_l.as_str()) {
            return Err(format!(
                "Cross-filename sidecar alias conflict between '{}' and '{}' in '{}'",
                aliased.display(),
                path.display(),
                dst_dir.display()
            ));
        }
    }

    // 3. Assemble surviving existing sidecars (by case-folded basename key) and verify
    //    no incoming sidecar collides with another incoming or surviving sidecar.
    let mut surviving_sidecar_keys = HashMap::<String, PathBuf>::new();
    for sc in &existing_snap.sidecar_files {
        let exact_key = normalized_move_key(sc);
        if vacated_sidecar_keys.contains(&exact_key) {
            continue;
        }
        surviving_sidecar_keys.insert(sidecar_key(sc), sc.clone());
    }

    let mut incoming_sc_keys = HashSet::<String>::new();
    for plan in incoming {
        let incoming_stem_l = stem_lower(&plan.dst_media).unwrap_or_default();
        let incoming_full_l = basename_lower(&plan.dst_media).unwrap_or_default();
        let same_stem_total = stem_counts
            .get(incoming_stem_l.as_str())
            .copied()
            .unwrap_or(0);

        for sc in &plan.sidecars {
            let sc_k = sidecar_key(&sc.dst_path);
            if !incoming_sc_keys.insert(sc_k.clone()) {
                return Err(format!(
                    "Destination sidecar collides in batch: '{}'",
                    sc.dst_path.display()
                ));
            }
            if let Some(existing_sc) = surviving_sidecar_keys.get(&sc_k) {
                return Err(format!(
                    "Destination sidecar already exists on disk: '{}'",
                    existing_sc.display()
                ));
            }
            if sc.is_stem_only && same_stem_total > 1 {
                return Err(format!(
                    "Stem-only sidecar '{}' conflicts with another same-stem photo in '{}'",
                    sc.dst_path.display(),
                    dst_dir.display()
                ));
            }
        }

        // Also check that NO surviving existing sidecar on disk in `dst_dir` would be
        // silently adopted by `plan.dst_media` (neither full-filename nor stem-only!).
        for ext in SIDECAR_EXTS {
            let full_candidate = full_filename_sidecar_path(&plan.dst_media, ext);
            let full_k = sidecar_key(&full_candidate);
            if let Some(existing_sc) = surviving_sidecar_keys.get(&full_k) {
                return Err(format!(
                    "Destination sidecar '{}' already exists for '{}'",
                    existing_sc.display(),
                    plan.dst_media.display()
                ));
            }
            let stem_candidate = default_sidecar_path(&plan.dst_media, ext);
            let stem_k = sidecar_key(&stem_candidate);
            if !allow_existing_shared_stem_in_folder_rename
                && let Some(existing_sc) = surviving_sidecar_keys.get(&stem_k)
            {
                // Allow only if `existing_sc` actually matches `incoming_full_l` (impossible
                // since `full_k` was already checked above) — otherwise incoming media would
                // silently attach to an existing neighbor's or orphaned stem sidecar!
                let _ = &incoming_full_l;
                return Err(format!(
                    "Destination stem sidecar '{}' already exists and conflicts with '{}'",
                    existing_sc.display(),
                    plan.dst_media.display()
                ));
            }
        }
    }

    Ok(())
}
