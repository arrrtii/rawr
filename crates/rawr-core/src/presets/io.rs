use super::Preset;
use super::builtin::builtin_presets;
use super::lrtemplate::{import_lrtemplate_preset, parse_lrtemplate_preset};
use super::xmp::{import_xmp_preset, parse_xmp_preset};
use super::zip_pack::extract_zip_entries;
use crate::catalog_types::CopySyncMask;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

// ── User Preset Persistence ─────────────────────────────────────────────────

/// Converts an arbitrary string into a safe lowercase ASCII slug.
pub(super) fn slugify_ascii(input: &str) -> String {
    let mut slug = String::with_capacity(input.len().min(96));
    let mut prev_sep = false;

    for ch in input.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if ch == '-' || ch == '_' {
            if !slug.is_empty() && !prev_sep {
                slug.push(ch);
                prev_sep = true;
            }
        } else if !slug.is_empty() && !prev_sep {
            slug.push('_');
            prev_sep = true;
        }
        if slug.len() >= 96 {
            break;
        }
    }

    let trimmed = slug.trim_matches(|c| c == '_' || c == '-');
    if trimmed.is_empty() {
        "preset".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Returns a sanitized safe ASCII filename ending in `.rawrpreset.json` for a user preset ID.
pub fn user_preset_filename(id: &str) -> String {
    format!("{}.rawrpreset.json", slugify_ascii(id))
}

/// Saves a user preset as pretty-printed JSON inside `presets_dir` using atomic temp-file write + rename.
pub fn save_user_preset(presets_dir: &Path, preset: &Preset) -> io::Result<PathBuf> {
    fs::create_dir_all(presets_dir)?;

    let mut to_save = preset.clone();
    to_save.built_in = false;

    let json = serde_json::to_string_pretty(&to_save)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let filename = user_preset_filename(&to_save.id);
    let final_path = presets_dir.join(&filename);
    crate::catalog_types::atomic_write_bytes(&final_path, json.as_bytes())?;

    Ok(final_path)
}

fn is_preset_json_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    !lower.starts_with('.') && (lower.ends_with(".rawrpreset.json") || lower.ends_with(".json"))
}

/// Loads all user presets (`*.rawrpreset.json` / `*.json`) from `presets_dir`, sorted by
/// category then name. Unreadable or malformed files are ignored gracefully, and `built_in`
/// is always forced to `false`.
pub fn load_user_presets(presets_dir: &Path) -> Vec<Preset> {
    let Ok(entries) = fs::read_dir(presets_dir) else {
        return Vec::new();
    };

    let mut presets = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() || !is_preset_json_file(&path) {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(mut preset) = serde_json::from_str::<Preset>(&raw) else {
            continue;
        };
        preset.built_in = false;
        presets.push(preset);
    }

    presets.sort_by(|a, b| {
        a.category
            .to_ascii_lowercase()
            .cmp(&b.category.to_ascii_lowercase())
            .then_with(|| a.category.cmp(&b.category))
            .then_with(|| {
                a.name
                    .to_ascii_lowercase()
                    .cmp(&b.name.to_ascii_lowercase())
            })
            .then_with(|| a.name.cmp(&b.name))
            .then_with(|| a.id.cmp(&b.id))
    });

    presets
}

/// Deletes any user preset file in `presets_dir` matching `preset_id`.
/// Returns `Ok(true)` if a matching file was deleted, `Ok(false)` if none was found.
pub fn delete_user_preset(presets_dir: &Path, preset_id: &str) -> io::Result<bool> {
    if !presets_dir.exists() {
        return Ok(false);
    }

    let mut deleted = false;
    for entry in fs::read_dir(presets_dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() || !is_preset_json_file(&path) {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(preset) = serde_json::from_str::<Preset>(&raw) else {
            continue;
        };
        if preset.id == preset_id {
            fs::remove_file(&path)?;
            deleted = true;
        }
    }

    Ok(deleted)
}

/// Returns built-in presets followed by all user presets loaded from `presets_dir`.
pub fn all_presets(presets_dir: &Path) -> Vec<Preset> {
    let mut presets = builtin_presets();
    presets.extend(load_user_presets(presets_dir));
    presets
}

// ── Unified Auto-Detecting Single-File & Recursive Batch Pack Importer ──────

const MAX_PRESET_PACK_WALK_DEPTH: usize = 4;

/// Returns `true` if `path` has a supported preset filename (`.xmp`, `.lrtemplate`,
/// `.rawrpreset.json`, `.json`, or `.zip`) and is not a hidden dotfile.
pub fn is_importable_preset_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if name.starts_with('.') {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".xmp")
        || lower.ends_with(".lrtemplate")
        || lower.ends_with(".rawrpreset.json")
        || lower.ends_with(".json")
        || lower.ends_with(".zip")
}

fn is_zip_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.to_ascii_lowercase().ends_with(".zip"))
}

fn parse_preset_from_bytes(entry_name: &str, data: &[u8]) -> Result<Preset, String> {
    let file_name = entry_name.rsplit('/').next().unwrap_or(entry_name);
    let lower = file_name.to_ascii_lowercase();
    let stem = Path::new(file_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Imported Preset");

    if lower.ends_with(".xmp") {
        let text = String::from_utf8_lossy(data);
        parse_xmp_preset(&text, stem)
    } else if lower.ends_with(".lrtemplate") {
        let text = String::from_utf8_lossy(data);
        parse_lrtemplate_preset(&text, stem, None)
    } else if lower.ends_with(".rawrpreset.json") || lower.ends_with(".json") {
        let mut preset = serde_json::from_slice::<Preset>(data)
            .map_err(|e| format!("Invalid JSON preset '{entry_name}': {e}"))?;
        preset.built_in = false;
        if preset.id.trim().is_empty() {
            let fallback = if !preset.name.trim().is_empty() {
                preset.name.as_str()
            } else {
                stem
            };
            preset.id = format!("user_{}", slugify_ascii(fallback));
        }
        Ok(preset)
    } else {
        Err(format!("Unsupported preset format: '{entry_name}'"))
    }
}

fn is_zip_preset_entry(entry_name: &str) -> bool {
    let mut segments = entry_name.split('/').filter(|s| !s.is_empty());
    let mut last_seg = "";
    for seg in &mut segments {
        if seg.eq_ignore_ascii_case("__MACOSX") || seg.starts_with('.') {
            return false;
        }
        last_seg = seg;
    }
    if last_seg.is_empty() {
        return false;
    }
    let lower = last_seg.to_ascii_lowercase();
    lower.ends_with(".xmp")
        || lower.ends_with(".lrtemplate")
        || lower.ends_with(".rawrpreset.json")
        || lower.ends_with(".json")
}

fn zip_entry_subfolder_category(entry_name: &str) -> Option<String> {
    let segments: Vec<&str> = entry_name.split('/').filter(|s| !s.is_empty()).collect();
    if segments.len() >= 2 {
        let parent = segments[segments.len() - 2].trim();
        if !parent.is_empty() {
            return Some(parent.to_owned());
        }
    }
    None
}

/// Auto-detects the preset format by extension (`.xmp`, `.lrtemplate`, `.rawrpreset.json`, `.json`)
/// and parses the preset file into a non-built-in [`Preset`].
pub fn import_external_preset_file(path: &Path) -> Result<Preset, String> {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return Err(format!("Invalid preset file path: '{}'", path.display()));
    };
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".xmp") {
        import_xmp_preset(path)
    } else if lower.ends_with(".lrtemplate") {
        import_lrtemplate_preset(path)
    } else if lower.ends_with(".rawrpreset.json") || lower.ends_with(".json") {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read JSON preset '{}': {e}", path.display()))?;
        let mut preset = serde_json::from_str::<Preset>(&raw)
            .map_err(|e| format!("Invalid JSON preset '{}': {e}", path.display()))?;
        preset.built_in = false;
        if preset.id.trim().is_empty() {
            let fallback = if !preset.name.trim().is_empty() {
                preset.name.as_str()
            } else {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("imported")
            };
            preset.id = format!("user_{}", slugify_ascii(fallback));
        }
        Ok(preset)
    } else {
        Err(format!(
            "Unsupported preset file format: '{}'",
            path.display()
        ))
    }
}

/// Summary report returned by [`import_presets_from_paths`].
#[derive(Debug, Clone, Default)]
pub struct BatchPresetImportReport {
    pub imported: Vec<Preset>,
    pub imported_adaptive: Vec<crate::UserAdaptivePreset>,
    pub failed: Vec<(PathBuf, String)>,
}

/// Imports presets from any combination of files, `.zip` preset packs, and/or directories
/// (recursing up to depth 4, skipping hidden directories/files and `__MACOSX/`), preserving
/// subfolder names as categories for presets with generic categories, preventing ID collisions,
/// and saving each preset into `presets_dir`.
pub fn import_presets_from_paths(paths: &[PathBuf], presets_dir: &Path) -> BatchPresetImportReport {
    let mut report = BatchPresetImportReport::default();
    let mut discovered: Vec<(PathBuf, Option<String>)> = Vec::new();

    for path in paths {
        if path.is_dir() {
            collect_preset_files_from_dir(path, 0, &mut discovered, &mut report.failed);
        } else if path.is_file() {
            discovered.push((path.clone(), None));
        } else {
            report.failed.push((
                path.clone(),
                format!("Preset path does not exist: '{}'", path.display()),
            ));
        }
    }

    let mut existing_categories: HashMap<String, String> = load_user_presets(presets_dir)
        .into_iter()
        .map(|p| (slugify_ascii(&p.id), p.category.to_ascii_lowercase()))
        .collect();
    let mut batch_used: HashSet<String> = HashSet::new();

    for (file_path, subdir_category) in discovered {
        if is_zip_file(&file_path) {
            let zip_bytes = match fs::read(&file_path) {
                Ok(b) => b,
                Err(err) => {
                    report.failed.push((
                        file_path.clone(),
                        format!(
                            "Failed to read ZIP preset pack '{}': {err}",
                            file_path.display()
                        ),
                    ));
                    continue;
                }
            };
            let mut entries = match extract_zip_entries(&zip_bytes) {
                Ok(e) => e,
                Err(err) => {
                    report.failed.push((file_path, err));
                    continue;
                }
            };
            entries.sort_by(|a, b| {
                a.0.to_ascii_lowercase()
                    .cmp(&b.0.to_ascii_lowercase())
                    .then_with(|| a.0.cmp(&b.0))
            });

            for (entry_name, entry_bytes) in entries {
                if !is_zip_preset_entry(&entry_name) {
                    continue;
                }
                let virtual_path =
                    PathBuf::from(format!("{}::{}", file_path.display(), entry_name));
                let entry_cat =
                    zip_entry_subfolder_category(&entry_name).or_else(|| subdir_category.clone());
                match parse_preset_from_bytes(&entry_name, &entry_bytes) {
                    Ok(preset) => finalize_and_save_imported_preset(
                        preset,
                        virtual_path,
                        entry_cat,
                        presets_dir,
                        &mut existing_categories,
                        &mut batch_used,
                        &mut report,
                    ),
                    Err(err) => report.failed.push((virtual_path, err)),
                }
            }
            continue;
        }

        match import_external_preset_file(&file_path) {
            Ok(preset) => finalize_and_save_imported_preset(
                preset,
                file_path,
                subdir_category,
                presets_dir,
                &mut existing_categories,
                &mut batch_used,
                &mut report,
            ),
            Err(err) => report.failed.push((file_path, err)),
        }
    }

    report
}

fn finalize_and_save_imported_preset(
    mut preset: Preset,
    source_path: PathBuf,
    subdir_category: Option<String>,
    presets_dir: &Path,
    existing_categories: &mut HashMap<String, String>,
    batch_used: &mut HashSet<String>,
    report: &mut BatchPresetImportReport,
) {
    preset.built_in = false;

    if let Some(folder_cat) = subdir_category
        && (preset.category.trim().is_empty()
            || preset.category == "Imported XMP"
            || preset.category == "Imported Template")
    {
        preset.category = folder_cat;
    }

    disambiguate_preset_id(&mut preset, existing_categories, batch_used);

    // If the imported .xmp preset contains semantic AI masks (e.g. external Adaptive: Portrait presets),
    // also register it directly into Adaptive: Portrait (`adaptive_presets.json`).
    let adaptive_saved = if let Some(adaptive) = crate::UserAdaptivePreset::from_recipe_masks(
        preset.name.clone(),
        preset.category.clone(),
        &preset.recipe.masks,
    ) {
        let mut list = crate::load_user_adaptive_presets(presets_dir);
        list.retain(|p| p.id != adaptive.id);
        list.push(adaptive.clone());
        match crate::save_user_adaptive_presets(presets_dir, &list) {
            Ok(()) => {
                report.imported_adaptive.push(adaptive);
                true
            }
            Err(err) => {
                report.failed.push((
                    source_path.clone(),
                    format!("Failed to save adaptive preset '{}': {err}", preset.name),
                ));
                false
            }
        }
    } else {
        false
    };

    // If the preset is purely adaptive AI masks (no global develop changes), don't duplicate it
    // as a no-op global look preset.
    let mut non_mask_only = preset.mask;
    non_mask_only.masks = false;
    if adaptive_saved && non_mask_only == CopySyncMask::all_disabled() {
        return;
    }

    match save_user_preset(presets_dir, &preset) {
        Ok(_) => {
            let slug = slugify_ascii(&preset.id);
            batch_used.insert(slug.clone());
            existing_categories.insert(slug, preset.category.to_ascii_lowercase());
            report.imported.push(preset);
        }
        Err(err) => {
            report.failed.push((
                source_path,
                format!("Failed to save imported preset '{}': {err}", preset.name),
            ));
        }
    }
}

fn collect_preset_files_from_dir(
    dir: &Path,
    depth: usize,
    out: &mut Vec<(PathBuf, Option<String>)>,
    failed: &mut Vec<(PathBuf, String)>,
) {
    let entries = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(err) => {
            failed.push((
                dir.to_path_buf(),
                format!("Failed to read directory '{}': {err}", dir.display()),
            ));
            return;
        }
    };

    let mut child_paths: Vec<PathBuf> = Vec::new();
    for entry in entries {
        match entry {
            Ok(e) => child_paths.push(e.path()),
            Err(err) => failed.push((
                dir.to_path_buf(),
                format!(
                    "Failed to read directory entry in '{}': {err}",
                    dir.display()
                ),
            )),
        }
    }

    child_paths.sort_by(|a, b| {
        let a_key = a.to_string_lossy().to_ascii_lowercase();
        let b_key = b.to_string_lossy().to_ascii_lowercase();
        a_key.cmp(&b_key).then_with(|| a.cmp(b))
    });

    for path in child_paths {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        if path.is_dir() {
            if depth < MAX_PRESET_PACK_WALK_DEPTH {
                collect_preset_files_from_dir(&path, depth + 1, out, failed);
            }
        } else if path.is_file() && is_importable_preset_file(&path) {
            let subdir_category = if depth >= 1 {
                path.parent()
                    .and_then(|p| p.file_name())
                    .and_then(|n| n.to_str())
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
            } else {
                None
            };
            out.push((path, subdir_category));
        }
    }
}

fn disambiguate_preset_id(
    preset: &mut Preset,
    existing_categories: &HashMap<String, String>,
    batch_used: &HashSet<String>,
) {
    let base_slug = slugify_ascii(&preset.id);
    let preset_cat_lower = preset.category.to_ascii_lowercase();

    let collides = batch_used.contains(&base_slug)
        || existing_categories
            .get(&base_slug)
            .is_some_and(|existing_cat| existing_cat != &preset_cat_lower);

    if !collides {
        return;
    }

    let cat_slug = slugify_ascii(&preset.category);
    let cat_candidate = format!("{}_{}", preset.id, cat_slug);
    let cat_candidate_slug = slugify_ascii(&cat_candidate);

    if cat_candidate_slug != base_slug
        && !batch_used.contains(&cat_candidate_slug)
        && !existing_categories.contains_key(&cat_candidate_slug)
    {
        preset.id = cat_candidate;
        return;
    }

    let mut suffix = 2usize;
    loop {
        let candidate = format!("{}_{}", preset.id, suffix);
        let candidate_slug = slugify_ascii(&candidate);
        if !batch_used.contains(&candidate_slug)
            && !existing_categories.contains_key(&candidate_slug)
        {
            preset.id = candidate;
            return;
        }
        suffix += 1;
    }
}
