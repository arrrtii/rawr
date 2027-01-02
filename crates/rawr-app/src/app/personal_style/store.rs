//! Safe local persistence and management for multi-genre Personal Style profiles.
//!
//! Enforces RAWr Golden Engineering Standards:
//! - App-owned storage boundary (`data_dir/personal_styles`) with strict ID sanitization.
//! - Crash-safe durable atomic writes via `rawr_platform::atomic_write_bytes`.
//! - Distinct load failure states: unreadable, corrupt, and future-version files are
//!   never collapsed to defaults or silently overwritten; their IDs are blocked until the
//!   user explicitly backs up and quarantines the damaged file via `backup_corrupt_file`.

use super::model::StyleModel;
use super::recipe_map::ProfileControls;
use crate::i18n::tr;
use rawr_platform::{Durability, atomic_write_bytes, backup_corrupt_file};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub(super) const PROFILE_SCHEMA_VERSION: u32 = 1;
pub(super) const PROFILE_EXTENSION: &str = ".rawrstyle.json";
pub(super) const MAX_PROFILE_FILE_BYTES: u64 = 4 * 1024 * 1024;
const MAX_ID_LEN: usize = 64;

/// Photography genre classification for organizing multiple personal editing profiles.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub(super) enum ProfileGenre {
    #[default]
    Portrait,
    Wedding,
    Landscape,
    Street,
    Architecture,
    Documentary,
    Product,
    Monochrome,
    Custom(String),
}

impl ProfileGenre {
    pub(super) const PRESETS: [Self; 8] = [
        Self::Portrait,
        Self::Wedding,
        Self::Landscape,
        Self::Street,
        Self::Architecture,
        Self::Documentary,
        Self::Product,
        Self::Monochrome,
    ];

    pub(super) fn label(&self) -> String {
        match self {
            Self::Portrait => tr("Portrait").to_owned(),
            Self::Wedding => tr("Wedding").to_owned(),
            Self::Landscape => tr("Landscape").to_owned(),
            Self::Street => tr("Street").to_owned(),
            Self::Architecture => tr("Architecture").to_owned(),
            Self::Documentary => tr("Documentary").to_owned(),
            Self::Product => tr("Product").to_owned(),
            Self::Monochrome => tr("Monochrome").to_owned(),
            Self::Custom(name) => {
                let trimmed = name.trim();
                if trimmed.is_empty() {
                    tr("Custom").to_owned()
                } else {
                    trimmed.to_owned()
                }
            }
        }
    }

    pub(super) fn sort_key(&self) -> String {
        self.label().to_ascii_lowercase()
    }
}

/// Complete persisted personal editing style profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct PersonalStyleProfile {
    pub schema_version: u32,
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub genre: ProfileGenre,
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub updated_unix_secs: u64,
    #[serde(default)]
    pub controls: ProfileControls,
    pub model: StyleModel,
}

impl PersonalStyleProfile {
    pub(super) fn validate(&self) -> Result<(), String> {
        if self.schema_version == 0 || self.schema_version > PROFILE_SCHEMA_VERSION {
            return Err(tr_format!(
                "Unsupported profile schema version {0} (max supported: {1}).",
                self.schema_version,
                PROFILE_SCHEMA_VERSION
            ));
        }
        validate_profile_id(&self.id)?;
        if self.name.trim().is_empty() {
            return Err(tr("Profile name cannot be empty.").to_owned());
        }
        self.model.validate()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct CorruptProfileNotice {
    pub path: PathBuf,
    pub file_name: String,
    pub reason: String,
    pub can_quarantine: bool,
}

#[derive(Debug, Default)]
pub(super) struct StoreLoadReport {
    pub profiles: Vec<PersonalStyleProfile>,
    pub warnings: Vec<CorruptProfileNotice>,
    /// File stems of unreadable/corrupt/unsupported files so new saves never clobber them.
    pub blocked_ids: HashSet<String>,
}

pub(super) fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Rejects unsafe profile IDs (path traversal, separators, control chars, Windows device names).
pub(super) fn validate_profile_id(id: &str) -> Result<(), String> {
    if id.is_empty() || id.len() > MAX_ID_LEN {
        return Err(tr("Profile ID has an invalid length.").to_owned());
    }
    if id.starts_with('.') || id.ends_with('.') || id.contains("..") {
        return Err(tr("Profile ID contains disallowed path characters.").to_owned());
    }
    if !id
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
    {
        return Err(
            tr("Profile ID must use lowercase ASCII letters, digits, '-' or '_'.").to_owned(),
        );
    }
    if is_windows_reserved_stem(id) {
        return Err(tr("Profile ID uses a reserved OS filename.").to_owned());
    }
    Ok(())
}

fn is_windows_reserved_stem(stem: &str) -> bool {
    let upper = stem.to_ascii_uppercase();
    let base = upper.split('.').next().unwrap_or(&upper);
    matches!(
        base,
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

fn slugify_id(name: &str) -> String {
    let mut slug = String::with_capacity(name.len().min(48));
    let mut prev_sep = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if !slug.is_empty() && !prev_sep {
            slug.push('_');
            prev_sep = true;
        }
        if slug.len() >= 48 {
            break;
        }
    }
    let trimmed = slug.trim_matches(|c| c == '_' || c == '-');
    if trimmed.is_empty() || is_windows_reserved_stem(trimmed) {
        "style_profile".to_owned()
    } else {
        trimmed.to_owned()
    }
}

pub(super) fn generate_unique_id(
    name: &str,
    existing: &[PersonalStyleProfile],
    blocked: &HashSet<String>,
) -> String {
    let base = slugify_id(name);
    let taken = |cand: &str| {
        blocked.contains(cand) || existing.iter().any(|p| p.id.eq_ignore_ascii_case(cand))
    };
    if !taken(&base) && validate_profile_id(&base).is_ok() {
        return base;
    }
    for suffix in 2usize..10_000 {
        let candidate = format!("{base}_{suffix}");
        if !taken(&candidate) && validate_profile_id(&candidate).is_ok() {
            return candidate;
        }
    }
    format!("style_{}", now_unix_secs())
}

fn profile_path(dir: &Path, id: &str) -> Result<PathBuf, String> {
    validate_profile_id(id)?;
    let filename = format!("{id}{PROFILE_EXTENSION}");
    let path = dir.join(&filename);
    if path.parent() != Some(dir) {
        return Err(tr("Refused profile path outside storage directory.").to_owned());
    }
    Ok(path)
}

fn file_stem_for_profile(file_name: &str) -> Option<&str> {
    let lower = file_name.to_ascii_lowercase();
    if lower.starts_with('.') || !lower.ends_with(PROFILE_EXTENSION) {
        return None;
    }
    let stem_len = file_name.len().saturating_sub(PROFILE_EXTENSION.len());
    Some(&file_name[..stem_len])
}

/// Loads all saved profiles from `dir`, preserving damaged/unsupported files untouched and
/// reporting each failure distinctly.
#[cfg(test)]
pub(super) fn load_all(dir: &Path) -> StoreLoadReport {
    load_until(dir, || false)
}

pub(super) fn load_until(dir: &Path, cancelled: impl Fn() -> bool) -> StoreLoadReport {
    let mut report = StoreLoadReport::default();
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return report,
        Err(err) => {
            report.warnings.push(CorruptProfileNotice {
                path: dir.to_path_buf(),
                file_name: dir
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
                reason: tr_format!("Could not read profiles folder: {0}", err),
                can_quarantine: false,
            });
            return report;
        }
    };

    let mut seen_ids = HashSet::new();
    for entry in entries {
        if cancelled() {
            break;
        }
        let entry = match entry {
            Ok(e) => e,
            Err(err) => {
                tracing::warn!(%err, "Failed reading personal_styles directory entry");
                continue;
            }
        };
        let path = entry.path();
        let file_name = entry.file_name().to_string_lossy().into_owned();
        let Some(stem) = file_stem_for_profile(&file_name) else {
            continue;
        };
        let stem_lower = stem.to_ascii_lowercase();

        match load_single_profile(&path, stem) {
            Ok(mut profile) => {
                profile.controls.sanitize();
                let id_key = profile.id.to_ascii_lowercase();
                if seen_ids.insert(id_key) {
                    report.profiles.push(profile);
                } else {
                    let can_quarantine =
                        fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_file());
                    report.blocked_ids.insert(stem_lower);
                    report.warnings.push(CorruptProfileNotice {
                        path,
                        file_name,
                        reason: tr("Duplicate profile ID on disk; original file preserved.")
                            .to_owned(),
                        can_quarantine,
                    });
                }
            }
            Err(reason) => {
                tracing::warn!(path = %path.display(), %reason, "Skipped unreadable personal style profile");
                let can_quarantine =
                    fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_file());
                report.blocked_ids.insert(stem_lower);
                report.warnings.push(CorruptProfileNotice {
                    path,
                    file_name,
                    reason,
                    can_quarantine,
                });
            }
        }
    }

    report.profiles.sort_by(|a, b| {
        a.genre
            .sort_key()
            .cmp(&b.genre.sort_key())
            .then_with(|| {
                a.name
                    .to_ascii_lowercase()
                    .cmp(&b.name.to_ascii_lowercase())
            })
            .then_with(|| a.id.cmp(&b.id))
    });
    report
}

fn load_single_profile(path: &Path, expected_stem: &str) -> Result<PersonalStyleProfile, String> {
    let meta = fs::symlink_metadata(path)
        .map_err(|e| tr_format!("Could not inspect profile file: {0}", e))?;
    if !meta.file_type().is_file() {
        return Err(tr("Refused non-regular profile entry (directory or symlink).").to_owned());
    }
    if meta.len() > MAX_PROFILE_FILE_BYTES {
        return Err(tr_format!(
            "Profile file exceeds maximum safe size ({0} bytes).",
            MAX_PROFILE_FILE_BYTES
        ));
    }
    let text =
        fs::read_to_string(path).map_err(|e| tr_format!("Could not read profile file: {0}", e))?;

    // Check schema_version upfront so future versions produce a clear UnsupportedVersion message
    // even if new/changed fields would otherwise trigger a generic serde parse error.
    let raw_val: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| tr_format!("Malformed profile JSON: {0}", e))?;
    if let Some(ver) = raw_val.get("schema_version").and_then(|v| v.as_u64())
        && (ver == 0 || ver > u64::from(PROFILE_SCHEMA_VERSION))
    {
        return Err(tr_format!(
            "Unsupported profile schema version {0} (max supported: {1}).",
            ver,
            PROFILE_SCHEMA_VERSION
        ));
    }

    let profile: PersonalStyleProfile = serde_json::from_value(raw_val)
        .map_err(|e| tr_format!("Invalid profile structure: {0}", e))?;
    profile.validate()?;
    if !profile.id.eq_ignore_ascii_case(expected_stem) {
        return Err(tr_format!(
            "Profile ID \"{0}\" does not match filename stem \"{1}\".",
            profile.id,
            expected_stem
        ));
    }
    Ok(profile)
}

/// Durably saves `profile` inside `dir` using atomic temp-file replacement.
/// Refuses to overwrite any file stem currently marked corrupt/unsupported in `blocked`.
pub(super) fn save_profile(
    dir: &Path,
    profile: &PersonalStyleProfile,
    blocked: &HashSet<String>,
) -> Result<PathBuf, String> {
    let mut normalized = profile.clone();
    normalized.schema_version = PROFILE_SCHEMA_VERSION;
    normalized.name = normalized.name.trim().to_owned();
    normalized.controls.sanitize();
    normalized.validate()?;

    if blocked.contains(&normalized.id.to_ascii_lowercase()) {
        return Err(tr(
            "Refusing to overwrite an unreadable or unsupported profile file with the same ID.",
        )
        .to_owned());
    }

    let path = profile_path(dir, &normalized.id)?;
    let bytes = serde_json::to_vec_pretty(&normalized)
        .map_err(|e| tr_format!("Could not serialize profile: {0}", e))?;
    atomic_write_bytes(&path, &bytes, Durability::Durable)
        .map_err(|e| tr_format!("Could not save profile to disk: {0}", e))?;
    Ok(path)
}

/// Deletes a validated profile file inside `dir`.
pub(super) fn delete_profile(dir: &Path, id: &str) -> Result<bool, String> {
    let path = profile_path(dir, id)?;
    match fs::symlink_metadata(&path) {
        Ok(meta) if meta.file_type().is_file() => {
            fs::remove_file(&path)
                .map_err(|e| tr_format!("Could not delete profile file: {0}", e))?;
            Ok(true)
        }
        Ok(_) => Err(tr("Refused to remove non-regular profile entry.").to_owned()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(tr_format!("Could not access profile file: {0}", err)),
    }
}

/// Explicitly backs up a corrupt/unsupported profile file inside `dir` to a durable
/// `.corrupt.<ts>.<pid>.<seq>.bak` copy BEFORE removing the damaged active file.
pub(super) fn quarantine_corrupt_file(
    dir: &Path,
    target: &Path,
) -> Result<Option<PathBuf>, String> {
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| tr("Invalid corrupt profile filename.").to_owned())?;
    if file_stem_for_profile(file_name).is_none() {
        return Err(tr("Refused to quarantine a non-profile file.").to_owned());
    }
    if target.parent() != Some(dir)
        || target
            .components()
            .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(tr("Refused to quarantine a file outside the profiles directory.").to_owned());
    }

    let backup = backup_corrupt_file(target)
        .map_err(|e| tr_format!("Could not create durable backup before quarantine: {0}", e))?;
    if backup.is_some() {
        fs::remove_file(target).map_err(|e| {
            tr_format!(
                "Backed up corrupt file, but could not remove original: {0}",
                e
            )
        })?;
    }
    Ok(backup)
}
