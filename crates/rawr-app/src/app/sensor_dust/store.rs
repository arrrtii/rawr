//! Crash-safe local persistence and background loading for camera-specific
//! sensor defect maps (`data_dir/sensor_dust/*.rawrdust.json`).
//!
//! Enforces RAWr Golden Standards:
//! - App-owned storage boundary with strict ID validation.
//! - Atomic durable writes via `rawr_platform::atomic_write_bytes`.
//! - Unreadable, corrupt, and unsupported-version files are preserved untouched
//!   and blocked from overwrite until explicitly quarantined via `backup_corrupt_file`.

use super::super::types::ActiveWorkerGuard;
use super::model::{DEFECT_MAP_SCHEMA_VERSION, SensorDefectMap};
use crate::i18n::tr;
use egui::Context;
use rawr_platform::{Durability, atomic_write_bytes, backup_corrupt_file};
use std::collections::HashSet;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{SystemTime, UNIX_EPOCH};

pub(super) const MAP_EXTENSION: &str = ".rawrdust.json";
pub(super) const MAX_MAP_FILE_BYTES: u64 = 4 * 1024 * 1024;
const MAX_ID_LEN: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct CorruptMapNotice {
    pub path: PathBuf,
    pub file_name: String,
    pub reason: String,
    pub can_quarantine: bool,
}

#[derive(Debug, Default)]
pub(super) struct StoreLoadReport {
    pub maps: Vec<SensorDefectMap>,
    pub warnings: Vec<CorruptMapNotice>,
    pub blocked_ids: HashSet<String>,
}

/// Active background load handle for reading saved camera maps off the UI thread.
pub(super) struct MapLoad {
    pub dir: PathBuf,
    stop: Arc<AtomicBool>,
    pub rx: mpsc::Receiver<StoreLoadReport>,
}

impl Drop for MapLoad {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
    }
}

pub(super) fn spawn_map_load(
    dir: &Path,
    ctx: &Context,
    workers: &Arc<AtomicUsize>,
) -> Result<MapLoad, String> {
    let (tx, rx) = mpsc::sync_channel(1);
    let stop = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&stop);
    let path = dir.to_path_buf();
    let ctx_bg = ctx.clone();
    let guard = ActiveWorkerGuard::acquire(workers);

    std::thread::Builder::new()
        .name("rawr-sensor-dust-maps".to_owned())
        .spawn(move || {
            let _guard = guard;
            let report = load_until(&path, || flag.load(Ordering::Acquire));
            if !flag.load(Ordering::Acquire) && tx.send(report).is_ok() {
                ctx_bg.request_repaint();
            }
        })
        .map_err(|e| tr_format!("Could not start sensor map loader thread: {0}", e))?;

    Ok(MapLoad {
        dir: dir.to_path_buf(),
        stop,
        rx,
    })
}

pub(super) fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Rejects unsafe map IDs (path traversal, separators, control chars, Windows device names).
pub(super) fn validate_map_id(id: &str) -> Result<(), String> {
    if id.is_empty() || id.len() > MAX_ID_LEN {
        return Err(tr("Sensor map ID has an invalid length.").to_owned());
    }
    if id.starts_with('.') || id.ends_with('.') || id.contains("..") {
        return Err(tr("Sensor map ID contains disallowed path characters.").to_owned());
    }
    if !id
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
    {
        return Err(
            tr("Sensor map ID must use lowercase ASCII letters, digits, '-' or '_'.").to_owned(),
        );
    }
    if is_windows_reserved_stem(id) {
        return Err(tr("Sensor map ID uses a reserved OS filename.").to_owned());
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
        "sensor_map".to_owned()
    } else {
        trimmed.to_owned()
    }
}

pub(super) fn generate_unique_id(
    name: &str,
    existing: &[SensorDefectMap],
    blocked: &HashSet<String>,
) -> String {
    let base = slugify_id(name);
    let taken = |cand: &str| {
        blocked.contains(cand) || existing.iter().any(|m| m.id.eq_ignore_ascii_case(cand))
    };
    if !taken(&base) && validate_map_id(&base).is_ok() {
        return base;
    }
    for suffix in 2usize..10_000 {
        let candidate = format!("{base}_{suffix}");
        if !taken(&candidate) && validate_map_id(&candidate).is_ok() {
            return candidate;
        }
    }
    format!("sensor_{}", now_unix_secs())
}

fn map_path(dir: &Path, id: &str) -> Result<PathBuf, String> {
    validate_map_id(id)?;
    let filename = format!("{id}{MAP_EXTENSION}");
    let path = dir.join(&filename);
    if path.parent() != Some(dir) {
        return Err(tr("Refused sensor map path outside storage directory.").to_owned());
    }
    Ok(path)
}

fn file_stem_for_map(file_name: &str) -> Option<&str> {
    let lower = file_name.to_ascii_lowercase();
    if lower.starts_with('.') || !lower.ends_with(MAP_EXTENSION) {
        return None;
    }
    let stem_len = file_name.len().saturating_sub(MAP_EXTENSION.len());
    Some(&file_name[..stem_len])
}

#[cfg(test)]
pub(super) fn load_all(dir: &Path) -> StoreLoadReport {
    load_until(dir, || false)
}

/// Loads all saved sensor defect maps from `dir`, preserving damaged/unsupported files
/// untouched and reporting each failure distinctly.
pub(super) fn load_until(dir: &Path, cancelled: impl Fn() -> bool) -> StoreLoadReport {
    let mut report = StoreLoadReport::default();
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return report,
        Err(err) => {
            report.warnings.push(CorruptMapNotice {
                path: dir.to_path_buf(),
                file_name: dir
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
                reason: tr_format!("Could not read sensor maps folder: {0}", err),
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
                tracing::warn!(%err, "Failed reading sensor_dust directory entry");
                continue;
            }
        };
        let path = entry.path();
        let file_name = entry.file_name().to_string_lossy().into_owned();
        let Some(stem) = file_stem_for_map(&file_name) else {
            continue;
        };
        let stem_lower = stem.to_ascii_lowercase();

        match load_single_map(&path, stem) {
            Ok(mut map) => {
                map.sanitize();
                let id_key = map.id.to_ascii_lowercase();
                if seen_ids.insert(id_key) {
                    report.maps.push(map);
                } else {
                    let can_quarantine =
                        fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_file());
                    report.blocked_ids.insert(stem_lower);
                    report.warnings.push(CorruptMapNotice {
                        path,
                        file_name,
                        reason: tr("Duplicate sensor map ID on disk; original file preserved.")
                            .to_owned(),
                        can_quarantine,
                    });
                }
            }
            Err(reason) => {
                tracing::warn!(path = %path.display(), %reason, "Skipped unreadable sensor defect map");
                let can_quarantine =
                    fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_file());
                report.blocked_ids.insert(stem_lower);
                report.warnings.push(CorruptMapNotice {
                    path,
                    file_name,
                    reason,
                    can_quarantine,
                });
            }
        }
    }

    sort_maps(&mut report.maps);
    report
}

pub(super) fn sort_maps(maps: &mut [SensorDefectMap]) {
    maps.sort_by(|a, b| {
        a.sensor
            .camera_label
            .to_ascii_lowercase()
            .cmp(&b.sensor.camera_label.to_ascii_lowercase())
            .then_with(|| {
                a.name
                    .to_ascii_lowercase()
                    .cmp(&b.name.to_ascii_lowercase())
            })
            .then_with(|| b.updated_unix_secs.cmp(&a.updated_unix_secs))
            .then_with(|| a.id.cmp(&b.id))
    });
}

fn load_single_map(path: &Path, expected_stem: &str) -> Result<SensorDefectMap, String> {
    let meta = fs::symlink_metadata(path)
        .map_err(|e| tr_format!("Could not inspect sensor map file: {0}", e))?;
    if !meta.file_type().is_file() {
        return Err(tr("Refused non-regular sensor map entry (directory or symlink).").to_owned());
    }
    if meta.len() > MAX_MAP_FILE_BYTES {
        return Err(tr_format!(
            "Sensor map file exceeds maximum safe size ({0} bytes).",
            MAX_MAP_FILE_BYTES
        ));
    }
    let text = fs::read_to_string(path)
        .map_err(|e| tr_format!("Could not read sensor map file: {0}", e))?;

    let raw_val: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| tr_format!("Malformed sensor map JSON: {0}", e))?;
    if let Some(ver) = raw_val.get("schema_version").and_then(|v| v.as_u64())
        && (ver == 0 || ver > u64::from(DEFECT_MAP_SCHEMA_VERSION))
    {
        return Err(tr_format!(
            "Unsupported sensor map schema version {0} (max supported: {1}).",
            ver,
            DEFECT_MAP_SCHEMA_VERSION
        ));
    }

    let map: SensorDefectMap = serde_json::from_value(raw_val)
        .map_err(|e| tr_format!("Invalid sensor map structure: {0}", e))?;
    validate_map_id(&map.id)?;
    map.validate()?;
    if !map.id.eq_ignore_ascii_case(expected_stem) {
        return Err(tr_format!(
            "Sensor map ID \"{0}\" does not match filename stem \"{1}\".",
            map.id,
            expected_stem
        ));
    }
    Ok(map)
}

/// Durably saves `map` inside `dir` via atomic temp-file replacement.
/// Refuses to overwrite any stem marked corrupt/unsupported in `blocked`.
pub(super) fn save_map(
    dir: &Path,
    map: &SensorDefectMap,
    blocked: &HashSet<String>,
) -> Result<PathBuf, String> {
    let mut normalized = map.clone();
    normalized.schema_version = DEFECT_MAP_SCHEMA_VERSION;
    normalized.name = normalized.name.trim().to_owned();
    normalized.sanitize();
    validate_map_id(&normalized.id)?;
    normalized.validate()?;

    if blocked.contains(&normalized.id.to_ascii_lowercase()) {
        return Err(tr(
            "Refusing to overwrite an unreadable or unsupported sensor map file with the same ID.",
        )
        .to_owned());
    }

    let path = map_path(dir, &normalized.id)?;
    let bytes = serde_json::to_vec_pretty(&normalized)
        .map_err(|e| tr_format!("Could not serialize sensor map: {0}", e))?;
    atomic_write_bytes(&path, &bytes, Durability::Durable)
        .map_err(|e| tr_format!("Could not save sensor map to disk: {0}", e))?;
    Ok(path)
}

/// Deletes a validated camera defect map file inside `dir`.
pub(super) fn delete_map(dir: &Path, id: &str) -> Result<bool, String> {
    let path = map_path(dir, id)?;
    match fs::symlink_metadata(&path) {
        Ok(meta) if meta.file_type().is_file() => {
            fs::remove_file(&path)
                .map_err(|e| tr_format!("Could not delete sensor map file: {0}", e))?;
            Ok(true)
        }
        Ok(_) => Err(tr("Refused to remove non-regular sensor map entry.").to_owned()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(tr_format!("Could not access sensor map file: {0}", err)),
    }
}

/// Explicitly backs up a corrupt/unsupported sensor map file inside `dir` to a durable
/// `.corrupt.<ts>.<pid>.<seq>.bak` copy before removing the damaged active file.
pub(super) fn quarantine_corrupt_file(
    dir: &Path,
    target: &Path,
) -> Result<Option<PathBuf>, String> {
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| tr("Invalid corrupt sensor map filename.").to_owned())?;
    if file_stem_for_map(file_name).is_none() {
        return Err(tr("Refused to quarantine a non-sensor-map file.").to_owned());
    }
    if target.parent() != Some(dir)
        || target
            .components()
            .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(
            tr("Refused to quarantine a file outside the sensor maps directory.").to_owned(),
        );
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
