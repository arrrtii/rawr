//! Unified `.rawr.json` + `.xmp` sidecar persistence with cross-platform case awareness.
//!
//! Persistence always commits the authoritative `.rawr.json` FIRST (recording an FNV-1a
//! content hash of the paired `.xmp` payload) and writes `.xmp` SECOND. If `.rawr.json`
//! fails, `.xmp` is never touched; on reload, `.xmp` is merged only when it differs from
//! RAWr's own synced XMP hash (indicating a genuine external edit).

use crate::sidecar_ownership::{SidecarResolution, resolve_sidecar_ownership};
use crate::xmp::{atomic_write, format_xmp_str_with_recipe, read_xmp_file, read_xmp_recipe};
use rawr_core::{SIDECAR_SCHEMA_VERSION, SidecarDocument};
use rawr_platform::backup_corrupt_file;
use std::path::{Path, PathBuf};
use std::time::SystemTime;
use thiserror::Error;
use tracing::error;

#[cfg(test)]
#[path = "sidecar_tests.rs"]
mod tests;

/// Structured error reported when an existing `.rawr.json` sidecar cannot be read, parsed,
/// or safely represented by this version of RAWr.
#[derive(Debug, Error)]
pub enum SidecarLoadError {
    #[error("failed to read sidecar {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("malformed sidecar JSON in {path}: {source}")]
    Parse {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error(
        "unsupported sidecar schema version {found} in {path} (max supported: {max_supported})"
    )]
    UnsupportedVersion {
        path: PathBuf,
        found: u32,
        max_supported: u32,
    },
    #[error("ambiguous sidecar ownership for {path}: {detail}")]
    AmbiguousOwnership { path: PathBuf, detail: String },
}

/// Result of loading a sidecar document while preserving full load-failure visibility.
#[derive(Debug)]
pub struct LoadedSidecar {
    pub doc: SidecarDocument,
    /// `Some(_)` when an existing `.rawr.json` could not be read, parsed, or uses an
    /// unsupported future schema version. In this state the original file on disk has been
    /// left untouched and automatic saves refuse to overwrite it.
    pub rawr_json_error: Option<SidecarLoadError>,
}

fn xmp_content_hash(bytes: &[u8]) -> u64 {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = FNV_OFFSET_BASIS;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

pub(crate) fn inspect_existing_rawr_json(
    path: &Path,
) -> Result<Option<SidecarDocument>, SidecarLoadError> {
    let text = match std::fs::read_to_string(path) {
        Ok(txt) => txt,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(source) => {
            return Err(SidecarLoadError::Io {
                path: path.to_path_buf(),
                source,
            });
        }
    };
    let parsed = SidecarDocument::from_json(&text).map_err(|source| SidecarLoadError::Parse {
        path: path.to_path_buf(),
        source,
    })?;
    if let Err(found) = parsed.validate_schema_version() {
        return Err(SidecarLoadError::UnsupportedVersion {
            path: path.to_path_buf(),
            found,
            max_supported: SIDECAR_SCHEMA_VERSION,
        });
    }
    Ok(Some(parsed))
}

/// Loads the non-destructive sidecar document for `media_path`, reporting any read, parse,
/// ownership-ambiguity, or unsupported-version failure on an existing `.rawr.json` without
/// modifying files on disk.
pub fn load_sidecar_checked(media_path: &Path) -> LoadedSidecar {
    let mut rawr_json_error: Option<SidecarLoadError> = None;
    let rawr_path = match resolve_sidecar_ownership(media_path, "rawr.json") {
        Ok(SidecarResolution::Existing(path)) => Some(path),
        Ok(SidecarResolution::Missing { .. }) => None,
        Ok(SidecarResolution::Ambiguous(detail)) => {
            let err = SidecarLoadError::AmbiguousOwnership {
                path: media_path.to_path_buf(),
                detail,
            };
            error!("{err}");
            rawr_json_error = Some(err);
            None
        }
        Err(source) => {
            let err = SidecarLoadError::Io {
                path: media_path.to_path_buf(),
                source,
            };
            error!("{err}");
            rawr_json_error = Some(err);
            None
        }
    };
    let xmp_path = match resolve_sidecar_ownership(media_path, "xmp") {
        Ok(SidecarResolution::Existing(path)) => Some(path),
        _ => None,
    };

    let mut doc = if rawr_json_error.is_none() {
        match rawr_path.as_deref() {
            Some(path) => match inspect_existing_rawr_json(path) {
                Ok(Some(parsed)) => parsed,
                Ok(None) => SidecarDocument::default(),
                Err(err) => {
                    error!("{err}");
                    rawr_json_error = Some(err);
                    SidecarDocument::default()
                }
            },
            None => SidecarDocument::default(),
        }
    } else {
        SidecarDocument::default()
    };

    // If `.xmp` exists and either `.rawr.json` is absent or `.xmp` was modified externally
    // after `.rawr.json` (excluding RAWr's own synced XMP via `last_synced_xmp_hash`), adopt
    // curation & CRS develop settings.
    if rawr_json_error.is_none()
        && let Some(xp) = xmp_path
    {
        let xmp_is_external_newer = match (&rawr_path, std::fs::metadata(&xp)) {
            (None, Ok(_)) => true,
            (Some(rp), Ok(xm)) => {
                let newer_mtime = std::fs::metadata(rp)
                    .ok()
                    .and_then(|rm| Some(xm.modified().ok()? > rm.modified().ok()?))
                    .unwrap_or(false);
                if !newer_mtime {
                    false
                } else if let Some(synced_hash) = doc.last_synced_xmp_hash {
                    std::fs::read(&xp)
                        .ok()
                        .is_none_or(|bytes| xmp_content_hash(&bytes) != synced_hash)
                } else {
                    true
                }
            }
            _ => false,
        };
        if xmp_is_external_newer {
            if let Some(mut xmp_curation) = read_xmp_file(&xp) {
                if xmp_curation.creator.is_none() {
                    xmp_curation.creator = doc.curation.creator;
                }
                if xmp_curation.copyright.is_none() {
                    xmp_curation.copyright = doc.curation.copyright;
                }
                xmp_curation.in_quick_collection = doc.curation.in_quick_collection;
                if xmp_curation.gps_lat.is_none() {
                    xmp_curation.gps_lat = doc.curation.gps_lat;
                }
                if xmp_curation.gps_lon.is_none() {
                    xmp_curation.gps_lon = doc.curation.gps_lon;
                }
                if xmp_curation.video_trim_in_sec.is_none() {
                    xmp_curation.video_trim_in_sec = doc.curation.video_trim_in_sec;
                }
                if xmp_curation.video_trim_out_sec.is_none() {
                    xmp_curation.video_trim_out_sec = doc.curation.video_trim_out_sec;
                }
                doc.curation = xmp_curation;
            }
            if let Some(xmp_recipe) = read_xmp_recipe(&xp) {
                *doc.active_recipe_mut() = xmp_recipe;
            }
        }
    }

    LoadedSidecar {
        doc,
        rawr_json_error,
    }
}

/// Loads the non-destructive sidecar document for `media_path`, merging any external
/// `.xmp` curation & CRS `crs:*` develop changes (e.g., edits or ratings assigned
/// in FastRawViewer or other XMP-compatible RAW workflows).
pub fn load_sidecar(media_path: &Path) -> SidecarDocument {
    load_sidecar_checked(media_path).doc
}

/// Staged persistence error distinguishing failures BEFORE the authoritative `.rawr.json`
/// commit (where on-disk state was untouched and rollback is safe) from secondary sync
/// failures AFTER `.rawr.json` already committed on disk (where newly referenced immutable
/// assets MUST be preserved).
#[derive(Debug)]
pub enum SidecarPersistError {
    BeforeJsonCommit(std::io::Error),
    AfterJsonCommit {
        stage: &'static str,
        source: std::io::Error,
    },
}

impl SidecarPersistError {
    pub fn json_committed(&self) -> bool {
        matches!(self, Self::AfterJsonCommit { .. })
    }

    pub fn into_io_error(self) -> std::io::Error {
        match self {
            Self::BeforeJsonCommit(err) => err,
            Self::AfterJsonCommit { stage, source } => std::io::Error::new(
                source.kind(),
                format!("committed .rawr.json, but {stage} sync failed: {source}"),
            ),
        }
    }
}

impl std::fmt::Display for SidecarPersistError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BeforeJsonCommit(err) => write!(f, "{err}"),
            Self::AfterJsonCommit { stage, source } => {
                write!(f, "committed .rawr.json, but {stage} sync failed: {source}")
            }
        }
    }
}

impl std::error::Error for SidecarPersistError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::BeforeJsonCommit(err) => Some(err),
            Self::AfterJsonCommit { source, .. } => Some(source),
        }
    }
}

fn save_sidecar_inner_staged(
    media_path: &Path,
    doc: &SidecarDocument,
    allow_corrupt_recovery: bool,
) -> Result<(), SidecarPersistError> {
    // Establish BOTH `.rawr.json` and `.xmp` ownership destinations BEFORE committing JSON
    // so ambiguous shared stem-only documents or duplicate case variants fail closed upfront.
    let rawr_path = match resolve_sidecar_ownership(media_path, "rawr.json")
        .map_err(SidecarPersistError::BeforeJsonCommit)?
    {
        SidecarResolution::Existing(path) => path,
        SidecarResolution::Missing { preferred_write } => preferred_write,
        SidecarResolution::Ambiguous(detail) => {
            return Err(SidecarPersistError::BeforeJsonCommit(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                detail,
            )));
        }
    };
    let xmp_path = match resolve_sidecar_ownership(media_path, "xmp")
        .map_err(SidecarPersistError::BeforeJsonCommit)?
    {
        SidecarResolution::Existing(path) => path,
        SidecarResolution::Missing { preferred_write } => preferred_write,
        SidecarResolution::Ambiguous(detail) => {
            return Err(SidecarPersistError::BeforeJsonCommit(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                detail,
            )));
        }
    };

    if let Err(load_err) = inspect_existing_rawr_json(&rawr_path) {
        if !allow_corrupt_recovery {
            return Err(SidecarPersistError::BeforeJsonCommit(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "Refusing to automatically overwrite unreadable/corrupt sidecar ({load_err}). Use explicit Save recovery to back up and replace it."
                ),
            )));
        }
        // Fail closed: require a durable backup before replacing damaged/unsupported bytes.
        if let Some(bak) =
            backup_corrupt_file(&rawr_path).map_err(SidecarPersistError::BeforeJsonCommit)?
        {
            error!(
                original = %rawr_path.display(),
                backup = %bak.display(),
                "Backed up damaged/unsupported .rawr.json before recovery save"
            );
        }
    }

    // 1. Render `.xmp` in memory first so we can stamp its exact content hash into
    //    the authoritative `.rawr.json` before touching disk.
    let xmp_xml = format_xmp_str_with_recipe(&doc.curation, Some(doc.active_recipe()));
    let xmp_hash = xmp_content_hash(xmp_xml.as_bytes());

    let mut persisted = doc.clone();
    persisted.schema_version = SIDECAR_SCHEMA_VERSION;
    persisted.last_synced_xmp_hash = Some(xmp_hash);

    // 2. Commit authoritative `.rawr.json` FIRST. If this fails BEFORE target replacement,
    //    `.xmp` is never touched; if replacement already succeeded and only post-replace
    //    parent-directory durability sync failed on Unix, classify as `AfterJsonCommit` so
    //    callers never delete assets already referenced by the committed JSON.
    write_json_staged(&rawr_path, &persisted)?;

    // 3. Synchronize secondary `.xmp` AFTER authoritative `.rawr.json` succeeded,
    //    propagating any write failure tagged as `AfterJsonCommit` so callers never roll back
    //    assets already referenced by the committed `.rawr.json`.
    let xmp_res = atomic_write(&xmp_path, xmp_xml.as_bytes());
    xmp_res.map_err(|source| SidecarPersistError::AfterJsonCommit {
        stage: "xmp",
        source,
    })?;
    Ok(())
}

/// Staged sidecar persistence returning [`SidecarPersistError`] so callers can distinguish
/// pre-JSON failures from post-JSON secondary `.xmp` sync failures.
pub fn save_sidecar_staged(
    media_path: &Path,
    doc: &SidecarDocument,
) -> Result<(), SidecarPersistError> {
    save_sidecar_inner_staged(media_path, doc, false)
}

/// Update only cache filenames on the exact JSON document carried by the move, preserving
/// the original JSON modification timestamp so external XMP precedence (`xmp_mtime > json_mtime`)
/// and `last_synced_xmp_hash` survive unchanged without touching existing XMP bytes.
pub(crate) fn save_relocated_json_staged(
    rawr_path: &Path,
    original: &rawr_core::AiEnhanceRecord,
    updated: &rawr_core::AiEnhanceRecord,
    original_json_mtime: SystemTime,
    sibling_xmp_check: Option<(&Path, bool)>,
) -> Result<(), SidecarPersistError> {
    let invalid = |msg| {
        SidecarPersistError::BeforeJsonCommit(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            msg,
        ))
    };
    let mut doc = inspect_existing_rawr_json(rawr_path)
        .map_err(|e| invalid(e.to_string()))?
        .ok_or_else(|| {
            invalid(format!(
                "Relocated sidecar missing: {}",
                rawr_path.display()
            ))
        })?;
    if &doc.ai_enhance != original {
        return Err(invalid(format!(
            "AI layers changed during relocation: {}",
            rawr_path.display()
        )));
    }
    doc.ai_enhance = updated.clone();
    write_json_staged_preserving_mtime(rawr_path, &doc, original_json_mtime)?;
    if let Some((xmp_path, expected_xmp_newer)) = sibling_xmp_check {
        verify_or_repair_xmp_mtime_precedence(rawr_path, xmp_path, expected_xmp_newer).map_err(
            |source| SidecarPersistError::AfterJsonCommit {
                stage: "xmp_precedence_verify",
                source,
            },
        )?;
    }
    Ok(())
}

/// Verifies that `(dst_xmp, dst_json)` preserves pre-move/copy modification-time ordering
/// (`xmp_mtime > json_mtime == expected_xmp_newer`) used by [`load_sidecar_checked`] to
/// detect external XMP edits.
///
/// On coarse-timestamp filesystems (e.g. FAT32 2-second or SMB 1-second granularity),
/// closely spaced source timestamps can quantize equal at the destination. When that flips
/// precedence, this helper adjusts `dst_json`'s modification time by 2 seconds (leaving
/// `dst_xmp` untouched unless `dst_json` cannot be stepped back) and re-reads metadata to
/// confirm the ordering before succeeding.
pub(crate) fn verify_or_repair_xmp_mtime_precedence(
    dst_json: &Path,
    dst_xmp: &Path,
    expected_xmp_newer: bool,
) -> std::io::Result<()> {
    let read_pair = || -> std::io::Result<(SystemTime, SystemTime)> {
        let jm = std::fs::metadata(dst_json)?.modified()?;
        let xm = std::fs::metadata(dst_xmp)?.modified()?;
        Ok((jm, xm))
    };
    let set_mtime = |path: &Path, t: SystemTime| -> std::io::Result<()> {
        std::fs::OpenOptions::new()
            .write(true)
            .open(path)?
            .set_modified(t)
    };

    let (jm, xm) = read_pair()?;
    if (xm > jm) == expected_xmp_newer {
        return Ok(());
    }

    let step = std::time::Duration::from_secs(2);
    if expected_xmp_newer {
        if let Some(earlier_json) = xm.checked_sub(step) {
            let _ = set_mtime(dst_json, earlier_json);
            if let Ok((jm2, xm2)) = read_pair()
                && xm2 > jm2
            {
                return Ok(());
            }
        }
        if let Some(later_xmp) = jm.checked_add(step) {
            let _ = set_mtime(dst_xmp, later_xmp);
            if let Ok((jm2, xm2)) = read_pair()
                && xm2 > jm2
            {
                return Ok(());
            }
        }
    } else {
        let _ = set_mtime(dst_json, xm);
        if let Ok((jm2, xm2)) = read_pair()
            && xm2 <= jm2
        {
            return Ok(());
        }
        if let Some(later_json) = xm.checked_add(step) {
            let _ = set_mtime(dst_json, later_json);
            if let Ok((jm2, xm2)) = read_pair()
                && xm2 <= jm2
            {
                return Ok(());
            }
        }
    }

    Err(std::io::Error::other(format!(
        "Could not preserve XMP/JSON modification-time precedence for '{}' vs '{}'",
        dst_xmp.display(),
        dst_json.display()
    )))
}

fn write_json_staged(
    rawr_path: &Path,
    persisted: &SidecarDocument,
) -> Result<(), SidecarPersistError> {
    let json = persisted
        .to_json_pretty()
        .map_err(|e| SidecarPersistError::BeforeJsonCommit(std::io::Error::other(e.to_string())))?;
    rawr_platform::atomic_write_bytes_with_status(
        rawr_path,
        json.as_bytes(),
        rawr_platform::Durability::Durable,
    )
    .map_err(|err| match err {
        rawr_platform::AtomicWriteError::BeforeReplace(source) => {
            SidecarPersistError::BeforeJsonCommit(source)
        }
        rawr_platform::AtomicWriteError::AfterReplaceDurability(source) => {
            SidecarPersistError::AfterJsonCommit {
                stage: "json_durability",
                source,
            }
        }
    })
}

fn write_json_staged_preserving_mtime(
    rawr_path: &Path,
    persisted: &SidecarDocument,
    mtime: SystemTime,
) -> Result<(), SidecarPersistError> {
    let json = persisted
        .to_json_pretty()
        .map_err(|e| SidecarPersistError::BeforeJsonCommit(std::io::Error::other(e.to_string())))?;
    rawr_platform::atomic_write_bytes_preserving_mtime(
        rawr_path,
        json.as_bytes(),
        rawr_platform::Durability::Durable,
        mtime,
    )
    .map_err(|err| match err {
        rawr_platform::AtomicWriteError::BeforeReplace(source) => {
            SidecarPersistError::BeforeJsonCommit(source)
        }
        rawr_platform::AtomicWriteError::AfterReplaceDurability(source) => {
            SidecarPersistError::AfterJsonCommit {
                stage: "json_durability",
                source,
            }
        }
    })
}

/// Explicit recovery variant of [`save_sidecar_staged`].
pub fn save_sidecar_with_recovery_staged(
    media_path: &Path,
    doc: &SidecarDocument,
) -> Result<(), SidecarPersistError> {
    save_sidecar_inner_staged(media_path, doc, true)
}

/// Persists authoritative `.rawr.json` (first) and interoperable `.xmp` (second).
///
/// Fails closed (refusing automatic overwrite) if an existing `.rawr.json` on disk is
/// unreadable, invalid UTF-8, malformed JSON, or uses an unsupported future schema version.
/// Use [`save_sidecar_with_recovery`] when the user explicitly confirms replacing a damaged
/// sidecar after durable backup.
pub fn save_sidecar(media_path: &Path, doc: &SidecarDocument) -> std::io::Result<()> {
    save_sidecar_staged(media_path, doc).map_err(SidecarPersistError::into_io_error)
}

/// Explicit user-approved recovery save: durably backs up any existing damaged,
/// invalid-UTF-8, malformed, or unsupported-version `.rawr.json` to `.corrupt.<ts>.bak`
/// (failing closed if backup creation fails) before atomically writing `.rawr.json` and `.xmp`.
pub fn save_sidecar_with_recovery(media_path: &Path, doc: &SidecarDocument) -> std::io::Result<()> {
    save_sidecar_with_recovery_staged(media_path, doc).map_err(SidecarPersistError::into_io_error)
}
