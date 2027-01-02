//! Crash-safe per-photo persistence and cancellable background loader for History Branches.
//!
//! Enforces RAWr Golden Engineering Standards:
//! - App-owned storage boundary (`data_dir/history_branches/`) with SHA-256 photo identity keys.
//! - Atomic durable writes via `rawr_platform::atomic_write_bytes(..., Durability::Durable)`.
//! - Distinct load outcomes (`Missing`, `Loaded`, `Corrupt` with `Unreadable`/`Malformed`/
//!   `UnsupportedVersion`): corrupt or future-version files are NEVER collapsed to default or
//!   silently overwritten; explicit user-approved recovery calls `backup_corrupt_file` first.
//! - Background file reading keeps `egui` frame rendering responsive.

use super::super::types::ActiveWorkerGuard;
use super::model::{PhotoBranchStore, STORE_SCHEMA_VERSION};
use crate::i18n::tr;
use egui::Context;
use rawr_platform::{
    Durability, ai_cache::canonicalize_media_identity, atomic_write_bytes, backup_corrupt_file,
};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
    mpsc,
};
use std::time::{SystemTime, UNIX_EPOCH};

pub(super) const STORE_SUBDIR: &str = "history_branches";
pub(super) const STORE_EXTENSION: &str = ".rawrhist.json";
pub(super) const MAX_STORE_FILE_BYTES: u64 = 64 * 1024 * 1024;

pub(super) fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Distinct failure classification for damaged or incompatible history branch files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CorruptKind {
    Unreadable,
    Malformed,
    UnsupportedVersion(u32),
}

impl CorruptKind {
    pub(super) fn label(self) -> String {
        match self {
            Self::Unreadable => tr("Unreadable file").to_owned(),
            Self::Malformed => tr("Corrupt data").to_owned(),
            Self::UnsupportedVersion(ver) => tr_format!("Unsupported v{0}", ver),
        }
    }
}

/// Actionable notice surfaced when a photo's saved branch store cannot be loaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct CorruptStoreNotice {
    pub path: PathBuf,
    pub file_name: String,
    pub kind: CorruptKind,
    pub reason: String,
    pub can_quarantine: bool,
}

/// Result of loading a single photo's branch store from disk.
#[derive(Debug)]
pub(super) enum StoreLoadOutcome {
    Missing,
    Loaded(Box<PhotoBranchStore>),
    Corrupt(CorruptStoreNotice),
}

/// Deterministic, path-traversal-proof filename bound to `media_path`'s canonical identity.
pub(super) fn store_filename_for_photo(media_path: &Path) -> String {
    let canonical = canonicalize_media_identity(media_path);
    let key = canonical.to_string_lossy();
    let normalized = if cfg!(any(target_os = "windows", target_os = "macos")) {
        key.to_ascii_lowercase()
    } else {
        key.into_owned()
    };
    let digest = hmac_sha256::Hash::hash(normalized.as_bytes());
    let mut hex = String::with_capacity(32);
    for byte in &digest[..16] {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    format!("hb_{hex}{STORE_EXTENSION}")
}

/// Resolves the app-owned branch store path strictly inside `store_dir`.
pub(super) fn store_path_for_photo(store_dir: &Path, media_path: &Path) -> Result<PathBuf, String> {
    let filename = store_filename_for_photo(media_path);
    validate_store_filename(&filename)?;
    let path = store_dir.join(&filename);
    if path.parent() != Some(store_dir)
        || path.components().any(|c| matches!(c, Component::ParentDir))
    {
        return Err(tr("Refused history store path outside storage directory.").to_owned());
    }
    Ok(path)
}

pub(super) fn validate_store_filename(filename: &str) -> Result<(), String> {
    let Some(stem) = filename.strip_suffix(STORE_EXTENSION) else {
        return Err(tr("Invalid history branch store filename.").to_owned());
    };
    let Some(hex) = stem.strip_prefix("hb_") else {
        return Err(tr("Invalid history branch store prefix.").to_owned());
    };
    if hex.len() != 32
        || !hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(tr("Invalid history branch store key.").to_owned());
    }
    let mut comps = Path::new(filename).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err(tr("History branch store filename must be a plain basename.").to_owned()),
    }
}

/// Loads and validates a single photo's history branch store without ever modifying it.
pub(super) fn load_photo_store(store_dir: &Path, media_path: &Path) -> StoreLoadOutcome {
    let path = match store_path_for_photo(store_dir, media_path) {
        Ok(p) => p,
        Err(reason) => {
            return StoreLoadOutcome::Corrupt(CorruptStoreNotice {
                path: store_dir.to_path_buf(),
                file_name: String::new(),
                kind: CorruptKind::Unreadable,
                reason,
                can_quarantine: false,
            });
        }
    };
    load_store_at_path(&path)
}

pub(super) fn load_store_at_path(path: &Path) -> StoreLoadOutcome {
    let file_name = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();

    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return StoreLoadOutcome::Missing,
        Err(err) => {
            return StoreLoadOutcome::Corrupt(CorruptStoreNotice {
                path: path.to_path_buf(),
                file_name,
                kind: CorruptKind::Unreadable,
                reason: tr_format!("Could not inspect history store file: {0}", err),
                can_quarantine: false,
            });
        }
    };
    if !meta.file_type().is_file() {
        return StoreLoadOutcome::Corrupt(CorruptStoreNotice {
            path: path.to_path_buf(),
            file_name,
            kind: CorruptKind::Unreadable,
            reason: tr("Refused non-regular history store entry (directory or symlink).")
                .to_owned(),
            can_quarantine: false,
        });
    }
    if meta.len() > MAX_STORE_FILE_BYTES {
        return StoreLoadOutcome::Corrupt(CorruptStoreNotice {
            path: path.to_path_buf(),
            file_name,
            kind: CorruptKind::Unreadable,
            reason: tr_format!(
                "History store exceeds maximum safe size ({0} bytes).",
                MAX_STORE_FILE_BYTES
            ),
            can_quarantine: true,
        });
    }
    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(err) => {
            return StoreLoadOutcome::Corrupt(CorruptStoreNotice {
                path: path.to_path_buf(),
                file_name,
                kind: CorruptKind::Unreadable,
                reason: tr_format!("Could not read history store file: {0}", err),
                can_quarantine: true,
            });
        }
    };

    // Inspect schema_version first so future versions always report UnsupportedVersion.
    let raw_val: serde_json::Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(err) => {
            return StoreLoadOutcome::Corrupt(CorruptStoreNotice {
                path: path.to_path_buf(),
                file_name,
                kind: CorruptKind::Malformed,
                reason: tr_format!("Malformed history branch JSON: {0}", err),
                can_quarantine: true,
            });
        }
    };
    if let Some(ver) = raw_val.get("schema_version").and_then(|v| v.as_u64())
        && (ver == 0 || ver > u64::from(STORE_SCHEMA_VERSION))
    {
        let ver_u32 = u32::try_from(ver).unwrap_or(u32::MAX);
        return StoreLoadOutcome::Corrupt(CorruptStoreNotice {
            path: path.to_path_buf(),
            file_name,
            kind: CorruptKind::UnsupportedVersion(ver_u32),
            reason: tr_format!(
                "Unsupported history branch schema version {0} (max supported: {1}).",
                ver_u32,
                STORE_SCHEMA_VERSION
            ),
            can_quarantine: true,
        });
    }

    let store: PhotoBranchStore = match super::archive::decode(raw_val) {
        Ok(s) => s,
        Err(err) => {
            return StoreLoadOutcome::Corrupt(CorruptStoreNotice {
                path: path.to_path_buf(),
                file_name,
                kind: CorruptKind::Malformed,
                reason: tr_format!("Invalid history branch structure: {0}", err),
                can_quarantine: true,
            });
        }
    };
    if let Err(reason) = store.validate() {
        return StoreLoadOutcome::Corrupt(CorruptStoreNotice {
            path: path.to_path_buf(),
            file_name,
            kind: CorruptKind::Malformed,
            reason,
            can_quarantine: true,
        });
    }
    StoreLoadOutcome::Loaded(Box::new(store))
}

/// Atomically persists `store` inside `store_dir` for `media_path`.
/// Refuses writes if a damaged/unsupported file notice is active (`blocked_corrupt`).
pub(super) fn save_photo_store(
    store_dir: &Path,
    media_path: &Path,
    store: &PhotoBranchStore,
    blocked_corrupt: bool,
) -> Result<PathBuf, String> {
    if blocked_corrupt {
        return Err(tr(
            "Autosave paused to preserve damaged history branch store. Back up and reset before saving.",
        )
        .to_owned());
    }
    store.validate()?;
    let path = store_path_for_photo(store_dir, media_path)?;
    if let Ok(meta) = fs::symlink_metadata(&path)
        && !meta.file_type().is_file()
    {
        return Err(tr("Refused to overwrite non-regular history store entry.").to_owned());
    }
    let bytes = super::archive::encode(store)
        .map_err(|e| tr_format!("Could not serialize history branches: {0}", e))?;
    atomic_write_bytes(&path, &bytes, Durability::Durable)
        .map_err(|e| tr_format!("Could not save history branches to disk: {0}", e))?;
    Ok(path)
}

/// Backs up a corrupt/unsupported branch store file inside `store_dir` to a durable
/// `.corrupt.<ts>.<pid>.<seq>.bak` copy BEFORE removing the active damaged file.
pub(super) fn quarantine_corrupt_store(
    store_dir: &Path,
    target: &Path,
) -> Result<Option<PathBuf>, String> {
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| tr("Invalid corrupt history store filename.").to_owned())?;
    validate_store_filename(file_name)?;
    if target.parent() != Some(store_dir)
        || target
            .components()
            .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(
            tr("Refused to quarantine a file outside the history store folder.").to_owned(),
        );
    }
    let meta = match fs::symlink_metadata(target) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(tr_format!(
                "Could not inspect corrupt history store: {0}",
                err
            ));
        }
    };
    if !meta.file_type().is_file() {
        return Err(tr("Refused to quarantine non-regular history store entry.").to_owned());
    }

    let backup = backup_corrupt_file(target)
        .map_err(|e| tr_format!("Could not back up damaged history store: {0}", e))?;
    if backup.is_some() {
        fs::remove_file(target).map_err(|e| {
            tr_format!(
                "Backed up damaged history store, but could not remove original: {0}",
                e
            )
        })?;
    }
    Ok(backup)
}

/// Cancellable background loader keeping disk reads and JSON validation off `egui` frames.
pub(super) struct PendingStoreLoad {
    pub photo_session_id: u64,
    pub target_path: PathBuf,
    cancel: Arc<AtomicBool>,
    rx: mpsc::Receiver<StoreLoadOutcome>,
}

impl Drop for PendingStoreLoad {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

impl PendingStoreLoad {
    pub(super) fn spawn(
        store_dir: PathBuf,
        media_path: PathBuf,
        photo_session_id: u64,
        workers: &Arc<AtomicUsize>,
        ctx: &Context,
    ) -> Result<Self, String> {
        let (tx, rx) = mpsc::sync_channel(1);
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&cancel);
        let guard = ActiveWorkerGuard::acquire(workers);
        let ctx_bg = ctx.clone();
        let target_bg = media_path.clone();

        std::thread::Builder::new()
            .name("rawr-history-branch-load".to_owned())
            .spawn(move || {
                let _guard = guard;
                if stop.load(Ordering::Acquire) {
                    return;
                }
                let outcome = load_photo_store(&store_dir, &target_bg);
                if !stop.load(Ordering::Acquire) && tx.send(outcome).is_ok() {
                    ctx_bg.request_repaint();
                }
            })
            .map_err(|e| tr_format!("Could not start history branch loader: {0}", e))?;

        Ok(Self {
            photo_session_id,
            target_path: media_path,
            cancel,
            rx,
        })
    }

    pub(super) fn try_recv(&self) -> Result<StoreLoadOutcome, mpsc::TryRecvError> {
        self.rx.try_recv()
    }
}
