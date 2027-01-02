//! Safe local persistence for trusted Client Review sessions (`data_dir/client_reviews`).
//!
//! Enforces RAWr Golden Engineering Standards:
//! - App-owned storage boundary (`data_dir/client_reviews`) with strict ID validation.
//! - Crash-safe durable atomic writes via `rawr_platform::atomic_write_bytes`.
//! - Distinct load failure states: corrupt, unreadable, and future-version session files
//!   are never collapsed to defaults or silently overwritten; their IDs stay blocked until
//!   the user explicitly backs up and quarantines them via `backup_corrupt_file`.
//! - Trusted `source_path` bindings are recorded ONLY by RAWr at export time and are never
//!   populated from untrusted imported client feedback files.

use crate::i18n::tr;
use rawr_export::web_gallery::{
    RegionAnnotation, ReviewDecision, validate_exported_rel_path, validate_photo_id,
    validate_session_id, validate_sha256_hex,
};
use rawr_platform::{Durability, atomic_write_bytes, backup_corrupt_file};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub(super) const SESSION_SCHEMA_VERSION: u32 = 1;
pub(super) const SESSION_EXTENSION: &str = ".rawrreview.json";
pub(super) const MAX_SESSION_FILE_BYTES: u64 = 16 * 1024 * 1024;

/// Verification outcome binding a client feedback item to its actual exported gallery file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum FileAssociationStatus {
    /// Feedback `photo_id`, `image_rel_path`, and `image_sha256` match RAWr's session record
    /// AND the exported JPEG on disk in `gallery_dir` currently hashes to the exact same SHA-256.
    VerifiedOnDisk,
    /// Feedback `photo_id`, `image_rel_path`, and `image_sha256` match RAWr's session record,
    /// while the exported gallery folder is currently offline / moved.
    VerifiedManifestGalleryOffline,
    /// The exported file in `gallery_dir` was modified or unreadable on disk after export.
    ExportedFileModifiedOnDisk,
    /// Feedback claimed a mismatched `image_rel_path` or `image_sha256` for this `photo_id`.
    RejectedMismatch,
}

impl FileAssociationStatus {
    pub(super) fn is_verified(self) -> bool {
        matches!(
            self,
            Self::VerifiedOnDisk | Self::VerifiedManifestGalleryOffline
        )
    }

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::VerifiedOnDisk => "Verified exported file",
            Self::VerifiedManifestGalleryOffline => "Verified via session digest (gallery offline)",
            Self::ExportedFileModifiedOnDisk => "Exported file modified on disk",
            Self::RejectedMismatch => "Rejected: file hash/path mismatch",
        }
    }
}

/// Which reviewed photos to include when creating a RAWr Collection (Album).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum CollectionSelectionKind {
    #[default]
    ApprovedOnly,
    FavoritesOnly,
    ApprovedOrFavorites,
    RevisionRequested,
}

impl CollectionSelectionKind {
    pub(super) const ALL: [Self; 4] = [
        Self::ApprovedOnly,
        Self::FavoritesOnly,
        Self::ApprovedOrFavorites,
        Self::RevisionRequested,
    ];

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::ApprovedOnly => "Approved photos",
            Self::FavoritesOnly => "Client favorites",
            Self::ApprovedOrFavorites => "Approved or favorites",
            Self::RevisionRequested => "Revision requested",
        }
    }

    pub(super) fn default_suffix(self) -> &'static str {
        match self {
            Self::ApprovedOnly => "Approved",
            Self::FavoritesOnly => "Favorites",
            Self::ApprovedOrFavorites => "Client Selects",
            Self::RevisionRequested => "Revisions",
        }
    }
}

/// Trusted mapping recorded by RAWr at export time linking a stable `photo_id` to its
/// local original photograph and the exact exported gallery files + SHA-256 digests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct SessionPhotoBinding {
    pub photo_id: String,
    pub index: usize,
    pub source_path: PathBuf,
    pub file_name: String,
    pub image_rel_path: String,
    pub thumb_rel_path: String,
    pub image_sha256: String,
    pub thumb_sha256: String,
    pub width: u32,
    pub height: u32,
}

/// Per-photo client feedback combined with photographer verification & resolution state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct ReviewedPhotoRecord {
    pub photo_id: String,
    #[serde(default)]
    pub favorite: bool,
    #[serde(default)]
    pub decision: ReviewDecision,
    #[serde(default)]
    pub comment: String,
    #[serde(default)]
    pub annotations: Vec<RegionAnnotation>,
    pub association: FileAssociationStatus,
    #[serde(default)]
    pub association_note: Option<String>,
    #[serde(default)]
    pub resolved_annotations: HashSet<String>,
    #[serde(default)]
    pub photographer_note: String,
}

impl ReviewedPhotoRecord {
    pub(super) fn unresolved_annotation_count(&self) -> usize {
        self.annotations
            .iter()
            .filter(|a| !self.resolved_annotations.contains(&a.id))
            .count()
    }
}

/// Persisted imported client feedback state for a [`ReviewSession`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct ImportedReviewState {
    pub imported_unix_secs: u64,
    pub feedback_round: u32,
    #[serde(default)]
    pub reviewer_name: String,
    #[serde(default)]
    pub submitted_unix_secs: u64,
    #[serde(default)]
    pub general_notes: String,
    #[serde(default)]
    pub source_file_name: String,
    #[serde(default)]
    pub photos: Vec<ReviewedPhotoRecord>,
    #[serde(default)]
    pub unmatched_photo_ids: Vec<String>,
    #[serde(default)]
    pub verified_on_disk_count: usize,
    #[serde(default)]
    pub offline_manifest_count: usize,
    #[serde(default)]
    pub modified_on_disk_count: usize,
    #[serde(default)]
    pub rejected_mismatch_count: usize,
}

/// Complete locally persisted Client Review session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct ReviewSession {
    pub schema_version: u32,
    pub session_id: String,
    pub round: u32,
    pub gallery_title: String,
    #[serde(default)]
    pub client_name: String,
    #[serde(default)]
    pub photographer: String,
    #[serde(default)]
    pub instructions: String,
    pub gallery_dir: PathBuf,
    #[serde(default)]
    pub created_unix_secs: u64,
    #[serde(default)]
    pub updated_unix_secs: u64,
    pub photos: Vec<SessionPhotoBinding>,
    #[serde(default)]
    pub feedback: Option<ImportedReviewState>,
    #[serde(default)]
    pub created_album_id: Option<i64>,
    #[serde(default)]
    pub created_collection_name: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct SessionSummaryCounts {
    pub total: usize,
    pub approved: usize,
    pub favorites: usize,
    pub revision_requested: usize,
    pub pending: usize,
    pub total_annotations: usize,
    pub unresolved_annotations: usize,
    pub issue_count: usize,
}

impl ReviewSession {
    pub(super) fn validate(&self) -> Result<(), String> {
        if self.schema_version == 0 || self.schema_version > SESSION_SCHEMA_VERSION {
            return Err(tr_format!(
                "Unsupported review session schema version {0} (max supported: {1}).",
                self.schema_version,
                SESSION_SCHEMA_VERSION
            ));
        }
        validate_session_id(&self.session_id)?;
        if self.round == 0 {
            return Err(tr("Review round must be at least 1.").to_owned());
        }
        if self.gallery_title.trim().is_empty() {
            return Err(tr("Review session title cannot be empty.").to_owned());
        }
        if self.photos.is_empty() {
            return Err(tr("Review session has no exported photos.").to_owned());
        }
        let mut seen = HashSet::with_capacity(self.photos.len());
        for photo in &self.photos {
            validate_photo_id(&photo.photo_id)?;
            if !seen.insert(photo.photo_id.as_str()) {
                return Err(tr_format!(
                    "Review session contains duplicate photo ID \"{0}\".",
                    photo.photo_id
                ));
            }
            validate_exported_rel_path(&photo.image_rel_path)?;
            validate_exported_rel_path(&photo.thumb_rel_path)?;
            validate_sha256_hex(&photo.image_sha256)?;
            validate_sha256_hex(&photo.thumb_sha256)?;
        }
        Ok(())
    }

    pub(super) fn binding_for(&self, photo_id: &str) -> Option<&SessionPhotoBinding> {
        self.photos.iter().find(|p| p.photo_id == photo_id)
    }

    pub(super) fn reviewed_for(&self, photo_id: &str) -> Option<&ReviewedPhotoRecord> {
        self.feedback
            .as_ref()?
            .photos
            .iter()
            .find(|p| p.photo_id == photo_id)
    }

    pub(super) fn reviewed_for_mut(&mut self, photo_id: &str) -> Option<&mut ReviewedPhotoRecord> {
        self.feedback
            .as_mut()?
            .photos
            .iter_mut()
            .find(|p| p.photo_id == photo_id)
    }

    pub(super) fn summary_counts(&self) -> SessionSummaryCounts {
        let mut counts = SessionSummaryCounts {
            total: self.photos.len(),
            ..Default::default()
        };
        let Some(fb) = &self.feedback else {
            counts.pending = self.photos.len();
            return counts;
        };
        for binding in &self.photos {
            if let Some(rec) = fb.photos.iter().find(|r| r.photo_id == binding.photo_id) {
                if rec.association.is_verified() {
                    if rec.favorite {
                        counts.favorites += 1;
                    }
                    match rec.decision {
                        ReviewDecision::Approved => counts.approved += 1,
                        ReviewDecision::RevisionRequested => counts.revision_requested += 1,
                        ReviewDecision::Pending => counts.pending += 1,
                    }
                    counts.total_annotations += rec.annotations.len();
                    counts.unresolved_annotations += rec.unresolved_annotation_count();
                } else {
                    counts.pending += 1;
                }
            } else {
                counts.pending += 1;
            }
        }
        counts.issue_count =
            fb.unmatched_photo_ids.len() + fb.rejected_mismatch_count + fb.modified_on_disk_count;
        counts
    }

    /// Returns trusted local photo bindings matching `selection` whose feedback association
    /// passed cryptographic SHA-256 verification.
    pub(super) fn verified_matching_bindings(
        &self,
        selection: CollectionSelectionKind,
    ) -> Vec<&SessionPhotoBinding> {
        let Some(fb) = &self.feedback else {
            return Vec::new();
        };
        self.photos
            .iter()
            .filter(|binding| {
                let Some(rec) = fb.photos.iter().find(|r| r.photo_id == binding.photo_id) else {
                    return false;
                };
                if !rec.association.is_verified() {
                    return false;
                }
                match selection {
                    CollectionSelectionKind::ApprovedOnly => {
                        rec.decision == ReviewDecision::Approved
                    }
                    CollectionSelectionKind::FavoritesOnly => rec.favorite,
                    CollectionSelectionKind::ApprovedOrFavorites => {
                        rec.decision == ReviewDecision::Approved || rec.favorite
                    }
                    CollectionSelectionKind::RevisionRequested => {
                        rec.decision == ReviewDecision::RevisionRequested
                    }
                }
            })
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct CorruptSessionNotice {
    pub path: PathBuf,
    pub file_name: String,
    pub reason: String,
    pub can_quarantine: bool,
}

#[derive(Debug, Default)]
pub(super) struct StoreLoadReport {
    pub sessions: Vec<ReviewSession>,
    pub warnings: Vec<CorruptSessionNotice>,
    /// File stems of unreadable/corrupt/unsupported session files so new saves never clobber them.
    pub blocked_ids: HashSet<String>,
}

pub(super) fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn slugify_session_base(title: &str) -> String {
    let mut slug = String::with_capacity(title.len().min(36));
    let mut prev_sep = false;
    for ch in title.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if !slug.is_empty() && !prev_sep {
            slug.push('_');
            prev_sep = true;
        }
        if slug.len() >= 36 {
            break;
        }
    }
    let trimmed = slug.trim_matches(|c| c == '_' || c == '-');
    if trimmed.is_empty() {
        "client_review".to_owned()
    } else {
        trimmed.to_owned()
    }
}

pub(super) fn generate_unique_session_id(
    title: &str,
    existing: &[ReviewSession],
    blocked: &HashSet<String>,
) -> String {
    let base = slugify_session_base(title);
    let ts = now_unix_secs();
    let taken = |cand: &str| {
        blocked.contains(&cand.to_ascii_lowercase())
            || existing
                .iter()
                .any(|s| s.session_id.eq_ignore_ascii_case(cand))
    };
    let first = format!("{base}_{ts}");
    if !taken(&first) && validate_session_id(&first).is_ok() {
        return first;
    }
    for suffix in 2usize..10_000 {
        let candidate = format!("{base}_{ts}_{suffix}");
        if !taken(&candidate) && validate_session_id(&candidate).is_ok() {
            return candidate;
        }
    }
    format!("review_{ts}")
}

fn session_path(dir: &Path, id: &str) -> Result<PathBuf, String> {
    validate_session_id(id)?;
    let filename = format!("{id}{SESSION_EXTENSION}");
    let path = dir.join(&filename);
    if path.parent() != Some(dir) {
        return Err(tr("Refused review session path outside storage directory.").to_owned());
    }
    Ok(path)
}

fn file_stem_for_session(file_name: &str) -> Option<&str> {
    let lower = file_name.to_ascii_lowercase();
    if lower.starts_with('.') || !lower.ends_with(SESSION_EXTENSION) {
        return None;
    }
    let stem_len = file_name.len().saturating_sub(SESSION_EXTENSION.len());
    Some(&file_name[..stem_len])
}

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
            report.warnings.push(CorruptSessionNotice {
                path: dir.to_path_buf(),
                file_name: dir
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
                reason: tr_format!("Could not read review sessions folder: {0}", err),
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
                tracing::warn!(%err, "Failed reading client_reviews directory entry");
                continue;
            }
        };
        let path = entry.path();
        let file_name = entry.file_name().to_string_lossy().into_owned();
        let Some(stem) = file_stem_for_session(&file_name) else {
            continue;
        };
        let stem_lower = stem.to_ascii_lowercase();

        match load_single_session(&path, stem) {
            Ok(session) => {
                let id_key = session.session_id.to_ascii_lowercase();
                if seen_ids.insert(id_key) {
                    report.sessions.push(session);
                } else {
                    let can_quarantine =
                        fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_file());
                    report.blocked_ids.insert(stem_lower);
                    report.warnings.push(CorruptSessionNotice {
                        path,
                        file_name,
                        reason: tr("Duplicate review session ID on disk; original file preserved.")
                            .to_owned(),
                        can_quarantine,
                    });
                }
            }
            Err(reason) => {
                tracing::warn!(path = %path.display(), %reason, "Skipped unreadable client review session");
                let can_quarantine =
                    fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_file());
                report.blocked_ids.insert(stem_lower);
                report.warnings.push(CorruptSessionNotice {
                    path,
                    file_name,
                    reason,
                    can_quarantine,
                });
            }
        }
    }

    sort_sessions(&mut report.sessions);
    report
}

pub(super) fn sort_sessions(sessions: &mut [ReviewSession]) {
    sessions.sort_by(|a, b| {
        b.updated_unix_secs
            .cmp(&a.updated_unix_secs)
            .then_with(|| b.created_unix_secs.cmp(&a.created_unix_secs))
            .then_with(|| a.session_id.cmp(&b.session_id))
    });
}

fn load_single_session(path: &Path, expected_stem: &str) -> Result<ReviewSession, String> {
    let meta = fs::symlink_metadata(path)
        .map_err(|e| tr_format!("Could not inspect review session file: {0}", e))?;
    if !meta.file_type().is_file() {
        return Err(
            tr("Refused non-regular review session entry (directory or symlink).").to_owned(),
        );
    }
    if meta.len() > MAX_SESSION_FILE_BYTES {
        return Err(tr_format!(
            "Review session file exceeds maximum safe size ({0} bytes).",
            MAX_SESSION_FILE_BYTES
        ));
    }
    use std::io::Read as _;
    let mut raw_bytes = Vec::new();
    fs::File::open(path)
        .and_then(|f| {
            f.take(MAX_SESSION_FILE_BYTES + 1)
                .read_to_end(&mut raw_bytes)
        })
        .map_err(|e| tr_format!("Could not read review session file: {0}", e))?;
    if raw_bytes.len() as u64 > MAX_SESSION_FILE_BYTES {
        return Err(tr_format!(
            "Review session file exceeds maximum safe size ({0} bytes).",
            MAX_SESSION_FILE_BYTES
        ));
    }
    let text = String::from_utf8(raw_bytes)
        .map_err(|e| tr_format!("Could not read review session file: {0}", e))?;

    let raw_val: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| tr_format!("Malformed review session JSON: {0}", e))?;
    if let Some(ver) = raw_val.get("schema_version").and_then(|v| v.as_u64())
        && (ver == 0 || ver > u64::from(SESSION_SCHEMA_VERSION))
    {
        return Err(tr_format!(
            "Unsupported review session schema version {0} (max supported: {1}).",
            ver,
            SESSION_SCHEMA_VERSION
        ));
    }

    let session: ReviewSession = serde_json::from_value(raw_val)
        .map_err(|e| tr_format!("Invalid review session structure: {0}", e))?;
    session.validate()?;
    if !session.session_id.eq_ignore_ascii_case(expected_stem) {
        return Err(tr_format!(
            "Session ID \"{0}\" does not match filename stem \"{1}\".",
            session.session_id,
            expected_stem
        ));
    }
    Ok(session)
}

/// Durably saves `session` inside `dir` using atomic temp-file replacement, refusing to
/// overwrite any file stem currently blocked as corrupt/unsupported.
pub(super) fn save_session(
    dir: &Path,
    session: &ReviewSession,
    blocked: &HashSet<String>,
) -> Result<PathBuf, String> {
    let mut normalized = session.clone();
    normalized.schema_version = SESSION_SCHEMA_VERSION;
    normalized.gallery_title = normalized.gallery_title.trim().to_owned();
    normalized.validate()?;

    if blocked.contains(&normalized.session_id.to_ascii_lowercase()) {
        return Err(tr(
            "Refusing to overwrite an unreadable or unsupported review session file with the same ID.",
        )
        .to_owned());
    }

    let path = session_path(dir, &normalized.session_id)?;
    let bytes = serde_json::to_vec_pretty(&normalized)
        .map_err(|e| tr_format!("Could not serialize review session: {0}", e))?;
    atomic_write_bytes(&path, &bytes, Durability::Durable)
        .map_err(|e| tr_format!("Could not save review session to disk: {0}", e))?;
    Ok(path)
}

/// Deletes a validated review session file inside `dir`.
pub(super) fn delete_session(dir: &Path, id: &str) -> Result<bool, String> {
    let path = session_path(dir, id)?;
    match fs::symlink_metadata(&path) {
        Ok(meta) if meta.file_type().is_file() => {
            fs::remove_file(&path)
                .map_err(|e| tr_format!("Could not delete review session file: {0}", e))?;
            Ok(true)
        }
        Ok(_) => Err(tr("Refused to remove non-regular review session entry.").to_owned()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(tr_format!("Could not access review session file: {0}", err)),
    }
}

/// Durably backs up a corrupt/unsupported session file inside `dir` BEFORE removing it.
pub(super) fn quarantine_corrupt_file(
    dir: &Path,
    target: &Path,
) -> Result<Option<PathBuf>, String> {
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| tr("Invalid corrupt review session filename.").to_owned())?;
    if file_stem_for_session(file_name).is_none() {
        return Err(tr("Refused to quarantine a non-review-session file.").to_owned());
    }
    if target.parent() != Some(dir)
        || target
            .components()
            .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(
            tr("Refused to quarantine a file outside the review sessions directory.").to_owned(),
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
