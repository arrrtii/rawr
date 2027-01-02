//! Offline Client Review & Approval gallery exporter, manifest, and feedback validator.
//!
//! Extends RAWr's self-contained static HTML web gallery with client favorites,
//! region-specific annotations (pins and boxes), revision requests, approval decisions,
//! and an offline-downloadable feedback JSON file bound by stable photo IDs and SHA-256
//! digests of the actual exported JPEG files.

use super::review_html::build_client_review_html;
use super::{
    WebGalleryOptions, WebGalleryPhoto, build_download_filename, clean_optional_text,
    encode_resized_rgba8_to_jpeg, fit_within_max_edge,
};
use crate::ExportError;
use image::{ImageBuffer, Rgba};
use rawr_platform::ai_cache::canonicalize_media_identity;
use rawr_platform::{Durability, PublishedFile, atomic_create_new_bytes};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use thiserror::Error;
use tracing::{debug, info};

pub const CLIENT_REVIEW_MANIFEST_SCHEMA_VERSION: u32 = 1;
pub const CLIENT_REVIEW_FEEDBACK_SCHEMA_VERSION: u32 = 1;
pub const CLIENT_REVIEW_FEEDBACK_FORMAT: &str = "rawr_client_review_feedback";
pub const MAX_FEEDBACK_FILE_BYTES: u64 = 8 * 1024 * 1024;
pub const MAX_FEEDBACK_PHOTOS: usize = 10_000;
pub const MAX_ANNOTATIONS_PER_PHOTO: usize = 100;
pub const MAX_COMMENT_CHARS: usize = 2_000;
const MAX_ID_LEN: usize = 64;
const MAX_TEXT_FIELD_CHARS: usize = 200;

/// Client decision for a single photograph in a review round.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewDecision {
    #[default]
    Pending,
    Approved,
    RevisionRequested,
}

impl ReviewDecision {
    pub fn label(self) -> &'static str {
        match self {
            Self::Pending => "Pending",
            Self::Approved => "Approved",
            Self::RevisionRequested => "Revision Requested",
        }
    }
}

/// Geometry mode for a region-specific client annotation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnnotationKind {
    #[default]
    Pin,
    Rect,
}

/// Category tag for a region-specific annotation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnnotationCategory {
    #[default]
    Retouch,
    ColorTone,
    CropFraming,
    General,
}

impl AnnotationCategory {
    pub const ALL: [Self; 4] = [
        Self::Retouch,
        Self::ColorTone,
        Self::CropFraming,
        Self::General,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Retouch => "Retouch",
            Self::ColorTone => "Color / Tone",
            Self::CropFraming => "Crop / Framing",
            Self::General => "General",
        }
    }
}

/// Normalized (`[0.0, 1.0]`) region-specific pin or box annotation left by a client.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegionAnnotation {
    pub id: String,
    #[serde(default)]
    pub kind: AnnotationKind,
    pub x: f32,
    pub y: f32,
    #[serde(default)]
    pub w: f32,
    #[serde(default)]
    pub h: f32,
    #[serde(default)]
    pub category: AnnotationCategory,
    #[serde(default)]
    pub comment: String,
}

/// Export configuration for an offline Client Review & Approval gallery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClientReviewOptions {
    pub gallery: WebGalleryOptions,
    pub session_id: String,
    pub round: u32,
    pub client_name: String,
    pub instructions: String,
    pub created_unix_secs: u64,
}

impl Default for ClientReviewOptions {
    fn default() -> Self {
        Self {
            gallery: WebGalleryOptions {
                title: "Client Review Gallery".to_owned(),
                ..WebGalleryOptions::default()
            },
            session_id: "review_session".to_owned(),
            round: 1,
            client_name: String::new(),
            instructions: "Mark favorites, click or drag on a photo to leave region notes, set Approved or Revision Requested, then click Download Feedback.".to_owned(),
            created_unix_secs: 0,
        }
    }
}

/// Rendered 8-bit sRGB RGBA photo paired with its stable RAWr photo ID.
#[derive(Debug, Clone)]
pub struct ClientReviewPhoto {
    pub photo_id: String,
    pub photo: WebGalleryPhoto,
}

/// Exported photo record persisted in `review_manifest.json` and embedded in `index.html`.
/// Never contains local absolute filesystem paths.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedReviewPhotoRecord {
    pub photo_id: String,
    pub index: usize,
    pub display_name: String,
    pub download_name: String,
    pub image_rel_path: String,
    pub thumb_rel_path: String,
    pub image_sha256: String,
    pub thumb_sha256: String,
    pub width: u32,
    pub height: u32,
    pub thumb_width: u32,
    pub thumb_height: u32,
    pub title: Option<String>,
    pub caption: Option<String>,
    pub exif_summary: Option<String>,
}

/// Public gallery manifest written alongside `index.html` (`review_manifest.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientReviewManifest {
    pub schema_version: u32,
    pub session_id: String,
    pub round: u32,
    pub gallery_title: String,
    pub client_name: String,
    pub created_unix_secs: u64,
    pub items: Vec<ExportedReviewPhotoRecord>,
}

/// Result returned after exporting an offline Client Review gallery.
#[derive(Debug, Clone)]
pub struct ClientReviewExportOutput {
    pub index_html_path: PathBuf,
    pub manifest_path: PathBuf,
    pub manifest: ClientReviewManifest,
}

/// Per-photo feedback record downloaded by a client from the offline gallery.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhotoFeedbackItem {
    pub photo_id: String,
    pub image_rel_path: String,
    pub image_sha256: String,
    #[serde(default)]
    pub display_name: String,
    #[serde(default)]
    pub favorite: bool,
    #[serde(default)]
    pub decision: ReviewDecision,
    #[serde(default)]
    pub comment: String,
    #[serde(default)]
    pub annotations: Vec<RegionAnnotation>,
}

fn default_round() -> u32 {
    1
}

/// Complete client feedback document imported back into RAWr.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClientReviewFeedback {
    pub format: String,
    pub schema_version: u32,
    pub session_id: String,
    #[serde(default = "default_round")]
    pub round: u32,
    #[serde(default)]
    pub gallery_title: String,
    #[serde(default)]
    pub reviewer_name: String,
    #[serde(default)]
    pub submitted_unix_secs: u64,
    #[serde(default)]
    pub general_notes: String,
    #[serde(default)]
    pub photos: Vec<PhotoFeedbackItem>,
}

/// Typed validation and load errors for untrusted client feedback files.
#[derive(Debug, Error)]
pub enum FeedbackParseError {
    #[error("I/O error reading feedback file: {0}")]
    Io(#[from] io::Error),
    #[error("refusing to read non-regular feedback path (directory or symlink): {0}")]
    NonRegularFile(PathBuf),
    #[error("feedback file exceeds maximum safe size ({bytes} bytes > {max_bytes} bytes)")]
    FileTooLarge { bytes: u64, max_bytes: u64 },
    #[error("malformed feedback JSON: {0}")]
    MalformedJson(String),
    #[error("unrecognized feedback format: {0}")]
    InvalidFormat(String),
    #[error("unsupported feedback schema version {found} (max supported: {max_supported})")]
    UnsupportedSchemaVersion { found: u64, max_supported: u32 },
    #[error("invalid feedback data: {0}")]
    Validation(String),
}

/// Computes a deterministic, collision-resistant, path-free stable photo ID (`ph_<24 hex>`)
/// from a photo's canonical local filesystem identity.
pub fn compute_stable_photo_id(source_path: &Path) -> String {
    let canonical = canonicalize_media_identity(source_path);
    let normalized = normalize_identity_string(&canonical);
    let mut payload = Vec::with_capacity(32 + normalized.len());
    payload.extend_from_slice(b"rawr-client-review-photo-v1\0");
    payload.extend_from_slice(normalized.as_bytes());
    let digest = PublishedFile::from_bytes(Path::new(""), &payload).sha256;
    let mut id = String::with_capacity(3 + 24);
    id.push_str("ph_");
    for byte in &digest[..12] {
        use std::fmt::Write as _;
        let _ = write!(id, "{byte:02x}");
    }
    id
}

fn normalize_identity_string(path: &Path) -> String {
    let raw = path.to_string_lossy().replace('\\', "/");
    let trimmed = raw.strip_prefix("//?/").unwrap_or(&raw);
    if cfg!(any(target_os = "windows", target_os = "macos")) {
        trimmed.to_ascii_lowercase()
    } else {
        trimmed.to_owned()
    }
}

/// Formats a 32-byte SHA-256 digest as a 64-character lowercase hexadecimal string.
pub fn format_sha256_hex(digest: &[u8; 32]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Computes the lowercase hex SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = PublishedFile::from_bytes(Path::new(""), bytes).sha256;
    format_sha256_hex(&digest)
}

/// Validates a safe ASCII session ID (`[a-z0-9_-]`, 1..=64 chars, no traversal or OS reserved names).
pub fn validate_session_id(id: &str) -> Result<(), String> {
    if id.is_empty() || id.len() > MAX_ID_LEN {
        return Err("session ID has an invalid length".to_owned());
    }
    if id.starts_with('.') || id.ends_with('.') || id.contains("..") {
        return Err("session ID contains disallowed path characters".to_owned());
    }
    if !id
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
    {
        return Err(
            "session ID must contain only lowercase ASCII letters, digits, '-' or '_'".to_owned(),
        );
    }
    if is_windows_reserved_stem(id) {
        return Err("session ID uses a reserved OS filename".to_owned());
    }
    Ok(())
}

/// Validates a safe stable photo ID (`ph_<hex/alnum>`, 6..=64 chars, strictly ASCII safe).
pub fn validate_photo_id(id: &str) -> Result<(), String> {
    if id.len() < 6 || id.len() > MAX_ID_LEN || !id.starts_with("ph_") {
        return Err(format!("invalid stable photo ID '{id}'"));
    }
    if !id[3..]
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
    {
        return Err(format!(
            "stable photo ID '{id}' contains disallowed characters"
        ));
    }
    Ok(())
}

/// Validates a 64-character lowercase hexadecimal SHA-256 string.
pub fn validate_sha256_hex(hex: &str) -> Result<(), String> {
    if hex.len() != 64
        || !hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err("invalid SHA-256 hex digest".to_owned());
    }
    Ok(())
}

/// Validates a strict gallery-relative exported asset path (`images/photo_XXXX.jpg` or
/// `thumbs/photo_XXXX.jpg`), rejecting traversal, drive prefixes, backslashes, and arbitrary paths.
pub fn validate_exported_rel_path(rel: &str) -> Result<(), String> {
    if rel.is_empty()
        || rel.len() > 64
        || rel.contains('\\')
        || rel.contains(':')
        || rel.contains("..")
        || rel.starts_with('/')
        || rel.bytes().any(|b| b < 0x20 || b == 0x7f)
    {
        return Err(format!("unsafe gallery asset relative path '{rel}'"));
    }
    let Some((dir, file)) = rel.split_once('/') else {
        return Err(format!("gallery asset path missing folder '{rel}'"));
    };
    if file.contains('/') || !matches!(dir, "images" | "thumbs") {
        return Err(format!("gallery asset path outside images/thumbs: '{rel}'"));
    }
    let Some(stem) = file
        .strip_prefix("photo_")
        .and_then(|rest| rest.strip_suffix(".jpg"))
    else {
        return Err(format!("unexpected gallery asset filename '{rel}'"));
    };
    if stem.is_empty() || stem.len() > 10 || !stem.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("invalid gallery asset sequence '{rel}'"));
    }
    Ok(())
}

/// Resolves a validated gallery asset path strictly inside `gallery_dir`, rejecting symlinks,
/// directories, and path traversal escapes.
pub fn resolve_checked_gallery_asset(gallery_dir: &Path, rel_path: &str) -> io::Result<PathBuf> {
    validate_exported_rel_path(rel_path)
        .map_err(|msg| io::Error::new(io::ErrorKind::InvalidInput, msg))?;
    let mut joined = gallery_dir.to_path_buf();
    for segment in rel_path.split('/') {
        let mut comps = Path::new(segment).components();
        match (comps.next(), comps.next()) {
            (Some(Component::Normal(part)), None) => joined.push(part),
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("unsafe relative gallery segment '{segment}'"),
                ));
            }
        }
    }
    let meta = fs::symlink_metadata(&joined)?;
    if !meta.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "gallery asset is not a regular file (directory or symlink): {}",
                joined.display()
            ),
        ));
    }
    let canon_root = fs::canonicalize(gallery_dir)?;
    let canon_file = fs::canonicalize(&joined)?;
    if !canon_file.starts_with(&canon_root) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "gallery asset escaped gallery directory: {}",
                joined.display()
            ),
        ));
    }
    Ok(joined)
}

/// Reads and strictly validates an untrusted client feedback JSON file from disk.
pub fn load_feedback_file(path: &Path) -> Result<ClientReviewFeedback, FeedbackParseError> {
    let meta = fs::symlink_metadata(path)?;
    if !meta.file_type().is_file() {
        return Err(FeedbackParseError::NonRegularFile(path.to_path_buf()));
    }
    if meta.len() > MAX_FEEDBACK_FILE_BYTES {
        return Err(FeedbackParseError::FileTooLarge {
            bytes: meta.len(),
            max_bytes: MAX_FEEDBACK_FILE_BYTES,
        });
    }
    let file = File::open(path)?;
    let mut bytes = Vec::with_capacity((meta.len() as usize).min(64 * 1024));
    file.take(MAX_FEEDBACK_FILE_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_FEEDBACK_FILE_BYTES {
        return Err(FeedbackParseError::FileTooLarge {
            bytes: bytes.len() as u64,
            max_bytes: MAX_FEEDBACK_FILE_BYTES,
        });
    }
    let text = String::from_utf8(bytes)
        .map_err(|e| FeedbackParseError::MalformedJson(format!("file is not valid UTF-8: {e}")))?;
    parse_feedback_json(&text)
}

/// Parses and validates an untrusted client feedback JSON document with strict bounds and
/// schema version checks.
pub fn parse_feedback_json(text: &str) -> Result<ClientReviewFeedback, FeedbackParseError> {
    let raw: serde_json::Value =
        serde_json::from_str(text).map_err(|e| FeedbackParseError::MalformedJson(e.to_string()))?;

    let format_str = raw
        .get("format")
        .and_then(|v| v.as_str())
        .ok_or_else(|| FeedbackParseError::InvalidFormat("missing 'format' field".to_owned()))?;
    if format_str != CLIENT_REVIEW_FEEDBACK_FORMAT {
        return Err(FeedbackParseError::InvalidFormat(format_str.to_owned()));
    }

    let version = raw
        .get("schema_version")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| {
            FeedbackParseError::Validation("missing numeric 'schema_version' field".to_owned())
        })?;
    if version == 0 || version > u64::from(CLIENT_REVIEW_FEEDBACK_SCHEMA_VERSION) {
        return Err(FeedbackParseError::UnsupportedSchemaVersion {
            found: version,
            max_supported: CLIENT_REVIEW_FEEDBACK_SCHEMA_VERSION,
        });
    }

    let mut feedback: ClientReviewFeedback = serde_json::from_value(raw)
        .map_err(|e| FeedbackParseError::MalformedJson(e.to_string()))?;
    validate_and_sanitize_feedback(&mut feedback)?;
    Ok(feedback)
}

fn validate_and_sanitize_feedback(
    feedback: &mut ClientReviewFeedback,
) -> Result<(), FeedbackParseError> {
    validate_session_id(&feedback.session_id).map_err(FeedbackParseError::Validation)?;
    if feedback.round == 0 {
        return Err(FeedbackParseError::Validation(
            "review round must be >= 1".to_owned(),
        ));
    }
    if feedback.photos.len() > MAX_FEEDBACK_PHOTOS {
        return Err(FeedbackParseError::Validation(format!(
            "feedback contains {} photos (limit: {MAX_FEEDBACK_PHOTOS})",
            feedback.photos.len()
        )));
    }
    feedback.gallery_title = sanitize_text(&feedback.gallery_title, MAX_TEXT_FIELD_CHARS, false);
    feedback.reviewer_name = sanitize_text(&feedback.reviewer_name, MAX_TEXT_FIELD_CHARS, false);
    feedback.general_notes = sanitize_text(&feedback.general_notes, MAX_COMMENT_CHARS, true);

    let mut seen_photos = HashSet::with_capacity(feedback.photos.len());
    for item in &mut feedback.photos {
        validate_photo_id(&item.photo_id).map_err(FeedbackParseError::Validation)?;
        if !seen_photos.insert(item.photo_id.clone()) {
            return Err(FeedbackParseError::Validation(format!(
                "duplicate photo_id '{}' in feedback file",
                item.photo_id
            )));
        }
        validate_exported_rel_path(&item.image_rel_path).map_err(FeedbackParseError::Validation)?;
        if !item.image_rel_path.starts_with("images/") {
            return Err(FeedbackParseError::Validation(format!(
                "photo '{}' image_rel_path must point into images/",
                item.photo_id
            )));
        }
        item.image_sha256 = item.image_sha256.trim().to_ascii_lowercase();
        validate_sha256_hex(&item.image_sha256).map_err(|_| {
            FeedbackParseError::Validation(format!(
                "photo '{}' has invalid image_sha256 digest",
                item.photo_id
            ))
        })?;
        item.display_name = sanitize_display_name(&item.display_name);
        item.comment = sanitize_text(&item.comment, MAX_COMMENT_CHARS, true);

        if item.annotations.len() > MAX_ANNOTATIONS_PER_PHOTO {
            return Err(FeedbackParseError::Validation(format!(
                "photo '{}' exceeds maximum annotations ({MAX_ANNOTATIONS_PER_PHOTO})",
                item.photo_id
            )));
        }
        let mut seen_ann = HashSet::with_capacity(item.annotations.len());
        for (ann_idx, ann) in item.annotations.iter_mut().enumerate() {
            validate_and_sanitize_annotation(ann, &item.photo_id, ann_idx, &mut seen_ann)?;
        }
    }
    Ok(())
}

fn validate_and_sanitize_annotation(
    ann: &mut RegionAnnotation,
    photo_id: &str,
    ann_idx: usize,
    seen_ann: &mut HashSet<String>,
) -> Result<(), FeedbackParseError> {
    let cleaned_id = sanitize_annotation_id(&ann.id, ann_idx);
    if !seen_ann.insert(cleaned_id.clone()) {
        return Err(FeedbackParseError::Validation(format!(
            "duplicate annotation ID '{cleaned_id}' on photo '{photo_id}'"
        )));
    }
    ann.id = cleaned_id;
    ann.comment = sanitize_text(&ann.comment, MAX_COMMENT_CHARS, true);

    if !ann.x.is_finite()
        || !ann.y.is_finite()
        || !ann.w.is_finite()
        || !ann.h.is_finite()
        || ann.x < -0.01
        || ann.x > 1.01
        || ann.y < -0.01
        || ann.y > 1.01
    {
        return Err(FeedbackParseError::Validation(format!(
            "annotation '{}' on photo '{}' has out-of-range coordinates",
            ann.id, photo_id
        )));
    }
    ann.x = ann.x.clamp(0.0, 1.0);
    ann.y = ann.y.clamp(0.0, 1.0);
    match ann.kind {
        AnnotationKind::Pin => {
            ann.w = 0.0;
            ann.h = 0.0;
        }
        AnnotationKind::Rect => {
            if ann.w < 0.0 || ann.h < 0.0 || ann.w > 1.01 || ann.h > 1.01 {
                return Err(FeedbackParseError::Validation(format!(
                    "region box '{}' on photo '{}' has invalid dimensions",
                    ann.id, photo_id
                )));
            }
            let max_w = (1.0 - ann.x).max(0.0);
            let max_h = (1.0 - ann.y).max(0.0);
            ann.w = ann.w.clamp(0.0, max_w);
            ann.h = ann.h.clamp(0.0, max_h);
            if ann.w < 0.002 || ann.h < 0.002 {
                return Err(FeedbackParseError::Validation(format!(
                    "region box '{}' on photo '{}' is degenerate",
                    ann.id, photo_id
                )));
            }
        }
    }
    Ok(())
}

/// Exports a self-contained offline Client Review & Approval gallery into `output_dir`,
/// protecting every original in `protected_sources` and enforcing strict atomic no-clobber
/// across `index.html`, `review_manifest.json`, `images/photo_XXXX.jpg`, and
/// `thumbs/photo_XXXX.jpg`.
pub fn export_client_review_gallery_checked(
    options: &ClientReviewOptions,
    photos: &[ClientReviewPhoto],
    output_dir: &Path,
    protected_sources: &[PathBuf],
    cancel: &AtomicBool,
) -> Result<ClientReviewExportOutput, ExportError> {
    check_not_cancelled(cancel)?;
    validate_session_id(&options.session_id).map_err(ExportError::Container)?;
    if options.round == 0 {
        return Err(ExportError::Container(
            "client review round must be >= 1".to_owned(),
        ));
    }
    if photos.is_empty() {
        return Err(ExportError::Container(
            "cannot export client review gallery with zero photos".to_owned(),
        ));
    }

    let mut seen_ids = HashSet::with_capacity(photos.len());
    for item in photos {
        validate_photo_id(&item.photo_id).map_err(ExportError::Container)?;
        if !seen_ids.insert(item.photo_id.as_str()) {
            return Err(ExportError::Container(format!(
                "duplicate stable photo ID '{}' in client review export",
                item.photo_id
            )));
        }
        let photo = &item.photo;
        let expected = (photo.width as usize)
            .checked_mul(photo.height as usize)
            .and_then(|pixels| pixels.checked_mul(4));
        if photo.width == 0 || photo.height == 0 || expected != Some(photo.rgba8.len()) {
            return Err(ExportError::InvalidBuffer {
                width: photo.width,
                height: photo.height,
                expected: expected.unwrap_or(usize::MAX),
                actual: photo.rgba8.len(),
            });
        }
    }

    let images_dir = output_dir.join("images");
    let thumbs_dir = output_dir.join("thumbs");
    let index_path = output_dir.join("index.html");
    let manifest_path = output_dir.join("review_manifest.json");

    let check_dest = |dest: &Path| -> Result<(), ExportError> {
        if protected_sources
            .iter()
            .any(|src| crate::paths_refer_to_same_file(src, dest))
        {
            return Err(ExportError::WouldOverwriteSource(dest.to_path_buf()));
        }
        match fs::symlink_metadata(dest) {
            Ok(_) => Err(ExportError::Io(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!(
                    "refusing to overwrite pre-existing file in client review gallery folder: {}",
                    dest.display()
                ),
            ))),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(err) => Err(ExportError::Io(err)),
        }
    };
    check_dest(&index_path)?;
    check_dest(&manifest_path)?;
    for idx in 0..photos.len() {
        let file_stem = format!("photo_{:04}.jpg", idx + 1);
        check_dest(&images_dir.join(&file_stem))?;
        check_dest(&thumbs_dir.join(&file_stem))?;
    }

    check_not_cancelled(cancel)?;
    let columns = options.gallery.columns.clamp(2, 6);
    let thumb_max_edge = options.gallery.thumb_max_edge.clamp(200, 1600);
    let full_max_edge = options.gallery.full_max_edge.clamp(640, 4096);
    let jpeg_quality = options.gallery.jpeg_quality.clamp(50, 100);

    fs::create_dir_all(&images_dir)?;
    fs::create_dir_all(&thumbs_dir)?;

    debug!(
        session_id = %options.session_id,
        round = options.round,
        photo_count = photos.len(),
        output_dir = %output_dir.display(),
        "starting offline client review gallery export"
    );

    let mut records = Vec::with_capacity(photos.len());
    for (idx, item) in photos.iter().enumerate() {
        check_not_cancelled(cancel)?;
        let photo = &item.photo;
        let file_stem = format!("photo_{:04}.jpg", idx + 1);
        let full_path = images_dir.join(&file_stem);
        let thumb_path = thumbs_dir.join(&file_stem);

        let src_img =
            ImageBuffer::<Rgba<u8>, &[u8]>::from_raw(photo.width, photo.height, &photo.rgba8)
                .ok_or(ExportError::InvalidBuffer {
                    width: photo.width,
                    height: photo.height,
                    expected: (photo.width as usize)
                        .saturating_mul(photo.height as usize)
                        .saturating_mul(4),
                    actual: photo.rgba8.len(),
                })?;

        let (full_w, full_h) = fit_within_max_edge(photo.width, photo.height, full_max_edge);
        let full_jpeg = encode_resized_rgba8_to_jpeg(&src_img, full_w, full_h, jpeg_quality)?;
        let image_sha256 = sha256_hex(&full_jpeg);
        atomic_create_new_bytes(&full_path, &full_jpeg, Durability::Durable)?;

        check_not_cancelled(cancel)?;
        let (thumb_w, thumb_h) = fit_within_max_edge(photo.width, photo.height, thumb_max_edge);
        let thumb_jpeg = encode_resized_rgba8_to_jpeg(&src_img, thumb_w, thumb_h, jpeg_quality)?;
        let thumb_sha256 = sha256_hex(&thumb_jpeg);
        atomic_create_new_bytes(&thumb_path, &thumb_jpeg, Durability::Durable)?;

        let clean_title = clean_optional_text(photo.title.as_deref());
        let clean_caption = clean_optional_text(photo.caption.as_deref());
        let clean_exif = clean_optional_text(photo.exif_summary.as_deref());
        let display_name = sanitize_display_name(&photo.file_name);
        let display_name = if display_name.is_empty() {
            format!("photo_{:04}.jpg", idx + 1)
        } else {
            display_name
        };

        records.push(ExportedReviewPhotoRecord {
            photo_id: item.photo_id.clone(),
            index: idx,
            display_name,
            download_name: build_download_filename(&photo.file_name, idx),
            image_rel_path: format!("images/{file_stem}"),
            thumb_rel_path: format!("thumbs/{file_stem}"),
            image_sha256,
            thumb_sha256,
            width: full_w,
            height: full_h,
            thumb_width: thumb_w,
            thumb_height: thumb_h,
            title: clean_title,
            caption: clean_caption,
            exif_summary: clean_exif,
        });
    }

    check_not_cancelled(cancel)?;
    let manifest = ClientReviewManifest {
        schema_version: CLIENT_REVIEW_MANIFEST_SCHEMA_VERSION,
        session_id: options.session_id.clone(),
        round: options.round,
        gallery_title: sanitize_text(&options.gallery.title, MAX_TEXT_FIELD_CHARS, false),
        client_name: sanitize_text(&options.client_name, MAX_TEXT_FIELD_CHARS, false),
        created_unix_secs: options.created_unix_secs,
        items: records,
    };

    let manifest_bytes = serde_json::to_vec_pretty(&manifest)
        .map_err(|e| ExportError::Container(format!("failed to serialize review manifest: {e}")))?;
    atomic_create_new_bytes(&manifest_path, &manifest_bytes, Durability::Durable)?;

    check_not_cancelled(cancel)?;
    let html = build_client_review_html(options, columns, &manifest);
    atomic_create_new_bytes(&index_path, html.as_bytes(), Durability::Durable)?;

    info!(
        path = %index_path.display(),
        session_id = %manifest.session_id,
        round = manifest.round,
        photo_count = manifest.items.len(),
        "offline client review gallery export completed"
    );

    Ok(ClientReviewExportOutput {
        index_html_path: index_path,
        manifest_path,
        manifest,
    })
}

fn check_not_cancelled(cancel: &AtomicBool) -> Result<(), ExportError> {
    if cancel.load(Ordering::Acquire) {
        Err(ExportError::Io(io::Error::new(
            io::ErrorKind::Interrupted,
            "client review gallery export cancelled",
        )))
    } else {
        Ok(())
    }
}

fn sanitize_display_name(raw: &str) -> String {
    let base = raw.rsplit(['/', '\\']).next().unwrap_or(raw);
    sanitize_text(base, 120, false)
}

fn sanitize_annotation_id(raw: &str, idx: usize) -> String {
    let filtered: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .take(48)
        .collect();
    if filtered.is_empty() {
        format!("ann_{}", idx + 1)
    } else {
        filtered
    }
}

fn sanitize_text(input: &str, max_chars: usize, allow_newlines: bool) -> String {
    let mut out = String::with_capacity(input.len().min(max_chars));
    let mut count = 0usize;
    for ch in input.chars() {
        if count >= max_chars {
            break;
        }
        if ch == '\r' {
            continue;
        }
        if ch.is_control() && !(allow_newlines && matches!(ch, '\n' | '\t')) {
            continue;
        }
        out.push(ch);
        count += 1;
    }
    out.trim().to_owned()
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
