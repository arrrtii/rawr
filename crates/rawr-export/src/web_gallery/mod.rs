//! Self-contained static HTML5 web gallery exporter.
//!
//! Generates a zero-CDN, responsive CSS Grid photo gallery (`index.html`) along with
//! aspect-fitted Lanczos3-resized full-resolution JPEGs (`images/photo_0001.jpg`, ...)
//! and thumbnail JPEGs (`thumbs/photo_0001.jpg`, ...) plus an accessible inline vanilla
//! JavaScript lightbox viewer.

mod html;
pub mod review;
mod review_html;
mod review_script;
#[cfg(test)]
mod tests;

pub use review::{
    AnnotationCategory, AnnotationKind, CLIENT_REVIEW_FEEDBACK_FORMAT,
    CLIENT_REVIEW_FEEDBACK_SCHEMA_VERSION, CLIENT_REVIEW_MANIFEST_SCHEMA_VERSION,
    ClientReviewExportOutput, ClientReviewFeedback, ClientReviewManifest, ClientReviewOptions,
    ClientReviewPhoto, ExportedReviewPhotoRecord, FeedbackParseError, MAX_ANNOTATIONS_PER_PHOTO,
    MAX_COMMENT_CHARS, MAX_FEEDBACK_FILE_BYTES, MAX_FEEDBACK_PHOTOS, PhotoFeedbackItem,
    RegionAnnotation, ReviewDecision, compute_stable_photo_id,
    export_client_review_gallery_checked, format_sha256_hex, load_feedback_file,
    parse_feedback_json, resolve_checked_gallery_asset, sha256_hex, validate_exported_rel_path,
    validate_photo_id, validate_session_id, validate_sha256_hex,
};

use crate::ExportError;
use html::build_gallery_html;
use image::codecs::jpeg::JpegEncoder;
use image::imageops::{FilterType, resize};
use image::{ExtendedColorType, ImageBuffer, Rgba};
use rawr_platform::{Durability, atomic_create_new_bytes};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use tracing::{debug, info};

/// Visual theme for the exported static HTML web gallery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum WebGalleryTheme {
    #[default]
    Darkroom,
    MinimalWhite,
    GalleryCharcoal,
}

impl WebGalleryTheme {
    /// All supported gallery themes in display order.
    pub const ALL: [Self; 3] = [Self::Darkroom, Self::MinimalWhite, Self::GalleryCharcoal];

    /// Human-readable theme label for UI selectors.
    pub fn label(self) -> &'static str {
        match self {
            Self::Darkroom => "Darkroom",
            Self::MinimalWhite => "Minimal White",
            Self::GalleryCharcoal => "Gallery Charcoal",
        }
    }

    fn slug(self) -> &'static str {
        match self {
            Self::Darkroom => "darkroom",
            Self::MinimalWhite => "minimal-white",
            Self::GalleryCharcoal => "gallery-charcoal",
        }
    }

    fn css_variables(self) -> &'static str {
        match self {
            Self::Darkroom => {
                "--bg: #0e0f12;\n\
                 --surface: #17191f;\n\
                 --surface-elevated: #22262f;\n\
                 --border: rgba(255, 255, 255, 0.08);\n\
                 --text: #f3f4f6;\n\
                 --text-muted: #9ba3b4;\n\
                 --accent: #e0a458;\n\
                 --pill-bg: rgba(255, 255, 255, 0.07);\n\
                 --card-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);\n\
                 --lightbox-bg: rgba(7, 8, 10, 0.96);"
            }
            Self::MinimalWhite => {
                "--bg: #fafafa;\n\
                 --surface: #ffffff;\n\
                 --surface-elevated: #f2f4f7;\n\
                 --border: rgba(15, 23, 42, 0.09);\n\
                 --text: #141821;\n\
                 --text-muted: #5a6475;\n\
                 --accent: #1d4ed8;\n\
                 --pill-bg: rgba(15, 23, 42, 0.06);\n\
                 --card-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);\n\
                 --lightbox-bg: rgba(12, 14, 18, 0.95);"
            }
            Self::GalleryCharcoal => {
                "--bg: #1e2024;\n\
                 --surface: #272a30;\n\
                 --surface-elevated: #32363e;\n\
                 --border: rgba(255, 255, 255, 0.10);\n\
                 --text: #eceef2;\n\
                 --text-muted: #aeb4c0;\n\
                 --accent: #7cb7ff;\n\
                 --pill-bg: rgba(255, 255, 255, 0.09);\n\
                 --card-shadow: 0 10px 28px rgba(0, 0, 0, 0.35);\n\
                 --lightbox-bg: rgba(16, 18, 22, 0.96);"
            }
        }
    }
}

/// Configuration options for [`export_html_web_gallery`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct WebGalleryOptions {
    pub title: String,
    pub subtitle: String,
    pub photographer: String,
    pub theme: WebGalleryTheme,
    /// Number of desktop grid columns (clamped to `2..=6`).
    pub columns: u8,
    /// Maximum long-edge dimension in pixels for thumbnails (clamped to `200..=1600`).
    pub thumb_max_edge: u32,
    /// Maximum long-edge dimension in pixels for full-view JPEGs (clamped to `640..=4096`).
    pub full_max_edge: u32,
    /// Baseline JPEG quality (clamped to `50..=100`).
    pub jpeg_quality: u8,
    pub show_exif: bool,
    pub show_captions: bool,
    pub allow_download: bool,
}

impl Default for WebGalleryOptions {
    fn default() -> Self {
        Self {
            title: "Photo Gallery".to_owned(),
            subtitle: String::new(),
            photographer: String::new(),
            theme: WebGalleryTheme::Darkroom,
            columns: 3,
            thumb_max_edge: 600,
            full_max_edge: 2048,
            jpeg_quality: 88,
            show_exif: true,
            show_captions: true,
            allow_download: false,
        }
    }
}

/// A rendered 8-bit sRGB RGBA photo input for static HTML web gallery export.
#[derive(Debug, Clone)]
pub struct WebGalleryPhoto {
    pub file_name: String,
    pub title: Option<String>,
    pub caption: Option<String>,
    pub exif_summary: Option<String>,
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

struct RenderedGalleryEntry {
    index: usize,
    full_rel_path: String,
    thumb_rel_path: String,
    thumb_width: u32,
    thumb_height: u32,
    download_name: String,
    alt_text: String,
    title: Option<String>,
    caption: Option<String>,
    exif_summary: Option<String>,
}

/// Exports a self-contained static HTML5 web gallery into `output_dir`.
///
/// Creates:
/// - `output_dir/index.html`
/// - `output_dir/images/photo_0001.jpg`, ...
/// - `output_dir/thumbs/photo_0001.jpg`, ...
///
/// Returns the path to the generated `index.html`.
pub fn export_html_web_gallery(
    options: &WebGalleryOptions,
    photos: &[WebGalleryPhoto],
    output_dir: &Path,
) -> Result<PathBuf, ExportError> {
    export_html_web_gallery_checked(options, photos, output_dir, &[])
}

/// Like [`export_html_web_gallery`], verifying before creating or writing any file that none
/// of the generated gallery outputs (`index.html`, `images/photo_XXXX.jpg`,
/// `thumbs/photo_XXXX.jpg`) would overwrite any original photograph in `protected_sources`.
pub fn export_html_web_gallery_checked(
    options: &WebGalleryOptions,
    photos: &[WebGalleryPhoto],
    output_dir: &Path,
    protected_sources: &[PathBuf],
) -> Result<PathBuf, ExportError> {
    if photos.is_empty() {
        return Err(ExportError::Container(
            "cannot export web gallery with zero photos".to_owned(),
        ));
    }

    let images_dir = output_dir.join("images");
    let thumbs_dir = output_dir.join("thumbs");
    let index_path = output_dir.join("index.html");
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
                    "refusing to overwrite pre-existing file in web gallery output directory: {}",
                    dest.display()
                ),
            ))),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(err) => Err(ExportError::Io(err)),
        }
    };
    check_dest(&index_path)?;
    for idx in 0..photos.len() {
        let file_stem = format!("photo_{:04}.jpg", idx + 1);
        check_dest(&images_dir.join(&file_stem))?;
        check_dest(&thumbs_dir.join(&file_stem))?;
    }

    for photo in photos {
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

    let columns = options.columns.clamp(2, 6);
    let thumb_max_edge = options.thumb_max_edge.clamp(200, 1600);
    let full_max_edge = options.full_max_edge.clamp(640, 4096);
    let jpeg_quality = options.jpeg_quality.clamp(50, 100);

    fs::create_dir_all(&images_dir)?;
    fs::create_dir_all(&thumbs_dir)?;

    debug!(
        photo_count = photos.len(),
        theme = options.theme.label(),
        columns,
        thumb_max_edge,
        full_max_edge,
        jpeg_quality,
        output_dir = %output_dir.display(),
        "starting static HTML web gallery export"
    );

    let entries: Vec<RenderedGalleryEntry> = photos
        .par_iter()
        .enumerate()
        .map(|(idx, photo)| {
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

            // Encode full-resolution JPEG (aspect-preserving, no upscaling) with strict no-clobber.
            let (full_w, full_h) = fit_within_max_edge(photo.width, photo.height, full_max_edge);
            let full_jpeg = encode_resized_rgba8_to_jpeg(&src_img, full_w, full_h, jpeg_quality)?;
            atomic_create_new_bytes(&full_path, &full_jpeg, Durability::Durable)?;

            // Encode thumbnail JPEG (aspect-preserving, no upscaling) with strict no-clobber.
            let (thumb_w, thumb_h) = fit_within_max_edge(photo.width, photo.height, thumb_max_edge);
            let thumb_jpeg =
                encode_resized_rgba8_to_jpeg(&src_img, thumb_w, thumb_h, jpeg_quality)?;
            atomic_create_new_bytes(&thumb_path, &thumb_jpeg, Durability::Durable)?;

            let clean_title = clean_optional_text(photo.title.as_deref());
            let clean_caption = clean_optional_text(photo.caption.as_deref());
            let clean_exif = clean_optional_text(photo.exif_summary.as_deref());
            let alt_text = clean_title
                .clone()
                .or_else(|| clean_optional_text(Some(photo.file_name.as_str())))
                .unwrap_or_else(|| format!("Photo {}", idx + 1));

            Ok(RenderedGalleryEntry {
                index: idx,
                full_rel_path: format!("images/{file_stem}"),
                thumb_rel_path: format!("thumbs/{file_stem}"),
                thumb_width: thumb_w,
                thumb_height: thumb_h,
                download_name: build_download_filename(&photo.file_name, idx),
                alt_text,
                title: clean_title,
                caption: clean_caption,
                exif_summary: clean_exif,
            })
        })
        .collect::<Result<Vec<_>, ExportError>>()?;

    let html = build_gallery_html(options, columns, &entries);
    atomic_create_new_bytes(&index_path, html.as_bytes(), Durability::Durable)?;

    info!(
        path = %index_path.display(),
        photo_count = entries.len(),
        "static HTML web gallery export completed"
    );

    Ok(index_path)
}

/// Computes aspect-preserving target dimensions bounded by `max_edge` without upscaling.
fn fit_within_max_edge(width: u32, height: u32, max_edge: u32) -> (u32, u32) {
    let long_edge = width.max(height);
    if long_edge <= max_edge || max_edge == 0 {
        return (width, height);
    }
    let scale = f64::from(max_edge) / f64::from(long_edge);
    if width >= height {
        (
            max_edge.max(1),
            ((f64::from(height) * scale).round() as u32).max(1),
        )
    } else {
        (
            ((f64::from(width) * scale).round() as u32).max(1),
            max_edge.max(1),
        )
    }
}

fn encode_resized_rgba8_to_jpeg(
    src: &ImageBuffer<Rgba<u8>, &[u8]>,
    target_w: u32,
    target_h: u32,
    quality: u8,
) -> Result<Vec<u8>, ExportError> {
    let rgb8 = if target_w != src.width() || target_h != src.height() {
        let resized = resize(src, target_w, target_h, FilterType::Lanczos3);
        rgba8_to_rgb8(resized.as_raw())
    } else {
        rgba8_to_rgb8(src.as_raw())
    };

    let mut out = Vec::new();
    let mut encoder = JpegEncoder::new_with_quality(&mut out, quality);
    encoder.encode(&rgb8, target_w, target_h, ExtendedColorType::Rgb8)?;
    Ok(out)
}

fn rgba8_to_rgb8(rgba8: &[u8]) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((rgba8.len() / 4) * 3);
    for px in rgba8.as_chunks::<4>().0 {
        rgb.extend_from_slice(&px[0..3]);
    }
    rgb
}

fn clean_optional_text(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

fn build_download_filename(original_name: &str, idx: usize) -> String {
    let stem = Path::new(original_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty());

    match stem {
        Some(stem) => format!("{stem}.jpg"),
        None => format!("photo_{:04}.jpg", idx + 1),
    }
}
