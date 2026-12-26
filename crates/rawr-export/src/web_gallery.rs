//! Self-contained static HTML5 web gallery exporter.
//!
//! Generates a zero-CDN, responsive CSS Grid photo gallery (`index.html`) along with
//! aspect-fitted Lanczos3-resized full-resolution JPEGs (`images/photo_0001.jpg`, ...)
//! and thumbnail JPEGs (`thumbs/photo_0001.jpg`, ...) plus an accessible inline vanilla
//! JavaScript lightbox viewer.

use crate::{ExportError, write_file_atomic};
use image::codecs::jpeg::JpegEncoder;
use image::imageops::{FilterType, resize};
use image::{ExtendedColorType, ImageBuffer, Rgba};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::fs;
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
    if photos.is_empty() {
        return Err(ExportError::Container(
            "cannot export web gallery with zero photos".to_owned(),
        ));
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

    let images_dir = output_dir.join("images");
    let thumbs_dir = output_dir.join("thumbs");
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

            // Encode full-resolution JPEG (aspect-preserving, no upscaling).
            let (full_w, full_h) = fit_within_max_edge(photo.width, photo.height, full_max_edge);
            let full_jpeg = encode_resized_rgba8_to_jpeg(&src_img, full_w, full_h, jpeg_quality)?;
            write_file_atomic(&full_path, &full_jpeg)?;

            // Encode thumbnail JPEG (aspect-preserving, no upscaling).
            let (thumb_w, thumb_h) = fit_within_max_edge(photo.width, photo.height, thumb_max_edge);
            let thumb_jpeg =
                encode_resized_rgba8_to_jpeg(&src_img, thumb_w, thumb_h, jpeg_quality)?;
            write_file_atomic(&thumb_path, &thumb_jpeg)?;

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
    let index_path = output_dir.join("index.html");
    write_file_atomic(&index_path, html.as_bytes())?;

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

/// Strictly escapes HTML special characters (`&`, `<`, `>`, `"`, `'`) to prevent XSS.
fn escape_html(input: &str) -> String {
    let mut escaped = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => escaped.push_str("&amp;"),
            '<' => escaped.push_str("&lt;"),
            '>' => escaped.push_str("&gt;"),
            '"' => escaped.push_str("&quot;"),
            '\'' => escaped.push_str("&#39;"),
            other => escaped.push(other),
        }
    }
    escaped
}

fn build_gallery_html(
    options: &WebGalleryOptions,
    columns: u8,
    entries: &[RenderedGalleryEntry],
) -> String {
    let escaped_title = escape_html(&options.title);
    let page_title = if options.title.trim().is_empty() {
        "Photo Gallery".to_owned()
    } else {
        escaped_title.clone()
    };
    let clean_subtitle = clean_optional_text(Some(&options.subtitle));
    let clean_photographer = clean_optional_text(Some(&options.photographer));
    let total_count = entries.len();
    let count_label = if total_count == 1 {
        "1 photograph".to_owned()
    } else {
        format!("{total_count} photographs")
    };

    let mut html = String::with_capacity(8192 + entries.len() * 512);
    let theme_slug = options.theme.slug();
    let theme_vars = options.theme.css_variables();

    let _ = writeln!(
        html,
        r#"<!DOCTYPE html>
<html lang="en" data-theme="{theme_slug}">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{page_title}</title>
  <style>
    :root {{
      --cols: {columns};
      {theme_vars}
      --radius: 10px;
      --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }}

    *, *::before, *::after {{
      box-sizing: border-box;
    }}

    html, body {{
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--font-sans);
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }}

    body.lightbox-open {{
      overflow: hidden;
    }}

    .page-shell {{
      max-width: 1480px;
      margin: 0 auto;
      padding: clamp(1.5rem, 3vw, 3rem) clamp(1rem, 3vw, 2.5rem) 4rem;
    }}

    .gallery-header {{
      margin-bottom: clamp(1.5rem, 3vw, 2.75rem);
      padding-bottom: 1.5rem;
      border-bottom: 1px solid var(--border);
    }}

    .gallery-title {{
      margin: 0;
      font-size: clamp(1.75rem, 3.2vw, 2.65rem);
      font-weight: 600;
      letter-spacing: -0.02em;
      line-height: 1.15;
    }}

    .gallery-subtitle {{
      margin: 0.65rem 0 0;
      max-width: 68ch;
      color: var(--text-muted);
      font-size: 1.05rem;
    }}

    .gallery-meta {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.5rem 1.25rem;
      margin-top: 1rem;
      color: var(--text-muted);
      font-size: 0.9rem;
    }}

    .gallery-meta strong {{
      color: var(--text);
      font-weight: 500;
    }}

    .gallery-grid {{
      display: grid;
      grid-template-columns: repeat(var(--cols), minmax(0, 1fr));
      gap: 1.25rem;
      align-items: start;
    }}

    @media (max-width: 1024px) {{
      .gallery-grid {{
        grid-template-columns: repeat(3, minmax(0, 1fr));
      }}
    }}

    @media (max-width: 720px) {{
      .gallery-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.85rem;
      }}
    }}

    @media (max-width: 480px) {{
      .gallery-grid {{
        grid-template-columns: 1fr;
      }}
    }}

    .photo-card {{
      margin: 0;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      overflow: hidden;
      box-shadow: var(--card-shadow);
      transition: transform 0.2s ease, border-color 0.2s ease;
    }}

    .photo-card:hover {{
      transform: translateY(-2px);
      border-color: var(--accent);
    }}

    .photo-trigger {{
      display: block;
      width: 100%;
      padding: 0;
      border: 0;
      background: var(--surface-elevated);
      cursor: pointer;
      overflow: hidden;
      text-align: left;
    }}

    .photo-trigger:focus-visible {{
      outline: 2px solid var(--accent);
      outline-offset: -2px;
    }}

    .photo-trigger img {{
      display: block;
      width: 100%;
      height: auto;
      aspect-ratio: 3 / 2;
      object-fit: cover;
      transition: transform 0.35s ease;
    }}

    .photo-card:hover .photo-trigger img {{
      transform: scale(1.025);
    }}

    .photo-details {{
      padding: 0.85rem 1rem 1rem;
      display: flex;
      flex-direction: column;
      gap: 0.45rem;
    }}

    .photo-title {{
      margin: 0;
      font-size: 0.96rem;
      font-weight: 600;
      color: var(--text);
      word-break: break-word;
    }}

    .photo-caption {{
      margin: 0;
      font-size: 0.87rem;
      color: var(--text-muted);
      word-break: break-word;
    }}

    .exif-pill {{
      display: inline-block;
      align-self: flex-start;
      padding: 0.22rem 0.58rem;
      border-radius: 999px;
      background: var(--pill-bg);
      border: 1px solid var(--border);
      color: var(--text-muted);
      font-family: var(--font-mono);
      font-size: 0.74rem;
      line-height: 1.35;
      word-break: break-word;
    }}

    .gallery-footer {{
      margin-top: 3rem;
      padding-top: 1.25rem;
      border-top: 1px solid var(--border);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 0.5rem 1rem;
      color: var(--text-muted);
      font-size: 0.84rem;
    }}

    .lightbox {{
      position: fixed;
      inset: 0;
      z-index: 1000;
      display: none;
      flex-direction: column;
      background: var(--lightbox-bg);
      color: #f4f6fa;
      backdrop-filter: blur(8px);
    }}

    .lightbox.is-open {{
      display: flex;
    }}

    .lb-topbar {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0.9rem 1.25rem;
      gap: 1rem;
      flex-shrink: 0;
    }}

    .lb-counter {{
      font-family: var(--font-mono);
      font-size: 0.88rem;
      color: rgba(244, 246, 250, 0.8);
      padding: 0.25rem 0.65rem;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.08);
    }}

    .lb-actions {{
      display: flex;
      align-items: center;
      gap: 0.65rem;
    }}

    .lb-btn, .lb-download {{
      appearance: none;
      border: 1px solid rgba(255, 255, 255, 0.16);
      background: rgba(255, 255, 255, 0.08);
      color: #f4f6fa;
      border-radius: 8px;
      padding: 0.45rem 0.85rem;
      font-family: var(--font-sans);
      font-size: 0.88rem;
      font-weight: 500;
      cursor: pointer;
      text-decoration: none;
      transition: background 0.15s ease, border-color 0.15s ease;
    }}

    .lb-btn:hover, .lb-download:hover {{
      background: rgba(255, 255, 255, 0.18);
      border-color: rgba(255, 255, 255, 0.34);
    }}

    .lb-stage {{
      position: relative;
      flex: 1 1 auto;
      min-height: 0;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 0.5rem 4.25rem;
    }}

    .lb-stage img {{
      max-width: 100%;
      max-height: 100%;
      width: auto;
      height: auto;
      object-fit: contain;
      border-radius: 4px;
      box-shadow: 0 20px 60px rgba(0, 0, 0, 0.65);
      user-select: none;
    }}

    .lb-nav {{
      position: absolute;
      top: 50%;
      transform: translateY(-50%);
      width: 2.75rem;
      height: 2.75rem;
      padding: 0;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-size: 1.5rem;
      line-height: 1;
      border-radius: 999px;
    }}

    .lb-prev {{
      left: 1rem;
    }}

    .lb-next {{
      right: 1rem;
    }}

    .lb-footer {{
      flex-shrink: 0;
      padding: 0.85rem 1.5rem 1.25rem;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 0.65rem 1.25rem;
      border-top: 1px solid rgba(255, 255, 255, 0.1);
      background: rgba(0, 0, 0, 0.28);
    }}

    .lb-text {{
      display: flex;
      flex-direction: column;
      gap: 0.25rem;
      min-width: 0;
    }}

    .lb-title {{
      margin: 0;
      font-size: 1rem;
      font-weight: 600;
      color: #f4f6fa;
    }}

    .lb-caption {{
      margin: 0;
      font-size: 0.9rem;
      color: rgba(244, 246, 250, 0.78);
    }}

    .lb-exif {{
      display: inline-block;
      padding: 0.28rem 0.7rem;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.1);
      border: 1px solid rgba(255, 255, 255, 0.14);
      color: rgba(244, 246, 250, 0.88);
      font-family: var(--font-mono);
      font-size: 0.78rem;
    }}

    .is-hidden {{
      display: none !important;
    }}

    @media (max-width: 640px) {{
      .lb-stage {{
        padding: 0.5rem 0.75rem;
      }}
      .lb-nav {{
        width: 2.35rem;
        height: 2.35rem;
      }}
      .lb-prev {{
        left: 0.5rem;
      }}
      .lb-next {{
        right: 0.5rem;
      }}
    }}
  </style>
</head>
<body>
  <div class="page-shell">
    <header class="gallery-header">
      <h1 class="gallery-title">{escaped_title}</h1>"#
    );

    if let Some(subtitle) = &clean_subtitle {
        let _ = writeln!(
            html,
            "      <p class=\"gallery-subtitle\">{}</p>",
            escape_html(subtitle)
        );
    }

    html.push_str("      <div class=\"gallery-meta\">\n");
    if let Some(photographer) = &clean_photographer {
        let _ = writeln!(
            html,
            "        <span>By <strong>{}</strong></span>",
            escape_html(photographer)
        );
    }
    let _ = writeln!(html, "        <span>{count_label}</span>");
    html.push_str(
        "      </div>\n    </header>\n\n    <main class=\"gallery-grid\" id=\"gallery-grid\">\n",
    );

    for entry in entries {
        let escaped_alt = escape_html(&entry.alt_text);
        let escaped_download = escape_html(&entry.download_name);
        let title_for_display = if options.show_captions {
            entry.title.as_deref()
        } else {
            None
        };
        let caption_for_display = if options.show_captions {
            entry.caption.as_deref()
        } else {
            None
        };
        let exif_for_display = if options.show_exif {
            entry.exif_summary.as_deref()
        } else {
            None
        };

        let escaped_item_title = title_for_display.map(escape_html).unwrap_or_default();
        let escaped_item_caption = caption_for_display.map(escape_html).unwrap_or_default();
        let escaped_item_exif = exif_for_display.map(escape_html).unwrap_or_default();

        let _ = writeln!(
            html,
            "      <figure class=\"photo-card\">\n\
        <button type=\"button\" class=\"photo-trigger\" data-index=\"{}\" data-full=\"{}\" data-download=\"{}\" data-alt=\"{}\" data-title=\"{}\" data-caption=\"{}\" data-exif=\"{}\" aria-label=\"View {}\">\n\
          <img src=\"{}\" alt=\"{}\" width=\"{}\" height=\"{}\" loading=\"lazy\" decoding=\"async\">\n\
        </button>",
            entry.index,
            entry.full_rel_path,
            escaped_download,
            escaped_alt,
            escaped_item_title,
            escaped_item_caption,
            escaped_item_exif,
            escaped_alt,
            entry.thumb_rel_path,
            escaped_alt,
            entry.thumb_width,
            entry.thumb_height
        );

        if title_for_display.is_some()
            || caption_for_display.is_some()
            || exif_for_display.is_some()
        {
            html.push_str("        <figcaption class=\"photo-details\">\n");
            if !escaped_item_title.is_empty() {
                let _ = writeln!(
                    html,
                    "          <p class=\"photo-title\">{escaped_item_title}</p>"
                );
            }
            if !escaped_item_caption.is_empty() {
                let _ = writeln!(
                    html,
                    "          <p class=\"photo-caption\">{escaped_item_caption}</p>"
                );
            }
            if !escaped_item_exif.is_empty() {
                let _ = writeln!(
                    html,
                    "          <span class=\"exif-pill\">{escaped_item_exif}</span>"
                );
            }
            html.push_str("        </figcaption>\n");
        }
        html.push_str("      </figure>\n");
    }

    html.push_str("    </main>\n\n    <footer class=\"gallery-footer\">\n");
    if let Some(photographer) = &clean_photographer {
        let _ = writeln!(
            html,
            "      <span>&copy; {}</span>",
            escape_html(photographer)
        );
    }
    html.push_str("      <span>Generated with rawr</span>\n    </footer>\n  </div>\n\n");

    let download_markup = if options.allow_download {
        "        <a id=\"lb-download\" class=\"lb-download\" href=\"#\" download>Download</a>\n"
    } else {
        ""
    };

    let _ = write!(
        html,
        r#"  <div id="lightbox" class="lightbox" role="dialog" aria-modal="true" aria-hidden="true" aria-label="Image viewer">
    <div class="lb-topbar">
      <span id="lb-counter" class="lb-counter">1 / {total_count}</span>
      <div class="lb-actions">
{download_markup}        <button type="button" id="lb-close" class="lb-btn" aria-label="Close lightbox">&times; Close</button>
      </div>
    </div>
    <div id="lb-stage" class="lb-stage">
      <button type="button" id="lb-prev" class="lb-btn lb-nav lb-prev" aria-label="Previous photo">&#8249;</button>
      <img id="lb-img" src="" alt="">
      <button type="button" id="lb-next" class="lb-btn lb-nav lb-next" aria-label="Next photo">&#8250;</button>
    </div>
    <div id="lb-footer" class="lb-footer">
      <div class="lb-text">
        <p id="lb-title" class="lb-title"></p>
        <p id="lb-caption" class="lb-caption"></p>
      </div>
      <span id="lb-exif" class="lb-exif"></span>
    </div>
  </div>

  <script>
    (function () {{
      var triggers = Array.prototype.slice.call(document.querySelectorAll('.photo-trigger'));
      if (!triggers.length) {{
        return;
      }}

      var lightbox = document.getElementById('lightbox');
      var stage = document.getElementById('lb-stage');
      var imgEl = document.getElementById('lb-img');
      var counterEl = document.getElementById('lb-counter');
      var titleEl = document.getElementById('lb-title');
      var captionEl = document.getElementById('lb-caption');
      var exifEl = document.getElementById('lb-exif');
      var footerEl = document.getElementById('lb-footer');
      var downloadEl = document.getElementById('lb-download');
      var prevBtn = document.getElementById('lb-prev');
      var nextBtn = document.getElementById('lb-next');
      var closeBtn = document.getElementById('lb-close');

      var currentIndex = 0;
      var lastTrigger = null;

      function setOptionalText(el, value) {{
        if (value && value.length > 0) {{
          el.textContent = value;
          el.classList.remove('is-hidden');
          return true;
        }}
        el.textContent = '';
        el.classList.add('is-hidden');
        return false;
      }}

      function preload(idx) {{
        var normalized = (idx + triggers.length) % triggers.length;
        var src = triggers[normalized].dataset.full;
        if (src) {{
          var pre = new Image();
          pre.src = src;
        }}
      }}

      function render(idx) {{
        currentIndex = (idx + triggers.length) % triggers.length;
        var item = triggers[currentIndex];
        imgEl.src = item.dataset.full || '';
        imgEl.alt = item.dataset.alt || '';
        counterEl.textContent = (currentIndex + 1) + ' / ' + triggers.length;

        var hasTitle = setOptionalText(titleEl, item.dataset.title || '');
        var hasCaption = setOptionalText(captionEl, item.dataset.caption || '');
        var hasExif = setOptionalText(exifEl, item.dataset.exif || '');
        footerEl.classList.toggle('is-hidden', !(hasTitle || hasCaption || hasExif));

        if (downloadEl) {{
          downloadEl.href = item.dataset.full || '#';
          downloadEl.setAttribute('download', item.dataset.download || 'photo.jpg');
        }}

        if (triggers.length > 1) {{
          preload(currentIndex + 1);
          preload(currentIndex - 1);
        }}
      }}

      function openLightbox(idx, triggerEl) {{
        lastTrigger = triggerEl || triggers[idx];
        render(idx);
        lightbox.classList.add('is-open');
        lightbox.setAttribute('aria-hidden', 'false');
        document.body.classList.add('lightbox-open');
        closeBtn.focus();
      }}

      function closeLightbox() {{
        if (!lightbox.classList.contains('is-open')) {{
          return;
        }}
        lightbox.classList.remove('is-open');
        lightbox.setAttribute('aria-hidden', 'true');
        document.body.classList.remove('lightbox-open');
        if (lastTrigger && typeof lastTrigger.focus === 'function') {{
          lastTrigger.focus();
        }}
      }}

      triggers.forEach(function (btn, idx) {{
        btn.addEventListener('click', function () {{
          openLightbox(idx, btn);
        }});
      }});

      prevBtn.addEventListener('click', function (ev) {{
        ev.stopPropagation();
        render(currentIndex - 1);
      }});

      nextBtn.addEventListener('click', function (ev) {{
        ev.stopPropagation();
        render(currentIndex + 1);
      }});

      closeBtn.addEventListener('click', function () {{
        closeLightbox();
      }});

      lightbox.addEventListener('click', function (ev) {{
        if (ev.target === lightbox || ev.target === stage) {{
          closeLightbox();
        }}
      }});

      document.addEventListener('keydown', function (ev) {{
        if (!lightbox.classList.contains('is-open')) {{
          return;
        }}
        if (ev.key === 'Escape') {{
          ev.preventDefault();
          closeLightbox();
        }} else if (ev.key === 'ArrowLeft') {{
          ev.preventDefault();
          render(currentIndex - 1);
        }} else if (ev.key === 'ArrowRight') {{
          ev.preventDefault();
          render(currentIndex + 1);
        }}
      }});
    }})();
  </script>
</body>
</html>
"#
    );

    html
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

    fn temp_test_dir(prefix: &str) -> PathBuf {
        let seq = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rawr_web_gallery_{prefix}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn make_rgba8_photo(
        file_name: &str,
        width: u32,
        height: u32,
        title: Option<&str>,
        caption: Option<&str>,
        exif_summary: Option<&str>,
    ) -> WebGalleryPhoto {
        let mut rgba8 = Vec::with_capacity((width as usize) * (height as usize) * 4);
        for y in 0..height {
            for x in 0..width {
                let r = ((x * 255) / width.max(1)) as u8;
                let g = ((y * 255) / height.max(1)) as u8;
                let b = if ((x / 16) + (y / 16)) % 2 == 0 {
                    210
                } else {
                    45
                };
                rgba8.extend_from_slice(&[r, g, b, 255]);
            }
        }
        WebGalleryPhoto {
            file_name: file_name.to_owned(),
            title: title.map(ToOwned::to_owned),
            caption: caption.map(ToOwned::to_owned),
            exif_summary: exif_summary.map(ToOwned::to_owned),
            width,
            height,
            rgba8,
        }
    }

    #[test]
    fn exports_multi_photo_gallery_across_all_themes() {
        let photos = vec![
            // Landscape larger than full_max_edge (1200x800 -> full 800x533, thumb 300x200)
            make_rgba8_photo(
                "DSC0001.ARW",
                1200,
                800,
                Some("Golden Ridge"),
                Some("Last light on the summit."),
                Some("Sony A7 IV | 35mm | f/2.0 | 1/500s | ISO 200"),
            ),
            // Portrait smaller than full_max_edge (300x450 -> full 300x450 no upscale, thumb 200x300)
            make_rgba8_photo(
                "DSC0002.ARW",
                300,
                450,
                Some("Cedar Mist"),
                Some("Morning fog in the valley."),
                Some("Sony A7 IV | 85mm | f/1.8 | 1/1000s | ISO 100"),
            ),
        ];

        for theme in WebGalleryTheme::ALL {
            let out_dir = temp_test_dir(theme.slug());
            let options = WebGalleryOptions {
                title: format!("Alpine Portfolio ({})", theme.label()),
                subtitle: "Selected autumn landscapes".to_owned(),
                photographer: "Ada Lovelace".to_owned(),
                theme,
                columns: 4,
                thumb_max_edge: 300,
                full_max_edge: 800,
                jpeg_quality: 86,
                show_exif: true,
                show_captions: true,
                allow_download: true,
            };

            let index_path = export_html_web_gallery(&options, &photos, &out_dir)
                .expect("gallery export should succeed");
            assert_eq!(index_path, out_dir.join("index.html"));
            assert!(index_path.is_file());

            let html = fs::read_to_string(&index_path).expect("index.html should be readable");
            assert!(html.contains(&format!("data-theme=\"{}\"", theme.slug())));
            assert!(html.contains("--cols: 4;"));
            assert!(html.contains("grid-template-columns: repeat(var(--cols), minmax(0, 1fr));"));
            assert!(html.contains("Golden Ridge"));
            assert!(html.contains("Sony A7 IV | 35mm | f/2.0 | 1/500s | ISO 200"));
            assert!(html.contains("id=\"lb-download\""));
            assert!(html.contains("images/photo_0001.jpg"));
            assert!(html.contains("thumbs/photo_0001.jpg"));
            assert!(html.contains("images/photo_0002.jpg"));
            assert!(html.contains("thumbs/photo_0002.jpg"));

            // Verify photo 1 full & thumb decode cleanly with aspect-fitted dimensions.
            let full1_bytes = fs::read(out_dir.join("images/photo_0001.jpg")).unwrap();
            let full1 = image::load_from_memory_with_format(&full1_bytes, image::ImageFormat::Jpeg)
                .expect("photo_0001 full JPEG should decode");
            assert_eq!((full1.width(), full1.height()), (800, 533));

            let thumb1_bytes = fs::read(out_dir.join("thumbs/photo_0001.jpg")).unwrap();
            let thumb1 =
                image::load_from_memory_with_format(&thumb1_bytes, image::ImageFormat::Jpeg)
                    .expect("photo_0001 thumb JPEG should decode");
            assert_eq!((thumb1.width(), thumb1.height()), (300, 200));

            // Verify photo 2 did NOT upscale for full_max_edge and aspect-fitted for thumb_max_edge.
            let full2_bytes = fs::read(out_dir.join("images/photo_0002.jpg")).unwrap();
            let full2 = image::load_from_memory_with_format(&full2_bytes, image::ImageFormat::Jpeg)
                .expect("photo_0002 full JPEG should decode");
            assert_eq!((full2.width(), full2.height()), (300, 450));

            let thumb2_bytes = fs::read(out_dir.join("thumbs/photo_0002.jpg")).unwrap();
            let thumb2 =
                image::load_from_memory_with_format(&thumb2_bytes, image::ImageFormat::Jpeg)
                    .expect("photo_0002 thumb JPEG should decode");
            assert_eq!((thumb2.width(), thumb2.height()), (200, 300));

            let _ = fs::remove_dir_all(&out_dir);
        }
    }

    #[test]
    fn escapes_xss_payloads_across_all_user_fields() {
        let xss = r#"<script>alert("x")</script>&'""#;
        let out_dir = temp_test_dir("xss");
        let photos = vec![make_rgba8_photo(
            r#"bad<script>"name'.arw"#,
            320,
            240,
            Some(xss),
            Some(r#"<img src=x onerror="alert('cap')">"#),
            Some(r#"Cam & <script>alert("exif")</script>"#),
        )];
        let options = WebGalleryOptions {
            title: xss.to_owned(),
            subtitle: r#"Sub <script>alert("sub")</script>"#.to_owned(),
            photographer: r#"Auth '"><script>alert(1)</script>"#.to_owned(),
            allow_download: false,
            ..WebGalleryOptions::default()
        };

        let index_path = export_html_web_gallery(&options, &photos, &out_dir)
            .expect("XSS escaping export should succeed");
        let html = fs::read_to_string(&index_path).expect("index.html should be readable");

        // No raw injected script or event-handler tags may appear in the HTML.
        assert!(!html.contains(r#"<script>alert("x")</script>"#));
        assert!(!html.contains(r#"<script>alert("sub")</script>"#));
        assert!(!html.contains(r#"<script>alert(1)</script>"#));
        assert!(!html.contains(r#"<script>alert("exif")</script>"#));
        assert!(!html.contains(r#"<img src=x onerror="#));
        assert!(!html.contains("id=\"lb-download\""));

        // Escaped entities must be present.
        assert!(html.contains("&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;"));
        assert!(html.contains("&amp;&#39;&quot;"));
        assert!(html.contains("&lt;img src=x onerror=&quot;alert(&#39;cap&#39;)&quot;&gt;"));
        assert!(html.contains("Cam &amp; &lt;script&gt;alert(&quot;exif&quot;)&lt;/script&gt;"));

        let _ = fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn rejects_empty_photos_and_invalid_buffers() {
        let out_dir = temp_test_dir("empty");
        let options = WebGalleryOptions::default();

        let empty_err = export_html_web_gallery(&options, &[], &out_dir)
            .expect_err("empty photo slice must be rejected");
        assert!(matches!(empty_err, ExportError::Container(_)));

        let bad_photo = WebGalleryPhoto {
            file_name: "broken.jpg".to_owned(),
            title: None,
            caption: None,
            exif_summary: None,
            width: 100,
            height: 100,
            rgba8: vec![0u8; 12],
        };
        let buf_err = export_html_web_gallery(&options, &[bad_photo], &out_dir)
            .expect_err("mismatched rgba8 buffer must be rejected");
        assert!(matches!(buf_err, ExportError::InvalidBuffer { .. }));

        let _ = fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn options_defaults_and_theme_labels() {
        let opts = WebGalleryOptions::default();
        assert_eq!(opts.title, "Photo Gallery");
        assert_eq!(opts.subtitle, "");
        assert_eq!(opts.photographer, "");
        assert_eq!(opts.theme, WebGalleryTheme::Darkroom);
        assert_eq!(opts.columns, 3);
        assert_eq!(opts.thumb_max_edge, 600);
        assert_eq!(opts.full_max_edge, 2048);
        assert_eq!(opts.jpeg_quality, 88);
        assert!(opts.show_exif);
        assert!(opts.show_captions);
        assert!(!opts.allow_download);

        assert_eq!(WebGalleryTheme::Darkroom.label(), "Darkroom");
        assert_eq!(WebGalleryTheme::MinimalWhite.label(), "Minimal White");
        assert_eq!(WebGalleryTheme::GalleryCharcoal.label(), "Gallery Charcoal");
        assert_eq!(WebGalleryTheme::ALL.len(), 3);
    }
}
