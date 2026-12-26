//! Color-managed export engine and batch queue primitives for `rawr`.
//!
//! Pipeline for [`export_rendered_image`]:
//! 1. Validate 16-bit sRGB RGBA buffer from `rawr-gpu`.
//! 2. Resize in full 16-bit precision with Lanczos3 when requested by [`ResizeMode`].
//! 3. Apply optional output sharpening ([`OutputSharpening`]) in 32-bit float space.
//! 4. Apply optional text or image/logo watermark ([`WatermarkSettings`]) in 16-bit sRGB space.
//! 5. Strip alpha and apply `moxcms` ICC color conversion into the target [`OutputColorSpace`].
//! 6. Encode to JPEG, UltraHDR JPEG, AVIF, 10-bit PQ HDR AVIF, PNG, 16-bit/8-bit TIFF,
//!    16-bit PQ HDR TIFF, 16-bit Photoshop PSD, Linear DNG 1.4, or WebP and embed the target
//!    ICC profile or CICP HDR metadata (via `img-parts` for JPEG/PNG/WebP, native TIFF ICC
//!    tag for TIFF16/TIFF8/Print TIFF, ISOBMFF `colr` (`prof`/`nclx`) box for AVIF, and
//!    `8BIM` resource `0x040F` for PSD).
//! 7. Format filename via [`render_filename_template`] and atomically write to disk.

pub mod avif;
pub mod dng;
pub mod hdr;
mod metadata;
pub mod pdf;
mod presets;
pub mod psd;
mod sharpen;
mod template;
mod watermark;
pub mod web_gallery;

pub use avif::{encode_avif, encode_avif_pq_hdr, encode_avif_with_exif};
pub use dng::{
    encode_linear_dng_rgb16, rec2020_color_matrix1_srationals,
    write_linear_dng_from_linear_rec2020_f16, write_linear_dng_rgb16,
};
pub use hdr::{encode_tiff16_pq_hdr, encode_ultrahdr_gainmap_jpeg};
pub use metadata::{
    ExportSourceMetadata, build_exif_payload, build_xmp_packet, extract_source_exif_bytes,
};
pub use pdf::{PdfPageImage, build_multipage_pdf, write_multipage_pdf};
pub use presets::{
    ExportPreset, all_export_presets, builtin_export_presets, delete_export_preset,
    load_export_presets, save_export_preset,
};
pub use psd::{
    DecodedPsdDocument, PSD_RESOURCE_ICC_PROFILE, PSD_RESOURCE_XMP_METADATA, PsdLayerInput,
    decode_psd_multilayer_rgba8, encode_psd_multilayer_rgba8, encode_psd_rgb16,
    read_psd_multilayer_rgba8, write_psd_multilayer_rgba8, write_psd_rgb16,
};
pub use template::{render_filename_template, render_filename_template_with_date};
pub use watermark::{WatermarkMode, WatermarkPosition, WatermarkSettings, apply_watermark_rgba16};
pub use web_gallery::{
    WebGalleryOptions, WebGalleryPhoto, WebGalleryTheme, export_html_web_gallery,
};

use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::codecs::tiff::TiffEncoder;
use image::codecs::webp::WebPEncoder;
use image::imageops::{FilterType, resize};
use image::{DynamicImage, ExtendedColorType, ImageBuffer, ImageEncoder, Rgb, Rgba};
use img_parts::jpeg::{JpegSegment, markers as jpeg_markers};
use img_parts::png::PngChunk;
use img_parts::riff::{RiffChunk, RiffContent};
use img_parts::webp::CHUNK_XMP as WEBP_CHUNK_XMP;
use img_parts::{ImageEXIF, ImageICC};
use rawr_color::{
    IccError, OutputColorSpace, transform_srgb_u8_to_space, transform_srgb_u16_to_space,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::fs::{self, File};
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use thiserror::Error;
use tracing::{debug, info};

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Errors that can occur during color-managed export.
#[derive(Debug, Error)]
pub enum ExportError {
    #[error(
        "invalid image buffer for {width}x{height} RGBA16: expected {expected} u16 samples, got {actual}"
    )]
    InvalidBuffer {
        width: u32,
        height: u32,
        expected: usize,
        actual: usize,
    },
    #[error("ICC color management error: {0}")]
    Icc(#[from] IccError),
    #[error("image encoding error: {0}")]
    Image(#[from] image::ImageError),
    #[error("container ICC/metadata injection error: {0}")]
    Container(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Supported export container / bit-depth formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ExportFormat {
    #[default]
    Jpeg,
    JpegHdrGainMap,
    Avif,
    AvifHdr10,
    Png,
    Tiff16,
    Tiff16Hdr,
    Tiff8,
    Psd16,
    DngLinear,
    WebP,
}

impl ExportFormat {
    pub const ALL: [Self; 11] = [
        Self::Jpeg,
        Self::JpegHdrGainMap,
        Self::Avif,
        Self::AvifHdr10,
        Self::Png,
        Self::Tiff16,
        Self::Tiff16Hdr,
        Self::Tiff8,
        Self::Psd16,
        Self::DngLinear,
        Self::WebP,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Jpeg => "JPEG (8-bit)",
            Self::JpegHdrGainMap => "JPEG HDR (UltraHDR Gain Map)",
            Self::Avif => "AVIF (Modern HDR/Web)",
            Self::AvifHdr10 => "AVIF 10-bit HDR (PQ Rec.2100)",
            Self::Png => "PNG (8-bit Lossless)",
            Self::Tiff16 => "TIFF (16-bit Archival)",
            Self::Tiff16Hdr => "TIFF 16-bit HDR (PQ Rec.2100)",
            Self::Tiff8 => "TIFF (8-bit)",
            Self::Psd16 => "Photoshop PSD (16-bit)",
            Self::DngLinear => "Linear DNG (16-bit)",
            Self::WebP => "WebP (8-bit Lossless)",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::Jpeg | Self::JpegHdrGainMap => "jpg",
            Self::Avif | Self::AvifHdr10 => "avif",
            Self::Png => "png",
            Self::Tiff16 | Self::Tiff16Hdr | Self::Tiff8 => "tif",
            Self::Psd16 => "psd",
            Self::DngLinear => "dng",
            Self::WebP => "webp",
        }
    }
}

/// Output image resizing strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ResizeMode {
    #[default]
    Original,
    LongEdge(u32),
    MaxBounds {
        width: u32,
        height: u32,
    },
    ScalePercent(u32),
}

impl ResizeMode {
    /// Computes target `(width, height)` preserving aspect ratio for `src_width x src_height`.
    pub fn target_dimensions(self, src_width: u32, src_height: u32) -> (u32, u32) {
        if src_width == 0 || src_height == 0 {
            return (src_width, src_height);
        }
        match self {
            Self::Original => (src_width, src_height),
            Self::LongEdge(edge) => {
                if edge == 0 {
                    return (src_width, src_height);
                }
                let src_long = src_width.max(src_height);
                if src_long == edge {
                    return (src_width, src_height);
                }
                let scale = edge as f64 / src_long as f64;
                if src_width >= src_height {
                    (
                        edge.max(1),
                        ((src_height as f64 * scale).round() as u32).max(1),
                    )
                } else {
                    (
                        ((src_width as f64 * scale).round() as u32).max(1),
                        edge.max(1),
                    )
                }
            }
            Self::MaxBounds { width, height } => {
                if width == 0 || height == 0 {
                    return (src_width, src_height);
                }
                let scale =
                    (width as f64 / src_width as f64).min(height as f64 / src_height as f64);
                let target_w = ((src_width as f64 * scale).round() as u32).clamp(1, width);
                let target_h = ((src_height as f64 * scale).round() as u32).clamp(1, height);
                (target_w, target_h)
            }
            Self::ScalePercent(percent) => {
                if percent == 0 || percent == 100 {
                    return (src_width, src_height);
                }
                let scale = f64::from(percent.clamp(1, 1000)) / 100.0;
                let target_w = ((src_width as f64 * scale).round() as u32).max(1);
                let target_h = ((src_height as f64 * scale).round() as u32).max(1);
                (target_w, target_h)
            }
        }
    }
}

/// Output-device-aware sharpening presets applied after resizing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum OutputSharpening {
    #[default]
    None,
    Screen,
    MattePaper,
    GlossyPaper,
}

impl OutputSharpening {
    pub const ALL: [Self; 4] = [
        Self::None,
        Self::Screen,
        Self::MattePaper,
        Self::GlossyPaper,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Screen => "Screen",
            Self::MattePaper => "Matte Paper",
            Self::GlossyPaper => "Glossy Paper",
        }
    }
}

/// Policy governing non-color metadata handling on export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MetadataPolicy {
    #[default]
    KeepAll,
    StripGps,
    StripAll,
}

impl MetadataPolicy {
    pub const ALL: [Self; 3] = [Self::KeepAll, Self::StripGps, Self::StripAll];

    pub fn label(self) -> &'static str {
        match self {
            Self::KeepAll => "Keep All Metadata",
            Self::StripGps => "Strip GPS Location",
            Self::StripAll => "Strip All Metadata",
        }
    }
}

/// Complete serializable configuration for single or batch image export.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExportSettings {
    pub format: ExportFormat,
    /// JPEG compression quality in `1..=100` (default `92`).
    pub jpeg_quality: u8,
    pub color_space: OutputColorSpace,
    pub resize: ResizeMode,
    pub sharpening: OutputSharpening,
    pub metadata_policy: MetadataPolicy,
    pub output_dir: PathBuf,
    /// Filename stem template without extension (default `"{orig}"`).
    /// Supports `{orig}`, `{seq}`, `{seq:04}` (or `{seq:0N}`), and `{date}`.
    pub filename_template: String,
    /// Whether to embed the target ICC color profile in the output file (default `true`).
    pub embed_icc: bool,
    /// Optional text or image/logo watermark applied after resize and output sharpening.
    pub watermark: WatermarkSettings,
}

impl Default for ExportSettings {
    fn default() -> Self {
        Self {
            format: ExportFormat::Jpeg,
            jpeg_quality: 92,
            color_space: OutputColorSpace::Srgb,
            resize: ResizeMode::Original,
            sharpening: OutputSharpening::None,
            metadata_policy: MetadataPolicy::KeepAll,
            output_dir: PathBuf::from("."),
            filename_template: "{orig}".to_owned(),
            embed_icc: true,
            watermark: WatermarkSettings::default(),
        }
    }
}

/// 16-bit per channel sRGB-encoded RGBA image buffer produced by `rawr-gpu`.
#[derive(Debug, Clone)]
pub struct RenderedImageBuffer {
    pub width: u32,
    pub height: u32,
    pub rgba16_srgb: Vec<u16>,
}

impl RenderedImageBuffer {
    /// Validates that dimensions are non-zero and `rgba16_srgb` matches `width * height * 4`.
    pub fn validate(&self) -> Result<(), ExportError> {
        let expected = (self.width as usize)
            .saturating_mul(self.height as usize)
            .saturating_mul(4);
        if self.width == 0 || self.height == 0 || self.rgba16_srgb.len() != expected {
            return Err(ExportError::InvalidBuffer {
                width: self.width,
                height: self.height,
                expected,
                actual: self.rgba16_srgb.len(),
            });
        }
        Ok(())
    }
}

/// Progress snapshot for single or batch export queues.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportProgress {
    pub completed: usize,
    pub total: usize,
    pub current_file: String,
    pub errors: Vec<String>,
    pub finished: bool,
}

impl ExportProgress {
    pub fn new(total: usize) -> Self {
        Self {
            completed: 0,
            total,
            current_file: String::new(),
            errors: Vec::new(),
            finished: false,
        }
    }

    /// Completion fraction in `[0.0, 1.0]` for progress bars.
    pub fn fraction(&self) -> f32 {
        if self.total == 0 {
            if self.finished { 1.0 } else { 0.0 }
        } else {
            (self.completed as f32 / self.total as f32).clamp(0.0, 1.0)
        }
    }

    pub fn set_current(&mut self, file: impl Into<String>) {
        self.current_file = file.into();
    }

    pub fn record_success(&mut self, file: impl Into<String>) {
        self.completed += 1;
        self.current_file = file.into();
    }

    pub fn record_error(&mut self, error: impl Into<String>) {
        self.completed += 1;
        self.errors.push(error.into());
    }

    pub fn mark_finished(&mut self) {
        self.finished = true;
    }
}

/// Exports a rendered 16-bit sRGB RGBA buffer according to `settings`, returning the
/// final written file path.
pub fn export_rendered_image(
    buf: &RenderedImageBuffer,
    source_name: &str,
    sequence_index: usize,
    settings: &ExportSettings,
) -> Result<PathBuf, ExportError> {
    export_rendered_image_with_metadata(buf, source_name, sequence_index, settings, None)
}

/// Exports a rendered 16-bit sRGB RGBA buffer according to `settings` and optional
/// source photo `metadata` (honoring [`MetadataPolicy`]), returning the final written
/// file path.
pub fn export_rendered_image_with_metadata(
    buf: &RenderedImageBuffer,
    source_name: &str,
    sequence_index: usize,
    settings: &ExportSettings,
    metadata: Option<&ExportSourceMetadata>,
) -> Result<PathBuf, ExportError> {
    buf.validate()?;

    let (target_w, target_h) = settings.resize.target_dimensions(buf.width, buf.height);
    debug!(
        source_name,
        src_w = buf.width,
        src_h = buf.height,
        target_w,
        target_h,
        format = ?settings.format,
        color_space = ?settings.color_space,
        metadata_policy = ?settings.metadata_policy,
        "starting color-managed export"
    );

    // Step 1: 16-bit Lanczos3 resize when target dimensions differ from source
    // (borrowing the source buffer zero-copy rather than cloning up to 482 MB at 60 MP).
    let mut working_rgba16: Cow<'_, [u16]> = if target_w != buf.width || target_h != buf.height {
        let src_img =
            ImageBuffer::<Rgba<u16>, &[u16]>::from_raw(buf.width, buf.height, &buf.rgba16_srgb)
                .ok_or(ExportError::InvalidBuffer {
                    width: buf.width,
                    height: buf.height,
                    expected: (buf.width as usize) * (buf.height as usize) * 4,
                    actual: buf.rgba16_srgb.len(),
                })?;
        let resized = resize(&src_img, target_w, target_h, FilterType::Lanczos3);
        Cow::Owned(resized.into_raw())
    } else {
        Cow::Borrowed(&buf.rgba16_srgb)
    };

    // Step 2: Optional output sharpening in 16-bit / f32 precision.
    if settings.sharpening != OutputSharpening::None {
        sharpen::apply_output_sharpening(
            working_rgba16.to_mut(),
            target_w,
            target_h,
            settings.sharpening,
        );
    }

    // Step 3: Optional export watermark (anti-aliased SDF text or RGBA logo) in 16-bit sRGB.
    if settings.watermark.mode != WatermarkMode::None {
        let owned = working_rgba16.into_owned();
        let mut resized_rgba16 = ImageBuffer::<Rgba<u16>, Vec<u16>>::from_raw(
            target_w, target_h, owned,
        )
        .ok_or(ExportError::InvalidBuffer {
            width: target_w,
            height: target_h,
            expected: (target_w as usize) * (target_h as usize) * 4,
            actual: 0,
        })?;
        apply_watermark_rgba16(&mut resized_rgba16, &settings.watermark)?;
        working_rgba16 = Cow::Owned(resized_rgba16.into_raw());
    }

    // Step 4 & 5: Strip alpha, transform color space via moxcms (skipping the no-op clone
    // when exporting sRGB), and encode with optional ICC profile and EXIF/XMP metadata
    // according to `settings.metadata_policy`.
    let icc_bytes = if settings.embed_icc {
        Some(settings.color_space.encode_icc_bytes()?)
    } else {
        None
    };

    let (exif_bytes, xmp_bytes) = match (settings.metadata_policy, metadata) {
        (MetadataPolicy::StripAll, _) | (_, None) => (None, None),
        (MetadataPolicy::KeepAll, Some(meta)) => {
            (build_exif_payload(meta, false), build_xmp_packet(meta))
        }
        (MetadataPolicy::StripGps, Some(meta)) => {
            (build_exif_payload(meta, true), build_xmp_packet(meta))
        }
    };

    let encoded_bytes = match settings.format {
        ExportFormat::Tiff16 => {
            let rgb16_srgb = strip_alpha_u16(&working_rgba16);
            let rgb16_target = maybe_transform_srgb_u16(rgb16_srgb, settings.color_space)?;
            encode_tiff16(target_w, target_h, rgb16_target, icc_bytes)?
        }
        ExportFormat::Tiff16Hdr => {
            let rgb16_srgb = strip_alpha_u16(&working_rgba16);
            encode_tiff16_pq_hdr(target_w, target_h, &rgb16_srgb, icc_bytes)?
        }
        ExportFormat::Tiff8 => {
            let rgb8_srgb = strip_alpha_u16_to_u8(&working_rgba16);
            let rgb8_target = maybe_transform_srgb_u8(rgb8_srgb, settings.color_space)?;
            encode_tiff8(target_w, target_h, rgb8_target, icc_bytes)?
        }
        ExportFormat::Jpeg => {
            let rgb8_srgb = strip_alpha_u16_to_u8(&working_rgba16);
            let rgb8_target = maybe_transform_srgb_u8(rgb8_srgb, settings.color_space)?;
            encode_jpeg(
                target_w,
                target_h,
                &rgb8_target,
                settings.jpeg_quality.clamp(1, 100),
                icc_bytes,
                exif_bytes,
                xmp_bytes,
            )?
        }
        ExportFormat::JpegHdrGainMap => {
            let rgb16_srgb = strip_alpha_u16(&working_rgba16);
            encode_ultrahdr_gainmap_jpeg(
                target_w,
                target_h,
                &rgb16_srgb,
                settings.jpeg_quality.clamp(1, 100),
                icc_bytes,
                exif_bytes,
                xmp_bytes,
            )?
        }
        ExportFormat::Png => {
            let rgb8_srgb = strip_alpha_u16_to_u8(&working_rgba16);
            let rgb8_target = maybe_transform_srgb_u8(rgb8_srgb, settings.color_space)?;
            encode_png(
                target_w,
                target_h,
                &rgb8_target,
                icc_bytes,
                exif_bytes,
                xmp_bytes,
            )?
        }
        ExportFormat::WebP => {
            let rgb8_srgb = strip_alpha_u16_to_u8(&working_rgba16);
            let rgb8_target = maybe_transform_srgb_u8(rgb8_srgb, settings.color_space)?;
            encode_webp(
                target_w,
                target_h,
                &rgb8_target,
                icc_bytes,
                exif_bytes,
                xmp_bytes,
            )?
        }
        ExportFormat::Avif => {
            let rgb8_srgb = strip_alpha_u16_to_u8(&working_rgba16);
            let rgb8_target = maybe_transform_srgb_u8(rgb8_srgb, settings.color_space)?;
            encode_avif_with_exif(
                target_w,
                target_h,
                &rgb8_target,
                settings.jpeg_quality.clamp(1, 100),
                icc_bytes.as_deref(),
                exif_bytes.as_deref(),
            )?
        }
        ExportFormat::AvifHdr10 => {
            let rgb16_srgb = strip_alpha_u16(&working_rgba16);
            encode_avif_pq_hdr(
                target_w,
                target_h,
                &rgb16_srgb,
                settings.jpeg_quality.clamp(1, 100),
                exif_bytes.as_deref(),
            )?
        }
        ExportFormat::Psd16 => {
            let rgb16_srgb = strip_alpha_u16(&working_rgba16);
            let rgb16_target = maybe_transform_srgb_u16(rgb16_srgb, settings.color_space)?;
            encode_psd_rgb16(
                target_w,
                target_h,
                &rgb16_target,
                icc_bytes.as_deref(),
                xmp_bytes.as_deref(),
            )?
        }
        ExportFormat::DngLinear => {
            let rgb16_linear_rec2020 = dng::srgb_rgba16_to_linear_rec2020_rgb16(&working_rgba16);
            let dng_meta = match settings.metadata_policy {
                MetadataPolicy::StripAll => None,
                MetadataPolicy::KeepAll | MetadataPolicy::StripGps => metadata,
            };
            encode_linear_dng_rgb16(
                target_w,
                target_h,
                &rgb16_linear_rec2020,
                dng_meta,
                xmp_bytes.as_deref(),
            )?
        }
    };

    // Step 6: Render filename template, create output directory, and write atomically.
    let stem = render_filename_template(&settings.filename_template, source_name, sequence_index);
    let filename = format!("{stem}.{}", settings.format.extension());
    if !settings.output_dir.as_os_str().is_empty() {
        fs::create_dir_all(&settings.output_dir)?;
    }
    let output_path = settings.output_dir.join(filename);
    write_file_atomic(&output_path, &encoded_bytes)?;

    info!(
        path = %output_path.display(),
        bytes = encoded_bytes.len(),
        "export completed"
    );
    Ok(output_path)
}

fn maybe_transform_srgb_u8(
    rgb8_srgb: Vec<u8>,
    space: OutputColorSpace,
) -> Result<Vec<u8>, ExportError> {
    if space == OutputColorSpace::Srgb {
        Ok(rgb8_srgb)
    } else {
        Ok(transform_srgb_u8_to_space(&rgb8_srgb, space)?)
    }
}

fn maybe_transform_srgb_u16(
    rgb16_srgb: Vec<u16>,
    space: OutputColorSpace,
) -> Result<Vec<u16>, ExportError> {
    if space == OutputColorSpace::Srgb {
        Ok(rgb16_srgb)
    } else {
        Ok(transform_srgb_u16_to_space(&rgb16_srgb, space)?)
    }
}

fn strip_alpha_u16(rgba16: &[u16]) -> Vec<u16> {
    let pixel_count = rgba16.len() / 4;
    let mut rgb = vec![0u16; pixel_count * 3];
    rgb.par_chunks_exact_mut(3)
        .zip(rgba16.par_chunks_exact(4))
        .for_each(|(dst, src)| {
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
        });
    rgb
}

fn strip_alpha_u16_to_u8(rgba16: &[u16]) -> Vec<u8> {
    let pixel_count = rgba16.len() / 4;
    let mut rgb = vec![0u8; pixel_count * 3];
    rgb.par_chunks_exact_mut(3)
        .zip(rgba16.par_chunks_exact(4))
        .for_each(|(dst, src)| {
            dst[0] = u16_to_u8(src[0]);
            dst[1] = u16_to_u8(src[1]);
            dst[2] = u16_to_u8(src[2]);
        });
    rgb
}

#[inline]
fn u16_to_u8(v: u16) -> u8 {
    ((u32::from(v) * 255 + 32_767) / 65_535) as u8
}

const JPEG_XMP_APP1_PREFIX: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
const JPEG_MAX_SEGMENT_PAYLOAD: usize = 65_533;
const PNG_ITXT_CHUNK_TYPE: [u8; 4] = *b"iTXt";
const PNG_XMP_KEYWORD: &[u8] = b"XML:com.adobe.xmp";

fn encode_jpeg(
    width: u32,
    height: u32,
    rgb8: &[u8],
    quality: u8,
    icc_bytes: Option<Vec<u8>>,
    exif_bytes: Option<Vec<u8>>,
    xmp_bytes: Option<Vec<u8>>,
) -> Result<Vec<u8>, ExportError> {
    let mut raw = Vec::new();
    let mut encoder = JpegEncoder::new_with_quality(&mut raw, quality);
    encoder.encode(rgb8, width, height, ExtendedColorType::Rgb8)?;

    if icc_bytes.is_some() || exif_bytes.is_some() || xmp_bytes.is_some() {
        let mut jpeg = img_parts::jpeg::Jpeg::from_bytes(raw.into())
            .map_err(|e| ExportError::Container(e.to_string()))?;
        if let Some(icc) = icc_bytes {
            jpeg.set_icc_profile(Some(icc.into()));
        }
        if let Some(exif) = exif_bytes {
            jpeg.set_exif(Some(exif.into()));
        }
        if let Some(xmp) = xmp_bytes {
            let mut payload = Vec::with_capacity(JPEG_XMP_APP1_PREFIX.len() + xmp.len());
            payload.extend_from_slice(JPEG_XMP_APP1_PREFIX);
            payload.extend_from_slice(&xmp);
            if payload.len() <= JPEG_MAX_SEGMENT_PAYLOAD {
                jpeg.segments_mut().retain(|seg| {
                    !(seg.marker() == jpeg_markers::APP1
                        && seg.contents().starts_with(JPEG_XMP_APP1_PREFIX))
                });
                let insert_pos = jpeg
                    .segments()
                    .iter()
                    .position(|seg| {
                        seg.marker() != jpeg_markers::APP0 && seg.marker() != jpeg_markers::APP1
                    })
                    .unwrap_or(jpeg.segments().len());
                let xmp_segment =
                    JpegSegment::new_with_contents(jpeg_markers::APP1, payload.into());
                jpeg.segments_mut().insert(insert_pos, xmp_segment);
            }
        }
        let mut out = Vec::new();
        jpeg.encoder().write_to(&mut out)?;
        Ok(out)
    } else {
        Ok(raw)
    }
}

fn encode_png(
    width: u32,
    height: u32,
    rgb8: &[u8],
    icc_bytes: Option<Vec<u8>>,
    exif_bytes: Option<Vec<u8>>,
    xmp_bytes: Option<Vec<u8>>,
) -> Result<Vec<u8>, ExportError> {
    let mut raw = Vec::new();
    let encoder = PngEncoder::new(&mut raw);
    encoder.write_image(rgb8, width, height, ExtendedColorType::Rgb8)?;

    if icc_bytes.is_some() || exif_bytes.is_some() || xmp_bytes.is_some() {
        let mut png = img_parts::png::Png::from_bytes(raw.into())
            .map_err(|e| ExportError::Container(e.to_string()))?;
        if let Some(icc) = icc_bytes {
            png.set_icc_profile(Some(icc.into()));
        }
        if let Some(exif) = exif_bytes {
            png.set_exif(Some(exif.into()));
        }
        if let Some(xmp) = xmp_bytes {
            let mut payload = Vec::with_capacity(PNG_XMP_KEYWORD.len() + 5 + xmp.len());
            payload.extend_from_slice(PNG_XMP_KEYWORD);
            payload.push(0); // keyword NUL terminator
            payload.push(0); // compression flag: uncompressed
            payload.push(0); // compression method: 0
            payload.push(0); // empty language tag (NUL-terminated)
            payload.push(0); // empty translated keyword (NUL-terminated)
            payload.extend_from_slice(&xmp);

            let chunk = PngChunk::new(PNG_ITXT_CHUNK_TYPE, payload.into());
            // Insert right after IHDR and before IDAT.
            let pos = png.chunks().len().min(1);
            png.chunks_mut().insert(pos, chunk);
        }
        let mut out = Vec::new();
        png.encoder().write_to(&mut out)?;
        Ok(out)
    } else {
        Ok(raw)
    }
}

fn encode_webp(
    width: u32,
    height: u32,
    rgb8: &[u8],
    icc_bytes: Option<Vec<u8>>,
    exif_bytes: Option<Vec<u8>>,
    xmp_bytes: Option<Vec<u8>>,
) -> Result<Vec<u8>, ExportError> {
    let mut raw = Vec::new();
    let encoder = WebPEncoder::new_lossless(&mut raw);
    encoder.encode(rgb8, width, height, ExtendedColorType::Rgb8)?;

    if icc_bytes.is_some() || exif_bytes.is_some() || xmp_bytes.is_some() {
        let mut webp = img_parts::webp::WebP::from_bytes(raw.into())
            .map_err(|e| ExportError::Container(e.to_string()))?;

        // Push XMP before ICC/EXIF so img-parts creates VP8X with the XMP flag bit set.
        let has_xmp = xmp_bytes.is_some();
        if let Some(xmp) = xmp_bytes {
            webp.remove_chunks_by_id(WEBP_CHUNK_XMP);
            webp.chunks_mut().push(RiffChunk::new(
                WEBP_CHUNK_XMP,
                RiffContent::Data(xmp.into()),
            ));
        }
        if let Some(icc) = icc_bytes {
            webp.set_icc_profile(Some(icc.into()));
        }
        // Always invoke set_exif so VP8X is created/updated even when only XMP was added.
        let has_exif = exif_bytes.is_some();
        webp.set_exif(exif_bytes.map(Into::into));

        // Maintain RFC 9649 WebP chunk ordering: EXIF before XMP.
        if has_xmp
            && has_exif
            && let Some(xmp_pos) = webp.chunks().iter().position(|c| c.id() == WEBP_CHUNK_XMP)
        {
            let xmp_chunk = webp.chunks_mut().remove(xmp_pos);
            webp.chunks_mut().push(xmp_chunk);
        }

        let mut out = Vec::new();
        webp.encoder().write_to(&mut out)?;
        Ok(out)
    } else {
        Ok(raw)
    }
}

fn encode_tiff16(
    width: u32,
    height: u32,
    rgb16: Vec<u16>,
    icc_bytes: Option<Vec<u8>>,
) -> Result<Vec<u8>, ExportError> {
    let img =
        ImageBuffer::<Rgb<u16>, Vec<u16>>::from_raw(width, height, rgb16).ok_or_else(|| {
            ExportError::InvalidBuffer {
                width,
                height,
                expected: (width as usize) * (height as usize) * 3,
                actual: 0,
            }
        })?;
    let dyn_img = DynamicImage::ImageRgb16(img);
    let mut raw = Vec::new();
    let mut encoder = TiffEncoder::new(Cursor::new(&mut raw));
    if let Some(icc) = icc_bytes {
        encoder
            .set_icc_profile(icc)
            .map_err(|e| ExportError::Container(e.to_string()))?;
    }
    dyn_img.write_with_encoder(encoder)?;
    Ok(raw)
}

fn encode_tiff8(
    width: u32,
    height: u32,
    rgb8: Vec<u8>,
    icc_bytes: Option<Vec<u8>>,
) -> Result<Vec<u8>, ExportError> {
    let img = ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(width, height, rgb8).ok_or_else(|| {
        ExportError::InvalidBuffer {
            width,
            height,
            expected: (width as usize) * (height as usize) * 3,
            actual: 0,
        }
    })?;
    let dyn_img = DynamicImage::ImageRgb8(img);
    let mut raw = Vec::new();
    let mut encoder = TiffEncoder::new(Cursor::new(&mut raw));
    if let Some(icc) = icc_bytes {
        encoder
            .set_icc_profile(icc)
            .map_err(|e| ExportError::Container(e.to_string()))?;
    }
    dyn_img.write_with_encoder(encoder)?;
    Ok(raw)
}

/// Encodes an 8-bit RGBA print sheet buffer as an uncompressed 8-bit RGB Baseline TIFF
/// embedding physical print resolution (`XResolution`, `YResolution`, `ResolutionUnit = Inch`)
/// and an optional printer/output ICC profile (`Tag 34675`).
pub fn encode_print_tiff_rgba8_with_icc(
    width: u32,
    height: u32,
    rgba8: &[u8],
    dpi: u32,
    icc_profile: Option<&[u8]>,
) -> Result<Vec<u8>, ExportError> {
    let pixel_count = (width as usize).saturating_mul(height as usize);
    let expected = pixel_count.saturating_mul(4);
    if width == 0 || height == 0 || rgba8.len() != expected {
        return Err(ExportError::InvalidBuffer {
            width,
            height,
            expected,
            actual: rgba8.len(),
        });
    }

    let rgb_byte_count = pixel_count
        .checked_mul(3)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| {
            ExportError::Container("Print TIFF payload exceeds 32-bit TIFF limit".to_owned())
        })?;
    let clamped_dpi = dpi.max(1);

    const TIFF_TYPE_ASCII: u16 = 2;
    const TIFF_TYPE_SHORT: u16 = 3;
    const TIFF_TYPE_LONG: u16 = 4;
    const TIFF_TYPE_RATIONAL: u16 = 5;
    const TIFF_TYPE_UNDEFINED: u16 = 7;

    const TAG_IMAGE_WIDTH: u16 = 256;
    const TAG_IMAGE_LENGTH: u16 = 257;
    const TAG_BITS_PER_SAMPLE: u16 = 258;
    const TAG_COMPRESSION: u16 = 259;
    const TAG_PHOTOMETRIC_INTERPRETATION: u16 = 262;
    const TAG_STRIP_OFFSETS: u16 = 273;
    const TAG_ORIENTATION: u16 = 274;
    const TAG_SAMPLES_PER_PIXEL: u16 = 277;
    const TAG_ROWS_PER_STRIP: u16 = 278;
    const TAG_STRIP_BYTE_COUNTS: u16 = 279;
    const TAG_X_RESOLUTION: u16 = 282;
    const TAG_Y_RESOLUTION: u16 = 283;
    const TAG_PLANAR_CONFIGURATION: u16 = 284;
    const TAG_RESOLUTION_UNIT: u16 = 296;
    const TAG_SOFTWARE: u16 = 305;
    const TAG_ICC_PROFILE: u16 = 34_675;

    struct PrintIfdEntry {
        tag: u16,
        field_type: u16,
        count: u32,
        data: Vec<u8>,
    }

    let mut entries: Vec<PrintIfdEntry> = vec![
        PrintIfdEntry {
            tag: TAG_IMAGE_WIDTH,
            field_type: TIFF_TYPE_LONG,
            count: 1,
            data: width.to_le_bytes().to_vec(),
        },
        PrintIfdEntry {
            tag: TAG_IMAGE_LENGTH,
            field_type: TIFF_TYPE_LONG,
            count: 1,
            data: height.to_le_bytes().to_vec(),
        },
        PrintIfdEntry {
            tag: TAG_BITS_PER_SAMPLE,
            field_type: TIFF_TYPE_SHORT,
            count: 3,
            data: [8u16, 8, 8]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect(),
        },
        PrintIfdEntry {
            tag: TAG_COMPRESSION,
            field_type: TIFF_TYPE_SHORT,
            count: 1,
            data: 1u16.to_le_bytes().to_vec(),
        },
        PrintIfdEntry {
            tag: TAG_PHOTOMETRIC_INTERPRETATION,
            field_type: TIFF_TYPE_SHORT,
            count: 1,
            data: 2u16.to_le_bytes().to_vec(), // RGB
        },
        PrintIfdEntry {
            tag: TAG_STRIP_OFFSETS,
            field_type: TIFF_TYPE_LONG,
            count: 1,
            data: 0u32.to_le_bytes().to_vec(), // backpatched below
        },
        PrintIfdEntry {
            tag: TAG_ORIENTATION,
            field_type: TIFF_TYPE_SHORT,
            count: 1,
            data: 1u16.to_le_bytes().to_vec(),
        },
        PrintIfdEntry {
            tag: TAG_SAMPLES_PER_PIXEL,
            field_type: TIFF_TYPE_SHORT,
            count: 1,
            data: 3u16.to_le_bytes().to_vec(),
        },
        PrintIfdEntry {
            tag: TAG_ROWS_PER_STRIP,
            field_type: TIFF_TYPE_LONG,
            count: 1,
            data: height.to_le_bytes().to_vec(),
        },
        PrintIfdEntry {
            tag: TAG_STRIP_BYTE_COUNTS,
            field_type: TIFF_TYPE_LONG,
            count: 1,
            data: rgb_byte_count.to_le_bytes().to_vec(),
        },
        PrintIfdEntry {
            tag: TAG_X_RESOLUTION,
            field_type: TIFF_TYPE_RATIONAL,
            count: 1,
            data: [clamped_dpi, 1]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
        },
        PrintIfdEntry {
            tag: TAG_Y_RESOLUTION,
            field_type: TIFF_TYPE_RATIONAL,
            count: 1,
            data: [clamped_dpi, 1]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
        },
        PrintIfdEntry {
            tag: TAG_PLANAR_CONFIGURATION,
            field_type: TIFF_TYPE_SHORT,
            count: 1,
            data: 1u16.to_le_bytes().to_vec(),
        },
        PrintIfdEntry {
            tag: TAG_RESOLUTION_UNIT,
            field_type: TIFF_TYPE_SHORT,
            count: 1,
            data: 2u16.to_le_bytes().to_vec(), // 2 = Inches
        },
        PrintIfdEntry {
            tag: TAG_SOFTWARE,
            field_type: TIFF_TYPE_ASCII,
            count: 5,
            data: b"rawr\0".to_vec(),
        },
    ];

    if let Some(icc) = icc_profile.filter(|b| !b.is_empty()) {
        let icc_len = u32::try_from(icc.len())
            .map_err(|_| ExportError::Container("ICC profile exceeds 4 GiB".to_owned()))?;
        entries.push(PrintIfdEntry {
            tag: TAG_ICC_PROFILE,
            field_type: TIFF_TYPE_UNDEFINED,
            count: icc_len,
            data: icc.to_vec(),
        });
    }

    entries.sort_by_key(|e| e.tag);
    debug_assert!(entries.windows(2).all(|w| w[0].tag < w[1].tag));

    let icc_extra = icc_profile.map_or(0, <[u8]>::len);
    let mut out = Vec::with_capacity(512 + icc_extra + rgb_byte_count as usize);

    // Little-endian TIFF header: "II", magic 42, IFD0 offset = 8.
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());

    let ifd_start = out.len();
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    let mut data_offset = ifd_start + 2 + entries.len() * 12 + 4;
    let mut data_area = Vec::new();
    let mut strip_offset_slot = None;

    for entry in &entries {
        out.extend_from_slice(&entry.tag.to_le_bytes());
        out.extend_from_slice(&entry.field_type.to_le_bytes());
        out.extend_from_slice(&entry.count.to_le_bytes());

        let slot = out.len();
        if entry.tag == TAG_STRIP_OFFSETS {
            strip_offset_slot = Some(slot);
        }

        if entry.data.len() <= 4 {
            let mut inline = [0u8; 4];
            inline[..entry.data.len()].copy_from_slice(&entry.data);
            out.extend_from_slice(&inline);
        } else {
            if !data_offset.is_multiple_of(2) {
                data_area.push(0);
                data_offset += 1;
            }
            let off = u32::try_from(data_offset).map_err(|_| {
                ExportError::Container("Print TIFF out-of-line offset exceeds 4 GiB".to_owned())
            })?;
            out.extend_from_slice(&off.to_le_bytes());
            data_area.extend_from_slice(&entry.data);
            data_offset += entry.data.len();
            if !data_offset.is_multiple_of(2) {
                data_area.push(0);
                data_offset += 1;
            }
        }
    }

    // next_ifd = 0
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&data_area);

    if !out.len().is_multiple_of(2) {
        out.push(0);
    }
    let pixel_offset = u32::try_from(out.len())
        .map_err(|_| ExportError::Container("Print TIFF pixel offset exceeds 4 GiB".to_owned()))?;
    if let Some(slot) = strip_offset_slot {
        out[slot..slot + 4].copy_from_slice(&pixel_offset.to_le_bytes());
    }

    for px in rgba8.as_chunks::<4>().0 {
        out.extend_from_slice(&px[0..3]);
    }

    Ok(out)
}

/// Writes an 8-bit color-managed Print TIFF with embedded physical DPI
/// (`XResolution`/`YResolution`/`ResolutionUnit`) and optional printer/output ICC profile
/// (`Tag 34675`) atomically to `path`.
pub fn write_print_tiff_rgba8_with_icc(
    path: &Path,
    width: u32,
    height: u32,
    rgba8: &[u8],
    dpi: u32,
    icc_profile: Option<&[u8]>,
) -> Result<(), ExportError> {
    let bytes = encode_print_tiff_rgba8_with_icc(width, height, rgba8, dpi, icc_profile)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    write_file_atomic(path, &bytes)
}

pub(crate) fn atomic_temp_path(target: &Path, suffix: &str) -> PathBuf {
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("export");
    let pid = std::process::id();
    let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    parent.join(format!(".{file_name}.{pid}.{seq}.{suffix}"))
}

/// Atomically installs `tmp_path` over `target` without ever deleting `target` before the
/// replacement is safely moved into place.
///
/// On platforms/filesystems where `fs::rename` fails over an existing destination (such as
/// Windows under certain conditions), moves `target -> bak_path`, renames `tmp_path -> target`,
/// removes `bak_path` on success, and restores `bak_path -> target` if installation fails.
pub(crate) fn replace_file_atomic(tmp_path: &Path, target: &Path) -> std::io::Result<()> {
    let first_err = match fs::rename(tmp_path, target) {
        Ok(()) => return Ok(()),
        Err(err) => err,
    };

    if !target.exists() {
        let _ = fs::remove_file(tmp_path);
        return Err(first_err);
    }

    let bak_path = atomic_temp_path(target, "bak");
    if let Err(bak_err) = fs::rename(target, &bak_path) {
        let _ = fs::remove_file(tmp_path);
        return Err(bak_err);
    }

    match fs::rename(tmp_path, target) {
        Ok(()) => {
            let _ = fs::remove_file(&bak_path);
            Ok(())
        }
        Err(rename_err) => {
            let _ = fs::rename(&bak_path, target);
            let _ = fs::remove_file(tmp_path);
            Err(rename_err)
        }
    }
}

pub(crate) fn write_file_atomic_io(target: &Path, data: &[u8]) -> std::io::Result<()> {
    let tmp_path = atomic_temp_path(target, "tmp");

    let write_res = (|| -> std::io::Result<()> {
        let mut f = File::create(&tmp_path)?;
        f.write_all(data)?;
        f.flush()?;
        f.sync_all()?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    replace_file_atomic(&tmp_path, target)
}

fn write_file_atomic(target: &Path, data: &[u8]) -> Result<(), ExportError> {
    write_file_atomic_io(target, data).map_err(ExportError::Io)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::ImageDecoder;

    fn make_synthetic_buffer(width: u32, height: u32) -> RenderedImageBuffer {
        let mut rgba16_srgb = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                let r = ((x as f32 / (width.max(1) - 1).max(1) as f32) * 65535.0) as u16;
                let g = ((y as f32 / (height.max(1) - 1).max(1) as f32) * 65535.0) as u16;
                // Add a crisp high-contrast checkerboard accent to exercise sharpening & Lanczos3.
                let b = if ((x / 8) + (y / 8)) % 2 == 0 {
                    52_000
                } else {
                    12_000
                };
                rgba16_srgb.extend_from_slice(&[r, g, b, u16::MAX]);
            }
        }
        RenderedImageBuffer {
            width,
            height,
            rgba16_srgb,
        }
    }

    fn temp_export_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rawr_export_test_{label}_{}_{}",
            std::process::id(),
            TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Compares two encoded ICC v4 profiles while ignoring the 12-byte header
    /// creation timestamp (`bytes[24..36]`), which `moxcms` stamps from the
    /// wall clock and can tick across a second boundary during a test.
    fn assert_icc_profile_eq(actual: &[u8], expected: &[u8]) {
        assert_eq!(actual.len(), expected.len());
        assert!(actual.len() >= 128, "ICC header must be at least 128 bytes");
        assert_eq!(&actual[..24], &expected[..24]);
        assert_eq!(&actual[36..], &expected[36..]);
    }

    #[test]
    fn export_jpeg_with_embedded_display_p3_icc() {
        let dir = temp_export_dir("jpeg_p3");
        let buf = make_synthetic_buffer(64, 48);
        let settings = ExportSettings {
            format: ExportFormat::Jpeg,
            jpeg_quality: 94,
            color_space: OutputColorSpace::DisplayP3,
            resize: ResizeMode::Original,
            sharpening: OutputSharpening::Screen,
            metadata_policy: MetadataPolicy::StripGps,
            output_dir: dir.clone(),
            filename_template: "{orig}_p3".to_owned(),
            embed_icc: true,
            watermark: WatermarkSettings::default(),
        };

        let out_path = export_rendered_image(&buf, "DSC_0042.ARW", 1, &settings).unwrap();
        assert_eq!(out_path.file_name().unwrap(), "DSC_0042_p3.jpg");
        assert!(out_path.exists());

        let bytes = fs::read(&out_path).unwrap();
        let jpeg = img_parts::jpeg::Jpeg::from_bytes(bytes.clone().into()).unwrap();
        let embedded_icc = jpeg
            .icc_profile()
            .expect("JPEG should contain an embedded Display P3 ICC profile");
        let expected_icc = OutputColorSpace::DisplayP3.encode_icc_bytes().unwrap();
        assert_icc_profile_eq(embedded_icc.as_ref(), expected_icc.as_slice());

        // Ensure the resulting JPEG decodes cleanly with expected dimensions.
        let decoded = image::load_from_memory(&bytes).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (64, 48));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_tiff16_with_lanczos3_long_edge_resize() {
        let dir = temp_export_dir("tiff16_resize");
        let buf = make_synthetic_buffer(128, 96);
        let settings = ExportSettings {
            format: ExportFormat::Tiff16,
            color_space: OutputColorSpace::ProPhotoRgb,
            resize: ResizeMode::LongEdge(64),
            sharpening: OutputSharpening::GlossyPaper,
            output_dir: dir.clone(),
            filename_template: "{orig}_{seq:04}".to_owned(),
            embed_icc: true,
            ..Default::default()
        };

        let out_path = export_rendered_image(&buf, "IMG_9001.CR3", 7, &settings).unwrap();
        assert_eq!(out_path.file_name().unwrap(), "IMG_9001_0007.tif");

        let bytes = fs::read(&out_path).unwrap();
        let mut decoder =
            image::codecs::tiff::TiffDecoder::new(Cursor::new(bytes.as_slice())).unwrap();
        assert_eq!(decoder.dimensions(), (64, 48));
        assert_eq!(decoder.color_type(), image::ColorType::Rgb16);
        let embedded_icc = decoder
            .icc_profile()
            .unwrap()
            .expect("TIFF16 should embed ProPhoto RGB ICC profile");
        let expected_icc = OutputColorSpace::ProPhotoRgb.encode_icc_bytes().unwrap();
        assert_icc_profile_eq(embedded_icc.as_slice(), expected_icc.as_slice());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_png_with_embedded_adobe_rgb_icc() {
        let dir = temp_export_dir("png_adobe");
        let buf = make_synthetic_buffer(48, 32);
        let settings = ExportSettings {
            format: ExportFormat::Png,
            color_space: OutputColorSpace::AdobeRgb,
            resize: ResizeMode::MaxBounds {
                width: 32,
                height: 32,
            },
            sharpening: OutputSharpening::MattePaper,
            output_dir: dir.clone(),
            filename_template: "{orig}_adobe".to_owned(),
            embed_icc: true,
            ..Default::default()
        };

        let out_path = export_rendered_image(&buf, "studio.NEF", 2, &settings).unwrap();
        assert_eq!(out_path.file_name().unwrap(), "studio_adobe.png");

        let bytes = fs::read(&out_path).unwrap();
        let png = img_parts::png::Png::from_bytes(bytes.clone().into()).unwrap();
        let embedded_icc = png
            .icc_profile()
            .expect("PNG should contain an embedded Adobe RGB ICC profile");
        let expected_icc = OutputColorSpace::AdobeRgb.encode_icc_bytes().unwrap();
        assert_icc_profile_eq(embedded_icc.as_ref(), expected_icc.as_slice());

        let decoded = image::load_from_memory(&bytes).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (32, 21));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_webp_with_embedded_rec2020_icc() {
        let dir = temp_export_dir("webp_rec2020");
        let buf = make_synthetic_buffer(40, 30);
        let settings = ExportSettings {
            format: ExportFormat::WebP,
            color_space: OutputColorSpace::Rec2020,
            resize: ResizeMode::ScalePercent(50),
            output_dir: dir.clone(),
            filename_template: "{orig}".to_owned(),
            embed_icc: true,
            ..Default::default()
        };

        let out_path = export_rendered_image(&buf, "frame.RAF", 1, &settings).unwrap();
        assert_eq!(out_path.file_name().unwrap(), "frame.webp");

        let bytes = fs::read(&out_path).unwrap();
        let webp = img_parts::webp::WebP::from_bytes(bytes.clone().into()).unwrap();
        let embedded_icc = webp
            .icc_profile()
            .expect("WebP should contain an embedded Rec.2020 ICC profile");
        let expected_icc = OutputColorSpace::Rec2020.encode_icc_bytes().unwrap();
        assert_icc_profile_eq(embedded_icc.as_ref(), expected_icc.as_slice());

        let decoded = image::load_from_memory(&bytes).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (20, 15));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn filename_template_formatting() {
        assert_eq!(
            render_filename_template_with_date("{orig}", "IMG_1234.CR3", 1, "2026-12-25"),
            "IMG_1234"
        );
        assert_eq!(
            render_filename_template_with_date(
                "{date}_{orig}_{seq}",
                "DSC_0099.ARW",
                12,
                "2026-12-25"
            ),
            "2026-12-25_DSC_0099_0012"
        );
        assert_eq!(
            render_filename_template_with_date(
                "shoot-{seq:04}-{orig}-{seq:03}",
                "folder/nested/portrait.dng",
                7,
                "2026-12-25"
            ),
            "shoot-0007-portrait-007"
        );
        // Live `{date}` produces a valid YYYY-MM-DD prefix.
        let rendered = render_filename_template("{date}_{orig}_{seq}", "test.raf", 3);
        let parts: Vec<&str> = rendered.split('_').collect();
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0].len(), 10);
        assert_eq!(parts[1], "test");
        assert_eq!(parts[2], "0003");
    }

    #[test]
    fn export_progress_tracks_batch_state() {
        let mut progress = ExportProgress::new(3);
        assert_eq!(progress.fraction(), 0.0);
        progress.set_current("a.jpg");
        progress.record_success("a.jpg");
        progress.record_error("b.arw: decode failed");
        progress.record_success("c.jpg");
        progress.mark_finished();
        assert_eq!(progress.completed, 3);
        assert_eq!(progress.errors.len(), 1);
        assert!(progress.finished);
        assert!((progress.fraction() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn export_tiff8_without_icc_and_invalid_buffer_rejected() {
        let dir = temp_export_dir("tiff8_no_icc");
        let buf = make_synthetic_buffer(32, 24);
        let settings = ExportSettings {
            format: ExportFormat::Tiff8,
            color_space: OutputColorSpace::Srgb,
            output_dir: dir.clone(),
            filename_template: "{orig}".to_owned(),
            embed_icc: false,
            ..Default::default()
        };

        let out_path = export_rendered_image(&buf, "sample.dng", 1, &settings).unwrap();
        let bytes = fs::read(&out_path).unwrap();
        let mut decoder =
            image::codecs::tiff::TiffDecoder::new(Cursor::new(bytes.as_slice())).unwrap();
        assert_eq!(decoder.dimensions(), (32, 24));
        assert_eq!(decoder.color_type(), image::ColorType::Rgb8);
        assert!(decoder.icc_profile().unwrap().is_none());

        let bad_buf = RenderedImageBuffer {
            width: 16,
            height: 16,
            rgba16_srgb: vec![0; 10],
        };
        assert!(matches!(
            export_rendered_image(&bad_buf, "bad.arw", 1, &settings),
            Err(ExportError::InvalidBuffer { .. })
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_rendered_image_applies_text_watermark_end_to_end() {
        let dir = temp_export_dir("png_watermark");
        let buf = RenderedImageBuffer {
            width: 320,
            height: 200,
            rgba16_srgb: [8_000, 8_000, 8_000, u16::MAX].repeat(320 * 200),
        };
        let plain_settings = ExportSettings {
            format: ExportFormat::Png,
            color_space: OutputColorSpace::Srgb,
            output_dir: dir.clone(),
            filename_template: "{orig}_plain".to_owned(),
            embed_icc: false,
            watermark: WatermarkSettings::default(),
            ..Default::default()
        };
        let wm_settings = ExportSettings {
            filename_template: "{orig}_wm".to_owned(),
            watermark: WatermarkSettings {
                mode: WatermarkMode::Text,
                text: "© 2026 Studio".to_owned(),
                position: WatermarkPosition::BottomRight,
                opacity: 0.8,
                scale_percent: 6.0,
                margin_percent: 3.0,
                light_text: true,
                drop_shadow: true,
                ..Default::default()
            },
            ..plain_settings.clone()
        };

        let plain_path = export_rendered_image(&buf, "shot.arw", 1, &plain_settings).unwrap();
        let wm_path = export_rendered_image(&buf, "shot.arw", 1, &wm_settings).unwrap();

        let plain_img = image::open(&plain_path).unwrap().to_rgb8();
        let wm_img = image::open(&wm_path).unwrap().to_rgb8();

        // Top-left corner untouched; bottom-right quadrant visibly modified by text watermark.
        assert_eq!(plain_img.get_pixel(4, 4), wm_img.get_pixel(4, 4));
        let mut br_diffs = 0usize;
        for y in 100..200 {
            for x in 160..320 {
                if plain_img.get_pixel(x, y) != wm_img.get_pixel(x, y) {
                    br_diffs += 1;
                }
            }
        }
        assert!(
            br_diffs > 100,
            "expected watermarked PNG pixels in bottom-right, got {br_diffs}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_settings_serde_json_roundtrip_and_defaults() {
        let original = ExportSettings {
            format: ExportFormat::Png,
            jpeg_quality: 88,
            color_space: OutputColorSpace::DisplayP3,
            resize: ResizeMode::LongEdge(2048),
            sharpening: OutputSharpening::Screen,
            metadata_policy: MetadataPolicy::StripGps,
            output_dir: PathBuf::from("exports/client"),
            filename_template: "{date}_{orig}_{seq:04}".to_owned(),
            embed_icc: true,
            watermark: WatermarkSettings {
                mode: WatermarkMode::Text,
                text: "© 2026 Studio \"Rawr\"".to_owned(),
                image_path: Some(PathBuf::from("assets/logo.png")),
                position: WatermarkPosition::TopLeft,
                opacity: 0.75,
                scale_percent: 4.5,
                margin_percent: 3.0,
                light_text: false,
                drop_shadow: false,
            },
        };

        let json = test_json::to_string(&original).expect("serialize ExportSettings to JSON");
        assert!(json.contains("\"watermark\":{"));
        assert!(json.contains("\"mode\":\"text\""));
        assert!(json.contains("\"position\":\"top_left\""));

        let decoded: ExportSettings =
            test_json::from_str(&json).expect("deserialize ExportSettings from JSON");
        assert_eq!(decoded, original);

        // Legacy JSON missing the `watermark` field entirely must default gracefully.
        let legacy_json = r#"{"format":"tiff16","jpeg_quality":95,"embed_icc":false}"#;
        let legacy: ExportSettings =
            test_json::from_str(legacy_json).expect("deserialize legacy ExportSettings");
        assert_eq!(legacy.format, ExportFormat::Tiff16);
        assert_eq!(legacy.jpeg_quality, 95);
        assert!(!legacy.embed_icc);
        assert_eq!(legacy.watermark, WatermarkSettings::default());

        // Partial `watermark` object missing fields must fill remaining fields with defaults.
        let partial_wm_json = r#"{"watermark":{"mode":"image","position":"center"}}"#;
        let partial: ExportSettings =
            test_json::from_str(partial_wm_json).expect("deserialize partial watermark settings");
        let expected_wm = WatermarkSettings {
            mode: WatermarkMode::Image,
            position: WatermarkPosition::Center,
            ..Default::default()
        };
        assert_eq!(partial.watermark, expected_wm);
    }

    fn sample_source_metadata() -> ExportSourceMetadata {
        ExportSourceMetadata {
            make: Some("Nikon".to_owned()),
            model: Some("Z8".to_owned()),
            lens: Some("NIKKOR Z 50mm f/1.2 S".to_owned()),
            iso: Some(400),
            aperture: Some(2.0),
            focal_length_mm: Some(50.0),
            shutter_speed: Some("1/1000s".to_owned()),
            capture_date: Some("2026-08-14".to_owned()),
            title: Some("Harbor Sunrise".to_owned()),
            caption: Some("Calm morning reflection on the pier".to_owned()),
            keywords: vec![
                "harbor".to_owned(),
                "sunrise".to_owned(),
                "seascape".to_owned(),
            ],
            rating: 5,
            source_exif_raw: None,
        }
    }

    /// Builds a minimal valid little-endian TIFF containing Make, Model, and GPSInfoIFDPointer (0x8825).
    fn sample_raw_exif_with_gps() -> Vec<u8> {
        let mut buf = vec![0u8; 200];
        buf[0..4].copy_from_slice(b"II\x2A\x00");
        buf[4..8].copy_from_slice(&8u32.to_le_bytes());
        // IFD0: 3 entries
        buf[8..10].copy_from_slice(&3u16.to_le_bytes());
        let make = b"Fujifilm\0";
        let model = b"X-T5\0";
        buf[64..64 + make.len()].copy_from_slice(make);
        buf[80..80 + model.len()].copy_from_slice(model);
        // Make (0x010F)
        buf[10..12].copy_from_slice(&0x010Fu16.to_le_bytes());
        buf[12..14].copy_from_slice(&2u16.to_le_bytes());
        buf[14..18].copy_from_slice(&(make.len() as u32).to_le_bytes());
        buf[18..22].copy_from_slice(&64u32.to_le_bytes());
        // Model (0x0110)
        buf[22..24].copy_from_slice(&0x0110u16.to_le_bytes());
        buf[24..26].copy_from_slice(&2u16.to_le_bytes());
        buf[26..30].copy_from_slice(&(model.len() as u32).to_le_bytes());
        buf[30..34].copy_from_slice(&80u32.to_le_bytes());
        // GPSInfoIFDPointer (0x8825) -> 120
        buf[34..36].copy_from_slice(&0x8825u16.to_le_bytes());
        buf[36..38].copy_from_slice(&4u16.to_le_bytes());
        buf[38..42].copy_from_slice(&1u32.to_le_bytes());
        buf[42..46].copy_from_slice(&120u32.to_le_bytes());
        // next_ifd = 0
        buf[46..50].copy_from_slice(&0u32.to_le_bytes());
        // GPS IFD at 120
        buf[120..122].copy_from_slice(&1u16.to_le_bytes());
        buf[122..124].copy_from_slice(&0x0001u16.to_le_bytes());
        buf[124..126].copy_from_slice(&2u16.to_le_bytes());
        buf[126..130].copy_from_slice(&2u32.to_le_bytes());
        buf[130..132].copy_from_slice(b"N\0");
        buf[134..138].copy_from_slice(&0u32.to_le_bytes());
        buf
    }

    fn tiff_ifd0_has_tag_le(tiff: &[u8], target_tag: u16) -> bool {
        if tiff.len() < 10 || &tiff[0..4] != b"II\x2A\x00" {
            return false;
        }
        let ifd0 = u32::from_le_bytes(tiff[4..8].try_into().unwrap()) as usize;
        let count = u16::from_le_bytes(tiff[ifd0..ifd0 + 2].try_into().unwrap()) as usize;
        for i in 0..count {
            let pos = ifd0 + 2 + i * 12;
            let tag = u16::from_le_bytes(tiff[pos..pos + 2].try_into().unwrap());
            if tag == target_tag {
                return true;
            }
        }
        false
    }

    fn extract_jpeg_xmp(jpeg: &img_parts::jpeg::Jpeg) -> Option<String> {
        jpeg.segments().iter().find_map(|seg| {
            if seg.marker() == jpeg_markers::APP1
                && seg.contents().starts_with(JPEG_XMP_APP1_PREFIX)
            {
                let xmp = &seg.contents()[JPEG_XMP_APP1_PREFIX.len()..];
                String::from_utf8(xmp.to_vec()).ok()
            } else {
                None
            }
        })
    }

    fn extract_png_xmp(png: &img_parts::png::Png) -> Option<String> {
        let mut expected_header = Vec::from(PNG_XMP_KEYWORD);
        expected_header.extend_from_slice(&[0, 0, 0, 0, 0]);
        png.chunks_by_type(PNG_ITXT_CHUNK_TYPE).find_map(|chunk| {
            if chunk.contents().starts_with(&expected_header) {
                let xmp = &chunk.contents()[expected_header.len()..];
                String::from_utf8(xmp.to_vec()).ok()
            } else {
                None
            }
        })
    }

    #[test]
    fn export_jpeg_and_png_metadata_keep_all_strip_gps_and_strip_all() {
        let dir = temp_export_dir("metadata_policies");
        let buf = make_synthetic_buffer(48, 36);
        let synth_meta = sample_source_metadata();

        // 1. JPEG KeepAll (synthesized EXIF + XMP + ICC)
        let jpeg_keep_settings = ExportSettings {
            format: ExportFormat::Jpeg,
            jpeg_quality: 90,
            color_space: OutputColorSpace::DisplayP3,
            metadata_policy: MetadataPolicy::KeepAll,
            output_dir: dir.clone(),
            filename_template: "{orig}_keep".to_owned(),
            embed_icc: true,
            ..Default::default()
        };
        let jpg_keep_path = export_rendered_image_with_metadata(
            &buf,
            "DSC_1001.NEF",
            1,
            &jpeg_keep_settings,
            Some(&synth_meta),
        )
        .unwrap();
        let jpg_bytes = fs::read(&jpg_keep_path).unwrap();
        let jpg = img_parts::jpeg::Jpeg::from_bytes(jpg_bytes.clone().into()).unwrap();
        let jpg_exif = jpg.exif().expect("JPEG KeepAll must contain EXIF");
        assert_eq!(&jpg_exif[0..4], b"II\x2A\x00");
        assert_eq!(
            extract_source_exif_bytes(&jpg_keep_path).as_deref(),
            Some(jpg_exif.as_ref())
        );
        let jpg_xmp = extract_jpeg_xmp(&jpg).expect("JPEG KeepAll must contain APP1 XMP");
        assert!(jpg_xmp.contains("Harbor Sunrise"));
        assert!(jpg_xmp.contains("Calm morning reflection on the pier"));
        assert!(jpg_xmp.contains("<rdf:li>harbor</rdf:li>"));
        assert!(jpg_xmp.contains("<rdf:li>seascape</rdf:li>"));
        assert!(jpg_xmp.contains("xmp:Rating=\"5\""));
        assert!(jpg_xmp.contains("NIKKOR Z 50mm f/1.2 S"));
        assert!(jpg.icc_profile().is_some());
        assert_eq!(image::load_from_memory(&jpg_bytes).unwrap().width(), 48);

        // 2. PNG KeepAll (synthesized EXIF + iTXt XMP + ICC)
        let png_keep_settings = ExportSettings {
            format: ExportFormat::Png,
            color_space: OutputColorSpace::AdobeRgb,
            metadata_policy: MetadataPolicy::KeepAll,
            output_dir: dir.clone(),
            filename_template: "{orig}_keep".to_owned(),
            embed_icc: true,
            ..Default::default()
        };
        let png_keep_path = export_rendered_image_with_metadata(
            &buf,
            "DSC_1001.NEF",
            1,
            &png_keep_settings,
            Some(&synth_meta),
        )
        .unwrap();
        let png_bytes = fs::read(&png_keep_path).unwrap();
        let png = img_parts::png::Png::from_bytes(png_bytes.clone().into()).unwrap();
        let png_exif = png.exif().expect("PNG KeepAll must contain eXIf chunk");
        assert_eq!(&png_exif[0..4], b"II\x2A\x00");
        assert_eq!(
            extract_source_exif_bytes(&png_keep_path).as_deref(),
            Some(png_exif.as_ref())
        );
        let png_xmp = extract_png_xmp(&png).expect("PNG KeepAll must contain iTXt XMP chunk");
        assert!(png_xmp.contains("Harbor Sunrise"));
        assert!(png_xmp.contains("<rdf:li>sunrise</rdf:li>"));
        assert!(png.icc_profile().is_some());
        assert_eq!(image::load_from_memory(&png_bytes).unwrap().width(), 48);

        // 3. WebP KeepAll (EXIF + XMP + ICC)
        let webp_keep_settings = ExportSettings {
            format: ExportFormat::WebP,
            color_space: OutputColorSpace::DisplayP3,
            metadata_policy: MetadataPolicy::KeepAll,
            output_dir: dir.clone(),
            filename_template: "{orig}_keep".to_owned(),
            embed_icc: true,
            ..Default::default()
        };
        let webp_keep_path = export_rendered_image_with_metadata(
            &buf,
            "DSC_1001.NEF",
            1,
            &webp_keep_settings,
            Some(&synth_meta),
        )
        .unwrap();
        let webp_bytes = fs::read(&webp_keep_path).unwrap();
        let webp = img_parts::webp::WebP::from_bytes(webp_bytes.clone().into()).unwrap();
        assert!(webp.icc_profile().is_some());
        assert!(webp.exif().is_some());
        let webp_xmp_chunk = webp
            .chunk_by_id(WEBP_CHUNK_XMP)
            .and_then(|c| c.content().data())
            .expect("WebP KeepAll must contain XMP chunk");
        let webp_xmp = String::from_utf8(webp_xmp_chunk.to_vec()).unwrap();
        assert!(webp_xmp.contains("Harbor Sunrise"));
        assert_eq!(image::load_from_memory(&webp_bytes).unwrap().width(), 48);

        // 4. StripGps on JPEG and PNG with raw source EXIF containing GPS (0x8825)
        let mut gps_meta = synth_meta.clone();
        gps_meta.source_exif_raw = Some(sample_raw_exif_with_gps());

        for format in [ExportFormat::Jpeg, ExportFormat::Png] {
            let strip_gps_settings = ExportSettings {
                format,
                metadata_policy: MetadataPolicy::StripGps,
                output_dir: dir.clone(),
                filename_template: "{orig}_nogps".to_owned(),
                embed_icc: true,
                ..Default::default()
            };
            let out = export_rendered_image_with_metadata(
                &buf,
                "GPS_SHOT.JPG",
                2,
                &strip_gps_settings,
                Some(&gps_meta),
            )
            .unwrap();
            let extracted_exif =
                extract_source_exif_bytes(&out).expect("StripGps must preserve non-GPS EXIF");
            assert!(
                !tiff_ifd0_has_tag_le(&extracted_exif, 0x8825),
                "GPS pointer 0x8825 must be stripped for {format:?}"
            );
            assert!(
                tiff_ifd0_has_tag_le(&extracted_exif, 0x010F),
                "Make tag 0x010F must survive GPS stripping for {format:?}"
            );
            assert!(
                tiff_ifd0_has_tag_le(&extracted_exif, 0x0110),
                "Model tag 0x0110 must survive GPS stripping for {format:?}"
            );
        }

        // 5. StripAll on JPEG and PNG: EXIF and XMP absent, ICC preserved
        for format in [ExportFormat::Jpeg, ExportFormat::Png] {
            let strip_all_settings = ExportSettings {
                format,
                color_space: OutputColorSpace::DisplayP3,
                metadata_policy: MetadataPolicy::StripAll,
                output_dir: dir.clone(),
                filename_template: "{orig}_strip".to_owned(),
                embed_icc: true,
                ..Default::default()
            };
            let out = export_rendered_image_with_metadata(
                &buf,
                "PRIVATE.ARW",
                3,
                &strip_all_settings,
                Some(&gps_meta),
            )
            .unwrap();
            let raw = fs::read(&out).unwrap();
            match format {
                ExportFormat::Jpeg => {
                    let parsed = img_parts::jpeg::Jpeg::from_bytes(raw.into()).unwrap();
                    assert!(parsed.exif().is_none(), "StripAll JPEG must omit EXIF");
                    assert!(
                        extract_jpeg_xmp(&parsed).is_none(),
                        "StripAll JPEG must omit XMP"
                    );
                    assert!(
                        parsed.icc_profile().is_some(),
                        "StripAll JPEG must preserve ICC profile when embed_icc is true"
                    );
                }
                ExportFormat::Png => {
                    let parsed = img_parts::png::Png::from_bytes(raw.into()).unwrap();
                    assert!(parsed.exif().is_none(), "StripAll PNG must omit EXIF");
                    assert!(
                        extract_png_xmp(&parsed).is_none(),
                        "StripAll PNG must omit XMP"
                    );
                    assert!(
                        parsed.icc_profile().is_some(),
                        "StripAll PNG must preserve ICC profile when embed_icc is true"
                    );
                }
                _ => unreachable!(),
            }
        }

        // 6. extract_source_exif_bytes returns None gracefully on RAW-like non-container files.
        let fake_raw = dir.join("sample.arw");
        fs::write(&fake_raw, b"II\x2A\x00\x08\x00\x00\x00not_a_jpeg_or_png").unwrap();
        assert!(extract_source_exif_bytes(&fake_raw).is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_hdr_formats_end_to_end() {
        assert_eq!(ExportFormat::ALL.len(), 11);
        assert_eq!(
            ExportFormat::JpegHdrGainMap.label(),
            "JPEG HDR (UltraHDR Gain Map)"
        );
        assert_eq!(ExportFormat::JpegHdrGainMap.extension(), "jpg");
        assert_eq!(
            ExportFormat::Tiff16Hdr.label(),
            "TIFF 16-bit HDR (PQ Rec.2100)"
        );
        assert_eq!(ExportFormat::Tiff16Hdr.extension(), "tif");
        assert_eq!(ExportFormat::Avif.label(), "AVIF (Modern HDR/Web)");
        assert_eq!(ExportFormat::Avif.extension(), "avif");
        assert_eq!(
            ExportFormat::AvifHdr10.label(),
            "AVIF 10-bit HDR (PQ Rec.2100)"
        );
        assert_eq!(ExportFormat::AvifHdr10.extension(), "avif");
        assert_eq!(ExportFormat::Psd16.label(), "Photoshop PSD (16-bit)");
        assert_eq!(ExportFormat::Psd16.extension(), "psd");
        assert_eq!(ExportFormat::DngLinear.label(), "Linear DNG (16-bit)");
        assert_eq!(ExportFormat::DngLinear.extension(), "dng");

        let dir = temp_export_dir("hdr_e2e");
        let buf = make_synthetic_buffer(48, 32);
        let meta = ExportSourceMetadata {
            make: Some("Sony".to_owned()),
            model: Some("ILCE-7M4".to_owned()),
            rating: 4,
            ..Default::default()
        };

        let jpeg_hdr_settings = ExportSettings {
            format: ExportFormat::JpegHdrGainMap,
            output_dir: dir.clone(),
            filename_template: "{orig}_uhdr".to_owned(),
            ..Default::default()
        };
        let uhdr_path =
            export_rendered_image_with_metadata(&buf, "sunset", 1, &jpeg_hdr_settings, Some(&meta))
                .expect("UltraHDR export should succeed");
        assert_eq!(uhdr_path.extension().and_then(|e| e.to_str()), Some("jpg"));
        let uhdr_bytes = fs::read(&uhdr_path).unwrap();
        assert!(uhdr_bytes.windows(4).any(|w| w == b"MPF\0"));
        assert!(String::from_utf8_lossy(&uhdr_bytes).contains("hdrgm:Version=\"1.0\""));

        let tiff_hdr_settings = ExportSettings {
            format: ExportFormat::Tiff16Hdr,
            output_dir: dir.clone(),
            filename_template: "{orig}_pq".to_owned(),
            ..Default::default()
        };
        let pq_path =
            export_rendered_image_with_metadata(&buf, "sunset", 2, &tiff_hdr_settings, Some(&meta))
                .expect("PQ TIFF16 export should succeed");
        assert_eq!(pq_path.extension().and_then(|e| e.to_str()), Some("tif"));
        let pq_bytes = fs::read(&pq_path).unwrap();
        let dec = image::codecs::tiff::TiffDecoder::new(Cursor::new(&pq_bytes)).unwrap();
        assert_eq!(dec.dimensions(), (48, 32));
        assert_eq!(dec.color_type(), image::ColorType::Rgb16);

        let avif_hdr_settings = ExportSettings {
            format: ExportFormat::AvifHdr10,
            jpeg_quality: 86,
            output_dir: dir.clone(),
            filename_template: "{orig}_pq10".to_owned(),
            ..Default::default()
        };
        let avif_hdr_path = export_rendered_image(&buf, "sunset", 3, &avif_hdr_settings)
            .expect("AVIF 10-bit PQ HDR export should succeed");
        assert_eq!(avif_hdr_path.file_name().unwrap(), "sunset_pq10.avif");
        let avif_hdr_bytes = fs::read(&avif_hdr_path).unwrap();
        assert_eq!(&avif_hdr_bytes[4..12], b"ftypavif");
        let expected_colr_nclx: [u8; 15] = [
            b'c', b'o', b'l', b'r', b'n', b'c', b'l', b'x', 0x00, 0x09, 0x00, 0x10, 0x00, 0x09,
            0x80,
        ];
        assert!(
            avif_hdr_bytes
                .windows(expected_colr_nclx.len())
                .any(|w| w == expected_colr_nclx),
            "exported AvifHdr10 file must contain `colr(nclx)` BT.2020/PQ marker"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_professional_formats_dng_avif_psd16_end_to_end() {
        let dir = temp_export_dir("pro_formats_e2e");
        let buf = make_synthetic_buffer(48, 32);
        let meta = sample_source_metadata();

        // 1. Linear DNG 1.4
        let dng_settings = ExportSettings {
            format: ExportFormat::DngLinear,
            resize: ResizeMode::LongEdge(24),
            sharpening: OutputSharpening::None,
            metadata_policy: MetadataPolicy::KeepAll,
            output_dir: dir.clone(),
            filename_template: "{orig}_linear".to_owned(),
            ..Default::default()
        };
        let dng_path =
            export_rendered_image_with_metadata(&buf, "RAW_001.ARW", 1, &dng_settings, Some(&meta))
                .expect("Linear DNG export should succeed");
        assert_eq!(dng_path.file_name().unwrap(), "RAW_001_linear.dng");
        let dng_bytes = fs::read(&dng_path).unwrap();
        assert_eq!(&dng_bytes[0..4], b"II\x2A\x00");
        assert!(String::from_utf8_lossy(&dng_bytes).contains("Harbor Sunrise"));

        // 2. AVIF
        let avif_settings = ExportSettings {
            format: ExportFormat::Avif,
            jpeg_quality: 86,
            color_space: OutputColorSpace::DisplayP3,
            resize: ResizeMode::Original,
            sharpening: OutputSharpening::Screen,
            metadata_policy: MetadataPolicy::KeepAll,
            output_dir: dir.clone(),
            filename_template: "{orig}_web".to_owned(),
            embed_icc: true,
            ..Default::default()
        };
        let avif_path = export_rendered_image_with_metadata(
            &buf,
            "RAW_001.ARW",
            1,
            &avif_settings,
            Some(&meta),
        )
        .expect("AVIF export should succeed");
        assert_eq!(avif_path.file_name().unwrap(), "RAW_001_web.avif");
        let avif_bytes = fs::read(&avif_path).unwrap();
        assert_eq!(&avif_bytes[4..12], b"ftypavif");
        assert!(avif_bytes.len() > 200);

        // 3. 16-bit Photoshop PSD
        let psd_settings = ExportSettings {
            format: ExportFormat::Psd16,
            color_space: OutputColorSpace::AdobeRgb,
            resize: ResizeMode::Original,
            metadata_policy: MetadataPolicy::KeepAll,
            output_dir: dir.clone(),
            filename_template: "{orig}_edit".to_owned(),
            embed_icc: true,
            ..Default::default()
        };
        let psd_path =
            export_rendered_image_with_metadata(&buf, "RAW_001.ARW", 1, &psd_settings, Some(&meta))
                .expect("PSD16 export should succeed");
        assert_eq!(psd_path.file_name().unwrap(), "RAW_001_edit.psd");
        let psd_bytes = fs::read(&psd_path).unwrap();
        assert_eq!(&psd_bytes[0..4], b"8BPS");
        assert_eq!(
            u16::from_be_bytes(psd_bytes[22..24].try_into().unwrap()),
            16
        );
        assert!(psd_bytes.windows(4).any(|w| w == b"8BIM"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn print_tiff_embeds_dpi_resolution_and_icc_profile_tag() {
        let dir = temp_export_dir("print_tiff_icc");
        let out_path = dir.join("nested").join("gallery_print.tif");
        let (w, h) = (20u32, 14u32);
        let mut rgba8 = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                rgba8.extend_from_slice(&[(x * 12) as u8, (y * 16) as u8, 180, 255]);
            }
        }
        let adobe_icc = OutputColorSpace::AdobeRgb.encode_icc_bytes().unwrap();

        write_print_tiff_rgba8_with_icc(&out_path, w, h, &rgba8, 300, Some(&adobe_icc))
            .expect("Print TIFF write should succeed");

        let bytes = fs::read(&out_path).unwrap();
        assert_eq!(&bytes[0..4], b"II\x2A\x00");

        // Decode with `image::codecs::tiff::TiffDecoder` and confirm dimensions, color type, and ICC.
        let mut decoder =
            image::codecs::tiff::TiffDecoder::new(Cursor::new(bytes.as_slice())).unwrap();
        assert_eq!(decoder.dimensions(), (w, h));
        assert_eq!(decoder.color_type(), image::ColorType::Rgb8);
        let decoded_icc = decoder
            .icc_profile()
            .unwrap()
            .expect("Print TIFF must embed ICCProfile tag 34675");
        assert_eq!(decoded_icc, adobe_icc);

        // Verify strictly ascending IFD0 tags and exact XResolution/YResolution/ResolutionUnit values.
        let ifd0_off = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let entry_count =
            u16::from_le_bytes(bytes[ifd0_off..ifd0_off + 2].try_into().unwrap()) as usize;
        let mut prev_tag = 0u16;
        let mut x_res = None;
        let mut y_res = None;
        let mut res_unit = None;
        let mut icc_tag_seen = false;
        for i in 0..entry_count {
            let pos = ifd0_off + 2 + i * 12;
            let tag = u16::from_le_bytes(bytes[pos..pos + 2].try_into().unwrap());
            assert!(tag > prev_tag, "Print TIFF tags must be strictly ascending");
            prev_tag = tag;
            let val_or_off = u32::from_le_bytes(bytes[pos + 8..pos + 12].try_into().unwrap());
            match tag {
                282 => {
                    let off = val_or_off as usize;
                    let num = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
                    let den = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap());
                    x_res = Some((num, den));
                }
                283 => {
                    let off = val_or_off as usize;
                    let num = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
                    let den = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap());
                    y_res = Some((num, den));
                }
                296 => {
                    res_unit = Some(u16::from_le_bytes(
                        bytes[pos + 8..pos + 10].try_into().unwrap(),
                    ));
                }
                34_675 => icc_tag_seen = true,
                _ => {}
            }
        }
        assert_eq!(x_res, Some((300, 1)));
        assert_eq!(y_res, Some((300, 1)));
        assert_eq!(res_unit, Some(2)); // Inches
        assert!(icc_tag_seen);

        let _ = fs::remove_dir_all(&dir);
    }

    /// Minimal zero-dependency serde JSON serializer/deserializer for unit testing
    /// `Serialize`/`Deserialize` roundtrips without adding `serde_json` to `Cargo.toml`.
    mod test_json {
        use serde::de::{
            self, DeserializeSeed, EnumAccess, MapAccess, SeqAccess, VariantAccess, Visitor,
        };
        use serde::ser::{
            self, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant,
            SerializeTuple, SerializeTupleStruct, SerializeTupleVariant,
        };
        use serde::{Deserialize, Serialize};
        use std::fmt;

        #[derive(Debug)]
        pub struct Error(String);

        impl fmt::Display for Error {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }
        impl std::error::Error for Error {}
        impl ser::Error for Error {
            fn custom<T: fmt::Display>(msg: T) -> Self {
                Self(msg.to_string())
            }
        }
        impl de::Error for Error {
            fn custom<T: fmt::Display>(msg: T) -> Self {
                Self(msg.to_string())
            }
        }

        pub fn to_string<T: Serialize>(value: &T) -> Result<String, Error> {
            let mut ser = JsonSerializer { out: String::new() };
            value.serialize(&mut ser)?;
            Ok(ser.out)
        }

        pub fn from_str<'a, T: Deserialize<'a>>(input: &'a str) -> Result<T, Error> {
            let mut de = JsonDeserializer { input };
            let val = T::deserialize(&mut de)?;
            de.skip_ws();
            if !de.input.is_empty() {
                return Err(Error(format!("trailing characters: {}", de.input)));
            }
            Ok(val)
        }

        struct JsonSerializer {
            out: String,
        }

        impl JsonSerializer {
            fn write_escaped_str(&mut self, v: &str) {
                self.out.push('"');
                for ch in v.chars() {
                    match ch {
                        '"' => self.out.push_str("\\\""),
                        '\\' => self.out.push_str("\\\\"),
                        '\n' => self.out.push_str("\\n"),
                        '\r' => self.out.push_str("\\r"),
                        '\t' => self.out.push_str("\\t"),
                        c => self.out.push(c),
                    }
                }
                self.out.push('"');
            }
        }

        impl ser::Serializer for &mut JsonSerializer {
            type Ok = ();
            type Error = Error;
            type SerializeSeq = Self;
            type SerializeTuple = Self;
            type SerializeTupleStruct = Self;
            type SerializeTupleVariant = Self;
            type SerializeMap = Self;
            type SerializeStruct = Self;
            type SerializeStructVariant = Self;

            fn serialize_bool(self, v: bool) -> Result<(), Error> {
                self.out.push_str(if v { "true" } else { "false" });
                Ok(())
            }
            fn serialize_i8(self, v: i8) -> Result<(), Error> {
                self.serialize_i64(i64::from(v))
            }
            fn serialize_i16(self, v: i16) -> Result<(), Error> {
                self.serialize_i64(i64::from(v))
            }
            fn serialize_i32(self, v: i32) -> Result<(), Error> {
                self.serialize_i64(i64::from(v))
            }
            fn serialize_i64(self, v: i64) -> Result<(), Error> {
                self.out.push_str(&v.to_string());
                Ok(())
            }
            fn serialize_u8(self, v: u8) -> Result<(), Error> {
                self.serialize_u64(u64::from(v))
            }
            fn serialize_u16(self, v: u16) -> Result<(), Error> {
                self.serialize_u64(u64::from(v))
            }
            fn serialize_u32(self, v: u32) -> Result<(), Error> {
                self.serialize_u64(u64::from(v))
            }
            fn serialize_u64(self, v: u64) -> Result<(), Error> {
                self.out.push_str(&v.to_string());
                Ok(())
            }
            fn serialize_f32(self, v: f32) -> Result<(), Error> {
                self.out.push_str(&v.to_string());
                Ok(())
            }
            fn serialize_f64(self, v: f64) -> Result<(), Error> {
                self.out.push_str(&v.to_string());
                Ok(())
            }
            fn serialize_char(self, v: char) -> Result<(), Error> {
                let mut buf = [0u8; 4];
                self.serialize_str(v.encode_utf8(&mut buf))
            }
            fn serialize_str(self, v: &str) -> Result<(), Error> {
                self.write_escaped_str(v);
                Ok(())
            }
            fn serialize_bytes(self, _v: &[u8]) -> Result<(), Error> {
                Err(Error("bytes unsupported".to_owned()))
            }
            fn serialize_none(self) -> Result<(), Error> {
                self.out.push_str("null");
                Ok(())
            }
            fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<(), Error> {
                value.serialize(self)
            }
            fn serialize_unit(self) -> Result<(), Error> {
                self.out.push_str("null");
                Ok(())
            }
            fn serialize_unit_struct(self, _name: &'static str) -> Result<(), Error> {
                self.serialize_unit()
            }
            fn serialize_unit_variant(
                self,
                _name: &'static str,
                _variant_index: u32,
                variant: &'static str,
            ) -> Result<(), Error> {
                self.serialize_str(variant)
            }
            fn serialize_newtype_struct<T: ?Sized + Serialize>(
                self,
                _name: &'static str,
                value: &T,
            ) -> Result<(), Error> {
                value.serialize(self)
            }
            fn serialize_newtype_variant<T: ?Sized + Serialize>(
                self,
                _name: &'static str,
                _variant_index: u32,
                variant: &'static str,
                value: &T,
            ) -> Result<(), Error> {
                self.out.push('{');
                self.write_escaped_str(variant);
                self.out.push(':');
                value.serialize(&mut *self)?;
                self.out.push('}');
                Ok(())
            }
            fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Error> {
                self.out.push('[');
                Ok(self)
            }
            fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, Error> {
                self.serialize_seq(Some(len))
            }
            fn serialize_tuple_struct(
                self,
                _name: &'static str,
                len: usize,
            ) -> Result<Self::SerializeTupleStruct, Error> {
                self.serialize_seq(Some(len))
            }
            fn serialize_tuple_variant(
                self,
                _name: &'static str,
                _variant_index: u32,
                variant: &'static str,
                _len: usize,
            ) -> Result<Self::SerializeTupleVariant, Error> {
                self.out.push('{');
                self.write_escaped_str(variant);
                self.out.push_str(":[");
                Ok(self)
            }
            fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Error> {
                self.out.push('{');
                Ok(self)
            }
            fn serialize_struct(
                self,
                _name: &'static str,
                len: usize,
            ) -> Result<Self::SerializeStruct, Error> {
                self.serialize_map(Some(len))
            }
            fn serialize_struct_variant(
                self,
                _name: &'static str,
                _variant_index: u32,
                variant: &'static str,
                _len: usize,
            ) -> Result<Self::SerializeStructVariant, Error> {
                self.out.push('{');
                self.write_escaped_str(variant);
                self.out.push_str(":{");
                Ok(self)
            }
        }

        impl SerializeSeq for &mut JsonSerializer {
            type Ok = ();
            type Error = Error;
            fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Error> {
                if !self.out.ends_with('[') {
                    self.out.push(',');
                }
                value.serialize(&mut **self)
            }
            fn end(self) -> Result<(), Error> {
                self.out.push(']');
                Ok(())
            }
        }

        impl SerializeTuple for &mut JsonSerializer {
            type Ok = ();
            type Error = Error;
            fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Error> {
                SerializeSeq::serialize_element(self, value)
            }
            fn end(self) -> Result<(), Error> {
                SerializeSeq::end(self)
            }
        }

        impl SerializeTupleStruct for &mut JsonSerializer {
            type Ok = ();
            type Error = Error;
            fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Error> {
                SerializeSeq::serialize_element(self, value)
            }
            fn end(self) -> Result<(), Error> {
                SerializeSeq::end(self)
            }
        }

        impl SerializeTupleVariant for &mut JsonSerializer {
            type Ok = ();
            type Error = Error;
            fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Error> {
                if !self.out.ends_with('[') {
                    self.out.push(',');
                }
                value.serialize(&mut **self)
            }
            fn end(self) -> Result<(), Error> {
                self.out.push_str("]}");
                Ok(())
            }
        }

        impl SerializeMap for &mut JsonSerializer {
            type Ok = ();
            type Error = Error;
            fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), Error> {
                if !self.out.ends_with('{') {
                    self.out.push(',');
                }
                key.serialize(&mut **self)
            }
            fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Error> {
                self.out.push(':');
                value.serialize(&mut **self)
            }
            fn end(self) -> Result<(), Error> {
                self.out.push('}');
                Ok(())
            }
        }

        impl SerializeStruct for &mut JsonSerializer {
            type Ok = ();
            type Error = Error;
            fn serialize_field<T: ?Sized + Serialize>(
                &mut self,
                key: &'static str,
                value: &T,
            ) -> Result<(), Error> {
                if !self.out.ends_with('{') {
                    self.out.push(',');
                }
                self.write_escaped_str(key);
                self.out.push(':');
                value.serialize(&mut **self)
            }
            fn end(self) -> Result<(), Error> {
                self.out.push('}');
                Ok(())
            }
        }

        impl SerializeStructVariant for &mut JsonSerializer {
            type Ok = ();
            type Error = Error;
            fn serialize_field<T: ?Sized + Serialize>(
                &mut self,
                key: &'static str,
                value: &T,
            ) -> Result<(), Error> {
                SerializeStruct::serialize_field(self, key, value)
            }
            fn end(self) -> Result<(), Error> {
                self.out.push_str("}}");
                Ok(())
            }
        }

        struct JsonDeserializer<'de> {
            input: &'de str,
        }

        impl<'de> JsonDeserializer<'de> {
            fn skip_ws(&mut self) {
                self.input = self.input.trim_start();
            }

            fn peek(&mut self) -> Result<char, Error> {
                self.skip_ws();
                self.input
                    .chars()
                    .next()
                    .ok_or_else(|| Error("unexpected EOF".to_owned()))
            }

            fn next_char(&mut self) -> Result<char, Error> {
                let ch = self.peek()?;
                self.input = &self.input[ch.len_utf8()..];
                Ok(ch)
            }

            fn parse_string(&mut self) -> Result<String, Error> {
                if self.next_char()? != '"' {
                    return Err(Error("expected '\"'".to_owned()));
                }
                let mut out = String::new();
                let mut chars = self.input.chars();
                while let Some(ch) = chars.next() {
                    match ch {
                        '"' => {
                            self.input = chars.as_str();
                            return Ok(out);
                        }
                        '\\' => {
                            let esc = chars
                                .next()
                                .ok_or_else(|| Error("unterminated escape".to_owned()))?;
                            match esc {
                                '"' => out.push('"'),
                                '\\' => out.push('\\'),
                                '/' => out.push('/'),
                                'n' => out.push('\n'),
                                'r' => out.push('\r'),
                                't' => out.push('\t'),
                                other => out.push(other),
                            }
                        }
                        c => out.push(c),
                    }
                }
                Err(Error("unterminated string".to_owned()))
            }

            fn parse_number_token(&mut self) -> Result<&'de str, Error> {
                self.skip_ws();
                let end = self
                    .input
                    .find(|c: char| !matches!(c, '0'..='9' | '-' | '+' | '.' | 'e' | 'E'))
                    .unwrap_or(self.input.len());
                if end == 0 {
                    return Err(Error(format!("expected number at {}", self.input)));
                }
                let token = &self.input[..end];
                self.input = &self.input[end..];
                Ok(token)
            }
        }

        impl<'de> de::Deserializer<'de> for &mut JsonDeserializer<'de> {
            type Error = Error;

            fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
                match self.peek()? {
                    'n' => self.deserialize_unit(visitor),
                    't' | 'f' => self.deserialize_bool(visitor),
                    '"' => self.deserialize_string(visitor),
                    '[' => self.deserialize_seq(visitor),
                    '{' => self.deserialize_map(visitor),
                    _ => self.deserialize_f64(visitor),
                }
            }

            fn deserialize_bool<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
                self.skip_ws();
                if let Some(rest) = self.input.strip_prefix("true") {
                    self.input = rest;
                    visitor.visit_bool(true)
                } else if let Some(rest) = self.input.strip_prefix("false") {
                    self.input = rest;
                    visitor.visit_bool(false)
                } else {
                    Err(Error("expected bool".to_owned()))
                }
            }

            fn deserialize_i8<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
                let n: i8 = self
                    .parse_number_token()?
                    .parse()
                    .map_err(|e| Error(format!("{e}")))?;
                v.visit_i8(n)
            }
            fn deserialize_i16<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
                let n: i16 = self
                    .parse_number_token()?
                    .parse()
                    .map_err(|e| Error(format!("{e}")))?;
                v.visit_i16(n)
            }
            fn deserialize_i32<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
                let n: i32 = self
                    .parse_number_token()?
                    .parse()
                    .map_err(|e| Error(format!("{e}")))?;
                v.visit_i32(n)
            }
            fn deserialize_i64<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
                let n: i64 = self
                    .parse_number_token()?
                    .parse()
                    .map_err(|e| Error(format!("{e}")))?;
                v.visit_i64(n)
            }
            fn deserialize_u8<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
                let n: u8 = self
                    .parse_number_token()?
                    .parse()
                    .map_err(|e| Error(format!("{e}")))?;
                v.visit_u8(n)
            }
            fn deserialize_u16<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
                let n: u16 = self
                    .parse_number_token()?
                    .parse()
                    .map_err(|e| Error(format!("{e}")))?;
                v.visit_u16(n)
            }
            fn deserialize_u32<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
                let n: u32 = self
                    .parse_number_token()?
                    .parse()
                    .map_err(|e| Error(format!("{e}")))?;
                v.visit_u32(n)
            }
            fn deserialize_u64<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
                let n: u64 = self
                    .parse_number_token()?
                    .parse()
                    .map_err(|e| Error(format!("{e}")))?;
                v.visit_u64(n)
            }
            fn deserialize_f32<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
                let n: f32 = self
                    .parse_number_token()?
                    .parse()
                    .map_err(|e| Error(format!("{e}")))?;
                v.visit_f32(n)
            }
            fn deserialize_f64<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
                let n: f64 = self
                    .parse_number_token()?
                    .parse()
                    .map_err(|e| Error(format!("{e}")))?;
                v.visit_f64(n)
            }
            fn deserialize_char<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
                let s = self.parse_string()?;
                let ch = s
                    .chars()
                    .next()
                    .ok_or_else(|| Error("empty char".to_owned()))?;
                v.visit_char(ch)
            }
            fn deserialize_str<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
                self.deserialize_string(v)
            }
            fn deserialize_string<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
                v.visit_string(self.parse_string()?)
            }
            fn deserialize_bytes<V: Visitor<'de>>(self, _v: V) -> Result<V::Value, Error> {
                Err(Error("bytes unsupported".to_owned()))
            }
            fn deserialize_byte_buf<V: Visitor<'de>>(self, _v: V) -> Result<V::Value, Error> {
                Err(Error("byte_buf unsupported".to_owned()))
            }
            fn deserialize_option<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
                self.skip_ws();
                if let Some(rest) = self.input.strip_prefix("null") {
                    self.input = rest;
                    v.visit_none()
                } else {
                    v.visit_some(self)
                }
            }
            fn deserialize_unit<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
                self.skip_ws();
                if let Some(rest) = self.input.strip_prefix("null") {
                    self.input = rest;
                    v.visit_unit()
                } else {
                    Err(Error("expected null".to_owned()))
                }
            }
            fn deserialize_unit_struct<V: Visitor<'de>>(
                self,
                _name: &'static str,
                v: V,
            ) -> Result<V::Value, Error> {
                self.deserialize_unit(v)
            }
            fn deserialize_newtype_struct<V: Visitor<'de>>(
                self,
                _name: &'static str,
                v: V,
            ) -> Result<V::Value, Error> {
                v.visit_newtype_struct(self)
            }
            fn deserialize_seq<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
                if self.next_char()? != '[' {
                    return Err(Error("expected '['".to_owned()));
                }
                let val = v.visit_seq(CommaSeparated::new(self))?;
                if self.next_char()? != ']' {
                    return Err(Error("expected ']'".to_owned()));
                }
                Ok(val)
            }
            fn deserialize_tuple<V: Visitor<'de>>(
                self,
                _len: usize,
                v: V,
            ) -> Result<V::Value, Error> {
                self.deserialize_seq(v)
            }
            fn deserialize_tuple_struct<V: Visitor<'de>>(
                self,
                _name: &'static str,
                _len: usize,
                v: V,
            ) -> Result<V::Value, Error> {
                self.deserialize_seq(v)
            }
            fn deserialize_map<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
                if self.next_char()? != '{' {
                    return Err(Error("expected '{'".to_owned()));
                }
                let val = v.visit_map(CommaSeparated::new(self))?;
                if self.next_char()? != '}' {
                    return Err(Error("expected '}'".to_owned()));
                }
                Ok(val)
            }
            fn deserialize_struct<V: Visitor<'de>>(
                self,
                _name: &'static str,
                _fields: &'static [&'static str],
                v: V,
            ) -> Result<V::Value, Error> {
                self.deserialize_map(v)
            }
            fn deserialize_enum<V: Visitor<'de>>(
                self,
                _name: &'static str,
                _variants: &'static [&'static str],
                v: V,
            ) -> Result<V::Value, Error> {
                if self.peek()? == '"' {
                    let s = self.parse_string()?;
                    v.visit_enum(de::value::StringDeserializer::new(s))
                } else if self.next_char()? == '{' {
                    let val = v.visit_enum(EnumDeserializer { de: self })?;
                    if self.next_char()? != '}' {
                        return Err(Error("expected '}' after enum".to_owned()));
                    }
                    Ok(val)
                } else {
                    Err(Error("expected enum string or object".to_owned()))
                }
            }
            fn deserialize_identifier<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
                self.deserialize_string(v)
            }
            fn deserialize_ignored_any<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
                self.deserialize_any(v)
            }
        }

        struct CommaSeparated<'a, 'de: 'a> {
            de: &'a mut JsonDeserializer<'de>,
            first: bool,
        }

        impl<'a, 'de> CommaSeparated<'a, 'de> {
            fn new(de: &'a mut JsonDeserializer<'de>) -> Self {
                Self { de, first: true }
            }
        }

        impl<'de> SeqAccess<'de> for CommaSeparated<'_, 'de> {
            type Error = Error;
            fn next_element_seed<T: DeserializeSeed<'de>>(
                &mut self,
                seed: T,
            ) -> Result<Option<T::Value>, Error> {
                if self.de.peek()? == ']' {
                    return Ok(None);
                }
                if !self.first && self.de.next_char()? != ',' {
                    return Err(Error("expected ','".to_owned()));
                }
                self.first = false;
                seed.deserialize(&mut *self.de).map(Some)
            }
        }

        impl<'de> MapAccess<'de> for CommaSeparated<'_, 'de> {
            type Error = Error;
            fn next_key_seed<K: DeserializeSeed<'de>>(
                &mut self,
                seed: K,
            ) -> Result<Option<K::Value>, Error> {
                if self.de.peek()? == '}' {
                    return Ok(None);
                }
                if !self.first && self.de.next_char()? != ',' {
                    return Err(Error("expected ','".to_owned()));
                }
                self.first = false;
                seed.deserialize(&mut *self.de).map(Some)
            }
            fn next_value_seed<V: DeserializeSeed<'de>>(
                &mut self,
                seed: V,
            ) -> Result<V::Value, Error> {
                if self.de.next_char()? != ':' {
                    return Err(Error("expected ':'".to_owned()));
                }
                seed.deserialize(&mut *self.de)
            }
        }

        struct EnumDeserializer<'a, 'de: 'a> {
            de: &'a mut JsonDeserializer<'de>,
        }

        impl<'de> EnumAccess<'de> for EnumDeserializer<'_, 'de> {
            type Error = Error;
            type Variant = Self;

            fn variant_seed<V: DeserializeSeed<'de>>(
                self,
                seed: V,
            ) -> Result<(V::Value, Self::Variant), Error> {
                let val = seed.deserialize(&mut *self.de)?;
                if self.de.next_char()? != ':' {
                    return Err(Error("expected ':' in enum".to_owned()));
                }
                Ok((val, self))
            }
        }

        impl<'de> VariantAccess<'de> for EnumDeserializer<'_, 'de> {
            type Error = Error;

            fn unit_variant(self) -> Result<(), Error> {
                Err(Error("unexpected unit variant".to_owned()))
            }
            fn newtype_variant_seed<T: DeserializeSeed<'de>>(
                self,
                seed: T,
            ) -> Result<T::Value, Error> {
                seed.deserialize(self.de)
            }
            fn tuple_variant<V: Visitor<'de>>(
                self,
                _len: usize,
                visitor: V,
            ) -> Result<V::Value, Error> {
                de::Deserializer::deserialize_seq(self.de, visitor)
            }
            fn struct_variant<V: Visitor<'de>>(
                self,
                _fields: &'static [&'static str],
                visitor: V,
            ) -> Result<V::Value, Error> {
                de::Deserializer::deserialize_map(self.de, visitor)
            }
        }
    }
}
