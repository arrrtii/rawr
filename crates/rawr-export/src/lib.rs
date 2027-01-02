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
mod containers;
pub mod dng;
pub mod hdr;
mod metadata;
pub mod multi_crop;
#[cfg(test)]
mod multi_crop_tests;
pub mod pdf;
mod planning;
mod presets;
pub mod psd;
mod sharpen;
mod template;
#[cfg(test)]
mod tests;
mod watermark;
pub mod web_gallery;

pub use avif::{encode_avif, encode_avif_pq_hdr, encode_avif_with_exif};
pub use containers::{
    encode_print_tiff_rgba8_with_icc, write_print_tiff_rgba8_with_icc,
    write_print_tiff_rgba8_with_icc_checked,
};
pub use dng::{
    encode_linear_dng_rgb16, rec2020_color_matrix1_srationals,
    write_linear_dng_from_linear_rec2020_f16, write_linear_dng_rgb16,
};
pub use hdr::{encode_tiff16_pq_hdr, encode_ultrahdr_gainmap_jpeg};
pub use metadata::{
    ExportSourceMetadata, build_exif_payload, build_xmp_packet, extract_source_exif_bytes,
};
pub use multi_crop::{
    CropRectPx, MULTI_CROP_MAX_ZOOM, MULTI_CROP_MIN_ZOOM, MultiCropAnchorMode, MultiCropOverride,
    MultiCropPhotoOverride, MultiCropPlan, MultiCropVariant, SmartFocalAnalysis,
    analyze_focal_from_rgba8, analyze_focal_from_rgba16_srgb, combine_focal_cues,
    crop_rendered_image_buffer, crop_uv_to_px, format_aspect_label, format_aspect_tag,
    multi_crop_photo_key, resolve_linked_focal_uv, resolve_variant_crop_px,
    resolve_variant_crop_uv, sanitize_crop_tag,
};
pub use pdf::{
    PdfPageImage, build_multipage_pdf, write_multipage_pdf, write_multipage_pdf_checked,
};
pub use planning::{
    ExportDestinationInput, OutputOverwritePolicy, PublishDestinationInput,
    paths_refer_to_same_file, plan_batch_export_paths, plan_batch_export_paths_with_reserved,
    plan_publish_service_paths, try_plan_batch_export_paths,
    try_plan_batch_export_paths_with_reserved, try_plan_multi_crop_export_paths,
    try_plan_multi_crop_export_paths_with_reserved, try_plan_publish_service_paths,
};
pub use presets::{
    ExportPreset, all_export_presets, builtin_export_presets, delete_export_preset,
    load_export_presets, save_export_preset,
};
pub use psd::{
    DecodedPsdDocument, PSD_RESOURCE_ICC_PROFILE, PSD_RESOURCE_XMP_METADATA, PsdLayerInput,
    PsdOutputTarget, decode_psd_multilayer_rgba8, encode_psd_multilayer_rgba8, encode_psd_rgb16,
    read_psd_multilayer_rgba8, write_psd_multilayer_rgba8, write_psd_multilayer_rgba8_checked,
    write_psd_rgb16, write_psd_rgb16_checked,
};
pub use template::{
    render_filename_template, render_filename_template_with_date,
    render_multi_crop_filename_template, render_multi_crop_filename_template_with_date,
};
pub use watermark::{WatermarkMode, WatermarkPosition, WatermarkSettings, apply_watermark_rgba16};
pub use web_gallery::{
    WebGalleryOptions, WebGalleryPhoto, WebGalleryTheme, export_html_web_gallery,
    export_html_web_gallery_checked,
};

use containers::{encode_jpeg, encode_png, encode_tiff8, encode_tiff16, encode_webp};
pub(crate) use containers::{write_file_atomic, write_file_atomic_io};
use image::imageops::{FilterType, resize};
use image::{ImageBuffer, Rgba};
use rawr_color::{
    IccError, OutputColorSpace, transform_srgb_u8_to_space, transform_srgb_u16_to_space,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::fs;
use std::path::{Path, PathBuf};
use thiserror::Error;
use tracing::{debug, info};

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
    #[error("refusing to overwrite source media file: {0}")]
    WouldOverwriteSource(PathBuf),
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
    let stem = render_filename_template(&settings.filename_template, source_name, sequence_index);
    let filename = format!("{stem}.{}", settings.format.extension());
    let output_path = settings.output_dir.join(filename);
    export_rendered_image_to_path(buf, &output_path, None, settings, metadata)
}

/// Exports a rendered 16-bit sRGB RGBA buffer to an explicit `output_path`, refusing to
/// overwrite `source_path` and enforcing atomic no-clobber at promotion time.
pub fn export_rendered_image_to_path(
    buf: &RenderedImageBuffer,
    output_path: &Path,
    source_path: Option<&Path>,
    settings: &ExportSettings,
    metadata: Option<&ExportSourceMetadata>,
) -> Result<PathBuf, ExportError> {
    export_rendered_image_to_path_with_policy(
        buf,
        output_path,
        source_path,
        settings,
        metadata,
        OutputOverwritePolicy::NoClobber,
    )
    .map(|output| output.path)
}

/// Like [`export_rendered_image_to_path`], allowing callers to pass
/// [`OutputOverwritePolicy::ReplaceOwned`] ONLY when replacing an explicitly owned prior output.
pub fn export_rendered_image_to_path_with_policy(
    buf: &RenderedImageBuffer,
    output_path: &Path,
    source_path: Option<&Path>,
    settings: &ExportSettings,
    metadata: Option<&ExportSourceMetadata>,
    policy: OutputOverwritePolicy,
) -> Result<rawr_platform::PublishedFile, ExportError> {
    buf.validate()?;

    if let Some(src) = source_path
        && paths_refer_to_same_file(src, output_path)
    {
        return Err(ExportError::WouldOverwriteSource(output_path.to_path_buf()));
    }

    let (target_w, target_h) = settings.resize.target_dimensions(buf.width, buf.height);
    let source_name = output_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("export");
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

    // Step 6: Create parent directory and promote atomically according to overwrite policy.
    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    match policy {
        OutputOverwritePolicy::NoClobber => {
            rawr_platform::atomic_create_new_bytes(
                output_path,
                &encoded_bytes,
                rawr_platform::Durability::Durable,
            )?;
        }
        OutputOverwritePolicy::ReplaceOwned(expected) => {
            rawr_platform::replace_matching_file(output_path, &encoded_bytes, expected)?
        }
        OutputOverwritePolicy::UserConfirmed => {
            write_file_atomic(output_path, &encoded_bytes)?;
        }
    }

    info!(
        path = %output_path.display(),
        bytes = encoded_bytes.len(),
        "export completed"
    );
    Ok(rawr_platform::PublishedFile::from_bytes(
        output_path,
        &encoded_bytes,
    ))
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
