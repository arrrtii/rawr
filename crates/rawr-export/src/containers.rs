//! Container encoding, ICC/EXIF/XMP metadata injection, Print TIFF encoding, and atomic writes.

use crate::ExportError;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::codecs::tiff::TiffEncoder;
use image::codecs::webp::WebPEncoder;
use image::{DynamicImage, ExtendedColorType, ImageBuffer, ImageEncoder, Rgb};
use img_parts::jpeg::{JpegSegment, markers as jpeg_markers};
use img_parts::png::PngChunk;
use img_parts::riff::{RiffChunk, RiffContent};
use img_parts::webp::CHUNK_XMP as WEBP_CHUNK_XMP;
use img_parts::{ImageEXIF, ImageICC};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

pub(crate) const JPEG_XMP_APP1_PREFIX: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
const JPEG_MAX_SEGMENT_PAYLOAD: usize = 65_533;
pub(crate) const PNG_ITXT_CHUNK_TYPE: [u8; 4] = *b"iTXt";
pub(crate) const PNG_XMP_KEYWORD: &[u8] = b"XML:com.adobe.xmp";

pub(crate) fn encode_jpeg(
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

pub(crate) fn encode_png(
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

pub(crate) fn encode_webp(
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

pub(crate) fn encode_tiff16(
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

pub(crate) fn encode_tiff8(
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
    write_print_tiff_rgba8_with_icc_checked(path, width, height, rgba8, dpi, icc_profile, &[])
}

/// Like [`write_print_tiff_rgba8_with_icc`], refusing to overwrite any original source media
/// path listed in `protected_sources`.
pub fn write_print_tiff_rgba8_with_icc_checked(
    path: &Path,
    width: u32,
    height: u32,
    rgba8: &[u8],
    dpi: u32,
    icc_profile: Option<&[u8]>,
    protected_sources: &[PathBuf],
) -> Result<(), ExportError> {
    if protected_sources
        .iter()
        .any(|src| crate::paths_refer_to_same_file(src, path))
    {
        return Err(ExportError::WouldOverwriteSource(path.to_path_buf()));
    }
    let bytes = encode_print_tiff_rgba8_with_icc(width, height, rgba8, dpi, icc_profile)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    write_file_atomic(path, &bytes)
}

pub(crate) fn write_file_atomic_io(target: &Path, data: &[u8]) -> std::io::Result<()> {
    rawr_platform::atomic_write_bytes(target, data, rawr_platform::Durability::Durable)
}

pub(crate) fn write_file_atomic(target: &Path, data: &[u8]) -> Result<(), ExportError> {
    write_file_atomic_io(target, data).map_err(ExportError::Io)
}
