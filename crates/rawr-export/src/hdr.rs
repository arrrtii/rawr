//! True HDR export encoders:
//! - **UltraHDR Gain-Map JPEG** (ISO 21496-1 / Google UltraHDR `hdrgm:Version="1.0"` +
//!   `GContainer:Directory` XMP + CIPA DC-007 APP2 `MPF\0` Multi-Picture Format index +
//!   appended monochrome highlight gain-map JPEG).
//! - **16-bit PQ Rec.2100 TIFF** (linear sRGB -> Rec.2020 gamut -> HDR specular highlight
//!   headroom -> ITU-R BT.2100 SMPTE ST-2084 PQ EOTF⁻¹).

use crate::ExportError;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::tiff::TiffEncoder;
use image::{DynamicImage, ExtendedColorType, ImageBuffer, ImageEncoder, Rgb};
use img_parts::jpeg::{JpegSegment, markers as jpeg_markers};
use img_parts::{ImageEXIF, ImageICC};
use rayon::prelude::*;
use std::io::Cursor;

const JPEG_XMP_APP1_PREFIX: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
const JPEG_MAX_SEGMENT_PAYLOAD: usize = 65_533;
const MPF_PREFIX: &[u8] = b"MPF\0";
const MPF_PAYLOAD_LEN: usize = 86;

/// Maximum HDR highlight gain capacity in stops (`2^2.0 = 4.0x` SDR peak white).
const GAIN_MAP_MAX_STOPS: f32 = 2.0;
const GAIN_MAP_OFFSET: f32 = 0.015625;
/// Linear luminance threshold above which HDR highlight headroom smoothly ramps up.
const GAIN_MAP_SHOULDER_START: f32 = 0.35;

/// Diffuse white reference luminance in nits (ITU-R BT.2408).
const PQ_DIFFUSE_WHITE_NITS: f32 = 203.0;
/// Peak specular HDR white luminance in nits for 16-bit PQ TIFF export.
const PQ_PEAK_WHITE_NITS: f32 = 1_000.0;
/// SMPTE ST-2084 PQ absolute reference peak (10,000 nits).
const PQ_MAX_NITS: f32 = 10_000.0;

// ITU-R BT.2100 / SMPTE ST-2084 PQ constants.
const PQ_M1: f64 = 2610.0 / 16384.0;
const PQ_M2: f64 = (2523.0 / 4096.0) * 128.0;
const PQ_C1: f64 = 3424.0 / 4096.0;
const PQ_C2: f64 = (2413.0 / 4096.0) * 32.0;
const PQ_C3: f64 = (2392.0 / 4096.0) * 32.0;

/// Encodes a 16-bit sRGB RGB image into a standards-compliant **UltraHDR Gain-Map JPEG**:
///
/// 1. Encodes the crisp 8-bit SDR base JPEG with optional ICC/EXIF metadata.
/// 2. Derives a monochrome 8-bit highlight gain-map JPEG from linear highlight headroom,
///    embedding ISO 21496-1 / UltraHDR `hdrgm:Version="1.0"` gain-map parameters in its XMP.
/// 3. Injects an UltraHDR XMP APP1 packet (`hdrgm:Version="1.0"` + `GContainer:Directory`
///    listing `Primary` and `GainMap` items with exact byte length) into the primary JPEG,
///    merging any caller-provided XMP metadata cleanly.
/// 4. Injects an APP2 `MPF\0` Multi-Picture Format index with exact byte offsets pointing
///    to the appended secondary gain-map JPEG immediately following the primary `EOI`.
pub fn encode_ultrahdr_gainmap_jpeg(
    width: u32,
    height: u32,
    rgb16_srgb: &[u16],
    quality: u8,
    icc_bytes: Option<Vec<u8>>,
    exif_bytes: Option<Vec<u8>>,
    xmp_bytes: Option<Vec<u8>>,
) -> Result<Vec<u8>, ExportError> {
    validate_rgb16_buffer(width, height, rgb16_srgb)?;
    let clamped_quality = quality.clamp(1, 100);
    let pixel_count = (width as usize) * (height as usize);

    // 1. Build 8-bit SDR base RGB and monochrome 8-bit highlight gain map in parallel.
    let mut sdr_rgb8 = vec![0u8; pixel_count * 3];
    let mut gainmap_l8 = vec![0u8; pixel_count];

    sdr_rgb8
        .par_chunks_exact_mut(3)
        .zip(gainmap_l8.par_iter_mut())
        .zip(rgb16_srgb.par_chunks_exact(3))
        .for_each(|((dst_rgb, dst_gm), src)| {
            dst_rgb[0] = u16_to_u8(src[0]);
            dst_rgb[1] = u16_to_u8(src[1]);
            dst_rgb[2] = u16_to_u8(src[2]);
            *dst_gm = compute_gainmap_sample(src[0], src[1], src[2]);
        });

    // 2. Encode the secondary monochrome gain-map JPEG with its own hdrgm XMP metadata.
    let gainmap_jpeg =
        encode_gainmap_secondary_jpeg(width, height, &gainmap_l8, clamped_quality.clamp(75, 95))?;
    let gainmap_len = gainmap_jpeg.len();

    // 3. Encode the primary SDR base JPEG.
    let mut raw_primary = Vec::new();
    let mut primary_enc = JpegEncoder::new_with_quality(&mut raw_primary, clamped_quality);
    primary_enc.encode(&sdr_rgb8, width, height, ExtendedColorType::Rgb8)?;

    let mut primary_jpeg = img_parts::jpeg::Jpeg::from_bytes(raw_primary.into())
        .map_err(|e| ExportError::Container(e.to_string()))?;

    if let Some(icc) = icc_bytes {
        primary_jpeg.set_icc_profile(Some(icc.into()));
    }
    if let Some(exif) = exif_bytes {
        primary_jpeg.set_exif(Some(exif.into()));
    }

    // Inject UltraHDR primary XMP packet (merging caller XMP when provided).
    let primary_xmp = build_primary_ultrahdr_xmp(gainmap_len, xmp_bytes.as_deref());
    inject_xmp_app1(&mut primary_jpeg, &primary_xmp)?;

    // Inject fixed-size 86-byte APP2 MPF\0 placeholder; offsets are backpatched below
    // once the exact serialized primary JPEG length and MPF TIFF header offset are known.
    let placeholder_mpf = build_mpf_payload(0, gainmap_len as u32, 0);
    inject_mpf_app2(&mut primary_jpeg, placeholder_mpf);

    let mut primary_bytes = Vec::new();
    primary_jpeg.encoder().write_to(&mut primary_bytes)?;
    let primary_len = primary_bytes.len();

    // 4. Backpatch exact CIPA DC-007 MPF primary size and secondary data offset.
    //    Per CIPA DC-007, the secondary image Data Offset is relative to the MP Endian
    //    field ("MM\0*") immediately following the 4-byte "MPF\0" marker signature.
    let mpf_sig_pos = find_mpf_app2_payload_offset(&primary_bytes).ok_or_else(|| {
        ExportError::Container("failed to locate MPF APP2 segment in primary JPEG".to_owned())
    })?;
    let mpf_tiff_start = mpf_sig_pos + MPF_PREFIX.len();
    let gainmap_offset_from_mpf = primary_len.checked_sub(mpf_tiff_start).ok_or_else(|| {
        ExportError::Container("invalid MPF offset relative to primary JPEG length".to_owned())
    })?;

    let final_mpf = build_mpf_payload(
        u32::try_from(primary_len)
            .map_err(|_| ExportError::Container("primary JPEG exceeds 4 GiB".to_owned()))?,
        u32::try_from(gainmap_len)
            .map_err(|_| ExportError::Container("gain map JPEG exceeds 4 GiB".to_owned()))?,
        u32::try_from(gainmap_offset_from_mpf)
            .map_err(|_| ExportError::Container("MPF data offset exceeds 4 GiB".to_owned()))?,
    );
    debug_assert_eq!(final_mpf.len(), MPF_PAYLOAD_LEN);
    primary_bytes[mpf_sig_pos..mpf_sig_pos + MPF_PAYLOAD_LEN].copy_from_slice(&final_mpf);

    // 5. Append secondary gain-map JPEG immediately after the primary JPEG's EOI (FF D9).
    let mut out = Vec::with_capacity(primary_len + gainmap_len);
    out.extend_from_slice(&primary_bytes);
    out.extend_from_slice(&gainmap_jpeg);
    Ok(out)
}

/// Encodes a 16-bit sRGB RGB buffer into a **16-bit PQ Rec.2100 HDR TIFF**.
///
/// Pipeline per pixel:
/// 1. IEC 61966-2-1 sRGB EOTF to linear Rec.709 light `[0.0, 1.0]`.
/// 2. ITU-R BT.2087 linear Rec.709 -> Rec.2020 gamut conversion.
/// 3. Hue-preserving, strictly monotonic HDR highlight specular expansion
///    (diffuse white anchored at 203 nits, specular peak at 1,000 nits).
/// 4. ITU-R BT.2100 SMPTE ST-2084 PQ EOTF⁻¹ transfer encoding into 16-bit `u16`.
/// 5. Native 16-bit RGB TIFF output with optional embedded ICC profile.
pub fn encode_tiff16_pq_hdr(
    width: u32,
    height: u32,
    rgb16_srgb: &[u16],
    icc_bytes: Option<Vec<u8>>,
) -> Result<Vec<u8>, ExportError> {
    validate_rgb16_buffer(width, height, rgb16_srgb)?;

    let mut pq_rgb16 = vec![0u16; rgb16_srgb.len()];
    pq_rgb16
        .par_chunks_exact_mut(3)
        .zip(rgb16_srgb.par_chunks_exact(3))
        .for_each(|(dst, src)| {
            let [r, g, b] = encode_pixel_srgb16_to_pq16(src[0], src[1], src[2]);
            dst[0] = r;
            dst[1] = g;
            dst[2] = b;
        });

    let img =
        ImageBuffer::<Rgb<u16>, Vec<u16>>::from_raw(width, height, pq_rgb16).ok_or_else(|| {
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

fn validate_rgb16_buffer(width: u32, height: u32, rgb16_srgb: &[u16]) -> Result<(), ExportError> {
    let expected = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(3);
    if width == 0 || height == 0 || rgb16_srgb.len() != expected {
        return Err(ExportError::InvalidBuffer {
            width,
            height,
            expected,
            actual: rgb16_srgb.len(),
        });
    }
    Ok(())
}

#[inline]
fn u16_to_u8(v: u16) -> u8 {
    ((u32::from(v) * 255 + 32_767) / 65_535) as u8
}

/// IEC 61966-2-1 sRGB EOTF (`[0, 65535]` -> linear `[0.0, 1.0]`).
#[inline]
fn srgb_u16_to_linear(v: u16) -> f32 {
    let c = v as f32 / 65_535.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Computes an 8-bit monochrome UltraHDR gain-map value from linear highlight headroom.
#[inline]
fn compute_gainmap_sample(r16: u16, g16: u16, b16: u16) -> u8 {
    let r = srgb_u16_to_linear(r16);
    let g = srgb_u16_to_linear(g16);
    let b = srgb_u16_to_linear(b16);

    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let max_c = r.max(g).max(b);
    let highlight_luma = 0.5 * y + 0.5 * max_c;

    if highlight_luma <= GAIN_MAP_SHOULDER_START {
        return 0;
    }

    let t = ((highlight_luma - GAIN_MAP_SHOULDER_START) / (1.0 - GAIN_MAP_SHOULDER_START))
        .clamp(0.0, 1.0);
    // Smooth cubic Hermite ramp preserving SDR midtones while boosting specular highlights.
    let gain_norm = t * t * (3.0 - 2.0 * t);
    (gain_norm * 255.0).round().clamp(0.0, 255.0) as u8
}

/// ITU-R BT.2100 SMPTE ST-2084 PQ EOTF⁻¹ (normalized linear luminance `y = nits / 10000` -> `[0, 1]`).
#[inline]
fn linear_norm_to_pq(y: f64) -> f64 {
    let y_clamped = y.clamp(0.0, 1.0);
    if y_clamped <= 0.0 {
        return 0.0;
    }
    let y_m1 = y_clamped.powf(PQ_M1);
    ((PQ_C1 + PQ_C2 * y_m1) / (1.0 + PQ_C3 * y_m1))
        .powf(PQ_M2)
        .clamp(0.0, 1.0)
}

/// Maps a 16-bit sRGB pixel through Rec.2020 gamut conversion, specular HDR expansion,
/// and SMPTE ST-2084 PQ EOTF⁻¹ into normalized PQ Rec.2020 RGB `[0.0, 1.0]`.
#[inline]
fn encode_pixel_srgb16_to_pq_norm(r16: u16, g16: u16, b16: u16) -> [f64; 3] {
    let r = f64::from(srgb_u16_to_linear(r16));
    let g = f64::from(srgb_u16_to_linear(g16));
    let b = f64::from(srgb_u16_to_linear(b16));

    // Exact ITU-R BT.2087 linear Rec.709 (sRGB) -> Rec.2020 matrix (rows normalized to 1.0).
    let r2020 = (0.6274040 * r + 0.3292820 * g + 0.0433140 * b).max(0.0);
    let g2020 = (0.0690970 * r + 0.9195400 * g + 0.0113630 * b).max(0.0);
    let b2020 = (0.0163916 * r + 0.0880132 * g + 0.8955952 * b).max(0.0);

    // Rec.2020 luminance drives a strictly monotonic specular expansion factor:
    // at luma = 0 -> diffuse scale; at luma = 1 -> peak white (1000 nits).
    let y2020 = 0.2627 * r2020 + 0.6780 * g2020 + 0.0593 * b2020;
    let specular_boost_nits = f64::from(PQ_DIFFUSE_WHITE_NITS)
        + f64::from(PQ_PEAK_WHITE_NITS - PQ_DIFFUSE_WHITE_NITS) * y2020 * y2020;
    let norm_scale = specular_boost_nits / f64::from(PQ_MAX_NITS);

    [
        linear_norm_to_pq(r2020 * norm_scale),
        linear_norm_to_pq(g2020 * norm_scale),
        linear_norm_to_pq(b2020 * norm_scale),
    ]
}

/// Maps a 16-bit sRGB pixel through Rec.2020 gamut conversion, specular HDR expansion,
/// and SMPTE ST-2084 PQ EOTF⁻¹ into 16-bit PQ RGB.
#[inline]
fn encode_pixel_srgb16_to_pq16(r16: u16, g16: u16, b16: u16) -> [u16; 3] {
    let [pq_r, pq_g, pq_b] = encode_pixel_srgb16_to_pq_norm(r16, g16, b16);

    [
        (pq_r * 65_535.0).round().clamp(0.0, 65_535.0) as u16,
        (pq_g * 65_535.0).round().clamp(0.0, 65_535.0) as u16,
        (pq_b * 65_535.0).round().clamp(0.0, 65_535.0) as u16,
    ]
}

/// Converts a 16-bit sRGB RGB buffer into 10-bit (`0..=1023`) PQ Rec.2020 RGB samples
/// reusing the exact linear sRGB -> Rec.2020 -> specular HDR headroom -> SMPTE ST-2084 PQ
/// EOTF⁻¹ math from [`encode_tiff16_pq_hdr`].
pub(crate) fn srgb16_to_pq10_rec2020_rgb(
    width: u32,
    height: u32,
    rgb16_srgb: &[u16],
) -> Result<Vec<[u16; 3]>, ExportError> {
    validate_rgb16_buffer(width, height, rgb16_srgb)?;
    let pixel_count = (width as usize) * (height as usize);
    let mut pq_rgb10 = vec![[0u16; 3]; pixel_count];

    pq_rgb10
        .par_iter_mut()
        .zip(rgb16_srgb.par_chunks_exact(3))
        .for_each(|(dst, src)| {
            let [pq_r, pq_g, pq_b] = encode_pixel_srgb16_to_pq_norm(src[0], src[1], src[2]);
            *dst = [
                (pq_r * 1_023.0).round().clamp(0.0, 1_023.0) as u16,
                (pq_g * 1_023.0).round().clamp(0.0, 1_023.0) as u16,
                (pq_b * 1_023.0).round().clamp(0.0, 1_023.0) as u16,
            ];
        });

    Ok(pq_rgb10)
}

fn encode_gainmap_secondary_jpeg(
    width: u32,
    height: u32,
    gainmap_l8: &[u8],
    quality: u8,
) -> Result<Vec<u8>, ExportError> {
    let mut raw = Vec::new();
    let mut encoder = JpegEncoder::new_with_quality(&mut raw, quality);
    encoder.encode(gainmap_l8, width, height, ExtendedColorType::L8)?;

    let mut gm_jpeg = img_parts::jpeg::Jpeg::from_bytes(raw.into())
        .map_err(|e| ExportError::Container(e.to_string()))?;
    let gm_xmp = build_gainmap_xmp();
    inject_xmp_app1(&mut gm_jpeg, &gm_xmp)?;

    let mut out = Vec::new();
    gm_jpeg.encoder().write_to(&mut out)?;
    Ok(out)
}

/// Builds the UltraHDR primary XMP packet with `hdrgm:Version="1.0"` and
/// `GContainer:Directory` (`Primary` + `GainMap`), preserving any existing
/// `<rdf:Description>` entries from `existing_xmp` when present.
fn build_primary_ultrahdr_xmp(gainmap_length: usize, existing_xmp: Option<&[u8]>) -> Vec<u8> {
    let hdr_description = format!(
        "  <rdf:Description rdf:about=\"\"\n\
    xmlns:hdrgm=\"http://ns.adobe.com/hdr-gain-map/1.0/\"\n\
    xmlns:GContainer=\"http://ns.google.com/photos/1.0/container/\"\n\
    xmlns:Item=\"http://ns.google.com/photos/1.0/container/item/\"\n\
    hdrgm:Version=\"1.0\">\n\
   <GContainer:Directory>\n\
    <rdf:Seq>\n\
     <rdf:li rdf:parseType=\"Resource\">\n\
      <GContainer:Item\n\
        Item:Semantic=\"Primary\"\n\
        Item:Mime=\"image/jpeg\"/>\n\
     </rdf:li>\n\
     <rdf:li rdf:parseType=\"Resource\">\n\
      <GContainer:Item\n\
        Item:Semantic=\"GainMap\"\n\
        Item:Mime=\"image/jpeg\"\n\
        Item:Length=\"{gainmap_length}\"/>\n\
     </rdf:li>\n\
    </rdf:Seq>\n\
   </GContainer:Directory>\n\
  </rdf:Description>\n"
    );

    if let Some(existing_bytes) = existing_xmp
        && let Ok(existing_str) = std::str::from_utf8(existing_bytes)
        && let Some(close_idx) = existing_str.rfind("</rdf:RDF>")
    {
        let mut merged = String::with_capacity(existing_str.len() + hdr_description.len() + 16);
        merged.push_str(&existing_str[..close_idx]);
        merged.push_str(&hdr_description);
        merged.push_str(&existing_str[close_idx..]);
        if merged.len() + JPEG_XMP_APP1_PREFIX.len() <= JPEG_MAX_SEGMENT_PAYLOAD {
            return merged.into_bytes();
        }
    }

    let mut xml = String::with_capacity(768);
    xml.push_str("<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n");
    xml.push_str("<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"rawr\">\n");
    xml.push_str(" <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n");
    xml.push_str(&hdr_description);
    xml.push_str(" </rdf:RDF>\n");
    xml.push_str("</x:xmpmeta>\n");
    xml.push_str("<?xpacket end=\"w\"?>");
    xml.into_bytes()
}

/// Builds the secondary gain-map JPEG's ISO 21496-1 / UltraHDR XMP packet.
fn build_gainmap_xmp() -> Vec<u8> {
    format!(
        "<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n\
<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"rawr\">\n\
 <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n\
  <rdf:Description rdf:about=\"\"\n\
    xmlns:hdrgm=\"http://ns.adobe.com/hdr-gain-map/1.0/\"\n\
    hdrgm:Version=\"1.0\"\n\
    hdrgm:GainMapMin=\"0.0\"\n\
    hdrgm:GainMapMax=\"{GAIN_MAP_MAX_STOPS:.6}\"\n\
    hdrgm:Gamma=\"1.0\"\n\
    hdrgm:OffsetSDR=\"{GAIN_MAP_OFFSET:.6}\"\n\
    hdrgm:OffsetHDR=\"{GAIN_MAP_OFFSET:.6}\"\n\
    hdrgm:HDRCapacityMin=\"0.0\"\n\
    hdrgm:HDRCapacityMax=\"{GAIN_MAP_MAX_STOPS:.6}\"\n\
    hdrgm:BaseRenditionIsHDR=\"False\"/>\n\
 </rdf:RDF>\n\
</x:xmpmeta>\n\
<?xpacket end=\"w\"?>"
    )
    .into_bytes()
}

fn inject_xmp_app1(jpeg: &mut img_parts::jpeg::Jpeg, xmp: &[u8]) -> Result<(), ExportError> {
    let mut payload = Vec::with_capacity(JPEG_XMP_APP1_PREFIX.len() + xmp.len());
    payload.extend_from_slice(JPEG_XMP_APP1_PREFIX);
    payload.extend_from_slice(xmp);
    if payload.len() > JPEG_MAX_SEGMENT_PAYLOAD {
        return Err(ExportError::Container(
            "XMP packet exceeds JPEG APP1 maximum payload length".to_owned(),
        ));
    }

    jpeg.segments_mut().retain(|seg| {
        !(seg.marker() == jpeg_markers::APP1 && seg.contents().starts_with(JPEG_XMP_APP1_PREFIX))
    });
    let insert_pos = jpeg
        .segments()
        .iter()
        .position(|seg| seg.marker() != jpeg_markers::APP0 && seg.marker() != jpeg_markers::APP1)
        .unwrap_or(jpeg.segments().len());
    let seg = JpegSegment::new_with_contents(jpeg_markers::APP1, payload.into());
    jpeg.segments_mut().insert(insert_pos, seg);
    Ok(())
}

fn inject_mpf_app2(jpeg: &mut img_parts::jpeg::Jpeg, mpf_payload: Vec<u8>) {
    jpeg.segments_mut().retain(|seg| {
        !(seg.marker() == jpeg_markers::APP2 && seg.contents().starts_with(MPF_PREFIX))
    });
    let insert_pos = jpeg
        .segments()
        .iter()
        .position(|seg| {
            seg.marker() != jpeg_markers::APP0
                && seg.marker() != jpeg_markers::APP1
                && seg.marker() != jpeg_markers::APP2
        })
        .unwrap_or(jpeg.segments().len());
    let seg = JpegSegment::new_with_contents(jpeg_markers::APP2, mpf_payload.into());
    jpeg.segments_mut().insert(insert_pos, seg);
}

/// Walks JPEG marker segments from byte 2 (skipping each segment by its 2-byte big-endian
/// length until `SOS` `FF DA` or `EOI` `FF D9`) and returns the byte offset of the payload
/// inside the `APP2` (`FF E2`) segment whose payload starts with `b"MPF\0"` and has exact
/// length `86` ([`MPF_PAYLOAD_LEN`]).
fn find_mpf_app2_payload_offset(jpeg_bytes: &[u8]) -> Option<usize> {
    if jpeg_bytes.len() < 2 || jpeg_bytes[0] != 0xFF || jpeg_bytes[1] != jpeg_markers::SOI {
        return None;
    }

    let mut pos = 2usize;
    while pos < jpeg_bytes.len() {
        if jpeg_bytes[pos] != 0xFF {
            return None;
        }
        // Skip marker prefix and any ITU-T T.81 fill 0xFF bytes.
        while pos < jpeg_bytes.len() && jpeg_bytes[pos] == 0xFF {
            pos += 1;
        }
        let marker = *jpeg_bytes.get(pos)?;
        pos += 1;

        // Stop at Start of Scan (FF DA) or End of Image (FF D9); all APPn markers precede SOS.
        if marker == jpeg_markers::SOS || marker == jpeg_markers::EOI || marker == 0x00 {
            return None;
        }
        // Standalone markers without a length field (TEM 0x01, RST0..RST7 0xD0..0xD7, SOI 0xD8).
        if marker == 0x01
            || (jpeg_markers::RST0..=jpeg_markers::RST7).contains(&marker)
            || marker == jpeg_markers::SOI
        {
            continue;
        }

        let len_end = pos.checked_add(2)?;
        let len_bytes: [u8; 2] = jpeg_bytes.get(pos..len_end)?.try_into().ok()?;
        let seg_len = usize::from(u16::from_be_bytes(len_bytes));
        if seg_len < 2 {
            return None;
        }

        let payload_start = len_end;
        let payload_len = seg_len - 2;
        let payload_end = payload_start.checked_add(payload_len)?;
        let payload = jpeg_bytes.get(payload_start..payload_end)?;

        if marker == jpeg_markers::APP2
            && payload.len() == MPF_PAYLOAD_LEN
            && payload.starts_with(MPF_PREFIX)
        {
            return Some(payload_start);
        }

        pos = payload_end;
    }

    None
}

/// Builds a fixed 86-byte CIPA DC-007 APP2 `MPF\0` payload describing 2 images:
/// Entry 0 (Primary SDR JPEG) and Entry 1 (Secondary Gain-Map JPEG).
fn build_mpf_payload(primary_size: u32, gainmap_size: u32, gainmap_offset: u32) -> Vec<u8> {
    let mut buf = Vec::with_capacity(MPF_PAYLOAD_LEN);

    // 4-byte MPF format identifier.
    buf.extend_from_slice(MPF_PREFIX);

    // Big-endian TIFF header (MP Endian base = offset 0 for all MPF-internal offsets).
    buf.extend_from_slice(b"MM");
    buf.extend_from_slice(&42u16.to_be_bytes());
    buf.extend_from_slice(&8u32.to_be_bytes()); // Offset to MP Index IFD

    // MP Index IFD (at TIFF offset 8): 3 entries, 12 bytes each, plus 4-byte next-IFD (0).
    // MP Entry array starts at offset 8 + 2 + 3*12 + 4 = 50.
    buf.extend_from_slice(&3u16.to_be_bytes());

    // Tag 0xB000: MPFVersion = "0100" (UNDEFINED, count 4, inline)
    buf.extend_from_slice(&0xB000u16.to_be_bytes());
    buf.extend_from_slice(&7u16.to_be_bytes());
    buf.extend_from_slice(&4u32.to_be_bytes());
    buf.extend_from_slice(b"0100");

    // Tag 0xB001: NumberOfImages = 2 (LONG, count 1, inline)
    buf.extend_from_slice(&0xB001u16.to_be_bytes());
    buf.extend_from_slice(&4u16.to_be_bytes());
    buf.extend_from_slice(&1u32.to_be_bytes());
    buf.extend_from_slice(&2u32.to_be_bytes());

    // Tag 0xB002: MPEntry (UNDEFINED, count 32 = 2 * 16 bytes, offset 50)
    buf.extend_from_slice(&0xB002u16.to_be_bytes());
    buf.extend_from_slice(&7u16.to_be_bytes());
    buf.extend_from_slice(&32u32.to_be_bytes());
    buf.extend_from_slice(&50u32.to_be_bytes());

    // Next IFD offset = 0
    buf.extend_from_slice(&0u32.to_be_bytes());

    // MPEntry 0: Primary Image (Baseline MP Primary Image = 0x03000000, offset = 0)
    buf.extend_from_slice(&0x0300_0000u32.to_be_bytes());
    buf.extend_from_slice(&primary_size.to_be_bytes());
    buf.extend_from_slice(&0u32.to_be_bytes());
    buf.extend_from_slice(&0u16.to_be_bytes());
    buf.extend_from_slice(&0u16.to_be_bytes());

    // MPEntry 1: Gain Map Secondary Image (type = 0x00000000)
    buf.extend_from_slice(&0x0000_0000u32.to_be_bytes());
    buf.extend_from_slice(&gainmap_size.to_be_bytes());
    buf.extend_from_slice(&gainmap_offset.to_be_bytes());
    buf.extend_from_slice(&0u16.to_be_bytes());
    buf.extend_from_slice(&0u16.to_be_bytes());

    debug_assert_eq!(buf.len(), MPF_PAYLOAD_LEN);
    buf
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::codecs::tiff::TiffDecoder;
    use image::{ColorType, ImageDecoder};

    fn make_hdr_gradient_rgb16(w: u32, h: u32) -> Vec<u16> {
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let t = x as f32 / (w.max(2) - 1) as f32;
                let v = (t * 65_535.0).round() as u16;
                let accent = if y < h / 4 && x > (3 * w) / 4 {
                    65_535
                } else {
                    v
                };
                rgb.extend_from_slice(&[accent, v, v]);
            }
        }
        rgb
    }

    #[test]
    fn ultrahdr_gainmap_jpeg_has_valid_mpf_xmp_and_dual_soi_eoi() {
        let (w, h) = (64, 48);
        let rgb16 = make_hdr_gradient_rgb16(w, h);
        let existing_xmp = br#"<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="5"/>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"#
            .to_vec();

        let bytes = encode_ultrahdr_gainmap_jpeg(w, h, &rgb16, 92, None, None, Some(existing_xmp))
            .expect("UltraHDR JPEG encoding should succeed");

        // Starts with primary SOI and ends with gain-map EOI.
        assert_eq!(&bytes[0..2], &[0xFF, 0xD8]);
        assert_eq!(&bytes[bytes.len() - 2..], &[0xFF, 0xD9]);

        // Locate APP2 MPF\0 header and parse primary + secondary entries.
        let mpf_sig = b"MPF\0MM\x00\x2A";
        let mpf_sig_pos = bytes
            .windows(mpf_sig.len())
            .position(|win| win == mpf_sig)
            .expect("APP2 MPF\\0 segment must be present");
        let mpf_tiff_start = mpf_sig_pos + 4;

        let num_images = u32::from_be_bytes(
            bytes[mpf_tiff_start + 8 + 2 + 12 + 8..mpf_tiff_start + 8 + 2 + 12 + 12]
                .try_into()
                .unwrap(),
        );
        assert_eq!(num_images, 2);

        let entry0_pos = mpf_tiff_start + 50;
        let primary_size =
            u32::from_be_bytes(bytes[entry0_pos + 4..entry0_pos + 8].try_into().unwrap()) as usize;
        let primary_offset =
            u32::from_be_bytes(bytes[entry0_pos + 8..entry0_pos + 12].try_into().unwrap());
        assert_eq!(primary_offset, 0);

        let entry1_pos = entry0_pos + 16;
        let gainmap_size =
            u32::from_be_bytes(bytes[entry1_pos + 4..entry1_pos + 8].try_into().unwrap()) as usize;
        let gainmap_offset =
            u32::from_be_bytes(bytes[entry1_pos + 8..entry1_pos + 12].try_into().unwrap()) as usize;

        // Primary JPEG ends at primary_size with EOI (FF D9).
        assert_eq!(&bytes[primary_size - 2..primary_size], &[0xFF, 0xD9]);
        // MPF offset lands directly on the secondary gain-map JPEG SOI (FF D8) and spans exact size.
        let gm_start = mpf_tiff_start + gainmap_offset;
        assert_eq!(gm_start, primary_size);
        assert_eq!(gm_start + gainmap_size, bytes.len());
        let gm_slice = &bytes[gm_start..gm_start + gainmap_size];
        assert_eq!(&gm_slice[0..2], &[0xFF, 0xD8]);
        assert_eq!(&gm_slice[gm_slice.len() - 2..], &[0xFF, 0xD9]);

        // Both primary SDR JPEG and secondary gain-map JPEG decode cleanly!
        let primary_img =
            image::load_from_memory(&bytes[..primary_size]).expect("primary SDR JPEG decodes");
        assert_eq!((primary_img.width(), primary_img.height()), (w, h));

        let gm_img = image::load_from_memory(gm_slice).expect("gain-map JPEG decodes");
        assert_eq!((gm_img.width(), gm_img.height()), (w, h));
        let gm_luma = gm_img.to_luma8();
        let dark_val = gm_luma.get_pixel(0, h / 2).0[0];
        let bright_val = gm_luma.get_pixel(w - 1, h / 2).0[0];
        assert!(
            bright_val > dark_val + 150,
            "gain map must boost highlights ({bright_val}) over dark shadows ({dark_val})"
        );

        // Verify primary XMP contains hdrgm:Version="1.0", GContainer:Directory, Item:Length,
        // and preserves the caller's existing XMP rating.
        let primary_text = String::from_utf8_lossy(&bytes[..primary_size]);
        assert!(primary_text.contains("hdrgm:Version=\"1.0\""));
        assert!(primary_text.contains("GContainer:Directory"));
        assert!(primary_text.contains("Item:Semantic=\"Primary\""));
        assert!(primary_text.contains("Item:Semantic=\"GainMap\""));
        assert!(primary_text.contains(&format!("Item:Length=\"{gainmap_size}\"")));
        assert!(primary_text.contains("xmp:Rating=\"5\""));

        // Verify secondary gain-map JPEG carries full hdrgm metadata.
        let gm_text = String::from_utf8_lossy(gm_slice);
        assert!(gm_text.contains("hdrgm:Version=\"1.0\""));
        assert!(gm_text.contains("hdrgm:GainMapMax=\"2.000000\""));
    }

    #[test]
    fn tiff16_pq_hdr_is_strictly_monotonic_and_preserves_neutral_gray() {
        let steps = 256u32;
        let mut ramp_rgb16 = Vec::with_capacity((steps * 3) as usize);
        for i in 0..steps {
            let v = ((i as f32 / (steps - 1) as f32) * 65_535.0).round() as u16;
            ramp_rgb16.extend_from_slice(&[v, v, v]);
        }

        let tiff_bytes =
            encode_tiff16_pq_hdr(steps, 1, &ramp_rgb16, None).expect("PQ TIFF16 encodes");
        let decoder = TiffDecoder::new(Cursor::new(&tiff_bytes)).expect("TIFF decodes");
        assert_eq!(decoder.dimensions(), (steps, 1));
        assert_eq!(decoder.color_type(), ColorType::Rgb16);

        let mut decoded_bytes = vec![0u8; decoder.total_bytes() as usize];
        decoder
            .read_image(&mut decoded_bytes)
            .expect("TIFF pixels read");
        let samples: Vec<u16> = decoded_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_ne_bytes([c[0], c[1]]))
            .collect();

        assert_eq!(samples.len(), (steps * 3) as usize);
        assert_eq!(samples[0], 0, "pure black must encode to PQ 0");

        let mut prev = 0u16;
        for px in samples.as_chunks::<3>().0 {
            // Neutral gray remains neutral through BT.2087 Rec.709 -> Rec.2020 + PQ.
            assert!(
                px[0].abs_diff(px[1]) <= 1 && px[1].abs_diff(px[2]) <= 1,
                "neutral gray drifted: {px:?}"
            );
            assert!(
                px[0] >= prev,
                "PQ curve must be monotonically non-decreasing: {} < {prev}",
                px[0]
            );
            prev = px[0];
        }

        // Peak specular white (1000 nits) on ST-2084 PQ is ~0.7518 * 65535 ≈ 49270.
        let peak = samples[samples.len() - 3];
        assert!(
            (48_000..=50_500).contains(&peak),
            "expected 1000-nit PQ peak near ~49270, got {peak}"
        );
    }

    #[test]
    fn hdr_encoders_reject_invalid_buffers() {
        assert!(matches!(
            encode_ultrahdr_gainmap_jpeg(4, 4, &[0u16; 10], 90, None, None, None),
            Err(ExportError::InvalidBuffer { .. })
        ));
        assert!(matches!(
            encode_tiff16_pq_hdr(0, 4, &[], None),
            Err(ExportError::InvalidBuffer { .. })
        ));
    }

    #[test]
    fn ultrahdr_mpf_backpatch_skips_mpf_signature_inside_app1_exif() {
        let (w, h) = (64, 48);
        let rgb16 = make_hdr_gradient_rgb16(w, h);

        // Craft an EXIF TIFF payload whose MakerNotes-like trailing blob contains an exact
        // 86-byte decoy starting with `MPF\0MM\x00*` followed by known sentinel bytes.
        let mut exif_with_decoy = Vec::new();
        exif_with_decoy.extend_from_slice(b"II\x2A\x00");
        exif_with_decoy.extend_from_slice(&8u32.to_le_bytes()); // IFD0 offset = 8
        exif_with_decoy.extend_from_slice(&0u16.to_le_bytes()); // 0 entries
        exif_with_decoy.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
        let decoy_start_in_exif = exif_with_decoy.len();
        exif_with_decoy.extend_from_slice(b"MPF\0MM\x00\x2A");
        exif_with_decoy.extend_from_slice(&[0xA5u8; MPF_PAYLOAD_LEN - 8]);
        let expected_decoy = exif_with_decoy[decoy_start_in_exif..].to_vec();
        assert_eq!(expected_decoy.len(), MPF_PAYLOAD_LEN);

        let bytes = encode_ultrahdr_gainmap_jpeg(
            w,
            h,
            &rgb16,
            90,
            None,
            Some(exif_with_decoy.clone()),
            None,
        )
        .expect("UltraHDR JPEG encoding with decoy MPF inside APP1 EXIF should succeed");

        // Confirm the decoy appears BEFORE the real APP2 MPF segment, so a naive byte scan
        // would have corrupted APP1 MakerNotes.
        let mpf_sig = b"MPF\0MM\x00\x2A";
        let first_raw_match = bytes
            .windows(mpf_sig.len())
            .position(|win| win == mpf_sig)
            .expect("decoy signature must exist in APP1 EXIF");
        let app2_mpf_pos = find_mpf_app2_payload_offset(&bytes)
            .expect("JPEG segment walker must locate the real APP2 MPF segment");
        assert!(
            first_raw_match < app2_mpf_pos,
            "APP1 decoy ({first_raw_match}) must precede APP2 MPF ({app2_mpf_pos})"
        );

        // Parse primary/secondary offsets from the real APP2 MPF segment.
        let mpf_tiff_start = app2_mpf_pos + MPF_PREFIX.len();
        let entry0_pos = mpf_tiff_start + 50;
        let primary_size =
            u32::from_be_bytes(bytes[entry0_pos + 4..entry0_pos + 8].try_into().unwrap()) as usize;
        let entry1_pos = entry0_pos + 16;
        let gainmap_size =
            u32::from_be_bytes(bytes[entry1_pos + 4..entry1_pos + 8].try_into().unwrap()) as usize;
        let gainmap_offset =
            u32::from_be_bytes(bytes[entry1_pos + 8..entry1_pos + 12].try_into().unwrap()) as usize;

        assert_eq!(mpf_tiff_start + gainmap_offset, primary_size);
        assert_eq!(primary_size + gainmap_size, bytes.len());
        assert_eq!(&bytes[primary_size - 2..primary_size], &[0xFF, 0xD9]);
        assert_eq!(&bytes[primary_size..primary_size + 2], &[0xFF, 0xD8]);
        assert_eq!(&bytes[bytes.len() - 2..], &[0xFF, 0xD9]);

        // Verify APP1 EXIF payload (including the embedded `MPF\0MM\x00*` MakerNotes decoy)
        // survived completely intact.
        let primary_jpeg = img_parts::jpeg::Jpeg::from_bytes(bytes[..primary_size].to_vec().into())
            .expect("primary JPEG parses cleanly");
        let extracted_exif = primary_jpeg
            .exif()
            .expect("APP1 EXIF segment must remain present");
        assert_eq!(
            extracted_exif.as_ref(),
            exif_with_decoy.as_slice(),
            "APP1 EXIF MakerNotes containing MPF\\0MM\\0* must remain completely untouched"
        );
        assert_eq!(
            &extracted_exif[decoy_start_in_exif..],
            expected_decoy.as_slice()
        );

        // Both primary and secondary gain-map JPEGs decode cleanly.
        let primary_img =
            image::load_from_memory(&bytes[..primary_size]).expect("primary SDR JPEG decodes");
        assert_eq!((primary_img.width(), primary_img.height()), (w, h));
        let gm_img =
            image::load_from_memory(&bytes[primary_size..]).expect("gain-map JPEG decodes");
        assert_eq!((gm_img.width(), gm_img.height()), (w, h));
    }
}
