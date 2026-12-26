//! Pure-Rust **AVIF** (AV1 Still Image File Format) encoder powered by `ravif` + `rav1e`.
//!
//! Compiles 100% in pure Rust with zero external assemblers (`nasm` not required)
//! and supports:
//! - SDR AVIF with optional ISOBMFF `colr` (`prof`) ICC profile and EXIF metadata embedding.
//! - True **10-bit PQ Rec.2100 HDR AVIF** (`encode_avif_pq_hdr`) with BT.2020 NCL 10-bit
//!   4:4:4 AV1 encoding and standards-compliant ISO/IEC 23008-12 `colr` (`nclx`) CICP
//!   signaling (`primaries = 9` BT.2020, `transfer = 16` SMPTE ST-2084 PQ,
//!   `matrix = 9` BT.2020 NCL, `full_range = 1`).

use crate::ExportError;
use crate::hdr::srgb16_to_pq10_rec2020_rgb;
use ravif::{BitDepth, Encoder, Img, MatrixCoefficients, PixelRange};
use rgb::FromSlice;

/// ISO/IEC 23008-12 / CICP code point for ITU-R BT.2020 color primaries.
const CICP_PRIMARIES_BT2020: u16 = 9;
/// ISO/IEC 23008-12 / CICP code point for SMPTE ST-2084 (PQ) transfer characteristics.
const CICP_TRANSFER_PQ: u16 = 16;
/// ISO/IEC 23008-12 / CICP code point for ITU-R BT.2020 non-constant luminance matrix.
const CICP_MATRIX_BT2020_NCL: u16 = 9;

/// Encodes an 8-bit RGB buffer into an opaque ISOBMFF **AVIF** image using `ravif`
/// (`speed = 6`, 10-bit internal AV1 encoding, quality `1..=100`).
///
/// When `icc_bytes` is `Some` and non-empty, embeds a standards-compliant ISO/IEC 23008-12
/// `colr` (`prof`) colour-information property box referencing the primary image item and
/// updates `iloc` payload offsets accordingly.
pub fn encode_avif(
    width: u32,
    height: u32,
    rgb8: &[u8],
    quality: u8,
    icc_bytes: Option<&[u8]>,
) -> Result<Vec<u8>, ExportError> {
    encode_avif_with_exif(width, height, rgb8, quality, icc_bytes, None)
}

/// Encodes an 8-bit RGB buffer into an opaque ISOBMFF **AVIF** image with optional
/// embedded ICC profile (`colr` `prof` box) and EXIF metadata.
pub fn encode_avif_with_exif(
    width: u32,
    height: u32,
    rgb8: &[u8],
    quality: u8,
    icc_bytes: Option<&[u8]>,
    exif_bytes: Option<&[u8]>,
) -> Result<Vec<u8>, ExportError> {
    let expected = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(3);
    if width == 0 || height == 0 || rgb8.len() != expected {
        return Err(ExportError::InvalidBuffer {
            width,
            height,
            expected,
            actual: rgb8.len(),
        });
    }

    let clamped_quality = f32::from(quality.clamp(1, 100));
    let mut encoder = Encoder::new()
        .with_quality(clamped_quality)
        .with_speed(6)
        .with_bit_depth(BitDepth::Ten);

    if let Some(exif) = exif_bytes.filter(|b| !b.is_empty()) {
        encoder = encoder.with_exif(exif);
    }

    let pixels = rgb8.as_rgb();
    let encoded = encoder
        .encode_rgb(Img::new(pixels, width as usize, height as usize))
        .map_err(|e| ExportError::Container(format!("AVIF encoding failed: {e}")))?;

    if let Some(icc) = icc_bytes.filter(|b| !b.is_empty()) {
        inject_avif_icc_profile(&encoded.avif_file, icc)
    } else {
        Ok(encoded.avif_file)
    }
}

/// Encodes a 16-bit sRGB RGB buffer into a true **10-bit PQ Rec.2100 HDR AVIF** image:
///
/// 1. Converts 16-bit sRGB through linear Rec.2020 gamut mapping, specular HDR highlight
///    headroom expansion (203 nits diffuse white -> 1,000 nits peak), and SMPTE ST-2084
///    PQ EOTF⁻¹ into true 10-bit (`0..=1023`) PQ Rec.2020 RGB samples.
/// 2. Converts 10-bit PQ Rec.2020 RGB to full-range 10-bit ITU-R BT.2020 NCL YCbCr planes
///    and encodes 4:4:4 10-bit AV1 via `ravif` (`speed = 6`, optional EXIF metadata).
/// 3. Writes an unambiguous ISO/IEC 23008-12 `colr` (`nclx`) box inside `meta/iprp/ipco`
///    signaling BT.2020 primaries (`9`), SMPTE ST-2084 PQ transfer (`16`), BT.2020 NCL
///    matrix (`9`), and full range (`0x80`), updating `ipma` and `iloc` offsets when needed.
pub fn encode_avif_pq_hdr(
    width: u32,
    height: u32,
    rgb16_srgb: &[u16],
    quality: u8,
    exif_bytes: Option<&[u8]>,
) -> Result<Vec<u8>, ExportError> {
    let pq_rgb10 = srgb16_to_pq10_rec2020_rgb(width, height, rgb16_srgb)?;

    let clamped_quality = f32::from(quality.clamp(1, 100));
    let mut encoder = Encoder::new()
        .with_quality(clamped_quality)
        .with_speed(6)
        .with_bit_depth(BitDepth::Ten);

    if let Some(exif) = exif_bytes.filter(|b| !b.is_empty()) {
        encoder = encoder.with_exif(exif);
    }

    let ycbcr_planes = pq_rgb10
        .into_iter()
        .map(|[r10, g10, b10]| pq10_rgb_to_bt2020_ncl_ycbcr10(r10, g10, b10));

    let encoded = encoder
        .encode_raw_planes_10_bit(
            width as usize,
            height as usize,
            ycbcr_planes,
            None::<[u16; 0]>,
            PixelRange::Full,
            MatrixCoefficients::BT2020NCL,
        )
        .map_err(|e| ExportError::Container(format!("HDR AVIF encoding failed: {e}")))?;

    inject_or_replace_avif_colr_nclx(
        &encoded.avif_file,
        CICP_PRIMARIES_BT2020,
        CICP_TRANSFER_PQ,
        CICP_MATRIX_BT2020_NCL,
        true,
    )
}

/// Converts 10-bit (`0..=1023`) full-range Rec.2020 RGB into 10-bit full-range
/// ITU-R BT.2020 non-constant luminance YCbCr (`Kr = 0.2627`, `Kg = 0.6780`, `Kb = 0.0593`).
#[inline]
fn pq10_rgb_to_bt2020_ncl_ycbcr10(r10: u16, g10: u16, b10: u16) -> [u16; 3] {
    const KR: f64 = 0.2627;
    const KG: f64 = 0.6780;
    const KB: f64 = 0.0593;
    const CB_DIV: f64 = 2.0 * (1.0 - KB); // 1.8814
    const CR_DIV: f64 = 2.0 * (1.0 - KR); // 1.4746

    let r = f64::from(r10);
    let g = f64::from(g10);
    let b = f64::from(b10);

    let y = KR * r + KG * g + KB * b;
    let cb = (b - y) / CB_DIV + 512.0;
    let cr = (r - y) / CR_DIV + 512.0;

    [
        y.round().clamp(0.0, 1_023.0) as u16,
        cb.round().clamp(0.0, 1_023.0) as u16,
        cr.round().clamp(0.0, 1_023.0) as u16,
    ]
}

/// Builds a 19-byte ISO/IEC 23008-12 `colr` (`nclx`) colour-information property box.
fn build_colr_nclx_box(
    color_primaries: u16,
    transfer_characteristics: u16,
    matrix_coefficients: u16,
    full_range: bool,
) -> [u8; 19] {
    let mut colr_box = [0u8; 19];
    colr_box[0..4].copy_from_slice(&19u32.to_be_bytes());
    colr_box[4..8].copy_from_slice(b"colr");
    colr_box[8..12].copy_from_slice(b"nclx");
    colr_box[12..14].copy_from_slice(&color_primaries.to_be_bytes());
    colr_box[14..16].copy_from_slice(&transfer_characteristics.to_be_bytes());
    colr_box[16..18].copy_from_slice(&matrix_coefficients.to_be_bytes());
    colr_box[18] = if full_range { 0x80 } else { 0x00 };
    colr_box
}

/// Ensures `meta/iprp/ipco` contains a single unambiguous `colr` (`nclx`) box with the
/// requested CICP parameters and that it is associated with the primary item in `ipma`.
///
/// - If `ipco` already contains a 19-byte `colr` (`nclx`) box (as emitted by `ravif` /
///   `avif-serialize` for non-default matrices such as `BT2020NCL`), replaces its payload
///   in place (and verifies/adds its `ipma` association without introducing duplicates).
/// - Otherwise appends the 19-byte `colr` (`nclx`) box to `ipco`, associates it in `ipma`,
///   and shifts `meta/iloc` byte offsets by the exact inserted delta.
fn inject_or_replace_avif_colr_nclx(
    avif: &[u8],
    color_primaries: u16,
    transfer_characteristics: u16,
    matrix_coefficients: u16,
    full_range: bool,
) -> Result<Vec<u8>, ExportError> {
    let colr_box = build_colr_nclx_box(
        color_primaries,
        transfer_characteristics,
        matrix_coefficients,
        full_range,
    );

    let (meta_start, meta_end) = find_box(avif, 0, avif.len(), b"meta").ok_or_else(|| {
        ExportError::Container("AVIF container missing top-level `meta` box".to_owned())
    })?;
    if meta_end - meta_start < 12 {
        return Err(ExportError::Container(
            "truncated AVIF `meta` box".to_owned(),
        ));
    }

    let meta_children_start = meta_start + 12;
    let primary_item_id = find_box(avif, meta_children_start, meta_end, b"pitm")
        .and_then(|(s, e)| {
            if e - s >= 14 {
                Some(u16::from_be_bytes([avif[s + 12], avif[s + 13]]))
            } else {
                None
            }
        })
        .unwrap_or(1);

    let (iprp_start, iprp_end) = find_box(avif, meta_children_start, meta_end, b"iprp")
        .ok_or_else(|| ExportError::Container("AVIF `meta` missing `iprp` box".to_owned()))?;
    let (ipco_start, ipco_end) = find_box(avif, iprp_start + 8, iprp_end, b"ipco")
        .ok_or_else(|| ExportError::Container("AVIF `iprp` missing `ipco` box".to_owned()))?;
    let (ipma_start, ipma_end) = find_box(avif, iprp_start + 8, iprp_end, b"ipma")
        .ok_or_else(|| ExportError::Container("AVIF `iprp` missing `ipma` box".to_owned()))?;

    // Inspect existing `ipco` boxes for any `colr` (`nclx`) box.
    let mut existing_nclx: Option<(usize, usize, usize)> = None;
    let mut prop_count = 0usize;
    let mut cursor = ipco_start + 8;
    while cursor < ipco_end {
        let (box_end, fourcc) = read_box_header(avif, cursor, ipco_end)?;
        prop_count += 1;
        if &fourcc == b"colr"
            && box_end - cursor == colr_box.len()
            && &avif[cursor + 8..cursor + 12] == b"nclx"
        {
            if existing_nclx.is_some() {
                return Err(ExportError::Container(
                    "AVIF `ipco` contains unexpected duplicate `colr` (`nclx`) boxes".to_owned(),
                ));
            }
            existing_nclx = Some((cursor, box_end, prop_count));
        }
        cursor = box_end;
    }

    if let Some((colr_start, colr_end, prop_idx)) = existing_nclx {
        if prop_idx > 127 {
            return Err(ExportError::Container(
                "AVIF `ipco` property index exceeds 7-bit `ipma` index".to_owned(),
            ));
        }
        let mut out = avif.to_vec();
        out[colr_start..colr_end].copy_from_slice(&colr_box);

        if ipma_has_association(&out[ipma_start..ipma_end], primary_item_id, prop_idx as u8)? {
            return Ok(out);
        }

        // Existing `colr(nclx)` was not yet associated with the primary item: add it to `ipma`.
        let new_ipma =
            append_ipma_association(&out[ipma_start..ipma_end], primary_item_id, prop_idx as u8)?;
        let new_ipco = out[ipco_start..ipco_end].to_vec();
        return rebuild_avif_with_ipco_ipma(
            &out, meta_start, meta_end, iprp_start, iprp_end, &new_ipco, &new_ipma,
        );
    }

    // No `colr(nclx)` box exists yet: append to `ipco`, associate in `ipma`, shift `iloc`.
    let new_prop_idx = prop_count + 1;
    if new_prop_idx > 127 {
        return Err(ExportError::Container(
            "AVIF `ipco` property count exceeds 7-bit `ipma` index".to_owned(),
        ));
    }

    let new_ipco_len = (ipco_end - ipco_start) + colr_box.len();
    let mut new_ipco = Vec::with_capacity(new_ipco_len);
    new_ipco.extend_from_slice(&(new_ipco_len as u32).to_be_bytes());
    new_ipco.extend_from_slice(&avif[ipco_start + 4..ipco_end]);
    new_ipco.extend_from_slice(&colr_box);

    let new_ipma = append_ipma_association(
        &avif[ipma_start..ipma_end],
        primary_item_id,
        new_prop_idx as u8,
    )?;

    rebuild_avif_with_ipco_ipma(
        avif, meta_start, meta_end, iprp_start, iprp_end, &new_ipco, &new_ipma,
    )
}

/// Rebuilds `iprp` and `meta` with replacement `ipco` and `ipma` boxes, shifting any `iloc`
/// byte offsets at or past `meta_end` by the exact size delta.
fn rebuild_avif_with_ipco_ipma(
    avif: &[u8],
    meta_start: usize,
    meta_end: usize,
    iprp_start: usize,
    iprp_end: usize,
    new_ipco: &[u8],
    new_ipma: &[u8],
) -> Result<Vec<u8>, ExportError> {
    let meta_children_start = meta_start + 12;

    let mut new_iprp_body = Vec::with_capacity((iprp_end - iprp_start) + 32);
    let mut cursor = iprp_start + 8;
    while cursor < iprp_end {
        let (box_end, fourcc) = read_box_header(avif, cursor, iprp_end)?;
        if &fourcc == b"ipco" {
            new_iprp_body.extend_from_slice(new_ipco);
        } else if &fourcc == b"ipma" {
            new_iprp_body.extend_from_slice(new_ipma);
        } else {
            new_iprp_body.extend_from_slice(&avif[cursor..box_end]);
        }
        cursor = box_end;
    }
    let new_iprp_len = 8 + new_iprp_body.len();
    let mut new_iprp = Vec::with_capacity(new_iprp_len);
    new_iprp.extend_from_slice(&(new_iprp_len as u32).to_be_bytes());
    new_iprp.extend_from_slice(b"iprp");
    new_iprp.extend_from_slice(&new_iprp_body);

    let delta = new_iprp_len
        .checked_sub(iprp_end - iprp_start)
        .ok_or_else(|| {
            ExportError::Container("unexpected AVIF `iprp` size underflow".to_owned())
        })?;

    let mut new_meta_body = Vec::with_capacity((meta_end - meta_children_start) + delta);
    let mut m_cursor = meta_children_start;
    while m_cursor < meta_end {
        let (box_end, fourcc) = read_box_header(avif, m_cursor, meta_end)?;
        if &fourcc == b"iloc" {
            let shifted =
                shift_iloc_offsets(&avif[m_cursor..box_end], meta_end as u32, delta as u32)?;
            new_meta_body.extend_from_slice(&shifted);
        } else if &fourcc == b"iprp" {
            new_meta_body.extend_from_slice(&new_iprp);
        } else {
            new_meta_body.extend_from_slice(&avif[m_cursor..box_end]);
        }
        m_cursor = box_end;
    }
    let new_meta_len = 12 + new_meta_body.len();
    let mut out = Vec::with_capacity(avif.len() + delta);
    out.extend_from_slice(&avif[..meta_start]);
    out.extend_from_slice(&(new_meta_len as u32).to_be_bytes());
    out.extend_from_slice(&avif[meta_start + 4..meta_start + 12]);
    out.extend_from_slice(&new_meta_body);
    out.extend_from_slice(&avif[meta_end..]);

    Ok(out)
}

/// Injects an ISO/IEC 23008-12 `colr` (`prof`) ICC profile box into `meta/iprp/ipco`,
/// associates it with the primary item in `meta/iprp/ipma`, and shifts all `meta/iloc`
/// byte offsets into `mdat` by the exact inserted delta.
fn inject_avif_icc_profile(avif: &[u8], icc: &[u8]) -> Result<Vec<u8>, ExportError> {
    // Build the `colr` (prof) box: [size: u32 BE][b"colr"][b"prof"][icc bytes]
    let colr_size = u32::try_from(8 + 4 + icc.len())
        .map_err(|_| ExportError::Container("ICC profile too large for AVIF box".to_owned()))?;
    let mut colr_box = Vec::with_capacity(colr_size as usize);
    colr_box.extend_from_slice(&colr_size.to_be_bytes());
    colr_box.extend_from_slice(b"colr");
    colr_box.extend_from_slice(b"prof");
    colr_box.extend_from_slice(icc);

    // Locate the top-level `meta` box.
    let (meta_start, meta_end) = find_box(avif, 0, avif.len(), b"meta").ok_or_else(|| {
        ExportError::Container("AVIF container missing top-level `meta` box".to_owned())
    })?;
    if meta_end - meta_start < 12 {
        return Err(ExportError::Container(
            "truncated AVIF `meta` box".to_owned(),
        ));
    }

    // Parse children of `meta` (FullBox: 12-byte header).
    let meta_children_start = meta_start + 12;
    let primary_item_id = find_box(avif, meta_children_start, meta_end, b"pitm")
        .and_then(|(s, e)| {
            if e - s >= 14 {
                Some(u16::from_be_bytes([avif[s + 12], avif[s + 13]]))
            } else {
                None
            }
        })
        .unwrap_or(1);

    let (iprp_start, iprp_end) = find_box(avif, meta_children_start, meta_end, b"iprp")
        .ok_or_else(|| ExportError::Container("AVIF `meta` missing `iprp` box".to_owned()))?;
    let (ipco_start, ipco_end) = find_box(avif, iprp_start + 8, iprp_end, b"ipco")
        .ok_or_else(|| ExportError::Container("AVIF `iprp` missing `ipco` box".to_owned()))?;
    let (ipma_start, ipma_end) = find_box(avif, iprp_start + 8, iprp_end, b"ipma")
        .ok_or_else(|| ExportError::Container("AVIF `iprp` missing `ipma` box".to_owned()))?;

    // Count existing properties inside `ipco` so we assign the exact 1-based property index.
    let prop_count = count_child_boxes(avif, ipco_start + 8, ipco_end)?;
    let new_prop_idx = prop_count + 1;
    if new_prop_idx > 127 {
        return Err(ExportError::Container(
            "AVIF `ipco` property count exceeds 7-bit `ipma` index".to_owned(),
        ));
    }

    // Rebuild `ipco` with appended `colr` (prof) box.
    let new_ipco_len = (ipco_end - ipco_start) + colr_box.len();
    let mut new_ipco = Vec::with_capacity(new_ipco_len);
    new_ipco.extend_from_slice(&(new_ipco_len as u32).to_be_bytes());
    new_ipco.extend_from_slice(&avif[ipco_start + 4..ipco_end]);
    new_ipco.extend_from_slice(&colr_box);

    // Rebuild `ipma` associating `new_prop_idx` (non-essential) with `primary_item_id`.
    let new_ipma = append_ipma_association(
        &avif[ipma_start..ipma_end],
        primary_item_id,
        new_prop_idx as u8,
    )?;

    rebuild_avif_with_ipco_ipma(
        avif, meta_start, meta_end, iprp_start, iprp_end, &new_ipco, &new_ipma,
    )
}

fn read_fixed_bytes<const N: usize>(
    buf: &[u8],
    offset: usize,
    err_msg: &str,
) -> Result<[u8; N], ExportError> {
    let end = offset
        .checked_add(N)
        .ok_or_else(|| ExportError::Container(err_msg.to_owned()))?;
    buf.get(offset..end)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| ExportError::Container(err_msg.to_owned()))
}

fn read_box_header(
    buf: &[u8],
    start: usize,
    limit: usize,
) -> Result<(usize, [u8; 4]), ExportError> {
    let Some(hdr_end) = start.checked_add(8) else {
        return Err(ExportError::Container(
            "ISOBMFF box header offset overflow".to_owned(),
        ));
    };
    if hdr_end > limit {
        return Err(ExportError::Container(
            "truncated ISOBMFF box header".to_owned(),
        ));
    }
    let size = u32::from_be_bytes(read_fixed_bytes::<4>(
        buf,
        start,
        "truncated ISOBMFF box size",
    )?) as usize;
    let fourcc = read_fixed_bytes::<4>(buf, start + 4, "truncated ISOBMFF box fourcc")?;
    if size < 8 || start.checked_add(size).is_none_or(|end| end > limit) {
        return Err(ExportError::Container(format!(
            "invalid ISOBMFF box size {size} for {:?}",
            std::str::from_utf8(&fourcc)
        )));
    }
    Ok((start + size, fourcc))
}

fn find_box(buf: &[u8], start: usize, limit: usize, target: &[u8; 4]) -> Option<(usize, usize)> {
    let mut cursor = start;
    while cursor + 8 <= limit {
        let size = u32::from_be_bytes(buf[cursor..cursor + 4].try_into().ok()?) as usize;
        if size < 8 || cursor + size > limit {
            return None;
        }
        if &buf[cursor + 4..cursor + 8] == target {
            return Some((cursor, cursor + size));
        }
        cursor += size;
    }
    None
}

fn count_child_boxes(buf: &[u8], start: usize, limit: usize) -> Result<usize, ExportError> {
    let mut cursor = start;
    let mut count = 0usize;
    while cursor < limit {
        let (end, _) = read_box_header(buf, cursor, limit)?;
        count += 1;
        cursor = end;
    }
    Ok(count)
}

fn ipma_has_association(
    ipma: &[u8],
    target_item_id: u16,
    prop_idx: u8,
) -> Result<bool, ExportError> {
    if ipma.len() < 16 {
        return Err(ExportError::Container(
            "truncated AVIF `ipma` box".to_owned(),
        ));
    }
    let version = ipma[8];
    let flags = u32::from_be_bytes([0, ipma[9], ipma[10], ipma[11]]);
    if version != 0 || (flags & 1) != 0 {
        return Err(ExportError::Container(
            "unsupported AVIF `ipma` version/flags".to_owned(),
        ));
    }

    let entry_count = u32::from_be_bytes(read_fixed_bytes::<4>(
        ipma,
        12,
        "truncated AVIF `ipma` entry count",
    )?) as usize;
    let mut pos = 16usize;
    for _ in 0..entry_count {
        if pos + 3 > ipma.len() {
            return Err(ExportError::Container("truncated `ipma` entry".to_owned()));
        }
        let item_id = u16::from_be_bytes([ipma[pos], ipma[pos + 1]]);
        let assoc_count = ipma[pos + 2] as usize;
        let entry_end = pos + 3 + assoc_count;
        if entry_end > ipma.len() {
            return Err(ExportError::Container(
                "truncated `ipma` associations".to_owned(),
            ));
        }
        if item_id == target_item_id {
            return Ok(ipma[pos + 3..entry_end]
                .iter()
                .any(|&assoc| (assoc & 0x7F) == (prop_idx & 0x7F)));
        }
        pos = entry_end;
    }
    Ok(false)
}

fn append_ipma_association(
    ipma: &[u8],
    target_item_id: u16,
    prop_idx_non_essential: u8,
) -> Result<Vec<u8>, ExportError> {
    if ipma.len() < 16 {
        return Err(ExportError::Container(
            "truncated AVIF `ipma` box".to_owned(),
        ));
    }
    let version = ipma[8];
    let flags = u32::from_be_bytes([0, ipma[9], ipma[10], ipma[11]]);
    if version != 0 || (flags & 1) != 0 {
        return Err(ExportError::Container(
            "unsupported AVIF `ipma` version/flags".to_owned(),
        ));
    }

    let entry_count = u32::from_be_bytes(read_fixed_bytes::<4>(
        ipma,
        12,
        "truncated AVIF `ipma` entry count",
    )?) as usize;
    let mut body = Vec::with_capacity(ipma.len() - 12 + 1);
    body.extend_from_slice(&ipma[12..16]);

    let mut pos = 16usize;
    let mut matched = false;
    for _ in 0..entry_count {
        if pos + 3 > ipma.len() {
            return Err(ExportError::Container("truncated `ipma` entry".to_owned()));
        }
        let item_id = u16::from_be_bytes([ipma[pos], ipma[pos + 1]]);
        let assoc_count = ipma[pos + 2] as usize;
        let entry_end = pos + 3 + assoc_count;
        if entry_end > ipma.len() {
            return Err(ExportError::Container(
                "truncated `ipma` associations".to_owned(),
            ));
        }
        body.extend_from_slice(&item_id.to_be_bytes());
        if item_id == target_item_id {
            matched = true;
            let new_count = u8::try_from(assoc_count + 1)
                .map_err(|_| ExportError::Container("`ipma` association overflow".to_owned()))?;
            body.push(new_count);
            body.extend_from_slice(&ipma[pos + 3..entry_end]);
            body.push(prop_idx_non_essential & 0x7F);
        } else {
            body.push(assoc_count as u8);
            body.extend_from_slice(&ipma[pos + 3..entry_end]);
        }
        pos = entry_end;
    }

    if !matched {
        return Err(ExportError::Container(
            "primary item not found in AVIF `ipma` box".to_owned(),
        ));
    }

    let new_len = 12 + body.len();
    let mut out = Vec::with_capacity(new_len);
    out.extend_from_slice(&(new_len as u32).to_be_bytes());
    out.extend_from_slice(&ipma[4..12]);
    out.extend_from_slice(&body);
    Ok(out)
}

fn shift_iloc_offsets(iloc: &[u8], min_offset: u32, delta: u32) -> Result<Vec<u8>, ExportError> {
    if iloc.len() < 16 {
        return Err(ExportError::Container(
            "truncated AVIF `iloc` box".to_owned(),
        ));
    }
    let version = iloc[8];
    let offset_size = (iloc[12] >> 4) as usize;
    let length_size = (iloc[12] & 0x0F) as usize;
    let base_offset_size = (iloc[13] >> 4) as usize;
    if version != 0 || offset_size != 4 || length_size != 4 || base_offset_size != 0 {
        return Err(ExportError::Container(
            "unsupported AVIF `iloc` encoding layout".to_owned(),
        ));
    }

    let mut out = iloc.to_vec();
    let item_count = u16::from_be_bytes([out[14], out[15]]) as usize;
    let mut pos = 16usize;
    for _ in 0..item_count {
        if pos + 6 > out.len() {
            return Err(ExportError::Container("truncated `iloc` item".to_owned()));
        }
        // item_id (2) + data_reference_index (2) + extent_count (2)
        let extent_count = u16::from_be_bytes([out[pos + 4], out[pos + 5]]) as usize;
        pos += 6;
        for _ in 0..extent_count {
            if pos + 8 > out.len() {
                return Err(ExportError::Container("truncated `iloc` extent".to_owned()));
            }
            let off = u32::from_be_bytes(read_fixed_bytes::<4>(
                &out,
                pos,
                "truncated `iloc` extent offset",
            )?);
            if off >= min_offset {
                let shifted = off
                    .checked_add(delta)
                    .ok_or_else(|| ExportError::Container("`iloc` offset overflow".to_owned()))?;
                out[pos..pos + 4].copy_from_slice(&shifted.to_be_bytes());
            }
            pos += 8;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rawr_color::OutputColorSpace;

    fn make_rgb8_gradient(w: u32, h: u32) -> Vec<u8> {
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                rgb.push(((x * 255) / w.max(1)) as u8);
                rgb.push(((y * 255) / h.max(1)) as u8);
                rgb.push((((x + y) * 127) / (w + h).max(1)) as u8);
            }
        }
        rgb
    }

    fn verify_isobmff_boxes(bytes: &[u8]) {
        assert!(bytes.len() >= 16);
        assert_eq!(&bytes[4..12], b"ftypavif", "must start with ftypavif box");
        let mut cursor = 0usize;
        let mut saw_meta = false;
        let mut saw_mdat = false;
        while cursor < bytes.len() {
            let (end, fourcc) = read_box_header(bytes, cursor, bytes.len()).unwrap();
            if &fourcc == b"meta" {
                saw_meta = true;
            } else if &fourcc == b"mdat" {
                saw_mdat = true;
            }
            cursor = end;
        }
        assert_eq!(
            cursor,
            bytes.len(),
            "ISOBMFF top-level boxes must sum to file size"
        );
        assert!(saw_meta && saw_mdat);
    }

    #[test]
    fn encode_avif_produces_valid_isobmff_ftypavif_container() {
        let rgb = make_rgb8_gradient(64, 48);
        let avif = encode_avif(64, 48, &rgb, 85, None).expect("AVIF encoding should succeed");
        verify_isobmff_boxes(&avif);
        assert!(avif.len() > 200, "encoded AVIF should be non-trivial");
    }

    #[test]
    fn encode_avif_embeds_icc_colr_prof_and_keeps_iloc_offsets_valid() {
        let rgb = make_rgb8_gradient(64, 48);
        let p3_icc = OutputColorSpace::DisplayP3.encode_icc_bytes().unwrap();

        let avif =
            encode_avif(64, 48, &rgb, 88, Some(&p3_icc)).expect("AVIF with ICC should succeed");
        verify_isobmff_boxes(&avif);

        // Verify `colr` (`prof`) box containing the exact Display P3 ICC profile is present inside `ipco`.
        let (meta_s, meta_e) = find_box(&avif, 0, avif.len(), b"meta").unwrap();
        let (mdat_s, mdat_e) = find_box(&avif, 0, avif.len(), b"mdat").unwrap();
        let (iprp_s, iprp_e) = find_box(&avif, meta_s + 12, meta_e, b"iprp").unwrap();
        let (ipco_s, ipco_e) = find_box(&avif, iprp_s + 8, iprp_e, b"ipco").unwrap();

        let mut found_icc = false;
        let mut c = ipco_s + 8;
        while c < ipco_e {
            let (end, fourcc) = read_box_header(&avif, c, ipco_e).unwrap();
            if &fourcc == b"colr" && &avif[c + 8..c + 12] == b"prof" {
                assert_eq!(&avif[c + 12..end], p3_icc.as_slice());
                found_icc = true;
            }
            c = end;
        }
        assert!(
            found_icc,
            "AVIF `ipco` must contain `colr` (`prof`) ICC profile box"
        );

        // Verify `iloc` extent falls cleanly inside `mdat` payload.
        let (iloc_s, iloc_e) = find_box(&avif, meta_s + 12, meta_e, b"iloc").unwrap();
        let iloc = &avif[iloc_s..iloc_e];
        let ext_off = u32::from_be_bytes(iloc[22..26].try_into().unwrap()) as usize;
        let ext_len = u32::from_be_bytes(iloc[26..30].try_into().unwrap()) as usize;
        assert_eq!(ext_off, mdat_s + 8);
        assert!(ext_off + ext_len <= mdat_e);
    }

    #[test]
    fn encode_avif_rejects_invalid_buffer() {
        assert!(matches!(
            encode_avif(8, 8, &[0u8; 10], 80, None),
            Err(ExportError::InvalidBuffer { .. })
        ));
        assert!(matches!(
            encode_avif(0, 8, &[], 80, None),
            Err(ExportError::InvalidBuffer { .. })
        ));
        assert!(matches!(
            encode_avif_pq_hdr(8, 8, &[0u16; 10], 80, None),
            Err(ExportError::InvalidBuffer { .. })
        ));
        assert!(matches!(
            encode_avif_pq_hdr(0, 8, &[], 80, None),
            Err(ExportError::InvalidBuffer { .. })
        ));
    }

    fn make_rgb16_hdr_gradient(w: u32, h: u32) -> Vec<u16> {
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 65_535) / w.max(1)) as u16;
                let g = ((y * 65_535) / h.max(1)) as u16;
                let b = (((x + y) * 32_767) / (w + h).max(1)) as u16;
                rgb.extend_from_slice(&[r, g, b]);
            }
        }
        rgb
    }

    #[test]
    fn encode_avif_pq_hdr_writes_single_bt2020_pq_colr_nclx_and_valid_iloc() {
        let (w, h) = (64, 48);
        let rgb16 = make_rgb16_hdr_gradient(w, h);
        // Minimal valid TIFF EXIF block to exercise multi-item `iloc` offset integrity too.
        let exif = b"II\x2A\x00\x08\x00\x00\x00\x00\x00\x00\x00\x00\x00";

        let avif = encode_avif_pq_hdr(w, h, &rgb16, 88, Some(exif))
            .expect("10-bit PQ HDR AVIF encoding should succeed");
        verify_isobmff_boxes(&avif);
        assert!(avif.len() > 200);

        let (meta_s, meta_e) = find_box(&avif, 0, avif.len(), b"meta").unwrap();
        let (mdat_s, mdat_e) = find_box(&avif, 0, avif.len(), b"mdat").unwrap();
        let (iprp_s, iprp_e) = find_box(&avif, meta_s + 12, meta_e, b"iprp").unwrap();
        let (ipco_s, ipco_e) = find_box(&avif, iprp_s + 8, iprp_e, b"ipco").unwrap();
        let (ipma_s, ipma_e) = find_box(&avif, iprp_s + 8, iprp_e, b"ipma").unwrap();

        let expected_nclx_fields: [u8; 7] = [0x00, 0x09, 0x00, 0x10, 0x00, 0x09, 0x80];
        let mut nclx_indices = Vec::new();
        let mut pixi_10bit = false;
        let mut idx = 0usize;
        let mut c = ipco_s + 8;
        while c < ipco_e {
            let (end, fourcc) = read_box_header(&avif, c, ipco_e).unwrap();
            idx += 1;
            if &fourcc == b"colr" && &avif[c + 8..c + 12] == b"nclx" {
                assert_eq!(end - c, 19, "`colr` (`nclx`) box must be 19 bytes");
                assert_eq!(&avif[c + 12..end], &expected_nclx_fields);
                nclx_indices.push(idx as u8);
            } else if &fourcc == b"pixi" {
                // FullBox (12) + num_channels (1) + 3 * depth (3)
                assert_eq!(&avif[c + 12..end], &[3, 10, 10, 10]);
                pixi_10bit = true;
            }
            c = end;
        }

        assert_eq!(
            nclx_indices.len(),
            1,
            "AVIF `ipco` must contain exactly one `colr` (`nclx`) box with no conflicting duplicates"
        );
        assert!(pixi_10bit, "HDR AVIF must declare 10-bit 3-channel `pixi`");
        assert!(
            ipma_has_association(&avif[ipma_s..ipma_e], 1, nclx_indices[0]).unwrap(),
            "primary item must be associated with the `colr` (`nclx`) box in `ipma`"
        );

        // Verify every `iloc` item extent lands cleanly inside `mdat`.
        let (iloc_s, iloc_e) = find_box(&avif, meta_s + 12, meta_e, b"iloc").unwrap();
        let iloc = &avif[iloc_s..iloc_e];
        let item_count = u16::from_be_bytes([iloc[14], iloc[15]]) as usize;
        assert_eq!(item_count, 2, "expected Exif + primary AV1 items in `iloc`");
        let mut pos = 16usize;
        let mut total_extent_bytes = 0usize;
        for _ in 0..item_count {
            let extent_count = u16::from_be_bytes([iloc[pos + 4], iloc[pos + 5]]) as usize;
            pos += 6;
            for _ in 0..extent_count {
                let off = u32::from_be_bytes(iloc[pos..pos + 4].try_into().unwrap()) as usize;
                let len = u32::from_be_bytes(iloc[pos + 4..pos + 8].try_into().unwrap()) as usize;
                assert!(off >= mdat_s + 8, "iloc extent offset before mdat payload");
                assert!(off + len <= mdat_e, "iloc extent exceeds mdat end");
                total_extent_bytes += len;
                pos += 8;
            }
        }
        assert_eq!(total_extent_bytes, mdat_e - (mdat_s + 8));
    }

    #[test]
    fn inject_or_replace_avif_colr_nclx_appends_cleanly_when_absent() {
        // Standard SDR AVIF from `ravif` with default BT.601 omits `colr(nclx)`.
        let rgb = make_rgb8_gradient(32, 24);
        let sdr_avif = encode_avif(32, 24, &rgb, 80, None).unwrap();

        let patched = inject_or_replace_avif_colr_nclx(
            &sdr_avif,
            CICP_PRIMARIES_BT2020,
            CICP_TRANSFER_PQ,
            CICP_MATRIX_BT2020_NCL,
            true,
        )
        .expect("appending `colr(nclx)` when absent should succeed");
        verify_isobmff_boxes(&patched);

        let expected_nclx: [u8; 11] = [
            b'n', b'c', b'l', b'x', 0x00, 0x09, 0x00, 0x10, 0x00, 0x09, 0x80,
        ];
        assert!(
            patched
                .windows(expected_nclx.len())
                .any(|w| w == expected_nclx),
            "patched AVIF must contain appended `colr(nclx)` marker"
        );

        let (meta_s, meta_e) = find_box(&patched, 0, patched.len(), b"meta").unwrap();
        let (mdat_s, mdat_e) = find_box(&patched, 0, patched.len(), b"mdat").unwrap();
        let (iloc_s, iloc_e) = find_box(&patched, meta_s + 12, meta_e, b"iloc").unwrap();
        let iloc = &patched[iloc_s..iloc_e];
        let ext_off = u32::from_be_bytes(iloc[22..26].try_into().unwrap()) as usize;
        let ext_len = u32::from_be_bytes(iloc[26..30].try_into().unwrap()) as usize;
        assert_eq!(ext_off, mdat_s + 8);
        assert_eq!(ext_off + ext_len, mdat_e);
    }
}
