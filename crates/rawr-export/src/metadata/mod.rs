//! Pure-Rust EXIF TIFF & Adobe XMP metadata encoding, GPS stripping, and source
//! container EXIF extraction for color-managed export.

mod exif;
mod extract;
#[cfg(test)]
mod tests;

pub use exif::build_exif_payload;
pub(crate) use exif::{f64_to_rational, format_exif_datetime, parse_shutter_speed_rational};
pub use extract::extract_source_exif_bytes;

/// Maximum EXIF payload size read from JPEG/PNG/WebP containers (8 MiB).
const MAX_EXIF_EXTRACT_BYTES: usize = 8 * 1024 * 1024;

/// TIFF ASCII data type (NUL-terminated 8-bit string).
const TIFF_TYPE_ASCII: u16 = 2;
/// TIFF SHORT data type (16-bit unsigned integer).
const TIFF_TYPE_SHORT: u16 = 3;
/// TIFF LONG data type (32-bit unsigned integer).
const TIFF_TYPE_LONG: u16 = 4;
/// TIFF RATIONAL data type (two 32-bit unsigned integers: numerator / denominator).
const TIFF_TYPE_RATIONAL: u16 = 5;

// IFD0 tags
const TAG_IMAGE_DESCRIPTION: u16 = 0x010E;
const TAG_MAKE: u16 = 0x010F;
const TAG_MODEL: u16 = 0x0110;
const TAG_SOFTWARE: u16 = 0x0131;
const TAG_DATE_TIME: u16 = 0x0132;
const TAG_EXIF_IFD_POINTER: u16 = 0x8769;
const TAG_GPS_INFO_IFD_POINTER: u16 = 0x8825;

// ExifIFD tags
const TAG_EXPOSURE_TIME: u16 = 0x829A;
const TAG_F_NUMBER: u16 = 0x829D;
const TAG_ISO_SPEED_RATINGS: u16 = 0x8827;
const TAG_DATE_TIME_ORIGINAL: u16 = 0x9003;
const TAG_FOCAL_LENGTH: u16 = 0x920A;
const TAG_LENS_MODEL: u16 = 0xA434;

/// Source photo metadata passed into the export pipeline for EXIF & XMP embedding.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExportSourceMetadata {
    pub make: Option<String>,
    pub model: Option<String>,
    pub lens: Option<String>,
    pub iso: Option<u32>,
    pub aperture: Option<f32>,
    pub focal_length_mm: Option<f32>,
    pub shutter_speed: Option<String>,
    pub capture_date: Option<String>,
    pub title: Option<String>,
    pub caption: Option<String>,
    pub keywords: Vec<String>,
    pub rating: u8,
    pub source_exif_raw: Option<Vec<u8>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TiffEndian {
    Little,
    Big,
}

impl TiffEndian {
    fn read_u16(self, buf: &[u8], offset: usize) -> Option<u16> {
        let end = offset.checked_add(2)?;
        let bytes: [u8; 2] = buf.get(offset..end)?.try_into().ok()?;
        Some(match self {
            Self::Little => u16::from_le_bytes(bytes),
            Self::Big => u16::from_be_bytes(bytes),
        })
    }

    fn read_u32(self, buf: &[u8], offset: usize) -> Option<u32> {
        let end = offset.checked_add(4)?;
        let bytes: [u8; 4] = buf.get(offset..end)?.try_into().ok()?;
        Some(match self {
            Self::Little => u32::from_le_bytes(bytes),
            Self::Big => u32::from_be_bytes(bytes),
        })
    }

    fn write_u16(self, buf: &mut [u8], offset: usize, value: u16) {
        let bytes = match self {
            Self::Little => value.to_le_bytes(),
            Self::Big => value.to_be_bytes(),
        };
        buf[offset..offset + 2].copy_from_slice(&bytes);
    }

    fn write_u32(self, buf: &mut [u8], offset: usize, value: u32) {
        let bytes = match self {
            Self::Little => value.to_le_bytes(),
            Self::Big => value.to_be_bytes(),
        };
        buf[offset..offset + 4].copy_from_slice(&bytes);
    }
}

fn detect_valid_tiff(raw: &[u8]) -> Option<TiffEndian> {
    if raw.len() < 8 {
        return None;
    }
    let endian = match &raw[..4] {
        b"II\x2A\x00" => TiffEndian::Little,
        b"MM\x00\x2A" => TiffEndian::Big,
        _ => return None,
    };
    let ifd0_offset = endian.read_u32(raw, 4)? as usize;
    if ifd0_offset < 8 || ifd0_offset.checked_add(2)? > raw.len() {
        return None;
    }
    Some(endian)
}

fn non_empty_trimmed(opt: Option<&str>) -> Option<&str> {
    opt.map(str::trim).filter(|s| !s.is_empty())
}

/// Builds a standards-compliant Adobe XMP RDF packet (`<?xpacket ...>`) from `meta`.
///
/// Includes `xmp:CreatorTool="rawr"`, `xmp:Rating`, `dc:title`, `dc:description`,
/// `dc:subject` (`<rdf:Bag>`), and `aux:Lens` when populated. Returns `None` if
/// `meta` carries no metadata fields at all.
pub fn build_xmp_packet(meta: &ExportSourceMetadata) -> Option<Vec<u8>> {
    let title = non_empty_trimmed(meta.title.as_deref());
    let caption = non_empty_trimmed(meta.caption.as_deref());
    let lens = non_empty_trimmed(meta.lens.as_deref());
    let keywords: Vec<&str> = meta
        .keywords
        .iter()
        .map(|k| k.trim())
        .filter(|k| !k.is_empty())
        .collect();

    let has_any_metadata = title.is_some()
        || caption.is_some()
        || lens.is_some()
        || !keywords.is_empty()
        || meta.rating > 0
        || non_empty_trimmed(meta.make.as_deref()).is_some()
        || non_empty_trimmed(meta.model.as_deref()).is_some()
        || meta.iso.is_some_and(|v| v > 0)
        || meta.aperture.is_some_and(|v| v.is_finite() && v > 0.0)
        || meta
            .focal_length_mm
            .is_some_and(|v| v.is_finite() && v > 0.0)
        || non_empty_trimmed(meta.shutter_speed.as_deref()).is_some()
        || non_empty_trimmed(meta.capture_date.as_deref()).is_some()
        || meta.source_exif_raw.as_ref().is_some_and(|b| !b.is_empty());

    if !has_any_metadata {
        return None;
    }

    let mut xml = String::with_capacity(512);
    xml.push_str("<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n");
    xml.push_str("<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"rawr\">\n");
    xml.push_str(" <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n");
    xml.push_str("  <rdf:Description rdf:about=\"\"\n");
    xml.push_str("    xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\"\n");
    xml.push_str("    xmlns:dc=\"http://purl.org/dc/elements/1.1/\"\n");
    xml.push_str("    xmlns:aux=\"http://ns.adobe.com/exif/1.0/aux/\"\n");
    xml.push_str("    xmp:CreatorTool=\"rawr\"");

    if meta.rating > 0 {
        let clamped_rating = meta.rating.min(5);
        xml.push_str(&format!("\n    xmp:Rating=\"{clamped_rating}\""));
    }
    if let Some(lens_str) = lens {
        xml.push_str("\n    aux:Lens=\"");
        push_xml_escaped(&mut xml, lens_str);
        xml.push('"');
    }

    let has_children = title.is_some() || caption.is_some() || !keywords.is_empty();
    if !has_children {
        xml.push_str("/>\n");
    } else {
        xml.push_str(">\n");

        if let Some(title_str) = title {
            xml.push_str("   <dc:title>\n");
            xml.push_str("    <rdf:Alt>\n");
            xml.push_str("     <rdf:li xml:lang=\"x-default\">");
            push_xml_escaped(&mut xml, title_str);
            xml.push_str("</rdf:li>\n");
            xml.push_str("    </rdf:Alt>\n");
            xml.push_str("   </dc:title>\n");
        }

        if let Some(caption_str) = caption {
            xml.push_str("   <dc:description>\n");
            xml.push_str("    <rdf:Alt>\n");
            xml.push_str("     <rdf:li xml:lang=\"x-default\">");
            push_xml_escaped(&mut xml, caption_str);
            xml.push_str("</rdf:li>\n");
            xml.push_str("    </rdf:Alt>\n");
            xml.push_str("   </dc:description>\n");
        }

        if !keywords.is_empty() {
            xml.push_str("   <dc:subject>\n");
            xml.push_str("    <rdf:Bag>\n");
            for kw in keywords {
                xml.push_str("     <rdf:li>");
                push_xml_escaped(&mut xml, kw);
                xml.push_str("</rdf:li>\n");
            }
            xml.push_str("    </rdf:Bag>\n");
            xml.push_str("   </dc:subject>\n");
        }

        xml.push_str("  </rdf:Description>\n");
    }

    xml.push_str(" </rdf:RDF>\n");
    xml.push_str("</x:xmpmeta>\n");
    xml.push_str("<?xpacket end=\"w\"?>");

    Some(xml.into_bytes())
}

fn push_xml_escaped(dst: &mut String, text: &str) {
    for ch in text.chars() {
        match ch {
            '&' => dst.push_str("&amp;"),
            '<' => dst.push_str("&lt;"),
            '>' => dst.push_str("&gt;"),
            '"' => dst.push_str("&quot;"),
            '\'' => dst.push_str("&apos;"),
            c if (c as u32) < 0x20 && !matches!(c, '\t' | '\n' | '\r') => {}
            c => dst.push(c),
        }
    }
}
