//! Pure-Rust multi-page PDF 1.4 writer for Print & Photo Book export.
//!
//! Zero external crates: embeds JPEG page images directly as `/DCTDecode`
//! `/XObject` `/Image` streams with exact 20-byte `xref` offsets, `trailer`,
//! and `%%EOF`.

use crate::{ExportError, write_file_atomic};
use std::fs;
use std::path::{Path, PathBuf};

/// A single rasterized JPEG page to embed into a multi-page PDF document.
#[derive(Debug, Clone)]
pub struct PdfPageImage {
    /// Physical page width in PDF points (`72 pt = 1 inch`).
    pub width_pt: f32,
    /// Physical page height in PDF points (`72 pt = 1 inch`).
    pub height_pt: f32,
    /// Pre-encoded baseline JPEG bytes (`/Filter /DCTDecode`).
    pub jpeg_bytes: Vec<u8>,
    /// Pixel width of `jpeg_bytes`.
    pub img_w: u32,
    /// Pixel height of `jpeg_bytes`.
    pub img_h: u32,
}

/// Builds a standards-compliant PDF 1.4 binary document from one or more [`PdfPageImage`]s.
///
/// Structure:
/// - Object `1`: `/Catalog` referencing `/Pages 2 0 R`
/// - Object `2`: `/Pages` listing all page objects and `/Count`
/// - Object `3`: `/Info` with `/Title`, `/Creator`, and `/Producer`
/// - Per page `i`:
///   - `4 + 3*i`: `/Page` with `/MediaBox [0 0 w h]`, `/Resources << /XObject << /Im1 ... >> >>`, `/Contents`
///   - `5 + 3*i`: Content stream `q <w> 0 0 <h> 0 0 cm /Im1 Do Q`
///   - `6 + 3*i`: `/XObject` `/Image` (`/ColorSpace /DeviceRGB`, `/BitsPerComponent 8`, `/Filter /DCTDecode`)
/// - Accurate byte-offset `xref` table, `trailer`, `startxref`, and `%%EOF`.
pub fn build_multipage_pdf(pages: &[PdfPageImage], title: &str) -> Result<Vec<u8>, ExportError> {
    if pages.is_empty() {
        return Err(ExportError::Container(
            "cannot build PDF with zero pages".to_owned(),
        ));
    }
    for (idx, page) in pages.iter().enumerate() {
        if !page.width_pt.is_finite()
            || !page.height_pt.is_finite()
            || page.width_pt <= 0.0
            || page.height_pt <= 0.0
        {
            return Err(ExportError::Container(format!(
                "invalid PDF page {idx} dimensions: {}x{} pt",
                page.width_pt, page.height_pt
            )));
        }
        if page.img_w == 0 || page.img_h == 0 || page.jpeg_bytes.is_empty() {
            return Err(ExportError::Container(format!(
                "invalid PDF page {idx} JPEG image ({}x{}, {} bytes)",
                page.img_w,
                page.img_h,
                page.jpeg_bytes.len()
            )));
        }
    }

    let total_jpeg_bytes: usize = pages.iter().map(|p| p.jpeg_bytes.len()).sum();
    let total_objects = 3 + pages.len() * 3;
    let mut out = Vec::with_capacity(total_jpeg_bytes + pages.len() * 512 + 1024);
    // 1-indexed object byte offsets; index 0 is the free head object (0000000000 65535 f).
    let mut offsets: Vec<usize> = vec![0; total_objects + 1];

    // PDF 1.4 header + binary comment marker per PDF 1.4 §3.4.1.
    out.extend_from_slice(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");

    // Object 1: /Catalog
    offsets[1] = out.len();
    out.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

    // Object 2: /Pages
    offsets[2] = out.len();
    let mut kids = String::with_capacity(pages.len() * 8);
    for i in 0..pages.len() {
        if i > 0 {
            kids.push(' ');
        }
        let page_id = 4 + i * 3;
        kids.push_str(&format!("{page_id} 0 R"));
    }
    out.extend_from_slice(
        format!(
            "2 0 obj\n<< /Type /Pages /Kids [ {kids} ] /Count {} >>\nendobj\n",
            pages.len()
        )
        .as_bytes(),
    );

    // Object 3: /Info
    offsets[3] = out.len();
    let escaped_title = escape_pdf_literal_string(title);
    out.extend_from_slice(
        format!(
            "3 0 obj\n<< /Title ({escaped_title}) /Creator (rawr) /Producer (rawr) >>\nendobj\n"
        )
        .as_bytes(),
    );

    // Per-page objects: /Page, content stream, and /XObject /Image.
    for (i, page) in pages.iter().enumerate() {
        let page_id = 4 + i * 3;
        let content_id = page_id + 1;
        let image_id = page_id + 2;

        let w_str = format_pdf_num(page.width_pt);
        let h_str = format_pdf_num(page.height_pt);

        offsets[page_id] = out.len();
        out.extend_from_slice(
            format!(
                "{page_id} 0 obj\n\
<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w_str} {h_str}] \
/Resources << /XObject << /Im1 {image_id} 0 R >> >> \
/Contents {content_id} 0 R >>\n\
endobj\n"
            )
            .as_bytes(),
        );

        let content_stream = format!("q {w_str} 0 0 {h_str} 0 0 cm /Im1 Do Q\n");
        offsets[content_id] = out.len();
        out.extend_from_slice(
            format!(
                "{content_id} 0 obj\n<< /Length {} >>\nstream\n{content_stream}endstream\nendobj\n",
                content_stream.len()
            )
            .as_bytes(),
        );

        offsets[image_id] = out.len();
        out.extend_from_slice(
            format!(
                "{image_id} 0 obj\n\
<< /Type /XObject /Subtype /Image /Width {} /Height {} \
/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {} >>\n\
stream\n",
                page.img_w,
                page.img_h,
                page.jpeg_bytes.len()
            )
            .as_bytes(),
        );
        out.extend_from_slice(&page.jpeg_bytes);
        out.extend_from_slice(b"\nendstream\nendobj\n");
    }

    // Cross-reference table with exact 20-byte entries per PDF 1.4 §3.4.3.
    let xref_offset = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", total_objects + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for &off in &offsets[1..] {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }

    // Trailer, startxref, and %%EOF.
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R /Info 3 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n",
            total_objects + 1
        )
        .as_bytes(),
    );

    Ok(out)
}

/// Builds a multi-page PDF 1.4 document and atomically writes it to `output_path`.
pub fn write_multipage_pdf(
    pages: &[PdfPageImage],
    title: &str,
    output_path: &Path,
) -> Result<(), ExportError> {
    write_multipage_pdf_checked(pages, title, output_path, &[])
}

/// Like [`write_multipage_pdf`], refusing to overwrite any original source media path listed
/// in `protected_sources`.
pub fn write_multipage_pdf_checked(
    pages: &[PdfPageImage],
    title: &str,
    output_path: &Path,
    protected_sources: &[PathBuf],
) -> Result<(), ExportError> {
    if protected_sources
        .iter()
        .any(|src| crate::paths_refer_to_same_file(src, output_path))
    {
        return Err(ExportError::WouldOverwriteSource(output_path.to_path_buf()));
    }
    let bytes = build_multipage_pdf(pages, title)?;
    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    write_file_atomic(output_path, &bytes)
}

fn format_pdf_num(v: f32) -> String {
    let rounded = (v * 100.0).round() / 100.0;
    if (rounded - rounded.round()).abs() < 1e-4 {
        format!("{}", rounded.round() as i64)
    } else {
        let s = format!("{rounded:.2}");
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

fn escape_pdf_literal_string(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '(' => out.push_str("\\("),
            ')' => out.push_str("\\)"),
            '\r' | '\n' => out.push(' '),
            c if c.is_ascii() && (c as u32) >= 0x20 => out.push(c),
            _ => out.push('?'),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::ExtendedColorType;
    use image::codecs::jpeg::JpegEncoder;

    fn sample_jpeg(w: u32, h: u32, r: u8, g: u8, b: u8) -> Vec<u8> {
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for _ in 0..(w * h) {
            rgb.extend_from_slice(&[r, g, b]);
        }
        let mut out = Vec::new();
        let mut enc = JpegEncoder::new_with_quality(&mut out, 85);
        enc.encode(&rgb, w, h, ExtendedColorType::Rgb8).unwrap();
        out
    }

    #[test]
    fn multipage_pdf_has_valid_header_objects_dctdecode_exact_xref_and_eof() {
        let pages = vec![
            PdfPageImage {
                width_pt: 612.0,
                height_pt: 792.0,
                jpeg_bytes: sample_jpeg(32, 24, 220, 60, 40),
                img_w: 32,
                img_h: 24,
            },
            PdfPageImage {
                width_pt: 792.0,
                height_pt: 612.0,
                jpeg_bytes: sample_jpeg(48, 32, 40, 180, 90),
                img_w: 48,
                img_h: 32,
            },
            PdfPageImage {
                width_pt: 595.28,
                height_pt: 841.89,
                jpeg_bytes: sample_jpeg(24, 36, 50, 90, 230),
                img_w: 24,
                img_h: 36,
            },
        ];

        let pdf = build_multipage_pdf(&pages, "Photo Book (2026) \\ Test")
            .expect("multi-page PDF builds");

        assert!(pdf.starts_with(b"%PDF-1.4\n"));
        assert!(pdf.ends_with(b"%%EOF\n"));

        let text = String::from_utf8_lossy(&pdf);
        assert!(text.contains("/Type /Catalog /Pages 2 0 R"));
        assert!(text.contains("/Type /Pages /Kids [ 4 0 R 7 0 R 10 0 R ] /Count 3"));
        assert!(text.contains("/Title (Photo Book \\(2026\\) \\\\ Test)"));
        assert!(text.contains("/Filter /DCTDecode"));
        assert!(text.contains("/ColorSpace /DeviceRGB"));
        assert!(text.contains("/BitsPerComponent 8"));
        assert!(text.contains("q 612 0 0 792 0 0 cm /Im1 Do Q"));
        assert!(text.contains("q 792 0 0 612 0 0 cm /Im1 Do Q"));
        assert!(text.contains("q 595.28 0 0 841.89 0 0 cm /Im1 Do Q"));

        // Parse startxref and validate every xref byte offset against the actual binary!
        let startxref_marker = b"startxref\n";
        let startxref_pos = pdf
            .windows(startxref_marker.len())
            .rposition(|w| w == startxref_marker)
            .expect("startxref must exist");
        let after_startxref = &pdf[startxref_pos + startxref_marker.len()..];
        let nl = after_startxref
            .iter()
            .position(|&b| b == b'\n')
            .expect("newline after startxref");
        let xref_offset: usize = std::str::from_utf8(&after_startxref[..nl])
            .unwrap()
            .parse()
            .expect("valid startxref integer");

        assert!(pdf[xref_offset..].starts_with(b"xref\n0 13\n"));
        let entries_start = xref_offset + b"xref\n0 13\n".len();
        // Entry 0: free object
        assert_eq!(
            &pdf[entries_start..entries_start + 20],
            b"0000000000 65535 f \n"
        );

        // Entries 1..=12 must each be 20 bytes and point to exact "<id> 0 obj\n".
        for obj_id in 1..=12usize {
            let entry_slice = &pdf[entries_start + obj_id * 20..entries_start + (obj_id + 1) * 20];
            assert_eq!(entry_slice.len(), 20);
            let entry_str = std::str::from_utf8(entry_slice).unwrap();
            assert!(entry_str.ends_with(" 00000 n \n"));
            let obj_offset: usize = entry_str[..10].parse().unwrap();
            let expected_header = format!("{obj_id} 0 obj\n");
            assert!(
                pdf[obj_offset..].starts_with(expected_header.as_bytes()),
                "xref offset {obj_offset} for object {obj_id} did not start with `{expected_header}`"
            );
        }
    }

    #[test]
    fn write_multipage_pdf_persists_valid_file_to_disk() {
        let pages = vec![PdfPageImage {
            width_pt: 612.0,
            height_pt: 792.0,
            jpeg_bytes: sample_jpeg(16, 16, 128, 128, 128),
            img_w: 16,
            img_h: 16,
        }];
        let out_path =
            std::env::temp_dir().join(format!("rawr_pdf_test_{}.pdf", std::process::id()));
        write_multipage_pdf(&pages, "Single Page Print", &out_path).expect("PDF writes cleanly");
        let on_disk = fs::read(&out_path).expect("PDF readable");
        let _ = fs::remove_file(&out_path);
        assert_eq!(
            on_disk,
            build_multipage_pdf(&pages, "Single Page Print").unwrap()
        );
    }

    #[test]
    fn multipage_pdf_rejects_empty_pages_and_invalid_inputs() {
        assert!(build_multipage_pdf(&[], "Empty").is_err());
        assert!(
            build_multipage_pdf(
                &[PdfPageImage {
                    width_pt: 0.0,
                    height_pt: 792.0,
                    jpeg_bytes: vec![0xFF, 0xD8, 0xFF, 0xD9],
                    img_w: 10,
                    img_h: 10,
                }],
                "Bad Width"
            )
            .is_err()
        );
        assert!(
            build_multipage_pdf(
                &[PdfPageImage {
                    width_pt: 612.0,
                    height_pt: 792.0,
                    jpeg_bytes: Vec::new(),
                    img_w: 10,
                    img_h: 10,
                }],
                "Empty JPEG"
            )
            .is_err()
        );
    }
}
