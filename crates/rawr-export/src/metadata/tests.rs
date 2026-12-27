use super::*;

#[derive(Debug)]
struct ParsedIfdEntry {
    tag: u16,
    field_type: u16,
    count: u32,
    value_or_offset: u32,
    raw_value_bytes: [u8; 4],
}

fn parse_ifd(buf: &[u8], endian: TiffEndian, offset: usize) -> (Vec<ParsedIfdEntry>, u32) {
    let count = endian.read_u16(buf, offset).unwrap() as usize;
    let mut entries = Vec::with_capacity(count);
    for i in 0..count {
        let pos = offset + 2 + i * 12;
        let tag = endian.read_u16(buf, pos).unwrap();
        let field_type = endian.read_u16(buf, pos + 2).unwrap();
        let val_count = endian.read_u32(buf, pos + 4).unwrap();
        let value_or_offset = endian.read_u32(buf, pos + 8).unwrap();
        let raw_value_bytes: [u8; 4] = buf[pos + 8..pos + 12].try_into().unwrap();
        entries.push(ParsedIfdEntry {
            tag,
            field_type,
            count: val_count,
            value_or_offset,
            raw_value_bytes,
        });
    }
    let next_ifd = endian.read_u32(buf, offset + 2 + count * 12).unwrap();
    (entries, next_ifd)
}

fn read_ascii(buf: &[u8], entry: &ParsedIfdEntry) -> String {
    assert_eq!(entry.field_type, TIFF_TYPE_ASCII);
    let len = entry.count as usize;
    let bytes = if len <= 4 {
        &entry.raw_value_bytes[..len]
    } else {
        let off = entry.value_or_offset as usize;
        assert_eq!(off % 2, 0, "TIFF ASCII offset must be word-aligned");
        &buf[off..off + len]
    };
    assert_eq!(bytes.last(), Some(&0), "TIFF ASCII must be NUL-terminated");
    String::from_utf8(bytes[..len - 1].to_vec()).unwrap()
}

fn read_rational(buf: &[u8], endian: TiffEndian, entry: &ParsedIfdEntry) -> (u32, u32) {
    assert_eq!(entry.field_type, TIFF_TYPE_RATIONAL);
    assert_eq!(entry.count, 1);
    let off = entry.value_or_offset as usize;
    assert_eq!(off % 2, 0, "TIFF RATIONAL offset must be word-aligned");
    let num = endian.read_u32(buf, off).unwrap();
    let den = endian.read_u32(buf, off + 4).unwrap();
    (num, den)
}

fn read_short(endian: TiffEndian, entry: &ParsedIfdEntry) -> u16 {
    assert_eq!(entry.field_type, TIFF_TYPE_SHORT);
    assert_eq!(entry.count, 1);
    endian.read_u16(&entry.raw_value_bytes, 0).unwrap()
}

#[test]
fn synthesized_exif_tiff_is_valid_sorted_and_roundtrips_all_tags() {
    let meta = ExportSourceMetadata {
        make: Some("SONY".to_owned()),
        model: Some("ILCE-7RM5".to_owned()),
        lens: Some("FE 35mm F1.4 GM".to_owned()),
        iso: Some(800),
        aperture: Some(2.8),
        focal_length_mm: Some(35.0),
        shutter_speed: Some("1/500s".to_owned()),
        capture_date: Some("2026-07-19".to_owned()),
        title: Some("Alpine Ridge".to_owned()),
        caption: Some("Golden hour over the ridge".to_owned()),
        keywords: vec!["landscape".to_owned(), "mountains".to_owned()],
        rating: 5,
        source_exif_raw: None,
    };

    let tiff = build_exif_payload(&meta, false).expect("EXIF TIFF should be synthesized");
    assert_eq!(&tiff[0..4], b"II\x2A\x00");
    let ifd0_offset = u32::from_le_bytes(tiff[4..8].try_into().unwrap()) as usize;
    assert_eq!(ifd0_offset, 8);

    let (ifd0, ifd0_next) = parse_ifd(&tiff, TiffEndian::Little, ifd0_offset);
    assert_eq!(ifd0_next, 0);
    // Verify tags are strictly sorted in ascending order.
    assert!(ifd0.windows(2).all(|w| w[0].tag < w[1].tag));

    fn find(entries: &[ParsedIfdEntry], tag: u16) -> &ParsedIfdEntry {
        entries.iter().find(|e| e.tag == tag).unwrap()
    }

    assert_eq!(
        read_ascii(&tiff, find(&ifd0, TAG_IMAGE_DESCRIPTION)),
        "Golden hour over the ridge"
    );
    assert_eq!(read_ascii(&tiff, find(&ifd0, TAG_MAKE)), "SONY");
    assert_eq!(read_ascii(&tiff, find(&ifd0, TAG_MODEL)), "ILCE-7RM5");
    assert_eq!(read_ascii(&tiff, find(&ifd0, TAG_SOFTWARE)), "rawr");
    assert_eq!(
        read_ascii(&tiff, find(&ifd0, TAG_DATE_TIME)),
        "2026:07:19 12:00:00"
    );

    let exif_ifd_offset = find(&ifd0, TAG_EXIF_IFD_POINTER).value_or_offset as usize;
    assert_eq!(
        exif_ifd_offset % 2,
        0,
        "ExifIFD offset must be word-aligned"
    );

    let (exif_ifd, exif_next) = parse_ifd(&tiff, TiffEndian::Little, exif_ifd_offset);
    assert_eq!(exif_next, 0);
    assert!(exif_ifd.windows(2).all(|w| w[0].tag < w[1].tag));

    assert_eq!(
        read_rational(
            &tiff,
            TiffEndian::Little,
            find(&exif_ifd, TAG_EXPOSURE_TIME)
        ),
        (1, 500)
    );
    let (f_num, f_den) = read_rational(&tiff, TiffEndian::Little, find(&exif_ifd, TAG_F_NUMBER));
    assert!(((f_num as f64 / f_den as f64) - 2.8).abs() < 1e-4);
    assert_eq!(
        read_short(TiffEndian::Little, find(&exif_ifd, TAG_ISO_SPEED_RATINGS)),
        800
    );
    assert_eq!(
        read_ascii(&tiff, find(&exif_ifd, TAG_DATE_TIME_ORIGINAL)),
        "2026:07:19 12:00:00"
    );
    let (fl_num, fl_den) =
        read_rational(&tiff, TiffEndian::Little, find(&exif_ifd, TAG_FOCAL_LENGTH));
    assert!(((fl_num as f64 / fl_den as f64) - 35.0).abs() < 1e-4);
    assert_eq!(
        read_ascii(&tiff, find(&exif_ifd, TAG_LENS_MODEL)),
        "FE 35mm F1.4 GM"
    );
}

#[test]
fn shutter_speed_decimal_and_empty_metadata_behavior() {
    assert_eq!(parse_shutter_speed_rational("1/500s"), Some((1, 500)));
    assert_eq!(parse_shutter_speed_rational("1.5s"), Some((3, 2)));
    assert_eq!(parse_shutter_speed_rational("0.25 sec"), Some((1, 4)));
    assert_eq!(parse_shutter_speed_rational("2\""), Some((2, 1)));
    assert_eq!(parse_shutter_speed_rational("0s"), None);
    assert_eq!(parse_shutter_speed_rational("invalid"), None);

    // Default empty metadata synthesizes neither EXIF nor XMP.
    let empty = ExportSourceMetadata::default();
    assert!(build_exif_payload(&empty, false).is_none());
    assert!(build_xmp_packet(&empty).is_none());
}

/// Helper to build a synthetic TIFF containing Make, Model, and a GPSInfoIFDPointer (0x8825)
/// pointing to a real GPS IFD with latitude/longitude tags.
fn build_tiff_with_gps(big_endian: bool) -> Vec<u8> {
    let endian = if big_endian {
        TiffEndian::Big
    } else {
        TiffEndian::Little
    };
    let mut buf = vec![0u8; 256];
    if big_endian {
        buf[0..4].copy_from_slice(b"MM\x00\x2A");
    } else {
        buf[0..4].copy_from_slice(b"II\x2A\x00");
    }
    // IFD0 at offset 8 with 3 entries: Make (0x010F), Model (0x0110), GPSInfoIFDPointer (0x8825)
    endian.write_u32(&mut buf, 4, 8);
    endian.write_u16(&mut buf, 8, 3);

    // Out-of-line strings at offset 64 and 80; GPS IFD at offset 128.
    let make_bytes = b"Canon\0";
    let model_bytes = b"EOS R5\0";
    buf[64..64 + make_bytes.len()].copy_from_slice(make_bytes);
    buf[80..80 + model_bytes.len()].copy_from_slice(model_bytes);

    // Entry 0: Make
    endian.write_u16(&mut buf, 10, TAG_MAKE);
    endian.write_u16(&mut buf, 12, TIFF_TYPE_ASCII);
    endian.write_u32(&mut buf, 14, make_bytes.len() as u32);
    endian.write_u32(&mut buf, 18, 64);

    // Entry 1: Model
    endian.write_u16(&mut buf, 22, TAG_MODEL);
    endian.write_u16(&mut buf, 24, TIFF_TYPE_ASCII);
    endian.write_u32(&mut buf, 26, model_bytes.len() as u32);
    endian.write_u32(&mut buf, 30, 80);

    // Entry 2: GPSInfoIFDPointer -> 128
    endian.write_u16(&mut buf, 34, TAG_GPS_INFO_IFD_POINTER);
    endian.write_u16(&mut buf, 36, TIFF_TYPE_LONG);
    endian.write_u32(&mut buf, 38, 1);
    endian.write_u32(&mut buf, 42, 128);

    // IFD0 next_ifd = 0 at offset 46..50
    endian.write_u32(&mut buf, 46, 0);

    // GPS IFD at offset 128: 1 entry (GPSLatitudeRef 0x0001 = "N\0")
    endian.write_u16(&mut buf, 128, 1);
    endian.write_u16(&mut buf, 130, 0x0001);
    endian.write_u16(&mut buf, 132, TIFF_TYPE_ASCII);
    endian.write_u32(&mut buf, 134, 2);
    buf[138..140].copy_from_slice(b"N\0");
    endian.write_u32(&mut buf, 142, 0);

    buf
}

#[test]
fn strip_gps_removes_0x8825_while_preserving_make_and_model_both_endiannesses() {
    for big_endian in [false, true] {
        let endian = if big_endian {
            TiffEndian::Big
        } else {
            TiffEndian::Little
        };
        let raw = build_tiff_with_gps(big_endian);
        let meta = ExportSourceMetadata {
            source_exif_raw: Some(raw.clone()),
            ..Default::default()
        };

        // KeepAll preserves GPS pointer verbatim.
        let kept = build_exif_payload(&meta, false).unwrap();
        assert_eq!(kept, raw);
        let (kept_ifd0, _) = parse_ifd(&kept, endian, 8);
        assert!(kept_ifd0.iter().any(|e| e.tag == TAG_GPS_INFO_IFD_POINTER));

        // StripGps drops 0x8825 cleanly while preserving Make and Model offsets.
        let stripped = build_exif_payload(&meta, true).unwrap();
        let (stripped_ifd0, next_ifd) = parse_ifd(&stripped, endian, 8);
        assert_eq!(next_ifd, 0);
        assert_eq!(stripped_ifd0.len(), 2);
        assert!(
            !stripped_ifd0
                .iter()
                .any(|e| e.tag == TAG_GPS_INFO_IFD_POINTER)
        );

        let make_entry = stripped_ifd0.iter().find(|e| e.tag == TAG_MAKE).unwrap();
        let model_entry = stripped_ifd0.iter().find(|e| e.tag == TAG_MODEL).unwrap();
        assert_eq!(read_ascii(&stripped, make_entry), "Canon");
        assert_eq!(read_ascii(&stripped, model_entry), "EOS R5");
    }
}

#[test]
fn build_xmp_packet_escapes_xml_and_includes_fields() {
    let meta = ExportSourceMetadata {
        lens: Some("RF 24-70mm f/2.8L <USM>".to_owned()),
        title: Some("Dawn & Dusk".to_owned()),
        caption: Some("Shot with \"rawr\" engine".to_owned()),
        keywords: vec!["nature".to_owned(), "a & b".to_owned()],
        rating: 4,
        ..Default::default()
    };

    let xmp_bytes = build_xmp_packet(&meta).expect("XMP should be generated");
    let xmp = String::from_utf8(xmp_bytes).unwrap();
    assert!(xmp.starts_with("<?xpacket begin=\"\u{feff}\""));
    assert!(xmp.ends_with("<?xpacket end=\"w\"?>"));
    assert!(xmp.contains("xmp:CreatorTool=\"rawr\""));
    assert!(xmp.contains("xmp:Rating=\"4\""));
    assert!(xmp.contains("aux:Lens=\"RF 24-70mm f/2.8L &lt;USM&gt;\""));
    assert!(xmp.contains("<rdf:li xml:lang=\"x-default\">Dawn &amp; Dusk</rdf:li>"));
    assert!(
        xmp.contains("<rdf:li xml:lang=\"x-default\">Shot with &quot;rawr&quot; engine</rdf:li>")
    );
    assert!(xmp.contains("<rdf:Bag>"));
    assert!(xmp.contains("<rdf:li>nature</rdf:li>"));
    assert!(xmp.contains("<rdf:li>a &amp; b</rdf:li>"));
}

#[test]
fn extract_source_exif_bytes_rejects_oversized_png_exif_chunk_without_reading() {
    // Minimal PNG header + eXIf chunk header claiming > 8 MiB payload (no data follows).
    let mut png = Vec::new();
    png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    let oversized_len = (MAX_EXIF_EXTRACT_BYTES as u32) + 16;
    png.extend_from_slice(&oversized_len.to_be_bytes());
    png.extend_from_slice(b"eXIf");

    let tmp = std::env::temp_dir().join(format!(
        "rawr_export_oversized_exif_{}.png",
        std::process::id()
    ));
    std::fs::write(&tmp, &png).unwrap();
    let res = extract_source_exif_bytes(&tmp);
    let _ = std::fs::remove_file(&tmp);
    assert!(res.is_none());
}

#[test]
fn extract_source_exif_bytes_rejects_malformed_jpeg_without_marker_prefix() {
    // Valid SOI (FF D8) followed by non-marker garbage, even if an APP1 Exif header appears later.
    let mut malformed = vec![0xFF, 0xD8, 0x00, 0x11, 0x22, 0x33];
    malformed.extend_from_slice(&[0xFF, 0xE1, 0x00, 0x10]);
    malformed.extend_from_slice(b"Exif\0\0II*\0\x08\0\0\0");

    let tmp = std::env::temp_dir().join(format!(
        "rawr_export_malformed_jpeg_{}.jpg",
        std::process::id()
    ));
    std::fs::write(&tmp, &malformed).unwrap();
    let res = extract_source_exif_bytes(&tmp);
    let _ = std::fs::remove_file(&tmp);
    assert!(res.is_none());
}
