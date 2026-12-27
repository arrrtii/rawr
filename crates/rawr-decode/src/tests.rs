use crate::exif_meta::{format_camera_model, format_shutter_speed};
use crate::raw_backend::{
    convert_linear_raw_to_rgba_f16, extract_mosaic_crop_samples, validate_raw_crop_bounds,
};
use crate::{
    DecodeError, DecodedPixels, QuickExif, RawDecoder, StandardImageBackend,
    dms_to_decimal_degrees, extract_quick_exif, generate_synthetic_bayer_raw, is_supported_media,
    is_supported_photo, is_video_file, normalize_exif_date, parse_exif_datetime_to_unix,
};
use rawler::rawimage::RawImageData;
use rawr_color::SRGB_TO_REC2020;
use rawr_core::Orientation;
use std::path::Path;

#[test]
fn recognizes_modern_mirrorless_and_dslr_extensions() {
    for ext in [
        "CR3", "ARW", "NEF", "RAF", "ORF", "RW2", "DNG", "CR2", "PEF", "3FR", "IIQ", "SRW", "X3F",
        "jpg", "tiff",
    ] {
        let p = Path::new("photo").with_extension(ext);
        assert!(is_supported_photo(&p), "expected {ext} to be supported");
    }
    assert!(!is_supported_photo(Path::new("notes.txt")));
}

#[test]
fn generates_valid_14bit_synthetic_bayer_raw() {
    let img = generate_synthetic_bayer_raw(640, 426);
    assert_eq!(img.width, 640);
    assert_eq!(img.height, 426);
    assert_eq!(img.metadata.bit_depth, 14);
    match img.pixels {
        DecodedPixels::RawMosaic {
            samples,
            black_level,
            white_level,
            ..
        } => {
            assert_eq!(samples.len(), 640 * 426);
            let min_v = *samples.iter().min().unwrap();
            let max_v = *samples.iter().max().unwrap();
            assert!(min_v >= black_level[0] as u16);
            assert!(max_v <= white_level[0] as u16);
            assert!(max_v > 10000, "HDR sun should reach near 14-bit ceiling");
        }
        _ => panic!("expected RawMosaic"),
    }
}

#[test]
fn quick_exif_date_normalization_and_camera_model_formatting() {
    assert_eq!(
        normalize_exif_date("2025:08:14 19:42:10").as_deref(),
        Some("2025-08-14")
    );
    assert_eq!(
        normalize_exif_date("\"2025-08-14T19:42:10Z\"").as_deref(),
        Some("2025-08-14")
    );
    assert_eq!(
        normalize_exif_date("2025/08/14").as_deref(),
        Some("2025-08-14")
    );
    assert_eq!(normalize_exif_date("0000:00:00 00:00:00"), None);
    assert_eq!(normalize_exif_date("not-a-date"), None);
    assert_eq!(normalize_exif_date("2025:13:01 00:00:00"), None);

    assert_eq!(
        format_camera_model(Some("Sony"), Some("ILCE-7RM5")).as_deref(),
        Some("Sony ILCE-7RM5")
    );
    assert_eq!(
        format_camera_model(Some("Nikon"), Some("Z 8")).as_deref(),
        Some("Nikon Z 8")
    );
    assert_eq!(
        format_camera_model(Some("Canon"), Some("Canon EOS R5")).as_deref(),
        Some("Canon EOS R5")
    );
    assert_eq!(
        format_camera_model(Some("NIKON CORPORATION"), Some("NIKON Z 8")).as_deref(),
        Some("NIKON Z 8")
    );
    assert_eq!(format_shutter_speed(1, 500).as_deref(), Some("1/500s"));
    assert_eq!(format_shutter_speed(3, 2).as_deref(), Some("1.5s"));
    assert_eq!(format_shutter_speed(0, 100), None);
}

#[test]
fn extract_quick_exif_non_exif_png_returns_graceful_empty() {
    let png_path =
        std::env::temp_dir().join(format!("rawr_decode_no_exif_{}.png", std::process::id()));
    let img = image::RgbImage::from_pixel(4, 4, image::Rgb([128, 64, 32]));
    img.save(&png_path).unwrap();

    let exif = extract_quick_exif(&png_path);
    assert_eq!(exif, QuickExif::default());

    let _ = std::fs::remove_file(&png_path);
}

#[test]
fn video_and_supported_media_extensions() {
    for ext in ["mp4", "MOV", "m4v", "avi", "MKV"] {
        let p = Path::new("clip").with_extension(ext);
        assert!(is_video_file(&p), "expected {ext} to be a video file");
        assert!(
            is_supported_media(&p),
            "expected {ext} to be supported media"
        );
        assert!(
            !is_supported_photo(&p),
            "expected {ext} NOT to be a supported photo"
        );
    }

    let raw = Path::new("shot.ARW");
    assert!(!is_video_file(raw));
    assert!(is_supported_photo(raw));
    assert!(is_supported_media(raw));

    let jpg = Path::new("shot.jpg");
    assert!(!is_video_file(jpg));
    assert!(is_supported_photo(jpg));
    assert!(is_supported_media(jpg));

    let txt = Path::new("readme.txt");
    assert!(!is_video_file(txt));
    assert!(!is_supported_photo(txt));
    assert!(!is_supported_media(txt));
}

#[test]
fn dms_gps_decimal_conversion() {
    // San Francisco: 37° 46' 29.64" N, 122° 25' 9.84" W
    let sf_lat = dms_to_decimal_degrees(37.0, 46.0, 29.64, Some("N"), 90.0).unwrap();
    let sf_lon = dms_to_decimal_degrees(122.0, 25.0, 9.84, Some("W"), 180.0).unwrap();
    assert!((sf_lat - 37.7749).abs() < 1e-4);
    assert!((sf_lon - (-122.4194)).abs() < 1e-4);

    // Sydney: 33° 52' 07.68" S, 151° 12' 33.48" E
    let syd_lat = dms_to_decimal_degrees(33.0, 52.0, 7.68, Some("S"), 90.0).unwrap();
    let syd_lon = dms_to_decimal_degrees(151.0, 12.0, 33.48, Some("E"), 180.0).unwrap();
    assert!((syd_lat - (-33.8688)).abs() < 1e-4);
    assert!((syd_lon - 151.2093).abs() < 1e-4);

    // Out-of-range / invalid values are rejected cleanly.
    assert_eq!(
        dms_to_decimal_degrees(95.0, 0.0, 0.0, Some("N"), 90.0),
        None
    );
    assert_eq!(
        dms_to_decimal_degrees(185.0, 0.0, 0.0, Some("E"), 180.0),
        None
    );
    assert_eq!(
        dms_to_decimal_degrees(-10.0, 0.0, 0.0, Some("N"), 90.0),
        None
    );
    assert_eq!(
        dms_to_decimal_degrees(f64::NAN, 0.0, 0.0, Some("N"), 90.0),
        None
    );
}

#[test]
fn exif_datetime_to_unix_timestamp() {
    // Epoch
    assert_eq!(parse_exif_datetime_to_unix("1970:01:01 00:00:00"), Some(0));
    // Y2K
    assert_eq!(
        parse_exif_datetime_to_unix("2000:01:01 00:00:00"),
        Some(946_684_800)
    );
    // Leap day 2024-02-29 12:30:45
    assert_eq!(
        parse_exif_datetime_to_unix("2024:02:29 12:30:45"),
        Some(1_709_164_800 + 12 * 3600 + 30 * 60 + 45)
    );
    // ISO format with quotes & trailing Z
    assert_eq!(
        parse_exif_datetime_to_unix("\"2025-08-14T19:42:10Z\""),
        Some(1_755_200_530)
    );
    // Invalid dates & times rejected
    assert_eq!(parse_exif_datetime_to_unix("2023:02:29 00:00:00"), None); // not a leap year
    assert_eq!(parse_exif_datetime_to_unix("0000:00:00 00:00:00"), None);
    assert_eq!(parse_exif_datetime_to_unix("2025:08:14 25:00:00"), None);
    assert_eq!(parse_exif_datetime_to_unix("2025:08:14"), None);
}

#[test]
fn raw_decode_handles_empty_levels_and_rejects_truncated_buffers_without_panicking() {
    // 1. Empty black/white level slices on linear RAW must fall back cleanly (0.0 / 65535.0) without panicking.
    let src_ok = vec![32768.0f32; 4 * 4 * 3];
    let rgba = convert_linear_raw_to_rgba_f16(
        "test",
        &src_ok,
        4,
        4,
        3,
        0,
        0,
        4,
        4,
        &[],
        &[],
        [1.0, 1.0, 1.0, 1.0],
        SRGB_TO_REC2020,
    )
    .expect("empty black/white levels should succeed with safe defaults");
    assert_eq!(rgba.len(), 4 * 4 * 4);

    // 2. Truncated linear RAW buffer returns Err instead of panicking.
    let src_short = vec![100.0f32; 10];
    assert!(matches!(
        convert_linear_raw_to_rgba_f16(
            "test",
            &src_short,
            4,
            4,
            3,
            0,
            0,
            4,
            4,
            &[],
            &[],
            [1.0, 1.0, 1.0, 1.0],
            SRGB_TO_REC2020,
        ),
        Err(DecodeError::RawDecode { .. })
    ));

    // 3. Zero crop dimensions or overflowing offsets return Err.
    assert!(matches!(
        validate_raw_crop_bounds("test", 4, 4, 0, 0, 0, 4, 1, 16),
        Err(DecodeError::RawDecode { .. })
    ));
    assert!(matches!(
        validate_raw_crop_bounds("test", usize::MAX, 4, 0, 1, 4, 4, 1, 16),
        Err(DecodeError::RawDecode { .. })
    ));

    // 4. Truncated mosaic RAW buffer (both integer and float) returns Err instead of panicking.
    let truncated_int = RawImageData::Integer(vec![0u16; 10]);
    assert!(matches!(
        extract_mosaic_crop_samples("test", &truncated_int, 8, 8, 0, 0, 8, 8, [65535.0; 4]),
        Err(DecodeError::RawDecode { .. })
    ));
    let truncated_float = RawImageData::Float(vec![0.0f32; 10]);
    assert!(matches!(
        extract_mosaic_crop_samples("test", &truncated_float, 8, 8, 0, 0, 8, 8, [1.0; 4]),
        Err(DecodeError::RawDecode { .. })
    ));
}

#[test]
fn standard_image_backend_reads_portrait_exif_orientation() {
    use std::io::Cursor;

    // Encode a tiny 2x2 JPEG into memory, then inject a minimal APP1 Exif segment with Orientation = 6 (Rotate90Cw).
    let img = image::RgbImage::from_pixel(2, 2, image::Rgb([200, 100, 50]));
    let mut jpeg_buf = Cursor::new(Vec::new());
    img.write_to(&mut jpeg_buf, image::ImageFormat::Jpeg)
        .expect("encode tiny JPEG");
    let jpeg_raw = jpeg_buf.into_inner();
    assert_eq!(&jpeg_raw[0..2], &[0xFF, 0xD8]);

    // Minimal little-endian TIFF IFD0 containing a single Orientation (0x0112) SHORT = 6 tag.
    let mut tiff = Vec::new();
    tiff.extend_from_slice(b"Exif\0\0");
    tiff.extend_from_slice(b"II"); // little-endian
    tiff.extend_from_slice(&42u16.to_le_bytes());
    tiff.extend_from_slice(&8u32.to_le_bytes()); // IFD0 offset
    tiff.extend_from_slice(&1u16.to_le_bytes()); // 1 IFD entry
    tiff.extend_from_slice(&0x0112u16.to_le_bytes()); // Tag: Orientation
    tiff.extend_from_slice(&3u16.to_le_bytes()); // Type: SHORT
    tiff.extend_from_slice(&1u32.to_le_bytes()); // Count: 1
    tiff.extend_from_slice(&6u16.to_le_bytes()); // Value: 6 (Rotate90Cw)
    tiff.extend_from_slice(&0u16.to_le_bytes()); // padding
    tiff.extend_from_slice(&0u32.to_le_bytes()); // Next IFD offset = 0

    let mut with_exif = Vec::with_capacity(jpeg_raw.len() + tiff.len() + 4);
    with_exif.extend_from_slice(&jpeg_raw[0..2]); // SOI
    with_exif.extend_from_slice(&[0xFF, 0xE1]); // APP1
    let app1_len = (tiff.len() + 2) as u16;
    with_exif.extend_from_slice(&app1_len.to_be_bytes());
    with_exif.extend_from_slice(&tiff);
    with_exif.extend_from_slice(&jpeg_raw[2..]);

    let tmp_path = std::env::temp_dir().join(format!(
        "rawr_decode_portrait_exif_{}.jpg",
        std::process::id()
    ));
    std::fs::write(&tmp_path, &with_exif).unwrap();

    let decoded = StandardImageBackend
        .decode(&tmp_path)
        .expect("should decode EXIF JPEG");
    let _ = std::fs::remove_file(&tmp_path);

    assert_eq!(decoded.metadata.orientation, Orientation::Rotate90Cw);
}

#[test]
fn standard_image_backend_rejects_oversized_png_header_before_decode() {
    fn crc32_ieee(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    // Minimal PNG header claiming 20,000 x 20,000 (400 MP > MAX_DECODE_PIXELS) with no pixel payload.
    let mut png = Vec::new();
    png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    let mut ihdr = Vec::with_capacity(17);
    ihdr.extend_from_slice(b"IHDR");
    ihdr.extend_from_slice(&20_000u32.to_be_bytes());
    ihdr.extend_from_slice(&20_000u32.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(2); // color type RGB
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    png.extend_from_slice(&13u32.to_be_bytes());
    png.extend_from_slice(&ihdr);
    png.extend_from_slice(&crc32_ieee(&ihdr).to_be_bytes());
    // Include an empty IDAT chunk so PNG header parsing reaches dimensions without pixel data.
    png.extend_from_slice(&0u32.to_be_bytes());
    png.extend_from_slice(b"IDAT");
    png.extend_from_slice(&crc32_ieee(b"IDAT").to_be_bytes());

    let tmp_path = std::env::temp_dir().join(format!(
        "rawr_decode_oversized_png_header_{}.png",
        std::process::id()
    ));
    std::fs::write(&tmp_path, &png).unwrap();

    let err = StandardImageBackend
        .decode(&tmp_path)
        .expect_err("oversized 400 MP PNG header must be rejected pre-decode");
    let _ = std::fs::remove_file(&tmp_path);

    match err {
        DecodeError::RawDecode { message, .. } => {
            assert!(
                message.contains("exceed maximum supported"),
                "unexpected error message: {message}"
            );
        }
        other => panic!("expected DecodeError::RawDecode for oversized PNG, got {other:?}"),
    }
}
