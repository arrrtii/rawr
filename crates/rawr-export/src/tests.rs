use super::*;
use crate::containers::{JPEG_XMP_APP1_PREFIX, PNG_ITXT_CHUNK_TYPE, PNG_XMP_KEYWORD};
use image::ImageDecoder;
use img_parts::jpeg::markers as jpeg_markers;
use img_parts::webp::CHUNK_XMP as WEBP_CHUNK_XMP;
use img_parts::{ImageEXIF, ImageICC};
use std::io::Cursor;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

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
        TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed)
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
    let mut decoder = image::codecs::tiff::TiffDecoder::new(Cursor::new(bytes.as_slice())).unwrap();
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
        render_filename_template_with_date("{date}_{orig}_{seq}", "DSC_0099.ARW", 12, "2026-12-25"),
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
    let mut decoder = image::codecs::tiff::TiffDecoder::new(Cursor::new(bytes.as_slice())).unwrap();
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
        if seg.marker() == jpeg_markers::APP1 && seg.contents().starts_with(JPEG_XMP_APP1_PREFIX) {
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
        b'c', b'o', b'l', b'r', b'n', b'c', b'l', b'x', 0x00, 0x09, 0x00, 0x10, 0x00, 0x09, 0x80,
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
    let avif_path =
        export_rendered_image_with_metadata(&buf, "RAW_001.ARW", 1, &avif_settings, Some(&meta))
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
    let mut decoder = image::codecs::tiff::TiffDecoder::new(Cursor::new(bytes.as_slice())).unwrap();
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
        self, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant, SerializeTuple,
        SerializeTupleStruct, SerializeTupleVariant,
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
        fn deserialize_tuple<V: Visitor<'de>>(self, _len: usize, v: V) -> Result<V::Value, Error> {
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
        fn next_value_seed<V: DeserializeSeed<'de>>(&mut self, seed: V) -> Result<V::Value, Error> {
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
        fn newtype_variant_seed<T: DeserializeSeed<'de>>(self, seed: T) -> Result<T::Value, Error> {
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

#[test]
fn export_to_path_refuses_to_overwrite_source_media() {
    let dir =
        std::env::temp_dir().join(format!("rawr_export_protect_source_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let source_jpg = dir.join("DSC0001.jpg");
    fs::write(&source_jpg, b"ORIGINAL-JPEG-BYTES").unwrap();

    let buf = RenderedImageBuffer {
        width: 4,
        height: 4,
        rgba16_srgb: vec![32768u16; 4 * 4 * 4],
    };
    let settings = ExportSettings {
        format: ExportFormat::Jpeg,
        output_dir: dir.clone(),
        filename_template: "{orig}".to_owned(),
        ..Default::default()
    };

    let err = export_rendered_image_to_path(&buf, &source_jpg, Some(&source_jpg), &settings, None)
        .expect_err("export must refuse overwriting its own source file");
    assert!(matches!(err, ExportError::WouldOverwriteSource(_)));
    assert_eq!(fs::read(&source_jpg).unwrap(), b"ORIGINAL-JPEG-BYTES");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn plan_batch_export_paths_avoids_source_overwrites_and_duplicate_collisions() {
    let dir = std::env::temp_dir().join(format!("rawr_export_batch_plan_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let sub_a = dir.join("day1");
    let sub_b = dir.join("day2");
    fs::create_dir_all(&sub_a).unwrap();
    fs::create_dir_all(&sub_b).unwrap();

    let same_dir_src = dir.join("SHOT.jpg");
    let sub_a_src = sub_a.join("DUP.ARW");
    let sub_b_src = sub_b.join("DUP.ARW");
    fs::write(&same_dir_src, b"orig").unwrap();
    fs::write(&sub_a_src, b"raw1").unwrap();
    fs::write(&sub_b_src, b"raw2").unwrap();

    let settings = ExportSettings {
        format: ExportFormat::Jpeg,
        output_dir: dir.clone(),
        filename_template: "{orig}".to_owned(),
        ..Default::default()
    };

    let planned = plan_batch_export_paths(
        &[
            ExportDestinationInput {
                source_name: "SHOT.jpg",
                source_path: Some(&same_dir_src),
            },
            ExportDestinationInput {
                source_name: "DUP.ARW",
                source_path: Some(&sub_a_src),
            },
            ExportDestinationInput {
                source_name: "DUP.ARW",
                source_path: Some(&sub_b_src),
            },
        ],
        &settings,
    )
    .unwrap();

    assert_eq!(planned.len(), 3);
    assert!(
        !paths_refer_to_same_file(&planned[0], &same_dir_src),
        "planned output must not overwrite same-format source"
    );
    assert_eq!(planned[0], dir.join("SHOT_export.jpg"));
    assert_eq!(planned[1], dir.join("DUP.jpg"));
    assert_eq!(planned[2], dir.join("DUP_2.jpg"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn export_to_path_enforces_atomic_no_clobber_unless_replace_owned() {
    let dir = temp_export_dir("no_clobber_race");
    let buf = make_synthetic_buffer(16, 16);
    let settings = ExportSettings {
        format: ExportFormat::Jpeg,
        output_dir: dir.clone(),
        ..Default::default()
    };
    let dest = dir.join("raced_output.jpg");
    fs::write(&dest, b"UNRELATED-FILE-CREATED-DURING-RENDER").unwrap();

    // Default export_rendered_image_to_path enforces NoClobber and refuses to overwrite.
    let err = export_rendered_image_to_path(&buf, &dest, None, &settings, None)
        .expect_err("NoClobber export must refuse to overwrite an existing destination");
    assert!(
        matches!(err, ExportError::Io(ref io_err) if io_err.kind() == std::io::ErrorKind::AlreadyExists)
    );
    assert_eq!(
        fs::read(&dest).unwrap(),
        b"UNRELATED-FILE-CREATED-DURING-RENDER"
    );

    // Explicit ReplaceOwned succeeds and replaces the owned output cleanly.
    export_rendered_image_to_path_with_policy(
        &buf,
        &dest,
        None,
        &settings,
        None,
        OutputOverwritePolicy::ReplaceOwned(rawr_platform::file_sha256(&dest).unwrap()),
    )
    .expect("ReplaceOwned should atomically replace an explicitly owned prior output");
    assert_ne!(
        fs::read(&dest).unwrap(),
        b"UNRELATED-FILE-CREATED-DURING-RENDER"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn replaced_publish_output_is_replanned_and_rechecked_during_promotion() {
    let root = std::env::temp_dir().join(format!("rawr-publish-replaced-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let dest = root.join("shot.jpg");
    let src = root.join("source.raw");
    std::fs::write(&dest, b"published").unwrap();
    let expected = rawr_platform::file_sha256(&dest).unwrap();
    let settings = ExportSettings {
        format: ExportFormat::Jpeg,
        output_dir: root.clone(),
        filename_template: "{orig}".into(),
        ..Default::default()
    };
    let input = PublishDestinationInput {
        source_path: &src,
        source_name: "shot.raw",
        existing_output_path: Some(&dest),
        is_unchanged: false,
        output_sha256: Some(expected),
    };
    let planned = plan_publish_service_paths(&[input], &settings).unwrap();
    assert_eq!(planned, std::slice::from_ref(&dest));
    std::fs::remove_file(&dest).unwrap();
    std::fs::write(&dest, b"unrelated").unwrap();
    let buf = RenderedImageBuffer {
        width: 1,
        height: 1,
        rgba16_srgb: vec![0; 4],
    };
    assert!(
        matches!(export_rendered_image_to_path_with_policy(&buf,&dest,Some(&src),&settings,None,OutputOverwritePolicy::ReplaceOwned(expected)),Err(ExportError::Io(e)) if e.kind()==std::io::ErrorKind::AlreadyExists)
    );
    for pending in [
        input,
        PublishDestinationInput {
            output_sha256: None,
            ..input
        },
    ] {
        assert_eq!(
            plan_publish_service_paths(&[pending], &settings).unwrap(),
            [root.join("shot_2.jpg")]
        );
    }
    assert_eq!(std::fs::read(&dest).unwrap(), b"unrelated");
    let blocked = ExportSettings {
        output_dir: dest.clone(),
        ..settings
    };
    assert!(plan_publish_service_paths(&[input], &blocked).is_err());
    let ordinary = ExportDestinationInput {
        source_name: "shot.jpg",
        source_path: Some(&src),
    };
    assert!(plan_batch_export_paths(&[ordinary], &blocked).is_err());
    assert!(plan_batch_export_paths_with_reserved(&[ordinary], &blocked, &[]).is_err());
    std::fs::remove_dir_all(root).unwrap();
}
