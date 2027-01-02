use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

fn temp_test_dir(prefix: &str) -> PathBuf {
    let seq = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rawr_web_gallery_{prefix}_{}_{}",
        std::process::id(),
        seq
    ));
    let _ = fs::remove_dir_all(&dir);
    dir
}

fn make_rgba8_photo(
    file_name: &str,
    width: u32,
    height: u32,
    title: Option<&str>,
    caption: Option<&str>,
    exif_summary: Option<&str>,
) -> WebGalleryPhoto {
    let mut rgba8 = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for y in 0..height {
        for x in 0..width {
            let r = ((x * 255) / width.max(1)) as u8;
            let g = ((y * 255) / height.max(1)) as u8;
            let b = if ((x / 16) + (y / 16)) % 2 == 0 {
                210
            } else {
                45
            };
            rgba8.extend_from_slice(&[r, g, b, 255]);
        }
    }
    WebGalleryPhoto {
        file_name: file_name.to_owned(),
        title: title.map(ToOwned::to_owned),
        caption: caption.map(ToOwned::to_owned),
        exif_summary: exif_summary.map(ToOwned::to_owned),
        width,
        height,
        rgba8,
    }
}

#[test]
fn exports_multi_photo_gallery_across_all_themes() {
    let photos = vec![
        // Landscape larger than full_max_edge (1200x800 -> full 800x533, thumb 300x200)
        make_rgba8_photo(
            "DSC0001.ARW",
            1200,
            800,
            Some("Golden Ridge"),
            Some("Last light on the summit."),
            Some("Sony A7 IV | 35mm | f/2.0 | 1/500s | ISO 200"),
        ),
        // Portrait smaller than full_max_edge (300x450 -> full 300x450 no upscale, thumb 200x300)
        make_rgba8_photo(
            "DSC0002.ARW",
            300,
            450,
            Some("Cedar Mist"),
            Some("Morning fog in the valley."),
            Some("Sony A7 IV | 85mm | f/1.8 | 1/1000s | ISO 100"),
        ),
    ];

    for theme in WebGalleryTheme::ALL {
        let out_dir = temp_test_dir(theme.slug());
        let options = WebGalleryOptions {
            title: format!("Alpine Portfolio ({})", theme.label()),
            subtitle: "Selected autumn landscapes".to_owned(),
            photographer: "Ada Lovelace".to_owned(),
            theme,
            columns: 4,
            thumb_max_edge: 300,
            full_max_edge: 800,
            jpeg_quality: 86,
            show_exif: true,
            show_captions: true,
            allow_download: true,
        };

        let index_path = export_html_web_gallery(&options, &photos, &out_dir)
            .expect("gallery export should succeed");
        assert_eq!(index_path, out_dir.join("index.html"));
        assert!(index_path.is_file());

        let html = fs::read_to_string(&index_path).expect("index.html should be readable");
        assert!(html.contains(&format!("data-theme=\"{}\"", theme.slug())));
        assert!(html.contains("--cols: 4;"));
        assert!(html.contains("grid-template-columns: repeat(var(--cols), minmax(0, 1fr));"));
        assert!(html.contains("Golden Ridge"));
        assert!(html.contains("Sony A7 IV | 35mm | f/2.0 | 1/500s | ISO 200"));
        assert!(html.contains("id=\"lb-download\""));
        assert!(html.contains("images/photo_0001.jpg"));
        assert!(html.contains("thumbs/photo_0001.jpg"));
        assert!(html.contains("images/photo_0002.jpg"));
        assert!(html.contains("thumbs/photo_0002.jpg"));

        // Verify photo 1 full & thumb decode cleanly with aspect-fitted dimensions.
        let full1_bytes = fs::read(out_dir.join("images/photo_0001.jpg")).unwrap();
        let full1 = image::load_from_memory_with_format(&full1_bytes, image::ImageFormat::Jpeg)
            .expect("photo_0001 full JPEG should decode");
        assert_eq!((full1.width(), full1.height()), (800, 533));

        let thumb1_bytes = fs::read(out_dir.join("thumbs/photo_0001.jpg")).unwrap();
        let thumb1 = image::load_from_memory_with_format(&thumb1_bytes, image::ImageFormat::Jpeg)
            .expect("photo_0001 thumb JPEG should decode");
        assert_eq!((thumb1.width(), thumb1.height()), (300, 200));

        // Verify photo 2 did NOT upscale for full_max_edge and aspect-fitted for thumb_max_edge.
        let full2_bytes = fs::read(out_dir.join("images/photo_0002.jpg")).unwrap();
        let full2 = image::load_from_memory_with_format(&full2_bytes, image::ImageFormat::Jpeg)
            .expect("photo_0002 full JPEG should decode");
        assert_eq!((full2.width(), full2.height()), (300, 450));

        let thumb2_bytes = fs::read(out_dir.join("thumbs/photo_0002.jpg")).unwrap();
        let thumb2 = image::load_from_memory_with_format(&thumb2_bytes, image::ImageFormat::Jpeg)
            .expect("photo_0002 thumb JPEG should decode");
        assert_eq!((thumb2.width(), thumb2.height()), (200, 300));

        let _ = fs::remove_dir_all(&out_dir);
    }
}

#[test]
fn escapes_xss_payloads_across_all_user_fields() {
    let xss = r#"<script>alert("x")</script>&'""#;
    let out_dir = temp_test_dir("xss");
    let photos = vec![make_rgba8_photo(
        r#"bad<script>"name'.arw"#,
        320,
        240,
        Some(xss),
        Some(r#"<img src=x onerror="alert('cap')">"#),
        Some(r#"Cam & <script>alert("exif")</script>"#),
    )];
    let options = WebGalleryOptions {
        title: xss.to_owned(),
        subtitle: r#"Sub <script>alert("sub")</script>"#.to_owned(),
        photographer: r#"Auth '"><script>alert(1)</script>"#.to_owned(),
        allow_download: false,
        ..WebGalleryOptions::default()
    };

    let index_path = export_html_web_gallery(&options, &photos, &out_dir)
        .expect("XSS escaping export should succeed");
    let html = fs::read_to_string(&index_path).expect("index.html should be readable");

    // No raw injected script or event-handler tags may appear in the HTML.
    assert!(!html.contains(r#"<script>alert("x")</script>"#));
    assert!(!html.contains(r#"<script>alert("sub")</script>"#));
    assert!(!html.contains(r#"<script>alert(1)</script>"#));
    assert!(!html.contains(r#"<script>alert("exif")</script>"#));
    assert!(!html.contains(r#"<img src=x onerror="#));
    assert!(!html.contains("id=\"lb-download\""));

    // Escaped entities must be present.
    assert!(html.contains("&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;"));
    assert!(html.contains("&amp;&#39;&quot;"));
    assert!(html.contains("&lt;img src=x onerror=&quot;alert(&#39;cap&#39;)&quot;&gt;"));
    assert!(html.contains("Cam &amp; &lt;script&gt;alert(&quot;exif&quot;)&lt;/script&gt;"));

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn rejects_empty_photos_and_invalid_buffers() {
    let out_dir = temp_test_dir("empty");
    let options = WebGalleryOptions::default();

    let empty_err = export_html_web_gallery(&options, &[], &out_dir)
        .expect_err("empty photo slice must be rejected");
    assert!(matches!(empty_err, ExportError::Container(_)));

    let bad_photo = WebGalleryPhoto {
        file_name: "broken.jpg".to_owned(),
        title: None,
        caption: None,
        exif_summary: None,
        width: 100,
        height: 100,
        rgba8: vec![0u8; 12],
    };
    let buf_err = export_html_web_gallery(&options, &[bad_photo], &out_dir)
        .expect_err("mismatched rgba8 buffer must be rejected");
    assert!(matches!(buf_err, ExportError::InvalidBuffer { .. }));

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn options_defaults_and_theme_labels() {
    let opts = WebGalleryOptions::default();
    assert_eq!(opts.title, "Photo Gallery");
    assert_eq!(opts.subtitle, "");
    assert_eq!(opts.photographer, "");
    assert_eq!(opts.theme, WebGalleryTheme::Darkroom);
    assert_eq!(opts.columns, 3);
    assert_eq!(opts.thumb_max_edge, 600);
    assert_eq!(opts.full_max_edge, 2048);
    assert_eq!(opts.jpeg_quality, 88);
    assert!(opts.show_exif);
    assert!(opts.show_captions);
    assert!(!opts.allow_download);

    assert_eq!(WebGalleryTheme::Darkroom.label(), "Darkroom");
    assert_eq!(WebGalleryTheme::MinimalWhite.label(), "Minimal White");
    assert_eq!(WebGalleryTheme::GalleryCharcoal.label(), "Gallery Charcoal");
    assert_eq!(WebGalleryTheme::ALL.len(), 3);
}

#[test]
fn client_review_stable_photo_id_is_deterministic_and_path_free() {
    let dir = temp_test_dir("stable_id");
    fs::create_dir_all(&dir).unwrap();
    let photo_a = dir.join("DSC_0001.ARW");
    let photo_b = dir.join("DSC_0002.ARW");
    fs::write(&photo_a, b"a").unwrap();
    fs::write(&photo_b, b"b").unwrap();

    let id_a1 = compute_stable_photo_id(&photo_a);
    let id_a2 = compute_stable_photo_id(&dir.join(".").join("DSC_0001.ARW"));
    let id_b = compute_stable_photo_id(&photo_b);

    assert_eq!(id_a1, id_a2);
    assert_ne!(id_a1, id_b);
    assert!(validate_photo_id(&id_a1).is_ok());
    assert!(!id_a1.contains("DSC_0001"));
    assert!(!id_a1.contains('/'));
    assert!(!id_a1.contains('\\'));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn client_review_gallery_exports_manifest_hashes_and_escapes_xss() {
    let out_dir = temp_test_dir("client_review_export");
    let xss = r#"</script><script>alert("xss")</script>&'""#;
    let photo_id_1 = "ph_0123456789abcdef01234567".to_owned();
    let photo_id_2 = "ph_fedcba9876543210fedcba98".to_owned();
    let photos = vec![
        ClientReviewPhoto {
            photo_id: photo_id_1.clone(),
            photo: make_rgba8_photo(
                r#"evil</script><img src=x>.arw"#,
                600,
                400,
                Some(xss),
                Some(r#"<img src=x onerror="alert(1)">"#),
                Some(r#"Camera <script>x</script>"#),
            ),
        },
        ClientReviewPhoto {
            photo_id: photo_id_2.clone(),
            photo: make_rgba8_photo("PORTRAIT_02.CR3", 300, 450, Some("Portrait"), None, None),
        },
    ];
    let options = ClientReviewOptions {
        gallery: WebGalleryOptions {
            title: xss.to_owned(),
            subtitle: r#"Sub </script><script>alert(2)</script>"#.to_owned(),
            photographer: r#"Auth '"><script>alert(3)</script>"#.to_owned(),
            theme: WebGalleryTheme::Darkroom,
            columns: 3,
            thumb_max_edge: 240,
            full_max_edge: 480,
            jpeg_quality: 85,
            show_exif: true,
            show_captions: true,
            allow_download: false,
        },
        session_id: "wedding_client_2026".to_owned(),
        round: 2,
        client_name: r#"Client <script>alert(4)</script>"#.to_owned(),
        instructions: r#"Note <script>alert(5)</script>"#.to_owned(),
        created_unix_secs: 1_735_500_000,
    };

    let cancel = std::sync::atomic::AtomicBool::new(false);
    let output = export_client_review_gallery_checked(&options, &photos, &out_dir, &[], &cancel)
        .expect("client review export should succeed");

    assert_eq!(output.index_html_path, out_dir.join("index.html"));
    assert_eq!(output.manifest_path, out_dir.join("review_manifest.json"));
    assert_eq!(output.manifest.session_id, "wedding_client_2026");
    assert_eq!(output.manifest.round, 2);
    assert_eq!(output.manifest.items.len(), 2);

    // Every exported full JPEG hash in the manifest must match actual bytes on disk.
    for item in &output.manifest.items {
        let resolved = resolve_checked_gallery_asset(&out_dir, &item.image_rel_path)
            .expect("exported full JPEG must pass checked gallery asset validation");
        let actual_sha = format_sha256_hex(&rawr_platform::file_sha256(&resolved).unwrap());
        assert_eq!(item.image_sha256, actual_sha);
        let thumb_resolved = resolve_checked_gallery_asset(&out_dir, &item.thumb_rel_path)
            .expect("exported thumb JPEG must pass checked gallery asset validation");
        let thumb_sha = format_sha256_hex(&rawr_platform::file_sha256(&thumb_resolved).unwrap());
        assert_eq!(item.thumb_sha256, thumb_sha);
    }

    // HTML must contain zero raw injected script tags or raw </script> inside JSON block.
    let html = fs::read_to_string(&output.index_html_path).unwrap();
    assert!(!html.contains(r#"<script>alert("xss")</script>"#));
    assert!(!html.contains(r#"<script>alert(2)</script>"#));
    assert!(!html.contains(r#"<script>alert(3)</script>"#));
    assert!(!html.contains(r#"<script>alert(4)</script>"#));
    assert!(!html.contains(r#"<script>alert(5)</script>"#));
    assert!(!html.contains(r#"<img src=x onerror="#));
    assert!(html.contains("rawr-review-data"));
    assert!(html.contains("download-feedback-btn"));
    assert!(html.contains(&photo_id_1));
    assert!(html.contains(&photo_id_2));

    // Re-exporting into the same non-empty folder must fail closed without clobbering.
    let clobber = export_client_review_gallery_checked(&options, &photos, &out_dir, &[], &cancel)
        .expect_err("must refuse overwriting existing gallery files");
    assert!(matches!(clobber, ExportError::Io(_)));

    // Protecting a source file colliding with output must return WouldOverwriteSource.
    let out_dir_2 = temp_test_dir("client_review_protect");
    let protected = vec![out_dir_2.join("images").join("photo_0001.jpg")];
    let protect_err =
        export_client_review_gallery_checked(&options, &photos, &out_dir_2, &protected, &cancel)
            .expect_err("must refuse overwriting protected original");
    assert!(matches!(protect_err, ExportError::WouldOverwriteSource(_)));

    // Pre-cancelled export must abort before creating files.
    let out_dir_3 = temp_test_dir("client_review_cancel");
    let cancelled = std::sync::atomic::AtomicBool::new(true);
    let cancel_err =
        export_client_review_gallery_checked(&options, &photos, &out_dir_3, &[], &cancelled)
            .expect_err("cancelled export must abort");
    assert!(matches!(
        cancel_err,
        ExportError::Io(ref err) if err.kind() == io::ErrorKind::Interrupted
    ));
    assert!(!out_dir_3.exists());

    let _ = fs::remove_dir_all(&out_dir);
    let _ = fs::remove_dir_all(&out_dir_2);
    let _ = fs::remove_dir_all(&out_dir_3);
}

#[test]
fn client_review_feedback_parser_validates_bounds_paths_and_schema_versions() {
    let valid_sha = "a".repeat(64);
    let valid_json = format!(
        r#"{{
            "format": "{CLIENT_REVIEW_FEEDBACK_FORMAT}",
            "schema_version": 1,
            "session_id": "shoot_2026_alpha",
            "round": 1,
            "gallery_title": "Spring Session",
            "reviewer_name": "Alex Client",
            "submitted_unix_secs": 1735584000,
            "general_notes": "Great set overall!",
            "photos": [
                {{
                    "photo_id": "ph_0123456789abcdef01234567",
                    "image_rel_path": "images/photo_0001.jpg",
                    "image_sha256": "{valid_sha}",
                    "display_name": "C:\\Users\\secret\\IMG_0001.ARW",
                    "favorite": true,
                    "decision": "revision_requested",
                    "comment": "Brighten shadows slightly",
                    "annotations": [
                        {{
                            "id": "ann_1",
                            "kind": "rect",
                            "x": 0.25,
                            "y": 0.30,
                            "w": 0.40,
                            "h": 0.20,
                            "category": "retouch",
                            "comment": "Remove stray wire"
                        }},
                        {{
                            "id": "ann_2",
                            "kind": "pin",
                            "x": 0.80,
                            "y": 0.15,
                            "category": "color_tone",
                            "comment": "Warm up highlights"
                        }}
                    ]
                }}
            ]
        }}"#
    );

    let parsed = parse_feedback_json(&valid_json).expect("valid feedback should parse");
    assert_eq!(parsed.session_id, "shoot_2026_alpha");
    assert_eq!(parsed.photos.len(), 1);
    assert_eq!(parsed.photos[0].display_name, "IMG_0001.ARW");
    assert_eq!(parsed.photos[0].annotations.len(), 2);
    assert_eq!(parsed.photos[0].decision, ReviewDecision::RevisionRequested);
    assert!(parsed.photos[0].favorite);

    // Future schema version must return typed UnsupportedSchemaVersion (never collapse).
    let future = valid_json.replace("\"schema_version\": 1", "\"schema_version\": 99");
    let err = parse_feedback_json(&future).expect_err("future schema version must fail");
    assert!(matches!(
        err,
        FeedbackParseError::UnsupportedSchemaVersion { found: 99, .. }
    ));

    // Path traversal / arbitrary paths in image_rel_path must be strictly rejected.
    for bad_path in [
        "../secret.jpg",
        "images/../../etc/passwd",
        "/etc/passwd",
        "C:/Windows/win.ini",
        "images\\photo_0001.jpg",
        "thumbs/photo_0001.jpg",
    ] {
        let tampered = valid_json.replace("images/photo_0001.jpg", bad_path);
        assert!(
            parse_feedback_json(&tampered).is_err(),
            "unsafe image_rel_path '{bad_path}' must be rejected"
        );
    }

    // Out-of-range annotation coordinates must be rejected.
    let bad_coord = valid_json.replace("\"x\": 0.25", "\"x\": 1.85");
    assert!(parse_feedback_json(&bad_coord).is_err());

    // Invalid SHA-256 length must be rejected.
    let bad_sha = valid_json.replace(&valid_sha, "deadbeef");
    assert!(parse_feedback_json(&bad_sha).is_err());

    // Path traversal in resolve_checked_gallery_asset must be rejected.
    let dir = temp_test_dir("asset_check");
    fs::create_dir_all(dir.join("images")).unwrap();
    assert!(resolve_checked_gallery_asset(&dir, "../outside.jpg").is_err());
    assert!(resolve_checked_gallery_asset(&dir, "images/not_a_photo.jpg").is_err());
    let _ = fs::remove_dir_all(&dir);
}
