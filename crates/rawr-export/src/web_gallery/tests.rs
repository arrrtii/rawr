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
