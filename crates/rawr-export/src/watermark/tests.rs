use super::*;
use image::{ImageBuffer, Rgba};
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(1);

fn uniform_rgba16(
    width: u32,
    height: u32,
    r: u16,
    g: u16,
    b: u16,
) -> ImageBuffer<Rgba<u16>, Vec<u16>> {
    let mut raw = Vec::with_capacity((width * height * 4) as usize);
    for _ in 0..(width * height) {
        raw.extend_from_slice(&[r, g, b, u16::MAX]);
    }
    ImageBuffer::from_raw(width, height, raw).unwrap()
}

fn region_diff_count(
    a: &ImageBuffer<Rgba<u16>, Vec<u16>>,
    b: &ImageBuffer<Rgba<u16>, Vec<u16>>,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
) -> usize {
    let mut diff = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            if a.get_pixel(x, y) != b.get_pixel(x, y) {
                diff += 1;
            }
        }
    }
    diff
}

#[test]
fn watermark_none_leaves_buffer_byte_identical() {
    let mut img = uniform_rgba16(320, 200, 12_345, 23_456, 34_567);
    let original = img.clone();
    let settings = WatermarkSettings {
        mode: WatermarkMode::None,
        text: "© 2026 Studio".to_owned(),
        ..Default::default()
    };

    apply_watermark_rgba16(&mut img, &settings).unwrap();
    assert_eq!(img.as_raw(), original.as_raw());
}

#[test]
fn watermark_text_bottom_right_and_top_left_isolation() {
    let base = uniform_rgba16(640, 400, 8_000, 10_000, 12_000);

    // BottomRight watermark modifies bottom-right quadrant, leaves top-left completely untouched.
    let mut br_img = base.clone();
    let br_settings = WatermarkSettings {
        mode: WatermarkMode::Text,
        text: "© 2026 Studio".to_owned(),
        position: WatermarkPosition::BottomRight,
        opacity: 0.75,
        scale_percent: 5.0,
        margin_percent: 3.0,
        light_text: true,
        drop_shadow: true,
        ..Default::default()
    };
    apply_watermark_rgba16(&mut br_img, &br_settings).unwrap();

    let br_changed = region_diff_count(&base, &br_img, 320, 200, 640, 400);
    let tl_changed = region_diff_count(&base, &br_img, 0, 0, 320, 200);
    assert!(
        br_changed > 200,
        "expected substantial bottom-right text pixels modified, got {br_changed}"
    );
    assert_eq!(
        tl_changed, 0,
        "expected top-left quadrant completely untouched for BottomRight watermark"
    );

    // Verify light text visibly brightened at least some pixels in bottom-right.
    let mut max_luma = 0u16;
    for y in 200..400 {
        for x in 320..640 {
            max_luma = max_luma.max(br_img.get_pixel(x, y)[0]);
        }
    }
    assert!(
        max_luma > 40_000,
        "expected bright light-text stroke pixels, max_luma={max_luma}"
    );

    // TopLeft watermark modifies top-left quadrant, leaves bottom-right completely untouched.
    let mut tl_img = base.clone();
    let tl_settings = WatermarkSettings {
        mode: WatermarkMode::Text,
        text: "© 2026 Studio".to_owned(),
        position: WatermarkPosition::TopLeft,
        opacity: 0.75,
        scale_percent: 5.0,
        margin_percent: 3.0,
        light_text: true,
        drop_shadow: true,
        ..Default::default()
    };
    apply_watermark_rgba16(&mut tl_img, &tl_settings).unwrap();

    let tl_quad_changed = region_diff_count(&base, &tl_img, 0, 0, 320, 200);
    let br_quad_changed = region_diff_count(&base, &tl_img, 320, 200, 640, 400);
    assert!(
        tl_quad_changed > 200,
        "expected substantial top-left text pixels modified, got {tl_quad_changed}"
    );
    assert_eq!(
        br_quad_changed, 0,
        "expected bottom-right quadrant completely untouched for TopLeft watermark"
    );
}

#[test]
fn watermark_text_dark_style_and_full_charset_coverage() {
    let mut img = uniform_rgba16(800, 300, 60_000, 60_000, 60_000);
    let settings = WatermarkSettings {
        mode: WatermarkMode::Text,
        text: "ABCDEFGHIJKLMNOPQRSTUVWXYZ\nabcdefghijklmnopqrstuvwxyz\n0123456789 © !@#$%^&*()-_=+[]{}|;:'\",.<>/?".to_owned(),
        position: WatermarkPosition::Center,
        opacity: 0.85,
        scale_percent: 4.5,
        margin_percent: 2.0,
        light_text: false,
        drop_shadow: false,
        ..Default::default()
    };

    apply_watermark_rgba16(&mut img, &settings).unwrap();

    let mut min_r = u16::MAX;
    for px in img.pixels() {
        min_r = min_r.min(px[0]);
    }
    assert!(
        min_r < 25_000,
        "expected dark charcoal text strokes to darken bright background, min_r={min_r}"
    );
}

#[test]
fn watermark_image_composites_translucent_png_at_center() {
    // Generate a translucent 32x32 RGBA PNG logo: opaque pure red center with alpha=128 (50%).
    let tmp_dir = std::env::temp_dir().join(format!(
        "rawr_watermark_logo_test_{}_{}",
        std::process::id(),
        TEST_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&tmp_dir).unwrap();
    let logo_path = tmp_dir.join("logo.png");

    let logo: ImageBuffer<Rgba<u8>, Vec<u8>> = ImageBuffer::from_fn(32, 32, |x, y| {
        // Leave a 4px fully transparent border and a semi-transparent orange/red interior.
        if (4..28).contains(&x) && (4..28).contains(&y) {
            Rgba([255, 64, 0, 128])
        } else {
            Rgba([0, 0, 0, 0])
        }
    });
    logo.save(&logo_path).unwrap();

    let base = uniform_rgba16(400, 300, 10_000, 20_000, 40_000);
    let mut img = base.clone();
    let settings = WatermarkSettings {
        mode: WatermarkMode::Image,
        image_path: Some(logo_path.clone()),
        position: WatermarkPosition::Center,
        opacity: 0.8,
        scale_percent: 20.0, // 20% of 400 = 80x80 logo at center (x: 160..240, y: 110..190)
        margin_percent: 2.5,
        ..Default::default()
    };

    apply_watermark_rgba16(&mut img, &settings).unwrap();

    // Center pixel should be visibly blended toward red/orange (R increased, B decreased).
    let center_px = img.get_pixel(200, 150);
    let base_px = base.get_pixel(200, 150);
    assert!(
        center_px[0] > base_px[0] + 15_000,
        "expected center red channel to increase significantly: base={}, got={}",
        base_px[0],
        center_px[0]
    );
    assert!(
        center_px[2] < base_px[2] - 8_000,
        "expected center blue channel to decrease from blending: base={}, got={}",
        base_px[2],
        center_px[2]
    );
    assert_eq!(center_px[3], u16::MAX);

    // Corners must be 100% untouched.
    assert_eq!(region_diff_count(&base, &img, 0, 0, 100, 100), 0);
    assert_eq!(region_diff_count(&base, &img, 300, 200, 400, 300), 0);

    // Missing or unset image_path returns a clear ExportError.
    let mut err_img = base.clone();
    let missing_settings = WatermarkSettings {
        mode: WatermarkMode::Image,
        image_path: Some(tmp_dir.join("does_not_exist.png")),
        ..Default::default()
    };
    assert!(matches!(
        apply_watermark_rgba16(&mut err_img, &missing_settings),
        Err(ExportError::Io(_))
    ));

    let unset_settings = WatermarkSettings {
        mode: WatermarkMode::Image,
        image_path: None,
        ..Default::default()
    };
    assert!(matches!(
        apply_watermark_rgba16(&mut err_img, &unset_settings),
        Err(ExportError::Container(_))
    ));

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn watermark_enum_metadata_complete() {
    assert_eq!(WatermarkMode::ALL.len(), 3);
    assert_eq!(WatermarkMode::None.label(), "None");
    assert_eq!(WatermarkMode::Text.label(), "Text Watermark");
    assert_eq!(WatermarkMode::Image.label(), "Image / Logo");

    assert_eq!(WatermarkPosition::ALL.len(), 9);
    for pos in WatermarkPosition::ALL {
        assert!(!pos.label().is_empty());
    }
}
