use super::*;
use std::fs;
use std::sync::atomic::AtomicUsize;

static SENSOR_SEQ: AtomicUsize = AtomicUsize::new(0);

fn sensor_fixture(data: &[u8], test: impl FnOnce(&Path)) {
    let path = std::env::temp_dir().join(format!(
        "rawr_fits_sensor_test_{}_{}.fits",
        std::process::id(),
        SENSOR_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&path, data).unwrap();
    test(&path);
    let _ = fs::remove_file(path);
}

fn build_fits(
    bitpix: i8,
    w: u32,
    h: u32,
    planes: Option<u32>,
    extra: &[&str],
    data: &[u8],
) -> Vec<u8> {
    let mut rows = vec![
        "SIMPLE  =                    T".to_string(),
        format!("BITPIX  = {bitpix:>20}"),
        format!("NAXIS   = {:>20}", if planes.is_some() { 3 } else { 2 }),
        format!("NAXIS1  = {w:>20}"),
        format!("NAXIS2  = {h:>20}"),
    ];
    if let Some(n) = planes {
        rows.push(format!("NAXIS3  = {n:>20}"));
    }
    rows.extend(extra.iter().map(|s| s.to_string()));
    rows.push("END".to_string());
    let mut bytes = vec![b' '; (rows.len() * CARD).div_ceil(BLOCK) * BLOCK];
    for (row, card) in rows.iter().zip(bytes.as_chunks_mut::<CARD>().0) {
        card[..row.len()].copy_from_slice(row.as_bytes());
    }
    bytes.extend(data);
    bytes.resize(bytes.len().div_ceil(BLOCK) * BLOCK, 0);
    bytes
}

#[test]
fn decode_plane_preserves_bayer_offsets_bottom_up_even_and_odd_heights() {
    let stop = AtomicBool::new(false);
    let channel_values = [0.80f32, 0.45f32, 0.15f32];

    for (tag, base_pat) in [
        ("RGGB", CfaPattern::RGGB),
        ("BGGR", CfaPattern::BGGR),
        ("GRBG", CfaPattern::GRBG),
        ("GBRG", CfaPattern::GBRG),
    ] {
        for order in ["TOP-DOWN", "BOTTOM-UP"] {
            for height in [6u32, 7u32] {
                for (xoff, yoff) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let width = 6u32;
                    let mut raw = Vec::with_capacity((width * height) as usize * 4);
                    for file_y in 0..height as usize {
                        let top_y = if order == "TOP-DOWN" {
                            file_y
                        } else {
                            height as usize - 1 - file_y
                        };
                        for x in 0..width as usize {
                            let c = base_pat.color_at(x + xoff, top_y + yoff) as usize;
                            // Add a spatial marker that verifies row ordering too.
                            let val = channel_values[c] + (top_y as f32) * 0.01;
                            raw.extend_from_slice(&val.to_be_bytes());
                        }
                    }
                    let c_pat = format!("BAYERPAT= '{tag}'");
                    let c_ord = format!("ROWORDER= '{order}'");
                    let c_x = format!("XBAYROFF= {xoff}");
                    let c_y = format!("YBAYROFF= {yoff}");
                    let bytes = build_fits(
                        -32,
                        width,
                        height,
                        None,
                        &[&c_pat, &c_ord, &c_x, &c_y],
                        &raw,
                    );
                    sensor_fixture(&bytes, |p| {
                        let reader = FitsReader::open(p, &stop).unwrap();
                        let cfa = reader.bayer_pattern().expect("expected Bayer pattern");
                        assert!(!reader.observation().is_mono());
                        assert!(!reader.is_rec2020());
                        let (w, h, plane) = reader.decode_plane(&stop).unwrap();
                        assert_eq!((w, h), (width, height));
                        for y in 0..height as usize {
                            for x in 0..width as usize {
                                let c = cfa.color_at(x, y) as usize;
                                let expected = channel_values[c] + (y as f32) * 0.01;
                                let actual = plane[y * width as usize + x];
                                assert!(
                                    (actual - expected).abs() < 1e-6,
                                    "tag={tag} order={order} h={height} off=({xoff},{yoff}) at ({x},{y}): got {actual}, expected {expected}"
                                );
                            }
                        }
                    });
                }
            }
        }
    }
}

#[test]
fn decode_plane_applies_fits_scaling_signed_pixels_rec2020_and_rejects_rgb_and_cancel() {
    let stop = AtomicBool::new(false);

    // Signed 16-bit Bayer with BSCALE and BZERO producing negative and positive values.
    let raw_i16: Vec<u8> = [-2000i16, 0, 1000, 3000]
        .into_iter()
        .flat_map(i16::to_be_bytes)
        .collect();
    let bytes = build_fits(
        16,
        2,
        2,
        None,
        &[
            "BAYERPAT= 'RGGB'",
            "ROWORDER= 'TOP-DOWN'",
            "COLORSPC= 'Rec.2020'",
            "BSCALE  = 2.0",
            "BZERO   = 500.0",
        ],
        &raw_i16,
    );
    sensor_fixture(&bytes, |p| {
        let reader = FitsReader::open(p, &stop).unwrap();
        assert_eq!(reader.bayer_pattern(), Some(CfaPattern::RGGB));
        assert!(reader.is_rec2020());
        let (_, _, plane) = reader.decode_plane(&stop).unwrap();
        let expected = [
            ((-2000.0 * 2.0 + 500.0) / 65535.0) as f32,
            ((0.0 * 2.0 + 500.0) / 65535.0) as f32,
            ((1000.0 * 2.0 + 500.0) / 65535.0) as f32,
            ((3000.0 * 2.0 + 500.0) / 65535.0) as f32,
        ];
        assert!(plane[0] < 0.0, "expected negative signed FITS sample");
        assert_eq!(plane, expected);
    });

    // 3-plane RGB FITS rejects decode_plane with Layout error.
    let rgb = build_fits(8, 2, 2, Some(3), &[], &[10u8; 12]);
    sensor_fixture(&rgb, |p| {
        let reader = FitsReader::open(p, &stop).unwrap();
        assert!(reader.bayer_pattern().is_none());
        assert!(!reader.observation().is_mono());
        assert!(matches!(
            reader.decode_plane(&stop),
            Err(DecodeError::Fits {
                source: FitsError::Layout(_),
                ..
            })
        ));
    });

    // Cancellation stops decode_plane immediately.
    let mono = build_fits(8, 2, 2, None, &[], &[10, 20, 30, 40]);
    sensor_fixture(&mono, |p| {
        let reader = FitsReader::open(p, &stop).unwrap();
        assert!(reader.observation().is_mono());
        stop.store(true, Ordering::Release);
        assert!(matches!(
            reader.decode_plane(&stop),
            Err(DecodeError::Fits {
                source: FitsError::Cancelled,
                ..
            })
        ));
    });
}
