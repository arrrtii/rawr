use super::*;
use crate::{DecodeChain, StandardImageBackend, extract_quick_exif, is_supported_media};
use rawr_color::SRGB_TO_REC2020;
use std::fs;
use std::io;
use std::sync::atomic::AtomicUsize;

static SEQ: AtomicUsize = AtomicUsize::new(0);

fn fixture(data: &[u8], test: impl FnOnce(&Path)) {
    let path = std::env::temp_dir().join(format!(
        "rawr_test_{}_{}.FiTs",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&path, data).unwrap();
    test(&path);
    fs::remove_file(path).unwrap();
}

fn image(bitpix: i8, w: u32, h: u32, planes: Option<u32>, extra: &[&str], data: &[u8]) -> Vec<u8> {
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
fn normal_chain_and_catalog_read_scaled_big_endian_mono_and_metadata() {
    for ext in ["FIT", "fITs", "fts"] {
        let path = Path::new("frame").with_extension(ext);
        assert!(is_supported_media(&path));
        assert!(FitsBackend.can_decode(&path));
        assert!(!StandardImageBackend.can_decode(&path));
    }
    let raw: Vec<u8> = [i16::MIN, 0, 1234, i16::MAX]
        .into_iter()
        .flat_map(i16::to_be_bytes)
        .collect();
    let mut cards = vec!["COMMENT Arbitrary history"; 40];
    cards.extend([
        "BSCALE  = 1.0D+00",
        "BZERO   = 32768 / unsigned 16-bit",
        "INSTRUME= 'Lab''s A/B' / camera",
        "TELESCOP= '80 mm f/5'",
        "FOCALLEN= 400.0",
        "DATE-OBS= '2024-01-01T00:00:00.123'",
        "EXPTIME = 1.2D+02",
        "FOCRATIO= 5.0",
        "ISOSPEED= 800",
    ]);
    fixture(&image(16, 2, 2, None, &cards, &raw), |p| {
        let meta = extract_quick_exif(p);
        assert_eq!(meta.shutter.as_deref(), Some("120 s"));
        assert_eq!(meta.focal_mm, Some(400.));
        assert_eq!(meta.camera_model.as_deref(), Some("Lab's A/B"));
        assert_eq!(meta.lens.as_deref(), Some("80 mm f/5"));
        assert_eq!(meta.capture_timestamp_unix, Some(1704067200));
        assert_eq!(meta.capture_date.as_deref(), Some("2024-01-01"));
        assert_eq!(meta.iso, Some(800));
        assert_eq!(meta.aperture, Some(5.));
        let stop = AtomicBool::new(false);
        let reader = FitsReader::open(p, &stop).unwrap();
        assert_eq!(reader.dimensions(), (2, 2));
        assert_eq!(reader.camera_model(), Some("Lab's A/B"));
        let (_, _, linear) = reader.decode(&stop).unwrap();
        assert_eq!(
            linear,
            vec![[34002. / 65535.; 3], [1.; 3], [0.; 3], [32768. / 65535.; 3]]
        );
        let decoded = DecodeChain::new().decode_path(p).unwrap();
        assert_eq!(decoded.metadata.bit_depth, 16);
        assert_eq!(decoded.metadata.model, "Lab's A/B");
        let DecodedPixels::LinearRec2020F16 { rgba_f16 } = decoded.pixels else {
            panic!("expected RGB");
        };
        assert_eq!(&rgba_f16[4..8], &[f16::ONE.to_bits(); 4]);
        assert_eq!(&rgba_f16[8..11], &[0; 3]);
    });
}

#[test]
fn primary_rgb_is_planar_and_linear_and_floating_point_headroom_is_preserved() {
    let rgb = [255, 0, 0, 255, 0, 0];
    fixture(&image(8, 2, 1, Some(3), &[], &rgb), |p| {
        let (_, _, linear) = decode_fits_linear(p, &AtomicBool::new(false)).unwrap();
        assert_eq!(linear[0], SRGB_TO_REC2020.mul_vec([1., 0., 0.]));
        assert_eq!(linear[1], SRGB_TO_REC2020.mul_vec([0., 1., 0.]));
    });
    let signed = [i32::MIN, i32::MAX]
        .into_iter()
        .flat_map(i32::to_be_bytes)
        .collect::<Vec<_>>();
    fixture(
        &image(32, 2, 1, None, &["BZERO   = 2147483648"], &signed),
        |p| {
            let (_, _, linear) = decode_fits_linear(p, &AtomicBool::new(false)).unwrap();
            assert_eq!(linear, vec![[0.; 3], [1.; 3]]);
        },
    );
    let floats = [-0.125, 1.5]
        .into_iter()
        .flat_map(f64::to_be_bytes)
        .collect::<Vec<_>>();
    fixture(
        &image(
            -64,
            1,
            2,
            Some(1),
            &["BSCALE  = 2.", "BZERO   = 0.125", "ROWORDER= 'TOP-DOWN'"],
            &floats,
        ),
        |p| {
            let (_, _, linear) = decode_fits_linear(p, &AtomicBool::new(false)).unwrap();
            assert_eq!(linear, vec![[-0.125; 3], [3.125; 3]]);
        },
    );
}

#[test]
fn legacy_untagged_bayer_starts_at_the_first_sensor_row() {
    let data = image(8, 2, 2, None, &["BAYERPAT= 'RGGB'"], &[255, 0, 0, 0]);
    fixture(&data, |p| {
        let (_, _, linear) = decode_fits_linear(p, &AtomicBool::new(false)).unwrap();
        let red = SRGB_TO_REC2020.mul_vec([1., 0., 0.]);
        assert_eq!(linear, vec![red; 4]);
    });
}

#[test]
fn bayer_offsets_and_orientation_agree_with_the_thumbnail() {
    for (tag, pat) in [
        ("RGGB", CfaPattern::RGGB),
        ("BGGR", CfaPattern::BGGR),
        ("GRBG", CfaPattern::GRBG),
        ("GBRG", CfaPattern::GBRG),
    ] {
        for order in ["TOP-DOWN", "BOTTOM-UP"] {
            let rgb = [240u8, 120, 16];
            let samples: Vec<_> = (0..60)
                .map(|p| {
                    let y = if order == "TOP-DOWN" {
                        p / 6
                    } else {
                        9 - p / 6
                    };
                    rgb[pat.color_at(p % 6 + 1, y + 1) as usize]
                })
                .collect();
            let cards = [format!("BAYERPAT= '{tag}'"), format!("ROWORDER= '{order}'")];
            fixture(
                &image(
                    8,
                    6,
                    10,
                    None,
                    &[&cards[0], &cards[1], "XBAYROFF= 1", "YBAYROFF= 1"],
                    &samples,
                ),
                |p| {
                    let (_, _, linear) = decode_fits_linear(p, &AtomicBool::new(false)).unwrap();
                    let target = SRGB_TO_REC2020.mul_vec(rgb.map(|n| f32::from(n) / 255.));
                    assert!(linear.iter().all(|&v| v == target));
                    let thumb = decode_fits_preview(p, 3).unwrap().to_rgb8();
                    assert_eq!(thumb.dimensions(), (2, 3));
                    let expected =
                        rgb.map(|n| (linear_to_srgb(f32::from(n) / 255.) * 255.).round() as u8);
                    assert!(thumb.pixels().all(|px| px.0 == expected));
                },
            );
        }
    }
}

#[test]
fn float_writer_preserves_planar_order_negative_levels_and_sub_half_precision() {
    let stop = AtomicBool::new(false);
    let rgb = [
        [0.100001, -0.00001, 0.2],
        [1.999999, 0.033, 0.4],
        [2.12, 0.1, 0.6],
        [0.2, 0.4, 0.8],
    ];
    let mut encoded = vec![];
    write_fits_linear(&mut encoded, 2, 2, &rgb, &stop).unwrap();
    assert_eq!(encoded.len(), BLOCK * 2);
    assert_eq!(&encoded[..8], b"SIMPLE  ");
    assert_eq!(&encoded[BLOCK..BLOCK + 4], &rgb[0][0].to_be_bytes());
    assert_eq!(&encoded[BLOCK + 16..BLOCK + 20], &rgb[0][1].to_be_bytes());
    assert_eq!(&encoded[BLOCK + 32..BLOCK + 36], &rgb[0][2].to_be_bytes());
    assert!(encoded[BLOCK + 48..].iter().all(|&v| v == 0));
    fixture(&encoded, |p| {
        assert_eq!(decode_fits_linear(p, &stop).unwrap(), (2, 2, rgb.to_vec()));
        let half = DecodeChain::new().decode_path(p).unwrap();
        let DecodedPixels::LinearRec2020F16 { rgba_f16 } = half.pixels else {
            panic!()
        };
        assert_eq!(rgba_f16[4], f16::from_f32(rgb[1][0]).to_bits());
    });
}

#[test]
fn malformed_truncated_and_unsupported_fail_before_large_allocations() {
    let mut truncated = image(8, 2, 2, None, &[], &[1; 4]);
    truncated.truncate(BLOCK + 3);
    for bytes in [
        vec![0; BLOCK],
        truncated,
        image(64, 2, 2, None, &[], &[]),
        image(8, u32::MAX, 0, None, &[], &[]),
        image(8, 9000, 9000, None, &[], &[]),
        image(8, 1, 1, Some(4), &[], &[]),
        image(8, 1, 1, Some(3), &["CTYPE3  = 'WAVELENGTH'"], &[]),
        image(8, 2, 2, None, &["BITPIX  = 32"], &[]),
        image(8, 2, 2, None, &["BSCALE  = NaN"], &[]),
        image(8, 2, 2, None, &["BAYERPAT= 'BAD!'"], &[]),
        image(8, 2, 2, None, &["ROWORDER= 'unknown'"], &[]),
        image(8, 2, 2, None, &["BLANK   = 0"], &[0; 4]),
        image(-32, 1, 1, None, &[], &f32::NAN.to_be_bytes()),
        image(-64, 1, 1, None, &[], &f64::MAX.to_be_bytes()),
    ] {
        fixture(&bytes, |p| {
            assert!(matches!(
                DecodeChain::new().decode_path(p),
                Err(DecodeError::Fits { .. })
            ));
            assert!(decode_fits_linear(p, &AtomicBool::new(false)).is_err());
        });
    }
}

#[test]
fn cancelled_and_invalid_writes_and_io_failures_are_reported() {
    fixture(&image(8, 2, 1, None, &[], &[34, 36]), |p| {
        let stop = AtomicBool::new(false);
        let reader = FitsReader::open(p, &stop).unwrap();
        stop.store(true, Ordering::Release);
        assert!(matches!(
            reader.decode(&stop),
            Err(DecodeError::Fits {
                source: FitsError::Cancelled,
                ..
            })
        ));
    });
    let stop = AtomicBool::new(true);
    let mut dst = vec![];
    let src = [[1., 0., 0.]];
    assert!(write_fits_linear(&mut dst, 1, 1, &src, &stop).is_err());
    assert!(dst.is_empty());
    assert!(matches!(
        decode_fits_linear(Path::new("absent.fits"), &stop),
        Err(DecodeError::Fits {
            source: FitsError::Cancelled,
            ..
        })
    ));
    stop.store(false, Ordering::Release);
    assert!(write_fits_linear(&mut dst, 2, 1, &src, &stop).is_err());
    assert!(dst.is_empty());
    assert!(write_fits_linear(&mut dst, 1, 1, &[[f32::INFINITY; 3]], &stop).is_err());
    let err = write_fits_linear(&mut &mut [0u8; 32][..], 1, 1, &src, &stop).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::WriteZero);
}

#[test]
fn master_keeps_signed_mono_and_common_cards_without_stale_coordinates() {
    let stop = AtomicBool::new(false);
    let load = |filter| {
        let mut obs = FitsObservation::default();
        fixture(
            &image(
                16,
                2,
                1,
                None,
                &["OBJECT  = 'M42'", filter, "CRPIX1  = 2.0", "EXPTIME = 120"],
                &[0; 4],
            ),
            |p| {
                obs = FitsReader::open(p, &stop).unwrap().observation().clone();
            },
        );
        obs
    };
    let mut observation = load("FILTER  = 'Red'");
    observation.intersect(&load("FILTER  = 'Blue'"));
    let mut info = FitsOutput {
        product: FitsProduct::Master,
        observation,
        lights: 2,
        history: vec!["Calibration".into(); 44],
        tan: None,
    };
    let mut bytes = vec![];
    let input = [[-0.007; 3], [1.45; 3]];
    write_fits_image(&mut bytes, 2, 1, &input, &info, &stop).unwrap();
    let header = std::str::from_utf8(&bytes[..2 * BLOCK]).unwrap();
    assert!(header.contains("NAXIS   =                    2") && header.contains("MASTER"));
    assert!(!header.contains("CRPIX1") && !header.contains("FILTER"));
    fixture(&bytes, |p| {
        let reader = FitsReader::open(p, &stop).unwrap();
        assert!(reader.observation().is_mono());
        assert_eq!(reader.observation().value("OBJECT").as_deref(), Some("M42"));
        assert_eq!(reader.decode(&stop).unwrap().2, input);
    });
    info.history.push("line\nbreak".into());
    assert!(write_fits_image(&mut vec![], 2, 1, &input, &info, &stop).is_err());
    info.history.clear();
    assert!(write_fits_image(&mut vec![], 1, 1, &[[0.1, 0.2, 0.3]], &info, &stop).is_err());
    info.product = FitsProduct::Edited;
    let color = [[0.1, 0.2, 0.3]];
    bytes.clear();
    write_fits_image(&mut bytes, 1, 1, &color, &info, &stop).unwrap();
    fixture(&bytes, |p| {
        let reader = FitsReader::open(p, &stop).unwrap();
        assert!(!reader.observation().is_mono());
        assert_eq!(reader.decode(&stop).unwrap().2, color);
    });
}

#[test]
fn supplied_tan_is_written_only_for_a_finite_nonsingular_solution() {
    let stop = AtomicBool::new(false);
    let input = [[0.1; 3]; 4];
    let tan = [1.5, 1.5, 355.2, -42.1, -0.003, 0.0001, 0.0001, 0.003];
    let mut info = FitsOutput {
        tan: Some(tan),
        ..Default::default()
    };
    let mut bytes = Vec::new();
    write_fits_image(&mut bytes, 2, 2, &input, &info, &stop).unwrap();
    let header = std::str::from_utf8(&bytes[..BLOCK]).unwrap();
    assert!(header.contains("RA---TAN") && header.contains("DEC--TAN") && header.contains("CD3_3"));
    fixture(&bytes, |p| {
        let got = FitsReader::open(p, &stop)
            .unwrap()
            .observation()
            .tan()
            .unwrap();
        for (x, y) in got.into_iter().zip(tan) {
            assert!((x - y).abs() < 1e-12);
        }
    });
    for (i, key) in [
        "CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2", "CD1_1", "CD1_2", "CD2_1", "CD2_2",
    ]
    .iter()
    .enumerate()
    {
        let line = header
            .as_bytes()
            .as_chunks::<CARD>()
            .0
            .iter()
            .find(|c| c.starts_with(key.as_bytes()))
            .unwrap();
        let value = std::str::from_utf8(&line[10..])
            .unwrap()
            .trim()
            .parse::<f64>()
            .unwrap();
        assert!((value - tan[i]).abs() < 1e-12);
    }
    for (i, v) in [(0, f64::INFINITY), (2, 360.), (3, -91.), (4, f64::NAN)] {
        let mut bad = tan;
        bad[i] = v;
        info.tan = Some(bad);
        bytes.clear();
        assert!(write_fits_image(&mut bytes, 2, 2, &input, &info, &stop).is_err());
        assert!(bytes.is_empty());
    }
    info.tan = Some([0.; 8]);
    assert!(write_fits_image(&mut bytes, 2, 2, &input, &info, &stop).is_err());
    assert!(bytes.is_empty());
}
