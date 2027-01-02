use super::*;
use rawr_decode::{DecodeChain, DssTiffError};

struct DssTiffSpec<'a> {
    width: u32,
    height: u32,
    orientation: u16,
    software: Option<&'a str>,
    description: Option<&'a str>,
    settings_applied: Option<u32>,
    make: Option<&'a str>,
    model: Option<&'a str>,
}

impl Default for DssTiffSpec<'_> {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            orientation: 1,
            software: Some("DeepSkyStacker 5.1.10"),
            description: Some("Picture saved with settings embedded."),
            settings_applied: Some(0),
            make: None,
            model: None,
        }
    }
}

/// Writes a classic little-endian 16-bit RGB uncompressed TIFF with configurable tags.
fn write_rgb16_tiff(path: &Path, spec: &DssTiffSpec<'_>, pixels: &[[u16; 3]]) {
    let mut strip = Vec::with_capacity(pixels.len() * 6);
    for &[r, g, b] in pixels {
        strip.extend_from_slice(&r.to_le_bytes());
        strip.extend_from_slice(&g.to_le_bytes());
        strip.extend_from_slice(&b.to_le_bytes());
    }
    write_rgb16_tiff_raw_strip(path, spec, &strip);
}

fn write_rgb16_tiff_raw_strip(path: &Path, spec: &DssTiffSpec<'_>, strip: &[u8]) {
    enum Val {
        Short(Vec<u16>),
        Long(Vec<u32>),
        Ascii(Vec<u8>),
    }

    let mut entries: Vec<(u16, Val)> = vec![
        (256, Val::Long(vec![spec.width])),
        (257, Val::Long(vec![spec.height])),
        (258, Val::Short(vec![16, 16, 16])),
        (259, Val::Short(vec![1])),
        (262, Val::Short(vec![2])),
        (273, Val::Long(vec![0])),
        (274, Val::Short(vec![spec.orientation])),
        (277, Val::Short(vec![3])),
        (278, Val::Long(vec![spec.height])),
        (279, Val::Long(vec![strip.len() as u32])),
        (284, Val::Short(vec![1])),
    ];
    if let Some(desc) = spec.description {
        let mut b = desc.as_bytes().to_vec();
        b.push(0);
        entries.push((270, Val::Ascii(b)));
    }
    if let Some(make) = spec.make {
        let mut b = make.as_bytes().to_vec();
        b.push(0);
        entries.push((271, Val::Ascii(b)));
    }
    if let Some(model) = spec.model {
        let mut b = model.as_bytes().to_vec();
        b.push(0);
        entries.push((272, Val::Ascii(b)));
    }
    if let Some(sw) = spec.software {
        let mut b = sw.as_bytes().to_vec();
        b.push(0);
        entries.push((305, Val::Ascii(b)));
    }
    if let Some(applied) = spec.settings_applied {
        entries.push((50003, Val::Long(vec![applied])));
    }
    entries.sort_by_key(|(t, _)| *t);

    let count = entries.len() as u16;
    let ifd_size = 2 + (count as usize) * 12 + 4;
    let mut out = Vec::new();
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    let table_start = out.len();
    out.resize(table_start + ifd_size - 2, 0);

    let strip_offset = out.len() as u32;
    out.extend_from_slice(strip);
    if let Some((_, val)) = entries.iter_mut().find(|(t, _)| *t == 273) {
        *val = Val::Long(vec![strip_offset]);
    }

    for (idx, (tag, val)) in entries.iter().enumerate() {
        let (ty, n, raw) = match val {
            Val::Short(vs) => {
                let mut b = Vec::with_capacity(vs.len() * 2);
                for &v in vs {
                    b.extend_from_slice(&v.to_le_bytes());
                }
                (3u16, vs.len() as u32, b)
            }
            Val::Long(vs) => {
                let mut b = Vec::with_capacity(vs.len() * 4);
                for &v in vs {
                    b.extend_from_slice(&v.to_le_bytes());
                }
                (4u16, vs.len() as u32, b)
            }
            Val::Ascii(b) => (2u16, b.len() as u32, b.clone()),
        };
        let mut field = [0u8; 4];
        if raw.len() <= 4 {
            field[..raw.len()].copy_from_slice(&raw);
        } else {
            if out.len() % 2 == 1 {
                out.push(0);
            }
            let off = out.len() as u32;
            out.extend_from_slice(&raw);
            field = off.to_le_bytes();
        }
        let pos = table_start + idx * 12;
        out[pos..pos + 2].copy_from_slice(&tag.to_le_bytes());
        out[pos + 2..pos + 4].copy_from_slice(&ty.to_le_bytes());
        out[pos + 4..pos + 8].copy_from_slice(&n.to_le_bytes());
        out[pos + 8..pos + 12].copy_from_slice(&field);
    }

    fs::write(path, out).unwrap();
}

#[test]
fn astro_loader_decodes_dss_embedded_rgb16_linearly_preserving_codes_and_orientation() {
    let dir = ExtTempDir::new("dss_embedded_load");
    let stop = AtomicBool::new(false);
    let path = dir.join("dss_embedded.tif");

    // Dense adjacent 16-bit codes across deep shadows, midtones, and highlights.
    let mut pixels = Vec::with_capacity(64);
    for i in 0u16..32 {
        pixels.push([i, i + 10, i + 100]);
    }
    for i in 0u16..32 {
        let base = 32_768 + i;
        pixels.push([base, base, base]);
    }
    let spec = DssTiffSpec {
        width: 8,
        height: 8,
        orientation: 1,
        ..Default::default()
    };
    write_rgb16_tiff(&path, &spec, &pixels);

    let (frame, orientation) = Masters::default().load(&path, &stop).unwrap();
    assert_eq!((frame.width, frame.height), (8, 8));
    assert_eq!(orientation, Orientation::Normal);

    for (idx, (&[r, g, b], &actual)) in pixels.iter().zip(frame.rgb.iter()).enumerate() {
        let expected = SRGB_TO_REC2020.mul_vec([
            f32::from(r) / 65_535.0,
            f32::from(g) / 65_535.0,
            f32::from(b) / 65_535.0,
        ]);
        for c in 0..3 {
            assert!(
                (actual[c] - expected[c]).abs() < 1e-7,
                "pixel {idx} ch {c}: got {} expected {}",
                actual[c],
                expected[c]
            );
        }
    }

    // All 32 consecutive midtone codes around 32768 must remain strictly distinct (f16 would collapse them).
    for k in 33..64 {
        assert!(
            frame.rgb[k][0] > frame.rgb[k - 1][0],
            "adjacent 16-bit midtone code collapsed at index {k}"
        );
    }

    // Non-normal orientation is preserved alongside native unrotated dimensions.
    let rot_path = dir.join("dss_embedded_rot.tif");
    let rot_spec = DssTiffSpec {
        width: 8,
        height: 4,
        orientation: 6,
        ..Default::default()
    };
    write_rgb16_tiff(&rot_path, &rot_spec, &pixels[..32]);
    let (rot_frame, rot_ori) = Masters::default().load(&rot_path, &stop).unwrap();
    assert_eq!((rot_frame.width, rot_frame.height), (8, 4));
    assert_eq!(rot_ori, Orientation::Rotate90Cw);
}

#[test]
fn astro_loader_keeps_applied_dss_and_ordinary_rgb16_tiffs_on_standard_path() {
    let dir = ExtTempDir::new("dss_applied_vs_ordinary");
    let stop = AtomicBool::new(false);
    let pixels = vec![
        [1024, 8192, 32768],
        [2048, 16384, 49152],
        [0, 0, 0],
        [65535; 3],
    ];

    let applied_path = dir.join("dss_applied.tif");
    write_rgb16_tiff(
        &applied_path,
        &DssTiffSpec {
            width: 2,
            height: 2,
            description: Some("Picture saved with settings applied."),
            settings_applied: Some(1),
            ..Default::default()
        },
        &pixels,
    );

    let ordinary_path = dir.join("ordinary_16bit.tif");
    write_rgb16_tiff(
        &ordinary_path,
        &DssTiffSpec {
            width: 2,
            height: 2,
            software: None,
            description: None,
            settings_applied: None,
            ..Default::default()
        },
        &pixels,
    );

    let chain = DecodeChain::new();
    for path in [&applied_path, &ordinary_path] {
        let (astro_frame, _) = Masters::default().load(path, &stop).unwrap();
        let std_decoded = chain.decode_path(path).unwrap();
        let std_frame = LinearFrame::from_decoded(&std_decoded).unwrap();
        assert_eq!(astro_frame.rgb, std_frame.rgb);
    }
}

#[test]
fn astro_calibration_roundtrip_with_dss_embedded_rgb16_tiffs() {
    let dir = ExtTempDir::new("dss_calibration");
    let stop = AtomicBool::new(false);
    let (w, h) = (8u32, 6u32);
    let n = (w * h) as usize;

    let bias_srgb = [0.04f32, 0.03, 0.05];
    let dark_curr = [0.02f32, 0.025, 0.015];
    let flat_illum = [0.55f32, 0.50, 0.45];
    let scene_srgb = [0.35f32, 0.22, 0.14];

    let raw_vig: Vec<f32> = (0..n)
        .map(|i| vignette(i % w as usize, i / w as usize, w as usize, h as usize))
        .collect();
    let vig_mean = raw_vig.iter().copied().map(f64::from).sum::<f64>() as f32 / n as f32;
    let vig: Vec<f32> = raw_vig.iter().map(|&v| v / vig_mean).collect();

    let to_u16 = |rgb: [f32; 3]| -> [u16; 3] {
        std::array::from_fn(|c| (rgb[c] * 65_535.0).round().clamp(0.0, 65_535.0) as u16)
    };

    let bias_px: Vec<[u16; 3]> = (0..n).map(|_| to_u16(bias_srgb)).collect();
    let dark_px: Vec<[u16; 3]> = (0..n)
        .map(|_| to_u16(std::array::from_fn(|c| bias_srgb[c] + dark_curr[c])))
        .collect();
    let flat_px: Vec<[u16; 3]> = (0..n)
        .map(|i| {
            to_u16(std::array::from_fn(|c| {
                bias_srgb[c] + vig[i] * flat_illum[c]
            }))
        })
        .collect();
    let light_px: Vec<[u16; 3]> = (0..n)
        .map(|i| {
            to_u16(std::array::from_fn(|c| {
                bias_srgb[c] + dark_curr[c] + vig[i] * scene_srgb[c]
            }))
        })
        .collect();

    let spec = DssTiffSpec {
        width: w,
        height: h,
        make: Some("Canon"),
        model: Some("EOS Ra"),
        ..Default::default()
    };
    let bias_p = dir.join("bias.tif");
    let dark_p = dir.join("dark.tif");
    let flat_p = dir.join("flat.tif");
    let light_p = dir.join("light.tif");
    write_rgb16_tiff(&bias_p, &spec, &bias_px);
    write_rgb16_tiff(&dark_p, &spec, &dark_px);
    write_rgb16_tiff(&flat_p, &spec, &flat_px);
    write_rgb16_tiff(&light_p, &spec, &light_px);

    let masters = Masters::build(
        std::slice::from_ref(&dark_p),
        std::slice::from_ref(&flat_p),
        std::slice::from_ref(&bias_p),
        &stop,
        |_| {},
    )
    .unwrap();
    let (cal, ori) = masters.load(&light_p, &stop).unwrap();
    assert_eq!(ori, Orientation::Normal);

    let expected_rec = SRGB_TO_REC2020.mul_vec(scene_srgb);
    for (idx, px) in cal.rgb.iter().enumerate() {
        for c in 0..3 {
            assert!(
                (px[c] - expected_rec[c]).abs() < 2e-4,
                "calibrated DSS pixel {idx} ch {c}: got {:?}, expected {expected_rec:?}",
                px
            );
        }
    }

    // Mismatched camera model in DSS TIFF triggers typed MetadataMismatch.
    let other_cam_p = dir.join("other_cam.tif");
    write_rgb16_tiff(
        &other_cam_p,
        &DssTiffSpec {
            width: w,
            height: h,
            make: Some("Canon"),
            model: Some("EOS R5"),
            ..Default::default()
        },
        &light_px,
    );
    let err = masters.load(&other_cam_p, &stop).unwrap_err();
    assert!(matches!(err, CalibrationError::MetadataMismatch { .. }));
}

#[test]
fn astro_loader_rejects_oversized_truncated_and_cancelled_dss_tiffs_cleanly() {
    let dir = ExtTempDir::new("dss_bounds");
    let stop = AtomicBool::new(false);

    // 1. 72 MP DSS embedded TIFF (> 64 MP Astro cap, no pixel payload) -> ImageTooLarge pre-alloc.
    let oversized_p = dir.join("oversized_dss.tif");
    write_rgb16_tiff_raw_strip(
        &oversized_p,
        &DssTiffSpec {
            width: 9000,
            height: 8000,
            ..Default::default()
        },
        &[],
    );
    let err = Masters::default().load(&oversized_p, &stop).unwrap_err();
    assert!(
        matches!(
            err,
            CalibrationError::ImageTooLarge {
                width: 9000,
                height: 8000,
                pixels: 72_000_000,
                max_pixels: MAX_PIXELS,
                ..
            }
        ),
        "expected ImageTooLarge, got {err:?}"
    );

    // 2. Truncated DSS embedded TIFF -> typed Decode(DssTiff(Truncated)).
    let trunc_p = dir.join("truncated_dss.tif");
    write_rgb16_tiff_raw_strip(
        &trunc_p,
        &DssTiffSpec {
            width: 4,
            height: 4,
            ..Default::default()
        },
        &[0u8; 6],
    );
    let err = Masters::default().load(&trunc_p, &stop).unwrap_err();
    assert!(
        matches!(
            err,
            CalibrationError::Decode {
                role: FrameRole::Light,
                source: DecodeError::DssTiff {
                    source: DssTiffError::Truncated,
                    ..
                },
                ..
            }
        ),
        "expected Decode(DssTiff(Truncated)), got {err:?}"
    );

    // 3. Pre-cancelled load aborts immediately with CalibrationError::Cancelled.
    let cancelled = AtomicBool::new(true);
    let err = Masters::default().load(&trunc_p, &cancelled).unwrap_err();
    assert!(matches!(err, CalibrationError::Cancelled));
}
