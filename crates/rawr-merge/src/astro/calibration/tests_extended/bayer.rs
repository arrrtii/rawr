use super::*;

#[test]
fn bayer_fits_sensor_space_calibration_removes_hot_pixel_before_demosaic_with_bottom_up_and_offsets()
 {
    let stop = AtomicBool::new(false);
    let dir = ExtTempDir::new("bayer_fits_full");
    let target_srgb = [0.42f32, 0.27f32, 0.16f32];
    let target_rec2020 = SRGB_TO_REC2020.mul_vec(target_srgb);
    let flat_illum = [0.55f32, 0.72f32, 0.34f32];

    for (tag, base_pat, order, h, xoff, yoff, use_u16) in [
        ("RGGB", CfaPattern::RGGB, "TOP-DOWN", 16usize, 0, 0, true),
        ("BGGR", CfaPattern::BGGR, "BOTTOM-UP", 17usize, 1, 1, true),
        ("GRBG", CfaPattern::GRBG, "BOTTOM-UP", 16usize, 1, 0, false),
        ("GBRG", CfaPattern::GBRG, "TOP-DOWN", 15usize, 0, 1, false),
    ] {
        let w = 18usize;
        let cfa = effective_cfa(&base_pat, xoff, yoff);
        let gains = normalized_cfa_vignette(w, h, &cfa);

        let bias = |x: usize, y: usize| 0.02 + ((x * 5 + y * 9) % 7) as f32 * 0.001;
        let dark_curr = |x: usize, y: usize| {
            let glow = 0.015 + 0.0005 * (x as f32 + y as f32);
            if x == 8 && y == 8 { glow + 0.35 } else { glow }
        };
        let flat_dark_curr = |x: usize, _y: usize| 0.006 + 0.0002 * (x as f32);

        let make_plane = |f: &dyn Fn(usize, usize) -> f32| -> Vec<f32> {
            let mut out = vec![0.0f32; w * h];
            for y in 0..h {
                for x in 0..w {
                    out[y * w + x] = f(x, y);
                }
            }
            out
        };

        let dark_p = dir.join(format!("{tag}_{order}_{h}_dark.fits"));
        let fd_p = dir.join(format!("{tag}_{order}_{h}_flatdark.fits"));
        let flat_p = dir.join(format!("{tag}_{order}_{h}_flat.fits"));
        let light_p = dir.join(format!("{tag}_{order}_{h}_light.fits"));

        let dark_plane = make_plane(&|x, y| bias(x, y) + dark_curr(x, y));
        let fd_plane = make_plane(&|x, y| bias(x, y) + flat_dark_curr(x, y));
        let flat_plane = make_plane(&|x, y| {
            let c = cfa.color_at(x, y) as usize;
            bias(x, y) + flat_dark_curr(x, y) + gains[y * w + x] * flat_illum[c]
        });
        let light_plane = make_plane(&|x, y| {
            let c = cfa.color_at(x, y) as usize;
            bias(x, y) + dark_curr(x, y) + gains[y * w + x] * target_srgb[c]
        });

        let write = |p: &Path, plane: &[f32], row_order: &str| {
            let spec = BayerFitsSpec {
                w: w as u32,
                h: h as u32,
                tag,
                order: row_order,
                xoff: xoff as i32,
                yoff: yoff as i32,
            };
            if use_u16 {
                write_bayer_fits_u16(p, spec, plane);
            } else {
                write_bayer_fits_f32(p, spec, &[], plane);
            }
        };

        // Mix TOP-DOWN dark with BOTTOM-UP light/flat to verify canonical top-down alignment.
        write(&dark_p, &dark_plane, "TOP-DOWN");
        write(&fd_p, &fd_plane, order);
        write(&flat_p, &flat_plane, order);
        write(&light_p, &light_plane, order);

        let masters = Masters::build_groups(
            Groups {
                darks: std::slice::from_ref(&dark_p),
                flats: std::slice::from_ref(&flat_p),
                bias: &[],
                flat_darks: std::slice::from_ref(&fd_p),
                cosmetic: false,
            },
            &stop,
            |_| {},
        )
        .unwrap();
        assert!(masters.has_dark());
        assert!(masters.has_flat());
        assert!(masters.has_flat_dark());
        assert!(!masters.has_bias());

        let (cal, ori) = masters.load(&light_p, &stop).unwrap();
        assert_eq!(ori, Orientation::Normal);
        assert_eq!((cal.width, cal.height), (w as u32, h as u32));
        for y in 0..h {
            for x in 0..w {
                let px = cal.get(x as u32, y as u32);
                for c in 0..3 {
                    assert!(
                        (px[c] - target_rec2020[c]).abs() < 2e-4,
                        "tag={tag} order={order} h={h} at ({x},{y}) ch {c}: got {px:?}, expected {target_rec2020:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn bayer_fits_preserves_rec2020_colorspace_and_signed_negative_residuals() {
    let stop = AtomicBool::new(false);
    let dir = ExtTempDir::new("bayer_signed");
    let (w, h) = (10usize, 10usize);
    let cfa = CfaPattern::RGGB;

    let dark_p = dir.join("dark.fits");
    let light_p = dir.join("light.fits");

    // Signed negative residual (-0.015) across all channels when light < dark.
    let dark_vals = vec![0.05f32; w * h];
    let light_vals = vec![0.035f32; w * h];
    let spec = BayerFitsSpec {
        w: w as u32,
        h: h as u32,
        tag: "RGGB",
        order: "TOP-DOWN",
        xoff: 0,
        yoff: 0,
    };
    write_bayer_fits_f32(&dark_p, spec, &["COLORSPC= 'Rec.2020'"], &dark_vals);
    write_bayer_fits_f32(&light_p, spec, &["COLORSPC= 'Rec.2020'"], &light_vals);

    let masters = Masters::build_groups(
        Groups {
            darks: &[dark_p],
            ..Default::default()
        },
        &stop,
        |_| {},
    )
    .unwrap();
    let (cal, _) = masters.load(&light_p, &stop).unwrap();
    for px in &cal.rgb {
        for c in 0..3 {
            assert!(
                (px[c] - (-0.015)).abs() < 1e-5,
                "expected signed -0.015 residual in Rec.2020 Bayer FITS, got {px:?}"
            );
        }
    }

    // Verify calibrated RAW also preserves negative residuals around zero.
    let mut store = HashMap::new();
    let rd = PathBuf::from("d.raw");
    let rl = PathBuf::from("l.raw");
    store.insert(
        rd.clone(),
        make_raw_with_levels(8, 8, cfa.clone(), vec![600; 64], BLACK, WHITE),
    );
    store.insert(
        rl.clone(),
        make_raw_with_levels(8, 8, cfa, vec![580; 64], BLACK, WHITE),
    );
    let raw_masters = Masters::build_groups_with(
        Groups {
            darks: &[rd],
            ..Default::default()
        },
        &stop,
        |_| {},
        map_loader(&store),
    )
    .unwrap();
    let (raw_cal, _) = raw_masters
        .load_with(&rl, &stop, map_loader(&store))
        .unwrap();
    let expected = -20.0 / SPAN;
    for px in &raw_cal.rgb {
        for c in 0..3 {
            assert!(
                (px[c] - expected).abs() < 1e-5,
                "expected negative calibrated RAW residual {expected}, got {px:?}"
            );
        }
    }
}

#[test]
fn scaled_and_signed_16bit_bayer_fits_and_raw_vs_fits_domain_rejection() {
    let stop = AtomicBool::new(false);
    let dir = ExtTempDir::new("scaled_signed_domain");
    let (w, h) = (8usize, 8usize);
    let cfa = CfaPattern::RGGB;

    // 1. Signed 16-bit Bayer FITS (BZERO = 0, negative raw i16 samples) with BSCALE = 2.0.
    let write_scaled_i16 = |path: &Path, scale: f64, zero: f64, vals: &[i16]| {
        let raw: Vec<u8> = vals.iter().copied().flat_map(i16::to_be_bytes).collect();
        let c_s = format!("BSCALE  = {scale}");
        let c_z = format!("BZERO   = {zero}");
        write_custom_fits(
            path,
            16,
            w as u32,
            h as u32,
            None,
            &[
                "BAYERPAT= 'RGGB'",
                "ROWORDER= 'TOP-DOWN'",
                "COLORSPC= 'Rec.2020'",
                &c_s,
                &c_z,
            ],
            &raw,
        );
    };

    let dark_p = dir.join("signed_dark.fits");
    let light_p = dir.join("signed_light.fits");
    // Dark physical value: (-2000 * 2 + 0) / 65535; Light physical value: (-2500 * 2 + 0) / 65535
    // Difference = -1000 / 65535 (negative residual!).
    write_scaled_i16(&dark_p, 2.0, 0.0, &vec![-2000i16; w * h]);
    write_scaled_i16(&light_p, 2.0, 0.0, &vec![-2500i16; w * h]);

    let masters = Masters::build_groups(
        Groups {
            darks: &[dark_p],
            ..Default::default()
        },
        &stop,
        |_| {},
    )
    .unwrap();
    let (cal, _) = masters.load(&light_p, &stop).unwrap();
    let expected = -1000.0 / 65535.0;
    for px in &cal.rgb {
        for c in 0..3 {
            assert!(
                (px[c] - expected).abs() < 1e-6,
                "signed scaled 16-bit Bayer FITS mismatch: got {px:?}, expected {expected}"
            );
        }
    }

    // 2. Uncalibrated Bayer FITS (Masters::default()) preserves signed negative pixels.
    let (uncal, _) = Masters::default().load(&light_p, &stop).unwrap();
    let uncal_expected = -5000.0 / 65535.0;
    for px in &uncal.rgb {
        for c in 0..3 {
            assert!((px[c] - uncal_expected).abs() < 1e-6, "{px:?}");
        }
    }

    // 3. Camera RAW mosaic masters reject Bayer FITS and Mono FITS lights with FormatMismatch.
    let mut store = HashMap::new();
    let raw_dark = PathBuf::from("d.raw");
    store.insert(
        raw_dark.clone(),
        make_raw_with_levels(
            w as u32,
            h as u32,
            cfa.clone(),
            vec![600; w * h],
            BLACK,
            WHITE,
        ),
    );
    let raw_masters = Masters::build_groups_with(
        Groups {
            darks: &[raw_dark],
            ..Default::default()
        },
        &stop,
        |_| {},
        map_loader(&store),
    )
    .unwrap();

    let err_bayer = raw_masters
        .load_with(&light_p, &stop, |_, _, _| {
            Ok(LoadedFrame::FitsBayer {
                frame: fits_sensor::FitsBayerFrame {
                    width: w as u32,
                    height: h as u32,
                    samples: vec![0.2; w * h],
                    cfa: cfa.clone(),
                    rec2020: false,
                },
                signature: loader::FrameSignature {
                    width: w as u32,
                    height: h as u32,
                    camera_make: String::new(),
                    camera_model: String::new(),
                    domain: loader::FrameDomain::FitsBayer(cfa.clone()),
                },
                orientation: Orientation::Normal,
            })
        })
        .unwrap_err();
    assert!(matches!(
        err_bayer,
        CalibrationError::FormatMismatch {
            expected: "RAW mosaic",
            actual: "Bayer FITS",
            ..
        }
    ));

    let err_mono = raw_masters
        .load_with(&light_p, &stop, |_, _, _| {
            Ok(LoadedFrame::FitsMono {
                frame: fits_sensor::FitsMonoFrame {
                    width: w as u32,
                    height: h as u32,
                    samples: vec![0.2; w * h],
                },
                signature: loader::FrameSignature {
                    width: w as u32,
                    height: h as u32,
                    camera_make: String::new(),
                    camera_model: String::new(),
                    domain: loader::FrameDomain::FitsMono,
                },
                orientation: Orientation::Normal,
            })
        })
        .unwrap_err();
    assert!(matches!(
        err_mono,
        CalibrationError::FormatMismatch {
            expected: "RAW mosaic",
            actual: "Monochrome FITS",
            ..
        }
    ));
}
