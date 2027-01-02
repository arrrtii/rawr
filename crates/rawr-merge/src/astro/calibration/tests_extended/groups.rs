use super::*;

#[test]
fn flat_darks_prevent_double_bias_across_all_group_combinations_and_iso_splits() {
    let stop = AtomicBool::new(false);
    let (w, h) = (16usize, 16usize);
    let cfa = CfaPattern::RGGB;
    let gains = normalized_cfa_vignette(w, h, &cfa);
    let target = [0.45f32, 0.30f32, 0.20f32];
    let flat_illum = [7000.0f32, 9500.0f32, 5500.0f32];

    let bias_fn = |x: usize, y: usize| BLACK + 18.0 + ((x + y) % 5) as f32;
    let flat_dark_curr = |x: usize, _y: usize| 280.0 + 1.5 * x as f32;
    let light_dark_curr = |_x: usize, y: usize| 650.0 + 2.0 * y as f32;

    // 1. All four roles present (darks + flats + flat_darks + bias):
    //    flat_darks calibrates flats (NOT double-subtracting bias!), darks calibrates lights.
    {
        let mut store = HashMap::new();
        let bp = PathBuf::from("bias.raw");
        let fdp = PathBuf::from("flat_dark.raw");
        let fp = PathBuf::from("flat.raw");
        let dp = PathBuf::from("dark.raw");
        let lp = PathBuf::from("light.raw");

        store.insert(
            bp.clone(),
            make_raw_with_levels(
                w as u32,
                h as u32,
                cfa.clone(),
                synth_u16(w, h, bias_fn),
                BLACK,
                WHITE,
            ),
        );
        store.insert(
            fdp.clone(),
            make_raw_with_levels(
                w as u32,
                h as u32,
                cfa.clone(),
                synth_u16(w, h, |x, y| bias_fn(x, y) + flat_dark_curr(x, y)),
                BLACK,
                WHITE,
            ),
        );
        store.insert(
            fp.clone(),
            make_raw_with_levels(
                w as u32,
                h as u32,
                cfa.clone(),
                synth_u16(w, h, |x, y| {
                    let c = cfa.color_at(x, y) as usize;
                    bias_fn(x, y) + flat_dark_curr(x, y) + gains[y * w + x] * flat_illum[c]
                }),
                BLACK,
                WHITE,
            ),
        );
        store.insert(
            dp.clone(),
            make_raw_with_levels(
                w as u32,
                h as u32,
                cfa.clone(),
                synth_u16(w, h, |x, y| bias_fn(x, y) + light_dark_curr(x, y)),
                BLACK,
                WHITE,
            ),
        );
        store.insert(
            lp.clone(),
            make_raw_with_levels(
                w as u32,
                h as u32,
                cfa.clone(),
                synth_u16(w, h, |x, y| {
                    let c = cfa.color_at(x, y) as usize;
                    bias_fn(x, y) + light_dark_curr(x, y) + gains[y * w + x] * target[c] * SPAN
                }),
                BLACK,
                WHITE,
            ),
        );

        let mut progress_count = 0usize;
        let masters = Masters::build_groups_with(
            Groups {
                darks: &[dp],
                flats: &[fp],
                bias: &[bp],
                flat_darks: &[fdp],
                cosmetic: false,
            },
            &stop,
            |_| progress_count += 1,
            map_loader(&store),
        )
        .unwrap();
        assert_eq!(progress_count, 4);
        assert!(
            masters.has_dark()
                && masters.has_flat()
                && masters.has_flat_dark()
                && masters.has_bias()
        );

        let (cal, _) = masters.load_with(&lp, &stop, map_loader(&store)).unwrap();
        for px in &cal.rgb {
            for c in 0..3 {
                assert!(
                    (px[c] - target[c]).abs() < 2e-3,
                    "all-roles flat-dark bias leak: got {px:?}, expected {target:?}"
                );
            }
        }
    }

    // 2. flats + flat_darks + bias (NO light darks):
    //    flat_darks calibrates flats; bias calibrates lights!
    {
        let mut store = HashMap::new();
        let bp = PathBuf::from("bias.raw");
        let fdp = PathBuf::from("flat_dark.raw");
        let fp = PathBuf::from("flat.raw");
        let lp = PathBuf::from("light.raw");

        store.insert(
            bp.clone(),
            make_raw_with_levels(
                w as u32,
                h as u32,
                cfa.clone(),
                synth_u16(w, h, bias_fn),
                BLACK,
                WHITE,
            ),
        );
        store.insert(
            fdp.clone(),
            make_raw_with_levels(
                w as u32,
                h as u32,
                cfa.clone(),
                synth_u16(w, h, |x, y| bias_fn(x, y) + flat_dark_curr(x, y)),
                BLACK,
                WHITE,
            ),
        );
        store.insert(
            fp.clone(),
            make_raw_with_levels(
                w as u32,
                h as u32,
                cfa.clone(),
                synth_u16(w, h, |x, y| {
                    let c = cfa.color_at(x, y) as usize;
                    bias_fn(x, y) + flat_dark_curr(x, y) + gains[y * w + x] * flat_illum[c]
                }),
                BLACK,
                WHITE,
            ),
        );
        store.insert(
            lp.clone(),
            make_raw_with_levels(
                w as u32,
                h as u32,
                cfa.clone(),
                synth_u16(w, h, |x, y| {
                    let c = cfa.color_at(x, y) as usize;
                    bias_fn(x, y) + gains[y * w + x] * target[c] * SPAN
                }),
                BLACK,
                WHITE,
            ),
        );

        let masters = Masters::build_groups_with(
            Groups {
                darks: &[],
                flats: &[fp],
                bias: &[bp],
                flat_darks: &[fdp],
                cosmetic: false,
            },
            &stop,
            |_| {},
            map_loader(&store),
        )
        .unwrap();
        let (cal, _) = masters.load_with(&lp, &stop, map_loader(&store)).unwrap();
        for px in &cal.rgb {
            for c in 0..3 {
                assert!(
                    (px[c] - target[c]).abs() < 2e-3,
                    "flats+flat_darks+bias mismatch: got {px:?}, expected {target:?}"
                );
            }
        }
    }

    // 3. Cross-ISO RAW session: flats + flat_darks at black=512; darks + lights at black=2048.
    {
        let mut store = HashMap::new();
        let fdp = PathBuf::from("fd_iso100.raw");
        let fp = PathBuf::from("f_iso100.raw");
        let dp = PathBuf::from("d_iso1600.raw");
        let lp = PathBuf::from("l_iso1600.raw");
        let hi_black = 2048.0f32;
        let hi_span = WHITE - hi_black;

        store.insert(
            fdp.clone(),
            make_raw_with_levels(
                w as u32,
                h as u32,
                cfa.clone(),
                synth_u16(w, h, |x, y| BLACK + flat_dark_curr(x, y)),
                BLACK,
                WHITE,
            ),
        );
        store.insert(
            fp.clone(),
            make_raw_with_levels(
                w as u32,
                h as u32,
                cfa.clone(),
                synth_u16(w, h, |x, y| {
                    let c = cfa.color_at(x, y) as usize;
                    BLACK + flat_dark_curr(x, y) + gains[y * w + x] * flat_illum[c]
                }),
                BLACK,
                WHITE,
            ),
        );
        store.insert(
            dp.clone(),
            make_raw_with_levels(
                w as u32,
                h as u32,
                cfa.clone(),
                synth_u16(w, h, |x, y| hi_black + light_dark_curr(x, y)),
                hi_black,
                WHITE,
            ),
        );
        store.insert(
            lp.clone(),
            make_raw_with_levels(
                w as u32,
                h as u32,
                cfa,
                synth_u16(w, h, |x, y| {
                    let c = CfaPattern::RGGB.color_at(x, y) as usize;
                    hi_black + light_dark_curr(x, y) + gains[y * w + x] * target[c] * hi_span
                }),
                hi_black,
                WHITE,
            ),
        );

        let masters = Masters::build_groups_with(
            Groups {
                darks: &[dp],
                flats: &[fp],
                bias: &[],
                flat_darks: &[fdp],
                cosmetic: false,
            },
            &stop,
            |_| {},
            map_loader(&store),
        )
        .unwrap();
        let (cal, _) = masters.load_with(&lp, &stop, map_loader(&store)).unwrap();
        for px in &cal.rgb {
            for c in 0..3 {
                assert!(
                    (px[c] - target[c]).abs() < 2e-3,
                    "cross-ISO flat-dark mismatch: got {px:?}, expected {target:?}"
                );
            }
        }
    }
}

#[test]
fn invalid_groups_and_incompatible_cfa_or_mono_domains_are_rejected() {
    let stop = AtomicBool::new(false);
    let dir = ExtTempDir::new("invalid_groups");

    // 1. Flat darks without flats -> InvalidGroup with zero progress callbacks.
    let fd_dummy = dir.join("flat_dark.fits");
    let mut hits = 0usize;
    let err = Masters::build_groups(
        Groups {
            flat_darks: std::slice::from_ref(&fd_dummy),
            ..Default::default()
        },
        &stop,
        |_| hits += 1,
    )
    .unwrap_err();
    assert!(
        matches!(err, CalibrationError::InvalidGroup { .. }),
        "{err:?}"
    );
    assert_eq!(hits, 0);

    // Also invalid when darks are present but flats are still empty.
    let err = Masters::build_groups(
        Groups {
            darks: std::slice::from_ref(&fd_dummy),
            flat_darks: std::slice::from_ref(&fd_dummy),
            ..Default::default()
        },
        &stop,
        |_| hits += 1,
    )
    .unwrap_err();
    assert!(
        matches!(err, CalibrationError::InvalidGroup { .. }),
        "{err:?}"
    );
    assert_eq!(hits, 0);

    // Empty group with cosmetic: true is a harmless empty Masters.
    let empty = Masters::build_groups(
        Groups {
            cosmetic: true,
            ..Default::default()
        },
        &stop,
        |_| {},
    )
    .unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.cosmetic_pixel_count(), 0);

    // Build test FITS in each incompatible domain (all same 8x8 dimensions!).
    let rggb_p = dir.join("rggb.fits");
    let rggb_xoff_p = dir.join("rggb_xoff1.fits");
    let bggr_p = dir.join("bggr.fits");
    let mono_p = dir.join("mono.fits");
    let rgb_p = dir.join("rgb.fits");
    let flat_dark_too_bright = dir.join("fd_bright.fits");
    let flat_dim = dir.join("flat_dim.fits");

    let spec_8 = |tag, xoff| BayerFitsSpec {
        w: 8,
        h: 8,
        tag,
        order: "TOP-DOWN",
        xoff,
        yoff: 0,
    };
    write_bayer_fits_f32(&rggb_p, spec_8("RGGB", 0), &[], &vec![0.3; 64]);
    write_bayer_fits_f32(&rggb_xoff_p, spec_8("RGGB", 1), &[], &vec![0.3; 64]);
    write_bayer_fits_f32(&bggr_p, spec_8("BGGR", 0), &[], &vec![0.3; 64]);
    write_mono_fits_f32(&mono_p, 8, 8, "BOTTOM-UP", &vec![0.3; 64]);
    let mut rgb_f = File::create(&rgb_p).unwrap();
    write_fits_linear(&mut rgb_f, 8, 8, &vec![[0.3; 3]; 64], &stop).unwrap();
    write_bayer_fits_f32(
        &flat_dark_too_bright,
        spec_8("RGGB", 0),
        &[],
        &vec![0.5; 64],
    );
    write_bayer_fits_f32(&flat_dim, spec_8("RGGB", 0), &[], &vec![0.4; 64]);

    // 2. Flat darker than flat dark -> InvalidFlat.
    let err = Masters::build_groups(
        Groups {
            flats: &[flat_dim],
            flat_darks: &[flat_dark_too_bright],
            ..Default::default()
        },
        &stop,
        |_| {},
    )
    .unwrap_err();
    assert!(
        matches!(err, CalibrationError::InvalidFlat { .. }),
        "{err:?}"
    );

    // 3. Bayer RGGB master rejects BGGR and shifted-offset GRBG with CfaMismatch.
    let rggb_masters = Masters::build_groups(
        Groups {
            darks: std::slice::from_ref(&rggb_p),
            ..Default::default()
        },
        &stop,
        |_| {},
    )
    .unwrap();
    assert!(matches!(
        rggb_masters.load(&bggr_p, &stop),
        Err(CalibrationError::CfaMismatch { .. })
    ));
    assert!(matches!(
        rggb_masters.load(&rggb_xoff_p, &stop),
        Err(CalibrationError::CfaMismatch { .. })
    ));

    // 4. Bayer FITS must never mix with Mono FITS or 3-plane RGB FITS.
    assert!(matches!(
        rggb_masters.load(&mono_p, &stop),
        Err(CalibrationError::FormatMismatch {
            expected: "Bayer FITS",
            actual: "Monochrome FITS",
            ..
        })
    ));
    assert!(matches!(
        rggb_masters.load(&rgb_p, &stop),
        Err(CalibrationError::FormatMismatch {
            expected: "Bayer FITS",
            actual: "Linear RGB",
            ..
        })
    ));

    // 5. Mono FITS must never mix with Bayer FITS or 3-plane RGB FITS.
    let mono_masters = Masters::build_groups(
        Groups {
            darks: std::slice::from_ref(&mono_p),
            ..Default::default()
        },
        &stop,
        |_| {},
    )
    .unwrap();
    assert!(matches!(
        mono_masters.load(&rggb_p, &stop),
        Err(CalibrationError::FormatMismatch {
            expected: "Monochrome FITS",
            actual: "Bayer FITS",
            ..
        })
    ));
    assert!(matches!(
        mono_masters.load(&rgb_p, &stop),
        Err(CalibrationError::FormatMismatch {
            expected: "Monochrome FITS",
            actual: "Linear RGB",
            ..
        })
    ));

    // 6. Flat dark with mismatched Bayer pattern inside build_groups reports FrameRole::Flat.
    let err = Masters::build_groups(
        Groups {
            flats: std::slice::from_ref(&bggr_p),
            flat_darks: std::slice::from_ref(&rggb_p),
            ..Default::default()
        },
        &stop,
        |_| {},
    )
    .unwrap_err();
    assert!(matches!(
        err,
        CalibrationError::CfaMismatch {
            role: FrameRole::Flat,
            ..
        }
    ));

    // 7. RAW flat + flat_dark black-level mismatch -> MetadataMismatch.
    let mut store = HashMap::new();
    let fdp = PathBuf::from("fd.raw");
    let fp = PathBuf::from("f.raw");
    store.insert(
        fdp.clone(),
        make_raw_with_levels(8, 8, CfaPattern::RGGB, vec![600; 64], 512.0, WHITE),
    );
    store.insert(
        fp.clone(),
        make_raw_with_levels(8, 8, CfaPattern::RGGB, vec![5000; 64], 2048.0, WHITE),
    );
    let err = Masters::build_groups_with(
        Groups {
            flats: &[fp],
            flat_darks: &[fdp],
            ..Default::default()
        },
        &stop,
        |_| {},
        map_loader(&store),
    )
    .unwrap_err();
    assert!(matches!(
        err,
        CalibrationError::MetadataMismatch {
            role: FrameRole::Flat,
            ..
        }
    ));
}

#[test]
fn build_groups_cancellation_aborts_flat_darks_cleanly() {
    let stop = AtomicBool::new(false);
    let fds = vec![PathBuf::from("fd1.raw"), PathBuf::from("fd2.raw")];
    let flats = vec![PathBuf::from("f1.raw")];
    let mut calls = 0usize;
    let err = Masters::build_groups_with(
        Groups {
            flats: &flats,
            flat_darks: &fds,
            ..Default::default()
        },
        &stop,
        |p| {
            if p == Path::new("fd2.raw") {
                stop.store(true, Ordering::Release);
            }
        },
        |_, _, c| {
            calls += 1;
            check_cancel(c)?;
            Ok(LoadedFrame::FitsMono {
                frame: fits_sensor::FitsMonoFrame {
                    width: 4,
                    height: 4,
                    samples: vec![0.1; 16],
                },
                signature: loader::FrameSignature {
                    width: 4,
                    height: 4,
                    camera_make: String::new(),
                    camera_model: String::new(),
                    domain: loader::FrameDomain::FitsMono,
                },
                orientation: Orientation::Normal,
            })
        },
    )
    .unwrap_err();
    assert!(matches!(err, CalibrationError::Cancelled));
    assert_eq!(calls, 2);
}
