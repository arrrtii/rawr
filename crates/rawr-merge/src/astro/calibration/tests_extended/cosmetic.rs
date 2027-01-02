use super::*;

#[test]
fn cosmetic_correction_fixes_hot_cold_and_clustered_defects_while_preserving_stars_and_amp_glow() {
    let stop = AtomicBool::new(false);
    let (w, h) = (24usize, 24usize);
    let cfa = CfaPattern::RGGB;
    let target = [0.36f32, 0.25f32, 0.18f32];

    // Dark has smooth amp glow + 1 hot pixel (8,8), 1 cold/dead pixel (4,4),
    // and an adjacent same-channel hot pair (14,6) & (16,6).
    let dark_samples = synth_u16(w, h, |x, y| {
        let base = BLACK + 40.0 + 1.2 * x as f32 + 0.8 * y as f32;
        if (x, y) == (8, 8) || (x, y) == (14, 6) || (x, y) == (16, 6) {
            base + 4200.0
        } else if (x, y) == (4, 4) {
            0.0
        } else {
            base
        }
    });

    // Light has smooth scene + RTS-drifted hot pixels + dead pixel stuck at 0 + real star at (10,12).
    let light_samples = synth_u16(w, h, |x, y| {
        let c = cfa.color_at(x, y) as usize;
        let base = BLACK + 40.0 + 1.2 * x as f32 + 0.8 * y as f32;
        if (x, y) == (8, 8) {
            base + 5400.0 // +1200 ADU residual after dark sub!
        } else if (x, y) == (14, 6) || (x, y) == (16, 6) {
            base + 3000.0 // -1200 ADU residual after dark sub!
        } else if (x, y) == (4, 4) {
            0.0 // dead photosite: zero light sensitivity!
        } else if (x, y) == (10, 12) {
            base + (target[c] + 0.50) * SPAN // real bright pinpoint star!
        } else {
            base + target[c] * SPAN
        }
    });

    let mut store = HashMap::new();
    let dp = PathBuf::from("dark.raw");
    let lp = PathBuf::from("light.raw");
    store.insert(
        dp.clone(),
        make_raw_with_levels(w as u32, h as u32, cfa.clone(), dark_samples, BLACK, WHITE),
    );
    store.insert(
        lp.clone(),
        make_raw_with_levels(w as u32, h as u32, cfa, light_samples, BLACK, WHITE),
    );

    // Without cosmetic correction, defects leave spikes and holes.
    let no_cosmetic = Masters::build_groups_with(
        Groups {
            darks: std::slice::from_ref(&dp),
            cosmetic: false,
            ..Default::default()
        },
        &stop,
        |_| {},
        map_loader(&store),
    )
    .unwrap();
    assert_eq!(no_cosmetic.cosmetic_pixel_count(), 0);
    let (raw_unfixed, _) = no_cosmetic
        .load_with(&lp, &stop, map_loader(&store))
        .unwrap();
    assert!((raw_unfixed.get(4, 4)[0] - target[0]).abs() > 0.25);
    assert!((raw_unfixed.get(8, 8)[0] - target[0]).abs() > 0.05);

    // With cosmetic correction, exactly the 4 defective pixels are detected and repaired
    // before demosaicing, while the real star at (10,12) stays intact.
    let with_cosmetic = Masters::build_groups_with(
        Groups {
            darks: std::slice::from_ref(&dp),
            cosmetic: true,
            ..Default::default()
        },
        &stop,
        |_| {},
        map_loader(&store),
    )
    .unwrap();
    assert_eq!(with_cosmetic.cosmetic_pixel_count(), 4);
    let (fixed, _) = with_cosmetic
        .load_with(&lp, &stop, map_loader(&store))
        .unwrap();

    for (x, y) in [(4u32, 4u32), (8, 8), (14, 6), (16, 6)] {
        let px = fixed.get(x, y);
        for c in 0..3 {
            assert!(
                (px[c] - target[c]).abs() < 2e-3,
                "cosmetic defect at ({x},{y}) not fixed: {px:?} vs {target:?}"
            );
        }
    }
    // Star at (10, 12) (Red site in RGGB) must NOT be erased by dark cosmetic correction.
    assert!(
        fixed.get(10, 12)[0] > target[0] + 0.45,
        "real star was harmed: {:?}",
        fixed.get(10, 12)
    );
}

#[test]
fn cosmetic_correction_works_on_bayer_fits_mono_fits_and_rgb_fits() {
    let stop = AtomicBool::new(false);
    let dir = ExtTempDir::new("cosmetic_fits");
    let (w, h) = (16usize, 16usize);

    // 1. Bayer FITS (BOTTOM-UP with offset) hot + cold pixel correction before demosaic.
    {
        let cfa = effective_cfa(&CfaPattern::RGGB, 1, 0);
        let target_srgb = [0.35f32, 0.28f32, 0.19f32];
        let target_rec = SRGB_TO_REC2020.mul_vec(target_srgb);

        let mut dark = vec![0.05f32; w * h];
        dark[6 * w + 6] = 0.55; // hot pixel
        dark[10 * w + 10] = 0.0; // cold/dead pixel

        let mut light = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let c = cfa.color_at(x, y) as usize;
                light[y * w + x] = 0.05 + target_srgb[c];
            }
        }
        light[6 * w + 6] = 0.90; // saturated/drifted hot pixel
        light[10 * w + 10] = 0.0; // dead pixel

        let dp = dir.join("bayer_dark.fits");
        let lp = dir.join("bayer_light.fits");
        let spec = BayerFitsSpec {
            w: w as u32,
            h: h as u32,
            tag: "RGGB",
            order: "BOTTOM-UP",
            xoff: 1,
            yoff: 0,
        };
        write_bayer_fits_f32(&dp, spec, &[], &dark);
        write_bayer_fits_f32(&lp, spec, &[], &light);

        let masters = Masters::build_groups(
            Groups {
                darks: &[dp],
                cosmetic: true,
                ..Default::default()
            },
            &stop,
            |_| {},
        )
        .unwrap();
        assert_eq!(masters.cosmetic_pixel_count(), 2);
        let (cal, _) = masters.load(&lp, &stop).unwrap();
        for y in 0..h {
            for x in 0..w {
                let px = cal.get(x as u32, y as u32);
                for c in 0..3 {
                    assert!(
                        (px[c] - target_rec[c]).abs() < 1e-4,
                        "Bayer FITS cosmetic mismatch at ({x},{y}): {px:?} vs {target_rec:?}"
                    );
                }
            }
        }
    }

    // 2. Monochrome FITS with flat darks + signed noise + cosmetic hot/cold repair + equal RGB.
    {
        let gains = normalized_cfa_vignette(w, h, &CfaPattern::LinearRgb);
        let mut dark = vec![0.04f32; w * h];
        dark[5 * w + 5] = 0.40; // hot
        dark[9 * w + 9] = -0.02; // cold

        let fd = vec![0.02f32; w * h];
        let flat: Vec<f32> = gains.iter().map(|&g| 0.02 + g * 0.50).collect();
        let mut light: Vec<f32> = gains.iter().map(|&g| 0.04 + g * 0.25).collect();
        light[5 * w + 5] = 0.85;
        light[9 * w + 9] = -0.02;

        let dp = dir.join("mono_dark.fits");
        let fdp = dir.join("mono_fd.fits");
        let fp = dir.join("mono_flat.fits");
        let lp = dir.join("mono_light.fits");
        write_mono_fits_f32(&dp, w as u32, h as u32, "BOTTOM-UP", &dark);
        write_mono_fits_f32(&fdp, w as u32, h as u32, "TOP-DOWN", &fd);
        write_mono_fits_f32(&fp, w as u32, h as u32, "BOTTOM-UP", &flat);
        write_mono_fits_f32(&lp, w as u32, h as u32, "BOTTOM-UP", &light);

        let masters = Masters::build_groups(
            Groups {
                darks: &[dp],
                flats: &[fp],
                flat_darks: &[fdp],
                cosmetic: true,
                ..Default::default()
            },
            &stop,
            |_| {},
        )
        .unwrap();
        assert_eq!(masters.cosmetic_pixel_count(), 2);
        let (cal, _) = masters.load(&lp, &stop).unwrap();
        for px in &cal.rgb {
            assert_eq!(px[0], px[1], "mono FITS channels must stay bit-identical");
            assert_eq!(px[0], px[2], "mono FITS channels must stay bit-identical");
            assert!((px[0] - 0.25).abs() < 1e-4, "mono FITS mismatch: {px:?}");
        }
    }

    // 3. 3-plane RGB FITS per-channel hot/cold cosmetic correction.
    {
        let mut dark = vec![[0.03f32; 3]; w * h];
        dark[4 * w + 7][0] = 0.60; // hot in Red only
        dark[11 * w + 3][2] = 0.0; // cold in Blue only

        let mut light = vec![[0.33, 0.23, 0.13]; w * h];
        light[4 * w + 7][0] = 0.95;
        light[11 * w + 3][2] = 0.0;

        let dp = dir.join("rgb_dark.fits");
        let lp = dir.join("rgb_light.fits");
        write_fits_linear(
            &mut File::create(&dp).unwrap(),
            w as u32,
            h as u32,
            &dark,
            &stop,
        )
        .unwrap();
        write_fits_linear(
            &mut File::create(&lp).unwrap(),
            w as u32,
            h as u32,
            &light,
            &stop,
        )
        .unwrap();

        let masters = Masters::build_groups(
            Groups {
                darks: &[dp],
                cosmetic: true,
                ..Default::default()
            },
            &stop,
            |_| {},
        )
        .unwrap();
        assert_eq!(masters.cosmetic_pixel_count(), 2);
        let (cal, _) = masters.load(&lp, &stop).unwrap();
        for px in &cal.rgb {
            assert!(
                (px[0] - 0.30).abs() < 1e-4
                    && (px[1] - 0.20).abs() < 1e-4
                    && (px[2] - 0.10).abs() < 1e-4,
                "{px:?}"
            );
        }
    }
}

#[test]
fn cosmetic_correction_works_on_xtrans_and_caps_pathological_darks() {
    let stop = AtomicBool::new(false);
    let (w, h) = (18usize, 18usize);
    #[rustfmt::skip]
    let xtrans = CfaPattern::XTrans6x6(vec![
        1, 2, 0, 1, 0, 2,
        0, 1, 1, 2, 1, 1,
        2, 1, 1, 0, 1, 1,
        1, 0, 2, 1, 2, 0,
        2, 1, 1, 0, 1, 1,
        0, 1, 1, 2, 1, 1,
    ]);

    let mut dark = vec![(BLACK + 30.0) as u16; w * h];
    dark[7 * w + 7] = (BLACK + 4000.0) as u16;
    dark[11 * w + 10] = 0;

    let mut light = vec![(BLACK + 30.0 + 0.4 * SPAN) as u16; w * h];
    light[7 * w + 7] = 16_000;
    light[11 * w + 10] = 0;

    let mut store = HashMap::new();
    let dp = PathBuf::from("xd.raw");
    let lp = PathBuf::from("xl.raw");
    store.insert(
        dp.clone(),
        make_raw_with_levels(w as u32, h as u32, xtrans.clone(), dark, BLACK, WHITE),
    );
    store.insert(
        lp.clone(),
        make_raw_with_levels(w as u32, h as u32, xtrans, light, BLACK, WHITE),
    );

    let masters = Masters::build_groups_with(
        Groups {
            darks: &[dp],
            cosmetic: true,
            ..Default::default()
        },
        &stop,
        |_| {},
        map_loader(&store),
    )
    .unwrap();
    assert_eq!(masters.cosmetic_pixel_count(), 2);
    let (cal, _) = masters.load_with(&lp, &stop, map_loader(&store)).unwrap();
    for px in &cal.rgb {
        for c in 0..3 {
            assert!(
                (px[c] - 0.4).abs() < 2e-3,
                "X-Trans cosmetic mismatch: {px:?}"
            );
        }
    }

    // Pathological dark with 25% extreme outlier spikes hits the defect cap safely (returns 0).
    let mut wild = vec![(BLACK + 50.0) as u16; 32 * 32];
    for y in (0..32).step_by(2) {
        for x in (0..32).step_by(4) {
            wild[y * 32 + x] = 15_000;
        }
    }
    let wild_p = PathBuf::from("wild.raw");
    store.insert(
        wild_p.clone(),
        make_raw_with_levels(32, 32, CfaPattern::RGGB, wild, BLACK, WHITE),
    );
    let wild_masters = Masters::build_groups_with(
        Groups {
            darks: &[wild_p],
            cosmetic: true,
            ..Default::default()
        },
        &stop,
        |_| {},
        map_loader(&store),
    )
    .unwrap();
    assert_eq!(wild_masters.cosmetic_pixel_count(), 0);
}
