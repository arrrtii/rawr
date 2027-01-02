use super::*;
use rawr_color::{REC2020_TO_SRGB, srgb_to_linear};

fn stretch() -> Settings {
    Settings {
        deep: DeepStretch {
            enabled: true,
            ..Default::default()
        },
        ..Default::default()
    }
}

#[test]
fn faint_colored_spiral_and_bright_stars_survive_a_tilted_stacked_sky() {
    let stop = AtomicBool::new(false);
    let frame = scene(480, 340, |x, y| {
        let gradient = 0.00055 * y / 340. + 0.00008 * x / 480.;
        let noise = ((13. * x + 31. * y) % 23. - 11.) / 65535. / 6.;
        let arm = spot(x, y, 240., 170., 6.) * 0.00042;
        let star = spot(x, y, 116., 50., 1.4) * 0.67;
        std::array::from_fn(|c| {
            [0.0114, 0.0097, 0.0111][c] + gradient + noise + star + arm * [0.7, 1., 1.5][c]
        })
    });
    let prepared = Prepared::new(frame.clone(), 0.5, &stop).unwrap();
    let out = prepared.render(stretch(), &stop).unwrap();
    let arm = out.get(240, 170);
    assert!(arm[2] > arm[0] && arm[1] > 0.04, "{arm:?}");
    assert!(out.get(116, 50)[1] > 0.9);
    for &(x, y) in &[(40, 23), (440, 310), (120, 135), (210, 270)] {
        let rgb = out.get(x, y);
        close(rgb, [srgb_to_linear(stretch().deep.background); 3], 0.007);
    }
    for &rgb in &out.rgb {
        assert!(
            REC2020_TO_SRGB
                .mul_vec(rgb)
                .iter()
                .all(|v| (-0.0001..=1.0001).contains(v))
        );
    }
    let mut legacy_edits = stretch();
    legacy_edits.pollution = 0.92;
    legacy_edits.stretch = 0.65;
    assert_eq!(out.rgb, prepared.render(legacy_edits, &stop).unwrap().rgb);
    assert_eq!(
        frame.rgb,
        prepared.render(Settings::default(), &stop).unwrap().rgb
    );
    let mut mono = stretch();
    mono.deep.saturation = 0.;
    let neutral = prepared.render(mono, &stop).unwrap().get(240, 170);
    close(neutral, [neutral[1]; 3], 1e-5);
}

#[test]
fn normalized_deep_stretch_preserves_flat_sky_across_reused_tile_bands() {
    let stop = AtomicBool::new(false);
    let mut frame = scene(290, 550, |_, _| [0.011, 0.010, 0.012]);
    frame.rgb[32 * 290 + 123] = [0.93, 0.87, 0.89];
    let prepared = Prepared::new(frame, 0.5, &stop).unwrap();
    let mut s = stretch();
    s.deep.background = 0.19;
    let out = prepared.render(s, &stop).unwrap();
    for y in [127, 128, 255, 256, 288, 384, 549] {
        for x in 0..290 {
            close(out.get(x, y), [srgb_to_linear(0.19); 3], 0.0001);
        }
    }
}

#[test]
fn manual_samples_refit_the_deep_model_and_supersede_the_mesh() {
    let stop = AtomicBool::new(false);
    let frame = scene(240, 160, |x, y| {
        [0.01 + 0.001 * spot(x, y, 120., 80., 33.); 3]
    });
    let mut prep = Prepared::new(frame, 0.5, &stop).unwrap();
    let auto = prep.gradient_for(true, &stop).unwrap();
    prep.resample(0.5, &[], &[[0.05, 0.05], [0.95, 0.05], [0.5, 0.96]], &stop)
        .unwrap();
    let manual = prep.gradient_for(true, &stop).unwrap();
    assert_eq!(manual.rgb, prep.gradient_preview(&stop).unwrap().rgb);
    assert!(manual.get(120, 80)[0] < auto.get(120, 80)[0] - 0.0003);
    stop.store(true, Ordering::Relaxed);
    assert_eq!(
        prep.render(stretch(), &stop).unwrap_err(),
        EditError::Cancelled
    );
}

#[test]
fn deep_parameters_validate_even_when_stretch_is_disabled() {
    let stop = AtomicBool::new(false);
    let prep = Prepared::new(scene(2, 1, |_, _| [0.001; 3]), 0.5, &stop).unwrap();
    for index in 0..13 {
        let mut s = Settings::default();
        let d = &mut s.deep;
        let p = [
            &mut d.black,
            &mut d.flatten,
            &mut d.background,
            &mut d.contrast,
            &mut d.saturation,
            &mut d.chroma,
            &mut d.warmth,
            &mut d.tint,
            &mut d.structure,
            &mut d.smoothing,
            &mut d.walking_noise,
            &mut d.sky_denoise,
            &mut d.fine_detail,
        ];
        *p[index] = f32::NAN;
        assert_eq!(
            prep.render(s, &stop).unwrap_err(),
            EditError::InvalidSettings
        );
    }
    assert!(
        prep.render(stretch(), &stop)
            .unwrap()
            .rgb
            .iter()
            .flatten()
            .all(|v| v.is_finite())
    );
}

#[test]
fn fine_detail_separates_resolved_knots_without_boosting_blank_sky_or_star_centers() {
    let stop = AtomicBool::new(false);
    let frame = scene(480, 340, |x, y| {
        let grain = ((x * 23. + y * 17.) % 37. - 18.) * 0.000002;
        let arm = 0.00031 * spot(x, y, 250., 150., 25.);
        let knot = 0.00011 * spot(x, y, 250., 150., 1.8);
        let star = 0.12 * spot(x, y, 380., 270., 1.5);
        [0.012 + grain + arm + knot + star; 3]
    });
    let p = Prepared::new(frame, 0.5, &stop).unwrap();
    let mut s = stretch();
    s.deep.smoothing = 0.4;
    let before = p.render(s, &stop).unwrap();
    s.deep.fine_detail = 0.9;
    let after = p.render(s, &stop).unwrap();
    let contrast = |f: &LinearFrame| f.get(250, 150)[0] - f.get(255, 150)[0];
    assert!(contrast(&after) > 1.1 * contrast(&before));
    assert_eq!(before.get(380, 270), after.get(380, 270));
    for y in 20..50 {
        for x in 20..50 {
            close(before.get(x, y), after.get(x, y), 1e-6);
        }
    }
    assert!(
        after
            .rgb
            .iter()
            .flatten()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
    );
}
