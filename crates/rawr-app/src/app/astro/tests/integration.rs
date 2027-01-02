use super::*;

fn headers(file: &Path) -> String {
    String::from_utf8(fs::read(file).unwrap()[..2880].to_vec()).unwrap()
}

fn read(file: &Path) -> Vec<[f32; 3]> {
    rawr_decode::decode_fits_linear(file, &AtomicBool::new(false))
        .unwrap()
        .2
}

#[test]
fn master_excludes_appearance_and_patches_while_edited_fits_records_both() {
    test_app("astro_linear", |app, folder| {
        let ctx = Context::default();
        let paths = lights(folder);
        let mut s = Session::new(app, paths.clone());
        s.recipe.stack.mode = Mode::Deep;
        s.recipe.stack.align = false;
        s.recipe.stack.robust = true;
        s.start(app, &ctx, None);
        wait(&mut s, &ctx);
        let clean = save(&mut s, &ctx, Output::Master);
        let at = 147 * W as usize + 70;
        assert!(read(&clean)[at][0] < 0.02);
        s.recipe
            .stack
            .push(Stroke {
                tool: Tool::Patch,
                source: 2,
                radius: 0.03,
                erase: false,
                points: vec![[70.5 / W as f32, 147.5 / H as f32]],
            })
            .unwrap();
        s.recipe.sky_ev = 0.5;
        s.recipe.settings.stretch = 0.5;
        s.auto_stretch = true;
        wait(&mut s, &ctx);
        let master = save(&mut s, &ctx, Output::Master);
        assert!(headers(&master).contains("MASTER"));
        assert_eq!(fs::read(master).unwrap(), fs::read(clean).unwrap());
        let edited = save(&mut s, &ctx, Output::Fits);
        let hdr = headers(&edited);
        assert!(hdr.contains("EDITED") && hdr.contains("Asinh stretch 0.500000"));
        assert!(!hdr.contains("Scene-linear"));
        assert!(read(&edited)[at][0] > 0.75);
        s.auto_stretch = false;
        wait(&mut s, &ctx);
        let second = save(&mut s, &ctx, Output::Fits);
        assert_eq!(fs::read(&second).unwrap(), fs::read(&edited).unwrap());
        for v in [View::High, View::Low, View::Coverage] {
            s.view = v;
            wait(&mut s, &ctx);
            assert!(s.current(), "{:?}", s.error);
            panel(&mut s, &ctx);
        }
        let mut reimport = Session::new(app, vec![edited]);
        reimport.start(app, &ctx, None);
        wait(&mut reimport, &ctx);
        assert!(reimport.current(), "{:?}", reimport.error);
        reimport.save(Output::Master);
        assert!(wait(&mut reimport, &ctx).is_none());
        assert!(reimport.error.is_some());
    });
}

pub(super) fn mono(file: &Path, value: f32, date: &str, filter: &str) {
    let mut data = vec![b' '; 2880];
    for (row, card) in [
        "SIMPLE  =                    T",
        "BITPIX  =                  -32",
        "NAXIS   =                    2",
        "NAXIS1  =                   64",
        "NAXIS2  =                   48",
        &format!("DATE-OBS= '{date}'"),
        &format!("FILTER  = '{filter}'"),
        "OBJECT  = 'M42'",
        "EXPTIME = 30.0",
        "GAIN    = 100",
        "END",
    ]
    .iter()
    .enumerate()
    {
        data[row * 80..row * 80 + card.len()].copy_from_slice(card.as_bytes());
    }
    data.extend(value.to_be_bytes().repeat(64 * 48));
    data.resize(data.len().div_ceil(2880) * 2880, 0);
    fs::write(file, data).unwrap();
}

#[test]
fn two_nights_share_bias_keep_separate_darks_and_preserve_signed_mono() {
    test_app("astro_groups", |app, folder| {
        let ctx = Context::default();
        let mut s = Session::new(app, vec![]);
        for (name, v, role, date) in [
            ("light1", 0.018, Role::Light, "2026-01-01T22:00:00"),
            ("light2", 0.032, Role::Light, "2026-01-02T21:05:00"),
            ("dark1", 0.02, Role::Dark, "2026-01-02T00:15:00"),
            ("dark2", 0.04, Role::Dark, "2026-01-02T23:00:00"),
            ("bias", 0.002, Role::Bias, "2025-12-10T01:00:00"),
        ] {
            let path = folder.join(format!("{name}.fits"));
            mono(&path, v, date, "Ha");
            s.add(vec![path], role);
        }
        s.recipe.stack.mode = Mode::Deep;
        s.recipe.stack.align = false;
        s.recipe.groups = groups::suggest(&s.paths, &s.recipe, &AtomicBool::new(false)).unwrap();
        assert_eq!(s.recipe.groups, [1, 2, 1, 2, 0]);
        s.start(app, &ctx, None);
        wait(&mut s, &ctx);
        assert!(s.current(), "{:?}", s.error);
        let master = save(&mut s, &ctx, Output::Master);
        let hdr = headers(&master);
        assert!(hdr.contains("NAXIS   =                    2") && hdr.contains("OBJECT  = 'M42'"));
        assert!(!hdr.contains("DATE-OBS"));
        assert!(
            read(&master)
                .iter()
                .flatten()
                .all(|v| (*v + 0.005).abs() < 0.00001)
        );
        s.reset();
        let flat = folder.join("flat.fits");
        mono(&flat, 0.3, "2026-01-01T22:00:00", "OIII");
        s.add(vec![flat], Role::Flat);
        s.start(app, &ctx, None);
        wait(&mut s, &ctx);
        assert!(s.error.as_deref().is_some_and(|e| e.contains("flat.fits")));
    });
}

#[test]
fn setup_from_before_groups_preserves_fast_integration() {
    test_app("astro_legacy", |_app, folder| {
        let files = lights(folder);
        let mut recipe = serde_json::to_value(Recipe::new(3, 0)).unwrap();
        let top = recipe.as_object_mut().unwrap();
        top.remove("groups");
        top.remove("cosmetic");
        for key in ["robust", "sigma", "normalize", "weighted"] {
            top["stack"].as_object_mut().unwrap().remove(key);
        }
        let names = files
            .iter()
            .map(|p| (label(p), fs::metadata(p).unwrap().len()))
            .collect::<Vec<_>>();
        let setup = folder.join("old.rawrastro");
        fs::write(
            &setup,
            serde_json::to_vec(&serde_json::json!({"version":1,"recipe":recipe,"files":names}))
                .unwrap(),
        )
        .unwrap();
        let (r, _) = files::load_setup(&setup, &files).unwrap();
        assert!(!r.stack.robust);
        assert_eq!(r.groups, [1, 1, 1]);
    });
}
