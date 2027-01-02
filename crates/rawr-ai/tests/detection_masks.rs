//! Opt-in accuracy checks. Run with the standard FP16 model pack and MobileSAM.
//! Set RAWR_MASK_MODELS and RAWR_MASK_FIXTURES to local directories, then run
//! `cargo test --release -p rawr-ai --test detection_masks -- --ignored --nocapture`.
//! No network or photo library access is needed. The public fixtures are
//! - astronaut.png, coffee.png, chelsea.png, camera.png from
//!   <https://github.com/scikit-image/scikit-image/tree/v0.24.0/skimage/data>
//! - bus.jpg and zidane.jpg from <https://github.com/ultralytics/assets/tree/main/im>
//! - lake.jpg from <https://commons.wikimedia.org/wiki/File:Moraine_Lake_17092005.jpg>
//! - grant.jpg from <https://upload.wikimedia.org/wikipedia/commons/thumb/4/42/Portrait_of_President_Ulysses_S._Grant.jpg/500px-Portrait_of_President_Ulysses_S._Grant.jpg>
#![cfg(feature = "onnx")]

use rawr_ai::{
    AiMaskTarget, GeneratedMask, ModelManager, ObjectPromptInput, ObjectPromptPoint,
    PeopleMaskPart, detect_background_people_mask, detect_portrait_people,
    generate_object_prompt_mask, generate_people_parts_batch_for_person,
    generate_semantic_mask_with_models, generate_under_eyes_mask, mask_coverage_fraction,
};
use std::path::PathBuf;
use std::time::Instant;

type Photo = image::ImageBuffer<image::Rgba<u16>, Vec<u16>>;

fn fixture(name: &str) -> Photo {
    let dir =
        PathBuf::from(std::env::var_os("RAWR_MASK_FIXTURES").expect("set RAWR_MASK_FIXTURES"));
    image::open(dir.join(name))
        .unwrap_or_else(|e| panic!("missing {name}: {e}"))
        .to_rgba16()
}

fn validate(tag: &str, m: &GeneratedMask) {
    assert!(
        m.engine_label.contains("ONNX"),
        "{tag} silently fell back to {}",
        m.engine_label
    );
    assert_eq!(m.alpha_r8.len(), (m.width * m.height) as usize);
    assert!(m.width.max(m.height) <= 1024 && m.width.min(m.height) > 0);
    eprintln!(
        "{tag:<36} {:.0}ms  coverage {:.4}%  {}",
        m.elapsed_ms,
        mask_coverage_fraction(&m.alpha_r8, 64) * 100.,
        m.engine_label
    );
}

// Measure a patch so small numeric differences between providers are harmless.
fn patch(m: &GeneratedMask, [x, y]: [f32; 2]) -> f32 {
    let (w, h) = (m.width as usize, m.height as usize);
    let mut total = 0usize;
    let mut count = 0;
    for row in ((y - 0.025) * h as f32) as usize..((y + 0.025) * h as f32) as usize {
        for col in ((x - 0.025) * w as f32) as usize..((x + 0.025) * w as f32) as usize {
            total += m.alpha_r8[row * w + col] as usize;
            count += 1;
        }
    }
    total as f32 / count as f32
}

fn scene(im: &Photo, target: AiMaskTarget, models: &ModelManager) -> GeneratedMask {
    let m = generate_semantic_mask_with_models(im, im.width(), im.height(), target, 1024, models);
    validate(target.label(), &m);
    assert_eq!(m.target, target);
    m
}

fn landscapes(models: &ModelManager) {
    use AiMaskTarget::*;
    let lake = fixture("lake.jpg");
    let sky = [0.5, 0.065];
    let mountains = [0.40, 0.36];
    let trees = [0.81, 0.52];
    let water = [0.50, 0.88];
    let points = [
        (Sky, sky),
        (LandscapeMountains, mountains),
        (LandscapeVegetation, trees),
        (LandscapeWater, water),
    ];
    for (target, _) in points {
        let mask = scene(&lake, target, models);
        for (region, xy) in points {
            let alpha = patch(&mask, xy);
            assert!(
                if region == target {
                    alpha > 175.
                } else {
                    alpha < 55.
                },
                "{target:?} on {region:?}: {alpha}"
            );
        }
    }
    let depth = scene(&lake, Depth, models);
    assert!(patch(&depth, water) > patch(&depth, mountains) + 85.);
    assert!(
        mask_coverage_fraction(&scene(&lake, LandscapeArchitecture, models).alpha_r8, 128) < 0.01
    );
    let facade = scene(&fixture("bus.jpg"), LandscapeArchitecture, models);
    assert!(patch(&facade, sky) > 150. && patch(&facade, water) < 50.);
}

fn objects(models: &ModelManager) {
    use AiMaskTarget::*;
    let im = fixture("coffee.png");
    let cup = [0.5, 0.45];
    let table = [0.90, 0.85];
    let subject = scene(&im, Subject, models);
    let bg = scene(&im, Background, models);
    assert!(patch(&subject, cup) > 200. && patch(&bg, table) > 200.);
    let error = subject
        .alpha_r8
        .iter()
        .zip(&bg.alpha_r8)
        .map(|(&a, &b)| (255 - a).abs_diff(b) as u64)
        .sum::<u64>();
    assert!(error < subject.alpha_r8.len() as u64);
    for target in [
        Sky,
        LandscapeMountains,
        LandscapeVegetation,
        LandscapeWater,
        LandscapeArchitecture,
    ] {
        assert!(
            mask_coverage_fraction(&scene(&im, target, models).alpha_r8, 128) < 0.01,
            "{target:?}"
        );
    }
    for (method, prompt) in [
        (
            "box",
            ObjectPromptInput {
                box_uv: Some([0.24, 0.03, 0.77, 0.85]),
                ..Default::default()
            },
        ),
        (
            "points",
            ObjectPromptInput {
                points: vec![
                    ObjectPromptPoint {
                        uv: cup,
                        positive: true,
                    },
                    ObjectPromptPoint {
                        uv: table,
                        positive: false,
                    },
                ],
                ..Default::default()
            },
        ),
        (
            "brush",
            ObjectPromptInput {
                brush_strokes: vec![vec![[0.36, 0.42], [0.53, 0.52], [0.64, 0.47]]],
                ..Default::default()
            },
        ),
    ] {
        let m = generate_object_prompt_mask(&im, im.width(), im.height(), &prompt, 1024, models);
        validate(method, &m);
        assert!(patch(&m, cup) > 90. && patch(&m, table) < 30., "{method}");
        if method != "box" {
            assert!(m.engine_label.contains("Cached Encoder"));
        }
    }
    let bystanders = detect_background_people_mask(&im, im.width(), im.height(), models);
    assert_eq!(bystanders.bystander_count, 0);
    assert!(bystanders.mask_r8.iter().all(|&a| a == 0));
}

fn portrait(name: &str, expected: usize, models: &ModelManager) {
    use PeopleMaskPart::*;
    let im = fixture(name);
    let (w, h) = im.dimensions();
    let start = Instant::now();
    let faces = detect_portrait_people(&im, w, h, models);
    eprintln!(
        "{name} scanned {} faces in {:?}",
        faces.len(),
        start.elapsed()
    );
    assert_eq!(faces.len(), expected, "{name}");
    for face in &faces {
        assert!(face.confidence >= 0.75);
        assert_eq!(face.thumb_rgba8.len(), 48 * 48 * 4);
    }
    let scopes = std::iter::once(None).chain(faces.iter().map(Some));
    for face in scopes {
        let start = Instant::now();
        let masks = generate_people_parts_batch_for_person(
            &im,
            w,
            h,
            &PeopleMaskPart::ALL,
            face.map(|f| f.face_box_uv),
            1024,
            models,
        );
        eprintln!(
            "{name} person {:?}, all parts in {:?}",
            face.map(|f| f.index),
            start.elapsed()
        );
        assert_eq!(masks.len(), PeopleMaskPart::ALL.len());
        let get = |part| {
            &masks
                .iter()
                .find(|(p, _)| *p == part)
                .expect("missing part")
                .1
        };
        for (part, m) in &masks {
            validate(part.label(), m);
            if expected == 0 {
                assert!(m.alpha_r8.iter().all(|&a| a == 0), "{name} false {part:?}");
            }
        }
        if expected == 0 {
            continue;
        }
        for person in &faces {
            let [l, t, r, b] = person.face_box_uv;
            let alpha = patch(get(FaceSkin), [(l + r) / 2., (t + b) / 2.]);
            if face.is_none_or(|f| f.index == person.index) {
                assert!(
                    alpha > 45.,
                    "{name} missing face {} ({alpha})",
                    person.index
                );
            } else {
                assert!(alpha < 5., "{name} leaked onto face {}", person.index);
            }
        }
        let under = generate_under_eyes_mask(&im, w, h, get(Eyes), get(FaceSkin));
        validate("under eyes", &under);
        if name == "astronaut.png" {
            for part in PeopleMaskPart::ALL {
                let peak = get(part)
                    .alpha_r8
                    .iter()
                    .copied()
                    .max()
                    .expect("nonempty mask");
                assert!(
                    if part == FacialHair {
                        peak < 80
                    } else {
                        peak > 90
                    },
                    "{part:?} peak {peak}"
                );
            }
            assert!(patch(get(Teeth), [0.43, 0.285]) > 25.);
            assert!(patch(get(Eyes), [0.39, 0.20]) > 20.);
            assert!(patch(&under, [0.39, 0.23]) > 8.);
            assert!(patch(get(Hair), [0.44, 0.08]) > 100.);
            assert!(patch(get(Clothes), [0.24, 0.72]) > 100.);
        }
        if name == "grant.jpg" {
            assert!(patch(get(FacialHair), [0.53, 0.46]) > 35.);
            assert!(mask_coverage_fraction(&get(Teeth).alpha_r8, 60) < 0.0001);
        }
    }
}

#[test]
#[ignore = "requires installed ONNX models and public fixture photos"]
fn people_without_visible_faces() {
    let models = ModelManager::new(
        std::env::var_os("RAWR_MASK_MODELS")
            .expect("set RAWR_MASK_MODELS")
            .into(),
    );
    // The lower half of this street photo contains people cropped below their heads.
    let im = fixture("bus.jpg");
    let (w, h) = im.dimensions();
    let top = h / 2;
    let torso = &im.as_raw()[(top * w * 4) as usize..];
    assert!(detect_portrait_people(torso, w, h - top, &models).is_empty());
    let masks = generate_people_parts_batch_for_person(
        torso,
        w,
        h - top,
        &[PeopleMaskPart::EntirePerson, PeopleMaskPart::Clothes],
        None,
        1024,
        &models,
    );
    for (part, mask) in masks {
        validate(part.label(), &mask);
        assert!(
            mask_coverage_fraction(&mask.alpha_r8, 128) > 0.03,
            "missing {part:?}"
        );
    }
}

#[test]
#[ignore = "requires installed ONNX models and public fixture photos"]
fn detection_masks() {
    let models = ModelManager::new(
        std::env::var_os("RAWR_MASK_MODELS")
            .expect("set RAWR_MASK_MODELS")
            .into(),
    );
    landscapes(&models);
    objects(&models);
    for (name, count) in [
        ("lake.jpg", 0),
        ("coffee.png", 0),
        ("chelsea.png", 0),
        ("astronaut.png", 1),
        ("zidane.jpg", 2),
        ("grant.jpg", 1),
        ("camera.png", 1),
    ] {
        portrait(name, count, &models);
    }
}
