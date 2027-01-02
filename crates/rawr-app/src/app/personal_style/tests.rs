use super::super::tests::test_app;
use super::features::{ExtractError, IDX_LOG_ISO, IDX_LUMA_P50, IDX_WB_WARMTH, ImageConditions};
use super::model::{StyleModel, TrainingExemplar};
use super::recipe_map::{
    ApplyMode, GroupToggles, ProfileBias, ProfileControls, extract_target_vector,
};
use super::store::{
    PROFILE_EXTENSION, PROFILE_SCHEMA_VERSION, PersonalStyleProfile, ProfileGenre, delete_profile,
    generate_unique_id, load_all, now_unix_secs, quarantine_corrupt_file, save_profile,
    validate_profile_id,
};
use super::ui::{TrainModeChoice, TrainingSource, UiTab};
use super::worker::{
    AnalyzeMsg, MAX_TRAINING_PHOTOS, PendingAnalyzeJob, PendingTrainJob, TrainMsg, TrainProgress,
    TrainTargetSummary, TrainingCandidate, dedup_and_bound_candidates,
};
use super::*;
use egui::{Context, RawInput};
use rawr_catalog::load_sidecar;
use rawr_core::{CameraProfileId, ColorWheel, EditRecipe, LocalMask};
use rawr_decode::generate_synthetic_bayer_raw;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

fn solid_rgb(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
    let mut buf = Vec::with_capacity((w * h * 3) as usize);
    for _ in 0..(w * h) {
        buf.extend_from_slice(&rgb);
    }
    buf
}

fn gradient_rgb(w: u32, h: u32, lo: [u8; 3], hi: [u8; 3]) -> Vec<u8> {
    let mut buf = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        let t = y as f32 / (h.max(2) - 1) as f32;
        let px = [
            (f32::from(lo[0]) + t * (f32::from(hi[0]) - f32::from(lo[0]))).round() as u8,
            (f32::from(lo[1]) + t * (f32::from(hi[1]) - f32::from(lo[1]))).round() as u8,
            (f32::from(lo[2]) + t * (f32::from(hi[2]) - f32::from(lo[2]))).round() as u8,
        ];
        for _ in 0..w {
            buf.extend_from_slice(&px);
        }
    }
    buf
}

fn exemplar_from_rgb(
    name: &str,
    hash: u64,
    rgb: &[u8],
    iso: Option<u32>,
    recipe: &EditRecipe,
) -> TrainingExemplar {
    let cond = ImageConditions::extract_from_srgb_rgb8(32, 32, rgb, iso).unwrap();
    TrainingExemplar {
        source_name: name.to_owned(),
        source_hash: hash,
        features: cond.values,
        targets: extract_target_vector(recipe),
        residuals: Vec::new(),
        camera_model: Some("TestCam".to_owned()),
        camera_profile: recipe.camera_profile,
        tone_mapper: recipe.tone_mapper,
        bw_enabled: recipe.bw.enabled,
    }
}

type SampleSpec = (&'static str, u64, Vec<u8>, Option<u32>, EditRecipe);

fn sample_model() -> StyleModel {
    let specs: [SampleSpec; 6] = [
        (
            "dark_cool.png",
            1,
            solid_rgb(32, 32, [34, 42, 62]),
            Some(3200),
            EditRecipe {
                exposure: 1.4,
                contrast: 12.0,
                temperature: 26.0,
                shadows: 35.0,
                detail: rawr_core::DetailSettings {
                    denoise_luma: 42.0,
                    denoise_chroma: 30.0,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "dark_warm.png",
            2,
            solid_rgb(32, 32, [60, 44, 30]),
            Some(6400),
            EditRecipe {
                exposure: 1.2,
                contrast: 10.0,
                temperature: -14.0,
                shadows: 30.0,
                detail: rawr_core::DetailSettings {
                    denoise_luma: 55.0,
                    denoise_chroma: 38.0,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "mid_cool.png",
            3,
            gradient_rgb(32, 32, [70, 88, 128], [130, 148, 185]),
            Some(400),
            EditRecipe {
                exposure: 0.25,
                contrast: 18.0,
                temperature: 20.0,
                shadows: 10.0,
                detail: rawr_core::DetailSettings {
                    denoise_luma: 10.0,
                    denoise_chroma: 8.0,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "mid_warm.png",
            4,
            gradient_rgb(32, 32, [145, 110, 80], [200, 160, 120]),
            Some(200),
            EditRecipe {
                exposure: 0.05,
                contrast: 16.0,
                temperature: -12.0,
                shadows: 6.0,
                detail: rawr_core::DetailSettings {
                    denoise_luma: 6.0,
                    denoise_chroma: 5.0,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "bright_cool.png",
            5,
            solid_rgb(32, 32, [182, 200, 232]),
            Some(100),
            EditRecipe {
                exposure: -0.65,
                contrast: 22.0,
                highlights: -35.0,
                temperature: 18.0,
                detail: rawr_core::DetailSettings {
                    denoise_luma: 4.0,
                    denoise_chroma: 4.0,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
        (
            "bright_warm.png",
            6,
            solid_rgb(32, 32, [235, 198, 152]),
            Some(100),
            EditRecipe {
                exposure: -0.75,
                contrast: 20.0,
                highlights: -40.0,
                temperature: -18.0,
                detail: rawr_core::DetailSettings {
                    denoise_luma: 4.0,
                    denoise_chroma: 4.0,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
    ];

    let exemplars: Vec<TrainingExemplar> = specs
        .iter()
        .map(|(name, hash, rgb, iso, recipe)| exemplar_from_rgb(name, *hash, rgb, *iso, recipe))
        .collect();
    StyleModel::fit(exemplars).unwrap()
}

#[test]
fn data_dependent_model_adapts_exposure_wb_and_iso_to_image_conditions() {
    let model = sample_model();
    model.validate().unwrap();
    assert_eq!(model.stats.sample_count, 6);
    assert!(model.stats.active_feature_count >= 3);

    let dark_cool = ImageConditions::extract_from_srgb_rgb8(
        32,
        32,
        &solid_rgb(32, 32, [40, 48, 70]),
        Some(4000),
    )
    .unwrap();
    let bright_warm = ImageConditions::extract_from_srgb_rgb8(
        32,
        32,
        &solid_rgb(32, 32, [228, 190, 146]),
        Some(100),
    )
    .unwrap();
    assert!(dark_cool.values[IDX_LUMA_P50] < bright_warm.values[IDX_LUMA_P50]);
    assert!(dark_cool.values[IDX_WB_WARMTH] < bright_warm.values[IDX_WB_WARMTH]);
    assert!(dark_cool.values[IDX_LOG_ISO] > bright_warm.values[IDX_LOG_ISO]);

    let adaptive_ctrl = ProfileControls::default();
    let pred_dark = model.predict(&dark_cool, &adaptive_ctrl);
    let pred_bright = model.predict(&bright_warm, &adaptive_ctrl);
    let (rec_dark, _) = pred_dark.apply_to_recipe(&EditRecipe::default(), &adaptive_ctrl);
    let (rec_bright, _) = pred_bright.apply_to_recipe(&EditRecipe::default(), &adaptive_ctrl);

    assert!(
        rec_dark.exposure > 0.7 && rec_bright.exposure < -0.2,
        "exposure must adapt to brightness: dark={}, bright={}",
        rec_dark.exposure,
        rec_bright.exposure
    );
    assert!(
        rec_dark.temperature > 10.0 && rec_bright.temperature < -5.0,
        "temperature must adapt to scene WB cast: dark_cool={}, bright_warm={}",
        rec_dark.temperature,
        rec_bright.temperature
    );
    assert!(
        rec_dark.detail.denoise_luma > rec_bright.detail.denoise_luma + 15.0,
        "luma denoise must adapt to ISO: high_iso={}, low_iso={}",
        rec_dark.detail.denoise_luma,
        rec_bright.detail.denoise_luma
    );
    // Untouched sliders in training must remain strictly neutral.
    assert_eq!(rec_dark.effects.grain_amount, 0.0);
    assert_eq!(rec_dark.effects.vignette_amount, 0.0);

    // Dialing adaptivity to 0% collapses both photos to the same static baseline look.
    let static_ctrl = ProfileControls {
        adaptivity: 0.0,
        ..Default::default()
    };
    let (stat_dark, _) = model
        .predict(&dark_cool, &static_ctrl)
        .apply_to_recipe(&EditRecipe::default(), &static_ctrl);
    let (stat_bright, _) = model
        .predict(&bright_warm, &static_ctrl)
        .apply_to_recipe(&EditRecipe::default(), &static_ctrl);
    assert_eq!(stat_dark, stat_bright);

    // Extreme out-of-distribution input remains finite and softly bounded.
    let ood = ImageConditions {
        values: [100.0; super::features::FEATURE_DIM],
    };
    let pred_ood = model.predict(&ood, &adaptive_ctrl);
    assert!(pred_ood.out_of_distribution);
    assert!(pred_ood.targets.iter().all(|v| v.is_finite()));
    let (rec_ood, _) = pred_ood.apply_to_recipe(&EditRecipe::default(), &adaptive_ctrl);
    assert!((-5.0..=5.0).contains(&rec_ood.exposure));
}

#[test]
fn color_grading_wheel_hue_wraps_cleanly_across_zero_degrees() {
    let mut r1 = EditRecipe::default();
    r1.color_grading.shadows = ColorWheel {
        hue_deg: 350.0,
        saturation: 40.0,
        luminance: -5.0,
    };
    let mut r2 = EditRecipe::default();
    r2.color_grading.shadows = ColorWheel {
        hue_deg: 10.0,
        saturation: 40.0,
        luminance: -5.0,
    };
    let ex1 = exemplar_from_rgb("a.png", 1, &solid_rgb(32, 32, [90, 90, 90]), None, &r1);
    let ex2 = exemplar_from_rgb("b.png", 2, &solid_rgb(32, 32, [150, 150, 150]), None, &r2);
    let model = StyleModel::fit(vec![ex1, ex2]).unwrap();

    let mid =
        ImageConditions::extract_from_srgb_rgb8(32, 32, &solid_rgb(32, 32, [120, 120, 120]), None)
            .unwrap();
    let ctrl = ProfileControls::default();
    let (out, _) = model
        .predict(&mid, &ctrl)
        .apply_to_recipe(&EditRecipe::default(), &ctrl);
    let hue = out.color_grading.shadows.hue_deg;
    let dist_from_zero = hue.min(360.0 - hue);
    assert!(
        dist_from_zero < 15.0,
        "wrapped shadow hue should stay near 0 deg, got {hue}"
    );
    assert!(out.color_grading.shadows.saturation > 30.0);
}

#[test]
fn apply_respects_toggles_bias_blend_and_never_mutates_geometry_or_masks() {
    let model = sample_model();
    let cond = ImageConditions::extract_from_srgb_rgb8(
        32,
        32,
        &solid_rgb(32, 32, [40, 48, 70]),
        Some(1600),
    )
    .unwrap();

    let mut base = EditRecipe {
        exposure: 0.2,
        temperature: -5.0,
        ..Default::default()
    };
    base.geometry.crop_rect = [0.1, 0.1, 0.9, 0.9];
    base.geometry.straighten_deg = 2.5;
    base.masks.push(LocalMask::default());

    let controls = ProfileControls {
        strength: 0.5,
        adaptivity: 1.0,
        apply_mode: ApplyMode::BlendWithCurrent,
        groups: GroupToggles {
            light: true,
            white_balance: false,
            presence: false,
            tone_curve: false,
            color: false,
            finishing: false,
            profile_look: false,
        },
        bias: ProfileBias {
            exposure: 0.4,
            ..Default::default()
        },
    };
    let pred = model.predict(&cond, &controls);
    let (applied, changed) = pred.apply_to_recipe(&base, &controls);
    let (preview, preview_changed) = pred.slider_preview(&base, &controls);
    assert_eq!(changed, preview_changed);
    assert_eq!(
        extract_target_vector(&preview),
        extract_target_vector(&applied)
    );
    assert!(preview.masks.is_empty());
    assert!(changed >= 1);
    assert!(applied.exposure > base.exposure);
    assert_eq!(
        applied.temperature, base.temperature,
        "disabled WB group must remain unchanged"
    );
    assert_eq!(applied.geometry, base.geometry, "geometry must stay intact");
    assert_eq!(applied.masks, base.masks, "local masks must stay intact");
    assert_eq!(applied.optics, base.optics, "optics must stay intact");
}

#[test]
fn store_manages_multiple_genres_and_protects_corrupt_and_future_files() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("personal_styles");
    let model = sample_model();
    let blocked = HashSet::new();

    // Unsafe ID validation
    for bad in [
        "",
        "../escape",
        "a/b",
        "a\\b",
        "Upper",
        "nul",
        "CON",
        ".dot",
    ] {
        assert!(validate_profile_id(bad).is_err(), "must reject id: {bad}");
    }

    let p_portrait = PersonalStyleProfile {
        schema_version: PROFILE_SCHEMA_VERSION,
        id: "editorial_portrait".to_owned(),
        name: "Editorial Portrait".to_owned(),
        genre: ProfileGenre::Portrait,
        notes: "Warm skin tones".to_owned(),
        updated_unix_secs: now_unix_secs(),
        controls: ProfileControls::default(),
        model: model.clone(),
    };
    let p_astro = PersonalStyleProfile {
        schema_version: PROFILE_SCHEMA_VERSION,
        id: "night_astro".to_owned(),
        name: "Night Astro".to_owned(),
        genre: ProfileGenre::Custom("Astrophotography".to_owned()),
        notes: String::new(),
        updated_unix_secs: now_unix_secs(),
        controls: ProfileControls {
            strength: 0.85,
            bias: ProfileBias {
                exposure: 0.25,
                ..Default::default()
            },
            ..Default::default()
        },
        model: model.clone(),
    };
    save_profile(&dir, &p_portrait, &blocked).unwrap();
    save_profile(&dir, &p_astro, &blocked).unwrap();

    // Drop a malformed file and a future-schema file into the directory.
    let corrupt_path = dir.join(format!("broken{PROFILE_EXTENSION}"));
    let corrupt_bytes = b"{ not valid json !!!";
    std::fs::write(&corrupt_path, corrupt_bytes).unwrap();

    let future_path = dir.join(format!("future_style{PROFILE_EXTENSION}"));
    let future_bytes = br#"{"schema_version": 99, "id": "future_style", "name": "Future"}"#;
    std::fs::write(&future_path, future_bytes).unwrap();

    let loaded = load_all(&dir);
    assert_eq!(loaded.profiles.len(), 2);
    assert_eq!(loaded.warnings.len(), 2);
    assert!(loaded.blocked_ids.contains("broken"));
    assert!(loaded.blocked_ids.contains("future_style"));
    assert!(
        loaded
            .warnings
            .iter()
            .any(|w| w.reason.contains("Unsupported profile schema version 99"))
    );

    // Original corrupt/future bytes remain untouched, and blocked IDs cannot be overwritten.
    assert_eq!(std::fs::read(&corrupt_path).unwrap(), corrupt_bytes);
    assert_eq!(std::fs::read(&future_path).unwrap(), future_bytes);
    let clobber_attempt = PersonalStyleProfile {
        id: "broken".to_owned(),
        ..p_portrait.clone()
    };
    assert!(save_profile(&dir, &clobber_attempt, &loaded.blocked_ids).is_err());
    assert_eq!(std::fs::read(&corrupt_path).unwrap(), corrupt_bytes);

    let safe_id = generate_unique_id("broken", &loaded.profiles, &loaded.blocked_ids);
    assert_eq!(safe_id, "broken_2");

    // Quarantine backs up exact raw bytes before removing the damaged active file.
    let backup = quarantine_corrupt_file(&dir, &corrupt_path)
        .unwrap()
        .expect("backup file created");
    assert_eq!(std::fs::read(&backup).unwrap(), corrupt_bytes);
    assert!(!corrupt_path.exists());

    // Refuse quarantine outside storage directory.
    let outside = tmp.path().join(format!("outside{PROFILE_EXTENSION}"));
    std::fs::write(&outside, b"{}").unwrap();
    assert!(quarantine_corrupt_file(&dir, &outside).is_err());
    assert!(outside.is_file());

    // Delete removes only the validated profile file.
    assert!(delete_profile(&dir, "night_astro").unwrap());
    assert_eq!(load_all(&dir).profiles.len(), 1);
}

#[test]
fn cancellation_bounds_and_stale_result_guards_hold() {
    // 1. Extraction obeys cooperative cancellation immediately.
    let raw = generate_synthetic_bayer_raw(64, 64);
    let cancel = AtomicBool::new(true);
    assert_eq!(
        ImageConditions::extract_from_decoded(&raw, None, &cancel),
        Err(ExtractError::Cancelled)
    );

    // 1b. Training candidate deduplication and hard upper bound (MAX_TRAINING_PHOTOS).
    let mut many = Vec::new();
    for i in 0..(MAX_TRAINING_PHOTOS + 40) {
        many.push(TrainingCandidate {
            path: PathBuf::from(format!("photo_{i:04}.png")),
            iso_hint: None,
            camera_hint: None,
            active_snapshot: None,
        });
    }
    // Add duplicate alias of first entry.
    many.push(TrainingCandidate {
        path: PathBuf::from("photo_0000.png"),
        iso_hint: None,
        camera_hint: None,
        active_snapshot: None,
    });
    let bounded = dedup_and_bound_candidates(many);
    assert_eq!(bounded.items.len(), MAX_TRAINING_PHOTOS);
    assert_eq!(bounded.skipped_duplicates, 1);
    assert_eq!(
        bounded.sampled_from_total,
        Some((MAX_TRAINING_PHOTOS, MAX_TRAINING_PHOTOS + 40))
    );

    // 2. Stale analysis and stale training messages are discarded safely in RawrApp.
    test_app("personal_style_stale_guards", |app, folder| {
        let ctx = Context::default();
        let photo = folder.join("SHOT_A.png");
        image::RgbImage::from_pixel(24, 24, image::Rgb([110, 110, 110]))
            .save(&photo)
            .unwrap();
        app.open(folder.to_owned(), &ctx);
        app.select(Some(photo.clone()), &ctx);
        app.personal_style.open = true;

        // Inject an analyze job with stale photo_session_id -> poll must drop & cancel it.
        let (atx, arx) = mpsc::channel();
        let acancel = Arc::new(AtomicBool::new(false));
        atx.send(AnalyzeMsg::Done {
            job_id: 99,
            result: Ok(worker::AnalyzedPhoto {
                photo_session_id: app.photo_session_id.saturating_sub(1),
                target_path: Some(photo.clone()),
                display_name: "SHOT_A.png".to_owned(),
                conditions: ImageConditions::default(),
            }),
        })
        .unwrap();
        app.personal_style.analyze_job = Some(PendingAnalyzeJob {
            job_id: 99,
            photo_session_id: app.photo_session_id.saturating_sub(1),
            target_path: Some(photo),
            cancel: Arc::clone(&acancel),
            rx: arx,
        });
        app.poll_analyze_job(&ctx);
        assert!(acancel.load(Ordering::Acquire));
        assert!(app.personal_style.current_analysis.is_none());

        // Inject a training job targeting a deleted profile -> must NOT resurrect deleted profile.
        let (ttx, trx) = mpsc::channel();
        let tcancel = Arc::new(AtomicBool::new(false));
        ttx.send(TrainMsg::Done {
            job_id: 7,
            result: Ok(Box::new(TrainOutcome {
                model: sample_model(),
                learned_this_run: 6,
                skipped_unedited: 0,
                skipped_duplicates: 0,
                failed_items: Vec::new(),
                total_failed: 0,
                sampled_from_total: None,
            })),
        })
        .unwrap();
        app.personal_style.train_job = Some(PendingTrainJob {
            job_id: 7,
            scope_session_id: app.scope_session_id,
            target_summary: TrainTargetSummary::UpdateExisting {
                profile_id: "deleted_profile".to_owned(),
            },
            cancel: Arc::clone(&tcancel),
            rx: trx,
            progress: TrainProgress {
                done: 6,
                total: 6,
                learned: 6,
                skipped_unedited: 0,
                failed: 0,
                current_name: String::new(),
            },
        });
        app.poll_train_job(&ctx);
        assert!(app.personal_style.profiles.is_empty());
        assert!(app.personal_style.error.is_some());

        // Scope change cancels running training job.
        let (_ttx2, trx2) = mpsc::channel();
        let tcancel2 = Arc::new(AtomicBool::new(false));
        app.personal_style.train_job = Some(PendingTrainJob {
            job_id: 8,
            scope_session_id: app.scope_session_id.wrapping_add(1),
            target_summary: TrainTargetSummary::CreateNew {
                name: "Test".to_owned(),
                genre: ProfileGenre::Street,
            },
            cancel: Arc::clone(&tcancel2),
            rx: trx2,
            progress: TrainProgress {
                done: 0,
                total: 2,
                learned: 0,
                skipped_unedited: 0,
                failed: 0,
                current_name: String::new(),
            },
        });
        app.poll_train_job(&ctx);
        assert!(tcancel2.load(Ordering::Acquire));
        assert!(app.personal_style.train_job.is_none());

        // Exit cancel stops active jobs and closes modal.
        let (_ttx3, trx3) = mpsc::channel();
        let tcancel3 = Arc::new(AtomicBool::new(false));
        app.personal_style.train_job = Some(PendingTrainJob {
            job_id: 9,
            scope_session_id: app.scope_session_id,
            target_summary: TrainTargetSummary::CreateNew {
                name: "Test".to_owned(),
                genre: ProfileGenre::Street,
            },
            cancel: Arc::clone(&tcancel3),
            rx: trx3,
            progress: TrainProgress {
                done: 0,
                total: 2,
                learned: 0,
                skipped_unedited: 0,
                failed: 0,
                current_name: String::new(),
            },
        });
        assert!(app.personal_style.is_open());
        app.personal_style.cancel();
        assert!(!app.personal_style.is_open());
        assert!(tcancel3.load(Ordering::Acquire));
    });
}

#[test]
fn end_to_end_rawr_app_learn_persist_adapt_apply_undo_and_render_ui() {
    test_app("personal_style_e2e", |app, folder| {
        let ctx = Context::default();

        // 1. Create training photos with varied lighting/WB + matching edited sidecars.
        let train_defs: [(&str, [u8; 3], Option<EditRecipe>); 6] = [
            (
                "T1_dark_cool.png",
                [36, 44, 68],
                Some(EditRecipe {
                    exposure: 1.35,
                    temperature: 24.0,
                    shadows: 28.0,
                    contrast: 10.0,
                    camera_profile: CameraProfileId::AdobePortrait,
                    ..Default::default()
                }),
            ),
            (
                "T2_dark_warm.png",
                [66, 46, 30],
                Some(EditRecipe {
                    exposure: 1.15,
                    temperature: -14.0,
                    shadows: 24.0,
                    contrast: 12.0,
                    camera_profile: CameraProfileId::AdobePortrait,
                    ..Default::default()
                }),
            ),
            (
                "T3_bright_cool.png",
                [180, 200, 232],
                Some(EditRecipe {
                    exposure: -0.60,
                    temperature: 18.0,
                    highlights: -32.0,
                    contrast: 16.0,
                    camera_profile: CameraProfileId::AdobePortrait,
                    ..Default::default()
                }),
            ),
            (
                "T4_bright_warm.png",
                [234, 198, 152],
                Some(EditRecipe {
                    exposure: -0.70,
                    temperature: -18.0,
                    highlights: -38.0,
                    contrast: 14.0,
                    camera_profile: CameraProfileId::AdobePortrait,
                    ..Default::default()
                }),
            ),
            ("T5_unedited.png", [128, 128, 128], None),
            ("T6_corrupt_sidecar.png", [120, 120, 120], None),
        ];

        let mut train_paths = Vec::new();
        for (fname, rgb, recipe_opt) in &train_defs {
            let p = folder.join(fname);
            image::RgbImage::from_pixel(32, 32, image::Rgb(*rgb))
                .save(&p)
                .unwrap();
            if let Some(recipe) = recipe_opt {
                let mut doc = load_sidecar(&p);
                *doc.active_recipe_mut() = recipe.clone();
                app.catalog.persist_sidecar(&p, &doc).unwrap();
            }
            train_paths.push(p);
        }
        // Corrupt T6's sidecar to verify the trainer skips it with an error without failing the run.
        std::fs::write(folder.join("T6_corrupt_sidecar.rawr.json"), b"{ bad json").unwrap();

        // Two brand-new unedited test photos under opposite conditions.
        let target_dark_cool = folder.join("NEW_dark_cool.png");
        let target_bright_warm = folder.join("NEW_bright_warm.png");
        image::RgbImage::from_pixel(32, 32, image::Rgb([42, 50, 76]))
            .save(&target_dark_cool)
            .unwrap();
        image::RgbImage::from_pixel(32, 32, image::Rgb([228, 192, 148]))
            .save(&target_bright_warm)
            .unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(train_paths[0].clone()), &ctx);
        app.selected_paths = train_paths.iter().cloned().collect();

        // 2. Open modal and start learning a named Wedding profile from selected photos.
        app.open_personal_style(&ctx);
        assert!(app.personal_style.is_open());
        app.personal_style.draft.train_mode = TrainModeChoice::CreateNew;
        app.personal_style.draft.train_source = TrainingSource::Selected;
        app.personal_style.draft.new_name = "Editorial Wedding".to_owned();
        app.personal_style.draft.new_genre = ProfileGenre::Wedding;
        app.start_personal_style_training(&ctx);
        assert!(app.personal_style.train_job.is_some());

        let deadline = Instant::now() + Duration::from_secs(30);
        while app.personal_style.train_job.is_some() && Instant::now() < deadline {
            app.poll_personal_style_jobs(&ctx);
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            app.personal_style.train_job.is_none(),
            "training job timed out"
        );
        assert!(
            app.personal_style.error.is_none(),
            "unexpected train error: {:?}",
            app.personal_style.error
        );
        assert_eq!(app.personal_style.profiles.len(), 1);
        let outcome = app
            .personal_style
            .last_train_outcome
            .as_ref()
            .expect("training outcome recorded");
        assert_eq!(outcome.learned_this_run, 4);
        assert_eq!(outcome.skipped_unedited, 1);
        assert_eq!(outcome.total_failed, 1);

        // 3. Edit profile metadata & bias, save, reload from disk to verify persistence.
        app.personal_style.draft.edit_name = "Editorial Wedding Warm".to_owned();
        app.personal_style.working_controls.bias.exposure = 0.15;
        app.personal_style.recompute_dirty();
        assert!(app.personal_style.dirty);
        app.save_selected_personal_style();
        assert!(!app.personal_style.dirty);

        let persisted = load_all(&app.personal_style_dir());
        assert_eq!(persisted.profiles.len(), 1);
        assert_eq!(persisted.profiles[0].name, "Editorial Wedding Warm");
        assert_eq!(persisted.profiles[0].genre, ProfileGenre::Wedding);
        assert!((persisted.profiles[0].controls.bias.exposure - 0.15).abs() < 1e-5);

        // Simulate reopening after cancelling a cold load. A dropped worker cannot
        // publish its results into the replacement job.
        app.personal_style.cancel();
        app.personal_style = PersonalStyle::default();
        app.open_personal_style(&ctx);
        assert!(app.personal_style.loading.is_some());
        app.personal_style.cancel();
        assert!(app.personal_style.loading.is_none());
        app.open_personal_style(&ctx);
        let limit = Instant::now() + Duration::from_secs(30);
        while app.personal_style.loading.is_some() && Instant::now() < limit {
            ctx.run_ui(RawInput::default(), |ui| app.show_personal_style(ui.ctx()))
                .textures_delta
                .clear();
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(app.personal_style.draft.tab, UiTab::Apply);
        let loaded = app.personal_style.selected_profile().unwrap();
        assert_eq!(loaded.name, persisted.profiles[0].name);
        assert_eq!(loaded.controls, persisted.profiles[0].controls);

        // 4. Switch to unedited dark-cool photo, analyze, apply, verify Develop sliders & undo.
        app.select(Some(target_dark_cool.clone()), &ctx);
        app.recipe.geometry.crop_rect = [0.05, 0.05, 0.95, 0.95];
        app.commit_with_label("Crop");
        let pre_apply_recipe = app.recipe.clone();

        let wait_analysis = |app: &mut RawrApp| {
            app.ensure_personal_style_analysis(&ctx);
            let limit = Instant::now() + Duration::from_secs(30);
            while app.personal_style.analyze_job.is_some() && Instant::now() < limit {
                app.poll_personal_style_jobs(&ctx);
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(app.personal_style.analyze_job.is_none());
            assert!(
                app.personal_style.current_analysis.is_some(),
                "analysis error: {:?}",
                app.personal_style.analyze_error
            );
        };

        wait_analysis(app);
        app.apply_selected_personal_style(&ctx);
        let dark_applied = app.recipe.clone();
        assert!(
            dark_applied.exposure > 0.8,
            "dark photo should get positive exposure lift, got {}",
            dark_applied.exposure
        );
        assert!(
            dark_applied.temperature > 10.0,
            "cool photo should get warming temp shift, got {}",
            dark_applied.temperature
        );
        assert_eq!(dark_applied.camera_profile, CameraProfileId::AdobePortrait);
        assert_eq!(dark_applied.geometry.crop_rect, [0.05, 0.05, 0.95, 0.95]);
        assert!(
            app.history_labels
                .last()
                .is_some_and(|l| l.contains("Editorial Wedding Warm"))
        );
        assert_eq!(
            load_sidecar(&target_dark_cool).active_recipe(),
            &dark_applied
        );

        // Undo restores the exact pre-apply recipe (including keeping the prior crop).
        assert!(app.can_undo_last_personal_style_apply());
        app.undo_redo(false);
        assert_eq!(app.recipe, pre_apply_recipe);

        // 5. Switch to bright-warm photo -> verify profile adapts in the opposite direction!
        app.select(Some(target_bright_warm.clone()), &ctx);
        wait_analysis(app);
        app.apply_selected_personal_style(&ctx);
        let bright_applied = app.recipe.clone();
        assert!(
            bright_applied.exposure < dark_applied.exposure - 1.0,
            "bright photo ({}) must adapt lower than dark photo ({})",
            bright_applied.exposure,
            dark_applied.exposure
        );
        assert!(
            bright_applied.temperature < dark_applied.temperature - 15.0,
            "warm photo ({}) must adapt cooler than cool photo ({})",
            bright_applied.temperature,
            dark_applied.temperature
        );

        // 6. Sidecar load error must block apply without mutating recipe.
        let before_blocked = app.recipe.clone();
        app.sidecar_load_error = Some("corrupt active sidecar".to_owned());
        app.apply_selected_personal_style(&ctx);
        assert_eq!(app.recipe, before_blocked);
        app.sidecar_load_error = None;

        // 7. Render all 3 UI tabs cleanly without panics.
        for tab in [UiTab::Apply, UiTab::Edit, UiTab::Learn] {
            app.personal_style.draft.tab = tab;
            let mut out = ctx.run_ui(RawInput::default(), |ui| {
                app.show_personal_style(ui.ctx());
            });
            out.textures_delta.clear();
            assert!(!out.shapes.is_empty());
        }

        // 8. Bounded training cap invariant check.
        assert_eq!(MAX_TRAINING_PHOTOS, 128);
        app.personal_style.cancel();
        assert!(!app.personal_style.is_open());
    });
}
