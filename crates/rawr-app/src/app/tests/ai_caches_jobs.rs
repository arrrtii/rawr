use super::test_app;
use crate::app::RawrApp;
use crate::app::types::{
    AiCacheLayerKind, AiJobMsg, AiJobResult, DecodedPhotoBundle, PendingAiCacheLoad, PendingAiJob,
};
use crate::develop_panel::DevelopPanelOutput;
use crate::library_view::{LibraryAction, WorkspaceMode};
use crate::modules_view::ModulesAction;
use egui::Context;
use rawr_ai::DenoiseModelId;
use rawr_catalog::load_sidecar;
use rawr_decode::{DecodedImage, DecodedPixels, generate_synthetic_bayer_raw};
use std::sync::{Arc, mpsc};
use std::time::Duration;

#[test]
fn persistent_ai_denoise_cache_toggle_reload_and_enhanced_dng() {
    test_app("ai_denoise_cache", |app, folder| {
        let ctx = Context::default();
        let photo_a = folder.join("RAW_A.png");
        let photo_b = folder.join("RAW_B.png");
        let img_a = image::RgbImage::from_fn(48, 36, |x, y| {
            let noise = (((x * 37 + y * 53) % 19) as i32 - 9) * 3;
            let base = if x < 24 { 70 } else { 190 };
            let v = (base + noise).clamp(0, 255) as u8;
            image::Rgb([v, v, v])
        });
        let img_b = image::RgbImage::from_fn(48, 36, |_, _| image::Rgb([110, 120, 130]));
        img_a.save(&photo_a).unwrap();
        img_b.save(&photo_b).unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(photo_a.clone()), &ctx);
        app.set_mode(WorkspaceMode::Develop, &ctx);

        for _ in 0..80 {
            app.poll(&ctx);
            if app.decoded.is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(app.decoded.is_some());
        assert!(app.raw_original_decoded.is_some());
        let original_backend = app
            .raw_original_decoded
            .as_ref()
            .unwrap()
            .metadata
            .decoder_backend
            .clone();

        // Run AI Denoise (offline built-in NLM fallback in test environment).
        app.develop_state.selected_denoise_model = DenoiseModelId::BuiltinNlm;
        app.develop_state.ai_denoise_strength = 0.65;
        app.panel_action(
            DevelopPanelOutput {
                run_ai_denoise: Some(0.65),
                ..Default::default()
            },
            &ctx,
        );
        for _ in 0..120 {
            app.poll(&ctx);
            if app.pending_ai.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(app.sidecar.ai_enhance.denoise_enabled);
        let cache_fname = app
            .sidecar
            .ai_enhance
            .denoise_cache_file
            .clone()
            .expect("denoise cache filename persisted");
        let cache_path = app.ai_cache_dir.join(&cache_fname);
        assert!(cache_path.is_file(), "expected cached .rawrai file on disk");
        assert!(
            app.decoded
                .as_ref()
                .unwrap()
                .metadata
                .decoder_backend
                .contains("Denoised")
        );

        // Non-destructive toggle OFF restores original RAW without deleting cache file.
        app.panel_action(
            DevelopPanelOutput {
                toggle_ai_denoise_layer: Some(false),
                ..Default::default()
            },
            &ctx,
        );
        assert!(!app.sidecar.ai_enhance.denoise_enabled);
        assert!(cache_path.is_file());
        assert_eq!(
            app.decoded.as_ref().unwrap().metadata.decoder_backend,
            original_backend
        );

        // Non-destructive toggle ON swaps back to cached denoised buffer via background load.
        app.panel_action(
            DevelopPanelOutput {
                toggle_ai_denoise_layer: Some(true),
                ..Default::default()
            },
            &ctx,
        );
        for _ in 0..80 {
            app.poll(&ctx);
            if app.pending_ai_cache_load.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(app.pending_ai_cache_load.is_none());
        assert!(app.sidecar.ai_enhance.denoise_enabled);
        assert!(
            app.decoded
                .as_ref()
                .unwrap()
                .metadata
                .decoder_backend
                .contains("Denoised")
        );

        // Switch away to photo_b and back to photo_a: cached AI Denoise reloads cleanly!
        app.set_active_photo(Some(photo_b.clone()), &ctx);
        for _ in 0..80 {
            app.poll(&ctx);
            if app.decoded.is_some() && app.pending_ai_cache_load.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(!app.sidecar.ai_enhance.denoise_enabled);

        app.set_active_photo(Some(photo_a.clone()), &ctx);
        for _ in 0..80 {
            app.poll(&ctx);
            if app.decoded.is_some() && app.pending_ai_cache_load.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(app.sidecar.ai_enhance.denoise_enabled);
        assert_eq!(
            app.sidecar.ai_enhance.denoise_cache_file.as_deref(),
            Some(cache_fname.as_str())
        );
        assert!(
            app.decoded
                .as_ref()
                .unwrap()
                .metadata
                .decoder_backend
                .contains("Denoised")
        );
        assert_eq!(
            app.raw_original_decoded
                .as_ref()
                .unwrap()
                .metadata
                .decoder_backend,
            original_backend
        );

        // Save Enhanced Linear DNG writes a valid TIFF/DNG file.
        let enhanced_dng = folder.join("RAW_A-Enhanced.dng");
        app.save_enhanced_dng_to_path(&enhanced_dng, &ctx);
        for _ in 0..100 {
            app.poll(&ctx);
            if app.pending_dng_export.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(app.pending_dng_export.is_none());
        assert!(enhanced_dng.is_file());
        let dng_bytes = std::fs::read(&enhanced_dng).unwrap();
        assert!(dng_bytes.starts_with(b"II*\0"));

        // Clear AI Denoise layer removes cache file and restores original RAW.
        app.panel_action(
            DevelopPanelOutput {
                clear_ai_denoise_layer: true,
                ..Default::default()
            },
            &ctx,
        );
        assert!(!cache_path.exists());
        assert!(!app.sidecar.ai_enhance.denoise_enabled);
        assert!(app.sidecar.ai_enhance.denoise_cache_file.is_none());
        assert_eq!(
            app.decoded.as_ref().unwrap().metadata.decoder_backend,
            original_backend
        );
    });
}

#[test]
fn batch_ai_denoise_queue_and_osm_tile_cache_upload() {
    test_app("batch_denoise_and_osm", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("BATCH_1.png");
        let p2 = folder.join("BATCH_2.png");
        let img = image::RgbImage::from_fn(32, 24, |x, y| {
            image::Rgb([(x * 7) as u8, (y * 9) as u8, 120])
        });
        img.save(&p1).unwrap();
        img.save(&p2).unwrap();

        app.open(folder.to_owned(), &ctx);
        app.selected_paths = [p1.clone(), p2.clone()].into_iter().collect();
        app.develop_state.selected_denoise_model = DenoiseModelId::BuiltinNlm;
        app.develop_state.ai_denoise_strength = 0.5;

        app.library_action(
            LibraryAction {
                batch_ai_denoise_requested: true,
                ..Default::default()
            },
            &ctx,
        );
        assert!(app.pending_batch_denoise.is_some());
        assert!(app.sidebar_state.batch_denoise_status.is_some());
        assert_eq!(
            app.sidebar_state.batch_denoise_status,
            app.metadata_panel_state.batch_denoise_status
        );

        for _ in 0..160 {
            app.poll(&ctx);
            if app.pending_batch_denoise.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(app.pending_batch_denoise.is_none());
        assert!(app.sidebar_state.batch_denoise_status.is_none());
        assert!(app.metadata_panel_state.batch_denoise_status.is_none());
        assert!(
            app.status_banner
                .as_deref()
                .is_some_and(|s| s.contains("2 photo(s) enhanced"))
        );

        for p in [&p1, &p2] {
            let doc = load_sidecar(p);
            assert!(doc.ai_enhance.denoise_enabled);
            let fname = doc
                .ai_enhance
                .denoise_cache_file
                .expect("batch denoise cache file");
            assert!(app.ai_cache_dir.join(fname).is_file());
        }

        // Cached OSM PNG tile uploads cleanly into MapViewState::osm_tile_textures without network.
        let tile_path = app.osm_tile_cache.tile_path(2, 1, 1);
        std::fs::create_dir_all(tile_path.parent().unwrap()).unwrap();
        image::RgbaImage::from_pixel(16, 16, image::Rgba([30, 60, 90, 255]))
            .save(&tile_path)
            .unwrap();

        app.handle_modules_action(
            ModulesAction {
                request_osm_tiles: vec![(2, 1, 1)],
                ..Default::default()
            },
            &ctx,
        );
        for _ in 0..80 {
            app.poll(&ctx);
            if app.map_state.osm_tile_textures.contains_key(&(2, 1, 1)) {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(app.map_state.osm_tile_textures.contains_key(&(2, 1, 1)));
        assert!(!app.osm_in_flight.contains(&(2, 1, 1)));
    });
}

#[test]
fn persistent_ai_remove_and_super_res_layer_priority() {
    test_app("ai_layer_priority", |app, folder| {
        let ctx = Context::default();
        let photo = folder.join("LAYERS.png");
        image::RgbImage::from_pixel(24, 24, image::Rgb([80, 120, 160]))
            .save(&photo)
            .unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(photo.clone()), &ctx);

        let mut orig = generate_synthetic_bayer_raw(24, 24);
        orig.metadata.decoder_backend = "RAW_ORIG".to_owned();
        let mut denoise_img = generate_synthetic_bayer_raw(24, 24);
        denoise_img.metadata.decoder_backend = "LAYER_DENOISE".to_owned();
        let mut remove_img = generate_synthetic_bayer_raw(24, 24);
        remove_img.metadata.decoder_backend = "LAYER_REMOVE".to_owned();
        let mut sr_img = generate_synthetic_bayer_raw(48, 48);
        sr_img.metadata.decoder_backend = "LAYER_SR2X".to_owned();

        app.raw_original_decoded = Some(Arc::new(orig));

        let f_denoise = app.save_ai_layer_cache("denoise", &denoise_img).unwrap();
        let f_remove = app.save_ai_layer_cache("remove", &remove_img).unwrap();
        let f_sr = app.save_ai_layer_cache("super_res", &sr_img).unwrap();

        app.sidecar.ai_enhance.denoise_cache_file = Some(f_denoise.clone());
        app.sidecar.ai_enhance.denoise_enabled = true;
        app.sidecar.ai_enhance.remove_cache_file = Some(f_remove.clone());
        app.sidecar.ai_enhance.remove_enabled = true;
        app.sidecar.ai_enhance.super_res_cache_file = Some(f_sr.clone());
        app.sidecar.ai_enhance.super_res_enabled = true;
        app.persist();

        // Priority 1: super_res wins when all 3 enabled
        app.apply_resolved_ai_layer();
        assert_eq!(
            app.decoded.as_ref().unwrap().metadata.decoder_backend,
            "LAYER_SR2X"
        );

        // Disable super_res -> falls back to remove asynchronously
        app.panel_action(
            DevelopPanelOutput {
                toggle_ai_super_res_layer: Some(false),
                ..Default::default()
            },
            &ctx,
        );
        for _ in 0..80 {
            app.poll(&ctx);
            if app.pending_ai_cache_load.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(app.pending_ai_cache_load.is_none());
        assert_eq!(
            app.decoded.as_ref().unwrap().metadata.decoder_backend,
            "LAYER_REMOVE"
        );

        // Clear remove -> deletes cache file and falls back to denoise asynchronously
        let remove_path = app.ai_cache_dir.join(&f_remove);
        assert!(remove_path.is_file());
        app.panel_action(
            DevelopPanelOutput {
                clear_ai_remove_layer: true,
                ..Default::default()
            },
            &ctx,
        );
        for _ in 0..80 {
            app.poll(&ctx);
            if app.pending_ai_cache_load.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(app.pending_ai_cache_load.is_none());
        assert!(!remove_path.exists());
        assert!(app.sidecar.ai_enhance.remove_cache_file.is_none());
        assert_eq!(
            app.decoded.as_ref().unwrap().metadata.decoder_backend,
            "LAYER_DENOISE"
        );

        // Disable denoise -> falls back to original RAW
        app.panel_action(
            DevelopPanelOutput {
                toggle_ai_denoise_layer: Some(false),
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(
            app.decoded.as_ref().unwrap().metadata.decoder_backend,
            "RAW_ORIG"
        );

        // Clear super_res deletes its cache file too
        let sr_path = app.ai_cache_dir.join(&f_sr);
        assert!(sr_path.is_file());
        app.panel_action(
            DevelopPanelOutput {
                clear_ai_super_res_layer: true,
                ..Default::default()
            },
            &ctx,
        );
        assert!(!sr_path.exists());
        assert!(app.sidecar.ai_enhance.super_res_cache_file.is_none());
    });
}

#[test]
fn ai_job_completion_clears_pending_cache_load_and_toggle_on_is_optimistic() {
    test_app("ai_cache_load_races", |app, folder| {
        let ctx = Context::default();
        let photo = folder.join("AI_RACE.png");
        image::RgbImage::from_pixel(16, 16, image::Rgb([80, 90, 100]))
            .save(&photo)
            .unwrap();
        app.open(folder.to_owned(), &ctx);
        app.select(Some(photo.clone()), &ctx);

        let make_img = |backend: &str| {
            Arc::new(DecodedImage {
                width: 4,
                height: 4,
                pixels: DecodedPixels::LinearRec2020F16 {
                    rgba_f16: vec![0x3C00; 4 * 4 * 4],
                },
                metadata: rawr_core::PhotoMetadata {
                    display_name: "AI_RACE.png".to_owned(),
                    width: 4,
                    height: 4,
                    decoder_backend: backend.to_owned(),
                    ..Default::default()
                },
            })
        };

        // 1. AiJobResult completion must clear pending_ai_cache_load so an older cache load
        //    cannot revert the newly finished AI result.
        let (_stale_tx, stale_rx) = mpsc::channel();
        app.pending_ai_cache_load = Some(PendingAiCacheLoad {
            session_id: app.photo_session_id,
            target_path: Some(photo.clone()),
            rx: stale_rx,
        });
        let (ai_tx, ai_rx) = mpsc::channel();
        ai_tx
            .send(AiJobMsg::Done(Ok(AiJobResult::Denoise {
                image: make_img("Fresh Denoised"),
                cache_file: None,
                strength: 0.5,
            })))
            .unwrap();
        app.pending_ai = Some(PendingAiJob {
            session_id: app.photo_session_id,
            target_path: Some(photo.clone()),
            label: "Denoising".to_owned(),
            cancel_flag: None,
            rx: ai_rx,
        });
        app.poll(&ctx);
        assert!(
            app.pending_ai_cache_load.is_none(),
            "AiJobResult::Denoise must clear pending_ai_cache_load"
        );
        assert_eq!(
            app.decoded.as_ref().unwrap().metadata.decoder_backend,
            "Fresh Denoised"
        );

        // 2. Rapid consecutive toggles on different AI layers set enabled flags optimistically
        //    so the first toggle is not dropped when the second replaces pending_ai_cache_load.
        let valid_denoise = make_img("Cached Denoise");
        let denoise_fname = app
            .save_ai_layer_cache("denoise", &valid_denoise)
            .expect("owned denoise cache filename");
        let valid_sr = make_img("Cached SuperRes");
        let sr_fname = app
            .save_ai_layer_cache("super_res", &valid_sr)
            .expect("owned super_res cache filename");
        app.sidecar.ai_enhance.denoise_cache_file = Some(denoise_fname);
        app.sidecar.ai_enhance.denoise_enabled = false;
        app.sidecar.ai_enhance.super_res_cache_file = Some(sr_fname);
        app.sidecar.ai_enhance.super_res_enabled = false;

        app.spawn_toggle_ai_layer_on(AiCacheLayerKind::Denoise, &ctx);
        assert!(
            app.sidecar.ai_enhance.denoise_enabled,
            "denoise_enabled must be set optimistically before background load completes"
        );
        app.spawn_toggle_ai_layer_on(AiCacheLayerKind::SuperRes, &ctx);
        assert!(
            app.sidecar.ai_enhance.denoise_enabled && app.sidecar.ai_enhance.super_res_enabled,
            "rapid consecutive toggles must retain both enabled flags"
        );
        for _ in 0..80 {
            app.poll(&ctx);
            if app.pending_ai_cache_load.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(app.sidecar.ai_enhance.denoise_enabled);
        assert!(app.sidecar.ai_enhance.super_res_enabled);

        // 3. Toggling on a missing/corrupt owned AI cache file reverts the optimistic flag on Err.
        let missing_owned = rawr_ai::cache_filename_for_media_generation(&photo, "remove");
        app.sidecar.ai_enhance.remove_cache_file = Some(missing_owned);
        app.sidecar.ai_enhance.remove_enabled = false;
        app.spawn_toggle_ai_layer_on(AiCacheLayerKind::Remove, &ctx);
        assert!(app.sidecar.ai_enhance.remove_enabled);
        for _ in 0..80 {
            app.poll(&ctx);
            if !app.sidecar.ai_enhance.remove_enabled {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(
            !app.sidecar.ai_enhance.remove_enabled,
            "failed cache load must revert optimistic enabled flag"
        );

        // 4. Mid-decode Batch AI Denoise: pending decode completion with active_ai_layer=None
        //    while an AI layer is enabled must trigger request_resolve_active_ai_layer.
        app.pending_ai_cache_load = None;
        let (dec_tx, dec_rx) = mpsc::channel();
        dec_tx
            .send(Ok(DecodedPhotoBundle {
                raw_image: make_img("Raw Base"),
                active_ai_layer: None,
                is_proxy: false,
            }))
            .unwrap();
        app.pending = Some((app.photo_session_id, dec_rx));
        app.poll(&ctx);
        assert!(
            app.pending_ai_cache_load.is_some(),
            "decode completion with enabled AI layer and active_ai_layer=None must resolve AI layer"
        );
    });
}

#[test]
fn untrusted_ai_cache_references_in_sidecar_cannot_read_or_delete_external_files() {
    test_app("untrusted_ai_cache_refs", |app, folder| {
        let ctx = Context::default();
        let photo = folder.join("SHOT.png");
        image::RgbImage::from_pixel(16, 16, image::Rgb([90, 100, 110]))
            .save(&photo)
            .unwrap();

        let external_target_1 = folder.join("precious_1.arw");
        let external_target_2 = folder.join("precious_2.arw");
        let external_target_3 = folder.join("precious_3.arw");
        std::fs::write(&external_target_1, b"RAW-1").unwrap();
        std::fs::write(&external_target_2, b"RAW-2").unwrap();
        std::fs::write(&external_target_3, b"RAW-3").unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(photo.clone()), &ctx);

        // Inject malicious path-traversal & absolute cache filenames across all 3 layer types.
        app.sidecar.ai_enhance.denoise_cache_file =
            Some(external_target_1.to_string_lossy().into_owned());
        app.sidecar.ai_enhance.denoise_enabled = true;
        app.sidecar.ai_enhance.remove_cache_file = Some("../precious_2.arw".to_owned());
        app.sidecar.ai_enhance.remove_enabled = true;
        app.sidecar.ai_enhance.super_res_cache_file =
            Some(external_target_3.to_string_lossy().into_owned());
        app.sidecar.ai_enhance.super_res_enabled = true;

        assert!(app.enabled_ai_layer_specs().is_empty());
        assert!(
            RawrApp::validated_ai_cache_paths_for_sidecar(
                &app.sidecar,
                Some(&photo),
                &app.ai_cache_dir,
            )
            .is_err()
        );

        // Attempting to clear all 3 layers must NEVER delete any external file and must
        // preserve unsupported metadata rather than silently erasing external targets.
        app.panel_action(
            DevelopPanelOutput {
                clear_ai_denoise_layer: true,
                clear_ai_remove_layer: true,
                clear_ai_super_res_layer: true,
                ..Default::default()
            },
            &ctx,
        );

        assert_eq!(std::fs::read(&external_target_1).unwrap(), b"RAW-1");
        assert_eq!(std::fs::read(&external_target_2).unwrap(), b"RAW-2");
        assert_eq!(std::fs::read(&external_target_3).unwrap(), b"RAW-3");
        assert!(app.sidecar.ai_enhance.denoise_cache_file.is_some());
        assert!(app.sidecar.ai_enhance.remove_cache_file.is_some());
        assert!(app.sidecar.ai_enhance.super_res_cache_file.is_some());
    });
}

#[test]
fn ai_cache_ownership_and_persist_before_delete_protects_other_photos_and_failed_saves() {
    test_app("ai_cache_ownership_and_txn", |app, folder| {
        let ctx = Context::default();
        let photo_a = folder.join("OWN_A.png");
        let photo_b = folder.join("OWN_B.png");
        image::RgbImage::from_pixel(16, 16, image::Rgb([70, 80, 90]))
            .save(&photo_a)
            .unwrap();
        image::RgbImage::from_pixel(16, 16, image::Rgb([90, 80, 70]))
            .save(&photo_b)
            .unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(photo_a.clone()), &ctx);

        let img_a = generate_synthetic_bayer_raw(16, 16);
        let fname_a = app
            .save_ai_layer_cache("denoise", &img_a)
            .expect("owned denoise generation for photo A");
        let path_a = app.ai_cache_dir.join(&fname_a);
        assert!(path_a.is_file());
        app.sidecar.ai_enhance.denoise_cache_file = Some(fname_a.clone());
        app.sidecar.ai_enhance.denoise_enabled = true;
        app.persist();

        // 1. Copying photo A's cache filename into photo B's sidecar MUST NOT display or delete
        //    photo A's `.rawrai` file.
        app.select(Some(photo_b.clone()), &ctx);
        app.sidecar.ai_enhance.denoise_cache_file = Some(fname_a.clone());
        app.sidecar.ai_enhance.denoise_enabled = true;
        assert!(app.enabled_ai_layer_specs().is_empty());
        assert!(
            RawrApp::validated_ai_cache_paths_for_sidecar(
                &app.sidecar,
                Some(&photo_b),
                &app.ai_cache_dir,
            )
            .is_err()
        );
        app.panel_action(
            DevelopPanelOutput {
                clear_ai_denoise_layer: true,
                ..Default::default()
            },
            &ctx,
        );
        assert!(
            path_a.is_file(),
            "clearing a copied foreign reference on photo B must NOT delete photo A's cache file"
        );
        assert_eq!(
            app.sidecar.ai_enhance.denoise_cache_file.as_deref(),
            Some(fname_a.as_str())
        );

        // 2. Clearing photo A's OWN AI layer when sidecar persistence fails MUST keep both
        //    the on-disk `.rawrai` cache and the sidecar reference intact.
        app.select(Some(photo_a.clone()), &ctx);
        let rawr_json = folder.join("OWN_A.rawr.json");
        std::fs::remove_file(&rawr_json).unwrap();
        std::fs::create_dir(&rawr_json).unwrap();

        app.panel_action(
            DevelopPanelOutput {
                clear_ai_denoise_layer: true,
                ..Default::default()
            },
            &ctx,
        );
        assert!(
            path_a.is_file(),
            "failed sidecar save must NOT delete owned .rawrai cache file"
        );
        assert_eq!(
            app.sidecar.ai_enhance.denoise_cache_file.as_deref(),
            Some(fname_a.as_str())
        );
        assert!(app.error.is_some());

        // 3. Completing a new AI generation while sidecar save is blocked deletes the uncommitted
        //    new generation file and keeps the previously committed generation intact.
        let fname_gen2 = app
            .save_ai_layer_cache("denoise", &img_a)
            .expect("second generation filename");
        assert_ne!(fname_gen2, fname_a);
        let path_gen2 = app.ai_cache_dir.join(&fname_gen2);
        assert!(path_gen2.is_file());
        let (ai_tx, ai_rx) = mpsc::channel();
        ai_tx
            .send(AiJobMsg::Done(Ok(AiJobResult::Denoise {
                image: Arc::new(img_a),
                cache_file: Some(fname_gen2),
                strength: 0.7,
            })))
            .unwrap();
        app.pending_ai = Some(PendingAiJob {
            session_id: app.photo_session_id,
            target_path: Some(photo_a.clone()),
            label: "Denoise gen2".to_owned(),
            cancel_flag: None,
            rx: ai_rx,
        });
        app.poll(&ctx);

        assert!(
            path_a.is_file(),
            "previously committed generation must remain intact when sidecar save fails"
        );
        assert!(
            !path_gen2.exists(),
            "uncommitted new generation must be cleaned up when sidecar save fails"
        );
        assert_eq!(
            app.sidecar.ai_enhance.denoise_cache_file.as_deref(),
            Some(fname_a.as_str())
        );

        std::fs::remove_dir(&rawr_json).unwrap();
    });
}

#[test]
fn ai_regeneration_post_json_failure_retains_committed_cache_and_cancel_cleans_stale() {
    test_app("ai_post_json_and_stale_cancel", |app, folder| {
        let ctx = Context::default();
        let photo = folder.join("POST_JSON.png");
        image::RgbImage::from_pixel(16, 16, image::Rgb([110, 120, 130]))
            .save(&photo)
            .unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(photo.clone()), &ctx);

        let img = generate_synthetic_bayer_raw(16, 16);
        let gen1 = app
            .save_ai_layer_cache("denoise", &img)
            .expect("gen1 filename");
        let gen1_path = app.ai_cache_dir.join(&gen1);
        app.sidecar.ai_enhance.denoise_cache_file = Some(gen1.clone());
        app.sidecar.ai_enhance.denoise_enabled = true;
        app.try_persist().unwrap();
        assert!(gen1_path.is_file());

        // 1. Force a post-JSON persistence failure by replacing POST_JSON.xmp with a directory:
        //    `.rawr.json` commits gen2 cleanly, then `.xmp` fails (`AfterJsonCommit`).
        let xmp_path = folder.join("POST_JSON.xmp");
        let _ = std::fs::remove_file(&xmp_path);
        std::fs::create_dir(&xmp_path).unwrap();

        let gen2 = app
            .save_ai_layer_cache("denoise", &img)
            .expect("gen2 filename");
        let gen2_path = app.ai_cache_dir.join(&gen2);
        assert_ne!(gen1, gen2);
        assert!(gen2_path.is_file());

        let (tx, rx) = mpsc::channel();
        tx.send(AiJobMsg::Done(Ok(AiJobResult::Denoise {
            image: Arc::new(img.clone()),
            cache_file: Some(gen2.clone()),
            strength: 0.65,
        })))
        .unwrap();
        app.pending_ai = Some(PendingAiJob {
            session_id: app.photo_session_id,
            target_path: Some(photo.clone()),
            label: "Denoise gen2".to_owned(),
            cancel_flag: None,
            rx,
        });
        app.poll(&ctx);

        // On-disk `.rawr.json` committed `gen2`, so `gen2` MUST NOT be deleted and `gen1` is
        // also retained until full persistence succeeds.
        assert!(
            gen2_path.is_file(),
            "post-JSON persistence failure must NEVER delete the newly committed AI cache"
        );
        assert!(
            gen1_path.is_file(),
            "post-JSON persistence failure should retain the previous generation too"
        );
        assert_eq!(
            rawr_catalog::load_sidecar(&photo)
                .ai_enhance
                .denoise_cache_file
                .as_deref(),
            Some(gen2.as_str())
        );
        assert_eq!(
            app.sidecar.ai_enhance.denoise_cache_file.as_deref(),
            Some(gen2.as_str())
        );
        assert!(app.error.is_some());
        std::fs::remove_dir(&xmp_path).unwrap();

        // 2. Cancelling an in-flight AI job via `cancel_active_photo_async_jobs` moves its
        //    receiver to `stale_ai_receivers`, so late results clean up uncommitted `.rawrai`.
        let gen3 = app
            .save_ai_layer_cache("denoise", &img)
            .expect("gen3 filename");
        let gen3_path = app.ai_cache_dir.join(&gen3);
        assert!(gen3_path.is_file());
        let (stale_tx, stale_rx) = mpsc::channel();
        app.pending_ai = Some(PendingAiJob {
            session_id: app.photo_session_id,
            target_path: Some(photo.clone()),
            label: "Denoise gen3".to_owned(),
            cancel_flag: None,
            rx: stale_rx,
        });
        app.cancel_active_photo_async_jobs();
        assert!(app.pending_ai.is_none());
        assert_eq!(app.stale_ai_receivers.len(), 1);

        stale_tx
            .send(AiJobMsg::Done(Ok(AiJobResult::Denoise {
                image: Arc::new(img),
                cache_file: Some(gen3),
                strength: 0.7,
            })))
            .unwrap();
        app.poll(&ctx);
        assert!(
            !gen3_path.exists(),
            "cancelled AI job's late uncommitted generation file must be deleted on poll"
        );
        assert!(app.stale_ai_receivers.is_empty());
    });
}

#[test]
fn relocating_active_photo_reloads_migrated_ai_sidecar_and_missing_filename_errors() {
    test_app("relocate_active_reloads_ai_cache", |app, folder| {
        let ctx = Context::default();
        let photo = folder.join("ACTIVE_MOVE.png");
        image::RgbImage::from_pixel(16, 16, image::Rgb([100, 120, 140]))
            .save(&photo)
            .unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(photo.clone()), &ctx);

        let img = generate_synthetic_bayer_raw(16, 16);
        let gen1 = app
            .save_ai_layer_cache("denoise", &img)
            .expect("gen1 filename");
        app.sidecar.ai_enhance.denoise_cache_file = Some(gen1.clone());
        app.sidecar.ai_enhance.denoise_enabled = true;
        app.try_persist().unwrap();

        // Rename the active photo via execute_batch_rename_previews: active sidecar MUST
        // reload the migrated cache filename so subsequent edits do NOT write stale `gen1` back!
        let renamed = folder.join("ACTIVE_RENAMED.png");
        let previews = vec![rawr_catalog::BatchRenamePreview {
            old_path: photo.clone(),
            new_path: renamed.clone(),
            old_name: "ACTIVE_MOVE.png".to_owned(),
            new_name: "ACTIVE_RENAMED.png".to_owned(),
            conflict: false,
        }];
        app.execute_batch_rename_previews(&previews);
        super::wait_for_relocation(app, &ctx);
        assert_eq!(app.selected.as_deref(), Some(renamed.as_path()));
        let migrated_fname = app
            .sidecar
            .ai_enhance
            .denoise_cache_file
            .clone()
            .expect("migrated filename loaded into active sidecar");
        assert_ne!(
            migrated_fname, gen1,
            "active sidecar must be updated to the migrated cache generation"
        );

        // Saving a follow-up Develop edit on the renamed photo must preserve valid ownership!
        app.recipe.exposure = 0.5;
        app.commit();
        let saved_sc = rawr_catalog::load_sidecar(&renamed);
        assert_eq!(
            saved_sc.ai_enhance.denoise_cache_file.as_deref(),
            Some(migrated_fname.as_str())
        );
        assert!(
            rawr_ai::resolve_owned_ai_cache_path(
                &app.ai_cache_dir,
                &renamed,
                "denoise",
                &migrated_fname,
            )
            .is_ok()
        );

        // Enabled AI layer with `cache_file: None` must fail strictly instead of silently falling back.
        let mut broken_sc = rawr_core::SidecarDocument::default();
        broken_sc.ai_enhance.denoise_enabled = true;
        broken_sc.ai_enhance.denoise_cache_file = None;
        assert!(
            crate::RawrApp::validated_ai_cache_paths_for_sidecar(
                &broken_sc,
                Some(&renamed),
                &app.ai_cache_dir
            )
            .is_err(),
            "enabled AI layer without filename must return an explicit error"
        );

        // Even when a higher-priority enabled layer (`super_res`) is valid, a broken lower-priority
        // enabled layer (`denoise_enabled = true, denoise_cache_file = None`) must fail strict loading.
        let sr_fname = rawr_ai::cache_filename_for_media_generation(&renamed, "super_res");
        rawr_ai::save_enhanced_image_cache(&app.ai_cache_dir.join(&sr_fname), &img).unwrap();
        let mut mixed_sc = rawr_core::SidecarDocument::default();
        mixed_sc.ai_enhance.super_res_enabled = true;
        mixed_sc.ai_enhance.super_res_cache_file = Some(sr_fname);
        mixed_sc.ai_enhance.denoise_enabled = true;
        mixed_sc.ai_enhance.denoise_cache_file = None;
        assert!(
            crate::app::decode_gpu::load_active_ai_decoded_for_sidecar_checked(
                &mixed_sc,
                &renamed,
                &app.ai_cache_dir,
            )
            .is_err(),
            "strict AI layer loader must validate all enabled layers, not only the first"
        );
    });
}

#[test]
fn proxy_blocks_ai_generation_dirty_batch_denoise_merges_and_print_book_protect_originals() {
    use crate::app::types::{BatchDenoiseMsg, BatchDenoiseSummary, PendingBatchDenoise};

    test_app("pass4_app_guards", |app, folder| {
        let ctx = Context::default();
        let photo = folder.join("ORIGINAL.tif");
        image::RgbImage::from_pixel(24, 24, image::Rgb([110, 120, 130]))
            .save(&photo)
            .unwrap();
        let orig_bytes = std::fs::read(&photo).unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(photo.clone()), &ctx);

        // 1. Print TIFF, Print PDF, and Book PDF must all refuse overwriting an original photo.
        let print_state = crate::modules_view::PrintViewState::default();
        let entries = app.entries.clone();
        let mut dummy_loader =
            |_p: &std::path::Path, _edge: u32| Ok((16u32, 16u32, vec![128u8; 16 * 16 * 4]));
        assert!(
            crate::modules_view::export_print_sheet_tiff_with_loader(
                &print_state,
                &entries,
                &photo,
                &mut dummy_loader,
            )
            .is_err()
        );
        assert!(
            crate::modules_view::compose_print_pages_pdf_with_loader(
                &print_state,
                &entries,
                &photo,
                &mut dummy_loader,
            )
            .is_err()
        );
        let book_state = crate::modules_view::BookViewState {
            pages: vec![crate::modules_view::BookPage {
                layout: crate::modules_view::BookPageLayout::FullBleedCover,
                photo_paths: vec![photo.clone()],
                caption: String::new(),
            }],
            ..Default::default()
        };
        assert!(
            crate::modules_view::export_book_to_pdf_with_loader(
                &book_state,
                &photo,
                &mut dummy_loader,
            )
            .is_err()
        );
        assert_eq!(
            std::fs::read(&photo).unwrap(),
            orig_bytes,
            "original photo must remain untouched after rejected Print/Book overwrite attempts"
        );

        // 2. Offline Smart Preview proxy provenance must refuse starting single-photo AI jobs.
        let proxy_img = Arc::new(generate_synthetic_bayer_raw(16, 16));
        app.accept_decoded_source(proxy_img, None, true, true, &ctx);
        assert!(app.raw_original_is_proxy);
        app.error = None;
        app.start_ai_denoise(0.5, &ctx);
        assert!(app.pending_ai.is_none());
        assert!(app.error.is_some());

        // 3. Dirty-session batch denoise completion must merge committed `ai_enhance` metadata
        //    without reverting concurrent unsaved Develop edits.
        let fresh_img = generate_synthetic_bayer_raw(16, 16);
        let batch_fname = rawr_ai::cache_filename_for_media_generation(&photo, "denoise");
        rawr_ai::save_enhanced_image_cache(&app.ai_cache_dir.join(&batch_fname), &fresh_img)
            .unwrap();
        let mut disk_sc = rawr_catalog::load_sidecar(&photo);
        disk_sc.ai_enhance.denoise_enabled = true;
        disk_sc.ai_enhance.denoise_cache_file = Some(batch_fname.clone());
        rawr_catalog::save_sidecar(&photo, &disk_sc).unwrap();

        // Simulate unsaved local Develop edits in memory while batch denoise finishes.
        app.recipe.exposure = 1.25;
        app.sidecar_dirty = true;
        let (tx, rx) = mpsc::channel();
        tx.send(BatchDenoiseMsg::PhotoCommitted {
            path: photo.clone(),
            ai_enhance: disk_sc.ai_enhance.clone(),
            superseded_old_cache: None,
        })
        .unwrap();
        tx.send(BatchDenoiseMsg::Done(BatchDenoiseSummary {
            succeeded: 1,
            failed: 0,
            cancelled: false,
            first_error: None,
        }))
        .unwrap();
        app.pending_batch_denoise = Some(PendingBatchDenoise {
            cancel_flag: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            rx,
        });
        app.poll(&ctx);

        assert_eq!(
            app.sidecar.ai_enhance.denoise_cache_file.as_deref(),
            Some(batch_fname.as_str()),
            "dirty session must adopt committed batch AI cache reference"
        );
        assert!(
            (app.recipe.exposure - 1.25).abs() < 1e-5,
            "dirty session must preserve concurrent Develop edits"
        );
    });
}

#[test]
fn batch_commit_before_poll_survives_active_save_and_switch_while_second_photo_runs() {
    use crate::app::types::{BatchDenoiseMsg, BatchDenoiseSummary, PendingBatchDenoise};
    test_app("batch-denoise-handoff", |app, folder| {
        let ctx = Context::default();
        let photo = folder.join("A.png");
        let next = folder.join("B.png");
        for p in [&photo, &next] {
            image::RgbImage::new(16, 16).save(p).unwrap();
        }
        app.open(folder.to_owned(), &ctx);
        app.select(Some(photo.clone()), &ctx);
        let img = generate_synthetic_bayer_raw(16, 16);
        let old = app.save_ai_layer_cache("denoise", &img).unwrap();
        app.sidecar.ai_enhance.denoise_cache_file = Some(old.clone());
        app.sidecar.ai_enhance.denoise_enabled = true;
        app.try_persist().unwrap();
        let (tx, rx) = mpsc::channel();
        app.pending_batch_denoise = Some(PendingBatchDenoise {
            cancel_flag: Default::default(),
            rx,
        });
        app.recipe.exposure = 1.5;
        let commit = Arc::clone(&app.batch_commit);
        let locked = commit.lock().unwrap();
        assert!(app.persist_sidecar_if_dirty().is_err());
        assert!(app.sidecar_dirty);
        drop(locked);
        crate::app::batch_denoise::commit_denoise_result(
            &commit,
            &tx,
            &app.ai_cache_dir,
            &photo,
            &img,
            0.5,
        )
        .unwrap();
        let new = load_sidecar(&photo).ai_enhance.denoise_cache_file.unwrap();
        assert_ne!(new, old);
        assert!(app.ai_cache_dir.join(&old).exists());
        app.persist_sidecar_if_dirty().unwrap();
        assert!(app.pending_batch_denoise.is_some());
        assert_eq!(
            app.sidecar.ai_enhance.denoise_cache_file.as_ref(),
            Some(&new)
        );
        let retired = app.ai_cache_dir.join(old);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while retired.exists() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(!retired.exists());
        app.recipe.exposure = 2.0;
        app.select(Some(next.clone()), &ctx);
        assert_eq!(app.selected, Some(next));
        let disk = load_sidecar(&photo);
        assert_eq!(disk.ai_enhance.denoise_cache_file, Some(new));
        assert_eq!(disk.active_recipe().exposure, 2.0);
        tx.send(BatchDenoiseMsg::Done(BatchDenoiseSummary {
            succeeded: 1,
            failed: 0,
            cancelled: true,
            first_error: None,
        }))
        .unwrap();
        app.poll(&ctx);
        assert!(app.pending_batch_denoise.is_none());
    });
}
