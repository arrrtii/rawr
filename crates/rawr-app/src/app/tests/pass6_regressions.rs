use super::{test_app, wait_for_relocation};
use crate::app::compose_actions::classify_save_as_overwrite_policy;
use crate::app::types::{
    AiCacheLayerKind, AiJobMsg, AiJobResult, BatchDenoiseMsg, BatchDenoiseSummary, PendingAiJob,
    PendingBatchDenoise,
};
use crate::library_view::QuickDevelopOp;
use egui::Context;
use rawr_catalog::{BatchRenamePreview, CatalogScope, load_sidecar};
use rawr_color::OutputColorSpace;
use rawr_core::ComposeDocument;
use rawr_decode::{DecodedPixels, generate_synthetic_bayer_raw};
use rawr_export::{
    ExportFormat, ExportSettings, MetadataPolicy, OutputOverwritePolicy, OutputSharpening,
    RenderedImageBuffer, ResizeMode, WatermarkSettings, export_rendered_image_to_path_with_policy,
};
use rawr_gpu::ViewportProxyMode;
use std::sync::atomic::Ordering;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

#[test]
fn pass6_sidecar_writer_coordination_alias_reconcile_quick_collection_and_tether() {
    test_app("pass6_coordination", |app, folder| {
        let ctx = Context::default();
        let mut paths = Vec::new();
        for i in 0..24 {
            let p = folder.join(format!("P_{i:02}.png"));
            image::RgbImage::from_pixel(12, 12, image::Rgb([80, 90, 100]))
                .save(&p)
                .unwrap();
            paths.push(p);
        }
        app.open(folder.to_owned(), &ctx);
        app.select(Some(paths[0].clone()), &ctx);
        app.selected_paths = paths.iter().cloned().collect();

        // 1. Active `pending_batch_denoise` must block starting async bulk edits BEFORE
        //    mutating the active photo in memory or on disk.
        let (bd_tx, bd_rx) = mpsc::channel();
        app.pending_batch_denoise = Some(PendingBatchDenoise {
            cancel_flag: Default::default(),
            rx: bd_rx,
        });
        let exp_before = app.recipe.exposure;
        app.apply_quick_develop(QuickDevelopOp::ExposureDelta(0.5));
        assert!(app.pending_bulk_edit.is_none());
        assert_eq!(app.recipe.exposure, exp_before);
        assert!(app.error.is_some());

        // 2. Non-active `guard_sidecar_write` during `batch_commit` contention must fail
        //    without marking the active photo's `sidecar_dirty = true`.
        app.sidecar_dirty = false;
        let gate = Arc::clone(&app.batch_commit);
        let held = gate.lock().unwrap();
        let res = app.update_non_active_curation_guarded(&paths[1], |c| c.rating = 5);
        assert!(res.is_err());
        assert!(
            !app.sidecar_dirty,
            "non-active write contention must never dirty the active photo"
        );
        drop(held);

        // 3. `PhotoCommitted` with an aliased path spelling (`./P_00.png`) still reconciles
        //    the active photo's `ai_enhance` metadata.
        let alias_p0 = folder.join(".").join("P_00.png");
        let img = generate_synthetic_bayer_raw(12, 12);
        let cache_name = rawr_ai::cache_filename_for_media_generation(&paths[0], "denoise");
        rawr_ai::save_enhanced_image_cache(&app.ai_cache_dir.join(&cache_name), &img).unwrap();
        let mut expected_ai = rawr_core::SidecarDocument::default().ai_enhance;
        expected_ai.denoise_enabled = true;
        expected_ai.denoise_cache_file = Some(cache_name.clone());
        bd_tx
            .send(BatchDenoiseMsg::PhotoCommitted {
                path: alias_p0,
                ai_enhance: expected_ai,
                superseded_old_cache: None,
            })
            .unwrap();
        bd_tx
            .send(BatchDenoiseMsg::Done(BatchDenoiseSummary {
                succeeded: 1,
                failed: 0,
                cancelled: false,
                first_error: None,
            }))
            .unwrap();
        app.poll(&ctx);
        assert_eq!(
            app.sidecar.ai_enhance.denoise_cache_file.as_deref(),
            Some(cache_name.as_str()),
            "aliased PhotoCommitted path must still reconcile active photo"
        );

        // 4. Quick Collection toggle must not update SQLite when sidecar save fails.
        let corrupt_json = folder.join("P_01.rawr.json");
        std::fs::write(&corrupt_json, b"{ corrupt json").unwrap();
        app.toggle_quick_collection_paths(std::slice::from_ref(&paths[1]));
        assert_eq!(
            app.catalog.quick_collection_count().unwrap(),
            0,
            "SQLite Quick Collection must stay unchanged when sidecar write fails"
        );
        std::fs::remove_file(&corrupt_json).unwrap();

        // 5. Tether capture arriving while relocation is busy is queued BEFORE `tether_seen`
        //    and ingested once relocation finishes.
        let tethered = folder.join("TETHER_01.png");
        image::RgbImage::from_pixel(12, 12, image::Rgb([40, 50, 60]))
            .save(&tethered)
            .unwrap();
        app.import_dialog
            .inject_disconnected_move_for_test(folder.to_owned(), Vec::new());
        assert!(app.relocation_busy());
        app.ingest_tether_capture(tethered.clone(), &ctx);
        assert!(!app.tether_seen.contains(&tethered));
        assert_eq!(app.pending_tether_captures.len(), 1);
        // Drain the injected move completion so relocation becomes idle, then poll tether queue.
        app.poll(&ctx);
        assert!(!app.relocation_busy());
        app.poll(&ctx);
        assert!(app.tether_seen.contains(&tethered));
        assert!(app.pending_tether_captures.is_empty());
    });
}

#[test]
fn pass6_compose_save_as_policy_protects_absent_existing_and_non_regular_targets() {
    test_app("pass6_save_as_policy", |_app, folder| {
        let out_absent = folder.join("brand_new.png");
        let policy_absent = classify_save_as_overwrite_policy(&out_absent).unwrap();
        assert_eq!(policy_absent, OutputOverwritePolicy::NoClobber);

        let buf = RenderedImageBuffer {
            width: 4,
            height: 4,
            rgba16_srgb: vec![32768u16; 4 * 4 * 4],
        };
        let settings = ExportSettings {
            output_dir: folder.to_owned(),
            filename_template: "{orig}".to_owned(),
            format: ExportFormat::Png,
            jpeg_quality: 95,
            color_space: OutputColorSpace::Srgb,
            embed_icc: false,
            resize: ResizeMode::Original,
            sharpening: OutputSharpening::None,
            metadata_policy: MetadataPolicy::StripAll,
            watermark: WatermarkSettings::default(),
        };

        // Competing file created between Save As confirmation and export promotion must not be clobbered!
        std::fs::write(&out_absent, b"third-party-precious").unwrap();
        assert!(
            export_rendered_image_to_path_with_policy(
                &buf,
                &out_absent,
                None,
                &settings,
                None,
                policy_absent,
            )
            .is_err()
        );
        assert_eq!(std::fs::read(&out_absent).unwrap(), b"third-party-precious");

        // Confirmed existing regular file captures exact SHA-256 digest.
        let policy_existing = classify_save_as_overwrite_policy(&out_absent).unwrap();
        assert!(matches!(
            policy_existing,
            OutputOverwritePolicy::ReplaceOwned(_)
        ));
        // If another writer replaces the occupant before promotion, replacement fails closed!
        std::fs::write(&out_absent, b"concurrently-replaced-content").unwrap();
        assert!(
            export_rendered_image_to_path_with_policy(
                &buf,
                &out_absent,
                None,
                &settings,
                None,
                policy_existing,
            )
            .is_err()
        );
        assert_eq!(
            std::fs::read(&out_absent).unwrap(),
            b"concurrently-replaced-content"
        );

        // Fresh policy matching current occupant replaces cleanly.
        let policy_fresh = classify_save_as_overwrite_policy(&out_absent).unwrap();
        export_rendered_image_to_path_with_policy(
            &buf,
            &out_absent,
            None,
            &settings,
            None,
            policy_fresh,
        )
        .expect("matching ReplaceOwned export should succeed");

        // Non-regular destination (directory) is rejected immediately.
        let dir_target = folder.join("subdir_target");
        std::fs::create_dir(&dir_target).unwrap();
        assert!(classify_save_as_overwrite_policy(&dir_target).is_err());
    });
}

#[test]
fn pass6_ai_object_removal_uses_full_res_pre_develop_source_and_reconciles_priority() {
    test_app("pass6_fullres_remove", |app, folder| {
        let ctx = Context::default();
        let photo = folder.join("MASTER.png");
        let (w, h) = (64u32, 48u32);
        // Flat mid-gray photo with a bright spot in the center.
        let mut img_rgb = image::RgbImage::from_pixel(w, h, image::Rgb([110, 110, 110]));
        for y in 20..28 {
            for x in 28..36 {
                img_rgb.put_pixel(x, y, image::Rgb([245, 20, 20]));
            }
        }
        img_rgb.save(&photo).unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(photo.clone()), &ctx);
        // Apply strong non-neutral Develop exposure AND AutoProxy mode!
        app.viewport_proxy_mode = ViewportProxyMode::AutoProxy;
        app.recipe.exposure = 2.5;
        app.sidecar.active_recipe_mut().exposure = 2.5;

        // Also enable an existing Super Resolution cache so we verify priority reconciliation.
        let sr_img = generate_synthetic_bayer_raw(w, h);
        let sr_fname = app.save_ai_layer_cache("super_res", &sr_img).unwrap();
        // Save a full-res linear photo as super_res cache so dimensions and untouched pixels are deterministic.
        let master_decoded = rawr_decode::DecodeChain::new().decode_path(&photo).unwrap();
        rawr_ai::save_enhanced_image_cache(&app.ai_cache_dir.join(&sr_fname), &master_decoded)
            .unwrap();
        app.sidecar.ai_enhance.super_res_cache_file = Some(sr_fname.clone());
        app.sidecar.ai_enhance.super_res_enabled = true;
        app.try_persist().unwrap();
        app.decoded = Some(Arc::new(master_decoded.clone()));
        app.raw_original_is_proxy = false;

        app.start_ai_object_remove(vec![[0.5, 0.5, 0.08]], &ctx);
        assert!(app.pending_ai.is_some());
        let deadline = Instant::now() + Duration::from_secs(30);
        while app.pending_ai.is_some() && Instant::now() < deadline {
            app.poll(&ctx);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(app.pending_ai.is_none(), "AI object removal timed out");
        assert!(app.error.is_none(), "unexpected error: {:?}", app.error);

        // Priority reconciliation: `remove_enabled` is true, `super_res_enabled` disabled
        // while keeping `super_res_cache_file` intact on disk.
        let disk_sc = load_sidecar(&photo);
        assert!(disk_sc.ai_enhance.remove_enabled);
        assert!(!disk_sc.ai_enhance.super_res_enabled);
        assert!(app.ai_cache_dir.join(&sr_fname).is_file());
        let rem_fname = disk_sc
            .ai_enhance
            .remove_cache_file
            .clone()
            .expect("remove cache persisted");
        let cached = rawr_ai::load_enhanced_image_cache(&app.ai_cache_dir.join(&rem_fname))
            .expect("cached remove layer readable");
        assert_eq!((cached.width, cached.height), (w, h));

        // Corner pixel (0, 0) was untouched by the center stroke -> MUST preserve exact
        // pre-Develop linear Rec.2020 f16 value (no +2.5 EV exposure baked in!).
        match (&master_decoded.pixels, &cached.pixels) {
            (
                DecodedPixels::LinearRec2020F16 { rgba_f16: orig },
                DecodedPixels::LinearRec2020F16 { rgba_f16: out },
            ) => {
                assert_eq!(
                    &out[0..4],
                    &orig[0..4],
                    "untouched corner pixel must remain bit-exact pre-Develop linear Rec.2020 f16"
                );
            }
            _ => panic!("expected LinearRec2020F16 pixels"),
        }
    });
}

#[test]
fn pass6_compose_rename_remaps_doc_base_history_and_pending_undo() {
    test_app("pass6_compose_history_remap", |app, folder| {
        let ctx = Context::default();
        let old_photo = folder.join("COMP_A.png");
        let new_photo = folder.join("COMP_B.png");
        image::RgbImage::from_pixel(16, 16, image::Rgb([90, 100, 110]))
            .save(&old_photo)
            .unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(old_photo.clone()), &ctx);
        app.compose
            .set_base_rgba8(16, 16, vec![128u8; 16 * 16 * 4], Some(old_photo.clone()), 1);
        app.compose.add_solid_fill_layer();
        app.compose.add_blank_pixel_layer();
        assert!(app.compose.history.len() >= 3);
        app.save_compose_rawrcomp().unwrap();
        assert!(ComposeDocument::sidecar_path_for(&old_photo).is_file());
        app.compose.pending_undo = Some(("In-Flight Brush".to_owned(), app.compose.doc.clone()));

        // Rename active photo while Compose holds multiple history states and pending_undo.
        let previews = vec![BatchRenamePreview {
            old_path: old_photo.clone(),
            new_path: new_photo.clone(),
            old_name: "COMP_A.png".to_owned(),
            new_name: "COMP_B.png".to_owned(),
            conflict: false,
        }];
        app.execute_batch_rename_previews(&previews);
        wait_for_relocation(app, &ctx);

        // Immediate Save targets new_photo (is_initialized_for_photo must be true!).
        assert!(app.compose.is_initialized_for_photo(Some(&new_photo)));
        assert_eq!(
            app.compose
                .pending_undo
                .as_ref()
                .and_then(|(_, d)| d.base_photo_path.as_deref()),
            Some(new_photo.as_path())
        );
        app.save_compose_rawrcomp().unwrap();
        assert!(ComposeDocument::sidecar_path_for(&new_photo).is_file());
        assert!(!ComposeDocument::sidecar_path_for(&old_photo).exists());

        // Undo, Redo, and History Jump must ALL keep `base_photo_path == Some(new_photo)`
        // and autosave must NEVER recreate `COMP_A.png.rawrcomp`!
        assert!(app.compose.undo());
        assert_eq!(
            app.compose.doc.base_photo_path.as_deref(),
            Some(new_photo.as_path())
        );
        app.autosave_compose_if_dirty().unwrap();
        assert!(!ComposeDocument::sidecar_path_for(&old_photo).exists());

        assert!(app.compose.redo());
        assert_eq!(
            app.compose.doc.base_photo_path.as_deref(),
            Some(new_photo.as_path())
        );

        assert!(app.compose.jump_to_history(0));
        assert_eq!(
            app.compose.doc.base_photo_path.as_deref(),
            Some(new_photo.as_path())
        );
        app.autosave_compose_if_dirty().unwrap();
        assert!(ComposeDocument::sidecar_path_for(&new_photo).is_file());
        assert!(!ComposeDocument::sidecar_path_for(&old_photo).exists());
    });
}

#[test]
fn pass6_import_move_disconnect_reconciles_partial_moves_and_clears_busy() {
    test_app("pass6_import_disconnect", |app, folder| {
        let ctx = Context::default();
        let src = folder.join("OLD.png");
        let dst_dir = folder.join("imported");
        std::fs::create_dir_all(&dst_dir).unwrap();
        let dst = dst_dir.join("NEW.png");
        image::RgbImage::from_pixel(12, 12, image::Rgb([70, 80, 90]))
            .save(&src)
            .unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(src.clone()), &ctx);

        // Simulate partial move already completed on disk before worker thread panicked.
        std::fs::rename(&src, &dst).unwrap();
        app.import_dialog
            .inject_disconnected_move_for_test(dst_dir, vec![(src.clone(), dst.clone())]);
        assert!(app.import_dialog.is_running());
        assert!(app.import_dialog.move_pending());

        app.poll(&ctx);
        assert!(
            !app.import_dialog.is_running() && !app.import_dialog.move_pending(),
            "disconnected import move worker must clear spinner and busy state"
        );
        assert_eq!(
            app.selected.as_deref(),
            Some(dst.as_path()),
            "partial moved_pairs must still reconcile active selection"
        );
        assert!(
            app.error.is_some(),
            "disconnected import worker must report explicit error"
        );
    });
}

#[test]
fn pass6_deferred_ai_commit_retries_on_contention_and_cleans_up_on_cancel() {
    test_app("pass6_deferred_ai_commit", |app, folder| {
        let ctx = Context::default();
        let photo = folder.join("DEFER.png");
        image::RgbImage::from_pixel(16, 16, image::Rgb([100, 110, 120]))
            .save(&photo)
            .unwrap();
        app.open(folder.to_owned(), &ctx);
        app.select(Some(photo.clone()), &ctx);

        let img = generate_synthetic_bayer_raw(16, 16);
        let gen1 = app.save_ai_layer_cache("denoise", &img).unwrap();
        let gen1_path = app.ai_cache_dir.join(&gen1);
        assert!(gen1_path.is_file());

        // Hold `batch_commit` while `pending_batch_denoise` is active so single-photo AI commit
        // encounters `TryLockError::WouldBlock` and defers cleanly instead of deleting `gen1`.
        let (_bd_tx, bd_rx) = mpsc::channel();
        app.pending_batch_denoise = Some(PendingBatchDenoise {
            cancel_flag: Default::default(),
            rx: bd_rx,
        });
        let (ai_tx, ai_rx) = mpsc::channel();
        ai_tx
            .send(AiJobMsg::Done(Ok(AiJobResult::Denoise {
                image: Arc::new(img.clone()),
                cache_file: Some(gen1.clone()),
                strength: 0.5,
            })))
            .unwrap();
        app.pending_ai = Some(PendingAiJob {
            session_id: app.photo_session_id,
            target_path: Some(photo.clone()),
            label: "Denoise".to_owned(),
            cancel_flag: None,
            rx: ai_rx,
        });

        let gate = Arc::clone(&app.batch_commit);
        let held = gate.lock().unwrap();
        app.poll(&ctx);
        assert!(
            app.pending_ai_commit.is_some(),
            "contended AI completion must defer into pending_ai_commit"
        );
        assert!(
            gen1_path.is_file(),
            "deferred AI completion must NOT delete its newly written .rawrai cache"
        );
        drop(held);

        // Next poll acquires the lock and commits cleanly.
        app.poll(&ctx);
        assert!(app.pending_ai_commit.is_none());
        assert_eq!(
            load_sidecar(&photo)
                .ai_enhance
                .denoise_cache_file
                .as_deref(),
            Some(gen1.as_str())
        );
        assert!(gen1_path.is_file());

        // Deferred commit cancelled before retry must delete its uncommitted .rawrai immediately.
        let gen2 = app.save_ai_layer_cache("denoise", &img).unwrap();
        let gen2_path = app.ai_cache_dir.join(&gen2);
        app.pending_ai_commit = Some(crate::app::types::DeferredAiLayerCommit {
            session_id: app.photo_session_id,
            target_path: Some(photo),
            kind: AiCacheLayerKind::Denoise,
            cache_file: gen2,
            denoise_meta: Some(("Test".to_owned(), 0.4)),
            image: Arc::new(img),
            success_banner: "Done".to_owned(),
            disable_higher_priority_layers: false,
        });
        app.cancel_active_photo_async_jobs();
        assert!(app.pending_ai_commit.is_none());
        assert!(
            !gen2_path.exists(),
            "cancelling active photo async jobs must delete uncommitted deferred AI cache"
        );
    });
}

#[test]
fn pass6_publish_status_refresh_cancels_superseded_task_and_computes_single_pass() {
    test_app("pass6_publish_cancel", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("PUB1.png");
        let p2 = folder.join("PUB2.png");
        for p in [&p1, &p2] {
            image::RgbImage::from_pixel(12, 12, image::Rgb([80, 120, 160]))
                .save(p)
                .unwrap();
        }
        app.open(folder.to_owned(), &ctx);
        let pub_dir = folder.join("published");
        std::fs::create_dir_all(&pub_dir).unwrap();
        let svc_id = app
            .catalog
            .create_publish_service("WebExport", &pub_dir, "{}")
            .unwrap();
        app.catalog
            .add_photos_to_publish_service(svc_id, &[p1, p2])
            .unwrap();
        app.set_scope(CatalogScope::PublishService(svc_id));

        // First refresh spawns a cancellable refresh task.
        app.refresh_publish_services();
        let first_cancel = app
            .pending_publish_status_refresh
            .as_ref()
            .map(|(_, c, _)| Arc::clone(c))
            .expect("publish refresh started");

        // Second refresh immediately supersedes & cancels the first task.
        app.refresh_publish_services();
        assert!(
            first_cancel.load(Ordering::Acquire),
            "superseded publish status refresh must have its cancel flag tripped"
        );

        let deadline = Instant::now() + Duration::from_secs(10);
        while app.pending_publish_status_refresh.is_some() && Instant::now() < deadline {
            app.poll(&ctx);
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(app.pending_publish_status_refresh.is_none());
        assert_eq!(app.library_view_state.active_publish_pending_count, 2);
        let sidebar_pending = app
            .library_view_state
            .publish_services
            .iter()
            .find(|s| s.id == svc_id)
            .map(|s| s.pending_count);
        assert_eq!(sidebar_pending, Some(2));
    });
}

#[test]
fn option_a_bulk_switch_guard_add_in_place_reconcile_alias_remap_and_qc_post_json() {
    use crate::app::color_proof::rasterize_remove_strokes_in_source_space_r8;
    use crate::app::types::PendingBulkEdit;
    use rawr_catalog::{FolderOrganization, IngestMode};
    use rawr_core::GeometrySettings;
    use rawr_platform::ai_cache::canonicalize_media_identity;

    // 1. Inverse geometry mapping for AI Object Removal strokes (flip_h & crop_rect).
    let flip_geom = GeometrySettings {
        flip_h: true,
        ..Default::default()
    };
    let flipped = rasterize_remove_strokes_in_source_space_r8(
        &[[0.2, 0.5, 0.06]],
        128,
        128,
        200,
        200,
        &flip_geom,
    );
    let sample = |buf: &[u8], u: f32, v: f32| {
        let x = ((u * 128.0) as usize).min(127);
        let y = ((v * 128.0) as usize).min(127);
        buf[y * 128 + x]
    };
    assert!(
        sample(&flipped, 0.8, 0.5) > 200,
        "horizontally flipped stroke at displayed u=0.2 must map to source u=0.8"
    );
    assert_eq!(
        sample(&flipped, 0.2, 0.5),
        0,
        "horizontally flipped stroke must not paint unflipped u=0.2"
    );

    let crop_geom = GeometrySettings {
        crop_rect: [0.25, 0.25, 0.75, 0.75],
        ..Default::default()
    };
    let cropped = rasterize_remove_strokes_in_source_space_r8(
        &[[0.1, 0.1, 0.08]],
        128,
        128,
        200,
        200,
        &crop_geom,
    );
    assert!(
        sample(&cropped, 0.30, 0.30) > 200,
        "cropped displayed (0.1, 0.1) inside [0.25..0.75] must map to source (0.30, 0.30)"
    );
    assert_eq!(
        sample(&cropped, 0.10, 0.10),
        0,
        "outside-crop source region must remain unmasked"
    );

    test_app("option_a_app_guards", |app, folder| {
        let ctx = Context::default();
        let a = folder.join("A.png");
        let b = folder.join("B.png");
        for p in [&a, &b] {
            image::RgbImage::from_pixel(16, 16, image::Rgb([100, 110, 120]))
                .save(p)
                .unwrap();
        }
        app.open(folder.to_owned(), &ctx);
        app.select(Some(a.clone()), &ctx);

        // 2. While `pending_bulk_edit` targets B, selecting B is refused cleanly while A
        //    remains editable.
        let (_btx, brx) = mpsc::channel();
        app.pending_bulk_edit = Some(PendingBulkEdit {
            scope_session_id: app.scope_session_id,
            targets: [canonicalize_media_identity(&b)].into_iter().collect(),
            rx: brx,
        });
        app.select(Some(b.clone()), &ctx);
        assert_eq!(
            app.selected.as_deref(),
            Some(a.as_path()),
            "must refuse switching onto a photo currently targeted by pending_bulk_edit"
        );
        app.curate(None, |c| c.rating = 2)
            .expect("non-targeted active photo A remains editable");
        app.pending_bulk_edit = None;

        // 3. Add In Place import with keyword reconciles already-open photo A so a follow-up
        //    rating save preserves the imported keyword.
        let mut imported_doc = load_sidecar(&a);
        imported_doc
            .curation
            .keywords
            .push("imported_kw".to_owned());
        app.catalog.persist_sidecar(&a, &imported_doc).unwrap();
        app.handle_import_completion(
            crate::import_dialog::ImportCompletion {
                view: crate::import_dialog::ImportView {
                    active: Some(rawr_catalog::load_sidecar_checked(&a)),
                    subfolders: None,
                },
                mode: IngestMode::AddInPlace,
                organization: FolderOrganization::Flat,
                writes_sidecar_metadata: true,
                imported_paths: vec![a.clone()],
                moved_pairs: Vec::new(),
                dest_dir: folder.to_owned(),
                target_album_id: None,
                skipped_duplicates: 0,
                errors: Vec::new(),
            },
            &ctx,
        );
        app.curate(None, |c| c.rating = 5).unwrap();
        let final_a = load_sidecar(&a);
        assert_eq!(final_a.curation.rating, 5);
        assert!(
            final_a.curation.keywords.iter().any(|k| k == "imported_kw"),
            "follow-up save after Add In Place must preserve imported keywords"
        );

        // 4. Lexical alias remapping matches `folder/../shoot/A.png` against `folder/A.png`
        //    even when `pre_move_canon` is empty (e.g. import completion).
        let aliased_a = folder.join("..").join("shoot").join("A.png");
        let moved_a = folder.join("A_RENAMED.png");
        std::fs::rename(&a, &moved_a).unwrap();
        app.selected = Some(aliased_a);
        app.remap_relocated_paths(
            vec![(a.clone(), moved_a.clone())],
            None,
            &std::collections::HashMap::new(),
            &ctx,
        );
        assert_eq!(
            app.selected.as_deref(),
            Some(moved_a.as_path()),
            "lexical alias normalization must reconcile stored key with parent-segment alias"
        );
        std::fs::rename(&moved_a, &a).unwrap();
        app.selected = Some(a.clone());

        // 5. Committing a new Denoise layer disables higher-priority `remove_enabled` and
        //    `super_res_enabled` while preserving their cache files on disk.
        let img = generate_synthetic_bayer_raw(16, 16);
        let sr_f = app.save_ai_layer_cache("super_res", &img).unwrap();
        let rem_f = app.save_ai_layer_cache("remove", &img).unwrap();
        let dn_f = app.save_ai_layer_cache("denoise", &img).unwrap();
        app.sidecar.ai_enhance.super_res_cache_file = Some(sr_f.clone());
        app.sidecar.ai_enhance.super_res_enabled = true;
        app.sidecar.ai_enhance.remove_cache_file = Some(rem_f.clone());
        app.sidecar.ai_enhance.remove_enabled = true;
        app.try_persist().unwrap();

        let (dn_tx, dn_rx) = mpsc::channel();
        dn_tx
            .send(AiJobMsg::Done(Ok(AiJobResult::Denoise {
                image: Arc::new(img),
                cache_file: Some(dn_f),
                strength: 0.6,
            })))
            .unwrap();
        app.pending_ai = Some(PendingAiJob {
            session_id: app.photo_session_id,
            target_path: Some(a.clone()),
            label: "Denoise".to_owned(),
            cancel_flag: None,
            rx: dn_rx,
        });
        app.poll(&ctx);
        assert!(app.sidecar.ai_enhance.denoise_enabled);
        assert!(!app.sidecar.ai_enhance.super_res_enabled);
        assert!(!app.sidecar.ai_enhance.remove_enabled);
        assert!(app.ai_cache_dir.join(&sr_f).is_file());
        assert!(app.ai_cache_dir.join(&rem_f).is_file());

        // 6. Quick Collection post-JSON failure (.xmp blocked by dir) keeps UI & SQLite in sync
        //    with the committed `.rawr.json`.
        let b_xmp = folder.join("B.xmp");
        let _ = std::fs::remove_file(&b_xmp);
        std::fs::create_dir(&b_xmp).unwrap();
        app.toggle_quick_collection_paths(std::slice::from_ref(&b));
        assert!(load_sidecar(&b).curation.in_quick_collection);
        assert_eq!(
            app.catalog.quick_collection_count().unwrap(),
            1,
            "SQLite Quick Collection must match committed .rawr.json on post-JSON XMP failure"
        );
        std::fs::remove_dir(&b_xmp).unwrap();

        // 7. Escape closing batch rename dialog cancels any pending preview immediately.
        app.batch_rename_dialog.open_dialog();
        app.close_top_modal();
        assert!(!app.batch_rename_dialog.open);
    });
}
