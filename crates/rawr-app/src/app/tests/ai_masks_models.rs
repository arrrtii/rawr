use super::test_app;
use crate::app::types::{
    FaceDownloadMsg, ModelDownloadMsg, ModelDownloadTarget, PendingFaceDownload,
    PendingModelDownload,
};
use crate::app::{RawrApp, detect_nvidia_gpu};
use crate::canvas::CanvasAction;
use crate::develop_panel::{ActiveCanvasTool, DevelopPanelOutput, DevelopTab};
use crate::library_view::WorkspaceMode;
use crate::theme;
use egui::{Context, Pos2, RawInput, Rect, Shape, vec2};
use rawr_ai::{
    AiError, AiMaskTarget, AiModelKind, DenoiseModelId, DownloadProgress, FaceModelId,
    GeneratedMask, ModelManager, ModelTier, PeopleMaskPart,
};
use rawr_catalog::load_sidecar;
use rawr_core::{LocalAdjustments, LocalMask, MaskCombineOp};
use rawr_decode::generate_synthetic_bayer_raw;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

#[test]
fn ai_raster_mask_inserts_into_recipe_selects_and_commits() {
    test_app("ai_mask", |app, folder| {
        let ctx = Context::default();
        let photo = folder.join("landscape.jpg");
        std::fs::write(&photo, []).unwrap();
        app.open(folder.to_owned(), &ctx);
        app.mode = WorkspaceMode::Develop;

        let generated = GeneratedMask {
            target: AiMaskTarget::Sky,
            width: 16,
            height: 12,
            alpha_r8: vec![200u8; 16 * 12],
            engine_label: "Test".to_owned(),
            elapsed_ms: 1.0,
        };
        app.apply_generated_ai_mask(generated, None);

        assert_eq!(app.recipe.masks.len(), 1);
        assert_eq!(app.recipe.masks[0].name, "AI Sky");
        assert_eq!(app.develop_state.selected_mask, Some(0));
        assert_eq!(app.overlays.selected_mask_overlay, Some(0));
        assert!(app.history.can_undo());
        assert!(matches!(
            app.recipe.masks[0].sub_masks[0],
            rawr_core::SubMask::Raster {
                width: 16,
                height: 12,
                op: MaskCombineOp::Add,
                ..
            }
        ));
        assert!(app.pending_brush_save.is_some());
        app.persist_sidecar_if_dirty().unwrap();
        let saved = load_sidecar(&photo);
        assert_eq!(saved.active_recipe().masks.len(), 1);
        assert_eq!(saved.active_recipe().masks[0].name, "AI Sky");
    });
}

#[test]
fn people_mask_status_localizes_the_part_and_person_number() {
    crate::i18n::select(Some("ja"));
    let label = RawrApp::people_mask_label(PeopleMaskPart::FaceSkin, Some(1));
    assert!(label.contains("顔の肌"));
    assert!(label.contains(&tr_format!("Person {0}", 2)));
    assert_eq!(
        RawrApp::people_mask_label(PeopleMaskPart::FaceSkin, None),
        "顔の肌"
    );
    crate::i18n::select(Some("en"));
}

#[test]
fn model_download_queue_deduplicates_and_rechecks_installed_files() {
    test_app("model_queue", |app, _| {
        use ModelDownloadTarget::{Catalog, Denoise, Face};
        let ctx = Context::default();
        let dir = app.develop_state.model_manager.models_dir.clone();
        std::fs::create_dir_all(&dir).unwrap();
        let installed = Catalog(AiModelKind::SkySegmentation, ModelTier::Standard);
        std::fs::write(dir.join(installed.default_filename()), [1]).unwrap();
        let active = Catalog(AiModelKind::NeuralDenoise, ModelTier::Standard);
        let (tx, rx) = mpsc::channel();
        app.pending_download = Some(PendingModelDownload {
            target: active,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            rx,
        });
        let denoise = Denoise(DenoiseModelId::RawForgeTreeNet);
        let face = Face(FaceModelId::YuNetDetector);
        let portrait = Catalog(AiModelKind::PeopleSegment, ModelTier::Standard);
        app.start_model_downloads(
            vec![
                installed,
                active,
                Denoise(DenoiseModelId::ScunetPsnr),
                Denoise(DenoiseModelId::Auto),
                Denoise(DenoiseModelId::BuiltinNlm),
                denoise,
                face,
                portrait,
                Catalog(AiModelKind::PeopleSegment, ModelTier::NvidiaCuda),
            ],
            &ctx,
        );
        app.start_model_downloads(vec![face, denoise], &ctx);
        assert_eq!(app.pending_download_queue, [denoise, face, portrait]);

        // Simulate files installed externally while the first worker was busy.
        for target in [active, denoise, face, portrait] {
            std::fs::write(dir.join(target.default_filename()), [1]).unwrap();
        }
        let path = dir.join(active.default_filename());
        tx.send(ModelDownloadMsg::Done(Ok(path))).unwrap();
        app.poll(&ctx);
        assert!(app.pending_download_queue.is_empty());
        assert!(app.pending_download.is_none());
        assert!(app.pending_face_download.is_none());
        assert!(app.model_download_error.is_none());
    });
}

#[test]
fn model_download_queue_stops_on_face_failure_and_cancellation() {
    test_app("model_queue_stop", |app, _| {
        let ctx = Context::default();
        let (tx, rx) = mpsc::channel();
        let id = FaceModelId::YuNetDetector;
        app.pending_face_download = Some(PendingFaceDownload {
            id,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            rx,
        });
        app.start_download_all_mask_models(ModelTier::Standard, &ctx);
        assert_eq!(app.pending_download_queue.len(), 7);
        assert!(
            app.pending_download_queue
                .contains(&ModelDownloadTarget::Catalog(
                    AiModelKind::SubjectMatting,
                    ModelTier::Standard,
                ))
        );
        tx.send(FaceDownloadMsg::Done(Err(AiError::Http("offline".into()))))
            .unwrap();
        app.poll(&ctx);
        assert!(app.pending_face_download.is_none());
        assert!(app.pending_download_queue.is_empty());
        assert!(
            app.model_download_error
                .as_deref()
                .is_some_and(|s| s.contains("YuNet") && s.contains("offline"))
        );

        let (tx, rx) = mpsc::channel();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        app.pending_face_download = Some(PendingFaceDownload {
            id,
            cancel_flag: Arc::clone(&cancel_flag),
            rx,
        });
        app.start_download_all_mask_models(ModelTier::Standard, &ctx);
        app.cancel_model_downloads();
        assert!(cancel_flag.load(Ordering::Acquire));
        assert!(app.pending_download_queue.is_empty());
        tx.send(FaceDownloadMsg::Done(Err(AiError::Cancelled)))
            .unwrap();
        app.poll(&ctx);
        assert!(app.pending_face_download.is_none());
        assert!(app.people_state.face_download_status.is_none());
        assert!(app.pending_download.is_none());
    });
}

#[test]
fn onnx_model_import_delete_and_ui_status_wiring() {
    assert!(detect_nvidia_gpu(0x10DE, "Generic Adapter"));
    assert!(detect_nvidia_gpu(0, "NVIDIA GeForce RTX 5070 Ti"));
    assert!(!detect_nvidia_gpu(0x1002, "AMD Radeon RX 7900 XTX"));

    test_app("onnx_models", |app, folder| {
        let models_dir = folder.join("models");
        app.develop_state.model_manager = ModelManager::new(models_dir);
        app.mode = WorkspaceMode::Develop;
        app.decoded = Some(Arc::new(generate_synthetic_bayer_raw(96, 64)));

        assert!(
            !app.develop_state
                .model_manager
                .is_installed(AiModelKind::NeuralDenoise)
        );
        assert!(app.develop_state.active_download.is_none());

        // Empty file import fails cleanly into `app.error`.
        let empty_file = folder.join("empty.onnx");
        std::fs::write(&empty_file, []).unwrap();
        app.import_local_model_from_path(
            AiModelKind::NeuralDenoise,
            ModelTier::Standard,
            &empty_file,
        );
        assert!(app.error.is_some());
        assert!(
            !app.develop_state
                .model_manager
                .is_installed(AiModelKind::NeuralDenoise)
        );

        // Non-empty model file imports cleanly into Standard tier and updates status banner.
        let dummy_payload = vec![0xABu8; 4096];
        let local_onnx = folder.join("custom_scunet.onnx");
        std::fs::write(&local_onnx, &dummy_payload).unwrap();
        app.import_local_model_from_path(
            AiModelKind::NeuralDenoise,
            ModelTier::Standard,
            &local_onnx,
        );
        assert!(app.error.is_none());
        assert!(
            app.develop_state
                .model_manager
                .is_installed_for_tier(AiModelKind::NeuralDenoise, ModelTier::Standard)
        );
        assert_eq!(
            app.develop_state
                .model_manager
                .installed_size_bytes_for_tier(AiModelKind::NeuralDenoise, ModelTier::Standard),
            Some(dummy_payload.len() as u64)
        );
        assert!(
            app.status_banner
                .as_deref()
                .is_some_and(|s| s.contains("SCUNet-PSNR"))
        );

        // Also import an HQ NvidiaCuda model (NAFNet-SIDD-width64) and verify tier resolution.
        app.import_local_model_from_path(
            AiModelKind::NeuralDenoise,
            ModelTier::NvidiaCuda,
            &local_onnx,
        );
        assert!(
            app.develop_state
                .model_manager
                .is_installed_for_tier(AiModelKind::NeuralDenoise, ModelTier::NvidiaCuda)
        );
        assert!(
            app.status_banner
                .as_deref()
                .is_some_and(|s| s.contains("NAFNet-SIDD-width64"))
        );

        // Verify Masks tab with expanded ONNX Models drawer, NVIDIA tier switcher, live download
        // progress bar scoped by (kind, tier), and status banner fit cleanly at 1280x800.
        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);
        app.develop_state.is_nvidia_gpu = true;
        app.develop_state.model_manager.preferred_tier = ModelTier::NvidiaCuda;
        app.develop_state.active_tab = DevelopTab::Masks;
        app.develop_state.open_onnx_drawer_once = true;
        app.develop_state.active_download = Some(DownloadProgress {
            kind: AiModelKind::SkySegmentation,
            tier: ModelTier::NvidiaCuda,
            denoise_model: None,
            bytes_downloaded: 1_572_864,
            total_bytes: Some(4_194_304),
        });
        let frame = || RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
            ..Default::default()
        };
        ctx.run_ui(frame(), |ui| app.frame(ui))
            .textures_delta
            .clear();
        let mut output = ctx.run_ui(frame(), |ui| app.frame(ui));
        output.textures_delta.clear();
        let mut text_rects: Vec<(Rect, String)> = Vec::new();
        let mut saw_progress = false;
        let mut saw_onnx_badge = false;
        let mut saw_nvidia_hint = false;
        let mut saw_birefnet = false;
        for shape in output.shapes {
            if let Shape::Text(text) = shape.shape {
                let rect = text.galley.rect.translate(text.pos.to_vec2());
                if !shape.clip_rect.intersects(rect) {
                    continue;
                }
                let label = text.galley.text();
                if label.is_empty() {
                    continue;
                }
                if label.contains("1.5 / 4.0 MB") {
                    saw_progress = true;
                }
                if label == "ONNX GPU Ready" || label == "Installed" {
                    saw_onnx_badge = true;
                }
                if label.contains("NVIDIA GPU detected") {
                    saw_nvidia_hint = true;
                }
                if label.contains("BEN2 (FP16)") {
                    saw_birefnet = true;
                }
                for (other, title) in &text_rects {
                    assert!(
                        !rect.shrink(1.).intersects(other.shrink(1.)),
                        "Overlapping ONNX drawer labels {label} and {title} at {rect:?} and {other:?}"
                    );
                }
                text_rects.push((rect, label.to_owned()));
                assert!(
                    rect.left() >= shape.clip_rect.left() - 1.
                        && rect.right() <= shape.clip_rect.right() + 1.,
                    "Clipped ONNX drawer label {label:?} at {rect:?} vs clip {:?}",
                    shape.clip_rect
                );
            }
        }
        assert!(
            saw_progress,
            "expected live download progress text in ONNX drawer"
        );
        assert!(
            saw_onnx_badge,
            "expected installed ONNX status badge in drawer"
        );
        assert!(
            saw_nvidia_hint,
            "expected NVIDIA GPU detected hint in drawer"
        );
        assert!(
            saw_birefnet,
            "expected BEN2 (FP16) card when NvidiaCuda tier is active"
        );

        // Delete removes installed weights in both tiers and updates status banner cleanly.
        app.develop_state.active_download = None;
        app.delete_ai_model(AiModelKind::NeuralDenoise, ModelTier::NvidiaCuda);
        assert!(app.error.is_none());
        assert!(
            !app.develop_state
                .model_manager
                .is_installed_for_tier(AiModelKind::NeuralDenoise, ModelTier::NvidiaCuda)
        );
        app.delete_ai_model(AiModelKind::NeuralDenoise, ModelTier::Standard);
        assert!(app.error.is_none());
        assert!(
            !app.develop_state
                .model_manager
                .is_installed_for_tier(AiModelKind::NeuralDenoise, ModelTier::Standard)
        );
        assert!(
            app.status_banner
                .as_deref()
                .is_some_and(|s| s.contains("Removed") && s.contains("Built-in Fallback"))
        );
    });
}

#[test]
fn rapid_object_prompts_apply_only_the_last_request_and_keep_other_rasters() {
    test_app("rapid_object", |app, _| {
        let ctx = Context::default();
        app.decoded = Some(Arc::new(generate_synthetic_bayer_raw(96, 64)));
        app.canvas.tool = ActiveCanvasTool::AiObjectPoints;
        let mut points = Vec::new();
        for (u, positive) in [(0.5, true), (0.7, false), (0.44, true)] {
            points.push(rawr_core::ObjectPromptPoint {
                uv: [u, 0.5],
                positive,
            });
            app.start_ai_object_prompt(None, points.clone(), Vec::new(), true, &ctx);
        }
        wait_for_detection(app, &ctx);
        assert_eq!(app.recipe.masks.len(), 1);
        let first = &mut app.recipe.masks[0];
        assert!(matches!(first.sub_masks[0].ai_source(),
            Some(rawr_core::AiMaskSource::ObjectPrompt {points: applied,..}) if *applied==points));
        if let rawr_core::SubMask::Raster { op, .. } = &mut first.sub_masks[0] {
            *op = MaskCombineOp::Subtract;
        }
        let sky = GeneratedMask {
            target: AiMaskTarget::Sky,
            width: 1,
            height: 1,
            alpha_r8: vec![127],
            engine_label: "test".into(),
            elapsed_ms: 0.,
        }
        .into_submask_with_source(
            MaskCombineOp::Add,
            Some(rawr_core::AiMaskSource::Target {
                target_id: "sky".into(),
            }),
        );
        first.sub_masks.insert(0, sky.clone());
        points.pop();
        app.start_ai_object_prompt(None, points, Vec::new(), true, &ctx);
        wait_for_detection(app, &ctx);
        assert_eq!(app.recipe.masks.len(), 1);
        assert_eq!(app.recipe.masks[0].sub_masks[0], sky);
        assert_eq!(
            app.recipe.masks[0].sub_masks[1].op(),
            MaskCombineOp::Subtract
        );
        assert_eq!(app.develop_state.active_submask, 1);
    });
}

fn wait_for_detection(app: &mut RawrApp, ctx: &Context) {
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while app.pending_ai.is_some() {
        assert!(
            std::time::Instant::now() < deadline,
            "detector never completed"
        );
        app.poll(ctx);
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn cancelled_or_outdated_detection_cannot_replace_current_masks() {
    test_app("cancel_detect", |app, _| {
        let ctx = Context::default();
        app.decoded = Some(Arc::new(generate_synthetic_bayer_raw(96, 64)));
        app.start_ai_mask(AiMaskTarget::Sky, &ctx);
        assert!(app.develop_state.ai_can_cancel);
        app.cancel_ai_job();
        wait_for_detection(app, &ctx);
        assert!(app.recipe.masks.is_empty());

        for target in [AiMaskTarget::Subject, AiMaskTarget::Sky] {
            app.apply_generated_ai_mask(
                GeneratedMask {
                    target,
                    width: 2,
                    height: 1,
                    alpha_r8: vec![128, 200],
                    engine_label: "test".into(),
                    elapsed_ms: 0.,
                },
                None,
            );
        }
        app.recipe.masks[1].ai_stale = true;
        let untouched = app.recipe.masks[0].clone();
        app.start_update_stale_ai_masks(&ctx);
        app.recipe.masks.swap(0, 1);
        let reordered = app.recipe.masks.clone();
        wait_for_detection(app, &ctx);
        assert_eq!(app.recipe.masks, reordered);
        app.start_update_stale_ai_masks(&ctx);
        wait_for_detection(app, &ctx);
        assert_eq!(app.recipe.masks[1], untouched);
        assert!(!app.recipe.masks[0].ai_stale);
        assert_ne!(app.recipe.masks[0].sub_masks, reordered[0].sub_masks);
    });
}

#[test]
fn ai_object_prompt_creates_and_refines_mask_in_place() {
    test_app("ai_object_prompt_refine", |app, _folder| {
        let ctx = Context::default();
        let image = generate_synthetic_bayer_raw(96, 64);
        app.decoded = Some(Arc::new(image));
        app.canvas.tool = ActiveCanvasTool::AiObjectPoints;

        let p_pos = rawr_core::ObjectPromptPoint {
            uv: [0.5, 0.5],
            positive: true,
        };
        let p_neg = rawr_core::ObjectPromptPoint {
            uv: [0.15, 0.15],
            positive: false,
        };

        // 1. Initial prompt creates a new "AI Object" mask with AiMaskSource::ObjectPrompt.
        app.handle_canvas_action(
            CanvasAction::RunAiObjectPrompt {
                box_uv: None,
                points: vec![p_pos],
                brush_strokes: Vec::new(),
                refine_active: false,
            },
            &ctx,
        );
        for _ in 0..80 {
            app.poll(&ctx);
            if app.pending_ai.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert_eq!(app.recipe.masks.len(), 1);
        let first_id = app.recipe.masks[0].id.clone();
        assert_eq!(app.recipe.masks[0].name, "AI Object");
        assert_eq!(
            app.active_object_prompt_mask_id.as_deref(),
            Some(first_id.as_str())
        );
        assert_eq!(app.canvas.tool, ActiveCanvasTool::AiObjectPoints);
        assert!(matches!(
            app.recipe.masks[0].sub_masks[0].ai_source(),
            Some(rawr_core::AiMaskSource::ObjectPrompt {
                box_uv: None,
                points,
                brush_strokes,
            }) if points == &[p_pos] && brush_strokes.is_empty()
        ));

        // 2. Second prompt with refine_active=true updates the SAME mask in-place.
        let stroke = vec![[0.42, 0.45], [0.58, 0.55]];
        app.handle_canvas_action(
            CanvasAction::RunAiObjectPrompt {
                box_uv: Some([0.25, 0.25, 0.75, 0.75]),
                points: vec![p_pos, p_neg],
                brush_strokes: vec![stroke.clone()],
                refine_active: true,
            },
            &ctx,
        );
        for _ in 0..80 {
            app.poll(&ctx);
            if app.pending_ai.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert_eq!(
            app.recipe.masks.len(),
            1,
            "refinement prompt must update the active AI Object mask in-place"
        );
        assert_eq!(app.recipe.masks[0].id, first_id);
        assert!(matches!(
            app.recipe.masks[0].sub_masks[0].ai_source(),
            Some(rawr_core::AiMaskSource::ObjectPrompt {
                box_uv: Some(_),
                points,
                brush_strokes,
            }) if points == &[p_pos, p_neg] && brush_strokes == &[stroke]
        ));

        // 3. Clearing the prompt session detaches active_object_prompt_mask_id.
        app.panel_action(
            DevelopPanelOutput {
                clear_object_prompt: true,
                ..Default::default()
            },
            &ctx,
        );
        assert!(app.active_object_prompt_mask_id.is_none());
        assert_eq!(app.canvas.object_prompt_summary(), (false, 0, 0));
    });
}

#[test]
fn apply_auto_retouch_batch_generates_strictly_unique_mask_ids() {
    test_app("retouch_unique_mask_ids", |app, _folder| {
        let make_mask = |name: &str| LocalMask {
            id: String::new(),
            name: name.to_owned(),
            enabled: true,
            inverted: false,
            opacity: 1.0,
            sub_masks: Vec::new(),
            sub_mask_inverted: Vec::new(),
            raster_feather: 0.0,
            raster_expand: 0.0,
            auto_group: None,
            ai_stale: false,
            base_adjustments: None,
            adjustments: LocalAdjustments::default(),
        };

        app.apply_auto_retouch_batch(
            "Batch 1",
            None,
            vec![make_mask("Skin"), make_mask("Eyes")],
            &[],
            "Test",
            1.0,
        );
        assert_eq!(app.recipe.masks.len(), 2);

        // Delete the first mask so len() shrinks while mask #2's id remains in self.recipe.masks.
        app.recipe.masks.remove(0);
        assert_eq!(app.recipe.masks.len(), 1);

        // Applying another batch must never collide with existing IDs or within the batch.
        app.apply_auto_retouch_batch(
            "Batch 2",
            None,
            vec![make_mask("Skin"), make_mask("Teeth"), make_mask("Lips")],
            &[],
            "Test",
            1.0,
        );
        assert_eq!(app.recipe.masks.len(), 4);
        let unique_ids: HashSet<&str> = app.recipe.masks.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(
            unique_ids.len(),
            app.recipe.masks.len(),
            "all retouch mask IDs must be strictly unique, got {:?}",
            app.recipe
                .masks
                .iter()
                .map(|m| m.id.as_str())
                .collect::<Vec<_>>()
        );
    });
}

#[test]
fn gen_fill_delete_respects_face_worker_and_drains_queued_models_on_completion() {
    test_app("delete-face-queue", |app, _| {
        let ctx = Context::default();
        let (_face_tx, rx) = mpsc::channel();
        app.pending_face_download = Some(PendingFaceDownload {
            id: FaceModelId::YuNetDetector,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            rx,
        });
        app.delete_generative_fill_model(Default::default(), &ctx);
        assert!(app.pending_gen_fill_delete.is_none());
        app.pending_face_download = None;
        let target =
            ModelDownloadTarget::Catalog(AiModelKind::SkySegmentation, ModelTier::Standard);
        let dir = &app.develop_state.model_manager.models_dir;
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join(target.default_filename()), [1]).unwrap();
        for success in [true, false] {
            let (tx, rx) = mpsc::channel();
            app.pending_gen_fill_delete = Some(rx);
            app.pending_download_queue.push_back(target);
            if success {
                tx.send(("pack".into(), Ok(()))).unwrap();
            }
            drop(tx);
            app.poll(&ctx);
            assert!(app.pending_gen_fill_delete.is_none());
            assert!(app.pending_download_queue.is_empty());
            assert!(app.pending_download.is_none());
        }
    });
}
