use super::test_app;
use crate::app::types::{
    AiJobMsg, AiJobResult, ComposeAiTaskResult, DecodeResult, PendingAiJob, PendingMergeJob,
};
use crate::compose_view::{ComposeViewOutput, ComposeWorkspaceState};
use crate::library_view::WorkspaceMode;
use crate::theme;
use egui::{Context, Key, Modifiers, Pos2, RawInput, Rect, vec2};
use rawr_ai::{AiMaskTarget, GeneratedMask};
use rawr_catalog::load_sidecar;
use rawr_color::OutputColorSpace;
use rawr_core::{BuiltinSkyPreset, ComposeDocument, ComposeLayerMask, PickFlag};
use rawr_decode::{DecodeChain, generate_synthetic_bayer_raw};
use rawr_export::{DecodedPsdDocument, PsdLayerInput};
use rawr_merge::FocusStackOptions;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

#[test]
fn compose_detectors_use_the_document_base_without_a_decoded_photo() {
    use crate::compose_view::ComposeAiMaskKind;
    test_app("compose_mask_base", |app, _| {
        let ctx = Context::default();
        let mut pixels = [40, 110, 220, 255].repeat(96 * 64);
        for y in 18..55 {
            for x in 34..62 {
                let i = (y * 96 + x) * 4;
                pixels[i..i + 4].copy_from_slice(&[212, 158, 123, 255]);
            }
        }
        app.compose.set_base_rgba8(96, 64, pixels, None, 1);
        assert!(app.decoded.is_none());
        for kind in [
            ComposeAiMaskKind::Subject,
            ComposeAiMaskKind::Sky,
            ComposeAiMaskKind::Depth,
            ComposeAiMaskKind::PeopleFace,
        ] {
            app.compose.selection = None;
            app.start_compose_ai_selection(kind, &ctx);
            let deadline = Instant::now() + Duration::from_secs(30);
            while app.compose_ai_rx.is_some() {
                assert!(Instant::now() < deadline, "{kind:?} timed out");
                app.poll(&ctx);
                std::thread::sleep(Duration::from_millis(5));
            }
            let mask =
                app.compose.selection.as_ref().unwrap_or_else(|| {
                    panic!("no {kind:?} selection, {:?}", app.compose.status_note)
                });
            assert_eq!((mask.width, mask.height), (96, 64));
            assert_eq!(mask.alpha_r8.len(), 96 * 64);
            assert!(mask.alpha_r8.iter().any(|&a| a > 0), "{kind:?}");
        }
    });
}

#[test]
fn compose_workspace_switch_ai_sky_mask_and_multilayer_psd_roundtrip() {
    use crate::macos_menu::MacMenuCommand;

    test_app("compose_sky_and_psd_roundtrip", |app, _folder| {
        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);
        let image = generate_synthetic_bayer_raw(96, 64);
        app.decoded = Some(Arc::new(image));
        app.bump_compose_base_revision();

        // Switch into Compose via macOS menu command & verify MacMenuState sync.
        app.handle_mac_menu_command(MacMenuCommand::WorkspaceCompose, &ctx);
        assert_eq!(app.mode, WorkspaceMode::Compose);
        assert!(app.mac_menu_state().workspace_compose);

        // Render one frame so Compose lazily syncs the Smart RAW base image.
        let raw_input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
            ..Default::default()
        };
        ctx.run_ui(raw_input, |ui| app.frame(ui))
            .textures_delta
            .clear();
        assert!(
            app.compose
                .is_base_synced(app.selected.as_deref(), app.compose_base_revision),
            "Compose base should sync lazily on entering WorkspaceMode::Compose"
        );

        // Trigger one-click AI Sky Replacement through ComposeViewOutput and poll until done.
        app.handle_compose_output(
            ComposeViewOutput {
                request_ai_sky_replacement: Some(BuiltinSkyPreset::GoldenSunset),
                ..Default::default()
            },
            &ctx,
        );
        assert!(app.compose_ai_rx.is_some());
        let deadline = Instant::now() + Duration::from_secs(15);
        while app.compose_ai_rx.is_some() {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for Compose AI Sky Replacement"
            );
            app.poll(&ctx);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            app.error.is_none(),
            "unexpected error after AI Sky Replacement: {:?}",
            app.error
        );
        assert!(
            app.compose.doc.layers.len() >= 2,
            "expected Smart RAW base + AI Sky layer, got {}",
            app.compose.doc.layers.len()
        );
        let sky_layer = app
            .compose
            .doc
            .layers
            .iter()
            .find(|l| matches!(l.kind, rawr_core::ComposeLayerKind::SkyReplacement(_)))
            .expect("AI Sky Replacement layer must be present");
        assert!(
            sky_layer.mask.is_some(),
            "AI Sky Replacement layer must carry an attached AI sky mask"
        );

        // Extract multi-layer PSD payload, encode -> decode, and re-import into Compose.
        let (w, h, layers, merged_rgb8) = app
            .compose
            .render_layers_for_psd()
            .expect("render_layers_for_psd should succeed");
        assert_eq!((w, h), (96, 64));
        assert!(layers.len() >= 2);
        let psd_inputs: Vec<PsdLayerInput> = layers
            .into_iter()
            .map(|l| PsdLayerInput {
                name: l.name,
                visible: l.visible,
                opacity: l.opacity,
                fill_opacity: l.fill_opacity,
                clipping: l.clipping,
                blend_mode_key: l.blend_mode_key,
                rgba8: l.rgba8,
                mask_r8: l.mask_r8,
                mask_inverted: l.mask_inverted,
            })
            .collect();
        let icc = OutputColorSpace::Srgb.encode_icc_bytes().ok();
        let psd_bytes = rawr_export::encode_psd_multilayer_rgba8(
            w,
            h,
            &psd_inputs,
            &merged_rgb8,
            icc.as_deref(),
            None,
        )
        .expect("encode_psd_multilayer_rgba8 should succeed");
        let decoded_psd = rawr_export::decode_psd_multilayer_rgba8(&psd_bytes)
            .expect("decode_psd_multilayer_rgba8 should succeed");
        assert_eq!((decoded_psd.width, decoded_psd.height), (w, h));
        assert_eq!(decoded_psd.layers.len(), psd_inputs.len());

        let mut reimported = ComposeWorkspaceState::new();
        let initial_layers = reimported.doc.layers.len();
        reimported.import_decoded_psd_layers(
            decoded_psd.width,
            decoded_psd.height,
            decoded_psd.layers,
        );
        assert_eq!(
            reimported.doc.layers.len(),
            initial_layers + psd_inputs.len(),
            "re-imported PSD layers must preserve all exported layers"
        );

        // Verify explicit GPU release action updates status cleanly.
        app.handle_compose_output(
            ComposeViewOutput {
                release_gpu_memory: true,
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(
            app.status_banner.as_deref(),
            Some("Released Compose GPU memory")
        );
    });
}

#[test]
fn focus_stack_requires_two_photos_and_merges_bracket_cleanly() {
    test_app("focus_stack_workflow", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("focus_near.png");
        let p2 = folder.join("focus_far.png");

        // Frame 1 sharp on the left, smooth on the right; Frame 2 sharp on the right.
        let mut img1 = image::RgbImage::new(64, 48);
        let mut img2 = image::RgbImage::new(64, 48);
        for y in 0..48u32 {
            for x in 0..64u32 {
                let checker = if ((x / 2) + (y / 2)) % 2 == 0 {
                    220u8
                } else {
                    40u8
                };
                if x < 32 {
                    img1.put_pixel(x, y, image::Rgb([checker, checker, checker]));
                    img2.put_pixel(x, y, image::Rgb([128, 128, 128]));
                } else {
                    img1.put_pixel(x, y, image::Rgb([128, 128, 128]));
                    img2.put_pixel(x, y, image::Rgb([checker, checker, checker]));
                }
            }
        }
        img1.save(&p1).unwrap();
        img2.save(&p2).unwrap();

        app.open(folder.to_owned(), &ctx);
        assert_eq!(app.entries.len(), 2);

        // Selecting fewer than 2 photos sets a clear status banner and does not launch.
        app.select(Some(p1.clone()), &ctx);
        app.start_focus_stack(&ctx);
        assert!(app.focus_stack_rx.is_none());
        assert_eq!(
            app.status_banner.as_deref(),
            Some("Select 2 or more photos in Library/Filmstrip to Focus Stack")
        );

        // Verify direct focus stack merge on decoded frames.
        let decoded_frames = vec![
            DecodeChain::new().decode_path(&p1).unwrap(),
            DecodeChain::new().decode_path(&p2).unwrap(),
        ];
        let merged_direct = rawr_merge::focus_stack::merge_focus_stack_decoded(
            &decoded_frames,
            &FocusStackOptions::default(),
        )
        .expect("merge_focus_stack_decoded should succeed on 2 frames");
        assert_eq!((merged_direct.width, merged_direct.height), (64, 48));
        assert!(
            merged_direct
                .metadata
                .decoder_backend
                .contains("Focus Stack"),
            "expected Focus Stack backend label, got {}",
            merged_direct.metadata.decoder_backend
        );

        // Selecting both photos launches background Focus Stack, writes Linear DNG, refreshes & opens it.
        app.selected_paths.insert(p1.clone());
        app.selected_paths.insert(p2.clone());
        app.start_focus_stack(&ctx);
        assert!(app.focus_stack_rx.is_some());
        let deadline = Instant::now() + Duration::from_secs(15);
        while app.focus_stack_rx.is_some() {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for Focus Stack background job"
            );
            app.poll(&ctx);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            app.error.is_none(),
            "Focus Stack reported unexpected error: {:?}",
            app.error
        );
        let out_path = app
            .selected
            .clone()
            .expect("Focus Stack should select and open the merged Linear DNG");
        assert!(out_path.exists(), "merged Linear DNG must exist on disk");
        assert!(
            out_path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.contains("_FocusStack") && n.ends_with(".dng")),
            "unexpected focus stack output filename: {}",
            out_path.display()
        );
        assert!(
            app.entries.iter().any(|e| e.path == out_path),
            "catalog should be refreshed with the merged Focus Stack photo"
        );
    });
}

#[test]
fn compose_shortcuts_do_not_corrupt_ratings_or_flags_and_autosave_on_leave() {
    test_app("compose_shortcuts_and_autosave", |app, folder| {
        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);
        let p1 = folder.join("compose_shot_1.png");
        let p2 = folder.join("compose_shot_2.png");
        image::RgbImage::from_pixel(64, 48, image::Rgb([110, 140, 180]))
            .save(&p1)
            .unwrap();
        image::RgbImage::from_pixel(64, 48, image::Rgb([180, 120, 90]))
            .save(&p2)
            .unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(p1.clone()), &ctx);
        app.curate_active_or_selection(|c| {
            c.rating = 4;
            c.flag = PickFlag::Picked;
        });
        assert_eq!(load_sidecar(&p1).curation.rating, 4);
        assert_eq!(load_sidecar(&p1).curation.flag, PickFlag::Picked);

        let decoded = DecodeChain::new().decode_path(&p1).unwrap();
        app.decoded = Some(Arc::new(decoded));
        app.set_mode(WorkspaceMode::Compose, &ctx);

        let raw_input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
            ..Default::default()
        };
        ctx.run_ui(raw_input, |ui| app.frame(ui))
            .textures_delta
            .clear();
        assert_eq!(app.mode, WorkspaceMode::Compose);

        // Pressing 0, 1, X, Shift+P, Shift+S, G, D in Compose must NOT corrupt rating/flag or leave Compose.
        for (key, modifiers) in [
            (Key::Num0, Modifiers::NONE),
            (Key::Num1, Modifiers::NONE),
            (Key::X, Modifiers::NONE),
            (Key::P, Modifiers::SHIFT),
            (Key::S, Modifiers::SHIFT),
            (Key::G, Modifiers::NONE),
            (Key::D, Modifiers::NONE),
        ] {
            let mut input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
                ..Default::default()
            };
            input.events.push(egui::Event::Key {
                key,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers,
            });
            ctx.run_ui(input, |ui| {
                app.shortcuts(ui.ctx());
            })
            .textures_delta
            .clear();
        }
        assert_eq!(app.mode, WorkspaceMode::Compose);
        assert_eq!(app.selected.as_ref(), Some(&p1));
        assert_eq!(
            load_sidecar(&p1).curation.rating,
            4,
            "Compose shortcuts must not overwrite star rating"
        );
        assert_eq!(
            load_sidecar(&p1).curation.flag,
            PickFlag::Picked,
            "Compose shortcuts must not overwrite pick/reject flag"
        );
        assert!(
            !app.gamut_warning,
            "Shift+S in Compose must not toggle gamut warning"
        );

        // Add a non-default Compose edit so needs_autosave() becomes true.
        app.compose.add_solid_fill_layer();
        assert!(app.compose.needs_autosave());
        let sidecar_path = ComposeDocument::sidecar_path_for(&p1);
        assert!(!sidecar_path.exists());

        // Leaving Compose must auto-save .rawrcomp, release GPU resources, AND preserve layers in memory.
        app.set_mode(WorkspaceMode::Develop, &ctx);
        assert_eq!(app.mode, WorkspaceMode::Develop);
        assert!(
            sidecar_path.exists(),
            "leaving Compose must auto-save .rawrcomp sidecar"
        );
        assert!(!app.compose.needs_autosave());
        assert_eq!(
            app.status_banner.as_deref(),
            Some("Released Compose GPU memory")
        );
        assert!(
            app.compose.doc.layers.len() >= 2,
            "leaving Compose must preserve ComposeDocument layers in memory"
        );
        let loaded_comp = ComposeDocument::load_from_path(&sidecar_path)
            .expect("auto-saved .rawrcomp must be readable");
        assert_eq!(loaded_comp.layers.len(), app.compose.doc.layers.len());
    });
}

#[test]
fn focus_stack_options_dialog_renders_and_starts_stack() {
    test_app("focus_stack_options_dialog", |app, folder| {
        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);
        let p1 = folder.join("fs_dlg_1.png");
        let p2 = folder.join("fs_dlg_2.png");
        image::RgbImage::from_pixel(48, 36, image::Rgb([90, 120, 150]))
            .save(&p1)
            .unwrap();
        image::RgbImage::from_pixel(48, 36, image::Rgb([150, 120, 90]))
            .save(&p2)
            .unwrap();

        app.open(folder.to_owned(), &ctx);
        app.selected_paths.insert(p1.clone());
        app.selected_paths.insert(p2.clone());

        // Triggering open_focus_stack via ComposeViewOutput opens the options dialog without auto-starting.
        app.handle_compose_output(
            ComposeViewOutput {
                open_focus_stack: true,
                ..Default::default()
            },
            &ctx,
        );
        assert!(app.focus_stack_dialog_open);
        assert!(app.focus_stack_rx.is_none());

        // Render a frame with the Focus Stack Options modal open.
        let raw_input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
            ..Default::default()
        };
        ctx.run_ui(raw_input, |ui| app.frame(ui))
            .textures_delta
            .clear();
        assert!(app.focus_stack_dialog_open);

        // Customize options and start focus stack directly via start_focus_stack_with_options.
        app.focus_stack_options.align_frames = true;
        app.focus_stack_options.compensate_breathing = true;
        app.focus_stack_options.use_pyramid_fusion = true;
        app.focus_stack_options.smooth_radius = 4;
        app.focus_stack_options.sharpness_power = 3.5;
        app.focus_stack_dialog_open = false;

        app.start_focus_stack_with_options(app.focus_stack_options.clone(), &ctx);
        assert!(app.focus_stack_rx.is_some());
        let deadline = Instant::now() + Duration::from_secs(15);
        while app.focus_stack_rx.is_some() {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for Focus Stack with custom options"
            );
            app.poll(&ctx);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            app.error.is_none(),
            "unexpected Focus Stack error: {:?}",
            app.error
        );
        assert!(
            app.selected.as_ref().is_some_and(|p| p.exists()),
            "merged Focus Stack DNG should be selected and present on disk"
        );
    });
}

#[test]
fn focus_stack_modal_blocks_shortcuts_and_closes_on_escape() {
    test_app("focus_stack_modal_escape", |app, folder| {
        let ctx = Context::default();
        theme::apply_darkroom_theme(&ctx);
        let p1 = folder.join("modal_guard.png");
        image::RgbImage::from_pixel(32, 24, image::Rgb([100, 120, 140]))
            .save(&p1)
            .unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(p1.clone()), &ctx);
        assert_eq!(load_sidecar(&p1).curation.rating, 0);

        app.focus_stack_dialog_open = true;
        assert!(
            app.any_modal_open(),
            "focus_stack_dialog_open must be recognized by any_modal_open()"
        );

        // Pressing a rating shortcut ('5') behind the open modal must be blocked.
        let mut rate_input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
            ..Default::default()
        };
        rate_input.events.push(egui::Event::Key {
            key: Key::Num5,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        });
        ctx.run_ui(rate_input, |ui| {
            app.shortcuts(ui.ctx());
        })
        .textures_delta
        .clear();
        assert!(app.focus_stack_dialog_open);
        assert_eq!(
            load_sidecar(&p1).curation.rating,
            0,
            "background shortcuts must not fire while Focus Stack modal is open"
        );

        // Pressing Escape must close the Focus Stack modal cleanly.
        let mut esc_input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
            ..Default::default()
        };
        esc_input.events.push(egui::Event::Key {
            key: Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        });
        ctx.run_ui(esc_input, |ui| {
            app.shortcuts(ui.ctx());
        })
        .textures_delta
        .clear();
        assert!(
            !app.focus_stack_dialog_open,
            "Escape must close focus_stack_dialog_open via close_top_modal()"
        );
        assert!(!app.any_modal_open());
    });
}

#[test]
fn stale_photo_session_id_drops_late_ai_and_compose_results() {
    test_app("stale_session_drops_async", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("SESSION_A.png");
        let p2 = folder.join("SESSION_B.png");
        image::RgbImage::from_pixel(32, 24, image::Rgb([90, 110, 130]))
            .save(&p1)
            .unwrap();
        image::RgbImage::from_pixel(32, 24, image::Rgb([130, 110, 90]))
            .save(&p2)
            .unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(p1.clone()), &ctx);
        let old_session = app.photo_session_id;

        // Simulate switching to p2 before a stale AI mask and stale Compose sky result arrive.
        app.select(Some(p2.clone()), &ctx);
        assert_ne!(app.photo_session_id, old_session);
        assert_eq!(app.selected.as_ref(), Some(&p2));
        assert!(app.recipe.masks.is_empty());
        let initial_compose_layers = app.compose.doc.layers.len();

        let (ai_tx, ai_rx) = mpsc::channel();
        let stale_mask = GeneratedMask {
            width: 8,
            height: 8,
            alpha_r8: vec![255; 64],
            target: AiMaskTarget::Subject,
            engine_label: "Test".to_owned(),
            elapsed_ms: 1.0,
        };
        ai_tx
            .send(AiJobMsg::Done(Ok(AiJobResult::Mask {
                generated: stale_mask,
                custom_name: Some("Stale Mask".to_owned()),
                source: None,
                replace_mask_id: None,
            })))
            .unwrap();
        app.pending_ai = Some(PendingAiJob {
            session_id: old_session,
            target_path: Some(p1.clone()),
            label: "Stale AI".to_owned(),
            cancel_flag: None,
            rx: ai_rx,
        });

        let (comp_tx, comp_rx) = mpsc::channel();
        comp_tx
            .send(ComposeAiTaskResult::SkyReplacement {
                preset: BuiltinSkyPreset::GoldenSunset,
                mask: ComposeLayerMask::new(8, 8, vec![255; 64]),
                engine_label: "Test".to_owned(),
                elapsed_ms: 1.0,
            })
            .unwrap();
        app.compose_ai_rx = Some((old_session, Some(p1.clone()), comp_rx));

        app.poll(&ctx);

        assert!(app.pending_ai.is_none());
        assert!(app.compose_ai_rx.is_none());
        assert!(
            app.recipe.masks.is_empty(),
            "stale AI result must not mutate newly selected photo recipe"
        );
        assert_eq!(
            app.compose.doc.layers.len(),
            initial_compose_layers,
            "stale Compose AI result must not mutate Compose layers for newly selected photo"
        );
    });
}

#[test]
fn session_reset_clears_pending_merge_and_compose_psd_import() {
    test_app("session_reset_clears_pending_jobs", |app, _folder| {
        let (_merge_tx, merge_rx) = mpsc::channel::<DecodeResult>();
        app.pending_merge = Some(PendingMergeJob {
            session_id: app.photo_session_id,
            label: "Merging HDR...".to_owned(),
            rx: merge_rx,
        });
        app.cancel_active_photo_async_jobs();
        assert!(
            app.pending_merge.is_none(),
            "cancel_active_photo_async_jobs must clear pending_merge"
        );

        let (_merge_tx2, merge_rx2) = mpsc::channel::<DecodeResult>();
        let (_psd_tx, psd_rx) = mpsc::channel::<Result<DecodedPsdDocument, String>>();
        app.pending_merge = Some(PendingMergeJob {
            session_id: app.photo_session_id,
            label: "Stitching Panorama...".to_owned(),
            rx: merge_rx2,
        });
        app.pending_compose_psd_import = Some((app.photo_session_id, psd_rx));
        app.reset_version();
        assert!(
            app.pending_merge.is_none(),
            "reset_version must clear pending_merge"
        );
        assert!(
            app.pending_compose_psd_import.is_none(),
            "reset_version must clear pending_compose_psd_import"
        );
    });
}

#[test]
fn open_in_memory_develop_clears_compose_session_buffers() {
    test_app("open_in_memory_clears_compose", |app, _folder| {
        app.compose
            .set_base_rgba8(64, 48, vec![255; 64 * 48 * 4], None, 42);
        app.compose.edit_mask_mode = true;
        assert!(app.compose.base_rgba8_slice().is_some());

        let img = Arc::new(generate_synthetic_bayer_raw(32, 24));
        app.open_in_memory_develop(img);

        assert!(app.compose.base_rgba8_slice().is_none());
        assert!(!app.compose.edit_mask_mode);
    });
}

#[test]
fn corrupt_compose_sidecar_with_unsaved_edits_blocks_transition() {
    test_app("corrupt_compose_blocks_transition", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("COMP_1.png");
        let p2 = folder.join("COMP_2.png");
        image::RgbImage::from_pixel(32, 24, image::Rgb([100, 120, 140]))
            .save(&p1)
            .unwrap();
        image::RgbImage::from_pixel(32, 24, image::Rgb([140, 120, 100]))
            .save(&p2)
            .unwrap();

        let corrupt_comp = b"{corrupt rawrcomp \xff";
        let comp_path = ComposeDocument::sidecar_path_for(&p1);
        std::fs::write(&comp_path, corrupt_comp).unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(p1.clone()), &ctx);
        app.decoded = Some(Arc::new(generate_synthetic_bayer_raw(32, 24)));
        app.set_mode(WorkspaceMode::Compose, &ctx);
        app.sync_compose_base();
        assert!(app.compose.sidecar_load_error.is_some());

        // User creates a new Compose layer on top of the corrupt sidecar -> leaving/switching MUST block.
        app.compose.add_solid_fill_layer();
        assert!(app.compose.has_unsaved_edits());
        assert!(!app.compose.needs_autosave());
        assert!(app.autosave_compose_if_dirty().is_err());
        assert!(!app.set_active_photo(Some(p2.clone()), &ctx));
        assert_eq!(app.selected.as_deref(), Some(p1.as_path()));
        assert_eq!(std::fs::read(&comp_path).unwrap(), corrupt_comp);

        // Explicit save backs up the corrupt .rawrcomp and clears the block.
        assert!(app.save_compose_rawrcomp().is_ok());
        assert!(app.compose.sidecar_load_error.is_none());
        assert!(app.set_active_photo(Some(p2.clone()), &ctx));
        assert_eq!(app.selected.as_deref(), Some(p2.as_path()));
    });
}

#[test]
fn save_compose_rawrcomp_refuses_overwrite_when_uninitialized_for_selected_photo() {
    test_app("save_compose_uninitialized_guard", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("GUARD_1.png");
        image::RgbImage::from_pixel(32, 24, image::Rgb([120, 120, 120]))
            .save(&p1)
            .unwrap();

        let existing = ComposeDocument::default();
        let comp_path = ComposeDocument::sidecar_path_for(&p1);
        existing.save_to_path(&comp_path).unwrap();
        let original_bytes = std::fs::read(&comp_path).unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(p1.clone()), &ctx);
        // Never entered Compose / never synced base for p1.
        assert!(!app.compose.is_initialized_for_photo(Some(&p1)));

        // Saving Compose while uninitialized MUST fail and leave the existing .rawrcomp untouched.
        assert!(app.save_compose_rawrcomp().is_err());
        assert_eq!(std::fs::read(&comp_path).unwrap(), original_bytes);
    });
}

#[test]
fn externally_corrupted_rawrcomp_blocks_autosave_and_mode_switch() {
    test_app("compose_external_corruption_guard", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("EXT_CORRUPT.png");
        image::RgbImage::from_pixel(32, 24, image::Rgb([110, 120, 130]))
            .save(&p1)
            .unwrap();

        app.open(folder.to_owned(), &ctx);
        app.select(Some(p1.clone()), &ctx);
        app.decoded = Some(Arc::new(generate_synthetic_bayer_raw(32, 24)));
        app.set_mode(WorkspaceMode::Compose, &ctx);
        app.sync_compose_base();
        assert!(app.compose.sidecar_load_error.is_none());

        // Another process damages `.rawrcomp` on disk AFTER RAWr loaded cleanly.
        let comp_path = ComposeDocument::sidecar_path_for(&p1);
        let damaged_bytes = b"{externally damaged rawrcomp \xff\xfe";
        std::fs::write(&comp_path, damaged_bytes).unwrap();

        app.compose.add_solid_fill_layer();
        assert!(app.compose.has_unsaved_edits());

        // Switching out of Compose triggers autosave, which MUST revalidate disk, fail closed,
        // keep RAWr in Compose mode, and leave the externally written bytes intact.
        app.set_mode(WorkspaceMode::Develop, &ctx);
        assert_eq!(
            app.mode,
            WorkspaceMode::Compose,
            "failed Compose autosave must block leaving Compose workspace"
        );
        assert_eq!(
            std::fs::read(&comp_path).unwrap(),
            damaged_bytes,
            "autosave must never silently overwrite an externally damaged .rawrcomp"
        );
        assert!(app.error.is_some());
        assert!(
            app.compose.sidecar_load_error.is_some(),
            "external corruption detected during autosave must arm recovery banner state"
        );

        // Triggering the recovery banner's Save action must back up and replace cleanly
        // (never looping indefinitely on protected autosave).
        assert!(app.save_active_photo_edits_with_recovery());
        assert!(app.compose.sidecar_load_error.is_none());

        // Strict Compose export base renderer must refuse offline disk photos even when
        // viewport `decoded` is populated.
        std::fs::remove_file(&p1).unwrap();
        let mut gpu_opt = None;
        let res = crate::RawrApp::render_compose_base_full_res_rgba16_with_gpu(
            Some(&p1),
            app.decoded.as_deref(),
            &app.sidecar,
            &app.ai_cache_dir,
            &app.recipe,
            &mut gpu_opt,
        );
        assert!(
            res.is_err(),
            "Compose export must reject offline disk photo instead of exporting viewport decoded/proxy"
        );
    });
}

#[test]
fn both_compose_exports_protect_every_hidden_link_and_base() {
    use crate::app::compose_actions::validate_compose_destination;
    use rawr_core::{ComposeAdjustment, ComposeLayer, ComposeLayerKind, SkyReplacementSpec};
    test_app("compose-linked-inputs", |_, folder| {
        let base = folder.join("A.png");
        let embedded = folder.join("base.png");
        let image = folder.join("B.png");
        let sky = folder.join("sky.png");
        let lut = folder.join("grade.cube");
        let mut doc = ComposeDocument {
            base_photo_path: Some(embedded.clone()),
            ..Default::default()
        };
        for kind in [
            ComposeLayerKind::ImageFile {
                path: image.clone(),
            },
            ComposeLayerKind::SkyReplacement(SkyReplacementSpec {
                custom_sky_path: Some(sky.clone()),
                ..Default::default()
            }),
            ComposeLayerKind::Adjustment(ComposeAdjustment::ColorLookup3D {
                lut_path: Some(lut.clone()),
                intensity: 0.0,
            }),
        ] {
            let mut layer = ComposeLayer::smart_raw_base();
            layer.kind = kind;
            layer.visible = false;
            doc.layers.push(layer);
        }
        for path in [&base, &embedded, &image, &sky, &lut] {
            std::fs::write(path, b"original").unwrap();
            let alias = folder.join(".").join(path.file_name().unwrap());
            assert!(validate_compose_destination(&doc, Some(&base), &alias).is_err());
            assert_eq!(std::fs::read(path).unwrap(), b"original");
        }
        assert!(validate_compose_destination(&doc, Some(&base), &folder.join("safe.psd")).is_ok());
    });
}
