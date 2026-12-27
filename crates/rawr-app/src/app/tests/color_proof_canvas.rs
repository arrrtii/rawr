use super::test_app;
use crate::app::RawrApp;
use crate::app::develop_presets_optics::preview_recipe;
use crate::app::types::SoftProofTarget;
use crate::canvas::{self, CanvasAction};
use crate::develop_panel::{ActiveCanvasTool, DevelopPanelState, TatTarget};
use crate::i18n::tr;
use crate::library_view::WorkspaceMode;
use egui::{Context, Event, Key, Modifiers, Pos2, RawInput, Rect, vec2};
use rawr_catalog::load_sidecar;
use rawr_color::OutputColorSpace;
use rawr_core::{EditRecipe, HistoryStack};
use rawr_decode::{DecodeChain, DecodedImage, DecodedPixels, generate_synthetic_bayer_raw};
use std::sync::Arc;

#[test]
fn preview_is_transient_and_does_not_change_crop_or_history() {
    let mut state = DevelopPanelState::default();
    let mut recipe = EditRecipe::default();
    recipe.geometry.crop_rect = [0.1, 0.2, 0.9, 0.7];
    let history = HistoryStack::new(recipe.clone(), 8);
    state.hover_preview_preset = Some(state.presets[0].clone());
    let preview = preview_recipe(&recipe, &state, ActiveCanvasTool::Crop).unwrap();
    assert_ne!(preview, recipe);
    assert!(!preview.geometry.is_cropped());
    state.hover_preview_preset = None;
    assert!(preview_recipe(&recipe, &state, ActiveCanvasTool::PanZoom).is_none());
    assert_eq!(&recipe, history.current());
    assert!(!history.can_undo());
}

#[test]
fn speed_edit_scroll_adjusts_and_commits_on_key_release() {
    test_app("speed_edit", |app, folder| {
        let ctx = Context::default();
        let photo = folder.join("shot.jpg");
        std::fs::write(&photo, []).unwrap();
        app.open(folder.to_owned(), &ctx);
        app.mode = WorkspaceMode::Develop;
        app.decoded = Some(Arc::new(generate_synthetic_bayer_raw(96, 64)));
        let canvas_pos = egui::pos2(300., 300.);

        let run_frame = |app: &mut RawrApp, events: Vec<Event>| {
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
                events,
                ..Default::default()
            };
            ctx.run_ui(input, |ui| app.frame(ui)).textures_delta.clear();
        };

        let key_ev = |key: Key, pressed: bool| Event::Key {
            key,
            physical_key: None,
            pressed,
            repeat: false,
            modifiers: Modifiers::NONE,
        };
        let wheel_ev = |dy: f32| Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: vec2(0.0, dy),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
            modifiers: Modifiers::NONE,
        };

        // Prime layout and hover over Develop canvas.
        run_frame(app, vec![Event::PointerMoved(canvas_pos)]);
        assert!(!app.history.can_undo());

        // Hold E and scroll +3 steps -> +0.30 EV, not committed until key release.
        run_frame(
            app,
            vec![
                Event::PointerMoved(canvas_pos),
                key_ev(Key::E, true),
                wheel_ev(3.0),
            ],
        );
        assert!((app.recipe.exposure - 0.30).abs() < 1e-4);
        assert!(app.canvas.suppress_scroll_zoom);
        assert!(
            app.speed_edit
                .toast_text
                .as_deref()
                .is_some_and(|t| t.contains("Exposure") && t.contains("+0.30 EV"))
        );
        assert!(!app.history.can_undo());

        // Release E -> commits single undo entry + persists sidecar.
        run_frame(
            app,
            vec![Event::PointerMoved(canvas_pos), key_ev(Key::E, false)],
        );
        assert!(!app.canvas.suppress_scroll_zoom);
        assert!(app.history.can_undo());
        assert!((load_sidecar(&photo).active_recipe().exposure - 0.30).abs() < 1e-4);

        // Test W (Temperature), T (Contrast), H (Highlights), S (Shadows) + clamping.
        for (key, steps, check) in [
            (
                Key::W,
                2.0,
                (|r: &EditRecipe| (r.temperature - 8.0).abs() < 1e-4) as fn(&EditRecipe) -> bool,
            ),
            (Key::T, -3.0, |r: &EditRecipe| {
                (r.contrast + 12.0).abs() < 1e-4
            }),
            (Key::H, 4.0, |r: &EditRecipe| {
                (r.highlights - 20.0).abs() < 1e-4
            }),
            (Key::S, 30.0, |r: &EditRecipe| {
                (r.shadows - 100.0).abs() < 1e-4
            }),
        ] {
            run_frame(
                app,
                vec![
                    Event::PointerMoved(canvas_pos),
                    key_ev(key, true),
                    wheel_ev(steps),
                ],
            );
            assert!(check(&app.recipe), "speed edit failed for {key:?}");
            run_frame(
                app,
                vec![Event::PointerMoved(canvas_pos), key_ev(key, false)],
            );
        }
    });
}

#[test]
fn localized_proof_badge_includes_the_gamut_warning_and_keeps_profile_name() {
    test_app("proof_locale", |app, _| {
        crate::i18n::select(Some("ja"));
        app.soft_proof_target = SoftProofTarget::CustomIcc("Photo {1}.icc".into());
        app.soft_proof_simulate_paper_ink = true;
        app.gamut_warning = true;
        let badge = app.proof_badge_text().unwrap();
        assert!(badge.contains("Photo {1}.icc"));
        assert!(badge.contains(tr("  |  PAPER & INK")));
        assert!(badge.contains(tr("GAMUT WARNING")));
        assert!(!badge.contains("SOFT PROOF"));
    });
}

#[test]
fn soft_proof_and_gamut_warning_state_transitions() {
    test_app("soft_proof", |app, _| {
        assert_eq!(app.soft_proof_target, SoftProofTarget::Off);
        assert!(!app.gamut_warning);
        assert!(app.proof_badge_text().is_none());

        // Enable Adobe RGB soft proofing
        app.set_soft_proof_space(Some(OutputColorSpace::AdobeRgb));
        assert_eq!(
            app.soft_proof_target,
            SoftProofTarget::Space(OutputColorSpace::AdobeRgb)
        );
        assert!(!app.gamut_warning);
        assert_eq!(
            app.proof_badge_text().as_deref(),
            Some("SOFT PROOF: Adobe RGB")
        );

        // Toggle Gamut Warning on via Shift+S path
        app.set_gamut_warning(true);
        assert!(app.gamut_warning);
        assert_eq!(
            app.proof_badge_text().as_deref(),
            Some("SOFT PROOF: Adobe RGB  \u{b7}  GAMUT WARNING")
        );

        // Turn Soft Proof off -> clears Gamut Warning as well
        app.set_soft_proof_space(None);
        assert_eq!(app.soft_proof_target, SoftProofTarget::Off);
        assert!(!app.gamut_warning);
        assert!(app.proof_badge_text().is_none());

        // Enabling Gamut Warning from Off auto-enables sRGB soft proof
        app.set_gamut_warning(true);
        assert_eq!(
            app.soft_proof_target,
            SoftProofTarget::Space(OutputColorSpace::Srgb)
        );
        assert!(app.gamut_warning);
        assert_eq!(
            app.proof_badge_text().as_deref(),
            Some("SOFT PROOF: sRGB  \u{b7}  GAMUT WARNING")
        );
    });
}

#[test]
fn canvas_wb_eyedropper_tat_and_crop_guide_shortcuts() {
    test_app("canvas_tools", |app, folder| {
        let ctx = Context::default();
        let photo = folder.join("studio.jpg");
        std::fs::write(&photo, b"jpg").unwrap();
        app.open(folder.to_owned(), &ctx);
        app.mode = WorkspaceMode::Develop;

        // Build a 16x16 headless LinearRec2020F16 image with a strong cool/blue tint
        // (0x2C00 = 0.0625, 0x3A00 = 0.75 in IEEE-754 half float).
        let mut rgba_f16 = Vec::with_capacity(16 * 16 * 4);
        for _ in 0..(16 * 16) {
            rgba_f16.extend_from_slice(&[0x2C00u16, 0x2C00u16, 0x3A00u16, 0x3C00u16]);
        }
        app.decoded = Some(Arc::new(DecodedImage {
            width: 16,
            height: 16,
            pixels: DecodedPixels::LinearRec2020F16 { rgba_f16 },
            metadata: rawr_core::PhotoMetadata {
                display_name: "studio.jpg".to_owned(),
                width: 16,
                height: 16,
                ..Default::default()
            },
        }));

        let run_frame = |app: &mut RawrApp, events: Vec<Event>| {
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
                events,
                ..Default::default()
            };
            ctx.run_ui(input, |ui| app.frame(ui)).textures_delta.clear();
        };
        let key_ev = |key: Key, pressed: bool, modifiers: Modifiers| Event::Key {
            key,
            physical_key: None,
            pressed,
            repeat: false,
            modifiers,
        };

        // Tap W (press + release without scrolling) toggles WB Eyedropper
        assert_eq!(app.canvas.tool, ActiveCanvasTool::PanZoom);
        run_frame(app, vec![key_ev(Key::W, true, Modifiers::NONE)]);
        run_frame(app, vec![key_ev(Key::W, false, Modifiers::NONE)]);
        assert_eq!(app.canvas.tool, ActiveCanvasTool::WbEyedropper);

        // Second W tap toggles back to PanZoom
        run_frame(app, vec![key_ev(Key::W, true, Modifiers::NONE)]);
        run_frame(app, vec![key_ev(Key::W, false, Modifiers::NONE)]);
        assert_eq!(app.canvas.tool, ActiveCanvasTool::PanZoom);

        // WB Eyedropper action warms up the blue-tinted image and commits history
        app.handle_canvas_action(CanvasAction::SampleWhiteBalance { uv: [0.5, 0.5] }, &ctx);
        assert!(
            app.recipe.temperature > 15.0,
            "expected positive temperature correction for cool patch, got {}",
            app.recipe.temperature
        );
        assert_eq!(
            app.history_labels.last().map(String::as_str),
            Some("WB Eyedropper")
        );
        assert!(
            app.status_banner
                .as_deref()
                .is_some_and(|s| s.contains("White Balance sampled"))
        );

        // Targeted Adjustment Tool (HSL Saturation) boosts Blue band on this blue image
        app.handle_canvas_action(
            CanvasAction::TargetedDrag {
                uv: [0.5, 0.5],
                target: TatTarget::HslSaturation,
                delta: 20.0,
                committed: false,
            },
            &ctx,
        );
        assert!(app.tat_drag_rgb.is_some());
        assert!(app.recipe.hsl.saturation[5] > 10.0);
        app.handle_canvas_action(
            CanvasAction::TargetedDrag {
                uv: [0.5, 0.5],
                target: TatTarget::HslSaturation,
                delta: 0.0,
                committed: true,
            },
            &ctx,
        );
        assert!(app.tat_drag_rgb.is_none());
        assert_eq!(
            app.history_labels.last().map(String::as_str),
            Some("Targeted HSL Sat")
        );

        // Targeted Adjustment Tool (Tone Curve) adjusts parametric curve and commits
        app.handle_canvas_action(
            CanvasAction::TargetedDrag {
                uv: [0.5, 0.5],
                target: TatTarget::ToneCurve,
                delta: 18.0,
                committed: true,
            },
            &ctx,
        );
        let tc = &app.recipe.tone_curve;
        let tc_sum = tc.parametric_shadows
            + tc.parametric_darks
            + tc.parametric_lights
            + tc.parametric_highlights;
        assert!(tc_sum > 10.0, "expected tone curve shift, got {tc_sum}");
        assert_eq!(
            app.history_labels.last().map(String::as_str),
            Some("Targeted Tone Curve")
        );

        // R enters Crop tool; Shift+O cycles CropGuideOverlay without toggling mask overlay
        run_frame(app, vec![key_ev(Key::R, true, Modifiers::NONE)]);
        run_frame(app, vec![key_ev(Key::R, false, Modifiers::NONE)]);
        assert_eq!(app.canvas.tool, ActiveCanvasTool::Crop);
        assert_eq!(
            app.canvas.crop_guide,
            canvas::CropGuideOverlay::RuleOfThirds
        );
        run_frame(app, vec![key_ev(Key::O, true, Modifiers::SHIFT)]);
        run_frame(app, vec![key_ev(Key::O, false, Modifiers::SHIFT)]);
        assert_eq!(app.canvas.crop_guide, canvas::CropGuideOverlay::GoldenRatio);
        assert!(app.overlays.selected_mask_overlay.is_none());
    });
}

#[test]
fn soft_proof_paper_ink_and_proof_copy_workflow() {
    test_app("soft_proof_pro", |app, folder| {
        let ctx = Context::default();
        let photo = folder.join("proof_target.png");
        let img = image::RgbImage::from_pixel(32, 24, image::Rgb([120, 140, 160]));
        img.save(&photo).unwrap();

        app.open(folder.to_owned(), &ctx);
        app.mode = WorkspaceMode::Develop;
        app.decoded = Some(Arc::new(
            DecodeChain::new()
                .decode_path(&photo)
                .expect("decode test png"),
        ));

        let run_frame = |app: &mut RawrApp, events: Vec<Event>| {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
                events,
                ..Default::default()
            };
            ctx.run_ui(input, |ui| app.frame(ui)).textures_delta.clear();
        };
        let key_ev = |key: Key, pressed: bool| Event::Key {
            key,
            physical_key: None,
            pressed,
            repeat: false,
            modifiers: Modifiers::NONE,
        };

        // Tap S (press + release without scroll) toggles Soft Proofing On (sRGB) -> Off
        assert_eq!(app.soft_proof_target, SoftProofTarget::Off);
        run_frame(app, vec![key_ev(Key::S, true)]);
        run_frame(app, vec![key_ev(Key::S, false)]);
        assert_eq!(
            app.soft_proof_target,
            SoftProofTarget::Space(OutputColorSpace::Srgb)
        );

        run_frame(app, vec![key_ev(Key::S, true)]);
        run_frame(app, vec![key_ev(Key::S, false)]);
        assert_eq!(app.soft_proof_target, SoftProofTarget::Off);

        // Selecting Adobe RGB remembers last_soft_proof_space across S toggles
        app.set_soft_proof_space(Some(OutputColorSpace::AdobeRgb));
        assert_eq!(app.last_soft_proof_space, OutputColorSpace::AdobeRgb);
        app.toggle_soft_proof();
        assert_eq!(app.soft_proof_target, SoftProofTarget::Off);
        app.toggle_soft_proof();
        assert_eq!(
            app.soft_proof_target,
            SoftProofTarget::Space(OutputColorSpace::AdobeRgb)
        );

        // Toggle Simulate Paper & Ink and rebuild 33^3 proof LUT
        assert!(!app.soft_proof_simulate_paper_ink);
        app.soft_proof_simulate_paper_ink = true;
        app.rebuild_active_soft_proof();
        assert_eq!(
            app.proof_badge_text().as_deref(),
            Some("SOFT PROOF: Adobe RGB  |  PAPER & INK")
        );
        assert!(app.error.is_none());

        // Create Proof Copy creates and activates a named virtual copy and persists sidecar
        assert!(app.sidecar.virtual_copies.is_empty());
        app.create_proof_copy();
        assert_eq!(app.sidecar.virtual_copies.len(), 1);
        assert_eq!(app.sidecar.virtual_copies[0].name, "Proof Copy (Adobe RGB)");
        assert_eq!(
            app.sidecar.active_copy_id.as_deref(),
            Some(app.sidecar.virtual_copies[0].id.as_str())
        );
        assert_eq!(app.status_banner.as_deref(), Some("Created Proof Copy"));

        let reloaded = load_sidecar(&photo);
        assert_eq!(reloaded.virtual_copies.len(), 1);
        assert_eq!(reloaded.virtual_copies[0].name, "Proof Copy (Adobe RGB)");
    });
}
