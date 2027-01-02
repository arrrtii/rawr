use super::test_app;
use crate::app::develop_presets_optics::preview_recipe;
use crate::canvas::CanvasAction;
use crate::develop_left_panel::DevelopLeftOutput;
use crate::develop_panel::{ActiveCanvasTool, DevelopPanelOutput};
use crate::library_view::WorkspaceMode;
use egui::{Context, Event, Key, Modifiers, Pos2, RawInput, Rect, vec2};
use rawr_ai::{AiMaskTarget, GeneratedMask, PeopleMaskPart};
use rawr_catalog::load_sidecar;
use rawr_core::EditRecipe;
use rawr_decode::DecodeChain;
use std::sync::Arc;
use std::time::Duration;

#[test]
fn user_preset_save_delete_and_xmp_import_workflow() {
    test_app("presets_workflow", |app, folder| {
        let ctx = Context::default();
        let photo = folder.join("shot.jpg");
        std::fs::write(&photo, []).unwrap();
        app.open(folder.to_owned(), &ctx);
        app.mode = WorkspaceMode::Develop;

        let initial_count = app.develop_state.presets.len();
        assert!(initial_count >= 5);

        // Customize recipe and save a user preset via DevelopPanelOutput
        app.recipe.exposure = 0.85;
        app.recipe.contrast = 24.0;
        app.recipe.vibrance = 18.0;
        app.panel_action(
            DevelopPanelOutput {
                save_user_preset: Some(("Warm Dusk".to_owned(), "My Looks".to_owned())),
                ..Default::default()
            },
            &ctx,
        );
        assert!(app.error.is_none());
        assert_eq!(app.develop_state.presets.len(), initial_count + 1);
        let saved = app
            .develop_state
            .presets
            .iter()
            .find(|p| p.name == "Warm Dusk")
            .expect("saved user preset")
            .clone();
        assert!(!saved.built_in);
        assert_eq!(saved.category, "My Looks");
        assert!((saved.recipe.exposure - 0.85).abs() < 1e-4);

        // Import an XMP develop preset via helper
        let xmp_path = folder.join("Cine_Mood.xmp");
        let xmp_xml = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
   crs:Name="Cine Mood"
   crs:Group="Cinema"
   crs:Exposure2012="+0.50"
   crs:Contrast2012="+30"
   crs:Clarity2012="+15"
   crs:GrainAmount="20"/>
 </rdf:RDF>
</x:xmpmeta>"#;
        std::fs::write(&xmp_path, xmp_xml).unwrap();

        app.import_xmp_preset_from_path(&xmp_path);
        assert!(app.error.is_none());
        assert_eq!(app.develop_state.presets.len(), initial_count + 2);
        let imported = app
            .develop_state
            .presets
            .iter()
            .find(|p| p.name == "Cine Mood")
            .expect("imported XMP preset")
            .clone();
        assert_eq!(imported.category, "Cinema");
        assert!((imported.recipe.exposure - 0.50).abs() < 1e-4);
        assert!((imported.recipe.contrast - 30.0).abs() < 1e-4);

        // Apply imported preset to a neutral recipe and verify changes
        app.recipe = EditRecipe::default();
        imported.apply_to(&mut app.recipe);
        assert!((app.recipe.exposure - 0.50).abs() < 1e-4);
        assert!((app.recipe.clarity - 15.0).abs() < 1e-4);
        assert!((app.recipe.effects.grain_amount - 20.0).abs() < 1e-4);

        // Delete both user presets
        app.panel_action(
            DevelopPanelOutput {
                delete_user_preset: Some(saved.id),
                ..Default::default()
            },
            &ctx,
        );
        app.panel_action(
            DevelopPanelOutput {
                delete_user_preset: Some(imported.id),
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.develop_state.presets.len(), initial_count);
    });
}

#[test]
fn batch_import_xmp_and_lrtemplate_pack_and_preset_amount_scaling() {
    test_app("preset_pack_amount", |app, folder| {
        let ctx = Context::default();
        let pack_dir = folder.join("MyPresetPack");
        let filmic_dir = pack_dir.join("Filmic");
        let vintage_dir = pack_dir.join("Vintage");
        std::fs::create_dir_all(&filmic_dir).unwrap();
        std::fs::create_dir_all(&vintage_dir).unwrap();

        // 1. Modern .xmp preset with Point Curve + 3-Way Color Grading (uses subfolder as category)
        let xmp_xml = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
   crs:Name="Golden Curve"
   crs:Exposure2012="+0.80"
   crs:Contrast2012="+20"
   crs:ColorGradeShadowHue="210"
   crs:ColorGradeShadowSat="30"
   crs:ColorGradeMidtoneHue="120"
   crs:ColorGradeMidtoneSat="10"
   crs:ColorGradeHighlightHue="40"
   crs:ColorGradeHighlightSat="20"
   crs:ColorGradeBlending="70"
   crs:ColorGradeBalance="+20">
   <crs:ToneCurvePV2012>
<rdf:Seq>
 <rdf:li>0, 12</rdf:li>
 <rdf:li>128, 154</rdf:li>
 <rdf:li>255, 245</rdf:li>
</rdf:Seq>
   </crs:ToneCurvePV2012>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>"#;
        std::fs::write(filmic_dir.join("Golden_Curve.xmp"), xmp_xml).unwrap();

        // 2. Legacy .lrtemplate preset with Lua Tone Curve + Split Toning
        let lrtemplate_src = r#"s = {
id = "split-toned-pack-01",
internalName = "Split Toned",
title = "Split Toned",
type = "Develop",
value = {
    settings = {
        Exposure2012 = -0.40,
        Contrast2012 = 30,
        ToneCurvePV2012 = {
            0, 10,
            128, 112,
            255, 250,
        },
        SplitToningShadowHue = 220,
        SplitToningShadowSaturation = 24,
        SplitToningHighlightHue = 45,
        SplitToningHighlightSaturation = 18,
        SplitToningBalance = -10,
    },
},
version = 0,
}"#;
        std::fs::write(vintage_dir.join("Split_Toned.lrtemplate"), lrtemplate_src).unwrap();

        let initial_count = app.develop_state.presets.len();
        app.import_presets_from_paths(std::slice::from_ref(&pack_dir));

        assert!(app.error.is_none(), "unexpected error: {:?}", app.error);
        assert!(
            app.status_banner
                .as_deref()
                .is_some_and(|s| s.contains("Imported 2")),
            "status_banner was {:?}",
            app.status_banner
        );
        assert_eq!(app.develop_state.presets.len(), initial_count + 2);

        let xmp_preset = app
            .develop_state
            .presets
            .iter()
            .find(|p| p.name == "Golden Curve")
            .expect("imported XMP preset")
            .clone();
        assert_eq!(xmp_preset.category, "Filmic");
        assert_eq!(xmp_preset.recipe.tone_curve.master_points.len(), 3);
        assert!((xmp_preset.recipe.color_grading.shadows.hue_deg - 210.0).abs() < 1e-3);
        assert!((xmp_preset.recipe.color_grading.shadows.saturation - 30.0).abs() < 1e-3);

        let lr_preset = app
            .develop_state
            .presets
            .iter()
            .find(|p| p.name == "Split Toned")
            .expect("imported lrtemplate preset")
            .clone();
        assert_eq!(lr_preset.category, "Vintage");
        assert_eq!(lr_preset.recipe.tone_curve.master_points.len(), 3);
        assert!((lr_preset.recipe.color_grading.shadows.hue_deg - 220.0).abs() < 1e-3);
        assert!((lr_preset.recipe.color_grading.shadows.saturation - 24.0).abs() < 1e-3);
        assert!((lr_preset.recipe.color_grading.highlights.hue_deg - 45.0).abs() < 1e-3);
        assert!((lr_preset.recipe.color_grading.highlights.saturation - 18.0).abs() < 1e-3);

        // Seed a non-neutral base recipe before applying presets
        app.recipe = EditRecipe::default();
        app.recipe.exposure = 0.25;
        app.recipe.geometry.straighten_deg = 1.5;
        app.commit();

        // Apply XMP preset via Right Presets panel output
        app.panel_action(
            DevelopPanelOutput {
                apply_preset: Some(xmp_preset.clone()),
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(
            app.develop_state.active_preset_id.as_deref(),
            Some(xmp_preset.id.as_str())
        );
        assert!((app.develop_state.preset_amount - 1.0).abs() < 1e-6);
        assert!((app.recipe.exposure - 0.80).abs() < 1e-4);
        assert!((app.recipe.contrast - 20.0).abs() < 1e-4);
        assert!((app.recipe.geometry.straighten_deg - 1.5).abs() < 1e-4);
        assert_eq!(
            app.history_labels.last().map(String::as_str),
            Some("Preset: Golden Curve")
        );

        let orig_mid = xmp_preset.recipe.tone_curve.master_points[1];
        let orig_x = orig_mid[0];
        let orig_y = orig_mid[1];

        // Scale Amount down to 50% (0.5) via Right panel and commit
        app.develop_state.preset_amount = 0.5;
        app.panel_action(
            DevelopPanelOutput {
                preset_amount_changed: true,
                preset_amount_committed: true,
                ..Default::default()
            },
            &ctx,
        );
        assert!((app.recipe.exposure - 0.40).abs() < 1e-4);
        assert!((app.recipe.contrast - 10.0).abs() < 1e-4);
        assert!((app.recipe.color_grading.shadows.saturation - 15.0).abs() < 1e-3);
        assert!((app.recipe.color_grading.blending - 60.0).abs() < 1e-3);
        assert!((app.recipe.color_grading.balance - 10.0).abs() < 1e-3);
        let mid_50 = app.recipe.tone_curve.master_points[1];
        let expected_y_50 = (orig_x + (orig_y - orig_x) * 0.5).clamp(0.0, 1.0);
        assert!((mid_50[0] - orig_x).abs() < 1e-4);
        assert!((mid_50[1] - expected_y_50).abs() < 1e-4);
        assert_eq!(
            app.history_labels.last().map(String::as_str),
            Some("Preset: Golden Curve (50%)")
        );
        assert!(app.active_preset_base.is_some());

        // Scale Amount up to 150% (1.5) via Left panel and commit
        app.develop_state.preset_amount = 1.5;
        app.left_panel_action(DevelopLeftOutput {
            preset_amount_changed: true,
            preset_amount_committed: true,
            ..Default::default()
        });
        assert!((app.recipe.exposure - 1.20).abs() < 1e-4);
        assert!((app.recipe.contrast - 30.0).abs() < 1e-4);
        assert!((app.recipe.color_grading.shadows.saturation - 45.0).abs() < 1e-3);
        assert!((app.recipe.color_grading.blending - 80.0).abs() < 1e-3);
        assert!((app.recipe.color_grading.balance - 30.0).abs() < 1e-3);
        let mid_150 = app.recipe.tone_curve.master_points[1];
        let expected_y_150 = (orig_x + (orig_y - orig_x) * 1.5).clamp(0.0, 1.0);
        assert!((mid_150[0] - orig_x).abs() < 1e-4);
        assert!((mid_150[1] - expected_y_150).abs() < 1e-4);
        assert_eq!(
            app.history_labels.last().map(String::as_str),
            Some("Preset: Golden Curve (150%)")
        );

        // Live hover preview respects preset_amount
        app.develop_state.preset_amount = 0.5;
        app.develop_state.hover_preview_preset = Some(xmp_preset.clone());
        let hovered = preview_recipe(&app.recipe, &app.develop_state, ActiveCanvasTool::PanZoom)
            .expect("hover preview recipe");
        assert!((hovered.exposure - 0.40).abs() < 1e-4);
        app.develop_state.hover_preview_preset = None;

        // Switching to the .lrtemplate preset resets Amount to 100% and preserves original base
        app.left_panel_action(DevelopLeftOutput {
            apply_preset: Some(lr_preset.clone()),
            ..Default::default()
        });
        assert!((app.develop_state.preset_amount - 1.0).abs() < 1e-6);
        assert_eq!(
            app.develop_state.active_preset_id.as_deref(),
            Some(lr_preset.id.as_str())
        );
        assert!((app.recipe.exposure - (-0.40)).abs() < 1e-4);
        assert!((app.recipe.contrast - 30.0).abs() < 1e-4);
        assert!(
            (app.active_preset_base.as_ref().unwrap().0.exposure - 0.25).abs() < 1e-4,
            "original base recipe should be preserved across preset switches"
        );
        assert_eq!(
            app.history_labels.last().map(String::as_str),
            Some("Preset: Split Toned")
        );

        // Committing a non-preset Develop edit clears active_preset_base & active_preset_id
        app.recipe.clarity = 18.0;
        app.commit();
        assert!(app.active_preset_base.is_none());
        assert!(app.develop_state.active_preset_id.is_none());
    });
}

#[test]
fn color_anchor_pick_history_and_temporary_bypass() {
    test_app("color_anchor_pick", |app, folder| {
        let ctx = Context::default();
        let path = folder.join("color.png");
        image::RgbImage::from_pixel(48, 48, image::Rgb([180u8, 58, 24]))
            .save(&path)
            .unwrap();
        app.open(folder.to_owned(), &ctx);
        app.set_mode(WorkspaceMode::Develop, &ctx);
        app.decoded = Some(Arc::new(DecodeChain::new().decode_path(&path).unwrap()));
        app.canvas.tool = ActiveCanvasTool::ColorAnchorPicker;
        app.overlays.show_clipping = true;
        let pick = CanvasAction::PickColorAnchor { uv: [0.25, 0.6] };
        app.handle_canvas_action(pick.clone(), &ctx);
        assert!(app.recipe.color_anchors.is_empty());
        app.overlays.show_clipping = false;
        app.handle_canvas_action(pick, &ctx);
        let anchors = &app.recipe.color_anchors;
        assert_eq!(anchors.len(), 1);
        assert_eq!(anchors[0].source_uv, [0.25, 0.6]);
        assert!(anchors[0].target_rgb[0] > anchors[0].target_rgb[1]);
        assert_eq!(load_sidecar(&path).active_recipe().color_anchors, *anchors);
        assert_eq!(app.canvas.tool, ActiveCanvasTool::PanZoom);
        app.develop_state.bypass = Some("COLOR_ANCHORS");
        let preview = preview_recipe(&app.recipe, &app.develop_state, app.canvas.tool).unwrap();
        assert!(preview.color_anchors.is_empty());
        assert_eq!(app.recipe.color_anchors.len(), 1);
        app.develop_state.bypass = None;
        app.undo_redo(false);
        assert!(app.recipe.color_anchors.is_empty());
        app.undo_redo(true);
        assert_eq!(app.recipe.color_anchors.len(), 1);
    });
}

#[test]
fn develop_power_point_color_lens_blur_guided_upright_reference_and_hdr() {
    test_app("develop_power", |app, folder| {
        let ctx = Context::default();
        let p1 = folder.join("DSC_1001.png");
        let p2 = folder.join("DSC_1002.png");
        let img1 = image::RgbImage::from_fn(64, 64, |x, y| {
            if x < 32 {
                image::Rgb([220, 60, 40])
            } else if y < 32 {
                image::Rgb([40, 180, 90])
            } else {
                image::Rgb([60, 110, 220])
            }
        });
        img1.save(&p1).unwrap();
        img1.save(&p2).unwrap();

        app.open(folder.to_owned(), &ctx);
        app.set_mode(WorkspaceMode::Develop, &ctx);
        // Provide a deterministic decoded image immediately for headless canvas actions
        let decoded = DecodeChain::new().decode_path(&p1).unwrap();
        app.decoded = Some(Arc::new(decoded));

        // 1. Point Color eyedropper samples pixel, appends swatch, selects it, commits history
        app.handle_canvas_action(CanvasAction::PickPointColor { uv: [0.25, 0.25] }, &ctx);
        assert_eq!(app.recipe.point_colors.len(), 1);
        assert_eq!(app.develop_state.selected_point_color, Some(0));
        assert_eq!(
            app.history_labels.last().map(String::as_str),
            Some("Add Point Color")
        );
        assert_eq!(load_sidecar(&p1).active_recipe().point_colors.len(), 1);

        // 2. Lens Blur depth map + click-to-focus picker
        let mut depth_alpha = vec![0u8; 32 * 32];
        for y in 0..32 {
            for x in 0..32 {
                depth_alpha[y * 32 + x] = ((y * 255) / 31) as u8;
            }
        }
        app.apply_lens_blur_depth(GeneratedMask {
            target: AiMaskTarget::Depth,
            width: 32,
            height: 32,
            alpha_r8: depth_alpha,
            engine_label: "TestDepth".to_owned(),
            elapsed_ms: 2.0,
        });
        assert!(app.develop_state.has_lens_blur_depth);
        assert!(app.recipe.lens_blur.enabled);

        app.handle_canvas_action(CanvasAction::PickLensBlurFocus { uv: [0.5, 0.75] }, &ctx);
        assert!((app.recipe.lens_blur.focal_depth - 0.75).abs() < 0.08);
        assert_eq!(
            app.history_labels.last().map(String::as_str),
            Some("Lens Blur Focus")
        );

        // 3. Guided Upright + Auto Upright
        app.recipe.geometry.upright_guides = vec![rawr_core::UprightGuide::default()];
        app.handle_canvas_action(CanvasAction::SolveGuidedUpright, &ctx);
        assert_eq!(
            app.status_banner.as_deref(),
            Some("Draw 2-4 reference lines along straight architectural edges")
        );
        app.recipe.geometry.upright_guides = vec![
            rawr_core::UprightGuide {
                start: [0.15, 0.55],
                end: [0.85, 0.45],
            },
            rawr_core::UprightGuide {
                start: [0.25, 0.15],
                end: [0.20, 0.85],
            },
            rawr_core::UprightGuide {
                start: [0.75, 0.15],
                end: [0.80, 0.85],
            },
        ];
        app.handle_canvas_action(CanvasAction::SolveGuidedUpright, &ctx);
        assert_eq!(
            app.history_labels.last().map(String::as_str),
            Some("Guided Upright")
        );
        assert!(
            app.recipe.geometry.straighten_deg.abs() > 0.5
                || app.recipe.geometry.perspective_v.abs() > 0.5
        );

        app.panel_action(
            DevelopPanelOutput {
                run_auto_upright: true,
                ..Default::default()
            },
            &ctx,
        );
        assert!(
            app.status_banner
                .as_deref()
                .is_some_and(|s| s.contains("Auto Upright"))
        );

        // 4. HDR Edit mode commits cleanly into sidecar
        app.recipe.hdr_edit = true;
        app.commit_with_label("HDR Edit Mode");
        let saved = load_sidecar(&p1);
        assert!(saved.active_recipe().hdr_edit);

        // 5. Split Reference View toggle via Shift+R and panel action + headless render
        assert!(!app.develop_state.reference_view_active);
        app.panel_action(
            DevelopPanelOutput {
                toggle_reference_view: true,
                ..Default::default()
            },
            &ctx,
        );
        assert!(app.develop_state.reference_view_active);
        assert_eq!(app.reference_photo.as_ref(), Some(&p2));

        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
            ..Default::default()
        };
        ctx.run_ui(input, |ui| app.frame(ui)).textures_delta.clear();

        // Shift+R toggles Reference View off
        let shift_r = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
            events: vec![Event::Key {
                key: Key::R,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::SHIFT,
            }],
            ..Default::default()
        };
        ctx.run_ui(shift_r, |ui| app.shortcuts(ui.ctx()))
            .textures_delta
            .clear();
        assert!(!app.develop_state.reference_view_active);

        // 6. AI Object Box + AI People Part + AI Object Remove + Super Resolution workers
        app.handle_canvas_action(
            CanvasAction::RunAiObjectBox {
                box_uv: [0.2, 0.2, 0.8, 0.8],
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
        assert!(app.recipe.masks.iter().any(|m| m.name == "AI Object"));

        app.panel_action(
            DevelopPanelOutput {
                generate_people_mask: Some(PeopleMaskPart::FaceSkin),
                ..Default::default()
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
        assert!(app.recipe.masks.iter().any(|m| m.name == "AI Face Skin"));

        // Automatic Single-Feature Retouch Mask ("Smooth Skin")
        app.develop_state.retouch_strength = 0.75;
        app.panel_action(
            DevelopPanelOutput {
                apply_auto_retouch: Some("retouch_smooth_skin".to_owned()),
                ..Default::default()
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
        let smooth_mask = app
            .recipe
            .masks
            .iter()
            .find(|m| m.name == "Auto: Smooth Skin")
            .expect("Smooth Skin automatic retouch mask created");
        assert!(
            smooth_mask.adjustments.skin_smooth > 30.0 && smooth_mask.adjustments.texture < -10.0,
            "Smooth Skin mask should carry scaled skin_smooth & negative texture: {:?}",
            smooth_mask.adjustments
        );
        assert_eq!(smooth_mask.auto_group, None);

        // Adaptive Portrait Suite ("Polished Portrait"), then switch to "Glamour Portrait"
        // and verify suite replacement preserves earlier unrelated masks.
        app.develop_state.retouch_strength = 1.0;
        app.panel_action(
            DevelopPanelOutput {
                apply_auto_retouch: Some("adaptive_polished_portrait".to_owned()),
                ..Default::default()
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
        let polished_face = app
            .recipe
            .masks
            .iter()
            .find(|m| {
                m.auto_group.as_deref() == Some(rawr_core::ADAPTIVE_PORTRAIT_GROUP)
                    && m.name == "Retouch: Face Skin"
            })
            .expect("Polished Portrait suite creates Retouch: Face Skin");
        assert!((polished_face.adjustments.skin_smooth - 54.0).abs() < 1e-3);

        app.panel_action(
            DevelopPanelOutput {
                apply_auto_retouch: Some("adaptive_glamour_portrait".to_owned()),
                ..Default::default()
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
        let suite_face_masks: Vec<_> = app
            .recipe
            .masks
            .iter()
            .filter(|m| {
                m.auto_group.as_deref() == Some(rawr_core::ADAPTIVE_PORTRAIT_GROUP)
                    && m.name.starts_with("Retouch: Face Skin")
            })
            .collect();
        assert_eq!(
            suite_face_masks.len(),
            1,
            "Switching Adaptive Portrait suite must replace prior suite masks cleanly"
        );
        assert!(
            (suite_face_masks[0].adjustments.skin_smooth - 70.0).abs() < 1e-3,
            "Glamour Portrait face smoothing should replace Polished Portrait"
        );
        assert!(
            app.recipe
                .masks
                .iter()
                .any(|m| m.name == "Auto: Smooth Skin"),
            "Switching Adaptive Portrait suite must preserve non-suite masks"
        );

        // Live post-apply Suite Amount rescaling (50% halves Glamour 70 -> 35)
        app.develop_state.suite_amount = 0.5;
        app.panel_action(
            DevelopPanelOutput {
                suite_amount_changed: true,
                suite_amount_committed: true,
                ..Default::default()
            },
            &ctx,
        );
        let rescaled_face = app
            .recipe
            .masks
            .iter()
            .find(|m| {
                m.auto_group.as_deref() == Some(rawr_core::ADAPTIVE_PORTRAIT_GROUP)
                    && m.name.starts_with("Retouch: Face Skin")
            })
            .expect("Glamour face mask present");
        assert!(
            (rescaled_face.adjustments.skin_smooth - 35.0).abs() < 1e-3,
            "Live Suite Amount 50% should rescale skin_smooth to 35.0, got {}",
            rescaled_face.adjustments.skin_smooth
        );

        // Geometry change marks semantic AI masks stale, and Update AI Masks recomputes them
        app.recipe.geometry.straighten_deg = 2.0;
        app.commit();
        assert!(
            app.recipe.masks.iter().any(|m| m.ai_stale),
            "Geometry change must flag semantic AI masks as stale"
        );
        app.panel_action(
            DevelopPanelOutput {
                update_stale_ai_masks: true,
                ..Default::default()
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
        assert!(
            app.recipe.masks.iter().all(|m| !m.ai_stale),
            "Update AI Masks should recompute and clear ai_stale on all semantic masks"
        );

        // Save custom User Adaptive Preset & reapply cleanly
        app.panel_action(
            DevelopPanelOutput {
                save_user_adaptive_preset: Some("Studio Custom".to_owned()),
                ..Default::default()
            },
            &ctx,
        );
        assert_eq!(app.develop_state.user_adaptive_presets.len(), 1);
        let custom_id = app.develop_state.user_adaptive_presets[0].id.clone();
        app.panel_action(
            DevelopPanelOutput {
                apply_user_adaptive_preset: Some(custom_id.clone()),
                ..Default::default()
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
        assert!(
            app.status_banner
                .as_deref()
                .is_some_and(|s| s.contains("Studio Custom"))
        );
        app.panel_action(
            DevelopPanelOutput {
                delete_user_adaptive_preset: Some(custom_id),
                ..Default::default()
            },
            &ctx,
        );
        assert!(app.develop_state.user_adaptive_presets.is_empty());

        // Scan portrait people & Under-Eyes retouch
        app.panel_action(
            DevelopPanelOutput {
                scan_portrait_people: true,
                ..Default::default()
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
        app.panel_action(
            DevelopPanelOutput {
                apply_auto_retouch: Some("retouch_under_eyes".to_owned()),
                ..Default::default()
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
        assert!(
            app.recipe
                .masks
                .iter()
                .any(|m| m.name == "Auto: Under-Eyes")
        );

        app.handle_canvas_action(
            CanvasAction::RunAiObjectRemove {
                strokes: vec![[0.5, 0.5, 0.08]],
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
        assert!(
            app.status_banner
                .as_deref()
                .is_some_and(|s| s.contains("AI Object Removal complete"))
        );

        app.panel_action(
            DevelopPanelOutput {
                run_super_resolution: true,
                ..Default::default()
            },
            &ctx,
        );
        for _ in 0..100 {
            app.poll(&ctx);
            if app.pending_ai.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let upscaled = app.decoded.as_ref().expect("upscaled image");
        assert_eq!((upscaled.width, upscaled.height), (128, 128));
        assert!(
            app.status_banner
                .as_deref()
                .is_some_and(|s| s.contains("Super Resolution 2x"))
        );
    });
}
