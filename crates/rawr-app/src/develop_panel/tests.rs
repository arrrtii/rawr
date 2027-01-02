//! Unit and headless egui UI tests for the Develop Inspector module.

use super::histogram::{
    apply_histogram_zone_drag, histogram_zone_from_t, histogram_zone_readout, reset_histogram_zone,
};
use super::photo_metadata::push_unique_keyword;
use super::presets_tab::validate_new_preset;
use super::sections::{apply_solo_section_toggle, toggle_solo_mode};
use super::{
    ActiveCanvasTool, DevelopPanelOutput, DevelopPanelState, DevelopTab, TatTarget,
    render_develop_inspector,
};
use crate::theme;
use egui::{Pos2, Rect, Vec2};
use rawr_ai::{AiModelKind, DownloadProgress, ModelTier};
use rawr_core::{
    CameraProfileId, EditRecipe, LocalAdjustments, LocalMask, MaskCombineOp, PhotoMetadata,
    PointColorSwatch, SidecarDocument, SubMask,
};
use rawr_gpu::{GpuHistogram, OverlayOptions};
use rawr_optics::{LensDatabase, OpticsMatchInfo};

#[test]
fn compact_inspector_keeps_basic_visible_and_routes_tool_clicks() {
    let ctx = egui::Context::default();
    theme::apply_darkroom_theme(&ctx);
    let mut state = DevelopPanelState::default();
    let mut recipe = EditRecipe::default();
    recipe.tone_curve.parametric_lights = 25.0;
    recipe.temperature = 10.0;
    let mut sidecar = SidecarDocument::default();
    let mut overlays = OverlayOptions::default();
    let mut tool = ActiveCanvasTool::PanZoom;
    let metadata = PhotoMetadata {
        iso: Some(6400),
        focal_length_mm: Some(14.0),
        aperture: Some(2.8),
        shutter_speed: Some("60.0s".into()),
        ..Default::default()
    };
    let lens_db = LensDatabase::with_builtin_profiles();
    let mut frame = |click: Option<Pos2>| {
        let mut input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(312., 700.))),
            ..Default::default()
        };
        if let Some(pos) = click {
            input.events.push(egui::Event::PointerMoved(pos));
            for pressed in [true, false] {
                input.events.push(egui::Event::PointerButton {
                    pos,
                    pressed,
                    button: egui::PointerButton::Primary,
                    modifiers: egui::Modifiers::NONE,
                });
            }
        }
        let mut actions = DevelopPanelOutput::default();
        let mut output = ctx.run_ui(input, |ui| {
            actions = render_develop_inspector(
                ui,
                &mut state,
                &mut recipe,
                &mut sidecar,
                Some(&metadata),
                &GpuHistogram::default(),
                &mut overlays,
                &mut tool,
                false,
                false,
                &lens_db,
                &OpticsMatchInfo::default(),
                true,
            );
        });
        output.textures_delta.clear();
        (output, actions, tool, state.active_tab)
    };
    let (output, ..) = frame(None);
    let center = |label: &str| {
        output
            .shapes
            .iter()
            .find_map(|s| match &s.shape {
                egui::Shape::Text(t) if t.galley.text() == label => {
                    Some(t.pos + t.galley.size() * 0.5)
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("Missing {label}"))
    };
    let panel_rect = |fill, radius, point| {
        output
            .shapes
            .iter()
            .find_map(|s| match &s.shape {
                egui::Shape::Rect(r)
                    if r.fill == fill
                        && r.corner_radius == egui::CornerRadius::same(radius)
                        && r.rect.contains(point) =>
                {
                    Some(r.rect)
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing panel at {point:?}"))
    };
    let card = |label| panel_rect(theme::BG_CARD, 6, center(label));
    let histogram = card("Histogram");
    let basic = card("Basic");
    let relight = card("3D Relighting");
    let curve = card("Tone Curve");
    assert_eq!(histogram.left(), 6.0);
    assert_eq!(histogram.right(), 306.0);
    assert_eq!(basic.x_range(), histogram.x_range());
    assert_eq!(relight.x_range(), histogram.x_range());
    assert_eq!(relight.top() - basic.bottom(), 5.0);
    assert_eq!(curve.top() - relight.bottom(), 5.0);
    assert!(center("Basic").x < center("Solo Mode").x);
    assert!(center("Tone").x < center("Auto").x);
    let exif = ["ISO 6400", "14 mm", "f / 2.8", "60.0 sec"].map(center);
    assert!(exif.iter().all(|pos| histogram.contains(*pos)));
    for pair in exif.windows(2) {
        assert!((pair[0].y - pair[1].y).abs() <= 1.);
        assert!((pair[1].x - pair[0].x - (histogram.width() - 2.) / 4.).abs() <= 1.);
    }
    assert!(center("Saturation").y < 666.);
    assert!((center("Paste").y - 683.).abs() <= 1.);
    assert!(frame(Some(center("Auto"))).1.auto_tone_requested);
    assert!(frame(Some(center("Sync..."))).1.open_sync_folder_dialog);
    assert!(frame(Some(center("Paste"))).1.paste_settings);
    assert!(frame(Some(center("Reset"))).1.reset_all_requested);
    let dot = output
        .shapes
        .iter()
        .find_map(|s| match &s.shape {
            egui::Shape::Circle(c)
                if c.fill == theme::ACCENT_COPPER
                    && c.radius == 3.2
                    && (c.center.y - center("Tone Curve").y).abs() <= 1. =>
            {
                Some(c.center)
            }
            _ => None,
        })
        .expect("modified Tone Curve dot");
    assert_eq!(curve.right() - dot.x, 14.);
    let reset = frame(Some(dot)).1;
    assert!(reset.changed && reset.committed && !reset.reset_all_requested);
    // The title closes the reset section. Its now-dim dot must only reopen it.
    let (closed, ..) = frame(Some(center("Tone Curve")));
    assert!(
        closed
            .shapes
            .iter()
            .any(|s| matches!(&s.shape, egui::Shape::Circle(c)
        if c.center == dot && c.fill == theme::BORDER_SUBTLE))
    );
    let (opened, actions, ..) = frame(Some(dot));
    assert!(!actions.changed && !actions.committed);
    assert!(
        opened
            .shapes
            .iter()
            .any(|s| matches!(&s.shape, egui::Shape::Text(t)
        if t.galley.text() == "Tone Curve" && t.fallback_color == theme::TEXT_PRIMARY))
    );
    let track = egui::Color32::from_rgb(28, 30, 34);
    let tools = panel_rect(track, 7, histogram.center_bottom() + Vec2::new(0., 12.));
    let tabs = panel_rect(track, 6, center("Edit"));
    assert_eq!(tools.top() - histogram.bottom(), 5.);
    assert_eq!(tabs.top() - tools.bottom(), 5.);
    assert_eq!(basic.top() - tabs.bottom(), 5.);
    assert!(tabs.contains_rect(panel_rect(theme::BG_CARD_ELEVATED, 4, center("Edit"))));
    let icon = |index: usize| {
        Some(tools.left_center() + Vec2::new(tools.width() * (index as f32 + 0.5) / 6., 0.))
    };
    assert_eq!(frame(icon(0)).2, ActiveCanvasTool::Crop);
    assert_eq!(frame(icon(0)).2, ActiveCanvasTool::PanZoom);
    let (_, _, heal, tab) = frame(icon(1));
    assert_eq!(tab, DevelopTab::Heal);
    assert!(matches!(heal, ActiveCanvasTool::SpotHeal { .. }));
    assert!(matches!(frame(icon(2)).2, ActiveCanvasTool::RedEye { .. }));
    let (_, actions, linear, tab) = frame(icon(3));
    assert!(actions.changed && actions.committed && actions.overlays_changed);
    assert_eq!(tab, DevelopTab::Masks);
    assert_eq!(linear, ActiveCanvasTool::MaskLinear(0));
    assert_eq!(frame(icon(4)).2, ActiveCanvasTool::MaskRadial(1));
    assert!(matches!(
        frame(icon(5)).2,
        ActiveCanvasTool::MaskBrush { mask_idx: 2, .. }
    ));
    let hdr = frame(Some(center("HDR"))).1;
    assert!(hdr.changed && hdr.committed);
    let (hdr_view, ..) = frame(None);
    let hdr_pill = hdr_view
        .shapes
        .iter()
        .find_map(|s| match &s.shape {
            egui::Shape::Rect(r)
                if r.fill == theme::ACCENT_COPPER_SOFT
                    && r.stroke.color == theme::ACCENT_COPPER
                    && r.rect.right() > 300. =>
            {
                Some(r.rect)
            }
            _ => None,
        })
        .expect("active HDR toggle");
    let sdr = frame(Some(hdr_pill.center())).1;
    assert!(sdr.changed && sdr.committed && sdr.overlays_changed);
    assert!(!recipe.hdr_edit);
    assert_eq!(overlays.selected_mask_overlay, Some(2));
    assert!(recipe.tone_curve.is_identity());
    assert_eq!(recipe.temperature, 10.0);
}

#[test]
fn develop_panel_state_and_output_defaults() {
    let state = DevelopPanelState::default();
    assert_eq!(state.new_preset_name, "");
    assert_eq!(state.new_preset_category, "User Presets");
    assert!(!state.show_save_preset_form);
    assert_eq!(state.new_keyword_input, "");
    assert!(!state.solo_mode);
    assert_eq!(state.active_solo_section, "BASIC");
    assert_eq!(state.lensfun_profile_count, 0);
    assert!((state.preset_amount - 1.0).abs() < 1e-6);
    assert!(state.active_preset_id.is_none());
    assert_eq!(state.edr_info_label, "SDR 1.0x");
    assert!(!state.edr_supported);
    assert!(!state.edr_window_open);

    let out = DevelopPanelOutput::default();
    assert!(!out.toggle_edr_window);
    assert!(out.apply_preset.is_none());
    assert!(out.save_user_preset.is_none());
    assert!(out.delete_user_preset.is_none());
    assert!(!out.import_xmp_preset);
    assert!(!out.import_preset_folder);
    assert!(!out.preset_amount_changed);
    assert!(!out.preset_amount_committed);
    assert!(!out.open_copy_settings_dialog);
    assert!(!out.open_paste_settings_dialog);
    assert!(!out.open_sync_folder_dialog);
    assert!(!out.auto_tone_requested);
    assert!(!out.reset_all_requested);
    assert!(!out.load_lensfun_dir_requested);

    assert_eq!(TatTarget::HslHue.label(), "HSL Hue");
    assert_eq!(TatTarget::HslSaturation.label(), "HSL Sat");
    assert_eq!(TatTarget::HslLuminance.label(), "HSL Lum");
    assert_eq!(TatTarget::ToneCurve.label(), "Tone Curve");
}

#[test]
fn solo_mode_section_transitions() {
    let mut state = DevelopPanelState::default();
    assert!(!state.solo_mode);
    assert_eq!(state.active_solo_section, "BASIC");

    // Opening a section while Solo Mode is off still tracks the most recent section
    apply_solo_section_toggle(&mut state, "DETAIL", true);
    assert_eq!(state.active_solo_section, "DETAIL");

    // Enabling Solo Mode preserves the active section
    toggle_solo_mode(&mut state);
    assert!(state.solo_mode);
    assert_eq!(state.active_solo_section, "DETAIL");

    // Opening another section in Solo Mode switches the single open section
    apply_solo_section_toggle(&mut state, "TONE_CURVE", true);
    assert_eq!(state.active_solo_section, "TONE_CURVE");

    // Closing the currently active Solo Mode section collapses all sections
    apply_solo_section_toggle(&mut state, "TONE_CURVE", false);
    assert_eq!(state.active_solo_section, "");

    // Re-enabling Solo Mode from an empty active section restores "BASIC"
    toggle_solo_mode(&mut state);
    assert!(!state.solo_mode);
    toggle_solo_mode(&mut state);
    assert!(state.solo_mode);
    assert_eq!(state.active_solo_section, "BASIC");
}

#[test]
fn develop_inspector_renders_tool_strip_solo_mode_and_pinned_footer_headless() {
    let ctx = egui::Context::default();
    let mut state = DevelopPanelState {
        solo_mode: true,
        active_solo_section: "BASIC",
        ..Default::default()
    };
    let mut recipe = EditRecipe::default();
    let mut sidecar = SidecarDocument::default();
    let hist = GpuHistogram::default();
    let lens_db = LensDatabase::with_builtin_profiles();
    let optics_info = OpticsMatchInfo::default();
    let mut overlays = OverlayOptions::default();
    let mut active_tool = ActiveCanvasTool::Crop;

    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            Pos2::ZERO,
            Vec2::new(360.0, 700.0),
        )),
        ..Default::default()
    };
    ctx.run_ui(raw_input, |ui| {
        let out = render_develop_inspector(
            ui,
            &mut state,
            &mut recipe,
            &mut sidecar,
            None,
            &hist,
            &mut overlays,
            &mut active_tool,
            false,
            false,
            &lens_db,
            &optics_info,
            true,
        );
        assert!(!out.auto_tone_requested);
        assert!(!out.reset_all_requested);
    })
    .textures_delta
    .clear();
}

#[test]
fn push_unique_keyword_trims_and_deduplicates_case_insensitively() {
    let mut kws = Vec::new();
    assert!(!push_unique_keyword(&mut kws, "   "));
    assert!(push_unique_keyword(&mut kws, "  Sunset  "));
    assert!(!push_unique_keyword(&mut kws, "sunset"));
    assert!(push_unique_keyword(&mut kws, "Landscape"));
    assert_eq!(kws, vec!["Sunset", "Landscape"]);
}

#[test]
fn validate_new_preset_requires_name_and_defaults_category() {
    assert_eq!(validate_new_preset("   ", "Film"), None);
    assert_eq!(
        validate_new_preset("  Warm Look  ", "   "),
        Some(("Warm Look".to_owned(), "User Presets".to_owned()))
    );
    assert_eq!(
        validate_new_preset("B&W Street", "  Monochrome "),
        Some(("B&W Street".to_owned(), "Monochrome".to_owned()))
    );
}

#[test]
fn develop_inspector_point_color_lens_blur_people_masks_and_hdr_headless() {
    let ctx = egui::Context::default();
    let mut state = DevelopPanelState {
        has_lens_blur_depth: true,
        reference_view_active: true,
        selected_color_anchor: 7,
        ..Default::default()
    };
    assert_eq!(state.selected_point_color, None);
    assert!((state.red_eye_radius - 0.018).abs() < 1e-6);
    assert!((state.remove_brush_radius - 0.035).abs() < 1e-6);

    let mut recipe = EditRecipe {
        hdr_edit: true,
        color_anchors: vec![rawr_core::ColorAnchor::new([0.3, 0.4], [0.4, 0.1, 0.1])],
        point_colors: vec![PointColorSwatch {
            src_hue_deg: 210.0,
            src_sat: 0.75,
            src_luma: 0.52,
            ..Default::default()
        }],
        ..Default::default()
    };
    recipe.lens_blur.enabled = true;
    recipe
        .geometry
        .upright_guides
        .push(rawr_core::UprightGuide {
            start: [0.2, 0.1],
            end: [0.22, 0.9],
        });
    recipe.red_eyes.push(rawr_core::RedEyePatch {
        center: [0.45, 0.35],
        radius: 0.018,
        pupil_darken: 55.0,
    });
    recipe.masks.push(LocalMask::default());

    let mut sidecar = SidecarDocument::default();
    let hist = GpuHistogram::default();
    let lens_db = LensDatabase::with_builtin_profiles();
    let optics_info = OpticsMatchInfo::default();
    let mut overlays = OverlayOptions::default();
    let mut active_tool = ActiveCanvasTool::PointColorPicker;

    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            Pos2::ZERO,
            Vec2::new(360.0, 900.0),
        )),
        ..Default::default()
    };

    // 1. Edit tab: HDR + Ref toggles, Point Color, Lens Blur, Detail 2x SR, Transform Upright
    ctx.run_ui(raw_input.clone(), |ui| {
        let out = render_develop_inspector(
            ui,
            &mut state,
            &mut recipe,
            &mut sidecar,
            None,
            &hist,
            &mut overlays,
            &mut active_tool,
            false,
            false,
            &lens_db,
            &optics_info,
            true,
        );
        assert!(!out.generate_lens_blur_depth);
        assert!(!out.run_auto_upright);
        assert!(!out.solve_guided_upright);
        assert!(out.generate_people_mask.is_none());
        assert!(!out.run_super_resolution);
        assert!(!out.toggle_reference_view);
    })
    .textures_delta
    .clear();
    assert_eq!(state.selected_point_color, Some(0));
    assert_eq!(state.selected_color_anchor, 0);
    assert_eq!(recipe.color_anchors.len(), 1);

    // 2. Masks tab: AI Object (Box), AI People row, Local Adjustments 4 new sliders, scrollable ONNX list
    state.active_tab = DevelopTab::Masks;
    state.open_onnx_drawer_once = true;
    ctx.run_ui(raw_input.clone(), |ui| {
        let _ = render_develop_inspector(
            ui,
            &mut state,
            &mut recipe,
            &mut sidecar,
            None,
            &hist,
            &mut overlays,
            &mut active_tool,
            false,
            false,
            &lens_db,
            &optics_info,
            true,
        );
    })
    .textures_delta
    .clear();

    // 3. Heal tab: Spot Removal, AI Content-Aware Remove, Red-Eye Removal
    state.active_tab = DevelopTab::Heal;
    ctx.run_ui(raw_input, |ui| {
        let _ = render_develop_inspector(
            ui,
            &mut state,
            &mut recipe,
            &mut sidecar,
            None,
            &hist,
            &mut overlays,
            &mut active_tool,
            false,
            false,
            &lens_db,
            &optics_info,
            true,
        );
    })
    .textures_delta
    .clear();
}

#[test]
fn wave3a1_camera_profile_calibration_shadows_tint_histogram_and_ai_denoise_layer_headless() {
    // Verify default values for newly added state/output fields
    let default_state = DevelopPanelState::default();
    assert_eq!(default_state.histogram_drag_zone, None);
    let default_out = DevelopPanelOutput::default();
    assert_eq!(default_out.toggle_ai_denoise_layer, None);
    assert!(!default_out.clear_ai_denoise_layer);
    assert!(!default_out.save_enhanced_dng_requested);

    // Verify 5-zone histogram partitioning, drag updates, and reset helpers
    assert_eq!(histogram_zone_from_t(0.00), 0);
    assert_eq!(histogram_zone_from_t(0.14), 0);
    assert_eq!(histogram_zone_from_t(0.15), 1);
    assert_eq!(histogram_zone_from_t(0.34), 1);
    assert_eq!(histogram_zone_from_t(0.35), 2);
    assert_eq!(histogram_zone_from_t(0.64), 2);
    assert_eq!(histogram_zone_from_t(0.65), 3);
    assert_eq!(histogram_zone_from_t(0.84), 3);
    assert_eq!(histogram_zone_from_t(0.85), 4);
    assert_eq!(histogram_zone_from_t(1.00), 4);

    let mut recipe = EditRecipe {
        camera_profile: CameraProfileId::FujiClassicChrome,
        ..Default::default()
    };
    recipe.calibration.shadows_tint = -24.0;
    assert!(apply_histogram_zone_drag(&mut recipe, 2, 40.0, 200.0));
    assert!(recipe.exposure > 0.5 && recipe.exposure <= 5.0);
    assert!(histogram_zone_readout(2, &recipe).contains("Exposure"));
    assert!(reset_histogram_zone(&mut recipe, 2));
    assert_eq!(recipe.exposure, 0.0);

    assert!(apply_histogram_zone_drag(&mut recipe, 1, 20.0, 200.0));
    assert!((recipe.shadows - 20.0).abs() < 1e-4);
    assert!(histogram_zone_readout(1, &recipe).contains("Shadows"));
    assert!(reset_histogram_zone(&mut recipe, 1));
    assert_eq!(recipe.shadows, 0.0);

    let mut sidecar = SidecarDocument::default();
    sidecar.ai_enhance.denoise_cache_file = Some("denoise_abc123.rawr_ai".to_owned());
    sidecar.ai_enhance.denoise_model = Some("RawNIND Bayer".to_owned());
    sidecar.ai_enhance.denoise_strength = 0.55;
    sidecar.ai_enhance.denoise_enabled = true;

    let mut hist = GpuHistogram {
        total_pixels: 1024,
        scale_peak: 128,
        shadow_clip_pct: 0.4,
        highlight_clip_pct: 0.8,
        ..Default::default()
    };
    hist.luma[128] = 100;
    hist.r[128] = 90;
    hist.g[128] = 95;
    hist.b[128] = 85;

    let ctx = egui::Context::default();
    let lens_db = LensDatabase::with_builtin_profiles();
    let optics_info = OpticsMatchInfo::default();
    let mut overlays = OverlayOptions::default();
    let mut active_tool = ActiveCanvasTool::PanZoom;
    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            Pos2::ZERO,
            Vec2::new(360.0, 900.0),
        )),
        ..Default::default()
    };

    // Render across BASIC (with DCP active hint), DETAIL (cached AI Denoise layer), and CALIBRATION (Shadows Tint)
    for (solo_section, has_dcp, drag_zone) in [
        ("BASIC", true, Some(2)),
        ("DETAIL", false, Some(1)),
        ("CALIBRATION", false, None),
    ] {
        let mut state = DevelopPanelState {
            solo_mode: true,
            active_solo_section: solo_section,
            histogram_drag_zone: drag_zone,
            ..Default::default()
        };
        ctx.run_ui(raw_input.clone(), |ui| {
            let out = render_develop_inspector(
                ui,
                &mut state,
                &mut recipe,
                &mut sidecar,
                None,
                &hist,
                &mut overlays,
                &mut active_tool,
                false,
                has_dcp,
                &lens_db,
                &optics_info,
                true,
            );
            assert_eq!(out.toggle_ai_denoise_layer, None);
            assert!(!out.clear_ai_denoise_layer);
            assert!(!out.save_enhanced_dng_requested);
        })
        .textures_delta
        .clear();
    }
}

#[test]
fn wave2a_submask_invert_raster_refine_distraction_removal_and_ai_layers_headless() {
    let default_state = DevelopPanelState::default();
    assert!((default_state.reflection_remove_strength - 0.65).abs() < 1e-6);
    let default_out = DevelopPanelOutput::default();
    assert_eq!(default_out.run_remove_reflections, None);
    assert!(!default_out.run_remove_bg_people);
    assert_eq!(default_out.toggle_ai_remove_layer, None);
    assert!(!default_out.clear_ai_remove_layer);
    assert_eq!(default_out.toggle_ai_super_res_layer, None);
    assert!(!default_out.clear_ai_super_res_layer);

    let mut recipe = EditRecipe::default();
    recipe.masks.push(LocalMask {
        id: "mask_ai".to_owned(),
        name: "AI Subject".to_owned(),
        enabled: true,
        inverted: false,
        opacity: 1.0,
        sub_masks: vec![SubMask::Raster {
            subject_edges: None,
            depth_selection: None,
            label: "Subject".to_owned(),
            width: 4,
            height: 4,
            alpha_r8: vec![255; 16],
            op: MaskCombineOp::Add,
            source: None,
        }],
        sub_mask_inverted: vec![true],
        raster_feather: 0.25,
        raster_expand: -0.15,
        auto_group: None,
        ai_stale: false,
        base_adjustments: None,
        adjustments: LocalAdjustments::default(),
    });

    let mut sidecar = SidecarDocument::default();
    sidecar.ai_enhance.remove_cache_file = Some("remove_abc123.rawr_ai".to_owned());
    sidecar.ai_enhance.remove_enabled = true;
    sidecar.ai_enhance.super_res_cache_file = Some("sr2x_abc123.rawr_ai".to_owned());
    sidecar.ai_enhance.super_res_enabled = false;

    let ctx = egui::Context::default();
    let hist = GpuHistogram::default();
    let lens_db = LensDatabase::with_builtin_profiles();
    let optics_info = OpticsMatchInfo::default();
    let mut overlays = OverlayOptions::default();
    let mut active_tool = ActiveCanvasTool::PanZoom;
    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            Pos2::ZERO,
            Vec2::new(360.0, 900.0),
        )),
        ..Default::default()
    };

    // 1. Masks tab: per-submask Inv toggle + AI MASK REFINE card
    let mut state = DevelopPanelState {
        active_tab: DevelopTab::Masks,
        selected_mask: Some(0),
        ..Default::default()
    };
    ctx.run_ui(raw_input.clone(), |ui| {
        let out = render_develop_inspector(
            ui,
            &mut state,
            &mut recipe,
            &mut sidecar,
            None,
            &hist,
            &mut overlays,
            &mut active_tool,
            false,
            false,
            &lens_db,
            &optics_info,
            true,
        );
        assert!(!out.changed);
    })
    .textures_delta
    .clear();

    // 2. Heal tab: AI DISTRACTION REMOVAL + AI Remove Layer status card
    state.active_tab = DevelopTab::Heal;
    ctx.run_ui(raw_input.clone(), |ui| {
        let out = render_develop_inspector(
            ui,
            &mut state,
            &mut recipe,
            &mut sidecar,
            None,
            &hist,
            &mut overlays,
            &mut active_tool,
            false,
            false,
            &lens_db,
            &optics_info,
            true,
        );
        assert_eq!(out.run_remove_reflections, None);
        assert!(!out.run_remove_bg_people);
        assert_eq!(out.toggle_ai_remove_layer, None);
        assert!(!out.clear_ai_remove_layer);
    })
    .textures_delta
    .clear();

    // 3. Edit tab (DETAIL): Non-Destructive AI Super-Res 2x layer card
    state.active_tab = DevelopTab::Edit;
    state.solo_mode = true;
    state.active_solo_section = "DETAIL";
    ctx.run_ui(raw_input, |ui| {
        let out = render_develop_inspector(
            ui,
            &mut state,
            &mut recipe,
            &mut sidecar,
            None,
            &hist,
            &mut overlays,
            &mut active_tool,
            false,
            false,
            &lens_db,
            &optics_info,
            true,
        );
        assert_eq!(out.toggle_ai_super_res_layer, None);
        assert!(!out.clear_ai_super_res_layer);
    })
    .textures_delta
    .clear();
}

#[test]
fn wave2a_hdr_histogram_hdr_viz_toggle_and_ai_landscape_masks_headless() {
    fn collect_texts(shapes: &[egui::epaint::ClippedShape], out: &mut Vec<String>) {
        for clipped in shapes {
            match &clipped.shape {
                egui::Shape::Text(t) => out.push(t.galley.text().to_owned()),
                egui::Shape::Vec(v) => {
                    for s in v {
                        if let egui::Shape::Text(t) = s {
                            out.push(t.galley.text().to_owned());
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let ctx = egui::Context::default();
    let mut hist = GpuHistogram {
        total_pixels: 4096,
        scale_peak: 240,
        shadow_clip_pct: 0.2,
        highlight_clip_pct: 1.5,
        ..Default::default()
    };
    hist.luma[120] = 180;
    hist.r[120] = 160;
    hist.g[120] = 170;
    hist.b[120] = 150;
    // Populate all 4 HDR headroom stop quarters (+1..+4 EV)
    hist.hdr_bins[6] = 120;
    hist.hdr_bins[22] = 90;
    hist.hdr_bins[38] = 60;
    hist.hdr_bins[54] = 35;

    let mut sidecar = SidecarDocument::default();
    let lens_db = LensDatabase::with_builtin_profiles();
    let optics_info = OpticsMatchInfo::default();
    let mut active_tool = ActiveCanvasTool::PanZoom;
    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            Pos2::ZERO,
            Vec2::new(280.0, 900.0),
        )),
        ..Default::default()
    };

    // 1. SDR mode: HDR Viz button and HDR histogram ticks should not be rendered
    let mut state = DevelopPanelState::default();
    let mut recipe = EditRecipe {
        hdr_edit: false,
        ..Default::default()
    };
    let mut overlays = OverlayOptions::default();
    let mut out_sdr = ctx.run_ui(raw_input.clone(), |ui| {
        let _ = render_develop_inspector(
            ui,
            &mut state,
            &mut recipe,
            &mut sidecar,
            None,
            &hist,
            &mut overlays,
            &mut active_tool,
            false,
            false,
            &lens_db,
            &optics_info,
            true,
        );
    });
    let mut sdr_texts = Vec::new();
    collect_texts(&out_sdr.shapes, &mut sdr_texts);
    out_sdr.textures_delta.clear();
    assert!(!sdr_texts.iter().any(|t| t == "HDR Viz"));
    assert!(!sdr_texts.iter().any(|t| t == "XDR Win"));

    // 2. HDR mode with HDR Viz + XDR Win enabled: split SDR|HDR histogram ticks + HDR Viz & XDR Win toggles visible
    recipe.hdr_edit = true;
    overlays.show_hdr_visualization = true;
    state.edr_supported = true;
    state.edr_window_open = true;
    state.edr_info_label = "EDR 2.0x".to_owned();
    let mut out_hdr = ctx.run_ui(raw_input.clone(), |ui| {
        let _ = render_develop_inspector(
            ui,
            &mut state,
            &mut recipe,
            &mut sidecar,
            None,
            &hist,
            &mut overlays,
            &mut active_tool,
            false,
            false,
            &lens_db,
            &optics_info,
            true,
        );
    });
    let mut hdr_texts = Vec::new();
    collect_texts(&out_hdr.shapes, &mut hdr_texts);
    out_hdr.textures_delta.clear();
    for expected in [
        "SDR", "HDR", "+1", "+2", "+3", "+4", "HDR Viz", "XDR Win", "EDR 2.0x",
    ] {
        assert!(
            hdr_texts.iter().any(|t| t == expected),
            "HDR mode should display '{expected}', got: {hdr_texts:?}"
        );
    }

    // 3. Masks tab at compact width: AI Landscape row renders all 4 landscape short labels
    state.active_tab = DevelopTab::Masks;
    let mut out_masks = ctx.run_ui(raw_input, |ui| {
        let _ = render_develop_inspector(
            ui,
            &mut state,
            &mut recipe,
            &mut sidecar,
            None,
            &hist,
            &mut overlays,
            &mut active_tool,
            false,
            false,
            &lens_db,
            &optics_info,
            true,
        );
    });
    let mut mask_texts = Vec::new();
    collect_texts(&out_masks.shapes, &mut mask_texts);
    out_masks.textures_delta.clear();
    for expected in [
        "AI Landscape:",
        "Mountains",
        "Water",
        "Vegetation",
        "Architecture",
    ] {
        assert!(
            mask_texts.iter().any(|t| t == expected),
            "Masks tab should display '{expected}', got: {mask_texts:?}"
        );
    }
}

#[test]
fn model_status_cache_refreshes_only_when_invalidated_or_after_download() {
    let mut state = DevelopPanelState::default();
    assert!(state.model_status_dirty);
    state.ensure_model_status_cache();
    assert!(!state.model_status_dirty);

    // Second call stays clean without re-scanning.
    state.ensure_model_status_cache();
    assert!(!state.model_status_dirty);

    // Explicit invalidation marks dirty for next draw.
    state.invalidate_model_status_cache();
    assert!(state.model_status_dirty);
    state.ensure_model_status_cache();
    assert!(!state.model_status_dirty);

    // Transitioning active_download from Some -> None triggers automatic refresh.
    state.active_download = Some(DownloadProgress {
        kind: AiModelKind::SubjectSegmentation,
        tier: ModelTier::Standard,
        denoise_model: None,
        bytes_downloaded: 1024,
        total_bytes: Some(2048),
    });
    state.ensure_model_status_cache();
    assert!(!state.model_status_dirty);
    state.active_download = None;
    state.ensure_model_status_cache();
    assert!(!state.model_status_dirty);
    assert!(!state.prev_active_download);
}
