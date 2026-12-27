use super::gestures::{crop_hit, draw_mask, resize_crop};
use super::overlays::paint_photo_info;
use super::types::{ImageRect, MAX_BRUSH_DABS};
use super::*;
use crate::develop_panel::TatTarget;
use egui::{PointerButton, Pos2, Shape, pos2};
use rawr_core::{BrushDab, LocalMask, MaskCombineOp, PointColorSwatch, SubMask};

#[test]
fn photo_info_draws_paired_shadows_and_falls_back_to_filename() {
    let ctx = egui::Context::default();
    let rect = Rect::from_min_size(pos2(40., 50.), vec2(280., 200.));
    let render = |meta: &PhotoMetadata| {
        let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
            paint_photo_info(ui.painter(), rect, meta)
        });
        output.textures_delta.clear();
        output
            .shapes
            .into_iter()
            .filter_map(|s| match s.shape {
                Shape::Text(t) => Some(t),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    let mut meta = PhotoMetadata {
        display_name: "studio.raw".into(),
        width: 6816,
        height: 4549,
        shutter_speed: Some("1/125".into()),
        aperture: Some(2.8),
        iso: Some(6400),
        focal_length_mm: Some(50.),
        ..Default::default()
    };
    let lines = render(&meta);
    assert_eq!(lines.len(), 6);
    assert_eq!(lines[1].pos, rect.left_top() + vec2(14., 12.));
    for ([shadow, text], (label, gray)) in lines.as_chunks::<2>().0.iter().zip([
        ("1/125 at f / 2.8", 242),
        ("ISO 6400   50 mm", 226),
        ("6816 x 4549", 214),
    ]) {
        assert_eq!(shadow.pos, text.pos + vec2(1., 1.));
        assert_eq!(shadow.fallback_color, Color32::from_black_alpha(190));
        assert_eq!(text.fallback_color, Color32::from_gray(gray));
        assert_eq!(text.galley.text(), label);
    }
    meta.shutter_speed = None;
    meta.aperture = None;
    meta.iso = None;
    meta.focal_length_mm = None;
    meta.display_name = "studio.raw".repeat(60);
    let lines = render(&meta);
    assert_eq!(lines.len(), 4);
    assert_eq!(lines[1].galley.text(), meta.display_name);
    assert!(lines[1].galley.elided);
    assert!(lines[1].galley.size().x <= rect.width() - 28.0);
}

#[test]
fn pan_and_clip_match_viewport_at_fractional_dpi() {
    let canvas = Rect::from_min_size(pos2(30., 54.), vec2(850., 600.));
    let image = ImageRect::new(canvas, vec2(-125., 25.), vec2(3000., 2000.), 0.5, 1.25);
    assert_eq!(image.0.center(), canvas.center() + vec2(-100., 20.));
    assert_eq!(image.0.size(), vec2(1200., 800.));
    assert_eq!(image.uv(image.point([0.75, 0.25])), [0.75, 0.25]);
    assert_eq!(image.uv(pos2(-999., 9999.)), [0., 1.]);
    let mut crop = [0.1, 0.2, 0.9, 0.8];
    let rect = image.crop(crop);
    let corner = crop_hit(rect, rect.left_top()).unwrap();
    resize_crop(&mut crop, corner, [0.3, 0.4]);
    assert_eq!(crop, [0.3, 0.4, 0.9, 0.8]);
    resize_crop(&mut crop, [1, 0], [0., 0.]);
    assert!(crop[2] > crop[0]);
    assert_eq!(crop[3], 0.8);
}

#[test]
fn fast_brush_moves_fill_gaps_without_joining_separate_strokes() {
    let mut recipe = EditRecipe::default();
    let brush = SubMask::Brush {
        dabs: vec![],
        auto_mask: false,
        op: MaskCombineOp::Add,
    };
    recipe.masks.push(LocalMask {
        sub_masks: vec![brush.clone(), brush.clone()],
        ..Default::default()
    });
    let image = ImageRect(Rect::from_min_size(Pos2::ZERO, vec2(800., 400.)));
    let tool = Tool::MaskBrush {
        mask_idx: 0,
        radius: 0.03,
        feather: 0.5,
        flow: 0.8,
    };
    assert!(draw_mask(
        &mut recipe,
        tool,
        1,
        [0.1, 0.5],
        [0.8, 0.5],
        image,
        true
    ));
    assert!(draw_mask(
        &mut recipe,
        tool,
        1,
        [0.2, 0.1],
        [0.2, 0.1],
        image,
        true
    ));
    let parts = &recipe.masks[0].sub_masks;
    assert_eq!(parts[0], brush);
    let SubMask::Brush { dabs, .. } = &parts[1] else {
        unreachable!()
    };
    assert!(dabs.len() > 100 && dabs.len() < 160);
    assert_eq!(dabs.last().unwrap().pos, [0.2, 0.1]);
    assert!(dabs[..dabs.len() - 1].iter().all(|d| d.pos[1] == 0.5));
}

#[test]
fn canvas_drags_commit_once_and_spot_handles_move_independently() {
    use egui::{Context, Event, Modifiers, RawInput};
    let ctx = Context::default();
    let meta = rawr_decode::generate_synthetic_bayer_raw(96, 64).metadata;
    let mut recipe = EditRecipe::default();
    let mut canvas = Canvas {
        tool: Tool::Crop,
        ..Default::default()
    };
    let mut frame = |tool: Tool, events: Vec<Event>| {
        canvas.tool = tool;
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800., 600.))),
            events,
            ..Default::default()
        };
        let mut edit = SliderResult::default();
        ctx.run_ui(input, |ui| {
            edit = canvas.show(ui, (96, 64), &meta, &mut recipe, 0);
        })
        .textures_delta
        .clear();
        (edit, recipe.clone())
    };
    let button = |pos, pressed| Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    frame(Tool::Crop, vec![]);
    let start = pos2(34., 56.);
    let end = pos2(180., 155.);
    frame(
        Tool::Crop,
        vec![Event::PointerMoved(start), button(start, true)],
    );
    let (drag, _) = frame(Tool::Crop, vec![Event::PointerMoved(end)]);
    assert!(drag.changed && !drag.committed);
    let (release, result) = frame(Tool::Crop, vec![button(end, false)]);
    assert!(release.committed);
    assert!(result.geometry.crop_rect[0] > 0.19 && result.geometry.crop_rect[1] > 0.19);
    let heal = Tool::SpotHeal {
        is_heal: true,
        radius: 0.03,
        feather: 0.5,
    };
    let target = pos2(350., 280.);
    frame(
        heal,
        vec![Event::PointerMoved(target), button(target, true)],
    );
    let (edit, original) = frame(heal, vec![button(target, false)]);
    assert!(edit.committed);
    assert_eq!(original.spots.len(), 1);
    let src = target + vec2(0., 2.7 * 0.03 * 488.);
    frame(heal, vec![Event::PointerMoved(src), button(src, true)]);
    frame(heal, vec![Event::PointerMoved(end)]);
    let (edit, result) = frame(heal, vec![button(end, false)]);
    assert!(edit.committed);
    assert_eq!(result.spots.len(), 1);
    assert_eq!(result.spots[0].target, original.spots[0].target);
    assert_ne!(result.spots[0].source, original.spots[0].source);
}

#[test]
fn navigator_zoom_pan_and_compare_helpers() {
    use crate::develop_left_panel::NavigatorZoom;
    let mut canvas = Canvas {
        last_canvas_size: vec2(800.0, 600.0),
        last_image_size: vec2(3200.0, 2400.0),
        ..Default::default()
    };

    // Fit mode reports 1.0 zoom ratio and zero pan
    assert!((canvas.effective_zoom_ratio() - 1.0).abs() < 1e-4);
    assert_eq!(canvas.pan_normalized(), Vec2::ZERO);

    // 1:1 on a 3200x2400 image inside 800x600 canvas => 4.0x ratio
    canvas.set_navigator_zoom(NavigatorZoom::OneToOne);
    assert!((canvas.effective_zoom_ratio() - 4.0).abs() < 1e-3);

    // Pan to normalized UV roundtrips cleanly
    canvas.pan_to_normalized(vec2(0.25, 0.75));
    let norm = canvas.pan_normalized();
    assert!((norm.x - (-0.25)).abs() < 1e-4);
    assert!((norm.y - 0.25).abs() < 1e-4);

    // 2:1 doubles ratio and resets pan
    canvas.set_navigator_zoom(NavigatorZoom::TwoToOne);
    assert!((canvas.effective_zoom_ratio() - 8.0).abs() < 1e-3);
    assert_eq!(canvas.pan_normalized(), Vec2::ZERO);

    // Back to Fit
    canvas.set_navigator_zoom(NavigatorZoom::Fit);
    assert!((canvas.effective_zoom_ratio() - 1.0).abs() < 1e-4);

    // Compare toggles
    assert_eq!(canvas.compare, CompareMode::After);
    canvas.toggle_before_after();
    assert_eq!(canvas.compare, CompareMode::Before);
    canvas.toggle_before_after();
    assert_eq!(canvas.compare, CompareMode::After);
    canvas.toggle_split();
    assert_eq!(canvas.compare, CompareMode::Split);
    canvas.toggle_split();
    assert_eq!(canvas.compare, CompareMode::After);
}

#[test]
fn crop_guide_overlay_cycles_and_survives_canvas_reset() {
    let mut g = CropGuideOverlay::default();
    assert_eq!(g, CropGuideOverlay::RuleOfThirds);
    assert_eq!(g.label(), "Rule of Thirds");
    g = g.next();
    assert_eq!(g, CropGuideOverlay::GoldenRatio);
    assert_eq!(g.label(), "Golden Ratio");
    g = g.next();
    assert_eq!(g, CropGuideOverlay::Diagonals);
    assert_eq!(g.label(), "Diagonals");
    g = g.next();
    assert_eq!(g, CropGuideOverlay::Grid);
    assert_eq!(g.label(), "Grid");
    g = g.next();
    assert_eq!(g, CropGuideOverlay::Off);
    assert_eq!(g.label(), "Off");
    g = g.next();
    assert_eq!(g, CropGuideOverlay::RuleOfThirds);

    let mut canvas = Canvas {
        crop_guide: CropGuideOverlay::GoldenRatio,
        tool: Tool::Crop,
        ..Default::default()
    };
    canvas.reset();
    assert_eq!(canvas.crop_guide, CropGuideOverlay::GoldenRatio);
    assert_eq!(canvas.tool, Tool::PanZoom);
    assert!(canvas.take_action().is_none());
}

#[test]
fn compute_wb_from_neutral_rgb_neutralizes_casts_and_guards_dark_pixels() {
    // Blue cast warms temperature up
    let (temp_blue, _) = compute_wb_from_neutral_rgb([0.3, 0.4, 0.7], 0.0, 0.0);
    assert!(
        temp_blue > 20.0,
        "blue cast should warm up, got {temp_blue}"
    );

    // Yellow/warm cast cools temperature down
    let (temp_warm, _) = compute_wb_from_neutral_rgb([0.75, 0.65, 0.3], 0.0, 0.0);
    assert!(
        temp_warm < -20.0,
        "yellow cast should cool down, got {temp_warm}"
    );

    // Green cast pushes tint toward magenta (+)
    let (_, tint_green) = compute_wb_from_neutral_rgb([0.4, 0.7, 0.4], 0.0, 0.0);
    assert!(
        tint_green > 10.0,
        "green cast should push tint magenta (+), got {tint_green}"
    );

    // Neutral gray leaves current temp and tint unchanged
    let (t_eq, g_eq) = compute_wb_from_neutral_rgb([0.5, 0.5, 0.5], 12.5, -7.5);
    assert!((t_eq - 12.5).abs() < 1e-4);
    assert!((g_eq - (-7.5)).abs() < 1e-4);

    // Near-black pixels leave values unchanged
    let (t_blk, g_blk) = compute_wb_from_neutral_rgb([0.0, 0.0, 0.0], 15.0, 5.0);
    assert_eq!((t_blk, g_blk), (15.0, 5.0));

    // Clamps strictly to [-100, 100]
    let (t_hi, _) = compute_wb_from_neutral_rgb([0.0, 0.0, 1.0], 95.0, 0.0);
    assert_eq!(t_hi, 100.0);
    let (t_lo, _) = compute_wb_from_neutral_rgb([1.0, 0.0, 0.0], -95.0, 0.0);
    assert_eq!(t_lo, -100.0);
}

#[test]
fn hsl_band_weights_from_rgb_maps_primaries_and_rejects_gray() {
    // Pure red hits band 0
    let red = hsl_band_weights_from_rgb([1.0, 0.0, 0.0]);
    assert!((red[0] - 1.0).abs() < 1e-4, "red weights: {red:?}");
    assert!(red[1..].iter().all(|&w| w.abs() < 1e-4));

    // Pure blue hits band 5
    let blue = hsl_band_weights_from_rgb([0.0, 0.0, 1.0]);
    assert!((blue[5] - 1.0).abs() < 1e-4, "blue weights: {blue:?}");
    assert!(
        blue.iter()
            .enumerate()
            .all(|(i, &w)| i == 5 || w.abs() < 1e-4)
    );

    // Pure green hits band 3
    let green = hsl_band_weights_from_rgb([0.0, 1.0, 0.0]);
    assert!((green[3] - 1.0).abs() < 1e-4, "green weights: {green:?}");

    // Neutral gray returns all zeros
    assert_eq!(hsl_band_weights_from_rgb([0.5, 0.5, 0.5]), [0.0; 8]);
    assert_eq!(hsl_band_weights_from_rgb([0.51, 0.50, 0.50]), [0.0; 8]);

    // Intermediate hue (orange-yellow ~45 deg) splits smoothly across bands 1 & 2 and sums <= 1.0
    let mid = hsl_band_weights_from_rgb([1.0, 0.75, 0.0]);
    let sum: f32 = mid.iter().sum();
    assert!(sum <= 1.0001 && sum > 0.99);
    assert!(mid[1] > 0.3 && mid[2] > 0.3);
}

#[test]
fn apply_tat_hsl_and_tone_curve_mutate_expected_targets_and_clamp() {
    let mut hsl = rawr_core::HslSettings::default();
    let red_w = hsl_band_weights_from_rgb([1.0, 0.0, 0.0]);

    assert!(apply_tat_hsl(&mut hsl, TatTarget::HslHue, red_w, 25.0));
    assert!((hsl.hue[0] - 25.0).abs() < 1e-4);
    assert_eq!(hsl.saturation[0], 0.0);

    assert!(apply_tat_hsl(
        &mut hsl,
        TatTarget::HslSaturation,
        red_w,
        150.0
    ));
    assert_eq!(hsl.saturation[0], 100.0);

    assert!(apply_tat_hsl(
        &mut hsl,
        TatTarget::HslLuminance,
        red_w,
        -40.0
    ));
    assert!((hsl.luminance[0] - (-40.0)).abs() < 1e-4);

    // ToneCurve target is a no-op for apply_tat_hsl
    assert!(!apply_tat_hsl(&mut hsl, TatTarget::ToneCurve, red_w, 10.0));

    // Tone curve TAT targets matching tonal zones
    let mut curve = rawr_core::ToneCurveSettings::default();
    assert!(apply_tat_tone_curve(&mut curve, 0.10, 30.0));
    assert!(curve.parametric_shadows > curve.parametric_darks);
    assert!(curve.parametric_shadows > 15.0);
    assert_eq!(curve.parametric_highlights, 0.0);

    let mut hi_curve = rawr_core::ToneCurveSettings::default();
    assert!(apply_tat_tone_curve(&mut hi_curve, 0.90, -40.0));
    assert!(hi_curve.parametric_highlights < hi_curve.parametric_lights);
    assert!(hi_curve.parametric_highlights < -20.0);
    assert_eq!(hi_curve.parametric_shadows, 0.0);

    // Clamping at [-100, 100]
    assert!(apply_tat_tone_curve(&mut hi_curve, 0.88, -500.0));
    assert_eq!(hi_curve.parametric_highlights, -100.0);
}

#[test]
fn wb_eyedropper_and_targeted_adjustment_emit_canvas_actions() {
    use egui::{Context, Event, Modifiers, RawInput};
    let ctx = Context::default();
    let meta = rawr_decode::generate_synthetic_bayer_raw(96, 64).metadata;
    let mut recipe = EditRecipe::default();
    let mut canvas = Canvas {
        tool: Tool::WbEyedropper,
        ..Default::default()
    };
    let mut frame = |tool: Tool, events: Vec<Event>| {
        canvas.tool = tool;
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800., 600.))),
            events,
            ..Default::default()
        };
        ctx.run_ui(input, |ui| {
            canvas.show(ui, (96, 64), &meta, &mut recipe, 0);
        })
        .textures_delta
        .clear();
        canvas.take_action()
    };
    let button = |pos, pressed| Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };

    // Initial layout frame
    assert!(frame(Tool::WbEyedropper, vec![]).is_none());

    // Click inside image emits SampleWhiteBalance
    let click_pos = pos2(400., 300.);
    assert!(
        frame(
            Tool::WbEyedropper,
            vec![Event::PointerMoved(click_pos), button(click_pos, true)]
        )
        .is_none()
    );
    let sampled = frame(Tool::WbEyedropper, vec![button(click_pos, false)]);
    match sampled {
        Some(CanvasAction::SampleWhiteBalance { uv }) => {
            assert!((uv[0] - 0.5).abs() < 0.05);
            assert!((uv[1] - 0.5).abs() < 0.05);
        }
        other => panic!("expected SampleWhiteBalance, got {other:?}"),
    }

    // Targeted adjustment vertical drag emits live delta then committed on release
    let tat_tool = Tool::TargetedAdjustment(TatTarget::HslSaturation);
    let start = pos2(400., 320.);
    let up = pos2(400., 280.);
    assert!(
        frame(
            tat_tool,
            vec![Event::PointerMoved(start), button(start, true)]
        )
        .is_none()
    );
    let dragging = frame(tat_tool, vec![Event::PointerMoved(up)]);
    match dragging {
        Some(CanvasAction::TargetedDrag {
            target,
            delta,
            committed,
            ..
        }) => {
            assert_eq!(target, TatTarget::HslSaturation);
            assert!(
                delta > 15.0,
                "dragging upward should yield positive delta, got {delta}"
            );
            assert!(!committed);
        }
        other => panic!("expected live TargetedDrag, got {other:?}"),
    }
    let released = frame(tat_tool, vec![button(up, false)]);
    match released {
        Some(CanvasAction::TargetedDrag {
            target, committed, ..
        }) => {
            assert_eq!(target, TatTarget::HslSaturation);
            assert!(committed);
        }
        other => panic!("expected committed TargetedDrag, got {other:?}"),
    }
}

#[test]
fn rgb_to_point_color_swatch_computes_hue_sat_luma() {
    let red = rgb_to_point_color_swatch([1.0, 0.0, 0.0]);
    assert!(red.enabled);
    assert!(red.src_hue_deg.abs() < 1e-3);
    assert!((red.src_sat - 1.0).abs() < 1e-4);
    assert!((red.src_luma - 0.2126).abs() < 1e-3);

    let green = rgb_to_point_color_swatch([0.0, 1.0, 0.0]);
    assert!((green.src_hue_deg - 120.0).abs() < 1e-3);
    assert!((green.src_sat - 1.0).abs() < 1e-4);
    assert!((green.src_luma - 0.7152).abs() < 1e-3);

    let blue = rgb_to_point_color_swatch([0.0, 0.0, 1.0]);
    assert!((blue.src_hue_deg - 240.0).abs() < 1e-3);
    assert!((blue.src_sat - 1.0).abs() < 1e-4);
    assert!((blue.src_luma - 0.0722).abs() < 1e-3);

    let gray = rgb_to_point_color_swatch([0.5, 0.5, 0.5]);
    assert_eq!(gray.src_sat, 0.0);
    assert!((gray.src_luma - 0.5).abs() < 1e-3);

    let nan_guard = rgb_to_point_color_swatch([f32::NAN, 0.5, 0.5]);
    assert_eq!(nan_guard, PointColorSwatch::default());
}

#[test]
fn guided_upright_ai_object_box_and_pickers_emit_actions_headless() {
    use egui::{Context, Event, Modifiers, RawInput};
    let ctx = Context::default();
    let meta = rawr_decode::generate_synthetic_bayer_raw(96, 64).metadata;
    let mut recipe = EditRecipe::default();
    let mut canvas = Canvas::default();

    let mut frame = |tool: Tool, events: Vec<Event>| {
        canvas.tool = tool;
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800., 600.))),
            events,
            ..Default::default()
        };
        let mut edit = SliderResult::default();
        ctx.run_ui(input, |ui| {
            edit = canvas.show(ui, (96, 64), &meta, &mut recipe, 0);
        })
        .textures_delta
        .clear();
        (edit, canvas.take_action(), recipe.clone())
    };
    let button = |pos, pressed| Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };

    // 1. PointColorPicker click emits PickPointColor
    frame(Tool::PointColorPicker, vec![]);
    let p = pos2(400., 300.);
    frame(
        Tool::PointColorPicker,
        vec![Event::PointerMoved(p), button(p, true)],
    );
    let (_, act, _) = frame(Tool::PointColorPicker, vec![button(p, false)]);
    assert!(matches!(act, Some(CanvasAction::PickPointColor { .. })));

    // 2. LensBlurFocusPicker click emits PickLensBlurFocus
    frame(Tool::LensBlurFocusPicker, vec![]);
    frame(
        Tool::LensBlurFocusPicker,
        vec![Event::PointerMoved(p), button(p, true)],
    );
    let (_, act, _) = frame(Tool::LensBlurFocusPicker, vec![button(p, false)]);
    assert!(matches!(act, Some(CanvasAction::PickLensBlurFocus { .. })));

    // 3. GuidedUpright drag adds guide lines (up to 4)
    frame(Tool::GuidedUpright, vec![]);
    let g_start = pos2(260., 180.);
    let g_end = pos2(260., 420.);
    frame(
        Tool::GuidedUpright,
        vec![Event::PointerMoved(g_start), button(g_start, true)],
    );
    frame(Tool::GuidedUpright, vec![Event::PointerMoved(g_end)]);
    let (edit, _, snap) = frame(Tool::GuidedUpright, vec![button(g_end, false)]);
    assert!(edit.changed && edit.committed);
    assert_eq!(snap.geometry.upright_guides.len(), 1);
    assert!(snap.geometry.upright_guides[0].end[1] > snap.geometry.upright_guides[0].start[1]);

    // 4. RedEye click pushes RedEyePatch with pupil_darken 55.0
    let re_tool = Tool::RedEye { radius: 0.02 };
    frame(re_tool, vec![]);
    frame(re_tool, vec![Event::PointerMoved(p), button(p, true)]);
    let (edit, _, snap) = frame(re_tool, vec![button(p, false)]);
    assert!(edit.changed && edit.committed);
    assert_eq!(snap.red_eyes.len(), 1);
    assert!((snap.red_eyes[0].radius - 0.02).abs() < 1e-5);
    assert!((snap.red_eyes[0].pupil_darken - 55.0).abs() < 1e-5);

    // 5. AiObjectBox drag > 0.02 emits RunAiObjectBox
    frame(Tool::AiObjectBox, vec![]);
    let b_start = pos2(250., 200.);
    let b_end = pos2(550., 400.);
    frame(
        Tool::AiObjectBox,
        vec![Event::PointerMoved(b_start), button(b_start, true)],
    );
    frame(Tool::AiObjectBox, vec![Event::PointerMoved(b_end)]);
    let (_, act, _) = frame(Tool::AiObjectBox, vec![button(b_end, false)]);
    match act {
        Some(CanvasAction::RunAiObjectBox { box_uv }) => {
            assert!(box_uv[2] - box_uv[0] > 0.2);
            assert!(box_uv[3] - box_uv[1] > 0.2);
        }
        other => panic!("expected RunAiObjectBox, got {other:?}"),
    }

    // 6. AiObjectRemoveBrush records strokes while dragging
    let rem_tool = Tool::AiObjectRemoveBrush { radius: 0.035 };
    frame(rem_tool, vec![]);
    frame(
        rem_tool,
        vec![Event::PointerMoved(b_start), button(b_start, true)],
    );
    frame(rem_tool, vec![Event::PointerMoved(p)]);
    frame(rem_tool, vec![button(p, false)]);
    drop(frame);
    assert!(!canvas.remove_strokes.is_empty());
}

#[test]
fn ai_object_points_and_brush_emit_prompt_actions_and_undo_clear_headless() {
    use egui::{Context, Event, Modifiers, RawInput};
    let ctx = Context::default();
    let meta = rawr_decode::generate_synthetic_bayer_raw(96, 64).metadata;
    let mut recipe = EditRecipe::default();
    let mut canvas = Canvas::default();

    let mut frame = |tool: Tool, events: Vec<Event>| {
        canvas.tool = tool;
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800., 600.))),
            events,
            ..Default::default()
        };
        ctx.run_ui(input, |ui| {
            let _ = canvas.show(ui, (96, 64), &meta, &mut recipe, 0);
        })
        .textures_delta
        .clear();
        canvas.take_action()
    };
    let btn = |pos, button, pressed, modifiers| Event::PointerButton {
        pos,
        button,
        pressed,
        modifiers,
    };

    // 1. AiObjectPoints left-click adds positive (+) foreground point
    frame(Tool::AiObjectPoints, vec![]);
    let p_pos = pos2(380., 300.);
    frame(
        Tool::AiObjectPoints,
        vec![
            Event::PointerMoved(p_pos),
            btn(p_pos, PointerButton::Primary, true, Modifiers::NONE),
        ],
    );
    let act = frame(
        Tool::AiObjectPoints,
        vec![btn(p_pos, PointerButton::Primary, false, Modifiers::NONE)],
    );
    match act {
        Some(CanvasAction::RunAiObjectPrompt {
            box_uv,
            points,
            brush_strokes,
            refine_active,
        }) => {
            assert!(box_uv.is_none());
            assert_eq!(points.len(), 1);
            assert!(points[0].positive);
            assert!(brush_strokes.is_empty());
            assert!(refine_active);
        }
        other => panic!("expected RunAiObjectPrompt(+), got {other:?}"),
    }

    // 2. AiObjectPoints right-click adds negative (-) background exclusion point
    let p_neg = pos2(460., 320.);
    frame(
        Tool::AiObjectPoints,
        vec![
            Event::PointerMoved(p_neg),
            btn(p_neg, PointerButton::Secondary, true, Modifiers::NONE),
        ],
    );
    let act = frame(
        Tool::AiObjectPoints,
        vec![btn(p_neg, PointerButton::Secondary, false, Modifiers::NONE)],
    );
    match act {
        Some(CanvasAction::RunAiObjectPrompt { points, .. }) => {
            assert_eq!(points.len(), 2);
            assert!(points[0].positive);
            assert!(!points[1].positive);
        }
        other => panic!("expected RunAiObjectPrompt(-), got {other:?}"),
    }

    // 3. AiObjectBrush drag records a freehand stroke and emits RunAiObjectPrompt
    let s0 = pos2(300., 250.);
    let s1 = pos2(420., 280.);
    let s2 = pos2(500., 360.);
    frame(Tool::AiObjectBrush, vec![]);
    frame(
        Tool::AiObjectBrush,
        vec![
            Event::PointerMoved(s0),
            btn(s0, PointerButton::Primary, true, Modifiers::NONE),
        ],
    );
    frame(Tool::AiObjectBrush, vec![Event::PointerMoved(s1)]);
    frame(Tool::AiObjectBrush, vec![Event::PointerMoved(s2)]);
    let act = frame(
        Tool::AiObjectBrush,
        vec![btn(s2, PointerButton::Primary, false, Modifiers::NONE)],
    );
    match act {
        Some(CanvasAction::RunAiObjectPrompt {
            points,
            brush_strokes,
            refine_active,
            ..
        }) => {
            assert_eq!(points.len(), 2);
            assert_eq!(brush_strokes.len(), 1);
            assert!(brush_strokes[0].len() >= 2);
            assert!(refine_active);
        }
        other => panic!("expected RunAiObjectPrompt(brush), got {other:?}"),
    }

    // 4. Summary + undo + clear work cleanly
    drop(frame);
    assert_eq!(canvas.object_prompt_summary(), (false, 2, 1));
    assert!(canvas.undo_last_object_prompt());
    assert_eq!(canvas.object_prompt_summary(), (false, 2, 0));
    assert!(canvas.undo_last_object_prompt());
    assert_eq!(canvas.object_prompt_summary(), (false, 1, 0));
    canvas.clear_object_prompt();
    assert_eq!(canvas.object_prompt_summary(), (false, 0, 0));
    assert!(!canvas.undo_last_object_prompt());
}

#[test]
fn zero_size_image_rect_uv_and_collapsed_viewport_never_produce_nan() {
    for rect in [
        Rect::from_min_size(pos2(10., 20.), Vec2::ZERO),
        Rect::from_min_size(pos2(10., 20.), vec2(0., 300.)),
        Rect::from_min_size(pos2(10., 20.), vec2(300., 0.)),
    ] {
        let img = ImageRect(rect);
        for pt in [pos2(10., 20.), pos2(120., -40.), pos2(f32::NAN, 50.)] {
            let uv = img.uv(pt);
            assert!(
                uv[0].is_finite() && uv[1].is_finite(),
                "zero-size uv must be finite, got {uv:?}"
            );
            assert!((0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]));
        }
    }

    // Verify collapsed viewport & zero image dimensions keep zoom/split finite.
    let ctx = egui::Context::default();
    let meta = PhotoMetadata::default();
    let mut recipe = EditRecipe::default();
    let mut canvas = Canvas {
        compare: CompareMode::Split,
        ..Default::default()
    };
    let input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::ZERO)),
        ..Default::default()
    };
    ctx.run_ui(input, |ui| {
        let _ = canvas.show(ui, (0, 0), &meta, &mut recipe, 0);
    })
    .textures_delta
    .clear();
    assert!(canvas.zoom().is_finite() && canvas.zoom() > 0.0);
    assert!(canvas.split().is_finite());
    assert!(canvas.pan().x.is_finite() && canvas.pan().y.is_finite());
}

#[test]
fn brush_dabs_are_capped_at_max_brush_dabs() {
    let mut recipe = EditRecipe::default();
    let prefilled: Vec<BrushDab> = (0..(MAX_BRUSH_DABS - 10))
        .map(|_| BrushDab {
            pos: [0.1, 0.5],
            radius: 0.02,
            feather: 0.5,
            flow: 0.8,
        })
        .collect();
    recipe.masks.push(LocalMask {
        sub_masks: vec![SubMask::Brush {
            dabs: prefilled,
            auto_mask: false,
            op: MaskCombineOp::Add,
        }],
        ..Default::default()
    });
    let image = ImageRect(Rect::from_min_size(Pos2::ZERO, vec2(800., 400.)));
    let tool = Tool::MaskBrush {
        mask_idx: 0,
        radius: 0.02,
        feather: 0.5,
        flow: 0.8,
    };
    // Long stroke that would normally add >100 dabs must stop strictly at MAX_BRUSH_DABS.
    let _ = draw_mask(&mut recipe, tool, 0, [0.1, 0.5], [0.9, 0.5], image, true);
    let SubMask::Brush { dabs, .. } = &recipe.masks[0].sub_masks[0] else {
        unreachable!()
    };
    assert_eq!(dabs.len(), MAX_BRUSH_DABS);

    // Further brush calls once capped must be a no-op returning false.
    let changed = draw_mask(&mut recipe, tool, 0, [0.2, 0.2], [0.8, 0.8], image, true);
    assert!(!changed);
    let SubMask::Brush { dabs, .. } = &recipe.masks[0].sub_masks[0] else {
        unreachable!()
    };
    assert_eq!(dabs.len(), MAX_BRUSH_DABS);
}
