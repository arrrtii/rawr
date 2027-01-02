use super::canvas_transform::{
    apply_scale_handle_drag, hit_test_transform_handle, transform_rotate_handle_pos,
    transform_screen_corners,
};
use super::types::TransformDragHandle;
use super::{ComposeTool, ComposeWorkspaceState};
use crate::theme;
use egui::{Key, Pos2, Rect, pos2, vec2};
use rawr_core::{
    BezierAnchor, BlendMode, BuiltinSkyPreset, ComposeAdjustment, ComposeDocument,
    ComposeLayerKind, ComposeLayerMask, GradientStop, LayerTransform, RetouchStrokeKind, ToneRange,
    VectorPath, VectorShapeKind,
};
use rawr_export::PsdLayerInput;
use rawr_gpu::SelectionState;
use std::path::PathBuf;

fn synthetic_rgba8(w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            out.extend_from_slice(&[
                ((x * 255) / w.max(1)) as u8,
                ((y * 255) / h.max(1)) as u8,
                140,
                255,
            ]);
        }
    }
    out
}

#[test]
fn compose_rail_shows_the_translated_tools_and_selects_by_name_without_hover() {
    use crate::i18n::{self, tr};
    use egui::{Event, Modifiers, PointerButton, Shape};

    let ctx = egui::Context::default();
    theme::apply_darkroom_theme(&ctx);
    let mut state = ComposeWorkspaceState::new();
    for code in ["en", "pl"] {
        i18n::select(Some(code));
        i18n::install_fonts(&ctx, code);
        let frame = |state: &mut ComposeWorkspaceState, events| {
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(
                        Pos2::ZERO,
                        vec2(super::TOOL_RAIL_WIDTH - 10., 500.),
                    )),
                    events,
                    ..Default::default()
                },
                |ui| state.render_left_tool_rail(ui),
            );
            out.textures_delta.clear();
            out.shapes
        };
        let shapes = frame(&mut state, vec![]);
        let find = |name: &str| {
            shapes
                .iter()
                .find_map(|s| match &s.shape {
                    Shape::Text(t) if t.galley.text() == name => {
                        let rect = t.galley.rect.translate(t.pos.to_vec2());
                        assert!(
                            s.clip_rect.contains_rect(rect) && !t.galley.elided,
                            "{name} {rect:?}"
                        );
                        Some(rect)
                    }
                    _ => None,
                })
                .unwrap_or_else(|| panic!("missing visible label {name}"))
        };
        for tool in ComposeTool::ALL {
            let label = find(tr(tool.rail_label()));
            let key = find(tool.shortcut());
            assert!(label.right() < key.left() && (label.center().y - key.center().y).abs() <= 1.);
            let pos = label.center();
            for pressed in [true, false] {
                frame(
                    &mut state,
                    vec![
                        Event::PointerMoved(pos),
                        Event::PointerButton {
                            pos,
                            pressed,
                            button: PointerButton::Primary,
                            modifiers: Modifiers::NONE,
                        },
                    ],
                );
            }
            assert_eq!(state.active_tool, tool);
        }
        for name in ["Layer Mask", "Quick Mask"] {
            find(tr(name));
        }
    }
    i18n::select(Some("en"));
}

#[test]
fn compose_view_renders_cleanly_at_laptop_and_desktop_widths() {
    let ctx = egui::Context::default();
    theme::apply_darkroom_theme(&ctx);

    let mut state = ComposeWorkspaceState::new();
    let w = 64u32;
    let h = 48u32;
    state.set_base_rgba8(w, h, synthetic_rgba8(w, h), None, 1);

    state.add_adjustment_layer(ComposeAdjustment::Curves {
        rgb: vec![[0.0, 0.0], [0.5, 0.6], [1.0, 1.0]],
        red: Vec::new(),
        green: Vec::new(),
        blue: Vec::new(),
    });
    state.add_text_layer([0.0, -0.1]);
    state.add_shape_layer(0, LayerTransform::default());
    state.add_sky_replacement_layer(
        BuiltinSkyPreset::GoldenSunset,
        ComposeLayerMask::solid(w, h, 180),
    );
    state.add_group_layer();
    state.add_blank_pixel_layer();
    state.show_rulers = true;

    for (vw, vh) in [(1024.0_f32, 700.0_f32), (1440.0_f32, 900.0_f32)] {
        for tool in [
            ComposeTool::MoveTransform,
            ComposeTool::Marquee,
            ComposeTool::MagicWand,
            ComposeTool::Crop,
            ComposeTool::Liquify,
            ComposeTool::PaintBrush,
            ComposeTool::Gradient,
            ComposeTool::PaintBucket,
            ComposeTool::DodgeBurn,
            ComposeTool::PatchMove,
            ComposeTool::PenPath,
        ] {
            state.active_tool = tool;
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(vw, vh))),
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| {
                let c = ui.ctx().clone();
                let _action = state.show(&c, ui, None);
            });
            output.textures_delta.clear();
            assert!(
                !output.shapes.is_empty(),
                "expected painted UI shapes at {vw}x{vh} for tool {tool:?}"
            );
        }
    }

    let tex = state
        .preview_tex
        .as_ref()
        .expect("preview texture should be generated after show()");
    assert_eq!(tex.resolution(), [w as usize, h as usize]);
    assert_eq!(state.last_composite_rgba8.len(), (w * h * 4) as usize);

    state.release_gpu_resources();
    assert!(state.preview_tex.is_none());
    assert!(!state.renderer.is_gpu_initialized());
}

#[test]
fn compose_view_layer_ops_undo_redo_and_psd_extraction() {
    let mut state = ComposeWorkspaceState::new();
    let w = 32u32;
    let h = 24u32;
    state.set_base_rgba8(w, h, synthetic_rgba8(w, h), None, 1);
    assert_eq!(state.doc.layers.len(), 1);

    // Add Adjustment, Text, Shape, and Sky layers.
    state.add_adjustment_layer(ComposeAdjustment::HueSaturation {
        hue_deg: 15.0,
        saturation: 0.2,
        lightness: 0.0,
    });
    state.add_text_layer([0.05, 0.0]);
    state.add_shape_layer(1, LayerTransform::default());
    state.add_sky_replacement_layer(
        BuiltinSkyPreset::DramaticClouds,
        ComposeLayerMask::solid(w, h, 200),
    );
    assert_eq!(state.doc.layers.len(), 5);
    assert!(state.can_undo());

    // Undo & Redo roundtrip
    assert!(state.undo());
    assert_eq!(state.doc.layers.len(), 4);
    assert!(state.can_redo());
    assert!(state.redo());
    assert_eq!(state.doc.layers.len(), 5);

    // Attach AI mask to a specific layer
    let target_id = state.doc.layers[1].id.clone();
    state.attach_mask_to_layer(&target_id, ComposeLayerMask::solid(w, h, 128));
    assert!(state.doc.layers[1].mask.is_some());

    // Import decoded PSD layers preserving clipping & fill_opacity
    let psd_in = vec![PsdLayerInput {
        name: "Imported Glow".to_owned(),
        visible: true,
        opacity: 204,
        fill_opacity: 128,
        clipping: true,
        blend_mode_key: BlendMode::Screen.psd_key(),
        rgba8: vec![255u8; (w * h * 4) as usize],
        mask_r8: Some(vec![255u8; (w * h) as usize]),
        mask_inverted: false,
    }];
    state.import_decoded_psd_layers(w, h, psd_in);
    assert_eq!(state.doc.layers.len(), 6);
    let imported = state.doc.layers.last().expect("imported PSD layer");
    assert_eq!(imported.name, "Imported Glow");
    assert_eq!(imported.blend_mode, BlendMode::Screen);
    assert!(imported.clip_to_below);
    assert!((imported.fill_opacity - (128.0 / 255.0)).abs() < 0.01);
    assert!(imported.mask.is_some());

    // Extract layers for multi-layer PSD export (includes Sky foreground-match harmonization layer -> 7 layers)
    let (pw, ph, psd_layers, merged_rgb8) = state
        .render_layers_for_psd()
        .expect("PSD layer extraction should succeed");
    assert_eq!((pw, ph), (w, h));
    assert_eq!(psd_layers.len(), 7);
    assert_eq!(merged_rgb8.len(), (w * h * 3) as usize);

    // Current composite helper
    let (cw, ch, comp_rgba8) = state
        .current_composite_rgba8(None)
        .expect("composite RGBA8 should succeed");
    assert_eq!((cw, ch), (w, h));
    assert_eq!(comp_rgba8.len(), (w * h * 4) as usize);
}

#[test]
fn slider_pending_undo_coalesces_drag_and_history_jump_restores_state() {
    let mut state = ComposeWorkspaceState::new();
    let w = 24u32;
    let h = 24u32;
    state.set_base_rgba8(
        w,
        h,
        synthetic_rgba8(w, h),
        Some(PathBuf::from("sample.arw")),
        1,
    );
    assert!(!state.needs_autosave());

    // Simulate multi-frame slider drag on Opacity: 1.0 -> 0.8 -> 0.6 -> 0.4 -> commit
    let pre = state.doc.clone();
    state.stage_pending_undo("Layer Opacity", Some(pre));
    state.doc.layers[0].opacity = 0.8;
    state.mark_doc_dirty();
    state.doc.layers[0].opacity = 0.6;
    state.mark_doc_dirty();
    state.doc.layers[0].opacity = 0.4;
    state.mark_doc_dirty();
    state.commit_pending_undo();

    assert_eq!(state.history_entries().len(), 2);
    assert_eq!(state.history_entries()[1].0, "Layer Opacity");
    assert!((state.doc.layers[0].opacity - 0.4).abs() < 1e-6);
    assert!(state.needs_autosave());
    state.mark_saved();
    assert!(!state.needs_autosave());

    assert!(state.undo());
    assert!((state.doc.layers[0].opacity - 1.0).abs() < 1e-6);
    assert!(state.jump_to_history(1));
    assert!((state.doc.layers[0].opacity - 0.4).abs() < 1e-6);
}

#[test]
fn frequency_separation_stamp_flatten_and_safe_merge_down() {
    let mut state = ComposeWorkspaceState::new();
    let w = 32u32;
    let h = 24u32;
    state.set_base_rgba8(w, h, synthetic_rgba8(w, h), None, 1);

    // One-click Frequency Separation adds Low + High (LinearLight) layers
    state.apply_frequency_separation();
    assert_eq!(state.doc.layers.len(), 3);
    assert_eq!(state.doc.layers[2].blend_mode, BlendMode::LinearLight);

    // Reject merging onto an Adjustment layer cleanly
    state.add_adjustment_layer(ComposeAdjustment::Invert);
    state.add_blank_pixel_layer();
    let count_before = state.doc.layers.len();
    state.merge_selected_layer_down();
    assert_eq!(state.doc.layers.len(), count_before);
    assert!(
        state
            .status_note
            .as_deref()
            .unwrap_or("")
            .contains("Cannot merge")
    );

    // Stamp Visible appends a top PixelLayer
    state.stamp_visible();
    assert_eq!(state.doc.layers.len(), count_before + 1);

    // Flatten Image collapses to 1 PixelLayer
    state.flatten_image();
    assert_eq!(state.doc.layers.len(), 1);
    assert!(matches!(
        state.doc.layers[0].kind,
        ComposeLayerKind::PixelLayer { .. }
    ));
}

#[test]
fn marquee_color_range_non_destructive_refine_and_quick_mask() {
    let mut state = ComposeWorkspaceState::new();
    let w = 32u32;
    let h = 32u32;
    state.set_base_rgba8(w, h, synthetic_rgba8(w, h), None, 1);

    // Rectangular marquee + non-destructive feathering (feather 4 -> 0 restores exact raw selection!)
    let raw_sel = SelectionState::from_rect_marquee(w, h, [0.25, 0.25, 0.75, 0.75], 0.0);
    state.apply_selection_candidate(raw_sel.clone());
    state.selection_feather_px = 4.0;
    state.recompute_refined_selection();
    let feathered = state.selection.clone().expect("feathered selection");
    assert_ne!(feathered.alpha_r8, raw_sel.alpha_r8);

    state.selection_feather_px = 0.0;
    state.recompute_refined_selection();
    let restored = state.selection.clone().expect("restored raw selection");
    assert_eq!(restored.alpha_r8, raw_sel.alpha_r8);

    // Color Range selection
    state.apply_color_range_from_rgb([128, 128, 140]);
    assert!(state.selection.is_some());

    // Quick Mask paint modifies selection_raw directly
    state.clear_selection();
    state.quick_mask_mode = true;
    state.apply_paint_or_erase_segment([0.5, 0.5], [0.5, 0.5], false);
    assert!(state.selection.is_some());
}

#[test]
fn curves_gradient_map_pen_path_to_shape_and_transform_handles() {
    let mut state = ComposeWorkspaceState::new();
    let w = 32u32;
    let h = 32u32;
    state.set_base_rgba8(w, h, synthetic_rgba8(w, h), None, 1);

    // Curves + Gradient Map adjustments render cleanly
    state.add_adjustment_layer(ComposeAdjustment::Curves {
        rgb: vec![[0.0, 0.0], [0.25, 0.18], [0.75, 0.82], [1.0, 1.0]],
        red: Vec::new(),
        green: Vec::new(),
        blue: Vec::new(),
    });
    state.add_adjustment_layer(ComposeAdjustment::GradientMap {
        stops: vec![
            GradientStop {
                pos: 0.0,
                rgba: [0.05, 0.05, 0.1, 1.0],
            },
            GradientStop {
                pos: 1.0,
                rgba: [0.95, 0.85, 0.7, 1.0],
            },
        ],
    });
    let comp = state.current_composite_rgba8(None).expect("composite");
    assert_eq!(comp.2.len(), (w * h * 4) as usize);

    // Pen Bezier Path -> CustomPath Shape layer
    state.active_pen_path = VectorPath {
        anchors: vec![
            BezierAnchor::corner([0.2, 0.2]),
            BezierAnchor::corner([0.8, 0.2]),
            BezierAnchor::corner([0.5, 0.8]),
        ],
        closed: true,
    };
    state.convert_pen_path_to_shape();
    let top = state.doc.layers.last().expect("pen shape layer");
    assert!(matches!(
        top.kind,
        ComposeLayerKind::Shape {
            kind: VectorShapeKind::CustomPath(_),
            ..
        }
    ));

    // Interactive Free Transform corner scale & rotation handle hit-testing
    let img_rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(200.0, 200.0));
    let xf = LayerTransform::default();
    let corners = transform_screen_corners(&xf, img_rect);
    let rot = transform_rotate_handle_pos(&corners);
    assert_eq!(
        hit_test_transform_handle(&xf, rot, img_rect),
        TransformDragHandle::Rotate
    );
    assert_eq!(
        hit_test_transform_handle(&xf, corners[2], img_rect),
        TransformDragHandle::CornerBR
    );

    let mut scaled = xf;
    apply_scale_handle_drag(
        &xf,
        TransformDragHandle::CornerBR,
        [1.5, 1.25],
        false,
        false,
        &mut scaled,
    );
    assert!((scaled.scale[0] - 1.5).abs() < 1e-4);
    assert!((scaled.scale[1] - 1.25).abs() < 1e-4);
    // Top-left opposite anchor stays pinned at [0.0, 0.0]
    let tl_after = scaled.forward_map_uv([0.0, 0.0]);
    assert!(tl_after[0].abs() < 1e-4 && tl_after[1].abs() < 1e-4);

    // Selection clipping on a translated PixelLayer maps local UV -> canvas UV via forward_map_uv
    state.add_blank_pixel_layer();
    let pix_idx = state.selected_layer_index().unwrap();
    state.doc.layers[pix_idx].transform.offset_uv = [0.5, 0.0];
    let right_half_sel = SelectionState::from_rect_marquee(w, h, [0.5, 0.0, 1.0, 1.0], 0.0);
    state.apply_selection_candidate(right_half_sel);
    state.fg_color = [1.0, 0.0, 0.0, 1.0];
    // Canvas point [0.75, 0.5] maps to local [0.25, 0.5] (inside selection -> painted!)
    state.apply_paint_or_erase_segment([0.75, 0.5], [0.75, 0.5], false);
    if let ComposeLayerKind::PixelLayer {
        width,
        height,
        rgba8,
    } = &state.doc.layers[pix_idx].kind
    {
        let x = (*width as usize) / 4;
        let y = (*height as usize) / 2;
        let p = (y * (*width as usize) + x) * 4;
        assert!(
            rgba8[p + 3] > 128,
            "expected painted pixel inside canvas selection"
        );
    }
}

#[test]
fn retouch_guard_rejects_non_raster_layers_without_dead_strokes_or_undo() {
    let mut state = ComposeWorkspaceState::new();
    let w = 32u32;
    let h = 32u32;
    state.set_base_rgba8(w, h, synthetic_rgba8(w, h), None, 1);

    // Add every non-raster layer kind: Text, Shape, Adjustment, Group, SolidFill, GradientFill, SkyReplacement.
    state.add_text_layer([0.0, 0.0]);
    let text_id = state.selected_layer_id.clone().unwrap();
    state.add_shape_layer(0, LayerTransform::default());
    let shape_id = state.selected_layer_id.clone().unwrap();
    state.add_adjustment_layer(ComposeAdjustment::Invert);
    let adj_id = state.selected_layer_id.clone().unwrap();
    state.add_group_layer();
    let group_id = state.selected_layer_id.clone().unwrap();
    state.add_solid_fill_layer();
    let solid_id = state.selected_layer_id.clone().unwrap();
    state.add_gradient_fill_layer();
    let grad_id = state.selected_layer_id.clone().unwrap();
    state.add_sky_replacement_layer(
        BuiltinSkyPreset::GoldenSunset,
        ComposeLayerMask::solid(w, h, 255),
    );
    let sky_id = state.selected_layer_id.clone().unwrap();

    let expected_note = "Retouch requires RAW Base, Pixel, or Image layer (or Rasterize)";
    for layer_id in [
        text_id.clone(),
        shape_id,
        adj_id,
        group_id,
        solid_id,
        grad_id,
        sky_id,
    ] {
        state.selected_layer_id = Some(layer_id);
        state.edit_mask_mode = false;
        state.quick_mask_mode = false;
        state.status_note = None;
        let hist_before = state.history_entries().len();
        let strokes_before = state.doc.retouch_strokes.len();

        // Mode C Paint on non-raster layer must reject cleanly with zero strokes & zero Undo entries.
        let pre_doc = state.doc.clone();
        state.stage_pending_undo("Paint Stroke", Some(pre_doc));
        state.apply_paint_or_erase_segment([0.4, 0.4], [0.6, 0.6], false);
        state.commit_pending_undo();
        assert_eq!(state.doc.retouch_strokes.len(), strokes_before);
        assert_eq!(state.history_entries().len(), hist_before);
        assert_eq!(state.status_note.as_deref(), Some(expected_note));
        assert!(state.active_stroke_id.is_none());

        // Retouch tool (CloneStamp) on non-raster layer must also reject cleanly.
        state.status_note = None;
        let pre_doc2 = state.doc.clone();
        state.stage_pending_undo("Clone Stamp", Some(pre_doc2));
        state.begin_or_apply_retouch_stroke(
            RetouchStrokeKind::CloneStamp {
                source_uv: [0.2, 0.2],
                opacity: 1.0,
            },
            [0.5, 0.5],
        );
        state.extend_or_apply_retouch_stroke([0.6, 0.6]);
        state.commit_pending_undo();
        assert_eq!(state.doc.retouch_strokes.len(), strokes_before);
        assert_eq!(state.history_entries().len(), hist_before);
        assert_eq!(state.status_note.as_deref(), Some(expected_note));
        assert!(state.active_stroke_id.is_none());
    }

    // Painting a layer mask in edit_mask_mode on a Text layer MUST still work.
    state.selected_layer_id = Some(text_id);
    state.edit_mask_mode = true;
    state.apply_paint_or_erase_segment([0.5, 0.5], [0.5, 0.5], true);
    let text_idx = state.selected_layer_index().unwrap();
    assert!(
        state.doc.layers[text_idx].mask.is_some(),
        "edit_mask_mode painting must remain allowed on non-raster layers"
    );
    state.edit_mask_mode = false;

    // SmartRawBase and PixelLayer MUST still accept retouch strokes.
    state.selected_layer_id = Some(state.doc.layers[0].id.clone());
    state.begin_or_apply_retouch_stroke(
        RetouchStrokeKind::Dodge {
            range: ToneRange::Midtones,
            exposure: 0.4,
        },
        [0.5, 0.5],
    );
    assert_eq!(state.doc.retouch_strokes.len(), 1);
}

#[test]
fn cropped_canvas_maps_pointer_uv_to_base_space_and_keeps_selection_aligned() {
    let mut state = ComposeWorkspaceState::new();
    let w = 64u32;
    let h = 48u32;
    // Distinct quadrants so we can verify base-space alignment cleanly.
    let mut base = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let p = ((y * w + x) * 4) as usize;
            let (r, g, b) = if x < w / 2 {
                (220, 40, 40)
            } else {
                (40, 60, 220)
            };
            base[p] = r;
            base[p + 1] = g;
            base[p + 2] = b;
            base[p + 3] = 255;
        }
    }
    state.set_base_rgba8(w, h, base, None, 1);

    // Apply non-identity crop + straighten.
    state.doc.canvas.crop_uv = Some([0.25, 0.25, 0.75, 0.75]);
    state.doc.canvas.straighten_deg = 12.0;
    state.mark_doc_dirty();

    let img_rect = Rect::from_min_size(pos2(100.0, 50.0), vec2(320.0, 240.0));
    state.active_tool = ComposeTool::PaintBrush;

    // Pointer UV mapping must match rawr_gpu::cropped_uv_to_base_uv and round-trip through base_uv_to_screen.
    let screen_pt = pos2(180.0, 110.0); // raw display UV = [0.25, 0.25]
    let mapped_base = state.pointer_screen_to_base_uv(screen_pt, img_rect);
    let expected_base = rawr_gpu::cropped_uv_to_base_uv([0.25, 0.25], w, h, &state.doc.canvas);
    assert!((mapped_base[0] - expected_base[0]).abs() < 1e-5);
    assert!((mapped_base[1] - expected_base[1]).abs() < 1e-5);
    let back_screen = state.base_uv_to_screen(mapped_base, img_rect);
    assert!(
        back_screen.distance(screen_pt) < 1e-2,
        "base_uv_to_screen must invert pointer_screen_to_base_uv: {:?} vs {:?}",
        back_screen,
        screen_pt
    );

    // While Crop tool is active, pointer UVs stay in raw display [0..1] space.
    state.active_tool = ComposeTool::Crop;
    let crop_uv = state.pointer_screen_to_base_uv(screen_pt, img_rect);
    assert!((crop_uv[0] - 0.25).abs() < 1e-5 && (crop_uv[1] - 0.25).abs() < 1e-5);
    state.active_tool = ComposeTool::PaintBrush;

    // Uncropped composite stays full base resolution (64x48) while cropped composite & PSD are (32x24).
    let (uw, uh, uncropped_rgba) = state
        .current_uncropped_composite_rgba8(None)
        .expect("uncropped composite");
    assert_eq!((uw, uh), (w, h));
    assert_eq!(uncropped_rgba.len(), (w * h * 4) as usize);

    let (cw, ch, cropped_rgba) = state
        .current_composite_rgba8(None)
        .expect("cropped composite");
    assert_eq!((cw, ch), (32, 24));
    assert_eq!(cropped_rgba.len(), (32 * 24 * 4) as usize);

    let (pw, ph, psd_layers, merged_rgb8) = state
        .render_layers_for_psd()
        .expect("cropped PSD extraction");
    assert_eq!((pw, ph), (32, 24));
    assert!(!psd_layers.is_empty());
    assert_eq!(merged_rgb8.len(), (32 * 24 * 3) as usize);

    // Color Range selection & Layer via Copy & Freq Sep must stay in base (64x48) dimensions!
    state.apply_color_range_from_rgb([220, 40, 40]);
    let sel = state.selection.as_ref().expect("color range selection");
    assert_eq!((sel.width, sel.height), (w, h));

    state.layer_via_copy();
    let copy_layer = state.doc.layers.last().expect("copy layer");
    match &copy_layer.kind {
        ComposeLayerKind::PixelLayer { width, height, .. } => {
            assert_eq!((*width, *height), (w, h));
        }
        other => panic!("expected PixelLayer from layer_via_copy, got {:?}", other),
    }

    state.apply_frequency_separation();
    let high_layer = state.doc.layers.last().expect("fs high layer");
    match &high_layer.kind {
        ComposeLayerKind::PixelLayer { width, height, .. } => {
            assert_eq!((*width, *height), (w, h));
        }
        other => panic!("expected PixelLayer from freq sep, got {:?}", other),
    }
}

#[test]
fn pixel_layer_clone_under_selection_records_continuous_stroke_with_mask() {
    let mut state = ComposeWorkspaceState::new();
    let w = 64u32;
    let h = 64u32;
    // Three vertical color bands: [0..0.25) red, [0.25..0.50) green, [0.50..1.0) blue.
    let mut base = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let p = ((y * w + x) * 4) as usize;
            if x < w / 4 {
                base[p] = 230;
                base[p + 1] = 20;
                base[p + 2] = 20;
            } else if x < w / 2 {
                base[p] = 20;
                base[p + 1] = 230;
                base[p + 2] = 30;
            } else {
                base[p] = 20;
                base[p + 1] = 30;
                base[p + 2] = 200;
            }
            base[p + 3] = 255;
        }
    }
    state.set_base_rgba8(w, h, base, None, 1);
    state.add_blank_pixel_layer();
    state.sample_all_layers = true;
    state.brush_radius_uv = 0.08;
    state.brush_hardness = 1.0;
    state.brush_opacity = 1.0;

    // Restrict selection to bottom-right quadrant [0.5..1.0, 0.5..1.0].
    let sel = SelectionState::from_rect_marquee(w, h, [0.5, 0.5, 1.0, 1.0], 0.0);
    state.apply_selection_candidate(sel);

    // Clone starting at source [0.10, 0.25] (red band) with anchor [0.45, 0.65] -> [0.60, 0.65] -> [0.75, 0.65].
    // Because anchor stays pinned at points_uv[0] = 0.45 (offset = -0.35), destination x = 0.70 samples
    // x = 0.70 - 0.35 = 0.35 (GREEN band!), whereas a broken stateless segment reset would sample RED!
    state.begin_or_apply_retouch_stroke(
        RetouchStrokeKind::CloneStamp {
            source_uv: [0.10, 0.25],
            opacity: 1.0,
        },
        [0.45, 0.65],
    );
    state.extend_or_apply_retouch_stroke([0.60, 0.65]);
    state.extend_or_apply_retouch_stroke([0.75, 0.65]);

    assert_eq!(
        state.doc.retouch_strokes.len(),
        1,
        "PixelLayer CloneStamp under selection must record one continuous RetouchStroke"
    );
    let stroke = &state.doc.retouch_strokes[0];
    assert_eq!(state.active_stroke_id, Some(stroke.id));
    assert_eq!(stroke.points_uv.len(), 3);
    assert_eq!(stroke.points_uv[0], [0.45, 0.65]);
    assert!(
        stroke.selection_mask.is_some(),
        "RetouchStroke must capture active selection_mask"
    );

    let (_, _, comp) = state.current_composite_rgba8(None).expect("composite");
    // Inside selection at (0.70, 0.65) -> cloned GREEN from [0.35, 0.25] (proving continuous anchor offset!)
    let inside_x = (0.70 * w as f32) as usize;
    let inside_y = (0.65 * h as f32) as usize;
    let p_in = (inside_y * w as usize + inside_x) * 4;
    assert!(
        comp[p_in] < 60 && comp[p_in + 1] > 180 && comp[p_in + 2] < 80,
        "expected green cloned pixel proving continuous anchor offset inside selection, got {:?}",
        &comp[p_in..p_in + 4]
    );
    // Outside selection at (0.45, 0.65): MUST stay original green (NOT overwritten with red from [0.10, 0.25]!)
    let out_clone_x = (0.45 * w as f32) as usize;
    let out_clone_y = (0.65 * h as f32) as usize;
    let p_out_clone = (out_clone_y * w as usize + out_clone_x) * 4;
    assert!(
        comp[p_out_clone] < 60 && comp[p_out_clone + 1] > 180,
        "CloneStamp outside selection_mask must be clipped, got {:?}",
        &comp[p_out_clone..p_out_clone + 4]
    );

    // Mode C red paint stroke across selection on SmartRawBase must also capture selection_mask and clip!
    state.active_stroke_id = None;
    state.selected_layer_id = Some(state.doc.layers[0].id.clone());
    state.fg_color = [1.0, 0.0, 0.0, 1.0];
    state.apply_paint_or_erase_segment([0.35, 0.65], [0.70, 0.65], false);
    assert_eq!(state.doc.retouch_strokes.len(), 2);
    assert!(state.doc.retouch_strokes[1].selection_mask.is_some());

    let (_, _, comp2) = state.current_composite_rgba8(None).expect("composite2");
    let out_x = (0.35 * w as f32) as usize;
    let out_y = (0.65 * h as f32) as usize;
    let p_out = (out_y * w as usize + out_x) * 4;
    assert!(
        comp2[p_out] < 60 && comp2[p_out + 1] > 180,
        "Mode C stroke outside selection_mask must be clipped, got {:?}",
        &comp2[p_out..p_out + 4]
    );
}

#[test]
fn layer_group_move_into_group_nests_visually_in_tree_order() {
    let mut state = ComposeWorkspaceState::new();
    let w = 16u32;
    let h = 16u32;
    state.set_base_rgba8(w, h, synthetic_rgba8(w, h), None, 1);
    let base_id = state.doc.layers[0].id.clone();

    state.add_blank_pixel_layer();
    let a_id = state.selected_layer_id.clone().unwrap();
    state.add_group_layer();
    let g_id = state.selected_layer_id.clone().unwrap();
    // Add B and C at top level (clear parent_group_id so they sit above Group).
    state.add_blank_pixel_layer();
    let b_id = state.selected_layer_id.clone().unwrap();
    state.doc.layers.last_mut().unwrap().parent_group_id = None;
    state.add_solid_fill_layer();
    let c_id = state.selected_layer_id.clone().unwrap();
    state.doc.layers.last_mut().unwrap().parent_group_id = None;

    // Move B (currently above Group G) into Group G.
    state.selected_layer_id = Some(b_id.clone());
    state.move_selected_into_group();

    let b_pos = state.doc.layers.iter().position(|l| l.id == b_id).unwrap();
    let g_pos = state.doc.layers.iter().position(|l| l.id == g_id).unwrap();
    assert_eq!(
        state.doc.layers[b_pos].parent_group_id.as_deref(),
        Some(g_id.as_str())
    );
    assert_eq!(
        b_pos + 1,
        g_pos,
        "moved child must be relocated immediately before its Group index"
    );

    let panel_ids: Vec<&str> = rawr_gpu::compose_layer_tree_order_bottom_to_top(&state.doc.layers)
        .into_iter()
        .rev()
        .map(|i| state.doc.layers[i].id.as_str())
        .collect();
    assert_eq!(
        panel_ids,
        vec![
            c_id.as_str(),
            g_id.as_str(),
            b_id.as_str(),
            a_id.as_str(),
            base_id.as_str()
        ],
        "Layers panel tree order must nest B directly underneath Group G"
    );

    // Move A (currently below Group G) into Group G too.
    state.selected_layer_id = Some(a_id.clone());
    state.move_selected_into_group();
    let panel_ids_2: Vec<&str> =
        rawr_gpu::compose_layer_tree_order_bottom_to_top(&state.doc.layers)
            .into_iter()
            .rev()
            .map(|i| state.doc.layers[i].id.as_str())
            .collect();
    assert_eq!(
        panel_ids_2,
        vec![
            c_id.as_str(),
            g_id.as_str(),
            a_id.as_str(),
            b_id.as_str(),
            base_id.as_str()
        ],
        "both grouped children must nest directly underneath Group G"
    );
}

#[test]
fn compose_view_wave2b_thumb_keys_quick_mask_dirty_crop_guides_and_release_vram() {
    let mut state = ComposeWorkspaceState::new();
    let w = 32u32;
    let h = 24u32;
    state.set_base_rgba8(w, h, synthetic_rgba8(w, h), None, 1);
    state.add_blank_pixel_layer();
    state.add_adjustment_layer(ComposeAdjustment::BrightnessContrast {
        brightness: 0.1,
        contrast: 0.05,
    });

    let ctx = egui::Context::default();
    let run_frame = |state: &mut ComposeWorkspaceState| {
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
            ..Default::default()
        };
        let mut output = ctx.run_ui(input, |ui| {
            let c = ui.ctx().clone();
            let _ = state.show(&c, ui, None);
        });
        output.textures_delta.clear();
    };

    // Initial render populates preview, last_composite_rgba8, and per-layer thumbnails.
    run_frame(&mut state);
    assert!(state.preview_tex.is_some());
    assert_eq!(state.last_composite_rgba8.len(), (w * h * 4) as usize);
    assert!(state.pending_undo.is_none());

    // P2-1: Adding ruler guides alone must NOT mark canvas_view_is_cropped().
    state.doc.canvas.guides_h.push(0.5);
    state.doc.canvas.guides_v.push(0.25);
    assert!(
        !state.canvas_view_is_cropped(),
        "ruler guides alone must not trigger crop coordinate transforms"
    );

    // P1-2: Per-layer thumbnail cache keys stay stable for unchanged SmartRawBase & PixelLayer
    // when editing an Adjustment layer's opacity.
    let base_key_before = (state.layer_thumb_content_hash(0), state.base_revision);
    let pix_key_before = (state.layer_thumb_content_hash(1), state.base_revision);
    state.doc.layers[2].opacity = 0.42;
    state.mark_doc_dirty();
    assert_eq!(
        (state.layer_thumb_content_hash(0), state.base_revision),
        base_key_before,
        "SmartRawBase thumbnail key must not change when Adjustment opacity changes"
    );
    assert_eq!(
        (state.layer_thumb_content_hash(1), state.base_revision),
        pix_key_before,
        "PixelLayer thumbnail key must not change when Adjustment opacity changes"
    );

    // P1-2 / Gap Review #3: mark_doc_dirty() must NOT dirty quick_mask_dirty;
    // entering Crop tool and toggling show_before_raw MUST dirty quick_mask_dirty.
    state.quick_mask_dirty = false;
    state.mark_doc_dirty();
    assert!(
        !state.quick_mask_dirty,
        "mark_doc_dirty() must not eagerly invalidate quick_mask_dirty"
    );
    state.active_tool = ComposeTool::Crop;
    run_frame(&mut state);
    assert!(
        state.quick_mask_dirty,
        "entering Crop tool must mark quick_mask_dirty"
    );

    // P1-3: release_gpu_resources() frees preview/quick_mask textures, thumb_cache,
    // last_composite_rgba8 buffer capacity, and marks dirty for lazy rebuild.
    state.release_gpu_resources();
    assert!(state.preview_tex.is_none());
    assert!(state.quick_mask_tex.is_none());
    assert!(state.thumb_cache.is_empty());
    assert!(state.last_composite_rgba8.is_empty());
    assert_eq!(state.last_composite_rgba8.capacity(), 0);
    assert!(state.dirty);
    assert!(state.tex_dirty);
    assert!(state.quick_mask_dirty);
    assert!(!state.renderer.is_gpu_initialized());

    // Wave 2A: modal_open suppresses keyboard shortcuts; thumb_cache prunes deleted layers
    // and reuses TextureHandle in-place; clear_session_buffers & invalidate_base_revision work.
    state.set_base_rgba8(8, 8, vec![128u8; 8 * 8 * 4], None, 2);
    let rev_before = state.renderer.base_revision();
    state.invalidate_base_revision();
    assert_eq!(state.renderer.base_revision(), rev_before.wrapping_add(1));

    state.add_blank_pixel_layer();
    let pix_id = state.selected_layer_id.clone().unwrap();
    run_frame(&mut state);
    let tid_before = state.thumb_cache.get(&pix_id).map(|(_, t)| t.id());
    assert!(tid_before.is_some());
    state.invalidate_layer_thumb(&pix_id);
    assert!(state.thumb_cache.contains_key(&pix_id));
    run_frame(&mut state);
    assert_eq!(
        state.thumb_cache.get(&pix_id).map(|(_, t)| t.id()),
        tid_before,
        "thumbnail texture handle must be reused via TextureHandle::set"
    );

    state.delete_selected_layer();
    assert!(
        !state.thumb_cache.contains_key(&pix_id),
        "deleted layer thumbnail must be pruned from thumb_cache"
    );

    state.active_tool = ComposeTool::MoveTransform;
    state.modal_open = true;
    let mut key_input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
        events: vec![egui::Event::Key {
            key: Key::B,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
        ..Default::default()
    };
    ctx.run_ui(key_input.clone(), |ui| {
        let _ = state.show(&ctx, ui, None);
    })
    .textures_delta
    .clear();
    assert_eq!(
        state.active_tool,
        ComposeTool::MoveTransform,
        "modal_open must suppress Compose keyboard shortcuts"
    );
    state.modal_open = false;
    key_input.time = Some(1.0);
    ctx.run_ui(key_input, |ui| {
        let _ = state.show(&ctx, ui, None);
    })
    .textures_delta
    .clear();
    assert_eq!(state.active_tool, ComposeTool::PaintBrush);

    state.clear_session_buffers();
    assert!(state.base_rgba8.is_empty());
    assert!(state.thumb_cache.is_empty());
    assert!(state.preview_tex.is_none());
    assert_eq!(state.history.len(), 1);
    assert_eq!(state.history_cursor, 0);
    assert!(state.pending_undo.is_none());
}

#[test]
fn generative_fill_result_creates_layer_and_switches_variants_with_undo() {
    let mut state = ComposeWorkspaceState::new();
    let (w, h) = (8u32, 8u32);
    let base = vec![128u8; (w * h * 4) as usize];
    state.set_base_rgba8(w, h, base, None, 1);

    let v0 = vec![20u8; (w * h * 4) as usize];
    let v1 = vec![220u8; (w * h * 4) as usize];
    state.apply_generative_fill_result(
        "alpine lake reflection".to_owned(),
        "blurry".to_owned(),
        "ONNX Realistic Vision V5.1".to_owned(),
        20,
        7.5,
        w,
        h,
        vec![(42, v0), (43, v1)],
    );

    let idx = state.selected_layer_index().expect("new layer selected");
    assert!(state.doc.layers[idx].name.starts_with("Gen Fill:"));
    let gf = state.doc.layers[idx]
        .generative_fill
        .as_ref()
        .expect("generative_fill metadata present");
    assert_eq!(gf.active_variant, 0);
    assert_eq!(gf.variants.len(), 2);

    state.commit_pending_undo();
    assert!(state.doc.layers[idx].select_generative_fill_variant(1));
    state.push_history_entry("Switch Generative Fill Variant");
    assert_eq!(
        state.doc.layers[idx]
            .generative_fill
            .as_ref()
            .unwrap()
            .active_variant,
        1
    );

    assert!(state.undo());
    let idx_after_undo = state.selected_layer_index().unwrap();
    assert_eq!(
        state.doc.layers[idx_after_undo]
            .generative_fill
            .as_ref()
            .unwrap()
            .active_variant,
        0
    );
}

#[test]
fn deleting_last_layer_on_persisted_compose_doc_triggers_autosave_and_does_not_resurrect() {
    let dir = std::env::temp_dir().join(format!(
        "rawr_compose_default_autosave_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let photo_a = dir.join("A.ARW");
    let photo_b = dir.join("B.ARW");
    std::fs::write(&photo_a, b"raw-a").unwrap();
    std::fs::write(&photo_b, b"raw-b").unwrap();

    let (w, h) = (8u32, 8u32);
    let base = vec![128u8; (w * h * 4) as usize];
    let mut state = ComposeWorkspaceState::new();
    state.set_base_rgba8(w, h, base.clone(), Some(photo_a.clone()), 1);

    // Add a layer and persist `.rawrcomp`.
    state.add_adjustment_layer(ComposeAdjustment::BrightnessContrast {
        brightness: 15.0,
        contrast: 10.0,
    });
    assert!(state.needs_autosave());
    let sidecar_a = ComposeDocument::sidecar_path_for(&photo_a);
    state.doc.save_to_path(&sidecar_a).unwrap();
    state.mark_saved();
    assert!(!state.needs_autosave());

    // Delete the added layer, returning to default state.
    state.delete_selected_layer();
    assert!(!state.doc.has_non_default_edits());
    assert!(
        state.needs_autosave(),
        "returning a previously saved .rawrcomp back to default must still autosave"
    );
    state.doc.save_to_path(&sidecar_a).unwrap();
    state.mark_saved();

    // Switch away and back; the deleted layer must stay gone.
    state.set_base_rgba8(w, h, base.clone(), Some(photo_b), 2);
    state.set_base_rgba8(w, h, base, Some(photo_a), 3);
    assert_eq!(state.doc.layers.len(), 1);
    assert!(!state.doc.has_non_default_edits());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn malformed_rawrcomp_reports_load_error_and_blocks_autosave_overwrite() {
    let dir = std::env::temp_dir().join(format!(
        "rawr_compose_corrupt_preserve_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let photo = dir.join("CORRUPT.ARW");
    std::fs::write(&photo, b"raw").unwrap();
    let sidecar = ComposeDocument::sidecar_path_for(&photo);
    let bad_bytes = b"{ broken rawrcomp json !!!";
    std::fs::write(&sidecar, bad_bytes).unwrap();

    let mut state = ComposeWorkspaceState::new();
    state.set_base_rgba8(8, 8, vec![128u8; 8 * 8 * 4], Some(photo), 1);

    assert!(state.sidecar_load_error.is_some());
    state.add_adjustment_layer(ComposeAdjustment::Vibrance {
        vibrance: 10.0,
        saturation: 0.0,
    });
    assert!(
        !state.needs_autosave(),
        "autosave must remain paused after malformed .rawrcomp load to protect original bytes"
    );
    assert_eq!(std::fs::read(&sidecar).unwrap(), bad_bytes);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn studio_tapped_tool_sticks_but_held_tool_returns() {
    let ctx = egui::Context::default();
    let mut state = ComposeWorkspaceState::new();
    let mut frame = |time, key, pressed| {
        let key_event = egui::Event::Key {
            key,
            physical_key: None,
            pressed,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        };
        ctx.run_ui(
            egui::RawInput {
                time: Some(time),
                events: vec![key_event],
                ..Default::default()
            },
            |ui| {
                state.handle_keyboard_shortcuts(ui.ctx());
            },
        )
        .textures_delta
        .clear();
        state.active_tool
    };
    assert_eq!(frame(1., egui::Key::B, true), ComposeTool::PaintBrush);
    assert_eq!(frame(1.09, egui::Key::B, false), ComposeTool::PaintBrush);
    assert_eq!(frame(2., egui::Key::V, true), ComposeTool::MoveTransform);
    assert_eq!(frame(2.6, egui::Key::V, false), ComposeTool::PaintBrush);
}
