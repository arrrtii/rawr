use super::raster_ops::{f32_to_u8, sample_rgba8_nearest};
use super::{ComposeTool, ComposeWorkspaceState};
use crate::i18n::tr;
use egui::Rect;
use rawr_core::{
    BezierAnchor, ComposeLayerKind, LayerTransform, RetouchStroke, RetouchStrokeKind,
    VectorShapeKind,
};
use rawr_gpu::SelectionState;

impl ComposeWorkspaceState {
    pub(super) fn handle_canvas_tool_interaction(
        &mut self,
        ctx: &egui::Context,
        response: &egui::Response,
        img_rect: Rect,
        gpu: Option<(&rawr_gpu::wgpu::Device, &rawr_gpu::wgpu::Queue)>,
    ) {
        let alt_down = ctx.input(|i| i.modifiers.alt);
        let shift_down = ctx.input(|i| i.modifiers.shift);
        let primary_clicked = response.clicked_by(egui::PointerButton::Primary);
        let double_clicked = response.double_clicked_by(egui::PointerButton::Primary);
        let drag_started = response.drag_started_by(egui::PointerButton::Primary);
        let dragged = response.dragged_by(egui::PointerButton::Primary);
        let drag_stopped = response.drag_stopped_by(egui::PointerButton::Primary);
        let pointer_pos = response.interact_pointer_pos();
        let pointer_uv_disp = pointer_pos.map(|p| Self::screen_to_uv(p, img_rect));
        let pointer_uv = pointer_pos.map(|p| self.pointer_screen_to_base_uv(p, img_rect));
        let pointer_uv_raw =
            pointer_pos.map(|p| self.pointer_screen_to_base_uv_unclamped(p, img_rect));

        match self.active_tool {
            ComposeTool::MoveTransform => {
                self.handle_move_transform_interaction(
                    pointer_pos,
                    pointer_uv_raw,
                    img_rect,
                    drag_started,
                    dragged,
                    drag_stopped,
                    shift_down,
                    alt_down,
                );
            }

            ComposeTool::Marquee => {
                if drag_started && let Some(uv) = pointer_uv {
                    self.marquee_drag_start_uv = Some(uv);
                    self.marquee_drag_current_uv = Some(uv);
                }
                if dragged && let Some(uv) = pointer_uv {
                    self.marquee_drag_current_uv = Some(uv);
                }
                if drag_stopped
                    && let (Some(a), Some(b)) = (
                        self.marquee_drag_start_uv.take(),
                        self.marquee_drag_current_uv.take(),
                    )
                {
                    let (bw, bh) = self.base_dims();
                    let rect_uv = compute_marquee_rect_uv(a, b, shift_down, alt_down, (bw, bh));
                    let cand = if self.marquee_ellipse {
                        SelectionState::from_ellipse_marquee(bw, bh, rect_uv, 0.0)
                    } else {
                        SelectionState::from_rect_marquee(bw, bh, rect_uv, 0.0)
                    };
                    self.apply_selection_candidate(cand);
                    self.status_note = Some(if self.marquee_ellipse {
                        tr("Elliptical Marquee selection updated").to_owned()
                    } else {
                        tr("Rectangular Marquee selection updated").to_owned()
                    });
                }
            }

            ComposeTool::LassoSelect => {
                if drag_started && let Some(uv) = pointer_uv {
                    self.active_lasso.clear();
                    self.active_lasso.push(uv);
                }
                if dragged && let Some(uv) = pointer_uv {
                    let push = self.active_lasso.last().is_none_or(|last| {
                        let dx = last[0] - uv[0];
                        let dy = last[1] - uv[1];
                        dx * dx + dy * dy > 0.00004
                    });
                    if push {
                        self.active_lasso.push(uv);
                    }
                }
                if drag_stopped && self.active_lasso.len() >= 3 {
                    let (bw, bh) = self.base_dims();
                    let candidate = SelectionState::from_lasso(bw, bh, &self.active_lasso);
                    self.active_lasso.clear();
                    self.apply_selection_candidate(candidate);
                    self.status_note = Some(tr("Lasso selection updated").to_owned());
                } else if drag_stopped {
                    self.active_lasso.clear();
                }
            }

            ComposeTool::PolyLasso => {
                if double_clicked && self.active_poly_lasso.len() >= 3 {
                    let (bw, bh) = self.base_dims();
                    let poly = std::mem::take(&mut self.active_poly_lasso);
                    let cand = SelectionState::from_lasso(bw, bh, &poly);
                    self.apply_selection_candidate(cand);
                    self.status_note = Some(tr("Polygonal Lasso selection updated").to_owned());
                } else if primary_clicked && let (Some(pos), Some(uv)) = (pointer_pos, pointer_uv) {
                    let close_on_first = self.active_poly_lasso.len() >= 3
                        && self
                            .base_uv_to_screen(self.active_poly_lasso[0], img_rect)
                            .distance(pos)
                            <= 10.0;
                    if close_on_first {
                        let (bw, bh) = self.base_dims();
                        let poly = std::mem::take(&mut self.active_poly_lasso);
                        let cand = SelectionState::from_lasso(bw, bh, &poly);
                        self.apply_selection_candidate(cand);
                        self.status_note = Some(tr("Polygonal Lasso selection updated").to_owned());
                    } else {
                        self.active_poly_lasso.push(uv);
                    }
                }
            }

            ComposeTool::MagicWand => {
                if primary_clicked && let Some(uv) = pointer_uv {
                    let (bw, bh, src) = self.uncropped_sample_rgba8(gpu);
                    if self.color_range_mode {
                        if let Some(rgba) = sample_rgba8_nearest(&src, bw, bh, uv) {
                            let rgb = [f32_to_u8(rgba[0]), f32_to_u8(rgba[1]), f32_to_u8(rgba[2])];
                            self.apply_color_range_from_rgb(rgb);
                        }
                    } else {
                        let candidate = SelectionState::from_magic_wand(
                            &src,
                            bw,
                            bh,
                            uv,
                            self.wand_tolerance,
                            self.wand_contiguous,
                        );
                        self.apply_selection_candidate(candidate);
                        self.status_note = Some(tr("Magic Wand selection updated").to_owned());
                    }
                }
            }

            ComposeTool::Crop => {
                self.handle_crop_interaction(
                    pointer_pos,
                    pointer_uv,
                    img_rect,
                    drag_started,
                    dragged,
                    drag_stopped,
                );
            }

            ComposeTool::Liquify => {
                if (drag_started || primary_clicked)
                    && let Some(uv) = pointer_uv
                {
                    let pre_doc = self.doc.clone();
                    self.stage_pending_undo(tr("Liquify Warp"), Some(pre_doc));
                    self.active_stroke_prev_uv = Some(uv);
                    if primary_clicked {
                        self.apply_liquify_segment(uv, uv);
                        self.commit_pending_undo();
                    }
                }
                if dragged && let Some(uv) = pointer_uv {
                    let prev = self.active_stroke_prev_uv.unwrap_or(uv);
                    self.apply_liquify_segment(prev, uv);
                    self.active_stroke_prev_uv = Some(uv);
                }
                if drag_stopped {
                    self.active_stroke_prev_uv = None;
                    self.commit_pending_undo();
                }
            }

            ComposeTool::PaintBrush | ComposeTool::Eraser => {
                let is_eraser = self.active_tool == ComposeTool::Eraser;
                let lbl = if self.quick_mask_mode {
                    tr("Quick Mask Paint")
                } else if self.edit_mask_mode {
                    tr("Mask Brush")
                } else if is_eraser {
                    tr("Eraser Stroke")
                } else {
                    tr("Paint Stroke")
                };
                if (drag_started || primary_clicked)
                    && let Some(uv) = pointer_uv
                {
                    if !self.quick_mask_mode {
                        let pre_doc = self.doc.clone();
                        self.stage_pending_undo(lbl, Some(pre_doc));
                    }
                    self.active_stroke_prev_uv = Some(uv);
                    self.active_stroke_id = None;
                    self.apply_paint_or_erase_segment(uv, uv, is_eraser);
                    if primary_clicked && !self.quick_mask_mode {
                        self.commit_pending_undo();
                    }
                }
                if dragged && let Some(uv) = pointer_uv {
                    let prev = self.active_stroke_prev_uv.unwrap_or(uv);
                    self.apply_paint_or_erase_segment(prev, uv, is_eraser);
                    self.active_stroke_prev_uv = Some(uv);
                }
                if drag_stopped {
                    self.active_stroke_prev_uv = None;
                    self.active_stroke_id = None;
                    if !self.quick_mask_mode {
                        self.commit_pending_undo();
                    }
                }
            }

            ComposeTool::Gradient => {
                if drag_started && let Some(uv) = pointer_uv {
                    self.gradient_drag_start_uv = Some(uv);
                    self.gradient_drag_current_uv = Some(uv);
                    if !self.quick_mask_mode {
                        let pre_doc = self.doc.clone();
                        self.stage_pending_undo(tr("Gradient"), Some(pre_doc));
                    }
                }
                if dragged && let (Some(a), Some(b)) = (self.gradient_drag_start_uv, pointer_uv) {
                    self.gradient_drag_current_uv = Some(b);
                    // Live update when editing an existing GradientFill layer
                    if !self.quick_mask_mode
                        && !self.edit_mask_mode
                        && let Some(idx) = self.selected_layer_index()
                        && !self.doc.layers[idx].locked
                        && let ComposeLayerKind::GradientFill {
                            start_rgba,
                            end_rgba,
                            start_uv,
                            end_uv,
                            radial,
                        } = &mut self.doc.layers[idx].kind
                    {
                        *start_uv = a;
                        *end_uv = b;
                        *start_rgba = self.fg_color;
                        *end_rgba = if self.gradient_to_transparent {
                            [self.fg_color[0], self.fg_color[1], self.fg_color[2], 0.0]
                        } else {
                            self.bg_color
                        };
                        *radial = self.gradient_radial;
                        self.mark_doc_dirty();
                    }
                }
                if drag_stopped
                    && let (Some(a), Some(b)) = (
                        self.gradient_drag_start_uv.take(),
                        self.gradient_drag_current_uv.take(),
                    )
                {
                    self.apply_gradient_vector(a, b);
                }
            }

            ComposeTool::PaintBucket => {
                if primary_clicked && let Some(uv) = pointer_uv {
                    self.apply_paint_bucket(uv);
                }
            }

            ComposeTool::CloneStamp | ComposeTool::HealBrush => {
                let is_heal = self.active_tool == ComposeTool::HealBrush;
                if alt_down
                    && (primary_clicked || drag_started)
                    && let Some(uv) = pointer_uv
                {
                    self.clone_source_uv = Some(uv);
                    self.status_note = Some(tr_format!(
                        "Sample source set at ({0}%, {1}%)",
                        format_args!("{:.0}", uv[0] * 100.0),
                        format_args!("{:.0}", uv[1] * 100.0)
                    ));
                    return;
                }
                if (drag_started || primary_clicked)
                    && let Some(uv) = pointer_uv
                {
                    let Some(src_uv) = self.clone_source_uv else {
                        self.status_note =
                            Some(tr("Alt-click on canvas to set sample source").to_owned());
                        return;
                    };
                    let pre_doc = self.doc.clone();
                    let lbl = if is_heal {
                        tr("Heal Brush")
                    } else {
                        tr("Clone Stamp")
                    };
                    self.stage_pending_undo(lbl, Some(pre_doc));
                    self.active_stroke_prev_uv = Some(uv);
                    let kind = if is_heal {
                        RetouchStrokeKind::HealBrush {
                            source_uv: src_uv,
                            opacity: self.brush_opacity,
                        }
                    } else {
                        RetouchStrokeKind::CloneStamp {
                            source_uv: src_uv,
                            opacity: self.brush_opacity,
                        }
                    };
                    self.begin_or_apply_retouch_stroke(kind, uv);
                    if primary_clicked {
                        self.commit_pending_undo();
                    }
                }
                if dragged && let Some(uv) = pointer_uv {
                    self.extend_or_apply_retouch_stroke(uv);
                    self.active_stroke_prev_uv = Some(uv);
                }
                if drag_stopped {
                    self.active_stroke_id = None;
                    self.active_stroke_prev_uv = None;
                    self.commit_pending_undo();
                }
            }

            ComposeTool::DodgeBurn => {
                if (drag_started || primary_clicked)
                    && let Some(uv) = pointer_uv
                {
                    let pre_doc = self.doc.clone();
                    self.stage_pending_undo(tr(self.dodge_mode.label()), Some(pre_doc));
                    self.active_stroke_prev_uv = Some(uv);
                    let kind = self.current_dodge_burn_kind();
                    self.begin_or_apply_retouch_stroke(kind, uv);
                    if primary_clicked {
                        self.commit_pending_undo();
                    }
                }
                if dragged && let Some(uv) = pointer_uv {
                    self.extend_or_apply_retouch_stroke(uv);
                    self.active_stroke_prev_uv = Some(uv);
                }
                if drag_stopped {
                    self.active_stroke_id = None;
                    self.active_stroke_prev_uv = None;
                    self.commit_pending_undo();
                }
            }

            ComposeTool::PatchMove => {
                if response.secondary_clicked() {
                    self.patch_lasso_uv.clear();
                    self.patch_drag_start_uv = None;
                    self.patch_drag_current_uv = None;
                    return;
                }
                if self.patch_lasso_uv.len() < 3 {
                    if drag_started && let Some(uv) = pointer_uv {
                        self.patch_lasso_uv.clear();
                        self.patch_lasso_uv.push(uv);
                    }
                    if dragged && let Some(uv) = pointer_uv {
                        let push = self.patch_lasso_uv.last().is_none_or(|last| {
                            let dx = last[0] - uv[0];
                            let dy = last[1] - uv[1];
                            dx * dx + dy * dy > 0.00005
                        });
                        if push {
                            self.patch_lasso_uv.push(uv);
                        }
                    }
                    if drag_stopped && self.patch_lasso_uv.len() < 3 {
                        self.patch_lasso_uv.clear();
                    }
                } else {
                    if drag_started && let Some(uv) = pointer_uv {
                        self.patch_drag_start_uv = Some(uv);
                        self.patch_drag_current_uv = Some(uv);
                    }
                    if dragged && let Some(uv) = pointer_uv {
                        self.patch_drag_current_uv = Some(uv);
                    }
                    if drag_stopped
                        && let (Some(start), Some(end)) = (
                            self.patch_drag_start_uv.take(),
                            self.patch_drag_current_uv.take(),
                        )
                    {
                        let offset = [end[0] - start[0], end[1] - start[1]];
                        if offset[0].abs() + offset[1].abs() > 0.005 {
                            if !self.can_retouch_selected_layer() {
                                self.patch_lasso_uv.clear();
                                return;
                            }
                            self.commit_pending_undo();
                            let id = self.alloc_stroke_id();
                            let lasso = std::mem::take(&mut self.patch_lasso_uv);
                            let stroke = RetouchStroke {
                                id,
                                kind: RetouchStrokeKind::PatchTransfer {
                                    lasso_uv: lasso,
                                    target_offset_uv: offset,
                                    move_mode: self.patch_move_mode,
                                },
                                points_uv: Vec::new(),
                                radius_uv: self.brush_radius_uv,
                                hardness: self.brush_hardness,
                                target_layer_id: self.selected_layer_id.clone(),
                                sample_all_layers: self.sample_all_layers,
                                selection_mask: self.selection.as_ref().map(|s| s.to_layer_mask()),
                            };
                            self.doc.retouch_strokes.push(stroke);
                            let label = if self.patch_move_mode {
                                tr("Content-Aware Move")
                            } else {
                                tr("Patch Transfer")
                            };
                            self.push_history_entry(label);
                            self.status_note = Some(tr_format!("Applied {0}", label));
                        }
                    }
                }
            }

            ComposeTool::PenPath => {
                if drag_started && let (Some(pos), Some(uv)) = (pointer_pos, pointer_uv) {
                    let close_on_first = self.active_pen_path.anchors.len() >= 3
                        && !self.active_pen_path.closed
                        && self
                            .base_uv_to_screen(self.active_pen_path.anchors[0].pos_uv, img_rect)
                            .distance(pos)
                            <= 10.0;
                    if close_on_first {
                        self.active_pen_path.closed = true;
                        self.pen_dragging_handle = false;
                        self.status_note = Some(tr("Closed Pen Bezier path").to_owned());
                    } else if !self.active_pen_path.closed {
                        self.active_pen_path.anchors.push(BezierAnchor::corner(uv));
                        self.pen_dragging_handle = true;
                    }
                } else if primary_clicked
                    && !self.pen_dragging_handle
                    && let (Some(pos), Some(uv)) = (pointer_pos, pointer_uv)
                {
                    let close_on_first = self.active_pen_path.anchors.len() >= 3
                        && !self.active_pen_path.closed
                        && self
                            .base_uv_to_screen(self.active_pen_path.anchors[0].pos_uv, img_rect)
                            .distance(pos)
                            <= 10.0;
                    if close_on_first {
                        self.active_pen_path.closed = true;
                        self.status_note = Some(tr("Closed Pen Bezier path").to_owned());
                    } else if !self.active_pen_path.closed {
                        self.active_pen_path.anchors.push(BezierAnchor::corner(uv));
                    }
                }
                if dragged
                    && self.pen_dragging_handle
                    && let Some(uv) = pointer_uv
                    && let Some(last) = self.active_pen_path.anchors.last_mut()
                {
                    last.out_handle_uv = uv;
                    last.in_handle_uv =
                        [2.0 * last.pos_uv[0] - uv[0], 2.0 * last.pos_uv[1] - uv[1]];
                }
                if drag_stopped {
                    self.pen_dragging_handle = false;
                }
            }

            ComposeTool::Text => {
                if primary_clicked && let Some(uv) = pointer_uv {
                    let offset = [uv[0] - 0.5, uv[1] - 0.5];
                    if let Some(idx) = self.selected_layer_index()
                        && matches!(self.doc.layers[idx].kind, ComposeLayerKind::Text(_))
                        && !self.doc.layers[idx].locked
                    {
                        self.commit_pending_undo();
                        self.doc.layers[idx].transform.offset_uv = offset;
                        self.push_history_entry(tr("Move Text Layer"));
                    } else {
                        self.add_text_layer(offset);
                    }
                }
            }

            ComposeTool::Shape => {
                if drag_started && let Some(uv) = pointer_uv {
                    self.shape_drag_start_uv = Some(uv);
                    self.shape_drag_current_uv = Some(uv);
                }
                if dragged && let Some(uv) = pointer_uv {
                    self.shape_drag_current_uv = Some(uv);
                }
                if drag_stopped
                    && let (Some(a), Some(b)) = (
                        self.shape_drag_start_uv.take(),
                        self.shape_drag_current_uv.take(),
                    )
                {
                    if self.shape_kind_idx == 2 {
                        // Exact diagonal Line from A to B with identity transform
                        self.add_shape_layer_with_kind(
                            VectorShapeKind::Line {
                                thickness_px: 4.0,
                                start_uv: a,
                                end_uv: b,
                            },
                            LayerTransform::default(),
                        );
                    } else {
                        let [x0, y0, x1, y1] =
                            compute_marquee_rect_uv(a, b, shift_down, alt_down, self.base_dims());
                        let cx = 0.5 * (x0 + x1);
                        let cy = 0.5 * (y0 + y1);
                        let w_uv = (x1 - x0).abs().max(0.02);
                        let h_uv = (y1 - y0).abs().max(0.02);
                        let xform = LayerTransform {
                            offset_uv: [cx - 0.5, cy - 0.5],
                            scale: [w_uv, h_uv],
                            ..Default::default()
                        };
                        self.add_shape_layer(self.shape_kind_idx, xform);
                    }
                }
            }

            ComposeTool::Eyedropper => {
                if (primary_clicked || dragged)
                    && let (Some(disp_uv), Some(base_uv)) = (pointer_uv_disp, pointer_uv)
                {
                    self.ensure_composited(gpu);
                    let (cw, ch) = self.composite_dims();
                    let sampled = if !self.show_before_raw
                        && self.last_composite_rgba8.len() == (cw as usize * ch as usize * 4)
                    {
                        sample_rgba8_nearest(&self.last_composite_rgba8, cw, ch, disp_uv)
                    } else {
                        sample_rgba8_nearest(
                            &self.base_rgba8,
                            self.base_width,
                            self.base_height,
                            base_uv,
                        )
                    };
                    if let Some(rgba) = sampled {
                        self.fg_color = rgba;
                        self.status_note = Some(tr_format!(
                            "Sampled RGB({0},{1},{2})",
                            f32_to_u8(rgba[0]),
                            f32_to_u8(rgba[1]),
                            f32_to_u8(rgba[2])
                        ));
                    }
                }
            }
        }
    }
}

pub(super) fn compute_marquee_rect_uv(
    a: [f32; 2],
    b: [f32; 2],
    constrain_square: bool,
    from_center: bool,
    dims: (u32, u32),
) -> [f32; 4] {
    let aspect = dims.0.max(1) as f32 / dims.1.max(1) as f32;
    let mut dx = b[0] - a[0];
    let mut dy = b[1] - a[1];
    if constrain_square {
        // Equal pixel width and height: |dx| * w == |dy| * h => |dx| * aspect == |dy|
        let side_h = (dx.abs() * aspect).max(dy.abs());
        dx = (side_h / aspect).copysign(if dx == 0.0 { 1.0 } else { dx });
        dy = side_h.copysign(if dy == 0.0 { 1.0 } else { dy });
    }
    let (x0, y0, x1, y1) = if from_center {
        (a[0] - dx, a[1] - dy, a[0] + dx, a[1] + dy)
    } else {
        (a[0], a[1], a[0] + dx, a[1] + dy)
    };
    [
        x0.min(x1).clamp(0.0, 1.0),
        y0.min(y1).clamp(0.0, 1.0),
        x0.max(x1).clamp(0.0, 1.0),
        y0.max(y1).clamp(0.0, 1.0),
    ]
}
