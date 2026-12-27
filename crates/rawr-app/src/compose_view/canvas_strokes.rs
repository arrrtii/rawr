use super::layer_ops::make_layer;
use super::raster_ops::{
    dab_segment_r8, dab_segment_rgba8, f32_to_u8, paint_gradient_r8, selection_in_layer_space,
};
use super::{ComposeWorkspaceState, DodgeBurnMode};
use crate::i18n::tr;
use rawr_core::{
    ComposeLayerKind, ComposeLayerMask, LayerTransform, LiquifyMesh, RetouchStroke,
    RetouchStrokeKind,
};
use rawr_gpu::{SelectionState, flood_fill_rgba8};
use std::sync::Arc;

impl ComposeWorkspaceState {
    pub(super) fn apply_liquify_segment(&mut self, from_uv: [f32; 2], to_uv: [f32; 2]) {
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if self.doc.layers[idx].locked {
            self.status_note = Some(tr("Selected layer is locked").to_owned());
            return;
        }

        let xform = self.doc.layers[idx].transform;
        let is_base = matches!(self.doc.layers[idx].kind, ComposeLayerKind::SmartRawBase);
        let can_liquify = is_base
            || matches!(
                self.doc.layers[idx].kind,
                ComposeLayerKind::PixelLayer { .. } | ComposeLayerKind::ImageFile { .. }
            );
        if !can_liquify {
            self.status_note =
                Some(tr("Liquify works on RAW Base, Pixel, or Image layers").to_owned());
            return;
        }

        let local_from = xform.inverse_map_uv(from_uv);
        let local_to = xform.inverse_map_uv(to_uv);
        let avg_scale = ((xform.scale[0].abs() + xform.scale[1].abs()) * 0.5).max(0.05);
        let local_radius = (self.liquify_radius_uv / avg_scale).clamp(0.005, 0.5);

        let mapped_sel = self.selection.as_ref().map(|sel| {
            if xform.is_identity() {
                sel.clone()
            } else {
                selection_in_layer_space(sel, &xform, sel.width.min(256), sel.height.min(256))
            }
        });
        let sel_arg = mapped_sel
            .as_ref()
            .map(|s| (s.alpha_r8.as_slice(), s.width, s.height));

        if is_base {
            self.doc.liquify.apply_stroke_with_selection(
                self.liquify_tool,
                local_from,
                local_to,
                local_radius,
                self.liquify_strength,
                sel_arg,
            );
        } else {
            let mesh = self.doc.layers[idx]
                .liquify
                .get_or_insert_with(LiquifyMesh::default);
            mesh.apply_stroke_with_selection(
                self.liquify_tool,
                local_from,
                local_to,
                local_radius,
                self.liquify_strength,
                sel_arg,
            );
        }
        self.mark_doc_dirty();
    }

    pub(super) fn current_dodge_burn_kind(&self) -> RetouchStrokeKind {
        match self.dodge_mode {
            DodgeBurnMode::Dodge => RetouchStrokeKind::Dodge {
                range: self.dodge_range,
                exposure: self.dodge_exposure,
            },
            DodgeBurnMode::Burn => RetouchStrokeKind::Burn {
                range: self.dodge_range,
                exposure: self.dodge_exposure,
            },
            DodgeBurnMode::SpongeSat => RetouchStrokeKind::Sponge {
                saturate: true,
                flow: self.dodge_exposure,
            },
            DodgeBurnMode::SpongeDesat => RetouchStrokeKind::Sponge {
                saturate: false,
                flow: self.dodge_exposure,
            },
            DodgeBurnMode::Blur => RetouchStrokeKind::BlurBrush {
                strength: self.dodge_exposure,
            },
            DodgeBurnMode::Sharpen => RetouchStrokeKind::SharpenBrush {
                strength: self.dodge_exposure,
            },
            DodgeBurnMode::Smudge => RetouchStrokeKind::SmudgeBrush {
                strength: self.dodge_exposure,
            },
        }
    }

    /// Returns `true` if the selected layer is an unlocked raster layer (`SmartRawBase`,
    /// `PixelLayer`, or `ImageFile`) capable of accepting `RetouchStroke` edits. Otherwise sets
    /// an informative `status_note` and returns `false` without mutating document state or Undo.
    pub(super) fn can_retouch_selected_layer(&mut self) -> bool {
        let Some(idx) = self.selected_layer_index() else {
            return false;
        };
        if self.doc.layers[idx].locked {
            self.status_note = Some(tr("Selected layer is locked").to_owned());
            return false;
        }
        if matches!(
            self.doc.layers[idx].kind,
            ComposeLayerKind::SmartRawBase
                | ComposeLayerKind::PixelLayer { .. }
                | ComposeLayerKind::ImageFile { .. }
        ) {
            true
        } else {
            self.status_note = Some(
                tr("Retouch requires RAW Base, Pixel, or Image layer (or Rasterize)").to_owned(),
            );
            false
        }
    }

    pub(super) fn begin_or_apply_retouch_stroke(
        &mut self,
        kind: RetouchStrokeKind,
        start_uv: [f32; 2],
    ) {
        if !self.can_retouch_selected_layer() {
            self.active_stroke_id = None;
            if self
                .pending_undo
                .as_ref()
                .is_some_and(|(_, pre)| *pre == self.doc)
            {
                self.pending_undo = None;
            }
            return;
        }
        self.begin_retouch_stroke(kind, start_uv);
    }

    pub(super) fn extend_or_apply_retouch_stroke(&mut self, uv: [f32; 2]) {
        self.extend_retouch_stroke(uv);
    }

    fn begin_retouch_stroke(&mut self, kind: RetouchStrokeKind, start_uv: [f32; 2]) {
        let id = self.alloc_stroke_id();
        self.doc.retouch_strokes.push(RetouchStroke {
            id,
            kind,
            points_uv: vec![start_uv],
            radius_uv: self.brush_radius_uv,
            hardness: self.brush_hardness,
            target_layer_id: self.selected_layer_id.clone(),
            sample_all_layers: self.sample_all_layers,
            selection_mask: self.selection.as_ref().map(|s| s.to_layer_mask()),
        });
        self.active_stroke_id = Some(id);
        self.mark_doc_dirty();
    }

    fn extend_retouch_stroke(&mut self, uv: [f32; 2]) {
        let Some(active_id) = self.active_stroke_id else {
            return;
        };
        if let Some(stroke) = self
            .doc
            .retouch_strokes
            .iter_mut()
            .rev()
            .find(|s| s.id == active_id)
        {
            let should_push = stroke.points_uv.last().is_none_or(|last| {
                let dx = last[0] - uv[0];
                let dy = last[1] - uv[1];
                dx * dx + dy * dy > 0.00001
            });
            if should_push {
                stroke.points_uv.push(uv);
                self.mark_doc_dirty();
            }
        }
    }

    pub(super) fn apply_gradient_vector(&mut self, a: [f32; 2], b: [f32; 2]) {
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        if dx * dx + dy * dy < 1e-6 {
            self.pending_undo = None;
            return;
        }

        // Mode 1: Quick Mask -> draw gradient directly onto active selection_raw
        if self.quick_mask_mode {
            let (bw, bh) = self.base_dims();
            let raw = self
                .selection_raw
                .get_or_insert_with(|| SelectionState::empty(bw, bh));
            paint_gradient_r8(
                &mut raw.alpha_r8,
                raw.width,
                raw.height,
                a,
                b,
                self.gradient_radial,
                None,
            );
            self.recompute_refined_selection();
            self.status_note = Some(tr("Painted Quick Mask gradient").to_owned());
            return;
        }

        // Mode 2: Edit Layer Mask -> draw gradient directly onto layer mask
        if self.edit_mask_mode
            && let Some(idx) = self.selected_layer_index()
            && !self.doc.layers[idx].locked
        {
            if self.doc.layers[idx].mask.is_none() {
                let (mw, mh) = self.default_mask_dims();
                self.doc.layers[idx].mask = Some(ComposeLayerMask::solid(mw, mh, 255));
            }
            let sel = self.selection.as_ref();
            if let Some(mask) = &mut self.doc.layers[idx].mask {
                let (mw, mh) = (mask.width, mask.height);
                paint_gradient_r8(mask.alpha_mut(), mw, mh, a, b, self.gradient_radial, sel);
            }
            self.commit_pending_undo();
            self.status_note = Some(tr("Applied gradient to layer mask").to_owned());
            return;
        }

        // Mode 3: If selected layer is already GradientFill, commit the live update
        if let Some(idx) = self.selected_layer_index()
            && !self.doc.layers[idx].locked
            && matches!(
                self.doc.layers[idx].kind,
                ComposeLayerKind::GradientFill { .. }
            )
        {
            self.commit_pending_undo();
            self.status_note = Some(tr("Updated Gradient Fill layer").to_owned());
            return;
        }

        // Mode 4: Create a new GradientFill layer with the dragged start/end vector
        self.pending_undo = None;
        self.commit_pending_undo();
        let id = self.alloc_layer_id("grad");
        let end_rgba = if self.gradient_to_transparent {
            [self.fg_color[0], self.fg_color[1], self.fg_color[2], 0.0]
        } else {
            self.bg_color
        };
        let layer = make_layer(
            id.clone(),
            tr("Gradient Fill").to_owned(),
            ComposeLayerKind::GradientFill {
                start_rgba: self.fg_color,
                end_rgba,
                start_uv: a,
                end_uv: b,
                radial: self.gradient_radial,
            },
        );
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr("Add Gradient Fill"));
    }

    pub(super) fn apply_paint_bucket(&mut self, uv: [f32; 2]) {
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if self.doc.layers[idx].locked {
            self.status_note = Some(tr("Selected layer is locked").to_owned());
            return;
        }
        let xform = self.doc.layers[idx].transform;
        let fill_px = [
            f32_to_u8(self.fg_color[0]),
            f32_to_u8(self.fg_color[1]),
            f32_to_u8(self.fg_color[2]),
            f32_to_u8(self.fg_color[3]),
        ];
        let tol = self.bucket_tolerance;
        let contig = self.bucket_contiguous;
        let sel_opt = self.selection.clone();

        if matches!(
            self.doc.layers[idx].kind,
            ComposeLayerKind::PixelLayer { .. }
        ) {
            self.commit_pending_undo();
            let layer_id = self.doc.layers[idx].id.clone();
            if let ComposeLayerKind::PixelLayer {
                width,
                height,
                rgba8,
            } = &mut self.doc.layers[idx].kind
            {
                let local_uv = xform.inverse_map_uv(uv);
                let layer_sel = sel_opt.as_ref().map(|s| {
                    if xform.is_identity() {
                        s.clone()
                    } else {
                        selection_in_layer_space(s, &xform, *width, *height)
                    }
                });
                flood_fill_rgba8(
                    Arc::make_mut(rgba8).as_mut_slice(),
                    *width,
                    *height,
                    local_uv,
                    fill_px,
                    tol,
                    contig,
                    layer_sel.as_ref(),
                );
            }
            self.invalidate_layer_thumb(&layer_id);
            self.push_history_entry(tr("Paint Bucket Fill"));
            self.status_note = Some(tr("Applied Paint Bucket flood fill").to_owned());
        } else {
            self.status_note = Some(
                tr("Paint Bucket requires a Pixel Layer (add Pixel Layer or Rasterize)").to_owned(),
            );
        }
    }

    pub(super) fn apply_paint_or_erase_segment(
        &mut self,
        from_uv: [f32; 2],
        to_uv: [f32; 2],
        is_eraser: bool,
    ) {
        // Mode 0: Quick Mask mode paints/erases directly onto selection_raw
        if self.quick_mask_mode {
            let (bw, bh) = self.base_dims();
            let raw = self
                .selection_raw
                .get_or_insert_with(|| SelectionState::empty(bw, bh));
            let target_val = if is_eraser { 0.0 } else { 1.0 };
            dab_segment_r8(
                &mut raw.alpha_r8,
                raw.width,
                raw.height,
                from_uv,
                to_uv,
                self.brush_radius_uv,
                self.brush_hardness,
                self.brush_opacity,
                target_val,
                &LayerTransform::default(),
                None,
            );
            self.recompute_refined_selection();
            return;
        }

        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if self.doc.layers[idx].locked {
            self.status_note = Some(tr("Selected layer is locked").to_owned());
            return;
        }

        // Mode A: Paint or erase directly on the selected layer's ComposeLayerMask
        if self.edit_mask_mode {
            if self.doc.layers[idx].mask.is_none() {
                let (mw, mh) = self.default_mask_dims();
                self.doc.layers[idx].mask = Some(ComposeLayerMask::solid(mw, mh, 255));
            }
            let target_alpha = if is_eraser || !self.mask_paint_white {
                0.0
            } else {
                1.0
            };
            let mask_xform = if self.doc.layers[idx].mask_linked {
                self.doc.layers[idx].transform
            } else {
                LayerTransform::default()
            };
            let local_from = mask_xform.inverse_map_uv(from_uv);
            let local_to = mask_xform.inverse_map_uv(to_uv);
            let avg_scale =
                ((mask_xform.scale[0].abs() + mask_xform.scale[1].abs()) * 0.5).max(0.05);
            let radius = self.brush_radius_uv / avg_scale;
            let hardness = self.brush_hardness;
            let opacity = self.brush_opacity;
            let sel = self.selection.as_ref();
            if let Some(mask) = &mut self.doc.layers[idx].mask {
                let (mw, mh) = (mask.width, mask.height);
                dab_segment_r8(
                    mask.alpha_mut(),
                    mw,
                    mh,
                    local_from,
                    local_to,
                    radius,
                    hardness,
                    opacity,
                    target_alpha,
                    &mask_xform,
                    sel,
                );
                self.mark_doc_dirty();
            }
            return;
        }

        // Mode B: Paint or erase directly on a PixelLayer RGBA8 buffer (mapping local UV -> canvas UV for selection!)
        let layer_id = self.doc.layers[idx].id.clone();
        let xform = self.doc.layers[idx].transform;
        if let ComposeLayerKind::PixelLayer {
            width,
            height,
            rgba8,
        } = &mut self.doc.layers[idx].kind
        {
            let local_from = xform.inverse_map_uv(from_uv);
            let local_to = xform.inverse_map_uv(to_uv);
            let avg_scale = ((xform.scale[0].abs() + xform.scale[1].abs()) * 0.5).max(0.05);
            let local_radius = self.brush_radius_uv / avg_scale;
            let sel = self.selection.as_ref();
            dab_segment_rgba8(
                Arc::make_mut(rgba8).as_mut_slice(),
                *width,
                *height,
                local_from,
                local_to,
                local_radius,
                self.brush_hardness,
                self.brush_opacity,
                self.fg_color,
                is_eraser,
                &xform,
                sel,
            );
            self.invalidate_layer_thumb(&layer_id);
            self.mark_doc_dirty();
            return;
        }

        // Mode C: Non-destructive RetouchStroke on SmartRawBase / ImageFile layers only
        if !matches!(
            self.doc.layers[idx].kind,
            ComposeLayerKind::SmartRawBase | ComposeLayerKind::ImageFile { .. }
        ) {
            self.active_stroke_id = None;
            if self
                .pending_undo
                .as_ref()
                .is_some_and(|(_, pre)| *pre == self.doc)
            {
                self.pending_undo = None;
            }
            self.status_note = Some(
                tr("Retouch requires RAW Base, Pixel, or Image layer (or Rasterize)").to_owned(),
            );
            return;
        }
        if self.active_stroke_id.is_none() {
            let kind = if is_eraser {
                RetouchStrokeKind::Erase {
                    opacity: self.brush_opacity,
                }
            } else {
                RetouchStrokeKind::Paint {
                    color_rgba: self.fg_color,
                    opacity: self.brush_opacity,
                }
            };
            self.begin_retouch_stroke(kind, from_uv);
        }
        self.extend_retouch_stroke(to_uv);
    }
}
