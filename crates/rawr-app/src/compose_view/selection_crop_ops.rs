use super::raster_ops::{
    clear_rgba8_with_selection, f32_to_u8, fill_rgba8_with_selection, sample_selection_factor,
    selection_in_layer_space,
};
use super::{ComposeTool, ComposeWorkspaceState};
use crate::i18n::tr;
use rawr_core::{ComposeLayerKind, ComposeLayerMask, LayerTransform, VectorShapeKind};
use rawr_gpu::SelectionState;
use std::sync::Arc;

impl ComposeWorkspaceState {
    pub(super) fn fill_selected_pixel_layer(&mut self, color_rgba: [f32; 4], label: &str) {
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if self.doc.layers[idx].locked {
            self.status_note = Some(tr("Selected layer is locked").to_owned());
            return;
        }
        self.commit_pending_undo();
        let layer_id = self.doc.layers[idx].id.clone();
        let xform = self.doc.layers[idx].transform;
        let sel = self.selection.as_ref();
        if let ComposeLayerKind::PixelLayer {
            width,
            height,
            rgba8,
        } = &mut self.doc.layers[idx].kind
        {
            fill_rgba8_with_selection(
                Arc::make_mut(rgba8).as_mut_slice(),
                *width,
                *height,
                &xform,
                color_rgba,
                sel,
            );
            self.invalidate_layer_thumb(&layer_id);
            self.push_history_entry(label);
        }
    }

    pub(super) fn clear_selected_layer_or_selection(&mut self) {
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if self.doc.layers[idx].locked {
            self.status_note = Some(tr("Selected layer is locked").to_owned());
            return;
        }
        let sel_clone = self.selection.clone();
        if self.edit_mask_mode {
            if self.doc.layers[idx].mask.is_some() {
                self.commit_pending_undo();
                let xform = if self.doc.layers[idx].mask_linked {
                    self.doc.layers[idx].transform
                } else {
                    LayerTransform::default()
                };
                if let Some(mask) = &mut self.doc.layers[idx].mask {
                    let mw = mask.width as usize;
                    let mh = mask.height as usize;
                    let alpha = mask.alpha_mut();
                    if let Some(ref sel) = sel_clone {
                        for y in 0..mh {
                            let v = (y as f32 + 0.5) / mh as f32;
                            for x in 0..mw {
                                let u = (x as f32 + 0.5) / mw as f32;
                                let cuv = xform.forward_map_uv([u, v]);
                                let sw = sample_selection_factor(Some(sel), cuv[0], cuv[1]);
                                if sw > 1e-4 {
                                    let p = y * mw + x;
                                    let cur = f32::from(alpha[p]) / 255.0;
                                    alpha[p] = f32_to_u8(cur * (1.0 - sw));
                                }
                            }
                        }
                    } else {
                        alpha.fill(0);
                    }
                }
                self.push_history_entry(tr("Clear Mask"));
            }
            return;
        }

        let layer_id = self.doc.layers[idx].id.clone();
        let xform = self.doc.layers[idx].transform;
        let is_pixel = matches!(
            self.doc.layers[idx].kind,
            ComposeLayerKind::PixelLayer { .. }
        );
        if is_pixel {
            self.commit_pending_undo();
            if let ComposeLayerKind::PixelLayer {
                width,
                height,
                rgba8,
            } = &mut self.doc.layers[idx].kind
            {
                clear_rgba8_with_selection(
                    Arc::make_mut(rgba8).as_mut_slice(),
                    *width,
                    *height,
                    &xform,
                    sel_clone.as_ref(),
                );
            }
            self.invalidate_layer_thumb(&layer_id);
            self.push_history_entry(tr("Clear Pixels"));
        } else if let Some(ref sel) = sel_clone {
            self.commit_pending_undo();
            self.subtract_selection_from_layer_mask(idx, sel);
            self.push_history_entry(tr("Clear Selection via Mask"));
        }
    }

    pub(super) fn subtract_selection_from_layer_mask(&mut self, idx: usize, sel: &SelectionState) {
        if self.doc.layers[idx].mask.is_none() {
            let (mw, mh) = self.default_mask_dims();
            self.doc.layers[idx].mask = Some(ComposeLayerMask::solid(mw, mh, 255));
        }
        let xform = if self.doc.layers[idx].mask_linked {
            self.doc.layers[idx].transform
        } else {
            LayerTransform::default()
        };
        if let Some(mask) = &mut self.doc.layers[idx].mask {
            let mw = mask.width as usize;
            let mh = mask.height as usize;
            let alpha = mask.alpha_mut();
            for y in 0..mh {
                let v = (y as f32 + 0.5) / mh as f32;
                for x in 0..mw {
                    let u = (x as f32 + 0.5) / mw as f32;
                    let cuv = xform.forward_map_uv([u, v]);
                    let sw = sample_selection_factor(Some(sel), cuv[0], cuv[1]);
                    if sw > 1e-4 {
                        let p = y * mw + x;
                        let cur = f32::from(alpha[p]) / 255.0;
                        alpha[p] = f32_to_u8(cur * (1.0 - sw));
                    }
                }
            }
        }
    }

    pub(super) fn decontaminate_selected_layer_edges(&mut self) {
        let Some(sel) = self.selection.clone() else {
            return;
        };
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if self.doc.layers[idx].locked {
            self.status_note = Some(tr("Selected layer is locked").to_owned());
            return;
        }
        let amt = self.selection_decontaminate_amt;
        let xform = self.doc.layers[idx].transform;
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
                let layer_sel = if xform.is_identity() {
                    sel
                } else {
                    selection_in_layer_space(&sel, &xform, *width, *height)
                };
                SelectionState::decontaminate_edges(
                    Arc::make_mut(rgba8).as_mut_slice(),
                    *width,
                    *height,
                    &layer_sel,
                    amt,
                );
            }
            self.invalidate_layer_thumb(&layer_id);
            self.push_history_entry(tr("Decontaminate Edges"));
            self.status_note = Some(tr("Decontaminated fringe colors on Pixel Layer").to_owned());
        } else {
            self.status_note = Some(
                tr("Decontaminate requires a Pixel Layer (use Rasterize or Via Copy)").to_owned(),
            );
        }
    }

    pub(super) fn apply_color_range_from_rgb(&mut self, target_rgb: [u8; 3]) {
        self.color_range_target_rgb = Some(target_rgb);
        let (bw, bh, src) = self.uncropped_sample_rgba8(None);
        let cand =
            SelectionState::from_color_range(&src, bw, bh, target_rgb, self.color_range_fuzziness);
        self.apply_selection_candidate(cand);
        self.status_note = Some(tr_format!(
            "Color Range RGB({0},{1},{2}) fuzz {3}",
            target_rgb[0],
            target_rgb[1],
            target_rgb[2],
            format_args!("{:.2}", self.color_range_fuzziness)
        ));
    }

    pub(super) fn clear_active_liquify_freeze(&mut self) {
        self.commit_pending_undo();
        if let Some(idx) = self.selected_layer_index()
            && !matches!(self.doc.layers[idx].kind, ComposeLayerKind::SmartRawBase)
        {
            if let Some(mesh) = &mut self.doc.layers[idx].liquify {
                mesh.clear_freeze();
            }
        } else {
            self.doc.liquify.clear_freeze();
        }
        self.push_history_entry(tr("Clear Liquify Freeze"));
    }

    pub(super) fn reset_active_liquify(&mut self) {
        self.commit_pending_undo();
        if let Some(idx) = self.selected_layer_index()
            && !matches!(self.doc.layers[idx].kind, ComposeLayerKind::SmartRawBase)
        {
            self.doc.layers[idx].liquify = None;
        } else {
            self.doc.liquify.reset();
        }
        self.push_history_entry(tr("Reset Liquify"));
    }

    pub(super) fn convert_pen_path_to_shape(&mut self) {
        if self.active_pen_path.anchors.len() < 2 {
            return;
        }
        let path = std::mem::take(&mut self.active_pen_path);
        self.add_shape_layer_with_kind(
            VectorShapeKind::CustomPath(path),
            LayerTransform::default(),
        );
        self.status_note = Some(tr("Created Vector Path Shape layer").to_owned());
    }

    pub(super) fn convert_pen_path_to_selection(&mut self) {
        if self.active_pen_path.anchors.len() < 3 {
            return;
        }
        let poly = self.active_pen_path.sample_polyline(12);
        let (bw, bh) = self.base_dims();
        let cand = SelectionState::from_lasso(bw, bh, &poly);
        self.apply_selection_candidate(cand);
        self.status_note = Some(tr("Converted Pen path to selection").to_owned());
    }

    pub(super) fn convert_pen_path_to_mask(&mut self) {
        if self.active_pen_path.anchors.len() < 3 {
            return;
        }
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        let poly = self.active_pen_path.sample_polyline(12);
        let (mw, mh) = self.default_mask_dims();
        let sel = SelectionState::from_lasso(mw, mh, &poly);
        self.commit_pending_undo();
        self.doc.layers[idx].mask = Some(sel.to_layer_mask());
        self.push_history_entry(tr("Pen Path to Mask"));
        self.status_note = Some(tr("Applied Pen path as layer mask").to_owned());
    }

    pub(super) fn apply_crop_draft(&mut self) {
        let [x0, y0, x1, y1] = self.crop_draft_uv;
        let rx0 = x0.min(x1).clamp(0.0, 0.98);
        let ry0 = y0.min(y1).clamp(0.0, 0.98);
        let rx1 = x0.max(x1).clamp(rx0 + 0.02, 1.0);
        let ry1 = y0.max(y1).clamp(ry0 + 0.02, 1.0);
        self.commit_pending_undo();
        if rx0 <= 1e-4 && ry0 <= 1e-4 && rx1 >= 1.0 - 1e-4 && ry1 >= 1.0 - 1e-4 {
            self.doc.canvas.crop_uv = None;
        } else {
            self.doc.canvas.crop_uv = Some([rx0, ry0, rx1, ry1]);
        }
        self.active_tool = ComposeTool::MoveTransform;
        self.quick_mask_dirty = true;
        self.push_history_entry(tr("Apply Canvas Crop"));
        self.status_note = Some(tr("Applied canvas crop").to_owned());
    }

    pub(super) fn reset_crop(&mut self) {
        self.commit_pending_undo();
        self.doc.canvas.crop_uv = None;
        self.doc.canvas.straighten_deg = 0.0;
        self.crop_draft_uv = [0.0, 0.0, 1.0, 1.0];
        self.quick_mask_dirty = true;
        self.push_history_entry(tr("Reset Canvas Crop"));
        self.status_note = Some(tr("Reset canvas crop & straighten").to_owned());
    }

    pub(super) fn crop_target_aspect(&self) -> Option<f32> {
        match self.crop_aspect_idx {
            1 => Some(1.0),
            2 => Some(4.0 / 5.0),
            3 => Some(3.0 / 2.0),
            4 => Some(16.0 / 9.0),
            _ => None,
        }
    }

    pub(super) fn enforce_crop_aspect(&mut self) {
        let Some(target_ar) = self.crop_target_aspect() else {
            return;
        };
        let img_ar = self.base_width.max(1) as f32 / self.base_height.max(1) as f32;
        let [x0, y0, x1, y1] = self.crop_draft_uv;
        let cx = 0.5 * (x0 + x1);
        let cy = 0.5 * (y0 + y1);
        let w = (x1 - x0).abs().max(0.05);
        let h = (y1 - y0).abs().max(0.05);
        let desired_uv_ratio = target_ar / img_ar;
        let (mut nw, mut nh) = if w / h > desired_uv_ratio {
            (h * desired_uv_ratio, h)
        } else {
            (w, w / desired_uv_ratio)
        };
        if nw > 1.0 {
            nh /= nw;
            nw = 1.0;
        }
        if nh > 1.0 {
            nw /= nh;
            nh = 1.0;
        }
        let nx0 = (cx - nw * 0.5).clamp(0.0, 1.0 - nw);
        let ny0 = (cy - nh * 0.5).clamp(0.0, 1.0 - nh);
        self.crop_draft_uv = [nx0, ny0, nx0 + nw, ny0 + nh];
    }
}
