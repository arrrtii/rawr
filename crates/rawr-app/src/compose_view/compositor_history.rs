use super::raster_ops::sample_selection_factor;
use super::{ComposeTool, ComposeWorkspaceState};
use crate::i18n::tr;
use egui::{ColorImage, TextureOptions, Vec2};
use rawr_core::{ComposeDocument, ComposeLayer, ComposeLayerKind};
use rawr_gpu::{SelectionOp, SelectionState};
use std::time::Instant;

const MAX_HISTORY_ENTRIES: usize = 40;

impl ComposeWorkspaceState {
    /// Reverts the last document edit, returning `true` if a snapshot was restored.
    pub fn undo(&mut self) -> bool {
        self.commit_pending_undo();
        if self.history_cursor == 0 || self.history.is_empty() {
            return false;
        }
        let prev_canvas = self.doc.canvas.clone();
        self.history_cursor -= 1;
        self.doc = self.history[self.history_cursor].1.clone();
        self.ensure_valid_selection();
        self.clear_transient_gestures();
        self.crop_draft_uv = self.doc.canvas.crop_uv.unwrap_or([0.0, 0.0, 1.0, 1.0]);
        if self.doc.canvas != prev_canvas {
            self.quick_mask_dirty = true;
        }
        self.mark_doc_dirty();
        true
    }

    /// Re-applies the most recently undone edit, returning `true` if a snapshot was restored.
    pub fn redo(&mut self) -> bool {
        self.commit_pending_undo();
        if self.history_cursor + 1 >= self.history.len() {
            return false;
        }
        let prev_canvas = self.doc.canvas.clone();
        self.history_cursor += 1;
        self.doc = self.history[self.history_cursor].1.clone();
        self.ensure_valid_selection();
        self.clear_transient_gestures();
        self.crop_draft_uv = self.doc.canvas.crop_uv.unwrap_or([0.0, 0.0, 1.0, 1.0]);
        if self.doc.canvas != prev_canvas {
            self.quick_mask_dirty = true;
        }
        self.mark_doc_dirty();
        true
    }

    /// Jumps directly to a named entry in the history stack.
    pub fn jump_to_history(&mut self, cursor: usize) -> bool {
        self.commit_pending_undo();
        if cursor >= self.history.len() || cursor == self.history_cursor {
            return false;
        }
        let prev_canvas = self.doc.canvas.clone();
        self.history_cursor = cursor;
        self.doc = self.history[cursor].1.clone();
        self.ensure_valid_selection();
        self.clear_transient_gestures();
        self.crop_draft_uv = self.doc.canvas.crop_uv.unwrap_or([0.0, 0.0, 1.0, 1.0]);
        if self.doc.canvas != prev_canvas {
            self.quick_mask_dirty = true;
        }
        self.mark_doc_dirty();
        true
    }

    /// Returns whether at least one Undo snapshot is available.
    pub fn can_undo(&self) -> bool {
        self.history_cursor > 0 || self.pending_undo.is_some()
    }

    /// Returns whether at least one Redo snapshot is available.
    pub fn can_redo(&self) -> bool {
        self.pending_undo.is_none() && self.history_cursor + 1 < self.history.len()
    }

    /// Exposes named history snapshots for inspection and UI testing.
    #[allow(dead_code)]
    pub fn history_entries(&self) -> &[(String, ComposeDocument)] {
        &self.history
    }

    /// Returns the active cursor index within [`Self::history_entries`].
    #[allow(dead_code)]
    pub fn history_cursor(&self) -> usize {
        self.history_cursor
    }

    pub(super) fn reset_history(&mut self, label: impl Into<String>) {
        self.pending_undo = None;
        self.history.clear();
        self.history.push((label.into(), self.doc.clone()));
        self.history_cursor = 0;
    }

    pub(super) fn stage_pending_undo(&mut self, label: &str, pre_doc: Option<ComposeDocument>) {
        if self.pending_undo.is_none() {
            let snap = pre_doc.unwrap_or_else(|| self.doc.clone());
            self.pending_undo = Some((label.to_owned(), snap));
        }
    }

    pub(super) fn commit_pending_undo(&mut self) {
        let Some((label, pre_doc)) = self.pending_undo.take() else {
            return;
        };
        if self.doc == pre_doc {
            return;
        }
        if self.history.is_empty() {
            self.history.push((tr("Initial State").to_owned(), pre_doc));
            self.history_cursor = 0;
        } else {
            self.history.truncate(self.history_cursor + 1);
            if self.history[self.history_cursor].1 != pre_doc {
                self.history[self.history_cursor].1 = pre_doc;
            }
        }
        self.history.push((label, self.doc.clone()));
        while self.history.len() > MAX_HISTORY_ENTRIES {
            self.history.remove(0);
        }
        self.history_cursor = self.history.len() - 1;
        self.mark_doc_dirty();
    }

    pub(super) fn push_history_entry(&mut self, label: impl Into<String>) {
        self.commit_pending_undo();
        if self.history.is_empty() {
            self.history
                .push((tr("Initial State").to_owned(), ComposeDocument::default()));
            self.history_cursor = 0;
        } else {
            self.history.truncate(self.history_cursor + 1);
        }
        self.history.push((label.into(), self.doc.clone()));
        while self.history.len() > MAX_HISTORY_ENTRIES {
            self.history.remove(0);
        }
        self.history_cursor = self.history.len() - 1;
        self.mark_doc_dirty();
    }

    pub(super) fn mark_doc_dirty(&mut self) {
        self.dirty = true;
        self.tex_dirty = true;
        self.doc_dirty_since_save = true;
        self.doc_revision = self.doc_revision.saturating_add(1);
        self.prune_thumb_cache();
    }

    /// Removes cached thumbnail handles for layer IDs that no longer exist in `self.doc.layers`.
    fn prune_thumb_cache(&mut self) {
        if self.thumb_cache.is_empty() {
            return;
        }
        self.thumb_cache
            .retain(|id, _| self.doc.layers.iter().any(|l| l.id == *id));
    }

    /// Marks an existing layer thumbnail dirty without dropping its GPU `TextureHandle`,
    /// allowing `TextureHandle::set(...)` to reuse the allocation in-place on next draw.
    pub(super) fn invalidate_layer_thumb(&mut self, layer_id: &str) {
        if let Some((cached_key, _)) = self.thumb_cache.get_mut(layer_id) {
            *cached_key = None;
        }
    }

    pub(super) fn base_dims(&self) -> (u32, u32) {
        (self.base_width.max(1), self.base_height.max(1))
    }

    pub(super) fn composite_dims(&self) -> (u32, u32) {
        if !self.show_before_raw && self.last_composite_width > 0 && self.last_composite_height > 0
        {
            (self.last_composite_width, self.last_composite_height)
        } else {
            (self.base_width, self.base_height)
        }
    }

    pub(super) fn uncropped_sample_rgba8(
        &mut self,
        gpu: Option<(&rawr_gpu::wgpu::Device, &rawr_gpu::wgpu::Queue)>,
    ) -> (u32, u32, Vec<u8>) {
        if !self.doc.canvas.has_geometry_transform() {
            self.ensure_composited(gpu);
            let (bw, bh) = self.base_dims();
            if self.last_composite_rgba8.len() == (bw as usize * bh as usize * 4) {
                return (bw, bh, self.last_composite_rgba8.clone());
            }
            return (self.base_width, self.base_height, self.base_rgba8.clone());
        }
        if let Some(res) = self.current_uncropped_composite_rgba8(gpu) {
            res
        } else {
            (self.base_width, self.base_height, self.base_rgba8.clone())
        }
    }

    pub(super) fn alloc_layer_id(&mut self, prefix: &str) -> String {
        loop {
            let candidate = format!("{prefix}_{}", self.next_layer_seq);
            self.next_layer_seq = self.next_layer_seq.saturating_add(1);
            if self.doc.layers.iter().all(|l| l.id != candidate) {
                return candidate;
            }
        }
    }

    pub(super) fn alloc_stroke_id(&mut self) -> u64 {
        let id = self.next_stroke_seq;
        self.next_stroke_seq = self.next_stroke_seq.saturating_add(1);
        id
    }

    pub(super) fn sync_sequence_counters(&mut self) {
        self.next_layer_seq = self.next_layer_seq.max(self.doc.layers.len() as u64 + 1);
        let max_stroke = self
            .doc
            .retouch_strokes
            .iter()
            .map(|s| s.id)
            .max()
            .unwrap_or(0);
        self.next_stroke_seq = self.next_stroke_seq.max(max_stroke.saturating_add(1));
    }

    pub(super) fn ensure_valid_selection(&mut self) {
        if self.doc.layers.is_empty() {
            self.doc.layers.push(ComposeLayer::smart_raw_base());
        }
        let valid = self
            .selected_layer_id
            .as_deref()
            .is_some_and(|id| self.doc.layers.iter().any(|l| l.id == id));
        if !valid {
            self.selected_layer_id = self.doc.layers.last().map(|l| l.id.clone());
        }
    }

    pub(super) fn selected_layer_index(&self) -> Option<usize> {
        let id = self.selected_layer_id.as_deref()?;
        self.doc.layers.iter().position(|l| l.id == id)
    }

    pub(super) fn insert_layer_above_selected(&mut self, mut layer: ComposeLayer) {
        if let Some(idx) = self.selected_layer_index() {
            if !matches!(layer.kind, ComposeLayerKind::Group { .. }) {
                if matches!(self.doc.layers[idx].kind, ComposeLayerKind::Group { .. }) {
                    layer.parent_group_id = Some(self.doc.layers[idx].id.clone());
                } else {
                    layer.parent_group_id = self.doc.layers[idx].parent_group_id.clone();
                }
            }
            let insert_at = (idx + 1).min(self.doc.layers.len());
            self.doc.layers.insert(insert_at, layer);
        } else {
            self.doc.layers.push(layer);
        }
    }

    pub(super) fn clear_selection(&mut self) {
        self.selection = None;
        self.selection_raw = None;
        self.selection_boundary_uv.clear();
        self.color_range_target_rgb = None;
        self.quick_mask_dirty = true;
    }

    pub(super) fn clear_transient_gestures(&mut self) {
        self.active_lasso.clear();
        self.active_poly_lasso.clear();
        self.marquee_drag_start_uv = None;
        self.marquee_drag_current_uv = None;
        self.gradient_drag_start_uv = None;
        self.gradient_drag_current_uv = None;
        self.pen_dragging_handle = false;
        self.active_stroke_prev_uv = None;
        self.active_stroke_id = None;
        self.active_transform_handle = None;
        self.active_transform_origin_uv = None;
        self.snap_lines_h.clear();
        self.snap_lines_v.clear();
        self.patch_lasso_uv.clear();
        self.patch_drag_start_uv = None;
        self.patch_drag_current_uv = None;
        self.shape_drag_start_uv = None;
        self.shape_drag_current_uv = None;
        self.crop_drag_handle = None;
        self.crop_drag_origin_uv = None;
    }

    pub(super) fn ensure_composited(
        &mut self,
        gpu: Option<(&rawr_gpu::wgpu::Device, &rawr_gpu::wgpu::Queue)>,
    ) {
        let base_pixels = (self.base_width as usize)
            .saturating_mul(self.base_height as usize)
            .saturating_mul(4);
        if base_pixels == 0 || self.base_rgba8.is_empty() {
            return;
        }
        let expected_comp = (self.last_composite_width as usize)
            .saturating_mul(self.last_composite_height as usize)
            .saturating_mul(4);
        if !self.dirty && expected_comp > 0 && self.last_composite_rgba8.len() == expected_comp {
            return;
        }
        let t0 = Instant::now();
        // While Crop tool is active, render uncropped frame so user sees the full canvas behind crop box.
        let out = if self.active_tool == ComposeTool::Crop && self.doc.canvas.crop_uv.is_some() {
            let mut preview_doc = self.doc.clone();
            preview_doc.canvas.crop_uv = None;
            self.renderer.render_document_rgba8(
                &preview_doc,
                &self.base_rgba8,
                self.base_width,
                self.base_height,
                gpu,
            )
        } else {
            self.renderer.render_document_rgba8(
                &self.doc,
                &self.base_rgba8,
                self.base_width,
                self.base_height,
                gpu,
            )
        };
        self.last_render_ms = t0.elapsed().as_secs_f32() * 1000.0;
        self.last_composite_width = out.width;
        self.last_composite_height = out.height;
        self.last_composite_rgba8 = out.rgba8;
        self.dirty = false;
        self.tex_dirty = true;
    }

    pub(super) fn upload_preview_texture(&mut self, ctx: &egui::Context) {
        let (w, h, pixels): (usize, usize, &[u8]) = if self.show_before_raw {
            let w = self.base_width as usize;
            let h = self.base_height as usize;
            if w == 0 || h == 0 || self.base_rgba8.len() != w * h * 4 {
                return;
            }
            (w, h, &self.base_rgba8)
        } else if self.last_composite_width > 0
            && self.last_composite_height > 0
            && self.last_composite_rgba8.len()
                == (self.last_composite_width as usize)
                    .saturating_mul(self.last_composite_height as usize)
                    .saturating_mul(4)
        {
            (
                self.last_composite_width as usize,
                self.last_composite_height as usize,
                &self.last_composite_rgba8,
            )
        } else {
            let w = self.base_width as usize;
            let h = self.base_height as usize;
            if w == 0 || h == 0 || self.base_rgba8.len() != w * h * 4 {
                return;
            }
            (w, h, &self.base_rgba8)
        };

        let image = ColorImage::from_rgba_unmultiplied([w, h], pixels);
        if let Some(tex) = &mut self.preview_tex {
            tex.set(image, TextureOptions::LINEAR);
        } else {
            self.preview_tex =
                Some(ctx.load_texture("rawr_compose_preview", image, TextureOptions::LINEAR));
        }
        self.tex_dirty = false;
        self.last_before_shown = self.show_before_raw;
    }

    pub(super) fn upload_quick_mask_texture(&mut self, ctx: &egui::Context) {
        let (tw, th) = if let Some(sel) = &self.selection {
            (sel.width.clamp(1, 512), sel.height.clamp(1, 512))
        } else {
            (
                self.base_width.clamp(1, 256),
                self.base_height.clamp(1, 256),
            )
        };
        let view_cropped = self.canvas_view_is_cropped();
        let mut rgba = vec![0u8; (tw as usize) * (th as usize) * 4];
        for y in 0..th as usize {
            let v = (y as f32 + 0.5) / th as f32;
            for x in 0..tw as usize {
                let u = (x as f32 + 0.5) / tw as f32;
                let [bu, bv] = if view_cropped {
                    rawr_gpu::cropped_uv_to_base_uv(
                        [u, v],
                        self.base_width,
                        self.base_height,
                        &self.doc.canvas,
                    )
                } else {
                    [u, v]
                };
                let sel_w = match &self.selection {
                    Some(sel) if (0.0..=1.0).contains(&bu) && (0.0..=1.0).contains(&bv) => {
                        sample_selection_factor(Some(sel), bu, bv)
                    }
                    _ => 0.0,
                };
                // Ruby-red overlay over unselected pixels (1 - sel_w).
                let overlay_a = ((1.0 - sel_w) * 125.0).round().clamp(0.0, 255.0) as u8;
                let p = (y * tw as usize + x) * 4;
                rgba[p] = 225;
                rgba[p + 1] = 28;
                rgba[p + 2] = 44;
                rgba[p + 3] = overlay_a;
            }
        }
        let image = ColorImage::from_rgba_unmultiplied([tw as usize, th as usize], &rgba);
        if let Some(tex) = &mut self.quick_mask_tex {
            tex.set(image, TextureOptions::LINEAR);
        } else {
            self.quick_mask_tex =
                Some(ctx.load_texture("rawr_compose_quick_mask", image, TextureOptions::LINEAR));
        }
        self.quick_mask_dirty = false;
    }

    fn rebuild_selection_boundary(&mut self) {
        self.selection_boundary_uv.clear();
        self.quick_mask_dirty = true;
        let Some(sel) = &self.selection else {
            return;
        };
        if sel.is_empty() || sel.width < 2 || sel.height < 2 {
            return;
        }
        let w = sel.width as usize;
        let h = sel.height as usize;
        let step_x = (w / 220).max(1);
        let step_y = (h / 220).max(1);
        let mut y = 0;
        while y < h {
            let mut x = 0;
            while x < w {
                let inside = sel.alpha_r8[y * w + x] >= 128;
                if inside {
                    let left = x == 0 || sel.alpha_r8[y * w + x.saturating_sub(step_x)] < 128;
                    let right =
                        x + step_x >= w || sel.alpha_r8[y * w + (x + step_x).min(w - 1)] < 128;
                    let up = y == 0 || sel.alpha_r8[y.saturating_sub(step_y) * w + x] < 128;
                    let down =
                        y + step_y >= h || sel.alpha_r8[(y + step_y).min(h - 1) * w + x] < 128;
                    if left || right || up || down {
                        self.selection_boundary_uv
                            .push([(x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32]);
                    }
                }
                x += step_x;
            }
            y += step_y;
        }
    }

    /// Recomputes `self.selection` non-destructively from `self.selection_raw` using the
    /// current Smooth, Feather, Contrast, and Shift Edge / Expand parameters.
    pub fn recompute_refined_selection(&mut self) {
        let Some(raw) = &self.selection_raw else {
            self.selection = None;
            self.selection_boundary_uv.clear();
            self.quick_mask_dirty = true;
            return;
        };
        let mut refined = raw.clone();
        refined.refine_edge(
            self.selection_smooth_px,
            self.selection_feather_px,
            self.selection_contrast,
            self.selection_expand_px,
        );
        if refined.is_empty() {
            self.selection = None;
            self.selection_boundary_uv.clear();
            self.quick_mask_dirty = true;
        } else {
            self.selection = Some(refined);
            self.rebuild_selection_boundary();
        }
    }

    pub(super) fn apply_selection_candidate(&mut self, candidate: SelectionState) {
        let combined = match self.selection_raw.take() {
            Some(mut prev) if self.selection_op != SelectionOp::Replace => {
                prev.combine(&candidate, self.selection_op);
                prev
            }
            _ => candidate,
        };
        if combined.is_empty() {
            self.clear_selection();
        } else {
            self.selection_raw = Some(combined);
            self.recompute_refined_selection();
        }
    }

    pub(super) fn zoom_to_one_to_one(&mut self) {
        let comp_w = self.composite_dims().0.max(1) as f32;
        let fit_w = self.last_fit_width.max(1.0);
        self.zoom = (comp_w / fit_w).clamp(0.15, 16.0);
        self.pan = Vec2::ZERO;
    }
}
