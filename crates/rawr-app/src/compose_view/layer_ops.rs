use super::ComposeWorkspaceState;
use super::raster_ops::{clear_rgba8_with_selection, f32_to_u8, sample_selection_factor};
use crate::i18n::tr;
use rawr_core::{
    BlendIfSettings, BlendMode, ComposeAdjustment, ComposeDocument, ComposeLayer, ComposeLayerKind,
    LayerEffects, LayerTransform, RetouchStroke, TextAlign, TextLayerSpec, VectorShapeKind,
};
use rawr_gpu::build_frequency_separation_layers;
use std::sync::Arc;

impl ComposeWorkspaceState {
    pub(super) fn default_mask_dims(&self) -> (u32, u32) {
        if self.base_width == 0 || self.base_height == 0 {
            return (512, 512);
        }
        let max_edge = self.base_width.max(self.base_height);
        if max_edge <= 1024 {
            (self.base_width, self.base_height)
        } else {
            let scale = 1024.0 / max_edge as f32;
            (
                ((self.base_width as f32 * scale).round() as u32).max(1),
                ((self.base_height as f32 * scale).round() as u32).max(1),
            )
        }
    }

    pub fn add_blank_pixel_layer(&mut self) {
        self.commit_pending_undo();
        let w = self.base_width.max(64);
        let h = self.base_height.max(64);
        let id = self.alloc_layer_id("pix");
        let layer = make_layer(
            id.clone(),
            tr("Pixel Layer").to_owned(),
            ComposeLayerKind::PixelLayer {
                width: w,
                height: h,
                rgba8: Arc::new(vec![0u8; (w as usize).saturating_mul(h as usize) * 4]),
            },
        );
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr("Add Pixel Layer"));
    }

    pub fn add_group_layer(&mut self) {
        self.commit_pending_undo();
        let id = self.alloc_layer_id("grp");
        let layer = make_layer(
            id.clone(),
            tr("Group").to_owned(),
            ComposeLayerKind::Group {
                pass_through: true,
                expanded: true,
            },
        );
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr("Add Group"));
    }

    pub fn add_solid_fill_layer(&mut self) {
        self.commit_pending_undo();
        let id = self.alloc_layer_id("solid");
        let layer = make_layer(
            id.clone(),
            tr("Solid Fill").to_owned(),
            ComposeLayerKind::SolidFill {
                color_rgba: self.fg_color,
            },
        );
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr("Add Solid Fill"));
    }

    pub fn add_gradient_fill_layer(&mut self) {
        self.commit_pending_undo();
        let id = self.alloc_layer_id("grad");
        let mut layer = make_layer(
            id.clone(),
            tr("Gradient Fill").to_owned(),
            ComposeLayerKind::GradientFill {
                start_rgba: [self.fg_color[0], self.fg_color[1], self.fg_color[2], 1.0],
                end_rgba: [0.0, 0.0, 0.0, 0.0],
                start_uv: [0.5, 0.0],
                end_uv: [0.5, 1.0],
                radial: false,
            },
        );
        layer.opacity = 0.75;
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr("Add Gradient Fill"));
    }

    pub fn add_adjustment_layer(&mut self, adj: ComposeAdjustment) {
        self.commit_pending_undo();
        let id = self.alloc_layer_id("adj");
        let name = tr(adj.label()).to_owned();
        let layer = make_layer(id.clone(), name.clone(), ComposeLayerKind::Adjustment(adj));
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr_format!("Add {0}", name));
    }

    pub fn add_text_layer(&mut self, offset_uv: [f32; 2]) {
        self.commit_pending_undo();
        let id = self.alloc_layer_id("txt");
        let mut layer = make_layer(
            id.clone(),
            tr("Text").to_owned(),
            ComposeLayerKind::Text(TextLayerSpec {
                text: "RAWr Studio".to_owned(),
                color_rgba: self.fg_color,
                align: TextAlign::Center,
                ..Default::default()
            }),
        );
        layer.transform.offset_uv = offset_uv;
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr("Add Text Layer"));
    }

    pub fn add_shape_layer(&mut self, kind_idx: usize, transform: LayerTransform) {
        let shape_kind = match kind_idx {
            1 => VectorShapeKind::Ellipse,
            2 => VectorShapeKind::Line {
                thickness_px: 4.0,
                start_uv: [0.15, 0.5],
                end_uv: [0.85, 0.5],
            },
            _ => VectorShapeKind::Rectangle {
                corner_radius_uv: 0.04,
            },
        };
        self.add_shape_layer_with_kind(shape_kind, transform);
    }

    pub(super) fn add_shape_layer_with_kind(
        &mut self,
        shape_kind: VectorShapeKind,
        transform: LayerTransform,
    ) {
        self.commit_pending_undo();
        let id = self.alloc_layer_id("shp");
        let label = tr(shape_kind.label()).to_owned();
        let mut layer = make_layer(
            id.clone(),
            label.clone(),
            ComposeLayerKind::Shape {
                kind: shape_kind,
                fill_rgba: [self.fg_color[0], self.fg_color[1], self.fg_color[2], 0.35],
                stroke_rgba: self.fg_color,
                stroke_width_px: 3.0,
            },
        );
        layer.transform = transform;
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr_format!("Add {0}", label));
    }

    pub fn move_selected_layer(&mut self, delta: isize) {
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        let target = idx as isize + delta;
        if target < 0 || target as usize >= self.doc.layers.len() {
            return;
        }
        self.commit_pending_undo();
        self.doc.layers.swap(idx, target as usize);
        self.push_history_entry(tr("Reorder Layer"));
    }

    pub fn duplicate_selected_layer(&mut self) {
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        self.commit_pending_undo();
        let mut copy = self.doc.layers[idx].clone();
        let id = self.alloc_layer_id("dup");
        copy.id = id.clone();
        copy.name = tr_format!("{0} Copy", copy.name);
        copy.locked = false;
        self.doc.layers.insert(idx + 1, copy);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr("Duplicate Layer"));
    }

    pub fn delete_selected_layer(&mut self) {
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if self.doc.layers.len() <= 1 || self.doc.layers[idx].locked {
            return;
        }
        self.commit_pending_undo();
        let removed_id = self.doc.layers[idx].id.clone();
        // Ungroup any children if a Group layer is removed
        for l in &mut self.doc.layers {
            if l.parent_group_id.as_deref() == Some(removed_id.as_str()) {
                l.parent_group_id = None;
            }
        }
        self.doc.layers.remove(idx);
        let next_idx = idx.saturating_sub(1).min(self.doc.layers.len() - 1);
        self.selected_layer_id = Some(self.doc.layers[next_idx].id.clone());
        self.push_history_entry(tr("Delete Layer"));
    }

    pub(super) fn move_selected_into_group(&mut self) {
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if matches!(self.doc.layers[idx].kind, ComposeLayerKind::Group { .. }) {
            return;
        }
        // Find nearest existing Group layer (prefer above, then below), or create one.
        let group_id = self
            .doc
            .layers
            .iter()
            .skip(idx + 1)
            .find(|l| matches!(l.kind, ComposeLayerKind::Group { .. }))
            .or_else(|| {
                self.doc
                    .layers
                    .iter()
                    .take(idx)
                    .rev()
                    .find(|l| matches!(l.kind, ComposeLayerKind::Group { .. }))
            })
            .map(|g| g.id.clone());

        self.commit_pending_undo();
        let gid = match group_id {
            Some(gid) => gid,
            None => {
                let new_gid = self.alloc_layer_id("grp");
                let grp = make_layer(
                    new_gid.clone(),
                    tr("Group").to_owned(),
                    ComposeLayerKind::Group {
                        pass_through: true,
                        expanded: true,
                    },
                );
                self.doc.layers.insert(idx + 1, grp);
                new_gid
            }
        };
        if let Some(cur_idx) = self.selected_layer_index() {
            let mut moved = self.doc.layers.remove(cur_idx);
            moved.parent_group_id = Some(gid.clone());
            // Relocate immediately before the parent Group index so raw storage matches
            // `compose_layer_tree_order_bottom_to_top` and `Up`/`Dn` stays intuitive.
            let insert_at = self
                .doc
                .layers
                .iter()
                .position(|l| l.id == gid)
                .unwrap_or(self.doc.layers.len());
            self.doc.layers.insert(insert_at, moved);
        }
        self.push_history_entry(tr("Move Layer Into Group"));
    }

    pub(super) fn move_selected_out_of_group(&mut self) {
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if self.doc.layers[idx].parent_group_id.is_none() {
            return;
        }
        self.commit_pending_undo();
        self.doc.layers[idx].parent_group_id = None;
        self.push_history_entry(tr("Remove Layer From Group"));
    }

    /// Safely merges the selected layer down onto the layer immediately below it.
    pub fn merge_selected_layer_down(&mut self) {
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if idx == 0 || self.base_width == 0 || self.base_height == 0 {
            return;
        }
        let below = self.doc.layers[idx - 1].clone();
        let above = self.doc.layers[idx].clone();
        if matches!(
            below.kind,
            ComposeLayerKind::Adjustment(_) | ComposeLayerKind::Group { .. }
        ) {
            self.status_note =
                Some(tr("Cannot merge down onto an Adjustment or Group layer").to_owned());
            return;
        }
        if matches!(above.kind, ComposeLayerKind::Group { .. }) {
            self.status_note = Some(tr("Cannot merge a Group layer directly down").to_owned());
            return;
        }

        self.commit_pending_undo();
        let includes_raw = matches!(below.kind, ComposeLayerKind::SmartRawBase)
            || matches!(above.kind, ComposeLayerKind::SmartRawBase);

        // Render below at Normal/1.0 opacity so below.blend_mode & below.opacity are preserved on merged layer.
        let mut below_neutral = below.clone();
        below_neutral.blend_mode = BlendMode::Normal;
        below_neutral.opacity = 1.0;
        below_neutral.clip_to_below = false;
        below_neutral.parent_group_id = None;

        let mut above_clean = above.clone();
        above_clean.parent_group_id = None;

        let sub_strokes: Vec<RetouchStroke> = self
            .doc
            .retouch_strokes
            .iter()
            .filter(|s| {
                let is_base_stroke = s.target_layer_id.is_none() && includes_raw;
                let targets_pair = s.target_layer_id.as_deref() == Some(below.id.as_str())
                    || s.target_layer_id.as_deref() == Some(above.id.as_str());
                is_base_stroke || targets_pair
            })
            .cloned()
            .collect();

        let sub_doc = ComposeDocument {
            schema_version: self.doc.schema_version,
            base_photo_path: self.doc.base_photo_path.clone(),
            layers: vec![below_neutral, above_clean],
            liquify: if includes_raw {
                self.doc.liquify.clone()
            } else {
                Default::default()
            },
            retouch_strokes: sub_strokes,
            canvas: Default::default(),
        };
        let rendered = self.renderer.render_document_rgba8(
            &sub_doc,
            &self.base_rgba8,
            self.base_width,
            self.base_height,
            None,
        );
        let merged_id = self.alloc_layer_id("mrg");
        let mut merged = make_layer(
            merged_id.clone(),
            tr_format!("{0} (Merged)", below.name),
            ComposeLayerKind::PixelLayer {
                width: self.base_width,
                height: self.base_height,
                rgba8: Arc::new(rendered.rgba8),
            },
        );
        merged.blend_mode = below.blend_mode;
        merged.opacity = below.opacity;
        merged.clip_to_below = below.clip_to_below;
        merged.parent_group_id = below.parent_group_id;

        if includes_raw {
            self.doc.liquify.reset();
            self.doc
                .retouch_strokes
                .retain(|s| s.target_layer_id.is_some());
        }
        self.doc.retouch_strokes.retain(|s| {
            s.target_layer_id.as_deref() != Some(below.id.as_str())
                && s.target_layer_id.as_deref() != Some(above.id.as_str())
        });

        self.doc.layers.remove(idx);
        self.doc.layers[idx - 1] = merged;
        self.selected_layer_id = Some(merged_id);
        self.push_history_entry(tr("Merge Down"));
        self.status_note = Some(tr("Merged layer down").to_owned());
    }

    /// Flattens the entire visible stack into a single editable `PixelLayer`.
    pub fn flatten_image(&mut self) {
        if self.base_width == 0 || self.base_height == 0 || self.base_rgba8.is_empty() {
            return;
        }
        self.commit_pending_undo();
        let rendered = self.renderer.render_document_uncropped_rgba8(
            &self.doc,
            &self.base_rgba8,
            self.base_width,
            self.base_height,
            None,
        );
        let flat_id = self.alloc_layer_id("flat");
        let flat = make_layer(
            flat_id.clone(),
            tr("Flattened").to_owned(),
            ComposeLayerKind::PixelLayer {
                width: rendered.width,
                height: rendered.height,
                rgba8: Arc::new(rendered.rgba8),
            },
        );
        self.doc.layers = vec![flat];
        self.doc.liquify.reset();
        self.doc.retouch_strokes.clear();
        self.selected_layer_id = Some(flat_id);
        self.push_history_entry(tr("Flatten Image"));
        self.status_note = Some(tr("Flattened all layers").to_owned());
    }

    /// Stamps the current visible composite into a new top `PixelLayer` (`Ctrl+Alt+Shift+E`).
    pub fn stamp_visible(&mut self) {
        if self.base_width == 0 || self.base_height == 0 || self.base_rgba8.is_empty() {
            return;
        }
        self.commit_pending_undo();
        let rendered = self.renderer.render_document_uncropped_rgba8(
            &self.doc,
            &self.base_rgba8,
            self.base_width,
            self.base_height,
            None,
        );
        let id = self.alloc_layer_id("stamp");
        let stamped = make_layer(
            id.clone(),
            tr("Stamped Visible").to_owned(),
            ComposeLayerKind::PixelLayer {
                width: rendered.width,
                height: rendered.height,
                rgba8: Arc::new(rendered.rgba8),
            },
        );
        self.doc.layers.push(stamped);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr("Stamp Visible"));
        self.status_note = Some(tr("Stamped visible composite to new layer").to_owned());
    }

    /// Rasterizes a procedural/vector layer (`Text`, `Shape`, `SolidFill`, `GradientFill`,
    /// `ImageFile`, `SkyReplacement`) into an editable `PixelLayer`.
    pub fn rasterize_selected_layer(&mut self) {
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if self.base_width == 0 || self.base_height == 0 || self.base_rgba8.is_empty() {
            return;
        }
        let layer = self.doc.layers[idx].clone();
        match layer.kind {
            ComposeLayerKind::Text(_)
            | ComposeLayerKind::Shape { .. }
            | ComposeLayerKind::SolidFill { .. }
            | ComposeLayerKind::GradientFill { .. }
            | ComposeLayerKind::ImageFile { .. }
            | ComposeLayerKind::SkyReplacement(_) => {}
            _ => {
                self.status_note = Some(tr_format!(
                    "Cannot rasterize {0} layer",
                    tr(layer.kind.label())
                ));
                return;
            }
        }

        self.commit_pending_undo();
        let mut isolated = layer.clone();
        isolated.visible = true;
        isolated.blend_mode = BlendMode::Normal;
        isolated.opacity = 1.0;
        isolated.fill_opacity = 1.0;
        isolated.clip_to_below = false;
        isolated.mask = None;
        isolated.parent_group_id = None;
        isolated.blend_if = BlendIfSettings::default();

        let sub_doc = ComposeDocument {
            schema_version: self.doc.schema_version,
            base_photo_path: self.doc.base_photo_path.clone(),
            layers: vec![isolated],
            liquify: Default::default(),
            retouch_strokes: Vec::new(),
            canvas: Default::default(),
        };
        let rendered = self.renderer.render_document_rgba8(
            &sub_doc,
            &self.base_rgba8,
            self.base_width,
            self.base_height,
            None,
        );

        let target_name = {
            let target = &mut self.doc.layers[idx];
            target.kind = ComposeLayerKind::PixelLayer {
                width: rendered.width,
                height: rendered.height,
                rgba8: Arc::new(rendered.rgba8),
            };
            target.transform = LayerTransform::default();
            target.filters.clear();
            target.effects = LayerEffects::default();
            target.liquify = None;
            target.name.clone()
        };
        self.push_history_entry(tr_format!("Rasterize: {0}", target_name));
        self.status_note = Some(tr_format!("Rasterized '{0}'", target_name));
    }

    /// One-click Frequency Separation: splits current composite into Low-Freq Color and
    /// High-Freq `LinearLight` Texture layers.
    pub fn apply_frequency_separation(&mut self) {
        if self.base_width == 0 || self.base_height == 0 || self.base_rgba8.is_empty() {
            return;
        }
        self.commit_pending_undo();
        let rendered = self.renderer.render_document_uncropped_rgba8(
            &self.doc,
            &self.base_rgba8,
            self.base_width,
            self.base_height,
            None,
        );
        let (mut low, mut high) = build_frequency_separation_layers(
            &rendered.rgba8,
            rendered.width,
            rendered.height,
            self.freq_sep_radius_px,
            self.freq_sep_surface_blur,
        );
        low.id = self.alloc_layer_id("fs_low");
        high.id = self.alloc_layer_id("fs_high");
        let high_id = high.id.clone();

        let insert_at = self
            .selected_layer_index()
            .map_or(self.doc.layers.len(), |i| {
                (i + 1).min(self.doc.layers.len())
            });
        self.doc.layers.insert(insert_at, low);
        self.doc.layers.insert(insert_at + 1, high);
        self.selected_layer_id = Some(high_id);
        self.push_history_entry(tr("Frequency Separation"));
        self.status_note = Some(tr("Created Low + High Frequency Separation layers").to_owned());
    }

    /// Creates a new `PixelLayer` containing only the selected region (`Ctrl+J`), or
    /// duplicates the selected layer when no selection is active.
    pub fn layer_via_copy(&mut self) {
        let Some(sel) = self.selection.clone() else {
            self.duplicate_selected_layer();
            return;
        };
        if self.base_width == 0 || self.base_height == 0 || self.base_rgba8.is_empty() {
            return;
        }
        self.commit_pending_undo();
        let rendered = self.renderer.render_document_uncropped_rgba8(
            &self.doc,
            &self.base_rgba8,
            self.base_width,
            self.base_height,
            None,
        );
        let mut pixels = rendered.rgba8;
        let w = rendered.width;
        let h = rendered.height;
        for y in 0..h as usize {
            let v = (y as f32 + 0.5) / h as f32;
            for x in 0..w as usize {
                let u = (x as f32 + 0.5) / w as f32;
                let sw = sample_selection_factor(Some(&sel), u, v);
                let p = (y * w as usize + x) * 4;
                pixels[p + 3] = f32_to_u8((f32::from(pixels[p + 3]) / 255.0) * sw);
            }
        }
        let id = self.alloc_layer_id("copy");
        let layer = make_layer(
            id.clone(),
            tr("Layer via Copy").to_owned(),
            ComposeLayerKind::PixelLayer {
                width: w,
                height: h,
                rgba8: Arc::new(pixels),
            },
        );
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr("Layer via Copy"));
        self.status_note = Some(tr("Created Layer via Copy").to_owned());
    }

    /// Moves the selected pixels into a new `PixelLayer` and clears them from the active layer (`Ctrl+Shift+J`).
    pub fn layer_via_cut(&mut self) {
        let Some(sel) = self.selection.clone() else {
            self.status_note = Some(tr("Make a selection first for Layer via Cut").to_owned());
            return;
        };
        let Some(idx) = self.selected_layer_index() else {
            return;
        };
        if self.base_width == 0 || self.base_height == 0 || self.base_rgba8.is_empty() {
            return;
        }
        self.commit_pending_undo();
        let rendered = self.renderer.render_document_uncropped_rgba8(
            &self.doc,
            &self.base_rgba8,
            self.base_width,
            self.base_height,
            None,
        );
        let mut pixels = rendered.rgba8;
        let w = rendered.width;
        let h = rendered.height;
        for y in 0..h as usize {
            let v = (y as f32 + 0.5) / h as f32;
            for x in 0..w as usize {
                let u = (x as f32 + 0.5) / w as f32;
                let sw = sample_selection_factor(Some(&sel), u, v);
                let p = (y * w as usize + x) * 4;
                pixels[p + 3] = f32_to_u8((f32::from(pixels[p + 3]) / 255.0) * sw);
            }
        }

        // Clear cut region from the source layer
        if !self.doc.layers[idx].locked {
            let src_id = self.doc.layers[idx].id.clone();
            let xform = self.doc.layers[idx].transform;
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
                    Some(&sel),
                );
                self.invalidate_layer_thumb(&src_id);
            } else {
                self.subtract_selection_from_layer_mask(idx, &sel);
            }
        }

        let id = self.alloc_layer_id("cut");
        let layer = make_layer(
            id.clone(),
            tr("Layer via Cut").to_owned(),
            ComposeLayerKind::PixelLayer {
                width: w,
                height: h,
                rgba8: Arc::new(pixels),
            },
        );
        self.doc
            .layers
            .insert((idx + 1).min(self.doc.layers.len()), layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr("Layer via Cut"));
        self.status_note = Some(tr("Created Layer via Cut").to_owned());
    }
}

pub(super) fn make_layer(id: String, name: String, kind: ComposeLayerKind) -> ComposeLayer {
    ComposeLayer {
        id,
        name,
        visible: true,
        locked: false,
        blend_mode: BlendMode::Normal,
        opacity: 1.0,
        fill_opacity: 1.0,
        clip_to_below: false,
        transform: LayerTransform::default(),
        mask: None,
        mask_linked: true,
        filters: Vec::new(),
        effects: LayerEffects::default(),
        blend_if: BlendIfSettings::default(),
        parent_group_id: None,
        liquify: None,
        generative_fill: None,
        kind,
    }
}
