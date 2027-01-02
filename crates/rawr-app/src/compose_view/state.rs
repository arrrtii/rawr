use super::layer_ops::make_layer;
use super::raster_ops::{f32_to_u8, sample_selection_factor};
use super::{ComposeAiMaskKind, ComposeTool, ComposeWorkspaceState, DodgeBurnMode};
use crate::i18n::tr;
use egui::Vec2;
use rawr_ai::GenerativeFillModelId;
use rawr_core::{
    BlendMode, BuiltinSkyPreset, ComposeAdjustment, ComposeDocument, ComposeLayer,
    ComposeLayerKind, ComposeLayerMask, GenerativeFillLayerData, GenerativeFillVariant,
    LayerTransform, LiquifyTool, SkyReplacementSpec, ToneRange, VectorPath,
};
use rawr_export::PsdLayerInput;
use rawr_gpu::{ComposeRenderer, SelectionOp, SelectionState};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

impl ComposeWorkspaceState {
    /// Creates an idle Compose workspace with 0 VRAM allocated.
    pub fn new() -> Self {
        let doc = ComposeDocument::default();
        let selected_layer_id = doc.layers.first().map(|l| l.id.clone());
        let initial_history = vec![("Initial State".to_owned(), doc.clone())];
        Self {
            live_masks: Default::default(),
            doc,
            selected_layer_id,
            active_tool: ComposeTool::MoveTransform,
            tool_order: ComposeTool::ALL,
            compact_tools: false,
            hide_tools: false,
            hide_inspector: false,
            float_inspector: false,
            held_tool: None,
            edit_mask_mode: false,
            doc_dirty_since_save: false,
            has_persisted_sidecar: false,
            sidecar_load_error: None,
            modal_open: false,

            selection: None,
            selection_raw: None,
            selection_op: SelectionOp::Replace,
            marquee_ellipse: false,
            wand_tolerance: 0.14,
            wand_contiguous: true,
            color_range_mode: false,
            color_range_fuzziness: 0.22,
            color_range_target_rgb: None,
            selection_smooth_px: 0.0,
            selection_feather_px: 0.0,
            selection_contrast: 0.0,
            selection_expand_px: 0,
            selection_decontaminate_amt: 0.6,
            quick_mask_mode: false,
            quick_mask_tex: None,
            quick_mask_dirty: false,

            liquify_tool: LiquifyTool::Push,
            liquify_radius_uv: 0.08,
            liquify_strength: 0.45,
            show_freeze_overlay: true,

            brush_radius_uv: 0.035,
            brush_hardness: 0.55,
            brush_opacity: 0.85,
            fg_color: [1.0, 1.0, 1.0, 1.0],
            bg_color: [0.0, 0.0, 0.0, 1.0],
            mask_paint_white: true,
            gradient_radial: false,
            gradient_to_transparent: true,
            bucket_tolerance: 0.14,
            bucket_contiguous: true,

            dodge_mode: DodgeBurnMode::Dodge,
            dodge_range: ToneRange::Midtones,
            dodge_exposure: 0.25,
            sample_all_layers: false,
            freq_sep_radius_px: 4.0,
            freq_sep_surface_blur: false,

            clone_source_uv: None,
            patch_move_mode: false,
            shape_kind_idx: 0,

            zoom: 1.0,
            pan: Vec2::ZERO,
            show_before_raw: false,
            show_rulers: false,
            status_note: None,
            last_fit_width: 512.0,
            crop_draft_uv: [0.0, 0.0, 1.0, 1.0],
            crop_aspect_idx: 0,
            crop_drag_handle: None,
            crop_drag_origin_uv: None,
            crop_drag_start_rect: [0.0, 0.0, 1.0, 1.0],

            history: initial_history,
            history_cursor: 0,
            pending_undo: None,

            base_width: 0,
            base_height: 0,
            base_rgba8: Default::default(),
            base_revision: 0,
            base_photo_path: None,
            renderer: ComposeRenderer::new(),
            preview_tex: None,
            last_composite_rgba8: Vec::new(),
            last_composite_width: 0,
            last_composite_height: 0,
            dirty: true,
            tex_dirty: true,
            last_before_shown: false,
            last_crop_tool_active: false,
            last_render_ms: 0.0,
            doc_revision: 1,
            thumb_cache: HashMap::new(),

            next_layer_seq: 1,
            next_stroke_seq: 1,

            active_lasso: Vec::new(),
            active_poly_lasso: Vec::new(),
            marquee_drag_start_uv: None,
            marquee_drag_current_uv: None,
            gradient_drag_start_uv: None,
            gradient_drag_current_uv: None,
            active_pen_path: VectorPath::default(),
            pen_dragging_handle: false,
            active_stroke_prev_uv: None,
            active_stroke_id: None,
            active_transform_handle: None,
            active_transform_origin_uv: None,
            active_transform_start: LayerTransform::default(),
            active_transform_start_angle: 0.0,
            snap_lines_h: Vec::new(),
            snap_lines_v: Vec::new(),
            patch_lasso_uv: Vec::new(),
            patch_drag_start_uv: None,
            patch_drag_current_uv: None,
            shape_drag_start_uv: None,
            shape_drag_current_uv: None,

            color_balance_zone: 1,
            curves_channel: 0,
            curves_drag_idx: None,
            channel_mixer_tab: 0,
            sec_props_open: true,
            sec_mask_open: true,
            sec_effects_open: false,
            sec_blendif_open: false,
            sec_transform_open: false,
            sec_filters_open: false,
            sec_selection_open: false,
            sec_history_open: false,
            selection_boundary_uv: Vec::new(),

            gen_fill_bar_open: false,
            gen_fill_prompt: String::new(),
            gen_fill_negative_prompt: "blurry, out of focus, soft focus, smooth, painterly, cgi, 3d render, lowres, artifacts, smudge, haze, watermark"
                .to_owned(),
            gen_fill_model: None,
            gen_fill_variations: 3,
            gen_fill_steps: 20,
            gen_fill_guidance: 7.5,
            gen_fill_seed: 42,
            gen_fill_running: false,
            gen_fill_progress: None,
            gen_fill_installed: [false, false],
            gen_fill_downloading: None,
            gen_fill_host_summary: String::new(),
            gen_fill_host_recommended: GenerativeFillModelId::OnnxRealisticVisionV51,
        }
    }

    /// Marks the current Compose document as saved cleanly on disk.
    pub fn mark_saved(&mut self) {
        self.doc_dirty_since_save = false;
        self.has_persisted_sidecar = true;
        self.sidecar_load_error = None;
    }

    /// Returns `true` when unsaved edits exist for a loaded photo, regardless of whether
    /// automatic overwrite is currently paused due to `sidecar_load_error`.
    pub fn has_unsaved_edits(&self) -> bool {
        self.doc_dirty_since_save
            && self.doc.base_photo_path.is_some()
            && (self.doc.has_non_default_edits() || self.has_persisted_sidecar)
    }

    /// Returns `true` when the Compose workspace has initialized its document for `photo_path`.
    pub fn is_initialized_for_photo(&self, photo_path: Option<&Path>) -> bool {
        self.doc.base_photo_path.as_deref() == photo_path
            && self.base_photo_path.as_deref() == photo_path
    }

    /// Rebinds all Compose workspace path references (`doc.base_photo_path`,
    /// `base_photo_path`, every `history` snapshot, and `pending_undo`) from `old_path`
    /// to `new_path` after a photo rename/move, preserving undo/redo history and dirty
    /// state while ensuring future saves and history jumps never recreate `<old_path>.rawrcomp`.
    pub fn remap_photo_path(&mut self, old_path: &Path, new_path: PathBuf) {
        let matches_old = |candidate: &Path| -> bool {
            if candidate == old_path {
                return true;
            }
            let norm = |p: &Path| {
                let s = p.to_string_lossy().replace('\\', "/");
                if cfg!(any(target_os = "windows", target_os = "macos")) {
                    s.to_ascii_lowercase()
                } else {
                    s
                }
            };
            norm(candidate) == norm(old_path)
                || rawr_platform::ai_cache::canonicalize_media_identity(candidate)
                    == rawr_platform::ai_cache::canonicalize_media_identity(old_path)
        };

        let mut matched_active = false;
        if self.doc.base_photo_path.as_deref().is_some_and(matches_old) {
            self.doc.base_photo_path = Some(new_path.clone());
            matched_active = true;
        }
        if self.base_photo_path.as_deref().is_some_and(matches_old) {
            self.base_photo_path = Some(new_path.clone());
            matched_active = true;
        }
        for (_, hist_doc) in &mut self.history {
            if hist_doc.base_photo_path.as_deref().is_some_and(matches_old) {
                hist_doc.base_photo_path = Some(new_path.clone());
            }
        }
        if let Some((_, pending_doc)) = &mut self.pending_undo
            && pending_doc
                .base_photo_path
                .as_deref()
                .is_some_and(matches_old)
        {
            pending_doc.base_photo_path = Some(new_path);
        }
        if matched_active {
            self.invalidate_base_revision();
        }
    }

    /// Returns `true` when unsaved edits exist for a loaded photo and automatic save is safe.
    ///
    /// Includes returning a previously persisted `.rawrcomp` back to its default state so
    /// deleting the last added layer updates the sidecar on disk instead of resurrecting it
    /// on reopen. Blocks automatic overwrite when the existing `.rawrcomp` failed to load.
    pub fn needs_autosave(&self) -> bool {
        self.has_unsaved_edits() && self.sidecar_load_error.is_none()
    }

    /// Returns `true` when the Compose base image matches `photo_path` and `revision`.
    pub fn is_base_synced(&self, photo_path: Option<&Path>, revision: u64) -> bool {
        self.base_width > 0
            && self.base_height > 0
            && !self.base_rgba8.is_empty()
            && self.base_revision == revision
            && self.base_photo_path.as_deref() == photo_path
    }

    /// Returns the currently loaded base image dimensions and RGBA8 buffer, if any.
    pub fn base_rgba8_slice(&self) -> Option<(u32, u32, &[u8])> {
        if self.base_width == 0 || self.base_height == 0 || self.base_rgba8.is_empty() {
            return None;
        }
        Some((self.base_width, self.base_height, &self.base_rgba8))
    }

    /// O(1) snapshot for read-only layer inspection off the frame thread.
    pub(crate) fn inspection_base(&self) -> Option<(u32, u32, std::sync::Arc<Vec<u8>>)> {
        let (w, h, _) = self.base_rgba8_slice()?;
        Some((w, h, self.base_rgba8.clone()))
    }

    /// Updates the rendered Develop RAW base image.
    ///
    /// - When `photo_path` matches the currently loaded photo, preserves all existing layers,
    ///   masks, filters, liquify warps, and retouch strokes while refreshing the base pixels.
    /// - When switching to a different photo path, attempts to load `<photo>.rawrcomp` from
    ///   disk or initializes a fresh default document for the new photo.
    pub fn set_base_rgba8(
        &mut self,
        width: u32,
        height: u32,
        rgba8: Vec<u8>,
        photo_path: Option<PathBuf>,
        revision: u64,
    ) {
        let same_photo = self.base_photo_path == photo_path;
        if same_photo
            && revision != 0
            && self.base_revision == revision
            && self.base_width == width
            && self.base_height == height
            && self.base_rgba8.len() == rgba8.len()
        {
            return;
        }

        if !same_photo {
            let load_outcome = photo_path
                .as_ref()
                .map(|p| ComposeDocument::sidecar_path_for(p))
                .map(|sidecar| (sidecar.clone(), ComposeDocument::load_from_path(&sidecar)));

            match load_outcome {
                Some((_, Ok(mut doc))) => {
                    if doc.layers.is_empty() {
                        doc.layers.push(ComposeLayer::smart_raw_base());
                    }
                    doc.base_photo_path = photo_path.clone();
                    self.doc = doc;
                    self.has_persisted_sidecar = true;
                    self.sidecar_load_error = None;
                    self.status_note = Some(tr("Loaded .rawrcomp layer sidecar").to_owned());
                }
                Some((_, Err(err))) if err.kind() == std::io::ErrorKind::NotFound => {
                    self.doc = ComposeDocument {
                        base_photo_path: photo_path.clone(),
                        ..Default::default()
                    };
                    self.has_persisted_sidecar = false;
                    self.sidecar_load_error = None;
                    self.status_note = None;
                }
                Some((sidecar_path, Err(err))) => {
                    tracing::error!(
                        path = %sidecar_path.display(),
                        "Failed to load Compose sidecar: {err}"
                    );
                    self.doc = ComposeDocument {
                        base_photo_path: photo_path.clone(),
                        ..Default::default()
                    };
                    self.has_persisted_sidecar = true;
                    let msg = tr_format!(
                        "Could not load {0} ({1}); autosave paused to preserve the file on disk.",
                        sidecar_path.display(),
                        err
                    );
                    self.sidecar_load_error = Some(msg.clone());
                    self.status_note = Some(msg);
                }
                None => {
                    self.doc = ComposeDocument {
                        base_photo_path: None,
                        ..Default::default()
                    };
                    self.has_persisted_sidecar = false;
                    self.sidecar_load_error = None;
                    self.status_note = None;
                }
            }
            self.selected_layer_id = self.doc.layers.last().map(|l| l.id.clone());
            self.reset_history(tr("Initial State"));
            self.doc_dirty_since_save = false;
            self.clear_selection();
            self.clear_transient_gestures();
            self.crop_draft_uv = self.doc.canvas.crop_uv.unwrap_or([0.0, 0.0, 1.0, 1.0]);
            self.zoom = 1.0;
            self.pan = Vec2::ZERO;
            self.edit_mask_mode = false;
            self.quick_mask_mode = false;
            self.base_photo_path = photo_path;
            self.thumb_cache.clear();
            self.sync_sequence_counters();
        } else if self.doc.base_photo_path.is_none() && photo_path.is_some() {
            self.doc.base_photo_path = photo_path.clone();
            self.base_photo_path = photo_path;
        }

        let dims_changed = self.base_width != width || self.base_height != height;
        self.base_width = width;
        self.base_height = height;
        self.base_rgba8 = rgba8.into();
        self.base_revision = revision;
        self.renderer.bump_base_revision();
        self.dirty = true;
        self.tex_dirty = true;
        if dims_changed {
            self.quick_mask_dirty = true;
        }
        self.doc_revision = self.doc_revision.saturating_add(1);
    }

    /// Attaches an external or AI-generated [`ComposeLayerMask`] to the layer with `layer_id`.
    pub fn attach_mask_to_layer(&mut self, layer_id: &str, mask: ComposeLayerMask) {
        if let Some(idx) = self.doc.layers.iter().position(|l| l.id == layer_id) {
            self.commit_pending_undo();
            let name = self.doc.layers[idx].name.clone();
            self.doc.layers[idx].mask = Some(mask);
            self.push_history_entry(tr_format!("Attach Mask: {0}", name));
            self.status_note = Some(tr_format!("Attached mask to '{0}'", name));
        }
    }

    /// Converts an AI-generated mask into an active canvas selection.
    pub fn apply_ai_selection(&mut self, mask: ComposeLayerMask, kind: ComposeAiMaskKind) {
        if mask.width == 0 || mask.height == 0 {
            return;
        }
        let candidate = SelectionState {
            width: mask.width,
            height: mask.height,
            alpha_r8: Arc::unwrap_or_clone(mask.alpha_r8),
        };
        self.apply_selection_candidate(candidate);
        self.status_note = Some(tr_format!("{0} selection applied", tr(kind.label())));
    }

    /// Assigns a custom sky image path to a `SkyReplacement` layer.
    pub fn set_custom_sky_path_for_layer(&mut self, layer_id: &str, path: PathBuf) {
        let Some(idx) = self.doc.layers.iter().position(|l| l.id == layer_id) else {
            return;
        };
        if !matches!(
            self.doc.layers[idx].kind,
            ComposeLayerKind::SkyReplacement(_)
        ) {
            return;
        }
        self.commit_pending_undo();
        let fname = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        if let ComposeLayerKind::SkyReplacement(spec) = &mut self.doc.layers[idx].kind {
            spec.custom_sky_path = Some(path);
        }
        self.push_history_entry(tr_format!("Custom Sky: {0}", fname));
        self.status_note = Some(tr_format!("Loaded custom sky '{0}'", fname));
    }

    /// Assigns a `.cube` 3D LUT path to a `ColorLookup3D` adjustment layer.
    pub fn set_lut_path_for_layer(&mut self, layer_id: &str, path: PathBuf) {
        let Some(idx) = self.doc.layers.iter().position(|l| l.id == layer_id) else {
            return;
        };
        if !matches!(
            self.doc.layers[idx].kind,
            ComposeLayerKind::Adjustment(ComposeAdjustment::ColorLookup3D { .. })
        ) {
            return;
        }
        self.commit_pending_undo();
        let fname = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        if let ComposeLayerKind::Adjustment(ComposeAdjustment::ColorLookup3D { lut_path, .. }) =
            &mut self.doc.layers[idx].kind
        {
            *lut_path = Some(path);
        }
        self.push_history_entry(tr_format!("Load 3D LUT: {0}", fname));
        self.status_note = Some(tr_format!("Loaded 3D LUT '{0}'", fname));
    }

    pub fn document_revision(&self) -> u64 {
        self.doc_revision
    }

    /// Append the reviewed patches together. Existing group membership and
    /// selection masks do not affect their placement or the new history entry.
    pub fn apply_cross_frame_layers(&mut self, layers: Vec<ComposeLayer>, label: &str) {
        if layers.is_empty() {
            return;
        }
        self.commit_pending_undo();
        for mut layer in layers {
            layer.id = self.alloc_layer_id("burst");
            self.selected_layer_id = Some(layer.id.clone());
            self.doc.layers.push(layer);
        }
        self.edit_mask_mode = false;
        self.show_before_raw = false;
        self.push_history_entry(label);
        self.status_note = Some(label.to_owned());
    }

    /// Applies an external Content-Aware Fill result as a new top PixelLayer clipped to selection.
    pub fn apply_content_aware_fill_result(
        &mut self,
        mut filled_rgba8: Vec<u8>,
        width: u32,
        height: u32,
    ) {
        let expected = (width as usize).saturating_mul(height as usize) * 4;
        if width == 0 || height == 0 || filled_rgba8.len() != expected {
            return;
        }
        self.commit_pending_undo();
        if let Some(sel) = &self.selection {
            for y in 0..height as usize {
                let v = (y as f32 + 0.5) / height as f32;
                for x in 0..width as usize {
                    let u = (x as f32 + 0.5) / width as f32;
                    let w_sel = sample_selection_factor(Some(sel), u, v);
                    let idx = (y * width as usize + x) * 4;
                    filled_rgba8[idx + 3] =
                        f32_to_u8((f32::from(filled_rgba8[idx + 3]) / 255.0) * w_sel);
                }
            }
        }
        let id = self.alloc_layer_id("caf");
        let layer = make_layer(
            id.clone(),
            tr("Content-Aware Fill").to_owned(),
            ComposeLayerKind::PixelLayer {
                width,
                height,
                rgba8: Arc::new(filled_rgba8),
            },
        );
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr("Content-Aware Fill"));
        self.status_note = Some(tr("Applied Content-Aware Fill").to_owned());
    }

    /// Applies an AI Generative Fill result (1..=4 switchable variations) as a new non-destructive
    /// top `PixelLayer` clipped to the active selection and stored in `.rawrcomp`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_generative_fill_result(
        &mut self,
        prompt: String,
        negative_prompt: String,
        engine_label: String,
        steps: u32,
        guidance_scale: f32,
        width: u32,
        height: u32,
        raw_variants: Vec<(u64, Vec<u8>)>,
    ) {
        let expected = (width as usize).saturating_mul(height as usize) * 4;
        if width == 0 || height == 0 || raw_variants.is_empty() {
            return;
        }
        self.commit_pending_undo();

        let mut variants = Vec::with_capacity(raw_variants.len());
        for (seed, mut rgba8) in raw_variants {
            if rgba8.len() != expected {
                continue;
            }
            if let Some(sel) = &self.selection {
                for y in 0..height as usize {
                    let v = (y as f32 + 0.5) / height as f32;
                    for x in 0..width as usize {
                        let u = (x as f32 + 0.5) / width as f32;
                        let w_sel = sample_selection_factor(Some(sel), u, v);
                        let idx = (y * width as usize + x) * 4;
                        rgba8[idx + 3] = f32_to_u8((f32::from(rgba8[idx + 3]) / 255.0) * w_sel);
                    }
                }
            }
            variants.push(GenerativeFillVariant {
                seed,
                rgba8: Arc::new(rgba8),
            });
        }
        if variants.is_empty() {
            return;
        }

        let active_rgba8 = Arc::clone(&variants[0].rgba8);
        let trimmed = prompt.trim();
        let layer_name = if trimmed.is_empty() {
            tr("Generative Remove").to_owned()
        } else {
            let short: String = trimmed.chars().take(28).collect();
            if trimmed.chars().count() > 28 {
                format!("Gen Fill: {short}...")
            } else {
                format!("Gen Fill: {short}")
            }
        };
        let id = self.alloc_layer_id("genfill");
        let mut layer = make_layer(
            id.clone(),
            layer_name,
            ComposeLayerKind::PixelLayer {
                width,
                height,
                rgba8: active_rgba8,
            },
        );
        layer.generative_fill = Some(GenerativeFillLayerData {
            prompt,
            negative_prompt,
            engine_label,
            steps,
            guidance_scale,
            active_variant: 0,
            variants,
        });
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.gen_fill_seed = self.gen_fill_seed.wrapping_add(17);
        self.push_history_entry(tr("Generative Fill"));
        self.status_note = Some(tr("Applied Generative Fill").to_owned());
    }

    /// Adds a non-destructive Sky Replacement layer with an attached AI sky mask in one step.
    pub fn add_sky_replacement_layer(
        &mut self,
        preset: BuiltinSkyPreset,
        sky_mask: ComposeLayerMask,
    ) {
        self.commit_pending_undo();
        let id = self.alloc_layer_id("sky");
        let mut layer = make_layer(
            id.clone(),
            tr_format!("Sky: {0}", tr(preset.label())),
            ComposeLayerKind::SkyReplacement(SkyReplacementSpec {
                builtin_sky: preset,
                ..Default::default()
            }),
        );
        layer.mask = Some(sky_mask);
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr_format!("Add Sky: {0}", tr(preset.label())));
        self.status_note = Some(tr_format!("Added AI Sky: {0}", tr(preset.label())));
    }

    /// Adds an external image file as a non-destructive `ImageFile` layer.
    pub fn import_image_layer_from_path(&mut self, path: PathBuf) {
        self.commit_pending_undo();
        let name = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| tr("Image Layer").to_owned());
        let id = self.alloc_layer_id("img");
        let layer = make_layer(
            id.clone(),
            name.clone(),
            ComposeLayerKind::ImageFile { path },
        );
        self.insert_layer_above_selected(layer);
        self.selected_layer_id = Some(id);
        self.push_history_entry(tr_format!("Import Image: {0}", name));
        self.status_note = Some(tr_format!("Imported image layer '{0}'", name));
    }

    /// Imports decoded multi-layer PSD layers as editable [`ComposeLayerKind::PixelLayer`]s,
    /// preserving clipping masks (`clip_to_below`) and `fill_opacity`.
    pub fn import_decoded_psd_layers(
        &mut self,
        width: u32,
        height: u32,
        layers: Vec<PsdLayerInput>,
    ) {
        if layers.is_empty() || width == 0 || height == 0 {
            return;
        }
        self.commit_pending_undo();

        if self.base_rgba8.is_empty() || self.base_width == 0 || self.base_height == 0 {
            self.base_width = width;
            self.base_height = height;
            self.base_rgba8 =
                vec![0u8; (width as usize).saturating_mul(height as usize) * 4].into();
            self.renderer.bump_base_revision();
        }

        let imported_count = layers.len();
        let mut last_id = None;
        for (i, psd_layer) in layers.into_iter().enumerate() {
            let id = self.alloc_layer_id("psd");
            let blend_mode = BlendMode::ALL
                .iter()
                .copied()
                .find(|m| m.psd_key() == psd_layer.blend_mode_key)
                .unwrap_or(BlendMode::Normal);
            let name = if psd_layer.name.trim().is_empty() {
                tr_format!("PSD Layer {0}", i + 1)
            } else {
                psd_layer.name
            };
            let mask = psd_layer.mask_r8.map(|alpha_r8| {
                let mut m = ComposeLayerMask::new(width, height, alpha_r8);
                m.inverted = psd_layer.mask_inverted;
                m
            });
            let mut layer = make_layer(
                id.clone(),
                name,
                ComposeLayerKind::PixelLayer {
                    width,
                    height,
                    rgba8: Arc::new(psd_layer.rgba8),
                },
            );
            layer.visible = psd_layer.visible;
            layer.blend_mode = blend_mode;
            layer.opacity = (f32::from(psd_layer.opacity) / 255.0).clamp(0.0, 1.0);
            layer.fill_opacity = (f32::from(psd_layer.fill_opacity) / 255.0).clamp(0.0, 1.0);
            layer.clip_to_below = psd_layer.clipping;
            layer.mask = mask;
            self.doc.layers.push(layer);
            last_id = Some(id);
        }

        if let Some(id) = last_id {
            self.selected_layer_id = Some(id);
        }
        self.push_history_entry(tr_format!("Import PSD ({0} layers)", imported_count));
        self.status_note = Some(tr_format!("Imported {0} PSD layer(s)", imported_count));
    }

    /// Extracts full-canvas RGBA8 layers and flattened RGB8 preview for multi-layer PSD export.
    #[cfg(test)]
    pub fn render_layers_for_psd(
        &mut self,
    ) -> Option<(u32, u32, Vec<rawr_gpu::ComposePsdLayer>, Vec<u8>)> {
        if self.base_width == 0 || self.base_height == 0 || self.base_rgba8.is_empty() {
            return None;
        }
        let (out_w, out_h, layers, merged_rgb8) = self.renderer.render_layers_for_psd(
            &self.doc,
            &self.base_rgba8,
            self.base_width,
            self.base_height,
        );
        Some((out_w, out_h, layers, merged_rgb8))
    }

    /// Returns the latest flattened RGBA8 composite, re-compositing lazily if dirty.
    #[cfg(test)]
    pub fn current_composite_rgba8(
        &mut self,
        gpu: Option<(&rawr_gpu::wgpu::Device, &rawr_gpu::wgpu::Queue)>,
    ) -> Option<(u32, u32, Vec<u8>)> {
        if self.base_width == 0 || self.base_height == 0 || self.base_rgba8.is_empty() {
            return None;
        }
        self.ensure_composited(gpu);
        let (cw, ch) = self.composite_dims();
        Some((cw, ch, self.last_composite_rgba8.clone()))
    }

    /// Returns the flattened RGBA8 composite in uncropped base-image coordinates
    /// (treating `doc.canvas` as identity so Content-Aware Fill, Magic Wand, Color Range,
    /// Layer via Copy/Cut, and Frequency Separation align 1:1 with base-space layers and
    /// selections without double-cropping or double-straightening).
    pub fn current_uncropped_composite_rgba8(
        &mut self,
        gpu: Option<(&rawr_gpu::wgpu::Device, &rawr_gpu::wgpu::Queue)>,
    ) -> Option<(u32, u32, Vec<u8>)> {
        if self.base_width == 0 || self.base_height == 0 || self.base_rgba8.is_empty() {
            return None;
        }
        let out = self.renderer.render_document_uncropped_rgba8(
            &self.doc,
            &self.base_rgba8,
            self.base_width,
            self.base_height,
            gpu,
        );
        Some((out.width, out.height, out.rgba8))
    }

    /// Immediately frees GPU compute pipelines, decoded image cache, scratch textures,
    /// composite buffers, and cached preview/thumbnail textures.
    pub fn release_gpu_resources(&mut self) {
        self.renderer.release_gpu();
        self.renderer.clear_image_cache();
        self.preview_tex = None;
        self.quick_mask_tex = None;
        self.last_composite_rgba8.clear();
        self.last_composite_rgba8.shrink_to_fit();
        self.thumb_cache.clear();
        self.dirty = true;
        self.tex_dirty = true;
        self.quick_mask_dirty = true;
    }

    /// Resets transient Compose session state and frees CPU/GPU buffers immediately
    /// (e.g. when switching photos so megabytes of history and pixel buffers are released).
    pub fn clear_session_buffers(&mut self) {
        self.live_masks = Default::default();
        self.doc = ComposeDocument::default();
        self.selected_layer_id = self.doc.layers.first().map(|l| l.id.clone());
        self.history.clear();
        self.history
            .push((tr("Initial State").to_owned(), self.doc.clone()));
        self.history_cursor = 0;
        self.pending_undo = None;
        self.doc_dirty_since_save = false;
        self.clear_selection();
        self.clear_transient_gestures();
        self.crop_draft_uv = [0.0, 0.0, 1.0, 1.0];
        self.edit_mask_mode = false;
        self.quick_mask_mode = false;
        self.base_width = 0;
        self.base_height = 0;
        self.base_rgba8 = Default::default();
        self.base_revision = 0;
        self.base_photo_path = None;
        self.last_composite_width = 0;
        self.last_composite_height = 0;
        self.status_note = None;
        self.release_gpu_resources();
        self.renderer.bump_base_revision();
    }

    /// Bumps the renderer's SmartRawBase revision and marks the Compose preview dirty.
    pub fn invalidate_base_revision(&mut self) {
        self.renderer.bump_base_revision();
        self.dirty = true;
        self.tex_dirty = true;
    }
}
