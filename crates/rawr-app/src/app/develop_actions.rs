use super::RawrApp;
use super::color_proof::load_matrix;
use super::types::{AiCacheLayerKind, MAX_LOCAL_MASKS, MaskToolKind, ModelDownloadTarget};
use crate::develop_left_panel::{self, DevelopLeftOutput};
use crate::develop_panel::{self, ActiveCanvasTool, DevelopPanelOutput, DevelopTab};
use crate::i18n::tr;
use crate::theme;
use egui::{Context, Ui, vec2};
use rawr_color::Lut3D;
use rawr_core::{
    EditRecipe, LensProfileSource, LocalAdjustments, LocalMask, MaskCombineOp, SubMask,
};
use rawr_gpu::RawrGpuPipeline;
use rawr_optics::OpticsQuery;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

impl RawrApp {
    pub(super) fn develop_left(&mut self, ui: &mut Ui) {
        if self.decoded.is_none() {
            return;
        }
        let ctx = ui.ctx().clone();
        let active_thumb = self.selected.as_deref().and_then(|p| {
            self.thumbs
                .get_or_request(p, self.catalog.thumbnail_cache(), &ctx)
                .cloned()
        });
        let mut out = develop_left_panel::render_develop_left_panel(
            ui,
            &mut self.develop_state,
            &self.sidecar,
            &self.history_labels,
            self.history.cursor(),
            active_thumb.as_ref(),
            self.canvas.effective_zoom_ratio(),
            self.canvas.pan_normalized(),
            self.clipboard.is_some(),
        );
        if let Some(preset_id) = out.apply_auto_retouch.take() {
            self.start_auto_retouch_preset(&preset_id, &ctx);
        }
        if let Some(preset_id) = out.apply_user_adaptive_preset.take() {
            self.start_user_adaptive_preset(&preset_id, &ctx);
        }
        if let Some(preset_id) = out.delete_user_adaptive_preset.take() {
            self.delete_user_adaptive_preset_action(&preset_id);
        }
        self.left_panel_action(out);
    }

    pub(super) fn left_panel_action(&mut self, out: DevelopLeftOutput) {
        if let Some(z) = out.set_zoom {
            self.canvas.set_navigator_zoom(z);
        }
        if let Some(uv) = out.pan_to_normalized {
            self.canvas.pan_to_normalized(uv);
        }
        if let Some(preset) = out.apply_preset {
            self.apply_preset_with_base(preset);
        }
        if out.preset_amount_changed || out.preset_amount_committed {
            self.apply_preset_amount(out.preset_amount_committed);
        }
        if let Some((name, category)) = out.save_user_preset {
            self.save_user_preset_action(name, category);
        }
        if let Some(id) = out.delete_user_preset {
            self.delete_user_preset_action(&id);
        }
        if out.import_xmp_preset {
            self.pick_and_import_xmp_preset();
        }
        if out.import_preset_folder {
            self.pick_and_import_preset_folder();
        }
        if let Some(name) = out.create_snapshot_name {
            self.sidecar.add_snapshot(
                name,
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs(),
            );
            self.persist();
        }
        if let Some(recipe) = out.restore_recipe {
            self.recipe = recipe;
            self.reset_tool();
            self.commit_with_label(tr("Restore Snapshot"));
            self.gpu_dirty = true;
        }
        if (out.create_virtual_copy || out.switch_virtual_copy.is_some())
            && self.persist_sidecar_if_dirty().is_ok()
        {
            if let Some(id) = out.switch_virtual_copy {
                self.sidecar.active_copy_id = id;
            } else {
                self.sidecar.create_virtual_copy(tr_format!(
                    "Copy {0}",
                    self.sidecar.virtual_copies.len() + 1
                ));
            }
            self.reset_version();
            self.persist();
        }
        if let Some(idx) = out.jump_to_history {
            self.jump_to_history(idx);
        }
        if out.open_copy_settings {
            self.copy_paste_dialog.open_copy(self.clipboard_mask);
        }
        if out.paste_settings {
            self.paste();
        }
    }

    pub(super) fn inspector(&mut self, ui: &mut Ui) {
        let Some(img) = &self.decoded else { return };
        self.develop_state.active_photo_is_bayer = rawr_ai::is_bayer_decoded(img);
        let (hist, has_lut, has_dcp) = self
            .render_state
            .as_ref()
            .and_then(|rs| {
                let renderer = rs.renderer.read();
                let p = renderer.callback_resources.get::<RawrGpuPipeline>()?;
                Some((
                    p.histogram().clone(),
                    p.has_cube_lut(),
                    p.dcp_matrix().is_some(),
                ))
            })
            .unwrap_or_default();
        let optics_info = self.lens_db.inspect_match(
            &OpticsQuery::from_metadata(&img.metadata),
            &self.recipe.optics,
        );
        let tab = self.develop_state.active_tab;
        let tool = self.canvas.tool;
        self.develop_state.object_prompt_summary = self.canvas.object_prompt_summary();
        let draw = |ui: &mut Ui| {
            ui.spacing_mut().button_padding = vec2(6., 4.);
            ui.spacing_mut().item_spacing = vec2(6., 5.);
            develop_panel::render_develop_inspector(
                ui,
                &mut self.develop_state,
                &mut self.recipe,
                &mut self.sidecar,
                Some(&img.metadata),
                &hist,
                &mut self.overlays,
                &mut self.canvas.tool,
                has_lut,
                has_dcp,
                &self.lens_db,
                &optics_info,
                self.clipboard.is_some(),
            )
        };
        let out = if self.studio.settings.floating {
            let Some(out) = egui::Window::new(tr("Adjustments"))
                .id(egui::Id::unique("floating_develop"))
                .default_size(vec2(362., 620.))
                .min_width(336.)
                .show(ui.ctx(), draw)
                .and_then(|w| w.inner)
            else {
                return;
            };
            out
        } else {
            egui::Panel::right("develop")
                .default_size(362.)
                .size_range(336.0..=480.)
                .resizable(true)
                .frame(egui::Frame::new().fill(theme::BG_PANEL))
                .show(ui, draw)
                .inner
        };

        self.canvas.object_point_negative = self.develop_state.object_point_negative;
        if tab != self.develop_state.active_tab {
            // Tool shortcuts can select a new tool and its owning tab in one click.
            if self.canvas.tool == tool {
                self.canvas.tool = ActiveCanvasTool::PanZoom;
            }
            if self.develop_state.active_tab != DevelopTab::Masks {
                self.overlays.selected_mask_overlay = None;
                self.overlays.mask_backdrop = None;
                self.gpu_dirty = true;
            }
        }
        let ctx = ui.ctx().clone();
        self.panel_action(out, &ctx);
    }

    pub(super) fn panel_action(&mut self, a: DevelopPanelOutput, ctx: &Context) {
        self.last_ctx = Some(ctx.clone());
        self.handle_mask_inspection(&a, ctx);
        self.gpu_dirty |= a.changed || a.overlays_changed;
        if a.committed {
            if a.mask_commit.is_some()
                || self.recipe.masks.iter().any(|m| {
                    m.sub_masks
                        .iter()
                        .any(|s| s.subject_edges().is_some_and(|e| e.matte.is_some()))
                })
            {
                self.commit_interactive_mask(ctx, a.mask_commit);
            } else {
                self.commit();
            }
        }
        if a.curation_changed {
            let keywords_changed = self.selected.as_deref().is_some_and(|sel| {
                self.all
                    .iter()
                    .find(|e| e.path == sel)
                    .is_some_and(|e| e.keywords != self.sidecar.curation.keywords)
            });
            self.persist();
            self.refresh_after_curation_change(keywords_changed);
        }
        if a.load_lut_requested || a.load_dcp_requested {
            let lut = a.load_lut_requested;
            let (label, ext) = if lut {
                ("3D LUT", "cube")
            } else {
                (tr("Camera profile"), "dcp")
            };
            if let Some(path) = rfd::FileDialog::new().add_filter(label, &[ext]).pick_file() {
                let valid = if lut {
                    Lut3D::from_file(&path)
                        .map(|_| ())
                        .map_err(|e| e.to_string())
                } else {
                    load_matrix(&path).map(|_| ())
                };
                match valid {
                    Ok(()) => {
                        let name = Some(path.to_string_lossy().into_owned());
                        if lut {
                            self.recipe.lut_path = name;
                            self.gpu_lut = None;
                        } else {
                            self.recipe.dcp_path = name;
                            self.gpu_dcp = None;
                        }
                        self.commit();
                        self.gpu_dirty = true;
                    }
                    Err(e) => self.error = Some(e),
                }
            }
        }
        if a.clear_lut_requested || a.clear_dcp_requested {
            if a.clear_lut_requested {
                self.recipe.lut_path = None;
            }
            if a.clear_dcp_requested {
                self.recipe.dcp_path = None;
            }
            self.commit();
            self.gpu_dirty = true;
        }
        if let Some(name) = a.create_snapshot_name {
            self.sidecar.add_snapshot(
                name,
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs(),
            );
            self.persist();
        }
        if let Some(recipe) = a.restore_recipe {
            self.recipe = recipe;
            self.reset_tool();
            self.commit();
            self.gpu_dirty = true;
        }
        if (a.create_virtual_copy || a.switch_virtual_copy.is_some())
            && self.persist_sidecar_if_dirty().is_ok()
        {
            if let Some(id) = a.switch_virtual_copy {
                self.sidecar.active_copy_id = id;
            } else {
                self.sidecar.create_virtual_copy(tr_format!(
                    "Copy {0}",
                    self.sidecar.virtual_copies.len() + 1
                ));
            }
            self.reset_version();
            self.persist();
        }
        if a.copy_settings {
            self.clipboard = Some(self.recipe.clone());
        }
        if a.paste_settings {
            self.paste();
        }
        if a.sync_folder_settings {
            self.sync_folder();
        }
        if a.open_copy_settings_dialog {
            self.copy_paste_dialog.open_copy(self.clipboard_mask);
        }
        if a.open_paste_settings_dialog && self.clipboard.is_some() {
            self.copy_paste_dialog.open_paste(self.clipboard_mask);
        }
        if a.open_sync_folder_dialog {
            let count = self
                .all
                .iter()
                .filter(|e| Some(&e.path) != self.selected.as_ref())
                .count();
            self.copy_paste_dialog.open_sync(
                self.clipboard_mask,
                count,
                tr("current scope").to_owned(),
            );
        }
        if let Some(preset) = a.apply_preset {
            self.apply_preset_with_base(preset);
        }
        if a.preset_amount_changed || a.preset_amount_committed {
            self.apply_preset_amount(a.preset_amount_committed);
        }
        if let Some((name, category)) = a.save_user_preset {
            self.save_user_preset_action(name, category);
        }
        if let Some(id) = a.delete_user_preset {
            self.delete_user_preset_action(&id);
        }
        if a.import_xmp_preset {
            self.pick_and_import_xmp_preset();
        }
        if a.import_preset_folder {
            self.pick_and_import_preset_folder();
        }
        if a.auto_tone_requested {
            self.compute_auto_tone();
        }
        if a.reset_all_requested {
            self.reset_all_develop_settings();
        }
        if a.export_requested {
            self.open_export(false);
        }
        if a.reload_shaders_requested {
            self.reload();
        }
        if let Some((mask, sub)) = a.run_matting {
            self.start_matting(mask, sub, ctx);
        }
        if let Some(target) = a.generate_ai_mask {
            self.start_ai_mask(target, ctx);
        }
        if let Some(strength) = a.run_ai_denoise {
            self.start_ai_denoise(strength, ctx);
        }
        if a.cancel_ai_job {
            self.cancel_ai_job();
        }
        if let Some((kind, tier)) = a.download_ai_model {
            self.start_model_downloads(vec![ModelDownloadTarget::Catalog(kind, tier)], ctx);
        }
        if let Some(tier) = a.download_all_mask_models {
            self.start_download_all_mask_models(tier, ctx);
        }
        if let Some(id) = a.download_denoise_model {
            self.start_model_downloads(vec![ModelDownloadTarget::Denoise(id)], ctx);
        }
        if let Some(id) = a.download_gen_fill_model {
            self.start_model_downloads(vec![ModelDownloadTarget::GenerativeFill(id)], ctx);
        }
        if a.cancel_ai_download {
            self.cancel_model_downloads();
        }
        if let Some((kind, tier)) = a.import_ai_model {
            self.import_local_model(kind, tier);
        }
        if let Some(id) = a.import_denoise_model {
            self.import_local_denoise_model(id);
        }
        if let Some((kind, tier)) = a.delete_ai_model {
            self.delete_ai_model(kind, tier);
        }
        if let Some(id) = a.delete_denoise_model {
            self.delete_denoise_model(id);
        }
        if let Some(id) = a.delete_gen_fill_model {
            self.delete_generative_fill_model(id, ctx);
        }
        if a.load_lensfun_dir_requested {
            self.import_lens_profile_file();
        }
        if a.load_lcp_file_requested {
            self.pick_custom_lcp_file();
        }
        if a.clear_lcp_file_requested {
            self.recipe.optics.custom_lcp_path = None;
            if self.recipe.optics.profile_source == LensProfileSource::CustomLcp {
                self.recipe.optics.profile_source = LensProfileSource::Auto;
            }
            self.commit();
            self.gpu_dirty = true;
        }
        if a.update_lensfun_db_requested {
            self.start_lensfun_db_update(ctx);
        }
        if a.generate_lens_blur_depth {
            self.start_lens_blur_depth(ctx);
        }
        if let Some(action) = a.relight {
            self.start_relight(action, ctx);
        }
        if a.map_existing_light {
            self.start_light_mapping(ctx);
        }
        if a.open_history_branches {
            self.open_history_branches(ctx);
        }
        if a.open_atmosphere {
            self.open_atmosphere(ctx);
        }
        if let Some(replace) = a.edit_object {
            self.open_object_edit(ctx, replace);
        }
        if a.run_auto_upright {
            self.run_auto_upright();
        }
        if a.solve_guided_upright {
            self.run_guided_upright_solver();
        }
        if let Some(part) = a.generate_people_mask {
            self.start_people_part_mask(part, ctx);
        }
        if let Some(preset_id) = a.apply_auto_retouch {
            self.start_auto_retouch_preset(&preset_id, ctx);
        }
        if let Some(preset_id) = a.apply_user_adaptive_preset {
            self.start_user_adaptive_preset(&preset_id, ctx);
        }
        if let Some(name) = a.save_user_adaptive_preset {
            self.save_user_adaptive_preset_action(name);
        }
        if let Some(id) = a.delete_user_adaptive_preset {
            self.delete_user_adaptive_preset_action(&id);
        }
        if a.scan_portrait_people {
            self.start_scan_portrait_people(ctx);
        }
        if a.update_stale_ai_masks {
            self.start_update_stale_ai_masks(ctx);
        }
        if a.run_auto_blemish_spots {
            self.start_auto_blemish_spots(ctx);
        }
        if a.suite_amount_changed || a.suite_amount_committed {
            self.apply_suite_amount(a.suite_amount_committed);
        }
        if a.run_super_resolution {
            self.start_super_resolution(ctx);
        }
        if let Some(strength) = a.run_remove_reflections {
            self.start_remove_reflections(strength, ctx);
        }
        if a.run_remove_bg_people {
            self.start_remove_bg_people(ctx);
        }
        if a.toggle_reference_view {
            self.toggle_reference_view();
        }
        if a.toggle_edr_window {
            self.toggle_edr_window();
        }
        if a.undo_object_prompt && self.canvas.undo_last_object_prompt() {
            if let Some(action) = self.canvas.current_object_prompt_action(true) {
                self.handle_canvas_action(action, ctx);
            } else {
                self.active_object_prompt_mask_id = None;
                self.queued_object_prompt = None;
            }
        }
        if a.clear_object_prompt {
            self.canvas.clear_object_prompt();
            self.active_object_prompt_mask_id = None;
            self.queued_object_prompt = None;
        }
        if let Some(enable) = a.toggle_ai_denoise_layer {
            if enable {
                self.spawn_toggle_ai_layer_on(AiCacheLayerKind::Denoise, ctx);
            } else {
                self.sidecar.ai_enhance.denoise_enabled = false;
                if self.try_persist().is_ok() {
                    self.error = None;
                    self.status_banner =
                        Some(tr("AI Denoise layer disabled (showing active base).").to_owned());
                }
                self.request_resolve_active_ai_layer(ctx);
            }
        }
        if a.clear_ai_denoise_layer {
            self.clear_owned_ai_layer(AiCacheLayerKind::Denoise, ctx);
        }
        if let Some(enable) = a.toggle_ai_remove_layer {
            if enable {
                self.spawn_toggle_ai_layer_on(AiCacheLayerKind::Remove, ctx);
            } else {
                self.sidecar.ai_enhance.remove_enabled = false;
                if self.try_persist().is_ok() {
                    self.error = None;
                    self.status_banner = Some(tr("AI Remove layer disabled.").to_owned());
                }
                self.request_resolve_active_ai_layer(ctx);
            }
        }
        if a.clear_ai_remove_layer {
            self.clear_owned_ai_layer(AiCacheLayerKind::Remove, ctx);
        }
        if let Some(enable) = a.toggle_ai_super_res_layer {
            if enable {
                self.spawn_toggle_ai_layer_on(AiCacheLayerKind::SuperRes, ctx);
            } else {
                self.sidecar.ai_enhance.super_res_enabled = false;
                if self.try_persist().is_ok() {
                    self.error = None;
                    self.status_banner = Some(tr("AI Super-Res 2x layer disabled.").to_owned());
                }
                self.request_resolve_active_ai_layer(ctx);
            }
        }
        if a.clear_ai_super_res_layer {
            self.clear_owned_ai_layer(AiCacheLayerKind::SuperRes, ctx);
        }
        if a.save_enhanced_dng_requested {
            if self.pending_dng_export.is_some() {
                self.status_banner =
                    Some(tr("Enhanced DNG export already in progress...").to_owned());
            } else {
                let stem = self
                    .selected
                    .as_deref()
                    .and_then(Path::file_stem)
                    .and_then(|s| s.to_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("photo");
                let default_name = format!("{stem}-Enhanced.dng");
                let mut dlg = rfd::FileDialog::new()
                    .set_title(tr("Save Enhanced Linear DNG"))
                    .add_filter(tr("Adobe Linear DNG"), &["dng"])
                    .set_file_name(&default_name);
                if let Some(parent) = self.selected.as_deref().and_then(Path::parent) {
                    dlg = dlg.set_directory(parent);
                }
                if let Some(out_path) = dlg.save_file() {
                    self.save_enhanced_dng_to_path(&out_path, ctx);
                }
            }
        }
    }

    pub(super) fn compute_auto_tone(&mut self) {
        if self.selected.is_none() && self.decoded.is_none() {
            return;
        }
        let luma_hist = self.render_state.as_ref().and_then(|rs| {
            let renderer = rs.renderer.read();
            let p = renderer.callback_resources.get::<RawrGpuPipeline>()?;
            let hist = p.histogram();
            (hist.total_pixels > 0).then_some(hist.luma)
        });
        apply_auto_tone_to_recipe(&mut self.recipe, luma_hist.as_ref());
        self.commit_with_label(tr("Auto Tone"));
        self.gpu_dirty = true;
        self.status_banner = Some(tr_format!(
            "Auto Tone applied (Exposure {0} EV, Contrast {1}).",
            format_args!("{:+.2}", self.recipe.exposure),
            format_args!("{:+.0}", self.recipe.contrast)
        ));
    }

    pub(super) fn reset_all_develop_settings(&mut self) {
        if self.selected.is_none() && self.decoded.is_none() {
            return;
        }
        self.clear_active_preset();
        self.recipe.reset_adjustments();
        self.reset_tool();
        self.commit_with_label(tr("Reset All Settings"));
        self.gpu_dirty = true;
        self.status_banner = Some(tr("All develop settings have been reset.").into());
    }

    pub(super) fn activate_mask_tool(&mut self, kind: MaskToolKind) {
        if self.selected.is_none() && self.decoded.is_none() {
            return;
        }
        self.develop_state.active_tab = DevelopTab::Masks;
        let make_submask = |k: MaskToolKind| match k {
            MaskToolKind::Brush => SubMask::Brush {
                dabs: Vec::new(),
                auto_mask: false,
                op: MaskCombineOp::Add,
            },
            MaskToolKind::Linear => SubMask::LinearGradient {
                start: [0.5, 0.2],
                end: [0.5, 0.8],
                op: MaskCombineOp::Add,
            },
            MaskToolKind::Radial => SubMask::RadialGradient {
                center: [0.5, 0.5],
                radius: [0.3, 0.3],
                feather: 0.5,
                angle_rad: 0.0,
                invert_inner: false,
                op: MaskCombineOp::Add,
            },
        };
        let matches_kind = |sub: &SubMask, k: MaskToolKind| {
            matches!(
                (sub, k),
                (SubMask::Brush { .. }, MaskToolKind::Brush)
                    | (SubMask::LinearGradient { .. }, MaskToolKind::Linear)
                    | (SubMask::RadialGradient { .. }, MaskToolKind::Radial)
            )
        };

        let mask_idx = match self.develop_state.selected_mask {
            Some(i) if i < self.recipe.masks.len() => i,
            _ => {
                if self.recipe.masks.len() >= MAX_LOCAL_MASKS {
                    self.error = Some(tr_format!(
                        "Maximum of {0} local masks reached.",
                        MAX_LOCAL_MASKS
                    ));
                    return;
                }
                let idx = self.recipe.masks.len();
                let base_name = match kind {
                    MaskToolKind::Brush => "Brush Mask",
                    MaskToolKind::Linear => "Linear Gradient",
                    MaskToolKind::Radial => "Radial Gradient",
                };
                self.recipe.masks.push(LocalMask {
                    id: LocalMask::fresh_id(),
                    name: format!("{base_name} {}", idx + 1),
                    enabled: true,
                    inverted: false,
                    opacity: 1.0,
                    sub_masks: vec![make_submask(kind)],
                    sub_mask_inverted: Vec::new(),
                    raster_feather: 0.0,
                    raster_expand: 0.0,
                    auto_group: None,
                    ai_stale: false,
                    base_adjustments: None,
                    adjustments: LocalAdjustments::default(),
                });
                self.develop_state.selected_mask = Some(idx);
                self.develop_state.active_submask = 0;
                self.commit();
                self.gpu_dirty = true;
                idx
            }
        };

        let sub_idx = if let Some(pos) = self.recipe.masks[mask_idx]
            .sub_masks
            .iter()
            .position(|s| matches_kind(s, kind))
        {
            pos
        } else {
            self.recipe.masks[mask_idx]
                .sub_masks
                .push(make_submask(kind));
            self.commit();
            self.gpu_dirty = true;
            self.recipe.masks[mask_idx].sub_masks.len() - 1
        };

        self.develop_state.selected_mask = Some(mask_idx);
        self.develop_state.active_submask = sub_idx;
        self.overlays.selected_mask_overlay = Some(mask_idx);
        self.canvas.tool = match kind {
            MaskToolKind::Brush => ActiveCanvasTool::MaskBrush {
                mask_idx,
                radius: self.develop_state.brush_radius,
                feather: self.develop_state.brush_feather,
                flow: self.develop_state.brush_flow,
            },
            MaskToolKind::Linear => ActiveCanvasTool::MaskLinear(mask_idx),
            MaskToolKind::Radial => ActiveCanvasTool::MaskRadial(mask_idx),
        };
    }

    pub(super) fn mask_overlay(&mut self) {
        self.overlays.selected_mask_overlay =
            if self.overlays.selected_mask_overlay.is_some() || self.recipe.masks.is_empty() {
                None
            } else {
                Some(
                    self.develop_state
                        .selected_mask
                        .unwrap_or_default()
                        .min(self.recipe.masks.len() - 1),
                )
            };
    }
}

pub(super) fn apply_auto_tone_to_recipe(recipe: &mut EditRecipe, luma_hist: Option<&[u32; 256]>) {
    if let Some(luma) = luma_hist {
        let total: u64 = luma.iter().map(|&c| u64::from(c)).sum();
        if total > 0 {
            let percentile = |target_frac: f64| -> f32 {
                let threshold = (total as f64 * target_frac).max(1.0) as u64;
                let mut acc = 0u64;
                for (i, &count) in luma.iter().enumerate() {
                    acc += u64::from(count);
                    if acc >= threshold {
                        return i as f32 / 255.0;
                    }
                }
                1.0
            };
            let p02 = percentile(0.02);
            let p50 = percentile(0.50);
            let p98 = percentile(0.98);
            let spread = (p98 - p02).clamp(0.05, 1.0);

            let exp_step = (0.48 - p50) * 2.8;
            let raw_exp = (recipe.exposure + exp_step).clamp(-1.5, 1.5);
            recipe.exposure = (raw_exp * 20.0).round() / 20.0;

            let contrast = ((0.68 - spread).clamp(0.0, 0.4) * 30.0 + 10.0).clamp(10.0, 22.0);
            recipe.contrast = contrast.round();

            let highlights = if p98 > 0.82 {
                (-(p98 - 0.80) * 125.0).clamp(-25.0, 0.0)
            } else {
                -10.0
            };
            recipe.highlights = highlights.round();

            let shadows = if p02 < 0.18 {
                ((0.20 - p02) * 100.0 + 15.0).clamp(15.0, 35.0)
            } else {
                18.0
            };
            recipe.shadows = shadows.round();

            let whites = ((0.96 - p98).max(0.0) * 80.0 + 5.0).clamp(5.0, 20.0);
            recipe.whites = whites.round();

            let blacks = (-p02 * 60.0).clamp(-15.0, 0.0);
            recipe.blacks = blacks.round();

            recipe.vibrance = 10.0;
            return;
        }
    }

    // Balanced neutral dynamic-range recovery fallback (headless or no GPU histogram yet)
    recipe.exposure = 0.20;
    recipe.contrast = 14.0;
    recipe.highlights = -18.0;
    recipe.shadows = 24.0;
    recipe.whites = 10.0;
    recipe.blacks = -8.0;
    recipe.vibrance = 10.0;
}
