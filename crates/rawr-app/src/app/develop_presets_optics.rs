use super::RawrApp;
use super::color_proof::sample_decoded_image_rgb_at_uv;
use super::types::SpeedEditParam;
use crate::canvas::{self, CanvasAction};
use crate::develop_panel::{ActiveCanvasTool, DevelopPanelState, TatTarget};
use crate::i18n::tr;
use crate::library_view::WorkspaceMode;
use egui::Context;
use rawr_core::{CopySyncMask, EditRecipe, LensProfileSource, Preset};
use rawr_gpu::RawrGpuPipeline;
use rawr_optics::{LensDatabase, UprightLine, download_lensfun_database};
use std::path::PathBuf;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

#[cfg(test)]
use std::path::Path;

fn average_color_sample(patch: &rawr_gpu::ColorPatch) -> [f32; 3] {
    let mut sum = [0.0f64; 3];
    for row in &patch[2..7] {
        for pixel in &row[2..7] {
            for (acc, &channel) in sum.iter_mut().zip(pixel) {
                *acc += f64::from(channel) / 65535.0;
            }
        }
    }
    sum.map(|v| (v / 25.) as f32)
}

impl RawrApp {
    pub(super) fn reload_presets(&mut self) {
        self.develop_state.presets = rawr_core::all_presets(&self.presets_dir);
        self.develop_state.user_adaptive_presets =
            rawr_core::load_user_adaptive_presets(&self.presets_dir);
        self.sync_preset_name_lists();
    }

    pub(super) fn sync_preset_name_lists(&mut self) {
        let names: Vec<String> = self
            .develop_state
            .presets
            .iter()
            .map(|p| p.name.clone())
            .collect();
        self.library_view_state
            .available_preset_names
            .clone_from(&names);
        self.tether_state.available_preset_names = names;
    }

    pub(super) fn reload_metadata_presets(&mut self) {
        let mut presets = rawr_core::builtin_metadata_presets();
        let user_dir = self.data_dir.join("metadata_presets");
        presets.extend(rawr_core::load_user_metadata_presets(&user_dir));
        self.library_view_state.metadata_presets = presets;
    }

    fn make_user_preset_id(&self, name: &str) -> String {
        let mut slug = String::new();
        let mut prev_sep = false;
        for ch in name.chars() {
            if ch.is_ascii_alphanumeric() {
                slug.push(ch.to_ascii_lowercase());
                prev_sep = false;
            } else if !slug.is_empty() && !prev_sep {
                slug.push('_');
                prev_sep = true;
            }
        }
        let slug = slug.trim_matches('_');
        let base = if slug.is_empty() {
            "user_preset".to_owned()
        } else {
            format!("user_{slug}")
        };
        if !self.develop_state.presets.iter().any(|p| p.id == base) {
            return base;
        }
        let mut suffix = 2usize;
        loop {
            let candidate = format!("{base}_{suffix}");
            if !self.develop_state.presets.iter().any(|p| p.id == candidate) {
                return candidate;
            }
            suffix += 1;
        }
    }

    pub(super) fn import_presets_from_paths(&mut self, paths: &[PathBuf]) {
        if paths.is_empty() {
            return;
        }
        let report = rawr_core::import_presets_from_paths(paths, &self.presets_dir);
        self.reload_presets();
        let ok_count = report.imported.len();
        let adaptive_count = report.imported_adaptive.len();
        let total_ok = ok_count + adaptive_count;
        let fail_count = report.failed.len();

        if total_ok > 0 {
            self.error = None;
            self.status_banner = Some(if adaptive_count > 0 && ok_count == 0 && fail_count == 0 {
                if adaptive_count == 1 {
                    let p = &report.imported_adaptive[0];
                    tr_format!(
                        "Imported Adaptive preset \"{0}\" ({1} semantic mask layers).",
                        p.name,
                        p.layers.len()
                    )
                } else {
                    tr_format!("Imported {0} Adaptive Portrait presets.", adaptive_count)
                }
            } else if ok_count == 1 && adaptive_count == 0 && fail_count == 0 {
                let p = &report.imported[0];
                tr_format!("Imported preset \"{0}\" ({1}).", p.name, p.category)
            } else if fail_count == 0 {
                if adaptive_count > 0 {
                    tr_format!(
                        "Imported {0} presets + {1} adaptive preset(s).",
                        ok_count,
                        adaptive_count
                    )
                } else {
                    tr_format!("Imported {0} presets.", ok_count)
                }
            } else {
                tr_format!(
                    "Imported {0} preset(s) ({1} skipped).",
                    ok_count,
                    fail_count
                )
            });
        } else if fail_count > 0 {
            let first_err = &report.failed[0].1;
            self.error = Some(if fail_count == 1 {
                tr_format!("Failed to import preset: {0}", first_err)
            } else {
                tr_format!(
                    "Failed to import {0} preset files ({1})",
                    fail_count,
                    first_err
                )
            });
        } else {
            self.error = None;
            self.status_banner = Some(tr("No .xmp, .lrtemplate, or .json presets found.").into());
        }
    }

    #[cfg(test)]
    pub(super) fn import_xmp_preset_from_path(&mut self, path: &Path) {
        self.import_presets_from_paths(&[path.to_path_buf()]);
    }

    pub(super) fn save_user_preset_action(&mut self, name: String, category: String) {
        let id = self.make_user_preset_id(&name);
        let preset = Preset {
            id,
            name: name.clone(),
            category,
            built_in: false,
            recipe: self.recipe.clone(),
            mask: CopySyncMask::default(),
        };
        match rawr_core::save_user_preset(&self.presets_dir, &preset) {
            Ok(_) => {
                self.error = None;
                self.reload_presets();
                self.status_banner = Some(tr_format!("Saved preset \"{0}\".", name));
            }
            Err(e) => self.error = Some(tr_format!("Failed to save preset: {0}", e)),
        }
    }

    pub(super) fn delete_user_preset_action(&mut self, id: &str) {
        match rawr_core::delete_user_preset(&self.presets_dir, id) {
            Ok(_) => {
                if self.develop_state.active_preset_id.as_deref() == Some(id) {
                    self.active_preset_base = None;
                    self.develop_state.active_preset_id = None;
                }
                self.error = None;
                self.reload_presets();
                self.status_banner = Some(tr("Deleted user preset.").into());
            }
            Err(e) => self.error = Some(tr_format!("Failed to delete preset: {0}", e)),
        }
    }

    pub(super) fn pick_and_import_xmp_preset(&mut self) {
        if let Some(paths) = rfd::FileDialog::new()
            .set_title(tr("Import Presets (.xmp, .lrtemplate, .zip, .json)"))
            .add_filter(
                tr("RAWr & XMP Presets"),
                &["xmp", "lrtemplate", "zip", "json"],
            )
            .add_filter(tr("XMP Develop Preset"), &["xmp"])
            .add_filter(tr("Legacy Template Preset"), &["lrtemplate"])
            .add_filter(tr("Preset Pack (.zip)"), &["zip"])
            .add_filter(tr("rawr JSON Preset"), &["json"])
            .pick_files()
        {
            self.import_presets_from_paths(&paths);
        }
    }

    pub(super) fn pick_and_import_preset_folder(&mut self) {
        if let Some(dir) = rfd::FileDialog::new()
            .set_title(tr("Import Preset Folder / Pack"))
            .pick_folder()
        {
            self.import_presets_from_paths(&[dir]);
        }
    }

    pub(super) fn apply_preset_with_base(&mut self, preset: Preset) {
        let base = self
            .active_preset_base
            .as_ref()
            .map(|(b, _)| b.clone())
            .unwrap_or_else(|| self.recipe.clone());
        self.develop_state.preset_amount = 1.0;
        let mut next = base.clone();
        preset.apply_to_with_amount(&mut next, 1.0);
        self.active_preset_base = Some((base, preset.clone()));
        self.develop_state.active_preset_id = Some(preset.id.clone());
        self.recipe = next;
        self.commit_with_label_preserving_preset(tr_format!("Preset: {0}", preset.name));
        self.gpu_dirty = true;
    }

    pub(super) fn apply_preset_amount(&mut self, commit: bool) {
        if let Some((base, preset)) = self.active_preset_base.clone() {
            let mut next = base;
            preset.apply_to_with_amount(&mut next, self.develop_state.preset_amount);
            self.recipe = next;
            self.gpu_dirty = true;
            if commit {
                let pct = (self.develop_state.preset_amount * 100.0).round();
                self.commit_with_label_preserving_preset(tr_format!(
                    "Preset: {0} ({1}%)",
                    preset.name,
                    format_args!("{:.0}", pct)
                ));
            }
        }
    }

    pub(super) fn run_auto_upright(&mut self) {
        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            self.error = Some(tr("No developed image available for Auto Upright.").into());
            return;
        };
        let sol = rawr_optics::detect_auto_upright(&rgba16, w, h);
        self.recipe.geometry.straighten_deg = sol.straighten_deg;
        self.recipe.geometry.perspective_v = sol.vertical_perspective;
        self.commit_with_label(tr("Auto Upright"));
        self.gpu_dirty = true;
        self.status_banner = Some(tr_format!(
            "Auto Upright: Straighten {0} deg, Vertical {1}",
            format_args!("{:+.1}", sol.straighten_deg),
            format_args!("{:+.0}", sol.vertical_perspective)
        ));
    }

    pub(super) fn run_guided_upright_solver(&mut self) {
        if self.recipe.geometry.upright_guides.len() < 2 {
            self.status_banner =
                Some(tr("Draw 2-4 reference lines along straight architectural edges").into());
            return;
        }
        let lines: Vec<UprightLine> = self
            .recipe
            .geometry
            .upright_guides
            .iter()
            .map(|g| UprightLine {
                start: g.start,
                end: g.end,
            })
            .collect();
        let sol = rawr_optics::solve_guided_upright(&lines);
        self.recipe.geometry.straighten_deg = sol.straighten_deg;
        self.recipe.geometry.perspective_v = sol.vertical_perspective;
        self.recipe.geometry.perspective_h = sol.horizontal_perspective;
        self.commit_with_label(tr("Guided Upright"));
        self.gpu_dirty = true;
        self.status_banner = Some(tr_format!(
            "Guided Upright: Straighten {0} deg, V {1}, H {2}",
            format_args!("{:+.1}", sol.straighten_deg),
            format_args!("{:+.0}", sol.vertical_perspective),
            format_args!("{:+.0}", sol.horizontal_perspective)
        ));
    }

    pub(super) fn toggle_reference_view(&mut self) {
        self.develop_state.reference_view_active = !self.develop_state.reference_view_active;
        if self.develop_state.reference_view_active && self.reference_photo.is_none() {
            self.reference_photo = self
                .entries
                .iter()
                .find(|e| Some(&e.path) != self.selected.as_ref() && !e.is_video)
                .map(|e| e.path.clone())
                .or_else(|| self.selected.clone());
        }
    }

    pub(super) fn apply_updated_lens_db(&mut self, db: Arc<LensDatabase>) {
        self.develop_state.lensfun_profile_count = db.lens_count();
        self.lens_db = Arc::clone(&db);
        if let Some(rs) = &self.render_state
            && let Some(p) = rs
                .renderer
                .write()
                .callback_resources
                .get_mut::<RawrGpuPipeline>()
        {
            p.set_lens_db(db);
        }
        self.gpu_dirty = true;
    }

    pub(super) fn import_lens_profile_file(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter(
                tr("Lens Profiles (Lensfun XML / Adobe LCP)"),
                &["xml", "lcp"],
            )
            .pick_file()
        else {
            return;
        };
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let target_subdir = if ext == "lcp" {
            self.profiles_dir.join("lcp")
        } else {
            self.profiles_dir.join("lensfun")
        };
        if let Err(e) = std::fs::create_dir_all(&target_subdir) {
            self.error = Some(tr_format!("Could not create profiles directory: {0}", e));
            return;
        }
        let Some(fname) = path.file_name() else {
            return;
        };
        let dest = target_subdir.join(fname);
        if let Err(e) = std::fs::copy(&path, &dest) {
            self.error = Some(tr_format!("Failed to copy lens profile: {0}", e));
            return;
        }
        let reloaded = Arc::new(LensDatabase::load_with_user_dirs(Some(&self.profiles_dir)));
        self.apply_updated_lens_db(reloaded);
        if ext == "lcp" {
            self.recipe.optics.custom_lcp_path = Some(dest.to_string_lossy().into_owned());
            self.commit();
        }
        self.error = None;
        self.status_banner = Some(tr_format!(
            "Imported lens profile {0} ({1} cameras, {2} lenses).",
            fname.to_string_lossy(),
            self.lens_db.camera_count(),
            self.lens_db.lens_count()
        ));
    }

    pub(super) fn pick_custom_lcp_file(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter(tr("Adobe Lens Profile (.lcp)"), &["lcp"])
            .pick_file()
        else {
            return;
        };
        match rawr_optics::LcpProfile::load_file(&path) {
            Ok(prof) => {
                self.recipe.optics.custom_lcp_path = Some(path.to_string_lossy().into_owned());
                self.recipe.optics.profile_source = LensProfileSource::CustomLcp;
                self.commit();
                self.gpu_dirty = true;
                self.error = None;
                self.status_banner =
                    Some(tr_format!("Loaded Adobe .lcp profile: {0}", prof.lens_name));
            }
            Err(e) => {
                self.error = Some(e);
            }
        }
    }

    pub(super) fn start_lensfun_db_update(&mut self, ctx: &Context) {
        if self.pending_lensfun_update.is_some() {
            return;
        }
        self.develop_state.lensfun_updating = true;
        let profiles_dir = self.profiles_dir.clone();
        let lensfun_dir = profiles_dir.join("lensfun");
        let (tx, rx) = mpsc::channel();
        self.pending_lensfun_update = Some(rx);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let res = download_lensfun_database(&lensfun_dir).map(|summary| {
                let db = LensDatabase::load_with_user_dirs(Some(&profiles_dir));
                (summary, db)
            });
            let _ = tx.send(res);
            ctx.request_repaint();
        });
    }

    pub(super) fn handle_speed_edit(&mut self, ctx: &Context, canvas_hovered: bool) {
        let held_param = if self.any_modal_open() || ctx.egui_wants_keyboard_input() {
            None
        } else {
            ctx.input(|i| {
                if i.modifiers.command || i.modifiers.ctrl || i.modifiers.alt || i.modifiers.shift {
                    return None;
                }
                if let Some(active) = self.speed_edit.active_param
                    && i.key_down(active.key())
                {
                    return Some(active);
                }
                SpeedEditParam::ALL
                    .into_iter()
                    .find(|p| i.key_down(p.key()))
            })
        };

        if let Some(prev) = self.speed_edit.active_param
            && held_param != Some(prev)
        {
            if self.speed_edit.dirty {
                self.commit();
                self.speed_edit.dirty = false;
            } else if prev == SpeedEditParam::Temperature && self.mode == WorkspaceMode::Develop {
                self.canvas.tool = if self.canvas.tool == ActiveCanvasTool::WbEyedropper {
                    ActiveCanvasTool::PanZoom
                } else {
                    ActiveCanvasTool::WbEyedropper
                };
            } else if prev == SpeedEditParam::Shadows && self.mode == WorkspaceMode::Develop {
                self.toggle_soft_proof();
            }
            self.speed_edit.active_param = held_param;
        }

        if let Some(param) = held_param {
            self.speed_edit.active_param = Some(param);
            if canvas_hovered {
                self.canvas.suppress_scroll_zoom = true;
                let scroll_steps: f32 = ctx.input(|i| {
                    let mut steps = 0.0f32;
                    for ev in &i.events {
                        if let egui::Event::MouseWheel { unit, delta, .. } = ev {
                            steps += match unit {
                                egui::MouseWheelUnit::Line => delta.y,
                                egui::MouseWheelUnit::Page => delta.y * 3.0,
                                egui::MouseWheelUnit::Point => delta.y / 30.0,
                            };
                        }
                    }
                    steps
                });
                if scroll_steps.abs() > 1e-5 {
                    if param.apply_scroll(&mut self.recipe, scroll_steps) {
                        self.gpu_dirty = true;
                        self.speed_edit.dirty = true;
                    }
                    self.speed_edit.toast_text = Some(param.toast_text(&self.recipe));
                    self.speed_edit.toast_until =
                        Some(Instant::now() + Duration::from_millis(1200));
                }
            } else {
                self.canvas.suppress_scroll_zoom = false;
            }
        } else {
            self.canvas.suppress_scroll_zoom = false;
        }
    }

    fn sample_active_rgb_at_uv(&mut self, uv: [f32; 2]) -> Option<[f32; 3]> {
        self.sample_photo(uv, None)
    }

    /// The hover readout and committed edit use the same clamped 5x5 sample.
    /// Only explicit actions may wait for a tile. Hover retries on the next frame.
    pub(super) fn sample_photo(
        &mut self,
        uv: [f32; 2],
        hover: Option<(&Context, egui::Pos2)>,
    ) -> Option<[f32; 3]> {
        use crate::widgets::eyedropper::{self, SampleArea};
        use std::task::Poll;

        let mut patch = None;
        if let Some(rs) = &self.render_state
            && let Some(p) = rs
                .renderer
                .read()
                .callback_resources
                .get::<RawrGpuPipeline>()
        {
            match p.sample_color_patch(
                &rs.device,
                &rs.queue,
                &mut self.tat_sample_cache,
                uv,
                hover.is_none(),
            ) {
                Poll::Pending => {
                    if let Some((ctx, _)) = hover {
                        ctx.request_repaint();
                    }
                    return None;
                }
                Poll::Ready(pixels) => patch = pixels,
            }
        }
        let rgb = match &patch {
            Some(pixels) => average_color_sample(pixels),
            None => sample_decoded_image_rgb_at_uv(self.decoded.as_deref()?, uv)?,
        };
        if let Some((ctx, pos)) = hover {
            let rgba8 = |[r, g, b]: [f32; 3]| {
                let byte = |v: f32| (v.clamp(0., 1.) * 255.).round() as u8;
                [byte(r), byte(g), byte(b), 255]
            };
            let pixels = patch.map(|rows| {
                rows.map(|row| row.map(|pixel| rgba8(pixel.map(|v| f32::from(v) / 65535.))))
            });
            eyedropper::paint(
                ctx,
                pos,
                rgba8(rgb),
                pixels.as_ref(),
                SampleArea::Average5x5,
            );
        }
        Some(rgb)
    }

    pub(super) fn handle_canvas_action(&mut self, action: CanvasAction, ctx: &Context) {
        match action {
            CanvasAction::SampleWhiteBalance { uv } => {
                if let Some(rgb) = self.sample_active_rgb_at_uv(uv) {
                    let (new_temp, new_tint) = canvas::compute_wb_from_neutral_rgb(
                        rgb,
                        self.recipe.temperature,
                        self.recipe.tint,
                    );
                    self.recipe.temperature = new_temp;
                    self.recipe.tint = new_tint;
                    self.commit_with_label(tr("WB Eyedropper"));
                    self.gpu_dirty = true;
                    self.status_banner = Some(tr_format!(
                        "White Balance sampled: Temp {0}, Tint {1}",
                        format_args!("{:+.0}", new_temp),
                        format_args!("{:+.0}", new_tint)
                    ));
                }
            }
            CanvasAction::TargetedDrag {
                uv,
                target,
                delta,
                committed,
            } => {
                let rgb = match self.tat_drag_rgb {
                    Some(rgb) => Some(rgb),
                    None => {
                        let sampled = self.sample_active_rgb_at_uv(uv);
                        if !committed {
                            self.tat_drag_rgb = sampled;
                        }
                        sampled
                    }
                };
                if let Some(rgb) = rgb
                    && delta.abs() > 1e-6
                {
                    let changed = match target {
                        TatTarget::ToneCurve => {
                            let luma = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])
                                .clamp(0.0, 1.0);
                            canvas::apply_tat_tone_curve(&mut self.recipe.tone_curve, luma, delta)
                        }
                        TatTarget::HslHue | TatTarget::HslSaturation | TatTarget::HslLuminance => {
                            let weights = canvas::hsl_band_weights_from_rgb(rgb);
                            canvas::apply_tat_hsl(&mut self.recipe.hsl, target, weights, delta)
                        }
                    };
                    if changed {
                        self.gpu_dirty = true;
                    }
                }
                if committed {
                    self.tat_drag_rgb = None;
                    self.commit_with_label(tr_format!("Targeted {0}", tr(target.label())));
                    self.gpu_dirty = true;
                }
            }
            CanvasAction::PickColorAnchor { uv } => self.pick_color_anchor(uv, ctx),
            CanvasAction::PickPointColor { uv } => {
                if let Some(rgb) = self.sample_active_rgb_at_uv(uv) {
                    if self.recipe.point_colors.len() >= 8 {
                        self.error = Some(tr("Maximum of 8 Point Color swatches reached.").into());
                    } else {
                        let swatch = canvas::rgb_to_point_color_swatch(rgb);
                        self.recipe.point_colors.push(swatch);
                        let idx = self.recipe.point_colors.len() - 1;
                        self.develop_state.selected_point_color = Some(idx);
                        self.canvas.tool = ActiveCanvasTool::PanZoom;
                        self.commit_with_label(tr("Add Point Color"));
                        self.gpu_dirty = true;
                        self.status_banner = Some(tr_format!(
                            "Added Point Color swatch #{0} (Hue {1} deg)",
                            idx + 1,
                            format_args!("{:.0}", self.recipe.point_colors[idx].src_hue_deg)
                        ));
                    }
                }
            }
            CanvasAction::PickLensBlurFocus { uv } => {
                let depth = self.sample_lens_blur_depth_at_uv(uv);
                self.recipe.lens_blur.focal_depth = depth;
                self.recipe.lens_blur.enabled = true;
                self.commit_with_label(tr("Lens Blur Focus"));
                self.gpu_dirty = true;
                self.status_banner = Some(tr_format!(
                    "Lens Blur focus depth set to {0}",
                    format_args!("{:.2}", depth)
                ));
            }
            CanvasAction::SolveGuidedUpright => {
                self.run_guided_upright_solver();
            }
            CanvasAction::RunAiObjectBox { box_uv } => {
                self.start_ai_object_box(box_uv, ctx);
            }
            CanvasAction::RunAiObjectPrompt {
                box_uv,
                points,
                brush_strokes,
                refine_active,
            } => {
                self.start_ai_object_prompt(box_uv, points, brush_strokes, refine_active, ctx);
            }
            CanvasAction::RunAiObjectRemove { strokes } => {
                self.start_ai_object_remove(strokes, ctx);
            }
        }
    }
}

pub(super) fn preview_recipe(
    recipe: &EditRecipe,
    state: &DevelopPanelState,
    tool: ActiveCanvasTool,
) -> Option<EditRecipe> {
    let crop = tool == ActiveCanvasTool::Crop;
    if !crop && state.hover_preview_preset.is_none() && state.bypass.is_none() {
        return None;
    }
    let mut temporary = recipe.clone();
    if let Some(preset) = &state.hover_preview_preset {
        preset.apply_to_with_amount(&mut temporary, state.preset_amount);
    }
    if let Some(group) = state.bypass {
        crate::develop_panel::reset_section(&mut temporary, group);
    }
    // Keep the entire photograph stationary while dragging the crop frame.
    if crop {
        temporary.geometry.crop_rect = [0., 0., 1., 1.];
    }
    Some(temporary)
}

#[test]
fn eyedropper_mean_uses_only_the_framed_five_by_five_pixels() {
    let mut patch = [[[65535, 0, 0]; 9]; 9];
    for row in &mut patch[2..7] {
        row[2..7].fill([0, 65535, 0]);
    }
    patch[4][4] = [0, 0, 65535];
    assert_eq!(average_color_sample(&patch), [0., 24. / 25., 1. / 25.]);
}
