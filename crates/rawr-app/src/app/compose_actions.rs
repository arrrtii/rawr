use super::RawrApp;
use super::color_proof::rgba16_to_rgba8_downscaled;
use super::decode_gpu::load_active_ai_decoded_for_sidecar_checked;
use super::types::{ActiveWorkerGuard, COMPOSE_MAX_BASE_EDGE, ModelDownloadTarget};
use crate::compose_view::ComposeViewOutput;
use crate::export_dialog::try_composite_rawrcomp_onto_rgba16_srgb;
use crate::i18n::tr;
use egui::{Context, Ui};
use rawr_ai::GenerativeFillModelId;
use rawr_color::OutputColorSpace;
use rawr_core::{ComposeDocument, EditRecipe, SidecarDocument};
use rawr_decode::{DecodeChain, DecodedImage};
use rawr_export::{
    ExportFormat, ExportSettings, MetadataPolicy, OutputOverwritePolicy, OutputSharpening,
    PsdLayerInput, PsdOutputTarget, RenderedImageBuffer, ResizeMode, WatermarkSettings,
    build_xmp_packet, export_rendered_image_to_path_with_policy, extract_source_exif_bytes,
    paths_refer_to_same_file, read_psd_multilayer_rgba8, write_psd_multilayer_rgba8_checked,
};
use rawr_gpu::HeadlessGpu;
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};

pub(super) fn validate_compose_destination(
    doc: &ComposeDocument,
    base: Option<&Path>,
    destination: &Path,
) -> Result<(), String> {
    use rawr_core::{ComposeAdjustment, ComposeLayerKind};
    let linked = doc.layers.iter().filter_map(|layer| match &layer.kind {
        ComposeLayerKind::ImageFile { path } => Some(path.as_path()),
        ComposeLayerKind::SkyReplacement(spec) => spec.custom_sky_path.as_deref(),
        ComposeLayerKind::Adjustment(ComposeAdjustment::ColorLookup3D { lut_path, .. }) => {
            lut_path.as_deref()
        }
        _ => None,
    });
    if base
        .into_iter()
        .chain(doc.base_photo_path.as_deref())
        .chain(linked)
        .any(|p| paths_refer_to_same_file(p, destination))
    {
        return Err(tr_format!(
            "Refusing to overwrite original photograph: {0}",
            destination.display()
        ));
    }
    Ok(())
}

/// Captures the exact overwrite contract for an interactive Save As destination:
/// - Absent destination -> `NoClobber` (never clobber a file created during rendering)
/// - Existing regular file -> `ReplaceOwned(sha256)` bound to the confirmed occupant
/// - Symlink, directory, or uninspectable target -> explicit refusal
pub(super) fn classify_save_as_overwrite_policy(
    path: &Path,
) -> Result<OutputOverwritePolicy, String> {
    match std::fs::symlink_metadata(path) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            Ok(OutputOverwritePolicy::NoClobber)
        }
        Ok(meta) if meta.file_type().is_file() => {
            let digest = rawr_platform::file_sha256(path).map_err(|e| {
                tr_format!("Cannot inspect destination {0}: {1}", path.display(), e)
            })?;
            Ok(OutputOverwritePolicy::ReplaceOwned(digest))
        }
        Ok(_) => Err(tr_format!(
            "Refusing to overwrite non-regular destination: {0}",
            path.display()
        )),
        Err(err) => Err(tr_format!(
            "Cannot inspect destination {0}: {1}",
            path.display(),
            err
        )),
    }
}

impl RawrApp {
    pub(super) fn sync_compose_base(&mut self) {
        if self.decoded.is_none()
            || self
                .compose
                .is_base_synced(self.selected.as_deref(), self.compose_base_revision)
        {
            return;
        }
        let Some((w, h, rgba16)) = self.readback_or_fallback_rgba16() else {
            return;
        };
        let (out_w, out_h, rgba8) =
            rgba16_to_rgba8_downscaled(w, h, &rgba16, COMPOSE_MAX_BASE_EDGE);
        self.compose.set_base_rgba8(
            out_w,
            out_h,
            rgba8,
            self.selected.clone(),
            self.compose_base_revision,
        );
    }

    pub(super) fn autosave_compose_if_dirty(&mut self) -> Result<(), String> {
        if !self.compose.has_unsaved_edits() {
            return Ok(());
        }
        if !self.compose.needs_autosave() {
            if let Some(load_err) = &self.compose.sidecar_load_error {
                let msg = tr_format!(
                    "Autosave paused to preserve damaged .rawrcomp ({0}). Use Save to back up and replace, or Reset to discard edits.",
                    load_err
                );
                self.error = Some(msg.clone());
                return Err(msg);
            }
            return Ok(());
        }
        let Some(photo_path) = self.compose.doc.base_photo_path.as_deref() else {
            return Ok(());
        };
        let sidecar_path = ComposeDocument::sidecar_path_for(photo_path);
        match self.compose.doc.save_to_path(&sidecar_path) {
            Ok(()) => {
                self.compose.mark_saved();
                Ok(())
            }
            Err(e) => {
                tracing::warn!(
                    "Failed to auto-save Compose sidecar {}: {e}",
                    sidecar_path.display()
                );
                if e.kind() == std::io::ErrorKind::InvalidData {
                    self.compose.sidecar_load_error = Some(e.to_string());
                }
                let msg = tr_format!("Failed to save .rawrcomp: {0}", e);
                self.error = Some(msg.clone());
                Err(msg)
            }
        }
    }

    /// Strict full-resolution 16-bit Compose base renderer for final exports (flattened & PSD).
    ///
    /// For disk-backed photos (`selected_path: Some`), NEVER reuses viewport `in_memory_decoded`
    /// (which may hold a Smart Preview proxy) or downscaled 8-bit `compose.base_rgba8`; instead
    /// strictly resolves any enabled owned AI cache or requires the full-resolution master file
    /// on disk and renders full-res 16-bit via [`HeadlessGpu`].
    pub(super) fn render_compose_base_full_res_rgba16_with_gpu(
        selected_path: Option<&Path>,
        in_memory_decoded: Option<&DecodedImage>,
        sidecar: &SidecarDocument,
        ai_cache_dir: &Path,
        recipe: &EditRecipe,
        gpu_opt: &mut Option<HeadlessGpu>,
    ) -> Result<(u32, u32, Vec<u16>), String> {
        let loaded_disk_img: Option<DecodedImage> = if let Some(path) = selected_path {
            match load_active_ai_decoded_for_sidecar_checked(sidecar, path, ai_cache_dir)? {
                Some(ai_img) => Some(ai_img),
                None => {
                    if !path.is_file() {
                        return Err(format!(
                            "Original photo '{}' is offline or missing; refusing to export Smart Preview or viewport proxy.",
                            path.display()
                        ));
                    }
                    Some(DecodeChain::new().decode_path(path).map_err(|e| {
                        format!(
                            "Could not decode full-resolution master '{}': {e}",
                            path.display()
                        )
                    })?)
                }
            }
        } else {
            None
        };

        let src = if let Some(ref disk_img) = loaded_disk_img {
            disk_img
        } else if let Some(mem_img) = in_memory_decoded {
            mem_img
        } else {
            return Err(tr("No full-resolution image available to export.").to_owned());
        };

        let Some(gpu) = gpu_opt.as_mut() else {
            return Err(tr(
                "Full-resolution GPU renderer unavailable; refusing to export downscaled preview.",
            )
            .to_owned());
        };
        gpu.pipeline
            .try_render_decoded_to_rgba16_srgb(&gpu.device, &gpu.queue, src, recipe)
            .map_err(|err| format!("Full-resolution GPU render failed: {err}"))
    }

    pub(super) fn save_compose_rawrcomp(&mut self) -> Result<(), String> {
        if let Some(selected) = self.selected.as_deref()
            && !self.compose.is_initialized_for_photo(Some(selected))
        {
            let msg =
                tr("Compose workspace is not initialized for the active photo yet.").to_owned();
            self.error = Some(msg.clone());
            return Err(msg);
        }
        let target = self
            .compose
            .doc
            .base_photo_path
            .as_deref()
            .map(ComposeDocument::sidecar_path_for)
            .or_else(|| {
                rfd::FileDialog::new()
                    .set_title(tr("Save Compose Layer Sidecar (.rawrcomp)"))
                    .add_filter(tr("RAWr Compose Sidecar"), &["rawrcomp"])
                    .set_file_name("untitled.rawrcomp")
                    .save_file()
            });
        let Some(path) = target else {
            return Ok(());
        };
        match self.compose.doc.save_to_path_with_recovery(&path) {
            Ok(()) => {
                self.compose.mark_saved();
                let name = path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.display().to_string());
                let msg = tr_format!("Saved Compose sidecar: {0}", name);
                self.compose.status_note = Some(msg.clone());
                self.error = None;
                self.status_banner = Some(msg);
                Ok(())
            }
            Err(e) => {
                let msg = tr_format!("Failed to save .rawrcomp: {0}", e);
                self.error = Some(msg.clone());
                Err(msg)
            }
        }
    }

    pub(super) fn export_compose_multilayer_psd(&mut self, ctx: &Context) {
        if self.compose_export_rx.is_some() {
            self.compose.status_note = Some(tr("Compose export already running...").to_owned());
            return;
        }
        self.sync_compose_base();
        if self.decoded.is_none() && self.compose.base_rgba8_slice().is_none() {
            self.error = Some(tr("No image loaded to export multi-layer PSD.").into());
            return;
        }
        let default_name = self
            .selected
            .as_deref()
            .and_then(Path::file_stem)
            .map(|s| format!("{}_layers.psd", s.to_string_lossy()))
            .unwrap_or_else(|| "compose_layers.psd".to_owned());
        let Some(path) = rfd::FileDialog::new()
            .set_title(tr("Export Multi-Layer PSD"))
            .add_filter(tr("PSD Document"), &["psd"])
            .set_file_name(&default_name)
            .save_file()
        else {
            return;
        };
        if let Err(e) =
            validate_compose_destination(&self.compose.doc, self.selected.as_deref(), &path)
        {
            self.error = Some(e);
            return;
        }
        let overwrite_policy = match classify_save_as_overwrite_policy(&path) {
            Ok(policy) => policy,
            Err(e) => {
                self.error = Some(e);
                return;
            }
        };
        let preview_long_edge = self
            .compose
            .base_rgba8_slice()
            .map(|(w, h, _)| w.max(h))
            .unwrap_or(COMPOSE_MAX_BASE_EDGE);
        let in_memory_decoded = self
            .selected
            .is_none()
            .then(|| self.decoded.clone())
            .flatten();
        let sidecar = self.sidecar.clone();
        let ai_cache_dir = self.ai_cache_dir.clone();
        let recipe = self.recipe.clone();
        let lens_db = Arc::clone(&self.lens_db);
        let mut doc = self.compose.doc.clone();
        let selected_path = self.selected.clone();
        let mut export_meta = self.build_active_export_metadata();
        let (tx, rx) = mpsc::channel();
        self.compose_export_rx = Some(rx);
        self.error = None;
        let msg = tr("Exporting Multi-Layer PSD...").to_owned();
        self.compose.status_note = Some(msg.clone());
        self.status_banner = Some(msg);
        let ctx = ctx.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        std::thread::spawn(move || {
            let _worker_guard = worker_guard;
            export_meta.source_exif_raw =
                selected_path.as_deref().and_then(extract_source_exif_bytes);
            let mut gpu_opt = HeadlessGpu::with_lens_db(lens_db).ok();
            let full_base = Self::render_compose_base_full_res_rgba16_with_gpu(
                selected_path.as_deref(),
                in_memory_decoded.as_deref(),
                &sidecar,
                &ai_cache_dir,
                &recipe,
                &mut gpu_opt,
            )
            .and_then(|base| {
                Self::resolve_compose_masks(&mut gpu_opt, &recipe, &mut doc)?;
                Ok(base)
            })
            .map(|(w, h, rgba16)| {
                let rgba8: Vec<u8> = rgba16
                    .par_iter()
                    .map(|&v| ((u32::from(v) * 255 + 32768) / 65535) as u8)
                    .collect();
                drop(rgba16);
                (w, h, rgba8)
            });
            drop(gpu_opt);
            drop(in_memory_decoded);
            let (full_w, full_h, full_base_rgba8) = match full_base {
                Ok(base) => base,
                Err(err) => {
                    let _ = tx.send(Err(err));
                    ctx.request_repaint();
                    return;
                }
            };
            let xmp_packet = build_xmp_packet(&export_meta);
            let scale = (full_w.max(full_h) as f32 / preview_long_edge.max(1) as f32).max(1.0);
            let scaled_doc = doc.scaled_for_resolution(scale);
            let (out_w, out_h, layers, merged_rgb8) = match rawr_gpu::ComposeRenderer::new()
                .try_render_layers_for_psd(&scaled_doc, &full_base_rgba8, full_w, full_h)
            {
                Ok(rendered) => rendered,
                Err(err) => {
                    let _ = tx.send(Err(tr_format!("Multi-Layer PSD export failed: {0}", err)));
                    ctx.request_repaint();
                    return;
                }
            };
            drop(full_base_rgba8);
            let psd_layers: Vec<PsdLayerInput> = layers
                .into_iter()
                .map(|l| PsdLayerInput {
                    name: l.name,
                    visible: l.visible,
                    opacity: l.opacity,
                    fill_opacity: l.fill_opacity,
                    clipping: l.clipping,
                    blend_mode_key: l.blend_mode_key,
                    rgba8: l.rgba8,
                    mask_r8: l.mask_r8,
                    mask_inverted: l.mask_inverted,
                })
                .collect();
            let icc = OutputColorSpace::Srgb.encode_icc_bytes().ok();
            if let Err(e) = validate_compose_destination(&doc, selected_path.as_deref(), &path) {
                let _ = tx.send(Err(e));
                ctx.request_repaint();
                return;
            }
            let res = write_psd_multilayer_rgba8_checked(
                PsdOutputTarget {
                    path: &path,
                    source_path: selected_path.as_deref(),
                    policy: overwrite_policy,
                },
                out_w,
                out_h,
                &psd_layers,
                &merged_rgb8,
                icc.as_deref(),
                xmp_packet.as_deref(),
            )
            .map(|()| {
                let name = path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.display().to_string());
                tr_format!(
                    "Exported Multi-Layer PSD ({0}x{1}, {2} layers): {3}",
                    out_w,
                    out_h,
                    psd_layers.len(),
                    name
                )
            })
            .map_err(|e| tr_format!("Multi-Layer PSD export failed: {0}", e));
            let _ = tx.send(res);
            ctx.request_repaint();
        });
    }

    fn import_compose_psd(&mut self, ctx: &Context) {
        if self.pending_compose_psd_import.is_some() {
            self.compose.status_note = Some(tr("PSD import already in progress...").to_owned());
            return;
        }
        let Some(path) = rfd::FileDialog::new()
            .set_title(tr("Open Multi-Layer PSD"))
            .add_filter(tr("PSD Document"), &["psd"])
            .pick_file()
        else {
            return;
        };
        let (tx, rx) = mpsc::channel();
        self.pending_compose_psd_import = Some((self.photo_session_id, rx));
        let msg = tr("Opening Multi-Layer PSD...").to_owned();
        self.compose.status_note = Some(msg.clone());
        self.status_banner = Some(msg);
        let ctx = ctx.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        std::thread::spawn(move || {
            let _worker_guard = worker_guard;
            let res = read_psd_multilayer_rgba8(&path).map_err(|e| e.to_string());
            let _ = tx.send(res);
            ctx.request_repaint();
        });
    }

    fn import_compose_image_layer(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .set_title(tr("Import Image Layer"))
            .add_filter(tr("Images"), &["png", "jpg", "jpeg", "tif", "tiff", "webp"])
            .pick_file()
        else {
            return;
        };
        self.compose.import_image_layer_from_path(path);
    }

    fn export_compose_flattened(&mut self, ctx: &Context) {
        if self.compose_export_rx.is_some() {
            self.compose.status_note = Some(tr("Compose export already running...").to_owned());
            return;
        }
        self.sync_compose_base();
        if self.decoded.is_none() && self.compose.base_rgba8_slice().is_none() {
            self.error = Some(tr("No composite available to export.").into());
            return;
        }
        let default_name = self
            .selected
            .as_deref()
            .and_then(Path::file_stem)
            .map(|s| format!("{}_compose.png", s.to_string_lossy()))
            .unwrap_or_else(|| "compose_export.png".to_owned());
        let Some(path) = rfd::FileDialog::new()
            .set_title(tr("Export Flattened Composite"))
            .add_filter(tr("PNG Image"), &["png"])
            .add_filter(tr("JPEG Image"), &["jpg", "jpeg"])
            .add_filter(tr("TIFF Image"), &["tif", "tiff"])
            .set_file_name(&default_name)
            .save_file()
        else {
            return;
        };
        if let Err(e) =
            validate_compose_destination(&self.compose.doc, self.selected.as_deref(), &path)
        {
            self.error = Some(e);
            return;
        }
        let overwrite_policy = match classify_save_as_overwrite_policy(&path) {
            Ok(policy) => policy,
            Err(e) => {
                self.error = Some(e);
                return;
            }
        };
        let in_memory_decoded = self
            .selected
            .is_none()
            .then(|| self.decoded.clone())
            .flatten();
        let sidecar = self.sidecar.clone();
        let ai_cache_dir = self.ai_cache_dir.clone();
        let recipe = self.recipe.clone();
        let mut doc = self.compose.doc.clone();
        let selected_path = self.selected.clone();
        let mut export_meta = self.build_active_export_metadata();
        let lens_db = Arc::clone(&self.lens_db);
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        let format = match ext.as_str() {
            "jpg" | "jpeg" => ExportFormat::Jpeg,
            "tif" | "tiff" => ExportFormat::Tiff16,
            _ => ExportFormat::Png,
        };
        let output_dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));

        let (tx, rx) = mpsc::channel();
        self.compose_export_rx = Some(rx);
        self.error = None;
        let msg = tr("Exporting flattened composite...").to_owned();
        self.compose.status_note = Some(msg.clone());
        self.status_banner = Some(msg);
        let ctx = ctx.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        std::thread::spawn(move || {
            let _worker_guard = worker_guard;
            export_meta.source_exif_raw =
                selected_path.as_deref().and_then(extract_source_exif_bytes);
            let mut gpu_opt = HeadlessGpu::with_lens_db(lens_db).ok();
            let (full_w, full_h, full_base_rgba16) =
                match Self::render_compose_base_full_res_rgba16_with_gpu(
                    selected_path.as_deref(),
                    in_memory_decoded.as_deref(),
                    &sidecar,
                    &ai_cache_dir,
                    &recipe,
                    &mut gpu_opt,
                ) {
                    Ok(base) => base,
                    Err(err) => {
                        let _ = tx.send(Err(err));
                        ctx.request_repaint();
                        return;
                    }
                };
            drop(in_memory_decoded);
            if let Err(err) = Self::resolve_compose_masks(&mut gpu_opt, &recipe, &mut doc) {
                let _ = tx.send(Err(err));
                ctx.request_repaint();
                return;
            }
            let gpu_pair = gpu_opt.as_ref().map(|g| (&g.device, &g.queue));
            let (out_w, out_h, out_rgba16) = match try_composite_rawrcomp_onto_rgba16_srgb(
                full_w,
                full_h,
                full_base_rgba16,
                &doc,
                gpu_pair,
            ) {
                Ok(res) => res,
                Err(err) => {
                    let _ = tx.send(Err(err));
                    ctx.request_repaint();
                    return;
                }
            };
            drop(gpu_opt);
            let buf = RenderedImageBuffer {
                width: out_w,
                height: out_h,
                rgba16_srgb: out_rgba16,
            };
            let settings = ExportSettings {
                output_dir,
                filename_template: "{orig}".to_owned(),
                format,
                jpeg_quality: 95,
                color_space: OutputColorSpace::Srgb,
                embed_icc: true,
                resize: ResizeMode::Original,
                sharpening: OutputSharpening::None,
                metadata_policy: MetadataPolicy::KeepAll,
                watermark: WatermarkSettings::default(),
            };
            // Write directly to the user-confirmed Save As path with source-overwrite protection
            // (never deriving an intermediate extension alias like `.jpg` -> `.jpeg`).
            if let Err(e) = validate_compose_destination(&doc, selected_path.as_deref(), &path) {
                let _ = tx.send(Err(e));
                ctx.request_repaint();
                return;
            }
            let res = export_rendered_image_to_path_with_policy(
                &buf,
                &path,
                selected_path.as_deref(),
                &settings,
                Some(&export_meta),
                overwrite_policy,
            )
            .map(|output| {
                let final_path = output.path;
                let name = final_path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| final_path.display().to_string());
                tr_format!(
                    "Exported flattened composite ({0}x{1}): {2}",
                    out_w,
                    out_h,
                    name
                )
            })
            .map_err(|e| tr_format!("Flattened export failed: {0}", e));
            let _ = tx.send(res);
            ctx.request_repaint();
        });
    }

    pub(super) fn handle_compose_output(&mut self, out: ComposeViewOutput, ctx: &Context) {
        if let Some(request) = out.request_live_mask {
            self.handle_compose_mask(request, ctx);
        }
        if let Some((layer_id, kind)) = out.request_ai_mask_for_layer {
            self.start_compose_ai_mask(layer_id, kind, ctx);
        }
        if let Some(preset) = out.request_ai_sky_replacement {
            self.start_compose_ai_sky_replacement(preset, ctx);
        }
        if let Some(kind) = out.request_ai_selection {
            self.start_compose_ai_selection(kind, ctx);
        }
        if out.request_content_aware_fill {
            self.start_compose_content_aware_fill(ctx);
        }
        if let Some(req) = out.request_generative_fill {
            self.start_compose_generative_fill(req, ctx);
        }
        if out.cancel_generative_fill {
            self.cancel_compose_generative_fill();
        }
        if let Some(model_id) = out.download_generative_fill_model {
            self.start_model_downloads(vec![ModelDownloadTarget::GenerativeFill(model_id)], ctx);
        }
        if let Some(layer_id) = out.pick_custom_sky_for_layer
            && let Some(path) = rfd::FileDialog::new()
                .set_title(tr("Choose Custom Sky Image"))
                .add_filter(tr("Images"), &["png", "jpg", "jpeg", "tif", "tiff", "webp"])
                .pick_file()
        {
            self.compose.set_custom_sky_path_for_layer(&layer_id, path);
        }
        if let Some(layer_id) = out.pick_lut_for_layer
            && let Some(path) = rfd::FileDialog::new()
                .set_title(tr("Load 3D LUT (.cube)"))
                .add_filter("3D LUT", &["cube"])
                .pick_file()
        {
            self.compose.set_lut_path_for_layer(&layer_id, path);
        }
        if out.save_rawrcomp {
            let _ = self.save_compose_rawrcomp();
        }
        if out.export_multilayer_psd {
            self.export_compose_multilayer_psd(ctx);
        }
        if out.import_psd {
            self.import_compose_psd(ctx);
        }
        if out.import_image_layer {
            self.import_compose_image_layer();
        }
        if out.export_flattened {
            self.export_compose_flattened(ctx);
        }
        if out.open_focus_stack {
            self.focus_stack_dialog_open = true;
        }
        if out.release_gpu_memory {
            self.compose.release_gpu_resources();
            self.compose.status_note = Some(tr("Released Compose GPU memory").to_owned());
            self.status_banner = Some(tr("Released Compose GPU memory").to_owned());
        }
    }

    pub(super) fn compose_workspace(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        if self.gpu_dirty && self.decoded.is_some() && self.render_state.is_some() {
            self.render_image(false);
        }
        self.sync_compose_base();
        self.refresh_compose_masks(&ctx);
        self.develop_state.ensure_model_status_cache();
        self.compose.gen_fill_installed = [
            self.develop_state
                .cached_is_gen_fill_installed(GenerativeFillModelId::OnnxRealisticVisionV51),
            self.develop_state
                .cached_is_gen_fill_installed(GenerativeFillModelId::SdCppFlux1FillQ4),
        ];
        self.compose.gen_fill_downloading = self.gen_fill_download_progress.as_ref().map(|p| {
            let mb = p.bytes_downloaded as f64 / 1_048_576.0;
            if let Some(tot) = p.total_bytes.filter(|&t| t > 0) {
                format!(
                    "Downloading ({}/{}) {mb:.0}/{:.0} MB",
                    p.file_index,
                    p.file_count,
                    tot as f64 / 1_048_576.0
                )
            } else {
                format!("Downloading ({}/{}) {mb:.0} MB", p.file_index, p.file_count)
            }
        });
        let gpu_pair = self.render_state.as_ref().map(|rs| (&rs.device, &rs.queue));
        self.compose.modal_open = self.any_modal_open();
        self.compose.hide_tools = !self.show_left_panel;
        self.compose.hide_inspector = !self.show_right_panel;
        self.compose.float_inspector = self.studio.settings.floating;
        let compose_out = self.compose.show(&ctx, ui, gpu_pair);
        if !compose_out.is_empty() {
            self.handle_compose_output(compose_out, &ctx);
        }
    }
}
