mod controls;

use super::RawrApp;
use crate::library_view::WorkspaceMode;
use crate::theme;
use controls::BarLayout;
use egui::{Align, Layout, RichText, Stroke, Ui, vec2};

#[cfg(not(target_os = "macos"))]
use super::types::{DisplayIccState, SoftProofTarget};
#[cfg(not(target_os = "macos"))]
use crate::canvas::CropGuideOverlay;
#[cfg(not(target_os = "macos"))]
use crate::i18n::tr;
#[cfg(not(target_os = "macos"))]
use crate::library_view::LibraryAction;
#[cfg(not(target_os = "macos"))]
use egui::Context;
#[cfg(not(target_os = "macos"))]
use rawr_ai::{DenoiseModelId, ModelTier};
#[cfg(not(target_os = "macos"))]
use rawr_color::OutputColorSpace;
#[cfg(not(target_os = "macos"))]
use rawr_gpu::{CompareMode, RawrGpuPipeline, ViewportProxyMode};
#[cfg(not(target_os = "macos"))]
use rawr_platform::{DisplayBitDepth, GpuBackendPreference};
#[cfg(not(target_os = "macos"))]
use std::path::Path;

pub(super) fn window_drag(response: egui::Response) {
    let ctx = &response.ctx;
    if response.drag_started_by(egui::PointerButton::Primary) {
        ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
    }
    if response.double_clicked() {
        let maximized = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
        ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(!maximized));
    }
}

impl RawrApp {
    pub(super) fn top_bar(&mut self, ui: &mut Ui) {
        #[cfg(target_os = "macos")]
        let (height, left) = (38.0, 78);
        #[cfg(not(target_os = "macos"))]
        let (height, left) = (super::window_frame::HEIGHT, 10);
        let margin = egui::Margin {
            left,
            ..egui::Margin::symmetric(10, 4)
        };
        let strip = egui::Panel::top("top_bar")
            .exact_size(height)
            .show_separator_line(false)
            .frame(
                egui::Frame::new()
                    .fill(theme::BG_TOPBAR)
                    .inner_margin(margin),
            )
            .show(ui, |ui| {
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    let center = ui.ctx().content_rect().center().x;
                    ui.spacing_mut().item_spacing.x = 0.0;
                    #[cfg(not(target_os = "macos"))]
                    ui.set_max_width(
                        ui.available_width()
                            - super::window_frame::controls_width(ui.ctx().content_rect().width()),
                    );
                    let brand_start = ui.cursor().left();
                    self.top_bar_identity(ui);
                    let brand = ui
                        .clip_rect()
                        .with_min_x(brand_start)
                        .with_max_x(ui.cursor().left());
                    window_drag(ui.interact(
                        brand,
                        ui.make_persistent_id("brand_drag"),
                        egui::Sense::CLICK | egui::Sense::DRAG,
                    ));
                    if self.mode == WorkspaceMode::Astro
                        || self.mode == WorkspaceMode::Slideshow
                            && ui.ctx().content_rect().width() < 940.
                    {
                        ui.add_space(12.);
                    } else {
                        self.top_bar_panel_toggles(ui);
                    }
                    #[cfg(target_os = "macos")]
                    ui.menu_button(crate::i18n::tr("Workspace"), |ui| {
                        self.workspace_menu(ui);
                        self.project_tools_menu(ui);
                        self.workflow_view_menu(ui);
                        if matches!(self.mode, WorkspaceMode::Develop | WorkspaceMode::Compose) {
                            self.pixel_review_menu(ui);
                        }
                    });

                    let activity = self.export.has_background_activity_or_notice();
                    let bar = BarLayout::fit(ui, self.mode, activity);
                    #[cfg(not(target_os = "macos"))]
                    {
                        let ctx = ui.ctx().clone();
                        egui::Popup::menu(&bar.menu_trigger(ui, 0))
                            .show(|ui| self.file_menu(ui, &ctx));
                        egui::Popup::menu(&bar.menu_trigger(ui, 1)).show(|ui| self.view_menu(ui));
                        egui::Popup::menu(&bar.menu_trigger(ui, 2)).show(|ui| self.proof_menu(ui));
                        egui::Popup::menu(&bar.menu_trigger(ui, 3)).show(|ui| self.more_menu(ui));
                    }
                    if activity {
                        ui.add_space(6.0);
                        let room = (ui.available_width() - bar.required_width()).max(0.0);
                        ui.allocate_ui(vec2(room, 22.0), |ui| self.export.render_top_bar_pill(ui));
                    }

                    // Center the switcher while reserving both the left controls and Export.
                    let free = ui.available_rect_before_wrap();
                    let offset = (center - bar.switcher_width() * 0.5 - free.left())
                        .min(free.width() - bar.required_width() + controls::GAP)
                        .max(controls::GAP);
                    controls::bar_space(ui, offset);
                    if let Some(mode) = bar.workspace_switcher(ui) {
                        self.set_mode(mode, ui.ctx());
                    }
                    let remaining = ui.available_width();
                    #[cfg(not(target_os = "macos"))]
                    let remaining = remaining - bar.export_width();
                    controls::bar_space(ui, remaining);
                    #[cfg(not(target_os = "macos"))]
                    {
                        let can_export = self.mode == WorkspaceMode::Astro
                            || self.export.is_running()
                            || self.selected.is_some()
                            || self.decoded.is_some()
                            || !self.entries.is_empty();
                        if bar.export_button(ui, can_export).clicked() {
                            self.open_export(false);
                        }
                    }
                });
            });
        let rect = strip.response.rect;
        ui.painter().hline(
            rect.x_range(),
            rect.bottom() - 0.5,
            Stroke::new(1.0, theme::BORDER_HAIRLINE),
        );
    }

    fn top_bar_identity(&mut self, ui: &mut Ui) {
        if self.top_bar_icon.is_none()
            && let Ok(icon) = image::load_from_memory(crate::APP_ICON_PNG)
        {
            let px = (22.0 * ui.ctx().pixels_per_point()).round().max(22.0) as u32;
            let rgba = icon
                .resize_exact(px, px, image::imageops::FilterType::Lanczos3)
                .into_rgba8();
            let image = egui::ColorImage::from_rgba_unmultiplied([px as usize, px as usize], &rgba);
            self.top_bar_icon = Some(ui.ctx().load_texture(
                "top_bar_app_icon",
                image,
                egui::TextureOptions::LINEAR,
            ));
        }
        if let Some(icon) = &self.top_bar_icon {
            ui.image((icon.id(), vec2(22.0, 22.0)));
            // At the minimum width keep the logo and give long menu translations room.
            #[cfg(not(target_os = "macos"))]
            if ui.ctx().content_rect().width() < 940. {
                return;
            }
        }
        ui.add_space(6.0);
        ui.label(
            RichText::new("RAWr")
                .font(crate::i18n::top_bar_font(ui, 14.5))
                .strong()
                .color(theme::TEXT_PRIMARY),
        );
    }

    fn top_bar_panel_toggles(&mut self, ui: &mut Ui) {
        use controls::Panel;
        ui.add_space(10.0);
        let (rule, _) = ui.allocate_exact_size(vec2(1.0, 16.0), egui::Sense::hover());
        ui.painter().rect_filled(rule, 0, theme::BORDER_HAIRLINE);
        ui.add_space(6.0);
        let mut changed = false;
        for (panel, visible) in [
            (Panel::Left, &mut self.show_left_panel),
            (Panel::Filmstrip, &mut self.show_filmstrip),
            (Panel::Right, &mut self.show_right_panel),
        ] {
            if panel.toggle(ui, *visible).clicked() {
                *visible = !*visible;
                changed = true;
            }
        }
        if changed {
            self.save_preferences();
        }
        ui.add_space(6.0);
    }

    #[cfg(not(target_os = "macos"))]
    fn file_menu(&mut self, ui: &mut Ui, ctx: &Context) {
        if self.mode == WorkspaceMode::Compose {
            let mut out = crate::compose_view::ComposeViewOutput::default();
            crate::compose_view::ComposeWorkspaceState::document_actions(ui, &mut out);
            if !out.is_empty() {
                ui.close();
                self.handle_compose_output(out, ctx);
            }
            ui.separator();
        }
        if ui.button(tr("Import...   Ctrl/Cmd Shift I")).clicked() {
            self.import_dialog
                .open_with_defaults(self.catalog.active_folder().map(Path::to_path_buf));
            ui.close();
        }
        if ui.button(tr("Open Folder...   Ctrl/Cmd Shift O")).clicked() {
            self.pick(true, ctx);
            ui.close();
        }
        if ui.button(tr("Open RAW...   Ctrl/Cmd O")).clicked() {
            self.pick(false, ctx);
            ui.close();
        }
        self.project_tools_menu(ui);
        if ui
            .button(tr("Test RAW"))
            .on_hover_text(tr("Generate a 14-bit Bayer test image"))
            .clicked()
        {
            self.test_raw(ctx);
            ui.close();
        }
        ui.separator();
        let busy = self.pending_merge.is_some();
        if ui
            .add_enabled(!busy, egui::Button::new(tr("HDR Merge...")))
            .on_hover_text(tr(
                "Align and fuse 2+ exposure-bracketed photos into unbounded Linear Rec.2020 HDR",
            ))
            .clicked()
        {
            self.start_hdr_merge(ctx);
            ui.close();
        }
        if ui
            .add_enabled(!busy, egui::Button::new(tr("Panorama Stitch...")))
            .on_hover_text(tr(
                "Align, equalize, and feather-blend 2+ overlapping photos into a panorama",
            ))
            .clicked()
        {
            self.start_panorama_stitch(ctx);
            ui.close();
        }
        let fs_busy = self.focus_stack_rx.is_some();
        if ui
            .add_enabled(!fs_busy, egui::Button::new(tr("Focus Stack Selected...")))
            .on_hover_text(tr(
                "Align and Laplacian-fuse 2+ selected focus-bracketed photos into a Linear DNG",
            ))
            .clicked()
        {
            self.focus_stack_dialog_open = true;
            ui.close();
        }
        ui.separator();
        if ui
            .button(tr("Export Multi-Layer PSD..."))
            .on_hover_text(tr(
                "Export Compose layers, blend modes, and masks as a multi-layer PSD",
            ))
            .clicked()
        {
            self.export_compose_multilayer_psd(ctx);
            ui.close();
        }
        if busy || fs_busy {
            ui.label(tr("Merging..."));
        }
        ui.separator();
        ui.menu_button(tr("Settings"), |ui| self.settings_menu(ui, ctx));
    }

    #[cfg(not(target_os = "macos"))]
    pub(super) fn settings_menu(&mut self, ui: &mut Ui, ctx: &Context) {
        ui.menu_button(tr("Appearance"), |ui| self.appearance_menu(ui));
        ui.menu_button(tr("Workspace"), |ui| self.workspace_menu(ui));
        if ui.button(tr("Check for updates…")).clicked() {
            self.check_for_updates(ctx);
            ui.close();
        }
        self.automatic_update_setting(ui);
        ui.separator();
        ui.label(
            RichText::new(tr("GENERAL"))
                .size(10.0)
                .strong()
                .color(theme::TEXT_MUTED),
        );
        let lang_summary = if self.prefs.language.is_none() {
            format!("{} ({})", tr("Language"), tr("System default"))
        } else {
            format!("{} ({})", tr("Language"), crate::i18n::current().name)
        };
        ui.menu_button(lang_summary, |ui| {
            ui.set_min_width(185.0);
            egui::ScrollArea::vertical()
                .id_salt("file_settings_language_scroll")
                .max_height(320.0)
                .show(ui, |ui| {
                    if crate::i18n::language_menu_items(ui, &mut self.prefs.language) {
                        self.apply_language(ctx);
                        ui.close();
                    }
                });
        });
        if ui
            .add_enabled(!self.any_modal_open(), egui::Button::new(tr("Quick Start")))
            .clicked()
        {
            self.quick_start.show_guide();
            ui.close();
        }

        ui.separator();
        ui.label(
            RichText::new(tr("INTERFACE & WORKFLOW"))
                .size(10.0)
                .strong()
                .color(theme::TEXT_MUTED),
        );
        if ui
            .checkbox(&mut self.auto_advance, tr("Auto-Advance"))
            .on_hover_text(tr(
                "Auto-advance to next photo after rating or flagging (or hold Shift)",
            ))
            .changed()
        {
            self.save_preferences();
        }
        if ui
            .checkbox(&mut self.develop_state.solo_mode, tr("Solo Mode"))
            .on_hover_text(tr("Expand one panel at a time"))
            .changed()
        {
            if self.develop_state.solo_mode && self.develop_state.active_solo_section.is_empty() {
                self.develop_state.active_solo_section = "BASIC";
            }
            self.save_preferences();
        }
        let mut include_subfolders = self.include_subfolders;
        if ui
            .checkbox(&mut include_subfolders, tr("Include Subfolders"))
            .on_hover_text(tr(
                "Include photos in nested subfolders when browsing folders",
            ))
            .changed()
        {
            self.library_action(
                LibraryAction {
                    toggle_include_subfolders: Some(include_subfolders),
                    ..Default::default()
                },
                ctx,
            );
            self.save_preferences();
        }
        ui.checkbox(&mut self.canvas.hud, tr("Photo info   I"));
        ui.menu_button(
            format!(
                "{}: {}",
                tr("Crop Guide"),
                tr(self.canvas.crop_guide.label())
            ),
            |ui| {
                for guide in [
                    CropGuideOverlay::RuleOfThirds,
                    CropGuideOverlay::GoldenRatio,
                    CropGuideOverlay::Diagonals,
                    CropGuideOverlay::Grid,
                    CropGuideOverlay::Off,
                ] {
                    if ui
                        .selectable_label(self.canvas.crop_guide == guide, tr(guide.label()))
                        .clicked()
                    {
                        self.canvas.crop_guide = guide;
                        ui.close();
                    }
                }
            },
        );

        ui.separator();
        ui.label(
            RichText::new(tr("PERFORMANCE & DISPLAY"))
                .size(10.0)
                .strong()
                .color(theme::TEXT_MUTED),
        );
        let mut auto_proxy = self.viewport_proxy_mode == ViewportProxyMode::AutoProxy;
        if ui
            .checkbox(&mut auto_proxy, tr("Fast Viewport Proxy (Auto 1:1 Full-Res)"))
            .on_hover_text(tr(
                "Uses <=2560px GPU proxy at Fit-to-Screen (~80% less VRAM); automatically promotes to full native resolution at 1:1 zoom and Export",
            ))
            .changed()
        {
            let next = if auto_proxy {
                ViewportProxyMode::AutoProxy
            } else {
                ViewportProxyMode::AlwaysFullRes
            };
            self.set_viewport_proxy_mode(next, Some(ctx));
        }
        let gpu_label = |pref: GpuBackendPreference| match pref {
            GpuBackendPreference::Auto => tr("Auto"),
            GpuBackendPreference::Dx12 => "DirectX 12",
            GpuBackendPreference::Vulkan => "Vulkan",
            GpuBackendPreference::Metal => "Metal",
            GpuBackendPreference::Gl => "OpenGL",
        };
        ui.menu_button(
            format!(
                "{}: {}",
                tr("GPU Backend"),
                gpu_label(self.prefs.gpu_backend)
            ),
            |ui| {
                for backend in [
                    GpuBackendPreference::Auto,
                    GpuBackendPreference::Dx12,
                    GpuBackendPreference::Vulkan,
                    GpuBackendPreference::Metal,
                    GpuBackendPreference::Gl,
                ] {
                    if ui
                        .selectable_label(self.prefs.gpu_backend == backend, gpu_label(backend))
                        .clicked()
                    {
                        if self.prefs.gpu_backend != backend {
                            self.prefs.gpu_backend = backend;
                            self.save_preferences();
                            self.status_banner = Some(
                                tr("Saved GPU backend preference. Restart RAWr to apply.")
                                    .to_owned(),
                            );
                        }
                        ui.close();
                    }
                }
            },
        );
        ui.menu_button(
            format!(
                "{}: {}",
                tr("Display Bit Depth"),
                tr(self.prefs.display_bit_depth.label())
            ),
            |ui| {
                for depth in DisplayBitDepth::ALL {
                    if ui
                        .selectable_label(self.prefs.display_bit_depth == depth, tr(depth.label()))
                        .clicked()
                    {
                        if self.prefs.display_bit_depth != depth {
                            self.prefs.display_bit_depth = depth;
                            self.save_preferences();
                            self.status_banner = Some(
                                tr("Saved display bit depth preference. Restart RAWr to apply.")
                                    .to_owned(),
                            );
                        }
                        ui.close();
                    }
                }
            },
        );
        ui.menu_button(tr("AI Processing"), |ui| {
            ui.label(
                RichText::new(tr("INFERENCE TIER"))
                    .size(10.0)
                    .strong()
                    .color(theme::TEXT_MUTED),
            );
            for (tier, label) in [
                (
                    ModelTier::Standard,
                    tr("Standard (CPU / DirectML / CoreML)"),
                ),
                (ModelTier::NvidiaCuda, "NVIDIA CUDA"),
            ] {
                let selected = self.develop_state.model_manager.preferred_tier == tier;
                if ui.selectable_label(selected, label).clicked() {
                    self.develop_state.model_manager.preferred_tier = tier;
                    self.save_preferences();
                    ui.close();
                }
            }
            ui.separator();
            ui.menu_button(
                format!(
                    "{}: {}",
                    tr("AI Denoise Model"),
                    tr(self.develop_state.selected_denoise_model.badge())
                ),
                |ui| {
                    for id in DenoiseModelId::ALL_OPTIONS {
                        let selected = self.develop_state.selected_denoise_model == id;
                        if ui.selectable_label(selected, tr(id.badge())).clicked() {
                            self.develop_state.selected_denoise_model = id;
                            self.save_preferences();
                            ui.close();
                        }
                    }
                },
            );
            ui.separator();
            if ui
                .add_enabled(
                    !self.any_modal_open(),
                    egui::Button::new(tr("AI Models...")),
                )
                .clicked()
            {
                self.quick_start.show_models();
                ui.close();
            }
        });

        ui.separator();
        ui.label(
            RichText::new(tr("OPTICS"))
                .size(10.0)
                .strong()
                .color(theme::TEXT_MUTED),
        );
        if ui.button(tr("Load Lens Profile Folder...")).clicked() {
            self.import_lens_profile_file();
            ui.close();
        }
        let lf_busy = self.pending_lensfun_update.is_some();
        if ui
            .add_enabled(!lf_busy, egui::Button::new(tr("Update Lensfun Database")))
            .clicked()
        {
            self.start_lensfun_db_update(ctx);
            ui.close();
        }

        ui.separator();
        if ui.button(tr("Reset Preferences")).clicked() {
            self.auto_advance = false;
            self.develop_state.solo_mode = false;
            self.canvas.hud = true;
            self.canvas.crop_guide = CropGuideOverlay::RuleOfThirds;
            self.set_viewport_proxy_mode(ViewportProxyMode::AutoProxy, Some(ctx));
            self.prefs.gpu_backend = GpuBackendPreference::Auto;
            self.prefs.display_bit_depth = DisplayBitDepth::Sdr8Bit;
            self.prefs.language = None;
            if self.include_subfolders {
                self.library_action(
                    LibraryAction {
                        toggle_include_subfolders: Some(false),
                        ..Default::default()
                    },
                    ctx,
                );
            }
            self.apply_language(ctx);
            self.status_banner = Some(tr("Preferences reset to defaults.").to_owned());
            ui.close();
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn more_menu(&mut self, ui: &mut Ui) {
        if matches!(self.mode, WorkspaceMode::Develop | WorkspaceMode::Compose) {
            let (can_undo, can_redo) = if self.mode == WorkspaceMode::Compose {
                (self.compose.can_undo(), self.compose.can_redo())
            } else {
                (self.history.can_undo(), self.history.can_redo())
            };
            if ui
                .add_enabled(can_undo, egui::Button::new(tr("Undo   Ctrl/Cmd Z")))
                .clicked()
            {
                if self.mode == WorkspaceMode::Compose {
                    self.compose.undo();
                } else {
                    self.undo_redo(false);
                }
                ui.close();
            }
            if ui
                .add_enabled(can_redo, egui::Button::new(tr("Redo   Ctrl/Cmd Shift Z")))
                .clicked()
            {
                if self.mode == WorkspaceMode::Compose {
                    self.compose.redo();
                } else {
                    self.undo_redo(true);
                }
                ui.close();
            }
            ui.separator();
        }
        let sec_label = if self.secondary_window_open {
            tr("Close Secondary Display   F11")
        } else {
            tr("Secondary Display   F11")
        };
        if ui
            .selectable_label(self.secondary_window_open, sec_label)
            .clicked()
        {
            self.secondary_window_open = !self.secondary_window_open;
            ui.close();
        }
        if ui.button(tr("Tethered Capture...")).clicked() {
            self.tether_setup_dialog
                .open_with_dir(self.catalog.active_folder().map(Path::to_path_buf));
            ui.close();
        }
        if ui.button(tr("Export Web Gallery...")).clicked() {
            self.open_web_gallery_dialog();
            ui.close();
        }
        if ui
            .add_enabled(!self.any_modal_open(), egui::Button::new(tr("Quick Start")))
            .clicked()
        {
            self.quick_start.show_guide();
            ui.close();
        }
        if ui.button(tr("Keyboard Shortcuts   ? / Ctrl+/")).clicked() {
            self.shortcuts_overlay.open = !self.shortcuts_overlay.open;
            ui.close();
        }
        if let Some(rs) = &self.render_state
            && let Some(p) = rs
                .renderer
                .read()
                .callback_resources
                .get::<RawrGpuPipeline>()
        {
            ui.label(
                RichText::new(format!("GPU {:.1} ms", p.last_develop_ms()))
                    .monospace()
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            )
            .on_hover_text(p.adapter_label());
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn view_menu(&mut self, ui: &mut Ui) {
        ui.menu_button(tr("Workspace"), |ui| self.workspace_menu(ui));
        self.workflow_view_menu(ui);
        if self.mode == WorkspaceMode::Compose {
            self.pixel_review_menu(ui);
        }
        if self.mode == WorkspaceMode::Develop {
            ui.checkbox(&mut self.overlays.show_clipping, tr("Clipping   J"));
            ui.checkbox(
                &mut self.overlays.focus_peaking,
                tr("Focus peaking   Shift P"),
            );
            ui.checkbox(
                &mut self.overlays.visualize_spots,
                tr("Visualize spots   A"),
            );
            let mut mask = self.overlays.selected_mask_overlay.is_some();
            if ui.checkbox(&mut mask, tr("Selected mask   O")).changed() {
                self.mask_overlay();
            }
            ui.checkbox(&mut self.canvas.hud, tr("Photo info   I"));
            self.pixel_review_menu(ui);
            ui.separator();
            if ui.button(tr("Fit / 100%   Space")).clicked() {
                self.canvas.toggle_fit();
                ui.close();
            }
            let view = match self.canvas.compare {
                CompareMode::After => tr("After"),
                CompareMode::Before => tr("Before"),
                CompareMode::Split => tr("Split"),
            };
            if ui
                .button(tr_format!("Before / after ({0})   \\", view))
                .clicked()
            {
                self.canvas.cycle_compare();
                ui.close();
            }
            ui.separator();
        }
        ui.label(
            RichText::new(tr("PANELS"))
                .size(10.0)
                .strong()
                .color(theme::TEXT_MUTED),
        );
        if ui
            .checkbox(&mut self.show_top_bar, tr("Top Bar   F5"))
            .changed()
        {
            self.save_preferences();
        }
        if ui
            .checkbox(&mut self.show_filmstrip, tr("Filmstrip   F6"))
            .changed()
        {
            self.save_preferences();
        }
        if ui
            .checkbox(&mut self.show_left_panel, tr("Left Panel   F7"))
            .changed()
        {
            self.save_preferences();
        }
        if ui
            .checkbox(&mut self.show_right_panel, tr("Right Panel   F8"))
            .changed()
        {
            self.save_preferences();
        }
        ui.separator();
        let edr_open = self.edr_window.is_some();
        if ui
            .selectable_label(edr_open, tr("10-bit XDR / HDR Window"))
            .on_hover_text(tr_format!(
                "Toggle native 16-bit float XDR/EDR preview window ({0}, max {1}x)",
                self.edr_info.display_label,
                format_args!("{:.1}", self.edr_info.potential_headroom)
            ))
            .clicked()
        {
            self.toggle_edr_window();
            ui.close();
        }
        ui.separator();
        let mut auto_proxy = self.viewport_proxy_mode == ViewportProxyMode::AutoProxy;
        if ui
            .checkbox(&mut auto_proxy, tr("Fast Viewport Proxy (Auto 1:1 Full-Res)"))
            .on_hover_text(
                tr("Uses <=2560px GPU proxy at Fit-to-Screen (~80% less VRAM); automatically promotes to full native resolution at 1:1 zoom and Export"),
            )
            .changed()
        {
            let next = if auto_proxy {
                ViewportProxyMode::AutoProxy
            } else {
                ViewportProxyMode::AlwaysFullRes
            };
            let ctx = ui.ctx().clone();
            self.set_viewport_proxy_mode(next, Some(&ctx));
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn proof_menu(&mut self, ui: &mut Ui) {
        ui.label(
            RichText::new(tr("SOFT PROOF TARGET   (S)"))
                .size(10.0)
                .strong()
                .color(theme::TEXT_MUTED),
        );
        if ui
            .selectable_label(self.soft_proof_target == SoftProofTarget::Off, tr("Off"))
            .clicked()
        {
            self.set_soft_proof_space(None);
            ui.close();
        }
        for (space, label) in [
            (OutputColorSpace::Srgb, "sRGB"),
            (OutputColorSpace::DisplayP3, "Display P3"),
            (OutputColorSpace::AdobeRgb, "Adobe RGB"),
            (OutputColorSpace::Rec2020, "Rec.2020"),
            (OutputColorSpace::ProPhotoRgb, "ProPhoto RGB"),
        ] {
            if ui
                .selectable_label(
                    self.soft_proof_target == SoftProofTarget::Space(space),
                    label,
                )
                .clicked()
            {
                self.set_soft_proof_space(Some(space));
                ui.close();
            }
        }
        let custom_proof_label = match &self.soft_proof_target {
            SoftProofTarget::CustomIcc(name) => {
                tr_format!("Custom Printer .icc ({0})...", name)
            }
            _ => tr("Custom Printer .icc...").to_owned(),
        };
        if ui
            .selectable_label(
                matches!(self.soft_proof_target, SoftProofTarget::CustomIcc(_)),
                custom_proof_label,
            )
            .clicked()
        {
            if let Some(path) = rfd::FileDialog::new()
                .set_title(tr("Select Printer / Paper ICC Profile"))
                .add_filter(tr("ICC Profile"), &["icc", "icm"])
                .pick_file()
            {
                self.set_soft_proof_custom_icc(&path);
            }
            ui.close();
        }
        ui.separator();
        let mut gamut = self.gamut_warning;
        if ui
            .checkbox(&mut gamut, tr("Gamut Warning   Shift S"))
            .changed()
        {
            self.set_gamut_warning(gamut);
        }
        if ui
            .checkbox(
                &mut self.soft_proof_simulate_paper_ink,
                tr("Simulate Paper & Ink"),
            )
            .on_hover_text(tr(
                "Simulate matte paper white point and ink black point compression",
            ))
            .changed()
        {
            self.rebuild_active_soft_proof();
        }
        if self.soft_proof_target.is_active()
            && (self.selected.is_some() || self.decoded.is_some())
            && ui
                .button(tr("Create Proof Copy"))
                .on_hover_text(tr("Create a virtual copy for proof-specific adjustments"))
                .clicked()
        {
            self.create_proof_copy();
            ui.close();
        }
        ui.separator();
        ui.label(
            RichText::new(tr("MONITOR DISPLAY ICC"))
                .size(10.0)
                .strong()
                .color(theme::TEXT_MUTED),
        );
        let auto_label = match &self.display_icc {
            DisplayIccState::AutoSystem(name) => {
                tr_format!("Auto System Profile ({0})", name)
            }
            _ => tr("Auto System Profile").to_owned(),
        };
        if ui
            .selectable_label(
                matches!(self.display_icc, DisplayIccState::AutoSystem(_)),
                auto_label,
            )
            .clicked()
        {
            self.set_display_icc_auto();
            ui.close();
        }
        let custom_mon_label = match &self.display_icc {
            DisplayIccState::CustomIcc(name) => {
                tr_format!("Load Monitor .icc ({0})...", name)
            }
            _ => tr("Load Monitor .icc...").to_owned(),
        };
        if ui
            .selectable_label(
                matches!(self.display_icc, DisplayIccState::CustomIcc(_)),
                custom_mon_label,
            )
            .clicked()
        {
            if let Some(path) = rfd::FileDialog::new()
                .set_title(tr("Select Monitor Display ICC Profile"))
                .add_filter(tr("ICC Profile"), &["icc", "icm"])
                .pick_file()
            {
                self.set_display_icc_custom(&path);
            }
            ui.close();
        }
        if ui
            .selectable_label(
                self.display_icc == DisplayIccState::StandardSrgb,
                tr("Standard sRGB (Off)"),
            )
            .clicked()
        {
            self.clear_display_icc();
            ui.close();
        }
        ui.separator();
        let edr_open = self.edr_window.is_some();
        if ui
            .selectable_label(edr_open, tr("10-bit XDR / HDR Window"))
            .on_hover_text(tr_format!(
                "Toggle native 16-bit float XDR/EDR preview window ({0})",
                self.edr_info.display_label
            ))
            .clicked()
        {
            self.toggle_edr_window();
            ui.close();
        }
    }
}
