use super::RawrApp;
use crate::i18n::tr;
use crate::library_view::WorkspaceMode;
use crate::theme;
use egui::{Align, Color32, FontId, Layout, RichText, Stroke, Ui, vec2};

#[cfg(not(target_os = "macos"))]
use super::types::{DisplayIccState, SoftProofTarget};
#[cfg(not(target_os = "macos"))]
use egui::Context;
#[cfg(not(target_os = "macos"))]
use rawr_color::OutputColorSpace;
#[cfg(not(target_os = "macos"))]
use rawr_gpu::{CompareMode, RawrGpuPipeline, ViewportProxyMode};
#[cfg(not(target_os = "macos"))]
use std::path::Path;

impl RawrApp {
    pub(super) fn top_bar(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        #[cfg(target_os = "macos")]
        let (bar_height, bar_margin) = (
            38.0,
            egui::Margin {
                left: 78,
                right: 10,
                top: 4,
                bottom: 4,
            },
        );
        #[cfg(not(target_os = "macos"))]
        let (bar_height, bar_margin) = (34.0, egui::Margin::symmetric(10, 4));
        let strip = egui::Panel::top("top_bar")
            .exact_size(bar_height)
            .show_separator_line(false)
            .frame(
                egui::Frame::new()
                    .fill(theme::BG_TOPBAR)
                    .inner_margin(bar_margin),
            )
            .show(ui, |ui| {
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    if self.top_bar_icon.is_none()
                        && let Ok(icon) = image::load_from_memory(crate::APP_ICON_PNG)
                    {
                        let px = (22.0 * ui.ctx().pixels_per_point()).round().max(22.0) as u32;
                        let rgba = icon
                            .resize_exact(px, px, image::imageops::FilterType::Lanczos3)
                            .into_rgba8();
                        let image = egui::ColorImage::from_rgba_unmultiplied(
                            [px as usize, px as usize],
                            &rgba,
                        );
                        self.top_bar_icon = Some(ui.ctx().load_texture(
                            "top_bar_app_icon",
                            image,
                            egui::TextureOptions::LINEAR,
                        ));
                    }
                    if let Some(icon) = &self.top_bar_icon {
                        ui.image((icon.id(), vec2(22.0, 22.0)));
                    }
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new("RAWr")
                            .size(15.0)
                            .color(Color32::from_gray(224)),
                    );
                    ui.add_space(6.0);
                    if crate::i18n::picker(ui, &mut self.prefs.language) {
                        self.apply_language(&ctx);
                    }
                    #[cfg(not(target_os = "macos"))]
                    {
                        ui.add_space(10.0);
                        let trigger = |ui: &mut Ui, label| {
                            studio_button(ui, label, 11.0, Color32::from_gray(156), Color32::WHITE)
                        };
                        egui::Popup::menu(&trigger(ui, tr("File")))
                            .show(|ui| self.file_menu(ui, &ctx));
                        egui::Popup::menu(&trigger(ui, tr("View"))).show(|ui| self.view_menu(ui));
                        egui::Popup::menu(&trigger(ui, tr("Proof"))).show(|ui| self.proof_menu(ui));
                        egui::Popup::menu(&trigger(ui, tr("More"))).show(|ui| self.more_menu(ui));
                        let running = self.export.is_running();
                        let can_export = running
                            || self.selected.is_some()
                            || self.decoded.is_some()
                            || !self.entries.is_empty();
                        if ui
                            .add_enabled_ui(can_export, |ui| trigger(ui, tr("Export")))
                            .inner
                            .on_hover_text("Ctrl/Cmd E")
                            .clicked()
                        {
                            self.open_export(false);
                        }
                        if self.export.has_background_activity_or_notice() {
                            ui.add_space(6.0);
                            self.export.render_top_bar_pill(ui);
                        }
                    }
                    #[cfg(target_os = "macos")]
                    if self.export.has_background_activity_or_notice() {
                        ui.add_space(10.0);
                        self.export.render_top_bar_pill(ui);
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 0.0;
                        let avail = ui.available_width();
                        let size = if avail < 640.0 {
                            11.0
                        } else if avail < 760.0 {
                            12.0
                        } else {
                            13.0
                        };
                        let modes = WorkspaceMode::PRIMARY
                            .into_iter()
                            .chain(WorkspaceMode::MODULES);
                        let needed = modes
                            .clone()
                            .map(|mode| {
                                ui.painter()
                                    .layout_no_wrap(
                                        tr(mode.label()).to_owned(),
                                        FontId::proportional(size),
                                        Color32::PLACEHOLDER,
                                    )
                                    .size()
                                    .x
                                    + 13.0
                            })
                            .sum::<f32>();
                        if needed > avail {
                            egui::ComboBox::from_id_salt("workspace_picker")
                                .width(avail.clamp(90.0, 180.0))
                                .selected_text(tr(self.mode.label()))
                                .show_ui(ui, |ui| {
                                    for mode in modes {
                                        if ui
                                            .selectable_label(mode == self.mode, tr(mode.label()))
                                            .clicked()
                                        {
                                            self.set_mode(mode, &ctx);
                                        }
                                    }
                                })
                                .response
                                .on_hover_text(tr("Workspaces"));
                        } else {
                            for (i, mode) in modes.rev().enumerate() {
                                let active = mode == self.mode;
                                let response = studio_button(
                                    ui,
                                    tr(mode.label()),
                                    size,
                                    Color32::from_gray(if active { 242 } else { 150 }),
                                    Color32::from_gray(if active { 242 } else { 216 }),
                                );
                                if response.clicked() {
                                    self.set_mode(mode, &ctx);
                                }
                                if let Some(key) = match mode {
                                    WorkspaceMode::Library => Some("G"),
                                    WorkspaceMode::Develop => Some("D"),
                                    WorkspaceMode::Compare => Some("C"),
                                    WorkspaceMode::Survey => Some("N"),
                                    _ => None,
                                } {
                                    response.on_hover_text(key);
                                }
                                if i + 1 < WorkspaceMode::ALL.len() {
                                    let (rule, _) = ui
                                        .allocate_exact_size(vec2(1.0, 13.0), egui::Sense::hover());
                                    ui.painter().rect_filled(rule, 0, Color32::from_gray(72));
                                }
                            }
                        }

                        #[cfg(target_os = "macos")]
                        {
                            let drag_size = ui.available_size();
                            if drag_size.x > 4.0 && drag_size.y > 4.0 {
                                let (_, drag_resp) = ui
                                    .allocate_exact_size(drag_size, egui::Sense::click_and_drag());
                                if drag_resp.drag_started_by(egui::PointerButton::Primary) {
                                    ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
                                }
                                if drag_resp.double_clicked() {
                                    let is_max =
                                        ctx.input(|i| i.viewport().maximized).unwrap_or(false);
                                    ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(
                                        !is_max,
                                    ));
                                }
                            }
                        }
                    });
                });
            });
        let rect = strip.response.rect;
        ui.painter().hline(
            rect.x_range(),
            rect.bottom() - 0.5,
            Stroke::new(1.0, theme::BORDER_HAIRLINE),
        );
    }

    #[cfg(not(target_os = "macos"))]
    fn file_menu(&mut self, ui: &mut Ui, ctx: &Context) {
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

fn studio_button(
    ui: &mut Ui,
    label: &str,
    size: f32,
    idle: Color32,
    hover: Color32,
) -> egui::Response {
    let galley = ui.painter().layout_no_wrap(
        label.to_owned(),
        FontId::proportional(size),
        Color32::PLACEHOLDER,
    );
    let (rect, response) =
        ui.allocate_exact_size(vec2(galley.size().x + 12.0, 26.0), egui::Sense::click());
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), label));
    let ink = if response.hovered() || response.has_focus() {
        hover
    } else {
        idle
    };
    ui.painter()
        .galley(rect.center() - galley.size() * 0.5, galley, ink);
    response
}
