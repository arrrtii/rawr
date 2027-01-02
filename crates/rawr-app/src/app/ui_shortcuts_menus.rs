use super::RawrApp;
use super::types::{DisplayIccState, MaskToolKind, SoftProofTarget};
use crate::develop_panel::{ActiveCanvasTool, DevelopTab};
use crate::i18n::tr;
use crate::library_view::{QuickDevelopOp, WorkspaceMode};
use crate::quick_start::{self, Action as QuickStartAction};
use egui::{Context, Key};
use rawr_catalog::CatalogScope;
use rawr_color::OutputColorSpace;
use rawr_core::{ColorLabel, PickFlag};
use rawr_gpu::ViewportProxyMode;
use std::path::Path;
use std::sync::atomic::Ordering;

impl RawrApp {
    pub(super) fn any_modal_open(&self) -> bool {
        self.bursts.open
            || self.astro.dialog_open()
            || self.workflow_panel_open()
            || self.cross_frame.is_some()
            || self.light_mapping.is_open()
            || self.personal_style.is_open()
            || self.pixel_review.is_some()
            || self.shoot_review.is_some()
            || self.updater.open
            || self.quick_start.open
            || self.shortcuts_overlay.open
            || self.export.open
            || self.web_gallery_dialog.open
            || self.import_dialog.open
            || self.copy_paste_dialog.open
            || self.batch_rename_dialog.open
            || self.smart_collection_dialog.open
            || self.auto_stack_dialog.open
            || self.ai_cull_dialog.open
            || self.tether_setup_dialog.open
            || self.focus_stack_dialog_open
    }

    pub(super) fn close_top_modal(&mut self) {
        if self.astro.dialog_open() {
            self.astro.dismiss();
        } else if self.workflow_panel_open() {
            self.cancel_workflow_panels();
        } else if self.bursts.open {
            self.bursts = Default::default();
        } else if self.cross_frame.is_some() {
            self.cross_frame = None;
        } else if self.light_mapping.is_open() {
            self.light_mapping = Default::default();
        } else if self.personal_style.is_open() {
            self.personal_style.cancel();
        } else if self.pixel_review.is_some() {
            self.pixel_review = None;
        } else if self.updater.open {
            self.updater.open = false;
        } else if self.shoot_review.is_some() {
            self.dismiss_shoot_review();
        } else if self.quick_start.open {
            self.quick_start.open = false;
        } else if self.shortcuts_overlay.open {
            self.shortcuts_overlay.open = false;
        } else if self.focus_stack_dialog_open {
            self.focus_stack_dialog_open = false;
        } else if self.tether_setup_dialog.open {
            self.tether_setup_dialog.open = false;
        } else if self.ai_cull_dialog.open {
            self.ai_cull_dialog.open = false;
        } else if self.auto_stack_dialog.open {
            self.auto_stack_dialog.open = false;
        } else if self.smart_collection_dialog.open {
            self.smart_collection_dialog.open = false;
        } else if self.batch_rename_dialog.open {
            self.batch_rename_dialog.close_dialog();
        } else if self.copy_paste_dialog.open {
            self.copy_paste_dialog.open = false;
        } else if self.web_gallery_dialog.open {
            if !self.web_gallery_dialog.exporting {
                self.web_gallery_dialog.open = false;
            }
        } else if self.import_dialog.open {
            if !self.import_dialog.is_running() {
                self.import_dialog.open = false;
            }
        } else if self.export.open {
            self.export.open = false;
        }
    }

    pub(super) fn shortcuts(&mut self, ctx: &Context) {
        let modal_open = self.any_modal_open();
        if (!modal_open || self.quick_start.open)
            && let Some(path) =
                ctx.input(|i| i.raw.dropped_files.first().map(|f| f.path().to_owned()))
        {
            if self.mode == WorkspaceMode::Astro && !modal_open {
                self.astro.drop_inputs(ctx);
            } else {
                self.open(path, ctx);
            }
            return;
        }
        if modal_open {
            if self.shortcuts_overlay.open
                && ctx.input(|i| {
                    i.events.iter().any(|ev| match ev {
                        egui::Event::Key {
                            key: Key::Slash,
                            pressed: true,
                            modifiers,
                            ..
                        } if modifiers.shift || modifiers.command => true,
                        egui::Event::Key {
                            key: Key::Questionmark,
                            pressed: true,
                            ..
                        } => true,
                        _ => false,
                    })
                })
            {
                self.shortcuts_overlay.open = false;
                return;
            }
            if ctx.input(|i| i.key_pressed(Key::Escape))
                && !((self.quick_start.open || self.workflow_panel_open())
                    && egui::Popup::is_any_open(ctx))
            {
                self.close_top_modal();
            }
            return;
        }
        let tap_id = egui::Id::unique("space_tap");
        if ctx.egui_wants_keyboard_input()
            || self.mode != WorkspaceMode::Develop
            || ctx.input(|i| i.pointer.any_down() || !i.focused)
        {
            ctx.data_mut(|d| d.remove::<f64>(tap_id));
        }
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        if ctx.input(|i| i.key_released(Key::Space))
            && let Some(start) = ctx.data_mut(|d| d.remove_temp::<f64>(tap_id))
            && ctx.input(|i| i.time - start < 0.28)
        {
            self.canvas.toggle_fit();
        }
        let events = ctx.input(|i| {
            i.events
                .iter()
                .filter_map(|ev| match ev {
                    egui::Event::Key {
                        key,
                        pressed: true,
                        modifiers,
                        repeat,
                        ..
                    } if !modifiers.alt
                        && (!repeat || matches!(key, Key::ArrowLeft | Key::ArrowRight)) =>
                    {
                        Some((*key, modifiers.command, modifiers.shift))
                    }
                    _ => None,
                })
                .collect::<Vec<_>>()
        });
        for (key, cmd, shift) in events {
            if self.mode == WorkspaceMode::Astro
                && !matches!(
                    (key, cmd, shift),
                    (
                        Key::G | Key::D | Key::C | Key::N | Key::F5 | Key::F11 | Key::F12,
                        false,
                        false
                    ) | (Key::O | Key::Slash, true, _)
                        | (Key::I, true, true)
                        | (Key::Slash, false, true)
                        | (Key::Questionmark, false, _)
                )
            {
                if !egui::Popup::is_any_open(ctx) {
                    self.astro.key(key, cmd, shift);
                }
                continue;
            }
            match (key, cmd, shift) {
                (Key::E, false, true) if self.mode == WorkspaceMode::Develop => {
                    self.open_object_edit(ctx, false);
                    return;
                }
                (Key::I, false, true) if self.mode == WorkspaceMode::Compose => {
                    self.open_pixel_review(ctx, super::pixel_review::Mode::Inspect);
                    return;
                }
                (Key::I | Key::Y, false, true) if self.mode == WorkspaceMode::Develop => {
                    use super::pixel_review::Mode;
                    self.open_pixel_review(
                        ctx,
                        if key == Key::I {
                            Mode::Inspect
                        } else {
                            Mode::Compare
                        },
                    );
                    return;
                }
                // Shortcuts Cheat Sheet (? or Ctrl/Cmd+/)
                (Key::Questionmark, false, _)
                | (Key::Slash, true, _)
                | (Key::Slash, false, true) => {
                    self.shortcuts_overlay.open = !self.shortcuts_overlay.open;
                }

                // Panels & Focus (F5-F8, F11, Tab, Shift+Tab, Ctrl+Shift+F5)
                (Key::F5, true, true) => self.reload(),
                (Key::F5, false, false) => self.show_top_bar = !self.show_top_bar,
                (Key::F6, false, false) => self.show_filmstrip = !self.show_filmstrip,
                (Key::F7, false, false) => self.show_left_panel = !self.show_left_panel,
                (Key::F8, false, false) => self.show_right_panel = !self.show_right_panel,
                (Key::F11, false, false) => {
                    self.secondary_window_open = !self.secondary_window_open;
                }
                (Key::F12, false, false) if self.tether_state.active => {
                    if self.tether_state.connected_camera.is_some() {
                        self.start_tether_capture_usb(ctx);
                    } else if !self.tether_state.trigger_command.trim().is_empty() {
                        self.trigger_tether_shutter_command(ctx);
                    }
                }
                (Key::Tab, false, false) => {
                    if self.show_left_panel && self.show_right_panel {
                        self.show_left_panel = false;
                        self.show_right_panel = false;
                    } else {
                        self.show_left_panel = true;
                        self.show_right_panel = true;
                    }
                }
                (Key::Tab, false, true) => {
                    if self.show_top_bar
                        && self.show_filmstrip
                        && self.show_left_panel
                        && self.show_right_panel
                    {
                        self.show_top_bar = false;
                        self.show_filmstrip = false;
                        self.show_left_panel = false;
                        self.show_right_panel = false;
                    } else {
                        self.show_top_bar = true;
                        self.show_filmstrip = true;
                        self.show_left_panel = true;
                        self.show_right_panel = true;
                    }
                }

                // Import / Export / Batch / History
                (Key::I, true, true) if self.mode != WorkspaceMode::Compose => {
                    self.import_dialog
                        .open_with_defaults(self.catalog.active_folder().map(Path::to_path_buf));
                }
                (Key::A, true, false) if self.mode == WorkspaceMode::Library => {
                    let next_selection: std::collections::HashSet<std::path::PathBuf> =
                        self.entries.iter().map(|e| e.path.clone()).collect();
                    if self
                        .selected
                        .as_ref()
                        .is_none_or(|p| !next_selection.contains(p))
                    {
                        let first = self.entries.first().map(|e| e.path.clone());
                        let _ = self.set_active_photo_with_selection(first, next_selection, ctx);
                    } else {
                        self.selected_paths = next_selection;
                    }
                }
                (Key::D, true, false) if self.mode == WorkspaceMode::Library => {
                    self.selected_paths.clear();
                    if let Some(sel) = &self.selected {
                        self.selected_paths.insert(sel.clone());
                    }
                }
                (Key::O, true, _) => self.pick(shift, ctx),
                (Key::S, true, false) if self.mode == WorkspaceMode::Compose => {
                    let _ = self.save_compose_rawrcomp();
                }
                (Key::E, true, false) | (Key::E, true, true) => self.open_export(false),
                (Key::Z, true, false)
                    if self.mode != WorkspaceMode::Compose
                        && self.batch_history.recent
                        && self.batch_history.available() =>
                {
                    self.undo_batch()
                }
                (Key::Z, true, _) if self.mode != WorkspaceMode::Compose => self.undo_redo(shift),
                (Key::C, true, true) if self.selected.is_some() || self.decoded.is_some() => {
                    self.copy_paste_dialog.open_copy(self.clipboard_mask);
                }
                (Key::V, true, true) => self.paste(),
                (Key::S, true, true) => {
                    let (count, scope_desc) =
                        if self.mode == WorkspaceMode::Library && self.selected_paths.len() > 1 {
                            let c = self
                                .ordered_selected_paths()
                                .iter()
                                .filter(|p| Some(*p) != self.selected.as_ref())
                                .count();
                            (c, tr("selected photos").to_owned())
                        } else {
                            let c = self
                                .all
                                .iter()
                                .filter(|e| Some(&e.path) != self.selected.as_ref())
                                .count();
                            (c, tr("current scope").to_owned())
                        };
                    if count > 0 {
                        self.copy_paste_dialog
                            .open_sync(self.clipboard_mask, count, scope_desc);
                    }
                }
                (Key::R, true, true) => self.reset_all_develop_settings(),
                (Key::Quote, true, false) if self.selected.is_some() || self.decoded.is_some() => {
                    if self.persist_sidecar_if_dirty().is_ok() {
                        self.sidecar.create_virtual_copy(tr_format!(
                            "Copy {0}",
                            self.sidecar.virtual_copies.len() + 1
                        ));
                        self.reset_version();
                        self.persist();
                        self.status_banner = Some(tr("Created virtual copy.").into());
                    }
                }
                (Key::G, true, false) => {
                    let paths = self.ordered_selected_paths();
                    if paths.len() >= 2 {
                        match self.catalog.stack_photos(&paths) {
                            Ok(_) => {
                                self.refresh();
                                self.status_banner =
                                    Some(tr_format!("Stacked {0} photos.", paths.len()));
                            }
                            Err(e) => self.error = Some(e.to_string()),
                        }
                    }
                }
                (Key::G, true, true) => {
                    let paths = self.ordered_selected_paths();
                    if !paths.is_empty() {
                        match self.catalog.unstack_photos(&paths) {
                            Ok(()) => {
                                self.refresh();
                                self.status_banner = Some(tr("Unstacked photo(s).").into());
                            }
                            Err(e) => self.error = Some(e.to_string()),
                        }
                    }
                }
                (Key::B, true, true) => {
                    self.set_scope(CatalogScope::QuickCollection);
                    self.refresh();
                    self.set_mode(WorkspaceMode::Library, ctx);
                }
                (Key::F2, false, false) => {
                    if !self.batch_rename_targets().is_empty() {
                        self.batch_rename_dialog.open_dialog();
                    }
                }

                // Shift-modified Develop & Culling Shortcuts
                (Key::O, false, true)
                    if self.mode == WorkspaceMode::Develop
                        && self.canvas.tool == ActiveCanvasTool::Crop =>
                {
                    self.canvas.crop_guide = self.canvas.crop_guide.next();
                }
                (Key::M, false, true) if self.mode == WorkspaceMode::Develop => {
                    self.activate_mask_tool(MaskToolKind::Radial);
                }
                (Key::R, false, true) if self.mode == WorkspaceMode::Develop => {
                    self.toggle_reference_view();
                }
                (Key::U, false, true) => {
                    if self.mode == WorkspaceMode::Develop {
                        self.compute_auto_tone();
                    } else if self.mode == WorkspaceMode::Library {
                        self.apply_quick_develop(QuickDevelopOp::AutoTone);
                    }
                }
                (Key::P, false, true) if self.mode != WorkspaceMode::Compose => {
                    if self.mode == WorkspaceMode::Develop {
                        self.overlays.focus_peaking ^= true;
                    } else {
                        self.curate_active_or_selection(|c| c.flag = PickFlag::Picked);
                        self.step(true, ctx);
                    }
                }
                (Key::S, false, true) if self.mode != WorkspaceMode::Compose => {
                    self.set_gamut_warning(!self.gamut_warning);
                }
                (Key::X, false, shift) if self.mode != WorkspaceMode::Compose => {
                    self.curate_active_or_selection(|c| c.flag = PickFlag::Rejected);
                    if self.auto_advance || shift {
                        self.step(true, ctx);
                    }
                }
                (
                    Key::Num0 | Key::Num1 | Key::Num2 | Key::Num3 | Key::Num4 | Key::Num5,
                    false,
                    shift,
                ) if self.mode != WorkspaceMode::Compose => {
                    let r = key as u8 - Key::Num0 as u8;
                    self.curate_active_or_selection(move |c| c.rating = r);
                    if self.auto_advance || shift {
                        self.step(true, ctx);
                    }
                }
                (Key::Num6 | Key::Num7 | Key::Num8 | Key::Num9, false, shift)
                    if self.mode != WorkspaceMode::Compose =>
                {
                    let color = match key {
                        Key::Num6 => ColorLabel::Red,
                        Key::Num7 => ColorLabel::Yellow,
                        Key::Num8 => ColorLabel::Green,
                        _ => ColorLabel::Blue,
                    };
                    self.curate_active_or_selection(move |c| c.color_label = color);
                    if self.auto_advance || shift {
                        self.step(true, ctx);
                    }
                }

                (_, true, _) | (_, _, true) => (),

                // Single-key darkroom workspace shortcuts (Compose owns single-key studio tools)
                (_, _, _) if self.mode == WorkspaceMode::Compose => (),
                (key, _, _) => match key {
                    Key::G => self.set_mode(WorkspaceMode::Library, ctx),
                    Key::D => self.set_mode(WorkspaceMode::Develop, ctx),
                    Key::C => self.set_mode(WorkspaceMode::Compare, ctx),
                    Key::N => self.set_mode(WorkspaceMode::Survey, ctx),
                    Key::E if self.mode == WorkspaceMode::Library => {
                        self.set_mode(WorkspaceMode::Develop, ctx);
                    }
                    Key::L => self.lights_out = (self.lights_out + 1) % 3,
                    Key::ArrowLeft | Key::ArrowRight if self.mode != WorkspaceMode::Slideshow => {
                        self.step(key == Key::ArrowRight, ctx);
                    }
                    Key::P => {
                        self.curate_active_or_selection(|c| c.flag = PickFlag::Picked);
                        if self.auto_advance {
                            self.step(true, ctx);
                        }
                    }
                    Key::U => {
                        self.curate_active_or_selection(|c| c.flag = PickFlag::Unflagged);
                        if self.auto_advance {
                            self.step(true, ctx);
                        }
                    }
                    Key::R if self.mode == WorkspaceMode::Develop => {
                        if self.canvas.tool == ActiveCanvasTool::Crop {
                            self.canvas.tool = ActiveCanvasTool::PanZoom;
                            self.commit();
                        } else {
                            self.develop_state.active_tab = DevelopTab::Edit;
                            self.canvas.tool = ActiveCanvasTool::Crop;
                            if self.develop_state.solo_mode {
                                self.develop_state.active_solo_section = "TRANSFORM";
                            }
                        }
                    }
                    Key::Q if self.mode == WorkspaceMode::Develop => {
                        if self.develop_state.active_tab == DevelopTab::Heal
                            && matches!(self.canvas.tool, ActiveCanvasTool::SpotHeal { .. })
                        {
                            self.canvas.tool = ActiveCanvasTool::PanZoom;
                        } else {
                            self.develop_state.active_tab = DevelopTab::Heal;
                            self.canvas.tool = ActiveCanvasTool::SpotHeal {
                                is_heal: self.develop_state.spot_is_heal,
                                radius: self.develop_state.spot_radius,
                                feather: self.develop_state.spot_feather,
                            };
                        }
                    }
                    Key::K if self.mode == WorkspaceMode::Develop => {
                        self.activate_mask_tool(MaskToolKind::Brush);
                    }
                    Key::M if self.mode == WorkspaceMode::Develop => {
                        self.activate_mask_tool(MaskToolKind::Linear);
                    }
                    Key::V if self.mode == WorkspaceMode::Develop => {
                        if self.selected.is_some() || self.decoded.is_some() {
                            self.recipe.bw.enabled ^= true;
                            self.commit();
                            self.gpu_dirty = true;
                        }
                    }
                    Key::Y if self.mode == WorkspaceMode::Develop => self.canvas.toggle_split(),
                    Key::Backslash if self.mode == WorkspaceMode::Develop => {
                        self.canvas.toggle_before_after();
                    }
                    Key::Z if self.mode == WorkspaceMode::Develop => self.canvas.toggle_fit(),
                    Key::Space if self.mode == WorkspaceMode::Develop => {
                        let time = ctx.input(|i| i.time);
                        ctx.data_mut(|d| d.insert_temp(tap_id, time));
                    }
                    Key::Space
                        if !matches!(
                            self.mode,
                            WorkspaceMode::Slideshow
                                | WorkspaceMode::Library
                                | WorkspaceMode::Compose
                        ) =>
                    {
                        self.canvas.toggle_fit();
                    }
                    Key::J => self.overlays.show_clipping ^= true,
                    Key::A => self.overlays.visualize_spots ^= true,
                    Key::O => self.mask_overlay(),
                    Key::I => self.canvas.hud ^= true,
                    Key::B => {
                        let targets =
                            if matches!(self.mode, WorkspaceMode::Library | WorkspaceMode::Survey)
                                && !self.selected_paths.is_empty()
                            {
                                self.ordered_selected_paths()
                            } else {
                                self.selected.clone().into_iter().collect()
                            };
                        self.toggle_quick_collection_paths(&targets);
                    }
                    Key::Escape => {
                        if self.export.queue_popover_open() {
                            self.export.set_queue_popover_open(false);
                        } else if self.mode == WorkspaceMode::Library
                            && self.selected_paths.len() > 1
                        {
                            self.selected_paths.clear();
                            if let Some(sel) = &self.selected {
                                self.selected_paths.insert(sel.clone());
                            }
                        } else {
                            self.canvas.tool = ActiveCanvasTool::PanZoom;
                            self.commit();
                        }
                    }
                    _ => (),
                },
            }
        }
    }

    pub(super) fn apply_language(&mut self, ctx: &Context) {
        crate::i18n::select(self.prefs.language.as_deref());
        crate::i18n::install_fonts(ctx, crate::i18n::current().code);
        crate::macos_menu::install_menu_bar(ctx.clone());
        self.save_preferences();
        ctx.request_repaint();
    }

    pub(super) fn handle_mac_menu_command(
        &mut self,
        cmd: crate::macos_menu::MacMenuCommand,
        ctx: &Context,
    ) {
        use crate::macos_menu::MacMenuCommand;

        if self.quick_start.open {
            return;
        }
        if (ctx.egui_wants_keyboard_input() || self.any_modal_open())
            && matches!(
                cmd,
                MacMenuCommand::Import
                    | MacMenuCommand::OpenFolder
                    | MacMenuCommand::OpenRaw
                    | MacMenuCommand::TestRaw
                    | MacMenuCommand::Export
                    | MacMenuCommand::ExportWebGallery
                    | MacMenuCommand::ExportMultilayerPsd
                    | MacMenuCommand::HdrMerge
                    | MacMenuCommand::PanoramaStitch
                    | MacMenuCommand::FocusStackSelected
                    | MacMenuCommand::TetheredCapture
                    | MacMenuCommand::Undo
                    | MacMenuCommand::Redo
                    | MacMenuCommand::CopySettings
                    | MacMenuCommand::PasteSettings
                    | MacMenuCommand::ToggleFitZoom
                    | MacMenuCommand::CycleBeforeAfter
                    | MacMenuCommand::WorkspaceCompose
                    | MacMenuCommand::CreateProofCopy
            )
        {
            return;
        }

        match cmd {
            MacMenuCommand::Import => {
                self.import_dialog
                    .open_with_defaults(self.catalog.active_folder().map(Path::to_path_buf));
            }
            MacMenuCommand::OpenFolder => self.pick(true, ctx),
            MacMenuCommand::OpenRaw => self.pick(false, ctx),
            MacMenuCommand::TestRaw => self.test_raw(ctx),
            MacMenuCommand::Export => {
                let can_export = self.mode == WorkspaceMode::Astro
                    || self.export.is_running()
                    || self.selected.is_some()
                    || self.decoded.is_some()
                    || !self.entries.is_empty();
                if can_export {
                    self.open_export(false);
                }
            }
            MacMenuCommand::ExportWebGallery => self.open_web_gallery_dialog(),
            MacMenuCommand::ExportMultilayerPsd => self.export_compose_multilayer_psd(ctx),
            MacMenuCommand::HdrMerge => {
                if self.pending_merge.is_none() {
                    self.start_hdr_merge(ctx);
                }
            }
            MacMenuCommand::PanoramaStitch => {
                if self.pending_merge.is_none() {
                    self.start_panorama_stitch(ctx);
                }
            }
            MacMenuCommand::FocusStackSelected => {
                self.focus_stack_dialog_open = true;
            }
            MacMenuCommand::TetheredCapture => {
                self.tether_setup_dialog
                    .open_with_dir(self.catalog.active_folder().map(Path::to_path_buf));
            }
            MacMenuCommand::Undo => {
                if self.mode == WorkspaceMode::Astro {
                    self.astro.key(Key::Z, true, false);
                } else if self.mode == WorkspaceMode::Compose {
                    self.compose.undo();
                } else if self.batch_history.recent && self.batch_history.available() {
                    self.undo_batch();
                } else {
                    self.undo_redo(false);
                }
            }
            MacMenuCommand::Redo => {
                if self.mode == WorkspaceMode::Astro {
                    self.astro.key(Key::Z, true, true);
                } else if self.mode == WorkspaceMode::Compose {
                    self.compose.redo();
                } else {
                    self.undo_redo(true);
                }
            }
            MacMenuCommand::CopySettings => {
                if self.selected.is_some() || self.decoded.is_some() {
                    self.copy_paste_dialog.open_copy(self.clipboard_mask);
                }
            }
            MacMenuCommand::PasteSettings => self.paste(),
            MacMenuCommand::ToggleClipping => {
                self.overlays.show_clipping = !self.overlays.show_clipping;
                self.gpu_dirty = true;
            }
            MacMenuCommand::ToggleFocusPeaking => {
                self.overlays.focus_peaking = !self.overlays.focus_peaking;
                self.gpu_dirty = true;
            }
            MacMenuCommand::ToggleVisualizeSpots => {
                self.overlays.visualize_spots = !self.overlays.visualize_spots;
                self.gpu_dirty = true;
            }
            MacMenuCommand::ToggleSelectedMask => {
                self.mask_overlay();
                self.gpu_dirty = true;
            }
            MacMenuCommand::TogglePhotoInfo => {
                self.canvas.hud = !self.canvas.hud;
            }
            MacMenuCommand::ToggleFitZoom => self.canvas.toggle_fit(),
            MacMenuCommand::CycleBeforeAfter => self.canvas.cycle_compare(),
            MacMenuCommand::ToggleTopBar => {
                self.show_top_bar = !self.show_top_bar;
                self.save_preferences();
            }
            MacMenuCommand::ToggleFilmstrip => {
                self.show_filmstrip = !self.show_filmstrip;
                self.save_preferences();
            }
            MacMenuCommand::ToggleLeftPanel => {
                self.show_left_panel = !self.show_left_panel;
                self.save_preferences();
            }
            MacMenuCommand::ToggleRightPanel => {
                self.show_right_panel = !self.show_right_panel;
                self.save_preferences();
            }
            MacMenuCommand::ToggleSecondaryDisplay => {
                self.secondary_window_open = !self.secondary_window_open;
            }
            MacMenuCommand::ToggleEdrWindow => self.toggle_edr_window(),
            MacMenuCommand::ToggleViewportProxyMode => {
                let next = match self.viewport_proxy_mode {
                    ViewportProxyMode::AutoProxy => ViewportProxyMode::AlwaysFullRes,
                    ViewportProxyMode::AlwaysFullRes => ViewportProxyMode::AutoProxy,
                };
                self.set_viewport_proxy_mode(next, Some(ctx));
            }
            MacMenuCommand::WorkspaceCompose => {
                self.set_mode(WorkspaceMode::Compose, ctx);
            }
            MacMenuCommand::SoftProofOff => self.set_soft_proof_space(None),
            MacMenuCommand::SoftProofSrgb => {
                self.set_soft_proof_space(Some(OutputColorSpace::Srgb));
            }
            MacMenuCommand::SoftProofDisplayP3 => {
                self.set_soft_proof_space(Some(OutputColorSpace::DisplayP3));
            }
            MacMenuCommand::SoftProofAdobeRgb => {
                self.set_soft_proof_space(Some(OutputColorSpace::AdobeRgb));
            }
            MacMenuCommand::SoftProofRec2020 => {
                self.set_soft_proof_space(Some(OutputColorSpace::Rec2020));
            }
            MacMenuCommand::SoftProofProPhoto => {
                self.set_soft_proof_space(Some(OutputColorSpace::ProPhotoRgb));
            }
            MacMenuCommand::SoftProofCustomIcc => {
                if let Some(path) = rfd::FileDialog::new()
                    .set_title(tr("Select Printer / Paper ICC Profile"))
                    .add_filter(tr("ICC Profile"), &["icc", "icm"])
                    .pick_file()
                {
                    self.set_soft_proof_custom_icc(&path);
                }
            }
            MacMenuCommand::ToggleGamutWarning => self.set_gamut_warning(!self.gamut_warning),
            MacMenuCommand::ToggleSimulatePaperInk => {
                self.soft_proof_simulate_paper_ink = !self.soft_proof_simulate_paper_ink;
                self.rebuild_active_soft_proof();
            }
            MacMenuCommand::CreateProofCopy => self.create_proof_copy(),
            MacMenuCommand::DisplayIccAuto => self.set_display_icc_auto(),
            MacMenuCommand::DisplayIccCustom => {
                if let Some(path) = rfd::FileDialog::new()
                    .set_title(tr("Select Monitor Display ICC Profile"))
                    .add_filter(tr("ICC Profile"), &["icc", "icm"])
                    .pick_file()
                {
                    self.set_display_icc_custom(&path);
                }
            }
            MacMenuCommand::DisplayIccStandard => self.clear_display_icc(),
            MacMenuCommand::ToggleShortcuts => {
                self.shortcuts_overlay.open = !self.shortcuts_overlay.open;
            }
            MacMenuCommand::CheckUpdates => self.check_for_updates(ctx),
            MacMenuCommand::ShowQuickStart => {
                if !self.any_modal_open() {
                    self.quick_start.show_guide();
                }
            }
        }
    }

    pub(super) fn mac_menu_state(&self) -> crate::macos_menu::MacMenuState {
        let soft_proof_idx = match &self.soft_proof_target {
            SoftProofTarget::Off => 0,
            SoftProofTarget::Space(OutputColorSpace::Srgb) => 1,
            SoftProofTarget::Space(OutputColorSpace::DisplayP3) => 2,
            SoftProofTarget::Space(OutputColorSpace::AdobeRgb) => 3,
            SoftProofTarget::Space(OutputColorSpace::Rec2020) => 4,
            SoftProofTarget::Space(OutputColorSpace::ProPhotoRgb) => 5,
            SoftProofTarget::CustomIcc(_) => 6,
        };
        let display_icc_idx = match &self.display_icc {
            DisplayIccState::StandardSrgb => 0,
            DisplayIccState::AutoSystem(_) => 1,
            DisplayIccState::CustomIcc(_) => 2,
        };
        crate::macos_menu::MacMenuState {
            show_clipping: self.overlays.show_clipping,
            focus_peaking: self.overlays.focus_peaking,
            visualize_spots: self.overlays.visualize_spots,
            selected_mask_overlay: self.overlays.selected_mask_overlay.is_some(),
            photo_info_hud: self.canvas.hud,
            show_top_bar: self.show_top_bar,
            show_filmstrip: self.show_filmstrip,
            show_left_panel: self.show_left_panel,
            show_right_panel: self.show_right_panel,
            secondary_window_open: self.secondary_window_open,
            edr_window_open: self.edr_window.is_some(),
            viewport_auto_proxy: self.viewport_proxy_mode == ViewportProxyMode::AutoProxy,
            workspace_compose: self.mode == WorkspaceMode::Compose,
            gamut_warning: self.gamut_warning,
            simulate_paper_ink: self.soft_proof_simulate_paper_ink,
            soft_proof_idx,
            display_icc_idx,
        }
    }

    pub(super) fn model_transfer(&self) -> Option<quick_start::Transfer> {
        let (mut label, fraction, flag) = if let Some(download) = &self.pending_download {
            let progress = self.develop_state.active_download?;
            let mb = progress.bytes_downloaded as f64 / 1_048_576.0;
            let name = download.target.display_name();
            let total = progress.total_bytes.filter(|&n| n > 0);
            let label = if let Some(gf) = &self.gen_fill_download_progress {
                if let Some(bytes) = total {
                    format!(
                        "{name} ({}/{})  {mb:.1} / {:.1} MB",
                        gf.file_index,
                        gf.file_count,
                        bytes as f64 / 1_048_576.0
                    )
                } else {
                    format!("{name} ({}/{})  {mb:.1} MB", gf.file_index, gf.file_count)
                }
            } else if let Some(bytes) = total {
                format!("{name}  {mb:.1} / {:.1} MB", bytes as f64 / 1_048_576.0)
            } else {
                format!("{name}  {mb:.1} MB")
            };
            let fraction = total.map(|bytes| progress.bytes_downloaded as f32 / bytes as f32);
            (label, fraction, &download.cancel_flag)
        } else {
            let download = self.pending_face_download.as_ref()?;
            (
                self.people_state.face_download_status.clone()?,
                None,
                &download.cancel_flag,
            )
        };
        let queued = self.pending_download_queue.len();
        if queued > 0 {
            label.push_str("  /  ");
            label.push_str(&tr_format!("{0} queued", queued));
        }
        Some(quick_start::Transfer {
            label,
            fraction,
            cancelling: flag.load(Ordering::Acquire),
        })
    }

    pub(super) fn quick_start_action(&mut self, action: QuickStartAction, ctx: &Context) {
        use QuickStartAction::*;
        // A cancelled picker keeps the guide open. A successful pick closes it in open().
        if matches!(action, Import | Sample | Workspace(_) | Export | Shortcuts) {
            self.quick_start.open = false;
        }
        match action {
            OpenFolder => self.pick(true, ctx),
            OpenPhoto => self.pick(false, ctx),
            Import => self
                .import_dialog
                .open_with_defaults(self.catalog.active_folder().map(Path::to_path_buf)),
            Sample => self.test_raw(ctx),
            Workspace(mode) => self.set_mode(mode, ctx),
            Export => self.open_export(false),
            Shortcuts => self.shortcuts_overlay.open = true,
            Download(targets) => self.start_model_downloads(targets, ctx),
            CancelDownloads => self.cancel_model_downloads(),
        }
    }
}

pub(super) fn open_in_os_default(path: &Path) -> std::io::Result<()> {
    use std::process::Stdio;
    #[cfg(target_os = "windows")]
    let mut cmd = {
        let mut c = rawr_platform::silent_command("explorer.exe");
        c.arg(path);
        c
    };
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = rawr_platform::silent_command("open");
        c.arg("--").arg(path);
        c
    };
    #[cfg(all(unix, not(target_os = "macos")))]
    let mut cmd = {
        let mut c = rawr_platform::silent_command("xdg-open");
        c.arg(path);
        c
    };
    let mut child = cmd.stdout(Stdio::null()).stderr(Stdio::null()).spawn()?;
    let _ = std::thread::Builder::new()
        .name("rawr-os-open".into())
        .spawn(move || {
            let _ = child.wait();
        });
    Ok(())
}

pub(super) fn confirm(title: &str, description: String) -> bool {
    rfd::MessageDialog::new()
        .set_title(title)
        .set_description(description)
        .set_buttons(rfd::MessageButtons::OkCancel)
        .show()
        == rfd::MessageDialogResult::Ok
}
