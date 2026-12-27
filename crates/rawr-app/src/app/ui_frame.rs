use super::RawrApp;
use super::types::{BULK_EDIT_ASYNC_THRESHOLD, BulkEditOutcome};
use crate::batch_dialogs::{AiCullDialogAction, SmartCollectionDialogAction};
use crate::develop_panel::ActiveCanvasTool;
use crate::i18n::tr;
use crate::library_view::{self, WorkspaceMode};
use crate::modules_view::{self, ModulesAction};
use crate::quick_start;
use crate::theme;
use crate::web_gallery_dialog;
use egui::{Align, Color32, Layout, Rect, RichText, Stroke, Ui, Vec2};
use rawr_catalog::{CatalogFilter, CatalogScope};
use rawr_core::PickFlag;

impl RawrApp {
    pub(super) fn filmstrip_scope_label(&self) -> String {
        match &self.scope {
            CatalogScope::AllPhotos => tr("All Photos").to_owned(),
            CatalogScope::QuickCollection => tr("Quick Collection").to_owned(),
            CatalogScope::Folder(dir) | CatalogScope::FolderRecursive(dir) => {
                let name = dir
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| dir.display().to_string());
                tr_format!("Folder: {0}", name)
            }
            CatalogScope::Album(id) => tr_format!("Album: {0}", self.album_name(*id)),
            CatalogScope::SmartCollection(id) => {
                let name = self
                    .smart_collections
                    .iter()
                    .find(|s| s.id == *id)
                    .map(|s| s.name.as_str())
                    .unwrap_or(tr("Smart Album"));
                tr_format!("Smart: {0}", name)
            }
            CatalogScope::Person(id) => {
                if let Some(person) = self.people.iter().find(|p| p.id == *id) {
                    tr_format!("Person: {0}", person.name)
                } else {
                    tr_format!("Person #{0}", id)
                }
            }
            CatalogScope::PublishService(id) => {
                let name = self
                    .library_view_state
                    .publish_services
                    .iter()
                    .find(|s| s.id == *id)
                    .map(|s| s.name.as_str())
                    .unwrap_or(tr("Publish Service"));
                tr_format!("Publish: {0}", name)
            }
        }
    }

    fn render_panel_edge_toggles(&mut self, ui: &mut Ui) {
        if self.any_modal_open() || self.lights_out != 0 {
            return;
        }
        let mut changed = panel_rail(
            ui,
            egui::Panel::top("rawr_edge_toggle_top"),
            Vec2::UP,
            &mut self.show_top_bar,
            tr("Top Bar (F5)"),
        );
        if !matches!(self.mode, WorkspaceMode::Library | WorkspaceMode::Slideshow) {
            changed |= panel_rail(
                ui,
                egui::Panel::bottom("rawr_edge_toggle_bottom"),
                Vec2::DOWN,
                &mut self.show_filmstrip,
                tr("Filmstrip (F6)"),
            );
        }
        if changed {
            self.save_preferences();
        }
    }

    pub(super) fn render_side_panel_toggles(&mut self, ui: &mut Ui) {
        if self.any_modal_open() || self.lights_out != 0 {
            return;
        }
        let mut changed = panel_rail(
            ui,
            egui::Panel::left("rawr_edge_toggle_left"),
            Vec2::LEFT,
            &mut self.show_left_panel,
            tr("Left Panel (F7)"),
        );
        if self.mode == WorkspaceMode::Develop || self.show_metadata_panel {
            changed |= panel_rail(
                ui,
                egui::Panel::right("rawr_edge_toggle_right"),
                Vec2::RIGHT,
                &mut self.show_right_panel,
                tr("Right Panel (F8)"),
            );
        }
        if changed {
            self.save_preferences();
        }
    }

    pub(super) fn frame(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        if self.relocation_busy() && ctx.input(|i| i.viewport().close_requested()) {
            self.cancel_relocation();
            self.import_dialog.cancel_ingest();
        }
        if ctx.input(|i| i.viewport().close_requested())
            && !self.flush_active_photo_edits_before_transition()
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
        }
        self.last_viewport_rect = None;
        self.poll(&ctx);
        if self.relocation_busy() {
            egui::CentralPanel::default().show(ui, |ui| {
                ui.vertical_centered(|ui| {
                    ui.spinner();
                    ui.label(tr("Moving or renaming photos..."));
                    if ui.button(tr("Cancel")).clicked() {
                        self.cancel_relocation();
                        self.import_dialog.cancel_ingest();
                    }
                });
            });
            return;
        }
        let previous = self.overlays;
        let cropping = self.canvas.tool == ActiveCanvasTool::Crop;
        self.shortcuts(&ctx);
        if self.show_top_bar {
            self.top_bar(ui);
        }
        let transfer = self.model_transfer();
        if let Some(transfer) = &transfer
            && !self.any_modal_open()
        {
            egui::Panel::bottom("model_transfer").show(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui.button(tr("AI Models...")).clicked() {
                        self.quick_start.show_models();
                    }
                    if transfer.show(ui) {
                        self.cancel_model_downloads();
                    }
                });
            });
        }
        let mut mod_action = ModulesAction::default();
        if self.tether_state.active {
            mod_action.merge(modules_view::render_tether_bar(ui, &mut self.tether_state));
        }
        if let Some(error) = &self.error {
            let has_unsaved = self.has_unsaved_sidecar_edits()
                || self.sidecar_load_error.is_some()
                || self.compose.has_unsaved_edits()
                || self.compose.sidecar_load_error.is_some();
            let (close, retry_save, discard_unsaved) = egui::Panel::bottom("error")
                .show(ui, |ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let close = ui.button(tr("Dismiss")).clicked();
                        let discard = has_unsaved && ui.button(tr("Reset")).clicked();
                        let retry = has_unsaved && ui.button(tr("Save")).clicked();
                        ui.add(
                            egui::Label::new(RichText::new(error).color(Color32::LIGHT_RED))
                                .truncate(),
                        )
                        .on_hover_text(error);
                        (close, retry, discard)
                    })
                    .inner
                })
                .inner;
            if retry_save {
                if self.save_active_photo_edits_with_recovery() {
                    self.error = None;
                    if let Some(next_path) = self.pending_photo_switch.take() {
                        if let Some(next_sel) = self.pending_selection_paths.take() {
                            self.set_active_photo_with_selection(next_path, next_sel, &ctx);
                        } else {
                            self.select(next_path, &ctx);
                        }
                    }
                }
            } else if discard_unsaved {
                let target = self
                    .pending_photo_switch
                    .take()
                    .unwrap_or_else(|| self.selected.clone());
                self.discard_unsaved_edits_and_set_active_photo(target, &ctx);
            } else if close {
                if self.error == self.model_download_error {
                    self.model_download_error = None;
                }
                self.error = None;
            }
        }
        if let Some(status) = &self.status_banner {
            let close = egui::Panel::bottom("status_banner")
                .show(ui, |ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let close = ui.button(tr("Dismiss")).clicked();
                        ui.add(
                            egui::Label::new(
                                RichText::new(status).color(Color32::from_rgb(134, 239, 172)),
                            )
                            .truncate(),
                        )
                        .on_hover_text(status);
                        close
                    })
                    .inner
                })
                .inner;
            if close {
                self.status_banner = None;
            }
        }
        if self.show_filmstrip
            && !matches!(self.mode, WorkspaceMode::Library | WorkspaceMode::Slideshow)
            && (!self.entries.is_empty() || self.filter != CatalogFilter::default())
        {
            let scope_label = self.filmstrip_scope_label();
            let action = library_view::render_filmstrip_bar_with_filter(
                ui,
                &self.entries,
                self.selected.as_deref(),
                &mut self.thumbs,
                self.catalog.thumbnail_cache(),
                &scope_label,
                self.auto_advance,
                &mut self.filter,
                &self.selected_paths,
            );
            self.library_action(action, &ctx);
        }
        self.render_panel_edge_toggles(ui);
        match self.mode {
            WorkspaceMode::Develop => self.develop(ui),
            WorkspaceMode::Compose => self.compose_workspace(ui),
            WorkspaceMode::Library => {
                let a = self.library(ui);
                self.library_action(a, &ctx);
            }
            WorkspaceMode::Compare => {
                let a = self.compare(ui);
                self.library_action(a, &ctx);
            }
            WorkspaceMode::Survey => {
                let a = self.survey(ui);
                self.library_action(a, &ctx);
            }
            WorkspaceMode::People => {
                mod_action.merge(modules_view::render_people_view(
                    ui,
                    &mut self.people_state,
                    &self.people,
                    &self.entries,
                    &mut self.thumbs,
                    self.catalog.thumbnail_cache(),
                ));
            }
            WorkspaceMode::Map => {
                mod_action.merge(modules_view::render_map_view(
                    ui,
                    &mut self.map_state,
                    &self.entries,
                    self.selected.as_deref(),
                    &mut self.thumbs,
                    self.catalog.thumbnail_cache(),
                ));
            }
            WorkspaceMode::Print => {
                mod_action.merge(modules_view::render_print_view(
                    ui,
                    &mut self.print_state,
                    &self.entries,
                    self.selected.as_deref(),
                    &mut self.thumbs,
                    self.catalog.thumbnail_cache(),
                ));
            }
            WorkspaceMode::Book => {
                self.book_state
                    .populate_from_entries_if_empty(&self.entries);
                mod_action.merge(modules_view::render_book_view(
                    ui,
                    &mut self.book_state,
                    &self.entries,
                    &mut self.thumbs,
                    self.catalog.thumbnail_cache(),
                ));
            }
            WorkspaceMode::Slideshow => {
                self.slideshow_state.modal_open = self.any_modal_open();
                mod_action.merge(modules_view::render_slideshow_view(
                    ui,
                    &mut self.slideshow_state,
                    &self.entries,
                    &mut self.thumbs,
                    self.catalog.thumbnail_cache(),
                ));
            }
        }
        self.handle_modules_action(mod_action, &ctx);
        self.gpu_dirty |=
            previous != self.overlays || cropping != (self.canvas.tool == ActiveCanvasTool::Crop);
        if self.gpu_dirty && matches!(self.mode, WorkspaceMode::Develop | WorkspaceMode::Compose) {
            self.render_image(false);
        }
        self.update_edr_window();
        self.export_dialog(&ctx);
        if self.web_gallery_dialog.open {
            let photo_count = self.web_gallery_target_count();
            let wg_action = web_gallery_dialog::render_web_gallery_dialog(
                &ctx,
                &mut self.web_gallery_dialog,
                photo_count,
            );
            if wg_action.choose_output_dir
                && let Some(dir) = rfd::FileDialog::new()
                    .set_title(tr("Choose Web Gallery Output Folder"))
                    .pick_folder()
            {
                self.web_gallery_dialog.output_dir = Some(dir);
                self.web_gallery_dialog.last_error = None;
            }
            if wg_action.start_export {
                self.start_web_gallery_export(&ctx);
            }
        }
        if self.import_dialog.show(
            &ctx,
            &self.develop_state.presets,
            &self.albums,
            &mut self.thumbs,
            self.catalog.thumbnail_cache(),
        ) {
            self.start_import(&ctx);
        }
        if let Some(action) = self.copy_paste_dialog.show(&ctx) {
            self.handle_copy_paste_action(action);
        }
        if self.batch_rename_dialog.open {
            let targets = self.batch_rename_targets();
            if let Some(previews) = self.batch_rename_dialog.show(&ctx, &targets) {
                self.execute_batch_rename_previews(&previews);
            }
        }
        if let Some(action) = self.smart_collection_dialog.show(&ctx) {
            match action {
                SmartCollectionDialogAction::Create { name, rule } => {
                    match self.catalog.create_smart_collection(&name, &rule) {
                        Ok(_) => {
                            self.refresh();
                            self.status_banner =
                                Some(tr_format!("Created smart album \"{0}\".", name));
                        }
                        Err(e) => self.error = Some(e.to_string()),
                    }
                }
                SmartCollectionDialogAction::Update { id, name, rule } => {
                    match self.catalog.update_smart_collection(id, &name, &rule) {
                        Ok(()) => {
                            self.refresh();
                            self.status_banner =
                                Some(tr_format!("Updated smart album \"{0}\".", name));
                        }
                        Err(e) => self.error = Some(e.to_string()),
                    }
                }
            }
        }
        if let Some(max_gap_secs) = self.auto_stack_dialog.show(&ctx, self.all.len()) {
            match self
                .catalog
                .auto_stack_by_capture_time(&self.all, max_gap_secs)
            {
                Ok(stacks) => {
                    self.refresh();
                    self.error = None;
                    self.status_banner = Some(tr_format!(
                        "Auto-stacked into {0} stack(s) (<= {1}s gap).",
                        stacks,
                        max_gap_secs
                    ));
                }
                Err(e) => self.error = Some(tr_format!("Auto-stack failed: {0}", e)),
            }
        }
        if let Some(cull_action) = self.ai_cull_dialog.show(&ctx) {
            match cull_action {
                AiCullDialogAction::RejectBlurry(mut paths) => {
                    let count = paths.len();
                    if count > BULK_EDIT_ASYNC_THRESHOLD {
                        if self.can_start_bulk_edit() {
                            let mut active_saved = 0usize;
                            let mut active_error = None;
                            if let Some(sel) = self.selected.clone()
                                && paths.iter().any(|p| p == &sel)
                            {
                                self.sidecar.curation.flag = PickFlag::Rejected;
                                match self.try_persist() {
                                    Ok(()) => {
                                        active_saved = 1;
                                    }
                                    Err(e) => {
                                        active_error = Some(e);
                                    }
                                }
                                paths.retain(|p| p != &sel);
                            }
                            let bg_targets = paths.clone();
                            self.spawn_bulk_edit(&bg_targets, count, move |svc| {
                                let mut rejected = active_saved;
                                let mut first_error = active_error;
                                let mut modified_paths = Vec::with_capacity(paths.len());
                                for path in paths {
                                    match svc.update_curation_quick(&path, |c| {
                                        c.flag = PickFlag::Rejected;
                                    }) {
                                        Ok(_) => {
                                            rejected += 1;
                                            modified_paths.push(path);
                                        }
                                        Err(e) => {
                                            if first_error.is_none() {
                                                first_error = Some(tr_format!(
                                                    "Could not save rejection for {0} - {1}",
                                                    path.display(),
                                                    e
                                                ));
                                            }
                                        }
                                    }
                                }
                                BulkEditOutcome {
                                    summary: tr_format!(
                                        "Flagged {0} blurry photo(s) as Rejected.",
                                        rejected
                                    ),
                                    first_error,
                                    modified_paths,
                                }
                            });
                        }
                    } else {
                        let mut rejected = 0usize;
                        for path in &paths {
                            if self.selected.as_deref() == Some(path.as_path()) {
                                self.sidecar.curation.flag = PickFlag::Rejected;
                                if self.try_persist().is_ok() {
                                    rejected += 1;
                                }
                            } else if let Err(e) = self
                                .update_non_active_curation_guarded(path, |c| {
                                    c.flag = PickFlag::Rejected
                                })
                            {
                                self.error = Some(e);
                            } else {
                                rejected += 1;
                            }
                        }
                        self.refresh();
                        if rejected > 0 {
                            self.status_banner = Some(tr_format!(
                                "Flagged {0} blurry photo(s) as Rejected.",
                                rejected
                            ));
                        }
                    }
                }
                AiCullDialogAction::SelectPaths(paths) => {
                    let count = paths.len();
                    let next_selection: std::collections::HashSet<std::path::PathBuf> =
                        paths.iter().cloned().collect();
                    let first = paths.into_iter().next();
                    if self.set_active_photo_with_selection(first, next_selection, &ctx) {
                        self.status_banner = Some(tr_format!("Selected {0} photo(s).", count));
                    }
                }
            }
        }
        if let Some((session_name, capture_dir, trigger_cmd, auto_develop)) =
            self.tether_setup_dialog.show(&ctx)
        {
            self.start_tether_session(session_name, capture_dir, trigger_cmd, auto_develop, &ctx);
        }
        self.show_focus_stack_dialog(&ctx);
        self.show_secondary_window(&ctx);
        self.paint_lights_out_overlay(&ctx);
        self.shortcuts_overlay.show(&ctx);
        if self.quick_start.open {
            let has_photo = self.selected.is_some() || self.decoded.is_some();
            let previous_language = self.prefs.language.clone();
            let setup = quick_start::Setup {
                language: &mut self.prefs.language,
                develop: &mut self.develop_state,
                people: &self.people_state,
                transfer: transfer.as_ref(),
                error: self.model_download_error.as_deref(),
                can_export: has_photo || self.export.is_running() || !self.entries.is_empty(),
                can_try_sample: !has_photo && self.pending.is_none(),
            };
            if let Some(action) = self.quick_start.show(&ctx, setup) {
                self.quick_start_action(action, &ctx);
                ctx.request_repaint();
            }
            if previous_language != self.prefs.language {
                self.apply_language(&ctx);
            }
        }
        crate::macos_menu::sync_menu_state(&self.mac_menu_state());
        if self.config_dir.is_some()
            && !ctx.input(|i| i.pointer.any_down())
            && self.sync_preferences_from_state()
            && let Some(config_dir) = &self.config_dir
            && let Err(e) = self.prefs.save(config_dir)
        {
            tracing::warn!("Failed to persist preferences: {e}");
        }
    }
}

fn panel_rail(
    ui: &mut Ui,
    panel: egui::Panel,
    outward: Vec2,
    visible: &mut bool,
    label: &str,
) -> bool {
    panel
        .exact_size(10.0)
        .resizable(false)
        .show_separator_line(false)
        .frame(egui::Frame::new().fill(theme::BG_SURFACE))
        .show(ui, |ui| {
            let center = ui.max_rect().center();
            let direction = if *visible { outward } else { -outward };
            let tangent = direction.rot90();
            let hit_size = direction.abs() * 10.0 + tangent.abs() * 48.0;
            let response = ui.interact(
                Rect::from_center_size(center, hit_size),
                ui.scope_id().with("toggle"),
                egui::Sense::click(),
            );
            let ink = if response.hovered() {
                Color32::WHITE
            } else {
                theme::TEXT_MUTED
            };
            let base = center - direction * 2.5;
            ui.painter().add(egui::Shape::convex_polygon(
                vec![
                    base - tangent * 5.0,
                    center + direction * 2.5,
                    base + tangent * 5.0,
                ],
                ink,
                Stroke::NONE,
            ));
            let verb = if *visible { tr("Hide") } else { tr("Show") };
            if response.on_hover_text(format!("{verb} {label}")).clicked() {
                *visible = !*visible;
                return true;
            }
            false
        })
        .inner
}
