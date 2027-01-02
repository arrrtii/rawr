use super::RawrApp;
use super::types::FsRescanKind;
use crate::export_dialog::ExportScope;
use crate::i18n::tr;
use crate::library_view::{self, LibraryAction, WorkspaceMode};
use egui::{Context, Ui};
use rawr_catalog::{CatalogEntry, CatalogScope, CatalogService};
use rawr_core::PickFlag;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

impl RawrApp {
    pub(super) fn library(&mut self, ui: &mut Ui) -> LibraryAction {
        self.library_navigation(ui);
        self.library_view_state.floating = self.studio.settings.floating;
        let mut a = library_view::render_dam_filter_bar(
            ui,
            &mut self.filter,
            &self.facets,
            &mut self.library_view_state,
            self.entries.len(),
            self.selected_paths.len(),
            self.show_metadata_panel,
        );
        if self.show_left_panel {
            let count = |flag| self.all.iter().filter(|e| e.flag == flag).count();
            a.merge(library_view::render_studio_sidebar(
                ui,
                &mut self.sidebar_state,
                &mut self.library_view_state,
                &self.scope,
                self.catalog.active_folder(),
                &self.subfolders,
                self.include_subfolders,
                self.all_indexed_count,
                &self.albums,
                &self.smart_collections,
                &self.people,
                &self.keyword_tree,
                self.all.len(),
                count(PickFlag::Picked),
                count(PickFlag::Rejected),
                self.selected_paths.len(),
            ));
        }
        if self.show_metadata_panel && self.show_right_panel {
            if let Some(sel) = self.selected.clone() {
                self.refresh_cached_photo_album_ids(&sel);
            } else {
                self.photo_album_ids_cache_key = None;
                self.photo_album_ids.clear();
                self.photo_album_ids_vec.clear();
            }
            let active_entry = self.selected.as_ref().and_then(|p| {
                self.entries
                    .iter()
                    .find(|e| &e.path == p)
                    .or_else(|| self.all.iter().find(|e| &e.path == p))
            });
            a.merge(library_view::render_library_right_panel(
                ui,
                &mut self.metadata_panel_state,
                &mut self.library_view_state,
                active_entry,
                &self.albums,
                &self.photo_album_ids_vec,
                &self.develop_state.presets,
                self.selected_paths.len().max(1),
            ));
        }
        a.merge(library_view::render_dam_grid(
            ui,
            &self.entries,
            self.selected.as_deref(),
            &self.selected_paths,
            &self.scope,
            &self.albums,
            &mut self.library_view_state,
            &mut self.thumb_size,
            &mut self.thumbs,
            self.catalog.thumbnail_cache(),
            self.clipboard.is_some(),
        ));
        self.finish_navigation(ui);
        a
    }

    pub(super) fn survey(&mut self, ui: &mut Ui) -> LibraryAction {
        self.last_viewport_rect = Some(ui.available_rect_before_wrap());
        let survey_entries: Vec<CatalogEntry> = self
            .survey_paths
            .iter()
            .filter_map(|p| {
                self.all
                    .iter()
                    .find(|e| &e.path == p)
                    .or_else(|| self.entries.iter().find(|e| &e.path == p))
                    .cloned()
            })
            .collect();
        library_view::render_survey_view(
            ui,
            &survey_entries,
            self.selected.as_deref(),
            &mut self.thumbs,
            self.catalog.thumbnail_cache(),
        )
    }

    pub(super) fn compare(&mut self, ui: &mut Ui) -> LibraryAction {
        self.last_viewport_rect = Some(ui.available_rect_before_wrap());
        let find =
            |path: &Option<PathBuf>| self.all.iter().find(|e| Some(&e.path) == path.as_ref());
        let primary = find(&self.selected);
        let secondary = find(&self.candidate);
        for entry in [primary, secondary].into_iter().flatten() {
            self.thumbs
                .get_or_request(&entry.path, self.catalog.thumbnail_cache(), ui.ctx());
        }
        library_view::render_compare_view(
            ui,
            primary,
            secondary,
            primary.and_then(|e| self.thumbs.get(&e.path)),
            secondary.and_then(|e| self.thumbs.get(&e.path)),
            &mut self.compare_zoom,
            &mut self.compare_pan,
        )
    }

    pub(super) fn library_action(&mut self, a: LibraryAction, ctx: &Context) {
        self.last_ctx = Some(ctx.clone());
        if a.open_quick_start && !self.any_modal_open() {
            self.quick_start.show_guide();
        }
        if a.open_import_dialog {
            self.import_dialog
                .open_with_defaults(self.catalog.active_folder().map(Path::to_path_buf));
        }
        if a.open_folder_dialog {
            self.pick(true, ctx);
        }
        if let Some(path) = a.navigate_folder {
            self.open(path, ctx);
        }
        if let Some(scope) = a.set_scope {
            let mut recursive_dir: Option<PathBuf> = None;
            match &scope {
                CatalogScope::FolderRecursive(dir) => {
                    self.include_subfolders = true;
                    recursive_dir = Some(dir.clone());
                }
                CatalogScope::Folder(_) => {
                    self.include_subfolders = false;
                }
                _ => {}
            }
            self.set_scope(scope);
            self.refresh();
            if !self
                .entries
                .iter()
                .any(|e| Some(&e.path) == self.selected.as_ref())
            {
                self.select(self.entries.first().map(|e| e.path.clone()), ctx);
            }
            if let Some(dir) = recursive_dir {
                self.status_banner = Some(tr("Scanning subfolders...").to_owned());
                self.spawn_fs_rescan(
                    dir,
                    true,
                    FsRescanKind::Subfolders {
                        select_if_missing: true,
                    },
                    ctx,
                );
            }
        }
        if let Some(val) = a.toggle_include_subfolders {
            self.include_subfolders = val;
            if let Some(dir) = self.catalog.active_folder().map(Path::to_path_buf) {
                let next_scope = if val {
                    CatalogScope::FolderRecursive(dir.clone())
                } else {
                    CatalogScope::Folder(dir.clone())
                };
                self.set_scope(next_scope);
                self.refresh();
                if !self
                    .entries
                    .iter()
                    .any(|e| Some(&e.path) == self.selected.as_ref())
                {
                    self.select(self.entries.first().map(|e| e.path.clone()), ctx);
                }
                if val {
                    self.status_banner = Some(tr("Scanning subfolders...").to_owned());
                    self.spawn_fs_rescan(
                        dir,
                        true,
                        FsRescanKind::Subfolders {
                            select_if_missing: true,
                        },
                        ctx,
                    );
                }
            }
        }
        if let Some(name) = a.create_album {
            match self.catalog.create_album(&name) {
                Ok(_) => {
                    self.bump_albums_revision();
                    self.refresh();
                    self.status_banner = Some(tr_format!("Created album \"{0}\".", name));
                }
                Err(e) => self.error = Some(e.to_string()),
            }
        }
        if let Some((id, new_name)) = a.rename_album {
            match self.catalog.rename_album(id, &new_name) {
                Ok(()) => {
                    self.bump_albums_revision();
                    self.refresh();
                    self.status_banner = Some(tr_format!("Renamed album to \"{0}\".", new_name));
                }
                Err(e) => self.error = Some(e.to_string()),
            }
        }
        if let Some(id) = a.delete_album {
            let name = self.album_name(id);
            match self.catalog.delete_album(id) {
                Ok(()) => {
                    self.bump_albums_revision();
                    if self.scope == CatalogScope::Album(id) {
                        let next_scope = self.default_folder_scope();
                        self.set_scope(next_scope);
                    }
                    self.refresh();
                    self.status_banner = Some(tr_format!("Deleted album \"{0}\".", name));
                }
                Err(e) => self.error = Some(e.to_string()),
            }
        }
        if let Some((id, paths)) = a.add_to_album {
            let name = self.album_name(id);
            match self.catalog.add_photos_to_album(id, &paths) {
                Ok(n) => {
                    self.bump_albums_revision();
                    self.refresh();
                    self.status_banner =
                        Some(tr_format!("Added {0} photo(s) to \"{1}\".", n, name));
                }
                Err(e) => self.error = Some(e.to_string()),
            }
        }
        if let Some((id, paths)) = a.remove_from_album {
            let name = self.album_name(id);
            match self.catalog.remove_photos_from_album(id, &paths) {
                Ok(n) => {
                    self.bump_albums_revision();
                    self.refresh();
                    self.status_banner =
                        Some(tr_format!("Removed {0} photo(s) from \"{1}\".", n, name));
                }
                Err(e) => self.error = Some(e.to_string()),
            }
        }
        if a.open_new_smart_collection {
            self.smart_collection_dialog.open_new();
        }
        if let Some(id) = a.open_edit_smart_collection
            && let Ok(Some(sc)) = self.catalog.get_smart_collection(id)
        {
            self.smart_collection_dialog.open_edit(&sc);
        }
        if let Some(id) = a.delete_smart_collection {
            match self.catalog.delete_smart_collection(id) {
                Ok(()) => {
                    if self.scope == CatalogScope::SmartCollection(id) {
                        let next_scope = self.default_folder_scope();
                        self.set_scope(next_scope);
                    }
                    self.refresh();
                    self.status_banner = Some(tr("Deleted smart album.").into());
                }
                Err(e) => self.error = Some(e.to_string()),
            }
        }
        if a.filter_changed {
            self.filter_entries();
            if !self
                .entries
                .iter()
                .any(|e| Some(&e.path) == self.selected.as_ref())
            {
                self.select(self.entries.first().map(|e| e.path.clone()), ctx);
            }
        }
        if let Some((path, ctrl, shift)) = a.click_photo {
            if shift {
                let anchor_idx = self
                    .selected
                    .as_ref()
                    .and_then(|sel| self.entries.iter().position(|e| &e.path == sel));
                let target_idx = self.entries.iter().position(|e| e.path == path);
                if let (Some(anchor), Some(target)) = (anchor_idx, target_idx) {
                    let mut next_selection = if ctrl {
                        self.selected_paths.clone()
                    } else {
                        HashSet::new()
                    };
                    let (lo, hi) = if anchor <= target {
                        (anchor, target)
                    } else {
                        (target, anchor)
                    };
                    for entry in &self.entries[lo..=hi] {
                        next_selection.insert(entry.path.clone());
                    }
                    self.set_active_photo_with_selection(Some(path), next_selection, ctx);
                } else {
                    self.select(Some(path), ctx);
                }
            } else if ctrl {
                let mut next_selection = self.selected_paths.clone();
                if next_selection.contains(&path) {
                    next_selection.remove(&path);
                    if self.selected.as_ref() == Some(&path) {
                        let next = self
                            .entries
                            .iter()
                            .find(|e| next_selection.contains(&e.path))
                            .map(|e| e.path.clone());
                        self.set_active_photo_with_selection(next, next_selection, ctx);
                    } else {
                        self.selected_paths = next_selection;
                    }
                } else {
                    next_selection.insert(path.clone());
                    self.set_active_photo_with_selection(Some(path), next_selection, ctx);
                }
            } else {
                self.select(Some(path), ctx);
            }
            // A grid click should leave the row under the pointer, even when
            // Ctrl-click promotes a different photo to the active selection.
            self.library_view_state
                .grid_active_path
                .clone_from(&self.selected);
        }
        if a.select_all_visible {
            let next_selection: HashSet<PathBuf> =
                self.entries.iter().map(|e| e.path.clone()).collect();
            if self
                .selected
                .as_ref()
                .is_none_or(|p| !next_selection.contains(p))
            {
                self.set_active_photo_with_selection(
                    self.entries.first().map(|e| e.path.clone()),
                    next_selection,
                    ctx,
                );
            } else {
                self.selected_paths = next_selection;
            }
        }
        if a.clear_multi_selection {
            self.selected_paths.clear();
            if let Some(sel) = &self.selected {
                self.selected_paths.insert(sel.clone());
            }
        }
        if let Some(path) = a.open_in_develop {
            if Some(&path) != self.selected.as_ref() {
                self.select(Some(path), ctx);
            }
            self.set_mode(WorkspaceMode::Develop, ctx);
        } else if let Some(path) = a.select_photo
            && Some(&path) != self.selected.as_ref()
        {
            self.select(Some(path), ctx);
        }
        if let Some(path) = a.set_compare_secondary {
            self.candidate = Some(path);
            self.set_mode(WorkspaceMode::Compare, ctx);
        }
        if let Some((path, rating)) = a.quick_rate {
            let _ = self.curate(Some(&path), |c| c.rating = rating);
        }
        if let Some((path, flag)) = a.quick_flag {
            let _ = self.curate(Some(&path), |c| c.flag = flag);
        }
        if let Some(rating) = a.bulk_rate {
            self.curate_selected(move |c| c.rating = rating);
        }
        if let Some(flag) = a.bulk_flag {
            self.curate_selected(move |c| c.flag = flag);
        }
        if let Some(color) = a.bulk_color_label {
            self.curate_selected(move |c| c.color_label = color);
        }
        if let Some(path) = a.trash_photo {
            self.trash(path, ctx);
        }
        if a.bulk_trash {
            self.trash_selected(ctx);
        }
        if a.batch_export_selected {
            self.open_export_scope(ExportScope::Selected);
        } else if a.batch_export_filtered {
            self.open_export_scope(ExportScope::AllFiltered);
        }
        if a.open_batch_rename {
            self.batch_rename_dialog.open_dialog();
        }
        if a.open_copy_settings {
            self.copy_paste_dialog.open_copy(self.clipboard_mask);
        }
        if a.open_paste_settings && self.clipboard.is_some() {
            self.copy_paste_dialog.open_paste(self.clipboard_mask);
        }
        if a.open_sync_selected {
            let count = self
                .ordered_selected_paths()
                .iter()
                .filter(|p| Some(*p) != self.selected.as_ref())
                .count();
            self.copy_paste_dialog.open_sync(
                self.clipboard_mask,
                count,
                tr("selected photos").to_owned(),
            );
        }
        if a.open_survey_mode {
            let sel = self.ordered_selected_paths();
            if !sel.is_empty() {
                self.survey_paths = sel.into_iter().take(9).collect();
            }
            self.set_mode(WorkspaceMode::Survey, ctx);
        }
        if let Some(path) = a.remove_from_survey {
            self.survey_paths.retain(|p| p != &path);
            if self.selected.as_ref() == Some(&path) {
                self.set_active_photo(self.survey_paths.first().cloned(), ctx);
            }
        }
        if a.stack_selected {
            let paths = self.ordered_selected_paths();
            if paths.len() >= 2 {
                match self.catalog.stack_photos(&paths) {
                    Ok(_) => {
                        self.refresh();
                        self.status_banner = Some(tr_format!("Stacked {0} photos.", paths.len()));
                    }
                    Err(e) => self.error = Some(e.to_string()),
                }
            }
        }
        if let Some(paths) = a.unstack_paths {
            match self.catalog.unstack_photos(&paths) {
                Ok(()) => {
                    self.refresh();
                    self.status_banner = Some(tr("Unstacked photo(s).").into());
                }
                Err(e) => self.error = Some(e.to_string()),
            }
        }
        if let Some(path) = a.promote_stack_top {
            match self.catalog.promote_to_stack_top(&path) {
                Ok(()) => {
                    self.refresh();
                    self.status_banner = Some(tr("Promoted photo to top of stack.").into());
                }
                Err(e) => self.error = Some(e.to_string()),
            }
        }
        if let Some(stack_id) = a.toggle_stack_expand {
            if let Some(pos) = self
                .filter
                .expanded_stacks
                .iter()
                .position(|&id| id == stack_id)
            {
                self.filter.expanded_stacks.remove(pos);
            } else {
                self.filter.expanded_stacks.push(stack_id);
            }
            self.filter_entries();
        }
        if let Some((path, title, caption, keywords)) = a.update_metadata {
            let _ = self.curate(Some(&path), |c| {
                c.title = title;
                c.caption = caption;
                c.keywords = keywords;
            });
        }
        if a.toggle_metadata_panel {
            self.show_metadata_panel = !self.show_metadata_panel;
        }
        if let Some(op) = a.quick_develop {
            self.apply_quick_develop(op);
        }
        if a.toggle_auto_advance {
            self.auto_advance = !self.auto_advance;
        }
        if let Some(name) = a.create_subfolder
            && let Some(dir) = self.catalog.active_folder().map(Path::to_path_buf)
        {
            match CatalogService::create_subfolder(&dir, &name) {
                Ok(created) => {
                    self.subfolders = CatalogService::list_subfolders(&dir);
                    self.error = None;
                    self.status_banner = Some(tr_format!(
                        "Created subfolder \"{0}\".",
                        created
                            .file_name()
                            .map(|s| s.to_string_lossy().into_owned())
                            .unwrap_or(name)
                    ));
                }
                Err(e) => self.error = Some(tr_format!("Failed to create subfolder: {0}", e)),
            }
        }
        if let Some((old_dir, new_name)) = a.rename_subfolder {
            self.last_ctx = Some(ctx.clone());
            self.start_relocation(super::relocation::Relocation::Folder(old_dir, new_name));
            return;
        }
        if let Some(paths) = a.move_photos_to_folder
            && !paths.is_empty()
            && let Some(dest) = rfd::FileDialog::new()
                .set_title(tr("Move Photos to Folder"))
                .pick_folder()
        {
            self.move_photos_to_dest(&paths, &dest, ctx);
        }
        if a.sync_active_folder
            && let Some(dir) = self.catalog.active_folder().map(Path::to_path_buf)
        {
            if self.pending_fs_rescan.is_some() {
                self.status_banner = Some(tr("Folder scan already in progress...").to_owned());
            } else {
                self.status_banner = Some(tr("Syncing folder...").to_owned());
                self.spawn_fs_rescan(dir, self.include_subfolders, FsRescanKind::SyncFolder, ctx);
            }
        }
        if a.open_auto_stack_dialog {
            self.auto_stack_dialog.open_dialog();
        }
        if let Some(paths) = a.build_smart_previews {
            self.build_smart_previews_for_paths(paths, ctx);
        }
        if let Some(path) = a.edit_in_external {
            self.edit_in_external_editor(path, ctx);
        }
        if a.run_ai_focus_cull {
            self.run_ai_focus_cull(ctx);
        }
        if a.run_duplicate_finder {
            self.run_duplicate_finder(ctx);
        }
        if a.open_tether_setup {
            self.tether_setup_dialog
                .open_with_dir(self.catalog.active_folder().map(Path::to_path_buf));
        }
        if a.toggle_secondary_window {
            self.secondary_window_open = !self.secondary_window_open;
        }
        if let Some(path) = a.set_reference_photo {
            self.reference_photo = Some(path);
            self.develop_state.reference_view_active = true;
            self.set_mode(WorkspaceMode::Develop, ctx);
        }
        if let Some(kw) = a.filter_keyword_path {
            if self.filter.keyword.as_deref() == Some(kw.as_str()) {
                self.filter.keyword = None;
            } else {
                self.filter.keyword = Some(kw);
            }
            self.filter_entries();
            if !self
                .entries
                .iter()
                .any(|e| Some(&e.path) == self.selected.as_ref())
            {
                self.select(self.entries.first().map(|e| e.path.clone()), ctx);
            }
        }
        if let Some(kw) = a.apply_keyword_slot {
            self.apply_keyword_to_selection(&kw);
        }
        if a.batch_ai_denoise_requested {
            self.start_batch_ai_denoise(ctx);
        }
        if a.cancel_batch_ai_denoise {
            self.cancel_batch_ai_denoise();
        }
        if let Some(path) = a.toggle_quick_collection {
            self.toggle_quick_collection_paths(&[path]);
        }
        if a.clear_quick_collection {
            self.clear_quick_collection();
        }
        if a.build_previews_requested {
            self.start_preview_build(ctx);
        }
        if a.cancel_build_previews {
            self.cancel_preview_build();
        }
        if let Some(preset) = a.apply_metadata_preset {
            self.apply_metadata_preset_to_selection(&preset);
        }
        if let Some(path) = a.paint_photo {
            self.apply_painter_to_photo(&path);
        }
        if let Some(name) = a.create_publish_service
            && let Some(dir) = rfd::FileDialog::new()
                .set_title(tr("Choose Publish Service Target Folder"))
                .pick_folder()
        {
            let json =
                serde_json::to_string(&self.export.settings).unwrap_or_else(|_| "{}".to_owned());
            match self.catalog.create_publish_service(&name, &dir, &json) {
                Ok(_) => {
                    self.refresh();
                    self.error = None;
                    self.status_banner = Some(tr_format!(
                        "Created Publish Service \"{0}\" -> {1}",
                        name,
                        dir.display()
                    ));
                }
                Err(e) => self.error = Some(tr_format!("Could not create Publish Service: {0}", e)),
            }
        }
        if let Some(id) = a.delete_publish_service {
            let name = self.publish_service_name(id);
            match self.catalog.delete_publish_service(id) {
                Ok(()) => {
                    if self.scope == CatalogScope::PublishService(id) {
                        self.set_scope(CatalogScope::AllPhotos);
                    }
                    self.refresh();
                    self.error = None;
                    self.status_banner = Some(tr_format!("Deleted Publish Service \"{0}\".", name));
                }
                Err(e) => self.error = Some(tr_format!("Could not delete Publish Service: {0}", e)),
            }
        }
        if let Some((id, paths)) = a.add_to_publish_service {
            let target_paths = self.resolve_target_paths(paths);
            if !target_paths.is_empty() {
                let name = self.publish_service_name(id);
                match self
                    .catalog
                    .add_photos_to_publish_service(id, &target_paths)
                {
                    Ok(n) => {
                        self.refresh();
                        self.error = None;
                        self.status_banner = Some(tr_format!(
                            "Added {0} photo(s) to Publish Service \"{1}\".",
                            n,
                            name
                        ));
                    }
                    Err(e) => {
                        self.error = Some(tr_format!(
                            "Could not add photos to Publish Service: {0}",
                            e
                        ));
                    }
                }
            }
        }
        if let Some((id, paths)) = a.remove_from_publish_service {
            let target_paths = self.resolve_target_paths(paths);
            if !target_paths.is_empty() {
                let name = self.publish_service_name(id);
                match self
                    .catalog
                    .remove_photos_from_publish_service(id, &target_paths)
                {
                    Ok(n) => {
                        self.refresh();
                        self.error = None;
                        self.status_banner = Some(tr_format!(
                            "Removed {0} photo(s) from Publish Service \"{1}\".",
                            n,
                            name
                        ));
                    }
                    Err(e) => {
                        self.error = Some(tr_format!(
                            "Could not remove photos from Publish Service: {0}",
                            e
                        ));
                    }
                }
            }
        }
        if let Some(id) = a.run_publish_service {
            self.start_publish_service(id, ctx);
        }
        if a.open_web_gallery_dialog {
            self.open_web_gallery_dialog();
        }
    }

    pub(super) fn bump_albums_revision(&mut self) {
        self.albums_revision = self.albums_revision.wrapping_add(1).max(1);
    }

    fn refresh_cached_photo_album_ids(&mut self, path: &Path) {
        let rev = self.albums_revision;
        if let Some((cached_path, cached_rev)) = &self.photo_album_ids_cache_key
            && cached_path.as_path() == path
            && *cached_rev == rev
        {
            return;
        }
        let ids = self.catalog.albums_for_photo(path).unwrap_or_default();
        self.photo_album_ids.clear();
        self.photo_album_ids.extend(ids.iter().copied());
        self.photo_album_ids_vec = ids;
        self.photo_album_ids_cache_key = Some((path.to_path_buf(), rev));
    }

    pub(super) fn album_name(&self, id: i64) -> String {
        self.albums
            .iter()
            .find(|a| a.id == id)
            .map(|a| a.name.clone())
            .unwrap_or_else(|| format!("#{id}"))
    }
}
