use super::RawrApp;
use super::develop_actions::apply_auto_tone_to_recipe;
use super::types::{
    ActiveWorkerGuard, BULK_EDIT_ASYNC_THRESHOLD, BulkEditOutcome, PendingBulkEdit,
};
use super::ui_shortcuts_menus::confirm;
use crate::batch_dialogs::CopyPasteAction;
use crate::i18n::tr;
use crate::library_view::{QuickDevelopOp, WorkspaceMode};
use egui::Context;
use rawr_catalog::{
    BatchRenamePreview, CatalogEntry, CatalogFilter, CatalogScope, CatalogService,
    build_keyword_tree, load_sidecar_checked,
};
use rawr_core::{CopySyncMask, EditRecipe, PhotoCuration};
use rawr_platform::ai_cache::canonicalize_media_identity;
use rawr_platform::move_to_trash;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::mpsc;

impl RawrApp {
    pub(super) fn spawn_bulk_edit<F>(
        &mut self,
        background_targets: &[PathBuf],
        total: usize,
        work: F,
    ) where
        F: FnOnce(&CatalogService) -> BulkEditOutcome + Send + 'static,
    {
        let canonical_targets: HashSet<PathBuf> = background_targets
            .iter()
            .map(|p| canonicalize_media_identity(p))
            .collect();
        self.spawn_prepared_bulk_edit(canonical_targets, total, work);
    }

    pub(super) fn spawn_prepared_bulk_edit<F>(
        &mut self,
        canonical_targets: HashSet<PathBuf>,
        total: usize,
        work: F,
    ) where
        F: FnOnce(&CatalogService) -> BulkEditOutcome + Send + 'static,
    {
        if !self.can_start_bulk_edit() {
            return;
        }
        let cache_root = self.catalog.cache_root().to_path_buf();
        let scope_sid = self.scope_session_id;
        let ctx_bg = self.last_ctx.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        let (tx, rx) = mpsc::channel();
        self.pending_bulk_edit = Some(PendingBulkEdit {
            scope_session_id: scope_sid,
            targets: canonical_targets,
            rx,
        });
        self.status_banner = Some(tr_format!("Updating {0} photos...", total));
        if let Err(e) = std::thread::Builder::new()
            .name("rawr-bulk-edit".into())
            .spawn(move || {
                let _guard = worker_guard;
                let outcome = match CatalogService::new(&cache_root) {
                    Ok(svc) => work(&svc),
                    Err(e) => BulkEditOutcome {
                        summary: tr_format!("Failed to update {0} photos.", total),
                        first_error: Some(tr_format!(
                            "Could not open catalog for bulk update: {0}",
                            e
                        )),
                        modified_paths: Vec::new(),
                    },
                };
                let _ = tx.send(outcome);
                if let Some(ctx) = ctx_bg {
                    ctx.request_repaint();
                }
            })
        {
            self.pending_bulk_edit = None;
            self.batch_history.poll();
            self.status_banner = None;
            self.error = Some(e.to_string());
        }
    }

    pub(super) fn apply_quick_develop(&mut self, op: QuickDevelopOp) {
        let mut targets = self.ordered_selected_paths();
        if targets.is_empty()
            && let Some(sel) = &self.selected
        {
            targets.push(sel.clone());
        }
        if targets.is_empty() {
            if self.decoded.is_some() {
                let label = apply_quick_develop_op(&mut self.recipe, &op);
                self.commit_with_label(label.clone());
                self.gpu_dirty = true;
                self.status_banner = Some(tr_format!("Quick Develop: {0}.", label));
            }
            return;
        }

        if targets.len() > BULK_EDIT_ASYNC_THRESHOLD {
            if !self.can_start_bulk_edit() {
                return;
            }
            let total = targets.len();
            let mut active_saved = 0usize;
            let mut active_label = String::new();
            let mut active_error = None;
            if let Some(sel) = self.selected.clone()
                && targets.iter().any(|p| p == &sel)
            {
                let label = apply_quick_develop_op(&mut self.recipe, &op);
                self.push_history_with_label(self.recipe.clone(), label.clone());
                self.sidecar_dirty = true;
                self.gpu_dirty = true;
                active_label = label;
                match self.persist_sidecar_if_dirty() {
                    Ok(()) => {
                        active_saved = 1;
                    }
                    Err(e) => {
                        active_error = Some(e);
                    }
                }
                targets.retain(|p| p != &sel);
            }
            let bg_targets = targets.clone();
            self.spawn_bulk_edit(&bg_targets, total, move |svc| {
                let mut count = active_saved;
                let mut last_label = active_label;
                let mut first_error = active_error;
                let mut modified_paths = Vec::with_capacity(targets.len());
                for path in targets {
                    let loaded = load_sidecar_checked(&path);
                    if let Some(sc_err) = loaded.rawr_json_error {
                        if first_error.is_none() {
                            first_error = Some(tr_format!(
                                "Could not apply Quick Develop to {0} - {1}",
                                path.display(),
                                sc_err
                            ));
                        }
                        continue;
                    }
                    let mut doc = loaded.doc;
                    last_label = apply_quick_develop_op(doc.active_recipe_mut(), &op);
                    if let Err(e) = svc.persist_sidecar(&path, &doc) {
                        if first_error.is_none() {
                            first_error = Some(tr_format!(
                                "Could not apply Quick Develop to {0} - {1}",
                                path.display(),
                                e
                            ));
                        }
                    } else {
                        count += 1;
                        modified_paths.push(path);
                    }
                }
                BulkEditOutcome {
                    summary: tr_format!(
                        "Quick Develop ({0}) applied to {1} photo(s).",
                        last_label,
                        count
                    ),
                    first_error,
                    modified_paths,
                }
            });
            return;
        }

        let mut count = 0usize;
        let mut last_label = String::new();
        for path in &targets {
            if self.selected.as_deref() == Some(path.as_path()) {
                last_label = apply_quick_develop_op(&mut self.recipe, &op);
                self.push_history_with_label(self.recipe.clone(), last_label.clone());
                self.sidecar_dirty = true;
                self.gpu_dirty = true;
                if self.persist_sidecar_if_dirty().is_ok() {
                    count += 1;
                }
            } else {
                let mut applied_label = String::new();
                if let Err(e) = self.edit_non_active_sidecar_guarded(path, |doc| {
                    applied_label = apply_quick_develop_op(doc.active_recipe_mut(), &op);
                }) {
                    self.error = Some(tr_format!(
                        "Could not apply Quick Develop to {0} - {1}",
                        path.display(),
                        e
                    ));
                } else {
                    last_label = applied_label;
                    count += 1;
                }
            }
        }
        self.refresh();
        if count > 0 {
            self.status_banner = Some(tr_format!(
                "Quick Develop ({0}) applied to {1} photo(s).",
                last_label,
                count
            ));
        }
    }

    pub(super) fn refresh_after_curation_change(&mut self, keywords_changed: bool) {
        if self.filter != CatalogFilter::default()
            || matches!(
                self.scope,
                CatalogScope::SmartCollection(_) | CatalogScope::QuickCollection
            )
            || self.mode == WorkspaceMode::Library
        {
            self.refresh();
        } else if keywords_changed {
            self.keyword_tree = build_keyword_tree(&self.all);
            if let Ok(facets) = self.catalog.query_facets(&self.scope) {
                self.facets = facets;
            }
        }
    }

    pub(super) fn curate(
        &mut self,
        path: Option<&Path>,
        update: impl FnOnce(&mut PhotoCuration),
    ) -> Result<(), String> {
        if path.is_none() || path == self.selected.as_deref() {
            if self.selected.is_some() || self.decoded.is_some() {
                let keywords_before = self.sidecar.curation.keywords.clone();
                let before = super::batch_history::Marks::from(&self.sidecar.curation);
                update(&mut self.sidecar.curation);
                let keywords_changed = self.sidecar.curation.keywords != keywords_before;
                self.sidecar_dirty = true;
                let res = self.try_persist();
                if res.is_ok()
                    && let Some(path) = self.selected.clone()
                {
                    self.batch_history
                        .record(path, before, (&self.sidecar.curation).into());
                }
                self.refresh_after_curation_change(keywords_changed);
                return res;
            }
            Ok(())
        } else if let Some(path) = path {
            let mut change = None;
            match self.update_non_active_curation_guarded(path, |c| {
                let before = super::batch_history::Marks::from(&*c);
                update(c);
                change = Some((before, super::batch_history::Marks::from(&*c)));
            }) {
                Ok(()) => {
                    if let Some((before, after)) = change {
                        self.batch_history.record(path.to_owned(), before, after);
                    }
                    self.refresh();
                    Ok(())
                }
                Err(e) => {
                    self.error = Some(e.clone());
                    Err(e)
                }
            }
        } else {
            Ok(())
        }
    }

    pub(super) fn curate_selected(
        &mut self,
        update: impl Fn(&mut PhotoCuration) + Send + Sync + 'static,
    ) {
        let targets = self.ordered_selected_paths();
        if targets.is_empty() {
            let _ = self.curate(None, update);
            return;
        }
        self.curate_targets(targets, update);
    }

    pub(super) fn curate_targets(
        &mut self,
        targets: Vec<PathBuf>,
        update: impl Fn(&mut PhotoCuration) + Send + Sync + 'static,
    ) {
        use super::batch_history::{Change, Marks};
        let mut changes = Vec::new();
        let mut targets = targets;
        let total = targets.len();
        let offload = total > BULK_EDIT_ASYNC_THRESHOLD;
        if offload && !self.can_start_bulk_edit() {
            return;
        }
        let mut active_saved = 0;
        let mut active_error = None;
        if let Some(sel) = self.selected.clone()
            && targets.contains(&sel)
        {
            let before = Marks::from(&self.sidecar.curation);
            update(&mut self.sidecar.curation);
            let after = Marks::from(&self.sidecar.curation);
            self.sidecar_dirty = true;
            match self.try_persist() {
                Ok(()) => {
                    active_saved = 1;
                    if before != after {
                        changes.push((sel.clone(), Change::Marks { before, after }));
                    }
                }
                Err(e) => active_error = Some(e),
            }
            targets.retain(|p| p != &sel);
        }
        if offload {
            let tx = self.batch_history.start();
            let bg_targets = targets.clone();
            self.spawn_bulk_edit(&bg_targets, total, move |svc| {
                let mut first_error = active_error;
                let mut modified_paths = Vec::new();
                for path in targets {
                    let mut mark = None;
                    let result = svc.update_curation_quick_staged(&path, |c| {
                        let before = Marks::from(&*c);
                        update(c);
                        let after = Marks::from(&*c);
                        if before != after {
                            mark = Some(Change::Marks { before, after });
                        }
                    });
                    if let Err(e) = result {
                        first_error.get_or_insert_with(|| {
                            tr_format!("Could not save curation for {0} - {1}", path.display(), e)
                        });
                        if !e.json_committed() {
                            continue;
                        }
                    }
                    if let Some(change) = mark {
                        changes.push((path.clone(), change));
                    }
                    modified_paths.push(path);
                }
                let _ = tx.send((false, changes));
                BulkEditOutcome {
                    summary: tr_format!(
                        "Updated curation for {0} photo(s).",
                        active_saved + modified_paths.len()
                    ),
                    first_error,
                    modified_paths,
                }
            });
            return;
        }
        if let Some(e) = active_error {
            self.error = Some(e);
        }
        for path in targets {
            let mut mark = None;
            let result = self.update_non_active_curation_guarded_staged(&path, |c| {
                let before = Marks::from(&*c);
                update(c);
                let after = Marks::from(&*c);
                if before != after {
                    mark = Some(Change::Marks { before, after });
                }
            });
            if let Err(e) = result {
                self.error = Some(e.to_string());
                if !e.json_committed() {
                    continue;
                }
            }
            if let Some(change) = mark {
                changes.push((path, change));
            }
        }
        self.batch_history.push(changes);
        self.refresh();
    }

    pub(super) fn curate_active_or_selection(
        &mut self,
        update: impl Fn(&mut PhotoCuration) + Send + Sync + 'static,
    ) {
        if matches!(self.mode, WorkspaceMode::Library | WorkspaceMode::Survey)
            && self.selected_paths.len() > 1
        {
            self.curate_selected(update);
        } else {
            let _ = self.curate(None, update);
        }
    }

    pub(super) fn paste(&mut self) {
        let mask = self.clipboard_mask;
        self.apply_paste_with_mask(&mask);
    }

    fn apply_paste_with_mask(&mut self, mask: &CopySyncMask) {
        let Some(clip) = self.clipboard.clone() else {
            return;
        };
        if self.mode == WorkspaceMode::Library && self.selected_paths.len() > 1 {
            let targets = self.ordered_selected_paths();
            if targets.len() > BULK_EDIT_ASYNC_THRESHOLD {
                if !self.can_start_bulk_edit() {
                    return;
                }
                let mut targets = targets;
                let mask = *mask;
                let total = targets.len();
                let mut active_saved = 0usize;
                let mut active_error = None;
                if let Some(sel) = self.selected.clone()
                    && targets.iter().any(|p| p == &sel)
                {
                    self.recipe.apply_selective(&clip, &mask);
                    self.push_history_with_label(
                        self.recipe.clone(),
                        tr("Paste Settings").to_owned(),
                    );
                    self.sidecar.active_recipe_mut().clone_from(&self.recipe);
                    self.sidecar_dirty = true;
                    self.gpu_dirty = true;
                    match self.try_persist() {
                        Ok(()) => {
                            active_saved = 1;
                        }
                        Err(e) => {
                            active_error = Some(e);
                        }
                    }
                    targets.retain(|p| p != &sel);
                }
                let bg_targets = targets.clone();
                self.spawn_bulk_edit(&bg_targets, total, move |svc| {
                    let mut count = active_saved;
                    let mut first_error = active_error;
                    let mut modified_paths = Vec::with_capacity(targets.len());
                    for path in targets {
                        let loaded = load_sidecar_checked(&path);
                        if let Some(sc_err) = loaded.rawr_json_error {
                            if first_error.is_none() {
                                first_error = Some(tr_format!(
                                    "Could not paste to {0} - {1}",
                                    path.display(),
                                    sc_err
                                ));
                            }
                            continue;
                        }
                        let mut doc = loaded.doc;
                        doc.active_recipe_mut().apply_selective(&clip, &mask);
                        match svc.persist_sidecar(&path, &doc) {
                            Ok(()) => {
                                count += 1;
                                modified_paths.push(path);
                            }
                            Err(e) => {
                                if first_error.is_none() {
                                    first_error = Some(tr_format!(
                                        "Could not paste to {0} - {1}",
                                        path.display(),
                                        e
                                    ));
                                }
                            }
                        }
                    }
                    BulkEditOutcome {
                        summary: tr_format!("Pasted develop settings to {0} photo(s).", count),
                        first_error,
                        modified_paths,
                    }
                });
                return;
            }
            let mut count = 0usize;
            for path in &targets {
                if self.selected.as_deref() == Some(path.as_path()) {
                    self.recipe.apply_selective(&clip, mask);
                    self.push_history_with_label(
                        self.recipe.clone(),
                        tr("Paste Settings").to_owned(),
                    );
                    self.sidecar_dirty = true;
                    if self.persist_sidecar_if_dirty().is_ok() {
                        count += 1;
                    }
                    self.gpu_dirty = true;
                } else if let Err(e) = self.edit_non_active_sidecar_guarded(path, |doc| {
                    doc.active_recipe_mut().apply_selective(&clip, mask);
                }) {
                    self.error = Some(tr_format!(
                        "Could not paste to {0} - {1}",
                        path.display(),
                        e
                    ));
                } else {
                    count += 1;
                }
            }
            self.refresh();
            self.status_banner = Some(tr_format!(
                "Pasted develop settings to {0} photo(s).",
                count
            ));
        } else if self.selected.is_some() || self.decoded.is_some() {
            self.recipe.apply_selective(&clip, mask);
            let has_stale_ai = self.recipe.masks.iter().any(|m| m.ai_stale);
            self.commit();
            self.gpu_dirty = true;
            if has_stale_ai {
                self.pending_auto_update_ai_masks = true;
                self.status_banner =
                    Some(tr("Pasted develop settings - recomputing semantic AI masks...").into());
            } else {
                self.status_banner = Some(tr("Pasted develop settings.").into());
            }
        }
    }

    pub(super) fn sync_targets(&self) -> Vec<PathBuf> {
        if self.mode == WorkspaceMode::Library && self.selected_paths.len() > 1 {
            self.ordered_selected_paths()
                .into_iter()
                .filter(|p| Some(p) != self.selected.as_ref())
                .collect()
        } else {
            self.all
                .iter()
                .filter(|e| Some(&e.path) != self.selected.as_ref())
                .map(|e| e.path.clone())
                .collect()
        }
    }

    pub(super) fn handle_copy_paste_action(&mut self, action: CopyPasteAction) {
        match action {
            CopyPasteAction::Copy(mask) => {
                self.clipboard_mask = mask;
                if self.selected.is_some() || self.decoded.is_some() {
                    self.clipboard = Some(self.recipe.clone());
                    self.status_banner = Some(tr("Copied develop settings to clipboard.").into());
                }
            }
            CopyPasteAction::Paste(mask) => {
                self.clipboard_mask = mask;
                self.apply_paste_with_mask(&mask);
            }
            CopyPasteAction::Sync(mask) => {
                self.clipboard_mask = mask;
                self.sync_folder_targets(self.sync_targets());
            }
        }
    }

    pub(super) fn sync_folder(&mut self) {
        let targets: Vec<PathBuf> = self
            .all
            .iter()
            .filter(|e| Some(&e.path) != self.selected.as_ref())
            .map(|e| e.path.clone())
            .collect();
        let count = targets.len();
        if count == 0
            || !confirm(
                tr("Sync settings"),
                tr_format!(
                    "Apply the chosen settings to {0} other photos in the current scope, including hidden results? Any selected adjustments will replace the existing ones.",
                    count
                ),
            )
        {
            return;
        }
        self.sync_folder_targets(targets);
    }

    pub(super) fn trash(&mut self, path: PathBuf, ctx: &Context) {
        if !confirm(
            tr("Move to Trash"),
            tr_format!(
                "Move {0} to the system Trash? Its sidecars will stay in the folder.",
                path.display()
            ),
        ) {
            return;
        }
        if self.selected.as_ref() == Some(&path) && self.flush_pending_brush_save().is_err() {
            return;
        }
        if let Err(e) = move_to_trash(&path) {
            self.error = Some(e.to_string());
            return;
        }
        let i = self
            .entries
            .iter()
            .position(|e| e.path == path)
            .unwrap_or_default();
        self.catalog.remove_indexed(&path);
        self.thumbs.invalidate(&path);
        self.selected_paths.remove(&path);
        self.survey_paths.retain(|p| p != &path);
        if self.candidate.as_ref() == Some(&path) {
            self.candidate = None;
        }
        self.refresh();
        if self.selected.as_ref() == Some(&path) {
            let next = self
                .entries
                .get(i)
                .or_else(|| self.entries.last())
                .map(|e| e.path.clone());
            self.select(next, ctx);
        }
    }

    pub(super) fn trash_selected(&mut self, ctx: &Context) {
        let targets = self.ordered_selected_paths();
        if targets.is_empty() {
            return;
        }
        if targets.len() == 1 {
            self.trash(targets[0].clone(), ctx);
            return;
        }
        if !confirm(
            tr("Move to Trash"),
            tr_format!(
                "Move {0} selected photos to the system Trash? Their sidecars will stay in the folder.",
                targets.len()
            ),
        ) {
            return;
        }
        if self
            .selected
            .as_ref()
            .is_some_and(|path| targets.contains(path))
            && self.flush_pending_brush_save().is_err()
        {
            return;
        }
        let mut trashed = 0usize;
        for path in &targets {
            match move_to_trash(path) {
                Ok(()) => {
                    self.catalog.remove_indexed(path);
                    self.thumbs.invalidate(path);
                    self.selected_paths.remove(path);
                    self.survey_paths.retain(|p| p != path);
                    if self.candidate.as_ref() == Some(path) {
                        self.candidate = None;
                    }
                    trashed += 1;
                }
                Err(e) => {
                    self.error = Some(tr_format!("Could not trash {0} - {1}", path.display(), e))
                }
            }
        }
        self.refresh();
        if self
            .selected
            .as_ref()
            .is_some_and(|sel| !self.entries.iter().any(|e| &e.path == sel))
        {
            self.select(self.entries.first().map(|e| e.path.clone()), ctx);
        }
        if trashed > 0 {
            self.status_banner = Some(tr_format!("Moved {0} photo(s) to Trash.", trashed));
        }
    }

    pub(super) fn execute_batch_rename_previews(&mut self, previews: &[BatchRenamePreview]) {
        self.start_relocation(super::relocation::Relocation::Rename(previews.to_vec()));
    }

    pub(super) fn batch_rename_targets(&self) -> Vec<CatalogEntry> {
        let mut by_path: HashMap<&Path, &CatalogEntry> =
            HashMap::with_capacity(self.all.len() + self.entries.len());
        for entry in &self.all {
            by_path.insert(entry.path.as_path(), entry);
        }
        for entry in &self.entries {
            by_path.insert(entry.path.as_path(), entry);
        }
        if self.selected_paths.len() > 1 {
            self.ordered_selected_paths()
                .iter()
                .filter_map(|p| by_path.get(p.as_path()).map(|e| (*e).clone()))
                .collect()
        } else if let Some(sel) = &self.selected {
            by_path
                .get(sel.as_path())
                .map(|e| (*e).clone())
                .into_iter()
                .collect()
        } else {
            Vec::new()
        }
    }
}

fn apply_quick_develop_op(recipe: &mut EditRecipe, op: &QuickDevelopOp) -> String {
    match op {
        QuickDevelopOp::ExposureDelta(delta) => {
            recipe.exposure = (recipe.exposure + delta).clamp(-5.0, 5.0);
            tr_format!("Exposure {0} EV", format_args!("{:+.2}", delta))
        }
        QuickDevelopOp::ContrastDelta(delta) => {
            recipe.contrast = (recipe.contrast + delta).clamp(-100.0, 100.0);
            tr_format!("Contrast {0}", format_args!("{:+.0}", delta))
        }
        QuickDevelopOp::TempDelta(delta) => {
            recipe.temperature = (recipe.temperature + delta).clamp(-100.0, 100.0);
            tr_format!("Temp {0}", format_args!("{:+.0}", delta))
        }
        QuickDevelopOp::VibranceDelta(delta) => {
            recipe.vibrance = (recipe.vibrance + delta).clamp(-100.0, 100.0);
            tr_format!("Vibrance {0}", format_args!("{:+.0}", delta))
        }
        QuickDevelopOp::ApplyPreset(preset) => {
            preset.apply_to(recipe);
            tr_format!("Preset: {0}", preset.name)
        }
        QuickDevelopOp::AutoTone => {
            apply_auto_tone_to_recipe(recipe, None);
            tr("Auto Tone").to_owned()
        }
        QuickDevelopOp::ToggleBw => {
            recipe.bw.enabled = !recipe.bw.enabled;
            if recipe.bw.enabled {
                tr("Black & White").to_owned()
            } else {
                tr("Color").to_owned()
            }
        }
        QuickDevelopOp::ResetAll => {
            recipe.reset_adjustments();
            tr("Reset All Settings").to_owned()
        }
    }
}
