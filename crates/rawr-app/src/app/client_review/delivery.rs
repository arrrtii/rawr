//! Delivery actions for Client Review & Approval:
//! creating/updating RAWr Collections (Albums) from verified client feedback,
//! resolving trusted source paths into catalog keys, and syncing optional curation marks.

use super::super::RawrApp;
use super::super::types::{BULK_EDIT_ASYNC_THRESHOLD, BulkEditOutcome};
use super::store::{self, CollectionSelectionKind, now_unix_secs};
use crate::i18n::tr;
use crate::library_view::WorkspaceMode;
use egui::Context;
use rawr_catalog::{CatalogFilter, CatalogScope};
use rawr_core::{PhotoCuration, PickFlag};
use rawr_export::web_gallery::ReviewDecision;
use rawr_platform::ai_cache::canonicalize_media_identity;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

impl RawrApp {
    /// Creates a new RAWr Collection (Album) — or adds to an existing album — containing
    /// only verified photos matching the selected review criteria (defaults to Approved photos).
    pub(super) fn create_collection_from_client_review(&mut self, ctx: &Context) {
        let Some(session) = self.client_review.selected_session().cloned() else {
            self.client_review.error = Some(tr("Select a review session first.").to_owned());
            return;
        };
        let selection = self.client_review.draft.collection_kind;
        let matching = session.verified_matching_bindings(selection);
        if matching.is_empty() {
            self.client_review.error = Some(tr_format!(
                "No verified photos match \"{0}\".",
                tr(selection.label())
            ));
            return;
        }

        let (catalog_paths, missing_count) =
            match self.resolve_catalog_paths_for_bindings(&matching) {
                Ok(res) => res,
                Err(err) => {
                    self.client_review.error = Some(err);
                    return;
                }
            };
        if catalog_paths.is_empty() {
            self.client_review.error = Some(
                tr("None of the matching approved photos could be found on disk or in the catalog.")
                    .to_owned(),
            );
            return;
        }

        let (album_id, album_name, created_new) = if let Some(existing_id) =
            self.client_review.draft.collection_target_album_id
        {
            let name = self.album_name(existing_id);
            (existing_id, name, false)
        } else {
            let desired = self.client_review.draft.collection_name.trim().to_owned();
            if desired.is_empty() {
                self.client_review.error = Some(tr("Enter a collection name first.").to_owned());
                return;
            }
            match self.catalog.create_album(&desired) {
                Ok(id) => (id, desired, true),
                Err(err) => {
                    self.client_review.error = Some(tr_format!(
                        "Could not create collection \"{0}\": {1}",
                        desired,
                        err
                    ));
                    return;
                }
            }
        };

        let added = match self.catalog.add_photos_to_album(album_id, &catalog_paths) {
            Ok(n) => n,
            Err(err) => {
                self.client_review.error = Some(tr_format!(
                    "Could not add approved photos to collection \"{0}\": {1}",
                    album_name,
                    err
                ));
                return;
            }
        };

        self.bump_albums_revision();
        self.refresh();

        let mut updated = session;
        updated.created_album_id = Some(album_id);
        updated.created_collection_name = Some(album_name.clone());
        updated.updated_unix_secs = now_unix_secs();
        let session_saved = self.persist_updated_session(updated, None);

        let verb = if created_new {
            tr("Created collection")
        } else {
            tr("Updated collection")
        };
        let summary = if missing_count > 0 {
            tr_format!(
                "{0} \"{1}\" with {2} photo(s) ({3} offline/missing skipped).",
                verb,
                album_name,
                added,
                missing_count
            )
        } else {
            tr_format!("{0} \"{1}\" with {2} photo(s).", verb, album_name, added)
        };
        if session_saved {
            self.client_review.error = None;
        }
        self.client_review.status = Some(summary.clone());
        self.status_banner = Some(summary);

        if session_saved && self.client_review.draft.open_collection_in_library {
            self.open_collection_in_library(album_id, ctx);
        }
    }

    pub(super) fn open_collection_in_library(&mut self, album_id: i64, ctx: &Context) {
        self.set_scope(CatalogScope::Album(album_id));
        self.refresh();
        self.set_mode(WorkspaceMode::Library, ctx);
        self.client_review.cancel();
    }

    /// Resolves trusted session `source_path` bindings to exact SQLite catalog keys, scanning
    /// parent folders for online files that have not been indexed yet.
    fn resolve_catalog_paths_for_bindings(
        &self,
        bindings: &[&store::SessionPhotoBinding],
    ) -> Result<(Vec<PathBuf>, usize), String> {
        let all_filter = CatalogFilter {
            collapse_stacks: false,
            ..Default::default()
        };
        let mut indexed = self
            .catalog
            .query_scope(&CatalogScope::AllPhotos, &all_filter)
            .map_err(|e| tr_format!("Could not query catalog photos: {0}", e))?;
        let mut by_canon: HashMap<PathBuf, PathBuf> = indexed
            .iter()
            .map(|e| (canonicalize_media_identity(&e.path), e.path.clone()))
            .collect();

        let mut missing_paths = Vec::new();
        for binding in bindings {
            let canon = canonicalize_media_identity(&binding.source_path);
            if !by_canon.contains_key(&canon) && binding.source_path.is_file() {
                missing_paths.push(binding.source_path.clone());
            }
        }
        if !missing_paths.is_empty() {
            self.catalog
                .index_paths(&missing_paths)
                .map_err(|e| tr_format!("Could not index approved photos in catalog: {0}", e))?;
            indexed = self
                .catalog
                .query_scope(&CatalogScope::AllPhotos, &all_filter)
                .map_err(|e| tr_format!("Could not query catalog photos after scan: {0}", e))?;
            by_canon = indexed
                .into_iter()
                .map(|e| (canonicalize_media_identity(&e.path), e.path))
                .collect();
        }

        let mut resolved = Vec::with_capacity(bindings.len());
        let mut seen = HashSet::with_capacity(bindings.len());
        let mut missing = 0usize;
        for binding in bindings {
            let canon = canonicalize_media_identity(&binding.source_path);
            if let Some(catalog_path) = by_canon.get(&canon) {
                if seen.insert(catalog_path.clone()) {
                    resolved.push(catalog_path.clone());
                }
            } else {
                missing += 1;
            }
        }
        Ok((resolved, missing))
    }

    /// Explicitly syncs verified client approvals (Picked) and/or favorites (5-star) onto
    /// RAWr photo curation metadata using RAWr's guarded sidecar writers.
    pub(super) fn sync_client_marks_to_catalog(&mut self) {
        let mark_approved = self.client_review.draft.sync_approved_as_picked;
        let mark_favorites = self.client_review.draft.sync_favorites_as_five_star;
        if !mark_approved && !mark_favorites {
            self.client_review.error =
                Some(tr("Enable at least one mark option to sync to RAWr.").to_owned());
            return;
        }
        let Some(session) = self.client_review.selected_session().cloned() else {
            return;
        };
        let Some(fb) = &session.feedback else {
            self.client_review.error = Some(tr("Import client feedback first.").to_owned());
            return;
        };

        let mut updates: Vec<(PathBuf, bool, bool)> = Vec::new();
        for binding in &session.photos {
            let Some(rec) = fb.photos.iter().find(|r| r.photo_id == binding.photo_id) else {
                continue;
            };
            if !rec.association.is_verified() || !binding.source_path.is_file() {
                continue;
            }
            let set_pick = mark_approved && rec.decision == ReviewDecision::Approved;
            let set_five = mark_favorites && rec.favorite;
            if set_pick || set_five {
                updates.push((binding.source_path.clone(), set_pick, set_five));
            }
        }
        if updates.is_empty() {
            self.client_review.status = Some(
                tr("No online verified photos matched the selected curation marks.").to_owned(),
            );
            return;
        }

        let apply_flags = |c: &mut PhotoCuration, set_pick: bool, set_five: bool| {
            if set_pick {
                c.flag = PickFlag::Picked;
            }
            if set_five {
                c.rating = 5;
            }
        };

        if updates.len() > BULK_EDIT_ASYNC_THRESHOLD {
            if !self.can_start_bulk_edit() {
                return;
            }
            let total = updates.len();
            let mut active_saved = 0usize;
            let mut active_error = None;
            if let Some(sel) = self.selected.clone()
                && let Some(pos) = updates.iter().position(|(p, _, _)| p == &sel)
            {
                let (_, set_pick, set_five) = updates.remove(pos);
                apply_flags(&mut self.sidecar.curation, set_pick, set_five);
                self.sidecar_dirty = true;
                match self.try_persist() {
                    Ok(()) => active_saved = 1,
                    Err(e) => active_error = Some(e),
                }
            }
            let bg_targets: Vec<PathBuf> = updates.iter().map(|(p, _, _)| p.clone()).collect();
            self.spawn_bulk_edit(&bg_targets, total, move |svc| {
                let mut count = active_saved;
                let mut first_error = active_error;
                let mut modified_paths = Vec::with_capacity(updates.len());
                for (path, set_pick, set_five) in updates {
                    match svc.update_curation_quick(&path, |c| {
                        apply_flags(c, set_pick, set_five);
                    }) {
                        Ok(_) => {
                            count += 1;
                            modified_paths.push(path);
                        }
                        Err(e) => {
                            if first_error.is_none() {
                                first_error = Some(tr_format!(
                                    "Could not update curation for {0} - {1}",
                                    path.display(),
                                    e
                                ));
                            }
                        }
                    }
                }
                BulkEditOutcome {
                    summary: tr_format!("Applied client review marks to {0} photo(s).", count),
                    first_error,
                    modified_paths,
                }
            });
            self.client_review.status = Some(tr_format!(
                "Applying client review marks to {0} photo(s)...",
                total
            ));
            return;
        }

        let mut updated_count = 0usize;
        let mut first_error = None;
        for (path, set_pick, set_five) in updates {
            let res = if self.selected.as_deref() == Some(path.as_path()) {
                apply_flags(&mut self.sidecar.curation, set_pick, set_five);
                self.sidecar_dirty = true;
                self.try_persist()
            } else {
                self.update_non_active_curation_guarded(&path, |c| {
                    apply_flags(c, set_pick, set_five);
                })
            };
            match res {
                Ok(()) => updated_count += 1,
                Err(e) => {
                    if first_error.is_none() {
                        first_error = Some(e);
                    }
                }
            }
        }
        self.refresh();
        if let Some(err) = first_error {
            self.client_review.error = Some(err);
        }
        if updated_count > 0 {
            let msg = tr_format!(
                "Applied client review marks to {0} photo(s).",
                updated_count
            );
            self.client_review.status = Some(msg.clone());
            self.status_banner = Some(msg);
        }
    }

    pub(super) fn suggest_unique_collection_name(
        &self,
        title: &str,
        kind: CollectionSelectionKind,
    ) -> String {
        let base_title = title.trim();
        let base = if base_title.is_empty() {
            format!("Client Review - {}", kind.default_suffix())
        } else {
            format!("{base_title} - {}", kind.default_suffix())
        };
        let exists = |cand: &str| {
            self.albums
                .iter()
                .any(|a| a.name.eq_ignore_ascii_case(cand))
        };
        if !exists(&base) {
            return base;
        }
        for idx in 2usize..1000 {
            let candidate = format!("{base} ({idx})");
            if !exists(&candidate) {
                return candidate;
            }
        }
        base
    }
}
