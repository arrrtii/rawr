use super::{ImportCompletion, ImportDialogState, ImportView};
use crate::i18n::tr;
use rawr_catalog::{IngestMode, IngestProgress, execute_ingest, scan_ingest_candidates};
use rawr_core::Preset;
use rawr_platform::ai_cache::canonicalize_media_identity;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tracing::info;

impl ImportDialogState {
    /// Opens the import modal and pre-populates the destination folder if none is set yet.
    pub fn open_with_defaults(&mut self, default_dest: Option<PathBuf>) {
        self.open = true;
        if let Some(dest) = default_dest
            && self.options.dest_dir.as_os_str().is_empty()
        {
            self.options.dest_dir = dest;
        }
        if !self.is_running && self.completion_emitted {
            self.progress = Arc::new(Mutex::new(IngestProgress::default()));
        }
    }

    /// Spawns a background scan of `source_dir` for supported photos and duplicate matching.
    pub fn start_scan(&mut self, source_dir: PathBuf, ctx: egui::Context) {
        self.options.source_dir = source_dir.clone();
        self.candidates.clear();
        self.scanning = true;

        let include_subfolders = self.options.include_subfolders;
        let dest_opt = if self.options.mode != IngestMode::AddInPlace
            && !self.options.dest_dir.as_os_str().is_empty()
        {
            Some(self.options.dest_dir.clone())
        } else {
            None
        };

        let (tx, rx) = mpsc::channel();
        self.scan_rx = Some(rx);

        std::thread::spawn(move || {
            let found =
                scan_ingest_candidates(&source_dir, include_subfolders, dest_opt.as_deref());
            let _ = tx.send(found);
            ctx.request_repaint();
        });
    }

    /// Returns `true` while an ingest worker thread is actively running (terminal completion
    /// is owned exclusively by [`Self::poll`] via `done_rx`).
    pub fn is_running(&self) -> bool {
        self.is_running || !self.completion_emitted
    }

    /// Drains finished background scan results and returns `Some(ImportCompletion)`
    /// exactly once when an ingest batch finishes or its worker terminates unexpectedly.
    pub fn poll(&mut self, ctx: &egui::Context) -> Option<ImportCompletion> {
        if let Some(rx) = &self.scan_rx {
            match rx.try_recv() {
                Ok(found) => {
                    self.candidates = found;
                    self.scanning = false;
                    self.scan_rx = None;
                    ctx.request_repaint();
                }
                Err(TryRecvError::Disconnected) => {
                    self.scanning = false;
                    self.scan_rx = None;
                }
                Err(TryRecvError::Empty) => {}
            }
        }

        if !self.completion_emitted {
            let terminal = match self.done_rx.as_ref().map(mpsc::Receiver::try_recv) {
                Some(Ok((final_report, view))) => {
                    self.progress = Arc::new(Mutex::new(final_report.clone()));
                    Some((final_report, view))
                }
                Some(Err(TryRecvError::Disconnected)) | None => {
                    // Worker panicked or exited without delivering completion: recover partial
                    // progress (even from a poisoned mutex) and replace `self.progress` with a
                    // fresh unpoisoned Mutex so subsequent imports never stay poisoned.
                    let mut recovered = self
                        .progress
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone();
                    recovered.finished = true;
                    recovered
                        .errors
                        .push(tr("Import worker stopped unexpectedly.").to_owned());
                    self.progress = Arc::new(Mutex::new(recovered.clone()));
                    Some((recovered, ImportView::default()))
                }
                Some(Err(TryRecvError::Empty)) => {
                    ctx.request_repaint_after(Duration::from_millis(60));
                    None
                }
            };

            if let Some((snap, view)) = terminal {
                self.is_running = false;
                self.completion_emitted = true;
                self.done_rx = None;
                return Some(ImportCompletion {
                    view,
                    mode: self.run_mode,
                    organization: self.run_organization,
                    writes_sidecar_metadata: self.run_writes_metadata,
                    imported_paths: snap.imported_paths,
                    moved_pairs: snap.moved_pairs,
                    dest_dir: self.run_dest_dir.clone(),
                    target_album_id: self.run_target_album_id,
                    skipped_duplicates: snap.skipped_duplicates,
                    errors: snap.errors,
                });
            }
        }

        None
    }

    pub(super) fn progress_snapshot(&self) -> IngestProgress {
        self.progress
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub(super) fn effective_selected_count(&self) -> usize {
        self.candidates
            .iter()
            .filter(|c| c.selected && !(self.options.skip_duplicates && c.is_duplicate))
            .count()
    }

    pub(crate) fn move_pending(&self) -> bool {
        !self.completion_emitted && self.run_mode == IngestMode::Move
    }

    pub(crate) fn cancel_ingest(&self) {
        self.cancel_flag.store(true, Ordering::Release);
    }

    pub(crate) fn will_write_sidecar_metadata(&self) -> bool {
        self.selected_preset_id.is_some()
            || !self.keywords_input.trim().is_empty()
            || self.options.initial_rating > 0
            || self.options.initial_flag != rawr_core::PickFlag::Unflagged
    }

    pub(crate) fn writes_metadata_running(&self) -> bool {
        self.is_running() && self.run_writes_metadata
    }

    #[cfg(test)]
    pub(crate) fn inject_disconnected_move_for_test(
        &mut self,
        dest_dir: PathBuf,
        partial_moved: Vec<(PathBuf, PathBuf)>,
    ) {
        let (_tx, rx) = mpsc::channel();
        self.run_mode = IngestMode::Move;
        self.run_organization = rawr_catalog::FolderOrganization::Flat;
        self.run_writes_metadata = false;
        self.run_dest_dir = dest_dir;
        self.is_running = true;
        self.completion_emitted = false;
        self.done_rx = Some(rx);
        self.progress = Arc::new(Mutex::new(IngestProgress {
            total: partial_moved.len().max(1),
            moved_pairs: partial_moved,
            ..Default::default()
        }));
    }

    pub(crate) fn start_ingest(
        &mut self,
        presets: &[Preset],
        ctx: egui::Context,
        cache_root: PathBuf,
        selected: Option<PathBuf>,
    ) {
        if !self.completion_emitted || self.is_running {
            return;
        }

        let mut run_options = self.options.clone();
        run_options.rename_template =
            if self.rename_enabled && run_options.mode != IngestMode::AddInPlace {
                let tmpl = self.rename_template.trim();
                if tmpl.is_empty() {
                    None
                } else {
                    Some(tmpl.to_owned())
                }
            } else {
                None
            };
        run_options.apply_preset = self
            .selected_preset_id
            .as_deref()
            .and_then(|id| presets.iter().find(|p| p.id == id))
            .cloned();
        run_options.add_keywords = self
            .keywords_input
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect();

        let total = self.effective_selected_count();
        let candidates_snapshot = self.candidates.clone();

        let run_writes_metadata = run_options.apply_preset.is_some()
            || !run_options.add_keywords.is_empty()
            || run_options.initial_rating > 0
            || run_options.initial_flag != rawr_core::PickFlag::Unflagged;

        self.cancel_flag.store(false, Ordering::Release);
        self.progress = Arc::new(Mutex::new(IngestProgress {
            total,
            ..Default::default()
        }));
        self.is_running = true;
        self.completion_emitted = false;
        self.run_dest_dir = if run_options.mode == IngestMode::AddInPlace {
            run_options.source_dir.clone()
        } else {
            run_options.dest_dir.clone()
        };
        self.run_target_album_id = run_options.target_album_id;
        self.run_mode = run_options.mode;
        self.run_organization = run_options.organization;
        self.run_writes_metadata = run_writes_metadata;
        let dest = self.run_dest_dir.clone();
        let (done_tx, done_rx) = mpsc::channel();
        self.done_rx = Some(done_rx);

        // Precompute active selection canonical identity BEFORE files move on disk.
        let selected_canon = selected.as_deref().map(canonicalize_media_identity);

        let progress = Arc::clone(&self.progress);
        let cancel_flag = Arc::clone(&self.cancel_flag);

        info!(
            count = total,
            mode = ?run_options.mode,
            source = %run_options.source_dir.display(),
            dest = %run_options.dest_dir.display(),
            "starting background photo ingest"
        );

        let spawn = std::thread::Builder::new()
            .name("rawr-import".into())
            .spawn(move || {
                let (final_report, view) = match rawr_catalog::CatalogService::new(&cache_root) {
                    Ok(mut service) => {
                        service.set_relocation_cancel(Arc::clone(&cancel_flag));
                        if let Some(dir) = &run_options.ai_cache_dir {
                            service.set_ai_cache_dir(dir.clone());
                        }
                        let mut report = execute_ingest(
                            &service,
                            &candidates_snapshot,
                            &run_options,
                            &cancel_flag,
                            |p| {
                                if !p.finished
                                    && let Ok(mut lock) = progress.lock()
                                {
                                    *lock = p.clone();
                                }
                                ctx.request_repaint();
                            },
                        );
                        if !report.imported_paths.is_empty()
                            && let Err(e) = service.index_paths(&report.imported_paths)
                        {
                            report
                                .errors
                                .push(tr_format!("Failed to index imported photos: {0}", e));
                        }
                        let active = report
                            .moved_pairs
                            .iter()
                            .find(|(old, _)| {
                                selected.as_ref() == Some(old)
                                    || selected_canon
                                        .as_ref()
                                        .is_some_and(|c| &canonicalize_media_identity(old) == c)
                            })
                            .map(|(_, new)| rawr_catalog::load_sidecar_checked(new))
                            .or_else(|| {
                                run_writes_metadata
                                    .then(|| {
                                        report.imported_paths.iter().find(|p| {
                                            selected.as_ref() == Some(*p)
                                                || selected_canon.as_ref().is_some_and(|c| {
                                                    &canonicalize_media_identity(p) == c
                                                })
                                        })
                                    })
                                    .flatten()
                                    .map(|p| rawr_catalog::load_sidecar_checked(p))
                            });
                        let subfolders = if !report.imported_paths.is_empty() && dest.is_dir() {
                            match service.scan_folder(&dest) {
                                Ok(_) => Some(rawr_catalog::CatalogService::list_subfolders(&dest)),
                                Err(error) => {
                                    report.errors.push(tr_format!(
                                        "Failed to scan import destination: {0}",
                                        error
                                    ));
                                    None
                                }
                            }
                        } else {
                            None
                        };
                        (report, ImportView { active, subfolders })
                    }
                    Err(e) => (
                        IngestProgress {
                            finished: true,
                            errors: vec![e.to_string()],
                            ..Default::default()
                        },
                        ImportView::default(),
                    ),
                };
                if let Ok(mut lock) = progress.lock() {
                    *lock = final_report.clone();
                }
                let _ = done_tx.send((final_report, view));
                ctx.request_repaint();
            });
        if let Err(e) = spawn {
            let err_report = IngestProgress {
                finished: true,
                errors: vec![e.to_string()],
                ..Default::default()
            };
            self.progress = Arc::new(Mutex::new(err_report.clone()));
            let (tx, rx) = mpsc::channel();
            let _ = tx.send((err_report, ImportView::default()));
            self.done_rx = Some(rx);
            self.is_running = false;
        }
    }
}
