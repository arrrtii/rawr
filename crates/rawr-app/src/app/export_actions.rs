use super::RawrApp;
use super::types::{ActiveWorkerGuard, PendingExportPrep};
use crate::export_dialog::{ExportJobTarget, ExportScope};
use crate::i18n::tr;
use crate::library_view::WorkspaceMode;
use egui::Context;
use rawr_catalog::{CatalogEntry, load_sidecar_checked};
use rawr_core::SidecarDocument;
use rawr_decode::{DecodedImage, DecodedPixels};
use rawr_export::{ExportSourceMetadata, extract_source_exif_bytes};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};
use std::time::Duration;

impl RawrApp {
    pub(super) fn build_active_export_metadata(&self) -> ExportSourceMetadata {
        let active_entry = self.selected.as_ref().and_then(|p| {
            self.entries
                .iter()
                .find(|e| &e.path == p)
                .or_else(|| self.all.iter().find(|e| &e.path == p))
        });
        Self::build_export_metadata(
            self.selected.as_deref(),
            active_entry,
            &self.sidecar,
            self.decoded.as_deref(),
        )
    }

    pub(super) fn open_export(&mut self, all: bool) {
        let scope = if all || (self.selected.is_none() && self.decoded.is_none()) {
            ExportScope::AllFiltered
        } else if self.mode == WorkspaceMode::Library && self.selected_paths.len() > 1 {
            ExportScope::Selected
        } else {
            ExportScope::Current
        };
        self.open_export_scope(scope);
    }

    pub(super) fn open_export_scope(&mut self, scope: ExportScope) {
        self.flush_catalog_if_dirty();
        if self.autosave_compose_if_dirty().is_err() {
            return;
        }
        if !self.export.is_running() {
            self.export.scope = scope;
        }
        self.export.open = true;
    }

    pub(super) fn build_export_metadata(
        _path: Option<&Path>,
        entry: Option<&CatalogEntry>,
        sidecar: &SidecarDocument,
        decoded: Option<&DecodedImage>,
    ) -> ExportSourceMetadata {
        let non_empty = |s: &str| {
            let t = s.trim();
            (!t.is_empty()).then(|| t.to_owned())
        };
        let keywords = if !sidecar.curation.keywords.is_empty() {
            sidecar.curation.keywords.clone()
        } else {
            entry.map(|e| e.keywords.clone()).unwrap_or_default()
        };
        ExportSourceMetadata {
            make: decoded.and_then(|d| non_empty(&d.metadata.make)),
            model: decoded
                .and_then(|d| non_empty(&d.metadata.model))
                .or_else(|| entry.and_then(|e| e.camera_model.clone())),
            lens: decoded
                .and_then(|d| d.metadata.lens.as_deref().and_then(non_empty))
                .or_else(|| entry.and_then(|e| e.lens.clone())),
            iso: decoded
                .and_then(|d| d.metadata.iso)
                .or_else(|| entry.and_then(|e| e.iso)),
            aperture: decoded
                .and_then(|d| d.metadata.aperture)
                .or_else(|| entry.and_then(|e| e.aperture)),
            focal_length_mm: decoded
                .and_then(|d| d.metadata.focal_length_mm)
                .or_else(|| entry.and_then(|e| e.focal_mm)),
            shutter_speed: decoded
                .and_then(|d| d.metadata.shutter_speed.as_deref().and_then(non_empty))
                .or_else(|| entry.and_then(|e| e.shutter.clone())),
            capture_date: decoded
                .and_then(|d| d.metadata.capture_date.as_deref().and_then(non_empty))
                .or_else(|| entry.and_then(|e| e.capture_date.clone())),
            title: sidecar
                .curation
                .title
                .clone()
                .or_else(|| entry.and_then(|e| e.title.clone())),
            caption: sidecar
                .curation
                .caption
                .clone()
                .or_else(|| entry.and_then(|e| e.caption.clone())),
            keywords,
            rating: sidecar.curation.rating,
            // Extracted lazily on the background export worker thread so the UI thread never blocks on EXIF disk I/O.
            source_exif_raw: None,
        }
    }

    #[cfg(test)]
    pub(super) fn build_export_jobs(
        &self,
        scope: ExportScope,
        current_name: String,
    ) -> Vec<ExportJobTarget> {
        let entry_to_job = |e: &CatalogEntry| {
            let is_active = self.selected.as_ref() == Some(&e.path);
            let mut preflight_error = None;
            let loaded_sidecar;
            let sidecar_ref = if is_active {
                if let Some(err) = &self.sidecar_load_error {
                    preflight_error = Some(err.clone());
                }
                &self.sidecar
            } else {
                let checked = load_sidecar_checked(&e.path);
                if let Some(err) = checked.rawr_json_error {
                    preflight_error = Some(err.to_string());
                }
                loaded_sidecar = checked.doc;
                &loaded_sidecar
            };
            let recipe = if is_active {
                self.recipe.clone()
            } else {
                sidecar_ref.active_recipe().clone()
            };
            let metadata = Self::build_export_metadata(
                Some(&e.path),
                Some(e),
                sidecar_ref,
                is_active.then_some(self.decoded.as_deref()).flatten(),
            );
            let ai_cache_paths = match Self::validated_ai_cache_paths_for_sidecar(
                sidecar_ref,
                Some(&e.path),
                &self.ai_cache_dir,
            ) {
                Ok(paths) => paths,
                Err(err) => {
                    if preflight_error.is_none() {
                        preflight_error = Some(err);
                    }
                    Vec::new()
                }
            };
            ExportJobTarget {
                source_name: e.file_name.clone(),
                path: Some(e.path.clone()),
                in_memory: None,
                ai_cache_paths,
                planned_output_path: None,
                preflight_error,
                recipe,
                metadata: Some(metadata),
            }
        };
        match scope {
            ExportScope::AllFiltered => self.entries.iter().map(entry_to_job).collect(),
            ExportScope::Selected => self
                .ordered_selected_paths()
                .iter()
                .filter_map(|p| {
                    self.entries
                        .iter()
                        .find(|e| &e.path == p)
                        .or_else(|| self.all.iter().find(|e| &e.path == p))
                })
                .map(entry_to_job)
                .collect(),
            ExportScope::Current => {
                let active_entry = self.selected.as_ref().and_then(|p| {
                    self.entries
                        .iter()
                        .find(|e| &e.path == p)
                        .or_else(|| self.all.iter().find(|e| &e.path == p))
                });
                let metadata = Self::build_export_metadata(
                    self.selected.as_deref(),
                    active_entry,
                    &self.sidecar,
                    self.decoded.as_deref(),
                );
                let mut preflight_error = self.sidecar_load_error.clone();
                let ai_cache_paths = match Self::validated_ai_cache_paths_for_sidecar(
                    &self.sidecar,
                    self.selected.as_deref(),
                    &self.ai_cache_dir,
                ) {
                    Ok(paths) => paths,
                    Err(err) => {
                        if preflight_error.is_none() {
                            preflight_error = Some(err);
                        }
                        Vec::new()
                    }
                };
                vec![ExportJobTarget {
                    source_name: current_name,
                    path: self.selected.clone(),
                    in_memory: self
                        .selected
                        .is_none()
                        .then(|| self.decoded.clone())
                        .flatten(),
                    ai_cache_paths,
                    planned_output_path: None,
                    preflight_error,
                    recipe: self.recipe.clone(),
                    metadata: Some(metadata),
                }]
            }
        }
    }

    pub(super) fn export_dialog(&mut self, ctx: &Context) {
        self.export.show_queue_panel(ctx);
        let (remaining_files, active_batches) = self.export.active_and_queued_counts();
        if active_batches > 0 || remaining_files > 0 {
            ctx.request_repaint_after(Duration::from_millis(120));
        }
        let name = self
            .selected
            .as_deref()
            .and_then(Path::file_name)
            .map(|s| s.to_string_lossy().into_owned())
            .or_else(|| {
                self.decoded
                    .as_ref()
                    .map(|img| img.metadata.display_name.clone())
            })
            .unwrap_or_default();
        let Some(scope) = self.export.show_export_window_scoped(
            ctx,
            &name,
            self.selected_paths.len(),
            self.entries.len(),
        ) else {
            return;
        };
        if scope == ExportScope::Current {
            let active_entry = self.selected.as_ref().and_then(|p| {
                self.entries
                    .iter()
                    .find(|e| &e.path == p)
                    .or_else(|| self.all.iter().find(|e| &e.path == p))
            });
            let metadata = Self::build_export_metadata(
                self.selected.as_deref(),
                active_entry,
                &self.sidecar,
                self.decoded.as_deref(),
            );
            let mut preflight_error = self.sidecar_load_error.clone();
            let ai_cache_paths = match Self::validated_ai_cache_paths_for_sidecar(
                &self.sidecar,
                self.selected.as_deref(),
                &self.ai_cache_dir,
            ) {
                Ok(paths) => paths,
                Err(err) => {
                    if preflight_error.is_none() {
                        preflight_error = Some(err);
                    }
                    Vec::new()
                }
            };
            let jobs = vec![ExportJobTarget {
                source_name: name,
                path: self.selected.clone(),
                in_memory: self
                    .selected
                    .is_none()
                    .then(|| self.decoded.clone())
                    .flatten(),
                ai_cache_paths,
                planned_output_path: None,
                preflight_error,
                recipe: self.recipe.clone(),
                metadata: Some(metadata),
            }];
            self.export
                .start_export_batch(jobs, Arc::clone(&self.lens_db), ctx.clone());
            return;
        }
        if self.pending_export_prep.is_some() {
            self.status_banner =
                Some(tr("Export batch preparation already in progress...").to_owned());
            return;
        }
        let entries_snapshot: Vec<CatalogEntry> = match scope {
            ExportScope::AllFiltered => self.entries.clone(),
            ExportScope::Selected => self
                .ordered_selected_paths()
                .iter()
                .filter_map(|p| {
                    self.entries
                        .iter()
                        .find(|e| &e.path == p)
                        .or_else(|| self.all.iter().find(|e| &e.path == p))
                        .cloned()
                })
                .collect(),
            ExportScope::Current => unreachable!(),
        };
        let active_path = self.selected.clone();
        let active_sidecar = self.sidecar.clone();
        let active_sidecar_err = self.sidecar_load_error.clone();
        let active_recipe = self.recipe.clone();
        let active_decoded = self.decoded.clone();
        let ai_cache_dir = self.ai_cache_dir.clone();
        let count = entries_snapshot.len();
        let (tx, rx) = mpsc::channel();
        self.pending_export_prep = Some(PendingExportPrep {
            settings: self.export.settings.clone(),
            include_compose_layers: self.export.include_compose_layers,
            rx,
        });
        self.status_banner = Some(tr_format!("Preparing {0} photo(s) for export...", count));
        let ctx_bg = ctx.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        std::thread::Builder::new()
            .name("rawr-export-prep".to_owned())
            .spawn(move || {
                let _worker_guard = worker_guard;
                let jobs: Vec<ExportJobTarget> = entries_snapshot
                    .par_iter()
                    .map(|e| {
                        let is_active = active_path.as_ref() == Some(&e.path);
                        let mut preflight_error = None;
                        let loaded_sidecar;
                        let sidecar_ref = if is_active {
                            if let Some(err) = &active_sidecar_err {
                                preflight_error = Some(err.clone());
                            }
                            &active_sidecar
                        } else {
                            let checked = load_sidecar_checked(&e.path);
                            if let Some(err) = checked.rawr_json_error {
                                preflight_error = Some(err.to_string());
                            }
                            loaded_sidecar = checked.doc;
                            &loaded_sidecar
                        };
                        let recipe = if is_active {
                            active_recipe.clone()
                        } else {
                            sidecar_ref.active_recipe().clone()
                        };
                        let metadata = Self::build_export_metadata(
                            Some(&e.path),
                            Some(e),
                            sidecar_ref,
                            is_active.then_some(active_decoded.as_deref()).flatten(),
                        );
                        let ai_cache_paths = match Self::validated_ai_cache_paths_for_sidecar(
                            sidecar_ref,
                            Some(&e.path),
                            &ai_cache_dir,
                        ) {
                            Ok(paths) => paths,
                            Err(err) => {
                                if preflight_error.is_none() {
                                    preflight_error = Some(err);
                                }
                                Vec::new()
                            }
                        };
                        ExportJobTarget {
                            source_name: e.file_name.clone(),
                            path: Some(e.path.clone()),
                            in_memory: None,
                            ai_cache_paths,
                            planned_output_path: None,
                            preflight_error,
                            recipe,
                            metadata: Some(metadata),
                        }
                    })
                    .collect();
                let _ = tx.send(jobs);
                ctx_bg.request_repaint();
            })
            .ok();
    }

    pub(super) fn save_enhanced_dng_to_path(&mut self, out_path: &Path, ctx: &Context) {
        if self.pending_dng_export.is_some() {
            self.status_banner = Some(tr("Enhanced DNG export is already running...").to_owned());
            return;
        }
        let Some(img) = self.decoded.clone() else {
            self.error = Some(tr("No active photo loaded to save as Enhanced DNG.").to_owned());
            return;
        };
        let active_entry = self
            .selected
            .as_ref()
            .and_then(|p| {
                self.entries
                    .iter()
                    .find(|e| &e.path == p)
                    .or_else(|| self.all.iter().find(|e| &e.path == p))
            })
            .cloned();
        let selected_path = self.selected.clone();
        if selected_path
            .as_deref()
            .is_some_and(|src| rawr_export::paths_refer_to_same_file(out_path, src))
        {
            self.error = Some(
                tr("Refusing to overwrite the original source photo with an Enhanced DNG.")
                    .to_owned(),
            );
            return;
        }
        let sidecar = self.sidecar.clone();
        let out_path = out_path.to_path_buf();
        let (tx, rx) = mpsc::channel();
        self.pending_dng_export = Some(rx);
        self.error = None;
        self.status_banner = Some(tr("Saving Enhanced Linear DNG...").to_owned());
        let ctx_bg = ctx.clone();
        let worker_guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        std::thread::spawn(move || {
            let _worker_guard = worker_guard;
            let res: Result<PathBuf, String> = (|| {
                let converted;
                let linear_img: &DecodedImage = match &img.pixels {
                    DecodedPixels::LinearRec2020F16 { .. } => &img,
                    DecodedPixels::RawMosaic { .. } => {
                        converted = rawr_ai::denoise_decoded_image(&img, 0.0);
                        &converted
                    }
                };
                let DecodedPixels::LinearRec2020F16 { rgba_f16 } = &linear_img.pixels else {
                    return Err(tr("Failed to convert active image to Linear Rec.2020.").to_owned());
                };
                let mut meta = Self::build_export_metadata(
                    selected_path.as_deref(),
                    active_entry.as_ref(),
                    &sidecar,
                    Some(&img),
                );
                meta.source_exif_raw = selected_path.as_deref().and_then(extract_source_exif_bytes);
                rawr_export::write_linear_dng_from_linear_rec2020_f16(
                    &out_path,
                    linear_img.width,
                    linear_img.height,
                    rgba_f16,
                    Some(&meta),
                )
                .map(|()| out_path)
                .map_err(|e| tr_format!("Failed to save Enhanced DNG: {0}", e))
            })();
            let _ = tx.send(res);
            ctx_bg.request_repaint();
        });
    }
}
