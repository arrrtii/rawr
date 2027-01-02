//! Stale-snapshot verification, prepared photo review rows, and guarded bulk
//! non-destructive heal-spot application wired into `BatchHistory` undo.

use super::super::batch_history::{Batch, Change as BatchChange};
use super::super::types::BulkEditOutcome;
use super::model::{
    ApplyOptions, PhotoReviewRow, SensorDefect, SensorFingerprint, SensorPreviewImage,
};
use super::transforms::{
    SensorMapper, apply_spot_plan_to_recipe, build_photo_spot_plan, describe_transforms,
};
use crate::i18n::tr;
use rawr_catalog::{CatalogService, load_sidecar_checked};
use rawr_core::{EditRecipe, SidecarDocument};
use rawr_decode::DecodedImage;
use rawr_optics::{LensDatabase, OpticsQuery, OpticsResolution};
use rawr_platform::ai_cache::canonicalize_media_identity;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::SystemTime;

/// File + sidecar-recipe fingerprint verified right before mutating a photo on Apply
/// so concurrent disk or Develop edits are never silently overwritten.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PhotoSnapshot {
    pub identity: PathBuf,
    len: u64,
    modified: SystemTime,
    recipe_hash: u64,
}

impl PhotoSnapshot {
    pub(super) fn read(path: &Path, doc: &SidecarDocument) -> Result<Self, String> {
        let meta = path
            .metadata()
            .map_err(|e| tr_format!("Could not inspect {0}: {1}", display_name(path), e))?;
        let modified = meta.modified().map_err(|e| {
            tr_format!(
                "Could not read timestamp for {0}: {1}",
                display_name(path),
                e
            )
        })?;
        let mut hasher = DefaultHasher::new();
        serde_json::to_vec(&(&doc.active_copy_id, &doc.ai_enhance, doc.active_recipe()))
            .map_err(|e| e.to_string())?
            .hash(&mut hasher);
        Ok(Self {
            identity: canonicalize_media_identity(path),
            len: meta.len(),
            modified,
            recipe_hash: hasher.finish(),
        })
    }

    pub(super) fn checked(&self, path: &Path) -> Result<SidecarDocument, String> {
        let loaded = load_sidecar_checked(path);
        if let Some(err) = loaded.rawr_json_error {
            return Err(err.to_string());
        }
        let doc = loaded.doc;
        let current = Self::read(path, &doc)?;
        if *self != current {
            return Err(tr("Source or edits changed after preview. Skipped.").to_owned());
        }
        Ok(doc)
    }
}

/// Lightweight per-photo state cached after Scan or Compatibility Check so toggling defects
/// or Apply options recomputes plans instantaneously without re-decoding files.
#[derive(Debug, Clone)]
pub(super) struct PreparedPhoto {
    pub path: PathBuf,
    pub display_name: String,
    pub sensor: Option<SensorFingerprint>,
    pub snapshot: Option<PhotoSnapshot>,
    pub compatibility_error: Option<String>,
    pub sidecar_error: Option<String>,
    pub recipe: Option<EditRecipe>,
    pub optics: Option<OpticsResolution>,
    pub selected: bool,
}

impl PreparedPhoto {
    pub(super) fn to_review_row(
        &self,
        map_id: &str,
        defects: &[SensorDefect],
        options: ApplyOptions,
        preview: Option<&SensorPreviewImage>,
    ) -> PhotoReviewRow {
        let (plan, transform_summary) = match (&self.sensor, &self.recipe) {
            (Some(sensor), Some(recipe))
                if self.compatibility_error.is_none() && self.sidecar_error.is_none() =>
            {
                let mapper = SensorMapper::new(
                    sensor.sensor_width,
                    sensor.sensor_height,
                    &recipe.geometry,
                    self.optics.as_ref(),
                );
                let matching_preview = preview.filter(|p| p.source_name == self.display_name);
                let plan = build_photo_spot_plan(
                    map_id,
                    defects,
                    recipe,
                    &mapper,
                    options,
                    matching_preview,
                );
                let has_optics = self.optics.as_ref().is_some_and(|o| {
                    (!o.field.is_identity && o.field.has_warp)
                        || o.manual.distortion_abcd[1].abs() > 1e-6
                });
                let summary =
                    describe_transforms(&recipe.geometry, has_optics, plan.heavy_transform_warning);
                (Some(plan), summary)
            }
            _ => (None, None),
        };
        PhotoReviewRow {
            path: self.path.clone(),
            display_name: self.display_name.clone(),
            compatibility_error: self.compatibility_error.clone(),
            sidecar_error: self.sidecar_error.clone(),
            plan,
            selected: self.selected,
            transform_summary,
        }
    }
}

/// Prepared per-photo entry executed inside `RawrApp::spawn_prepared_bulk_edit`.
pub(super) struct ApplyTarget {
    pub path: PathBuf,
    pub display_name: String,
    pub sensor: SensorFingerprint,
    pub snapshot: PhotoSnapshot,
    pub optics: Option<OpticsResolution>,
}

/// Executes bulk non-destructive spot application with stale-snapshot verification,
/// cooperative cancellation, user-spot protection, and shared `BatchHistory` undo.
pub(super) struct ApplyTask {
    pub map_id: String,
    pub defects: Vec<SensorDefect>,
    pub options: ApplyOptions,
    pub preview: Option<SensorPreviewImage>,
    pub cancel: Arc<AtomicBool>,
    pub progress: Arc<AtomicUsize>,
}

impl ApplyTask {
    pub(super) fn run(
        self,
        svc: &CatalogService,
        targets: Vec<ApplyTarget>,
        undo_tx: mpsc::Sender<(bool, Batch)>,
    ) -> BulkEditOutcome {
        let mut modified_paths = Vec::new();
        let mut changes = Vec::new();
        let mut first_error: Option<String> = None;
        let mut skipped_stale = 0usize;

        for (idx, target) in targets.into_iter().enumerate() {
            if self.cancel.load(Ordering::Acquire) {
                break;
            }
            self.progress.store(idx, Ordering::Release);

            let mut doc = match target.snapshot.checked(&target.path) {
                Ok(doc) => doc,
                Err(err) => {
                    skipped_stale += 1;
                    first_error.get_or_insert_with(|| format!("{} — {err}", target.display_name));
                    continue;
                }
            };

            let before = doc.active_recipe().clone();
            let mapper = SensorMapper::new(
                target.sensor.sensor_width,
                target.sensor.sensor_height,
                &before.geometry,
                target.optics.as_ref(),
            );
            let matching_preview = self
                .preview
                .as_ref()
                .filter(|p| p.source_name == target.display_name);
            let plan = build_photo_spot_plan(
                &self.map_id,
                &self.defects,
                &before,
                &mapper,
                self.options,
                matching_preview,
            );
            if !apply_spot_plan_to_recipe(
                doc.active_recipe_mut(),
                &plan,
                self.options.replace_previous_auto_spots,
            ) {
                continue;
            }

            let undo_entry = match BatchChange::reviewed(&before, &doc) {
                Ok(entry) => entry,
                Err(err) => {
                    first_error.get_or_insert_with(|| format!("{} — {err}", target.display_name));
                    continue;
                }
            };
            if self.cancel.load(Ordering::Acquire) {
                break;
            }

            if let Err(err) = svc.persist_sidecar_staged(&target.path, &doc) {
                first_error.get_or_insert_with(|| format!("{} — {err}", target.display_name));
                if !err.json_committed() {
                    continue;
                }
            }
            changes.push((target.path.clone(), undo_entry));
            modified_paths.push(target.path);
        }

        let _ = undo_tx.send((false, changes));
        let summary = if self.cancel.load(Ordering::Acquire) {
            tr_format!(
                "Stopped sensor dust apply after updating {0} photo(s).",
                modified_paths.len()
            )
        } else if skipped_stale > 0 {
            tr_format!(
                "Applied sensor dust heal spots to {0} photo(s) ({1} skipped). Use Undo sync to revert.",
                modified_paths.len(),
                skipped_stale
            )
        } else {
            tr_format!(
                "Applied sensor dust heal spots to {0} photo(s). Use Undo sync to revert.",
                modified_paths.len()
            )
        };

        BulkEditOutcome {
            summary,
            first_error,
            modified_paths,
        }
    }
}

pub(super) fn prepare_photo_sidecar(
    path: &Path,
    decoded: &DecodedImage,
    lens_db: &LensDatabase,
) -> (
    Option<PhotoSnapshot>,
    Option<String>,
    Option<EditRecipe>,
    Option<OpticsResolution>,
) {
    let loaded = load_sidecar_checked(path);
    if let Some(err) = loaded.rawr_json_error {
        return (None, Some(err.to_string()), None, None);
    }
    let doc = loaded.doc;
    let snapshot = match PhotoSnapshot::read(path, &doc) {
        Ok(snap) => snap,
        Err(err) => return (None, Some(err), None, None),
    };
    let recipe = doc.active_recipe().clone();
    let needs_optics = recipe.optics.enable_lens_profile
        || recipe.optics.distortion.abs() > 1e-4
        || recipe.optics.custom_lcp_path.is_some();
    let optics = if needs_optics {
        let query = OpticsQuery::from_metadata(&decoded.metadata);
        let res = lens_db.resolve_full(&query, decoded.width, decoded.height, &recipe.optics);
        let has_warp = (!res.field.is_identity && res.field.has_warp)
            || res.manual.distortion_abcd[1].abs() > 1e-6;
        has_warp.then_some(res)
    } else {
        None
    };
    (Some(snapshot), None, Some(recipe), optics)
}

pub(super) fn display_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| path.display().to_string())
}
