use super::{RawrApp, types::BulkEditOutcome};
use crate::i18n::tr;
use rawr_catalog::load_sidecar_checked;
use rawr_core::{EditRecipe, PhotoCuration, PickFlag, SidecarDocument};
use std::{path::PathBuf, sync::mpsc};

#[derive(Clone, Copy, PartialEq)]
pub(super) struct Marks(u8, PickFlag);
impl From<&PhotoCuration> for Marks {
    fn from(c: &PhotoCuration) -> Self {
        Self(c.rating, c.flag)
    }
}

#[derive(Clone)]
pub(super) enum Change {
    // Reuse the lossless sidecar codec. Hundreds of uncompressed portrait
    // mattes can otherwise outlive the review and occupy several GiB.
    Reviewed {
        copy: Option<String>,
        before: std::sync::Arc<[u8]>,
        after: std::sync::Arc<[u8]>,
    },
    Sync {
        copy: Option<String>,
        before: std::sync::Arc<EditRecipe>,
        after: std::sync::Arc<EditRecipe>,
    },
    Marks {
        before: Marks,
        after: Marks,
    },
}

impl Change {
    pub(super) fn reviewed(
        before: &EditRecipe,
        doc: &SidecarDocument,
    ) -> Result<Self, serde_json::Error> {
        Ok(Self::Reviewed {
            copy: doc.active_copy_id.clone(),
            before: serde_json::to_vec(before)?.into(),
            after: serde_json::to_vec(doc.active_recipe())?.into(),
        })
    }

    fn restore(&self, doc: &mut SidecarDocument) -> bool {
        match self {
            Change::Reviewed {
                copy,
                before,
                after,
            } if doc.active_copy_id == *copy => {
                let Ok(expected) = serde_json::from_slice::<EditRecipe>(after) else {
                    return false;
                };
                if *doc.active_recipe() != expected {
                    return false;
                }
                let Ok(original) = serde_json::from_slice(before) else {
                    return false;
                };
                *doc.active_recipe_mut() = original;
                true
            }
            Change::Sync {
                copy,
                before,
                after,
            } if doc.active_copy_id == *copy && doc.active_recipe() == after.as_ref() => {
                *doc.active_recipe_mut() = before.as_ref().clone();
                true
            }
            Change::Marks { before, after } if Marks::from(&doc.curation) == *after => {
                doc.curation.rating = before.0;
                doc.curation.flag = before.1;
                true
            }
            _ => false,
        }
    }
}

pub(super) type Batch = Vec<(PathBuf, Change)>;

#[derive(Default)]
pub(super) struct BatchHistory {
    undo: Batch,
    earlier: Vec<Batch>,
    pub recent: bool,
    pending: Option<mpsc::Receiver<(bool, Batch)>>,
}

impl BatchHistory {
    pub fn record(&mut self, path: PathBuf, before: Marks, after: Marks) {
        if before != after {
            self.push(vec![(path, Change::Marks { before, after })]);
        }
    }
    pub fn push(&mut self, changes: Batch) {
        if changes.is_empty() {
            return;
        }
        if !self.undo.is_empty() {
            self.earlier.push(std::mem::take(&mut self.undo));
        }
        // Keep only the most recent full recipe sync, plus lightweight flag/rating actions.
        if !matches!(changes[0].1, Change::Marks { .. }) {
            self.earlier
                .retain(|b| matches!(b[0].1, Change::Marks { .. }));
        }
        if self.earlier.len() > 24 {
            self.earlier.remove(0);
        }
        self.undo = changes;
        self.recent = true;
    }
    pub fn start(&mut self) -> mpsc::Sender<(bool, Batch)> {
        let (tx, rx) = mpsc::channel();
        self.pending = Some(rx);
        tx
    }
    pub fn available(&self) -> bool {
        !self.undo.is_empty() && self.pending.is_none()
    }
    pub fn label(&self) -> &'static str {
        if matches!(
            self.undo.first(),
            Some((_, Change::Sync { .. } | Change::Reviewed { .. }))
        ) {
            tr("Undo sync")
        } else {
            tr("Undo rating / flag")
        }
    }
    pub fn poll(&mut self) {
        if let Some(rx) = &self.pending {
            match rx.try_recv() {
                Ok((restore, changes)) => {
                    if restore {
                        self.undo = if changes.is_empty() {
                            self.earlier.pop().unwrap_or_default()
                        } else {
                            changes
                        };
                        self.recent = false;
                    } else {
                        self.push(changes);
                    }
                    self.pending = None;
                }
                Err(mpsc::TryRecvError::Disconnected) => self.pending = None,
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
    }
}

impl RawrApp {
    pub(super) fn sync_folder_targets(&mut self, mut targets: Vec<PathBuf>) {
        targets.retain(|p| self.selected.as_ref() != Some(p));
        if targets.is_empty() || !self.can_start_bulk_edit() {
            return;
        }
        let mask = self.clipboard_mask;
        let recipe = self.recipe.clone();
        let tx = self.batch_history.start();
        let work = targets.clone();
        self.spawn_bulk_edit(&targets, targets.len(), move |svc| {
            let mut first_error = None;
            let mut modified_paths = Vec::new();
            let mut changes = Vec::new();
            for path in work {
                let loaded = load_sidecar_checked(&path);
                if let Some(e) = loaded.rawr_json_error {
                    first_error.get_or_insert_with(|| {
                        tr_format!("Could not sync {0} - {1}", path.display(), e)
                    });
                    continue;
                }
                let mut doc = loaded.doc;
                let before = std::sync::Arc::new(doc.active_recipe().clone());
                doc.active_recipe_mut().apply_selective(&recipe, &mask);
                if doc.active_recipe() == before.as_ref() {
                    continue;
                }
                if let Err(e) = svc.persist_sidecar_staged(&path, &doc) {
                    first_error.get_or_insert_with(|| {
                        tr_format!("Could not sync {0} - {1}", path.display(), e)
                    });
                    if !e.json_committed() {
                        continue;
                    }
                }
                let after = std::sync::Arc::new(doc.active_recipe().clone());
                changes.push((
                    path.clone(),
                    Change::Sync {
                        copy: doc.active_copy_id,
                        before,
                        after,
                    },
                ));
                modified_paths.push(path);
            }
            let _ = tx.send((false, changes));
            BulkEditOutcome {
                summary: tr_format!(
                    "Synced develop settings to {0} photo(s).",
                    modified_paths.len()
                ),
                modified_paths,
                first_error,
            }
        });
    }

    pub(super) fn undo_batch(&mut self) {
        if !self.batch_history.available()
            || !self.can_start_bulk_edit()
            || !self.flush_active_photo_edits_before_transition()
        {
            return;
        }
        let work = self.batch_history.undo.clone();
        let targets: Vec<_> = work.iter().map(|(p, _)| p.clone()).collect();
        let tx = self.batch_history.start();
        self.spawn_bulk_edit(&targets, targets.len(), move |svc| {
            let mut modified_paths = Vec::new();
            let mut first_error = None;
            let mut retry = Vec::new();
            let mut skipped = 0;
            for (path, change) in work {
                let loaded = load_sidecar_checked(&path);
                let mut doc = loaded.doc;
                if !path.is_file() || loaded.rawr_json_error.is_some() || !change.restore(&mut doc)
                {
                    skipped += 1;
                    continue;
                }
                if let Err(e) = svc.persist_sidecar_staged(&path, &doc) {
                    first_error.get_or_insert_with(|| {
                        tr_format!("Could not undo {0} - {1}", path.display(), e)
                    });
                    if !e.json_committed() {
                        retry.push((path, change));
                        continue;
                    }
                }
                modified_paths.push(path);
            }
            skipped += retry.len();
            let _ = tx.send((true, retry));
            BulkEditOutcome {
                summary: tr_format!(
                    "Restored {0} photo(s). Skipped {1} changed or unavailable photo(s).",
                    modified_paths.len(),
                    skipped
                ),
                first_error,
                modified_paths,
            }
        });
    }
}
