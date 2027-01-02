use super::RawrApp;
use egui::Context;
use rawr_catalog::{CatalogService, SidecarPersistError};
use rawr_core::SidecarDocument;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// One immutable snapshot can be writing. While it runs, the active sidecar
/// holds the newest committed mask edit, independent of any drag in progress.
pub(super) struct PendingBrushSave {
    session_id: u64,
    path: PathBuf,
    superseded: Arc<AtomicBool>,
    done: mpsc::Receiver<SaveResult>,
}

type SaveResult = Result<Option<Box<SidecarDocument>>, SidecarPersistError>;

struct BrushWrite {
    target: PathBuf,
    snapshot: Box<SidecarDocument>,
    cancel: Arc<AtomicBool>,
    done: mpsc::Sender<SaveResult>,
    ctx: Context,
}

/// The thread and its separate SQLite connection are created on the first
/// stroke and reused. No database open or migration is needed per stroke.
pub(super) struct BrushWriter {
    tx: mpsc::SyncSender<BrushWrite>,
    worker: JoinHandle<()>,
}

impl BrushWriter {
    fn new(root: PathBuf) -> std::io::Result<Self> {
        let (tx, rx) = mpsc::sync_channel::<BrushWrite>(1);
        let worker = thread::Builder::new()
            .name("rawr-brush-save".into())
            .spawn(move || {
                let mut catalog = None;
                while let Ok(job) = rx.recv() {
                    let result = (|| {
                        let service = match &mut catalog {
                            Some(service) => service,
                            slot => slot.insert(CatalogService::new(&root).map_err(|error| {
                                SidecarPersistError::BeforeJsonCommit(std::io::Error::other(error))
                            })?),
                        };
                        if job.cancel.load(Ordering::Acquire) {
                            return Ok(None);
                        }
                        // Once started, finish JSON, XMP and SQLite as one save.
                        service.persist_sidecar_staged(&job.target, &job.snapshot)?;
                        Ok(Some(job.snapshot))
                    })();
                    if job.done.send(result).is_err() {
                        break;
                    }
                    job.ctx.request_repaint();
                }
            })?;
        Ok(Self { tx, worker })
    }

    pub(super) fn shutdown(self) {
        drop(self.tx);
        if self.worker.join().is_err() {
            tracing::error!("Brush save worker stopped unexpectedly");
        }
    }
}

impl RawrApp {
    pub(super) fn queue_mask_save(&mut self, ctx: &Context) {
        if let Some(pending) = &self.pending_brush_save {
            pending.superseded.store(true, Ordering::Release);
        } else {
            self.start_brush_save(ctx);
        }
    }

    fn start_brush_save(&mut self, ctx: &Context) {
        let Some(path) = self.selected.clone() else {
            return;
        };
        // Denoise must hold its commit lock from reconciliation through the write.
        // Keep its existing guarded path, including damaged-sidecar protection.
        if self.pending_batch_denoise.is_some() || self.sidecar_load_error.is_some() {
            self.persist();
            return;
        }
        let gate = Arc::clone(&self.batch_commit);
        if self.guard_active_save(&gate).is_err() {
            return;
        }
        if let Err(error) = self.enqueue_brush_save(ctx, path.clone()) {
            self.error = Some(tr_format!(
                "Could not save edits for {0} - {1}",
                path.display(),
                error
            ));
        }
    }

    fn enqueue_brush_save(&mut self, ctx: &Context, path: PathBuf) -> std::io::Result<()> {
        let writer = match &mut self.brush_writer {
            Some(writer) => writer,
            slot => slot.insert(BrushWriter::new(self.catalog.cache_root().to_owned())?),
        };
        let superseded = Arc::new(AtomicBool::new(false));
        let (tx, done) = mpsc::channel();
        writer
            .tx
            .try_send(BrushWrite {
                target: path.clone(),
                snapshot: Box::new(self.sidecar.clone()),
                cancel: Arc::clone(&superseded),
                done: tx,
                ctx: ctx.clone(),
            })
            .map_err(|err| std::io::Error::other(err.to_string()))?;
        self.pending_brush_save = Some(PendingBrushSave {
            session_id: self.photo_session_id,
            path,
            superseded,
            done,
        });
        // Also detect a disconnected worker if it panics before repainting.
        ctx.request_repaint_after(Duration::from_secs(1));
        Ok(())
    }

    pub(super) fn poll_brush_save(&mut self, ctx: &Context) {
        let Some(pending) = self.pending_brush_save.take() else {
            return;
        };
        let result = match pending.done.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Disconnected) => self.brush_worker_failed(),
            Err(mpsc::TryRecvError::Empty) => {
                self.pending_brush_save = Some(pending);
                ctx.request_repaint_after(Duration::from_secs(1));
                return;
            }
        };
        if self.apply_brush_result(pending, result) {
            self.start_brush_save(ctx);
        }
    }

    fn brush_worker_failed(&mut self) -> SaveResult {
        if let Some(writer) = self.brush_writer.take() {
            writer.shutdown();
        }
        Err(SidecarPersistError::BeforeJsonCommit(
            std::io::Error::other("brush save worker stopped unexpectedly"),
        ))
    }

    /// Synchronous writers and photo transitions must never be overtaken by an
    /// older write. The ordinary brush/poll path never waits for the worker.
    pub(super) fn finish_brush_save(&mut self) {
        if let Some(pending) = self.pending_brush_save.take() {
            let result = pending
                .done
                .recv()
                .unwrap_or_else(|_| self.brush_worker_failed());
            self.apply_brush_result(pending, result);
        }
    }

    /// Returns true if the current photo has a newer stroke ready to save.
    fn apply_brush_result(&mut self, pending: PendingBrushSave, result: SaveResult) -> bool {
        let path = pending.path;
        let same_photo =
            pending.session_id == self.photo_session_id && self.selected.as_ref() == Some(&path);
        let superseded = pending.superseded.load(Ordering::Acquire);
        let current = same_photo && !superseded;
        match result {
            Ok(Some(saved)) if current && *saved == self.sidecar => {
                self.sidecar_dirty = false;
                self.sync_active_entry_in_place(&path);
            }
            Err(error) => {
                tracing::warn!(%error, photo = %path.display(), "Failed to save brush edits");
                if current {
                    self.sidecar_dirty = true;
                    self.error = Some(tr_format!(
                        "Could not save edits for {0} - {1}",
                        path.display(),
                        error
                    ));
                }
            }
            Ok(_) => {}
        }
        same_photo && superseded
    }

    pub(super) fn cancel_brush_save(&mut self) {
        if let Some(pending) = &self.pending_brush_save {
            pending.superseded.store(true, Ordering::Release);
            self.finish_brush_save();
        }
    }

    pub(super) fn flush_pending_brush_save(&mut self) -> Result<(), String> {
        if self.pending_brush_save.is_some() {
            self.persist_sidecar_if_dirty()?;
        }
        Ok(())
    }
}
