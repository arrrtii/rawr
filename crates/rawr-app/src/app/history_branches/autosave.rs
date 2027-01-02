//! Serialize immutable branch snapshots off the brush/slider input path.
//! A writer owns at most one running snapshot and one newer replacement.
use super::{PhotoBranchStore, RawrApp, store};
use crate::i18n::tr;
use std::{path::PathBuf, sync::mpsc};

struct Snapshot {
    session_id: u64,
    path: PathBuf,
    dir: PathBuf,
    store: PhotoBranchStore,
}

struct Running {
    session_id: u64,
    path: PathBuf,
    rx: mpsc::Receiver<Result<(), String>>,
}

#[derive(Default)]
pub(super) struct Writer {
    running: Option<Running>,
    latest: Option<Snapshot>,
}

impl Writer {
    pub(super) fn is_running(&self) -> bool {
        self.running.is_some() || self.latest.is_some()
    }

    pub(super) fn discard(&mut self) {
        self.latest = None;
        self.running = None;
    }

    fn start(&mut self, snapshot: Snapshot, ctx: Option<egui::Context>) -> Result<(), String> {
        let (tx, rx) = mpsc::channel();
        let session_id = snapshot.session_id;
        let path = snapshot.path.clone();
        std::thread::Builder::new()
            .name("rawr-branch-autosave".into())
            .spawn(move || {
                let result =
                    store::save_photo_store(&snapshot.dir, &snapshot.path, &snapshot.store, false)
                        .map(|_| ());
                let _ = tx.send(result);
                if let Some(ctx) = ctx {
                    ctx.request_repaint();
                }
            })
            .map_err(|e| e.to_string())?;
        self.running = Some(Running {
            session_id,
            path,
            rx,
        });
        Ok(())
    }

    fn finish(
        &mut self,
        wait: bool,
        ctx: Option<egui::Context>,
    ) -> Option<(u64, PathBuf, Result<(), String>)> {
        loop {
            let active = self.running.as_ref()?;
            let result = if wait {
                active.rx.recv().ok()
            } else {
                match active.rx.try_recv() {
                    Ok(v) => Some(v),
                    Err(mpsc::TryRecvError::Disconnected) => None,
                    Err(mpsc::TryRecvError::Empty) => return None,
                }
            };
            let finished = self.running.take()?;
            let Some(next) = self.latest.take() else {
                return Some((
                    finished.session_id,
                    finished.path,
                    result.unwrap_or_else(|| Err(tr("History save interrupted.").into())),
                ));
            };
            let next_session = next.session_id;
            let next_path = next.path.clone();
            // The newer snapshot contains the entire branch graph for this photo.
            if let Err(e) = self.start(next, ctx.clone()) {
                return Some((next_session, next_path, Err(e)));
            }
        }
    }
}

impl RawrApp {
    pub(in crate::app) fn queue_branch_save(&mut self) {
        let Some(path) = self.selected.clone() else {
            return;
        };
        let session_id = self.photo_session_id;
        let dir = self.history_branches_dir();
        let state = &mut self.history_branches;
        if state.corrupt_notice.is_some() {
            return;
        }
        let Some(store) = state.store.clone() else {
            return;
        };
        state.store_save_dirty = true;
        let snapshot = Snapshot {
            session_id,
            path,
            dir,
            store,
        };
        if state.writer.running.is_some() {
            state.writer.latest = Some(snapshot);
        } else if let Err(error) = state.writer.start(snapshot, self.last_ctx.clone()) {
            self.error = Some(error.clone());
            state.error = Some(error);
            state.store_save_dirty = true;
        }
    }

    pub(in crate::app) fn poll_branch_save(&mut self, wait: bool) -> bool {
        let state = &mut self.history_branches;
        if let Some((session_id, path, result)) = state.writer.finish(wait, self.last_ctx.clone()) {
            let matches_loaded = state.loaded_key.as_ref() == Some(&(session_id, Some(path)));
            if matches_loaded {
                state.store_save_dirty = result.is_err();
                if let Err(e) = result {
                    self.error = Some(e.clone());
                    state.error = Some(e);
                }
            }
        }
        !state.store_save_dirty
    }

    pub(in crate::app) fn drain_branch_save(&mut self) -> bool {
        if self.poll_branch_save(true) {
            return true;
        }
        // Retain the graph and its dirty state until Retry succeeds.
        self.save_history_branches_store().is_ok()
    }
}
