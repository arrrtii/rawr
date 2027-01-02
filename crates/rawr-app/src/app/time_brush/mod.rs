//! Paint the exposure window of a selected burst on a developed base.
//! The live Compose document is touched only after an explicit final apply.
mod alignment;
mod blend;
pub(super) mod mask;
#[cfg(test)]
mod math_tests;
mod panel;
#[cfg(test)]
mod tests;
mod worker;

use super::{RawrApp, types::ActiveWorkerGuard};
use crate::{i18n::tr, library_view::WorkspaceMode};
use blend::{Effect, Plan};
use egui::{Context, TextureHandle};
use rawr_core::ComposeLayer;
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
};

const MAX_FRAMES: usize = 16;

fn filename(path: &Path) -> String {
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

enum Request {
    Analyze(bool),
    Preview(Effect),
    Apply(Vec<Plan>),
}

enum Update {
    Progress(String),
    Ready {
        names: Vec<String>,
        warnings: Vec<String>,
        base: TextureHandle,
        base_index: usize,
    },
    Preview(Effect, Vec<u8>),
    Layers(Vec<ComposeLayer>),
    Retry(String),
    Failed(String),
}

struct Session {
    path: PathBuf,
    photo_session: u64,
    scope_session: u64,
    base_revision: u64,
    doc_revision: u64,
    stop: Arc<AtomicBool>,
    send: mpsc::SyncSender<Request>,
    receive: mpsc::Receiver<Update>,
    panel: panel::Panel,
    preview_pending: bool,
    pending: Option<Vec<ComposeLayer>>,
}

impl Drop for Session {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
    }
}

#[derive(Default)]
pub(super) struct TimeBrush(Option<Box<Session>>);

impl TimeBrush {
    pub(super) fn is_open(&self) -> bool {
        self.0.is_some()
    }
    pub(super) fn cancel(&mut self) {
        self.0 = None;
    }
}

impl RawrApp {
    pub(super) fn open_time_brush(&mut self, ctx: &Context) {
        if self.any_modal_open() {
            return;
        }
        let Some(path) = self
            .selected
            .clone()
            .filter(|p| !rawr_decode::is_video_file(p))
        else {
            self.error = Some(tr("Select a base photo first.").into());
            return;
        };
        if let Some(error) = self
            .sidecar_load_error
            .as_ref()
            .or(self.compose.sidecar_load_error.as_ref())
        {
            self.error = Some(error.clone());
            return;
        }
        let mut paths = self.ordered_selected_paths();
        let base = paths.iter().position(|p| p == &path).unwrap_or_else(|| {
            paths.insert(0, path.clone());
            0
        });
        if !(2..=MAX_FRAMES).contains(&paths.len())
            || paths.iter().any(|p| rawr_decode::is_video_file(p))
        {
            self.error = Some(tr("Select 2–16 stills from the same burst.").into());
            return;
        }
        if !self.flush_active_photo_edits_before_transition() {
            return;
        }
        let (send, requests) = mpsc::sync_channel(1);
        let (updates, receive) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let worker = worker::Worker::new(self, ctx, stop.clone(), updates);
        let guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        let panel = panel::Panel::new(&path, paths.len());
        let spawned = std::thread::Builder::new()
            .name("rawr-time-brush".into())
            .spawn(move || {
                let _guard = guard;
                worker.run(paths, base, requests);
            });
        if let Err(e) = spawned {
            self.error = Some(tr_format!("Could not start Time Brush ({0}).", e));
            return;
        }
        self.error = None;
        self.time_brush.0 = Some(Box::new(Session {
            path,
            photo_session: self.photo_session_id,
            scope_session: self.scope_session_id,
            base_revision: self.compose_base_revision,
            doc_revision: self.compose.document_revision(),
            stop,
            send,
            receive,
            panel,
            preview_pending: false,
            pending: None,
        }));
        ctx.request_repaint();
    }

    pub(super) fn show_time_brush(&mut self, ctx: &Context) {
        let Some(mut job) = self.time_brush.0.take() else {
            return;
        };
        if self.photo_session_id != job.photo_session
            || self.scope_session_id != job.scope_session
            || self.selected.as_ref() != Some(&job.path)
            || job.pending.is_none()
                && (self.compose_base_revision != job.base_revision
                    || self.compose.document_revision() != job.doc_revision)
        {
            self.status_banner = Some(tr("Photo changed. Reopen Time Brush.").into());
            return;
        }
        let stopped = || tr("Time Brush stopped unexpectedly.").to_owned();
        if job.pending.is_none() {
            loop {
                match job.receive.try_recv() {
                    Ok(Update::Layers(layers)) => {
                        self.set_mode(WorkspaceMode::Compose, ctx);
                        if self.mode != WorkspaceMode::Compose {
                            return;
                        }
                        job.pending = Some(layers);
                        job.panel.busy = Some(tr("Opening Compose…").into());
                        ctx.request_repaint();
                        break;
                    }
                    Ok(Update::Failed(e)) => {
                        self.error = Some(e);
                        return;
                    }
                    Ok(msg) => {
                        if matches!(msg, Update::Preview(..)) {
                            job.preview_pending = false;
                        }
                        job.panel.receive(ctx, msg);
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        self.error = Some(stopped());
                        return;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                }
            }
        }
        if job.pending.is_some() {
            if self.mode != WorkspaceMode::Compose {
                return;
            }
            if self.compose.is_initialized_for_photo(Some(&job.path)) {
                if let Some(error) = &self.compose.sidecar_load_error {
                    self.error = Some(error.clone());
                    return;
                }
                if let Some(layers) = job.pending.take() {
                    self.compose
                        .apply_cross_frame_layers(layers, tr("Time Brush"));
                    self.status_banner = Some(
                        tr("Time Brush layers added. Edit their masks and opacity in Compose.")
                            .into(),
                    );
                }
                return;
            }
            if self.pending.is_none() && self.decoded.is_none() {
                self.error
                    .get_or_insert_with(|| tr("Could not load the base photo.").into());
                return;
            }
        }
        // Never queue a backlog of obsolete effects during a slider drag.
        let request = match job.panel.show(ctx, job.preview_pending) {
            panel::Action::Close => return,
            panel::Action::Start(request) => Some(request),
            panel::Action::None if !job.preview_pending => {
                job.panel.next_preview().map(Request::Preview)
            }
            _ => None,
        };
        if let Some(request) = request {
            job.preview_pending = matches!(request, Request::Preview(_));
            if job.send.try_send(request).is_err() {
                self.error = Some(stopped());
                return;
            }
        }
        self.time_brush.0 = Some(job);
    }
}
