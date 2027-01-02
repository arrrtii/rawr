//! Burst review is read-only until the user accepts a set of patches. The
//! worker has no access to the catalog or the live Compose document.
mod detail;
mod fill;
mod review;
#[cfg(test)]
mod tests;
mod worker;

use super::{RawrApp, types::ActiveWorkerGuard};
use crate::{i18n::tr, library_view::WorkspaceMode};
use egui::{Context, Rect, TextureHandle};
use rawr_ai::burst::{Expression, Patch};
use rawr_core::ComposeLayer;
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
};

#[derive(Clone, Copy, PartialEq)]
enum Tool {
    Group,
    Remove,
    Detail,
}

impl Tool {
    fn title(self) -> &'static str {
        match self {
            Self::Group => tr("Perfect Group Photo"),
            Self::Remove => tr("Intelligent Object Removal"),
            Self::Detail => tr("Detail Recovery"),
        }
    }

    fn draws_region(self) -> bool {
        matches!(self, Self::Remove | Self::Detail)
    }
}

fn filename(path: &Path) -> String {
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

#[derive(Clone, Copy)]
struct DetailChoice {
    rank: Option<usize>,
    sharpness: f32,
    sharpness_ratio: Option<f32>,
    similarity: Option<f32>,
}

struct OptionView {
    texture: TextureHandle,
    source: Source,
    label: String,
    expression: Option<Expression>,
    detail: Option<DetailChoice>,
}

#[derive(Clone, Copy)]
enum Source {
    Original,
    Donor(usize, Patch),
    Reconstruction,
}

struct Row {
    rect: Rect,
    options: Vec<OptionView>,
    selected: usize,
    recommended: usize,
}

enum Request {
    Search([f32; 4]),
    Reconstruct([f32; 4]),
    Apply(Vec<(usize, Source)>),
}

enum Message {
    Progress(String),
    Warning(String),
    Base(TextureHandle),
    Review(Vec<Row>, String),
    Reconstructed(OptionView, String),
    Layers(Vec<ComposeLayer>),
    Failed(String),
}

pub(super) struct Session {
    tool: Tool,
    path: PathBuf,
    photo_session: u64,
    scope_session: u64,
    base_revision: u64,
    doc_revision: u64,
    cancel: Arc<AtomicBool>,
    receive: mpsc::Receiver<Message>,
    send: mpsc::Sender<Request>,
    review: review::Review,
    pending: Option<Vec<ComposeLayer>>,
}

impl Drop for Session {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

impl RawrApp {
    // The catalog already has the uncollapsed scope in memory. Keep the eight
    // nearest captures without a folder scan, requery or unbounded sort.
    fn nearby_frames(&self, path: &Path) -> Vec<PathBuf> {
        let Some(base) = self.all.iter().find(|f| f.path == path) else {
            return Vec::new();
        };
        let mut nearest = std::collections::BinaryHeap::new();
        for f in &self.all {
            if f.path == path || f.is_video || f.folder != base.folder {
                continue;
            }
            let same_stack = base.stack_id.is_some() && f.stack_id == base.stack_id;
            let seconds = f
                .capture_timestamp_unix
                .zip(base.capture_timestamp_unix)
                .map_or(u64::MAX, |(x, y)| x.abs_diff(y));
            if !same_stack && (seconds > 5 || f.camera_model != base.camera_model) {
                continue;
            }
            nearest.push((!same_stack, seconds, &f.path));
            if nearest.len() > 8 {
                nearest.pop();
            }
        }
        nearest
            .into_sorted_vec()
            .into_iter()
            .map(|(_, _, p)| p.clone())
            .collect()
    }

    pub(super) fn start_group_photo(&mut self, ctx: &Context) {
        self.start_cross_frame(Tool::Group, ctx);
    }

    pub(super) fn start_object_removal(&mut self, ctx: &Context) {
        self.start_cross_frame(Tool::Remove, ctx);
    }

    pub(super) fn start_detail_recovery(&mut self, ctx: &Context) {
        self.start_cross_frame(Tool::Detail, ctx);
    }

    fn start_cross_frame(&mut self, tool: Tool, ctx: &Context) {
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
        if let Some(error) = &self.sidecar_load_error {
            self.error = Some(error.clone());
            return;
        }
        let mut paths = self.ordered_selected_paths();
        paths.retain(|p| *p != path && !rawr_decode::is_video_file(p));
        let automatic = paths.is_empty() && tool.draws_region();
        if automatic {
            paths = self.nearby_frames(&path);
        }
        if paths.is_empty() && tool == Tool::Group {
            self.error = Some(tr("Select two or more photos from the same burst.").into());
            return;
        }
        if paths.is_empty() && tool == Tool::Detail {
            self.error = Some(
                tr("No nearby frames found. Select two or more photos from the same burst.").into(),
            );
            return;
        }
        if paths.len() >= 32 {
            self.error = Some(tr("Select up to 32 burst frames at a time.").into());
            return;
        }
        paths.insert(0, path.clone());
        let (send, commands) = mpsc::channel();
        let (updates, receive) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let review = review::Review::new(tool, &path, paths.len(), automatic);
        let task = worker::Worker::new(self, paths, ctx, updates, cancel.clone());
        let guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        let spawned = std::thread::Builder::new()
            .name("rawr-burst-composition".into())
            .spawn(move || {
                let _guard = guard;
                task.run(tool, commands);
            });
        if let Err(e) = spawned {
            self.error = Some(tr_format!("Could not start burst analysis ({0}).", e));
            return;
        }
        self.error = None;
        self.cross_frame = Some(Session {
            tool,
            path,
            photo_session: self.photo_session_id,
            scope_session: self.scope_session_id,
            base_revision: self.compose_base_revision,
            doc_revision: self.compose.document_revision(),
            cancel,
            send,
            receive,
            review,
            pending: None,
        });
    }

    pub(super) fn show_cross_frame(&mut self, ctx: &Context) {
        let Some(mut job) = self.cross_frame.take() else {
            return;
        };
        if self.photo_session_id != job.photo_session
            || self.scope_session_id != job.scope_session
            || self.selected.as_ref() != Some(&job.path)
            || job.pending.is_none()
                && (self.compose_base_revision != job.base_revision
                    || self.compose.document_revision() != job.doc_revision)
        {
            self.status_banner = Some(tr("Photo changed. Start burst analysis again.").into());
            return;
        }
        if job.pending.is_none() {
            loop {
                match job.receive.try_recv() {
                    Ok(Message::Layers(layers)) => {
                        self.set_mode(WorkspaceMode::Compose, ctx);
                        if self.mode != WorkspaceMode::Compose {
                            return;
                        }
                        job.pending = Some(layers);
                        job.review.busy = Some(tr("Opening Compose…").into());
                        ctx.request_repaint();
                        break;
                    }
                    Ok(Message::Failed(error)) => {
                        self.error = Some(error);
                        return;
                    }
                    Ok(update) => job.review.receive(update),
                    Err(mpsc::TryRecvError::Disconnected) => {
                        self.error = Some(tr("Burst analysis stopped unexpectedly.").into());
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
                        .apply_cross_frame_layers(layers, job.tool.title());
                    self.status_banner = Some(job.tool.title().into());
                }
                return;
            }
            if self.pending.is_none() && self.decoded.is_none() {
                self.error
                    .get_or_insert_with(|| tr("Could not load the base photo.").into());
                return;
            }
        }
        match job.review.show(ctx) {
            review::Action::Close => return,
            review::Action::Start(request) if job.pending.is_none() => {
                if job.send.send(request).is_err() {
                    self.error = Some(tr("Burst analysis stopped unexpectedly.").into());
                    return;
                }
            }
            _ => {}
        }
        self.cross_frame = Some(job);
    }
}
