//! Library → Photo tools → Smart RAW Fusion.
//! Only a worker owns the originals, registration pyramid and full-precision sum.
//! Closing the dialog drops the command pipe and signals cooperative cancellation.
mod panel;
#[cfg(test)]
mod tests;
pub(super) mod worker;

use super::{RawrApp, types::ActiveWorkerGuard};
use crate::i18n::tr;
use egui::Context;
use rawr_merge::fusion::{MAX_FRAMES, Options};
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
};
use worker::{Command, Message, Pair, Saved};

#[derive(Default)]
pub(super) struct SmartFusion {
    session: Option<Session>,
}
impl SmartFusion {
    pub(super) fn is_open(&self) -> bool {
        self.session.is_some()
    }
    pub(super) fn cancel(&mut self) {
        self.session = None;
    }
}

struct Job {
    cancel: Arc<AtomicBool>,
    commands: mpsc::SyncSender<Command>,
    messages: mpsc::Receiver<Message>,
}
impl Drop for Job {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

enum Stage {
    Setup,
    Running,
    Review,
    Saving,
}
struct Session {
    photo: u64,
    scope: u64,
    selection: HashSet<PathBuf>,
    paths: Vec<PathBuf>,
    included: Vec<bool>,
    options: Options,
    stage: Stage,
    job: Option<Job>,
    error: Option<String>,
    progress: Option<(usize, usize, String)>,
    reports: Vec<(String, String)>,
    preview: Option<Pair>,
    detail: Option<Pair>,
    center: [f32; 2],
    detail_pending: bool,
    split: f32,
    accepted: usize,
    output: Option<PathBuf>,
}

fn label(path: &Path) -> String {
    path.file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned()
}

impl Session {
    fn launch(&mut self, app: &RawrApp, ctx: &Context) {
        let paths = self
            .paths
            .iter()
            .zip(&self.included)
            .filter(|&(_, enabled)| *enabled)
            .map(|(p, _)| p.clone())
            .collect::<Vec<_>>();
        if !(2..=MAX_FRAMES).contains(&paths.len()) {
            self.error = Some(tr("Choose at least two photos from a burst.").into());
            return;
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let (commands, rx) = mpsc::sync_channel(2);
        let (updates, messages) = mpsc::channel();
        let task = worker::Task {
            ctx: ctx.clone(),
            stop: cancel.clone(),
            updates,
            rx,
            cache: app.catalog.cache_root().to_path_buf(),
            options: self.options,
            paths,
        };
        let guard = ActiveWorkerGuard::acquire(&app.active_photo_workers);
        let result = std::thread::Builder::new()
            .name("rawr-smart-fusion".into())
            .spawn(move || {
                let _guard = guard;
                task.run();
            });
        if let Err(e) = result {
            self.error = Some(tr_format!("Could not start Smart RAW Fusion ({0}).", e));
            return;
        }
        self.reports.clear();
        self.error = None;
        self.progress = None;
        self.detail_pending = false;
        self.stage = Stage::Running;
        self.job = Some(Job {
            cancel,
            commands,
            messages,
        });
    }

    fn send(&mut self, request: Command) {
        let Some(job) = self.job.as_ref() else {
            return;
        };
        match job.commands.try_send(request) {
            Ok(()) => match request {
                Command::Detail(center) => {
                    self.center = center;
                    self.detail_pending = true;
                }
                Command::Save => self.stage = Stage::Saving,
            },
            Err(mpsc::TrySendError::Full(_)) => {
                self.error = Some(tr("Wait for the current detail preview.").into())
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                self.failed(tr("Fusion stopped unexpectedly.").into())
            }
        }
    }

    fn reset(&mut self) {
        self.job = None;
        self.preview = None;
        self.detail = None;
        self.detail_pending = false;
        self.center = [0.5; 2];
        self.output = None;
        self.error = None;
        self.progress = None;
        self.accepted = 0;
        self.stage = Stage::Setup;
    }

    fn failed(&mut self, error: String) {
        self.reset();
        self.error = Some(error);
    }

    fn poll(&mut self) -> Option<Saved> {
        loop {
            let next = self.job.as_ref()?.messages.try_recv();
            match next {
                Ok(Message::Progress(n, total, name)) => self.progress = Some((n, total, name)),
                Ok(Message::Report(name, description)) => self.reports.push((name, description)),
                Ok(Message::Ready {
                    photo,
                    detail,
                    accepted,
                    output,
                }) => {
                    self.preview = Some(photo);
                    self.detail = Some(detail);
                    self.accepted = accepted;
                    self.output = Some(output);
                    self.progress = None;
                    self.stage = Stage::Review;
                }
                Ok(Message::Detail(pair)) => {
                    self.detail_pending = false;
                    self.detail = Some(pair);
                }
                Ok(Message::Saved(saved)) => return Some(saved),
                Ok(Message::Failed(err)) => self.failed(err),
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.failed(tr("Fusion stopped unexpectedly.").into())
                }
                Err(mpsc::TryRecvError::Empty) => return None,
            }
        }
    }
}

impl RawrApp {
    pub(super) fn open_smart_fusion(&mut self, ctx: &Context) {
        if self.any_modal_open() {
            return;
        }
        let Some(base) = self
            .selected
            .clone()
            .filter(|p| rawr_decode::is_supported_photo(p))
        else {
            self.error = Some(tr("Select an active base photo for Smart RAW Fusion.").into());
            return;
        };
        if self.selected_paths.len() > MAX_FRAMES {
            self.error = Some(tr_format!(
                "Select up to {0} photos for Smart RAW Fusion.",
                MAX_FRAMES
            ));
            return;
        }
        let mut paths = self.ordered_selected_paths();
        paths.retain(|p| *p != base && rawr_decode::is_supported_photo(p));
        paths.insert(0, base);
        if !(2..=MAX_FRAMES).contains(&paths.len()) {
            self.error = Some(tr_format!(
                "Select 2 to {0} matching photos from a burst.",
                MAX_FRAMES
            ));
            return;
        }
        self.error = None;
        self.smart_fusion.session = Some(Session {
            photo: self.photo_session_id,
            scope: self.scope_session_id,
            selection: self.selected_paths.clone(),
            included: vec![true; paths.len()],
            paths,
            options: Default::default(),
            stage: Stage::Setup,
            job: None,
            error: None,
            progress: None,
            reports: Vec::new(),
            preview: None,
            detail: None,
            center: [0.5; 2],
            detail_pending: false,
            split: 0.5,
            accepted: 0,
            output: None,
        });
        ctx.request_repaint();
    }

    pub(super) fn show_smart_fusion(&mut self, ctx: &Context) {
        let Some(mut session) = self.smart_fusion.session.take() else {
            return;
        };
        if session.photo != self.photo_session_id
            || session.scope != self.scope_session_id
            || self.selected.as_ref() != session.paths.first()
            || self.selected_paths != session.selection
        {
            self.status_banner = Some(tr("Selection changed. Reopen Smart RAW Fusion.").into());
            return;
        }
        if let Some(saved) = session.poll() {
            let mut warnings = Vec::new();
            if let Some(reason) = saved.durability_error {
                warnings.push(tr_format!(
                    "Created {0}, but directory sync failed ({1}).",
                    saved.path.display(),
                    reason
                ));
            }
            if let Some(reason) = saved.index_error {
                warnings.push(tr_format!(
                    "Saved {0}, but indexing failed ({1}).",
                    saved.path.display(),
                    reason
                ));
            } else {
                self.refresh();
            }
            if !warnings.is_empty() {
                self.error = Some(warnings.join("\n"));
            }
            self.status_banner = Some(tr_format!(
                "Saved {0} · Linear DNG · {1} EV reserved for highlights",
                saved.path.display(),
                format!("{:.2}", saved.ev)
            ));
            return;
        }
        use panel::Action;
        match session.panel(ctx) {
            Action::Close => return,
            Action::Analyze => session.launch(self, ctx),
            Action::Reset => {
                session.reset();
                session.reports.clear();
            }
            Action::Detail(point) => session.send(Command::Detail(point)),
            Action::Save => session.send(Command::Save),
            Action::None => (),
        }
        self.smart_fusion.session = Some(session);
    }
}
