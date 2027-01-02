//! Move editable Smart Previews between computers without moving the masters.
mod archive;
mod documents;
mod package;
mod panel;
mod review;
#[cfg(test)]
mod tests;

use super::{RawrApp, types::ActiveWorkerGuard};
use crate::{i18n::tr, library_view::WorkspaceMode};
use egui::{Context, TextureHandle};
use package::Saved;
use panel::Action;
use review::{Choice, Review};
use std::collections::HashSet;
use std::io;
use std::path::PathBuf;
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
    mpsc,
};
use std::time::Duration;

fn cancelled() -> io::Error {
    io::Error::new(io::ErrorKind::Interrupted, tr("Portable Shoot cancelled."))
}
fn changed() -> io::Error {
    io::Error::other(tr(
        "A photo, document or package changed. Review the files again.",
    ))
}
#[derive(Default)]
struct Progress {
    cancel: AtomicBool,
    done: AtomicUsize,
    total: AtomicUsize,
}
impl Progress {
    fn check(&self) -> io::Result<()> {
        if self.cancel.load(Ordering::Acquire) {
            Err(cancelled())
        } else {
            Ok(())
        }
    }
    fn start(&self, n: usize) {
        self.total.store(n, Ordering::Relaxed);
    }
    fn step(&self) {
        self.done.fetch_add(1, Ordering::Relaxed);
    }
}

enum Finished {
    Created(Saved),
    Extracted(PathBuf),
    Indexed(PathBuf, Vec<PathBuf>),
    Reviewed(Review),
    Compared([egui::ColorImage; 2]),
    Sent,
}
struct Job {
    rx: mpsc::Receiver<io::Result<Finished>>,
    progress: Arc<Progress>,
    title: String,
}
impl Drop for Job {
    fn drop(&mut self) {
        self.progress.cancel.store(true, Ordering::Release)
    }
}
#[derive(Default)]
pub(super) struct PortableShoot {
    open: bool,
    session: (u64, u64),
    selection: Vec<PathBuf>,
    presets: bool,
    job: Option<Job>,
    applying: Option<Arc<Progress>>,
    error: Option<String>,
    saved: Option<Saved>,
    extracted: Option<PathBuf>,
    indexed: Option<(PathBuf, Vec<PathBuf>)>,
    device: String,
    sent: bool,
    review: Option<Review>,
    previews: Option<[TextureHandle; 2]>,
}

impl PortableShoot {
    pub(super) fn is_open(&self) -> bool {
        self.open
    }
    pub(super) fn cancel(&mut self) {
        if let Some(applying) = &self.applying {
            applying.cancel.store(true, Ordering::Release);
        }
        *self = Self::default();
    }
    fn poll(&mut self, ctx: &Context) {
        let Some(job) = self.job.as_ref() else { return };
        ctx.request_repaint_after(Duration::from_millis(100));
        let result = match job.rx.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => return,
            Err(mpsc::TryRecvError::Disconnected) => Err(io::Error::other(tr(
                "Portable Shoot worker stopped unexpectedly.",
            ))),
        };
        self.job = None;
        match result {
            Err(e) => self.error = Some(e.to_string()),
            Ok(Finished::Created(saved)) => self.saved = Some(saved),
            Ok(Finished::Sent) => self.sent = true,
            Ok(Finished::Extracted(path)) => self.extracted = Some(path),
            Ok(Finished::Indexed(folder, subfolders)) => self.indexed = Some((folder, subfolders)),
            Ok(Finished::Reviewed(review)) => self.review = Some(review),
            Ok(Finished::Compared([local, remote])) => {
                self.previews = Some([
                    ctx.load_texture("shoot-local", local, egui::TextureOptions::LINEAR),
                    ctx.load_texture("shoot-incoming", remote, egui::TextureOptions::LINEAR),
                ]);
            }
        }
    }
}

fn file_dialog() -> rfd::FileDialog {
    rfd::FileDialog::new().add_filter(tr("Portable Shoot"), &["rawrshoot"])
}
fn destination(name: &str) -> Option<PathBuf> {
    let mut path = file_dialog().set_file_name(name).save_file()?;
    if path.extension().is_none() {
        path.set_extension("rawrshoot");
    }
    Some(path)
}

impl RawrApp {
    pub(super) fn open_portable_shoot(&mut self, ctx: &Context) {
        if self.workflow_panel_open() {
            return;
        }
        let mut selection = self.ordered_selected_paths();
        if selection.is_empty() {
            selection.extend(self.selected.iter().cloned());
        }
        selection.retain(|p| rawr_decode::is_supported_photo(p));
        self.portable_shoot = PortableShoot {
            open: true,
            session: (self.scope_session_id, self.photo_session_id),
            selection,
            ..Default::default()
        };
        ctx.request_repaint();
    }

    fn portable_worker(
        &mut self,
        ctx: &Context,
        title: &str,
        work: impl FnOnce(&Progress) -> io::Result<Finished> + Send + 'static,
    ) {
        let (tx, rx) = mpsc::sync_channel(1);
        let progress = Arc::new(Progress::default());
        let background = progress.clone();
        let guard = ActiveWorkerGuard::acquire(&self.active_photo_workers);
        let ctx = ctx.clone();
        let spawn = std::thread::Builder::new()
            .name("rawr-portable-shoot".into())
            .spawn(move || {
                let _guard = guard;
                let _ = tx.send(work(&background));
                ctx.request_repaint();
            });
        let panel = &mut self.portable_shoot;
        panel.error = None;
        match spawn {
            Ok(_) => {
                panel.job = Some(Job {
                    rx,
                    progress,
                    title: title.into(),
                })
            }
            Err(e) => panel.error = Some(e.to_string()),
        }
    }

    fn portable_apply(&mut self, ctx: &Context) {
        let Some(review) = self.portable_shoot.review.take() else {
            return;
        };
        let mut chosen = review.rows.iter().filter(|r| r.choice != Choice::Keep);
        let targets: HashSet<_> = chosen.clone().filter_map(|r| r.target.clone()).collect();
        let total = targets.len();
        if total == 0 {
            return;
        }
        if chosen.any(|r| r.choice == Choice::Use && r.compose() && r.path == self.selected) {
            if self.mode == WorkspaceMode::Compose {
                self.set_mode(WorkspaceMode::Library, ctx);
            }
            self.compose.clear_session_buffers();
        }
        let root = self.data_dir.clone();
        let progress = Arc::new(Progress::default());
        progress.start(total);
        self.portable_shoot.applying = Some(progress.clone());
        self.spawn_prepared_bulk_edit(targets, total, move |service| {
            review::apply(review, service, &root, &progress)
        });
    }

    pub(super) fn show_portable_shoot(&mut self, ctx: &Context) {
        if !self.portable_shoot.open {
            return;
        }
        if self.portable_shoot.applying.is_some() {
            if self.pending_bulk_edit.is_none() {
                self.portable_shoot.cancel();
                return;
            }
            ctx.request_repaint_after(Duration::from_millis(100));
        } else if self.portable_shoot.session != (self.scope_session_id, self.photo_session_id) {
            self.portable_shoot.cancel();
            self.status_banner = Some(
                tr("Portable Shoot closed because the active photo or folder changed.").into(),
            );
            return;
        }
        self.portable_shoot.poll(ctx);
        if let Some((folder, subfolders)) = self.portable_shoot.indexed.take() {
            if !self.flush_active_photo_edits_before_transition() {
                self.portable_shoot.error =
                    Some(tr("Resolve the current save error, then open the folder again.").into());
                return;
            }
            self.portable_shoot.cancel();
            self.set_mode(WorkspaceMode::Library, ctx);
            self.catalog.watch_indexed_folder(folder.clone());
            self.quick_start.open = false;
            self.last_ctx = Some(ctx.clone());
            self.finish_open(folder, subfolders, true, None, ctx);
            return;
        }
        let action = self.portable_shoot.show(ctx);
        if matches!(
            action,
            Action::Pack | Action::Return | Action::Review | Action::Apply | Action::Open
        ) && (!self.can_start_bulk_edit() || !self.flush_active_photo_edits_before_transition())
        {
            self.portable_shoot.error = Some(
                tr("Finish pending edits and resolve any save errors before continuing.").into(),
            );
            return;
        }
        match action {
            Action::None => {}
            Action::Close => {
                if let Some(progress) = &self.portable_shoot.applying {
                    progress.cancel.store(true, Ordering::Release);
                } else {
                    self.portable_shoot.cancel();
                }
            }
            Action::Pack => {
                if let Some(dest) = destination("Shoot.rawrshoot") {
                    let selection = self.portable_shoot.selection.clone();
                    let presets = self
                        .portable_shoot
                        .presets
                        .then(|| self.presets_dir.clone());
                    self.portable_worker(ctx, tr("Preparing Smart Previews"), move |p| {
                        package::pack(&selection, presets.as_deref(), &dest, p)
                            .map(Finished::Created)
                    });
                }
            }
            Action::Extract => {
                if let Some(source) = file_dialog().pick_file()
                    && let Some(parent) = rfd::FileDialog::new()
                        .set_title(tr("Create a new working folder inside"))
                        .pick_folder()
                {
                    self.portable_worker(ctx, tr("Opening Portable Shoot"), move |p| {
                        package::extract(&source, &parent, p).map(Finished::Extracted)
                    });
                }
            }
            Action::Open => {
                if let Some(folder) = self.portable_shoot.extracted.clone() {
                    let cache = self.catalog.cache_root().to_owned();
                    self.portable_worker(ctx, tr("Indexing Smart Previews"), move |p| {
                        p.check()?;
                        let service = rawr_catalog::CatalogService::new(&cache)
                            .map_err(|e| io::Error::other(e.to_string()))?;
                        service
                            .scan_folder(&folder)
                            .map_err(|e| io::Error::other(e.to_string()))?;
                        p.check()?;
                        let subfolders = rawr_catalog::CatalogService::list_subfolders(&folder);
                        Ok(Finished::Indexed(folder, subfolders))
                    });
                }
            }
            Action::Return => {
                if let Some(folder) = rfd::FileDialog::new()
                    .set_title(tr("Choose the working folder created by Portable Shoot"))
                    .pick_folder()
                    && let Some(dest) = destination("Returned edits.rawrshoot")
                {
                    self.portable_worker(ctx, tr("Preparing returned edits"), move |p| {
                        package::return_edits(&folder, &dest, p).map(Finished::Created)
                    });
                }
            }
            Action::Review => {
                if let Some(source) = file_dialog().pick_file() {
                    let files: Vec<_> = self
                        .entries
                        .iter()
                        .filter(|e| !e.is_video)
                        .map(|e| e.path.clone())
                        .collect();
                    self.portable_worker(ctx, tr("Matching originals"), move |p| {
                        review::scan(&source, &files, p).map(Finished::Reviewed)
                    });
                }
            }
            Action::Compare => {
                if let Some(review) = &self.portable_shoot.review {
                    let row = review.rows[review.selected].clone();
                    let source = review.source.clone();
                    let cache = self.ai_cache_dir.clone();
                    self.portable_worker(ctx, tr("Rendering comparison"), move |p| {
                        review::compare(&source, &row, &cache, p).map(Finished::Compared)
                    });
                }
            }
            Action::Apply => self.portable_apply(ctx),
            Action::Send => {
                if let Some(saved) = self.portable_shoot.saved.clone() {
                    let device = self.portable_shoot.device.trim().to_owned();
                    self.portable_worker(ctx, tr("Sending via Tailscale"), move |p| {
                        package::send(&saved, &device, p).map(|_| Finished::Sent)
                    });
                }
            }
        }
    }
}
