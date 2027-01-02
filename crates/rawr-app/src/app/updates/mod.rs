//! An update check never performs network or disk work on the frame thread.
mod install;
mod release;
#[cfg(test)]
mod tests;

use super::RawrApp;
use crate::i18n::tr;
use egui::{Context, Id, Ui};
use install::Installed;
use release::{Platform, Release};
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

#[derive(Default)]
struct Progress {
    cancelled: AtomicBool,
    bytes: AtomicU64,
}
impl Progress {
    fn check(&self) -> Result<(), String> {
        if self.cancelled.load(Ordering::Acquire) {
            Err(tr("Cancelled").into())
        } else {
            Ok(())
        }
    }
}
enum ResultKind {
    Checked(Option<Release>),
    Installed(Installed),
    Opened,
}
enum Request {
    Check,
    Install(Release, PathBuf),
    Open(PathBuf),
}
struct Job {
    progress: Arc<Progress>,
    result: mpsc::Receiver<Result<ResultKind, String>>,
    automatic: bool,
    checking: bool,
    size: Option<u64>,
}
impl Drop for Job {
    fn drop(&mut self) {
        self.progress.cancelled.store(true, Ordering::Release);
    }
}
fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}
fn due(last: u64, time: u64) -> bool {
    last == 0 || last > time || time - last >= 86400
}

#[derive(Default)]
pub(super) struct Updater {
    pub open: bool,
    start: Option<Instant>,
    pending_prompt: bool,
    job: Option<Job>,
    available: Option<Release>,
    installed: Option<Installed>,
    error: Option<String>,
    checked: bool,
}

impl Updater {
    pub(super) fn schedule(&mut self, ctx: &Context) {
        let wait = Duration::from_secs(8);
        self.start = Some(Instant::now() + wait);
        ctx.request_repaint_after(wait);
    }
    fn begin(&mut self, ctx: &Context, request: Request, automatic: bool) {
        if self.job.is_some() {
            return;
        }
        self.error = None;
        self.pending_prompt = false;
        let checking = matches!(request, Request::Check);
        if checking {
            self.available = None;
            self.checked = false;
        }
        let size = match &request {
            Request::Install(r, _) => r.package.as_ref().map(|p| p.size),
            _ => None,
        };
        let (send, result) = mpsc::channel();
        let progress = Arc::new(Progress::default());
        let signal = progress.clone();
        let context = ctx.clone();
        let start = std::thread::Builder::new()
            .name("rawr-updates".into())
            .spawn(move || {
                let outcome = match request {
                    Request::Check => release::latest(&release::current()).map(ResultKind::Checked),
                    Request::Install(release, parent) => {
                        install::download(&release, &parent, &signal).map(ResultKind::Installed)
                    }
                    Request::Open(path) => open(path, &signal),
                };
                let _ = send.send(outcome);
                context.request_repaint();
            });
        match start {
            Ok(_) => {
                self.job = Some(Job {
                    progress,
                    result,
                    automatic,
                    checking,
                    size,
                })
            }
            Err(err) => self.error = Some(err.to_string()),
        }
    }

    fn poll(&mut self, prefs: &mut rawr_platform::AppPreferences, ctx: &Context) {
        let Some(job) = self.job.as_ref() else { return };
        let outcome = match job.result.try_recv() {
            Ok(v) => v,
            Err(mpsc::TryRecvError::Disconnected) => Err(tr("The update worker stopped.").into()),
            Err(mpsc::TryRecvError::Empty) => {
                if self.open {
                    ctx.request_repaint_after(Duration::from_millis(100));
                }
                return;
            }
        };
        let automatic = job.automatic;
        let cancelled = job.progress.cancelled.load(Ordering::Acquire);
        self.job = None;
        match outcome {
            Ok(ResultKind::Checked(info)) if !cancelled => {
                prefs.last_update_check = now();
                self.checked = true;
                self.pending_prompt = automatic
                    && prefs.check_for_updates
                    && info
                        .as_ref()
                        .is_some_and(|v| Some(v.tag.as_str()) != prefs.skipped_update.as_deref());
                self.available = info;
            }
            Ok(ResultKind::Installed(installed)) => {
                self.installed = Some(installed);
                self.pending_prompt = !self.open;
            }
            Err(e) if !cancelled => {
                if automatic {
                    prefs.last_update_check = now();
                    tracing::debug!(%e,"Automatic update check unavailable");
                }
                self.error = Some(e);
            }
            _ => {}
        }
    }
}

fn open(path: PathBuf, progress: &Progress) -> Result<ResultKind, String> {
    progress.check()?;
    super::ui_shortcuts_menus::open_in_os_default(&path)
        .map_err(|_| tr("Could not open the downloaded update.").to_owned())?;
    Ok(ResultKind::Opened)
}

enum Action {
    None,
    Check,
    Close,
    Skip,
    Cancel,
    Install,
    Open,
}

impl Updater {
    fn content(&self, ui: &mut Ui, automatic: &mut bool) -> Action {
        let mut action = Action::None;
        ui.set_width((ui.ctx().content_rect().width() - 60.).clamp(300., 480.));
        ui.horizontal(|ui| {
            ui.heading(tr("Software Update"));
            ui.weak(format!("RAWr {}", release::current()));
        });
        ui.separator();
        if let Some(error) = &self.error {
            ui.colored_label(ui.visuals().error_fg_color, error);
        }
        if let Some(job) = &self.job {
            if let Some(size) = job.size {
                let got = job.progress.bytes.load(Ordering::Relaxed);
                ui.label(if got == size {
                    tr("Verifying and preparing the package…")
                } else {
                    tr("Downloading from GitHub…")
                });
                ui.add(egui::ProgressBar::new(got as f32 / size as f32).show_percentage());
            } else {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(if job.checking {
                        tr("Checking GitHub for updates…")
                    } else {
                        tr("Opening the update…")
                    });
                });
            }
            ui.horizontal(|ui| {
                if ui.button(tr("Hide")).clicked() {
                    action = Action::Close;
                }
                if ui.button(tr("Cancel")).clicked() {
                    action = Action::Cancel;
                }
            });
        } else if let Some(installed) = &self.installed {
            let mac = installed.platform == Platform::Mac;
            ui.strong(if mac {
                tr("Disk image verified")
            } else {
                tr("Update installed in a new folder")
            });
            ui.label(if mac{tr("Open the disk image and drag RAWr to Applications.")}
                else{tr("Close this copy when ready. Start RAWr from the new folder and update any shortcuts.")});
            ui.add(
                egui::Label::new(installed.location.to_string_lossy())
                    .wrap()
                    .selectable(true),
            );
            ui.horizontal(|ui| {
                if ui
                    .button(if mac {
                        tr("Open disk image")
                    } else {
                        tr("Open folder")
                    })
                    .clicked()
                {
                    action = Action::Open;
                }
                if ui.button(tr("Done")).clicked() {
                    action = Action::Close;
                }
            });
        } else if let Some(r) = &self.available {
            ui.strong(tr_format!("RAWr {0} is available", r.version));
            if !r.notes.trim().is_empty() {
                egui::ScrollArea::vertical()
                    .max_height(140.)
                    .show(ui, |ui| {
                        ui.add(egui::Label::new(&r.notes).wrap());
                    });
            }
            ui.hyperlink_to(tr("Release notes on GitHub"), r.page());
            if let Some(package) = &r.package {
                ui.label(format!(
                    "{}  ·  {:.1} MB",
                    package.platform.asset(),
                    package.size as f64 / 1e6
                ));
                ui.weak(if package.platform==Platform::Mac{tr("Choose a folder for the verified disk image.")}
                    else{tr("Choose where to install a new copy. Your current installation stays intact.")});
            } else {
                ui.label(tr("No verified package for this platform yet. See the release page for other options."));
            }
            ui.horizontal_wrapped(|ui| {
                if let Some(package) = &r.package
                    && ui
                        .button(if package.platform == Platform::Mac {
                            tr("Download disk image…")
                        } else {
                            tr("Install update…")
                        })
                        .clicked()
                {
                    action = Action::Install;
                }
                if ui.button(tr("Later")).clicked() {
                    action = Action::Close;
                }
                if ui.button(tr("Skip this version")).clicked() {
                    action = Action::Skip;
                }
            });
        } else {
            if self.checked {
                ui.label(tr("You have the latest stable version."));
            }
            ui.hyperlink_to(tr("Releases on GitHub"), release::RELEASES);
            ui.horizontal(|ui| {
                if ui.button(tr("Check again")).clicked() {
                    action = Action::Check;
                }
                if ui.button(tr("Close")).clicked() {
                    action = Action::Close;
                }
            });
        }
        ui.separator();
        ui.checkbox(automatic,tr("Check GitHub automatically once a day"))
            .on_hover_text(tr("Only requests public release information. Photos and catalog data stay on your device."));
        action
    }
}

impl RawrApp {
    pub(super) fn automatic_update_setting(&mut self, ui: &mut Ui) {
        if ui
            .checkbox(
                &mut self.prefs.check_for_updates,
                tr("Check GitHub automatically once a day"),
            )
            .changed()
        {
            if !self.prefs.check_for_updates {
                if let Some(job) = &self.updater.job
                    && job.automatic
                {
                    job.progress.cancelled.store(true, Ordering::Release);
                }
                if self.updater.installed.is_none() {
                    self.updater.pending_prompt = false;
                }
            }
            self.save_preferences();
        }
    }

    pub(super) fn check_for_updates(&mut self, ctx: &Context) {
        if self.any_modal_open() {
            return;
        }
        self.updater.open = true;
        self.updater.pending_prompt = false;
        if self.updater.installed.is_none() {
            self.updater.begin(ctx, Request::Check, false);
        }
    }
    pub(super) fn show_updates(&mut self, ctx: &Context) {
        if let Some(start) = self.updater.start
            && Instant::now() >= start
        {
            if self.prefs.check_for_updates
                && self.prefs_load_error.is_none()
                && due(self.prefs.last_update_check, now())
                && !self.updater.open
                && self.updater.installed.is_none()
            {
                self.updater.begin(ctx, Request::Check, true);
            }
            let wait = Duration::from_secs(3600);
            self.updater.start = Some(Instant::now() + wait);
        }
        if let Some(start) = self.updater.start
            && self.prefs.check_for_updates
        {
            ctx.request_repaint_after(start.saturating_duration_since(Instant::now()));
        }
        self.updater.poll(&mut self.prefs, ctx);
        if self.updater.pending_prompt
            && !self.any_modal_open()
            && !ctx.egui_wants_keyboard_input()
            && !ctx.input(|i| i.pointer.any_down())
        {
            self.updater.open = true;
            self.updater.pending_prompt = false;
        }
        if !self.updater.open {
            return;
        }
        let mut automatic = self.prefs.check_for_updates;
        let modal = egui::Modal::new(Id::unique("rawr-updates"))
            .show(ctx, |ui| self.updater.content(ui, &mut automatic));
        let action = if modal.should_close() {
            Action::Close
        } else {
            modal.inner
        };
        let mut save = automatic != self.prefs.check_for_updates;
        self.prefs.check_for_updates = automatic;
        match action {
            Action::Close => self.updater.open = false,
            Action::Check => self.updater.begin(ctx, Request::Check, false),
            Action::Skip => {
                self.prefs.skipped_update = self.updater.available.as_ref().map(|r| r.tag.clone());
                self.updater.open = false;
                save = true;
            }
            Action::Cancel => {
                if let Some(job) = &self.updater.job {
                    job.progress.cancelled.store(true, Ordering::Release);
                }
                self.updater.open = false;
            }
            Action::Install => {
                if let Some(release) = self.updater.available.clone()
                    && let Some(parent) = rfd::FileDialog::new()
                        .set_title(tr("Choose a folder for the update"))
                        .pick_folder()
                {
                    self.updater
                        .begin(ctx, Request::Install(release, parent), false);
                }
            }
            Action::Open => {
                if let Some(installed) = &self.updater.installed {
                    self.updater
                        .begin(ctx, Request::Open(installed.location.clone()), false);
                }
            }
            Action::None => {}
        }
        if save {
            self.save_preferences();
        }
    }
}
