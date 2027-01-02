//! The Astro page owns its inputs independently of the Library selection.
//! One worker holds the inspected sequence across workspace switches.
mod astrometry;
mod batch;
mod canvas;
mod display;
mod export;
pub(crate) use batch::run as run_batch;
mod files;
mod groups;
mod inspector;
mod integrate;
mod page;
mod panel;
mod prompts;
mod provenance;
mod recipe;
mod scan;
mod specialist;
#[cfg(test)]
mod tests;
mod worker;

use super::RawrApp;
use crate::i18n::tr;
use astrometry::SolveRequest;
use egui::Context;
use files::{Output, Saved};
use panel::Action;
use recipe::{MAX_FILES, Recipe, Role, Stroke, Tool};
use scan::Review;
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::Duration,
};
use worker::{Command, Job, Message, Preview, Target, View};

fn label(path: &Path) -> String {
    path.file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned()
}

fn check(stop: &AtomicBool) -> Result<(), String> {
    if stop.load(Ordering::Acquire) {
        Err(tr("Cancelled").into())
    } else {
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct Astro {
    session: Option<Box<Session>>,
    dialog: Option<prompts::Dialog>,
}

struct Session {
    clean: Recipe,
    loading_setup: bool,
    paths: Vec<PathBuf>,
    names: Vec<String>,
    recipe: Recipe,
    source: usize,
    view: View,
    tool: Tool,
    radius: f32,
    erase: bool,
    stroke: Option<Stroke>,
    redo: Vec<Stroke>,
    markers: bool,
    auto_stretch: bool,
    sampling: bool,
    pick: Option<panel::Pick>,
    comet_marks: [Option<(usize, [f32; 2])>; 2],
    ra: f64,
    dec: f64,
    scale: f64,
    show_labels: bool,
    solving: bool,
    blink: bool,
    blink_at: Option<std::time::Instant>,
    detail: Option<[f32; 2]>,
    review: Option<Review>,
    job: Option<Job>,
    running: Option<Target>,
    shown: Option<Target>,
    failed: Option<Target>,
    preview: Option<Preview>,
    saving: Option<Output>,
    progress: String,
    notice: String,
    error: Option<String>,
    inspect_tab: bool,
}

impl Session {
    fn new(app: &RawrApp, paths: Vec<PathBuf>) -> Self {
        let source = paths
            .iter()
            .position(|p| Some(p) == app.selected.as_ref())
            .unwrap_or_default();
        let names = paths.iter().map(|p| label(p)).collect();
        let recipe = Recipe::new(paths.len(), source);
        Self {
            clean: recipe.clone(),
            loading_setup: false,
            recipe,
            paths,
            names,
            source,
            view: View::Result,
            tool: Tool::Look,
            radius: 0.018,
            erase: false,
            stroke: None,
            redo: Vec::new(),
            markers: true,
            auto_stretch: false,
            sampling: false,
            ra: 0.,
            dec: 0.,
            scale: 1.,
            pick: None,
            comet_marks: [None; 2],
            show_labels: true,
            solving: false,
            blink: false,
            blink_at: None,
            detail: None,
            review: None,
            job: None,
            running: None,
            shown: None,
            failed: None,
            preview: None,
            saving: None,
            progress: String::new(),
            notice: String::new(),
            error: None,
            inspect_tab: false,
        }
    }

    fn reset(&mut self) {
        self.job = None;
        self.review = None;
        self.preview = None;
        self.shown = None;
        self.failed = None;
        self.running = None;
        self.saving = None;
        self.stroke = None;
        self.tool = Tool::Look;
        self.solving = false;
        self.loading_setup = false;
        self.sampling = false;
        self.pick = None;
        self.comet_marks = [None; 2];
        self.view = View::Result;
        self.detail = None;
        self.blink = false;
        self.blink_at = None;
        self.progress.clear();
        self.error = None;
    }

    fn add(&mut self, paths: Vec<PathBuf>, role: Role) {
        let mut exists: HashSet<_> = self.paths.iter().cloned().collect();
        let new: Vec<_> = paths
            .into_iter()
            .filter(|p| exists.insert(p.clone()))
            .collect();
        if self.paths.len() + new.len() > MAX_FILES {
            self.error = Some(tr_format!("Use at most {0} files per sequence.", MAX_FILES));
            return;
        }
        if role == Role::Light && !new.is_empty() && !self.recipe.roles.contains(&Role::Light) {
            self.recipe.stack.reference = self.paths.len();
            self.source = self.paths.len();
        }
        let extend = self.recipe.stack.last + 1 >= self.paths.len();
        for path in new {
            self.names.push(label(&path));
            self.paths.push(path);
            self.recipe.roles.push(role);
            self.recipe.groups.push(1);
            self.recipe.stack.enabled.push(true);
        }
        if extend {
            self.recipe.stack.last = self.paths.len().saturating_sub(1)
        }
        self.error = None;
    }

    fn start(&mut self, app: &RawrApp, ctx: &Context, setup: Option<PathBuf>) {
        if setup.is_none()
            && let Err(e) = self.recipe.validate(self.paths.len())
        {
            self.error = Some(e);
            return;
        }
        self.reset();
        self.notice.clear();
        self.loading_setup = setup.is_some();
        match Job::spawn(
            app,
            ctx,
            self.paths.clone(),
            self.recipe.clone(),
            setup,
            false,
        ) {
            Ok(j) => self.job = Some(j),
            Err(e) => self.error = Some(e),
        }
        ctx.request_repaint();
    }

    fn target(&self) -> Target {
        Target {
            recipe: self.recipe.clone(),
            view: self.view,
            auto_stretch: self.view == View::Gradient
                || self.auto_stretch && matches!(self.view, View::Source | View::Result),
            detail: if matches!(self.view, View::Source | View::Result) && self.tool == Tool::Look {
                self.detail
            } else {
                None
            },
            source: if self.view == View::Source {
                self.source
            } else {
                self.recipe.stack.reference
            },
        }
    }
    fn current(&self) -> bool {
        self.shown.as_ref().is_some_and(|s| *s == self.target())
            && self.running.is_none()
            && self.stroke.is_none()
    }
    fn advance_blink(&mut self, ctx: &Context) {
        if self.view != View::Source || self.tool != Tool::Look || self.saving.is_some() {
            self.blink = false;
        }
        if !self.blink {
            self.blink_at = None;
            return;
        }
        let now = std::time::Instant::now();
        let period = Duration::from_millis(450);
        let next = *self.blink_at.get_or_insert(now + period);
        if now >= next && self.running.is_none() {
            if let Some(review) = &self.review {
                let n = review.reports.len();
                if let Some(i) = (1..n)
                    .map(|d| (d + self.source) % n)
                    .find(|&i| review.reports[i].is_some() && self.recipe.stack.active(i))
                {
                    self.source = i;
                }
            }
            self.blink_at = Some(now + period);
        }
        ctx.request_repaint_after(
            self.blink_at
                .unwrap_or(now)
                .saturating_duration_since(now)
                .max(Duration::from_millis(30)),
        );
    }

    fn pump(&mut self, ctx: &Context) {
        if self
            .recipe
            .solution
            .as_ref()
            .is_some_and(|s| s.reference != self.recipe.stack.reference)
        {
            self.recipe.solution = None;
            self.notice =
                tr("The reference changed. Solve again for updated sky coordinates.").into();
        }
        if self.job.is_none() {
            return;
        }
        if self.solving {
            ctx.request_repaint_after(Duration::from_millis(100));
            return;
        }
        self.advance_blink(ctx);
        if let (Some(job), Some(running)) = (&self.job, &self.running)
            && running.detail.is_some()
            && self.target() != *running
        {
            job.stop_detail()
        }
        // Full-size reprocessing only follows a deliberate click. Sliders
        // close the result loupe and return to cached previews immediately.
        if self.view == View::Result
            && self.detail.is_some()
            && self
                .shown
                .as_ref()
                .is_some_and(|s| s.view != self.view || s.recipe != self.recipe)
        {
            self.detail = None;
        }
        if self.saving.is_none()
            && self.review.is_some()
            && self.running.is_none()
            && self.stroke.is_none()
        {
            let target = self.target();
            if self.failed.as_ref().is_some_and(|p| *p != target) {
                self.failed = None;
                self.error = None;
            }
            if self.shown.as_ref() != Some(&target) && self.failed.as_ref() != Some(&target) {
                if let Err(e) = self.submit(Command::Preview(target.clone())) {
                    self.error = Some(e);
                    self.failed = Some(target);
                } else {
                    self.running = Some(target);
                    self.failed = None;
                    self.error = None;
                }
            }
        }
        if self.review.is_none() || self.saving.is_some() || self.running.is_some() {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
    }
    fn submit(&self, command: Command) -> Result<(), String> {
        self.job
            .as_ref()
            .ok_or_else(|| tr("Inspect the sequence first.").to_owned())?
            .submit(command)
    }

    fn solve(&mut self, path: PathBuf) {
        if self.solving || self.running.is_some() || self.saving.is_some() {
            return;
        }
        let request = SolveRequest {
            path,
            reference: self.recipe.stack.reference,
            ra: self.ra,
            dec: self.dec,
            scale: self.scale,
        };
        match self.submit(Command::Solve(request, self.recipe.clone())) {
            Ok(()) => {
                self.solving = true;
                self.blink = false;
                self.progress.clear();
                self.notice.clear();
                self.error = None;
            }
            Err(e) => self.error = Some(e),
        }
    }

    fn save(&mut self, kind: Output) {
        if self.solving
            || self.saving.is_some()
            || self.running.is_some()
            || !matches!(kind, Output::Setup | Output::Mosaic | Output::Photometry)
                && (!self.current() || self.view != View::Result)
        {
            return;
        }
        match self.submit(Command::Save(self.recipe.clone(), kind)) {
            Ok(()) => {
                self.saving = Some(kind);
                self.notice.clear();
                self.progress.clear();
                self.error = None;
            }
            Err(e) => self.error = Some(e),
        }
    }
    fn poll(&mut self) -> Option<Saved> {
        loop {
            match self.job.as_ref()?.updates.try_recv() {
                Ok(Message::Progress(p)) => self.progress = p,
                Ok(Message::Superseded) => {
                    self.running = None;
                    self.progress.clear();
                }
                Ok(Message::Solved(info)) => {
                    self.solving = false;
                    self.progress.clear();
                    self.recipe.solution = Some(Arc::new(*info));
                    self.show_labels = true;
                    self.notice = tr(
                        "Field solved. FITS exports include sky coordinates except for trails and comet tracks.",
                    )
                    .into();
                }
                Ok(Message::Grouped(groups)) => {
                    self.reset();
                    self.recipe.groups = groups;
                    self.notice=tr("Grouped by capture metadata. Review lights and calibration before inspecting.").into();
                    return None;
                }
                Ok(Message::Ready(info, loaded)) => {
                    self.review = Some(info);
                    (self.recipe, self.paths) = *loaded;
                    if std::mem::take(&mut self.loading_setup) {
                        self.clean = self.recipe.clone();
                    }
                    self.names = self.paths.iter().map(|p| label(p)).collect();
                    self.source = self.recipe.stack.reference;
                    self.redo.clear();
                    self.progress.clear();
                }
                Ok(Message::Picture(image)) => {
                    // Display ordered intermediate EV changes during a drag.
                    // Saving stays disabled until the exact target arrives.
                    if let Some(done) = self.running.take()
                        && (done == self.target()
                            || (done.view == View::Result
                                && self.view == View::Result
                                && done.recipe.stack == self.recipe.stack
                                && !self.current()))
                    {
                        self.preview = Some(image);
                        self.shown = Some(done);
                    }
                }
                Ok(Message::Error(e)) => {
                    if self.review.is_none() {
                        self.reset();
                        self.error = Some(e);
                        return None;
                    }
                    if let Some(done) = self.running.take() {
                        if self.target() != done {
                            continue;
                        }
                        self.failed = Some(done);
                    }
                    self.error = Some(e);
                    self.solving = false;
                    self.saving = None;
                }
                Ok(Message::Saved(saved)) => {
                    if self.saving.take() == Some(Output::Setup) && saved.warning.is_none() {
                        self.clean = self.recipe.clone();
                    }
                    self.progress.clear();
                    self.notice = tr_format!("Saved {0}", saved.path.display());
                    if saved.headroom > 0. {
                        self.notice.push_str(&tr_format!(
                            " · {0} EV reserved for highlights",
                            format!("{:.2}", saved.headroom)
                        ));
                    }
                    self.error = saved.warning.clone();
                    return Some(saved);
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.reset();
                    self.error =
                        Some(tr("Astro stopped unexpectedly. Inspect the selection again.").into());
                    return None;
                }
                Err(mpsc::TryRecvError::Empty) => return None,
            }
        }
    }

    fn history(&mut self, redo: bool) {
        self.stroke = None;
        let strokes = Arc::make_mut(&mut self.recipe.stack.strokes);
        if redo {
            if let Some(s) = self.redo.pop() {
                strokes.push(s)
            }
        } else if let Some(s) = strokes.pop() {
            self.redo.push(s)
        }
    }
}
