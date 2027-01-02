//! Application-level routing. Only this page interprets Astro input and commands.
use super::{
    Action, Astro, Context, Job, MAX_FILES, Output, PathBuf, RawrApp, Role, Session, Tool, View,
    label, prompts::Dialog,
};
use crate::{i18n::tr, library_view::WorkspaceMode};
use egui::{Key, Ui};
use std::path::Path;

impl Astro {
    pub(in crate::app) fn deactivate(&mut self) {
        if let Some(s) = &mut self.session {
            s.stop_blink();
            s.blink_at = None;
            s.stroke = None;
            s.pick = None;
        }
    }

    pub(in crate::app) fn remap_inputs(&mut self, lookup: impl Fn(&Path) -> Option<PathBuf>) {
        let Some(s) = &mut self.session else { return };
        let mut changed = false;
        for (name, path) in s.names.iter_mut().zip(&mut s.paths) {
            if let Some(new) = lookup(path) {
                *name = label(&new);
                *path = new;
                changed = true;
            }
        }
        if changed {
            // Scan caches paths and stamps. Drop its receiver before using new names.
            s.reset();
            s.notice = tr("An Astro input moved. Inspect the files again before saving.").into();
        }
    }

    pub(in crate::app) fn drop_inputs(&mut self, ctx: &Context) {
        let Some(s) = &mut self.session else { return };
        if s.job.is_some() {
            s.notice = tr("Choose Change files before dropping more lights.").into();
            return;
        }
        let paths = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .take(MAX_FILES + 1)
                .map(|p| p.path().to_owned())
                .collect()
        });
        s.add_files(paths, Role::Light);
    }

    pub(in crate::app) fn export(&mut self) {
        if self.dialog.is_none() {
            self.dialog = Some(Dialog::Export);
        }
    }

    pub(in crate::app) fn key(&mut self, key: Key, cmd: bool, shift: bool) {
        if cmd && key == Key::E {
            self.export();
            return;
        }
        let Some(s) = &mut self.session else { return };
        if s.review.is_none() || s.saving.is_some() || s.solving {
            return;
        }
        match (key, cmd, shift) {
            (Key::Escape, false, _) => {
                if s.pick.take().is_none() {
                    s.sampling = false;
                    s.stop_blink();
                    s.stroke = None;
                    s.tool = Tool::Look;
                    s.detail = None;
                }
            }
            (Key::Z, true, redo) => s.history(redo),
            (Key::Y, true, false) => s.history(true),
            (Key::S, true, false) if s.running.is_none() && s.stroke.is_none() => {
                s.save(Output::Setup)
            }
            (Key::ArrowLeft | Key::ArrowRight, false, false) if s.stroke.is_none() => {
                s.step_source(key == Key::ArrowRight);
            }
            _ => {}
        }
    }
}

impl Session {
    fn step_source(&mut self, forward: bool) {
        let Some(review) = self.review.as_ref() else {
            return;
        };
        let current = self.inspected_source();
        let n = review.reports.len();
        let next = (1..=n)
            .map(|k| (current + if forward { k } else { n - k }) % n)
            .find(|&i| review.reports[i].is_some());
        if let Some(i) = next {
            self.stop_blink();
            self.pick = None;
            self.sampling = false;
            self.tool = Tool::Look;
            self.source = i;
            self.view = View::Source;
        }
    }

    fn add_files(&mut self, mut paths: Vec<PathBuf>, role: Role) {
        if paths.len() > MAX_FILES {
            self.error = Some(tr_format!("Use at most {0} files per sequence.", MAX_FILES));
        } else if paths.iter().all(|p| rawr_decode::is_supported_photo(p)) {
            paths.sort();
            self.add(paths, role);
        } else {
            self.error = Some(tr("Choose only supported still images or FITS files.").into())
        }
    }
}

impl RawrApp {
    fn astro_inputs(&self) -> Result<Vec<PathBuf>, String> {
        let limit = || tr_format!("Select up to {0} files to open Astro.", MAX_FILES);
        if self.selected_paths.len() > MAX_FILES {
            return Err(limit());
        }
        let mut paths = self.ordered_selected_paths();
        paths.retain(|p| rawr_decode::is_supported_photo(p));
        if let Some(p) = self
            .selected
            .as_ref()
            .filter(|p| rawr_decode::is_supported_photo(p))
            && !paths.contains(p)
        {
            paths.insert(0, p.clone())
        }
        if paths.len() > MAX_FILES {
            return Err(limit());
        }
        Ok(paths)
    }

    pub(in crate::app) fn open_astro(&mut self, ctx: &Context) {
        if !self.any_modal_open() {
            self.set_mode(WorkspaceMode::Astro, ctx);
        }
    }

    pub(in crate::app) fn enter_astro(&mut self) {
        if self
            .astro
            .session
            .as_ref()
            .is_some_and(|s| !s.paths.is_empty())
        {
            return;
        }
        let inputs = self.astro_inputs();
        let (paths, error) = match inputs {
            Ok(paths) => (paths, None),
            Err(e) => (vec![], Some(e)),
        };
        let mut session = Session::new(self, paths);
        session.error = error;
        self.astro.session = Some(Box::new(session));
    }

    pub(in crate::app) fn poll_astro(&mut self) {
        let Some(s) = &mut self.astro.session else {
            return;
        };
        if self.mode != WorkspaceMode::Astro && s.blink {
            s.stop_blink();
        }
        if let Some(saved) = s.poll() {
            if self.mode != WorkspaceMode::Astro {
                self.status_banner = Some(s.notice.clone());
            }
            if rawr_decode::is_supported_photo(&saved.path) {
                self.catalog_dirty = true;
                if self.mode == WorkspaceMode::Library {
                    self.flush_catalog_if_dirty();
                }
            }
        }
    }

    pub(in crate::app) fn show_astro(&mut self, ui: &mut Ui) {
        if self.astro.session.is_none() {
            self.enter_astro();
        }
        let Some(mut s) = self.astro.session.take() else {
            return;
        };
        let ctx = ui.ctx().clone();
        let action = s.panel(ui);
        match action {
            Action::Stop => s.reset(),
            Action::Inspect => s.start(self, &ctx, None),
            Action::Solve => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter(tr("Star catalog"), &["csv"])
                    .pick_file()
                {
                    s.solve(path)
                }
            }
            Action::CancelSolve => {
                if let Some(job) = &s.job {
                    job.stop_detail();
                }
            }
            Action::Group => {
                s.reset();
                s.notice.clear();
                match Job::spawn(self, &ctx, s.paths.clone(), s.recipe.clone(), None, true) {
                    Ok(j) => s.job = Some(j),
                    Err(e) => s.error = Some(e),
                }
            }
            Action::Open => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter(tr("Astro setup"), &["rawrastro"])
                    .pick_file()
                {
                    if s.dirty() {
                        self.astro.dialog = Some(Dialog::Load(path));
                    } else {
                        s.start(self, &ctx, Some(path))
                    }
                }
            }
            Action::Clear if s.dirty() => self.astro.dialog = Some(Dialog::Clear),
            Action::Clear => *s = Session::new(self, vec![]),
            Action::FromLibrary => match self.astro_inputs() {
                Ok(paths) if paths.is_empty() => {
                    s.error = Some(tr("Select photos in Library first.").into())
                }
                Ok(paths) => s.add(paths, Role::Light),
                Err(e) => s.error = Some(e),
            },
            Action::Add(role) => {
                if let Some(paths) = rfd::FileDialog::new().pick_files() {
                    s.add_files(paths, role)
                }
            }
            Action::Save(kind) => s.save(kind),
            Action::Idle => (),
        }
        s.pump(&ctx);
        self.astro.session = Some(s);
    }
}
