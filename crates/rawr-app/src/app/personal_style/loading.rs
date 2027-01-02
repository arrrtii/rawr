//! Profile files include model coefficients. Keep directory traversal, reads
//! and validation off the frame thread, including after a recovery action.
use super::{PersonalStyle, store};
use crate::{app::types::ActiveWorkerGuard, i18n::tr};
use egui::Context;
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
};

pub(super) struct Load {
    dir: PathBuf,
    stop: Arc<AtomicBool>,
    rx: mpsc::Receiver<store::StoreLoadReport>,
}
impl Drop for Load {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
    }
}

impl PersonalStyle {
    pub(super) fn refresh_profiles(
        &mut self,
        dir: &Path,
        ctx: &Context,
        workers: &Arc<AtomicUsize>,
    ) {
        self.loading = None;
        self.loaded_dir = None;
        self.error = None;
        if matches!(dir.try_exists(), Ok(false)) {
            self.install_profiles(dir, store::StoreLoadReport::default());
            return;
        }
        let (tx, rx) = mpsc::sync_channel(1);
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let path = dir.to_owned();
        let ctx = ctx.clone();
        let guard = ActiveWorkerGuard::acquire(workers);
        let result = std::thread::Builder::new()
            .name("rawr-style-profiles".to_owned())
            .spawn(move || {
                let _guard = guard;
                let report = store::load_until(&path, || flag.load(Ordering::Acquire));
                if !flag.load(Ordering::Acquire) && tx.send(report).is_ok() {
                    ctx.request_repaint();
                }
            });
        match result {
            Ok(_) => {
                self.loading = Some(Load {
                    dir: dir.to_owned(),
                    stop,
                    rx,
                })
            }
            Err(err) => self.error = Some(err.to_string()),
        }
    }

    pub(super) fn profiles_ready(
        &mut self,
        dir: &Path,
        ctx: &Context,
        workers: &Arc<AtomicUsize>,
    ) -> bool {
        if self.loaded_dir.as_deref() == Some(dir) {
            return true;
        }
        if let Some(load) = self.loading.take()
            && load.dir == dir
        {
            match load.rx.try_recv() {
                Ok(report) => {
                    self.install_profiles(dir, report);
                    return true;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.error = Some(tr("Profile loading stopped unexpectedly.").into())
                }
                Err(mpsc::TryRecvError::Empty) => self.loading = Some(load),
            }
        }
        let modal = egui::Modal::new(egui::Id::unique("profile-loading")).show(ctx, |ui| {
            if let Some(e) = &self.error {
                ui.label(e);
                if ui.button(tr("Retry")).clicked() {
                    self.refresh_profiles(dir, ctx, workers);
                }
            } else if self.loading.is_some() {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(tr("Loading personal profiles…"));
                });
            } else {
                self.refresh_profiles(dir, ctx, workers);
            }
            ui.button(tr("Cancel")).clicked()
        });
        if modal.should_close() || modal.inner {
            self.cancel();
        }
        false
    }
}
