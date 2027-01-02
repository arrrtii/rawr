//! Native image exports are shared by the interactive job and the headless CLI.
use super::{
    Recipe,
    files::{self, Output, Saved},
    groups::Calibration,
    integrate::{Engine, Registration},
    provenance,
    recipe::Mode,
    scan::Scan,
    specialist,
};
use crate::i18n::tr;
use rawr_merge::LinearFrame;
use std::{path::Path, sync::atomic::AtomicBool};

pub(super) trait Progress {
    fn path(&self, path: &Path);
    fn message(&self, text: &str);
}

pub(super) struct Renderer<'a> {
    pub cache: Option<&'a Path>,
    pub stop: &'a AtomicBool,
    pub notify: &'a dyn Progress,
}
impl Renderer<'_> {
    pub(super) fn save(
        &self,
        scan: &Scan,
        r: &Recipe,
        kind: Output,
        reg: &mut Registration,
    ) -> Result<Saved, String> {
        r.validate(scan.paths.len())?;
        if kind == Output::Setup {
            return files::save(scan, r, kind, None, self.cache, self.stop);
        }
        scan.verify(self.stop)?;
        if kind == Output::Mosaic {
            let (frame, info) = specialist::mosaic(scan, r, self.stop, &|p| self.notify.path(p))?;
            return files::save(scan, r, kind, Some((&frame, &info)), self.cache, self.stop);
        }
        reg.solve(scan, &r.stack, self.stop)?;
        if kind == Output::Photometry {
            let csv = specialist::photometry(scan, r, reg, self.stop, &|p| self.notify.path(p))?;
            return files::table(scan, r, csv, self.cache, self.stop);
        }
        let mut info = provenance::describe(scan, r, &reg.fits, kind)?;
        if r.stack.distortion
            && r.stack.align
            && r.stack.mode != Mode::Trails
            && !r.stack.tracking()
        {
            let count = reg
                .distortions
                .iter()
                .enumerate()
                .filter(|(i, m)| r.stack.active(*i) && m.is_some())
                .count();
            info.history
                .push(format!("Distortion refinement applied to {count} lights."));
        }
        // All stack warps sample donors onto the reference sensor grid.
        // Trails and comet tracks have no single celestial solution.
        let tan = if r.stack.mode == Mode::Trails || r.stack.tracking() {
            None
        } else {
            r.solution
                .as_ref()
                .filter(|s| s.reference == r.stack.reference)
                .map(|s| s.tan)
                .or_else(|| scan.metadata[r.stack.reference].observation.tan())
        };
        info.tan = tan.map(|mut t| {
            if r.stack.drizzling() {
                for v in &mut t[..2] {
                    *v = 2. * *v - 0.5;
                }
                for v in &mut t[4..] {
                    *v *= 0.5;
                }
            }
            t
        });
        let (frame, detected) = self.native(scan, r, reg, kind, self.stop)?;
        let deep = r.settings.deep;
        if kind != Output::Master
            && deep.enabled
            && deep.walking_noise > 0.
            && deep.walking_angle.is_none()
        {
            info.history.push(match detected {
                Some(angle) => {
                    format!("Walking noise detected at {angle:.0} deg CW from horizontal.")
                }
                None => "No consistent streak direction. Walking noise correction skipped.".into(),
            });
        }
        self.notify.message(tr("Writing image…"));
        files::save(scan, r, kind, Some((&frame, &info)), self.cache, self.stop)
    }

    pub(super) fn native(
        &self,
        scan: &Scan,
        r: &Recipe,
        reg: &Registration,
        kind: Output,
        stop: &AtomicBool,
    ) -> Result<(LinearFrame, Option<f32>), String> {
        let masters = Calibration::new(r);
        let engine = Engine {
            scan,
            fits: &reg.fits,
            distortions: &reg.distortions,
            corrections: &reg.corrections,
            native: Some(&masters),
            stop,
            progress: &|p| self.notify.path(p),
        };
        if kind == Output::Master {
            return engine.master(r).map(|frame| (frame, None));
        }
        let product = engine.build(r)?;
        self.notify.message(tr("Rendering full resolution…"));
        let frame = engine.render_output(&product, r, kind)?;
        Ok((frame, product.edit.detected_walking_angle()))
    }
}
