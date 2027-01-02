//! Bounded on-demand GPU preview worker for Shoot Timeline.
//! Keeps UI dragging responsive while rendering proposed before/after thumbnails
//! only for visible frames.

use super::{
    super::{decode_gpu::load_active_ai_decoded_for_sidecar_checked, types::ActiveWorkerGuard},
    Image, Row,
    timeline::{Patch, State},
    worker::Snapshot,
};
use crate::i18n::tr;
use egui::{ColorImage, Context};
use rawr_core::SidecarDocument;
use rawr_decode::{DecodeChain, DecodedImage, DecodedPixels};
use rawr_gpu::HeadlessGpu;
use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
};

const MAX_CACHED_DECODES: usize = 8;
const MAX_CACHED_BYTES: usize = 192 * 1024 * 1024;

struct Job {
    index: usize,
    path: PathBuf,
    snapshot: Snapshot,
    patch: Patch,
}

struct Request {
    revision: u64,
    jobs: Vec<Job>,
}

enum PreviewResult {
    Image(ColorImage),
    FrameError,
    GpuUnavailable,
}

struct Output {
    revision: u64,
    index: usize,
    result: PreviewResult,
}

pub(super) struct PreviewPool {
    lenses: Arc<rawr_optics::LensDatabase>,
    cache: PathBuf,
    workers: Arc<AtomicUsize>,
    edge: u32,
    tx: Option<mpsc::SyncSender<Request>>,
    rx: Option<mpsc::Receiver<Output>>,
    cancel: Arc<AtomicBool>,
    in_flight_key: Option<(u64, Vec<usize>)>,
    pub unavailable: bool,
}

impl Drop for PreviewPool {
    fn drop(&mut self) {
        self.stop();
    }
}

impl PreviewPool {
    pub(super) fn new(
        lenses: Arc<rawr_optics::LensDatabase>,
        cache: PathBuf,
        workers: Arc<AtomicUsize>,
        edge: u32,
    ) -> Self {
        Self {
            lenses,
            cache,
            workers,
            edge: edge.clamp(48, 480),
            tx: None,
            rx: None,
            cancel: Arc::new(AtomicBool::new(false)),
            in_flight_key: None,
            unavailable: false,
        }
    }

    pub(super) fn stop(&mut self) {
        self.unavailable = false;
        self.cancel.store(true, Ordering::Release);
        self.tx = None;
        self.rx = None;
        self.in_flight_key = None;
    }

    pub(super) fn poll(&mut self, state: &mut State, rows: &mut [Row]) -> bool {
        let Some(rx) = &self.rx else {
            return false;
        };
        let mut updated = false;
        let mut disconnected = false;
        loop {
            match rx.try_recv() {
                Ok(out) => {
                    if out.revision != state.revision {
                        continue;
                    }
                    match out.result {
                        PreviewResult::Image(img) => {
                            if let Some(row) = rows.get_mut(out.index) {
                                row.after = Some(img.into());
                            }
                            if let Some(rev) = state.preview_revision.get_mut(out.index) {
                                *rev = out.revision;
                            }
                            updated = true;
                        }
                        PreviewResult::FrameError => {
                            if let Some(row) = rows.get_mut(out.index) {
                                row.after = None;
                            }
                            if let Some(rev) = state.preview_revision.get_mut(out.index) {
                                *rev = out.revision;
                            }
                        }
                        PreviewResult::GpuUnavailable => {
                            self.unavailable = true;
                        }
                    }
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }
        if disconnected {
            self.unavailable = true;
            self.tx = None;
            self.rx = None;
            self.in_flight_key = None;
        }
        updated
    }

    pub(super) fn request_visible(
        &mut self,
        ctx: &Context,
        state: &State,
        rows: &[Row],
        indices: &[usize],
    ) {
        if self.unavailable || ctx.input(|i| i.pointer.any_down()) {
            return;
        }
        // Check for duplicates before cloning even the small path/snapshot.
        // Partial results should not cause the remaining jobs to be resubmitted.
        if self
            .in_flight_key
            .as_ref()
            .is_some_and(|(revision, active)| {
                *revision == state.revision && active.as_slice() == indices
            })
        {
            return;
        }
        let jobs: Vec<_> = indices
            .iter()
            .filter_map(|&index| {
                if state.preview_revision.get(index).copied()? == state.revision {
                    return None;
                }
                let row = rows.get(index)?;
                let change = row.change.as_ref()?;
                Some(Job {
                    index,
                    path: row.path.clone(),
                    patch: change.timeline?,
                    snapshot: change.snapshot.clone(),
                })
            })
            .collect();
        if jobs.is_empty() {
            return;
        }
        if self.tx.is_none() && !self.spawn(ctx) {
            self.unavailable = true;
            return;
        }
        let Some(tx) = &self.tx else {
            return;
        };
        let req = Request {
            revision: state.revision,
            jobs,
        };
        match tx.try_send(req) {
            Ok(()) => {
                self.in_flight_key = Some((state.revision, indices.to_vec()));
                ctx.request_repaint_after(std::time::Duration::from_millis(80));
            }
            Err(mpsc::TrySendError::Full(_)) => {
                ctx.request_repaint_after(std::time::Duration::from_millis(60));
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                self.tx = None;
                self.rx = None;
                self.in_flight_key = None;
            }
        }
    }

    fn spawn(&mut self, ctx: &Context) -> bool {
        let (req_tx, req_rx) = mpsc::sync_channel::<Request>(1);
        let (out_tx, out_rx) = mpsc::sync_channel::<Output>(2);
        let cancel = Arc::new(AtomicBool::new(false));
        let guard = ActiveWorkerGuard::acquire(&self.workers);
        let lenses = self.lenses.clone();
        let cache_dir = self.cache.clone();
        let edge = self.edge;
        let ctx_bg = ctx.clone();
        let cancel_bg = cancel.clone();
        let spawned = std::thread::Builder::new()
            .name("rawr-timeline-preview".into())
            .spawn(move || {
                let _guard = guard;
                run_worker(lenses, cache_dir, edge, cancel_bg, req_rx, out_tx, ctx_bg);
            });
        match spawned {
            Ok(_) => {
                self.cancel = cancel;
                self.tx = Some(req_tx);
                self.rx = Some(out_rx);
                true
            }
            Err(_) => false,
        }
    }
}

fn run_worker(
    lenses: Arc<rawr_optics::LensDatabase>,
    cache_dir: PathBuf,
    edge: u32,
    cancel: Arc<AtomicBool>,
    req_rx: mpsc::Receiver<Request>,
    out_tx: mpsc::SyncSender<Output>,
    ctx: Context,
) {
    let mut gpu: Option<Result<HeadlessGpu, String>> = None;
    let mut decoded_cache = Decodes::default();

    while let Ok(mut req) = req_rx.recv() {
        let mut idx = 0;
        while idx < req.jobs.len() {
            if cancel.load(Ordering::Acquire) {
                return;
            }
            match req_rx.try_recv() {
                Ok(newer) => {
                    req = newer;
                    idx = 0;
                    continue;
                }
                Err(mpsc::TryRecvError::Disconnected) => return,
                Err(mpsc::TryRecvError::Empty) => {}
            }
            let job = &req.jobs[idx];
            idx += 1;
            let gpu_res = gpu.get_or_insert_with(|| {
                HeadlessGpu::with_lens_db(lenses.clone()).map_err(|e| e.to_string())
            });
            let result = match gpu_res {
                Ok(headless) => {
                    match render_one(headless, &mut decoded_cache, &cache_dir, job, edge) {
                        Ok(img) => PreviewResult::Image(img),
                        Err(error) => {
                            tracing::warn!(%error, "Timeline preview skipped");
                            PreviewResult::FrameError
                        }
                    }
                }
                Err(error) => {
                    tracing::warn!(%error, "Timeline GPU unavailable");
                    PreviewResult::GpuUnavailable
                }
            };
            if out_tx
                .send(Output {
                    revision: req.revision,
                    index: job.index,
                    result,
                })
                .is_err()
            {
                return;
            }
            ctx.request_repaint();
        }
    }
}

fn render_one(
    gpu: &mut HeadlessGpu,
    cache: &mut Decodes,
    ai_cache_dir: &Path,
    job: &Job,
    edge: u32,
) -> Result<ColorImage, String> {
    let (decoded, mut doc) = cache.load(job, ai_cache_dir)?;
    job.patch.apply(doc.active_recipe_mut());
    let (w, h, pixels) = gpu
        .pipeline
        .try_render_analysis_rgba16_srgb(
            &gpu.device,
            &gpu.queue,
            &decoded,
            doc.active_recipe(),
            edge,
        )
        .map_err(|e| e.to_string())?;
    if w == 0 || h == 0 || pixels.len() != w as usize * h as usize * 4 {
        return Err(tr("Empty preview.").into());
    }
    drop(doc);
    // A long RAW decode may have outlived the sidecar we checked on entry.
    job.snapshot.checked(&job.path)?;
    Ok(Image { w, h, pixels }.thumb(edge))
}

#[derive(Default)]
struct Decodes {
    items: VecDeque<(Snapshot, Arc<DecodedImage>)>,
    bytes: usize,
}

fn pixel_bytes(image: &DecodedImage) -> usize {
    let capacity = match &image.pixels {
        DecodedPixels::RawMosaic { samples, .. } => samples.capacity(),
        DecodedPixels::LinearRec2020F16 { rgba_f16 } => rgba_f16.capacity(),
    };
    capacity.saturating_mul(size_of::<u16>())
}

impl Decodes {
    fn load(
        &mut self,
        job: &Job,
        ai_cache_dir: &Path,
    ) -> Result<(Arc<DecodedImage>, SidecarDocument), String> {
        // Always validate the file identity, current virtual copy, AI settings
        // and recipe before reusing a decode. AI layers can be deleted or
        // replaced independently, so validate and load those every time.
        let doc = job.snapshot.checked(&job.path)?;
        if let Some(decoded) =
            load_active_ai_decoded_for_sidecar_checked(&doc, &job.path, ai_cache_dir)?
        {
            return Ok((Arc::new(decoded), doc));
        }
        if let Some(pos) = self.items.iter().position(|(key, _)| key == &job.snapshot)
            && let Some(item) = self.items.remove(pos)
        {
            let decoded = item.1.clone();
            self.items.push_back(item);
            return Ok((decoded, doc));
        }
        let decoded = Arc::new(
            DecodeChain::new()
                .decode_path(&job.path)
                .map_err(|e| e.to_string())?,
        );
        self.retain(&job.snapshot, &decoded);
        Ok((decoded, doc))
    }

    fn retain(&mut self, snapshot: &Snapshot, decoded: &Arc<DecodedImage>) {
        let bytes = pixel_bytes(decoded);
        if bytes > MAX_CACHED_BYTES {
            return;
        }
        while self.items.len() >= MAX_CACHED_DECODES || self.bytes + bytes > MAX_CACHED_BYTES {
            let Some((_, image)) = self.items.pop_front() else {
                break;
            };
            self.bytes -= pixel_bytes(&image);
        }
        self.bytes += bytes;
        self.items.push_back((snapshot.clone(), decoded.clone()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::tests::test_app;

    #[test]
    fn cached_timeline_decode_requires_snapshot_and_preserves_non_timeline_edits() {
        test_app("timeline_preview", |app, root| {
            let path = root.join("source.png");
            image::RgbImage::from_pixel(32, 24, image::Rgb([120, 120, 120]))
                .save(&path)
                .unwrap();
            let mut sidecar = SidecarDocument::default();
            sidecar.create_virtual_copy("Version");
            sidecar
                .active_recipe_mut()
                .masks
                .push(rawr_core::LocalMask::default());
            sidecar.active_recipe_mut().optics.distortion = 7.;
            app.catalog.persist_sidecar(&path, &sidecar).unwrap();
            let job = Job {
                index: 0,
                path: path.clone(),
                snapshot: Snapshot::read(&path, &rawr_catalog::load_sidecar(&path)).unwrap(),
                patch: Patch {
                    values: super::super::timeline::Adjustments {
                        exposure: 1.5,
                        ..Default::default()
                    },
                    options: Default::default(),
                },
            };
            let mut cache = Decodes::default();
            let (decoded, mut proposed) = cache.load(&job, &app.ai_cache_dir).unwrap();
            job.patch.apply(proposed.active_recipe_mut());
            assert_eq!(proposed.active_recipe().exposure, 1.5);
            assert_eq!(proposed.active_recipe().optics.distortion, 7.);
            assert_eq!(proposed.active_recipe().masks.len(), 1);
            assert_eq!(proposed.master.exposure, 0.);
            let (again, baseline) = cache.load(&job, &app.ai_cache_dir).unwrap();
            assert!(Arc::ptr_eq(&decoded, &again));
            assert_eq!(baseline.active_recipe().exposure, 0.);
            sidecar.active_recipe_mut().exposure = -1.;
            app.catalog.persist_sidecar(&path, &sidecar).unwrap();
            assert!(cache.load(&job, &app.ai_cache_dir).is_err());
            assert_eq!(cache.items.len(), 1);
        });
    }
}
