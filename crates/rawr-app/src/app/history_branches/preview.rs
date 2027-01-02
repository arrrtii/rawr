//! Cancellable, stale-safe async GPU preview renderer for comparing two History Branches.
//!
//! Runs a single bounded worker thread owning one lazy [`HeadlessGpu`] and a bounded LRU
//! cache of rendered `ColorImage` frames keyed by deterministic recipe fingerprint + edge
//! size. Rapid branch switches coalesce cleanly via a pending request slot (never holding
//! locks while rendering), and dropping or cancelling immediately aborts in-flight work.

use super::super::types::ActiveWorkerGuard;
use crate::i18n::tr;
use egui::{Color32, ColorImage, Context};
use rawr_core::{EditRecipe, RelightDepth};
use rawr_decode::DecodedImage;
use rawr_gpu::HeadlessGpu;
use rawr_optics::LensDatabase;
use std::collections::VecDeque;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    mpsc,
};

pub(super) const DEFAULT_PREVIEW_EDGE: u32 = 768;
pub(super) const HIRES_PREVIEW_EDGE: u32 = 1280;
const MAX_CACHED_FRAMES: usize = 16;

/// Which slot of the A/B visual comparator a rendered frame belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum CompareSlot {
    Left,
    Right,
}

/// Request to render up to two recipes (Left A and Right B) for visual comparison.
#[derive(Clone)]
pub(super) struct PreviewPairRequest {
    pub photo_session_id: u64,
    pub max_edge: u32,
    pub left: Option<(u64, EditRecipe)>,
    pub right: Option<(u64, EditRecipe)>,
}

/// Stale-checked delivery from the background preview worker.
pub(super) struct PreviewFrameDelivery {
    pub photo_session_id: u64,
    pub generation: u64,
    pub slot: CompareSlot,
    pub fingerprint: u64,
    pub result: Result<ColorImage, String>,
}

/// Stable 64-bit fingerprint for an [`EditRecipe`] + target edge size used to avoid
/// redundant GPU renders when toggling between previously compared branches.
pub(super) fn recipe_fingerprint(recipe: &EditRecipe, max_edge: u32) -> u64 {
    let mut hash = hmac_sha256::Hash::new();
    hash.update(max_edge.to_le_bytes());
    if let Ok(bytes) = serde_json::to_vec(recipe) {
        hash.update(&bytes);
    }
    let digest = hash.finalize();
    u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

#[derive(Clone, Default)]
struct Signal {
    stop: Arc<AtomicBool>,
    generation: Arc<AtomicU64>,
}

impl Signal {
    fn is_stale(&self, gen_id: u64) -> bool {
        self.stop.load(Ordering::Acquire) || gen_id != self.generation.load(Ordering::Acquire)
    }
}

/// Handle to the dedicated background branch-comparison preview worker.
pub(super) struct PreviewWorker {
    pub photo_session_id: u64,
    signal: Signal,
    pending: Arc<Mutex<Option<(u64, PreviewPairRequest)>>>,
    wake: mpsc::SyncSender<()>,
    rx: mpsc::Receiver<PreviewFrameDelivery>,
}

impl Drop for PreviewWorker {
    fn drop(&mut self) {
        self.signal.stop.store(true, Ordering::Release);
    }
}

impl PreviewWorker {
    pub(super) fn spawn(
        photo_session_id: u64,
        decoded: Arc<DecodedImage>,
        lens_db: Arc<LensDatabase>,
        lens_blur_depth: Option<RelightDepth>,
        workers: &Arc<AtomicUsize>,
        ctx: &Context,
    ) -> Result<Self, String> {
        let pending: Arc<Mutex<Option<(u64, PreviewPairRequest)>>> = Arc::new(Mutex::new(None));
        let slot = Arc::clone(&pending);
        let (wake, jobs) = mpsc::sync_channel::<()>(1);
        let (tx, rx) = mpsc::sync_channel::<PreviewFrameDelivery>(4);
        let signal = Signal::default();
        let stop = signal.clone();
        let guard = ActiveWorkerGuard::acquire(workers);
        let ctx_bg = ctx.clone();

        let deps = WorkerDeps {
            decoded,
            lens_db,
            lens_blur_depth,
            signal: stop,
            pending: slot,
            jobs,
            tx,
            ctx: ctx_bg,
        };

        std::thread::Builder::new()
            .name("rawr-history-branch-preview".to_owned())
            .spawn(move || {
                let _guard = guard;
                run_worker_inner(deps);
            })
            .map_err(|e| tr_format!("Could not start branch preview worker: {0}", e))?;

        Ok(Self {
            photo_session_id,
            signal,
            pending,
            wake,
            rx,
        })
    }

    pub(super) fn request(&self, req: PreviewPairRequest) -> Option<u64> {
        let gen_id = self.signal.generation.fetch_add(1, Ordering::AcqRel) + 1;
        let Ok(mut slot) = self.pending.lock() else {
            return None;
        };
        *slot = Some((gen_id, req));
        drop(slot);
        match self.wake.try_send(()) {
            Ok(()) | Err(mpsc::TrySendError::Full(())) => Some(gen_id),
            Err(mpsc::TrySendError::Disconnected(())) => None,
        }
    }

    pub(super) fn current_generation(&self) -> u64 {
        self.signal.generation.load(Ordering::Acquire)
    }

    pub(super) fn cancel(&self) {
        self.signal.stop.store(true, Ordering::Release);
    }

    /// Drains all non-stale frames currently ready from the worker.
    pub(super) fn poll(&self) -> (Vec<PreviewFrameDelivery>, bool) {
        let mut ready = Vec::new();
        let mut disconnected = false;
        loop {
            match self.rx.try_recv() {
                Ok(frame) => {
                    if !self.signal.is_stale(frame.generation)
                        && frame.photo_session_id == self.photo_session_id
                    {
                        ready.push(frame);
                    }
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }
        (ready, disconnected)
    }
}

struct WorkerDeps {
    decoded: Arc<DecodedImage>,
    lens_db: Arc<LensDatabase>,
    lens_blur_depth: Option<RelightDepth>,
    signal: Signal,
    pending: Arc<Mutex<Option<(u64, PreviewPairRequest)>>>,
    jobs: mpsc::Receiver<()>,
    tx: mpsc::SyncSender<PreviewFrameDelivery>,
    ctx: Context,
}

fn run_worker_inner(deps: WorkerDeps) {
    let mut gpu: Option<Result<HeadlessGpu, String>> = None;
    let mut cache: VecDeque<(u64, ColorImage)> = VecDeque::with_capacity(MAX_CACHED_FRAMES);

    while deps.jobs.recv().is_ok() {
        if deps.signal.stop.load(Ordering::Acquire) {
            return;
        }
        let Some((gen_id, req)) = deps.pending.lock().ok().and_then(|mut slot| slot.take()) else {
            continue;
        };
        if deps.signal.is_stale(gen_id) {
            continue;
        }

        let slots = [
            (CompareSlot::Left, req.left),
            (CompareSlot::Right, req.right),
        ];
        for (slot_kind, item) in slots {
            let Some((fingerprint, recipe)) = item else {
                continue;
            };
            if deps.signal.is_stale(gen_id) {
                break;
            }
            let result = if let Some(cached) = cache_get(&mut cache, fingerprint) {
                Ok(cached)
            } else {
                let gpu_res = gpu.get_or_insert_with(|| {
                    let mut h = HeadlessGpu::with_lens_db(Arc::clone(&deps.lens_db))
                        .map_err(|e| e.to_string())?;
                    if let Some(depth) = &deps.lens_blur_depth {
                        let [w, h_px] = depth.size();
                        h.pipeline.set_lens_blur_depth_map(
                            &h.device,
                            &h.queue,
                            w,
                            h_px,
                            depth.pixels(),
                        );
                    }
                    Ok(h)
                });
                match gpu_res {
                    Ok(headless) => {
                        match render_recipe_color_image(
                            headless,
                            &deps.decoded,
                            &recipe,
                            req.max_edge,
                        ) {
                            Ok(img) => {
                                cache_insert(&mut cache, fingerprint, img.clone());
                                Ok(img)
                            }
                            Err(err) => Err(err),
                        }
                    }
                    Err(err) => Err(err.clone()),
                }
            };
            if deps.signal.is_stale(gen_id) {
                break;
            }
            let delivery = PreviewFrameDelivery {
                photo_session_id: req.photo_session_id,
                generation: gen_id,
                slot: slot_kind,
                fingerprint,
                result,
            };
            if deps.tx.send(delivery).is_err() {
                return;
            }
            deps.ctx.request_repaint();
        }
    }
}

fn cache_get(cache: &mut VecDeque<(u64, ColorImage)>, key: u64) -> Option<ColorImage> {
    let pos = cache.iter().position(|(k, _)| *k == key)?;
    let item = cache.remove(pos)?;
    let img = item.1.clone();
    cache.push_back(item);
    Some(img)
}

fn cache_insert(cache: &mut VecDeque<(u64, ColorImage)>, key: u64, image: ColorImage) {
    if let Some(pos) = cache.iter().position(|(k, _)| *k == key) {
        cache.remove(pos);
    }
    while cache.len() >= MAX_CACHED_FRAMES {
        cache.pop_front();
    }
    cache.push_back((key, image));
}

fn render_recipe_color_image(
    gpu: &mut HeadlessGpu,
    decoded: &DecodedImage,
    recipe: &EditRecipe,
    max_edge: u32,
) -> Result<ColorImage, String> {
    let (w, h, rgba16) = gpu
        .pipeline
        .try_render_analysis_rgba16_srgb(
            &gpu.device,
            &gpu.queue,
            decoded,
            recipe,
            max_edge.clamp(64, 2048),
        )
        .map_err(|e| e.to_string())?;
    let expected = (w as usize)
        .checked_mul(h as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| tr("Preview dimensions overflowed.").to_owned())?;
    if w == 0 || h == 0 || rgba16.len() != expected {
        return Err(tr("Preview renderer returned an empty frame.").to_owned());
    }
    let pixels: Vec<Color32> = rgba16
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| Color32::from_rgb((p[0] >> 8) as u8, (p[1] >> 8) as u8, (p[2] >> 8) as u8))
        .collect();
    Ok(ColorImage::new([w as usize, h as usize], pixels))
}
