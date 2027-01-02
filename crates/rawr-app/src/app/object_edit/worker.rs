//! One bounded preview pipeline per open editor. The newest request replaces
//! the queued one. Only a change of prompt runs selection inference.
use super::{
    Frame, RawrApp,
    selection::{Detector, Kind, Selection},
    types::ActiveWorkerGuard,
};
use crate::i18n::tr;
use egui::{Color32, ColorImage, Context, TextureHandle, TextureOptions};
use rawr_core::{LocalAdjustments, LocalMask};
use rawr_gpu::{HeadlessGpu, OverlayOptions};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
    mpsc,
};

#[derive(Clone, PartialEq, Default)]
pub(super) struct Request {
    pub selection: Selection,
    pub adjustments: LocalAdjustments,
    pub overlay: bool,
    pub edge: f32,
}

pub(super) enum Reply {
    Original(Arc<Frame>, TextureHandle),
    Preview(Kind, Arc<LocalMask>, TextureHandle),
}

type Response = Result<Reply, String>;

pub(super) struct Worker {
    generation: Arc<AtomicU64>,
    slot: Arc<Mutex<Option<(u64, Request)>>>,
    wake: mpsc::SyncSender<()>,
    rx: mpsc::Receiver<(u64, Response)>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.generation.store(u64::MAX, Ordering::Release);
    }
}

pub(super) fn texture(ctx: &Context, (w, h, pixels): &Frame) -> TextureHandle {
    let colors = pixels
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| Color32::from_rgb((p[0] >> 8) as u8, (p[1] >> 8) as u8, (p[2] >> 8) as u8))
        .collect();
    ctx.load_texture(
        "object-preview",
        ColorImage::new([*w as usize, *h as usize], colors),
        TextureOptions::LINEAR,
    )
}

impl Worker {
    pub fn spawn(app: &RawrApp, ctx: &Context) -> Result<Self, String> {
        let photo = app
            .decoded
            .clone()
            .ok_or_else(|| tr("Open a photo first.").to_owned())?;
        let mut recipe = app.recipe.clone();
        let models = app.develop_state.model_manager.clone();
        let lens = app.lens_db.clone();
        let guard = ActiveWorkerGuard::acquire(&app.active_photo_workers);
        let ctx = ctx.clone();
        let slot = Arc::new(Mutex::new(None::<(u64, Request)>));
        let pending = slot.clone();
        let (wake, jobs) = mpsc::sync_channel(1);
        let (tx, rx) = mpsc::sync_channel(2);
        let generation = Arc::new(AtomicU64::new(0));
        let current = generation.clone();
        std::thread::Builder::new()
            .name("object-editor".into())
            .spawn(move || {
                let _guard = guard;
                let send = |id, result| {
                    let sent = tx.send((id, result)).is_ok();
                    ctx.request_repaint();
                    sent
                };
                let setup = || -> Result<_, String> {
                    let mut gpu = HeadlessGpu::with_lens_db(lens).map_err(|e| e.to_string())?;
                    if current.load(Ordering::Acquire) != 0 {
                        return Err(tr("Cancelled").into());
                    }
                    let frame = gpu
                        .pipeline
                        .try_render_analysis_rgba16_srgb(
                            &gpu.device,
                            &gpu.queue,
                            &photo,
                            &recipe,
                            1280,
                        )
                        .map_err(|e| e.to_string())?;
                    Ok((gpu, Arc::new(frame)))
                };
                let (mut gpu, frame) = match setup() {
                    Ok(pair) => pair,
                    Err(e) => {
                        send(0, Err(e));
                        return;
                    }
                };
                if !send(0, Ok(Reply::Original(frame.clone(), texture(&ctx, &frame)))) {
                    return;
                }
                let i = recipe.masks.len();
                let mut detector = Detector::default();
                let mut cached = None::<(Selection, Kind, Arc<LocalMask>)>;
                while jobs.recv().is_ok() {
                    let Some((id, job)) = pending.lock().unwrap_or_else(|e| e.into_inner()).take()
                    else {
                        continue;
                    };
                    let stale = || current.load(Ordering::Acquire) != id;
                    if stale() {
                        continue;
                    }
                    if cached.as_ref().is_none_or(|(s, ..)| *s != job.selection) {
                        let result = detector.select(&frame, &models, &job.selection, stale);
                        let (kind, mask) = match result {
                            Ok(m) => m,
                            Err(e) => {
                                if !stale() && !send(id, Err(e)) {
                                    break;
                                }
                                continue;
                            }
                        };
                        recipe.masks.truncate(i);
                        recipe.masks.push(mask.clone());
                        cached = Some((job.selection, kind, Arc::new(mask)));
                    }
                    if stale() {
                        continue;
                    }
                    let Some((_, kind, mask)) = &cached else {
                        continue;
                    };
                    recipe.masks[i].adjustments = job.adjustments;
                    recipe.masks[i].raster_expand = job.edge;
                    gpu.pipeline.update_develop(
                        &gpu.device,
                        &gpu.queue,
                        &recipe,
                        OverlayOptions {
                            selected_mask_overlay: job.overlay.then_some(i),
                            ..Default::default()
                        },
                    );
                    let result = gpu
                        .pipeline
                        .readback_after_rgba16_srgb(&gpu.device, &gpu.queue);
                    if stale() {
                        continue;
                    }
                    let reply = result
                        .map(|f| Reply::Preview(*kind, mask.clone(), texture(&ctx, &f)))
                        .ok_or_else(|| tr("Could not read the edited preview.").to_owned());
                    if !send(id, reply) {
                        break;
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(Self {
            generation,
            slot,
            wake,
            rx,
        })
    }

    pub fn request(&self, request: Request) {
        let id = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
        *self.slot.lock().unwrap_or_else(|e| e.into_inner()) = Some((id, request));
        let _ = self.wake.try_send(());
    }

    pub fn poll(&self) -> Option<Response> {
        loop {
            match self.rx.try_recv() {
                Ok((id, response)) if id == self.generation.load(Ordering::Acquire) => {
                    return Some(response);
                }
                Ok(_) => continue,
                Err(mpsc::TryRecvError::Disconnected) => {
                    return Some(Err(tr("Preview worker stopped.").into()));
                }
                Err(mpsc::TryRecvError::Empty) => return None,
            }
        }
    }
}
