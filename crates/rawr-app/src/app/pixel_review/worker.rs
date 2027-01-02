//! The worker owns a private GPU pipeline. Load the base once, then use
//! incremental Develop passes and small pixel readbacks for each probe.
use super::{
    super::types::{ActiveWorkerGuard, MAX_LOCAL_MASKS},
    effects::{self, Category, Effect},
    guard::{self, Finding},
};
use crate::i18n::tr;
use egui::{ColorImage, Context, TextureHandle, TextureOptions};
use rawr_core::EditRecipe;
use rawr_gpu::HeadlessGpu;
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    task::Poll,
};

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Request {
    Inspect([f32; 2]),
    Compare(Category),
    Variant(Effect),
    Guard,
}

pub(super) struct Reading {
    pub effect: Effect,
    pub without: [u16; 3],
    pub delta: u16,
}

pub(super) enum Reply {
    Photo(TextureHandle),
    Preview(TextureHandle),
    Values([u16; 3], Vec<Reading>),
    Warnings(Vec<Finding>),
}

type Response = Result<Reply, String>;
type Render = Box<dyn FnMut(Request, &Context, &dyn Fn() -> bool) -> Response>;
mod layers;
type Frame = (u32, u32, Vec<u16>);

#[derive(Clone, Default)]
struct Signal {
    stop: Arc<AtomicBool>,
    generation: Arc<AtomicU64>,
}
impl Signal {
    fn stale(&self, id: u64) -> bool {
        self.stop.load(Ordering::Acquire) || id != self.generation.load(Ordering::Acquire)
    }
}

pub(super) struct Worker {
    signal: Signal,
    pending: Arc<Mutex<Option<(u64, Request)>>>,
    wake: mpsc::SyncSender<()>,
    rx: mpsc::Receiver<(u64, Response)>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.signal.stop.store(true, Ordering::Release);
    }
}

impl Worker {
    pub fn spawn(app: &super::RawrApp, ctx: &Context, native: bool) -> Result<Self, String> {
        if app.mode == crate::library_view::WorkspaceMode::Compose {
            return layers::spawn(app, ctx, native);
        }
        let decoded = app
            .decoded
            .clone()
            .ok_or_else(|| tr("Open a photo first.").to_owned())?;
        let limit = ctx.input(|i| i.max_texture_side) as u32;
        if native && decoded.width.max(decoded.height) > limit {
            return Err(
                tr("The photo exceeds the display texture limit. Use preview size.").to_owned(),
            );
        }
        let lens = app.lens_db.clone();
        let mut recipe = app.recipe.clone();
        Self::launch(app, ctx, move |ctx, stop| {
            let mut gpu = HeadlessGpu::with_lens_db(lens).map_err(|e| e.to_string())?;
            if stop.stale(0) {
                return Err(tr("Cancelled").to_owned());
            }
            let photo = if native {
                gpu.pipeline.try_render_decoded_to_rgba16_srgb(
                    &gpu.device,
                    &gpu.queue,
                    &decoded,
                    &recipe,
                )
            } else {
                gpu.pipeline.try_render_analysis_rgba16_srgb(
                    &gpu.device,
                    &gpu.queue,
                    &decoded,
                    &recipe,
                    1536.min(limit),
                )
            }
            .map_err(|e| e.to_string())?;

            let tex = texture(ctx, &photo);
            Ok((
                tex,
                Box::new(move |request, ctx, stale| {
                    evaluate(&mut gpu, &mut recipe, &photo, request, ctx, stale)
                }),
            ))
        })
    }

    fn launch(
        app: &super::RawrApp,
        ctx: &Context,
        setup: impl FnOnce(&Context, &Signal) -> Result<(TextureHandle, Render), String>
        + Send
        + 'static,
    ) -> Result<Self, String> {
        let ctx = ctx.clone();
        // A drag can generate requests faster than a full-resolution render.
        // Replace the waiting request in place. Never hold this lock while rendering.
        let pending = Arc::new(Mutex::new(None));
        let slot = Arc::clone(&pending);
        let (wake, jobs) = mpsc::sync_channel(1);
        let (send, rx) = mpsc::sync_channel(2);
        let signal = Signal::default();
        let stop = signal.clone();
        let guard = ActiveWorkerGuard::acquire(&app.active_photo_workers);
        std::thread::Builder::new()
            .name("rawr-pixel-review".into())
            .spawn(move || {
                let _guard = guard;
                let deliver = |id, r| {
                    let sent = send.send((id, r)).is_ok();
                    ctx.request_repaint();
                    sent
                };

                if stop.stale(0) {
                    return;
                }
                let (photo, mut render) = match setup(&ctx, &stop) {
                    Ok(pair) => pair,
                    Err(e) => {
                        deliver(0, Err(e));
                        return;
                    }
                };
                if stop.stale(0) || !deliver(0, Ok(Reply::Photo(photo))) {
                    return;
                }
                while jobs.recv().is_ok() {
                    let Some((id, request)) = slot.lock().ok().and_then(|mut slot| slot.take())
                    else {
                        continue;
                    };
                    let stale = || stop.stale(id);
                    if stale() {
                        continue;
                    }
                    let result = render(request, &ctx, &stale);
                    if !stale() && !deliver(id, result) {
                        break;
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(Self {
            signal,
            pending,
            wake,
            rx,
        })
    }
    pub fn request(&self, request: Request) -> bool {
        let generation = self.signal.generation.fetch_add(1, Ordering::AcqRel) + 1;
        let Ok(mut slot) = self.pending.lock() else {
            return false;
        };
        *slot = Some((generation, request));
        !matches!(
            self.wake.try_send(()),
            Err(mpsc::TrySendError::Disconnected(_))
        )
    }
    pub fn receive(&self) -> Option<Response> {
        loop {
            match self.rx.try_recv() {
                Ok((id, value)) if !self.signal.stale(id) => return Some(value),
                Ok(_) => continue,
                Err(mpsc::TryRecvError::Disconnected) => {
                    return Some(Err(tr("Preview worker stopped.").to_owned()));
                }
                Err(mpsc::TryRecvError::Empty) => return None,
            }
        }
    }
}

fn texture(ctx: &Context, (w, h, rgba): &Frame) -> TextureHandle {
    let pixels = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| egui::Color32::from_rgb((p[0] >> 8) as u8, (p[1] >> 8) as u8, (p[2] >> 8) as u8))
        .collect();
    ctx.load_texture(
        "pixel-review",
        ColorImage::new([*w as usize, *h as usize], pixels),
        TextureOptions::LINEAR,
    )
}

fn update(gpu: &mut HeadlessGpu, recipe: &EditRecipe) {
    gpu.pipeline
        .update_develop(&gpu.device, &gpu.queue, recipe, Default::default());
}
fn capture(gpu: &mut HeadlessGpu, recipe: &EditRecipe) -> Result<Frame, String> {
    update(gpu, recipe);
    gpu.pipeline
        .readback_after_rgba16_srgb(&gpu.device, &gpu.queue)
        .ok_or_else(|| tr("Could not read the developed image.").to_owned())
}

fn evaluate(
    gpu: &mut HeadlessGpu,
    r: &mut EditRecipe,
    photo: &Frame,
    request: Request,
    ctx: &Context,
    stale: impl Fn() -> bool,
) -> Response {
    match request {
        Request::Compare(_) | Request::Variant(_) => {
            let image = match request {
                Request::Compare(category) => effects::compare(r, category, |v| capture(gpu, v)),
                Request::Variant(effect) => effects::probe(r, effect, |v| capture(gpu, v)),
                _ => unreachable!(),
            }?;
            if stale() {
                return Err(tr("Cancelled").into());
            }
            Ok(Reply::Preview(texture(ctx, &image)))
        }
        Request::Guard => {
            let mut warnings = Vec::new();
            for index in 0..r.masks.len().min(MAX_LOCAL_MASKS) {
                if stale() {
                    break;
                }
                let Some(risk) = guard::screen(&r.masks[index]) else {
                    continue;
                };
                let (w, h, without) = effects::probe(r, Effect::Mask(index), |v| capture(gpu, v))?;
                if let Some(item) =
                    guard::measure(index, risk, [w as usize, h as usize], &without, &photo.2)
                {
                    warnings.push(item);
                }
            }
            Ok(Reply::Warnings(warnings))
        }
        Request::Inspect(uv) => {
            let (w, h, rgba) = photo;
            let x = (uv[0] * (w - 1) as f32).round() as usize;
            let y = (uv[1] * (h - 1) as f32).round() as usize;
            let i = 4 * (y * *w as usize + x);
            let current = [rgba[i], rgba[i + 1], rgba[i + 2]];
            let mut values = Vec::new();
            for effect in effects::active(r) {
                if stale() {
                    break;
                }
                let without = effects::probe(r, effect, |variant| {
                    update(gpu, variant);
                    match gpu.pipeline.sample_color_patch(
                        &gpu.device,
                        &gpu.queue,
                        &mut None,
                        uv,
                        true,
                    ) {
                        Poll::Ready(Some(tile)) => Some(tile[4][4]),
                        _ => None,
                    }
                })
                .ok_or_else(|| tr("Could not sample this point.").to_owned())?;
                let delta = (0..3)
                    .map(|k| current[k].abs_diff(without[k]))
                    .max()
                    .unwrap_or_default();
                if delta > 0 {
                    values.push(Reading {
                        effect,
                        without,
                        delta,
                    });
                }
            }
            values.sort_by_key(|v| std::cmp::Reverse(v.delta));
            Ok(Reply::Values(current, values))
        }
    }
}
