//! Serial decoding, alignment and compositing. One bounded request at a time.
//! All expensive work, including native mask replay and scratch I/O, stays
//! outside the UI thread.
use super::{
    RawrApp, Request, Update,
    alignment::{self, Motion},
    blend::{self, Backing, Effect, Plan},
    filename,
};
use crate::{app::decode_gpu::load_active_ai_decoded_for_sidecar_checked, i18n::tr};
use egui::{ColorImage, Context, TextureOptions};
use image::RgbaImage;
use rawr_core::{ComposeLayer, SidecarDocument};
use rawr_decode::DecodeChain;
use rawr_gpu::HeadlessGpu;
use rawr_optics::LensDatabase;
use rawr_platform::ai_cache::canonicalize_media_identity;
use rayon::prelude::*;
use std::{
    collections::HashSet,
    hash::{DefaultHasher, Hasher},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::SystemTime,
};

const PREVIEW_EDGE: u32 = 1024;
const MAX_INPUT_PIXELS: u64 = 120_000_000;
const CACHE_BYTES: usize = 112 * 1024 * 1024;
const OUTPUT_BYTES: usize = 512 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Stamp {
    modified: SystemTime,
    length: u64,
    edits: u64,
}

fn document(path: &Path) -> Result<(SidecarDocument, Stamp), String> {
    let metadata = std::fs::metadata(path).map_err(|e| e.to_string())?;
    let loaded = rawr_catalog::load_sidecar_checked(path);
    if let Some(error) = loaded.rawr_json_error {
        return Err(error.to_string());
    }
    let doc = loaded.doc;
    if doc
        .active_recipe()
        .masks
        .iter()
        .any(|m| m.ai_stale && m.has_ai_source())
    {
        return Err(tr("Update the stale AI masks before using Time Brush.").into());
    }
    let mut hash = DefaultHasher::new();
    hash.write(
        &serde_json::to_vec(&(&doc.active_copy_id, &doc.ai_enhance, doc.active_recipe()))
            .map_err(|e| e.to_string())?,
    );
    Ok((
        doc,
        Stamp {
            modified: metadata.modified().map_err(|e| e.to_string())?,
            length: metadata.len(),
            edits: hash.finish(),
        },
    ))
}

struct Frame {
    path: PathBuf,
    stamp: Stamp,
    native: (u32, u32),
    preview: RgbaImage,
    motion: Option<Motion>,
    index: usize,
}

impl Frame {
    fn check(&self, current: Stamp) -> Result<(), String> {
        if self.stamp != current {
            return Err(tr_format!(
                "{0} or its edits changed. Reopen Time Brush.",
                filename(&self.path)
            ));
        }
        Ok(())
    }
}

pub(super) struct Worker {
    cache: PathBuf,
    lenses: Arc<LensDatabase>,
    stop: Arc<AtomicBool>,
    ctx: Context,
    send: mpsc::Sender<Update>,
}

fn cancelled() -> String {
    tr("Cancelled").to_owned()
}

impl Worker {
    pub(super) fn new(
        app: &RawrApp,
        ctx: &Context,
        stop: Arc<AtomicBool>,
        send: mpsc::Sender<Update>,
    ) -> Self {
        Self {
            cache: app.ai_cache_dir.clone(),
            lenses: app.lens_db.clone(),
            stop,
            ctx: ctx.clone(),
            send,
        }
    }
    fn check(&self) -> Result<(), String> {
        if self.stop.load(Ordering::Acquire) {
            return Err(cancelled());
        }
        Ok(())
    }
    fn update(&self, update: Update) -> Result<(), String> {
        self.check()?;
        self.send.send(update).map_err(|_| cancelled())?;
        self.ctx.request_repaint();
        Ok(())
    }
    fn render(
        &self,
        gpu: &mut HeadlessGpu,
        path: &Path,
        doc: &SidecarDocument,
        preview: bool,
    ) -> Result<((u32, u32), RgbaImage), String> {
        self.check()?;
        let decoded = match load_active_ai_decoded_for_sidecar_checked(doc, path, &self.cache)? {
            Some(img) => img,
            None => DecodeChain::new()
                .decode_path(path)
                .map_err(|e| e.to_string())?,
        };
        self.check()?;
        let native = (decoded.width, decoded.height);
        if u64::from(native.0) * u64::from(native.1) > MAX_INPUT_PIXELS {
            return Err(tr("Time Brush supports photos up to 120 megapixels.").into());
        }
        let (w, h, pixels) = if preview {
            gpu.pipeline.try_render_analysis_rgba16_srgb(
                &gpu.device,
                &gpu.queue,
                &decoded,
                doc.active_recipe(),
                PREVIEW_EDGE,
            )
        } else {
            gpu.pipeline.try_render_decoded_to_rgba16_srgb(
                &gpu.device,
                &gpu.queue,
                &decoded,
                doc.active_recipe(),
            )
        }
        .map_err(|e| e.to_string())?;
        drop(decoded);
        self.check()?;
        if w.min(h) == 0 || preview && w.max(h) > PREVIEW_EDGE || !preview && (w, h) != native {
            return Err(tr("Unexpected burst frame dimensions.").into());
        }
        let rgba = pixels
            .into_par_iter()
            .map(|p| ((u32::from(p) + 128) / 257) as u8)
            .collect();
        let image = RgbaImage::from_raw(w, h, rgba)
            .ok_or_else(|| tr("Invalid rendered burst frame.").to_owned())?;
        Ok((native, image))
    }

    fn prepare(
        &self,
        gpu: &mut HeadlessGpu,
        paths: &[PathBuf],
        base: usize,
        auto: bool,
    ) -> Result<Vec<Frame>, String> {
        let mut frames = Vec::<Frame>::new();
        let mut warnings = Vec::new();
        let mut seen = HashSet::new();
        for (n, index) in std::iter::once(base)
            .chain((0..paths.len()).filter(|i| *i != base))
            .enumerate()
        {
            let path = &paths[index];
            self.update(Update::Progress(tr_format!(
                "Preparing frame {0} of {1} · {2}",
                n + 1,
                paths.len(),
                filename(path)
            )))?;
            let result = (|| -> Result<Frame, String> {
                if !seen.insert(canonicalize_media_identity(path)) {
                    return Err(tr("Duplicate photo").into());
                }
                let (doc, stamp) = document(path)?;
                let (native, mut preview) = self.render(gpu, path, &doc, true)?;
                let mut motion = None;
                if let Some(reference) = frames.first() {
                    if native != reference.native
                        || preview.dimensions() != reference.preview.dimensions()
                    {
                        return Err(tr("Different image dimensions").into());
                    }
                    if auto {
                        let fit = alignment::estimate(&reference.preview, &preview, &self.stop)
                            .ok_or_else(|| tr("Unable to verify alignment").to_owned())?;
                        preview =
                            alignment::warp(&preview, fit, &self.stop).ok_or_else(cancelled)?;
                        motion = Some(fit);
                    }
                }
                Ok(Frame {
                    path: path.clone(),
                    stamp,
                    native,
                    preview,
                    motion,
                    index,
                })
            })();
            match result {
                Ok(frame) => frames.push(frame),
                Err(e) if index == base => return Err(tr_format!("{0} · {1}", filename(path), e)),
                Err(e) => warnings.push(tr_format!("{0} · {1}", filename(path), e)),
            }
        }
        if frames.len() < 2 {
            return Err(tr_format!(
                "No compatible frames. For tripod shots try disabling alignment.\n{0}",
                warnings.join("\n")
            ));
        }
        frames.sort_by_key(|frame| frame.index);
        let base_index = frames
            .iter()
            .position(|f| f.index == base)
            .ok_or_else(cancelled)?;
        let base = &frames[base_index].preview;
        let size = [base.width() as usize, base.height() as usize];
        let texture = self.ctx.load_texture(
            "time-base",
            ColorImage::from_rgba_unmultiplied(size, base.as_raw()),
            TextureOptions::LINEAR,
        );
        self.update(Update::Ready {
            names: frames.iter().map(|f| filename(&f.path)).collect(),
            base: texture,
            base_index,
            warnings,
        })?;
        Ok(frames)
    }

    fn preview(&self, frames: &[Frame], effect: Effect) -> Result<(), String> {
        let selected = frames.get(effect.range()).ok_or_else(cancelled)?;
        let refs = selected
            .iter()
            .map(|frame| frame.preview.as_raw().as_chunks::<4>().0)
            .collect::<Vec<_>>();
        let mut pixels = vec![0; frames[0].preview.as_raw().len()];
        blend::mix(&refs, effect.mode, &mut pixels, &self.stop).ok_or_else(cancelled)?;
        self.update(Update::Preview(effect, pixels))
    }

    fn apply(
        &self,
        gpu: &mut HeadlessGpu,
        frames: &[Frame],
        base: usize,
        plans: Vec<Plan>,
    ) -> Result<Vec<ComposeLayer>, String> {
        let needed = (0..frames.len())
            .map(|i| plans.iter().any(|plan| plan.effect.range().contains(&i)))
            .collect::<Vec<_>>();
        let (width, height) = frames[0].native;
        let size = [width as usize, height as usize];
        let total = needed.iter().filter(|v| **v).count();
        let spill = size[0] * size[1] * 4 > CACHE_BYTES / total.max(1);
        let mut sources = Vec::with_capacity(frames.len());
        let mut n = 0;
        for (i, frame) in frames.iter().enumerate() {
            self.check()?;
            if !needed[i] {
                sources.push(None);
                continue;
            }
            n += 1;
            self.update(Update::Progress(tr_format!(
                "Rendering frame {0} of {1} · {2}",
                n,
                total,
                filename(&frame.path)
            )))?;
            let (doc, stamp) = document(&frame.path)?;
            frame.check(stamp)?;
            let (native, mut pixels) = self.render(gpu, &frame.path, &doc, false)?;
            if native != frame.native {
                return Err(tr("The frame size changed. Reopen Time Brush.").into());
            }
            if let Some(fit) = frame.motion {
                pixels = alignment::warp(&pixels, fit, &self.stop).ok_or_else(cancelled)?;
            }
            sources.push(Some(Backing::store(pixels.into_raw(), spill)?));
        }
        let mut layers = Vec::new();
        let mut budget = OUTPUT_BYTES;
        for plan in plans {
            self.update(Update::Progress(plan.effect.name()))?;
            layers.push(blend::layer(
                &mut sources,
                size,
                plan,
                &mut budget,
                &self.stop,
            )?);
        }
        drop(sources);
        for (i, frame) in frames.iter().enumerate() {
            self.check()?;
            if frame.index == base || needed[i] {
                frame.check(document(&frame.path)?.1)?;
            }
        }
        Ok(layers)
    }

    fn process(
        &self,
        paths: Vec<PathBuf>,
        base: usize,
        requests: mpsc::Receiver<Request>,
    ) -> Result<(), String> {
        let mut frames = Vec::new();
        let mut gpu = None;
        while let Ok(request) = requests.recv() {
            self.check()?;
            match request {
                Request::Analyze(auto) => {
                    let mut renderer = HeadlessGpu::with_lens_db(self.lenses.clone())
                        .map_err(|e| e.to_string())?;
                    match self.prepare(&mut renderer, &paths, base, auto) {
                        Ok(ready) => {
                            frames = ready;
                            gpu = Some(renderer);
                        }
                        Err(error) => self.update(Update::Retry(error))?,
                    }
                }
                Request::Preview(effect) => self.preview(&frames, effect)?,
                Request::Apply(plans) => {
                    match self.apply(gpu.as_mut().ok_or_else(cancelled)?, &frames, base, plans) {
                        Ok(layers) => return self.update(Update::Layers(layers)),
                        Err(error) => self.update(Update::Retry(error))?,
                    }
                }
            }
        }
        Ok(())
    }
    pub(super) fn run(self, paths: Vec<PathBuf>, base: usize, requests: mpsc::Receiver<Request>) {
        if let Err(e) = self.process(paths, base, requests) {
            let _ = self.update(Update::Failed(e));
        }
    }
}
