//! Background on-demand 1:1 original detail tile loader with bounded LRU memory,
//! latest-wins request coalescing, cancellation, and file-stamp staleness checks.

use super::eyes::measure_tile_sharpness;
use super::types::{
    FileStamp, FrameInput, LoadedDetailTile, MAX_FULL_RES_CACHE_BYTES, MAX_FULL_RES_CACHE_ENTRIES,
};
use crate::app::color_proof::decoded_image_to_rgba16_srgb;
use crate::app::decode_gpu::load_active_ai_decoded_for_sidecar_checked;
use crate::app::types::ActiveWorkerGuard;
use crate::i18n::tr;
use egui::{ColorImage, Context};
use image::RgbaImage;
use rawr_catalog::load_sidecar_checked;
use rawr_core::SidecarDocument;
use rawr_decode::{DecodeChain, DecodedImage};
use rawr_gpu::HeadlessGpu;
use rawr_optics::LensDatabase;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};

/// Single visible-pane request for a native-resolution pixel crop.
#[derive(Debug, Clone)]
pub(super) struct TileSpec {
    pub frame_idx: usize,
    /// Native pixel rectangle `[x0, y0, x1, y1]`.
    pub rect_px: [u32; 4],
}

#[derive(Debug, Clone)]
pub(super) struct TileBatchRequest {
    pub generation: u64,
    pub tiles: Vec<TileSpec>,
}

/// Optional already-decoded full-resolution source for the active Develop photo.
pub(super) struct ActiveDecodedHint {
    pub path: PathBuf,
    pub image: Arc<DecodedImage>,
}

struct CachedFullRes {
    frame_idx: usize,
    stamp: Option<FileStamp>,
    developed: bool,
    image: RgbaImage,
    bytes: usize,
}

/// Strictly bounded LRU cache of rendered full-resolution frames.
pub(super) struct FullResCache {
    entries: VecDeque<CachedFullRes>,
    total_bytes: usize,
    max_bytes: usize,
    max_entries: usize,
}

impl FullResCache {
    pub(super) fn new(max_bytes: usize, max_entries: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            total_bytes: 0,
            max_bytes,
            max_entries: max_entries.max(1),
        }
    }

    fn get(&mut self, frame_idx: usize, stamp: Option<FileStamp>) -> Option<(&RgbaImage, bool)> {
        let pos = self
            .entries
            .iter()
            .position(|e| e.frame_idx == frame_idx && e.stamp == stamp)?;
        let entry = self.entries.remove(pos)?;
        self.entries.push_back(entry);
        self.entries.back().map(|e| (&e.image, e.developed))
    }

    pub(super) fn insert(
        &mut self,
        frame_idx: usize,
        stamp: Option<FileStamp>,
        developed: bool,
        image: RgbaImage,
    ) -> bool {
        let bytes = image.as_raw().len();
        if bytes > self.max_bytes {
            return false;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.frame_idx == frame_idx)
            && let Some(old) = self.entries.remove(pos)
        {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
        }
        while self.entries.len() >= self.max_entries
            || self.total_bytes.saturating_add(bytes) > self.max_bytes
        {
            let Some(oldest) = self.entries.pop_front() else {
                break;
            };
            self.total_bytes = self.total_bytes.saturating_sub(oldest.bytes);
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.entries.push_back(CachedFullRes {
            frame_idx,
            stamp,
            developed,
            image,
            bytes,
        });
        true
    }

    #[cfg(test)]
    pub(super) fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }
}

/// Handle owned by the Follow Subject UI session to submit coalesced 1:1 tile requests.
pub(super) struct DetailLoader {
    cancel: Arc<AtomicBool>,
    latest_gen: Arc<AtomicU64>,
    pending: Arc<Mutex<Option<TileBatchRequest>>>,
    wake: mpsc::SyncSender<()>,
    rx: mpsc::Receiver<LoadedDetailTile>,
}

impl Drop for DetailLoader {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

impl DetailLoader {
    pub(super) fn spawn(
        frames: Vec<FrameInput>,
        ai_cache_dir: PathBuf,
        lens_db: Arc<LensDatabase>,
        active_decoded: Option<ActiveDecodedHint>,
        active_workers: &Arc<AtomicUsize>,
        ctx: &Context,
    ) -> Result<Self, String> {
        let cancel = Arc::new(AtomicBool::new(false));
        let latest_gen = Arc::new(AtomicU64::new(0));
        let pending = Arc::new(Mutex::new(None::<TileBatchRequest>));
        let (wake, jobs) = mpsc::sync_channel::<()>(1);
        let (tx, rx) = mpsc::channel();

        let worker_cancel = Arc::clone(&cancel);
        let worker_gen = Arc::clone(&latest_gen);
        let worker_pending = Arc::clone(&pending);
        let worker_ctx = ctx.clone();
        let guard = ActiveWorkerGuard::acquire(active_workers);

        std::thread::Builder::new()
            .name("rawr-follow-detail".into())
            .spawn(move || {
                let _guard = guard;
                let mut runner = DetailRunner {
                    frames,
                    ai_cache_dir,
                    lens_db,
                    active_decoded,
                    gpu: None,
                    gpu_unavailable: false,
                    cache: FullResCache::new(MAX_FULL_RES_CACHE_BYTES, MAX_FULL_RES_CACHE_ENTRIES),
                    cancel: worker_cancel,
                    latest_gen: worker_gen,
                };
                while jobs.recv().is_ok() {
                    if runner.cancel.load(Ordering::Acquire) {
                        return;
                    }
                    let batch = worker_pending.lock().ok().and_then(|mut slot| slot.take());
                    let Some(batch) = batch else {
                        continue;
                    };
                    for spec in batch.tiles {
                        if runner.is_stale(batch.generation) {
                            break;
                        }
                        if let Some(tile) = runner.load_tile(batch.generation, &spec) {
                            if runner.is_stale(batch.generation) {
                                break;
                            }
                            if tx.send(tile).is_err() {
                                return;
                            }
                            worker_ctx.request_repaint();
                        }
                    }
                }
            })
            .map_err(|e| tr_format!("Could not start 1:1 detail loader ({0}).", e))?;

        Ok(Self {
            cancel,
            latest_gen,
            pending,
            wake,
            rx,
        })
    }

    pub(super) fn request_batch(&self, tiles: Vec<TileSpec>) -> u64 {
        let generation = self.latest_gen.fetch_add(1, Ordering::AcqRel) + 1;
        if let Ok(mut slot) = self.pending.lock() {
            *slot = Some(TileBatchRequest { generation, tiles });
        }
        let _ = self.wake.try_send(());
        generation
    }

    pub(super) fn try_recv(&self) -> Option<LoadedDetailTile> {
        self.rx.try_recv().ok()
    }

    pub(super) fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
        let _ = self.wake.try_send(());
    }
}

struct DetailRunner {
    frames: Vec<FrameInput>,
    ai_cache_dir: PathBuf,
    lens_db: Arc<LensDatabase>,
    active_decoded: Option<ActiveDecodedHint>,
    gpu: Option<HeadlessGpu>,
    gpu_unavailable: bool,
    cache: FullResCache,
    cancel: Arc<AtomicBool>,
    latest_gen: Arc<AtomicU64>,
}

impl DetailRunner {
    fn is_stale(&self, generation: u64) -> bool {
        self.cancel.load(Ordering::Acquire) || generation != self.latest_gen.load(Ordering::Acquire)
    }

    fn ensure_gpu(&mut self) -> Option<&mut HeadlessGpu> {
        if self.gpu.is_none() && !self.gpu_unavailable {
            match HeadlessGpu::with_lens_db(Arc::clone(&self.lens_db)) {
                Ok(gpu) => self.gpu = Some(gpu),
                Err(err) => {
                    tracing::warn!(%err, "Headless GPU unavailable for Follow Subject 1:1 tiles; using CPU decode");
                    self.gpu_unavailable = true;
                }
            }
        }
        self.gpu.as_mut()
    }

    fn load_tile(&mut self, generation: u64, spec: &TileSpec) -> Option<LoadedDetailTile> {
        let input = self.frames.get(spec.frame_idx)?.clone();
        let current_stamp = FileStamp::read(&input.path);
        let stale_warning = match (input.stamp, current_stamp) {
            (Some(orig), Some(now)) if orig != now => Some(tr_format!(
                "{0} changed on disk since opening Follow Subject.",
                input.display_name
            )),
            (Some(_), None) => Some(tr_format!(
                "{0} is no longer readable on disk.",
                input.display_name
            )),
            _ => None,
        };

        if let Some((cached, developed)) = self.cache.get(spec.frame_idx, current_stamp) {
            let full_dims = [cached.width(), cached.height()];
            let (rect_px, tile_rgba) = crop_rgba_tile(cached, spec.rect_px)?;
            return Some(make_tile_payload(
                TilePayloadMeta {
                    generation,
                    frame_idx: spec.frame_idx,
                    full_dims,
                    rect_px,
                    developed,
                    stale_warning,
                },
                tile_rgba,
            ));
        }

        if self.is_stale(generation) {
            return None;
        }

        let (full_rgba, developed) = match self.render_full_res(&input) {
            Ok(pair) => pair,
            Err(err) => {
                tracing::warn!(
                    path = %input.path.display(),
                    %err,
                    "Failed to load 1:1 detail tile"
                );
                return None;
            }
        };

        if self.is_stale(generation) {
            return None;
        }

        let full_dims = [full_rgba.width(), full_rgba.height()];
        let (rect_px, tile_rgba) = crop_rgba_tile(&full_rgba, spec.rect_px)?;
        let _ = self
            .cache
            .insert(spec.frame_idx, current_stamp, developed, full_rgba);

        Some(make_tile_payload(
            TilePayloadMeta {
                generation,
                frame_idx: spec.frame_idx,
                full_dims,
                rect_px,
                developed,
                stale_warning,
            },
            tile_rgba,
        ))
    }

    fn render_full_res(&mut self, input: &FrameInput) -> Result<(RgbaImage, bool), String> {
        let sidecar = resolve_sidecar_for_input(input)?;
        let recipe = sidecar.active_recipe();

        let decoded: Arc<DecodedImage> = if let Some(ai_img) =
            load_active_ai_decoded_for_sidecar_checked(&sidecar, &input.path, &self.ai_cache_dir)?
        {
            Arc::new(ai_img)
        } else if let Some(active) = &self.active_decoded
            && active.path == input.path
        {
            Arc::clone(&active.image)
        } else {
            Arc::new(
                DecodeChain::new()
                    .decode_path(&input.path)
                    .map_err(|e| e.to_string())?,
            )
        };

        if let Some(gpu) = self.ensure_gpu()
            && let Ok((w, h, rgba16)) = gpu.pipeline.try_render_decoded_to_rgba16_srgb(
                &gpu.device,
                &gpu.queue,
                &decoded,
                recipe,
            )
            && let Some(img) = rgba16_to_rgba8_image(w, h, &rgba16)
        {
            return Ok((img, true));
        }

        let (w, h, rgba16) = decoded_image_to_rgba16_srgb(&decoded)
            .ok_or_else(|| tr("Could not decode original pixels.").to_owned())?;
        let img = rgba16_to_rgba8_image(w, h, &rgba16)
            .ok_or_else(|| tr("Invalid decoded image buffer.").to_owned())?;
        Ok((img, recipe.is_neutral()))
    }
}

pub(super) fn resolve_sidecar_for_input(input: &FrameInput) -> Result<SidecarDocument, String> {
    if let Some(active) = &input.active_sidecar {
        return Ok(active.clone());
    }
    let loaded = load_sidecar_checked(&input.path);
    if let Some(err) = loaded.rawr_json_error {
        return Err(err.to_string());
    }
    Ok(loaded.doc)
}

pub(super) fn rgba16_to_rgba8_image(w: u32, h: u32, rgba16: &[u16]) -> Option<RgbaImage> {
    let expected = (w as usize).checked_mul(h as usize)?.checked_mul(4)?;
    if w == 0 || h == 0 || rgba16.len() < expected {
        return None;
    }
    let mut bytes = Vec::with_capacity(expected);
    for &v in &rgba16[..expected] {
        bytes.push(((u32::from(v) + 128) / 257) as u8);
    }
    RgbaImage::from_raw(w, h, bytes)
}

/// Crops `[x0, y0, x1, y1]` safely from `full`, clamping cleanly to image bounds.
pub(super) fn crop_rgba_tile(full: &RgbaImage, req: [u32; 4]) -> Option<([u32; 4], RgbaImage)> {
    let fw = full.width();
    let fh = full.height();
    if fw == 0 || fh == 0 {
        return None;
    }
    let x0 = req[0].min(fw.saturating_sub(1));
    let y0 = req[1].min(fh.saturating_sub(1));
    let x1 = req[2].clamp(x0.saturating_add(1), fw);
    let y1 = req[3].clamp(y0.saturating_add(1), fh);
    let tw = x1 - x0;
    let th = y1 - y0;
    let mut out = vec![0u8; (tw as usize).checked_mul(th as usize)?.checked_mul(4)?];
    let src = full.as_raw();
    let src_stride = (fw as usize) * 4;
    let dst_stride = (tw as usize) * 4;
    for row in 0..(th as usize) {
        let sy = (y0 as usize + row) * src_stride + (x0 as usize) * 4;
        let dy = row * dst_stride;
        out[dy..dy + dst_stride].copy_from_slice(&src[sy..sy + dst_stride]);
    }
    let img = RgbaImage::from_raw(tw, th, out)?;
    Some(([x0, y0, x1, y1], img))
}

struct TilePayloadMeta {
    generation: u64,
    frame_idx: usize,
    full_dims: [u32; 2],
    rect_px: [u32; 4],
    developed: bool,
    stale_warning: Option<String>,
}

fn make_tile_payload(meta: TilePayloadMeta, tile_rgba: RgbaImage) -> LoadedDetailTile {
    let native_sharpness = measure_tile_sharpness(&tile_rgba);
    let size = [tile_rgba.width() as usize, tile_rgba.height() as usize];
    let image = ColorImage::from_rgba_unmultiplied(size, tile_rgba.as_raw());
    LoadedDetailTile {
        generation: meta.generation,
        frame_idx: meta.frame_idx,
        full_dims: meta.full_dims,
        rect_px: meta.rect_px,
        developed: meta.developed,
        native_sharpness,
        image,
        stale_warning: meta.stale_warning,
    }
}

pub(super) fn filename_for_log(path: &Path) -> String {
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}
