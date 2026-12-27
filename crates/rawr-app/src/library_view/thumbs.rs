//! Asynchronous bounded LRU GPU texture cache for Library, Filmstrip, and Compare thumbnails.

use egui::{ColorImage, TextureHandle, TextureOptions};
use rawr_catalog::{ThumbnailCache, ThumbnailRgba};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};

const MAX_UPLOADS_PER_FRAME: usize = 24;
/// Maximum number of concurrent background Rayon thumbnail decode jobs.
pub(super) const MAX_IN_FLIGHT_THUMBS: usize = 24;

/// Asynchronous bounded LRU GPU texture cache for Library Grid, Filmstrip, and Compare thumbnails.
pub struct ThumbnailTextureStore {
    textures: HashMap<PathBuf, (TextureHandle, u64)>,
    access_clock: u64,
    max_textures: usize,
    pub(super) in_flight: HashSet<PathBuf>,
    pub(super) generation: Arc<AtomicU64>,
    pub(super) has_deferred: bool,
    pub(super) tx: Sender<(u64, PathBuf, Option<ThumbnailRgba>)>,
    rx: Receiver<(u64, PathBuf, Option<ThumbnailRgba>)>,
}

impl Default for ThumbnailTextureStore {
    fn default() -> Self {
        Self::new()
    }
}

impl ThumbnailTextureStore {
    pub fn new() -> Self {
        Self::with_capacity(super::MAX_THUMBNAIL_TEXTURES)
    }

    pub fn with_capacity(max_textures: usize) -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            textures: HashMap::new(),
            access_clock: 0,
            max_textures,
            in_flight: HashSet::new(),
            generation: Arc::new(AtomicU64::new(0)),
            has_deferred: false,
            tx,
            rx,
        }
    }

    fn evict_if_over_capacity(&mut self) {
        while self.textures.len() > self.max_textures {
            let Some(oldest_key) = self
                .textures
                .iter()
                .min_by_key(|(_, (_, ts))| *ts)
                .map(|(path, _)| path.clone())
            else {
                break;
            };
            self.textures.remove(&oldest_key);
        }
    }

    /// Drains completed background thumbnail decodes and uploads them to egui GPU textures.
    pub fn poll_uploads(&mut self, ctx: &egui::Context) {
        let current_gen = self.generation.load(Ordering::Acquire);
        let mut uploaded = 0usize;
        let mut freed_slots = 0usize;
        while uploaded < MAX_UPLOADS_PER_FRAME {
            let Ok((msg_gen, path, maybe_thumb)) = self.rx.try_recv() else {
                break;
            };
            if msg_gen != current_gen {
                continue;
            }
            if self.in_flight.remove(&path) {
                freed_slots += 1;
            }
            let Some(thumb) = maybe_thumb else {
                continue;
            };
            let image = ColorImage::from_rgba_unmultiplied(
                [thumb.width as usize, thumb.height as usize],
                &thumb.rgba,
            );
            let tex_name = format!("rawr_thumb:{}", thumb.path.display());
            let handle = ctx.load_texture(tex_name, image, TextureOptions::LINEAR);
            self.access_clock = self.access_clock.saturating_add(1);
            self.textures
                .insert(thumb.path, (handle, self.access_clock));
            self.evict_if_over_capacity();
            uploaded += 1;
        }
        if uploaded == MAX_UPLOADS_PER_FRAME || (freed_slots > 0 && self.has_deferred) {
            self.has_deferred = false;
            ctx.request_repaint();
        }
    }

    /// Returns a cached texture immediately, or dispatches a background `rayon` task to
    /// extract/load a 384px thumbnail from `cache` and requests repaint upon completion.
    pub fn get_or_request(
        &mut self,
        path: &Path,
        cache: &ThumbnailCache,
        ctx: &egui::Context,
    ) -> Option<&TextureHandle> {
        if self.textures.contains_key(path) {
            self.access_clock = self.access_clock.saturating_add(1);
            let ts = self.access_clock;
            if let Some((handle, last_used)) = self.textures.get_mut(path) {
                *last_used = ts;
                return Some(&*handle);
            }
        }
        if !self.in_flight.contains(path) {
            if self.in_flight.len() >= MAX_IN_FLIGHT_THUMBS {
                self.has_deferred = true;
                return None;
            }
            let owned_path = path.to_path_buf();
            self.in_flight.insert(owned_path.clone());
            let cache_clone = cache.clone();
            let tx = self.tx.clone();
            let ctx_clone = ctx.clone();
            let generation = Arc::clone(&self.generation);
            let expected_gen = generation.load(Ordering::Acquire);
            rayon::spawn(move || {
                if generation.load(Ordering::Acquire) != expected_gen {
                    return;
                }
                let thumb = cache_clone.get_or_generate(&owned_path, 384);
                if generation.load(Ordering::Acquire) != expected_gen {
                    return;
                }
                let _ = tx.send((expected_gen, owned_path, thumb));
                ctx_clone.request_repaint();
            });
        }
        None
    }

    /// Returns an already-uploaded texture handle without dispatching a new load.
    pub fn get(&self, path: &Path) -> Option<&TextureHandle> {
        self.textures.get(path).map(|(handle, _)| handle)
    }

    /// Number of thumbnail textures currently resident in GPU memory.
    #[allow(dead_code)]
    pub fn cached_texture_count(&self) -> usize {
        self.textures.len()
    }

    /// Number of background thumbnail decode jobs currently in flight.
    #[allow(dead_code)]
    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    /// Invalidates a single photo thumbnail so it will be regenerated on next view.
    pub fn invalidate(&mut self, path: &Path) {
        self.textures.remove(path);
        self.in_flight.remove(path);
    }

    /// Clears all cached textures and pending request tracking (e.g. on folder change),
    /// incrementing the generation counter so any stale in-flight Rayon tasks abort cleanly.
    pub fn clear(&mut self) {
        self.generation.fetch_add(1, Ordering::AcqRel);
        self.textures.clear();
        self.in_flight.clear();
        self.has_deferred = false;
        while self.rx.try_recv().is_ok() {}
    }
}
