use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::UNIX_EPOCH;

const IMAGE_CACHE_MAX_ENTRIES: usize = 8;

// ============================================================================
// Bounded External Image Layer Cache (<= 8 images)
// ============================================================================

/// Decoded RGBA8 external image entry stored inside [`ImageLayerCache`].
#[derive(Debug, Clone)]
pub struct CachedImageLayer {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ImageCacheKey {
    path: PathBuf,
    len: u64,
    mtime_nanos: u128,
}

/// Bounded LRU cache (`<= 8` entries) for decoded `ImageFile` & custom sky textures.
#[derive(Debug, Default)]
pub struct ImageLayerCache {
    entries: Vec<(ImageCacheKey, Arc<CachedImageLayer>)>,
}

impl ImageLayerCache {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Loads or retrieves a decoded RGBA8 image for `path`, validating `(path, len, mtime)`.
    pub fn get_or_load(&mut self, path: &Path) -> Option<Arc<CachedImageLayer>> {
        let meta = fs::metadata(path).ok()?;
        let len = meta.len();
        let mtime_nanos = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        let key = ImageCacheKey {
            path: path.to_path_buf(),
            len,
            mtime_nanos,
        };

        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            let entry = self.entries.remove(pos);
            let arc = Arc::clone(&entry.1);
            self.entries.push(entry);
            return Some(arc);
        }

        let dyn_img = image::open(path).ok()?;
        let rgba = dyn_img.to_rgba8();
        let (width, height) = rgba.dimensions();
        let cached = Arc::new(CachedImageLayer {
            width,
            height,
            rgba8: rgba.into_raw(),
        });

        if self.entries.len() >= IMAGE_CACHE_MAX_ENTRIES {
            self.entries.remove(0);
        }
        self.entries.push((key, Arc::clone(&cached)));
        Some(cached)
    }
}
