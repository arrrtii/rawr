//! Byte-budgeted RAM LRU neighbor prefetcher (`N-1, N+1, N+2`).
//!
//! While viewing photo `i`, background threads pre-decode immediate neighbors
//! into a bounded LRU cache so advancing with `Left` / `Right` keys feels
//! instantaneous without letting high-megapixel bodies consume unbounded RAM.

use lru::LruCache;
use rawr_decode::{DecodeChain, DecodedImage, DecodedPixels};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Default RAM budget for prefetched decoded images (`256 MiB`).
pub const DEFAULT_PREFETCH_MAX_BYTES: usize = 256 * 1024 * 1024;

/// Minimum number of decoded entries always permitted (current + next photo),
/// even for very large 100 MP bodies or `LinearRec2020F16` images.
const MIN_ENTRIES: usize = 2;

/// Estimates the heap pixel buffer size of a [`DecodedImage`] in bytes.
fn estimated_image_bytes(img: &DecodedImage) -> usize {
    match &img.pixels {
        DecodedPixels::RawMosaic { samples, .. } => {
            samples.len().saturating_mul(std::mem::size_of::<u16>())
        }
        DecodedPixels::LinearRec2020F16 { rgba_f16 } => {
            rgba_f16.len().saturating_mul(std::mem::size_of::<u16>())
        }
    }
}

struct CachedEntry {
    image: Arc<DecodedImage>,
    bytes: usize,
}

struct PrefetchCache {
    lru: LruCache<PathBuf, CachedEntry>,
    max_entries: usize,
    max_bytes: usize,
    total_bytes: usize,
    generation: u64,
}

impl PrefetchCache {
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            lru: LruCache::unbounded(),
            max_entries: max_entries.max(MIN_ENTRIES),
            max_bytes,
            total_bytes: 0,
            generation: 0,
        }
    }

    fn get(&mut self, path: &Path) -> Option<Arc<DecodedImage>> {
        self.lru.get(path).map(|entry| Arc::clone(&entry.image))
    }

    fn contains(&self, path: &Path) -> bool {
        self.lru.contains(path)
    }

    fn insert(&mut self, path: PathBuf, img: Arc<DecodedImage>) {
        let bytes = estimated_image_bytes(&img);
        if let Some(prev) = self.lru.put(path, CachedEntry { image: img, bytes }) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.bytes);
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.evict_over_budget();
    }

    fn evict_over_budget(&mut self) {
        while self.lru.len() > self.max_entries
            || (self.total_bytes > self.max_bytes && self.lru.len() > MIN_ENTRIES)
        {
            let Some((_, evicted)) = self.lru.pop_lru() else {
                break;
            };
            self.total_bytes = self.total_bytes.saturating_sub(evicted.bytes);
        }
    }

    fn clear(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.lru.clear();
        self.total_bytes = 0;
    }
}

pub struct NeighborPrefetcher {
    cache: Arc<Mutex<PrefetchCache>>,
    in_flight: Arc<Mutex<HashSet<PathBuf>>>,
}

impl NeighborPrefetcher {
    /// Creates a prefetcher bounded by `capacity` entries and [`DEFAULT_PREFETCH_MAX_BYTES`].
    pub fn new(capacity: usize) -> Self {
        Self::with_budget(capacity, DEFAULT_PREFETCH_MAX_BYTES)
    }

    /// Creates a prefetcher bounded by both `max_entries` (minimum `2`) and `max_bytes`.
    pub fn with_budget(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            cache: Arc::new(Mutex::new(PrefetchCache::new(max_entries, max_bytes))),
            in_flight: Arc::new(Mutex::new(HashSet::new())),
        }
    }

    /// Returns a pre-decoded RAW from the RAM LRU cache if available (0 ms wait!).
    pub fn get(&self, path: &Path) -> Option<Arc<DecodedImage>> {
        self.cache.lock().ok()?.get(path)
    }

    /// Stores a freshly decoded image into the RAM LRU cache, evicting LRU entries
    /// as needed to honor the configured entry and byte budgets.
    pub fn insert(&self, path: PathBuf, img: Arc<DecodedImage>) {
        if let Ok(mut guard) = self.cache.lock() {
            guard.insert(path, img);
        }
    }

    /// Returns the total estimated pixel bytes currently held in the cache.
    pub fn cached_bytes(&self) -> usize {
        self.cache.lock().map(|c| c.total_bytes).unwrap_or(0)
    }

    /// Returns the number of decoded images currently held in the cache.
    pub fn len(&self) -> usize {
        self.cache.lock().map(|c| c.lru.len()).unwrap_or(0)
    }

    /// Returns `true` if no decoded images are currently cached.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clears all cached images and resets tracked RAM usage to zero.
    pub fn clear(&self) {
        if let Ok(mut guard) = self.cache.lock() {
            guard.clear();
        }
    }

    /// Schedules asynchronous prefetching of neighboring photos (`+1, +2, -1`).
    pub fn prefetch_neighbors(&self, list: &[PathBuf], current_idx: usize) {
        let mut targets = Vec::with_capacity(3);
        if let Some(p) = list.get(current_idx + 1) {
            targets.push(p.clone());
        }
        if let Some(p) = list.get(current_idx + 2) {
            targets.push(p.clone());
        }
        if current_idx > 0
            && let Some(p) = list.get(current_idx - 1)
        {
            targets.push(p.clone());
        }

        for path in targets {
            let generation = {
                let Ok(c) = self.cache.lock() else { continue };
                if c.contains(&path) {
                    continue;
                }
                c.generation
            };
            {
                let Ok(mut flight) = self.in_flight.lock() else {
                    continue;
                };
                if !flight.insert(path.clone()) {
                    continue;
                }
            }

            let cache = Arc::clone(&self.cache);
            let in_flight = Arc::clone(&self.in_flight);
            rayon::spawn(move || {
                let chain = DecodeChain::new();
                if let Ok(decoded) = chain.decode_path(&path)
                    && let Ok(mut c) = cache.lock()
                    && generation == c.generation
                {
                    c.insert(path.clone(), Arc::new(decoded));
                }
                if let Ok(mut f) = in_flight.lock() {
                    f.remove(&path);
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rawr_core::PhotoMetadata;
    use rawr_decode::generate_synthetic_bayer_raw;

    fn make_raw_mosaic(sample_count: usize) -> Arc<DecodedImage> {
        let mut img = generate_synthetic_bayer_raw(64, 64);
        img.width = sample_count as u32;
        img.height = 1;
        if let DecodedPixels::RawMosaic { samples, .. } = &mut img.pixels {
            *samples = vec![0u16; sample_count];
        }
        Arc::new(img)
    }

    fn make_linear_f16(pixel_count: usize) -> Arc<DecodedImage> {
        Arc::new(DecodedImage {
            width: pixel_count as u32,
            height: 1,
            pixels: DecodedPixels::LinearRec2020F16 {
                rgba_f16: vec![0u16; pixel_count * 4],
            },
            metadata: PhotoMetadata::default(),
        })
    }

    #[test]
    fn budget_evicts_lru_and_tracks_bytes_accurately() {
        // 100 bytes budget, up to 6 entries.
        let prefetcher = NeighborPrefetcher::with_budget(6, 100);
        assert!(prefetcher.is_empty());
        assert_eq!(prefetcher.len(), 0);
        assert_eq!(prefetcher.cached_bytes(), 0);

        let p1 = PathBuf::from("a.arw");
        let p2 = PathBuf::from("b.arw");
        let p3 = PathBuf::from("c.arw");
        let p4 = PathBuf::from("d.dng");

        // 20 u16 samples = 40 bytes each.
        prefetcher.insert(p1.clone(), make_raw_mosaic(20));
        assert_eq!(prefetcher.len(), 1);
        assert_eq!(prefetcher.cached_bytes(), 40);

        prefetcher.insert(p2.clone(), make_raw_mosaic(20));
        assert_eq!(prefetcher.len(), 2);
        assert_eq!(prefetcher.cached_bytes(), 80);

        // Touch p1 so p2 becomes least-recently-used.
        assert!(prefetcher.get(&p1).is_some());

        // Inserting 40-byte p3 pushes total to 120 > 100 with len 3 > 2 -> evicts p2.
        prefetcher.insert(p3.clone(), make_raw_mosaic(20));
        assert_eq!(prefetcher.len(), 2);
        assert_eq!(prefetcher.cached_bytes(), 80);
        assert!(prefetcher.get(&p2).is_none());
        assert!(prefetcher.get(&p1).is_some());
        assert!(prefetcher.get(&p3).is_some());

        // Insert small LinearRec2020F16 image (2 pixels * 4 u16 * 2 bytes = 16 bytes) -> fits (96 <= 100).
        prefetcher.insert(p4.clone(), make_linear_f16(2));
        assert_eq!(prefetcher.len(), 3);
        assert_eq!(prefetcher.cached_bytes(), 96);

        // Overwrite p4 with a larger 40-byte image (5 pixels * 4 u16 * 2 bytes = 40 bytes):
        // total becomes 96 - 16 + 40 = 120 > 100 with len 3 > 2 -> evicts LRU (p1, 40 bytes) -> 80 bytes.
        prefetcher.insert(p4.clone(), make_linear_f16(5));
        assert_eq!(prefetcher.len(), 2);
        assert_eq!(prefetcher.cached_bytes(), 80);
        assert!(prefetcher.get(&p1).is_none());
        assert!(prefetcher.get(&p3).is_some());
        assert!(prefetcher.get(&p4).is_some());

        prefetcher.clear();
        assert!(prefetcher.is_empty());
        assert_eq!(prefetcher.len(), 0);
        assert_eq!(prefetcher.cached_bytes(), 0);
    }

    #[test]
    fn budget_always_keeps_at_least_two_entries_for_huge_images() {
        // Budget smaller than a single image (100 bytes vs 200-byte images).
        let prefetcher = NeighborPrefetcher::with_budget(6, 100);
        let p1 = PathBuf::from("huge1.iiq");
        let p2 = PathBuf::from("huge2.iiq");
        let p3 = PathBuf::from("huge3.iiq");

        prefetcher.insert(p1.clone(), make_raw_mosaic(100)); // 200 bytes
        prefetcher.insert(p2.clone(), make_raw_mosaic(100)); // 200 bytes
        assert_eq!(prefetcher.len(), 2);
        assert_eq!(prefetcher.cached_bytes(), 400);
        assert!(prefetcher.get(&p1).is_some());
        assert!(prefetcher.get(&p2).is_some());

        // Inserting a 3rd huge image evicts p1 (LRU) down to the minimum of 2 entries.
        prefetcher.insert(p3.clone(), make_raw_mosaic(100)); // 200 bytes
        assert_eq!(prefetcher.len(), 2);
        assert_eq!(prefetcher.cached_bytes(), 400);
        assert!(prefetcher.get(&p1).is_none());
        assert!(prefetcher.get(&p2).is_some());
        assert!(prefetcher.get(&p3).is_some());
    }

    #[test]
    fn max_entries_cap_enforced_within_large_byte_budget() {
        let prefetcher = NeighborPrefetcher::with_budget(3, DEFAULT_PREFETCH_MAX_BYTES);
        for i in 0..5 {
            prefetcher.insert(PathBuf::from(format!("img_{i}.cr3")), make_raw_mosaic(8));
        }
        assert_eq!(prefetcher.len(), 3);
        assert_eq!(prefetcher.cached_bytes(), 3 * 16);
        assert!(prefetcher.get(Path::new("img_0.cr3")).is_none());
        assert!(prefetcher.get(Path::new("img_1.cr3")).is_none());
        assert!(prefetcher.get(Path::new("img_4.cr3")).is_some());
    }
}
