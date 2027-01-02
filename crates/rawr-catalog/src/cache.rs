//! 2-tier content-addressed thumbnail & fast-cull preview cache.
//!
//! Tier 1 (`384px` grid thumbnails) and Tier 2 (`1920px` fast-cull previews) are
//! extracted directly from the RAW file's embedded EXIF JPEG preview in <15 ms
//! (zero full-RAW decode required!) and persisted as compact JPEG blobs keyed by
//! deterministic 64-bit FNV-1a over `(normalized_path, max_edge, file_size, mtime)`.

use image::ExtendedColorType;
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use rawr_decode::{decode_fits_preview, extract_embedded_preview, is_fits_file, is_raw_file};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const FNV1A_64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;
const THUMB_JPEG_QUALITY: u8 = 85;
const MAX_THUMB_CACHE_BYTES: u64 = 512 * 1024 * 1024;
const MAX_THUMB_CACHE_FILES: usize = 20_000;
const PRUNE_CHECK_INTERVAL: u64 = 64;

static THUMB_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
static THUMB_WRITE_COUNT: AtomicU64 = AtomicU64::new(0);

/// Decoded RGBA8 thumbnail ready for immediate GPU/egui texture upload.
#[derive(Debug, Clone)]
pub struct ThumbnailRgba {
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Disk-backed thumbnail cache.
#[derive(Debug, Clone)]
pub struct ThumbnailCache {
    thumbs_dir: PathBuf,
}

impl ThumbnailCache {
    pub fn new(cache_root: &Path) -> Self {
        let thumbs_dir = cache_root.join("thumbs_v1");
        let _ = std::fs::create_dir_all(&thumbs_dir);
        Self { thumbs_dir }
    }

    /// Loads or generates a `max_edge` thumbnail for `path`, caching to disk.
    pub fn get_or_generate(&self, path: &Path, max_edge: u32) -> Option<ThumbnailRgba> {
        let key = cache_key(path, max_edge);
        let cache_file = self.thumbs_dir.join(format!("{key:016x}.jpg"));

        // Tier 1 disk cache hit: ultra-fast JPEG read
        if cache_file.is_file()
            && let Ok(img) = image::open(&cache_file)
        {
            let rgba = img.to_rgba8();
            let (w, h) = rgba.dimensions();
            return Some(ThumbnailRgba {
                path: path.to_path_buf(),
                width: w,
                height: h,
                rgba: rgba.into_raw(),
            });
        }

        // Cache miss: extract embedded EXIF preview for RAWs (<15 ms), or open standard image.
        let src = if is_raw_file(path) {
            extract_embedded_preview(path)?
        } else if is_fits_file(path) {
            decode_fits_preview(path, max_edge).ok()?
        } else {
            image::open(path).ok()?
        };

        let resized = if src.width() > max_edge || src.height() > max_edge {
            src.resize(max_edge, max_edge, FilterType::Triangle)
        } else {
            src
        };

        // Persist compact JPEG blob to disk cache atomically via unique sibling temp file + rename.
        let rgb = resized.to_rgb8();
        let mut encoded =
            Vec::with_capacity((rgb.width() as usize * rgb.height() as usize) / 6 + 2048);
        let mut encoder = JpegEncoder::new_with_quality(&mut encoded, THUMB_JPEG_QUALITY);
        if encoder
            .encode(
                rgb.as_raw(),
                rgb.width(),
                rgb.height(),
                ExtendedColorType::Rgb8,
            )
            .is_ok()
            && write_cache_file_atomic(&cache_file, &encoded).is_ok()
        {
            let writes = THUMB_WRITE_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
            if writes.is_multiple_of(PRUNE_CHECK_INTERVAL) {
                prune_thumb_cache(
                    &self.thumbs_dir,
                    MAX_THUMB_CACHE_BYTES,
                    MAX_THUMB_CACHE_FILES,
                );
            }
        }

        let rgba = resized.to_rgba8();
        let (w, h) = rgba.dimensions();
        Some(ThumbnailRgba {
            path: path.to_path_buf(),
            width: w,
            height: h,
            rgba: rgba.into_raw(),
        })
    }
}

fn cache_key(path: &Path, max_edge: u32) -> u64 {
    let normalized = path.to_string_lossy().replace('\\', "/");
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    let normalized = normalized.to_ascii_lowercase();

    let mut hash = FNV1A_64_OFFSET;
    hash = fnv1a_64_update(hash, normalized.as_bytes());
    hash = fnv1a_64_update(hash, &[0xff]);
    hash = fnv1a_64_update(hash, &max_edge.to_le_bytes());

    if let Ok(meta) = std::fs::metadata(path) {
        hash = fnv1a_64_update(hash, &meta.len().to_le_bytes());
        if let Ok(mtime) = meta.modified()
            && let Ok(dur) = mtime.duration_since(UNIX_EPOCH)
        {
            hash = fnv1a_64_update(hash, &dur.as_secs().to_le_bytes());
        }
    }
    hash
}

fn fnv1a_64_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_64_PRIME);
    }
    hash
}

fn write_cache_file_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let seq = THUMB_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(format!(".{}.{seq}.rawr_tmp", std::process::id()));
    let tmp = PathBuf::from(tmp_os);

    if let Err(err) = std::fs::write(&tmp, bytes) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        if path.is_file() {
            return Ok(());
        }
        return Err(err);
    }
    Ok(())
}

fn prune_thumb_cache(dir: &Path, max_bytes: u64, max_files: usize) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };

    let mut entries: Vec<(PathBuf, u64, SystemTime)> = Vec::new();
    let mut total_bytes: u64 = 0;

    for entry in rd.flatten() {
        let path = entry.path();
        if path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".rawr_tmp"))
        {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let len = meta.len();
        let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
        total_bytes = total_bytes.saturating_add(len);
        entries.push((path, len, mtime));
    }

    let mut total_files = entries.len();
    if total_bytes <= max_bytes && total_files <= max_files {
        return;
    }

    // Oldest modified files are evicted first.
    entries.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.0.cmp(&b.0)));

    for (path, len, _) in entries {
        if total_bytes <= max_bytes && total_files <= max_files {
            break;
        }
        if std::fs::remove_file(&path).is_ok() {
            total_bytes = total_bytes.saturating_sub(len);
            total_files = total_files.saturating_sub(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fits_catalog_thumbnail_and_smart_preview_use_same_upright_color() {
        let root = std::env::temp_dir().join(format!(
            "rawr_fits_preview_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&root).unwrap();
        let source = root.join("field.fits");
        let mut bytes = vec![];
        let mut rgb = vec![[0.6, 0.1, 0.1]; 1024 * 512];
        rgb[1024 * 256..].fill([0.1, 0.1, 0.6]);
        rawr_decode::write_fits_linear(
            &mut bytes,
            1024,
            512,
            &rgb,
            &std::sync::atomic::AtomicBool::new(false),
        )
        .unwrap();
        std::fs::write(&source, &bytes).unwrap();
        let cache = ThumbnailCache::new(&root);
        for _ in 0..2 {
            let thumb = cache.get_or_generate(&source, 128).unwrap();
            assert_eq!((thumb.width, thumb.height), (128, 64));
            let last = thumb.rgba.len() - 4;
            assert!(thumb.rgba[0] > thumb.rgba[2]);
            assert!(thumb.rgba[last + 2] > thumb.rgba[last]);
        }
        let proxy = crate::build_smart_preview(&root, &source, 512).unwrap();
        let image = image::open(proxy).unwrap().to_rgb8();
        assert_eq!(image.dimensions(), (512, 256));
        assert!(image.get_pixel(10, 10)[0] > image.get_pixel(10, 10)[2]);
        assert!(image.get_pixel(10, 220)[0] < image.get_pixel(10, 220)[2]);
        assert_eq!(std::fs::read(&source).unwrap(), bytes);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn cache_key_is_deterministic_fnv1a_and_atomic_write_caches_jpeg() {
        let root =
            std::env::temp_dir().join(format!("rawr_thumb_cache_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let photos = root.join("photos");
        let cache_root = root.join("cache");
        std::fs::create_dir_all(&photos).unwrap();

        let img = photos.join("SAMPLE.png");
        image::RgbImage::from_pixel(64, 48, image::Rgb([30, 90, 150]))
            .save(&img)
            .unwrap();

        let k1 = cache_key(&img, 384);
        let k2 = cache_key(&img, 384);
        let k_other = cache_key(&img, 1920);
        assert_eq!(k1, k2);
        assert_ne!(k1, k_other);

        let cache = ThumbnailCache::new(&cache_root);
        let thumb = cache.get_or_generate(&img, 384).unwrap();
        assert_eq!(thumb.width, 64);
        assert_eq!(thumb.height, 48);

        let cached_file = cache.thumbs_dir.join(format!("{k1:016x}.jpg"));
        assert!(cached_file.is_file());

        // Second call hits the cached JPEG cleanly.
        let thumb2 = cache.get_or_generate(&img, 384).unwrap();
        assert_eq!(thumb2.width, 64);
        assert_eq!(thumb2.height, 48);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn prune_thumb_cache_enforces_byte_and_file_quotas() {
        let dir =
            std::env::temp_dir().join(format!("rawr_thumb_prune_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        for idx in 0..5usize {
            let p = dir.join(format!("thumb_{idx}.jpg"));
            std::fs::write(&p, vec![0xAA; 100]).unwrap();
        }

        // Enforce file count quota (max 3 files) and byte quota (max 250 bytes -> at most 2 files).
        prune_thumb_cache(&dir, 250, 3);

        let remaining: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| e.path().is_file())
            .collect();
        assert!(remaining.len() <= 2);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
