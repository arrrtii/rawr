//! Process-wide bounded LRU ONNX session cache, RAII inference leases, and SAM embedding cache.

use super::build_session_from_file;
use crate::models::{AiError, AiExecutionProvider};
use ort::environment::Environment;
use ort::session::Session;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering, fence};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};
use tracing::info;

/// Maximum number of ONNX sessions kept resident in RAM/VRAM simultaneously.
pub(crate) const MAX_CACHED_SESSIONS: usize = 3;

/// Maximum combined `.onnx` weight file size across cached sessions (512 MB).
///
/// Always retains at least the newly loaded session, and keeps MobileSAM's paired
/// `mobile_sam_image_encoder.onnx` + `sam_mask_decoder_single.onnx` (~43 MB combined)
/// together whenever possible.
pub(crate) const MAX_CACHED_SESSION_BYTES: u64 = 512 * 1024 * 1024;

pub(crate) struct CachedSession {
    pub(super) session: Session,
    pub(super) provider: AiExecutionProvider,
}

struct SessionCacheSlot {
    cached: Arc<Mutex<CachedSession>>,
    mtime: Option<SystemTime>,
    file_len: u64,
    last_used_ns: Arc<AtomicU64>,
}

/// RAII lease keeping a cached ONNX session pinned (`Arc::strong_count >= 2`) while
/// inference is in flight and atomically refreshing `last_used_ns` upon drop.
///
/// Implements [`std::ops::Deref<Target = Arc<Mutex<T>>>`] so callers can `.lock()`
/// transparently. Because [`Drop::drop`] executes before fields are dropped, the
/// completion timestamp is published while `Arc::strong_count` is still `>= 2`,
/// preventing a long-running inference (>90 s CPU denoise or batch job) from being
/// evicted on the very next idle tick.
pub(crate) struct SessionLease<T> {
    pub(super) cached: Arc<Mutex<T>>,
    pub(super) last_used_ns: Arc<AtomicU64>,
}

pub(crate) type SessionHandle = SessionLease<CachedSession>;

impl<T> std::ops::Deref for SessionLease<T> {
    type Target = Arc<Mutex<T>>;

    fn deref(&self) -> &Self::Target {
        &self.cached
    }
}

impl<T> Drop for SessionLease<T> {
    fn drop(&mut self) {
        self.last_used_ns
            .fetch_max(session_now_ns(), Ordering::AcqRel);
    }
}

#[derive(Debug, Clone)]
pub(crate) struct LruCacheCandidate {
    pub(crate) path: PathBuf,
    pub(crate) last_used: Instant,
    pub(crate) file_len: u64,
    pub(crate) evictable: bool,
}

pub(super) struct CachedSamEmbedding {
    pub(super) model_path: PathBuf,
    pub(super) src_width: u32,
    pub(super) src_height: u32,
    pub(super) content_fingerprint: u64,
    pub(super) emb_shape: Vec<i64>,
    pub(super) emb_data: Arc<Vec<f32>>,
    pub(super) in_w: usize,
    pub(super) in_h: usize,
    pub(super) new_w: usize,
    pub(super) new_h: usize,
    pub(super) provider_label: String,
}

pub(super) const SAM_EMBEDDING_CACHE_CAPACITY: usize = 2;

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
static SESSION_EPOCH: OnceLock<Instant> = OnceLock::new();
static SESSION_CACHE: OnceLock<Mutex<HashMap<PathBuf, SessionCacheSlot>>> = OnceLock::new();
static SAM_EMBEDDING_CACHE: OnceLock<Mutex<Vec<CachedSamEmbedding>>> = OnceLock::new();

fn session_epoch() -> Instant {
    *SESSION_EPOCH.get_or_init(Instant::now)
}

pub(super) fn session_now_ns() -> u64 {
    let epoch = session_epoch();
    Instant::now()
        .saturating_duration_since(epoch)
        .as_nanos()
        .min(u64::MAX as u128) as u64
}

pub(super) fn epoch_ns_to_instant(ns: u64) -> Instant {
    session_epoch() + Duration::from_nanos(ns)
}

pub(super) fn sam_embedding_cache() -> &'static Mutex<Vec<CachedSamEmbedding>> {
    SAM_EMBEDDING_CACHE.get_or_init(|| Mutex::new(Vec::with_capacity(SAM_EMBEDDING_CACHE_CAPACITY)))
}

/// Returns the process-global ONNX Runtime [`Environment`], initializing it on first use.
pub(crate) fn get_ort_env() -> Result<&'static Environment, AiError> {
    ORT_ENV
        .get_or_init(|| {
            ort::init()
                .with_name("rawr-ai")
                .with_telemetry(false)
                .build()
                .map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(|e| AiError::Inference(format!("Failed to initialize ONNX Runtime: {e}")))
}

fn session_cache() -> &'static Mutex<HashMap<PathBuf, SessionCacheSlot>> {
    SESSION_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn is_mobilesam_filename(path: &Path) -> bool {
    matches!(
        path.file_name().and_then(|n| n.to_str()),
        Some("mobile_sam_image_encoder.onnx" | "mobile_sam.onnx" | "sam_mask_decoder_single.onnx")
    )
}

fn is_mobilesam_pair(a: &Path, b: &Path) -> bool {
    if a.parent() != b.parent() {
        return false;
    }
    let name_a = a.file_name().and_then(|n| n.to_str());
    let name_b = b.file_name().and_then(|n| n.to_str());
    matches!(
        (name_a, name_b),
        (
            Some("mobile_sam_image_encoder.onnx" | "mobile_sam.onnx"),
            Some("sam_mask_decoder_single.onnx")
        ) | (
            Some("sam_mask_decoder_single.onnx"),
            Some("mobile_sam_image_encoder.onnx" | "mobile_sam.onnx")
        )
    )
}

fn prune_sam_embeddings(evicted_paths: &[PathBuf], clear_all: bool) {
    if !clear_all && evicted_paths.is_empty() {
        return;
    }
    let mut emb_cache = sam_embedding_cache()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if clear_all {
        emb_cache.clear();
        return;
    }
    emb_cache.retain(|entry| {
        !evicted_paths.iter().any(|evicted| {
            entry.model_path == *evicted
                || (is_mobilesam_filename(evicted) && entry.model_path.parent() == evicted.parent())
        })
    });
}

/// Pure LRU eviction policy selecting session paths to drop so both `max_sessions` and
/// `max_bytes` budgets are respected.
///
/// - Never evicts `keep_path` or entries with `evictable == false` (actively in-flight).
/// - Always retains at least 1 session even if a single model exceeds `max_bytes`.
/// - When `keep_path` is part of MobileSAM (`mobile_sam_image_encoder.onnx` /
///   `sam_mask_decoder_single.onnx`), prefers evicting unrelated models before its paired
///   sibling so the ~43 MB encoder + decoder stay warm together whenever possible.
pub(crate) fn select_lru_eviction_candidates(
    entries: &[LruCacheCandidate],
    keep_path: &Path,
    max_sessions: usize,
    max_bytes: u64,
) -> Vec<PathBuf> {
    let mut remaining_count = entries.len();
    let mut remaining_bytes = entries
        .iter()
        .map(|entry| entry.file_len)
        .fold(0u64, u64::saturating_add);
    let mut evicted = vec![false; entries.len()];
    let mut to_evict = Vec::new();

    while remaining_count > max_sessions || (remaining_bytes > max_bytes && remaining_count > 1) {
        let victim_idx = entries
            .iter()
            .enumerate()
            .filter(|(idx, entry)| {
                !evicted[*idx] && entry.evictable && entry.path.as_path() != keep_path
            })
            .min_by(|(_, a), (_, b)| {
                let a_pair = is_mobilesam_pair(keep_path, &a.path);
                let b_pair = is_mobilesam_pair(keep_path, &b.path);
                a_pair
                    .cmp(&b_pair)
                    .then_with(|| a.last_used.cmp(&b.last_used))
                    .then_with(|| a.path.cmp(&b.path))
            })
            .map(|(idx, _)| idx);

        let Some(idx) = victim_idx else {
            break;
        };

        evicted[idx] = true;
        remaining_count -= 1;
        remaining_bytes = remaining_bytes.saturating_sub(entries[idx].file_len);
        to_evict.push(entries[idx].path.clone());
    }

    to_evict
}

fn evict_lru_sessions_locked(
    map: &mut HashMap<PathBuf, SessionCacheSlot>,
    keep_path: &Path,
) -> Vec<(PathBuf, Arc<Mutex<CachedSession>>, u64)> {
    let candidates: Vec<LruCacheCandidate> = map
        .iter()
        .map(|(path, slot)| {
            let evictable = Arc::strong_count(&slot.cached) == 1;
            if evictable {
                // Synchronize with `SessionLease::drop` releasing `slot.cached` after
                // publishing its completion timestamp into `slot.last_used_ns`.
                fence(Ordering::Acquire);
            }
            let last_used = epoch_ns_to_instant(slot.last_used_ns.load(Ordering::Acquire));
            LruCacheCandidate {
                path: path.clone(),
                last_used,
                file_len: slot.file_len,
                evictable,
            }
        })
        .collect();

    let victim_paths = select_lru_eviction_candidates(
        &candidates,
        keep_path,
        MAX_CACHED_SESSIONS,
        MAX_CACHED_SESSION_BYTES,
    );

    let mut evicted = Vec::with_capacity(victim_paths.len());
    for path in victim_paths {
        if let Some(slot) = map.remove(&path) {
            evicted.push((path, slot.cached, slot.file_len));
        }
    }
    evicted
}

/// Evicts any cached ONNX [`Session`] associated with `path`.
///
/// Called automatically when a model is replaced, imported, or deleted so the
/// updated weights are loaded on the next inference call.
pub fn evict_cached_session(path: &Path) {
    let removed = {
        let mut map = session_cache()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        map.remove(path)
    };
    drop(removed);
    prune_sam_embeddings(&[path.to_path_buf()], false);
}

/// Drops all idle cached ONNX sessions whose last use was at least `max_idle` ago.
///
/// Sessions currently borrowed by in-flight inference threads (`Arc::strong_count > 1`)
/// are never evicted. Clears `SAM_EMBEDDING_CACHE` if all sessions are evicted or if a
/// MobileSAM session was evicted. Returns the number of evicted sessions.
pub fn evict_idle_sessions(max_idle: Duration) -> usize {
    let mut evicted: Vec<(PathBuf, Arc<Mutex<CachedSession>>, u64)> = Vec::new();
    let cache_now_empty;

    {
        let mut map = session_cache()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let idle_paths: Vec<PathBuf> = map
            .iter()
            .filter_map(|(path, slot)| {
                if Arc::strong_count(&slot.cached) != 1 {
                    return None;
                }
                // Synchronize with `SessionLease::drop` releasing `slot.cached` after
                // publishing its completion timestamp into `slot.last_used_ns`.
                fence(Ordering::Acquire);
                let last_used = epoch_ns_to_instant(slot.last_used_ns.load(Ordering::Acquire));
                (last_used.elapsed() >= max_idle).then(|| path.clone())
            })
            .collect();

        for path in idle_paths {
            if let Some(slot) = map.remove(&path) {
                evicted.push((path, slot.cached, slot.file_len));
            }
        }
        cache_now_empty = map.is_empty();
    }

    let gen_fill_evicted = crate::gen_fill::evict_idle_gen_fill_sessions(max_idle);
    let evicted_count = evicted.len();
    if evicted_count == 0 {
        return gen_fill_evicted;
    }

    let freed_bytes = evicted
        .iter()
        .map(|(_, _, bytes)| *bytes)
        .fold(0u64, u64::saturating_add);
    let evicted_paths: Vec<PathBuf> = evicted.iter().map(|(p, _, _)| p.clone()).collect();

    prune_sam_embeddings(&evicted_paths, cache_now_empty);
    // Drop heavy ONNX session resources off the caller's thread so UI idle ticks never stall.
    if std::thread::Builder::new()
        .name("rawr-onnx-drop".to_owned())
        .spawn(move || drop(evicted))
        .is_err()
    {
        // Fallback when OS refuses thread creation: drop synchronously on this thread.
    }

    info!(
        "Evicted {} idle ONNX session(s) (~{:.1} MB weights freed)",
        evicted_count,
        freed_bytes as f64 / (1024.0 * 1024.0)
    );

    evicted_count + gen_fill_evicted
}

/// Drops all idle cached ONNX sessions and clears `SAM_EMBEDDING_CACHE`.
///
/// Sessions actively borrowed by in-flight inference threads are preserved.
/// Returns the number of evicted sessions.
pub fn clear_all_cached_sessions() -> usize {
    let mut evicted: Vec<(PathBuf, Arc<Mutex<CachedSession>>, u64)> = Vec::new();

    {
        let mut map = session_cache()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let evictable_paths: Vec<PathBuf> = map
            .iter()
            .filter(|(_, slot)| Arc::strong_count(&slot.cached) == 1)
            .map(|(path, _)| path.clone())
            .collect();

        for path in evictable_paths {
            if let Some(slot) = map.remove(&path) {
                evicted.push((path, slot.cached, slot.file_len));
            }
        }
    }

    let gen_fill_evicted = crate::gen_fill::clear_gen_fill_sessions();
    let evicted_count = evicted.len();
    let freed_bytes = evicted
        .iter()
        .map(|(_, _, bytes)| *bytes)
        .fold(0u64, u64::saturating_add);

    drop(evicted);
    prune_sam_embeddings(&[], true);

    if evicted_count > 0 {
        info!(
            "Cleared {} cached ONNX session(s) (~{:.1} MB weights freed)",
            evicted_count,
            freed_bytes as f64 / (1024.0 * 1024.0)
        );
    }

    evicted_count + gen_fill_evicted
}

/// Returns `(cached_session_count, total_weight_bytes)` across both the ordinary ONNX
/// session cache and the Generative Fill ONNX session cache.
pub fn loaded_session_stats() -> (usize, u64) {
    let (base_count, base_bytes) = {
        let map = session_cache()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let total_bytes = map
            .values()
            .map(|slot| slot.file_len)
            .fold(0u64, u64::saturating_add);
        (map.len(), total_bytes)
    };
    let (gf_count, gf_bytes) = crate::gen_fill::gen_fill_session_stats();
    (
        base_count.saturating_add(gf_count),
        base_bytes.saturating_add(gf_bytes),
    )
}

/// Loads or retrieves a cached ONNX [`Session`] for `path`, checking file `mtime` and length
/// so replaced weight files reload transparently, and enforcing bounded LRU eviction.
///
/// Returns a [`SessionHandle`] RAII lease whose drop atomically refreshes the session's
/// `last_used` timestamp at inference completion.
pub(crate) fn get_or_load_session(path: &Path) -> Result<SessionHandle, AiError> {
    let meta = fs::metadata(path)?;
    if !meta.is_file() {
        return Err(AiError::InvalidModel(format!(
            "Model path is not a file: {}",
            path.display()
        )));
    }
    let mtime = meta.modified().ok();
    let file_len = meta.len();

    {
        let map = session_cache()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(slot) = map.get(path)
            && slot.mtime == mtime
            && slot.file_len == file_len
        {
            slot.last_used_ns
                .fetch_max(session_now_ns(), Ordering::AcqRel);
            return Ok(SessionHandle {
                cached: Arc::clone(&slot.cached),
                last_used_ns: Arc::clone(&slot.last_used_ns),
            });
        }
    }

    let (session, provider) = build_session_from_file(path)?;
    info!(
        "Loaded ONNX model {} using {} provider",
        path.display(),
        provider.label()
    );

    let loaded_now_ns = session_now_ns();
    let last_used_ns = Arc::new(AtomicU64::new(loaded_now_ns));
    let cached = Arc::new(Mutex::new(CachedSession { session, provider }));

    let (replaced, evicted) = {
        let mut map = session_cache()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let replaced = map.insert(
            path.to_path_buf(),
            SessionCacheSlot {
                cached: Arc::clone(&cached),
                mtime,
                file_len,
                last_used_ns: Arc::clone(&last_used_ns),
            },
        );
        let evicted = evict_lru_sessions_locked(&mut map, path);
        (replaced, evicted)
    };

    if replaced.is_some() {
        drop(replaced);
        prune_sam_embeddings(&[path.to_path_buf()], false);
    }

    if !evicted.is_empty() {
        let evicted_count = evicted.len();
        let freed_bytes = evicted
            .iter()
            .map(|(_, _, bytes)| *bytes)
            .fold(0u64, u64::saturating_add);
        let evicted_paths: Vec<PathBuf> = evicted.iter().map(|(p, _, _)| p.clone()).collect();
        drop(evicted);
        prune_sam_embeddings(&evicted_paths, false);
        info!(
            "LRU-evicted {} cached ONNX session(s) (~{:.1} MB weights freed) to stay within cache budget",
            evicted_count,
            freed_bytes as f64 / (1024.0 * 1024.0)
        );
    }

    Ok(SessionHandle {
        cached,
        last_used_ns,
    })
}
